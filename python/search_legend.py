#!/usr/bin/env python3
"""Run public-information search on the shared held-out Legend campaigns."""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import torch

from eval_legend_model import (MAX_BATTLE_ACTIONS, MAX_DECISIONS, add_campaign_args,
                               campaign_splits, evaluate_campaigns, wilson)
from legend_cohort import COHORT
from train_legend_ppo import PPOPolicy
from train_offline import checkpoint_model, load_checkpoint


def compare(rows, greedy):
    baseline = {row["seed"]: row for row in greedy}
    if len(baseline) != len(greedy):
        raise ValueError("duplicate greedy reference seeds")
    references = [baseline[row["seed"]] for row in rows]
    n = len(rows)
    search_only = greedy_only = both_win = 0
    for row, ref in zip(rows, references):
        win, ref_win = row["result"] == "victory", ref["result"] == "victory"
        search_only += win and not ref_win
        greedy_only += ref_win and not win
        both_win += win and ref_win
    discordant = search_only + greedy_only
    p = min(1.0, 2 * sum(math.comb(discordant, i) for i in range(min(search_only, greedy_only) + 1))
            / (2 ** discordant))

    def metrics(episodes):
        wins = sum(row["result"] == "victory" for row in episodes)
        return dict(wins=wins, win_rate=wins / n, wilson_95=wilson(wins, n),
                    mean_clears=sum(row["cleared"] for row in episodes) / n,
                    truncated=sum(row["truncated"] for row in episodes),
                    battle_clear_rates={f"B{i}": sum(row["cleared"] >= i for row in episodes) / n
                                        for i in range(1, 13)})

    return dict(campaigns=n, search=metrics(rows), greedy=metrics(references),
                exact_row_matches=sum(row == ref for row, ref in zip(rows, references)),
                search_only_wins=search_only, greedy_only_wins=greedy_only,
                both_win=both_win, neither_win=n - both_win - discordant,
                exact_mcnemar_p=p)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True, type=Path)
    add_campaign_args(parser, multiple=True)
    parser.add_argument("--greedy-dir", type=Path,
                        help="reuse eval-best-<split>-rows.jsonl instead of evaluating greedy")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--cuda-allocator-mib", type=int, default=3584,
                        help="PyTorch allocator budget, excluding CUDA runtime memory")
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=256,
                        help="live campaign and inference batch size (default matches reference)")
    parser.add_argument("--max-decisions", type=int, default=MAX_DECISIONS)
    parser.add_argument("--max-battle-actions", type=int, default=MAX_BATTLE_ACTIONS)
    parser.add_argument("--sims", type=int, default=32)
    parser.add_argument("--k", type=int, default=4)
    parser.add_argument("--tau", type=float, default=.90)
    parser.add_argument("--min-visits", type=int, default=4)
    parser.add_argument("--lambda", type=float, default=.06, dest="strength")
    parser.add_argument("--leaf-critic", choices=("battle", "outside"), default="battle")
    parser.add_argument("--search-seed", type=int, default=217)
    args = parser.parse_args()
    if min(args.workers, args.threads, args.batch_size, args.max_decisions, args.max_battle_actions) < 1:
        parser.error("batch size, worker count, thread count and limits must be positive")
    if args.cuda_allocator_mib < 1:
        parser.error("CUDA allocator budget must be positive")
    splits = campaign_splits(parser, args)
    args.split = list(splits)
    if len(splits) == 1:
        seeds = next(iter(splits.values()))
        args.episodes = len(seeds)
        args.seed = seeds[0]
    if (args.sims < 0 or args.k < 2 or not 0 <= args.tau <= 1 or args.min_visits < 1
            or not math.isfinite(args.strength) or args.strength <= 0
            or not 0 <= args.search_seed < 2**64):
        parser.error("invalid search parameters")

    torch.set_num_threads(args.threads)
    if torch.device(args.device).type == "cuda":
        total = torch.cuda.get_device_properties(args.device).total_memory
        torch.cuda.set_per_process_memory_fraction(min(1.0, args.cuda_allocator_mib * 2**20 / total), args.device)
    payload = load_checkpoint(args.checkpoint)
    base = checkpoint_model(payload)
    model = PPOPolicy(base, dual_critic=True, battle_critic_state=payload["ppo_battle_critic"],
                      outside_critic_state=payload["ppo_outside_critic"]).to(args.device).eval()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    report = {"cohort": COHORT if COHORT in splits else None,
              "config": {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()},
              "splits": {}}
    infer = None
    if args.sims:
        from legend_tree_search import Inference
        start = time.perf_counter()
        infer = Inference(model, args.device, args.batch_size)
        if infer.runner is not None:
            infer.runner.warmup()
        report["inference_setup_seconds"] = time.perf_counter() - start
    all_rows, all_greedy = [], []
    for split, seeds in splits.items():
        if args.greedy_dir is None:
            _, greedy = evaluate_campaigns(base, seeds, device=args.device, workers=args.workers,
                                           batch_size=args.batch_size, inference_batch_size=args.batch_size,
                                           max_decisions=args.max_decisions, max_battle_actions=args.max_battle_actions)
        else:
            path = args.greedy_dir / f"eval-best-{split}-rows.jsonl"
            with path.open() as fh:
                references = [json.loads(line) for line in fh if line.strip()]
            greedy_by_seed = {row["seed"]: row for row in references}
            if len(greedy_by_seed) != len(references) or not greedy_by_seed.keys() >= set(seeds):
                parser.error(f"duplicate or missing greedy reference seeds in {path}")
            greedy = [greedy_by_seed[seed] for seed in seeds]
        summary, rows = run_split(base, model, payload, seeds, args, infer)
        comparison = compare(rows, greedy)
        summary.update(cohort=report["cohort"], seed=seeds[0], comparison=comparison,
                       mean_ms_per_decision=1000 * summary["seconds"] / summary["decisions"],
                       mean_seconds_per_campaign=summary["seconds"] / len(rows))
        report["splits"][split] = summary
        args.out.with_name(f"{args.out.stem}-{split}-rows.jsonl").write_text(
            "".join(json.dumps(row) + "\n" for row in rows))
        print(json.dumps({"split": split, **summary, "summon_audit": None}), flush=True)
        if args.sims == 0 and comparison["exact_row_matches"] != len(rows):
            raise RuntimeError(f"greedy parity failure on {split}: {comparison['exact_row_matches']}/{len(rows)}")
        all_rows.extend(rows)
        all_greedy.extend(greedy)
    report["overall"] = compare(all_rows, all_greedy)
    audits = {split: entry["summon_audit"] for split, entry in report["splits"].items() if "summon_audit" in entry}
    if audits:
        audit_path = args.out.with_name(f"{args.out.stem}-summon-audit.json")
        audit_path.write_text(json.dumps(audits, indent=2) + "\n")
    seconds = sum(row["seconds"] for row in report["splits"].values())
    decisions = sum(row["decisions"] for row in report["splits"].values())
    report["overall"].update(mean_ms_per_decision=1000 * seconds / decisions,
                             mean_seconds_per_campaign=seconds / len(all_rows), seconds=seconds)
    if torch.device(args.device).type == "cuda":
        report["peak_cuda_reserved_mib"] = torch.cuda.max_memory_reserved(args.device) / 2**20
    args.out.write_text(json.dumps(report, indent=2) + "\n")


def run_split(base, model, payload, seeds, args, infer):
    kwargs = dict(batch_size=args.batch_size, workers=args.workers, device=args.device,
                  max_decisions=args.max_decisions, max_battle_actions=args.max_battle_actions,
                  measure_latency=True)
    if not args.sims:
        return evaluate_campaigns(base, seeds, **kwargs, inference_batch_size=args.batch_size)
    from legend_tree_search import evaluate_search
    return evaluate_search(model, payload, seeds, args, kwargs, infer)


if __name__ == "__main__":
    main()
