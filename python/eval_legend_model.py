#!/usr/bin/env python3
"""Evaluate an entity_v2 checkpoint on preregistered Legend 12 campaigns.

The environment draws the random roster; the model's first action is the
captain draft. Uses the same `legend-full-random` native batch and seed lists as
the teacher, so results can be paired campaign by campaign.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch

from astrals import Batch, Status
from fast_entity_v2 import get_eval_runner, unwrap_entity_v2

MAX_DECISIONS = 512
MAX_BATTLE_ACTIONS = 128


def wilson(wins: int, n: int) -> tuple[float, float]:
    if n == 0:
        return (0.0, 0.0)
    p = wins / n
    z = 1.96
    denom = 1 + z * z / n
    centre = p + z * z / (2 * n)
    spread = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return ((centre - spread) / denom, (centre + spread) / denom)


# LegendPhase ABI values.
BATTLE, CAMP, VICTORY, DEFEAT, DRAFT = range(5)
MODES = ("model", "teacher", "teacher-outside", "teacher-battle")


def cleared(obs_row: np.ndarray) -> int:
    phase, region, encounter = map(int, obs_row[:3])
    return 12 if phase == VICTORY else min(12, region * 3 + encounter + (phase == CAMP))


def evaluate_campaigns(model, seeds, *, mode="model", batch_size=64, workers=8,
                       device="cpu", max_decisions=MAX_DECISIONS,
                       max_battle_actions=MAX_BATTLE_ACTIONS, on_decision=None, select_actions=None,
                       measure_latency=False, inference_batch_size=None, on_transition=None):
    """Return metrics and one result per seed, in the input seed order."""
    seeds = [int(seed) for seed in seeds]
    if not seeds or len(set(seeds)) != len(seeds) or any(not 0 <= seed < 2**64 for seed in seeds):
        raise ValueError("evaluation needs nonempty, unique uint64 seeds")
    if mode not in MODES or (mode != "teacher" and model is None):
        raise ValueError("evaluation mode requires a policy")
    if min(batch_size, workers, max_decisions, max_battle_actions) < 1:
        raise ValueError("batch, workers and action limits must be positive")
    slots = min(batch_size, len(seeds))
    seed_buffer = np.array(seeds[:slots], dtype=np.uint64)
    next_episode = slots
    active = np.ones(slots, dtype=bool)
    decisions = np.zeros(slots, dtype=np.uint32)
    battle_actions = np.zeros(slots, dtype=np.uint32)
    finished = {}
    started_at = time.monotonic()
    runner = None
    use_preview = False
    if select_actions is not None and mode != "model":
        raise ValueError("an action selector requires model mode")
    if model is not None and select_actions is None:
        model.eval()
        bb = unwrap_entity_v2(model)
        use_preview = bb is not None and int(getattr(bb.config, "preview_dim", 0)) > 0
        if mode != "teacher":
            runner = get_eval_runner(model, inference_batch_size or slots, device)

    with Batch(seed_buffer, workers=workers, scenario="legend-full-random") as env:
        if measure_latency and runner is not None:
            runner.warmup()
        started_at = time.monotonic() if measure_latency else started_at
        campaign_started = np.full(slots, started_at) if measure_latency else None
        campaign_latencies = []
        batch_latencies = []
        obs, mask = env.observe()
        while active.any():
            if measure_latency:
                batch_started = time.monotonic()
            phases = obs[:, 0]
            battle = phases == BATTLE
            live_phase = (phases == BATTLE) | (phases == CAMP) | (phases == DRAFT)
            if np.any(active & (~mask.any(axis=1) | ~live_phase)):
                raise RuntimeError("active campaign has no legal decision")
            battle_actions[~battle] = 0
            teacher = active & (
                (mode == "teacher") | ((mode == "teacher-outside") & ~battle)
                | ((mode == "teacher-battle") & battle)
            )
            model_slots = active & ~teacher
            actions = np.full(slots, -1, dtype=np.int32)
            if teacher.any():
                actions = env.teacher_actions(teacher, decisions, battle_actions)
            if select_actions is not None:
                actions = select_actions(env, active, decisions, battle_actions, obs, mask)
            elif model_slots.any():
                prev = env.battle_previews(active_mask=model_slots) if use_preview else None
                if runner is not None:
                    if model_slots.all():
                        actions[:] = runner.greedy_actions(obs, mask, prev) if use_preview else runner.greedy_actions(obs, mask)
                    else:
                        actions[model_slots] = (
                            runner.greedy_actions(obs[model_slots], mask[model_slots], prev[model_slots])
                            if use_preview
                            else runner.greedy_actions(obs[model_slots], mask[model_slots])
                        )
                else:
                    obs_t = torch.as_tensor(obs[model_slots], dtype=torch.long, device=device)
                    legal_t = torch.as_tensor(mask[model_slots], dtype=torch.bool, device=device)
                    prev_t = (
                        torch.as_tensor(prev[model_slots], dtype=torch.int16, device=device)
                        if use_preview
                        else None
                    )
                    with torch.inference_mode():
                        output = model(obs_t, legal_t, preview_dense=prev_t) if use_preview else model(obs_t, legal_t)
                        logits = output.logits if hasattr(output, "logits") else output["logits"]
                        scores = logits.masked_fill(~legal_t, -torch.inf)
                        if not torch.isfinite(scores[legal_t]).all():
                            raise RuntimeError("nonfinite policy score for a legal action")
                        actions[model_slots] = scores.argmax(dim=1).cpu().numpy()
            chosen = actions[active]
            if ((chosen < 0) | (chosen >= mask.shape[1])).any() or not mask[active, chosen].all():
                raise RuntimeError("policy selected an illegal action")

            if on_decision is not None:
                on_decision(env, seed_buffer, active, decisions, battle_actions, obs, mask, actions)

            decisions[active] += 1
            battle_actions[active & battle] += 1
            obs, mask, result = env.step(actions)
            if (np.any(result[active, 3] != Status.OK)
                    or np.any(result[~active, 3] != Status.SKIPPED)):
                raise RuntimeError("native evaluation returned an unexpected slot status")
            terminated = result[:, 1] != 0
            native_truncated = result[:, 2] != 0
            battle_limit = (obs[:, 0] == BATTLE) & (battle_actions >= max_battle_actions)
            done = active & (terminated | native_truncated | battle_limit | (decisions >= max_decisions))
            if on_transition is not None:
                on_transition(env, obs, mask, result, done, native_truncated | battle_limit)
            if measure_latency:
                finished_at = time.monotonic()
                campaign_latencies.extend(finished_at - campaign_started[done])
            refill = np.zeros(slots, dtype=bool)
            for slot in np.flatnonzero(done):
                seed = int(seed_buffer[slot])
                outcome = "truncated"
                if terminated[slot]:
                    phase = int(obs[slot, 0])
                    if phase == VICTORY and result[slot, 0] == 1:
                        outcome = "victory"
                    elif phase == DEFEAT and result[slot, 0] == -1:
                        outcome = "defeat"
                    else:
                        raise RuntimeError("native terminal phase and reward disagree")
                finished[seed] = dict(seed=seed, result=outcome, cleared=cleared(obs[slot]),
                                      decisions=int(decisions[slot]), truncated=outcome == "truncated")
                if next_episode == len(seeds):
                    active[slot] = False
                else:
                    seed_buffer[slot] = seeds[next_episode]
                    next_episode += 1
                    decisions[slot] = battle_actions[slot] = 0
                    refill[slot] = True
            if refill.any():
                obs, mask = env.reset(seed_buffer, where=refill)
                if measure_latency:
                    campaign_started[refill] = finished_at
            if measure_latency:
                batch_latencies.append(1000 * (time.monotonic() - batch_started))
        expansions = env.teacher_expansions() if hasattr(env, "teacher_expansions") else 0

    rows = [finished[seed] for seed in seeds]
    wins = sum(row["result"] == "victory" for row in rows)
    summary = {
        "mode": mode,
        "episodes": len(seeds),
        "wins": wins,
        "win_rate": wins / len(seeds),
        "wilson_95": wilson(wins, len(seeds)),
        "first_battle_wins": sum(row["cleared"] >= 1 for row in rows),
        "truncated": sum(row["truncated"] for row in rows),
        "total_cleared": sum(row["cleared"] for row in rows),
        "cleared_histogram": dict(sorted(Counter(row["cleared"] for row in rows).items())),
        "decisions": sum(row["decisions"] for row in rows),
        "search_expansions": expansions,
        "seconds": time.monotonic() - started_at,
        "greedy": mode != "teacher",
    }
    if measure_latency:
        def latency_stats(values):
            return dict(mean=float(np.mean(values)), p50=float(np.percentile(values, 50)),
                        p95=float(np.percentile(values, 95)))

        summary["latency"] = dict(campaign_wall_seconds=latency_stats(campaign_latencies),
                                  decision_batch_wall_ms=latency_stats(batch_latencies))
    return summary, rows


def paired_results(rows, teacher_rows):
    teacher = {}
    for row in teacher_rows:
        seed = int(row["seed"])
        if seed in teacher:
            raise ValueError(f"duplicate teacher seed {seed}")
        teacher[seed] = row
    pairs = Counter()
    for row in rows:
        seed = row["seed"]
        if seed not in teacher:
            raise ValueError(f"missing teacher result for seed {seed}")
        pairs[row["result"] == "victory", teacher[seed]["victory"]] += 1
    return dict(campaigns=len(rows), model_only_wins=pairs[True, False],
                teacher_only_wins=pairs[False, True], both_win=pairs[True, True],
                neither_win=pairs[False, False], teacher_wins=pairs[True, True] + pairs[False, True])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint")
    parser.add_argument("--mode", choices=MODES, default="model")
    parser.add_argument("--episodes", type=int, help="default: 256 or all seeds in the selected split")
    parser.add_argument("--seed", type=int, default=10_000_000_000_000)
    parser.add_argument("--preregistration", type=Path)
    parser.add_argument("--split", default="dev2")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--out", type=Path, default=Path(".local/offline-training/eval-model.json"))
    parser.add_argument("--rows", type=Path)
    parser.add_argument("--teacher-rows", type=Path)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--max-decisions", type=int, default=MAX_DECISIONS)
    parser.add_argument("--max-battle-actions", type=int, default=MAX_BATTLE_ACTIONS)
    args = parser.parse_args()
    if args.mode != "teacher" and not args.checkpoint:
        parser.error("--checkpoint is required when any phase uses the model")
    if args.episodes is not None and args.episodes < 1:
        parser.error("--episodes must be positive")
    torch.set_num_threads(args.threads)
    model = payload = None
    if args.checkpoint:
        import train_offline
        payload = train_offline.load_checkpoint(args.checkpoint)
        model = train_offline.checkpoint_model(payload)
        model.to(args.device)
    if args.preregistration:
        entries = json.loads(args.preregistration.read_text())["splits"][args.split]["entries"]
        if args.episodes is not None and args.episodes > len(entries):
            parser.error("--episodes exceeds the preregistered split size")
        seeds = [entry["campaign_seed"] for entry in entries[:args.episodes]]
    else:
        seeds = range(args.seed, args.seed + (args.episodes or 256))
    summary, rows = evaluate_campaigns(
        model,
        seeds,
        mode=args.mode,
        batch_size=args.batch_size,
        workers=args.workers,
        max_decisions=args.max_decisions,
        max_battle_actions=args.max_battle_actions, device=args.device,
    )
    summary.update(checkpoint=args.checkpoint, seed=seeds[0],
                   split=args.split if args.preregistration else None)
    if payload is not None:
        keys = ("abi", "feature_schema", "data_manifest", "training", "objective")
        summary["checkpoint_metadata"] = {key: payload[key] for key in keys if key in payload}
        summary["model_spec"] = payload["model"]["config"]
    if args.teacher_rows:
        with args.teacher_rows.open() as source:
            summary["paired"] = paired_results(rows, (json.loads(line) for line in source if line.strip()))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(summary, indent=2) + "\n")
    if args.rows:
        args.rows.parent.mkdir(parents=True, exist_ok=True)
        args.rows.write_text("".join(json.dumps(row) + "\n" for row in rows))
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
