#!/usr/bin/env python3
"""Paired Legend 12 evaluation of the frozen greedy policy and gated search."""
from __future__ import annotations

import argparse
import json
import math
import subprocess
from collections import Counter, defaultdict
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from probe_late_battle import Batch, BATTLE, git_head, load_frozen, sha256, write_json
from eval_legend_model import evaluate_campaigns, wilson
from legend_tree_search import Advisor, Inference, Reward, Root, log_policy


def gated_slots(obs, slots, legal, logits, battle_actions, cfg):
    for row, slot in enumerate(slots):
        if obs[slot, 0] != BATTLE or battle_actions[slot] not in cfg.root_steps:
            continue
        valid = logits[row, legal[slot]]
        if len(valid) > 1 and math.exp(float(log_policy(valid).max())) < cfg.tau:
            yield slot, valid


def run_arm(model, seeds, infer, cfg, advisor=None):
    stats = defaultdict(Counter)
    first_override = {}
    roots = []
    greedy = None

    def select(env, active, decisions, battle_actions, obs, legal):
        nonlocal roots, greedy
        slots = np.flatnonzero(active)
        logits, _ = infer(env, obs, legal, slots)
        greedy = np.full(len(active), -1, dtype=np.int32)
        greedy[slots] = logits.argmax(axis=1)
        actions = greedy.copy()
        roots = list(gated_slots(obs, slots, legal, logits, battle_actions, cfg))
        if advisor is not None and roots:
            search_roots = [Root(slot, obs[slot], legal[slot], valid, cfg,
                                 battle_actions[slot], decisions[slot]) for slot, valid in roots]
            advisor.search_roots(env, search_roots)
            for root in search_roots:
                if sum(edge.visits for edge in root.edges) != cfg.sims:
                    raise RuntimeError('root exceeded or underspent its rollout budget')
                actions[root.slot] = root.choose(cfg)
        return actions

    def record(_env, seed_buffer, active, decisions, battle_actions, obs, _legal, actions):
        for slot in np.flatnonzero(active & (obs[:, 0] == BATTLE)):
            stats[int(seed_buffer[slot])]['battle_decisions'] += 1
        for slot, _ in roots:
            seed = int(seed_buffer[slot])
            stats[seed]['eligible'] += 1
            if advisor is not None:
                stats[seed]['searched'] += 1
            if actions[slot] != greedy[slot]:
                stats[seed]['overrides'] += 1
                first_override.setdefault(seed, dict(decision_index=int(decisions[slot]),
                    battle_action_index=int(battle_actions[slot]), region=int(obs[slot, 1]),
                    encounter=int(obs[slot, 2]), greedy=int(greedy[slot]), chosen=int(actions[slot])))

    summary, rows = evaluate_campaigns(model, seeds, batch_size=cfg.batch_size, workers=cfg.workers,
        device=cfg.device, max_decisions=cfg.max_decisions, max_battle_actions=cfg.max_battle_actions,
        select_actions=select, on_decision=record)
    for row in rows:
        seed = row['seed']
        row.update({key: stats[seed][key] for key in ('battle_decisions', 'eligible', 'searched', 'overrides')},
                   first_override=first_override.get(seed))
    search_stats = {} if advisor is None else dict(advisor.stats)
    if sum(row['searched'] for row in rows) != search_stats.get('searched_decisions', 0):
        raise RuntimeError('campaign counters disagree with search counters')
    return rows, dict(seconds=summary['seconds'], **search_stats)


def summarize(pairs, cfg):
    total = len(pairs)
    cells = Counter((p['greedy']['result'] == 'victory', p['search']['result'] == 'victory') for p in pairs)
    both_win, greedy_only, search_only, neither = (cells[key] for key in ((True, True), (True, False),
                                                                         (False, True), (False, False)))
    draws = np.random.default_rng(cfg.analysis_seed).multinomial(
        total, [greedy_only / total, (both_win + neither) / total, search_only / total], cfg.bootstrap)
    low, high = np.quantile(100 * (draws[:, 2] - draws[:, 0]) / total, (0.025, 0.975)).tolist()
    discordant = greedy_only + search_only
    p = min(1.0, 2 * sum(math.comb(discordant, k) for k in range(min(greedy_only, search_only) + 1))
            / (2**discordant))
    arms = {}
    for name in ('greedy', 'search'):
        rows = [p[name] for p in pairs]
        outcomes = Counter(row['result'] for row in rows)
        arms[name] = dict(wins=outcomes['victory'], win_rate=outcomes['victory'] / total,
            wilson_95=wilson(outcomes['victory'], total), losses=outcomes['defeat'],
            truncated=outcomes['truncated'], cleared_histogram=dict(Counter(row['cleared'] for row in rows)),
            mean_cleared=float(np.mean([row['cleared'] for row in rows])),
            campaigns_searched=sum(row['searched'] > 0 for row in rows),
            campaigns_overridden=sum(row['overrides'] > 0 for row in rows),
            **{key: sum(row[key] for row in rows)
               for key in ('decisions', 'battle_decisions', 'eligible', 'searched', 'overrides')})
    if (arms['greedy']['searched'] or arms['greedy']['overrides'] or
            arms['search']['searched'] != arms['search']['eligible'] or not arms['search']['overrides']):
        raise RuntimeError('search ablation did not exercise its registered variable')
    mismatches = sum(not p['search']['overrides'] and any(p['search'][key] != p['greedy'][key]
                     for key in ('result', 'cleared', 'decisions')) for p in pairs)
    if mismatches:
        raise RuntimeError(f'{mismatches} no-override pairs diverged')
    return dict(paired_campaigns=total, **arms, both_win=both_win, neither_win=neither,
        search_only_win=search_only, greedy_only_win=greedy_only,
        win_gain_pp=100 * (search_only - greedy_only) / total, win_gain_ci95_pp=[low, high],
        exact_mcnemar_p=p, no_override_pair_mismatches=mismatches,
        win_gain_score=low if low > 0 else high if high < 0 else 0.0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('experiment', type=Path)
    action = parser.add_subparsers(dest='action', required=True)
    run = action.add_parser('shard')
    run.add_argument('name')
    run.add_argument('--device', required=True)
    action.add_parser('merge')
    args = parser.parse_args()
    spec_path = args.experiment / 'spec.json'
    spec = json.loads(spec_path.read_text())
    cfg = SimpleNamespace(**spec['config'])
    registry = Path(spec['seed_registry'])
    fingerprint = dict(code_commit=spec['commit'], runtime_commit=git_head(), spec_sha256=sha256(spec_path),
                       **{key: spec[key] for key in ('checkpoint_sha256', 'sim_library_sha256', 'seed_registry_sha256')})
    if sha256(registry) != spec['seed_registry_sha256']:
        raise RuntimeError('seed registry changed')
    if subprocess.check_output(['git', 'status', '--porcelain'], text=True).strip():
        raise RuntimeError('use a clean checkout for evaluation')
    splits = json.loads(registry.read_text())['splits']
    all_seeds = [seed for seeds in splits.values() for seed in seeds]
    if len(all_seeds) != cfg.episodes or len(set(all_seeds)) != cfg.episodes:
        raise RuntimeError('registered shards do not partition the requested campaigns')
    output = Path(spec['output'])
    output.mkdir(parents=True, exist_ok=True)
    if args.action == 'shard':
        if args.name not in splits:
            parser.error('unknown registered shard')
        destination = output / f'{args.name}.json'
        if destination.exists():
            parser.error('shard has already published its result')
        seeds = splits[args.name]
        cfg.device = args.device
        torch.set_num_threads(cfg.threads)
        model, payload = load_frozen(spec, cfg.device)
        slots = min(cfg.batch_size, len(seeds))
        # Use the same reference inference in both arms and in scratch forks.
        inference = Inference(model, cfg.device, slots, use_fast=False)
        print(f'{args.name}: greedy {len(seeds)} campaigns', flush=True)
        greedy, greedy_stats = run_arm(model, seeds, inference, cfg)
        capacity = slots * min(cfg.k, cfg.sims)
        print(f'{args.name}: gated search {len(seeds)} campaigns', flush=True)
        with Batch(np.zeros(capacity, dtype=np.uint64), workers=cfg.scratch_workers,
                   scenario='legend-full-random') as scratch:
            advisor = Advisor(scratch, capacity, inference, Reward.from_checkpoint(payload), cfg)
            searched, search_stats = run_arm(model, seeds, inference, cfg, advisor)
        pairs = [dict(seed=seed, greedy=g, search=s) for seed, g, s in zip(seeds, greedy, searched, strict=True)]
        write_json(destination, dict(**fingerprint, shard=args.name, pairs=pairs,
            greedy_stats=greedy_stats, search_stats=search_stats, torch_version=torch.__version__,
            gpu_uuid=str(torch.cuda.get_device_properties(cfg.device).uuid)))
        print(f'{args.name}: wrote {destination}', flush=True)
        return

    if (output / 'eval.json').exists():
        parser.error('merged result already exists')
    pairs, shard_stats = [], {}
    for shard, seeds in splits.items():
        path = output / f'{shard}.json'
        record = json.loads(path.read_text())
        if any(record[key] != value for key, value in fingerprint.items()) or record['shard'] != shard:
            raise RuntimeError(f'{shard} provenance mismatch')
        if any([pair[key]['seed'] for pair in record['pairs']] != seeds for key in ('greedy', 'search')):
            raise RuntimeError(f'{shard} campaign order or coverage mismatch')
        if [pair['seed'] for pair in record['pairs']] != seeds:
            raise RuntimeError(f'{shard} pair IDs do not match the registry')
        pairs.extend(record['pairs'])
        shard_stats[shard] = {key: record[key] for key in ('greedy_stats', 'search_stats', 'torch_version', 'gpu_uuid')}
        shard_stats[shard]['sha256'] = sha256(path)
    result = summarize(pairs, cfg)
    metrics = output / 'metrics.jsonl'
    temporary = metrics.with_suffix('.tmp')
    with temporary.open('w') as stream:
        for pair in pairs:
            stream.write(json.dumps(pair, separators=(',', ':'), allow_nan=False) + '\n')
    temporary.replace(metrics)
    write_json(output / 'eval.json', dict(**fingerprint, **result, shard_stats=shard_stats,
                                         metrics_sha256=sha256(metrics)))


if __name__ == '__main__':
    main()
