"""Deterministic fixed-corpus plans for offline Legend student training."""
from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import torch

from legend_cohort import COHORT, EPISODES, SEED_BASE


def check_collector_seeds(manifest, metadata):
    for collector in metadata.get('collectors', []):
        first, end = collector.get('seed_base'), collector.get('seed_next')
        if (type(first) is not int or type(end) is not int or not 0 <= first <= end <= 2**64
                or (first < SEED_BASE + EPISODES and end > SEED_BASE)):
            raise SystemExit(f'{manifest}: invalid collector interval or overlap with {COHORT}')


@dataclass(frozen=True)
class Group:
    epoch: int
    paths: tuple[Path, ...]
    rows: int
    steps_before: int
    steps_after: int
    end_epoch: bool


def student_inventory(paths, args):
    """Choose and hash a fixed subset once, even for an open-ended run."""
    paths = sorted(paths)
    if args.max_shards and args.max_shards < len(paths):
        np.random.default_rng([args.seed, 0]).shuffle(paths)
        paths = paths[:args.max_shards]
    inventory = []
    sizes = {}
    for path in paths:
        with path.open('rb') as f:
            digest = hashlib.file_digest(f, 'sha256').hexdigest()
        with np.load(path, allow_pickle=False) as data:
            sizes[path] = len(data['returns'])
        inventory.append((str(path), digest))
    if len({digest for _, digest in inventory}) != len(paths):
        raise SystemExit('duplicate student shard contents')
    return sizes, hashlib.sha256(json.dumps(inventory).encode()).hexdigest()


def append_epoch(plan, sizes, args):
    epoch = plan[-1].epoch + 1 if plan else 1
    steps = plan[-1].steps_after if plan else 0
    order = list(sizes)
    np.random.default_rng([args.seed, epoch]).shuffle(order)
    for i in range(0, len(order), args.mix_shards):
        group = tuple(order[i:i + args.mix_shards])
        rows = sum(sizes[p] for p in group)
        end = steps + math.ceil(rows / args.minibatch)
        plan.append(Group(epoch, group, rows, steps, end, i + len(group) == len(order)))
        steps = end


def student_plan(paths, args):
    sizes, signature = student_inventory(paths, args)
    plan = []
    for epoch in range(1, args.epochs + 1):
        append_epoch(plan, sizes, args)
    return plan, signature


def student_lr(step, total, peak, warmup):
    """Linear warmup, then constant for open-ended runs or cosine for fixed runs."""
    if step < warmup:
        return peak * (0.1 + 0.9 * step / warmup)
    if total is None:
        return peak
    fraction = (step - warmup) / max(1, total - 1 - warmup)
    return peak * (0.55 + 0.45 * math.cos(math.pi * fraction))


def restore_student(saved, model, optimizer, contract, plan, device):
    state = saved.get('student_state', {})
    if state.get('contract') != contract:
        raise SystemExit('student resume contract mismatch (inputs, configuration or checkpoint version)')
    cursor = state['completed_groups']
    if not 1 <= cursor <= len(plan) or state['steps'] != plan[cursor - 1].steps_after:
        raise SystemExit('invalid student resume cursor')
    model.policy.load_state_dict(saved['model']['state_dict'])
    model.battle_critic.load_state_dict(saved['ppo_battle_critic'])
    model.outside_critic.load_state_dict(saved['ppo_outside_critic'])
    adam = saved.get('ppo_optimizer')
    if not adam or not adam.get('state') or len(adam['state']) != state['adam_entries']:
        raise SystemExit('missing or incomplete student optimizer state')
    # Conditional heads can have fewer Adam updates than the shared trunk.
    for moments in adam['state'].values():
        if (not {'step', 'exp_avg', 'exp_avg_sq'} <= moments.keys()
                or not 0 < moments['step'].item() <= state['steps']):
            raise SystemExit('invalid student optimizer moments or step')
    if max(m['step'].item() for m in adam['state'].values()) != state['steps']:
        raise SystemExit('stale student optimizer state')
    optimizer.load_state_dict(adam)
    for param, moments in optimizer.state.items():
        if any(moments[k].shape != param.shape for k in ('exp_avg', 'exp_avg_sq')):
            raise SystemExit('invalid student optimizer moment shape')
    torch.set_rng_state(state['torch_rng'])
    if device.type == 'cuda':
        torch.cuda.set_rng_state(state['cuda_rng'], device)
    return cursor, tuple(state['best']), saved['history']
