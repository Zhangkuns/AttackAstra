#!/usr/bin/env python3
"""Synchronous, on-policy AlphaDefect-style PPO for random-roster Legend 12."""

from __future__ import annotations

import argparse
from collections import Counter
import copy
from dataclasses import dataclass, field
import glob
import json
from pathlib import Path
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from astrals import Batch, Status
from eval_legend_model import (BATTLE, CAMP, DRAFT, VICTORY, cleared, evaluate_campaigns,
                               MAX_BATTLE_ACTIONS, MAX_DECISIONS)
from fast_entity_v2 import FastPPORunner, fast_gpu_enabled
from offline_data import load_dataset
from train_offline import checkpoint_model, load_checkpoint, metrics_path, save_checkpoint, selection_key

MICRO_LAMBDA = MACRO_LAMBDA = 0.95
CLIP = 0.2
EPOCHS = 2
KL_LIMIT = 1.5 * 0.02
BATTLE_ENTROPY = 0.01
OUTSIDE_ENTROPY = 0.05
LIVE_PHASES = (BATTLE, CAMP, DRAFT)
REGISTRY = Path(__file__).resolve().parents[1] / "docs/offline-training/preregistration.json"
DEFAULT_SEED_BASE = 20_000_000_000_000


def scheduled_lr(step: int, base_lr: float, warmup_updates: int) -> float:
    """Linearly warm up LR from 0.1 * base_lr to 1.0 * base_lr over warmup_updates steps."""
    if warmup_updates <= 0 or step >= warmup_updates:
        return float(base_lr)
    frac = max(0.0, float(step)) / float(warmup_updates)
    return float(base_lr) * (0.1 + 0.9 * frac)


def export_optimizer_state(optimizer: torch.optim.Optimizer) -> dict:
    """Return a CPU-resident, pickle-safe copy of optimizer.state_dict()."""
    raw = optimizer.state_dict()
    state_out = {}
    for k, v in raw.get("state", {}).items():
        if isinstance(v, dict):
            state_out[k] = {
                sk: (sv.detach().cpu().clone() if torch.is_tensor(sv) else copy.deepcopy(sv))
                for sk, sv in v.items()
            }
        else:
            state_out[k] = copy.deepcopy(v)
    groups_out = []
    for g in raw.get("param_groups", []):
        g_copy = {}
        for gk, gv in g.items():
            if gk == "lr" and torch.is_tensor(gv):
                g_copy[gk] = float(gv.item())
            elif torch.is_tensor(gv):
                g_copy[gk] = gv.detach().cpu().clone()
            else:
                g_copy[gk] = copy.deepcopy(gv)
        groups_out.append(g_copy)
    return {"state": state_out, "param_groups": groups_out}


def restore_optimizer_state(
    optimizer: torch.optim.Optimizer,
    saved_state: dict,
    *,
    device: str | torch.device,
    base_lr: float,
    lr_tensor: torch.Tensor | None = None,
) -> bool:
    """Restore Adam state_dict onto target device while preserving target group settings.

    Returns True if non-empty optimizer state was restored, False otherwise.
    """
    if not isinstance(saved_state, dict) or not saved_state.get("state"):
        return False
    saved_groups = saved_state.get("param_groups")
    if not isinstance(saved_groups, list) or len(saved_groups) != len(optimizer.param_groups):
        return False
    for sg, tg in zip(saved_groups, optimizer.param_groups):
        if len(sg.get("params", ())) != len(tg.get("params", ())):
            return False
    sd = copy.deepcopy(saved_state)
    merged_groups = []
    for sg, tg in zip(sd["param_groups"], optimizer.param_groups):
        merged = {k: v for k, v in tg.items() if k != "params"}
        merged["params"] = list(sg["params"])
        merged["lr"] = lr_tensor if lr_tensor is not None else float(base_lr)
        merged_groups.append(merged)
    sd["param_groups"] = merged_groups
    optimizer.load_state_dict(sd)
    dev = torch.device(device)
    step_on_dev = lr_tensor is not None or any(
        bool(g.get("capturable", False)) or bool(g.get("fused", False))
        for g in optimizer.param_groups
    )
    for p, st in optimizer.state.items():
        for k, v in list(st.items()):
            if torch.is_tensor(v):
                if k == "step":
                    st[k] = v.to(device=dev if step_on_dev else torch.device("cpu"), dtype=torch.float32)
                else:
                    st[k] = v.to(device=p.device, dtype=p.dtype)
    if lr_tensor is not None:
        for g in optimizer.param_groups:
            g["lr"] = lr_tensor
    return True


class DynamicSeedGenerator:
    """Generates fresh sequential u64 seeds while skipping excluded seeds/ranges."""

    def __init__(
        self,
        seed_base: int,
        *,
        excluded: set[int] | frozenset[int] = frozenset(),
        reserved_ranges: tuple[tuple[int, int], ...] = (),
    ) -> None:
        if not (0 <= int(seed_base) < 2**64):
            raise ValueError(f"seed_base must be a uint64, got {seed_base}")
        self._next = int(seed_base)
        self._excluded = {int(s) for s in excluded}
        self._reserved_ranges = tuple((int(lo), int(hi)) for lo, hi in reserved_ranges)
        self.generated = 0

    def _is_forbidden(self, seed: int) -> bool:
        if seed in self._excluded:
            return True
        for lo, hi in self._reserved_ranges:
            if lo <= seed < hi:
                return True
        return False

    def next_batch(self, count: int) -> list[int]:
        if count < 0:
            raise ValueError("count must be non-negative")
        out: list[int] = []
        while len(out) < count:
            if self._next >= 2**64:
                raise OverflowError("dynamic u64 seed space exhausted")
            s = self._next
            self._next += 1
            if self._is_forbidden(s):
                continue
            out.append(s)
        self.generated += count
        return out


def battle_pass_counts(eval_summary: dict, total_battles: int = 12) -> list[int]:
    """Return cumulative pass counts [b1, b2, ..., b12] from an eval summary."""
    hist = eval_summary.get("cleared_histogram") or {}
    counts = [0] * total_battles
    for cleared_k, n in hist.items():
        k = int(cleared_k)
        c = int(n)
        for b in range(min(k, total_battles)):
            counts[b] += c
    return counts


def gae(values, rewards, lam, bootstrap):
    """AlphaDefect's scalar GAE at gamma=1, with an explicit successor value."""
    delta = rewards + np.append(values[1:], bootstrap) - values
    advantages = np.empty(len(values), np.float32)
    carry = 0.0
    for i in range(len(values) - 1, -1, -1):
        carry = delta[i] + lam * carry
        advantages[i] = carry
    return advantages


def dual_gae(values, rewards, outside, *, bootstrap, next_outside):
    """Replace outside rows with GAE on the chain of outside decisions.

    For a missing successor, use the last known decision as a bootstrap and
    exclude its own target. An unfinished outside interval requires an outside
    successor. When absent, stop that chain at the last known outside decision.
    """
    simple_end = len(values) - (bootstrap is None)
    advantages = np.full(len(values), np.nan, np.float32)
    if simple_end:
        advantages[:simple_end] = gae(values[:simple_end], rewards[:simple_end], MICRO_LAMBDA,
                                      values[-1] if bootstrap is None else bootstrap)
    indices = np.flatnonzero(outside)
    if len(indices):
        prefix = np.concatenate(([0.0], np.cumsum(rewards, dtype=np.float64)))
        if next_outside and bootstrap is not None:
            ends = np.append(indices[1:], len(values))
            advantages[indices] = gae(values[indices], prefix[ends] - prefix[indices],
                                      MACRO_LAMBDA, bootstrap)
        else:
            starts, ends = indices[:-1], indices[1:]
            advantages[indices[-1]] = np.nan
            if len(starts):
                advantages[starts] = gae(values[starts], prefix[ends] - prefix[starts],
                                         MACRO_LAMBDA, values[indices[-1]])
    return advantages, advantages + values


class PPOPolicy(nn.Module):
    def __init__(
        self,
        policy,
        critic_state=None,
        *,
        dual_critic: bool = False,
        battle_critic_state=None,
        outside_critic_state=None,
    ):
        super().__init__()
        self.policy = policy
        self.dual_critic = bool(dual_critic)
        backbone = policy.backbone
        width = backbone.value_trunk[0].out_features if policy.module_name == "entity_v2" else backbone.width
        if self.dual_critic:
            self.battle_critic = nn.Linear(width, 1)
            self.outside_critic = nn.Linear(width, 1)
            for head in (self.battle_critic, self.outside_critic):
                nn.init.zeros_(head.weight)
                nn.init.zeros_(head.bias)
            if battle_critic_state is not None and outside_critic_state is not None:
                self.battle_critic.load_state_dict(battle_critic_state)
                self.outside_critic.load_state_dict(outside_critic_state)
            elif critic_state is not None:
                # Backward-compatible migration from a legacy single-head critic checkpoint.
                self.battle_critic.load_state_dict(critic_state)
                self.outside_critic.load_state_dict(critic_state)
            self.critic = None
        else:
            # Return regression shares the value trunk and preserves the BC auxiliary heads.
            self.critic = nn.Linear(width, 1)
            nn.init.zeros_(self.critic.weight)
            nn.init.zeros_(self.critic.bias)
            if critic_state is not None:
                self.critic.load_state_dict(critic_state)
            self.battle_critic = None
            self.outside_critic = None

    def critic_value(self, obs: torch.Tensor, hidden: torch.Tensor) -> torch.Tensor:
        if self.dual_critic:
            battle_val = self.battle_critic(hidden)
            outside_val = self.outside_critic(hidden)
            is_battle = (obs[:, 0] == BATTLE).unsqueeze(-1)
            return torch.where(is_battle, battle_val, outside_val).squeeze(-1)
        return self.critic(hidden).squeeze(-1)

    def forward(self, obs, legal):
        output = self.policy(obs, legal)
        return output.logits.masked_fill(~legal, -torch.inf), self.critic_value(obs, output.hidden)


@dataclass(frozen=True)
class BattleStart:
    seed: int
    prefix: tuple
    first: object


@dataclass(frozen=True)
class BattleSnapshot:
    seed: int
    prefix_actions: np.ndarray
    battle_id: int


class SnapshotPool:
    """Indexed collection of mid/late-battle snapshots with uniform or battle-balanced sampling."""

    def __init__(self, snapshots: list[BattleSnapshot]) -> None:
        if not snapshots:
            raise ValueError("SnapshotPool requires at least one snapshot")
        self.snapshots = list(snapshots)
        by_battle: dict[int, list[BattleSnapshot]] = {}
        for snap in self.snapshots:
            by_battle.setdefault(snap.battle_id, []).append(snap)
        self.by_battle = {bid: by_battle[bid] for bid in sorted(by_battle)}
        self.battle_ids = list(self.by_battle.keys())
        self.seeds = {snap.seed for snap in self.snapshots}

    def __len__(self) -> int:
        return len(self.snapshots)

    def battle_counts(self) -> dict[int, int]:
        return {bid: len(items) for bid, items in self.by_battle.items()}

    def sample(
        self,
        count: int,
        rng: np.random.Generator,
        *,
        weight_mode: str = "balanced",
    ) -> list[BattleSnapshot]:
        if count <= 0:
            return []
        if weight_mode == "uniform":
            indices = rng.integers(0, len(self.snapshots), size=count)
            return [self.snapshots[int(i)] for i in indices]
        if weight_mode == "balanced":
            bucket_indices = rng.integers(0, len(self.battle_ids), size=count)
            out: list[BattleSnapshot] = []
            for bi in bucket_indices:
                bucket = self.by_battle[self.battle_ids[int(bi)]]
                out.append(bucket[int(rng.integers(0, len(bucket)))])
            return out
        raise ValueError(f"unknown snapshot weight_mode {weight_mode!r}")


def _resolve_npz_paths(paths) -> list[Path]:
    if isinstance(paths, (str, Path)):
        raw_items = [paths]
    else:
        raw_items = list(paths)
    resolved: list[Path] = []
    seen: set[Path] = set()
    for item in raw_items:
        p = Path(item)
        if p.is_dir():
            candidates = sorted(p.glob("*.npz"))
        elif any(ch in str(item) for ch in "*?["):
            candidates = sorted(Path(m) for m in glob.glob(str(item)))
        else:
            candidates = [p] if p.exists() else []
        for cand in candidates:
            if cand.is_dir():
                for nested in sorted(cand.glob("*.npz")):
                    key = nested.resolve()
                    if key not in seen:
                        seen.add(key)
                        resolved.append(nested)
            elif cand.suffix == ".npz":
                key = cand.resolve()
                if key not in seen:
                    seen.add(key)
                    resolved.append(cand)
    if not resolved:
        raise FileNotFoundError(f"no .npz shards found for {raw_items!r}")
    return resolved


def load_npz_battle_snapshots(
    paths,
    *,
    min_battle: int = 1,
    held_out_seeds: set[int] | frozenset[int] = frozenset(),
) -> list[BattleSnapshot]:
    """Load battle-start action prefixes from legend-p5-v1 .npz shards."""
    held_out = {int(s) for s in held_out_seeds}
    min_battle = int(min_battle)
    npz_files = _resolve_npz_paths(paths)
    snapshots: list[BattleSnapshot] = []
    for path in npz_files:
        with np.load(path, allow_pickle=False) as z:
            meta = json.loads(str(z["metadata"]))
            rows = meta.get("rows")
            if not isinstance(rows, list):
                raise ValueError(f"{path}: missing metadata.rows")
            obs_head = np.asarray(z["obs"][:, :3], dtype=np.int16)
            actual = np.asarray(z["actual"], dtype=np.int32)
        total_decisions = sum(int(r["decisions"]) for r in rows)
        if total_decisions != len(obs_head) or total_decisions != len(actual):
            raise ValueError(
                f"{path}: row decisions sum ({total_decisions}) != obs/actual length ({len(obs_head)}/{len(actual)})"
            )
        off = 0
        for row in rows:
            seed = int(row["seed"])
            if seed in held_out:
                raise ValueError(f"snapshot shard {path} contains held-out seed {seed}")
            d = int(row["decisions"])
            if d <= 0:
                continue
            ep_phases = obs_head[off : off + d, 0]
            ep_regions = obs_head[off : off + d, 1]
            ep_encs = obs_head[off : off + d, 2]
            is_battle = ep_phases == BATTLE
            prev_battle = np.empty(d, dtype=bool)
            prev_battle[0] = False
            if d > 1:
                prev_battle[1:] = is_battle[:-1]
            for idx in np.flatnonzero(is_battle & (~prev_battle)):
                i = int(idx)
                bid = int(ep_regions[i]) * 3 + int(ep_encs[i])
                if bid >= min_battle:
                    prefix = np.asarray(actual[off : off + i], dtype=np.int32).copy()
                    snapshots.append(BattleSnapshot(seed=seed, prefix_actions=prefix, battle_id=bid))
            off += d
    return snapshots


def replay_snapshots(env, snapshots: list[BattleSnapshot], obs, legal, *, offset: int = 0):
    """Fast-replay integer action prefixes for snapshot slots [offset : offset + len(snapshots)]."""
    n_snap = len(snapshots)
    if n_snap == 0:
        return obs, legal
    total_slots = obs.shape[0]
    if offset < 0 or offset + n_snap > total_slots:
        raise ValueError(f"invalid snapshot slice [{offset}:{offset + n_snap}] for {total_slots} slots")
    max_len = max((len(snap.prefix_actions) for snap in snapshots), default=0)
    if max_len > 0:
        action_mat = np.full((max_len, total_slots), -1, dtype=np.int32)
        for j, snap in enumerate(snapshots):
            pref = snap.prefix_actions
            if len(pref):
                action_mat[:len(pref), offset + j] = pref
        expected_status = np.where(action_mat == -1, Status.SKIPPED, Status.OK)
        for t in range(max_len):
            obs, legal, result = env.step(action_mat[t])
            if not np.array_equal(result[:, 3], expected_status[t]):
                raise RuntimeError(f"invalid snapshot replay step at t={t}")
    snap_obs = obs[offset : offset + n_snap]
    snap_bids = snap_obs[:, 1].astype(np.int32) * 3 + snap_obs[:, 2].astype(np.int32)
    expected_bids = np.array([snap.battle_id for snap in snapshots], dtype=np.int32)
    if not np.all(snap_obs[:, 0] == BATTLE) or not np.array_equal(snap_bids, expected_bids):
        raise RuntimeError("snapshot replay did not land in expected BATTLE phase and battle_id")
    if not legal[offset : offset + n_snap].any(axis=1).all():
        raise RuntimeError("snapshot replay landed with no legal action")
    return obs, legal


def training_starts(episodes, train_seeds):
    """Use the first observed decision of each recorded training battle."""
    starts = []
    for episode in episodes:
        if episode.split != "train":
            continue
        if episode.campaign_seed not in train_seeds:
            raise ValueError("single-battle source contains an unregistered training seed")
        for i, row in enumerate(episode.decisions):
            if row.phase == "battle" and (i == 0 or episode.decisions[i - 1].phase != "battle"):
                starts.append(BattleStart(episode.campaign_seed, tuple(episode.decisions[:i]), row))
    return starts


def replay_starts(env, starts, obs, legal):
    def check(slot, row):
        if not np.array_equal(obs[slot], row.obs) or tuple(np.flatnonzero(legal[slot])) != row.legal:
            raise RuntimeError(f"single-battle replay diverged at {row.episode_id}/{row.index}")

    for i in range(max(len(start.prefix) for start in starts)):
        actions = np.full(len(starts), -1, dtype=np.int32)
        for slot, start in enumerate(starts):
            if i < len(start.prefix):
                row = start.prefix[i]
                check(slot, row)
                actions[slot] = row.action
        obs, legal, result = env.step(actions)
        if not np.array_equal(result[:, 3], np.where(actions == -1, Status.SKIPPED, Status.OK)):
            raise RuntimeError("invalid single-battle replay step")
    for slot, start in enumerate(starts):
        check(slot, start.first)
    return obs, legal


@dataclass
class Segment:
    observations: list = field(default_factory=list)
    masks: list = field(default_factory=list)
    actions: list = field(default_factory=list)
    log_probs: list = field(default_factory=list)
    values: list = field(default_factory=list)
    rewards: list = field(default_factory=list)
    boundary: str = ""
    successor_obs: np.ndarray | None = None
    successor_mask: np.ndarray | None = None
    bootstrap: float | None = None

    def append(self, obs, legal, action, log_prob, value):
        self.observations.append(obs.copy())
        self.masks.append(legal.copy())
        self.actions.append(int(action))
        self.log_probs.append(float(log_prob))
        self.values.append(float(value))

    def targets(self):
        outside = np.asarray(self.observations)[:, 0] != BATTLE
        aligned = self.boundary == "terminal" or (
            self.successor_obs is not None and self.successor_obs[0] in (DRAFT, CAMP))
        return dual_gae(np.asarray(self.values, dtype=np.float32),
                        np.asarray(self.rewards, dtype=np.float32), outside,
                        bootstrap=self.bootstrap, next_outside=aligned)


def inputs(obs, mask, device):
    return (torch.as_tensor(obs, dtype=torch.long, device=device),
            torch.as_tensor(mask, dtype=torch.bool, device=device))


@torch.no_grad()
def collect(model, seeds, args, *, starts=None, snapshots=None):
    """Finish the selected live slots under one frozen behavior policy."""
    if starts is not None and snapshots is not None:
        raise ValueError("starts and snapshots cannot both be set")
    model.eval()
    count = len(seeds)
    n_snap = len(snapshots) if snapshots is not None else 0
    n_camp = count - n_snap
    if n_camp < 0:
        raise ValueError("more snapshots than rollout slots")
    if snapshots is not None and [int(s) for s in seeds[n_camp:]] != [snap.seed for snap in snapshots]:
        raise ValueError("snapshot seeds must match trailing rollout seeds")
    is_snap = np.zeros(count, dtype=bool)
    if n_snap:
        is_snap[n_camp:] = True
    active = np.ones(count, dtype=bool)
    steps = np.zeros(count, dtype=int)
    battle_steps = np.zeros(count, dtype=int)
    live = [Segment() for _ in seeds]
    segments = []
    stats = Counter()
    battle_timeout_as_defeat = bool(getattr(args, "battle_timeout_as_defeat", False))
    battle_timeout_penalty = float(getattr(args, "battle_timeout_penalty", -1.0))
    xp_reward_scale = float(getattr(args, "xp_reward_scale", 0.0))
    xp_reward_cap = float(getattr(args, "xp_reward_cap", 100.0))
    use_xp_reward = starts is None and xp_reward_scale > 0.0
    xp_reward_sum = 0.0
    with Batch(np.asarray(seeds, dtype=np.uint64), workers=args.workers, scenario="legend-full-random") as env:
        obs, legal = env.observe()
        if starts is not None:
            obs, legal = replay_starts(env, starts, obs, legal)
            init_clears = np.array([cleared(s.first.obs) for s in starts], dtype=np.int32)
        elif snapshots is not None:
            obs, legal = replay_snapshots(env, snapshots, obs, legal, offset=n_camp)
            init_clears = np.zeros(count, dtype=np.int32)
            init_clears[n_camp:] = np.array([snap.battle_id for snap in snapshots], dtype=np.int32)
        else:
            init_clears = np.zeros(count, dtype=np.int32)
        while active.any():
            slots = np.flatnonzero(active)
            phase = obs[:, 0].copy()
            battle = phase == BATTLE
            old_clear = [cleared(obs[slot]) for slot in slots]
            before_xp = obs[:, 4].astype(np.int32, copy=True) if use_xp_reward else None
            if not np.isin(phase[active], LIVE_PHASES).all() or not legal[active].any(axis=1).all():
                raise RuntimeError("active rollout slot has no decision")
            logits, values = model(*inputs(obs[active], legal[active], args.device))
            dist = torch.distributions.Categorical(logits=logits)
            action = dist.sample()
            actions = np.full(count, -1, np.int32)
            actions[slots] = action.cpu().numpy()
            for slot, lp, value in zip(slots, dist.log_prob(action).cpu().numpy(), values.cpu().numpy()):
                live[slot].append(obs[slot], legal[slot], actions[slot], lp, value)
            steps[active] += 1
            battle_steps[~battle] = 0
            battle_steps[active & battle] += 1
            obs, legal, result = env.step(actions)
            if not np.array_equal(result[:, 3], np.where(active, Status.OK, Status.SKIPPED)):
                raise RuntimeError("unexpected native rollout status")
            after_xp = obs[:, 4].astype(np.int32, copy=True) if use_xp_reward else None
            boot_slots = []
            for slot, before in zip(slots, old_clear):
                segment = live[slot]
                after = cleared(obs[slot])
                next_phase = obs[slot, 0]
                native_terminal = bool(result[slot, 1])
                native_truncated = bool(result[slot, 2])
                battle_end = battle[slot] and (native_terminal or next_phase == CAMP)
                terminal = native_terminal or (starts is not None and battle_end)
                battle_timeout = (not terminal) and (
                    native_truncated or (next_phase == BATTLE and battle_steps[slot] >= args.max_battle_actions)
                )
                decision_truncated = (not terminal) and (not battle_timeout) and (steps[slot] >= args.max_decisions)
                truncated = battle_timeout or decision_truncated
                timeout_defeat = battle_timeout and battle_timeout_as_defeat
                is_term_like = terminal or timeout_defeat
                cut = (starts is None and args.segment_steps > 0 and next_phase == CAMP
                       and battle[slot] and len(segment.actions) >= args.segment_steps)
                if starts is not None:
                    reward = (1.0 if after > before else -1.0) if battle_end else 0.0
                else:
                    reward = args.clear_reward * (after - before) + float(result[slot, 0])
                    if use_xp_reward and after > before:
                        delta_xp = max(0, int(after_xp[slot]) - int(before_xp[slot]))
                        xp_bonus = xp_reward_scale * min(float(delta_xp), xp_reward_cap)
                        reward += xp_bonus
                        xp_reward_sum += xp_bonus
                if timeout_defeat:
                    reward += battle_timeout_penalty
                segment.rewards.append(reward)
                if terminal or truncated or cut:
                    segment.boundary = "terminal" if is_term_like else "truncated" if truncated else "segment"
                    if is_term_like:
                        segment.bootstrap = 0.0
                    if terminal:
                        won = int((after > before) if starts is not None else result[slot, 0] > 0)
                        stats["wins"] += won
                        if is_snap[slot]:
                            stats["snapshot_wins"] += won
                        else:
                            stats["campaign_wins"] += won
                    if next_phase in LIVE_PHASES and legal[slot].any():
                        segment.successor_obs = obs[slot].copy()
                        segment.successor_mask = legal[slot].copy()
                        if not is_term_like:
                            boot_slots.append((slot, segment))
                    segments.append(segment)
                    if terminal or truncated:
                        active[slot] = False
                        stats["truncated"] += int(truncated)
                        stats["battle_timeouts"] += int(battle_timeout)
                        slot_clears = int(after) - int(init_clears[slot])
                        stats["clears"] += slot_clears
                        if is_snap[slot]:
                            stats["snapshot_clears"] += slot_clears
                        else:
                            stats["campaign_clears"] += slot_clears
                    else:
                        live[slot] = Segment()
            if boot_slots:
                indices = [slot for slot, _ in boot_slots]
                _, bootstrap = model(*inputs(obs[indices], legal[indices], args.device))
                for (_, segment), value in zip(boot_slots, bootstrap.cpu().numpy()):
                    segment.bootstrap = float(value)
    for k in ("wins", "clears", "truncated", "battle_timeouts",
              "campaign_wins", "campaign_clears", "snapshot_wins", "snapshot_clears"):
        stats.setdefault(k, 0)
    stats.update(
        steps=int(steps.sum()),
        segments=len(segments),
        episodes=count,
        campaign_episodes=n_camp,
        snapshot_episodes=n_snap,
        intermediate_segments=sum(s.boundary == "segment" for s in segments),
        xp_reward_sum=float(xp_reward_sum),
    )
    return segments, dict(stats)


def normalize(advantages, outside):
    normalized = advantages.copy()
    for group in (outside, ~outside):
        if group.any():
            values = advantages[group]
            normalized[group] = (values - values.mean()) / (values.std() + 1e-8)
    return normalized


def update(model, optimizer, segments, args, rng, *, warmup_updates: int = 0, total_updates: int = 0):
    obs = np.concatenate([s.observations for s in segments])
    legal = np.concatenate([s.masks for s in segments])
    actions = np.concatenate([s.actions for s in segments])
    old_lp = np.concatenate([s.log_probs for s in segments]).astype(np.float32)
    advantages, returns = map(np.concatenate, zip(*(s.targets() for s in segments)))
    valid = np.isfinite(advantages) & np.isfinite(returns)
    if not valid.any():
        raise RuntimeError("rollout has no usable value targets")
    outside = obs[valid, 0] != BATTLE
    advantages = normalize(advantages[valid], outside)
    data = (*inputs(obs[valid], legal[valid], args.device),
            *(torch.as_tensor(a, device=args.device) for a in
              (actions[valid], old_lp[valid], advantages, returns[valid])))
    # Keep dropout disabled for both behavior sampling and likelihood evaluation.
    model.eval()
    updates = 0
    current_lr = float(args.lr)
    for epoch in range(EPOCHS):
        permutation = rng.permutation(len(outside))
        total = np.zeros(4)
        minibatches = 0
        for start in range(0, len(outside), args.minibatch):
            idx = torch.as_tensor(permutation[start:start + args.minibatch], device=args.device)
            o, mask, action, behavior_lp, advantage, target = (a[idx] for a in data)
            logits, value = model(o, mask)
            dist = torch.distributions.Categorical(logits=logits)
            log_ratio = dist.log_prob(action) - behavior_lp
            ratio = log_ratio.exp()
            policy_loss = -torch.minimum(ratio * advantage, ratio.clamp(1 - CLIP, 1 + CLIP) * advantage).mean()
            value_loss = F.mse_loss(value, target)
            entropy = dist.entropy()
            entropy_weight = torch.where(o[:, 0] == BATTLE, BATTLE_ENTROPY, OUTSIDE_ENTROPY)
            loss = policy_loss + 0.5 * value_loss - (entropy_weight * entropy).mean()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            if warmup_updates > 0 and total_updates <= warmup_updates:
                current_lr = scheduled_lr(total_updates, args.lr, warmup_updates)
                for group in optimizer.param_groups:
                    if torch.is_tensor(group["lr"]):
                        group["lr"].fill_(current_lr)
                    else:
                        group["lr"] = current_lr
            optimizer.step()
            with torch.no_grad():
                kl = (torch.expm1(log_ratio) - log_ratio).mean()
                total += torch.stack((policy_loss, value_loss, entropy.mean(), kl)).cpu().numpy()
            updates += 1
            total_updates += 1
            minibatches += 1
        averages = total / minibatches
        if averages[-1] > KL_LIMIT:
            break
    return dict(zip(("policy_loss", "value_mse", "entropy", "approx_kl"), map(float, averages)),
                epochs=epoch + 1, optimizer_steps=updates, lr=current_lr,
                outside_rows=int(outside.sum()), battle_rows=int((~outside).sum()),
                excluded_rows=int((~valid).sum()))


@dataclass
class FastSegment:
    row_ids: np.ndarray
    phases: np.ndarray
    actions: np.ndarray
    log_probs: np.ndarray
    values: np.ndarray
    rewards: np.ndarray
    boundary: str = ""
    successor_phase: int = -1
    bootstrap: float | None = None

    def targets(self):
        outside = self.phases != BATTLE
        aligned = self.boundary == "terminal" or self.successor_phase in (DRAFT, CAMP)
        return dual_gae(
            self.values.astype(np.float32, copy=False),
            self.rewards.astype(np.float32, copy=False),
            outside,
            bootstrap=self.bootstrap,
            next_outside=aligned,
        )


def _cleared_vec(obs: np.ndarray) -> np.ndarray:
    phase = obs[:, 0]
    return np.where(
        phase == VICTORY,
        12,
        np.minimum(12, obs[:, 1].astype(np.int32) * 3 + obs[:, 2].astype(np.int32) + (phase == CAMP)),
    )


@torch.no_grad()
def collect_fast(runner: FastPPORunner, env: Batch, seeds, args, *, starts=None, snapshots=None):
    """GPU-slab + CUDA-Graphed synchronous rollout with vectorized bookkeeping."""
    if starts is not None and snapshots is not None:
        raise ValueError("starts and snapshots cannot both be set")
    count = len(seeds)
    n_snap = len(snapshots) if snapshots is not None else 0
    n_camp = count - n_snap
    if n_camp < 0:
        raise ValueError("more snapshots than rollout slots")
    if snapshots is not None and [int(s) for s in seeds[n_camp:]] != [snap.seed for snap in snapshots]:
        raise ValueError("snapshot seeds must match trailing rollout seeds")
    is_snap = np.zeros(count, dtype=bool)
    if n_snap:
        is_snap[n_camp:] = True
    active = np.ones(count, dtype=bool)
    steps = np.zeros(count, dtype=np.int32)
    battle_steps = np.zeros(count, dtype=np.int32)
    seg_start = np.zeros(count, dtype=np.int32)
    seg_len = np.zeros(count, dtype=np.int32)
    pending_cut: dict[int, FastSegment] = {}
    trunc_boots: list[tuple[np.ndarray, np.ndarray, FastSegment]] = []
    segments: list[FastSegment] = []
    stats = Counter()
    battle_timeout_as_defeat = bool(getattr(args, "battle_timeout_as_defeat", False))
    battle_timeout_penalty = float(getattr(args, "battle_timeout_penalty", -1.0))
    xp_reward_scale = float(getattr(args, "xp_reward_scale", 0.0))
    xp_reward_cap = float(getattr(args, "xp_reward_cap", 100.0))
    use_xp_reward = starts is None and xp_reward_scale > 0.0
    xp_reward_sum = 0.0

    max_t = args.max_decisions + 1
    hist_row_id = np.empty((max_t, count), dtype=np.int32)
    hist_phase = np.empty((max_t, count), dtype=np.int8)
    hist_act = np.empty((max_t, count), dtype=np.int32)
    hist_lp = np.empty((max_t, count), dtype=np.float32)
    hist_val = np.empty((max_t, count), dtype=np.float32)
    hist_rew = np.empty((max_t, count), dtype=np.float32)

    obs, legal = env.reset(np.asarray(seeds, dtype=np.uint64))
    if starts is not None:
        obs, legal = replay_starts(env, starts, obs, legal)
        init_clears = np.array([cleared(s.first.obs) for s in starts], dtype=np.int32)
    elif snapshots is not None:
        obs, legal = replay_snapshots(env, snapshots, obs, legal, offset=n_camp)
        init_clears = np.zeros(count, dtype=np.int32)
        init_clears[n_camp:] = np.array([snap.battle_id for snap in snapshots], dtype=np.int32)
    else:
        init_clears = np.zeros(count, dtype=np.int32)

    cursor = 0
    step_t = 0
    while active.any():
        phase = obs[:, 0].copy()
        battle = phase == BATTLE
        live_ok = (phase == BATTLE) | (phase == CAMP) | (phase == DRAFT)
        # 592 == 74 * 8: view as uint64 for an 8x faster non-empty legal check without copying.
        has_legal = (legal.view(np.uint64) != 0).any(axis=1)
        if not live_ok[active].all() or not has_legal[active].all():
            raise RuntimeError("active rollout slot has no decision")
        before_all = _cleared_vec(obs)
        before_xp = obs[:, 4].astype(np.int32, copy=True) if use_xp_reward else None

        active_slots = np.flatnonzero(active)
        n_act = len(active_slots)
        actions_all, lps_all, vals_all, s_obs_gpu, s_legal_gpu, compacted = runner.sample_all(
            obs, legal, active, active_slots
        )

        # Fill cut-segment bootstraps from the exact value of their next-step successor obs.
        if pending_cut:
            for slot, seg_c in pending_cut.items():
                seg_c.bootstrap = float(vals_all[slot])
            pending_cut.clear()

        buf_obs, buf_legal = runner.ensure_rollout_buf(cursor + n_act)
        if compacted or n_act == count:
            buf_obs[cursor : cursor + n_act].copy_(s_obs_gpu)
            buf_legal[cursor : cursor + n_act].copy_(s_legal_gpu)
        else:
            act_t = torch.as_tensor(active_slots, dtype=torch.int64, device=runner.device)
            buf_obs[cursor : cursor + n_act].copy_(s_obs_gpu.index_select(0, act_t))
            buf_legal[cursor : cursor + n_act].copy_(s_legal_gpu.index_select(0, act_t))

        hist_row_id[step_t, active_slots] = np.arange(cursor, cursor + n_act, dtype=np.int32)
        cursor += n_act
        hist_phase[step_t] = phase
        hist_lp[step_t] = lps_all
        hist_val[step_t] = vals_all

        actions = np.where(active, actions_all, -1).astype(np.int32, copy=False)
        hist_act[step_t] = actions

        steps[active] += 1
        seg_len[active] += 1
        battle_steps[~battle] = 0
        battle_steps[active & battle] += 1

        obs, legal, result = env.step(actions)
        if not np.array_equal(result[:, 3], np.where(active, Status.OK, Status.SKIPPED)):
            raise RuntimeError("unexpected native rollout status")

        after_all = _cleared_vec(obs)
        after_xp = obs[:, 4].astype(np.int32, copy=True) if use_xp_reward else None
        next_phase = obs[:, 0]
        native_terminal = result[:, 1] != 0
        native_truncated = result[:, 2] != 0
        battle_end = battle & (native_terminal | (next_phase == CAMP))
        terminal = native_terminal | ((starts is not None) & battle_end)
        battle_timeout = (~terminal) & (
            native_truncated | ((next_phase == BATTLE) & (battle_steps >= args.max_battle_actions))
        )
        decision_truncated = (~terminal) & (~battle_timeout) & (steps >= args.max_decisions)
        truncated = battle_timeout | decision_truncated
        timeout_defeat = battle_timeout & battle_timeout_as_defeat
        cut = (
            (starts is None)
            & (args.segment_steps > 0)
            & (next_phase == CAMP)
            & battle
            & (seg_len >= args.segment_steps)
        )
        if starts is not None:
            rewards_f64 = np.where(battle_end, np.where(after_all > before_all, 1.0, -1.0), 0.0)
        else:
            rewards_f64 = args.clear_reward * (after_all - before_all) + result[:, 0].astype(np.float64)
            if use_xp_reward:
                cleared_now = active & (after_all > before_all)
                if cleared_now.any():
                    delta_xp = np.maximum(0, after_xp - before_xp).astype(np.float64)
                    xp_bonus = xp_reward_scale * np.minimum(delta_xp, xp_reward_cap)
                    rewards_f64 = np.where(cleared_now, rewards_f64 + xp_bonus, rewards_f64)
                    for v in xp_bonus[cleared_now]:
                        xp_reward_sum += float(v)
        if battle_timeout_as_defeat and (active & timeout_defeat).any():
            rewards_f64 = np.where(timeout_defeat, rewards_f64 + battle_timeout_penalty, rewards_f64)
        rewards_all = rewards_f64.astype(np.float32)
        hist_rew[step_t] = rewards_all

        events = active & (terminal | truncated | cut)
        if events.any():
            next_live = (next_phase == BATTLE) | (next_phase == CAMP) | (next_phase == DRAFT)
            for slot in np.flatnonzero(events):
                t0 = int(seg_start[slot])
                t1 = step_t + 1
                is_term = bool(terminal[slot])
                is_trunc = bool(truncated[slot])
                is_battle_timeout = bool(battle_timeout[slot])
                is_timeout_defeat = bool(timeout_defeat[slot])
                is_term_like = is_term or is_timeout_defeat
                seg = FastSegment(
                    row_ids=hist_row_id[t0:t1, slot].copy(),
                    phases=hist_phase[t0:t1, slot].copy(),
                    actions=hist_act[t0:t1, slot].copy(),
                    log_probs=hist_lp[t0:t1, slot].copy(),
                    values=hist_val[t0:t1, slot].copy(),
                    rewards=hist_rew[t0:t1, slot].copy(),
                    boundary="terminal" if is_term_like else ("truncated" if is_trunc else "segment"),
                    bootstrap=0.0 if is_term_like else None,
                )
                if is_term:
                    won = int((after_all[slot] > before_all[slot]) if starts is not None else result[slot, 0] > 0)
                    stats["wins"] += won
                    if is_snap[slot]:
                        stats["snapshot_wins"] += won
                    else:
                        stats["campaign_wins"] += won
                has_succ = bool(next_live[slot]) and bool(legal[slot].any())
                if has_succ:
                    seg.successor_phase = int(next_phase[slot])
                    if not is_term_like:
                        if is_trunc:
                            trunc_boots.append((obs[slot].copy(), legal[slot].copy(), seg))
                        else:
                            pending_cut[slot] = seg
                segments.append(seg)
                seg_start[slot] = t1
                seg_len[slot] = 0
                if is_term or is_trunc:
                    active[slot] = False
                    stats["truncated"] += int(is_trunc)
                    stats["battle_timeouts"] += int(is_battle_timeout)
                    slot_clears = int(after_all[slot]) - int(init_clears[slot])
                    stats["clears"] += slot_clears
                    if is_snap[slot]:
                        stats["snapshot_clears"] += slot_clears
                    else:
                        stats["campaign_clears"] += slot_clears
        step_t += 1

    if trunc_boots:
        b_obs = np.stack([item[0] for item in trunc_boots], axis=0)
        b_leg = np.stack([item[1] for item in trunc_boots], axis=0)
        b_vals = runner.value_batch(b_obs, b_leg)
        for (_, _, seg), val in zip(trunc_boots, b_vals):
            seg.bootstrap = float(val)

    buf_obs, buf_legal = runner.ensure_rollout_buf(max(cursor, 1))
    for k in ("wins", "clears", "truncated", "battle_timeouts",
              "campaign_wins", "campaign_clears", "snapshot_wins", "snapshot_clears"):
        stats.setdefault(k, 0)
    stats.update(
        steps=int(steps.sum()),
        segments=len(segments),
        episodes=count,
        campaign_episodes=n_camp,
        snapshot_episodes=n_snap,
        intermediate_segments=sum(s.boundary == "segment" for s in segments),
        xp_reward_sum=float(xp_reward_sum),
    )
    return segments, dict(stats), buf_obs, buf_legal


def update_fast(runner: FastPPORunner, segments, buf_obs, buf_legal, args, rng):
    row_ids = np.concatenate([s.row_ids for s in segments])
    phases = np.concatenate([s.phases for s in segments])
    actions = np.concatenate([s.actions for s in segments])
    old_lp = np.concatenate([s.log_probs for s in segments]).astype(np.float32, copy=False)
    advantages, returns = map(np.concatenate, zip(*(s.targets() for s in segments)))
    valid = np.isfinite(advantages) & np.isfinite(returns)
    if not valid.any():
        raise RuntimeError("rollout has no usable value targets")
    outside = phases[valid] != BATTLE
    advantages = normalize(advantages[valid], outside)

    n_valid = int(valid.sum())
    runner.ensure_slabs(n_valid)
    v_ids = torch.as_tensor(row_ids[valid], dtype=torch.int64, device=runner.device)
    runner._slab_obs[:n_valid].copy_(buf_obs.index_select(0, v_ids))
    runner._slab_legal[:n_valid].copy_(buf_legal.index_select(0, v_ids))
    runner._slab_act[:n_valid].copy_(torch.as_tensor(actions[valid], dtype=torch.int64, device=runner.device))
    runner._slab_lp[:n_valid].copy_(torch.as_tensor(old_lp[valid], dtype=torch.float32, device=runner.device))
    runner._slab_adv[:n_valid].copy_(torch.as_tensor(advantages, dtype=torch.float32, device=runner.device))
    runner._slab_ret[:n_valid].copy_(torch.as_tensor(returns[valid], dtype=torch.float32, device=runner.device))

    averages, epochs_ran, updates = runner.run_ppo_update(
        n_valid, rng, epochs=EPOCHS, kl_limit=KL_LIMIT
    )
    return dict(
        zip(("policy_loss", "value_mse", "entropy", "approx_kl"), map(float, averages)),
        epochs=epochs_ran,
        optimizer_steps=updates,
        lr=float(runner.current_lr),
        outside_rows=int(outside.sum()),
        battle_rows=int((~outside).sum()),
        excluded_rows=int((~valid).sum()),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--init", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--preregistration", type=Path, default=REGISTRY)
    parser.add_argument("--battle-data", action="append", help="Training-only shard path or glob for single-battle PPO")
    parser.add_argument("--iterations", type=int, default=100)
    parser.add_argument("--max-sampled-steps", type=int, default=None,
                        help="stop after this many sampled decisions; the policy is evaluated before stopping")
    parser.add_argument("--batch-size", type=int, default=128, help="parallel live Rust slots")
    parser.add_argument("--minibatch", type=int, default=256)
    parser.add_argument("--segment-steps", type=int, default=64, help="cut before camp; 0 uses complete campaigns")
    parser.add_argument("--max-decisions", type=int, default=MAX_DECISIONS)
    parser.add_argument("--max-battle-actions", type=int, default=MAX_BATTLE_ACTIONS)
    parser.add_argument("--eval-max-battle-actions", type=int, default=MAX_BATTLE_ACTIONS,
                        help="max battle actions used during dev evaluation (decoupled from training --max-battle-actions)")
    parser.add_argument("--battle-timeout-as-defeat", action="store_true",
                        help="treat single-battle timeout as terminal defeat with --battle-timeout-penalty and bootstrap=0")
    parser.add_argument("--battle-timeout-penalty", type=float, default=-1.0,
                        help="reward penalty added on battle timeout when --battle-timeout-as-defeat is enabled (<= 0.0)")
    parser.add_argument("--xp-reward-scale", type=float, default=0.0,
                        help="auxiliary reward multiplier for per-battle VictoryXp delta (>= 0.0; 0 disables)")
    parser.add_argument("--xp-reward-cap", type=float, default=100.0,
                        help="maximum per-battle delta XP counted toward --xp-reward-scale (>= 0.0)")
    parser.add_argument("--clear-reward", type=float, default=0.1)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--eval-every", type=int, default=5)
    parser.add_argument("--dev-split", default="dev2")
    parser.add_argument("--eval-episodes", type=int, default=64)
    parser.add_argument("--allow-repeat-seeds", action="store_true",
                        help="sample training seeds with replacement when --batch-size exceeds pool size")
    parser.add_argument("--dynamic-seeds", action="store_true",
                        help="generate fresh sequential u64 training seeds instead of reusing preregistered train_seeds")
    parser.add_argument("--seed-base", type=int, default=DEFAULT_SEED_BASE,
                        help="starting u64 seed for --dynamic-seeds")
    parser.add_argument("--warmup-updates", type=int, default=0,
                        help="linearly warm up LR from 0.1*lr to 1.0*lr over N optimizer steps when optimizer is fresh")
    parser.add_argument("--reset-optimizer", action="store_true",
                        help="do not restore saved ppo_optimizer state when resuming from a PPO checkpoint")
    parser.add_argument("--dual-critic", action="store_true",
                        help="use separate battle and outside linear critic heads")
    parser.add_argument("--snapshot-npz", action="append",
                        help="path, directory, or glob of legend-p5-v1 .npz shards for mid/late-battle snapshot curriculum")
    parser.add_argument("--snapshot-frac", type=float, default=0.0,
                        help="fraction of rollout slots drawn from --snapshot-npz in [0.0, 1.0)")
    parser.add_argument("--snapshot-min-battle", type=int, default=1,
                        help="minimum 0-based battle_id (1 = Battle 2 .. 11 = Battle 12) for snapshot curriculum")
    parser.add_argument("--snapshot-weight-mode", choices=("uniform", "balanced"), default="balanced",
                        help="snapshot sampling distribution across battles")
    args = parser.parse_args()
    if (min(args.iterations, args.batch_size, args.minibatch, args.threads, args.workers,
            args.max_decisions, args.max_battle_actions, args.eval_max_battle_actions,
            args.eval_every, args.eval_episodes) < 1
            or args.segment_steps < 0 or args.warmup_updates < 0
            or not (0 <= args.seed_base < 2**64)
            or not (0 <= args.snapshot_min_battle <= 11)
            or not np.isfinite([
                args.clear_reward, args.lr, args.snapshot_frac,
                args.battle_timeout_penalty, args.xp_reward_scale, args.xp_reward_cap,
            ]).all()
            or args.clear_reward < 0 or args.lr <= 0
            or args.battle_timeout_penalty > 0.0
            or args.xp_reward_scale < 0.0
            or args.xp_reward_cap < 0.0
            or not (0.0 <= args.snapshot_frac < 1.0)
            or (args.max_sampled_steps is not None and args.max_sampled_steps < 1)):
        parser.error("invalid rollout, optimizer or evaluation settings")
    if args.snapshot_frac > 0.0 and not args.snapshot_npz:
        parser.error("--snapshot-frac > 0 requires --snapshot-npz")
    if args.snapshot_npz and args.battle_data:
        parser.error("--snapshot-npz cannot be combined with --battle-data")
    if args.out.resolve() == args.init.resolve():
        parser.error("--out must differ from --init")
    splits = json.loads(args.preregistration.read_text())["splits"]
    if args.dev_split not in splits or not args.dev_split.startswith("dev"):
        parser.error("checkpoint selection requires a preregistered development split")
    train_seeds = [e["campaign_seed"] for e in splits["train"]["entries"]]
    dev_seeds = [e["campaign_seed"] for e in splits[args.dev_split]["entries"][:args.eval_episodes]]
    held_out = {e["campaign_seed"] for name, split in splits.items() if name != "train" for e in split["entries"]}
    if (not dev_seeds or len(dev_seeds) != args.eval_episodes or not train_seeds
            or len(train_seeds) != len(set(train_seeds)) or set(train_seeds) & held_out):
        parser.error("invalid preregistered train or development seeds")
    starts = None
    if args.battle_data:
        dataset = load_dataset(args.battle_data)
        starts = training_starts(dataset.episodes.values(), set(train_seeds))
        battle_manifest = dataset.manifest_info()
        del dataset
        if not starts:
            parser.error("no training battles found in --battle-data")
    snapshot_pool = None
    if args.snapshot_frac > 0.0:
        snapshots_loaded = load_npz_battle_snapshots(
            args.snapshot_npz,
            min_battle=args.snapshot_min_battle,
            held_out_seeds=held_out,
        )
        if not snapshots_loaded:
            parser.error("no battle snapshots found in --snapshot-npz")
        snapshot_pool = SnapshotPool(snapshots_loaded)
    use_dynamic_seeds = bool(args.dynamic_seeds and starts is None)
    n_snap = round(args.batch_size * args.snapshot_frac) if snapshot_pool is not None else 0
    n_camp = args.batch_size - n_snap
    pool = starts if starts is not None else train_seeds
    if not use_dynamic_seeds:
        needed = args.batch_size if starts is not None else n_camp
        if needed > len(pool) and not args.allow_repeat_seeds:
            parser.error("--batch-size exceeds the training pool")
    seed_gen = None
    if use_dynamic_seeds:
        excluded_seeds = set(held_out)
        if snapshot_pool is not None:
            excluded_seeds |= snapshot_pool.seeds
        seed_gen = DynamicSeedGenerator(args.seed_base, excluded=excluded_seeds)
    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    payload = load_checkpoint(args.init)
    if payload.get("objective") not in ("bc", "ppo"):
        parser.error("--init requires a BC or PPO checkpoint")
    is_ppo_ckpt = payload.get("objective") == "ppo"
    same_horizon = is_ppo_ckpt and (bool(args.battle_data) == bool(payload.get("training", {}).get("single_battle", False)))
    ckpt_dual_critic = bool(payload.get("ppo_dual_critic", False))
    if same_horizon:
        critic_state = payload.get("ppo_critic")
        battle_critic_state = payload.get("ppo_battle_critic")
        outside_critic_state = payload.get("ppo_outside_critic")
    else:
        critic_state = battle_critic_state = outside_critic_state = None
    model = PPOPolicy(
        checkpoint_model(payload),
        critic_state,
        dual_critic=args.dual_critic,
        battle_critic_state=battle_critic_state,
        outside_critic_state=outside_critic_state,
    ).to(args.device)
    use_fast = fast_gpu_enabled(model, args.device)
    if use_fast:
        lr_tensor = torch.tensor(args.lr, dtype=torch.float32, device=args.device)
        optimizer = torch.optim.Adam(model.parameters(), lr=lr_tensor, eps=1e-5, fused=True, capturable=True)
    else:
        lr_tensor = None
        optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, eps=1e-5)
    saved_opt = payload.get("ppo_optimizer")
    critic_arch_matches = bool(args.dual_critic) == ckpt_dual_critic
    optimizer_restored = False
    if saved_opt is not None and not args.reset_optimizer and same_horizon and critic_arch_matches:
        optimizer_restored = restore_optimizer_state(
            optimizer, saved_opt, device=args.device, base_lr=args.lr, lr_tensor=lr_tensor
        )
    active_warmup = 0 if optimizer_restored else args.warmup_updates
    if use_fast:
        fast_runner = FastPPORunner(
            model, optimizer, args.batch_size, args.minibatch, args.device,
            clip=CLIP, battle_entropy=BATTLE_ENTROPY, outside_entropy=OUTSIDE_ENTROPY,
            lr_tensor=lr_tensor, base_lr=args.lr, warmup_updates=active_warmup,
        )
        persistent_env = Batch(
            np.arange(args.batch_size, dtype=np.uint64), workers=args.workers, scenario="legend-full-random"
        )
    else:
        fast_runner = None
        persistent_env = None
    training = dict(single_battle=starts is not None, init_checkpoint=str(args.init),
                    reference="AlphaDefect-Public@51b6ccba61d181740a040be0d76874a8f72ad544", gamma=1.0, micro_lambda=MICRO_LAMBDA,
                    macro_lambda=MACRO_LAMBDA, clip=CLIP, epochs=EPOCHS, kl_limit=KL_LIMIT,
                    entropy_battle=BATTLE_ENTROPY, entropy_outside=OUTSIDE_ENTROPY,
                    value_loss_weight=0.5, adam_eps=1e-5, grad_clip=1.0,
                    dual_critic=bool(args.dual_critic), dynamic_seeds=use_dynamic_seeds,
                    optimizer_restored=optimizer_restored, active_warmup_updates=active_warmup,
                    max_battle_actions=args.max_battle_actions,
                    eval_max_battle_actions=args.eval_max_battle_actions,
                    battle_timeout_as_defeat=bool(args.battle_timeout_as_defeat),
                    battle_timeout_penalty=float(args.battle_timeout_penalty),
                    xp_reward_scale=float(args.xp_reward_scale),
                    xp_reward_cap=float(args.xp_reward_cap),
                    reward="battle win +1, loss -1" if starts is not None else "clear_reward per clear; victory +1, defeat -1",
                    dev_seeds=dev_seeds, settings={k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()})
    if starts is not None:
        training["battle_data_manifest"] = battle_manifest
    if snapshot_pool is not None:
        training["snapshot_curriculum"] = {
            "count": len(snapshot_pool),
            "battle_counts": snapshot_pool.battle_counts(),
            "snapshot_frac": args.snapshot_frac,
            "n_snap": n_snap,
            "n_camp": n_camp,
            "min_battle": args.snapshot_min_battle,
            "weight_mode": args.snapshot_weight_mode,
        }
    history = []
    best = None
    total_steps = 0
    total_optimizer_updates = 0
    metrics = metrics_path(args.out)
    metrics.parent.mkdir(parents=True, exist_ok=True)
    payload.pop("critic", None)
    try:
        with metrics.open("w", encoding="utf-8") as sink:
            for iteration in range(args.iterations + 1):
                started = time.monotonic()
                record = {"iteration": iteration}
                exhausted = bool(args.max_sampled_steps is not None
                                 and total_steps >= args.max_sampled_steps)
                if iteration:
                    if exhausted:
                        record["stopped"] = "sampled_step_budget"
                    else:
                        batch_starts = None
                        batch_snapshots = None
                        if starts is not None:
                            batch_starts = [pool[i] for i in rng.choice(
                                len(pool), size=args.batch_size, replace=args.allow_repeat_seeds and args.batch_size > len(pool)
                            )]
                            seeds = [start.seed for start in batch_starts]
                        else:
                            if n_camp > 0:
                                if use_dynamic_seeds:
                                    camp_seeds = seed_gen.next_batch(n_camp)
                                else:
                                    camp_seeds = [pool[i] for i in rng.choice(
                                        len(pool), size=n_camp, replace=args.allow_repeat_seeds and n_camp > len(pool)
                                    )]
                            else:
                                camp_seeds = []
                            if n_snap > 0:
                                batch_snapshots = snapshot_pool.sample(
                                    n_snap, rng, weight_mode=args.snapshot_weight_mode
                                )
                                seeds = camp_seeds + [snap.seed for snap in batch_snapshots]
                            else:
                                seeds = camp_seeds
                        if fast_runner is not None:
                            segments, rollout, buf_obs, buf_legal = collect_fast(
                                fast_runner, persistent_env, seeds, args,
                                starts=batch_starts, snapshots=batch_snapshots,
                            )
                            total_steps += rollout["steps"]
                            upd = update_fast(fast_runner, segments, buf_obs, buf_legal, args, rng)
                            total_optimizer_updates = fast_runner.total_updates
                            record.update(rollout=rollout, update=upd)
                        else:
                            segments, rollout = collect(
                                model, seeds, args, starts=batch_starts, snapshots=batch_snapshots
                            )
                            total_steps += rollout["steps"]
                            upd = update(
                                model, optimizer, segments, args, rng,
                                warmup_updates=active_warmup, total_updates=total_optimizer_updates,
                            )
                            total_optimizer_updates += upd["optimizer_steps"]
                            record.update(rollout=rollout, update=upd)
                record["total_sampled_steps"] = total_steps
                if exhausted or iteration % args.eval_every == 0 or iteration == args.iterations:
                    dev_summary, _ = evaluate_campaigns(model.policy, dev_seeds, device=args.device,
                        batch_size=args.batch_size, workers=args.workers, max_decisions=args.max_decisions,
                        max_battle_actions=args.eval_max_battle_actions)
                    dev_summary["battle_passes"] = battle_pass_counts(dev_summary)
                    record["dev"] = dev_summary
                record["seconds"] = time.monotonic() - started
                history.append(record)
                if "dev" in record:
                    key = selection_key(record["dev"], 0.0)
                    if best is None or key > best:
                        best = key
                        payload["model"]["state_dict"] = model.policy.state_dict()
                        payload.update(training=training, objective="ppo", best_epoch=iteration, metrics=record,
                                       history=history, created_unix=int(time.time()),
                                       ppo_optimizer=export_optimizer_state(optimizer))
                        if model.dual_critic:
                            payload.pop("ppo_critic", None)
                            payload.update(
                                ppo_dual_critic=True,
                                ppo_battle_critic=model.battle_critic.state_dict(),
                                ppo_outside_critic=model.outside_critic.state_dict(),
                            )
                        else:
                            payload.pop("ppo_dual_critic", None)
                            payload.pop("ppo_battle_critic", None)
                            payload.pop("ppo_outside_critic", None)
                            payload["ppo_critic"] = model.critic.state_dict()
                        save_checkpoint(args.out, payload)
                line = json.dumps(record)
                sink.write(line + "\n")
                sink.flush()
                print(line, flush=True)
                if exhausted:
                    break
    finally:
        if persistent_env is not None:
            persistent_env.close()


if __name__ == "__main__":
    main()
