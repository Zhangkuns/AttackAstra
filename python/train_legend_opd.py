#!/usr/bin/env python3
"""On-policy reverse-KL distillation from public-information Legend search."""
from __future__ import annotations

import argparse
from collections import Counter, deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager, nullcontext
import copy
from dataclasses import dataclass
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import signal
from threading import Event
import time

import numpy as np
import torch
from torch.nn import functional as F

from astrals import Batch, LEGEND_PREVIEW_DIM, Status
from offline_data import ACTION_COUNT, CONTRACT
from legend_cohort import COHORT, EPISODES, SEED_BASE, cohort_seeds, valid_eval_count
from opd_pretrain import (append_epoch, check_collector_seeds, restore_student, student_inventory,
                          student_lr, student_plan)
from eval_legend_model import BATTLE, CAMP, DRAFT, MAX_BATTLE_ACTIONS, MAX_DECISIONS, cleared, evaluate_campaigns
from legend_tree_search import Advisor, Inference, Reward, Root
from train_legend_ppo import (CLIP, DEFAULT_SEED_BASE, REGISTRY, DynamicSeedGenerator, PPOPolicy,
                              _snapshot_ppo_payload, last_checkpoint_path)
from train_offline import (ABI, CHECKPOINT_FORMAT, _check_checkpoint_compat, checkpoint_model,
                           feature_schema, load_checkpoint, make_policy, metrics_path, save_checkpoint)
from xla_runtime import is_xla_device, resolve_device, xla_autocast, xla_optimizer_step, xla_sync


REWARD = Reward(clear=0.1, xp_scale=0.0005, xp_cap=100.0, timeout_as_defeat=True, timeout_penalty=-1.0)
STUDENT_512 = dict(d_model=512, layers=16, heads=16, ffn_width=2048, dropout=0.0,
                   use_entity_priors=True, preview_dim=LEGEND_PREVIEW_DIM)


def seed_splits(path, eval_episodes):
    splits = json.loads(path.read_text())["splits"]
    required = {"train"}
    if missing := required - splits.keys():
        raise ValueError(f"preregistration missing splits: {sorted(missing)}")
    by_split = {name: [entry["campaign_seed"] for entry in split["entries"]]
                for name, split in splits.items()}
    for name, seeds in by_split.items():
        if (not seeds or len(seeds) != len(set(seeds))
                or any(type(seed) is not int or not 0 <= seed < 2**64 for seed in seeds)):
            raise ValueError(f"invalid preregistered seeds in {name}")
    excluded = {seed for name, seeds in by_split.items() if name != "train" for seed in seeds}
    excluded.update(cohort_seeds())
    dev = cohort_seeds()[:eval_episodes]
    if not valid_eval_count(eval_episodes) or set(by_split["train"]) & excluded:
        raise ValueError("invalid evaluation count or overlapping train/held-out seeds")
    return dev, excluded


def masked_log_policy(logits, legal):
    return F.log_softmax(logits.float().masked_fill(~legal, -torch.inf), dim=-1)


def reverse_kl(log_p, log_target, legal):
    """Exact row-wise KL, keeping both student factors differentiable in FP32."""
    log_p = log_p.float()
    # Mask the operands before subtraction to keep -inf - -inf out of the graph.
    difference = log_p.masked_fill(~legal, 0) - log_target.detach().float().masked_fill(~legal, 0)
    return (log_p.masked_fill(~legal, -torch.inf).exp() * difference).sum(dim=-1)


def forward_kl(log_p, log_target, legal):
    """Exact KL(target || student) in FP32, with gradients only through the student."""
    target = log_target.detach().float().masked_fill(~legal, -torch.inf)
    support = legal & ~torch.isneginf(target)
    difference = target.masked_fill(~support, 0) - log_p.float().masked_fill(~support, 0)
    return (target.exp() * difference).sum(dim=-1)


ROLLOUT_VERSION = 2
DEFEAT, TRUNCATED, VICTORY = -1, 0, 1
V2_FIELDS = ("root_q_values", "root_visits", "network_value", "search_value", "executed_action",
             "episode_outcome", "episode_id", "decision_index", "root_q_variance", "pv_actions", "pv_length")


def root_deltas(root, strength, clamp=None):
    return root_search_stats(root, strength, clamp)[:2]


def root_search_stats(root, strength, clamp=None):
    actions, visits, values, variances = [], [], [], []
    for action, edge in zip(root.actions, root.edges):
        if edge.visits:
            actions.append(action)
            visits.append(edge.visits)
            values.append(edge.mean)
            variances.append(edge.variance)
    if not actions:
        raise RuntimeError("searched root has no visited actions")
    # Preserve raw shaped returns before the policy correction is clipped.
    search_value = np.average(values, weights=visits)
    delta = (np.asarray(values) - search_value) / strength
    if clamp is not None:
        delta = np.clip(delta, -clamp, clamp)
    return (np.asarray(actions, dtype=np.intp), delta.astype(np.float32),
            np.minimum(visits, 65535).astype(np.uint16), np.asarray(values, np.float32),
            np.asarray(variances, np.float32), search_value)


def teacher_log_policy(reference, legal, deltas):
    """Normalize the reference plus centered, sparse search-Q corrections."""
    return masked_log_policy(reference.detach() + deltas.detach(), legal)


def student_actions(reference, legal, battle, battle_temp, camp_temp, rng):
    """Sample the live action and record its actual temperature-scaled log-prob."""
    greedy = reference.argmax(axis=-1)
    actions = greedy.copy()
    chosen_logp = np.zeros(len(actions), dtype=np.float32)
    for phase_mask, temp in ((battle, battle_temp), (~battle, camp_temp)):
        # Single legal actions and greedy decisions are deterministic.
        idx = np.flatnonzero(phase_mask & (legal.sum(axis=1) > 1)) if temp > 0 else []
        if not len(idx):
            continue
        scaled = reference[idx].astype(np.float64)
        scaled = (scaled - scaled.max(axis=1, keepdims=True)) / temp
        # Gumbel-max samples the categorical without rounding its CDF.
        sampled = (scaled + rng.gumbel(size=scaled.shape)).argmax(axis=1)
        actions[idx] = sampled
        chosen_logp[idx] = scaled[np.arange(len(idx)), sampled] - np.log(np.exp(scaled).sum(axis=1))
    return actions, chosen_logp, greedy


@dataclass
class Rollout:
    obs: np.ndarray
    legal: np.ndarray
    previews: list | None
    preview_shape: tuple[int, ...] | None
    teacher_reference: np.ndarray | None  # Frozen prior on searched rows, when enabled.
    behavior_logp: np.ndarray  # Full-support frozen student reference, at unit temperature.
    root_actions: np.ndarray
    root_adjustments: np.ndarray
    actions: np.ndarray
    sampled_logp: np.ndarray  # Actual rollout sampling probability, for camp PPO.
    searched: np.ndarray
    battle: np.ndarray
    override: np.ndarray
    # True where the executed action really was drawn from the behavior policy, i.e.
    # a multi-legal sampled decision that DAgger did not hand to the teacher. PPO's
    # importance ratio is only valid on these rows: a teacher-executed action was
    # never sampled from the student, and a deterministic row has no ratio at all.
    on_policy: np.ndarray
    dagger: np.ndarray  # True where the teacher's action was executed instead of the student's.
    returns: np.ndarray
    advantages: np.ndarray
    provenance: dict | None = None
    rollout_version: int = 1
    root_q_values: np.ndarray | None = None
    root_visits: np.ndarray | None = None
    network_value: np.ndarray | None = None
    search_value: np.ndarray | None = None
    executed_action: np.ndarray | None = None
    episode_outcome: np.ndarray | None = None
    episode_id: np.ndarray | None = None
    decision_index: np.ndarray | None = None
    root_q_variance: np.ndarray | None = None
    pv_actions: np.ndarray | None = None
    pv_length: np.ndarray | None = None

    @classmethod
    def allocate(cls, count, obs, legal, k, uses_preview, frozen_teacher):
        matrix = (count, legal.shape[1])
        return cls(
            obs=np.empty((count, obs.shape[1]), dtype=obs.dtype), legal=np.empty(matrix, dtype=bool),
            previews=[] if uses_preview else None, preview_shape=None,
            behavior_logp=np.empty(matrix, dtype=np.float32),
            teacher_reference=np.empty(matrix, dtype=np.float32) if frozen_teacher else None,
            root_actions=np.empty((count, k), dtype=np.int16),
            root_adjustments=np.empty((count, k), dtype=np.float32),
            actions=np.empty(count, dtype=np.int16), sampled_logp=np.empty(count, dtype=np.float32),
            searched=np.empty(count, dtype=bool), battle=np.empty(count, dtype=bool),
            override=np.empty(count, dtype=bool),
            on_policy=np.zeros(count, dtype=bool),
            dagger=np.zeros(count, dtype=bool), returns=np.empty(count, dtype=np.float32),
            advantages=np.empty(count, dtype=np.float32),
            rollout_version=ROLLOUT_VERSION,
            root_q_values=np.zeros((count, k), np.float32),
            root_visits=np.zeros((count, k), np.uint16),
            network_value=np.zeros(count, np.float32),
            search_value=np.zeros(count, np.float32),
            executed_action=np.zeros(count, np.int16),
            episode_outcome=np.zeros(count, np.int8),
            episode_id=np.zeros(count, np.uint64),
            decision_index=np.zeros(count, np.uint16),
            root_q_variance=np.zeros((count, k), np.float32),
            pv_actions=np.full((count, 8), -1, np.int16),
            pv_length=np.zeros(count, np.uint8),
        )

    def finish(self, count):
        for name, data in vars(self).items():
            if isinstance(data, np.ndarray):
                setattr(self, name, data[:count])
        outside = ~self.battle & self.on_policy
        if outside.any():
            adv = self.returns[outside] - self.advantages[outside]
            self.advantages[outside] = (adv - adv.mean()) / max(1e-8, float(adv.std()))

    def dense_previews(self, indices):
        if self.previews is None:
            return None
        dense = np.zeros((len(indices), *self.preview_shape), dtype=np.int16)
        for dst, src in enumerate(indices):
            ids, payload = self.previews[src]
            dense[dst, ids] = payload
        return dense

    def save(self, path: Path) -> None:
        """Write the rollout to a shard so collection and training can be separate processes.

        Previews are the only variable-length field: each row stores the action ids that
        carry a preview plus the payload, so a reader can rebuild the dense tensor with
        dense_previews without guessing the fill value.
        """
        if self.rollout_version == 2 and any(getattr(self, name) is None for name in V2_FIELDS):
            raise ValueError("incomplete V2 rollout")
        arrays = {"rollout_version": np.asarray(self.rollout_version, np.int32)}
        for name, data in vars(self).items():
            if isinstance(data, np.ndarray):
                arrays[name] = data
        if self.provenance is not None:
            arrays["provenance"] = np.asarray(json.dumps(self.provenance, allow_nan=False))
        arrays["preview_shape"] = np.asarray(self.preview_shape or (), dtype=np.int64)
        counts = np.zeros(len(arrays.get("actions", [])), dtype=np.int32)
        flat_ids, flat_vals = [], []
        if self.previews is not None:
            for index, (ids, payload) in enumerate(self.previews):
                counts[index] = len(ids)
                flat_ids.append(np.asarray(ids, dtype=np.int16))
                flat_vals.append(np.asarray(payload, dtype=np.int16))
        offsets = np.concatenate(([0], counts.cumsum()))
        arrays["preview_offsets"] = offsets
        arrays["preview_ids"] = (np.concatenate(flat_ids) if flat_ids
                                 else np.empty(0, dtype=np.int16))
        arrays["preview_vals_shard"] = (np.concatenate(flat_vals) if flat_vals
                                        else np.empty((0, 10), dtype=np.int16))
        tmp = path.with_suffix(".tmp")
        with tmp.open("wb") as handle:
            np.savez_compressed(handle, **arrays)
        os.replace(tmp, path)

    @classmethod
    def load(cls, path: Path) -> "Rollout":
        """Read a shard written by `save`.

        Rebuilding the preview lists costs one pass over the sparse entries; it is far
        cheaper than holding the dense [N, 592, 10] tensor, which for a 100k-row shard
        would be 1.2 GB.
        """
        with np.load(path, allow_pickle=False) as data:
            version = int(data["rollout_version"].item()) if "rollout_version" in data else 1
            if version not in (1, ROLLOUT_VERSION):
                raise ValueError(f"unsupported rollout version {version}")
            expected = set(V2_FIELDS) if version == 2 else set()
            if set(data.files).intersection(V2_FIELDS) != expected:
                raise ValueError("rollout version and fields disagree")
            shape = tuple(int(v) for v in data["preview_shape"])
            offsets = data["preview_offsets"]
            ids = data["preview_ids"]
            vals = data["preview_vals_shard"]
            previews = None
            if shape:
                previews = [(ids[offsets[i]:offsets[i + 1]], vals[offsets[i]:offsets[i + 1]])
                            for i in range(len(offsets) - 1)]
            rollout = cls(
                obs=data["obs"], legal=data["legal"],
                previews=previews, preview_shape=shape or None,
                teacher_reference=data["teacher_reference"] if "teacher_reference" in data
                else None,
                behavior_logp=data["behavior_logp"], root_actions=data["root_actions"],
                root_adjustments=data["root_adjustments"], actions=data["actions"],
                sampled_logp=data["sampled_logp"], searched=data["searched"],
                battle=data["battle"], override=data["override"],
                on_policy=data["on_policy"] if "on_policy" in data
                else np.zeros(len(data["actions"]), dtype=bool),
                dagger=data["dagger"] if "dagger" in data
                else np.zeros(len(data["actions"]), dtype=bool),
                returns=data["returns"], advantages=data["advantages"],
                provenance=json.loads(data["provenance"].item()) if "provenance" in data else None,
                rollout_version=version, **{key: data[key] for key in expected},
            )
        return rollout


@torch.inference_mode()
def collect(model, seeds, args, rng, *, infer=None, teacher_infer=None):
    model.eval()
    if args.max_decisions > 65536:
        raise ValueError("max_decisions exceeds Rollout V2 decision_index capacity")
    seeds = np.asarray(seeds, dtype=np.uint64)
    n = len(seeds)
    outcomes = np.full(n, TRUNCATED, np.int8)
    capacity = min(n * min(args.k, args.sims), args.batch_size)
    if infer is None:
        infer = Inference(model, args.device, args.batch_size, use_fast=args.fast_inference,
                          cpu_bf16=getattr(args, "cpu_bf16", False),
                          cuda_fp16=getattr(args, "cuda_fp16", False))
    if args.frozen_teacher and teacher_infer is None:
        raise ValueError("frozen teacher requires a separate inference model")
    active = np.ones(n, dtype=bool)
    decisions = np.zeros(n, dtype=np.int32)
    battle_actions = np.zeros(n, dtype=np.int32)
    traces = [[] for _ in seeds]
    stats = Counter(wins=0, clears=0, battle_timeouts=0, decision_caps=0, choose_mismatches=0,
                    dagger_overrides=0, dagger_eligible=0)
    cursor = 0
    live_workers = max(1, args.workers // 2)
    search_workers = max(1, args.workers - live_workers)
    with Batch(np.asarray(seeds, dtype=np.uint64), workers=live_workers, scenario="legend-full-random") as env, \
         Batch(np.zeros(capacity, dtype=np.uint64), workers=search_workers,
               scenario="legend-full-random") as scratch:
        advisor = Advisor(scratch, capacity, teacher_infer or infer, REWARD, args)
        if advisor._native is not None and not advisor._native.supports_pv:
            # Old native libraries cannot supply V2 variance or continuations.
            advisor._native.close()
            advisor._native = None
        obs, legal = env.observe()
        rollout = Rollout.allocate(n * args.max_decisions, obs, legal, args.k, infer.preview,
                                   teacher_infer is not None)
        while active.any():
            slots = np.flatnonzero(active)
            obs_batch, legal_batch = obs[slots], legal[slots]
            is_battle = obs_batch[:, 0] == BATTLE
            if (not legal_batch.any(axis=1).all()
                    or not np.isin(obs_batch[:, 0], [BATTLE, CAMP, DRAFT]).all()):
                raise RuntimeError("active rollout slot has no legal decision")
            battle_actions[slots[~is_battle]] = 0
            logits, values, previews = infer(env, obs, legal, slots, return_previews=True)
            # Compute log-softmax in FP32 over all legal actions. The temperature
            # affects rollout actions only and is tracked separately for camp PPO.
            logits -= logits.max(axis=1, keepdims=True)
            reference = logits - np.log(np.exp(logits).sum(axis=1, keepdims=True))
            student, sampled_logp, greedy = student_actions(
                reference, legal_batch, is_battle, args.rollout_temp, args.camp_rollout_temp, rng)
            actions = np.full(n, -1, dtype=np.int32)
            actions[slots] = student
            teacher_action = np.full(len(slots), -1, dtype=np.int32)

            uncertain = (is_battle & (legal_batch.sum(axis=1) > 1)
                         & (np.exp(reference.max(axis=1)) < args.tau))
            searched_rows = np.flatnonzero(uncertain)
            if teacher_infer is not None and len(searched_rows):
                root_logits, _ = teacher_infer(env, obs, legal, slots[searched_rows])
                root_logits -= root_logits.max(axis=1, keepdims=True)
                root_reference = root_logits - np.log(np.exp(root_logits).sum(axis=1, keepdims=True))
            else:
                root_logits, root_reference = logits[searched_rows], reference[searched_rows]
            roots = [Root(slots[i], obs_batch[i], legal_batch[i], root_logits[j, legal_batch[i]], args,
                          battle_actions[slots[i]], decisions[slots[i]]) for j, i in enumerate(searched_rows)]
            advisor.search_roots(env, roots)

            pages = slice(cursor, cursor + len(slots))
            rollout.obs[pages], rollout.legal[pages] = obs_batch, legal_batch
            rollout.behavior_logp[pages] = reference
            if rollout.teacher_reference is not None:
                rollout.teacher_reference[pages] = reference
                rollout.teacher_reference[cursor + searched_rows] = root_reference
            rollout.actions[pages], rollout.sampled_logp[pages] = student, sampled_logp
            rollout.searched[pages], rollout.battle[pages] = uncertain, is_battle
            rollout.root_actions[pages], rollout.root_adjustments[pages] = -1, 0
            rollout.override[pages] = False
            # Rows whose executed action came from the behavior policy: the student drew
            # it by sampling, and DAgger did not hand it to the teacher. Determinstic
            # single-legal rows have no ratio and are excluded. Teacher-executed rows
            # are cleared below.
            rollout.on_policy[pages] = ((legal_batch.sum(axis=1) > 1)
                                        & np.where(is_battle, args.rollout_temp > 0, args.camp_rollout_temp > 0))
            rollout.advantages[pages] = values[np.arange(len(slots)), (~is_battle).astype(np.intp)]
            rollout.network_value[pages] = rollout.advantages[pages]
            rollout.search_value[pages] = rollout.network_value[pages]
            rollout.episode_id[pages] = seeds[slots]
            rollout.decision_index[pages] = decisions[slots]
            if previews is not None:
                rollout.preview_shape = previews.shape[1:]
                for preview in previews:
                    ids = np.flatnonzero(preview.any(axis=-1)).astype(np.int16)
                    rollout.previews.append((ids, preview[ids]))
            for j, (i, root) in enumerate(zip(searched_rows, roots)):
                ids, delta, visits, q, variance, value = root_search_stats(root, args.strength, args.teacher_delta_clamp)
                row = cursor + i
                rollout.root_actions[row, :len(ids)] = ids
                rollout.root_adjustments[row, :len(ids)] = delta
                rollout.root_q_values[row, :len(ids)] = q
                rollout.root_visits[row, :len(ids)] = visits
                rollout.root_q_variance[row, :len(ids)] = variance
                rollout.search_value[row] = value
                rollout.pv_actions[row] = root.pv_actions
                rollout.pv_length[row] = root.pv_length
                scores = root_reference[j].copy()
                scores[ids] += delta
                top = int(scores.argmax())
                rollout.override[row] = top != greedy[i]
                # choose() has a visit guard, and only ranks visited actions.
                # Distillation retains the exact full-support distribution.
                stats["choose_mismatches"] += int(top != root.choose(args))

            # DAgger: execute the teacher's choice on a beta fraction of searched
            # decisions, so the environment visits states only the search reaches.
            # Without this the rollout distribution stays the student's own and the
            # teacher only ever labels states the student already reaches, which is
            # why plain on-policy distillation could not transfer the search gain.
            if args.dagger_beta > 0 and len(searched_rows):
                for j, i in enumerate(searched_rows):
                    teacher_action[i] = int(roots[j].choose(args))
                take = rng.random(len(searched_rows)) < args.dagger_beta
                executed = np.flatnonzero(take)
                if len(executed):
                    rows = searched_rows[executed]
                    actions[slots[rows]] = teacher_action[rows]
                    stats["dagger_overrides"] += len(executed)
                    for r in rows:
                        rollout.dagger[pages.start + r] = True
                        # The teacher chose this action, not the student: an importance
                        # ratio against the student's own probability is meaningless.
                        rollout.on_policy[pages.start + r] = False
                stats["dagger_eligible"] += len(searched_rows)

            rollout.executed_action[pages] = actions[slots]
            decisions[slots] += 1
            battle_actions[slots[is_battle]] += 1
            obs, legal, result = env.step(actions)
            if not np.array_equal(result[:, 3], np.where(active, Status.OK, Status.SKIPPED)):
                raise RuntimeError("unexpected native rollout status")
            for i, slot in enumerate(slots):
                terminal = bool(result[slot, 1])
                timeout = not terminal and (bool(result[slot, 2]) or
                    (obs[slot, 0] == BATTLE and battle_actions[slot] >= args.max_battle_actions))
                capped = not terminal and not timeout and decisions[slot] >= args.max_decisions
                reward = REWARD.boundary(obs_batch[i], obs[slot], result[slot, 0], timeout)
                traces[slot].append((cursor + i, reward))
                if terminal or timeout or capped:
                    active[slot] = False
                    if terminal:
                        outcomes[slot] = VICTORY if result[slot, 0] > 0 else DEFEAT
                    stats["wins"] += int(terminal and result[slot, 0] > 0)
                    stats["clears"] += cleared(obs[slot]) - cleared(rollout.obs[traces[slot][0][0]])
                    stats["battle_timeouts"] += int(timeout)
                    stats["decision_caps"] += int(capped)
            cursor += len(slots)
    # Gamma=1 with no bootstrap. At a decision cap this is the observed,
    # truncated return, with no fictitious victory or defeat reward.
    for trace, outcome in zip(traces, outcomes):
        returns = 0.0
        for i, reward in reversed(trace):
            returns += reward
            rollout.returns[i] = returns
            rollout.episode_outcome[i] = outcome
    rollout.finish(cursor)
    searched = int(rollout.searched.sum())
    return rollout, dict(
        rollout_win_rate=stats["wins"] / n, mean_clears=stats["clears"] / n,
        rollout_rows=cursor, searched_rows=searched, override_rate=int(rollout.override.sum()) / max(1, searched),
        battle_timeouts=stats["battle_timeouts"], decision_caps=stats["decision_caps"],
        teacher_choose_mismatches=stats["choose_mismatches"], search_seconds=advisor.stats["search_seconds"],
        search_simulations=advisor.stats["simulations"],
        dagger_overrides=stats["dagger_overrides"], dagger_eligible=stats["dagger_eligible"],
    )


def make_optimizer(model, args):
    fused = getattr(args, "fused_adam", False) and resolve_device(args.device).type == "cuda"
    betas = (getattr(args, "adam_beta1", 0.9), getattr(args, "adam_beta2", 0.999))
    eps = getattr(args, "adam_eps", 1e-8)
    return torch.optim.Adam(model.parameters(), lr=args.lr, betas=betas, eps=eps,
                            foreach=False, fused=fused or None)


def _pad_microbatch_indices(indices, size):
    valid = np.arange(size) < len(indices)
    padded = np.full(size, indices[0], dtype=indices.dtype)
    padded[:len(indices)] = indices
    return padded, valid


def _root_adjustments(rollout, idx):
    adjustments = np.zeros((len(idx), rollout.legal.shape[1]), dtype=np.float32)
    roots = rollout.root_actions[idx]
    rows, cols = np.nonzero(roots >= 0)
    adjustments[rows, roots[rows, cols]] = rollout.root_adjustments[idx][rows, cols]
    return adjustments


class StudentGraph:
    """Reuse one fixed-shape forward/backward. Adam, finite checks and LR stay eager."""

    def __init__(self, model, args):
        from fast_entity_v2 import _pack_capacities

        self.model = model
        self.args = args
        self.fusions = None
        if args.student_fused_norm or args.student_fused_gelu:
            self.fusions = dict(fused_norm=args.student_fused_norm, fused_gelu=args.student_fused_gelu,
                                fp8=args.student_fp8)
        if args.student_tight_pack:
            self.cap_b, self.cap_c = _pack_capacities(args.minibatch, battle_per_row=36, camp_per_row=2)
        else:
            self.cap_b, self.cap_c = _pack_capacities(args.minibatch)
        self.graph = None
        self.replays = 0

    def eligible(self, legal, obs=None):
        from entity_v2 import (CANONICAL_TILE_XY, LEGEND_CAST_SCROLL, LEGEND_CONTINUE,
                               PHASE_BATTLE, TILE_COUNT, TILE_OBS)

        # Never drop a legal action. With a missing head, eager leaves its grad
        # None (Adam must not decay the corresponding moments on this step).
        if len(legal) != self.args.minibatch:
            return False
        if self.args.student_canonical_attention:
            # Outside battle all tile keys are masked. Match _parse_obs's phase clamp.
            xy = obs[obs[:, 0] <= PHASE_BATTLE, TILE_OBS].reshape(-1, TILE_COUNT, 7)[..., :2]
            if not (xy == CANONICAL_TILE_XY).all():
                return False
        camp = np.count_nonzero(legal[:, LEGEND_CONTINUE:LEGEND_CAST_SCROLL])
        battle = np.count_nonzero(legal) - camp
        return 0 < battle <= self.cap_b and 0 < camp <= self.cap_c

    def _backward(self):
        args, model = self.args, self.model
        obs, legal, preview, ref, prior, delta, searched, anchor, override, returns = self.inputs
        model.zero_grad(set_to_none=True)
        with torch.autocast('cuda', dtype=torch.bfloat16, enabled=args.amp_bf16):
            logits, _, _, _, hidden, _, _ = model.policy.backbone.forward_packed(
                obs, legal, cap_b=self.cap_b, cap_c=self.cap_c, canonical_board=args.student_canonical_attention,
                preview_dense=preview, student_fusions=self.fusions)
            value = model.critic_value(obs, hidden)
        log_p = masked_log_policy(logits, legal)
        teacher = teacher_log_policy(prior, legal, delta)
        weights = torch.where(override, args.override_weight, 1.0)
        behavior_kl = reverse_kl(log_p.detach(), ref, legal)
        terms = dict(
            rev_kl=(reverse_kl(log_p.detach(), teacher, legal) * weights).masked_fill(~searched, 0).sum(),
            anchor_kl=behavior_kl.masked_fill(~anchor, 0).sum(),
            value_mse=F.mse_loss(value.float(), returns, reduction='sum'),
            policy_kl=behavior_kl.sum(),
            distill_kl=(forward_kl(log_p, teacher, legal) * weights).masked_fill(~searched, 0).sum(),
            distill_anchor_kl=forward_kl(log_p, ref, legal).masked_fill(~anchor, 0).sum())
        loss = (terms['distill_kl'] / searched.sum().clamp_min(1)
                + args.anchor_weight * terms['distill_anchor_kl'] / anchor.sum().clamp_min(1))
        if args.value_weight:
            loss = loss + args.value_weight * terms['value_mse'] / len(obs)
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        return {k: v.detach() for k, v in terms.items()}, norm

    def prepare(self, data, idx, anchor):
        if len(idx) != self.args.minibatch:
            return None
        legal, obs = data.legal[idx], data.obs[idx]
        if not self.eligible(legal, obs):
            return None
        reference = data.behavior_logp[idx]
        prior = reference if data.teacher_reference is None else data.teacher_reference[idx]
        return (obs, legal, data.dense_previews(idx), reference, prior,
                _root_adjustments(data, idx), data.searched[idx], anchor[idx], data.override[idx],
                data.returns[idx])

    def run(self, arrays):
        with torch.cuda.device(self.args.device):
            if self.graph is None:
                self.inputs = [torch.as_tensor(a, device=self.args.device) for a in arrays]
                stream = torch.cuda.Stream()
                stream.wait_stream(torch.cuda.current_stream())
                with torch.cuda.stream(stream):
                    for _ in range(3):
                        self._backward()
                    self.graph = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(self.graph, stream=stream):
                        self.outputs = self._backward()
                    self.grads = [(p, p.grad) for p in self.model.parameters()]
                torch.cuda.current_stream().wait_stream(stream)
            else:
                for buf, array in zip(self.inputs, arrays, strict=True):
                    if buf.shape != array.shape or buf.dtype != torch.from_numpy(array).dtype:
                        raise ValueError('student graph input layout changed')
                    buf.copy_(torch.from_numpy(array), non_blocking=True)
                # A partial or single-head eager batch may have replaced .grad.
                for param, grad in self.grads:
                    param.grad = grad
            self.graph.replay()
            self.replays += 1
            return self.outputs


def update(model, optimizer, rollout, args, rng, *, lr_schedule=None, student_graph=None):
    # eval() disables stochastic layers while autograd remains enabled.
    model.eval()
    distill_loss = args.distill_loss
    use_forward = distill_loss == "forward_kl"
    totals = Counter(rev_kl=0.0, anchor_kl=0.0, value_mse=0.0, policy_kl=0.0)
    if use_forward:
        totals.update(distill_kl=0.0, distill_anchor_kl=0.0)
    if not args.disable_ppo:
        totals["camp_ppo"] = 0.0
    counts = Counter()
    stopped = False
    steps = 0
    max_kl = 0.0
    count = len(rollout.obs)
    camp_enabled = not args.disable_ppo and args.camp_rollout_temp > 0 and args.camp_ppo_weight
    # V1 marked multi-legal greedy rows on-policy. Never use a deterministic draw in PPO.
    choice = rollout.legal.sum(axis=1) > 1
    eligible = rollout.on_policy & choice & ~rollout.dagger
    camp_train = eligible & ~rollout.battle if camp_enabled else np.zeros(count, bool)
    anchor_train = ~rollout.searched & choice

    battle_enabled = not args.disable_ppo and args.battle_ppo_weight and args.rollout_temp > 0
    battle_train = eligible & rollout.battle if battle_enabled else None
    if battle_enabled:
        totals["battle_ppo"] = 0.0
    device = resolve_device(args.device)
    use_xla = is_xla_device(device)
    amp_bf16 = getattr(args, "amp_bf16", False)
    if getattr(args, 'student_cuda_graph', False) and student_graph is None:
        student_graph = StudentGraph(model, args)
    initial_replays = student_graph.replays if student_graph else 0

    def autocast():
        if use_xla:
            return xla_autocast(amp_bf16)
        if amp_bf16 and device.type == "cuda":
            return torch.autocast("cuda", dtype=torch.bfloat16)
        return nullcontext()

    def transfer(array):
        return torch.as_tensor(array, device=device)

    kl_window = getattr(args, "kl_window", 1)
    kl_history = deque(maxlen=kl_window)
    max_window_kl = 0.0
    for _ in range(args.epochs):
        order = rng.permutation(count)
        overlap = student_graph is not None and args.student_lookahead
        prepared = None
        for start in range(0, count, args.minibatch):
            minibatch = order[start:start + args.minibatch]
            denominators = {
                "rev_kl": max(1, int(rollout.searched[minibatch].sum())),
                "anchor_kl": max(1, int(anchor_train[minibatch].sum())),
                "camp_ppo": max(1, int(camp_train[minibatch].sum())),
                "value_mse": len(minibatch), "policy_kl": len(minibatch),
            }
            if battle_train is not None:
                denominators["battle_ppo"] = max(1, int(battle_train[minibatch].sum()))
            optimizer.zero_grad(set_to_none=True)
            detached = {}
            if student_graph is not None and (not overlap or start == 0):
                prepared = student_graph.prepare(rollout, minibatch, anchor_train)
            graph_batch = prepared is not None
            if graph_batch:
                detached, grad_norm = student_graph.run(prepared)
            for offset in range(0, 0 if graph_batch else len(minibatch), args.microbatch):
                idx = minibatch[offset:offset + args.microbatch]
                valid_cpu = valid = None
                if use_xla:
                    idx, valid_cpu = _pad_microbatch_indices(idx, args.microbatch)
                    valid = transfer(valid_cpu)
                obs, legal = transfer(rollout.obs[idx]), transfer(rollout.legal[idx])
                preview = rollout.dense_previews(idx)
                with autocast():
                    logits, value = model(obs, legal, None if preview is None else transfer(preview))
                logits, value = logits.float(), value.float()
                reference = transfer(rollout.behavior_logp[idx])
                log_p = masked_log_policy(logits, legal)
                # Keep the reverse diagnostics comparable across the objective ablation.
                reverse_log_p = log_p.detach() if use_forward else log_p
                anchor = reverse_kl(reverse_log_p, reference, legal)
                searched = transfer(rollout.searched[idx])
                adjustments = _root_adjustments(rollout, idx)
                teacher_reference = reference
                if rollout.teacher_reference is not None:
                    teacher_reference = transfer(rollout.teacher_reference[idx])
                teacher = teacher_log_policy(teacher_reference, legal, transfer(adjustments))
                rev = reverse_kl(reverse_log_p, teacher, legal)
                weights = torch.where(transfer(rollout.override[idx]), args.override_weight, 1.0)
                anchor_rows = transfer(anchor_train[idx])
                if valid is not None:
                    searched = searched & valid
                    anchor_rows = anchor_rows & valid
                value_pred = value if args.value_weight else value.detach()
                returns = transfer(rollout.returns[idx])
                if valid is None:
                    value_mse = F.mse_loss(value_pred, returns, reduction="sum")
                    policy_kl = anchor.detach().sum()
                else:
                    value_mse = (value_pred - returns).square().masked_fill(~valid, 0).sum()
                    policy_kl = anchor.detach().masked_fill(~valid, 0).sum()
                terms = {
                    "rev_kl": (rev * weights).masked_fill(~searched, 0).sum(),
                    "anchor_kl": anchor.masked_fill(~anchor_rows, 0).sum(),
                    "value_mse": value_mse,
                    "policy_kl": policy_kl,
                }
                if use_forward:
                    forward_teacher = forward_kl(log_p, teacher, legal)
                    forward_anchor = forward_kl(log_p, reference, legal)
                    terms["distill_kl"] = (forward_teacher * weights).masked_fill(~searched, 0).sum()
                    terms["distill_anchor_kl"] = forward_anchor.masked_fill(~anchor_rows, 0).sum()
                # Battle PPO (plan 1): drive battle decisions by the realised outcome,
                # not only by imitating the search. Restricted to rows whose executed
                # action the student really sampled; teacher-executed rows have no valid
                # importance ratio. The advantage subtracts the critic's own prediction,
                # so it is a baseline rather than the raw return.
                if battle_train is not None:
                    onp_cpu = battle_train[idx]
                    if use_xla or onp_cpu.any():
                        onp = transfer(onp_cpu if valid_cpu is None else onp_cpu & valid_cpu)
                        adv_b = (transfer(rollout.returns[idx])
                                 - transfer(rollout.advantages[idx])).detach()
                        adv_b = torch.where(onp, adv_b, torch.zeros_like(adv_b))
                        chosen_b = transfer(rollout.actions[idx].astype(np.int64))
                        battle_logp = masked_log_policy(logits / args.rollout_temp, legal)
                        log_b = battle_logp.gather(1, chosen_b[:, None]).squeeze(1)
                        log_ratio_b = log_b - transfer(rollout.sampled_logp[idx])
                        ratio_b = log_ratio_b.masked_fill(~onp, 0).exp()
                        terms["battle_ppo"] = -torch.minimum(
                            ratio_b * adv_b,
                            ratio_b.clamp(1 - CLIP, 1 + CLIP) * adv_b).sum()

                camp = camp_train[idx]
                if use_xla and camp_enabled:
                    camp_mask = transfer(camp & valid_cpu)
                    log_camp = masked_log_policy(logits / args.camp_rollout_temp, legal)
                    chosen = transfer(rollout.actions[idx].astype(np.int64))
                    log_c = log_camp.gather(1, chosen[:, None]).squeeze(1)
                    log_ratio = (log_c - transfer(rollout.sampled_logp[idx])).masked_fill(~camp_mask, 0)
                    ratio = log_ratio.exp()
                    adv = transfer(rollout.advantages[idx]).masked_fill(~camp_mask, 0)
                    terms["camp_ppo"] = -torch.minimum(ratio * adv, ratio.clamp(1 - CLIP, 1 + CLIP) * adv).sum()
                elif camp.any():
                    camp_mask = transfer(camp)
                    log_camp = masked_log_policy(logits[camp_mask].float() / args.camp_rollout_temp, legal[camp_mask])
                    chosen = transfer(rollout.actions[idx[camp]].astype(np.int64))
                    log_camp = log_camp.gather(1, chosen[:, None]).squeeze(1)
                    ratio = (log_camp - transfer(rollout.sampled_logp[idx[camp]])).exp()
                    adv = transfer(rollout.advantages[idx[camp]])
                    terms["camp_ppo"] = -torch.minimum(ratio * adv, ratio.clamp(1 - CLIP, 1 + CLIP) * adv).sum()
                search_loss = terms["distill_kl"] if use_forward else terms["rev_kl"]
                anchor_loss = terms["distill_anchor_kl"] if use_forward else terms["anchor_kl"]
                loss = search_loss / denominators["rev_kl"] + args.anchor_weight * anchor_loss / denominators["anchor_kl"]
                if args.value_weight:
                    loss = loss + args.value_weight * terms["value_mse"] / denominators["value_mse"]
                if "camp_ppo" in terms:
                    loss = loss + args.camp_ppo_weight * terms["camp_ppo"] / denominators["camp_ppo"]
                if "battle_ppo" in terms:
                    loss = loss + args.battle_ppo_weight * terms["battle_ppo"] / denominators["battle_ppo"]
                for name, term in terms.items():
                    value_detached = term.detach().to(torch.float32 if use_xla else torch.float64)
                    detached[name] = detached[name] + value_detached if name in detached else value_detached
                loss.backward()
                if use_xla and len(minibatch) > args.microbatch:
                    xla_sync()
            if not graph_batch:
                grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            if overlap:
                # Stage only host arrays while kernels run, before the finite-check sync.
                nxt = start + args.minibatch
                prepared = student_graph.prepare(rollout, order[nxt:nxt + args.minibatch], anchor_train)
            *values, norm = torch.stack([*detached.values(), grad_norm]).cpu().tolist()
            if not np.isfinite(values).all():
                raise RuntimeError("nonfinite OPD loss or KL")
            summed = dict(zip(detached, values))
            batch_kl = summed["policy_kl"] / len(minibatch)
            max_kl = max(max_kl, batch_kl)
            kl_history.append((summed["policy_kl"], len(minibatch)))
            window_kl = None
            if len(kl_history) == kl_window:
                window_kl = sum(total for total, _ in kl_history) / sum(rows for _, rows in kl_history)
                max_window_kl = max(max_window_kl, window_kl)
            if args.kl_limit > 0 and window_kl is not None and window_kl > args.kl_limit:
                optimizer.zero_grad(set_to_none=True)
                stopped = True
                break
            if not np.isfinite(norm):
                raise RuntimeError("nonfinite OPD gradient norm")
            if lr_schedule is not None:
                for group in optimizer.param_groups:
                    group['lr'] = lr_schedule(steps)
            if use_xla:
                xla_optimizer_step(optimizer)
            else:
                optimizer.step()
            steps += 1
            totals.update(summed)
            counts.update(dict(rev_kl=int(rollout.searched[minibatch].sum()),
                               anchor_kl=int(anchor_train[minibatch].sum()),
                               camp_ppo=int(camp_train[minibatch].sum()),
                               value_mse=len(minibatch), policy_kl=len(minibatch)))
            if battle_train is not None:
                counts["battle_ppo"] += int(battle_train[minibatch].sum())
        if stopped:
            break
    counts["distill_kl"] = counts["rev_kl"]
    counts["distill_anchor_kl"] = counts["anchor_kl"]
    metrics = {name: total / max(1, counts[name]) for name, total in totals.items()}
    if student_graph is not None:
        metrics['graph_steps'] = student_graph.replays - initial_replays
    if not use_forward:
        metrics.update(distill_kl=metrics["rev_kl"], distill_anchor_kl=metrics["anchor_kl"])
    return dict(metrics, distill_loss=distill_loss, optimizer_steps=steps, kl_stopped=stopped,
                max_policy_kl=max_kl, max_window_policy_kl=max_window_kl)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    init = parser.add_mutually_exclusive_group(required=True)
    init.add_argument("--init", type=Path, help="initialize from a Legend checkpoint")
    init.add_argument("--student-512x16", action="store_true",
                      help="fresh EntityV2 on fixed rollout shards; forward KL by default, no PPO or drift stop")
    parser.add_argument('--student-width', type=int, choices=(512, 1024), default=512,
                        help='override width of fixed-shard student preset, retaining 16 layers and head dimension 32')
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--preregistration", type=Path, default=REGISTRY)
    parser.add_argument("--iterations", type=int, default=100)
    parser.add_argument("--collect-only", action="store_true",
                        help="collect rollouts to --shard-dir and exit; train later with --train-from")
    parser.add_argument("--train-from", type=Path, action="append",
                        help="train from shard directories written by --collect-only (repeatable)")
    parser.add_argument("--shard-dir", type=Path,
                        help="where --collect-only writes its shards")
    parser.add_argument("--shard-tag", default="w0",
                        help="prefix for this collector's shard files, so several "
                             "collectors can write into one directory without colliding")
    parser.add_argument("--reseed-base", type=int, default=None,
                        help="override the dynamic seed base, so parallel collectors "
                             "never generate the same campaign seeds")
    parser.add_argument("--forever", action="store_true", help="collect without an iteration limit")
    parser.add_argument("--max-seconds", type=float,
                        help="stop --collect-only after this many wall seconds, finishing the current shard "
                             "(use --forever to ignore --iterations)")
    parser.add_argument("--watch-weights", type=Path, help="reload student weights between collection shards")
    parser.add_argument("--cpu-bf16", action="store_true", help="autocast CPU collection policy forwards")
    parser.add_argument("--cuda-fp16", action="store_true", help="autocast eager CUDA collection policy forwards")
    parser.add_argument("--follow-shards", action="store_true", help="wait for new --train-from shards")
    parser.add_argument("--poll-interval", type=float, default=2.0)
    parser.add_argument("--max-shards", type=int, default=0, help="trainer shard limit (0 is unlimited)")
    parser.add_argument("--publish-weights", type=Path, help="atomically publish lightweight student weights")
    parser.add_argument("--publish-every", type=int, default=1)
    parser.add_argument("--amp-bf16", action="store_true", help="autocast CUDA update forwards")
    parser.add_argument("--fused-adam", action="store_true", help="use fused CUDA Adam")
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--workers", type=int, default=4, help="total workers across native rollouts and search")
    parser.add_argument("--torch-threads", "--threads", type=int, default=1)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--fast-inference", action="store_true", help="use packed CUDA inference for search and rollout")
    parser.add_argument("--eval-baseline", action="store_true", help="measure initial checkpoint on the 10k cohort")
    parser.add_argument("--cuda-memory-gib", type=float, default=8.0)
    parser.add_argument("--seed-base", type=int, default=DEFAULT_SEED_BASE + 1_000_000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--search-seed", type=int, default=0)
    parser.add_argument("--sims", type=int, default=16)
    parser.add_argument("--k", type=int, default=4)
    parser.add_argument("--lambda", "--strength", dest="strength", type=float, default=0.06)
    parser.add_argument("--min-visits", type=int, default=4)
    parser.add_argument("--tau", type=float, default=0.90)
    parser.add_argument("--frozen-teacher", action="store_true", help="search and label with a frozen copy of --init")
    parser.add_argument("--teacher-delta-clamp", type=float, default=3.0,
                        help="absolute limit for centered search corrections")
    parser.add_argument("--dagger-beta", type=float, default=0.0,
                        help="fraction of searched decisions where the teacher's action is executed "
                             "instead of the student's (DAgger); 0 reproduces plain on-policy distillation")
    parser.add_argument("--early-stop-win-drop", type=int,
                        help="stop if the second evaluation is down by more than this many wins from baseline")
    parser.add_argument("--rollout-temp", type=float, default=0.7, help="battle sampling temperature, 0 for greedy")
    parser.add_argument("--camp-rollout-temp", type=float, default=0.5, help="camp sampling temperature, 0 for greedy")
    parser.add_argument("--max-decisions", type=int, default=MAX_DECISIONS)
    parser.add_argument("--max-battle-actions", type=int, default=MAX_BATTLE_ACTIONS)
    parser.add_argument("--override-weight", type=float, default=2.0)
    parser.add_argument("--anchor-weight", type=float, default=1.0)
    parser.add_argument("--camp-ppo-weight", type=float, default=0.25)
    parser.add_argument("--value-weight", type=float, default=0.5)
    parser.add_argument("--battle-ppo-weight", type=float, default=0.0,
                        help="weight of the battle PPO surrogate; 0 reproduces pure imitation of the search")
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--adam-beta1", type=float, default=0.9)
    parser.add_argument("--adam-beta2", type=float, default=0.999)
    parser.add_argument("--adam-eps", type=float, default=1e-8)
    parser.add_argument("--epochs", type=int, help="full student corpus passes (default 1); otherwise per rollout (2)")
    parser.add_argument('--student-continuous', action='store_true',
                        help='repeat the fixed corpus until stopped; publish each epoch for external CPU eval')
    parser.add_argument("--mix-shards", type=int, help="student shards mixed per group (default 4)")
    parser.add_argument("--checkpoint-every", type=int, help="save student last checkpoint every N groups (default 1)")
    parser.add_argument("--resume", action="store_true", help="resume student from <out>.last.pt with identical config")
    parser.add_argument("--warmup-updates", type=int, help="student linear warmup before cosine decay (default 5%%)")
    parser.add_argument("--minibatch", type=int, default=512)
    parser.add_argument("--microbatch", type=int, help="gradient accumulation to bound CUDA memory; default 64 or full student batch with sufficient CUDA budget")
    parser.add_argument('--student-prefetch', action='store_true',
                        help='load one upcoming student group concurrently in host RAM')
    parser.add_argument('--student-async-save', action='store_true',
                        help='write one frozen CPU checkpoint concurrently with the next student group')
    parser.add_argument('--student-fp8', nargs='?', default=False, const=True,
                        choices=(True, 'mx', 'mx-sr', 'mx-ffn', 'mx-w1', 'mx-w2', 'mx-sr-w1',
                                 'mx-fwd', 'mx-dx', 'mx-dx-rows', 'mx-dx-gelu', 'mx-residual',
                                 'mx-lt-tn', 'mx-lt', 'mx-lt-direct', 'mx-lt-packed', 'mx-lt-dx-gelu'),
                        help='graph-only E4M3 encoder; optional MX block scaling with or without stochastic rounding')
    parser.add_argument('--student-pinned-snapshot', action='store_true',
                        help='queue snapshot copies into pinned host memory and wait once')
    parser.add_argument('--student-cuda-graph', action='store_true',
                        help='capture full student forward-KL batches; requires CUDA and microbatch=minibatch')
    parser.add_argument('--student-canonical-attention', action='store_true',
                        help='share board bias and use fused attention on verified canonical graph batches')
    parser.add_argument('--student-tight-pack', action='store_true',
                        help='reduce graph action padding, falling back to eager on overflow')
    parser.add_argument('--student-lookahead', action='store_true',
                        help='assemble the next graph batch on CPU while GPU kernels run')
    parser.add_argument('--student-fused-norm', action='store_true', help='fuse residual, LN and BF16 cast')
    parser.add_argument('--student-fused-gelu', action='store_true', help='fuse GELU backward and bias reduction')
    parser.add_argument("--distill-loss", choices=("reverse_kl", "forward_kl"),
                        help="KL direction for both searched rows and behavior anchors")
    parser.add_argument("--disable-ppo", action="store_true", help="omit both camp and battle PPO losses")
    parser.add_argument("--kl-limit", type=float,
                        help="halt this update above the reverse behavior KL limit (0 disables the halt)")
    parser.add_argument("--kl-window", type=int, default=1,
                        help="consecutive minibatches averaged for the behavior KL early-stop check")
    parser.add_argument("--replay-window", type=int, default=0,
                        help="sample the latest shard's row budget from this many recent --train-from shards")
    parser.add_argument("--eval-every", type=int, help="student epochs (default 1); otherwise iterations (5)")
    parser.add_argument("--eval-episodes", type=int, default=EPISODES, help="10k; small diagnostics for legacy runs only")
    parser.add_argument("--eval-batch-size", type=int, default=1024)
    args = parser.parse_args(argv)
    if args.student_continuous and (not args.student_512x16 or args.epochs is not None
                                    or args.eval_baseline or args.eval_every not in (None, 1)):
        parser.error('--student-continuous requires a student without --epochs or inline evaluations')
    if args.microbatch is None:
        args.microbatch = 64
        if args.student_512x16 and args.device.startswith('cuda') and args.amp_bf16 and args.cuda_memory_gib >= 32:
            args.microbatch = min(args.minibatch, 1024)
    if args.student_width != 512 and not args.student_512x16:
        parser.error('--student-width requires the fixed-shard student preset')
    if args.student_prefetch and not args.student_512x16:
        parser.error('--student-prefetch requires --student-512x16')
    if args.student_async_save and not args.student_512x16:
        parser.error('--student-async-save requires --student-512x16')
    if args.student_pinned_snapshot and not (args.student_512x16 and args.device.startswith('cuda')):
        parser.error('--student-pinned-snapshot requires a CUDA student')
    if (args.student_canonical_attention or args.student_tight_pack or args.student_lookahead) and not args.student_cuda_graph:
        parser.error('student graph fast paths require --student-cuda-graph')
    if (args.student_fused_norm or args.student_fused_gelu) and not (args.student_canonical_attention and args.amp_bf16):
        parser.error('student fusions require --student-canonical-attention and --amp-bf16')
    if args.student_fp8 and (not args.student_fused_norm or args.student_fused_gelu):
        parser.error('--student-fp8 requires fused norm and native GELU')
    if args.student_512x16:
        if not args.train_from or args.follow_shards or args.publish_weights or args.frozen_teacher:
            parser.error("--student-512x16 requires fixed --train-from data without live weights or --frozen-teacher")
        if args.kl_limit not in (None, 0):
            parser.error("--student-512x16 requires --kl-limit 0: the behavior policy is not the new student")
        if args.replay_window or args.eval_episodes != EPISODES:
            parser.error("student requires no replay and the complete 10000-episode cohort")
        if (args.max_decisions, args.max_battle_actions) != (512, 128):
            parser.error("student 10k evaluation requires decision/battle limits 512/128")
        args.mix_shards = 4 if args.mix_shards is None else args.mix_shards
        args.checkpoint_every = 1 if args.checkpoint_every is None else args.checkpoint_every
        if min(args.mix_shards, args.checkpoint_every) < 1 or (args.warmup_updates or 0) < 0:
            parser.error("student mixing and checkpoint intervals must be positive; warmup must be nonnegative")
        args.disable_ppo = True
    elif args.resume or any(v is not None for v in (args.mix_shards, args.checkpoint_every, args.warmup_updates)):
        parser.error("--resume, --mix-shards, --checkpoint-every and --warmup-updates require --student-512x16")
    if not valid_eval_count(args.eval_episodes):
        parser.error("use the shared 10000-episode cohort or 1-255 for smoke diagnostics")
    for key, student, legacy in (("epochs", 1, 2), ("eval_every", 1, 5)):
        if getattr(args, key) is None:
            setattr(args, key, student if args.student_512x16 else legacy)
    if args.kl_limit is None:
        args.kl_limit = 0.0 if args.student_512x16 else 0.05
    if args.distill_loss is None:
        args.distill_loss = "forward_kl" if args.student_512x16 else "reverse_kl"
    if args.student_cuda_graph and (not args.student_512x16 or args.distill_loss != 'forward_kl'
                                    or args.minibatch != args.microbatch
                                    or not re.fullmatch(r'cuda(?::[0-9]+)?', args.device)):
        parser.error('--student-cuda-graph requires CUDA student forward KL with microbatch=minibatch')
    if args.cuda_fp16 and (not re.fullmatch(r"cuda(?::[0-9]+)?", args.device)
                           or args.fast_inference or args.cpu_bf16):
        parser.error("--cuda-fp16 requires a CUDA device and is incompatible with --fast-inference and --cpu-bf16")
    args.leaf_critic = "battle"
    if min(args.iterations, args.batch_size, args.workers, args.torch_threads, args.sims, args.k,
           args.min_visits, args.max_decisions, args.max_battle_actions, args.epochs, args.minibatch,
           args.microbatch, args.kl_window, args.eval_every, args.eval_episodes, args.eval_batch_size) < 1:
        parser.error("counts, action limits and intervals must be positive")
    positive = (args.strength, args.lr, args.cuda_memory_gib, args.teacher_delta_clamp, args.adam_eps)
    if not all(np.isfinite(beta) and 0 <= beta < 1 for beta in (args.adam_beta1, args.adam_beta2)):
        parser.error("--adam-beta1 and --adam-beta2 must be in [0, 1)")
    nonnegative = (args.rollout_temp, args.camp_rollout_temp, args.override_weight, args.anchor_weight,
                   args.camp_ppo_weight, args.value_weight, args.dagger_beta, args.kl_limit)
    if not 0 <= args.dagger_beta <= 1:
        parser.error("--dagger-beta must be in [0, 1]")
    if (not all(np.isfinite(x) and x > 0 for x in positive)
            or not all(np.isfinite(x) and x >= 0 for x in nonnegative) or not 0 <= args.tau <= 1):
        parser.error("invalid temperature, weight, search, optimizer or memory setting")
    if any(seed is not None and not 0 <= seed < 2**64
           for seed in (args.seed_base, args.reseed_base, args.seed, args.search_seed)):
        parser.error("seeds must be uint64")
    if args.early_stop_win_drop is not None and (args.train_from or args.collect_only):
        parser.error("--early-stop-win-drop is only supported during online training")
    if args.early_stop_win_drop is not None and (not args.eval_baseline or args.early_stop_win_drop < 0):
        parser.error("--early-stop-win-drop requires --eval-baseline and a nonnegative threshold")
    if args.init and args.init.resolve() in {args.out.resolve(), last_checkpoint_path(args.out).resolve(),
                                           metrics_path(args.out).resolve()}:
        parser.error("output checkpoints must differ from --init")
    if not np.isfinite(args.poll_interval) or args.poll_interval <= 0 or args.max_shards < 0 or args.publish_every < 1:
        parser.error("--poll-interval and --publish-every must be positive, --max-shards nonnegative")
    if args.collect_only and args.train_from:
        parser.error("--collect-only and --train-from are mutually exclusive")
    if (args.forever or args.watch_weights or args.max_seconds is not None) and not args.collect_only:
        parser.error("--forever, --max-seconds and --watch-weights require --collect-only")
    if args.max_seconds is not None and (not np.isfinite(args.max_seconds) or args.max_seconds <= 0):
        parser.error("--max-seconds must be finite and positive")
    if (args.follow_shards or args.publish_weights or args.max_shards) and not args.train_from:
        parser.error("--follow-shards, --max-shards and --publish-weights require --train-from")
    if args.replay_window < 0 or (args.replay_window and not args.train_from):
        parser.error("--replay-window must be nonnegative and requires --train-from when enabled")
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", args.shard_tag):
        parser.error("invalid --shard-tag")
    if args.publish_weights and args.publish_weights.resolve() in {
        args.init.resolve(), args.out.resolve(), last_checkpoint_path(args.out).resolve(), metrics_path(args.out).resolve(),
    }:
        parser.error("--publish-weights must be separate from init, best, last and metrics")
    return args


def build_model_and_teacher(args, device):
    """Load the starting checkpoint, and the frozen teacher copy when requested."""
    if getattr(args, "student_512x16", False):
        shape = STUDENT_512
        if args.student_width == 1024:
            shape = dict(shape, d_model=1024, heads=32, ffn_width=4096)
        policy = make_policy("entity_v2", shape)
        payload = dict(format=CHECKPOINT_FORMAT, abi=ABI, contract=CONTRACT, feature_schema=feature_schema(),
                       model=dict(module="entity_v2"))
        return payload, PPOPolicy(policy, dual_critic=True).to(device), None
    payload = load_checkpoint(args.init)
    model = PPOPolicy(checkpoint_model(payload), payload.get("ppo_critic"), dual_critic=True,
                      battle_critic_state=payload.get("ppo_battle_critic"),
                      outside_critic_state=payload.get("ppo_outside_critic")).to(device)
    teacher = copy.deepcopy(model).eval().requires_grad_(False) if args.frozen_teacher else None
    return payload, model, teacher


def collector_rng(args):
    """Seeds for one collector.

    Parallel collectors must not generate the same campaign seeds. `--reseed-base`
    shifts the dynamic seed range; `--seed` keeps the rollout sampling stream distinct.
    Both land in the shard manifest so a shard's provenance is self-describing.
    """
    base = args.reseed_base if args.reseed_base is not None else args.seed_base
    return base, np.random.default_rng([args.seed, base & 0xFFFFFFFF])


def git_commit() -> str:
    """Commit the shards were collected from, so their provenance is self-describing."""
    import subprocess
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True,
                              cwd=Path(__file__).resolve().parents[1],
                              check=True).stdout.strip()
    except Exception:
        return "unknown"


@contextmanager
def stop_after_shard():
    stopping = Event()
    def request_stop(signum, frame):
        stopping.set()
    previous = {sig: signal.signal(sig, request_stop) for sig in (signal.SIGTERM, signal.SIGINT)}
    try:
        yield stopping
    finally:
        for sig, handler in previous.items():
            signal.signal(sig, handler)


@contextmanager
def exclusive_lock(path, *, blocking=True):
    with path.open("a") as handle:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | (0 if blocking else fcntl.LOCK_NB))
        except BlockingIOError:
            raise SystemExit(f"already running: {path}") from None
        yield


class StudentWeights:
    """Read the opened inode and update existing tensors used by captured graphs."""

    def __init__(self, init, path):
        self.path = path
        self.signature = None
        self.version = 0
        self.mtime_ns = init.stat().st_mtime_ns

    def reload(self, model, device):
        if self.path is None:
            return None
        try:
            handle = self.path.open("rb")
        except FileNotFoundError:
            return None
        with handle:
            stat = os.fstat(handle.fileno())
            signature = (stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns)
            if signature == self.signature:
                return None
            started = time.monotonic()
            payload = torch.load(handle, map_location="cpu", weights_only=False)
        if (not isinstance(payload, dict) or payload.get("format") != CHECKPOINT_FORMAT
                or payload.get("abi") != ABI):
            raise ValueError(f"{self.path}: invalid offline weights format or ABI")
        _check_checkpoint_compat(payload)
        version = payload.get("weights_version")
        if type(version) is not int or version <= self.version:
            raise ValueError(f"{self.path}: expected weights_version > {self.version}, got {version!r}")
        if payload["model"]["config"] != model.policy.spec():
            raise ValueError(f"{self.path}: student policy architecture changed")
        model.policy.load_state_dict(payload["model"]["state_dict"], strict=True)
        model.battle_critic.load_state_dict(payload["ppo_battle_critic"], strict=True)
        model.outside_critic.load_state_dict(payload["ppo_outside_critic"], strict=True)
        if torch.device(device).type == "cuda":
            torch.cuda.synchronize(device)
        self.signature, self.version, self.mtime_ns = signature, version, stat.st_mtime_ns
        return dict(event="weights_reloaded", weights_version=version, weights_mtime_ns=self.mtime_ns,
                    source_shard=payload.get("source_shard"), reload_seconds=time.monotonic() - started)


def publish_student(path, payload, model, version, shard):
    def state(module):
        return {name: tensor.detach().cpu() for name, tensor in module.state_dict().items()}

    weights = {key: payload[key] for key in ("format", "abi", "contract", "feature_schema")}
    weights.update(
        model=dict(module=payload["model"]["module"], config=model.policy.spec(), state_dict=state(model.policy)),
        ppo_dual_critic=True, ppo_battle_critic=state(model.battle_critic),
        ppo_outside_critic=state(model.outside_critic), objective="ppo", created_unix=int(time.time()),
        weights_version=version, source_shard=shard,
    )
    save_checkpoint(path, weights)
    return path.stat().st_mtime_ns


class CollectorManifest:
    """Share a data contract and reserve disjoint shard names and campaign seeds."""

    def __init__(self, args, seed_base, held_out):
        self.directory = args.shard_dir
        self.path = self.directory / "manifest.json"
        self.held_out = held_out
        self.tag = args.shard_tag
        with args.init.open("rb") as handle:
            init_sha256 = hashlib.file_digest(handle, "sha256").hexdigest()
        with args.preregistration.open("rb") as handle:
            preregistration_sha256 = hashlib.file_digest(handle, "sha256").hexdigest()
        self.settings = dict(
            method="on_policy_reverse_kl", kind="rollout_shards", commit=git_commit(),
            seed_base=seed_base, seed=args.seed, batch_size=args.batch_size, sims=args.sims,
            k=args.k, tau=args.tau, dagger_beta=args.dagger_beta, frozen_teacher=args.frozen_teacher,
            strength=args.strength, min_visits=args.min_visits, teacher_delta_clamp=args.teacher_delta_clamp,
            battle_ppo_weight=args.battle_ppo_weight, rollout_temp=args.rollout_temp,
            camp_rollout_temp=args.camp_rollout_temp, max_decisions=args.max_decisions,
            max_battle_actions=args.max_battle_actions, init=str(args.init.resolve()), init_sha256=init_sha256,
            preregistration_sha256=preregistration_sha256)
        self.provenance = dict(
            rollout_version=ROLLOUT_VERSION,
            shard_tag=self.tag, seed_base=seed_base, seed=args.seed, search_seed=args.search_seed,
            iterations=None if args.forever else args.iterations, max_seconds=args.max_seconds,
            device=args.device, cpu_bf16=args.cpu_bf16,
            cuda_fp16=getattr(args, "cuda_fp16", False),
            fast_inference=args.fast_inference, fast_precision=os.environ.get("ASTRA_FAST_PRECISION", "bf16"),
            workers=args.workers, torch_threads=args.torch_threads, commit=self.settings["commit"],
            watch_weights=str(args.watch_weights.resolve()) if args.watch_weights else None,
        )
        self.batch_size = args.batch_size

    @contextmanager
    def edit(self):
        # Only metadata and reservations are locked. Collection stays parallel.
        with exclusive_lock(self.directory / ".manifest.lock"):
            if self.path.is_file():
                current = json.loads(self.path.read_text())
                for key in self.settings.keys() - {"commit", "seed_base", "seed"}:
                    previous = current.get(key, self.settings[key])
                    if key == "init":
                        previous = str(Path(previous).resolve())
                    if previous != self.settings[key]:
                        raise SystemExit(f"{self.path}: {key} differs ({previous!r} vs {self.settings[key]!r})")
                    current.setdefault(key, self.settings[key])
            else:
                current = dict(self.settings, collectors=[], shards=[])
            yield current
            tmp = self.path.with_suffix(".tmp")
            tmp.write_text(json.dumps(current, indent=2, allow_nan=False) + "\n")
            os.replace(tmp, self.path)

    def register(self):
        with self.edit() as current:
            collectors = current.setdefault("collectors", [])
            for collector in collectors:
                if "seed_next" in collector:
                    continue
                # Legacy manifests only registered the intended count before writing shards.
                # Reserve the intended legacy range, including any interrupted shard.
                tag = collector["shard_tag"]
                pattern = re.compile(rf"{re.escape(tag)}-(\d+)\.npz")
                last = max((int(match[1]) for path in self.directory.glob("*.npz")
                            if (match := pattern.fullmatch(path.name))), default=0)
                last = max(last, collector["iterations"])
                generator = DynamicSeedGenerator(collector["seed_base"], excluded=self.held_out)
                for _ in range(last):
                    seeds = generator.next_batch(self.batch_size)
                collector.update(last_reserved=last, seed_next=seeds[-1] + 1 if last else collector["seed_base"])
            entry = next((c for c in collectors if c["shard_tag"] == self.tag), None)
            if entry is None:
                if any(c["seed_base"] == self.provenance["seed_base"] for c in collectors):
                    raise SystemExit(f"{self.path}: collector seed base already in use")
                entry = dict(last_reserved=0, seed_next=self.provenance["seed_base"])
                collectors.append(entry)
            else:
                for key in ("seed_base", "seed"):
                    if entry[key] != self.provenance[key]:
                        raise SystemExit(f"{self.path}: {self.tag} cannot change its {key}")
            entry.update(self.provenance, complete=False)
            current["complete"] = False

    def reserve(self):
        with self.edit() as current:
            entry = next(c for c in current["collectors"] if c["shard_tag"] == self.tag)
            iteration = entry["last_reserved"] + 1
            path = self.directory / f"{self.tag}-{iteration:05d}.npz"
            if path.exists():
                raise SystemExit(f"{path}: refusing to overwrite an existing shard")
            seeds = DynamicSeedGenerator(entry["seed_next"], excluded=self.held_out).next_batch(self.batch_size)
            for other in current["collectors"]:
                if other is entry:
                    continue
                other_limit = other["seed_next"]
                if entry["seed_next"] < max(other_limit, other["seed_base"] + 1) and seeds[-1] >= other["seed_base"]:
                    raise SystemExit(f"{self.path}: seed reservation for {self.tag} overlaps {other['shard_tag']}")
            entry.update(last_reserved=iteration, seed_next=seeds[-1] + 1)
        return iteration, path, seeds

    def record(self, name=None, complete=False):
        with self.edit() as current:
            if name is not None:
                current.setdefault("shards", []).append(name)
            if complete:
                entry = next(c for c in current["collectors"] if c["shard_tag"] == self.tag)
                entry["complete"] = True
                current["complete"] = all(c.get("complete", True) for c in current["collectors"])


def collect_to_shards(args, stopping) -> int:
    """Collect independent shards, swapping student weights only at boundaries."""
    run_started = time.monotonic()
    deadline = None if args.max_seconds is None else run_started + args.max_seconds
    timed_out = False
    if args.shard_dir is None:
        raise SystemExit("--collect-only requires --shard-dir")
    torch.set_num_threads(args.torch_threads)
    device = resolve_device(args.device)
    if device.type == "cuda":
        total = torch.cuda.get_device_properties(device).total_memory
        torch.cuda.set_per_process_memory_fraction(min(1.0, args.cuda_memory_gib * 2**30 / total), device)
    torch.manual_seed(args.seed)
    _, held_out = seed_splits(args.preregistration, args.eval_episodes)
    seed_base, rng = collector_rng(args)
    args.shard_dir.mkdir(parents=True, exist_ok=True)
    with exclusive_lock(args.shard_dir / f".collector-{args.shard_tag}.lock", blocking=False):
        manifest = CollectorManifest(args, seed_base, held_out)
        manifest.register()
        _, model, teacher = build_model_and_teacher(args, device)
        infer = Inference(model, device, args.batch_size, use_fast=args.fast_inference,
                          cpu_bf16=args.cpu_bf16, cuda_fp16=getattr(args, "cuda_fp16", False))
        teacher_infer = (Inference(teacher, device, args.batch_size, use_fast=args.fast_inference,
                                   cpu_bf16=args.cpu_bf16, cuda_fp16=getattr(args, "cuda_fp16", False))
                         if teacher is not None else None)
        weights = StudentWeights(args.init, args.watch_weights)
        written = 0
        while not stopping.is_set() and (args.forever or written < args.iterations):
            started = time.monotonic()
            if deadline is not None and started >= deadline:
                timed_out = True
                break
            reloaded = weights.reload(model, device)
            if reloaded:
                print(json.dumps(reloaded, allow_nan=False), flush=True)
            if stopping.is_set():
                break
            if deadline is not None and time.monotonic() >= deadline:
                timed_out = True
                break
            iteration, path, seeds = manifest.reserve()
            # Including the reserved index gives each shard its own sampling stream even on restart.
            if args.forever or args.watch_weights or args.max_seconds is not None or iteration != written + 1:
                rng = np.random.default_rng([args.seed, seed_base & 0xFFFFFFFF, iteration - 1])
            rollout, metrics = collect(model, seeds, args, rng, infer=infer, teacher_infer=teacher_infer)
            collected = time.monotonic()
            provenance = dict(shard_tag=args.shard_tag, seed_first=seeds[0], seed_last=seeds[-1],
                              rollout_version=rollout.rollout_version,
                              weights_version=weights.version, weights_mtime_ns=weights.mtime_ns)
            rollout.provenance = provenance
            rollout.save(path)
            manifest.record(path.name)
            written += 1
            del rollout
            record = dict(shard=path.name, iteration=iteration, **provenance, **metrics,
                          collect_seconds=collected - started, write_seconds=time.monotonic() - collected,
                          seconds=time.monotonic() - started)
            print(json.dumps(record, allow_nan=False), flush=True)
        manifest.record(complete=True)
    print(json.dumps(dict(event="collect_done", shards=written, dir=str(args.shard_dir),
                          interrupted=stopping.is_set(), timed_out=timed_out,
                          elapsed_seconds=time.monotonic() - run_started)), flush=True)
    return 0


class RolloutReplay:
    """Mix recent shards without increasing the number of rows seen by a training update."""

    def __init__(self, window, seed):
        self.shards = deque(maxlen=window)
        self.rng = np.random.default_rng([seed, 1])

    @staticmethod
    def _check_version(shard, source):
        if source.rollout_version == 1:
            # In-memory legacy shards may still carry arrays from Rollout.allocate.
            if any(getattr(source, name) is not None for name in V2_FIELDS):
                source = copy.copy(source)
                for name in V2_FIELDS:
                    setattr(source, name, None)
            return source
        if source.rollout_version != ROLLOUT_VERSION:
            raise ValueError(f"unsupported rollout version {source.rollout_version} in replay shard {shard}")

        # Use the writer's zero-row layout to avoid duplicating the V2 schema.
        layout = Rollout.allocate(0, source.obs, source.legal, source.root_actions.shape[1],
                                  uses_preview=False, frozen_teacher=False)
        for name in V2_FIELDS:
            value, expected = getattr(source, name), getattr(layout, name)
            shape = (len(source.obs), *expected.shape[1:])
            if not isinstance(value, np.ndarray) or value.shape != shape or value.dtype != expected.dtype:
                raise ValueError(f"invalid V2 field {name} in replay shard {shard}: expected {shape} {expected.dtype}")
        return source

    @staticmethod
    def check_layout(shards, latest):
        for path, source in shards:
            if (source.preview_shape != latest.preview_shape
                    or (source.previews is None) != (latest.previews is None)
                    or (source.teacher_reference is None) != (latest.teacher_reference is None)
                    or source.obs.shape[1:] != latest.obs.shape[1:]
                    or source.legal.shape[1:] != latest.legal.shape[1:]
                    or source.root_actions.shape[1:] != latest.root_actions.shape[1:]):
                raise ValueError(f"incompatible rollout layout in replay shard {path}")

    def add_and_sample(self, shard, latest):
        latest = self._check_version(shard, latest)
        self.shards.append((shard, latest))
        if len(self.shards) == 1:
            return latest, [(shard, len(latest.obs))]
        self.check_layout(self.shards, latest)

        # Spread the budget evenly, then redistribute any shortfall among shards
        # with rows left. Place any indivisible remainder in the newer shards.
        row_counts = [len(source.obs) for _, source in self.shards]
        quotas = [0] * len(row_counts)
        remaining = len(latest.obs)
        while remaining:
            eligible = [i for i in reversed(range(len(row_counts))) if quotas[i] < row_counts[i]]
            share, remainder = divmod(remaining, len(eligible))
            for position, i in enumerate(eligible):
                take = min(share + (position < remainder), row_counts[i] - quotas[i])
                quotas[i] += take
                remaining -= take

        selection = [(path, source, self.rng.choice(len(source.obs), size=quota, replace=False))
                     for (path, source), quota in zip(self.shards, quotas) if quota]
        if not selection:
            return latest, []
        return self.concatenate(selection), [(path, len(idx)) for path, _, idx in selection]

    @staticmethod
    def concatenate(selection):
        latest = selection[-1][1]
        # Only contributing shards determine the schema. V2 fields travel as a group.
        version = min(source.rollout_version for _, source, _ in selection)
        arrays = {name: np.concatenate([getattr(source, name)[idx] for _, source, idx in selection])
                  for name, value in vars(latest).items() if isinstance(value, np.ndarray)
                  and (version == 2 or name not in V2_FIELDS)}
        previews = (None if latest.previews is None else
                    [source.previews[i] for _, source, idx in selection
                     for i in (range(len(source.obs)) if isinstance(idx, slice) else idx)])
        arrays.setdefault("teacher_reference", None)
        return Rollout(**arrays, previews=previews, preview_shape=latest.preview_shape,
                       rollout_version=version)


class ShardQueue:
    REPLAY_CONTRACT_FIELDS = ("method", "frozen_teacher", "dagger_beta", "init_sha256", "preregistration_sha256",
                              "k", "sims", "tau", "strength", "min_visits", "teacher_delta_clamp",
                              "rollout_temp", "camp_rollout_temp", "max_decisions", "max_battle_actions")

    def __init__(self, directories, follow, *, replay=False, registry_digest=None, ppo_temperatures=None):
        self.directories = tuple(dict.fromkeys(directory.resolve() for directory in directories))
        self.follow = follow
        self.replay_contract = {} if replay or registry_digest else None
        self.registry_digest = registry_digest
        self.ppo_temperatures = ppo_temperatures or {}
        self.validated = set()
        self.seen = set()

    def scan(self):
        ready = []
        for directory in self.directories:
            if directory not in self.validated:
                manifest = directory / "manifest.json"
                try:
                    metadata = json.loads(manifest.read_text())
                except FileNotFoundError:
                    if self.follow:
                        continue
                    raise SystemExit(f"{manifest} missing; was this collected with --collect-only?") from None
                if metadata.get("kind") != "rollout_shards":
                    raise SystemExit(f"{manifest}: not a rollout shard manifest")
                for field, temp in self.ppo_temperatures.items():
                    if field in metadata and metadata[field] != temp:
                        raise SystemExit(f"{manifest}: PPO {field}={temp} differs from collector {metadata[field]}")
                check_collector_seeds(manifest, metadata)
                if self.registry_digest:
                    if (not metadata.get("complete") or metadata.get("preregistration_sha256") != self.registry_digest
                            or not set(self.REPLAY_CONTRACT_FIELDS).issubset(metadata)):
                        raise SystemExit(f"{manifest}: incomplete source contract or wrong seed registry")
                    names = metadata.get("shards", [])
                    actual = {p.name for p in directory.glob("*.npz") if p.is_file()}
                    if not names or len(names) != len(actual) or set(names) != actual:
                        raise SystemExit(f"{manifest}: shard inventory mismatch")
                if self.replay_contract is not None:
                    for field in self.REPLAY_CONTRACT_FIELDS:
                        if field in metadata and self.replay_contract.setdefault(field, metadata[field]) != metadata[field]:
                            raise SystemExit(f"{manifest}: incompatible replay contract field {field}")
                self.validated.add(directory)
            for shard in directory.glob("*.npz"):
                if shard in self.seen or shard.name.startswith(".") or shard.name.endswith(".tmp.npz"):
                    continue
                try:
                    stat = shard.stat()
                except FileNotFoundError:
                    continue
                if shard.is_file():
                    ready.append((shard, stat.st_mtime_ns))
        if self.follow and len(self.validated) != len(self.directories):
            return []
        # Retain the legacy lexical order for offline training.
        if self.follow:
            ready.sort(key=lambda item: (item[1], item[0].name, item[0]))
        else:
            ready.sort(key=lambda item: (self.directories.index(item[0].parent), item[0].name))
        return ready


def train_from_shards(args, stopping) -> int:
    """Train from a finite snapshot or follow a live, atomically published shard queue."""
    args.out.parent.mkdir(parents=True, exist_ok=True)
    lock = args.out.with_name(args.out.name + ".trainer.lock")
    with exclusive_lock(lock, blocking=False):
        outputs = [args.out, last_checkpoint_path(args.out), metrics_path(args.out)]
        if args.publish_weights:
            args.publish_weights.parent.mkdir(parents=True, exist_ok=True)
            with exclusive_lock(args.publish_weights.with_name(args.publish_weights.name + ".publisher.lock"),
                                blocking=False):
                return _train_from_shards(args, stopping, outputs + [args.publish_weights])
        return _train_from_shards(args, stopping, outputs)


def validate_student_targets(rollout, shard):
    legal, roots = rollout.legal, rollout.root_actions
    if (not len(legal) or not legal.any(axis=1).all() or not np.isfinite(rollout.returns).all()
            or rollout.preview_shape != (ACTION_COUNT, LEGEND_PREVIEW_DIM)):
        raise ValueError(f"{shard}: invalid legal mask, return or preview layout")
    for reference in (rollout.behavior_logp, rollout.teacher_reference):
        if reference is not None and not np.isfinite(reference[legal]).all():
            raise ValueError(f"{shard}: nonfinite legal reference")
    valid = roots >= 0
    rows, cols = np.nonzero(valid)
    ordered = np.sort(roots, axis=1)
    if (not np.array_equal(valid.any(axis=1), rollout.searched) or (roots < -1).any()
            or (roots >= legal.shape[1]).any() or not legal[rows, roots[rows, cols]].all()
            or ((ordered[:, 1:] == ordered[:, :-1]) & (ordered[:, 1:] >= 0)).any()
            or not np.isfinite(rollout.root_adjustments[valid]).all()):
        raise ValueError(f"{shard}: invalid search targets")


def load_student_group(paths):
    shards = []
    for path in paths:
        source = RolloutReplay._check_version(path, Rollout.load(path))
        validate_student_targets(source, path)
        shards.append((path, source))
    RolloutReplay.check_layout(shards, source)
    if len(shards) == 1:
        return source
    return RolloutReplay.concatenate([(path, data, slice(None)) for path, data in shards])


def evaluate_opd(model, args):
    seeds = cohort_seeds()[:args.eval_episodes]
    smoke = args.eval_episodes != EPISODES
    summary, rows = evaluate_campaigns(
        model.policy, seeds, mode="model", workers=args.workers, device=args.device,
        batch_size=args.eval_batch_size, max_decisions=args.max_decisions if smoke else MAX_DECISIONS,
        max_battle_actions=args.max_battle_actions if smoke else MAX_BATTLE_ACTIONS)
    if not smoke and (summary['episodes'] != EPISODES or [row['seed'] for row in rows] != seeds
                      or not summary['greedy'] or summary['search_expansions'] != 0):
        raise RuntimeError(f"expected the complete ordered zero-search {COHORT} cohort")
    if not args.student_512x16:
        return dict(cohort=None if smoke else COHORT, smoke=smoke, eval_episodes=len(seeds), eval_wins=summary['wins'],
                    eval_mean_clears=summary['total_cleared'] / len(seeds))
    return dict(cohort=COHORT, episodes=EPISODES, wins_10k=summary['wins'],
                mean_clears_10k=summary['total_cleared'] / EPISODES)


@contextmanager
def student_writer(enabled):
    # Keep at most one immutable CPU snapshot in flight, inside the trainer lock.
    pending = None

    def drain():
        nonlocal pending
        if pending is not None:
            previous, pending = pending, None
            previous.result()

    def publish(path, snapshot):
        nonlocal pending
        drain()
        if pool is None:
            save_checkpoint(path, snapshot)
        else:
            pending = pool.submit(save_checkpoint, path, snapshot)

    with (ThreadPoolExecutor(max_workers=1) if enabled else nullcontext()) as pool:
        try:
            yield publish, drain
        finally:
            drain()


def publish_epoch(last, epoch):
    # Each save atomically replaces last. Link the completed inode, never a moving symlink.
    path = last.parent / f'epoch-{epoch:06d}.pt'
    try:
        os.link(last, path)
    except FileExistsError:
        if path.is_symlink() or not path.samefile(last):
            raise


def train_student(args, stopping, ready, source_contract, device):
    paths = [path for path, _ in ready]
    if args.student_continuous:
        sizes, digest = student_inventory(paths, args)
        plan = []
        append_epoch(plan, sizes, args)
    else:
        plan, digest = student_plan(paths, args)
    planned = plan[-1].steps_after
    total = None if args.student_continuous else planned
    warmup = planned // 20 if args.warmup_updates is None else args.warmup_updates
    if warmup >= planned:
        raise SystemExit(f"warmup must be shorter than the {planned} planned optimizer steps")
    settings = json.loads(json.dumps(vars(args), default=str))
    settings.pop('resume')
    if args.student_continuous:
        settings.pop('epochs')
    else:
        settings.pop('student_continuous')
    if settings['student_width'] == 512:
        settings.pop('student_width')
    # Preserve existing resume contracts when new fast paths are off.
    for flag in ('student_async_save', 'student_prefetch', 'student_cuda_graph',
                 'student_canonical_attention', 'student_tight_pack', 'student_lookahead',
                 'student_fused_norm', 'student_fused_gelu', 'student_pinned_snapshot', 'student_fp8'):
        if not settings[flag]:
            settings.pop(flag)
    settings['clear_reward'] = REWARD.clear
    contract = dict(version=1, settings=settings, source=source_contract, inventory_sha256=digest,
                    cohort=COHORT, seed_base=SEED_BASE, total_steps=total, warmup=warmup)
    training = dict(method="offline_student", commit=git_commit(), settings=settings, gamma=1.0,
                    single_battle=False, dual_critic=True, xp_reward_scale=REWARD.xp_scale,
                    xp_reward_cap=REWARD.xp_cap, battle_timeout_as_defeat=REWARD.timeout_as_defeat,
                    battle_timeout_penalty=REWARD.timeout_penalty, value_loss_weight=args.value_weight,
                    source_contract=source_contract, distill_loss=args.distill_loss, disable_ppo=True,
                    eval_cohort=COHORT, eval_seed_base=SEED_BASE, eval_episodes=EPISODES)
    base, model, _ = build_model_and_teacher(args, device)
    optimizer = make_optimizer(model, args)
    last = last_checkpoint_path(args.out)
    log = metrics_path(args.out)
    cursor, best, history = 0, (-1, -1), []
    if args.resume:
        if not last.is_file():
            raise SystemExit(f"missing resume checkpoint: {last}")
        saved = load_checkpoint(last)
        _check_checkpoint_compat(saved)
        if args.student_continuous:
            # Reconstruct the same shuffled groups and global Adam step at the cursor.
            if saved['student_state']['completed_groups'] != len(saved['history']):
                raise SystemExit('invalid continuous student history')
            while len(plan) < len(saved['history']):
                append_epoch(plan, sizes, args)
        cursor, best, history = restore_student(saved, model, optimizer, contract, plan, device)
        if args.student_continuous and plan[cursor - 1].end_epoch:
            publish_epoch(last, plan[cursor - 1].epoch)  # recover a crash between save and link
        if best[0] >= 0 and not args.out.is_file():
            raise SystemExit(f"missing best checkpoint: {args.out}")
        training['resumed_from_commit'] = saved['training']['commit']
        del saved
        # A crash may leave diagnostics ahead of (or behind) the atomic checkpoint.
        # Rebuild only this run's log from its durable history under the trainer lock.
        tmp = log.with_name(log.name + '.tmp')
        tmp.write_text(''.join(json.dumps(row, allow_nan=False) + '\n' for row in history))
        os.replace(tmp, log)

    def checkpoint(*, publish_best=False):
        drain()
        snapshot = _snapshot_ppo_payload(base, model, optimizer, training, cursor, history[-1], history,
                                         pinned=args.student_pinned_snapshot)
        snapshot['student_state'] = dict(
            contract=contract, completed_groups=cursor, steps=plan[cursor - 1].steps_after,
            best=best, adam_entries=len(optimizer.state), torch_rng=torch.get_rng_state(),
            cuda_rng=torch.cuda.get_rng_state(device) if device.type == 'cuda' else None)
        # Do not acknowledge a new best in last until its file is durable.
        if publish_best:
            save_checkpoint(args.out, snapshot)
        publish(last, snapshot)

    once = copy.copy(args)
    once.epochs = 1  # update() shuffles the union of the group's rows exactly once.
    graph = StudentGraph(model, once) if args.student_cuda_graph else None
    loader = ThreadPoolExecutor(max_workers=1) if args.student_prefetch else nullcontext()
    next_group = None
    with loader as pool, log.open('a' if args.resume else 'x') as metrics, \
            student_writer(args.student_async_save) as (publish, drain):
        def emit(record):
            history.append(record)
            line = json.dumps(record, allow_nan=False)
            print(line, flush=True)
            metrics.write(line + '\n')
            metrics.flush()

        if not cursor and args.eval_baseline and not stopping.is_set():
            emit(dict(event='baseline', epoch=0, **evaluate_opd(model, args)))
        while not stopping.is_set():
            # The last checkpoint can represent completed updates awaiting evaluation.
            if cursor and history[-1].get('pending_eval'):
                drain()
                result = evaluate_opd(model, args)
                score = (result['wins_10k'], result['mean_clears_10k'])
                emit(dict(event='evaluation', epoch=plan[cursor - 1].epoch, group=cursor, **result))
                improved = score > best
                best = max(best, score)
                checkpoint(publish_best=improved)
                continue
            if cursor == len(plan):
                if not args.student_continuous:
                    break
                append_epoch(plan, sizes, args)
            group = plan[cursor]
            started = time.monotonic()
            data = load_student_group(group.paths) if next_group is None else next_group.result()
            next_group = None
            if pool is not None and cursor + 1 < len(plan) and not stopping.is_set():
                next_group = pool.submit(load_student_group, plan[cursor + 1].paths)
            load_wait = time.monotonic() - started
            rng = np.random.default_rng([args.seed, group.epoch, cursor, 1])
            stats = update(model, optimizer, data, once, rng, student_graph=graph, lr_schedule=lambda step: student_lr(
                group.steps_before + step, total, args.lr, warmup))
            del data
            if stats['optimizer_steps'] != group.steps_after - group.steps_before:
                raise RuntimeError('student update count differs from the fixed epoch plan')
            cursor += 1
            pending = not args.student_continuous and group.end_epoch and (
                group.epoch % args.eval_every == 0 or cursor == len(plan))
            emit(dict(event='update', epoch=group.epoch, group=cursor, rows=group.rows,
                      load_wait_s=load_wait,
                      shards=[str(p) for p in group.paths], total_steps=group.steps_after,
                      lr=optimizer.param_groups[0]['lr'], seconds=time.monotonic() - started,
                      pending_eval=pending, **stats))
            if group.end_epoch or cursor % args.checkpoint_every == 0 or stopping.is_set():
                checkpoint()
            if args.student_continuous and group.end_epoch:
                drain()
                publish_epoch(last, group.epoch)
    print(json.dumps(dict(event='train_done', completed_groups=cursor, best_wins_10k=best[0],
                          interrupted=stopping.is_set())), flush=True)
    return 0


def _train_from_shards(args, stopping, fresh_outputs):
    if not args.resume and (existing := next((path for path in fresh_outputs if path.exists()), None)):
        raise SystemExit(f"{existing} already exists; use a fresh trainer output directory")
    registry_digest = hashlib.sha256(args.preregistration.read_bytes()).hexdigest()
    ppo_temperatures = {}
    if not args.disable_ppo:
        if args.battle_ppo_weight and args.rollout_temp > 0:
            ppo_temperatures['rollout_temp'] = args.rollout_temp
        if args.camp_ppo_weight and args.camp_rollout_temp > 0:
            ppo_temperatures['camp_rollout_temp'] = args.camp_rollout_temp
    queue = ShardQueue(args.train_from, args.follow_shards, replay=bool(args.replay_window),
                       ppo_temperatures=ppo_temperatures,
                       registry_digest=registry_digest if args.student_512x16 else None)
    ready = queue.scan()
    if not ready and not args.follow_shards:
        raise SystemExit("no shards found; nothing to train on")
    limit = args.max_shards or None
    if not args.follow_shards:
        limit = min(limit, len(ready)) if limit else len(ready)

    torch.set_num_threads(args.torch_threads)
    device = resolve_device(args.device)
    if device.type == "cuda":
        total = torch.cuda.get_device_properties(device).total_memory
        torch.cuda.set_per_process_memory_fraction(min(1.0, args.cuda_memory_gib * 2**30 / total), device)
    torch.manual_seed(args.seed)
    if args.student_512x16:
        return train_student(args, stopping, ready, queue.replay_contract, device)
    rng = np.random.default_rng(args.seed)
    dev_seeds, _ = seed_splits(args.preregistration, args.eval_episodes)
    payload, model, _ = build_model_and_teacher(args, device)
    optimizer = make_optimizer(model, args)
    best = (-1, -1)
    history: list[dict] = []

    replay = RolloutReplay(args.replay_window, args.seed) if args.replay_window else None
    settings = json.loads(json.dumps(vars(args), default=str))
    settings["clear_reward"] = REWARD.clear
    training = dict(method="shard_opd", commit=git_commit(),
                    settings=settings, gamma=1.0, single_battle=False, dual_critic=True,
                    xp_reward_scale=REWARD.xp_scale, xp_reward_cap=REWARD.xp_cap,
                    battle_timeout_as_defeat=REWARD.timeout_as_defeat, battle_timeout_penalty=REWARD.timeout_penalty,
                    value_loss_weight=args.value_weight, dev_seeds=dev_seeds, source_contract=queue.replay_contract,
                    distill_loss=args.distill_loss, disable_ppo=args.disable_ppo,
                    replay_window=args.replay_window, kl_limit=args.kl_limit, kl_window=args.kl_window,
                    adam_betas=list(optimizer.defaults["betas"]), adam_eps=optimizer.defaults["eps"])
    iteration, version, published_mtime_ns = 0, 0, None
    with metrics_path(args.out).open("x") as metrics_file:
        def emit(record):
            line = json.dumps(record, allow_nan=False)
            print(line, flush=True)
            metrics_file.write(line + "\n")
            metrics_file.flush()

        if args.eval_baseline and not stopping.is_set():
            emit(dict(iteration=0, **evaluate_opd(model, args)))
        idle_since = None
        while not stopping.is_set() and (limit is None or iteration < limit):
            if args.follow_shards:
                ready = queue.scan()
            if not ready:
                if idle_since is None:
                    idle_since = time.monotonic()
                    emit(dict(event="trainer_idle", queue_depth=0, waiting_manifests=
                              len(queue.directories) - len(queue.validated), weights_version=version))
                stopping.wait(args.poll_interval)
                continue
            idle_seconds = 0.0 if idle_since is None else time.monotonic() - idle_since
            idle_since = None
            shard, mtime_ns = ready[0]
            queue_depth = len(ready)
            if not args.follow_shards:
                ready = ready[1:]
            if stopping.is_set():
                break
            started = time.monotonic()
            shard_age = max(0.0, (time.time_ns() - mtime_ns) / 1e9)
            iteration += 1
            rollout = Rollout.load(shard)
            provenance = rollout.provenance or {}
            loaded = time.monotonic()
            replay_stats = {}
            if replay is not None:
                rollout, source_rows = replay.add_and_sample(shard, rollout)
                replay_stats = dict(replay_window_count=len(replay.shards),
                                    replay_source_shards=[path.name for path, _ in source_rows],
                                    replay_source_rows={str(path): count for path, count in source_rows})
            record = dict(iteration=iteration, shard=shard.name, source_path=str(shard),
                          rows=int(len(rollout.actions)), queue_depth=queue_depth, shard_age_seconds=shard_age,
                          load_seconds=loaded - started, idle_seconds=idle_seconds,
                          shard_weights_version=provenance.get("weights_version"),
                          shard_weights_mtime_ns=provenance.get("weights_mtime_ns"),
                          **replay_stats, **update(model, optimizer, rollout, args, rng))
            del rollout
            queue.seen.add(shard)
            record["update_seconds"] = time.monotonic() - loaded
            if args.publish_weights and iteration % args.publish_every == 0:
                publish_started = time.monotonic()
                version = iteration
                published_mtime_ns = publish_student(args.publish_weights, payload, model, version, shard.name)
                record["publish_seconds"] = time.monotonic() - publish_started
            record.update(weights_version=version, weights_mtime_ns=published_mtime_ns)
            if iteration % args.eval_every == 0 or iteration == limit:
                eval_started = time.monotonic()
                record.update(evaluate_opd(model, args))
                record["eval_seconds"] = time.monotonic() - eval_started
            record["seconds_per_iter"] = time.monotonic() - started
            if record.get("eval_wins") is not None:
                history.append(record)
                snapshot = _snapshot_ppo_payload(payload, model, optimizer, training, iteration, record, history)
                save_checkpoint(last_checkpoint_path(args.out), snapshot)
                score = (record["eval_wins"], record["eval_mean_clears"])
                if score > best:
                    save_checkpoint(args.out, snapshot)
                    best = score
                del snapshot
            elif not args.follow_shards:
                history.append(record)
            emit(record)
    print(json.dumps(dict(event="train_done", shards=iteration, best_eval_wins=best[0],
                          weights_version=version, interrupted=stopping.is_set())), flush=True)
    return 0


def main(argv=None):
    args = parse_args(argv)
    if args.collect_only or args.train_from:
        with stop_after_shard() as stopping:
            return collect_to_shards(args, stopping) if args.collect_only else train_from_shards(args, stopping)
    torch.set_num_threads(args.torch_threads)
    device = resolve_device(args.device)
    if device.type == "cuda":
        total = torch.cuda.get_device_properties(device).total_memory
        torch.cuda.set_per_process_memory_fraction(min(1.0, args.cuda_memory_gib * 2**30 / total), device)
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    dev_seeds, held_out = seed_splits(args.preregistration, args.eval_episodes)
    seed_generator = DynamicSeedGenerator(args.seed_base, excluded=held_out)
    payload = load_checkpoint(args.init)
    model = PPOPolicy(checkpoint_model(payload), payload.get("ppo_critic"), dual_critic=True,
                      battle_critic_state=payload.get("ppo_battle_critic"),
                      outside_critic_state=payload.get("ppo_outside_critic")).to(device)
    teacher = copy.deepcopy(model).eval().requires_grad_(False) if args.frozen_teacher else None
    optimizer = make_optimizer(model, args)
    settings = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
    settings["clear_reward"] = REWARD.clear
    training = dict(method=f"on_policy_{args.distill_loss}", settings=settings, gamma=1.0, single_battle=False,
                    dual_critic=True, dynamic_seeds=True, xp_reward_scale=REWARD.xp_scale,
                    xp_reward_cap=REWARD.xp_cap, battle_timeout_as_defeat=True,
                    battle_timeout_penalty=REWARD.timeout_penalty, dev_seeds=dev_seeds,
                    max_battle_actions=args.max_battle_actions, eval_max_battle_actions=args.max_battle_actions,
                    epochs=args.epochs, kl_limit=args.kl_limit, kl_window=args.kl_window, clip=CLIP, grad_clip=1.0,
                    value_loss_weight=args.value_weight, adam_betas=list(optimizer.defaults["betas"]),
                    adam_eps=optimizer.defaults["eps"])
    def emit(metrics_file, record):
        line = json.dumps(record, allow_nan=False)
        print(line, flush=True)
        metrics_file.write(line + "\n")
        metrics_file.flush()

    best = (-1, -1)
    history = []
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with metrics_path(args.out).open("w") as metrics_file:
        baseline = evaluate_opd(model, args) if args.eval_baseline else None
        if baseline is not None:
            emit(metrics_file, dict(iteration=0, **baseline))
        infer = Inference(model, device, args.batch_size, use_fast=args.fast_inference,
                          cpu_bf16=args.cpu_bf16, cuda_fp16=getattr(args, "cuda_fp16", False))
        teacher_infer = (Inference(teacher, device, args.batch_size, use_fast=args.fast_inference,
                                   cpu_bf16=args.cpu_bf16, cuda_fp16=getattr(args, "cuda_fp16", False))
                         if teacher is not None else None)
        for iteration in range(1, args.iterations + 1):
            started = time.monotonic()
            seeds = seed_generator.next_batch(args.batch_size)
            rollout, rollout_metrics = collect(model, seeds, args, rng, infer=infer, teacher_infer=teacher_infer)
            record = dict(iteration=iteration, **rollout_metrics, **update(model, optimizer, rollout, args, rng),
                          seed_first=seeds[0], seed_last=seeds[-1], eval_wins=None, eval_mean_clears=None)
            del rollout
            # Evaluate the final iteration too so short runs produce both checkpoints.
            if iteration % args.eval_every == 0 or iteration == args.iterations:
                record.update(evaluate_opd(model, args))
            early_stop = (args.early_stop_win_drop is not None and iteration == 2 * args.eval_every
                          and baseline["eval_wins"] - record["eval_wins"] > args.early_stop_win_drop)
            if early_stop:
                record["early_stop_reason"] = "second_eval_below_baseline"
            if device.type == "cuda":
                record["cuda_peak_reserved_mib"] = torch.cuda.max_memory_reserved(device) / 2**20
            record["seconds_per_iter"] = time.monotonic() - started
            history.append(record)
            if record["eval_wins"] is not None:
                snapshot = _snapshot_ppo_payload(payload, model, optimizer, training, iteration, record, history)
                save_checkpoint(last_checkpoint_path(args.out), snapshot)
                score = (record["eval_wins"], record["eval_mean_clears"])
                if score > best:
                    save_checkpoint(args.out, snapshot)
                    best = score
                del snapshot
            emit(metrics_file, record)
            if early_stop:
                break


if __name__ == "__main__":
    raise SystemExit(main())
