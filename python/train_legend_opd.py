#!/usr/bin/env python3
"""On-policy reverse-KL distillation from public-information Legend search."""
from __future__ import annotations

import argparse
from collections import Counter
import copy
from dataclasses import dataclass
import json
import os
from pathlib import Path
import time

import numpy as np
import torch
from torch.nn import functional as F

from astrals import Batch, Status
from eval_legend_model import BATTLE, CAMP, DRAFT, MAX_BATTLE_ACTIONS, MAX_DECISIONS, cleared, evaluate_campaigns
from legend_tree_search import Advisor, Inference, Reward, Root
from train_legend_ppo import (CLIP, DEFAULT_SEED_BASE, REGISTRY, DynamicSeedGenerator, PPOPolicy,
                              _snapshot_ppo_payload, last_checkpoint_path)
from train_offline import checkpoint_model, load_checkpoint, metrics_path, save_checkpoint


REWARD = Reward(clear=0.1, xp_scale=0.0005, xp_cap=100.0, timeout_as_defeat=True, timeout_penalty=-1.0)


def seed_splits(path, eval_episodes):
    splits = json.loads(path.read_text())["splits"]
    required = {"dev", "dev2", "train", "acceptance", "final"}
    if missing := required - splits.keys():
        raise ValueError(f"preregistration missing splits: {sorted(missing)}")
    by_split = {name: [entry["campaign_seed"] for entry in split["entries"]]
                for name, split in splits.items()}
    for name, seeds in by_split.items():
        if (not seeds or len(seeds) != len(set(seeds))
                or any(type(seed) is not int or not 0 <= seed < 2**64 for seed in seeds)):
            raise ValueError(f"invalid preregistered seeds in {name}")
    excluded = {seed for name, seeds in by_split.items() if name != "train" for seed in seeds}
    dev = by_split["dev2"][:eval_episodes]
    if len(dev) != eval_episodes or set(by_split["train"]) & excluded:
        raise ValueError("insufficient dev2 seeds or overlapping train/held-out seeds")
    return dev, excluded


def masked_log_policy(logits, legal):
    return F.log_softmax(logits.float().masked_fill(~legal, -torch.inf), dim=-1)


def reverse_kl(log_p, log_target, legal):
    """Exact row-wise KL, keeping both student factors differentiable in FP32."""
    log_p = log_p.float()
    # Mask the operands before subtraction to keep -inf - -inf out of the graph.
    difference = log_p.masked_fill(~legal, 0) - log_target.detach().float().masked_fill(~legal, 0)
    return (log_p.masked_fill(~legal, -torch.inf).exp() * difference).sum(dim=-1)


def root_deltas(root, strength, clamp=None):
    actions, visits, values = [], [], []
    for action, edge in zip(root.actions, root.edges):
        if edge.visits:
            actions.append(action)
            visits.append(edge.visits)
            values.append(edge.mean)
    if not actions:
        raise RuntimeError("searched root has no visited actions")
    delta = (np.asarray(values) - np.average(values, weights=visits)) / strength
    if clamp is not None:
        delta = np.clip(delta, -clamp, clamp)
    return np.asarray(actions, dtype=np.intp), delta.astype(np.float32)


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
        )

    def finish(self, count):
        for name, data in vars(self).items():
            if isinstance(data, np.ndarray):
                setattr(self, name, data[:count])
        outside = ~self.battle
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
        arrays = {}
        for name, data in vars(self).items():
            if isinstance(data, np.ndarray):
                arrays[name] = data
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
            )
        return rollout


@torch.inference_mode()
def collect(model, seeds, args, rng, *, infer=None, teacher_infer=None):
    model.eval()
    n = len(seeds)
    capacity = min(n * min(args.k, args.sims), args.batch_size)
    if infer is None:
        infer = Inference(model, args.device, args.batch_size, use_fast=args.fast_inference)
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
            rollout.on_policy[pages] = legal_batch.sum(axis=1) > 1
            rollout.advantages[pages] = values[np.arange(len(slots)), (~is_battle).astype(np.intp)]
            if previews is not None:
                rollout.preview_shape = previews.shape[1:]
                for preview in previews:
                    ids = np.flatnonzero(preview.any(axis=-1)).astype(np.int16)
                    rollout.previews.append((ids, preview[ids]))
            for j, (i, root) in enumerate(zip(searched_rows, roots)):
                ids, delta = root_deltas(root, args.strength, args.teacher_delta_clamp)
                row = cursor + i
                rollout.root_actions[row, :len(ids)] = ids
                rollout.root_adjustments[row, :len(ids)] = delta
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
                    stats["wins"] += int(terminal and result[slot, 0] > 0)
                    stats["clears"] += cleared(obs[slot]) - cleared(rollout.obs[traces[slot][0][0]])
                    stats["battle_timeouts"] += int(timeout)
                    stats["decision_caps"] += int(capped)
            cursor += len(slots)
    # Gamma=1 with no bootstrap. At a decision cap this is the observed,
    # truncated return, with no fictitious victory or defeat reward.
    for trace in traces:
        returns = 0.0
        for i, reward in reversed(trace):
            returns += reward
            rollout.returns[i] = returns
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


def update(model, optimizer, rollout, args, rng):
    # eval() disables stochastic layers while autograd remains enabled.
    model.eval()
    totals = Counter(rev_kl=0.0, anchor_kl=0.0, value_mse=0.0, policy_kl=0.0, camp_ppo=0.0)
    counts = Counter()
    stopped = False
    steps = 0
    max_kl = 0.0
    count = len(rollout.obs)
    camp_train = ~rollout.battle if args.camp_rollout_temp > 0 and args.camp_ppo_weight else np.zeros(count, bool)

    def transfer(array):
        return torch.as_tensor(array, device=args.device)

    for _ in range(args.epochs):
        order = rng.permutation(count)
        for start in range(0, count, args.minibatch):
            minibatch = order[start:start + args.minibatch]
            denominators = {
                "rev_kl": max(1, int(rollout.searched[minibatch].sum())),
                "anchor_kl": max(1, int((~rollout.searched[minibatch]).sum())),
                "camp_ppo": max(1, int(camp_train[minibatch].sum())),
                "value_mse": len(minibatch), "policy_kl": len(minibatch),
            }
            optimizer.zero_grad(set_to_none=True)
            summed = Counter()
            for offset in range(0, len(minibatch), args.microbatch):
                idx = minibatch[offset:offset + args.microbatch]
                obs, legal = transfer(rollout.obs[idx]), transfer(rollout.legal[idx])
                preview = rollout.dense_previews(idx)
                logits, value = model(obs, legal, None if preview is None else transfer(preview))
                reference = transfer(rollout.behavior_logp[idx])
                log_p = masked_log_policy(logits, legal)
                anchor = reverse_kl(log_p, reference, legal)
                searched = transfer(rollout.searched[idx])
                adjustments = np.zeros(rollout.legal[idx].shape, dtype=np.float32)
                root_rows, root_cols = np.nonzero(rollout.root_actions[idx] >= 0)
                action_ids = rollout.root_actions[idx][root_rows, root_cols]
                adjustments[root_rows, action_ids] = rollout.root_adjustments[idx][root_rows, root_cols]
                teacher_reference = reference
                if rollout.teacher_reference is not None:
                    teacher_reference = transfer(rollout.teacher_reference[idx])
                teacher = teacher_log_policy(teacher_reference, legal, transfer(adjustments))
                rev = reverse_kl(log_p, teacher, legal)
                weights = torch.where(transfer(rollout.override[idx]), args.override_weight, 1.0)
                terms = {
                    "rev_kl": (rev * weights).masked_fill(~searched, 0).sum(),
                    "anchor_kl": anchor.masked_fill(searched, 0).sum(),
                    "value_mse": F.mse_loss(value.float() if args.value_weight else value.detach().float(),
                                            transfer(rollout.returns[idx]), reduction="sum"),
                    "policy_kl": anchor.detach().sum(),
                }
                # Battle PPO (plan 1): drive battle decisions by the realised outcome,
                # not only by imitating the search. Restricted to rows whose executed
                # action the student really sampled; teacher-executed rows have no valid
                # importance ratio. The advantage subtracts the critic's own prediction,
                # so it is a baseline rather than the raw return.
                if args.battle_ppo_weight:
                    onp = transfer(rollout.on_policy[idx] & rollout.battle[idx])
                    denominators["battle_ppo"] = max(1, int(onp.sum()))
                    if onp.any():
                        adv_b = (transfer(rollout.returns[idx])
                                 - transfer(rollout.advantages[idx])).detach()
                        adv_b = torch.where(onp, adv_b, torch.zeros_like(adv_b))
                        chosen_b = transfer(rollout.actions[idx].astype(np.int64))
                        log_b = log_p.gather(1, chosen_b[:, None]).squeeze(1)
                        ratio_b = (log_b - transfer(rollout.sampled_logp[idx])).exp()
                        terms["battle_ppo"] = -torch.minimum(
                            ratio_b * adv_b,
                            ratio_b.clamp(1 - CLIP, 1 + CLIP) * adv_b).sum()

                camp = camp_train[idx]
                if camp.any():
                    camp_mask = transfer(camp)
                    log_camp = masked_log_policy(logits[camp_mask].float() / args.camp_rollout_temp, legal[camp_mask])
                    chosen = transfer(rollout.actions[idx[camp]].astype(np.int64))
                    log_camp = log_camp.gather(1, chosen[:, None]).squeeze(1)
                    ratio = (log_camp - transfer(rollout.sampled_logp[idx[camp]])).exp()
                    adv = transfer(rollout.advantages[idx[camp]])
                    terms["camp_ppo"] = -torch.minimum(ratio * adv, ratio.clamp(1 - CLIP, 1 + CLIP) * adv).sum()
                loss = (terms["rev_kl"] / denominators["rev_kl"]
                        + args.anchor_weight * terms["anchor_kl"] / denominators["anchor_kl"])
                if args.value_weight:
                    loss = loss + args.value_weight * terms["value_mse"] / denominators["value_mse"]
                if "camp_ppo" in terms:
                    loss = loss + args.camp_ppo_weight * terms["camp_ppo"] / denominators["camp_ppo"]
                if "battle_ppo" in terms:
                    loss = loss + args.battle_ppo_weight * terms["battle_ppo"] / denominators["battle_ppo"]
                values = torch.stack([term.detach() for term in terms.values()]).cpu().tolist()
                if not np.isfinite(values).all():
                    raise RuntimeError("nonfinite OPD loss or KL")
                summed.update(dict(zip(terms, values)))
                loss.backward()
            max_kl = max(max_kl, summed["policy_kl"] / len(minibatch))
            if summed["policy_kl"] / len(minibatch) > args.kl_limit:
                optimizer.zero_grad(set_to_none=True)
                stopped = True
                break
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            optimizer.step()
            steps += 1
            totals.update(summed)
            counts.update(dict(rev_kl=int(rollout.searched[minibatch].sum()),
                               anchor_kl=int((~rollout.searched[minibatch]).sum()),
                               camp_ppo=int(camp_train[minibatch].sum()),
                               value_mse=len(minibatch), policy_kl=len(minibatch)))
        if stopped:
            break
    return dict({name: total / max(1, counts[name]) for name, total in totals.items()},
                optimizer_steps=steps, kl_stopped=stopped, max_policy_kl=max_kl)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--init", type=Path, required=True, help="initialize from a Legend checkpoint")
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
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--workers", type=int, default=4, help="total workers across native rollouts and search")
    parser.add_argument("--torch-threads", "--threads", type=int, default=1)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--fast-inference", action="store_true", help="use packed CUDA inference for search and rollout")
    parser.add_argument("--eval-baseline", action="store_true", help="measure initial checkpoint on dev2")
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
    parser.add_argument("--early-stop-dev2-drop", type=int,
                        help="stop if the second dev2 evaluation is down by more than this many wins from baseline")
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
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--minibatch", type=int, default=512)
    parser.add_argument("--microbatch", type=int, default=64, help="gradient accumulation to bound CUDA memory")
    parser.add_argument("--kl-limit", type=float, default=0.05)
    parser.add_argument("--eval-every", type=int, default=5)
    parser.add_argument("--eval-episodes", type=int, default=256)
    parser.add_argument("--eval-batch-size", type=int, default=256)
    args = parser.parse_args(argv)
    args.leaf_critic = "battle"
    if min(args.iterations, args.batch_size, args.workers, args.torch_threads, args.sims, args.k,
           args.min_visits, args.max_decisions, args.max_battle_actions, args.epochs, args.minibatch,
           args.microbatch, args.eval_every, args.eval_episodes, args.eval_batch_size) < 1:
        parser.error("counts, action limits and intervals must be positive")
    positive = (args.strength, args.lr, args.kl_limit, args.cuda_memory_gib, args.teacher_delta_clamp)
    nonnegative = (args.rollout_temp, args.camp_rollout_temp, args.override_weight, args.anchor_weight,
                   args.camp_ppo_weight, args.value_weight, args.dagger_beta)
    if not 0 <= args.dagger_beta <= 1:
        parser.error("--dagger-beta must be in [0, 1]")
    if (not all(np.isfinite(x) and x > 0 for x in positive)
            or not all(np.isfinite(x) and x >= 0 for x in nonnegative) or not 0 <= args.tau <= 1):
        parser.error("invalid temperature, weight, search, optimizer or memory setting")
    if any(not 0 <= seed < 2**64 for seed in (args.seed_base, args.seed, args.search_seed)):
        parser.error("seeds must be uint64")
    if args.early_stop_dev2_drop is not None and (not args.eval_baseline or args.early_stop_dev2_drop < 0):
        parser.error("--early-stop-dev2-drop requires --eval-baseline and a nonnegative threshold")
    if args.init.resolve() in {args.out.resolve(), last_checkpoint_path(args.out).resolve()}:
        parser.error("output checkpoints must differ from --init")
    return args


def build_model_and_teacher(args, device):
    """Load the starting checkpoint, and the frozen teacher copy when requested."""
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


def collect_to_shards(args) -> int:
    """Collect rollouts into shard files and exit.

    This is the half of the loop that needs a GPU and the simulator; training only needs
    the shards. Splitting them lets several collectors run in parallel, which measured
    1.70x aggregate on one card against a single process.
    """
    if args.shard_dir is None:
        raise SystemExit("--collect-only requires --shard-dir")
    torch.set_num_threads(args.torch_threads)
    device = torch.device(args.device)
    if device.type == "cuda":
        total = torch.cuda.get_device_properties(device).total_memory
        torch.cuda.set_per_process_memory_fraction(
            min(1.0, args.cuda_memory_gib * 2**30 / total), device)
    torch.manual_seed(args.seed)
    _, held_out = seed_splits(args.preregistration, args.eval_episodes)
    seed_base, rng = collector_rng(args)
    seed_generator = DynamicSeedGenerator(seed_base, excluded=held_out)
    _, model, teacher = build_model_and_teacher(args, device)
    infer = Inference(model, device, args.batch_size, use_fast=args.fast_inference)
    teacher_infer = (Inference(teacher, device, args.batch_size, use_fast=args.fast_inference)
                     if teacher is not None else None)

    args.shard_dir.mkdir(parents=True, exist_ok=True)
    settings = dict(
        method="on_policy_reverse_kl", kind="rollout_shards", commit=git_commit(),
        seed_base=seed_base, seed=args.seed, batch_size=args.batch_size, sims=args.sims,
        k=args.k, tau=args.tau, dagger_beta=args.dagger_beta,
        battle_ppo_weight=args.battle_ppo_weight, rollout_temp=args.rollout_temp,
        camp_rollout_temp=args.camp_rollout_temp, max_decisions=args.max_decisions,
        max_battle_actions=args.max_battle_actions, init=str(args.init))
    manifest_path = args.shard_dir / "manifest.json"
    collector = dict(shard_tag=args.shard_tag, seed_base=seed_base, seed=args.seed,
                     iterations=args.iterations)

    def merge_manifest(extra_shards: list[str] | None = None, complete: bool = False) -> dict:
        """Merge this collector into the shared manifest under an exclusive lock.

        Only the manifest write is locked, not the collection: holding the lock for the
        whole run serialises collectors, and a measured run showed per-round time going
        from 60 s to 124 s because of exactly that. Each merge re-reads the file so a
        concurrent writer's entries are preserved instead of overwritten.
        """
        import fcntl
        with (args.shard_dir / ".manifest.lock").open("w") as handle:
            fcntl.flock(handle, fcntl.LOCK_EX)
            if manifest_path.is_file():
                current = json.loads(manifest_path.read_text())
                for key in ("batch_size", "sims", "k", "tau", "dagger_beta",
                            "battle_ppo_weight", "max_decisions", "max_battle_actions", "init"):
                    if key in current and current[key] != settings[key]:
                        raise SystemExit(
                            f"{manifest_path}: {key} differs from the existing manifest "
                            f"({current[key]!r} vs {settings[key]!r})")
                tags = {c["shard_tag"] for c in current.get("collectors", [])}
                if args.shard_tag not in tags:
                    current.setdefault("collectors", []).append(collector)
                merged = current
            else:
                settings["collectors"] = [collector]
                settings.setdefault("shards", [])
                merged = settings
            if extra_shards:
                merged["shards"] = sorted(set(merged.get("shards", [])) | set(extra_shards))
            if complete:
                merged["complete"] = True
            manifest_path.write_text(json.dumps(merged, indent=2) + "\n")
            return merged

    # Register this collector before collecting, so a crash still leaves a record.
    merge_manifest()

    written = []
    for iteration in range(1, args.iterations + 1):
        started = time.monotonic()
        seeds = seed_generator.next_batch(args.batch_size)
        rollout, metrics = collect(model, seeds, args, rng, infer=infer, teacher_infer=teacher_infer)
        path = args.shard_dir / f"{args.shard_tag}-{iteration:05d}.npz"
        rollout.save(path)
        record = dict(shard=str(path.name), iteration=iteration, seed_first=seeds[0],
                      seed_last=seeds[-1], seconds=time.monotonic() - started, **metrics)
        written.append(record)
        del rollout
        print(json.dumps(record, allow_nan=False), flush=True)
    merge_manifest([r["shard"] for r in written], complete=True)
    print(json.dumps({"event": "collect_done", "shards": len(written),
                      "dir": str(args.shard_dir)}), flush=True)
    return 0


def train_from_shards(args) -> int:
    """Train from shard directories written by --collect-only.

    No simulator and no search here: this half needs only the shards, a GPU for the
    forwards, and the dev2 evaluator.
    """
    torch.set_num_threads(args.torch_threads)
    device = torch.device(args.device)
    if device.type == "cuda":
        total = torch.cuda.get_device_properties(device).total_memory
        torch.cuda.set_per_process_memory_fraction(
            min(1.0, args.cuda_memory_gib * 2**30 / total), device)
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)

    shards: list[Path] = []
    for directory in args.train_from:
        manifest_path = Path(directory) / "manifest.json"
        if not manifest_path.is_file():
            raise SystemExit(f"{manifest_path} missing; was this collected with --collect-only?")
        manifest = json.loads(manifest_path.read_text())
        if manifest.get("kind") != "rollout_shards":
            raise SystemExit(f"{manifest_path}: not a rollout shard manifest")
        shards.extend(sorted(Path(directory).glob("*.npz")))
    if not shards:
        raise SystemExit("no shards found; nothing to train on")

    dev_seeds, _ = seed_splits(args.preregistration, args.eval_episodes)
    payload, model, _ = build_model_and_teacher(args, device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, foreach=False)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    best = (-1, -1)
    history: list[dict] = []

    def greedy_dev2():
        summary, _ = evaluate_campaigns(
            model.policy, dev_seeds, mode="model", workers=args.workers, device=args.device,
            batch_size=args.eval_batch_size, max_decisions=args.max_decisions,
            max_battle_actions=args.max_battle_actions)
        return dict(dev2_wins=summary["wins"],
                    dev2_mean_clears=summary["total_cleared"] / len(dev_seeds))

    with metrics_path(args.out).open("w") as metrics_file:
        def emit(record):
            line = json.dumps(record, allow_nan=False)
            print(line, flush=True)
            metrics_file.write(line + "\n")
            metrics_file.flush()

        if args.eval_baseline:
            emit(dict(iteration=0, **greedy_dev2()))
        for iteration, shard in enumerate(shards, start=1):
            started = time.monotonic()
            rollout = Rollout.load(shard)
            record = dict(iteration=iteration, shard=shard.name,
                          rows=int(len(rollout.actions)),
                          **update(model, optimizer, rollout, args, rng))
            del rollout
            if iteration % args.eval_every == 0 or iteration == len(shards):
                record.update(greedy_dev2())
            record["seconds_per_iter"] = time.monotonic() - started
            history.append(record)
            if record.get("dev2_wins") is not None:
                snapshot = _snapshot_ppo_payload(payload, model, optimizer, {}, iteration,
                                                 record, history)
                save_checkpoint(last_checkpoint_path(args.out), snapshot)
                score = (record["dev2_wins"], record["dev2_mean_clears"])
                if score > best:
                    save_checkpoint(args.out, snapshot)
                    best = score
                del snapshot
            emit(record)
    print(json.dumps({"event": "train_done", "shards": len(shards),
                      "best_dev2": best[0]}), flush=True)
    return 0


def main(argv=None):
    args = parse_args(argv)
    if args.collect_only:
        return collect_to_shards(args)
    if args.train_from:
        return train_from_shards(args)
    torch.set_num_threads(args.torch_threads)
    device = torch.device(args.device)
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
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, foreach=False)
    settings = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
    settings["clear_reward"] = REWARD.clear
    training = dict(method="on_policy_reverse_kl", settings=settings, gamma=1.0, single_battle=False,
                    dual_critic=True, dynamic_seeds=True, xp_reward_scale=REWARD.xp_scale,
                    xp_reward_cap=REWARD.xp_cap, battle_timeout_as_defeat=True,
                    battle_timeout_penalty=REWARD.timeout_penalty, dev_seeds=dev_seeds,
                    max_battle_actions=args.max_battle_actions, eval_max_battle_actions=args.max_battle_actions,
                    epochs=args.epochs, kl_limit=args.kl_limit, clip=CLIP, grad_clip=1.0,
                    value_loss_weight=args.value_weight, adam_eps=optimizer.defaults["eps"])
    def greedy_dev2():
        summary, _ = evaluate_campaigns(
            model.policy, dev_seeds, mode="model", workers=args.workers, device=args.device,
            batch_size=args.eval_batch_size, max_decisions=args.max_decisions,
            max_battle_actions=args.max_battle_actions,
        )
        return dict(dev2_wins=summary["wins"], dev2_mean_clears=summary["total_cleared"] / len(dev_seeds))

    def emit(metrics_file, record):
        line = json.dumps(record, allow_nan=False)
        print(line, flush=True)
        metrics_file.write(line + "\n")
        metrics_file.flush()

    best = (-1, -1)
    history = []
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with metrics_path(args.out).open("w") as metrics_file:
        baseline = greedy_dev2() if args.eval_baseline else None
        if baseline is not None:
            emit(metrics_file, dict(iteration=0, **baseline))
        infer = Inference(model, device, args.batch_size, use_fast=args.fast_inference)
        teacher_infer = (Inference(teacher, device, args.batch_size, use_fast=args.fast_inference)
                         if teacher is not None else None)
        for iteration in range(1, args.iterations + 1):
            started = time.monotonic()
            seeds = seed_generator.next_batch(args.batch_size)
            rollout, rollout_metrics = collect(model, seeds, args, rng, infer=infer, teacher_infer=teacher_infer)
            record = dict(iteration=iteration, **rollout_metrics, **update(model, optimizer, rollout, args, rng),
                          seed_first=seeds[0], seed_last=seeds[-1], dev2_wins=None, dev2_mean_clears=None)
            del rollout
            # Evaluate the final iteration too so short runs produce both checkpoints.
            if iteration % args.eval_every == 0 or iteration == args.iterations:
                record.update(greedy_dev2())
            early_stop = (args.early_stop_dev2_drop is not None and iteration == 2 * args.eval_every
                          and baseline["dev2_wins"] - record["dev2_wins"] > args.early_stop_dev2_drop)
            if early_stop:
                record["early_stop_reason"] = "second_dev2_eval_below_baseline"
            if device.type == "cuda":
                record["cuda_peak_reserved_mib"] = torch.cuda.max_memory_reserved(device) / 2**20
            record["seconds_per_iter"] = time.monotonic() - started
            history.append(record)
            if record["dev2_wins"] is not None:
                snapshot = _snapshot_ppo_payload(payload, model, optimizer, training, iteration, record, history)
                save_checkpoint(last_checkpoint_path(args.out), snapshot)
                score = (record["dev2_wins"], record["dev2_mean_clears"])
                if score > best:
                    save_checkpoint(args.out, snapshot)
                    best = score
                del snapshot
            emit(metrics_file, record)
            if early_stop:
                break


if __name__ == "__main__":
    main()
