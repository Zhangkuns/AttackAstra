#!/usr/bin/env python3
"""Synchronous, on-policy AlphaDefect-style PPO for random-roster Legend 12."""

from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import dataclass, field
import json
from pathlib import Path
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from astrals import Batch, Status
from eval_legend_model import (BATTLE, CAMP, DRAFT, cleared, evaluate_campaigns,
                               MAX_BATTLE_ACTIONS, MAX_DECISIONS)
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
    def __init__(self, policy, critic_state=None):
        super().__init__()
        self.policy = policy
        backbone = policy.backbone
        width = backbone.value_trunk[0].out_features if policy.module_name == "entity_v2" else backbone.width
        # Return regression shares the value trunk and preserves the BC auxiliary heads.
        self.critic = nn.Linear(width, 1)
        nn.init.zeros_(self.critic.weight)
        nn.init.zeros_(self.critic.bias)
        if critic_state is not None:
            self.critic.load_state_dict(critic_state)

    def forward(self, obs, legal):
        output = self.policy(obs, legal)
        return output.logits.masked_fill(~legal, -torch.inf), self.critic(output.hidden).squeeze(-1)


@dataclass(frozen=True)
class BattleStart:
    seed: int
    prefix: tuple
    first: object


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
def collect(model, seeds, args, *, starts=None):
    """Finish the selected live slots under one frozen behavior policy."""
    model.eval()
    count = len(seeds)
    active = np.ones(count, dtype=bool)
    steps = np.zeros(count, dtype=int)
    battle_steps = np.zeros(count, dtype=int)
    live = [Segment() for _ in seeds]
    segments = []
    stats = Counter()
    with Batch(np.asarray(seeds, dtype=np.uint64), workers=args.workers, scenario="legend-full-random") as env:
        obs, legal = env.observe()
        if starts is not None:
            obs, legal = replay_starts(env, starts, obs, legal)
        while active.any():
            slots = np.flatnonzero(active)
            phase = obs[:, 0].copy()
            battle = phase == BATTLE
            old_clear = [cleared(obs[slot]) for slot in slots]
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
            boot_slots = []
            for slot, before in zip(slots, old_clear):
                segment = live[slot]
                after = cleared(obs[slot])
                next_phase = obs[slot, 0]
                native_terminal = bool(result[slot, 1])
                battle_end = battle[slot] and (native_terminal or next_phase == CAMP)
                terminal = native_terminal or (starts is not None and battle_end)
                truncated = not terminal and (bool(result[slot, 2]) or steps[slot] >= args.max_decisions
                            or (next_phase == BATTLE and battle_steps[slot] >= args.max_battle_actions))
                cut = (starts is None and args.segment_steps > 0 and next_phase == CAMP
                       and battle[slot] and len(segment.actions) >= args.segment_steps)
                if starts is not None:
                    reward = (1.0 if after > before else -1.0) if battle_end else 0.0
                else:
                    reward = args.clear_reward * (after - before) + float(result[slot, 0])
                segment.rewards.append(reward)
                if terminal or truncated or cut:
                    segment.boundary = "terminal" if terminal else "truncated" if truncated else "segment"
                    if terminal:
                        segment.bootstrap = 0.0
                        stats["wins"] += int((after > before) if starts is not None else result[slot, 0] > 0)
                    if next_phase in LIVE_PHASES and legal[slot].any():
                        segment.successor_obs = obs[slot].copy()
                        segment.successor_mask = legal[slot].copy()
                        if not terminal:
                            boot_slots.append((slot, segment))
                    segments.append(segment)
                    if terminal or truncated:
                        active[slot] = False
                        stats["truncated"] += int(truncated)
                        stats["clears"] += after - (cleared(starts[slot].first.obs) if starts is not None else 0)
                    else:
                        live[slot] = Segment()
            if boot_slots:
                indices = [slot for slot, _ in boot_slots]
                _, bootstrap = model(*inputs(obs[indices], legal[indices], args.device))
                for (_, segment), value in zip(boot_slots, bootstrap.cpu().numpy()):
                    segment.bootstrap = float(value)
    stats.update(steps=int(steps.sum()), segments=len(segments), episodes=count,
                 intermediate_segments=sum(s.boundary == "segment" for s in segments))
    return segments, dict(stats)


def normalize(advantages, outside):
    normalized = advantages.copy()
    for group in (outside, ~outside):
        if group.any():
            values = advantages[group]
            normalized[group] = (values - values.mean()) / (values.std() + 1e-8)
    return normalized


def update(model, optimizer, segments, args, rng):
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
            optimizer.step()
            with torch.no_grad():
                kl = (torch.expm1(log_ratio) - log_ratio).mean()
                total += torch.stack((policy_loss, value_loss, entropy.mean(), kl)).cpu().numpy()
            updates += 1
            minibatches += 1
        averages = total / minibatches
        if averages[-1] > KL_LIMIT:
            break
    return dict(zip(("policy_loss", "value_mse", "entropy", "approx_kl"), map(float, averages)),
                epochs=epoch + 1, optimizer_steps=updates, outside_rows=int(outside.sum()),
                battle_rows=int((~outside).sum()), excluded_rows=int((~valid).sum()))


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
    parser.add_argument("--clear-reward", type=float, default=0.1)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--eval-every", type=int, default=5)
    parser.add_argument("--dev-split", default="dev2")
    parser.add_argument("--eval-episodes", type=int, default=64)
    args = parser.parse_args()
    if (min(args.iterations, args.batch_size, args.minibatch, args.threads, args.workers,
            args.max_decisions, args.max_battle_actions, args.eval_every, args.eval_episodes) < 1
            or args.segment_steps < 0 or not np.isfinite([args.clear_reward, args.lr]).all()
            or args.clear_reward < 0 or args.lr <= 0
            or (args.max_sampled_steps is not None and args.max_sampled_steps < 1)):
        parser.error("invalid rollout, optimizer or evaluation settings")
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
    pool = starts if starts is not None else train_seeds
    if args.batch_size > len(pool):
        parser.error("--batch-size exceeds the training pool")
    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    payload = load_checkpoint(args.init)
    if payload.get("objective") not in ("bc", "ppo"):
        parser.error("--init requires a BC or PPO checkpoint")
    critic_state = payload.get("ppo_critic")
    if critic_state is not None and bool(args.battle_data) != payload["training"]["single_battle"]:
        critic_state = None  # Changed reward horizon; start the scalar critic fresh.
    model = PPOPolicy(checkpoint_model(payload), critic_state).to(args.device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, eps=1e-5)
    training = dict(single_battle=starts is not None, init_checkpoint=str(args.init),
                    reference="AlphaDefect-Public@51b6ccba61d181740a040be0d76874a8f72ad544", gamma=1.0, micro_lambda=MICRO_LAMBDA,
                    macro_lambda=MACRO_LAMBDA, clip=CLIP, epochs=EPOCHS, kl_limit=KL_LIMIT,
                    entropy_battle=BATTLE_ENTROPY, entropy_outside=OUTSIDE_ENTROPY,
                    value_loss_weight=0.5, adam_eps=1e-5, grad_clip=1.0,
                    reward="battle win +1, loss -1" if starts is not None else "clear_reward per clear; victory +1, defeat -1",
                    dev_seeds=dev_seeds, settings={k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()})
    if starts is not None:
        training["battle_data_manifest"] = battle_manifest
    history = []
    best = None
    total_steps = 0
    metrics = metrics_path(args.out)
    metrics.parent.mkdir(parents=True, exist_ok=True)
    payload.pop("critic", None)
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
                    selected = [pool[i] for i in rng.choice(len(pool), size=args.batch_size, replace=False)]
                    seeds = selected if starts is None else [start.seed for start in selected]
                    segments, rollout = collect(model, seeds, args, starts=None if starts is None else selected)
                    total_steps += rollout["steps"]
                    record.update(rollout=rollout, update=update(model, optimizer, segments, args, rng))
            record["total_sampled_steps"] = total_steps
            if exhausted or iteration % args.eval_every == 0 or iteration == args.iterations:
                record["dev"], _ = evaluate_campaigns(model.policy, dev_seeds, device=args.device,
                    batch_size=args.batch_size, workers=args.workers, max_decisions=args.max_decisions,
                    max_battle_actions=args.max_battle_actions)
            record["seconds"] = time.monotonic() - started
            history.append(record)
            if "dev" in record:
                key = selection_key(record["dev"], 0.0)
                if best is None or key > best:
                    best = key
                    payload["model"]["state_dict"] = model.policy.state_dict()
                    payload.update(training=training, objective="ppo", best_epoch=iteration, metrics=record,
                                   history=history, ppo_critic=model.critic.state_dict(), created_unix=int(time.time()))
                    save_checkpoint(args.out, payload)
            line = json.dumps(record)
            sink.write(line + "\n")
            sink.flush()
            print(line, flush=True)
            if exhausted:
                break


if __name__ == "__main__":
    main()
