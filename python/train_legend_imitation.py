"""Pretrain both Legend policy heads from tactical-search demonstrations."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from astrals import ACTION_COUNTS, SCENARIOS
from train_ppo import evaluate, make_policy


def load_dataset(path, eval_seed, eval_episodes):
    obs_size, action_count = SCENARIOS["legend-full"], ACTION_COUNTS["legend-full"]
    observations, masks, actions, targets = [], [], [], []
    seeds = set()
    with path.open() as source:
        for line in source:
            episode = json.loads(line)
            seed = episode["seed"]
            if seed in seeds or eval_seed <= seed < eval_seed + eval_episodes:
                raise ValueError(f"duplicate or overlapping demonstration seed {seed}")
            seeds.add(seed)
            decisions = episode["decisions"]
            if not decisions or len(decisions) != episode["steps"]:
                raise ValueError(f"incomplete demonstration for seed {seed}")
            for decision in decisions:
                obs = decision["observation"]
                action, legal = decision["action"], decision["legal"]
                if (len(obs) != obs_size or action not in legal or
                        min(legal) < 0 or max(legal) >= action_count):
                    raise ValueError(f"invalid decision for seed {seed}")
                # Single-action rows have no policy learning signal.
                if len(legal) == 1:
                    continue
                mask = np.zeros(action_count, dtype=bool)
                mask[legal] = True
                observations.append(np.asarray(obs, dtype=np.int16))
                masks.append(mask)
                actions.append(action)
                cleared = obs[1] * 3 + obs[2] + (obs[0] == 1)
                # Auxiliary target tracks future progress under the teacher.
                targets.append((episode["cleared"] - cleared) / 12)
    if not observations:
        raise ValueError("no trainable decisions")
    tensors = tuple(torch.from_numpy(array) for array in (
        np.stack(observations), np.stack(masks), np.asarray(actions, dtype=np.int64),
        np.asarray(targets, dtype=np.float32),
    ))
    return tensors, (min(seeds), max(seeds) + 1)


def train(args):
    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    (obs, legal, actions, targets), seed_range = load_dataset(args.dataset, args.eval_seed, args.eval_episodes)
    model = make_policy("legend-full", args.architecture)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4)
    for epoch in range(1, args.epochs + 1):
        correct = 0
        for idx in torch.randperm(len(obs)).split(args.minibatch):
            logits, value = model(obs[idx], legal[idx])
            loss = F.cross_entropy(logits, actions[idx]) + 0.5 * F.mse_loss(value, targets[idx])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            opt.step()
            correct += int((logits.argmax(1) == actions[idx]).sum())
        print(json.dumps(dict(epoch=epoch, decisions=len(obs), train_accuracy=correct / len(obs))), flush=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(dict(format="astrals-ppo-v1", scenario="legend-full", model=model.state_dict(),
                    architecture=args.architecture, train_seed=args.seed, training_method="imitation",
                    observation_size=obs.shape[1], action_count=legal.shape[1],
                    train_seed_range=list(seed_range)), args.out)
    for policy in ("greedy", "sampled"):
        torch.manual_seed(420051)
        scores = evaluate(model, args.eval_episodes, args.eval_seed, policy)
        print(json.dumps(dict(scores, eval_seed=args.eval_seed)), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--minibatch", type=int, default=1024)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--eval-seed", type=int, default=1 << 42)
    parser.add_argument("--eval-episodes", type=int, default=256)
    parser.add_argument("--architecture", choices=("mlp", "attention", "entity"), default="mlp")
    args = parser.parse_args()
    if min(args.epochs, args.threads, args.minibatch, args.eval_episodes) < 1:
        parser.error("counts must be positive")
    if not 0 <= args.eval_seed <= 2**64 - args.eval_episodes:
        parser.error("evaluation seed range must fit u64")
    train(args)
