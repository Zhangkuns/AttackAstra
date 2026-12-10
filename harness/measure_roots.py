#!/usr/bin/env python3
"""Measure how many roots reach one search call in the real training loop.

Scoping reported roots/call ~5 (p50), which would mean ~4% graph occupancy. A
different derivation from the same run's totals gives ~194: 40,330 searched rows per
round over ~208 decision steps at batch 512. Those cannot both be right, and the
answer decides whether raising roots per call is a 5x lever or already mostly done.

Instrument the trainer's own collect path, print the distribution, then stop.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))

import legend_tree_search as lts  # noqa: E402
import train_legend_opd as opd  # noqa: E402
from train_legend_ppo import PPOPolicy  # noqa: E402
from train_offline import checkpoint_model, load_checkpoint  # noqa: E402


ROOT = Path(__file__).resolve().parents[1]
MODEL = ROOT / ".local/offline-training/p7-p2-ablation/p2-struct-anneal-100m"

CALLS: list[int] = []
LANES: list[int] = []
_original_search = lts.Advisor.search_roots
_original_simulate = lts.Advisor.simulate


def patched_search(self, env, roots):
    CALLS.append(len(roots))
    return _original_search(self, env, roots)


def patched_simulate(self, source, lanes):
    LANES.append(len(lanes))
    return _original_simulate(self, source, lanes)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--batch-size", type=int, default=512)
    ap.add_argument("--iterations", type=int, default=1)
    ap.add_argument("--sims", type=int, default=16)
    ap.add_argument("--tau", type=float, default=0.9)
    ap.add_argument("--device", default="cuda:0")
    args = ap.parse_args()

    lts.Advisor.search_roots = patched_search
    lts.Advisor.simulate = patched_simulate

    payload = load_checkpoint(MODEL / "best.pt")
    model = PPOPolicy(checkpoint_model(payload), dual_critic=True,
                      battle_critic_state=payload["ppo_battle_critic"],
                      outside_critic_state=payload["ppo_outside_critic"]).to(args.device).eval()
    teacher = PPOPolicy(checkpoint_model(payload), dual_critic=True,
                        battle_critic_state=payload["ppo_battle_critic"],
                        outside_critic_state=payload["ppo_outside_critic"]).to(args.device).eval()

    # Mirror the trainer's own argument namespace.
    namespace = SimpleNamespace(
        batch_size=args.batch_size, workers=8, device=args.device, torch_threads=4,
        sims=args.sims, k=4, tau=args.tau, min_visits=4, strength=0.06,
        leaf_critic="battle", search_seed=217, max_decisions=512,
        max_battle_actions=128, frozen_teacher=True, fast_inference=True,
        rollout_temp=0.7, camp_rollout_temp=0.5, dagger_beta=0.0,
        teacher_delta_clamp=3.0, override_weight=2.0)

    seeds = [20000001000000 + i for i in range(args.batch_size)]
    rollout, stats = opd.collect(model, seeds, namespace, np.random.default_rng(217),
                                 teacher_infer=lts.Inference(teacher, args.device, args.batch_size,
                                                             use_fast=True))

    calls = np.array(CALLS)
    lanes = np.array(LANES)
    print(f"batch_size {args.batch_size}, sims {args.sims}, tau {args.tau}")
    print(f"rollout rows {stats['rollout_rows']:,}, searched rows {stats['searched_rows']:,}")
    print()
    print(f"search_roots calls   {len(calls)}")
    print(f"roots per call       mean {calls.mean():.1f}  p50 {np.median(calls):.0f}  "
          f"p90 {np.percentile(calls, 90):.0f}  max {calls.max()}")
    print(f"simulate calls       {len(lanes)}")
    print(f"lanes per simulate   mean {lanes.mean():.1f}  p50 {np.median(lanes):.0f}  "
          f"max {lanes.max()}")
    print(f"total simulations    {stats['search_simulations']:,}")
    print(f"search seconds       {stats['search_seconds']:.1f}")
    if stats["search_seconds"]:
        print(f"sims/second          {stats['search_simulations']/stats['search_seconds']:,.0f}")
    print()
    print("Graph occupancy implied by lanes/simulate (graph captured at max_batch = batch_size):")
    print(f"  mean {lanes.mean()/args.batch_size*100:.1f}%   p50 {np.median(lanes)/args.batch_size*100:.1f}%")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
