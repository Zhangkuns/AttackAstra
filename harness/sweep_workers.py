#!/usr/bin/env python3
"""Measure whether extra CPU workers raise search throughput.

The trainer runs with `workers=16` on a 128-core host, so 87% of the CPU is idle.
Two separate worker pools matter:

  * the live batch's workers, which step the campaigns being collected
  * the scratch batch's workers, which step the forked search lanes

This sweep raises each in turn, keeping the other fixed, and reports sims/second.
If neither helps, the bottleneck is not core count and adding cores cannot fix it.
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))

from astrals import Batch  # noqa: E402
from legend_tree_search import BATTLE, Advisor, Inference, Reward, Root  # noqa: E402
from train_legend_ppo import PPOPolicy  # noqa: E402
from train_offline import checkpoint_model, load_checkpoint  # noqa: E402


ROOT = Path(__file__).resolve().parents[1]
MODEL = ROOT / ".local/offline-training/p7-p2-ablation/p2-struct-anneal-100m"


def config(device, sims, k, tau, seed, min_visits):
    class C:
        pass
    c = C()
    c.device = device
    c.batch_size = 512
    c.sims = sims
    c.k = k
    c.tau = tau
    c.search_seed = seed
    c.min_visits = min_visits
    c.max_battle_actions = 128
    c.max_decisions = 512
    c.leaf_critic = "battle"
    c.strength = 0.06
    c.teacher_delta_clamp = 3.0
    c.override_weight = 2.0
    return c


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--roots", type=int, default=256)
    ap.add_argument("--sims", type=int, default=16)
    ap.add_argument("--k", type=int, default=4)
    ap.add_argument("--tau", type=float, default=0.9)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--slots", type=int, default=8, help="live campaign slots to fork from")
    ap.add_argument("--search-workers", default="8,16,32,64,96")
    ap.add_argument("--live-workers", default="4,16,32")
    args = ap.parse_args()

    total_cores = os.cpu_count() or 1
    payload = load_checkpoint(MODEL / "best.pt")
    model = PPOPolicy(checkpoint_model(payload), dual_critic=True,
                      battle_critic_state=payload["ppo_battle_critic"],
                      outside_critic_state=payload["ppo_outside_critic"]).to(args.device).eval()
    reward = Reward.from_checkpoint(payload)
    cfg = config(args.device, args.sims, args.k, args.tau, 217, 4)
    infer = Inference(model, args.device, args.batch_size if hasattr(args, "batch_size") else 512)

    print(f"host cores {total_cores}, capacity 512, roots {args.roots}, sims {args.sims}")
    print()

    # Phase 1: vary the scratch pool, hold the live pool at its trainer value.
    print("scratch workers (live fixed at 4)")
    print(f"{'workers':>8} {'sims':>6} {'wall_ms':>9} {'sims/s':>10} {'cpu%':>6}")
    print("-" * 48)
    best = None
    for workers in (int(x) for x in args.search_workers.split(",")):
        seeds = np.array([6000000000000 + i for i in range(args.slots)], dtype=np.uint64)
        live = Batch(seeds, workers=4, scenario="legend-full-random")
        scratch = Batch(np.zeros(512, dtype=np.uint64), workers=workers,
                        scenario="legend-full-random")
        try:
            obs, legal = live.observe()
            acts = np.full(len(obs), -1, dtype=np.int32)
            for _ in range(40):
                if (obs[:, 0] == BATTLE).any() and legal[obs[:, 0] == BATTLE].any():
                    break
                for row in range(len(obs)):
                    options = np.flatnonzero(legal[row])
                    acts[row] = int(options[0]) if len(options) else -1
                obs, legal, _ = live.step(acts)
            slot = int(np.flatnonzero((obs[:, 0] == BATTLE) & legal.any())[0])
            logits, _ = infer(live, obs, legal, [slot])
            base = logits[0][legal[slot]]
            advisor = Advisor(scratch, 512, infer, reward, cfg)
            roots = [Root(slot, obs[slot], legal[slot], base, cfg, 0, 0) for _ in range(args.roots)]
            started = time.perf_counter()
            advisor.search_roots(live, roots)
            elapsed = time.perf_counter() - started
            sims = advisor.stats["simulations"]
            rate = sims / elapsed if elapsed else 0.0
            cpu = min(100.0, workers / total_cores * 100.0)
            flag = ""
            if best is None or rate > best[1]:
                best = (workers, rate)
                flag = " <-"
            print(f"{workers:>8} {sims:>6} {elapsed*1000:>9.1f} {rate:>10.0f} {cpu:>6.1f}{flag}")
        finally:
            scratch.close()
            live.close()

    if best:
        print(f"\nbest scratch workers {best[0]} at {best[1]:.0f} sims/s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
