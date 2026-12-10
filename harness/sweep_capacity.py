#!/usr/bin/env python3
"""Measure how search throughput scales with the fork batch size.

`Advisor.simulate` forks a batch of lanes into the scratch batch, then steps all of
them together. The number of lanes per fork is `capacity`, which in the trainer is
capped by the live rollout's `batch_size`. If that cap is what limits throughput,
raising only the scratch capacity should raise sims/second without changing the
algorithm, and the measurement below says by how much.

Sweeping capacity keeps everything else fixed: same roots, same seeds, same sims.
"""

from __future__ import annotations

import argparse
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


def config(device: str, sims: int, k: int, tau: float, seed: int, min_visits: int):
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
    ap.add_argument("--capacities", default="64,128,256,512,1024,2048,4096")
    args = ap.parse_args()

    payload = load_checkpoint(MODEL / "best.pt")
    model = PPOPolicy(checkpoint_model(payload), dual_critic=True,
                      battle_critic_state=payload["ppo_battle_critic"],
                      outside_critic_state=payload["ppo_outside_critic"]).to(args.device).eval()
    reward = Reward.from_checkpoint(payload)
    cfg = config(args.device, args.sims, args.k, args.tau, 217, 4)

    seeds = np.array([6000000000000 + i for i in range(8)], dtype=np.uint64)
    live = Batch(seeds, workers=4, scenario="legend-full-random")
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

    infer = Inference(model, args.device, 512)
    logits, _ = infer(live, obs, legal, [slot])
    base_logits = logits[0][legal[slot]]

    print(f"{'capacity':>9} {'sims':>7} {'wall_ms':>9} {'sims/s':>10} {'verdict'}")
    print("-" * 52)
    best = None
    for capacity in (int(x) for x in args.capacities.split(",")):
        scratch = Batch(np.zeros(capacity, dtype=np.uint64), workers=8,
                        scenario="legend-full-random")
        advisor = Advisor(scratch, capacity, infer, reward, cfg)
        roots = [Root(slot, obs[slot], legal[slot], base_logits, cfg, 0, 0)
                 for _ in range(args.roots)]
        started = time.perf_counter()
        advisor.search_roots(live, roots)
        elapsed = time.perf_counter() - started
        sims = advisor.stats["simulations"]
        rate = sims / elapsed if elapsed else 0.0
        flag = ""
        if best is None or rate > best[1]:
            best = (capacity, rate)
            flag = "best so far"
        print(f"{capacity:>9} {sims:>7} {elapsed*1000:>9.1f} {rate:>10.0f} {flag}")
        scratch.close()
    if best:
        print(f"\nbest capacity {best[0]} at {best[1]:.0f} sims/s")
    live.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
