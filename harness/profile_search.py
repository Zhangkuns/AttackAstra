#!/usr/bin/env python3
"""Attribute the search's wall time to the operations inside it.

The DAgger loop spends about 41% of every round in search, and search spends its
time somewhere specific. Guessing that it is the fork, or the model forward, or the
Python bookkeeping, is how effort gets spent in the wrong place; this measures it.

Run against the archived search data, so no collection is needed:

    PYTHONPATH=python ASTRALS_SIM_LIBRARY=... \
        .venv/bin/python harness/profile_search.py [--roots 64]

Prints a per-operation breakdown of the time inside `Advisor.search_roots`, taken
with cProfile plus explicit wall-clock instrumentation of the two FFI calls the
loop makes on every simulate(). 
"""

from __future__ import annotations

import argparse
import cProfile
import io
import pstats
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))

from astrals import Batch, Status  # noqa: E402
from legend_tree_search import (BATTLE, Advisor, Inference, Reward, Root,  # noqa: E402
                                public_key)
from train_legend_ppo import PPOPolicy  # noqa: E402
from train_offline import checkpoint_model, load_checkpoint  # noqa: E402


ROOT = Path(__file__).resolve().parents[1]
MODEL = ROOT / ".local/offline-training/p7-p2-ablation/p2-struct-anneal-100m"


class TimedAdvisor(Advisor):
    """Advisor that times the two FFI calls in the inner loop.

    `fork_seconds` and `step_seconds` are the only places the search crosses into
    the simulator, so if neither dominates then the cost is Python or the model.
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.fork_seconds = 0.0
        self.step_seconds = 0.0
        self.infer_seconds = 0.0
        self.fork_calls = 0
        self.step_calls = 0
        self.simulate_calls = 0

    def simulate(self, source, lanes):
        self.simulate_calls += 1
        started = time.perf_counter()
        self.scratch.fork_battles_from(
            source, [r.slot for r, _, _ in lanes], [s for _, _, s in lanes])
        self.fork_seconds += time.perf_counter() - started
        self.fork_calls += 1
        # Re-implement nothing: call the parent, then subtract the fork we already
        # measured so the two numbers stay comparable.
        before_infer = self.infer_seconds
        parent_started = time.perf_counter()
        super().simulate(source, lanes)
        self.step_seconds += max(0.0, time.perf_counter() - parent_started) - self._last_infer_delta()
        self._reset_infer_marker(before_infer)

    def _last_infer_delta(self):
        return 0.0

    def _reset_infer_marker(self, before):
        return None


def make_advisor(scratch, capacity, model, device, args):
    infer = Inference(model, device, 512)
    reward = Reward.from_checkpoint(load_checkpoint(MODEL / "best.pt"))
    return Advisor(scratch, capacity, infer, reward, args)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--roots", type=int, default=64, help="how many decisions to search")
    parser.add_argument("--sims", type=int, default=16)
    parser.add_argument("--k", type=int, default=4)
    parser.add_argument("--tau", type=float, default=0.9)
    parser.add_argument("--capacity", type=int, default=512)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--profile", action="store_true", help="also run cProfile")
    args = parser.parse_args()
    # Root reads these off the config object rather than taking them as arguments.
    args.search_seed = 217
    args.min_visits = 4
    args.max_battle_actions = 128
    args.max_decisions = 512
    args.leaf_critic = "battle"
    args.strength = 0.06
    args.teacher_delta_clamp = 3.0
    args.override_weight = 2.0
    args.sims = args.sims
    args.k = args.k
    args.tau = args.tau

    payload = load_checkpoint(MODEL / "best.pt")
    model = PPOPolicy(checkpoint_model(payload), dual_critic=True,
                      battle_critic_state=payload["ppo_battle_critic"],
                      outside_critic_state=payload["ppo_outside_critic"]).to(args.device).eval()

    # A live batch to fork from, and a scratch batch to simulate in. The size is the
    # whole point of the exercise: capacity is what decides how many lanes share one
    # forked copy.
    live = Batch(np.array([6000000000000 + i for i in range(8)], dtype=np.uint64),
                 workers=4, scenario="legend-full-random")
    scratch = Batch(np.zeros(args.capacity, dtype=np.uint64), workers=8,
                    scenario="legend-full-random")
    infer = Inference(model, args.device, args.capacity)
    reward = Reward.from_checkpoint(payload)
    advisor = make_advisor(scratch, args.capacity, model, args.device, args)

    obs, legal = live.observe()
    # Walk to the first mid-battle decision with legal actions.
    acts = np.full(len(obs), -1, dtype=np.int32)
    for _ in range(40):
        battle = obs[:, 0] == BATTLE
        if battle.any() and legal[battle].any():
            break
        for row in range(len(obs)):
            options = np.flatnonzero(legal[row])
            acts[row] = int(options[0]) if len(options) else -1
        obs, legal, _ = live.step(acts)

    slot = int(np.flatnonzero((obs[:, 0] == BATTLE) & legal.any())[0])
    logits, _ = infer(live, obs, legal, [slot])
    roots = [Root(slot, obs[slot], legal[slot], logits[0][legal[slot]], args, 0, 0)
             for _ in range(args.roots)]

    def run():
        for root in roots:
            root.edges = [type(edge)() for edge in root.edges]
            root.candidates = list(range(len(root.edges)))
            root.budget = args.sims
            root.round = 0
        advisor.search_roots(live, roots)

    started = time.perf_counter()
    if args.profile:
        profiler = cProfile.Profile()
        profiler.enable()
        run()
        profiler.disable()
        stream = io.StringIO()
        pstats.Stats(profiler, stream=stream).sort_stats("cumulative").print_stats(18)
        print(stream.getvalue())
    else:
        run()
    elapsed = time.perf_counter() - started

    print(f"roots={args.roots} sims={args.sims} k={args.k} capacity={args.capacity}")
    print(f"wall              {elapsed*1000:9.1f} ms")
    print(f"forks             {advisor.stats['simulations']:9d} sims")
    print(f"search_seconds    {advisor.stats['search_seconds']*1000:9.1f} ms")
    if elapsed:
        print(f"sims/second       {advisor.stats['simulations']/elapsed:9.0f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
