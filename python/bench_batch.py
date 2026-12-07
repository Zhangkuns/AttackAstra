"""Synchronous Python benchmark, with a cheap deterministic policy and real resets."""

import argparse
import json
from time import perf_counter

import numpy as np

from astrals import Batch, SCENARIOS, squire_map_count


def run(slots, workers, iterations, separate_observe, scenario):
    seeds = np.arange(42, 42 + slots, dtype=np.uint64)
    commands = np.empty(slots, dtype=np.int32)
    maps = np.arange(slots) % squire_map_count() if scenario == "squire-ruins" else None
    with Batch(seeds, workers, scenario=scenario, maps=maps) as env:
        _, mask = env.observe()
        start = perf_counter()
        wins = episodes = 0
        for i in range(iterations):
            if separate_observe:
                _, mask = env.observe()
            # Rotate the priority to avoid benchmarking just one repeated action.
            commands[:] = np.roll(mask, i % mask.shape[1], axis=1).argmax(1)
            commands -= i % mask.shape[1]
            commands %= mask.shape[1]
            _, mask, result = env.step(commands)
            if result[:, 3].any():
                raise RuntimeError("benchmark issued an invalid action")
            done = (result[:, 1] | result[:, 2]).astype(bool)
            if done.any():
                episodes += int(done.sum())
                wins += int((result[:, 0] == 1).sum())
                seeds += done.astype(np.uint64) * slots
                _, mask = env.reset(seeds, where=done)
        elapsed = perf_counter() - start
    print(json.dumps(dict(scenario=scenario, slots=slots, workers=workers, batches=iterations, episodes=episodes,
                          wins=wins, steps_per_second=slots * iterations / elapsed,
                          ms_per_batch=elapsed * 1000 / iterations,
                          separate_observe=separate_observe)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--slots", type=int, default=128)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--iterations", type=int, default=10000)
    parser.add_argument("--separate-observe", action="store_true")
    parser.add_argument("--scenario", choices=SCENARIOS, default="simple-arena")
    args = parser.parse_args()
    if min(args.slots, args.workers, args.iterations) < 1:
        parser.error("counts must be positive")
    run(args.slots, args.workers, args.iterations, args.separate_observe, args.scenario)
