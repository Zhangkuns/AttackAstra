#!/usr/bin/env python3
"""Spike: how fast can a batched, JAX-resident battle step actually run?

This is a throughput probe, not a rules port. It implements a deliberately small
combat model -- health, a fixed damage value, a used-this-turn flag, and a target
choice -- and runs it for many lanes at once with jax.lax.scan. The point is to
measure the ceiling that a GPU-resident simulator could reach on this hardware,
because that number decides whether a full rules port is worth attempting at all.

The comparison is against the measured CPU search rate:
  5,041 sims/s in production, 13,895 sims/s on a 256-root microbenchmark.

If the batched step reaches millions of lane-steps per second, the GPU is not the
constraint and the port is a throughput question. If it only doubles the CPU number,
then no amount of GPU work will deliver the requested speedup.
"""

from __future__ import annotations

import argparse
import time

import jax
import jax.numpy as jnp
import numpy as np


def make_step(damage: int, horizon: int):
    """One battle round for a batch of lanes.

    Deliberately branch-light and RNG-free: this measures hardware throughput, so a
    predictable model is the honest choice. Rules that branch on 84 scrolls and 78
    summons would be slower; that cost is what the full port would pay and is not
    what this probe is trying to hide or estimate.
    """

    def step(carry, key):
        health, used, turn = carry
        alive = health > 0
        # Deterministic target: the first living lane-mate, which keeps the model
        # branch-free while still touching memory in a data-dependent way.
        actor = jnp.arange(health.shape[-1])
        target = (actor + 1) % health.shape[-1]
        hit = alive[actor] & alive[target]
        dealt = jnp.where(hit, damage, 0)
        # Scatter so the update is a real index-dependent write, like a real attack.
        health = health.at[actor].add(-dealt)
        health = jnp.maximum(health, 0)
        used = used | hit
        turn = turn + 1
        return (health, used, turn), jnp.sum(dealt)

    def rollout(health, used):
        keys = jnp.arange(horizon)
        (health, used, turn), _ = jax.lax.scan(
            step, (health, used, jnp.zeros(used.shape, dtype=jnp.int32)), keys)
        return health, used, turn

    return jax.jit(jax.vmap(rollout))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--lanes", default="1024,4096,16384")
    ap.add_argument("--units", type=int, default=16, help="units per lane")
    ap.add_argument("--horizon", type=int, default=64, help="rounds per lane")
    ap.add_argument("--damage", type=int, default=3)
    ap.add_argument("--repeat", type=int, default=20)
    args = ap.parse_args()

    step = make_step(args.damage, args.horizon)
    print(f"units/lane {args.units}, rounds/lane {args.horizon}, jax {jax.__version__}")
    print(f"{'lanes':>8} {'lane_steps':>12} {'ms':>8} {'steps/s':>14} {'vs CPU 5041':>12}")
    print("-" * 62)
    best = 0.0
    for lanes in (int(x) for x in args.lanes.split(",")):
        health = jnp.full((lanes, args.units), 40, dtype=jnp.int32)
        used = jnp.zeros((lanes, args.units), dtype=jnp.bool_)
        # Warm-up compiles the scan and settles the allocator; without it the first
        # call measures XLA compilation, not the step.
        out = step(health, used)
        jax.block_until_ready(out)
        started = time.perf_counter()
        for _ in range(args.repeat):
            out = step(health, used)
        jax.block_until_ready(out)
        elapsed = (time.perf_counter() - started) / args.repeat
        lane_steps = lanes * args.horizon
        rate = lane_steps / elapsed
        best = max(best, rate)
        print(f"{lanes:>8} {lane_steps:>12} {elapsed*1000:>8.2f} {rate:>14,.0f} {rate/5041:>11.0f}x")
    print()
    print(f"peak {best:,.0f} lane-steps/s")
    print(f"CPU search reference: 5,041 sims/s production, 13,895 microbenchmark")
    print(f"headroom over production: {best/5041:,.0f}x")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
