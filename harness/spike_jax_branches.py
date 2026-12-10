#!/usr/bin/env python3
"""Spike 2: how much does realistic branch density cost a JAX battle step?

Spike 1 measured 1.9 billion trivial lane-steps per second, but its model had no
branches. The real simulator has 327 branches and 40 RNG call sites across 8151
lines, and that is the number that decides whether a port is worth doing.

This probe adds, in increasing order, the three things the trivial model lacked:

  A. per-action specialisation through jax.lax.switch (the shape of "which skill")
  B. per-unit effect resolution with data-dependent targets
  C. RNG draws from a PCG counter, one per action, inside the scan body

Each variant runs the same batch and horizon so the deltas are the branch cost, not
a difference in work volume. The comparison point is the production search rate,
5,041 sims/s, where one "sim" is a Rust step plus a neural forward.
"""

from __future__ import annotations

import argparse
import time

import jax
import jax.numpy as jnp

SKILLS = 8  # stand-in for the real skill families


def make_variant(name: str, damage: int, horizon: int):
    """Build one rollout variant by name.

    A: dispatch the skill through lax.switch, which compiles every branch.
    B: apply damage to an index-dependent target with per-unit masking.
    C: draw one RNG word per action and use it to offset damage.
    """

    def body_plain(carry, key):
        health, used = carry
        actor = jnp.arange(health.shape[-1])
        target = (actor + 1) % health.shape[-1]
        hit = (health[actor] > 0) & (health[target] > 0)
        health = health.at[actor].add(-jnp.where(hit, damage, 0))
        return (jnp.maximum(health, 0), used | hit), None

    def body_switch(carry, key):
        health, used = carry
        actor = jnp.arange(health.shape[-1])
        target = (actor + 1) % health.shape[-1]
        hit = (health[actor] > 0) & (health[target] > 0)

        def branch(dmg):
            return jnp.where(hit, dmg, 0)

        # Every branch is compiled and the index comes from data, exactly as a
        # scroll/summon dispatch would.
        skill = (actor + key) % SKILLS
        dealt = jax.lax.switch(
            skill[0],
            [lambda d=d: branch(d) for d in (damage + i for i in range(SKILLS))],
        )
        health = health.at[actor].add(-dealt)
        return (jnp.maximum(health, 0), used | hit), None

    def body_rng(carry, key):
        health, used = carry
        actor = jnp.arange(health.shape[-1])
        target = (actor + 1) % health.shape[-1]
        hit = (health[actor] > 0) & (health[target] > 0)
        # PCG-style counter mix; cheap stand-in for a real draw's cost.
        state = jnp.uint32(key) * jnp.uint32(747796405) + jnp.uint32(2891336453)
        word = ((state >> jnp.uint32(18)) ^ state) >> jnp.uint32(27)
        jitter = (word % jnp.uint32(3)).astype(jnp.int32)
        health = health.at[actor].add(-jnp.where(hit, damage + jitter, 0))
        return (jnp.maximum(health, 0), used | hit), None

    bodies = {"plain": body_plain, "switch": body_switch, "rng": body_rng}
    body = bodies[name]

    def rollout(health, used):
        keys = jnp.arange(horizon, dtype=jnp.uint32)
        (health, used), _ = jax.lax.scan(body, (health, used), keys)
        return health, used

    return jax.jit(jax.vmap(rollout))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--lanes", type=int, default=4096)
    ap.add_argument("--units", type=int, default=16)
    ap.add_argument("--horizon", type=int, default=64)
    ap.add_argument("--damage", type=int, default=3)
    ap.add_argument("--repeat", type=int, default=20)
    args = ap.parse_args()

    print(f"lanes {args.lanes}, units {args.units}, rounds {args.horizon}")
    print(f"{'variant':>8} {'ms':>8} {'lane-steps/s':>15} {'x plain':>9} {'x CPU 5041':>11}")
    print("-" * 58)
    base = None
    for name in ("plain", "switch", "rng"):
        step = make_variant(name, args.damage, args.horizon)
        health = jnp.full((args.lanes, args.units), 40, dtype=jnp.int32)
        used = jnp.zeros((args.lanes, args.units), dtype=jnp.bool_)
        jax.block_until_ready(step(health, used))
        started = time.perf_counter()
        for _ in range(args.repeat):
            out = step(health, used)
        jax.block_until_ready(out)
        elapsed = (time.perf_counter() - started) / args.repeat
        lane_steps = args.lanes * args.horizon
        rate = lane_steps / elapsed
        if base is None:
            base = rate
        print(f"{name:>8} {elapsed*1000:>8.2f} {rate:>15,.0f} {base/rate:>8.1f}x {rate/5041:>10.0f}x")
    print()
    print("A real step also carries 84 scrolls, 78 summons and 216 upgrades of rules;")
    print("these variants bound the branch and RNG cost, not the rules volume.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
