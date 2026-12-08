#!/usr/bin/env python3
"""Evaluate an entity_v2 checkpoint on preregistered Legend 12 campaigns.

The environment draws the random roster; the model's first action is the
captain draft. Uses the same `legend-full-random` native batch and seed lists as
the teacher, so results can be paired campaign by campaign.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch

from astrals import Batch

MAX_DECISIONS = 4096
MAX_BATTLE_ACTIONS = 256


def wilson(wins: int, n: int) -> tuple[float, float]:
    if n == 0:
        return (0.0, 0.0)
    p = wins / n
    z = 1.96
    denom = 1 + z * z / n
    centre = p + z * z / (2 * n)
    spread = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return ((centre - spread) / denom, (centre + spread) / denom)


def cleared(obs_row: np.ndarray) -> int:
    phase, region, encounter = int(obs_row[0]), int(obs_row[1]), int(obs_row[2])
    base = min(12, max(0, region) * 3 + max(0, encounter))
    return min(12, base + (1 if phase in (1, 3) else 0))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--episodes", type=int, default=256)
    parser.add_argument("--seed", type=int, default=10_000_000_000_000)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--out", default=".local/offline-training/eval-model.json")
    parser.add_argument("--rows", default=None)
    parser.add_argument("--teacher-rows", default=None)
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)

    import train_offline

    payload = train_offline.load_checkpoint(args.checkpoint)
    model = train_offline.checkpoint_model(payload)
    model.eval()
    seeds = np.arange(args.seed, args.seed + args.episodes, dtype=np.uint64)
    slots = min(args.batch_size, args.episodes)
    seed_buffer = np.zeros(slots, dtype=np.uint64)
    seed_buffer[:] = seeds[:slots]
    next_episode = slots
    decisions = np.zeros(slots, dtype=np.int64)
    battle_actions = np.zeros(slots, dtype=np.int64)
    last_phase = np.full(slots, -1, dtype=np.int8)
    rows = []
    finished_rows = []
    total_decisions = 0
    started_at = time.time()

    with Batch(seed_buffer, workers=args.workers, scenario="legend-full-random") as env:
        obs, mask = env.observe()
        for slot in range(slots):
            if slot < args.episodes:
                rows.append(
                    {
                        "seed": int(seed_buffer[slot]),
                        "result": None,
                        "cleared": None,
                        "decisions": 0,
                        "truncated": False,
                    }
                )
        active = slots
        while active:
            if not mask.any():
                break
            obs_t = torch.from_numpy(np.asarray(obs, dtype=np.int64))
            legal_t = torch.from_numpy(np.asarray(mask, dtype=np.bool_))
            with torch.no_grad():
                output = model(obs_t, legal_t)
            logits = output.logits if hasattr(output, "logits") else output["logits"]
            scores = logits.cpu().numpy()
            actions = scores.argmax(axis=1).astype(np.int32)
            actions[~mask.any(axis=1)] = -1

            for slot in range(slots):
                if actions[slot] < 0:
                    continue
                phase = int(obs[slot, 0])
                if phase == 0:
                    battle_actions[slot] += 1
                elif last_phase[slot] == 0:
                    battle_actions[slot] = 0
                last_phase[slot] = phase
                decisions[slot] += 1
                total_decisions += 1
                rows[slot]["decisions"] = int(decisions[slot])

            obs, mask, result = env.step(actions)
            reward = result[:, 0]
            terminated = result[:, 1] != 0
            done = terminated | (decisions >= MAX_DECISIONS) | (
                battle_actions > MAX_BATTLE_ACTIONS
            )
            for slot in np.flatnonzero(done):
                row = rows[slot]
                if reward[slot] > 0:
                    row["result"] = "victory"
                    row["cleared"] = 12
                elif reward[slot] < 0:
                    row["result"] = "defeat"
                    row["cleared"] = cleared(obs[slot])
                else:
                    row["result"] = "truncated"
                    row["cleared"] = cleared(obs[slot])
                    row["truncated"] = True
                finished_rows.append(dict(row))
                if next_episode < args.episodes:
                    seed_buffer[slot] = seeds[next_episode]
                    next_episode += 1
                    rows[slot] = {
                        "seed": int(seed_buffer[slot]),
                        "result": None,
                        "cleared": None,
                        "decisions": 0,
                        "truncated": False,
                    }
                    decisions[slot] = 0
                    battle_actions[slot] = 0
                    last_phase[slot] = -1
                else:
                    active -= 1
                    seed_buffer[slot] = 0
                    actions[slot] = -1
            if np.flatnonzero(done).size:
                obs, mask = env.reset(seed_buffer, where=done)

    finished = [
        row for row in finished_rows if row["result"] is not None
    ]
    wins = sum(row["result"] == "victory" for row in finished)
    truncated = sum(row["result"] == "truncated" for row in finished)
    histogram = Counter(str(row["cleared"]) for row in finished)
    summary = {
        "checkpoint": str(args.checkpoint),
        "checkpoint_metadata": {
            key: payload.get(key)
            for key in (
                "abi",
                "feature_schema",
                "data_manifest_sha256",
                "training",
                "objective",
            )
            if key in payload
        },
        "model_spec": (payload.get("model") or {}).get("config"),
        "seed": args.seed,
        "episodes": len(finished),
        "wins": wins,
        "win_rate": wins / len(finished) if finished else 0.0,
        "wilson_95": wilson(wins, len(finished)),
        "truncated": truncated,
        "cleared_histogram": dict(sorted(histogram.items(), key=lambda item: int(item[0]))),
        "decisions": total_decisions,
        "seconds": time.time() - started_at,
        "greedy": True,
    }
    if args.teacher_rows:
        teacher = {}
        for line in Path(args.teacher_rows).read_text().splitlines():
            row = json.loads(line)
            teacher[row["seed"]] = row
        paired = [
            (row, teacher[row["seed"]])
            for row in finished
            if row["seed"] in teacher
        ]
        model_only = sum(
            row["result"] == "victory" and other["victory"] is False
            for row, other in paired
        )
        teacher_only = sum(
            row["result"] != "victory" and other["victory"] is True
            for row, other in paired
        )
        both = sum(
            row["result"] == "victory" and other["victory"] is True
            for row, other in paired
        )
        neither = len(paired) - model_only - teacher_only - both
        summary["paired"] = {
            "campaigns": len(paired),
            "model_only_wins": model_only,
            "teacher_only_wins": teacher_only,
            "both_win": both,
            "neither_win": neither,
            "teacher_wins": sum(other["victory"] for _, other in paired),
        }
    target = Path(args.out)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(summary, indent=1) + "\n")
    if args.rows:
        rows_path = Path(args.rows)
        rows_path.parent.mkdir(parents=True, exist_ok=True)
        with rows_path.open("w") as handle:
            for row in finished:
                handle.write(json.dumps(row) + "\n")
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
