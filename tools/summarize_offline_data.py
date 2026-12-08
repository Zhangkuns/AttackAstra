#!/usr/bin/env python3
"""Summarize and fingerprint a legend-offline-v1 run directory."""

from __future__ import annotations

import hashlib
import json
import math
import statistics
import sys
from collections import Counter, defaultdict
from pathlib import Path

FORMAT = "legend-offline-v1"


def action_family(action: int) -> str:
    if action == 0:
        return "end_turn"
    if action < 94:
        return "battle_basic"
    if action == 94:
        return "camp_continue"
    if 95 <= action <= 106:
        return "draft_champion"
    if 107 <= action <= 109:
        return "draft_leader"
    if 110 <= action <= 113:
        return "camp_open_or_skip"
    if 114 <= action <= 116:
        return "camp_summon"
    if 117 <= action <= 119:
        return "camp_upgrade"
    if 120 <= action <= 215:
        return "camp_scroll"
    if 216 <= action <= 219:
        return "cast_scroll"
    return "cast_summon"


def percentile(values: list[int], q: float) -> int:
    if not values:
        return 0
    ordered = sorted(values)
    index = min(len(ordered) - 1, max(0, math.ceil(q * len(ordered)) - 1))
    return ordered[index]


def main() -> None:
    root = Path(sys.argv[1] if len(sys.argv) > 1 else ".local/offline-training/train-v1")
    out = Path(sys.argv[2]) if len(sys.argv) > 2 else root / "data-summary.json"
    shards = sorted(root.glob("shard-*.jsonl"))
    if not shards:
        raise SystemExit(f"no shards under {root}")
    episodes = {}
    decisions = defaultdict(list)
    branches = []
    shard_rows = []
    for shard in shards:
        digest = hashlib.sha256()
        with shard.open("rb") as handle:
            for block in iter(lambda: handle.read(1 << 20), b""):
                digest.update(block)
        counts = Counter()
        with shard.open() as handle:
            for line in handle:
                row = json.loads(line)
                kind = row["type"]
                counts[kind] += 1
                if kind == "episode":
                    episodes[row["episode_id"]] = row
                elif kind == "decision":
                    decisions[row["episode_id"]].append(row)
                elif kind == "branch":
                    branches.append(row)
        shard_rows.append(
            {
                "file": shard.name,
                "sha256": digest.hexdigest(),
                "bytes": shard.stat().st_size,
                "rows": dict(counts),
            }
        )
    combined = hashlib.sha256()
    for row in shard_rows:
        combined.update(row["sha256"].encode())
        combined.update(row["file"].encode())
    phases = Counter()
    families = Counter()
    legal_sizes = []
    search_rows = 0
    candidate_counts = []
    term = Counter()
    battle_labels = Counter()
    future_known = 0
    first_actions = Counter()
    for episode_id, rows in decisions.items():
        rows.sort(key=lambda row: row["index"])
        for row in rows:
            phases[row["phase"]] += 1
            families[action_family(row["action"])] += 1
            legal_sizes.append(len(row["legal"]))
            term[(row["terminated"], row["truncated"])] += 1
            battle_labels[row.get("battle_result")] += 1
            future_known += row.get("future_clear") is not None
            if row["index"] == 0:
                first_actions[action_family(row["action"])] += 1
            if "search" in row:
                search_rows += 1
                candidate_counts.append(len(row["search"]["candidates"]))
    cleared = Counter(str(min(episode["cleared"], 12)) for episode in episodes.values())
    wins = sum(episode["result"] == "victory" for episode in episodes.values())
    truncated = sum(episode["result"] == "truncated" for episode in episodes.values())
    rosters = Counter(tuple(episode["roster"]) for episode in episodes.values())
    branch_outcomes = Counter(branch["outcome"] for branch in branches)
    branch_roots = defaultdict(list)
    for branch in branches:
        branch_roots[(branch["root_episode_id"], branch["root_decision_index"])].append(branch)
    mixed_roots = sum(
        1
        for rows in branch_roots.values()
        if {"win", "loss"} <= {row["outcome"] for row in rows}
    )
    level = Counter()
    for episode in episodes.values():
        level[episode["cleared"]] += 1
    n = len(episodes)
    p = wins / n if n else 0.0
    z = 1.96
    denom = 1 + z * z / n
    center = p + z * z / (2 * n)
    spread = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    summary = {
        "format": FORMAT,
        "run": str(root),
        "shards": shard_rows,
        "manifest_sha256": combined.hexdigest(),
        "episodes": n,
        "decisions": sum(len(rows) for rows in decisions.values()),
        "branches": len(branches),
        "wins": wins,
        "win_rate": p,
        "wilson_95": [(center - spread) / denom, (center + spread) / denom],
        "truncated": truncated,
        "cleared_histogram": dict(sorted(cleared.items(), key=lambda item: int(item[0]))),
        "unique_rosters": len(rosters),
        "roster_max_share": max(rosters.values()) / n if rosters else 0.0,
        "leaders": dict(Counter(str(episode["leader"]) for episode in episodes.values())),
        "phases": dict(phases),
        "action_families": dict(families),
        "first_actions": dict(first_actions),
        "legal_size": {
            "p50": percentile(legal_sizes, 0.50),
            "p95": percentile(legal_sizes, 0.95),
            "max": max(legal_sizes) if legal_sizes else 0,
        },
        "search_decisions": search_rows,
        "search_coverage": search_rows / max(1, phases["battle"]),
        "candidate_count_p50": percentile(candidate_counts, 0.50),
        "terminal_flags": {f"terminated={a},truncated={b}": c for (a, b), c in term.items()},
        "battle_labels": {str(key): value for key, value in battle_labels.items()},
        "future_clear_known": future_known,
        "branch_outcomes": dict(branch_outcomes),
        "branch_roots": len(branch_roots),
        "branch_roots_with_both_win_and_loss": mixed_roots,
        "branch_root_phases": dict(Counter(branch["root_phase"] for branch in branches)),
        "branch_continuation": dict(Counter(branch["continuation"] for branch in branches)),
        "episodes_with_branches": len({branch["root_episode_id"] for branch in branches}),
        "decisions_per_episode_p50": statistics.median(
            [len(rows) for rows in decisions.values()]
        ),
        "level_counts": dict(sorted(level.items())),
    }
    out.write_text(json.dumps(summary, indent=1) + "\n")
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
