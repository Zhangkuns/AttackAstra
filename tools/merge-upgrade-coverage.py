#!/usr/bin/env python3
"""Merge per-batch camp-upgrade coverage fragments into one 216-row coverage list.

Fragments live at data/upgrade-coverage-<batch>.json and hold a JSON array of:

    {"id": "TITANIC_STRENGTH", "batch": "knight", "status": "verified",
     "mechanic": "stat: health +4 on owner at battle build",
     "fixture": "tests/legend-upgrade-knight-oracle.jsonl",
     "test": "upgrade_knight_batch_matches_original", "notes": ""}

`status` is one of implemented/verified/pool-only/missing/blocked.  The catalog
of selectable upgrades is `data/legend-camp-catalog.json` -> champions[].upgrades
(12 x 18 = 216 unique ids).

Usage:
    python3 tools/merge-upgrade-coverage.py            # write the merged file
    python3 tools/merge-upgrade-coverage.py --check    # fail on gaps/duplicates
    python3 tools/merge-upgrade-coverage.py --markdown # print a markdown table
"""
from __future__ import annotations

import glob
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CATALOG = ROOT / "data" / "legend-camp-catalog.json"
BATCHES_FILE = ROOT / "data" / "upgrade-batches.json"
FRAGMENTS = ROOT / "data" / "upgrade-coverage-*.json"
OUTPUT = ROOT / "data" / "legend-upgrade-coverage.json"
STATUSES = {"implemented", "verified", "partial", "gap", "unreachable", "pool-only", "missing", "blocked"}


def catalog_ids() -> list[str]:
    catalog = json.loads(CATALOG.read_text())
    return sorted({uid for champion in catalog["champions"] for uid in champion["upgrades"]})


def batch_owner() -> dict[str, str]:
    data = json.loads(BATCHES_FILE.read_text())
    owner: dict[str, str] = {}
    for batch, ids in data["batches"].items():
        for uid in ids:
            if uid in owner:
                raise SystemExit(f"{uid} assigned to both {owner[uid]} and {batch}")
            owner[uid] = batch
    return owner


def load_fragments(owner: dict[str, str]) -> tuple[dict[str, dict], list[str]]:
    rows: dict[str, dict] = {}
    problems: list[str] = []
    files = sorted(glob.glob(str(FRAGMENTS)))
    for name in files:
        data = json.loads(Path(name).read_text())
        # Accept both the framework schema {"batch": ..., "upgrades": [...]}
        # and a bare array of rows.
        if isinstance(data, dict):
            data = data.get("upgrades", [])
        if not isinstance(data, list):
            problems.append(f"{name}: expected an array or {{\"upgrades\": [...]}}")
            continue
        for row in data:
            uid = row.get("id")
            if not isinstance(uid, str) or not uid:
                problems.append(f"{name}: row without id: {row!r}")
                continue
            if uid in rows:
                problems.append(f"duplicate coverage row for {uid} (also in {rows[uid]['_source']})")
                continue
            status = row.get("status", "implemented")
            if status not in STATUSES:
                problems.append(f"{uid}: bad status {status!r}")
            batch = row.get("batch")
            expected = owner.get(uid)
            if batch is None:
                row["batch"] = expected or ""
            elif expected is not None and batch != expected:
                problems.append(f"{uid}: batch {batch!r} but data/upgrade-batches.json assigns {expected!r}")
            row["_source"] = Path(name).name
            rows[uid] = row
    return rows, problems


def main() -> int:
    ids = catalog_ids()
    owner = batch_owner()
    rows, problems = load_fragments(owner)
    missing = [uid for uid in ids if uid not in rows]
    extra = [uid for uid in rows if uid not in ids]
    if missing:
        problems.append(f"missing {len(missing)} catalog ids: {', '.join(missing[:12])}"
                        + (" ..." if len(missing) > 12 else ""))
    if extra:
        problems.append(f"unknown ids not in catalog: {', '.join(extra[:12])}")

    if "--markdown" in sys.argv:
        print("| id | batch | status | mechanic | fixture/test |")
        print("| --- | --- | --- | --- | --- |")
        for uid in ids:
            row = rows.get(uid, {})
            print(f"| {uid} | {row.get('batch', '')} | {row.get('status', 'missing')} | "
                  f"{row.get('mechanic', '')} | {row.get('fixture', '')} {row.get('test', '')} |")
        return 0

    if "--check" in sys.argv and problems:
        for problem in problems:
            print(f"ERROR: {problem}", file=sys.stderr)
        return 1

    merged = []
    for uid in ids:
        row = dict(rows.get(uid, {"id": uid, "status": "missing", "batch": ""}))
        row.pop("_source", None)
        merged.append(row)
    OUTPUT.write_text(json.dumps(merged, indent=1, sort_keys=True) + "\n")

    by_batch: dict[str, int] = {}
    by_status: dict[str, int] = {}
    for row in merged:
        by_batch[row.get("batch", "")] = by_batch.get(row.get("batch", ""), 0) + 1
        by_status[row.get("status", "missing")] = by_status.get(row.get("status", "missing"), 0) + 1
    print(f"wrote {OUTPUT.relative_to(ROOT)}: {len(merged)} rows")
    print("batch:", dict(sorted(by_batch.items())))
    print("status:", dict(sorted(by_status.items())))
    if problems:
        for problem in problems:
            print(f"WARNING: {problem}", file=sys.stderr)
        return 1 if "--check" in sys.argv else 0
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
