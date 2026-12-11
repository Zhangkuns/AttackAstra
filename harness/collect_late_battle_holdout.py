#!/usr/bin/env python3
"""Collect disjoint registered campaign shards with the frozen v1 procedure."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import torch

from probe_late_battle import collect


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("experiment", type=Path)
    parser.add_argument("shard")
    parser.add_argument("--device", required=True)
    args = parser.parse_args()
    spec = json.loads((args.experiment / "spec.json").read_text())
    if args.shard not in spec["shards"]:
        parser.error("unknown preregistered shard")
    config = SimpleNamespace(**spec["config"], device=args.device)
    torch.set_num_threads(config.threads)
    output = Path(spec["output"])
    output.mkdir(parents=True, exist_ok=True)
    if (output / f"{args.shard}.json").exists():
        parser.error("shard has already published its result")
    collect(spec, config, output, args.shard)


if __name__ == "__main__":
    main()
