#!/usr/bin/env python3
"""Generate the preregistered campaign seed lists.

The lists are written before any teacher acceptance or final evaluation run.
The Rust collector must use exactly these campaign seeds and the recorded
derived team/search seeds.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

MASK = (1 << 64) - 1
TEAM_SEED_SALT = 0x243F6A8885A308D3
SEARCH_SEED_SALT = 0x13198A2E03707344
MIX_ADD = 0x9E3779B97F4A7C15
MIX_MUL1 = 0xBF58476D1CE4E5B9
MIX_MUL2 = 0x94D049BB133111EB

SPLITS = {
    "dev": 4_398_046_511_104,
    "dev2": 6_000_000_000_000,
    "train": 2_000_000_000_000,
    "acceptance": 9_000_000_000_000,
    "final": 10_000_000_000_000,
}
COUNTS = {
    "dev": 256,
    "dev2": 256,
    "train": 512,
    "acceptance": 256,
    "final": 256,
}


def mix_seed(base: int, salt: int) -> int:
    z = (base + salt + MIX_ADD) & MASK
    z = ((z ^ (z >> 30)) * MIX_MUL1) & MASK
    z = ((z ^ (z >> 27)) * MIX_MUL2) & MASK
    return (z ^ (z >> 31)) & MASK


def entries(base: int, count: int) -> list[dict]:
    return [
        {
            "index": index,
            "campaign_seed": base + index,
            "team_seed": mix_seed(base + index, TEAM_SEED_SALT),
            "search_seed": mix_seed(base + index, SEARCH_SEED_SALT),
        }
        for index in range(count)
    ]


def main() -> None:
    out = Path(__file__).resolve().parents[1] / "docs" / "offline-training" / "preregistration.json"
    document = {
        "format": "legend-offline-preregistration-v1",
        "abi": "v6",
        "engine_commit": "920c64c",
        "derivation": {
            "team_seed_salt": TEAM_SEED_SALT,
            "search_seed_salt": SEARCH_SEED_SALT,
            "mix": "splitmix64(base + salt + 0x9e3779b97f4a7c15)",
        },
        "acceptance_config": {
            "teacher": "deep",
            "boundaries": 3,
            "beam_width": 24,
            "samples": 8,
            "max_steps": 24000,
            "max_round_actions": 10,
            "fallback_battle_actions": 64,
            "max_battle_actions": 256,
            "max_decisions": 4096,
        },
        "splits": {
            name: {
                "base_seed": base,
                "count": COUNTS[name],
                "entries": entries(base, COUNTS[name]),
            }
            for name, base in SPLITS.items()
        },
    }
    encoded = json.dumps(document, indent=1).encode()
    out.write_bytes(encoded + b"\n")
    print(json.dumps({"path": str(out), "sha256": hashlib.sha256(encoded + b"\n").hexdigest()}))


if __name__ == "__main__":
    main()
