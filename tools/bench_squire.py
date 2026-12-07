"""Compare Godot and release Rust on each of the 12 Squire Ruins maps."""

import argparse
import json
from pathlib import Path
from statistics import median
import subprocess
import tempfile


ROOT = Path(__file__).resolve().parents[1]
MAP_COUNT = 12
WORKLOAD = ("map-bench", "16", "42")


def original(map_index, oracle_logs):
    if oracle_logs is None:
        # Keep diagnostics on disk and bound each headless run, including startup.
        with tempfile.TemporaryFile(mode="w+") as log:
            subprocess.run(
                ("bash", "tools/run-oracle.sh", *WORKLOAD, str(map_index)),
                cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, timeout=120, check=True,
            )
            log.seek(0)
            text = log.read()
    else:
        text = (oracle_logs / f"map-{map_index}.log").read_text()
    if "SCRIPT ERROR" in text:
        raise RuntimeError(f"Godot script error for map {map_index}")
    # The warmup has its own summary. The second summary is the measured run.
    _, measured = (json.loads(line[8:]) for line in text.splitlines() if line.startswith("ASTRALS "))
    return measured


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--oracle-logs", type=Path, help="Reuse map-0.log through map-11.log")
    parser.add_argument("--rust-runs", type=int, default=9)
    args = parser.parse_args()
    if args.rust_runs < 1:
        parser.error("--rust-runs must be positive")
    executable = ROOT / "target/release/astrals"
    if not executable.is_file():
        parser.error("run cargo build --release --locked first")
    rows = []
    for i in range(MAP_COUNT):
        godot = original(i, args.oracle_logs)
        samples = [json.loads(subprocess.check_output(
            (executable, *WORKLOAD, str(i)), cwd=ROOT, timeout=10,
        )) for _ in range(args.rust_runs)]
        expected = (godot["steps"], godot["digest"])
        if any((rust["steps"], rust["digest"]) != expected for rust in samples):
            raise RuntimeError(f"step count or digest differs on map {i}")
        duration = median(rust["seconds"] for rust in samples)
        rows.append(dict(map=i, steps=expected[0], digest=expected[1],
                         godot_s=godot["seconds"], rust_s=duration,
                         speedup=godot["seconds"] / duration))
    godot = sum(row["godot_s"] for row in rows)
    rust = sum(row["rust_s"] for row in rows)
    print(json.dumps(dict(maps=rows, episodes=MAP_COUNT * int(WORKLOAD[1]),
                          steps=sum(row["steps"] for row in rows),
                          godot_s=godot, rust_s=rust, speedup=godot / rust), indent=2))


if __name__ == "__main__":
    main()
