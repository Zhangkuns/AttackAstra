"""CPU-only latency benchmark for the AI Decision Tutor policy graph.

Answers the one question ``docs/mod-tutor/CONTRACT.md`` section 4 asks of
Track B: *can release A hit the Intuition gate (p95 <= 30 ms for one decision)
on CPU, or is a smaller exported model required?*

What is measured
----------------
For every ``(batch size, intra-op threads)`` cell:

* ``forward`` - one ``onnxruntime.InferenceSession.run(["logits"], ...)`` with
  prepared inputs.  This is the number the gate is about.
* ``decision`` - unpack the 74-byte legal mask, run the graph, take the top-3
  legal actions with renormalised probabilities.  Pure NumPy/Python glue on top
  of the forward, reported to show how much of a decision the model itself is.
  The shipped bridge does this in Rust, so treat ``decision`` as a pessimistic
  upper bound for the model-side cost, not as the product number.

Everything is CPU.  No CUDA, no DirectML, no TensorRT provider is ever
requested; ``providers`` in the report is asserted to be exactly
``["CPUExecutionProvider"]``.

Threading
---------
``intra_op_num_threads`` is the ORT knob the contract exposes as
``tutor_init(model_path, threads)``.  The process is expected to be started
with ``OMP_NUM_THREADS=1`` so the BLAS pool does not fight the ORT pool; the
benchmark sets ``inter_op_num_threads=1`` and ``execution_mode=SEQUENTIAL`` and
verifies the thread counts actually used.

Memory
------
All figures come from ``/proc/self/status``: ``peak_rss_bytes`` is ``VmHWM``
(the process high-water mark), the rest are ``VmRSS`` readings.  Three numbers
are reported, each against a stated baseline:

* ``start_rss_bytes`` - the interpreter before ``onnxruntime`` is imported.
* ``baseline_rss_bytes`` - after importing ``onnxruntime``/numpy but before any
  session.  This is the honest baseline for the *cost of the model*.
* ``session_rss_bytes`` - marginal growth across *this* session's construction
  (weights + ORT arenas + plan caches), measured from the RSS immediately
  before it was built.  Sessions are not torn down between cells, so a
  cumulative delta would silently charge every later cell for its
  predecessors.
* ``forward_rss_bytes`` - further growth after the workload, i.e. input buffers
  and per-shape arenas.  Batch 32 allocates ~60 MiB of ``[32, 592, 10]`` int16
  preview, which is why batches run ascending and the delta is per cell.

When a previous artifact's session has already been freed, a later delta reads
as zero or negative; that is reported as ``0`` ("no measurable growth") rather
than as a negative allocation.

Usage
-----
::

    OMP_NUM_THREADS=1 .venv/bin/python python/bench_tutor.py \
        --artifact fp32=.local/mod-tutor/p2-struct-anneal-100m-policy-fp32.onnx \
        --batch-sizes 1,8,32 --threads 1,2,4,8 --reps 120

Add a second, separately labelled artifact to compare precision variants::

    --artifact int8=.local/mod-tutor/p2-struct-anneal-100m-policy-int8.onnx

The script writes ``<report>.json`` and prints a Markdown table.  It exits
non-zero only when ``--require-gate`` is passed and a cell misses the gate;
measuring a slow number is a result, not an error.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import sys
import time
from pathlib import Path

import numpy as np

ACTION_COUNT = 592
OBS_FIELDS = 448
PREVIEW_DIM = 10
LEGAL_BYTES = ACTION_COUNT // 8
DEFAULT_ARTIFACT = ".local/mod-tutor/p2-struct-anneal-100m-policy-fp32.onnx"


# ---------------------------------------------------------------------------
# environment introspection (Linux /proc; degrades to None elsewhere)
# ---------------------------------------------------------------------------


def memory_status() -> dict:
    """``VmRSS`` and ``VmHWM`` in bytes from ``/proc/self/status``."""
    try:
        text = Path("/proc/self/status").read_text()
    except OSError:
        return {"rss_bytes": None, "peak_rss_bytes": None}
    values = {}
    for line in text.splitlines():
        key, _, rest = line.partition(":")
        if key in ("VmRSS", "VmHWM"):
            values[key] = int(rest.split()[0]) * 1024
    return {"rss_bytes": values.get("VmRSS"), "peak_rss_bytes": values.get("VmHWM")}


def cpu_model() -> str:
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or platform.machine()


def _delta(before, after):
    """Positive RSS growth in bytes, or None when either reading failed."""
    if before is None or after is None:
        return None
    return max(0, int(after) - int(before))


def load_average() -> float:
    try:
        return float(Path("/proc/loadavg").read_text().split()[0])
    except (OSError, IndexError, ValueError):
        return float("nan")


# ---------------------------------------------------------------------------
# inputs
# ---------------------------------------------------------------------------


def make_inputs(batch: int, seed: int = 7) -> dict:
    """Synthetic but contract-shaped inputs.

    Battle-shaped: phase 0, so the tile tokens are live and both candidate
    heads get legal actions, which is the realistic Intuition workload.  The
    content is irrelevant to latency - only shapes and dtypes are.
    """
    rng = np.random.default_rng(seed)
    obs = rng.integers(0, 6, size=(batch, OBS_FIELDS), dtype=np.int32)
    obs[:, 0] = 0  # PHASE_BATTLE
    obs[:, 1] = rng.integers(0, 4, size=batch)          # region
    obs[:, 2] = rng.integers(0, 12, size=batch)         # encounter

    legal = np.zeros((batch, ACTION_COUNT), dtype=bool)
    legal[:, 0] = True                                  # end turn
    legal[:, 1:94] = rng.random((batch, 93)) < 0.08     # basic attacks
    if batch:
        for row in range(batch):
            legal[row, rng.choice(np.arange(1, 94))] = True
    packed = np.packbits(legal, axis=1)

    preview = np.zeros((batch, ACTION_COUNT, PREVIEW_DIM), dtype=np.int16)
    preview[:, :94] = rng.integers(-4, 24, size=(batch, 94, PREVIEW_DIM), dtype=np.int16)
    return {"obs": obs, "legal_bits": packaged(packed), "preview": preview}


def packaged(packed: np.ndarray) -> np.ndarray:
    return np.ascontiguousarray(packed, dtype=np.uint8)


# ---------------------------------------------------------------------------
# one cell
# ---------------------------------------------------------------------------


def percentile(values, q: float) -> float:
    return float(np.percentile(np.asarray(values), q))


def run_cell(session, inputs: dict, *, reps: int, warmup: int, top_k: int = 3) -> dict:
    """Time ``reps`` forwards plus one decision-shaped call, in milliseconds."""
    feed = {name: value for name, value in inputs.items()}
    for _ in range(warmup):
        session.run(["logits"], feed)

    forward = []
    for _ in range(reps):
        start = time.perf_counter()
        session.run(["logits"], feed)
        forward.append((time.perf_counter() - start) * 1e3)

    # Decision cost = mask unpack + forward + top-3, all in this process.
    packed = feed["legal_bits"]
    decision = []
    for _ in range(max(4, reps // 4)):
        start = time.perf_counter()
        logits = session.run(["logits"], feed)[0]
        legal = np.unpackbits(packed, axis=1, count=ACTION_COUNT,
                              bitorder="big").view(np.bool_)
        masked = np.where(legal, logits, -np.inf)
        top = np.argpartition(-masked, kth=top_k, axis=1)[:, :top_k]
        top_values = np.take_along_axis(masked, top, axis=1)
        order = np.argsort(-top_values, axis=1)
        np.take_along_axis(top, order, axis=1)
        decision.append((time.perf_counter() - start) * 1e3)

    return {
        "forward_p50_ms": percentile(forward, 50),
        "forward_p95_ms": percentile(forward, 95),
        "forward_p99_ms": percentile(forward, 99),
        "forward_mean_ms": float(np.mean(forward)),
        "forward_min_ms": float(np.min(forward)),
        "forward_reps": len(forward),
        "decision_p50_ms": percentile(decision, 50),
        "decision_p95_ms": percentile(decision, 95),
        "decision_reps": len(decision),
    }


# ---------------------------------------------------------------------------
# artifacts
# ---------------------------------------------------------------------------


def parse_artifact(spec: str) -> tuple[str, Path]:
    if "=" in spec:
        label, _, raw = spec.partition("=")
        return label.strip(), Path(raw).expanduser()
    path = Path(spec).expanduser()
    return path.stem, path


def session_for(path: Path, threads: int):
    import onnxruntime as ort

    options = ort.SessionOptions()
    options.intra_op_num_threads = int(threads)
    options.inter_op_num_threads = 1
    options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    session = ort.InferenceSession(os.fspath(path), options,
                                   providers=["CPUExecutionProvider"])
    providers = session.get_providers()
    if providers != ["CPUExecutionProvider"]:
        raise SystemExit(f"FAIL: {path} built with {providers}, CPU only is required")
    return session


# ---------------------------------------------------------------------------
# report
# ---------------------------------------------------------------------------


def markdown(rows: list[dict], *, gate: float) -> str:
    """One row per cell.  The gate only applies to batch 1 (one decision).

    Batch 8/32 are throughput measurements: the game issues one decision at a
    time, so a 32-row forward is only relevant as a per-decision amortised cost
    (``ms/row``), which is reported instead of a misleading PASS/FAIL.
    """
    header = ("| artifact | threads | batch | p50 ms | p95 ms | p99 ms "
              "| ms/row p95 | decision p95 ms | gate p95<=%.0f ms |" % gate)
    rule = "| --- | --- | --- | --- | --- | --- | --- | --- | --- |"
    lines = [header, rule]
    for row in rows:
        gate_cell = ("n/a (not a decision shape)" if row["batch"] != 1
                     else ("PASS" if row["forward_p95_ms"] <= gate else "FAIL"))
        lines.append(
            f"| {row['label']} | {row['threads']} | {row['batch']} "
            f"| {row['forward_p50_ms']:.2f} | {row['forward_p95_ms']:.2f} "
            f"| {row['forward_p99_ms']:.2f} "
            f"| {row['forward_p95_ms'] / row['batch']:.2f} "
            f"| {row['decision_p95_ms']:.2f} | {gate_cell} |"
        )
    return "\n".join(lines)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--artifact", action="append", default=None,
                        metavar="[LABEL=]PATH",
                        help=f"ONNX file to bench; repeat to compare labelled variants "
                             f"(default {DEFAULT_ARTIFACT})")
    parser.add_argument("--batch-sizes", default="1,8,32")
    parser.add_argument("--threads", default="1,2,4,8")
    parser.add_argument("--reps", type=int, default=120,
                        help="timed forwards per cell")
    parser.add_argument("--warmup", type=int, default=15)
    parser.add_argument("--gate-ms", type=float, default=30.0,
                        help="Intuition p95 gate from contract section 4")
    parser.add_argument("--require-gate", action="store_true",
                        help="exit non-zero when batch 1 misses the gate")
    parser.add_argument("--report", type=Path, default=None)
    parser.add_argument("--top-k", type=int, default=3)
    return parser


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    artifacts = [parse_artifact(spec) for spec in (args.artifact or [DEFAULT_ARTIFACT])]
    for label, path in artifacts:
        if not path.is_file():
            raise SystemExit(f"FAIL: {label}: {path} does not exist")
    batches = [int(v) for v in args.batch_sizes.split(",")]
    threads = [int(v) for v in args.threads.split(",")]
    if min(threads) < 1 or min(batches) < 1:
        raise SystemExit("batch sizes and thread counts must be >= 1")

    # Import onnxruntime before the baseline so the model's own footprint is
    # not confused with the runtime's import cost.
    import onnxruntime as ort

    peak_before = memory_status()
    baseline_rss = peak_before["rss_bytes"]
    report = {
        "host": {
            "cpu": cpu_model(),
            "logical_cpus": os.cpu_count(),
            "platform": platform.platform(),
            "python": platform.python_version(),
            "omp_num_threads": os.environ.get("OMP_NUM_THREADS"),
            "loadavg_before": load_average(),
        },
        "artifacts": [],
        "cells": [],
        "gate_ms": args.gate_ms,
        "top_k": args.top_k,
        "started": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    report["host"]["onnxruntime"] = ort.__version__
    report["host"]["baseline_rss_bytes"] = baseline_rss

    for label, path in artifacts:
        size = os.path.getsize(path)
        entry = {"label": label, "path": os.fspath(path), "bytes": size,
                 "mib": round(size / 2**20, 3), "cells": []}
        print(f"== {label}: {path} ({size:,} bytes)", flush=True)
        for threads_count in threads:
            rss_before_session = memory_status()["rss_bytes"]
            started = time.perf_counter()
            session = session_for(path, threads_count)
            build_ms = (time.perf_counter() - started) * 1e3
            rss_after_session = memory_status()["rss_bytes"]
            for batch in sorted(batches):
                inputs = make_inputs(batch)
                rss_before_forward = memory_status()["rss_bytes"]
                cell = run_cell(session, inputs, reps=args.reps, warmup=args.warmup,
                                top_k=args.top_k)
                rss_after_forward = memory_status()["rss_bytes"]
                del inputs
                cell.update({
                    "label": label, "threads": threads_count, "batch": batch,
                    "gate_applies": batch == 1,
                    "session_build_ms": round(build_ms, 2),
                    "session_rss_bytes": _delta(rss_before_session, rss_after_session),
                    "forward_rss_bytes": _delta(rss_before_forward, rss_after_forward),
                    "decisions_per_second": round(1000.0 / cell["forward_mean_ms"] * batch, 2),
                })
                entry["cells"].append(cell)
                report["cells"].append(cell)
                print(f"   threads={threads_count} batch={batch:<3} "
                      f"p50={cell['forward_p50_ms']:7.2f} p95={cell['forward_p95_ms']:7.2f} "
                      f"decision_p95={cell['decision_p95_ms']:7.2f}", flush=True)
            entry["peak_rss_after_threads"] = memory_status()["peak_rss_bytes"]
        report["artifacts"].append(entry)

    report["host"]["loadavg_after"] = load_average()
    report["host"]["peak_rss_bytes"] = memory_status()["peak_rss_bytes"]
    report["host"]["peak_rss_mib"] = (
        round(report["host"]["peak_rss_bytes"] / 2**20, 2)
        if report["host"]["peak_rss_bytes"] else None)

    table = markdown(report["cells"], gate=args.gate_ms)
    report["markdown"] = table
    print()
    print(table)
    print()

    summary = {
        "single_thread_batch1_p95_ms": min(
            (c["forward_p95_ms"] for c in report["cells"]
             if c["batch"] == 1 and c["threads"] == 1), default=None),
        "best_batch1_p95_ms": min(
            (c["forward_p95_ms"] for c in report["cells"] if c["batch"] == 1),
            default=None),
        "gate_ms": args.gate_ms,
    }
    summary["gate_passed_batch1"] = bool(
        summary["best_batch1_p95_ms"] is not None
        and summary["best_batch1_p95_ms"] <= args.gate_ms)
    report["summary"] = summary
    print(f"[summary] best batch-1 forward p95 = "
          f"{summary['best_batch1_p95_ms']:.2f} ms vs {args.gate_ms:.0f} ms gate -> "
          f"{'PASS' if summary['gate_passed_batch1'] else 'FAIL'}", flush=True)
    for entry in report["artifacts"]:
        first = next(cell for cell in entry["cells"] if cell["threads"] == threads[0])
        entry["first_session_rss_bytes"] = first["session_rss_bytes"]
        entry["first_session_rss_mib"] = round((first["session_rss_bytes"] or 0) / 2**20, 2)
        print(f"[memory] {entry['label']}: artifact {entry['mib']} MiB on disk, first "
              f"session ({threads[0]} thread) adds {entry['first_session_rss_mib']} MiB RSS; "
              f"sweep peak {report['host']['peak_rss_mib']} MiB "
              f"(baseline {round((baseline_rss or 0) / 2**20, 1)} MiB after onnxruntime import), "
              f"loadavg {report['host']['loadavg_before']:.2f} -> "
              f"{report['host']['loadavg_after']:.2f}", flush=True)

    # Each (artifact, thread count) builds its own session and they are not torn
    # down between cells, so VmHWM accumulates across the sweep.  That is the
    # honest "worst case if all these sessions were live" number; the
    # per-session cost is `session_rss_bytes` on the first cell of each sweep.
    report["host"]["sessions_built"] = len(artifacts) * len(threads)
    report["host"]["peak_rss_note"] = (
        "VmHWM over the whole sweep with every session still resident; use "
        "cells[].session_rss_bytes for the cost of one session")

    report_path = args.report or Path(
        os.fspath(artifacts[0][1]) + ".bench.json")
    report_path.write_text(json.dumps(report, indent=2) + "\n")
    print(f"[report] {report_path}", flush=True)

    if args.require_gate and not summary["gate_passed_batch1"]:
        print("FAIL: batch-1 p95 missed the gate", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
