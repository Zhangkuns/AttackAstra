#!/usr/bin/env bash
# Does the search scale across processes on one card?
#
# GPU utilization sampled during a single collector sits at 2-54% (mostly 2%),
# because the graph is captured at batch_size and the real lane count is far smaller.
# If the card is genuinely idle between kernel launches, running N collectors should
# raise total throughput roughly linearly up to the point where launches contend.
#
# Usage: harness/bench_parallel.sh [processes]
#
# Each worker runs the same fixed workload on the same device; total throughput is
# the sum of their individual sims/second, compared against one worker alone.
set -euo pipefail

repo="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$repo"

workers="${1:-2}"
lib="$repo/target/release/libastrals_sim.so"
out="/tmp/parallel-bench"
mkdir -p "$out"
rm -f "$out"/*.log

run_one() {
  local index="$1"
  PYTHONPATH=python ASTRALS_SIM_LIBRARY="$lib" CUDA_VISIBLE_DEVICES=0 \
  .venv/bin/python harness/measure_roots.py --batch-size 256 \
    > "$out/w$index.log" 2>&1
}

echo "single-process baseline"
run_one baseline
grep -E 'sims/second' "$out/baseline.log" || true
single="$(grep -oP 'sims/second\s+\K[0-9,]+' "$out/baseline.log" | tr -d ',' || echo 0)"
echo "  baseline ${single:-0} sims/s"
echo

echo "${workers} concurrent processes on the same card"
start=$(date +%s)
pids=()
for i in $(seq 1 "$workers"); do
  run_one "$i" &
  pids+=($!)
done
for pid in "${pids[@]}"; do wait "$pid" || true; done
elapsed=$(( $(date +%s) - start ))

total=0
for i in $(seq 1 "$workers"); do
  rate="$(grep -oP 'sims/second\s+\K[0-9,]+' "$out/w$i.log" | tr -d ',' || echo 0)"
  printf '  worker %d  %s sims/s\n' "$i" "${rate:-0}"
  total=$(( total + ${rate:-0} ))
done

echo
echo "wall ${elapsed}s"
echo "aggregate ${total} sims/s vs ${single:-0} single"
if [[ "${single:-0}" -gt 0 ]]; then
  awk -v t="$total" -v s="$single" -v n="$workers" \
    'BEGIN { printf "scaling %.2fx with %d processes (linear would be %dx)\n", t/s, n, n }'
fi
