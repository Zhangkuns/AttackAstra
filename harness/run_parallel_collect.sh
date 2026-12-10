#!/usr/bin/env bash
# Launch N DAgger collectors across the available cards, then report throughput.
#
# Collection is decoupled from training now (--collect-only / --train-from), which is what
# makes this possible: train_legend_opd used to collect and update in one loop, so several
# processes would have trained separate models with nothing to merge.
#
# Usage: harness/run_parallel_collect.sh [iterations] [processes]
set -euo pipefail

repo="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$repo"

iterations="${1:-6}"
processes="${2:-4}"
out_root=".local/offline-training/p7-p2-ablation/dagger-parallel-v1"
init=".local/offline-training/p7-p2-ablation/p2-struct-anneal-100m/best.pt"
lib="$repo/target/release/libastrals_sim.so"
mkdir -p "$out_root/shards" "$out_root/logs"

# Distinct dynamic seed bases so no two collectors draw the same campaign seeds. The
# spacing is far larger than iterations*batch_size, so ranges cannot overlap.
bases=(41000000000000 41000010000000 41000020000000 41000030000000)

printf 'launching %d collectors, %d iterations each\n' "$processes" "$iterations"
pids=()
for i in $(seq 0 $((processes - 1))); do
  gpu=$((i % 2))
  tag="w$i"
  base="${bases[$i]}"
  printf '  %s  GPU %d  seed-base %s\n' "$tag" "$gpu" "$base"
  PYTHONPATH=python ASTRALS_SIM_LIBRARY="$lib" ASTRA_FAST_PRECISION=bf16 \
  CUDA_VISIBLE_DEVICES="$gpu" \
  nohup .venv/bin/python -u python/train_legend_opd.py \
    --init "$init" --out "$out_root/$tag-model.pt" \
    --collect-only --shard-dir "$out_root/shards" --shard-tag "$tag" \
    --reseed-base "$base" --seed "$((i + 1))" \
    --iterations "$iterations" --batch-size 256 --workers 8 \
    --sims 16 --tau 0.9 --frozen-teacher --dagger-beta 0.5 \
    --battle-ppo-weight 0.25 --epochs 2 --minibatch 256 \
    --device "cuda:0" \
    > "$out_root/logs/$tag.log" 2>&1 &
  pids+=($!)
done

echo
echo "waiting for collectors; logs under $out_root/logs"
start=$(date +%s)
failed=0
for i in "${!pids[@]}"; do
  if ! wait "${pids[$i]}"; then
    echo "  collector w$i failed; see $out_root/logs/w$i.log"
    failed=1
  fi
done
elapsed=$(( $(date +%s) - start ))

if [[ "$failed" -ne 0 ]]; then
  echo "one or more collectors failed"
  exit 1
fi

python - "$out_root/shards" "$elapsed" "$processes" <<'PY'
import json, sys
from pathlib import Path
shards_dir, elapsed, processes = Path(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3])
manifest = json.loads((shards_dir / "manifest.json").read_text())
files = sorted(shards_dir.glob("*.npz"))
hours = elapsed / 3600
per_hour = len(files) / hours if hours else 0.0
print()
print(f"shards      {len(files)}")
print(f"wall        {elapsed}s ({hours:.3f}h)")
print(f"shards/hour {per_hour:.1f}  (baseline 60, pass >=150)")
print(f"collectors  {processes}")
print(f"recorded    {len(manifest.get('collectors', []))} in the manifest")
total_rows = 0
for shard in files:
    import numpy as np
    with np.load(shard, allow_pickle=False) as data:
        total_rows += len(data["action"])
print(f"rows        {total_rows:,}")
print(f"rows/sec    {total_rows/elapsed:,.0f}" if elapsed else "rows/sec n/a")
PY
