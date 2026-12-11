#!/usr/bin/env bash
# One collector per card: the `collect-four-per-gpu` experiment, exactly as specified.
#
# Why a separate script: `run_parallel_collect.sh` packs two per card and is the
# four-collector shape. This is the two-collector shape, and keeping them separate means
# the spec's `collection_processes` is the only thing that differs between the runs.
#
# Usage: harness/run_one_per_gpu.sh [iterations]
set -euo pipefail

repo="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$repo"

iterations="${1:-24}"
out_root=".local/offline-training/p7-p2-ablation/collect-four-per-gpu"
init=".local/offline-training/p7-p2-ablation/p2-struct-anneal-100m/best.pt"
lib="$repo/target/release/libastrals_sim.so"

mkdir -p "$out_root/shards" "$out_root/logs"
# Removed only if the directory is this experiment's own and has no shards yet: a rerun
# must not silently mix two runs' shard counts into one throughput number.
if compgen -G "$out_root/shards/*.npz" > /dev/null; then
  echo "refusing to run: $out_root/shards already holds shards" >&2
  exit 1
fi

echo "simulator sha256: $(sha256sum "$lib" | cut -d' ' -f1)"
echo "launching 2 collectors, four per card, $iterations iterations each"

start=$(date +%s)
pids=()
for i in 0 1 2 3 4 5 6 7; do
  tag="q$i"
  base=$((43000000000000 + i * 10000000))
  echo "  $tag  GPU $((i % 2))  seed-base $base"
  PYTHONPATH=python ASTRALS_SIM_LIBRARY="$lib" ASTRA_FAST_PRECISION=bf16 \
  CUDA_VISIBLE_DEVICES="$((i % 2))" \
  nohup .venv/bin/python -u python/train_legend_opd.py \
    --init "$init" --out "$out_root/$tag-model.pt" \
    --collect-only --shard-dir "$out_root/shards" --shard-tag "$tag" \
    --reseed-base "$base" --seed "$((i + 21))" \
    --iterations "$iterations" --batch-size 256 --workers 8 \
    --sims 16 --tau 0.9 --frozen-teacher --dagger-beta 0.5 \
    --battle-ppo-weight 0.25 --epochs 2 --minibatch 256 \
    --device cuda:0 \
    > "$out_root/logs/$tag.log" 2>&1 &
  pids+=($!)
done

failed=0
for i in "${!pids[@]}"; do
  if ! wait "${pids[$i]}"; then
    echo "  collector g$i failed; see $out_root/logs/g$i.log" >&2
    failed=1
  fi
done
elapsed=$(( $(date +%s) - start ))

if [[ "$failed" -ne 0 ]]; then
  echo "one or more collectors failed" >&2
  tail -20 "$out_root"/logs/*.log >&2
  exit 1
fi

python - "$out_root/shards" "$elapsed" <<'PY'
import json, sys
from pathlib import Path
import numpy as np
shards_dir, elapsed = Path(sys.argv[1]), int(sys.argv[2])
manifest = json.loads((shards_dir / "manifest.json").read_text())
files = sorted(shards_dir.glob("*.npz"))
hours = elapsed / 3600
rows = 0
for shard in files:
    with np.load(shard, allow_pickle=False) as data:
        rows += len(data["action"])
print()
print(f"shards      {len(files)}")
print(f"wall        {elapsed}s ({hours:.3f}h)")
print(f"shards/hour {len(files)/hours:.1f}  (4-collector measured 116; pass >=150)")
print(f"rows        {rows:,}")
print(f"rows/sec    {rows/elapsed:,.0f}")
print(f"collectors  {len(manifest.get('collectors', []))} recorded: "
      f"{[c.get('tag') for c in manifest.get('collectors', [])]}")
PY
