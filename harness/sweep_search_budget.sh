#!/usr/bin/env bash
# Sweep search budgets on the shared Legend cohort or an explicit diagnostic set.
#
# The point is a Pareto choice, not the single highest win rate: the DAgger loop spends
# 41% of each round inside search, so a config that halves that cost for a point of win
# rate is worth knowing about. Every row uses the same seeds, the same checkpoint and
# the same search seed, so the only differences are sims and tau.
#
# Usage: harness/sweep_search_budget.sh [seeds]
set -euo pipefail

repo="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$repo"

export PYTHONPATH=python
read -r cohort episodes < <(.venv/bin/python -c 'from legend_cohort import COHORT, EPISODES; print(COHORT, EPISODES)')
seeds="${1-$episodes}"
if [[ $# -gt 1 || ! "$seeds" =~ ^[1-9][0-9]*$ || "$seeds" == 256 ]]; then
  echo "usage: $0 [positive episode count other than 256]" >&2
  exit 2
fi
split="$cohort"
if [[ "$seeds" != "$episodes" ]]; then split=diagnostic; fi
out_root=".local/offline-training/p7-p2-ablation/search-budget-sweep/$cohort/$seeds"
model=".local/offline-training/p7-p2-ablation/p2-struct-anneal-100m"
lib="${ASTRALS_SIM_LIBRARY:-$repo/target/dagger/release/libastrals_sim.so}"
mkdir -p "$out_root"
export ASTRALS_SIM_LIBRARY="$lib" ASTRA_FAST_PRECISION=bf16 CUDA_VISIBLE_DEVICES=0
common=(--checkpoint "$model/best.pt" --episodes "$seeds" --device cuda:0 --batch-size 256 --workers 12 --threads 4)
greedy_rows="$out_root/eval-best-$split-rows.jsonl"
if [[ ! -s "$greedy_rows" ]]; then
  .venv/bin/python python/eval_legend_model.py "${common[@]}" \
    --out "$out_root/greedy.json" --rows "$greedy_rows" > "$out_root/greedy.log"
fi

# sims tau label   -- sims is the per-decision simulation budget; tau is the
#                     confidence gate, so a higher tau searches fewer decisions.
configs=(
  "128 0.90 sims128-tau90"
  "64  0.90 sims64-tau90"
  "32  0.90 sims32-tau90"
  "16  0.90 sims16-tau90"
  "8   0.90 sims8-tau90"
  "16  0.75 sims16-tau75"
  "8   0.75 sims8-tau75"
)

printf '%-18s %8s %10s %10s %12s\n' config wins episodes win_rate sec_per_win
printf '%s\n' "------------------------------------------------------------------------------"

for entry in "${configs[@]}"; do
  read -r sims tau label <<<"$entry"
  dir="$out_root/$label"
  mkdir -p "$dir"
  if [[ -f "$dir/summary.json" ]]; then
    echo "  (cached) $label"
  else
    .venv/bin/python python/search_legend.py "${common[@]}" --greedy-dir "$out_root" \
      --sims "$sims" --k 4 --tau "$tau" --min-visits 4 --lambda 0.06 \
      --leaf-critic battle --search-seed 217 \
      --out "$dir/summary.json" > "$dir/run.log" 2>&1 || {
        echo "  FAILED $label (see $dir/run.log)"; continue; }
  fi
  .venv/bin/python - "$dir/summary.json" "$label" "$seeds" "$split" <<'PY'
import json, sys
path, label, seeds, split = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4]
data = json.load(open(path))
entry = data["splits"].get(split)
if not entry or entry["episodes"] != seeds:
    raise SystemExit(f"{path}: expected {seeds} campaigns on {split}")
wins = entry["wins"]
seconds = entry["seconds"]
rate = wins / seeds
per_win = seconds / wins if wins else float("inf")
print(f"{label:<18} {wins:>8} {seeds:>10} {rate:>10.4f} {per_win:>12.2f}")
PY
done
