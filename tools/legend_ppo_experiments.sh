#!/usr/bin/env bash
# AlphaDefect-style PPO comparison for random-roster Legend 12 (handoff P4).
#
# All PPO stages run on physical GPU 1 (UUID GPU-be84f373-8086-e1bd-3cee-d094e1afbfc2)
# through the project .venv interpreter and --device cuda:0.
#
# Both arms start from the same BC checkpoint.  The direct arm trains complete
# campaigns for 1000 iterations.  The curriculum arm first practices the 4,050
# recorded training battle starts (teacher prefix replay, current-policy actions)
# and then trains campaigns; its two stages total at most 1000 iterations and are
# aligned to the direct arm's actual sampled-decision count.
set -euo pipefail
cd "$(dirname "$0")/.."

PY=${PY:-.venv/bin/python}
export PYTHONPATH=python
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-GPU-be84f373-8086-e1bd-3cee-d094e1afbfc2}

INIT=.local/models/legend-bc-hard-1ep.pt
OUT=.local/models
LOGS=.local/offline-training
COMMON=(--batch-size 128 --threads 8 --workers 8 --eval-every 10 --eval-episodes 64
        --device cuda:0)

case "${1:-}" in
  campaign)
    mkdir -p "$LOGS"
    "$PY" python/train_legend_ppo.py --init "$INIT" --out "$OUT/legend-ppo-gpu-campaign.pt" \
      --iterations 1000 "${COMMON[@]}" > "$LOGS/ppo-gpu-campaign.log" 2>&1
    ;;
  battle)
    : "${BATTLE_ITERS:?set BATTLE_ITERS to the battle-stage iteration count}"
    budget=()
    if [ -n "${BATTLE_STEPS:-}" ]; then budget=(--max-sampled-steps "$BATTLE_STEPS"); fi
    mkdir -p "$LOGS"
    "$PY" python/train_legend_ppo.py --init "$INIT" --out "$OUT/legend-ppo-gpu-battle.pt" \
      --iterations "$BATTLE_ITERS" "${budget[@]}" "${COMMON[@]}" \
      --battle-data '.local/offline-training/train-v1/shard-*.jsonl' \
      > "$LOGS/ppo-gpu-battle.log" 2>&1
    ;;
  battle-campaign)
    : "${CAMPAIGN_STEPS:?set CAMPAIGN_STEPS to the remaining aligned decision budget}"
    mkdir -p "$LOGS"
    "$PY" python/train_legend_ppo.py --init "$OUT/legend-ppo-gpu-battle.pt" \
      --out "$OUT/legend-ppo-gpu-battle-campaign.pt" \
      --iterations "${CAMPAIGN_ITERS:-900}" --max-sampled-steps "$CAMPAIGN_STEPS" "${COMMON[@]}" \
      > "$LOGS/ppo-gpu-battle-campaign.log" 2>&1
    ;;
  *)
    echo "usage: $0 {campaign|battle|battle-campaign}" >&2
    exit 2
    ;;
esac
