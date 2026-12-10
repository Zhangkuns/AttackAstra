#!/usr/bin/env bash
# Bring the environment up and prove it works before any long run starts.
#
# Every section prints what it checked. A failure stops the script, because a run
# started on a half-configured environment produces numbers nobody can trust.
set -euo pipefail

repo="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$repo"

python="$repo/.venv/bin/python"
fail=0

say() { printf '\n== %s ==\n' "$1"; }
warn() { printf '  WARN  %s\n' "$1"; }
bad() { printf '  FAIL  %s\n' "$1"; fail=1; }
ok() { printf '  ok    %s\n' "$1"; }

say "repository"
printf '  root    %s\n' "$repo"
printf '  head    %s\n' "$(git rev-parse --short HEAD 2>/dev/null || echo 'no git')"
if [[ -n "$(git status --porcelain 2>/dev/null)" ]]; then
  warn "work tree is dirty; a run started now records dirty:true"
else
  ok "work tree clean"
fi

say "GPUs"
if command -v nvidia-smi >/dev/null 2>&1; then
  printf '  %-4s %-12s %-12s %-6s\n' idx free_MiB total_MiB util
  nvidia-smi --query-gpu=index,memory.free,memory.total,utilization.gpu \
             --format=csv,noheader,nounits | while IFS=, read -r idx free total util; do
    printf '  %-4s %-12s %-12s %-6s\n' "$idx" "$free" "$total" "$util"
  done
  # Show who is resident, so an occupied card is visible rather than surprising.
  if command -v nvidia-smi >/dev/null 2>&1; then
    occupants="$(nvidia-smi --query-compute-apps=pid,process_name,used_memory \
                            --format=csv,noheader 2>/dev/null || true)"
    if [[ -n "$occupants" ]]; then
      printf '\n  resident processes:\n'
      printf '%s\n' "$occupants" | sed 's/^/    /'
    else
      printf '  no resident compute processes\n'
    fi
  fi
else
  warn "nvidia-smi not found; GPU work will not be available"
fi

say "native simulator library"
lib="${ASTRALS_SIM_LIBRARY:-}"
if [[ -z "$lib" ]]; then
  for candidate in target/dagger/release/libastrals_sim.so \
                   target/release/libastrals_sim.so; do
    [[ -f "$candidate" ]] && { lib="$candidate"; break; }
  done
fi
if [[ -z "$lib" || ! -f "$lib" ]]; then
  bad "no libastrals_sim.so found; run: CARGO_TARGET_DIR=target/dagger cargo build --release"
else
  ok "$lib"
  printf '        sha256 %s\n' "$(sha256sum "$lib" | cut -d' ' -f1)"
  # Symbols the search and snapshot paths depend on.
  for symbol in astrals_v7_legend_layout astrals_legend_fork_battles \
                astrals_v8_legend_snapshot astrals_v8_legend_restore; do
    if nm -D "$lib" 2>/dev/null | grep -q " $symbol$"; then
      printf '        ok    %s\n' "$symbol"
    else
      bad "missing symbol $symbol in $(basename "$lib")"
    fi
  done
fi

say "python environment"
if [[ ! -x "$python" ]]; then
  bad "no virtualenv python at $python"
else
  "$python" - <<'PY' || fail=1
import importlib.metadata as md
import sys
print(f"  python  {sys.version.split()[0]}")
missing = []
for name in ("torch", "numpy", "onnx", "onnxruntime"):
    try:
        print(f"  ok    {name} {md.version(name)}")
    except md.PackageNotFoundError:
        print(f"  FAIL  {name} not installed")
        missing.append(name)
if missing:
    print("  fix: .venv/bin/pip install " + " ".join(missing))
    sys.exit(1)
PY
fi

say "tutor artifacts"
for onnx in .local/mod-tutor/p2-struct-anneal-100m-policy-fp32.onnx \
            .local/mod-tutor/p2-struct-anneal-100m-critic-fp32.onnx; do
  if [[ -f "$onnx" ]]; then
    printf '  ok    %s (%s)\n' "$(basename "$onnx")" "$(du -h "$onnx" | cut -f1)"
  else
    warn "$(basename "$onnx") missing; the Mod falls back to its labelled mock"
  fi
done

say "smoke tests"
if [[ -x "$python" ]]; then
  if PYTHONPATH="$repo/python:$repo" "$python" -c "import train_legend_opd, train_search_bc, harness.eval_verdict" 2>/dev/null; then
    ok "training modules import"
  else
    warn "training modules did not import; check PYTHONPATH=python"
  fi
  if PYTHONPATH=python CUDA_VISIBLE_DEVICES='' ASTRALS_SIM_LIBRARY="$lib" \
       "$python" -m unittest python.test_legend_opd >/tmp/init-smoke.log 2>&1; then
    ok "test_legend_opd passed"
  else
    bad "test_legend_opd failed; see /tmp/init-smoke.log"
  fi
fi

say "harness"
if [[ -x harness/check_experiment.py ]]; then ok "check_experiment.py present"; else
  bad "check_experiment.py missing or not executable"; fi
if [[ -x harness/eval_verdict.py ]]; then ok "eval_verdict.py present"; else
  bad "eval_verdict.py missing or not executable"; fi
if [[ -f harness/tasks.json ]]; then ok "tasks.json present"; else
  bad "tasks.json missing"; fi

printf '\n'
if [[ "$fail" -ne 0 ]]; then
  echo "INIT FAILED: fix the items marked FAIL above before launching any run."
  exit 1
fi
echo "INIT OK"
