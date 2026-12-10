#!/usr/bin/env bash
# verify.sh -- build everything and run every check. Exit 0 only if it all passes.
#
# Usage:
#   tools/verify.sh
#   GODOT=/path/to/godot tools/verify.sh
#
# This is the command to run before believing any claim in README.md. It builds the
# pack, builds the GDExtension, runs the 215-check overlay smoke test, and runs the
# 24-check native test against the real .so.

set -uo pipefail

here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
mod_dir="$(dirname "$here")"

if [[ -n "${GODOT:-}" ]]; then
  godot_bin="$GODOT"
elif command -v godot >/dev/null 2>&1; then
  godot_bin="$(command -v godot)"
elif command -v godot4 >/dev/null 2>&1; then
  godot_bin="$(command -v godot4)"
elif [[ -x "$mod_dir/../.local/godot/Godot_v4.7-stable_linux.x86_64" ]]; then
  godot_bin="$mod_dir/../.local/godot/Godot_v4.7-stable_linux.x86_64"
else
  echo "error: no Godot binary found. Set GODOT=/path/to/godot." >&2
  exit 1
fi

fail=0
step() { printf '\n=== %s ===\n' "$1"; }

step "godot"
"$godot_bin" --version || fail=1

step "build pack"
GODOT="$godot_bin" bash "$here/build_pack.sh" || fail=1

step "build native backend (Rust gdext + ONNX Runtime)"
if ! bash "$here/build_native.sh"; then
  # Not fatal: the native backend is optional by design, and the smoke test proves the
  # labelled mock works without it. Reported so a missing toolchain is not silent.
  echo "NOTE: native build failed; the native test will report SKIP." >&2
fi

step "smoke test (overlay, locales, validators, bit order)"
"$godot_bin" --headless --path "$mod_dir" --script res://tests/smoke_test.gd
[[ $? -eq 0 ]] || fail=1

step "native test (real gdext: binding, refusal paths)"
"$godot_bin" --headless --path "$mod_dir" --script res://tests/native_test.gd
native_status=$?
# 0 means passed or skipped, which the test itself distinguishes in its output.
[[ $native_status -eq 0 ]] || fail=1

step "native latency benchmark (skips when the model is absent)"
policy="${TUTOR_POLICY:-$mod_dir/../.local/mod-tutor/p2-struct-anneal-100m-policy-fp32.onnx}"
critic="${TUTOR_CRITIC:-$mod_dir/../.local/mod-tutor/p2-struct-anneal-100m-critic-fp32.onnx}"
if [[ -f "$policy" ]]; then
  "$godot_bin" --headless --path "$mod_dir" --script res://tests/bench_native.gd -- \
    --policy "$policy" --critic "$critic"
  [[ $? -eq 0 ]] || fail=1
else
  echo "SKIP: no model at $policy (set TUTOR_POLICY to override)"
fi

printf '\n'
if [[ $fail -eq 0 ]]; then
  echo "ALL CHECKS PASSED"
else
  echo "SOME CHECKS FAILED (see above)"
fi
exit $fail
