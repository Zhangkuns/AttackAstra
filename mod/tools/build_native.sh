#!/usr/bin/env bash
# build_native.sh -- build the Rust GDExtension, with hard guards against the
# repository's own target directory.
#
# The guards exist because of a real incident: `cargo build` was once run from
# `mod/native/` before that crate declared its own `[workspace]`, cargo resolved the
# repository root's manifest, and the build overwrote `target/release/libastrals_sim.so`
# -- an artifact other tracks depend on. `mod/native/Cargo.toml` now declares
# `[workspace]`, and this script additionally pins `CARGO_TARGET_DIR` and verifies
# the resolved target path before building. Both layers are deliberate: a comment
# in a manifest is not a guard.

set -euo pipefail

here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
mod_dir="$(dirname "$here")"
native_dir="$mod_dir/native"
repo_root="$(cd "$mod_dir/.." && pwd)"

# Absolute target dir inside the crate. Never inherited from the environment.
export CARGO_TARGET_DIR="$native_dir/target"

echo "native crate: $native_dir"
echo "target dir:   $CARGO_TARGET_DIR"

# Guard 1: the crate must be its own workspace root.
if ! grep -qE '^\[workspace\]' "$native_dir/Cargo.toml"; then
  echo "FATAL: $native_dir/Cargo.toml has no [workspace] table." >&2
  echo "       Without it cargo resolves the repository root and writes into" >&2
  echo "       $repo_root/target/, overwriting libastrals_sim.so." >&2
  exit 1
fi

# Guard 2: the resolved target dir must not be the repository's.
if [[ "$CARGO_TARGET_DIR" == "$repo_root/target"* ]]; then
  echo "FATAL: target dir resolves inside the repository target/: $CARGO_TARGET_DIR" >&2
  exit 1
fi

# Guard 3: ask cargo itself where it thinks the workspace root is, and refuse to
# build if it disagrees. This catches a future edit that removes [workspace].
resolved_manifest="$(cd "$native_dir" && cargo locate-project --message-format plain)"
expected_manifest="$native_dir/Cargo.toml"
if [[ "$(readlink -f "$resolved_manifest")" != "$(readlink -f "$expected_manifest")" ]]; then
  echo "FATAL: cargo resolved a different manifest: $resolved_manifest" >&2
  echo "       expected: $expected_manifest" >&2
  exit 1
fi
echo "manifest:     $resolved_manifest"

if ! command -v cargo >/dev/null 2>&1; then
  echo "error: cargo not found. Install Rust 1.94+ (the godot crate needs it)." >&2
  exit 1
fi

# ONNX Runtime must be resolvable at run time, and we say so before building rather
# than after a mysterious failure at session creation.
ORT_LIB="${ORT_DYLIB:-}"
if [[ -z "$ORT_LIB" ]]; then
  for candidate in \
      /usr/local/lib/libonnxruntime.so.1 \
      /usr/lib/libonnxruntime.so.1 \
      /usr/lib/x86_64-linux-gnu/libonnxruntime.so.1; do
    if [[ -f "$candidate" ]]; then
      ORT_LIB="$candidate"
      break
    fi
  done
fi
if [[ -n "$ORT_LIB" ]]; then
  echo "onnxruntime:  $ORT_LIB"
else
  echo "onnxruntime:  not found -- the extension will build and load, but"
  echo "              tutor_init will report failure and the overlay will run on"
  echo "              the labelled mock. Set ORT_DYLIB to override."
fi

cd "$native_dir"
# `--locked` is deliberately not used: the first build resolves versions and writes
# Cargo.lock, which is then committed and makes subsequent builds reproducible.
cargo build --release --offline 2>/dev/null || cargo build --release

artifact="$CARGO_TARGET_DIR/release/libastra_tutor_native.so"
if [[ ! -f "$artifact" ]]; then
  echo "error: expected artifact not produced: $artifact" >&2
  ls -la "$CARGO_TARGET_DIR/release/" 2>/dev/null | head >&2
  exit 1
fi
echo "built:        $artifact ($(stat -c%s "$artifact") bytes)"
