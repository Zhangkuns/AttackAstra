#!/usr/bin/env bash
# Build astra_tutor.pck from mod/ and report exactly what happened.
#
# This is the scripted form of the README's build section. It uses only the
# Godot binary's documented CLI: `--headless --path <project> --script <script>`.
# No editor, no export preset, no export templates.
#
# Usage:
#   tools/build_pack.sh                 # -> build/astra_tutor.pck
#   GODOT=/path/to/godot tools/build_pack.sh
#
# Why PCKPacker instead of `--export-pack`: `--export-pack` is an editor-only flag
# that needs an `export_presets.cfg` and installed export templates. PCKPacker is
# a documented runtime API, needs neither, and produces a pack we can verify
# immediately in the same process. The trade-off is that PCKPacker does not run
# the import pipeline, which is fine here: this pack ships only .gd and .json
# files, no imported assets.

set -euo pipefail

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
  echo "error: no Godot binary found." >&2
  echo "       set GODOT=/path/to/godot, or put godot on PATH, or run from a" >&2
  echo "       checkout that has .local/godot/Godot_v4.7-stable_linux.x86_64." >&2
  exit 1
fi

echo "godot: $godot_bin"
"$godot_bin" --version

mkdir -p "$mod_dir/build"
"$godot_bin" --headless --path "$mod_dir" \
  --script "$mod_dir/tools/export_pack.gd" -- \
  --out "$mod_dir/build/astra_tutor.pck"
