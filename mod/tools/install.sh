#!/usr/bin/env bash
# install.sh -- put the mod into a game install directory.
#
# Usage:
#   tools/install.sh /path/to/AttackOfTheAstrals
#
# What it writes into the game directory:
#   astra_tutor/astra_tutor.pck     the resource pack
#   astra_tutor/astra_tutor.gdextension
#   astra_tutor/libastra_tutor.so   the GDExtension stub (linux.x86_64)
#   override.cfg                    declares the bootstrap autoload
#
# It refuses to run if `override.cfg` already exists with content, because that
# file is shared with any other mod or user setting and silently overwriting it
# would discard someone else's configuration. Pass `--force` to merge by hand
# after reading what it printed.
#
# Why `override.cfg` and not something cleverer: an autoload has to be declared in
# the project's `[autoload]` block, and a mounted pack does not contribute one. The
# engine reads `override.cfg` from the executable's directory (documented under
# ProjectSettings) and applies its settings over the project's. Verified on
# 4.7-stable against a deployed binary: with the file the declared autoload appears,
# without it, it does not. That is the whole mechanism; there is no trick here.

set -euo pipefail

here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
mod_dir="$(dirname "$here")"

target="${1:-}"
force=0
if [[ "${2:-}" == "--force" ]]; then
  force=1
fi

if [[ -z "$target" ]]; then
  echo "usage: tools/install.sh /path/to/game --force" >&2
  exit 2
fi
if [[ ! -d "$target" ]]; then
  echo "error: $target is not a directory" >&2
  exit 2
fi

pack="$mod_dir/build/astra_tutor.pck"
if [[ ! -f "$pack" ]]; then
  echo "error: $pack is missing. Run tools/build_pack.sh first." >&2
  exit 1
fi

echo "installing from $mod_dir"
echo "        into $target"

mkdir -p "$target/astra_tutor"
cp "$pack" "$target/astra_tutor/astra_tutor.pck"
echo "  wrote astra_tutor/astra_tutor.pck ($(stat -c%s "$target/astra_tutor/astra_tutor.pck") bytes)"

# The installed descriptor differs from the dev-tree one: library names are bare, so
# they resolve relative to this file's own directory. That is the only form that
# works once GDExtensionManager is handed an absolute OS path inside
# <game>/astra_tutor/ -- a `res://` prefix would resolve into the game's data pack,
# and dlopen cannot open a member of a pack.
cat > "$target/astra_tutor/astra_tutor.gdextension" <<'GDEXT'
[configuration]
entry_symbol = "gdext_rust_init"
compatibility_minimum = "4.7"
reloadable = false

[libraries]
linux.x86_64 = "libastra_tutor_native.so"
windows.x86_64 = "astra_tutor_native.dll"
macos.arm64 = "libastra_tutor_native.dylib"
GDEXT
echo "  wrote astra_tutor/astra_tutor.gdextension"
so="$mod_dir/native/target/release/libastra_tutor_native.so"
if [[ -f "$so" ]]; then
  cp "$so" "$target/astra_tutor/libastra_tutor_native.so"
  echo "  wrote astra_tutor/libastra_tutor_native.so ($(stat -c%s "$target/astra_tutor/libastra_tutor_native.so") bytes)"
else
  echo "  NOTE: no GDExtension built; the overlay will run on the labelled mock."
  echo "        Run tools/build_native.sh to include real ONNX inference."
fi

# The bootstrap script has to be a loose file: it is what mounts the pack, so it
# cannot itself live in the pack.
mkdir -p "$target/astra_tutor/bootstrap"
cp "$mod_dir/bootstrap/TutorBootstrap.gd" "$target/astra_tutor/bootstrap/TutorBootstrap.gd"
echo "  wrote astra_tutor/bootstrap/TutorBootstrap.gd"

over="#${target}/override.cfg"
want='[autoload]

AstraTutorBootstrap="*res://astra_tutor/bootstrap/TutorBootstrap.gd"'

if [[ -f "$target/override.cfg" ]]; then
  if grep -q "AstraTutorBootstrap" "$target/override.cfg"; then
    echo "  override.cfg already declares AstraTutorBootstrap; leaving it alone"
  elif [[ $force -eq 1 ]]; then
    printf '\n%s\n' "$want" >> "$target/override.cfg"
    echo "  appended the AstraTutor autoload to the existing override.cfg (--force)"
  else
    echo ""
    echo "  STOP: $target/override.cfg already exists and does not mention AstraTutor." >&2
    echo "  That file is shared. Add this block to it yourself:" >&2
    printf '%s\n' "$want" | sed 's/^/    /' >&2
    echo "  (or re-run with --force to append it automatically)" >&2
    exit 1
  fi
else
  printf '%s\n' "$want" > "$target/override.cfg"
  echo "  wrote override.cfg"
fi

echo ""
echo "done. Launch the game normally; the hotkey defaults are F6/F7/F8/F9."
echo "If the overlay does not appear, check the game's log for a line starting"
echo "  [AstraTutor]"
