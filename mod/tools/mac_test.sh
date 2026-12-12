#!/bin/bash
# Build an offline test copy only. Never install these autoloads into Steam.
set -euo pipefail
umask 077
game=${ASTRA_GAME:-'/Volumes/T7/SteamLibrary/steamapps/common/Attack of the Astrals/astrals_game.app'}
mod=$(cd "$(dirname "$0")/.." && pwd)
source "$mod/tools/mac_env.sh"
root=$ASTRA_ROOT
[[ $(uname -sm) == 'Darwin arm64' && -d "$root/env/rust/bin" && -d "$game" ]]
[[ ! -e "$game/Contents/MacOS/override.cfg" && ! -e "$game/Contents/MacOS/astra_tutor" ]] || {
    echo 'Expected an unmodified source app.' >&2
    exit 1
}
mkdir -p "$root"/{build,instances,tmp,saves}
build=$(mktemp -d "$root/build/mac-XXXXXXXX")
for crate in native sim; do
    manifest="$mod/../Cargo.toml"
    if [[ $crate == native ]]; then manifest="$mod/native/Cargo.toml"; fi
    CARGO_TARGET_DIR="$build/$crate" cargo build --locked --offline --lib --release --manifest-path "$manifest"
done
"$GODOT" --headless --path "$mod" --script res://tools/export_pack.gd -- --out "$build/astra_tutor.pck"

instance=$(mktemp -d "$root/instances/AstraTutor-Test-XXXXXXXX")
name=${instance##*/}
app="$instance/astrals_game.app"
ditto "$game" "$app"
bin="$app/Contents/MacOS"
res="$app/Contents/Resources"
dest="$bin/astra_tutor"
mkdir -p "$dest" "$res/astra_tutor/bootstrap"
cp "$build"/{astra_tutor.pck,native/release/libastra_tutor_native.dylib,sim/release/libastrals_sim.dylib} "$dest/"
cp "$root/artifacts"/{tutor.onnx,astra_tutor.gdextension,LICENSE,ThirdPartyNotices.txt} "$dest/"
cp "$root/artifacts/libonnxruntime.1.24.4.dylib" "$dest/libonnxruntime.dylib"
cp "$mod/bootstrap/TutorBootstrap.gd" "$res/astra_tutor/bootstrap/"
cp "$mod/tests/mac"/{OfflineSteam.gd,HarborSmoke.gd} "$res/"
mkdir "$root/saves/$name"
link="$HOME/Library/Application Support/$name"
[[ ! -e "$link" && ! -L "$link" ]]
ln -s "$root/saves/$name" "$link"
sed "s/@NAME@/$name/g" "$mod/tests/mac/override.cfg.in" > "$bin/override.cfg"
shasum -a 256 "$GODOT" "$root/env/rust/bin/"{rustc,cargo} "$bin/Attack of the Astrals" \
    "$app/Contents/Frameworks/"{*.dylib,*.framework/lib*} "$res"/*.pck "$dest"/* "$bin/override.cfg" \
    "$res/astra_tutor/bootstrap/TutorBootstrap.gd" "$res"/{OfflineSteam,HarborSmoke}.gd > "$instance/SHA256SUMS"
printf 'Test instance: %s\n' "$instance"
