#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
root=$PWD
project=$(realpath -- "${ASTRALS_RECOVERED:-$root/.local/recovered}")
godot=$(realpath -- "${ASTRALS_GODOT:-$root/.local/godot/Godot_v4.7-stable_linux.x86_64}")
case "$project" in "$root"/.local/*) ;; *) echo 'Oracle requires a disposable recovered project under .local/' >&2; exit 2;; esac
test -f "$project/gdre_export.log"
test -f "$project/.godot/global_script_class_cache.cfg"
mkdir -p "$root/.local/oracle-user"
cp tools/oracle/probe.gd "$project/__astrals_probe.gd"
cp tools/oracle/probe.tscn "$project/__astrals_probe.tscn"
printf '[autoload]\nSteamInit="*res://__astrals_no_steam.gd"\nAnalytics="*res://__astrals_no_analytics.gd"\n' > "$project/override.cfg"
cp tools/oracle/no_steam.gd "$project/__astrals_no_steam.gd"
cp tools/oracle/no_analytics.gd "$project/__astrals_no_analytics.gd"
export XDG_DATA_HOME="$root/.local/oracle-user/data"
export XDG_CONFIG_HOME="$root/.local/oracle-user/config"
export XDG_CACHE_HOME="$root/.local/oracle-user/cache"
unset SteamAppId SteamGameId STEAM_COMPAT_DATA_PATH
exec "$godot" --headless --path "$project" res://__astrals_probe.tscn -- "$@"
