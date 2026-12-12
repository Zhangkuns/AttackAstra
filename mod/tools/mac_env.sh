# Source in a build shell only. The game does not need these variables.
export ASTRA_ROOT="${ASTRA_ROOT:-/Volumes/T7/AttackAstra}"
export PATH="$ASTRA_ROOT/env/rust/bin:$PATH"
export CARGO_HOME="$ASTRA_ROOT/env/cargo" TMPDIR="$ASTRA_ROOT/tmp"
export DEVELOPER_DIR="${DEVELOPER_DIR:-/Volumes/T7/Applications/Xcode.app/Contents/Developer}"
export GODOT="$ASTRA_ROOT/env/Godot.app/Contents/MacOS/Godot"
export http_proxy=http://127.0.0.1:7897
export https_proxy="$http_proxy" HTTP_PROXY="$http_proxy" HTTPS_PROXY="$http_proxy"
export CARGO_HTTP_PROXY="$http_proxy" no_proxy=localhost,127.0.0.1,::1
export NO_PROXY="$no_proxy"
