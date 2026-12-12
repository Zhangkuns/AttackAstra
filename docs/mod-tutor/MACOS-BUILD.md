# Building the Mod's native library on macOS

The GDExtension is a Rust cdylib (`crate-type = ["cdylib"]`) built with the `godot`
crate (api-4-7) and `ort` with `load-dynamic`. It needs no ONNX Runtime at build time
because the session is resolved at run time.

## Host used

`macmini` — `zkss-Mac-Mini.local`, macOS 27.0.1, `arm64` (Apple silicon), Xcode at
`/Volumes/T7/Applications/Xcode.app/Contents/Developer`.

## T7 offline game instance (2026-12-12)

The actual Steam app is `/Volumes/T7/SteamLibrary/steamapps/common/Attack of the Astrals/astrals_game.app`.
Leave it unmodified. The test entry `/Volumes/T7/AttackAstra/AstraTutor Test.app`
points to `instances/AstraTutor-Test-eGmH1tTK/astrals_game.app` under that root.
This is a private offline copy. It does not access Steam Cloud or live Steam saves. A unique
`~/Library/Application Support/AstraTutor-Test-…` symlink points into `saves/` on T7.

The active instance received a one-time copy of Linux Steam progress on 2026-12-12.
For a future refresh, close the test app, back up its three saves and copy a consistent
snapshot of `player_profile.save`, `player_history.save` and `player_run.save` from
the Steam account directory directly into the test profile root. Verify each SHA256.
Keep `preferences.cfg` local. Never link the test profile to a Steam account directory
or run the fixture below on an imported profile. Offline play does not sync back.

The root contains `source/`, `env/` (Godot 4.7, Rust and Cargo cache), `artifacts/`
(policy, descriptor, ONNX Runtime 1.24.4 and notices), `fixtures/`, `build/`,
`instances/`, `tmp/` and `logs/`. Build/download shells use `env.sh` and the
Mac's HTTP proxy on `127.0.0.1:7897`; gameplay needs neither the shell nor the proxy.
The installed bootstrap (`19ccb39`) finds both bundled native dependencies.

```bash
cd /Volumes/T7/AttackAstra
source ./env.sh
bash source/mod/tools/mac_test.sh  # offline, fresh build and app, prints instance path
# Substitute that fresh path. Only run the fixture against an unused test profile.
instance="$ASTRA_ROOT/instances/AstraTutor-Test-XXXXXXXX"
shasum -a 256 -c "$instance/SHA256SUMS"
TUTOR_FIXTURE="$ASTRA_ROOT/fixtures/harbor.save" \
  "$instance/astrals_game.app/Contents/MacOS/Attack of the Astrals" \
  --audio-driver Dummy --log-file "$ASTRA_ROOT/logs/harbor.log" \
  --max-fps 50 --quit-after 3000 -- tutor-harbor-smoke
```

Append `tutor-locales` after `tutor-harbor-smoke` to cycle the game's language
selector and check cached Coach prompts and fonts before the F8 checks. This
writes the **disposable test profile's** language preference; never run this
fixture on a play profile. Run windowed, not headless.
`ca1ba04` added the isolated launcher and test;
`f08b7b0` fixed recommendation order; `1dbdca9` starts directly in DEEP4X
and verifies F8 to Intuition and back. The smoke driver is dormant in normal
play. See `harness/experiments/mod-coach-deep4x-v1/eval.json` for SHA256s,
host logs excerpts and limits. Do not install test autoloads in the Steam app.

## Historical toolchain workaround (superseded by T7)

That host has no Homebrew and no Rust. Three approaches failed for reasons worth
recording, because each looked like a configuration error and was not:

1. `rustup` from `sh.rustup.rs` installed the shim but every toolchain install died
   with `component download failed for rust-std-aarch64-apple-darwin: could not rename
   'downloaded' file ... No such file or directory (os error 2)`.
2. Downloading the official tarball on the Mac produced truncated files: 21 MB, 28 MB
   and 42 MB against an expected 42 MB archive, with a different sha256 each attempt
   (`fdbf2a87...`, `bfccedf3...` versus the published `d3ef86b9...`).
3. `curl -C -` to resume made the file 76 MB, larger than the archive itself, because
   the retries appended instead of resuming.

The host's own network path is unreliable for large transfers. With the proxy that host
runs on port 7897 (`curl -x http://127.0.0.1:7897 ...`) the file downloads completely;
the proxy is also a way to get `rustup` working.

## The method that worked

Download the tarball on a host with a healthy link, verify it, then push it with a
resumable copy:

```bash
# On the machine with a reliable link.
curl -sSL -o rust-mac.tar.xz \
  https://static.rust-lang.org/dist/rust-1.100.1-aarch64-apple-darwin.tar.xz
sha256sum rust-mac.tar.xz          # must equal d3ef86b9c27587497485824d8d485146c6759041c6f343e81f962213b3ea6752

# Push with resume; a dropped transfer continues instead of restarting.
rsync -az --partial --append-verify --timeout=60 \
  -e 'ssh -o BatchMode=yes -o ServerAliveInterval=15' \
  rust-mac.tar.xz macmini:/tmp/rust-good.tar.xz
ssh macmini 'shasum -a 256 /tmp/rust-good.tar.xz'   # verify again on the far side

# Install without rustup.
ssh macmini 'cd /tmp && tar xf rust-good.tar.xz && \
  cd rust-1.100.1-aarch64-apple-darwin && \
  ./install.sh --prefix=/Users/zks/rust --disable-ldconfig'
```

`--disable-ldconfig` is required: the host has no `/etc/ld.so.conf.d`.

## Build

```bash
export PATH=/Users/zks/rust/bin:$PATH
cd ~/astra-build/native        # rsync'd from this repository's mod/native
cargo build --release
```

The crate carries its own `[workspace]` table, so cargo cannot walk up to a parent
manifest and write into a shared target directory.

## Verified output

```text
/Users/zks/astra-build/native/target/release/libastra_tutor_native.dylib
  Mach-O 64-bit dynamically linked shared library arm64, 1.1 MB
  gdext_rust_init present (the one symbol the .gdextension resolves)
  sha256 a4ccb3ffd3775d26...
```

A copy is kept at `mod/build/macos-arm64/libastra_tutor_native.dylib`.

The early symbol-only check used a Steam shortcut. The T7 test above instead
exercises the native libraries inside a copy of the exported game.
