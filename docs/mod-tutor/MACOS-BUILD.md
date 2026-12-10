# Building the Mod's native library on macOS

The GDExtension is a Rust cdylib (`crate-type = ["cdylib"]`) built with the `godot`
crate (api-4-7) and `ort` with `load-dynamic`. It needs no ONNX Runtime at build time
because the session is resolved at run time.

## Host used

`macmini` — `zkss-Mac-Mini.local`, macOS 27.0.1, `arm64` (Apple silicon), Xcode at
`/Volumes/T7/Applications/Xcode.app/Contents/Developer`.

## Why the toolchain install needed a workaround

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

## Not yet verified

Loading that dylib inside Godot on macOS. The only "game" on that host is
`~/Applications/Attack of the Astrals.app`, whose `Contents/MacOS/run.sh` is a two-line
wrapper around `open steam://run/3991790` — a Steam shortcut, not the game itself. A
real macOS run needs the exported game, so the dylib is built and symbol-checked but not
exercised in-engine there.
