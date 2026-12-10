# Incident: shared `.so` silently overwritten

**Date:** 2026-12-09
**Severity:** provenance loss (unrecoverable)

## What happened

A `cargo build --release` was launched from `mod/native/`. Because the repository
root `Cargo.toml` is a workspace-less package manifest, cargo walked up and adopted
it, rebuilding `target/release/libastrals_sim.so` instead of creating the crate's own
artifact.

That file was the only copy of the 2026-12-08 simulator build, which every result
recorded up to that point had been produced with. `target/` is gitignored, so there
was no blob to restore.

## Impact

The old binary is gone. Four running collectors had already finished, so nothing
crashed, but the "parity was measured against the collector-era simulator" claim
could no longer be re-verified directly.

By luck the rebuild reproduced the accepted artifact hash-for-hash
(`a44180b7...4d0b`), which made the incident benign. That is luck, not safety.

## Fix

- every crate that lives under this tree carries its own `[workspace]` table
- always pass an explicit `CARGO_TARGET_DIR` (`target/snapshot-a`,
  `target/dagger`, `mod/native/target`, ...)
- `mod/tools/build_native.sh` refuses to run when the resolved target dir is the
  repository root
- never rebuild a shared artifact directory that other running work depends on

## Lesson

A build command's *effective* manifest is not the one in the current directory.
Verify the resolved target dir, not the intent.
