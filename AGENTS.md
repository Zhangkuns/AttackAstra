# AttackAstra Agent Guidelines

## Model Policy

### Mod development

Use DeepSeek V4.1 Flash (Max), model ID `agy-ext-dsv41flash-max`, for all Mod work, including research, planning, design, implementation, review, testing, and verification.

- Select this model for the main session and coordinator of any dedicated Mod conversation or `/swarm`.
- Set `model: "agy-ext-dsv41flash-max"` explicitly for every Mod worker, including planning and verification workers in a mixed `/swarm`.

### Other work

When running `/swarm` for other work in this repository, including simulator, training, and evaluation experiments:
- Keep the coordinator (main thread) on Neon unless the user requests a switch or the model runs out of quota.
- Spawn task workers and evaluation and verification workers with `model: "agy-ext-gpt62sol-high"` (`GPT-6.2-Sol (High)`).

## Experiment Provenance Policy

Every code change and every experiment result must be attributable to a buildable commit. This is not optional bookkeeping: this repository has already lost provenance once and it cost real analysis time.

### Required: commit before you report

- **Commit as soon as a change is finished and verified, not at the end of a session.** A finished unit of work always ends with a commit, in the same turn that produced it.
- **Every commit must build on its own.** Never leave a commit that only compiles after a later one. If a declaration, module registration, or generated file belongs with an implementation, it goes in the same commit. Verify with `git worktree add --detach /tmp/v <sha>` and a real build before moving on; a green tip does not prove the intermediate commits are green.
- **Commit before launching a long run.** Start the run from a clean tree so the result names the exact code that produced it.
- If the tree must be dirty (an experiment genuinely needs uncommitted edits), record `dirty: true` plus `git diff --stat` in the run's start record and mark the result provisional.

### Required: bind results to code

Every experiment's start record carries, at minimum:

```json
{"event": "start", "commit": "<git rev-parse HEAD>", "dirty": false,
 "config": {...}, "data_manifest_sha256": "...", "seed": 217}
```

A result without a commit hash is not citable and must not be compared against other numbers. When re-reading an old result, resolve its commit first and check whether the current tree still matches; if it does not, say so instead of comparing anyway.

### Required: keep generated binaries traceable

- Never rebuild over a shared artifact directory that other running work depends on. Use a per-track `CARGO_TARGET_DIR` (for example `target/snapshot-a`), and never write to another agent's target dir.
- Build artifacts (`target/`, `mod/build/`, `mod/native/target/`) stay gitignored, so a rebuilt binary is unrecoverable. Record the sha256 of every binary a result depends on in that result's record.

### Do not: mix variables silently

- **One experiment changes one variable.** If a run also changes the loss, the schedule, or the data, its result cannot be attributed and must be labelled as such.
- Report the negative result with its numbers. A blank or cheerful summary of a failed run is worse than no summary.

## Known Provenance Incidents

Keep these written down so the same mistakes are not repeated.

1. **Shared `.so` overwritten (2026-12-09).** A `cargo build` launched from a subdirectory adopted the repository root manifest and rebuilt `target/release/libastrals_sim.so`, replacing the only copy of the collector-era binary. `target/` is gitignored, so it was unrecoverable. It happened to reproduce the accepted artifact hash-for-hash, which is luck, not safety. Fix in place: per-crate `[workspace]`, explicit `CARGO_TARGET_DIR`, and a guard that refuses to build when the resolved target dir is the repository root.
2. **Intermediate commits did not build (2026-12-10).** The snapshot bridge was committed with its four `mod snap;` declarations left out, and a later commit added them. Result: three commits in the middle of the chain could not compile, so no result could be attributed to them. Fixed by rebasing the declaration into the commit that introduced the modules, then verifying every commit with its own worktree build.
3. **Numbers with no architecture attached (2026-12-09).** The recorded OPD curve (`135 -> 121 -> 120`) came from a 6-layer flat network, but that fact lived only in the trainer source, not in the metrics file. Reading the result without reading the code led to a wrong conclusion about "online OPD does not work". Always record the model spec in the run record.
4. **Unrelated large files in the work tree (2026-12-10).** Three ~300 KB CLI request dumps sat untracked in the repository root and would have been committed by a careless `git add -A`. Moved to `.local/scratch-archive/` and added to `.gitignore`.

## Repository Hygiene

- `.local/`, `target/`, `mod/build/`, `mod/native/target/`, `profile_output/`, `*.log` and `Antigravity-Lab-CLI-*.json` are ignored. Do not force-add them.
- Checkpoints and metrics belong under `.local/offline-training/<campaign>/<run>/` with a `manifest.json` recording the producing commit, teacher hash and data manifest digest.
- Never `git add -A` in this repository; stage explicit paths and read `git status` before committing.
