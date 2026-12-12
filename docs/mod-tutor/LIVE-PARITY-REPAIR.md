# Legend live parity repair, 2026-12-12

Release `f6b0302` follows [the audit](LIVE-PARITY-AUDIT.md) of `d6816a2`.
The policy SHA-256 is unchanged. See [eval.json](../../harness/experiments/mod-live-v2-regression/eval.json)
for evidence and binary digests. `harness/eval_verdict.py harness/experiments/mod-live-v2-regression`
and independent read-only review `01a26ae7-064b-76e0-b08f-29a97004e807` gave PASS, 7/7.

## Changes

- `14bfcc3`: focused draft adapter and two Harbor opening pools. Matching the protected Dwarf
  opening instead of the full-unlock Cockatrice resolves the recorded trajectory divergence.
- `f10ee10`, `c436010`: ASTRLIVE v2 carries independent upgrade pairs, permanent and temporary
  summons, usage, modifiers, history and turn counters. Restore executable abilities without
  repeating battle setup. Intersect game targeting with simulator legality before ranking.
  Draft, leader, hub, upgrade (owner plus passive), summon, scroll group and discard decisions
  use Intuition. Battle Coach uses LIGHT tactical search, not training MCTS.
- `44779ec`, `46da452`: recheck End Turn on live search successors, carry ordered waves,
  Reflection provenance, signed counts and nine upgrade trigger flags. Cache terminal board
  before victory cleanup, then combine it with current party, progress and offers.
- `46da452` still lost 3/4 frames on a restricted roster: raw outcome logits could exceed
  the validator range. `f6b0302` applies the same sigmoid as the Python tutor. Both rosters
  now have four frames each. The action probabilities still use masked softmax.

## What was tested

`ASTRALS_SIM_LIBRARY=<release>/libastrals_sim.so .venv/bin/python harness/audit_mod_live.py --strict`
projects 60 states from 12 seeds through the FFI. No observation, mask or legal preview
differences (2,890 previews including 723 summon actions). This bypasses game capture.
Rust release tests: 148 passed, one ignored. Godot checks: 260 smoke, 55 capture,
32 draft, 105 reward, 51 native live. The old stub-only native test skipped; the live test
loaded the actual GDExtension. Isolated diagnostics: `.local/parity-KAmIAthc/`.

The isolated Godot host ran 13 fixed moves with native Coach (seed 1770850182, scenario 10).
The camp board retained champion HP 4/3/1 and four minions. Separate branches executed
Judgement (spent, previous skill -76) and Penance (slot cleared, last scroll 7).
Scenario 12 used a second saved opening with two upgrades and four scrolls. Reward callbacks
were used to expose the upgrade and summon screens. Early driver-only failures included
emitting a skill signal without selecting the HUD slot and a duplicate loop variable; the
final six host probes completed without script errors. Scratch profiles and forced exit
still produce initialization and resource warnings. This is not Steam autoplay or a win-rate test.

## Limits and deployment

Search resamples tactical randomness. The adapter cannot recover every hidden upgrade
counter, queued event or ambiguous copied skill owner. A resumed camp without a terminal
snapshot logs that its current board is approximate. The 448 fields show seven upgrade
pairs even though the executable state accepts 24. No exhaustive proof for every ability
combination or natural progression through every reward is implied.

Steam override points to `astra_tutor/releases/f6b0302`; rollback by restoring the previous
`install_dir` from `.local/proof/f6b0302/override.cfg.before`. Restart the game to load it.
Verify installed files using `sha256sum -c .local/proof/f6b0302/SHA256SUMS`.
