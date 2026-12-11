# Why Coach fails: four independent breakages, in the order a keypress hits them

Measured 2026-12-10 against HEAD `cc13772`. Every claim below is a line of code or a
test result, not an inference. Each of the four would have been enough on its own; all
four are present, which is why it looked impossible rather than unfinished.

The headline: **Coach is not blocked by the game RNG, and it does not need the critic.**
`a_live_position_can_be_searched` (tests/legend_live.rs) searches a `from_live` campaign
and gets root candidates, nonzero visits and a chosen action. `legend_deep_search` reads
`phase()`, `battle()` and `party()` off the campaign and never touches `setup`, so the
synthesised setup is irrelevant to it. The earlier reading -- "the live path is read-only
so a live board cannot be searched" -- was wrong about the reason: the live path is
read-only because nobody wrote the stepping entry point, not because searching needs
something a live board cannot provide.

## 1. The live path throws away the inputs Coach needs

`AstraTutor._poll_capture` calls `request_intuition(...)`, which stores `_last_inputs`
with `snapshot: PackedByteArray()` and `sims: 0` (mod/src/AstraTutor.gd:319, defaults in
`_request`'s signature). `rerun_as_coach` then passes that **empty** snapshot to
`tutor_coach`:

```
mod/src/AstraTutor.gd:822  if _last_inputs.is_empty(): -> error.no_decision
mod/src/AstraTutor.gd:825  request_coach(..., _last_inputs["snapshot"], ...)
```

and `tutor_coach` answers `"no snapshot supplied, so there is nothing to search"`
(mod/native/src/lib.rs:712). So Coach on a live decision fails before any search runs.

The deeper reason there is no snapshot: the live capture is a **description**, not a
snapshot, because `restore` would reject a client-written snapshot (game route != seed
route). That is correct and stays. The fix is a Coach entry point that takes the same
*live description* the Intuition path already builds, not a snapshot.

## 2. `tutor_snapshot_ok()` gates Coach on a simulator, so mode entry is not even reached

`request_coach` returns `_degraded_coach` -- a policy-only answer labelled
`coach_unavailable` -- whenever `tutor_snapshot_ok()` is false
(mod/src/AstraTutor.gd:262). It is false until `tutor_load_simulator` succeeds. In the
deployed install the simulator *does* load, so this gate passes; but it is the second
place a `false` silently converts "Coach" into "Intuition with a disclaimer", which is
the symptom that is hardest to read from the overlay.

`coach_unavailable` is the contract's documented degradation and must stay reachable.
What must not happen is that it is reached for a reason that is actually fixable.

## 3. The native Coach response does not satisfy the GDScript validator

This is the one that would have kept Coach broken after fixing 1 and 2, and nothing in
the repo noticed it. `tutor_coach` emits, per candidate:

```rust
mod/native/src/lib.rs:753   entry.set("action", ...);
                            entry.set("visits", share);      // share of root total
                            entry.set("score", raw_score);   // i32 beam score
                            entry.set("unsearched", false);
```

`TutorContract.validate_coach` requires:

```
mod/src/TutorContract.gd:190  prob   present, finite, 0..1     -> NOT SENT
mod/src/TutorContract.gd:192  visits present, finite, 0..1     -> sent
mod/src/TutorContract.gd:203  q      if absent, unsearched must be true -> it is false
```

`score` is not a contract key at all (`ACTION_KEYS_COACH`, TutorContract.gd:47), so the
native side is emitting a field the validator will reject as `unknown_key` **and**
omitting two it requires. A real search result is therefore discarded as malformed.

Verified arithmetically, not by reading: `prob in native == False`,
`q absent while unsearched == False`.

The contract is right and the native side is wrong. CONTRACT 2.2 says Coach ranks by
`visits` with `prob` as the tie-break, and that `q` in `[-1,1]` is `tanh(mean_raw)` with
the raw mean kept in a `debug` field. So the fix is on the native side:

* send `prob` = the policy's own mass for that action (the forward pass already ran, or
  can be run once for the root -- it is 6.2 ms and Coach's budget is 200-1000 ms);
* send `q` = `tanh(mean_raw)` computed from the search's mean score, plus `q_raw`;
* stop sending `score` under a key the contract does not know. The raw beam score is
  still available to the Mod as `q_raw`/`debug`, which the contract allows for the
  pv/debug surface but not as a ranked field.

The alternative -- widening the contract to accept `score` -- is worse: it would put a
number on screen whose scale is uncomparable across decisions, which is exactly the
failure CONTRACT 2.2's `value_note` exists to prevent.

## 4. The live FFI has no stepping entry point, so a live board cannot be searched *in the game*

`from_live` returns a campaign with `battle: Some(...)` and that campaign **is**
steppable (`LegendCampaign::step` on a Battle phase steps the battle). What is missing is
an FFI that carries that campaign into a `LegendBatch` slot so `coach_search_into` can
run on it. Today:

* `astrals_v8_legend_coach(handle, ...)` requires a handle from `astrals_v8_legend_restore`;
* the live entry point `astrals_v8_legend_obs_from_live` builds a campaign, encodes it,
  and drops it. Nothing hands it to a batch.

So the plumbing is: build the campaign from the live description, put it in a
`LegendBatch::from_campaigns(vec![campaign], workers)`, call `coach_search_into`, and
return the candidates. `LegendBatch::from_campaigns` already exists
(src/legend/campaign.rs:1161) and is what `restore` uses to build its handle. This is a
new FFI function, not a new capability.

## What the critic does and does not do

CONTRACT 2.2 wants `q` from "the frozen battle/campaign critics". The current Rust search
does **not** use a net at all: `leaf_value` is hand-written
(`src/legend/deep_search.rs:365`: victory +1000, defeat -1000, else `score()/10` clamped
to ±200, where `score()` values survival then kills then unspent actions). So:

* Coach **can** return `q` today, defined as `tanh(search_mean/scale)` over that
  hand-written leaf value. It is a real searched value, comparable within one decision,
  and the `value_note` says so.
* It is **not** a calibrated win rate, and must not be presented as one. CONTRACT 2.2
  already forbids that for v1.
* Wiring the critic ONNX would change what `q` means, so it is a separate change with
  its own experiment -- not a prerequisite for Coach.

That is the honest answer to "why did Coach fail": not one blocker, four, and only the
fourth is conceptual. Three are plumbing.

## The `no critic graph at ;` line

`mod/bootstrap/TutorBootstrap.gd:164` prints it when `astra_tutor/tutor_critic.onnx` is
absent, and sets `critic = ""`. That is informational and correct given the above: Coach
does not need it for v1. The line should stop implying Coach is unavailable, because with
fixes 1-4 it is not.
