# AI Decision Tutor — frozen integration contract (v1)

Target: *Attack of the Astrals* 1.0.11, Steam build `27106769`, Godot `4.7-stable` (`GL Compatibility`).
Distribution: Godot resource pack (`.pck`) plus GDExtension native libraries. No `.NET`/C#.
Model: `p2-struct-anneal-100m/best.pt` (6L × 256d, ~7M params, structured priors, `preview_dim=10`).
Teacher reference: 128-sim search = 459/512 (89.65%) over `dev2 + final`.
Product decisions (user-confirmed, do not re-open):

1. Ship Windows x64, Linux x64, macOS arm64.
2. Overlay live highlights, arrows and inline text directly on the board; never a detached-only panel.
3. Battles start in native Coach (DEEP4X); F8 toggles Intuition. Non-battle choices use policy.
4. No difficulty/rule-mismatch handling in v1. Assume Legend 12, all unlocked.
5. CPU only (ONNX Runtime). No CUDA/DirectML path.

---

## 1. Modes

| Mode | Trigger | Contents | Budget |
| --- | --- | --- | --- |
| Intuition | F8 in battle; automatic outside battle | Top-3 legal actions, policy probability %, board highlight + arrow | ≤ 30 ms p95, one decision |
| Coach | automatic at settled battle decisions; F8 toggles | Top-3 + visit share + search value + PV (up to 3 moves) | DEEP4X: up to 96,000 steps per ply, 24 samples per action; measure actual latency |

Coach covers battle decisions only. Draft and camp stay Intuition-only in v1.

## 2. Native bridge contract

The GDScript side never imports Python. One GDExtension class, `AstraTutor`, owns a Rust
worker thread pool and an `ort` session.

```text
# Available immediately.
tutor_init(policy_path: String, critic_path: String, threads: int) -> Error
# Two artifact paths. `critic_path` may be empty ONLY for an Intuition-only session, in which case
# tutor_coach must keep returning coach_unavailable with a reason. A non-empty path that does not
# exist must fail here, not at the first Coach press.
#
# Graph interfaces (they legitimately differ; read names and dtypes from each session):
#   policy: obs int32 [B,448], legal_bits uint8 [B,74], preview int16 [B,592,10]
#           -> logits fp32 [B,592] (dim 1 is an INFERRED SYMBOL; assert runtime shape),
#              campaign_logit / future_clear / battle_logit fp32 [B]
#   critic: obs int64 [B,448] -> battle_critic fp32 [B], outside_critic fp32 [B]
#
# The critic is a separate graph because the policy graph's exported heads are BC win
# classifiers, not action values: using them as leaf values collapses the root Q band to
# 0.004 versus 0.040 with the real dual critic, so every move looks equally good.
tutor_policy(obs: PackedInt32Array, legal_bits: PackedByteArray, preview: PackedInt32Array) -> Dictionary

# Requires the simulator snapshot bridge (Track A).
tutor_snapshot_ok() -> bool
tutor_coach(obs, legal_bits, preview, snapshot: PackedByteArray, sims: int) -> Dictionary
tutor_blunder(snapshot_before: PackedByteArray, action: int, sims: int) -> Dictionary
```

`legal_bits` is a packed bitmask of exactly 74 bytes per row (`ceil(592/8)`), **MSB-first**: action `a` is legal iff
`(bits[a >> 3] >> (7 - (a & 7))) & 1`. This is the same order `np.packbits(mask, axis=1)` produces by default and the
same order the archived `legend-exit-v1` shards use; verified on real shards (MSB: every chosen action legal, 100%;
LSB: 27%). Note the native `observe()` FFI does **not** pack — it returns one byte per action (592 bytes) — so the
packing happens on the GDScript/GDExtension side with `pack_bits(bits, bitorder=big)`. Do not use LSB-first; action
indices >= 8 would silently select the wrong action while the top-3 still looks plausible.
`preview` is the flattened `[592, 10]` `int16` dense preview, row-major, as produced by
`astrals_legend_batch_battle_previews`.

### 2.1 Policy result

```json
{"actions":[{"action":37,"prob":0.412,"label":"Acolyte → (3,4)"},
            {"action":52,"prob":0.221,"label":"..."},
            {"action":11,"prob":0.143,"label":"..."}],
 "value_campaign":0.61,"value_battle":0.22,"latency_ms":11.4,"truncated":false}
```

`prob` is softmax mass over **legal actions only**, renormalised after masking; the three
entries may not sum to 1 because only the top 3 are reported. Never call it a win probability.

### 2.2 Coach result

```json
{"actions":[{"action":37,"prob":0.412,"visits":0.58,"q":0.71}, ...],
 "pv":[{"action":37,"label":"..."},{"action":52,"label":"..."}],
 "sims":128,"latency_ms":640.0,
 "value_kind":"search_q","value_note":"relative strength in [-1,1]; not a calibrated win rate"}
```

* `visits` is the searched root action's share of **total root simulations**, not a distribution over the reported
  subset: the reported entries are disjoint and sum to less than 1 whenever fewer than all `k` root actions are
  reported (exactly as `prob` does over the legal set in §2.1). A root action that was never expanded reports
  `visits: 0.0` with `q: null` and `"unsearched": true`. On the reference position the top three hold 0.875 of 32
  simulations (12/32, 12/32, 4/32) with `k=4`; a UI that draws a visit bar must not normalise those to 100%, or it
  will show a three-way split that does not exist.
* `prob` = policy mass over legal actions (renormalised after masking). Intuition ranks by `prob`.
* **Native Coach (live and snapshot)** preserves the simulator's beam order. For each sampled
  future, a victory beats an unfinished line and a loss. Keep the highest `victory_xp().total()`
  among wins. Across samples compare win fraction, then lower loss fraction, then mean settlement
  XP (zero for non-wins), then mean tactical value and ascending ID. Unsearched rows come last.
  `q` remains a tactical diagnostic and does not encode the full ordering. `visits` measures sampling coverage,
  usually equal across actions. Neither it nor `prob` ranks moves. A legal action with zero policy
  mass can be first. The first row must match the simulator's chosen action and `pv[0]`; refuse
  inconsistent results instead of replacing the line. Native `q = tanh(score / 1000)`.
* The separate Python adaptive search ranks by visits with policy mass as tie-break. Its frozen
  critics give campaign returns and it reports `q = tanh(mean)`. Both backends report relative
  strength in `[-1, 1]`, never a calibrated win rate.
* If an action was not expanded because it fell outside `k=4`, report `q: null` and
  `"unsearched": true`; do not invent a number.
* A calibrated win-rate number is **out of scope for v1**. It needs a separate calibration fit
  and its own validation; adding it later must not change this schema.

### 2.3 Blunder result

```json
{"chosen":52,"best":37,"delta_q":0.18,"delta_raw":0.21,"severity":"major","pv":[...]}
```

`severity` thresholds on **`delta_raw`**, not on `delta_q`: `none` < 0.03, `minor` < 0.10, `major` >= 0.10.
(An earlier draft showed `delta_q: 0.18` with `severity: "minor"`, contradicting the thresholds, and applied the
bands to the `tanh`-compressed `q` at all. Both are fixed here.)

Why the bands use `delta_raw`: `q` is `tanh(mean)`, which is monotone but **not linear**, so a fixed band on `delta_q`
means a different-sized raw gap in the middle of the range than at the extremes. Two engines — or two versions of one
engine — would then disagree about `major` vs `minor` on the same position. Severity is therefore defined on the
linear quantity and `delta_q` is presentation only. Every consumer must compute severity from `delta_raw`.

`delta_raw` is a search-value difference on the raw return scale (up to ~2.8), not a win-rate difference. UI wording
must say "search value", never "win rate".

## 3. Overlay specification

* Anchors: unit tokens, target tiles, camp cards, draft cards. Draw in a `CanvasLayer` above
  the board, never inside board control nodes, so layout code is untouched.
* Visual grammar: rank 1 = solid ring + filled arrow; rank 2 = dashed ring; rank 3 = thin ring.
  Opacity scales with `prob` (clamped 0.35–1.0). Colour must stay readable on both light and
  dark tiles and must not rely on red/green alone.
* Inline text is limited to `① 41%`, `② 22%`, `③ 14%` next to the anchor. Full detail lives in
  a compact side strip that can be hidden.
* Hotkeys: `F6` toggle overlay, `F7` run Coach on the current decision, `F8` cycle
  Intuition/Coach default, `F9` hide the side strip. All are rebindable through
  `AstraInput`-style actions, not hard-coded scancodes.
* Text follows the game locale (`PlayerPreferences.locale` → `TranslationServer`). Ship
  `en`, `de`, `fr`, `zh`, `zh_TW`, `ja`, `ko`; fall back to `en`. No string is concatenated at runtime from
  translated fragments.

## 4. Latency acceptance

`bench-tutor` must report, on each platform, p50/p95 for:

1. one Intuition decision (policy only),
2. one Coach decision at `sims=32`, `sims=64`, `sims=128`,
3. the per-decision cost of the Godot-side state serialisation alone.

Ship gates: Intuition p95 ≤ 30 ms. Coach `sims=32` p95 ≤ 400 ms. If `sims=128` exceeds 1 s on
the reference laptop CPU, the default Coach budget becomes 64 and the choice is recorded here.

## 5. Snapshot bridge (Track A, blocking)

`LegendCampaign` can only be created from a seed today (`full_unlock`,
`full_unlock_random_roster`). Coach mode needs the **real** position, so the simulator must be
able to export and import it.

Required API (names are the contract):

```rust
impl LegendCampaign {
    pub fn snapshot(&self) -> Vec<u8>;                  // versioned, little-endian
    pub fn restore(bytes: &[u8]) -> Result<Self, SnapshotError>;
}
```

FFI symbols, same versioning discipline as the existing `astrals_v7_*` set:

```text
astrals_v8_legend_snapshot(handle, slot, out, cap) -> usize   # 0 = buffer too small
astrals_v8_legend_restore(bytes, len, workers) -> *mut handle
```

The snapshot must cover everything that affects future decisions: phase, region/encounter,
progress/XP/level, party (jobs, leader, scroll slots and generations, summon lists, equipped
upgrades, rotations), battle units (all 25 fields), board blocked mask, turn and action counters,
and the PCG states of world/reward/battle/party (`RNG.restore` on the Godot side shows the
four-state layout). Godot-side capture uses the documented `RNG.restore`/state getters, not
memory scraping.

Acceptance: snapshot → restore → identical 448-field obs, identical 592-bit mask, identical
`astrals_legend_batch_battle_previews` output, and identical search result with the same
`search_seed` on at least 200 random mid-battle states spanning all 12 encounters.

## 6. File ownership (parallel tracks)

| Track | Owns | Must not touch |
| --- | --- | --- |
| A snapshot | `src/legend/campaign.rs`, `src/legend.rs`, `src/ffi/legend.rs`, `python/astrals.py`, `tests/legend_snapshot.rs` | `python/entity_v2.py`, `python/train_*.py` |
| B onnx | `python/export_tutor_onnx.py`, `python/bench_tutor.py`, `python/test_tutor_onnx.py` | Rust sources |
| C engine | `python/tutor_engine.py`, `python/tutor_contract.py`, `python/test_tutor_engine.py` | Rust sources, Godot files |
| D godot | `mod/` (`project.godot`, `src/AstraTutor.gd`, `src/overlay/*`, `src/i18n/*`, `README.md`) | `python/`, `src/` |

D codes against the JSON contract with a mock backend and must not require C to be finished.

## 7. Non-goals for v1

Online training, PPO, recurrent loops, GPU inference, calibrated win-rate display, non-Legend
rulesets, auto-play, and any write into the game's save or configuration data.

## 5. Model artifacts in use

| Artifact | Source checkpoint | `dev2` | Notes |
|---|---|---|---|
| `dagger148-policy-fp32.onnx` | `dagger-parallel-v1/best.pt` | **142/256 independent** (trainer 148) | Current default. Exported with the branch-free scorer; parity 99.805% greedy, max |logit diff| 1.2e-3, ORT-only replay confirmed. |
| `p2-struct-anneal-100m-policy-fp32.onnx` | `p2-struct-anneal-100m/best.pt` | 135/256 | Kept as the reference the search teacher was built from. |

The student is a 6-layer 256-wide EntityV2 with structured priors and
`preview_dim=10`, so both exports share one inference interface. Swapping the file
under the same name is enough; `tutor_init` re-verifies the graph's inputs and
outputs at load, so a mismatched graph fails at init rather than at a decision.
