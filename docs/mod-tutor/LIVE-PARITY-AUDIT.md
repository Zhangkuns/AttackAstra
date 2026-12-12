# Live Mod vs Legend training contract, 2026-12-12

Target: Steam release `d6816a2`, including its own simulator and ONNX graph.
Checker: `6adfd57`, `harness/audit_mod_live.py`. This is a read-only interface
audit, not an evaluation of playing strength. No game, Mod or simulator fix is
included. References to runtime source below are at `d6816a2`.

## Findings in repair order

1. **P0: the live battle loses the loadout.** `mod/src/capture/TutorCapture.gd:565`
   starts `summon_codes` and `equipped` empty. `mod/src/AstraTutor.gd:920`
   adds scrolls but neither missing array. This applies on every capture,
   including subsequent encounters. The scroll-reward adapter reads real
   inventory separately. Seeing a passive there does not mean Coach has it.
2. **P0: even supplying the arrays cannot fix the bridge.** The documented
   two-byte pair in `src/ffi/live.rs:410` is written and read as overlapping
   little-endian u16s at `26+2*i` and `27+2*i` (`mod/native/src/lib.rs:514`,
   `src/ffi/live.rs:258`). Owner 11 with passive 107 becomes owner 27403;
   the catalog lookup drops it. The next pair can corrupt the previous passive;
   the last pair overlaps the start of the scroll area. The injected test below
   also distinguishes visible summon codes from usable summons.
3. **P0: live search runs without battle abilities and spawn state.** See
   [Search state](#search-state). Repairing only the 448 numbers would still
   leave the masks, previews and simulated transitions wrong.
4. **P1: action availability, status, history and cache are incomplete.**
   Range and fatigue are captured, but the current bridge is not an exact
   action oracle. See both inventories below. A separate same-seed replay also
   diverges without going through the live reconstruction.
5. **P1: post-battle recommendations cover the scroll offer only.** The model
   can score summon and upgrade actions. No such decision reaches it from those
   screens. The game's upgrade button selects a hero and a passive together,
   not two independent choices.

## Observations

Training reference: `python/entity_v2.py:18`, `src/legend/campaign.rs:420`
(`write_full_observation`), `src/legend/battle.rs:309` and `src/legend/camp.rs:885`.
Live reference: `TutorCapture.describe` / `_unit_dictionary`, `AstraTutor._run_context`
and `_poll_reward`, `LiveBuffers::pack`, `src/ffi/live.rs:168`,
`LegendCampaign::from_live` and `set_live_movement`. Half-open slices; a field
being read is not evidence of parity for every possible value.

| Indices | Training meaning | Installed live path |
| --- | --- | --- |
| 0 | Phase | 0 battle; patched to 1 for scroll offer only. No draft (4); victory/defeat (2/3) need no actions. |
| 1:4 | Region, encounter, scenario | Derived from graph and completed count (subtract one at victory), actual scenario catalog index. Not a reconstruction of the full route. |
| 4:6 | XP, level | Run XP, `Progress::new(xp)` level; scroll page replaces level with `level_index+1`. Missing run state falls back to defaults. |
| 6 | Turn | Live battle turn. |
| 7 | Accumulated actions, not remaining actions despite the Python comment | Always 0 in live battle. Full battle counts non-free actions (`battle.rs:2440`). Scroll page reads `result.action_count`. |
| 8:225, offsets 0:3 per tile | 31 x (x, y, blocked) | Board coordinates by scenario; dynamic blocked bit from `move_condition == 1`. |
| 8:225, offsets 3:6 | Job + 1, HP, effective max HP for living occupants | Mapped from unit records; unknown/invalid records can be skipped with diagnostics or cause refusal. Board job IDs differ from party codes. |
| 8:225, offset 6 | Packed flags | Bit 0 used inferred from basic skill `last_turn_used`, not authoritative action consumption. Bits 2 fatigue and 5 confuse restored for first three units only. Bits 1 protect, 3 curse, 4 poison, 6 rebirth, 7 speed-up and 8:15 speed amount missing. Effective range does not restore the flags or expiry. |
| 225:229 | Three champion catalog codes in role order, leader role + 1 | Mapped, including UI-order conversion; not the board job numbering. |
| 229:233 | Four scroll slots | Read in slot order. Unknown spell becomes empty in battle; reward adapter rejects unknown codes. |
| 233:245 | 3 x 4 summon codes, including temporary battle summons | Missing in battle. Scroll page reads permanent equipped skills. |
| 245:259 | Seven (champion code, passive code) pairs | Missing in battle, including leader passive. Scroll page reads equipped inventory directly. |
| 259:267 | Offer kind, owner, six payload entries | Correctly zero in battle. Scroll page builds kind 1 with two groups of up to two spells. No kind 2 (role + 1 and summon codes) or 3 (three champion/passive pairs). |
| 267:270 | Living hero haste | Read; wire capped at 255. |
| 270:273 | Lunge flags | Missing. |
| 273:276 | Living mover history, newest first | Most recent champion only; older movers and underlying summon provenance not reconstructed. |
| 276:288 | 12 summon spent flags | Missing. |
| 288:443 | 31 x (mark, revenge, damage up, damage down, activated) | Only revenge read. |
| 443 | Signed previous skill | Missing. |
| 444:447 | Overkill, extra XP, minions killed | Missing. |
| 447 | Last scroll cast | Missing even when inventory slots reflect consumption. |

Zeros from 267 onward in camp are intentional. `_poll_reward` reuses the live
victory board for 0:225 with patches, while the simulator retains the battle.
Parity across post-victory resets/healing is unverified. The capture signature
must include all newly restored decision state, not just positions and HP.

## Actions

`src/legend/campaign.rs:540,1095` defines legal actions. Inclusive IDs below.
The model accepts `obs` int32 `[B,448]`, `legal_bits` uint8 `[B,74]` (MSB
first) and `preview` int16 `[B,592,10]`. Its outputs include 592 policy logits,
`campaign_logit`, `future_clear`, `battle_logit`. A valid graph cannot select
an action removed from its mask or a page never submitted for scoring.

| IDs | Meaning | Live handling |
| --- | --- | --- |
| 0 | End turn | Included in ongoing battle; no independent check of game end-turn control. |
| 1..93 | Basic/move: 3 roles x 31 destinations | Simulator mask intersected with read-only game path checks. Only removes actions; cannot restore missing ones. Used-state risk after paid summons (`Command_ExecuteSkill.gd:34`, `Skill.gd:86`). |
| 94 | Leave camp / continue | No hub recommendation. |
| 95..106 | Draft champion | No live draft adapter. |
| 107..109 | Pick leader | No live leader adapter. |
| 110..112 | Open scroll, summon, upgrade | No recommendation on which available reward to open. |
| 113 | Skip scroll | Wired on scroll page. |
| 114..116 | Pick summon by offer index | No capture, mask, scoring or frame on summon page. |
| 117..119 | Pick upgrade by offer index | No capture, mask, scoring or frame on upgrade page. Each offer includes its owner and passive. |
| 120..215 | Scroll group, replacement slots, drop new spell | Main page `TutorReward.add_choices` mirrors `camp.rs:940` for groups of size 1 or 2. Frame points to group; no separate follow-up replacement modal adapter. Not all layouts exercised. |
| 216..219 | Cast inventory scroll by slot | Present; simulated predicates, not a direct game check. Missing turn-start HP, skill history or summon state can affect eligibility/effects (`scroll.rs:524`). |
| 220..591 | Cast summon: 12 slots x 31 destinations | No equipped battle slots, so none legal at the live root. This is not a missing label. |

`AstraTutor.gd:658,782` calls `TutorReward.visible_screen` for `_reward_screen`
only. The other controls are separate in the local game source
`BattleState_ViewingVictory.gd:441,557`: `_level_up_screen.upgrade_buttons[i].upgrade`
contains `owner` and `passive_data`; `_summon_reward_screen` has `_reward_unit`,
`_skill_rewards` and `reward_buttons`. Preserve actual button order, convert
summon owner to role, and distinguish hover previews from committed inventory.
Camp uses Intuition by design (`docs/mod-tutor/CONTRACT.md:24`).

## Search state

Normal `LegendBattle::init_party` (`src/legend/battle.rs:566`) builds
`BattlePassives`, `BattleSummons`, `UpgradeSet`, level, scroll cache, stats and
abilities. Repository coverage in `docs/validation.md` lists 216 implemented
upgrade IDs with approximations. This does not establish live coverage.

Live `campaign.rs:305` instead calls `battle.rs:728` (`from_live_parts`),
then separately creates a fresh party. `camp.rs:841` (`set_live_visible`)
updates codes for the observation and actual scroll slots, not a matching set
of equipped objects and summon lists. The constructor's own starting party is
not a restoration of the player's acquisitions. `set_live_movement` restores
the latest mover and some movement state. It does not populate:

- Battle passive bits (including the Inquisition check in `battle/passives.rs:164`),
  upgrade set, event memory, stat and skill bonuses. Already-visible HP or range
  changes may survive numerically, but future triggers do not follow from them.
- Equipped/spent/temporary summon state. `battle/summon.rs:396` enumerates
  equipped and unspent slots; its initial live set is empty.
- Party level beyond 1 in the battle object, initial battle scroll cache,
  turn-start HP, skill provenance, counters and pending effects. Current party
  scroll slots still allow ordinary scroll actions.
- Minion type and spawn rate (description sends absent and 0); later enemy
  waves cannot be inferred from the units currently on the board. RNG is
  initialized from seed, not restored from the current game streams; search
  additionally samples chance deliberately.

`src/ffi/live.rs:375` actually passes `SearchConfig::LIGHT`, despite its
TACTICAL comment. `deep_search.rs:30,129,376` clones the reconstructed state,
simulates actions, and uses a tactical score with a stochastic beam (width 8,
2 samples, 1 boundary, up to 2000 steps and 6 round actions). This is neither
training MCTS nor just a policy call. ONNX provides the reported probability.
`AstraTutor.gd:325,718` filters the mask for reachability, but native Coach
(`mod/native/src/lib.rs:1212`) re-encodes from the description, without that
filter. Returned candidates are checked against the filtered mask and can
trigger policy fallback. Search and policy probabilities inside native Coach
are not constrained by the game's narrower root mask.

Dense previews use the same simulator machinery (`campaign.rs:826,967`):
astral damage/kills, minion damage/kills, hero health/protect deltas, distance,
win, twice resource cost and unspent heroes. All ten columns were compared per
common action. Camp's all-zero previews are expected.

## Evidence

### Copied game and save

Isolated Godot/Xvfb with separate user data, `d6816a2` pack and native files,
seed 1770850182, Harbor 1-1 scenario 10, Templar (leader), Acolyte, Architect.
The driver requested native Coach before each action. Observed sequence:
`60 81 17 0 78 61 20 0 64 7 57 0 16`. No writes to the Steam save.

- Opening: game reports Judgement usable. Matched `legend-full` draft
  `105 95 96 107` has 56 legal actions including 14 Judgement destinations;
  Mod has 42, none for summons. The 14 are simulator targets, not an exhaustive
  test of game hitboxes. All 13 captures have `obs[233:259]` zero and no summon
  actions. At decision 12 the real action count is 9 but `obs[7]` is 0.
- Injecting summon code 76 and pairs `(11,107),(2,1)` directly into the native
  description at opening returns 76 followed by 25 zeros in `233:259`. Mask and
  previews unchanged; top action 60 and 84 root samples unchanged, though the
  policy probability changes. This probes one input, not all search outcomes.
- Scroll reward: `obs[233]=76`, `obs[245:247]=(11,107)` (Inquisition), mask
  `{113,120,168}`. Intuition recommends 168 Second Draft; one frame, zero on
  close. Same inventory, different adapter.
- Driver opened the pending upgrade via the game callback: Acolyte/Immolate,
  Templar/Pearlescent Armor, Architect/Skepticism. Visible, empty result, zero
  frames. Forced summon screen with Tempest Coil, Bloodlust, Earthshaker: also
  visible, empty result, zero frames. The latter was not a natural 1-1 reward.
  No natural purchase-to-next-battle replay for every upgrade was performed.
- Separate ONNX smoke test: 56/56 legal opening logits finite. With phase 1,
  zero previews and synthetic offers at 259, each of `[1,0,3,0,16]` (113,120,168),
  `[2,1,1,2,3]` (114..116) and `[3,0,11,107,1,2,2,1]` (117..119) gives 3/3
  finite legal logits. This tests input support, not ranking accuracy.

Independent trajectory check: step the full simulator from the matched draft
with the above game actions, stopping before the first illegal action. Living
hero HP in role order agrees for decisions 1..4. After first end-turn, game
`[6,7,5]` vs simulator `[8,7,5]`; after action 61, `[6,5,5]` vs `[8,0,5]`
(0 means no living Acolyte). At decision 11, game action 57 is impossible in
the simulator, which offers only `0,216,217,218`. This is not the round-trip
test. Same seed, draft and actions do not prove identical initial hidden state,
enemy decisions or RNG consumption. Cause unresolved; do not attribute this
to a particular passive, fatigue or the Mod alone.

### Controlled simulator projection

Run `6adfd57` against the release library, not a rebuilt shared target:

```sh
ASTRALS_SIM_LIBRARY=/absolute/path/to/releases/d6816a2/libastrals_sim.so \
  .venv/bin/python harness/audit_mod_live.py --wire 1 > /tmp/legend-live-audit.json
sha256sum /tmp/legend-live-audit.json
```

12 seeds (1770850182 and 1..11), varying drafts, 9 scenarios. From each
opening, restore independently and take the first legal action of each class.
This tests state loss through the `ASTRLIVE` v1 wire and v8 FFI. It grants
true used bits, role order, recent actor and effective range from simulator
state. It bypasses Godot capture, native packing and UI filtering. It is not
proof of game legality. Counts are action instances, not unique action IDs.

| Position | Rows | Obs differ | Masks differ | Full legal | Missing summons | Common previews differ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Opening | 12 | 12 | 12 | 678 | 190 | 31 |
| After basic | 12 | 12 | 9 | 476 | 130 | 18 |
| After scroll | 12 | 12 | 12 | 667 | 190 | 50 |
| After summon | 12 | 12 | 1 | 391 | 25 | 37 |
| After end turn | 12 | 12 | 12 | 678 | 188 | 42 |
| Total | 60 | 60 | 46 | 2890 | 723 | 178 |

All 723/723 legal summon instances lost. No extras or other missing actions
in this sample. Shared actions: 60 end turn, 1969 basic, 138 scroll. Of these
2167, 178 previews differ (165 basic, 13 scroll) in 23 positions. No single
cause isolated for those differences. Observation mismatches include first
equipped pair (60), action count (22), previous skill (24), last scroll (12),
overkill (5), minion kills (6). Zero-valued fields can match by coincidence.
`tests/legend_live.rs:247,299` opening constructor checks bypass the actual
wire and GDScript; the 0..216 mask comparison excludes both cast ranges.

## Acceptance for deferred fixes

1. Test byte-level packing with adjacent pairs, maximum capacity and all four
   scroll slots. Verify inventory by role, including leader, committed upgrade,
   temporary summon and spent/refresh transitions across encounters.
2. Restore executable state without applying battle-start effects twice. Require
   exact observation, all 592 mask bits and 10 preview columns for deterministic
   fixtures; verify individual passive triggers, spawns and scroll conditions by
   successor state, not a matching top action. Make unknowns explicit.
3. Compare game legal destinations and castability before search, including
   fatigue, paid summons and status expiration. Trace the first divergent enemy
   turn separately with aligned RNG and pre/post-event HP.
4. Replay each camp modal, full inventory replacement, hub and draft with real
   button order, hover, close/reopen and next-battle checks. Require the selected
   action to correspond to a visible legal control and stale marks to clear.

## SHA-256

Installed release files verified against `.local/proof/d6816a2/SHA256SUMS`;
isolated copies matched. Logs, driver and JSON are local diagnostics under
`.local/upgrades-i6MjJk/`, not bundled game data.

```text
8c5bb656903d6da58be4b01ecd0bb751cdb07ec69d2b1d03e7eca9ad72bd6869  astra_tutor.gdextension
ac5bf821e0ff36a179d1f94c1610360747a62596285b4b68c46ac2f796f121f0  astra_tutor.pck
a22cb3731920f7bac0f9bb50824a05ab54e2987c3eaba563908282c37dbc0728  libastra_tutor_native.so
335b6b80d54fad895cf868f7968a90fd4a64727b5631daa157747cc748c848a6  libastrals_sim.so
1fdd3e0a70c1fdbf35d9c610e904a4ba88805609e3b1750de42a767902019155  tutor.onnx
f85bbc6b15e22416c7d797cd60b63286dd67b9cb13498847056c18520ae55a75  Godot_v4.7-stable_linux.x86_64
1aacefdf0b4afa145d410b2381bbc3db3d978c485fb182c42a2b0b09f91f5310  libonnxruntime.so.1.24.4
d976b412ef1b5969b383f8592561aeaff5ac0a988677491c6e55103b856b83a0  .venv/bin/python
e9986e4888430fe9e1577f760de32b61c6991ece7a05846c20d2115422b20eb0  onnxruntime_pybind11_state.cpython-313-x86_64-linux-gnu.so
f83b91baf6afbae29f27c2182c0d19a062af124c237d75d7911967b5d80546d5  game/__tutor_run_driver.gd (camp probe)
9d81c9b863db6b78bb26368adba3b0039f11a7457d59959de41bf3c950e428c6  audit.log
6bcda91cdd91ee9bcf96ec601f86a6c3c01fe32e6a9e44e193b40d1f4b078bf8  audit-camp.log
80c8024534dce0a2c61b370b581ad7e58351a613de03a89c5dcf7ea05e47ed87  roundtrip.json
```
