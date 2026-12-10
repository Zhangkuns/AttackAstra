# Legend snapshot format (Track A, ABI v8)

Status: frozen at version 1. Owner: Track A.

> **This is not a save-game format.** A snapshot is a transient, in-memory clone
> of one live campaign, used to branch search and to re-encode an observation.
> It must never be written into a save file, a player profile or any persistent
> storage, and it must never be used to restore a player's progress: it carries
> no validation of the game version, no migration path, no player identity and no
> guarantees beyond the lifetime of the process that created it. Persisting
> player state remains the game's own `PlayerRunState` responsibility. Everything here is generated from
the layout constants in `src/legend/campaign/snap.rs`,
`src/legend/{battle,camp}/snap.rs`, `src/legend/battle/summon/snap.rs` and
`src/legend/upgrades/snap.rs`, so the table cannot drift from the code.

## 1. What this unlocks

`LegendCampaign` used to be creatable only from a seed. Coach mode needs the
*real* position, and Intuition mode needs the observation of a real position, so
the simulator now exports and imports its whole decision state:

```rust
impl LegendCampaign {
    pub fn snapshot(&self) -> Vec<u8>;                  // versioned, little-endian
    pub fn try_snapshot(&self) -> Result<Vec<u8>, SnapshotError>;
    pub fn restore(bytes: &[u8]) -> Result<Self, SnapshotError>;
    pub fn snapshot_phase(bytes: &[u8]) -> Option<LegendPhase>;
    pub fn write_packed_mask_msb(&self, out: &mut [u8]);
}
```

FFI, ABI v8 (`src/ffi/snapshot.rs`):

```text
astrals_v8_legend_layout()                                  -> u64
astrals_v8_legend_snapshot_len()                            -> usize
astrals_v8_legend_snapshot(handle, slot, out, cap)          -> usize   # 0 = cap too small
astrals_v8_legend_restore(bytes, len, workers)              -> *mut handle
astrals_v8_legend_restore_into(handle, slot, bytes, len)    -> i32
astrals_v8_legend_obs_from_snapshot(bytes, len, obs, mask)  -> i32     # Intuition path
astrals_v8_legend_unpacked_mask_from_snapshot(bytes, len, mask) -> i32
astrals_v8_legend_slot_count(handle)                        -> usize
astrals_v8_legend_search(handle, count, search_seed, out)   -> i32     # Coach parity
astrals_v8_legend_last_error()                              -> i32
astrals_legend_fork_battles(dest, source, rows, indices, seeds) -> i32
```

`astrals_legend_fork_battles` is the search primitive: it overwrites `rows`
destination slots with clones of `source[indices[i]]` whose *future* RNG is
reseeded from `seeds[i]`. The realized position is identical to the source row,
so a caller gets many futures of one real position without re-decoding a
snapshot per lane. All indices are validated before any slot is written; on
failure the destination is untouched and `last_error` reports `-1`.

Note for batch callers: `observe`, `step` and `astrals_v8_legend_search` all take
the whole batch, so their `count` argument must equal the handle's slot count
(`astrals_v8_legend_slot_count`).

`astrals_v8_legend_snapshot` returns `0` when `cap` is smaller than
`astrals_v8_legend_snapshot_len()`, and `astrals_v8_legend_last_error()` then
reports `-3`. On any rejection the caller's live batch is untouched.

## 2. Buffer layout

A snapshot is **exactly `astrals_v8_legend_snapshot_len()` bytes: 12448** for
version 1. It is:

```
+0     header        24 bytes
+24    campaign      6278 bytes   (seed, phase, progress, draft, battle, party)
+6302  id table      6146 bytes   (u16 count + 192 slots x 32 bytes)
```

Every field is little-endian and sits at a constant offset, so there is no
parsing: a reader either has the full buffer or is rejected.

### 2.1 Header (24 bytes)

| offset | bytes | field | value |
| --- | --- | --- | --- |
| 0 | 8 | magic | `ASTRSNAP` (`u64::from_le_bytes`) |
| 8 | 2 | version | `1` |
| 10 | 2 | obs width | `448` (`LEGEND_FULL_OBS`) |
| 12 | 4 | payload len | `6278`, excluding header and id table |
| 16 | 4 | crc32 | IEEE 802.3 over bytes `[24..]` (payload + id table) |
| 20 | 2 | flags | `0` |
| 22 | 2 | header len | `24` (the header size, not an offset) |

Why each field exists:

* **magic** — a wrong `AStrals` buffer must fail loudly, not mis-parse.
* **version** — the layout is frozen per version; a mismatch is
  `UnsupportedVersion`, never a "best effort" decode.
* **obs width** — a client built against a different `LEGEND_FULL_OBS` cannot
  use the decoded observation, so it fails before reading it.
* **payload len** — proves the buffer is the expected shape; a short buffer
  gives `Truncated`, a long one `TrailingBytes`.
* **crc32** — catches byte corruption. It is a *second* line of defence: every
  section also validates its own tags, indices and cross-field invariants, and a
  CRC-valid but semantically invalid buffer is still rejected (tested).
* **header len** — lets a future version grow the header without moving the
  payload, and catches an offset/size mix-up at `24`.

### 2.2 Identifier table

Ids are stored once and referenced by `u16` index, which keeps the payload fixed
size while allowing arbitrary catalog strings:

* `u16` count at payload offset `6278`.
* 192 slots of 32 bytes, NUL padded, `0xFFFF` means "no id".
* A slot must be valid ASCII catalog text with no trailing garbage after the NUL.
* Restore resolves every id through the camp/upgrade catalogs and rejects
  anything this build does not know (`UnknownId`), so a snapshot cannot inject a
  string that has no behaviour behind it.

## 3. Field map

Offsets are absolute byte offsets in the buffer. `battle.units` is a 41-byte
record repeated 128 times (capacity `UNIT_CAP`; the live count is
`battle.unit_count`), so the per-field rows are shown once as
`battle.units[]` and then the whole array is documented as one row.

Capacity note: a battle can hold well over 31 units. **Living** units are bounded
by the 31 tiles, but a dead non-minion is never reused, so a Lich-boss or Ooze
fight grows the roster as skeletons/slimes keep spawning. The engine's modifier
masks are 128 bits wide and `spawn` guards on `index < 128`, so the format
allocates 128 slots. The largest roster observed in practice is 29
(`deep_battle_unit_rosters_fit_the_format` walks the Lich boss and the spawning
encounters and asserts the bound).

| field | offset | bytes |
| --- | --- | --- |
| `header.magic` | 0 | 8 |
| `header.version` | 8 | 2 |
| `header.obs_width` | 10 | 2 |
| `header.payload_len` | 12 | 4 |
| `header.crc32` | 16 | 4 |
| `header.flags` | 20 | 2 |
| `header.header_len` | 22 | 2 |
| `campaign.seed` | 24 | 8 |
| `campaign.flags` | 32 | 1 |
| `campaign.phase` | 33 | 1 |
| `campaign.encounter_index` | 34 | 2 |
| `campaign.progress.xp` | 36 | 4 |
| `campaign.progress.pending` | 40 | 15 |
| `campaign.draft` | 55 | 7 |
| `campaign.battle_present` | 62 | 1 |
| `campaign.battle` | 63 | 5976 |
| `campaign.party_present` | 6039 | 1 |
| `campaign.party` | 6040 | 262 |
| `battle.scenario_index` | 63 | 2 |
| `battle.blocked` | 65 | 4 |
| `battle.unit_count` | 69 | 1 |
| `battle.units` | 70 | 5248 |
| `battle.rng` | 5318 | 8 |
| `battle.global_rng` | 5326 | 8 |
| `battle.minion_job_present` | 5334 | 1 |
| `battle.minion_job` | 5335 | 1 |
| `battle.minions_per_turn` | 5336 | 1 |
| `battle.turn` | 5337 | 4 |
| `battle.actions` | 5341 | 4 |
| `battle.overkill` | 5345 | 4 |
| `battle.minions_killed` | 5349 | 2 |
| `battle.extra_xp` | 5351 | 4 |
| `battle.last_scroll_id` | 5355 | 2 |
| `battle.last_scroll_code` | 5357 | 2 |
| `battle.pending_skill_scrolls` | 5359 | 2 |
| `battle.pending_skill_power` | 5361 | 4 |
| `battle.equipped_upgrades` | 5365 | 2 |
| `battle.outcome` | 5367 | 1 |
| `battle.enemy_flags` | 5368 | 1 |
| `battle.recent_movers` | 5369 | 12 |
| `battle.turn_start_health` | 5381 | 6 |
| `battle.passives` | 5387 | 2 |
| `battle.summons` | 5389 | 62 |
| `battle.upgrades` | 5451 | 33 |
| `battle.upgrade_event_depth` | 5484 | 1 |
| `battle.upgrade_scrolls` | 5485 | 33 |
| `battle.upgrade_memory` | 5518 | 128 |
| `battle.scroll_inventory` | 5646 | 8 |
| `battle.bomb_damage_bonus` | 5654 | 2 |
| `battle.damage_cause` | 5656 | 3 |
| `battle.party_level` | 5659 | 1 |
| `battle.upgrade_scroll_levels` | 5660 | 17 |
| `battle.upgrade_heal_log` | 5677 | 257 |
| `battle.intercept_piercing` | 5934 | 2 |
| `battle.battle_end_dispatched` | 5936 | 1 |
| `battle.level3_scroll_damage_bonus` | 5937 | 2 |
| `battle.execute_death_responses` | 5939 | 1 |
| `battle.player_template_bonus` | 5940 | 2 |
| `battle.scroll_cast_requests` | 5942 | 17 |
| `battle.engine_modifier_dispatched` | 5959 | 80 |
| `battle.summons.equipped` | 5389 | 24 |
| `battle.summons.equipped_mask` | 5413 | 2 |
| `battle.summons.temporary` | 5415 | 24 |
| `battle.summons.spent` | 5439 | 2 |
| `battle.summons.used_since_reflection` | 5441 | 2 |
| `battle.summons.used_this_turn` | 5443 | 2 |
| `battle.summons.last_skill_tag` | 5445 | 1 |
| `battle.summons.last_skill` | 5446 | 2 |
| `battle.summons.last_skill_actor` | 5448 | 1 |
| `battle.summons.last_skill_code` | 5449 | 2 |
| `battle.upgrades.len` | 5451 | 1 |
| `battle.upgrades.entries` | 5452 | 32 |
| `battle.units[].job` | 70 | 1 |
| `battle.units[].tile` | 71 | 1 |
| `battle.units[].health` | 72 | 2 |
| `battle.units[].max_health` | 74 | 2 |
| `battle.units[].used` | 76 | 1 |
| `battle.units[].revenge` | 77 | 2 |
| `battle.units[].mark` | 79 | 2 |
| `battle.units[].protect` | 81 | 1 |
| `battle.units[].fatigue` | 82 | 1 |
| `battle.units[].curse` | 83 | 1 |
| `battle.units[].poison` | 84 | 1 |
| `battle.units[].confuse` | 85 | 1 |
| `battle.units[].damage_down` | 86 | 2 |
| `battle.units[].activated` | 88 | 1 |
| `battle.units[].rebirth` | 89 | 1 |
| `battle.units[].damage_up` | 90 | 2 |
| `battle.units[].earth_health` | 92 | 2 |
| `battle.units[].health_up` | 94 | 2 |
| `battle.units[].haste` | 96 | 2 |
| `battle.units[].speed_up` | 98 | 2 |
| `battle.units[].lunge` | 100 | 1 |
| `battle.units[].move_range_bonus` | 101 | 2 |
| `battle.units[].ignore_obstacles` | 103 | 1 |
| `battle.units[].skill_damage_1_bonus` | 104 | 2 |
| `battle.units[].skill_damage_2_bonus` | 106 | 2 |
| `battle.units[].summons_repeatable` | 108 | 1 |
| `battle.units[].execute_threshold_bonus` | 109 | 2 |
| `party.jobs` | 6040 | 3 |
| `party.leader` | 6043 | 1 |
| `party.rng` | 6044 | 8 |
| `party.scroll_ids` | 6052 | 8 |
| `party.scroll_slot_generations` | 6060 | 16 |
| `party.hidden` | 6076 | 16 |
| `party.scroll_rotation` | 6092 | 25 |
| `party.upgrade_rotation` | 6117 | 11 |
| `party.summons` | 6128 | 75 |
| `party.summon_codes` | 6203 | 24 |
| `party.summon_unit_mask` | 6227 | 4 |
| `party.equipped` | 6231 | 49 |
| `party.reward` | 6280 | 19 |
| `party.level` | 6299 | 1 |
| `party.drafted_level` | 6300 | 1 |
| `party.flags` | 6301 | 1 |
| `identifier_table` | 6302 | 6146 |

## 4. What is deliberately *not* stored

Only genuinely derived or dead state is omitted, and each omission is recomputed
or proven irrelevant:

| omitted | why it is safe |
| --- | --- |
| `LegendBattle.board` | A `&'static Board` selected by the scenario index; restore looks it up from `battle.scenario_index` and rejects a mismatch with the campaign's own setup. |
| `LegendSetup` regions/enemy ids | A pure function of `campaign.seed` (`LegendSetup::from_seed`). |
| `UpgradeSet.event_mask`, `basic_skill_override` | Folds of the ordered entry list; restored from the entries exactly as `UpgradeSet::from_party` builds them. |
| `LegendUnit::max_health()` | Derived: `max_health + earth_health`; both terms are stored. |
| `Progress::level()` | Derived from `xp` by threshold table. |
| `LegendBatch::pool`, `search_expansions` | Per-process scheduling and telemetry, not decision state. |
| `InlineUnits::spill` | A representation detail; the unit list is stored in order and rebuilt. |

Nothing that affects a future decision is omitted. The parity suite proves this
by re-encoding a restored campaign and requiring a byte-identical buffer.

## 5. Accepted values, rejected buffers

`restore` validates and rejects (never panics, never `unwrap`s a parsed length):

* magic, version, obs width, payload length, header length;
* buffer shorter (`Truncated { need, have }`) or longer (`TrailingBytes`);
* CRC mismatch (`Checksum`);
* unknown tags: campaign phase, `Outcome`, `Job` code, unit tile >= 31,
  `DamageSource` kind, reward kind, presence flags that are not 0/1;
* out-of-range references: id indices, unit indices in the move order/heal log,
  draft champion indices, equipped owners not in the party;
* over-capacity lists: units, queued scrolls, cast requests, heal log, summons,
  equipped upgrades, reward offers;
* cross-field contradictions: two living units on one tile, a battle phase with
  no battle, a draft phase with a battle, a camp phase with no party, a stored
  board that is not the board this seed selects, a party slot holding a champion
  of the wrong role, an equipped upgrade owned by someone outside the party.

## 6. Three legal-mask conventions (the single source of truth)

Three mask shapes exist in this crate and the tutor contract accepts only one of
them. This table is authoritative: if any other document, comment or binding
disagrees with it, this table is right.

| # | producer (exact symbol / function) | bytes | order |
| --- | --- | --- | --- |
| 1 | `LegendCampaign::write_obs_and_mask`; every `observe` FFI (`astrals_v1_legend_observe` … `astrals_v7_*`); `astrals_v8_legend_unpacked_mask_from_snapshot`; `python/astrals.py` (`bool[N,592]`, it never packs) | 592 | **one flag per action**: `mask[a] != 0` |
| 2 | **`astrals_v8_legend_obs_from_snapshot`** — the tutor contract, the archived shards, `python/export_tutor_onnx.py`, Track B's ONNX graph | 74 | **MSB-first packed**: action `a` is legal iff `mask[a >> 3] & (1 << (7 - (a & 7)))`. Equivalently `numpy.packbits(mask)` / `numpy.unpackbits(mask, bitorder="big")` |
| 3 | bulk training writer only (`LegendCampaign::advance_teacher_battles` packed rows) | 74 | **LSB-first packed**: `mask[a >> 3] & (1 << (a & 7))` |

Consequences a client must respect:

* **Coach/Intuition (Track B/C/D) read convention 2.** Unpack with
  `bitorder="big"`; unpacking with `bitorder="little"` silently produces a legal
  set that is wrong for ~73% of recorded actions (measured on 57,142 archived
  rows: MSB-first makes 100% of recorded actions legal, LSB-first only 27.4%).
* Convention 1 is what `Base.Batch.observe()` returns and stays unchanged;
  nothing in this track alters it.
* Convention 3 belongs to the offline bulk writer and must not be reused for the
  tutor path.
* `tests/legend_mask_packing.rs` pins convention 2 twice:
  1. **Internally**: the packed mask must equal convention 1 under MSB unpacking
     for all 592 actions, and must **not** match under LSB unpacking.
  2. **Externally**: `pack_matches_track_b_onnx_anchored_vector` packs Track B's
     hand-authored 16-action vector and compares against their published 74-byte
     hex (`c3c1810000…01`). That vector is anchored to real model behaviour —
     Track B fed it into the shipped
     `p2-struct-anneal-100m-policy-fp32.onnx` and confirmed the graph's
     finite-logit set is exactly those 16 actions. It is a hand-written action
     list, not a live legal set, so it also proves the packer implements the
     contract rather than merely round-tripping a campaign's own mask through
     itself. The vector deliberately straddles every boundary a wrong order would
     blur: 0/1 (top bits of byte 0), 7/8 (byte 0/1 boundary), 71 vs 73 (the last
     byte is not full), and 216/219/220 (the scroll/summon boundary, where a
     swapped order first looks plausible instead of obviously broken).

A later "cleanup" of the bit order therefore fails the suite instead of shipping,
and it fails against an expectation that came from outside this crate.

`LegendCampaign::pack_actions_msb(actions, out)` exists so that external vector
can be checked directly; `write_packed_mask_msb` is a thin wrapper over it.


## 7. Godot capture: getter -> field

Track D fills the numeric core from live game state. Each row names the Godot
source and the snapshot field it lands in. Anything not listed as read from a
getter is derived by the simulator and must be sent as the constant shown.

| snapshot field | Godot source | notes |
| --- | --- | --- |
| `header.*` | — | Written by the Rust encoder; a GDScript writer must copy the exact values from §2.1, in particular `header_len = 24`. |
| `campaign.seed` | `PlayerRunState.run_seed` | The seed the run was created with. |
| `campaign.flags` | — | `1` when the environment drew the roster, `0` for a player draft. |
| `campaign.phase` | `Battle`/`Camp`/`Draft` screen state | `0 battle, 1 camp, 2 victory, 3 defeat, 4 draft` (`LegendPhase::wire_code`). |
| `campaign.encounter_index` | `PlayerRunState.region * 3 + encounter` | Monotone 0..11; the boss is 11. |
| `campaign.progress.xp` | `PlayerRunState.xp` | Raw xp, not level. |
| `campaign.progress.pending` | — | `0` unless a victory result is staged but unclaimed; mid-decision it is always `0`. |
| `campaign.draft` | `Legend` draft screen: the three chosen champion ids | `1` tag, then per role `present u8, champion catalog index u8`. |
| `campaign.battle_present` | — | `1` iff a battle is live. |
| `campaign.party_present` | — | `1` once the roster exists. |
| `battle.scenario_index` | `Battle.map_index` (the scenario index, not the visual map id) | Must equal the setup's scenario for this encounter, or restore rejects. |
| `battle.blocked` | `Battle.blocked_tiles` bitmask | 31 bits, bit `t` = tile `t` blocked. |
| `battle.unit_count` | `Battle.units.size()` | Includes dead units; index 0..2 are the champions. At most 31 can be alive, but the array can be longer because a dead non-minion is never reused. |
| `battle.units[]` capacity | — | 128 records of 41 bytes. Slot `i` is at `70 + 41*i`. |
| `battle.units[].job` | `LegendUnit.job` | Catalog code from `job_code` (§3 of this file); champions 0..11, enemies 12..38, minions 39..46. |
| `battle.units[].tile` | `LegendUnit.tile` | 0..30, the board tile index the simulator uses. |
| `battle.units[].health` | `LegendUnit.health` | Current hp. |
| `battle.units[].max_health` | `LegendUnit.max_health` | Base max hp, before `earth_health`. |
| `battle.units[].used` | `LegendUnit.used` | Has acted this turn. |
| `battle.units[].revenge` | `LegendUnit.revenge` | |
| `battle.units[].mark` | `LegendUnit.mark` | |
| `battle.units[].protect` | `LegendUnit.protect` | |
| `battle.units[].fatigue` | `LegendUnit.fatigue` | |
| `battle.units[].curse` | `LegendUnit.curse` | |
| `battle.units[].poison` | `LegendUnit.poison` | |
| `battle.units[].confuse` | `LegendUnit.confuse` | |
| `battle.units[].damage_down` | `LegendUnit.damage_down` | |
| `battle.units[].activated` | `LegendUnit.activated` | |
| `battle.units[].rebirth` | `LegendUnit.rebirth` | |
| `battle.units[].damage_up` | `LegendUnit.damage_up` | |
| `battle.units[].earth_health` | `LegendUnit.earth_health` | Added to max hp. |
| `battle.units[].health_up` | `LegendUnit.health_up` | |
| `battle.units[].haste` | `LegendUnit.haste` | |
| `battle.units[].speed_up` | `LegendUnit.speed_up` | |
| `battle.units[].lunge` | `LegendUnit.lunge` | |
| `battle.units[].move_range_bonus` | `LegendUnit.move_range_bonus` | Signed. |
| `battle.units[].ignore_obstacles` | `LegendUnit.ignore_obstacles` | |
| `battle.units[].skill_damage_1_bonus` | `LegendUnit.skill_damage_1_bonus` | |
| `battle.units[].skill_damage_2_bonus` | `LegendUnit.skill_damage_2_bonus` | |
| `battle.units[].summons_repeatable` | `LegendUnit.summons_repeatable` | |
| `battle.units[].execute_threshold_bonus` | `LegendUnit.execute_threshold_bonus` | Signed. |
| `battle.rng` | `Battle.battle_rng.state` via `RNG.state` | Raw 64-bit PCG state, **not** the seed. |
| `battle.global_rng` | `Battle.global_rng.state` via `RNG.state` | Raw state. |
| `battle.minion_job_present`, `battle.minion_job` | `Battle.minion_job` | `0`/job code, `present = 0` for the boss biome. |
| `battle.minions_per_turn` | `Battle.minions_per_turn` | |
| `battle.turn` | `Battle.turn` | |
| `battle.actions` | `Battle.actions` | Signed counter used for efficiency xp. |
| `battle.overkill` | `Battle.overkill` | |
| `battle.minions_killed` | `Battle.minions_killed` | |
| `battle.extra_xp` | `Battle.extra_xp` | |
| `battle.last_scroll_id` | `Battle.last_scroll` | Id-table index, `0xFFFF` = none. |
| `battle.last_scroll_code` | `Battle.last_scroll_code` | Catalog code shown in obs field 447. |
| `battle.pending_skill_scrolls`, `battle.pending_skill_power` | `Battle.pending_skill_scrolls` | `(count, power)`; `(0, 1)` between decisions. |
| `battle.equipped_upgrades` | `Battle.equipped_upgrades` | Count of equipped passives. |
| `battle.outcome` | `Battle.outcome` | `0 ongoing, 1 victory, 2 defeat`. |
| `battle.enemy_flags` | — | Derived from the enemy jobs; the encoder sends the live value and restore keeps it. |
| `battle.recent_movers` | `Battle.recent_movers` | Three `(present, unit, slot_present, summon_slot)` groups. |
| `battle.turn_start_health` | `Battle.turn_start_health` | Three `u16`, per champion. |
| `battle.passives` | `Battle.passives` bit set | Folded from the equipped passive ids. |
| `battle.summons.*` | `Battle.summons` slot state | Skill slots, temporary tags, the three used masks, last skill. |
| `battle.upgrades.*` | `Battle.upgrades` entries | Ordered `(owner role, catalog index)` pairs; the event mask is derived. |
| `battle.upgrade_event_depth` | `Battle.upgrade_event_depth` | Recursion guard. |
| `battle.upgrade_scrolls` | `Battle.upgrade_scrolls` | Transient; empty between decisions. |
| `battle.upgrade_memory` | `Battle.upgrade_memory` | 16 `(i32 scratch, u32 turn_flags)`. |
| `battle.scroll_inventory` | `Battle.scroll_inventory` | Id refs, `0xFFFF` = empty slot. |
| `battle.bomb_damage_bonus` | `Battle.bomb_damage_bonus` | |
| `battle.damage_cause` | `Battle.damage_cause` | `u8` kind + `u16` payload (scroll id ref or actor index). |
| `battle.party_level` | `Battle.party_level` | Party level at battle start. |
| `battle.upgrade_scroll_levels` | `Battle.upgrade_scroll_levels` | Transient; empty between decisions. |
| `battle.upgrade_heal_log` | `Battle.upgrade_heal_log` | Transient; empty between decisions. |
| `battle.intercept_piercing` | `Battle.intercept_piercing` | `(present, value)`; present only inside a damage dispatch. |
| `battle.battle_end_dispatched` | `Battle.battle_end_dispatched` | |
| `battle.level3_scroll_damage_bonus` | `Battle.level3_scroll_damage_bonus` | |
| `battle.execute_death_responses` | `Battle.execute_death_responses` | |
| `battle.player_template_bonus` | `Battle.player_template_bonus` | Signed. |
| `battle.scroll_cast_requests` | `Battle.scroll_cast_requests` | Transient; empty between decisions. |
| `battle.engine_modifier_dispatched` | `Battle.engine_modifier_dispatched` | Five `u128` masks. |
| `party.jobs` | `LegendParty.jobs` (three champion ids) | Champion catalog indices, in role order. |
| `party.leader` | `LegendParty.leader` | 0..2. |
| `party.rng` | `LegendParty.rng.state` | Raw PCG state. |
| `party.scroll_ids` | `LegendParty.scrolls` | Id refs, 4 slots. |
| `party.scroll_slot_generations` | `LegendParty.scroll_slot_generations` | Four `u32`; EUREKA chaining depends on them. |
| `party.hidden` | `LegendParty.hidden` | `u128` "already seen" scroll mask. |
| `party.scroll_rotation` | `LegendParty.scroll_rotation` | Five rings `(buf[3], head, len)`. |
| `party.upgrade_rotation` | `LegendParty.upgrade_rotation` | One ring `(buf[9], head, len)`. |
| `party.summons` | `LegendParty.summons` | Per champion `count u8` + id refs, capacity 12. |
| `party.summon_codes` | `LegendParty.summon_codes` | `[3][4] i16`, the obs codes. |
| `party.summon_unit_mask` | `LegendParty.summon_unit_mask` | `u32` of unit indices already owned. |
| `party.equipped` | `LegendParty.equipped` | `count u8` + `(owner champ index, passive index)` pairs. |
| `party.reward` | `LegendParty.reward` | `0` none, `1` scrolls, `2` summons, `3` upgrades, then the offer payload. |
| `party.level` | `LegendParty.level` | Camp level. |
| `party.drafted_level` | `LegendParty.drafted_level` | Last level whose upgrade was taken. |
| `party.flags` | `LegendParty.camp_open/scroll_available/summon_available` | Three low bits. |
| `identifier_table` | — | Written last by the Rust encoder from the ids that were interned. |

A GDScript writer is only ever expected to produce the **numeric core** plus the
identifier table for the ids it knows. The reliable path is still: let the game
send its getter values, let Rust encode (so the header, CRC and table are
correct by construction), and let the client pass the resulting buffer back.

## 8. Reproducing the table

```sh
CARGO_TARGET_DIR=$PWD/target/snapshot-a cargo run --example dump_layout
```

The example prints exactly the table in §3, from the same constants the encoder
uses. `tests/legend_snapshot.rs::every_field_of_the_layout_is_inside_the_buffer`
fails if any row points outside the buffer.
