# Validation and coverage

Simulator v1 passed acceptance on December 7, 2026, for the all-unlocked
Legend 12 training scope. Formatting, Clippy with warnings denied, the release
build, 251 Rust tests and 7 Python tests passed. The final run logs are under
`.local/acceptance/logs/20261207T110947-0800/`,
`.local/acceptance/logs/20261207T111054-0800/` and
`.local/acceptance/logs/20261207T111107-0800/`.

Source: Attack of the Astrals, Steam App ID `3991790`, build `27106769`. The shipped PCK SHA-256 is `abf7ffe06e18bbd7db95d4c66f90392b9ced11b7cae0a5bc602b48b06b1f45e6`. REA package inspection evidence: `ev_c4c444e690969aed946f3c46daf13c29b67f1d9183ade5e3dc428f6e0042460c`. Full evidence, extracted materials, oracle logs and model checkpoints are local under `.local/`. Do not distribute the unpacked game. The original-game oracle uses the recovered rule scripts and matching standalone Godot `4.7.stable.official.5b4e0cb0f`, with isolated user dirs and Steam/analytics disabled.

| Scope | What was compared |
| --- | --- |
| Simple Arena | 840 frames from 32 seeds: legal IDs, canonical movement and swaps, skills, HP, enemy attack and teleport, win/loss, counters. Fixed 31-tile map, Templar/Acolyte/Gladiator and Goblin. |
| Fire Waves | 715 frames from 32 seeds: same map/roster with one original Fire Wisp reinforcement per turn; per-tile spawn ties, swap/damage, decay, attack bonus, legal IDs and result. This is a custom test fixture, not a claim about the default campaign scenario. |
| XP settlement | 160 original output rows across both fixtures, including XP components, one-time claim, and seven level thresholds. Defeat and time limit do not produce a victory token. |
| Upgrade draft | 192 decisions across 32 seeds and levels 2-7: empty-profile, non-tutorial, same roster; offers, rotation, selection, and equipped IDs. UI shuffle order not modeled; actions use IDs. |
| Equipped upgrade effects | 4,211 combat frames: Pathos (634 Simple Arena + 576 Fire Waves), Last Rites (790 + 672), and Axe Boomerang (814 + 725); Conquest is exercised through the fixed campaign. Each fixture equips one upgrade before battle, with 32 seeds per combination. |
| Squire Ruins first encounter | 4,356 frames across 12 explicit maps and 16 seeds (42-57) each. Rust and Python verify original legal actions, action selection (Rust), unit positions/HP/skill use, Fire Wisps, counters, and terminal boundaries. Uses the original first encounter's Goblin spawn pool and Ruins reinforcements. |
| Squire first-region generation | 64 seeds (42-105), fixed ordered biome pool Mountain/Ruins/Harbor, no tutorial override, no unlocked boss indices. First biome and all three original scenario indices match Godot; the 25 Ruins starts select the verified Rust encounter for that map and seed. |
| All-unlocked Legend setup | 64 seeds (42-105), covering all six regular starting biomes. All four regions' scenario indices, boss index order, common enemy pools, and first enemy job selection match. For the fixed Templar/Acolyte/Gladiator team, the first three enemies' creation order, positions and Legend-adjusted HP also match for every seed. |
| Legend replay oracle | Seed 45: one initial frame and 14 transitions through defeat, with legal actions, actor state and upgraded regional minion waves. Two headless captures produced identical rows. Rust replays the original trace for the fixed team. |
| Camp integration | Rust test: first win claims XP, exposes only implemented original draft IDs, then equipping different choices changes the second battle under matching seeds and actions. This checks the composition of verified subsystems; the fixed-campaign row below covers the full loop. |
| Legend fixed campaign | Seed `70368744178741`, Templar/Acolyte/Gladiator and Acolyte leader: 12 battles, 128 battle actions, 818 XP, level 6, digest `3110278213` in both Rust and Godot. |
| Batch | 128 slots with fixed seeds; compare serial to parallel. Squire Ruins mixes all 12 maps, including partial resets that retain each slot's map. Existing tests cover illegal action isolation and serial/parallel agreement across all four camp phases, and the 128-slot `legend-full` serial-vs-8-worker run with selective reset. |

## Legend campaign

`LegendCampaign::full_unlock` starts at team draft and can advance through 12
encounters across four regions. The all-unlocked training ABI is v6: 448
`int16` observation fields and 592 action IDs. Field `447` is the most recent
scroll cast in the current battle, using the 1-based
`data/legend-camp-catalog.json` scroll code (`0` = none); fields `288..447` are
zero outside battle. ABI v5 is retained with a 447-field observation and the
same 592-action space, and its observation equals the first 447 fields of v6
(verified over the 181-step fixed campaign).

The fixed acceptance campaign uses seed `70368744178741`,
Templar/Acolyte/Gladiator and the Acolyte leader. Rust and Godot both complete
12 battles and 128 battle actions, ending at 818 XP, level 6, digest
`3110278213`. Additional stepwise comparisons replay the two-battle growth
traces in `tests/legend-growth-oracle.jsonl`
(Templar/Acolyte/Gladiator taking Axe Boomerang; Bastion/Acolyte/Butcher
reaching level 2 and taking Last Rites, then carrying it into the next battle),
the copied-summons and inventory edges in
`tests/legend-copy-inventory-oracle.jsonl` (copy-of-copy
Rescue → StutterStep → TemporalShunt, free-copy action cost, victory-blow
scroll gain, full-inventory refusal), and the chained-cast last-scroll cases in
`tests/legend-cast-chain-last-scroll-oracle.jsonl` (Inner Fire/Hunt chains and
a Eureka draw whose child INSPIRE, not the parent, ends as field `447`).
Existing scroll, summon, camp, captain and encounter fixtures remain covered;
all 12 encounter starts are replayed for 64 seeds.

### Coverage and remaining checks

- Camp-upgrade effects are **216 implemented / 0 partial / 0 gap** out of 216
  with documented approximations. The fixed campaign exercises five upgrade
  IDs. See [Legend upgrade effects](#legend-upgrade-effects).
- The seed-46 trajectory covers four battles (region 0 -> 1). A full 12-battle
  replay with a distinct roster remains additional coverage.
- Iron Body's wave-2 re-query is a theoretical divergence only; no reachable
  state exercises it.
- Nothingness channel amounts and Mana Rift power were probed and verified
  equivalent to the original in the tested states; this is not a code fix.

The tactical opening fixture replays two first-battle action sequences on seed `4398046511279`. It compares the action masks, positions, HP, skill-use flags, minions and obstacles after each action against the recovered Godot rules.

```sh
bash tools/run-oracle.sh legend-scripted 0 0 4398046511279 15
bash tools/run-oracle.sh legend-scripted 0 0 4398046511279 19,43
cargo test --locked --test legend_parity tactical_opening_branches_match_original
```

The fixed campaign and the additional growth, copy and chain trajectories above
are compared step by step. The training environment follows Legend 12's linear
12-encounter route with seeded variation.

## Legend upgrade effects

### Catalogue and framework

The selectable camp-upgrade catalogue is `data/legend-upgrade-catalog-dump.json`
(SHA-256 `cfd555fc3a151f2366c33ccfb122e6623cf7db08fd1cfdfbb6dc23375ee07f1a`,
216 rows: 12 champions x 18; 120 solo + 96 pair). It is dumped from the original
`.tres` files with:

```sh
flock .local/oracle.lock bash tools/run-oracle.sh legend-upgrade-catalog-dump
```

`data/legend-upgrade-catalog-dump.meta.json` records the same SHA-256, count and
a cross-check against `data/legend-camp-catalog.json` (no missing or extra ids).

`src/legend/upgrades/` implements the framework: one file per 36-id batch (six
files), plus `p0.rs` for the three end-to-end exemplars and `p1.rs` for the
ordering case. It loads the dump into a typed catalogue and dispatches
`BattleStart`, `TurnStart`, `TurnEnd`, `SpellCast`, `SpellGain`,
`SkillExecution`, `Damage`, `Death`, `Heal`, `EnemySpawn`,
`MinionActionAggregate`, `ObstacleDestruction`, `UnitExecution` and `Revival`
to the equipped set. Stat and ability passes apply data-driven
damage/health/modifier/resource templates; every equipped upgrade has persistent
`UpgradeMemory` (scratch plus per-turn flags); a mirrored four-slot scroll
inventory exposes the party's scroll slots to responders; and `basic_skill()`
resolves a replacement skill id for both the legal-action mask and the real
cast, so the two cannot disagree. `MinionActionAggregate` is an end-of-action
living diff, not the original nested event tree.

### P0 end-to-end cases

| Upgrade | Captured result |
| --- | --- |
| `TITANIC_STRENGTH` | Bastion starting max HP 14 when equipped vs 10 in the control; every other unit unchanged. |
| `PEARLESCENT_ARMOR` | TurnStart heal 1 for a champion with Revenge 1-3, and +2 (total 2) at Revenge >= 4; mixed, boundary, no-Revenge and control variants. |
| `SPEAKER_OF_THE_FLAME` | A real camp offer at pinned level 5, then equip; in the next battle the Acolyte skill replacement deals 4 vs 3 to the Unicorn and 1 to the Acolyte itself. Ally-in-line variant: 5 vs 4 to the Unicorn and 1 self; masks and action cost equal the control. |

These are replayed by
`titanic_strength_equip_changes_starting_stats_in_the_next_battle`,
`pearlescent_armor_heals_revenge_champions_at_turn_start`,
`speaker_of_the_flame_camp_equip_replaces_the_acolyte_skill_in_the_next_battle`
and `speaker_of_the_flame_ally_in_line_takes_five_and_self_one`. All three P0
cases are green; the code-frozen suite is 251 tests (215 lib + 1
`legend_cross_region_trajectory` + 24 `legend_parity` + 8 `parity` + 3
`squire_parity`), all passing.

### Coverage

`data/legend-upgrade-coverage.json` merges the six batch fragments. Regenerate
and validate ownership/duplicates/all 216 ids with:

```sh
python3 tools/merge-upgrade-coverage.py
python3 tools/merge-upgrade-coverage.py --check
```

The check exits 0. The `implemented` status covers the behaviors checked by
the original captures and Rust tests and includes the documented approximations
below.

| Status | Rows |
| --- | ---: |
| implemented | 216 |
| partial | 0 |
| gap | 0 |
| total | 216 |

| Batch | Champions | Implemented | Partial | Gap |
| --- | --- | ---: | ---: | ---: |
| `knight_templar_bastion` | Templar, Bastion | 36 | 0 | 0 |
| `knight_bombard_tyrant` | Bombard, Tyrant | 36 | 0 | 0 |
| `mage_acolyte_druid` | Acolyte, Druid | 36 | 0 | 0 |
| `mage_oracle_sorcerer` | Oracle, Sorcerer | 36 | 0 | 0 |
| `rogue_gladiator_architect` | Gladiator, Architect | 36 | 0 | 0 |
| `rogue_butcher_hunter` | Butcher, Hunter | 36 | 0 | 0 |

**`ANCIENT_CONDUIT`** closes with a slot-1 Gauntlet capture. The leader's
signature summon occupies slot 0, so `action 265 = 220 + 1*31 + 14` casts
`SKILL_GAUNTLET` on the Tyrant: the two 1-HP Astrals are executed, the Tyrant
takes the half-health self-damage 5, and the repeat deals 5 to every Astral
(`Death GIANT` overkill 4, `Death GARGOYLE` overkill 1; the control keeps both
at 1 HP). The Rust response repeats the largest direct self-damage (not the
nested Air-Minion blast), then re-checks the outcome. Every one of the 216 ids
now has an original capture plus a Rust test.

The five former `gap` ids are implemented:

- `FOLK_HERO`: documented best model; +1 to HASTE/SPEED resource templates on
  player skills/spells. Capture: RUSH grants HASTE 2 instead of 1.
- `FORGOTTEN_CIPHER`: **approximation** — every power-3 Scroll damage
  application gets +1 because the Rust scroll model has no `is_constant` flag,
  so constant level-3 templates are raised too. Capture: Barrage damage 1 -> 2.
- `PERFECT_BLACK`: capture-backed interceptor piercing; FISSURE deals 2 through
  the Gargoyle's halving with the passive, 1 in the control.
- `POLYMATH`: capture-backed batched `ModifierChange`; copies a buff gained by
  exactly one other champion and ignores a multi-unit batch.
- `REVISION`: documented best model; casts the lowest-level castable party
  scroll (LUNGE consumed) and gains a level-3 replacement (ENFLAME) in the freed
  slot.

Limitations of the upgrade evidence:

- **Pinned levels.** 43 catalogue rows have `level_min` 3 (7 ids) or 5 (36 ids).
  Probe scenarios and `camp_pick.level` select the offer pool directly; the
  level is not earned. This proves the effect, not an organic level-5 camp.
- **Indirect pool observation.** Equip-time spell-pool rewrites are verified
  through the resulting party inventory/cast, not a direct offer-pool row (for
  example `BLACK_MAGIC` MIASMA -> DISTORTION and `ICONOCLAST`
  INTIMIDATE -> INTIMIDATE_2).
- **`BattleStart` flag.** Five upgrades (`BRAND`, `HEAVYWEIGHT`,
  `NIGHT_WATCH`, `SHIELD_TOSS`, `THAW`) need the probe's `battle_start: true`;
  older scenarios leave it off.
- **Aggregate approximation.** Rust's `MinionActionAggregate` is an
  end-of-action living diff, not the original event tree.
- **`FORGOTTEN_CIPHER` approximation.** The `is_constant` distinction is not
  represented, so the implementation is deliberately broader than the original
  and is marked implemented-with-approximation, not exact.
- **`POWER_SURGE` impact count.** Rust uses `SkillExecution.damaged.len()`
  as a proxy. Godot counts all units on the four rays from the target tile,
  including bombs, allies and minions.
- **`DIPLOMACY` and `TRAVELERS_LOG` scroll pools.** The original effects can
  draw from the outside-team scroll pool. The Rust `camp::draw_scroll_for_upgrade`
  helper cannot enforce that pool constraint.

### P1 - minion ordering, canonical campaign, and a different-lineup trajectory

**Bomb before soul.** `content/mechanics/minion_passives.tres` orders the
one-aggregate minion responders bomb < soul < earth < air. Rust resolves bomb
before soul and skips later responders when the battle ends. Captured cases in
`tests/legend-p1-chain-bomb-soul-oracle.jsonl`: baseline order (bomb deals
GIANT -2, then soul deals MANTICORE -2 / GIANT -2 / GARGOYLE -1; overkill 0),
bomb-kills-first (GIANT overkill 1; total overkill 1), control-soul (overkill
1), control-bombs (overkill 4), and victory-race (the 1-HP Soul and four Bombs
die in one Miasma batch; the bomb response kills GARGOYLE, UNICORN with
overkill 3 and COCKATRICE with overkill 1, total overkill 5, victory, then the
soul response is skipped). The corrected capture asserts **142 XP / level 2 /
overkill 5**, and
`victory_race_bomb_before_soul_wins_with_five_overkill` passes.

**Canonical campaign is cross-region.** The fixed 12-battle campaign is
replayed end to end by
`legend_parity::full_legend_campaign_matches_original_through_final_boss`:
regions 0 -> 3, scenario indices `1/23/25`, `4/6/20`, `44/26/19`, `40/43/48`,
XP `87 -> ... -> 818`, level `2 -> 6`, digest `3110278213`.

**Different-lineup trajectory (two battles; committed fixture; replay green).**
Seed `4398046511110`, roster Templar/Acolyte/Butcher, leader Acolyte (index 1).
The seeded run's remaining route is HARBOR `[23,17,13]`, RUINS `[33,14,20]`,
DESERT `[9,44,30]`, BOSS `[49,37,40]`; this fixture plays only region-0
encounters 0 and 1. Battle 0 is region 0 / encounter 0 / scenario 23 (HARBOR):
victory, 61 XP, level 2, actions
`[26,69,42,0,52,81,11,217,0,6,11,68,216,218]`; the capture has 15 frame rows
(legal mask, action, HP/status state), 15 scroll rows and 14 detail-unit rows.
The level-2 camp offers `[ACOLYTE_JOB,LAST_RITES]`,
`[BUTCHER_JOB,TOXIC]`, `[TEMPLAR_JOB,ICONOCLAST]`; it picks `LAST_RITES`
(equipped after camp with `SHIBBOLETH`; scroll slot 0 = `SPELL_LUNGE`; summons
`[[], [SKILL_OPEN_THE_GATE], []]`). Battle 1 is region 0 / encounter 1 /
scenario 17 (HARBOR): victory, +52 XP (113 total), level 2, actions
`[19,43,91,216,0,39,20,6,72,0,83,0,346,78,20,0,25]`; `LAST_RITES` triggers on
actions 6 and 14 (Templar dies to UnitExecution with overkill 5: 4 to SIREN at
1 HP and 4 to OOZE at 5 HP; Butcher dies to Damage with overkill 0: 1 to OOZE
at 0 HP). The capture has 18 frame rows, 18 scroll rows and 17 detail-unit rows.

**Cross-region different-lineup trajectory (committed fixture; replay green).**
Seed `46`, roster Bastion/Acolyte/Gladiator, leader Gladiator (index 2,
`WARCRY`; not the Acolyte). The seeded route is region 0 `1/28/10` and region 1
`21`. The fixture plays four battles: victories at 57, 94, 144 and 192 XP,
levels 2/2/2/3. The third victory clears region 0, so the fourth battle starts
at region 1 / encounter 0 / scenario 21 and `location()` changes from `(0, 2)` to
`(1, 0)`. The level-2 camp offers `[BASTION_JOB,TITANIC_STRENGTH]`,
`[GLADIATOR_JOB,FIST_WRAPS]`, `[ACOLYTE_JOB,CHANT]` and picks
`TITANIC_STRENGTH`. The Bastion then starts the second through fourth battles
at 14/14 HP instead of 10/10 (the `_alter_unit_stats` +4 max-health passive is
applied at unit creation). The action and camp scripts
were searched offline with the Rust `legend_tactical_action` policy and then
replayed in the original; every legal mask, frame state, scroll inventory,
speed-up row, camp offer and pick matches. An independent Godot recapture
matched all 190 compared frame, speed, scroll and progression records. The
fixture is `tests/legend-cross-region-trajectory-oracle.jsonl`, replayed by
`bastion_acolyte_gladiator_cross_region_trajectory_matches_original`. The capture
and recapture are `.local/trajectory/raw/seed46-full.log` and
`.local/trajectory/raw/seed46-full-repeat.log`. The trajectory row records the
capture command.

P1 limitations, stated plainly:

- **The two P1 trajectories have different scope.** The Templar/Acolyte/Butcher
  fixture stays Acolyte-led (index 1) and covers region-0 encounters 0/1; the
  new seed-46 Bastion/Acolyte/Gladiator fixture uses Gladiator (index 2,
  `WARCRY`) and enters region 1 in the fourth battle. A full 12-battle
  different-lineup run remains additional coverage.
- **The seed-46 action script was searched offline.** It was produced with the
  Rust `legend_tactical_action` policy and replayed verbatim in the original;
  it is not a probe-policy improvement. `legend-roster-campaign` itself is
  fixed and validated (seed/indexing bug; `campaign_battle_start` split from
  `shibboleth`), and reproduces the canonical 12-battle run exactly. The
  probe's built-in greedy/impact policy still loses battle 0 for most
  non-Acolyte leaders.
- The committed two-battle fixture is `tests/legend-p1-trajectory-oracle.jsonl`;
  its Rust replay,
  `templar_acolyte_butcher_trajectory_matches_the_two_battle_capture`, passes.
  The committed four-battle fixture is
  `tests/legend-cross-region-trajectory-oracle.jsonl`; its replay,
  `bastion_acolyte_gladiator_cross_region_trajectory_matches_original`, passes.
  `tests/legend-cross-region-oracle.jsonl` remains the compact canonical
  twelve-battle fixture and is not overwritten.

**Branch routes.** Legend 12 is linear: `PlayerGraph` is an ordered node array
with no edges (`.local/recovered/src/player_data/PlayerGraph.gd:9,12-23`), and
the run structure is 3+3+3+3 battles
(`content/difficulties/5/difficulty_5_run_structure.tres`). There are no
reachable route branches. Per-seed variance is four draws: biome order,
per-node scenario, boss encounter index and common enemy pool;
`LegendSetup::from_seed` reproduces those draws. The training environment
follows the fixed 12-encounter route.

## Performance

Measured 2026-12-07 on an AMD EPYC 9654 (`Linux 6.8.0-94-generic`, `rustc
1.96.0`), release build from this tree
(`libastrals_sim.so` SHA-256
`76dc3ea3e72fcd747d0c9c713febc8cc469fa7b082d274c1559ec933688bb50b`).
Godot `4.7.stable.official.5b4e0cb0f` ran headless. Three independent runs;
timers exclude process startup and warmup. The Godot timer is the in-process
campaign timer (`campaign_seconds`); the Rust single-slot timer covers 1,000
campaigns and reports `campaigns` per run. Every run and every pre-timing digest
smoke returned digest `3110278213`, 818 XP, level 6 and 128 steps per campaign,
with no `SCRIPT ERROR`.

| Workload | Configuration | Run 1 | Run 2 | Run 3 | Median |
| --- | --- | ---: | ---: | ---: | ---: |
| Godot full campaign | 1 campaign/run | 3.548362 s | 3.542706 s | 3.584671 s | **3.548362 s** |
| Rust single-slot | 1 slot, 1,000 campaigns | 0.771683445 s | 0.755330546 s | 0.786990961 s | **0.771683445 s** |
| Rust single-slot | per campaign | 0.771683445 ms | 0.755330546 ms | 0.786990961 ms | **0.771683445 ms** |
| Rust single-slot | throughput | 165,871.123 steps/s | 169,462.4 steps/s | 162,645.3 steps/s | **165,871.123 steps/s** |
| Rust parallel | 256 slots, 8 workers, 8,192 campaigns | 1.439601114 s | 1.132771906 s | 1.259968430 s | **1.259968430 s** |
| Rust parallel | throughput | 728,379.542 steps/s | 925,672.675 steps/s | 832,224.026 steps/s | **832,224.026 steps/s** |
| Python `legend-full` | 128 slots, 8 workers, separate observe | 403,123.849 steps/s | 384,346.792 steps/s | 203,433.656 steps/s | **384,346.792 steps/s** |

Ratio, exactly as the handoff defines it:

```text
median Godot campaign_seconds / median Rust (campaign_seconds / campaigns)
= 3.548362 / 0.000771683445
= 4,598.21x  (~4,600x)
```

Rust single-slot throughput is 128 battle actions divided by the median Rust
campaign time (`128 / 0.000771683445` = 165,871 steps/s). The 256-slot/8-worker
run processes 1,048,576 steps over 8,192 campaigns. The Python benchmark runs
10,000 batches and completes 104,516
episodes with 0 wins in every run. The Python win count is not a strength
result: the benchmark uses a deterministic legal-action policy.

### Growth-trajectory throughput

The 4-battle seed-46 trajectory was timed separately from the fixed 12-battle
campaign with a local harness (`.local/acceptance/trajectory_bench.rs`) that
replays the recorded action scripts through `LegendCampaign::step`. The timer
covers only the action loop: campaign construction, draft, fixture reading and
parsing are outside it; 5,000 iterations per sample, three samples, medians:

| Trajectory | Action steps | Wall / trajectory | Steps/s | ns / action |
| --- | ---: | ---: | ---: | ---: |
| Fixed 12-battle campaign | 177 | 0.732927 ms | 241,497 | 4,140.833 |
| Seed-46 4-battle cross-region | 71 | 0.086915 ms | 816,893 | 1,224.151 |

Per-action difference: **-2,905.358 ns/action** (seed-46 is 0.297x the fixed
campaign per action). This is not a like-for-like complexity comparison: the
seed-46 actions are early-game battles with fewer units, while the fixed
campaign includes later battles and the boss. The three per-run samples were
fixed `729237.683 / 732927.369 / 736663.539` ns and cross
`86914.736 / 87718.731 / 86870.633` ns. Action counts exclude the four draft
steps; the fixed count is 128 battle + 49 camp actions, the seed-46 count is 58
battle + 13 camp actions.

For reference, one timed Godot replay of the same seed-46 command took **5.42 s
wall** including process startup (no `SCRIPT ERROR`; it reproduced XP
57/94/144/192). The raw capture logs contain no timing row, so this is a single
process-wall measurement, not an in-engine campaign timer and not directly
comparable to the Rust step loop.

Caveats: the fixed-campaign ratio is a same-trace fixed-campaign comparison,
not a whole-game or training-throughput claim. The upgrade framework adds
per-action work, so the ratio is lower than the pre-upgrade build's figure but
remains far above the 1,000x target. The 100-plus environment concurrency
requirement is exercised at 256 Rust slots and 128 Python slots. Timers omit
startup, warmup and teardown; Godot's cleanup leak diagnostics are outside the
timer.

```sh
# Full acceptance sequence (see .local/acceptance/run-acceptance.sh).
cargo fmt --all -- --check
cargo test --locked
cargo clippy --locked --all-targets -- -D warnings
cargo build --release --locked
/opt/anaconda3/envs/RoboDojo/bin/python -m unittest discover -s python -v
python3 tools/merge-upgrade-coverage.py --check
cargo test --locked --lib legend::upgrades
target/release/astrals legend-campaign-bench 1 1 1  # digest smoke before timing
mapfile -t campaign_args < tests/legend-full-campaign.args
bash tools/run-oracle.sh legend-full-bench "${campaign_args[@]}"
target/release/astrals legend-campaign-bench 1 1 1000
target/release/astrals legend-campaign-bench 256 8 32
/opt/anaconda3/envs/RoboDojo/bin/python python/bench_batch.py \
    --scenario legend-full --slots 128 --workers 8 --separate-observe

# Fixture probes.
bash tools/run-oracle.sh bench 128 42
target/release/astrals bench 128 42
bash tools/run-oracle.sh fire-bench 128 42
target/release/astrals fire-bench 128 42
target/release/astrals fire-replay 32 42 | sed '$d' | diff - tests/fire-waves-traces.jsonl
python3 tools/bench_squire.py
target/release/astrals map-replay 16 42 0
bash tools/run-oracle.sh squire-route
bash tools/run-oracle.sh legend-training
bash tools/run-oracle.sh legend-replay 45
cargo test --locked --test legend_parity
python python/bench_batch.py --slots 128 --scenario squire-ruins --separate-observe
```

The oracle requires the recovered project and the matching standalone Godot under `.local/`; ordinary build, testing and training do not require either. Replay modes: `replay 32 42`, `fire-replay 32 42`, `xp 32 42`, `fire-xp 64 42`, `upgrade-export`, `upgrade-replay 32 42`; full-campaign modes are `legend-full-scripted` and `legend-full-bench` (seed plus the 12 encounter scripts from `tests/legend-full-campaign.args`). Equipped replay: `passive-replay 32 42 pathos` or `fire-passive-replay 32 42 pathos`; substitute `last_rites` or `axe_boomerang` for the other effects. Record `ASTRALS ` JSON rows; warnings about draft-filter fallback are emitted by the original when a preferred pool is empty. See `tools/run-oracle.sh` for optional path overrides.
