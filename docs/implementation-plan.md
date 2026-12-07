# Headless simulator implementation plan

The only training target is Legend 12 with all playable content unlocked at reset.
The simulator skips account progression, platform integrations, tutorials, menus,
and other difficulties. Arena, camp and Squire cases remain regression fixtures
for shared rules.

Simulator v1 passed acceptance on December 7, 2026. The replay evidence,
performance measurements and remaining coverage are in [validation.md](validation.md).

1. Reconstruct the seeded Legend encounter sequence. The four regional maps,
   boss order, common enemy pools and first enemy roster match 64 seeds from an
   isolated, all-unlocked profile. The original-game traces cover starts at all
   12 encounter positions.
2. Finish the 12-battle campaign rules. Team draft, camp inventory, XP settlement,
   campaign progression and the ABI v6 (448-field observation, 592-action mask)
   are wired into Rust and Python; ABI v5 retains the 447-field layout and create
   entries. The fixed 128-action campaign through the final boss matches the
   original step by step (seed `70368744178741`, 818 XP, level 6, digest
   `3110278213`). All 84 catalog scrolls and 78 summons are mapped into the
   action/effect dispatch, and all 12 captains have camp/opening hooks.
   Additional stepwise replays cover the cross-battle growth traces, the
   copied-summons/inventory edges, and chained-cast last-scroll cases.
3. Add and validate all selectable camp-upgrade effects. The
   framework in `src/legend/upgrades/` loads the authoritative 216-row Godot
   dump (`data/legend-upgrade-catalog-dump.json`, SHA-256
   `cfd555fc3a151f2366c33ccfb122e6623cf7db08fd1cfdfbb6dc23375ee07f1a`) and
   dispatches stat, ability and event responses through per-upgrade state, a
   scroll mirror and mask/cast-synced skill replacement. Coverage is **216
   implemented / 0 partial / 0 gap** in `data/legend-upgrade-coverage.json`
   (every id has an original capture and a Rust test). `ANCIENT_CONDUIT` was
   closed with a slot-1 Gauntlet capture (the leader's signature summon
   occupies slot 0): the Tyrant takes the half-health self-damage 5 and the
   repeat deals 5 to every Astral. The five former gaps are resolved (`FOLK_HERO` and
   `REVISION` as documented best models, `FORGOTTEN_CIPHER` as an
   `is_constant`-less approximation, `PERFECT_BLACK` and `POLYMATH`
   capture-backed). Acceptance passed 251 Rust and 7 Python tests. The
   bomb-before-soul chain asserts 142 XP / level 2 / overkill 5. The two-battle
   Templar/Acolyte/Butcher fixture is Acolyte-led, and the four-battle
   seed-46 Bastion/Acolyte/Gladiator fixture (Gladiator `WARCRY` leader)
   enters region 1 in the fourth battle with XP 57/94/144/192, levels 2/2/2/3, and
   picks `TITANIC_STRENGTH` at the level-2 camp, raising the Bastion to 14/14
   in the second battle. The canonical 12-battle campaign is replayed end to end
   (`legend_parity::full_legend_campaign_matches_original_through_final_boss`,
   regions 0 -> 3, XP 87 -> 818, level 2 -> 6, digest
   `3110278213`). A full 12-battle replay with a distinct roster and targeted
   checks of the documented approximations would extend coverage. See
   [Legend upgrade effects](validation.md#legend-upgrade-effects).
4. Measure equivalent-workload full-campaign throughput against headless Godot
   with the same seed and actions. Completed on the code-frozen build with three
   runs and the digest `3110278213` / 818 XP / level 6 / 128 steps verified
   before timing: median Godot `campaign_seconds` 3.548362 s divided by median
   Rust per-campaign seconds 0.000771683445 s gives **4,600x**, above the
   1,000x target. The 256-slot/8-worker Rust run reached 832,224 steps/s and
   the 128-slot/8-worker Python run 384,347 steps/s with separate observe
   (10,000 batches, 104,516 episodes, 0 wins under the deterministic benchmark
   policy). The separate 4-battle growth-trajectory step loop measured
   0.086915 ms / 816,893 steps/s versus the fixed campaign's 0.732927 ms /
   241,497 steps/s (71 vs 177 action steps; early-game complexity caveat, no
   fixture parse or construction in the timer).
5. Use the accepted environment to train coordinated battle and camp decision
   heads for single-player stochastic search. See [training.md](training.md).
