# Attack of the Astrals: CPU simulation and RL

Headless Rust reconstruction of selected rules from Steam build `27106769` (game `1.0.11`). The simulator and trainer do not start Steam or Godot, need no display, and do not access your saves. See [validation and coverage](docs/validation.md), the [implementation plan](docs/implementation-plan.md), and the [training design](docs/training.md) before extrapolating results to the campaign.

**Simulator v1 passed acceptance for training experiments on December 7, 2026.**
The training target is all-unlocked Legend 12. `Batch(..., scenario="legend-full")`
runs the 12-encounter battle and camp loop from team draft, with a 448-field
`int16` observation and a 592-action mask (ABI v6). ABI v5 retains a 447-field
layout and create entry point. Its observation equals the first 447 fields of
v6. The fixed campaign matches Godot through 128 battle actions (seed
`70368744178741`, 818 XP, level 6, digest `3110278213`). The arena and Squire
scenarios below are rule-regression fixtures. See [validation and coverage](docs/validation.md#legend-campaign).

`legend-full` preserves the first 288 fields from ABI v4. Fields `288..442`
store five integers per tile in board order (Mark, Revenge, damage increase,
damage reduction, and activation). Field `443` identifies the last skill Time
Loop can copy (`0` for none, positive for a basic skill, negative for a summon).
Fields `444..446` store battle overkill, extra XP, and minion kills. Field `447`
stores the most recent scroll cast this battle as its 1-based
`data/legend-camp-catalog.json` scroll code, or `0` when no scroll was cast.
Fields `288..447` are zero outside battle, so camp, the next battle, and reset
read `0` until that battle casts a scroll. ABI v5 ends at field `446` and has no
last-scroll field. Scroll casts use `216 + scroll_slot`. Summon casts use
`220 + (champion_slot * 4 + summon_slot) * 31 + destination_tile`.

Legend actions: `0..93` battle (`0` ends the turn; `1 + actor * 31 + tile` uses
a basic skill), `94` continues camp, `95..106` draft champions, `107..109` draft
leaders, `110..113` open or skip camp rewards, `114..116` summon picks,
`117..119` upgrade picks, `120..215` scroll replacements
(`120 + (side * 16 + replace) * 3 + discard`), `216..219` scroll casts, and
`220..591` summon casts
(`220 + (champion_slot * 4 + summon_slot) * 31 + destination_tile`).

All 84 catalog scrolls, 78 summons and 12 captains are mapped into the
action/effect dispatch. The camp-upgrade framework in `src/legend/upgrades/`
covers all 216 selectable upgrades (12 x 18; 120 solo / 96 pair): **216
implemented, 0 partial, 0 gap** in `data/legend-upgrade-coverage.json`. Every
ID has an original capture and a Rust assertion. `ANCIENT_CONDUIT` closes with
a slot-1 Gauntlet capture (the leader's signature summon occupies slot 0): the
Tyrant takes the 5 half-health self-damage and the repeat deals 5 to every
Astral. The five former gaps are resolved:
`FOLK_HERO`/`REVISION` are documented best models, `FORGOTTEN_CIPHER` is an
approximation (every power-3 Scroll damage +1; no `is_constant` distinction),
and `PERFECT_BLACK`/`POLYMATH` are capture-backed. Acceptance passed **251 Rust
tests and 7 Python tests**. The coverage status includes the approximations
listed under [Legend upgrade effects](docs/validation.md#legend-upgrade-effects).

P1 is complete: bomb-before-soul ordering asserts **142 XP / level 2 / overkill
5**; the two-battle Templar/Acolyte/Butcher fixture is Acolyte-led, and the new
four-battle seed-46 Bastion/Acolyte/Gladiator fixture uses the Gladiator
(`WARCRY`) leader, enters region 1 in the fourth battle, reaches
57/94/144/192 XP (levels 2/2/2/3), picks `TITANIC_STRENGTH` at the level-2 camp,
and starts the second battle with the Bastion at 14/14 HP instead of 10/10.
The canonical 12-battle campaign remains cross-region and is replayed end to end
(`legend_parity::full_legend_campaign_matches_original_through_final_boss`,
regions 0->3, XP 87->818, level 2->6, digest `3110278213`). See
[validation](docs/validation.md#legend-upgrade-effects) for exact evidence and
limitations.

Three timed acceptance runs on 2026-12-07 (AMD EPYC 9654) measured a median
Godot campaign time of **3.548362 s** against **0.000771683445 s** per Rust
campaign (1,000 campaigns), a **4,600x** ratio using the handoff definition
(median Godot `campaign_seconds` / median Rust `campaign_seconds / campaigns`).
The 256-slot/8-worker Rust bench ran at **832,224 steps/s** and the Python
128-slot/8-worker bench at **384,347 steps/s** with separate observe. Every
fixed-campaign run returned digest `3110278213`, 818 XP, level 6 and 128 battle
actions per campaign. The separate 4-battle growth-trajectory replay measured
**0.086915 ms / 816,893 steps/s**
versus the fixed campaign's step loop at **0.732927 ms / 241,497 steps/s**
(71 vs 177 action steps, with the growth replay covering earlier battles). See
[validation](docs/validation.md#performance) for all samples, the build hash
and method.

```sh
cargo build --release --locked
cargo test --locked
python -m pip install numpy
python -m unittest discover -s python
target/release/astrals batch-bench 128 8 4096
python python/bench_batch.py --slots 128 --scenario fire-waves --separate-observe
```

```python
# Run with PYTHONPATH=python. Install PyTorch separately to train; not needed here.
import numpy as np
from astrals import Batch

seeds = np.arange(128, dtype=np.uint64)
with Batch(seeds, workers=1, scenario="fire-waves") as env:
    obs, mask = env.observe()
    actions = mask.argmax(axis=1).astype(np.int32)
    obs, mask, result = env.step(actions)
    done = (result[:, 1] | result[:, 2]).astype(bool)
    seeds += done.astype(np.uint64) * len(seeds)
    obs, mask = env.reset(seeds, where=done)
```

`obs` carries 20 integer features in `simple-arena`, or 24 in `fire-waves` (two `[tile, hp]` pairs, padded with `[-1, 0]`). `mask` is `[N, 94]`; action `0` ends the turn and `1 + actor * 31 + tile` moves and uses a basic skill. `step` accepts `-1` to skip a slot. Result columns: reward, terminated, truncated, status (`0` success, `1` skipped, `2` illegal, `3` finished). Outputs are borrowed NumPy views: copy before the next call if storing a transition. There is no auto-reset. `ASTRALS_SIM_LIBRARY` overrides the default library path.

`squire-ruins` plays the first Squire encounter on a specified Ruins map, with the same observation and action shapes as `fire-waves`. Pass one zero-based map index per slot, for example `Batch(seeds, workers=8, scenario="squire-ruins", maps=np.arange(len(seeds)) % squire_map_count())`; import `squire_map_count` from `astrals`. Read `env.maps` and `env.tiles` (`[N,31,3]`, x/y/blocked in action order) separately. Selective reset changes only the chosen slots' seeds, not their maps. The existing PPO trainer does not yet consume this terrain input.

`camp-arena` is a two-battle training fixture, not the shipped campaign. Its `[N, 29]` observation adds phase (`0` first battle, `1` draft, `2` second battle, `3` finished), XP, level, equipped upgrade (`0` none, `1` Pathos, `2` Last Rites, `3` Axe Boomerang), and whether encounter two has Fire Wisps. Its `[N, 97]` mask adds upgrade IDs `94`, `95`, and `96` respectively, legal only in the draft when offered. The first win rolls into camp; winning the second battle gives the run reward.

```sh
python python/train_ppo.py --scenario simple-arena
python python/train_ppo.py --scenario fire-waves --architecture attention
python python/train_ppo.py --checkpoint .local/models/fire-waves-ppo.pt --eval-episodes 512
python python/train_ppo.py --scenario camp-arena
python python/train_ppo.py --checkpoint .local/models/camp-arena-ppo.pt --eval-seed 1099511635968
```
