# Reaching a battle unattended (verification harness, **not** part of the mod)

This directory documents how the Mod's live-hint path was proven in the *running
game*, so the proof can be repeated. It ships nothing; the driver it describes is a
gitignored file under `.local/`.

## What the driver is, and what it is not

`.local/recovered/__tutor_run_driver.gd` — a 176-line autoload that starts a Legend
run through the game's **own** state machine, so a battle can be reached without a
human clicking through the menu.

It is **not part of the mod** and must not be shipped:

* it lives under `.local/` and is gitignored (`.gitignore:1:/.local/`);
* it is not in `mod/project.godot`'s `pack_files`, so it cannot enter
  `astra_tutor.pck`;
* nothing in `mod/` references it.

It is also not a bypass. Every call is a documented method the game already calls
from its own menu code:

| what it calls | who else calls it |
| --- | --- |
| `Player.reset_run_state()` | `GameState_MainMenu._on_game_started` |
| `RNG.restore(seed, world, reward, battle)` | `PlayerRunState.load_persisted_data_dictionary` |
| `PlayerRunState.set_up_graphs_for_difficulty(biomes, unlocked)` | the run builder / difficulty flow |
| `PlayerTeamMember.create_from_job(job)` | `GameState_SelectingTeamMembers._set_team_members` |
| `GameStateMachine.fire(GAME_STARTED)` | `GameState_MainMenu._on_game_started` |

No memory access, no save-file editing, no loader trick. It writes no save.

Why it was needed at all: the mod's poll only produces a hint when a live
`BattleScene` exists, and getting there by synthetic mouse clicks means
reverse-engineering the tutorial flow pixel by pixel — which would have proven the
click script, not the mod.

## The fix that made it work

The driver pins `difficulty_index = 6` (all-unlocked Legend 12) and does **not** pass
`force_first_biome`. That last detail matters: forcing a biome re-rolls the route,
and an earlier version of the driver did exactly that and reported region 0 as
`[23, 24, 25]` instead of the game's own `[17, 22, 13]`, which sent me chasing a
phantom bug for a while. A route built from the seed alone is the game's real route.

## Exact reproduction

```sh
cd /home/zks/Disk/AIAgent/AttackAstra

# 1. Build and deploy the mod next to the Godot binary. TutorBootstrap resolves
#    paths from OS.get_executable_path(), so the install target is the directory
#    that holds the executable, NOT the game project directory.
CARGO_TARGET_DIR=$PWD/mod/native/target bash mod/tools/build_native.sh
bash mod/tools/build_pack.sh
bash mod/tools/install.sh .local/godot --force
cp mod/native/target/release/libastra_tutor_native.so .local/godot/astra_tutor/
cp mod/bootstrap/TutorBootstrap.gd  .local/godot/astra_tutor/bootstrap/
cp target/snapshot-a/release/libastrals_sim.so .local/godot/astra_tutor/
cp .local/mod-tutor/p2-struct-anneal-100m-policy-fp32.onnx \
   .local/godot/astra_tutor/tutor.onnx

# 2. Register the driver alongside the mod's own bootstrap. This is the same
#    documented override.cfg mechanism the mod uses; both autoloads are needed.
cat > .local/recovered/override.cfg <<'CFG'
[autoload]
SteamInit="*res://__astrals_no_steam.gd"
Analytics="*res://__astrals_no_analytics.gd"
AstraTutorBootstrap="*res://astra_tutor/bootstrap/TutorBootstrap.gd"
TutorRunDriver="*res://__tutor_run_driver.gd"
CFG

# 3. Launch on the spare display. Run it detached: the tool shell reaps children.
rm -f ~/.local/share/attack_of_the_astrals/logs/godot.log
DISPLAY=:1 setsid .local/godot/Godot_v4.7-stable_linux.x86_64 \
  --path .local/recovered > /tmp/game.log 2>&1 < /dev/null &

# 4. Advance deployment. The driver reaches FIGHTING_BATTLE with the battle not yet
#    running; three space presses start it. `Confirm` is physical keycode 32.
for i in 1 2 3; do python3 .local/scratch-archive/xinput.py :1 key space; sleep 2; done

# 5. Read the evidence.
grep -E "decision #|drew " ~/.local/share/attack_of_the_astrals/logs/godot.log
```

Expected, from a real run:

```text
[AstraTutor] live battle found; capturing positions
[AstraTutor] decision #1  native  scenario=17 turn=1 units=4 legal=40  top3=[40:0.993, 21:0.007, 43:0.000]  14.3 ms
[AstraTutor] decision #3  native  scenario=17 turn=1 units=6 legal=40  top3=[40:0.996, 21:0.003, 43:0.000]  12.4 ms
[AstraTutor] drew 3 rings, 3 labels
```

Screenshot, if one is wanted (the tools on this box are `xwd` and `ffmpeg`; there is
no `xdotool`, `import` or `scrot`):

```sh
python3 .local/scratch-archive/xinput.py :1 shot /tmp/hint.png
```

`xinput.py` is a ~150-line XTEST wrapper (`libXtst`), also under `.local/`. The
screen is 3840x1200 but the game window is 1920x1080 at (0,0), so crop before
reading pixels.

## Two traps that cost real time

**1. stdout is buffered; the game's own log is not.**
None of the `[AstraTutor]` lines above appear on stdout while the game is running.
They are in:

```text
~/.local/share/attack_of_the_astrals/logs/godot.log
```

Reading `/tmp/game.log` instead makes a working mod look silent. This wasted a long
stretch of the session, and it is the first place to look next time.

**2. A stale deployed pack looks exactly like a broken feature.**
`TutorBootstrap` resolves the mod directory from `OS.get_executable_path()`. With the
binary at `.local/godot/`, the live install is `.local/godot/astra_tutor/` — *not*
`.local/recovered/astra_tutor/`, even when the game is launched with
`--path .local/recovered`. Installing into the project directory produces an
out-of-date pack that still loads the extension and still prints
`[AstraTutor] GDExtension loaded`, so the log looks healthy and the code is old.
`strings .local/godot/astra_tutor/astra_tutor.pck | grep <new symbol>` is the quick
check.

## What this harness does not do

* It cannot reach a battle on a build where the run driver is not declared, which is
  every shipped configuration.
* It does not drive gameplay after deployment: it starts a run and advances the
  deployment, then stops. Deciding actions in a battle is not scripted.
* It proves nothing about Coach. Coach needs a restored handle to search and the
  critic graph; the live path deliberately provides neither.
