# AstraTutor — AI Decision Tutor overlay for *Attack of the Astrals* 1.0.11

A Godot 4.7 resource-pack mod that draws the tutor's top-3 suggestions directly on
the board: a hero-coloured route, alternate destinations, inline `① 41%` labels,
and a collapsible bottom ribbon. Intuition is **real ONNX inference on
the CPU**, inside a Rust GDExtension, with no Python at runtime.

> [!IMPORTANT]
> **Provenance note.** `target/release/libastrals_sim.so` was rebuilt on
> 2026-12-09 22:29 by an accidental `cargo build` that resolved the repository root
> instead of this crate. Track B's replay evidence, posted before that time, was
> measured against the superseded 2026-12-08 binary. The rebuild turned out
> hash-identical to the accepted `target/snapshot-a/release` artifact
> (`a44180b7…4d0b`), so nothing was lost — but the old file no longer exists, so that
> specific measurement cannot be repeated. `mod/native/Cargo.toml` now declares its
> own `[workspace]` and `tools/build_native.sh` refuses to build if cargo resolves
> anything else.

This directory is **Mod Track D** of `docs/mod-tutor/CONTRACT.md`. It implements
section 3 (overlay + i18n) and the Godot half of section 2 (the native bridge
call sites). The Rust backend runs Coach through the simulator; the original C
stub is a binding test only. See `../docs/mod-tutor/MACOS-BUILD.md` for the T7 test app.

```
mod/
  project.godot              addon-style pack definition; lists what the .pck contains
  astra_tutor.gdextension    GDExtension descriptor (loads the Rust native library)
  bootstrap/TutorBootstrap.gd  the one loose script; mounts the pack at runtime
  native/                    Rust GDExtension: real ONNX policy inference
  src/AstraTutor.gd          autoload: backend resolution, request cycle, overlay lifetime
  src/TutorContract.gd       strict validation of the three contract responses
  src/TutorLabel.gd          action id -> tile/actor/card, action id -> translated label
  src/backend/MockBackend.gd deterministic stand-in used when no extension is present
  src/i18n/TutorLocale.gd    dictionary loader, locale resolution, template filling
  src/i18n/{en,zh}.json      the two string tables
  src/overlay/TutorOverlay.gd   the CanvasLayer; reads the game, never writes it
  src/overlay/TutorMarks.gd     route diamonds + alternate rings (`_draw`)
  src/overlay/TutorLabels.gd    the inline ① 41% labels
  src/overlay/TutorStrip.gd     the compact bottom ribbon
  src/overlay/TutorStyle.gd     visual grammar: rank colours, dashes, alpha, contrast
  src/overlay/TutorGeometry.gd  pure maths for rings/arrows/dash runs/label placement
  src/overlay/TutorActions.gd   F6–F9 as rebindable InputMap actions
  tools/build_pack.sh        build/astra_tutor.pck
  tools/build_native.sh      native/target/release/libastra_tutor_native.so
  tools/install.sh           copy the mod into a game directory
  tools/verify.sh            build both, run both suites, benchmark
  tools/export_pack.gd       PCKPacker driver used by build_pack.sh
  tests/smoke_test.gd        219 headless checks, no native code needed
  tests/native_test.gd       28 headless checks against the real library
  tests/bench_native.gd      measured Intuition latency, gate-checked
```

## 1. How a user loads it

There is no supported way for a resource pack to add an autoload to a running
project on its own. Godot resolves `[autoload]` from the project's own
`project.godot`; a pack mounted later does not merge one in. This was tested, not
assumed:

| Attempt | Result |
| --- | --- |
| `--main-pack mod.pck` where the pack has its own `[autoload]` | Host `project.godot` still wins; the pack's autoload does not run |
| Pack with `override.cfg` inside it | Ignored |
| `.gdextension` placed in the game directory | **Not auto-discovered** in a deployed build; `get_loaded_extensions()` stays empty |
| `--main-pack` where the pack has no `project.godot` | Pack is mounted over `res://` for file lookups; nothing is registered |
| `[autoload]` in `override.cfg` next to the executable | **Works.** The declared node appears; delete the file and it does not |

So the mod is installed as **a two-part thing**, and both parts are documented
Godot features, not workarounds:

1. `override.cfg` next to the game executable, declaring one autoload.
2. That autoload is `bootstrap/TutorBootstrap.gd`, which mounts the pack with
   `ProjectSettings.load_resource_pack()` and instantiates the real autoload from
   inside it.

```sh
# from the repo root, with mod/build/astra_tutor.pck already built
GAME="/path/to/Attack of the Astrals"     # the directory containing the executable
bash mod/tools/install.sh "$GAME"
```

That writes:

```
<game>/override.cfg
    [autoload]
    AstraTutorBootstrap="*res://astra_tutor/bootstrap/TutorBootstrap.gd"

<game>/astra_tutor/astra_tutor.pck
<game>/astra_tutor/astra_tutor.gdextension
<game>/astra_tutor/libastra_tutor.so              # optional; mock works without it
<game>/astra_tutor/bootstrap/TutorBootstrap.gd
```

> [!NOTE]
> `install.sh` writes a **different** `astra_tutor.gdextension` from the one in
> this directory. The dev-tree descriptor points at `res://build/gdextension/...`
> so `tests/native_test.gd` finds the library with no install step; the installed
> one uses bare filenames, which resolve relative to the descriptor's own
> directory. That matters because `GDExtensionManager` is handed an absolute OS
> path once installed, and a `res://` prefix there resolves into the game's data
> pack — where `dlopen` cannot reach it.

Then launch the game normally. `install.sh` refuses to overwrite an
`override.cfg` that belongs to something else unless you pass `--force`, because
that file is shared with every other mod and user setting.

### The limitation, stated plainly

> [!IMPORTANT]
> **This build has no zero-touch loader.** Installing the mod requires writing two
> files into the game directory: `override.cfg`, which declares the bootstrap
> autoload, and the bootstrap script itself. If the target install rejects those
> writes — read-only location, or the publisher shipping a build that ignores
> `override.cfg` — the mod does not load, and there is no sanctioned alternative
> that avoids them. Nothing in this directory attempts to get around that.

Three smaller limitations worth knowing before you file a bug:

* **Only the script half can live inside the `.pck`.** `GDExtensionManager` ends
  up in `dlopen`, which needs a real filesystem path; a library that exists only
  inside a mounted pack fails with `Can't open dynamic library, file not found`.
  So `libastra_tutor.so` ships beside the `.gdextension`, not inside the pack.
* **`--main-pack` replaces, it does not layer, when the pack contains a
  `project.godot`.** That flag is the right tool for running *this* directory's
  test project (`--path mod`), and the wrong tool for injecting into the game.
  `load_resource_pack` from the bootstrap is the layering form.
* **Verified on linux.x86_64 only.** The `.gdextension` lists Windows and macOS
  library names, and the C code is portable, but no Windows or macOS binary was
  built or tested here, and the `install.sh` file layout assumes that platform's
  executable path base.

## 2. Building it

Requires a Godot 4.7 binary and, for the native half, a C compiler.

```sh
# resource pack -> mod/build/astra_tutor.pck  (~107 KB, 15 files)
GODOT=/path/to/godot bash mod/tools/build_pack.sh

# GDExtension -> mod/build/gdextension/libastra_tutor.so  (~21 KB)
bash mod/tools/build_gdextension.sh
```

`--export-pack` is not used. It is an editor-only flag that needs an
`export_presets.cfg` and installed export templates; `PCKPacker` is a documented
runtime API that needs neither, and it lets the same process verify the pack it
just wrote. The trade-off is that `PCKPacker` does not run the import pipeline,
which is fine because this pack ships only `.gd` and `.json` files.

`build_gdextension.sh` regenerates `gdextension_interface.h` from the target
engine on every run (`godot --dump-gdextension-interface`) rather than committing
a copy. A header taken from another 4.x build is how a GDExtension segfaults on a
struct offset.

## 3. Verifying it

Both commands are headless, need no display and no GPU, and print one `PASS`/`FAIL`
line per assertion plus a final `RESULT:`.

```sh
# the overlay, the mock backend, both locales, the validators, the bit order:
godot --headless --path mod --script res://tests/smoke_test.gd
# -> RESULT: PASS  (215 checks)

# the real .so: class registration, all five methods, and the stub refusal:
bash mod/tools/build_gdextension.sh
godot --headless --path mod --script res://tests/native_test.gd
# -> RESULT: PASS  (24 checks)
```

Or both builds plus both suites in one command, which is the one to run before
believing any claim in this file:

```sh
bash mod/tools/verify.sh
# -> ALL CHECKS PASSED
```

`native_test.gd` prints `SKIP` and exits 0 if the extension has not been built, so
it is safe to run on a machine with no C compiler — a skipped run never looks like
a pass.

Measured output on this machine (linux.x86_64, Godot 4.7-stable, no display):

```
$ godot --headless --path mod --script res://tests/smoke_test.gd
AstraTutor smoke test
  godot: 4.7-stable (official)
  project: /home/zks/Disk/AIAgent/AttackAstra/mod/

[locale tables]
  PASS  tables load
  ... 208 more ...
[isolation from the game tree]
  PASS  overlay is parented to the tree root
  PASS  no write to PlayerPreferences.locale
  PASS  overlay does not reparent game nodes (.reparent()

RESULT: PASS  (215 checks)
```

```
$ godot --headless --path mod --script res://tests/native_test.gd
[load]
  PASS  extension loads
  PASS  class registered
  PASS  class is instantiable
  PASS  tutor_policy takes 3 arguments
  PASS  tutor_coach takes 5 arguments
[direct calls]
  PASS  init returns OK
  PASS  snapshot_ok is false in the stub
  PASS  stub policy carries no invented actions
[autoload refuses the stub]
  PASS  autoload picked the native backend
  PASS  stub response is REJECTED, not displayed
  PASS  nothing was published as a decision
[fallback still available]
  PASS  mock path produces a decision

RESULT: PASS  (24 checks)
```

### What the smoke test actually asserts

Not just "it ran". The checks are grouped, and each group is there because a
plausible-looking wrong answer was possible:

| Group | What it pins down |
| --- | --- |
| locale tables | Both tables load, have an **identical key set**, no empty values, and the **placeholder sets match per template** across `en`/`zh` — a dropped `{percent}` in one language fails the run |
| locale resolution | `zh_CN`/`zh-TW`/`ZH` → `zh`; `de` and `""` → `en`; a missing key is visible and recorded, never silently blank |
| contract: policy | Accepts the contract's example; rejects unordered probs, prob outside [0,1], NaN, >3 actions, empty list, unknown top-level or per-action keys, duplicate actions, value outside [-1,1], and any action not in the mask |
| contract: coach | `q: null` is legal **only** with `unsearched: true`; a value plus `unsearched` is contradictory and rejected; `visits`/`q` range-checked; the documented `coach_unavailable` degradation accepted |
| contract: blunder | Severity must agree with the §2.3 thresholds — a 0.18 delta labelled `"none"` is rejected |
| bit order | `pack_bits` reproduces Track B's 74-byte hex **exactly**, byte by byte, from the raw 592-byte per-action form and by pass-through, and rejects a wrong length |
| labels | Every action class maps to its template; `zh` output differs from `en`; all 31 tiles are distinct and in the simulator's order |
| style/geometry | Every rank colour exceeds WCAG relative luminance 0.4, stays clear of red/green, rank 1 solid / rank 2 dashed / rank 3 thin, alpha clamped 0.35–1.0, labels clamped inside the viewport |
| mock backend | Self-labels as mock, ranks descending, probabilities sum to 1, empty-mask output is rejected rather than drawn |
| overlay | 3 rings, **1 arrow (rank 1 only)**, 3 inline labels reading `41%`/`22%`/`14%`, non-overlapping label rects, populated strip, strip hide/show leaves the rings intact |
| hotkeys | F6/F7/F8/F9 installed, re-install creates nothing (never stomps a player binding), rebinding works and **really drives the overlay** through `Input.parse_input_event` |
| isolation | Every node in the overlay's subtree is its own; the overlay is parented to `/root` only; `AstraTutor.gd` never writes `PlayerPreferences.locale`; the overlay script calls no reparenting API |

## 4. The overlay

Contract section 3 in practice.

**Anchoring.** A `CanvasLayer` at layer 100, above the game's HUD. It reads
`BattleScene.context.map_controller.get_world_position(coords)` (map-local),
projects through the board's screen transform and the inverse overlay screen
transform, and draws in its own
canvas. It never parents into the board, never reads a board control's rect, and
never writes a game property — with the overlay freed, the game is unchanged. The
"no foreign writes" test walks the overlay's own subtree and greps the source, so
this is asserted rather than promised in a comment.

The live encoder, names and anchors use the same role-ordered copy of the team,
including dead slots. The game supplies translated job and skill names.

**End-to-end, on a deployed-style build.** The whole install was exercised against
a stand-in game binary: a host with its own `[autoload]` and a `PlayerPreferences`
autoload reporting `locale = "zh"`, packaged into a `.pck`, in a directory where
`install.sh` had placed the mod. Output:

```
[AstraTutor] GDExtension loaded from /tmp/.../astra_tutor/astra_tutor.gdextension
[AstraTutor] mounted /tmp/.../astra_tutor/astra_tutor.pck
[G] overlay present = true
[G] tutor present = true
[G] backend = native
[G] locale  = zh
[G] strip title = 助手
```

That is the native class resolving, the pack mounting, the game's own locale being
honoured, and the Chinese string table rendering — through the documented loading
path, with no editor and no display.

**Visual grammar** (`TutorStyle`, `TutorGeometry`):

* rank 1 frames the actor and every basic-move step in the hero's accent. Follow
  the chevrons to the double-framed stop. The model chooses the destination;
  `Pathing.shift_path_to_tile` supplies the default path, not a manual detour.
  No intermediate cells are inferred for summons or missing paths;
* ranks 2 and 3 mark only their destinations (dashed amber and thin violet);
* each stroke is drawn twice — a near-black halo, then the rank colour — so it
  reads on light *and* dark tiles. The halo is what carries light-tile contrast;
  the bright stroke carries dark-tile contrast;
* rank is also encoded as shape and as a numeral, independently of hue.

The first version of this used `#b98bff` for rank 3 and the test measured L=0.360,
below the bar it was supposed to clear. It is now `#c9a0ff` (L≈0.45). That is the
kind of thing the test is for.

**Inline text** is limited to the badge and the percentage, per the contract. The
badge is `①②③` when the active font can draw them and a plain numeral when it
cannot: the game's Latin face (`ari-w9500`) has no U+2460, its CJK face
(`ChillDuanHeiSong`) does, and the game switches face by locale. `badge_text`
asks the font rather than guessing, so the label never collapses to nothing.
Percentages get a `1e-6` epsilon before `floor` — without it `0.58 * 100.0`
prints `57%`, which the strip test now covers.

**The bottom ribbon** shows named actions and compact metrics, leaving the scroll
slots free. It yields to the game's unit and description panels and returns when
both close, respecting F9. Board marks remain visible. Battle casts (216–219)
use the actual inventory codes and highlight the corresponding scroll button.
The live bridge reports effective movement range, fatigue, haste, confusion,
obstacle traversal and the most recent acting champion. Basic destinations
are also checked against the game's shift path before displaying advice.

**Scroll rewards** use Intuition even in Coach mode. A green frame and a named
label mark the preferred group or Skip, leaving the native description clear.
The next battle retains your mode. This does not cover the separate replacement
dialog, passive upgrades, summons or character draft. Build the pack with the
repository's `data/legend-camp-catalog.json` and update both native libraries
alongside the pack for live movement and conditional scroll support.

For a custom windowed launch size, set `startup_window_size=Vector2i(1600, 900)`
under `[astra_tutor]` in the game's `override.cfg`. The bootstrap applies it once
after the game's presets, centers the window and enables fractional scaling.
Fullscreen, headless and smaller displays skip it. Remove that key to use only
the game's own presets. This option needs the updated loose bootstrap script.

Battles start in Coach. F8 switches between Coach and Intuition; F7 selects
Coach or repeats the current search. During targeting and resolution the route
stays fixed and F7/F8 wait for the player to return to idle (press again then).

Native Coach uses DEEP4X (`1dbdca9`): DEEP4's four boundaries, beam 40 and
12 actions per round, with up to 24 samples and 96,000 simulated steps per
searched decision. The three-ply line can require three searches. `profile`
comes from the loaded simulator; `root_samples` is actual coverage of the
first decision. A step cap can stop the search before all samples complete.
The first row and the line must agree (`f08b7b0`). Percentages remain policy
mass, not search ranking or win probability. With equal sampled win and loss
fractions, Coach prefers higher average Rust settlement XP (Astrals, minions,
overkill, survivors, efficiency and extra XP). A victory does not guarantee
full survival. The tactical Q diagnostic alone cannot reproduce this order.

**Hotkeys.** F6 toggle overlay, F7 coach, F8 cycle mode, F9 toggle strip — as
`InputMap` actions named `astra_tutor_*`, installed only when absent, rebound
through `InputMap`, and checked with `event.is_action_pressed(action)` so a
player's own binding is never stomped and never ignored. The action is prefixed so
it cannot collide with the game's `Confirm`/`Move`/`Cancel` set.

## 5. The native bridge, and what "mock" means

`AstraTutor.gd` resolves a backend in this order, stopping at the first hit:

1. `Engine.has_singleton("AstraTutorNative")`
2. `ClassDB.instantiate("AstraTutorNative")`
3. `Engine.has_singleton("AstraTutor")`

If none resolves, it runs `MockBackend` and **every surface says so**. The mock
picks the lowest three set bits of the legal mask and reports a descending
distribution over exactly those three. It is deterministic and inspectable, not a
plausible-looking fake: nothing downstream may present a mock number as advice.

`gdextension/astra_tutor_stub.c` implements all five contract methods for real —
`tutor_init`, `tutor_policy`, `tutor_coach`, `tutor_blunder`,
`tutor_snapshot_ok` — with **no inference**. `tutor_init` records the path and
thread count and returns `OK`; `tutor_policy` returns an empty action list;
`tutor_coach` returns `coach_unavailable: true`; `tutor_snapshot_ok` returns
`false`. Every payload carries `"stub": true`, and `AstraTutor.gd` treats that flag
as a **refusal to display**. So the binding is genuinely exercised end to end
(class registration, `instantiate`, five methods, real `Dictionary` returns across
the FFI boundary) while stub numbers can never reach the board.

That distinction is the point of the stub: "the binding works" and "the model
works" are different claims, and this directory only makes the first one.

Three raw-ABI facts had to be established by bisection against this exact build,
because getting them wrong crashes the engine rather than raising an error. They
are recorded in the C file next to the code that depends on them:

* `GDExtensionClassMethodInfo.arguments_metadata` must be non-`NULL` whenever
  `argument_count > 0`. A `NULL` there segfaults *inside*
  `classdb_register_extension_class_method`, which reads like a wrong struct layout.
* `GDExtensionInitialization.initialize` and `.deinitialize` must both be set, or
  the engine rejects the library with `Parameter "initialization.initialize" is null`.
* `create_instance` must construct the **parent** builtin (`RefCounted`) and then
  call `object_set_instance` with the extension class name.
  `classdb_construct_object*` returns `NULL` for its own extension classes.

`godot-cpp` is the sanctioned binding and is the right choice for the real
implementation. It is not used here because it is a large submodule plus a SCons
build for what is explicitly a stub, and because the header generated by the target
binary is stronger ABI evidence than a separately versioned binding. Replacing
`astra_tutor_stub.c` with a godot-cpp project should not require touching any
GDScript: the method names, signatures and JSON are the contract.

### Request shape

```gdscript
# 592-byte per-action mask from observe(), or already-packed 74 bytes; both accepted
var result := tutor.request_intuition(obs, raw_mask, preview, labels)
if result["ok"]:
    # result["data"]["actions"] -> [{action, prob, label}, ...]
```

`legal_bits` is normalised by `TutorContract.pack_bits`, which accepts either the
packed 74-byte form or the raw 592-byte per-action form the plain `observe()` FFI
returns. This matters: the two are easy to confuse, and passing the raw form to a
length-insensitive reader picks the wrong action for every index ≥ 8 while the
top-3 still looks plausible. The pack order is MSB-first
(`(bits[a >> 3] >> (7 - (a & 7))) & 1`), pinned by CONTRACT §2 and anchored by a
test vector that was verified against the shipped ONNX graph.

### i18n

`en` and `zh`, keyed off `PlayerPreferences.locale` with
`TranslationServer.get_locale()` and `OS.get_locale()` as fallbacks, resolving to
`en` when the locale is unsupported. `PlayerPreferences` is **read, never
written** — its setter persists to `user://preferences.cfg`, and changing a
player's saved settings is out of scope (CONTRACT §7).

No string is built by concatenating translated fragments. Each visible string is
one whole template from the table, and its `{placeholders}` are filled with
literals — numbers, formatted coordinates, game-data nouns. The smoke test compares
the placeholder set of every template across the two locales, so a translation that
drops a placeholder fails the build instead of silently showing half a sentence.

Locale variants collapse: `zh_CN`, `zh_TW`, `zh-Hans` all resolve to the single
shipped `zh` table. **This means traditional Chinese is served simplified text.**
That is a deliberate v1 limitation, not an oversight — CONTRACT §7 keeps locales
beyond `en`/`zh` out of scope, and claiming to distinguish them without a
traditional table would be worse than saying so here.

## 6. What is not here

Out of scope, and not stubbed to look present:

* No inference in the legacy C stub. Native search requires both the Rust
  GDExtension and the simulator. The policy weights are not tracked here.
* No Windows build, no automatic Steam packaging, no auto-updater, no options UI for
  rebinding hotkeys (the actions are rebindable programmatically and through
  `InputMap`, which is what the contract requires).

## 7. Reading the code

Start with `src/AstraTutor.gd` (backend resolution and the request cycle), then
`src/overlay/TutorOverlay.gd` (`present()` turns a validated response into rings,
an arrow and labels). `src/TutorContract.gd` is the strictness layer: every
validator enforces a rule from CONTRACT §2 and names it in a comment.

The comments are there for the next person who has to change this against a newer
game build. Where a decision was made after something failed — the halo pass, the
epsilon before `floor`, the `#c9a0ff` violet, the three GDExtension ABI facts, the
`override.cfg` mechanism — the comment says what was tried and what happened,
because that is the part a diff cannot tell you.
