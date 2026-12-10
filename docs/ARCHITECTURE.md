# Architecture

High-level domains and their dependency direction. Module-internal detail belongs in the
code, not here.

## 1. Domains

```text
data/                     catalogs: champions, scrolls, summons, upgrades, biomes
src/                      Rust simulator (shared library + CLI tools)
  legend/                 Legend 12 campaign: draft, camp, battle, upgrades
  ffi/                    C ABI surface consumed by Python and GDScript
  batch.rs                parallel slot runner
  rng.rs                  Godot-compatible PCG32

python/                   Trainer, evaluators, export, tutor engine
  astrals.py              ctypes binding over the shared library
  entity_v2*.py           policy network and fast CUDA paths
  train_legend_ppo.py     online PPO
  train_search_bc.py      offline distillation from search trajectories
  train_legend_opd.py     on-policy distillation, with DAgger teacher execution
  eval_legend_model.py    campaign evaluator (the only source of `eval.json`)
  tutor_*.py              Mod backend: ONNX policy + critic, search, JSON contract
  export_tutor_*.py       PyTorch -> ONNX export for the Mod

mod/                      Godot 4.7 Mod: overlay, i18n, Rust GDExtension
harness/                  Experiment bookkeeping and mechanical checks
tools/                    Oracle probes, coverage generators, one-off utilities
```

## 2. Dependency direction

```text
        data/  (static catalogs, no code dependency)
          |
          v
    src/  (Rust simulator: depends only on data/)
          |
          v  C ABI (ffi/)
    python/  (bindings, training, evaluation)
          |
          +--> mod/native (Rust GDExtension: own crate, own target dir)
          +--> mod/src   (GDScript: talks to the GDExtension only)

    harness/  depends on python/ outputs; nothing depends on harness/
```

Rules:

- **Rust never imports Python.** The FFI is the only crossing.
- **Python never links Rust statically.** It loads `libastrals_sim.so` via ctypes, which
  is why the library path is an environment variable (`ASTRALS_SIM_LIBRARY`).
- **The Mod never runs Python.** It loads an ONNX graph through `ort` in the GDExtension.
- **`harness/` is a consumer.** Training and evaluation must not import it.

## 3. Trust boundaries

| Boundary | Trusted input | Untrusted / must validate |
|---|---|---|
| Godot to simulator | nothing | recovered `.pck` scripts are evidence, not source of truth |
| Python to FFI | observed layout constants | every buffer length; the FFI returns `-1` and sets last_error |
| Archive to trainer | manifest + shard hashes | seed overlap with every preregistered split; chosen/root legality |
| Checkpoint to evaluator | `model_spec` | schema/dtype/ABI check before load |
| Search target to trainer | recorded root distribution | Q magnitudes; the soft target is diluted by the prior |
| ONNX to Mod | runtime shape | declared dim 1 is an inferred symbol, assert at runtime |

Two boundaries have caused real bugs and are worth stating explicitly:

- **Observation encoding exists only in Rust.** `write_full_observation` is the single
  definition of the 448-field layout; GDScript has no encoder.
- **Three mask conventions exist.** 592-byte one-flag-per-action (`observe()`), 74-byte
  MSB-first (tutor contract, archives), 74-byte LSB-first (bulk trainer writer). Mixing
  them silently picks the wrong action for every index >= 8.

## 4. Where state lives

| Kind | Location | Survives |
|---|---|---|
| Code | git | forever |
| Experiment records | `harness/experiments/<id>/` | forever (small, tracked) |
| Weights, data, archives | `.local/offline-training/` | local only, gitignored |
| Build artifacts | `target/`, `mod/build/`, `mod/native/target/` | disposable, never authoritative |

The fourth row is why binaries are never the source of truth: a result records the
commit and the binary sha256, and can be rebuilt from the commit.
