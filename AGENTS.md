# AttackAstra Agent Guidelines

## Non-negotiable rules

1. **Every result names a buildable commit.** No commit, no conclusion. Every commit must
   build on its own, verified with a real worktree build — a green tip proves nothing.
2. **Commit as soon as a change is verified**, in the same turn that produced it. Commit
   before launching a long run, so the result names the code that produced it.
3. **One experiment changes one variable**, declared in `harness/experiments/<id>/spec.json`
   before the run. If it changes more, it cannot be attributed.
4. **Conclusions come from `eval.json` only.** Trainer-reported metrics are diagnostics, not
   evidence. Writing a conclusion requires the eval split below.
5. **Never rebuild a shared artifact directory** that other running work depends on. Record
   the sha256 of every binary a result depends on.
6. **Before ending a turn that changed work**, update `harness/progress.txt` and
   `harness/tasks.json`.
7. **Never `git add -A`.** Stage explicit paths and read `git status` before committing.
8. Report negative results with their numbers. A cheerful summary of a failed run is worse
   than no summary.

## Model policy

- **Mod work** (research, planning, design, implementation, review, testing, verification):
  DeepSeek V4.1 Flash (Max), `agy-ext-dsv41flash-max`. Select it for the main session and
  coordinator of any dedicated Mod conversation or `/swarm`, and set it explicitly on every
  Mod worker.
- **Everything else** (simulator, training, evaluation): coordinator stays on Neon unless
  asked or out of quota; task and verification workers use `agy-ext-gpt62sol-high`.

## Commands

```bash
./harness/init.sh                     # env check: GPUs, native lib, deps, smoke test
./harness/check_experiment.py <spec>  # must pass before any training launch
./harness/check_commits.sh <range>    # build every commit in the range in its own worktree
.venv/bin/python -m unittest discover -s python -p 'test_*.py'   # python tests
cargo test --release --offline        # rust tests (use an explicit CARGO_TARGET_DIR)
bash mod/tools/verify.sh              # Mod pack + gdextension + benchmark
```

## Evaluation split

Writing a conclusion, or comparing two runs, requires a read-only verdict:

1. generator produces `harness/experiments/<id>/metrics.jsonl` and `eval.json`
2. `harness/eval_verdict.py <id>` prints the evidence and the criteria
3. an independent read-only subagent returns pass / fail / tie from that evidence only

`tie` is a valid and required verdict. Do not upgrade it to a win in prose.

## Where things live

| Path | Contents |
|---|---|
| `docs/ARCHITECTURE.md` | domain split, dependency direction, trust boundaries |
| `docs/plans/active/` | in-flight plans with their acceptance criteria |
| `docs/plans/completed/` | archived plans, kept with outcomes |
| `docs/incidents/` | one page per failure, each with its lesson |
| `docs/offline-training/` | training design, data contract, experiment log |
| `docs/mod-tutor/` | Mod contract and snapshot format |
| `docs/validation.md` | simulator coverage and parity evidence |
| `harness/tasks.json` | structured task list; single source of truth for scope |
| `harness/progress.txt` | append-only handoff log for the next session |
| `harness/experiments/` | per-experiment spec, start record, metrics, eval |
| `.local/` | gitignored weights, data, archives — never force-add |

## Incident index

- `docs/incidents/2026-12-09-shared-so-overwritten.md` — cargo adopted the root manifest
- `docs/incidents/2026-12-09-unlabelled-architecture.md` — a number without its model
- `docs/incidents/2026-12-10-broken-commit-chain.md` — a declaration in the wrong commit
- `docs/incidents/2026-12-10-inert-variable.md` — a KL guard ate the variable under test
