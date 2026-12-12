# Legend student pretraining

Training code: `3e20144`; campaign migration: `30e0731`; CUDA pipeline: `4f8f55c`. Before launching,
declare the experiment, input inventory, binary hashes and budget in a new
`harness/experiments/<id>/spec.json`, commit and run `harness/check_experiment.py`
on that spec. Do not reuse the archived one-shard smoke spec.

## Fixed corpus

Pass one `--train-from` per completed production shard directory. The six
sims=128 production runs checked on 2026-12-12 span ten directories, 535 V1
files and 12,874,786 rows. Do not glob in probes, tuning runs or live queues.
V1 has search policy targets and stored returns, not new terminal value labels.
The student uses forward KL by default, without PPO or the behavior KL stop.

Example argument layout after preflight (`inputs` is the ordered array of
directories pinned by the run spec):

```bash
args=(--student-512x16 --out "$output/best.pt" --device cuda:0
      --epochs 1 --mix-shards 4 --minibatch 512 --microbatch 512
      --cuda-memory-gib 40 --amp-bf16 --fused-adam --torch-threads 1
      --student-cuda-graph --student-canonical-attention --student-tight-pack
      --student-lookahead --student-prefetch --student-async-save
      --checkpoint-every 1 --eval-every 1 --seed 0)
for dir in "${inputs[@]}"; do args+=(--train-from "$dir"); done
.venv/bin/python python/train_legend_opd.py "${args[@]}"
```

`--epochs` counts complete passes for the student only. Each epoch shuffles
the files, then shuffles rows within each mixed group without replacement.
The last partial group and minibatch are retained. `--max-shards` selects a
fixed seeded pilot subset once. The full corpus plans 134 groups and 25,210
updates in pass one (50,425 total if two passes are declared). Adam uses linear
warmup (default 5% of steps, adjustable with `--warmup-updates`) and cosine
decay to 10% of `--lr` across the entire plan.

## CUDA throughput

Use the flags above for a fresh CUDA/Triton student. `--minibatch` sets the
optimizer batch. `--microbatch` controls physical splitting. Without an explicit
microbatch, BF16 CUDA students with a budget of at least 32 GiB use the smaller
of minibatch and 1024; otherwise the default is 64. For older runs that used
the implicit 64, explicitly restore `--microbatch 64` and omit new flags.

The graph requires equal batch sizes and forward KL. The trainer checks board
coordinates and both legal-action capacities before replay. Noncanonical battle
boards, missing heads, overflows and tails use the ordinary path. Allow room
for both graph and eager allocations. The fused path is not bitwise equivalent
to eager BF16. Lookahead prepares one minibatch before the finite checks, and
prefetch holds up to one additional mixed group in host memory.

Pilot group 1 (117,639 rows), RTX PRO 6000 Blackwell, 10 warmup updates
excluded. Evidence: `harness/experiments/student-gpu-<case>-v1/eval.json`.
GPU duty is sampled every 200 ms; it is not tensor-core occupancy.

| Case | Actual commit | Batch / micro | Rows/s | GPU duty | Peak device MiB |
|---|---|---:|---:|---:|---:|
| m64 | `029b3c7` | 512 / 64 | 855 | 20.25% | 3835 |
| m512 | `029b3c7` | 512 / 512 | 5133 | 82.35% | 13325 |
| graph | `6db2998` | 512 / 512 | 4908 | 97.17% | 22781 |
| canonical | `ad304cf` | 512 / 512 | 5677 | 96.65% | 18491 |
| tight | `ad304cf` | 512 / 512 | 6985 | 95.50% | 12985 |
| lookahead | `4f8f55c` | 512 / 512 | 7167 | 97.50% | 12985 |
| fast512 | `4f8f55c` | 512 / 512 | 7159 | 97.62% | 12985 |
| fast1024 | `4f8f55c` | 1024 / 1024 | 6408 | 98.62% | 42691 |

Matched fast1024 missed the 6985.18 rows/s threshold despite higher duty.
It used a 56 GiB budget, not the example's 40 GiB. Doubling minibatch also
changes the number of Adam updates. These are infrastructure results only.

## Recovery and selection

Resume with the same command plus `--resume`. Keep the same paths, contents,
settings and epoch count. `<out>.last.pt` stores the policy, both critics,
Adam moments and step counters, completed groups, history, best score and
Torch RNG state. The cursor determines the next shuffle and schedule step.
The default writes atomically after each group. A larger checkpoint interval
can require replaying unsaved groups. An interrupted epoch-end evaluation
restarts that evaluation, not the preceding training group.

With `--student-async-save`, a worker serializes one frozen CPU snapshot while
the next group trains. The trainer waits before the next snapshot, evaluation
or exit and propagates write errors. A hard crash can lose an in-flight save;
resume from the last atomically published checkpoint, not the metrics log.

`--eval-every` counts student epochs, with an evaluation on the last epoch
regardless. `<out>` is the best checkpoint by wins, then mean clears. The
ordered cohort is `dagger-ablation-10k-heldout-v1`, seeds 85000000000000
through 85000000009999 inclusive. Model selection uses random rosters, greedy
actions, zero search, 512 decisions and 128 battle actions. Search and teacher
comparisons use the same seeds but separate policies. For standalone greedy
evaluation, use `python/eval_legend_model.py --checkpoint <out>` without a
registry or split. The old 256-game `dev2` and `final` evaluations are retired.
Historic collection registries stay byte-identical for shard hash validation.

This is a **selection cohort**, not an untouched test set. Small diagnostics
in legacy tools are not comparable. Trainer logs are not verdicts: comparisons
still require the harness `eval.json` and independent review.
