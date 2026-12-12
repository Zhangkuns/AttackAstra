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
      --student-fused-norm
      --student-lookahead --student-prefetch --student-async-save --student-pinned-snapshot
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

### Single-GPU BF16 kernels

For a fresh run use `--student-fused-norm` (`7cae688`) with canonical
attention, CUDA graphs and BF16. The flat 16-layer student fuses 31 residual
adds with the next LayerNorm and output cast. Residuals and normalization
statistics stay FP32; the normalized output goes directly to BF16. The first
LayerNorm and final residual plus output norm use ordinary Torch operations.
Do not change the flags on resume.

Group 1, batch 512, same warmup exclusion as above. Evidence in
`harness/experiments/student-kernel-<case>-v1/eval.json`:

| Case | Actual commit | Rows/s | GPU duty | Verdict |
|---|---|---:|---:|---|
| base (cuBLAS preference) | `107ec6e` | 7185.66 | 97.37% | PASS |
| lt (cuBLASLt preference) | `107ec6e` | 6969.74 | 97.69% | FAIL |
| norm | `7cae688` | 7999.41 | 97.29% | PASS |
| gelu | `7cae688` | 7242.10 | 97.55% | TIE |
| both | `7cae688` | 8005.35 | 95.24% | PASS vs base, TIE vs norm |

Leave `--student-fused-gelu` off. It fuses GELU backward with the bias
gradient reduction, not the forward GEMM. Its incremental +0.07% over norm
is inside the 2% tie band. The BLAS comparison tested a preference on the
actual student, not an exhaustive algorithm search or a guarantee that all
linear layers switched implementations.

The `trace` (`107ec6e`) and `trace-norm` (`c901813`) cases profile the sixth
update on a reused graph. Kernel launches fell from 2704 to 2549, summed
kernel time from 67.736 to 60.591 ms, and `copy_kernel` from 3.888 to 1.770 ms.
GEMM was 28.542 then 29.148 ms. These are name-based groups from one step,
not isolated cast costs or throughput measurements.

FP8 is a **future independent experiment**. Preregister the GEMM precision
recipe as the sole variable against this BF16 configuration. Fix the data
order, seed, batch, optimizer and save schedule. Check finite activations and
gradients, per-layer relative gradient errors and legal-action policy KL on
matched batches before a pilot. Require separate throughput and paired greedy
10k verdicts with predefined tolerances before adopting it.

### Continuous training and snapshot latency

Ten pilot groups (975,563 rows, 1,909 updates), including startup and ten
checkpoint writes. Middle excludes the first ten steps and final drain but
includes internal group boundaries. See `harness/experiments/<id>/eval.json`.

| ID | Actual commit | Full rows/s | Full GPU duty | Middle rows/s | Middle GPU duty |
|---|---|---:|---:|---:|---:|
| student-gpu-integrated-v1 | `4f8f55c` | 6555.93 | 90.60% | 6922.99 | 95.55% |
| student-kernel-pipeline-v1 | `c901813` | 7281.20 | 89.47% | 7732.25 | 94.64% |
| student-kernel-pinned-v1 | `c901813` | 7327.89 | 91.01% | 7772.04 | 96.05% |

Norm passed the throughput gate (+11.06%) but missed the original 90% full
GPU duty target. `--student-pinned-snapshot` queues CUDA tensor copies into
page-locked host memory and waits before handing the snapshot to the writer.
Use it for lower blocking latency when host memory allows. The first snapshot
took 485.39 vs 504.68 ms; the median of the next nine fell from 253.35 to
15.58 ms (PASS). This excludes background serialization. The extra +0.64%
full throughput is a TIE within 2%. These runs stopped before selection.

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

## Experimental FP8 protocol

The `--student-fp8` modes change only the four encoder projections per layer
(QKV, output, FFN up and down) and their two backward products on eligible
graph batches. Leave `--student-fused-gelu` off, keep BF16 autocast, fused norm and the same
FP32 parameters, optimizer and evaluation. Eager fallback and tails retain
the ordinary BF16 path. Check `graph_steps` to measure exposure.

Jack Cook, *End-to-End 4-Bit Training* (Zotero MNFP65QE, original X33RP7GZ),
motivates checking transpose consistency and gradient bias separately from
forward error. This is not the article's NVFP4/MXFP8 MoE recipe. With the
bare `--student-fp8` flag one
E4M3 cast and one tensor scale serve both orientations, so transpose does
not regroup blocks or incur a second rounding. Rounding of the upstream
gradient can still introduce bias. Track signed projection of the clipped
gradient difference onto the BF16 gradient, normalized by its squared norm,
per layer. A short probe cannot prove unbiasedness. Block scaling, stochastic
rounding or excluding late layers would each need a separate experiment.

After independent acceptance of the BF16 epoch, use `harness/check_student_fp8.py`
on `student-fp8-numerics-v1` (8 identical 512-row graph replays per arm,
frozen checkpoint). Only after an independent pass, run `harness/run_student.py`
on `student-bf16-control-v1`, then after review on `student-fp8-pilot-v1`.
Use clean checkouts of the same commit with the same shared offline data.
Both train from scratch. Paired intervals quantify cohort variation for
one training seed, not across-training variation. Throughput includes setup
and intermediate saves through the synchronized last update, not evaluation.

### Native MXFP8 (81b34f6)

`--student-fp8 mx` uses E4M3 values and one E8M0 scale per 32 elements along
the reduction dimension. Transposing changes the groups. The backward copies
of activations and weights are re-quantized from the forward quantized values.
LayerNorm writes FP8 values and scales directly; a second kernel reads those
for the transpose. GELU packs both orientations together. Backward packs both
orientations of the upstream gradient from the original gradient and reduces
bias in two stages, with the partial sums emitted during packing.

`--student-fp8 mx-sr` additionally uses stochastic rounding for the backward
copies and both gradient orientations. The local SM120 build uses software
Philox rounding on GPU: PTXAS rejected native `cvt.rs` on that target. The
SM100/103 native path has offline compilation tests only. Frozen checks for
both modes are separate from the full `mx` run, which uses nearest rounding.

For `dagger-student-512x16-mx-e1-v1` compare `train_including_selection_s`
against `dagger-student-512x16-bf16-e1-v1`; the latter does not record time
through the last update in its evaluation. With both sets of artifacts present,
run `PYTHONPATH=python .venv/bin/python harness/experiments/dagger-student-512x16-mx-e1-v1/paired.py`
from the repository root to verify hashes and ordered outcomes and print the
archive evaluation. The paired intervals are descriptive; the preregistered
verdict uses campaign wins only.

### Isolated SM120 cuBLASLt 13.6 (ff8b7c1, 404c358)

From the repository root, install once into a **new** directory. Do not replace
the CUDA libraries in the PyTorch environment or change `LD_LIBRARY_PATH`.

```sh
uv pip install --target .local/mxlt-13.6.0.2 --no-deps --index-url https://pypi.org/simple nvidia-cublas==13.6.0.2
export ASTRA_CUBLASLT13="$PWD/.local/mxlt-13.6.0.2/nvidia/cu13/lib/libcublasLt.so.13"
export ASTRALS_SIM_LIBRARY="$PWD/.local/cargo-target-rollout-v2/release/libastrals_sim.so"
export CUDA_VISIBLE_DEVICES=1 PYTHONPATH=python
.venv/bin/python -m unittest test_student_mx.MXTests.test_lt_layouts
```

The loader defaults to the path above; set the absolute override for other
worktrees or the GPU test. Harness probes pin the Linux library SHA256
`362e239322fd0989f2657db065615262add7e7a3b6f222070be2a05ecc8d586b`;
the runtime API only reports `130600`. The opt-in binding calls single GEMM
directly on the current PyTorch stream, without installing Transformer Engine.
No change to BF16, grouped GEMMs or hardware stochastic rounding.

Use the existing graph + fused norm student preset. For a **new** preregistered
run with `harness/run_student.py`, set `config.student_fp8` to one of these
strings (equivalently `--student-fp8 MODE` on the trainer):

| Mode | Forward / dX / dW | Column scales and values |
|---|---|---|
| `mx-residual` | torch TN / TN / TN | physical transpose, requantize |
| `mx-lt-tn` | Lt 13 TN / TN / TN | physical transpose, requantize |
| `mx-lt` | Lt 13 TN / NN / NT | same physical orientation, requantize |
| `mx-lt-direct` | Lt 13 TN / NN / NT | both directions from unquantized input |

NN/NT avoid a physical transpose, not the second block scaling direction.
The Lt API counters cover eager warmup and capture, not graph replays. The
old `mx` mode uses a different LayerNorm/GELU path. Do not reuse a previous
output directory or resume a checkpoint with a different precision contract.
Use a clean checkout and new output IDs with `harness/check_student_fp8.py`
for frozen checks or `harness/bench_student.py` for short updates; the
`student-mxlt-*-v1` specs show the controls. A speed or frozen check does not
replace a full epoch and independent 10k reload.
