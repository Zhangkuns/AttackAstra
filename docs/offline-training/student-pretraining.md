# Legend student pretraining

Training code: `3e20144`; campaign migration: `30e0731`. Before launching,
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
      --epochs 2 --mix-shards 4 --minibatch 512 --microbatch 64
      --checkpoint-every 1 --eval-every 1 --seed 0)
for dir in "${inputs[@]}"; do args+=(--train-from "$dir"); done
.venv/bin/python python/train_legend_opd.py "${args[@]}"
```

`--epochs` counts complete passes for the student only. Each epoch shuffles
the files, then shuffles rows within each mixed group without replacement.
The last partial group and minibatch are retained. `--max-shards` selects a
fixed seeded pilot subset once. The two-pass example above plans 134 groups
per pass, 25,210 updates after pass one and 50,425 in total. Adam uses linear
warmup (default 5% of steps, adjustable with `--warmup-updates`) and cosine
decay to 10% of `--lr` across the entire plan.

## Recovery and selection

Resume with the same command plus `--resume`. Keep the same paths, contents,
settings and epoch count. `<out>.last.pt` stores the policy, both critics,
Adam moments and step counters, completed groups, history, best score and
Torch RNG state. The cursor determines the next shuffle and schedule step.
The default writes atomically after each group. A larger checkpoint interval
can require replaying unsaved groups. An interrupted epoch-end evaluation
restarts that evaluation, not the preceding training group.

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
