"""Run from a clean checkout with PYTHONPATH=python. Use --check to verify inputs only."""
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

import torch
from torch.optim.optimizer import register_optimizer_step_post_hook

import train_legend_opd as opd
from legend_cohort import COHORT, cohort_seeds


LT_MODES = ('mx-lt', 'mx-lt-tn', 'mx-lt-direct', 'mx-lt-packed', 'mx-lt-dx-gelu')
LT_BINARY = 'libcublasLt.so.13'
PARAMETERS = {512: 59_390_826, 1024: 236_182_714}


def model_metadata(policy, saved, spec):
    # Match bench_student's PPOPolicy count, including the two trained critics.
    width = policy.backbone.d_model
    model = opd.PPOPolicy(policy, dual_critic=True, battle_critic_state=saved['ppo_battle_critic'],
                          outside_critic_state=saved['ppo_outside_critic'])
    parameters = sum(p.numel() for p in model.parameters())
    if width != spec['config'].get('student_width', 512) or parameters != PARAMETERS.get(width):
        raise SystemExit(f'unexpected student width or parameter count: {width}, {parameters}')
    return dict(student_width=width, parameters=parameters,
                policy_parameters=sum(p.numel() for p in policy.parameters()))


def graph_steps(history, plan, minibatch):
    # Tail batches are eager, and even full batches can be ineligible for replay.
    counts = [r.get('graph_steps', 0) for r in history if r['event'] == 'update']
    if len(counts) != len(plan) or any(type(n) is not int or not 0 <= n <= g.rows // minibatch
                                      for n, g in zip(counts, plan, strict=True)):
        raise SystemExit('invalid graph replay history')
    return sum(counts)


def digest(path):
    with Path(path).open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def write(path, data):
    with path.open('x') as f:
        print(json.dumps(data, indent=2, allow_nan=False), file=f)


def paired_control(exp, spec, commit, expected, hashes):
    path = exp.parent / spec['paired_control'] / 'spec.json'
    control_spec = json.loads(path.read_text())
    out = Path(control_spec['output'])
    control = json.loads((out / 'eval.json').read_text())
    mode = spec['config'].get('student_fp8')
    if mode in LT_MODES:
        width = spec['config'].get('student_width', 512)
        if (spec.get('lt_suite') is not True or control_spec.get('lt_suite') is not True
                or width not in PARAMETERS or control.get('student_width') != width
                or control.get('parameters') != PARAMETERS[width] or not hashes.get(LT_BINARY)
                or control.get('student_fp8', False) is not False
                or control.get('lt_api_calls') != dict(TN=0, NN=0, NT=0)
                or not 0 < control.get('graph_steps', 0) <= expected['steps']):
            raise SystemExit('invalid matched BF16 control')
    elif mode is not True or spec['config'].get('student_width') == 1024:
        raise SystemExit('unsupported paired precision')
    if (Path(spec['baseline_spec']).resolve() != path.resolve()
            or control_spec['config'].get('student_fp8', False) is not False
            or spec['config'] != dict(control_spec['config'], student_fp8=mode)
            or control['commit'] != commit or control['cohort'] != COHORT or control['plan'] != expected
            or not control['greedy'] or control['search_expansions'] or control['episodes'] != 10000
            or control['first_battle_wins'] < 5000 or control['gpu'] != spec['physical_gpu']
            or any(control['sha256'].get(key) != val for key, val in hashes.items())
            or digest(out / 'rows.jsonl') != control['sha256']['rows']):
        raise SystemExit('control mismatch')
    ref = [json.loads(line) for line in (out / 'rows.jsonl').read_text().splitlines()]
    if ([r['seed'] for r in ref] != cohort_seeds()
            or sum(r['result'] == 'victory' for r in ref) != control['wins']
            or sum(r['cleared'] >= 1 for r in ref) != control['first_battle_wins']):
        raise SystemExit('unpaired or inconsistent control rows')
    return control, ref


def paired_metrics(summary, rows, control, ref, limits):
    if summary['graph_steps'] != control['graph_steps'] or summary['graph_steps'] <= 0:
        raise SystemExit('unmatched or inactive graph path')
    if (summary.get('student_fp8') in LT_MODES or 'lt_api_calls' in control
            or 1024 in (summary.get('student_width'), control.get('student_width'))):
        width = control.get('student_width')
        if (width not in PARAMETERS or any(r.get('student_width') != width or r.get('parameters') != PARAMETERS[width]
                for r in (summary, control))
                or summary.get('student_fp8') not in LT_MODES
                or summary.get('lt_api_calls', {}).get('TN', 0) <= 0
                or control.get('lt_api_calls') != dict(TN=0, NN=0, NT=0)
                or summary['sha256'].get(LT_BINARY) != control['sha256'].get(LT_BINARY)
                or not summary['sha256'].get(LT_BINARY)):
            raise SystemExit('unmatched student or Lt path')
    ratio = summary['rows_s'] / control['rows_s']
    result = dict(throughput_ratio=ratio, control_rows_sha256=control['sha256']['rows'],
                  control_rows_s=control['rows_s'])
    if 'parameters' in control:
        result.update(control_parameters=control['parameters'])
    passed, failed = ratio >= limits['pass_ratio'], ratio < limits['fail_ratio']
    for key, success in [('wins', lambda r: r['result'] == 'victory'), ('first_battle', lambda r: r['cleared'] >= 1)]:
        diffs = [int(success(a)) - int(success(b)) for a, b in zip(rows, ref, strict=True)]
        delta, n = sum(diffs), len(diffs)
        # Approximate paired 95% interval in counts, conditioned on this training seed.
        discordant = sum(abs(x) for x in diffs)
        radius = 1.96 * math.sqrt((n * discordant - delta ** 2) / (n - 1))
        result[key + '_delta'] = delta
        result[key + '_discordant'] = discordant
        result[key + '_delta_95'] = [delta - radius, delta + radius]
        passed &= delta - radius >= limits[key + '_floor']
        failed |= delta + radius < limits[key + '_floor']
    return dict(result, trial_score=-1 if failed else int(passed))


def main(exp=Path(__file__).resolve().parent):
    spec = json.loads((exp / 'spec.json').read_text())
    out = Path(spec['output'])
    best = out / 'student.pt'
    dirs = [Path(spec['root']) / s for s in spec['sources']]
    argv = ['--out', str(best)]
    for folder in dirs:
        argv.extend(['--train-from', str(folder)])
    for name, value in spec['config'].items():
        if name == 'student_fp8' and value is False:
            continue
        argv.append('--' + name.replace('_', '-'))
        if value is not True:
            argv.append(str(value))
    args = opd.parse_args(argv)
    if args.student_continuous and ('paired_control' in spec or not spec.get('cpu_eval')):
        raise SystemExit('continuous training requires an independent CPU evaluation queue')
    registry = digest(args.preregistration)
    manifests = [(str(p), digest(p / 'manifest.json')) for p in dirs]
    ready = opd.ShardQueue(dirs, False, registry_digest=registry).scan()
    plan, inventory = opd.student_plan([p for p, _ in ready], args)
    hashes = dict(python=digest(sys.executable), simulator=digest(os.environ['ASTRALS_SIM_LIBRARY']),
                  registry=registry, manifests=hashlib.sha256(json.dumps(manifests).encode()).hexdigest(),
                  selected_inventory=inventory)
    expected = dict(rows=sum(g.rows for g in plan), groups=len(plan), steps=plan[-1].steps_after)
    if hashes != spec['sha256'] or expected != spec['expected'] or COHORT != spec['cohort']:
        raise SystemExit(f'input mismatch: {hashes} {expected}')
    if 'expected_shards' in spec and len({p for g in plan for p in g.paths}) != spec['expected_shards']:
        raise SystemExit('unexpected shard count')
    libs = Path(torch.__file__).parent / 'lib'
    packages = libs.parents[1]
    for binary in (libs / 'libtorch_cuda.so', libs / 'libtorch_cpu.so',
                   packages / 'nvidia/cublas/lib/libcublas.so.12', packages / 'nvidia/cublas/lib/libcublasLt.so.12',
                   packages / 'triton/_C/libtriton.so', packages / 'triton/backends/nvidia/bin/ptxas-blackwell',
                   Path(shutil.which('nvidia-smi'))):
        hashes[binary.name] = digest(binary)
    lt = {}
    if spec['config'].get('student_width') == 1024 and spec.get('lt_suite') is not True:
        raise SystemExit('236M trial requires lt_suite')
    if spec.get('lt_suite') or args.student_fp8 in LT_MODES:
        from bench_student import lt_calls, lt_metadata
        lt = lt_metadata(hashes)
    print('inputs verified', expected, flush=True)
    if sys.argv[1:] == ['--check']:
        return
    if sys.argv[1:] or os.environ['CUDA_VISIBLE_DEVICES'] != str(spec['physical_gpu']):
        raise SystemExit('unexpected arguments or GPU')
    subprocess.run(['./harness/check_experiment.py', str(exp)], check=True)
    if torch.cuda.mem_get_info()[0] < spec['gpu_memory_gib'] * 2**30:
        raise SystemExit('insufficient free memory on selected GPU')
    commit = opd.git_commit()
    if 'paired_control' in spec:
        control, ref = paired_control(exp, spec, commit, expected, hashes)
    out.mkdir(parents=True, exist_ok=False)
    start = dict(commit=commit, code_commit=spec['commit'], dirty=False, preflight='PASS',
                 utc=datetime.now(timezone.utc).isoformat(), pid=os.getpid(), gpu=spec['physical_gpu'],
                 torch=torch.__version__, sha256=hashes, argv=argv, **expected, **lt)
    if args.student_continuous:
        start.update(continuous=True, plan_scope='first_epoch', cpu_eval=spec['cpu_eval'])
    write(out / 'start.json', start)
    step = 0
    update_seconds = None
    t0 = time.monotonic()

    def progress(optimizer, _args, _kwargs):
        nonlocal step, update_seconds
        step += 1
        if step == expected['steps'] and not args.student_continuous:
            torch.cuda.synchronize()
            update_seconds = time.monotonic() - t0
        if step == 1 or step % 20 == 0 or step == expected['steps']:
            print(json.dumps(dict(step=step, elapsed=time.monotonic()-t0, lr=optimizer.param_groups[0]['lr'],
                                  peak_reserved_mib=torch.cuda.max_memory_reserved() / 2**20)), flush=True)

    with (out / 'gpu.csv').open('x') as gpu:
        monitor = subprocess.Popen(['nvidia-smi', '-i', str(spec['physical_gpu']), '-l', '2',
            '--query-gpu=timestamp,utilization.gpu,memory.used,power.draw,temperature.gpu',
            '--format=csv,noheader,nounits'], stdout=gpu)
        try:
            with register_optimizer_step_post_hook(progress):
                if args.student_continuous:
                    # Each epoch is published by the trainer. The CPU worker owns selection.
                    if opd.main(argv):
                        raise SystemExit('continuous student stopped with an error')
                    write(out / 'train.done', dict(commit=commit, steps=step))
                    return
                if opd.main(argv) or step != expected['steps'] or not best.is_file():
                    raise SystemExit('incomplete training; no verdict')
            train_seconds = time.monotonic() - t0
            if lt:
                lt['lt_api_calls'] = lt_calls(args.student_fp8)
            torch.cuda.empty_cache()
            torch.set_num_threads(1)
            saved = opd.load_checkpoint(best)
            state = saved['student_state']
            if (saved['training']['commit'] != commit or state['contract']['inventory_sha256'] != inventory
                    or state['steps'] != step or state['completed_groups'] != len(plan)):
                raise SystemExit('checkpoint provenance or cursor mismatch')
            for key in ('ppo_battle_critic', 'ppo_outside_critic', 'model'):
                weights = saved[key]['state_dict'] if key == 'model' else saved[key]
                if not all(torch.isfinite(v).all() for v in weights.values()):
                    raise SystemExit('non-finite checkpoint')
            policy = opd.checkpoint_model(saved)
            model_info = model_metadata(policy, saved, spec)
            replays = graph_steps(saved['history'], plan, args.minibatch)
            if spec.get('lt_suite') and not replays:
                raise SystemExit('inactive graph path')
            policy = policy.to(args.device).eval()
            seeds = cohort_seeds()
            print('independent reload evaluation', flush=True)
            summary, rows = opd.evaluate_campaigns(policy, seeds, mode='model', workers=args.workers,
                batch_size=args.eval_batch_size, device=args.device, max_decisions=args.max_decisions,
                max_battle_actions=args.max_battle_actions)
            if ([r['seed'] for r in rows] != seeds or summary['episodes'] != 10000
                    or not summary['greedy'] or summary['search_expansions']):
                raise SystemExit('incomplete independent evaluation')
            with (out / 'rows.jsonl').open('x') as f:
                for row in rows:
                    print(json.dumps(row), file=f)
            summary.update(**lt, **model_info, commit=commit, code_commit=spec['commit'], cohort=COHORT, plan=expected,
                           gpu=spec['physical_gpu'], graph_steps=replays, student_fp8=args.student_fp8,
                           sha256=dict(hashes, best=digest(best), last=digest(opd.last_checkpoint_path(best)),
                                       rows=digest(out / 'rows.jsonl')), train_including_selection_s=train_seconds,
                           through_last_update_s=update_seconds, rows_s=expected['rows'] / update_seconds,
                           peak_reserved_mib=torch.cuda.max_memory_reserved() / 2**20)
            if 'paired_control' in spec:
                summary.update(paired_metrics(summary, rows, control, ref, spec['limits']))
            write(out / 'eval.json', summary)
            shutil.copyfile(opd.metrics_path(best), exp / 'metrics.jsonl')
            write(exp / 'eval.json', summary)
            subprocess.run(['./harness/eval_verdict.py', str(exp)], check=True)
        finally:
            monitor.terminate()
            monitor.wait()


if __name__ == '__main__':
    main()
