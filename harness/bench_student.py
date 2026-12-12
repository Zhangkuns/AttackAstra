"""Time real OPD updates on pilot group 1. Run from a clean tree with PYTHONPATH=python."""
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from threading import Event
import time
from collections import Counter

import numpy as np
import torch

import train_legend_opd as opd


def digest(path):
    with Path(path).open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def write(path, obj):
    with path.open('x') as f:
        print(json.dumps(obj, indent=2, allow_nan=False), file=f)


def lt_metadata(hashes):
    import student_lt
    lib = student_lt.library()
    sha = digest(lib._name)
    if sha != '362e239322fd0989f2657db065615262add7e7a3b6f222070be2a05ecc8d586b':
        raise RuntimeError('benchmark requires pinned nvidia-cublas 13.6.0.2')
    hashes['libcublasLt.so.13'] = sha
    return dict(lt_version=lib.cublasLtGetVersion(), lt_package='13.6.0.2')


def lt_calls(mode):
    import student_lt
    calls = student_lt.counts()
    expected = {'mx-lt-tn': {'TN'}, 'mx-lt': {'TN', 'NN', 'NT'}, 'mx-lt-direct': {'TN', 'NN', 'NT'}}
    expected.update({'mx-lt-packed': {'TN', 'NN', 'NT'}, 'mx-lt-dx-gelu': {'TN', 'NN'}})
    if {k for k, v in calls.items() if v} != expected.get(mode, set()):
        raise RuntimeError(f'unexpected Lt API calls for {mode}: {calls}')
    if mode == 'mx-lt-packed':
        calls['packed'] = student_lt.packed_calls()
        if not calls['packed'] or calls['NN'] != 4 * calls['packed'] or calls['TN'] != 5 * calls['packed']:
            raise RuntimeError(f'inactive packed FFN or missing recompute: {calls}')
    return calls


def profile_update(out, args, data, model, opt):
    """Profile a single warmed step. Do not use instrumented durations for throughput."""
    import cProfile
    import pstats

    order = np.random.default_rng([0, 1, 0, 1]).permutation(len(data.obs))
    graph = opd.StudentGraph(model, args) if args.student_cuda_graph else None

    def step(n):
        idx = order[n * args.minibatch:(n + 1) * args.minibatch]
        part = opd.RolloutReplay.concatenate([(None, data, idx)])
        stats = opd.update(model, opt, part, args, np.random.default_rng(n), student_graph=graph)
        if graph and stats['graph_steps'] != 1:
            raise RuntimeError('profile did not replay the graph')
        torch.cuda.synchronize()
        return stats

    for i in range(4):
        step(i)
    cpu = cProfile.Profile()
    cpu.runcall(step, 4)
    stats = pstats.Stats(cpu)
    top = sorted(stats.stats.items(), key=lambda kv: -kv[1][2])[:15]
    calls = [dict(name=k[2], calls=v[1], self_ms=v[2] * 1000) for k, v in top]
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CUDA]) as prof:
        metrics = step(5)
    trace = out / 'trace.json'
    prof.export_chrome_trace(str(trace))
    with (out / 'metrics.jsonl').open('x') as f:
        print(json.dumps(metrics, allow_nan=False), file=f)
    events = json.loads(trace.read_text())['traceEvents']
    kernels = [e for e in events if e.get('cat') == 'kernel']
    copies = [e for e in events if e.get('cat') == 'gpu_memcpy']
    sync = [e for e in events if e.get('cat') == 'cuda_runtime' and 'Synchronize' in e['name']]
    span = max(e['ts'] + e['dur'] for e in kernels) - min(e['ts'] for e in kernels)
    families = Counter()
    totals, counts = Counter(), Counter()
    for kernel in kernels:
        name = kernel['name'].lower()
        family = next((key for key in ('gemm', 'cutlass', 'layernorm', 'layer_norm', 'gelu', 'copy_kernel',
                                       'add_kernel', 'flash_attn', 'fused_norm', '_norm_pack', '_pack',
                                       'reduce_kernel', 'adam') if key in name), 'other')
        families[family] += kernel['dur'] / 1000
        totals[kernel['name']] += kernel['dur'] / 1000
        counts[kernel['name']] += 1
    result = dict(json.loads((out / 'start.json').read_text()), trace_sha256=digest(trace),
                  kernel_family_ms=families,
                  operators=[dict(kernel=k, ms=v, calls=counts[k]) for k, v in totals.most_common()],
                  kernels=len(kernels), kernel_ms=sum(e['dur'] for e in kernels) / 1000,
                  kernel_span_ms=span / 1000, copies=len(copies),
                  copy_ms=sum(e['dur'] for e in copies) / 1000, sync_calls=len(sync),
                  sync_ms=sum(e['dur'] for e in sync) / 1000, cpu_top=calls,
                  preview_ms=sum(v[2] for k, v in stats.stats.items() if k[2] == 'dense_previews') * 1000)
    write(out / 'eval.json', result)
    print({k: v for k, v in result.items() if k.endswith('_ms') or k in ('kernels', 'copies')})


def device_samples(out):
    from datetime import datetime

    samples = np.loadtxt(out / 'gpu.csv', delimiter=',', usecols=(1, 2, 3))
    stamp = np.loadtxt(out / 'gpu.csv', delimiter=',', usecols=0, dtype=str, encoding='utf8',
                       converters={0: lambda x: x.strip()})
    ts = np.array([datetime.strptime(x, '%Y/%m/%d %H:%M:%S.%f').timestamp() for x in stamp])
    if np.diff(ts).max() > 0.6:
        raise RuntimeError('incomplete GPU sampling')
    return ts, samples


def evaluate(out, spec):
    # Independent wall clock + device samples, not the trainer's loss or throughput.
    start = json.loads((out / 'start.json').read_text())
    times = json.loads((out / 'times.json').read_text())
    ts, samples = device_samples(out)
    steps = times['steps']
    batch = spec['config'].get('batch', 512)
    if len(steps) != (117639 + batch - 1) // batch or times['rows'] != 117639:
        raise RuntimeError('incomplete steps or GPU sampling')
    warm = spec['config']['warmup_steps']
    window = samples[(ts >= steps[warm - 1]) & (ts <= times['end'])]
    if len(window) < 20:
        raise RuntimeError('short measurement window')
    elapsed = times['end'] - steps[warm - 1]
    rate = (times['rows'] - batch * warm) / elapsed
    util = window[:, 0].mean()
    return dict(commit=start['commit'], sha256=start['sha256'], rows=times['rows'], steps=len(steps),
                median_step_ms=float(np.median(np.diff(steps[warm-1:])) * 1000),
                planned_pilot_steps=start['planned_pilot_steps'],
                load_s=times['loaded'] - times['begin'], group_s=times['end'] - times['begin'],
                group_rows_s=times['rows'] / (times['end'] - times['begin']),
                group_gpu_pct=float(samples[(ts >= times['begin']) & (ts <= times['end']), 0].mean()),
                measured_s=elapsed, samples=len(window), gpu_pct=float(util), rows_s=rate,
                peak_device_mib=float(samples[:, 1].max()), mean_w=float(window[:, 2].mean()),
                cpu_s=times['cpu_s'], gpu_csv_sha256=digest(out / 'gpu.csv'),
                times_sha256=digest(out / 'times.json'), target_met=int(util > 90 and rate > 1600))


def main(exp):
    spec = json.loads((exp / 'spec.json').read_text())
    subprocess.run(['./harness/check_experiment.py', str(exp)], check=True)
    pilot = exp.parent / 'dagger-student-512x16-pilot-v1'
    src = json.loads((pilot / 'spec.json').read_text())
    cfg = spec['config']
    budget = spec['gpu_memory_gib'] * 2**30
    if os.environ['CUDA_VISIBLE_DEVICES'] != '1' or torch.cuda.mem_get_info()[0] < budget:
        raise RuntimeError('requires GPU 1 with the declared budget free')
    # A single physical batch means no gradient accumulation, also at 1024.
    batch = cfg.get('batch', 512)
    args = opd.parse_args(json.loads((pilot / 'start.json').read_text())['argv'] +
                          ['--minibatch', str(batch), '--microbatch', str(cfg.get('microbatch', batch))]
                          + cfg['extra_args'] + (['--student-fp8', cfg['precision']] if cfg.get('precision') else []))
    out = Path(spec['output'])
    args.out = out / 'unused.pt'
    device = torch.device(args.device)
    torch.set_num_threads(args.torch_threads)
    if cfg.get('blas'):
        torch.backends.cuda.preferred_blas_library(cfg['blas'])
    torch.cuda.set_per_process_memory_fraction(budget / torch.cuda.get_device_properties(device).total_memory)
    registry = digest(args.preregistration)
    ready = opd.ShardQueue(args.train_from, False, registry_digest=registry).scan()
    plan, inventory = opd.student_plan([p for p, _ in ready], args)
    hashes = dict(python=digest(sys.executable), simulator=digest(os.environ['ASTRALS_SIM_LIBRARY']),
                  registry=registry, selected_inventory=inventory)
    if any(src['sha256'][k] != v for k, v in hashes.items()) or plan[0].rows != 117639:
        raise RuntimeError('pilot inputs changed')
    hashes['smi'] = digest(shutil.which('nvidia-smi'))
    for lib in ('libtorch_cuda.so', 'libtorch_cpu.so'):
        hashes[lib] = digest(Path(torch.__file__).parent / 'lib' / lib)
    for lib in ('libcublas.so.12', 'libcublasLt.so.12'):
        hashes[lib] = digest(Path(torch.__file__).parents[1] / 'nvidia/cublas/lib' / lib)
    packages = Path(torch.__file__).parents[1]
    for lib in ('triton/_C/libtriton.so', 'triton/backends/nvidia/bin/ptxas-blackwell',
                'nvidia/cuda_cupti/lib/libcupti.so.12', 'nvidia/cuda_runtime/lib/libcudart.so.12'):
        hashes[Path(lib).name] = digest(packages / lib)
    lt = lt_metadata(hashes) if cfg.get('lt_suite') or str(cfg.get('precision')).startswith('mx-lt') else {}
    out.mkdir(parents=True, exist_ok=False)
    write(out / 'start.json', dict(commit=opd.git_commit(), config=cfg, sha256=hashes,
                                   planned_pilot_steps=plan[-1].steps_after, preflight='PASS',
                                   torch=torch.__version__, gpu=torch.cuda.get_device_name(), **lt))
    if cfg.get('micro'):
        from mx_micro import evaluate_micro
        return evaluate_micro(out, spec)
    if cfg.get('groups'):
        return pipeline(out, args, plan, cfg['groups'])
    if cfg.get('stages'):
        from mx_stages import run
        stages = run()
        with (out / 'metrics.jsonl').open('x') as f:
            for row in stages['cases']:
                print(json.dumps(row, allow_nan=False), file=f)
        write(out / 'eval.json', dict(json.loads((out / 'start.json').read_text()), **stages,
                                      checked_cases=sum(c['byte_checks_passed'] for c in stages['cases'])))
        return
    torch.manual_seed(args.seed)
    width = cfg.get('width', 512)
    if width not in (512, 768, 1024, 1280):
        raise ValueError('unsupported benchmark width')
    from unittest.mock import patch
    shape = dict(opd.STUDENT_512, d_model=width, ffn_width=4 * width, heads=width // 32)
    if width == 1024:
        args.student_width = width
    with patch.object(opd, 'STUDENT_512', shape if width != 1024 else opd.STUDENT_512):
        _, model, _ = opd.build_model_and_teacher(args, device)
    opt = opd.make_optimizer(model, args)
    if cfg.get('profile'):
        return profile_update(out, args, opd.load_student_group(plan[0].paths), model, opt)
    steps = []
    def mark(*_):
        if 'precision' in cfg and len(steps) + 1 == cfg['warmup_steps']:
            torch.cuda.synchronize()  # Do not charge queued warmup work to the measured steps.
        steps.append(time.time())

    opt.register_step_post_hook(mark)
    torch.cuda.synchronize()
    with (out / 'gpu.csv').open('x') as f:
        monitor = subprocess.Popen(['nvidia-smi', '-i', '1', '-lms', '200', '--format=csv,noheader,nounits',
                                    '--query-gpu=timestamp,utilization.gpu,memory.used,power.draw'], stdout=f)
        try:
            begin = time.time()
            data = opd.load_student_group(plan[0].paths)
            loaded = time.time()
            cpu = time.process_time()
            stats = opd.update(model, opt, data, args, np.random.default_rng([0, 1, 0, 1]),
                               lr_schedule=lambda i: opd.student_lr(i, plan[-1].steps_after, args.lr, args.warmup_updates))
            torch.cuda.synchronize()
            end = time.time()
            cpu = time.process_time() - cpu
        finally:
            monitor.terminate()
            monitor.wait()
    write(out / 'times.json', dict(begin=begin, loaded=loaded, end=end, steps=steps,
                                   cpu_s=cpu, rows=len(data.obs)))
    with (out / 'metrics.jsonl').open('x') as f:
        print(json.dumps(stats, allow_nan=False), file=f)
    result = evaluate(out, spec)
    if 'precision' in cfg:
        if stats['graph_steps'] != len(data.obs) // batch or not all(torch.isfinite(p).all() for p in model.parameters()):
            raise RuntimeError('inactive graph path or nonfinite weights')
        result.update(graph_steps=stats['graph_steps'], config=cfg, parameters=sum(p.numel() for p in model.parameters()))
        if lt:
            result.update(**lt, lt_api_calls=lt_calls(cfg['precision']))
        if 'control' in spec:
            ref = json.loads((Path('.local/offline-training') / spec['control'] / 'eval.json').read_text())
            control_cfg = dict(cfg, precision=spec.get('control_precision', False))
            if spec.get('single_variable') == 'batch':
                control_cfg = dict(cfg, batch=spec['control_batch'])
            if (ref['commit'] != result['commit'] or ref['sha256'] != result['sha256']
                    or ref['config'] != control_cfg or ref['graph_steps'] != len(data.obs) // control_cfg.get('batch', 512)
                    or result['parameters'] != ref['parameters']):
                raise RuntimeError('unmatched control')
            result.update(control=spec['control'], speed_ratio=result['rows_s'] / ref['rows_s'])
    write(out / 'eval.json', result)
    print(result, flush=True)


def pipeline(out, args, plan, groups):
    """Stop at a durable group boundary. Include startup, loads and all checkpoint writes."""
    from torch.optim.optimizer import register_optimizer_step_post_hook
    from unittest.mock import patch

    stop = Event()
    steps = []
    expected = plan[groups - 1].steps_after
    snapshot = opd._snapshot_ppo_payload
    snapshot_ms = []

    def timed_snapshot(*a, **kw):
        started = time.perf_counter()
        payload = snapshot(*a, **kw)
        snapshot_ms.append((time.perf_counter() - started) * 1000)
        return payload

    def mark(*_):
        steps.append(time.time())
        if len(steps) == expected:
            stop.set()

    with (out / 'gpu.csv').open('x') as f, register_optimizer_step_post_hook(mark):
        monitor = subprocess.Popen(['nvidia-smi', '-i', '1', '-lms', '200', '--format=csv,noheader,nounits',
                                    '--query-gpu=timestamp,utilization.gpu,memory.used,power.draw'], stdout=f)
        try:
            begin = time.time()
            with patch.object(opd, '_snapshot_ppo_payload', timed_snapshot):
                code = opd.train_from_shards(args, stop)
            torch.cuda.synchronize()
            end = time.time()
        finally:
            monitor.terminate()
            monitor.wait()
    path = opd.last_checkpoint_path(args.out)
    saved = opd.load_checkpoint(path)
    cursor = saved['student_state']
    if len(snapshot_ms) != groups or groups < 2:
        raise RuntimeError('expected a snapshot for every group and at least two groups')
    if (code or len(steps) != expected or cursor['steps'] != expected or cursor['completed_groups'] != groups
            or cursor['contract']['inventory_sha256'] != json.loads((out / 'start.json').read_text())['sha256']['selected_inventory']):
        raise RuntimeError('wrong pipeline checkpoint')
    shutil.copyfile(opd.metrics_path(args.out), out / 'metrics.jsonl')
    write(out / 'times.json', dict(begin=begin, end=end, steps=steps))
    ts, samples = device_samples(out)
    if ts[0] > begin + 0.6 or ts[-1] < end - 0.6:
        raise RuntimeError('incomplete monitor coverage')
    util = float(samples[:, 0].mean())
    rows = sum(group.rows for group in plan[:groups])
    rate = rows / (end - begin)
    # Include every internal group transition, excluding only startup and final drain.
    middle = samples[(ts >= steps[9]) & (ts <= steps[-1])]
    boundaries = [group.steps_after for group in plan[:groups - 1]]
    result = dict(json.loads((out / 'start.json').read_text()), rows=rows, steps=expected,
                  seconds=end - begin, rows_s=rate, gpu_pct=util, samples=len(samples),
                  to_first_step_s=steps[0] - begin, final_drain_s=end - steps[-1],
                  snapshot_ms=snapshot_ms, warm_snapshot_ms=float(np.median(snapshot_ms[1:])),
                  boundary_step_s=[steps[i] - steps[i-1] for i in boundaries],
                  middle_gpu_pct=float(middle[:, 0].mean()), middle_power_w=float(middle[:, 2].mean()),
                  middle_rows_s=(rows - 10 * args.minibatch) / (steps[-1] - steps[9]),
                  after_warmup_gpu_pct=float(samples[ts >= steps[9], 0].mean()),
                  peak_device_mib=float(samples[:, 1].max()), checkpoint_sha256=digest(path),
                  times_sha256=digest(out / 'times.json'), gpu_csv_sha256=digest(out / 'gpu.csv'),
                  target_met=int(util > 90 and rate > 1600))
    write(out / 'eval.json', result)
    print(result, flush=True)


if __name__ == '__main__':
    main(Path(sys.argv[1]))
