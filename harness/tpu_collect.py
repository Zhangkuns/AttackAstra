#!/usr/bin/env python3
"""Single-chip native TorchTPU collector. Run --probe before --launch; --verify needs no TPU."""
import argparse
import contextlib
import hashlib
import importlib.metadata
import json
import math
import os
from pathlib import Path
import sys
import tarfile
import tempfile
import threading
import time
from types import SimpleNamespace
import zipfile

SOURCE_COMMIT = '3447b632496fca2a0dbd3d28cabe0b7b94a57515'
PINS = {
    'commit.txt': '5a67bb02d5d906cdd44e338a3ea01ca953df2a5141077ee7bc0156dbb9e3136b',
    'libastrals_sim.so': 'e3f825e351b444236ef54fd58139997c43ade7dcc16e4f52919d134abf9d0369',
    'preregistration.json': 'f6ffd3442b15d48b65a89d3067277d07d2e8b98ae751a32425b019f94e32ccbc',
    'python_src.bin': '16ebbef5a92489f720062948eaa892d9c10931a3c198fa4fe15b029fa0e5d333',
    'revkl_ctrl_best.pt': '077feb826a7d6d81e4fcf86c1644fb0d72d1915bdf46553b290364db5d04bc53',
}
CHIPS = 1
SEED_BASE = 97000000000000
CHIP_SEED_STRIDE = 100000000
ATTEMPT_SEED_STRIDE = 1000000000
PARITY_SEED_BASE = 97009000000000
ARGMAX_MIN = 0.95
PRESETS = dict(sims=128, tau=0.9, dagger_beta=1.0, battle_ppo_weight=0.25,
               torch_threads=1, frozen_teacher=False)


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def sha256(path):
    with path.open('rb') as handle:
        return hashlib.file_digest(handle, 'sha256').hexdigest()


def read_json(path):
    return json.loads(path.read_text())


def write_json(path, data):
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(data, indent=2, allow_nan=False) + '\n')
    temporary.replace(path)


def settings(env, cpus):
    chips = int(env.get('ASTRA_TPU_CHIPS', CHIPS))
    require(chips == 1, 'invalid TPU chip count')
    batch_size = int(env.get('ASTRA_TPU_BATCH_SIZE', 64))
    max_seconds = float(env.get('ASTRA_TPU_MAX_SECONDS', 300))
    workers = int(env.get('ASTRA_TPU_WORKERS_PER_CHIP', max(2, min(12, cpus // chips))))
    attempt = int(env.get('ASTRA_TPU_SEED_ATTEMPT', 30))
    require(batch_size > 0 and workers >= 2 and math.isfinite(max_seconds) and max_seconds > 0,
            'invalid TPU batch size, time limit or simulator worker count')
    require(0 <= attempt < 1000 and attempt != 9, 'TPU seed attempt out of range or reserved for parity')
    require(env.get('ASTRA_TPU_COMPILE_MODE', 'tpu') == 'tpu', 'expected native tpu compiler')
    return dict(PRESETS, fast_precision='fp32', rollout_version=2, chips=chips, batch_size=batch_size, max_seconds=max_seconds, workers=workers, attempt=attempt)


def rank_seeds(rank, attempt, chips=CHIPS):
    require(0 <= rank < chips, f'invalid TPU ordinal {rank}')
    base = SEED_BASE + attempt * ATTEMPT_SEED_STRIDE + rank * CHIP_SEED_STRIDE
    return dict(tag=f'tpu{rank}c0', seed_base=base, search_seed=base, seed=9000 + attempt * chips + rank)


def verify_native():
    from astrals import Batch, NativeTreeSearch
    from legend_tree_search import Advisor
    from train_legend_opd import REWARD

    with Batch([1, 2], workers=2, scenario='legend-full-random') as env:
        env.reset([1, 2])
        require(NativeTreeSearch.supported(env), 'Rust tree search unavailable')
        advisor = Advisor(env, 2, SimpleNamespace(preview=True, eval_packed=lambda *args: None), REWARD, None)
        require(advisor._native is not None and advisor._native.supports_pv, 'advisor did not select Rust tree search')
        advisor._native.close()
        require(not env.battle_previews_slots([0]).flags.writeable, 'Rust compact previews unavailable')


def parity_inputs(infer):
    import numpy as np
    from astrals import Batch
    from eval_legend_model import BATTLE, CAMP, DRAFT

    phase_counts = {BATTLE: 32, CAMP: 24, DRAFT: 8}
    batches = []
    seeds = np.arange(PARITY_SEED_BASE, PARITY_SEED_BASE + 64, dtype=np.uint64)
    with Batch(seeds, workers=2, scenario='legend-full-random') as env:
        obs, legal = env.observe()
        for _ in range(240):
            slots = np.flatnonzero(legal.any(axis=1))
            if not len(slots):
                break
            logits, values, previews = infer(env, obs, legal, slots, return_previews=True)
            for phase, remaining in phase_counts.items():
                rows = np.flatnonzero(obs[slots, 0] == phase)[:remaining]
                if len(rows):
                    require(previews is not None, 'checkpoint requires compact preview fixtures')
                    indices = slots[rows]
                    batches.append((obs[indices].copy(), legal[indices].copy(), previews[rows],
                                    logits[rows], values[rows]))
                    phase_counts[phase] -= len(rows)
            if not any(phase_counts.values()):
                return tuple(np.concatenate(parts) for parts in zip(*batches, strict=True))
            actions = np.full(len(seeds), -1, dtype=np.int32)
            actions[slots] = logits.argmax(axis=1)
            obs, legal, _ = env.step(actions)
    raise RuntimeError(f'incomplete parity fixtures: {phase_counts}')


def collector_argv(root, directory, cfg, entry):
    args = ['--init', str(root / 'revkl_ctrl_best.pt'), '--out', str(directory / 'unused.pt'),
            '--preregistration', str(root / 'preregistration.json'), '--collect-only', '--forever', '--device', 'tpu',
            '--shard-dir', str(directory / 'shards'), '--shard-tag', entry['tag'],
            '--seed', str(entry['seed']), '--search-seed', str(entry['search_seed']),
            '--reseed-base', str(entry['seed_base'])]
    for key in ('batch_size', 'workers', 'sims', 'tau', 'dagger_beta', 'battle_ppo_weight',
                'torch_threads', 'max_seconds'):
        args.extend(['--' + key.replace('_', '-'), str(cfg[key])])
    return args


class CollectorLog:
    def __init__(self, path):
        self.path = path
        self.offset = 0
        self.pending = b''
        self.shards = []
        self.done = None

    def read(self):
        if not self.path.exists():
            return []
        with self.path.open('rb') as handle:
            handle.seek(self.offset)
            lines = (self.pending + handle.read()).split(b'\n')
            self.offset = handle.tell()
        self.pending = lines.pop()
        new = []
        for line in lines:
            if not line.startswith(b'{'):
                continue
            row = json.loads(line)
            if 'shard' in row:
                require(row['iteration'] == len(self.shards) + 1, f'{self.path}: unexpected shard index')
                self.shards.append(row)
                new.append(row)
            elif row.get('event') == 'collect_done':
                require(self.done is None, f'{self.path}: duplicate collect_done')
                self.done = row
        return new


def validate_npz(path, row, provenance):
    import numpy as np
    from train_legend_opd import Rollout

    with zipfile.ZipFile(path) as archive:
        require(archive.testzip() is None, f'{path.name}: invalid NPZ CRC')
    rollout = Rollout.load(path)
    check_v2(rollout, row)
    n, searched = row['rollout_rows'], row['searched_rows']
    require(all((rollout.provenance or {}).get(k) == row.get(k) == v for k, v in provenance.items()),
            f'{path.name}: provenance mismatch')
    require(n > 0 and rollout.obs.shape == (n, 448) and rollout.obs.dtype == np.int16 and
            rollout.legal.shape == (n, 592) and rollout.legal.dtype == np.bool_ and
            rollout.actions.shape == (n,) and rollout.actions.dtype.kind in 'iu' and
            ((rollout.actions >= 0) & (rollout.actions < 592)).all() and
            rollout.legal[np.arange(n), rollout.actions].all() and
            rollout.behavior_logp.shape == rollout.legal.shape and
            np.isfinite(rollout.behavior_logp[rollout.legal]).all() and
            all(a.shape == (n,) and np.isfinite(a).all() for a in
                (rollout.returns, rollout.advantages, rollout.sampled_logp)) and
            0 < searched <= n and rollout.searched.shape == rollout.dagger.shape == (n,) and
            int(rollout.searched.sum()) == int(rollout.dagger.sum()) == searched and
            rollout.teacher_reference is None, f'{path.name}: invalid rollout arrays')
    require(all(math.isfinite(row[k]) and row[k] > 0 for k in ('seconds', 'collect_seconds')) and
            math.isfinite(row['write_seconds']) and row['write_seconds'] >= 0, f'{path.name}: bad shard timing')
    return dict(row, bytes=path.stat().st_size, sha256=sha256(path))


def validate_rank(directory, cfg, rank):
    identity, exited = (read_json(directory / f'{name}.json') for name in ('identity', 'exit'))
    require(identity['rank'] == rank and identity['world_size'] == cfg['chips'] and identity['runtime'] == 'torch_tpu' and identity['fast_precision'] == 'fp32' and
            exited['status'] == 0, f'{directory.name}: invalid worker identity or exit')
    tail = CollectorLog(directory / 'collector.log')
    tail.read()
    done, count = tail.done, len(tail.shards)
    require(count > 0 and not tail.pending and done and done['shards'] == count and done['timed_out'] is True and
            done['interrupted'] is False and math.isfinite(done['elapsed_seconds']) and
            done['elapsed_seconds'] >= cfg['max_seconds'] and
            done['elapsed_seconds'] <= exited['finished'] - exited['started'],
            f'{directory.name}: invalid timed exit')
    manifest = read_json(directory / 'shards/manifest.json')
    expected = dict(complete=True, commit=SOURCE_COMMIT, k=4, init_sha256=PINS['revkl_ctrl_best.pt'],
                    preregistration_sha256=PINS['preregistration.json'],
                    **{k: cfg[k] for k in ('batch_size', 'sims', 'tau', 'dagger_beta',
                                          'battle_ppo_weight', 'frozen_teacher')})
    require(all(manifest.get(k) == v for k, v in expected.items()), f'{directory.name}: manifest mismatch')
    entry = rank_seeds(rank, cfg['attempt'], cfg['chips'])
    tag, first, batch = entry['tag'], entry['seed_base'], cfg['batch_size']
    collector, = manifest['collectors']
    expected = dict(complete=True, shard_tag=tag, iterations=None, max_seconds=cfg['max_seconds'], device='tpu',
                    seed=entry['seed'], search_seed=entry['search_seed'], seed_base=first, seed_next=first + batch * count,
                    last_reserved=count, workers=cfg['workers'], torch_threads=1, watch_weights=None,
                    cuda_fp16=False, cpu_bf16=False, fast_precision='fp32', rollout_version=2)
    require(all(collector.get(k) == v for k, v in expected.items()), f'{tag}: collector manifest mismatch')
    names = [f'{tag}-{i:05d}.npz' for i in range(1, count + 1)]
    require(manifest['shards'] == names == [row['shard'] for row in tail.shards] and
            names == sorted(path.name for path in (directory / 'shards').glob('*.npz')),
            f'{tag}: shard lists differ')
    records = []
    for i, (name, row) in enumerate(zip(names, tail.shards, strict=True)):
        start = first + batch * i
        provenance = dict(shard_tag=tag, seed_first=start, seed_last=start + batch - 1, weights_version=0)
        records.append(validate_npz(directory / 'shards' / name, row, provenance))
    rows = sum(row['rollout_rows'] for row in records)
    steady_seconds = sum(row['seconds'] for row in records[1:])
    return dict(identity=identity, termination=done, timing=exited, records=records, manifest=collector,
                rows=rows, searched_rows=sum(row['searched_rows'] for row in records),
                rows_per_hour=3600 * rows / done['elapsed_seconds'],
                shard2_plus_rows_per_hour=(3600 * sum(row['rollout_rows'] for row in records[1:]) / steady_seconds
                                           if steady_seconds else None))


def verify_intervals(results):
    limit = None
    for start, end in sorted((r['seed_first'], r['seed_last']) for result in results for r in result['records']):
        require(start <= end and (limit is None or start > limit), 'overlapping or invalid TPU seed intervals')
        limit = end


def check_v2(r, row):
    import numpy as np
    n = row['rollout_rows']
    require(r.rollout_version == row.get('rollout_version') == (r.provenance or {}).get('rollout_version') == 2,
            'expected Rollout V2')
    require(r.root_actions.shape == (n, 4) and r.root_actions.dtype == np.int16 and
            r.root_adjustments.shape == (n, 4) and np.isfinite(r.root_adjustments).all(), 'invalid roots')
    types = dict(root_q_values='float32', root_visits='uint16', root_q_variance='float32',
                 network_value='float32', search_value='float32', executed_action='int16',
                 episode_outcome='int8', episode_id='uint64', decision_index='uint16',
                 pv_actions='int16', pv_length='uint8')
    for name, dtype in types.items():
        shape = (n, 4) if name.startswith('root_') else (n, 8) if name == 'pv_actions' else (n,)
        x = getattr(r, name)
        require(x.shape == shape and x.dtype == dtype and np.isfinite(x).all(), 'invalid ' + name)
    ids, counts, q, var = r.root_actions, r.root_visits, r.root_q_values, r.root_q_variance
    valid = ids >= 0
    require(((ids >= -1) & (ids < 592)).all() and r.legal[np.nonzero(valid)[0], ids[valid]].all()
            and np.array_equal(counts > 0, valid) and np.array_equal(counts.sum(1), r.searched * 128)
            and not q[~valid].any() and not var[~valid].any() and (var >= 0).all(), 'invalid search stats')
    expected = np.where(r.searched, (q.astype(np.float64) * counts).sum(1) / 128, r.network_value)
    require(np.allclose(r.search_value, expected, atol=1e-6, rtol=1e-5), 'invalid search value')
    pv, length = r.pv_actions, r.pv_length
    active = np.arange(8) < length[:, None]
    require((length <= 8).all() and np.array_equal(length > 0, r.searched) and (pv[~active] == -1).all()
            and ((pv[active] >= 0) & (pv[active] < 592)).all()
            and (ids[r.searched] == pv[r.searched, :1]).any(1).all(), 'invalid PV')
    action = r.executed_action
    require(np.array_equal(r.dagger, r.searched) and not (r.on_policy & r.dagger).any()
            and ((action >= 0) & (action < 592)).all() and r.legal[np.arange(n), action].all()
            and np.array_equal(action, np.where(r.dagger, pv[:, 0], r.actions)), 'invalid DAgger action')
    order = np.argsort(r.episode_id, kind='stable')
    seeds, starts, sizes = np.unique(r.episode_id[order], return_index=True, return_counts=True)
    outcomes = r.episode_outcome[order]
    require(len(seeds) == row['seed_last'] - row['seed_first'] + 1 and seeds[0] == row['seed_first']
            and seeds[-1] == row['seed_last'] and np.isin(outcomes, (-1, 0, 1)).all()
            and np.array_equal(outcomes, np.repeat(outcomes[starts], sizes))
            and np.array_equal(r.decision_index[order], np.arange(n) - np.repeat(starts, sizes)),
            'invalid campaign trajectory')


class TorchTPUEvalRunner:
    def __init__(self, model, batch_size, device, *, value_heads):
        import numpy as np
        import torch
        from fast_entity_v2 import unwrap_entity_v2
        self.device = device
        self.size = batch_size
        self.buffers = (np.empty((batch_size, 448), np.int16), np.empty((batch_size, 592), bool),
                        np.empty((batch_size, 592, 10), np.int16))
        bb = unwrap_entity_v2(model)
        require(bb is not None, 'expected EntityV2')

        def forward(o, legal, preview):
            scores, _, _, _, h = bb.forward_compact(o, legal, sparse=False, canonical_board=True,
                                                    preview_dense=preview)
            values = torch.cat([head(h.float()) for head in value_heads], dim=1)
            return torch.cat((scores.float().flatten(), values.float().flatten()))

        self.forward = torch.compile(forward, backend='tpu', dynamic=False)

    def policy_values(self, obs, legal, preview):
        import numpy as np
        import torch
        n = len(obs)
        require(0 < n <= self.size, 'wrong TPU batch length')
        for dst, src in zip(self.buffers, (obs, legal, preview)):
            require(src is not None and src.shape == dst[:n].shape, 'invalid TPU input shape')
            dst[:n] = src
            dst[n:] = src[0]
        with torch.inference_mode(False), torch.no_grad():
            output = self.forward(*(torch.as_tensor(x, device=self.device) for x in self.buffers))
            require(output.device.type == self.device.type, 'unexpected output device')
            flat = output.cpu().numpy()
        split = self.size * 592
        scores = flat[:split].reshape(self.size, 592)[:n]
        values = flat[split:].reshape(self.size, 2)[:n]
        require(np.isfinite(scores[legal]).all() and np.isfinite(values).all(), 'nonfinite TPU result')
        return scores, values


def bind_native():
    import torch
    import legend_tree_search as search
    import train_legend_opd as opd
    search.resolve_device = opd.resolve_device = torch.device
    search.XLAEvalRunner = TorchTPUEvalRunner
    opd.git_commit = lambda: SOURCE_COMMIT


def probe(root, out, device):
    import torch
    import numpy as np
    from train_legend_opd import build_model_and_teacher
    from legend_tree_search import Inference
    args = SimpleNamespace(init=root / 'revkl_ctrl_best.pt', frozen_teacher=False)
    _, model, _ = build_model_and_teacher(args, torch.device('cpu'))
    obs, legal, previews, ref, critics = parity_inputs(Inference(model.eval(), 'cpu', 64))
    model = model.to(device).eval()
    results = []
    for batch in (64, 128, 256, 512):
        infer = Inference(model, device, batch)
        require(isinstance(infer.runner, TorchTPUEvalRunner), 'native binding inactive')
        idx = np.arange(batch) % len(obs)
        inputs = (obs[idx], legal[idx], previews[idx])
        start = time.monotonic()
        scores, values = infer.eval_packed(*inputs)
        first = time.monotonic() - start
        matches = scores.argmax(1) == ref[idx].argmax(1)
        phases = {str(p): float(matches[obs[idx, 0] == p].mean()) for p in np.unique(obs[:, 0])}
        infer.eval_packed(obs[:7], legal[:7], previews[:7])
        start = time.monotonic()
        for _ in range(20):
            infer.eval_packed(*inputs)
        elapsed = time.monotonic() - start
        result = dict(batch=batch, first_seconds=first, agreement=float(matches.mean()), by_phase=phases,
                      max_abs_critic_error=float(np.abs(critics[idx] - values).max()),
                      max_abs_legal_logit_error=float(np.abs(ref[idx][legal[idx]] - scores[legal[idx]]).max()),
                      steady_ms=elapsed * 50, rows_per_second=batch * 20 / elapsed)
        results.append(result)
        print(json.dumps(result), flush=True)
        write_json(out / 'probe.json', dict(benchmarks=results, fast_precision='fp32', rust_search=True))
        require(result['agreement'] >= ARGMAX_MIN, 'failed real checkpoint parity')


def verify(out):
    runtime = read_json(out / 'runtime.json')
    cfg = runtime['config']
    require(runtime['input_sha256'] == PINS and runtime['source_commit'] == SOURCE_COMMIT
            and runtime['runner_sha256'] == sha256(Path(__file__)) and cfg['chips'] == 1
            and cfg['fast_precision'] == 'fp32' and cfg['rollout_version'] == 2
            and all(cfg[k] == v for k, v in PRESETS.items()), 'unexpected runtime provenance')
    result = validate_rank(out, cfg, 0)
    verify_intervals([result])
    return result


def run(args, root):
    for name, pin in PINS.items():
        require(sha256(args.input_root / name) == pin, 'wrong input: ' + name)
    with tarfile.open(args.input_root / 'python_src.bin', 'r:gz') as archive:
        archive.extractall(root, filter='data')
    sys.path.insert(0, str(root / 'python'))
    if args.verify:
        result = verify(args.out)
        require(result == read_json(args.out / 'summary.json'), 'local and remote summaries differ')
        print(json.dumps(result))
        return
    os.environ.update(ASTRALS_SIM_LIBRARY=str(args.input_root / 'libastrals_sim.so'), ASTRA_FAST_PRECISION='fp32',
                      OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1')
    os.environ.pop('ASTRA_DISABLE_RUST_SEARCH', None)
    os.environ.pop('ASTRA_DISABLE_COMPACT_PREVIEWS', None)
    os.chdir(root)
    import torch
    import torch_tpu  # registers the native device and compiler
    torch.set_num_threads(1)
    bind_native()
    verify_native()
    device = torch.device('tpu')
    require(torch.ones(1, device=device).device.type == 'tpu' and torch.accelerator.device_count() == 1,
            'expected one native TPU')
    cfg = settings(os.environ, len(os.sched_getaffinity(0)))
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    runtime = dict(config=cfg, source_commit=SOURCE_COMMIT, input_sha256=PINS, runner_sha256=sha256(Path(__file__)),
                   torch=torch.__version__, torch_tpu=importlib.metadata.version('torch_tpu'),
                   libtpu=importlib.metadata.version('libtpu'), hardware=os.getenv('TPU_ACCELERATOR_TYPE'))
    require(not (out / 'runtime.json').exists(), 'choose a fresh output directory')
    write_json(out / 'runtime.json', runtime)
    if args.probe:
        probe(args.input_root, out, device)
        return
    from train_legend_opd import collect_to_shards, parse_args
    write_json(out / 'identity.json', dict(rank=0, world_size=1, pid=os.getpid(), runtime='torch_tpu',
                                           device=str(device), fast_precision='fp32'))
    argv = collector_argv(args.input_root, out, cfg, rank_seeds(0, cfg['attempt']))
    start = time.monotonic()
    status = 1
    try:
        with (out / 'collector.log').open('x', buffering=1) as log, contextlib.redirect_stdout(log):
            status = collect_to_shards(parse_args(argv), threading.Event())
    finally:
        write_json(out / 'exit.json', dict(status=status, started=start, finished=time.monotonic()))
    write_json(out / 'summary.json', verify(out))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--input-root', type=Path, required=True)
    group = parser.add_mutually_exclusive_group(required=True)
    for name in ('probe', 'launch', 'verify'):
        group.add_argument('--' + name, action='store_true')
    args = parser.parse_args()
    args.out, args.input_root = args.out.resolve(), args.input_root.resolve()
    with tempfile.TemporaryDirectory() as tmp:
        run(args, Path(tmp))


if __name__ == '__main__':
    main()
