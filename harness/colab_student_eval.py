"""Ordered student queue: one disposable Colab T4 per immutable checkpoint."""

import argparse
from concurrent.futures import ThreadPoolExecutor, wait, FIRST_COMPLETED
from contextlib import contextmanager
import fcntl
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from threading import Event
import time
from uuid import uuid4

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'python'))
sys.path.insert(0, str(ROOT))
if __name__ == '__main__':
    os.environ['CUDA_VISIBLE_DEVICES'] = ''

from harness import colab_collect as bridge
from harness import student_hf
import student_cpu_eval as queue


def log(message):
    print(f'[{time.strftime("%H:%M:%S")} T4] {message}', flush=True)


@contextmanager
def runtime(binary, epoch, deadline_s):
    session = f'astra-eval-{epoch}-{uuid4().hex[:12]}'
    state = bridge.config_directory(session)
    state.mkdir(parents=True, mode=0o700)
    client = bridge.Colab(binary, session, state / 'sessions.json', time.monotonic() + deadline_s)
    log(f'requesting T4: {session}')
    started = False
    try:
        try:
            client.start('T4')
        except bridge.BridgeError as error:
            log(f'{session}: {error}')
            raise
        started = True
        yield client
    finally:
        if started or client.config.exists():
            log(f'releasing {session}; if interrupted use colab_collect.py --stop --session {session}')
            client.stop()
            log(f'released {session}')
            shutil.rmtree(state)
        else:
            log('allocation unconfirmed; inspect colab sessions before retrying')


WORKDIR = f'''import subprocess, sys, os
from pathlib import Path
job_dir = Path({bridge.REMOTE!r})
entry = job_dir / 'python/student_t4_worker.py'
child_env = dict(os.environ, OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1',
                 ASTRALS_SIM_LIBRARY=str(job_dir / 'libastrals_sim.so'))
'''

PREFLIGHT = WORKDIR + '''
check = subprocess.run([sys.executable, str(entry), '--check'], cwd=job_dir, env=child_env,
                       capture_output=True, text=True, timeout=90)
if check.returncode:
    raise RuntimeError(check.stderr[-1500:])
_astra_result = dict(entry=str(entry), check=check.stdout.strip())
'''

LAUNCH = WORKDIR + '''
with (job_dir / 'worker.log').open('wb') as log_file:
    worker = subprocess.Popen([sys.executable, '-u', str(entry)], cwd=job_dir,
        stdout=log_file, stderr=subprocess.STDOUT, start_new_session=True, env=child_env)
_astra_result = dict(pid=worker.pid)
'''

POLL = WORKDIR + '''import hashlib
rc = worker.poll()
_astra_result = dict(rc=rc, tail=(job_dir / 'worker.log').read_text(errors='replace')[-1500:])
if rc == 0:
    data = (job_dir / 'result.json').read_bytes()
    _astra_result.update(size=len(data), sha256=hashlib.sha256(data).hexdigest())
'''


CHECKOUT = WORKDIR + '''
job_dir.mkdir(mode=0o700)
def git(*args):
    return subprocess.check_output(['git', *args], cwd=job_dir, timeout=80, text=True).strip()
git('init', '-q')
git('fetch', '-q', '--depth=1', 'https://github.com/Zhangkuns/AttackAstra.git', revision)
git('checkout', '-q', '--detach', revision)
_astra_result = dict(commit=git('rev-parse', 'HEAD'))
'''

FETCH = WORKDIR + '''
import hashlib, json, shutil, urllib.request
def download_inputs():
    path = job_dir / '.links.json'
    try:
        links = json.loads(path.read_text())
    finally:
        path.unlink(missing_ok=True)
    for name in ('libastrals_sim.so', 'inference.pt'):
        dest = job_dir / name
        try:
            urls = links[name]
            with dest.open('xb') as out:
                for url in urls if isinstance(urls, list) else [urls]:
                    with urllib.request.urlopen(url, timeout=60) as src:
                        shutil.copyfileobj(src, out)
        except Exception as err:
            raise RuntimeError(f'{name} download failed: {type(err).__name__}') from None
        with dest.open('rb') as src:
            if hashlib.file_digest(src, 'sha256').hexdigest() != expected[name]['sha256']:
                raise ValueError(f'{name} checksum mismatch')
download_inputs()
_astra_result = dict(verified=True)
'''


def check_stop(args, delay=0):
    stop = getattr(args, 'stop', None)
    if stop is not None:
        if stop.wait(delay):
            raise InterruptedError('stopping T4 pipeline')
    elif delay:
        time.sleep(delay)


def hf_command(args, epoch, *params):
    env = dict(os.environ, HF_HUB_DISABLE_XET='1')
    if getattr(args, 'proxy', None):
        for name in ('HTTP_PROXY', 'HTTPS_PROXY', 'ALL_PROXY'):
            env[name] = env[name.lower()] = args.proxy
    for attempt in range(5):
        check_stop(args)
        try:
            staged = subprocess.run([args.hf_python, student_hf.__file__, *params], env=env,
                                    capture_output=True, text=True, timeout=900)
        except subprocess.TimeoutExpired:
            error = 'timeout'
        else:
            if not staged.returncode:
                return staged.stdout
            error = staged.stdout.strip()
            error = error if error.isidentifier() else 'unknown'
            if staged.returncode != 75:
                break
        if attempt < 4:
            delay = 10 * 2**attempt
            log(f'E{epoch} HF {error}; retry {attempt+1}/4 in {delay}s')
            check_stop(args, delay)
    raise RuntimeError(f'E{epoch} HF staging failed: {error}')


def stage_inputs(args, weights, epoch, *, split=False):
    flags = ['--split'] if split else []
    manifest = json.loads(hf_command(args, epoch, weights, args.simulator, str(epoch), *flags))
    if (manifest['repo'] != student_hf.REPO or any(manifest['files'][f.name]['sha256'] != bridge.digest(f)
                                                   for f in (weights, args.simulator))):
        raise ValueError('HF inputs differ from local files')
    log(f"E{epoch} staged private HF revision {manifest['revision']}")
    return manifest


def remote_eval(client, bundle, simulator_sha, weights, result, *, manifest=None, commit=None, stop=None):
    if manifest is None:
        probe = bridge.remote_setup(client, bundle, simulator_sha, 'T4')
    else:
        checkout = client.execute(f'revision = {commit!r}\n' + CHECKOUT)
        if checkout['commit'] != commit:
            raise ValueError('unexpected GitHub revision')
        log(f'GitHub checkout verified at {commit}; downloading HF inputs')
        client.upload(weights.parent / 'links.json', f'{bridge.REMOTE}/.links.json')
        client.execute(f"expected = {manifest['files']!r}\n" + FETCH)
        probe = bridge.remote_probe(client, simulator_sha, 'T4')
    log(f'worker preflight {client.execute(PREFLIGHT)}')
    if manifest is None:
        log(f'uploading {weights.stat().st_size} bytes of inference weights')
        client.upload(weights, f'{bridge.REMOTE}/inference.pt', chunk_bytes=2**21, parallel=4)
    log(f'worker {client.execute(LAUNCH)}')
    while True:
        delay = min(15, client.remaining())
        if stop is None:
            time.sleep(delay)
        elif stop.wait(delay):
            raise InterruptedError('stopping T4 worker')
        status = client.execute(POLL)
        if status['rc'] is not None:
            break
        log(f"{client.session}: " + (status['tail'].splitlines()[-1] if status['tail'].strip() else 'starting'))
    if status['rc'] != 0:
        raise RuntimeError(status['tail'])
    if not 0 < status['size'] < 8 * 2**20:
        raise ValueError('unexpected T4 result size')
    client.download(f'{bridge.REMOTE}/result.json', result, size=status['size'], sha256=status['sha256'])
    summary, rows = json.loads(result.read_text())
    summary.update(probe=probe, session=client.session)
    return summary, rows


def validate(summary, rows, identity, simulator):
    queue.check_summary(summary)
    if (any(summary.get(k) != v for k, v in identity.items())
            or 'T4' not in summary['gpu'].split()
            or summary['binaries']['libastrals_sim.so'] != simulator
            or [r['seed'] for r in rows] != queue.cohort_seeds()
            or sum(r['result'] == 'victory' for r in rows) != summary['wins']
            or sum(r['cleared'] for r in rows) != summary['total_cleared']
            or sum(r['decisions'] for r in rows) != summary['decisions']):
        raise ValueError('T4 provenance, seed order or totals mismatch')


def checkpoint_identity(checkpoint, epoch, start, args):
    return dict(commit=start['commit'], eval_commit=args.commit, epoch=epoch,
                checkpoint_sha256=bridge.digest(checkpoint), cohort=queue.COHORT,
                device='colab-t4', precision='fp16-amp')


def prepare(checkpoint, epoch, start, args, tmp):
    weights = tmp / 'inference.pt'
    saved = queue.checked_checkpoint(checkpoint, start, epoch)
    payload = {k: saved[k] for k in ('format', 'abi', 'contract', 'feature_schema', 'model')}
    identity = checkpoint_identity(checkpoint, epoch, start, args)
    queue.torch.save(dict(payload, identity=identity), weights)
    del saved, payload
    return weights, identity


def eval_epoch(checkpoint, epoch, start, args, prepared=None):
    out = args.output / checkpoint.stem
    previous = getattr(args, 'previous', None)
    if previous and (previous / checkpoint.stem / 'eval.json').is_file():
        out = previous / checkpoint.stem
    result, rows_path = out / 'eval.json', out / 'rows.jsonl'
    simulator = start['sha256']['simulator']
    identity = checkpoint_identity(checkpoint, epoch, start, args)
    if result.exists():
        summary = json.loads(result.read_text())
        if summary['sha256'] != dict(start['sha256'], checkpoint=identity['checkpoint_sha256'],
                                     rows=bridge.digest(rows_path)):
            raise ValueError('cached T4 artifact mismatch')
        validate(summary, [json.loads(line) for line in rows_path.read_text().splitlines()], identity, simulator)
    else:
        log(f'{checkpoint.stem}: preparing {queue.EPISODES} campaigns')
        with tempfile.TemporaryDirectory(dir=args.output) as tmp:
            options = {}
            if prepared is None:
                weights, _ = prepare(checkpoint, epoch, start, args, Path(tmp))
                if args.bundle is None:
                    options = dict(manifest=stage_inputs(args, weights, epoch), commit=args.commit)
            else:
                weights, exported, manifest = prepared
                if exported != identity or bridge.digest(weights) != manifest['files']['inference.pt']['sha256']:
                    raise ValueError('staged checkpoint changed')
                metadata = weights.parent / 'manifest.json'
                metadata.write_text(json.dumps(manifest))
                hf_command(args, epoch, '--sign', metadata)
                check_stop(args)
                options = dict(manifest=manifest, commit=args.commit, stop=args.stop)
            with runtime(args.colab_bin, epoch, args.deadline_s) as client:
                summary, rows = remote_eval(client, args.bundle, simulator, weights, Path(tmp) / 'result.json', **options)
            validate(summary, rows, dict(identity, inference_sha256=bridge.digest(weights)), simulator)
            out.mkdir(exist_ok=True)
            stage = Path(tmp) / 'rows.jsonl'
            stage.write_text(''.join(json.dumps(row, allow_nan=False) + '\n' for row in rows))
            summary.update(sha256=dict(start['sha256'], checkpoint=identity['checkpoint_sha256'],
                                       rows=bridge.digest(stage)))
            if args.bundle is None:
                summary.update(hf=options['manifest'], launcher_sha256=args.launcher_sha256,
                               launcher_commit=getattr(args, 'launcher', args.commit))
            else:
                summary.update(bundle_sha256=bridge.digest(args.bundle))
            marker = Path(tmp) / 'eval.json'
            marker.write_text(json.dumps(summary, indent=2, allow_nan=False) + '\n')
            stage.replace(rows_path)
            marker.replace(result)
    return summary['wins'], summary['total_cleared']


@contextmanager
def cancel_on_interrupt(args):
    args.stop = Event()
    try:
        yield
    except KeyboardInterrupt:
        args.stop.set()
        raise


def pipeline(run, start, args, handoff=None):
    """One uploader and one or two disposable T4 slots; only the coordinator publishes best."""
    capacity = getattr(args, 't4_slots', 2)
    if capacity not in (1, 2):
        raise ValueError('expected one or two T4 slots')
    scores = {}
    pending = {}
    next_epoch = 1
    best = None

    def upload(checkpoint, epoch, tmp):
        log(f'E{epoch} preparing private inputs')
        weights, identity = prepare(checkpoint, epoch, start, args, tmp)
        manifest = stage_inputs(args, weights, epoch, split=True)
        return weights, identity, manifest

    def finish(epoch, score):
        nonlocal best
        log(f'E{epoch} verified wins={score[0]} total_cleared={score[1]}')
        scores[epoch] = score
        if best is None or (score, -epoch) > (scores[best], -best):
            best = epoch
            queue.publish_best(args.output, run / f'epoch-{best:06d}.pt', log)

    # Validate all cached epochs first, including later results after an interrupted gap.
    for folder in (args.previous, args.output):
        for marker in sorted(folder.glob('epoch-??????/eval.json')):
            epoch = int(marker.parent.name[6:])
            if epoch in scores:
                raise ValueError('duplicate cached epoch')
            checkpoint = run / f'{marker.parent.name}.pt'
            scores[epoch] = eval_epoch(checkpoint, epoch, start, args)
    if scores:
        prior = max(scores, key=lambda k: (scores[k], -k))
        finish(prior, scores[prior])
        log(f'reused {len(scores)} verified epochs')

    def drain_previous(epoch):
        log(f'E{epoch} reserved for previous queue; waiting for lock')
        deadline = time.monotonic() + args.deadline_s
        while True:
            try:
                fcntl.flock(handoff, fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except BlockingIOError:
                if time.monotonic() >= deadline:
                    raise TimeoutError('previous queue still active')
                check_stop(args, 1)
        checkpoint = run / f'epoch-{epoch:06d}.pt'
        if not (args.previous / checkpoint.stem / 'eval.json').is_file():
            raise RuntimeError('previous queue stopped without a result; restart normally')
        return eval_epoch(checkpoint, epoch, start, args)

    with tempfile.TemporaryDirectory(dir=args.output) as root, ThreadPoolExecutor(1) as uploader, \
            ThreadPoolExecutor(capacity) as slots, cancel_on_interrupt(args):
        if handoff is not None:
            if set(scores) != set(range(1, args.handoff_epoch)) or args.handoff_epoch < 1:
                raise ValueError('expected verified prefix before handoff epoch')
            pending[slots.submit(drain_previous, args.handoff_epoch)] = args.handoff_epoch
            next_epoch = args.handoff_epoch + 1
        staged = None
        while True:
            for future in list(pending):
                if future.done():
                    epoch = pending.pop(future)
                    finish(epoch, future.result())
                    if handoff is None or epoch != args.handoff_epoch:
                        shutil.rmtree(Path(root) / str(epoch))
            if staged is not None and staged.done() and len(pending) < capacity:
                prepared = staged.result()
                work = slots.submit(eval_epoch, checkpoint, next_epoch, start, args, prepared)
                pending[work] = next_epoch
                staged = None
                next_epoch += 1
            if staged is None:
                while next_epoch in scores:
                    next_epoch += 1
                checkpoint = run / f'epoch-{next_epoch:06d}.pt'
                done = (run / 'train.done').exists()
                if checkpoint.is_file():
                    tmp = Path(root) / str(next_epoch)
                    tmp.mkdir(mode=0o700)
                    staged = uploader.submit(upload, checkpoint, next_epoch, tmp)
                elif done and not pending:
                    if any(int(p.stem[6:]) > next_epoch for p in run.glob('epoch-??????.pt')):
                        raise ValueError(f'missing {checkpoint}')
                    return
            active = list(pending)
            if staged is not None and len(pending) < capacity:
                active.append(staged)
            if active:
                wait(active, timeout=3, return_when=FIRST_COMPLETED)
            else:
                time.sleep(3)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('spec', type=Path)
    parser.add_argument('--handoff-epoch', type=int, help='reserve one slot for a draining previous evaluator')
    parser.add_argument('--shared', type=Path, default=bridge.SHARED)
    parser.add_argument('--hf-python', type=Path, default=Path.home() / '.hf-cli/venv/bin/python')
    args = parser.parse_args()
    spec = json.loads(args.spec.read_text())
    args.output = args.shared / spec['output']
    args.colab_bin = args.shared / '.venv/bin/colab'
    args.deadline_s = spec['deadline_s']
    run = args.shared / spec['training_run']
    start = queue.wait_start(run)
    if start['commit'] != spec['training_commit'] or spec['cohort'] != queue.COHORT:
        raise ValueError('unexpected training run or cohort')
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / 'queue.lock').open('a') as lock, bridge.stop_signals():
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        simulator = (args.shared / spec['simulator']).resolve()
        os.environ['ASTRALS_SIM_LIBRARY'] = str(simulator)
        queue.select_simulator(start['sha256']['simulator'])
        if subprocess.check_output(['git', '-C', ROOT, 'status', '--porcelain']):
            raise RuntimeError('run from a clean, pinned checkout')
        args.commit = subprocess.check_output(['git', '-C', ROOT, 'rev-parse', 'HEAD'], text=True).strip()
        subprocess.run(['git', '-C', ROOT, 'diff', '--exit-code', '--quiet', spec['commit'], args.commit,
                        '--', 'python', 'harness/colab_collect.py', 'harness/colab_student_eval.py',
                        'harness/student_hf.py'], check=True)
        if spec.get('hf_repo'):
            args.simulator = simulator
            args.bundle = None
            args.launcher_sha256 = dict(simulator=bridge.digest(simulator), colab=bridge.digest(args.colab_bin),
                                        hf_python=bridge.digest(args.hf_python), python=bridge.digest(Path(sys.executable)))
            if spec['hf_repo'] != student_hf.REPO or args.launcher_sha256 != spec['sha256']:
                raise ValueError('HF repository or binary mismatch')
        else:
            args.bundle = args.output / 'runtime.tar.gz'
            bridge.build_bundle(args.bundle, simulator)
        log(f'training={start["commit"]} launcher={args.commit}')
        if 't4_slots' not in spec['config']:
            queue.follow(run, args.output, start, args, eval_epoch, log)
            return
        args.t4_slots = spec['config']['t4_slots']
        if args.bundle is not None:
            raise ValueError('T4 pipeline requires private HF transport')
        args.launcher, args.commit = args.commit, spec['worker_commit']
        subprocess.run(['git', '-C', ROOT, 'diff', '--exit-code', '--quiet', args.commit, args.launcher,
                        '--', 'python', 'data', 'src/legend', bridge.REGISTRY, ':!python/test_*.py'], check=True)
        args.proxy = spec['hf_proxy']
        args.previous = args.shared / spec['previous_output']
        with (args.previous / 'queue.lock').open('a') as old:
            log(f'pipeline launcher={args.launcher} worker={args.commit} slots={args.t4_slots}')
            try:
                fcntl.flock(old, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                if args.handoff_epoch is None:
                    raise
                pipeline(run, start, args, old)
            else:
                pipeline(run, start, args)


if __name__ == '__main__':
    main()
