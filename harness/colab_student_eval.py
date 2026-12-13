"""Ordered student queue: one disposable Colab T4 per immutable checkpoint."""

import argparse
from contextlib import contextmanager
import fcntl
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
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
        client.start('T4')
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
            with urllib.request.urlopen(links[name], timeout=60) as src, dest.open('xb') as out:
                shutil.copyfileobj(src, out)
        except Exception as err:
            raise RuntimeError(f'{name} download failed: {type(err).__name__}') from None
        with dest.open('rb') as src:
            if hashlib.file_digest(src, 'sha256').hexdigest() != expected[name]['sha256']:
                raise ValueError(f'{name} checksum mismatch')
download_inputs()
_astra_result = dict(verified=True)
'''


def stage_inputs(args, weights, epoch):
    staged = subprocess.run([args.hf_python, student_hf.__file__, weights, args.simulator, str(epoch)],
                            capture_output=True, text=True, timeout=900)
    if staged.returncode:
        error = staged.stdout.strip()
        raise RuntimeError('HF staging failed: ' + (error if error.isidentifier() else 'check local hf setup'))
    manifest = json.loads(staged.stdout)
    if (manifest['repo'] != student_hf.REPO or any(manifest['files'][f.name]['sha256'] != bridge.digest(f)
                                                   for f in (weights, args.simulator))):
        raise ValueError('HF inputs differ from local files')
    log(f"verified private HF revision {manifest['revision']} before allocation")
    return manifest


def remote_eval(client, bundle, simulator_sha, weights, result, *, manifest=None, commit=None):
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
        time.sleep(min(15, client.remaining()))
        status = client.execute(POLL)
        if status['rc'] is not None:
            break
        log(status['tail'].splitlines()[-1] if status['tail'].strip() else 'starting')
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


def eval_epoch(checkpoint, epoch, start, args):
    out = args.output / checkpoint.stem
    result, rows_path = out / 'eval.json', out / 'rows.jsonl'
    simulator = start['sha256']['simulator']
    identity = dict(commit=start['commit'], eval_commit=args.commit, epoch=epoch,
                    checkpoint_sha256=bridge.digest(checkpoint), cohort=queue.COHORT,
                    device='colab-t4', precision='fp16-amp')
    if result.exists():
        summary = json.loads(result.read_text())
        if summary['sha256'] != dict(start['sha256'], checkpoint=identity['checkpoint_sha256'],
                                     rows=bridge.digest(rows_path)):
            raise ValueError('cached T4 artifact mismatch')
        validate(summary, [json.loads(line) for line in rows_path.read_text().splitlines()], identity, simulator)
    else:
        log(f'{checkpoint.stem}: preparing {queue.EPISODES} campaigns')
        saved = queue.checked_checkpoint(checkpoint, start, epoch)
        with tempfile.TemporaryDirectory(dir=args.output) as tmp:
            weights = Path(tmp) / 'inference.pt'
            payload = {k: saved[k] for k in ('format', 'abi', 'contract', 'feature_schema', 'model')}
            queue.torch.save(dict(payload, identity=identity), weights)
            del payload, saved
            options = {}
            if args.bundle is None:
                options = dict(manifest=stage_inputs(args, weights, epoch), commit=args.commit)
            with runtime(args.colab_bin, epoch, args.deadline_s) as client:
                summary, rows = remote_eval(client, args.bundle, simulator, weights, Path(tmp) / 'result.json', **options)
            validate(summary, rows, dict(identity, inference_sha256=bridge.digest(weights)), simulator)
            out.mkdir(exist_ok=True)
            stage = Path(tmp) / 'rows.jsonl'
            stage.write_text(''.join(json.dumps(row, allow_nan=False) + '\n' for row in rows))
            summary.update(sha256=dict(start['sha256'], checkpoint=identity['checkpoint_sha256'],
                                       rows=bridge.digest(stage)))
            if args.bundle is None:
                summary.update(hf=options['manifest'], launcher_sha256=args.launcher_sha256)
            else:
                summary.update(bundle_sha256=bridge.digest(args.bundle))
            marker = Path(tmp) / 'eval.json'
            marker.write_text(json.dumps(summary, indent=2, allow_nan=False) + '\n')
            stage.replace(rows_path)
            marker.replace(result)
    return summary['wins'], summary['total_cleared']


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('spec', type=Path)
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
        log(f'training={start["commit"]} eval={args.commit}')
        queue.follow(run, args.output, start, args, eval_epoch, log)


if __name__ == '__main__':
    main()
