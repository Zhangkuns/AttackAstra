#!/usr/bin/env python3
"""Feed a live local Legend DAgger trainer from a fresh Colab GPU session."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import signal
import subprocess
import sys
import tarfile
import tempfile
import time
from uuid import uuid4
import zipfile

REPO = Path(__file__).resolve().parents[1]
SHARED = Path('/home/zks/Disk/AIAgent/AttackAstra')
REGISTRY = 'docs/offline-training/preregistration.json'
SIMULATOR = SHARED / 'target/release/libastrals_sim.so'
DEFAULT_INIT = SHARED / '.local/offline-training/p7-p2-ablation/p2-struct-anneal-100m/best.pt'
REMOTE = '/content/astra'
MARKER = '__ASTRA_COLAB_RESULT__='
TRANSFER_CHUNK_BYTES = 8 * 2**20
TAG = re.compile(r'colab[0-9]+')
SHARD = re.compile(r'(colab[0-9]+)-([0-9]{5,})\.npz')
CONTRACT = dict(method='on_policy_reverse_kl', kind='rollout_shards', batch_size=256,
                sims=16, tau=.9, frozen_teacher=True, dagger_beta=.5, battle_ppo_weight=.25,
                k=4, strength=.06, min_visits=4, teacher_delta_clamp=3., rollout_temp=.7,
                camp_rollout_temp=.5, max_decisions=512, max_battle_actions=128)
BASE, STRIDE = 65_000_000_000_000, 10_000_000
RUST_PRIOR_INPUTS = ('src/legend/battle.rs', 'src/legend/battle/scroll.rs',
                     'src/legend/battle/summon.rs', 'src/legend/camp.rs')


class BridgeError(RuntimeError):
    pass


class AccessRestricted(BridgeError):
    pass


def classify_cli_error(output, *, successful=False):
    """Return a fixed label. CLI output can contain signed URLs and credentials."""
    if re.search(r"verify (?:that )?you are human|human verification|captcha|turnstile|challenge-platform|proof.of.work", output, re.I):
        return "human_verification"
    statuses = re.findall(
        r"\b(?:HTTP(?:/\d(?:\.\d+)?)?(?: error)?|status(?: code)?|response code)[:= ]+([45]\d{2})\b"
        r"|\b([45]\d{2}) (?:Client Error|Server Error|Unauthorized|Forbidden|Too Many Requests|Payload Too Large)",
        output, re.I,
    )
    codes = {left or right for left, right in statuses}
    access_error = re.search(
        r"^\s*(?:\[colab\]\s+|(?:[\w.]+\.)?ColabRequestError:[ \t]*"
        r"(?:Failed to issue request [^\r\n]+?:[ \t]*)?)?"
        r"(?:Forbidden|Unauthorized)[ \t]*[.!]?[ \t]*$",
        output, re.I | re.M,
    )
    if codes & {"401", "403", "407", "451"} or access_error:
        return "access_denied"
    quota_error = re.search(
        r"^[ \t]*(?:[\w.]+\.)?TooManyAssignmentsError(?:[ \t]*:.*|[ \t]*$)"
        r"|^[ \t]*(?:\[colab\][ \t]+)?(?:GPU |compute(?: unit)? |Colab )?quota (?:is |has been )?exhausted[.!]?[ \t]*$"
        r"|^[ \t]*\[colab\][ \t]+Allocation refused \(precondition failed\)\.",
        output, re.I | re.M,
    )
    if quota_error:
        return "quota_exhausted"
    if "429" in codes:
        return "rate_limited"
    if successful:
        return "unknown"
    if re.search(r"access denied|permission denied|authentication required|not authorized", output, re.I):
        return "access_denied"
    if re.search(r"rate limit(?:ed| exceeded)?|too many requests", output, re.I):
        return "rate_limited"
    if "413" in codes or re.search(r"payload too large|request entity too large|request body too large", output, re.I):
        return "payload_too_large"
    if any(code.startswith("5") for code in codes):
        return "service_unavailable"
    if re.search(r"timed out|timeout", output, re.I):
        return "timeout"
    return "unknown"


ACCESS_RESTRICTIONS = {"access_denied", "human_verification", "quota_exhausted", "rate_limited"}


def emit(event, **fields):
    print(json.dumps(dict(event=event, **fields), allow_nan=False), flush=True)


def digest(path):
    with path.open('rb') as file:
        return hashlib.file_digest(file, 'sha256').hexdigest()


def build_bundle(path, simulator, repo=REPO):
    def git(*args):
        return subprocess.check_output(['git', '-C', str(repo), *args], timeout=30)

    commit = git('rev-parse', 'HEAD').decode().strip()
    candidates = git('ls-tree', '-rz', '--name-only', commit, 'python').decode().split('\0')
    sources = [name for name in candidates if name.endswith('.py') and not Path(name).name.startswith('test_')]
    assets = ['data/legend-camp-catalog.json', 'data/legend-upgrade-catalog-dump.json',
              'data/entity-qwen4-priors.npz', *RUST_PRIOR_INPUTS, REGISTRY]
    committed = path.with_name('committed.tar')
    with committed.open('wb') as handle:
        subprocess.run(['git', '-C', str(repo), 'archive', commit, *sources, *assets],
                       stdout=handle, check=True, timeout=30)
    with tarfile.open(committed) as source, tarfile.open(path, 'w:gz') as output:
        # git archive can represent symlinks. Refuse anything except regular files/directories.
        for member in source:
            if not (member.isfile() or member.isdir()):
                raise BridgeError(f'unsupported bundle entry: {member.name}')
            output.addfile(member, source.extractfile(member) if member.isfile() else None)
        output.add(simulator, arcname='libastrals_sim.so', recursive=False)
    committed.unlink()
    return commit


def read_contract(manifest, expected):
    if not isinstance(manifest, dict):
        raise BridgeError('invalid shard manifest')
    for name, value in expected.items():
        if name not in manifest or manifest[name] != value:
            raise BridgeError(f'shard manifest field {name!r} differs from the local data contract')


@contextmanager
def manifest_edit(shards, expected):
    path = shards / 'manifest.json'
    with (shards / '.manifest.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        manifest = json.loads(path.read_text())
        read_contract(manifest, expected)
        yield manifest
        temporary = shards / '.colab-manifest.tmp'
        temporary.write_text(json.dumps(manifest, indent=2, allow_nan=False) + '\n')
        os.replace(temporary, path)


def reserve_collectors(shards, expected, args, commit, simulator_sha):
    with manifest_edit(shards, expected) as manifest:
        if (any(TAG.fullmatch(entry['shard_tag']) for entry in manifest['collectors'])
                or any(SHARD.fullmatch(path.name) for path in shards.glob('colab*.npz'))):
            raise BridgeError('this output has already reserved Colab seed ranges. Use a fresh local loop to attach again')
        ranges_end = BASE + STRIDE * args.collectors
        for entry in manifest['collectors']:
            if entry['seed_base'] < ranges_end and max(entry['seed_base'] + 1, entry['seed_next']) > BASE:
                raise BridgeError('Colab seed ranges overlap an existing collector')
        for index in range(args.collectors):
            base = BASE + STRIDE * index
            # Reserve the whole span against local collectors, even after release.
            manifest['collectors'].append(dict(
                shard_tag=f'colab{index}', seed=201 + index, seed_base=base, seed_next=base + STRIDE,
                last_reserved=0, workers=args.workers, torch_threads=1, iterations=None, complete=False,
                device='cuda:0', fast_inference=True, fast_precision='fp32' if args.gpu == 'T4' else 'bf16',
                commit=commit, simulator_sha256=simulator_sha, colab_session=args.session, colab_gpu=args.gpu,
                watch_weights=f'{REMOTE}/latest.pt'))
        manifest['complete'] = False


def finish_collectors(shards, expected, session):
    with manifest_edit(shards, expected) as manifest:
        for entry in manifest['collectors']:
            if entry.get('colab_session') == session:
                entry['complete'] = True
        manifest['complete'] = all(entry.get('complete', True) for entry in manifest['collectors'])


class Colab:
    """Run only documented CLI commands with bounded wall time and private session state."""

    def __init__(self, binary, session, config, deadline=None):
        self.binary = str(binary)
        self.session = session
        self.config = config
        self.deadline = deadline
        self.access_restriction = None

    def remaining(self):
        if self.deadline is None:
            return math.inf
        remaining = self.deadline - time.monotonic()
        if remaining <= 0:
            raise BridgeError('Colab bridge wall-clock deadline exceeded')
        return remaining

    def command(self, action, *args, code=None, timeout=120, cleanup=False, default_config=False):
        if self.access_restriction and action != 'stop':
            raise AccessRestricted(f'Colab access blocked ({self.access_restriction})')
        prefix = [] if default_config else ['--config', str(self.config)]
        stdin = {'input': code} if code is not None else {'stdin': subprocess.DEVNULL}
        try:
            result = subprocess.run([self.binary, *prefix, action, *map(str, args)],
                                    text=True, capture_output=True,
                                    timeout=timeout if cleanup else min(timeout, self.remaining()), **stdin)
        except subprocess.TimeoutExpired:
            raise BridgeError(f'colab {action} timed out') from None
        # Inspect only for fixed failure labels, including challenges returned with exit 0.
        # Bridge result lines contain remote training logs, which are application data.
        stdout_lines = (line for line in result.stdout.splitlines() if not line.startswith(MARKER))
        diagnostic = '\n'.join((result.stderr, *stdout_lines))
        category = classify_cli_error(diagnostic, successful=result.returncode == 0)
        if category in ACCESS_RESTRICTIONS:
            self.access_restriction = category
            raise AccessRestricted(f'colab {action} blocked ({category})')
        if result.returncode:
            raise BridgeError(f'colab {action} failed (exit {result.returncode}, {category})')
        return result.stdout

    def check_name(self):
        sessions = self.command('sessions', default_config=True, timeout=30)
        if re.search(rf'\[{re.escape(self.session)}\]', sessions):
            raise BridgeError(f'Colab session {self.session} already exists. Choose a fresh --session')

    def start(self, gpu):
        self.command('new', '-s', self.session, '--gpu', gpu)

    def stop(self):
        self.command('stop', '-s', self.session, cleanup=True, timeout=45)

    def usage(self, phase):
        try:
            output = self.command('usage', cleanup=phase != 'before_start', timeout=15)
        except BridgeError as error:
            if isinstance(error, AccessRestricted) and phase == 'before_start':
                raise
            emit('colab_usage_unavailable', phase=phase, error=str(error))
        else:
            # The documented usage command reports rate and balance.
            emit('colab_usage', phase=phase, usage=output.strip())

    def execute(self, body):
        marker = f'{MARKER}{uuid4().hex}:'
        lines = '\n'.join('    ' + line for line in body.strip().splitlines())
        code = f'''import json
try:
{lines}
except Exception as _astra_error:
    _astra_result = {{"error": f"{{type(_astra_error).__name__}}: {{_astra_error}}"}}
print({marker!r} + json.dumps(_astra_result, allow_nan=False), flush=True)
'''
        output = self.command('exec', '-s', self.session, '--timeout', '115', code=code)
        for line in reversed(output.splitlines()):
            if line.startswith(marker):
                result = json.loads(line[len(marker):])
                if 'error' in result:
                    raise BridgeError(f'Colab execution failed: {result["error"]}')
                return result
        raise BridgeError('colab exec did not return a bridge response')

    @contextmanager
    def transfer_directory(self):
        directory = f'{REMOTE}/transfer-{uuid4().hex}'
        try:
            self.execute(f"from pathlib import Path\nPath({directory!r}).mkdir(mode=0o700)\n_astra_result = {{}}")
            yield directory
        finally:
            transfer_error = sys.exception()
            # Once access is restricted, do not make more data requests. The caller
            # still releases the session it owns through the normal lifecycle.
            if not self.access_restriction:
                try:
                    self.execute(f"import shutil\nfrom pathlib import Path\n"
                                 f"transfer = Path({directory!r})\n"
                                 "if transfer.exists():\n    shutil.rmtree(transfer)\n_astra_result = {}")
                except BridgeError as error:
                    emit('colab_transfer_cleanup_unavailable', error=str(error))
                    if transfer_error is None or isinstance(error, AccessRestricted):
                        raise

    def upload(self, local_path, remote_path, *, chunk_bytes=None, parallel=1):
        chunk_bytes = chunk_bytes or TRANSFER_CHUNK_BYTES
        size = local_path.stat().st_size
        expected = digest(local_path)
        with self.transfer_directory() as remote_stage:
            if size <= chunk_bytes:
                self.command('upload', '-s', self.session, local_path, f'{remote_stage}/artifact')
                part_count = 0
            else:
                part_count = (size + chunk_bytes - 1) // chunk_bytes
                with tempfile.TemporaryDirectory(dir=local_path.parent) as temporary:
                    def send(index):
                        self.remaining()
                        part_path = Path(temporary) / f'part-{index}'
                        with local_path.open('rb') as source:
                            source.seek(index * chunk_bytes)
                            part_path.write_bytes(source.read(chunk_bytes))
                        self.command('upload', '-s', self.session, part_path, f'{remote_stage}/part-{index}')
                        part_path.unlink()
                    with ThreadPoolExecutor(max_workers=parallel) as pool:
                        for done, _ in enumerate(pool.map(send, range(part_count)), 1):
                            if done % 10 == 0:
                                emit('upload_progress', parts=done, total=part_count)
            self.execute(f'''import hashlib, os, shutil
from pathlib import Path
transfer = Path({remote_stage!r})
artifact = transfer / 'artifact'
if {part_count}:
    with artifact.open('wb') as combined:
        for index in range({part_count}):
            with (transfer / f'part-{{index}}').open('rb') as part:
                shutil.copyfileobj(part, combined)
with artifact.open('rb') as combined:
    if artifact.stat().st_size != {size} or hashlib.file_digest(combined, 'sha256').hexdigest() != {expected!r}:
        raise ValueError('uploaded artifact checksum or size mismatch')
os.replace(artifact, {str(remote_path)!r})
_astra_result = {{}}
''')

    def download(self, remote_path, local_path, *, size, sha256):
        with tempfile.TemporaryDirectory(dir=local_path.parent, prefix='.colab-transfer-') as temporary:
            staged = Path(temporary) / 'artifact'
            if size <= TRANSFER_CHUNK_BYTES:
                self.command('download', '-s', self.session, remote_path, staged)
            else:
                part_count = (size + TRANSFER_CHUNK_BYTES - 1) // TRANSFER_CHUNK_BYTES
                with self.transfer_directory() as remote_stage:
                    self.execute(f'''import hashlib
from pathlib import Path
transfer = Path({remote_stage!r})
sha = hashlib.sha256()
with Path({str(remote_path)!r}).open('rb') as source:
    for index in range({part_count}):
        expected_size = min({TRANSFER_CHUNK_BYTES}, {size} - index * {TRANSFER_CHUNK_BYTES})
        part = source.read(expected_size)
        if len(part) != expected_size:
            raise ValueError('remote artifact size mismatch')
        (transfer / f'part-{{index}}').write_bytes(part)
        sha.update(part)
    if source.read(1) or sha.hexdigest() != {sha256!r}:
        raise ValueError('remote artifact checksum or size mismatch')
_astra_result = {{}}
''')
                    with staged.open('wb') as combined:
                        for index in range(part_count):
                            part = Path(temporary) / 'part'
                            self.command('download', '-s', self.session, f'{remote_stage}/part-{index}', part)
                            expected_size = min(TRANSFER_CHUNK_BYTES, size - index * TRANSFER_CHUNK_BYTES)
                            if part.stat().st_size != expected_size:
                                raise BridgeError('downloaded part size mismatch')
                            with part.open('rb') as handle:
                                shutil.copyfileobj(handle, combined)
            self.remaining()
            if staged.stat().st_size != size or digest(staged) != sha256:
                raise BridgeError('downloaded artifact checksum or size mismatch')
            self.remaining()
            os.replace(staged, local_path)


def remote_setup(transport, bundle, simulator_sha, gpu):
    transport.execute(f'''from pathlib import Path
root = Path({REMOTE!r})
root.mkdir(exist_ok=False)
_astra_result = {{}}
''')
    transport.upload(bundle, f'{REMOTE}/runtime.tar.gz')
    transport.execute(f'''import tarfile
with tarfile.open(root / 'runtime.tar.gz') as archive:
    archive.extractall(root, filter='data')
(root / 'runtime.tar.gz').unlink()
_astra_result = {{}}
''')
    return remote_probe(transport, simulator_sha, gpu)


def remote_probe(transport, simulator_sha, gpu):
    result = transport.execute(f'''import ctypes, hashlib, os, platform, shutil, sys
from pathlib import Path
root = Path({REMOTE!r})
with (root / 'libastrals_sim.so').open('rb') as binary:
    simulator_sha = hashlib.file_digest(binary, 'sha256').hexdigest()
if simulator_sha != {simulator_sha!r}:
    raise ValueError('simulator checksum mismatch')
ctypes.CDLL(str(root / 'libastrals_sim.so'))
import numpy, torch, triton
if not torch.cuda.is_available():
    raise RuntimeError('remote torch has no CUDA device')
torch.empty(1, device='cuda:0').fill_(1)
torch.cuda.synchronize()
gpu_name = torch.cuda.get_device_name(0)
if not any(part == {gpu!r} or part.startswith({gpu!r} + '-') for part in gpu_name.split()):
    raise RuntimeError(f'expected {gpu}, found {{gpu_name}}')
accelerated_bf16 = torch.cuda.is_bf16_supported(including_emulation=False)
if {gpu!r} != 'T4' and not accelerated_bf16:
    raise RuntimeError('remote GPU does not support native BF16')
if shutil.which('gcc') is None:
    raise RuntimeError('C compiler required by torch.compile is missing')
os.chdir(root)
os.environ['ASTRALS_SIM_LIBRARY'] = str(root / 'libastrals_sim.so')
sys.path.insert(0, str(root / 'python'))
from astrals import Batch
with Batch(numpy.asarray([1], dtype=numpy.uint64), workers=1, scenario='legend-full-random') as batch:
    obs, legal = batch.observe()
    if obs.shape != (1, 448) or legal.shape != (1, 592):
        raise ValueError('simulator Legend ABI does not match')
_astra_result = dict(gpu=gpu_name, vcpus=len(os.sched_getaffinity(0)), torch=torch.__version__,
                     cuda=torch.version.cuda, triton=triton.__version__, glibc=platform.libc_ver(),
                     bf16=accelerated_bf16, memory_gib=torch.cuda.get_device_properties(0).total_memory / 2**30)
''')
    emit('colab_probe', **result)
    return result


class WeightsSync:
    def __init__(self, source, staging):
        self.source = source
        self.staging = staging
        self.signature = None
        self.version = 0

    def upload_latest(self, transport):
        try:
            source = self.source.open('rb')
        except FileNotFoundError:
            return
        with source:
            stat = os.fstat(source.fileno())
            signature = (stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns)
            if signature == self.signature:
                return
            with self.staging.open('wb') as destination:
                shutil.copyfileobj(source, destination)
        try:
            import torch
            payload = torch.load(self.staging, map_location='cpu', weights_only=False)
            version = payload.get('weights_version')
            if (payload.get('format') != 'legend-offline-checkpoint-v1' or type(version) is not int
                    or version <= self.version or 'ppo_optimizer' in payload or not all(
                        field in payload for field in ('model', 'ppo_battle_critic', 'ppo_outside_critic'))):
                raise BridgeError('invalid or non-increasing local latest.pt')
            del payload
            sha256 = digest(self.staging)
            started = time.monotonic()
            transport.upload(self.staging, f'{REMOTE}/latest.pt.upload')
            transport.execute(f'''with (root / 'latest.pt.upload').open('rb') as uploaded:
    if hashlib.file_digest(uploaded, 'sha256').hexdigest() != {sha256!r}:
        raise ValueError('uploaded student checksum mismatch')
os.replace(root / 'latest.pt.upload', root / 'latest.pt')
_astra_result = {{}}
''')
            self.signature, self.version = signature, version
            emit('colab_weights_uploaded', weights_version=version, bytes=stat.st_size,
                 seconds=time.monotonic() - started)
        finally:
            self.staging.unlink(missing_ok=True)


def launch_collectors(transport, args, init_sha):
    transport.execute(f'''import subprocess
with (root / 'init.pt').open('rb') as checkpoint_file:
    if hashlib.file_digest(checkpoint_file, 'sha256').hexdigest() != {init_sha!r}:
        raise ValueError('uploaded teacher checksum mismatch')
child_env = dict(os.environ, PYTHONPATH=str(root / 'python'), ASTRA_FAST_PRECISION={'fp32' if args.gpu == 'T4' else 'bf16'!r},
                 OMP_NUM_THREADS='1', MKL_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1')
child_env['ASTRALS_SIM_LIBRARY'] = str(root / 'libastrals_sim.so')
child_base = [sys.executable, '-u', 'python/train_legend_opd.py', '--init', 'init.pt',
              '--collect-only', '--forever', '--shard-dir', 'shards', '--watch-weights', 'latest.pt',
              '--batch-size', '256', '--sims', '16', '--tau', '.9', '--frozen-teacher', '--dagger-beta', '.5',
              '--battle-ppo-weight', '.25', '--fast-inference', '--device', 'cuda:0', '--torch-threads', '1',
              '--workers', {str(args.workers)!r}]
(root / 'logs').mkdir()
_astra_children = {{}}
for index in range({args.collectors}):
    tag = f'colab{{index}}'
    with (root / 'logs' / (tag + '.log')).open('wb') as log:
        _astra_children[tag] = subprocess.Popen(child_base + [
            '--shard-tag', tag, '--seed', str(201 + index), '--out', tag + '-unused.pt',
            '--reseed-base', str({BASE} + index * {STRIDE})], cwd=root, env=child_env,
            stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
_astra_result = dict(pids={{tag: child.pid for tag, child in _astra_children.items()}})
''')


def poll_remote(transport, offsets):
    return transport.execute(f'''old_offsets = {offsets!r}
collector_logs, records = {{}}, {{}}
for tag, child in _astra_children.items():
    with (root / 'logs' / (tag + '.log')).open('rb') as log:
        log.seek(old_offsets.get(tag, 0))
        chunk = log.read(65536)
        cut = chunk.rfind(b'\\n') + 1
        collector_logs[tag] = [old_offsets.get(tag, 0) + cut, chunk[:cut].decode('utf-8', 'replace')]
        # Shard logging follows the atomic rename. A shard may appear before this line does.
        log.seek(0)
        for line in log:
            if line.startswith(b'{{"shard":') and line.endswith(b'\\n'):
                record = json.loads(line)
                records[record['shard']] = record
pending = []
for shard in (root / 'shards').glob('colab*.npz'):
    if shard.name in records:
        stat = shard.stat()
        pending.append((stat.st_mtime_ns, shard.name, stat.st_size))
files = []
for mtime, name, size in sorted(pending)[:16]:
    with (root / 'shards' / name).open('rb') as shard_file:
        sha256 = hashlib.file_digest(shard_file, 'sha256').hexdigest()
    files.append(dict(name=name, bytes=size, sha256=sha256, mtime_ns=mtime, record=records[name]))
manifest_path = root / 'shards/manifest.json'
remote_manifest = json.loads(manifest_path.read_text()) if manifest_path.is_file() else None
if remote_manifest is not None:
    remote_manifest.pop('collectors', None)
    remote_manifest.pop('shards', None)
_astra_result = dict(logs=collector_logs, files=files, manifest=remote_manifest,
                     children={{tag: child.poll() for tag, child in _astra_children.items()}})
''')


def validate_rollout_v2(data, legal, root, provenance, batch_size):
    import numpy as np
    rows = len(legal)
    version = data['rollout_version']
    if version.shape or version.dtype.kind not in 'iu' or version.item() != 2 or provenance.get('rollout_version') != 2:
        raise BridgeError('expected a Rollout V2 shard')
    dtypes = dict(root_q_values='float32', root_visits='uint16', root_q_variance='float32',
                  network_value='float32', search_value='float32', executed_action='int16',
                  episode_outcome='int8', episode_id='uint64', decision_index='uint16',
                  pv_actions='int16', pv_length='uint8')
    fields = {key: data[key] for key in dtypes}
    for key, array in fields.items():
        shape = root.shape if key.startswith('root_') else (rows, 8) if key == 'pv_actions' else (rows,)
        if array.shape != shape or array.dtype != dtypes[key] or not np.isfinite(array).all():
            raise BridgeError(f'invalid V2 field {key}')
    searched, dagger = data['searched'], data['dagger']
    visited, visits = root >= 0, fields['root_visits']
    variance, q = fields['root_q_variance'], fields['root_q_values']
    if (not np.array_equal(visited, visits > 0) or not np.array_equal(visited.any(axis=1), searched)
            or (variance < 0).any() or variance[~visited].any() or q[~visited].any()):
        raise BridgeError('misaligned root statistics')
    value = fields['search_value']
    check = searched & (visits.max(axis=1) < 65535)
    weighted = (q[check].astype(np.float64) * visits[check]).sum(axis=1) / visits[check].sum(axis=1)
    if (not np.array_equal(value[~searched], fields['network_value'][~searched])
            or not np.allclose(value[check], weighted, rtol=1e-5, atol=1e-6)):
        raise BridgeError('inconsistent search value')
    pv, lengths = fields['pv_actions'], fields['pv_length']
    active = np.arange(8) < lengths[:, None]
    if ((lengths > 8).any() or not np.array_equal(lengths > 0, searched)
            or ((pv[active] < 0) | (pv[active] >= 592)).any() or (pv[~active] != -1).any()
            or not (root[searched] == pv[searched, :1]).any(axis=1).all()):
        raise BridgeError('invalid principal variation')
    executed = fields['executed_action']
    if (((executed < 0) | (executed >= 592)).any() or not legal[np.arange(rows), executed].all()
            or not np.array_equal(executed, np.where(dagger, pv[:, 0], data['actions']))):
        raise BridgeError('invalid executed action')
    episodes, outcomes = fields['episode_id'], fields['episode_outcome']
    order = np.argsort(episodes, kind='stable')
    ids, starts, counts = np.unique(episodes[order], return_index=True, return_counts=True)
    if (len(ids) != batch_size or ids[0] != provenance['seed_first'] or ids[-1] != provenance['seed_last']
            or not np.isin(outcomes, (-1, 0, 1)).all()
            or not np.array_equal(outcomes[order], np.repeat(outcomes[order[starts]], counts))
            or not np.array_equal(fields['decision_index'][order], np.arange(rows) - np.repeat(starts, counts))):
        raise BridgeError('invalid episode trajectory')


def validate_shard(path, description, expected, collector_count):
    """Check the disk contract before making the archive visible to the trainer."""
    import numpy as np
    name = description['name']
    match = SHARD.fullmatch(name)
    if match is None:
        raise BridgeError(f'invalid remote shard name: {name!r}')
    tag, sequence = match.groups()
    index = int(tag.removeprefix('colab'))
    if index >= collector_count or int(sequence) < 1:
        raise BridgeError(f'unreserved remote collector or shard number: {name}')
    try:
        with np.load(path, allow_pickle=False) as data:
            obs = data['obs']
            rows = len(obs)
            if not expected['batch_size'] <= rows <= expected['batch_size'] * expected['max_decisions']:
                raise BridgeError('invalid number of rows')
            schema = {'obs': ((rows, 448), 'int16'), 'legal': ((rows, 592), 'bool'),
                      'behavior_logp': ((rows, 592), 'float32'), 'teacher_reference': ((rows, 592), 'float32'),
                      'root_actions': ((rows, expected['k']), 'int16'),
                      'root_adjustments': ((rows, expected['k']), 'float32'),
                      'actions': ((rows,), 'int16'), 'preview_offsets': ((rows + 1,), 'int64')}
            schema.update({key: ((rows,), 'bool') for key in ('searched', 'battle', 'override', 'on_policy', 'dagger')})
            schema.update({key: ((rows,), 'float32') for key in ('sampled_logp', 'returns', 'advantages')})
            for key, (shape, dtype) in schema.items():
                array = data[key]
                if array.shape != shape or array.dtype != dtype:
                    raise BridgeError(f'invalid {key} shape or dtype')
            legal, chosen, root = data['legal'], data['actions'], data['root_actions']
            root_rows, root_slots = np.nonzero(root >= 0)
            root_ids = root[root_rows, root_slots]
            if (np.any((chosen < 0) | (chosen >= 592)) or not legal[np.arange(rows), chosen].all()
                    or np.any((root < -1) | (root >= 592)) or not legal[root_rows, root_ids].all()):
                raise BridgeError('illegal executed or searched action')
            for key in ('teacher_reference', 'behavior_logp'):
                array = data[key]
                if not np.isfinite(array[legal]).all():
                    raise BridgeError(f'nonfinite legal {key}')
            for key in ('root_adjustments', 'sampled_logp', 'returns', 'advantages'):
                if not np.isfinite(data[key]).all():
                    raise BridgeError(f'nonfinite {key}')
            shape, offsets = data['preview_shape'], data['preview_offsets']
            ids, values = data['preview_ids'], data['preview_vals_shard']
            counts = np.diff(offsets)
            if (shape.dtype != 'int64' or shape.tolist() not in ([592, 10], [])
                    or ids.ndim != 1 or ids.dtype != 'int16' or values.dtype != 'int16'
                    or values.shape != (len(ids), 10) or offsets[0] != 0 or offsets[-1] != len(ids)
                    or np.any((counts < 0) | (counts > 592)) or np.any((ids < 0) | (ids >= 592))
                    or (not shape.size and ids.size)):
                raise BridgeError('invalid sparse battle previews')
            provenance = json.loads(data['provenance'].item())
            validate_rollout_v2(data, legal, root, provenance, expected['batch_size'])
    except (OSError, EOFError, ValueError, KeyError, zipfile.BadZipFile) as error:
        raise BridgeError(f'invalid NPZ shard {name}: {type(error).__name__}') from error
    record = description['record']
    fields = ('shard_tag', 'seed_first', 'seed_last', 'weights_version', 'weights_mtime_ns')
    if any(field not in provenance or provenance[field] != record.get(field) for field in fields):
        raise BridgeError(f'{name}: shard and remote log provenance disagree')
    base = BASE + index * STRIDE
    first, last = provenance['seed_first'], provenance['seed_last']
    if (provenance['shard_tag'] != tag or type(first) is not int or type(last) is not int
            or not base <= first <= last < base + STRIDE or last - first + 1 < expected['batch_size']
            or type(provenance['weights_version']) is not int or provenance['weights_version'] < 0
            or type(provenance['weights_mtime_ns']) is not int or provenance['weights_mtime_ns'] <= 0):
        raise BridgeError(f'{name}: invalid shard provenance')
    return provenance


def import_shard(transport, shards, description, expected, args):
    filename = description['name']
    match = SHARD.fullmatch(filename)
    if (match is None or int(match.group(1).removeprefix('colab')) >= args.collectors
            or int(match.group(2)) < 1):
        raise BridgeError('invalid remote shard filename')
    started = time.monotonic()
    final = shards / filename
    remote = f'{REMOTE}/shards/{filename}'
    new = False
    if final.is_file():
        if digest(final) != description['sha256']:
            raise BridgeError(f'shard collision at {filename}; refusing to overwrite or acknowledge')
    else:
        size_limit = expected['batch_size'] * expected['max_decisions'] * 7000
        if type(description['bytes']) is not int or not 0 < description['bytes'] <= size_limit:
            raise BridgeError(f'implausible transfer size for {filename}')
        with tempfile.NamedTemporaryFile(dir=shards, prefix='.colab-', suffix='.tmp') as temporary:
            partial = Path(temporary.name)
            transport.download(remote, partial, size=description['bytes'], sha256=description['sha256'])
            if partial.stat().st_size != description['bytes'] or digest(partial) != description['sha256']:
                raise BridgeError(f'truncated or corrupt transfer of {filename}')
            provenance = validate_shard(partial, description, expected, args.collectors)
            with manifest_edit(shards, expected) as manifest:
                entry = next(c for c in manifest['collectors'] if c['shard_tag'] == match.group(1))
                sequence = int(match.group(2))
                if (entry.get('colab_session') != args.session or sequence <= entry['last_reserved']
                        or provenance['seed_first'] <= entry.get('last_imported_seed', entry['seed_base'] - 1)):
                    raise BridgeError(f'unreserved or reused shard/seed range at {filename}')
                try:
                    os.link(partial, final)
                except FileExistsError:
                    if digest(final) != description['sha256']:
                        raise BridgeError(f'shard collision at {filename}') from None
                else:
                    new = True
                entry.update(last_reserved=sequence, last_imported_seed=provenance['seed_last'])
                if filename not in manifest['shards']:
                    manifest['shards'].append(filename)
    transport.execute(f'''(root / 'shards' / {filename!r}).unlink()
_astra_result = {{}}
''')
    record = description['record']
    emit('colab_shard_imported' if new else 'colab_shard_duplicate', shard=filename,
         bytes=description['bytes'], seconds=time.monotonic() - started,
         remote_seconds=record.get('seconds'), remote_collect_seconds=record.get('collect_seconds'),
         remote_write_seconds=record.get('write_seconds'), weights_version=record.get('weights_version'))
    return new


def sync_remote(transport, args, shards, expected, weights):
    offsets = {}
    imported = 0
    while not args.max_shards or imported < args.max_shards:
        transport.remaining()
        status = poll_remote(transport, offsets)
        for tag, (offset, chunk) in status['logs'].items():
            if not TAG.fullmatch(tag):
                raise BridgeError('invalid remote collector log name')
            offsets[tag] = offset
            if chunk:
                with (args.out / 'logs' / f'{tag}.log').open('a') as log:
                    log.write(chunk)
        for tag, code in status['children'].items():
            if code is not None:
                raise BridgeError(f'remote collector {tag} exited with status {code}; see local {tag}.log')
        if status['manifest'] is not None:
            read_contract(status['manifest'], expected)
        elif status['files']:
            raise BridgeError('remote shard manifest missing')
        for description in status['files']:
            imported += import_shard(transport, shards, description, expected, args)
            if args.max_shards and imported == args.max_shards:
                return imported
        weights.upload_latest(transport)
        time.sleep(min(args.sync_interval, transport.remaining()))
    return imported


@contextmanager
def stop_signals():
    def interrupted(signum, frame):
        raise KeyboardInterrupt(signal.Signals(signum).name)
    previous = {sig: signal.signal(sig, interrupted) for sig in (signal.SIGTERM, signal.SIGINT)}
    try:
        yield
    finally:
        for sig, handler in previous.items():
            signal.signal(sig, handler)


def config_directory(session):
    root = Path(os.environ.get('XDG_STATE_HOME', Path.home() / '.local/state'))
    return root / 'attackastra-colab' / session


def run_bridge(args, transport, staging):
    shards = args.out / 'shards'
    manifest = json.loads((shards / 'manifest.json').read_text())
    if manifest.get('complete'):
        raise BridgeError('local collection has stopped; --out must point to an active run')
    # Real launcher runs hold the supervisor lock for the lifetime of their GPU group.
    lock_path = args.out / 'pids/gpu/control.lock'
    if lock_path.is_file():
        with lock_path.open('r') as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_SH | fcntl.LOCK_NB)
            except BlockingIOError:
                pass
            else:
                raise BridgeError('local GPU supervisor is not running')
    if any(TAG.fullmatch(entry['shard_tag']) for entry in manifest['collectors']):
        raise BridgeError('Colab seed ranges are already reserved in this output; choose a fresh local loop')
    commit = build_bundle(staging / 'runtime.tar.gz', SIMULATOR)
    simulator_sha = digest(SIMULATOR)
    init_snapshot = staging / 'init.pt'
    shutil.copyfile(args.init, init_snapshot)
    init_sha = digest(init_snapshot)
    with tarfile.open(staging / 'runtime.tar.gz') as archive, archive.extractfile(REGISTRY) as registry:
        registry_sha = hashlib.file_digest(registry, 'sha256').hexdigest()
    expected = dict(CONTRACT, init_sha256=init_sha, preregistration_sha256=registry_sha)
    read_contract(manifest, expected)
    (args.out / 'logs').mkdir(exist_ok=True)
    transport.check_name()
    transport.usage('before_start')
    # A private, atomically claimed state directory prevents another bridge from taking
    # over the same name. Keep that directory recoverable if release fails.
    transport.config.parent.mkdir(parents=True, mode=0o700)
    started = reserved = False
    try:
        transport.start(args.gpu)
        started = True
        emit('colab_session_started', session=args.session, gpu=args.gpu, commit=commit, simulator_sha256=simulator_sha)
        probe = remote_setup(transport, staging / 'runtime.tar.gz', simulator_sha, args.gpu)
        if args.collectors > int(probe['memory_gib'] // 8):
            raise BridgeError('requested collectors exceed the remote CUDA memory budget of 8 GiB each')
        transport.upload(init_snapshot, f'{REMOTE}/init.pt')
        weights = WeightsSync(args.out / 'latest.pt', staging / 'student.pt')
        weights.upload_latest(transport)
        reserve_collectors(shards, expected, args, commit, simulator_sha)
        reserved = True
        launch_collectors(transport, args, init_sha)
        imported = sync_remote(transport, args, shards, expected, weights)
        emit('colab_bridge_done', imported=imported, session=args.session)
        return imported
    finally:
        operation_error = sys.exception()
        # Finish release even if another SIGINT/SIGTERM arrives during stop/usage.
        saved_handlers = {sig: signal.signal(sig, signal.SIG_IGN) for sig in (signal.SIGTERM, signal.SIGINT)}
        try:
            if (started or transport.config.is_file()) and not args.keep_session:
                try:
                    transport.stop()
                except BridgeError as error:
                    detail = f' after {operation_error}' if operation_error else ''
                    raise BridgeError(f'could not release Colab session {args.session}{detail}: {error}. '
                                      f'Retry with --stop --session {args.session}') from error
                shutil.rmtree(transport.config.parent)
                transport.usage('after_release')
            elif started or transport.config.is_file():
                emit('colab_session_kept', session=args.session)
            else:
                # Allocation can time out before the CLI writes an endpoint. There is no
                # safe way to identify an unrecorded assignment among other live sessions.
                shutil.rmtree(transport.config.parent)
                emit('colab_start_unconfirmed', session=args.session,
                     action='check colab sessions for a runtime without a local name')
        finally:
            for sig, handler in saved_handlers.items():
                signal.signal(sig, handler)
            if reserved and not args.keep_session and not transport.config.parent.exists():
                finish_collectors(shards, expected, args.session)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, help='existing live local DAgger run')
    parser.add_argument('--init', type=Path, default=DEFAULT_INIT)
    parser.add_argument('--gpu', choices=['L4', 'A100', 'H100', 'T4'], default='A100', help='T4 uses FP32 inference')
    parser.add_argument('--session', default='astra-dagger-colab')
    parser.add_argument('--collectors', type=int, default=1)
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--sync-interval', type=float, default=15.)
    parser.add_argument('--max-shards', type=int, default=0, help='0 is unlimited')
    parser.add_argument('--deadline-s', type=float, help='wall-clock deadline, 900 seconds by default when bounded')
    parser.add_argument('--keep-session', action='store_true', help='leave an unbounded session running on exit')
    parser.add_argument('--colab-bin', default=str(SHARED / '.venv/bin/colab'))
    parser.add_argument('--stop', action='store_true', help='release a session created by this bridge')
    args = parser.parse_args(argv)
    if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_-]{0,63}', args.session):
        parser.error('invalid --session name')
    if not args.stop and args.out is None:
        parser.error('--out is required unless --stop')
    if not 1 <= args.collectors <= 16 or args.workers < 1 or args.max_shards < 0:
        parser.error('collectors must be in [1, 16], workers positive, and max-shards nonnegative')
    for value in (args.sync_interval, args.deadline_s):
        if value is not None and (not math.isfinite(value) or value <= 0):
            parser.error('sync interval and deadline must be positive and finite')
    if args.max_shards and args.keep_session:
        parser.error('--max-shards requires session disposal')
    if args.max_shards and args.deadline_s is None:
        args.deadline_s = 900.
    if args.out:
        args.out = args.out.resolve()
    return args


def main(argv=None):
    args = parse_args(argv)
    deadline = time.monotonic() + args.deadline_s if args.deadline_s is not None else None
    directory = config_directory(args.session)
    transport = Colab(args.colab_bin, args.session, directory / 'sessions.json', deadline)
    try:
        if args.stop:
            if not transport.config.is_file():
                raise BridgeError(f'no owned Colab session recorded as {args.session}')
            transport.usage('before_release')
            transport.stop()
            shutil.rmtree(directory)
            transport.usage('after_release')
            return 0
        with stop_signals(), tempfile.TemporaryDirectory(prefix='.colab-stage-', dir=args.out) as staging:
            run_bridge(args, transport, Path(staging))
    except KeyboardInterrupt:
        return 130
    except FileExistsError:
        print(f'Colab session state already exists for {args.session}. Use --stop or a fresh name.', file=sys.stderr)
        return 1
    except (BridgeError, OSError, ValueError, KeyError, subprocess.SubprocessError) as error:
        print(f'Colab bridge: {error}', file=sys.stderr)
        return 1
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
