"""Offline tests for the Colab bridge. No provisioned runtime or CUDA required."""
from __future__ import annotations

from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import subprocess
import tarfile
import tempfile
import time
import unittest
from unittest.mock import patch

import numpy as np
import torch

from harness import colab_collect as bridge
from train_legend_opd import Rollout


class FakeColab:
    def __init__(self, config):
        self.config = config
        self.events = []
        self.files = {}
        self.responses = []
        self.fail_setup = False
        self.fail_stop = False
        self.partial = False

    def check_name(self):
        self.events.append(('check_name',))

    def remaining(self):
        return 60

    def usage(self, phase):
        self.events.append(('usage', phase))

    def start(self, gpu):
        self.config.write_text('{}')
        self.events.append(('start', gpu))

    def stop(self):
        self.events.append(('stop',))
        if self.fail_stop:
            raise bridge.BridgeError('test release failure')

    def upload(self, local, remote):
        self.events.append(('upload', remote))
        self.files[remote] = local.read_bytes()

    def download(self, remote, local, *, size, sha256):
        self.events.append(('download', remote))
        self.assert_hidden(local)
        data = self.files[remote]
        local.write_bytes(data[:20] if self.partial else data)

    def assert_hidden(self, local):
        assert local.name.startswith('.') and local.suffix != '.npz'
        assert not (local.parent / 'colab0-00001.npz').exists()

    def execute(self, code):
        compile(code, '<remote-colab>', 'exec')
        if 'accelerated_bf16 =' in code:
            self.events.append(('probe',))
            if self.fail_setup:
                raise bridge.BridgeError('test setup failure')
            return {'gpu': 'A100-SXM4-40GB', 'memory_gib': 40, 'vcpus': 12, 'bf16': True}
        if 'os.replace(root /' in code:
            self.events.append(('rename_latest',))
            self.files[bridge.REMOTE + '/latest.pt'] = self.files.pop(bridge.REMOTE + '/latest.pt.upload')
        if 'collector_logs, records' in code:
            self.events.append(('poll',))
            return self.responses.pop(0)
        if "(root / 'shards' /" in code and '.unlink()' in code:
            self.events.append(('acknowledge',))
        return {}


class ColabBridgeTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.out = self.root / 'existing-run'
        self.shards = self.out / 'shards'
        self.shards.mkdir(parents=True)
        self.staging = self.root / 'stage'
        self.staging.mkdir()
        self.init = self.root / 'init.pt'
        self.init.write_bytes(b'test checkpoint')
        self.sim = self.root / 'simulator.so'
        self.sim.write_bytes(b'test simulator')
        self.transport = FakeColab(self.root / 'state' / 'sessions.json')
        self.args = bridge.parse_args(['--out', str(self.out), '--init', str(self.init), '--max-shards', '1'])
        self.expected = dict(bridge.CONTRACT, init_sha256=bridge.digest(self.init),
                             preregistration_sha256=bridge.digest(bridge.REPO / bridge.REGISTRY))
        self.manifest_path = self.shards / 'manifest.json'
        self.manifest_path.write_text(json.dumps(dict(self.expected, shards=[], complete=False,
            collectors=[dict(shard_tag='g0', seed_base=45_000_000_000_000, seed_next=45_000_000_000_256)])))
        self.addCleanup(patch.stopall)
        patch.object(bridge, 'SIMULATOR', self.sim).start()

    def make_shard(self, *, invalid=False):
        count = self.expected['batch_size']
        legal = np.zeros((count, 592), bool)
        legal[:, :2] = True
        obs = np.zeros((count, 448), np.int16)
        rollout = Rollout.allocate(count, obs, legal, k=4, uses_preview=False, frozen_teacher=True)
        rollout.obs[:] = obs
        rollout.legal[:] = legal
        rollout.behavior_logp[:] = 0
        rollout.teacher_reference[:] = 0
        rollout.root_actions[:] = -1
        rollout.root_adjustments[:] = 0
        rollout.actions[:] = 10 if invalid else 0
        rollout.sampled_logp[:] = 0
        rollout.searched[:] = False
        rollout.battle[:] = False
        rollout.override[:] = False
        rollout.returns[:] = 0
        rollout.advantages[:] = 0
        rollout.executed_action[:] = rollout.actions
        rollout.episode_id[:] = np.arange(bridge.BASE, bridge.BASE + count, dtype=np.uint64)
        rollout.decision_index[:] = 0
        rollout.episode_outcome[:] = 0
        rollout.provenance = dict(shard_tag='colab0', seed_first=bridge.BASE, seed_last=bridge.BASE + count - 1,
                                  weights_version=2, weights_mtime_ns=1234, rollout_version=2)
        file = self.root / 'colab0-00001.npz'
        rollout.save(file)
        self.transport.files[f'{bridge.REMOTE}/shards/{file.name}'] = file.read_bytes()
        return dict(name=file.name, bytes=file.stat().st_size, sha256=bridge.digest(file),
                    record=dict(rollout.provenance, seconds=4, collect_seconds=3))

    def test_reject_corrupt_v2_fields(self):
        description = self.make_shard()
        path = self.root / description['name']
        with np.load(path, allow_pickle=False) as data:
            original = dict(data)
        for key, value in [('episode_outcome', 2), ('pv_actions', 1), ('decision_index', 2),
                           ('root_visits', 1), ('root_q_values', None), ('network_value', np.nan)]:
            with self.subTest(field=key):
                broken = original.copy()
                if value is None:
                    del broken[key]
                else:
                    broken[key] = np.full_like(original[key], value)
                np.savez(path, **broken)
                with self.assertRaises(bridge.BridgeError):
                    bridge.validate_shard(path, description, self.expected, 1)

    def reserve(self):
        bridge.reserve_collectors(self.shards, self.expected, self.args, 'sha', bridge.digest(self.sim))

    def test_bundle_contains_only_committed_runtime_and_simulator(self):
        bundle = self.staging / 'runtime.tar.gz'
        commit = bridge.build_bundle(bundle, self.sim)
        self.assertRegex(commit, r'^[a-f0-9]{40}$')
        with tarfile.open(bundle) as archive:
            names = set(archive.getnames())
            self.assertTrue({bridge.REGISTRY, 'python/train_legend_opd.py', 'libastrals_sim.so',
                             'data/legend-camp-catalog.json', *bridge.RUST_PRIOR_INPUTS} <= names)
            self.assertFalse(any(Path(name).name.startswith('test_') or '.local' in name for name in names))
            self.assertEqual(archive.extractfile('libastrals_sim.so').read(), self.sim.read_bytes())
            expected_code = subprocess.check_output(['git', 'show', f'{commit}:python/train_legend_opd.py'],
                                                    cwd=bridge.REPO)
            self.assertEqual(archive.extractfile('python/train_legend_opd.py').read(), expected_code)

    def test_stable_latest_upload_and_remote_atomic_rename(self):
        source = self.out / 'latest.pt'
        replacement = self.out / 'replacement.pt'
        def write(path, version):
            torch.save(dict(format='legend-offline-checkpoint-v1', weights_version=version,
                            model={}, ppo_battle_critic={}, ppo_outside_critic={}), path)
        write(source, 1)
        write(replacement, 2)
        original = source.read_bytes()
        sync = bridge.WeightsSync(source, self.staging / 'student.pt')
        copy = bridge.shutil.copyfileobj
        def replace_then_copy(src, dst):
            replacement.replace(source)
            copy(src, dst)
        with patch.object(bridge.shutil, 'copyfileobj', side_effect=replace_then_copy):
            sync.upload_latest(self.transport)
        self.assertEqual(sync.version, 1)
        self.assertEqual(self.transport.files[f'{bridge.REMOTE}/latest.pt'], original)
        sync.upload_latest(self.transport)
        sync.upload_latest(self.transport)
        self.assertEqual(sync.version, 2)
        self.assertEqual(self.transport.events, [('upload', f'{bridge.REMOTE}/latest.pt.upload'),
                         ('rename_latest',)] * 2)

    def test_partial_and_incompatible_transfers_never_publish_or_acknowledge(self):
        self.reserve()
        self.transport.partial = True
        with self.assertRaisesRegex(bridge.BridgeError, 'truncated or corrupt transfer'):
            bridge.import_shard(self.transport, self.shards, self.make_shard(), self.expected, self.args)
        self.transport.partial = False
        with self.assertRaisesRegex(bridge.BridgeError, 'illegal executed'):
            bridge.import_shard(self.transport, self.shards, self.make_shard(invalid=True), self.expected, self.args)
        self.assertFalse(list(self.shards.glob('*.npz')))
        self.assertFalse(list(self.shards.glob('.colab-*.tmp')))
        self.assertNotIn(('acknowledge',), self.transport.events)

    def test_duplicate_does_not_republish_and_conflict_is_rejected(self):
        self.reserve()
        desc = self.make_shard()
        self.assertTrue(bridge.import_shard(self.transport, self.shards, desc, self.expected, self.args))
        final = self.shards / desc['name']
        original_inode = final.stat().st_ino
        self.assertFalse(bridge.import_shard(self.transport, self.shards, desc, self.expected, self.args))
        self.assertEqual(final.stat().st_ino, original_inode)
        self.assertEqual(self.transport.events.count(('acknowledge',)), 2)
        self.assertEqual(json.loads(self.manifest_path.read_text())['shards'], [desc['name']])
        with self.assertRaisesRegex(bridge.BridgeError, 'shard collision'):
            bridge.import_shard(self.transport, self.shards, dict(desc, sha256='other'), self.expected, self.args)
        self.assertEqual(self.transport.events.count(('acknowledge',)), 2)
        with self.assertRaisesRegex(bridge.BridgeError, 'already reserved'):
            self.reserve()

    def test_bounded_bridge_imports_and_releases(self):
        desc = self.make_shard()
        self.transport.responses.append(dict(logs={'colab0': [4, 'log\n']}, files=[desc], manifest=self.expected,
                                             children={'colab0': None}))
        self.assertEqual(self.args.deadline_s, 900)
        self.assertEqual(bridge.run_bridge(self.args, self.transport, self.staging), 1)
        self.assertEqual(self.transport.events[-3:], [('acknowledge',), ('stop',), ('usage', 'after_release')])
        self.assertFalse(self.transport.config.exists())
        self.assertEqual((self.out / 'logs/colab0.log').read_text(), 'log\n')
        self.assertTrue(json.loads(self.manifest_path.read_text())['collectors'][-1]['complete'])

    def test_setup_error_releases_without_reserving_collectors(self):
        self.transport.fail_setup = True
        with self.assertRaisesRegex(bridge.BridgeError, 'test setup failure'):
            bridge.run_bridge(self.args, self.transport, self.staging)
        self.assertEqual(self.transport.events[-2:], [('stop',), ('usage', 'after_release')])
        self.assertEqual(len(json.loads(self.manifest_path.read_text())['collectors']), 1)

    def test_remote_exit_logs_persist_and_failed_release_retains_ownership(self):
        self.transport.responses.append(dict(logs={'colab0': [4, 'bad\n']}, files=[], manifest=None,
                                             children={'colab0': 17}))
        self.transport.fail_stop = True
        with self.assertRaisesRegex(bridge.BridgeError, 'could not release') as caught:
            bridge.run_bridge(self.args, self.transport, self.staging)
        self.assertIn('remote collector colab0 exited with status 17', str(caught.exception))
        self.assertTrue(self.transport.config.is_file())
        self.assertEqual((self.out / 'logs/colab0.log').read_text(), 'bad\n')

    def test_cli_exec_reads_only_its_own_complete_response(self):
        transport = bridge.Colab('mock-colab', 'owned', self.transport.config)
        def command(action, *args, code):
            self.assertEqual(action, 'exec')
            self.assertIn('owned', args)
            with redirect_stdout(io.StringIO()) as stdout:
                exec(code, {})
            return f'{bridge.MARKER}unrelated:{{"noise": true}}\n' + stdout.getvalue()
        with patch.object(transport, 'command', side_effect=command):
            self.assertEqual(transport.execute('_astra_result = {"count": 2}'), {'count': 2})
            with self.assertRaisesRegex(bridge.BridgeError, 'remote verification failed'):
                transport.execute('raise ValueError("remote verification failed")')

    def test_deadline_expires_and_cleanup_command_still_runs(self):
        transport = bridge.Colab('mock-colab', 'owned', self.transport.config, time.monotonic() - 1)
        with patch.object(subprocess, 'run', return_value=subprocess.CompletedProcess([], 0, '', '')) as run:
            with self.assertRaisesRegex(bridge.BridgeError, 'deadline'):
                transport.start('A100')
            transport.stop()
            run.assert_called_once()
            self.assertEqual(run.call_args.args[0][-3:], ['stop', '-s', 'owned'])


class ColabTransferTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.remote = self.root / 'remote'
        self.remote.mkdir()
        self.local = self.root / 'local'
        self.local.mkdir()
        self.transport = bridge.Colab('mock-colab', 'owner', self.root / 'config.json')
        self.commands = []
        self.corrupt_action = None
        patcher = patch.object(bridge, 'REMOTE', str(self.remote))
        patcher.start()
        self.addCleanup(patcher.stop)
        patcher = patch.object(self.transport, 'command', side_effect=self.command)
        patcher.start()
        self.addCleanup(patcher.stop)

    def command(self, action, *args, code=None):
        if action == 'exec':
            with redirect_stdout(io.StringIO()) as stdout:
                exec(code, {})
            return stdout.getvalue()
        source, destination = map(Path, args[-2:])
        data = source.read_bytes()
        self.commands.append((action, len(data)))
        if self.corrupt_action == action:
            data = bytes([data[0] ^ 1]) + data[1:]
        destination.write_bytes(data)
        return ''

    def assert_clean(self):
        self.assertFalse(list(self.remote.glob('transfer-*')))
        self.assertFalse(list(self.local.glob('.colab-transfer-*')))

    def test_size_boundary_and_chunked_round_trip(self):
        self.assertEqual(bridge.TRANSFER_CHUNK_BYTES, 8 * 2**20)
        with patch.object(bridge, 'TRANSFER_CHUNK_BYTES', 8):
            for size, sizes in ((8, [8]), (9, [8, 1]), (19, [8, 8, 3])):
                with self.subTest(size=size):
                    original = self.local / 'original'
                    original.write_bytes(bytes(range(size)))
                    remote = self.remote / 'shard'
                    received = self.local / 'received'
                    self.commands.clear()
                    self.transport.upload(original, str(remote))
                    self.transport.download(str(remote), received, size=size, sha256=bridge.digest(original))
                    self.assertEqual(received.read_bytes(), original.read_bytes())
                    self.assertEqual(self.commands, [('upload', n) for n in sizes] + [('download', n) for n in sizes])
                    self.assert_clean()

    def test_checksum_mismatch_leaves_existing_artifacts_and_cleans_parts(self):
        source = self.local / 'source'
        source.write_bytes(b'0123456789')
        remote = self.remote / 'checkpoint'
        remote.write_bytes(b'existing remote')
        local = self.local / 'checkpoint'
        local.write_bytes(b'existing local')
        with patch.object(bridge, 'TRANSFER_CHUNK_BYTES', 8):
            self.corrupt_action = 'upload'
            with self.assertRaisesRegex(bridge.BridgeError, 'uploaded artifact checksum'):
                self.transport.upload(source, str(remote))
            self.assertEqual(remote.read_bytes(), b'existing remote')
            self.assert_clean()
            remote.write_bytes(source.read_bytes())
            self.corrupt_action = 'download'
            with self.assertRaisesRegex(bridge.BridgeError, 'downloaded artifact checksum'):
                self.transport.download(str(remote), local, size=10, sha256=bridge.digest(source))
            self.assertEqual(local.read_bytes(), b'existing local')
            self.assert_clean()


class ColabCliErrorTests(unittest.TestCase):
    def test_classifies_allowlisted_errors_without_printing_cli_output(self):
        cases = [(1, '413 Client Error: Request Entity Too Large', 'payload_too_large', bridge.BridgeError),
                 (1, 'HTTP/1.1 403 Forbidden', 'access_denied', bridge.AccessRestricted),
                 (1, 'HTTP error: 429', 'rate_limited', bridge.AccessRestricted),
                 (0, 'Verify that you are human', 'human_verification', bridge.AccessRestricted),
                 (1, 'HTTP Error 503', 'service_unavailable', bridge.BridgeError),
                 (1, 'Bob timed out', 'timeout', bridge.BridgeError),
                 (1, 'unrecognized failure', 'unknown', bridge.BridgeError)]
        for exit_code, raw, category, expected in cases:
            with self.subTest(category=category):
                transport = bridge.Colab('mock-colab', 'owned', Path('config.json'))
                stderr = f'{raw} https://example.invalid/?token=signed_secret'
                result = subprocess.CompletedProcess([], exit_code, '', stderr)
                with patch.object(subprocess, 'run', return_value=result) as command:
                    with self.assertRaisesRegex(expected, category) as caught:
                        transport.command('upload')
                    self.assertNotIn('signed_secret', str(caught.exception))
                    self.assertNotIn('https:', str(caught.exception))
                    if expected is bridge.AccessRestricted:
                        with self.assertRaises(bridge.AccessRestricted):
                            transport.command('exec')
                    command.assert_called_once()

    def test_standalone_denials_and_quota_exhaustion_latch_the_stop(self):
        cases = [
            ('ColabRequestError: Forbidden', 'access_denied'),
            ('colab_cli.client.ColabRequestError: Failed to issue request GET /assignment: Forbidden', 'access_denied'),
            ('Unauthorized', 'access_denied'),
            ('colab_cli.client.TooManyAssignmentsError: allocation failed', 'quota_exhausted'),
            ('[colab] GPU quota exhausted.', 'quota_exhausted'),
            ('[colab] Allocation refused (precondition failed). This can mean too many active sessions.', 'quota_exhausted'),
        ]
        for diagnostic, label in cases:
            with self.subTest(diagnostic=diagnostic):
                transport = bridge.Colab('mock-colab', 'owned', Path('config.json'))
                result = subprocess.CompletedProcess([], 1, '', diagnostic)
                with patch.object(subprocess, 'run', return_value=result) as cli:
                    with self.assertRaisesRegex(bridge.AccessRestricted, label):
                        transport.command('sessions')
                    with self.assertRaisesRegex(bridge.AccessRestricted, label):
                        transport.command('new')
                    cli.assert_called_once()

    def test_successful_bridge_payload_and_normal_log_prose_are_not_cli_errors(self):
        transport = bridge.Colab('mock-colab', 'owned', Path('config.json'))
        stdout = ('worker explained authentication required on an earlier attempt\n'
                  'Quota exhausted messages were absent\n'
                  f'{bridge.MARKER}abc:{{"logs": "verify you are human"}}\n')
        result = subprocess.CompletedProcess([], 0, stdout, '')
        with patch.object(subprocess, 'run', return_value=result):
            self.assertEqual(transport.command('exec'), stdout)
        self.assertIsNone(transport.access_restriction)

    def test_failure_in_a_part_never_tries_an_alternate_transfer(self):
        transport = bridge.Colab('mock-colab', 'owned', Path('config.json'))
        with tempfile.TemporaryDirectory() as temp, patch.object(bridge, 'TRANSFER_CHUNK_BYTES', 8):
            source = Path(temp) / 'source'
            source.write_bytes(b'1234567890')
            result = subprocess.CompletedProcess([], 1, 'Challenge platform', 'HTTP Error 403')
            with patch.object(transport, 'execute', return_value={}) as execute, \
                 patch.object(subprocess, 'run', return_value=result) as cli:
                with self.assertRaises(bridge.AccessRestricted):
                    transport.upload(source, '/content/astra/output')
                execute.assert_called_once()
                cli.assert_called_once()


if __name__ == '__main__':
    unittest.main()
