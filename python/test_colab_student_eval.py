import json
import hashlib
import threading
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from harness import colab_student_eval as t4


class ColabStudentTest(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.enterContext(patch.object(t4.bridge, 'config_directory', side_effect=lambda s: self.root / s))
        self.client = self.enterContext(patch.object(t4.bridge, 'Colab')).return_value
        self.enterContext(patch.object(t4, 'log'))

    def test_release_on_error(self):
        with self.assertRaisesRegex(RuntimeError, 'failure'):
            with t4.runtime('colab', 1, 60):
                raise RuntimeError('failure')
        self.client.start.assert_called_once_with('T4')
        self.client.stop.assert_called_once_with()

    def test_remote_snippets(self):
        for text in (t4.PREFLIGHT, t4.LAUNCH, t4.POLL, t4.FETCH, t4.CHECKOUT):
            compile(text, 'remote', 'exec')

    def test_public_hf_refused(self):
        hub = MagicMock()
        api = hub.HfApi.return_value
        api.dataset_info.return_value = SimpleNamespace(private=False, id=t4.student_hf.REPO)
        with patch.dict(sys.modules, huggingface_hub=hub), self.assertRaisesRegex(ValueError, 'private'):
            t4.student_hf.stage(self.root / 'inference.pt', self.root / 'libastrals_sim.so', 1)
        api.create_commit.assert_not_called()

    def test_resume_failed_chunk(self):
        hub = MagicMock()
        api = hub.HfApi.return_value
        weights, sim = self.root / 'inference.pt', self.root / 'libastrals_sim.so'
        weights.write_bytes(b'abcdefgh')
        sim.write_bytes(b'sim')
        items = []
        api.dataset_info.return_value = SimpleNamespace(private=True, id=t4.student_hf.REPO,
                                                        sha='base', siblings=items)
        hub.CommitOperationAdd.side_effect = SimpleNamespace
        written = []

        def put(operations, **kw):
            op, = operations
            data = op.path_or_fileobj
            if data == b'efgh' and api.create_commit.call_count == 2:
                raise TimeoutError()
            written.append(op.path_in_repo)
            sha = hashlib.sha256(data if isinstance(data, bytes) else data.read_bytes()).hexdigest()
            items.append(SimpleNamespace(rfilename=op.path_in_repo, lfs=SimpleNamespace(sha256=sha)))
            return SimpleNamespace(oid='done')

        api.create_commit.side_effect = put
        with patch.dict(sys.modules, huggingface_hub=hub), patch.object(t4.student_hf, 'PART', 4):
            with self.assertRaises(TimeoutError):
                t4.student_hf.stage(weights, sim, 3, split=True)
            manifest = t4.student_hf.stage(weights, sim, 3, split=True)
            self.assertEqual(len(manifest['files']['inference.pt']['parts']), 2)
            self.assertEqual(len(written), 3)
            self.assertEqual(len(set(written)), 3)

    def test_hf_retry_and_proxy(self):
        for status in (401, 403, 429, 503):
            error = RuntimeError()
            error.__cause__ = Exception()
            error.__cause__.response = SimpleNamespace(status_code=status)
            self.assertEqual(t4.student_hf.retryable(error), status in (429, 503))
        args = SimpleNamespace(hf_python='python', proxy='http://127.0.0.1:7897')
        run = self.enterContext(patch.object(t4.subprocess, 'run'))
        sleep = self.enterContext(patch.object(t4.time, 'sleep'))
        run.side_effect = [SimpleNamespace(returncode=75, stdout='TimeoutError'),
                           SimpleNamespace(returncode=0, stdout='ok'),
                           SimpleNamespace(returncode=1, stdout='Denied')]
        self.assertEqual(t4.hf_command(args, 2, 'upload'), 'ok')
        self.assertEqual(run.call_args.kwargs['env']['HTTPS_PROXY'], args.proxy)
        with self.assertRaisesRegex(RuntimeError, 'Denied'):
            t4.hf_command(args, 2, 'upload')
        sleep.assert_called_once_with(10)

    def test_overlap_two_t4s_and_resume_gap(self):
        args = SimpleNamespace(output=self.root / 'current', previous=self.root / 'previous')
        for folder, number in ((args.previous, 1), (args.output, 3)):
            out = folder / f'epoch-{number:06d}'
            out.mkdir(parents=True)
            (out / 'eval.json').touch()
        for epoch in range(1, 6):
            (self.root / f'epoch-{epoch:06d}.pt').touch()
        (self.root / 'train.done').touch()
        uploaded = []
        fifth = threading.Event()
        fourth = threading.Event()
        both = threading.Barrier(2, timeout=5)

        def upload(args, weights, epoch, split):
            self.assertTrue(split)
            uploaded.append(epoch)
            if epoch == 5:
                fifth.set()
            return {}

        def evaluate(checkpoint, epoch, start, args, prepared=None):
            if epoch in (2, 4):
                both.wait()
                self.assertTrue(fifth.wait(timeout=5))
                if epoch == 2:
                    self.assertTrue(fourth.wait(timeout=5))
                else:
                    fourth.set()
            return (10 if epoch in (2, 4) else 0, 1)

        self.enterContext(patch.object(t4, 'prepare', return_value=('weights', {})))
        self.enterContext(patch.object(t4, 'stage_inputs', side_effect=upload))
        self.enterContext(patch.object(t4, 'eval_epoch', side_effect=evaluate))
        t4.pipeline(self.root, {}, args)
        self.assertEqual(uploaded, [2, 4, 5])
        self.assertEqual((args.output / 'best.pt').resolve(), self.root / 'epoch-000002.pt')

    def test_single_slot_prefetches_without_allocating_second_card(self):
        args = SimpleNamespace(output=self.root / 'out', previous=self.root / 'prev', t4_slots=1)
        args.output.mkdir()
        for epoch in (1, 2):
            (self.root / f'epoch-{epoch:06d}.pt').touch()
        (self.root / 'train.done').touch()
        prefetched = threading.Event()
        finished = threading.Event()

        def upload(args, weights, epoch, split):
            if epoch == 2:
                prefetched.set()
            return {}

        def evaluate(checkpoint, epoch, start, args, prepared=None):
            if epoch == 1:
                self.assertTrue(prefetched.wait(3))
                finished.set()
            else:
                self.assertTrue(finished.is_set())
            return (epoch, 0)

        self.enterContext(patch.object(t4, 'prepare', return_value=('weights', {})))
        self.enterContext(patch.object(t4, 'stage_inputs', side_effect=upload))
        self.enterContext(patch.object(t4, 'eval_epoch', side_effect=evaluate))
        t4.pipeline(self.root, {}, args)
        self.assertEqual((args.output / 'best.pt').resolve(), self.root / 'epoch-000002.pt')

    def test_drain_previous_reserves_slot(self):
        args = SimpleNamespace(output=self.root / 'current', previous=self.root / 'previous',
                               handoff_epoch=1, deadline_s=5)
        args.output.mkdir()
        args.previous.mkdir()
        for epoch in range(1, 4):
            (self.root / f'epoch-{epoch:06d}.pt').touch()
        (self.root / 'train.done').touch()
        path = args.previous / 'queue.lock'
        old = self.enterContext(path.open('a'))
        t4.fcntl.flock(old, t4.fcntl.LOCK_EX)
        marker = args.previous / 'epoch-000001' / 'eval.json'
        ready = threading.Event()

        def upload(args, weights, epoch, split):
            if epoch == 3:
                ready.set()
            return {}

        def evaluate(checkpoint, epoch, start, args, prepared=None):
            if epoch == 2:
                self.assertTrue(ready.wait(3))
                marker.parent.mkdir()
                marker.touch()
                t4.fcntl.flock(old, t4.fcntl.LOCK_UN)
            elif epoch == 1:
                self.assertTrue(marker.exists())
                self.assertIsNone(prepared)
            return (epoch, 0)

        self.enterContext(patch.object(t4, 'prepare', return_value=('weights', {})))
        stage = self.enterContext(patch.object(t4, 'stage_inputs', side_effect=upload))
        self.enterContext(patch.object(t4, 'eval_epoch', side_effect=evaluate))
        with path.open('a') as lock:
            t4.pipeline(self.root, {}, args, lock)
            with self.assertRaises(BlockingIOError):
                t4.fcntl.flock(old, t4.fcntl.LOCK_EX | t4.fcntl.LOCK_NB)
        self.assertEqual([c.args[2] for c in stage.call_args_list], [2, 3])

    def test_download_and_discard_links(self):
        for corrupt in (False, True):
            job = self.root / str(corrupt)
            job.mkdir()
            links = job / '.links.json'
            source = self.root / 'input'
            source.write_bytes(b'weights')
            names = ('libastrals_sim.so', 'inference.pt')
            expected = {name: dict(sha256=t4.bridge.digest(source)) for name in names}
            links.write_text(json.dumps({names[0]: source.as_uri(), names[1]: [source.as_uri()] * 2}))
            expected[names[1]]['sha256'] = hashlib.sha256(b'weightsweights').hexdigest()
            snippet = t4.FETCH.replace(t4.bridge.REMOTE, str(job))
            if corrupt:
                expected['inference.pt']['sha256'] = 'bad'
                with self.assertRaisesRegex(ValueError, 'checksum'):
                    exec(snippet, dict(expected=expected))
            else:
                exec(snippet, dict(expected=expected))
                self.assertEqual((job / 'inference.pt').read_bytes(), b'weightsweights')
            self.assertFalse(links.exists())

    def test_no_allocation_on_hf_failure(self):
        args = SimpleNamespace(output=self.root, commit='eval', bundle=None)
        checkpoint = self.root / 'epoch-000001.pt'
        checkpoint.touch()
        saved = dict.fromkeys(('format', 'abi', 'contract', 'feature_schema', 'model'))
        self.enterContext(patch.object(t4.queue, 'checked_checkpoint', return_value=saved))
        self.enterContext(patch.object(t4, 'stage_inputs', side_effect=RuntimeError('staging failed')))
        with self.assertRaisesRegex(RuntimeError, 'staging failed'):
            t4.eval_epoch(checkpoint, 1, dict(commit='train', sha256=dict(simulator='sim')), args)
        self.client.start.assert_not_called()

    def test_launch_from_unrelated_directory(self):
        job = self.root / 'astra'
        (job / 'python').mkdir(parents=True)
        (job / 'python/student_t4_worker.py').write_text(
            'from pathlib import Path\nprint("running")\nPath("result.json").write_text("[]")\n')
        scope = {}
        for snippet in (t4.PREFLIGHT, t4.LAUNCH, t4.POLL):
            exec(snippet.replace(t4.bridge.REMOTE, str(job)), scope)
            if snippet == t4.LAUNCH:
                self.assertEqual(scope['worker'].wait(timeout=10), 0)
        self.assertEqual(scope['_astra_result']['size'], 2)
        self.assertEqual(scope['_astra_result']['tail'].strip(), 'running')

    def test_epoch_lifecycle(self):
        start = dict(commit='train', sha256=dict(simulator='sim', selected_inventory='data'))
        bundle = self.root / 'runtime.tar.gz'
        bundle.touch()
        args = SimpleNamespace(output=self.root / 'results', commit='eval', colab_bin='colab',
                               deadline_s=60, bundle=bundle)
        args.output.mkdir()
        (self.root / 'train.done').touch()
        for epoch in (1, 2):
            (self.root / f'epoch-{epoch:06d}.pt').write_text(str(epoch))
        self.enterContext(patch.object(t4.queue, 'select_simulator'))
        saved = dict.fromkeys(('format', 'abi', 'contract', 'feature_schema', 'model', 'optimizer'))
        self.enterContext(patch.object(t4.queue, 'checked_checkpoint', return_value=saved))

        def evaluate(client, runtime, simulator, weights, result):
            payload = t4.queue.torch.load(weights, weights_only=True)
            self.assertNotIn('optimizer', payload)
            identity = payload['identity']
            wins = identity['epoch']
            rows = [dict(seed=seed, result='victory' if i < wins else 'defeat', decisions=1, cleared=1)
                    for i, seed in enumerate(t4.queue.cohort_seeds())]
            return dict(identity, gpu='Tesla T4', binaries={'libastrals_sim.so': 'sim'},
                        inference_sha256=t4.bridge.digest(weights), episodes=len(rows), wins=wins,
                        greedy=True, mode='model', search_expansions=0, decisions=len(rows), total_cleared=len(rows)), rows

        self.enterContext(patch.object(t4, 'remote_eval', side_effect=evaluate))
        for _ in range(2):
            t4.queue.follow(self.root, args.output, start, args, t4.eval_epoch, t4.log)
        self.assertEqual(self.client.start.call_count, 2)
        self.assertEqual(self.client.stop.call_count, 2)
        self.assertEqual((args.output / 'best.pt').resolve(), self.root / 'epoch-000002.pt')
        self.assertFalse((self.root / 'best.pt').exists())
        out = args.output / 'epoch-000001'
        summary = json.loads((out / 'eval.json').read_text())
        rows = [json.loads(line) for line in (out / 'rows.jsonl').read_text().splitlines()]
        with self.assertRaises(ValueError):
            t4.validate(summary, rows[::-1], {}, 'sim')
        with self.assertRaises(ValueError):
            t4.validate(summary, rows, dict(epoch=2), 'sim')
        with self.assertRaises(ValueError):
            t4.validate(dict(summary, wins=42), rows, {}, 'sim')
