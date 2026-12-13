import json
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

    def test_download_and_discard_links(self):
        for corrupt in (False, True):
            job = self.root / str(corrupt)
            job.mkdir()
            links = job / '.links.json'
            source = self.root / 'input'
            source.write_bytes(b'weights')
            names = ('libastrals_sim.so', 'inference.pt')
            links.write_text(json.dumps({name: source.as_uri() for name in names}))
            expected = {name: dict(sha256=t4.bridge.digest(source)) for name in names}
            snippet = t4.FETCH.replace(t4.bridge.REMOTE, str(job))
            if corrupt:
                expected['inference.pt']['sha256'] = 'bad'
                with self.assertRaisesRegex(ValueError, 'checksum'):
                    exec(snippet, dict(expected=expected))
            else:
                exec(snippet, dict(expected=expected))
                self.assertEqual((job / 'inference.pt').read_bytes(), b'weights')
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
