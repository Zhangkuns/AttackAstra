import hashlib
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, call, patch

import student_cpu_eval as worker
from legend_cohort import COHORT, EPISODES, cohort_seeds


class StudentCpuEvalTest(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.run_dir = Path(tmp.name)
        self.argv = ['--run', tmp.name, '--threads', '32', '--workers', '16', '--batch-size', '512']
        sim = self.run_dir / 'sim.so'
        sim.write_bytes(b'mock simulator')
        self.enterContext(patch.dict(os.environ, ASTRALS_SIM_LIBRARY=str(sim)))
        self.hashes = dict(simulator=hashlib.sha256(sim.read_bytes()).hexdigest(),
                           selected_inventory='b' * 64, registry='c' * 64)
        self.start = self.run_dir / 'start.json'
        self.start.write_text(json.dumps(dict(commit='a' * 40, sha256=self.hashes)))
        self.done = self.run_dir / 'train.done'
        self.done.touch()
        self.threads = self.enterContext(patch.object(worker.torch, 'set_num_threads'))
        self.load = self.enterContext(patch.object(worker.opd, 'load_checkpoint', side_effect=self.payload))
        self.policy = Mock()
        self.policy.to.return_value = self.policy.eval.return_value = self.policy
        self.build = self.enterContext(patch.object(worker.opd, 'checkpoint_model', return_value=self.policy))
        self.evaluate = self.enterContext(patch.object(worker.opd, 'evaluate_campaigns'))
        self.sleep = self.enterContext(patch.object(worker.time, 'sleep', side_effect=AssertionError('unexpected wait')))
        self.enterContext(patch.object(worker, 'log'))

    def checkpoint(self, epoch):
        path = self.run_dir / f'epoch-{epoch:06d}.pt'
        path.write_bytes(str(epoch).encode())
        return path

    @staticmethod
    def payload(path):
        return dict(training=dict(commit='a' * 40),
                    student_state=dict(contract=dict(inventory_sha256='b' * 64)),
                    history=[dict(epoch=int(path.stem[6:]))])

    @staticmethod
    def result(wins=2, extra=0):
        rows = [dict(seed=seed, result='victory' if i < wins else 'defeat',
                     cleared=12 if i < wins else int(i < wins + extra))
                for i, seed in enumerate(cohort_seeds())]
        return dict(episodes=EPISODES, wins=wins, total_cleared=12 * wins + extra,
                    first_battle_wins=wins + extra, greedy=True, mode='model',
                    search_expansions=0, seconds=1.23), rows

    def test_order_best_and_restart(self):
        paths = [self.checkpoint(i) for i in range(1, 5)]
        self.evaluate.side_effect = [self.result(1, 20), self.result(2), self.result(2, 1), self.result(2, 1)]
        worker.main(self.argv)
        self.threads.assert_called_once_with(32)
        self.assertEqual(self.load.call_args_list, [call(p) for p in paths])
        self.assertEqual(self.policy.to.call_args_list, [call('cpu')] * 4)
        for invocation, path in zip(self.evaluate.call_args_list, paths, strict=True):
            self.assertEqual(invocation.args, (self.policy, cohort_seeds()))
            self.assertEqual(len(invocation.args[1]), 10000)
            opts = invocation.kwargs
            self.assertEqual((opts['device'], opts['mode'], opts['batch_size'], opts['workers']),
                             ('cpu', 'model', 512, 16))
            out = path.with_suffix('')
            summary = json.loads((out / 'eval.json').read_text())
            data = (out / 'rows.jsonl').read_bytes()
            self.assertEqual([json.loads(line)['seed'] for line in data.splitlines()], cohort_seeds())
            self.assertEqual(summary['sha256'], dict(self.hashes, checkpoint=hashlib.sha256(path.read_bytes()).hexdigest(),
                                                     rows=hashlib.sha256(data).hexdigest()))
            self.assertEqual((summary['commit'], summary['epoch'], summary['cohort'], summary['seconds']),
                             ('a' * 40, int(path.stem[6:]), COHORT, 1.23))
        best = self.run_dir / 'best.pt'
        self.assertEqual(best.readlink(), Path(paths[2].name))
        best.unlink()  # Simulate interruption after publishing eval.json.
        worker.main(self.argv)
        self.assertEqual(best.resolve(), paths[2])
        self.assertEqual(self.load.call_count, 4)
        self.assertEqual(self.evaluate.call_count, 4)

    def test_wait_then_drain_final_publication(self):
        self.done.unlink()
        pending = self.start.rename(self.run_dir / 'start.tmp')
        second = self.checkpoint(2)

        def publish(_):
            if self.sleep.call_count == 1:
                self.start.write_text('{}')
            elif self.sleep.call_count == 2:
                pending.replace(self.start)
            elif self.sleep.call_count == 3:
                self.checkpoint(1)
                self.done.touch()
            else:
                self.fail('did not drain')

        self.sleep.side_effect = publish
        self.evaluate.side_effect = [self.result(), self.result()]
        worker.main(self.argv)
        self.assertEqual(self.load.call_args_list, [call(self.run_dir / 'epoch-000001.pt'), call(second)])

    def test_finished_without_inventory(self):
        self.start.write_text(json.dumps(dict(commit='a' * 40, sha256=dict(simulator='b' * 64))))
        with self.assertRaisesRegex(ValueError, 'selected_inventory'):
            worker.main(self.argv)
        self.load.assert_not_called()

    def test_reject_bad_checkpoint(self):
        path = self.checkpoint(1)
        for change in [dict(training=dict(commit='wrong')),
                       dict(student_state=dict(contract=dict(inventory_sha256='wrong'))),
                       dict(history=[dict(epoch=2)]), dict(history=[])]:
            with self.subTest(change=change):
                self.load.side_effect = [dict(self.payload(path), **change)]
                with self.assertRaisesRegex(ValueError, 'mismatch'):
                    worker.main(self.argv)
        self.build.assert_not_called()
        self.assertFalse((path.with_suffix('') / 'eval.json').exists())

    def test_reject_wrong_simulator(self):
        self.checkpoint(1)
        Path(os.environ['ASTRALS_SIM_LIBRARY']).write_bytes(b'changed')
        with self.assertRaisesRegex(ValueError, 'ASTRALS_SIM_LIBRARY'):
            worker.main(self.argv)
        self.load.assert_not_called()

    def test_reject_bad_cohort_or_search(self):
        out = self.checkpoint(1).with_suffix('')
        summary, rows = self.result()
        for change in [dict(episodes=42), dict(greedy=False), dict(search_expansions=1), {}]:
            with self.subTest(change=change):
                self.evaluate.return_value = dict(summary, **change), rows if change else rows[::-1]
                with self.assertRaises(ValueError):
                    worker.main(self.argv)
                self.assertFalse((out / 'eval.json').exists())

    def test_partial_publish_and_corrupt_cache(self):
        out = self.checkpoint(1).with_suffix('')
        summary, rows = self.result()
        self.evaluate.side_effect = [(dict(summary, seconds=float('nan')), rows), (summary, rows)]
        with self.assertRaises(ValueError):
            worker.main(self.argv)
        self.assertFalse((out / 'eval.json').exists())
        self.assertFalse((self.run_dir / 'best.pt').is_symlink())
        worker.main(self.argv)
        (out / 'rows.jsonl').write_text('incomplete')
        with self.assertRaisesRegex(ValueError, 'provenance'):
            worker.main(self.argv)

    def test_finished_with_gap(self):
        self.checkpoint(2)
        with self.assertRaisesRegex(ValueError, 'missing .*epoch-000001.pt'):
            worker.main(self.argv)
        self.load.assert_not_called()


if __name__ == '__main__':
    unittest.main()
