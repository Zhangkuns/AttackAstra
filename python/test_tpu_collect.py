"""CPU-only validation of the single-chip native TPU runner."""
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

from harness import tpu_collect as tpu
import legend_tree_search as search
import train_legend_opd as opd


class NativeTests(unittest.TestCase):
    def test_settings_and_seeds(self):
        cfg = tpu.settings({}, 8)
        self.assertEqual((cfg['chips'], cfg['fast_precision'], cfg['rollout_version']), (1, 'fp32', 2))
        for key, bad in [('CHIPS', '2'), ('SEED_ATTEMPT', '9'), ('MAX_SECONDS', 'nan'),
                         ('COMPILE_MODE', 'other'), ('BATCH_SIZE', '0')]:
            with self.assertRaises(RuntimeError):
                tpu.settings({'ASTRA_TPU_' + key: bad}, 8)
        bases = [tpu.rank_seeds(0, i)['seed_base'] for i in range(30, 34)]
        records = [dict(seed_first=b, seed_last=b + 511) for b in bases]
        tpu.verify_intervals([dict(records=records)])
        with self.assertRaises(RuntimeError):
            tpu.verify_intervals([dict(records=records * 2)])

    def test_native_hooks(self):
        with patch.object(search, 'resolve_device'), patch.object(search, 'XLAEvalRunner'), \
                patch.object(opd, 'resolve_device'), patch.object(opd, 'git_commit'):
            tpu.bind_native()
            self.assertIs(search.XLAEvalRunner, tpu.TorchTPUEvalRunner)
            self.assertIs(search.resolve_device, torch.device)
            self.assertIs(opd.resolve_device, torch.device)
            self.assertEqual(opd.git_commit(), tpu.SOURCE_COMMIT)
            tpu.verify_native()

    def test_fixed_shape_and_nested_mode(self):
        class Backbone:
            def forward_compact(inner, obs, legal, *, sparse, canonical_board, preview_dense):
                self.assertFalse(torch.is_inference_mode_enabled() or torch.is_grad_enabled() or sparse)
                self.assertTrue(canonical_board)
                self.assertEqual(obs.shape, (4, 448))
                self.assertEqual(preview_dense.shape, (4, 592, 10))
                self.assertEqual(obs[:, 0].tolist(), [3, 7, 3, 3])
                return legal.float(), None, None, None, obs[:, :1].float()

        with patch('fast_entity_v2.unwrap_entity_v2', return_value=Backbone()), \
                patch('torch.compile', side_effect=lambda fn, **kwargs: fn) as compile_fn:
            runner = tpu.TorchTPUEvalRunner(None, 4, torch.device('cpu'), value_heads=(lambda x: x, lambda x: -x))
            self.assertEqual(compile_fn.call_args.kwargs, dict(backend='tpu', dynamic=False))
        obs = np.zeros((2, 448), np.int16)
        obs[:, 0] = [3, 7]
        inputs = (obs, np.ones((2, 592), bool), np.zeros((2, 592, 10), np.int16))
        with torch.inference_mode():
            logits, values = runner.policy_values(*inputs)
        self.assertEqual(logits.shape, (2, 592))
        np.testing.assert_array_equal(values, [[3, -3], [7, -7]])
        runner.forward = lambda *a: torch.full((4 * 594,), torch.nan)
        with self.assertRaisesRegex(RuntimeError, 'nonfinite'):
            runner.policy_values(*inputs)

    def test_v2_archive_validation(self):
        obs, legal = np.zeros((2, 448), np.int16), np.ones((2, 592), bool)
        r = opd.Rollout.allocate(2, obs, legal, 4, False, False)
        for array in vars(r).values():
            if isinstance(array, np.ndarray):
                array.fill(0)
        r.legal[:] = True
        r.root_actions[:] = -1
        r.root_actions[0, 0] = 1
        r.searched[0] = r.battle[0] = r.dagger[0] = True
        r.root_visits[0, 0] = 128
        r.root_q_values[0, 0] = r.search_value[0] = 2
        r.pv_actions[:] = -1
        r.pv_actions[0, 0] = r.pv_length[0] = r.executed_action[0] = 1
        r.episode_id[:] = 100
        r.decision_index[1] = 1
        p = dict(rollout_version=2, seed_first=100, seed_last=100)
        r.provenance = p
        row = dict(p, seconds=2., collect_seconds=1., write_seconds=1., rollout_rows=2, searched_rows=1)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'shard.npz'
            r.save(path)
            self.assertEqual(tpu.validate_npz(path, row, p)['sha256'], tpu.sha256(path))
            for key, bad in [('root_q_values', np.nan), ('root_visits', 1), ('network_value', np.inf),
                             ('search_value', 0), ('executed_action', 0), ('episode_outcome', 2),
                             ('episode_id', 99), ('decision_index', 1), ('root_q_variance', -1),
                             ('pv_actions', 2), ('pv_length', 9)]:
                with self.subTest(key=key):
                    arr = getattr(r, key)
                    original = arr.flat[0]
                    arr.flat[0] = bad
                    r.save(path)
                    with self.assertRaises(RuntimeError):
                        tpu.validate_npz(path, row, p)
                    arr.flat[0] = original
