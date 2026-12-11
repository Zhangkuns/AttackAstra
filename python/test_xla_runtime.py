"""CPU parity and optional dependency tests for the TPU runtime."""
import copy
import sys
from types import ModuleType
import unittest
from unittest.mock import Mock, patch

import numpy as np
import torch

from astrals import Batch
from test_legend_opd import synthetic_rollout, tiny_checkpoint
from train_legend_opd import Rollout, parse_args, update
from train_legend_ppo import PPOPolicy
from train_offline import PolicyAdapter, checkpoint_model
from xla_runtime import XLAEvalRunner, is_xla_device, resolve_device, xla_optimizer_step, xla_sync


class XLARuntimeTests(unittest.TestCase):
    def test_lazy_device_and_optimizer(self):
        torch_xla = ModuleType('torch_xla')
        torch_xla.device = Mock(return_value=torch.device('xla:0'))
        torch_xla.runtime = Mock()
        torch_xla.runtime.device_type.return_value = 'TPU'
        torch_xla.sync = Mock()
        core = ModuleType('torch_xla.core')
        core.xla_model = Mock()
        core.xla_model.xla_device.return_value = torch.device('xla:0')
        with patch.dict(sys.modules, {'torch_xla': torch_xla, 'torch_xla.core': core}):
            for name in ('tpu', 'xla', 'xla:0'):
                self.assertTrue(is_xla_device(name))
                self.assertEqual(resolve_device(name), torch.device('xla:0'))
            self.assertFalse(is_xla_device('cuda:0'))
            self.assertEqual(resolve_device('cpu'), torch.device('cpu'))
            xla_sync()
            torch_xla.sync.assert_called_once_with()
            optimizer = Mock()
            xla_optimizer_step(optimizer)
            core.xla_model.optimizer_step.assert_called_once_with(optimizer, barrier=True)
            torch_xla.runtime.device_type.return_value = 'CPU'
            with self.assertRaisesRegex(RuntimeError, 'requires a TPU'):
                resolve_device('tpu')

    @torch.no_grad()
    def test_runner_padding_and_chunking(self):
        model = PPOPolicy(PolicyAdapter('entity_v2', {'d_model': 32, 'layers': 1, 'heads': 4,
                                                      'ffn_width': 64, 'preview_dim': 10}),
                          dual_critic=True).eval()
        with Batch(np.arange(5, dtype=np.uint64), workers=1, scenario='legend-full-random') as env:
            obs, legal = (array.copy() for array in env.observe())
        # Include a legal battle action and a nonzero preview alongside the initial drafts.
        obs[0, 0] = 0
        legal[0, :] = False
        legal[0, :2] = True
        previews = np.zeros((5, 592, 10), dtype=np.int16)
        previews[0, 1, 0] = 1
        heads = (model.battle_critic, model.outside_critic)
        with torch.no_grad():
            for head in heads:
                head.weight.normal_(std=0.1)
        policy = XLAEvalRunner(model, 3, 'cpu')
        policy_values = XLAEvalRunner(model, 3, 'cpu', value_heads=heads)
        for preview in (None, previews):
            obs_t, legal_t = torch.from_numpy(obs), torch.from_numpy(legal)
            preview_t = None if preview is None else torch.from_numpy(preview)
            logits, _, _, _, hidden = model.policy.backbone.forward_compact(
                obs_t, legal_t, sparse=False, canonical_board=True, preview_dense=preview_t)
            values = torch.cat([head(hidden) for head in heads], dim=1)
            for size in (0, 2, 3, 5):
                with self.subTest(size=size, preview=preview is not None):
                    payload = None if preview is None else preview[:size]
                    actions = policy.greedy_actions(obs[:size], legal[:size], payload)
                    actual_logits, actual_values = policy_values.policy_values(obs[:size], legal[:size], payload)
                    np.testing.assert_array_equal(actions, logits[:size].argmax(1).numpy())
                    np.testing.assert_allclose(actual_logits, logits[:size].numpy(), atol=1e-5, rtol=1e-5)
                    np.testing.assert_allclose(actual_values, values[:size].numpy(), atol=1e-5, rtol=1e-5)

    @torch.enable_grad()
    def test_masked_tail_update_parity(self):
        initial = PPOPolicy(checkpoint_model(tiny_checkpoint()), dual_critic=True)
        fixture = synthetic_rollout(initial)
        indices = np.arange(10) % len(fixture.obs)
        rollout = Rollout.allocate(10, fixture.obs, fixture.legal, k=1, uses_preview=False, frozen_teacher=False)
        for field in ('obs', 'legal', 'root_actions', 'root_adjustments', 'actions', 'searched', 'battle',
                      'override', 'on_policy', 'returns', 'advantages', 'behavior_logp', 'sampled_logp'):
            getattr(rollout, field)[:] = getattr(fixture, field)[indices]
        rollout.searched[::4] = True
        rollout.root_actions[::4, 0] = 1
        rollout.root_adjustments[::4, 0] = 0.5
        rollout.on_policy[::4] = False
        for direction in ('reverse_kl', 'forward_kl'):
            args = parse_args(['--init', 'i.pt', '--out', 'o.pt', '--epochs', '1', '--minibatch', '10',
                               '--microbatch', '4', '--battle-ppo-weight', '0.25', '--camp-ppo-weight',
                               '0.25', '--distill-loss', direction, '--kl-limit', '0'])
            expected, actual = copy.deepcopy(initial), copy.deepcopy(initial)
            reference = update(expected, torch.optim.SGD(expected.parameters(), lr=0.05),
                               rollout, args, np.random.default_rng(11))
            with patch('train_legend_opd.is_xla_device', return_value=True), \
                 patch('train_legend_opd.xla_sync') as sync, \
                 patch('train_legend_opd.xla_optimizer_step', side_effect=lambda opt: opt.step()):
                result = update(actual, torch.optim.SGD(actual.parameters(), lr=0.05),
                                rollout, args, np.random.default_rng(11))
                self.assertEqual(sync.call_count, 3)
            for field in ('rev_kl', 'anchor_kl', 'policy_kl', 'value_mse', 'battle_ppo', 'camp_ppo',
                          'distill_kl', 'distill_anchor_kl'):
                self.assertAlmostEqual(result[field], reference[field], places=5, msg=field)
            for actual_param, expected_param in zip(actual.parameters(), expected.parameters()):
                torch.testing.assert_close(actual_param, expected_param, atol=1e-5, rtol=1e-4)
