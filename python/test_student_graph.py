"""CUDA graph replay must preserve the ordinary student update, including eager tails."""
import copy
import unittest

import numpy as np
import torch

import train_legend_opd as opd
from entity_v2 import CANONICAL_TILE_XY, TILE_OBS
from test_legend_opd import synthetic_rollout


FLAGS = ['--student-512x16', '--train-from', 's', '--out', 'o', '--minibatch', '4',
         '--microbatch', '4', '--device', 'cuda:0', '--student-cuda-graph']


class StudentGraphTests(unittest.TestCase):
    def test_fp8_guard(self):
        flags = FLAGS + ['--amp-bf16', '--student-canonical-attention', '--student-fp8']
        with self.assertRaises(SystemExit):
            opd.parse_args(flags)
        flags.append('--student-fused-norm')
        self.assertTrue(opd.StudentGraph(None, opd.parse_args(flags)).fusions['fp8'])
        for mode in ('mx', 'mx-sr'):
            self.assertEqual(opd.parse_args(flags + ['--student-fp8', mode]).student_fp8, mode)
        with self.assertRaises(SystemExit):
            opd.parse_args(flags + ['--student-fused-gelu'])

    def test_guards(self):
        for extra in (['--device', 'cpu'], ['--microbatch', '1'], ['--distill-loss', 'reverse_kl']):
            with self.assertRaises(SystemExit):
                opd.parse_args(FLAGS + extra)
        graph = opd.StudentGraph(None, opd.parse_args(FLAGS))
        mask = np.ones((4, 592), bool)
        self.assertFalse(graph.eligible(mask))
        mask[:, 2:] = False
        self.assertFalse(graph.eligible(mask))
        mask[0, 94] = True
        self.assertTrue(graph.eligible(mask))
        self.assertFalse(graph.eligible(mask[:3]))

    def test_fast_path_guards(self):
        flags = ['--student-canonical-attention', '--student-tight-pack']
        with self.assertRaises(SystemExit):
            opd.parse_args(FLAGS[:-1] + flags)
        graph = opd.StudentGraph(None, opd.parse_args(FLAGS + flags))
        mask = np.zeros((4, 592), bool)
        mask[:, [0, 94]] = True
        obs = np.zeros((4, 225), np.int16)
        self.assertFalse(graph.eligible(mask, obs))
        obs[:, TILE_OBS].reshape(4, 31, 7)[..., :2] = CANONICAL_TILE_XY
        self.assertTrue(graph.eligible(mask, obs))
        mask[:, 216:] = True
        self.assertFalse(graph.eligible(mask, obs))

    @unittest.skipUnless(torch.cuda.is_available(), 'CUDA required')
    def test_canonical_replay(self):
        self.check_replay(['--student-canonical-attention', '--student-tight-pack'])

    @unittest.skipUnless(torch.cuda.is_available(), 'CUDA required')
    def test_lookahead_including_tail(self):
        self.check_replay(['--student-canonical-attention', '--student-tight-pack', '--student-lookahead'])

    @unittest.skipUnless(torch.cuda.is_available(), 'CUDA required')
    def test_replay_after_eager_and_changed_targets(self):
        self.check_replay([])

    def check_replay(self, extra):
        args = opd.parse_args(FLAGS + ['--fused-adam'] + extra)
        eager = copy.copy(args)
        eager.student_cuda_graph = False
        torch.manual_seed(11)
        policy = opd.make_policy('entity_v2', dict(opd.STUDENT_512, d_model=64, layers=2, heads=4, ffn_width=192))
        model = opd.PPOPolicy(policy, dual_critic=True).cuda().eval()
        if extra:
            with torch.no_grad():
                model.policy.backbone.tile_bias.normal_(std=0.1)
        ref = copy.deepcopy(model)
        opt = opd.make_optimizer(model, args)
        ref_opt = opd.make_optimizer(ref, eager)
        graph = opd.StudentGraph(model, args)
        data = synthetic_rollout(model, 'cuda')
        data.obs[:, 0] = np.where(data.battle, opd.BATTLE, opd.CAMP)
        if extra:
            data.obs[:, TILE_OBS].reshape(4, 31, 7)[..., :2] = CANONICAL_TILE_XY
        data.preview_shape = (592, 10)
        data.previews = [(np.array([1]), np.ones((1, 10), np.int16)) for _ in range(4)]
        data.root_actions[data.battle, 0] = 1
        data.searched[:] = data.battle
        data.override[0] = True
        if args.student_lookahead:
            data = opd.RolloutReplay.concatenate([(None, data, slice(None))] * 3 + [(None, data, slice(0, 1))])
            args.epochs = eager.epochs = 2
        for i, packed in enumerate((True, False, True)):
            data.legal[~data.battle, :2] = not packed
            data.legal[~data.battle, 94:96] = packed
            data.behavior_logp[:] = np.where(data.legal, -np.log(2), -np.inf)
            data.root_adjustments[:, 0] = 1 + i
            data.returns[:] += 0.25
            expected = opd.update(ref, ref_opt, data, eager, np.random.default_rng(i))
            actual = opd.update(model, opt, data, args, np.random.default_rng(i), student_graph=graph)
            if args.student_lookahead:
                self.assertEqual(actual['optimizer_steps'], 8)
                self.assertEqual(actual['graph_steps'] > 0, packed)
            else:
                self.assertEqual(actual['graph_steps'], int(packed))
            for key in ('distill_kl', 'distill_anchor_kl', 'value_mse', 'policy_kl'):
                self.assertAlmostEqual(actual[key], expected[key], delta=1e-4)
            for p, q in zip(model.parameters(), ref.parameters(), strict=True):
                self.assertEqual(p.grad is None, q.grad is None)
                if p.grad is not None:
                    torch.testing.assert_close(p.grad, q.grad, atol=1e-5, rtol=1e-3)
                    self.assertEqual(opt.state[p]['step'].item(), ref_opt.state[q]['step'].item())
