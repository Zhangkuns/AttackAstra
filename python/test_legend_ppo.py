import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

import train_legend_ppo as ppo
from eval_legend_model import BATTLE, CAMP, DEFEAT, DRAFT


class DualGAETests(unittest.TestCase):
    def test_terminal_and_segment_bootstraps(self):
        values = np.array([0, 0, 0, 0.25, 0], dtype=np.float32)
        rewards = np.array([0, 0, 1, 0, 2], dtype=np.float32)
        outside = np.array([True, False, False, True, False])
        for boot in (0., 0.5):
            with self.subTest(boot=boot):
                adv, ret = ppo.dual_gae(values, rewards, outside, bootstrap=boot, next_outside=True)
                micro_last = 2 + boot
                micro_camp = -0.25 + 0.95 * micro_last
                battle = 1.25 + 0.95 * micro_camp
                camp = 1.75 + boot
                np.testing.assert_allclose(adv, [1.25 + 0.95 * camp, 0.95 * battle,
                                                 battle, camp, micro_last], rtol=1e-6)
                np.testing.assert_allclose(ret, adv + values)

    def test_unclosed_macro_and_missing_successor(self):
        values = np.array([0., 0.5, 0.25, 0.125], dtype=np.float32)
        rewards = np.array([0., 1., 0., 99.], dtype=np.float32)
        outside = np.array([True, False, True, False])
        adv, _ = ppo.dual_gae(values, rewards, outside, bootstrap=None, next_outside=False)
        np.testing.assert_allclose(adv, [1.25, 0.75 - 0.95 * 0.125, np.nan, np.nan])
        adv, _ = ppo.dual_gae(values, rewards, outside, bootstrap=0.75, next_outside=False)
        np.testing.assert_allclose(adv[[0, 3]], [1.25, 99.625])
        self.assertTrue(np.isnan(adv[2]))

    def test_advantage_normalization_is_per_phase(self):
        advantages = np.array([2.0, 100.0, 4.0, 200.0], dtype=np.float32)
        outside = np.array([True, False, True, False])
        np.testing.assert_allclose(ppo.normalize(advantages, outside), [-1, -1, 1, 1])


class RolloutBoundaryTests(unittest.TestCase):
    def test_camp_successor_is_the_next_segments_first_decision(self):
        class Environment:
            # Reuses the observation and legal buffers, like the Rust FFI.
            def __init__(self):
                self.obs = np.array([[DRAFT, 0, 0]], dtype=np.int16)
                self.legal = np.array([[True, False]])
                self.progress = iter(((BATTLE, 0, 0), (CAMP, 0, 0),
                                      (BATTLE, 0, 1), (DEFEAT, 0, 1)))

            def __enter__(self):
                return self

            def __exit__(self, *_):
                pass

            def observe(self):
                return self.obs, self.legal

            def step(self, actions):
                assert list(actions) == [0]
                self.obs[0] = next(self.progress)
                done = self.obs[0, 0] == DEFEAT
                self.legal[0, 0] = not done
                return self.obs, self.legal, np.array([[-int(done), done, 0, 0]])

        class Policy:
            def eval(self):
                pass

            def __call__(self, obs, legal):
                return (torch.zeros_like(legal, dtype=torch.float32).masked_fill(~legal, -torch.inf),
                        obs[:, 0].float() / 4)

        args = SimpleNamespace(device="cpu", workers=1, segment_steps=2, max_decisions=99,
                               max_battle_actions=99, clear_reward=0.1)
        with patch.object(ppo, "Batch", return_value=Environment()):
            segments, stats = ppo.collect(Policy(), [17], args)
        self.assertEqual(stats["steps"], 4)
        self.assertEqual(stats["intermediate_segments"], 1)
        early, late = segments
        self.assertEqual((early.boundary, late.boundary), ("segment", "terminal"))
        self.assertEqual((early.bootstrap, late.bootstrap), (0.25, 0.0))
        self.assertEqual(early.rewards, [0, 0.1])
        self.assertEqual(late.rewards, [0, -1])
        np.testing.assert_array_equal(early.successor_obs, late.observations[0])
        np.testing.assert_array_equal(early.successor_mask, late.masks[0])
        self.assertEqual([int(o[0]) for o in early.observations], [DRAFT, BATTLE])
        self.assertEqual(early.log_probs + late.log_probs, [0.0] * 4)
        self.assertAlmostEqual(early.targets()[1][0], 0.35)


if __name__ == "__main__":
    unittest.main()


class BudgetArgumentTests(unittest.TestCase):
    def test_budget_must_be_positive(self):
        argv = ["train_legend_ppo.py", "--init", "unused.pt", "--out", "unused-out.pt",
                "--max-sampled-steps", "0"]
        with patch("sys.argv", argv), self.assertRaises(SystemExit):
            ppo.main()
