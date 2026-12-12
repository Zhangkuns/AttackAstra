"""CPU regressions for OPD sampling probabilities and PPO row eligibility."""
import unittest

import numpy as np
import torch

from test_legend_opd import synthetic_rollout, tiny_checkpoint
from train_legend_opd import BATTLE, CAMP, parse_args, update
from train_legend_ppo import PPOPolicy
from train_offline import checkpoint_model


class OPDPPOMaskTests(unittest.TestCase):
    def setUp(self):
        self.model = PPOPolicy(checkpoint_model(tiny_checkpoint()), dual_critic=True).eval()
        self.actor = self.model.policy.backbone.actor
        with torch.no_grad():
            self.actor.weight.zero_()
            self.actor.bias.zero_()
            self.actor.bias[0] = np.log(2.0)
        self.rollout = r = synthetic_rollout(self.model)
        r.obs[:, 0] = np.where(r.battle, BATTLE, CAMP)
        # Battle stores the baseline; camp stores the already normalized advantage.
        r.returns.fill(1.0)
        r.advantages[:] = np.where(r.battle, 0.0, 1.0)

    def _update(self, battle_temp=1.0, camp_temp=1.0):
        args = parse_args([
            "--init", "i.pt", "--out", "o.pt", "--device", "cpu", "--epochs", "1",
            "--minibatch", "4", "--microbatch", "4", "--kl-limit", "0",
            "--anchor-weight", "0", "--value-weight", "0",
            "--battle-ppo-weight", "0.1", "--camp-ppo-weight", "0.1",
            "--rollout-temp", str(battle_temp), "--camp-rollout-temp", str(camp_temp),
        ])
        optimizer = torch.optim.SGD(self.model.parameters(), lr=0.0)
        stats = update(self.model, optimizer, self.rollout, args, np.random.default_rng(8))
        self.assertEqual(stats["optimizer_steps"], 1)
        self.assertTrue(torch.isfinite(self.actor.bias.grad).all())
        return stats

    def test_battle_ratio_is_one_at_sampling_temperature(self):
        r = self.rollout
        # Action 0 has probability 2/3 at T=1 and 4/5 at T=0.5.
        r.sampled_logp[r.battle] = np.log(4 / 5)
        r.advantages[~r.battle] = 0.0
        stats = self._update(battle_temp=0.5)
        self.assertAlmostEqual(stats["battle_ppo"], -1.0, places=6)
        # d(-0.1 * ratio)/d(logit_0) = -0.1 * (1 - 4/5) / 0.5.
        self.assertAlmostEqual(self.actor.bias.grad[0].item(), -0.04, places=6)

    def test_excluded_battle_row_cannot_overflow_ratio(self):
        r = self.rollout
        r.on_policy[2] = False
        r.dagger[2] = True
        r.searched[2] = True
        r.root_actions[2, 0] = 0
        r.sampled_logp[2] = -1000.0  # exp(log_ratio) would overflow before multiplication by zero.
        stats = self._update()
        self.assertAlmostEqual(stats["battle_ppo"], -1.0, places=6)
        self.assertAlmostEqual(stats["camp_ppo"], -1.0, places=6)

    def test_greedy_phase_excluded_even_with_legacy_on_policy_flags(self):
        r = self.rollout
        sampled = r.sampled_logp.copy()
        for battle in (True, False):
            with self.subTest(greedy="battle" if battle else "camp"):
                r.sampled_logp[:] = np.where(r.battle == battle, 0.0, sampled)
                stats = self._update(battle_temp=float(not battle), camp_temp=float(battle))
                excluded, active = ("battle_ppo", "camp_ppo") if battle else ("camp_ppo", "battle_ppo")
                self.assertEqual(stats.get(excluded, 0.0), 0.0)
                self.assertAlmostEqual(stats[active], -1.0, places=6)

    def test_forced_rows_excluded_from_both_ppo_means(self):
        r = self.rollout
        # Rows 2 and 3 are forced battle and camp decisions, respectively.
        r.legal[2:, 1] = False
        r.behavior_logp[2:, :2] = (0.0, -np.inf)
        r.sampled_logp[2:] = 0.0
        # Leave on_policy true so this exercises the legal count independently.
        r.returns[2] = r.advantages[3] = -5.0
        stats = self._update()
        for key in ("battle_ppo", "camp_ppo"):
            with self.subTest(term=key):
                self.assertAlmostEqual(stats[key], -1.0, places=6)
        # Each phase contributes one full (not half) gradient of -0.1 * (1 - 2/3).
        self.assertAlmostEqual(self.actor.bias.grad[0].item(), -0.2 / 3, places=6)

    def test_forced_camp_row_excluded_from_advantage_normalization(self):
        r = self.rollout
        r.battle[:] = False
        r.obs[:, 0] = CAMP
        r.legal[3, 1] = False
        r.on_policy[3] = False
        r.advantages.fill(0.0)
        r.returns[:] = [-1.0, 0.0, 1.0, 100.0]
        r.finish(4)
        expected = np.array([-1.0, 0.0, 1.0]) * np.sqrt(1.5)
        np.testing.assert_allclose(r.advantages[:3], expected, atol=1e-6)
