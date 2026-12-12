import json
from pathlib import Path
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

from astrals import Batch
import train_legend_ppo as ppo
from eval_legend_model import BATTLE, CAMP, DEFEAT, DRAFT, VICTORY
from fast_entity_v2 import FastPPORunner
from legend_cohort import COHORT, EPISODES, SEED_BASE, cohort_seeds
from train_offline import PolicyAdapter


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


class BudgetArgumentTests(unittest.TestCase):
    def test_retired_eval_options_and_training_overlap(self):
        with tempfile.TemporaryDirectory() as tmp:
            registry = Path(tmp) / "registry.json"
            registry.write_text(json.dumps({"splits": {"train": {"entries": [
                {"campaign_seed": cohort_seeds()[-1]}]}}}))
            base = ["train_legend_ppo.py", "--init-fresh", "--out", str(Path(tmp) / "out.pt"),
                    "--batch-size", "1"]
            for flags in (["--eval-episodes", "256"], ["--dev-split", "dev2"],
                          ["--eval-episodes", "1", "--preregistration", str(registry)]):
                with self.subTest(flags=flags), patch("sys.argv", base + flags), patch("sys.stderr"), \
                        patch.object(ppo, "make_policy", side_effect=AssertionError), self.assertRaises(SystemExit):
                    ppo.main()

    def test_budget_must_be_positive(self):
        argv = ["train_legend_ppo.py", "--init", "unused.pt", "--out", "unused-out.pt",
                "--max-sampled-steps", "0"]
        with patch("sys.argv", argv), self.assertRaises(SystemExit):
            ppo.main()

    def test_snapshot_and_warmup_argument_validation(self):
        bad_argvs = [
            ["train_legend_ppo.py", "--init", "a.pt", "--out", "b.pt", "--warmup-updates", "-1"],
            ["train_legend_ppo.py", "--init", "a.pt", "--out", "b.pt", "--snapshot-frac", "1.0", "--snapshot-npz", "x.npz"],
            ["train_legend_ppo.py", "--init", "a.pt", "--out", "b.pt", "--snapshot-frac", "0.5"],
            ["train_legend_ppo.py", "--init", "a.pt", "--out", "b.pt", "--snapshot-min-battle", "12"],
            ["train_legend_ppo.py", "--init", "a.pt", "--out", "b.pt", "--battle-data", "x.jsonl", "--snapshot-npz", "x.npz"],
            ["train_legend_ppo.py", "--init", "a.pt", "--out", "b.pt", "--xp-reward-scale", "-0.001"],
            ["train_legend_ppo.py", "--init", "a.pt", "--out", "b.pt", "--xp-reward-scale", "nan"],
            ["train_legend_ppo.py", "--init", "a.pt", "--out", "b.pt", "--xp-reward-cap", "-1.0"],
            ["train_legend_ppo.py", "--init", "a.pt", "--out", "b.pt", "--battle-timeout-penalty", "0.1"],
            ["train_legend_ppo.py", "--init", "a.pt", "--out", "b.pt", "--battle-timeout-penalty", "nan"],
            ["train_legend_ppo.py", "--init", "a.pt", "--out", "b.pt", "--eval-max-battle-actions", "0"],
            ["train_legend_ppo.py", "--init", "a.pt", "--out", "b.pt", "--eval-max-battle-actions", "-4"],
        ]
        for argv in bad_argvs:
            with self.subTest(argv=argv), patch("sys.argv", argv), self.assertRaises(SystemExit):
                ppo.main()


class DynamicSeedsTests(unittest.TestCase):
    def test_ordered_evaluation_and_full_exclusion_even_for_smoke(self):
        for count in (EPISODES, 2):
            with self.subTest(count=count), tempfile.TemporaryDirectory() as tmp:
                argv = ["train_legend_ppo.py", "--init-fresh", "--out", str(Path(tmp) / "out.pt"),
                        "--device", "cpu", "--threads", "1", "--workers", "1", "--iterations", "1",
                        "--d-model", "32", "--layers", "1", "--heads", "4", "--ffn-width", "64",
                        "--batch-size", "1", "--max-decisions", "2", "--dynamic-seeds",
                        "--seed-base", str(cohort_seeds()[-1])]
                if count != EPISODES:
                    argv += ["--eval-episodes", str(count)]
                summary = dict(episodes=count, wins=0, total_cleared=0, truncated=0)
                with patch("sys.argv", argv), patch("builtins.print"), \
                        patch.object(ppo, "evaluate_campaigns", return_value=(summary, [])) as evaluate, \
                        patch.object(ppo, "save_checkpoint") as save, \
                        patch.object(ppo, "collect", side_effect=StopIteration) as collect, \
                        self.assertRaises(StopIteration):
                    ppo.main()
                self.assertEqual(evaluate.call_args.args[1], cohort_seeds()[:count])
                self.assertEqual(evaluate.call_args.kwargs["max_decisions"], 512 if count == EPISODES else 2)
                self.assertEqual(collect.call_args.args[1], [SEED_BASE + EPISODES])
                self.assertEqual(summary["smoke"], count != EPISODES)
                self.assertEqual(summary["cohort"], COHORT if count == EPISODES else None)
                self.assertEqual(save.call_args.args[1]["training"]["eval_cohort"], summary["cohort"])

    def test_uniqueness_and_held_out_disjointness(self):
        splits = json.loads(ppo.REGISTRY.read_text())["splits"]
        held_out = {
            int(e["campaign_seed"])
            for name, split in splits.items()
            if name != "train"
            for e in split["entries"]
        }
        held_out.update(cohort_seeds())
        end = SEED_BASE + EPISODES
        gen = ppo.DynamicSeedGenerator(
            SEED_BASE,
            excluded=held_out,
            reserved_ranges=((end + 300, end + 320),),
        )
        b1 = gen.next_batch(600)
        b2 = gen.next_batch(600)
        all_seeds = b1 + b2
        self.assertEqual(len(all_seeds), 1200)
        self.assertEqual(len(set(all_seeds)), 1200)
        self.assertTrue(set(all_seeds).isdisjoint(held_out))
        self.assertFalse(any(end + 300 <= s < end + 320 for s in all_seeds))
        self.assertEqual(gen.generated, 1200)

    def test_default_seed_base_is_above_preregistered_splits(self):
        splits = json.loads(ppo.REGISTRY.read_text())["splits"]
        all_prereg = {
            int(e["campaign_seed"])
            for split in splits.values()
            for e in split["entries"]
        }
        gen = ppo.DynamicSeedGenerator(ppo.DEFAULT_SEED_BASE, excluded=all_prereg)
        batch = gen.next_batch(1024)
        self.assertEqual(batch[0], ppo.DEFAULT_SEED_BASE)
        self.assertEqual(batch[-1], ppo.DEFAULT_SEED_BASE + 1023)
        self.assertTrue(set(batch).isdisjoint(all_prereg))


class DualCriticTests(unittest.TestCase):
    def _tiny_adapter(self):
        torch.manual_seed(11)
        return PolicyAdapter("tiny", {"width": 16, "hidden": 32}, obs_fields=448, action_count=592)

    def test_dual_critic_routing_and_gradients(self):
        model = ppo.PPOPolicy(self._tiny_adapter(), dual_critic=True)
        with torch.no_grad():
            model.battle_critic.weight.fill_(0.0)
            model.battle_critic.bias.fill_(2.5)
            model.outside_critic.weight.fill_(0.0)
            model.outside_critic.bias.fill_(-1.25)

        obs = torch.zeros((4, 448), dtype=torch.long)
        obs[:, 0] = torch.tensor([BATTLE, CAMP, DRAFT, BATTLE], dtype=torch.long)
        legal = torch.zeros((4, 592), dtype=torch.bool)
        legal[:, 0] = True

        _, values = model(obs, legal)
        np.testing.assert_allclose(values.detach().numpy(), [2.5, -1.25, -1.25, 2.5], rtol=1e-6)

        # Loss only on battle rows must only produce non-zero grad on battle_critic.
        model.zero_grad()
        loss_battle = (values[obs[:, 0] == BATTLE] ** 2).sum()
        loss_battle.backward()
        self.assertGreater(model.battle_critic.bias.grad.abs().item(), 0.0)
        self.assertEqual(model.outside_critic.bias.grad.abs().item(), 0.0)

        # Loss only on outside rows must only produce non-zero grad on outside_critic.
        model.zero_grad()
        _, values2 = model(obs, legal)
        loss_out = (values2[obs[:, 0] != BATTLE] ** 2).sum()
        loss_out.backward()
        self.assertEqual(model.battle_critic.bias.grad.abs().item(), 0.0)
        self.assertGreater(model.outside_critic.bias.grad.abs().item(), 0.0)

    def test_legacy_single_critic_migration_and_save_reload(self):
        adapter = self._tiny_adapter()
        single = ppo.PPOPolicy(adapter, dual_critic=False)
        with torch.no_grad():
            single.critic.weight.uniform_(-0.5, 0.5)
            single.critic.bias.fill_(0.75)
        legacy_sd = single.critic.state_dict()

        # Migrate legacy single-head critic into dual-critic model.
        migrated = ppo.PPOPolicy(adapter, legacy_sd, dual_critic=True)
        self.assertIsNone(migrated.critic)
        torch.testing.assert_close(migrated.battle_critic.weight, single.critic.weight)
        torch.testing.assert_close(migrated.battle_critic.bias, single.critic.bias)
        torch.testing.assert_close(migrated.outside_critic.weight, single.critic.weight)
        torch.testing.assert_close(migrated.outside_critic.bias, single.critic.bias)

        # Diverge the two heads, save state dicts, reload into fresh dual-critic model.
        with torch.no_grad():
            migrated.battle_critic.bias.add_(1.0)
            migrated.outside_critic.bias.sub_(2.0)
        reloaded = ppo.PPOPolicy(
            adapter,
            dual_critic=True,
            battle_critic_state=migrated.battle_critic.state_dict(),
            outside_critic_state=migrated.outside_critic.state_dict(),
        )
        obs = torch.zeros((3, 448), dtype=torch.long)
        obs[:, 0] = torch.tensor([BATTLE, CAMP, DRAFT], dtype=torch.long)
        legal = torch.zeros((3, 592), dtype=torch.bool)
        legal[:, 0] = True
        with torch.no_grad():
            l1, v1 = migrated(obs, legal)
            l2, v2 = reloaded(obs, legal)
        torch.testing.assert_close(v1, v2)
        torch.testing.assert_close(l1[:, 0], l2[:, 0])

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required for FastPPORunner dual-critic test")
    def test_fast_ppo_runner_dual_critic_parity(self):
        device = torch.device("cuda:0")
        torch.manual_seed(5)
        adapter = PolicyAdapter("entity_v2", {}, obs_fields=448, action_count=592)
        model = ppo.PPOPolicy(adapter, dual_critic=True).to(device)
        with torch.no_grad():
            model.battle_critic.weight.uniform_(-0.1, 0.1)
            model.battle_critic.bias.fill_(1.5)
            model.outside_critic.weight.uniform_(-0.1, 0.1)
            model.outside_critic.bias.fill_(-0.75)

        lr_t = torch.tensor(1e-4, dtype=torch.float32, device=device)
        opt = torch.optim.Adam(model.parameters(), lr=lr_t, eps=1e-5, fused=True, capturable=True)
        runner = FastPPORunner(model, opt, rollout_slots=4, minibatch=4, device=device, lr_tensor=lr_t)

        # Grab real observations (draft + battle) from Rust env.
        with Batch(np.array([20_000_000_000_100, 20_000_000_000_101, 20_000_000_000_102, 20_000_000_000_103],
                            dtype=np.uint64), workers=2, scenario="legend-full-random") as env:
            obs, legal = env.observe()
            # Advance slots 0, 1 past draft into battle; keep slots 2, 3 in draft.
            act = np.full(4, -1, dtype=np.int32)
            for s in (0, 1):
                act[s] = int(np.flatnonzero(legal[s])[0])
            obs, legal, _ = env.step(act)

        model.eval()
        with torch.no_grad():
            _, ref_vals = model(
                torch.as_tensor(obs, dtype=torch.long, device=device),
                torch.as_tensor(legal, dtype=torch.bool, device=device),
            )
            fast_vals = runner.value_batch(obs, legal)
            _, _, sample_vals, _, _, _ = runner.sample_all(obs, legal, np.ones(4, dtype=bool))
        np.testing.assert_allclose(fast_vals, ref_vals.cpu().numpy(), atol=5e-2, rtol=5e-2)
        np.testing.assert_allclose(sample_vals, ref_vals.cpu().numpy(), atol=5e-2, rtol=5e-2)


class OptimizerAndWarmupTests(unittest.TestCase):
    def test_scheduled_lr_linear_ramp(self):
        base = 3e-4
        self.assertAlmostEqual(ppo.scheduled_lr(0, base, 50), 0.1 * base, places=10)
        self.assertAlmostEqual(ppo.scheduled_lr(25, base, 50), 0.55 * base, places=10)
        self.assertAlmostEqual(ppo.scheduled_lr(50, base, 50), base, places=10)
        self.assertAlmostEqual(ppo.scheduled_lr(100, base, 50), base, places=10)
        self.assertAlmostEqual(ppo.scheduled_lr(0, base, 0), base, places=10)

    def test_optimizer_export_restore_roundtrip_cpu(self):
        torch.manual_seed(3)
        m1 = torch.nn.Linear(8, 4)
        opt1 = torch.optim.Adam(m1.parameters(), lr=3e-4, eps=1e-5)
        # Empty state returns False on restore (treats as fresh).
        self.assertFalse(ppo.restore_optimizer_state(opt1, ppo.export_optimizer_state(opt1), device="cpu", base_lr=3e-4))
        x = torch.randn(5, 8)
        for _ in range(3):
            opt1.zero_grad()
            (m1(x) ** 2).sum().backward()
            opt1.step()
        exported = ppo.export_optimizer_state(opt1)

        m2 = torch.nn.Linear(8, 4)
        m2.load_state_dict(m1.state_dict())
        opt2 = torch.optim.Adam(m2.parameters(), lr=1e-4, eps=1e-5)
        restored = ppo.restore_optimizer_state(opt2, exported, device="cpu", base_lr=1e-4)
        self.assertTrue(restored)
        self.assertEqual(opt2.param_groups[0]["lr"], 1e-4)
        self.assertEqual(opt2.state[m2.weight]["step"].item(), 3.0)
        torch.testing.assert_close(opt2.state[m2.weight]["exp_avg"], opt1.state[m1.weight]["exp_avg"])
        torch.testing.assert_close(opt2.state[m2.weight]["exp_avg_sq"], opt1.state[m1.weight]["exp_avg_sq"])

    def test_cpu_update_warmup_schedule(self):
        torch.manual_seed(7)
        adapter = PolicyAdapter("tiny", {"width": 16, "hidden": 32}, obs_fields=448, action_count=592)
        model = ppo.PPOPolicy(adapter)
        opt = torch.optim.Adam(model.parameters(), lr=1e-3, eps=1e-5)

        seg = ppo.Segment(boundary="terminal", bootstrap=0.0)
        for i in range(6):
            o = np.zeros(448, dtype=np.int16)
            o[0] = BATTLE if i % 2 == 0 else CAMP
            m = np.zeros(592, dtype=bool)
            m[:3] = True
            seg.append(o, m, 0, -1.0986, 0.0)
            seg.rewards.append(0.1 if i == 5 else 0.0)

        args = SimpleNamespace(device="cpu", minibatch=2, lr=1e-3)
        rng = np.random.default_rng(0)
        seen_lrs = []
        orig_step = opt.step

        def spy_step(*a, **kw):
            seen_lrs.append(float(opt.param_groups[0]["lr"]))
            return orig_step(*a, **kw)

        with patch.object(opt, "step", side_effect=spy_step):
            res = ppo.update(model, opt, [seg], args, rng, warmup_updates=4, total_updates=0)
        # 6 rows / minibatch 2 = 3 steps per epoch * 2 epochs = 6 steps (unless KL triggers early).
        self.assertGreaterEqual(len(seen_lrs), 3)
        for idx, lr_val in enumerate(seen_lrs):
            self.assertAlmostEqual(lr_val, ppo.scheduled_lr(idx, 1e-3, 4), places=9)
        self.assertEqual(res["optimizer_steps"], len(seen_lrs))

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required for FastPPORunner warmup/persistence test")
    def test_fast_ppo_runner_warmup_and_state_persistence(self):
        device = torch.device("cuda:0")
        torch.manual_seed(13)
        adapter = PolicyAdapter("entity_v2", {}, obs_fields=448, action_count=592)
        model = ppo.PPOPolicy(adapter, dual_critic=True).to(device)
        lr_t = torch.tensor(1e-3, dtype=torch.float32, device=device)
        opt = torch.optim.Adam(model.parameters(), lr=lr_t, eps=1e-5, fused=True, capturable=True)
        runner = FastPPORunner(
            model, opt, rollout_slots=8, minibatch=4, device=device,
            lr_tensor=lr_t, base_lr=1e-3, warmup_updates=10,
        )

        # Populate GPU slabs with real observations.
        with Batch(np.arange(20_000_000_000_200, 20_000_000_000_208, dtype=np.uint64),
                   workers=2, scenario="legend-full-random") as env:
            obs, legal = env.observe()
        n = 8
        runner.ensure_slabs(n)
        runner._slab_obs[:n].copy_(torch.as_tensor(obs, dtype=torch.int16, device=device))
        runner._slab_legal[:n].copy_(torch.as_tensor(legal, dtype=torch.bool, device=device))
        acts = np.array([int(np.flatnonzero(legal[i])[0]) for i in range(n)], dtype=np.int64)
        runner._slab_act[:n].copy_(torch.as_tensor(acts, dtype=torch.int64, device=device))
        runner._slab_lp[:n].fill_(-1.0)
        runner._slab_adv[:n].copy_(torch.linspace(-1.0, 1.0, n, device=device))
        runner._slab_ret[:n].copy_(torch.linspace(-0.5, 0.5, n, device=device))

        rng = np.random.default_rng(42)
        _, _, updates1 = runner.run_ppo_update(n, rng, epochs=2, kl_limit=100.0)
        self.assertEqual(updates1, 4)
        self.assertEqual(runner.total_updates, 4)
        # Step 3 (4th update, 0-indexed) has LR = 1e-3 * (0.1 + 0.9 * 3/10) = 3.7e-4.
        self.assertAlmostEqual(float(lr_t.item()), ppo.scheduled_lr(3, 1e-3, 10), places=7)
        # Optimizer state step tensor must equal 4 (proving graph mutated live opt.state!).
        p0 = next(model.parameters())
        self.assertEqual(float(opt.state[p0]["step"].item()), 4.0)

        # Export & restore into a brand new model/optimizer/runner (no warmup on resume)
        # and verify graph capture preserves restored step=4 and advances cleanly to step=8!
        exported_opt = ppo.export_optimizer_state(opt)
        model2 = ppo.PPOPolicy(PolicyAdapter("entity_v2", {}, obs_fields=448, action_count=592), dual_critic=True).to(device)
        model2.load_state_dict(model.state_dict())
        lr_t2 = torch.tensor(1e-3, dtype=torch.float32, device=device)
        opt2 = torch.optim.Adam(model2.parameters(), lr=lr_t2, eps=1e-5, fused=True, capturable=True)
        self.assertTrue(ppo.restore_optimizer_state(opt2, exported_opt, device=device, base_lr=1e-3, lr_tensor=lr_t2))
        self.assertIs(opt2.param_groups[0]["lr"], lr_t2)
        p0_2 = next(model2.parameters())
        self.assertEqual(float(opt2.state[p0_2]["step"].item()), 4.0)

        runner2 = FastPPORunner(
            model2, opt2, rollout_slots=8, minibatch=4, device=device,
            lr_tensor=lr_t2, base_lr=1e-3, warmup_updates=0,
        )
        runner2.ensure_slabs(n)
        runner2._slab_obs[:n].copy_(runner._slab_obs[:n])
        runner2._slab_legal[:n].copy_(runner._slab_legal[:n])
        runner2._slab_act[:n].copy_(runner._slab_act[:n])
        runner2._slab_lp[:n].copy_(runner._slab_lp[:n])
        runner2._slab_adv[:n].copy_(runner._slab_adv[:n])
        runner2._slab_ret[:n].copy_(runner._slab_ret[:n])
        _, _, updates2 = runner2.run_ppo_update(n, np.random.default_rng(99), epochs=2, kl_limit=100.0)
        self.assertEqual(updates2, 4)
        # 4 restored + 4 new = 8! (If graph warmup corrupted state, this would be wrong.)
        self.assertEqual(float(opt2.state[p0_2]["step"].item()), 8.0)


class PerBattleLoggingTests(unittest.TestCase):
    def test_battle_pass_counts(self):
        summary = {"cleared_histogram": {0: 2, 1: 3, 2: 5, "4": 1, 12: 4}}
        passes = ppo.battle_pass_counts(summary)
        self.assertEqual(len(passes), 12)
        self.assertEqual(passes[0], 13)  # cleared >= 1: 3+5+1+4
        self.assertEqual(passes[1], 10)  # cleared >= 2: 5+1+4
        self.assertEqual(passes[2], 5)   # cleared >= 3: 1+4
        self.assertEqual(passes[3], 5)   # cleared >= 4: 1+4
        self.assertEqual(passes[4], 4)   # cleared >= 5: 4
        self.assertEqual(passes[11], 4)  # cleared >= 12: 4


class SnapshotCurriculumTests(unittest.TestCase):
    def _write_real_npz(self, path: Path, seeds: list[int]) -> None:
        """Generate a tiny real legend-p5-v1 .npz shard from Rust teacher rollouts."""
        all_obs = []
        all_actual = []
        rows = []
        with Batch(np.asarray(seeds, dtype=np.uint64), workers=2, scenario="legend-full-random") as env:
            obs, legal = env.observe()
            count = len(seeds)
            active = np.ones(count, dtype=bool)
            decisions = np.zeros(count, dtype=np.uint32)
            battle_actions = np.zeros(count, dtype=np.uint32)
            ep_obs = [[] for _ in range(count)]
            ep_act = [[] for _ in range(count)]
            while active.any():
                phases = obs[:, 0]
                battle = phases == BATTLE
                battle_actions[~battle] = 0
                actions = env.teacher_actions(active, decisions, battle_actions)
                for s in np.flatnonzero(active):
                    ep_obs[s].append(obs[s].copy())
                    ep_act[s].append(int(actions[s]))
                decisions[active] += 1
                battle_actions[active & battle] += 1
                obs, legal, res = env.step(actions)
                done = active & ((res[:, 1] != 0) | (res[:, 2] != 0) | (decisions >= 200))
                active[done] = False
        for i, seed in enumerate(seeds):
            all_obs.extend(ep_obs[i])
            all_actual.extend(ep_act[i])
            rows.append({"seed": int(seed), "decisions": len(ep_act[i])})
        meta = {"format": "legend-p5-v1", "rows": rows}
        np.savez(
            path,
            metadata=np.array(json.dumps(meta)),
            obs=np.asarray(all_obs, dtype=np.int16),
            actual=np.asarray(all_actual, dtype=np.int16),
        )

    def test_load_rejects_held_out_and_balances_sampling(self):
        with tempfile.TemporaryDirectory() as tmp:
            shard = Path(tmp) / "test-000.npz"
            # Synthetic multi-battle shard with imbalanced battle_id counts (10x battle 1, 1x battle 5).
            obs_rows = []
            act_rows = []
            meta_rows = []
            for idx in range(10):
                # DRAFT -> BATTLE(0) -> CAMP -> BATTLE(1)
                ep_o = np.zeros((4, 448), dtype=np.int16)
                ep_o[:, 0] = [DRAFT, BATTLE, CAMP, BATTLE]
                ep_o[3, 1] = 0
                ep_o[3, 2] = 1  # battle_id = 1
                obs_rows.append(ep_o)
                act_rows.append(np.array([0, 1, 2, 3], dtype=np.int16))
                meta_rows.append({"seed": 30_000 + idx, "decisions": 4})
            # One late battle episode reaching battle_id = 5 (region 1, enc 2)
            ep_late = np.zeros((3, 448), dtype=np.int16)
            ep_late[:, 0] = [DRAFT, CAMP, BATTLE]
            ep_late[2, 1] = 1
            ep_late[2, 2] = 2  # battle_id = 5
            obs_rows.append(ep_late)
            act_rows.append(np.array([0, 1, 2], dtype=np.int16))
            meta_rows.append({"seed": 30_999, "decisions": 3})

            np.savez(
                shard,
                metadata=np.array(json.dumps({"format": "legend-p5-v1", "rows": meta_rows})),
                obs=np.concatenate(obs_rows, axis=0),
                actual=np.concatenate(act_rows, axis=0),
            )

            # Rejects held-out overlap.
            with self.assertRaises(ValueError):
                ppo.load_npz_battle_snapshots([shard], min_battle=1, held_out_seeds={30_999})

            # Loads from directory path and filters min_battle=1 (excludes battle_id=0).
            snaps = ppo.load_npz_battle_snapshots([tmp], min_battle=1, held_out_seeds={999_999})
            pool = ppo.SnapshotPool(snaps)
            self.assertEqual(pool.battle_counts(), {1: 10, 5: 1})

            rng = np.random.default_rng(123)
            balanced = pool.sample(2000, rng, weight_mode="balanced")
            b5_frac = sum(s.battle_id == 5 for s in balanced) / len(balanced)
            self.assertAlmostEqual(b5_frac, 0.5, delta=0.05)

            uniform = pool.sample(2000, rng, weight_mode="uniform")
            b5_unif = sum(s.battle_id == 5 for s in uniform) / len(uniform)
            self.assertLess(b5_unif, 0.16)

    def test_mixed_suffix_rollout_and_fast_parity(self):
        with tempfile.TemporaryDirectory() as tmp:
            shard = Path(tmp) / "real-000.npz"
            self._write_real_npz(shard, [21_000_000_000_001, 21_000_000_000_002])
            snaps = ppo.load_npz_battle_snapshots([shard], min_battle=1, held_out_seeds=set())
            self.assertGreater(len(snaps), 0)
            chosen_snaps = [snaps[0], snaps[-1]]
            camp_seeds = [21_000_000_000_101, 21_000_000_000_102]
            mixed_seeds = camp_seeds + [s.seed for s in chosen_snaps]

            # Deterministic policy: always picks first legal action (logit=0 on legal, -inf illegal,
            # except make first legal logit much higher so multinomial is deterministic).
            class DeterministicPolicy(torch.nn.Module):
                def forward(self, obs, legal):
                    idx = torch.arange(legal.shape[1], device=obs.device).unsqueeze(0)
                    # Huge negative slope so lowest-index legal action has probability ~1.
                    logits = (-100.0 * idx.float()).masked_fill(~legal, -torch.inf)
                    values = torch.zeros(obs.shape[0], dtype=torch.float32, device=obs.device)
                    return logits, values

            args = SimpleNamespace(
                device="cpu", workers=2, segment_steps=16, max_decisions=64,
                max_battle_actions=32, clear_reward=0.1,
            )
            segs_slow, stats_slow = ppo.collect(
                DeterministicPolicy(), mixed_seeds, args, snapshots=chosen_snaps
            )
            self.assertEqual(stats_slow["episodes"], 4)
            self.assertEqual(stats_slow["campaign_episodes"], 2)
            self.assertEqual(stats_slow["snapshot_episodes"], 2)
            self.assertEqual(
                stats_slow["wins"],
                stats_slow["campaign_wins"] + stats_slow["snapshot_wins"],
            )
            self.assertEqual(
                stats_slow["clears"],
                stats_slow["campaign_clears"] + stats_slow["snapshot_clears"],
            )
            self.assertGreater(stats_slow["steps"], 0)
            # Every segment's targets must have usable finite advantages.
            advs = np.concatenate([s.targets()[0] for s in segs_slow])
            self.assertTrue(np.isfinite(advs).any())

            # Exact bit-for-bit parity between collect() and collect_fast() on the same
            # deterministic policy & mixed campaign + snapshot batch.
            class DeterministicRunner:
                device = torch.device("cpu")

                def __init__(self):
                    self._buf_obs = None
                    self._buf_legal = None

                def ensure_rollout_buf(self, needed: int):
                    if self._buf_obs is None or self._buf_obs.shape[0] < needed:
                        cap = max(needed, 64)
                        self._buf_obs = torch.empty((cap, 448), dtype=torch.int16)
                        self._buf_legal = torch.empty((cap, 592), dtype=torch.bool)
                    return self._buf_obs, self._buf_legal

                def sample_all(self, obs_np, legal_np, active_np, active_slots=None):
                    count = obs_np.shape[0]
                    actions = np.full(count, -1, dtype=np.int32)
                    lps = np.zeros(count, dtype=np.float32)
                    vals = np.zeros(count, dtype=np.float32)
                    for slot in np.flatnonzero(active_np):
                        actions[slot] = int(np.flatnonzero(legal_np[slot])[0])
                    return (
                        actions,
                        lps,
                        vals,
                        torch.as_tensor(obs_np, dtype=torch.int16),
                        torch.as_tensor(legal_np, dtype=torch.bool),
                        False,
                    )

                def value_batch(self, obs_np, legal_np):
                    return np.zeros(obs_np.shape[0], dtype=np.float32)

            with Batch(np.asarray(mixed_seeds, dtype=np.uint64), workers=2, scenario="legend-full-random") as env:
                segs_fast_det, stats_fast_det, _, _ = ppo.collect_fast(
                    DeterministicRunner(), env, mixed_seeds, args, snapshots=chosen_snaps
                )
            self.assertEqual(stats_fast_det, stats_slow)
            self.assertEqual(len(segs_fast_det), len(segs_slow))
            for sf, ss in zip(segs_fast_det, segs_slow):
                self.assertEqual(sf.boundary, ss.boundary)
                self.assertEqual(sf.bootstrap, ss.bootstrap)
                np.testing.assert_array_equal(sf.actions, np.asarray(ss.actions, dtype=np.int32))
                np.testing.assert_allclose(sf.rewards, np.asarray(ss.rewards, dtype=np.float32))
                af, rf = sf.targets()
                as_, rs_ = ss.targets()
                np.testing.assert_allclose(af, as_, equal_nan=True)
                np.testing.assert_allclose(rf, rs_, equal_nan=True)

            # On CUDA, also verify real FastPPORunner + EntityV2 + dual-critic on the mixed batch.
            if torch.cuda.is_available():
                dev = torch.device("cuda:0")
                torch.manual_seed(19)
                adapter = PolicyAdapter("entity_v2", {}, obs_fields=448, action_count=592)
                ppo_model = ppo.PPOPolicy(adapter, dual_critic=True).to(dev)
                lr_t = torch.tensor(1e-4, dtype=torch.float32, device=dev)
                opt = torch.optim.Adam(ppo_model.parameters(), lr=lr_t, eps=1e-5, fused=True, capturable=True)
                runner = FastPPORunner(ppo_model, opt, rollout_slots=4, minibatch=4, device=dev, lr_tensor=lr_t)
                fast_args = SimpleNamespace(
                    device="cuda:0", workers=2, segment_steps=16, max_decisions=40,
                    max_battle_actions=24, clear_reward=0.1,
                )
                with Batch(np.asarray(mixed_seeds, dtype=np.uint64), workers=2, scenario="legend-full-random") as env:
                    segs_fast, stats_fast, _, _ = ppo.collect_fast(
                        runner, env, mixed_seeds, fast_args, snapshots=chosen_snaps
                    )
                self.assertEqual(stats_fast["episodes"], 4)
                self.assertEqual(stats_fast["campaign_episodes"], 2)
                self.assertEqual(stats_fast["snapshot_episodes"], 2)
                self.assertEqual(
                    stats_fast["wins"],
                    stats_fast["campaign_wins"] + stats_fast["snapshot_wins"],
                )
                self.assertEqual(
                    stats_fast["clears"],
                    stats_fast["campaign_clears"] + stats_fast["snapshot_clears"],
                )
                self.assertGreater(stats_fast["steps"], 0)
                self.assertGreater(len(segs_fast), 0)
                advs_fast = np.concatenate([s.targets()[0] for s in segs_fast])
                self.assertTrue(np.isfinite(advs_fast).any())


class BattleTimeoutAndXpRewardTests(unittest.TestCase):
    """Deterministic unit tests for battle-timeout-as-defeat, decision truncation, and delta-XP reward."""

    @staticmethod
    def _make_mock_env(initial_row, transitions):
        """Build a 1-slot mock Batch compatible with both collect() and collect_fast()."""
        class MockBatch:
            def __init__(self):
                self._initial = initial_row
                self._transitions = list(transitions)
                self.obs = np.zeros((1, 448), dtype=np.int16)
                self.legal = np.zeros((1, 592), dtype=bool)
                self._idx = 0
                self._apply_obs(self._initial)

            def _apply_obs(self, row):
                phase, region, enc, xp = row
                self.obs.fill(0)
                self.obs[0, 0] = phase
                self.obs[0, 1] = region
                self.obs[0, 2] = enc
                self.obs[0, 4] = xp
                self.legal.fill(False)
                if phase in (DRAFT, BATTLE, CAMP):
                    self.legal[0, 0] = True

            def __enter__(self):
                return self

            def __exit__(self, *_):
                pass

            def observe(self):
                return self.obs, self.legal

            def reset(self, seeds):
                self._idx = 0
                self._apply_obs(self._initial)
                return self.obs, self.legal

            def step(self, actions):
                assert list(actions) == [0]
                row, reward, term, trunc = self._transitions[self._idx]
                self._idx += 1
                self._apply_obs(row)
                res = np.array([[reward, term, trunc, 0]], dtype=np.int32)
                return self.obs, self.legal, res

        return MockBatch

    @staticmethod
    def _make_policy_and_runner():
        class ConstantValuePolicy:
            def eval(self):
                pass

            def __call__(self, obs, legal):
                logits = torch.zeros_like(legal, dtype=torch.float32).masked_fill(~legal, -torch.inf)
                # Distinctive non-zero value per phase so bootstrap vs 0.0 is unmistakable.
                vals = (obs[:, 0].float() + 1.0) * 0.25
                return logits, vals

        class ConstantValueRunner:
            device = torch.device("cpu")

            def __init__(self):
                self._buf_obs = None
                self._buf_legal = None

            def ensure_rollout_buf(self, needed: int):
                if self._buf_obs is None or self._buf_obs.shape[0] < needed:
                    cap = max(needed, 16)
                    self._buf_obs = torch.empty((cap, 448), dtype=torch.int16)
                    self._buf_legal = torch.empty((cap, 592), dtype=torch.bool)
                return self._buf_obs, self._buf_legal

            def _vals(self, obs_np):
                return ((obs_np[:, 0].astype(np.float32) + 1.0) * 0.25)

            def sample_all(self, obs_np, legal_np, active_np, active_slots=None):
                count = obs_np.shape[0]
                actions = np.full(count, -1, dtype=np.int32)
                lps = np.zeros(count, dtype=np.float32)
                vals = self._vals(obs_np)
                for slot in np.flatnonzero(active_np):
                    actions[slot] = int(np.flatnonzero(legal_np[slot])[0])
                return (
                    actions,
                    lps,
                    vals,
                    torch.as_tensor(obs_np, dtype=torch.int16),
                    torch.as_tensor(legal_np, dtype=torch.bool),
                    False,
                )

            def value_batch(self, obs_np, legal_np):
                return self._vals(obs_np)

        return ConstantValuePolicy(), ConstantValueRunner()

    def _run_both(self, env_cls, args):
        policy, runner = self._make_policy_and_runner()
        with patch.object(ppo, "Batch", return_value=env_cls()):
            segs_slow, stats_slow = ppo.collect(policy, [101], args)
        segs_fast, stats_fast, _, _ = ppo.collect_fast(runner, env_cls(), [101], args)
        self.assertEqual(stats_fast, stats_slow)
        self.assertEqual(len(segs_fast), len(segs_slow))
        for sf, ss in zip(segs_fast, segs_slow):
            self.assertEqual(sf.boundary, ss.boundary)
            self.assertEqual(sf.bootstrap, ss.bootstrap)
            np.testing.assert_array_equal(sf.actions, np.asarray(ss.actions, dtype=np.int32))
            np.testing.assert_allclose(sf.rewards, np.asarray(ss.rewards, dtype=np.float32), atol=1e-6)
            af, rf = sf.targets()
            as_, rs_ = ss.targets()
            np.testing.assert_allclose(af, as_, equal_nan=True, atol=1e-6)
            np.testing.assert_allclose(rf, rs_, equal_nan=True, atol=1e-6)
        return segs_slow, stats_slow

    def test_battle_timeout_as_defeat_and_parity(self):
        # DRAFT -> BATTLE -> BATTLE -> BATTLE (hits max_battle_actions=2 on 2nd battle step).
        env_cls = self._make_mock_env(
            (DRAFT, 0, 0, 0),
            [
                ((BATTLE, 0, 0, 0), 0, 0, 0),
                ((BATTLE, 0, 0, 0), 0, 0, 0),
                ((BATTLE, 0, 0, 0), 0, 0, 0),
            ],
        )
        args_defeat = SimpleNamespace(
            device="cpu", workers=1, segment_steps=64, max_decisions=20,
            max_battle_actions=2, clear_reward=0.1,
            battle_timeout_as_defeat=True, battle_timeout_penalty=-1.0,
            xp_reward_scale=0.0, xp_reward_cap=100.0,
        )
        segs, stats = self._run_both(env_cls, args_defeat)
        self.assertEqual(len(segs), 1)
        seg = segs[0]
        self.assertEqual(seg.boundary, "terminal")
        self.assertEqual(seg.bootstrap, 0.0)
        self.assertEqual(stats["battle_timeouts"], 1)
        self.assertEqual(stats["truncated"], 1)
        self.assertEqual(stats["wins"], 0)
        self.assertEqual(stats["steps"], 3)
        np.testing.assert_allclose(seg.rewards, [0.0, 0.0, -1.0])
        adv, ret = seg.targets()
        # Because boundary=="terminal" & bootstrap==0.0, DRAFT decision is included (0 excluded rows)
        # and receives the exact -1.0 terminal return!
        self.assertEqual(int((~np.isfinite(adv)).sum()), 0)
        self.assertAlmostEqual(float(ret[0]), -1.0, places=6)

        # With battle_timeout_as_defeat=False, preserves legacy truncation behavior.
        args_legacy = SimpleNamespace(**{**vars(args_defeat), "battle_timeout_as_defeat": False})
        segs_leg, stats_leg = self._run_both(env_cls, args_legacy)
        seg_leg = segs_leg[0]
        self.assertEqual(seg_leg.boundary, "truncated")
        self.assertAlmostEqual(seg_leg.bootstrap, (BATTLE + 1.0) * 0.25, places=6)
        self.assertEqual(stats_leg["battle_timeouts"], 1)
        self.assertEqual(stats_leg["truncated"], 1)
        np.testing.assert_allclose(seg_leg.rewards, [0.0, 0.0, 0.0])
        adv_leg, _ = seg_leg.targets()
        self.assertTrue(np.isnan(adv_leg[0]))
        self.assertEqual(int((~np.isfinite(adv_leg)).sum()), 1)

    def test_decision_truncated_still_bootstraps_when_battle_timeout_as_defeat_enabled(self):
        # DRAFT -> BATTLE -> BATTLE -> BATTLE; hits max_decisions=3 while max_battle_actions=10.
        env_cls = self._make_mock_env(
            (DRAFT, 0, 0, 0),
            [
                ((BATTLE, 0, 0, 0), 0, 0, 0),
                ((BATTLE, 0, 0, 0), 0, 0, 0),
                ((BATTLE, 0, 0, 0), 0, 0, 0),
            ],
        )
        args = SimpleNamespace(
            device="cpu", workers=1, segment_steps=64, max_decisions=3,
            max_battle_actions=10, clear_reward=0.1,
            battle_timeout_as_defeat=True, battle_timeout_penalty=-1.0,
            xp_reward_scale=0.0, xp_reward_cap=100.0,
        )
        segs, stats = self._run_both(env_cls, args)
        self.assertEqual(len(segs), 1)
        seg = segs[0]
        self.assertEqual(seg.boundary, "truncated")
        self.assertAlmostEqual(seg.bootstrap, (BATTLE + 1.0) * 0.25, places=6)
        self.assertEqual(stats["truncated"], 1)
        self.assertEqual(stats["battle_timeouts"], 0)
        np.testing.assert_allclose(seg.rewards, [0.0, 0.0, 0.0])

    def test_xp_reward_scale_and_cap_parity(self):
        # DRAFT(xp=0) -> BATTLE(r0e0,xp=0) -> BATTLE(r0e0,xp=0) -> CAMP(r0e0,xp=60)
        # -> BATTLE(r0e1,xp=60) -> CAMP(r0e1,xp=210) -> BATTLE(r0e2,xp=210) -> DEFEAT(r0e2,xp=210)
        env_cls = self._make_mock_env(
            (DRAFT, 0, 0, 0),
            [
                ((BATTLE, 0, 0, 0), 0, 0, 0),    # draft -> battle: non-clear (0.0)
                ((BATTLE, 0, 0, 0), 0, 0, 0),    # ongoing battle: non-clear (0.0)
                ((CAMP, 0, 0, 60), 0, 0, 0),     # clear #1: delta_xp=60 (< cap=100)
                ((BATTLE, 0, 1, 60), 0, 0, 0),   # camp -> battle: non-clear (0.0)
                ((CAMP, 0, 1, 210), 0, 0, 0),    # clear #2: delta_xp=150 (capped to 100)
                ((BATTLE, 0, 2, 210), 0, 0, 0),  # camp -> battle: non-clear (0.0)
                ((DEFEAT, 0, 2, 210), -1, 1, 0), # defeat: no xp bonus (-1.0)
            ],
        )
        scale = 0.0005
        cap = 100.0
        args = SimpleNamespace(
            device="cpu", workers=1, segment_steps=64, max_decisions=50,
            max_battle_actions=32, clear_reward=0.1,
            battle_timeout_as_defeat=True, battle_timeout_penalty=-1.0,
            xp_reward_scale=scale, xp_reward_cap=cap,
        )
        segs, stats = self._run_both(env_cls, args)
        self.assertEqual(len(segs), 1)
        expected_rewards = [
            0.0,
            0.0,
            0.1 + scale * 60.0,
            0.0,
            0.1 + scale * 100.0,
            0.0,
            -1.0,
        ]
        np.testing.assert_allclose(segs[0].rewards, expected_rewards, atol=1e-6)
        self.assertAlmostEqual(stats["xp_reward_sum"], scale * (60.0 + 100.0), places=9)
        self.assertEqual(stats["clears"], 2)
        self.assertEqual(stats["battle_timeouts"], 0)


if __name__ == "__main__":
    unittest.main()
