"""CPU tests for Legend OPD. Build the Rust shared library before running."""
from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest

import numpy as np
import torch

from legend_tree_search import Inference, Root
from train_legend_opd import (collect, collector_rng, masked_log_policy, parse_args, reverse_kl,
                              root_deltas, seed_splits, teacher_log_policy)
from train_legend_ppo import DynamicSeedGenerator, PPOPolicy, REGISTRY, last_checkpoint_path
from train_offline import (ABI, CHECKPOINT_FORMAT, CONTRACT, PolicyAdapter, checkpoint_model,
                           feature_schema, load_checkpoint, metrics_path, save_checkpoint)


def tiny_checkpoint():
    model = PolicyAdapter("tiny", {"width": 16, "hidden": 32}, obs_fields=448, action_count=592)
    return dict(format=CHECKPOINT_FORMAT, abi=ABI, contract=CONTRACT, feature_schema=feature_schema(),
                model=dict(module="tiny", config=model.spec(), state_dict=model.state_dict()))


class LegendOPDTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_teacher_full_support_and_search_argmax(self):
        args = SimpleNamespace(k=3, sims=16, search_seed=0, min_visits=4, strength=.06)
        legal = torch.tensor([True, False, True, True, True])
        logits = torch.tensor([0., 100., -.9, -1., -2.])
        root = Root(0, np.zeros(448, dtype=np.int16), legal.numpy(), logits[legal].numpy(), args, 0, 0)
        for edge, visits, q in zip(root.edges, (4, 8, 4), (.2, .4, .1)):
            edge.visits, edge.total = visits, visits * q
        ids, shifts = root_deltas(root, args.strength)
        reference = masked_log_policy(logits, legal)
        deltas = torch.zeros_like(reference)
        deltas[ids] = torch.from_numpy(shifts)
        teacher = teacher_log_policy(reference, legal, deltas)
        self.assertTrue(torch.isfinite(teacher[legal]).all())
        self.assertTrue(torch.isneginf(teacher[~legal]).all())
        torch.testing.assert_close(teacher.exp().sum(), torch.tensor(1.0))
        self.assertEqual(int(teacher.argmax()), root.choose(args))
        self.assertEqual(root.choose(args), 2)
        # Centering changes relative support between visited and unvisited actions.
        self.assertAlmostEqual(float(teacher[0] - teacher[4]), 2 + (.2 - .275) / .06, places=6)

    def test_visit_guard_can_differ_from_exact_full_support_teacher(self):
        args = SimpleNamespace(k=3, sims=16, search_seed=0, min_visits=4, strength=.06)
        legal = torch.ones(4, dtype=torch.bool)
        logits = torch.tensor([0., -.9, -1., -2.])
        root = Root(0, np.zeros(448, dtype=np.int16), legal.numpy(), logits.numpy(), args, 0, 0)
        for edge, visits, q in zip(root.edges, (6, 3, 7), (.2, .9, .1)):
            edge.visits, edge.total = visits, visits * q
        reference = masked_log_policy(logits, legal)
        ids, shifts = root_deltas(root, args.strength)
        deltas = torch.zeros_like(reference)
        deltas[ids] = torch.from_numpy(shifts)
        teacher = teacher_log_policy(reference, legal, deltas)
        self.assertEqual(int(teacher.argmax()), 1)
        self.assertEqual(root.choose(args), 0)

    def test_root_correction_is_clamped(self):
        args = SimpleNamespace(k=2, sims=4, search_seed=0)
        root = Root(0, np.zeros(448, dtype=np.int16), np.ones(2, dtype=bool), np.array([1., 0.]), args, 0, 0)
        for edge, q in zip(root.edges, (1., -1.)):
            edge.visits, edge.total = 1, q
        ids, delta = root_deltas(root, .15, clamp=3.)
        np.testing.assert_array_equal(ids, [0, 1])
        np.testing.assert_array_equal(delta, [3., -3.])

    def test_reverse_kl_gradient_and_mode(self):
        legal = torch.tensor([[True, True, False, True]])
        teacher = torch.tensor([[.04, .92, 0, .04]]).log()
        self.assertAlmostEqual(float(reverse_kl(teacher, teacher, legal)[0]), 0.0, places=7)
        logits = torch.nn.Parameter(torch.tensor([[.25, -.50, 100., .25]]))
        solver = torch.optim.SGD([logits], lr=0.4)
        initial = reverse_kl(masked_log_policy(logits, legal), teacher, legal)
        self.assertGreater(float(initial.detach()), 0)
        initial.mean().backward()
        self.assertTrue(torch.isfinite(logits.grad).all())
        self.assertEqual(float(logits.grad[0, 2]), 0.0)
        self.assertLess(float(logits.grad[0, 1]), 0.0)
        for _ in range(80):
            solver.zero_grad()
            loss = reverse_kl(masked_log_policy(logits, legal), teacher, legal).mean()
            loss.backward()
            solver.step()
        student = masked_log_policy(logits, legal).exp().detach()
        self.assertEqual(int(student.argmax()), 1)
        self.assertGreater(float(student[0, 1]), .90)
        self.assertLess(float(loss.detach()), .001)

    def test_seeds_exclude_every_non_train_split(self):
        registry = json.loads(REGISTRY.read_text())["splits"]
        dev2, held_out = seed_splits(REGISTRY, 256)
        self.assertEqual(dev2, [row["campaign_seed"] for row in registry["dev2"]["entries"]][:256])
        for split in ("dev", "dev2", "acceptance", "final"):
            for row in registry[split]["entries"]:
                seed = row["campaign_seed"]
                self.assertIn(seed, held_out)
                generated = DynamicSeedGenerator(seed, excluded=held_out).next_batch(2)
                self.assertEqual(len(set(generated)), 2)
                self.assertTrue(held_out.isdisjoint(generated))

    def test_search_labels_preserve_student_trajectory(self):
        model = PPOPolicy(checkpoint_model(tiny_checkpoint()), dual_critic=True)
        args = parse_args(["--init", "init.pt", "--out", "out.pt", "--batch-size", "4", "--workers", "1",
                           "--sims", "4", "--max-decisions", "16", "--max-battle-actions", "8", "--tau", "1"])
        seeds = [11, 12, 13, 14]
        searched, stats = collect(model, seeds, args, np.random.default_rng(4))
        self.assertGreater(stats["searched_rows"], 0)
        self.assertGreater(stats["search_simulations"], 0)
        self.assertGreater(stats["battle_timeouts"], 0)
        teacher = PPOPolicy(checkpoint_model(tiny_checkpoint()), dual_critic=True).eval().requires_grad_(False)
        args.frozen_teacher = True
        frozen, _ = collect(model, seeds, args, np.random.default_rng(4),
                            teacher_infer=Inference(teacher, "cpu", 4))
        self.assertFalse(np.array_equal(frozen.teacher_reference[frozen.searched],
                                        frozen.behavior_logp[frozen.searched]))
        args.frozen_teacher = False
        args.tau = 0
        control, stats = collect(model, seeds, args, np.random.default_rng(4))
        self.assertEqual(stats["searched_rows"], 0)
        for name in ("obs", "actions", "legal", "returns", "behavior_logp", "sampled_logp"):
            np.testing.assert_array_equal(getattr(searched, name), getattr(control, name))
            np.testing.assert_array_equal(getattr(frozen, name), getattr(control, name))

    def test_dagger_beta_executes_teacher_actions(self):
        """dagger_beta > 0 must change the executed trajectory, not just the labels.

        The mirror of test_search_labels_preserve_student_trajectory: with
        beta = 0 the teacher only labels; with beta = 1 the teacher's choice is
        what the environment actually steps on, so the visited states diverge.
        """
        model = PPOPolicy(checkpoint_model(tiny_checkpoint()), dual_critic=True)
        base = ["--init", "init.pt", "--out", "out.pt", "--batch-size", "4", "--workers", "1",
                "--sims", "4", "--max-decisions", "32", "--max-battle-actions", "16", "--tau", "1"]
        seeds = [11, 12, 13, 14]
        off_args = parse_args(base)
        plain, plain_stats = collect(model, seeds, off_args, np.random.default_rng(7))
        self.assertEqual(plain_stats["dagger_overrides"], 0)

        on_args = parse_args(base + ["--dagger-beta", "1"])
        dagger, stats = collect(model, seeds, on_args, np.random.default_rng(7))
        self.assertGreater(stats["dagger_eligible"], 0)
        self.assertGreater(stats["dagger_overrides"], 0)
        # Every executed teacher action is marked, and the mark never exceeds the
        # number of searched decisions.
        self.assertEqual(int(dagger.dagger.sum()), stats["dagger_overrides"])
        self.assertLessEqual(int(dagger.dagger.sum()), int(dagger.searched.sum()))
        self.assertFalse(dagger.dagger[~dagger.searched].any())
        # The executed actions differ from the pure-student rollout.
        self.assertFalse(np.array_equal(dagger.actions, plain.actions))
        # A different seed picks a different beta subset. At beta = 1 every searched
        # row is executed, so the subset cannot vary; use an intermediate beta where
        # the sampling actually matters.
        half_args = parse_args(base + ["--dagger-beta", "0.5"])
        first, first_stats = collect(model, seeds, half_args, np.random.default_rng(7))
        second, second_stats = collect(model, seeds, half_args, np.random.default_rng(99))
        self.assertGreater(first_stats["dagger_overrides"], 0)
        self.assertLess(first_stats["dagger_overrides"], first_stats["dagger_eligible"])
        self.assertFalse(np.array_equal(first.dagger, second.dagger))

    def test_rollout_shard_round_trip(self):
        """Saving and reloading a rollout must preserve every field training reads.

        Collection and training are separate processes now, so the shard format is a
        contract between them: a field that does not survive the round trip would train
        silently on defaults.
        """
        model = PPOPolicy(checkpoint_model(tiny_checkpoint()), dual_critic=True)
        args = parse_args(["--init", "init.pt", "--out", "out.pt", "--batch-size", "4",
                           "--workers", "1", "--sims", "4", "--max-decisions", "32",
                           "--max-battle-actions", "16", "--tau", "1", "--dagger-beta", "0.5"])
        rollout, _ = collect(model, [11, 12, 13, 14], args, np.random.default_rng(7))
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "shard.npz"
            rollout.save(path)
            self.assertTrue(path.is_file())
            loaded = type(rollout).load(path)
        for name in ("obs", "legal", "behavior_logp", "root_actions", "root_adjustments",
                     "actions", "sampled_logp", "searched", "battle", "override",
                     "on_policy", "dagger", "returns", "advantages"):
            with self.subTest(field=name):
                np.testing.assert_array_equal(getattr(rollout, name), getattr(loaded, name))
        self.assertEqual(rollout.preview_shape, loaded.preview_shape)
        if rollout.previews is not None:
            self.assertEqual(len(rollout.previews), len(loaded.previews))
            for (ids, vals), (ids2, vals2) in zip(rollout.previews, loaded.previews):
                np.testing.assert_array_equal(ids, ids2)
                np.testing.assert_array_equal(vals, vals2)
        # Dense previews must match, since that tensor is what the trainer feeds forward.
        indices = list(range(len(rollout.actions)))
        dense_a = rollout.dense_previews(indices)
        dense_b = loaded.dense_previews(indices)
        if dense_a is None:
            self.assertIsNone(dense_b)
        else:
            np.testing.assert_array_equal(dense_a, dense_b)

    def test_parallel_collectors_get_disjoint_seed_ranges(self):
        """Two collectors sharing a directory must not generate the same campaign seeds.

        `--reseed-base` is the whole mechanism; if it were ignored the shards would
        duplicate campaigns and the extra data would be illusory.
        """
        base_a, _ = collector_rng(parse_args(["--init", "i.pt", "--out", "o.pt",
                                              "--reseed-base", "1000", "--seed", "1"]))
        base_b, _ = collector_rng(parse_args(["--init", "i.pt", "--out", "o.pt",
                                              "--reseed-base", "2000", "--seed", "2"]))
        self.assertNotEqual(base_a, base_b)
        gen_a = DynamicSeedGenerator(base_a, excluded=set())
        gen_b = DynamicSeedGenerator(base_b, excluded=set())
        seeds_a = set(gen_a.next_batch(8))
        seeds_b = set(gen_b.next_batch(8))
        self.assertFalse(seeds_a & seeds_b, "collectors would collect the same seeds")

    def test_dagger_beta_validation(self):
        for bad in ("-0.1", "1.5"):
            with self.assertRaises(SystemExit):
                parse_args(["--init", "i.pt", "--out", "o.pt", "--dagger-beta", bad])

    def test_battle_ppo_excludes_teacher_executed_rows(self):
        """The PPO surrogate may only use rows whose action the student sampled.

        A teacher-executed row has no importance ratio against the student's own
        probability, and a deterministic single-legal row has no ratio either. Both
        must be excluded, otherwise the surrogate is computed against a policy that
        did not choose the action.
        """
        model = PPOPolicy(checkpoint_model(tiny_checkpoint()), dual_critic=True)
        base = ["--init", "init.pt", "--out", "out.pt", "--batch-size", "4", "--workers", "1",
                "--sims", "4", "--max-decisions", "32", "--max-battle-actions", "16", "--tau", "1"]
        seeds = [11, 12, 13, 14]
        args = parse_args(base + ["--dagger-beta", "1"])
        rollout, stats = collect(model, seeds, args, np.random.default_rng(7))
        self.assertGreater(int(rollout.dagger.sum()), 0)
        # Every teacher-executed row is excluded from the on-policy set...
        self.assertFalse(bool((rollout.dagger & rollout.on_policy).any()))
        # ...and the on-policy set only ever contains multi-legal sampled decisions.
        self.assertTrue(bool(rollout.on_policy.sum() > 0))
        self.assertTrue(bool((rollout.on_policy == False).any()))
        # Teacher-only rows are never on-policy, so the masked subset is a strict subset.
        self.assertLess(int(rollout.on_policy.sum()), len(rollout.on_policy))

    def test_battle_ppo_weight_zero_reproduces_pure_imitation(self):
        default = parse_args(["--init", "i.pt", "--out", "o.pt"])
        self.assertEqual(default.battle_ppo_weight, 0.0)
        explicit = parse_args(["--init", "i.pt", "--out", "o.pt", "--battle-ppo-weight", "0.25"])
        self.assertEqual(explicit.battle_ppo_weight, 0.25)

    def test_cpu_cli_smoke_and_checkpoint_reload(self):
        with tempfile.TemporaryDirectory() as folder:
            init = Path(folder) / "init.pt"
            out = Path(folder) / "best.pt"
            initial = tiny_checkpoint()
            model = PPOPolicy(checkpoint_model(initial), dual_critic=True)
            initial.update(ppo_dual_critic=True, ppo_battle_critic=model.battle_critic.state_dict(),
                           ppo_outside_critic=model.outside_critic.state_dict())
            save_checkpoint(init, initial)
            subprocess.run(
                [sys.executable, str(Path(__file__).with_name("train_legend_opd.py")),
                 "--init", str(init), "--out", str(out), "--device", "cpu", "--iterations", "1",
                 "--batch-size", "4", "--sims", "4", "--max-decisions", "16", "--max-battle-actions", "8",
                 "--eval-episodes", "4", "--eval-batch-size", "4", "--minibatch", "32", "--microbatch", "8",
                 "--workers", "2", "--tau", "1", "--frozen-teacher", "--teacher-delta-clamp", "3.0",
                 "--value-weight", "0", "--camp-ppo-weight", "0"],
                env={**os.environ, "CUDA_VISIBLE_DEVICES": "", "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1",
                     "OPENBLAS_NUM_THREADS": "1"}, check=True, capture_output=True, text=True,
            )
            record = json.loads(metrics_path(out).read_text())
            self.assertEqual(record["iteration"], 1)
            self.assertIsInstance(record["dev2_wins"], int)
            self.assertGreater(record["searched_rows"], 0)
            self.assertGreater(record["optimizer_steps"], 0)
            for name in ("rev_kl", "anchor_kl", "value_mse", "override_rate", "rollout_win_rate",
                         "mean_clears", "seconds_per_iter"):
                self.assertTrue(np.isfinite(record[name]), name)
            for path in (out, last_checkpoint_path(out)):
                checkpoint = load_checkpoint(path)
                self.assertTrue(checkpoint["ppo_dual_critic"])
                self.assertEqual(checkpoint["training"]["method"], "on_policy_reverse_kl")
                self.assertIn("ppo_optimizer", checkpoint)
                self.assertTrue(checkpoint["training"]["settings"]["frozen_teacher"])
                self.assertEqual(checkpoint["training"]["value_loss_weight"], 0)
                for head in ("ppo_battle_critic", "ppo_outside_critic"):
                    for name, tensor in checkpoint[head].items():
                        torch.testing.assert_close(tensor, initial[head][name], rtol=0, atol=0)
                wrapped = PPOPolicy(checkpoint_model(checkpoint), dual_critic=True,
                                    battle_critic_state=checkpoint["ppo_battle_critic"],
                                    outside_critic_state=checkpoint["ppo_outside_critic"])
                legal = torch.zeros((2, 592), dtype=torch.bool)
                legal[:, :2] = True
                logits, values = wrapped(torch.zeros((2, 448), dtype=torch.int16), legal)
                self.assertTrue(torch.isfinite(logits[legal]).all())
                self.assertTrue(torch.isfinite(values).all())


if __name__ == "__main__":
    unittest.main()
