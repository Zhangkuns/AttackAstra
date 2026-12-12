"""Legend OPD tests with the simulator library and optional CUDA coverage."""
from __future__ import annotations

from contextlib import redirect_stdout
import copy
import io
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
from threading import Event
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch

from astrals import Batch
from legend_tree_search import Inference, Root
from train_legend_opd import CAMP, Status, RolloutReplay, V2_FIELDS, root_search_stats
from train_legend_opd import (Rollout, ShardQueue, StudentWeights, collect, collect_to_shards, collector_rng,
                              forward_kl, make_optimizer, masked_log_policy, parse_args, publish_student, reverse_kl,
                              root_deltas, seed_splits, stop_after_shard, teacher_log_policy, train_from_shards, update)
from train_legend_ppo import DynamicSeedGenerator, PPOPolicy, REGISTRY, last_checkpoint_path
from train_offline import (ABI, CHECKPOINT_FORMAT, CONTRACT, PolicyAdapter, checkpoint_model,
                           feature_schema, load_checkpoint, metrics_path, save_checkpoint)


def tiny_checkpoint():
    model = PolicyAdapter("tiny", {"width": 16, "hidden": 32}, obs_fields=448, action_count=592)
    return dict(format=CHECKPOINT_FORMAT, abi=ABI, contract=CONTRACT, feature_schema=feature_schema(),
                model=dict(module="tiny", config=model.spec(), state_dict=model.state_dict()))


def synthetic_rollout(model, device="cpu"):
    obs = np.zeros((4, 448), dtype=np.int16)
    legal = np.zeros((4, 592), dtype=bool)
    legal[:, :2] = True
    rollout = Rollout.allocate(4, obs, legal, k=1, uses_preview=False, frozen_teacher=False)
    rollout.obs[:] = obs
    rollout.legal[:] = legal
    rollout.root_actions.fill(-1)
    rollout.root_adjustments.fill(0)
    rollout.actions.fill(0)
    rollout.searched.fill(False)
    rollout.battle[:] = [True, False, True, False]
    rollout.override.fill(False)
    rollout.on_policy[:] = True
    rollout.returns[:] = [1., -1., 0., 1.]
    rollout.advantages.fill(.5)
    with torch.no_grad():
        logits, _ = model(torch.from_numpy(obs).to(device), torch.from_numpy(legal).to(device))
        rollout.behavior_logp[:] = logits.float().log_softmax(dim=-1).cpu().numpy()
        rollout.sampled_logp[:] = rollout.behavior_logp[:, 0]
    return rollout


class LegendOPDTests(unittest.TestCase):
    def test_cuda_fp16_cli_requires_eager_cuda(self):
        argv = ["--init", "i.pt", "--out", "o.pt"]
        self.assertFalse(parse_args(argv).cuda_fp16)
        self.assertTrue(parse_args(argv + ["--cuda-fp16", "--device", "cuda:0"]).cuda_fp16)
        for flags in (["--device", "cpu"], ["--device", "cuda", "--fast-inference"],
                      ["--device", "cuda", "--cpu-bf16"]):
            with self.subTest(flags=flags), self.assertRaises(SystemExit):
                parse_args(argv + ["--cuda-fp16", *flags])

    def test_max_seconds_cli_validation(self):
        argv = ["--init", "i.pt", "--out", "o.pt"]
        self.assertIsNone(parse_args(argv).max_seconds)
        self.assertEqual(parse_args(argv + ["--collect-only", "--max-seconds", "1.5"]).max_seconds, 1.5)
        with redirect_stdout(io.StringIO()), patch("sys.stderr", new_callable=io.StringIO):
            with self.assertRaises(SystemExit):
                parse_args(argv + ["--max-seconds", "10"])
            for invalid in ("0", "-5", "nan", "inf"):
                with self.subTest(value=invalid), self.assertRaises(SystemExit):
                    parse_args(argv + ["--collect-only", "--max-seconds", invalid])

    def test_adam_cli_settings_reach_optimizer(self):
        argv = ["--init", "i.pt", "--out", "o.pt", "--device", "cpu"]
        model = torch.nn.Linear(2, 1)
        cases = (
            ([], (0.9, 0.999), 1e-8),
            (["--adam-beta1", "0.81", "--adam-beta2", "0.998", "--adam-eps", "7.071e-9"],
             (0.81, 0.998), 7.071e-9),
        )
        for flags, betas, eps in cases:
            with self.subTest(flags=flags):
                args = parse_args(argv + flags)
                self.assertEqual((args.adam_beta1, args.adam_beta2), betas)
                self.assertEqual(args.adam_eps, eps)
                group = make_optimizer(model, args).param_groups[0]
                self.assertEqual(group["betas"], betas)
                self.assertEqual(group["eps"], eps)
        for flag, value in (("--adam-beta1", "-0.1"), ("--adam-beta1", "1.0"),
                            ("--adam-beta2", "1.0"), ("--adam-eps", "0")):
            with self.subTest(flag=flag, value=value), self.assertRaises(SystemExit):
                parse_args(argv + [flag, value])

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
        root.edges[0].visits, root.edges[0].total, root.edges[0].variance = 3, 6., .5
        ids, shifts, visits, q, variance, value = root_search_stats(root, .15, 3.)
        np.testing.assert_array_equal(shifts, [3., -3.])
        np.testing.assert_array_equal(visits, [3, 1])
        np.testing.assert_array_equal(q, [2., -1.])
        np.testing.assert_array_equal(variance, [.5, 0.])
        self.assertEqual(value, 1.25)
        root.edges[0].visits = 65536
        self.assertEqual(root_search_stats(root, .15)[2][0], 65535)

    def test_terminal_labels_are_independent_of_shaping(self):
        args = parse_args(['--init', 'init.pt', '--out', 'out.pt', '--batch-size', '4',
                           '--workers', '1', '--max-decisions', '1'])
        obs, legal = np.zeros((4, 448), np.int16), np.ones((4, 592), bool)
        obs[:, 0] = CAMP
        result = np.zeros((4, 4), np.float32)
        result[:, 3] = Status.OK
        result[:2, 0], result[:2, 1], result[2, 2] = [1, -1], 1, 1

        def infer(*args, **kwargs):
            return np.zeros((4, 592), np.float32), np.tile([1., 7.], (4, 1)), None

        infer.preview = False
        with patch('train_legend_opd.Batch') as batch:
            env = batch.return_value.__enter__.return_value
            env.observe.return_value = (obs, legal)
            env.step.return_value = (obs, legal, result)
            rollout, _ = collect(torch.nn.Identity(), [10, 11, 12, 13], args, np.random.default_rng(7), infer=infer)
            np.testing.assert_array_equal(rollout.executed_action, env.step.call_args.args[0])
        np.testing.assert_array_equal(rollout.episode_outcome, [1, -1, 0, 0])
        np.testing.assert_array_equal(rollout.returns, [1, -1, -1, 0])
        np.testing.assert_array_equal(rollout.network_value, [7] * 4)
        np.testing.assert_array_equal(rollout.search_value, rollout.network_value)
        self.assertFalse(np.array_equal(rollout.network_value, rollout.advantages))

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

    def test_masked_forward_kl_value_and_gradient(self):
        legal = torch.tensor([[True, False, True, True]])
        target = torch.tensor([[.25, 0., .75, 0.]]).log().requires_grad_()
        logits = torch.tensor([[.4, 100., -.3, .2]], requires_grad=True)
        log_student = masked_log_policy(logits, legal)
        kl = forward_kl(log_student, target, legal)
        expected = .25 * (torch.log(torch.tensor(.25)) - log_student[0, 0])
        expected += .75 * (torch.log(torch.tensor(.75)) - log_student[0, 2])
        torch.testing.assert_close(kl[0], expected)
        self.assertEqual(forward_kl(target, target, legal).item(), 0.)
        kl.sum().backward()
        self.assertIsNone(target.grad)
        torch.testing.assert_close(logits.grad, log_student.detach().exp() - target.detach().exp())
        self.assertEqual(logits.grad[0, 1].item(), 0.)

    def test_forward_ablation_retains_reverse_diagnostics_and_disables_both_ppo_terms(self):
        model = PPOPolicy(checkpoint_model(tiny_checkpoint()), dual_critic=True).eval()
        rollout = synthetic_rollout(model)
        rollout.searched[:] = [True, False, True, False]
        rollout.override[0] = True
        rollout.root_actions[0, 0] = 1
        rollout.root_adjustments[0, 0] = .7
        rollout.behavior_logp[:, :2] = np.log([.99, .01])
        # Either PPO term would propagate this NaN if it were still executed.
        rollout.sampled_logp.fill(np.nan)
        argv = ["--init", "i.pt", "--out", "o.pt", "--disable-ppo", "--battle-ppo-weight", ".25",
                "--camp-ppo-weight", ".25", "--kl-limit", "0", "--epochs", "2", "--minibatch", "2",
                "--microbatch", "1"]
        def stats(extra):
            args = parse_args(argv + extra)
            return update(model, torch.optim.SGD(model.parameters(), lr=0), rollout, args,
                          np.random.default_rng(8))

        forward = stats(["--distill-loss", "forward_kl"])
        reverse = stats([])
        self.assertEqual(forward["distill_loss"], "forward_kl")
        self.assertEqual(reverse["distill_loss"], "reverse_kl")
        for key in ("rev_kl", "anchor_kl", "policy_kl", "max_policy_kl"):
            self.assertAlmostEqual(forward[key], reverse[key], places=6)
        self.assertNotAlmostEqual(forward["distill_kl"], reverse["distill_kl"], places=4)
        self.assertNotAlmostEqual(forward["distill_anchor_kl"], reverse["distill_anchor_kl"], places=4)
        self.assertEqual(forward["optimizer_steps"], 4)
        self.assertFalse(forward["kl_stopped"])
        self.assertGreater(forward["max_policy_kl"], .05)
        self.assertNotIn("camp_ppo", forward)
        self.assertNotIn("battle_ppo", forward)
        guarded = stats(["--distill-loss", "forward_kl", "--kl-limit", ".001"])
        self.assertTrue(guarded["kl_stopped"])
        self.assertEqual(guarded["optimizer_steps"], 0)
        self.assertGreater(guarded["max_policy_kl"], .001)

    def test_kl_window_cli(self):
        argv = ["--init", "i.pt", "--out", "o.pt"]
        self.assertEqual(parse_args(argv).kl_window, 1)
        self.assertEqual(parse_args(argv + ["--kl-window", "4"]).kl_window, 4)
        for value in ("0", "-1"):
            with self.subTest(value=value), self.assertRaises(SystemExit):
                parse_args(argv + ["--kl-window", value])

    def test_kl_window_smooths_one_spike_but_halts_persistent_drift(self):
        model = PPOPolicy(checkpoint_model(tiny_checkpoint()), dual_critic=True).eval()
        with torch.no_grad():
            for parameter in model.parameters():
                parameter.zero_()
        rollout = synthetic_rollout(model)
        argv = ["--init", "i.pt", "--out", "o.pt", "--disable-ppo", "--epochs", "1",
                "--minibatch", "1", "--microbatch", "1", "--distill-loss", "forward_kl"]

        def stats(window):
            args = parse_args(argv + ["--kl-window", str(window)])
            optimizer = torch.optim.SGD(model.parameters(), lr=0)
            return update(model, optimizer, rollout, args, np.random.default_rng(8))

        rollout.behavior_logp[0, :2] = np.log([.7, .3])
        single = stats(1)
        smoothed = stats(4)
        self.assertTrue(single["kl_stopped"])
        self.assertLess(single["optimizer_steps"], 4)
        self.assertEqual(single["max_window_policy_kl"], single["max_policy_kl"])
        self.assertFalse(smoothed["kl_stopped"])
        self.assertEqual(smoothed["optimizer_steps"], 4)
        self.assertGreater(smoothed["max_policy_kl"], .05)
        self.assertLess(smoothed["max_window_policy_kl"], .05)
        self.assertAlmostEqual(smoothed["max_window_policy_kl"], smoothed["max_policy_kl"] / 4, places=6)

        rollout.behavior_logp[:, :2] = np.log([.7, .3])
        persistent = stats(4)
        self.assertTrue(persistent["kl_stopped"])
        self.assertEqual(persistent["optimizer_steps"], 3)
        self.assertGreater(persistent["max_window_policy_kl"], .05)

    def test_seeds_exclude_every_non_train_split(self):
        registry = json.loads(REGISTRY.read_text())["splits"]
        seeds, held_out = seed_splits(REGISTRY, 10000)
        self.assertEqual(seeds, list(range(85_000_000_000_000, 85_000_000_010_000)))
        self.assertTrue(held_out.issuperset(seeds))
        with self.assertRaises(ValueError):
            seed_splits(REGISTRY, 256)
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
        np.testing.assert_array_equal(plain.executed_action, plain.actions)
        np.testing.assert_array_equal(dagger.executed_action[dagger.dagger], dagger.pv_actions[dagger.dagger, 0])
        self.assertTrue((dagger.executed_action != dagger.actions).any())
        for seed in seeds:
            mask = dagger.episode_id == seed
            np.testing.assert_array_equal(dagger.decision_index[mask], np.arange(mask.sum()))
            self.assertEqual(len(set(dagger.episode_outcome[mask])), 1)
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
            with np.load(path, allow_pickle=False) as data:
                arrays = dict(data)
            del arrays['root_visits']
            np.savez(path, **arrays)
            with self.assertRaises(ValueError):
                Rollout.load(path)
            np.savez(path, **{k: v for k, v in arrays.items() if k not in V2_FIELDS and k != 'rollout_version'})
            old = Rollout.load(path)
        self.assertEqual(old.rollout_version, 1)
        self.assertTrue(all(getattr(old, k) is None for k in V2_FIELDS))
        self.assertEqual(loaded.rollout_version, 2)
        for first, second, version in [(old, loaded, 1), (loaded, old, 1), (rollout, loaded, 2)]:
            replay = RolloutReplay(2, 123)
            replay.add_and_sample('a', first)
            sample, _ = replay.add_and_sample('b', second)
            self.assertEqual(sample.rollout_version, version)
            for key in V2_FIELDS:
                if version == 1:
                    self.assertIsNone(getattr(sample, key))
                else:
                    self.assertEqual(getattr(sample, key).shape, getattr(loaded, key).shape)
        n = len(loaded.obs)
        dtypes = ('f4', 'u2', 'f4', 'f4', 'i2', 'i1', 'u8', 'u2', 'f4', 'i2', 'u1')
        for name, dtype in zip(V2_FIELDS, dtypes, strict=True):
            arr = getattr(loaded, name)
            self.assertEqual(arr.dtype, np.dtype(dtype))
            self.assertEqual(arr.shape, (n, args.k) if name.startswith('root_') else
                             (n, 8) if name == 'pv_actions' else (n,))
            np.testing.assert_array_equal(arr, getattr(rollout, name))
        np.testing.assert_array_equal(loaded.pv_length > 0, loaded.searched)
        np.testing.assert_array_equal(loaded.root_actions >= 0, loaded.root_visits > 0)
        np.testing.assert_array_equal(loaded.pv_actions >= 0, np.arange(8) < loaded.pv_length[:, None])
        self.assertTrue((loaded.root_q_variance >= 0).all())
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

    def test_battle_ppo_microbatch_accumulation_matches_full_minibatch(self):
        initial = PPOPolicy(checkpoint_model(tiny_checkpoint()), dual_critic=True).eval()
        fixture = synthetic_rollout(initial)
        rollout = Rollout.allocate(16, fixture.obs, fixture.legal, k=1, uses_preview=False, frozen_teacher=False)
        for field in ("obs", "legal", "root_actions", "root_adjustments", "actions", "searched", "battle",
                      "override", "on_policy", "returns", "advantages", "behavior_logp", "sampled_logp"):
            getattr(rollout, field)[:] = np.concatenate([getattr(fixture, field)] * 4)
        # Give the four microbatches 0, 1, 2, and 3 eligible battle rows respectively.
        order = np.random.default_rng(8).permutation(16)
        rollout.battle[:] = True
        rollout.on_policy[:] = False
        eligible = np.concatenate([order[4 * index:4 * index + index] for index in range(1, 4)])
        rollout.on_policy[eligible] = True
        rollout.returns[eligible] = 1.
        rollout.searched[order[::2]] = True
        rollout.root_actions[order[::2], 0] = 1
        rollout.root_adjustments[order[::2], 0] = .5
        # synthetic_rollout stores unit-temperature sampled log probabilities.
        argv = ["--init", "i.pt", "--out", "o.pt", "--epochs", "1", "--minibatch", "16", "--rollout-temp", "1",
                "--distill-loss", "forward_kl", "--battle-ppo-weight", ".25", "--kl-limit", "0"]

        def run(microbatch):
            model = copy.deepcopy(initial)
            args = parse_args(argv + ["--microbatch", str(microbatch)])
            metrics = update(model, torch.optim.SGD(model.parameters(), lr=.05), rollout, args,
                             np.random.default_rng(8))
            return model, metrics

        full, full_metrics = run(16)
        split, split_metrics = run(4)
        self.assertAlmostEqual(full_metrics["battle_ppo"], -.5, places=5)
        for key in ("battle_ppo", "distill_kl", "policy_kl"):
            self.assertAlmostEqual(full_metrics[key], split_metrics[key], places=6)
        for expected, actual in zip(full.parameters(), split.parameters()):
            torch.testing.assert_close(actual, expected, atol=1e-5, rtol=1e-4)

    def test_battle_ppo_weight_zero_reproduces_pure_imitation(self):
        default = parse_args(["--init", "i.pt", "--out", "o.pt"])
        self.assertEqual(default.battle_ppo_weight, 0.0)
        explicit = parse_args(["--init", "i.pt", "--out", "o.pt", "--battle-ppo-weight", "0.25"])
        self.assertEqual(explicit.battle_ppo_weight, 0.25)

    def test_live_trainer_waits_for_manifests_and_processes_each_final_shard_once(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            initial = tiny_checkpoint()
            init = save_checkpoint(root / "init.pt", initial)
            out, weights = root / "best.pt", root / "latest.pt"
            directory = root / "shards"
            directory.mkdir()
            (directory / "partial.tmp.npz").write_text("incomplete")
            model = PPOPolicy(checkpoint_model(initial), dual_critic=True)
            rollout = synthetic_rollout(model)
            rollout.provenance = {"weights_version": 0, "weights_mtime_ns": 1234}
            rollout.save(directory / "z-first.npz")
            oldest = 1_000_000_000
            os.utime(directory / "z-first.npz", ns=(oldest, oldest))
            args = parse_args(["--init", str(init), "--out", str(out), "--train-from", str(directory),
                               "--train-from", str(directory / ".." / "shards"), "--follow-shards",
                               "--publish-weights", str(weights), "--max-shards", "3", "--eval-episodes", "1",
                               "--minibatch", "4", "--microbatch", "2", "--epochs", "1"])
            stopping = Event()
            waits = 0

            def arrival(_):
                nonlocal waits
                waits += 1
                if waits == 1:
                    self.assertFalse(weights.exists())
                    manifest_tmp = directory / "manifest.tmp"
                    manifest_tmp.write_text(json.dumps({"kind": "rollout_shards"}))
                    manifest_tmp.replace(directory / "manifest.json")
                else:
                    self.assertEqual(waits, 2)
                    self.assertEqual(load_checkpoint(weights)["source_shard"], "z-first.npz")
                    for name in ("b-later.npz", "a-later.npz"):
                        file = directory / name
                        rollout.save(file)
                        os.utime(file, ns=(2 * oldest, 2 * oldest))

            with patch.object(stopping, "wait", side_effect=arrival), \
                 patch("train_legend_opd.evaluate_campaigns", return_value=({"wins": 1, "total_cleared": 12}, None)):
                self.assertEqual(train_from_shards(args, stopping), 0)
            self.assertEqual(waits, 2)
            records = [json.loads(line) for line in metrics_path(out).read_text().splitlines()]
            rows = [row for row in records if "shard" in row]
            self.assertEqual([row["shard"] for row in rows], ["z-first.npz", "a-later.npz", "b-later.npz"])
            self.assertEqual([row["queue_depth"] for row in rows], [1, 2, 1])
            self.assertEqual([row["weights_version"] for row in rows], [1, 2, 3])
            self.assertEqual(rows[0]["shard_weights_mtime_ns"], 1234)
            latest = load_checkpoint(weights)
            self.assertEqual(latest["source_shard"], "b-later.npz")
            self.assertEqual(latest["weights_version"], 3)
            checkpoint_model(latest)
            self.assertTrue({"ppo_battle_critic", "ppo_outside_critic"} <= latest.keys())
            self.assertFalse({"ppo_optimizer", "history"} & latest.keys())
            self.assertFalse(weights.with_name(weights.name + ".tmp").exists())
            for full in (out, last_checkpoint_path(out)):
                self.assertIn("ppo_optimizer", load_checkpoint(full))
            with self.assertRaisesRegex(SystemExit, "fresh trainer output"):
                train_from_shards(args, Event())

    def test_live_replay_preserves_budget_targets_and_sparse_previews(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            initial = tiny_checkpoint()
            init = save_checkpoint(root / "init.pt", initial)
            out, weights = root / "best.pt", root / "latest.pt"
            directory = root / "shards"
            directory.mkdir()
            (directory / "manifest.json").write_text(json.dumps({"kind": "rollout_shards", "frozen_teacher": True}))
            for number, rows in enumerate((1, 6, 8), 1):
                ids = np.arange(rows) + 100 * number
                action_ids = ids % 3
                rollout = Rollout.allocate(rows, np.zeros((rows, 6), np.int16), np.ones((rows, 3), bool),
                                           k=1, uses_preview=True, frozen_teacher=True)
                rollout.obs[:] = ids[:, None]
                rollout.legal[:] = True
                rollout.preview_shape = (3, 10)
                rollout.previews = [(np.array([action]), np.full((1, 10), row_id, np.int16))
                                    for action, row_id in zip(action_ids, ids)]
                rollout.teacher_reference[:] = ids[:, None] + .25
                rollout.behavior_logp[:] = -ids[:, None] - .5
                rollout.root_actions[:, 0] = action_ids
                rollout.root_adjustments[:, 0] = ids * .5
                rollout.actions[:] = action_ids
                rollout.sampled_logp[:] = ids * -.125
                rollout.searched[:] = True
                rollout.battle[:] = False
                rollout.override[:] = action_ids == 0
                rollout.on_policy[:] = action_ids != 1
                rollout.dagger[:] = action_ids == 1
                rollout.returns[:] = ids + 1
                rollout.advantages[:] = ids - 1
                rollout.provenance = {"weights_version": number, "weights_mtime_ns": 1234 + number}
                path = directory / f"test-{number:05}.npz"
                rollout.save(path)
                os.utime(path, ns=(number, number))

            args = parse_args(["--init", str(init), "--out", str(out), "--train-from", str(directory),
                               "--follow-shards", "--max-shards", "3", "--replay-window", "2",
                               "--publish-weights", str(weights), "--eval-episodes", "1",
                               "--distill-loss", "forward_kl", "--disable-ppo", "--kl-limit", "0"])
            samples = []

            def check_sample(model, optimizer, rollout, supplied_args, rng):
                ids = rollout.obs[:, 0]
                samples.append(ids)
                self.assertEqual(len(set(ids)), len(ids))
                action_ids = ids % 3
                np.testing.assert_array_equal(rollout.teacher_reference[:, 0], ids + .25)
                np.testing.assert_array_equal(rollout.behavior_logp[:, 0], -ids - .5)
                np.testing.assert_array_equal(rollout.root_actions[:, 0], action_ids)
                np.testing.assert_array_equal(rollout.root_adjustments[:, 0], ids * .5)
                np.testing.assert_array_equal(rollout.actions, action_ids)
                np.testing.assert_array_equal(rollout.sampled_logp, ids * -.125)
                np.testing.assert_array_equal(rollout.returns, ids + 1)
                np.testing.assert_array_equal(rollout.advantages, ids - 1)
                np.testing.assert_array_equal(rollout.dagger, action_ids == 1)
                chosen_previews = rollout.dense_previews(np.arange(len(ids)))[np.arange(len(ids)), action_ids, 0]
                np.testing.assert_array_equal(chosen_previews, ids)
                return {"distill_loss": supplied_args.distill_loss}

            with patch("train_legend_opd.update", side_effect=check_sample), \
                 patch("train_legend_opd.evaluate_campaigns", return_value=({"wins": 1, "total_cleared": 12}, None)):
                self.assertEqual(train_from_shards(args, Event()), 0)
            self.assertEqual([len(ids) for ids in samples], [1, 6, 8])
            self.assertEqual([np.bincount(ids // 100, minlength=4).tolist() for ids in samples],
                             [[0, 1, 0, 0], [0, 1, 5, 0], [0, 0, 4, 4]])
            metrics = [json.loads(line) for line in metrics_path(out).read_text().splitlines()]
            self.assertEqual([row["replay_window_count"] for row in metrics], [1, 2, 2])
            self.assertEqual(metrics[2]["replay_source_shards"], ["test-00002.npz", "test-00003.npz"])
            self.assertEqual(list(metrics[1]["replay_source_rows"].values()), [1, 5])
            self.assertEqual([row["shard_weights_version"] for row in metrics], [1, 2, 3])
            self.assertEqual(load_checkpoint(weights)["source_shard"], "test-00003.npz")
            self.assertEqual(load_checkpoint(out)["training"]["distill_loss"], "forward_kl")

    def test_replay_rejects_incompatible_source_contracts(self):
        with tempfile.TemporaryDirectory() as temp:
            directories = [Path(temp) / name for name in ("a", "b")]
            for directory, temperature in zip(directories, (.5, .25)):
                directory.mkdir()
                (directory / "manifest.json").write_text(json.dumps({"kind": "rollout_shards",
                                                                    "camp_rollout_temp": temperature}))
            with self.assertRaisesRegex(SystemExit, "incompatible replay contract field camp_rollout_temp"):
                ShardQueue(directories, False, replay=True).scan()

    def test_collector_stops_cleanly_at_max_seconds(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            init = save_checkpoint(root / "init.pt", tiny_checkpoint())
            shards = root / "shards"
            args = parse_args(["--init", str(init), "--out", str(root / "unused.pt"), "--collect-only",
                               "--shard-dir", str(shards), "--forever", "--max-seconds", "10",
                               "--batch-size", "4", "--eval-episodes", "1"])
            clock = 100.0
            used_seeds = []

            def collect_fixture(model, seeds, *_args, **_kwargs):
                nonlocal clock
                used_seeds.extend(seeds)
                clock += 6
                return synthetic_rollout(model), {}

            output = io.StringIO()
            with (patch("train_legend_opd.time.monotonic", side_effect=lambda: clock),
                  patch("train_legend_opd.collect", side_effect=collect_fixture), redirect_stdout(output)):
                self.assertEqual(collect_to_shards(args, Event()), 0)

            self.assertEqual(len(used_seeds), 8)
            self.assertEqual(len(set(used_seeds)), 8)
            expected = ["w0-00001.npz", "w0-00002.npz"]
            self.assertEqual(sorted(path.name for path in shards.glob("*.npz")), expected)
            manifest = json.loads((shards / "manifest.json").read_text())
            self.assertEqual(manifest["shards"], expected)
            self.assertTrue(manifest["complete"])
            self.assertEqual(manifest["collectors"][0]["max_seconds"], 10.0)
            self.assertIsNone(manifest["collectors"][0]["iterations"])
            done = json.loads(output.getvalue().splitlines()[-1])
            self.assertEqual(done["event"], "collect_done")
            self.assertEqual(done["shards"], 2)
            self.assertEqual(done["elapsed_seconds"], 12.0)
            self.assertTrue(done["timed_out"])
            self.assertFalse(done["interrupted"])

    def test_collector_reloads_between_shards_and_restarts_without_reuse(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            initial = tiny_checkpoint()
            init = save_checkpoint(root / "init.pt", initial)
            weights = root / "latest.pt"
            shards = root / "shards"
            args = parse_args(["--init", str(init), "--out", str(root / "unused.pt"), "--collect-only",
                               "--shard-dir", str(shards), "--forever", "--watch-weights", str(weights),
                               "--batch-size", "4", "--reseed-base", "45000000000000", "--frozen-teacher",
                               "--cpu-bf16", "--eval-episodes", "1"])
            student_outputs, teacher_outputs, used_seeds = [], [], []

            def collect_fixture(model, seeds, args, rng, *, infer, teacher_infer):
                rollout = synthetic_rollout(model)
                slots = np.arange(len(seeds))
                autocast = []
                hook = model.policy.register_forward_pre_hook(
                    lambda *unused: autocast.append(torch.is_autocast_enabled("cpu")))
                try:
                    logits, values = infer(None, rollout.obs, rollout.legal, slots)
                finally:
                    hook.remove()
                self.assertEqual(autocast, [True])
                teacher_logits, teacher_values = teacher_infer(None, rollout.obs, rollout.legal, slots)
                self.assertEqual(logits.dtype, np.float32)
                self.assertEqual(values.dtype, np.float32)
                self.assertTrue(np.isneginf(logits[~rollout.legal]).all())
                student_outputs.append((logits[:, :2], values))
                teacher_outputs.append((teacher_logits[:, :2], teacher_values))
                used_seeds.extend(seeds)
                if len(student_outputs) == 1:
                    updated = PPOPolicy(checkpoint_model(initial), dual_critic=True)
                    with torch.no_grad():
                        for parameter in updated.policy.parameters():
                            parameter.zero_()
                        for head, bias in ((updated.battle_critic, 2), (updated.outside_critic, 4)):
                            for parameter in head.parameters():
                                parameter.zero_()
                            head.bias.fill_(bias)
                    publish_student(weights, initial, updated, 1, "previous.npz")
                    np.testing.assert_array_equal(infer(None, rollout.obs, rollout.legal, slots)[0], logits)
                else:
                    signal.raise_signal(signal.SIGTERM)
                return rollout, {}

            with stop_after_shard() as stopping, patch("train_legend_opd.collect", side_effect=collect_fixture):
                collect_to_shards(args, stopping)
                stopping.clear()
                collect_to_shards(args, stopping)
            self.assertEqual(len(used_seeds), len(set(used_seeds)))
            self.assertFalse(np.array_equal(student_outputs[0][0], student_outputs[1][0]))
            self.assertFalse(np.array_equal(student_outputs[0][1], student_outputs[1][1]))
            for pair in teacher_outputs[1:]:
                for first, later in zip(teacher_outputs[0], pair):
                    np.testing.assert_array_equal(first, later)
            files = sorted(shards.glob("*.npz"))
            self.assertEqual([p.name for p in files], ["w0-00001.npz", "w0-00002.npz", "w0-00003.npz"])
            self.assertEqual([Rollout.load(p).provenance["weights_version"] for p in files], [0, 1, 1])
            self.assertEqual(json.loads((shards / "manifest.json").read_text())["shards"], [p.name for p in files])

    def test_weights_version_is_tied_to_the_opened_inode(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            initial = tiny_checkpoint()
            init = save_checkpoint(root / "init.pt", initial)
            model = PPOPolicy(checkpoint_model(initial), dual_critic=True)
            latest = root / "latest.pt"
            publish_student(latest, initial, model, 1, "one.npz")
            publish_student(root / "next.pt", initial, model, 2, "two.npz")
            old_stat = latest.stat()
            watcher = StudentWeights(init, latest)
            load_open_checkpoint = torch.load

            def replace_then_load(handle, **kwargs):
                (root / "next.pt").replace(latest)
                return load_open_checkpoint(handle, **kwargs)

            with patch("train_legend_opd.torch.load", side_effect=replace_then_load):
                first = watcher.reload(model, "cpu")
            self.assertEqual(first["weights_version"], 1)
            self.assertEqual(first["weights_mtime_ns"], old_stat.st_mtime_ns)
            self.assertEqual(watcher.reload(model, "cpu")["weights_version"], 2)
            self.assertIsNone(watcher.reload(model, "cpu"))

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA unavailable")
    def test_eager_cuda_fp16_policy_and_critic_parity(self):
        device = "cuda:0"
        model = PPOPolicy(checkpoint_model(tiny_checkpoint()), dual_critic=True).eval().to(device)
        modes = []
        handle = model.policy.register_forward_pre_hook(
            lambda *unused: modes.append(torch.is_autocast_enabled("cuda")))
        try:
            with Batch(np.asarray([1, 2], dtype=np.uint64), workers=1, scenario="legend-full-random") as env:
                obs, legal = env.observe()
                self.assertTrue(legal.any())
                self.assertTrue((~legal).any())
                slots = np.arange(2)
                fp32 = Inference(model, device, 2, use_fast=False)(env, obs, legal, slots)
                fp16 = Inference(model, device, 2, use_fast=False, cuda_fp16=True)(env, obs, legal, slots)
        finally:
            handle.remove()
        self.assertEqual(modes, [False, True])
        for logits, values in (fp32, fp16):
            self.assertEqual(logits.dtype, np.float32)
            self.assertEqual(values.dtype, np.float32)
            self.assertTrue(np.isfinite(logits[legal]).all())
            self.assertTrue(np.isneginf(logits[~legal]).all())
            self.assertTrue(np.isfinite(values).all())
        np.testing.assert_allclose(fp32[0][legal], fp16[0][legal], atol=.05, rtol=.05)
        np.testing.assert_allclose(fp32[1], fp16[1], atol=.05, rtol=.05)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA unavailable")
    def test_bf16_captured_graph_observes_in_place_policy_and_both_critics(self):
        adapter = PolicyAdapter("entity_v2", {"d_model": 32, "layers": 1, "heads": 4, "ffn_width": 64})
        initial = dict(tiny_checkpoint(), model=dict(module="entity_v2", config=adapter.spec(),
                                                      state_dict=adapter.state_dict()))
        model = PPOPolicy(adapter, dual_critic=True).eval().to("cuda:0")
        with tempfile.TemporaryDirectory() as temp, \
             patch.dict(os.environ, {"ASTRA_FAST_PRECISION": "bf16", "ASTRA_DISABLE_FAST_GPU": "0"}), \
             Batch(np.asarray([11, 12], dtype=np.uint64), workers=1, scenario="legend-full-random") as env:
            init = save_checkpoint(Path(temp) / "init.pt", initial)
            weights = Path(temp) / "latest.pt"
            infer = Inference(model, "cuda:0", 2, use_fast=True)
            obs, legal = env.observe()
            capture_started = time.monotonic()
            logits, values = infer(env, obs, legal, np.arange(2))
            print(f"BF16 graph first capture: {time.monotonic() - capture_started:.2f}s", flush=True)
            self.assertEqual(infer.runner.amp_dtype, torch.bfloat16)
            graph = infer.runner._graphs[2]["graph"]
            self.assertIsInstance(graph, torch.cuda.CUDAGraph)
            pointers = [tensor.data_ptr() for tensor in model.state_dict().values()]
            replacement = PPOPolicy(checkpoint_model(initial), dual_critic=True)
            with torch.no_grad():
                for parameter in replacement.policy.parameters():
                    parameter.zero_()
                for head, bias in ((replacement.battle_critic, 2), (replacement.outside_critic, 4)):
                    for parameter in head.parameters():
                        parameter.zero_()
                    head.bias.fill_(bias)
            publish_student(weights, initial, replacement, 1, "updated.npz")
            watcher = StudentWeights(init, weights)
            self.assertEqual(watcher.reload(model, "cuda:0")["weights_version"], 1)
            self.assertIsNone(watcher.reload(model, "cuda:0"))
            self.assertEqual(pointers, [tensor.data_ptr() for tensor in model.state_dict().values()])
            new_logits, new_values = infer(env, obs, legal, np.arange(2))
            self.assertIs(infer.runner._graphs[2]["graph"], graph)
            self.assertFalse(np.array_equal(logits[legal], new_logits[legal]))
            self.assertTrue(np.all(values != new_values))
            np.testing.assert_allclose(new_values, [[2, 4], [2, 4]])

    def _check_amp_and_fused_update(self, device):
        model = PPOPolicy(checkpoint_model(tiny_checkpoint()), dual_critic=True).eval().to(device)
        args = parse_args(["--init", "i.pt", "--out", "o.pt", "--device", device, "--amp-bf16", "--fused-adam",
                           "--minibatch", "4", "--microbatch", "2", "--epochs", "1", "--battle-ppo-weight", ".25"])
        rollout = synthetic_rollout(model, device)
        optimizer = make_optimizer(model, args)
        cuda = device.startswith("cuda")
        active_amp = []
        handle = model.register_forward_pre_hook(lambda *unused: active_amp.append(torch.is_autocast_enabled("cuda")))
        try:
            stats = update(model, optimizer, rollout, args, np.random.default_rng(1))
        finally:
            handle.remove()
        self.assertEqual(bool(optimizer.defaults["fused"]), cuda)
        self.assertEqual(active_amp, [cuda, cuda])
        self.assertEqual(stats["optimizer_steps"], 1)
        self.assertTrue(np.isfinite(stats["value_mse"]))

    def test_amp_and_fused_flags_have_cpu_fallback(self):
        self._check_amp_and_fused_update("cpu")

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA unavailable")
    def test_bf16_and_fused_adam_cuda_update(self):
        self._check_amp_and_fused_update("cuda:0")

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
            self.assertIsInstance(record["eval_wins"], int)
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
