"""Regression checks for fixed-shard distillation into a fresh student."""
from contextlib import redirect_stderr
import io
import json
from pathlib import Path
import tempfile
from threading import Event
import unittest

import numpy as np
import torch

from test_legend_opd import synthetic_rollout, tiny_checkpoint
from train_legend_opd import (LEGEND_PREVIEW_DIM, PPOPolicy, ShardQueue, checkpoint_model,
                              parse_args, train_from_shards, update, validate_student_targets)
from train_offline import metrics_path


class StudentTests(unittest.TestCase):
    argv = ["--student-512x16", "--out", "student.pt", "--train-from", "shards"]

    def test_cuda_student_physical_batch_defaults(self):
        fast = self.argv + ['--device', 'cuda:0', '--amp-bf16', '--cuda-memory-gib', '40']
        self.assertEqual(parse_args(fast).microbatch, 512)
        self.assertEqual(parse_args(fast + ['--minibatch', '1024']).microbatch, 1024)
        self.assertEqual(parse_args(fast + ['--microbatch', '64']).microbatch, 64)
        self.assertEqual(parse_args(fast + ['--cuda-memory-gib', '8']).microbatch, 64)
        self.assertEqual(parse_args(self.argv).microbatch, 64)

    def test_scratch_is_fixed_offline_only(self):
        args = parse_args(self.argv)
        self.assertIsNone(args.init)
        self.assertTrue(args.disable_ppo)
        self.assertEqual((args.distill_loss, args.kl_limit), ("forward_kl", 0))
        for extra in (["--init", "old.pt"], ["--kl-limit", ".05"], ["--follow-shards"],
                      ["--publish-weights", "live.pt"], ["--frozen-teacher"],
                      ["--eval-baseline", "--early-stop-win-drop", "1"], ["--eval-episodes", "256"],
                      ["--replay-window", "4"], ["--mix-shards", "0"], ["--checkpoint-every", "0"]):
            with self.subTest(extra=extra), redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                parse_args(self.argv + extra)

    def test_offline_ppo_checks_only_active_sampling_temperatures(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            manifest = dict(kind="rollout_shards", rollout_temp=0, camp_rollout_temp=.3)
            (root / "manifest.json").write_text(json.dumps(manifest))
            argv = ["--init", "old.pt", "--out", str(root / "new.pt"), "--train-from", folder]
            for extra, error in [([], "PPO camp_rollout_temp"),
                                 (["--battle-ppo-weight", ".1"], "PPO rollout_temp"),
                                 (["--disable-ppo"], "no shards"),
                                 (["--camp-rollout-temp", ".3"], "no shards")]:
                with self.subTest(extra=extra), self.assertRaisesRegex(SystemExit, error):
                    train_from_shards(parse_args(argv + extra), Event())

    def test_v1_search_target_not_sampled_action(self):
        model = PPOPolicy(checkpoint_model(tiny_checkpoint()), dual_critic=True)
        with torch.no_grad():
            for p in model.parameters():
                p.zero_()
        roll = synthetic_rollout(model)
        roll.searched[:] = roll.battle
        roll.root_actions[roll.battle, 0] = 1
        roll.root_adjustments[roll.battle, 0] = 3
        roll.actions.fill(0)
        roll.sampled_logp.fill(np.nan)
        roll.behavior_logp[~roll.battle, :2] = np.log([.999, .001])
        args = parse_args(self.argv + ["--anchor-weight", "0", "--epochs", "1", "--microbatch", "3"])
        record = update(model, torch.optim.SGD(model.parameters(), lr=.1), roll, args, np.random.default_rng(0))
        self.assertGreater(record["max_policy_kl"], .05)
        self.assertEqual(record["optimizer_steps"], 1)
        self.assertGreater(model.policy.backbone.actor.bias[1].item(), 0)
        self.assertNotIn("camp_ppo", record)

    def test_corrupt_targets_rejected(self):
        roll = synthetic_rollout(PPOPolicy(checkpoint_model(tiny_checkpoint()), dual_critic=True))
        roll.preview_shape = (592, LEGEND_PREVIEW_DIM)
        validate_student_targets(roll, "fixture")
        roll.searched[0] = True
        for bad in (-1, 2, 592):
            roll.root_actions[0, 0] = bad
            with self.assertRaisesRegex(ValueError, "search targets"):
                validate_student_targets(roll, "fixture")
        roll.root_actions[0, 0] = 1
        roll.returns[0] = np.nan
        with self.assertRaisesRegex(ValueError, "return"):
            validate_student_targets(roll, "fixture")

    def test_fixed_inventory_requires_matching_registry_and_shards(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            meta = dict.fromkeys(ShardQueue.REPLAY_CONTRACT_FIELDS, 1)
            meta.update(kind="rollout_shards", complete=True, shards=["a.npz"], preregistration_sha256="seed")
            (root / "manifest.json").write_text(json.dumps(meta))
            with self.assertRaisesRegex(SystemExit, "registry"):
                ShardQueue([root], False, registry_digest="other").scan()
            with self.assertRaisesRegex(SystemExit, "inventory"):
                ShardQueue([root], False, registry_digest="seed").scan()

    def test_offline_output_is_exclusive(self):
        with tempfile.TemporaryDirectory() as folder:
            args = parse_args(self.argv)
            args.out = Path(folder) / "best.pt"
            metrics_path(args.out).write_text("keep")
            with self.assertRaisesRegex(SystemExit, "already exists"):
                train_from_shards(args, Event())
            self.assertEqual(metrics_path(args.out).read_text(), "keep")
