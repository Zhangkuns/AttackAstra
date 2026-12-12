"""CPU integration checks for exact mid-epoch student resume on fixed shards."""
from contextlib import redirect_stdout
import hashlib
import io
import json
from pathlib import Path
import tempfile
from threading import Event
import unittest
from unittest.mock import patch

import numpy as np
import torch

import train_legend_opd as opd
from test_legend_opd import synthetic_rollout, tiny_checkpoint
from train_legend_ppo import PPOPolicy, REGISTRY, last_checkpoint_path
from train_offline import checkpoint_model, load_checkpoint, save_checkpoint


# Original dagger-ablation-10k-heldout-v1 order, independent of the trainer.
DAGGER_SEEDS = list(range(85_000_000_000_000, 85_000_000_010_000))


def tiny_student(args, device):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(123)
        payload = tiny_checkpoint()
        model = PPOPolicy(checkpoint_model(payload), dual_critic=True).to(device)
    return payload, model, None


class StudentResumeTests(unittest.TestCase):
    def setUp(self):
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)
        self.addCleanup(torch.set_rng_state, torch.get_rng_state())
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        root = Path(folder.name)
        self.out = root / "student.pt"
        self.shards = root / "shards"
        self.shards.mkdir()
        _, model, _ = tiny_student(None, "cpu")
        names = []
        for i in range(4):
            roll = synthetic_rollout(model)
            roll.rollout_version = 1
            for field in opd.V2_FIELDS:
                setattr(roll, field, None)
            roll.preview_shape = (592, 10)
            roll.previews = [(np.empty(0, np.int16), np.empty((0, 10), np.int16)) for _ in roll.obs]
            # PPOPolicy routes the two critics by phase, not by the rollout's battle mask.
            roll.obs[:, 0] = np.where(roll.battle, opd.BATTLE, opd.CAMP)
            roll.obs[:, 1] = 4 * i + np.arange(4)
            roll.searched[:] = roll.battle
            roll.root_actions[roll.battle, 0] = 1
            roll.root_adjustments[roll.battle, 0] = 1 + i
            names.append(f"shard-{i}.npz")
            roll.save(self.shards / names[-1])
        meta = dict.fromkeys(opd.ShardQueue.REPLAY_CONTRACT_FIELDS, 1)
        meta.update(kind="rollout_shards", complete=True, shards=names, frozen_teacher=False,
                    method="on_policy_reverse_kl", init_sha256="a" * 64,
                    preregistration_sha256=hashlib.sha256(REGISTRY.read_bytes()).hexdigest())
        (self.shards / "manifest.json").write_text(json.dumps(meta))
        self.groups = []
        self.evaluations = []

    def evaluate(self, model, seeds, *, mode="model", **kwargs):
        self.assertEqual(mode, "model")
        seeds = list(seeds)
        self.assertEqual(seeds, DAGGER_SEEDS)
        self.evaluations.append(len(self.groups))
        summary = dict(episodes=len(seeds), wins=5000, total_cleared=30000,
                       greedy=True, search_expansions=0)
        return summary, [dict(seed=seed) for seed in seeds]

    def train(self, out, *, interrupt=False, resume=False, prefetch=False, async_save=False, stop_at=None):
        argv = ["--student-512x16", "--train-from", str(self.shards), "--out", str(out),
                "--device", "cpu", "--mix-shards", "2", "--minibatch", "3",
                "--microbatch", "2", "--checkpoint-every", "1", "--eval-every", "1"]
        argv += ['--student-continuous', '--warmup-updates', '2'] if stop_at else ['--epochs', '2']
        if prefetch:
            argv.append('--student-prefetch')
        if async_save:
            argv.append('--student-async-save')
        args = opd.parse_args(argv + (["--resume"] if resume else []))
        stopping = Event()
        update = opd.update

        def track_update(*args, **kwargs):
            rollout = args[2] if len(args) > 2 else kwargs["rollout"]
            rows = rollout.obs[:, 1].tolist()
            stats = update(*args, **kwargs)
            self.groups.append(rows)
            if interrupt or len(self.groups) == stop_at:
                stopping.set()
            return stats

        with patch.object(opd, "build_model_and_teacher", tiny_student), \
                patch.object(opd, "evaluate_campaigns", self.evaluate), \
                patch.object(opd, "update", track_update), redirect_stdout(io.StringIO()):
            self.assertEqual(opd.train_from_shards(args, stopping), 0)

    def test_continuous_external_eval_resume_and_epoch_immutability(self):
        reference = self.out.parent / 'ref' / self.out.name
        self.train(reference, stop_at=5)
        expected = load_checkpoint(last_checkpoint_path(reference))
        order, self.groups = self.groups, []
        self.train(self.out, async_save=True, prefetch=True, stop_at=2)
        first = self.out.parent / 'epoch-000001.pt'
        self.assertTrue(first.samefile(last_checkpoint_path(self.out)))
        digest = hashlib.sha256(first.read_bytes()).digest()
        first.unlink()  # simulate crash between the atomic last save and link
        self.train(self.out, async_save=True, prefetch=True, stop_at=5, resume=True)
        self.assertEqual(hashlib.sha256(first.read_bytes()).digest(), digest)
        self.assertFalse(first.samefile(last_checkpoint_path(self.out)))
        second = load_checkpoint(self.out.parent / 'epoch-000002.pt')
        self.assertEqual(second['student_state']['steps'], 12)
        self.assertEqual(second['history'][-1]['epoch'], 2)
        self.assertFalse(second['history'][-1]['pending_eval'])
        self.assertEqual(self.evaluations, [])
        self.assertEqual(self.groups, order)
        actual = load_checkpoint(last_checkpoint_path(self.out))
        self.assertEqual(actual['history'][-1]['epoch'], 3)
        self.assertIsNone(actual['student_state']['contract']['total_steps'])
        torch.testing.assert_close(actual['model']['state_dict'], expected['model']['state_dict'], rtol=0, atol=0)
        torch.testing.assert_close(actual['ppo_optimizer'], expected['ppo_optimizer'], rtol=0, atol=0)
        for step in (2, 11, 1000000):
            self.assertEqual(opd.student_lr(step, None, 2e-5, 2), 2e-5)

    def test_async_save_propagates_last_error_on_exit(self):
        with patch.object(opd, 'save_checkpoint', side_effect=OSError('disk full')), \
                self.assertRaisesRegex(OSError, 'disk full'):
            self.train(self.out, interrupt=True, async_save=True)
        self.assertFalse(last_checkpoint_path(self.out).exists())

    def test_async_save_keeps_order_and_resume(self):
        self.test_prefetch_keeps_order_and_resume(async_save=True)

    def test_prefetch_keeps_order_and_resume(self, async_save=False):
        baseline = self.out.with_name('sync.pt')
        self.train(baseline)
        groups, self.groups = self.groups, []
        self.train(self.out, interrupt=True, prefetch=True, async_save=async_save)
        self.train(self.out, resume=True, prefetch=True, async_save=async_save)
        self.assertEqual(groups, self.groups)
        expected = load_checkpoint(last_checkpoint_path(baseline))
        actual = load_checkpoint(last_checkpoint_path(self.out))
        for key in ('ppo_optimizer', 'ppo_battle_critic', 'ppo_outside_critic'):
            torch.testing.assert_close(actual[key], expected[key], rtol=0, atol=0)
        torch.testing.assert_close(actual['model']['state_dict'], expected['model']['state_dict'], rtol=0, atol=0)

    def interrupt(self):
        self.train(self.out, interrupt=True)
        self.assertEqual(len(self.groups), 1)
        self.assertEqual(self.evaluations, [])
        self.assertTrue(last_checkpoint_path(self.out).is_file())

    def test_mid_epoch_resume_matches_uninterrupted(self):
        baseline = self.out.with_name("uninterrupted.pt")
        self.train(baseline)
        expected = load_checkpoint(last_checkpoint_path(baseline))
        self.assertEqual(self.evaluations, [2, 4])
        self.assertEqual(list(map(len, self.groups)), [8] * 4)
        for first, second in (self.groups[:2], self.groups[2:]):
            self.assertCountEqual(first + second, range(16))

        expected_groups = self.groups
        self.groups = []
        self.evaluations.clear()
        self.interrupt()
        self.train(self.out, resume=True)
        self.assertEqual(self.groups, expected_groups)
        self.assertEqual(self.evaluations, [2, 4])
        actual = load_checkpoint(last_checkpoint_path(self.out))
        torch.testing.assert_close(actual["model"]["state_dict"], expected["model"]["state_dict"], rtol=0, atol=0)
        for head in ("ppo_battle_critic", "ppo_outside_critic"):
            self.assertTrue(expected[head]["weight"].any().item(), head)
            torch.testing.assert_close(actual[head], expected[head], rtol=0, atol=0)
        states = expected["ppo_optimizer"]["state"]
        self.assertTrue(states)
        for state in states.values():
            self.assertEqual(state["step"].item(), 12)  # 4 groups x ceil(8 / 3) minibatches
            self.assertTrue({"exp_avg", "exp_avg_sq"} <= state.keys())
        torch.testing.assert_close(actual["ppo_optimizer"]["state"], states, rtol=0, atol=0)

    def test_resume_rejects_corrupt_optimizer(self):
        self.interrupt()
        path = last_checkpoint_path(self.out)
        checkpoint = load_checkpoint(path)
        state = next(iter(checkpoint["ppo_optimizer"]["state"].values()))
        del state["exp_avg_sq"]
        save_checkpoint(path, checkpoint)
        with self.assertRaises(SystemExit):
            self.train(self.out, resume=True)
        self.assertEqual(len(self.groups), 1)

    def test_resume_retries_evaluation_without_retraining(self):
        with patch.object(self, 'evaluate', side_effect=InterruptedError), self.assertRaises(InterruptedError):
            self.train(self.out)
        saved = load_checkpoint(last_checkpoint_path(self.out))
        self.assertTrue(saved['metrics']['pending_eval'])
        self.assertEqual(saved['student_state']['steps'], 6)
        self.train(self.out, resume=True)
        self.assertEqual(self.evaluations, [2, 4])
        self.assertEqual(len(self.groups), 4)

    def test_best_write_failure_does_not_advance_last(self):
        def fail_best(path, payload):
            if path == self.out:
                raise OSError('disk full')
            save_checkpoint(path, payload)

        with patch.object(opd, 'save_checkpoint', fail_best), self.assertRaises(OSError):
            self.train(self.out)
        self.assertTrue(load_checkpoint(last_checkpoint_path(self.out))['metrics']['pending_eval'])
        self.train(self.out, resume=True)
        self.assertEqual(self.evaluations, [2, 2, 4])
        self.assertEqual(load_checkpoint(self.out)['metrics']['epoch'], 1)

    def test_plan_tail_and_schedule(self):
        args = opd.parse_args(['--student-512x16', '--train-from', str(self.shards), '--out', str(self.out),
                               '--mix-shards', '3', '--epochs', '2', '--minibatch', '5'])
        paths = sorted(self.shards.glob('*.npz'))
        plan, digest = opd.student_plan(paths, args)
        self.assertEqual((plan, digest), opd.student_plan(paths[::-1], args))
        self.assertEqual([g.rows for g in plan], [12, 4, 12, 4])
        self.assertEqual([g.steps_after for g in plan], [3, 4, 7, 8])
        for a, b in (plan[:2], plan[2:]):
            self.assertCountEqual(a.paths + b.paths, paths)
        self.assertNotEqual(plan[0].paths, plan[2].paths)
        for step, expected in [(0, 0.1), (2, 1.0), (7, 0.1)]:
            self.assertAlmostEqual(opd.student_lr(step, 8, 1.0, 2), expected)

    def test_resume_rejects_changed_shard(self):
        self.interrupt()
        path = self.shards / "shard-0.npz"
        roll = opd.Rollout.load(path)
        roll.returns[0] = -0.25
        roll.save(path)
        with self.assertRaises(SystemExit):
            self.train(self.out, resume=True)
        self.assertEqual(len(self.groups), 1)


if __name__ == "__main__":
    unittest.main()
