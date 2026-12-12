"""CPU tests for the legend-exit-v1 supervised trainer."""

import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

import train_search_bc as bc
from train_offline import checkpoint_model, load_checkpoint, make_policy, save_checkpoint


def example_rows(seed, start=0):
    n = 3
    arrays = {name: np.zeros((n, *shape), dtype=dtype) for name, (dtype, shape) in bc.ROW_ARRAYS.items()}
    arrays["obs"][:, 0] = [bc.BATTLE, bc.BATTLE, bc.CAMP]
    arrays["obs"][:, 1] = np.arange(start, start + n)
    legal = np.zeros((n, bc.ACTION_COUNT), dtype=bool)
    legal[:, :3] = True
    arrays["legal_packed"] = np.packbits(legal, axis=1)
    arrays["action"][:] = [1, 2, 0]
    arrays["is_battle"][:] = [True, True, False]
    arrays["was_searched"][:] = [True, True, False]
    arrays["was_override"][:] = [True, False, False]
    arrays["root_actions"][:] = [[1, 2, -1, -1], [2, 0, -1, -1], [0, -1, -1, -1]]
    arrays["root_probs"][:] = [[0.8, 0.2, 0, 0], [0.7, 0.3, 0, 0], [1, 0, 0, 0]]
    arrays["battle_return"][:] = [1, 1, 0]
    arrays["campaign_return"][:] = [1, 1, -1]
    arrays["seed"].fill(seed)
    arrays["preview_row_offsets"] = np.array([0, 2, 3, 3], dtype=np.int64)
    arrays["preview_actions"] = np.array([0, 2, 1], dtype=np.int16)
    arrays["preview_vals"] = np.repeat(np.array([[10], [-20], [30]], dtype=np.int16), bc.LEGEND_PREVIEW_DIM, 1)
    return arrays


def write_dataset(path, entries):
    path.mkdir(parents=True, exist_ok=True)
    for name, rows in entries:
        file = path / name
        file.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(file, **rows)
    (path / "manifest.json").write_text(json.dumps({"schema": bc.SCHEMA, "complete": True, "shards": [
        {"path": name, "rows": len(rows["seed"])} for name, rows in entries
    ]}))
    return path


class DataTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)

    def test_nested_manifests_global_shuffle_and_preview(self):
        a = write_dataset(self.root / "a", [("part-0/shard-0.npz", example_rows(1))])
        b = write_dataset(self.root / "b", [("part-1/shard-0.npz", example_rows(2, 3)),
                                             ("part-1/shard-1.npz", example_rows(3, 6))])
        train, val, manifest = bc.load_data([a, b], None, {99})
        self.assertEqual((train.rows, val.rows), (6, 3))
        self.assertEqual(manifest["validation_shards"], [str(b / "part-1/shard-1.npz")])
        batch = train.minibatch(np.array([4, 0, 5, 1, 0]))
        np.testing.assert_array_equal(batch["obs"][:, 1], [4, 0, 5, 1, 0])
        np.testing.assert_array_equal(batch["preview"][:, 1, 0], [30, 0, 0, 30, 0])
        np.testing.assert_array_equal(batch["preview"][:, 2, 0], [0, -20, 0, 0, -20])
        np.testing.assert_array_equal(batch["returns"], [1, 1, -1, 1, 1])
        rng = np.random.default_rng(18)
        batches = list(train.batches(4, np.random.default_rng(18), None))
        self.assertEqual([len(batch["obs"]) for batch in batches], [4, 2])
        np.testing.assert_array_equal(np.concatenate([batch["obs"][:, 1] for batch in batches]), rng.permutation(6))

    def test_all_shards_checked_for_heldout_and_train_val_overlap(self):
        path = write_dataset(self.root, [("a.npz", example_rows(10)), ("b.npz", example_rows(20))])
        with self.assertRaisesRegex(ValueError, "held-out campaign seed 20"):
            bc.load_data([path], None, {20})
        write_dataset(path, [("a.npz", example_rows(10)), ("b.npz", example_rows(10))])
        with self.assertRaisesRegex(ValueError, "training and validation share campaign seed 10"):
            bc.load_data([path], None, set())

    def test_registry_covers_every_heldout_split(self):
        held_out, dev = bc.read_registry(bc.REGISTRY)
        for path in (bc.REGISTRY, bc.ADDITIONAL_REGISTRY):
            for split, data in json.loads(path.read_text())["splits"].items():
                seeds = {entry["campaign_seed"] for entry in data["entries"]}
                if split == "train":
                    self.assertTrue(seeds.isdisjoint(held_out))
                else:
                    self.assertLessEqual(seeds, held_out)
        self.assertEqual(dev, list(range(85_000_000_000_000, 85_000_000_010_000)))
        self.assertTrue(held_out.issuperset(dev))

    def test_reject_absolute_traversal_symlink_duplicate_paths(self):
        inside = self.root / "data"
        write_dataset(inside, [("shard.npz", example_rows(1))])
        outside = self.root / "outside.npz"
        outside.touch()
        (inside / "link.npz").symlink_to(outside)
        for names in ([str(inside / "shard.npz")], ["../outside.npz"], ["link.npz"],
                      ["shard.npz", "./shard.npz"]):
            with self.subTest(names=names):
                (inside / "manifest.json").write_text(json.dumps(
                    {"schema": bc.SCHEMA, "shards": [{"path": name, "rows": 3} for name in names]}))
                with self.assertRaisesRegex(ValueError, "invalid shard entry"):
                    bc.read_manifests([inside])

    def test_reject_bad_sparse_and_root_labels_before_training(self):
        for column, index, value, problem in (
            ("preview_actions", 1, 0, "duplicate preview"),
            ("preview_actions", 1, 4, "preview for illegal action"),
            ("root_actions", (0, 1), 1, "invalid root probability distribution"),
            ("root_probs", (0, 2), 0.1, "invalid root probability distribution"),
            ("campaign_return", 1, np.nan, "returns must be finite"),
            ("was_override", 2, True, "overrides require search"),
        ):
            with self.subTest(column=column, problem=problem):
                rows = example_rows(1)
                rows[column][index] = value
                path = write_dataset(self.root, [("bad.npz", rows)])
                shards, _ = bc.read_manifests([path])
                with self.assertRaisesRegex(ValueError, problem):
                    bc.read_shard(shards[0], set())


class LossTests(unittest.TestCase):
    def test_weighted_forward_kl_masks_only_illegal_actions(self):
        batch = {
            "legal": torch.tensor([[True, True, True, False]] * 3),
            "root_actions": torch.tensor([[0, 1, -1, -1], [1, 2, -1, -1], [0, -1, -1, -1]]),
            "root_probs": torch.tensor([[0.75, 0.25, 0, 0], [0.25, 0.75, 0, 0], [1, 0, 0, 0]]),
            "was_searched": torch.tensor([True, True, False]), "was_override": torch.tensor([True, False, False]),
            "action": torch.tensor([0, 2, 0]), "returns": torch.tensor([1., -2., 4.]),
        }
        student = torch.tensor([[0.1, 0.2, 0.3, 1e3], [0.1, 0.2, 0.3, 1e3], [0.3, 0.2, 0.1, 1e3]], requires_grad=True)
        teacher = torch.tensor([[0.1, 0.8, 0.4, 1e3]])
        # Expected KL target: one-hot on override rows when HARD_OVERRIDE_TARGET, else the
        # recorded distribution. Derive it instead of hard-coding so the two modes stay tested.
        if bc.HARD_OVERRIDE_TARGET:
            target = torch.tensor([[1.0, 0.0, 0], [0, 0.25, 0.75]])
        else:
            target = torch.tensor([[0.75, 0.25, 0], [0, 0.25, 0.75]])
        logp = student.detach()[:, :3].log_softmax(dim=1)
        root_kl = (torch.special.xlogy(target, target) - target * logp[:2]).sum(dim=1)
        teacher_target = teacher[:, :3].softmax(dim=1)
        anchor_kl = (teacher_target * (teacher_target.log() - logp[2])).sum()
        values = torch.tensor([0., -2., 2.], requires_grad=True)
        result = bc.loss_sums(student, values, teacher, batch, torch.tensor([2]))
        self.assertEqual(result.shape, (8,))
        weights = torch.tensor([bc.OVERRIDE_WEIGHT, 1.0])
        torch.testing.assert_close(result[:2], torch.stack((root_kl @ weights, anchor_kl)))
        torch.testing.assert_close(result[2:6], torch.tensor([5, 1, 0, 2], dtype=result.dtype))
        # Score regression: searched rows only, and the non-searched row contributes nothing.
        self.assertGreater(float(result[6]), 0.0)
        # score_n counts valid root entries (2 per searched row) times that row's weight.
        # NOTE: this is a *denominator*, not an additive quantity; run_epoch must not sum it
        # across batches. The test checks the single-call value.
        self.assertAlmostEqual(float(result[7]), 2 * bc.OVERRIDE_WEIGHT + 2 * 1.0, places=5)
        # The padded (-1) slots must not leak into the score target.
        self.assertGreater(float(result[7]), 0.0)
        loss = (result[0] / 3 + result[1] + bc.VALUE_WEIGHT * result[2] / 3
                + bc.SCORE_WEIGHT * result[6] / float(result[7]))
        loss.backward()
        self.assertTrue(torch.isfinite(student.grad).all())
        self.assertTrue(torch.any(student.grad[:, 2] != 0))
        torch.testing.assert_close(student.grad[:, 3], torch.zeros(3))

    def test_schedule_warmup_and_cosine_floor(self):
        lrs = [bc.scheduled_lr(step, 100) for step in range(100)]
        self.assertAlmostEqual(lrs[0], bc.LR / 5)
        self.assertAlmostEqual(lrs[4], bc.LR)
        self.assertAlmostEqual(lrs[-1], bc.LR / 10)
        self.assertTrue(all(a > b for a, b in zip(lrs[4:], lrs[5:])))


class TrainerTests(unittest.TestCase):
    def test_cpu_training_best_last_resume_and_eval_policy(self):
        config = dict(bc.MODEL_KWARGS, d_model=32, layers=2, heads=4, ffn_width=64)
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
            root = Path(tmp)
            data = write_dataset(root / "data", [("a.npz", example_rows(1)), ("b.npz", example_rows(2)),
                                                 ("c.npz", example_rows(3))])
            anchor = make_policy("entity_v2", dict(config, use_attn_res=False))
            anchor_path = root / "anchor.pt"
            save_checkpoint(anchor_path, dict(format=bc.CHECKPOINT_FORMAT, abi=bc.ABI, contract=bc.CONTRACT,
                                              feature_schema=bc.feature_schema(), model=dict(config=anchor.spec(),
                                              state_dict=anchor.state_dict())))
            out = root / "best.pt"
            argv = ["--out", str(out), "--data", str(data), "--anchor", str(anchor_path), "--device", "cpu",
                    "--epochs", "2", "--threads", "1", "--batch-size", "4", "--micro-batch-size", "2",
                    "--dev-episodes", "1"]
            seen = []

            def fake_eval(policy, seeds, **kwargs):
                self.assertEqual(len(seeds), 1)
                self.assertEqual(kwargs["mode"], "model")
                logits = policy(torch.zeros((1, bc.OBS_FIELDS), dtype=torch.int16),
                                torch.ones((1, bc.ACTION_COUNT), dtype=torch.bool)).logits
                self.assertTrue(torch.isfinite(logits).all())
                seen.append(seeds)
                if len(seen) == 2:
                    raise InterruptedError("simulate interruption before the second checkpoint")
                return {"wins": int(len(seen) == 1), "total_cleared": 12, "truncated": 0}, []

            with patch.dict(bc.MODEL_KWARGS, config), patch.object(bc, "evaluate_campaigns", fake_eval):
                with self.assertRaises(InterruptedError):
                    bc.main(argv)
                last = bc.last_checkpoint_path(out)
                first = load_checkpoint(last)
                self.assertEqual(first["search_bc_state"]["step"], 2)
                result = bc.main([*argv, "--resume", str(last)])
                self.assertEqual(result["optimizer_steps"], 4)
                self.assertEqual(result["best_epoch"], 1)
            best, latest = [load_checkpoint(path) for path in (out, last)]
            self.assertEqual(best["metrics"]["epoch"], 1)
            self.assertEqual(latest["metrics"]["epoch"], 2)
            self.assertNotIn("ppo_optimizer", latest)
            self.assertTrue(latest["ppo_dual_critic"])
            self.assertEqual(latest["metrics"]["train"]["rows"], 6)
            self.assertEqual(latest["metrics"]["val"]["rows"], 3)
            self.assertEqual(set(latest["metrics"]["query_norms"]), {"attention", "mlp", "output"})
            self.assertTrue(all(norms["max"] > 0 for norms in latest["metrics"]["query_norms"].values()))
            restored = checkpoint_model(latest)
            self.assertEqual(restored.backbone.config.preview_dim, 10)
            self.assertTrue(restored.backbone.config.use_attn_res)
            metrics = [json.loads(line) for line in bc.metrics_path(out).read_text().splitlines()]
            self.assertEqual([record["event"] for record in metrics], ["start", "epoch", "epoch"])


if __name__ == "__main__":
    unittest.main()
