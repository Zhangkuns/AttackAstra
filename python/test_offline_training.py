"""Offline loader/training tests (synthetic shards, no network).

Run with the torch venv::

    .local/torch-venv/bin/python -m unittest python.test_offline_training -v

or from the repository root with discovery::

    .local/torch-venv/bin/python -m unittest discover -s python
"""

from __future__ import annotations

import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))

import offline_data
import train_offline
from offline_data import ContractError, build_batch, load_dataset, soft_targets

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = {
    "type": "manifest", "format": "legend-offline-v1", "abi": "v6",
    "obs_fields": 448, "action_count": 592, "engine_commit": "test",
    "created_unix": 0, "collector": "unit-test",
}


def observation(episode_id: str, index: int) -> list[int]:
    seed = sum(ord(char) for char in episode_id) + 97 * index
    return [((seed + field * 13) % 2001) - 1000 for field in range(448)]


def candidates(actions, scores):
    return [{"action": action, "score": score, "samples": 4, "boundaries": 2}
            for action, score in zip(actions, scores)]


def make_episode_records(episode_id: str, *, split: str = "train",
                         result: str = "victory", leader_action: int = 108,
                         search: bool = True) -> list[dict]:
    """Four decisions: draft leader, camp, battle 0 and battle 1."""
    cleared = {"victory": 12, "defeat": 11, "truncated": 1}[result]
    last_battle = {"victory": "win", "defeat": "loss", "truncated": "truncated"}[result]
    terminated = result != "truncated"
    reward = {"victory": 1, "defeat": -1, "truncated": 0}[result]
    campaign_result = {"victory": "victory", "defeat": "defeat",
                       "truncated": "truncated"}[result]
    leaders = [107, 108, 109]
    obs = [observation(episode_id, index) for index in range(4)]
    legal = [leaders, [94, 110, 111], [0, 1, 2, 3], [0, 1, 2, 3]]
    actions = [leader_action, 94, 0, 1]
    battle_results = [None, None, "win", last_battle]
    cleared_before = [0, 0, 0, {"victory": 11, "defeat": 10, "truncated": 0}[result]]
    searches = [None, None,
                {"depth": 2, "expansions": 8000, "truncated": False, "samples": 4,
                 "budget": 24000, "best_score": 10,
                 "candidates": candidates([0, 1, 2], [10, 4, 1])},
                {"depth": 2, "expansions": 7000, "truncated": False, "samples": 4,
                 "budget": 24000, "best_score": 9,
                 "candidates": candidates([0, 1, 2], [2, 9, 3])}]
    decisions = []
    for index in range(4):
        decision = {
            "type": "decision", "episode_id": episode_id, "index": index,
            "phase": ("draft", "camp", "battle", "battle")[index],
            "battle_id": 0 if index < 2 else index - 2,
            "obs": obs[index], "legal": legal[index], "action": actions[index],
            "next": index + 1 if index < 3 else -1,
            "terminated": terminated and index == 3,
            "truncated": (not terminated) and index == 3,
            "reward": 0, "campaign_reward": reward if index == 3 else 0,
            "cleared_before": cleared_before[index],
            "future_clear": cleared - cleared_before[index],
            "battle_result": battle_results[index],
            "campaign_result": campaign_result,
            "split": split,
        }
        if search and searches[index] is not None:
            decision["search"] = searches[index]
        decisions.append(decision)
    episode = {
        "type": "episode", "episode_id": episode_id,
        "campaign_seed": 2000000000000 + sum(ord(c) for c in episode_id),
        "team_seed": 123, "search_seed": 456, "split": split,
        "roster": ["TEMPLAR_JOB", "ACOLYTE_JOB", "GLADIATOR_JOB"],
        "leader": leader_action - 107, "result": result, "cleared": cleared,
        "decisions": 4, "config": {"boundaries": 3, "beam_width": 24},
    }
    return [episode, *decisions]


class SyntheticDataset:
    """Writes one shard per split under a temporary directory."""

    def __init__(self, root: Path):
        self.root = root
        self.directory = root / "data"
        self.directory.mkdir(parents=True, exist_ok=True)

    def write(self, records_by_split: dict[str, list[list[dict]]]) -> str:
        for split, episodes in records_by_split.items():
            path = self.directory / f"{split}.jsonl"
            manifest = dict(MANIFEST, split=split, episodes=len(episodes))
            with path.open("w", encoding="utf-8") as sink:
                sink.write(json.dumps(manifest) + "\n")
                for records in episodes:
                    for record in records:
                        sink.write(json.dumps(record) + "\n")
        return str(self.directory / "*.jsonl")


class LoaderTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)
        self.data = SyntheticDataset(self.root)

    def tearDown(self):
        self.temporary.cleanup()

    def load(self, *, train_records=None, dev_records=None, strict=True):
        splits = {}
        if train_records is not None:
            splits["train"] = train_records
        if dev_records is not None:
            splits["dev"] = dev_records
        pattern = self.data.write(splits)
        return load_dataset([pattern], strict=strict), pattern

    def test_reconstructs_next_state_and_labels(self):
        dataset, _ = self.load(train_records=[make_episode_records("train-a")])
        rows = dataset.split_rows("train")
        self.assertEqual(len(rows), 4)
        self.assertTrue(rows[0].has_next)
        self.assertTrue(rows[0].next_valid)
        np.testing.assert_array_equal(rows[0].next_obs, rows[1].decision.obs)
        self.assertEqual(rows[0].next_legal, rows[1].decision.legal)
        # A real termination keeps the final observation but forbids bootstrapping.
        terminal = rows[-1]
        self.assertFalse(terminal.has_next)
        self.assertFalse(terminal.next_valid)
        self.assertTrue(terminal.decision.terminated)
        np.testing.assert_array_equal(terminal.next_obs, terminal.decision.obs)
        self.assertTrue(terminal.campaign_known)
        self.assertEqual(terminal.campaign_result_value, 1)
        self.assertTrue(rows[2].battle_known)
        self.assertEqual(rows[2].battle_result_value, 1)
        # The pre-action row is a placeholder when the successor was not recorded.
        truncated, _ = self.load(train_records=[make_episode_records(
            "train-t", result="truncated")])
        last = truncated.split_rows("train")[-1]
        self.assertTrue(last.decision.truncated)
        self.assertFalse(last.has_next)
        self.assertFalse(last.next_valid)
        np.testing.assert_array_equal(last.next_obs, last.decision.obs)
        self.assertFalse(last.campaign_known)
        self.assertEqual(last.campaign_result_value, 0)

    def test_batch_tensors_and_candidate_lists(self):
        dataset, _ = self.load(train_records=[make_episode_records("train-a")])
        rows = dataset.split_rows("train")
        batch = build_batch(rows)
        self.assertEqual(tuple(batch.obs.shape), (4, 448))
        self.assertEqual(batch.obs.dtype, torch.float32)
        self.assertEqual(tuple(batch.legal.shape), (4, 592))
        self.assertEqual(batch.legal.dtype, torch.bool)
        self.assertEqual(tuple(batch.action.shape), (4,))
        self.assertEqual(batch.action.dtype, torch.int64)
        self.assertEqual(batch.phase.tolist(), [0, 1, 2, 2])
        self.assertEqual(batch.phase_group.tolist(), [0, 0, 1, 1])
        self.assertTrue(batch.legal[0, 108])
        self.assertFalse(batch.legal[0, 0])
        self.assertEqual(int(batch.cand_mask.sum()), 6)
        self.assertEqual(batch.cand_count.tolist(), [0, 0, 3, 3])
        np.testing.assert_array_equal(batch.cand_actions[2, :3].numpy(), [0, 1, 2])
        self.assertTrue(batch.future_known.all())
        self.assertEqual(batch.campaign_result.tolist(), [1, 1, 1, 1])
        self.assertEqual(batch.battle_result.tolist(), [0, 0, 1, 1])

    def test_per_battle_reward_mode(self):
        dataset, _ = self.load(train_records=[make_episode_records("train-a")])
        rows = dataset.split_rows("train")
        batch = build_batch(rows, reward_mode="battle")
        self.assertEqual(batch.reward.tolist(), [0.0, 0.0, 1.0, 1.0])
        campaign = build_batch(rows, reward_mode="campaign")
        self.assertEqual(campaign.reward.tolist(), [0.0, 0.0, 0.0, 1.0])
        defeat, _ = self.load(train_records=[make_episode_records(
            "train-d", result="defeat")])
        self.assertEqual(build_batch(defeat.split_rows("train"),
                                     reward_mode="battle").reward.tolist(),
                         [0.0, 0.0, 1.0, -1.0])

    def test_rejects_illegal_recorded_action(self):
        records = make_episode_records("train-a")
        records[3]["action"] = 5  # not in [0, 1, 2, 3]
        with self.assertRaisesRegex(ContractError, "not legal"):
            self.load(train_records=[records])

    def test_rejects_broken_next_link(self):
        records = make_episode_records("train-a")
        records[2]["next"] = 4
        with self.assertRaisesRegex(ContractError, "next"):
            self.load(train_records=[records])

    def test_rejects_terminal_row_with_successor(self):
        records = make_episode_records("train-a")
        records[4]["next"] = 4  # final index 3, expected -1
        with self.assertRaisesRegex(ContractError, "next"):
            self.load(train_records=[records])

    def test_rejects_non_leader_first_action(self):
        records = make_episode_records("train-a")
        records[1]["legal"] = [95, 96, 97]
        records[1]["action"] = 96
        with self.assertRaisesRegex(ContractError, "draft leader"):
            self.load(train_records=[records])

    def test_rejects_illegal_search_candidate(self):
        records = make_episode_records("train-a")
        records[3]["search"]["candidates"][0]["action"] = 9
        with self.assertRaisesRegex(ContractError, "candidate action 9 is not legal"):
            self.load(train_records=[records])

    def test_rejects_broken_future_clear_arithmetic(self):
        records = make_episode_records("train-a")
        records[1]["future_clear"] = 99
        with self.assertRaisesRegex(ContractError, "future_clear"):
            self.load(train_records=[records])

    def test_split_filtering_and_no_mixed_batches(self):
        dataset, pattern = self.load(
            train_records=[make_episode_records("train-a")],
            dev_records=[make_episode_records("dev-a", split="dev")],
        )
        self.assertEqual(len(dataset), 8)
        self.assertEqual(len(dataset.split("train")), 4)
        self.assertEqual({row.split for row in dataset.split("train").rows}, {"train"})
        with self.assertRaisesRegex(ContractError, "mixes splits"):
            build_batch([dataset.split_rows("train")[0], dataset.split_rows("dev")[0]])
        with self.assertRaisesRegex(ContractError, "filter by split"):
            list(dataset.iter_batches(split=None))
        for batch in dataset.split("train").iter_batches(batch_size=2, seed=1):
            self.assertEqual(batch.split, "train")
            self.assertEqual(set(batch.campaign_ids), {"train-a"})
        # One batch per campaign is deterministic and branch balanced.
        batches = list(dataset.split("train").iter_batches(
            batch_size=2, seed=1, one_batch_per_campaign=True))
        self.assertEqual(len(batches), 1)

    def test_branch_split_must_inherit_root_split(self):
        train_records = make_episode_records("train-a")
        branch = {
            "type": "branch", "branch_id": "train-a-b0", "root_episode_id": "train-a",
            "root_decision_index": 0, "root_phase": "draft", "root_battle_id": 0,
            "split": "dev", "action": 108, "is_original": False,
            "continuation": "deep-light", "paired_sample": 0, "horizon": "campaign",
            "steps": 10, "outcome": "win", "cleared_final": 12, "cleared_delta": 12,
        }
        self.data.write({"train": [train_records]})
        dev_path = self.data.directory / "dev.jsonl"
        with dev_path.open("w", encoding="utf-8") as sink:
            manifest = dict(MANIFEST, split="dev", episodes=0)
            sink.write(json.dumps(manifest) + "\n")
            sink.write(json.dumps(branch) + "\n")
        with self.assertRaisesRegex(ContractError, "branch split"):
            load_dataset([str(self.data.directory / "train.jsonl"), str(dev_path)])

    def test_branch_preferences_keep_horizons_and_samples_separate(self):
        from branch_supervision import branch_preferences, preference_step

        records = make_episode_records("train-a", result="truncated")
        for index, (action, outcome, horizon, sample) in enumerate([
            (0, "loss", "battle", 0), (1, "win", "battle", 0),
            (0, "loss", "battle", 0), (2, "truncated", "battle", 0),
            (3, "win", "campaign", 0), (3, "win", "battle", 1),
        ]):
            records.append(dict(type="branch", branch_id=f"branch-{index}",
                                root_episode_id="train-a", root_decision_index=2,
                                split="train", action=action, outcome=outcome,
                                horizon=horizon, paired_sample=sample, continuation="tactical"))
        dataset, _ = self.load(train_records=[records])
        roots = branch_preferences(dataset, "train")
        self.assertEqual(len(roots), 1)
        self.assertEqual(roots[0].pairs, ((1, 0),))
        self.assertEqual(branch_preferences(dataset, "dev"), [])
        logits = torch.zeros(1, 592, requires_grad=True)
        from types import SimpleNamespace
        loss = preference_step(lambda obs, legal: SimpleNamespace(logits=logits), roots, "cpu")
        loss.backward()
        self.assertGreater(logits.grad[0, 0].item(), 0)
        self.assertLess(logits.grad[0, 1].item(), 0)
        self.assertEqual(torch.count_nonzero(logits.grad).item(), 2)

    def test_manifest_digest_is_order_independent(self):
        dataset, pattern = self.load(
            train_records=[make_episode_records("train-a")],
            dev_records=[make_episode_records("dev-a", split="dev")],
        )
        train_path = str(self.data.directory / "train.jsonl")
        dev_path = str(self.data.directory / "dev.jsonl")
        self.assertEqual(load_dataset([train_path, dev_path]).digest, dataset.digest)
        self.assertEqual(load_dataset([dev_path, train_path]).digest, dataset.digest)
        self.assertEqual(len(dataset.digest), 64)


class SoftLabelTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)
        self.data = SyntheticDataset(self.root)
        pattern = self.data.write({"train": [make_episode_records("train-a")]})
        self.dataset = load_dataset([pattern])
        self.batch = build_batch(self.dataset.split_rows("train"))

    def tearDown(self):
        self.temporary.cleanup()

    def test_distribution_only_over_compared_candidates(self):
        probabilities, scale = soft_targets(self.batch.cand_actions,
                                            self.batch.cand_scores,
                                            self.batch.cand_mask)
        self.assertEqual(tuple(probabilities.shape),
                         (4, self.batch.cand_actions.shape[1]))
        soft = offline_data.soft_row_mask(self.batch.cand_mask)
        self.assertEqual(int(soft.sum()), 2)
        for row in torch.nonzero(soft).flatten().tolist():
            self.assertAlmostEqual(float(probabilities[row].sum()), 1.0, places=6)
            mask = self.batch.cand_mask[row]
            self.assertTrue(bool((probabilities[row][~mask] == 0).all()))
            self.assertTrue(bool((probabilities[row][mask] > 0).all()))
        # A legal action that was never compared gets exactly zero teacher mass.
        full = torch.zeros(4, 592)
        rows = torch.arange(4)[:, None].expand_as(self.batch.cand_actions)
        safe = self.batch.cand_actions.clamp_min(0)
        full[rows[self.batch.cand_mask], safe[self.batch.cand_mask]] = \
            probabilities[self.batch.cand_mask]
        self.assertEqual(float(full[2, 3]), 0.0)  # action 3 is legal but not compared
        self.assertGreater(float(full[2, 0]), 0.0)

    def test_temperature_controls_sharpness(self):
        cold, _ = soft_targets(self.batch.cand_actions, self.batch.cand_scores,
                               self.batch.cand_mask, temperature=0.25)
        hot, _ = soft_targets(self.batch.cand_actions, self.batch.cand_scores,
                              self.batch.cand_mask, temperature=2.0)
        self.assertGreater(float(cold[2].max()), float(hot[2].max()))
        self.assertAlmostEqual(float(cold[2].sum()), 1.0, places=6)


class ImitationTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)
        self.data = SyntheticDataset(self.root)
        pattern = self.data.write({"train": [make_episode_records("train-a")]})
        self.dataset = load_dataset([pattern])
        self.batch = build_batch(self.dataset.split_rows("train"))

    def tearDown(self):
        self.temporary.cleanup()

    def test_bc_overfits_tiny_batch(self):
        torch.manual_seed(4)
        policy = train_offline.make_policy("tiny", {"width": 32, "hidden": 64})
        optimizer = torch.optim.AdamW(policy.parameters(), lr=1e-2, weight_decay=0.0)
        initial_loss = None
        for _ in range(300):
            outputs = policy(self.batch.obs, self.batch.legal)
            imitation = train_offline.imitation_loss(outputs.logits, self.batch,
                                                     objective="bc")
            optimizer.zero_grad(set_to_none=True)
            imitation["loss"].backward()
            optimizer.step()
            if initial_loss is None:
                initial_loss = float(imitation["loss"])
        outputs = policy(self.batch.obs, self.batch.legal)
        final = train_offline.imitation_loss(outputs.logits, self.batch, objective="bc")
        self.assertLess(float(final["loss"]), initial_loss * 0.2)
        self.assertEqual(final["accuracy"], 1.0)


class IQLTests(unittest.TestCase):
    def test_expectile_loss_hand_checked(self):
        prediction = torch.tensor([0.0, 2.0], requires_grad=True)
        target = torch.tensor([1.0, 1.0])
        loss = train_offline.expectile_loss(prediction, target, expectile=0.7)
        self.assertAlmostEqual(float(loss), 0.5, places=6)
        loss.backward()
        self.assertAlmostEqual(float(prediction.grad[0]), -0.7, places=6)
        self.assertAlmostEqual(float(prediction.grad[1]), 0.3, places=6)
        # One SGD step moves V toward the positive-residual target by lr*0.7.
        optimizer = torch.optim.SGD([prediction], lr=0.01)
        optimizer.step()
        self.assertAlmostEqual(float(prediction[0]), 0.007, places=6)
        self.assertAlmostEqual(float(prediction[1]), 1.997, places=6)

    def test_advantage_cap(self):
        advantages = torch.tensor([10.0, 0.0, -10.0])
        weights = train_offline.advantage_weights(advantages, beta=3.0, cap=20.0)
        self.assertEqual(float(weights[0]), 20.0)
        self.assertAlmostEqual(float(weights[1]), 1.0, places=6)
        self.assertLess(float(weights[2]), 1.0)
        self.assertGreater(float(weights[2]), 0.0)

    def test_terminal_and_truncated_bootstrap(self):
        reward = torch.tensor([1.0, 0.0, 0.0])
        next_values = torch.tensor([0.5, 0.25, 0.75])
        terminated = torch.tensor([True, False, False])
        next_valid = torch.tensor([True, True, False])
        targets = train_offline.iql_targets(reward, next_values,
                                            terminated=terminated,
                                            next_valid=next_valid, gamma=1.0)
        # Real termination ignores the retained state; a valid (truncated)
        # successor bootstraps; an unusable successor contributes reward only.
        self.assertEqual(targets.tolist(), [1.0, 0.25, 0.0])
        mask = train_offline.iql_bootstrap_mask(terminated, next_valid)
        self.assertEqual(mask.tolist(), [False, True, False])


class CheckpointTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)
        self.data = SyntheticDataset(self.root)
        self.pattern = self.data.write({
            "train": [make_episode_records("train-a"), make_episode_records("train-b")],
            "dev": [make_episode_records("dev-a", split="dev")],
        })

    def tearDown(self):
        self.temporary.cleanup()

    def _train(self, out: Path, epochs: int = 2, *extra: str):
        return train_offline.main([
            "--data", self.pattern, "--split", "train", "--val-split", "dev",
            "--out", str(out), "--epochs", str(epochs), "--batch", "8",
            "--model", "tiny", "--seed", "3", "--threads", "1", *extra,
        ])

    def test_checkpoint_roundtrip_preserves_config_abi_and_digest(self):
        out = self.root / "bc.pt"
        self._train(out, 2)
        payload = train_offline.load_checkpoint(out)
        dataset = load_dataset([self.pattern])
        self.assertEqual(payload["format"], train_offline.CHECKPOINT_FORMAT)
        self.assertEqual(payload["contract"], offline_data.CONTRACT)
        self.assertEqual(payload["abi"], "v6")
        self.assertEqual(payload["feature_schema"]["obs_fields"], 448)
        self.assertEqual(payload["feature_schema"]["action_count"], 592)
        self.assertEqual(payload["data_manifest"]["digest"], dataset.digest)
        self.assertEqual(payload["model"]["module"], "tiny")
        self.assertEqual(payload["training"]["manifest_digest"], dataset.digest)
        self.assertEqual(payload["training"]["soft_labels"]["temperature"], 1.0)
        # Rebuilding from the saved config reproduces the model and outputs.
        adapter = train_offline.checkpoint_model(payload)
        batch = build_batch(dataset.split_rows("train"))
        logits = adapter(batch.obs, batch.legal).logits
        self.assertEqual(tuple(logits.shape), (8, 592))
        self.assertTrue(bool(torch.isfinite(logits[batch.legal]).all()))
        metrics = train_offline.metrics_path(out)
        self.assertTrue(metrics.is_file())
        lines = [json.loads(line) for line in metrics.read_text().splitlines() if line]
        self.assertTrue(any(line.get("event") == "final" for line in lines))
        self.assertEqual(lines[-1]["manifest_digest"], dataset.digest)

    def test_dev_rollout_selects_checkpoint_even_when_loss_is_worse(self):
        seed = next(episode.campaign_seed for episode in load_dataset([self.pattern]).episodes.values()
                    if episode.split == "dev")
        registry = self.root / "preregistration.json"
        registry.write_text(json.dumps({"splits": {"dev": {"entries": [{"campaign_seed": seed}]}}}))
        rollout = [dict(wins=1, total_cleared=12, truncated=0),
                   dict(wins=0, total_cleared=11, truncated=0)]
        with patch("eval_legend_model.evaluate_campaigns", side_effect=[(metrics, []) for metrics in rollout]) as evaluate:
            out = self.root / "rollout-selected.pt"
            summary = self._train(out, 2, "--preregistration", str(registry), "--rollout-episodes", "1")
        self.assertEqual(evaluate.call_count, 2)
        self.assertTrue(all(call.args[1] == [seed] for call in evaluate.call_args_list))
        payload = train_offline.load_checkpoint(out)
        self.assertLess(payload["history"][1]["val_loss"], payload["history"][0]["val_loss"])
        self.assertEqual(summary["best_epoch"], 1)
        self.assertEqual(payload["metrics"]["dev_rollout"], rollout[0])

    def test_soft_objective_records_distillation_metadata(self):
        out = self.root / "soft.pt"
        summary = self._train(out, 1, "--objective", "soft", "--temperature", "0.5")
        payload = train_offline.load_checkpoint(out)
        self.assertEqual(payload["objective"], "soft")
        soft = payload["training"]["soft_labels"]
        self.assertTrue(soft["enabled"])
        self.assertEqual(soft["temperature"], 0.5)
        self.assertGreater(soft["observed_mean_scale"], 0.0)
        epoch = next(line for line in
                     train_offline.metrics_path(out).read_text().splitlines()
                     if json.loads(line).get("event") == "epoch")
        epoch = json.loads(epoch)
        self.assertGreater(epoch["soft_rows"], 0)
        self.assertEqual(epoch["temperature"], 0.5)
        self.assertEqual(summary["objective"], "soft")

    def test_entity_adapter_accepts_float_observations(self):
        if importlib.util.find_spec("entity_v2") is None:
            self.skipTest("entity_v2 is not installed")
        dataset = load_dataset([self.pattern])
        batch = build_batch(dataset.split_rows("train")[:4])
        policy = train_offline.make_policy(
            "entity_v2", {"d_model": 32, "layers": 1, "heads": 4, "ffn_width": 64})
        outputs = policy(batch.obs, batch.legal)  # float32 input must be cast to long
        self.assertEqual(tuple(outputs.logits.shape), (4, 592))
        self.assertTrue(bool(torch.isfinite(outputs.logits[batch.legal]).all()))
        self.assertTrue(bool(torch.isneginf(outputs.logits[~batch.legal]).all()))
        for name in ("campaign_logit", "future_clear", "battle_logit"):
            self.assertEqual(tuple(getattr(outputs, name).shape), (4,))

    def test_iql_end_to_end_from_bc_checkpoint(self):
        bc = self.root / "bc.pt"
        self._train(bc, 1)
        iql = self.root / "iql.pt"
        summary = train_offline.main([
            "--data", self.pattern, "--split", "train", "--val-split", "dev",
            "--out", str(iql), "--epochs", "1", "--batch", "8", "--model", "tiny",
            "--seed", "3", "--threads", "1", "--objective", "iql", "--init", str(bc),
        ])
        payload = train_offline.load_checkpoint(iql)
        self.assertEqual(payload["objective"], "iql")
        self.assertEqual(payload["training"]["iql"]["expectile"], 0.7)
        self.assertEqual(payload["training"]["iql"]["advantage_cap"], 20.0)
        self.assertEqual(payload["training"]["iql"]["advantage_beta"], 3.0)
        self.assertEqual(payload["training"]["iql"]["return_scale"], 1.0)
        self.assertIsNotNone(payload["critic"])
        for key in ("q1", "q2", "value"):
            self.assertIn(key, payload["critic"])
            self.assertTrue(payload["critic"][key])
        self.assertEqual(summary["objective"], "iql")
        lines = [json.loads(line) for line in
                 train_offline.metrics_path(iql).read_text().splitlines() if line]
        epoch = next(line for line in lines if line.get("event") == "epoch")
        for key in ("q_mean", "v_mean", "q_target_mean"):
            self.assertIsNotNone(epoch[key])
            self.assertTrue(np.isfinite(epoch[key]))


class CliSmokeTests(unittest.TestCase):
    def test_cli_smoke_writes_checkpoint_and_metrics(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            data = SyntheticDataset(root)
            pattern = data.write({
                "train": [make_episode_records("train-a"),
                          make_episode_records("train-b")],
                "dev": [make_episode_records("dev-a", split="dev")],
            })
            out = root / "smoke.pt"
            environment = dict(os.environ)
            environment["PYTHONPATH"] = str(ROOT / "python")
            process = subprocess.run(
                [sys.executable, str(ROOT / "python" / "train_offline.py"),
                 "--data", pattern, "--split", "train", "--val-split", "dev",
                 "--out", str(out), "--smoke", "--model", "tiny", "--batch", "8",
                 "--seed", "7", "--threads", "1"],
                cwd=str(ROOT), env=environment, capture_output=True, text=True,
                timeout=180,
            )
            self.assertEqual(process.returncode, 0, process.stderr)
            self.assertTrue(out.is_file())
            metrics = train_offline.metrics_path(out)
            self.assertTrue(metrics.is_file())
            payload = train_offline.load_checkpoint(out)
            dataset = load_dataset([pattern])
            self.assertEqual(payload["abi"], "v6")
            self.assertEqual(payload["data_manifest"]["digest"], dataset.digest)
            self.assertEqual(payload["model"]["module"], "tiny")
            self.assertTrue(1 <= payload["training"]["epochs"] <= 2)
            lines = [json.loads(line) for line in metrics.read_text().splitlines() if line]
            epochs = [line for line in lines if line.get("event") == "epoch"]
            self.assertTrue(1 <= len(epochs) <= 2)
            self.assertIn("phase_counts", epochs[0])
            self.assertEqual(lines[-1]["event"], "final")
            self.assertEqual(lines[-1]["checkpoint"], str(out))


if __name__ == "__main__":
    unittest.main()
