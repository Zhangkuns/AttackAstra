"""Campaign evaluation and demonstration isolation for Legend imitation."""

import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch

from legend_cohort import COHORT, EPISODES, SEED_BASE, cohort_seeds
import train_legend_imitation as imitation
import train_ppo


class CampaignTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.data = Path(directory.name) / "demo.jsonl"
        self.argv = ["train_legend_imitation.py", str(self.data), "--out", str(self.data.with_suffix(".pt")),
                     "--epochs", "1", "--threads", "1"]

    def write_demo(self, seed):
        row = dict(observation=[0] * imitation.SCENARIOS["legend-full"], action=0, legal=[0, 1])
        self.data.write_text(json.dumps(dict(seed=seed, cleared=0, steps=1, decisions=[row])) + "\n")

    def test_no_custom_seed_or_retired_eval_size(self):
        for flags in (["--eval-seed", "1"], ["--eval-episodes", "256"]):
            with self.subTest(flags=flags), patch("sys.argv", self.argv + flags), patch("sys.stderr"), \
                    self.assertRaises(SystemExit):
                imitation.main()

    def test_smoke_still_rejects_last_held_out_seed(self):
        self.write_demo(cohort_seeds()[-1])
        with patch("sys.argv", self.argv + ["--eval-episodes", "1"]), \
                self.assertRaisesRegex(ValueError, "overlapping demonstration"):
            imitation.main()

    def test_full_cohort_by_default(self):
        self.write_demo(SEED_BASE - 1)
        with patch("sys.argv", self.argv), patch("builtins.print") as output, \
                patch("eval_legend_model.evaluate_campaigns", return_value=({"episodes": EPISODES}, [])) as evaluate:
            imitation.main()
        evaluate.assert_called_once()
        self.assertEqual(evaluate.call_args.args[1], cohort_seeds())
        summary = json.loads(output.call_args.args[0])
        self.assertEqual(summary["cohort"], COHORT)
        self.assertFalse(summary["smoke"])
        with patch("builtins.print"), patch("eval_legend_model.evaluate_campaigns", return_value=({}, [])) as evaluate:
            train_ppo.evaluate_checkpoint(self.data.with_suffix('.pt'), None, None, 1, 1024)
        self.assertEqual(evaluate.call_args.args[1], cohort_seeds())

    def test_legacy_ppo_defaults_follow_scenario(self):
        self.assertEqual(train_ppo.evaluation_range('simple-arena', None, None), (512, 1 << 40))
        self.assertEqual(train_ppo.evaluation_range('legend-full', None, None), (EPISODES, SEED_BASE))
        with self.assertRaises(ValueError):
            train_ppo.evaluation_range('legend-full', 256, None)

    def test_smoke_uses_random_roster_evaluator(self):
        self.write_demo(SEED_BASE + EPISODES)
        with patch("sys.argv", self.argv + ["--eval-episodes", "1"]), patch("builtins.print") as output:
            imitation.main()
        summary = json.loads(output.call_args.args[0])
        self.assertTrue(summary["smoke"])
        self.assertIsNone(summary["cohort"])
        self.assertEqual(summary["episodes"], 1)
        self.assertTrue(summary["greedy"])
        self.assertEqual(summary["search_expansions"], 0)

    def test_legacy_embeddings_use_missing_ids_without_changing_observation(self):
        model = imitation.make_policy("legend-full", "mlp")
        obs = torch.zeros(1, imitation.SCENARIOS["legend-full"], dtype=torch.long)
        obs[0, 3], obs[0, 11] = 50, 47
        original = obs.clone()
        legal = torch.ones(1, imitation.ACTION_COUNTS["legend-full"], dtype=torch.bool)
        actual = train_ppo.CampaignPolicy(model)(obs, legal)["logits"]
        self.assertTrue(torch.equal(original, obs))
        obs[0, 3], obs[0, 11] = -1, 0
        expected, _ = model(obs, legal)
        torch.testing.assert_close(actual, expected)


if __name__ == "__main__":
    unittest.main()
