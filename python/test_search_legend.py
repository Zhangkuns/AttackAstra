import io
import json
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import patch

import search_legend as search
from legend_cohort import COHORT, EPISODES, cohort_seeds


def fake_evaluate(model, seeds, **kwargs):
    rows = [dict(seed=seed, result="defeat", cleared=0, truncated=False) for seed in seeds]
    return dict(episodes=len(rows), seconds=1, decisions=len(rows)), rows


class SearchCliTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.out = self.root / "search.json"

    def invoke(self, *options):
        argv = ["search_legend.py", "--checkpoint", "model.pt", "--out", str(self.out), *options]
        with (patch("sys.argv", argv), redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()),
              patch.object(search.torch, "set_num_threads"), patch.object(search, "load_checkpoint"),
              patch.object(search, "checkpoint_model"), patch.object(search, "PPOPolicy"),
              patch.object(search, "evaluate_campaigns", side_effect=fake_evaluate) as evaluate,
              patch("legend_tree_search.Inference"),
              patch("legend_tree_search.evaluate_search",
                    side_effect=lambda model, payload, seeds, *_: fake_evaluate(model, seeds)) as tree):
            search.main()
        greedy = [list(call.args[1]) for call in evaluate.call_args_list]
        searched = [list(call.args[2]) for call in tree.call_args_list]
        return greedy, searched, json.loads(self.out.read_text())

    def test_default_pairs_search_and_greedy_on_full_ordered_cohort(self):
        greedy, searched, report = self.invoke("--batch-size", "256")
        self.assertEqual(greedy, [cohort_seeds()])
        self.assertEqual(searched, greedy)
        self.assertEqual(report["cohort"], COHORT)
        self.assertEqual(list(report["splits"]), [COHORT])
        self.assertEqual(report["overall"]["exact_row_matches"], EPISODES)

    def test_reuse_greedy_rows_by_seed_for_custom_diagnostic(self):
        path = self.root / "eval-best-diagnostic-rows.jsonl"
        options = ("--greedy-dir", str(self.root), "--seed", "41", "--episodes", "2", "--sims", "0")
        for seeds in ([42], [42, 41, 41]):
            _, rows = fake_evaluate(None, seeds)
            path.write_text("".join(json.dumps(row) + "\n" for row in rows))
            with self.assertRaises(SystemExit):
                self.invoke(*options)
        _, rows = fake_evaluate(None, [42, 41])
        path.write_text("".join(json.dumps(row) + "\n" for row in rows))
        greedy, searched, report = self.invoke(*options)
        self.assertEqual(greedy, [[41, 42]])
        self.assertEqual(searched, [])
        self.assertIsNone(report["cohort"])
        self.assertEqual(report["overall"]["exact_row_matches"], 2)

    def test_no_legacy_splits_or_256_episodes(self):
        for options in [("--episodes", "256"), ("--split", "dev2"),
                        ("--preregistration", "unused.json", "--split", "final")]:
            with self.subTest(options=options), self.assertRaises(SystemExit) as error:
                self.invoke(*options)
            self.assertEqual(error.exception.code, 2)


if __name__ == "__main__":
    unittest.main()
