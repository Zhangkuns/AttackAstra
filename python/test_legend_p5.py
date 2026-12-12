"""Regression tests for Legend P5 student-state teacher queries."""

from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from legend_cohort import COHORT, EPISODES, SEED_BASE, cohort_seeds
import legend_p5 as p5
from legend_p5 import (
    ACTION_COUNT, BATTLE, CAMP, CORRECTION, OBS_FIELDS, PROFILES, REGULAR, Recorder,
    opd_battle_counts,
)


class CampaignTests(unittest.TestCase):
    argv = ["legend_p5.py", "fit", "--opd-only", "--opd", "unused", "--out", "unused"]

    def test_default_cohort_and_smoke_prefix(self):
        for count in (EPISODES, 2):
            flags = [] if count == EPISODES else ["--eval-episodes", str(count)]
            with self.subTest(count=count), patch("sys.argv", self.argv + flags), \
                    patch.object(p5, "fit") as fit, patch.object(p5, "emit"), \
                    patch.object(p5, "evaluate_campaigns", return_value=({"episodes": count}, [])) as evaluate:
                p5.main()
                result = p5.evaluate(None, fit.call_args.args[0], "original")
                self.assertEqual(evaluate.call_args.args[1], cohort_seeds()[:count])
                self.assertEqual(result["metrics"]["cohort"], COHORT if count == EPISODES else None)
                self.assertEqual(result["metrics"]["smoke"], count != EPISODES)

    def test_retired_budget_rejected(self):
        with patch("sys.argv", self.argv + ["--dev-episodes", "256"]), patch("sys.stderr"), \
                self.assertRaises(SystemExit):
            p5.main()

    def test_collection_and_reused_shards_exclude_whole_cohort(self):
        registry = p5.seed_registry()
        protected = p5.protected_seeds()
        for split in ("train", "acceptance-v2"):
            self.assertIn(registry[split][0], protected)
        with patch.dict(PROFILES, opd=SEED_BASE), self.assertRaisesRegex(ValueError, "overlap"):
            p5.collect(SimpleNamespace(mode="opd", episodes=1))
        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp) / "demo-000000.npz").touch()
            meta = dict(settings=dict(mode="demo"), rows=[dict(seed=cohort_seeds()[-1])])
            with patch.object(p5, "read_shard", return_value=(meta, {})), \
                    self.assertRaisesRegex(ValueError, "inconsistent shard"):
                p5.load_training_data(Path(tmp), "demo")


class DisagreeingTeacher:
    def teacher_actions(self, queries, decisions, battle_actions):
        if not queries[0]:
            raise AssertionError("unexpected teacher query")
        return np.array([1])

    def paired_battle_rollouts_batch(self, slots, first, second, seeds, max_steps):
        return np.tile([[[-1, 1], [1, 1]]], (len(slots), 1, 1))


class RecorderTests(unittest.TestCase):
    def record_campaign(self, recorder):
        env = DisagreeingTeacher()
        seed = PROFILES["opd"]  # Prespecified for paired rollouts.
        seeds = np.array([seed], dtype=np.uint64)
        active = np.array([True])
        decisions = np.array([0])
        actions = np.array([0])
        legal = np.zeros((1, ACTION_COUNT), dtype=bool)
        legal[0, :2] = True
        obs = np.zeros((1, OBS_FIELDS), dtype=np.int16)
        phase = np.array([0])

        for encounter in range(12):
            obs[0, 0] = CAMP
            recorder(env, seeds, active, decisions, phase, obs, legal, actions)
            decisions[0] += 1
            obs[0, :3] = BATTLE, *divmod(encounter, 3)
            for ordinal in range(24):
                phase[0] = ordinal
                legal[0, 1] = ordinal != 5  # Forced actions never receive OPD labels.
                recorder(env, seeds, active, decisions, phase, obs, legal, actions)
                decisions[0] += 1
            legal[0, 1] = True

        rows = [{"seed": seed, "decisions": int(decisions[0])}]
        arrays = recorder.arrays(rows)
        return arrays, opd_battle_counts(rows, arrays, recorder.branches)

    def test_default_opd_renews_query_and_pair_quotas_for_all_twelve_battles(self):
        recorder = Recorder("opd")
        arrays, counts = self.record_campaign(recorder)
        for battle in range(1, 13):
            with self.subTest(battle=battle):
                self.assertEqual(counts[str(battle)], dict(
                    battle_rows=24, correction_queries=9, correction_labels=9,
                    regular_labels=3, branch_pairs=8,
                ))
                start = (battle - 1) * 25
                self.assertEqual(arrays["kind"][start], 0)  # Camp.
                self.assertNotIn(CORRECTION, arrays["kind"][start + 1:start + 3])
                self.assertEqual(arrays["kind"][start + 6], 0)  # Forced action.
        self.assertTrue((arrays["actual"] == 0).all())
        self.assertTrue((arrays["target"][np.isin(arrays["kind"], (CORRECTION, REGULAR))] == 1).all())
        roots = {branch["index"] for branch in recorder.branches}
        self.assertEqual(len(roots), 12)

    def test_legacy_uses_campaign_quotas_and_first_battle_corrections(self):
        _, counts = self.record_campaign(Recorder("opd", opd_scope="legacy"))
        self.assertEqual(counts["1"], dict(battle_rows=24, correction_queries=9,
                                           correction_labels=9, regular_labels=3, branch_pairs=8))
        for battle in range(2, 13):
            with self.subTest(battle=battle):
                self.assertEqual(counts[str(battle)], dict(
                    battle_rows=24, correction_queries=0, correction_labels=0,
                    regular_labels=0, branch_pairs=0,
                ))


if __name__ == "__main__":
    unittest.main()
