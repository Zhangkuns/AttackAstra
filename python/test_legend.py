"""Check the Legend Python boundary against the linked Godot encounter trace."""

import json
from pathlib import Path
import unittest

import numpy as np

from astrals import Batch, Status


class TestLegend(unittest.TestCase):
    def test_linked_original_replay_through_parallel_batch(self):
        path = Path(__file__).resolve().parents[1] / "tests/legend-linked-oracle.json"
        first, second = json.loads(path.read_text())
        seeds = np.arange(45, 45 + 128, dtype=np.uint64)
        actions = np.full(len(seeds), -1, dtype=np.int32)
        with Batch(seeds, workers=8, scenario="legend") as env:
            obs, mask = env.observe()
            self.assertEqual(obs.shape, (128, 225))
            self.assertEqual(mask.shape, (128, 95))
            idle_obs = obs[1].copy()
            for expected, encounter in ((first, 0), (second, 1)):
                self.assertEqual(obs[0, 2], encounter)
                for frame in expected["frames"][1:]:
                    np.testing.assert_array_equal(np.flatnonzero(mask[0]), frame[2])
                    actions[0] = frame[3]
                    obs, mask, result = env.step(actions)
                    np.testing.assert_array_equal(result[0], [0, 0, 0, Status.OK])
                    self.assertEqual(result[1, 3], Status.SKIPPED)
                    tiles = obs[0, 8:].reshape(31, 7)
                    actual = [row[4] for row in sorted(tiles[(tiles[:, 3] > 0) & (tiles[:, 3] <= 3)],
                                                       key=lambda row: row[3])]
                    self.assertEqual(actual, [unit[2] for unit in frame[4][4][:3] if unit[2]])
                    actual_blocked = sum(1 << tile for tile, row in enumerate(tiles) if row[2])
                    self.assertEqual(actual_blocked, frame[6])
                if encounter == 0:
                    self.assertEqual(obs[0, 0], 1)
                    self.assertEqual(obs[0, 4], sum(first["xp"]))
                    np.testing.assert_array_equal(np.flatnonzero(mask[0]), [94])
                    actions[0] = 0
                    before = obs[0].copy()
                    obs, mask, result = env.step(actions)
                    self.assertEqual(result[0, 3], Status.ILLEGAL_ACTION)
                    np.testing.assert_array_equal(obs[0], before)
                    actions[0] = 94
                    obs, mask, result = env.step(actions)
                    self.assertEqual(result[0, 3], Status.OK)
                    self.assertEqual(obs[0, 4], sum(first["xp"]))
            seeds[0] = 91
            obs, _ = env.reset(seeds, where=(np.arange(len(seeds)) == 0))
            np.testing.assert_array_equal(obs[1], idle_obs)
            self.assertEqual(tuple(obs[0, :3]), (0, 0, 0))
            self.assertEqual(obs[0, 4], 0)


    def test_full_unlock_parallel_draft_and_camp(self):
        seeds = np.arange(45, 45 + 128, dtype=np.uint64)
        trace = Path(__file__).resolve().parents[1] / "tests" / "legend-linked-oracle.json"
        frames = json.loads(trace.read_text())[0]["frames"]
        with (Batch(seeds, workers=1, scenario="legend-full") as serial,
              Batch(seeds, workers=8, scenario="legend-full") as parallel):
            obs, mask = serial.observe()
            self.assertEqual(obs.shape, (128, 448))
            self.assertEqual(mask.shape, (128, 592))
            np.testing.assert_array_equal(obs[:, 0], 4)
            np.testing.assert_array_equal(obs[:, 3], -1)
            for action in (105, 95, 101, 109, *(f[3] for f in frames[1:]), 110, 120, 94):
                # Seed 45 uses the oracle sequence. Other slots take their first
                # legal action, or idle if their episode is over.
                actions = np.where(mask.any(1), mask.argmax(1), -1).astype(np.int32)
                self.assertTrue(mask[0, action], action)
                actions[0] = action
                obs, mask, result = serial.step(actions)
                self.assertEqual(result[0, 3], Status.OK)
                for left, right in zip((obs, mask, result), parallel.step(actions)):
                    np.testing.assert_array_equal(left, right)
            self.assertEqual(tuple(obs[0, :3]), (0, 0, 1))
            self.assertEqual(obs[0, 4], 37)
            self.assertEqual(np.count_nonzero(obs[0, 229:233]), 4)
            before = obs[1:].copy()
            for batch in (serial, parallel):
                obs, _ = batch.reset(seeds, where=np.arange(len(seeds)) == 0)
                self.assertEqual(obs[0, 0], 4)
                np.testing.assert_array_equal(obs[0, 225:], 0)
                np.testing.assert_array_equal(obs[1:], before)


if __name__ == "__main__":
    unittest.main()
