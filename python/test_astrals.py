import json
from pathlib import Path
import unittest

import numpy as np

from astrals import Batch, Status, squire_map_count


class TestBatch(unittest.TestCase):
    def test_original_trace(self):
        for scene, count in (("simple-arena", 840), ("fire-waves", 715)):
            with self.subTest(scene=scene):
                self._trace(scene, count)

    def test_squire_original_trace_through_batch(self):
        count = squire_map_count()
        seeds = np.full(count, 42, dtype=np.uint64)
        take = np.zeros(count, dtype=bool)
        actions = np.full(count, -1, dtype=np.int32)
        path = Path(__file__).resolve().parents[1] / "tests/squire-ruins-traces.jsonl"
        with Batch(seeds, scenario="squire-ruins", maps=np.arange(count)) as env, path.open() as trace:
            frames = 0
            for line in trace:
                m, (ep, step, legal, action, state, wisps) = json.loads(line)
                if step == 0:
                    seeds[m] = 42 + ep
                    take[m] = True
                    _, mask = env.reset(seeds, where=take)
                    take[m] = False
                np.testing.assert_array_equal(np.flatnonzero(mask[m]), legal)
                actions[m] = action
                obs, mask, result = env.step(actions)
                actions[m] = -1
                padded = (wisps + [[-1, 0], [-1, 0]])[:2]
                np.testing.assert_array_equal(obs[m], state[:4] + sum(state[4], []) + sum(padded, []))
                outcome = state[1]
                np.testing.assert_array_equal(result[m],
                    [[0, 1, -1][outcome], outcome != 0, outcome == 0 and step == 255, Status.OK])
                frames += 1
            self.assertEqual(frames, 4356)
            self.assertFalse(mask.any())

    def _trace(self, scene, frames):
        path = Path(__file__).resolve().parents[1] / f"tests/{scene}-traces.jsonl"
        count = 0
        with Batch([42], scenario=scene) as env, path.open() as trace:
            obs, mask = env.observe()
            for line in trace:
                ep, index, legal, action, expected, *wisps = json.loads(line)
                if index == 0:
                    obs, mask = env.reset([42 + ep])
                np.testing.assert_array_equal(np.flatnonzero(mask[0]), legal)
                obs, mask, result = env.step([action])
                state = expected[:4] + sum(expected[4], [])
                if wisps:
                    state += sum((wisps[0] + [[-1, 0], [-1, 0]])[:2], [])
                np.testing.assert_array_equal(obs[0], state)
                outcome = expected[1]
                np.testing.assert_array_equal(
                    result[0], [[0, 1, -1][outcome], outcome != 0, outcome == 0 and index == 255, 0]
                )
                count += 1
        self.assertEqual(count, frames)

    def test_isolation_and_close(self):
        with Batch([42, 43, 2**64 - 1], workers=3) as env:
            obs, mask = env.observe()
            initial = obs.copy()
            self.assertFalse(obs.flags.writeable)
            self.assertFalse(mask.flags.writeable)
            with self.assertRaises(ValueError):
                env.step([2**32, 0, 0])
            with self.assertRaises(ValueError):
                env.reset([2**64, 43, 44])
            obs, _, info = env.step([-1, -2, 0])
            self.assertEqual(list(info[:, 3]), [Status.SKIPPED, Status.ILLEGAL_ACTION, Status.OK])
            np.testing.assert_array_equal(obs[:2], initial[:2])
            self.assertNotEqual(obs[2, 0], initial[2, 0])
            before_reset = obs.copy()
            obs, mask = env.reset([42, 43, 44], [False, True, False])
            np.testing.assert_array_equal(obs[[0, 2]], before_reset[[0, 2]])
            self.assertTrue(mask[1, 0])
        env.close()
        with self.assertRaises(RuntimeError):
            env.observe()

    def test_128_slots_thread_independence(self):
        for scenario in ("simple-arena", "camp-arena", "squire-ruins"):
            with self.subTest(scenario=scenario):
                self._parallel(scenario)

    def _parallel(self, scenario):
        seeds = np.arange(128, dtype=np.uint64) + (2**64 - 128)
        maps = np.arange(128) % squire_map_count() if scenario == "squire-ruins" else None
        with (Batch(seeds, workers=1, scenario=scenario, maps=maps) as serial,
              Batch(seeds, workers=8, scenario=scenario, maps=maps) as parallel):
            obs, mask = serial.observe()
            for expected, actual in zip((obs, mask), parallel.observe()):
                np.testing.assert_array_equal(expected, actual)
            rng = np.random.default_rng(110)
            phases = set()
            for _ in range(120):
                if scenario == "camp-arena":
                    phases.update(obs[:, 24].tolist())
                    draft = obs[:, 24] == 1
                    self.assertEqual(mask[draft, 94:].sum(), 2 * draft.sum())
                    self.assertFalse(mask[draft, :94].any())
                actions = np.where(mask.any(axis=1), (rng.random(mask.shape) * mask).argmax(1), -1)
                obs, mask, result = serial.step(actions)
                for expected, actual in zip((obs, mask, result), parallel.step(actions)):
                    np.testing.assert_array_equal(expected, actual)
                done = ~mask.any(axis=1)
                if done.any():
                    if scenario == "camp-arena":
                        phases.update(obs[:, 24].tolist())
                    obs, mask = serial.reset(seeds, where=done)
                    for expected, actual in zip((obs, mask), parallel.reset(seeds, where=done)):
                        np.testing.assert_array_equal(expected, actual)
            if scenario == "camp-arena":
                self.assertEqual(phases, {0, 1, 2, 3})

    def test_squire_terrain_and_selective_reset(self):
        count = squire_map_count()
        self.assertEqual(count, 12)
        for kwargs in ({}, {"maps": [0]}, {"maps": [0, count]}, {"maps": [0, -1]}):
            with self.assertRaises(ValueError):
                Batch([42, 43], scenario="squire-ruins", **kwargs)
        with self.assertRaises(ValueError):
            Batch([42], maps=[0])
        path = Path(__file__).resolve().parents[1] / "data/squire-ruins-maps.json"
        catalog = json.loads(path.read_text())
        maps = np.arange(count, dtype=np.uint8)[::-1]
        seeds = [42] * count
        with Batch(seeds, scenario="squire-ruins", maps=maps) as env:
            expected_maps = maps.copy()
            maps.fill(0)
            self.assertFalse(env.maps.flags.writeable)
            self.assertFalse(env.tiles.flags.writeable)
            np.testing.assert_array_equal(env.maps, expected_maps)
            for row, m in zip(env.tiles, env.maps):
                np.testing.assert_array_equal(row, [t["pos"] + [int(t["blocked"])] for t in catalog[m]["tiles"]])
            old = env.step([0] * count)[0].copy()
            take = np.arange(count) % 2 == 0
            obs, mask = env.reset([57] * count, where=take)
            np.testing.assert_array_equal(obs[~take], old[~take])
            with Batch([57] * count, scenario="squire-ruins", maps=expected_maps) as fresh:
                new_obs, new_mask = fresh.observe()
                np.testing.assert_array_equal(obs[take], new_obs[take])
                np.testing.assert_array_equal(mask[take], new_mask[take])
            np.testing.assert_array_equal(env.maps, expected_maps)


if __name__ == "__main__":
    unittest.main()
