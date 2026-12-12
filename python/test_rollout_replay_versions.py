"""CPU-only checks for the rollout schema at the replay boundary."""
from pathlib import Path
import tempfile
import unittest

import numpy as np

from train_legend_opd import Rollout, RolloutReplay, V2_FIELDS


def shard(start, rows, version=2):
    rollout = Rollout.allocate(rows, np.empty((rows, 1), np.int16), np.empty((rows, 3), bool),
                               k=2, uses_preview=False, frozen_teacher=False)
    ids = np.arange(start, start + rows)
    for array in vars(rollout).values():
        if isinstance(array, np.ndarray):
            array[:] = ids[:, None] if array.ndim == 2 else ids
    for offset, name in enumerate(V2_FIELDS, 1):
        getattr(rollout, name)[:] += offset
    rollout.episode_id[:] = np.uint64(2**63) + ids.astype(np.uint64)
    rollout.rollout_version = version
    if version == 1:
        for field in V2_FIELDS:
            setattr(rollout, field, None)
    return rollout


class RolloutReplayVersions(unittest.TestCase):
    def test_mixed_orders_use_only_v1_fields(self):
        for versions in ((1, 2), (2, 1)):
            with self.subTest(versions=versions), tempfile.TemporaryDirectory() as folder:
                replay = RolloutReplay(2, 17)
                replay.add_and_sample('a', shard(1, 2, versions[0]))
                sample, sources = replay.add_and_sample('b', shard(3, 5, versions[1]))
                self.assertEqual(sources, [('a', 2), ('b', 3)])
                np.testing.assert_array_equal(sample.actions, sample.obs[:, 0])
                path = Path(folder) / 'mixed.npz'
                sample.save(path)
                for result in (sample, Rollout.load(path)):
                    self.assertEqual(result.rollout_version, 1)
                    self.assertTrue(all(getattr(result, name) is None for name in V2_FIELDS))

    def test_v1_with_stale_array_does_not_leak_it_into_mixed_sample(self):
        old = shard(1, 4, 1)
        old.root_visits = np.ones((4, 2), np.uint16)
        replay = RolloutReplay(2, 17)
        initial, _ = replay.add_and_sample('old', old)
        self.assertIsNone(initial.root_visits)
        sample, _ = replay.add_and_sample('new', shard(5, 4))
        self.assertEqual(sample.rollout_version, 1)
        self.assertTrue(all(getattr(sample, name) is None for name in V2_FIELDS))
        self.assertIsNotNone(old.root_visits)

    def test_v2_metadata_follows_selected_rows_even_with_zero_quota_v1(self):
        replay = RolloutReplay(3, 17)
        replay.add_and_sample('old', shard(9, 2, 1))
        first = shard(0, 5)
        replay.add_and_sample('a', first)
        second = shard(5, 2)
        sample, sources = replay.add_and_sample('b', second)
        self.assertEqual(sources, [('a', 1), ('b', 1)])
        self.assertEqual(sample.rollout_version, 2)
        for field in V2_FIELDS:
            with self.subTest(field=field):
                expected = np.concatenate([getattr(first, field), getattr(second, field)])
                actual = getattr(sample, field)
                self.assertEqual(actual.dtype, expected.dtype)
                np.testing.assert_array_equal(actual, expected[sample.obs[:, 0]])

    def test_bad_v2_metadata_is_rejected_before_replacing_a_shard(self):
        for name, value in [('search_value', None), ('root_visits', np.zeros((4, 1), np.uint16)),
                            ('pv_actions', np.zeros((3, 8), np.int16)), ('episode_id', np.zeros(4, np.int64))]:
            with self.subTest(field=name):
                replay = RolloutReplay(2, 17)
                replay.add_and_sample('first', shard(9, 4))
                replay.add_and_sample('good', shard(1, 4))
                bad = shard(5, 4)
                setattr(bad, name, value)
                with self.assertRaisesRegex(ValueError, name):
                    replay.add_and_sample('bad', bad)
                self.assertEqual([path for path, _ in replay.shards], ['first', 'good'])
