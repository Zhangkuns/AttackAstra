"""ABI v8 snapshot bridge, exercised through ctypes on a real library.

This is the integration counterpart to the Rust acceptance suite: it proves the
exported symbols are callable with the documented argument types and that the
round trip is byte-exact through the C boundary (not just inside Rust).

The library is located with ``dlsym`` semantics, never ``hasattr``. ``hasattr``
on an unbound ``CDLL`` only sees attributes somebody assigned explicitly, so it
reports False for symbols that *are* exported; that mistake already cost Track C
a silently skipped test.

These tests skip only when no built library exists at all. Once a library is
found, a missing v8 symbol is a **failure**, not a skip: that is the regression
this file is here to catch.
"""

from __future__ import annotations

import ctypes as C
import os
from pathlib import Path
import sys
import unittest

import numpy as np

REPO = Path(__file__).resolve().parents[1]
SO_NAME = {
    "win32": "astrals_sim.dll",
    "darwin": "libastrals_sim.dylib",
}.get(sys.platform, "libastrals_sim.so")

# The isolated build tree first, so this never picks up a stale live artifact.
CANDIDATES = [
    REPO / "target" / "snapshot-a" / "release" / SO_NAME,
    REPO / "target" / "release" / SO_NAME,
]

V8_SYMBOLS = [
    "astrals_v8_legend_layout",
    "astrals_v8_legend_snapshot_len",
    "astrals_v8_legend_snapshot",
    "astrals_v8_legend_restore",
    "astrals_v8_legend_restore_into",
    "astrals_v8_legend_obs_from_snapshot",
    "astrals_v8_legend_unpacked_mask_from_snapshot",
    "astrals_v8_legend_slot_count",
    "astrals_v8_legend_search",
    "astrals_v8_legend_last_error",
    "astrals_legend_fork_battles",
]

LEGEND_FULL_OBS = 448
LEGEND_FULL_ACTIONS = 592
PACKED_MASK_LEN = (LEGEND_FULL_ACTIONS + 7) // 8
RESULT_LEN = 4


def _library_path():
    override = os.environ.get("ASTRALS_SIM_LIBRARY")
    if override:
        path = Path(override)
        return path if path.exists() else None
    for candidate in CANDIDATES:
        if candidate.exists():
            return candidate
    return None


def _symbol(lib, name):
    """Resolve ``name`` the way ``dlsym`` does.

    ``lib[name]`` performs a real lookup and raises for an absent symbol, which
    is the authoritative test. It is deliberately not ``hasattr``.
    """
    return lib[name]


class SnapshotBridge(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        path = _library_path()
        if path is None:
            raise unittest.SkipTest("no built libastrals_sim to exercise")
        cls.path = path
        cls.lib = C.CDLL(str(path))
        # A library without the v8 set is a real failure: it means the artifact
        # is older than the contract this file tests.
        missing = []
        for name in V8_SYMBOLS:
            try:
                _symbol(cls.lib, name)
            except (AttributeError, OSError):
                missing.append(name)
        assert not missing, f"{path} is missing ABI v8 symbols: {missing}"

    def _create(self, seeds, workers=1):
        """A v7 random-roster batch, which is what the tutor uses."""
        lib = self.lib
        lib.astrals_v7_legend_create.argtypes = [C.c_void_p, C.c_size_t, C.c_size_t]
        lib.astrals_v7_legend_create.restype = C.c_void_p
        seed_buf = np.ascontiguousarray(seeds, dtype=np.uint64)
        handle = lib.astrals_v7_legend_create(
            seed_buf.ctypes.data, len(seeds), min(workers, len(seeds))
        )
        self.assertTrue(handle, "create returned a null handle")
        for name, argtypes, restype in (
            ("astrals_v1_legend_observe", [C.c_void_p, C.c_size_t, C.c_void_p, C.c_void_p], C.c_int32),
            (
                "astrals_v1_legend_step",
                [C.c_void_p, C.c_size_t, C.c_void_p, C.c_void_p, C.c_void_p, C.c_void_p],
                C.c_int32,
            ),
            ("astrals_v1_legend_destroy", [C.c_void_p], None),
            ("astrals_v8_legend_snapshot", [C.c_void_p, C.c_size_t, C.c_void_p, C.c_size_t], C.c_size_t),
            ("astrals_v8_legend_restore", [C.c_void_p, C.c_size_t, C.c_size_t], C.c_void_p),
            (
                "astrals_v8_legend_obs_from_snapshot",
                [C.c_void_p, C.c_size_t, C.c_void_p, C.c_void_p],
                C.c_int32,
            ),
            ("astrals_v8_legend_snapshot_len", [], C.c_size_t),
            ("astrals_v8_legend_last_error", [], C.c_int32),
            (
                "astrals_legend_fork_battles",
                [C.c_void_p, C.c_void_p, C.c_size_t, C.c_void_p, C.c_void_p],
                C.c_int32,
            ),
            (
                "astrals_v8_legend_search",
                [C.c_void_p, C.c_size_t, C.c_uint64, C.c_void_p],
                C.c_int32,
            ),
        ):
            fn = getattr(lib, name)
            fn.argtypes, fn.restype = argtypes, restype
        return handle

    def _observe(self, handle, count):
        obs = np.empty((count, LEGEND_FULL_OBS), dtype=np.int16)
        mask = np.empty((count, LEGEND_FULL_ACTIONS), dtype=np.uint8)
        code = self.lib.astrals_v1_legend_observe(
            handle, count, obs.ctypes.data, mask.ctypes.data
        )
        self.assertEqual(code, 0, "observe failed")
        return obs, mask

    def _step(self, handle, count, actions):
        actions_buf = np.ascontiguousarray(actions, dtype=np.int32)
        result = np.empty((count, RESULT_LEN), dtype=np.int8)
        obs = np.empty((count, LEGEND_FULL_OBS), dtype=np.int16)
        mask = np.empty((count, LEGEND_FULL_ACTIONS), dtype=np.uint8)
        code = self.lib.astrals_v1_legend_step(
            handle,
            count,
            actions_buf.ctypes.data,
            result.ctypes.data,
            obs.ctypes.data,
            mask.ctypes.data,
        )
        self.assertEqual(code, 0, "step failed")
        return obs, mask, result

    def _drive_into_battle(self, handle, count=1):
        """Advance slot 0 to the first battle phase, driving every slot in step.

        A v7 random-roster batch already holds the three drafted champions, so the
        first exposed decision is the captain pick. `observe`/`step` always take
        the whole batch, so `count` must equal the handle's slot count.
        """
        for _ in range(8):
            obs, mask = self._observe(handle, count)
            if int(obs[0, 0]) == 0:
                self.assertGreater(int(mask[0].sum()), 1, "battle must offer legal actions")
                return obs[0], mask[0]
            before = obs[0].copy()
            actions = [int(np.argmax(mask[row])) for row in range(count)]
            self._step(handle, count, actions)
            obs, _ = self._observe(handle, count)
            assert not np.array_equal(obs[0], before), "draft step did not advance the state"
        self.fail("never reached the battle phase")

    def _snapshot(self, handle, slot=0):
        size = int(self.lib.astrals_v8_legend_snapshot_len())
        self.assertGreater(size, 0)
        buf = np.empty(size, dtype=np.uint8)
        written = int(self.lib.astrals_v8_legend_snapshot(handle, slot, buf.ctypes.data, size))
        self.assertEqual(written, size, f"snapshot failed ({int(self.lib.astrals_v8_legend_last_error())})")
        return buf.tobytes()

    # -- tests ---------------------------------------------------------------

    def test_header_and_fixed_size(self):
        handle = self._create([11])
        try:
            data = self._snapshot(handle)
        finally:
            self.lib.astrals_v1_legend_destroy(handle)
        self.assertEqual(len(data), int(self.lib.astrals_v8_legend_snapshot_len()))
        self.assertEqual(data[:8], b"ASTRSNAP")
        self.assertEqual(int.from_bytes(data[8:10], "little"), 1, "version")
        self.assertEqual(int.from_bytes(data[10:12], "little"), LEGEND_FULL_OBS, "obs width")
        self.assertEqual(int.from_bytes(data[22:24], "little"), 24, "header length")

    def test_short_and_corrupt_buffers_are_rejected_not_crashed(self):
        handle = self._create([5])
        try:
            data = self._snapshot(handle)
            # cap too small: 0 returned, nothing written, reason reported.
            small = np.zeros(16, dtype=np.uint8)
            written = int(
                self.lib.astrals_v8_legend_snapshot(handle, 0, small.ctypes.data, small.size)
            )
            self.assertEqual(written, 0, "a short destination must report 0")
            self.assertEqual(int(self.lib.astrals_v8_legend_last_error()), -3)
        finally:
            self.lib.astrals_v1_legend_destroy(handle)

        # A zero length is an argument error (-1); a non-empty buffer that fails
        # validation is a snapshot error (-4). Both must return null, never crash.
        for bad, expected, label in (
            (data[:-1], -4, "truncated"),
            (data + b"\x00", -4, "trailing byte"),
            (b"", -1, "empty"),
            (b"XXXXXXXX" + data[8:], -4, "bad magic"),
            (data[:23], -4, "short header"),
        ):
            handle = self.lib.astrals_v8_legend_restore(bad, len(bad), 1)
            self.assertFalse(handle, f"{label} buffer was accepted")
            self.assertEqual(
                int(self.lib.astrals_v8_legend_last_error()),
                expected,
                f"{label} reported the wrong reason",
            )

    def test_round_trip_matches_observe_and_packed_mask_is_msb(self):
        source = self._create([21])
        try:
            expect_obs, expect_mask = self._drive_into_battle(source)
            data = self._snapshot(source)
        finally:
            self.lib.astrals_v1_legend_destroy(source)

        restored = self.lib.astrals_v8_legend_restore(data, len(data), 1)
        self.assertTrue(restored, "restore returned a null handle")
        try:
            got_obs, got_mask = self._observe(restored, 1)
            np.testing.assert_array_equal(got_obs[0], expect_obs)
            np.testing.assert_array_equal(got_mask[0], expect_mask)

            # The v8 obs export packs MSB-first, so unpacking with bitorder="big"
            # must reproduce the byte-per-action mask exactly.
            packed = np.zeros(PACKED_MASK_LEN, dtype=np.uint8)
            v8_obs = np.zeros(LEGEND_FULL_OBS, dtype=np.int16)
            code = self.lib.astrals_v8_legend_obs_from_snapshot(
                data, len(data), v8_obs.ctypes.data, packed.ctypes.data
            )
            self.assertEqual(code, 0, "obs_from_snapshot failed")
            np.testing.assert_array_equal(v8_obs, expect_obs)
            # `observe` returns 0/1 flags, so compare against the same form.
            per_action = (expect_mask != 0).astype(np.uint8)
            unpacked_big = np.unpackbits(packed, bitorder="big")[:LEGEND_FULL_ACTIONS]
            np.testing.assert_array_equal(unpacked_big, per_action)
            unpacked_little = np.unpackbits(packed, bitorder="little")[:LEGEND_FULL_ACTIONS]
            self.assertFalse(
                np.array_equal(unpacked_little, per_action),
                "the packed mask matched under little-endian unpacking too; "
                "this state cannot pin the bit order",
            )

            # Re-snapshotting the restored campaign must reproduce the bytes.
            self.assertEqual(self._snapshot(restored), data)
        finally:
            self.lib.astrals_v1_legend_destroy(restored)

    def test_restore_into_reuses_a_batch(self):
        bank = self._create([31, 32])
        try:
            # Both slots are driven together: `observe`/`step` operate on the
            # whole batch, so a count of 1 is only valid for a 1-slot handle.
            self._drive_into_battle(bank, count=2)
            # Advance only slot 0, so the two slots hold different positions.
            _, mask = self._observe(bank, 2)
            legal = int(np.argmax(mask[0]))
            self._step(bank, 2, [legal, -1])
            data = self._snapshot(bank, 0)

            lib = self.lib
            lib.astrals_v8_legend_restore_into.argtypes = [
                C.c_void_p,
                C.c_size_t,
                C.c_void_p,
                C.c_size_t,
            ]
            lib.astrals_v8_legend_restore_into.restype = C.c_int32
            buf = np.frombuffer(data, dtype=np.uint8)
            code = lib.astrals_v8_legend_restore_into(bank, 0, buf.ctypes.data, buf.size)
            self.assertEqual(code, 0, f"restore_into failed ({lib.astrals_v8_legend_last_error()})")
            self.assertEqual(self._snapshot(bank, 0), data)
        finally:
            self.lib.astrals_v1_legend_destroy(bank)

    def test_fork_battles_seeds_independent_futures(self):
        source = self._create([41])
        try:
            self._drive_into_battle(source)
            data = self._snapshot(source)
            expect_obs, expect_mask = self._observe(source, 1)
        finally:
            self.lib.astrals_v1_legend_destroy(source)

        restored = self.lib.astrals_v8_legend_restore(data, len(data), 1)
        self.assertTrue(restored)
        rows = 4
        destination = self._create([0, 0, 0, 0], workers=1)
        try:
            indices = np.zeros(rows, dtype=np.uintp)
            seeds = np.ascontiguousarray(
                np.arange(rows, dtype=np.uint64) * 0x9E3779B97F4A7C15 + 7
            )
            code = self.lib.astrals_legend_fork_battles(
                destination, restored, rows, indices.ctypes.data, seeds.ctypes.data
            )
            self.assertEqual(code, 0, f"fork_battles failed ({self.lib.astrals_v8_legend_last_error()})")

            # Every fork starts from the identical realized position...
            obs, mask = self._observe(destination, rows)
            for row in range(rows):
                np.testing.assert_array_equal(obs[row], expect_obs[0], err_msg=f"fork row {row} obs")
                np.testing.assert_array_equal(mask[row], expect_mask[0], err_msg=f"fork row {row} mask")

            # ...but each row carries a different future RNG state, which the
            # snapshot exposes directly. Comparing snapshots is a stronger and
            # less brittle check than stepping one action: the very first action
            # is often deterministic, so a single step may legitimately agree.
            row_snapshots = [self._snapshot(destination, row) for row in range(rows)]
            self.assertEqual(
                len(set(row_snapshots)), rows, "fork rows must differ in their future RNG state"
            )
            # The realized position is still the source's; only the future RNG
            # differs, so the CRC (which covers the payload) legitimately differs
            # while magic/version/width/length/header-len must all match.
            for index, row_snapshot in enumerate(row_snapshots):
                self.assertEqual(len(row_snapshot), len(data), f"row {index} size")
                self.assertEqual(
                    row_snapshot[:16],
                    data[:16],
                    f"row {index} magic/version/width/payload-length must match the source",
                )
                self.assertEqual(
                    row_snapshot[20:24], data[20:24], f"row {index} flags/header-len"
                )

            # Forking twice with the same seed must reproduce an identical row.
            same = np.zeros(rows, dtype=np.uintp)
            one_seed = np.full(rows, 123, dtype=np.uint64)
            self.assertEqual(
                self.lib.astrals_legend_fork_battles(
                    destination, restored, rows, same.ctypes.data, one_seed.ctypes.data
                ),
                0,
            )
            repeated = [self._snapshot(destination, row) for row in range(rows)]
            self.assertEqual(
                len(set(repeated)), 1, "the same fork seed must give the same row"
            )
            self.assertNotEqual(
                repeated[0], row_snapshots[0], "a different fork seed must change the row"
            )
        finally:
            self.lib.astrals_v1_legend_destroy(destination)
            self.lib.astrals_v1_legend_destroy(restored)

    def test_search_is_deterministic_across_a_round_trip(self):
        source = self._create([51])
        try:
            self._drive_into_battle(source)
            live = np.empty(1, dtype=np.int32)
            self.assertEqual(
                self.lib.astrals_v8_legend_search(source, 1, 0x5EED, live.ctypes.data), 0
            )
            data = self._snapshot(source)
        finally:
            self.lib.astrals_v1_legend_destroy(source)

        restored = self.lib.astrals_v8_legend_restore(data, len(data), 1)
        self.assertTrue(restored)
        try:
            again = np.empty(1, dtype=np.int32)
            self.assertEqual(
                self.lib.astrals_v8_legend_search(restored, 1, 0x5EED, again.ctypes.data), 0
            )
            self.assertEqual(int(live[0]), int(again[0]))
            self.assertGreaterEqual(int(live[0]), 0, "search should return an action mid-battle")
        finally:
            self.lib.astrals_v1_legend_destroy(restored)


if __name__ == "__main__":
    unittest.main()
