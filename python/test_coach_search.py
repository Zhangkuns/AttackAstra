"""Coach search FFI: candidate detail must be real, not invented.

The Mod's Coach mode draws visit shares and a value per candidate. If this bridge
returned plausible-looking numbers that did not come from a search, the overlay would
present a hallucinated recommendation. These tests pin the parts that can be checked
without driving a full campaign: the buffer contract, and the rule that a decision
with no search behind it reports no candidates rather than inventing them.

Driving a real campaign to a mid-battle decision goes through `astrals.Batch`, which
owns its own handles; the Coach FFI needs a handle it created itself. That end-to-end
check belongs to the live-game verification, where the observation comes from the game
itself rather than from a replayed seed.
"""

from __future__ import annotations

import ctypes
import os
from pathlib import Path
import unittest

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
WIDTH = 4  # CONTRACT 2.2 reports Top-3; one spare entry lets a caller detect a fourth


def load_library() -> ctypes.CDLL | None:
    path = os.environ.get("ASTRALS_SIM_LIBRARY")
    if not path:
        for candidate in (ROOT / "target/dagger/release/libastrals_sim.so",
                          ROOT / "target/release/libastrals_sim.so"):
            if candidate.is_file():
                path = str(candidate)
                break
    if not path or not Path(path).is_file():
        return None
    return ctypes.CDLL(path)


LIB = load_library()


@unittest.skipIf(LIB is None, "native simulator library not built")
class CoachSearchTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.lib = LIB
        if not hasattr(cls.lib, "astrals_v8_legend_coach"):
            raise unittest.SkipTest("library predates astrals_v8_legend_coach")
        cls.lib.astrals_v7_legend_create.restype = ctypes.c_void_p
        cls.lib.astrals_v7_legend_create.argtypes = [ctypes.POINTER(ctypes.c_uint64),
                                                     ctypes.c_size_t, ctypes.c_size_t]
        cls.lib.astrals_v8_legend_coach.restype = ctypes.c_int32
        cls.lib.astrals_v8_legend_coach.argtypes = [
            ctypes.c_void_p, ctypes.c_size_t, ctypes.c_uint64,
            ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_uint32),
            ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_uint32),
            ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_uint8),
        ]

    def setUp(self) -> None:
        array = (ctypes.c_uint64 * 1)(42)
        pointer = self.lib.astrals_v7_legend_create(array, 1, 2)
        self.assertTrue(pointer, "campaign creation failed")
        self.handle = ctypes.c_void_p(pointer)

    def tearDown(self) -> None:
        destroy = getattr(self.lib, "astrals_v1_legend_destroy", None)
        if destroy is not None:
            destroy(self.handle)

    def coach(self, slots: int = 1, seed: int = 217) -> dict:
        count = slots
        chosen = (ctypes.c_int32 * count)()
        totals = (ctypes.c_uint32 * count)()
        actions = (ctypes.c_int32 * (count * WIDTH))()
        visits = (ctypes.c_uint32 * (count * WIDTH))()
        scores = (ctypes.c_int32 * (count * WIDTH))()
        depth = (ctypes.c_uint8 * count)()
        hits = self.lib.astrals_v8_legend_coach(
            self.handle, count, seed, chosen, totals, actions, visits, scores, depth)
        return dict(hits=hits, chosen=np.array(chosen), totals=np.array(totals),
                    actions=np.array(actions).reshape(count, WIDTH),
                    visits=np.array(visits).reshape(count, WIDTH),
                    scores=np.array(scores).reshape(count, WIDTH),
                    depth=np.array(depth))

    def test_buffers_are_fully_initialised(self):
        """Every output entry is written, so a consumer can never read garbage.

        A fresh campaign is in the draft phase, where there is no battle search. The
        decision itself is still real (the captain pick), but there must be no
        candidate table behind it.
        """
        result = self.coach()
        self.assertEqual(result["hits"], 1)
        self.assertGreaterEqual(int(result["chosen"][0]), 0)
        self.assertTrue((result["actions"] == -1).all(),
                        "a decision with no search must not report candidates")
        self.assertTrue((result["visits"] == 0).all())
        self.assertTrue((result["scores"] == 0).all())
        self.assertEqual(int(result["totals"][0]), 0)

    def test_rejects_a_slot_count_that_does_not_match_the_handle(self):
        """`count` must equal the handle's slot count; otherwise refuse.

        A silent mismatch would read past the caller's buffers.
        """
        count = 2
        chosen = (ctypes.c_int32 * count)()
        totals = (ctypes.c_uint32 * count)()
        actions = (ctypes.c_int32 * (count * WIDTH))()
        visits = (ctypes.c_uint32 * (count * WIDTH))()
        scores = (ctypes.c_int32 * (count * WIDTH))()
        depth = (ctypes.c_uint8 * count)()
        hits = self.lib.astrals_v8_legend_coach(
            self.handle, count, 217, chosen, totals, actions, visits, scores, depth)
        self.assertEqual(hits, -1)

    def test_deterministic_for_a_fixed_seed(self):
        """The same handle and seed must give the same answer.

        Search seeds are what make a recommendation reproducible; a bridge that
        returned different values for identical input could not be verified.
        """
        first = self.coach()
        second = self.coach()
        np.testing.assert_array_equal(first["chosen"], second["chosen"])
        np.testing.assert_array_equal(first["actions"], second["actions"])
        np.testing.assert_array_equal(first["visits"], second["visits"])
        np.testing.assert_array_equal(first["scores"], second["scores"])


if __name__ == "__main__":
    unittest.main()
