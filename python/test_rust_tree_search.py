"""Parity checks and a CPU-only benchmark for the optional native search path."""
import argparse
from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
from statistics import median
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch

from astrals import Batch, NativeTreeSearch
from eval_legend_model import BATTLE, MAX_BATTLE_ACTIONS, MAX_DECISIONS
from legend_tree_search import Advisor, Inference, Root
from train_legend_opd import REWARD, build_model_and_teacher


REPO = Path(__file__).resolve().parents[1]
SEED_BASE = 99_000_000_100_000
MODES = {"baseline": ("1", "1"), "compact": ("1", "0"), "native": ("0", "0")}


@contextmanager
def backend(mode):
    disable_rust, disable_compact = MODES[mode]
    with patch.dict(os.environ, ASTRA_DISABLE_RUST_SEARCH=disable_rust,
                    ASTRA_DISABLE_COMPACT_PREVIEWS=disable_compact):
        yield


def settings(k, sims, *, leaf_critic="battle", battle_limit=MAX_BATTLE_ACTIONS):
    return SimpleNamespace(k=k, sims=sims, strength=0.06, min_visits=4, tau=0.9,
                           search_seed=SEED_BASE, max_battle_actions=battle_limit,
                           max_decisions=MAX_DECISIONS, leaf_critic=leaf_critic)


def enter_battle(env):
    obs, legal = env.observe()
    decisions = np.zeros(len(obs), dtype=np.uint32)
    actions = np.full(len(obs), -1, dtype=np.int32)
    for _ in range(16):
        pending = obs[:, 0] != BATTLE
        if not pending.any():
            return obs, legal, decisions
        actions.fill(-1)
        actions[pending] = legal[pending].argmax(axis=1)
        obs, legal, result = env.step(actions)
        if (result[pending, 3] != 0).any():
            raise AssertionError("draft fixture must reach a battle")
        decisions[pending] += 1
    raise AssertionError("draft fixture exhausted")


def stats(advisor):
    return {key: int(advisor.stats[key]) for key in NativeTreeSearch.stats_names}


def signatures(roots, cfg):
    return [([edge.visits for edge in root.edges], [edge.total for edge in root.edges],
             root.choose(cfg), *root.policy_target(cfg.strength), [e.variance for e in root.edges],
             root.pv_actions, root.pv_length) for root in roots]


class NativeParity(unittest.TestCase):
    def setUp(self):
        self.env = Batch([SEED_BASE + i for i in range(8)], workers=2, scenario="legend-full-random")
        self.addCleanup(self.env.close)
        if not NativeTreeSearch.supported(self.env):
            self.skipTest("native tree search requires a rebuilt simulator")
        self.obs, self.legal, self.decisions = enter_battle(self.env)

    def test_compact_previews_order_and_duplicates(self):
        rows = np.array([7, 3, 1, 3, 0, 2, 5, 4], dtype=np.intp)
        mask = np.zeros(len(self.obs), dtype=bool)
        mask[rows] = True
        expected = self.env.battle_previews(active_mask=mask)[rows]
        self.assertTrue(expected.any())
        with backend("compact"):
            np.testing.assert_array_equal(self.env.battle_previews_slots(rows), expected)
            self.assertEqual(self.env.battle_previews_slots([]).shape, (0, 592, 10))
            for invalid in ([-1], [len(self.obs)]):
                with self.assertRaises(ValueError):
                    self.env.battle_previews_slots(invalid)

    def test_real_checkpoint_search_parity(self):
        checkpoint = Path(os.environ.get("ASTRA_NATIVE_PARITY_CHECKPOINT", REPO / ".local/offline-training/p7-p2-ablation/dagger-exiter-revkl-ctrl-v1/best.pt"))
        if not checkpoint.is_file():
            self.skipTest("set ASTRA_NATIVE_PARITY_CHECKPOINT to the EntityV2 checkpoint")
        threads = torch.get_num_threads()
        self.addCleanup(torch.set_num_threads, threads)
        torch.set_num_threads(1)
        _, model, _ = build_model_and_teacher(SimpleNamespace(init=checkpoint, frozen_teacher=False), "cpu")
        model.eval()
        for count, sims, head, limit in [(8, 32, "battle", MAX_BATTLE_ACTIONS), (4, 128, "outside", 4)]:
            with self.subTest(batch=count, sims=sims, head=head):
                cfg = settings(4, sims, leaf_critic=head, battle_limit=limit)
                slots = np.arange(count)
                infer = Inference(model, "cpu", count, use_fast=False)
                logits, _ = infer(self.env, self.obs, self.legal, slots)
                results = []
                for mode in MODES:
                    with backend(mode), Batch(np.zeros(count, dtype=np.uint64), workers=2,
                                               scenario="legend-full-random") as scratch:
                        roots = [Root(i, self.obs[i], self.legal[i], logits[i, self.legal[i]],
                                      cfg, 0, self.decisions[i]) for i in slots]
                        advisor = Advisor(scratch, count, infer, REWARD, cfg)
                        self.assertEqual(advisor._native is not None, mode == "native")
                        advisor.search_roots(self.env, roots)
                        results.append((signatures(roots, cfg), stats(advisor)))
                expected, expected_stats = results[0]
                self.assertGreater(expected_stats["leaf_evaluations"], 0)
                for actual, actual_stats in results[1:]:
                    self.assertEqual(actual_stats, expected_stats)
                    for signature, reference in zip(actual, expected, strict=True):
                        visits, totals, action, ids, target, variances, path, length = signature
                        self.assertEqual(visits, reference[0])
                        np.testing.assert_allclose(totals, reference[1], atol=1e-6, rtol=0)
                        self.assertEqual(action, reference[2])
                        np.testing.assert_array_equal(ids, reference[3])
                        np.testing.assert_allclose(target, reference[4], atol=1e-6, rtol=0)
                        np.testing.assert_allclose(variances, reference[5], atol=1e-6, rtol=0)
                        np.testing.assert_array_equal(path, reference[6])
                        self.assertEqual(length, reference[7])
                        self.assertEqual(path[0], action)
                        self.assertTrue((path[length:] == -1).all())


class DeterministicInference:
    preview = True
    # Position-independent fixed logits ensure no accelerator or random-draw time
    # contaminates the timings. The preview array is still generated in each mode.
    prior = np.sin(np.arange(592, dtype=np.float32)) * np.float32(0.25)

    def eval_packed(self, obs, legal, preview):
        logits = np.where(legal, self.prior, np.float32(-np.inf))
        values = np.zeros((len(obs), 2), dtype=np.float32)
        return logits, values

    def __call__(self, env, obs, legal, slots, *, return_previews=False):
        preview = env.battle_previews_slots(slots)
        logits, values = self.eval_packed(obs[slots], legal[slots], preview)
        return (logits, values, preview) if return_previews else (logits, values)


def probe(batch, cap, k, workers, mode):
    cfg = settings(k, 128)
    with backend(mode), Batch(np.arange(SEED_BASE, SEED_BASE + batch, dtype=np.uint64),
                              workers=workers // 2, scenario="legend-full-random") as env, \
            Batch(np.zeros(cap, dtype=np.uint64), workers=workers - workers // 2,
                  scenario="legend-full-random") as scratch:
        obs, legal, decisions = enter_battle(env)
        infer = DeterministicInference()
        advisor = Advisor(scratch, cap, infer, REWARD, cfg)
        assert (advisor._native is not None) == (mode == "native")
        battle_actions = np.zeros(batch, dtype=np.uint32)
        actions = np.full(batch, -1, dtype=np.int32)
        digest = hashlib.sha256()
        start = time.perf_counter()
        for _ in range(3):
            slots = np.flatnonzero(obs[:, 0] == BATTLE)
            logits, _ = infer(env, obs, legal, slots)
            roots = [Root(i, obs[i], legal[i], logits[j, legal[i]], cfg, battle_actions[i], decisions[i])
                     for j, i in enumerate(slots) if legal[i].sum() > 1]
            advisor.search_roots(env, roots)
            actions.fill(-1)
            actions[slots] = logits.argmax(axis=1)
            for root in roots:
                actions[root.slot] = root.choose(cfg)
                digest.update(np.array([(e.visits, e.total) for e in root.edges], dtype=np.float64).tobytes())
            digest.update(actions.tobytes())
            obs, legal, _ = env.step(actions)
            decisions[slots] += 1
            battle_actions[slots] += 1
        return time.perf_counter() - start, stats(advisor), digest.hexdigest()


def benchmark(repeats):
    if torch.cuda.is_available():
        raise RuntimeError("mask CUDA devices before benchmarking")
    for batch, cap, k, workers in ((64, 64, 4, 4), (128, 128, 4, 4), (64, 512, 8, 2)):
        timings = {mode: [] for mode in MODES}
        reference = None
        for repeat in range(repeats):
            modes = list(MODES)
            for mode in modes[repeat % len(modes):] + modes[:repeat % len(modes)]:
                duration, counters, digest = probe(batch, cap, k, workers, mode)
                if reference is None:
                    reference = (counters, digest)
                assert (counters, digest) == reference, (mode, counters, digest, reference)
                timings[mode].append(duration)
        medians = {mode: median(samples) for mode, samples in timings.items()}
        print(json.dumps(dict(batch=batch, capacity=cap, k=k, workers=workers, sims=128,
                              repeats=repeats, wall_seconds=timings, median_seconds=medians,
                              speedups=dict(compact=medians["baseline"] / medians["compact"],
                                            native=medians["compact"] / medians["native"],
                                            combined=medians["baseline"] / medians["native"]),
                              counters=reference[0], result_sha256=reference[1])), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--benchmark", type=int, metavar="REPEATS")
    args, rest = parser.parse_known_args()
    if args.benchmark is None:
        unittest.main(argv=[__file__, *rest])
    elif args.benchmark > 0:
        benchmark(args.benchmark)
    else:
        parser.error("positive --benchmark repeats required")
