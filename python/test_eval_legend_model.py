import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

import eval_legend_model as evaluator
import train_offline


class SlotFixture:
    """In-place buffers, staggered losses and one battle capped before resolution."""

    def __init__(self, seeds, **kwargs):
        self.seeds = np.array(seeds)
        self.obs = np.zeros((len(seeds), 3), dtype=np.int16)
        self.legal = np.ones((len(seeds), 2), dtype=bool)
        self.steps = np.zeros(len(seeds), dtype=int)
        self.reset_seeds = []
        self.skips = 0

    def __enter__(self):
        return self

    def __exit__(self, *_):
        pass

    def observe(self):
        return self.obs, self.legal

    def step(self, actions):
        result = np.zeros((len(actions), 4), dtype=np.int8)
        for slot, action in enumerate(actions):
            if action == -1:
                result[slot, 3] = 1
                self.skips += 1
                continue
            assert action == 0 and self.legal[slot, action]
            self.steps[slot] += 1
            if self.steps[slot] == self.seeds[slot]:
                self.obs[slot, 0] = evaluator.DEFEAT
                self.legal[slot, :] = False
                result[slot] = [-1, 1, 0, 0]
        return self.obs, self.legal, result

    def reset(self, seeds, where):
        self.reset_seeds.extend(int(seed) for seed in seeds[where])
        self.seeds[where] = seeds[where]
        self.steps[where] = 0
        self.obs[where, 0] = evaluator.BATTLE
        self.legal[where, :] = True
        return self.observe()


class EvaluationTests(unittest.TestCase):
    def test_refill_and_retire_slots_at_exact_limits(self):
        def evaluate(batch_size):
            class Greedy:
                def eval(self):
                    pass

                def __call__(self, obs, legal):
                    return SimpleNamespace(logits=torch.zeros_like(legal, dtype=torch.float32))

            env = SlotFixture([1, 3, 2][:batch_size])
            with patch.object(evaluator, "Batch", return_value=env):
                metrics, rows = evaluator.evaluate_campaigns(
                    Greedy(), [1, 3, 2, 5], batch_size=batch_size, max_battle_actions=3,
                )
            return env, metrics, rows

        env, metrics, rows = evaluate(2)
        self.assertEqual(env.reset_seeds, [2, 5])
        self.assertGreater(env.skips, 0)
        self.assertEqual(metrics["episodes"], 4)
        self.assertEqual([row["decisions"] for row in rows], [1, 3, 2, 3])
        self.assertEqual([row["result"] for row in rows], ["defeat"] * 3 + ["truncated"])
        self.assertEqual(metrics["first_battle_wins"], 0)
        self.assertEqual(evaluate(1)[2], rows)

    def test_clear_count_depends_on_resolved_phase(self):
        for phase, expected in [(evaluator.BATTLE, 5), (evaluator.DEFEAT, 5),
                                (evaluator.CAMP, 6), (evaluator.VICTORY, 12)]:
            self.assertEqual(evaluator.cleared(np.array([phase, 1, 2])), expected)

    def test_development_wins_take_priority_over_loss(self):
        better = dict(wins=1, total_cleared=12, truncated=2)
        worse = dict(wins=0, total_cleared=80, truncated=0)
        self.assertGreater(train_offline.selection_key(better, 2.0),
                           train_offline.selection_key(worse, 1.0))

    def test_pairing_rejects_missing_and_repeated_teacher_rows(self):
        rows = [dict(seed=3, result="victory")]
        with self.assertRaisesRegex(ValueError, "missing"):
            evaluator.paired_results(rows, [])
        with self.assertRaisesRegex(ValueError, "duplicate"):
            evaluator.paired_results(rows, [dict(seed=3, victory=True)] * 2)


if __name__ == "__main__":
    unittest.main()
