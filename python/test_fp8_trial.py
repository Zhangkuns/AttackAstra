"""CPU tests for the fixed-cohort student trial gates."""
import json
from pathlib import Path
import runpy
import unittest


EXPERIMENTS = Path(__file__).resolve().parents[1] / 'harness/experiments'
paired_metrics = runpy.run_path(str(EXPERIMENTS / 'dagger-student-512x16-pilot-v1/run.py'))['paired_metrics']


class TrialTests(unittest.TestCase):
    def setUp(self):
        self.limits = dict(pass_ratio=1.03, fail_ratio=0.97, wins_floor=-50, first_battle_floor=-100)
        self.control = dict(rows_s=100, graph_steps=10, sha256={'rows': 'ref'})
        self.good = dict(result='victory', cleared=12)
        self.bad = dict(result='defeat', cleared=0)
        self.ref = [self.good] * 500 + [self.bad] * 9500

    def trial(self, lost=0, speed=105, graphs=10):
        rows = [self.bad] * lost + self.ref[lost:]
        return paired_metrics(dict(rows_s=speed, graph_steps=graphs), rows, self.control, self.ref, self.limits)

    def test_speed(self):
        self.assertEqual(self.trial(speed=103)['trial_score'], 1)
        self.assertEqual(self.trial(speed=100)['trial_score'], 0)
        self.assertEqual(self.trial(speed=96)['trial_score'], -1)

    def test_quality(self):
        self.assertEqual(self.trial(25)['trial_score'], 1)
        self.assertEqual(self.trial(50)['trial_score'], 0)
        self.assertEqual(self.trial(75)['trial_score'], -1)
        self.assertEqual(self.trial(75)['wins_delta'], -75)
        self.assertEqual(self.trial(75)['first_battle_discordant'], 75)

    def test_require_matching_active_graphs(self):
        with self.assertRaises(SystemExit):
            self.trial(graphs=9)
        self.control['graph_steps'] = 0
        with self.assertRaises(SystemExit):
            self.trial(graphs=0)

    def test_sole_variable(self):
        control = json.loads((EXPERIMENTS / 'student-bf16-control-v1/spec.json').read_text())
        candidate = json.loads((EXPERIMENTS / 'student-fp8-pilot-v1/spec.json').read_text())
        self.assertEqual(candidate['config'], dict(control['config'], student_fp8=True))
        for key in ('sha256', 'expected', 'sources', 'cohort', 'physical_gpu'):
            self.assertEqual(candidate[key], control[key])
        self.assertEqual(candidate['limits'], self.limits)
