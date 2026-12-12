"""CPU tests for the fixed-cohort student trial gates."""
import json
from pathlib import Path
import runpy
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

import torch


EXPERIMENTS = Path(__file__).resolve().parents[1] / 'harness/experiments'
runner = runpy.run_path(str(EXPERIMENTS / 'dagger-student-512x16-pilot-v1/run.py'))
paired_metrics = runner['paired_metrics']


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

    def test_graph_steps_exclude_group_tails(self):
        plan = [SimpleNamespace(rows=513), SimpleNamespace(rows=256)]
        history = [dict(event='update', graph_steps=2), dict(event='eval'), dict(event='update', graph_steps=1)]
        self.assertEqual(runner['graph_steps'](history, plan, 256), 3)
        for invalid in (3, -1, 1.5):
            history[0]['graph_steps'] = invalid
            with self.assertRaises(SystemExit):
                runner['graph_steps'](history, plan, 256)

    def test_236m_reloaded_model(self):
        args = SimpleNamespace(student_512x16=True, student_width=1024)
        spec = dict(config=dict(student_width=1024))
        with torch.device('meta'):
            _, model, _ = runner['opd'].build_model_and_teacher(args, 'meta')
            saved = dict(ppo_battle_critic=model.battle_critic.state_dict(),
                         ppo_outside_critic=model.outside_critic.state_dict())
            metadata = runner['model_metadata'](model.policy, saved, spec)
            self.assertEqual(metadata, dict(student_width=1024, parameters=236182714, policy_parameters=236180664))
            with self.assertRaises(SystemExit):
                runner['model_metadata'](model.policy, saved, dict(config=dict(student_width=512)))
            model.policy.extra = torch.nn.Linear(1, 1)
            with self.assertRaises(SystemExit):
                runner['model_metadata'](model.policy, saved, spec)

    def test_default_student(self):
        opd = runner['opd']
        args = opd.parse_args(['--student-512x16', '--train-from', 'shards', '--out', 'unused.pt', '--disable-ppo'])
        self.assertEqual(args.student_width, 512)
        with torch.device('meta'):
            _, model, _ = opd.build_model_and_teacher(args, 'meta')
            saved = dict(ppo_battle_critic=model.battle_critic.state_dict(),
                         ppo_outside_critic=model.outside_critic.state_dict())
            self.assertEqual(runner['model_metadata'](model.policy, saved, dict(config={}))['parameters'], 59390826)

    def test_sole_variable(self):
        control = json.loads((EXPERIMENTS / 'student-bf16-control-v1/spec.json').read_text())
        candidate = json.loads((EXPERIMENTS / 'student-fp8-pilot-v1/spec.json').read_text())
        self.assertEqual(candidate['config'], dict(control['config'], student_fp8=True))
        for key in ('sha256', 'expected', 'sources', 'cohort', 'physical_gpu'):
            self.assertEqual(candidate[key], control[key])
        self.assertEqual(candidate['limits'], self.limits)


class PairedControlTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.exp = self.root / 'candidate'
        self.path = self.root / 'control' / 'spec.json'
        self.path.parent.mkdir()
        self.base = dict(output=temp.name, lt_suite=True, config=dict(student_width=1024, seed=0))
        self.spec = dict(physical_gpu=1, baseline_spec=str(self.path), paired_control='control',
                         lt_suite=True, config=dict(self.base['config'], student_fp8='mx-lt-direct'))
        self.hashes = {'libcublasLt.so.13': 'lt', 'simulator': 'sim'}
        self.plan = dict(steps=11)
        rows = self.root / 'rows.jsonl'
        rows.write_text(''.join(json.dumps(dict(seed=s, result='victory', cleared=1)) + '\n'
                                for s in runner['cohort_seeds']()))
        self.control = dict(commit='abc', cohort=runner['COHORT'], plan=self.plan, greedy=True, gpu=1,
                            search_expansions=0, episodes=10000, wins=10000, first_battle_wins=10000,
                            sha256=dict(self.hashes, rows=runner['digest'](rows)), graph_steps=10, rows_s=100,
                            parameters=236182714, student_width=1024, student_fp8=False,
                            lt_api_calls=dict(TN=0, NN=0, NT=0))

    def read_control(self):
        self.path.write_text(json.dumps(self.base))
        (self.root / 'eval.json').write_text(json.dumps(self.control))
        return runner['paired_control'](self.exp, self.spec, 'abc', self.plan, self.hashes)

    def test_legacy_true_without_lt_metadata(self):
        for spec in (self.base, self.spec):
            del spec['lt_suite'], spec['config']['student_width']
        self.spec['config']['student_fp8'] = True
        for key in ('parameters', 'student_width', 'student_fp8', 'lt_api_calls'):
            del self.control[key]
        del self.hashes['libcublasLt.so.13'], self.control['sha256']['libcublasLt.so.13']
        self.assertEqual(self.read_control()[0], self.control)

    def test_lt_modes(self):
        for mode in ('mx-lt', 'mx-lt-tn', 'mx-lt-direct', 'mx-lt-packed', 'mx-lt-dx-gelu'):
            with self.subTest(mode=mode):
                self.spec['config']['student_fp8'] = mode
                control, ref = self.read_control()
                calls = dict(TN=1, NN=0, NT=0) if mode == 'mx-lt-tn' else dict(TN=1, NN=1, NT=1)
                if mode == 'mx-lt-dx-gelu':
                    calls['NT'] = 0
                elif mode == 'mx-lt-packed':
                    calls = dict(TN=5, NN=4, NT=4, packed=1)
                summary = dict(control, student_fp8=mode, lt_api_calls=calls)
                limits = dict(pass_ratio=1.03, fail_ratio=0.97, wins_floor=-50, first_battle_floor=-100)
                result = paired_metrics(summary, ref, control, ref, limits)
                self.assertEqual(result['control_parameters'], 236182714)
                for change in (dict(student_width=512), dict(parameters=1), dict(graph_steps=9),
                               dict(lt_api_calls=control['lt_api_calls']), dict(sha256={})):
                    with self.assertRaises(SystemExit):
                        paired_metrics(dict(summary, **change), ref, control, ref, limits)

    def test_default_width_lt_pair(self):
        for spec in (self.base, self.spec):
            del spec['config']['student_width']
        with self.assertRaises(SystemExit):
            self.read_control()
        self.control.update(student_width=512, parameters=59390826)
        control, ref = self.read_control()
        summary = dict(control, student_fp8='mx-lt-direct', lt_api_calls=dict(TN=1, NN=1, NT=1))
        limits = dict(pass_ratio=1.03, fail_ratio=0.97, wins_floor=-50, first_battle_floor=-100)
        self.assertEqual(paired_metrics(summary, ref, control, ref, limits)['control_parameters'], 59390826)
        with self.assertRaises(SystemExit):
            paired_metrics(dict(summary, student_width=1024, parameters=236182714), ref, control, ref, limits)

    def test_reject_unmatched_control(self):
        for obj, key, value in (
            (self.base, 'lt_suite', False), (self.spec, 'lt_suite', False),
            (self.base['config'], 'student_width', 512), (self.spec['config'], 'seed', 1),
            (self.spec['config'], 'student_fp8', 'mx'), (self.spec['config'], 'student_fp8', 'mx-lt-unknown'),
            (self.control, 'commit', 'other'), (self.control, 'parameters', 236180664),
            (self.control, 'student_width', 512), (self.control, 'graph_steps', 0),
            (self.control, 'lt_api_calls', dict(TN=1, NN=0, NT=0)), (self.control, 'first_battle_wins', 4999),
            (self.control['sha256'], 'libcublasLt.so.13', 'other'), (self.control['sha256'], 'rows', 'bad'),
        ):
            with self.subTest(key=key, value=value):
                old, obj[key] = obj[key], value
                with self.assertRaises(SystemExit):
                    self.read_control()
                obj[key] = old
        self.base['config']['student_fp8'] = 'mx-lt'
        with self.assertRaises(SystemExit):
            self.read_control()
