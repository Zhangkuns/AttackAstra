"""Collect controlled simulator projection and isolated Godot host probe evidence."""
import hashlib
import json
from pathlib import Path
import re
import sys

out = Path(__file__).parent
source = Path(sys.argv[1])
spec = json.loads((out / 'spec.json').read_text())
release = source / 'astra_tutor/releases/parity'
report = source / 'roundtrip5.json'
projection = json.loads(report.read_text())
rows = projection['rows']
logs = {key: (source / f'{key}5.log').read_text() for key in
        ('harbor', 'second', 'summon', 'scroll', 'draft', 'restricted')}
harbor = logs['harbor']
replay = [json.loads(line[7:]) for line in harbor.splitlines() if line.startswith('REPLAY ')]
chosen = [step['action'] for step in replay]
cells = json.loads(re.search(r'^CAMP CELLS (.*)$', harbor, re.M)[1])
frames = {name: logs[name].count('DRAFT FRAME 1 ') for name in ('draft', 'restricted')}
modals = {}
for label in ('REWARD', 'UPGRADE', 'SUMMON'):
    line = next(s for s in harbor.splitlines() if s.startswith(label + ' '))
    modals[label] = {'action': int(re.search(r'"action": (\d+)', line)[1]),
                     'frame': '"rect":' in line if label == 'REWARD' else line.endswith('}1')}
errors = {key: len(re.findall('SCRIPT ERROR|INCOMPLETE|response rejected|capture failed', text))
          for key, text in logs.items()}
diff = {key: sum(len(r[key]) for r in rows) for key in
        ['obs_diff', 'missing', 'extra', 'shared_preview_diff']}
checks = [
    len(rows) == 60 and len({r['seed'] for r in rows}) == 12 and not any(diff.values()),
    chosen == [60,81,17,0,78,61,20,0,64,7,57,0,16] and all(
        r['kind'] == 'coach' and r['root_samples'] > 0 for r in replay)
    and harbor.count('coach coach  path=live') == 13,
    'AFTER SUMMON 1 -76 1' in logs['summon'] and 'summon_actions=0' in logs['summon'],
    'obs=[0, 0, 1, 12, 50, 2' in logs['second'] and 'coach coach  path=live' in logs['second'],
    all(m['frame'] for m in modals.values()) and 'CLOSED {  }0' in harbor,
    all(n == 4 and 'HOST PASS' in logs[key] for key, n in frames.items()),
    not any(errors.values()),
]
metrics = [dict(check=k, passed=v) for k, v in zip(spec['checks'], checks, strict=True)]
files = [report, *release.iterdir(), *source.glob('Godot_v4*'), Path('.venv/bin/python'),
         Path('/usr/local/lib/libonnxruntime.so.1.24.4'), source / 'game/__draft_test.gd',
         source / 'game/__tutor_run_driver.gd', source / 'replay.sh',
         Path('.local/mod-tutor/p2-struct-anneal-100m-critic-fp32.onnx'),
         *(source / f'{key}5.log' for key in logs), source / 'verify5.log', source / 'live5.log',
         source / 'rustFinal.log', source / 'reward3.log', source / 'drafttest.log', source / 'capturetest.log']
files.extend(Path(x) for x in re.findall(r'Running .*?\(([^)]+)\)', (source/'rustFinal.log').read_text()))
hashes = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in files}
assert projection['sha256'] == hashes['libastrals_sim.so']
evidence = dict(commit=spec['commit'], failed_checks=checks.count(False), checks=metrics,
                rows=len(rows), differences=diff, legal_previews=sum(len(r['legal']) for r in rows),
                summon_actions=sum(a >= 220 for r in rows for a in r['legal']),
                fixed_actions=chosen, native_coach=harbor.count('coach coach  path=live'),
                camp_terminal_cells=cells, modals=modals, draft_frames=frames, errors=errors,
                second_opening=next(s for s in logs['second'].splitlines() if s.startswith('AUDIT 0 ')),
                cast_results=[s for k in ('summon','scroll') for s in logs[k].splitlines() if s.startswith('AFTER ')],
                limits='Fixed moves, not Coach autoplay; separate save for second battle; forced reward callbacks; isolated host, not Steam. Projection bypasses game capture.',
                sha256=hashes)
(out/'metrics.jsonl').write_text(''.join(json.dumps(m)+'\n' for m in metrics))
(out/'eval.json').write_text(json.dumps(evidence, indent=2)+'\n')
