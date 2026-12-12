"""From the repo root: PYTHONPATH=python python <experiment>/paired.py

Print the archive eval with paired counts. Do not modify either raw evaluation.
"""
from collections import Counter
import hashlib
import json
import math
from pathlib import Path

from legend_cohort import COHORT, EPISODES, cohort_seeds


def digest(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def verified_rows(exp, spec, result):
    out = Path(spec['output'])
    start = json.loads((exp / 'start.json').read_text())
    if (start != json.loads((out / 'start.json').read_text()) or start['dirty']
            or start['preflight'] != 'PASS' or start['commit'] != result['commit']
            or start['gpu'] != spec['physical_gpu'] or result['plan'] != spec['expected']
            or result['cohort'] != COHORT or not result['greedy'] or result['search_expansions']):
        raise ValueError(f'{exp}: incompatible run')
    hashes = result['sha256']
    for key, name in [('best', 'student.pt'), ('last', 'student.pt.last.pt'), ('rows', 'rows.jsonl')]:
        if digest(out / name) != hashes[key]:
            raise ValueError(f'{exp}: {name} digest mismatch')
    if any(hashes[k] != v for k, v in start['sha256'].items()):
        raise ValueError(f'{exp}: dependencies changed')
    rows = [json.loads(line) for line in (out / 'rows.jsonl').read_text().splitlines()]
    if [r['seed'] for r in rows] != cohort_seeds():
        raise ValueError(f'{exp}: wrong cohort or seed order')
    counts = dict(episodes=EPISODES, wins=sum(r['result'] == 'victory' for r in rows),
                  first_battle_wins=sum(r['cleared'] >= 1 for r in rows),
                  truncated=sum(r['truncated'] for r in rows),
                  total_cleared=sum(r['cleared'] for r in rows),
                  decisions=sum(r['decisions'] for r in rows),
                  cleared_histogram=dict(Counter(str(r['cleared']) for r in rows)))
    if any(result[k] != v for k, v in counts.items()):
        raise ValueError(f'{exp}: inconsistent aggregates')
    return rows


def paired(rows, ref, success):
    differences = Counter(int(success(a)) - int(success(b)) for a, b in zip(rows, ref, strict=True))
    n = len(rows)
    delta = differences[1] - differences[-1]
    # Normal approximation for paired differences in counts, conditional on training seed 0.
    radius = 1.96 * math.sqrt((n * (differences[1] + differences[-1]) - delta**2) / (n - 1))
    return dict(mx_only=differences[1], bf16_only=differences[-1], delta=delta,
                delta_95=[delta - radius, delta + radius])


def main():
    exp = Path(__file__).resolve().parent
    spec = json.loads((exp / 'spec.json').read_text())
    base = Path(spec['baseline_spec']).parent
    control = json.loads((base / 'spec.json').read_text())
    raw = Path(spec['output']) / 'eval.json'
    result = json.loads(raw.read_text())
    baseline = json.loads((base / 'eval.json').read_text())
    if (spec['config'] != dict(control['config'], student_fp8='mx')
            or any(spec[k] != control[k] for k in ('root', 'sources', 'sha256', 'expected', 'physical_gpu'))
            or baseline['wins'] != spec['acceptance']['baseline'] or result['graph_steps'] <= 0
            or any(result['sha256'][k] != v for k, v in baseline['sha256'].items()
                   if k not in ('best', 'last', 'rows'))):
        raise ValueError('incompatible control or inactive graph path')
    rows = verified_rows(exp, spec, result)
    ref = verified_rows(base, control, baseline)
    result['paired'] = dict(
        raw_eval_sha256=digest(raw), baseline_commit=baseline['commit'],
        baseline_rows_sha256=baseline['sha256']['rows'],
        wins=paired(rows, ref, lambda r: r['result'] == 'victory'),
        first_battle=paired(rows, ref, lambda r: r['cleared'] >= 1),
        train_including_selection_ratio=result['train_including_selection_s'] / baseline['train_including_selection_s'])
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
