"""Reuse the fixed-corpus pilot's checkpoint and ordered 10k gates for new specs."""
from pathlib import Path
import runpy
import sys


if __name__ == '__main__':
    experiments = Path(__file__).resolve().parent / 'experiments'
    exp = Path(sys.argv.pop(1)).resolve()
    if exp.parent != experiments:
        raise SystemExit('expected harness/experiments/<id> [--check]')
    runpy.run_path(str(experiments / 'dagger-student-512x16-pilot-v1/run.py'))['main'](exp)
