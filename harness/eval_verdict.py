#!/usr/bin/env python3
"""Judge a finished experiment against criteria that were frozen before it ran.

The point of this script is to remove the generator from its own grading. It reads
only machine-readable evidence:

    harness/experiments/<id>/spec.json   frozen acceptance criteria + baseline
    harness/experiments/<id>/eval.json   independent evaluator output

and never the generator's prose or its trainer-reported metrics. `tie` is a real
verdict and is required whenever the run reached its baseline without exceeding it;
upgrading a tie to a pass in prose is exactly the failure this exists to stop.

Usage:
    harness/eval_verdict.py harness/experiments/<id>
    harness/eval_verdict.py harness/experiments/<id> --json
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]


def parse_criterion(text: str, baseline: float | None) -> tuple[str, float] | None:
    """Parse '>=145' / '<=130' / 'baseline+3' into (operator, threshold)."""
    if not isinstance(text, str):
        return None
    text = text.strip()
    match = re.fullmatch(r"(baseline)\s*([+-])\s*([0-9.]+)", text)
    if match:
        if baseline is None:
            return None
        offset = float(match.group(3))
        value = float(baseline) + offset if match.group(2) == "+" else float(baseline) - offset
        return (">=", value) if match.group(2) == "+" else ("<=", value)
    match = re.fullmatch(r"(>=|<=|>|<)\s*(-?[0-9.]+)", text)
    if not match:
        return None
    return (match.group(1), float(match.group(2)))


def satisfies(value: float, operator: str, threshold: float) -> bool:
    return {
        ">=": value >= threshold,
        "<=": value <= threshold,
        ">": value > threshold,
        "<": value < threshold,
    }[operator]


def load(path: Path, what: str) -> tuple[dict | None, list[str]]:
    if not path.is_file():
        return None, [f"{what} missing at {path}",
                      f"fix: produce {path.name} from the independent evaluator; a run "
                      "without it has no evidence"]
    try:
        return json.loads(path.read_text()), []
    except json.JSONDecodeError as exc:
        return None, [f"{what} at {path} is not valid JSON ({exc})",
                      "fix: the evaluator must write one complete JSON object"]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("experiment", type=Path)
    parser.add_argument("--json", action="store_true", help="emit a machine-readable verdict")
    args = parser.parse_args(argv)

    spec, problems = load(args.experiment / "spec.json", "spec")
    if problems:
        for p in problems:
            print(f"FAIL  {p}")
        print("\nverdict: unjudgeable")
        return 2

    assert spec is not None
    eval_data, ev_problems = load(args.experiment / "eval.json", "eval")
    if ev_problems:
        for p in ev_problems:
            print(f"FAIL  {p}")
        print("\nverdict: unjudgeable")
        return 2

    assert eval_data is not None
    acceptance = spec.get("acceptance") or {}
    metric = acceptance.get("metric")
    baseline = acceptance.get("baseline")
    pass_text = acceptance.get("pass")
    fail_text = acceptance.get("fail")

    problems = []
    if not metric:
        problems.append('spec.json acceptance has no "metric"')
    if pass_text is None:
        problems.append('spec.json acceptance has no "pass" criterion')
    if metric and metric not in eval_data:
        problems.append(f"eval.json has no {metric!r} key; it has {sorted(eval_data)}")
    if problems:
        for p in problems:
            print(f"FAIL  {p}")
        print("\nverdict: unjudgeable")
        return 2

    value = float(eval_data[metric])
    pass_rule = parse_criterion(pass_text, baseline)
    if pass_rule is None:
        print(f'FAIL  cannot parse pass criterion {pass_text!r}'
              '\n  fix: use ">=N", "<=N", "baseline+N" or "baseline-N"')
        print("\nverdict: unjudgeable")
        return 2
    fail_rule = parse_criterion(fail_text, baseline) if fail_text is not None else None

    operator, threshold = pass_rule
    verdict = "pass" if satisfies(value, operator, threshold) else "tie"
    if verdict != "pass" and fail_rule is not None and satisfies(value, *fail_rule):
        verdict = "fail"

    evidence = {
        "experiment": spec.get("id", args.experiment.name),
        "commit": spec.get("commit"),
        "single_variable": spec.get("single_variable"),
        "metric": metric,
        "value": value,
        "baseline": baseline,
        "pass_criteria": pass_text,
        "fail_criteria": fail_text,
        "verdict": verdict,
    }

    if args.json:
        print(json.dumps(evidence, indent=2))
    else:
        print(f"experiment  {evidence['experiment']}")
        print(f"commit      {evidence['commit']}")
        print(f"variable    {evidence['single_variable']}")
        suffix = f"  (baseline {baseline})" if baseline is not None else ""
        print(f"metric      {metric} = {value}{suffix}")
        extra = f";  fail if {fail_text}" if fail_text else ""
        print(f"pass if     {pass_text}{extra}")
        print()
        print(f"verdict: {verdict}")
        if verdict == "tie":
            print("  reached or landed near the baseline without clearing the pass bar.")
            print("  That is not evidence the change helped; summary prose must say so too.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
