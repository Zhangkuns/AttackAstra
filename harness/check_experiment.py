#!/usr/bin/env python3
"""Refuse to launch an experiment whose declared variable cannot move.

Run this immediately before starting a training job. It reads the experiment's
spec.json, compares it against the baseline spec it names, and checks that:

  * the tree is clean, or the spec records `dirty: true` with a diff summary
  * the commit resolves in git
  * exactly one config key differs from the baseline
  * that key is actually free to move (the guards that would eat it are inert)
  * the output directory does not already hold results
  * declared GPU memory fits what is currently free

Failure prints a remediation line, because a check that only says "invalid" costs
another round trip.

Usage:
    harness/check_experiment.py harness/experiments/<id>
    harness/check_experiment.py harness/experiments/<id> --allow-dirty
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]

# Config keys that are bookkeeping rather than the variable under test.
IGNORED_KEYS = {"id", "title", "notes", "baseline_spec", "acceptance", "metric"}


class Problem:
    def __init__(self, message: str, fix: str) -> None:
        self.message = message
        self.fix = fix

    def __str__(self) -> str:
        return f"  - {self.message}\n    fix: {self.fix}"


def git(*args: str) -> tuple[int, str]:
    result = subprocess.run(["git", *args], cwd=REPO, capture_output=True, text=True)
    return result.returncode, result.stdout.strip()


def check_tree(spec: dict, allow_dirty: bool) -> list[Problem]:
    problems: list[Problem] = []
    code, status = git("status", "--porcelain")
    dirty = bool(status.strip())
    if dirty and not allow_dirty:
        problems.append(Problem(
            "work tree is dirty, so the result cannot name the exact code that produced it",
            "commit the change first (AGENTS.md rule 2), or pass --allow-dirty and record "
            "`dirty: true` plus a `diff_stat` in spec.json"))
    if dirty and allow_dirty and not spec.get("diff_stat"):
        problems.append(Problem(
            "--allow-dirty was given but spec.json has no `diff_stat`",
            'add "diff_stat": "<output of git diff --stat>" to spec.json so the run is '
            "marked provisional in its own record"))
    return problems


def check_commit(spec: dict) -> list[Problem]:
    commit = spec.get("commit")
    if commit in (None, "", "HEAD"):
        return [Problem(
            "spec.json has no explicit `commit`",
            'write the resolved sha: "commit": "git rev-parse HEAD" at spec creation time')]
    code, _ = git("cat-file", "-e", f"{commit}^{{commit}}")
    if code != 0:
        return [Problem(
            f"commit {commit!r} does not resolve in git",
            "record a real commit sha; a result whose commit is unknown is not citable")]
    return []


def check_single_variable(spec: dict) -> list[Problem]:
    baseline_name = spec.get("baseline_spec")
    if not baseline_name:
        return []
    baseline_path = Path(baseline_name)
    if not baseline_path.is_absolute():
        baseline_path = REPO / baseline_path
    if not baseline_path.is_file():
        return [Problem(
            f"baseline spec {baseline_name!r} not found",
            "point `baseline_spec` at the previous experiment's spec.json, or drop the "
            "field for a first-in-series run")]

    baseline = json.loads(baseline_path.read_text())
    current_cfg = spec.get("config", {})
    baseline_cfg = baseline.get("config", {})
    keys = set(current_cfg) | set(baseline_cfg)
    diffs = sorted(k for k in keys - IGNORED_KEYS if current_cfg.get(k) != baseline_cfg.get(k))
    declared = spec.get("single_variable")

    if declared is None:
        return [Problem(
            "spec.json does not declare `single_variable`",
            'add "single_variable": "<key>" naming the one config key that changes')]
    if not diffs:
        return [Problem(
            f"config is identical to {baseline_name}, so nothing is being tested",
            "change the declared variable, or drop `baseline_spec` if this is a control run")]
    if diffs != [declared]:
        return [Problem(
            f"diffs against {baseline_name} are {diffs}, but `single_variable` says {declared!r}",
            "an experiment changes exactly one variable; split this into separate runs or "
            "update single_variable if the other diffs are bookkeeping")]
    return []


def check_variable_is_free(spec: dict) -> list[Problem]:
    """Catch guards that make the declared variable inert.

    The concrete case this exists for: `epochs` cannot raise the step count while the
    trainer's KL guard breaks out of every epoch. Scaling epochs there produces a run
    that does not test the step hypothesis at all.
    """
    cfg = spec.get("config", {})
    variable = spec.get("single_variable")
    problems: list[Problem] = []

    if variable == "epochs":
        epochs = cfg.get("epochs")
        kl_limit = cfg.get("kl_limit")
        default_kl = 0.05
        if isinstance(epochs, int) and epochs > 2 and kl_limit in (None, default_kl):
            problems.append(Problem(
                f"epochs={epochs} with kl_limit at its default ({default_kl}) is inert: "
                "train_legend_opd breaks out of every epoch once policy_kl exceeds the "
                "limit, so the step count collapses after the first round",
                "raise --kl-limit as well and declare that as a second run, or pick a "
                "variable that is free to move"))
    if variable == "dagger_beta":
        beta = cfg.get("dagger_beta")
        baseline_beta = None
        if beta is not None and beta == 0 and spec.get("baseline_spec"):
            baseline_path = REPO / spec["baseline_spec"]
            if baseline_path.is_file():
                baseline_beta = json.loads(baseline_path.read_text()).get("config", {}).get("dagger_beta")
        pure_student_ablation = (type(beta) in (int, float) and beta == 0
                                 and type(baseline_beta) in (int, float) and 0 < baseline_beta <= 1)
        if beta in (None, 0, 0.0) and not pure_student_ablation:
            problems.append(Problem(
                "dagger_beta=0 means the teacher never executes, so DAgger is off",
                "set dagger_beta in (0, 1] or name a positive-beta baseline for a pure-student ablation"))
    if variable == "battle_ppo_weight":
        if cfg.get("battle_ppo_weight") in (0, 0.0):
            problems.append(Problem(
                "battle_ppo_weight=0 disables the term under test",
                "set battle_ppo_weight > 0"))
    if variable == "value_weight" and cfg.get("value_weight") in (0, 0.0):
        problems.append(Problem(
            "value_weight=0 makes the critic a detached diagnostic, not a trained baseline",
            "set value_weight > 0 if the hypothesis concerns the value signal"))
    return problems


def check_output(spec: dict) -> list[Problem]:
    out = spec.get("output")
    if not out:
        return [Problem(
            "spec.json has no `output` directory",
            'add "output": ".local/offline-training/<campaign>/<run>" so the checker can '
            "protect existing results")]
    path = Path(out)
    if not path.is_absolute():
        path = REPO / path
    if path.exists() and any(path.iterdir()):
        return [Problem(
            f"output directory {out} is not empty",
            "pick a fresh run directory; overwriting a previous run destroys the only "
            "record of what it produced")]
    return []


def check_gpu(spec: dict) -> list[Problem]:
    required = spec.get("gpu_memory_gib")
    if not required:
        return []
    if shutil.which("nvidia-smi") is None:
        return [Problem("nvidia-smi not found but the spec declares GPU memory",
                        "drop `gpu_memory_gib` for a CPU-only experiment")]
    result = subprocess.run(
        ["nvidia-smi", "--query-gpu=index,memory.free", "--format=csv,noheader,nounits"],
        capture_output=True, text=True)
    best = 0
    for line in result.stdout.strip().splitlines():
        try:
            _, free = (part.strip() for part in line.split(","))
            best = max(best, int(free) // 1024)
        except (ValueError, IndexError):
            continue
    if best < required:
        return [Problem(
            f"needs {required} GiB but the freest GPU has {best} GiB",
            "free a GPU, reduce the batch, or move the run to another host; check what is "
            "resident with nvidia-smi --query-compute-apps=pid,used_memory")]
    return []


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("experiment", type=Path, help="directory holding spec.json")
    parser.add_argument("--allow-dirty", action="store_true",
                        help="accept a dirty tree if spec.json records a diff_stat")
    args = parser.parse_args(argv)

    spec_path = args.experiment / "spec.json"
    if not spec_path.is_file():
        print(f"FAIL  {spec_path} not found")
        print("  fix: create the spec before launching anything; a run without a spec has no "
              "criteria and cannot be judged")
        return 2
    spec = json.loads(spec_path.read_text())

    problems: list[Problem] = []
    problems += check_tree(spec, args.allow_dirty)
    problems += check_commit(spec)
    problems += check_single_variable(spec)
    problems += check_variable_is_free(spec)
    problems += check_output(spec)
    problems += check_gpu(spec)

    if problems:
        print(f"FAIL  {args.experiment} is not launchable ({len(problems)} problem(s)):")
        for problem in problems:
            print(problem)
        return 1

    variable = spec.get("single_variable", "(none)")
    print(f"PASS  {args.experiment}")
    print(f"  commit        {spec.get('commit')}")
    print(f"  variable      {variable}")
    print(f"  output        {spec.get('output')}")
    for key, value in sorted(spec.get("config", {}).items()):
        print(f"    {key:22s} {value}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
