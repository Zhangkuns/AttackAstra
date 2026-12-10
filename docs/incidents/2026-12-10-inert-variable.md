# Incident: an experiment that could not have measured what it claimed

**Date:** 2026-12-10
**Severity:** wasted run + false framing

## What happened

Experiment "B" was meant to test a single hypothesis: are 812 optimizer steps the
reason DAgger failed? The only intended change was `epochs 2 -> 32`, which should have
produced roughly 13,000 steps.

In practice the trainer's own KL guard
(`if policy_kl > kl_limit: stopped = True; break`) fired inside the first epoch. Step
counts per round collapsed from 1,457 to 149, 79, 91, 305, 168, 270 - about 2,500
steps total, not 13,000.

The run was therefore not a test of the step-count hypothesis at all, and its curve
could not be compared to anything.

## Impact

12 minutes of GPU time, plus one round of reporting that had to be retracted. The
output directory was deleted rather than kept, because keeping an experiment that
did not test its stated variable only poisons later comparisons.

## Fix

`harness/check_experiment.py` now refuses to launch when the configuration makes the
stated variable inert. The concrete rule that would have caught this:

- if `epochs > 2` while `kl_limit` is left at its default, the declared variable
  cannot take effect; refuse and print the fix

More generally the checker compares the new spec's `single_variable` against the
baseline spec and requires exactly one differing key.

## Lesson

An experiment is only an experiment if the changed variable is actually free to move.
Check for the guard that will eat your variable before starting, not after.
