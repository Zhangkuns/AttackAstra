# Incident: results recorded without the model they came from

**Date:** 2026-12-09
**Severity:** wrong conclusion drawn from an unlabelled number

## What happened

The OPD curve `135 -> 121 -> 120` was recorded in the experiment log. Its architecture
(6 layers, 256 wide, flat) lived only in the trainer source, not in the metrics file
or the log.

Reading the number without reading the code led to the conclusion "online OPD does not
work" and that conclusion was repeated to the user. In fact the run used a 6L flat
network with about 95 optimizer steps per round, which is not comparable to a
16-layer 33.5M model at 13,544 steps.

## Impact

A wrong diagnosis was carried forward for several turns, and two follow-up experiments
were designed against the wrong premise.

## Fix

- the run record carries `model_spec` alongside the metrics
- `harness/experiments/<id>/spec.json` makes the architecture part of the record, not
  something to be recovered from source
- comparisons are refused when the two runs' `model_spec` differ and that difference
  is not the variable under test

## Lesson

A number without its architecture is not a measurement.
