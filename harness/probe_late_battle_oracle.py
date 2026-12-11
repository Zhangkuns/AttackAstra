#!/usr/bin/env python3
"""Positive control for the frozen policy's response to an earlier probe edit."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from probe_late_battle import (cluster_ci, git_head, load_frozen, ridge, sha256,
                              tapped_policy, targets, write_json)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("experiment", type=Path)
    parser.add_argument("--device", required=True)
    args = parser.parse_args()
    spec = json.loads((args.experiment / "spec.json").read_text())
    cfg = SimpleNamespace(**spec["config"], device=args.device)
    torch.set_num_threads(cfg.threads)
    parent_path = Path(spec["parent_eval"])
    if sha256(parent_path) != spec["parent_eval_sha256"]:
        raise RuntimeError("parent eval digest changed")
    parent = json.loads(parent_path.read_text())
    for key in ("checkpoint_sha256", "sim_library_sha256", "seed_registry_sha256"):
        if parent[key] != spec[key]:
            raise RuntimeError(f"{key} differs from parent")
    datasets = []
    for split in (cfg.fit_split, cfg.eval_split):
        cache = Path(spec["cache_dir"]) / f"{split}.npz"
        if sha256(cache) != parent["caches"][split]["cache_sha256"]:
            raise RuntimeError(f"{split} cache differs from parent")
        with np.load(cache) as raw:
            datasets.append(dict(raw))
    train, test = datasets
    if np.intersect1d(train["seeds"], test["seeds"]).size:
        raise RuntimeError("fit and held-out campaigns overlap")
    train_target, _, _ = targets(train, cfg)
    target, delayed, _ = targets(test, cfg)
    design = {layer: [np.column_stack([data["encoded"][:, cfg.layers.index(layer)], data["common"]])
                      for data in datasets] for layer in (cfg.early_layer, cfg.late_layer)}
    early, late = cfg.early_layer, cfg.late_layer
    early_beta = ridge(design[early][0], train_target, cfg.ridge_l2)
    late_beta = ridge(design[late][0], train_target, cfg.ridge_l2)
    cap = np.quantile(np.abs(design[late][0] @ late_beta - design[early][0] @ early_beta), cfg.patch_clip_quantile)
    if not np.isclose(cap, parent["patch_abs_gap_cap"], rtol=1e-10, atol=1e-12):
        raise RuntimeError("parent patch cap failed to reproduce")
    oracle_gap = target - design[early][1] @ early_beta
    oracle_delta = np.clip(oracle_gap, -cap, cap)
    encoded_width = test["encoded"].shape[-1]
    patch_direction = early_beta[:encoded_width].reshape(3, -1)
    # Evaluate cases where the true prediction correction both exceeds the
    # preregistered material floor and favors the action with the higher target.
    cohort = (np.abs(target) >= cfg.material_threshold) & (np.abs(oracle_gap) >= cfg.material_threshold) \
        & (np.sign(oracle_gap) == np.sign(target))
    model, _ = load_frozen(spec, cfg.device)
    margins = np.empty((3, len(target)))
    actions = np.empty_like(margins, dtype=int)
    for start in range(0, len(target), cfg.batch_size):
        ids = slice(start, start + cfg.batch_size)
        batch = model, cfg.device, *(test[key][ids] for key in ("obs", "legal", "preview", "pair")), cfg.layers
        scores, _, _ = tapped_policy(*batch)
        for arm in range(3):
            if arm:
                sign = 1 if arm == 1 else -1
                scores, _ = tapped_policy(*batch, patch=(early, patch_direction, sign * oracle_delta[ids]))
            pair_scores = np.take_along_axis(scores, test["pair"][ids], axis=1)
            margins[arm, ids] = pair_scores[:, 0] - pair_scores[:, 1]
            actions[arm, ids] = scores.argmax(axis=1)
    if not np.array_equal(actions[0], test["pair"][:, 1]):
        raise RuntimeError("unpatched actions differ from the archived greedy action")
    movement = {name: cluster_ci(((margins[1] - margins[control]) * np.sign(target))[cohort],
                                 test["seeds"][cohort], cfg.bootstrap, cfg.analysis_seed)
                for name, control in (("oracle_minus_none", 0), ("oracle_minus_reversed", 2))}
    threshold = cfg.min_margin_gain
    lower = min(value["ci95"][0] for value in movement.values())
    upper = min(value["ci95"][1] for value in movement.values())
    adequate = (int(cohort.sum()) >= cfg.min_delayed_roots
                and len(np.unique(test["seeds"][cohort])) >= cfg.min_delayed_campaigns)
    score = (lower - threshold if lower > threshold else (-1.0 if upper < threshold else 0.0)) if adequate else 0.0
    quality = dict(zip(("none", "oracle", "reversed"),
                       ((margins * np.sign(target)[None, :])[:, cohort] > 0).sum(axis=1).tolist()))
    output = Path(spec["output"])
    output.mkdir(parents=True, exist_ok=True)
    with (output / "metrics.jsonl").open("w") as stream:
        for i, (seed, decision) in enumerate(zip(test["seeds"], test["decisions"])):
            stream.write(json.dumps(dict(seed=int(seed), decision=int(decision), target=float(target[i]),
                       oracle_delta=float(oracle_delta[i]), positive_control_cohort=bool(cohort[i]),
                       original_delayed=bool(delayed[i]), margins=margins[:, i].tolist(), actions=actions[:, i].tolist()),
                       allow_nan=False, separators=(",", ":")) + "\n")
    write_json(output / "eval.json", dict(code_commit=spec["commit"], runtime_commit=git_head(),
               parent_runtime_commit=parent["runtime_commit"], parent_eval_sha256=spec["parent_eval_sha256"],
               input_hashes={key: parent[key] for key in ("checkpoint_sha256", "sim_library_sha256", "seed_registry_sha256")},
               cache_sha256={split: value["cache_sha256"] for split, value in parent["caches"].items()},
               mean_abs_delta=float(np.abs(oracle_delta[cohort]).mean()), patch_abs_gap_cap=float(cap),
               oracle_cohort_roots=int(cohort.sum()), adequate_cohort=adequate, patch_margin_movement=movement,
               correct_pair_choices=quality, original_delayed_roots=int(delayed.sum()),
               original_delayed_actual_alternative=dict(zip(("none", "oracle", "reversed"),
                   (actions[:, delayed] == test["pair"][delayed, 0]).sum(axis=1).tolist())),
               oracle_control_score=score))


if __name__ == "__main__":
    main()
