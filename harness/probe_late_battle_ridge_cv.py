#!/usr/bin/env python3
"""Check whether selecting probe regularization on dev2 restores a late-layer advantage."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from probe_late_battle import cluster_ci, git_head, ridge, sha256, targets, write_json


def grouped_folds(seeds, count, salt):
    campaigns, inverse = np.unique(seeds, return_inverse=True)
    if len(campaigns) < count:
        raise ValueError("fewer training campaigns than cross-validation folds")
    order = np.random.default_rng(salt).permutation(len(campaigns))
    fold = np.empty(len(campaigns), dtype=int)
    fold[order] = np.arange(len(campaigns)) % count
    return fold[inverse]


def select_and_fit(features, target, folds, candidates):
    errors = []
    for penalty in candidates:
        residual = np.empty(len(target))
        for fold in np.unique(folds):
            held = folds == fold
            beta = ridge(features[~held], target[~held], penalty)
            residual[held] = (features[held] @ beta) - target[held]
        errors.append(float(np.abs(residual).mean()))
    best = min(range(len(errors)), key=lambda i: (errors[i], -candidates[i]))
    penalty = candidates[best]
    return ridge(features, target, penalty), penalty, dict(zip(map(str, candidates), errors))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("experiment", type=Path)
    args = parser.parse_args()
    spec = json.loads((args.experiment / "spec.json").read_text())
    cfg = SimpleNamespace(**spec["config"])
    parent_eval = Path(spec["parent_eval"])
    if sha256(parent_eval) != spec["parent_eval_sha256"]:
        raise RuntimeError("parent eval digest changed")
    parent = json.loads(parent_eval.read_text())
    data = []
    for split in (cfg.fit_split, cfg.eval_split):
        cache = Path(spec["cache_dir"]) / f"{split}.npz"
        if sha256(cache) != parent["caches"][split]["cache_sha256"]:
            raise RuntimeError(f"{split} cache does not match parent eval")
        with np.load(cache) as raw:
            data.append({key: raw[key] for key in ("seeds", "decisions", "encoded", "common",
                                                   "step1", "intermediate", "terminal")})
    train, test = data
    if np.intersect1d(train["seeds"], test["seeds"]).size:
        raise RuntimeError("fit and held-out campaigns overlap")
    folds = grouped_folds(train["seeds"], cfg.ridge_l2["folds"], cfg.analysis_seed)
    fit_target, _, _ = targets(train, cfg)
    target, _, _ = targets(test, cfg)
    absolute_errors, predictions, quality = {}, {}, {}
    for layer in [None, *cfg.layers]:
        label = "preview+family" if layer is None else str(layer)
        design = [part["common"] if layer is None else np.column_stack(
                  [part["encoded"][:, cfg.layers.index(layer)], part["common"]]) for part in data]
        beta, penalty, cv_errors = select_and_fit(design[0], fit_target, folds, cfg.ridge_l2["grid"])
        predictions[label] = design[1] @ beta
        absolute_errors[label] = np.abs(predictions[label] - target)
        quality[label] = dict(mae=float(absolute_errors[label].mean()), selected_l2=penalty, cv_mae=cv_errors)
    early, late = str(cfg.early_layer), str(cfg.late_layer)
    gain = cluster_ci(100 * (absolute_errors[early] - absolute_errors[late]),
                      test["seeds"], cfg.bootstrap, cfg.analysis_seed)
    lower, upper = gain["ci95"]
    threshold = cfg.min_mae_gain_pp
    score = lower - threshold if lower > threshold else (-1.0 if upper < threshold else 0.0)
    preview_gain = cluster_ci(100 * (absolute_errors["preview+family"] - absolute_errors[late]),
                              test["seeds"], cfg.bootstrap, cfg.analysis_seed)
    output = Path(spec["output"])
    output.mkdir(parents=True, exist_ok=True)
    with (output / "metrics.jsonl").open("w") as stream:
        for i, (seed, decision) in enumerate(zip(test["seeds"], test["decisions"])):
            stream.write(json.dumps(dict(seed=int(seed), decision=int(decision), target=float(target[i]),
                       predictions={label: float(values[i]) for label, values in predictions.items()}),
                       allow_nan=False, separators=(",", ":")) + "\n")
    write_json(output / "eval.json", dict(runtime_commit=git_head(), code_commit=spec["commit"],
               parent_runtime_commit=parent["runtime_commit"], parent_eval_sha256=spec["parent_eval_sha256"],
               input_hashes={key: parent[key] for key in ("checkpoint_sha256", "sim_library_sha256",
                                                         "seed_registry_sha256")},
               cache_sha256={split: value["cache_sha256"] for split, value in parent["caches"].items()},
               probe_quality=quality, layer_readout_mae_gain_pp=gain, late_vs_preview_mae_gain_pp=preview_gain,
               readout_score=score, evaluation_is_reused=True))


if __name__ == "__main__":
    main()
