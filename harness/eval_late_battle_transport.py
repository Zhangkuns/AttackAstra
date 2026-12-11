#!/usr/bin/env python3
"""Measure whether advancing same-root late residuals rescues delayed decisions."""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from probe_late_battle import cluster_ci, git_head, load_frozen, sha256, targets, write_json
from probe_late_battle_ridge_cv import grouped_folds, select_and_fit
from probe_late_battle_transport import ci_minimum, entity_mask, forward, margins, normalize, read_cache

ARMS = ('clean', 'same_root_late', 'same_root_middle', 'wrong_root_late')


def load_holdout(spec):
    collection_path = Path(spec['collection_spec'])
    if sha256(collection_path) != spec['collection_spec_sha256']:
        raise RuntimeError('collection protocol changed since registration')
    collection = json.loads(collection_path.read_text())
    registry = Path(collection['seed_registry'])
    if sha256(registry) != collection['seed_registry_sha256']:
        raise RuntimeError('campaign registry changed')
    registry_splits = json.loads(registry.read_text())['splits']
    pieces, digests, seen = [], {}, set()
    for shard in collection['shards']:
        folder = Path(spec['holdout_cache_dir'])
        meta = json.loads((folder / f'{shard}.json').read_text())
        piece = read_cache(folder / f'{shard}.npz', meta['cache_sha256'])
        registered = {row['campaign_seed'] for row in registry_splits[shard]['entries']}
        keys = set(zip(piece['seeds'].tolist(), piece['decisions'].tolist()))
        if (meta['runtime_commit'] != spec['collection_runtime_commit'] or
                meta['campaign_summary']['episodes'] != len(registered) or
                meta['selected'] != len(piece['seeds']) or len(keys) != len(piece['seeds']) or
                seen & registered or not set(piece['seeds'].tolist()).issubset(registered)):
            raise RuntimeError(f'collection provenance or seed coverage mismatch for {shard}')
        seen.update(registered)
        digests[shard] = meta['cache_sha256']
        pieces.append(piece)
    merged = {key: np.concatenate([piece[key] for piece in pieces]) for key in pieces[0]}
    order = np.lexsort((merged['decisions'], merged['seeds']))
    return {key: value[order] for key, value in merged.items()}, digests, seen


def measure_readout(train, holdout, cfg):
    development_target, _, _ = targets(train, cfg)
    holdout_target, _, _ = targets(holdout, cfg)
    folds = grouped_folds(train['seeds'], cfg.ridge_folds, cfg.analysis_seed)
    results, errors = {}, {}
    for layer in (None, *cfg.layers):
        name = 'preview+family' if layer is None else str(layer)
        matrices = [data['common'] if layer is None else np.column_stack(
            (data['encoded'][:, cfg.layers.index(layer)], data['common'])) for data in (train, holdout)]
        beta, penalty, _ = select_and_fit(matrices[0], development_target, folds, cfg.ridge_grid)
        predictions = matrices[1] @ beta
        error = np.abs(predictions - holdout_target)
        results[name] = dict(mae=float(error.mean()), l2=penalty)
        errors[name] = error
    late, early = str(cfg.late_layer), str(cfg.early_layer)
    gains = {name: cluster_ci(100 * (errors[control] - errors[late]), holdout['seeds'],
                              cfg.bootstrap, cfg.analysis_seed)
             for name, control in (('late_minus_early', early), ('late_minus_preview', 'preview+family'))}
    return results, gains


def rms(values, mask):
    return (values.square().sum((1, 2)) / (mask.sum((1, 2)) * values.shape[2])).sqrt()


def norm_match(direction, selected, target_norm):
    masked = torch.where(selected, direction, 0.0)
    source_norm = rms(masked, selected)
    if not (source_norm > 1e-8).all():
        raise RuntimeError('cannot match a zero activation direction')
    return masked * (target_norm / source_norm)[:, None, None]


def wrong_root_indices(seeds):
    # A deterministic cyclic permutation. Try one complete order of offsets
    # starting at half a dataset so rows from the same campaign never donate.
    n = len(seeds)
    if n < 2:
        raise ValueError('wrong-root control requires multiple roots')
    order = np.arange(n)
    for offset in range(max(1, n // 2), n):
        partner = (order + offset) % n
        if np.all(seeds != seeds[partner]):
            return partner
    raise RuntimeError('no cyclic shift with cross-campaign donors')


@torch.inference_mode()
def patch_policy(model, data, cfg, cap, dose):
    policy = model.policy
    keys = ('obs', 'legal', 'preview', 'pair')
    count = len(data['seeds'])
    results = np.empty((len(ARMS), count))
    choices = np.empty((len(ARMS), count), dtype=np.int16)
    dose_rms = np.empty(count)
    partners = wrong_root_indices(data['seeds'])
    early, middle, late = cfg.early_layer, cfg.middle_layer, cfg.late_layer
    for start in range(0, count, cfg.batch_size):
        sl = slice(start, start + cfg.batch_size)
        obs, legal, preview, pair = (data[key][sl] for key in keys)
        inputs = tuple(torch.as_tensor(array, device=cfg.device) for array in (obs, legal, preview))
        pairs = torch.as_tensor(pair, device=cfg.device, dtype=torch.long)
        wrong_inputs = tuple(torch.as_tensor(data[key][partners[sl]], device=cfg.device) for key in keys[:3])
        original, layers = forward(policy, inputs, (early, middle, late))
        _, wrong = forward(policy, wrong_inputs, (early, late))
        base, scale = normalize(layers[early])
        mask = entity_mask(pair, cfg.device)
        late_direction = normalize(layers[late])[0] - base
        middle_direction = normalize(layers[middle])[0] - base
        wrong_direction = normalize(wrong[late])[0] - normalize(wrong[early])[0]
        target_norm = (dose * rms(late_direction * mask, mask)).clamp_max(cap)
        dose_rms[sl] = target_norm.cpu().numpy()
        results[0, sl], choices[0, sl] = margins(original, pairs), original.argmax(dim=1).cpu().numpy()
        for arm, direction in enumerate((late_direction, middle_direction, wrong_direction), start=1):
            addition = norm_match(direction, mask, target_norm) * scale
            scores, _ = forward(policy, inputs, edit=(early, addition))
            results[arm, sl], choices[arm, sl] = margins(scores, pairs), scores.argmax(dim=1).cpu().numpy()
    if not np.array_equal(data['pair'][:, 1], choices[0]):
        raise RuntimeError('unpatched inference fails to reproduce the greedy choice')
    return results, choices, dose_rms


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('experiment', type=Path)
    parser.add_argument('--device', required=True)
    args = parser.parse_args()
    spec = json.loads((args.experiment / 'spec.json').read_text())
    cfg = SimpleNamespace(**spec['config'], device=args.device)
    torch.set_num_threads(cfg.threads)
    calibration_file = Path(spec['calibration_eval'])
    if sha256(calibration_file) != spec['calibration_eval_sha256']:
        raise RuntimeError('calibration changed since preregistration')
    calibration = json.loads(calibration_file.read_text())
    if calibration['calibration_score'] <= 0 or calibration['cache_sha256'] != spec['dev_cache_sha256']:
        raise RuntimeError('calibration did not pass on the specified dev cache')
    for key in ('checkpoint_sha256', 'sim_library_sha256'):
        if spec[key] != calibration[key]:
            raise RuntimeError(f'calibration {key} mismatch')
    train = read_cache(Path(spec['dev_cache']), spec['dev_cache_sha256'])
    data, hashes, registered = load_holdout(spec)
    if registered & set(train['seeds'].tolist()):
        raise RuntimeError('development and holdout seed overlap')
    model, _ = load_frozen(spec, cfg.device)
    _, delayed, done = targets(data, cfg)
    stats, readout_gains = measure_readout(train, data, cfg)
    records, choices, dose_rms = patch_policy(model, data, cfg, calibration['normalized_delta_cap'],
                                             calibration['dose_selected'])
    cohort_seeds = data['seeds'][delayed]
    adequate = int(delayed.sum()) >= cfg.min_delayed_roots and len(np.unique(cohort_seeds)) >= cfg.min_delayed_campaigns
    contrasts = {name: cluster_ci((records[1] - records[arm])[delayed], cohort_seeds, cfg.bootstrap, cfg.analysis_seed)
                 for arm, name in ((0, 'late_minus_clean'), (2, 'late_minus_middle'), (3, 'late_minus_wrong_root'))} if delayed.any() else {}
    readout_score = ci_minimum(readout_gains, cfg.min_mae_gain_pp, True)
    patch_score = ci_minimum(contrasts, cfg.min_margin_gain, adequate)
    score = min(patch_score, readout_score) if adequate else 0.0
    full_flip = choices == data['pair'][None, :, 0]
    result = dict(runtime_commit=git_head(), code_commit=spec['commit'],
                  collection_runtime_commit=spec['collection_runtime_commit'], calibration_runtime_commit=calibration['runtime_commit'],
                  calibration_eval_sha256=spec['calibration_eval_sha256'], checkpoint_sha256=spec['checkpoint_sha256'],
                  sim_library_sha256=spec['sim_library_sha256'], seed_registry_sha256=spec['seed_registry_sha256'],
                  dev_cache_sha256=spec['dev_cache_sha256'], holdout_cache_sha256=hashes,
                  campaigns_registered=len(registered), roots=len(data['seeds']), roots_with_complete_worlds=int(done.sum()),
                  delayed_roots=int(delayed.sum()), delayed_campaigns=len(np.unique(cohort_seeds)), adequate_cohort=adequate,
                  dose_mean_rms=float(dose_rms[delayed].mean()) if delayed.any() else None,
                  dose_cap_rms=calibration['normalized_delta_cap'],
                  probe_quality=stats, readout_gains=readout_gains, patch_contrasts=contrasts,
                  delayed_alternative_as_argmax=dict(zip(ARMS, full_flip[:, delayed].sum(axis=1).tolist())),
                  delayed_pair_flips=dict(zip(ARMS, (records[:, delayed] > 0).sum(axis=1).tolist())),
                  argmax_alternative_all=dict(zip(ARMS, full_flip.sum(axis=1).tolist())),
                  readout_score=readout_score, patch_score=patch_score, timing_score=score,
                  delayed_roots_by_shard=dict(Counter((str((int(seed) - min(registered)) // 256) for seed in cohort_seeds))))
    output = Path(spec['output'])
    output.mkdir(parents=True, exist_ok=True)
    with (output / 'metrics.jsonl').open('w') as stream:
        for i, seed in enumerate(data['seeds']):
            stream.write(json.dumps(dict(seed=int(seed), decision=int(data['decisions'][i]), delayed=bool(delayed[i]),
                                         pair=data['pair'][i].tolist(), step1=data['step1'][i].tolist(),
                                         step4=data['intermediate'][i].tolist(), terminal=data['terminal'][i].tolist(),
                                         action_margins=dict(zip(ARMS, records[:, i].tolist())),
                                         chosen=dict(zip(ARMS, choices[:, i].tolist())), dose_rms=dose_rms[i]),
                                    allow_nan=False, separators=(',', ':')) + '\n')
    write_json(output / 'eval.json', result)


if __name__ == '__main__':
    main()
