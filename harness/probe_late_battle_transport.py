#!/usr/bin/env python3
"""Transport actual residual changes between depths in a frozen P2 policy."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from probe_late_battle import cluster_ci, git_head, load_frozen, sha256, token_roles, write_json
from entity_v2 import NUM_TOKENS, TILE_COUNT, TILE_OBS


@torch.inference_mode()
def forward(policy, inputs, layers=(), edit=None):
    """Run the actual packed policy path and hook residual outputs."""
    bank = {}
    hooks = []

    def capture(layer):
        def read(_module, _args, residual):
            bank[layer] = residual
        return read

    for layer in layers:
        hooks.append(policy.backbone.encoder[layer - 1].register_forward_hook(capture(layer)))
    if edit is not None:
        layer, addition = edit
        hooks.append(policy.backbone.encoder[layer - 1].register_forward_hook(
            lambda _module, _args, residual: residual + addition))
    try:
        scores = policy(*inputs).logits.float()
    finally:
        for hook in hooks:
            hook.remove()
    return scores, bank


def entity_mask(pair, device):
    roles, _ = token_roles(pair)
    selected = (roles != 0).any(axis=1)
    selected[:, 0] = True  # Global token also belongs to the battle scoring path.
    return torch.as_tensor(selected, device=device)[:, :, None]


def normalize(residual):
    centered = residual - residual.mean(dim=-1, keepdim=True)
    scale = centered.square().mean(dim=-1, keepdim=True).sqrt().clamp_min(1e-6)
    return centered / scale, scale


def counterfactual_hp(obs):
    """Deterministic enemy-health intervention with identical action/preview inputs."""
    modified = obs.copy()
    tiles = modified[:, TILE_OBS].reshape(len(obs), TILE_COUNT, 7)
    enemy = (tiles[..., 3] >= 13) & (tiles[..., 3] <= 39) & (tiles[..., 4] > 0)
    # Make healthy enemies fragile and injured enemies healthy. Keep all alive.
    hp, max_hp = tiles[..., 4], tiles[..., 5]
    hp[enemy] = np.where(hp[enemy] * 2 >= max_hp[enemy], 1, np.maximum(1, max_hp[enemy]))
    return modified


def margins(scores, pairs):
    values = scores.gather(1, pairs).cpu().numpy()
    return (values[:, 0] - values[:, 1]).astype(np.float64)


def read_cache(cache, expected):
    if sha256(cache) != expected:
        raise RuntimeError(f"cache digest differs for {cache}")
    with np.load(cache) as data:
        return {key: data[key] for key in data.files}


def calibration_sides(seeds, seed):
    campaigns, index = np.unique(seeds, return_inverse=True)
    chosen = np.zeros(len(campaigns), dtype=bool)
    chosen[np.random.default_rng(seed).permutation(len(campaigns))[:len(campaigns) // 2]] = True
    return chosen[index]


def ci_minimum(metrics, threshold, adequate):
    if not adequate:
        return 0.0
    low = min(result['ci95'][0] for result in metrics.values())
    high = min(result['ci95'][1] for result in metrics.values())
    return low - threshold if low > threshold else (-1.0 if high < threshold else 0.0)


@torch.inference_mode()
def calibrate(spec, cfg):
    model, _ = load_frozen(spec, cfg.device)
    data = read_cache(Path(spec['cache']), spec['cache_sha256'])
    count = len(data['seeds'])
    clean_margins = np.empty(count)
    true_margins = np.empty(count)
    same_layer = np.empty(count)
    early_margins = np.empty((len(cfg.doses), 2, count))
    change_rms = np.empty(count)
    early, late = cfg.early_layer, cfg.late_layer
    for start in range(0, count, cfg.batch_size):
        sl = slice(start, start + cfg.batch_size)
        obs, legal, preview, pair = (data[key][sl] for key in ('obs', 'legal', 'preview', 'pair'))
        inputs = tuple(torch.as_tensor(array, device=cfg.device) for array in (obs, legal, preview))
        pairs = torch.as_tensor(pair, device=cfg.device, dtype=torch.long)
        mask = entity_mask(pair, cfg.device)
        policy = model.policy
        modified = (torch.as_tensor(counterfactual_hp(obs), device=cfg.device), *inputs[1:])
        orig, orig_states = forward(policy, inputs, (early, late))
        donor, donor_states = forward(policy, modified, (early, late))
        clean_margins[sl], true_margins[sl] = margins(orig, pairs), margins(donor, pairs)
        if not np.array_equal(orig.argmax(dim=1).cpu().numpy(), pair[:, 1]):
            raise RuntimeError('unpatched greedy action differs from cache')
        _, scale = normalize(orig_states[early])
        old, _ = normalize(orig_states[late])
        new, _ = normalize(donor_states[late])
        delta = (new - old) * mask
        change_rms[sl] = delta.square().sum((1, 2)).div(mask.sum((1, 2)) * delta.shape[-1]).sqrt().cpu().numpy()
        same_layer[sl] = margins(forward(policy, inputs, edit=(early, (donor_states[early] - orig_states[early]) * mask))[0], pairs)
        for dose_index, dose in enumerate(cfg.doses):
            for arm, sign in enumerate((1, -1)):
                scores, _ = forward(policy, inputs, edit=(early, sign * dose * delta * scale))
                early_margins[dose_index, arm, sl] = margins(scores, pairs)
    desired = true_margins - clean_margins
    eligible = np.abs(desired) >= cfg.min_input_margin_shift
    tune = calibration_sides(data['seeds'], cfg.analysis_seed)
    fit, check = eligible & tune, eligible & ~tune
    if not fit.any() or not check.any():
        raise RuntimeError('insufficient counterfactual margin changes')
    correct = np.sign(desired)
    clean_gains = (early_margins[:, 0] - clean_margins) * correct
    reverse_gains = (early_margins[:, 0] - early_margins[:, 1]) * correct
    tune_scores = np.minimum(clean_gains[:, fit].mean(axis=1), reverse_gains[:, fit].mean(axis=1))
    chosen = int(np.argmax(tune_scores))
    measure = dict(correct_minus_clean=clean_gains[chosen], correct_minus_reversed=reverse_gains[chosen])
    stats = {name: cluster_ci(rows[check], data['seeds'][check], cfg.bootstrap, cfg.analysis_seed)
             for name, rows in measure.items()}
    repeats = len(np.unique(data['seeds'][check]))
    adequate = int(check.sum()) >= cfg.min_roots and repeats >= cfg.min_campaigns
    score = ci_minimum(stats, cfg.min_margin_gain, adequate)
    output = Path(spec['output'])
    output.mkdir(parents=True, exist_ok=True)
    with (output / 'metrics.jsonl').open('w') as stream:
        for i, seed in enumerate(data['seeds']):
            stream.write(json.dumps(dict(seed=int(seed), decision=int(data['decisions'][i]), tune=bool(tune[i]),
                                        eligible=bool(eligible[i]), clean=clean_margins[i], donor=true_margins[i],
                                        same_layer=same_layer[i], edits=early_margins[:, :, i].tolist())) + '\n')
    write_json(output / 'eval.json', dict(
        runtime_commit=git_head(), code_commit=spec['commit'], cache_sha256=spec['cache_sha256'],
        checkpoint_sha256=spec['checkpoint_sha256'], sim_library_sha256=spec['sim_library_sha256'],
        seed_registry_sha256=spec['seed_registry_sha256'], torch_version=torch.__version__,
        eligible_tune_roots=int(fit.sum()), eligible_check_roots=int(check.sum()), check_campaigns=repeats,
        dose_selected=cfg.doses[chosen], dose_scores_tune=dict(zip(map(str, cfg.doses), tune_scores.tolist())),
        normalized_delta_cap=float(np.quantile(change_rms[fit], cfg.cap_quantile)) * cfg.doses[chosen],
        mean_abs_input_margin_shift=float(np.abs(desired[check]).mean()), gains=stats,
        same_layer_gain=cluster_ci(((same_layer - clean_margins) * correct)[check], data['seeds'][check],
                                   cfg.bootstrap, cfg.analysis_seed), calibration_score=score))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('experiment', type=Path)
    parser.add_argument('--device', required=True)
    args = parser.parse_args()
    spec = json.loads((args.experiment / 'spec.json').read_text())
    cfg = SimpleNamespace(**spec['config'], device=args.device)
    torch.set_num_threads(cfg.threads)
    calibrate(spec, cfg)


if __name__ == '__main__':
    main()
