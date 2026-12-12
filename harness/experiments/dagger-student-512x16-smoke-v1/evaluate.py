"""Run with PYTHONPATH=python from the repository root after the one-shard smoke."""
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from train_legend_opd import REWARD, Reward, Rollout, ShardQueue, build_model_and_teacher, parse_args


def digest(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


@torch.no_grad()
def main():
    torch.set_num_threads(1)
    spec = json.loads(Path(__file__).with_name('spec.json').read_text())
    source = Path(spec['source'])
    manifest = source.with_name('manifest.json')
    if digest(source) != spec['sha256']['source'] or digest(manifest) != spec['sha256']['manifest']:
        raise ValueError('unexpected inputs')
    meta = json.loads(manifest.read_text())
    data = Rollout.load(source)
    idx = np.r_[np.flatnonzero(data.searched)[:8], np.flatnonzero(~data.battle)[:8]]
    if len(idx) != 16 or data.rollout_version != 1:
        raise ValueError('expected V1 with both phases')
    batch = tuple(map(torch.from_numpy, (data.obs[idx], data.legal[idx], data.dense_previews(idx))))
    checkpoint = Path(spec['output']) / 'student.pt'
    common = ['--out', 'unused.pt', '--train-from', str(source.parent)]
    torch.manual_seed(spec['config']['seed'])
    _, initial, _ = build_model_and_teacher(parse_args(common + ['--student-512x16']), 'cpu')
    initial_logits, _ = initial.eval()(*batch)
    payload, model, _ = build_model_and_teacher(parse_args(common + ['--init', str(checkpoint)]), 'cpu')
    logits, values = model.eval()(*batch)
    delta = (initial_logits.softmax(-1) - logits.softmax(-1)).abs().max().item()
    heads = {name: (getattr(model, name).weight - getattr(initial, name).weight).abs().max().item()
             for name in ('battle_critic', 'outside_critic')}
    cfg = model.policy.backbone.config
    architecture = {k: getattr(cfg, k) for k in ('d_model', 'layers', 'heads', 'ffn_width', 'preview_dim')}
    contract = {k: meta[k] for k in ShardQueue.REPLAY_CONTRACT_FIELDS}
    checks = dict(
        architecture=model.policy.module_name == 'entity_v2' and cfg.use_entity_priors and
        architecture == dict(d_model=512, layers=16, heads=16, ffn_width=2048, preview_dim=10),
        contract=Reward.from_checkpoint(payload) == REWARD and payload['training']['source_contract'] == contract,
        finite=all(torch.isfinite(x).all().item() for x in (*model.parameters(), logits[batch[1]], values)),
        policy_changed=delta > 0, critics_changed=all(v > 0 for v in heads.values()))
    print(json.dumps(dict(commit=spec['commit'], training_commit=payload['training']['commit'],
                          checkpoint_sha256=digest(checkpoint), architecture=architecture,
                          parameters=sum(p.numel() for p in model.parameters()), source_contract=contract,
                          prob_max_abs_change=delta, weight_max_abs_change=heads, rows=idx.tolist(),
                          checks=checks, reload_checks_passed=sum(checks.values())), indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
