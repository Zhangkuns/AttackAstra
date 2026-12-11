#!/usr/bin/env python3
"""Probe delayed battle consequences in a frozen, flat EntityV2 policy."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "python"))
from astrals import Batch, Status
from entity_v2 import HERO_START, NUM_TOKENS, SCROLL_START, SUMMON_START, SUMMONS_PER_HERO, TILE_COUNT, TILE_OBS, TILE_START, decode_action
from eval_legend_model import BATTLE, CAMP, DEFEAT, VICTORY, evaluate_campaigns
from legend_tree_search import Advisor, Inference, Reward, Root, log_policy
from train_legend_ppo import PPOPolicy
from train_offline import checkpoint_model, load_checkpoint

FAMILIES = ("battle_end_turn", "battle_basic", "battle_scroll", "battle_summon")


def sha256(path):
    with open(path, "rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write_json(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def load_frozen(spec, device):
    for key in ("checkpoint", "sim_library", "seed_registry"):
        if sha256(spec[key]) != spec[f"{key}_sha256"]:
            raise RuntimeError(f"{key} digest mismatch")
    os.environ["ASTRALS_SIM_LIBRARY"] = str(Path(spec["sim_library"]).resolve())
    payload = load_checkpoint(Path(spec["checkpoint"]))
    policy = checkpoint_model(payload)
    model = PPOPolicy(policy, dual_critic=True, battle_critic_state=payload["ppo_battle_critic"],
                      outside_critic_state=payload["ppo_outside_critic"]).to(device).eval().requires_grad_(False)
    backbone = model.policy.backbone
    cfg = backbone.config
    if cfg.loop_steps != 1 or cfg.use_attn_res or cfg.layers != 6 or cfg.preview_dim <= 0:
        raise ValueError("expected flat 6-layer P2 with preview")
    return model, payload


def token_roles(pairs):
    """Linear map from residual tokens to paired actor, target and resource features."""
    roles = np.zeros((len(pairs), 3, NUM_TOKENS), dtype=np.float32)
    families = np.zeros((len(pairs), len(FAMILIES)), dtype=np.float32)
    for row, pair in enumerate(pairs):
        for sign, action in zip((1, -1), pair):
            decoded = decode_action(action)
            families[row, FAMILIES.index(decoded.family)] += sign
            if decoded.actor >= 0:
                roles[row, 0, HERO_START + decoded.actor] += sign
            if decoded.tile >= 0:
                roles[row, 1, TILE_START + decoded.tile] += sign
            if decoded.family == "battle_scroll":
                roles[row, 2, SCROLL_START + decoded.slot] += sign
            if decoded.family == "battle_summon":
                roles[row, 2, SUMMON_START + SUMMONS_PER_HERO * decoded.actor + decoded.slot] += sign
    return roles, families


@torch.inference_mode()
def tapped_policy(model, device, obs, legal, preview, pairs, layers, patch=None):
    backbone = model.policy.backbone
    roles, families = token_roles(pairs)
    roles = torch.as_tensor(roles, device=device)
    tensors = [torch.as_tensor(array, device=device) for array in (obs, legal, preview)]
    if patch is not None:
        layer, beta, deltas = patch
        beta = torch.as_tensor(beta, device=device, dtype=torch.float32)
        direction = torch.einsum("brt,rw->btw", roles, beta)
        norm2 = direction.square().sum((1, 2))
        gain = torch.as_tensor(deltas, device=device, dtype=torch.float32) / norm2.clamp_min(1e-20)
        shift = direction * gain[:, None, None]
        handle = backbone.encoder[layer - 1].register_forward_hook(lambda _m, _i, x: x + shift)
        try:
            scores = model.policy(*tensors).logits.float().cpu().numpy()
        finally:
            handle.remove()
        return scores, norm2.sqrt().cpu().numpy() * gain.abs().cpu().numpy()

    bank = {}

    def capture(layer, residual):
        bank[layer] = torch.bmm(roles, residual.float()).flatten(1)

    hooks = [backbone.encoder[layer - 1].register_forward_hook(
        lambda _m, _i, x, layer=layer: capture(layer, x)) for layer in layers if layer > 0]
    if 0 in layers:
        hooks.append(backbone.encoder[0].register_forward_pre_hook(lambda _m, args: capture(0, args[0])))
    try:
        scores = model.policy(*tensors).logits.float().cpu().numpy()
    finally:
        for hook in hooks:
            hook.remove()
    features = torch.stack([bank[layer] for layer in layers], dim=1).cpu().numpy()
    prev = preview[np.arange(len(obs)), pairs[:, 0]].astype(np.float32)
    prev -= preview[np.arange(len(obs)), pairs[:, 1]]
    return scores, features, np.column_stack([prev, families])


def hp_totals(obs):
    tiles = obs[:, TILE_OBS].reshape(len(obs), TILE_COUNT, 7)
    jobs, hp = tiles[..., 3], tiles[..., 4].clip(min=0)
    champions = (jobs >= 1) & (jobs <= 12)
    enemies = (jobs >= 13) & (jobs <= 39)  # Astrals and their spawned units, excluding minions.
    return np.column_stack(((hp * champions).sum(axis=1), (hp * enemies).sum(axis=1)))


def paired_seeds(seed, decision, count):
    data = int(seed).to_bytes(8, "little") + int(decision).to_bytes(8, "little")
    return [int.from_bytes(hashlib.blake2b(data + i.to_bytes(4, "little"), digest_size=8,
                                        person=b"aa-late-branch").digest(), "little") for i in range(count)]


def rollouts(source, scratch, infer, roots, cfg):
    """Replay both initial actions with common RNG and the same greedy continuation."""
    count = len(roots)
    for i, root in enumerate(roots):
        source.restore_into(i, root["snapshot"])
    obs, legal = source.observe()
    if not (np.array_equal(obs[:count], np.stack([r["obs"] for r in roots]))
            and np.array_equal(legal[:count], np.stack([r["legal"] for r in roots]))):
        raise RuntimeError("snapshot round trip changed probe inputs")
    worlds = cfg.branch_worlds
    lane_count = count * worlds * 2
    root_idx = np.repeat(np.arange(count, dtype=np.uint32), worlds * 2)
    # Preserve the full uint64 value even when the list mixes values above and below 2**63.
    seeds = np.repeat(np.array([paired_seeds(r["seed"], r["decision"], worlds) for r in roots], dtype=np.uint64).ravel(), 2)
    scratch.fork_battles_from(source, root_idx, seeds)
    obs, legal = scratch.observe()
    ref_hp = hp_totals(obs[:lane_count]).clip(min=1)
    actions = np.full(len(obs), -1, dtype=np.int32)
    actions[:lane_count] = np.repeat(np.stack([r["pair"] for r in roots]), worlds, axis=0).ravel()
    active = np.ones(lane_count, dtype=bool)
    terminal = np.zeros(lane_count, dtype=np.int8)
    horizon_scores = []
    for step in range(1, cfg.branch_limit + 1):
        obs, legal, result = scratch.step(actions)
        if (result[:lane_count, 3][active] != Status.OK).any():
            raise RuntimeError("invalid paired branch action")
        phase = obs[:lane_count, 0]
        terminal[active & ((phase == CAMP) | (phase == VICTORY))] = 1
        terminal[active & (phase == DEFEAT)] = -1
        active &= (phase == BATTLE) & (result[:lane_count, 2] == 0)
        if step in (1, cfg.intermediate_step) or (step < cfg.intermediate_step and not active.any()):
            hp = hp_totals(obs[:lane_count]) / ref_hp
            margin = np.clip(hp[:, 0] - hp[:, 1], -1, 1)
            margin[terminal != 0] = terminal[terminal != 0]
            horizon_scores.append(margin.reshape(count, worlds, 2))
        if not active.any() or step == cfg.branch_limit:
            break
        actions.fill(-1)
        slots = np.flatnonzero(active)
        logits, _ = infer(scratch, obs, legal, slots)
        actions[slots] = logits.argmax(axis=1)
    if len(horizon_scores) == 1:  # all lanes ended on the first action
        horizon_scores.append(horizon_scores[0])
    return horizon_scores[0], horizon_scores[1], terminal.reshape(count, worlds, 2)


def collect(spec, cfg, output, split):
    model, payload = load_frozen(spec, cfg.device)
    registry = json.loads(Path(spec["seed_registry"]).read_text())["splits"][split]
    seeds = [entry["campaign_seed"] for entry in registry["entries"][:cfg.episodes]]
    if len(seeds) != cfg.episodes:
        raise ValueError("seed registry shorter than preregistered prefix")
    frozen = Inference(model, cfg.device, cfg.batch_size, use_fast=False)
    rollout_infer = Inference(model, cfg.device, cfg.branch_batch * cfg.branch_worlds * 2, use_fast=False)
    roots = []
    counts = {"searched": 0, "selected": 0}
    capacity = cfg.batch_size * cfg.k
    with Batch(np.zeros(capacity, np.uint64), workers=cfg.workers, scenario="legend-full-random") as search:
        advisor = Advisor(search, capacity, frozen, Reward.from_checkpoint(payload), cfg)

        def select(env, active, decisions, battle_actions, obs, legal):
            slots = np.flatnonzero(active)
            logits, _, previews = frozen(env, obs, legal, slots, return_previews=True)
            actions = np.full(len(obs), -1, dtype=np.int32)
            actions[slots] = logits.argmax(axis=1)
            candidates = []
            for row in np.flatnonzero((obs[slots, 0] == BATTLE) & np.isin(battle_actions[slots], cfg.root_steps)):
                slot = slots[row]
                valid = logits[row, legal[slot]]
                if len(valid) > 1 and np.exp(log_policy(valid).max()) < cfg.tau:
                    candidates.append((row, Root(slot, obs[slot], legal[slot], valid, cfg,
                                                 battle_actions[slot], decisions[slot])))
            advisor.search_roots(env, [root for _, root in candidates])
            counts["searched"] += len(candidates)
            for row, root in candidates:
                greedy, alternative = actions[root.slot], root.choose(cfg)
                if alternative != greedy:
                    pending.append(dict(slot=int(root.slot), decision=int(decisions[root.slot]),
                                        pair=np.array([alternative, greedy], dtype=np.int16),
                                        preview=previews[row].copy(), snapshot=env.snapshot(root.slot)))
            return actions

        pending = []

        def record(_env, live_seeds, _active, _decisions, _battle_actions, obs, legal, _actions):
            for root in pending:
                slot = root.pop("slot")
                root.update(seed=int(live_seeds[slot]), obs=obs[slot].copy(), legal=legal[slot].copy())
                roots.append(root)
            pending.clear()

        campaign_summary, _ = evaluate_campaigns(model, seeds, batch_size=cfg.batch_size, workers=cfg.workers,
                                                 device=cfg.device, select_actions=select, on_decision=record,
                                                 max_decisions=cfg.max_decisions,
                                                 max_battle_actions=cfg.max_battle_actions)
    counts["selected"] = len(roots)
    print(f"{split}: {counts}, starting paired rollouts", flush=True)
    if not roots:
        raise RuntimeError("no search disagreements")
    horizon = ([], [], [])
    with Batch(np.zeros(cfg.branch_batch, np.uint64), workers=cfg.workers, scenario="legend-full-random") as source, \
         Batch(np.zeros(cfg.branch_batch * cfg.branch_worlds * 2, np.uint64), workers=cfg.workers,
               scenario="legend-full-random") as scratch:
        for start in range(0, len(roots), cfg.branch_batch):
            for parts, data in zip(horizon, rollouts(source, scratch, rollout_infer,
                                                     roots[start:start + cfg.branch_batch], cfg)):
                parts.append(data)
            if start % (cfg.branch_batch * 8) == 0:
                print(f"{split}: paired rollouts {min(len(roots), start + cfg.branch_batch)}/{len(roots)}", flush=True)
    arrays = {key: np.stack([root[key] for root in roots]) for key in ("obs", "legal", "preview", "pair")}
    arrays["seeds"] = np.array([root["seed"] for root in roots], dtype=np.uint64)
    arrays["decisions"] = np.array([root["decision"] for root in roots], dtype=np.int16)
    arrays.update(zip(("step1", "intermediate", "terminal"), (np.concatenate(parts) for parts in horizon)))
    batches = []
    for start in range(0, len(roots), cfg.batch_size):
        indices = slice(start, start + cfg.batch_size)
        scores, encoded, common = tapped_policy(model, cfg.device,
                                                *(arrays[key][indices] for key in ("obs", "legal", "preview", "pair")),
                                                cfg.layers)
        if not np.array_equal(scores.argmax(axis=1), arrays["pair"][indices, 1]):
            raise RuntimeError("tapped reference policy differs from collection greedy")
        batches.append((encoded, common))
    arrays["encoded"], arrays["common"] = [np.concatenate(parts) for parts in zip(*batches)]
    tmp = output / f"{split}.tmp.npz"
    np.savez_compressed(tmp, **arrays)
    tmp.replace(output / f"{split}.npz")
    write_json(output / f"{split}.json", {**counts, "campaign_summary": campaign_summary,
                                        "cache_sha256": sha256(output / f"{split}.npz"),
                                        "runtime_commit": git_head(), "torch_version": torch.__version__,
                                        "gpu_uuid": str(torch.cuda.get_device_properties(cfg.device).uuid)})


def ridge(features, target, l2):
    data = features.astype(np.float64)
    rms = np.sqrt(np.mean(data**2, axis=0)).clip(min=1e-5)
    scaled = data / rms
    gram = scaled.T @ scaled
    gram.flat[::len(gram) + 1] += len(data) * l2
    return np.linalg.solve(gram, scaled.T @ target) / rms


def targets(data, cfg):
    one, later, terminal = ((data[key][..., 0] - data[key][..., 1]).mean(axis=1)
                            for key in ("step1", "intermediate", "terminal"))
    done = (data["terminal"] != 0).all(axis=(1, 2))
    delayed = done & (one <= cfg.immediate_tolerance) & (later >= cfg.material_threshold) \
        & (terminal >= 2 * cfg.battle_win_threshold)
    return later - one, delayed, done


def cluster_ci(rows, seeds, n_boot, salt):
    unique, group = np.unique(seeds, return_inverse=True)
    counts = np.bincount(group)
    sums = np.bincount(group, weights=rows)
    index = np.random.default_rng(salt).integers(len(unique), size=(n_boot, len(unique)))
    boots = sums[index].sum(axis=1) / counts[index].sum(axis=1)
    return dict(mean=float(np.mean(rows)), ci95=np.quantile(boots, [0.025, 0.975]).tolist(),
                roots=len(rows), campaigns=len(unique))


def evaluate(spec, cfg, output):
    model, _ = load_frozen(spec, cfg.device)
    caches = {split: json.loads((output / f"{split}.json").read_text()) for split in (cfg.fit_split, cfg.eval_split)}
    for split, meta in caches.items():
        if sha256(output / f"{split}.npz") != meta["cache_sha256"] or git_head() != meta["runtime_commit"]:
            raise RuntimeError("cache provenance mismatch")
    with np.load(output / f"{cfg.fit_split}.npz") as train_npz, np.load(output / f"{cfg.eval_split}.npz") as test_npz:
        train, test = dict(train_npz), dict(test_npz)
    if np.intersect1d(train["seeds"], test["seeds"]).size:
        raise RuntimeError("fit and held-out campaigns overlap")
    target_train, delayed_train, done_train = targets(train, cfg)
    target_test, delayed, done_test = targets(test, cfg)
    layers = ["preview+family", *map(str, cfg.layers)]
    fit_predictions, predictions, betas, quality = {}, {}, {}, {}
    for label in layers:
        def design(data):
            if label == "preview+family":
                return data["common"]
            return np.column_stack([data["encoded"][:, cfg.layers.index(int(label))], data["common"]])
        x, y = design(train), design(test)
        beta = ridge(x, target_train, cfg.ridge_l2)
        fit_predictions[label], predictions[label], betas[label] = x @ beta, y @ beta, beta
        error = predictions[label] - target_test
        nonzero = np.abs(target_test) >= cfg.material_threshold
        quality[label] = {"mae": float(np.abs(error).mean()),
                          "sign_accuracy_nontrivial": float(np.mean((predictions[label][nonzero] > 0)
                                                                    == (target_test[nonzero] > 0))) if nonzero.any() else None}
    early, late = str(cfg.early_layer), str(cfg.late_layer)
    mae_gain = np.abs(predictions[early] - target_test) - np.abs(predictions[late] - target_test)
    readout_gain = cluster_ci(mae_gain * 100, test["seeds"], cfg.bootstrap, cfg.analysis_seed)
    delta = predictions[late] - predictions[early]
    cap = np.quantile(np.abs(fit_predictions[late] - fit_predictions[early]), cfg.patch_clip_quantile)
    delta_patch = np.clip(delta, -cap, cap)
    beta = betas[early][:test["encoded"].shape[-1]].reshape(3, -1)
    margins = np.empty((3, len(test["seeds"])))
    chosen = np.empty_like(margins, dtype=np.int16)
    patch_norm = np.empty(len(test["seeds"]))
    for start in range(0, len(test["seeds"]), cfg.batch_size):
        i = slice(start, start + cfg.batch_size)
        args = (model, cfg.device, *(test[key][i] for key in ("obs", "legal", "preview", "pair")), cfg.layers)
        scores, _, _ = tapped_policy(*args)
        pair = test["pair"][i]
        for arm in range(3):
            if arm:
                sign = 1 if arm == 1 else -1
                scores, patch_norm[i] = tapped_policy(*args, patch=(cfg.early_layer, beta, sign * delta_patch[i]))
            chosen[arm, i] = scores.argmax(axis=1)
            values = np.take_along_axis(scores, pair, axis=1)
            margins[arm, i] = values[:, 0] - values[:, 1]
    if not np.array_equal(chosen[0], test["pair"][:, 1]):
        raise RuntimeError("unpatched actions changed since collection")
    n_delayed = int(delayed.sum())
    delayed_campaigns = len(np.unique(test["seeds"][delayed]))
    adequate = n_delayed >= cfg.min_delayed_roots and delayed_campaigns >= cfg.min_delayed_campaigns
    movement = {}
    if n_delayed:
        for name, first, second in (("correct_minus_none", 1, 0), ("correct_minus_reversed", 1, 2),
                                    ("reversed_minus_none", 2, 0)):
            movement[name] = cluster_ci((margins[first] - margins[second])[delayed],
                                        test["seeds"][delayed], cfg.bootstrap, cfg.analysis_seed)
    primary_prep = [readout_gain["ci95"][0] - cfg.min_mae_gain_pp]
    if adequate:
        primary_prep.extend(movement[key]["ci95"][0] - cfg.min_margin_gain
                            for key in ("correct_minus_none", "correct_minus_reversed"))
    score = min(primary_prep) if adequate else 0.0
    if score < 0:
        # Report tie for insufficient precision and fail only when an adequate
        # sample rules out the preregistered minimum on one of the axes.
        upper = [readout_gain["ci95"][1] - cfg.min_mae_gain_pp]
        upper.extend(movement[key]["ci95"][1] - cfg.min_margin_gain
                     for key in ("correct_minus_none", "correct_minus_reversed"))
        score = -1.0 if min(upper) < 0 else 0.0
    summary = dict(spec_commit=spec["commit"], runtime_commit=git_head(), checkpoint_sha256=spec["checkpoint_sha256"],
                   sim_library_sha256=spec["sim_library_sha256"], seed_registry_sha256=spec["seed_registry_sha256"],
                   caches=caches, probe_quality=quality, layer_readout_mae_gain_pp=readout_gain,
                   fit_delayed_roots=int(delayed_train.sum()), fit_all_branches_terminal=int(done_train.sum()),
                   eval_all_branches_terminal=int(done_test.sum()), eval_delayed_roots=n_delayed,
                   eval_delayed_campaigns=delayed_campaigns, adequate_cohort=adequate,
                   patch_abs_gap_cap=float(cap), mean_patch_l2=float(patch_norm[delayed].mean()) if n_delayed else None,
                   mean_abs_gap_on_delayed=float(np.abs(delta_patch[delayed]).mean()) if n_delayed else None,
                   patch_margin_movement=movement,
                   delayed_pair_flips=dict(zip(("none", "correct", "reversed"), (margins[:, delayed] > 0).sum(axis=1).tolist())),
                   delayed_full_action_flips=dict(zip(("none", "correct", "reversed"),
                       (chosen[:, delayed] == test["pair"][delayed, 0]).sum(axis=1).tolist())),
                   mechanism_score=score)
    with (output / "metrics.jsonl").open("w") as stream:
        for i, (seed, decision) in enumerate(zip(test["seeds"], test["decisions"])):
            row = dict(seed=int(seed), decision=int(decision), pair=test["pair"][i].tolist(),
                       delayed=bool(delayed[i]), step1=test["step1"][i].tolist(),
                       intermediate=test["intermediate"][i].tolist(), terminal=test["terminal"][i].tolist(),
                       target=float(target_test[i]), probes={key: float(value[i]) for key, value in predictions.items()},
                       patch_delta=float(delta_patch[i]), patch_norm=float(patch_norm[i]),
                       margins=margins[:, i].tolist(), actions=chosen[:, i].tolist())
            stream.write(json.dumps(row, allow_nan=False, separators=(",", ":")) + "\n")
    write_json(output / "eval.json", summary)


def git_head():
    return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO, text=True).strip()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("experiment", type=Path)
    parser.add_argument("--collect")
    parser.add_argument("--device", required=True)
    args = parser.parse_args()
    spec = json.loads((args.experiment / "spec.json").read_text())
    cfg = SimpleNamespace(**spec["config"], device=args.device)
    torch.set_num_threads(cfg.threads)
    output = Path(spec["output"])
    output.mkdir(parents=True, exist_ok=True)
    if args.collect:
        if args.collect not in (cfg.fit_split, cfg.eval_split):
            parser.error("split is outside the declared protocol")
        collect(spec, cfg, output, args.collect)
    else:
        evaluate(spec, cfg, output)


if __name__ == "__main__":
    main()
