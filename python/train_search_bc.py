#!/usr/bin/env python3
"""Train a fresh Legend 12 policy on legend-exit-v1 search and rollout targets."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
import time

import numpy as np
import torch
from torch.nn import functional as F

from astrals import LEGEND_PREVIEW_DIM
from legend_cohort import COHORT, EPISODES, cohort_seeds, valid_eval_count
from eval_legend_model import BATTLE, CAMP, DRAFT, MAX_BATTLE_ACTIONS, MAX_DECISIONS, evaluate_campaigns
from fast_entity_v2 import _configure_cuda_math
from offline_data import ABI, ACTION_COUNT, CONTRACT, OBS_FIELDS
from train_legend_ppo import PPOPolicy, REGISTRY, last_checkpoint_path
from train_offline import (
    CHECKPOINT_FORMAT, checkpoint_model, feature_schema, load_checkpoint, make_policy,
    metrics_path, save_checkpoint, selection_key,
)

SCHEMA = "legend-exit-v1"
METHOD = "search_bc"
ANCHOR = (REGISTRY.parents[2] / ".local/offline-training/p7-p2-ablation"
          / "p2-struct-anneal-100m/best.pt")
ADDITIONAL_REGISTRY = REGISTRY.with_name("teacher-v2-preregistration.json")
MODEL_KWARGS = dict(d_model=384, layers=16, heads=12, ffn_width=1536, dropout=0.0,
                    use_entity_priors=True, preview_dim=LEGEND_PREVIEW_DIM,
                    loop_steps=1, use_attn_res=True, attn_res_block_layers=2)
ROOT_WIDTH = 4
OVERRIDE_WEIGHT = 8.0
HARD_OVERRIDE_TARGET = False
# Weight of the log-space score regression on searched rows. The teacher's score is
# score_i = log_prior_i + q_i / strength, and because softmax is shift-invariant its
# per-row-demeaned value is exactly log(root_probs_i). Regressing the student's logits
# on that (instead of only KL to the softmax) keeps the *magnitude* of the search
# advantage, which KL loses once the distribution saturates.
SCORE_WEIGHT = 1.0
VALUE_WEIGHT = 0.5
LR = 3e-4
WEIGHT_DECAY = 0.01
BETAS = (0.9, 0.95)
EPS = 1e-5
CLIP = 1.0
ROW_ARRAYS = {
    "obs": (np.int16, (OBS_FIELDS,)),
    "legal_packed": (np.uint8, (ACTION_COUNT // 8,)),
    "action": (np.int16, ()),
    "was_searched": (np.bool_, ()),
    "was_override": (np.bool_, ()),
    "is_battle": (np.bool_, ()),
    "root_actions": (np.int16, (ROOT_WIDTH,)),
    "root_probs": (np.float32, (ROOT_WIDTH,)),
    "battle_return": (np.float32, ()),
    "campaign_return": (np.float32, ()),
    "won": (np.bool_, ()),
    "cleared": (np.int8, ()),
    "battle_idx": (np.int8, ()),
    "seed": (np.uint64, ()),
}


@dataclass(frozen=True)
class Shard:
    path: Path
    rows: int


@dataclass(frozen=True)
class CachedShard:
    source: Shard
    arrays: dict[str, np.ndarray]
    seeds: frozenset[int]


def file_sha256(path: Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def read_registry(preregistration: Path) -> tuple[set[int], list[int]]:
    splits = json.loads(preregistration.read_text())["splits"]
    dev = cohort_seeds()
    registries = [splits]
    for baseline in (REGISTRY, ADDITIONAL_REGISTRY):
        if baseline.is_file() and baseline.resolve() != preregistration.resolve():
            registries.append(json.loads(baseline.read_text())["splits"])
    held_out = {int(row["campaign_seed"]) for registry in registries for split, info in registry.items()
                if split != "train" for row in info["entries"]}
    return held_out.union(dev), dev


def read_manifests(directories: list[Path]) -> tuple[list[Shard], list[dict]]:
    shards, manifests, seen = [], [], set()
    for directory in directories:
        directory = directory.resolve()
        manifest_path = directory / "manifest.json"
        raw = manifest_path.read_bytes()
        manifest = json.loads(raw)
        entries = manifest.get("shards")
        if manifest.get("schema") != SCHEMA or not isinstance(entries, list) or not entries:
            raise ValueError(f"{directory}: expected a nonempty {SCHEMA} manifest")
        if manifest.get("complete") is False:
            raise ValueError(f"{directory}: collection is still in progress")
        if manifest.get("preview_bitorder", "big") != "big":
            raise ValueError(f"{directory}: expected big-endian packed legal masks")
        start = len(shards)
        for entry in entries:
            relative = Path(entry["path"])
            path = (directory / relative).resolve()
            rows = entry["rows"]
            if (relative.is_absolute() or ".." in relative.parts or directory not in path.parents
                    or path in seen or type(rows) is not int or rows < 1 or path.suffix != ".npz"):
                raise ValueError(f"{directory}: invalid shard entry {entry!r}")
            seen.add(path)
            shards.append(Shard(path, rows))
        rows = sum(shard.rows for shard in shards[start:])
        if "rows" in manifest and manifest["rows"] != rows:
            raise ValueError(f"{directory}: manifest row count differs from shard totals")
        manifests.append(dict(path=str(manifest_path), sha256=hashlib.sha256(raw).hexdigest(),
                              rows=rows, shards=len(entries), reward=manifest.get("reward")))
    return shards, manifests


def read_array(arrays, name, dtype, shape):
    if name not in arrays.files:
        raise ValueError(f"missing array {name}")
    array = arrays[name]
    if array.dtype != dtype or array.ndim != len(shape) or any(
        want != -1 and want != got for want, got in zip(shape, array.shape)
    ):
        raise ValueError(f"{name}: expected {np.dtype(dtype)} {shape}, got {array.dtype} {array.shape}")
    return array


def preview_indices(rows, offsets):
    starts = offsets[rows]
    counts = offsets[rows + 1] - starts
    batch_rows = np.repeat(np.arange(len(rows)), counts)
    starts_in_batch = counts.cumsum() - counts
    sparse_indices = np.arange(len(batch_rows)) + np.repeat(starts - starts_in_batch, counts)
    return batch_rows, sparse_indices


def validate_rows(data, rows):
    legal = np.unpackbits(data["legal_packed"][rows], axis=1).view(np.bool_)
    action = data["action"][rows]
    root = data["root_actions"][rows]
    prob = data["root_probs"][rows]
    searched = data["was_searched"][rows]
    active = root != -1
    idx = np.arange(len(action))
    if ((action < 0) | (action >= ACTION_COUNT)).any() or not legal[idx, action].all():
        raise ValueError("invalid chosen action")
    if ((root < -1) | (root >= ACTION_COUNT)).any() or not legal[idx[:, None], root.clip(min=0)][active].all():
        raise ValueError("invalid root action")
    sorted_roots = np.sort(root, axis=1)
    repeated = (sorted_roots[:, 1:] == sorted_roots[:, :-1]) & (sorted_roots[:, 1:] >= 0)
    if (repeated.any() or not np.isfinite(prob).all() or (prob < 0).any() or prob[~active].any()
            or not np.allclose(prob.sum(axis=1), 1.0, atol=1e-6, rtol=0)):
        raise ValueError("invalid root probability distribution")
    if (not np.array_equal(root[~searched, 0], action[~searched])
            or (root[~searched, 1:] != -1).any()):
        raise ValueError("nonsearched rows must record the chosen-action one-hot target")
    batch_rows, entries = preview_indices(rows, data["preview_row_offsets"])
    preview_actions = data["preview_actions"][entries]
    if not legal[batch_rows, preview_actions].all():
        raise ValueError("preview for illegal action")
    pairs = batch_rows * ACTION_COUNT + preview_actions
    if (pairs[1:] <= pairs[:-1]).any() and len(np.unique(pairs)) != len(pairs):
        raise ValueError("duplicate preview action in a row")


def read_shard(shard: Shard, held_out: set[int]) -> CachedShard:
    try:
        with np.load(shard.path, allow_pickle=False) as arrays:
            seeds = frozenset(np.unique(read_array(arrays, "seed", np.uint64, (shard.rows,))).tolist())
            overlap = seeds & held_out
            if overlap:
                raise ValueError(f"contains held-out campaign seed {min(overlap)}")
            data = {}
            for name, (dtype, tail) in ROW_ARRAYS.items():
                if name == "seed":
                    continue
                array = read_array(arrays, name, dtype, (shard.rows, *tail))
                if name not in ("won", "cleared", "battle_idx"):
                    data[name] = array
            offsets = read_array(arrays, "preview_row_offsets", np.int64, (shard.rows + 1,))
            actions = read_array(arrays, "preview_actions", np.int16, (-1,))
            values = read_array(arrays, "preview_vals", np.int16, (len(actions), LEGEND_PREVIEW_DIM))
        battle = data["is_battle"]
        phase = data["obs"][:, 0]
        if not np.isin(phase, (BATTLE, CAMP, DRAFT)).all() or not np.array_equal(battle, phase == BATTLE):
            raise ValueError("is_battle must match the observation phase on live decisions")
        if (offsets[0] != 0 or offsets[-1] != len(actions) or (offsets[1:] < offsets[:-1]).any()
                or np.diff(offsets)[~battle].any()):
            raise ValueError("invalid sparse preview row offsets")
        if ((actions < 0) | (actions >= ACTION_COUNT)).any():
            raise ValueError("preview action out of range")
        if not all(np.isfinite(data[name]).all() for name in ("battle_return", "campaign_return")):
            raise ValueError("critic returns must be finite")
        if not np.array_equal(data["battle_return"][battle], data["campaign_return"][battle]):
            raise ValueError("battle_return must equal campaign_return on battle rows in legend-exit-v1")
        if (data["was_searched"] & ~battle).any() or (data["was_override"] & ~data["was_searched"]).any():
            raise ValueError("search is battle-only and overrides require search")
        data.update(preview_row_offsets=offsets, preview_actions=actions, preview_vals=values)
        for start in range(0, shard.rows, 4096):
            validate_rows(data, np.arange(start, min(start + 4096, shard.rows)))
        return CachedShard(shard, data, seeds)
    except (ValueError, OSError) as exc:
        raise ValueError(f"{shard.path}: {exc}") from exc


class CachedSplit:
    """Index cached fixed-width and sparse shard columns as one row space."""

    def __init__(self, shards: list[Shard], held_out: set[int]):
        self.shards = [read_shard(shard, held_out) for shard in shards]
        self.ends = np.cumsum([shard.source.rows for shard in self.shards])
        self.rows = int(self.ends[-1])
        self.seeds = set().union(*(shard.seeds for shard in self.shards))
        self.bytes = sum(arr.nbytes for shard in self.shards for arr in shard.arrays.values())

    def minibatch(self, row_ids):
        shape = len(row_ids)
        names = ("obs", "legal_packed", "action", "root_actions", "root_probs", "was_searched", "was_override")
        result = {name: np.empty((shape, *ROW_ARRAYS[name][1]), dtype=ROW_ARRAYS[name][0]) for name in names}
        result["returns"] = np.empty(shape, dtype=np.float32)
        result["preview"] = np.zeros((shape, ACTION_COUNT, LEGEND_PREVIEW_DIM), dtype=np.int16)
        shard_indices = self.ends.searchsorted(row_ids, side="right")
        for shard_index in np.unique(shard_indices):
            positions = np.flatnonzero(shard_indices == shard_index)
            rows = row_ids[positions] - (self.ends[shard_index - 1] if shard_index else 0)
            data = self.shards[shard_index].arrays
            for name in names:
                result[name][positions] = data[name][rows]
            result["returns"][positions] = np.where(data["is_battle"][rows], data["battle_return"][rows],
                                                   data["campaign_return"][rows])
            batch_rows, entries = preview_indices(rows, data["preview_row_offsets"])
            result["preview"][positions[batch_rows], data["preview_actions"][entries]] = data["preview_vals"][entries]
        result["legal"] = np.unpackbits(result.pop("legal_packed"), axis=1).view(np.bool_)
        return result

    def batches(self, batch_size, rng, limit):
        row_order = rng.permutation(self.rows) if rng is not None else np.arange(self.rows)
        if limit is not None:
            row_order = row_order[:limit * batch_size]
        for start in range(0, len(row_order), batch_size):
            yield self.minibatch(row_order[start:start + batch_size])


def load_data(directories, validation_dirs, held_out):
    train_shards, manifests = read_manifests(directories)
    val_manifests = []
    if validation_dirs:
        val_shards, val_manifests = read_manifests(validation_dirs)
    else:
        train_shards, val_shards = train_shards[:-1], train_shards[-1:]
    if not train_shards or not val_shards:
        raise ValueError("need a train and a validation shard; use --val-data for a one-shard train manifest")
    if {shard.path for shard in train_shards} & {shard.path for shard in val_shards}:
        raise ValueError("a shard appears in both training and validation")
    train, val = (CachedSplit(shards, held_out) for shards in (train_shards, val_shards))
    overlap = train.seeds & val.seeds
    if overlap:
        raise ValueError(f"training and validation share campaign seed {min(overlap)}")
    data_manifest = dict(schema=SCHEMA, train=manifests, explicit_validation=val_manifests,
                         validation_shards=[str(shard.path) for shard in val_shards])
    data_manifest["digest"] = hashlib.sha256(json.dumps(data_manifest, sort_keys=True).encode()).hexdigest()
    return train, val, data_manifest


def legal_log_probs(logits, legal):
    """Compute legal log probabilities in FP32, with zeros at masked entries for KL products."""
    return F.log_softmax(logits.float().masked_fill(~legal, -torch.inf), dim=1).masked_fill(~legal, 0.0)


def loss_sums(logits, values, teacher_logits, batch, anchor_indices):
    legal = batch["legal"]
    log_student = legal_log_probs(logits, legal)
    root_probs = batch["root_probs"]
    root_actions = batch["root_actions"].clamp_min(0).long()
    # On rows where search overrode the policy, the soft target still carries most of
    # its mass on the policy's own prior (score = log_prior + q / strength), so a KL to
    # it teaches the student to keep the old action exactly where search disagreed.
    # Those rows are the entire source of the teacher's advantage, so train them on a
    # one-hot of the search choice instead of the diluted distribution.
    target = root_probs
    if HARD_OVERRIDE_TARGET:
        hard = torch.zeros_like(root_probs).scatter_(1, root_probs.argmax(dim=1, keepdim=True), 1.0)
        target = torch.where(batch["was_override"].unsqueeze(1), hard, root_probs)
    root_kl = (torch.special.xlogy(target, target)
               - target * log_student.gather(1, root_actions)).sum(dim=1)
    searched = batch["was_searched"]
    search_weights = torch.where(batch["was_override"], OVERRIDE_WEIGHT, 1.0) * searched
    # Log-space score regression: demeaned student log-probs vs demeaned teacher score.
    # Only entries the search actually visited carry a target; padded (-1) slots are masked.
    # NOTE: use the RAW root_actions here. The local `root_actions` above was clamp_min(0)'d
    # for gather, which would turn every padded slot into a valid "action 0" entry.
    raw_root_actions = batch["root_actions"]
    valid = (raw_root_actions >= 0) & searched.unsqueeze(1)
    score_sse = log_student.new_zeros(())
    score_n = log_student.new_zeros(())
    safe = root_actions.clamp_min(0)
    stu = log_student.gather(1, safe)
    tea = torch.log(root_probs.clamp_min(1e-30))
    stu = torch.where(valid, stu, torch.zeros_like(stu))
    tea = torch.where(valid, tea, torch.zeros_like(tea))
    n = valid.sum(dim=1, keepdim=True).clamp_min(1)
    stu_d = (stu - stu.sum(dim=1, keepdim=True) / n) * valid
    tea_d = (tea - tea.sum(dim=1, keepdim=True) / n) * valid
    w = torch.where(batch["was_override"], OVERRIDE_WEIGHT, 1.0) * searched.float()
    diff = (stu_d - tea_d) * valid
    score_sse = (diff.square().sum(dim=1) * w).sum()
    score_n = (valid.sum(dim=1) * w).sum()
    greedy = logits.masked_fill(~legal, -torch.inf).argmax(dim=1)
    root_greedy = root_actions.gather(1, root_probs.argmax(dim=1, keepdim=True)).squeeze(1)
    anchor_kl = log_student.new_zeros(())
    anchor_correct = log_student.new_zeros(())
    if teacher_logits is not None:
        anchor_legal = legal.index_select(0, anchor_indices)
        teacher_logp = legal_log_probs(teacher_logits, anchor_legal)
        teacher_prob = teacher_logp.exp().masked_fill(~anchor_legal, 0.0)
        anchor_kl = (teacher_prob * (teacher_logp - log_student.index_select(0, anchor_indices))).sum()
        teacher_greedy = teacher_logits.masked_fill(~anchor_legal, -torch.inf).argmax(dim=1)
        anchor_correct = (greedy.index_select(0, anchor_indices) == teacher_greedy).sum()
    value_sse = F.mse_loss(values.float(), batch["returns"], reduction="sum")
    return torch.stack(((root_kl * search_weights).sum(), anchor_kl, value_sse,
                        ((greedy == root_greedy) & searched).sum(), anchor_correct,
                        (greedy == batch["action"]).sum(), score_sse, score_n))


def _forward_student(model, obs, legal, preview, canonical_board):
    if canonical_board:
        scores, _, _, _, hidden = model.policy.backbone.forward_compact(
            obs, legal, sparse=True, canonical_board=True, preview_dense=preview
        )
        return scores, model.critic_value(obs, hidden)
    return model(obs, legal, preview_dense=preview)


def _forward_anchor(anchor, obs, legal, preview, canonical_board):
    if canonical_board:
        scores, _, _, _, _ = anchor.backbone.forward_compact(
            obs, legal, sparse=True, canonical_board=True, preview_dense=preview
        )
        return scores
    return anchor(obs, legal, preview_dense=preview).logits


class StudentForward(torch.nn.Module):
    def __init__(self, model, canonical_board):
        super().__init__()
        self.model = model
        self.canonical_board = canonical_board

    def forward(self, obs, legal, preview_dense=None):
        return _forward_student(self.model, obs, legal, preview_dense, self.canonical_board)


def step_batch(model, anchor, arrays, optimizer, *, micro_batch_size, device, amp):
    count = len(arrays["obs"])
    searched = int(arrays["was_searched"].sum())
    overrides = int(arrays["was_override"].sum())
    anchors = count - searched
    search_weight = searched + (OVERRIDE_WEIGHT - 1) * overrides
    sums = torch.zeros(8, device=device)
    if optimizer is not None:
        optimizer.zero_grad(set_to_none=True)
    for start in range(0, count, micro_batch_size):
        rows = slice(start, start + micro_batch_size)
        batch = {name: torch.from_numpy(data[rows]).to(device) for name, data in arrays.items()}
        anchor_rows = np.flatnonzero(~arrays["was_searched"][rows])
        anchor_indices = torch.from_numpy(anchor_rows).to(device)
        obs, legal, preview = batch["obs"], batch["legal"], batch["preview"]
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=amp):
            logits, values = model(obs, legal, preview_dense=preview)
            teacher_logits = None
            if anchor_rows.size:
                with torch.no_grad():
                    teacher_logits = _forward_anchor(
                        anchor, obs.index_select(0, anchor_indices), legal.index_select(0, anchor_indices),
                        preview.index_select(0, anchor_indices),
                        device.type == "cuda" and hasattr(anchor.backbone, "forward_compact"),
                    )
        micro_sums = loss_sums(logits, values, teacher_logits, batch, anchor_indices)
        if optimizer is not None:
            search_kl, anchor_kl, value_sse, _, _, _, score_sse, score_n = micro_sums.unbind()
            loss = (search_kl / max(search_weight, 1) + anchor_kl / max(anchors, 1)
                    + VALUE_WEIGHT * value_sse / count
                    + SCORE_WEIGHT * score_sse / max(float(score_n.item()), 1.0))
            loss.backward()
        sums += micro_sums.detach()
    if optimizer is not None:
        torch.nn.utils.clip_grad_norm_(model.parameters(), CLIP)
        optimizer.step()
    return sums, np.array((count, searched, overrides, anchors, search_weight), dtype=np.float64)


def scheduled_lr(step, total_steps):
    """Learning rate for a zero-based optimizer update."""
    if total_steps == 1:
        return LR
    warmup = min(total_steps - 1, max(1, math.ceil(0.05 * total_steps)))
    if step < warmup:
        return LR * (step + 1) / warmup
    progress = (step - warmup + 1) / (total_steps - warmup)
    return LR * (0.1 + 0.45 * (1 + math.cos(math.pi * progress)))


def run_epoch(model, anchor, split, args, device, amp, *, optimizer=None, rng=None, step=0, total_steps=1):
    training = optimizer is not None
    model.train(training)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    started = time.monotonic()
    totals = torch.zeros(8, device=device)
    counts = np.zeros(5)
    batches = 0
    limit = args.steps_per_epoch if training else args.val_steps
    with torch.set_grad_enabled(training):
        for arrays in split.batches(args.batch_size, rng, limit):
            if training:
                for group in optimizer.param_groups:
                    group["lr"] = scheduled_lr(step + batches, total_steps)
            sums, batch_counts = step_batch(model, anchor, arrays, optimizer, device=device, amp=amp,
                                           micro_batch_size=args.micro_batch_size)
            totals += sums
            counts += batch_counts
            batches += 1
    search_kl, anchor_kl, value_sse, search_correct, anchor_correct, action_correct, score_sse, score_n = totals.cpu().tolist()
    if not all(map(math.isfinite, (search_kl, anchor_kl, value_sse, score_sse))):
        raise FloatingPointError("nonfinite search BC loss")
    rows, search, overrides, anchors, search_weight = counts.tolist()
    search_kl /= max(1, search_weight)
    anchor_kl /= max(1, anchors)
    value_mse = value_sse / rows
    score_mse = score_sse / max(score_n, 1.0)
    seconds = time.monotonic() - started
    stats = dict(loss=search_kl + anchor_kl + VALUE_WEIGHT * value_mse, searched_kl=search_kl,
                 anchor_kl=anchor_kl, value_mse=value_mse, score_mse=score_mse, top1=(search_correct + anchor_correct) / rows,
                 searched_top1=search_correct / search if search else None,
                 anchor_top1=anchor_correct / anchors if anchors else None, action_top1=action_correct / rows,
                 rows=int(rows), searched_rows=int(search), override_rows=int(overrides), anchor_rows=int(anchors),
                 batches=batches, seconds=seconds, rows_per_second=rows / seconds)
    if device.type == "cuda":
        stats.update(peak_cuda_allocated_mib=torch.cuda.max_memory_allocated(device) / 2**20,
                     peak_cuda_reserved_mib=torch.cuda.max_memory_reserved(device) / 2**20)
    return stats


@torch.no_grad()
def query_norms(model):
    backbone = model.policy.backbone
    params = {"attention": backbone.attn_res_attn_queries, "mlp": backbone.attn_res_mlp_queries,
              "output": backbone.attn_res_output_query}
    result = {}
    for name, param in params.items():
        norms = param.float().norm(dim=-1)
        result[name] = dict(mean=norms.mean().item(), max=norms.max().item())
    return result


def make_student():
    policy = make_policy("entity_v2", MODEL_KWARGS)
    return PPOPolicy(policy, dual_critic=True)


def snapshot(model, optimizer, run, data_manifest, history, best_epoch, best_key):
    record = history[-1]
    return dict(
        format=CHECKPOINT_FORMAT, contract=CONTRACT, abi=ABI, feature_schema=feature_schema(), objective="ppo",
        model=dict(module="entity_v2", config=model.policy.spec(), state_dict=model.policy.state_dict()),
        ppo_dual_critic=True, ppo_battle_critic=model.battle_critic.state_dict(),
        ppo_outside_critic=model.outside_critic.state_dict(),
        data_manifest=data_manifest, training=run, best_epoch=best_epoch, metrics=record, history=history,
        created_unix=int(time.time()),
        search_bc_state=dict(epoch=record["epoch"], step=record["optimizer_steps"],
                             best_key=list(best_key), optimizer=optimizer.state_dict()),
    )


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, action="append", help="manifest directory, repeatable")
    parser.add_argument("--val-data", type=Path, action="append",
                        help="separate validation manifest directory, repeatable (default: hold out final shard)")
    parser.add_argument("--anchor", type=Path, default=ANCHOR, help="frozen policy checkpoint")
    parser.add_argument("--out", type=Path, required=True, help="path to the best checkpoint")
    parser.add_argument("--resume", type=Path, help="resume from this run's <out>.last.pt")
    parser.add_argument("--preregistration", type=Path, default=REGISTRY)
    parser.add_argument("--epochs", type=int, help="scheduled epochs (default: 8, smoke: 1)")
    parser.add_argument("--steps-per-epoch", type=int, help="clip the global training permutation to this many batches")
    parser.add_argument("--val-steps", type=int, help="cap offline validation batches")
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--micro-batch-size", type=int, default=64, help="gradient accumulation sub-batch size")
    parser.add_argument("--seed", type=int, default=217)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--amp", choices=("auto", "bf16", "off"), default="auto")
    parser.add_argument("--compile", action="store_true", help="run the student forward through torch.compile")
    parser.add_argument("--smoke", action="store_true", help="one epoch of 20 updates on the archived dataset by default")
    parser.add_argument("--eval-episodes", "--dev-episodes", dest="dev_episodes", type=int,
                        help="ordered 10k cohort (smoke: 8)")
    parser.add_argument("--eval-workers", type=int, default=8)
    parser.add_argument("--eval-batch-size", type=int, default=64)
    args = parser.parse_args(argv)
    if args.smoke:
        args.data = args.data or [ANCHOR.parent.parent / "archive/exit-search-data-v1"]
        args.epochs = 1 if args.epochs is None else args.epochs
        args.steps_per_epoch = 20 if args.steps_per_epoch is None else args.steps_per_epoch
        args.val_steps = 4 if args.val_steps is None else args.val_steps
        args.dev_episodes = 8 if args.dev_episodes is None else args.dev_episodes
    elif not args.data:
        parser.error("provide at least one --data manifest directory")
    if args.epochs is None:
        args.epochs = 8
    if args.dev_episodes is not None and not valid_eval_count(args.dev_episodes):
        parser.error("use the shared 10000-episode cohort or 1-255 for smoke diagnostics")
    positive = (args.epochs, args.steps_per_epoch, args.val_steps, args.batch_size, args.micro_batch_size,
                args.threads, args.dev_episodes, args.eval_workers, args.eval_batch_size)
    if any(number is not None and number < 1 for number in positive) or args.seed < 0:
        parser.error("sizes, steps, and worker counts must be positive and seed nonnegative")
    args.micro_batch_size = min(args.micro_batch_size, args.batch_size)
    return args


def log_record(record):
    print(json.dumps(record, allow_nan=False), flush=True)


def write_metrics(path, start_record, history):
    temp = path.with_suffix(path.suffix + ".tmp")
    with temp.open("w", encoding="utf-8") as handle:
        for record in [start_record, *history]:
            handle.write(json.dumps(record, allow_nan=False) + "\n")
    temp.replace(path)


def build_optimizer(model, device):
    return torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY,
                             betas=BETAS, eps=EPS, fused=device.type == "cuda")


def restore_training(args, run, steps_per_epoch, device):
    last = last_checkpoint_path(args.out)
    if args.resume is None:
        if any(path.exists() for path in (args.out, last, metrics_path(args.out))):
            raise ValueError("output already exists; choose a new --out or resume from its last checkpoint")
        model = make_student().to(device)
        return model, build_optimizer(model, device), [], 0, 0, None
    if args.resume.resolve() != last.resolve():
        raise ValueError(f"resume with the last checkpoint for this run: {last}")
    payload = load_checkpoint(last)
    saved_run = payload.get("training", {})
    if saved_run != run or payload.get("ppo_dual_critic") is not True:
        raise ValueError("resume requires the same data, anchor, training settings and scheduled epoch count")
    model = PPOPolicy(checkpoint_model(payload), dual_critic=True,
                      battle_critic_state=payload["ppo_battle_critic"],
                      outside_critic_state=payload["ppo_outside_critic"]).to(device)
    state = payload["search_bc_state"]
    history = payload["history"]
    epoch, step, best_epoch = state["epoch"], state["step"], payload["best_epoch"]
    if len(history) != epoch or step != epoch * steps_per_epoch or not 1 <= best_epoch <= epoch:
        raise ValueError("inconsistent resume state")
    optimizer = build_optimizer(model, device)
    optimizer.load_state_dict(state["optimizer"])
    if best_epoch == epoch:
        # The latest epoch improved; restore best if interrupted between publishing the two files.
        save_checkpoint(args.out, payload)
    elif not args.out.is_file():
        raise ValueError("missing best checkpoint from an earlier epoch")
    return model, optimizer, history, step, best_epoch, tuple(state["best_key"])


def main(argv=None):
    args = parse_args(argv)
    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    device = torch.device(args.device)
    if device.type not in ("cuda", "cpu"):
        raise ValueError("supported devices are CPU and CUDA")
    if device.type == "cuda":
        torch.cuda.set_device(device)
        _configure_cuda_math()
    device_has_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    if args.amp == "bf16" and not device_has_bf16:
        raise ValueError("--amp bf16 requires a BF16-capable CUDA device")
    amp = device_has_bf16 and args.amp != "off"
    held_out, dev = read_registry(args.preregistration)
    dev = dev[:args.dev_episodes]
    started = time.monotonic()
    train_data, val_data, data_manifest = load_data(args.data, args.val_data, held_out)
    steps_per_epoch = math.ceil(train_data.rows / args.batch_size)
    if args.steps_per_epoch is not None:
        steps_per_epoch = min(args.steps_per_epoch, steps_per_epoch)
    total_steps = args.epochs * steps_per_epoch
    run = dict(method=METHOD, single_battle=False, dual_critic=True, gamma=1.0, reset_optimizer=True,
               data_schema=SCHEMA, manifest_digest=data_manifest["digest"], anchor=str(args.anchor.resolve()),
               anchor_sha256=file_sha256(args.anchor), seed=args.seed, epochs=args.epochs, steps_per_epoch=steps_per_epoch,
               total_optimizer_steps=total_steps, batch_size=args.batch_size, micro_batch_size=args.micro_batch_size,
               val_steps=args.val_steps, eval_split=COHORT if len(dev) == EPISODES else "smoke", eval_seed_count=len(dev),
               eval_seed_sha256=hashlib.sha256(json.dumps(dev).encode()).hexdigest(), eval_batch_size=args.eval_batch_size,
               precision="bf16" if amp else "fp32", optimizer="adamw", fused_adamw=device.type == "cuda",
               lr=LR, weight_decay=WEIGHT_DECAY, betas=list(BETAS), eps=EPS, grad_clip=CLIP,
               warmup_fraction=0.05, min_lr_fraction=0.1, override_weight=OVERRIDE_WEIGHT, value_weight=VALUE_WEIGHT,
               hard_override_target=HARD_OVERRIDE_TARGET,
               loop_steps=MODEL_KWARGS["loop_steps"], use_attn_res=MODEL_KWARGS["use_attn_res"],
               attn_res_block_layers=MODEL_KWARGS["attn_res_block_layers"], preview_dim=MODEL_KWARGS["preview_dim"])
    rewards = {json.dumps(entry["reward"], sort_keys=True) for entry in data_manifest["train"]}
    if len(rewards) == 1 and (reward := json.loads(next(iter(rewards)))) is not None:
        for key, field in (("xp_scale", "xp_reward_scale"), ("xp_cap", "xp_reward_cap"),
                           ("timeout_as_defeat", "battle_timeout_as_defeat"),
                           ("timeout_penalty", "battle_timeout_penalty"), ("clear", "clear_reward")):
            if key in reward:
                run[field] = reward[key]
    model, optimizer, history, step, best_epoch, best_key = restore_training(args, run, steps_per_epoch, device)
    anchor = checkpoint_model(load_checkpoint(args.anchor)).to(device).eval().requires_grad_(False)
    if anchor.module_name != "entity_v2" or anchor.backbone.config.preview_dim not in (0, LEGEND_PREVIEW_DIM):
        raise ValueError("anchor must be a compatible EntityV2 policy")
    canonical_board = device.type == "cuda" and hasattr(model.policy.backbone, "forward_compact")
    runner = StudentForward(model, canonical_board) if canonical_board else model
    if args.compile:
        runner = torch.compile(runner, dynamic=True)
    start_record = dict(event="start", training=run, train_rows=train_data.rows, validation_rows=val_data.rows,
                        cache_mib=(train_data.bytes + val_data.bytes) / 2**20,
                        parameters=sum(param.numel() for param in model.parameters()),
                        validation_shards=data_manifest["validation_shards"], compiled=args.compile)
    log_record(start_record)
    last = last_checkpoint_path(args.out)
    metrics_file = metrics_path(args.out)
    if history:
        write_metrics(metrics_file, start_record, history)
    for epoch in range(len(history) + 1, args.epochs + 1):
        rng = np.random.default_rng(np.random.SeedSequence([args.seed, epoch]))
        train_stats = run_epoch(runner, anchor, train_data, args, device, amp, optimizer=optimizer,
                                rng=rng, step=step, total_steps=total_steps)
        step += train_stats["batches"]
        val_rng = np.random.default_rng(args.seed) if args.val_steps is not None else None
        val_stats = run_epoch(runner, anchor, val_data, args, device, amp, rng=val_rng)
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        with torch.no_grad():
            dev_rollout, _ = evaluate_campaigns(model.policy, dev, mode="model", device=device,
                                                batch_size=args.eval_batch_size, workers=args.eval_workers,
                                                max_decisions=MAX_DECISIONS, max_battle_actions=MAX_BATTLE_ACTIONS)
        if device.type == "cuda":
            dev_rollout.update(peak_cuda_allocated_mib=torch.cuda.max_memory_allocated(device) / 2**20,
                               peak_cuda_reserved_mib=torch.cuda.max_memory_reserved(device) / 2**20)
        key = selection_key(dev_rollout, val_stats["loss"])
        improved = best_key is None or key > best_key
        if improved:
            best_key, best_epoch = key, epoch
        record = dict(event="epoch", epoch=epoch, optimizer_steps=step, lr=optimizer.param_groups[0]["lr"],
                      train=train_stats, val=val_stats, query_norms=query_norms(model), dev_rollout=dev_rollout,
                      selection_key=list(key), best_epoch=best_epoch)
        history.append(record)
        payload = snapshot(model, optimizer, run, data_manifest, history, best_epoch, best_key)
        save_checkpoint(last, payload)
        if improved:
            save_checkpoint(args.out, payload)
        write_metrics(metrics_file, start_record, history)
        log_record(record)
    summary = dict(event="final", best_checkpoint=str(args.out), last_checkpoint=str(last), metrics=str(metrics_file),
                   best_epoch=best_epoch, optimizer_steps=step, elapsed_seconds=time.monotonic() - started)
    log_record(summary)
    return summary


if __name__ == "__main__":
    main()
