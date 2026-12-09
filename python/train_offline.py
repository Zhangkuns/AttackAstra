"""Offline training for the Legend 12 dual-head policy (P3).

Command examples::

    .local/torch-venv/bin/python python/train_offline.py \
        --data '.local/offline-training/run-*/shard-*.jsonl' \
        --split train --val-split dev \
        --out .local/models/legend-offline-bc.pt --epochs 10 --objective bc

    # Main-trajectory-only baseline. BC and soft use branch pairs by default.
    ... --objective bc --branch-weight 0

    # Soft-label distillation from search candidates.
    ... --objective soft --temperature 1.0

    # Offline IQL initialised from the hard-label BC checkpoint.
    ... --objective iql --init .local/models/legend-offline-bc.pt

Objectives
----------
``bc``    hard-label cross entropy on the recorded action.
``soft``  soft-target distillation on rows with at least two comparable search
          candidates, hard-label cross entropy elsewhere.
``iql``   twin candidate-scoring Q heads plus a scalar ``V_IQL`` on the same
          transitions, expectile ``0.7``, advantage weights
          ``exp(3 * (min(Q1,Q2) - V))`` capped at ``20``, and advantage-weighted
          behaviour cloning. Start from a BC checkpoint with ``--init``.

The imitation loss is the mean over trainable decisions (more than one legal
action) separately for battle and camp rows, then averaged equally. Auxiliary
losses are reduced over valid labels only: campaign victory BCE ``0.5``,
future-clear regression ``0.25`` and battle victory BCE ``0.25``.

When preregistered development seeds are present, direct simulator rollouts
select the BC or soft checkpoint. Offline validation is a diagnostic and final
tiebreaker. Synthetic datasets can run solely with offline validation.

The checkpoints are self-describing: model module/config, ABI ``v6``, feature
schema and the SHA-256 data-manifest digest. The metrics JSONL file is written
next to the checkpoint as ``<checkpoint>.metrics.jsonl``.

MODEL ADAPTER
-------------
``entity_v2`` is imported lazily (never at module import). ``EntityV2Policy`` is
expected to score actions for ABI v6 and expose auxiliary value outputs. The
adapter accepts the following return shapes from ``EntityV2Policy(obs, legal)``:

* ``PolicyOutputs`` (this module's dataclass);
* a dict with ``logits``/``policy_logits``/``scores`` and optional
  ``campaign_logit``, ``future_clear``, ``battle_logit`` keys, or a nested
  ``aux``/``value`` dict;
* a tuple whose first ``[B, 592]`` tensor is the policy logits, optionally
  followed by a dict of auxiliary outputs or up to three ``[B]`` scalars in
  campaign/future-clear/battle order;
* an object exposing those attributes.

The constructor is tried as ``EntityV2Policy(**kwargs)``,
``EntityV2Policy(kwargs)`` and ``EntityV2Policy()``; the successful style is
stored in the checkpoint so reloading is deterministic. If a model has no
auxiliary heads, a small ``AuxProbe`` over the raw 448-field observation is
trained and recorded (``aux_probe=True``), so P3 can run independently of the
exact P2 value-head API. ``TinyPolicy`` is the dependency-free fallback used by
tests and smoke runs.
"""

from __future__ import annotations

import argparse
import copy
from dataclasses import dataclass
import json
import os
from pathlib import Path
import sys
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from branch_supervision import branch_preferences, preference_step
from offline_data import (
    ABI, ACTION_COUNT, CONTRACT, OBS_FIELDS, PHASES, PHASE_GROUP_IDS, PHASE_GROUPS,
    PHASE_IDS, ContractError, OfflineSplit, load_dataset, soft_row_mask, soft_targets,
)

CHECKPOINT_FORMAT = "legend-offline-checkpoint-v1"
AUX_WEIGHTS = {"campaign_victory": 0.5, "future_clear": 0.25, "battle_victory": 0.25}
DEFAULT_TINY = {"width": 64, "hidden": 128}
DEFAULT_EPOCHS = 10
DEFAULT_BATCH = 256
DEFAULT_LR = 3e-4
DEFAULT_WEIGHT_DECAY = 0.01
DEFAULT_GRAD_CLIP = 1.0
DEFAULT_TEMPERATURE = 1.0
DEFAULT_EXPECTILE = 0.7
DEFAULT_ADVANTAGE_BETA = 3.0
DEFAULT_ADVANTAGE_CAP = 20.0
DEFAULT_GAMMA = 1.0
RETURN_SCALE = 1.0


# ---------------------------------------------------------------------------
# model adapter


@dataclass
class PolicyOutputs:
    logits: torch.Tensor
    campaign_logit: torch.Tensor
    future_clear: torch.Tensor
    battle_logit: torch.Tensor
    hidden: torch.Tensor | None = None


class TinyPolicy(nn.Module):
    """Small candidate-scoring fallback with the same outputs as EntityV2Policy."""

    def __init__(self, obs_fields: int = OBS_FIELDS, action_count: int = ACTION_COUNT,
                 width: int = 64, hidden: int = 128):
        super().__init__()
        self.obs_fields = int(obs_fields)
        self.action_count = int(action_count)
        self.width = int(width)
        self.hidden = int(hidden)
        self.norm = nn.LayerNorm(self.obs_fields)
        self.trunk = nn.Sequential(
            nn.Linear(self.obs_fields, self.hidden), nn.GELU(),
            nn.Linear(self.hidden, self.width), nn.GELU(),
        )
        self.actor = nn.Linear(self.width, self.action_count)
        self.campaign = nn.Linear(self.width, 1)
        self.future = nn.Linear(self.width, 1)
        self.battle = nn.Linear(self.width, 1)

    def forward(self, obs: torch.Tensor, legal: torch.Tensor) -> PolicyOutputs:
        hidden = self.trunk(self.norm(obs.float()))
        logits = self.actor(hidden).masked_fill(~legal.bool(), -torch.inf)
        return PolicyOutputs(
            logits=logits,
            campaign_logit=self.campaign(hidden).squeeze(1),
            future_clear=torch.sigmoid(self.future(hidden)).squeeze(1),
            battle_logit=self.battle(hidden).squeeze(1),
            hidden=hidden,
        )


class AuxProbe(nn.Module):
    """Fallback auxiliary heads over the raw observation (campaign/future/battle)."""

    def __init__(self, obs_fields: int = OBS_FIELDS, width: int = 64):
        super().__init__()
        self.norm = nn.LayerNorm(obs_fields)
        self.net = nn.Sequential(nn.Linear(obs_fields, width), nn.GELU(),
                                 nn.Linear(width, 3))

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        raw = self.net(self.norm(obs.float()))
        return torch.stack((raw[:, 0], torch.sigmoid(raw[:, 1]), raw[:, 2]), dim=1)


def _entity_class():
    import importlib

    module = importlib.import_module("entity_v2")
    policy = getattr(module, "EntityV2Policy", None)
    if policy is None:
        raise RuntimeError("entity_v2 does not define EntityV2Policy")
    return policy


def _construct_entity(kwargs: dict, init_style: str):
    policy = _entity_class()
    if init_style == "kwargs":
        return policy(**kwargs), "kwargs"
    if init_style == "config":
        return policy(dict(kwargs)), "config"
    if init_style == "empty":
        return policy(), "empty"
    if init_style != "auto":
        raise ValueError(f"unknown entity_v2 init style {init_style!r}")
    try:
        return policy(**kwargs), "kwargs"
    except TypeError:
        pass
    try:
        return policy(dict(kwargs)), "config"
    except TypeError:
        pass
    return policy(), "empty"


def _scalar(value, size: int):
    if value is None or not torch.is_tensor(value):
        return None
    if value.numel() != size:
        return None
    return value.reshape(size)


class PolicyAdapter(nn.Module):
    """Uniform candidate-scoring interface over ``TinyPolicy``/``EntityV2Policy``."""

    def __init__(self, module: str = "tiny", kwargs: dict | None = None, *,
                 obs_fields: int = OBS_FIELDS, action_count: int = ACTION_COUNT,
                 init_style: str = "auto", aux_probe: bool = True):
        super().__init__()
        if module not in ("tiny", "entity_v2"):
            raise ValueError(f"unknown model module {module!r}")
        self.module_name = module
        self.obs_fields = int(obs_fields)
        self.action_count = int(action_count)
        self.init_style = init_style
        self.requested_kwargs = dict(kwargs or {})
        if module == "tiny":
            merged = dict(self.requested_kwargs)
            merged.setdefault("obs_fields", self.obs_fields)
            merged.setdefault("action_count", self.action_count)
            unknown = set(merged) - {"obs_fields", "action_count", "width", "hidden"}
            if unknown:
                raise ValueError(f"unknown TinyPolicy options {sorted(unknown)}")
            self.backbone = TinyPolicy(**merged)
            self.aux_probe = None
            self.init_style = "kwargs"
            self.kwargs = merged
        else:
            self.backbone, chosen = _construct_entity(dict(self.requested_kwargs), init_style)
            self.init_style = chosen
            self.kwargs = dict(self.requested_kwargs)
            if self.kwargs.get("text_prior_path") is not None:
                self.kwargs.setdefault("text_prior_mode", self.backbone.config.text_prior_mode)
            if self.backbone.config.text_prior_scale is not None:
                self.kwargs["text_prior_scale"] = self.backbone.config.text_prior_scale
            self.aux_probe = AuxProbe(self.obs_fields) if aux_probe else None

    def spec(self) -> dict:
        return {
            "module": self.module_name,
            "kwargs": dict(self.kwargs),
            "init_style": self.init_style,
            "aux_probe": self.aux_probe is not None,
            "obs_fields": self.obs_fields,
            "action_count": self.action_count,
        }

    def forward(
        self,
        obs: torch.Tensor,
        legal: torch.Tensor,
        preview_dense: torch.Tensor | None = None,
    ) -> PolicyOutputs:
        if self.module_name == "tiny":
            return self.backbone(obs, legal)
        # ABI observations are integral; EntityV2Policy._as_obs rejects floats.
        integer_obs = obs.long() if (obs.is_floating_point() or obs.dtype == torch.bool) else obs
        if hasattr(self.backbone, "forward_compact"):
            if preview_dense is not None:
                logits, campaign_logit, future_clear, battle_logit, hidden = self.backbone.forward_compact(
                    integer_obs, legal, preview_dense=preview_dense
                )
            else:
                logits, campaign_logit, future_clear, battle_logit, hidden = self.backbone.forward_compact(
                    integer_obs, legal
                )
            return PolicyOutputs(
                logits=logits,
                campaign_logit=campaign_logit,
                future_clear=future_clear,
                battle_logit=battle_logit,
                hidden=hidden,
            )
        if preview_dense is not None:
            return self._entity_outputs(
                self.backbone(integer_obs, legal, preview_dense=preview_dense), obs, legal
            )
        return self._entity_outputs(self.backbone(integer_obs, legal), obs, legal)

    def _entity_outputs(self, raw, obs: torch.Tensor, legal: torch.Tensor) -> PolicyOutputs:
        size = int(obs.shape[0])
        if isinstance(raw, PolicyOutputs):
            return raw
        logits = None
        hidden = None
        scalars: dict[str, torch.Tensor] = {}

        def consume(item) -> None:
            nonlocal logits, hidden
            if isinstance(item, dict):
                for key in ("aux", "value", "values", "heads"):
                    if isinstance(item.get(key), dict):
                        consume(item[key])
                for key in ("logits", "policy_logits", "scores", "policy", "action_logits"):
                    value = item.get(key)
                    if (torch.is_tensor(value) and value.dim() == 2
                            and value.shape[0] == size and value.shape[1] == self.action_count):
                        logits = value
                for key in ("hidden", "representation", "state", "features"):
                    value = item.get(key)
                    if torch.is_tensor(value) and value.dim() == 2 and value.shape[0] == size:
                        hidden = value
                for name, keys in (("campaign", ("campaign_logit", "campaign", "campaign_value")),
                                   ("future", ("future_clear", "future_progress", "future")),
                                   ("battle", ("battle_logit", "battle", "battle_value"))):
                    for key in keys:
                        value = _scalar(item.get(key), size)
                        if value is not None:
                            scalars.setdefault(name, value)
            elif isinstance(item, (tuple, list)):
                pending = []
                for entry in item:
                    if isinstance(entry, (dict, tuple, list)):
                        consume(entry)
                    elif torch.is_tensor(entry):
                        if (entry.dim() == 2 and entry.shape[0] == size
                                and entry.shape[1] == self.action_count and logits is None):
                            logits = entry
                        elif entry.numel() == size:
                            pending.append(entry.reshape(size))
                for name, value in zip(("campaign", "future", "battle"), pending):
                    scalars.setdefault(name, value)
            elif torch.is_tensor(item):
                if (item.dim() == 2 and item.shape[0] == size
                        and item.shape[1] == self.action_count and logits is None):
                    logits = item
            else:
                for name, attrs in (("campaign", ("campaign_logit", "campaign_value")),
                                    ("future", ("future_clear", "future_progress")),
                                    ("battle", ("battle_logit", "battle_value"))):
                    for attr in attrs:
                        value = _scalar(getattr(item, attr, None), size)
                        if value is not None:
                            scalars.setdefault(name, value)

        consume(raw)
        if logits is None:
            raise RuntimeError(
                "EntityV2Policy must return a [B, 592] policy logit tensor; "
                f"got {type(raw).__name__}. See the adapter contract in train_offline.py."
            )
        logits = logits.masked_fill(~legal.bool(), -torch.inf)
        missing = [name for name in ("campaign", "future", "battle") if name not in scalars]
        if missing:
            if self.aux_probe is None:
                raise RuntimeError(
                    f"EntityV2Policy returned no auxiliary values for {missing} and "
                    "aux_probe is disabled; expose campaign_logit/future_clear/battle_logit"
                )
            probe = self.aux_probe(obs)
            for column, name in enumerate(("campaign", "future", "battle")):
                if name not in scalars:
                    scalars[name] = probe[:, column]
        return PolicyOutputs(logits=logits, campaign_logit=scalars["campaign"],
                             future_clear=scalars["future"],
                             battle_logit=scalars["battle"], hidden=hidden)


def make_policy(module: str = "tiny", kwargs: dict | None = None, *,
                obs_fields: int = OBS_FIELDS, action_count: int = ACTION_COUNT) -> PolicyAdapter:
    return PolicyAdapter(module, kwargs, obs_fields=obs_fields, action_count=action_count)


def adapter_from_spec(spec: dict) -> PolicyAdapter:
    required = {"module", "kwargs", "obs_fields", "action_count"}
    missing = required - set(spec)
    if missing:
        raise ValueError(f"model spec is missing {sorted(missing)}")
    return PolicyAdapter(spec["module"], dict(spec["kwargs"]),
                         obs_fields=spec["obs_fields"], action_count=spec["action_count"],
                         init_style=spec.get("init_style", "auto"),
                         aux_probe=spec.get("aux_probe", True))


class ScalarValue(nn.Module):
    """Scalar ``V_IQL(s)`` over the ABI v6 observation."""

    def __init__(self, obs_fields: int = OBS_FIELDS, width: int = 64):
        super().__init__()
        self.norm = nn.LayerNorm(obs_fields)
        self.net = nn.Sequential(nn.Linear(obs_fields, width), nn.GELU(),
                                 nn.Linear(width, 1))

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        return self.net(self.norm(obs.float())).squeeze(1)


# ---------------------------------------------------------------------------
# losses


def expectile_loss(prediction: torch.Tensor, target: torch.Tensor,
                   expectile: float = DEFAULT_EXPECTILE) -> torch.Tensor:
    """IQL expectile regression: weight positive residuals by tau."""
    if not 0.0 < expectile < 1.0:
        raise ValueError("expectile must be in (0, 1)")
    difference = target - prediction
    weight = torch.where(difference > 0, float(expectile), 1.0 - float(expectile))
    return (weight * difference.square()).mean()


def advantage_weights(advantages: torch.Tensor, *, beta: float = DEFAULT_ADVANTAGE_BETA,
                      cap: float = DEFAULT_ADVANTAGE_CAP) -> torch.Tensor:
    """``exp(beta * A)`` clipped at ``cap`` (P3: exp(3A), cap 20)."""
    if beta < 0:
        raise ValueError("advantage beta must be non-negative")
    if cap <= 0:
        raise ValueError("advantage cap must be positive")
    return torch.exp(float(beta) * advantages).clamp(max=float(cap))


def iql_bootstrap_mask(terminated: torch.Tensor, next_valid: torch.Tensor) -> torch.Tensor:
    """Only real terminations zero the bootstrap; unusable successors do too."""
    return next_valid.bool() & ~terminated.bool()


def iql_targets(reward: torch.Tensor, next_values: torch.Tensor, *,
                terminated: torch.Tensor, next_valid: torch.Tensor,
                gamma: float = DEFAULT_GAMMA) -> torch.Tensor:
    """``r + gamma * V(s')`` with real terminal rows and invalid next states at 0."""
    if not 0.0 <= gamma <= 1.0:
        raise ValueError("gamma must be in [0, 1]")
    bootstrap = iql_bootstrap_mask(terminated, next_valid).float()
    return reward.float() + float(gamma) * bootstrap * next_values.float()


def _masked_mean(values: torch.Tensor, mask: torch.Tensor) -> tuple[torch.Tensor, int]:
    mask = mask.bool()
    count = int(mask.sum())
    if count == 0:
        return values.sum() * 0.0, 0
    return values[mask].mean(), count


def _phase_mean(per_row: torch.Tensor, trainable: torch.Tensor, groups: torch.Tensor,
                weights: torch.Tensor | None) -> tuple[torch.Tensor, dict]:
    active: list[torch.Tensor] = []
    details: dict[str, torch.Tensor | None] = {}
    for group_id, name in ((0, "camp"), (1, "battle")):
        mask = trainable & (groups == group_id)
        count = int(mask.sum())
        if count == 0:
            details[name] = None
            continue
        if weights is None:
            value = per_row[mask].mean()
        else:
            row_weights = weights[mask].float()
            value = (per_row[mask] * row_weights).sum() / row_weights.sum().clamp_min(1e-8)
        details[name] = value
        active.append(value)
    if not active:
        return per_row.sum() * 0.0, details
    return torch.stack(active).mean(), details


def imitation_loss(logits: torch.Tensor, batch, *, objective: str = "bc",
                   temperature: float = DEFAULT_TEMPERATURE,
                   row_weights: torch.Tensor | None = None) -> dict:
    """Phase-balanced imitation loss (battle and camp means averaged equally)."""
    if objective not in ("bc", "soft", "iql"):
        raise ValueError(f"unknown objective {objective!r}")
    legal = batch.legal.bool()
    logits = logits.masked_fill(~legal, -torch.inf)
    log_probs = torch.log_softmax(logits, dim=1)
    hard = -log_probs.gather(1, batch.action.unsqueeze(1)).squeeze(1)
    probabilities, scale = soft_targets(batch.cand_actions, batch.cand_scores,
                                        batch.cand_mask, temperature=temperature)
    safe_actions = torch.where(batch.cand_mask, batch.cand_actions,
                               torch.zeros_like(batch.cand_actions))
    candidate_log_probs = log_probs.gather(1, safe_actions.clamp(0, ACTION_COUNT - 1))
    candidate_log_probs = torch.where(batch.cand_mask, candidate_log_probs,
                                      torch.zeros_like(candidate_log_probs))
    soft = -(probabilities * candidate_log_probs).sum(dim=1)
    soft_rows = soft_row_mask(batch.cand_mask)
    trainable = legal.sum(dim=1) >= 2
    soft_choice = soft_rows & trainable
    if objective == "soft":
        per_row = torch.where(soft_choice, soft, hard)
    else:
        per_row = hard
    loss, details = _phase_mean(per_row, trainable, batch.phase_group, row_weights)
    with torch.no_grad():
        correct = int(((logits.argmax(dim=1) == batch.action) & trainable).sum())
        scale_values = scale[(batch.cand_count > 0)]
        scale_mean = (float(scale_values.mean()) if scale_values.numel() else 0.0)
    trainable_count = int(trainable.sum())
    return {
        "loss": loss,
        "camp": details["camp"],
        "battle": details["battle"],
        "correct": correct,
        "trainable": trainable_count,
        "accuracy": correct / trainable_count if trainable_count else 0.0,
        "soft_rows": int(soft_choice.sum()),
        "scale_mean": scale_mean,
        "probabilities": probabilities,
    }


def auxiliary_loss(outputs: PolicyOutputs, batch, *,
                   weights: dict | None = None) -> dict:
    """Campaign/future/battle auxiliary losses, reduced over valid labels only."""
    weights = AUX_WEIGHTS if weights is None else weights
    campaign_target = (batch.campaign_result > 0).float()
    campaign_values = F.binary_cross_entropy_with_logits(
        outputs.campaign_logit.float(), campaign_target, reduction="none")
    campaign_loss, campaign_count = _masked_mean(campaign_values, batch.campaign_known)
    future_values = F.mse_loss(outputs.future_clear.float(),
                               batch.future_clear.float() / 12.0, reduction="none")
    future_loss, future_count = _masked_mean(future_values, batch.future_known)
    battle_target = (batch.battle_result > 0).float()
    battle_values = F.binary_cross_entropy_with_logits(
        outputs.battle_logit.float(), battle_target, reduction="none")
    battle_loss, battle_count = _masked_mean(battle_values, batch.battle_known)
    total = (weights["campaign_victory"] * campaign_loss
             + weights["future_clear"] * future_loss
             + weights["battle_victory"] * battle_loss)
    return {
        "total": total,
        "campaign": campaign_loss,
        "future": future_loss,
        "battle": battle_loss,
        "counts": {"campaign": campaign_count, "future_clear": future_count,
                   "battle": battle_count},
    }


# ---------------------------------------------------------------------------
# metrics


def _empty_totals() -> dict:
    return {
        "rows": 0, "loss": 0.0, "imitation": 0.0, "auxiliary": 0.0,
        "trainable": 0, "correct": 0, "soft_rows": 0,
        "phase_counts": {phase: 0 for phase in PHASES},
        "known": {"campaign": 0, "future_clear": 0, "battle": 0},
        "q_sum": 0.0, "v_sum": 0.0, "target_sum": 0.0, "advantage_sum": 0.0,
        "scale_sum": 0.0, "scale_rows": 0,
    }


def _accumulate(totals: dict, batch, imitation: dict, auxiliary: dict, loss: torch.Tensor,
                q_mean: float | None = None, v_mean: float | None = None,
                target_mean: float | None = None, advantage_mean: float | None = None) -> None:
    size = len(batch)
    totals["rows"] += size
    totals["loss"] += float(loss.detach()) * size
    totals["imitation"] += float(imitation["loss"].detach()) * size
    totals["auxiliary"] += float(auxiliary["total"].detach()) * size
    totals["trainable"] += imitation["trainable"]
    totals["correct"] += imitation["correct"]
    totals["soft_rows"] += imitation["soft_rows"]
    phases = batch.phase.cpu().tolist()
    for phase in phases:
        for name, index in PHASE_IDS.items():
            if index == phase:
                totals["phase_counts"][name] += 1
    for key in ("campaign", "future_clear", "battle"):
        totals["known"][key] += auxiliary["counts"][key]
    totals["scale_sum"] += imitation["scale_mean"] * size
    totals["scale_rows"] += size
    if q_mean is not None:
        totals["q_sum"] += q_mean * size
    if v_mean is not None:
        totals["v_sum"] += v_mean * size
    if target_mean is not None:
        totals["target_sum"] += target_mean * size
    if advantage_mean is not None:
        totals["advantage_sum"] += advantage_mean * size


def _finalize(totals: dict) -> dict:
    rows = max(int(totals["rows"]), 1)
    trainable = int(totals["trainable"])
    return {
        "rows": int(totals["rows"]),
        "loss": totals["loss"] / rows,
        "imitation": totals["imitation"] / rows,
        "auxiliary": totals["auxiliary"] / rows,
        "trainable_rows": trainable,
        "accuracy": totals["correct"] / trainable if trainable else 0.0,
        "soft_rows": int(totals["soft_rows"]),
        "phase_counts": dict(totals["phase_counts"]),
        "known_labels": dict(totals["known"]),
        "score_scale_mean": totals["scale_sum"] / max(int(totals["scale_rows"]), 1),
        "q_mean": totals["q_sum"] / rows,
        "v_mean": totals["v_sum"] / rows,
        "q_target_mean": totals["target_sum"] / rows,
        "advantage_mean": totals["advantage_sum"] / rows,
    }


def _jsonable(value):
    if isinstance(value, dict):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    if torch.is_tensor(value):
        return float(value.detach().cpu())
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    return value


# ---------------------------------------------------------------------------
# training


def _make_optimizer(parameters, args) -> torch.optim.Optimizer:
    return torch.optim.AdamW(parameters, lr=args.lr, weight_decay=args.weight_decay)


def _clip(parameters, value: float) -> None:
    torch.nn.utils.clip_grad_norm_(list(parameters), float(value), error_if_nonfinite=True)


def _run_bc_epoch(adapter: PolicyAdapter, optimizer, view, args, device, roots=()) -> dict:
    adapter.train()
    totals = _empty_totals()
    rng = np.random.default_rng([args.seed, args.epoch])
    root_order = rng.permutation(len(roots))
    root_cursor = 0
    branch_steps = 0
    branch_loss = 0.0
    seen_roots = set()
    for batch in view.iter_batches(batch_size=args.batch, seed=args.seed,
                                   epoch=args.epoch, shuffle=True,
                                   one_batch_per_campaign=args.one_batch_per_campaign,
                                   reward_mode=args.reward_mode):
        batch = batch.to(device)
        outputs = adapter(batch.obs, batch.legal)
        imitation = imitation_loss(outputs.logits, batch, objective=args.objective,
                                   temperature=args.temperature)
        auxiliary = auxiliary_loss(outputs, batch)
        loss = imitation["loss"] + auxiliary["total"]
        if roots:
            count = min(16, len(roots))
            if root_cursor == len(roots):
                root_order = rng.permutation(len(roots))
                root_cursor = 0
            indices = root_order[root_cursor:root_cursor + count]
            root_cursor += len(indices)
            seen_roots.update(indices)
            ranking = preference_step(adapter, [roots[index] for index in indices], device)
            loss = loss + args.branch_weight * ranking
            branch_steps += 1
            branch_loss += float(ranking.detach())
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        _clip(adapter.parameters(), args.grad_clip)
        optimizer.step()
        _accumulate(totals, batch, imitation, auxiliary, loss)
    metrics = _finalize(totals)
    metrics.update(branch_roots_used=len(seen_roots),
                   branch_rank_loss=branch_loss / branch_steps if branch_steps else None)
    return metrics


def _run_iql_epoch(actor: PolicyAdapter, q1: torch.nn.Module, q2: torch.nn.Module,
                   value: ScalarValue, actor_optimizer, critic_optimizer,
                   view, args, device) -> dict:
    actor.train()
    q1.train()
    q2.train()
    value.train()
    totals = _empty_totals()
    for batch in view.iter_batches(batch_size=args.batch, seed=args.seed,
                                   epoch=args.epoch, shuffle=True,
                                   one_batch_per_campaign=args.one_batch_per_campaign,
                                   reward_mode=args.reward_mode):
        batch = batch.to(device)
        outputs = actor(batch.obs, batch.legal)
        q1_values = q1(batch.obs, batch.legal).logits.gather(
            1, batch.action.unsqueeze(1)).squeeze(1)
        q2_values = q2(batch.obs, batch.legal).logits.gather(
            1, batch.action.unsqueeze(1)).squeeze(1)
        v_values = value(batch.obs)
        with torch.no_grad():
            next_v = value(batch.next_obs)
            targets = iql_targets(batch.reward, next_v, terminated=batch.terminated,
                                  next_valid=batch.next_valid, gamma=args.gamma)
        target_valid = batch.terminated | batch.next_valid
        q_error = 0.5 * ((q1_values - targets).square() + (q2_values - targets).square())
        q_loss, _ = _masked_mean(q_error, target_valid)
        v_loss = expectile_loss(v_values, torch.min(q1_values, q2_values).detach(),
                                args.expectile)
        with torch.no_grad():
            advantages = torch.min(q1_values, q2_values) - v_values
            weights = advantage_weights(advantages, beta=args.advantage_beta,
                                        cap=args.advantage_cap)
        imitation = imitation_loss(outputs.logits, batch, objective="bc",
                                   row_weights=weights)
        auxiliary = auxiliary_loss(outputs, batch)
        actor_loss = imitation["loss"] + auxiliary["total"]

        actor_optimizer.zero_grad(set_to_none=True)
        actor_loss.backward()
        _clip(actor.parameters(), args.grad_clip)
        actor_optimizer.step()

        critic_optimizer.zero_grad(set_to_none=True)
        (q_loss + v_loss).backward()
        _clip(list(q1.parameters()) + list(q2.parameters()) + list(value.parameters()),
              args.grad_clip)
        critic_optimizer.step()

        _accumulate(totals, batch, imitation, auxiliary, actor_loss,
                    q_mean=float(q1_values.detach().mean()),
                    v_mean=float(v_values.detach().mean()),
                    target_mean=float(targets.mean()),
                    advantage_mean=float(advantages.mean()))
    return _finalize(totals)


@torch.no_grad()
def _evaluate(adapter: PolicyAdapter, view, args, device) -> dict:
    adapter.eval()
    totals = _empty_totals()
    for batch in view.iter_batches(batch_size=args.batch, seed=args.seed, epoch=0,
                                   shuffle=False,
                                   one_batch_per_campaign=False,
                                   reward_mode=args.reward_mode):
        batch = batch.to(device)
        outputs = adapter(batch.obs, batch.legal)
        objective = "soft" if args.objective == "soft" else "bc"
        imitation = imitation_loss(outputs.logits, batch, objective=objective,
                                   temperature=args.temperature)
        auxiliary = auxiliary_loss(outputs, batch)
        loss = imitation["loss"] + auxiliary["total"]
        _accumulate(totals, batch, imitation, auxiliary, loss)
    return _finalize(totals)


# ---------------------------------------------------------------------------
# checkpoints


def feature_schema() -> dict:
    return {
        "contract": CONTRACT,
        "abi": ABI,
        "obs_fields": OBS_FIELDS,
        "action_count": ACTION_COUNT,
        "obs_dtype": "int16",
        "model_obs_dtype": "float32",
        "legal_dtype": "bool",
        "phases": list(PHASES),
        "phase_ids": dict(PHASE_IDS),
        "phase_group_ids": dict(PHASE_GROUP_IDS),
        "phase_groups": {phase: PHASE_GROUPS[phase] for phase in PHASES},
        "candidate_fields": ["action", "score", "samples", "boundaries"],
        "reward_modes": ["campaign", "battle"],
        "checkpoint_format": CHECKPOINT_FORMAT,
    }


def save_checkpoint(path: str | os.PathLike, payload: dict) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    torch.save(payload, temporary)
    os.replace(temporary, path)
    return path


def load_checkpoint(path: str | os.PathLike) -> dict:
    payload = torch.load(os.fspath(path), map_location="cpu", weights_only=False)
    if not isinstance(payload, dict) or payload.get("format") != CHECKPOINT_FORMAT:
        raise ValueError(f"{path}: not a {CHECKPOINT_FORMAT} checkpoint")
    if payload.get("abi") != ABI:
        raise ValueError(f"{path}: checkpoint ABI is {payload.get('abi')!r}, expected {ABI!r}")
    return payload


def _check_checkpoint_compat(payload: dict) -> None:
    schema = payload.get("feature_schema") or {}
    if payload.get("contract") != CONTRACT:
        raise ValueError(f"checkpoint contract is {payload.get('contract')!r}, expected {CONTRACT!r}")
    if schema.get("obs_fields") != OBS_FIELDS or schema.get("action_count") != ACTION_COUNT:
        raise ValueError("checkpoint feature schema does not match ABI v6 (448/592)")


def checkpoint_model(payload: dict) -> PolicyAdapter:
    _check_checkpoint_compat(payload)
    model = payload["model"]
    spec = model["config"]
    state_dict = model["state_dict"]
    if spec["module"] == "entity_v2":
        from entity_v2 import _with_checkpoint_text_prior_defaults

        spec = dict(spec, kwargs=_with_checkpoint_text_prior_defaults(spec["kwargs"], state_dict))
    adapter = adapter_from_spec(spec)
    adapter.load_state_dict(state_dict)
    adapter.eval()
    return adapter


def metrics_path(checkpoint: str | os.PathLike) -> Path:
    checkpoint = Path(checkpoint)
    return checkpoint.with_name(checkpoint.name + ".metrics.jsonl")


# ---------------------------------------------------------------------------
# CLI


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", action="append", required=True, metavar="GLOB",
                        help="JSONL shard glob; repeat for multiple patterns")
    parser.add_argument("--split", default="train")
    parser.add_argument("--val-split", default="dev")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=DEFAULT_EPOCHS)
    parser.add_argument("--batch", type=int, default=DEFAULT_BATCH)
    parser.add_argument("--lr", type=float, default=DEFAULT_LR)
    parser.add_argument("--weight-decay", type=float, default=DEFAULT_WEIGHT_DECAY)
    parser.add_argument("--grad-clip", type=float, default=DEFAULT_GRAD_CLIP)
    parser.add_argument("--objective", choices=("bc", "soft", "iql"), default="bc")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--init", type=Path, default=None,
                        help="BC checkpoint to warm-start (required for --objective iql)")
    parser.add_argument("--battle-reward", action="store_true",
                        help="use per-battle rewards instead of the campaign terminal reward")
    parser.add_argument("--temperature", type=float, default=DEFAULT_TEMPERATURE)
    parser.add_argument("--expectile", type=float, default=DEFAULT_EXPECTILE)
    parser.add_argument("--advantage-beta", type=float, default=DEFAULT_ADVANTAGE_BETA)
    parser.add_argument("--advantage-cap", type=float, default=DEFAULT_ADVANTAGE_CAP)
    parser.add_argument("--gamma", type=float, default=DEFAULT_GAMMA)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--model", choices=("auto", "tiny", "entity_v2"), default="auto")
    parser.add_argument("--model-config", default=None,
                        help="JSON object or path with model keyword arguments")
    parser.add_argument("--branch-weight", type=float, default=0.1,
                        help="BC/soft ranking loss weight, use 0 for a main-trajectory baseline")
    parser.add_argument("--rollout-episodes", type=int, default=None,
                        help="preregistered dev seeds per epoch (default up to 64, 0 disables)")
    parser.add_argument("--rollout-batch-size", type=int, default=64)
    parser.add_argument("--rollout-workers", type=int, default=8)
    parser.add_argument("--preregistration", type=Path, default=Path(__file__).resolve().parents[1]
                        / "docs/offline-training/preregistration.json")
    parser.add_argument("--one-batch-per-campaign", action="store_true",
                        help="emit one sampled batch per campaign (branch balanced)")
    return parser


def _parse_model_config(raw: str | None) -> dict:
    if raw is None:
        return {}
    text = raw.strip()
    if text.startswith("{"):
        data = json.loads(text)
    else:
        data = json.loads(Path(raw).read_text())
    if not isinstance(data, dict):
        raise ValueError("--model-config must be a JSON object")
    return data


def _validate_args(parser: argparse.ArgumentParser, args) -> None:
    if args.epochs < 1 or args.batch < 1 or args.threads < 1:
        parser.error("--epochs, --batch and --threads must be positive")
    if (not np.isfinite(args.branch_weight) or args.branch_weight < 0
            or (args.rollout_episodes is not None and args.rollout_episodes < 0)
            or min(args.rollout_batch_size, args.rollout_workers) < 1):
        parser.error("invalid branch weight or rollout budget")
    if args.lr <= 0 or args.weight_decay < 0 or args.grad_clip <= 0:
        parser.error("--lr and --grad-clip must be positive; --weight-decay non-negative")
    if args.temperature <= 0:
        parser.error("--temperature must be positive")
    if not 0 < args.expectile < 1:
        parser.error("--expectile must be in (0, 1)")
    if args.advantage_beta < 0 or args.advantage_cap <= 0:
        parser.error("--advantage-beta must be non-negative and --advantage-cap positive")
    if not 0 <= args.gamma <= 1:
        parser.error("--gamma must be in [0, 1]")
    if not isinstance(args.split, str) or not args.split:
        parser.error("--split must be a nonempty split name")
    if args.val_split is not None and not isinstance(args.val_split, str):
        parser.error("--val-split must be a split name")
    if args.objective == "iql" and args.init is None:
        parser.error("--objective iql requires --init with a BC checkpoint")
    if args.init is not None and not args.init.is_file():
        parser.error(f"--init checkpoint not found: {args.init}")


def _resolve_arguments(args, parser: argparse.ArgumentParser):
    if args.smoke:
        args.epochs = min(args.epochs, 2)
        if args.model == "auto":
            args.model = "tiny"
    if args.device.startswith("cuda") and not torch.cuda.is_available():
        parser.error(f"CUDA device requested but unavailable: {args.device}")
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    torch.set_num_threads(args.threads)
    return args


def _build_adapter(args, parser: argparse.ArgumentParser) -> tuple[PolicyAdapter, dict | None]:
    if args.init is not None:
        payload = load_checkpoint(args.init)
        _check_checkpoint_compat(payload)
        spec = payload["model"]["config"]
        if args.model not in ("auto", spec["module"]):
            parser.error(f"--init uses {spec['module']!r}, but --model is {args.model!r}")
        return checkpoint_model(payload).train(), payload
    kwargs = _parse_model_config(args.model_config)
    if args.model == "auto":
        try:
            _entity_class()
            module = "entity_v2"
        except Exception:
            module = "tiny"
    else:
        module = args.model
    if module == "tiny":
        merged = dict(DEFAULT_TINY)
        merged.update(kwargs)
        kwargs = merged
    try:
        return make_policy(module, kwargs), None
    except Exception as exc:
        if args.model == "auto" and module == "entity_v2" and not kwargs:
            print(json.dumps({"warning": f"entity_v2 unavailable ({exc}); using TinyPolicy"}),
                  file=sys.stderr)
            return make_policy("tiny", dict(DEFAULT_TINY)), None
        raise


def development_seeds(dataset, args, val_view):
    """Use only preregistered development seeds present in the validation dataset."""
    limit = args.rollout_episodes
    if limit == 0 or (limit is None and (args.smoke or args.objective == "iql")):
        return []
    split = args.val_split
    if val_view is None or split == args.split or not split.startswith("dev"):
        if limit:
            raise ContractError("rollout selection requires a held-out development split")
        return []
    registry = json.loads(args.preregistration.read_text())["splits"]
    training = {episode.campaign_seed for episode in dataset.episodes.values()
                if episode.split == args.split}
    development = {episode.campaign_seed for episode in dataset.episodes.values()
                   if episode.split == split}
    seeds = [entry["campaign_seed"] for entry in registry.get(split, {}).get("entries", ())
             if entry["campaign_seed"] in development]
    if training.intersection(seeds):
        raise ContractError("development rollout seeds overlap training campaigns")
    if limit is not None and len(seeds) < limit:
        raise ContractError(f"requested {limit} development rollouts, found {len(seeds)} registered seeds")
    if not seeds and not args.smoke:
        print("No preregistered development seeds match validation data, using offline loss",
              file=sys.stderr)
    return seeds[:limit if limit is not None else 64]


def selection_key(rollout, loss):
    if rollout is None:
        return (-loss,)
    return (rollout["wins"], rollout["total_cleared"], -rollout["truncated"], -loss)


def train(args, parser: argparse.ArgumentParser | None = None) -> dict:
    parser = parser or build_parser()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    torch.set_num_threads(max(1, int(args.threads)))
    device = torch.device(args.device)
    dataset = load_dataset(args.data)
    train_rows = dataset.split_rows(args.split)
    if not train_rows:
        raise ContractError(f"split {args.split!r} has no decision rows in {args.data}")
    train_view = OfflineSplit(dataset, args.split, train_rows)
    present = sorted({row.split for row in dataset.rows})
    requested_val = args.val_split
    val_rows = dataset.split_rows(requested_val) if requested_val else ()
    if not val_rows and requested_val == "dev":
        # The collected dev set is named dev2; pick the only/first dev* split.
        candidates = [name for name in present if name != args.split and name.startswith("dev")]
        if len(candidates) == 1:
            args.val_split = candidates[0]
            val_rows = dataset.split_rows(args.val_split)
            print(json.dumps({"note": f"validation split 'dev' is absent; using "
                                      f"{args.val_split!r}"}), file=sys.stderr)
    val_view = OfflineSplit(dataset, args.val_split, val_rows) if val_rows else None
    if requested_val and not val_rows:
        print(json.dumps({"warning": f"validation split {requested_val!r} has no rows; "
                                     "training without validation metrics"}),
              file=sys.stderr)
    seeds = development_seeds(dataset, args, val_view)
    roots = (branch_preferences(dataset, args.split)
             if args.branch_weight and args.objective != "iql" else [])
    stats = dataset.stats()
    adapter, init_payload = _build_adapter(args, parser)
    adapter = adapter.to(device)
    if init_payload is not None:
        init_digest = init_payload.get("data_manifest", {}).get("digest")
        if init_digest and init_digest != dataset.digest:
            print(json.dumps({"warning": "initial checkpoint manifest digest differs from "
                                         "the current shards",
                              "init_digest": init_digest, "data_digest": dataset.digest}),
                  file=sys.stderr)
    args.reward_mode = "battle" if args.battle_reward else "campaign"
    args.epoch = 0

    if args.objective == "iql":
        q1 = copy.deepcopy(adapter)
        q2 = copy.deepcopy(adapter)
        value = ScalarValue(OBS_FIELDS, width=DEFAULT_TINY["width"]).to(device)
        actor_optimizer = _make_optimizer(adapter.parameters(), args)
        critic_optimizer = _make_optimizer(
            list(q1.parameters()) + list(q2.parameters()) + list(value.parameters()), args)
    else:
        q1 = q2 = value = None
        actor_optimizer = _make_optimizer(adapter.parameters(), args)
        critic_optimizer = None

    history: list[dict] = []
    best_epoch = 0
    best_loss = None
    best_key = None
    best_actor_state = None
    best_critic_state = None
    metrics_file = metrics_path(args.out)
    metrics_file.parent.mkdir(parents=True, exist_ok=True)
    training_started = time.time()
    with metrics_file.open("w", encoding="utf-8") as sink:
        for epoch in range(1, args.epochs + 1):
            args.epoch = epoch
            started = time.time()
            if args.objective == "iql":
                train_metrics = _run_iql_epoch(adapter, q1, q2, value, actor_optimizer,
                                               critic_optimizer, train_view, args, device)
            else:
                train_metrics = _run_bc_epoch(adapter, actor_optimizer, train_view, args,
                                              device, roots)
            val_metrics = (_evaluate(adapter, val_view, args, device)
                           if val_view is not None else None)
            rollout = None
            if seeds:
                from eval_legend_model import evaluate_campaigns
                rollout, _ = evaluate_campaigns(adapter, seeds, device=device,
                                                batch_size=args.rollout_batch_size,
                                                workers=args.rollout_workers)
            record = {
                "event": "epoch",
                "epoch": epoch,
                "objective": args.objective,
                "train_loss": train_metrics["loss"],
                "val_loss": None if val_metrics is None else val_metrics["loss"],
                "train_accuracy": train_metrics["accuracy"],
                "val_accuracy": None if val_metrics is None else val_metrics["accuracy"],
                "train_imitation": train_metrics["imitation"],
                "train_auxiliary": train_metrics["auxiliary"],
                "phase_counts": train_metrics["phase_counts"],
                "known_labels": train_metrics["known_labels"],
                "trainable_rows": train_metrics["trainable_rows"],
                "soft_rows": train_metrics["soft_rows"],
                "score_scale_mean": train_metrics["score_scale_mean"],
                "temperature": args.temperature,
                "q_mean": train_metrics["q_mean"] if args.objective == "iql" else None,
                "v_mean": train_metrics["v_mean"] if args.objective == "iql" else None,
                "q_target_mean": (train_metrics["q_target_mean"]
                                  if args.objective == "iql" else None),
                "advantage_mean": (train_metrics["advantage_mean"]
                                   if args.objective == "iql" else None),
                "return_scale": RETURN_SCALE,
                "seconds": time.time() - started,
                "rows": train_metrics["rows"],
                "branch_roots_used": train_metrics.get("branch_roots_used", 0),
                "branch_rank_loss": train_metrics.get("branch_rank_loss"),
                "dev_rollout": rollout,
            }
            history.append(record)
            sink.write(json.dumps(_jsonable(record)) + "\n")
            sink.flush()
            print(json.dumps(_jsonable(record)), flush=True)

            selection = record["val_loss"] if record["val_loss"] is not None else record["train_loss"]
            key = selection_key(rollout, selection)
            if best_key is None or key >= best_key:
                best_key = key
                best_loss = selection
                best_epoch = epoch
                best_actor_state = {name: tensor.detach().cpu().clone()
                                    for name, tensor in adapter.state_dict().items()}
                if args.objective == "iql":
                    best_critic_state = {
                        "q1": {name: tensor.detach().cpu().clone()
                               for name, tensor in q1.state_dict().items()},
                        "q2": {name: tensor.detach().cpu().clone()
                               for name, tensor in q2.state_dict().items()},
                        "value": {name: tensor.detach().cpu().clone()
                                  for name, tensor in value.state_dict().items()},
                    }
        elapsed = time.time() - training_started

    best_record = next((record for record in history if record["epoch"] == best_epoch),
                       history[-1] if history else None)
    training_metadata = {
        "objective": args.objective,
        "optimizer": "AdamW",
        "lr": args.lr,
        "weight_decay": args.weight_decay,
        "grad_clip": args.grad_clip,
        "batch_size": args.batch,
        "epochs": len(history),
        "seed": args.seed,
        "device": str(device),
        "split": args.split,
        "val_split": args.val_split if val_view is not None else None,
        "smoke": bool(args.smoke),
        "one_batch_per_campaign": bool(args.one_batch_per_campaign),
        "imitation": {
            "phase_grouping": "battle and camp means averaged equally",
            "hard_labels": "recorded action",
            "trainable": "decisions with at least two legal actions",
        },
        "soft_labels": {
            "enabled": args.objective == "soft",
            "temperature": args.temperature,
            "score_scale": "auto (per-decision population standard deviation, floor 1e-6)",
            "observed_mean_scale": (best_record["score_scale_mean"]
                                    if best_record is not None else None),
            "teacher": "softmax over compared search candidates",
        },
        "auxiliary_weights": dict(AUX_WEIGHTS),
        "branch_preferences": {"weight": args.branch_weight if args.objective != "iql" else 0,
                               "eligible_roots": len(roots),
                               "pairs": sum(len(root.pairs) for root in roots)},
        "checkpoint_selection": {
            "criterion": ("wins, total clears, fewer truncations, offline loss" if seeds
                          else "offline loss"),
            "dev_seeds": seeds,
        },
        "reward": {
            "mode": args.reward_mode,
            "gamma": args.gamma,
            "return_scale": RETURN_SCALE,
            "campaign": "campaign_reward +1 victory, -1 defeat, 0 truncation",
            "battle": "per-battle reward +1 win, -1 loss, 0 truncated",
        },
        "iql": ({
            "expectile": args.expectile,
            "advantage_beta": args.advantage_beta,
            "advantage_cap": args.advantage_cap,
            "reward_mode": args.reward_mode,
            "gamma": args.gamma,
            "return_scale": RETURN_SCALE,
            "q_target": "r + gamma * V(s') * I(not terminated) * I(next_valid)",
            "bootstrap": "terminals have zero bootstrap; missing nonterminal successors are "
                         "excluded from the Q target loss",
            "value_head": "ScalarValue over ABI v6 observation",
            "init_checkpoint": str(args.init),
        } if args.objective == "iql" else None),
        "manifest_digest": dataset.digest,
        "init_manifest_digest": (init_payload.get("data_manifest", {}).get("digest")
                                 if init_payload is not None else None),
        "elapsed_seconds": elapsed,
    }
    payload = {
        "format": CHECKPOINT_FORMAT,
        "contract": CONTRACT,
        "abi": ABI,
        "feature_schema": feature_schema(),
        "model": {
            "module": adapter.module_name,
            "config": adapter.spec(),
            "state_dict": best_actor_state,
        },
        "data_manifest": dataset.manifest_info(),
        "data_stats": stats,
        "objective": args.objective,
        "training": training_metadata,
        "best_epoch": best_epoch,
        "metrics": best_record,
        "history": history,
        "created_unix": int(time.time()),
        "critic": None if best_critic_state is None else {
            "q1_spec": adapter.spec(),
            "q2_spec": adapter.spec(),
            "value_config": {"obs_fields": OBS_FIELDS, "width": DEFAULT_TINY["width"]},
            **best_critic_state,
        },
    }
    save_checkpoint(args.out, payload)
    summary = {
        "event": "final",
        "checkpoint": str(args.out),
        "metrics": str(metrics_file),
        "objective": args.objective,
        "epochs": len(history),
        "best_epoch": best_epoch,
        "best_selection_loss": best_loss,
        "best_dev_rollout": best_record["dev_rollout"],
        "abi": ABI,
        "manifest_digest": dataset.digest,
        "data_stats": stats,
        "elapsed_seconds": elapsed,
    }
    with metrics_file.open("a", encoding="utf-8") as sink:
        sink.write(json.dumps(_jsonable(summary)) + "\n")
    print(json.dumps(_jsonable(summary)), flush=True)
    return summary


def main(argv: list[str] | None = None) -> dict:
    parser = build_parser()
    args = parser.parse_args(argv)
    _validate_args(parser, args)
    _resolve_arguments(args, parser)
    return train(args, parser)


if __name__ == "__main__":
    main()
