"""Loader for the ``legend-offline-v1`` JSONL contract.

This module is the Python side of ``docs/offline-training/data-contract.md``.
It parses UTF-8 JSONL shards with the standard library and numpy, validates the
contract, reconstructs successor states from the next decision row, and packs
fixed-shape torch batches for :mod:`train_offline`.

Contract summary (ABI v6, Legend 12):

* one ``manifest`` line per shard, then ``episode``/``decision``/``branch``
  records in any order;
* ``decision.next`` is ``index + 1`` for every row but the last, and ``-1`` on
  the last row, which must be a real termination or a truncation;
* every decision of an episode lives in one shard (``next`` is shard-local);
* the first decision is the draft leader (phase ``draft``, action 107..109);
* branches are metadata only in v1 and inherit the source campaign split.

Batch fields (``Batch``)::

    obs            float32 [B, 448]
    legal          bool    [B, 592]
    action         int64   [B]
    phase          int64   [B]     draft=0 camp=1 battle=2 (``PHASE_IDS``)
    phase_group    int64   [B]     camp=0 battle=1 (draft joins camp)
    battle_id      int64   [B]
    next_obs       float32 [B, 448]
    has_next       bool    [B]     an explicit next decision row exists
    next_valid     bool    [B]     bootstrap state is usable
    next_legal     bool    [B, 592] empty for real terminations
    terminated     bool    [B]
    truncated      bool    [B]
    reward         float32 [B]     campaign or per-battle reward (see reward_mode)
    campaign_result int64  [B]     +1/-1/0 with ``campaign_known``
    future_clear   int64   [B]     settled clears still ahead, ``future_known``
    battle_result  int64   [B]     +1/-1/0 with ``battle_known``
    cand_actions   int64   [B, C]  search candidates (padding -1)
    cand_scores    float32 [B, C]
    cand_mask      bool    [B, C]
    cand_count     int64   [B]

``next_obs`` for the last row of a real termination is the retained final
observation but ``next_valid`` is false; the last row of a truncation reuses its
own retained observation and ``next_valid`` is true, so IQL can bootstrap from
the last *observed* state (see the handoff, P3.2).
"""

from __future__ import annotations

from dataclasses import dataclass, fields, replace
import glob
import hashlib
import json
import math
import os
from pathlib import Path
from typing import Iterable, Iterator, Sequence

import numpy as np
import torch

CONTRACT = "legend-offline-v1"
ABI = "v6"
OBS_FIELDS = 448
ACTION_COUNT = 592
PHASES = ("draft", "camp", "battle")
PHASE_IDS = {"draft": 0, "camp": 1, "battle": 2}
PHASE_GROUPS = {"draft": "camp", "camp": "camp", "battle": "battle"}
PHASE_GROUP_IDS = {"camp": 0, "battle": 1}
#: Names used by the handoff/preregistration. Shards may use other labels
#: (the collected dev2-v1 run uses ``dev2``), so split names are validated as
#: nonempty strings rather than against this list.
SPLITS = ("train", "dev", "acceptance", "final")
LEADER_ACTIONS = (107, 108, 109)
DEFAULT_BATCH_SIZE = 256
CAMPAIGN_RESULTS = {"victory": 1, "defeat": -1, "truncated": 0}
BATTLE_RESULTS = {"win": 1, "loss": -1, "truncated": 0}
MANIFEST_DIGEST_TAG = b"legend-offline-manifest-v1\0"


class ContractError(ValueError):
    """A shard does not satisfy the v1 data contract."""


# ---------------------------------------------------------------------------
# small validation helpers


def _error(where: str, message: str) -> None:
    raise ContractError(f"{where}: {message}")


def _require(condition: bool, where: str, message: str) -> None:
    if not condition:
        _error(where, message)


def _int(value, where: str, name: str, *, minimum: int | None = None,
         maximum: int | None = None) -> int:
    _require(isinstance(value, int) and not isinstance(value, bool), where,
             f"{name} must be an integer, got {value!r}")
    if minimum is not None:
        _require(value >= minimum, where, f"{name} must be >= {minimum}, got {value}")
    if maximum is not None:
        _require(value <= maximum, where, f"{name} must be <= {maximum}, got {value}")
    return value


def _number(value, where: str, name: str) -> float:
    _require(isinstance(value, (int, float)) and not isinstance(value, bool), where,
             f"{name} must be a number, got {value!r}")
    value = float(value)
    _require(math.isfinite(value), where, f"{name} must be finite")
    return value


def _bool(value, where: str, name: str) -> bool:
    _require(isinstance(value, bool), where, f"{name} must be a boolean")
    return value


def _string(value, where: str, name: str) -> str:
    _require(isinstance(value, str) and value, where, f"{name} must be a nonempty string")
    return value


def _split(value, where: str, name: str = "split") -> str:
    _require(isinstance(value, str) and bool(value.strip()), where,
             f"{name} must be a nonempty string")
    return value


def _obs(value, where: str) -> np.ndarray:
    _require(isinstance(value, list), where, "obs must be a list of integers")
    _require(len(value) == OBS_FIELDS, where,
             f"obs must contain {OBS_FIELDS} fields, got {len(value)}")
    observation = np.asarray(value, dtype=np.int64)
    _require(observation.ndim == 1 and observation.size == OBS_FIELDS, where,
             "obs must be a flat integer vector")
    limits = np.iinfo(np.int16)
    _require(bool(np.all(observation >= limits.min) and np.all(observation <= limits.max)), where,
             "obs entries must fit int16")
    return observation.astype(np.int16)


# ---------------------------------------------------------------------------
# records


@dataclass(frozen=True)
class Candidate:
    action: int
    score: float
    samples: int | None = None
    boundaries: int | None = None


@dataclass
class Decision:
    episode_id: str
    index: int
    phase: str
    battle_id: int
    obs: np.ndarray
    legal: tuple[int, ...]
    action: int
    next_index: int
    terminated: bool
    truncated: bool
    reward: float
    campaign_reward: float
    cleared_before: int | None
    future_clear: int | None
    battle_result: str | None
    campaign_result: str | None
    candidates: tuple[Candidate, ...]
    search: dict
    split: str
    shard: str
    where: str

    @property
    def phase_group(self) -> str:
        return PHASE_GROUPS[self.phase]

    @property
    def trainable(self) -> bool:
        """A row carries policy supervision only when more than one action is legal."""
        return len(self.legal) >= 2

    @property
    def comparable(self) -> tuple[Candidate, ...]:
        return tuple(c for c in self.candidates if math.isfinite(c.score))

    @property
    def soft(self) -> bool:
        """At least two distinct, comparable search candidates."""
        return len(self.comparable) >= 2


@dataclass
class Episode:
    episode_id: str
    split: str
    roster: tuple[str, ...]
    leader: int | None
    result: str
    cleared: int
    campaign_seed: int | None
    team_seed: int | None
    search_seed: int | None
    declared_decisions: int | None
    config: dict
    decisions: list[Decision]

    @property
    def last(self) -> Decision:
        return self.decisions[-1]

    @property
    def campaign_result(self) -> str | None:
        return self.result if self.result in ("victory", "defeat") else None


@dataclass(frozen=True)
class Branch:
    branch_id: str
    root_episode_id: str
    root_decision_index: int
    root_phase: str | None
    root_battle_id: int | None
    split: str
    action: int | None
    outcome: str | None
    steps: int | None
    cleared_final: int | None
    cleared_delta: int | None
    raw: dict


@dataclass
class Row:
    episode: Episode
    decision: Decision
    next_obs: np.ndarray
    next_legal: tuple[int, ...]
    has_next: bool
    next_valid: bool
    battle_reward: float = 0.0
    campaign_result: str | None = None

    @property
    def episode_id(self) -> str:
        return self.decision.episode_id

    @property
    def campaign_id(self) -> str:
        # v1 branch records are labels only; a trajectory belongs to its episode.
        return self.decision.episode_id

    @property
    def split(self) -> str:
        return self.episode.split

    @property
    def phase(self) -> str:
        return self.decision.phase

    @property
    def phase_group(self) -> str:
        return self.decision.phase_group

    @property
    def battle_result_value(self) -> int:
        return BATTLE_RESULTS.get(self.decision.battle_result or "", 0)

    @property
    def battle_known(self) -> bool:
        return self.decision.phase == "battle" and self.decision.battle_result in ("win", "loss")

    @property
    def campaign_result_value(self) -> int:
        return CAMPAIGN_RESULTS.get(self.campaign_result or "", 0)

    @property
    def campaign_known(self) -> bool:
        return self.campaign_result in ("victory", "defeat")

    @property
    def future_clear_value(self) -> int:
        return -1 if self.decision.future_clear is None else self.decision.future_clear

    @property
    def future_known(self) -> bool:
        return self.decision.future_clear is not None


# ---------------------------------------------------------------------------
# parsing


def _expand(patterns: Iterable[str | os.PathLike]) -> tuple[Path, ...]:
    paths: list[Path] = []
    for raw in patterns:
        pattern = os.fspath(raw)
        matches = sorted(glob.glob(pattern, recursive=True))
        if not matches:
            candidate = Path(pattern)
            if candidate.is_dir():
                matches = sorted(str(p) for p in candidate.glob("*.jsonl"))
        _require(bool(matches), "data", f"no shard matched {pattern!r}")
        for match in matches:
            path = Path(match)
            if path.is_dir():
                paths.extend(sorted(path.glob("*.jsonl")))
            else:
                paths.append(path)
    unique: list[Path] = []
    seen: set[str] = set()
    for path in paths:
        resolved = str(path.resolve())
        if resolved not in seen:
            seen.add(resolved)
            unique.append(path.resolve())
    _require(bool(unique), "data", "no shard files were found")
    return tuple(sorted(unique, key=str))


def _check_manifest(record: dict, where: str) -> tuple[str | None, dict]:
    _require(record.get("type") == "manifest", where, "the first nonempty line must be a manifest")
    _require(record.get("format") == CONTRACT, where,
             f"unsupported format {record.get('format')!r}, expected {CONTRACT!r}")
    _require(record.get("abi") == ABI, where,
             f"unsupported ABI {record.get('abi')!r}, expected {ABI!r}")
    _require(record.get("obs_fields") == OBS_FIELDS, where,
             f"obs_fields must be {OBS_FIELDS}, got {record.get('obs_fields')!r}")
    _require(record.get("action_count") == ACTION_COUNT, where,
             f"action_count must be {ACTION_COUNT}, got {record.get('action_count')!r}")
    split = record.get("split")
    if split is not None:
        split = _split(split, where, "manifest split")
    return split, record


def _parse_episode(record: dict, where: str, shard_split: str | None) -> Episode:
    episode_id = _string(record.get("episode_id"), where, "episode_id")
    split = _split(record.get("split", shard_split), where, "episode split")
    if shard_split is not None:
        _require(split == shard_split, where,
                 f"episode split {split!r} disagrees with shard split {shard_split!r}")
    roster = record.get("roster")
    _require(isinstance(roster, list) and len(roster) == 3, where,
             "roster must list three hero slots")
    _require(all(isinstance(hero, str) and hero for hero in roster), where,
             "roster entries must be nonempty strings")
    result = record.get("result")
    _require(result in ("victory", "defeat", "truncated"), where,
             f"episode result must be victory/defeat/truncated, got {result!r}")
    cleared = _int(record.get("cleared"), where, "cleared", minimum=0, maximum=12)
    if result == "victory":
        _require(cleared == 12, where, "a victory must have cleared == 12")
    if result == "defeat":
        _require(cleared < 12, where, "a defeat must have cleared < 12")
    leader = record.get("leader")
    if leader is not None:
        _int(leader, where, "leader", minimum=0, maximum=2)
    seeds: dict[str, int | None] = {}
    for name in ("campaign_seed", "team_seed", "search_seed"):
        value = record.get(name)
        if value is not None:
            _int(value, where, name, minimum=0)
        seeds[name] = value
    declared = record.get("decisions")
    if declared is not None:
        declared = _int(declared, where, "decisions", minimum=1)
    config = record.get("config", {})
    _require(isinstance(config, dict), where, "config must be an object")
    return Episode(
        episode_id=episode_id, split=split, roster=tuple(roster), leader=leader,
        result=result, cleared=cleared, campaign_seed=seeds["campaign_seed"],
        team_seed=seeds["team_seed"], search_seed=seeds["search_seed"],
        declared_decisions=declared, config=config, decisions=[],
    )


def _parse_candidates(value, where: str, legal: tuple[int, ...]) -> tuple[Candidate, ...]:
    _require(isinstance(value, list), where, "search.candidates must be a list")
    candidates: list[Candidate] = []
    seen: set[int] = set()
    for position, entry in enumerate(value):
        item_where = f"{where} candidate[{position}]"
        _require(isinstance(entry, dict), item_where, "candidate must be an object")
        action = _int(entry.get("action"), item_where, "action", minimum=0,
                      maximum=ACTION_COUNT - 1)
        _require(action in legal, item_where, f"candidate action {action} is not legal")
        _require(action not in seen, item_where, f"duplicate candidate action {action}")
        seen.add(action)
        score = _number(entry.get("score"), item_where, "score")
        samples = entry.get("samples")
        if samples is not None:
            samples = _int(samples, item_where, "samples", minimum=0)
        boundaries = entry.get("boundaries")
        if boundaries is not None:
            boundaries = _int(boundaries, item_where, "boundaries", minimum=0)
        candidates.append(Candidate(action=action, score=score, samples=samples,
                                    boundaries=boundaries))
    return tuple(candidates)


def _parse_decision(record: dict, where: str, shard_split: str | None) -> Decision:
    episode_id = _string(record.get("episode_id"), where, "episode_id")
    index = _int(record.get("index"), where, "index", minimum=0)
    phase = record.get("phase")
    _require(phase in PHASES, where, f"phase must be one of {PHASES}, got {phase!r}")
    battle_id = _int(record.get("battle_id"), where, "battle_id", minimum=0)
    observation = _obs(record.get("obs"), where)
    legal_value = record.get("legal")
    _require(isinstance(legal_value, list) and legal_value, where,
             "legal must be a nonempty list")
    legal = tuple(_int(action, where, "legal entry", minimum=0, maximum=ACTION_COUNT - 1)
                  for action in legal_value)
    _require(len(set(legal)) == len(legal), where, "legal actions must be unique")
    action = _int(record.get("action"), where, "action", minimum=0,
                  maximum=ACTION_COUNT - 1)
    _require(action in legal, where, f"recorded action {action} is not legal")
    next_index = _int(record.get("next"), where, "next", minimum=-1)
    _require(next_index == -1 or next_index == index + 1, where,
             f"next must be {index + 1} or -1, got {next_index}")
    terminated = _bool(record.get("terminated", False), where, "terminated")
    truncated = _bool(record.get("truncated", False), where, "truncated")
    _require(not (terminated and truncated), where,
             "terminated and truncated cannot both be true")
    reward = _number(record.get("reward", 0), where, "reward")
    campaign_reward = _number(record.get("campaign_reward", 0), where, "campaign_reward")
    cleared_before = record.get("cleared_before")
    if cleared_before is not None:
        cleared_before = _int(cleared_before, where, "cleared_before", minimum=0, maximum=12)
    future_clear = record.get("future_clear")
    if future_clear is not None:
        future_clear = _int(future_clear, where, "future_clear", minimum=0, maximum=12)
    battle_result = record.get("battle_result")
    _require(battle_result in (None, "win", "loss", "truncated"), where,
             f"battle_result must be win/loss/truncated/null, got {battle_result!r}")
    if battle_result is not None:
        _require(phase == "battle", where, "battle_result is only defined on battle decisions")
    campaign_result = record.get("campaign_result")
    _require(campaign_result in (None, "victory", "defeat", "truncated"), where,
             f"campaign_result must be victory/defeat/truncated/null, got {campaign_result!r}")
    search = record.get("search", {})
    _require(isinstance(search, dict), where, "search must be an object")
    candidates = _parse_candidates(search.get("candidates", []), f"{where}.search", legal)
    best = search.get("best_score")
    if best is not None:
        _number(best, where, "search.best_score")
    split = _split(record.get("split", shard_split), where, "decision split")
    return Decision(
        episode_id=episode_id, index=index, phase=phase, battle_id=battle_id,
        obs=observation, legal=legal, action=action, next_index=next_index,
        terminated=terminated, truncated=truncated, reward=reward,
        campaign_reward=campaign_reward, cleared_before=cleared_before,
        future_clear=future_clear, battle_result=battle_result,
        campaign_result=campaign_result, candidates=candidates, search=search,
        split=split, shard="", where=where,
    )


def _parse_branch(record: dict, where: str, shard_split: str | None) -> Branch:
    branch_id = _string(record.get("branch_id"), where, "branch_id")
    root_episode_id = _string(record.get("root_episode_id"), where, "root_episode_id")
    root_decision_index = _int(record.get("root_decision_index"), where,
                               "root_decision_index", minimum=0)
    root_phase = record.get("root_phase")
    _require(root_phase in (None,) + PHASES, where,
             f"root_phase must be one of {PHASES} or null")
    root_battle_id = record.get("root_battle_id")
    if root_battle_id is not None:
        root_battle_id = _int(root_battle_id, where, "root_battle_id", minimum=0)
    split = _split(record.get("split", shard_split), where, "branch split")
    if shard_split is not None:
        _require(split == shard_split, where,
                 f"branch split {split!r} disagrees with shard split {shard_split!r}")
    action = record.get("action")
    if action is not None:
        action = _int(action, where, "action", minimum=0, maximum=ACTION_COUNT - 1)
    outcome = record.get("outcome")
    _require(outcome in (None, "win", "loss", "truncated"), where,
             f"outcome must be win/loss/truncated/null, got {outcome!r}")
    steps = record.get("steps")
    if steps is not None:
        steps = _int(steps, where, "steps", minimum=0)
    cleared_final = record.get("cleared_final")
    if cleared_final is not None:
        cleared_final = _int(cleared_final, where, "cleared_final", minimum=0, maximum=12)
    cleared_delta = record.get("cleared_delta")
    if cleared_delta is not None:
        cleared_delta = _int(cleared_delta, where, "cleared_delta")
    return Branch(branch_id=branch_id, root_episode_id=root_episode_id,
                  root_decision_index=root_decision_index, root_phase=root_phase,
                  root_battle_id=root_battle_id, split=split, action=action,
                  outcome=outcome, steps=steps, cleared_final=cleared_final,
                  cleared_delta=cleared_delta, raw=record)


# ---------------------------------------------------------------------------
# assembly


def _assemble(episodes: dict[str, Episode], raw: dict[str, list[Decision]],
              branches: list[Branch], *, strict: bool) -> None:
    for episode_id, decisions in raw.items():
        where = f"episode {episode_id}"
        episode = episodes.get(episode_id)
        _require(episode is not None, where,
                 "decision rows have no matching episode record")
        decisions.sort(key=lambda decision: decision.index)
        shards = {decision.shard for decision in decisions}
        _require(len(shards) == 1, where,
                 "all decisions of an episode must live in one shard")
        indices = [decision.index for decision in decisions]
        _require(indices == list(range(len(decisions))), where,
                 f"decision indices must be contiguous from 0, got {indices}")
        if episode.declared_decisions is not None:
            _require(episode.declared_decisions == len(decisions), where,
                     f"episode declares {episode.declared_decisions} decisions, "
                     f"found {len(decisions)}")
        for position, decision in enumerate(decisions):
            row_where = f"{decision.where} ({episode_id}[{decision.index}])"
            _require(decision.split == episode.split, row_where,
                     f"decision split {decision.split!r} disagrees with episode "
                     f"split {episode.split!r}")
            _require(decision.episode_id == episode_id, row_where, "episode_id mismatch")
            expected = position + 1 if position + 1 < len(decisions) else -1
            _require(decision.next_index == expected, row_where,
                     f"next link must be {expected}, got {decision.next_index}")
            if position + 1 < len(decisions):
                _require(not decision.terminated and not decision.truncated, row_where,
                         "only the final decision may be terminated or truncated")
            else:
                _require(decision.terminated or decision.truncated, row_where,
                         "the final decision must be terminated or truncated")
        first = decisions[0]
        _require(first.phase == "draft", f"{episode_id}[0]",
                 "the first policy decision must be the draft leader")
        _require(first.action in LEADER_ACTIONS, f"{episode_id}[0]",
                 f"the first action must be a draft leader {LEADER_ACTIONS}, "
                 f"got {first.action}")
        episode.decisions = decisions
        _check_episode_labels(episode, decisions, strict=strict)
    for episode in episodes.values():
        _require(bool(episode.decisions), f"episode {episode.episode_id}",
                 "episode has no decision rows")
    for branch in branches:
        where = f"branch {branch.branch_id}"
        root = episodes.get(branch.root_episode_id)
        _require(root is not None, where,
                 f"root episode {branch.root_episode_id!r} is not present")
        _require(branch.split == root.split, where,
                 f"branch split {branch.split!r} disagrees with root split {root.split!r}")
        _require(branch.root_decision_index < len(root.decisions), where,
                 "root_decision_index is out of range for the root episode")
        root_decision = root.decisions[branch.root_decision_index]
        if branch.root_phase is not None:
            _require(branch.root_phase == root_decision.phase, where,
                     f"root_phase {branch.root_phase!r} disagrees with root decision "
                     f"phase {root_decision.phase!r}")
        if branch.action is not None:
            _require(branch.action in root_decision.legal, where,
                     f"branch action {branch.action} is not legal at the root state")


def _check_episode_labels(episode: Episode, decisions: list[Decision], *, strict: bool) -> None:
    where = f"episode {episode.episode_id}"
    last = decisions[-1]
    if not strict:
        return
    if episode.result == "truncated":
        _require(last.truncated and not last.terminated, f"{where} final",
                 "a truncated episode must end truncated")
        _require(last.campaign_reward == 0, f"{where} final",
                 "a truncated episode uses campaign_reward 0")
        _require(last.campaign_result in (None, "truncated"), f"{where} final",
                 "a truncated episode has no victory/defeat campaign_result")
    else:
        _require(last.terminated and not last.truncated, f"{where} final",
                 "a finished episode must end terminated")
        _require(last.campaign_result in (None, episode.result), f"{where} final",
                 f"final campaign_result {last.campaign_result!r} disagrees with "
                 f"episode result {episode.result!r}")
        expected_reward = 1.0 if episode.result == "victory" else -1.0
        _require(last.campaign_reward == expected_reward, f"{where} final",
                 f"final campaign_reward must be {expected_reward:+.0f} for "
                 f"{episode.result!r}")
        _require(abs(last.reward) <= 1.0, f"{where} final", "reward is outside [-1, 1]")
    previous_cleared = -1
    battle_results: dict[int, str] = {}
    for decision in decisions:
        row_where = f"{decision.where} ({decision.episode_id}[{decision.index}])"
        if decision.campaign_result is not None:
            allowed = (None, "truncated") if episode.result == "truncated" else (episode.result,)
            _require(decision.campaign_result in allowed, row_where,
                     f"campaign_result {decision.campaign_result!r} disagrees with "
                     f"episode result {episode.result!r}")
        if decision.index + 1 < len(decisions):
            _require(decision.campaign_reward == 0, row_where,
                     "only the final decision may carry a campaign_reward")
        if decision.cleared_before is not None:
            _require(decision.cleared_before <= episode.cleared, row_where,
                     "cleared_before exceeds the final cleared count")
            _require(decision.cleared_before >= previous_cleared, row_where,
                     "cleared_before must be non-decreasing")
            previous_cleared = decision.cleared_before
        if decision.future_clear is not None:
            _require(decision.cleared_before is not None, row_where,
                     "future_clear requires cleared_before")
            _require(decision.cleared_before + decision.future_clear == episode.cleared,
                     row_where,
                     f"cleared_before + future_clear = {decision.cleared_before + decision.future_clear}"
                     f" but episode cleared is {episode.cleared}")
        if decision.phase == "battle" and decision.battle_result is not None:
            previous = battle_results.setdefault(decision.battle_id, decision.battle_result)
            _require(previous == decision.battle_result, row_where,
                     f"battle {decision.battle_id} mixes battle_result "
                     f"{previous!r} and {decision.battle_result!r}")


def _build_rows(episode: Episode) -> list[Row]:
    decisions = episode.decisions
    last = decisions[-1]
    # Contract: campaign_result is the campaign outcome on real terminations.
    # Accept it either repeated on rows or recorded only on the final row.
    effective_campaign = [
        decision.campaign_result
        or (episode.result if decision is last and episode.result in ("victory", "defeat") else None)
        for decision in decisions
    ]
    # Per-battle reward attaches to the last decision of each battle.
    battle_last: dict[int, int] = {}
    for position, decision in enumerate(decisions):
        if decision.phase == "battle":
            battle_last[decision.battle_id] = position
    battle_rewards = [0.0] * len(decisions)
    for position in battle_last.values():
        battle_rewards[position] = float(BATTLE_RESULTS.get(decisions[position].battle_result or "", 0))
    rows: list[Row] = []
    for position, decision in enumerate(decisions):
        if position + 1 < len(decisions):
            successor = decisions[position + 1]
            next_obs, next_legal = successor.obs, successor.legal
            has_next, next_valid = True, True
        elif decision.truncated:
            next_obs, next_legal = decision.obs, decision.legal
            has_next, next_valid = False, True
        else:
            next_obs, next_legal = decision.obs, ()
            has_next, next_valid = False, False
        rows.append(Row(
            episode=episode, decision=decision, next_obs=next_obs,
            next_legal=tuple(next_legal), has_next=has_next, next_valid=next_valid,
            battle_reward=battle_rewards[position],
            campaign_result=effective_campaign[position],
        ))
    return rows


# ---------------------------------------------------------------------------
# dataset


def _manifest_digest(payloads: Sequence[bytes]) -> str:
    digest = hashlib.sha256()
    digest.update(MANIFEST_DIGEST_TAG)
    digest.update(CONTRACT.encode("utf-8") + b"\0")
    for payload in payloads:
        digest.update(len(payload).to_bytes(8, "big"))
        digest.update(payload)
    return digest.hexdigest()


@dataclass
class Batch:
    obs: torch.Tensor
    legal: torch.Tensor
    action: torch.Tensor
    phase: torch.Tensor
    phase_group: torch.Tensor
    battle_id: torch.Tensor
    next_obs: torch.Tensor
    has_next: torch.Tensor
    next_valid: torch.Tensor
    next_legal: torch.Tensor
    terminated: torch.Tensor
    truncated: torch.Tensor
    reward: torch.Tensor
    campaign_result: torch.Tensor
    campaign_known: torch.Tensor
    future_clear: torch.Tensor
    future_known: torch.Tensor
    battle_result: torch.Tensor
    battle_known: torch.Tensor
    cand_actions: torch.Tensor
    cand_scores: torch.Tensor
    cand_mask: torch.Tensor
    cand_count: torch.Tensor
    decision_index: torch.Tensor
    episode_ids: tuple[str, ...]
    campaign_ids: tuple[str, ...]
    split: str

    def __len__(self) -> int:
        return int(self.obs.shape[0])

    def to(self, device: torch.device | str) -> "Batch":
        updates = {}
        for field in fields(self):
            value = getattr(self, field.name)
            if torch.is_tensor(value):
                updates[field.name] = value.to(device)
        return replace(self, **updates)


def build_batch(rows: Sequence[Row], *, reward_mode: str = "campaign") -> Batch:
    """Pack rows into fixed-shape tensors; refuses batches spanning two splits."""
    _require(bool(rows), "batch", "cannot build an empty batch")
    _require(reward_mode in ("campaign", "battle"), "batch",
             f"reward_mode must be campaign or battle, got {reward_mode!r}")
    splits = {row.split for row in rows}
    _require(len(splits) == 1, "batch",
             f"batch mixes splits {sorted(splits)}; filter by split before batching")
    size = len(rows)
    obs = np.stack([row.decision.obs for row in rows]).astype(np.float32)
    next_obs = np.stack([row.next_obs for row in rows]).astype(np.float32)
    legal = np.zeros((size, ACTION_COUNT), dtype=np.bool_)
    next_legal = np.zeros((size, ACTION_COUNT), dtype=np.bool_)
    for index, row in enumerate(rows):
        legal[index, np.asarray(row.decision.legal, dtype=np.int64)] = True
        if row.next_legal:
            next_legal[index, np.asarray(row.next_legal, dtype=np.int64)] = True
    action = np.asarray([row.decision.action for row in rows], dtype=np.int64)
    phase = np.asarray([PHASE_IDS[row.decision.phase] for row in rows], dtype=np.int64)
    phase_group = np.asarray([PHASE_GROUP_IDS[row.decision.phase_group] for row in rows],
                             dtype=np.int64)
    battle_id = np.asarray([row.decision.battle_id for row in rows], dtype=np.int64)
    has_next = np.asarray([row.has_next for row in rows], dtype=np.bool_)
    next_valid = np.asarray([row.next_valid for row in rows], dtype=np.bool_)
    terminated = np.asarray([row.decision.terminated for row in rows], dtype=np.bool_)
    truncated = np.asarray([row.decision.truncated for row in rows], dtype=np.bool_)
    reward = np.asarray(
        [row.decision.campaign_reward if reward_mode == "campaign" else row.battle_reward
         for row in rows], dtype=np.float32)
    campaign_result = np.asarray([row.campaign_result_value for row in rows], dtype=np.int64)
    campaign_known = np.asarray([row.campaign_known for row in rows], dtype=np.bool_)
    future_clear = np.asarray([row.future_clear_value for row in rows], dtype=np.int64)
    future_known = np.asarray([row.future_known for row in rows], dtype=np.bool_)
    battle_result = np.asarray([row.battle_result_value for row in rows], dtype=np.int64)
    battle_known = np.asarray([row.battle_known for row in rows], dtype=np.bool_)
    decision_index = np.asarray([row.decision.index for row in rows], dtype=np.int64)

    lists = [row.decision.comparable for row in rows]
    width = max((len(items) for items in lists), default=0)
    width = max(width, 1)
    cand_actions = np.full((size, width), -1, dtype=np.int64)
    cand_scores = np.zeros((size, width), dtype=np.float32)
    cand_mask = np.zeros((size, width), dtype=np.bool_)
    cand_count = np.zeros(size, dtype=np.int64)
    for index, items in enumerate(lists):
        cand_count[index] = len(items)
        for position, candidate in enumerate(items):
            cand_actions[index, position] = candidate.action
            cand_scores[index, position] = candidate.score
            cand_mask[index, position] = True

    def tensor(array: np.ndarray) -> torch.Tensor:
        return torch.from_numpy(np.ascontiguousarray(array))

    return Batch(
        obs=tensor(obs), legal=tensor(legal), action=tensor(action), phase=tensor(phase),
        phase_group=tensor(phase_group), battle_id=tensor(battle_id),
        next_obs=tensor(next_obs), has_next=tensor(has_next), next_valid=tensor(next_valid),
        next_legal=tensor(next_legal), terminated=tensor(terminated),
        truncated=tensor(truncated), reward=tensor(reward),
        campaign_result=tensor(campaign_result), campaign_known=tensor(campaign_known),
        future_clear=tensor(future_clear), future_known=tensor(future_known),
        battle_result=tensor(battle_result), battle_known=tensor(battle_known),
        cand_actions=tensor(cand_actions), cand_scores=tensor(cand_scores),
        cand_mask=tensor(cand_mask), cand_count=tensor(cand_count),
        decision_index=tensor(decision_index),
        episode_ids=tuple(row.episode_id for row in rows),
        campaign_ids=tuple(row.campaign_id for row in rows),
        split=rows[0].split,
    )


class OfflineSplit:
    """Rows of one split, sharing the parent dataset identity."""

    def __init__(self, dataset: "OfflineDataset", name: str, rows: Sequence[Row]):
        self.dataset = dataset
        self.name = name
        self.rows = tuple(rows)

    @property
    def digest(self) -> str:
        return self.dataset.digest

    @property
    def contract_version(self) -> str:
        return CONTRACT

    def __len__(self) -> int:
        return len(self.rows)

    def stats(self) -> dict:
        return self.dataset.stats(self.rows)

    def iter_batches(self, *, batch_size: int = DEFAULT_BATCH_SIZE, seed: int = 17,
                     epoch: int = 0, shuffle: bool = True,
                     one_batch_per_campaign: bool = False,
                     reward_mode: str = "campaign") -> Iterator[Batch]:
        yield from iter_batches(self.rows, batch_size=batch_size, seed=seed, epoch=epoch,
                                shuffle=shuffle,
                                one_batch_per_campaign=one_batch_per_campaign,
                                reward_mode=reward_mode)


class OfflineDataset:
    def __init__(self, shards: Sequence[Path], shard_payloads: Sequence[bytes],
                 episodes: dict[str, Episode], branches: dict[str, Branch],
                 rows: Sequence[Row], manifests: Sequence[dict]):
        self.shards = tuple(shards)
        self.shard_payloads = tuple(shard_payloads)
        self.episodes = episodes
        self.branches = branches
        self.rows = tuple(rows)
        self.manifests = tuple(manifests)
        self.digest = _manifest_digest(self.shard_payloads)
        self.contract_version = CONTRACT

    def __len__(self) -> int:
        return len(self.rows)

    def split_rows(self, name: str) -> tuple[Row, ...]:
        _require(isinstance(name, str) and bool(name), "split", "split must be a string")
        return tuple(row for row in self.rows if row.split == name)

    def split(self, name: str) -> OfflineSplit:
        return OfflineSplit(self, name, self.split_rows(name))

    def iter_batches(self, *, split: str | None = None,
                     batch_size: int = DEFAULT_BATCH_SIZE, seed: int = 17,
                     epoch: int = 0, shuffle: bool = True,
                     one_batch_per_campaign: bool = False,
                     reward_mode: str = "campaign") -> Iterator[Batch]:
        rows = self.rows if split is None else self.split_rows(split)
        _require(bool(rows), "split", f"split {split!r} has no decision rows")
        yield from iter_batches(rows, batch_size=batch_size, seed=seed, epoch=epoch,
                                shuffle=shuffle,
                                one_batch_per_campaign=one_batch_per_campaign,
                                reward_mode=reward_mode)

    def stats(self, rows: Sequence[Row] | None = None) -> dict:
        rows = tuple(self.rows if rows is None else rows)
        splits: dict[str, dict] = {}
        phases = {phase: 0 for phase in PHASES}
        groups = {name: 0 for name in ("camp", "battle")}
        for row in rows:
            bucket = splits.setdefault(row.split, {"rows": 0, "campaigns": set()})
            bucket["rows"] += 1
            bucket["campaigns"].add(row.campaign_id)
            phases[row.phase] += 1
            groups[row.phase_group] += 1
        split_stats = {name: {"rows": value["rows"],
                              "campaigns": len(value["campaigns"])}
                       for name, value in sorted(splits.items())}
        return {
            "contract": CONTRACT,
            "abi": ABI,
            "shards": len(self.shards),
            "episodes": len(self.episodes),
            "branches": len(self.branches),
            "decisions": len(rows),
            "campaigns": len({row.campaign_id for row in rows}),
            "splits": split_stats,
            "phases": phases,
            "phase_groups": groups,
            "trainable_rows": sum(1 for row in rows if row.decision.trainable),
            "soft_rows": sum(1 for row in rows if row.decision.soft),
            "known_labels": {
                "campaign": sum(1 for row in rows if row.campaign_known),
                "future_clear": sum(1 for row in rows if row.future_known),
                "battle": sum(1 for row in rows if row.battle_known),
            },
        }

    def manifest_info(self) -> dict:
        shards = []
        for path, payload in zip(self.shards, self.shard_payloads):
            shards.append({"path": str(path), "bytes": len(payload),
                           "sha256": hashlib.sha256(payload).hexdigest()})
        return {
            "contract": CONTRACT,
            "abi": ABI,
            "digest": self.digest,
            "episodes": len(self.episodes),
            "decisions": len(self.rows),
            "shards": shards,
        }


def iter_batches(rows: Sequence[Row], *, batch_size: int = DEFAULT_BATCH_SIZE,
                 seed: int = 17, epoch: int = 0, shuffle: bool = True,
                 one_batch_per_campaign: bool = False,
                 reward_mode: str = "campaign") -> Iterator[Batch]:
    """Deterministic campaign-grouped epoch iteration.

    Rows are grouped by campaign and campaigns (not individual rows) are
    shuffled, so one campaign's rows stay together in a batch. When
    ``one_batch_per_campaign`` is set, every campaign contributes exactly one
    batch of at most ``batch_size`` sampled rows, which keeps campaigns with
    many branch rows from dominating an epoch.
    """
    _require(batch_size >= 1, "batches", "batch_size must be positive")
    _require(reward_mode in ("campaign", "battle"), "batches",
             f"reward_mode must be campaign or battle, got {reward_mode!r}")
    splits = {row.split for row in rows}
    _require(len(splits) == 1, "batches",
             f"cannot iterate rows from splits {sorted(splits)}; filter by split")
    groups: dict[str, list[Row]] = {}
    for row in rows:
        groups.setdefault(row.campaign_id, []).append(row)
    campaigns = sorted(groups)
    rng = np.random.default_rng(np.random.SeedSequence([seed & 0xFFFFFFFFFFFFFFFF,
                                                         epoch & 0xFFFFFFFFFFFFFFFF,
                                                         int(one_batch_per_campaign)]))
    if shuffle:
        rng.shuffle(campaigns)
    if one_batch_per_campaign:
        for campaign in campaigns:
            chunk = list(groups[campaign])
            if len(chunk) > batch_size:
                picks = rng.choice(len(chunk), size=batch_size, replace=False)
                chunk = [chunk[int(index)] for index in sorted(picks)]
            elif shuffle:
                rng.shuffle(chunk)
            yield build_batch(chunk, reward_mode=reward_mode)
        return
    ordered: list[Row] = []
    for campaign in campaigns:
        chunk = list(groups[campaign])
        if shuffle:
            rng.shuffle(chunk)
        ordered.extend(chunk)
    for start in range(0, len(ordered), batch_size):
        yield build_batch(ordered[start:start + batch_size], reward_mode=reward_mode)


def load_dataset(patterns: Iterable[str | os.PathLike], *, strict: bool = True) -> OfflineDataset:
    """Read and validate every shard matched by ``patterns``.

    ``strict`` also checks cross-record label consistency (episode result vs
    final row, ``future_clear`` arithmetic, per-battle result consistency).
    Structural checks (indices, links, legality, splits, leader start) always
    run.
    """
    paths = _expand(patterns)
    payloads: list[bytes] = []
    manifests: list[dict] = []
    episodes: dict[str, Episode] = {}
    raw_decisions: dict[str, list[Decision]] = {}
    branches: dict[str, Branch] = {}
    for shard_index, path in enumerate(paths):
        try:
            payload = path.read_bytes()
        except OSError as exc:
            raise ContractError(f"{path}: cannot read shard: {exc}") from exc
        try:
            text = payload.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise ContractError(f"{path}: shard is not valid UTF-8: {exc}") from exc
        payloads.append(payload)
        records: list[tuple[int, dict]] = []
        for line_number, line in enumerate(text.splitlines(), 1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ContractError(f"{path}:{line_number}: invalid JSON: {exc}") from exc
            _require(isinstance(record, dict), f"{path}:{line_number}",
                     "record must be a JSON object")
            records.append((line_number, record))
        _require(bool(records), str(path), "empty shard")
        line_number, manifest = records[0]
        _require(manifest.get("type") == "manifest", f"{path}:{line_number}",
                 "the first record must be a manifest (write *.tmp then rename)")
        shard_split, manifest = _check_manifest(manifest, f"{path}:{line_number}")
        manifests.append(manifest)
        for line_number, record in records[1:]:
            where = f"{path}:{line_number}"
            kind = record.get("type")
            if kind == "manifest":
                _error(where, "a shard may contain only its first manifest line")
            if kind == "episode":
                episode = _parse_episode(record, where, shard_split)
                _require(episode.episode_id not in episodes, where,
                         f"duplicate episode_id {episode.episode_id!r}")
                episodes[episode.episode_id] = episode
            elif kind == "decision":
                decision = _parse_decision(record, where, shard_split)
                decision.shard = str(path)
                raw_decisions.setdefault(decision.episode_id, []).append(decision)
            elif kind == "branch":
                branch = _parse_branch(record, where, shard_split)
                _require(branch.branch_id not in branches, where,
                         f"duplicate branch_id {branch.branch_id!r}")
                branches[branch.branch_id] = branch
            else:
                _error(where, f"unknown record type {kind!r}")
    _assemble(episodes, raw_decisions, list(branches.values()), strict=strict)
    rows: list[Row] = []
    for episode in sorted(episodes.values(), key=lambda value: value.episode_id):
        rows.extend(_build_rows(episode))
    return OfflineDataset(paths, payloads, episodes, branches, rows, manifests)


# ---------------------------------------------------------------------------
# soft labels


def soft_targets(cand_actions: torch.Tensor, cand_scores: torch.Tensor,
                 cand_mask: torch.Tensor, *, temperature: float = 1.0,
                 scale: str | float = "auto") -> tuple[torch.Tensor, torch.Tensor]:
    """Normalised teacher distribution over *compared* search candidates.

    Scores are centred per decision and divided by ``scale`` (population
    standard deviation by default) times ``temperature``. Only entries selected
    by ``cand_mask`` receive probability, so the result sums to one per row and
    is exactly zero outside the candidate list.
    """
    _require(temperature > 0, "soft labels", "temperature must be positive")
    mask = cand_mask.bool()
    scores = cand_scores.float()
    size = scores.shape[0]
    counts = mask.sum(dim=1).float()
    safe_counts = counts.clamp_min(1.0)
    mean = (scores * mask).sum(dim=1, keepdim=True) / safe_counts.unsqueeze(1)
    centered = (scores - mean) * mask
    if scale == "auto":
        variance = (centered.square() * mask).sum(dim=1, keepdim=True) / safe_counts.unsqueeze(1)
        row_scale = variance.sqrt().squeeze(1)
        row_scale = torch.where(row_scale < 1e-6, torch.ones_like(row_scale), row_scale)
    else:
        row_scale = torch.full((size,), float(scale), dtype=scores.dtype,
                               device=scores.device)
        _require(bool(torch.all(row_scale > 0)), "soft labels", "scale must be positive")
    logits = centered / (row_scale[:, None] * float(temperature))
    logits = logits.masked_fill(~mask, -torch.inf)
    empty = counts == 0
    logits = torch.where(empty[:, None], torch.zeros_like(logits), logits)
    probabilities = torch.softmax(logits, dim=1)
    probabilities = torch.where(empty[:, None], torch.zeros_like(probabilities),
                                probabilities)
    # A single candidate row has logits 0 -> softmax 1, which is the intent.
    return probabilities, row_scale


def soft_row_mask(cand_mask: torch.Tensor) -> torch.Tensor:
    """Rows with at least two comparable candidates carry soft-label supervision."""
    return cand_mask.bool().sum(dim=1) >= 2
