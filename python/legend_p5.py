#!/usr/bin/env python3
"""Legend P5 teacher collection, student-state labelling and matched BC."""

from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import time

import numpy as np
import torch
import torch.nn.functional as F

from astrals import Batch, Status
from eval_legend_model import BATTLE, CAMP, DEFEAT, DRAFT, VICTORY, cleared, evaluate_campaigns, wilson
from fast_entity_v2 import FastSupervisedRunner, fast_gpu_enabled, get_eval_runner
from legend_cohort import COHORT, EPISODES, SEED_BASE, cohort_seeds, valid_eval_count
from train_offline import (
    ACTION_COUNT, OBS_FIELDS, checkpoint_model, load_checkpoint, save_checkpoint, selection_key,
)

DOCS = Path(__file__).resolve().parents[1] / "docs/offline-training"
STUDENT = Path(".local/models/legend-ppo-gpu-campaign.pt")
TEACHER = Path(".local/models/legend-ppo-gpu-battle-campaign.pt")
PROFILES = {"demo": 13_000_000_000_000, "opd": 14_000_000_000_000}
FORMAT = "legend-p5-v1"
DEMO, CORRECTION, REGULAR = 1, 2, 3
ACTIONS_PER_BATTLE = 128
DECISIONS_PER_CAMPAIGN = 512
TEACHER_SETTINGS = {"ASTRA_TEACHER_CONFIG": "deep4", "ASTRA_TEACHER_FALLBACK": "64",
                    "ASTRA_TEACHER_FALLBACK_POLICY": "tactical"}


def emit(event, **fields):
    print(json.dumps(dict(event=event, **fields)), flush=True)


def digest(path):
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def mix_seed(seed, salt):
    mask = (1 << 64) - 1
    value = (seed + salt + 0x9E3779B97F4A7C15) & mask
    value = ((value ^ (value >> 30)) * 0xBF58476D1CE4E5B9) & mask
    value = ((value ^ (value >> 27)) * 0x94D049BB133111EB) & mask
    return value ^ (value >> 31)


def seed_registry():
    paths = [DOCS / "preregistration.json", DOCS / "teacher-v2-preregistration.json"]
    splits = {}
    for path in paths:
        for split, value in json.loads(path.read_text())["splits"].items():
            splits.setdefault(split, []).extend(entry["campaign_seed"] for entry in value["entries"])
    return splits


def protected_seeds():
    reserved = set(cohort_seeds())
    for registered in seed_registry().values():
        reserved.update(registered)
    return reserved


def battle_id(obs):
    return 3 * int(obs[1]) + int(obs[2]) if obs[0] == BATTLE else -1


def step_outcome(obs, result, decisions, battle_actions):
    if result[1]:
        if (int(obs[0]), int(result[0])) == (VICTORY, 1):
            return "victory"
        if (int(obs[0]), int(result[0])) == (DEFEAT, -1):
            return "defeat"
        raise ValueError("invalid terminal result")
    if (result[2] or decisions >= DECISIONS_PER_CAMPAIGN
            or (obs[0] == BATTLE and battle_actions >= ACTIONS_PER_BATTLE)):
        return "truncated"
    return None


class Recorder:
    def __init__(self, mode, *, opd_scope="all"):
        self.mode = mode
        self.opd_scope = opd_scope
        self.traces = {}
        self.counts = Counter()
        self.branches = []
        self.audited = set()

    def __call__(self, env, seeds, active, decisions, battle_actions, obs, legal, actions):
        queries = np.zeros_like(active)
        query_details = {}
        for slot in np.flatnonzero(active):
            seed = int(seeds[slot])
            trace = self.traces.setdefault(seed, [])
            idx = int(decisions[slot])
            if idx != len(trace):
                raise ValueError("non-contiguous episode trace")
            executed = int(actions[slot])
            obs_row = obs[slot].copy()
            legal_row = np.packbits(legal[slot], bitorder="little")
            target, kind = (executed, DEMO) if self.mode == "demo" else (-1, 0)
            trace.append((obs_row, legal_row, executed, target, kind))
            if self.mode != "opd" or obs_row[0] != BATTLE or legal[slot].sum() < 2:
                continue
            encounter = battle_id(obs_row)
            ordinal = int(battle_actions[slot])
            # Reserve a random phase of each three-action window for ordinary roots.
            regular = ordinal % 3 == mix_seed(seed, encounter) % 3
            kind = REGULAR if regular else CORRECTION
            budget = 3 if regular else 9
            scope_key = (seed, encounter) if self.opd_scope == "all" else (seed,)
            count_key = (*scope_key, kind)
            correction_allowed = ordinal >= 2 and (self.opd_scope == "all" or encounter == 0)
            if (not regular and not correction_allowed) or self.counts[count_key] >= budget:
                continue
            self.counts[count_key] += 1
            queries[slot] = True
            query_details[slot] = (kind, scope_key)

        if not queries.any():
            return
        recommendations = env.teacher_actions(queries, decisions, battle_actions)
        audit_slots, audit_first, audit_second, audit_seeds, audit_max_steps = [], [], [], [], []
        audit_meta = []
        for slot, (kind, scope_key) in query_details.items():
            seed = int(seeds[slot])
            idx = int(decisions[slot])
            obs_row, legal_row, executed, _, _ = self.traces[seed][idx]
            proposed = int(recommendations[slot])
            if not 0 <= proposed < ACTION_COUNT or not legal[slot, proposed]:
                raise ValueError("teacher returned an invalid label")
            self.traces[seed][idx] = (obs_row, legal_row, executed, proposed, kind)
            # Audit one disagreement per scope in roughly one in eight campaigns.
            if (proposed == executed or scope_key in self.audited
                    or (seed - PROFILES["opd"]) % 8 != 0):
                continue
            self.audited.add(scope_key)
            max_steps = min(ACTIONS_PER_BATTLE - int(battle_actions[slot]),
                            DECISIONS_PER_CAMPAIGN - idx)
            for repeat in range(8):
                sample_seed = mix_seed(mix_seed(seed, idx), repeat + 0xA1032)
                audit_slots.append(int(slot))
                audit_first.append(executed)
                audit_second.append(proposed)
                audit_seeds.append(sample_seed)
                audit_max_steps.append(max_steps)
                audit_meta.append((seed, idx, sample_seed, executed, proposed))
        if audit_slots:
            pairs = env.paired_battle_rollouts_batch(
                audit_slots, audit_first, audit_second, audit_seeds, audit_max_steps
            )
            for (seed, idx, sample_seed, executed, proposed), pair in zip(audit_meta, pairs):
                self.branches.append(dict(seed=seed, index=idx, sample_seed=sample_seed,
                                          actions=[executed, proposed], results=pair.tolist()))

    def arrays(self, rows):
        trace = [item for row in rows for item in self.traces[row["seed"]]]
        obs, legal, actual, target, kind = map(np.asarray, zip(*trace))
        return dict(obs=obs, legal=legal, actual=actual.astype(np.int16),
                    target=target.astype(np.int16), kind=kind.astype(np.uint8))


def opd_battle_counts(rows, arrays, branches):
    obs, kind = arrays["obs"], arrays["kind"]
    encounters = 3 * obs[:, 1] + obs[:, 2] + 1
    is_battle = obs[:, 0] == BATTLE
    correction = kind == CORRECTION
    disagreement = arrays["actual"] != arrays["target"]
    offsets = {}
    offset = 0
    for row in rows:
        offsets[row["seed"]] = offset
        offset += row["decisions"]
    branch_counts = Counter(int(encounters[offsets[b["seed"]] + b["index"]]) for b in branches)
    counts = {}
    for encounter in range(1, 13):
        stage = is_battle & (encounters == encounter)
        counts[str(encounter)] = dict(
            battle_rows=int(stage.sum()), correction_queries=int((stage & correction).sum()),
            correction_labels=int((stage & correction & disagreement).sum()),
            regular_labels=int((stage & (kind == REGULAR)).sum()), branch_pairs=branch_counts[encounter],
        )
    return counts


def write_shard(path, metadata, arrays):
    temporary = path.with_suffix(".tmp")
    with temporary.open("wb") as sink:
        np.savez(sink, metadata=json.dumps(metadata), **arrays)
    temporary.replace(path)


def read_shard(path):
    with np.load(path, allow_pickle=False) as source:
        metadata = json.loads(source["metadata"].item())
        arrays = {key: source[key] for key in ("obs", "legal", "actual", "target", "kind")}
    size = len(arrays["obs"])
    packed_size = (ACTION_COUNT + 7) // 8
    if (metadata["format"] != FORMAT or arrays["obs"].shape != (size, OBS_FIELDS)
            or arrays["legal"].shape != (size, packed_size)
            or arrays["obs"].dtype != np.int16 or arrays["legal"].dtype != np.uint8
            or any(arrays[key].shape != (size,) for key in ("actual", "target", "kind"))
            or sum(row["decisions"] for row in metadata["rows"]) != size):
        raise ValueError(f"invalid P5 shard {path}")
    for key in ("actual", "target"):
        actions = arrays[key]
        use = np.arange(size) if key == "actual" else np.flatnonzero(actions != -1)
        ids = actions[use]
        if ((ids < 0) | (ids >= ACTION_COUNT)).any():
            raise ValueError(f"invalid action in {path}")
        if not ((arrays["legal"][use, ids // 8] >> (ids % 8)) & 1).all():
            raise ValueError(f"illegal recorded action in {path}")
    return metadata, arrays


def _collect_demo_fast(model, pending_shards, settings, args):
    """Collect teacher-v2 demo shards using battle-level Rust parallelism & zero shard drain tails."""
    all_seeds = [seed for _, selected, _ in pending_shards for seed in selected]
    if not all_seeds:
        return
    slots = min(args.slots, len(all_seeds))
    seed_buffer = np.array(all_seeds[:slots], dtype=np.uint64)
    next_episode = slots
    active = np.ones(slots, dtype=bool)
    decisions = np.zeros(slots, dtype=np.uint32)
    battle_actions = np.zeros(slots, dtype=np.uint32)

    packed_w = (ACTION_COUNT + 7) // 8
    obs_buf = np.empty((slots, ACTIONS_PER_BATTLE, OBS_FIELDS), dtype=np.int16)
    leg_buf = np.empty((slots, ACTIONS_PER_BATTLE, packed_w), dtype=np.uint8)
    act_buf = np.empty((slots, ACTIONS_PER_BATTLE), dtype=np.int16)
    steps_buf = np.empty((slots,), dtype=np.uint32)
    res_buf = np.empty((slots, 4), dtype=np.int8)

    traces_obs = {}
    traces_leg = {}
    traces_act = {}
    finished = {}
    shard_cursor = 0
    prev_expansions = 0
    shard_start_time = time.monotonic()

    model.eval()
    runner = get_eval_runner(model, slots, args.device)

    def flush_ready_shards(env):
        nonlocal shard_cursor, prev_expansions, shard_start_time
        emitted = []
        while shard_cursor < len(pending_shards):
            _, selected, path = pending_shards[shard_cursor]
            if not all(s in finished for s in selected):
                break
            rows = [finished.pop(s) for s in selected]
            for row in rows:
                row["team_seed"] = mix_seed(row["seed"], 0x243F6A8885A308D3)
                row["search_seed"] = mix_seed(row["seed"], 0x13198A2E03707344)
            obs_chunks, leg_chunks, act_chunks = [], [], []
            for row in rows:
                s = row["seed"]
                obs_chunks.extend(traces_obs.pop(s))
                leg_chunks.extend(traces_leg.pop(s))
                act_chunks.extend(traces_act.pop(s))
            obs_arr = np.concatenate(obs_chunks, axis=0)
            leg_arr = np.concatenate(leg_chunks, axis=0)
            act_arr = np.concatenate(act_chunks, axis=0).astype(np.int16, copy=False)
            n_rows = len(act_arr)
            arrays = dict(
                obs=obs_arr,
                legal=leg_arr,
                actual=act_arr,
                target=act_arr.copy(),
                kind=np.full(n_rows, DEMO, dtype=np.uint8),
            )
            wins = sum(r["result"] == "victory" for r in rows)
            exp_now = env.teacher_expansions()
            shard_exp = exp_now - prev_expansions
            prev_expansions = exp_now
            now = time.monotonic()
            summary = {
                "mode": "teacher-battle",
                "episodes": len(rows),
                "wins": wins,
                "win_rate": wins / len(rows),
                "wilson_95": wilson(wins, len(rows)),
                "first_battle_wins": sum(r["cleared"] >= 1 for r in rows),
                "truncated": sum(r["truncated"] for r in rows),
                "total_cleared": sum(r["cleared"] for r in rows),
                "cleared_histogram": dict(sorted(Counter(r["cleared"] for r in rows).items())),
                "decisions": sum(r["decisions"] for r in rows),
                "search_expansions": shard_exp,
                "seconds": now - shard_start_time,
                "greedy": True,
                "correction_queries": 0,
                "correction_labels": 0,
                "regular_labels": 0,
                "branch_pairs": 0,
            }
            shard_start_time = now
            meta = dict(format=FORMAT, settings=settings, rows=rows, summary=summary, branches=[])
            write_shard(path, meta, arrays)
            emitted.append((path, meta))
            shard_cursor += 1
        return emitted

    with Batch(seed_buffer, workers=args.workers, scenario="legend-full-random") as env:
        obs, mask = env.observe()
        while active.any():
            # 1) First drain ALL outside-battle slots (CAMP / DRAFT) on GPU until every
            #    active slot is in BATTLE (takes ~1ms total so all CPU threads launch together).
            while True:
                phases = obs[:, 0]
                battle = phases == BATTLE
                battle_actions[~battle] = 0
                outside = active & ~battle
                if not outside.any():
                    break
                live_phase = (phases == BATTLE) | (phases == CAMP) | (phases == DRAFT)
                if np.any(outside & (~mask.any(axis=1) | ~live_phase)):
                    raise RuntimeError("active campaign has no legal decision")
                actions = np.full(slots, -1, dtype=np.int32)
                if runner is not None:
                    if outside.all():
                        actions[:] = runner.greedy_actions(obs, mask)
                    else:
                        actions[outside] = runner.greedy_actions(obs[outside], mask[outside])
                else:
                    obs_t = torch.as_tensor(obs[outside], dtype=torch.long, device=args.device)
                    legal_t = torch.as_tensor(mask[outside], dtype=torch.bool, device=args.device)
                    with torch.inference_mode():
                        output = model(obs_t, legal_t)
                        logits = output.logits if hasattr(output, "logits") else output["logits"]
                        scores = logits.masked_fill(~legal_t, -torch.inf)
                        if not torch.isfinite(scores[legal_t]).all():
                            raise RuntimeError("nonfinite policy score for a legal action")
                        actions[outside] = scores.argmax(dim=1).cpu().numpy()

                out_slots = np.flatnonzero(outside)
                packed_step = np.packbits(mask[out_slots], axis=1, bitorder="little")
                for pos, slot in enumerate(out_slots):
                    seed = int(seed_buffer[slot])
                    traces_obs.setdefault(seed, []).append(obs[slot : slot + 1].copy())
                    traces_leg.setdefault(seed, []).append(packed_step[pos : pos + 1].copy())
                    traces_act.setdefault(seed, []).append(np.array([actions[slot]], dtype=np.int16))

                decisions[outside] += 1
                obs, mask, result = env.step(actions)
                if (np.any(result[outside, 3] != Status.OK)
                        or np.any(result[~outside, 3] != Status.SKIPPED)):
                    raise RuntimeError("native evaluation returned an unexpected slot status")
                refill = np.zeros(slots, dtype=bool)
                for slot in out_slots:
                    outcome = step_outcome(obs[slot], result[slot], int(decisions[slot]), int(battle_actions[slot]))
                    if outcome is not None:
                        seed = int(seed_buffer[slot])
                        finished[seed] = dict(
                            seed=seed, result=outcome, cleared=cleared(obs[slot]),
                            decisions=int(decisions[slot]), truncated=outcome == "truncated",
                        )
                        if next_episode == len(all_seeds):
                            active[slot] = False
                        else:
                            seed_buffer[slot] = all_seeds[next_episode]
                            next_episode += 1
                            decisions[slot] = battle_actions[slot] = 0
                            refill[slot] = True
                if refill.any():
                    obs, mask = env.reset(seed_buffer, where=refill)
                for item in flush_ready_shards(env):
                    yield item

            if not active.any():
                break

            # 2) Every active slot is now in BATTLE: run one balanced parallel wave in Rust.
            in_battle = active & (obs[:, 0] == BATTLE)
            if in_battle.any():
                obs, mask = env.advance_teacher_battles(
                    in_battle, decisions, battle_actions,
                    DECISIONS_PER_CAMPAIGN, ACTIONS_PER_BATTLE,
                    obs_buf, leg_buf, act_buf, steps_buf, res_buf,
                )
                refill = np.zeros(slots, dtype=bool)
                for slot in np.flatnonzero(in_battle):
                    k = int(steps_buf[slot])
                    seed = int(seed_buffer[slot])
                    if k > 0:
                        traces_obs.setdefault(seed, []).append(obs_buf[slot, :k].copy())
                        traces_leg.setdefault(seed, []).append(leg_buf[slot, :k].copy())
                        traces_act.setdefault(seed, []).append(act_buf[slot, :k].copy())
                    outcome = step_outcome(obs[slot], res_buf[slot], int(decisions[slot]), int(battle_actions[slot]))
                    if outcome is not None:
                        finished[seed] = dict(
                            seed=seed, result=outcome, cleared=cleared(obs[slot]),
                            decisions=int(decisions[slot]), truncated=outcome == "truncated",
                        )
                        if next_episode == len(all_seeds):
                            active[slot] = False
                        else:
                            seed_buffer[slot] = all_seeds[next_episode]
                            next_episode += 1
                            decisions[slot] = battle_actions[slot] = 0
                            refill[slot] = True
                if refill.any():
                    obs, mask = env.reset(seed_buffer, where=refill)
                for item in flush_ready_shards(env):
                    yield item


def collect(args):
    seeds = range(PROFILES[args.mode], PROFILES[args.mode] + args.episodes)
    if any(seed in seeds for seed in protected_seeds()):
        raise ValueError("training and registered seed lists overlap")
    os.environ.update(TEACHER_SETTINGS)
    checkpoint = args.teacher if args.mode == "demo" else args.student
    model = checkpoint_model(load_checkpoint(checkpoint)).to(args.device)
    args.out.mkdir(parents=True, exist_ok=True)
    settings = dict(mode=args.mode, checkpoint_sha256=digest(checkpoint), device=args.device,
                    slots=args.slots, workers=args.workers, threads=args.threads,
                    max_decisions=DECISIONS_PER_CAMPAIGN, max_battle_actions=ACTIONS_PER_BATTLE,
                    search=TEACHER_SETTINGS)
    if args.mode == "opd" and args.opd_scope == "all":
        settings["opd_scope"] = "all"
    totals = Counter()
    pending_shards = []
    for start in range(0, len(seeds), args.shard_size):
        selected = list(seeds[start:start + args.shard_size])
        path = args.out / f"{args.mode}-{start:06}.npz"
        if path.exists():
            meta, _ = read_shard(path)
            if meta["settings"] != settings or [row["seed"] for row in meta["rows"]] != selected:
                raise ValueError(f"existing shard differs from requested run: {path}")
            totals.update({key: meta["summary"][key] for key in (
                "episodes", "wins", "decisions", "correction_queries", "correction_labels",
                "regular_labels", "branch_pairs", "search_expansions")})
            emit("collect", shard=str(path), **dict(totals))
        else:
            pending_shards.append((start, selected, path))

    if pending_shards and args.mode == "demo":
        for path, meta in _collect_demo_fast(model, pending_shards, settings, args):
            totals.update({key: meta["summary"][key] for key in (
                "episodes", "wins", "decisions", "correction_queries", "correction_labels",
                "regular_labels", "branch_pairs", "search_expansions")})
            emit("collect", shard=str(path), **dict(totals))
    elif pending_shards:
        # Stream all pending OPD shards through one continuous batch to eliminate per-shard drain tails.
        all_opd_seeds = [seed for _, selected, _ in pending_shards for seed in selected]
        recorder = Recorder(args.mode, opd_scope=args.opd_scope)
        summary_all, all_rows = evaluate_campaigns(
            model, all_opd_seeds, mode="model",
            batch_size=args.slots, workers=args.workers, device=args.device,
            on_decision=recorder,
        )
        rows_by_seed = {row["seed"]: row for row in all_rows}
        branches_by_seed = {}
        for br in recorder.branches:
            branches_by_seed.setdefault(br["seed"], []).append(br)
        n_shards = len(pending_shards)
        per_shard_sec = summary_all["seconds"] / max(n_shards, 1)
        per_shard_exp = summary_all["search_expansions"] // max(n_shards, 1)
        exp_rem = summary_all["search_expansions"] - per_shard_exp * n_shards
        for idx_s, (_, selected, path) in enumerate(pending_shards):
            rows = [rows_by_seed[s] for s in selected]
            for row in rows:
                row["team_seed"] = mix_seed(row["seed"], 0x243F6A8885A308D3)
                row["search_seed"] = mix_seed(row["seed"], 0x13198A2E03707344)
            arrays = recorder.arrays(rows)
            shard_branches = [b for s in selected for b in branches_by_seed.get(s, ())]
            wins = sum(r["result"] == "victory" for r in rows)
            correction = arrays["kind"] == CORRECTION
            summary = {
                "mode": "model",
                "episodes": len(rows),
                "wins": wins,
                "win_rate": wins / len(rows),
                "wilson_95": wilson(wins, len(rows)),
                "first_battle_wins": sum(r["cleared"] >= 1 for r in rows),
                "truncated": sum(r["truncated"] for r in rows),
                "total_cleared": sum(r["cleared"] for r in rows),
                "cleared_histogram": dict(sorted(Counter(r["cleared"] for r in rows).items())),
                "decisions": sum(r["decisions"] for r in rows),
                "search_expansions": per_shard_exp + (exp_rem if idx_s == 0 else 0),
                "seconds": per_shard_sec,
                "greedy": True,
                "correction_queries": int(correction.sum()),
                "correction_labels": int((correction & (arrays["actual"] != arrays["target"])).sum()),
                "regular_labels": int((arrays["kind"] == REGULAR).sum()),
                "branch_pairs": len(shard_branches),
                "opd_by_battle": opd_battle_counts(rows, arrays, shard_branches),
            }
            meta = dict(format=FORMAT, settings=settings, rows=rows, summary=summary,
                        branches=shard_branches)
            write_shard(path, meta, arrays)
            totals.update({key: meta["summary"][key] for key in (
                "episodes", "wins", "decisions", "correction_queries", "correction_labels",
                "regular_labels", "branch_pairs", "search_expansions")})
            emit("collect", shard=str(path), **dict(totals))

    unexpected = set(args.out.glob("*.npz")) - {
        args.out / f"{args.mode}-{start:06}.npz" for start in range(0, len(seeds), args.shard_size)
    }
    if unexpected:
        raise ValueError(f"unexpected shards in {args.out}")


def replay(path, workers):
    metadata, arrays = read_shard(path)
    rows = metadata["rows"]
    lengths = np.array([row["decisions"] for row in rows])
    offsets = np.r_[0, np.cumsum(lengths)[:-1]]
    battle_counts = np.zeros(len(rows), dtype=int)
    with Batch([row["seed"] for row in rows], workers=workers, scenario="legend-full-random") as env:
        obs, legal = env.observe()
        for step in range(int(lengths.max())):
            active = step < lengths
            idx = offsets[active] + step
            if (not np.array_equal(obs[active], arrays["obs"][idx])
                    or not np.array_equal(np.packbits(legal[active], axis=1, bitorder="little"),
                                          arrays["legal"][idx])):
                raise ValueError(f"replay drift in {path} at step {step}")
            battle_counts[obs[:, 0] != BATTLE] = 0
            battle_counts[active & (obs[:, 0] == BATTLE)] += 1
            actions = np.full(len(rows), -1, dtype=np.int32)
            actions[active] = arrays["actual"][idx]
            obs, legal, result = env.step(actions)
            for slot in np.flatnonzero(active):
                row = rows[slot]
                outcome = step_outcome(obs[slot], result[slot], step + 1, battle_counts[slot])
                last = step + 1 == lengths[slot]
                if (result[slot, 3] != Status.OK or (outcome is not None) != last
                        or (last and (outcome != row["result"] or cleared(obs[slot]) != row["cleared"]))):
                    raise ValueError(f"replay terminal drift at seed {row['seed']}, step {step}")
    emit("replay", shard=str(path), episodes=len(rows), decisions=int(lengths.sum()))
    return metadata


def check(args):
    sources = sorted(args.data.glob("*.npz"))
    if not sources:
        raise ValueError(f"no shards under {args.data}")
    for path in sources[:args.shards]:
        meta = replay(path, args.workers)
        if args.teacher_parity:
            if meta["settings"]["mode"] != "demo":
                raise ValueError("teacher parity requires demonstration shards")
            os.environ.update(TEACHER_SETTINGS)
            model = checkpoint_model(load_checkpoint(args.teacher)).to(args.device)
            _, arrays = read_shard(path)
            offsets = {}
            lengths = {}
            offset = 0
            for row in meta["rows"]:
                offsets[row["seed"]] = offset
                lengths[row["seed"]] = row["decisions"]
                offset += row["decisions"]

            def verify_actions(_env, seeds, active, decisions, _counts, _obs, _legal, actions):
                for slot in np.flatnonzero(active):
                    seed = int(seeds[slot])
                    index = int(decisions[slot])
                    if index >= lengths[seed] or actions[slot] != arrays["actual"][offsets[seed] + index]:
                        raise ValueError(f"teacher action drift at seed {seed}, step {index}")

            summary, observed = evaluate_campaigns(
                model, [row["seed"] for row in meta["rows"]], mode="teacher-battle",
                batch_size=args.slots, workers=args.workers, device=args.device,
                on_decision=verify_actions,
            )
            fields = ("seed", "result", "cleared", "decisions", "truncated")
            for expected, actual in zip(meta["rows"], observed, strict=True):
                if any(expected[key] != actual[key] for key in fields):
                    raise ValueError(f"teacher evaluation drift for seed {expected['seed']}")
            emit("teacher_parity", shard=str(path), episodes=summary["episodes"], wins=summary["wins"])


def load_training_data(directory, mode):
    paths = sorted(directory.glob(f"{mode}-*.npz"))
    if not paths:
        raise ValueError(f"no {mode} shards under {directory}")
    pieces = []
    seeds = set()
    protected = protected_seeds()
    settings = None
    fingerprints = []
    collection = Counter()
    for path in paths:
        meta, arrays = read_shard(path)
        if settings is None:
            settings = meta["settings"]
        shard_seeds = [row["seed"] for row in meta["rows"]]
        if (meta["settings"] != settings or settings["mode"] != mode
                or any(type(s) is not int or not 0 <= s < 2**64 for s in shard_seeds)
                or len(set(shard_seeds)) != len(shard_seeds)
                or seeds.intersection(shard_seeds) or protected.intersection(shard_seeds)):
            raise ValueError(f"inconsistent shard {path}")
        if mode == "demo":
            if not ((arrays["kind"] == DEMO) & (arrays["actual"] == arrays["target"])).all():
                raise ValueError(f"invalid teacher demonstration {path}")
        else:
            labelled = arrays["kind"] != 0
            if (not np.isin(arrays["kind"], (0, CORRECTION, REGULAR)).all()
                    or not np.array_equal(labelled, arrays["target"] >= 0)
                    or np.any(labelled & (arrays["obs"][:, 0] != BATTLE))):
                raise ValueError(f"invalid OPD labels {path}")
            keep = (arrays["kind"] == REGULAR) | (
                (arrays["kind"] == CORRECTION) & (arrays["actual"] != arrays["target"]))
            arrays = {key: value[keep] for key, value in arrays.items()}
        seeds.update(shard_seeds)
        collection.update({key: meta["summary"][key] for key in (
            "episodes", "decisions", "wins", "truncated", "search_expansions", "seconds",
            "correction_queries", "correction_labels", "regular_labels", "branch_pairs")})
        for branch in meta["branches"]:
            (actual, actual_steps), (proposed, proposed_steps) = branch["results"]
            key = ("branch_unresolved" if actual == 0 or proposed == 0 else
                   "branch_teacher_better" if proposed > actual else
                   "branch_student_better" if proposed < actual else "branch_tied")
            collection[key] += 1
            collection["branch_steps"] += actual_steps + proposed_steps
        pieces.append(arrays)
        fingerprints.append(dict(path=str(path), sha256=digest(path)))
    merged = {key: np.concatenate([piece[key] for piece in pieces]) for key in pieces[0]}
    if not np.isin(merged["obs"][:, 0], (DRAFT, CAMP, BATTLE)).all():
        raise ValueError(f"unexpected phase in {directory}")
    return merged, seeds, fingerprints, settings, dict(collection)


def select_opd_rows(opd, correction_limit, regular_limit, rng):
    candidates = rng.permutation(len(opd["obs"]))
    selected = np.concatenate([
        candidates[opd["kind"][candidates] == CORRECTION][:correction_limit],
        candidates[opd["kind"][candidates] == REGULAR][:regular_limit],
    ])
    rng.shuffle(selected)
    return selected


def matched_rows(demo, opd, count, correction_limit, regular_limit, rng):
    if count > len(demo["obs"]):
        raise ValueError("supervision budget exceeds the available teacher demonstrations")
    selected = select_opd_rows(opd, correction_limit, regular_limit, rng)
    # Reserve matchable controls so a uniform sample cannot exhaust the first-battle quota.
    obs = demo["obs"]
    demo_battle = 3 * obs[:, 1] + obs[:, 2]
    label_obs = opd["obs"][selected]
    label_battle = 3 * label_obs[:, 1] + label_obs[:, 2]
    packed = demo["legal"]
    trainable = (((packed & (packed - np.uint8(1))) != 0).any(axis=1)
                 | ((packed != 0).sum(axis=1) > 1))
    matched_demo, matched_opd = [], []
    remaining = count
    for encounter in range(12):
        controls = np.flatnonzero((obs[:, 0] == BATTLE) & trainable & (demo_battle == encounter))
        labels = selected[label_battle == encounter]
        size = min(len(controls), len(labels), remaining)
        if size:
            matched_demo.extend(rng.choice(controls, size, replace=False))
            matched_opd.extend(labels[:size])
            remaining -= size
    available = np.ones(len(obs), dtype=bool)
    available[np.asarray(matched_demo, dtype=int)] = False
    rest = rng.choice(np.flatnonzero(available), remaining, replace=False)
    control = np.concatenate([np.asarray(matched_demo, dtype=int), rest])
    source_indices = control.copy()
    use_opd = np.arange(count) < len(matched_opd)
    source_indices[use_opd] = matched_opd
    if not use_opd.any():
        raise ValueError("no OPD labels matched the demonstration encounter distribution")
    return control, source_indices, use_opd


def supervised_epoch(policy, optimizer, primary, indices, args, group, *, opd=None, use_opd=None):
    order = np.random.default_rng(args.seed).permutation(len(indices))
    if fast_gpu_enabled(policy, args.device):
        if opd is None:
            if (len(indices) == len(primary["obs"])
                    and np.array_equal(indices, np.arange(len(indices), dtype=indices.dtype))):
                obs_arr = primary["obs"]
                leg_arr = primary["legal"]
                tgt_arr = primary["target"]
            else:
                obs_arr = primary["obs"][indices]
                leg_arr = primary["legal"][indices]
                tgt_arr = primary["target"][indices]
        else:
            obs_arr = np.empty((len(indices), *primary["obs"].shape[1:]), dtype=primary["obs"].dtype)
            leg_arr = np.empty((len(indices), *primary["legal"].shape[1:]), dtype=primary["legal"].dtype)
            tgt_arr = np.empty((len(indices),), dtype=primary["target"].dtype)
            obs_arr[~use_opd] = primary["obs"][indices[~use_opd]]
            obs_arr[use_opd] = opd["obs"][indices[use_opd]]
            leg_arr[~use_opd] = primary["legal"][indices[~use_opd]]
            leg_arr[use_opd] = opd["legal"][indices[use_opd]]
            tgt_arr[~use_opd] = primary["target"][indices[~use_opd]]
            tgt_arr[use_opd] = opd["target"][indices[use_opd]]
        runner = FastSupervisedRunner(policy, optimizer, args.minibatch, args.device)
        return runner.run_epoch(
            obs_arr,
            leg_arr,
            tgt_arr,
            order,
            log_every=args.log_every,
            log_fn=lambda **kw: emit("train_progress", group=group, **kw),
        )

    policy.train()
    start = time.monotonic()
    steps = active_rows = correct = 0
    loss_sum = 0.0
    for off in range(0, len(order), args.minibatch):
        positions = order[off:off + args.minibatch]
        ids = indices[positions]
        rows = {key: primary[key][ids].copy() for key in ("obs", "legal", "target")} if opd is None else {}
        if opd is not None:
            replacement = use_opd[positions]
            for key in ("obs", "legal", "target"):
                arr = np.empty((len(ids), *primary[key].shape[1:]), dtype=primary[key].dtype)
                arr[~replacement] = primary[key][ids[~replacement]]
                arr[replacement] = opd[key][ids[replacement]]
                rows[key] = arr
        legal_np = np.unpackbits(rows["legal"], axis=1, count=ACTION_COUNT,
                                 bitorder="little").astype(bool)
        choices = legal_np.sum(axis=1) > 1
        active_rows += int(choices.sum())
        obs = torch.as_tensor(rows["obs"], dtype=torch.long, device=args.device)
        legal = torch.as_tensor(legal_np, dtype=torch.bool, device=args.device)
        target = torch.as_tensor(rows["target"], dtype=torch.long, device=args.device)
        logits = policy(obs, legal).logits.masked_fill(~legal, -torch.inf)
        per_row = F.cross_entropy(logits, target, reduction="none")
        battle = rows["obs"][:, 0] == BATTLE
        groups = [torch.as_tensor(group_mask, device=args.device) for group_mask in
                  (battle & choices, ~battle & choices) if group_mask.any()]
        if groups:
            loss = torch.stack([per_row[mask].mean() for mask in groups]).mean()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0, error_if_nonfinite=True)
            optimizer.step()
            steps += 1
            loss_sum += float(loss.detach())
            correct += int(((logits.argmax(dim=-1) == target)
                            & torch.as_tensor(choices, device=args.device)).sum())
        if steps and (off // args.minibatch + 1) % args.log_every == 0:
            emit("train_progress", group=group, rows_seen=off + len(ids), total_rows=len(indices),
                 optimizer_steps=steps, loss=loss_sum / steps, seconds=time.monotonic() - start)
    if not active_rows:
        raise ValueError("no trainable rows in supervised batch plan")
    return dict(rows=len(indices), trainable_rows=active_rows, optimizer_steps=steps,
                loss=loss_sum / steps, accuracy=correct / active_rows,
                seconds=time.monotonic() - start)


def evaluate(policy, args, group):
    seeds = cohort_seeds()[:args.eval_episodes]
    smoke = args.eval_episodes != EPISODES
    reached_battles = Counter()

    def count_entries(_env, _seeds, active, _decisions, battle_actions, obs, _legal, _actions):
        for slot in np.flatnonzero(active & (obs[:, 0] == BATTLE) & (battle_actions == 0)):
            reached_battles[battle_id(obs[slot]) + 1] += 1

    metrics, rows = evaluate_campaigns(policy, seeds, batch_size=args.slots,
                                       workers=args.workers, device=args.device,
                                       on_decision=count_entries)
    metrics.update(cohort=None if smoke else COHORT, seed_base=SEED_BASE, smoke=smoke)
    metrics["stages"] = [dict(battle=battle, reached=reached, passed=passed,
                             pass_rate=passed / reached if reached else None)
                         for battle in range(1, 13)
                         for reached, passed in [(reached_battles[battle],
                                                  sum(row["cleared"] >= battle for row in rows))]]
    emit("eval", group=group, **metrics)
    return dict(metrics=metrics, rows=rows)


def fit(args):
    report_path = args.out / "report.json"
    if report_path.exists():
        previous = json.loads(report_path.read_text())
        if args.opd_only != ("opd_only" in previous):
            raise ValueError("OPD-only and matched fits require separate output directories")
    torch.manual_seed(args.seed)
    opd, opd_seeds, opd_files, opd_settings, opd_stats = load_training_data(args.opd, "opd")
    if len(opd_seeds) != args.opd_episodes:
        raise ValueError("OPD shard counts differ from the requested training budget")
    if (opd_settings["checkpoint_sha256"] != digest(args.student)
            or opd_settings["search"] != TEACHER_SETTINGS):
        raise ValueError("OPD files do not match the frozen teacher and student collection")
    demo_files, demo_stats = [], {}
    if not args.opd_only:
        demo, demo_seeds, demo_files, demo_settings, demo_stats = load_training_data(args.demo, "demo")
        if len(demo_seeds) != args.demo_episodes:
            raise ValueError("demonstration shard counts differ from the requested training budget")
        if (demo_seeds.intersection(opd_seeds) or demo_settings["checkpoint_sha256"] != digest(args.teacher)
                or demo_settings["search"] != TEACHER_SETTINGS):
            raise ValueError("demonstration files do not match the frozen teacher collection")
    source = load_checkpoint(args.student)
    if source.get("objective") != "ppo" or source.get("best_epoch") != 910:
        raise ValueError("P5 expects the direct campaign PPO checkpoint at iteration 910")
    args.out.mkdir(parents=True, exist_ok=True)
    manifest = dict(student_sha256=digest(args.student), teacher_sha256=digest(args.teacher),
                    demo=demo_files, opd=opd_files, seed=args.seed, lr=args.lr,
                    minibatch=args.minibatch, device=args.device)
    rng = np.random.default_rng(args.seed)
    eval_policy = checkpoint_model(source).to(args.device)

    def eval_weights(policy, group):
        if policy is not eval_policy:
            eval_policy.load_state_dict(policy.state_dict())
        return evaluate(eval_policy, args, group)

    report = dict(data_manifest=manifest, collection=dict(demo=demo_stats, opd=opd_stats),
                  original=dict(checkpoint=str(args.student), sha256=manifest["student_sha256"],
                                **eval_weights(eval_policy, "original")))

    def train(group, base, base_path, primary, primary_indices, *, use_opd=None):
        policy = checkpoint_model(base).to(args.device)
        path = args.out / f"{group}.pt"
        plan = dict(manifest, group=group, base_sha256=digest(base_path),
                    data_sha256=hashlib.sha256(primary_indices.tobytes()
                                               + (b"" if use_opd is None else use_opd.tobytes())).hexdigest())
        if path.exists():
            payload = load_checkpoint(path)
            if payload["training"]["plan"] != plan:
                raise ValueError(f"existing checkpoint uses a different training plan: {path}")
            metrics = payload["training"]["metrics"]
            policy = checkpoint_model(payload).to(args.device)
            emit("reuse", group=group, path=str(path))
        else:
            if fast_gpu_enabled(policy, args.device):
                optimizer = torch.optim.AdamW(
                    policy.parameters(), lr=args.lr, weight_decay=0.01, fused=True, capturable=True
                )
            else:
                optimizer = torch.optim.AdamW(policy.parameters(), lr=args.lr, weight_decay=0.01)
            metrics = supervised_epoch(policy, optimizer, primary, primary_indices, args, group,
                                       opd=opd if use_opd is not None else None, use_opd=use_opd)
            from train_offline import CHECKPOINT_FORMAT, feature_schema
            payload = dict(format=CHECKPOINT_FORMAT, abi=source["abi"], contract=source["contract"],
                           feature_schema=feature_schema(), objective="bc", best_epoch=1,
                           model=dict(config=policy.spec(), state_dict=policy.cpu().state_dict()),
                           data_manifest=manifest, training=dict(plan=plan, metrics=metrics))
            save_checkpoint(path, payload)
            policy.to(args.device)
            emit("trained", group=group, **metrics)
        report[group] = dict(training=metrics, checkpoint=str(path), sha256=digest(path),
                             **eval_weights(policy, group))
        return payload

    if args.opd_only:
        selected = select_opd_rows(opd, args.correction_labels, args.regular_labels, rng)
        train("opd_only", source, args.student, opd, selected)
        label_indices = selected
        comparisons = (("opd_only", "original"),)
        groups = ("original", "opd_only")
        demo_count = 0
    else:
        control, mixed, replacements = matched_rows(
            demo, opd, args.rows, args.correction_labels, args.regular_labels, rng)
        warm = train("warm", source, args.student, demo, np.arange(len(demo["obs"])))
        train("bc", warm, args.out / "warm.pt", demo, control)
        train("opd", warm, args.out / "warm.pt", demo, mixed, use_opd=replacements)
        label_indices = mixed[replacements]
        comparisons = (("warm", "original"), ("bc", "original"),
                       ("opd", "original"), ("opd", "bc"))
        groups = ("original", "warm", "bc", "opd")
        demo_count = len(mixed) - len(label_indices)
    label_kinds = opd["kind"][label_indices]
    report["label_counts"] = dict(opd=len(label_indices), demo=demo_count,
                                  corrections=int((label_kinds == CORRECTION).sum()),
                                  regular=int((label_kinds == REGULAR).sum()))
    report["best"] = max(groups, key=lambda group: selection_key(report[group]["metrics"], 0.0))
    for group, baseline in comparisons:
        pairs = list(zip(report[group]["rows"], report[baseline]["rows"], strict=True))
        if any(candidate["seed"] != reference["seed"] for candidate, reference in pairs):
            raise ValueError("cannot compare results from different evaluation seeds")
        report[group][f"paired_vs_{baseline}"] = dict(
            more_clears=sum(a["cleared"] > b["cleared"] for a, b in pairs),
            fewer_clears=sum(a["cleared"] < b["cleared"] for a, b in pairs),
            more_wins=sum(a["result"] == "victory" and b["result"] != "victory" for a, b in pairs),
            fewer_wins=sum(a["result"] != "victory" and b["result"] == "victory" for a, b in pairs))
    temporary = report_path.with_suffix(".tmp")
    temporary.write_text(json.dumps(report, indent=2) + "\n")
    temporary.replace(report_path)
    emit("complete", report=str(report_path), best=report["best"], **report["label_counts"])


def positive(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("must be positive")
    return number


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    collection = commands.add_parser("collect")
    collection.add_argument("mode", choices=PROFILES)
    collection.add_argument("--out", type=Path, required=True)
    collection.add_argument("--episodes", type=positive, default=4096)
    collection.add_argument("--shard-size", type=positive, default=128)
    collection.add_argument("--opd-scope", choices=("all", "legacy"), default="all",
                            help="use per-battle OPD quotas or reproduce the historical campaign quotas")
    validation = commands.add_parser("check")
    validation.add_argument("--data", type=Path, required=True)
    validation.add_argument("--shards", type=positive)
    validation.add_argument("--teacher-parity", action="store_true")
    training = commands.add_parser("fit")
    training.add_argument("--demo", type=Path)
    training.add_argument("--opd-only", action="store_true",
                          help="start at the student checkpoint and train solely on selected OPD labels")
    training.add_argument("--opd", type=Path, required=True)
    training.add_argument("--out", type=Path, required=True)
    training.add_argument("--demo-episodes", type=positive, default=4096)
    training.add_argument("--opd-episodes", type=positive, default=4096)
    training.add_argument("--rows", type=positive, default=128000)
    training.add_argument("--correction-labels", type=positive, default=24000)
    training.add_argument("--regular-labels", type=positive, default=8000)
    training.add_argument("--eval-episodes", "--dev-episodes", type=positive, default=EPISODES,
                          help="full DAgger 10k cohort or 1-255 episodes for smoke diagnostics")
    training.add_argument("--minibatch", type=positive, default=256)
    training.add_argument("--log-every", type=positive, default=50)
    training.add_argument("--lr", type=float, default=1e-4)
    training.add_argument("--seed", type=positive, default=17)
    default_workers = os.cpu_count() or 8
    for command in (collection, validation, training):
        command.add_argument("--student", type=Path, default=STUDENT)
        command.add_argument("--teacher", type=Path, default=TEACHER)
        command.add_argument("--device", default="cpu")
        command.add_argument("--slots", type=positive, default=256)
        command.add_argument("--workers", type=positive, default=default_workers)
        command.add_argument("--threads", type=positive, default=4)
    args = parser.parse_args()
    if args.command == "fit":
        if args.opd_only == (args.demo is not None):
            parser.error("fit requires exactly one of --demo and --opd-only")
        if not valid_eval_count(args.eval_episodes):
            parser.error(f"--eval-episodes requires {EPISODES} or 1-255 for smoke diagnostics")
        if not np.isfinite(args.lr) or args.lr <= 0:
            parser.error("fit requires a positive finite learning rate")
    torch.set_num_threads(args.threads)
    {"collect": collect, "check": check, "fit": fit}[args.command](args)


if __name__ == "__main__":
    main()
