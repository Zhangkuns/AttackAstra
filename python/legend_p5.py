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
from eval_legend_model import BATTLE, CAMP, DEFEAT, DRAFT, VICTORY, cleared, evaluate_campaigns
from train_offline import (
    ACTION_COUNT, OBS_FIELDS, checkpoint_model, load_checkpoint, save_checkpoint, selection_key,
)

DOCS = Path("docs/offline-training")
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
            splits[split] = [entry["campaign_seed"] for entry in value["entries"]]
    return splits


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
    def __init__(self, mode):
        self.mode = mode
        self.traces = {}
        self.counts = Counter()
        self.branches = []
        self.audited = set()

    def __call__(self, env, seeds, active, decisions, battle_actions, obs, legal, actions):
        queries = np.zeros_like(active)
        query_kinds = {}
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
            first = battle_id(obs_row) == 0
            ordinal = int(battle_actions[slot])
            # Reserve a random phase of each three-action window for ordinary roots.
            regular = ordinal % 3 == mix_seed(seed, battle_id(obs_row)) % 3
            kind = REGULAR if regular else CORRECTION
            budget = 3 if regular else 9
            if (not regular and (not first or ordinal < 2)) or self.counts[seed, kind] >= budget:
                continue
            self.counts[seed, kind] += 1
            queries[slot] = True
            query_kinds[slot] = kind

        if not queries.any():
            return
        recommendations = env.teacher_actions(queries, decisions, battle_actions)
        for slot, kind in query_kinds.items():
            seed = int(seeds[slot])
            idx = int(decisions[slot])
            obs_row, legal_row, executed, _, _ = self.traces[seed][idx]
            proposed = int(recommendations[slot])
            if not 0 <= proposed < ACTION_COUNT or not legal[slot, proposed]:
                raise ValueError("teacher returned an invalid label")
            self.traces[seed][idx] = (obs_row, legal_row, executed, proposed, kind)
            # One root from each of roughly one in eight prespecified episodes.
            if (proposed == executed or seed in self.audited
                    or (seed - PROFILES["opd"]) % 8 != 0):
                continue
            self.audited.add(seed)
            max_steps = min(ACTIONS_PER_BATTLE - int(battle_actions[slot]),
                            DECISIONS_PER_CAMPAIGN - idx)
            for repeat in range(8):
                sample_seed = mix_seed(mix_seed(seed, idx), repeat + 0xA1032)
                pair = env.paired_battle_rollouts(int(slot), executed, proposed, sample_seed, max_steps)
                self.branches.append(dict(seed=seed, index=idx, sample_seed=sample_seed,
                                          actions=[executed, proposed], results=pair.tolist()))

    def arrays(self, rows):
        trace = [item for row in rows for item in self.traces[row["seed"]]]
        obs, legal, actual, target, kind = map(np.asarray, zip(*trace))
        return dict(obs=obs, legal=legal, actual=actual.astype(np.int16),
                    target=target.astype(np.int16), kind=kind.astype(np.uint8))


def write_shard(path, metadata, arrays):
    temporary = path.with_suffix(".tmp")
    with temporary.open("wb") as sink:
        np.savez_compressed(sink, metadata=json.dumps(metadata), **arrays)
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


def collect(args):
    os.environ.update(TEACHER_SETTINGS)
    checkpoint = args.teacher if args.mode == "demo" else args.student
    model = checkpoint_model(load_checkpoint(checkpoint)).to(args.device)
    seeds = range(PROFILES[args.mode], PROFILES[args.mode] + args.episodes)
    reserved = {seed for split in seed_registry().values() for seed in split}
    if reserved.intersection(seeds):
        raise ValueError("training and registered seed lists overlap")
    args.out.mkdir(parents=True, exist_ok=True)
    settings = dict(mode=args.mode, checkpoint_sha256=digest(checkpoint), device=args.device,
                    slots=args.slots, workers=args.workers, threads=args.threads,
                    max_decisions=DECISIONS_PER_CAMPAIGN, max_battle_actions=ACTIONS_PER_BATTLE,
                    search=TEACHER_SETTINGS)
    totals = Counter()
    for start in range(0, len(seeds), args.shard_size):
        selected = list(seeds[start:start + args.shard_size])
        path = args.out / f"{args.mode}-{start:06}.npz"
        if path.exists():
            meta, _ = read_shard(path)
            if meta["settings"] != settings or [row["seed"] for row in meta["rows"]] != selected:
                raise ValueError(f"existing shard differs from requested run: {path}")
        else:
            recorder = Recorder(args.mode)
            summary, rows = evaluate_campaigns(
                model, selected, mode="teacher-battle" if args.mode == "demo" else "model",
                batch_size=args.slots, workers=args.workers, device=args.device,
                on_decision=recorder,
            )
            for row in rows:
                row["team_seed"] = mix_seed(row["seed"], 0x243F6A8885A308D3)
                row["search_seed"] = mix_seed(row["seed"], 0x13198A2E03707344)
            arrays = recorder.arrays(rows)
            early = arrays["kind"] == CORRECTION
            summary.update(correction_queries=int(early.sum()),
                           correction_labels=int((early & (arrays["actual"] != arrays["target"])).sum()),
                           regular_labels=int((arrays["kind"] == REGULAR).sum()),
                           branch_pairs=len(recorder.branches))
            meta = dict(format=FORMAT, settings=settings, rows=rows, summary=summary,
                        branches=recorder.branches)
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
    protected = {seed for split in seed_registry().values() for seed in split}
    settings = None
    fingerprints = []
    collection = Counter()
    for path in paths:
        meta, arrays = read_shard(path)
        if settings is None:
            settings = meta["settings"]
        shard_seeds = [row["seed"] for row in meta["rows"]]
        if (meta["settings"] != settings or settings["mode"] != mode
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


def matched_rows(demo, opd, count, correction_limit, regular_limit, rng):
    if count > len(demo["obs"]):
        raise ValueError("supervision budget exceeds the available teacher demonstrations")
    candidates = rng.permutation(len(opd["obs"]))
    selected = np.concatenate([
        candidates[opd["kind"][candidates] == CORRECTION][:correction_limit],
        candidates[opd["kind"][candidates] == REGULAR][:regular_limit],
    ])
    rng.shuffle(selected)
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
    policy.train()
    start = time.monotonic()
    steps = active_rows = correct = 0
    loss_sum = 0.0
    order = np.random.default_rng(args.seed).permutation(len(indices))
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
    seeds = seed_registry()["dev2"][:args.dev_episodes]
    reached_battles = Counter()

    def count_entries(_env, _seeds, active, _decisions, battle_actions, obs, _legal, _actions):
        for slot in np.flatnonzero(active & (obs[:, 0] == BATTLE) & (battle_actions == 0)):
            reached_battles[battle_id(obs[slot]) + 1] += 1

    metrics, rows = evaluate_campaigns(policy, seeds, batch_size=args.slots,
                                       workers=args.workers, device=args.device,
                                       on_decision=count_entries)
    metrics["stages"] = [dict(battle=battle, reached=reached, passed=passed,
                             pass_rate=passed / reached if reached else None)
                         for battle in range(1, 13)
                         for reached, passed in [(reached_battles[battle],
                                                  sum(row["cleared"] >= battle for row in rows))]]
    emit("eval", group=group, **metrics)
    return dict(metrics=metrics, rows=rows)


def fit(args):
    torch.manual_seed(args.seed)
    demo, demo_seeds, demo_files, demo_settings, demo_stats = load_training_data(args.demo, "demo")
    opd, opd_seeds, opd_files, opd_settings, opd_stats = load_training_data(args.opd, "opd")
    if len(demo_seeds) != args.demo_episodes or len(opd_seeds) != args.opd_episodes:
        raise ValueError("shard counts differ from the requested training budgets")
    if (demo_seeds.intersection(opd_seeds) or opd_settings["checkpoint_sha256"] != digest(args.student)
            or demo_settings["checkpoint_sha256"] != digest(args.teacher)
            or any(settings["search"] != TEACHER_SETTINGS for settings in (demo_settings, opd_settings))):
        raise ValueError("training files do not match the frozen teacher and student collection")
    source = load_checkpoint(args.student)
    if source.get("objective") != "ppo" or source.get("best_epoch") != 910:
        raise ValueError("P5 expects the direct campaign PPO checkpoint at iteration 910")
    args.out.mkdir(parents=True, exist_ok=True)
    manifest = dict(student_sha256=digest(args.student), teacher_sha256=digest(args.teacher),
                    demo=demo_files, opd=opd_files, seed=args.seed, lr=args.lr,
                    minibatch=args.minibatch, device=args.device)
    rng = np.random.default_rng(args.seed)
    control, mixed, replacements = matched_rows(
        demo, opd, args.rows, args.correction_labels, args.regular_labels, rng)
    report = dict(data_manifest=manifest, collection=dict(demo=demo_stats, opd=opd_stats),
                  original=dict(checkpoint=str(args.student), sha256=manifest["student_sha256"],
                                **evaluate(checkpoint_model(source).to(args.device), args, "original")))

    def train(group, base, primary_indices, *, use_opd=None):
        policy = checkpoint_model(base).to(args.device)
        path = args.out / f"{group}.pt"
        plan = dict(manifest, group=group, base_sha256=digest(args.student if group == "warm" else
                                                            args.out / "warm.pt"),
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
            optimizer = torch.optim.AdamW(policy.parameters(), lr=args.lr, weight_decay=0.01)
            metrics = supervised_epoch(policy, optimizer, demo, primary_indices, args, group,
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
                             **evaluate(policy, args, group))
        return payload

    warm = train("warm", source, np.arange(len(demo["obs"])))
    train("bc", warm, control)
    train("opd", warm, mixed, use_opd=replacements)
    report["label_counts"] = dict(opd=int(replacements.sum()), demo=len(mixed) - int(replacements.sum()),
                                  corrections=int((opd["kind"][mixed[replacements]] == CORRECTION).sum()),
                                  regular=int((opd["kind"][mixed[replacements]] == REGULAR).sum()))
    report["best"] = max(("original", "warm", "bc", "opd"),
                         key=lambda group: selection_key(report[group]["metrics"], 0.0))
    for group, baseline in (("warm", "original"), ("bc", "original"),
                            ("opd", "original"), ("opd", "bc")):
        pairs = list(zip(report[group]["rows"], report[baseline]["rows"], strict=True))
        if any(candidate["seed"] != reference["seed"] for candidate, reference in pairs):
            raise ValueError("cannot compare results from different evaluation seeds")
        report[group][f"paired_vs_{baseline}"] = dict(
            more_clears=sum(a["cleared"] > b["cleared"] for a, b in pairs),
            fewer_clears=sum(a["cleared"] < b["cleared"] for a, b in pairs),
            more_wins=sum(a["result"] == "victory" and b["result"] != "victory" for a, b in pairs),
            fewer_wins=sum(a["result"] != "victory" and b["result"] == "victory" for a, b in pairs))
    target = args.out / "report.json"
    temporary = target.with_suffix(".tmp")
    temporary.write_text(json.dumps(report, indent=2) + "\n")
    temporary.replace(target)
    emit("complete", report=str(target), best=report["best"], **report["label_counts"])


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
    validation = commands.add_parser("check")
    validation.add_argument("--data", type=Path, required=True)
    validation.add_argument("--shards", type=positive)
    validation.add_argument("--teacher-parity", action="store_true")
    training = commands.add_parser("fit")
    training.add_argument("--demo", type=Path, required=True)
    training.add_argument("--opd", type=Path, required=True)
    training.add_argument("--out", type=Path, required=True)
    training.add_argument("--demo-episodes", type=positive, default=4096)
    training.add_argument("--opd-episodes", type=positive, default=4096)
    training.add_argument("--rows", type=positive, default=128000)
    training.add_argument("--correction-labels", type=positive, default=24000)
    training.add_argument("--regular-labels", type=positive, default=8000)
    training.add_argument("--dev-episodes", type=positive, default=256)
    training.add_argument("--minibatch", type=positive, default=256)
    training.add_argument("--log-every", type=positive, default=50)
    training.add_argument("--lr", type=float, default=1e-4)
    training.add_argument("--seed", type=positive, default=17)
    for command in (collection, validation, training):
        command.add_argument("--student", type=Path, default=STUDENT)
        command.add_argument("--teacher", type=Path, default=TEACHER)
        command.add_argument("--device", default="cpu")
        command.add_argument("--slots", type=positive, default=64)
        command.add_argument("--workers", type=positive, default=8)
        command.add_argument("--threads", type=positive, default=4)
    args = parser.parse_args()
    if args.command == "fit" and (args.dev_episodes > 256 or not np.isfinite(args.lr) or args.lr <= 0):
        parser.error("fit requires 1–256 development episodes and a positive finite learning rate")
    torch.set_num_threads(args.threads)
    {"collect": collect, "check": check, "fit": fit}[args.command](args)


if __name__ == "__main__":
    main()
