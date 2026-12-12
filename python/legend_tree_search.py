"""Batched closed-loop information-set search for Legend battles."""
from __future__ import annotations

import hashlib
import math
import os
import time
from collections import Counter, defaultdict
from dataclasses import dataclass, field

import numpy as np
import torch

from astrals import Batch, LEGEND_BATTLE_OBS, LEGEND_CAST_SUMMON, TILE_COUNT, NativeTreeSearch, Status
from eval_legend_model import BATTLE, CAMP, cleared, evaluate_campaigns
from fast_entity_v2 import FastEvalRunner, fast_gpu_enabled, unwrap_entity_v2
from xla_runtime import XLAEvalRunner, is_xla_device, resolve_device


def public_key(obs, legal):
    # Action IDs are stable semantic addresses in this simulator (board tile,
    # scroll slot, or owner/summon slot and tile). Include both state and mask.
    return obs.tobytes() + np.packbits(legal).tobytes()


def log_policy(logits):
    shifted = logits.astype(np.float64) - max(logits)
    return shifted - math.log(np.exp(shifted).sum())


@dataclass(slots=True)
class Edge:
    visits: int = 0
    total: float = 0.0
    children: dict[bytes, Node] = field(default_factory=dict)
    variance: float = 0.0
    welford_mean: float = 0.0
    welford_m2: float = 0.0

    @property
    def mean(self):
        return self.total / self.visits


class Node:
    def __init__(self, actions, logits, value):
        self.actions = actions
        self.log_prior = log_policy(logits)
        self.value = value
        self.edges: dict[int, Edge] = {}

    def edge(self, index):
        if index not in self.edges:
            self.edges[index] = Edge()
        return self.edges[index]

    def select(self):
        # Gumbel MuZero's deterministic improved-policy allocation. Complete
        # unvisited Q with the mixed network value and visit-weighted returns.
        visits = np.zeros(len(self.actions), dtype=np.int32)
        seen = tuple(self.edges.items())
        n = sum(edge.visits for _, edge in seen)
        mixed = (self.value + sum(edge.total for _, edge in seen)) / (1 + n)
        q = np.full(len(self.actions), mixed, dtype=np.float64)
        for index, edge in seen:
            if edge.visits:
                q[index], visits[index] = edge.mean, edge.visits
        spread = float(q.max() - q.min())
        if spread > 1e-12:
            q = (q - q.min()) / spread
        else:
            q.fill(0)
        scores = np.exp(log_policy(self.log_prior + q)) - visits / (1 + n)
        index = int(scores.argmax())
        return int(self.actions[index]), self.edge(index)


def extract_pv_from_edge(action, edge):
    actions = [int(action)]
    while len(actions) < 8 and edge.children:
        node = max(edge.children.values(), key=lambda n: sum(e.visits for e in n.edges.values()))
        visited = [(int(node.actions[i]), e) for i, e in node.edges.items() if e.visits]
        if not visited:
            break
        action, edge = max(visited, key=lambda pair: (pair[1].visits, pair[1].mean, -pair[0]))
        actions.append(action)
    return actions


class Root:
    def __init__(self, slot, obs, legal, logits, config, battle_actions, decisions):
        self.pv_actions = np.full(8, -1, dtype=np.int16)
        self.pv_length = 0
        self.slot = slot
        self.obs = obs.copy()
        order = np.argsort(-logits, kind="stable")[:min(config.k, config.sims)]
        self.actions = np.flatnonzero(legal)[order]
        self.log_prior = log_policy(logits)[order]
        self.edges = [Edge() for _ in order]
        self.candidates = list(range(len(order)))
        self.budget = config.sims
        self.round = 0
        self.battle_actions = int(battle_actions)
        self.decisions = int(decisions)
        self.seed_material = (config.search_seed.to_bytes(8, "little")
                              + self.decisions.to_bytes(8, "little") + public_key(obs, legal))

    def world_seed(self, draw):
        encoded = self.round.to_bytes(4, "little") + draw.to_bytes(4, "little")
        return int.from_bytes(hashlib.blake2b(self.seed_material + encoded, digest_size=8).digest(), "little")

    def draws(self):
        width = len(self.candidates)
        rounds_left = max(1, (width - 1).bit_length())
        return min(self.budget // width, max(1, self.budget // (width * rounds_left)))

    def score(self, index, strength):
        return self.log_prior[index] + self.edges[index].mean / strength

    def halve(self, draws, strength):
        width = len(self.candidates)
        self.budget -= draws * width
        if width > 1:
            order = sorted(self.candidates, key=lambda i: (-self.score(i, strength), i))
            self.candidates = order[:(width + 1) // 2]
        self.round += 1

    def policy_target(self, strength):
        indices = [i for i, edge in enumerate(self.edges) if edge.visits]
        scores = np.array([self.score(i, strength) for i in indices])
        return self.actions[indices], np.exp(log_policy(scores)).astype(np.float32)

    def choose_index(self, config):
        if self.edges[0].visits < config.min_visits:
            return 0
        eligible = [i for i, e in enumerate(self.edges) if e.visits >= config.min_visits]
        return max(eligible, key=lambda i: (self.score(i, config.strength), -i))

    def choose(self, config):
        return int(self.actions[self.choose_index(config)])


@dataclass(slots=True)
class Simulation:
    root: Root
    action: int
    edges: list[Edge]
    steps: int = 0
    reward: float = 0.0

    def backup(self, value):
        # Searches stop at the first battle boundary, so nonzero rewards can
        # only occur on the final edge. With gamma=1 all path edges see it.
        result = self.reward + value
        for edge in self.edges:
            edge.visits += 1
            edge.total += result
            delta = result - edge.welford_mean
            edge.welford_mean += delta / edge.visits
            edge.welford_m2 += delta * (result - edge.welford_mean)
            edge.variance = max(0.0, edge.welford_m2 / edge.visits)


@dataclass(frozen=True)
class Reward:
    clear: float
    xp_scale: float
    xp_cap: float
    timeout_as_defeat: bool
    timeout_penalty: float

    @classmethod
    def from_checkpoint(cls, payload):
        training = payload["training"]
        settings = training["settings"]
        if training.get("single_battle") or training.get("gamma") != 1:
            raise ValueError("search requires a gamma=1 campaign PPO checkpoint")
        return cls(float(settings["clear_reward"]), float(training["xp_reward_scale"]),
                   float(training["xp_reward_cap"]), bool(training["battle_timeout_as_defeat"]),
                   float(training["battle_timeout_penalty"]))

    def boundary(self, before, after, native_reward, timeout):
        clear_delta = cleared(after) - cleared(before)
        xp = min(self.xp_cap, max(0, int(after[4]) - int(before[4]))) if clear_delta > 0 else 0
        return (float(native_reward) + self.clear * clear_delta + self.xp_scale * xp
                + (self.timeout_penalty if timeout and self.timeout_as_defeat else 0.0))


class Inference:
    def __init__(self, model, device, batch_size, *, use_fast=True, cpu_bf16=False, cuda_fp16=False):
        self.model = model
        self.device = resolve_device(device)
        self.cpu_bf16 = cpu_bf16 and self.device.type == "cpu"
        self.cuda_fp16 = cuda_fp16 and self.device.type == "cuda"
        bb = unwrap_entity_v2(model)
        self.preview = bb is not None and bb.config.preview_dim > 0
        self.runner = None
        if is_xla_device(self.device):
            self.runner = XLAEvalRunner(model, batch_size, self.device,
                                        value_heads=(model.battle_critic, model.outside_critic))
        elif use_fast and fast_gpu_enabled(model, self.device):
            self.runner = FastEvalRunner(model, batch_size, self.device,
                                         value_heads=(model.battle_critic, model.outside_critic))

    @torch.inference_mode()
    def __call__(self, env, obs, legal, slots, *, return_previews=False):
        preview = None
        if self.preview:
            preview = env.battle_previews_slots(slots)
            # Callers can retain previews while a second inference uses this batch.
            if return_previews:
                preview = preview.copy()
        logits, values = self.eval_packed(obs[slots], legal[slots], preview)
        if return_previews:
            return logits, values, preview
        return logits, values

    @torch.inference_mode()
    def eval_packed(self, obs, selected_legal, preview=None):
        if not selected_legal.any(axis=1).all():
            raise RuntimeError("search inference row without legal actions")
        if self.runner is not None:
            logits, values = self.runner.policy_values(obs, selected_legal, preview)
        else:
            obs_t = torch.as_tensor(obs, device=self.device)
            legal_t = torch.as_tensor(selected_legal, device=self.device)
            prev_t = None
            if preview is not None:
                # The compact preview API lends a read-only view. PyTorch tensors
                # cannot represent read-only storage, so copy it in eager inference.
                convert = torch.as_tensor if preview.flags.writeable else torch.tensor
                prev_t = convert(preview, device=self.device)
            if self.cpu_bf16:
                with torch.autocast("cpu", dtype=torch.bfloat16):
                    output = self.model.policy(obs_t, legal_t, preview_dense=prev_t)
            elif self.cuda_fp16:
                with torch.autocast("cuda", dtype=torch.float16):
                    output = self.model.policy(obs_t, legal_t, preview_dense=prev_t)
            else:
                output = self.model.policy(obs_t, legal_t, preview_dense=prev_t)
            logits = output.logits.float().masked_fill(~legal_t, -torch.inf).cpu().numpy()
            values = torch.cat((self.model.battle_critic(output.hidden.float()),
                                self.model.outside_critic(output.hidden.float())), dim=1).cpu().numpy()
        if not np.isfinite(values).all() or not np.isfinite(logits[selected_legal]).all():
            raise RuntimeError("nonfinite search policy or critic output")
        return logits, values


class Advisor:
    def __init__(self, scratch, capacity, infer, reward, config, recorder=None):
        self.scratch = scratch
        self.capacity = capacity
        self.infer = infer
        self.reward = reward
        self.config = config
        self.stats = Counter()
        self.recorder = recorder
        self._native = None
        if (os.environ.get("ASTRA_DISABLE_RUST_SEARCH") != "1" and NativeTreeSearch.supported(scratch)
                and callable(getattr(infer, "eval_packed", None))):
            self._native = NativeTreeSearch(scratch, capacity, preview=bool(getattr(infer, "preview", False)))

    def select(self, env, active, decisions, battle_actions, obs, legal):
        slots = np.flatnonzero(active)
        if self.recorder is None:
            logits, _ = self.infer(env, obs, legal, slots)
        else:
            logits, _, previews = self.infer(env, obs, legal, slots, return_previews=True)
        actions = np.full(len(obs), -1, dtype=np.int32)
        actions[slots] = logits.argmax(axis=1)
        roots = []
        for row, slot in enumerate(slots):
            if obs[slot, 0] != BATTLE:
                continue
            self.stats["battle_decisions"] += 1
            valid = logits[row, legal[slot]]
            if len(valid) > 1 and math.exp(float(log_policy(valid).max())) < self.config.tau:
                roots.append(Root(slot, obs[slot], legal[slot], valid, self.config,
                                  battle_actions[slot], decisions[slot]))
        if not roots:
            if self.recorder is not None:
                self.recorder.decision(slots, obs, legal, previews, actions, None, roots)
            return actions
        greedy = actions.copy() if self.recorder is not None else None
        self.search_roots(env, roots)
        for root in roots:
            chosen = root.choose(self.config)
            self.stats["greedy_overrides"] += int(chosen != actions[root.slot])
            actions[root.slot] = chosen
        if self.recorder is not None:
            self.recorder.decision(slots, obs, legal, previews, actions, greedy, roots)
        return actions

    def search_roots(self, env, roots):
        """Populate root edges using scratch forks without acting in the live batch."""
        if not roots:
            return
        start = time.perf_counter()
        native = self._native
        if native is None:
            self.stats["searched_decisions"] += len(roots)
        else:
            root_indices = {root: index for index, root in enumerate(roots)}
            edges, edge_offsets = [], []
            for root in roots:
                edge_offsets.append(len(edges))
                edges.extend(root.edges)
            native.reset(roots, len(edges), self.reward, self.config)
        remaining = roots
        while remaining:
            draws = [root.draws() for root in remaining]
            for draw in range(max(draws)):
                worlds = [(root, root.world_seed(draw)) for root, n in zip(remaining, draws) if draw < n]
                lanes = [(root, i, seed) for root, seed in worlds for i in root.candidates]
                for offset in range(0, len(lanes), self.capacity):
                    chunk = lanes[offset:offset + self.capacity]
                    if native is None:
                        self.simulate(env, chunk)
                    else:
                        n = native.start_chunk(env, chunk, root_indices, edge_offsets)
                        while n:
                            logits, values = self.infer.eval_packed(*native.leaf_inputs())
                            n = native.step_leaves(logits, values)
            if native is not None:
                native_stats = native.sync_roots(edges)
            for root, n in zip(remaining, draws):
                root.halve(n, self.config.strength)
            remaining = [root for root in remaining if root.budget > 0]
        if native is not None:
            self.stats.update(native_stats)
        choices = [r.choose_index(self.config) for r in roots]
        if native is not None and native.supports_pv:
            paths, lengths = native.extract_pv(
                [offset + i for offset, i in zip(edge_offsets, choices)],
                [r.actions[i] for r, i in zip(roots, choices)])
            for root, path, length in zip(roots, paths, lengths):
                root.pv_actions[:] = path
                root.pv_length = int(length)
        elif native is None:
            for root, i in zip(roots, choices):
                path = extract_pv_from_edge(root.actions[i], root.edges[i])
                root.pv_actions[:len(path)] = path
                root.pv_length = len(path)
        self.stats["search_seconds"] += time.perf_counter() - start

    def simulate(self, source, lanes):
        self.scratch.fork_battles_from(source, [r.slot for r, _, _ in lanes], [s for _, _, s in lanes])
        sims = {i: Simulation(r, int(r.actions[a]), [r.edges[a]]) for i, (r, a, _) in enumerate(lanes)}
        self.stats["simulations"] += len(sims)
        actions = np.full(self.capacity, -1, dtype=np.int32)
        while sims:
            actions.fill(-1)
            for slot, sim in sims.items():
                actions[slot] = sim.action
            obs, legal, result = self.scratch.step(actions)
            leaves = {}
            for slot, sim in list(sims.items()):
                if result[slot, 3] != Status.OK:
                    raise RuntimeError(f"illegal search action {sim.action}")
                root = sim.root
                sim.steps += 1
                self.stats["simulated_actions"] += 1
                phase = int(obs[slot, 0])
                timeout = not result[slot, 1] and (bool(result[slot, 2]) or
                    (phase == BATTLE and root.battle_actions + sim.steps >= self.config.max_battle_actions))
                campaign_limit = root.decisions + sim.steps >= self.config.max_decisions
                terminal = bool(result[slot, 1]) or (timeout and self.reward.timeout_as_defeat)
                if terminal or phase != BATTLE or timeout:
                    sim.reward = self.reward.boundary(root.obs, obs[slot], result[slot, 0], timeout)
                if terminal:
                    sim.backup(0.0)
                    del sims[slot]
                    continue
                candidates = np.flatnonzero(legal[slot])
                if not len(candidates):
                    raise RuntimeError("nonterminal search state has no legal action")
                if phase == CAMP or timeout or campaign_limit:
                    leaves[slot] = (None, candidates)
                elif len(candidates) == 1:
                    sim.action = int(candidates[0])
                    self.stats["auto_actions"] += 1
                else:
                    key = public_key(obs[slot], legal[slot])
                    node = sim.edges[-1].children.get(key)
                    if node is None:
                        leaves[slot] = (key, candidates)
                    else:
                        sim.action, edge = node.select()
                        sim.edges.append(edge)
                        self.stats["interior_actions"] += 1
            if not leaves:
                continue
            slots = np.fromiter(leaves, dtype=np.intp)
            logits, values = self.infer(self.scratch, obs, legal, slots)
            self.stats["leaf_evaluations"] += len(slots)
            self.stats["leaf_batches"] += 1
            for row, slot in enumerate(slots):
                sim = sims.pop(slot)
                key, candidates = leaves[slot]
                # The battle head learns full campaign returns on battle rows.
                # The optional outside-head experiment extrapolates that head at
                # in-battle leaves. Camp boundaries always use its trained phase.
                head = int(obs[slot, 0] != BATTLE or self.config.leaf_critic == "outside")
                value = float(values[row, head])
                if key is not None:
                    sim.edges[-1].children[key] = Node(candidates, logits[row, candidates], value)
                sim.backup(value)


class SummonAudit:
    """Track repeated summon codes, turn/action budgets, and exact public states."""
    def __init__(self):
        self.battles = defaultdict(dict)

    def record(self, env, seeds, active, decisions, battle_actions, obs, legal, actions):
        for slot in np.flatnonzero(active & (obs[:, 0] == BATTLE)):
            seed = int(seeds[slot])
            battle = self.battles[seed].setdefault(cleared(obs[slot]) + 1, [0, Counter(), Counter(), Counter()])
            battle[0] += 1
            action = int(actions[slot])
            if action < LEGEND_CAST_SUMMON:
                continue
            # v6 battle observation: active summon codes at columns 233..244.
            code = int(obs[slot, LEGEND_BATTLE_OBS + 8 + (action - LEGEND_CAST_SUMMON) // TILE_COUNT])
            state = hashlib.blake2b(public_key(obs[slot], legal[slot]), digest_size=16).hexdigest()
            battle[1][code] += 1
            battle[2][code, int(obs[slot, 6]), int(obs[slot, 7])] += 1
            battle[3][state, action] += 1

    def report(self, rows):
        flagged, traces = Counter(), []
        for row in rows:
            battles = []
            for index, (decisions, counts, budgets, repeats) in self.battles[row["seed"]].items():
                battles.append(dict(battle=index, decisions=decisions, summon_code_counts=dict(counts),
                                    max_same_summon=max(counts.values(), default=0),
                                    max_same_summon_turn_budget=max(budgets.values(), default=0),
                                    max_exact_public_state_action=max(repeats.values(), default=0)))
            same = any(b["max_same_summon"] >= 60 for b in battles)
            free = any(b["max_same_summon_turn_budget"] >= 60 or b["max_exact_public_state_action"] > 1
                       for b in battles)
            flagged["same_summon_60_plus_candidates"] += same
            flagged["free_summon_loop_candidates"] += free
            flagged["truncated_episodes"] += row["truncated"]
            if same or free or row["truncated"]:
                traces.append(dict(**row, battles=battles, same_summon_60_plus_candidate=same,
                                   free_summon_loop_candidate=free))
        return dict(campaigns=len(rows), **flagged, traces=traces,
                    method="Audit every live battle. Flag 60 casts of one summon code in a battle, "
                           "60 casts of one code with unchanged turn and action budget, or a "
                           "repeated exact public observation/mask/summon action. Include traces "
                           "for flagged and truncated campaigns.")


def evaluate_search(model, payload, seeds, config, kwargs, infer=None, recorder=None):
    slots = min(config.batch_size, len(seeds))
    capacity = slots * min(config.k, config.sims)
    if infer is None:
        infer = Inference(model, config.device, config.batch_size)
    audit = SummonAudit() if recorder is None else None
    # The real and scratch batches are stepped serially, but cap the sum of
    # their rayon pools at the requested budget as well.
    kwargs = dict(kwargs, workers=max(1, config.workers // 2))
    with Batch(np.zeros(capacity, dtype=np.uint64), workers=max(1, config.workers - kwargs["workers"]),
               scenario="legend-full-random") as scratch:
        advisor = Advisor(scratch, capacity, infer, Reward.from_checkpoint(payload), config, recorder)
        summary, rows = evaluate_campaigns(model, seeds, **kwargs, select_actions=advisor.select,
                                           on_decision=None if audit is None else audit.record,
                                           on_transition=None if recorder is None else recorder.transition)
    data = dict(advisor.stats)
    data["mean_ms_per_searched_decision"] = 1000 * data.get("search_seconds", 0) / max(1, data.get("searched_decisions", 0))
    summary.update(greedy=False, search_expansions=data.get("leaf_evaluations", 0), search=data)
    if audit is not None:
        summary["summon_audit"] = audit.report(rows)
    return summary, rows
