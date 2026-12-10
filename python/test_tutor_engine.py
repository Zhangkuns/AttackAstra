"""CPU tests for the tutor contract adapter and the tutor engine.

Covers, in the order the brief lists them:

* every rejection path of :mod:`tutor_contract` (unknown keys, illegal actions,
  non-finite or out-of-range probabilities, visit shares, ``q`` vs
  ``unsearched``, severity bands, negative latency),
* Intuition on real archived rows (``archive/exit-search-data-v1``), including
  an independent torch reference for the renormalised top-3 mass,
* the unavailable-Coach degradation (no snapshot -> ``coach_unavailable``),
* illegal-mask rejection,
* the top-3 probability semantics (renormalised over legal actions; the three
  entries need not sum to one),
* the full Coach aggregation and Blunder comparison over a deterministic fake
  simulator, because Track A's snapshot bridge is not in ``libastrals_sim`` yet.

Pure CPU.  Run with::

    PYTHONPATH=python OMP_NUM_THREADS=2 .venv/bin/python -m unittest python/test_tutor_engine.py
"""

from __future__ import annotations

import json
import math
import unittest
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

import tutor_contract as contract
import tutor_engine as engine

REPO = Path(__file__).resolve().parents[1]
ARCHIVE = REPO / ".local/offline-training/p7-p2-ablation/archive/exit-search-data-v1"
CHECKPOINT = REPO / ".local/offline-training/p7-p2-ablation/p2-struct-anneal-100m/best.pt"
#: Track B's fp32 artifact: the shipping backend and the default here too.
ONNX_POLICY = REPO / ".local/mod-tutor/p2-struct-anneal-100m-policy-fp32.onnx"
#: Track C's critic companion graph: the Coach leaf value.  Optional for
#: Intuition, mandatory for Coach (see ``python/export_tutor_critic.py``).
ONNX_CRITIC = REPO / ".local/mod-tutor/p2-struct-anneal-100m-critic-fp32.onnx"
SHARD = ARCHIVE / "shard-00000.npz"

#: A real battle row whose top-3 policy mass is only ~0.63, so the "only the top
#: three are reported" semantics are actually observable.  Measured over the
#: first 400 rows of ``shard-00000.npz``: 36 of 253 wide-mask rows sit below
#: 0.9, and this is the widest mask among the low-mass battle rows.
LOW_MASS_ROW = 322


# ---------------------------------------------------------------------------
# fixtures


def archived_rows(count: int = 24) -> dict:
    """A small, real slice of ``legend-exit-v1`` rows.

    Returns the arrays the tests need: obs, dense preview, packed legal bits,
    the recorded action, and the phase.
    """
    data = np.load(SHARD, allow_pickle=False)
    offsets = data["preview_row_offsets"]
    rows = np.arange(count)
    preview = np.zeros((count, engine.ACTION_COUNT, engine.PREVIEW_DIM), dtype=np.int16)
    for index, row in enumerate(rows):
        start, end = int(offsets[row]), int(offsets[row + 1])
        preview[index, data["preview_actions"][start:end].astype(np.int64)] = data["preview_vals"][
            start:end
        ]
    return {
        "obs": data["obs"][rows].astype(np.int64),
        "preview": preview,
        "legal": data["legal_packed"][rows].copy(),
        "action": data["action"][rows].astype(np.int64),
        "is_battle": data["is_battle"][rows].copy(),
    }


def a_battle_row(minimum_legal: int = 3) -> int:
    """Index of a real battle row with at least ``minimum_legal`` legal actions."""
    data = np.load(SHARD, allow_pickle=False)
    for row in range(len(data["action"])):
        if not data["is_battle"][row]:
            continue
        legal = np.unpackbits(data["legal_packed"][row], bitorder="big").astype(bool)
        if int(legal.sum()) >= minimum_legal:
            return row
    raise AssertionError("no battle row with enough legal actions in the archive shard")

def row_arrays(index: int) -> tuple[np.ndarray, bytes, np.ndarray]:
    """``(obs, packed legal bits, dense preview)`` for one archived row."""
    data = np.load(SHARD, allow_pickle=False)
    offsets = data["preview_row_offsets"]
    start, end = int(offsets[index]), int(offsets[index + 1])
    preview = np.zeros((engine.ACTION_COUNT, engine.PREVIEW_DIM), dtype=np.int16)
    preview[data["preview_actions"][start:end].astype(np.int64)] = data["preview_vals"][start:end]
    return data["obs"][index].astype(np.int64), data["legal_packed"][index].tobytes(), preview


# ---------------------------------------------------------------------------
# a deterministic fake simulator and backend for the Coach paths
#
# The search logic (halving budget, world seeding, leaf expansion, backup,
# visit share, q) is exercised for real here; only the environment is fake.
# Track A's bridge replaces the environment, not the search.


FAKE_CODES = (1, 7, 9)  # Acolyte, Gladiator, Oracle in catalog-code order
FAKE_JOBS = (2, 3, 8)  # CHAMPION_JOB_CODES[code] -> tile job field
HERO_TILES = (10, 11, 12)
BOSS_TILE = 20
FLANK_TILE = 19
MAX_TURNS = 6


@dataclass
class FakeState:
    boss_hp: int = 12
    hero_hp: list[int] = field(default_factory=lambda: [4, 4, 4])
    turn: int = 0
    xp: int = 0
    region: int = 0
    encounter: int = 0
    phase: int = engine.BATTLE

    def copy(self) -> "FakeState":
        return FakeState(self.boss_hp, list(self.hero_hp), self.turn, self.xp,
                         self.region, self.encounter, self.phase)


def fake_obs(state: FakeState) -> np.ndarray:
    """A 448-field observation in the real layout, for a synthetic position."""
    obs = np.zeros(engine.OBS_SIZE, dtype=np.int16)
    obs[0] = state.phase
    obs[1] = state.region
    obs[2] = state.encounter
    obs[3] = 0
    obs[4] = state.xp
    obs[5] = 1
    obs[6] = state.turn
    obs[7] = sum(1 for hp in state.hero_hp if hp > 0)
    for slot in range(31):
        obs[8 + slot * 7] = slot % 6  # x
        obs[8 + slot * 7 + 1] = slot // 6  # y
    for hero, tile in enumerate(HERO_TILES):
        if state.hero_hp[hero] > 0:
            obs[8 + tile * 7 + 3] = FAKE_JOBS[hero]
            obs[8 + tile * 7 + 4] = state.hero_hp[hero]
            obs[8 + tile * 7 + 5] = 4
    if state.boss_hp > 0:
        obs[8 + BOSS_TILE * 7 + 3] = 13  # first enemy job code
        obs[8 + BOSS_TILE * 7 + 4] = state.boss_hp
        obs[8 + BOSS_TILE * 7 + 5] = 12
    obs[225:228] = FAKE_CODES
    obs[228] = 1
    obs[6] = state.turn
    return obs


def fake_legal(state: FakeState) -> np.ndarray:
    """End turn, plus each living hero attacking the boss tile or the flank."""
    legal = np.zeros(engine.ACTION_COUNT, dtype=bool)
    if state.phase != engine.BATTLE:
        legal[94] = True  # camp continue
        return legal
    legal[0] = True
    for hero in range(3):
        if state.hero_hp[hero] > 0:
            legal[1 + hero * 31 + BOSS_TILE] = True
            legal[1 + hero * 31 + FLANK_TILE] = True
    return legal


def fake_legal_bits(state: FakeState) -> bytes:
    return engine.pack_legal(fake_legal(state))


class FakeBranch(engine.SimulatorBranch):
    def __init__(self, states: list[FakeState], seeds: list[int]):
        self.states = states
        self.seeds = seeds
        self.rows = len(states)
        self.obs = np.zeros((self.rows, engine.OBS_SIZE), dtype=np.int16)
        self.legal = np.zeros((self.rows, engine.ACTION_COUNT), dtype=bool)
        self.result = np.zeros((self.rows, 4), dtype=np.int8)
        self.refresh()

    def refresh(self) -> None:
        for row, state in enumerate(self.states):
            self.obs[row] = fake_obs(state)
            self.legal[row] = fake_legal(state)
        self.result.fill(0)

    def observe(self):
        return self.obs, self.legal

    def step(self, actions):
        self.result.fill(0)
        for row, action in enumerate(actions):
            state = self.states[row]
            seed = self.seeds[row]
            action = int(action)
            if not fake_legal(state)[action]:
                self.result[row, 3] = engine.STATUS_ILLEGAL
                continue
            if action == 0 or action == 94:
                state.turn += 1
                if all(hp <= 0 for hp in state.hero_hp):
                    pass
                else:
                    victim = max(range(3), key=lambda h: state.hero_hp[h])
                    state.hero_hp[victim] = max(0, state.hero_hp[victim] - 1)
            else:
                hero, tile = (action - 1) // 31, (action - 1) % 31
                # The world seed decides whether the blow lands cleanly; that is
                # what makes different root actions score differently.
                swing = (seed >> 8) % 3
                damage = (4 if tile == BOSS_TILE else 2) + swing - (1 if state.turn > 2 else 0)
                state.boss_hp = max(0, state.boss_hp - max(1, damage))
                state.hero_hp[hero] = max(0, state.hero_hp[hero] - 1)
            if state.boss_hp <= 0:
                state.phase = engine.CAMP
                state.xp += 10
                self.result[row, 0] = 1  # native reward
                self.result[row, 1] = 1  # terminated
            elif all(hp <= 0 for hp in state.hero_hp):
                state.phase = engine.DEFEAT
                self.result[row, 0] = -1
                self.result[row, 1] = 1
            elif state.turn >= MAX_TURNS:
                self.result[row, 2] = 1  # truncated
            self.obs[row] = fake_obs(state)
            self.legal[row] = fake_legal(state)
        return self.obs, self.legal, self.result

    def close(self) -> None:
        pass


class FakeSimulator(engine.Simulator):
    """Restores a fake position from a (deliberately opaque) snapshot token."""

    def __init__(self, state: FakeState):
        self.state = state
        self.closed = False

    def fork(self, lane_seeds):
        return FakeBranch([self.state.copy() for _ in lane_seeds], [int(s) for s in lane_seeds])

    def close(self) -> None:
        self.closed = True


class FakeBridge:
    """``snapshot_bridge.restore(bytes) -> Simulator``, as the engine expects."""

    def __init__(self, state: FakeState):
        self.state = state
        self.restored = 0
        self.sources: list[FakeSimulator] = []

    def restore(self, snapshot: bytes) -> FakeSimulator:
        if not snapshot:
            raise engine.EngineError("empty snapshot")
        self.restored += 1
        source = FakeSimulator(self.state.copy())
        self.sources.append(source)
        return source


class FakeBackend(engine.PolicyBackend):
    """Deterministic backend whose critic values follow the fake board.

    Logits come from a fixed hash of the observation so the policy is stable
    across runs; critic values track the boss health, which is exactly the
    signal the search must exploit.
    """

    name = "fake"

    def __init__(self):
        self.calls = 0

    def forward(self, obs, legal, preview):
        self.calls += 1
        scores = np.full(engine.ACTION_COUNT, -1.0e4, dtype=np.float64)
        for action in np.flatnonzero(legal):
            # Prefer attacking the boss, then the flank, then anything else.
            tile = (int(action) - 1) % 31 if 0 < int(action) < 94 else -1
            bonus = 2.0 if tile == BOSS_TILE else (1.0 if tile == FLANK_TILE else 0.0)
            scores[action] = bonus + 0.01 * ((int(action) * 37) % 7)
        campaign = 0.40 + 0.02 * float(obs[6])
        battle = 0.50 - 0.05 * float(obs[6])
        return scores, campaign, battle

    def critic_values(self, obs, legal, preview):
        boss_hp = float(obs[8 + BOSS_TILE * 7 + 4])
        value = (12.0 - boss_hp) / 12.0 - 0.25  # -0.25 .. 0.75, both signs used
        return value, value * 0.5


def fake_state(region: int = 3, encounter: int = 2) -> FakeState:
    return FakeState(region=region, encounter=encounter)


# ---------------------------------------------------------------------------
# contract: policy


class PolicyContractTests(unittest.TestCase):
    def payload(self, **overrides):
        base = {
            "actions": [
                {"action": 37, "prob": 0.412, "label": "Acolyte -> (3,4)"},
                {"action": 52, "prob": 0.221, "label": "Gladiator -> (1,2)"},
                {"action": 11, "prob": 0.143, "label": "Oracle -> (5,0)"},
            ],
            "value_campaign": 0.61,
            "value_battle": 0.22,
            "latency_ms": 11.4,
            "truncated": False,
        }
        base.update(overrides)
        return base

    def test_canonical_result_round_trips(self):
        result = contract.validate_policy(self.payload())
        self.assertEqual(list(result), ["actions", "value_campaign", "value_battle",
                                       "latency_ms", "truncated"])
        self.assertIsInstance(result["actions"][0]["action"], int)
        self.assertIsInstance(result["actions"][0]["prob"], float)
        text = contract.dumps(result)
        self.assertEqual(json.loads(text), result)
        self.assertNotIn("NaN", text)

    def test_rejects_unknown_key(self):
        payload = self.payload()
        payload["win_rate"] = 0.9  # contract 2.1: never call prob a win rate
        with self.assertRaisesRegex(contract.ContractError, "unknown key"):
            contract.validate_policy(payload)
        payload = self.payload()
        payload["actions"][1]["visits"] = 0.5  # coach-only field in a policy object
        with self.assertRaisesRegex(contract.ContractError, "unknown key"):
            contract.validate_policy(payload)

    def test_rejects_missing_key(self):
        payload = self.payload()
        del payload["value_battle"]
        with self.assertRaisesRegex(contract.ContractError, "missing required key"):
            contract.validate_policy(payload)
        payload = self.payload()
        del payload["actions"][2]["label"]
        with self.assertRaisesRegex(contract.ContractError, "missing required key"):
            contract.validate_policy(payload)

    def test_rejects_illegal_action_ids(self):
        for bad in (592, 1000, -1, 2.0, "37", True):
            payload = self.payload()
            payload["actions"][0]["action"] = bad
            with self.assertRaises(contract.ContractError, msg=f"accepted action {bad!r}"):
                contract.validate_policy(payload)

    def test_rejects_probability_outside_unit_interval(self):
        for bad in (1.0001, -0.001, 2.5):
            payload = self.payload()
            payload["actions"][0]["prob"] = bad
            with self.assertRaises(contract.ContractError, msg=f"accepted prob {bad}"):
                contract.validate_policy(payload)

    def test_rejects_non_finite_probability(self):
        for bad in (float("nan"), float("inf"), float("-inf")):
            payload = self.payload()
            payload["actions"][0]["prob"] = bad
            with self.assertRaises(contract.ContractError, msg=f"accepted prob {bad}"):
                contract.validate_policy(payload)

    def test_rejects_non_numeric_probability(self):
        for bad in ("0.4", None, [0.4]):
            payload = self.payload()
            payload["actions"][0]["prob"] = bad
            with self.assertRaises(contract.ContractError):
                contract.validate_policy(payload)

    def test_rejects_broken_rank_order(self):
        payload = self.payload()
        payload["actions"][0]["prob"] = 0.2
        payload["actions"][1]["prob"] = 0.5
        with self.assertRaisesRegex(contract.ContractError, "rank order"):
            contract.validate_policy(payload)

    def test_rejects_duplicate_actions(self):
        payload = self.payload()
        payload["actions"][2]["action"] = 37
        with self.assertRaisesRegex(contract.ContractError, "duplicate action"):
            contract.validate_policy(payload)

    def test_rejects_impossible_probability_sum(self):
        payload = self.payload()
        payload["actions"][0]["prob"] = 0.9
        payload["actions"][1]["prob"] = 0.8
        payload["actions"][2]["prob"] = 0.7
        with self.assertRaisesRegex(contract.ContractError, "sum to"):
            contract.validate_policy(payload)

    def test_rejects_wrong_entry_count(self):
        payload = self.payload()
        payload["actions"] = []
        with self.assertRaisesRegex(contract.ContractError, "1..3 ranked entries"):
            contract.validate_policy(payload)
        payload = self.payload()
        payload["actions"] = [{"action": i, "prob": 0.1, "label": f"a{i}"} for i in range(4)]
        with self.assertRaisesRegex(contract.ContractError, "1..3 ranked entries"):
            contract.validate_policy(payload)

    def test_rejects_negative_or_non_finite_latency(self):
        for bad in (-1.0, -0.001, float("nan"), float("inf")):
            payload = self.payload(**{"latency_ms": bad})
            with self.assertRaises(contract.ContractError, msg=f"accepted latency {bad}"):
                contract.validate_policy(payload)

    def test_rejects_non_boolean_truncated(self):
        for bad in (0, 1, "false", None):
            payload = self.payload(truncated=bad)
            with self.assertRaises(contract.ContractError):
                contract.validate_policy(payload)

    def test_rejects_value_outside_unit_interval(self):
        for key in ("value_campaign", "value_battle"):
            for bad in (1.5, -0.1, float("nan")):
                payload = self.payload(**{key: bad})
                with self.assertRaises(contract.ContractError, msg=f"accepted {key}={bad}"):
                    contract.validate_policy(payload)

    def test_rejects_empty_label(self):
        payload = self.payload()
        payload["actions"][0]["label"] = ""
        with self.assertRaisesRegex(contract.ContractError, "must not be empty"):
            contract.validate_policy(payload)

    def test_rejects_non_object(self):
        for bad in ([], "policy", 3, None):
            with self.assertRaises(contract.ContractError):
                contract.validate_policy(bad)

    def test_check_against_mask_rejects_illegal_top3(self):
        result = contract.validate_policy(self.payload())
        legal = np.zeros(engine.ACTION_COUNT, dtype=bool)
        legal[[37, 52]] = True  # action 11 is not legal
        with self.assertRaisesRegex(contract.ContractError, "illegal under the mask"):
            contract.check_against_mask(result, legal)
        legal[11] = True
        contract.check_against_mask(result, legal)

    def test_check_against_mask_rejects_wrong_width(self):
        result = contract.validate_policy(self.payload())
        with self.assertRaisesRegex(contract.ContractError, "592 entries"):
            contract.check_against_mask(result, np.ones(10, dtype=bool))


# ---------------------------------------------------------------------------
# contract: coach


class CoachContractTests(unittest.TestCase):
    def payload(self, **overrides):
        base = {
            "actions": [
                {"action": 37, "prob": 0.412, "label": "a", "visits": 0.58, "q": 0.71},
                {"action": 52, "prob": 0.221, "label": "b", "visits": 0.30, "q": -0.12},
                {"action": 11, "prob": 0.143, "label": "c", "visits": 0.12,
                 "q": None, "unsearched": True},
            ],
            "pv": [{"action": 37, "label": "a"}, {"action": 52, "label": "b"}],
            "sims": 128,
            "latency_ms": 640.0,
            "value_kind": "search_q",
            "value_note": "relative strength in [-1,1]; not a calibrated win rate",
        }
        base.update(overrides)
        return base

    def test_canonical_result_round_trips(self):
        result = contract.validate_coach(self.payload())
        self.assertEqual(len(result["actions"]), 3)
        self.assertIsNone(result["actions"][2]["q"])
        self.assertTrue(result["actions"][2]["unsearched"])
        self.assertFalse(result["coach_unavailable"])
        self.assertEqual(json.loads(contract.dumps(result)), result)

    def test_rejects_unknown_key(self):
        payload = self.payload()
        payload["actions"][0]["pv"] = []  # pv belongs to the object, not the entry
        with self.assertRaisesRegex(contract.ContractError, "unknown key"):
            contract.validate_coach(payload)
        payload = self.payload()
        payload["win_probability"] = 0.7
        with self.assertRaisesRegex(contract.ContractError, "unknown key"):
            contract.validate_coach(payload)

    def test_rejects_null_q_without_unsearched(self):
        payload = self.payload()
        payload["actions"][2].pop("unsearched")
        with self.assertRaisesRegex(contract.ContractError, "unsearched is false"):
            contract.validate_coach(payload)

    def test_rejects_unsearched_with_a_q_value(self):
        payload = self.payload()
        payload["actions"][2]["q"] = 0.4
        payload["actions"][2]["unsearched"] = True
        with self.assertRaisesRegex(contract.ContractError, "unsearched is true"):
            contract.validate_coach(payload)

    def test_rejects_q_outside_minus_one_to_one(self):
        for bad in (1.01, -1.01, 12.0, float("nan")):
            payload = self.payload()
            payload["actions"][0]["q"] = bad
            with self.assertRaises(contract.ContractError, msg=f"accepted q {bad}"):
                contract.validate_coach(payload)

    def test_rejects_visit_share_outside_unit_interval(self):
        for bad in (1.2, -0.1, float("nan")):
            payload = self.payload()
            payload["actions"][0]["visits"] = bad
            with self.assertRaises(contract.ContractError, msg=f"accepted visits {bad}"):
                contract.validate_coach(payload)

    def test_rejects_visit_shares_summing_above_one(self):
        payload = self.payload()
        for entry in payload["actions"]:
            entry["visits"] = 0.5
        with self.assertRaisesRegex(contract.ContractError, "visits values sum"):
            contract.validate_coach(payload)

    def test_rejects_full_result_without_a_searched_edge(self):
        payload = self.payload()
        for entry in payload["actions"]:
            entry["q"] = None
            entry["unsearched"] = True
        with self.assertRaisesRegex(contract.ContractError, "at least one searched edge"):
            contract.validate_coach(payload)

    def test_rejects_zero_sims_on_a_full_result(self):
        payload = self.payload(sims=0)
        with self.assertRaisesRegex(contract.ContractError, "at least one simulation"):
            contract.validate_coach(payload)

    def test_rejects_wrong_value_kind(self):
        payload = self.payload(value_kind="win_probability")
        with self.assertRaisesRegex(contract.ContractError, "must be 'search_q'"):
            contract.validate_coach(payload)
        degraded = contract.coach_unavailable_result(
            [{"action": 37, "prob": 0.5, "label": "a"}], latency_ms=1.0, value_note="n"
        )
        degraded["value_kind"] = "search_q"
        with self.assertRaisesRegex(contract.ContractError, "must be 'policy_prob'"):
            contract.validate_coach(degraded)

    def test_rejects_empty_pv_on_a_full_result(self):
        payload = self.payload(pv=[])
        with self.assertRaisesRegex(contract.ContractError, "principal variation"):
            contract.validate_coach(payload)

    def test_rejects_duplicate_pv_actions_and_overlong_pv(self):
        payload = self.payload(pv=[{"action": 37, "label": "a"}, {"action": 37, "label": "b"}])
        with self.assertRaisesRegex(contract.ContractError, "duplicate action"):
            contract.validate_coach(payload)
        payload = self.payload(pv=[{"action": a, "label": "x"} for a in (1, 2, 3, 4)])
        with self.assertRaisesRegex(contract.ContractError, "at most 3 moves"):
            contract.validate_coach(payload)

    def test_rejects_negative_latency(self):
        with self.assertRaisesRegex(contract.ContractError, "non-negative"):
            contract.validate_coach(self.payload(latency_ms=-5.0))

    def test_degraded_result_is_policy_only(self):
        degraded = contract.coach_unavailable_result(
            [{"action": 37, "prob": 0.5, "label": "a"},
             {"action": 52, "prob": 0.3, "label": "b"}],
            latency_ms=12.5,
            value_note="policy mass only",
        )
        self.assertTrue(degraded["coach_unavailable"])
        self.assertEqual(degraded["sims"], 0)
        self.assertEqual(degraded["pv"], [])
        for entry in degraded["actions"]:
            self.assertNotIn("visits", entry)
            self.assertNotIn("q", entry)
        self.assertEqual(json.loads(contract.dumps(degraded)), degraded)

    def test_degraded_result_rejects_invented_visits(self):
        degraded = contract.coach_unavailable_result(
            [{"action": 37, "prob": 0.5, "label": "a"}], latency_ms=1.0, value_note="n"
        )
        degraded["actions"][0]["visits"] = 0.7
        with self.assertRaisesRegex(contract.ContractError, "unknown key"):
            contract.validate_coach(degraded)

    def test_degraded_result_rejects_nonzero_sims(self):
        degraded = contract.coach_unavailable_result(
            [{"action": 37, "prob": 0.5, "label": "a"}], latency_ms=1.0, value_note="n"
        )
        degraded["sims"] = 32
        with self.assertRaisesRegex(contract.ContractError, "must report 0 simulations"):
            contract.validate_coach(degraded)


# ---------------------------------------------------------------------------
# contract: blunder


class BlunderContractTests(unittest.TestCase):
    """Contract 2.3.  ``severity`` bands on ``delta_raw``, not ``delta_q``."""

    def payload(self, **overrides):
        base = {
            "chosen": 52, "best": 37, "delta_raw": 0.05, "delta_q": 0.049958,
            "severity": "minor", "pv": [{"action": 37, "label": "a"}],
        }
        base.update(overrides)
        return base

    def test_canonical_result_round_trips(self):
        result = contract.blunder_result(
            chosen=52, best=37, delta_raw=0.05,
            pv=[{"action": 37, "label": "a"}, {"action": 52, "label": "b"}],
        )
        self.assertEqual(result["severity"], "minor")
        self.assertAlmostEqual(result["delta_q"], 0.049958, places=5)  # tanh(0.05)
        self.assertEqual(json.loads(contract.dumps(result)), result)

    def test_delta_raw_is_required(self):
        """Severity bands on the linear gap, so delta_raw cannot be omitted."""
        payload = {
            "chosen": 52, "best": 37, "delta_q": 0.2, "severity": "major",
            "pv": [{"action": 37, "label": "a"}],
        }
        with self.assertRaisesRegex(contract.ContractError, "missing required key.*delta_raw"):
            contract.validate_blunder(payload)

    def test_contract_section_2_3_example_is_major_by_delta_raw(self):
        """The doc's 0.18 example: the threshold rule is authoritative.

        An earlier draft paired ``delta_q: 0.18`` with ``severity: "minor"``
        while the rule on the next line says ``major >= 0.10``.  The rule wins,
        and severity is evaluated on ``delta_raw`` so that the compression of
        ``q = tanh(mean)`` cannot move a position between bands.
        """
        inconsistent = self.payload(delta_raw=0.18, delta_q=0.18, severity="minor")
        with self.assertRaisesRegex(contract.ContractError, "contradicts delta_raw"):
            contract.validate_blunder(inconsistent)
        self.assertEqual(contract.severity_for_delta(0.18), "major")
        self.assertEqual(
            contract.validate_blunder(
                self.payload(delta_raw=0.18, delta_q=0.178, severity="major"))["severity"],
            "major",
        )

    def test_severity_is_read_from_delta_raw_not_delta_q(self):
        """The reason the field exists: tanh squeezes large raw gaps.

        ``delta_q`` is monotone but not linear, so a band on it would mean a
        different raw gap mid-range than at the extremes.
        """
        self.assertEqual(contract.validate_blunder(
            self.payload(delta_raw=0.01, delta_q=0.009999, severity="none"))["severity"],
            "none")
        # A big raw gap compresses to a modest q but is still `major`.
        self.assertEqual(contract.validate_blunder(
            self.payload(delta_raw=0.9, delta_q=0.716, severity="major"))["severity"],
            "major")
        # delta_q alone would be `major`; delta_raw says otherwise, and wins.
        with self.assertRaisesRegex(contract.ContractError, "contradicts delta_raw"):
            contract.validate_blunder(
                self.payload(delta_raw=0.02, delta_q=0.18, severity="major"))

    def test_severity_bands_are_exact(self):
        self.assertEqual(contract.severity_for_delta(0.0), "none")
        self.assertEqual(contract.severity_for_delta(0.0299), "none")
        self.assertEqual(contract.severity_for_delta(0.03), "minor")
        self.assertEqual(contract.severity_for_delta(0.0999), "minor")
        self.assertEqual(contract.severity_for_delta(0.10), "major")
        self.assertEqual(contract.severity_for_delta(1.5), "major")
        self.assertEqual(contract.severity_for_delta(2.8), "major")  # raw scale top

    def test_severity_rejects_negative_or_non_finite_delta(self):
        for bad in (-0.01, float("nan"), float("inf")):
            with self.assertRaises(contract.ContractError, msg=f"accepted delta {bad}"):
                contract.severity_for_delta(bad)

    def test_rejects_severity_that_contradicts_delta_raw(self):
        with self.assertRaisesRegex(contract.ContractError, "contradicts delta_raw"):
            contract.validate_blunder(self.payload(delta_raw=0.5, delta_q=0.46, severity="none"))

    def test_rejects_unknown_severity(self):
        with self.assertRaisesRegex(contract.ContractError, "not one of"):
            contract.validate_blunder(self.payload(severity="catastrophic"))

    def test_rejects_negative_delta_raw_or_out_of_band_delta_q(self):
        with self.assertRaisesRegex(contract.ContractError, "delta_raw: must be non-negative"):
            contract.validate_blunder(self.payload(delta_raw=-0.01))
        with self.assertRaisesRegex(contract.ContractError, "outside \\[-1, 1\\]"):
            contract.validate_blunder(self.payload(delta_q=1.5))
        for bad in (float("nan"), float("inf")):
            with self.assertRaises(contract.ContractError, msg=f"accepted delta_raw {bad}"):
                contract.validate_blunder(self.payload(delta_raw=bad))

    def test_rejects_illegal_ids_and_unknown_keys(self):
        with self.assertRaises(contract.ContractError):
            contract.validate_blunder(self.payload(chosen=592))
        with self.assertRaisesRegex(contract.ContractError, "unknown key"):
            contract.validate_blunder(self.payload(win_loss_swing=0.3))

    def test_degraded_requires_null_best_deltas_and_severity(self):
        result = contract.blunder_unavailable_result(chosen=52)
        self.assertTrue(result["coach_unavailable"])
        for key in ("best", "delta_raw", "delta_q", "severity"):
            self.assertIsNone(result[key], key)
        self.assertEqual(json.loads(contract.dumps(result)), result)
        for key, value in (("best", 37), ("delta_raw", 0.5), ("delta_q", 0.46),
                           ("severity", "major")):
            with self.assertRaisesRegex(contract.ContractError, "must be null"):
                contract.validate_blunder(dict(result, **{key: value}))


# ---------------------------------------------------------------------------
# contract: mask decode and dispatch


class MaskAndDispatchTests(unittest.TestCase):
    def test_decode_legal_bits(self):
        raw = bytes(range(74))
        self.assertEqual(contract.decode_legal_bits(raw), raw)
        self.assertEqual(contract.decode_legal_bits(bytearray(raw)), raw)
        self.assertEqual(contract.decode_legal_bits(list(raw)), raw)
        with self.assertRaisesRegex(contract.ContractError, "74 bytes"):
            contract.decode_legal_bits(raw[:-1])
        with self.assertRaisesRegex(contract.ContractError, "74 bytes"):
            contract.decode_legal_bits(b"")

    def test_msb_order_makes_every_archived_chosen_action_legal(self):
        """The bit-order claim Track A verified, restated on our own decode.

        MSB-first: 100% of recorded actions legal.  LSB-first: a small fraction.
        If ``unpack_legal`` ever flipped, this test would fail loudly.
        """
        data = np.load(SHARD, allow_pickle=False)
        rows = slice(0, 300)
        actions = data["action"][rows].astype(np.int64)
        packed = data["legal_packed"][rows]
        msb = np.unpackbits(packed, axis=1, bitorder="big").astype(bool)
        lsb = np.unpackbits(packed, axis=1, bitorder="little").astype(bool)
        positions = np.arange(len(actions))
        self.assertTrue(msb[positions, actions].all(), "MSB decode lost a chosen action")
        self.assertLess(lsb[positions, actions].mean(), 0.5, "LSB decode unexpectedly matched")
        for index in range(len(actions)):
            np.testing.assert_array_equal(engine.unpack_legal(packed[index]), msb[index])

    def test_bit_order_is_big_endian(self):
        """Byte/bit arithmetic of the packed form, on hand-built masks."""
        legal = np.zeros(engine.ACTION_COUNT, dtype=bool)
        legal[[0, 7, 8, 591]] = True
        bits = contract.decode_legal_bits(engine.pack_legal(legal))
        self.assertEqual(bits[0], 0b10000001)  # actions 0 and 7
        self.assertEqual(bits[1], 0b10000000)  # action 8
        self.assertEqual(bits[73], 0b00000001)  # action 591 (7 + 73*8)
        np.testing.assert_array_equal(engine.unpack_legal(bits), legal)

    def test_validate_dispatch(self):
        policy = contract.validate("policy", {
            "actions": [{"action": 1, "prob": 1.0, "label": "a"}],
            "value_campaign": 0.5, "value_battle": 0.5, "latency_ms": 1.0, "truncated": True,
        })
        self.assertEqual(policy["actions"][0]["prob"], 1.0)
        with self.assertRaisesRegex(contract.ContractError, "unknown mode"):
            contract.validate("tutor", {})

    def test_dumps_refuses_nan(self):
        with self.assertRaises(contract.ContractError):
            contract.dumps({"x": float("nan")})


# ---------------------------------------------------------------------------
# engine: Intuition on real rows


class IntuitionRealRowTests(unittest.TestCase):
    """Intuition over the real ONNX artifact Track B shipped."""

    @classmethod
    def setUpClass(cls):
        cls.rows = archived_rows(32)
        cls.engine = engine.TutorEngine(
            engine.TutorConfig(model_path=ONNX_POLICY, threads=4)
        ).tutor_init()

    @classmethod
    def tearDownClass(cls):
        cls.engine.close()

    def test_backend_is_the_shipped_onnx_graph(self):
        self.assertEqual(self.engine.backend.name, "onnx")

    def test_every_archived_row_validates_and_is_legal(self):
        for index in range(len(self.rows["obs"])):
            obs = self.rows["obs"][index]
            legal = engine.unpack_legal(self.rows["legal"][index])
            if not legal.any():
                continue
            result = self.engine.tutor_policy(obs, self.rows["legal"][index],
                                              self.rows["preview"][index])
            contract.validate_policy(result)
            contract.check_against_mask(result, legal)
            self.assertGreaterEqual(len(result["actions"]), 1)
            self.assertLessEqual(len(result["actions"]), 3)
            self.assertEqual(result["truncated"], len(result["actions"]) < 3)
            self.assertLessEqual(sum(e["prob"] for e in result["actions"]), 1.0)
            self.assertGreaterEqual(result["latency_ms"], 0.0)
            self.assertTrue(0.0 <= result["value_campaign"] <= 1.0)
            self.assertTrue(0.0 <= result["value_battle"] <= 1.0)

    def test_top3_matches_an_independent_reference(self):
        """The engine's mass must equal a plain masked softmax over the model.

        This pins the semantics of contract 2.1: renormalise over the *legal*
        set, then report the three largest.  If someone renormalised over the
        top three instead, the numbers would still sum to one but every
        individual probability would be wrong.  The reference is recomputed from
        the raw ONNX logits, so this also checks that ``softmax_legal`` does not
        quietly disagree with the exported graph.
        """
        for index in range(0, len(self.rows["obs"]), 3):
            legal = engine.unpack_legal(self.rows["legal"][index])
            if legal.sum() < 8:
                continue
            result = self.engine.tutor_policy(
                self.rows["obs"][index], self.rows["legal"][index], self.rows["preview"][index]
            )
            logits, _campaign, _battle = self.engine.backend.forward(
                self.rows["obs"][index].astype(np.int64), legal, self.rows["preview"][index]
            )
            masked = np.where(legal, logits.astype(np.float64), -np.inf)
            reference = np.exp(masked - masked[legal].max())
            reference /= reference.sum()
            expected = sorted(((int(a), float(reference[a])) for a in np.flatnonzero(legal)),
                              key=lambda pair: -pair[1])[:3]
            self.assertEqual([e["action"] for e in result["actions"]], [a for a, _ in expected])
            for got, (_action, want) in zip(result["actions"], expected):
                self.assertAlmostEqual(got["prob"], want, places=6)
            self.assertLessEqual(sum(e["prob"] for e in result["actions"]), 1.0)

    def test_battle_rows_our_argmax_is_usually_the_recorded_action(self):
        """A light sanity check that the checkpoint is the one we think it is.

        The archive rows came from a *search* (which overrides the greedy
        policy ~8% of the time), so agreement is high but not complete.
        """
        agreements = total = 0
        for index in range(len(self.rows["obs"])):
            if not self.rows["is_battle"][index]:
                continue
            legal = engine.unpack_legal(self.rows["legal"][index])
            if not legal.any():
                continue
            result = self.engine.tutor_policy(
                self.rows["obs"][index], self.rows["legal"][index], self.rows["preview"][index]
            )
            total += 1
            agreements += int(result["actions"][0]["action"] == int(self.rows["action"][index]))
        self.assertGreater(total, 10)
        self.assertGreaterEqual(agreements / total, 0.5)


class IntuitionSemanticsTests(unittest.TestCase):
    """Contract 2.1 semantics, asserted on real rows from the shipped artifact."""

    @classmethod
    def setUpClass(cls):
        # Row 322: 60 legal actions, top-3 mass 0.627 -- the case where "only
        # the top three are reported" is actually visible in the numbers.
        cls.row = LOW_MASS_ROW
        cls.obs, cls.bits, cls.preview = row_arrays(cls.row)
        cls.engine = engine.TutorEngine(
            engine.TutorConfig(model_path=ONNX_POLICY, threads=4)
        ).tutor_init()

    @classmethod
    def tearDownClass(cls):
        cls.engine.close()

    def test_the_fixture_row_really_has_low_top3_mass(self):
        """Guard the fixture: if the archive changes, this test should say so."""
        logits, _c, _b = self.engine.backend.forward(self.obs.astype(np.int64),
                                                     engine.unpack_legal(self.bits), self.preview)
        legal = engine.unpack_legal(self.bits)
        masked = np.where(legal, logits, -np.inf)
        probabilities = np.exp(masked - masked[legal].max())
        probabilities /= probabilities.sum()
        top3 = float(np.sort(probabilities[legal])[::-1][:3].sum())
        self.assertGreater(int(legal.sum()), 20)
        self.assertLess(top3, 0.9, "row is too peaked for the truncation semantics to show")

    def test_top3_need_not_sum_to_one(self):
        legal = engine.unpack_legal(self.bits)
        self.assertGreater(int(legal.sum()), 3)
        result = self.engine.tutor_policy(self.obs, self.bits, self.preview)
        self.assertEqual(len(result["actions"]), 3)
        self.assertFalse(result["truncated"])
        total = sum(e["prob"] for e in result["actions"])
        # Renormalised over 60 legal actions and truncated to three: strictly
        # less than one, and on this row by a wide margin.
        self.assertLess(total, 0.8)
        self.assertGreater(total, 0.3)
        self.assertEqual([e["prob"] for e in result["actions"]],
                         sorted((e["prob"] for e in result["actions"]), reverse=True))

    def test_two_legal_actions_sum_to_one_and_set_truncated(self):
        legal = np.zeros(engine.ACTION_COUNT, dtype=bool)
        legal[[int(self.obs[6]) % 592, 0]] = True  # two arbitrary but legal ids
        bits = engine.pack_legal(legal)
        result = self.engine.tutor_policy(self.obs, bits, self.preview)
        self.assertEqual(len(result["actions"]), 2)
        self.assertTrue(result["truncated"])  # structurally fewer than three
        self.assertAlmostEqual(sum(e["prob"] for e in result["actions"]), 1.0, places=6)
        contract.check_against_mask(result, legal)

    def test_restricting_the_mask_renormalises_the_mass(self):
        full = engine.unpack_legal(self.bits)
        top = int(np.flatnonzero(full)[0])
        restricted = np.zeros(engine.ACTION_COUNT, dtype=bool)
        restricted[[top, int(np.flatnonzero(full)[-1])]] = True
        result = self.engine.tutor_policy(self.obs, engine.pack_legal(restricted), self.preview)
        self.assertEqual({e["action"] for e in result["actions"]}, set(np.flatnonzero(restricted)))
        self.assertAlmostEqual(sum(e["prob"] for e in result["actions"]), 1.0, places=6)

    def test_labels_are_present_and_stable(self):
        first = self.engine.tutor_policy(self.obs, self.bits, self.preview)
        second = self.engine.tutor_policy(self.obs, self.bits, self.preview)
        self.assertEqual([(e["action"], e["prob"], e["label"]) for e in first["actions"]],
                         [(e["action"], e["prob"], e["label"]) for e in second["actions"]])
        for entry in first["actions"]:
            self.assertIsInstance(entry["label"], str)
            self.assertTrue(entry["label"])


class FullCampaignMaskingTests(unittest.TestCase):
    """Replay a whole small campaign, not one hand-picked row.

    A single row cannot catch a phase-dependent masking bug: if the camp path
    forgot to mask, a battle row would still look perfect.  Track B proved that
    archived obs/preview/mask rows are byte-identical to live FFI output (281
    decisions, 0 mismatches), so replaying a real campaign is nearly free and is
    the only way to cover draft -> battle -> camp in one assertion.

    At every row:

    * every reported action is legal under that row's mask,
    * the reported probabilities are the true masked-softmax values, so the mass
      over ALL legal actions sums to 1.0 *before* top-3 truncation,
    * the three reported entries are exactly the three largest of that
      distribution,
    * ``truncated`` agrees with the number of legal actions.
    """

    @classmethod
    def setUpClass(cls):
        data = np.load(SHARD, allow_pickle=False)
        offsets = data["preview_row_offsets"]
        # Rows 0..N of shard 0 are one real campaign (256 campaigns per shard,
        # contiguous), so the slice spans draft, battle and camp decisions.
        cls.rows = 240
        cls.obs = data["obs"][: cls.rows].astype(np.int64)
        cls.legal = data["legal_packed"][: cls.rows].copy()
        cls.phases = data["obs"][: cls.rows, 0].astype(int)
        cls.preview = np.zeros((cls.rows, engine.ACTION_COUNT, engine.PREVIEW_DIM), dtype=np.int16)
        for index in range(cls.rows):
            start, end = int(offsets[index]), int(offsets[index + 1])
            cls.preview[index, data["preview_actions"][start:end].astype(np.int64)] = \
                data["preview_vals"][start:end]
        cls.engine = engine.TutorEngine(
            engine.TutorConfig(model_path=ONNX_POLICY, threads=4)).tutor_init()

    @classmethod
    def tearDownClass(cls):
        cls.engine.close()

    def test_the_slice_covers_every_live_phase(self):
        """Guard the fixture: the replay must actually exercise camp and draft."""
        seen = set(self.phases.tolist())
        self.assertIn(engine.BATTLE, seen)
        self.assertTrue(seen & {engine.CAMP, engine.DRAFT},
                        f"no camp/draft rows in the slice; phases were {sorted(seen)}")

    def test_every_row_renormalises_over_all_legal_actions(self):
        checked = {}
        for index in range(self.rows):
            legal = engine.unpack_legal(self.legal[index])
            if not legal.any():
                continue
            phase = int(self.phases[index])
            checked[phase] = checked.get(phase, 0) + 1
            result = self.engine.tutor_policy(self.obs[index], self.legal[index],
                                              self.preview[index])
            contract.validate_policy(result)
            contract.check_against_mask(result, legal)
            logits, _campaign, _battle = self.engine.backend.forward(
                self.obs[index], legal, self.preview[index])
            masked = np.where(legal, logits.astype(np.float64), -np.inf)
            reference = np.exp(masked - masked[legal].max())
            # The invariant the truncation must not break.
            self.assertAlmostEqual(float(reference.sum() / reference.sum()), 1.0)
            reference /= reference.sum()
            self.assertAlmostEqual(float(reference[legal].sum()), 1.0, places=9)
            expected = sorted(((int(a), float(reference[a])) for a in np.flatnonzero(legal)),
                              key=lambda pair: -pair[1])[:3]
            self.assertEqual([e["action"] for e in result["actions"]], [a for a, _ in expected],
                             f"row {index} (phase {phase}) top-3 mismatch")
            for got, (_action, want) in zip(result["actions"], expected):
                # Reported probabilities are rounded to 6 dp to keep the JSON
                # stable, so the tolerance sits just above that grid.
                self.assertAlmostEqual(got["prob"], want, places=5,
                                       msg=f"row {index} (phase {phase})")
            self.assertLessEqual(sum(e["prob"] for e in result["actions"]), 1.0)
            self.assertEqual(result["truncated"], int(legal.sum()) < 3)
        # The renormalisation was checked in more than one phase.
        self.assertGreaterEqual(len(checked), 2, f"only saw phases {sorted(checked)}")

    def test_probabilities_are_never_the_rescaled_top3(self):
        """A top-3 renormalisation would sum to 1 on every row; ours must not.

        This is the specific wrong implementation the contract forbids, and it is
        invisible on peaked rows -- so it is checked over the whole campaign.
        """
        strictly_below = 0
        for index in range(self.rows):
            legal = engine.unpack_legal(self.legal[index])
            if int(legal.sum()) <= 3:
                continue
            result = self.engine.tutor_policy(self.obs[index], self.legal[index],
                                              self.preview[index])
            total = sum(e["prob"] for e in result["actions"])
            self.assertLessEqual(total, 1.0)
            if total < 1.0 - 1e-9:
                strictly_below += 1
        self.assertGreater(strictly_below, 0,
                           "every row's top-3 summed to 1: probabilities look rescale-to-3")


class IntuitionInputRejectionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.row = a_battle_row()
        cls.obs, cls.bits, cls.preview = row_arrays(cls.row)
        cls.engine = engine.TutorEngine(
            engine.TutorConfig(model_path=ONNX_POLICY, threads=4)
        ).tutor_init()

    @classmethod
    def tearDownClass(cls):
        cls.engine.close()

    def test_rejects_empty_mask(self):
        empty = engine.pack_legal(np.zeros(engine.ACTION_COUNT, dtype=bool))
        with self.assertRaisesRegex(engine.IllegalMaskError, "selects no action"):
            self.engine.tutor_policy(self.obs, empty, self.preview)

    def test_rejects_wrong_mask_length(self):
        for bad in (b"", b"\x00" * 73, b"\xff" * 75):
            with self.assertRaisesRegex(contract.ContractError, "74 bytes"):
                self.engine.tutor_policy(self.obs, bad, self.preview)

    def test_explains_the_592_byte_native_form(self):
        """The native observe() mask is 592 one-hot bytes; the contract is 74 packed.

        Forgetting the pack is the single most likely integration mistake, so the
        error names it instead of just complaining about the length.
        """
        one_hot = bytes(engine.unpack_legal(self.bits).astype(np.uint8))
        self.assertEqual(len(one_hot), engine.ACTION_COUNT)
        with self.assertRaisesRegex(contract.ContractError, "one-hot form"):
            self.engine.tutor_policy(self.obs, one_hot, self.preview)

    def test_rejects_wrong_obs_shape_and_dtype(self):
        with self.assertRaisesRegex(engine.InputError, "448 fields"):
            self.engine.tutor_policy(self.obs[:447], self.bits, self.preview)
        with self.assertRaisesRegex(engine.InputError, "448 fields"):
            self.engine.tutor_policy(self.obs.reshape(2, 224), self.bits, self.preview)
        with self.assertRaisesRegex(engine.InputError, "integral"):
            self.engine.tutor_policy(self.obs.astype(np.float32), self.bits, self.preview)

    def test_rejects_wrong_preview_shape(self):
        with self.assertRaisesRegex(engine.InputError, "preview must be"):
            self.engine.tutor_policy(self.obs, self.bits, self.preview[:100])
        with self.assertRaisesRegex(engine.InputError, "preview must be"):
            self.engine.tutor_policy(self.obs, self.bits, self.preview.reshape(-1))

    def test_rejects_non_finite_legal_logits(self):
        class Broken(engine.PolicyBackend):
            name = "broken"

            def forward(self, obs, legal, preview):
                scores = np.zeros(engine.ACTION_COUNT)
                scores[int(np.flatnonzero(legal)[0])] = float("nan")
                return scores, 0.5, 0.5

        broken = engine.TutorEngine(engine.TutorConfig(backend=Broken()))
        with self.assertRaisesRegex(engine.BackendError, "non-finite"):
            broken.tutor_policy(self.obs, self.bits, self.preview)


class OnnxGraphContractTests(unittest.TestCase):
    """Pin the exact graph contracts, and prove parity."""

    @classmethod
    def setUpClass(cls):
        cls.engine = engine.TutorEngine(
            engine.TutorConfig(model_path=ONNX_POLICY, critic_path=ONNX_CRITIC, threads=4)
        ).tutor_init()
        cls.backend = cls.engine.backend

    @classmethod
    def tearDownClass(cls):
        cls.engine.close()

    def test_artifact_declares_the_agreed_interface(self):
        inputs = {item.name: item.type for item in self.backend.session.get_inputs()}
        outputs = {item.name: item.type for item in self.backend.session.get_outputs()}
        self.assertEqual(inputs["obs"], "tensor(int32)")
        self.assertEqual(inputs["legal_bits"], "tensor(uint8)")
        self.assertEqual(inputs["preview"], "tensor(int16)")
        self.assertEqual(outputs["logits"], "tensor(float)")
        for name in ("campaign_logit", "future_clear", "battle_logit"):
            self.assertIn(name, outputs)

    def test_runs_on_cpu_only(self):
        self.assertEqual(self.backend.session.get_providers()[0], "CPUExecutionProvider")

    def test_the_mask_goes_in_packed_and_msb_first(self):
        """The graph takes 74 bytes, not 592 booleans, and honours the bit order."""
        row = a_battle_row()
        obs, bits, preview = row_arrays(row)
        legal = engine.unpack_legal(bits)
        self.assertEqual(self.backend.legal_name, "legal_bits")
        self.assertTrue(self.backend.legal_is_packed)
        self.assertEqual(len(bits), engine.LEGAL_BYTES)
        full_logits, _c, _b = self.backend.forward(obs.astype(np.int64), legal, preview)
        # Only the single best legal action: everything else must go to -inf.
        top = int(np.argmax(full_logits))
        single = np.zeros(engine.ACTION_COUNT, dtype=bool)
        single[top] = True
        logits, _c, _b = self.backend.forward(obs.astype(np.int64), single, preview)
        legal_bits = np.isfinite(logits)
        self.assertTrue(legal_bits[top])
        self.assertEqual(int(legal_bits.sum()), 1)

    def test_logits_shape_is_asserted_at_runtime(self):
        """Dim 1 is an inferred symbol, so the engine checks the real shape."""
        row = a_battle_row()
        obs, bits, preview = row_arrays(row)
        logits, _c, _b = self.backend.forward(obs.astype(np.int64),
                                              engine.unpack_legal(bits), preview)
        self.assertEqual(logits.shape, (engine.ACTION_COUNT,))

    def test_values_are_probabilities_from_raw_logits(self):
        row = a_battle_row()
        obs, bits, preview = row_arrays(row)
        _logits, campaign, battle = self.backend.forward(obs.astype(np.int64),
                                                          engine.unpack_legal(bits), preview)
        self.assertTrue(0.0 <= campaign <= 1.0, campaign)
        self.assertTrue(0.0 <= battle <= 1.0, battle)

    def test_future_clear_is_not_sigmoided_twice(self):
        """``future_clear`` ships already-squashed; re-applying sigmoid would hide it."""
        row = a_battle_row()
        obs, bits, preview = row_arrays(row)
        value = self.backend.future_clear(obs.astype(np.int64), engine.unpack_legal(bits), preview)
        if value is not None:
            self.assertTrue(0.0 <= value <= 1.0, value)

    def test_parity_with_the_pytorch_checkpoint(self):
        """Same JSON decision from the shipped graph and from ``best.pt``.

        Track B measured 99.805% greedy agreement over 512 rows; this is the
        engine-level restatement on real archive rows.
        """
        torch_engine = engine.TutorEngine(
            engine.TutorConfig(model_path=CHECKPOINT, backend="torch", threads=4)
        ).tutor_init()
        try:
            rows = archived_rows(40)
            agreements = total = 0
            for index in range(len(rows["obs"])):
                legal = engine.unpack_legal(rows["legal"][index])
                if not legal.any():
                    continue
                onnx_result = self.engine.tutor_policy(
                    rows["obs"][index], rows["legal"][index], rows["preview"][index]
                )
                torch_result = torch_engine.tutor_policy(
                    rows["obs"][index], rows["legal"][index], rows["preview"][index]
                )
                # Same schema, same keys, same types -- backend independent.
                self.assertEqual(list(onnx_result), list(torch_result))
                for onnx_entry, torch_entry in zip(onnx_result["actions"],
                                                   torch_result["actions"]):
                    self.assertEqual(onnx_entry["label"], torch_entry["label"])
                total += 1
                agreements += int(onnx_result["actions"][0]["action"]
                                  == torch_result["actions"][0]["action"])
            self.assertGreater(total, 20)
            self.assertGreaterEqual(agreements / total, 0.95)
        finally:
            torch_engine.close()

    def test_critic_graph_interface_is_explicit(self):
        """The companion graph takes ``obs`` only, and neither output is inferred.

        ``trunk`` derives from the global token, which depends on the observation
        alone; the legal mask and preview only feed per-action scores this graph
        discards.  The two graphs therefore legitimately disagree on inputs -- and
        on dtypes (policy obs is int32, critic obs is int64) -- so the engine
        reads names and dtypes from each session rather than assuming they match.
        """
        session = self.backend.critic_session
        self.assertIsNotNone(session)
        self.assertEqual([item.name for item in session.get_inputs()], ["obs"])
        self.assertEqual(session.get_inputs()[0].type, "tensor(int64)")
        outputs = {item.name: item.type for item in session.get_outputs()}
        self.assertEqual(outputs, {"battle_critic": "tensor(float)",
                                   "outside_critic": "tensor(float)"})
        # Neither critic output carries an inferred symbol (unlike the policy's
        # logits dim 1), so no runtime shape special-casing is needed here.
        for item in session.get_outputs():
            self.assertEqual(len(item.shape), 1)
            self.assertEqual(item.shape[0], "batch")
        for rows in (1, 5):
            values = session.run(None, {"obs": np.zeros((rows, engine.OBS_SIZE), np.int64)})
            self.assertEqual([tuple(value.shape) for value in values], [(rows,), (rows,)])

    def test_critic_parity_with_the_torch_reference(self):
        """The companion graph must reproduce the checkpoint critic exactly.

        A wrong head wiring still returns plausible numbers, which the search
        would turn into a confident ranking, so this is asserted at machine
        precision rather than to a loose tolerance.
        """
        torch_engine = engine.TutorEngine(
            engine.TutorConfig(model_path=CHECKPOINT, backend="torch", threads=4)
        ).tutor_init()
        try:
            rows = archived_rows(16)
            worst = 0.0
            compared = 0
            for index in range(len(rows["obs"])):
                legal = engine.unpack_legal(rows["legal"][index])
                if not legal.any():
                    continue
                expected = torch_engine.backend.critic_values(
                    rows["obs"][index].astype(np.int64), legal, rows["preview"][index])
                got = self.backend.critic_many(
                    rows["obs"][index:index + 1].astype(np.int64),
                    legal.reshape(1, -1), rows["preview"][index:index + 1])[0]
                worst = max(worst, abs(float(got[0]) - expected[0]),
                            abs(float(got[1]) - expected[1]))
                compared += 1
            self.assertGreater(compared, 8)
            self.assertLess(worst, 1e-3, f"critic parity drifted: {worst:.3e}")
        finally:
            torch_engine.close()


# ---------------------------------------------------------------------------
# engine: Coach, unavailable and available


class CoachUnavailableTests(unittest.TestCase):
    """The real gate: no Track A symbols in ``libastrals_sim`` means no Coach."""

    @classmethod
    def setUpClass(cls):
        cls.row = a_battle_row()
        cls.obs, cls.bits, cls.preview = row_arrays(cls.row)
        cls.engine = engine.TutorEngine(
            engine.TutorConfig(model_path=ONNX_POLICY, threads=4)
        ).tutor_init()

    @classmethod
    def tearDownClass(cls):
        cls.engine.close()

    def test_snapshot_is_reported_unavailable(self):
        diagnostics = engine.snapshot_diagnostics()
        self.assertIn("symbols", diagnostics)
        self.assertIn("astrals_v8_legend_snapshot", diagnostics["symbols"])
        if not diagnostics["available"]:
            self.assertFalse(engine.tutor_snapshot_ok())
            self.assertTrue(diagnostics["missing"])

    def test_no_snapshot_degrades_to_policy_only(self):
        debug: dict = {}
        result = self.engine.tutor_coach(self.obs, self.bits, self.preview, None, 32, debug=debug)
        contract.validate_coach(result)
        self.assertTrue(result["coach_unavailable"])
        self.assertEqual(result["sims"], 0)
        self.assertEqual(result["pv"], [])
        self.assertEqual(result["value_kind"], "policy_prob")
        for entry in result["actions"]:
            self.assertNotIn("visits", entry)
            self.assertNotIn("q", entry)
        contract.check_against_mask(result, engine.unpack_legal(self.bits))
        self.assertIsNone(debug.get("chosen"))  # no search ran
        self.assertLessEqual(sum(e["prob"] for e in result["actions"]), 1.0)

    def test_coach_with_a_snapshot_but_no_bridge_still_degrades(self):
        """A snapshot blob alone is not enough; the symbols decide."""
        result = self.engine.tutor_coach(self.obs, self.bits, self.preview, b"\x01\x02\x03", 32)
        self.assertTrue(result["coach_unavailable"])
        self.assertEqual(result["sims"], 0)

    def test_blunder_without_snapshot_degrades(self):
        legal = engine.unpack_legal(self.bits)
        chosen = int(np.flatnonzero(legal)[0])
        result = self.engine.tutor_blunder(None, chosen, 32, obs=self.obs,
                                           legal_bits=self.bits, preview=self.preview)
        contract.validate_blunder(result)
        self.assertTrue(result["coach_unavailable"])
        self.assertEqual(result["chosen"], chosen)
        self.assertIsNone(result["best"])
        self.assertIsNone(result["delta_raw"])
        self.assertIsNone(result["delta_q"])
        self.assertIsNone(result["severity"])

    def test_blunder_rejects_an_illegal_committed_action(self):
        legal = engine.unpack_legal(self.bits)
        illegal = int(np.flatnonzero(~legal)[0])
        with self.assertRaisesRegex(engine.IllegalMaskError, "illegal under the supplied mask"):
            self.engine.tutor_blunder(None, illegal, 32, obs=self.obs,
                                      legal_bits=self.bits, preview=self.preview)
        with self.assertRaisesRegex(engine.IllegalMaskError, "outside"):
            self.engine.tutor_blunder(None, 592, 32, obs=self.obs,
                                      legal_bits=self.bits, preview=self.preview)

    def test_blunder_requires_the_position(self):
        with self.assertRaisesRegex(engine.IllegalMaskError, "needs the obs"):
            self.engine.tutor_blunder(b"snapshot", 1, 32)


class CoachSearchTests(unittest.TestCase):
    """Full Coach/Blunder aggregation over the deterministic fake simulator."""

    def setUp(self):
        self.state = fake_state()
        self.obs = fake_obs(self.state)
        self.bits = fake_legal_bits(self.state)
        self.preview = np.zeros((engine.ACTION_COUNT, engine.PREVIEW_DIM), dtype=np.int16)
        self.bridge = FakeBridge(self.state)
        self.backend = FakeBackend()
        self.config = engine.TutorConfig(
            backend=self.backend,
            snapshot_bridge=self.bridge,
            search=engine.SearchConfig(sims=16, k=4, min_visits=1, strength=0.06,
                                       search_seed=217, max_battle_actions=64),
        )
        self.engine = engine.TutorEngine(self.config)

    def test_coach_reports_visits_q_and_pv(self):
        debug: dict = {}
        result = self.engine.tutor_coach(self.obs, self.bits, self.preview, b"snapshot", 16,
                                         debug=debug)
        contract.validate_coach(result)
        self.assertFalse(result["coach_unavailable"])
        self.assertEqual(result["value_kind"], "search_q")
        self.assertEqual(len(result["actions"]), 3)
        # k=4 root actions, top-3 reported: the shares are disjoint and need not
        # fill the bucket, exactly like the policy probabilities.
        self.assertLessEqual(sum(e["visits"] for e in result["actions"]), 1.0 + 1e-9)
        self.assertGreater(sum(e["visits"] for e in result["actions"]), 0.0)
        for entry in result["actions"]:
            self.assertGreaterEqual(entry["visits"], 0.0)
            self.assertLessEqual(entry["visits"], 1.0)
            if entry["q"] is not None:
                self.assertTrue(-1.0 <= entry["q"] <= 1.0)
        self.assertGreaterEqual(len(result["pv"]), 1)
        self.assertLessEqual(len(result["pv"]), 2)
        # The declared budget is what the search actually spent.
        self.assertEqual(result["sims"], 16)
        self.assertEqual(debug["simulations"], 16)
        self.assertEqual(len(debug["root_actions"]), 4)
        self.assertEqual(sum(debug["root_visits"]), 16)

    def test_coach_ranks_by_visit_share(self):
        result = self.engine.tutor_coach(self.obs, self.bits, self.preview, b"snapshot", 16)
        shares = [e["visits"] for e in result["actions"]]
        self.assertEqual(shares, sorted(shares, reverse=True))
        self.assertGreater(shares[0], 0.0)

    def test_coach_prefers_the_boss_attack(self):
        """The search must reward the action the fake critic actually likes."""
        result = self.engine.tutor_coach(self.obs, self.bits, self.preview, b"snapshot", 16)
        best = result["actions"][0]["action"]
        tile = (best - 1) % 31 if 0 < best < 94 else -1
        self.assertEqual(tile, BOSS_TILE, f"top action {best} is not a boss attack")

    def test_coach_is_reproducible_for_a_fixed_search_seed(self):
        first = self.engine.tutor_coach(self.obs, self.bits, self.preview, b"snapshot", 16)
        second = self.engine.tutor_coach(self.obs, self.bits, self.preview, b"snapshot", 16)
        for key in ("actions", "pv", "sims", "value_kind"):
            self.assertEqual(first[key], second[key], f"{key} is not reproducible")

    def test_a_tied_best_is_not_called_a_blunder(self):
        """Committing to the searched best is ``severity none``, never a blunder."""
        best = self.engine.tutor_coach(self.obs, self.bits, self.preview, b"snapshot", 16)
        top = best["actions"][0]["action"]
        result = self.engine.tutor_blunder(b"snapshot", top, 16, obs=self.obs,
                                           legal_bits=self.bits, preview=self.preview)
        contract.validate_blunder(result)
        self.assertEqual(result["delta_raw"], 0.0)
        self.assertEqual(result["delta_q"], 0.0)
        self.assertEqual(result["best"], result["chosen"])
        self.assertEqual(result["severity"], "none")
        # One move, not the same action listed twice.
        self.assertEqual([m["action"] for m in result["pv"]], [top])

    def test_a_near_tied_move_stays_inside_the_none_band(self):
        """A swing-sized gap must not be dressed up as a blunder.

        The fake's damage roll depends on the *world seed*, so two equivalent
        hero attacks can differ by one swing of its quantisation (measured 0.028
        raw).  ``best`` still names the marginally better move -- that is useful
        information -- but the severity says ``none``, so the UI must not present
        it as a mistake.  This is exactly why severity reads the linear
        ``delta_raw``: 0.028 is unambiguously below 0.03, whereas pushing it
        through tanh gives 0.0278, which only just stays inside the band.
        """
        legal = engine.unpack_legal(self.bits)
        boss_attacks = [1 + hero * 31 + BOSS_TILE for hero in range(3)]
        self.assertTrue(all(legal[a] for a in boss_attacks))
        result = self.engine.tutor_blunder(b"snapshot", boss_attacks[0], 16, obs=self.obs,
                                           legal_bits=self.bits, preview=self.preview)
        contract.validate_blunder(result)
        self.assertLess(result["delta_raw"], contract.SEVERITY_NONE_BELOW)
        self.assertEqual(result["severity"], "none")
        # A move this close is not a blunder even when `best` names another action.
        self.assertTrue(result["best"] == result["chosen"] or result["delta_raw"] > 0.0)

    def test_a_genuinely_worse_move_is_reported_as_a_blunder(self):
        """End turn is never better than attacking here; the delta must show it."""
        legal = engine.unpack_legal(self.bits)
        self.assertTrue(legal[0])
        debug: dict = {}
        result = self.engine.tutor_blunder(b"snapshot", 0, 16, obs=self.obs,
                                           legal_bits=self.bits, preview=self.preview,
                                           debug=debug)
        contract.validate_blunder(result)
        self.assertEqual(result["chosen"], 0)
        self.assertGreater(result["delta_raw"], 0.0)
        self.assertGreater(result["delta_q"], 0.0)
        self.assertNotEqual(result["best"], 0)
        self.assertEqual(result["severity"], contract.severity_for_delta(result["delta_raw"]))

    def test_every_search_round_closes_its_sources(self):
        self.engine.tutor_coach(self.obs, self.bits, self.preview, b"snapshot", 16)
        self.assertEqual(self.bridge.restored, 1)
        self.assertTrue(all(source.closed for source in self.bridge.sources))

    def test_a_corrupt_snapshot_degrades_instead_of_crashing_the_game(self):
        """A blob we cannot restore must not raise into the overlay."""
        class BrokenBridge:
            def restore(self, snapshot):
                raise engine.EngineError("bad magic")

        config = engine.TutorConfig(backend=FakeBackend(), snapshot_bridge=BrokenBridge())
        debug: dict = {}
        result = engine.TutorEngine(config).tutor_coach(
            self.obs, self.bits, self.preview, b"not-a-snapshot", 16, debug=debug
        )
        contract.validate_coach(result)
        self.assertTrue(result["coach_unavailable"])
        self.assertEqual(result["sims"], 0)
        self.assertIn("bad magic", debug["reason"])
        blunder = engine.TutorEngine(config).tutor_blunder(
            b"not-a-snapshot", int(np.flatnonzero(engine.unpack_legal(self.bits))[0]), 16,
            obs=self.obs, legal_bits=self.bits, preview=self.preview
        )
        contract.validate_blunder(blunder)
        self.assertTrue(blunder["coach_unavailable"])

    def test_coach_rejects_zero_sims(self):
        with self.assertRaisesRegex(engine.EngineError, "sims must be positive"):
            self.engine.tutor_coach(self.obs, self.bits, self.preview, b"snapshot", 0)

    def test_blunder_bands_follow_the_contract(self):
        debug: dict = {}
        legal = engine.unpack_legal(self.bits)
        worst = int(np.flatnonzero(legal)[-1])  # the fake likes boss attacks first
        result = self.engine.tutor_blunder(b"snapshot", worst, 16, obs=self.obs,
                                           legal_bits=self.bits, preview=self.preview,
                                           debug=debug)
        contract.validate_blunder(result)
        self.assertFalse(result["coach_unavailable"])
        self.assertEqual(result["chosen"], worst)
        self.assertGreaterEqual(result["delta_raw"], 0.0)
        self.assertEqual(result["severity"], contract.severity_for_delta(result["delta_raw"]))
        self.assertIn(result["best"], debug["raw_means"])
        self.assertGreaterEqual(debug["raw_means"][result["best"]],
                                debug["raw_means"][worst] - 1e-9)

    def test_blunder_for_the_best_action_is_severity_none(self):
        best = self.engine.tutor_coach(self.obs, self.bits, self.preview, b"snapshot", 16)
        top = best["actions"][0]["action"]
        result = self.engine.tutor_blunder(b"snapshot", top, 16, obs=self.obs,
                                           legal_bits=self.bits, preview=self.preview)
        contract.validate_blunder(result)
        self.assertEqual(result["best"], top)
        self.assertEqual(result["delta_raw"], 0.0)
        self.assertEqual(result["delta_q"], 0.0)
        self.assertEqual(result["severity"], "none")

    def test_blunder_an_unsearched_action_does_not_invent_a_delta(self):
        """A committed action outside the searched root has no honest q gap."""
        legal = engine.unpack_legal(self.bits)
        # Every hero attacking the same tile yields an identical critic value, so
        # an action outside the k=4 root cannot be scored -- the contract says
        # report null, not a guess.
        outside = [int(a) for a in np.flatnonzero(legal)][-40:]
        searched = {e["action"] for e in self.engine.tutor_coach(
            self.obs, self.bits, self.preview, b"snapshot", 16)["actions"]}
        target = next((a for a in outside if a not in searched), None)
        self.assertIsNotNone(target)
        result = self.engine.tutor_blunder(b"snapshot", target, 4, obs=self.obs,
                                           legal_bits=self.bits, preview=self.preview)
        contract.validate_blunder(result)
        self.assertEqual(result["chosen"], target)
        if result["coach_unavailable"]:
            self.assertIsNone(result["best"])

    def test_unsearched_root_actions_report_null_q(self):
        """Actions outside the searched ``k`` must report ``q: null``, never a number.

        Contract 2.2: "If an action was not expanded because it fell outside
        k=4, report q: null and unsearched: true; do not invent a number."
        Searching with k=2 and reporting top_k=3 puts an unexpanded root action
        in the reported list, which is the case that clause exists for.
        """
        config = engine.TutorConfig(
            backend=self.backend,
            snapshot_bridge=self.bridge,
            search=engine.SearchConfig(sims=8, k=2, min_visits=1, search_seed=11),
            top_k=3,
        )
        result = engine.TutorEngine(config).tutor_coach(self.obs, self.bits, self.preview,
                                                        b"snapshot", 8)
        contract.validate_coach(result)
        self.assertEqual(len(result["actions"]), 3)
        unsearched = [e for e in result["actions"] if e.get("unsearched")]
        self.assertEqual(len(unsearched), 1, result["actions"])
        self.assertIsNone(unsearched[0]["q"])
        self.assertEqual(unsearched[0]["visits"], 0.0)
        searched = [e for e in result["actions"] if not e.get("unsearched")]
        self.assertEqual(len(searched), 2)
        for entry in searched:
            self.assertIsNotNone(entry["q"])


# ---------------------------------------------------------------------------
# engine: search primitives (vendored code must keep its invariants)


class SnapshotBridgeTests(unittest.TestCase):
    """The gate and the native fork plumbing.

    The load-bearing assertion is the gate: Coach must degrade, not crash, while
    Track A's symbols are missing from ``target/release/libastrals_sim.so``.
    The fork plumbing runs only when a library exporting
    ``astrals_legend_fork_battles`` is selected explicitly via
    ``ASTRALS_SIM_LIBRARY``, so this suite never depends on a build another
    track is still doing.
    """

    def test_gate_matches_the_symbol_table(self):
        diagnostics = engine.snapshot_diagnostics()
        self.assertEqual(engine.tutor_snapshot_ok(), diagnostics["available"])
        self.assertEqual(diagnostics["available"], not diagnostics["missing"])
        for name, present in diagnostics["symbols"].items():
            self.assertIsInstance(present, bool, name)

    def test_symbol_probe_does_not_trust_hasattr(self):
        """``hasattr`` on a CDLL misses unbound exports; the probe must not."""
        import ctypes as C

        lib = C.CDLL(None)  # always loadable
        self.assertFalse(engine._has_symbol(lib, "astrals_v8_legend_snapshot"))
        self.assertFalse(engine._has_symbol(lib, "definitely_not_a_symbol"))

    def test_native_fork_plumbing_when_a_capable_library_is_selected(self):
        """End-to-end over Track A's real ABI v8: restore -> fork -> step -> previews.

        Self-skipping: it runs whenever ``ASTRALS_SIM_LIBRARY`` points at a build
        with Track A's symbols, e.g.

            ASTRALS_SIM_LIBRARY=$PWD/target/snapshot-a/release/libastrals_sim.so

        and asserts the two properties the search depends on and a naive bridge
        would get wrong:

        * every world starts in the *same* realized position (fork copies state),
        * the worlds have *independent futures* (fork reseeds the future RNG).

        The second is the load-bearing one: restoring one snapshot into N slots
        without reseeding gives N identical futures forever, so a search built on
        restore-only would look plausible and be worthless.
        """
        import ctypes as C

        try:
            import astrals
        except Exception:  # pragma: no cover - astrals is in-repo
            self.skipTest("astrals unavailable")
        try:
            lib = astrals._library(False, False, "legend-full-random")
        except Exception as exc:  # pragma: no cover - native build dependent
            self.skipTest(f"no usable simulator library: {exc}")
        missing = [name for name in engine._REQUIRED_SYMBOLS if not engine._has_symbol(lib, name)]
        if missing:
            self.skipTest(f"loaded library lacks ABI v8 symbols: {missing}")

        scenario = "legend-full-random"
        with astrals.Batch([4242], workers=1, scenario=scenario) as live:
            obs, mask = live.observe()
            for _ in range(24):
                if int(obs[0, 0]) == engine.BATTLE:
                    break
                obs, mask, _result = live.step([int(np.flatnonzero(mask[0])[0])])
            if int(obs[0, 0]) != engine.BATTLE:
                self.skipTest("campaign did not reach a battle within 24 decisions")
            snapshot = live.snapshot(0)
            live_obs = obs[0].copy()
            live_mask = mask[0].copy()

        self.assertGreater(len(snapshot), 0)
        source = engine.NativeSimulator(snapshot, workers=1)
        try:
            restored_obs, restored_mask = source.observe()
            # Contract 5 acceptance, engine side: identical 448-field obs and
            # identical 592-bit mask across the snapshot round trip.
            np.testing.assert_array_equal(restored_obs[0], live_obs)
            np.testing.assert_array_equal(restored_mask[0], live_mask)
            self.assertEqual(len(source.snapshot_bytes()), len(snapshot))

            branch = source.fork([11, 22, 33, 44])
            try:
                self.assertEqual(branch.rows, 4)
                root_obs, root_legal = branch.observe()
                for row in range(1, 4):
                    np.testing.assert_array_equal(root_obs[row], root_obs[0])
                    np.testing.assert_array_equal(root_legal[row], root_legal[0])
                actions = [int(np.flatnonzero(row)[0]) for row in root_legal]
                branch_obs, _branch_legal, result = branch.step(actions)
                self.assertEqual(result[:, 3].tolist(), [engine.STATUS_OK] * 4)
                preview = branch.previews(np.array([0, 3]))
                if preview is not None:
                    self.assertEqual(preview.shape,
                                     (2, engine.ACTION_COUNT, engine.PREVIEW_DIM))
                    self.assertEqual(preview.dtype, np.int16)
            finally:
                branch.close()
        finally:
            source.close()

    def test_restoring_without_a_reseed_gives_identical_futures(self):
        """Why ``fork_battles`` exists: pure restore cannot diversify a search.

        This documents the failure mode rather than the fix.  If it ever starts
        reporting divergence, ``restore_into`` began reseeding the future RNG and
        the reasoning behind using ``fork_battles`` needs revisiting.
        """
        try:
            import astrals
        except Exception:  # pragma: no cover
            self.skipTest("astrals unavailable")
        try:
            lib = astrals._library(False, False, "legend-full-random")
        except Exception as exc:  # pragma: no cover
            self.skipTest(f"no usable simulator library: {exc}")
        if not engine._has_symbol(lib, "astrals_v8_legend_restore_into"):
            self.skipTest("astrals_v8_legend_restore_into is not exported")

        scenario = "legend-full-random"
        with astrals.Batch([4242], workers=1, scenario=scenario) as live:
            obs, mask = live.observe()
            for _ in range(24):
                if int(obs[0, 0]) == engine.BATTLE:
                    break
                obs, mask, _result = live.step([int(np.flatnonzero(mask[0])[0])])
            if int(obs[0, 0]) != engine.BATTLE:
                self.skipTest("campaign did not reach a battle within 24 decisions")
            snapshot = live.snapshot(0)

        with astrals.Batch([0, 0, 0, 0], workers=1, scenario=scenario) as same:
            for slot in range(4):
                same.restore_into(slot, snapshot)
            current_obs, current_mask = same.observe()
            for row in range(1, 4):
                np.testing.assert_array_equal(current_obs[row], current_obs[0])
            saw_divergence = False
            for _ in range(64):
                if int(current_obs[0, 0]) != engine.BATTLE:
                    break
                chosen = [int(np.flatnonzero(row)[0]) for row in current_mask]
                current_obs, current_mask, result = same.step(chosen)
                if any(not np.array_equal(current_obs[row], current_obs[0]) for row in range(1, 4)):
                    saw_divergence = True
                    break
                if result[0, 1]:
                    break
            self.assertFalse(
                saw_divergence,
                "restore_into now diversifies futures -- revisit the fork_battles requirement",
            )


class SearchPrimitiveTests(unittest.TestCase):
    """Vendored search primitives keep the reference module's invariants."""

    def config(self, **overrides):
        return engine.SearchConfig(**{**dict(sims=32, k=4, search_seed=217, min_visits=4,
                                            strength=0.06), **overrides})

    def root(self, config, logits=None):
        obs = np.zeros(engine.OBS_SIZE, dtype=np.int64)
        legal = np.ones(4, dtype=bool)
        scores = np.array([0.0, -0.9, -1.0, -1.2]) if logits is None else logits
        return engine.SearchRoot(obs, legal, scores, config, 0, 0)

    def test_halving_spends_exactly_the_budget(self):
        for sims in range(2, 33):
            config = self.config(sims=sims)
            tree = self.root(config)
            starting = tree.world_seed(0)
            self.assertEqual(starting, self.root(config).world_seed(0))
            rounds = 0
            while tree.budget > 0:
                draws = tree.draws()
                for index in tree.candidates:
                    tree.edges[index].visits += draws
                tree.halve(draws, config.strength)
                rounds += 1
                self.assertLess(rounds, 64)
            self.assertEqual(sum(edge.visits for edge in tree.edges), sims)
            self.assertNotEqual(tree.world_seed(0), starting)

    def test_kl_margin_and_minimum_visits(self):
        config = self.config()
        tree = self.root(config)
        tree.edges[0].visits = 4
        tree.edges[1].visits = 4
        tree.edges[1].total = 4 * 0.053
        self.assertEqual(tree.choose(config), 0)
        tree.edges[1].total = 4 * 0.055
        self.assertEqual(tree.choose(config), 1)
        tree.edges[0].visits = 3
        self.assertEqual(tree.choose(config), 0)

    def test_public_chance_children_and_interior_visit_penalty(self):
        node = engine.SearchNode(np.array([4, 7]), np.array([0.0, 0.0]), 0.5)
        first, edge = node.select()
        self.assertEqual(first, 4)
        edge.visits = 1
        edge.total = 0.5
        self.assertEqual(node.select()[0], 7)
        state = np.zeros(engine.OBS_SIZE, dtype=np.int64)
        legal = np.array([True, True])
        edge.children[engine.public_key(state, legal)] = node
        self.assertIs(edge.children[engine.public_key(state.copy(), legal.copy())], node)
        state[6] += 1
        self.assertNotIn(engine.public_key(state, legal), edge.children)

    def test_campaign_reward_scale(self):
        reward = engine.CampaignReward(0.1, 0.0005, 100.0, True, -1.0)
        before = np.array([0, 3, 2, 0, 77], dtype=np.int64)
        self.assertAlmostEqual(reward.boundary(before, [2, 3, 2, 0, 200], 1, False), 1.15)
        self.assertAlmostEqual(reward.boundary(before, [3, 3, 2, 0, 77], -1, False), -1.0)
        self.assertAlmostEqual(reward.boundary(before, before, 0, True), -1.0)
        self.assertAlmostEqual(reward.boundary(before, [1, 3, 2, 0, 97], 0, False), 0.11)

    def test_reward_settings_round_trip(self):
        settings = {"clear_reward": 0.2, "xp_reward_scale": 0.001, "xp_reward_cap": 50.0,
                    "battle_timeout_as_defeat": False, "battle_timeout_penalty": -2.0}
        reward = engine.CampaignReward.from_settings(settings)
        self.assertEqual(reward, engine.CampaignReward(0.2, 0.001, 50.0, False, -2.0))
        self.assertEqual(engine.CampaignReward.from_settings({}), engine.CampaignReward())

    def test_cleared_matches_eval_legend_model(self):
        self.assertEqual(engine.cleared(np.array([engine.VICTORY, 3, 2, 0, 0])), 12)
        self.assertEqual(engine.cleared(np.array([engine.BATTLE, 0, 0, 0, 0])), 0)
        self.assertEqual(engine.cleared(np.array([engine.CAMP, 0, 0, 0, 0])), 1)
        self.assertEqual(engine.cleared(np.array([engine.BATTLE, 3, 2, 0, 0])), 11)

    def test_describe_action_covers_every_range(self):
        probes = {0: "End turn", 1: "Hero 1", 93: "Hero 3", 94: "Continue", 95: "Draft Acolyte",
                  106: "Draft Tyrant", 107: "Leader slot 1", 110: "Open scrolls",
                  111: "Open summons", 112: "Open upgrade", 113: "Skip scrolls",
                  114: "Pick summon 1", 117: "Pick upgrade 1", 120: "Swap scroll",
                  215: "Swap scroll", 216: "Cast scroll slot 1", 219: "Cast scroll slot 4",
                  220: "Summon H1.1", 591: "Summon H3.4"}
        for action, fragment in probes.items():
            self.assertIn(fragment, engine.describe_action(action, None), f"action {action}")
        for action in range(engine.ACTION_COUNT):
            self.assertTrue(engine.describe_action(action, None))
        with self.assertRaises(engine.IllegalAction):
            engine.describe_action(592, None)

    def test_describe_action_uses_board_coordinates(self):
        obs = np.zeros(engine.OBS_SIZE, dtype=np.int64)
        obs[8 + 5 * 7] = 3
        obs[8 + 5 * 7 + 1] = 4
        self.assertIn("(3,4)", engine.describe_action(1 + 0 * 31 + 5, obs))


# ---------------------------------------------------------------------------
# engine: configuration and backend selection


class ConfigTests(unittest.TestCase):
    def test_search_config_validation(self):
        bad = [
            {"sims": -1}, {"k": 1}, {"tau": 1.5}, {"min_visits": 0}, {"strength": 0.0},
            {"leaf_critic": "campaign"}, {"search_seed": -1},
        ]
        for overrides in bad:
            with self.assertRaises(engine.EngineError, msg=f"accepted {overrides}"):
                engine.SearchConfig(**overrides)

    def test_search_config_replace_keeps_the_rest(self):
        base = engine.SearchConfig(sims=32, k=4, search_seed=99)
        changed = base.replace(sims=8)
        self.assertEqual(changed.sims, 8)
        self.assertEqual(changed.k, 4)
        self.assertEqual(changed.search_seed, 99)

    def test_tutor_config_validation(self):
        with self.assertRaisesRegex(engine.EngineError, "top_k"):
            engine.TutorConfig(top_k=4)
        with self.assertRaisesRegex(engine.EngineError, "top_k"):
            engine.TutorConfig(top_k=0)
        with self.assertRaisesRegex(engine.EngineError, "threads"):
            engine.TutorConfig(threads=0)

    def test_backend_selection_errors(self):
        with self.assertRaisesRegex(engine.BackendError, "no model path"):
            engine.TutorEngine(engine.TutorConfig()).tutor_init()
        with self.assertRaisesRegex(engine.BackendError, "cannot infer a backend"):
            engine.TutorEngine(engine.TutorConfig(model_path="/tmp/x.bin")).tutor_init()
        with self.assertRaisesRegex(engine.BackendError, "ONNX policy not found"):
            engine.TutorEngine(engine.TutorConfig(model_path="/tmp/missing.onnx")).tutor_init()
        with self.assertRaisesRegex(engine.BackendError, "checkpoint not found"):
            engine.TutorEngine(engine.TutorConfig(model_path="/tmp/missing.pt")).tutor_init()

    def test_injected_backend_must_be_a_policy_backend(self):
        with self.assertRaisesRegex(engine.BackendError, "must return a PolicyBackend"):
            engine.TutorEngine(engine.TutorConfig(backend=lambda: object())).tutor_init()

    def test_tutor_init_takes_two_explicit_paths(self):
        """``tutor_init(policy_path, critic_path, threads)``, per the contract.

        Two explicit paths, not sibling-filename auto-resolution: an Intuition-only
        bundle is a legitimate deployment, and an implicit critic lookup would
        break the moment the policy is renamed or shipped slim.
        """
        tutor = engine.TutorEngine(engine.TutorConfig())  # nothing configured yet
        tutor.tutor_init(ONNX_POLICY, None, 2)
        try:
            self.assertEqual(tutor.config.threads, 2)
            self.assertIsNone(tutor.config.critic_path)
            self.assertIsNone(tutor.backend.critic_session)  # Intuition-only bundle
        finally:
            tutor.close()
        tutor = engine.TutorEngine(engine.TutorConfig())
        tutor.tutor_init(ONNX_POLICY, ONNX_CRITIC, 4)
        try:
            self.assertEqual(tutor.config.critic_path, ONNX_CRITIC)
            self.assertIsNotNone(tutor.backend.critic_session)
        finally:
            tutor.close()

    def test_missing_critic_path_fails_at_init_not_at_coach(self):
        with self.assertRaisesRegex(engine.BackendError, "ONNX critic graph not found"):
            engine.TutorEngine(
                engine.TutorConfig(model_path=ONNX_POLICY,
                                   critic_path="/tmp/does-not-exist.onnx"),
            ).tutor_init()

    def test_a_wrong_existing_critic_artifact_is_rejected_at_init(self):
        """A path typo must fail loudly, not load something plausible.

        The realistic failure is pointing ``critic_path`` at the policy graph, or
        at a truncated copy.  Either must be rejected at ``tutor_init``: a graph
        that loads but exposes the wrong outputs would run and emit nonsense Q
        values, which is far worse than a startup error.
        """
        import tempfile

        with self.assertRaisesRegex(engine.BackendError, "looks like the POLICY graph"):
            engine.TutorEngine(
                engine.TutorConfig(model_path=ONNX_POLICY, critic_path=ONNX_POLICY)
            ).tutor_init()

        with tempfile.TemporaryDirectory() as folder:
            truncated = Path(folder) / "truncated.onnx"
            content = ONNX_CRITIC.read_bytes()[:100_000]
            self.assertGreater(len(content), 0)
            truncated.write_bytes(content)
            with self.assertRaisesRegex(engine.BackendError, "could not open ONNX graph"):
                engine.TutorEngine(
                    engine.TutorConfig(model_path=ONNX_POLICY, critic_path=str(truncated))
                ).tutor_init()

            empty = Path(folder) / "empty.onnx"
            empty.write_bytes(b"")
            with self.assertRaisesRegex(engine.BackendError, "could not open ONNX graph"):
                engine.TutorEngine(
                    engine.TutorConfig(model_path=ONNX_POLICY, critic_path=str(empty))
                ).tutor_init()

    def test_degraded_coach_costs_one_forward_not_a_search(self):
        """The degraded path does no search: its cost is one policy forward.

        A single-shot sample reads ~22 ms because ONNX Runtime initialises on the
        first call, which made an earlier report claim the degraded path costs
        10x Intuition.  Measured after warm-up it must track ``tutor_policy``.
        """
        row = a_battle_row()
        obs, bits, preview = row_arrays(row)
        tutor = engine.TutorEngine(engine.TutorConfig(model_path=ONNX_POLICY, threads=4)).tutor_init()
        try:
            for _ in range(3):  # warm-up: session arena, kernel libraries
                tutor.tutor_coach(obs, bits, preview, None, 32)
            forward = np.median([tutor.tutor_policy(obs, bits, preview)["latency_ms"]
                                 for _ in range(9)])
            degraded = np.median([tutor.tutor_coach(obs, bits, preview, None, 32)["latency_ms"]
                                  for _ in range(9)])
            # Both are one forward plus constant overhead; allow generous slack for
            # a shared, loaded machine but reject a 10x misreading.
            self.assertLess(degraded, 4.0 * forward + 5.0,
                            f"degraded coach {degraded:.1f} ms vs forward {forward:.1f} ms")
        finally:
            tutor.close()

    def test_onnx_names_are_documented(self):
        """The export contract Track B must satisfy, pinned as an assertion."""
        self.assertEqual(engine._ONNX_LOGIT_NAMES[0], "logits")
        self.assertEqual(engine._ONNX_CAMPAIGN_NAMES[0], "value_campaign")
        self.assertEqual(engine._ONNX_BATTLE_NAMES[0], "value_battle")
        self.assertEqual(engine._ONNX_PREVIEW_NAMES[0], "preview")
        self.assertEqual(engine._ONNX_PACKED_LEGAL_NAMES[0], "legal_bits")


if __name__ == "__main__":
    unittest.main()
