"""Tests for the optional ``entity_v2`` Legend architecture (ABI v6).

Run from the repository root with the torch virtualenv::

    .local/torch-venv/bin/python -m unittest python.test_entity_v2 -v

The tests use synthetic ABI-shaped observations; no simulator library,
network access or training data is required.
"""

from __future__ import annotations

import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import unittest

import torch

try:  # ``python -m unittest python.test_entity_v2``
    from . import entity_v2
except ImportError:  # ``python -m unittest discover -s python``
    import entity_v2


# Real board coordinates in action order (data/simple-arena.json tiles).
TILE_XY = (
    (1, -3), (2, -3), (3, -3), (4, -3),
    (1, -2), (2, -2), (3, -2), (4, -2), (5, -2),
    (1, -1), (2, -1), (3, -1), (4, -1),
    (1, 0), (2, 0), (3, 0), (4, 0), (5, 0),
    (1, 1), (2, 1), (3, 1), (4, 1),
    (1, 2), (2, 2), (3, 2), (4, 2), (5, 2),
    (1, 3), (2, 3), (3, 3), (4, 3),
)
assert len(TILE_XY) == entity_v2.TILE_COUNT

ROSTER = (3, 1, 7)  # Bastion, Acolyte, Gladiator (champion codes)
HERO_TILES = (13, 14, 16)

BATTLE_LEGAL = (0, 1, 33, 216, 220, 591)
CAMP_LEGAL = (94, 110, 111, 112, 113, 114, 117, 120, 215)
DRAFT_LEGAL = (97, 98, 105, 106)  # role-0 champions: Bastion/Bombard/Templar/Tyrant
LEADER_LEGAL = (107, 108, 109)


def _write_board(obs: torch.Tensor) -> None:
    """Fill the 31 tile rows with coordinates, party units and enemies."""
    for tile, (x, y) in enumerate(TILE_XY):
        base = 8 + tile * 7
        obs[base] = x
        obs[base + 1] = y
    for slot, (code, tile) in enumerate(zip(ROSTER, HERO_TILES)):
        base = 8 + tile * 7
        obs[base + 3] = entity_v2.CHAMPION_JOB_CODES[code]
        obs[base + 4] = 10 - slot
        obs[base + 5] = 10
        obs[base + 6] = (1 << 1) | (2 << 8)  # protect, speed_up=2
        obs[288 + tile * 5] = 1  # mark
    for job, tile in ((13, 20), (25, 21)):
        base = 8 + tile * 7
        obs[base + 3] = job
        obs[base + 4] = 8
        obs[base + 5] = 8
    obs[8 + 27 * 7 + 2] = 1  # blocked


def _write_party(obs: torch.Tensor, leader: int = 2) -> None:
    obs[225:228] = torch.tensor(ROSTER)
    obs[228] = leader
    obs[229:233] = torch.tensor([21, 7, 47, 0])
    obs[233] = 44  # hero 0, summon slot 0
    obs[245] = ROSTER[leader - 1]
    obs[246] = 220  # one equipped upgrade owned by the leader
    obs[267:270] = torch.tensor([2, 0, 1])
    obs[270:273] = torch.tensor([1, 0, 0])
    obs[273:276] = torch.tensor([2, 1, 3])
    obs[276] = 1  # hero 0 summon slot 0 spent


def battle_obs(turn: int = 3, actions: int = 5) -> torch.Tensor:
    obs = torch.zeros(entity_v2.OBS_FIELDS, dtype=torch.int16)
    obs[0] = entity_v2.PHASE_BATTLE
    obs[1] = 1
    obs[2] = 1
    obs[3] = 7
    obs[4] = 120
    obs[5] = 2
    obs[6] = turn
    obs[7] = actions
    _write_board(obs)
    _write_party(obs)
    obs[443] = 3
    obs[444] = 2
    obs[445] = 5
    obs[446] = 1
    obs[447] = 21
    return obs


def camp_obs(with_board: bool = True) -> torch.Tensor:
    obs = torch.zeros(entity_v2.OBS_FIELDS, dtype=torch.int16)
    obs[0] = entity_v2.PHASE_CAMP
    obs[1] = 1
    obs[2] = 2
    obs[3] = 17
    obs[4] = 37
    obs[5] = 1
    if with_board:
        _write_board(obs)
    _write_party(obs)
    obs[259] = 1  # scroll offer
    obs[261] = 75
    obs[263] = 45
    return obs


def draft_obs(roster=(3, 0, 0)) -> torch.Tensor:
    obs = torch.zeros(entity_v2.OBS_FIELDS, dtype=torch.int16)
    obs[0] = entity_v2.PHASE_DRAFT
    obs[3] = -1
    obs[5] = 1
    obs[225:228] = torch.tensor(roster)
    return obs


def terminal_obs() -> torch.Tensor:
    obs = torch.zeros(entity_v2.OBS_FIELDS, dtype=torch.int16)
    obs[0] = entity_v2.PHASE_DEFEAT
    obs[1] = 0
    obs[2] = 1
    obs[5] = 2
    _write_party(obs, leader=1)
    return obs


def legal_mask(actions) -> torch.Tensor:
    mask = torch.zeros(entity_v2.ACTION_COUNT, dtype=torch.bool)
    for action in actions:
        mask[action] = True
    return mask


def candidates_of(mask: torch.Tensor):
    return torch.nonzero(mask, as_tuple=False).flatten().tolist()


def small_model(seed: int = 0, **overrides) -> entity_v2.EntityV2:
    torch.manual_seed(seed)
    config = dict(d_model=64, layers=2, heads=4, ffn_width=192)
    config.update(overrides)
    return entity_v2.EntityV2(entity_v2.EntityV2Config(**config))


def assert_inf_aware_equal(test: unittest.TestCase, left, right, atol: float = 1e-6) -> None:
    test.assertTrue(torch.equal(torch.isinf(left), torch.isinf(right)))
    finite = torch.isfinite(left)
    test.assertTrue(torch.allclose(left[finite], right[finite], atol=atol, rtol=atol))


class TestFastInferencePrecision(unittest.TestCase):
    def test_amp_dtype(self):
        from unittest.mock import patch
        from fast_entity_v2 import _amp_dtype

        for mode, expected in (
            (None, torch.bfloat16),
            ("bf16", torch.bfloat16),
            ("fp16", torch.float16),
            ("float16", torch.float16),
            ("fp32", torch.float32),
            ("float32", torch.float32),
        ):
            with self.subTest(mode=mode), patch.dict(os.environ):
                if mode is None:
                    os.environ.pop("ASTRA_FAST_PRECISION", None)
                else:
                    os.environ["ASTRA_FAST_PRECISION"] = mode
                self.assertEqual(_amp_dtype(), expected)


class TestActionDecoding(unittest.TestCase):
    def test_battle_actions(self):
        spec = entity_v2.decode_action(0)
        self.assertEqual((spec.head, spec.family), ("battle", "battle_end_turn"))
        for actor in range(3):
            for tile in (0, 15, 30):
                action = 1 + actor * entity_v2.TILE_COUNT + tile
                spec = entity_v2.decode_action(action)
                self.assertEqual(spec.head, "battle")
                self.assertEqual(spec.family, "battle_basic")
                self.assertEqual((spec.actor, spec.tile), (actor, tile))
        self.assertEqual(entity_v2.decode_action(93).actor, 2)
        self.assertEqual(entity_v2.decode_action(93).tile, 30)

    def test_scroll_casts(self):
        for slot in range(4):
            spec = entity_v2.decode_action(entity_v2.LEGEND_CAST_SCROLL + slot)
            self.assertEqual(spec.family, "battle_scroll")
            self.assertEqual(spec.slot, slot)
            self.assertEqual(spec.head, "battle")

    def test_summon_casts(self):
        spec = entity_v2.decode_action(entity_v2.LEGEND_CAST_SUMMON)
        self.assertEqual((spec.actor, spec.slot, spec.tile), (0, 0, 0))
        spec = entity_v2.decode_action(entity_v2.ACTION_COUNT - 1)
        self.assertEqual(spec.family, "battle_summon")
        self.assertEqual((spec.actor, spec.slot, spec.tile), (2, 3, 30))
        self.assertEqual(spec.action, 591)

    def test_draft_actions(self):
        for index in range(12):
            spec = entity_v2.decode_action(entity_v2.LEGEND_PICK_CHAMPION + index)
            self.assertEqual(spec.family, "draft_champion")
            self.assertEqual(spec.champion, index + 1)
        for slot in range(3):
            spec = entity_v2.decode_action(entity_v2.LEGEND_PICK_LEADER + slot)
            self.assertEqual(spec.family, "draft_leader")
            self.assertEqual(spec.leader, slot)

    def test_camp_actions(self):
        expected = {
            94: "camp_continue",
            110: "camp_open_scroll",
            111: "camp_open_summon",
            112: "camp_open_upgrade",
            113: "camp_skip_scroll",
        }
        for action, family in expected.items():
            spec = entity_v2.decode_action(action)
            self.assertEqual((spec.head, spec.family), ("camp", family))
        for offer in range(3):
            self.assertEqual(
                entity_v2.decode_action(114 + offer).family, "camp_pick_summon"
            )
            self.assertEqual(entity_v2.decode_action(114 + offer).offer, offer)
            self.assertEqual(
                entity_v2.decode_action(117 + offer).family, "camp_pick_upgrade"
            )
        spec = entity_v2.decode_action(120)
        self.assertEqual((spec.side, spec.replace, spec.drop), (0, 0, 0))
        spec = entity_v2.decode_action(215)
        self.assertEqual((spec.side, spec.replace, spec.drop), (1, 15, 2))
        self.assertEqual(spec.family, "camp_scroll_swap")

    def test_full_partition_and_invalid_ids(self):
        families: dict[str, int] = {}
        for action in range(entity_v2.ACTION_COUNT):
            spec = entity_v2.decode_action(action)
            families[spec.family] = families.get(spec.family, 0) + 1
            self.assertEqual(spec.action, action)
            self.assertIn(spec.head, ("battle", "camp"))
        self.assertEqual(families["battle_end_turn"], 1)
        self.assertEqual(families["battle_basic"], 93)
        self.assertEqual(families["battle_scroll"], 4)
        self.assertEqual(families["battle_summon"], 372)
        self.assertEqual(families["camp_continue"], 1)
        self.assertEqual(families["draft_champion"], 12)
        self.assertEqual(families["draft_leader"], 3)
        self.assertEqual(families["camp_scroll_swap"], 96)
        self.assertEqual(sum(families.values()), entity_v2.ACTION_COUNT)
        battle = sum(v for k, v in families.items() if k.startswith("battle_"))
        self.assertEqual(battle, 470)
        for bad in (-1, entity_v2.ACTION_COUNT, 10_000):
            with self.assertRaises(ValueError):
                entity_v2.decode_action(bad)

    def test_constants_match_astrals_abi(self):
        try:
            try:
                from . import astrals
            except ImportError:
                import astrals
        except ImportError:
            self.skipTest("astrals.py not importable")
        self.assertEqual(entity_v2.OBS_FIELDS, astrals.LEGEND_LAST_SCROLL + 1)
        self.assertEqual(entity_v2.ACTION_COUNT, astrals.ACTION_COUNTS["legend-full"])
        self.assertEqual(entity_v2.TILE_COUNT, astrals.TILE_COUNT)
        self.assertEqual(entity_v2.LEGEND_CAST_SCROLL, astrals.LEGEND_CAST_SCROLL)
        self.assertEqual(entity_v2.LEGEND_CAST_SUMMON, astrals.LEGEND_CAST_SUMMON)
        self.assertEqual(entity_v2.TILE_MODIFIER_OBS, astrals.LEGEND_TILE_MODIFIERS)
        self.assertEqual(entity_v2.PREVIOUS_SKILL_OBS, astrals.LEGEND_PREVIOUS_SKILL)
        self.assertEqual(entity_v2.LAST_SCROLL_OBS, astrals.LEGEND_LAST_SCROLL)


class TestForward(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = small_model()

    def _run(self, obs, legal, candidates=None):
        if candidates is None:
            candidates = [candidates_of(row) for row in legal]
        return self.model(obs, legal, candidates)

    def test_shapes_and_finite_values(self):
        cases = {
            "battle": ([battle_obs(), battle_obs(turn=4)], [BATTLE_LEGAL, BATTLE_LEGAL]),
            "camp": ([camp_obs(), camp_obs(with_board=False)], [CAMP_LEGAL, CAMP_LEGAL]),
            "draft": ([draft_obs(), draft_obs((0, 5, 0))], [DRAFT_LEGAL, LEADER_LEGAL]),
            "terminal": ([terminal_obs()], [()]),
        }
        for name, (rows, masks) in cases.items():
            with self.subTest(phase=name):
                obs = torch.stack(rows)
                legal = torch.stack([legal_mask(m) for m in masks])
                out = self._run(obs, legal)
                self.assertEqual(out["scores"].shape, (len(rows), entity_v2.ACTION_COUNT))
                self.assertEqual(out["scores"].dtype, torch.float32)
                self.assertEqual(out["log_probs"].shape, out["scores"].shape)
                self.assertEqual(out["campaign_logit"].shape, (len(rows),))
                self.assertEqual(out["future_clear"].shape, (len(rows),))
                self.assertEqual(out["battle_logit"].shape, (len(rows),))
                self.assertTrue(torch.isfinite(out["campaign_logit"]).all())
                self.assertTrue(torch.isfinite(out["future_clear"]).all())
                self.assertTrue(torch.isfinite(out["battle_logit"]).all())
                self.assertTrue(((out["future_clear"] >= 0) & (out["future_clear"] <= 1)).all())
                self.assertTrue(torch.isneginf(out["scores"][~legal]).all())
                self.assertTrue(torch.isfinite(out["scores"][legal]).all())
                self.assertTrue(out["token_mask"][:, entity_v2.GLOBAL_TOKEN].all())

    def test_mixed_phase_batch(self):
        obs = torch.stack([battle_obs(), camp_obs(), draft_obs(), terminal_obs()])
        legal = torch.stack(
            [
                legal_mask(BATTLE_LEGAL),
                legal_mask(CAMP_LEGAL),
                legal_mask(DRAFT_LEGAL),
                legal_mask(()),
            ]
        )
        out = self._run(obs, legal)
        self.assertEqual(out["scores"].shape, (4, entity_v2.ACTION_COUNT))
        finite = torch.isfinite(out["scores"]).sum(dim=1)
        self.assertEqual(finite.tolist(), [len(BATTLE_LEGAL), len(CAMP_LEGAL), len(DRAFT_LEGAL), 0])
        for row, actions in enumerate((BATTLE_LEGAL, CAMP_LEGAL, DRAFT_LEGAL)):
            self.assertAlmostEqual(
                out["log_probs"][row].exp().sum().item(), 1.0, places=5
            )
            self.assertTrue(torch.isfinite(out["log_probs"][row][legal[row]]).all())
            self.assertTrue(torch.isneginf(out["log_probs"][row][~legal[row]]).all())
        # Terminal row: all scores -inf, all log-probs finite zeros, no NaN.
        self.assertTrue(torch.isneginf(out["scores"][3]).all())
        self.assertTrue(torch.isfinite(out["log_probs"][3]).all())
        self.assertTrue((out["log_probs"][3] == 0).all())
        self.assertFalse(torch.isnan(out["log_probs"]).any())

    def test_token_availability_mask(self):
        obs = torch.stack([battle_obs(), camp_obs(), draft_obs()])
        legal = torch.stack([legal_mask(BATTLE_LEGAL), legal_mask(CAMP_LEGAL), legal_mask(DRAFT_LEGAL)])
        out = self._run(obs, legal)
        mask = out["token_mask"]
        tile = slice(entity_v2.TILE_START, entity_v2.TILE_END)
        hero = slice(entity_v2.HERO_START, entity_v2.HERO_END)
        self.assertTrue(mask[0, tile].all())  # battle board available
        self.assertFalse(mask[1, tile].any())  # stale camp board masked
        self.assertFalse(mask[2, tile].any())
        self.assertTrue(mask[0, hero].all())
        self.assertTrue(mask[1, hero].all())
        self.assertEqual(int(mask[2].sum()), 2)  # global + one drafted champion
        self.assertTrue(mask[1, entity_v2.SCROLL_START:entity_v2.SCROLL_END].any())
        self.assertTrue(mask[1, entity_v2.OFFER_START:entity_v2.OFFER_END].any())
        self.assertFalse(mask[2, entity_v2.OFFER_START:entity_v2.OFFER_END].any())

    def test_masked_board_is_ignored_outside_battle(self):
        with_board = camp_obs(with_board=True)
        without_board = camp_obs(with_board=False)
        obs = torch.stack([with_board, without_board])
        legal = torch.stack([legal_mask(CAMP_LEGAL), legal_mask(CAMP_LEGAL)])
        out = self._run(obs, legal)
        assert_inf_aware_equal(self, out["scores"][0], out["scores"][1])
        self.assertTrue(torch.equal(out["token_mask"][0], out["token_mask"][1]))

    def test_illegal_and_non_candidate_actions(self):
        legal = legal_mask((0, 1, 33))
        out = self.model(battle_obs().unsqueeze(0), legal.unsqueeze(0), [[0, 1]])
        scores = out["scores"][0]
        self.assertTrue(torch.isfinite(scores[[0, 1]]).all())
        self.assertTrue(torch.isneginf(scores[33]))  # legal but not a candidate
        self.assertAlmostEqual(out["log_probs"][0].exp().sum().item(), 1.0, places=5)
        self.assertAlmostEqual(
            out["log_probs"][0][[0, 1]].exp().sum().item(), 1.0, places=5
        )
        self.assertTrue(torch.isneginf(out["log_probs"][0][2:]).all())

    def test_terminal_row_is_empty_safe(self):
        obs = terminal_obs().unsqueeze(0)
        legal = torch.zeros(1, entity_v2.ACTION_COUNT, dtype=torch.bool)
        out = self.model(obs, legal, [[]])
        self.assertTrue(torch.isneginf(out["scores"]).all())
        self.assertTrue(torch.isfinite(out["log_probs"]).all())
        self.assertFalse(torch.isnan(out["log_probs"]).any())
        self.assertTrue((out["log_probs"] == 0).all())
        for key in ("campaign_logit", "future_clear", "battle_logit"):
            self.assertTrue(torch.isfinite(out[key]).all(), key)

    def test_invalid_inputs_raise(self):
        legal = legal_mask(BATTLE_LEGAL).unsqueeze(0)
        obs = battle_obs().unsqueeze(0)
        with self.assertRaises(ValueError):
            self.model(obs[:, :-1], legal, [[0]])
        with self.assertRaises(ValueError):
            self.model(obs, legal[:, :-1], [[0]])
        with self.assertRaises(ValueError):
            self.model(obs, legal, [[entity_v2.ACTION_COUNT]])
        with self.assertRaises(ValueError):
            self.model(obs, legal, [[-3]])
        with self.assertRaises(TypeError):
            self.model(obs.float(), legal, [[0]])


class TestCandidatesAndMasking(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = small_model(seed=1)

    def test_action_id_to_candidate_mapping(self):
        obs = torch.stack([battle_obs(), camp_obs()])
        legal = torch.stack([legal_mask(BATTLE_LEGAL), legal_mask(CAMP_LEGAL)])
        candidates = [list(BATTLE_LEGAL), list(CAMP_LEGAL)]
        out = self.model(obs, legal, candidates)
        for row, expected in enumerate((BATTLE_LEGAL, CAMP_LEGAL)):
            mask = out["candidate_mask"][row]
            self.assertEqual(out["candidate_actions"][row][mask].tolist(), list(expected))
            self.assertTrue((out["candidate_actions"][row][~mask] == -1).all())
        # Every candidate that is legal is scored; padding is -inf.
        self.assertTrue(torch.isfinite(out["candidate_scores"][out["candidate_mask"]]).all())
        self.assertTrue(torch.isneginf(out["candidate_scores"][~out["candidate_mask"]]).all())
        padded = self.model(obs[:1], legal[:1], torch.tensor([[0, 1, -1, -1]]))
        self.assertTrue(torch.isneginf(padded["candidate_scores"][0, 2:]).all())
        self.assertTrue(torch.isfinite(padded["candidate_scores"][0, :2]).all())

    def test_padding_invariance_for_candidates(self):
        obs = battle_obs().unsqueeze(0)
        legal = legal_mask(BATTLE_LEGAL).unsqueeze(0)
        base = self.model(obs, legal, [list(BATTLE_LEGAL)])
        padded = self.model(
            obs,
            legal,
            torch.tensor([list(BATTLE_LEGAL) + [-1] * 5]),
            torch.tensor([[True] * len(BATTLE_LEGAL) + [False] * 5]),
        )
        self.assertTrue(
            torch.allclose(
                base["candidate_scores"][0],
                padded["candidate_scores"][0, : len(BATTLE_LEGAL)],
                atol=1e-6,
                rtol=1e-6,
            )
        )
        assert_inf_aware_equal(self, base["scores"][0], padded["scores"][0])
        self.assertTrue(torch.isneginf(padded["candidate_scores"][0, len(BATTLE_LEGAL):]).all())

    def test_padding_invariance_for_rows(self):
        obs = torch.stack([battle_obs(), camp_obs(), draft_obs()])
        legal = torch.stack(
            [legal_mask(BATTLE_LEGAL), legal_mask(CAMP_LEGAL), legal_mask(DRAFT_LEGAL)]
        )
        candidates = [list(BATTLE_LEGAL), list(CAMP_LEGAL), list(DRAFT_LEGAL)]
        full = self.model(obs, legal, candidates)
        for row in range(3):
            single = self.model(obs[row : row + 1], legal[row : row + 1], [candidates[row]])
            for key in ("scores", "campaign_logit", "future_clear", "battle_logit"):
                assert_inf_aware_equal(self, full[key][row], single[key][0])
            self.assertTrue(
                torch.equal(full["token_mask"][row], single["token_mask"][0])
            )

    def test_hero_tile_map_and_override(self):
        obs = battle_obs().unsqueeze(0)
        derived = self.model.hero_tile_map(obs)
        self.assertEqual(derived.tolist(), [list(HERO_TILES)])
        dead = battle_obs()
        dead[8 + HERO_TILES[1] * 7 + 3] = 0  # remove the Acolyte from the board
        self.assertEqual(self.model.hero_tile_map(dead.unsqueeze(0))[0, 1].item(), -1)
        legal = legal_mask(BATTLE_LEGAL).unsqueeze(0)
        base = self.model(obs, legal, [list(BATTLE_LEGAL)])
        moved = self.model(
            obs, legal, [list(BATTLE_LEGAL)], hero_tiles=torch.tensor([[0, 1, 2]])
        )
        self.assertFalse(
            torch.allclose(base["candidate_scores"], moved["candidate_scores"])
        )

    def test_preview_features_change_scores(self):
        obs = battle_obs().unsqueeze(0)
        legal = legal_mask((1, 33)).unsqueeze(0)
        candidates = [[1, 33]]
        base = self.model(obs, legal, candidates)
        preview = torch.zeros(1, 2, len(entity_v2.PREVIEW_FEATURES))
        preview[0, 0] = torch.tensor([3.0, 12.0, 0.0, 1.0, 0.0])
        preview[0, 1] = torch.tensor([1.0, 0.0, 6.0, 0.0, 1.0])
        with_preview = self.model(obs, legal, candidates, preview=preview)
        self.assertFalse(
            torch.allclose(base["candidate_scores"], with_preview["candidate_scores"])
        )
        nan_preview = preview.clone()
        nan_preview[0, 0, 0] = float("nan")
        masked = self.model(obs, legal, candidates, preview=nan_preview)
        self.assertTrue(torch.isfinite(masked["candidate_scores"]).all())
        self.assertTrue(torch.isfinite(masked["scores"][legal]).all())
        self.assertTrue(torch.isneginf(masked["scores"][~legal]).all())


class TestGradients(unittest.TestCase):
    def _mixed_batch(self):
        obs = torch.stack([battle_obs(), camp_obs(), draft_obs(), terminal_obs()])
        legal = torch.stack(
            [
                legal_mask(BATTLE_LEGAL),
                legal_mask(CAMP_LEGAL),
                legal_mask(DRAFT_LEGAL),
                legal_mask(()),
            ]
        )
        candidates = [list(BATTLE_LEGAL), list(CAMP_LEGAL), list(DRAFT_LEGAL), []]
        return obs, legal, candidates

    def test_both_heads_encoder_and_values_receive_gradients(self):
        model = small_model(seed=2)
        model.train()
        obs, legal, candidates = self._mixed_batch()
        out = model(obs, legal, candidates)
        actions = torch.tensor([33, 114, 97, 0])
        row_mask = torch.tensor([True, True, True, False])
        loss = entity_v2.policy_cross_entropy(out["log_probs"], actions, row_mask)
        loss = loss + 0.5 * torch.nn.functional.binary_cross_entropy_with_logits(
            out["campaign_logit"], torch.tensor([1.0, 0.0, 1.0, 0.0])
        )
        loss = loss + 0.25 * torch.nn.functional.mse_loss(
            out["future_clear"], torch.tensor([0.5, 0.2, 0.8, 0.1])
        )
        loss = loss + 0.25 * torch.nn.functional.binary_cross_entropy_with_logits(
            out["battle_logit"], torch.tensor([1.0, 0.0, 1.0, 0.0])
        )
        loss.backward()
        grads = {name: p.grad for name, p in model.named_parameters()}
        expected_nonzero = (
            "encoder.0.qkv.weight",
            "encoder.0.ffn.0.weight",
            "encoder.1.qkv.weight",
            "battle_candidate.0.weight",
            "camp_candidate.0.weight",
            "campaign_out.weight",
            "future_out.weight",
            "battle_out.weight",
            "value_trunk.0.weight",
            "global_encoder.0.weight",
            "tile_encoder.0.weight",
            "hero_encoder.0.weight",
            "champion_id.weight",
            "tile_bias",
        )
        for name in expected_nonzero:
            grad = grads[name]
            self.assertIsNotNone(grad, name)
            self.assertGreater(float(grad.abs().sum()), 0.0, name)
        self.assertGreater(float(model.champion_id.weight.grad[1:].abs().sum()), 0.0)
        self.assertGreater(float(model.battle_candidate[0].weight.grad.abs().sum()), 0.0)
        self.assertGreater(float(model.camp_candidate[0].weight.grad.abs().sum()), 0.0)

    def test_head_routing_isolation(self):
        battle_obs_batch = battle_obs().unsqueeze(0)
        battle_legal = legal_mask(BATTLE_LEGAL).unsqueeze(0)
        model = small_model(seed=3)
        out = model(battle_obs_batch, battle_legal, [list(BATTLE_LEGAL)])
        entity_v2.policy_cross_entropy(
            out["log_probs"], torch.tensor([33]), torch.tensor([True])
        ).backward()
        camp_grad = model.camp_candidate[0].weight.grad
        self.assertTrue(camp_grad is None or float(camp_grad.abs().sum()) == 0.0)
        self.assertGreater(float(model.battle_candidate[0].weight.grad.abs().sum()), 0.0)

        model = small_model(seed=4)
        out = model(camp_obs().unsqueeze(0), legal_mask(CAMP_LEGAL).unsqueeze(0),
                    [list(CAMP_LEGAL)])
        entity_v2.policy_cross_entropy(
            out["log_probs"], torch.tensor([114]), torch.tensor([True])
        ).backward()
        battle_grad = model.battle_candidate[0].weight.grad
        self.assertTrue(battle_grad is None or float(battle_grad.abs().sum()) == 0.0)
        self.assertGreater(float(model.camp_candidate[0].weight.grad.abs().sum()), 0.0)


class TestCheckpoint(unittest.TestCase):
    def _outputs(self, model, obs, legal, candidates):
        model.eval()
        with torch.no_grad():
            return model(obs, legal, candidates)

    def test_roundtrip_preserves_outputs_and_metadata(self):
        torch.manual_seed(5)
        model = entity_v2.EntityV2(
            entity_v2.EntityV2Config(d_model=64, layers=2, heads=4, ffn_width=192)
        )
        obs = torch.stack([battle_obs(), camp_obs()])
        legal = torch.stack([legal_mask(BATTLE_LEGAL), legal_mask(CAMP_LEGAL)])
        candidates = [list(BATTLE_LEGAL), list(CAMP_LEGAL)]
        before = self._outputs(model, obs, legal, candidates)
        manifest = "a" * 64
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "entity_v2.pt"
            saved = entity_v2.save_checkpoint(
                model, path, data_manifest_sha256=manifest
            )
            self.assertTrue(saved.exists())
            self.assertFalse(Path(str(saved) + ".tmp").exists())
            loaded, metadata = entity_v2.load_checkpoint(path)
            self.assertEqual(metadata["abi"], "v6")
            self.assertEqual(metadata["feature_schema"], entity_v2.FEATURE_SCHEMA)
            self.assertEqual(metadata["data_manifest_sha256"], manifest)
            self.assertEqual(metadata["model_config"]["d_model"], 64)
            after = self._outputs(loaded, obs, legal, candidates)
            for key in ("scores", "log_probs", "campaign_logit", "future_clear", "battle_logit"):
                assert_inf_aware_equal(self, before[key], after[key])
            self.assertEqual(loaded.parameter_count(), model.parameter_count())

    def test_rejects_wrong_abi_schema_and_manifest(self):
        model = small_model(seed=6)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "checkpoint.pt"
            entity_v2.save_checkpoint(model, path, data_manifest_sha256="b" * 64)
            payload = torch.load(path, map_location="cpu", weights_only=True)

            for key, value in (
                ("abi", "v5"),
                ("feature_schema", "entity_v2/other"),
                ("obs_fields", 447),
                ("action_count", 95),
            ):
                tampered = dict(payload)
                tampered[key] = value
                bad = Path(directory) / f"bad_{key}.pt"
                torch.save(tampered, bad)
                with self.assertRaises(entity_v2.CheckpointCompatibilityError) as context:
                    entity_v2.load_checkpoint(bad)
                self.assertIn(str(value), str(context.exception))

            with self.assertRaises(entity_v2.CheckpointCompatibilityError):
                entity_v2.load_checkpoint(path, expected_manifest_sha256="c" * 64)
            with self.assertRaises(entity_v2.CheckpointCompatibilityError):
                entity_v2.load_checkpoint(path, expected_abi="v7")

    def test_optimizer_state_roundtrip(self):
        model = small_model(seed=7)
        optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "checkpoint.pt"
            entity_v2.save_checkpoint(model, path, optimizer=optimizer)
            _, metadata = entity_v2.load_checkpoint(path)
            self.assertIn("optimizer_state_dict", metadata)
            self.assertIn("state", metadata["optimizer_state_dict"])


class TestPolicyWrapper(unittest.TestCase):
    def test_wrapper_scores_every_legal_action(self):
        torch.manual_seed(8)
        policy = entity_v2.EntityV2Policy(d_model=64, layers=2, heads=4, ffn_width=192)
        policy.eval()
        obs = torch.stack([battle_obs(), camp_obs(), draft_obs()])
        legal = torch.stack(
            [legal_mask(BATTLE_LEGAL), legal_mask(CAMP_LEGAL), legal_mask(DRAFT_LEGAL)]
        )
        out = policy(obs, legal)
        self.assertIn("logits", out)
        self.assertIs(out["logits"], out["scores"])
        self.assertEqual(out["scores"].shape, (3, entity_v2.ACTION_COUNT))
        self.assertTrue(torch.isneginf(out["scores"][~legal]).all())
        self.assertTrue(torch.isfinite(out["scores"][legal]).all())
        for row in range(3):
            self.assertAlmostEqual(out["log_probs"][row].exp().sum().item(), 1.0, places=5)
            self.assertEqual(
                int(out["candidate_mask"][row].sum()),
                int(legal[row].sum()),
            )
            self.assertEqual(
                set(out["candidate_actions"][row][out["candidate_mask"][row]].tolist()),
                set(torch.nonzero(legal[row]).flatten().tolist()),
            )
        for key in ("campaign_logit", "future_clear", "battle_logit"):
            self.assertTrue(torch.isfinite(out[key]).all())

    def test_constructor_styles_match_trainer_contract(self):
        for policy in (
            entity_v2.EntityV2Policy(d_model=32, layers=1, heads=2, ffn_width=64),
            entity_v2.EntityV2Policy(
                {"d_model": 32, "layers": 1, "heads": 2, "ffn_width": 64}
            ),
            entity_v2.EntityV2Policy(),
        ):
            self.assertIsInstance(policy, entity_v2.EntityV2)
            self.assertIsInstance(policy.config, entity_v2.EntityV2Config)

    def test_wrapper_terminal_batch(self):
        policy = entity_v2.EntityV2Policy(d_model=32, layers=1, heads=2, ffn_width=64)
        legal = torch.zeros(2, entity_v2.ACTION_COUNT, dtype=torch.bool)
        out = policy(torch.stack([terminal_obs(), terminal_obs()]), legal)
        self.assertTrue(torch.isneginf(out["scores"]).all())
        self.assertTrue(torch.isfinite(out["log_probs"]).all())
        self.assertTrue((out["log_probs"] == 0).all())
        self.assertEqual(out["candidate_mask"].sum().item(), 0)

    def test_wrapper_checkpoint_roundtrip_keeps_wrapper(self):
        policy = entity_v2.EntityV2Policy(d_model=64, layers=2, heads=4, ffn_width=192)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "policy.pt"
            entity_v2.save_checkpoint(policy, path)
            loaded, metadata = entity_v2.load_checkpoint(path)
        self.assertIsInstance(loaded, entity_v2.EntityV2Policy)
        self.assertEqual(metadata["policy_class"], "EntityV2Policy")

    def test_wrapper_gradients(self):
        policy = entity_v2.EntityV2Policy(d_model=64, layers=2, heads=4, ffn_width=192)
        policy.train()
        legal = legal_mask(BATTLE_LEGAL).unsqueeze(0)
        out = policy(battle_obs().unsqueeze(0), legal)
        entity_v2.policy_cross_entropy(
            out["logits"], torch.tensor([33]), torch.tensor([True])
        ).backward()
        self.assertGreater(
            float(policy.encoder[0].qkv.weight.grad.abs().sum()), 0.0
        )
        self.assertGreater(
            float(policy.battle_candidate[0].weight.grad.abs().sum()), 0.0
        )


class TestSmokeConfiguration(unittest.TestCase):
    def test_small_config_is_fast_on_cpu(self):
        torch.manual_seed(9)
        model = entity_v2.EntityV2(
            entity_v2.EntityV2Config(d_model=64, layers=2, heads=4, ffn_width=192)
        )
        model.eval()
        obs = torch.stack([battle_obs(), camp_obs(), draft_obs(), terminal_obs()] * 2)
        legal = torch.stack(
            [
                legal_mask(BATTLE_LEGAL),
                legal_mask(CAMP_LEGAL),
                legal_mask(DRAFT_LEGAL),
                legal_mask(()),
            ]
            * 2
        )
        candidates = [
            list(BATTLE_LEGAL),
            list(CAMP_LEGAL),
            list(DRAFT_LEGAL),
            [],
        ] * 2
        with torch.no_grad():
            start = time.perf_counter()
            for _ in range(5):
                out = model(obs, legal, candidates)
            elapsed = time.perf_counter() - start
        self.assertTrue(torch.isfinite(out["scores"][legal]).all())
        self.assertLess(model.parameter_count(), 1_000_000)
        self.assertLess(elapsed, 10.0, f"smoke forward took {elapsed:.2f}s")
        print(f"\n[entity_v2 smoke] 5 x B=8 forward: {elapsed * 1000:.0f} ms, "
              f"params={model.parameter_count()}")


class TestImportWithoutRustLibrary(unittest.TestCase):
    def test_module_imports_without_simulator_library(self):
        root = Path(__file__).resolve().parents[1]
        code = (
            "import sys; sys.path.insert(0, 'python');"
            "import entity_v2;"
            "m = entity_v2.EntityV2(entity_v2.EntityV2Config("
            "d_model=32, layers=1, heads=2, ffn_width=64));"
            "print(m.parameter_count())"
        )
        environment = dict(os.environ)
        environment["ASTRALS_SIM_LIBRARY"] = "/nonexistent/libastrals_sim.so"
        result = subprocess.run(
            [sys.executable, "-c", code],
            cwd=root,
            env=environment,
            capture_output=True,
            text=True,
            timeout=120,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertGreater(int(result.stdout.strip().splitlines()[-1]), 0)


if __name__ == "__main__":
    unittest.main()
