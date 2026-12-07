"""Shared CPU policy/value network for fully unlocked Legend campaigns."""

from pathlib import Path
import json

import torch
from torch import nn

from astrals import (
    ACTION_COUNT, ACTION_COUNTS, LEGEND_BATTLE_OBS, LEGEND_CAST_SCROLL, LEGEND_CAST_SUMMON,
    LEGEND_HASTE, LEGEND_LUNGE, LEGEND_RECENT_MOVERS, LEGEND_SUMMON_SPENT, TILE_COUNT,
)

CATALOG = Path(__file__).resolve().parents[1] / "data/legend-camp-catalog.json"
# Catalog roster IDs to the Rust battle job codes stored on board tiles.
CHAMPION_TILE_JOBS = (0, 2, 43, 37, 38, 44, 40, 3, 45, 41, 42, 1, 39)


class LegendPolicy(nn.Module):
    scenario = "legend-full"
    camp = False  # The early two-battle fixture has separate evaluation baselines.

    def __init__(self, architecture="mlp", width=48):
        super().__init__()
        self.architecture = architecture
        catalog = json.loads(CATALOG.read_text())
        self.roster_id = nn.Embedding(13, 8, padding_idx=0)
        self.scroll_id = nn.Embedding(len(catalog["spells"]) + 1, 8, padding_idx=0)
        self.summon_id = nn.Embedding(len(catalog["summons"]) + 1, 8, padding_idx=0)
        self.upgrade_id = nn.Embedding(len(catalog["passives"]) + 1, 8, padding_idx=0)
        self.job_id = nn.Embedding(47, 8, padding_idx=0)
        self.phase_id = nn.Embedding(5, 8)
        self.map_id = nn.Embedding(51, 8, padding_idx=0)
        self.offer_id = nn.Embedding(4, 8, padding_idx=0)
        self.slot_id = nn.Embedding(4, 8, padding_idx=0)
        self.register_buffer("champion_tile_jobs", torch.tensor(CHAMPION_TILE_JOBS))
        self.register_buffer("flag_bits", 1 << torch.arange(8))
        self.register_buffer("party_slots", torch.arange(1, 4))
        self.register_buffer("board_scale", torch.tensor([5, 5, 1, 24, 24]))
        self.register_buffer("run_scale", torch.tensor([3, 2, 220, 8, 20, 40]))
        self.board_encoder = nn.Sequential(nn.Linear(21, width), nn.SiLU())
        # Globals plus three roster and leader tokens, four scroll slots,
        # three summon summaries, upgrades and the current offer.
        self.run_encoder = nn.Sequential(nn.Linear(182, width * 2), nn.SiLU(),
                                         nn.Linear(width * 2, width), nn.SiLU())
        if architecture in {"attention", "entity"}:
            self.board_context = nn.TransformerEncoder(
                nn.TransformerEncoderLayer(width, 4, width * 2, dropout=0, batch_first=True,
                                           norm_first=True, activation="gelu"),
                2, norm=nn.LayerNorm(width), enable_nested_tensor=False,
            )
        elif architecture != "mlp":
            raise ValueError(f"unknown Legend architecture: {architecture}")
        self.shared = nn.Sequential(nn.Linear(width * 3, width), nn.SiLU(),
                                    nn.Linear(width, width), nn.SiLU())
        self.actor = nn.Linear(width * 2 + 3, width)
        self.destination = nn.Linear(width, width)
        self.end_turn = nn.Linear(width, 1)
        self.cast = nn.Sequential(nn.Linear(width + 8, width), nn.SiLU(), nn.Linear(width, 1))
        self.summon_query = nn.Sequential(nn.Linear(width + 9, width), nn.SiLU(), nn.Linear(width, width))
        if architecture == "entity":
            self.basic_skill_id = nn.Embedding(13, 8, padding_idx=0)
            self.actor_loadout = nn.Sequential(nn.Linear(8 * 5, width), nn.SiLU())
            self.actor_condition = nn.Linear(width, width, bias=False)
            self.camp_candidates = CampCandidates(width)
        self.outside = nn.Sequential(nn.Linear(width, width), nn.SiLU(),
                                     nn.Linear(width, 5 if architecture == "entity" else LEGEND_CAST_SCROLL - ACTION_COUNT))
        self.value = nn.Linear(width, 1)
        self.inv_scale = width ** -0.5

    def forward(self, obs, legal):
        tiles = obs[:, 8:LEGEND_BATTLE_OBS].reshape(-1, TILE_COUNT, 7).long()
        run = obs[:, LEGEND_BATTLE_OBS:LEGEND_HASTE.start].long()
        roster = run[:, :3]
        phase = obs[:, 0].long()
        job = tiles[..., 3]
        stats = tiles[..., (0, 1, 2, 4, 5)] / self.board_scale
        flags = ((tiles[..., 6, None] & self.flag_bits) != 0).float()
        board = self.board_encoder(torch.cat((stats, flags, self.job_id(job)), dim=-1))
        leader = self.slot_id(run[:, 3])
        scrolls = self.scroll_id(run[:, 4:8])
        summon_slots = self.summon_id(run[:, 8:20]).reshape(-1, 3, 4, 8)
        summon_spent = obs[:, LEGEND_SUMMON_SPENT].reshape(-1, 3, 4, 1).to(board.dtype)
        summons = (summon_slots * (1 - summon_spent)).sum(dim=2)
        upgrades = run[:, 20:34].reshape(-1, 7, 2)
        upgraded = self.roster_id(upgrades[..., 0]) + self.upgrade_id(upgrades[..., 1])
        offer_kind = run[:, 34]
        offer = run[:, 36:42]
        is_upgrade = offer_kind[:, None] == 3
        scroll_offer = self.scroll_id(offer.masked_fill(offer_kind[:, None] != 1, 0))
        summon_offer = self.summon_id(offer.masked_fill(offer_kind[:, None] != 2, 0))
        upgrade_offer = self.upgrade_id(offer[:, 1::2].masked_fill(~is_upgrade, 0))
        upgrade_owner = self.roster_id(offer[:, ::2].masked_fill(~is_upgrade, 0))
        offer_repr = (scroll_offer + summon_offer).flatten(1)
        offer_repr = offer_repr + torch.stack((upgrade_owner, upgrade_offer), dim=2).flatten(1)
        run_repr = self.run_encoder(torch.cat((
            obs[:, (1, 2, 4, 5, 6, 7)] / self.run_scale,
            self.phase_id(phase), self.map_id(obs[:, 3].long() + 1),
            self.roster_id(roster).flatten(1), leader, scrolls.flatten(1), summons.flatten(1),
            upgraded.sum(dim=1), self.offer_id(offer_kind), self.slot_id(run[:, 35]), offer_repr,
        ), dim=1))
        champion_job = self.champion_tile_jobs[roster]
        positions = (job[:, None] == champion_job[..., None]) & (champion_job[..., None] != 0)
        if self.architecture == "entity":
            roster_tokens = self.roster_id(roster)
            owns_upgrade = (roster[..., None] == upgrades[:, None, :, 0]) & (roster[..., None] != 0)
            actor_upgrades = owns_upgrade.to(board.dtype) @ self.upgrade_id(upgrades[..., 1])
            actor_leader = (run[:, 3, None] == self.party_slots).unsqueeze(-1) * leader[:, None, :]
            loadout = self.actor_loadout(torch.cat((roster_tokens, self.basic_skill_id(roster),
                                                   summons, actor_upgrades, actor_leader), dim=-1))
            board = board + positions.transpose(1, 2).to(board.dtype) @ loadout
        if self.architecture in {"attention", "entity"}:
            contextual = self.board_context(torch.cat((run_repr[:, None], board), dim=1))
            run_repr, board = contextual[:, 0], contextual[:, 1:]
        shared = self.shared(torch.cat((run_repr, board.mean(1), board.amax(1)), dim=1))
        party = positions.to(board.dtype) @ board
        recent = obs[:, LEGEND_RECENT_MOVERS]
        recency = (recent[:, :, None] == self.party_slots)
        rank_score = (recency * self.party_slots.flip(0)[None, :, None]).sum(1) / 3
        details = torch.stack((obs[:, LEGEND_HASTE] / 8, obs[:, LEGEND_LUNGE].float(),
                               rank_score), dim=-1)
        actor = self.actor(torch.cat((party, shared[:, None].expand(-1, 3, -1), details), dim=-1))
        if self.architecture == "entity":
            actor = actor + self.actor_condition(loadout)
        destinations = self.destination(board).transpose(1, 2)
        movement = (actor @ destinations * self.inv_scale).flatten(1)
        summon_queries = self.summon_query(torch.cat((
            actor[:, :, None].expand(-1, -1, 4, -1), summon_slots, summon_spent,
        ), dim=-1)).flatten(1, 2)
        summon_cast = (summon_queries @ destinations * self.inv_scale).flatten(1)
        scroll_cast = self.cast(torch.cat((scrolls, shared[:, None].expand(-1, 4, -1)), dim=-1))
        outside = self.outside(shared)
        if self.architecture == "entity":
            outside = self.camp_candidates(self, shared, outside, loadout, scrolls, scroll_offer,
                                           summon_offer, upgrade_owner, upgrade_offer, run[:, 35])
        logits = torch.cat((self.end_turn(shared), movement, outside, scroll_cast.squeeze(-1),
                            summon_cast), dim=1)
        return logits.masked_fill(~legal, -torch.inf), self.value(shared).squeeze(-1)


class CampCandidates(nn.Module):
    """Score offered entities and scroll swaps in Rust's action ID order."""

    def __init__(self, width):
        super().__init__()
        # Rust layout is (offer side * 16 + replacement bit mask) * 3 + discard.
        # Discard 0 keeps both gains, 1 drops the first, and 2 drops the second.
        slots = torch.arange(4)
        incoming = torch.arange(2)
        self.register_buffer("burn", ((torch.arange(16)[:, None] >> slots) & 1).float())
        self.register_buffer("keep_offer", (torch.arange(3)[:, None] != (1 << incoming)).float())
        self.draft = nn.Linear(16, width)
        self.summon = nn.Linear(width + 8, width)
        self.upgrade = nn.Linear(16, width)
        self.swap = nn.Linear(16, width)
        self.query = nn.Linear(width, width * 5)
        self.scale = width ** -0.5

    def forward(self, policy, state, control_logits, loadout, scrolls, scroll_offer,
                summon_offer, upgrade_owner, upgrade_offer, summon_owner):
        batch = len(state)
        queries = self.query(state).reshape(batch, 5, -1)
        champion = policy.party_slots.new_tensor(range(1, len(CHAMPION_TILE_JOBS)))
        choices = self.draft(torch.cat((policy.roster_id(champion), policy.basic_skill_id(champion)), dim=-1))
        owner = loadout.gather(1, (summon_owner - 1).clamp_min(0)[:, None, None].expand(-1, 1, loadout.size(-1)))
        owner = owner * (summon_owner != 0)[:, None, None]
        summons = self.summon(torch.cat((summon_offer[:, :3], owner.expand(-1, 3, -1)), dim=-1))
        upgrades = self.upgrade(torch.cat((upgrade_owner, upgrade_offer), dim=-1))
        discarded = self.burn @ scrolls
        remaining_offer = self.keep_offer @ scroll_offer[:, :4].reshape(batch, 2, 2, 8)
        swap_shape = (batch, 2, 16, 3, 8)
        swaps = self.swap(torch.cat((discarded[:, None, :, None].expand(swap_shape),
                                     remaining_offer[:, :, None, :].expand(swap_shape)), dim=-1).flatten(1, 3))
        def score(candidates, query):
            return (candidates * query[:, None]).sum(-1) * self.scale

        return torch.cat((control_logits[:, :1], score(choices, queries[:, 0]),
                          score(loadout, queries[:, 1]), control_logits[:, 1:],
                          score(summons, queries[:, 2]), score(upgrades, queries[:, 3]),
                          score(swaps, queries[:, 4])), dim=1)


assert ACTION_COUNTS["legend-full"] == LEGEND_CAST_SUMMON + 12 * TILE_COUNT
