"""Optional ``entity_v2`` policy/value architecture for Legend 12 (ABI v6).

This module is intentionally standalone: importing it does not import
``astrals`` and never loads the Rust simulator library.  The only optional
side effect is reading ``data/legend-camp-catalog.json`` when a model is
constructed (for scroll power tags); a missing catalog degrades to an
explicit "unknown" flag instead of failing.

ABI alignment
-------------
``legend-full`` (ABI v6) exposes 448 ``int16`` observation fields and 592
action ids.  The offsets below mirror ``python/astrals.py`` and
``src/legend/campaign.rs`` / ``src/legend/camp.rs``:

=============================  =========================================
observation slice              content
=============================  =========================================
``obs[0]``                     phase (0 battle, 1 camp, 2 victory,
                               3 defeat, 4 draft)
``obs[1]``, ``obs[2]``         region, encounter (0-based)
``obs[3]``                     map/scenario index (``-1`` in draft)
``obs[4]``, ``obs[5]``         XP, level
``obs[6]``, ``obs[7]``         battle turn, remaining actions
``obs[8:225]``                 31 tiles x 7 fields
                               (x, y, blocked, job, hp, max_hp, flags)
``obs[225:228]``               roster champion codes (1..12, 0 = empty)
``obs[228]``                   leader party slot (1..3, 0 = none)
``obs[229:233]``               4 scroll slot codes (0 = empty)
``obs[233:245]``               3 heroes x 4 summon codes
``obs[245:259]``               7 equipped upgrades x (owner code, passive)
``obs[259:267]``               camp offer: kind, owner, then 6 payload
                               fields (scroll: 2 sides x 2 codes;
                               summon: 3 codes; upgrade: 3 owner/id pairs)
``obs[267:270]``               hero haste
``obs[270:273]``               hero lunge flags
``obs[273:276]``               recent mover party slots (1..3, 0 = none)
``obs[276:288]``               3 heroes x 4 summon-spent flags
``obs[288:443]``               31 tiles x 5 modifiers
                               (mark, revenge, damage_up, damage_down,
                               activated)
``obs[443]``                   previous skill (0 none, >0 basic skill,
                               <0 summon)
``obs[444:447]``               overkill, extra XP, minions killed
``obs[447]``                   last scroll cast this battle (1-based code)
=============================  =========================================

Action ids (``src/legend/campaign.rs``)::

    0              end turn
    1..93          1 + actor * 31 + destination tile (basic skill)
    94             camp continue
    95..106        draft champions (95 + champion index, code = index + 1)
    107..109       draft leader (party slot)
    110..113       open scrolls / summons / upgrades, skip scrolls
    114..116       pick a summon offer
    117..119       pick an upgrade offer
    120..215       scroll replacement 120 + (side * 16 + replace) * 3 + drop
    216..219       scroll cast 216 + scroll slot
    220..591       summon cast 220 + (hero * 4 + summon slot) * 31 + tile

All 64 tokens share one pre-norm self-attention stack.  The board is
therefore connected to every other token group through joint attention
(concatenated key/value), and token-type / slot / owner embeddings tell
the encoder which group a token belongs to.  Tile-tile attention carries
a per-head learned bias indexed by the discrete relative coordinate
``(dy, dx)``; the table covers ``dy in [-6, 6]`` and ``dx in [-4, 4]``,
which is exactly the ABI board coordinate range (``x in 1..5``,
``y in -3..3``).  Non-tile pairs receive no coordinate bias.

Token layout (64 tokens)
------------------------
=============================  =====  =====================================
group                          count  offset
=============================  =====  =====================================
global                         1      0
tile                           31     1
hero                           3      32
scroll slot                    4      35
summon slot                    12     39
equipped upgrade               7      51
camp offer entity              6      58
=============================  =====  =====================================

Tensor contract
---------------
``forward(obs, legal, candidates, candidate_mask=None, *, phase=None,
preview=None, preview_mask=None, hero_tiles=None, return_tokens=False)``

* ``obs``: ``int16/int32/int64`` tensor ``[B, 448]`` (dtype is normalised
  to ``int64``; values may be negative).
* ``legal``: bool tensor ``[B, 592]``.  ``True`` marks a legal action.
* ``candidates``: ragged ``Sequence[Sequence[int]]`` of length ``B`` or an
  ``int64`` tensor ``[B, K]`` padded with ``-1``.  Candidate ids must be
  unique per row; duplicates keep the maximum score.
* ``candidate_mask``: optional bool ``[B, K]``; defaults to
  ``candidates >= 0`` for tensor input.
* ``phase``: optional ``int64`` ``[B]``; defaults to ``obs[:, 0]``.
* ``preview``: optional float ``[B, K, 5]`` candidate-aligned preview
  features in the order ``(distance, damage, heal, kills, cost)``.
* ``preview_mask``: optional bool ``[B, K]`` or ``[B, K, 5]``; defaults to
  ``torch.isfinite(preview)``.  Missing features are zero-filled and
  carry an explicit presence bit.
* ``hero_tiles``: optional ``int64`` ``[B, 3]`` authoritative hero -> tile
  map (``-1`` unknown).  When omitted it is derived from the roster
  champion codes and the tile job codes (see below).
* ``return_tokens``: when true the output also contains
  ``token_states`` ``[B, 64, d_model]``.

Outputs (all float32 unless noted)::

    scores             [B, 592]  candidate score scattered per action id;
                                 every illegal action is -inf
    log_probs          [B, 592]  masked log-softmax over finite scores;
                                 all-zero (finite) on terminal rows
    candidate_scores   [B, K]    score per candidate, -inf when padded or
                                 illegal
    candidate_actions  [B, K]    int64, -1 for padding
    candidate_mask     [B, K]    bool
    campaign_logit     [B]       campaign victory logit
    future_clear       [B]       sigmoid in [0, 1] = future clears / 12
    future_clear_count [B]       future_clear * 12
    battle_logit       [B]       current battle victory logit; supervise it
                                 only on battle rows
    token_mask         [B, 64]   bool per-token availability
    phase              [B]       int64

Hero -> board mapping assumption
--------------------------------
The ABI does not expose a unit slot index on board tiles, only the job
code.  ``CHAMPION_JOB_CODES`` maps a roster champion code (catalog order
+ 1) to the Rust ``Job`` discriminant + 1 stored in ``obs[8 + 7*t + 3]``.
That mapping was verified against the simulator for all 12 champions
(``src/legend/battle.rs`` ``define_jobs!`` order).  The first three party
units are roster slots 0, 1, 2, so hero ``s`` is the tile whose job code
equals ``CHAMPION_JOB_CODES[roster[s]]``.  Champion job codes are 1..12;
enemy and minion job codes are >= 13, so the match is unambiguous.  A dead
hero has no tile (``-1``).  Callers with authoritative Rust state may
override the map with ``hero_tiles``.

Integration helpers
-------------------
``EntityV2Policy`` is a thin subclass whose ``forward(obs, legal)`` scores
every legal action (the candidate list is built from the mask) and returns
the same mapping plus ``logits`` as an alias of ``scores``.  That matches
the candidate-scoring interface used by ``python/train_offline.py`` and
``python/legend_policy.py``.  :func:`save_checkpoint` /
:func:`load_checkpoint` persist the weights together with the model config,
ABI ``v6``, feature schema and an optional data-manifest SHA-256; loading
rejects a mismatched ABI, schema, observation width or manifest.

Known limitations
-----------------
* Tile observations carry no faction bit.  ``job <= 12`` identifies the
  three party champions (verified invariant); every other occupied tile
  is counted as non-party, which also counts player-owned summons as
  enemies in the global board summaries.
* The ABI does not expose the *incoming* scroll offer payload beyond six
  fields, nor offer power; scroll power comes from the static catalog and
  is marked missing when the catalog is unavailable.
* Camp/draft observations retain the last battle's board; tile tokens are
  masked outside the battle phase so stale board data never reaches the
  encoder as a key.
* No faction, line-of-sight, cooldown or per-ability metadata beyond the
  skill/summon/scroll id is recoverable from ABI v6; those are explicit
  unknowns rather than zero-valued features.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, fields
from functools import lru_cache
import json
import os
from pathlib import Path
import time
from typing import Any, Iterable, Mapping, Sequence

import torch
from torch import nn

__all__ = [
    "ABI_VERSION",
    "FEATURE_SCHEMA",
    "CHECKPOINT_FORMAT",
    "OBS_FIELDS",
    "ACTION_COUNT",
    "TILE_COUNT",
    "NUM_TOKENS",
    "TOKEN_LAYOUT",
    "CHAMPION_JOB_CODES",
    "PREVIEW_FEATURES",
    "ActionSpec",
    "decode_action",
    "action_family",
    "EntityV2Config",
    "EntityV2",
    "EntityV2Policy",
    "legal_candidates",
    "CheckpointCompatibilityError",
    "masked_log_softmax",
    "policy_cross_entropy",
    "save_checkpoint",
    "load_checkpoint",
]

ABI_VERSION = "v6"
FEATURE_SCHEMA = "entity_v2/abi6/obs448-v1"
CHECKPOINT_FORMAT = "astrals-entity-v2-checkpoint-v1"

OBS_FIELDS = 448
ACTION_COUNT = 592
TILE_COUNT = 31

BATTLE_ACTION_COUNT = 94  # 0..93
LEGEND_CONTINUE = 94
LEGEND_PICK_CHAMPION = 95
LEGEND_PICK_LEADER = 107
LEGEND_OPEN_SCROLL = 110
LEGEND_OPEN_SUMMON = 111
LEGEND_OPEN_UPGRADE = 112
LEGEND_SKIP_SCROLL = 113
LEGEND_PICK_SUMMON = 114
LEGEND_PICK_UPGRADE = 117
LEGEND_PICK_SCROLL = 120
LEGEND_CAST_SCROLL = 216
LEGEND_CAST_SUMMON = 220

HERO_COUNT = 3
SCROLL_SLOTS = 4
SUMMONS_PER_HERO = 4
SUMMON_SLOTS = HERO_COUNT * SUMMONS_PER_HERO
UPGRADE_SLOTS = 7
OFFER_SLOTS = 6
SCROLL_OFFER_SLOTS = 4
SUMMON_OFFER_SLOTS = 3
UPGRADE_OFFER_SLOTS = 3

# Observation slices (see module docstring).
TILE_OBS = slice(8, 225)
PARTY_OBS = slice(225, 267)
ROSTER_OBS = slice(225, 228)
LEADER_OBS = 228
SCROLL_OBS = slice(229, 233)
SUMMON_OBS = slice(233, 245)
UPGRADE_OBS = slice(245, 259)
OFFER_OBS = slice(259, 267)
HASTE_OBS = slice(267, 270)
LUNGE_OBS = slice(270, 273)
RECENT_OBS = slice(273, 276)
SUMMON_SPENT_OBS = slice(276, 288)
TILE_MODIFIER_OBS = slice(288, 443)
PREVIOUS_SKILL_OBS = 443
OVERKILL_OBS = 444
EXTRA_XP_OBS = 445
MINIONS_KILLED_OBS = 446
LAST_SCROLL_OBS = 447

PHASE_BATTLE = 0
PHASE_CAMP = 1
PHASE_VICTORY = 2
PHASE_DEFEAT = 3
PHASE_DRAFT = 4

# Catalog champion code (index in data/legend-camp-catalog.json + 1) to the
# Rust `Job` discriminant + 1 written into the tile job field.  Derived from
# the `define_jobs!` champion order in src/legend/battle.rs:
#   Templar=0, Acolyte=1, Gladiator=2, Bastion=3, Bombard=4, Tyrant=5,
#   Druid=6, Oracle=7, Sorcerer=8, Architect=9, Butcher=10, Hunter=11.
# Verified against the simulator for every champion: drafting champion code
# `c` yields exactly the party tile with job `CHAMPION_JOB_CODES[c]`.
# (python/legend_policy.py's CHAMPION_TILE_JOBS is only correct for Acolyte,
# Gladiator and Templar; do not reuse it.)
CHAMPION_JOB_CODES = (0, 2, 10, 4, 5, 11, 7, 3, 12, 8, 9, 1, 6)
CHAMPION_ROLES_FALLBACK = (0, 1, 2, 0, 0, 2, 1, 2, 2, 1, 1, 0, 0)

# Token layout.
NUM_TOKENS = 64
GLOBAL_TOKEN = 0
TILE_START = 1
TILE_END = TILE_START + TILE_COUNT
HERO_START = TILE_END
HERO_END = HERO_START + HERO_COUNT
SCROLL_START = HERO_END
SCROLL_END = SCROLL_START + SCROLL_SLOTS
SUMMON_START = SCROLL_END
SUMMON_END = SUMMON_START + SUMMON_SLOTS
UPGRADE_START = SUMMON_END
UPGRADE_END = UPGRADE_START + UPGRADE_SLOTS
OFFER_START = UPGRADE_END
OFFER_END = OFFER_START + OFFER_SLOTS
assert OFFER_END == NUM_TOKENS

TOKEN_LAYOUT = {
    "global": (GLOBAL_TOKEN, GLOBAL_TOKEN + 1),
    "tile": (TILE_START, TILE_END),
    "hero": (HERO_START, HERO_END),
    "scroll": (SCROLL_START, SCROLL_END),
    "summon": (SUMMON_START, SUMMON_END),
    "upgrade": (UPGRADE_START, UPGRADE_END),
    "offer": (OFFER_START, OFFER_END),
}
TOKEN_TYPE_GLOBAL, TOKEN_TYPE_TILE, TOKEN_TYPE_HERO = 0, 1, 2
TOKEN_TYPE_SCROLL, TOKEN_TYPE_SUMMON, TOKEN_TYPE_UPGRADE, TOKEN_TYPE_OFFER = 3, 4, 5, 6
TOKEN_TYPE_IDS = (
    [TOKEN_TYPE_GLOBAL]
    + [TOKEN_TYPE_TILE] * TILE_COUNT
    + [TOKEN_TYPE_HERO] * HERO_COUNT
    + [TOKEN_TYPE_SCROLL] * SCROLL_SLOTS
    + [TOKEN_TYPE_SUMMON] * SUMMON_SLOTS
    + [TOKEN_TYPE_UPGRADE] * UPGRADE_SLOTS
    + [TOKEN_TYPE_OFFER] * OFFER_SLOTS
)
TOKEN_POSITIONS = list(range(NUM_TOKENS))

# Tile flag bits packed into obs[8 + 7*t + 6].
TILE_FLAG_NAMES = (
    "used", "protect", "fatigue", "curse", "poison", "confuse", "rebirth", "speed_up",
)
TILE_MODIFIER_NAMES = ("mark", "revenge", "damage_up", "damage_down", "activated")
PREVIEW_FEATURES = ("distance", "damage", "heal", "kills", "cost")
PREVIEW_SCALE = (8.0, 32.0, 32.0, 3.0, 5.0)

# Embedding table sizes (padding index 0 is "missing" for ids).
CHAMPION_EMBEDDINGS = len(CHAMPION_JOB_CODES)  # 13
SCROLL_EMBEDDINGS = 85  # catalog scroll codes 1..84
SUMMON_EMBEDDINGS = 79  # catalog summon codes 1..78
UPGRADE_EMBEDDINGS = 229  # catalog passive codes 1..228
JOB_EMBEDDINGS = 48  # Rust job codes 1..47
PHASE_EMBEDDINGS = 5
MAP_EMBEDDINGS = 52  # obs[3] + 1, 0 = missing

# Numeric feature widths (each contributes a value and a presence bit).
GLOBAL_NUMERIC = 22
TILE_NUMERIC = 22
HERO_NUMERIC = 9
SCROLL_NUMERIC = 2
SUMMON_NUMERIC = 3
UPGRADE_NUMERIC = 2
OFFER_NUMERIC = 4

BATTLE_FLAGS = 5
CAMP_FLAGS = 5


# ---------------------------------------------------------------------------
# Action decoding
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ActionSpec:
    """Decoded ABI v6 action id.

    ``head`` is the policy head that scores the action (``"battle"`` or
    ``"camp"``); ``family`` is the concrete action family.  Fields that do
    not apply to a family are ``-1``.
    """

    action: int
    head: str
    family: str
    actor: int = -1
    tile: int = -1
    slot: int = -1
    side: int = -1
    replace: int = -1
    drop: int = -1
    champion: int = -1
    leader: int = -1
    offer: int = -1


def decode_action(action: int) -> ActionSpec:
    """Decode one action id in ``0..591``; raise ``ValueError`` otherwise."""
    a = int(action)
    if not 0 <= a < ACTION_COUNT:
        raise ValueError(f"action id must be in [0, {ACTION_COUNT}), got {action!r}")
    if a == 0:
        return ActionSpec(a, "battle", "battle_end_turn")
    if a < BATTLE_ACTION_COUNT:
        return ActionSpec(a, "battle", "battle_basic", actor=(a - 1) // TILE_COUNT,
                          tile=(a - 1) % TILE_COUNT)
    if a == LEGEND_CONTINUE:
        return ActionSpec(a, "camp", "camp_continue")
    if a < LEGEND_PICK_LEADER:
        return ActionSpec(a, "camp", "draft_champion",
                          champion=a - LEGEND_PICK_CHAMPION + 1)
    if a < LEGEND_OPEN_SCROLL:
        return ActionSpec(a, "camp", "draft_leader", leader=a - LEGEND_PICK_LEADER)
    if a == LEGEND_OPEN_SCROLL:
        return ActionSpec(a, "camp", "camp_open_scroll")
    if a == LEGEND_OPEN_SUMMON:
        return ActionSpec(a, "camp", "camp_open_summon")
    if a == LEGEND_OPEN_UPGRADE:
        return ActionSpec(a, "camp", "camp_open_upgrade")
    if a == LEGEND_SKIP_SCROLL:
        return ActionSpec(a, "camp", "camp_skip_scroll")
    if a < LEGEND_PICK_UPGRADE:
        return ActionSpec(a, "camp", "camp_pick_summon", offer=a - LEGEND_PICK_SUMMON)
    if a < LEGEND_PICK_SCROLL:
        return ActionSpec(a, "camp", "camp_pick_upgrade", offer=a - LEGEND_PICK_UPGRADE)
    if a < LEGEND_CAST_SCROLL:
        off = a - LEGEND_PICK_SCROLL
        return ActionSpec(a, "camp", "camp_scroll_swap", side=off // 48,
                          replace=(off // 3) % 16, drop=off % 3)
    if a < LEGEND_CAST_SUMMON:
        return ActionSpec(a, "battle", "battle_scroll", slot=a - LEGEND_CAST_SCROLL)
    off = a - LEGEND_CAST_SUMMON
    return ActionSpec(a, "battle", "battle_summon", actor=off // (SUMMONS_PER_HERO * TILE_COUNT),
                      slot=(off % (SUMMONS_PER_HERO * TILE_COUNT)) // TILE_COUNT,
                      tile=off % TILE_COUNT)


def action_family(action: int) -> str:
    """Return the decoded family name for ``action``."""
    return decode_action(action).family


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------


@dataclass
class EntityV2Config:
    """Model hyper-parameters.

    The defaults are the P2 starting point (``d_model=128``, 4 pre-norm
    layers, 4 heads, FFN width 384, GELU).  The CPU smoke configuration is
    ``d_model=64, layers=2``.
    """

    d_model: int = 128
    layers: int = 4
    heads: int = 4
    ffn_width: int = 384
    dropout: float = 0.0
    id_dim: int = 16
    obs_fields: int = OBS_FIELDS
    action_count: int = ACTION_COUNT

    def __post_init__(self) -> None:
        if self.d_model <= 0 or self.heads <= 0 or self.d_model % self.heads:
            raise ValueError("d_model must be a positive multiple of heads")
        if self.layers < 1:
            raise ValueError("layers must be >= 1")
        if self.ffn_width <= 0:
            raise ValueError("ffn_width must be positive")
        if self.id_dim <= 0:
            raise ValueError("id_dim must be positive")
        if not 0.0 <= self.dropout < 1.0:
            raise ValueError("dropout must be in [0, 1)")
        if self.obs_fields != OBS_FIELDS:
            raise ValueError(
                f"obs_fields must be {OBS_FIELDS} for ABI {ABI_VERSION}, got {self.obs_fields}"
            )
        if self.action_count != ACTION_COUNT:
            raise ValueError(
                f"action_count must be {ACTION_COUNT} for ABI {ABI_VERSION}, "
                f"got {self.action_count}"
            )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "EntityV2Config":
        known = {f.name for f in fields(cls)}
        unknown = sorted(set(data) - known)
        if unknown:
            raise ValueError(f"unknown entity_v2 config keys: {unknown}")
        return cls(**{k: v for k, v in data.items() if k in known})


# ---------------------------------------------------------------------------
# Catalog sidecar (scroll power / champion roles)
# ---------------------------------------------------------------------------


@lru_cache(maxsize=1)
def _catalog_tables() -> tuple[tuple[float, ...], tuple[int, ...], bool]:
    """Return ``(scroll_power, champion_roles, loaded)`` from the catalog.

    Codes are 1-based to match the Rust catalog.  A missing or malformed
    catalog yields zeros / fallback roles and ``loaded=False``; the model
    then marks scroll power as missing instead of pretending it is zero.
    """
    power = [0.0] * SCROLL_EMBEDDINGS
    roles = list(CHAMPION_ROLES_FALLBACK)
    loaded = False
    path = Path(__file__).resolve().parents[1] / "data/legend-camp-catalog.json"
    try:
        data = json.loads(path.read_text())
        for index, spell in enumerate(data.get("spells", [])):
            if 0 < index + 1 < SCROLL_EMBEDDINGS:
                power[index + 1] = float(spell.get("power", 0))
        loaded_roles = [0] * CHAMPION_EMBEDDINGS
        for index, champion in enumerate(data.get("champions", [])):
            if 0 < index + 1 < CHAMPION_EMBEDDINGS:
                loaded_roles[index + 1] = int(champion["role"])
        roles = loaded_roles
        loaded = True
    except (OSError, ValueError, TypeError, KeyError):
        pass
    return tuple(power), tuple(roles), loaded


# ---------------------------------------------------------------------------
# Masked policy helpers
# ---------------------------------------------------------------------------


def masked_log_softmax(scores: torch.Tensor) -> torch.Tensor:
    """Log-softmax over the finite entries of ``scores``.

    Illegal (``-inf``) entries stay ``-inf``.  A row with no finite entry
    (a terminal state) returns all zeros so downstream code never sees
    ``NaN``.  The result is ``float32`` when ``scores`` is floating point.
    """
    if scores.dim() < 1:
        raise ValueError("scores must have at least one dimension")
    finite = torch.isfinite(scores)
    has_any = finite.any(dim=-1, keepdim=True)
    safe = torch.where(has_any, scores, torch.zeros_like(scores))
    out = torch.log_softmax(safe, dim=-1)
    out = torch.where(finite, out, torch.full_like(out, float("-inf")))
    return torch.where(has_any, out, torch.zeros_like(out))


def policy_cross_entropy(
    log_probs: torch.Tensor,
    actions: torch.Tensor,
    row_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Negative log-likelihood of ``actions`` averaged over usable rows.

    A row is usable when its selected log-probability is finite (the action
    was a legal candidate).  Terminal rows expose all-zero log-probabilities
    (see :func:`masked_log_softmax`), so pass ``row_mask`` computed from
    ``legal.any(dim=1)`` to exclude them.  When no row is usable the
    returned scalar is a differentiable zero so callers can keep a uniform
    loss term.
    """
    if log_probs.dim() != 2:
        raise ValueError("log_probs must be [B, A]")
    if actions.shape != (log_probs.shape[0],):
        raise ValueError("actions must be [B]")
    actions = actions.long()
    if bool((actions < 0).any()) or bool((actions >= log_probs.shape[1]).any()):
        raise ValueError(f"actions must be in [0, {log_probs.shape[1]})")
    gathered = log_probs.gather(1, actions.unsqueeze(1)).squeeze(1)
    usable = torch.isfinite(gathered)
    if row_mask is not None:
        usable = usable & row_mask.to(torch.bool)
    if not bool(usable.any()):
        return log_probs.sum() * 0.0
    return -gathered[usable].mean()


# ---------------------------------------------------------------------------
# Building blocks
# ---------------------------------------------------------------------------


def _group_encoder(in_dim: int, d_model: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Linear(in_dim, d_model),
        nn.GELU(),
        nn.Linear(d_model, d_model),
        nn.LayerNorm(d_model),
    )


class _EncoderLayer(nn.Module):
    """Pre-norm Transformer encoder layer with an additive attention bias."""

    def __init__(self, d_model: int, heads: int, ffn_width: int, dropout: float) -> None:
        super().__init__()
        self.d_model = d_model
        self.heads = heads
        self.head_dim = d_model // heads
        self.scale = self.head_dim ** -0.5
        self.ln1 = nn.LayerNorm(d_model)
        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.proj = nn.Linear(d_model, d_model)
        self.ln2 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, ffn_width),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(ffn_width, d_model),
        )
        self.dropout = nn.Dropout(dropout)

    def forward(
        self,
        x: torch.Tensor,
        bias: torch.Tensor | None,
        key_mask: torch.Tensor,
    ) -> torch.Tensor:
        batch, length, _ = x.shape
        q, k, v = self.qkv(self.ln1(x)).chunk(3, dim=-1)
        q = q.view(batch, length, self.heads, self.head_dim).transpose(1, 2)
        k = k.view(batch, length, self.heads, self.head_dim).transpose(1, 2)
        v = v.view(batch, length, self.heads, self.head_dim).transpose(1, 2)
        scores = torch.matmul(q, k.transpose(-2, -1)) * self.scale
        if bias is not None:
            scores = scores + bias
        scores = scores.masked_fill(~key_mask[:, None, None, :], float("-inf"))
        attn = torch.softmax(scores, dim=-1)
        attn = self.dropout(attn)
        out = torch.matmul(attn, v).transpose(1, 2).reshape(batch, length, self.d_model)
        x = x + self.dropout(self.proj(out))
        x = x + self.dropout(self.ffn(self.ln2(x)))
        return x


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------


class EntityV2(nn.Module):
    """Entity-token Transformer with battle and camp candidate heads."""

    def __init__(
        self,
        config: EntityV2Config | Mapping[str, Any] | None = None,
        **overrides: Any,
    ) -> None:
        super().__init__()
        if config is None:
            config = EntityV2Config(**overrides)
        elif isinstance(config, Mapping):
            if overrides:
                merged = dict(config)
                merged.update(overrides)
                config = EntityV2Config(**merged)
            else:
                config = EntityV2Config(**dict(config))
        elif overrides:
            raise TypeError("pass either a config object or keyword overrides, not both")
        if not isinstance(config, EntityV2Config):
            raise TypeError("config must be an EntityV2Config or mapping")
        self.config = config

        d = config.d_model
        ident = config.id_dim
        dropout = config.dropout
        self.d_model = d
        self.id_dim = ident

        # --- id embeddings -------------------------------------------------
        self.champion_id = nn.Embedding(CHAMPION_EMBEDDINGS, ident, padding_idx=0)
        self.scroll_id = nn.Embedding(SCROLL_EMBEDDINGS, ident, padding_idx=0)
        self.summon_id = nn.Embedding(SUMMON_EMBEDDINGS, ident, padding_idx=0)
        self.upgrade_id = nn.Embedding(UPGRADE_EMBEDDINGS, ident, padding_idx=0)
        self.job_id = nn.Embedding(JOB_EMBEDDINGS, ident, padding_idx=0)
        self.skill_id = nn.Embedding(CHAMPION_EMBEDDINGS, ident, padding_idx=0)
        self.phase_id = nn.Embedding(PHASE_EMBEDDINGS, ident)
        self.map_id = nn.Embedding(MAP_EMBEDDINGS, ident, padding_idx=0)
        self.role_id = nn.Embedding(3, ident)
        self.hero_slot_id = nn.Embedding(HERO_COUNT, ident)
        self.scroll_slot_id = nn.Embedding(SCROLL_SLOTS, ident)
        self.summon_owner_id = nn.Embedding(HERO_COUNT, ident)
        self.summon_slot_id = nn.Embedding(SUMMONS_PER_HERO, ident)
        self.upgrade_owner_id = nn.Embedding(HERO_COUNT, ident)
        self.upgrade_slot_id = nn.Embedding(UPGRADE_SLOTS, ident)
        self.offer_kind_id = nn.Embedding(4, ident, padding_idx=0)
        self.offer_pos_id = nn.Embedding(OFFER_SLOTS, ident)
        self.offer_owner_id = nn.Embedding(HERO_COUNT, ident)
        self.offer_side_id = nn.Embedding(2, ident)
        self.offer_group_id = nn.Embedding(2, ident)
        self.action_type_battle = nn.Embedding(4, ident)
        self.action_type_camp = nn.Embedding(8, ident)
        self.swap_side_id = nn.Embedding(2, ident)
        self.swap_replace_id = nn.Embedding(16, ident)
        self.swap_drop_id = nn.Embedding(3, ident)

        # --- static tables -------------------------------------------------
        self.register_buffer(
            "champion_job_codes",
            torch.tensor(CHAMPION_JOB_CODES, dtype=torch.long),
            persistent=True,
        )
        scroll_power, champion_roles, catalog_loaded = _catalog_tables()
        self.register_buffer(
            "champion_roles",
            torch.tensor(champion_roles, dtype=torch.long),
            persistent=True,
        )
        self.register_buffer(
            "scroll_power_table",
            torch.tensor(scroll_power, dtype=torch.float32),
            persistent=True,
        )
        self.register_buffer(
            "preview_scale",
            torch.tensor(PREVIEW_SCALE, dtype=torch.float32),
            persistent=True,
        )
        self.register_buffer(
            "token_type_ids", torch.tensor(TOKEN_TYPE_IDS, dtype=torch.long), persistent=True
        )
        self.register_buffer(
            "token_positions", torch.tensor(TOKEN_POSITIONS, dtype=torch.long), persistent=True
        )
        self.catalog_loaded = bool(catalog_loaded)

        # --- token encoders ------------------------------------------------
        self.token_type_id = nn.Embedding(7, d)
        self.token_pos_id = nn.Embedding(NUM_TOKENS, d)
        self.global_encoder = _group_encoder(GLOBAL_NUMERIC * 2 + 2 * ident, d)
        self.tile_encoder = _group_encoder(TILE_NUMERIC * 2 + ident, d)
        self.hero_encoder = _group_encoder(HERO_NUMERIC * 2 + 5 * ident, d)
        self.scroll_encoder = _group_encoder(SCROLL_NUMERIC * 2 + 2 * ident, d)
        self.summon_encoder = _group_encoder(SUMMON_NUMERIC * 2 + 3 * ident, d)
        self.upgrade_encoder = _group_encoder(UPGRADE_NUMERIC * 2 + 3 * ident, d)
        self.offer_encoder = _group_encoder(OFFER_NUMERIC * 2 + 6 * ident, d)

        # --- encoder -------------------------------------------------------
        # Discrete relative-coordinate bias: (dy in [-6, 6], dx in [-4, 4]).
        self.tile_bias = nn.Parameter(torch.zeros(config.heads, 13, 9))
        self.encoder = nn.ModuleList(
            _EncoderLayer(d, config.heads, config.ffn_width, dropout)
            for _ in range(config.layers)
        )
        self.ln_f = nn.LayerNorm(d)

        # --- candidate heads ----------------------------------------------
        hidden = max(2 * d, 64)
        self.battle_candidate = nn.Sequential(
            nn.Linear(5 * d + 2 * ident + BATTLE_FLAGS + 2 * len(PREVIEW_FEATURES), hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, max(hidden // 2, 32)),
            nn.GELU(),
            nn.Linear(max(hidden // 2, 32), 1),
        )
        self.camp_candidate = nn.Sequential(
            nn.Linear(5 * d + 4 * ident + CAMP_FLAGS, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, max(hidden // 2, 32)),
            nn.GELU(),
            nn.Linear(max(hidden // 2, 32), 1),
        )
        self.cand_champion_proj = nn.Linear(ident, d)
        self.cand_role_proj = nn.Linear(ident, d)

        # --- shared value / auxiliary heads --------------------------------
        self.value_trunk = nn.Sequential(nn.Linear(d, d), nn.GELU())
        self.campaign_out = nn.Linear(d, 1)
        self.future_out = nn.Linear(d, 1)
        self.battle_out = nn.Linear(d, 1)

    # -- public helpers -----------------------------------------------------

    def parameter_count(self) -> int:
        """Number of trainable scalar parameters."""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def hero_tile_map(self, obs: torch.Tensor) -> torch.Tensor:
        """Derive ``[B, 3]`` hero -> tile indices from champion job codes.

        ``-1`` marks an absent/dead hero.  This is the documented ABI
        assumption; pass ``hero_tiles`` to ``forward`` to override it with
        authoritative Rust state.
        """
        obs = _as_obs(obs)
        roster = obs[:, ROSTER_OBS].clamp(0, CHAMPION_EMBEDDINGS - 1)
        job = obs[:, TILE_OBS].reshape(-1, TILE_COUNT, 7)[..., 3]
        jobs = self.champion_job_codes[roster]
        match = (job[:, :, None] == jobs[:, None, :]) & (jobs[:, None, :] > 0)
        found = match.any(dim=1)
        index = match.to(torch.int64).argmax(dim=1)
        return torch.where(found, index, torch.full_like(index, -1))

    # -- observation parsing ------------------------------------------------

    def _parse_obs(
        self,
        obs: torch.Tensor,
        phase_override: torch.Tensor | None,
        hero_tiles: torch.Tensor | None,
    ) -> dict[str, Any]:
        batch = obs.shape[0]
        phase = obs[:, 0].clamp(0, PHASE_EMBEDDINGS - 1)
        if phase_override is not None:
            if phase_override.shape != (batch,):
                raise ValueError("phase must be [B]")
            phase = phase_override.to(device=obs.device, dtype=torch.long).clamp(
                0, PHASE_EMBEDDINGS - 1
            )
        in_battle = phase == PHASE_BATTLE
        draft = phase == PHASE_DRAFT
        has_party = ~draft

        tile = obs[:, TILE_OBS].reshape(batch, TILE_COUNT, 7)
        x, y, blocked, job, hp, max_hp, flags = (
            tile[..., 0], tile[..., 1], tile[..., 2], tile[..., 3],
            tile[..., 4], tile[..., 5], tile[..., 6],
        )
        modifiers = obs[:, TILE_MODIFIER_OBS].reshape(batch, TILE_COUNT, 5)

        party = obs[:, PARTY_OBS]
        roster = party[:, 0:3]
        leader = party[:, 3]
        scrolls = party[:, 4:8]
        summons = party[:, 8:20].reshape(batch, HERO_COUNT, SUMMONS_PER_HERO)
        upgrades = party[:, 20:34].reshape(batch, UPGRADE_SLOTS, 2)
        offer = party[:, 34:42]

        haste = obs[:, HASTE_OBS]
        lunge = obs[:, LUNGE_OBS]
        recent = obs[:, RECENT_OBS]
        spent = obs[:, SUMMON_SPENT_OBS].reshape(batch, HERO_COUNT, SUMMONS_PER_HERO)

        # Offer payload: kind 1 -> 2 sides x 2 scroll codes, kind 2 -> 3
        # summon codes, kind 3 -> 3 (owner champion, passive) pairs.
        offer_kind = offer[:, 0]
        offer_owner = (offer[:, 1] - 1).clamp(0, HERO_COUNT - 1)
        offer_scroll = offer[:, 2:6]
        offer_summon = offer[:, 2:8]
        offer_upgrade_owner = offer[:, 2:8:2]
        offer_upgrade_id = offer[:, 3:8:2]
        offer_count = torch.where(
            offer_kind == 1,
            torch.full_like(offer_kind, SCROLL_OFFER_SLOTS),
            torch.where(
                offer_kind == 2,
                torch.full_like(offer_kind, SUMMON_OFFER_SLOTS),
                torch.where(
                    offer_kind == 3,
                    torch.full_like(offer_kind, UPGRADE_OFFER_SLOTS),
                    torch.zeros_like(offer_kind),
                ),
            ),
        )

        # Hero -> tile map (documented assumption; overridable).
        derived = self.hero_tile_map(obs)
        if hero_tiles is not None:
            if hero_tiles.shape != (batch, HERO_COUNT):
                raise ValueError("hero_tiles must be [B, 3]")
            derived = hero_tiles.to(device=obs.device, dtype=torch.long)
            if bool((derived > TILE_COUNT - 1).any()) or bool((derived < -1).any()):
                raise ValueError("hero_tiles entries must be -1 or a tile index")
        hero_found = derived >= 0
        hero_tile = derived.clamp(0, TILE_COUNT - 1)
        hero_hp = hp.gather(1, hero_tile) * hero_found
        hero_max_hp = max_hp.gather(1, hero_tile) * hero_found
        hero_job = job.gather(1, hero_tile) * hero_found

        # Board-derived summaries.  Champion job codes are 1..12 and enemy
        # job codes are >= 13, so this cleanly separates the party.
        is_champion = (job >= 1) & (job <= 12)
        alive = (job > 0) & (hp > 0)
        ally_count = (alive & is_champion).sum(dim=1)
        enemy_count = (alive & ~is_champion).sum(dim=1)
        occupied = (job > 0).sum(dim=1)
        blocked_count = (blocked > 0).sum(dim=1)
        total_hp = (hp * (job > 0)).sum(dim=1).float()
        total_max = (max_hp * (job > 0)).sum(dim=1).float().clamp(min=1.0)
        hp_frac = total_hp / total_max

        # Recent mover rank per hero slot: 0, 1, 2 or -1 when not listed.
        slot_ids = torch.arange(1, HERO_COUNT + 1, device=obs.device)
        recent_match = recent[:, :, None] == slot_ids[None, None, :]
        recent_rank = torch.where(
            recent_match.any(dim=1),
            recent_match.to(torch.int64).argmax(dim=1),
            torch.full((batch, HERO_COUNT), -1, dtype=torch.long, device=obs.device),
        )

        return {
            "phase": phase,
            "in_battle": in_battle,
            "draft": draft,
            "has_party": has_party,
            "region": obs[:, 1],
            "encounter": obs[:, 2],
            "map_code": (obs[:, 3] + 1).clamp(0, MAP_EMBEDDINGS - 1),
            "xp": obs[:, 4],
            "level": obs[:, 5],
            "turn": obs[:, 6],
            "actions": obs[:, 7],
            "x": x, "y": y, "blocked": blocked, "job": job,
            "hp": hp, "max_hp": max_hp, "flags": flags,
            "modifiers": modifiers,
            "roster": roster, "leader": leader, "scrolls": scrolls,
            "summons": summons, "upgrades": upgrades, "offer": offer,
            "haste": haste, "lunge": lunge, "recent": recent, "spent": spent,
            "recent_rank": recent_rank,
            "prev_skill": obs[:, PREVIOUS_SKILL_OBS],
            "overkill": obs[:, OVERKILL_OBS],
            "extra_xp": obs[:, EXTRA_XP_OBS],
            "minions": obs[:, MINIONS_KILLED_OBS],
            "last_scroll": obs[:, LAST_SCROLL_OBS],
            "offer_kind": offer_kind,
            "offer_owner": offer_owner,
            "offer_count": offer_count,
            "offer_scroll": offer_scroll,
            "offer_summon": offer_summon,
            "offer_upgrade_owner": offer_upgrade_owner,
            "offer_upgrade_id": offer_upgrade_id,
            "hero_tile": hero_tile,
            "hero_found": hero_found,
            "hero_hp": hero_hp,
            "hero_max_hp": hero_max_hp,
            "hero_job": hero_job,
            "ally_count": ally_count,
            "enemy_count": enemy_count,
            "occupied": occupied,
            "blocked_count": blocked_count,
            "hp_frac": hp_frac,
        }

    # -- token encoding -----------------------------------------------------

    @staticmethod
    def _stack(pairs: Iterable[tuple[torch.Tensor, torch.Tensor]]) -> tuple[torch.Tensor, torch.Tensor]:
        values, presence = [], []
        for value, mask in pairs:
            mask = mask.to(torch.bool)
            values.append(value.float() * mask.float())
            presence.append(mask.float())
        return torch.stack(values, dim=-1), torch.stack(presence, dim=-1)

    def _encode_global(self, p: dict[str, Any]) -> torch.Tensor:
        battle = p["in_battle"]
        party = p["has_party"]
        ones = torch.ones_like(battle)
        progress = (p["region"] * 3 + p["encounter"]).float()
        pairs = [
            (p["region"].float() / 3.0, party),
            (p["encounter"].float() / 11.0, party),
            (progress / 11.0, party),
            (p["xp"].float() / 1000.0, party),
            (p["level"].float() / 7.0, party),
            (p["turn"].float() / 64.0, battle),
            (p["actions"].float() / 64.0, battle),
            (p["overkill"].float() / 32.0, battle),
            (p["extra_xp"].float() / 64.0, battle),
            (p["minions"].float() / 16.0, battle),
            (p["ally_count"].float() / 3.0, battle),
            (p["enemy_count"].float() / 6.0, battle),
            (p["occupied"].float() / 6.0, battle),
            (p["blocked_count"].float() / 31.0, battle),
            (p["hp_frac"], battle),
            (p["prev_skill"].abs().float() / 48.0, battle),
            ((p["prev_skill"] < 0).float(), battle),
            (p["last_scroll"].float() / 84.0, battle),
            ((p["roster"] > 0).sum(dim=1).float() / 3.0, ones),
            ((p["spent"] != 0).sum(dim=(1, 2)).float() / 12.0, battle),
            ((p["scrolls"] > 0).sum(dim=1).float() / 4.0, party),
            ((p["upgrades"][..., 1] > 0).sum(dim=1).float() / 7.0, party),
        ]
        values, presence = self._stack(pairs)
        embeddings = torch.cat(
            (self.phase_id(p["phase"]), self.map_id(p["map_code"])), dim=-1
        )
        x = torch.cat((values.unsqueeze(1), presence.unsqueeze(1), embeddings.unsqueeze(1)), dim=-1)
        return self.global_encoder(x)

    def _encode_tiles(self, p: dict[str, Any]) -> torch.Tensor:
        batch = p["phase"].shape[0]
        tile_mask = p["in_battle"][:, None].expand(batch, TILE_COUNT)
        unit = (p["job"] > 0) & tile_mask
        flags = p["flags"]
        bits = [((flags >> bit) & 1) for bit in range(8)]
        speed = (flags >> 8) & 0x7F
        mods = p["modifiers"]
        occupancy = p["job"] > 0
        is_party = occupancy & (p["job"] <= 12)  # champion job codes are 1..12
        pairs = [
            (p["x"].float() / 5.0, tile_mask),
            (p["y"].float() / 7.0, tile_mask),
            (p["blocked"].clamp(0, 1), tile_mask),
            (occupancy.float(), tile_mask),
            (is_party.float(), tile_mask),
            (p["hp"].float() / p["max_hp"].clamp(min=1).float(), tile_mask),
            (p["hp"].float() / 40.0, tile_mask),
            (p["max_hp"].float() / 40.0, tile_mask),
        ]
        pairs += [(bit, unit) for bit in bits]
        pairs.append((speed.float() / 4.0, unit))
        pairs += [(mods[..., index] / 4.0, tile_mask) for index in range(5)]
        values, presence = self._stack(pairs)
        job = self.job_id(p["job"].clamp(0, JOB_EMBEDDINGS - 1))
        return self.tile_encoder(torch.cat((values, presence, job), dim=-1))

    def _encode_heroes(self, p: dict[str, Any]) -> torch.Tensor:
        batch = p["phase"].shape[0]
        roster = p["roster"].clamp(0, CHAMPION_EMBEDDINGS - 1)
        present = p["roster"] > 0
        battle = p["in_battle"][:, None].expand(batch, HERO_COUNT)
        leader = p["leader"]
        slot_ids = torch.arange(HERO_COUNT, device=leader.device)
        leader_flag = (leader[:, None] - 1 == slot_ids[None, :]) & (leader > 0)[:, None]

        upgrades = p["upgrades"]
        upgrade_id = upgrades[..., 1].clamp(0, UPGRADE_EMBEDDINGS - 1)
        upgrade_present = upgrades[..., 1] > 0
        owner_match = (upgrades[..., 0][:, :, None] == p["roster"][:, None, :]) & (
            upgrade_present[:, :, None]
        )
        upgrade_agg = torch.einsum(
            "bks,bkd->bsd", owner_match.float(), self.upgrade_id(upgrade_id)
        )
        upgrade_count = owner_match.sum(dim=1).float()

        summon_present = p["summons"] > 0
        summon_agg = (
            self.summon_id(p["summons"].clamp(0, SUMMON_EMBEDDINGS - 1))
            * summon_present[..., None].float()
        ).sum(dim=2)
        summon_count = summon_present.sum(dim=2).float()
        spent_count = (p["spent"] != 0).sum(dim=2).float()

        found = p["hero_found"] & battle
        hero_hp_frac = p["hero_hp"].float() / p["hero_max_hp"].clamp(min=1).float()
        alive = (p["hero_job"] > 0) & (p["hero_hp"] > 0)
        pairs = [
            (leader_flag.float(), (leader > 0)[:, None].expand(batch, HERO_COUNT)),
            (p["haste"].float() / 8.0, battle & present),
            (p["lunge"].float(), battle & present),
            (p["recent_rank"].float() / 3.0, battle & present),
            (upgrade_count / 7.0, present),
            (summon_count / 4.0, present),
            (spent_count / 4.0, battle & present),
            (alive.float(), found),
            (hero_hp_frac, found),
        ]
        values, presence = self._stack(pairs)
        champion = self.champion_id(roster)
        role = self.role_id(self.champion_roles[roster].clamp(0, 2))
        slot = self.hero_slot_id(slot_ids).expand(batch, -1, -1)
        x = torch.cat(
            (values, presence, champion, role, slot, upgrade_agg, summon_agg), dim=-1
        )
        return self.hero_encoder(x)

    def _encode_scrolls(self, p: dict[str, Any]) -> torch.Tensor:
        batch = p["phase"].shape[0]
        codes = p["scrolls"].clamp(0, SCROLL_EMBEDDINGS - 1)
        present = p["scrolls"] > 0
        power = self.scroll_power_table[codes]
        power_present = present & (power > 0)
        values, presence = self._stack(
            [(present.float(), present), (power / 5.0, power_present)]
        )
        slot = self.scroll_slot_id(torch.arange(SCROLL_SLOTS, device=codes.device))
        x = torch.cat(
            (values, presence, self.scroll_id(codes), slot.expand(batch, -1, -1)), dim=-1
        )
        return self.scroll_encoder(x)

    def _encode_summons(self, p: dict[str, Any]) -> torch.Tensor:
        batch = p["phase"].shape[0]
        flat = p["summons"].reshape(batch, SUMMON_SLOTS)
        codes = flat.clamp(0, SUMMON_EMBEDDINGS - 1)
        present = flat > 0
        spent = p["spent"].reshape(batch, SUMMON_SLOTS) != 0
        available = present & ~spent
        values, presence = self._stack(
            [
                (present.float(), present),
                (spent.float(), present),
                (available.float(), present),
            ]
        )
        owner = self.summon_owner_id(
            torch.arange(SUMMON_SLOTS, device=flat.device) // SUMMONS_PER_HERO
        )
        slot = self.summon_slot_id(
            torch.arange(SUMMON_SLOTS, device=flat.device) % SUMMONS_PER_HERO
        )
        x = torch.cat(
            (
                values,
                presence,
                self.summon_id(codes),
                owner.expand(batch, -1, -1),
                slot.expand(batch, -1, -1),
            ),
            dim=-1,
        )
        return self.summon_encoder(x)

    def _encode_upgrades(self, p: dict[str, Any]) -> torch.Tensor:
        batch = p["phase"].shape[0]
        upgrades = p["upgrades"]
        ids = upgrades[..., 1].clamp(0, UPGRADE_EMBEDDINGS - 1)
        present = upgrades[..., 1] > 0
        owners = upgrades[..., 0]
        owner_present = owners > 0
        owner_match = (owners[:, :, None] == p["roster"][:, None, :]) & owner_present[:, :, None]
        owner_slot = owner_match.to(torch.int64).argmax(dim=-1)
        values, presence = self._stack(
            [(present.float(), present), (owner_present.float(), present)]
        )
        slot = self.upgrade_slot_id(torch.arange(UPGRADE_SLOTS, device=ids.device))
        x = torch.cat(
            (
                values,
                presence,
                self.upgrade_id(ids),
                self.upgrade_owner_id(owner_slot) * owner_present[..., None].float(),
                slot.expand(batch, -1, -1),
            ),
            dim=-1,
        )
        return self.upgrade_encoder(x)

    def _encode_offers(self, p: dict[str, Any]) -> torch.Tensor:
        batch = p["phase"].shape[0]
        device = p["phase"].device
        kind = p["offer_kind"]
        tokens = []
        for position in range(OFFER_SLOTS):
            scroll_code = (
                p["offer_scroll"][:, position] if position < SCROLL_OFFER_SLOTS
                else torch.zeros(batch, dtype=torch.long, device=device)
            )
            summon_code = (
                p["offer_summon"][:, position] if position < SUMMON_OFFER_SLOTS
                else torch.zeros(batch, dtype=torch.long, device=device)
            )
            upgrade_owner = (
                p["offer_upgrade_owner"][:, position] if position < UPGRADE_OFFER_SLOTS
                else torch.zeros(batch, dtype=torch.long, device=device)
            )
            upgrade_id = (
                p["offer_upgrade_id"][:, position] if position < UPGRADE_OFFER_SLOTS
                else torch.zeros(batch, dtype=torch.long, device=device)
            )
            is_scroll = kind == 1
            is_summon = kind == 2
            is_upgrade = kind == 3
            code = torch.where(
                is_scroll,
                scroll_code,
                torch.where(is_summon, summon_code, torch.where(is_upgrade, upgrade_id, 0)),
            )
            in_range = position < p["offer_count"]
            present = in_range & (code > 0)
            side_present = present & is_scroll
            side = torch.where(is_scroll, torch.full_like(kind, position // 2),
                               torch.zeros_like(kind))
            group = torch.where(is_scroll, torch.full_like(kind, position % 2),
                                torch.zeros_like(kind))
            power = torch.where(
                is_scroll,
                self.scroll_power_table[code.clamp(0, SCROLL_EMBEDDINGS - 1)],
                torch.zeros(batch, device=device),
            )
            power_present = present & (power > 0)
            values, presence = self._stack(
                [
                    (present.float(), present),
                    (in_range.float(), in_range),
                    (side_present.float(), side_present),
                    (power / 5.0, power_present),
                ]
            )
            id_embedding = (
                self.scroll_id(torch.where(is_scroll, scroll_code, 0).clamp(0, SCROLL_EMBEDDINGS - 1))
                + self.summon_id(
                    torch.where(is_summon, summon_code, 0).clamp(0, SUMMON_EMBEDDINGS - 1)
                )
                + self.upgrade_id(
                    torch.where(is_upgrade, upgrade_id, 0).clamp(0, UPGRADE_EMBEDDINGS - 1)
                )
            )
            owner = torch.where(
                is_summon,
                p["offer_owner"],
                torch.where(
                    is_upgrade,
                    (
                        upgrade_owner[:, None] == p["roster"]
                    ).to(torch.int64).argmax(dim=-1),
                    torch.zeros(batch, dtype=torch.long, device=device),
                ),
            )
            owner_ok = present & (is_summon | is_upgrade)
            position_ids = torch.full((batch,), position, dtype=torch.long, device=device)
            x = torch.cat(
                (
                    values,
                    presence,
                    id_embedding,
                    self.offer_kind_id(kind.clamp(0, 3)),
                    self.offer_pos_id(position_ids),
                    self.offer_owner_id(owner.clamp(0, HERO_COUNT - 1))
                    * owner_ok[..., None].float(),
                    self.offer_side_id(side.clamp(0, 1)) * side_present[..., None].float(),
                    self.offer_group_id(group.clamp(0, 1)) * side_present[..., None].float(),
                ),
                dim=-1,
            )
            tokens.append(self.offer_encoder(x))
        return torch.stack(tokens, dim=1)

    def _encode_tokens(self, p: dict[str, Any]) -> tuple[torch.Tensor, torch.Tensor]:
        batch = p["phase"].shape[0]
        device = p["phase"].device
        global_token = self._encode_global(p)
        tiles = self._encode_tiles(p)
        heroes = self._encode_heroes(p)
        scrolls = self._encode_scrolls(p)
        summons = self._encode_summons(p)
        upgrades = self._encode_upgrades(p)
        offers = self._encode_offers(p)
        tokens = torch.cat(
            (global_token, tiles, heroes, scrolls, summons, upgrades, offers), dim=1
        )
        tokens = tokens + self.token_type_id(self.token_type_ids)[None, :, :]
        tokens = tokens + self.token_pos_id(self.token_positions)[None, :, :]

        offer_present = torch.stack(
            [
                (position < p["offer_count"])
                & (p["offer_kind"] > 0)
                & (
                    torch.where(
                        p["offer_kind"] == 1,
                        p["offer_scroll"][:, position]
                        if position < SCROLL_OFFER_SLOTS
                        else torch.zeros(batch, dtype=torch.long, device=device),
                        torch.where(
                            p["offer_kind"] == 2,
                            p["offer_summon"][:, position]
                            if position < SUMMON_OFFER_SLOTS
                            else torch.zeros(batch, dtype=torch.long, device=device),
                            p["offer_upgrade_id"][:, position]
                            if position < UPGRADE_OFFER_SLOTS
                            else torch.zeros(batch, dtype=torch.long, device=device),
                        ),
                    )
                    > 0
                )
                for position in range(OFFER_SLOTS)
            ],
            dim=1,
        )
        token_mask = torch.cat(
            (
                torch.ones(batch, 1, dtype=torch.bool, device=device),
                p["in_battle"][:, None].expand(batch, TILE_COUNT),
                p["roster"] > 0,
                p["scrolls"] > 0,
                (p["summons"] > 0).reshape(batch, SUMMON_SLOTS),
                p["upgrades"][..., 1] > 0,
                offer_present,
            ),
            dim=1,
        )
        return tokens, token_mask

    def _relative_bias(self, p: dict[str, Any]) -> torch.Tensor:
        batch = p["phase"].shape[0]
        length = NUM_TOKENS
        heads = self.config.heads
        bias = torch.zeros(
            (batch, heads, length, length), dtype=torch.float32, device=p["phase"].device
        )
        dx = (p["x"][:, None, :] - p["x"][:, :, None]).clamp(-4, 4) + 4
        dy = (p["y"][:, None, :] - p["y"][:, :, None]).clamp(-6, 6) + 6
        index = (dy * 9 + dx).reshape(batch, -1)
        flat = self.tile_bias.reshape(heads, 13 * 9)
        tile_bias = flat[:, index].reshape(heads, batch, TILE_COUNT, TILE_COUNT)
        bias[:, :, TILE_START:TILE_END, TILE_START:TILE_END] = tile_bias.permute(1, 0, 2, 3)
        return bias

    def _encode(
        self, tokens: torch.Tensor, token_mask: torch.Tensor, p: dict[str, Any]
    ) -> torch.Tensor:
        if not bool(token_mask[:, GLOBAL_TOKEN].all()):
            raise RuntimeError("the global token must always be available")
        bias = self._relative_bias(p)
        x = tokens
        for layer in self.encoder:
            x = layer(x, bias, token_mask)
        return self.ln_f(x)

    # -- candidate scoring --------------------------------------------------

    @staticmethod
    def _gather_tokens(
        tokens: torch.Tensor, index: torch.Tensor, mask: torch.Tensor
    ) -> torch.Tensor:
        index = index.clamp(0, tokens.shape[1] - 1)
        gathered = tokens.gather(1, index[..., None].expand(-1, -1, tokens.shape[-1]))
        return gathered * mask[..., None].to(gathered.dtype)

    def _score_battle(
        self,
        h: torch.Tensor,
        p: dict[str, Any],
        candidates: torch.Tensor,
        preview: torch.Tensor | None,
        preview_mask: torch.Tensor | None,
    ) -> torch.Tensor:
        batch, width = candidates.shape
        device = candidates.device
        zeros_long = torch.zeros_like(candidates)

        is_end = candidates == 0
        is_basic = (candidates >= 1) & (candidates < BATTLE_ACTION_COUNT)
        is_scroll = (candidates >= LEGEND_CAST_SCROLL) & (candidates < LEGEND_CAST_SUMMON)
        is_summon = candidates >= LEGEND_CAST_SUMMON

        basic_offset = (candidates - 1).clamp(min=0)
        basic_actor = basic_offset // TILE_COUNT
        basic_tile = basic_offset % TILE_COUNT
        summon_offset = (candidates - LEGEND_CAST_SUMMON).clamp(min=0)
        summon_actor = summon_offset // (SUMMONS_PER_HERO * TILE_COUNT)
        summon_slot = (summon_offset % (SUMMONS_PER_HERO * TILE_COUNT)) // TILE_COUNT
        summon_tile = summon_offset % TILE_COUNT
        scroll_slot = (candidates - LEGEND_CAST_SCROLL).clamp(min=0)

        actor = torch.where(is_basic, basic_actor, torch.where(is_summon, summon_actor, zeros_long))
        tile = torch.where(is_basic, basic_tile, torch.where(is_summon, summon_tile, zeros_long))
        slot = torch.where(
            is_scroll, scroll_slot, torch.where(is_summon, summon_slot, zeros_long)
        )
        has_actor = is_basic | is_summon
        has_tile = is_basic | is_summon
        has_slot = is_scroll | is_summon

        actor_safe = actor.clamp(0, HERO_COUNT - 1)
        tile_safe = tile.clamp(0, TILE_COUNT - 1)
        slot_safe = slot.clamp(0, SUMMONS_PER_HERO - 1)

        global_token = h[:, GLOBAL_TOKEN].unsqueeze(1).expand(-1, width, -1)
        hero_token = self._gather_tokens(h, HERO_START + actor_safe, has_actor)
        start_tile = p["hero_tile"].gather(1, actor_safe)
        start_found = p["hero_found"].gather(1, actor_safe) & has_actor
        start_token = self._gather_tokens(
            h, TILE_START + start_tile.clamp(0, TILE_COUNT - 1), start_found
        )
        target_token = self._gather_tokens(h, TILE_START + tile_safe, has_tile)
        slot_index = torch.where(
            is_scroll,
            SCROLL_START + slot_safe,
            torch.where(
                is_summon,
                SUMMON_START + actor_safe * SUMMONS_PER_HERO + slot_safe,
                zeros_long,
            ),
        )
        slot_token = self._gather_tokens(h, slot_index, has_slot)

        champion_code = p["roster"].gather(1, actor_safe)
        summon_flat = p["summons"].reshape(batch, SUMMON_SLOTS)
        summon_code = summon_flat.gather(
            1, (actor_safe * SUMMONS_PER_HERO + slot_safe).clamp(0, SUMMON_SLOTS - 1)
        )
        scroll_code = p["scrolls"].gather(1, slot_safe)
        skill = (
            self.skill_id(champion_code.clamp(0, CHAMPION_EMBEDDINGS - 1))
            * is_basic[..., None].float()
            + self.summon_id(summon_code.clamp(0, SUMMON_EMBEDDINGS - 1))
            * is_summon[..., None].float()
            + self.scroll_id(scroll_code.clamp(0, SCROLL_EMBEDDINGS - 1))
            * is_scroll[..., None].float()
        )
        type_id = torch.where(
            is_end,
            torch.zeros_like(candidates),
            torch.where(
                is_basic,
                torch.ones_like(candidates),
                torch.where(is_scroll, torch.full_like(candidates, 2), torch.full_like(candidates, 3)),
            ),
        )
        action_type = self.action_type_battle(type_id)

        if preview is None:
            preview_values = torch.zeros(batch, width, len(PREVIEW_FEATURES), device=device)
            preview_present = torch.zeros(
                batch, width, len(PREVIEW_FEATURES), dtype=torch.bool, device=device
            )
        else:
            if preview.shape != (batch, width, len(PREVIEW_FEATURES)):
                raise ValueError(
                    f"preview must be [B, K, {len(PREVIEW_FEATURES)}], got {tuple(preview.shape)}"
                )
            preview_values = torch.nan_to_num(preview.float(), nan=0.0, posinf=0.0, neginf=0.0)
            if preview_mask is None:
                preview_present = torch.isfinite(preview)
            else:
                if preview_mask.shape == (batch, width):
                    preview_present = preview_mask[:, :, None].expand(
                        batch, width, len(PREVIEW_FEATURES)
                    )
                elif preview_mask.shape == (batch, width, len(PREVIEW_FEATURES)):
                    preview_present = preview_mask
                else:
                    raise ValueError("preview_mask must be [B, K] or [B, K, 5]")
                preview_present = preview_present.to(torch.bool)
            preview_values = preview_values * preview_present.float()
        preview_values = preview_values / self.preview_scale
        flags = torch.stack(
            (
                has_actor.float(),
                start_found.float(),
                has_tile.float(),
                has_slot.float(),
                p["in_battle"][:, None].expand(batch, width).float(),
            ),
            dim=-1,
        )
        x = torch.cat(
            (
                global_token,
                hero_token,
                start_token,
                target_token,
                slot_token,
                skill,
                action_type,
                flags,
                preview_values,
                preview_present.float(),
            ),
            dim=-1,
        )
        return self.battle_candidate(x).squeeze(-1)

    def _score_camp(
        self, h: torch.Tensor, p: dict[str, Any], candidates: torch.Tensor
    ) -> torch.Tensor:
        batch, width = candidates.shape
        device = candidates.device
        zeros_long = torch.zeros_like(candidates)
        zeros = torch.zeros((batch, width, self.d_model), device=device, dtype=h.dtype)

        is_control = (candidates == LEGEND_CONTINUE) | (
            (candidates >= LEGEND_OPEN_SCROLL) & (candidates <= LEGEND_SKIP_SCROLL)
        )
        is_draft_champion = (candidates >= LEGEND_PICK_CHAMPION) & (
            candidates < LEGEND_PICK_LEADER
        )
        is_draft_leader = (candidates >= LEGEND_PICK_LEADER) & (
            candidates < LEGEND_OPEN_SCROLL
        )
        is_pick_summon = (candidates >= LEGEND_PICK_SUMMON) & (
            candidates < LEGEND_PICK_UPGRADE
        )
        is_pick_upgrade = (candidates >= LEGEND_PICK_UPGRADE) & (
            candidates < LEGEND_PICK_SCROLL
        )
        is_swap = (candidates >= LEGEND_PICK_SCROLL) & (candidates < LEGEND_CAST_SCROLL)
        is_pick = is_pick_summon | is_pick_upgrade

        champion_code = (candidates - (LEGEND_PICK_CHAMPION - 1)).clamp(
            0, CHAMPION_EMBEDDINGS - 1
        )
        role = self.champion_roles[champion_code]
        leader_slot = (candidates - LEGEND_PICK_LEADER).clamp(0, HERO_COUNT - 1)
        offer_pos = torch.where(
            is_pick_summon,
            (candidates - LEGEND_PICK_SUMMON).clamp(0, OFFER_SLOTS - 1),
            torch.where(
                is_pick_upgrade,
                (candidates - LEGEND_PICK_UPGRADE).clamp(0, OFFER_SLOTS - 1),
                zeros_long,
            ),
        )
        swap_offset = (candidates - LEGEND_PICK_SCROLL).clamp(min=0)
        side = (swap_offset // 48).clamp(0, 1)
        replace = ((swap_offset % 48) // 3).clamp(0, 15)
        drop = (swap_offset % 3).clamp(0, 2)

        global_token = h[:, GLOBAL_TOKEN].unsqueeze(1).expand(-1, width, -1)

        # Primary entity: champion / leader hero / offer entity / scroll pool.
        champion_token = self.cand_champion_proj(self.champion_id(champion_code))
        leader_token = self._gather_tokens(h, HERO_START + leader_slot, is_draft_leader)
        offer_token = self._gather_tokens(h, OFFER_START + offer_pos, is_pick)
        scroll_states = h[:, SCROLL_START:SCROLL_END]
        scroll_mask = p["scrolls"] > 0
        scroll_pool = (scroll_states * scroll_mask[..., None].float()).sum(dim=1) / (
            scroll_mask.sum(dim=1, keepdim=True).clamp(min=1).float()
        )
        scroll_pool = scroll_pool[:, None, :].expand(-1, width, -1) * is_swap[..., None].float()
        primary = (
            champion_token * is_draft_champion[..., None].float()
            + leader_token
            + offer_token
            + scroll_pool
        )

        # Secondary entity: champion role / offer owner hero / offer side pool.
        role_token = self.cand_role_proj(self.role_id(role.clamp(0, 2)))
        owner_slot = p["offer_owner_slot"].gather(1, offer_pos)
        owner_ok = is_pick & (owner_slot >= 0)
        owner_token = self._gather_tokens(
            h, HERO_START + owner_slot.clamp(0, HERO_COUNT - 1), owner_ok
        )
        side_pool = (
            self._gather_tokens(
                h,
                OFFER_START + (side * 2).clamp(0, OFFER_SLOTS - 1),
                is_swap & (p["offer_kind"] == 1)[:, None],
            )
            + self._gather_tokens(
                h,
                OFFER_START + (side * 2 + 1).clamp(0, OFFER_SLOTS - 1),
                is_swap & (p["offer_kind"] == 1)[:, None],
            )
        ) * 0.5
        secondary = (
            role_token * is_draft_champion[..., None].float()
            + owner_token
            + side_pool
        )

        # Party leader context, shared by every camp candidate.
        leader_hero_slot = (p["leader"] - 1).clamp(0, HERO_COUNT - 1)
        party_leader = self._gather_tokens(
            h,
            (HERO_START + leader_hero_slot)[:, None].expand(batch, width),
            (p["leader"] > 0)[:, None].expand(batch, width),
        )
        zeros_slot = zeros

        type_id = torch.where(
            is_control,
            torch.zeros_like(candidates),
            torch.where(
                is_draft_champion,
                torch.ones_like(candidates),
                torch.where(
                    is_draft_leader,
                    torch.full_like(candidates, 2),
                    torch.where(
                        is_pick_summon,
                        torch.full_like(candidates, 3),
                        torch.where(
                            is_pick_upgrade,
                            torch.full_like(candidates, 4),
                            torch.full_like(candidates, 5),
                        ),
                    ),
                ),
            ),
        )
        action_type = self.action_type_camp(type_id)
        swap_side = self.swap_side_id(side) * is_swap[..., None].float()
        swap_replace = self.swap_replace_id(replace) * is_swap[..., None].float()
        swap_drop = self.swap_drop_id(drop) * is_swap[..., None].float()
        flags = torch.stack(
            (
                (is_draft_champion | is_draft_leader | is_pick | is_swap).float(),
                is_pick.float(),
                (p["leader"] > 0)[:, None].expand(batch, width).float(),
                (is_swap & (p["offer_kind"] == 1)[:, None]).float(),
                ((p["phase"] == PHASE_CAMP) | (p["phase"] == PHASE_DRAFT))[:, None]
                .expand(batch, width)
                .float(),
            ),
            dim=-1,
        )
        x = torch.cat(
            (
                global_token,
                primary,
                secondary,
                party_leader,
                zeros_slot,
                action_type,
                swap_side,
                swap_replace,
                swap_drop,
                flags,
            ),
            dim=-1,
        )
        return self.camp_candidate(x).squeeze(-1)

    # -- forward ------------------------------------------------------------

    def forward(
        self,
        obs: torch.Tensor,
        legal: torch.Tensor,
        candidates: torch.Tensor | Sequence[Sequence[int]],
        candidate_mask: torch.Tensor | None = None,
        *,
        phase: torch.Tensor | None = None,
        preview: torch.Tensor | None = None,
        preview_mask: torch.Tensor | None = None,
        hero_tiles: torch.Tensor | None = None,
        return_tokens: bool = False,
    ) -> dict[str, torch.Tensor]:
        obs = _as_obs(obs)
        batch = obs.shape[0]
        legal = _as_bool(legal, (batch, ACTION_COUNT), "legal")
        cand_ids, cand_mask = _normalize_candidates(
            candidates, candidate_mask, batch, obs.device
        )

        p = self._parse_obs(obs, phase, hero_tiles)
        p["offer_owner_slot"] = self._offer_owner_slots(p)
        tokens, token_mask = self._encode_tokens(p)
        h = self._encode(tokens, token_mask, p)

        battle_scores = self._score_battle(h, p, cand_ids, preview, preview_mask)
        camp_scores = self._score_camp(h, p, cand_ids)
        is_camp_action = (cand_ids >= LEGEND_CONTINUE) & (cand_ids < LEGEND_CAST_SCROLL)
        candidate_scores = torch.where(is_camp_action, camp_scores, battle_scores)

        legal_candidates = cand_mask & legal.gather(
            1, cand_ids.clamp(0, ACTION_COUNT - 1)
        )
        candidate_scores = candidate_scores.masked_fill(~legal_candidates, float("-inf"))

        scores = torch.full(
            (batch, ACTION_COUNT), float("-inf"), dtype=torch.float32, device=obs.device
        )
        scores.scatter_reduce_(
            1,
            cand_ids.clamp(0, ACTION_COUNT - 1),
            candidate_scores,
            reduce="amax",
            include_self=True,
        )
        scores = scores.masked_fill(~legal, float("-inf"))
        log_probs = masked_log_softmax(scores)

        global_state = h[:, GLOBAL_TOKEN]
        trunk = self.value_trunk(global_state)
        campaign_logit = self.campaign_out(trunk).squeeze(-1)
        future_clear = torch.sigmoid(self.future_out(trunk).squeeze(-1))
        battle_logit = self.battle_out(trunk).squeeze(-1)

        out = {
            "scores": scores,
            "log_probs": log_probs,
            "candidate_scores": candidate_scores,
            "candidate_actions": cand_ids,
            "candidate_mask": cand_mask,
            "hidden": trunk,
            "campaign_logit": campaign_logit,
            "future_clear": future_clear,
            "future_clear_count": future_clear * 12.0,
            "battle_logit": battle_logit,
            "token_mask": token_mask,
            "phase": p["phase"],
        }
        if return_tokens:
            out["token_states"] = h
        return out

    def _offer_owner_slots(self, p: dict[str, Any]) -> torch.Tensor:
        """Hero slot owning each of the six camp offer entities (-1 unknown)."""
        batch = p["phase"].shape[0]
        device = p["phase"].device
        kind = p["offer_kind"]
        columns = []
        for position in range(OFFER_SLOTS):
            upgrade_owner = (
                p["offer_upgrade_owner"][:, position] if position < UPGRADE_OFFER_SLOTS
                else torch.zeros(batch, dtype=torch.long, device=device)
            )
            upgrade_slot = (upgrade_owner[:, None] == p["roster"]).to(torch.int64).argmax(dim=-1)
            upgrade_slot = torch.where(
                (upgrade_owner[:, None] == p["roster"]).any(dim=-1),
                upgrade_slot,
                torch.full_like(upgrade_slot, -1),
            )
            column = torch.where(
                kind == 2,
                p["offer_owner"],
                torch.where(kind == 3, upgrade_slot, torch.full_like(upgrade_slot, -1)),
            )
            column = torch.where(
                position < p["offer_count"], column, torch.full_like(column, -1)
            )
            columns.append(column)
        return torch.stack(columns, dim=1)

    # -- checkpoints --------------------------------------------------------

    def checkpoint_metadata(
        self, data_manifest_sha256: str | None = None
    ) -> dict[str, Any]:
        """Metadata stored next to the weights in a checkpoint."""
        return {
            "format": CHECKPOINT_FORMAT,
            "abi": ABI_VERSION,
            "feature_schema": FEATURE_SCHEMA,
            "obs_fields": OBS_FIELDS,
            "action_count": ACTION_COUNT,
            "model_config": self.config.to_dict(),
            "data_manifest_sha256": data_manifest_sha256,
            "torch_version": str(torch.__version__),
            "parameter_count": self.parameter_count(),
        }


# ---------------------------------------------------------------------------
# Input normalisation helpers
# ---------------------------------------------------------------------------


def _as_obs(obs: torch.Tensor) -> torch.Tensor:
    if not isinstance(obs, torch.Tensor):
        raise TypeError("obs must be a torch.Tensor")
    if obs.dim() != 2 or obs.shape[1] != OBS_FIELDS:
        raise ValueError(f"obs must be [B, {OBS_FIELDS}], got {tuple(obs.shape)}")
    if obs.shape[0] < 1:
        raise ValueError("obs batch must be non-empty")
    if obs.is_floating_point() or obs.dtype == torch.bool:
        raise TypeError("obs must be an integer tensor (int16/int32/int64)")
    return obs.long()


def _as_bool(value: torch.Tensor, shape: tuple[int, ...], name: str) -> torch.Tensor:
    if not isinstance(value, torch.Tensor):
        raise TypeError(f"{name} must be a torch.Tensor")
    if value.shape != shape:
        raise ValueError(f"{name} must be {tuple(shape)}, got {tuple(value.shape)}")
    return value if value.dtype == torch.bool else value != 0


def _normalize_candidates(
    candidates: torch.Tensor | Sequence[Sequence[int]],
    candidate_mask: torch.Tensor | None,
    batch: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    if isinstance(candidates, torch.Tensor):
        if candidates.dim() != 2 or candidates.shape[0] != batch:
            raise ValueError(f"candidates must be [B, K], got {tuple(candidates.shape)}")
        ids = candidates.to(device=device, dtype=torch.long)
        if candidate_mask is None:
            mask = ids >= 0
        else:
            mask = _as_bool(candidate_mask, (batch, ids.shape[1]), "candidate_mask")
    else:
        rows = [list(row) for row in candidates]
        if len(rows) != batch:
            raise ValueError(f"candidates must contain {batch} rows, got {len(rows)}")
        width = max((len(row) for row in rows), default=0)
        width = max(width, 1)
        ids = torch.full((batch, width), -1, dtype=torch.long, device=device)
        mask = torch.zeros((batch, width), dtype=torch.bool, device=device)
        for row_index, row in enumerate(rows):
            for column, action in enumerate(row):
                ids[row_index, column] = int(action)
                mask[row_index, column] = True
        if candidate_mask is not None:
            given = _as_bool(candidate_mask, (batch, width), "candidate_mask")
            mask = mask & given
    if bool((ids[mask] < 0).any()) or bool((ids[mask] >= ACTION_COUNT).any()):
        raise ValueError(f"candidate action ids must be in [0, {ACTION_COUNT})")
    return torch.where(mask, ids, torch.full_like(ids, -1)), mask


# ---------------------------------------------------------------------------
# Convenience policy wrapper
# ---------------------------------------------------------------------------


def legal_candidates(legal: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Return every legal action as a padded candidate tensor and mask.

    ``legal`` is ``[B, 592]`` bool.  The returned ``candidates`` ``[B, K]``
    are sorted ascending and padded with ``-1``; ``candidate_mask`` marks
    the valid columns.  ``K`` is the largest legal-action count in the
    batch, so rows with fewer legal actions never pay for another row's
    width.
    """
    if not isinstance(legal, torch.Tensor) or legal.dim() != 2:
        raise ValueError("legal must be a [B, A] tensor")
    if legal.dtype != torch.bool:
        legal = legal != 0
    batch, actions = legal.shape
    if actions != ACTION_COUNT:
        raise ValueError(f"legal must have {ACTION_COUNT} columns, got {actions}")
    positions = torch.arange(actions, device=legal.device).expand(batch, -1)
    sentinel = torch.full_like(positions, actions)
    ordered, _ = torch.sort(torch.where(legal, positions, sentinel), dim=1)
    counts = legal.sum(dim=1)
    width = max(1, int(counts.max().item()) if batch else 0)
    candidates = ordered[:, :width]
    mask = torch.arange(width, device=legal.device)[None, :] < counts[:, None]
    candidates = torch.where(mask, candidates, torch.full_like(candidates, -1))
    return candidates, mask


class EntityV2Policy(EntityV2):
    """Adapter matching the classic ``policy(obs, legal) -> scores`` usage.

    The candidate list is derived from the legal mask, so a single call
    scores every legal action.  The returned mapping is the
    :meth:`EntityV2.forward` output plus ``logits`` as an alias of
    ``scores``; ``campaign_logit``, ``future_clear`` and ``battle_logit``
    are always present.
    """

    def forward(
        self,
        obs: torch.Tensor,
        legal: torch.Tensor,
        *,
        phase: torch.Tensor | None = None,
        preview: torch.Tensor | None = None,
        preview_mask: torch.Tensor | None = None,
        hero_tiles: torch.Tensor | None = None,
        return_tokens: bool = False,
    ) -> dict[str, torch.Tensor]:
        obs = _as_obs(obs)
        batch = obs.shape[0]
        legal = _as_bool(legal, (batch, ACTION_COUNT), "legal")
        candidates, candidate_mask = legal_candidates(legal)
        out = super().forward(
            obs,
            legal,
            candidates,
            candidate_mask,
            phase=phase,
            preview=preview,
            preview_mask=preview_mask,
            hero_tiles=hero_tiles,
            return_tokens=return_tokens,
        )
        out["logits"] = out["scores"]
        return out


# ---------------------------------------------------------------------------
# Checkpoint helpers
# ---------------------------------------------------------------------------


class CheckpointCompatibilityError(ValueError):
    """Raised when a checkpoint was written for a different ABI/schema."""


def save_checkpoint(
    model: EntityV2,
    path: str | os.PathLike[str],
    *,
    optimizer: torch.optim.Optimizer | None = None,
    data_manifest_sha256: str | None = None,
    extra: Mapping[str, Any] | None = None,
) -> Path:
    """Atomically save ``model`` with its config, ABI and feature schema.

    ``data_manifest_sha256`` is optional; when given it must be the SHA-256
    of the frozen offline data manifest used for training.  ``extra`` is
    stored verbatim (keep it JSON-safe).  The file is written to a sibling
    ``.tmp`` path and renamed, matching the data-contract publish rule.
    """
    if not isinstance(model, EntityV2):
        raise TypeError("save_checkpoint expects an EntityV2 model")
    target = Path(path)
    payload: dict[str, Any] = model.checkpoint_metadata(data_manifest_sha256)
    payload["policy_class"] = type(model).__name__
    payload["created_unix"] = int(time.time())
    payload["state_dict"] = {k: v.detach().cpu() for k, v in model.state_dict().items()}
    if optimizer is not None:
        payload["optimizer_state_dict"] = optimizer.state_dict()
    if extra:
        payload["extra"] = dict(extra)
    tmp = target.with_name(target.name + ".tmp")
    torch.save(payload, tmp)
    os.replace(tmp, target)
    return target


def load_checkpoint(
    path: str | os.PathLike[str],
    *,
    map_location: str | torch.device = "cpu",
    expected_abi: str | None = ABI_VERSION,
    expected_feature_schema: str | None = FEATURE_SCHEMA,
    expected_manifest_sha256: str | None = None,
    strict: bool = True,
) -> tuple[EntityV2, dict[str, Any]]:
    """Load an :class:`EntityV2` checkpoint.

    Returns ``(model, metadata)``.  Raises
    :class:`CheckpointCompatibilityError` when the ABI, feature schema,
    observation width, action count or (optionally) the data manifest
    digest do not match.  ``expected_*`` may be set to ``None`` to skip an
    individual check.
    """
    payload = torch.load(Path(path), map_location=map_location, weights_only=True)
    if not isinstance(payload, dict) or payload.get("format") != CHECKPOINT_FORMAT:
        raise CheckpointCompatibilityError(
            f"not an entity_v2 checkpoint (expected format {CHECKPOINT_FORMAT!r})"
        )
    if expected_abi is not None and payload.get("abi") != expected_abi:
        raise CheckpointCompatibilityError(
            f"ABI mismatch: checkpoint declares {payload.get('abi')!r}, "
            f"this build supports {expected_abi!r}"
        )
    if expected_feature_schema is not None and payload.get("feature_schema") != expected_feature_schema:
        raise CheckpointCompatibilityError(
            f"feature schema mismatch: checkpoint declares "
            f"{payload.get('feature_schema')!r}, this build expects "
            f"{expected_feature_schema!r}"
        )
    if payload.get("obs_fields") != OBS_FIELDS or payload.get("action_count") != ACTION_COUNT:
        raise CheckpointCompatibilityError(
            "observation/action width mismatch: checkpoint declares "
            f"obs_fields={payload.get('obs_fields')!r}, "
            f"action_count={payload.get('action_count')!r}; expected "
            f"{OBS_FIELDS}/{ACTION_COUNT}"
        )
    stored_manifest = payload.get("data_manifest_sha256")
    if expected_manifest_sha256 is not None and stored_manifest != expected_manifest_sha256:
        raise CheckpointCompatibilityError(
            f"data manifest mismatch: checkpoint was trained on {stored_manifest!r}, "
            f"expected {expected_manifest_sha256!r}"
        )
    config_data = payload.get("model_config")
    if not isinstance(config_data, Mapping):
        raise CheckpointCompatibilityError("checkpoint is missing model_config")
    config = EntityV2Config.from_dict(config_data)
    policy_class = payload.get("policy_class")
    model = EntityV2Policy(config) if policy_class == "EntityV2Policy" else EntityV2(config)
    model.load_state_dict(payload["state_dict"], strict=strict)
    metadata = {k: v for k, v in payload.items() if k != "state_dict"}
    return model, metadata
