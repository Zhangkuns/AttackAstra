"""Deterministic static attribute priors for Legend 12 entities (jobs, upgrades, scrolls, summons).

This module has zero ML framework dependencies (stdlib + NumPy only) and derives
four normalized ``float32`` tables directly from the repository's authoritative
game data (``data/legend-camp-catalog.json``, ``data/legend-upgrade-catalog-dump.json``,
``src/legend/battle.rs``, ``src/legend/battle/scroll.rs``, ``src/legend/battle/summon.rs``,
``src/legend/battle/passives.rs``, and ``src/legend/camp.rs``).

Row ``0`` of every table is always all zeros, matching the ABI padding index ``0``
("missing / empty").

Table shapes (without optional text priors)
-------------------------------------------
* ``job_prior``:     ``[48, 15]``  (Rust ``Job`` codes 1..47)
* ``upgrade_prior``: ``[229, 76]`` (sorted catalog passive codes 1..228)
* ``scroll_prior``:  ``[85, 30]``  (catalog scroll codes 1..84)
* ``summon_prior``:  ``[79, 39]``  (catalog summon codes 1..78)

An optional ``text_prior_path`` (``.npz`` or ``.pt``) may be passed to
:func:`build_entity_priors` to concatenate offline text embeddings onto any
subset of the four tables with zero architecture rewrite.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
import json
import os
from pathlib import Path
import re
from typing import Mapping

import numpy as np

__all__ = [
    "JOB_ROWS",
    "UPGRADE_ROWS",
    "SCROLL_ROWS",
    "SUMMON_ROWS",
    "CHAMPION_COUNT",
    "MODIFIER_KEYS",
    "EntityPriors",
    "load_optional_text_priors",
    "build_entity_priors",
    "save_entity_priors",
    "load_entity_priors",
]

JOB_ROWS = 48
UPGRADE_ROWS = 229
SCROLL_ROWS = 85
SUMMON_ROWS = 79
CHAMPION_COUNT = 12

MODIFIER_KEYS = (
    "HASTE",
    "PROTECT",
    "REBIRTH",
    "POISON",
    "MARK",
    "REVENGE",
    "DAMAGE_UP",
    "DAMAGE_DOWN",
    "CURSE",
    "FATIGUE",
    "CONFUSE",
    "SPEED_UP",
    "LUNGE",
)
_MODIFIER_INDEX = {name: i for i, name in enumerate(MODIFIER_KEYS)}

# Fallback Rust Job enum table matching src/legend/battle.rs define_jobs! order.
# Each entry: (variant, job_id, kind, attack_order)
# kind in {"champion", "enemy", "spawned", "minion"}.
_FALLBACK_JOBS: tuple[tuple[str, str, str, int], ...] = (
    ("Templar", "TEMPLAR_JOB", "champion", 255),
    ("Acolyte", "ACOLYTE_JOB", "champion", 255),
    ("Gladiator", "GLADIATOR_JOB", "champion", 255),
    ("Bastion", "BASTION_JOB", "champion", 255),
    ("Bombard", "BOMBARD_JOB", "champion", 255),
    ("Tyrant", "TYRANT_JOB", "champion", 255),
    ("Druid", "DRUID_JOB", "champion", 255),
    ("Oracle", "ORACLE_JOB", "champion", 255),
    ("Sorcerer", "SORCERER_JOB", "champion", 255),
    ("Architect", "ARCHITECT_JOB", "champion", 255),
    ("Butcher", "BUTCHER_JOB", "champion", 255),
    ("Hunter", "HUNTER_JOB", "champion", 255),
    ("Troll", "TROLL_JOB", "enemy", 4),
    ("Siren", "SIREN_JOB", "enemy", 255),
    ("Zombie", "ZOMBIE_JOB", "enemy", 5),
    ("Basilisk", "BASILISK_JOB", "enemy", 3),
    ("Unicorn", "UNICORN_JOB", "enemy", 6),
    ("Manticore", "MANTICORE_JOB", "enemy", 7),
    ("Dwarf", "DWARF_JOB", "enemy", 12),
    ("Elf", "ELF_JOB", "enemy", 13),
    ("Cockatrice", "COCKATRICE_JOB", "enemy", 14),
    ("Giant", "GIANT_JOB", "enemy", 15),
    ("Imp", "IMP_JOB", "enemy", 255),
    ("Fairy", "FAIRY_JOB", "enemy", 24),
    ("Gargoyle", "GARGOYLE_JOB", "enemy", 25),
    ("Ooze", "OOZE_JOB", "enemy", 26),
    ("Angel", "ANGEL_JOB", "enemy", 0),
    ("Devil", "DEVIL_JOB", "enemy", 255),
    ("Goblin", "GOBLIN_JOB", "enemy", 11),
    ("Cerberus", "CERBERUS_JOB", "enemy", 2),
    ("Lich", "LICH_JOB", "enemy", 17),
    ("Ogre", "OGRE_JOB", "enemy", 18),
    ("Banshee", "BANSHEE_JOB", "enemy", 19),
    ("Treant", "TREANT_JOB", "enemy", 20),
    ("Behemoth", "BEHEMOTH_JOB", "enemy", 21),
    ("Golem", "GOLEM_JOB", "enemy", 22),
    ("Wurm", "WURM_JOB", "enemy", 23),
    ("Skeleton", "SKELETON", "spawned", 16),
    ("Slime", "SLIME", "spawned", 254),
    ("FireMinion", "FIRE_MINION_JOB", "minion", 255),
    ("IceMinion", "ICE_MINION_JOB", "minion", 255),
    ("EarthMinion", "EARTH_MINION_JOB", "minion", 255),
    ("DarkMinion", "DARK_MINION_JOB", "minion", 255),
    ("LightMinion", "LIGHT_MINION_JOB", "minion", 255),
    ("AirMinion", "AIR_MINION_JOB", "minion", 255),
    ("SoulMinion", "THE_SOUL", "minion", 255),
    ("BombMinion", "BOMB", "minion", 255),
)

_SKILL_ENEMIES = frozenset({"Elf", "Cerberus", "Devil", "Behemoth", "Unicorn", "Cockatrice"})
_GOLEM_TREANT = frozenset({"Golem", "Treant"})
_SLIME_SKELETON = frozenset({"Slime", "Skeleton"})

_ASTRAL_PAR_BY_VARIANT = {
    "Slime": 0,
    "Skeleton": 0,
    "Angel": 5,
    "Devil": 5,
    "Lich": 11,
    "Cerberus": 4,
}

# Authoritative summary descriptions for the 12 leader passives (which live in
# src/legend/battle/passives.rs rather than legend-upgrade-catalog-dump.json).
_LEADER_DESCRIPTIONS = {
    "SHIBBOLETH": "Acolyte leader: channel soul minion damage when casting scroll or killing.",
    "AGE_OF_DISCOVERY": "Architect leader: draw and upgrade scroll on turn start or summon.",
    "WARCRY": "Bastion leader: grant protect shield and revenge to adjacent heroes.",
    "ARSENAL": "Bombard leader: spawn bomb minion and deal splash damage.",
    "ABATTOIR": "Butcher leader: gain overkill damage and heal on kill.",
    "ONE_WITH_NATURE": "Druid leader: heal heroes and summon nature spirit.",
    "FLOW": "Gladiator leader: gain extra haste and move range after skill kill.",
    "LONGSHOT": "Hunter leader: increase skill range and mark distant enemies.",
    "FUTURE_SIGHT": "Oracle leader: draw scroll and grant haste on turn start.",
    "INQUISITION": "Sorcerer leader: deal extra damage and apply curse or mark on scroll.",
    "CHIVALRY": "Templar leader: grant protect shield and heal adjacent allies.",
    "DOMINANCE": "Tyrant leader: deal bonus damage and overkill to enemies on kill.",
}

_UPGRADE_KEYWORDS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("damage", re.compile(r"\b(damage|dmg|deal|strike|hit|pierc|slash|burn|blast)\b", re.I)),
    ("heal", re.compile(r"\b(heal|health|hp|restore|life|steal|drain|regen)\b", re.I)),
    ("shield_protect", re.compile(r"\b(shield|protect|guard|rebirth|armor|block|prevent)\b", re.I)),
    ("move_shift", re.compile(r"\b(move|shift|teleport|swap|push|pull|dash|leap|step|lunge)\b", re.I)),
    ("scroll", re.compile(r"\b(scroll|spell|cast|draw|copy)\b", re.I)),
    ("summon", re.compile(r"\b(summon|minion|bomb|soul|spirit|focus)\b", re.I)),
    ("kill", re.compile(r"\b(kill|slay|death|die|dies|defeat|execute|destroy)\b", re.I)),
    ("overkill", re.compile(r"\b(overkill)\b", re.I)),
    ("turn", re.compile(r"\b(turn|round|start of battle|end of turn|end turn)\b", re.I)),
    ("adjacent", re.compile(r"\b(adjacent|neighbor|next to|nearby|surround|around)\b", re.I)),
    ("range", re.compile(r"\b(range|line|ray|row|column|distance|far|tile|tiles)\b", re.I)),
    ("xp", re.compile(r"\b(xp|experience|level)\b", re.I)),
)

_SCROLL_MECHANIC_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("damage", re.compile(r"apply_scroll_damage|dmg_where|deal_damage|damage_unit|upgrade_damage|execute|health_steal|HealthSteal", re.I)),
    ("aoe", re.compile(r"dmg_where|all_enemies|draw_enemies|neighbors|rays|directional_rays|for\s+\w+\s+in\s+PARTY_SIZE|living_enemies|for\s+_\s+in\s+0\.\.", re.I)),
    ("heal", re.compile(r"heal_living|heal_unit|\.health\s*=|health_steal|HealthSteal|turn_start_health|max_health", re.I)),
    ("protect_shield", re.compile(r"\.protect\s*=\s*true|guard_targets|Modifier::Protect", re.I)),
    ("rebirth", re.compile(r"\.rebirth\s*=\s*true|Modifier::Rebirth", re.I)),
    ("haste", re.compile(r"\.haste\b|Modifier::Haste", re.I)),
    ("lunge", re.compile(r"\.lunge\s*=\s*true|Modifier::Lunge", re.I)),
    ("move_push_swap", re.compile(r"\.tile\s*=|swap|push|pull|teleport|shift|move_range|ignore_obstacles|speed_up", re.I)),
    ("poison", re.compile(r"\.poison\s*=\s*true|Modifier::Poison", re.I)),
    ("curse", re.compile(r"\.curse\s*=\s*true|Modifier::Curse", re.I)),
    ("confuse", re.compile(r"\.confuse\s*=\s*true|Modifier::Confuse", re.I)),
    ("mark", re.compile(r"\.mark\b|Modifier::Mark", re.I)),
    ("revenge", re.compile(r"\.revenge\b|Modifier::Revenge", re.I)),
    ("draw_upgrade_scroll", re.compile(r"reward_power\s*=\s*Some|fixed_scroll\s*=\s*Some|draw_scroll|copy_scroll|upgrade_scroll|SPELL_EUREKA|refresh_summons", re.I)),
    ("summon_minion", re.compile(r"spawn_central_bombs|channel_soul|spawn_minion|Minion|BombMinion|SoulMinion|spawn\(", re.I)),
)

_SUMMON_MECHANIC_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("damage", re.compile(r"damage|dmg|strike|pierc|overkill|splash|hit|beam|spear|blade|bomb|wrath|fury|talons|blitz", re.I)),
    ("aoe", re.compile(r"rays|neighbors|adj|all|filter|for\s+.*in\s+.*PARTY_SIZE|count_ones|cluster|shaker|twister|vortex|overgrowth|stampede|blitz|totality", re.I)),
    ("heal", re.compile(r"heal|restore|health|life|siphon|osmosis|rescue|peace|mercy|reincarnate|born_again|sanctuary|circle_of_life|equalize", re.I)),
    ("protect", re.compile(r"protect|rebirth|shield|guard|sanctuary|iron_body|wonder_guard|born_again|reincarnate|intercession|peace", re.I)),
    ("move_shift_teleport", re.compile(r"swap|teleport|shift|leap|blink|glide|step|shunt|rush|dive|pursuit|vortex|plane_shift|stutter|doppelganger|polarity", re.I)),
    ("poison", re.compile(r"poison|venom|toxic", re.I)),
    ("curse", re.compile(r"curse|doom|void|flagellation|nothingness", re.I)),
    ("mark", re.compile(r"mark|stalk|chain|destiny|hunter|focus", re.I)),
    ("execute", re.compile(r"execute|cull|doom|deaths_echo|kill|lethal", re.I)),
    ("extra_action_haste", re.compile(r"haste|used\s*=\s*false|refresh|actions\s*\+=|time_loop|lightspeed|stutter|temporal|duplicate|again|repeat|capitalize", re.I)),
    ("scroll", re.compile(r"scroll|spell|mana|epiphany|esoterica|sleight|gambit|study|duplicate|mana_rift", re.I)),
)


@dataclass(frozen=True)
class EntityPriors:
    """Static normalized ``float32`` attribute tables for all Legend 12 entity families."""

    job_prior: np.ndarray      # [48, D_job]
    upgrade_prior: np.ndarray  # [229, D_upg]
    scroll_prior: np.ndarray   # [85, D_scr]
    summon_prior: np.ndarray   # [79, D_sum]

    @property
    def job_dim(self) -> int:
        return int(self.job_prior.shape[1])

    @property
    def upgrade_dim(self) -> int:
        return int(self.upgrade_prior.shape[1])

    @property
    def scroll_dim(self) -> int:
        return int(self.scroll_prior.shape[1])

    @property
    def summon_dim(self) -> int:
        return int(self.summon_prior.shape[1])


def _default_repo_root() -> Path:
    return Path(__file__).resolve().parents[1]


def _parse_jobs_from_battle_rs(battle_rs_path: Path) -> list[tuple[str, str, str, int]]:
    """Parse ``define_jobs!`` from ``src/legend/battle.rs`` with exact fallback."""
    try:
        text = battle_rs_path.read_text(encoding="utf-8")
    except OSError:
        return list(_FALLBACK_JOBS)
    m = re.search(r"define_jobs!\s*\{(.*?)\n\}", text, re.S)
    if not m:
        return list(_FALLBACK_JOBS)
    body = m.group(1)

    def _extract_block(label: str) -> str:
        bm = re.search(rf"{label}:\s*\[(.*?)\]", body, re.S)
        return bm.group(1) if bm else ""

    rows: list[tuple[str, str, str, int]] = []
    for var, jid in re.findall(r"(\w+)\s*=>\s*\"([A-Z0-9_]+)\"", _extract_block("champions")):
        rows.append((var, jid, "champion", 255))
    for label, kind in (("enemies", "enemy"), ("spawned", "spawned")):
        for var, jid, ord_s in re.findall(
            r"(\w+)\s*=>\s*\(\"([A-Z0-9_]+)\"\s*,\s*(u8::MAX|\d+)\)",
            _extract_block(label),
        ):
            order = 255 if ord_s == "u8::MAX" else int(ord_s)
            rows.append((var, jid, kind, order))
    for var, jid in re.findall(r"(\w+)\s*=>\s*\"([A-Z0-9_]+)\"", _extract_block("minions")):
        rows.append((var, jid, "minion", 255))

    if len(rows) != JOB_ROWS - 1:
        return list(_FALLBACK_JOBS)
    return rows


def _extract_scroll_arms(scroll_rs_path: Path, camp_rs_path: Path) -> dict[str, str]:
    """Extract Rust match-arm snippets for each ``SPELL_*`` id."""
    arms: dict[str, str] = {}
    if scroll_rs_path.is_file():
        text = scroll_rs_path.read_text(encoding="utf-8")
        m = re.search(r"fn cast_scroll\b.*?match id \{(.*?)\n        \}\n", text, re.S)
        if m:
            cast_body = m.group(1)
            cur_keys: list[str] = []
            cur_lines: list[str] = []
            depth = 0
            for line in cast_body.splitlines():
                if depth == 0 and "=>" in line:
                    if cur_keys:
                        snippet = "\n".join(cur_lines)
                        for k in cur_keys:
                            arms[k] = arms.get(k, "") + "\n" + snippet
                        cur_keys, cur_lines = [], []
                    lhs, rhs = line.split("=>", 1)
                    keys = re.findall(r"\"(SPELL_[A-Z0-9_]+)\"", lhs)
                    if keys:
                        cur_keys = keys
                        cur_lines = [rhs]
                        depth = rhs.count("{") - rhs.count("}")
                        if depth == 0 and rhs.rstrip().endswith(","):
                            for k in cur_keys:
                                arms[k] = arms.get(k, "") + "\n" + rhs
                            cur_keys, cur_lines = [], []
                elif cur_keys:
                    cur_lines.append(line)
                    depth += line.count("{") - line.count("}")
                    if depth <= 0:
                        depth = 0
                        snippet = "\n".join(cur_lines)
                        for k in cur_keys:
                            arms[k] = arms.get(k, "") + "\n" + snippet
                        cur_keys, cur_lines = [], []
    if camp_rs_path.is_file():
        camp_text = camp_rs_path.read_text(encoding="utf-8")
        m_res = re.search(r"fn resolve_battle_scroll\b.*?match spell \{(.*?)\n        \}", camp_text, re.S)
        if m_res:
            for k in re.findall(r"\"(SPELL_[A-Z0-9_]+)\"", m_res.group(1)):
                arms[k] = arms.get(k, "") + "\ndraw_scroll"
    return arms


def _extract_summon_snippets(summon_rs_path: Path, battle_rs_path: Path) -> dict[str, str]:
    """Extract Rust code context for every ``SKILL_*`` summon id."""
    snippets: dict[str, str] = {}
    if not summon_rs_path.is_file():
        return snippets
    summon_text = summon_rs_path.read_text(encoding="utf-8")
    m = re.search(r"shift_skills!\s*\{(.*?)\}", summon_text, re.S)
    if not m:
        return snippets
    pairs = re.findall(r"(\w+)\s*=>\s*\"(SKILL_[A-Z0-9_]+)\"", m.group(1))
    var_to_id = {var: sid for var, sid in pairs}

    # Combine relevant source sections (skip unit test modules at the end of files).
    sources = []
    for path in (summon_rs_path, battle_rs_path):
        if path.is_file():
            raw = path.read_text(encoding="utf-8")
            cut = raw.find("#[cfg(test)]")
            sources.append(raw[:cut] if cut != -1 else raw)
    combined_lines: list[str] = []
    for src in sources:
        combined_lines.extend(src.splitlines())

    for idx, line in enumerate(combined_lines):
        if "ShiftSkill::" not in line and "Self::" not in line:
            continue
        found = re.findall(r"(?:ShiftSkill|Self)::(\w+)", line)
        if not found:
            continue
        window = "\n".join(combined_lines[max(0, idx - 1) : min(len(combined_lines), idx + 9)])
        for var in found:
            sid = var_to_id.get(var)
            if sid is not None:
                snippets[sid] = snippets.get(sid, "") + "\n" + window
    return snippets


def _build_job_prior(
    camp_data: Mapping[str, object], battle_rs_path: Path
) -> np.ndarray:
    """Construct ``job_prior [48, 15]`` float32 table."""
    jobs = _parse_jobs_from_battle_rs(battle_rs_path)
    champ_by_id = {c["id"]: c for c in camp_data["champions"]}  # type: ignore[index]
    table = np.zeros((JOB_ROWS, 15), dtype=np.float32)

    for idx, (variant, jid, kind, attack_order) in enumerate(jobs):
        code = idx + 1  # 1-based ABI job code
        is_hero = kind == "champion"
        is_minion = kind == "minion"
        is_astral = not is_hero and not is_minion

        table[code, 0] = 1.0 if is_hero else 0.0
        table[code, 1] = 1.0 if is_astral else 0.0
        table[code, 2] = 1.0 if is_minion else 0.0

        if is_astral:
            par = _ASTRAL_PAR_BY_VARIANT.get(variant, 3)
            table[code, 3] = float(par) / 11.0
        else:
            table[code, 3] = 0.0

        if attack_order == 255:
            table[code, 4] = 0.0
            table[code, 5] = 0.0
        elif attack_order == 254:
            table[code, 4] = 1.0
            table[code, 5] = 1.0
        else:
            table[code, 4] = min(float(attack_order) / 30.0, 1.0)
            table[code, 5] = 1.0

        if is_hero:
            champ = champ_by_id.get(jid)
            if champ is not None:
                role = int(champ["role"])
                if 0 <= role < 3:
                    table[code, 6 + role] = 1.0
                table[code, 9] = float(champ.get("health", 8)) / 12.0

        table[code, 10] = 1.0 if variant == "Basilisk" else 0.0
        table[code, 11] = 1.0 if variant in _SKILL_ENEMIES else 0.0
        table[code, 12] = 1.0 if variant in _GOLEM_TREANT else 0.0
        table[code, 13] = 1.0 if variant == "Siren" else 0.0
        table[code, 14] = 1.0 if variant in _SLIME_SKELETON else 0.0

    return table


def _build_upgrade_prior(
    camp_data: Mapping[str, object], upgrade_dump: list[dict]
) -> np.ndarray:
    """Construct ``upgrade_prior [229, 76]`` float32 table."""
    champions: list[dict] = camp_data["champions"]  # type: ignore[assignment]
    champ_idx = {c["id"]: i for i, c in enumerate(champions)}
    leader_owner = {c["leader"]: c["id"] for c in champions}
    upgrade_owner_fallback: dict[str, str] = {}
    for c in champions:
        for uid in c.get("upgrades", []):
            upgrade_owner_fallback[uid] = c["id"]

    dump_by_id = {entry["id"]: entry for entry in upgrade_dump}
    passives: Mapping[str, dict] = camp_data["passives"]  # type: ignore[assignment]
    passive_keys = sorted(passives.keys())
    assert len(passive_keys) == UPGRADE_ROWS - 1, (
        f"expected {UPGRADE_ROWS - 1} passives, got {len(passive_keys)}"
    )

    # Layout (76 dims):
    #   0..3   kind one-hot (solo, pair, leader)
    #   3..15  owner champion one-hot (12)
    #  15..27  pair champion one-hot (12)
    #  27..29  level_min / 7, level_max / 7
    #  29..32  grants_added_spell, has_skill_replacement, has_passive_replacement
    #  32..34  adds_spells_cnt / 4, removes_spells_cnt / 4
    #  34..38  damage_template_1/2 / 10, health_template_1/2 / 10
    #  38..51  modifier multi-hot (13)
    #  51..64  modifier normalized values (13)
    #  64..76  mechanic keyword flags (12)
    table = np.zeros((UPGRADE_ROWS, 76), dtype=np.float32)

    for idx, pid in enumerate(passive_keys):
        code = idx + 1
        cat_meta = passives[pid]
        dump_meta = dump_by_id.get(pid)

        # Kind & owner
        if pid in leader_owner:
            kind_i = 2  # leader
            owner_id = leader_owner[pid]
            pair_id = cat_meta.get("pair")
        elif dump_meta is not None:
            kind_str = str(dump_meta.get("kind", "solo"))
            kind_i = 1 if kind_str == "pair" else 0
            owner_id = dump_meta.get("owner") or upgrade_owner_fallback.get(pid)
            pair_id = dump_meta.get("pair_champion_job") or cat_meta.get("pair")
        else:
            pair_id = cat_meta.get("pair")
            kind_i = 1 if pair_id else 0
            owner_id = upgrade_owner_fallback.get(pid)

        table[code, kind_i] = 1.0
        if owner_id in champ_idx:
            table[code, 3 + champ_idx[owner_id]] = 1.0
        if pair_id in champ_idx:
            table[code, 15 + champ_idx[pair_id]] = 1.0

        lvl_min = float(dump_meta.get("level_min", cat_meta.get("min", 0)) if dump_meta else cat_meta.get("min", 0))
        lvl_max = float(dump_meta.get("level_max", cat_meta.get("max", 0)) if dump_meta else cat_meta.get("max", 0))
        table[code, 27] = np.clip(lvl_min / 7.0, 0.0, 1.0)
        table[code, 28] = np.clip(lvl_max / 7.0, 0.0, 1.0)

        grants = bool(dump_meta.get("grants_added_spell", False)) if dump_meta else bool(cat_meta.get("grant", False))
        has_skill_rep = bool(dump_meta.get("skill_replacement")) if dump_meta else False
        has_pass_rep = bool(
            (dump_meta and (dump_meta.get("passive_replacement") or dump_meta.get("passive_to_replace")))
            or cat_meta.get("replacement")
            or cat_meta.get("replace")
        )
        adds = dump_meta.get("spells_to_add_to_pool", []) if dump_meta else cat_meta.get("add", [])
        removes = dump_meta.get("spells_to_remove_from_pool", []) if dump_meta else cat_meta.get("remove", [])
        table[code, 29] = 1.0 if grants else 0.0
        table[code, 30] = 1.0 if has_skill_rep else 0.0
        table[code, 31] = 1.0 if has_pass_rep else 0.0
        table[code, 32] = np.clip(len(adds) / 4.0, 0.0, 1.0)
        table[code, 33] = np.clip(len(removes) / 4.0, 0.0, 1.0)

        # Numeric & modifier templates
        if dump_meta is not None:
            templates = dump_meta.get("templates") or {}
            for slot_i, key in enumerate(("damage_template_1", "damage_template_2", "health_template_1", "health_template_2")):
                val = templates.get(key)
                if isinstance(val, (int, float)):
                    table[code, 34 + slot_i] = np.clip(float(val) / 10.0, -1.0, 2.0)

            for mod_key in ("modifier_template_1", "modifier_template_2"):
                m_entry = templates.get(mod_key)
                if isinstance(m_entry, dict):
                    m_name = str(m_entry.get("modifier") or "").upper()
                    m_val = m_entry.get("value")
                    if m_name in _MODIFIER_INDEX:
                        mi = _MODIFIER_INDEX[m_name]
                        table[code, 38 + mi] = 1.0
                        if isinstance(m_val, (int, float)):
                            table[code, 51 + mi] = np.clip(float(m_val) / 4.0, 0.0, 1.0)
                        else:
                            table[code, 51 + mi] = max(table[code, 51 + mi], 0.25)
                    elif m_name == "HEALTH_UP" and isinstance(m_val, (int, float)):
                        table[code, 36] = max(table[code, 36], np.clip(float(m_val) / 10.0, 0.0, 2.0))
                    elif m_name == "HEALTH_DOWN" and isinstance(m_val, (int, float)):
                        table[code, 37] = min(table[code, 37], -np.clip(float(m_val) / 10.0, 0.0, 2.0))

            mod_map = dump_meta.get("modifier_templates") or {}
            for m_name_raw in mod_map.values():
                if not m_name_raw:
                    continue
                m_name = str(m_name_raw).upper()
                if m_name in _MODIFIER_INDEX:
                    mi = _MODIFIER_INDEX[m_name]
                    table[code, 38 + mi] = 1.0
                    if table[code, 51 + mi] == 0.0:
                        table[code, 51 + mi] = 0.25

        # Keyword flags from description (+ leader summary for leader passives)
        desc = ""
        if dump_meta is not None:
            desc = str(dump_meta.get("description") or "")
        elif pid in _LEADER_DESCRIPTIONS:
            desc = _LEADER_DESCRIPTIONS[pid]
        desc_upper = desc.upper()
        # Also detect modifier mentions in description text (e.g. Poison, Curse, Damage Up, Lunge, Speed Up).
        for m_name, mi in _MODIFIER_INDEX.items():
            spaced = m_name.replace("_", " ")
            if m_name in desc_upper or spaced in desc_upper:
                table[code, 38 + mi] = 1.0
                if table[code, 51 + mi] == 0.0:
                    table[code, 51 + mi] = 0.25
        for kw_i, (_, pat) in enumerate(_UPGRADE_KEYWORDS):
            if pat.search(desc):
                table[code, 64 + kw_i] = 1.0

    return table


def _build_scroll_prior(
    camp_data: Mapping[str, object],
    scroll_rs_path: Path,
    camp_rs_path: Path,
) -> np.ndarray:
    """Construct ``scroll_prior [85, 30]`` float32 table."""
    champions: list[dict] = camp_data["champions"]  # type: ignore[assignment]
    spells: list[dict] = camp_data["spells"]  # type: ignore[assignment]
    passives: Mapping[str, dict] = camp_data["passives"]  # type: ignore[assignment]
    assert len(spells) == SCROLL_ROWS - 1, f"expected {SCROLL_ROWS - 1} spells, got {len(spells)}"

    # Map each spell -> set of champion indices whose starter, pool, or upgrade-added spells include it.
    spell_champs: dict[str, set[int]] = {}
    for ci, champ in enumerate(champions):
        starter = champ.get("starter")
        if starter:
            spell_champs.setdefault(starter, set()).add(ci)
        for sid in champ.get("pool", []):
            spell_champs.setdefault(sid, set()).add(ci)
        for uid in champ.get("upgrades", []):
            pmeta = passives.get(uid, {})
            for sid in pmeta.get("add", []):
                spell_champs.setdefault(sid, set()).add(ci)
    common_ids = {entry[0] for entry in camp_data.get("common", [])}  # type: ignore[union-attr]
    scroll_arms = _extract_scroll_arms(scroll_rs_path, camp_rs_path)

    # Layout (30 dims):
    #   0      power_level / 5.0
    #   1      once flag
    #   2..14  champion pool affinity (12)
    #  14      common flag
    #  15..30  15 mechanic tags from scroll.rs / camp.rs / id
    table = np.zeros((SCROLL_ROWS, 30), dtype=np.float32)

    for idx, spell in enumerate(spells):
        code = idx + 1
        sid = spell["id"]
        table[code, 0] = np.clip(float(spell.get("power", 0)) / 5.0, 0.0, 1.0)
        table[code, 1] = 1.0 if spell.get("once", False) else 0.0
        aff = spell_champs.get(sid, set())
        for ci in aff:
            table[code, 2 + ci] = 1.0
        table[code, 14] = 1.0 if (sid in common_ids or not aff) else 0.0

        text = sid + "\n" + scroll_arms.get(sid, "")
        for ti, (_, pat) in enumerate(_SCROLL_MECHANIC_PATTERNS):
            if pat.search(text):
                table[code, 15 + ti] = 1.0

    return table


def _build_summon_prior(
    camp_data: Mapping[str, object],
    summon_rs_path: Path,
    battle_rs_path: Path,
) -> np.ndarray:
    """Construct ``summon_prior [79, 39]`` float32 table."""
    champions: list[dict] = camp_data["champions"]  # type: ignore[assignment]
    summons: list[dict] = camp_data["summons"]  # type: ignore[assignment]
    assert len(summons) == SUMMON_ROWS - 1, f"expected {SUMMON_ROWS - 1} summons, got {len(summons)}"

    sig_champ = {c["signature"]: i for i, c in enumerate(champions) if c.get("signature")}
    unit_names = sorted({str(s.get("unit", "")) for s in summons if s.get("unit")})
    unit_idx = {name: i for i, name in enumerate(unit_names[:12])}
    snippets = _extract_summon_snippets(summon_rs_path, battle_rs_path)

    # Layout (39 dims):
    #   0..12  signature champion affinity (12)
    #  12..15  role one-hot (3)
    #  15      draftable flag
    #  16..28  summon spirit unit one-hot (12)
    #  28..39  11 mechanic tags from battle.rs / summon.rs / id
    table = np.zeros((SUMMON_ROWS, 39), dtype=np.float32)

    for idx, summon in enumerate(summons):
        code = idx + 1
        sid = summon["id"]
        if sid in sig_champ:
            table[code, sig_champ[sid]] = 1.0
        role = int(summon.get("role", -1))
        if 0 <= role < 3:
            table[code, 12 + role] = 1.0
        table[code, 15] = 1.0 if summon.get("draftable", False) else 0.0
        unit = str(summon.get("unit", ""))
        if unit in unit_idx:
            table[code, 16 + unit_idx[unit]] = 1.0

        text = sid + "\n" + snippets.get(sid, "")
        for ti, (_, pat) in enumerate(_SUMMON_MECHANIC_PATTERNS):
            if pat.search(text):
                table[code, 28 + ti] = 1.0

    return table


def load_optional_text_priors(
    text_prior_path: str | os.PathLike[str] | None = None,
) -> dict[str, np.ndarray]:
    """Load optional offline text-embedding prior matrices from ``.npz`` or ``.pt``.

    Expected optional keys: ``job_text`` ``[48, D]``, ``upgrade_text`` ``[229, D]``,
    ``scroll_text`` ``[85, D]``, ``summon_text`` ``[79, D]``.  Row ``0`` is forced
    to zero and all entries are validated as finite ``float32``.
    """
    if not text_prior_path:
        return {}
    path = Path(text_prior_path)
    if not path.is_file():
        raise FileNotFoundError(f"text_prior_path not found: {path}")

    expected_rows = {
        "job_text": JOB_ROWS,
        "upgrade_text": UPGRADE_ROWS,
        "scroll_text": SCROLL_ROWS,
        "summon_text": SUMMON_ROWS,
    }
    raw: dict[str, np.ndarray] = {}
    if path.suffix == ".npz":
        with np.load(path, allow_pickle=False) as z:
            for key in expected_rows:
                if key in z:
                    raw[key] = np.asarray(z[key], dtype=np.float32)
    else:
        import torch

        obj = torch.load(path, map_location="cpu", weights_only=True)
        if not isinstance(obj, Mapping):
            raise ValueError(f"text_prior_path {path} must store a mapping of arrays/tensors")
        for key in expected_rows:
            if key in obj and obj[key] is not None:
                val = obj[key]
                raw[key] = (
                    val.detach().cpu().numpy().astype(np.float32, copy=False)
                    if torch.is_tensor(val)
                    else np.asarray(val, dtype=np.float32)
                )

    out: dict[str, np.ndarray] = {}
    for key, arr in raw.items():
        rows = expected_rows[key]
        if arr.ndim != 2 or arr.shape[0] != rows:
            raise ValueError(f"{key} must have shape [{rows}, D], got {arr.shape}")
        if not np.isfinite(arr).all():
            raise ValueError(f"{key} contains non-finite values")
        clean = np.ascontiguousarray(arr, dtype=np.float32).copy()
        clean[0, :] = 0.0
        out[key] = clean
    return out


@lru_cache(maxsize=8)
def _build_cached(root_str: str, text_path_str: str | None) -> EntityPriors:
    root = Path(root_str)
    camp_path = root / "data/legend-camp-catalog.json"
    upg_path = root / "data/legend-upgrade-catalog-dump.json"
    battle_rs = root / "src/legend/battle.rs"
    scroll_rs = root / "src/legend/battle/scroll.rs"
    summon_rs = root / "src/legend/battle/summon.rs"
    camp_rs = root / "src/legend/camp.rs"

    camp_data = json.loads(camp_path.read_text(encoding="utf-8"))
    upgrade_dump = json.loads(upg_path.read_text(encoding="utf-8"))

    job = _build_job_prior(camp_data, battle_rs)
    upgrade = _build_upgrade_prior(camp_data, upgrade_dump)
    scroll = _build_scroll_prior(camp_data, scroll_rs, camp_rs)
    summon = _build_summon_prior(camp_data, summon_rs, battle_rs)

    text_priors = load_optional_text_priors(text_path_str)
    if "job_text" in text_priors:
        job = np.ascontiguousarray(np.concatenate([job, text_priors["job_text"]], axis=1))
    if "upgrade_text" in text_priors:
        upgrade = np.ascontiguousarray(np.concatenate([upgrade, text_priors["upgrade_text"]], axis=1))
    if "scroll_text" in text_priors:
        scroll = np.ascontiguousarray(np.concatenate([scroll, text_priors["scroll_text"]], axis=1))
    if "summon_text" in text_priors:
        summon = np.ascontiguousarray(np.concatenate([summon, text_priors["summon_text"]], axis=1))

    for name, arr in (
        ("job_prior", job),
        ("upgrade_prior", upgrade),
        ("scroll_prior", scroll),
        ("summon_prior", summon),
    ):
        assert np.isfinite(arr).all(), f"{name} has non-finite values"
        assert np.all(arr[0] == 0.0), f"{name} row 0 must be all zeros"
        arr.flags.writeable = False

    return EntityPriors(
        job_prior=job,
        upgrade_prior=upgrade,
        scroll_prior=scroll,
        summon_prior=summon,
    )


def build_entity_priors(
    repo_root: str | os.PathLike[str] | None = None,
    *,
    text_prior_path: str | os.PathLike[str] | None = None,
) -> EntityPriors:
    """Build (and cache) the four deterministic static entity prior tables."""
    root = _default_repo_root() if repo_root is None else Path(repo_root)
    root_str = str(root.resolve())
    text_str: str | None = None
    if text_prior_path:
        tp = Path(text_prior_path)
        if not tp.is_file() and not tp.is_absolute() and (root / tp).is_file():
            tp = root / tp
        text_str = str(tp.resolve())
    return _build_cached(root_str, text_str)


def save_entity_priors(path: str | os.PathLike[str], priors: EntityPriors) -> Path:
    """Persist ``EntityPriors`` to a compressed ``.npz`` archive."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        target,
        job_prior=priors.job_prior,
        upgrade_prior=priors.upgrade_prior,
        scroll_prior=priors.scroll_prior,
        summon_prior=priors.summon_prior,
    )
    return target


def load_entity_priors(path: str | os.PathLike[str]) -> EntityPriors:
    """Load ``EntityPriors`` from a ``.npz`` archive written by :func:`save_entity_priors`."""
    with np.load(Path(path), allow_pickle=False) as z:
        job = np.ascontiguousarray(z["job_prior"], dtype=np.float32)
        upgrade = np.ascontiguousarray(z["upgrade_prior"], dtype=np.float32)
        scroll = np.ascontiguousarray(z["scroll_prior"], dtype=np.float32)
        summon = np.ascontiguousarray(z["summon_prior"], dtype=np.float32)
    for arr in (job, upgrade, scroll, summon):
        arr.flags.writeable = False
    return EntityPriors(
        job_prior=job,
        upgrade_prior=upgrade,
        scroll_prior=scroll,
        summon_prior=summon,
    )
