#!/usr/bin/env python3
"""Build offline Qwen4-35B-A3B semantic text priors for AttackAstra Legend 12.

Outputs
-------
1. ``data/entity-rule-cards.json``
   Clean, template-expanded English rule cards for all 437 Legend 12 entities
   aligned to the exact ABI v6 1-based vocabulary ordering:
   - ``job``:     47 entities (codes 1..47, ``define_jobs!`` order in ``src/legend/battle.rs``)
   - ``scroll``:  84 entities (codes 1..84, ``spells`` order in ``data/legend-camp-catalog.json``)
   - ``summon``:  78 entities (codes 1..78, ``summons`` order in ``data/legend-camp-catalog.json``)
   - ``upgrade``: 228 entities (codes 1..228, sorted ``passives`` key order in ``data/legend-camp-catalog.json``)

2. ``data/entity-qwen4-priors.npz``
   Zero-padded, PCA-compressed, unit-L2-normalized ``float32`` matrices compatible
   with ``python/entity_priors.py::load_optional_text_priors`` (``allow_pickle=False``):
   - ``job_text``:     ``(48, 32)``
   - ``scroll_text``:  ``(85, 48)``
   - ``summon_text``:  ``(79, 48)``
   - ``upgrade_text``: ``(229, 48)``
   - ``metadata``:     JSON string array with model, layers, pooling, PCA variance, SHA256.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import re
import signal
import subprocess
import sys
import time
import urllib.error
import urllib.request
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
CONTENT_DIR = REPO_ROOT / ".local/recovered/content"
CATALOG_PATH = REPO_ROOT / "data/legend-camp-catalog.json"
UPGRADE_DUMP_PATH = REPO_ROOT / "data/legend-upgrade-catalog-dump.json"
BATTLE_RS_PATH = REPO_ROOT / "src/legend/battle.rs"
DEFAULT_CARDS_PATH = REPO_ROOT / "data/entity-rule-cards.json"
DEFAULT_OUTPUT_PATH = REPO_ROOT / "data/entity-qwen4-priors.npz"

DEFAULT_MODEL_PATH = Path(
    "/home/zks/Disk/waterpaper/Inkling2Mini/models/donors/Qwen4-35B-A3B-FP8"
)
DEFAULT_SERVE_SCRIPT = REPO_ROOT / ".local/sglang-qwen4/serve-qwen4.sh"
DEFAULT_CAPTURES_DIR = REPO_ROOT / ".local/sglang-qwen4/captures"

ROLE_NAMES = {
    0: "Knight (targets adjacent tiles after moving)",
    1: "Mage (targets distant lines after moving)",
    2: "Rogue (targets traveled tiles after moving)",
}
ROLE_SHORT = {0: "Knight", 1: "Mage", 2: "Rogue"}

ASTRAL_PAR = {
    "Slime": 0,
    "Skeleton": 0,
    "Angel": 5,
    "Devil": 5,
    "Lich": 11,
    "Cerberus": 4,
}

TARGET_DIMS = {
    "job": 32,
    "scroll": 48,
    "summon": 48,
    "upgrade": 48,
}

EXPECTED_COUNTS = {
    "job": 47,
    "scroll": 84,
    "summon": 78,
    "upgrade": 228,
}


# ---------------------------------------------------------------------------
# Godot .tres parser & exact English template expander
# ---------------------------------------------------------------------------

@dataclass
class TresFile:
    path: Path
    script_class: str
    ext: dict[str, str]
    sub: dict[str, dict[str, str]]
    props: dict[str, str]


def _parse_kv_block(text: str) -> dict[str, str]:
    props: dict[str, str] = {}
    lines = text.splitlines()
    i = 0
    while i < len(lines):
        m = re.match(r"^([A-Za-z0-9_/]+)\s*=\s*(.*)$", lines[i])
        if m:
            k, v = m.group(1), m.group(2).strip()
            if v.startswith('"'):
                # Handle multiline Godot string literals
                def _is_closed(s: str) -> bool:
                    # Count unescaped quotes
                    esc = False
                    q = 0
                    for ch in s:
                        if esc:
                            esc = False
                        elif ch == "\\":
                            esc = True
                        elif ch == '"':
                            q += 1
                    return q >= 2 and s.rstrip().endswith('"')

                if not _is_closed(v):
                    buf = [v]
                    i += 1
                    while i < len(lines):
                        buf.append(lines[i])
                        if _is_closed("\n".join(buf)):
                            break
                        i += 1
                    v = "\n".join(buf)
            props[k] = v
        i += 1
    return props


def _unquote(val: str | None) -> str:
    if not val:
        return ""
    s = val.strip()
    if len(s) >= 2 and s[0] == '"' and s[-1] == '"':
        s = s[1:-1]
    s = s.replace('\\"', '"').replace("\\n", "\n").replace("\\t", " ")
    return s


def parse_tres(path: Path) -> TresFile:
    txt = path.read_text(encoding="utf-8", errors="ignore")
    sc_m = re.search(r'script_class="([^"]+)"', txt.splitlines()[0] if txt else "")
    script_class = sc_m.group(1) if sc_m else ""

    ext: dict[str, str] = {}
    for m in re.finditer(
        r'\[ext_resource\s+[^\]]*path="([^"]+)"[^\]]*id="([^"]+)"', txt
    ):
        ext[m.group(2)] = m.group(1)

    sub: dict[str, dict[str, str]] = {}
    sub_matches = list(re.finditer(r'^\[sub_resource\s+[^\]]*id="([^"]+)"[^\]]*\]', txt, re.M))
    res_match = re.search(r"^\[resource\]", txt, re.M)
    res_pos = res_match.start() if res_match else len(txt)

    for idx, sm in enumerate(sub_matches):
        sid = sm.group(1)
        end = sub_matches[idx + 1].start() if idx + 1 < len(sub_matches) else res_pos
        sub[sid] = _parse_kv_block(txt[sm.end() : end])

    props = _parse_kv_block(txt[res_match.end() :]) if res_match else {}
    return TresFile(path=path, script_class=script_class, ext=ext, sub=sub, props=props)


class ContentDB:
    """Indexed repository of recovered Godot .tres files for exact template expansion."""

    def __init__(self, recovered_root: Path):
        self.recovered_root = recovered_root
        self.content_root = recovered_root / "content"
        self.by_path: dict[Path, TresFile] = {}
        self.by_id: dict[str, TresFile] = {}
        self.keywords: dict[str, tuple[str, str]] = {}  # ID -> (singular, plural)
        self.modifiers: dict[str, tuple[str, bool, str]] = {}  # ID -> (name, is_stackable, desc)
        self.levels: dict[str, str] = {}
        self.names_by_id: dict[str, str] = {}

        for p in sorted(self.content_root.rglob("*.tres")):
            tf = parse_tres(p)
            self.by_path[p.resolve()] = tf
            rid = _unquote(tf.props.get("id"))
            if rid:
                self.by_id[rid] = tf
                name = _unquote(tf.props.get("name"))
                if name:
                    self.names_by_id[rid] = name

        # Keywords
        for p in sorted((self.content_root / "keywords").glob("*.tres")):
            tf = self.by_path[p.resolve()]
            rid = _unquote(tf.props.get("id"))
            name = _unquote(tf.props.get("name"))
            plural = _unquote(tf.props.get("name_plural")) or (name + "s")
            if rid:
                self.keywords[rid] = (name, plural)

        # Modifiers
        for p in sorted((self.content_root / "modifiers").rglob("*.tres")):
            tf = self.by_path[p.resolve()]
            rid = _unquote(tf.props.get("id"))
            if rid:
                name = _unquote(tf.props.get("name")) or rid.replace("_", " ").title()
                stackable = tf.props.get("is_stackable", "false").strip().lower() == "true"
                desc = _unquote(tf.props.get("description"))
                self.modifiers[rid] = (name, stackable, desc)

        # Levels
        for p in sorted((self.content_root / "levels").glob("*.tres")):
            tf = self.by_path[p.resolve()]
            rid = _unquote(tf.props.get("id"))
            if rid:
                num = rid.replace("LEVEL_", "")
                self.levels[rid] = f"Level {num}"

    def resolve_ext(self, tf: TresFile, val: str | None) -> TresFile | None:
        if not val:
            return None
        m = re.match(r'^ExtResource\("([^"]+)"\)$', val.strip())
        if not m:
            return None
        rp = tf.ext.get(m.group(1), "")
        if not rp.startswith("res://"):
            return None
        p = (self.recovered_root / rp[len("res://") :]).resolve()
        return self.by_path.get(p)

    def resolve_sub(self, tf: TresFile, val: str | None) -> dict[str, str] | None:
        if not val:
            return None
        m = re.match(r'^SubResource\("([^"]+)"\)$', val.strip())
        if not m:
            return None
        return tf.sub.get(m.group(1))

    def _template_int(self, sub: dict[str, str] | None, default: int = 1) -> int:
        if sub is None:
            return default
        raw = sub.get("value")
        if raw is None:
            return default
        try:
            return int(raw.strip())
        except ValueError:
            return default

    def _format_modifier_label(self, mod_id: str, value: int, stackable: bool) -> str:
        # Make signed stat modifiers unambiguous in English
        if mod_id == "DAMAGE_UP":
            return f"+{value} Damage"
        if mod_id == "DAMAGE_DOWN_THIS_TURN":
            return f"-{value} Damage this turn"
        if mod_id == "HEALTH_UP":
            return f"+{value} Max Health"
        if mod_id == "HEALTH_DOWN":
            return f"-{value} Max Health"
        if mod_id == "SPEED_UP":
            return f"+{value} Speed"
        if mod_id == "SPEED_DOWN":
            return f"-{value} Speed"
        name = self.modifiers.get(mod_id, (mod_id.replace("_", " ").title(), stackable, ""))[0]
        if stackable:
            return f"{value} {name}"
        return name

    def expand_description(self, tf: TresFile, raw_text: str | None = None) -> str:
        text = _unquote(tf.props.get("description")) if raw_text is None else raw_text
        if not text:
            return ""

        # Check Bulldoze trait on GameSkill
        if tf.props.get("can_path_through_obstacles", "").strip().lower() == "true":
            if "{BULLDOZE}" not in text and "Bulldoze" not in text:
                text = f"Bulldoze (move through and destroy obstacles). {text}"

        # Expand {REFRESH_PHRASE} first (contains {MOVE})
        text = text.replace("{REFRESH_PHRASE}", "This unit can Move again.")

        # Damage templates
        for idx in (1, 2):
            tok = f"DAMAGE{idx}"
            sub = self.resolve_sub(tf, tf.props.get(f"damage_template_{idx}"))
            if sub is not None:
                val = self._template_int(sub, 1)
                piercing = sub.get("is_piercing", "false").strip().lower() == "true"
                rep = f"{val} piercing damage" if piercing else f"{val} damage"
                text = text.replace(f"{{{tok}}}", rep)
                text = text.replace(f"{{{tok}_RAW}}", str(val))
                text = text.replace(f"{{{tok}_HINT}}", "")

        # Health templates
        for idx in (1, 2):
            tok = f"HEALTH{idx}"
            sub = self.resolve_sub(tf, tf.props.get(f"health_template_{idx}"))
            if sub is not None:
                val = self._template_int(sub, 1)
                text = text.replace(f"{{{tok}}}", f"{val} Health")
                text = text.replace(f"{{{tok}_RAW}}", str(val))
                text = text.replace(f"{{{tok}_HINT}}", "")

        # Modifier templates
        for idx in (1, 2):
            tok = f"MODIFIER{idx}"
            sub = self.resolve_sub(tf, tf.props.get(f"modifier_template_{idx}"))
            if sub is not None:
                val = self._template_int(sub, 1)
                mod_tf = self.resolve_ext(tf, sub.get("modifier_data"))
                if mod_tf is not None:
                    mod_id = _unquote(mod_tf.props.get("id"))
                    _, stackable, _ = self.modifiers.get(mod_id, (mod_id, False, ""))
                    rep = self._format_modifier_label(mod_id, val, stackable)
                else:
                    rep = f"{val} Modifier"
                text = text.replace(f"{{{tok}}}", rep)
                text = text.replace(f"{{{tok}_RAW}}", str(val))
                text = text.replace(f"{{{tok}_HINT}}", "")

        # Resource templates (e.g., EXP, Obstacles, Bombs, etc.)
        for idx in (1, 2):
            tok = f"RESOURCE{idx}"
            sub = self.resolve_sub(tf, tf.props.get(f"resource_template_{idx}"))
            if sub is not None:
                val = self._template_int(sub, 1)
                res_tf = self.resolve_ext(tf, sub.get("resource"))
                if res_tf is not None:
                    r_name = _unquote(res_tf.props.get("name"))
                    r_plural = _unquote(res_tf.props.get("name_plural"))
                    label = r_name if val == 1 or not r_plural else r_plural
                    rep = f"{val} {label}"
                else:
                    rep = str(val)
                text = text.replace(f"{{{tok}}}", rep)
                text = text.replace(f"{{{tok}_RAW}}", str(val))
                text = text.replace(f"{{{tok}_HINT}}", "")

        # Spell / Skill / Upgrade references
        for idx in (1, 2, 3):
            ref_tf = self.resolve_ext(tf, tf.props.get(f"spell_{idx}"))
            if ref_tf is not None:
                rname = _unquote(ref_tf.props.get("name")) or _unquote(ref_tf.props.get("id"))
                text = text.replace(f"{{SPELL{idx}}}", f"{rname} Scroll")
                text = text.replace(f"{{SPELL{idx}_HINT}}", "")

        ref_skill = self.resolve_ext(tf, tf.props.get("referenced_skill_1"))
        if ref_skill is not None:
            sname = _unquote(ref_skill.props.get("name")) or _unquote(ref_skill.props.get("id"))
            text = text.replace("{SKILL1}", sname)
            text = text.replace("{SKILL1_HINT}", "")

        ref_upg = self.resolve_ext(tf, tf.props.get("referenced_upgrade_1"))
        if ref_upg is not None:
            uname = _unquote(ref_upg.props.get("name")) or _unquote(ref_upg.props.get("id"))
            text = text.replace("{UPGRADE1}", uname)
            text = text.replace("{UPGRADE1_HINT}", "")

        # Numbered keyword/resource tokens like {ASTRALS[2+]}, {CHAMPION[1]}, {HEALTH[+1]}, {OBSTACLE[1]}
        plural_map: dict[str, str] = {}
        singular_map: dict[str, str] = {}
        for kid, (sing, plur) in self.keywords.items():
            singular_map[kid] = sing
            plural_map[kid + "S"] = plur
            # Special plural tokens
            if kid == "SUMMON_MOVE":
                plural_map["SUMMON_MOVES"] = plur
            if kid == "ACTIVE":
                plural_map["ACTIVES"] = plur
        # Add entity/unit/modifier special tokens
        singular_map.update(
            {
                "BOMB": "Bomb",
                "THE_SOUL": "The Host",
                "GOBLIN_JOB": "Goblin",
                "EARTH_MINION_JOB": "Earth Wisp",
                "SLIME": "Slime",
                "POISON": "Poison",
                "PROTECT": "Protect",
                "REBIRTH": "Rebirth",
                "MARK": "Mark",
                "REVENGE": "Revenge",
                "HASTE": "Haste",
                "FATIGUE": "Fatigue",
                "CURSE": "Curse",
                "CONFUSE": "Confuse",
            }
        )
        plural_map.update(
            {
                "BOMBS": "Bombs",
                "SLIMES": "Slimes",
            }
        )
        # Always strip *_HINT preview tokens (empty outside active battle targeting)
        text = re.sub(r"\{[A-Z0-9_]+_HINT\}", "", text)

        all_named = {**self.names_by_id, **singular_map, **plural_map, **self.levels}

        def _repl_numbered(m: re.Match[str]) -> str:
            key, num = m.group(1), m.group(2)
            label = all_named.get(key)
            if label is None:
                return m.group(0)
            return f"{num} {label}"

        text = re.sub(r"\{([A-Z0-9_]+)\[([^\]]+)\]\}", _repl_numbered, text)

        # Direct named tokens {ASTRAL}, {ASTRALS}, {LEVEL_3}, {BOMB}, etc.
        def _repl_simple(m: re.Match[str]) -> str:
            tok = m.group(1)
            if tok in all_named:
                return all_named[tok]
            if tok.endswith("_L") and tok[:-2] in all_named:
                s = all_named[tok[:-2]]
                return s[0].lower() + s[1:] if s else s
            # Pure numeric / operator formatting tokens like {+}, {-}, {+1}, {-1}, {1}, {2+}, {X}, {≤}
            if re.fullmatch(r"[+\-0-9X≤≥]+", tok):
                return tok
            return m.group(0)

        text = re.sub(r"\{([^}]+)\}", _repl_simple, text)

        # Strip Godot BBCode tags
        text = text.replace("[br]", " ")
        text = re.sub(r"\[/?(?:code|b|i|u|center|color(?:=[^\]]+)?|shake[^\]]*|zwj)\]", "", text)
        # Clean whitespace
        text = re.sub(r"[ \t]*\n[ \t]*", " ", text)
        text = re.sub(r"\s{2,}", " ", text).strip()
        return text


# ---------------------------------------------------------------------------
# Rule card builders (exact ABI v6 ordering)
# ---------------------------------------------------------------------------

def parse_jobs_order(battle_rs: Path) -> list[tuple[str, str, str, int]]:
    text = battle_rs.read_text(encoding="utf-8")
    m = re.search(r"define_jobs!\s*\{(.*?)\n\}", text, re.S)
    assert m is not None, f"define_jobs! not found in {battle_rs}"
    body = m.group(1)

    def _block(lbl: str) -> str:
        bm = re.search(rf"{lbl}:\s*\[(.*?)\]", body, re.S)
        return bm.group(1) if bm else ""

    rows: list[tuple[str, str, str, int]] = []
    for var, jid in re.findall(r'(\w+)\s*=>\s*"([A-Z0-9_]+)"', _block("champions")):
        rows.append((var, jid, "champion", 255))
    for lbl, kind in (("enemies", "enemy"), ("spawned", "spawned")):
        for var, jid, ord_s in re.findall(
            r'(\w+)\s*=>\s*\("([A-Z0-9_]+)"\s*,\s*(u8::MAX|\d+)\)', _block(lbl)
        ):
            rows.append((var, jid, kind, 255 if ord_s == "u8::MAX" else int(ord_s)))
    for var, jid in re.findall(r'(\w+)\s*=>\s*"([A-Z0-9_]+)"', _block("minions")):
        rows.append((var, jid, "minion", 255))
    assert len(rows) == EXPECTED_COUNTS["job"], len(rows)
    return rows


def build_rule_cards() -> dict[str, list[dict[str, Any]]]:
    db = ContentDB(REPO_ROOT / ".local/recovered")
    camp = json.loads(CATALOG_PATH.read_text(encoding="utf-8"))
    upgrade_dump = {e["id"]: e for e in json.loads(UPGRADE_DUMP_PATH.read_text(encoding="utf-8"))}

    champions_by_id = {c["id"]: c for c in camp["champions"]}
    champ_name = {
        c["id"]: db.names_by_id.get(c["id"], c["id"].replace("_JOB", "").title())
        for c in camp["champions"]
    }

    # --- 1. JOBS (codes 1..47) ---
    job_cards: list[dict[str, Any]] = []
    for idx, (variant, jid, kind, attack_order) in enumerate(parse_jobs_order(BATTLE_RS_PATH)):
        code = idx + 1
        tf = db.by_id[jid]
        name = _unquote(tf.props.get("name")) or variant
        base_hp = tf.props.get("base_max_health", "").strip()
        job_desc = db.expand_description(tf)

        skill_tf = db.resolve_ext(tf, tf.props.get("skill_data"))
        skill_name = _unquote(skill_tf.props.get("name")) if skill_tf else ""
        skill_desc = db.expand_description(skill_tf) if skill_tf else ""

        passive_tf = db.resolve_ext(tf, tf.props.get("passive_data"))
        passive_name = _unquote(passive_tf.props.get("name")) if passive_tf else ""
        passive_desc = db.expand_description(passive_tf) if passive_tf else ""

        if kind == "champion":
            cmeta = champions_by_id[jid]
            role_str = ROLE_NAMES[int(cmeta["role"])]
            hp = int(cmeta["health"])
            sig_id = cmeta["signature"]
            sig_name = db.names_by_id.get(sig_id, sig_id)
            sig_desc = db.expand_description(db.by_id[sig_id]) if sig_id in db.by_id else ""
            leader_id = cmeta["leader"]
            leader_name = db.names_by_id.get(leader_id, leader_id)
            leader_desc = db.expand_description(db.by_id[leader_id]) if leader_id in db.by_id else ""
            starter_id = cmeta["starter"]
            starter_name = db.names_by_id.get(starter_id, starter_id)

            lines = [
                f"Unit: {name} | Category: Champion Hero (player party)",
                f"Role: {role_str} | Base Health: {hp}",
                f"Basic Move ({skill_name or 'Primary Skill'}): {skill_desc}",
                f"Signature Zodiac Move ({sig_name}): {sig_desc}",
                f"Leader Ability ({leader_name}): {leader_desc}",
                f"Starter Scroll: {starter_name}",
            ]
        elif kind in ("enemy", "spawned"):
            par = ASTRAL_PAR.get(variant, 3)
            cat = (
                "Spawned Enemy Astral (must kill to win)"
                if kind == "spawned"
                else "Enemy Astral (must kill to win)"
            )
            order_str = "no active attack (passive only)" if attack_order == 255 else f"attack priority {attack_order}"
            hp_str = f" | Base Health: {base_hp}" if base_hp else ""
            lines = [
                f"Unit: {name} | Category: {cat}",
                f"Par Turns: {par} | Turn Order: {order_str}{hp_str}",
            ]
            if job_desc:
                lines.append(f"Summary: {job_desc}")
            if skill_desc:
                lines.append(f"End-of-Turn Attack: {skill_desc}")
            if passive_desc:
                pname = f" ({passive_name})" if passive_name else ""
                lines.append(f"Passive{pname}: {passive_desc}")
        else:
            # Minion
            cat = (
                "Special Minion (player-synergy / explosive neutral)"
                if jid in ("THE_SOUL", "BOMB")
                else "Enemy Minion (passive obstacle/aura unit)"
            )
            hp_str = f" | Base Health: {base_hp}" if base_hp else ""
            lines = [f"Unit: {name} | Category: {cat}{hp_str}"]
            if job_desc:
                lines.append(f"Summary: {job_desc}")
            if passive_desc:
                pname = f" ({passive_name})" if passive_name else ""
                lines.append(f"Passive{pname}: {passive_desc}")

        card_text = "\n".join(lines)
        job_cards.append(
            {
                "code": code,
                "id": jid,
                "variant": variant,
                "name": name,
                "kind": kind,
                "text": card_text,
            }
        )

    # --- 2. SCROLLS (codes 1..84) ---
    spell_owners: dict[str, list[str]] = {}
    for c in camp["champions"]:
        cname = champ_name[c["id"]]
        owned_ids = set(c.get("pool", []))
        if c.get("starter"):
            owned_ids.add(c["starter"])
        for uid in c.get("upgrades", []):
            pmeta = camp["passives"].get(uid, {})
            for sid in pmeta.get("add", []):
                owned_ids.add(sid)
        for sid in owned_ids:
            spell_owners.setdefault(sid, []).append(cname)
    common_spells = {entry[0] for entry in camp.get("common", [])}

    scroll_cards: list[dict[str, Any]] = []
    for idx, sp in enumerate(camp["spells"]):
        code = idx + 1
        sid = sp["id"]
        tf = db.by_id[sid]
        name = _unquote(tf.props.get("name")) or sid
        power = int(sp["power"])
        once = bool(sp.get("once", False))
        desc = db.expand_description(tf)
        owners = sorted(set(spell_owners.get(sid, [])))
        if sid in common_spells or not owners:
            pool_str = "Common (available to any party)"
        else:
            pool_str = ", ".join(owners)
        once_str = " | Single-use special scroll" if once else ""
        card_text = "\n".join(
            [
                f"Scroll: {name} | Power Level: {power}{once_str}",
                f"Champion Pool: {pool_str}",
                f"Effect: {desc}",
            ]
        )
        scroll_cards.append(
            {
                "code": code,
                "id": sid,
                "name": name,
                "power": power,
                "owners": owners,
                "text": card_text,
            }
        )

    # --- 3. SUMMONS (codes 1..78) ---
    sig_owner = {c["signature"]: champ_name[c["id"]] for c in camp["champions"]}
    summon_cards: list[dict[str, Any]] = []
    for idx, sm in enumerate(camp["summons"]):
        code = idx + 1
        sid = sm["id"]
        tf = db.by_id[sid]
        name = _unquote(tf.props.get("name")) or sid
        unit_id = sm["unit"]
        unit_name = db.names_by_id.get(unit_id, unit_id.replace("SUMMON_", "").title())
        role_str = ROLE_SHORT.get(int(sm["role"]), "Any")
        sig = sig_owner.get(sid)
        desc = db.expand_description(tf)

        sig_line = (
            f"Signature Affinity: {sig}'s signature Zodiac move"
            if sig
            else "Signature Affinity: Draftable role Zodiac move"
        )
        card_text = "\n".join(
            [
                f"Zodiac Summon Move: {name} | Zodiac Spirit: {unit_name} | Role: {role_str}",
                sig_line,
                f"Effect (once per battle): {desc}",
            ]
        )
        summon_cards.append(
            {
                "code": code,
                "id": sid,
                "name": name,
                "unit": unit_id,
                "role": int(sm["role"]),
                "signature_champion": sig,
                "text": card_text,
            }
        )

    # --- 4. UPGRADES / PASSIVES (codes 1..228, sorted key order) ---
    leader_owner = {c["leader"]: c["id"] for c in camp["champions"]}
    upgrade_owner_map: dict[str, str] = {}
    for c in camp["champions"]:
        for uid in c.get("upgrades", []):
            upgrade_owner_map[uid] = c["id"]

    passive_keys = sorted(camp["passives"].keys())
    assert len(passive_keys) == EXPECTED_COUNTS["upgrade"], len(passive_keys)

    upgrade_cards: list[dict[str, Any]] = []
    for idx, pid in enumerate(passive_keys):
        code = idx + 1
        cat_meta = camp["passives"][pid]
        dump_meta = upgrade_dump.get(pid)
        tf = db.by_id[pid]
        name = _unquote(tf.props.get("name")) or (dump_meta["name"] if dump_meta else pid)
        desc = db.expand_description(tf)

        if pid in leader_owner:
            kind = "leader"
            owner_id = leader_owner[pid]
            pair_id = cat_meta.get("pair")
        elif dump_meta is not None:
            kind = str(dump_meta.get("kind") or ("pair" if cat_meta.get("pair") else "solo"))
            owner_id = dump_meta.get("owner") or upgrade_owner_map.get(pid)
            pair_id = dump_meta.get("pair_champion_job") or cat_meta.get("pair")
        else:
            pair_id = cat_meta.get("pair")
            kind = "pair" if pair_id else "solo"
            owner_id = upgrade_owner_map.get(pid)

        owner_str = champ_name.get(owner_id, owner_id or "Unknown")
        pair_str = champ_name.get(pair_id, pair_id) if pair_id else None
        level_min = int(
            dump_meta.get("level_min", cat_meta.get("min", 0))
            if dump_meta
            else cat_meta.get("min", 0)
        )
        level_max = int(
            dump_meta.get("level_max", cat_meta.get("max", 0))
            if dump_meta
            else cat_meta.get("max", 0)
        )

        # Include pool changes (adds/removes scrolls) and skill/passive replacements
        extras: list[str] = []
        adds = cat_meta.get("add", [])
        removes = cat_meta.get("remove", [])
        if adds:
            add_names = [db.names_by_id.get(s, s) for s in adds]
            verb = "Adds and immediately grants" if cat_meta.get("grant") else "Adds to scroll pool"
            extras.append(f"{verb}: {', '.join(add_names)}")
        if removes:
            rem_names = [db.names_by_id.get(s, s) for s in removes]
            extras.append(f"Removes from scroll pool: {', '.join(rem_names)}")
        if dump_meta and dump_meta.get("skill_replacement"):
            extras.append("Replaces champion's primary move.")

        kind_desc = {
            "leader": f"Leader Passive for {owner_str}",
            "pair": f"Pair Synergy Upgrade ({owner_str} + {pair_str})",
            "solo": f"Champion Upgrade for {owner_str}",
        }.get(kind, f"{kind} Upgrade for {owner_str}")

        lvl_parts = []
        if level_min > 0:
            lvl_parts.append(f"Min Level: {level_min}")
        if level_max > 0:
            lvl_parts.append(f"Max Level: {level_max}")
        lvl_str = (" | " + " | ".join(lvl_parts)) if lvl_parts else ""

        lines = [
            f"Upgrade: {name} | {kind_desc}{lvl_str}",
            f"Effect: {desc}",
        ]
        if extras:
            lines.append("Pool/Skill Modifiers: " + "; ".join(extras))

        card_text = "\n".join(lines)
        upgrade_cards.append(
            {
                "code": code,
                "id": pid,
                "name": name,
                "kind": kind,
                "owner": owner_id,
                "pair_champion_job": pair_id,
                "level_min": level_min,
                "level_max": level_max,
                "text": card_text,
            }
        )

    cards = {
        "job": job_cards,
        "scroll": scroll_cards,
        "summon": summon_cards,
        "upgrade": upgrade_cards,
    }

    # Strict validation: exact counts, sequential codes 1..N, zero leftover placeholders/BBCode
    leftover_errors: list[str] = []
    for family, rows in cards.items():
        assert len(rows) == EXPECTED_COUNTS[family], (family, len(rows))
        for i, row in enumerate(rows, start=1):
            assert row["code"] == i, (family, i, row["code"])
            txt = row["text"]
            if not txt.strip():
                leftover_errors.append(f"{family}[{i}] {row['id']}: empty text")
            bad_braces = re.findall(r"\{[^}]+\}", txt)
            bad_bb = re.findall(r"\[/?(?:code|br|b|i|color|zwj)[^\]]*\]", txt)
            if bad_braces or bad_bb:
                leftover_errors.append(
                    f"{family}[{i}] {row['id']}: braces={bad_braces} bb={bad_bb} | {txt!r}"
                )
    if leftover_errors:
        sample = "\n  ".join(leftover_errors[:15])
        raise ValueError(
            f"Found {len(leftover_errors)} unexpanded placeholders/markup:\n  {sample}"
        )

    return cards


# ---------------------------------------------------------------------------
# SGLang Qwen4 server lifecycle & embedding extraction
# ---------------------------------------------------------------------------

_NO_PROXY_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def _http_json(url: str, path: str, payload: dict[str, Any] | None = None, timeout: float = 120.0) -> dict[str, Any]:
    full = f"{url}{path}"
    if payload is None:
        req = urllib.request.Request(full, method="GET")
    else:
        body = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(
            full, data=body, headers={"Content-Type": "application/json"}, method="POST"
        )
    with _NO_PROXY_OPENER.open(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _wait_server_ready(url: str, proc: subprocess.Popen[bytes], timeout_s: float = 1200.0) -> dict[str, Any]:
    deadline = time.monotonic() + timeout_s
    last_err = ""
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            raise RuntimeError(f"SGLang server exited prematurely with code {proc.returncode}")
        try:
            info = _http_json(url, "/server_info", timeout=5.0)
            return info
        except Exception as e:
            last_err = str(e)
            time.sleep(2.0)
    raise TimeoutError(f"Timed out waiting for SGLang server at {url}: {last_err}")


def _terminate_process_group(proc: subprocess.Popen[bytes], grace_s: float = 15.0) -> None:
    if proc.poll() is not None:
        return
    try:
        pgid = os.getpgid(proc.pid)
    except ProcessLookupError:
        return
    print(f"[shutdown] Sending SIGTERM to process group {pgid}...", flush=True)
    try:
        os.killpg(pgid, signal.SIGTERM)
    except ProcessLookupError:
        return
    deadline = time.monotonic() + grace_s
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            print("[shutdown] SGLang server exited cleanly.", flush=True)
            return
        time.sleep(0.5)
    print(f"[shutdown] Escalating to SIGKILL for process group {pgid}...", flush=True)
    try:
        os.killpg(pgid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    try:
        proc.wait(timeout=10.0)
    except subprocess.TimeoutExpired:
        pass


def extract_qwen4_embeddings(
    cards: dict[str, list[dict[str, Any]]],
    *,
    model_path: Path,
    serve_script: Path,
    captures_dir: Path,
    gpu_id: int,
    port: int,
    layers: tuple[int, ...],
    concurrency: int,
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray], dict[str, Any]]:
    """Start Qwen4 SGLang on GPU ``gpu_id``, extract all 437 hidden states, and guarantee shutdown."""
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(
        str(model_path), trust_remote_code=True, local_files_only=True
    )

    captures_dir.mkdir(parents=True, exist_ok=True)
    for old in captures_dir.glob("*.npy"):
        old.unlink()
    for old in captures_dir.glob(".*.tmp.npy"):
        old.unlink()

    # Build tokenized prompts for all 437 items
    prefix_text = (
        "Tactical roguelike game rule card for AttackAstra Legend 12. "
        "Encode the unit, scroll, zodiac summon, or passive upgrade mechanics:\n"
    )
    suffix_text = "\nCore tactical role and synergy:"

    prefix_ids = tokenizer.encode(prefix_text, add_special_tokens=True)
    suffix_ids = tokenizer.encode(suffix_text, add_special_tokens=False)

    work_items: list[tuple[str, int, str, list[int], int, int]] = []
    for family in ("job", "scroll", "summon", "upgrade"):
        for row in cards[family]:
            key = f"{family}_{row['code']:03d}"
            body_ids = tokenizer.encode(row["text"], add_special_tokens=False)
            input_ids = prefix_ids + body_ids + suffix_ids
            start_rel = len(prefix_ids)
            end_rel = len(prefix_ids) + len(body_ids)
            work_items.append((family, row["code"], key, input_ids, start_rel, end_rel))

    print(
        f"[qwen4] Prepared {len(work_items)} prompts "
        f"(token len min={min(len(x[3]) for x in work_items)}, "
        f"max={max(len(x[3]) for x in work_items)}).",
        flush=True,
    )

    log_path = captures_dir.parent / "sglang-server.log"
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
    env["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    env["PORT"] = str(port)
    env["QWEN4_MODEL_PATH"] = str(model_path)
    env["ATTACKASTRA_QWEN4_OUT"] = str(captures_dir)
    env["ATTACKASTRA_QWEN4_LAYERS"] = ",".join(str(x) for x in layers)

    url = f"http://127.0.0.1:{port}"
    log_fh = log_path.open("wb")
    proc: subprocess.Popen[bytes] | None = None
    t0 = time.monotonic()

    try:
        print(
            f"[qwen4] Launching SGLang Qwen4-35B-A3B-FP8 on GPU {gpu_id} port {port} "
            f"(log: {log_path})...",
            flush=True,
        )
        proc = subprocess.Popen(
            ["bash", str(serve_script)],
            env=env,
            stdout=log_fh,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        server_info = _wait_server_ready(url, proc, timeout_s=1200.0)
        t_ready = time.monotonic() - t0
        print(
            f"[qwen4] Server ready in {t_ready:.1f}s "
            f"(tp_size={server_info.get('tp_size')}, "
            f"disable_radix_cache={server_info.get('disable_radix_cache')}).",
            flush=True,
        )
        assert server_info.get("tp_size") == 1, server_info
        assert server_info.get("disable_radix_cache"), server_info

        def _send_one(item: tuple[str, int, str, list[int], int, int]) -> str:
            _family, _code, key, input_ids, start_rel, end_rel = item
            rid = f"emb:{key}:{start_rel}:{end_rel}"
            _http_json(
                url,
                "/generate",
                {
                    "input_ids": input_ids,
                    "rid": rid,
                    "sampling_params": {
                        "temperature": 0.0,
                        "top_k": 1,
                        "max_new_tokens": 1,
                    },
                },
                timeout=120.0,
            )
            dst = captures_dir / f"{key}.npy"
            if not dst.is_file():
                raise RuntimeError(f"Capture file missing after /generate for {rid}")
            return key

        t_ext0 = time.monotonic()
        done = 0
        with ThreadPoolExecutor(max_workers=concurrency) as pool:
            futs = [pool.submit(_send_one, item) for item in work_items]
            for fut in as_completed(futs):
                fut.result()
                done += 1
                if done % 100 == 0 or done == len(work_items):
                    print(
                        f"[qwen4] Extracted {done}/{len(work_items)} "
                        f"({time.monotonic() - t_ext0:.1f}s)",
                        flush=True,
                    )

        # Load captured vectors: each file has shape (2, len(layers), hidden_dim)
        # [0] = mean-pooled over entity card span, [1] = last token
        mean_raw: dict[str, np.ndarray] = {}
        last_raw: dict[str, np.ndarray] = {}
        for family in ("job", "scroll", "summon", "upgrade"):
            n = EXPECTED_COUNTS[family]
            m_list: list[np.ndarray] = []
            l_list: list[np.ndarray] = []
            for code in range(1, n + 1):
                arr = np.load(captures_dir / f"{family}_{code:03d}.npy", allow_pickle=False)
                assert arr.ndim == 3 and arr.shape[0] == 2 and arr.shape[1] == len(layers), arr.shape
                assert np.isfinite(arr).all(), (family, code)
                m_list.append(arr[0])  # (L, D)
                l_list.append(arr[1])  # (L, D)
            mean_raw[family] = np.stack(m_list, axis=0)  # (N, L, D)
            last_raw[family] = np.stack(l_list, axis=0)  # (N, L, D)

        meta = {
            "model_path": str(model_path),
            "model_name": model_path.name,
            "layers": list(layers),
            "raw_hidden_dim": int(mean_raw["job"].shape[-1]),
            "startup_seconds": round(t_ready, 2),
            "extract_seconds": round(time.monotonic() - t_ext0, 2),
            "sglang_attention_backend": server_info.get("attention_backend"),
            "sglang_quantization": server_info.get("quantization"),
        }
        return mean_raw, last_raw, meta

    finally:
        if proc is not None:
            _terminate_process_group(proc)
        log_fh.close()


# ---------------------------------------------------------------------------
# Normalization, deterministic PCA, and semantic nearest-neighbor audit
# ---------------------------------------------------------------------------

def _l2_normalize(x: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    norms = np.linalg.norm(x, axis=-1, keepdims=True)
    return x / np.maximum(norms, eps)


def combine_layers(raw_nl_d: np.ndarray) -> np.ndarray:
    """L2-normalize each layer independently, concatenate, and L2-normalize per entity."""
    # raw_nl_d: (N, L, D)
    normed = _l2_normalize(raw_nl_d.astype(np.float64))
    n, l, d = normed.shape
    concat = normed.reshape(n, l * d)
    return _l2_normalize(concat)


def pca_compress_table(
    vecs: np.ndarray,
    out_dim: int,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Deterministic SVD/PCA compression -> zero-padded (N+1, out_dim) float32 table."""
    n, d = vecs.shape
    assert out_dim < n, f"out_dim={out_dim} must be < n={n}"
    mean = vecs.mean(axis=0, keepdims=True)
    centered = vecs - mean
    # Economy SVD: centered = U @ diag(S) @ Vt
    u, s, _vt = np.linalg.svd(centered, full_matrices=False)
    var = s**2
    total_var = float(var.sum())
    explained = float(var[:out_dim].sum() / total_var) if total_var > 0 else 0.0

    # Canonical deterministic sign convention: largest-magnitude entry in each column positive
    u_k = u[:, :out_dim].copy()
    for col in range(out_dim):
        imax = int(np.argmax(np.abs(u_k[:, col])))
        if u_k[imax, col] < 0:
            u_k[:, col] *= -1.0

    projected = u_k * s[:out_dim]  # (N, out_dim)
    # Unit L2-normalize every non-zero entity row for clean conditioning & dot-product cosine sim
    unit_rows = _l2_normalize(projected).astype(np.float32)

    table = np.zeros((n + 1, out_dim), dtype=np.float32)
    table[1:, :] = unit_rows
    assert np.isfinite(table).all()
    assert np.all(table[0] == 0.0)

    stats = {
        "entities": n,
        "raw_dim": d,
        "pca_dim": out_dim,
        "explained_variance_ratio": round(explained, 6),
        "top5_singular_values": [round(float(x), 4) for x in s[:5]],
        "row_l2_min": round(float(np.linalg.norm(table[1:], axis=1).min()), 6),
        "row_l2_max": round(float(np.linalg.norm(table[1:], axis=1).max()), 6),
        "element_rms": round(float(np.sqrt(np.mean(table[1:] ** 2))), 6),
    }
    return table, stats


def top_neighbors(
    table: np.ndarray,
    rows: list[dict[str, Any]],
    query_id: str,
    k: int = 3,
) -> list[tuple[str, str, float]]:
    code_by_id = {r["id"]: r["code"] for r in rows}
    row_by_code = {r["code"]: r for r in rows}
    qcode = code_by_id[query_id]
    qvec = table[qcode]
    sims = table[1:] @ qvec  # codes 1..N
    order = np.argsort(-sims)
    out: list[tuple[str, str, float]] = []
    for idx in order:
        code = int(idx) + 1
        if code == qcode:
            continue
        r = row_by_code[code]
        out.append((r["id"], r["name"], float(sims[idx])))
        if len(out) >= k:
            break
    return out


def print_sanity_check(
    label: str,
    tables: dict[str, np.ndarray],
    cards: dict[str, list[dict[str, Any]]],
) -> dict[str, list[dict[str, Any]]]:
    queries = [
        ("scroll", "SPELL_LIGHTNING_BOLT"),
        ("scroll", "SPELL_REGENERATE"),
        ("scroll", "SPELL_MIASMA"),
        ("upgrade", "CHAIN_LIGHTNING"),
        ("upgrade", "VAMPIRISM"),
        ("job", "SORCERER_JOB"),
        ("job", "ANGEL_JOB"),
        ("job", "FIRE_MINION_JOB"),
        ("summon", "SKILL_HEAVENS_SPEAR"),
    ]
    print(f"\n=== Semantic Nearest-Neighbor Sanity Check ({label}) ===")
    report: dict[str, list[dict[str, Any]]] = {}
    for family, qid in queries:
        nbrs = top_neighbors(tables[family], cards[family], qid, k=3)
        report[f"{family}:{qid}"] = [
            {"id": nid, "name": nname, "cosine": round(sim, 4)} for nid, nname, sim in nbrs
        ]
        nbr_str = ", ".join(f"{nname} ({nid}, {sim:.3f})" for nid, nname, sim in nbrs)
        print(f"  {family:7s} {qid:22s} -> {nbr_str}")
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cards-out", type=Path, default=DEFAULT_CARDS_PATH)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT_PATH)
    parser.add_argument("--cards-only", action="store_true", help="Only build and audit rule cards.")
    parser.add_argument(
        "--from-captures",
        action="store_true",
        help="Skip server launch and rebuild .npz from existing captures dir.",
    )
    parser.add_argument("--model-path", type=Path, default=DEFAULT_MODEL_PATH)
    parser.add_argument("--serve-script", type=Path, default=DEFAULT_SERVE_SCRIPT)
    parser.add_argument("--captures-dir", type=Path, default=DEFAULT_CAPTURES_DIR)
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--port", type=int, default=30011)
    parser.add_argument("--layers", type=str, default="20,30")
    parser.add_argument("--concurrency", type=int, default=16)
    parser.add_argument(
        "--pooling",
        choices=("mean", "last", "blend"),
        default="mean",
        help="Pooling strategy over captured prefill states (default: mean over entity card span).",
    )
    args = parser.parse_args()

    cards = build_rule_cards()
    cards_json = json.dumps(cards, indent=2, ensure_ascii=False) + "\n"
    args.cards_out.parent.mkdir(parents=True, exist_ok=True)
    args.cards_out.write_text(cards_json, encoding="utf-8")
    cards_sha256 = hashlib.sha256(cards_json.encode("utf-8")).hexdigest()

    counts = {k: len(v) for k, v in cards.items()}
    print(f"[cards] Wrote {sum(counts.values())} rule cards to {args.cards_out} (sha256={cards_sha256[:16]}...)")
    print(f"[cards] Coverage: {counts}")

    if args.cards_only:
        for fam in ("job", "scroll", "summon", "upgrade"):
            print(f"\n--- Sample {fam} ---")
            for idx in (0, min(12, len(cards[fam]) - 1), len(cards[fam]) - 1):
                r = cards[fam][idx]
                print(f"[{r['code']}] {r['id']}:\n{r['text']}\n")
        return 0

    layers = tuple(int(x) for x in args.layers.split(","))
    if args.from_captures:
        mean_raw = {}
        last_raw = {}
        for family in ("job", "scroll", "summon", "upgrade"):
            n = EXPECTED_COUNTS[family]
            ms, ls = [], []
            for code in range(1, n + 1):
                arr = np.load(args.captures_dir / f"{family}_{code:03d}.npy", allow_pickle=False)
                ms.append(arr[0])
                ls.append(arr[1])
            mean_raw[family] = np.stack(ms, axis=0)
            last_raw[family] = np.stack(ls, axis=0)
        extract_meta: dict[str, Any] = {
            "model_path": str(args.model_path),
            "model_name": args.model_path.name,
            "layers": list(layers),
            "raw_hidden_dim": int(mean_raw["job"].shape[-1]),
            "reused_captures": True,
        }
    else:
        mean_raw, last_raw, extract_meta = extract_qwen4_embeddings(
            cards,
            model_path=args.model_path,
            serve_script=args.serve_script,
            captures_dir=args.captures_dir,
            gpu_id=args.gpu,
            port=args.port,
            layers=layers,
            concurrency=args.concurrency,
        )

    # Compare pooling modes on sanity checks so we can audit quality transparently
    def _build_tables(mode: str) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
        tables: dict[str, np.ndarray] = {}
        pca_stats: dict[str, Any] = {}
        for family in ("job", "scroll", "summon", "upgrade"):
            m_vec = combine_layers(mean_raw[family])
            l_vec = combine_layers(last_raw[family])
            if mode == "mean":
                vecs = m_vec
            elif mode == "last":
                vecs = l_vec
            else:
                vecs = _l2_normalize(np.concatenate([m_vec, l_vec], axis=1))
            table, st = pca_compress_table(vecs, TARGET_DIMS[family])
            tables[family] = table
            pca_stats[family] = st
        return tables, pca_stats

    tables, pca_stats = _build_tables(args.pooling)
    nn_report = print_sanity_check(args.pooling, tables, cards)

    # Also print mean-only vs last-only comparison for auditability
    if args.pooling == "blend":
        for alt in ("mean", "last"):
            alt_tables, _ = _build_tables(alt)
            print_sanity_check(alt, alt_tables, cards)

    metadata = {
        "schema": "attackastra-qwen4-entity-text-priors-v1",
        "abi_version": "v6",
        "pooling": args.pooling,
        "normalization": "per-layer L2 -> concat -> entity L2 -> per-vocab SVD/PCA -> unit L2 per non-zero row (row 0 = zeros)",
        "rule_cards_path": str(args.cards_out.relative_to(REPO_ROOT)),
        "rule_cards_sha256": cards_sha256,
        "counts": counts,
        "shapes": {f"{k}_text": list(tables[k].shape) for k in ("job", "scroll", "summon", "upgrade")},
        "ordering_contract": {
            "job_text": "row 0 = padding; rows 1..47 = src/legend/battle.rs define_jobs! discriminant + 1",
            "scroll_text": "row 0 = padding; rows 1..84 = data/legend-camp-catalog.json spells order + 1",
            "summon_text": "row 0 = padding; rows 1..78 = data/legend-camp-catalog.json summons order + 1",
            "upgrade_text": "row 0 = padding; rows 1..228 = sorted(data/legend-camp-catalog.json passives.keys()) + 1",
        },
        "extraction": extract_meta,
        "pca": pca_stats,
        "nearest_neighbor_audit": nn_report,
    }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        args.output,
        job_text=tables["job"],
        scroll_text=tables["scroll"],
        summon_text=tables["summon"],
        upgrade_text=tables["upgrade"],
        metadata=np.array(json.dumps(metadata, ensure_ascii=False)),
    )

    size_kb = args.output.stat().st_size / 1024.0
    print(f"\n[save] Wrote {args.output} ({size_kb:.1f} KiB)")
    for k in ("job", "scroll", "summon", "upgrade"):
        st = pca_stats[k]
        print(
            f"  {k}_text: shape={tuple(tables[k].shape)} "
            f"explained_var={st['explained_variance_ratio']:.4f} "
            f"l2=[{st['row_l2_min']:.4f}, {st['row_l2_max']:.4f}] rms={st['element_rms']:.4f}"
        )

    # Verify compatibility with python/entity_priors.py::load_optional_text_priors
    sys.path.insert(0, str(REPO_ROOT / "python"))
    from entity_priors import build_entity_priors, load_optional_text_priors

    loaded = load_optional_text_priors(args.output)
    assert set(loaded.keys()) == {"job_text", "scroll_text", "summon_text", "upgrade_text"}
    priors = build_entity_priors(REPO_ROOT, text_prior_path=args.output)
    print(
        f"[verify] entity_priors.build_entity_priors succeeded: "
        f"job={priors.job_prior.shape}, scroll={priors.scroll_prior.shape}, "
        f"summon={priors.summon_prior.shape}, upgrade={priors.upgrade_prior.shape}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
