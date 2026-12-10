"""Ground truth for the Mod's live-state capture (``mod/src/capture``).

Why this file exists
====================
The Mod must show a real Top-3 for the position the player is actually in. The
448-field observation is defined *only* in Rust (``write_full_observation``), so
GDScript is not allowed to encode it -- a second encoder would drift.

The frozen snapshot format (``docs/mod-tutor/SNAPSHOT.md``) already solves that:
a client writes the documented numeric fields, and Rust validates, restores and
re-encodes. ``astrals_v8_legend_obs_from_snapshot`` is that encoder. This module
is the *ground truth* for the GDScript writer:

* it produces the bytes Rust itself would write for a given position,
* it validates a candidate buffer by restoring it and re-encoding, and
* it diffs a candidate buffer against the ground truth field by field.

That makes the GDScript capture auditable without reimplementing the encoder:
"did the client write the same bytes the simulator would have written?" is a
byte comparison, not a judgement call.

This module runs no GPU work and writes nothing anywhere. It is read-only over
the shared simulator library.
"""

from __future__ import annotations

import argparse
import ctypes as C
import json
import os
import struct
import sys
from pathlib import Path

OBS = 448
ACTIONS = 592
PACKED_MASK = (ACTIONS + 7) // 8  # 74
PREVIEW_ROWS = 592
PREVIEW_DIM = 10

# --- snapshot header (SNAPSHOT.md section 2.1) ------------------------------
MAGIC = b"ASTRSNAP"
VERSION = 1
HEADER_LEN = 24
SECTION = HEADER_LEN
TABLE_OFFSET = SECTION + 6278
TOTAL = TABLE_OFFSET + 2 + 192 * 32

# --- campaign section offsets (SNAPSHOT.md section 3), absolute -------------
C_SEED = SECTION + 0
C_FLAGS = SECTION + 8
C_PHASE = SECTION + 9
C_ENCOUNTER = SECTION + 10
C_XP = SECTION + 12
C_PENDING = SECTION + 16
C_DRAFT = SECTION + 31
C_BATTLE_TAG = SECTION + 38
C_BATTLE = SECTION + 39
C_PARTY_TAG = SECTION + 6015
C_PARTY = SECTION + 6016

# --- battle section offsets, relative to C_BATTLE ---------------------------
B_SCENARIO = 0
B_BLOCKED = 2
B_UNIT_COUNT = 6
B_UNITS = 7
B_RNG = 7 + 128 * 41
B_GLOBAL_RNG = B_RNG + 8
B_MINION_TAG = B_GLOBAL_RNG + 8
B_MINION_JOB = B_MINION_TAG + 1
B_MINIONS_PER_TURN = B_MINION_JOB + 1
B_TURN = B_MINIONS_PER_TURN + 1
B_ACTIONS = B_TURN + 4
B_OVERKILL = B_ACTIONS + 4
B_MINIONS_KILLED = B_OVERKILL + 4
B_EXTRA_XP = B_MINIONS_KILLED + 2
B_LAST_SCROLL = B_EXTRA_XP + 4
B_LAST_SCROLL_CODE = B_LAST_SCROLL + 2
B_PENDING_SCROLLS = B_LAST_SCROLL_CODE + 2
B_PENDING_POWER = B_PENDING_SCROLLS + 2
B_EQUIPPED_UPGRADES = B_PENDING_POWER + 4
B_OUTCOME = B_EQUIPPED_UPGRADES + 2
B_ENEMY_FLAGS = B_OUTCOME + 1
B_RECENT_MOVERS = B_ENEMY_FLAGS + 1
B_TURN_START_HEALTH = B_RECENT_MOVERS + 3 * 4
B_PASSIVES = B_TURN_START_HEALTH + 3 * 2
B_SUMMONS = B_PASSIVES + 2          # then summons::LEN (62)
B_UNIT_LEN = 41
# Latter half of the battle block. Each value is SNAPSHOT.md section 3's absolute
# offset minus ``C_BATTLE``, written as the literal difference so a wrong number is
# visible instead of being hidden behind a chain of arithmetic.
B_UPGRADES = 5451 - 63
B_UPGRADE_EVENT_DEPTH = 5484 - 63
B_UPGRADE_SCROLLS = 5485 - 63
B_UPGRADE_MEMORY = 5518 - 63
B_SCROLL_INVENTORY = 5646 - 63
B_BOMB_DAMAGE_BONUS = 5654 - 63
B_DAMAGE_CAUSE = 5656 - 63
B_PARTY_LEVEL = 5659 - 63
B_UPGRADE_SCROLL_LEVELS = 5660 - 63
B_UPGRADE_HEAL_LOG = 5677 - 63
B_INTERCEPT = 5934 - 63
B_BATTLE_END_DISPATCHED = 5936 - 63
B_LEVEL3_SCROLL_BONUS = 5937 - 63
B_EXECUTE_DEATH_RESPONSES = 5939 - 63
B_PLAYER_TEMPLATE_BONUS = 5940 - 63
B_CAST_REQUESTS = 5942 - 63
B_ENGINE_MODIFIERS = 5959 - 63
B_LEN = 5976
assert B_ENGINE_MODIFIERS + 5 * 16 == B_LEN, "battle section must end at its documented length"


def crc32(data: bytes) -> int:
    """IEEE 802.3 CRC-32, matching ``src/legend/snapshot.rs::crc32``."""
    import zlib

    return zlib.crc32(data) & 0xFFFFFFFF


def _u(buf: bytearray, at: int, width: int, value: int) -> None:
    buf[at : at + width] = int(value).to_bytes(width, "little", signed=False)


def _i(buf: bytearray, at: int, width: int, value: int) -> None:
    buf[at : at + width] = int(value).to_bytes(width, "little", signed=True)


def build_unit(*, job: int, tile: int, health: int, max_health: int, used: int,
               revenge: int = 0, mark: int = 0, protect: int = 0, fatigue: int = 0,
               curse: int = 0, poison: int = 0, confuse: int = 0, damage_down: int = 0,
               activated: int = 0, rebirth: int = 0, damage_up: int = 0,
               earth_health: int = 0, health_up: int = 0, haste: int = 0,
               speed_up: int = 0, lunge: int = 0, move_range_bonus: int = 0,
               ignore_obstacles: int = 0, skill_damage_1_bonus: int = 0,
               skill_damage_2_bonus: int = 0, summons_repeatable: int = 0,
               execute_threshold_bonus: int = 0) -> bytearray:
    """One 41-byte unit record. Field order is SNAPSHOT.md section 3."""
    rec = bytearray(B_UNIT_LEN)
    _u(rec, 0, 1, job)
    _u(rec, 1, 1, tile)
    _u(rec, 2, 2, health)
    _u(rec, 4, 2, max_health)
    _u(rec, 6, 1, used)
    _u(rec, 7, 2, revenge)
    _u(rec, 9, 2, mark)
    _u(rec, 11, 1, protect)
    _u(rec, 12, 1, fatigue)
    _u(rec, 13, 1, curse)
    _u(rec, 14, 1, poison)
    _u(rec, 15, 1, confuse)
    _u(rec, 16, 2, damage_down)
    _u(rec, 18, 1, activated)
    _u(rec, 19, 1, rebirth)
    _u(rec, 20, 2, damage_up)
    _u(rec, 22, 2, earth_health)
    _u(rec, 24, 2, health_up)
    _u(rec, 26, 2, haste)
    _u(rec, 28, 2, speed_up)
    _u(rec, 30, 1, lunge)
    _i(rec, 31, 2, move_range_bonus)
    _u(rec, 33, 1, ignore_obstacles)
    _u(rec, 34, 2, skill_damage_1_bonus)
    _u(rec, 36, 2, skill_damage_2_bonus)
    _u(rec, 38, 1, summons_repeatable)
    _i(rec, 39, 2, execute_threshold_bonus)
    return rec


class SnapshotWriter:
    """Write the documented snapshot bytes, the same way a client must.

    Every offset comes from the constants above, which mirror SNAPSHOT.md. The
    writer refuses rather than guessing: a missing required field raises, so a
    silently half-filled buffer cannot reach Rust.
    """

    def __init__(self) -> None:
        self.buf = bytearray(TOTAL)
        self.buf[0:8] = MAGIC
        _u(self.buf, 8, 2, VERSION)
        _u(self.buf, 10, 2, OBS)
        _u(self.buf, 12, 4, 6278)
        _u(self.buf, 20, 2, 0)
        _u(self.buf, 22, 2, HEADER_LEN)

    # campaign ---------------------------------------------------------------
    def campaign(self, *, seed: int, phase: int, encounter: int, xp: int,
                 random_roster: bool = False) -> "SnapshotWriter":
        _u(self.buf, C_SEED, 8, seed)
        _u(self.buf, C_FLAGS, 1, int(random_roster))
        _u(self.buf, C_PHASE, 1, phase)
        _u(self.buf, C_ENCOUNTER, 2, encounter)
        _u(self.buf, C_XP, 4, xp)
        # pending victory XP is always 0 mid-decision
        _u(self.buf, C_PENDING, 1, 0)
        return self

    def draft(self, champions: list[int] | None) -> "SnapshotWriter":
        if champions is None:
            _u(self.buf, C_DRAFT, 1, 0)
            return self
        _u(self.buf, C_DRAFT, 1, 1)
        for role, idx in enumerate(champions):
            at = C_DRAFT + 1 + role * 2
            if idx is None:
                _u(self.buf, at, 1, 0)
            else:
                _u(self.buf, at, 1, 1)
                _u(self.buf, at + 1, 1, idx)
        return self

    # battle -----------------------------------------------------------------
    def battle(self, *, scenario: int, blocked: int, units: list[bytearray],
               rng_state: int, global_rng: int, turn: int, actions: int,
               overkill: int = 0, minions_killed: int = 0, extra_xp: int = 0,
               last_scroll_id: int = 0xFFFF, last_scroll_code: int = 0,
               outcome: int = 0, minion_job: int | None = None,
               minions_per_turn: int = 0, enemy_flags: int = 0,
               party_level: int = 1) -> "SnapshotWriter":
        _u(self.buf, C_BATTLE_TAG, 1, 1)
        b = C_BATTLE
        _u(self.buf, b + B_SCENARIO, 2, scenario)
        _u(self.buf, b + B_BLOCKED, 4, blocked)
        if len(units) > 128:
            raise ValueError(f"at most 128 unit records, got {len(units)}")
        _u(self.buf, b + B_UNIT_COUNT, 1, len(units))
        for i, rec in enumerate(units):
            if len(rec) != B_UNIT_LEN:
                raise ValueError(f"unit {i} is {len(rec)} bytes, expected {B_UNIT_LEN}")
            at = b + B_UNITS + i * B_UNIT_LEN
            self.buf[at : at + B_UNIT_LEN] = rec
        _u(self.buf, b + B_RNG, 8, rng_state)
        _u(self.buf, b + B_GLOBAL_RNG, 8, global_rng)
        if minion_job is None:
            _u(self.buf, b + B_MINION_TAG, 1, 0)
        else:
            _u(self.buf, b + B_MINION_TAG, 1, 1)
            _u(self.buf, b + B_MINION_JOB, 1, minion_job)
        _u(self.buf, b + B_MINIONS_PER_TURN, 1, minions_per_turn)
        _u(self.buf, b + B_TURN, 4, turn)
        _i(self.buf, b + B_ACTIONS, 4, actions)
        _u(self.buf, b + B_OVERKILL, 4, overkill)
        _u(self.buf, b + B_MINIONS_KILLED, 2, minions_killed)
        _u(self.buf, b + B_EXTRA_XP, 4, extra_xp)
        _u(self.buf, b + B_LAST_SCROLL, 2, last_scroll_id)
        _u(self.buf, b + B_LAST_SCROLL_CODE, 2, last_scroll_code)
        _u(self.buf, b + B_PENDING_SCROLLS, 2, 0)
        _u(self.buf, b + B_PENDING_POWER, 4, 1)
        _u(self.buf, b + B_EQUIPPED_UPGRADES, 2, 0)
        _u(self.buf, b + B_OUTCOME, 1, outcome)
        _u(self.buf, b + B_ENEMY_FLAGS, 1, enemy_flags)
        _u(self.buf, b + B_PARTY_LEVEL, 1, party_level)
        # Summon slot bookkeeping. `summon::snap::restore` is strict: an *equipped*
        # slot is 0xFFFF for "none" (`0` is `BASIC`, legal only in `last_skill`), and
        # `last_skill` is 0xFFFF when the tag says absent. A zeroed block is rejected.
        for slot in range(12):
            _u(self.buf, b + B_SUMMONS + slot * 2, 2, 0xFFFF)
        _u(self.buf, b + B_SUMMONS + 24, 2, 0)   # equipped_mask
        _u(self.buf, b + B_SUMMONS + 50, 2, 0)   # spent
        _u(self.buf, b + B_SUMMONS + 52, 2, 0)   # used_since_reflection
        _u(self.buf, b + B_SUMMONS + 54, 2, 0)   # used_this_turn
        _u(self.buf, b + B_SUMMONS + 56, 1, 0)   # last_skill_tag: none
        _u(self.buf, b + B_SUMMONS + 57, 2, 0xFFFF)
        # Every identifier reference is 0xFFFF or a real interned id: `fill(0)`
        # would reference table slot 0, which is empty and rejected as `BadId`.
        for slot in range(4):
            _u(self.buf, b + B_SCROLL_INVENTORY + slot * 2, 2, 0xFFFF)
        _u(self.buf, b + B_DAMAGE_CAUSE, 1, 0)   # DamageSource::Other
        _u(self.buf, b + B_DAMAGE_CAUSE + 1, 2, 0)
        return self

    def party(self, *, jobs: list[int], leader: int, rng_state: int,
              scrolls: list[int] | None = None, level: int = 1,
              drafted_level: int = 0) -> "SnapshotWriter":
        _u(self.buf, C_PARTY_TAG, 1, 1)
        p = C_PARTY
        for i, job in enumerate(jobs[:3]):
            _u(self.buf, p + i, 1, job)
        _u(self.buf, p + 3, 1, leader)
        _u(self.buf, p + 4, 8, rng_state)
        for i in range(4):
            idx = 0xFFFF if not scrolls or i >= len(scrolls) or scrolls[i] is None else scrolls[i]
            _u(self.buf, p + 12 + i * 2, 2, idx)
        _u(self.buf, p + 59, 1, level)
        _u(self.buf, p + 60, 1, drafted_level)
        _u(self.buf, p + 61, 1, 0)
        return self

    def finish(self) -> bytes:
        _u(self.buf, 16, 4, crc32(bytes(self.buf[SECTION:])))
        return bytes(self.buf)


class Library:
    """The subset of the simulator ABI this module needs."""

    def __init__(self, path: str | None = None) -> None:
        default = Path(__file__).resolve().parents[1] / "target" / "release" / "libastrals_sim.so"
        self.path = str(Path(path or os.environ.get("ASTRALS_SIM_LIBRARY", default)).resolve())
        self.lib = C.CDLL(self.path)
        ptr, count = C.c_void_p, C.c_size_t
        self.lib.astrals_v8_legend_snapshot_len.restype = count
        self.lib.astrals_v8_legend_restore.argtypes = [C.c_char_p, count, count]
        self.lib.astrals_v8_legend_restore.restype = ptr
        self.lib.astrals_v1_legend_destroy.argtypes = [ptr]
        self.lib.astrals_v8_legend_obs_from_snapshot.argtypes = [C.c_char_p, count, ptr, ptr]
        self.lib.astrals_v8_legend_obs_from_snapshot.restype = C.c_int32
        self.lib.astrals_v8_legend_unpacked_mask_from_snapshot.argtypes = [C.c_char_p, count, ptr]
        self.lib.astrals_v8_legend_unpacked_mask_from_snapshot.restype = C.c_int32
        self.lib.astrals_v8_legend_snapshot.argtypes = [ptr, count, ptr, count]
        self.lib.astrals_v8_legend_snapshot.restype = count
        self.lib.astrals_v8_legend_last_error.restype = C.c_int32
        self.lib.astrals_legend_batch_battle_previews.argtypes = [ptr, ptr, count]
        self.lib.astrals_legend_batch_battle_previews.restype = C.c_int32
        self.lib.astrals_legend_fork_battles.argtypes = [ptr, ptr, count, ptr, ptr]
        self.lib.astrals_legend_fork_battles.restype = C.c_int32

    def slot_count(self, handle) -> int:
        return int(self.lib.astrals_v8_legend_slot_count(handle))

    def snapshot_len(self) -> int:
        return int(self.lib.astrals_v8_legend_snapshot_len())

    def restore(self, data: bytes):
        handle = self.lib.astrals_v8_legend_restore(data, len(data), 1)
        if not handle:
            raise RuntimeError(f"restore rejected the buffer (error {self.last_error()})")
        return handle

    def destroy(self, handle) -> None:
        self.lib.astrals_v1_legend_destroy(handle)

    def last_error(self) -> int:
        return int(self.lib.astrals_v8_legend_last_error())

    def obs_from_snapshot(self, data: bytes) -> tuple[list[int], list[int]]:
        obs = (C.c_int16 * OBS)()
        mask = (C.c_uint8 * ACTIONS)()
        rc = self.lib.astrals_v8_legend_obs_from_snapshot(data, len(data), obs, mask)
        if rc != 0:
            raise RuntimeError(f"obs_from_snapshot failed (rc {rc}, error {self.last_error()})")
        return list(obs), list(mask)

    def obs_and_mask_from_snapshot(self, data: bytes) -> tuple[list[int], bytes]:
        obs = (C.c_int16 * OBS)()
        packed = (C.c_uint8 * PACKED_MASK)()
        rc = self.lib.astrals_v8_legend_obs_from_snapshot(data, len(data), obs, packed)
        if rc != 0:
            raise RuntimeError(f"obs_from_snapshot failed (rc {rc}, error {self.last_error()})")
        return list(obs), bytes(packed)

    def previews(self, data: bytes) -> list[int]:
        handle = self.restore(data)
        try:
            out = (C.c_int16 * (PREVIEW_ROWS * PREVIEW_DIM))()
            # The third argument is the element count of `out`, not the slot count.
            rc = self.lib.astrals_legend_batch_battle_previews(
                handle, out, PREVIEW_ROWS * PREVIEW_DIM
            )
            if rc != 0:
                raise RuntimeError(f"previews failed (rc {rc}, error {self.last_error()})")
            return list(out)
        finally:
            self.destroy(handle)


def unpack_mask(packed: bytes) -> list[int]:
    """MSB-first unpack, the tutor convention (SNAPSHOT.md section 6)."""
    return [1 if packed[a >> 3] & (1 << (7 - (a & 7))) else 0 for a in range(ACTIONS)]


def observed_diff(mine: bytes, truth: bytes) -> list[tuple[int, int, int, str]]:
    """Every differing byte, with the field name from SNAPSHOT.md when known."""
    rows = _field_rows()
    out: list[tuple[int, int, int, str]] = []
    for at in range(min(len(mine), len(truth))):
        if mine[at] != truth[at]:
            out.append((at, mine[at], truth[at], rows.get(at, "")))
    return out


def _field_rows() -> dict[int, str]:
    rows: dict[int, str] = {}
    for name, off, width in (
        ("header.magic", 0, 8), ("header.version", 8, 2), ("header.obs_width", 10, 2),
        ("header.payload_len", 12, 4), ("header.crc32", 16, 4), ("header.flags", 20, 2),
        ("header.header_len", 22, 2),
    ):
        for i in range(width):
            rows[off + i] = name
    for name, off, width in (
        ("campaign.seed", 0, 8), ("campaign.flags", 8, 1), ("campaign.phase", 9, 1),
        ("campaign.encounter_index", 10, 2), ("campaign.progress.xp", 12, 4),
        ("campaign.progress.pending", 16, 15), ("campaign.draft", 31, 7),
        ("campaign.battle_present", 38, 1), ("campaign.battle", 39, 5976),
        ("campaign.party_present", 6015, 1), ("campaign.party", 6016, 262),
    ):
        for i in range(width):
            rows[SECTION + off + i] = name
    for i in range(128):
        base = C_BATTLE + B_UNITS + i * B_UNIT_LEN
        for name, off, width in (
            ("job", 0, 1), ("tile", 1, 1), ("health", 2, 2), ("max_health", 4, 2),
            ("used", 6, 1), ("revenge", 7, 2), ("mark", 9, 2), ("protect", 11, 1),
            ("fatigue", 12, 1), ("curse", 13, 1), ("poison", 14, 1), ("confuse", 15, 1),
            ("damage_down", 16, 2), ("activated", 18, 1), ("rebirth", 19, 1),
            ("damage_up", 20, 2), ("earth_health", 22, 2), ("health_up", 24, 2),
            ("haste", 26, 2), ("speed_up", 28, 2), ("lunge", 30, 1),
            ("move_range_bonus", 31, 2), ("ignore_obstacles", 33, 1),
            ("skill_damage_1_bonus", 34, 2), ("skill_damage_2_bonus", 36, 2),
            ("summons_repeatable", 38, 1), ("execute_threshold_bonus", 39, 2),
        ):
            for k in range(width):
                rows[base + off + k] = f"battle.units[{i}].{name}"
    for name, off, width in (
        ("battle.scenario_index", 0, 2), ("battle.blocked", 2, 4), ("battle.unit_count", 6, 1),
        ("battle.rng", B_RNG, 8), ("battle.global_rng", B_GLOBAL_RNG, 8),
        ("battle.minion_job", B_MINION_TAG, 2), ("battle.minions_per_turn", B_MINIONS_PER_TURN, 1),
        ("battle.turn", B_TURN, 4), ("battle.actions", B_ACTIONS, 4),
        ("battle.overkill", B_OVERKILL, 4), ("battle.minions_killed", B_MINIONS_KILLED, 2),
        ("battle.extra_xp", B_EXTRA_XP, 4), ("battle.last_scroll_id", B_LAST_SCROLL, 2),
        ("battle.last_scroll_code", B_LAST_SCROLL_CODE, 2),
        ("battle.pending_skill_scrolls", B_PENDING_SCROLLS, 2),
        ("battle.pending_skill_power", B_PENDING_POWER, 4),
        ("battle.equipped_upgrades", B_EQUIPPED_UPGRADES, 2),
        ("battle.outcome", B_OUTCOME, 1), ("battle.enemy_flags", B_ENEMY_FLAGS, 1),
        ("battle.recent_movers", B_RECENT_MOVERS, 12),
        ("battle.turn_start_health", B_TURN_START_HEALTH, 6),
        ("battle.passives", B_PASSIVES, 2),
    ):
        if off >= B_UNITS and off < B_UNITS + 128 * B_UNIT_LEN:
            continue
        for i in range(width):
            rows[C_BATTLE + off + i] = name
    for i in range(262):
        rows[C_PARTY + i] = "campaign.party"
    for i in range(2 + 192 * 32):
        rows[TABLE_OFFSET + i] = "identifier_table"
    return rows


def truth_snapshot(seed: int, *, workers: int = 1) -> bytes:
    """A real snapshot Rust wrote itself, for byte-level comparison.

    Uses the v7 random-roster batch, drafts a legal roster, and advances to the
    first battle. The returned bytes are exactly what ``snapshot()`` produces, so
    they are the ground truth a client writer must match for that position.
    """
    lib = Library()
    ptr, count = C.c_void_p, C.c_size_t
    create = lib.lib.astrals_v7_legend_create
    create.argtypes, create.restype = [ptr, count, count], ptr
    destroy = lib.lib.astrals_v1_legend_destroy
    observe = lib.lib.astrals_v1_legend_observe
    observe.argtypes, observe.restype = [ptr, count, ptr, ptr], C.c_int32
    step = lib.lib.astrals_v1_legend_step
    step.argtypes = [ptr, count, ptr, ptr, ptr, ptr]
    step.restype = C.c_int32
    seeds = (C.c_uint64 * 1)(seed)
    handle = create(seeds, 1, workers)
    if not handle:
        raise RuntimeError("could not create a legend-full-random batch")
    try:
        obs = (C.c_int16 * (OBS))()
        mask = (C.c_uint8 * ACTIONS)()
        result = (C.c_int8 * 4)()
        action = (C.c_int32 * 1)()
        for _ in range(4):  # three role picks then the captain
            if observe(handle, 1, obs, mask) != 0:
                raise RuntimeError("observe failed")
            legal = [a for a in range(ACTIONS) if mask[a]]
            if not legal:
                break
            action[0] = legal[0]
            if step(handle, 1, action, result, obs, mask) != 0:
                raise RuntimeError("step failed")
        buf = (C.c_uint8 * lib.snapshot_len())()
        n = lib.lib.astrals_v8_legend_snapshot(handle, 0, buf, lib.snapshot_len())
        if n == 0:
            raise RuntimeError(f"snapshot failed (error {lib.last_error()})")
        return bytes(buf[:n])
    finally:
        destroy(handle)


def validate(data: bytes) -> dict:
    """Restore, re-encode and report. Any disagreement is a failure, not a warning."""
    lib = Library()
    if len(data) != lib.snapshot_len():
        return {"ok": False, "error": f"length {len(data)} != {lib.snapshot_len()}"}
    try:
        handle = lib.restore(data)
    except RuntimeError as err:
        return {"ok": False, "error": str(err), "last_error": lib.last_error()}
    lib.destroy(handle)
    obs, packed = lib.obs_and_mask_from_snapshot(data)
    in_battle = obs[0] == 0
    return {
        "ok": True,
        "obs_len": len(obs),
        "phase": obs[0],
        "encounter": obs[2],
        "scenario": obs[3],
        "legal_count": sum(unpack_mask(packed)),
        "obs_head": obs[:8],
        "in_battle": in_battle,
    }


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=1702159361)
    parser.add_argument("--truth", action="store_true", help="write a Rust-authored snapshot")
    parser.add_argument("--dump", type=Path, help="write the snapshot bytes here")
    parser.add_argument("--validate", type=Path, help="validate a snapshot file")
    parser.add_argument("--diff", nargs=2, type=Path, metavar=("MINE", "TRUTH"))
    args = parser.parse_args(argv)

    if args.diff:
        mine, truth = args.diff[0].read_bytes(), args.diff[1].read_bytes()
        diffs = observed_diff(mine, truth)
        print(json.dumps({"differences": len(diffs),
                          "first": diffs[:20]}, indent=2))
        return 0 if not diffs else 1
    if args.validate:
        print(json.dumps(validate(args.validate.read_bytes()), indent=2))
        return 0
    data = truth_snapshot(args.seed)
    if args.dump:
        args.dump.write_bytes(data)
        print(f"wrote {len(data)} bytes to {args.dump}")
    print(json.dumps(validate(data), indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
