"""NumPy interface for the CPU-only Astrals environments."""

import ctypes as C
from enum import IntEnum
from functools import lru_cache
import os
from pathlib import Path
import sys
from threading import Lock

import numpy as np

OBS_SIZE = 20
FIRE_OBS_SIZE = 24
LEGEND_BATTLE_OBS = 225
LEGEND_PARTY_OBS = 42
LEGEND_HASTE = slice(267, 270)
LEGEND_LUNGE = slice(270, 273)
LEGEND_RECENT_MOVERS = slice(273, 276)
LEGEND_SUMMON_SPENT = slice(276, 288)
LEGEND_TILE_MODIFIERS = slice(288, 443)  # 31 rows of mark, revenge, damage up/down, activated
LEGEND_PREVIOUS_SKILL = 443
LEGEND_OVERKILL = 444
LEGEND_EXTRA_XP = 445
LEGEND_MINIONS_KILLED = 446
LEGEND_LAST_SCROLL = 447
# Squire v1 keeps the Fire Waves row and exposes static terrain separately.
SCENARIOS = {"simple-arena": OBS_SIZE, "fire-waves": FIRE_OBS_SIZE,
             "camp-arena": 29, "squire-ruins": FIRE_OBS_SIZE, "legend": LEGEND_BATTLE_OBS,
             "legend-full": LEGEND_LAST_SCROLL + 1,
             "legend-full-random": LEGEND_LAST_SCROLL + 1}
ACTION_COUNT = 94
ACTION_COUNTS = {name: ACTION_COUNT + 3 * (name == "camp-arena") + (name == "legend")
                 for name in SCENARIOS}
LEGEND_CAST_SCROLL = 216
LEGEND_CAST_SUMMON = LEGEND_CAST_SCROLL + 4
LEGEND_PREVIEW_DIM = 10
TILE_COUNT = (ACTION_COUNT - 1) // 3
ACTION_COUNTS["legend-full"] = LEGEND_CAST_SUMMON + 3 * 4 * TILE_COUNT
ACTION_COUNTS["legend-full-random"] = ACTION_COUNTS["legend-full"]
_RESULT_SIZE = 4


class Status(IntEnum):
    OK = 0
    SKIPPED = 1
    ILLEGAL_ACTION = 2
    EPISODE_OVER = 3


def _snapshot_api(lib, ptr, count):
    """Bind the optional ABI v8 snapshot/restore symbols.

    They are optional so an older `libastrals_sim` still loads for the existing
    training paths; callers that need them get a clear error instead of an
    AttributeError deep inside a call.
    """
    snapshot_len = getattr(lib, "astrals_v8_legend_snapshot_len", None)
    snapshot = getattr(lib, "astrals_v8_legend_snapshot", None)
    restore = getattr(lib, "astrals_v8_legend_restore", None)
    restore_into = getattr(lib, "astrals_v8_legend_restore_into", None)
    obs_from = getattr(lib, "astrals_v8_legend_obs_from_snapshot", None)
    search = getattr(lib, "astrals_v8_legend_search", None)
    destroy = getattr(lib, "astrals_v1_legend_destroy", None)
    last_error = getattr(lib, "astrals_v8_legend_last_error", None)

    if snapshot_len is not None:
        snapshot_len.argtypes, snapshot_len.restype = [], count
        lib.snapshot_len = snapshot_len
    if snapshot is not None:
        snapshot.argtypes = [ptr, count, ptr, count]
        snapshot.restype = count
        lib.snapshot = snapshot
    if restore is not None:
        restore.argtypes = [ptr, count, count]
        restore.restype = ptr
        lib.restore = restore
    if restore_into is not None:
        restore_into.argtypes = [ptr, count, ptr, count]
        restore_into.restype = C.c_int32
        lib.restore_into = restore_into
    if obs_from is not None:
        obs_from.argtypes = [ptr, count, ptr, ptr]
        obs_from.restype = C.c_int32
        lib.obs_from_snapshot = obs_from
    if search is not None:
        search.argtypes = [ptr, count, C.c_uint64, ptr]
        search.restype = C.c_int32
        lib.legend_search = search
    if last_error is not None:
        last_error.argtypes, last_error.restype = [], C.c_int32
        lib.last_error = last_error
    if destroy is not None:
        destroy.argtypes, destroy.restype = [ptr], None
    return snapshot is not None and restore is not None


@lru_cache
def _library(camp=False, squire=False, legend=False):
    name = {"win32": "astrals_sim.dll", "darwin": "libastrals_sim.dylib"}.get(
        sys.platform, "libastrals_sim.so"
    )
    default = Path(__file__).resolve().parents[1] / "target" / "release" / name
    path = Path(os.environ.get("ASTRALS_SIM_LIBRARY", default)).resolve()
    lib = C.CDLL(str(path))
    ptr, count = C.c_void_p, C.c_size_t
    full = legend in ("legend-full", "legend-full-random")
    random_roster = legend == "legend-full-random"
    signatures = {
        "layout": (C.c_uint64 if full else C.c_uint32, []),
        "create": (ptr, [ptr, count, count]),
        "destroy": (None, [ptr]),
        "reset": (C.c_int32, [ptr, count, ptr, ptr]),
        "observe": (C.c_int32, [ptr, count, ptr, ptr]),
        "step": (C.c_int32, [ptr, count, ptr, ptr, ptr, ptr]),
    }
    if not camp and not legend:
        signatures.update(create_fire=(ptr, [ptr, count, count]), fire_obs_size=(count, []))
    if squire:
        signatures.update(create_squire=(ptr, [ptr, ptr, count, count]),
                          squire_map_count=(count, []), squire_tiles=(C.c_int32, [count, ptr]))
    prefix = "astrals_v1_legend_" if legend else ("astrals_v1_camp_" if camp else "astrals_v1_")
    for name, (result, args) in signatures.items():
        if full and name in ("layout", "create"):
            symbol_prefix = "astrals_v7_legend_" if random_roster else "astrals_v6_legend_"
        else:
            symbol_prefix = prefix
        symbol = getattr(lib, symbol_prefix + name)
        symbol.argtypes, symbol.restype = args, result
        setattr(lib, name, symbol)
    if full:
        fork = getattr(lib, "astrals_legend_fork_battles", None)
        if fork is not None:
            fork.argtypes = [ptr, ptr, count, ptr, ptr]
            fork.restype = C.c_int32
            lib.fork_battles = fork
        previews = getattr(lib, "astrals_legend_batch_battle_previews", None)
        if previews is not None:
            previews.argtypes = [ptr, ptr, count]
            previews.restype = C.c_int32
            lib.battle_previews = previews
        previews_masked = getattr(lib, "astrals_legend_batch_battle_previews_masked", None)
        if previews_masked is not None:
            previews_masked.argtypes = [ptr, ptr, count, ptr, count]
            previews_masked.restype = C.c_int32
            lib.battle_previews_masked = previews_masked
        slots = getattr(lib, "astrals_legend_batch_battle_previews_slots", None)
        if slots is not None:
            slots.argtypes, slots.restype = [ptr, ptr, count, ptr, count], C.c_int32
            lib.compact_previews = slots
        tree_signatures = {
            "create": ([count], ptr),
            "destroy": ([ptr], None),
            "reset": ([ptr, ptr, count, count, ptr], C.c_int32),
            "start_chunk": ([ptr, ptr, ptr, ptr, count, ptr, ptr, ptr, ptr], C.c_int32),
            "step_leaves": ([ptr, ptr, ptr, ptr, count, ptr, ptr, ptr, ptr], C.c_int32),
            "sync_roots": ([ptr, ptr, ptr, count, ptr], C.c_int32),
        }
        symbols = {name: getattr(lib, "astrals_v9_tree_search_" + name, None)
                   for name in tree_signatures}
        if all(symbols.values()):
            for name, symbol in symbols.items():
                symbol.argtypes, symbol.restype = tree_signatures[name]
            for name, args in {
                "sync_roots_v2": [ptr, ptr, ptr, ptr, count, ptr],
                "extract_pv": [ptr, ptr, ptr, count, ptr, ptr],
            }.items():
                symbol = getattr(lib, "astrals_v9_tree_search_" + name, None)
                if symbol is not None:
                    symbol.argtypes, symbol.restype = args, C.c_int32
                    symbols[name] = symbol
            lib.tree_search = symbols
    snapshot = _snapshot_api(lib, ptr, count)
    if random_roster:
        teacher = getattr(lib, "astrals_v7_legend_teacher_actions", None)
        if teacher is not None:
            teacher.argtypes = [ptr, count, ptr, ptr, ptr, ptr]
            teacher.restype = C.c_int32
            lib.teacher_actions = teacher
            expansions = getattr(lib, "astrals_v7_legend_teacher_expansions", None)
            if expansions is not None:
                expansions.argtypes = [ptr]
                expansions.restype = C.c_uint64
                lib.teacher_expansions = expansions
        paired = getattr(lib, "astrals_v7_legend_paired_battle_rollouts", None)
        if paired is not None:
            paired.argtypes = [ptr, count, count, C.c_uint16, C.c_uint16,
                               C.c_uint64, C.c_uint32, ptr]
            paired.restype = C.c_int32
            lib.paired_battle_rollouts = paired
        paired_batch = getattr(lib, "astrals_v7_legend_paired_battle_rollouts_batch", None)
        if paired_batch is not None:
            paired_batch.argtypes = [ptr, count, count, ptr, ptr, ptr, ptr, ptr, ptr]
            paired_batch.restype = C.c_int32
            lib.paired_battle_rollouts_batch = paired_batch
        adv_battles = getattr(lib, "astrals_v7_legend_advance_teacher_battles", None)
        if adv_battles is not None:
            adv_battles.argtypes = [
                ptr, count, ptr, ptr, ptr, C.c_uint32, C.c_uint32,
                ptr, ptr, ptr, ptr, ptr,
            ]
            adv_battles.restype = C.c_int32
            lib.advance_teacher_battles = adv_battles
    scenario = legend or ("camp-arena" if camp else "simple-arena")
    width = 16 if full else 8
    version = 7 if random_roster else (6 if full else 1)
    expected = (version << (3 * width) | SCENARIOS[scenario] << (2 * width)
                | ACTION_COUNTS[scenario] << width | _RESULT_SIZE)
    if (lib.layout() != expected
            or (not camp and not legend and lib.fire_obs_size() != FIRE_OBS_SIZE)):
        raise RuntimeError("incompatible astrals environment schema")
    return lib


def squire_map_count():
    """Number of selectable first-encounter Ruins maps in the v1 catalog."""
    return _library(squire=True).squire_map_count()


def _readonly(array):
    view = array.view()
    view.flags.writeable = False
    return view


def _integers(value, shape, dtype):
    # Object sequences preserve exact Python integers, notably full-width u64 seeds.
    a = value if isinstance(value, np.ndarray) else np.asarray(value, dtype=object)
    if a.shape != shape:
        raise ValueError(f"expected shape {shape}, got {a.shape}")
    if a.dtype == dtype:
        return a
    limits = np.iinfo(dtype)
    if a.dtype.kind == "O":
        if any(not isinstance(x, (int, np.integer)) for x in a.flat):
            raise ValueError("expected integers")
        if any(not limits.min <= int(x) <= limits.max for x in a.flat):
            raise ValueError(f"integer outside {dtype} range")
    elif a.dtype.kind not in "iu" or np.any(a < limits.min) or np.any(a > limits.max):
        raise ValueError(f"expected integers within {dtype} range")
    return a.astype(dtype)


class Batch:
    """Slots are independent. Views are reused; copy them before the next mutation.

    obs: [N,20] int16 for simple-arena, columns turn/outcome/actions/overkill
    then 4 x (x,y,hp,used). Fire-waves and squire-ruins add two (tile ID, hp)
    pairs, padded (-1, 0). Camp-arena adds those and five fields: phase, XP,
    level, equipped upgrade, next-wave flag. Legend uses the 225-field battle
    row (ABI v1); legend-full uses 448 fields (ABI v6), where field 447 is the
    last scroll cast in the current battle (0 none, 1-based catalog code).
    Squire-ruins also exposes static map indices per slot; its `tiles` table
    is [N,31,3] int8 (x, y, blocked), in action order.
    mask: [N,94] bool for simple-arena/fire-waves/squire-ruins, [N,97] for
    camp-arena, [N,95] for legend, [N,592] for legend-full; empty for
    finished slots. Legend action ids: 0..93 battle, 94 continue, 95..119
    draft/camp choices, 120..215 scroll picks, 216..219 scroll casts,
    220..591 summon casts (README.md has the exact encodings).
    result: [N,4] int8, columns
    reward/terminated/truncated/status. There is no auto-reset.
    Do not share borrowed result views across concurrent calls on the same Batch.
    """

    def __init__(self, seeds, workers=1, *, scenario="simple-arena", maps=None):
        self._lock = Lock()
        self._handle = None
        self._n = len(seeds)
        if scenario not in SCENARIOS:
            raise ValueError(f"unknown scenario: {scenario}")
        if type(workers) is not int or not 0 < workers <= sys.maxsize or not self._n:
            raise ValueError("a nonempty batch and a positive worker count are required")
        squire = scenario == "squire-ruins"
        if (maps is not None) != squire:
            raise ValueError("provide one map per slot only for squire-ruins")
        self._seeds = np.empty(self._n, dtype=np.uint64)
        self._actions = np.empty(self._n, dtype=np.int32)
        self._reset_mask = np.ones(self._n, dtype=np.bool_)
        obs = np.empty((self._n, SCENARIOS[scenario]), dtype=np.int16)
        mask = np.empty((self._n, ACTION_COUNTS[scenario]), dtype=np.bool_)
        result = np.empty((self._n, _RESULT_SIZE), dtype=np.int8)
        self._seeds[:] = _integers(seeds, (self._n,), np.dtype(np.uint64))
        self._reset_args = (self._reset_mask.ctypes.data, self._seeds.ctypes.data)
        self._observe_args = (obs.ctypes.data, mask.ctypes.data)
        self._step_args = (self._actions.ctypes.data, result.ctypes.data, *self._observe_args)
        self._observation = (_readonly(obs), _readonly(mask))
        self._transition = (*self._observation, _readonly(result))
        self._preview_buf = None
        self._preview_view = None
        self._preview_active = None
        self._lib = _library(
            scenario == "camp-arena",
            squire,
            scenario if scenario in ("legend", "legend-full", "legend-full-random") else False,
        )
        create_args = (self._seeds.ctypes.data, self._n, min(workers, self._n))
        self._maps = self._tiles = None
        if squire:
            indices = np.array(_integers(maps, (self._n,), np.dtype(np.uint8)), copy=True, order="C")
            if np.any(indices >= self._lib.squire_map_count()):
                raise ValueError("unknown Squire Ruins map index")
            unique, inverse = np.unique(indices, return_inverse=True)
            tiles = np.empty((len(unique), TILE_COUNT, 3), dtype=np.int8)
            for row, index in zip(tiles, unique):
                if self._lib.squire_tiles(int(index), row.ctypes.data):
                    raise RuntimeError(f"could not read Squire Ruins map {int(index)}")
            indices.flags.writeable = False
            self._maps = _readonly(indices)
            terrain = tiles[inverse]
            terrain.flags.writeable = False
            self._tiles = _readonly(terrain)
            self._handle = self._lib.create_squire(create_args[0], indices.ctypes.data, *create_args[1:])
        else:
            create = self._lib.create_fire if scenario == "fire-waves" else self._lib.create
            self._handle = create(*create_args)
        if not self._handle:
            raise RuntimeError("could not construct the native batch")

    @property
    def maps(self):
        """Read-only map indices for Squire Ruins; None for existing fixtures."""
        return self._maps

    @property
    def tiles(self):
        """Static terrain for Squire Ruins; None for existing fixtures."""
        return self._tiles

    def _call(self, function, args):
        if not self._handle:
            raise RuntimeError("batch is closed")
        code = function(self._handle, self._n, *args)
        if code:
            self._close_handle()
            raise RuntimeError(f"native batch interface failed ({code})")

    def _reset(self, seeds, where):
        self._seeds[:] = _integers(seeds, (self._n,), np.dtype(np.uint64))
        if where is None:
            self._reset_mask.fill(True)
        else:
            where = np.asarray(where)
            if where.shape != (self._n,) or where.dtype != np.bool_:
                raise ValueError("where must be a boolean vector with one entry per slot")
            self._reset_mask[:] = where
        self._call(self._lib.reset, self._reset_args)

    def reset(self, seeds, where=None):
        """Reset slots selected by `where` (all by default); return current observations."""
        with self._lock:
            self._reset(seeds, where)
            self._call(self._lib.observe, self._observe_args)
            return self._observation

    def observe(self):
        with self._lock:
            self._call(self._lib.observe, self._observe_args)
            return self._observation

    def step(self, actions):
        """Return observations, legal masks, and per-slot transition rows; -1 skips."""
        with self._lock:
            self._actions[:] = _integers(actions, (self._n,), np.dtype(np.int32))
            self._call(self._lib.step, self._step_args)
            return self._transition

    def fork_battles_from(self, source, slots, world_seeds):
        """Overwrite the first len(slots) slots with reseeded, independent battle copies.

        Both batches must be full Legend batches. Duplicate source slots are valid.
        Use observe() or step() to refresh the destination's borrowed views. The
        realized position is copied exactly; only future randomness is reseeded.
        """
        fn = getattr(self._lib, "fork_battles", None)
        if self is source or fn is None or not hasattr(source._lib, "fork_battles"):
            raise ValueError("forking requires distinct full Legend batches and a rebuilt library")
        shape = (len(slots),)
        indices = np.ascontiguousarray(_integers(slots, shape, np.dtype(np.uint32)))
        seeds = np.ascontiguousarray(_integers(world_seeds, shape, np.dtype(np.uint64)))
        if len(indices) > self._n or np.any(indices >= source._n):
            raise ValueError("invalid battle fork slot mapping")
        first, second = sorted((self, source), key=id)
        with first._lock, second._lock:
            if not self._handle or not source._handle:
                raise RuntimeError("batch is closed")
            if fn(self._handle, source._handle, len(indices), indices.ctypes.data, seeds.ctypes.data):
                raise ValueError("all source slots must be in battle")

    def battle_previews(self, active_mask=None):
        """Return read-only int16[N, 592, 10] 1-step deterministic battle action previews."""
        fn = getattr(self._lib, "battle_previews", None)
        if fn is None:
            raise RuntimeError("battle_previews requires a rebuilt legend-full/legend-full-random library")
        if self._preview_buf is None:
            self._preview_buf = np.empty(
                (self._n, ACTION_COUNTS["legend-full"], LEGEND_PREVIEW_DIM), dtype=np.int16
            )
            self._preview_view = _readonly(self._preview_buf)
        with self._lock:
            if not self._handle:
                raise RuntimeError("batch is closed")
            if active_mask is None:
                code = fn(self._handle, self._preview_buf.ctypes.data, self._preview_buf.size)
            else:
                fn_m = getattr(self._lib, "battle_previews_masked", None)
                if fn_m is None:
                    code = fn(self._handle, self._preview_buf.ctypes.data, self._preview_buf.size)
                else:
                    mask_arr = np.asarray(active_mask, dtype=np.bool_)
                    if mask_arr.shape != (self._n,):
                        raise ValueError("active_mask must have one entry per slot")
                    if self._preview_active is None:
                        self._preview_active = np.empty(self._n, dtype=np.bool_)
                    self._preview_active[:] = mask_arr
                    code = fn_m(
                        self._handle,
                        self._preview_active.ctypes.data,
                        self._n,
                        self._preview_buf.ctypes.data,
                        self._preview_buf.size,
                    )
            if code:
                self._close_handle()
                raise RuntimeError(f"native batch battle_previews failed ({code})")
            return self._preview_view

    def battle_previews_slots(self, slots):
        """Preview selected slots in caller order. The returned buffer is borrowed."""
        fn = getattr(self._lib, "compact_previews", None)
        if fn is None or os.environ.get("ASTRA_DISABLE_COMPACT_PREVIEWS") == "1":
            active = np.zeros(self._n, dtype=bool)
            active[slots] = True
            return self.battle_previews(active_mask=active)[slots]
        indices = np.ascontiguousarray(_integers(slots, (len(slots),), np.dtype(np.uint32)))
        with self._lock:
            if not self._handle:
                raise RuntimeError("batch is closed")
            count = len(indices)
            if getattr(self, "_compact_preview_buf", None) is None or len(self._compact_preview_buf) < count:
                self._compact_preview_buf = np.empty((count, ACTION_COUNTS["legend-full"], LEGEND_PREVIEW_DIM),
                                                     dtype=np.int16)
            out = self._compact_preview_buf[:count]
            if fn(self._handle, indices.ctypes.data, count, out.ctypes.data, out.size):
                raise ValueError("invalid preview slot or incompatible native preview buffer")
            return _readonly(out)

    def teacher_actions(self, where, decisions, battle_actions):
        """Score selected live Legend slots using counts before the next action."""
        teacher = getattr(self._lib, "teacher_actions", None)
        if teacher is None:
            raise RuntimeError("teacher requires a rebuilt legend-full-random library")
        selected = np.ascontiguousarray(where, dtype=np.bool_)
        if selected.shape != (self._n,):
            raise ValueError("where must have one entry per slot")
        decisions = np.ascontiguousarray(_integers(decisions, (self._n,), np.dtype(np.uint32)))
        battle_actions = np.ascontiguousarray(
            _integers(battle_actions, (self._n,), np.dtype(np.uint32))
        )
        out = np.empty(self._n, dtype=np.int32)
        with self._lock:
            self._call(teacher, tuple(a.ctypes.data for a in (selected, decisions, battle_actions, out)))
        return out

    def paired_battle_rollouts(self, slot, first, second, sample_seed, max_steps):
        """Return two (outcome, steps) rows from the same sampled battle root."""
        paired = getattr(self._lib, "paired_battle_rollouts", None)
        if paired is None:
            raise RuntimeError("paired battle rollouts require a rebuilt Legend library")
        if (not 0 <= slot < self._n or not 0 <= first < ACTION_COUNTS["legend-full"]
                or not 0 <= second < ACTION_COUNTS["legend-full"]
                or not 0 <= sample_seed < 2**64 or not 1 <= max_steps <= 128):
            raise ValueError("invalid paired battle rollout parameters")
        out = np.empty((2, 2), dtype=np.int32)
        with self._lock:
            self._call(paired, (slot, first, second, sample_seed, max_steps, out.ctypes.data))
        return out

    def paired_battle_rollouts_batch(self, slots, first, second, sample_seeds, max_steps):
        """Run many paired battle rollouts in parallel; returns [K, 2, 2] int32."""
        fn = getattr(self._lib, "paired_battle_rollouts_batch", None)
        if fn is None:
            out = np.empty((len(slots), 2, 2), dtype=np.int32)
            for i in range(len(slots)):
                out[i] = self.paired_battle_rollouts(
                    int(slots[i]), int(first[i]), int(second[i]),
                    int(sample_seeds[i]), int(max_steps[i]),
                )
            return out
        k = len(slots)
        if k == 0:
            return np.empty((0, 2, 2), dtype=np.int32)
        slots_a = np.ascontiguousarray(slots, dtype=np.uint32)
        first_a = np.ascontiguousarray(first, dtype=np.uint16)
        second_a = np.ascontiguousarray(second, dtype=np.uint16)
        seeds_a = np.ascontiguousarray(sample_seeds, dtype=np.uint64)
        steps_a = np.ascontiguousarray(max_steps, dtype=np.uint32)
        out = np.empty((k, 2, 2), dtype=np.int32)
        with self._lock:
            self._call(
                fn,
                (
                    k,
                    slots_a.ctypes.data,
                    first_a.ctypes.data,
                    second_a.ctypes.data,
                    seeds_a.ctypes.data,
                    steps_a.ctypes.data,
                    out.ctypes.data,
                ),
            )
        return out

    def advance_teacher_battles(
        self,
        where,
        decisions,
        battle_actions,
        max_decisions,
        max_battle_actions,
        obs_buf,
        legal_packed_buf,
        actions_buf,
        steps_buf,
        results_buf,
    ):
        """Advance selected in-battle slots through their current battle with the frozen teacher."""
        fn = getattr(self._lib, "advance_teacher_battles", None)
        if fn is None:
            raise RuntimeError("advance_teacher_battles requires a rebuilt Legend library")
        selected = np.ascontiguousarray(where, dtype=np.bool_)
        if selected.shape != (self._n,):
            raise ValueError("where must have one entry per slot")
        if (decisions.dtype != np.uint32 or not decisions.flags.c_contiguous
                or battle_actions.dtype != np.uint32 or not battle_actions.flags.c_contiguous):
            raise ValueError("decisions and battle_actions must be contiguous uint32 arrays")
        with self._lock:
            self._call(
                fn,
                (
                    selected.ctypes.data,
                    decisions.ctypes.data,
                    battle_actions.ctypes.data,
                    int(max_decisions),
                    int(max_battle_actions),
                    obs_buf.ctypes.data,
                    legal_packed_buf.ctypes.data,
                    actions_buf.ctypes.data,
                    steps_buf.ctypes.data,
                    results_buf.ctypes.data,
                ),
            )
            self._call(self._lib.observe, self._observe_args)
            return self._observation

    # -- ABI v8 snapshot bridge -------------------------------------------------
    def snapshot_len(self):
        """Exact snapshot size in bytes for the loaded library."""
        fn = getattr(self._lib, "snapshot_len", None)
        if fn is None:
            raise RuntimeError("snapshot bridge requires a rebuilt legend library")
        return int(fn())

    def snapshot(self, slot):
        """Return the versioned snapshot bytes of one slot."""
        fn = getattr(self._lib, "snapshot", None)
        if fn is None:
            raise RuntimeError("snapshot bridge requires a rebuilt legend library")
        if not 0 <= slot < self._n:
            raise ValueError("slot out of range")
        buf = np.empty(self.snapshot_len(), dtype=np.uint8)
        written = int(fn(self._handle, slot, buf.ctypes.data, buf.size))
        if written != buf.size:
            raise RuntimeError(f"native snapshot failed ({self._last_error()})")
        return buf.tobytes()

    def snapshots(self):
        """Snapshots of every slot, in slot order."""
        return [self.snapshot(slot) for slot in range(self._n)]

    def restore_into(self, slot, snapshot):
        """Replace one slot from snapshot bytes; the other slots keep playing."""
        fn = getattr(self._lib, "restore_into", None)
        if fn is None:
            raise RuntimeError("snapshot bridge requires a rebuilt legend library")
        if not 0 <= slot < self._n:
            raise ValueError("slot out of range")
        data = np.frombuffer(bytes(snapshot), dtype=np.uint8)
        with self._lock:
            code = fn(self._handle, slot, data.ctypes.data, data.size)
            if code:
                raise ValueError(f"snapshot rejected ({self._last_error()})")
            self._call(self._lib.observe, self._observe_args)
            return self._observation

    def _last_error(self):
        fn = getattr(self._lib, "last_error", None)
        return int(fn()) if fn is not None else 0

    def search_actions(self, search_seed):
        """Fixed-seed deep-search action per slot; -1 where the slot is not mid-battle."""
        fn = getattr(self._lib, "legend_search", None)
        if fn is None:
            raise RuntimeError("search requires a rebuilt legend library")
        out = np.empty(self._n, dtype=np.int32)
        with self._lock:
            code = fn(self._handle, self._n, int(search_seed), out.ctypes.data)
            if code:
                raise RuntimeError(f"native search failed ({self._last_error()})")
        return out

    def teacher_expansions(self):
        """Cumulative search expansions spent by teacher decisions on this batch."""
        read = getattr(self._lib, "teacher_expansions", None)
        if read is None or not self._handle:
            return 0
        with self._lock:
            return int(read(self._handle))

    def _close_handle(self):
        if self._handle:
            self._lib.destroy(self._handle)
            self._handle = None

    def close(self):
        with self._lock:
            self._close_handle()

    def __enter__(self):
        return self

    def __exit__(self, *_exc):
        self.close()

    def __del__(self):
        if hasattr(self, "_lock"):
            self.close()


class _TreeConfig(C.Structure):
    _fields_ = [(name, C.c_double) for name in ("clear", "xp_scale", "xp_cap", "timeout_penalty")] + [
        ("max_battle_actions", C.c_uint32), ("max_decisions", C.c_uint32),
        ("timeout_as_defeat", C.c_uint8), ("leaf_critic_outside", C.c_uint8),
    ]


class _TreeRoot(C.Structure):
    _fields_ = [("obs", C.c_int16 * SCENARIOS["legend-full"]),
                ("battle_actions", C.c_uint32), ("decisions", C.c_uint32)]


class _TreeLane(C.Structure):
    _fields_ = [("seed", C.c_uint64), ("slot", C.c_uint32), ("root", C.c_uint32),
                ("root_edge", C.c_uint32), ("action", C.c_uint16)]


class NativeTreeSearch:
    """One search context per advisor. Leaf buffers are valid until the next step."""

    stats_names = ("searched_decisions", "simulations", "simulated_actions", "auto_actions",
                   "interior_actions", "leaf_evaluations", "leaf_batches")

    @staticmethod
    def supported(scratch):
        return hasattr(getattr(scratch, "_lib", None), "tree_search")

    @property
    def supports_pv(self):
        return "sync_roots_v2" in self._api and "extract_pv" in self._api

    def __init__(self, scratch, capacity, *, preview):
        if scratch._n != capacity:
            raise ValueError("search capacity must match scratch size")
        width = ACTION_COUNTS["legend-full"]
        self.scratch = scratch
        self._api = scratch._lib.tree_search
        self._lanes = (_TreeLane * capacity)()
        self._obs = np.empty((capacity, SCENARIOS["legend-full"]), np.int16)
        self._legal = np.empty((capacity, width), np.bool_)
        self._preview = np.empty((capacity, width, LEGEND_PREVIEW_DIM), np.int16) if preview else None
        self._count = C.c_size_t()
        self._outputs = (self._obs.ctypes.data, self._legal.ctypes.data,
                         None if self._preview is None else self._preview.ctypes.data, C.byref(self._count))
        self._handle = self._api["create"](capacity)
        if not self._handle:
            raise RuntimeError("could not allocate native tree search")

    def reset(self, roots, edge_count, reward, config):
        metadata = (_TreeRoot * len(roots))()
        for index, root in enumerate(roots):
            obs = np.ascontiguousarray(root.obs, dtype=np.int16)
            if obs.shape != (SCENARIOS["legend-full"],):
                raise ValueError("invalid native root observation width")
            C.memmove(C.addressof(metadata[index]), obs.ctypes.data, obs.nbytes)
            metadata[index].battle_actions = root.battle_actions
            metadata[index].decisions = root.decisions
        settings = _TreeConfig(reward.clear, reward.xp_scale, reward.xp_cap, reward.timeout_penalty,
                               config.max_battle_actions, config.max_decisions, reward.timeout_as_defeat,
                               config.leaf_critic == "outside")
        self._visits = np.empty(edge_count, dtype=np.uint32)
        self._totals = np.empty(edge_count, dtype=np.float64)
        self._variances = np.empty(edge_count, dtype=np.float64)
        self._stats = np.empty(len(self.stats_names), dtype=np.uint64)
        self._call("reset", metadata, len(roots), edge_count, C.byref(settings))

    def _call(self, operation, *args):
        if not self._handle:
            raise RuntimeError("native tree search is closed")
        status = self._api[operation](self._handle, *args)
        if status:
            raise RuntimeError(f"native tree search {operation} failed ({status})")

    def start_chunk(self, source, lanes, root_indices, edge_offsets):
        if source is self.scratch or not self.supported(source) or len(lanes) > len(self._lanes):
            raise ValueError("invalid source or lane count for native search")
        for index, (root, action, seed) in enumerate(lanes):
            root_index = root_indices[root]
            self._lanes[index] = _TreeLane(seed, int(root.slot), root_index,
                                           edge_offsets[root_index] + action, int(root.actions[action]))
        first, second = sorted((source, self.scratch), key=id)
        with first._lock, second._lock:
            self._call("start_chunk", source._handle, self.scratch._handle,
                       self._lanes, len(lanes), *self._outputs)
        return self._count.value

    def leaf_inputs(self):
        n = self._count.value
        preview = None if self._preview is None else self._preview[:n]
        return self._obs[:n], self._legal[:n], preview

    def step_leaves(self, logits, values):
        n = self._count.value
        logits = np.ascontiguousarray(logits, dtype=np.float32)
        values = np.ascontiguousarray(values, dtype=np.float32)
        if logits.shape != (n, self._legal.shape[1]) or values.shape != (n, 2):
            raise ValueError("invalid native search inference outputs")
        with self.scratch._lock:
            self._call("step_leaves", self.scratch._handle, logits.ctypes.data, values.ctypes.data,
                       n, *self._outputs)
        return self._count.value

    def sync_roots(self, edges):
        if self.supports_pv:
            self._call("sync_roots_v2", self._visits.ctypes.data, self._totals.ctypes.data,
                       self._variances.ctypes.data, len(edges), self._stats.ctypes.data)
        else:
            self._call("sync_roots", self._visits.ctypes.data, self._totals.ctypes.data,
                       len(edges), self._stats.ctypes.data)
            self._variances.fill(0)
        for edge, visits, total, variance in zip(edges, self._visits, self._totals,
                                                 self._variances, strict=True):
            edge.visits = int(visits)
            edge.total = float(total)
            edge.variance = float(variance)
        return dict(zip(self.stats_names, map(int, self._stats), strict=True))

    def extract_pv(self, edge_ids, actions):
        ids = np.ascontiguousarray(edge_ids, dtype=np.uint32)
        actions = np.ascontiguousarray(actions, dtype=np.uint16)
        if ids.ndim != 1 or actions.shape != ids.shape:
            raise ValueError("invalid root action selection")
        pv = np.empty((len(ids), 8), np.int16)
        lengths = np.empty(len(ids), np.uint8)
        self._call("extract_pv", ids.ctypes.data, actions.ctypes.data, len(ids),
                   pv.ctypes.data, lengths.ctypes.data)
        return pv, lengths

    def close(self):
        if getattr(self, "_handle", None):
            self._api["destroy"](self._handle)
            self._handle = None

    def __del__(self):
        self.close()
