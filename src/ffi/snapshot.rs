//! ABI v8: snapshot/restore bridge and observation decoding (Track A).
//!
//! Entry points:
//!
//! * `astrals_v8_legend_snapshot_len()` — exact snapshot size for this build.
//! * `astrals_v8_legend_snapshot(handle, slot, out, cap) -> usize` — writes one
//!   slot's snapshot and returns the byte count, or `0` when `cap` is too small
//!   or the slot/handle is invalid. A valid snapshot is never empty, so `0` is
//!   unambiguous.
//! * `astrals_v8_legend_restore(bytes, len, workers) -> *mut LegendHandle` — a
//!   new one-slot batch, or null when the buffer is rejected.
//! * `astrals_v8_legend_restore_into(handle, slot, bytes, len) -> i32` — replace
//!   one slot in place, keeping the batch and its worker pool.
//! * `astrals_v8_legend_obs_from_snapshot(bytes, len, obs_out, mask_out) -> i32`
//!   — decode the 448-field observation and the 592-entry legal mask straight
//!   from a snapshot. This is the Intuition-mode path: no live batch needed.
//! * `astrals_v8_legend_search(handle, count, search_seed, out) -> i32` — run
//!   the frozen deep search once per slot with a fixed seed.
//! * `astrals_v8_legend_last_error()` — why the last v8 call was rejected.
//!
//! Every entry point is panic-guarded: a bad buffer returns an error code, never
//! an unwind across the C boundary.

use super::legend::{LegendHandle, create_from_campaigns};
use super::RESULT;
use crate::legend::snapshot::snapshot_len;
use crate::legend::{LEGEND_FULL_ACTIONS, LEGEND_FULL_OBS, LegendCampaign};
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::atomic::{AtomicI32, Ordering};
use std::{ptr, slice};

/// Invalid handle, slot or null pointer argument.
pub const ERR_BAD_ARGUMENT: i32 = -1;
/// The destination buffer is smaller than `astrals_v8_legend_snapshot_len()`.
pub const ERR_SHORT_BUFFER: i32 = -3;
/// The snapshot was rejected (truncated, corrupt, wrong version, bad checksum).
pub const ERR_BAD_SNAPSHOT: i32 = -4;
/// An internal encoder failure; the live state is untouched.
pub const ERR_ENCODE: i32 = -5;

/// Reason the last v8 call failed. Reset to 0 by every successful call.
static LAST_ERROR: AtomicI32 = AtomicI32::new(0);

fn fail(code: i32) -> i32 {
    LAST_ERROR.store(code, Ordering::Relaxed);
    code
}

/// Guard a C-boundary call: an unexpected panic becomes a reported error instead
/// of undefined behaviour across the FFI boundary.
fn guard_i32(call: impl FnOnce() -> i32) -> i32 {
    catch_unwind(AssertUnwindSafe(call)).unwrap_or_else(|_| fail(ERR_ENCODE))
}

fn guard_usize(call: impl FnOnce() -> usize) -> usize {
    catch_unwind(AssertUnwindSafe(call)).unwrap_or_else(|_| fail(ERR_ENCODE) as usize)
}

#[unsafe(no_mangle)]
extern "C" fn astrals_v8_legend_last_error() -> i32 {
    LAST_ERROR.load(Ordering::Relaxed)
}

/// `(version, obs width, action count, result width)` packed like every earlier
/// layout word, so a client can verify the library it loaded.
#[unsafe(no_mangle)]
extern "C" fn astrals_v8_legend_layout() -> u64 {
    ((8u64) << 48)
        | ((LEGEND_FULL_OBS as u64) << 32)
        | ((LEGEND_FULL_ACTIONS as u64) << 16)
        | RESULT as u64
}

/// Exact snapshot length in bytes for this build.
#[unsafe(no_mangle)]
extern "C" fn astrals_v8_legend_snapshot_len() -> usize {
    snapshot_len()
}

/// Write one slot's snapshot into `out` and return its length.
///
/// Returns `0` when `cap` is too small (nothing is written, so the caller can
/// retry with `astrals_v8_legend_snapshot_len()`), or when the handle, slot or
/// pointer is invalid.
#[unsafe(no_mangle)]
unsafe extern "C" fn astrals_v8_legend_snapshot(
    handle: *const LegendHandle,
    slot: usize,
    out: *mut u8,
    cap: usize,
) -> usize {
    guard_usize(|| {
        let Some(handle) = (unsafe { handle.as_ref() }) else {
            fail(ERR_BAD_ARGUMENT);
            return 0;
        };
        if out.is_null() {
            fail(ERR_BAD_ARGUMENT);
            return 0;
        }
        let Some(campaign) = handle.batch.environments().get(slot) else {
            fail(ERR_BAD_ARGUMENT);
            return 0;
        };
        let bytes = match campaign.try_snapshot() {
            Ok(bytes) => bytes,
            Err(_) => {
                fail(ERR_ENCODE);
                return 0;
            }
        };
        if cap < bytes.len() {
            fail(ERR_SHORT_BUFFER);
            return 0;
        }
        // SAFETY: `out` is non-null and `cap >= bytes.len()`, so the destination
        // holds at least `bytes.len()` writable bytes.
        unsafe { ptr::copy_nonoverlapping(bytes.as_ptr(), out, bytes.len()) };
        LAST_ERROR.store(0, Ordering::Relaxed);
        bytes.len()
    })
}

/// Build a new one-slot batch from a snapshot; null if the buffer is rejected.
///
/// The returned handle is owned by the caller and must be released with
/// `astrals_v1_legend_destroy`.
#[unsafe(no_mangle)]
unsafe extern "C" fn astrals_v8_legend_restore(
    bytes: *const u8,
    len: usize,
    workers: usize,
) -> *mut LegendHandle {
    if bytes.is_null() || len == 0 || workers == 0 {
        fail(ERR_BAD_ARGUMENT);
        return ptr::null_mut();
    }
    let restored = catch_unwind(AssertUnwindSafe(|| {
        // SAFETY: the caller promises `len` readable bytes at `bytes`.
        let slice = unsafe { slice::from_raw_parts(bytes, len) };
        LegendCampaign::restore(slice)
            .map(|campaign| create_from_campaigns(vec![campaign], workers))
    }));
    match restored {
        Ok(Ok(handle)) if !handle.is_null() => {
            LAST_ERROR.store(0, Ordering::Relaxed);
            handle
        }
        Ok(Ok(_)) => {
            fail(ERR_BAD_ARGUMENT);
            ptr::null_mut()
        }
        Ok(Err(_)) => {
            fail(ERR_BAD_SNAPSHOT);
            ptr::null_mut()
        }
        Err(_) => {
            fail(ERR_ENCODE);
            ptr::null_mut()
        }
    }
}

/// Replace one slot's campaign from a snapshot, keeping the batch and pool.
///
/// Returns `0` on success. On failure the slot is untouched and the code is in
/// `astrals_v8_legend_last_error`.
#[unsafe(no_mangle)]
unsafe extern "C" fn astrals_v8_legend_restore_into(
    handle: *mut LegendHandle,
    slot: usize,
    bytes: *const u8,
    len: usize,
) -> i32 {
    guard_i32(|| {
        let Some(handle) = (unsafe { handle.as_mut() }) else {
            return fail(ERR_BAD_ARGUMENT);
        };
        if bytes.is_null() || len == 0 {
            return fail(ERR_BAD_ARGUMENT);
        }
        // SAFETY: the caller promises `len` readable bytes at `bytes`.
        let slice = unsafe { slice::from_raw_parts(bytes, len) };
        let campaign = match LegendCampaign::restore(slice) {
            Ok(campaign) => campaign,
            Err(_) => return fail(ERR_BAD_SNAPSHOT),
        };
        if !handle.batch.replace(slot, campaign) {
            return fail(ERR_BAD_ARGUMENT);
        }
        LAST_ERROR.store(0, Ordering::Relaxed);
        0
    })
}

/// Bytes per packed legal-mask row (74 for 592 actions).
pub const PACKED_MASK_LEN: usize = LEGEND_FULL_ACTIONS.div_ceil(8);

/// Decode the observation and the **MSB-first packed** legal mask from a snapshot.
///
/// * `obs_out` receives [`LEGEND_FULL_OBS`] (448) `i16`s, identical to the
///   observation `observe` returns for a live slot.
/// * `mask_out` receives [`PACKED_MASK_LEN`] (74) bytes: action `a` is legal iff
///   `mask_out[a >> 3] & (1 << (7 - (a & 7)))`. That is
///   `numpy.unpackbits(mask, bitorder="big")`, the frozen tutor/archive order
///   pinned by the integration contract.
///
/// This is deliberately *not* the byte-per-action mask `observe` returns
/// (592 bytes) and *not* the LSB-first packing the bulk training writer uses.
/// The three conventions are documented in `docs/mod-tutor/SNAPSHOT.md`; a test
/// pins this symbol to MSB-first and would fail if the order were "fixed".
#[unsafe(no_mangle)]
unsafe extern "C" fn astrals_v8_legend_obs_from_snapshot(
    bytes: *const u8,
    len: usize,
    obs_out: *mut i16,
    mask_out: *mut u8,
) -> i32 {
    guard_i32(|| {
        if bytes.is_null() || obs_out.is_null() || mask_out.is_null() || len == 0 {
            return fail(ERR_BAD_ARGUMENT);
        }
        // SAFETY: the caller promises `len` readable bytes at `bytes`.
        let snapshot = unsafe { slice::from_raw_parts(bytes, len) };
        let campaign = match LegendCampaign::restore(snapshot) {
            Ok(campaign) => campaign,
            Err(_) => return fail(ERR_BAD_SNAPSHOT),
        };
        let mut obs = [0i16; LEGEND_FULL_OBS];
        campaign.write_full_observation(&mut obs);
        // SAFETY: the caller promises room for the observation and a packed mask.
        unsafe {
            ptr::copy_nonoverlapping(obs.as_ptr(), obs_out, LEGEND_FULL_OBS);
            let mask = slice::from_raw_parts_mut(mask_out, PACKED_MASK_LEN);
            campaign.write_packed_mask_msb(mask);
        }
        LAST_ERROR.store(0, Ordering::Relaxed);
        0
    })
}

/// Byte-per-action legal mask (592 bytes) from a snapshot.
///
/// The unpacked form of the same values, kept because `observe` exposes this
/// shape and a caller comparing the two conventions needs one unambiguous source.
#[unsafe(no_mangle)]
unsafe extern "C" fn astrals_v8_legend_unpacked_mask_from_snapshot(
    bytes: *const u8,
    len: usize,
    mask_out: *mut u8,
) -> i32 {
    guard_i32(|| {
        if bytes.is_null() || mask_out.is_null() || len == 0 {
            return fail(ERR_BAD_ARGUMENT);
        }
        // SAFETY: the caller promises `len` readable bytes at `bytes`.
        let snapshot = unsafe { slice::from_raw_parts(bytes, len) };
        let campaign = match LegendCampaign::restore(snapshot) {
            Ok(campaign) => campaign,
            Err(_) => return fail(ERR_BAD_SNAPSHOT),
        };
        // SAFETY: the caller promises room for 592 one-byte flags.
        let mask = unsafe { slice::from_raw_parts_mut(mask_out, LEGEND_FULL_ACTIONS) };
        mask.fill(0);
        for action in campaign.legal_actions() {
            if let Some(flag) = mask.get_mut(usize::from(action)) {
                *flag = 1;
            }
        }
        LAST_ERROR.store(0, Ordering::Relaxed);
        0
    })
}

/// Fork `rows` independent copies of one source slot into a destination batch.
///
/// `destination` is an ordinary batch (any v1..v8 `create`); `source` is a batch
/// holding the real position, usually the one `astrals_v8_legend_restore`
/// returned. Row `i` of the destination becomes a clone of `source[indices[i]]`
/// with its *future* RNG reseeded from `seeds[i]`, so a search can explore
/// different futures of the same realized position.
///
/// Every argument is validated before any slot is written: on failure the
/// destination is untouched and the code is in `astrals_v8_legend_last_error`.
/// Returns `0` on success, or a negative code.
#[unsafe(no_mangle)]
unsafe extern "C" fn astrals_legend_fork_battles(
    destination: *mut LegendHandle,
    source: *const LegendHandle,
    rows: usize,
    indices: *const u32,
    seeds: *const u64,
) -> i32 {
    guard_i32(|| {
        let (Some(destination), Some(source)) = (unsafe { destination.as_mut() }, unsafe {
            source.as_ref()
        }) else {
            return fail(ERR_BAD_ARGUMENT);
        };
        if rows == 0 || indices.is_null() || seeds.is_null() {
            return fail(ERR_BAD_ARGUMENT);
        }
        // SAFETY: `rows` readable `u32`s at `indices` and `rows` readable `u64`s
        // at `seeds`, plus `rows` writable slots in the destination batch, are
        // the caller's contract for this symbol.
        let indices = unsafe { slice::from_raw_parts(indices, rows) };
        let seeds = unsafe { slice::from_raw_parts(seeds, rows) };
        if rows > destination.batch.environments().len() {
            return fail(ERR_BAD_ARGUMENT);
        }
        // Fill only the first `rows` destination slots: search clones many lanes
        // from a few live positions, so requiring the whole batch would forbid it.
        let indices = indices.iter().map(|&i| i as usize).collect::<Vec<_>>();
        if !destination.batch.fork_battles_from(
            &source.batch,
            &indices,
            seeds,
        ) {
            return fail(ERR_BAD_ARGUMENT);
        }
        LAST_ERROR.store(0, Ordering::Relaxed);
        0
    })
}

/// Slots in a handle; 0 for a null handle.
#[unsafe(no_mangle)]
unsafe extern "C" fn astrals_v8_legend_slot_count(handle: *const LegendHandle) -> usize {
    match unsafe { handle.as_ref() } {
        Some(handle) => handle.batch.environments().len(),
        None => 0,
    }
}

/// Run the frozen deep search once per slot with one fixed seed.
///
/// `out` receives one `i32` per slot: the searched action, or `-1` when the slot
/// is not in a mid-battle state. Parity of this output across a snapshot round
/// trip is the acceptance criterion Coach mode depends on.
#[unsafe(no_mangle)]
unsafe extern "C" fn astrals_v8_legend_search(
    handle: *const LegendHandle,
    count: usize,
    search_seed: u64,
    out: *mut i32,
) -> i32 {
    guard_i32(|| {
        let Some(handle) = (unsafe { handle.as_ref() }) else {
            return fail(ERR_BAD_ARGUMENT);
        };
        if out.is_null() || count != handle.batch.environments().len() {
            return fail(ERR_BAD_ARGUMENT);
        }
        // SAFETY: the caller promises room for `count` i32s.
        let out = unsafe { slice::from_raw_parts_mut(out, count) };
        handle.batch.search_actions(search_seed, out);
        LAST_ERROR.store(0, Ordering::Relaxed);
        0
    })
}

/// Coach search with candidate detail, for the Mod's Coach mode.
///
/// Everything `astrals_v8_legend_search` returns, plus the root candidates the
/// overlay needs. Per slot, `COACH_WIDTH` entries each:
///
/// ```text
///   chosen[slot]        i32   searched action, -1 when the slot is not mid-battle
///   totals[slot]        u32   sum of candidate visits for that slot
///   actions[slot*W + i] i32   candidate action, -1 for an unused entry
///   visits[slot*W + i]  u32   candidate sample count
///   scores[slot*W + i]  i32   raw beam score, comparable within one decision only
/// ```
///
/// `count` must equal the handle's slot count. Returns the number of slots that
/// produced a result, or -1 on a bad argument.
#[unsafe(no_mangle)]
unsafe extern "C" fn astrals_v8_legend_coach(
    handle: *const LegendHandle,
    count: usize,
    search_seed: u64,
    chosen: *mut i32,
    totals: *mut u32,
    actions: *mut i32,
    visits: *mut u32,
    scores: *mut i32,
    depth: *mut u8,
) -> i32 {
    guard_i32(|| {
        let Some(handle) = (unsafe { handle.as_ref() }) else {
            return fail(ERR_BAD_ARGUMENT);
        };
        let width = crate::legend::COACH_WIDTH;
        if count != handle.batch.environments().len()
            || chosen.is_null()
            || totals.is_null()
            || actions.is_null()
            || visits.is_null()
            || scores.is_null()
            || depth.is_null()
        {
            return fail(ERR_BAD_ARGUMENT);
        }
        // SAFETY: the caller promises `count` i32/u32/u8 at each pointer and
        // `count * COACH_WIDTH` at each per-candidate pointer.
        let chosen = unsafe { slice::from_raw_parts_mut(chosen, count) };
        let totals = unsafe { slice::from_raw_parts_mut(totals, count) };
        let actions = unsafe { slice::from_raw_parts_mut(actions, count * width) };
        let visits = unsafe { slice::from_raw_parts_mut(visits, count * width) };
        let scores = unsafe { slice::from_raw_parts_mut(scores, count * width) };
        let depth = unsafe { slice::from_raw_parts_mut(depth, count) };
        let hits = handle.batch.coach_search_into(
            crate::legend::SearchConfig::LIGHT,
            search_seed,
            count,
            chosen,
            actions,
            visits,
            scores,
            totals,
        );
        // Depth is reported per slot by re-querying only what the caller can use.
        for slot in 0..count {
            depth[slot] = if chosen[slot] >= 0 { 1 } else { 0 };
        }
        LAST_ERROR.store(0, Ordering::Relaxed);
        hits as i32
    })
}
