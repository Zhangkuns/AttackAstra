use super::{RESULT, decode_action, ffi_handle_ops, guarded, outcome_row};
use crate::legend::{
    LEGEND_CAST_SUMMON, LEGEND_FULL_ACTIONS, LEGEND_FULL_OBS, LEGEND_OBS, LEGEND_PREVIEW_DIM,
    LEGEND_V2_OBS, LEGEND_V3_OBS, LEGEND_V4_OBS, LEGEND_V5_OBS, LegendBatch, LegendPhase,
};
use crate::{ACTION_COUNT, Step, StepError};
use std::{panic::AssertUnwindSafe, panic::catch_unwind, ptr, slice};

const ACTIONS: usize = ACTION_COUNT + 1;

pub(super) struct LegendHandle {
    pub(super) batch: LegendBatch,
    obs_width: usize,
    actions: Vec<Option<u16>>,
    results: Vec<Option<Result<(), StepError>>>,
    seeds: Vec<Option<u64>>,
}

impl LegendHandle {
    fn len(&self) -> usize {
        self.seeds.len()
    }
    #[inline]
    fn widths(&self) -> (usize, usize) {
        let ac = match self.obs_width {
            LEGEND_OBS => ACTIONS,
            LEGEND_FULL_OBS | LEGEND_V5_OBS | LEGEND_V4_OBS => LEGEND_FULL_ACTIONS,
            _ => usize::from(LEGEND_CAST_SUMMON),
        };
        (self.obs_width, ac)
    }
    fn reset(&mut self, mask: &[u8], seeds: &[u64]) -> i32 {
        for ((slot, &sel), &seed) in self.seeds.iter_mut().zip(mask).zip(seeds) {
            *slot = (sel != 0).then_some(seed);
        }
        self.batch.reset_selected(&self.seeds).map_or(-1, |()| 0)
    }
    fn observe(&self, obs: &mut [i16], mask: &mut [u8]) {
        let (ow, ac) = self.widths();
        self.batch.observe_into(obs, mask, ow, ac);
    }
    fn step(
        &mut self,
        actions: &[i32],
        result: &mut [i8],
        obs: &mut [i16],
        mask: &mut [u8],
    ) -> i32 {
        let (ow, ac) = self.widths();
        for (slot, &a) in self.actions.iter_mut().zip(actions) {
            *slot = decode_action(a).map(|id| if usize::from(id) < ac { id } else { u16::MAX });
        }
        if self
            .batch
            .step_and_observe(&self.actions, &mut self.results, obs, mask, ow, ac)
            .is_err()
        {
            return -1;
        }
        for ((env, status), row) in self
            .batch
            .environments()
            .iter()
            .zip(&self.results)
            .zip(result.chunks_exact_mut(RESULT))
        {
            row.copy_from_slice(&outcome_row(status.map(|o| {
                o.map(|()| {
                    let reward = match env.phase() {
                        LegendPhase::Victory => 1,
                        LegendPhase::Defeat => -1,
                        _ => 0,
                    };
                    Step {
                        reward,
                        terminated: reward != 0,
                        truncated: false,
                    }
                })
            })));
        }
        0
    }
}

#[unsafe(no_mangle)]
extern "C" fn astrals_v1_legend_layout() -> u32 {
    (1 << 24) | ((LEGEND_OBS as u32) << 16) | ((ACTIONS as u32) << 8) | RESULT as u32
}

#[unsafe(no_mangle)]
unsafe extern "C" fn astrals_v1_legend_create(
    seeds: *const u64,
    count: usize,
    workers: usize,
) -> *mut LegendHandle {
    unsafe { create(seeds, count, workers, LEGEND_OBS) }
}

macro_rules! legend_abi_v64 {
    ($($layout:ident, $create:ident, $ver:expr, $obs:expr, $act:expr);+ $(;)?) => {
        $(
            #[unsafe(no_mangle)]
            extern "C" fn $layout() -> u64 {
                (($ver as u64) << 48) | (($obs as u64) << 32) | (($act as u64) << 16) | RESULT as u64
            }
            #[unsafe(no_mangle)]
            unsafe extern "C" fn $create(seeds: *const u64, count: usize, workers: usize) -> *mut LegendHandle {
                unsafe { create(seeds, count, workers, $obs) }
            }
        )+
    };
}

legend_abi_v64! {
    astrals_v2_legend_layout, astrals_v2_legend_create, 2, LEGEND_V2_OBS, LEGEND_CAST_SUMMON;
    astrals_v3_legend_layout, astrals_v3_legend_create, 3, LEGEND_V3_OBS, LEGEND_CAST_SUMMON;
    astrals_v4_legend_layout, astrals_v4_legend_create, 4, LEGEND_V4_OBS, LEGEND_FULL_ACTIONS;
    astrals_v5_legend_layout, astrals_v5_legend_create, 5, LEGEND_V5_OBS, LEGEND_FULL_ACTIONS;
    astrals_v6_legend_layout, astrals_v6_legend_create, 6, LEGEND_FULL_OBS, LEGEND_FULL_ACTIONS;
}

#[unsafe(no_mangle)]
extern "C" fn astrals_v7_legend_layout() -> u64 {
    ((7u64) << 48)
        | ((LEGEND_FULL_OBS as u64) << 32)
        | ((LEGEND_FULL_ACTIONS as u64) << 16)
        | RESULT as u64
}

#[unsafe(no_mangle)]
unsafe extern "C" fn astrals_v7_legend_create(
    seeds: *const u64,
    count: usize,
    workers: usize,
) -> *mut LegendHandle {
    unsafe { create_random(seeds, count, workers) }
}

/// Wrap campaigns that already exist (for example decoded from snapshots).
pub(super) fn create_from_campaigns(
    campaigns: Vec<crate::legend::LegendCampaign>,
    workers: usize,
) -> *mut LegendHandle {
    let count = campaigns.len();
    match LegendBatch::from_campaigns(campaigns, workers) {
        Ok(batch) => Box::into_raw(Box::new(LegendHandle {
            batch,
            obs_width: LEGEND_FULL_OBS,
            actions: vec![None; count],
            results: vec![None; count],
            seeds: vec![None; count],
        })),
        Err(_) => ptr::null_mut(),
    }
}

unsafe fn create_random(seeds: *const u64, count: usize, workers: usize) -> *mut LegendHandle {
    if seeds.is_null()
        || count == 0
        || count > isize::MAX as usize / (2 * LEGEND_FULL_OBS)
        || workers == 0
    {
        return ptr::null_mut();
    }
    catch_unwind(AssertUnwindSafe(|| {
        let seeds = unsafe { slice::from_raw_parts(seeds, count) };
        let batch = LegendBatch::full_unlock_random(seeds, workers).ok()?;
        Some(Box::into_raw(Box::new(LegendHandle {
            batch,
            obs_width: LEGEND_FULL_OBS,
            actions: vec![None; count],
            results: vec![None; count],
            seeds: vec![None; count],
        })))
    }))
    .ok()
    .flatten()
    .unwrap_or(ptr::null_mut())
}

unsafe fn create(
    seeds: *const u64,
    count: usize,
    workers: usize,
    obs_width: usize,
) -> *mut LegendHandle {
    if seeds.is_null()
        || count == 0
        || count > isize::MAX as usize / (2 * obs_width)
        || workers == 0
    {
        return ptr::null_mut();
    }
    catch_unwind(AssertUnwindSafe(|| {
        let seeds = unsafe { slice::from_raw_parts(seeds, count) };
        let batch = if obs_width != LEGEND_OBS {
            LegendBatch::full_unlock(seeds, workers)
        } else {
            LegendBatch::new(seeds, workers)
        }
        .ok()?;
        Some(Box::into_raw(Box::new(LegendHandle {
            batch,
            obs_width,
            actions: vec![None; count],
            results: vec![None; count],
            seeds: vec![None; count],
        })))
    }))
    .ok()
    .flatten()
    .unwrap_or(ptr::null_mut())
}

/// Query the frozen teacher on selected live slots without advancing them.
#[unsafe(no_mangle)]
unsafe extern "C" fn astrals_v7_legend_teacher_actions(
    handle: *const LegendHandle,
    count: usize,
    selected: *const u8,
    decisions: *const u32,
    battle_actions: *const u32,
    out: *mut i32,
) -> i32 {
    guarded(|| {
        let Some(handle) = (unsafe { handle.as_ref() }) else {
            return -1;
        };
        if count != handle.len()
            || handle.obs_width != LEGEND_FULL_OBS
            || selected.is_null()
            || decisions.is_null()
            || battle_actions.is_null()
            || out.is_null()
        {
            return -1;
        }
        unsafe {
            handle.batch.teacher_actions(
                slice::from_raw_parts(selected, count),
                slice::from_raw_parts(decisions, count),
                slice::from_raw_parts(battle_actions, count),
                slice::from_raw_parts_mut(out, count),
            );
        }
        0
    })
}

/// Compare two legal actions with a common future sample on campaign copies.
#[unsafe(no_mangle)]
unsafe extern "C" fn astrals_v7_legend_paired_battle_rollouts(
    handle: *const LegendHandle,
    count: usize,
    slot: usize,
    first: u16,
    second: u16,
    sample_seed: u64,
    max_steps: u32,
    out: *mut i32,
) -> i32 {
    guarded(|| {
        let Some(handle) = (unsafe { handle.as_ref() }) else {
            return -1;
        };
        if count != handle.len() || handle.obs_width != LEGEND_FULL_OBS || out.is_null() {
            return -1;
        }
        let Some([(first_result, first_steps), (second_result, second_steps)]) = handle
            .batch
            .paired_battle_rollouts(slot, [first, second], sample_seed, max_steps)
        else {
            return -1;
        };
        unsafe {
            slice::from_raw_parts_mut(out, 4).copy_from_slice(&[
                i32::from(first_result),
                first_steps as i32,
                i32::from(second_result),
                second_steps as i32,
            ]);
        }
        0
    })
}

/// Compare many pairs of legal actions in parallel across Rayon workers.
#[unsafe(no_mangle)]
unsafe extern "C" fn astrals_v7_legend_paired_battle_rollouts_batch(
    handle: *const LegendHandle,
    count: usize,
    n_pairs: usize,
    slots: *const u32,
    first: *const u16,
    second: *const u16,
    sample_seeds: *const u64,
    max_steps: *const u32,
    out: *mut i32,
) -> i32 {
    guarded(|| {
        let Some(handle) = (unsafe { handle.as_ref() }) else {
            return -1;
        };
        if count != handle.len() || handle.obs_width != LEGEND_FULL_OBS {
            return -1;
        }
        if n_pairs == 0 {
            return 0;
        }
        if slots.is_null()
            || first.is_null()
            || second.is_null()
            || sample_seeds.is_null()
            || max_steps.is_null()
            || out.is_null()
        {
            return -1;
        }
        let ok = unsafe {
            handle.batch.paired_battle_rollouts_batch(
                slice::from_raw_parts(slots, n_pairs),
                slice::from_raw_parts(first, n_pairs),
                slice::from_raw_parts(second, n_pairs),
                slice::from_raw_parts(sample_seeds, n_pairs),
                slice::from_raw_parts(max_steps, n_pairs),
                slice::from_raw_parts_mut(out, n_pairs * 4),
            )
        };
        if ok { 0 } else { -1 }
    })
}

/// Advance all selected in-battle slots through their current battle with the frozen teacher.
#[unsafe(no_mangle)]
unsafe extern "C" fn astrals_v7_legend_advance_teacher_battles(
    handle: *mut LegendHandle,
    count: usize,
    selected: *const u8,
    decisions: *mut u32,
    battle_actions: *mut u32,
    max_decisions: u32,
    max_battle_actions: u32,
    obs_out: *mut i16,
    legal_packed_out: *mut u8,
    actions_out: *mut i16,
    steps_out: *mut u32,
    results_out: *mut i8,
) -> i32 {
    guarded(|| {
        let Some(handle) = (unsafe { handle.as_mut() }) else {
            return -1;
        };
        let cap = max_battle_actions as usize;
        let packed_w = LEGEND_FULL_ACTIONS.div_ceil(8);
        if count != handle.len()
            || handle.obs_width != LEGEND_FULL_OBS
            || cap == 0
            || selected.is_null()
            || decisions.is_null()
            || battle_actions.is_null()
            || obs_out.is_null()
            || legal_packed_out.is_null()
            || actions_out.is_null()
            || steps_out.is_null()
            || results_out.is_null()
        {
            return -1;
        }
        let ok = unsafe {
            handle.batch.advance_teacher_battles(
                slice::from_raw_parts(selected, count),
                slice::from_raw_parts_mut(decisions, count),
                slice::from_raw_parts_mut(battle_actions, count),
                max_decisions,
                max_battle_actions,
                slice::from_raw_parts_mut(obs_out, count * cap * LEGEND_FULL_OBS),
                slice::from_raw_parts_mut(legal_packed_out, count * cap * packed_w),
                slice::from_raw_parts_mut(actions_out, count * cap),
                slice::from_raw_parts_mut(steps_out, count),
                slice::from_raw_parts_mut(results_out, count * RESULT),
            )
        };
        if ok { 0 } else { -1 }
    })
}

/// Compute 1-step deterministic public-information battle action previews for every slot.
#[unsafe(no_mangle)]
unsafe extern "C" fn astrals_legend_batch_battle_previews(
    handle: *const LegendHandle,
    out_preview: *mut i16,
    out_len: usize,
) -> i32 {
    guarded(|| {
        let Some(handle) = (unsafe { handle.as_ref() }) else {
            return -1;
        };
        let expected = handle.len() * LEGEND_FULL_ACTIONS * LEGEND_PREVIEW_DIM;
        if handle.obs_width != LEGEND_FULL_OBS || out_preview.is_null() || out_len != expected {
            return -1;
        }
        let ok = unsafe {
            handle
                .batch
                .battle_previews_into(None, slice::from_raw_parts_mut(out_preview, out_len))
        };
        if ok { 0 } else { -1 }
    })
}

/// Compute 1-step deterministic battle action previews only for slots where `active[slot] != 0`.
#[unsafe(no_mangle)]
unsafe extern "C" fn astrals_legend_batch_battle_previews_masked(
    handle: *const LegendHandle,
    active: *const u8,
    count: usize,
    out_preview: *mut i16,
    out_len: usize,
) -> i32 {
    guarded(|| {
        let Some(handle) = (unsafe { handle.as_ref() }) else {
            return -1;
        };
        let expected = handle.len() * LEGEND_FULL_ACTIONS * LEGEND_PREVIEW_DIM;
        if count != handle.len()
            || handle.obs_width != LEGEND_FULL_OBS
            || active.is_null()
            || out_preview.is_null()
            || out_len != expected
        {
            return -1;
        }
        let ok = unsafe {
            handle.batch.battle_previews_into(
                Some(slice::from_raw_parts(active, count)),
                slice::from_raw_parts_mut(out_preview, out_len),
            )
        };
        if ok { 0 } else { -1 }
    })
}

/// Total accumulated teacher search expansions for this batch.
#[unsafe(no_mangle)]
unsafe extern "C" fn astrals_v7_legend_teacher_expansions(handle: *const LegendHandle) -> u64 {
    match unsafe { handle.as_ref() } {
        Some(handle) => handle.batch.search_expansions(),
        None => 0,
    }
}

ffi_handle_ops!(
    LegendHandle,
    astrals_v1_legend_destroy,
    astrals_v1_legend_reset,
    astrals_v1_legend_observe,
    astrals_v1_legend_step
);
