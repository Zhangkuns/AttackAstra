use super::{RESULT, decode_action, guarded, outcome_row};
use crate::legend::{
    LEGEND_CAST_SUMMON, LEGEND_FULL_ACTIONS, LEGEND_FULL_OBS, LEGEND_OBS, LEGEND_V2_OBS,
    LEGEND_V3_OBS, LEGEND_V4_OBS, LEGEND_V5_OBS, LegendBatch, LegendPhase,
};
use crate::{ACTION_COUNT, Step, StepError};
use std::{panic::AssertUnwindSafe, panic::catch_unwind, ptr, slice};

const ACTIONS: usize = ACTION_COUNT + 1;

struct LegendHandle {
    batch: LegendBatch,
    obs_width: usize,
    actions: Vec<Option<u16>>,
    results: Vec<Option<Result<(), StepError>>>,
    seeds: Vec<Option<u64>>,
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
    ($layout:ident, $create:ident, $ver:expr, $obs:expr, $act:expr) => {
        #[unsafe(no_mangle)]
        extern "C" fn $layout() -> u64 {
            (($ver as u64) << 48) | (($obs as u64) << 32) | (($act as u64) << 16) | RESULT as u64
        }

        #[unsafe(no_mangle)]
        unsafe extern "C" fn $create(
            seeds: *const u64,
            count: usize,
            workers: usize,
        ) -> *mut LegendHandle {
            unsafe { create(seeds, count, workers, $obs) }
        }
    };
}

legend_abi_v64!(
    astrals_v2_legend_layout,
    astrals_v2_legend_create,
    2,
    LEGEND_V2_OBS,
    LEGEND_CAST_SUMMON
);
legend_abi_v64!(
    astrals_v3_legend_layout,
    astrals_v3_legend_create,
    3,
    LEGEND_V3_OBS,
    LEGEND_CAST_SUMMON
);
legend_abi_v64!(
    astrals_v4_legend_layout,
    astrals_v4_legend_create,
    4,
    LEGEND_V4_OBS,
    LEGEND_FULL_ACTIONS
);
legend_abi_v64!(
    astrals_v5_legend_layout,
    astrals_v5_legend_create,
    5,
    LEGEND_V5_OBS,
    LEGEND_FULL_ACTIONS
);
legend_abi_v64!(
    astrals_v6_legend_layout,
    astrals_v6_legend_create,
    6,
    LEGEND_FULL_OBS,
    LEGEND_FULL_ACTIONS
);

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

#[unsafe(no_mangle)]
unsafe extern "C" fn astrals_v1_legend_destroy(handle: *mut LegendHandle) {
    if !handle.is_null() {
        guarded(|| {
            drop(unsafe { Box::from_raw(handle) });
            0
        });
    }
}

#[unsafe(no_mangle)]
unsafe extern "C" fn astrals_v1_legend_reset(
    handle: *mut LegendHandle,
    count: usize,
    mask: *const u8,
    seeds: *const u64,
) -> i32 {
    guarded(|| {
        let Some(handle) = (unsafe { handle.as_mut() }) else {
            return -1;
        };
        if count != handle.seeds.len() || mask.is_null() || seeds.is_null() {
            return -1;
        }
        let mask = unsafe { slice::from_raw_parts(mask, count) };
        let seeds = unsafe { slice::from_raw_parts(seeds, count) };
        for ((slot, &selected), &seed) in handle.seeds.iter_mut().zip(mask).zip(seeds) {
            *slot = (selected != 0).then_some(seed);
        }
        handle
            .batch
            .reset_selected(&handle.seeds)
            .map_or(-1, |()| 0)
    })
}

impl LegendHandle {
    #[inline]
    fn widths(&self) -> (usize, usize) {
        let actions = match self.obs_width {
            LEGEND_OBS => ACTIONS,
            LEGEND_FULL_OBS | LEGEND_V5_OBS | LEGEND_V4_OBS => LEGEND_FULL_ACTIONS,
            _ => usize::from(LEGEND_CAST_SUMMON),
        };
        (self.obs_width, actions)
    }
}

#[unsafe(no_mangle)]
unsafe extern "C" fn astrals_v1_legend_observe(
    handle: *mut LegendHandle,
    count: usize,
    obs: *mut i16,
    mask: *mut u8,
) -> i32 {
    guarded(|| {
        let Some(handle) = (unsafe { handle.as_ref() }) else {
            return -1;
        };
        if count != handle.seeds.len() || obs.is_null() || mask.is_null() {
            return -1;
        }
        let (obs_width, action_count) = handle.widths();
        let obs = unsafe { slice::from_raw_parts_mut(obs, count * obs_width) };
        let mask = unsafe { slice::from_raw_parts_mut(mask, count * action_count) };
        handle
            .batch
            .observe_into(obs, mask, obs_width, action_count);
        0
    })
}

#[unsafe(no_mangle)]
unsafe extern "C" fn astrals_v1_legend_step(
    handle: *mut LegendHandle,
    count: usize,
    actions: *const i32,
    result: *mut i8,
    obs: *mut i16,
    mask: *mut u8,
) -> i32 {
    guarded(|| {
        let Some(handle) = (unsafe { handle.as_mut() }) else {
            return -1;
        };
        if count != handle.seeds.len()
            || actions.is_null()
            || result.is_null()
            || obs.is_null()
            || mask.is_null()
        {
            return -1;
        }
        let actions = unsafe { slice::from_raw_parts(actions, count) };
        let result = unsafe { slice::from_raw_parts_mut(result, count * RESULT) };
        let (obs_width, action_count) = handle.widths();
        let obs = unsafe { slice::from_raw_parts_mut(obs, count * obs_width) };
        let mask = unsafe { slice::from_raw_parts_mut(mask, count * action_count) };
        for (slot, &action) in handle.actions.iter_mut().zip(actions) {
            *slot = decode_action(action).map(|id| {
                if usize::from(id) < action_count {
                    id
                } else {
                    u16::MAX
                }
            });
        }
        if handle
            .batch
            .step_and_observe(
                &handle.actions,
                &mut handle.results,
                obs,
                mask,
                obs_width,
                action_count,
            )
            .is_err()
        {
            return -1;
        }
        for ((env, status), row) in handle
            .batch
            .environments()
            .iter()
            .zip(&handle.results)
            .zip(result.chunks_exact_mut(RESULT))
        {
            row.copy_from_slice(&outcome_row(status.map(|outcome| {
                outcome.map(|()| {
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
    })
}
