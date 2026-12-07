//! Version 1 C interface used by the local Python wrapper. Buffers are native-endian.
mod legend;
use crate::batch::Batch;
use crate::camp::{self, Camp};
use crate::{ACTION_COUNT, Step, StepError, TILE_COUNT, UNIT_COUNT, squire_maps};
use rayon::prelude::*;
use std::{panic::AssertUnwindSafe, panic::catch_unwind, ptr, slice};

const OBS: usize = 4 + 4 * UNIT_COUNT;
const FIRE_OBS: usize = OBS + 4;
const RESULT: usize = 4;
type StepSlot = Option<Result<Step, StepError>>;

fn outcome_row(status: StepSlot) -> [i8; RESULT] {
    match status {
        Some(Ok(s)) => [s.reward, i8::from(s.terminated), i8::from(s.truncated), 0],
        None => [0, 0, 0, 1],
        Some(Err(StepError::IllegalAction(_))) => [0, 0, 0, 2],
        Some(Err(StepError::EpisodeOver)) => [0, 0, 0, 3],
    }
}

fn decode_action(id: i32) -> Option<u16> {
    (id != -1).then(|| u16::try_from(id).unwrap_or(u16::MAX))
}

fn guarded(f: impl FnOnce() -> i32) -> i32 {
    catch_unwind(AssertUnwindSafe(f)).unwrap_or(-2)
}

macro_rules! ffi_destroy {
    ($name:ident, $ty:ty) => {
        #[unsafe(no_mangle)]
        unsafe extern "C" fn $name(handle: *mut $ty) {
            if !handle.is_null() {
                guarded(|| {
                    drop(unsafe { Box::from_raw(handle) });
                    0
                });
            }
        }
    };
}
pub(crate) use ffi_destroy;

struct Handle {
    batch: Batch,
    obs_size: usize,
    actions: Vec<Option<u16>>,
    results: Vec<StepSlot>,
    seeds: Vec<Option<u64>>,
}

#[unsafe(no_mangle)]
extern "C" fn astrals_v1_layout() -> u32 {
    (1 << 24) | ((OBS as u32) << 16) | ((ACTION_COUNT as u32) << 8) | RESULT as u32
}
#[unsafe(no_mangle)]
extern "C" fn astrals_v1_fire_obs_size() -> usize {
    FIRE_OBS
}
#[unsafe(no_mangle)]
extern "C" fn astrals_v1_squire_map_count() -> usize {
    squire_maps().len()
}

#[unsafe(no_mangle)]
unsafe extern "C" fn astrals_v1_squire_tiles(map: usize, tiles: *mut i8) -> i32 {
    guarded(|| {
        let Some(map) = squire_maps().get(map).filter(|_| !tiles.is_null()) else {
            return -1;
        };
        let tiles = unsafe { slice::from_raw_parts_mut(tiles, TILE_COUNT * 3) };
        let blocked = map.board.blocked_tiles();
        for (i, (row, [x, y])) in tiles.chunks_exact_mut(3).zip(map.board.coords).enumerate() {
            row.copy_from_slice(&[x, y, ((blocked >> i) & 1) as i8]);
        }
        0
    })
}

#[unsafe(no_mangle)]
unsafe extern "C" fn astrals_v1_create(
    seeds: *const u64,
    count: usize,
    workers: usize,
) -> *mut Handle {
    unsafe {
        create_with(seeds, count, workers, false, |s| {
            Batch::new(s, workers).ok()
        })
    }
}

#[unsafe(no_mangle)]
unsafe extern "C" fn astrals_v1_create_fire(
    seeds: *const u64,
    count: usize,
    workers: usize,
) -> *mut Handle {
    unsafe {
        create_with(seeds, count, workers, true, |s| {
            Batch::fire_waves(s, workers).ok()
        })
    }
}

#[unsafe(no_mangle)]
unsafe extern "C" fn astrals_v1_create_squire(
    seeds: *const u64,
    maps: *const u8,
    count: usize,
    workers: usize,
) -> *mut Handle {
    if maps.is_null() {
        return ptr::null_mut();
    }
    unsafe {
        create_with(seeds, count, workers, true, |s| {
            let m: Vec<_> = slice::from_raw_parts(maps, count)
                .iter()
                .map(|&i| usize::from(i))
                .collect();
            Batch::squire_ruins(s, &m, workers).ok()
        })
    }
}

unsafe fn create_with(
    seeds: *const u64,
    count: usize,
    workers: usize,
    fire: bool,
    factory: impl FnOnce(&[u64]) -> Option<Batch>,
) -> *mut Handle {
    if seeds.is_null() || count == 0 || count > isize::MAX as usize / ACTION_COUNT || workers == 0 {
        return ptr::null_mut();
    }
    catch_unwind(AssertUnwindSafe(|| {
        let batch = factory(unsafe { slice::from_raw_parts(seeds, count) })?;
        Some(Box::into_raw(Box::new(Handle {
            batch,
            obs_size: if fire { FIRE_OBS } else { OBS },
            actions: vec![None; count],
            results: vec![None; count],
            seeds: vec![None; count],
        })))
    }))
    .ok()
    .flatten()
    .unwrap_or(ptr::null_mut())
}

ffi_destroy!(astrals_v1_destroy, Handle);

#[unsafe(no_mangle)]
unsafe extern "C" fn astrals_v1_reset(
    handle: *mut Handle,
    count: usize,
    mask: *const u8,
    seeds: *const u64,
) -> i32 {
    guarded(|| {
        let Some(h) = (unsafe { handle.as_mut() }) else {
            return -1;
        };
        if count != h.seeds.len() || mask.is_null() || seeds.is_null() {
            return -1;
        }
        let (mask, seeds) = unsafe {
            (
                slice::from_raw_parts(mask, count),
                slice::from_raw_parts(seeds, count),
            )
        };
        for ((slot, &r), &s) in h.seeds.iter_mut().zip(mask).zip(seeds) {
            *slot = (r != 0).then_some(s);
        }
        h.batch.reset(&h.seeds).expect("owned buffer length");
        0
    })
}

fn observe(h: &Handle, obs: &mut [i16], mask: &mut [u8]) {
    for ((env, row), allowed) in h
        .batch
        .envs()
        .iter()
        .zip(obs.chunks_exact_mut(h.obs_size))
        .zip(mask.chunks_exact_mut(ACTION_COUNT))
    {
        let state = env.observation();
        row[..4].copy_from_slice(&[
            state.0 as i16,
            state.1.into(),
            state.2 as i16,
            state.3 as i16,
        ]);
        for (out, unit) in row[4..].chunks_exact_mut(4).zip(state.4) {
            out.copy_from_slice(&unit);
        }
        if h.obs_size == FIRE_OBS {
            let mut out = row[OBS..].chunks_exact_mut(2);
            for ((t, hp), p) in env.wisps().zip(out.by_ref()) {
                p.copy_from_slice(&[i16::from(t), i16::from(hp)]);
            }
            for p in out {
                p.copy_from_slice(&[-1, 0]);
            }
        }
        allowed.fill(0);
        for id in env.legal_actions().iter() {
            allowed[id as usize] = 1;
        }
    }
}

#[unsafe(no_mangle)]
unsafe extern "C" fn astrals_v1_observe(
    handle: *mut Handle,
    count: usize,
    obs: *mut i16,
    mask: *mut u8,
) -> i32 {
    guarded(|| {
        let Some(h) = (unsafe { handle.as_ref() }) else {
            return -1;
        };
        if count != h.seeds.len() || obs.is_null() || mask.is_null() {
            return -1;
        }
        observe(
            h,
            unsafe { slice::from_raw_parts_mut(obs, count * h.obs_size) },
            unsafe { slice::from_raw_parts_mut(mask, count * ACTION_COUNT) },
        );
        0
    })
}

#[unsafe(no_mangle)]
unsafe extern "C" fn astrals_v1_step(
    handle: *mut Handle,
    count: usize,
    actions: *const i32,
    result: *mut i8,
    obs: *mut i16,
    mask: *mut u8,
) -> i32 {
    guarded(|| {
        let Some(h) = (unsafe { handle.as_mut() }) else {
            return -1;
        };
        if count != h.actions.len()
            || actions.is_null()
            || result.is_null()
            || obs.is_null()
            || mask.is_null()
        {
            return -1;
        }
        for (dst, &id) in h
            .actions
            .iter_mut()
            .zip(unsafe { slice::from_raw_parts(actions, count) })
        {
            *dst = decode_action(id);
        }
        h.batch
            .step_into(&h.actions, &mut h.results)
            .expect("owned buffer lengths");
        let out = unsafe { slice::from_raw_parts_mut(result, count * RESULT) };
        for (row, &status) in out.chunks_exact_mut(RESULT).zip(&h.results) {
            row.copy_from_slice(&outcome_row(status));
        }
        observe(
            h,
            unsafe { slice::from_raw_parts_mut(obs, count * h.obs_size) },
            unsafe { slice::from_raw_parts_mut(mask, count * ACTION_COUNT) },
        );
        0
    })
}

struct CampHandle {
    slots: Vec<Camp>,
    pool: Option<rayon::ThreadPool>,
}

#[unsafe(no_mangle)]
extern "C" fn astrals_v1_camp_layout() -> u32 {
    (1 << 24) | ((camp::OBS as u32) << 16) | ((camp::ACTIONS as u32) << 8) | RESULT as u32
}

#[unsafe(no_mangle)]
unsafe extern "C" fn astrals_v1_camp_create(
    seeds: *const u64,
    count: usize,
    workers: usize,
) -> *mut CampHandle {
    if seeds.is_null() || count == 0 || count > isize::MAX as usize / camp::ACTIONS || workers == 0
    {
        return ptr::null_mut();
    }
    catch_unwind(|| {
        let seeds = unsafe { slice::from_raw_parts(seeds, count) };
        let pool = (workers.min(count) > 1)
            .then(|| {
                rayon::ThreadPoolBuilder::new()
                    .num_threads(workers.min(count))
                    .build()
            })
            .transpose()
            .ok()?;
        Some(Box::into_raw(Box::new(CampHandle {
            slots: seeds.iter().copied().map(Camp::curriculum).collect(),
            pool,
        })))
    })
    .ok()
    .flatten()
    .unwrap_or(ptr::null_mut())
}

ffi_destroy!(astrals_v1_camp_destroy, CampHandle);

#[unsafe(no_mangle)]
unsafe extern "C" fn astrals_v1_camp_reset(
    handle: *mut CampHandle,
    count: usize,
    mask: *const u8,
    seeds: *const u64,
) -> i32 {
    guarded(|| {
        let Some(h) = (unsafe { handle.as_mut() }) else {
            return -1;
        };
        if count != h.slots.len() || mask.is_null() || seeds.is_null() {
            return -1;
        }
        let (mask, seeds) = unsafe {
            (
                slice::from_raw_parts(mask, count),
                slice::from_raw_parts(seeds, count),
            )
        };
        let run = |((slot, &take), &seed): ((&mut Camp, &u8), &u64)| {
            if take != 0 {
                *slot = Camp::curriculum(seed);
            }
        };
        if let Some(pool) = &h.pool {
            pool.install(|| h.slots.par_iter_mut().zip(mask).zip(seeds).for_each(run));
        } else {
            h.slots.iter_mut().zip(mask).zip(seeds).for_each(run);
        }
        0
    })
}

fn camp_row(env: &Camp, obs: &mut [i16], mask: &mut [u8]) {
    obs.copy_from_slice(&env.observation());
    mask.fill(0);
    let mut bits = env.legal_mask();
    while bits != 0 {
        mask[bits.trailing_zeros() as usize] = 1;
        bits &= bits - 1;
    }
}

#[unsafe(no_mangle)]
unsafe extern "C" fn astrals_v1_camp_observe(
    handle: *mut CampHandle,
    count: usize,
    obs: *mut i16,
    mask: *mut u8,
) -> i32 {
    guarded(|| {
        let Some(h) = (unsafe { handle.as_ref() }) else {
            return -1;
        };
        if count != h.slots.len() || obs.is_null() || mask.is_null() {
            return -1;
        }
        let obs = unsafe { slice::from_raw_parts_mut(obs, count * camp::OBS) };
        let mask = unsafe { slice::from_raw_parts_mut(mask, count * camp::ACTIONS) };
        for ((slot, row), legal) in h
            .slots
            .iter()
            .zip(obs.chunks_exact_mut(camp::OBS))
            .zip(mask.chunks_exact_mut(camp::ACTIONS))
        {
            camp_row(slot, row, legal);
        }
        0
    })
}

#[unsafe(no_mangle)]
unsafe extern "C" fn astrals_v1_camp_step(
    handle: *mut CampHandle,
    count: usize,
    actions: *const i32,
    result: *mut i8,
    obs: *mut i16,
    mask: *mut u8,
) -> i32 {
    guarded(|| {
        let Some(h) = (unsafe { handle.as_mut() }) else {
            return -1;
        };
        if count != h.slots.len()
            || actions.is_null()
            || result.is_null()
            || obs.is_null()
            || mask.is_null()
        {
            return -1;
        }
        let actions = unsafe { slice::from_raw_parts(actions, count) };
        let result = unsafe { slice::from_raw_parts_mut(result, count * RESULT) };
        let obs = unsafe { slice::from_raw_parts_mut(obs, count * camp::OBS) };
        let mask = unsafe { slice::from_raw_parts_mut(mask, count * camp::ACTIONS) };
        let step = |slot: &mut Camp, id, res: &mut [i8], o: &mut [i16], m: &mut [u8]| {
            res.copy_from_slice(&outcome_row(decode_action(id).map(|a| slot.step(a))));
            camp_row(slot, o, m);
        };
        if let Some(pool) = &h.pool {
            pool.install(|| {
                h.slots
                    .par_iter_mut()
                    .zip(actions)
                    .zip(result.par_chunks_exact_mut(RESULT))
                    .zip(obs.par_chunks_exact_mut(camp::OBS))
                    .zip(mask.par_chunks_exact_mut(camp::ACTIONS))
                    .with_min_len(16)
                    .for_each(|((((s, &id), r), o), m)| step(s, id, r, o, m));
            });
        } else {
            for ((((s, &id), r), o), m) in h
                .slots
                .iter_mut()
                .zip(actions)
                .zip(result.chunks_exact_mut(RESULT))
                .zip(obs.chunks_exact_mut(camp::OBS))
                .zip(mask.chunks_exact_mut(camp::ACTIONS))
            {
                step(s, id, r, o, m);
            }
        }
        0
    })
}
