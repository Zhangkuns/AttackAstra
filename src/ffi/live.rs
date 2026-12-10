use crate::legend::{
    LEGEND_FULL_ACTIONS, LEGEND_FULL_OBS, LEGEND_PREVIEW_DIM, LegendCampaign, LivePosition,
    LiveUnit,
};
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::atomic::{AtomicI32, Ordering};
use std::{ptr, slice};

/// ABI v8: build a read-only campaign around a position a live game is in, then
/// encode its observation and legal mask.
///
/// Why this is separate from `astrals_v8_legend_obs_from_snapshot`
/// --------------------------------------------------------------
/// That entry point decodes a *snapshot*, whose contract is "this is exactly a
/// position this simulator produced": `restore` recomputes the encounter route from
/// `campaign.seed` and rejects a board the route does not select. A running game
/// builds its own route with its own RNG, so its (seed, scenario) pairs legitimately
/// differ and no client-written snapshot can ever validate. This entry point exists
/// for that case and nothing else. It is read-only: the handle it returns cannot be
/// stepped through this module, and the encoder is the same
/// `write_full_observation` the rest of the crate uses, so there is still exactly
/// one definition of the 448-field layout.
///
/// Buffer layout (all little-endian, all required)
/// ----------------------------------------------
/// ```text
///   header      24 bytes: magic 8, version u16, obs_width u16, unit_count u16,
///                reserved u16, scenario_index u16, encounter_index u16,
///                turn u16, leader u16, minions_per_turn u16, minion_job_present u16,
///                minion_job_code u16, blocked u32
///   units       12 bytes each, `unit_count` of them:
///                job_code u8, tile u8, health u16, max_health u16, used u8,
///                padding 5
///   party       3 x job_code u8  (one champion per role, in role order)
/// ```
///
/// Returns `0` on success. On any rejection nothing is written and
/// `astrals_v8_legend_last_error()` explains why:
/// `-1` bad argument, `-4` a buffer the constructor refused (unknown job id, a tile
/// off the board, two living units on one tile, a roster not in role order),
/// `-6` a unit count above the format's capacity.
///
/// `preview_out` may be null. When it is non-null the caller promises room for
/// `LEGEND_FULL_ACTIONS * LEGEND_PREVIEW_DIM` `i16`s and receives the same one-step
/// previews `astrals_legend_batch_battle_previews` writes: the constructor builds a
/// real `LegendBattle` around the reported units, so the previews are simulated, not
/// inferred from the observation.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn astrals_v8_legend_obs_from_live(
    header: *const u8,
    header_len: usize,
    units: *const u8,
    units_len: usize,
    party: *const u8,
    extra: *const u8,
    extra_len: usize,
    obs_out: *mut i16,
    mask_out: *mut u8,
    preview_out: *mut i16,
) -> i32 {
    guard(|| {
        if header.is_null()
            || units.is_null()
            || party.is_null()
            || obs_out.is_null()
            || mask_out.is_null()
            || header_len != LIVE_HEADER_LEN
            || units_len % LIVE_UNIT_LEN != 0
        {
            return fail(ERR_BAD_ARGUMENT);
        }
        // SAFETY: the caller promises `header_len`/`units_len`/3 readable bytes at the
        // three pointers and room for one observation row plus a packed mask.
        let header = unsafe { slice::from_raw_parts(header, header_len) };
        let units_raw = unsafe { slice::from_raw_parts(units, units_len) };
        let party_raw = unsafe { slice::from_raw_parts(party, 3) };
        if read_u64(header, 0) != LIVE_MAGIC {
            return fail(ERR_BAD_ARGUMENT);
        }
        if read_u16(header, 8) != LIVE_VERSION {
            return fail(ERR_BAD_ARGUMENT);
        }
        if read_u16(header, 10) != LEGEND_FULL_OBS as u16 {
            return fail(ERR_BAD_ARGUMENT);
        }
        let unit_count = usize::from(read_u16(header, 12));
        if units_len != unit_count * LIVE_UNIT_LEN {
            return fail(ERR_BAD_ARGUMENT);
        }
        if unit_count > LIVE_UNIT_CAP {
            return fail(ERR_CAPACITY);
        }
        let scenario_index = read_u16(header, 16);
        let encounter_index = usize::from(read_u16(header, 18));
        if encounter_index >= 12 {
            return fail(ERR_BAD_ARGUMENT);
        }
        let turn = read_u16(header, 20);
        let leader = usize::from(read_u16(header, 22));
        if leader >= 3 {
            return fail(ERR_BAD_ARGUMENT);
        }
        // The seeded fields sit past the units block so a caller that only knows the
        // position (not the run) can leave them zero.
        let seed = read_u64(header, 24);
        let xp = read_u32(header, 32);
        let minions_per_turn = read_u16(header, 36) as u8;
        let minion_job_present = read_u16(header, 38) != 0;
        let minion_job_code = read_u16(header, 40);
        let blocked = read_u32(header, 44);

        // Unit records: the job id is resolved from the discriminator so the client
        // never has to mirror the catalog's string table, and the enum's numbering is
        // the same one the snapshot format freezes.
        let mut resolved = Vec::with_capacity(unit_count);
        for record in units_raw.chunks_exact(LIVE_UNIT_LEN) {
            let code = record[0];
            let job_id = match crate::legend::job_id_for_code(code) {
                Some(id) => id,
                None => return fail(ERR_BAD_BUFFER),
            };
            resolved.push(LiveUnit {
                job_id,
                tile: record[1],
                health: read_u16(record, 2),
                max_health: read_u16(record, 4),
                used: record[6] != 0,
                // The record's spare bytes carry the revenge counter, which the
                // observation's tile-modifier block reads: `[mark, revenge, damage_up,
                // damage_down, activated]` per tile, and a live unit that has been hit
                // can genuinely hold a nonzero revenge.
                revenge: read_u16(record, 8),
            });
        }
        let mut party_jobs = [""; 3];
        for (slot, code) in party_raw.iter().copied().enumerate() {
            match crate::legend::job_id_for_code(code) {
                Some(id) => party_jobs[slot] = id,
                None => return fail(ERR_BAD_BUFFER),
            }
        }

        // The party block of the observation also reads the summon codes and the
        // equipped passive pairs. A client that can see the party card reports them in
        // `extra`; an absent `extra` (null pointer) means "the client did not report
        // them", which is honest for a battle-only capture and is what makes the
        // comparison in `tests/legend_live.rs` meaningful when they *are* supplied.
        let mut summon_codes = [[0i16; 4]; 3];
        let mut equipped_pairs: Vec<(i16, i16)> = Vec::new();
        let mut scroll_codes = [0i16; 4];
        if !extra.is_null() {
            if extra_len != LIVE_EXTRA_LEN {
                return fail(ERR_BAD_ARGUMENT);
            }
            let extra = unsafe { slice::from_raw_parts(extra, extra_len) };
            for champion in 0..3 {
                for slot in 0..4 {
                    let at = champion * 8 + slot * 2;
                    summon_codes[champion][slot] = read_u16(extra, at) as i16;
                }
            }
            let count = usize::from(read_u16(extra, 24)).min(24);
            for i in 0..count {
                let at = 26 + i * 2;
                // Codes, not catalog indices: the same numbering the observation's
                // party block carries, so the client passes what it can see.
                equipped_pairs.push((
                    read_u16(extra, at) as i16,
                    read_u16(extra, at + 1) as i16,
                ));
            }
            // Four scroll-slot spell codes follow the pairs, then padding.
            for slot in 0..4 {
                scroll_codes[slot] = read_u16(extra, 26 + 24 * 2 + slot * 2) as i16;
            }
        }

        let position = LivePosition {
            scenario_index,
            units: &resolved,
            encounter_index,
            turn,
            blocked,
            party_jobs,
            leader,
            seed,
            xp,
            minion_job_code: minion_job_present.then_some(minion_job_code as u8),
            minions_per_turn,
            summon_codes,
            equipped: &equipped_pairs,
            scroll_codes,
        };
        let Some(campaign) = LegendCampaign::from_live(position) else {
            return fail(ERR_BAD_BUFFER);
        };
        let mut obs = [0i16; LEGEND_FULL_OBS];
        campaign.write_full_observation(&mut obs);
        let mut packed = [0u8; PACKED_MASK_LEN];
        campaign.write_packed_mask_msb(&mut packed);
        // SAFETY: the caller promises room for one row of each.
        unsafe {
            ptr::copy_nonoverlapping(obs.as_ptr(), obs_out, LEGEND_FULL_OBS);
            ptr::copy_nonoverlapping(packed.as_ptr(), mask_out, PACKED_MASK_LEN);
        }
        if !preview_out.is_null() {
            let mut preview = vec![0i16; LEGEND_FULL_ACTIONS * LEGEND_PREVIEW_DIM];
            campaign.write_battle_previews(&mut preview);
            // SAFETY: the caller promises room for the whole preview block.
            unsafe {
                ptr::copy_nonoverlapping(
                    preview.as_ptr(),
                    preview_out,
                    LEGEND_FULL_ACTIONS * LEGEND_PREVIEW_DIM,
                );
            }
        }
        LAST_ERROR.store(0, Ordering::Relaxed);
        0
    })
}

/// Bytes per packed legal-mask row (74 for 592 actions); the same convention
/// `astrals_v8_legend_obs_from_snapshot` writes.
const PACKED_MASK_LEN: usize = LEGEND_FULL_ACTIONS.div_ceil(8);
const LIVE_MAGIC: u64 = u64::from_le_bytes(*b"ASTRLIVE");
const LIVE_VERSION: u16 = 1;
const LIVE_HEADER_LEN: usize = 48;
const LIVE_UNIT_LEN: usize = 12;
/// Optional party-visible block: 3 x 4 summon codes (`i16`), then a `u16` pair count
/// and that many `(owner u8, passive index u8)` pairs, up to 24.
const LIVE_EXTRA_LEN: usize = 26 + 24 * 2 + 4 * 2;
/// Same bound the snapshot format allocates.
const LIVE_UNIT_CAP: usize = 128;

const ERR_BAD_ARGUMENT: i32 = -1;
const ERR_BAD_BUFFER: i32 = -4;
const ERR_CAPACITY: i32 = -6;

static LAST_ERROR: AtomicI32 = AtomicI32::new(0);

fn fail(code: i32) -> i32 {
    LAST_ERROR.store(code, Ordering::Relaxed);
    code
}

fn guard(call: impl FnOnce() -> i32) -> i32 {
    catch_unwind(AssertUnwindSafe(call)).unwrap_or_else(|_| fail(ERR_BAD_BUFFER))
}

fn read_u16(buf: &[u8], at: usize) -> u16 {
    buf.get(at..at + 2)
        .and_then(|s| s.try_into().ok())
        .map_or(0, u16::from_le_bytes)
}

fn read_u32(buf: &[u8], at: usize) -> u32 {
    buf.get(at..at + 4)
        .and_then(|s| s.try_into().ok())
        .map_or(0, u32::from_le_bytes)
}

fn read_u64(buf: &[u8], at: usize) -> u64 {
    buf.get(at..at + 8)
        .and_then(|s| s.try_into().ok())
        .map_or(0, u64::from_le_bytes)
}
