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
///   header      48 bytes: magic 8, version u16, obs_width u16, unit_count u16,
///                reserved u16, scenario_index u16, encounter_index u16,
///                turn u16, leader u16, seed u64, xp u32, minions_per_turn u16,
///                minion_job_present u16, minion_job_code u16, padding 2, blocked u32
///   units       12 bytes each, `unit_count` of them:
///                job_code u8, tile u8, health u16, max_health u16, used u8,
///                effective range u8 (0 unknown), revenge u16, flags u8
///                (bits 0..3 fatigue, ignore obstacles, confuse, latest mover), haste u8
///   party       3 x job_code u8  (one champion per role, in role order)
///   extra v2    12 summon u16s, pair count u16, 24 (owner u16, passive u16),
///               4 scroll u16s, 40 state i32s, 74 root mask bytes (MSB),
///               20 modifier i32s per unit, optional 10 wave i32s.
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
        if obs_out.is_null() || mask_out.is_null() {
            return fail(ERR_BAD_ARGUMENT);
        }
        let Some(description) = (unsafe {
            parse_description(header, header_len, units, units_len, party, extra, extra_len)
        }) else {
            return fail(ERR_BAD_BUFFER);
        };
        let Some(campaign) = description.build() else {
            return fail(ERR_BAD_BUFFER);
        };
        let mut obs = [0i16; LEGEND_FULL_OBS];
        campaign.write_full_observation(&mut obs);
        let mut packed = [0u8; PACKED_MASK_LEN];
        campaign.write_packed_mask_msb(&mut packed);
        for (byte, allowed) in packed.iter_mut().zip(description.root_mask) {
            *byte &= allowed;
        }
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

/// A live position parsed out of the flat wire format, owned.
///
/// Why this exists: two entry points now read the same description -- the encoder and the
/// Coach search -- and a second copy of the parsing is a second chance for them to
/// disagree about what the client sent. The owned form is what makes that possible:
/// `LivePosition` borrows its units, so it cannot outlive the decode that produced them.
struct Description {
    waves: Option<[i32; 10]>,
    state: Option<[i32; 40]>,
    modifiers: Vec<[i32; 20]>,
    root_mask: [u8; PACKED_MASK_LEN],
    units: Vec<LiveUnitOwned>,
    equipped: Vec<(i16, i16)>,
    scenario_index: u16,
    encounter_index: usize,
    turn: u16,
    blocked: u32,
    party_jobs: [&'static str; 3],
    leader: usize,
    seed: u64,
    xp: u32,
    minion_job_code: Option<u8>,
    minions_per_turn: u8,
    summon_codes: [[i16; 4]; 3],
    scroll_codes: [i16; 4],
}

/// A unit as the wire format carries it, with the job id resolved once at parse time.
struct LiveUnitOwned {
    job_id: &'static str,
    tile: u8,
    health: u16,
    max_health: u16,
    used: bool,
    revenge: u16,
    movement: [u8; 3],
}

impl Description {
    /// Build the campaign. `None` means the constructor refused the position, which is the
    /// same answer the encoder has always given for an impossible description.
    fn build(&self) -> Option<LegendCampaign> {
        let units: Vec<LiveUnit<'_>> = self
            .units
            .iter()
            .map(|unit| LiveUnit {
                job_id: unit.job_id,
                tile: unit.tile,
                health: unit.health,
                max_health: unit.max_health,
                used: unit.used,
                revenge: unit.revenge,
            })
            .collect();
        let mut campaign = LegendCampaign::from_live(LivePosition {
            scenario_index: self.scenario_index,
            units: &units,
            encounter_index: self.encounter_index,
            turn: self.turn,
            blocked: self.blocked,
            party_jobs: self.party_jobs,
            leader: self.leader,
            seed: self.seed,
            xp: self.xp,
            minion_job_code: self.minion_job_code,
            minions_per_turn: self.minions_per_turn,
            summon_codes: self.summon_codes,
            equipped: &self.equipped,
            scroll_codes: self.scroll_codes,
        })?;
        for (slot, unit) in self.units.iter().take(3).enumerate() {
            let [range, flags, haste] = unit.movement;
            campaign.set_live_movement(slot, range, flags, haste);
        }
        if let Some(state) = &self.state {
            if !campaign.restore_live_state(state, &self.modifiers) {
                return None;
            }
        }
        if let Some(waves) = &self.waves {
            if !campaign.set_live_waves(waves) {
                return None;
            }
        }
        Some(campaign)
    }
}

/// Decode the wire format both live entry points share.
///
/// # Safety
/// Each pointer must be readable for its stated length, `party` for 3 bytes, and `extra`
/// for `extra_len` bytes when non-null.
unsafe fn parse_description(
    header: *const u8,
    header_len: usize,
    units: *const u8,
    units_len: usize,
    party: *const u8,
    extra: *const u8,
    extra_len: usize,
) -> Option<Description> {
    if header.is_null()
        || units.is_null()
        || party.is_null()
        || header_len != LIVE_HEADER_LEN
        || units_len % LIVE_UNIT_LEN != 0
    {
        return None;
    }
    // SAFETY: the caller promises `header_len`/`units_len`/3 readable bytes.
    let header = unsafe { slice::from_raw_parts(header, header_len) };
    let units_raw = unsafe { slice::from_raw_parts(units, units_len) };
    let party_raw = unsafe { slice::from_raw_parts(party, 3) };
    let version = read_u16(header, 8);
    if read_u64(header, 0) != LIVE_MAGIC
        || !matches!(version, 1 | 2)
        || read_u16(header, 10) != LEGEND_FULL_OBS as u16
    {
        return None;
    }
    let unit_count = usize::from(read_u16(header, 12));
    if units_len != unit_count * LIVE_UNIT_LEN || unit_count > LIVE_UNIT_CAP {
        return None;
    }
    let encounter_index = usize::from(read_u16(header, 18));
    let leader = usize::from(read_u16(header, 22));
    if encounter_index >= 12 || leader >= 3 {
        return None;
    }
    // Unit records: the job id is resolved from the discriminator so the client never has
    // to mirror the catalog's string table, and the enum's numbering is the same one the
    // snapshot format freezes.
    let mut resolved = Vec::with_capacity(unit_count);
    for record in units_raw.chunks_exact(LIVE_UNIT_LEN) {
        let job_id = crate::legend::job_id_for_code(record[0])?;
        resolved.push(LiveUnitOwned {
            job_id,
            tile: record[1],
            health: read_u16(record, 2),
            max_health: read_u16(record, 4),
            used: record[6] != 0,
            // The record's spare bytes carry the revenge counter, which the observation's
            // tile-modifier block reads: a live unit that has been hit can genuinely hold
            // a nonzero revenge.
            revenge: read_u16(record, 8),
            movement: [record[7], record[10], record[11]],
        });
    }
    let mut party_jobs = [""; 3];
    for (slot, code) in party_raw.iter().copied().enumerate() {
        party_jobs[slot] = crate::legend::job_id_for_code(code)?;
    }
    // The party block of the observation also reads the summon codes and the equipped
    // passive pairs. An absent `extra` (null pointer) means "the client did not report
    // them", which is honest for a battle-only capture.
    let mut summon_codes = [[0i16; 4]; 3];
    let mut equipped = Vec::new();
    let mut scroll_codes = [0i16; 4];
    let mut state = None;
    let mut waves = None;
    let mut modifiers = Vec::new();
    let mut root_mask = [0xff; PACKED_MASK_LEN];
    if version == 2 && (extra.is_null() || unit_count < 3 || units_raw.chunks_exact(LIVE_UNIT_LEN)
        .take(3).zip(party_raw).any(|(unit, &job)| unit[0] != job)) {
        return None;
    }
    if !extra.is_null() {
        let expected = if version == 1 { LIVE_EXTRA_LEN } else { MODIFIERS_AT + unit_count * 80 };
        if extra_len != expected && !(version == 2 && extra_len == expected + 40) {
            return None;
        }
        let extra = unsafe { slice::from_raw_parts(extra, extra_len) };
        for champion in 0..3 {
            for slot in 0..4 {
                summon_codes[champion][slot] = read_u16(extra, champion * 8 + slot * 2) as i16;
            }
        }
        let count = usize::from(read_u16(extra, 24));
        if count > 24 {
            return None;
        }
        for i in 0..count {
            // V1 documents byte pairs. V2 explicitly stores two independent u16s.
            let pair = if version == 1 {
                (i16::from(extra[26 + i*2]), i16::from(extra[27 + i*2]))
            } else {
                (read_u16(extra, 26 + i*4) as i16, read_u16(extra, 28 + i*4) as i16)
            };
            equipped.push(pair);
        }
        let scroll_at = if version == 1 { 74 } else { SCROLL_AT };
        for slot in 0..4 {
            scroll_codes[slot] = read_u16(extra, scroll_at + slot * 2) as i16;
        }
        if version == 2 {
            let mut fields = std::array::from_fn(|i| read_u32(extra, STATE_AT + 4*i) as i32);
            for (dst, &code) in fields[15..27].iter_mut().zip(summon_codes.iter().flatten()) {
                *dst = i32::from(code);
            }
            state = Some(fields);
            root_mask.copy_from_slice(&extra[MASK_AT..MODIFIERS_AT]);
            if extra_len > expected {
                waves = Some(std::array::from_fn(|i| read_u32(extra, expected + 4 * i) as i32));
            }
            for record in extra[MODIFIERS_AT..expected].chunks_exact(80) {
                modifiers.push(std::array::from_fn(|i| read_u32(record, i*4) as i32));
            }
        }
    }
    let minion_job_present = read_u16(header, 38) != 0;
    Some(Description {
        waves,
        state,
        modifiers,
        root_mask,
        units: resolved,
        equipped,
        scenario_index: read_u16(header, 16),
        encounter_index,
        turn: read_u16(header, 20),
        blocked: read_u32(header, 44),
        party_jobs,
        leader,
        seed: read_u64(header, 24),
        xp: read_u32(header, 32),
        minion_job_code: minion_job_present.then(|| read_u16(header, 40) as u8),
        minions_per_turn: read_u16(header, 36) as u8,
        summon_codes,
        scroll_codes,
    })
}

/// ABI v8 (additive): search a position described directly by the client, and write the
/// Coach root candidates.
///
/// Why this is not `astrals_v8_legend_coach`
/// ----------------------------------------
/// That entry point searches a handle produced by `restore`, whose contract is "this is
/// exactly a position this simulator produced". A running game's boards are not, so the
/// Mod has no snapshot it can hand over. This entry point takes the same live description
/// the encoder takes, builds the campaign with `from_live`, puts it in a batch, and
/// searches it.
///
/// The search does not need a critic and does not need the seed's route: it reads
/// `battle()` and `party()` off the campaign and steps them. `tests/legend_live.rs`,
/// `a_live_position_can_be_searched`, pins that so a later change cannot quietly
/// reintroduce a dependency on `setup`.
///
/// Buffers, per slot: `chosen` (i32), `totals` (u32), `depth` (u8); per candidate,
/// `COACH_WIDTH` entries each in `actions` (i32), `visits` (u32), `scores` (i32).
/// `line_out` may be null; when non-null the caller promises `line_len` i32s and receives
/// the searched principal variation, padded with -1.
///
/// Returns the number of slots that produced a search (0 or 1), never a negative for a
/// refusal: a refusal is reported through `astrals_v8_legend_last_error` so the caller can
/// tell "nothing to search" from "the buffers were wrong".
#[unsafe(no_mangle)]
pub unsafe extern "C" fn astrals_v8_legend_coach_from_live(
    header: *const u8,
    header_len: usize,
    units: *const u8,
    units_len: usize,
    party: *const u8,
    extra: *const u8,
    extra_len: usize,
    search_seed: u64,
    line_len: usize,
    chosen: *mut i32,
    totals: *mut u32,
    actions: *mut i32,
    visits: *mut u32,
    scores: *mut i32,
    depth: *mut u8,
    line_out: *mut i32,
) -> i32 {
    guard(|| {
        if chosen.is_null()
            || totals.is_null()
            || actions.is_null()
            || visits.is_null()
            || scores.is_null()
            || depth.is_null()
        {
            return fail(ERR_BAD_ARGUMENT);
        }
        let Some(description) = (unsafe {
            parse_description(header, header_len, units, units_len, party, extra, extra_len)
        }) else {
            return fail(ERR_BAD_BUFFER);
        };
        let Some(campaign) = description.build() else {
            return fail(ERR_BAD_BUFFER);
        };
        let width = crate::legend::COACH_WIDTH;
        // SAFETY: the caller promises one scalar per slot and `width` candidates.
        let chosen = unsafe { slice::from_raw_parts_mut(chosen, 1) };
        let totals = unsafe { slice::from_raw_parts_mut(totals, 1) };
        let actions = unsafe { slice::from_raw_parts_mut(actions, width) };
        let visits = unsafe { slice::from_raw_parts_mut(visits, width) };
        let scores = unsafe { slice::from_raw_parts_mut(scores, width) };
        let depth = unsafe { slice::from_raw_parts_mut(depth, 1) };
        for i in 0..width {
            actions[i] = -1;
            visits[i] = 0;
            scores[i] = 0;
        }
        chosen[0] = -1;
        totals[0] = 0;
        depth[0] = 0;
        if !line_out.is_null() {
            let line = unsafe { slice::from_raw_parts_mut(line_out, line_len.max(1)) };
            line.fill(-1);
        }

        let Some(searched) = crate::legend::coach_search_line_filtered(
            &campaign,
            crate::legend::SearchConfig::LIGHT,
            search_seed,
            line_len.max(1),
            Some(&description.root_mask),
        ) else {
            // Not an error: a position with no legal action or an already-decided battle
            // has nothing to search, and saying so through last_error lets the caller
            // distinguish it from a bad buffer.
            return fail(ERR_NOT_MID_BATTLE);
        };
        chosen[0] = searched.action;
        totals[0] = searched.total_visits;
        depth[0] = searched.depth;
        for (i, candidate) in searched.candidates.iter().enumerate().take(width) {
            actions[i] = candidate.action;
            visits[i] = candidate.visits;
            scores[i] = candidate.score;
        }
        if !line_out.is_null() {
            let line = unsafe { slice::from_raw_parts_mut(line_out, line_len.max(1)) };
            for (i, action) in searched.line.iter().enumerate().take(line.len()) {
                line[i] = *action;
            }
        }
        LAST_ERROR.store(0, Ordering::Relaxed);
        1
    })
}

const LIVE_MAGIC: u64 = u64::from_le_bytes(*b"ASTRLIVE");
const LIVE_HEADER_LEN: usize = 48;
const LIVE_UNIT_LEN: usize = 12;
/// Optional party-visible block: 3 x 4 summon codes (`i16`), then a `u16` pair count
/// and that many `(owner u8, passive index u8)` pairs, up to 24.
const LIVE_EXTRA_LEN: usize = 26 + 24 * 2 + 4 * 2;
const SCROLL_AT: usize = 26 + 24 * 4;
const STATE_AT: usize = SCROLL_AT + 8;
const MASK_AT: usize = STATE_AT + 40 * 4;
const MODIFIERS_AT: usize = MASK_AT + PACKED_MASK_LEN;
/// Same bound the snapshot format allocates.
const LIVE_UNIT_CAP: usize = 128;

const ERR_BAD_ARGUMENT: i32 = -1;
const ERR_BAD_BUFFER: i32 = -4;
const ERR_CAPACITY: i32 = -6;
/// The position is not a mid-battle decision, so there is nothing to search. Distinct from
/// the buffer errors: this one means "the caller asked a good question about a position
/// that has no answer", and the Mod reports it as Coach-unavailable rather than as a bug.
const ERR_NOT_MID_BATTLE: i32 = -9;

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
