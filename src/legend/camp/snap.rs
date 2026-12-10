//! Fixed-layout snapshot of `LegendParty` (Track A).
//!
//! The party is the whole persistent inventory: chosen champions, leader, the
//! draw RNG, the four scroll slots with their per-slot generation counters, the
//! hidden (already-seen) scroll bits, both rotation rings, the summon lists with
//! their observation codes, the equipped upgrade list and any pending reward
//! offer. Every one of those changes a future decision, so every one is stored.

use super::{
    LegendParty, LegendReward, LegendUpgrade, MAX_EQUIPPED, PARTY_SIZE, Ring, SCROLL_MEMORY,
    SCROLL_SLOTS, UPGRADE_MEMORY, index,
};
use crate::legend::snapshot::{
    IdTable, Interner, SnapshotError, get, get_i16, get_u128, get_u16, get_u32, get_u64, get_u8,
    put, put_i16, put_u16, put_u32, put_u64, put_u128, put_u8,
};
use crate::rng::Pcg32;

/// Maximum summons recorded per champion. The live game adds them one at a time
/// from camp offers and signature skills; twelve leaves ample headroom while
/// keeping the payload fixed-size.
pub(in crate::legend) const SUMMON_CAP: usize = 12;
/// Maximum scrolls offered on one side of a scroll reward.
pub(in crate::legend) const OFFER_CAP: usize = 4;
/// Maximum upgrades offered at once (one per party slot in practice).
pub(in crate::legend) const UPGRADE_OFFER_CAP: usize = 3;

mod off {
    use super::*;

    pub(super) const JOBS: usize = 0;
    pub(super) const LEADER: usize = JOBS + PARTY_SIZE;
    pub(super) const RNG: usize = LEADER + 1;
    pub(super) const SCROLL_IDS: usize = RNG + 8;
    pub(super) const SCROLL_GENERATIONS: usize = SCROLL_IDS + SCROLL_SLOTS * 2;
    pub(super) const HIDDEN: usize = SCROLL_GENERATIONS + SCROLL_SLOTS * 4;
    pub(super) const SCROLL_ROTATION: usize = HIDDEN + 16;
    pub(super) const RING_LEN: usize = 3 + 1 + 1;
    pub(super) const UPGRADE_ROTATION: usize = SCROLL_ROTATION + 5 * RING_LEN;
    pub(super) const UPGRADE_RING_LEN: usize = UPGRADE_MEMORY + 1 + 1;
    pub(super) const SUMMONS: usize = UPGRADE_ROTATION + UPGRADE_RING_LEN;
    pub(super) const SUMMON_OWNER_LEN: usize = 1 + SUMMON_CAP * 2;
    pub(super) const SUMMON_CODES: usize = SUMMONS + PARTY_SIZE * SUMMON_OWNER_LEN;
    pub(super) const SUMMON_UNIT_MASK: usize = SUMMON_CODES + PARTY_SIZE * 4 * 2;
    pub(super) const EQUIPPED: usize = SUMMON_UNIT_MASK + 4;
    pub(super) const EQUIPPED_LEN: usize = 1 + MAX_EQUIPPED * 2;
    pub(super) const REWARD: usize = EQUIPPED + EQUIPPED_LEN;
    /// The widest reward variant is `Scrolls`: two sides of `OFFER_CAP` ids.
    pub(super) const REWARD_PAYLOAD: usize = REWARD + 1;
    pub(super) const LEVEL: usize = REWARD_PAYLOAD + super::REWARD_PAYLOAD_LEN;
    pub(super) const DRAFTED_LEVEL: usize = LEVEL + 1;
    pub(super) const FLAGS: usize = DRAFTED_LEVEL + 1;
}

/// Largest reward payload of the three variants, computed from the constants.
pub(in crate::legend) const REWARD_PAYLOAD_LEN: usize = 2 * (1 + OFFER_CAP * 2);

pub(in crate::legend) const LEN: usize = off::FLAGS + 1;

const TAG_NONE: u8 = 0;
const TAG_SCROLLS: u8 = 1;
const TAG_SUMMONS: u8 = 2;
const TAG_UPGRADES: u8 = 3;

const FLAG_CAMP_OPEN: u8 = 1 << 0;
const FLAG_SCROLL_AVAILABLE: u8 = 1 << 1;
const FLAG_SUMMON_AVAILABLE: u8 = 1 << 2;
const FLAG_BITS: u8 = FLAG_CAMP_OPEN | FLAG_SCROLL_AVAILABLE | FLAG_SUMMON_AVAILABLE;

pub(in crate::legend) fn rows() -> Vec<(&'static str, usize, usize)> {
    vec![
        ("party.jobs", off::JOBS, PARTY_SIZE),
        ("party.leader", off::LEADER, 1),
        ("party.rng", off::RNG, 8),
        ("party.scroll_ids", off::SCROLL_IDS, SCROLL_SLOTS * 2),
        (
            "party.scroll_slot_generations",
            off::SCROLL_GENERATIONS,
            SCROLL_SLOTS * 4,
        ),
        ("party.hidden", off::HIDDEN, 16),
        (
            "party.scroll_rotation",
            off::SCROLL_ROTATION,
            5 * off::RING_LEN,
        ),
        (
            "party.upgrade_rotation",
            off::UPGRADE_ROTATION,
            off::UPGRADE_RING_LEN,
        ),
        ("party.summons", off::SUMMONS, PARTY_SIZE * off::SUMMON_OWNER_LEN),
        ("party.summon_codes", off::SUMMON_CODES, PARTY_SIZE * 4 * 2),
        ("party.summon_unit_mask", off::SUMMON_UNIT_MASK, 4),
        ("party.equipped", off::EQUIPPED, off::EQUIPPED_LEN),
        ("party.reward", off::REWARD, 1 + REWARD_PAYLOAD_LEN),
        ("party.level", off::LEVEL, 1),
        ("party.drafted_level", off::DRAFTED_LEVEL, 1),
        ("party.flags", off::FLAGS, 1),
    ]
}

// ---------------------------------------------------------------------------
// Catalog lookups, all resolved through the camp index
// ---------------------------------------------------------------------------

/// Catalog scroll id, or `None` when the id is unknown to this build.
pub(in crate::legend) fn scroll_static(id: &str) -> Option<&'static str> {
    let cat = index();
    let idx = super::CampIndex::find(&cat.spell_by_id, id)?;
    Some(cat.spells[usize::from(idx)].id)
}

/// Catalog summon code (1-based), or `None` when unknown.
pub(in crate::legend) fn summon_code_static(id: &str) -> Option<i16> {
    let cat = index();
    let idx = super::CampIndex::find(&cat.summon_by_id, id)?;
    Some(cat.summons[usize::from(idx)].code)
}

/// Catalog summon id, or `None` when unknown to this build.
pub(in crate::legend) fn summon_static(id: &str) -> Option<&'static str> {
    let cat = index();
    let idx = super::CampIndex::find(&cat.summon_by_id, id)?;
    Some(cat.summons[usize::from(idx)].id)
}

/// Catalog champion id, or `None` when unknown to this build.
pub(in crate::legend) fn champ_static(id: &str) -> Option<&'static str> {
    champ_index(id).and_then(champ_id)
}

/// Catalog upgrade (passive) id, or `None` when unknown to this build.
pub(in crate::legend) fn passive_static(id: &str) -> Option<&'static str> {
    passive_index(id).and_then(passive_id)
}

/// Every catalog summon id, in catalog order. Used by the round-trip test that
/// proves each summon has a `ShiftSkill` variant and a stable code.
#[cfg(test)]
pub(in crate::legend) fn summon_ids() -> Vec<&'static str> {
    index().summons.iter().map(|meta| meta.id).collect()
}

/// Reverse of [`summon_code_static`].
pub(in crate::legend) fn summon_id_by_code(code: u16) -> Option<&'static str> {
    let cat = index();
    cat.summons
        .iter()
        .find(|meta| meta.code == code as i16)
        .map(|meta| meta.id)
}

/// Champion catalog index for an id.
pub(in crate::legend) fn champ_index(id: &str) -> Option<u8> {
    super::CampIndex::find(&index().champ_by_id, id)
}

pub(in crate::legend) fn champ_id(idx: u8) -> Option<&'static str> {
    index().champs.get(usize::from(idx)).map(|meta| meta.id)
}

pub(in crate::legend) fn passive_index(id: &str) -> Option<u8> {
    super::CampIndex::find(&index().passive_by_id, id)
}

pub(in crate::legend) fn passive_id(idx: u8) -> Option<&'static str> {
    index().passives.get(usize::from(idx)).map(|meta| meta.id)
}

pub(in crate::legend) fn spell_index(id: &str) -> Option<u8> {
    super::CampIndex::find(&index().spell_by_id, id)
}

pub(in crate::legend) fn spell_id(idx: u8) -> Option<&'static str> {
    index().spells.get(usize::from(idx)).map(|meta| meta.id)
}

fn write_id(
    ids: &mut Interner,
    buf: &mut [u8],
    offset: usize,
    id: Option<&'static str>,
) -> Result<(), SnapshotError> {
    put_u16(buf, offset, match id {
        Some(id) => ids.intern(id)?,
        None => u16::MAX,
    });
    Ok(())
}

/// Resolve an optional id reference through a catalog lookup, which re-interns
/// it as `&'static str` (the only lifetime the live structs accept).
fn read_static(
    ids: &IdTable<'_>,
    buf: &[u8],
    offset: usize,
    field: &'static str,
    resolve: fn(&str) -> Option<&'static str>,
) -> Result<Option<&'static str>, SnapshotError> {
    match ids.optional(get_u16(buf, offset)?, field)? {
        Some(id) => Ok(Some(
            resolve(id).ok_or(SnapshotError::UnknownId { field })?,
        )),
        None => Ok(None),
    }
}

fn read_required_static(
    ids: &IdTable<'_>,
    buf: &[u8],
    offset: usize,
    field: &'static str,
    resolve: fn(&str) -> Option<&'static str>,
) -> Result<&'static str, SnapshotError> {
    let id = ids.get(get_u16(buf, offset)?, field)?;
    resolve(id).ok_or(SnapshotError::UnknownId { field })
}

// ---------------------------------------------------------------------------
// Ring
// ---------------------------------------------------------------------------

fn write_ring<const CAP: usize>(
    ring: &Ring<CAP>,
    buf: &mut [u8],
    base: usize,
    cap: usize,
) -> Result<(), SnapshotError> {
    if usize::from(ring.len) > cap || cap > CAP {
        return Err(SnapshotError::Inconsistent { field: "ring.len" });
    }
    let head = usize::from(ring.head);
    if ring.len != 0 && head >= cap {
        return Err(SnapshotError::Inconsistent { field: "ring.head" });
    }
    put::<CAP>(buf, base, ring.buf);
    put_u8(buf, base + CAP, ring.head);
    put_u8(buf, base + CAP + 1, ring.len);
    Ok(())
}

fn read_ring<const CAP: usize>(
    buf: &[u8],
    base: usize,
    cap: usize,
) -> Result<Ring<CAP>, SnapshotError> {
    let buf_bytes = get::<CAP>(buf, base)?;
    let head = get_u8(buf, base + CAP)?;
    let len = get_u8(buf, base + CAP + 1)?;
    if usize::from(len) > cap || cap > CAP || (len != 0 && usize::from(head) >= cap) {
        return Err(SnapshotError::Inconsistent { field: "ring" });
    }
    Ok(Ring {
        buf: buf_bytes,
        head,
        len,
    })
}

// ---------------------------------------------------------------------------
// Write
// ---------------------------------------------------------------------------

pub(in crate::legend) fn write(
    party: &LegendParty,
    buf: &mut [u8],
    base: usize,
    ids: &mut Interner,
) -> Result<(), SnapshotError> {
    if usize::from(party.equipped_len) > MAX_EQUIPPED {
        return Err(SnapshotError::Capacity {
            field: "party.equipped",
            cap: MAX_EQUIPPED,
        });
    }
    put::<PARTY_SIZE>(buf, base + off::JOBS, party.job_ids);
    put_u8(buf, base + off::LEADER, party.leader as u8);
    put_u64(buf, base + off::RNG, party.rng.state());
    for (i, id) in party.scroll_ids.iter().enumerate() {
        write_id(
            ids,
            buf,
            base + off::SCROLL_IDS + i * 2,
            id.and_then(spell_id),
        )?;
    }
    for (i, &generation) in party.scroll_slot_generations.iter().enumerate() {
        put_u32(buf, base + off::SCROLL_GENERATIONS + i * 4, generation);
    }
    put_u128(buf, base + off::HIDDEN, party.hidden);
    for (i, ring) in party.scroll_rotation.iter().enumerate() {
        write_ring(
            ring,
            buf,
            base + off::SCROLL_ROTATION + i * off::RING_LEN,
            SCROLL_MEMORY[i],
        )?;
    }
    write_ring(
        &party.upgrade_rotation,
        buf,
        base + off::UPGRADE_ROTATION,
        UPGRADE_MEMORY,
    )?;
    for (owner, id) in party.summons.iter().enumerate() {
        let slot = base + off::SUMMONS + owner * off::SUMMON_OWNER_LEN;
        if id.len() > SUMMON_CAP {
            return Err(SnapshotError::Capacity {
                field: "party.summons",
                cap: SUMMON_CAP,
            });
        }
        put_u8(buf, slot, id.len() as u8);
        for (i, &summon) in id.iter().enumerate() {
            put_u16(buf, slot + 1 + i * 2, ids.intern(summon)?);
        }
    }
    for (owner, codes) in party.summon_codes.iter().enumerate() {
        for (i, &code) in codes.iter().enumerate() {
            put_i16(
                buf,
                base + off::SUMMON_CODES + (owner * 4 + i) * 2,
                code,
            );
        }
    }
    put_u32(buf, base + off::SUMMON_UNIT_MASK, party.summon_unit_mask);
    put_u8(buf, base + off::EQUIPPED, party.equipped_len);
    for (i, &owner) in party.equipped_owners.iter().enumerate() {
        put_u8(buf, base + off::EQUIPPED + 1 + i * 2, owner);
    }
    for (i, &id) in party.equipped_ids.iter().enumerate() {
        put_u8(buf, base + off::EQUIPPED + 2 + i * 2, id);
    }
    write_reward(party, buf, base + off::REWARD, ids)?;
    put_u8(buf, base + off::LEVEL, party.level);
    put_u8(buf, base + off::DRAFTED_LEVEL, party.drafted_level);
    put_u8(
        buf,
        base + off::FLAGS,
        u8::from(party.camp_open)
            | (u8::from(party.scroll_available) << 1)
            | (u8::from(party.summon_available) << 2),
    );
    Ok(())
}

fn write_reward(
    party: &LegendParty,
    buf: &mut [u8],
    base: usize,
    ids: &mut Interner,
) -> Result<(), SnapshotError> {
    let payload = base + 1;
    match &party.reward {
        None => put_u8(buf, base, TAG_NONE),
        Some(LegendReward::Scrolls(sides)) => {
            put_u8(buf, base, TAG_SCROLLS);
            for (side, offers) in sides.iter().enumerate() {
                let slot = payload + side * (1 + OFFER_CAP * 2);
                if offers.len() > OFFER_CAP {
                    return Err(SnapshotError::Capacity {
                        field: "party.reward.scrolls",
                        cap: OFFER_CAP,
                    });
                }
                put_u8(buf, slot, offers.len() as u8);
                for (i, &id) in offers.iter().enumerate() {
                    put_u16(buf, slot + 1 + i * 2, ids.intern(id)?);
                }
            }
        }
        Some(LegendReward::Summons { owner, offers }) => {
            put_u8(buf, base, TAG_SUMMONS);
            if offers.len() > UPGRADE_OFFER_CAP {
                return Err(SnapshotError::Capacity {
                    field: "party.reward.summons",
                    cap: UPGRADE_OFFER_CAP,
                });
            }
            put_u8(buf, payload, *owner as u8);
            put_u8(buf, payload + 1, offers.len() as u8);
            for (i, &id) in offers.iter().enumerate() {
                put_u16(buf, payload + 2 + i * 2, ids.intern(id)?);
            }
        }
        Some(LegendReward::Upgrades(offers)) => {
            put_u8(buf, base, TAG_UPGRADES);
            if offers.len() > UPGRADE_OFFER_CAP {
                return Err(SnapshotError::Capacity {
                    field: "party.reward.upgrades",
                    cap: UPGRADE_OFFER_CAP,
                });
            }
            put_u8(buf, payload, offers.len() as u8);
            for (i, offer) in offers.iter().enumerate() {
                put_u16(buf, payload + 1 + i * 4, ids.intern(offer.owner)?);
                put_u16(buf, payload + 3 + i * 4, ids.intern(offer.id)?);
            }
        }
    }
    Ok(())
}

fn read_reward(
    buf: &[u8],
    base: usize,
    ids: &IdTable<'_>,
) -> Result<Option<LegendReward>, SnapshotError> {
    let payload = base + 1;
    let tag = get_u8(buf, base)?;
    Ok(Some(match tag {
        TAG_NONE => return Ok(None),
        TAG_SCROLLS => {
            let mut sides: [Vec<&'static str>; 2] = [Vec::new(), Vec::new()];
            for (side, out) in sides.iter_mut().enumerate() {
                let slot = payload + side * (1 + OFFER_CAP * 2);
                let len = usize::from(get_u8(buf, slot)?);
                if len > OFFER_CAP {
                    return Err(SnapshotError::BadLength {
                        field: "party.reward.scrolls",
                        expected: OFFER_CAP,
                        found: len,
                    });
                }
                for i in 0..len {
                    out.push(read_required_static(
                        ids,
                        buf,
                        slot + 1 + i * 2,
                        "party.reward.scrolls",
                        scroll_static,
                    )?);
                }
            }
            LegendReward::Scrolls(sides)
        }
        TAG_SUMMONS => {
            let owner = usize::from(get_u8(buf, payload)?);
            if owner >= PARTY_SIZE {
                return Err(SnapshotError::Inconsistent {
                    field: "party.reward.summons.owner",
                });
            }
            let len = usize::from(get_u8(buf, payload + 1)?);
            if len > UPGRADE_OFFER_CAP {
                return Err(SnapshotError::BadLength {
                    field: "party.reward.summons",
                    expected: UPGRADE_OFFER_CAP,
                    found: len,
                });
            }
            let mut offers = Vec::with_capacity(len);
            for i in 0..len {
                offers.push(read_required_static(
                    ids,
                    buf,
                    payload + 2 + i * 2,
                    "party.reward.summons",
                    summon_static,
                )?);
            }
            LegendReward::Summons { owner, offers }
        }
        TAG_UPGRADES => {
            let len = usize::from(get_u8(buf, payload)?);
            if len > UPGRADE_OFFER_CAP {
                return Err(SnapshotError::BadLength {
                    field: "party.reward.upgrades",
                    expected: UPGRADE_OFFER_CAP,
                    found: len,
                });
            }
            let mut offers = Vec::with_capacity(len);
            for i in 0..len {
                offers.push(LegendUpgrade {
                    owner: read_required_static(
                        ids,
                        buf,
                        payload + 1 + i * 4,
                        "party.reward.upgrades",
                        champ_static,
                    )?,
                    id: read_required_static(
                        ids,
                        buf,
                        payload + 3 + i * 4,
                        "party.reward.upgrades",
                        passive_static,
                    )?,
                });
            }
            LegendReward::Upgrades(offers)
        }
        tag => {
            return Err(SnapshotError::BadTag {
                field: "party.reward",
                tag,
            });
        }
    }))
}

// ---------------------------------------------------------------------------
// Restore
// ---------------------------------------------------------------------------

pub(in crate::legend) fn restore(
    buf: &[u8],
    base: usize,
    ids: &IdTable<'_>,
) -> Result<LegendParty, SnapshotError> {
    let job_bytes = get::<PARTY_SIZE>(buf, base + off::JOBS)?;
    let mut job_ids = [0u8; PARTY_SIZE];
    let mut jobs: [&'static str; PARTY_SIZE] = [""; PARTY_SIZE];
    for (role, &idx) in job_bytes.iter().enumerate() {
        let id = champ_id(idx).ok_or(SnapshotError::BadIdIndex {
            field: "party.jobs",
            index: u16::from(idx),
        })?;
        // A roster slot must hold a champion of that role, exactly as
        // `LegendParty::new` enforces.
        if index().champs[usize::from(idx)].role as usize != role {
            return Err(SnapshotError::Inconsistent { field: "party.jobs" });
        }
        job_ids[role] = idx;
        jobs[role] = id;
    }
    let leader = usize::from(get_u8(buf, base + off::LEADER)?);
    if leader >= PARTY_SIZE {
        return Err(SnapshotError::Inconsistent {
            field: "party.leader",
        });
    }
    let mut scrolls: [Option<&'static str>; SCROLL_SLOTS] = [None; SCROLL_SLOTS];
    let mut scroll_ids: [Option<u8>; SCROLL_SLOTS] = [None; SCROLL_SLOTS];
    for i in 0..SCROLL_SLOTS {
        if let Some(id) = read_static(
            ids,
            buf,
            base + off::SCROLL_IDS + i * 2,
            "party.scroll_ids",
            scroll_static,
        )? {
            scrolls[i] = Some(id);
            scroll_ids[i] = Some(spell_index(id).ok_or(SnapshotError::UnknownId {
                field: "party.scroll_ids",
            })?);
        }
    }
    let mut scroll_slot_generations = [0u32; SCROLL_SLOTS];
    for (i, generation) in scroll_slot_generations.iter_mut().enumerate() {
        *generation = get_u32(buf, base + off::SCROLL_GENERATIONS + i * 4)?;
    }
    let mut scroll_rotation: [Ring<3>; 5] = [Ring::default(); 5];
    for (i, ring) in scroll_rotation.iter_mut().enumerate() {
        *ring = read_ring(buf, base + off::SCROLL_ROTATION + i * off::RING_LEN, SCROLL_MEMORY[i])?;
    }
    let upgrade_rotation = read_ring(buf, base + off::UPGRADE_ROTATION, UPGRADE_MEMORY)?;
    let mut summons: [Vec<&'static str>; PARTY_SIZE] = std::array::from_fn(|_| Vec::new());
    for (owner, out) in summons.iter_mut().enumerate() {
        let slot = base + off::SUMMONS + owner * off::SUMMON_OWNER_LEN;
        let len = usize::from(get_u8(buf, slot)?);
        if len > SUMMON_CAP {
            return Err(SnapshotError::BadLength {
                field: "party.summons",
                expected: SUMMON_CAP,
                found: len,
            });
        }
        for i in 0..len {
            out.push(read_required_static(
                ids,
                buf,
                slot + 1 + i * 2,
                "party.summons",
                summon_static,
            )?);
        }
    }
    let mut summon_codes = [[0i16; 4]; PARTY_SIZE];
    for (owner, codes) in summon_codes.iter_mut().enumerate() {
        for (i, code) in codes.iter_mut().enumerate() {
            *code = get_i16(buf, base + off::SUMMON_CODES + (owner * 4 + i) * 2)?;
        }
    }
    let equipped_len = usize::from(get_u8(buf, base + off::EQUIPPED)?);
    if equipped_len > MAX_EQUIPPED {
        return Err(SnapshotError::BadLength {
            field: "party.equipped",
            expected: MAX_EQUIPPED,
            found: equipped_len,
        });
    }
    let mut equipped = [LegendUpgrade {
        owner: "",
        id: "",
    }; MAX_EQUIPPED];
    let mut equipped_ids = [0u8; MAX_EQUIPPED];
    let mut equipped_owners = [0u8; MAX_EQUIPPED];
    for i in 0..equipped_len {
        let owner_idx = get_u8(buf, base + off::EQUIPPED + 1 + i * 2)?;
        let id_idx = get_u8(buf, base + off::EQUIPPED + 2 + i * 2)?;
        let owner = champ_id(owner_idx).ok_or(SnapshotError::BadIdIndex {
            field: "party.equipped.owner",
            index: u16::from(owner_idx),
        })?;
        let id = passive_id(id_idx).ok_or(SnapshotError::BadIdIndex {
            field: "party.equipped.id",
            index: u16::from(id_idx),
        })?;
        // An upgrade can only belong to a champion in this party.
        if !job_ids.contains(&owner_idx) {
            return Err(SnapshotError::Inconsistent {
                field: "party.equipped.owner",
            });
        }
        equipped[i] = LegendUpgrade { owner, id };
        equipped_ids[i] = id_idx;
        equipped_owners[i] = owner_idx;
    }
    let flags = get_u8(buf, base + off::FLAGS)?;
    if flags & !FLAG_BITS != 0 {
        return Err(SnapshotError::Inconsistent { field: "party.flags" });
    }
    Ok(LegendParty {
        jobs,
        job_ids,
        leader,
        rng: Pcg32::from_state(get_u64(buf, base + off::RNG)?),
        scrolls,
        scroll_ids,
        scroll_slot_generations,
        hidden: get_u128(buf, base + off::HIDDEN)?,
        scroll_rotation,
        upgrade_rotation,
        summons,
        summon_codes,
        summon_unit_mask: get_u32(buf, base + off::SUMMON_UNIT_MASK)?,
        equipped,
        equipped_ids,
        equipped_owners,
        equipped_len: equipped_len as u8,
        reward: read_reward(buf, base + off::REWARD, ids)?,
        level: get_u8(buf, base + off::LEVEL)?,
        drafted_level: get_u8(buf, base + off::DRAFTED_LEVEL)?,
        camp_open: flags & FLAG_CAMP_OPEN != 0,
        scroll_available: flags & FLAG_SCROLL_AVAILABLE != 0,
        summon_available: flags & FLAG_SUMMON_AVAILABLE != 0,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn row_offsets_are_contiguous() {
        let mut cursor = 0;
        for (name, offset, len) in rows() {
            assert_eq!(offset, cursor, "{name} is not contiguous");
            cursor += len;
        }
        assert_eq!(cursor, LEN);
    }

    #[test]
    fn ring_rejects_out_of_range_heads_and_lengths() {
        // A ring that claims a non-empty body but a head outside the live window
        // can only be a corrupted buffer, in either direction.
        let head_at = 3; // CAP bytes of body, then head, then len
        let mut buf = vec![0u8; off::RING_LEN];
        buf[head_at] = 3; // head = 3 with cap 3
        buf[head_at + 1] = 1; // len = 1
        assert!(matches!(
            read_ring::<3>(&buf, 0, 3),
            Err(SnapshotError::Inconsistent { field: "ring" })
        ));

        let mut too_long = vec![0u8; off::RING_LEN];
        too_long[head_at] = 0;
        too_long[head_at + 1] = 4; // len = 4 with cap 3
        assert!(matches!(
            read_ring::<3>(&too_long, 0, 3),
            Err(SnapshotError::Inconsistent { field: "ring" })
        ));

        // The writer refuses the same shape instead of emitting it.
        let mut out = vec![0u8; off::RING_LEN];
        let ring: Ring<3> = Ring {
            buf: [0; 3],
            head: 3,
            len: 1,
        };
        assert_eq!(
            write_ring(&ring, &mut out, 0, 3),
            Err(SnapshotError::Inconsistent { field: "ring.head" })
        );

        // An empty ring may keep any head; only a non-empty one must be in range.
        let mut empty = vec![0u8; off::RING_LEN];
        empty[head_at] = 3;
        empty[head_at + 1] = 0;
        assert!(read_ring::<3>(&empty, 0, 3).is_ok());
    }
}
