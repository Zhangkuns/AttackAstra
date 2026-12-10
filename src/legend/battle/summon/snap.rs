//! Fixed-layout snapshot of `BattleSummons` (Track A).
//!
//! The equipped slot skills, the temporary-skill tags, the three "already used"
//! masks (`spent`, `used_since_reflection`, `used_this_turn`) and the
//! previous-skill record all change what the next decision may do, so all of
//! them are stored.

use super::{BattleSummons, ShiftSkill};
use crate::legend::campaign::SUMMON_SLOTS;
use crate::legend::snapshot::{
    SnapshotError, get_i16, get_option_tag, get_u16, put_i16, put_option_tag, put_u16,
};

mod off {
    use super::SUMMON_SLOTS;

    pub(super) const EQUIPPED: usize = 0;
    pub(super) const EQUIPPED_MASK: usize = EQUIPPED + SUMMON_SLOTS * 2;
    pub(super) const TEMPORARY: usize = EQUIPPED_MASK + 2;
    pub(super) const SPENT: usize = TEMPORARY + SUMMON_SLOTS * 2;
    pub(super) const USED_SINCE_REFLECTION: usize = SPENT + 2;
    pub(super) const USED_THIS_TURN: usize = USED_SINCE_REFLECTION + 2;
    pub(super) const LAST_SKILL_TAG: usize = USED_THIS_TURN + 2;
    pub(super) const LAST_SKILL: usize = LAST_SKILL_TAG + 1;
    pub(super) const LAST_SKILL_ACTOR: usize = LAST_SKILL + 2;
    pub(super) const LAST_SKILL_CODE: usize = LAST_SKILL_ACTOR + 1;
}

pub(in crate::legend) const LEN: usize = off::LAST_SKILL_CODE + 2;

/// `0` is `ShiftSkill::Basic`, whose payload is derived from the owning unit and
/// the upgrade set; `n > 0` is the catalog summon code `n`; `u16::MAX` is "no
/// skill". Catalog codes are 1-based and cannot collide with either sentinel.
pub(in crate::legend) const BASIC: u16 = 0;
pub(in crate::legend) const ABSENT: u16 = u16::MAX;

pub(in crate::legend) fn rows() -> Vec<(&'static str, usize, usize)> {
    vec![
        ("battle.summons.equipped", off::EQUIPPED, SUMMON_SLOTS * 2),
        ("battle.summons.equipped_mask", off::EQUIPPED_MASK, 2),
        ("battle.summons.temporary", off::TEMPORARY, SUMMON_SLOTS * 2),
        ("battle.summons.spent", off::SPENT, 2),
        (
            "battle.summons.used_since_reflection",
            off::USED_SINCE_REFLECTION,
            2,
        ),
        ("battle.summons.used_this_turn", off::USED_THIS_TURN, 2),
        ("battle.summons.last_skill_tag", off::LAST_SKILL_TAG, 1),
        ("battle.summons.last_skill", off::LAST_SKILL, 2),
        ("battle.summons.last_skill_actor", off::LAST_SKILL_ACTOR, 1),
        ("battle.summons.last_skill_code", off::LAST_SKILL_CODE, 2),
    ]
}

/// Encode a named skill by its catalog code, or [`ABSENT`] for "none".
///
/// `ShiftSkill::Basic` has no catalogue entry; callers that can hold a basic
/// skill use [`write_basic`] instead so the owning actor is recorded too.
fn named_code(skill: ShiftSkill) -> Option<u16> {
    let id = skill.summon_id()?;
    crate::legend::camp::snap::summon_code_static(id).map(|code| code as u16)
}

fn named_from_code(code: u16, field: &'static str) -> Result<ShiftSkill, SnapshotError> {
    let id = crate::legend::camp::snap::summon_id_by_code(code)
        .ok_or(SnapshotError::BadTag { field, tag: 0 })?;
    super::ShiftSkill::from_id(id).ok_or(SnapshotError::BadTag { field, tag: 1 })
}

pub(in crate::legend) fn write(
    summons: &BattleSummons,
    buf: &mut [u8],
    base: usize,
) -> Result<(), SnapshotError> {
    for (i, skill) in summons.equipped.iter().enumerate() {
        put_u16(
            buf,
            base + off::EQUIPPED + i * 2,
            skill.and_then(named_code).unwrap_or(ABSENT),
        );
    }
    put_u16(buf, base + off::EQUIPPED_MASK, summons.equipped_mask);
    for (i, &code) in summons.temporary.iter().enumerate() {
        put_i16(buf, base + off::TEMPORARY + i * 2, code);
    }
    put_u16(buf, base + off::SPENT, summons.spent);
    put_u16(
        buf,
        base + off::USED_SINCE_REFLECTION,
        summons.used_since_reflection,
    );
    put_u16(buf, base + off::USED_THIS_TURN, summons.used_this_turn);
    put_option_tag(buf, base + off::LAST_SKILL_TAG, summons.last_skill.is_some());
    // A basic skill is stored as `BASIC` plus the acting party slot so restore
    // can rebuild the exact `BasicSkill` from the unit and upgrade set. The slot
    // is the basic skill's role: units are ordered by role and there is exactly
    // one champion per role.
    let (code, actor) = match summons.last_skill {
        None => (ABSENT, 0u8),
        Some(ShiftSkill::Basic(basic)) => {
            let role = basic.job.champion_role().ok_or(SnapshotError::Inconsistent {
                field: "battle.summons.last_skill_actor",
            })?;
            (BASIC, role as u8)
        }
        Some(skill) => (named_code(skill).unwrap_or(ABSENT), 0),
    };
    put_u16(buf, base + off::LAST_SKILL, code);
    put_u8(buf, base + off::LAST_SKILL_ACTOR, actor);
    put_i16(buf, base + off::LAST_SKILL_CODE, summons.last_skill_code);
    Ok(())
}

pub(in crate::legend) fn restore(
    buf: &[u8],
    base: usize,
) -> Result<(BattleSummons, Option<u8>), SnapshotError> {
    let mut summons = BattleSummons::default();
    for (i, slot) in summons.equipped.iter_mut().enumerate() {
        let code = get_u16(buf, base + off::EQUIPPED + i * 2)?;
        // Equipped slots are only ever filled from catalogue ids, never with a
        // basic skill, so a `0` here means the buffer is not a valid snapshot.
        *slot = if code == ABSENT {
            None
        } else {
            Some(named_from_code(code, "battle.summons.equipped")?)
        };
    }
    summons.equipped_mask = get_u16(buf, base + off::EQUIPPED_MASK)?;
    for (i, code) in summons.temporary.iter_mut().enumerate() {
        *code = get_i16(buf, base + off::TEMPORARY + i * 2)?;
    }
    summons.spent = get_u16(buf, base + off::SPENT)?;
    summons.used_since_reflection = get_u16(buf, base + off::USED_SINCE_REFLECTION)?;
    summons.used_this_turn = get_u16(buf, base + off::USED_THIS_TURN)?;
    let basic_actor = if get_option_tag(buf, base + off::LAST_SKILL_TAG, "battle.summons.last_skill")?
    {
        match get_u16(buf, base + off::LAST_SKILL)? {
            ABSENT => None,
            BASIC => Some(get_u8(buf, base + off::LAST_SKILL_ACTOR)?),
            code => {
                summons.last_skill = Some(named_from_code(code, "battle.summons.last_skill")?);
                None
            }
        }
    } else {
        None
    };
    summons.last_skill_code = get_i16(buf, base + off::LAST_SKILL_CODE)?;
    Ok((summons, basic_actor))
}

use crate::legend::snapshot::{get_u8, put_u8};

/// Install the recorded skill after the owning battle has resolved a `Basic`
/// entry against its unit roster. `last_skill` is private to this module, so the
/// setter lives next to the struct it belongs to.
pub(in crate::legend) fn set_last_skill(summons: &mut BattleSummons, skill: ShiftSkill) {
    summons.last_skill = Some(skill);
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

    /// Every catalog summon must have a `ShiftSkill` variant and a stable code,
    /// and the code must round-trip back to the same id. A summon added to the
    /// catalog but not to `shift_skills!` would otherwise be silently unwritable.
    #[test]
    fn every_catalog_summon_round_trips_through_its_code() {
        let ids = crate::legend::camp::snap::summon_ids();
        assert!(!ids.is_empty(), "catalog must expose its summons");
        for id in ids {
            let skill = super::super::ShiftSkill::from_id(id)
                .unwrap_or_else(|| panic!("{id} has no ShiftSkill variant"));
            let code = named_code(skill)
                .unwrap_or_else(|| panic!("{id} has no catalog summon code"));
            assert_ne!(code, ABSENT);
            assert_ne!(code, BASIC);
            assert_eq!(
                named_from_code(code, "test").unwrap().summon_id(),
                Some(id),
                "{id} must round-trip through code {code}"
            );
        }
    }
}
