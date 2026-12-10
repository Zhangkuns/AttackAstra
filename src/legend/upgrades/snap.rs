//! Fixed-layout snapshot of `UpgradeSet` (Track A).
//!
//! An upgrade set is fully determined by its ordered `(owner party slot, catalog
//! index)` entries: the event mask and the per-champion basic-skill override are
//! both folds of that list, exactly as `UpgradeSet::from_party` builds them. Only
//! the entries are stored, and restore re-derives the rest, so a snapshot cannot
//! claim an event mask its entries do not produce.

use super::{MAX_EQUIPPED_UPGRADES, UpgradeEntry, UpgradeSet, catalog};
use crate::legend::snapshot::{IdTable, Interner, SnapshotError, get_u8, put_u8};

const PARTY_SIZE: usize = 3;

mod off {
    pub(super) const LEN: usize = 0;
    pub(super) const ENTRIES: usize = LEN + 1;
}

pub(in crate::legend) const LEN: usize = off::ENTRIES + MAX_EQUIPPED_UPGRADES * 2;

pub(in crate::legend) fn rows() -> Vec<(&'static str, usize, usize)> {
    vec![
        ("battle.upgrades.len", off::LEN, 1),
        ("battle.upgrades.entries", off::ENTRIES, MAX_EQUIPPED_UPGRADES * 2),
    ]
}

/// Length of the upgrade catalog this build ships; a stored index must be below
/// it, otherwise the id it names does not exist here.
fn catalog_len() -> usize {
    catalog().entries.len()
}

pub(in crate::legend) fn write(
    set: &UpgradeSet,
    buf: &mut [u8],
    base: usize,
    _ids: &mut Interner,
) -> Result<(), SnapshotError> {
    if usize::from(set.len) > MAX_EQUIPPED_UPGRADES {
        return Err(SnapshotError::Capacity {
            field: "battle.upgrades",
            cap: MAX_EQUIPPED_UPGRADES,
        });
    }
    put_u8(buf, base + off::LEN, set.len);
    for (i, entry) in set.entries[..usize::from(set.len)].iter().enumerate() {
        let slot = base + off::ENTRIES + i * 2;
        if usize::from(entry.meta_idx) >= catalog_len() {
            return Err(SnapshotError::Inconsistent {
                field: "battle.upgrades.entries",
            });
        }
        put_u8(buf, slot, entry.owner);
        put_u8(buf, slot + 1, entry.meta_idx);
    }
    Ok(())
}

pub(in crate::legend) fn restore(
    buf: &[u8],
    base: usize,
    _ids: &IdTable<'_>,
) -> Result<UpgradeSet, SnapshotError> {
    let len = usize::from(get_u8(buf, base + off::LEN)?);
    if len > MAX_EQUIPPED_UPGRADES {
        return Err(SnapshotError::BadLength {
            field: "battle.upgrades",
            expected: MAX_EQUIPPED_UPGRADES,
            found: len,
        });
    }
    let cat = catalog();
    let mut set = UpgradeSet::default();
    for i in 0..len {
        let slot = base + off::ENTRIES + i * 2;
        let owner = get_u8(buf, slot)?;
        let meta_idx = get_u8(buf, slot + 1)?;
        if usize::from(owner) >= PARTY_SIZE || usize::from(meta_idx) >= cat.entries.len() {
            return Err(SnapshotError::BadIdIndex {
                field: "battle.upgrades.entries",
                index: u16::from(meta_idx),
            });
        }
        let meta = &cat.entries[usize::from(meta_idx)];
        set.entries[i] = UpgradeEntry { owner, meta_idx };
        set.event_mask |= meta.event_mask;
        if set.basic_skill_override[usize::from(owner)].is_none()
            && let Some(skill_id) = meta.skill_replacement
        {
            set.basic_skill_override[usize::from(owner)] = Some((meta.id, skill_id));
        }
    }
    set.len = len as u8;
    Ok(set)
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
    fn default_set_round_trips() {
        let ids = Interner::new();
        let _ = ids;
        let mut buf = vec![0u8; LEN];
        let mut buf_ids = Interner::new();
        write(&UpgradeSet::default(), &mut buf, 0, &mut buf_ids).unwrap();
        let table_buf = vec![0u8; 2 + crate::legend::snapshot::TABLE_SLOTS * crate::legend::snapshot::ID_SLOT];
        let table = IdTable::new(&table_buf, 0).unwrap();
        let restored = restore(&buf, 0, &table).unwrap();
        assert_eq!(restored.len, 0);
        assert_eq!(restored.event_mask, 0);
        assert!(restored.basic_skill_override.iter().all(Option::is_none));
    }
}
