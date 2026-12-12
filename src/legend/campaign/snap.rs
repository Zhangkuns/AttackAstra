//! Campaign- and battle-level snapshot encoding (Track A).
//!
//! The buffer layout is documented in `docs/mod-tutor/SNAPSHOT.md`; every byte
//! offset lives in the constants below and in the four section modules so the
//! Godot capture code can write the same bytes and the layout tests can prove
//! the table contiguous.
//!
//! ```text
//! +0    header  24 bytes: magic, version, obs width, payload len, crc32, flags, header len
//! +24   campaign section
//!         seed u64, flags u8, phase u8, encounter u16, progress xp u32,
//!         pending victory-xp, draft, battle, party
//! ...   identifier table: u16 count + TABLE_SLOTS * 32 NUL-padded slots
//! ```

use super::{LegendCampaign, LegendPhase};
use crate::legend::battle::snap as battle_snap;
use crate::legend::camp::snap as party_snap;
use crate::legend::snapshot::{
    IdTable, Interner, SnapshotError, TABLE_SLOTS, crc32, get_option_tag, get_u16, get_u32, get_u64,
    get_u8, header, put_option_tag, put_u16, put_u32, put_u64, put_u8,
};
use crate::legend::{LegendSetup, legend_champions};
use crate::settlement::{Progress, VictoryXp};

/// Bytes of the identifier table: `u16` count plus fixed-size slots.
pub(in crate::legend) const TABLE_LEN: usize = 2 + TABLE_SLOTS * crate::legend::snapshot::ID_SLOT;

mod off {
    use super::battle_snap;

    pub(super) const SEED: usize = 0;
    pub(super) const FLAGS: usize = SEED + 8;
    pub(super) const PHASE: usize = FLAGS + 1;
    pub(super) const ENCOUNTER: usize = PHASE + 1;
    pub(super) const XP: usize = ENCOUNTER + 2;
    pub(super) const PENDING_TAG: usize = XP + 4;
    /// Astrals, minions, overkill, survivors, efficiency (`u16` each) then extra (`u32`).
    pub(super) const PENDING_COUNTS: usize = PENDING_TAG + 1;
    pub(super) const PENDING_EXTRA: usize = PENDING_COUNTS + 5 * 2;
    pub(super) const PENDING_LEN: usize = 1 + 5 * 2 + 4;
    pub(super) const DRAFT_TAG: usize = PENDING_TAG + PENDING_LEN;
    pub(super) const DRAFT: usize = DRAFT_TAG + 1;
    pub(super) const BATTLE_TAG: usize = DRAFT + 3 * 2;
    pub(super) const BATTLE: usize = BATTLE_TAG + 1;
    pub(super) const PARTY_TAG: usize = BATTLE + battle_snap::LEN;
    pub(super) const PARTY: usize = PARTY_TAG + 1;
}

/// Length of the campaign section, excluding header and identifier table.
pub(in crate::legend) const LEN: usize = off::PARTY + party_snap::LEN;

/// Offset of the identifier table, relative to the start of the payload.
pub(in crate::legend) const TABLE_OFFSET: usize = LEN;

/// Offset of the campaign section, relative to the start of the buffer.
pub(in crate::legend) const SECTION: usize = crate::legend::snapshot::HEADER_SIZE;

/// Total snapshot length for this format version. Always constant.
pub const TOTAL_LEN: usize = SECTION + LEN + TABLE_LEN;

/// `campaign.flags` bit: the roster was drawn by the environment, so `reset`
/// must keep drawing it.
const FLAG_RANDOM_ROSTER: u8 = 1 << 0;

/// Field map of the whole snapshot, in layout order.
///
/// Offsets are absolute (relative to byte 0 of the buffer). The table drives
/// `docs/mod-tutor/SNAPSHOT.md`, so a field cannot be added without appearing in
/// the documentation Track D codes against.
pub fn layout_rows() -> Vec<(&'static str, usize, usize)> {
    let mut rows = vec![
        ("header.magic", header::MAGIC, 8),
        ("header.version", header::VERSION, 2),
        ("header.obs_width", header::WIDTH, 2),
        ("header.payload_len", header::PAYLOAD_LEN, 4),
        ("header.crc32", header::CRC, 4),
        ("header.flags", header::FLAGS, 2),
        ("header.header_len", header::HEADER_LEN_AT, 2),
        ("campaign.seed", SECTION + off::SEED, 8),
        ("campaign.flags", SECTION + off::FLAGS, 1),
        ("campaign.phase", SECTION + off::PHASE, 1),
        ("campaign.encounter_index", SECTION + off::ENCOUNTER, 2),
        ("campaign.progress.xp", SECTION + off::XP, 4),
        (
            "campaign.progress.pending",
            SECTION + off::PENDING_TAG,
            off::PENDING_LEN,
        ),
        ("campaign.draft", SECTION + off::DRAFT_TAG, 1 + 3 * 2),
        ("campaign.battle_present", SECTION + off::BATTLE_TAG, 1),
        ("campaign.battle", SECTION + off::BATTLE, battle_snap::LEN),
        ("campaign.party_present", SECTION + off::PARTY_TAG, 1),
        ("campaign.party", SECTION + off::PARTY, party_snap::LEN),
        ("identifier_table", SECTION + TABLE_OFFSET, TABLE_LEN),
    ];
    // Nested sections are expanded after their owning row so the docs list every
    // stored field. The per-section tables also drive their own contiguity tests.
    rows.extend(
        battle_snap::rows()
            .into_iter()
            .map(|(name, offset, len)| (name, SECTION + off::BATTLE + offset, len)),
    );
    rows.extend(
        party_snap::rows()
            .into_iter()
            .map(|(name, offset, len)| (name, SECTION + off::PARTY + offset, len)),
    );
    rows.extend(battle_snap::summons_rows().into_iter().map(|(name, offset, len)| {
        (
            name,
            SECTION + off::BATTLE + battle_snap::SUMMONS + offset,
            len,
        )
    }));
    rows.extend(battle_snap::upgrades_rows().into_iter().map(|(name, offset, len)| {
        (
            name,
            SECTION + off::BATTLE + battle_snap::UPGRADES + offset,
            len,
        )
    }));
    // The unit record repeats with stride `UNIT_LEN` for every unit, so one
    // template is documented instead of all `UNIT_CAP` copies.
    for (name, offset, len) in battle_snap::unit_rows() {
        rows.push((
            name,
            SECTION + off::BATTLE + battle_snap::UNITS + offset,
            len,
        ));
    }
    rows
}

impl LegendCampaign {
    /// Export this campaign as a versioned, little-endian byte buffer.
    ///
    /// Infallible by contract: the only encoder failures are a catalogue
    /// mismatch or a list beyond its documented capacity, neither of which a
    /// live campaign can reach. If one is ever hit, the empty buffer returned
    /// here is rejected by [`LegendCampaign::restore`] instead of panicking;
    /// callers that need the reason should use [`LegendCampaign::try_snapshot`].
    pub fn snapshot(&self) -> Vec<u8> {
        self.try_snapshot().unwrap_or_default()
    }

    /// Fallible form of [`LegendCampaign::snapshot`].
    pub fn try_snapshot(&self) -> Result<Vec<u8>, SnapshotError> {
        let mut buf = vec![0u8; TOTAL_LEN];
        let mut ids = Interner::new();
        let base = SECTION;
        put_u64(&mut buf, base + off::SEED, self.seed);
        put_u8(
            &mut buf,
            base + off::FLAGS,
            if self.random_roster {
                FLAG_RANDOM_ROSTER
            } else {
                0
            },
        );
        put_u8(&mut buf, base + off::PHASE, self.phase as u8);
        put_u16(
            &mut buf,
            base + off::ENCOUNTER,
            u16::try_from(self.encounter_index).map_err(|_| SnapshotError::Capacity {
                field: "campaign.encounter_index",
                cap: usize::from(u16::MAX),
            })?,
        );
        put_u32(&mut buf, base + off::XP, self.progress.xp());
        match self.progress.pending() {
            Some(xp) => {
                put_option_tag(&mut buf, base + off::PENDING_TAG, true);
                let counts = [
                    xp.astrals,
                    xp.minions,
                    xp.overkill,
                    xp.survivors,
                    xp.efficiency,
                ];
                for (i, &value) in counts.iter().enumerate() {
                    put_u16(&mut buf, base + off::PENDING_COUNTS + i * 2, value);
                }
                put_u32(&mut buf, base + off::PENDING_EXTRA, xp.extra);
            }
            None => put_option_tag(&mut buf, base + off::PENDING_TAG, false),
        }
        // Draft: presence plus one optional champion index per role.
        put_option_tag(&mut buf, base + off::DRAFT_TAG, self.draft.is_some());
        for (i, entry) in self.draft.unwrap_or([None; 3]).iter().enumerate() {
            let slot = base + off::DRAFT + i * 2;
            put_option_tag(&mut buf, slot, entry.is_some());
            put_u8(&mut buf, slot + 1, entry.map_or(u8::MAX, |idx| idx as u8));
        }
        put_option_tag(&mut buf, base + off::BATTLE_TAG, self.battle.is_some());
        if let Some(battle) = &self.battle {
            let scenario = self.setup.regions()[self.encounter_index / 3]
                .scenario_indices[self.encounter_index % 3];
            battle_snap::write(battle, scenario, &mut buf, base + off::BATTLE, &mut ids)?;
        }
        put_option_tag(&mut buf, base + off::PARTY_TAG, self.party.is_some());
        if let Some(party) = &self.party {
            party_snap::write(party, &mut buf, base + off::PARTY, &mut ids)?;
        }
        ids.write(&mut buf, SECTION + TABLE_OFFSET)?;
        // Header last: it certifies the payload that was just written.
        put_u64(&mut buf, header::MAGIC, crate::legend::snapshot::MAGIC);
        put_u16(&mut buf, header::VERSION, crate::legend::snapshot::VERSION);
        put_u16(&mut buf, header::WIDTH, crate::legend::snapshot::OBS_WIDTH);
        put_u32(&mut buf, header::PAYLOAD_LEN, LEN as u32);
        put_u16(&mut buf, header::FLAGS, 0);
        put_u16(&mut buf, header::HEADER_LEN_AT, SECTION as u16);
        let crc = crc32(&buf[SECTION..]);
        put_u32(&mut buf, header::CRC, crc);
        Ok(buf)
    }

    /// Rebuild a campaign from [`LegendCampaign::snapshot`] output.
    ///
    /// Every read is bounds-checked and every rejected input is reported as a
    /// [`SnapshotError`]; a truncated or corrupted buffer never panics.
    pub fn restore(bytes: &[u8]) -> Result<Self, SnapshotError> {
        // --- header -------------------------------------------------------
        let magic = get_u64(bytes, header::MAGIC)?;
        if magic != crate::legend::snapshot::MAGIC {
            return Err(SnapshotError::BadMagic);
        }
        let version = get_u16(bytes, header::VERSION)?;
        if version != crate::legend::snapshot::VERSION {
            return Err(SnapshotError::UnsupportedVersion(version));
        }
        let width = get_u16(bytes, header::WIDTH)?;
        if width != crate::legend::snapshot::OBS_WIDTH {
            return Err(SnapshotError::WidthMismatch {
                expected: crate::legend::snapshot::OBS_WIDTH,
                found: width,
            });
        }
        let payload = usize::try_from(get_u32(bytes, header::PAYLOAD_LEN)?).map_err(|_| {
            SnapshotError::BadLength {
                field: "header.payload_len",
                expected: LEN,
                found: usize::MAX,
            }
        })?;
        if payload != LEN {
            return Err(SnapshotError::BadLength {
                field: "header.payload_len",
                expected: LEN,
                found: payload,
            });
        }
        let header_len = usize::from(get_u16(bytes, header::HEADER_LEN_AT)?);
        if header_len != SECTION {
            return Err(SnapshotError::BadLength {
                field: "header.header_len",
                expected: SECTION,
                found: header_len,
            });
        }
        // A short buffer is refused before any section is read, and a long one
        // is refused rather than silently ignored.
        let expected_total = SECTION + payload + TABLE_LEN;
        if bytes.len() < expected_total {
            return Err(SnapshotError::Truncated {
                need: expected_total,
                have: bytes.len(),
            });
        }
        if bytes.len() > expected_total {
            return Err(SnapshotError::TrailingBytes {
                parsed: expected_total,
                total: bytes.len(),
            });
        }
        let stored_crc = get_u32(bytes, header::CRC)?;
        let computed_crc = crc32(&bytes[SECTION..]);
        if stored_crc != computed_crc {
            return Err(SnapshotError::Checksum {
                expected: stored_crc,
                found: computed_crc,
            });
        }

        // --- campaign section ---------------------------------------------
        let base = SECTION;
        let seed = get_u64(bytes, base + off::SEED)?;
        let flags = get_u8(bytes, base + off::FLAGS)?;
        if flags & !FLAG_RANDOM_ROSTER != 0 {
            return Err(SnapshotError::Inconsistent {
                field: "campaign.flags",
            });
        }
        let phase = match get_u8(bytes, base + off::PHASE)? {
            0 => LegendPhase::Battle,
            1 => LegendPhase::Camp,
            2 => LegendPhase::Victory,
            3 => LegendPhase::Defeat,
            4 => LegendPhase::Draft,
            tag => {
                return Err(SnapshotError::BadTag {
                    field: "campaign.phase",
                    tag,
                });
            }
        };
        let encounter_index = usize::from(get_u16(bytes, base + off::ENCOUNTER)?);
        if encounter_index >= 12 && phase != LegendPhase::Victory {
            return Err(SnapshotError::Inconsistent {
                field: "campaign.encounter_index",
            });
        }
        let mut progress = Progress::new(get_u32(bytes, base + off::XP)?);
        if get_option_tag(bytes, base + off::PENDING_TAG, "campaign.progress.pending")? {
            let counts = (0..5)
                .map(|i| get_u16(bytes, base + off::PENDING_COUNTS + i * 2))
                .collect::<Result<Vec<_>, _>>()?;
            progress
                .stage(VictoryXp {
                    astrals: counts[0],
                    minions: counts[1],
                    overkill: counts[2],
                    survivors: counts[3],
                    efficiency: counts[4],
                    extra: get_u32(bytes, base + off::PENDING_EXTRA)?,
                })
                .map_err(|_| SnapshotError::Inconsistent {
                    field: "campaign.progress.pending",
                })?;
        }
        let draft = if get_option_tag(bytes, base + off::DRAFT_TAG, "campaign.draft")? {
            let mut slots = [None; 3];
            for (role, slot) in slots.iter_mut().enumerate() {
                let at = base + off::DRAFT + role * 2;
                if get_option_tag(bytes, at, "campaign.draft.role")? {
                    let idx = usize::from(get_u8(bytes, at + 1)?);
                    let champion = legend_champions().get(idx).ok_or(
                        SnapshotError::BadIdIndex {
                            field: "campaign.draft",
                            index: idx as u16,
                        },
                    )?;
                    // The draft slot is the champion's role, exactly as the
                    // live draft filling code requires.
                    if champion.role != role {
                        return Err(SnapshotError::Inconsistent {
                            field: "campaign.draft",
                        });
                    }
                    *slot = Some(idx);
                }
            }
            Some(slots)
        } else {
            None
        };
        let ids = IdTable::new(bytes, base + TABLE_OFFSET)?;
        let battle = if get_option_tag(bytes, base + off::BATTLE_TAG, "campaign.battle")? {
            Some(battle_snap::restore(bytes, base + off::BATTLE, &ids)?)
        } else {
            None
        };
        let party = if get_option_tag(bytes, base + off::PARTY_TAG, "campaign.party")? {
            Some(party_snap::restore(bytes, base + off::PARTY, &ids)?)
        } else {
            None
        };
        // Phase/payload agreement: a battle phase without a battle, or a draft
        // phase with a battle, would make the next `step` panic.
        match phase {
            LegendPhase::Draft => {
                if battle.is_some() {
                    return Err(SnapshotError::Inconsistent {
                        field: "campaign.phase",
                    });
                }
                if draft.is_none() {
                    return Err(SnapshotError::Inconsistent {
                        field: "campaign.draft",
                    });
                }
            }
            _ => {
                if battle.is_none() {
                    return Err(SnapshotError::Inconsistent {
                        field: "campaign.battle",
                    });
                }
                if draft.is_some() {
                    return Err(SnapshotError::Inconsistent {
                        field: "campaign.draft",
                    });
                }
            }
        }
        if matches!(phase, LegendPhase::Camp) && party.is_none() {
            return Err(SnapshotError::Inconsistent {
                field: "campaign.party",
            });
        }
        let setup = LegendSetup::from_seed(seed);
        // The stored board must be the board this setup selects for that
        // encounter; otherwise restore would silently place units on a
        // different map.
        if let Some(battle) = &battle {
            let (region, encounter) = (encounter_index / 3, encounter_index % 3);
            let expected = setup
                .regions()
                .get(region)
                .map(|r| r.scenario_indices[encounter])
                .ok_or(SnapshotError::Inconsistent {
                    field: "campaign.encounter_index",
                })?;
            let found = battle_snap::scenario_of(battle).ok_or(SnapshotError::Inconsistent {
                field: "battle.board",
            })?;
            if expected != found {
                return Err(SnapshotError::Inconsistent {
                    field: "campaign.battle.board",
                });
            }
        }
        Ok(Self {
            setup,
            encounter_index,
            battle,
            draft,
            party,
            seed,
            progress,
            phase,
            random_roster: flags & FLAG_RANDOM_ROSTER != 0,
            live_ranges: None,
        })
    }

    /// The phase stored in `bytes`, or `None` when the buffer is not a valid
    /// snapshot of this version. Cheap enough to call before a full restore.
    pub fn snapshot_phase(bytes: &[u8]) -> Option<LegendPhase> {
        if get_u64(bytes, header::MAGIC).ok()? != crate::legend::snapshot::MAGIC
            || get_u16(bytes, header::VERSION).ok()? != crate::legend::snapshot::VERSION
        {
            return None;
        }
        Some(match get_u8(bytes, SECTION + off::PHASE).ok()? {
            0 => LegendPhase::Battle,
            1 => LegendPhase::Camp,
            2 => LegendPhase::Victory,
            3 => LegendPhase::Defeat,
            4 => LegendPhase::Draft,
            _ => return None,
        })
    }
}

impl LegendPhase {
    /// Stable on-wire code, shared with `docs/mod-tutor/SNAPSHOT.md`.
    pub fn wire_code(self) -> u8 {
        match self {
            Self::Battle => 0,
            Self::Camp => 1,
            Self::Victory => 2,
            Self::Defeat => 3,
            Self::Draft => 4,
        }
    }
}

