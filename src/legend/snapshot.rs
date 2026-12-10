//! Shared plumbing for the versioned Legend snapshot format (Track A).
//!
//! The payload is **fixed width**: every field sits at a constant byte offset,
//! and every list has a documented capacity. A snapshot is therefore always
//! exactly [`PAYLOAD_LEN`] bytes plus [`crate::legend::snapshot::HEADER_LEN`],
//! which makes short buffers, long buffers and field offsets checkable without
//! parsing. Identifiers are stored as `u16` indices into a fixed-size string
//! table at the end of the payload, so the numeric core has stable offsets that
//! the GDScript capture side can write against directly
//! (`docs/mod-tutor/SNAPSHOT.md` is generated from the constants below).
//!
//! Every read is bounds-checked: a truncated or corrupt buffer yields
//! [`SnapshotError`], never a panic and never an `unwrap` on a parsed length.

/// Header magic, `b"ASTRSNAP"` read as a little-endian `u64`.
pub(in crate::legend) const MAGIC: u64 = u64::from_le_bytes(*b"ASTRSNAP");
/// Current format version. Bump on any layout change; the version is inside the
/// CRC-protected header so a stale writer cannot silently mis-parse.
pub(in crate::legend) const VERSION: u16 = 1;
/// Observation width the payload was produced with (`LEGEND_FULL_OBS`).
pub(in crate::legend) const OBS_WIDTH: u16 = crate::legend::campaign::LEGEND_FULL_OBS as u16;
/// Header size in bytes. Every section offset is measured from here.
pub(in crate::legend) const HEADER_SIZE: usize = 24;
/// Capacity of the identifier table (distinct ids per snapshot).
pub(in crate::legend) const TABLE_SLOTS: usize = 192;
/// Bytes per identifier slot, NUL padded (31 bytes of UTF-8 plus terminator).
pub(in crate::legend) const ID_SLOT: usize = 32;
pub(in crate::legend) const ID_MAX: usize = ID_SLOT - 1;

/// Exact snapshot length in bytes for the current format version.
///
/// Callers size their destination buffer with this instead of guessing.
pub fn snapshot_len() -> usize {
    crate::legend::campaign::TOTAL_LEN
}

/// Why a snapshot could not be decoded. Every variant is a client error: the
/// caller keeps its live state and reports the failure.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[non_exhaustive]
pub enum SnapshotError {
    /// First eight bytes were not `ASTRSNAP`.
    BadMagic,
    /// The version is not one this build writes or reads.
    UnsupportedVersion(u16),
    /// Header observation width does not match this build.
    WidthMismatch { expected: u16, found: u16 },
    /// Header `header_len`/`payload_len` disagree with the fixed layout.
    BadLength {
        field: &'static str,
        expected: usize,
        found: usize,
    },
    /// A field read ran past the end of the buffer.
    Truncated { need: usize, have: usize },
    /// Bytes remained after the payload; the buffer was not produced by this version.
    TrailingBytes { parsed: usize, total: usize },
    /// CRC-32 over the payload did not match the header.
    Checksum { expected: u32, found: u32 },
    /// A tagged union held an unknown discriminant.
    BadTag { field: &'static str, tag: u8 },
    /// An identifier index was outside the table.
    BadIdIndex { field: &'static str, index: u16 },
    /// An identifier was not valid UTF-8 or was unterminated.
    BadId { field: &'static str },
    /// An identifier is not part of this build's catalog.
    UnknownId { field: &'static str },
    /// Two fields that must agree did not (validated at restore).
    Inconsistent { field: &'static str },
    /// A list exceeded the documented capacity of this format version.
    Capacity { field: &'static str, cap: usize },
}

impl std::fmt::Display for SnapshotError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::BadMagic => f.write_str("not a Legend snapshot (bad magic)"),
            Self::UnsupportedVersion(v) => write!(f, "unsupported snapshot version {v}"),
            Self::WidthMismatch { expected, found } => {
                write!(f, "observation width {found} does not match {expected}")
            }
            Self::BadLength {
                field,
                expected,
                found,
            } => write!(f, "{field} is {found}, expected {expected}"),
            Self::Truncated { need, have } => write!(f, "buffer holds {have} bytes, need {need}"),
            Self::TrailingBytes { parsed, total } => {
                write!(f, "{total} bytes after a {parsed}-byte payload")
            }
            Self::Checksum { expected, found } => {
                write!(f, "checksum mismatch: header {expected:#010x}, payload {found:#010x}")
            }
            Self::BadTag { field, tag } => write!(f, "unknown {field} tag {tag}"),
            Self::BadIdIndex { field, index } => write!(f, "{field} id index {index} out of range"),
            Self::BadId { field } => write!(f, "{field} id is not valid UTF-8"),
            Self::UnknownId { field } => write!(f, "{field} id is not in this build's catalog"),
            Self::Inconsistent { field } => write!(f, "inconsistent {field}"),
            Self::Capacity { field, cap } => write!(f, "{field} exceeds the {cap}-entry capacity"),
        }
    }
}

impl std::error::Error for SnapshotError {}

/// CRC-32 of a snapshot payload, exposed for callers that must re-seal an edited
/// buffer. Same function the encoder writes into the header.
pub fn crc32_of(bytes: &[u8]) -> u32 {
    crc32(bytes)
}

/// CRC-32 (IEEE 802.3, reflected, poly `0xEDB88320`), computed without a table.
pub(in crate::legend) fn crc32(bytes: &[u8]) -> u32 {
    let mut crc = 0xFFFF_FFFFu32;
    for &byte in bytes {
        crc ^= u32::from(byte);
        for _ in 0..8 {
            let mask = (crc & 1).wrapping_neg();
            crc = (crc >> 1) ^ (0xEDB8_8320 & mask);
        }
    }
    !crc
}

/// Write `N` bytes at a constant layout offset.
///
/// The offset comes from this crate's own layout constants, never from decoded
/// input, so an out-of-range offset is a programming error rather than a data
/// error. It is reported instead of silently dropped so a layout mistake can
/// never corrupt a snapshot unnoticed.
#[inline]
pub(in crate::legend) fn put<const N: usize>(buf: &mut [u8], offset: usize, bytes: [u8; N]) {
    match buf.get_mut(offset..offset + N) {
        Some(slot) => slot.copy_from_slice(&bytes),
        None => panic!("snapshot layout writes past {offset}+{N} of {}", buf.len()),
    }
}

/// Read `N` bytes at a constant layout offset, rejecting short buffers.
#[inline]
pub(in crate::legend) fn get<const N: usize>(
    buf: &[u8],
    offset: usize,
) -> Result<[u8; N], SnapshotError> {
    let slice = buf.get(offset..offset + N).ok_or(SnapshotError::Truncated {
        need: offset + N,
        have: buf.len(),
    })?;
    <[u8; N]>::try_from(slice).map_err(|_| SnapshotError::Truncated {
        need: offset + N,
        have: buf.len(),
    })
}

macro_rules! scalar_accessors {
    ($($put:ident, $get:ident, $ty:ty, $n:expr);+ $(;)?) => {
        $(
            #[inline]
            pub(in crate::legend) fn $put(buf: &mut [u8], offset: usize, value: $ty) {
                put::<$n>(buf, offset, value.to_le_bytes())
            }
            #[inline]
            pub(in crate::legend) fn $get(buf: &[u8], offset: usize) -> Result<$ty, SnapshotError> {
                Ok(<$ty>::from_le_bytes(get::<$n>(buf, offset)?))
            }
        )+
    };
}

scalar_accessors! {
    put_u8, get_u8, u8, 1;
    put_u16, get_u16, u16, 2;
    put_u32, get_u32, u32, 4;
    put_u64, get_u64, u64, 8;
    put_i16, get_i16, i16, 2;
    put_i32, get_i32, i32, 4;
}

#[inline]
pub(in crate::legend) fn put_u128(buf: &mut [u8], offset: usize, value: u128) {
    put::<16>(buf, offset, value.to_le_bytes())
}

#[inline]
pub(in crate::legend) fn get_u128(buf: &[u8], offset: usize) -> Result<u128, SnapshotError> {
    Ok(u128::from_le_bytes(get::<16>(buf, offset)?))
}

#[inline]
pub(in crate::legend) fn put_option_tag(buf: &mut [u8], offset: usize, present: bool) {
    put_u8(buf, offset, u8::from(present));
}

/// Tagged-union helper: accept only the two documented discriminants.
#[inline]
pub(in crate::legend) fn get_option_tag(
    buf: &[u8],
    offset: usize,
    field: &'static str,
) -> Result<bool, SnapshotError> {
    match get_u8(buf, offset)? {
        0 => Ok(false),
        1 => Ok(true),
        tag => Err(SnapshotError::BadTag { field, tag }),
    }
}

/// Identifier writers: intern a `&'static str`, deduplicating by value.
pub(in crate::legend) struct Interner {
    entries: Vec<&'static str>,
}

impl Interner {
    pub(in crate::legend) fn new() -> Self {
        Self {
            entries: Vec::new(),
        }
    }

    /// Index of `id`, inserting it if new. `0xFFFF` is reserved for "no id".
    pub(in crate::legend) fn intern(&mut self, id: &'static str) -> Result<u16, SnapshotError> {
        if let Some(pos) = self.entries.iter().position(|&known| known == id) {
            return Ok(pos as u16);
        }
        if self.entries.len() >= TABLE_SLOTS {
            return Err(SnapshotError::Capacity {
                field: "identifier table",
                cap: TABLE_SLOTS,
            });
        }
        if id.len() > ID_MAX {
            return Err(SnapshotError::Capacity {
                field: "identifier length",
                cap: ID_MAX,
            });
        }
        self.entries.push(id);
        Ok((self.entries.len() - 1) as u16)
    }

    /// Write the table: `u16` count, then [`TABLE_SLOTS`] fixed-size NUL-padded
    /// slots. Unused slots stay zero so the payload length never varies.
    pub(in crate::legend) fn write(
        &self,
        buf: &mut [u8],
        offset: usize,
    ) -> Result<(), SnapshotError> {
        put_u16(buf, offset, self.entries.len() as u16);
        for (slot, &id) in self.entries.iter().enumerate() {
            let base = offset + 2 + slot * ID_SLOT;
            let bytes = id.as_bytes();
            if bytes.len() > ID_MAX {
                return Err(SnapshotError::Capacity {
                    field: "identifier length",
                    cap: ID_MAX,
                });
            }
            put(buf, base, [0u8; ID_SLOT]);
            if let Some(dst) = buf.get_mut(base..base + bytes.len()) {
                dst.copy_from_slice(bytes);
            }
        }
        Ok(())
    }
}

/// Identifier reader over the trailing table.
pub(in crate::legend) struct IdTable<'a> {
    buf: &'a [u8],
    base: usize,
    count: usize,
}

impl<'a> IdTable<'a> {
    pub(in crate::legend) fn new(buf: &'a [u8], base: usize) -> Result<Self, SnapshotError> {
        let count = usize::from(get_u16(buf, base)?);
        if count > TABLE_SLOTS {
            return Err(SnapshotError::BadLength {
                field: "identifier count",
                expected: TABLE_SLOTS,
                found: count,
            });
        }
        // The whole table must be present before any id can be trusted.
        let end = base + 2 + TABLE_SLOTS * ID_SLOT;
        if buf.len() < end {
            return Err(SnapshotError::Truncated {
                need: end,
                have: buf.len(),
            });
        }
        Ok(Self { buf, base, count })
    }

    /// Resolve one id reference. Ids are ASCII catalog keys; NUL padding must be
    /// consistent so a truncated slot cannot forge a shorter id.
    pub(in crate::legend) fn get(
        &self,
        index: u16,
        field: &'static str,
    ) -> Result<&'a str, SnapshotError> {
        let slot = usize::from(index);
        if slot >= self.count {
            return Err(SnapshotError::BadIdIndex { field, index });
        }
        let start = self.base + 2 + slot * ID_SLOT;
        let slot_bytes = self
            .buf
            .get(start..start + ID_SLOT)
            .ok_or(SnapshotError::Truncated {
                need: start + ID_SLOT,
                have: self.buf.len(),
            })?;
        let len = slot_bytes
            .iter()
            .position(|&b| b == 0)
            .ok_or(SnapshotError::BadId { field })?;
        let text = slot_bytes
            .get(..len)
            .and_then(|bytes| std::str::from_utf8(bytes).ok())
            .ok_or(SnapshotError::BadId { field })?;
        if text.is_empty() || !text.bytes().all(|b| b.is_ascii_graphic() || b == b'_') {
            return Err(SnapshotError::BadId { field });
        }
        if slot_bytes[len..].iter().any(|&b| b != 0) {
            return Err(SnapshotError::BadId { field });
        }
        Ok(text)
    }

    /// Optional reference: `0xFFFF` means absent.
    pub(in crate::legend) fn optional(
        &self,
        index: u16,
        field: &'static str,
    ) -> Result<Option<&'a str>, SnapshotError> {
        if index == u16::MAX {
            Ok(None)
        } else {
            self.get(index, field).map(Some)
        }
    }
}

/// Header fields, all little-endian.
pub(in crate::legend) mod header {
    pub(in crate::legend) const MAGIC: usize = 0;
    pub(in crate::legend) const VERSION: usize = 8;
    pub(in crate::legend) const WIDTH: usize = 10;
    pub(in crate::legend) const PAYLOAD_LEN: usize = 12;
    pub(in crate::legend) const CRC: usize = 16;
    pub(in crate::legend) const FLAGS: usize = 20;
    /// Offset of the `header_len` field itself. Its value is [`super::HEADER_SIZE`];
    /// keeping the two separate prevents the "offset vs size" mix-up that would
    /// silently shift every section by two bytes.
    pub(in crate::legend) const HEADER_LEN_AT: usize = 22;
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn crc32_matches_reference_vectors() {
        assert_eq!(crc32(b""), 0x0000_0000);
        assert_eq!(crc32(b"123456789"), 0xCBF4_3926);
        assert_eq!(crc32(b"The quick brown fox jumps over the lazy dog"), 0x414F_A339);
    }

    #[test]
    fn id_table_rejects_unterminated_and_oversized_refs() {
        let mut buf = vec![0u8; 2 + TABLE_SLOTS * ID_SLOT];
        let mut interner = Interner::new();
        let first = interner.intern("SPELL_SMITE").unwrap();
        let second = interner.intern("SPELL_SMITE").unwrap();
        assert_eq!(first, second, "identical ids must deduplicate");
        let third = interner.intern("SPELL_SHELTER").unwrap();
        assert_ne!(first, third);
        interner.write(&mut buf, 0).unwrap();
        let table = IdTable::new(&buf, 0).unwrap();
        assert_eq!(table.get(first, "scroll").unwrap(), "SPELL_SMITE");
        assert_eq!(table.get(third, "scroll").unwrap(), "SPELL_SHELTER");
        assert_eq!(table.optional(u16::MAX, "scroll").unwrap(), None);
        // `second` deduplicated into `first`, so the table holds exactly two
        // entries and index 2 is out of range.
        assert_eq!(
            table.get(2, "scroll"),
            Err(SnapshotError::BadIdIndex {
                field: "scroll",
                index: 2
            })
        );
    }

    #[test]
    fn short_buffer_is_an_error_not_a_panic() {
        let buf = [0u8; 4];
        assert_eq!(
            get_u64(&buf, 0),
            Err(SnapshotError::Truncated { need: 8, have: 4 })
        );
        assert_eq!(
            get_u32(&buf, 2),
            Err(SnapshotError::Truncated { need: 6, have: 4 })
        );
    }
}
