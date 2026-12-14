//! Pure-Rust Partition File System (`PFS0`) slice view and streaming reader.
//!
//! Supports both in-memory slices ([`Pfs0View`], e.g. decrypted `ExeFS` partitions)
//! and multi-gigabyte seekable streams ([`Pfs0Archive`], e.g. `.nsp` files) without
//! loading entry payloads into RAM.

use std::io::{Read, Seek, SeekFrom};

use crate::container::{ContainerError, check_range, read_array, read_u32_le, read_u64_le};

/// 4-byte ASCII `PFS0` magic header.
pub const PFS0_MAGIC: [u8; 4] = *b"PFS0";

/// Byte size of the fixed `PFS0` header.
pub const PFS0_HEADER_SIZE: usize = 16;

/// Byte size of one `PFS0` file entry descriptor (`offset`, `size`, `str_offset`, `reserved`).
pub const PFS0_ENTRY_SIZE: usize = 24;

/// Defensive upper bound on the number of entries in a single `PFS0` container.
pub const MAX_PFS0_ENTRIES: usize = 4096;

/// Defensive upper bound on the `PFS0` string table size in bytes (1 MiB).
pub const MAX_PFS0_STRTAB_BYTES: usize = 0x0010_0000;

/// Parsed metadata for a single file inside a `PFS0` archive.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Pfs0Entry {
    /// UTF-8 filename from the string table.
    pub name: String,
    /// Byte offset of the file's payload from the start of the `PFS0` container.
    pub offset: u64,
    /// Byte length of the file's payload.
    pub size: u64,
}

/// Zero-copy borrowed view over an in-memory `PFS0` container.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Pfs0View<'a> {
    data: &'a [u8],
    entries: Vec<Pfs0Entry>,
}

impl<'a> Pfs0View<'a> {
    /// Parses and validates a `PFS0` container from a contiguous byte slice.
    pub fn parse(data: &'a [u8]) -> Result<Self, ContainerError> {
        let total_size = u64::try_from(data.len()).map_err(|_| ContainerError::Overflow)?;
        let header: [u8; PFS0_HEADER_SIZE] = read_array(data, 0)?;
        let (entry_count, strtab_size, table_bytes) = parse_pfs0_header(&header, total_size)?;

        let meta_end = PFS0_HEADER_SIZE
            .checked_add(table_bytes)
            .ok_or(ContainerError::Overflow)?;
        let meta_slice = data
            .get(PFS0_HEADER_SIZE..meta_end)
            .ok_or(ContainerError::Truncated {
                needed: u64::try_from(meta_end).unwrap_or(u64::MAX),
                actual: total_size,
            })?;

        let entries = parse_pfs0_entries(meta_slice, entry_count, strtab_size, total_size)?;
        Ok(Self { data, entries })
    }

    /// Returns all parsed entries in archive order.
    #[must_use]
    pub fn entries(&self) -> &[Pfs0Entry] {
        &self.entries
    }

    /// Returns the payload slice for an entry by exact filename.
    #[must_use]
    pub fn file_bytes(&self, name: &str) -> Option<&'a [u8]> {
        let entry = self.entries.iter().find(|e| e.name == name)?;
        self.entry_bytes(entry).ok()
    }

    /// Returns the payload slice for a specific [`Pfs0Entry`].
    pub fn entry_bytes(&self, entry: &Pfs0Entry) -> Result<&'a [u8], ContainerError> {
        let total = u64::try_from(self.data.len()).map_err(|_| ContainerError::Overflow)?;
        let end_u64 = check_range(entry.offset, entry.size, total)?;
        let start = usize::try_from(entry.offset).map_err(|_| ContainerError::Overflow)?;
        let end = usize::try_from(end_u64).map_err(|_| ContainerError::Overflow)?;
        self.data
            .get(start..end)
            .ok_or(ContainerError::OutOfBounds {
                offset: entry.offset,
                size: entry.size,
                limit: total,
            })
    }
}

/// Streaming `PFS0` archive reader over any `Read + Seek` source.
///
/// Only the header, entry table, and string table are read at open time;
/// file payloads are streamed on demand.
#[derive(Debug)]
pub struct Pfs0Archive<R> {
    reader: R,
    base_offset: u64,
    entries: Vec<Pfs0Entry>,
}

impl<R: Read + Seek> Pfs0Archive<R> {
    /// Opens a `PFS0` archive spanning the entire stream `reader`.
    pub fn open(mut reader: R) -> Result<Self, ContainerError> {
        let total_size = reader.seek(SeekFrom::End(0))?;
        Self::open_subrange(reader, 0, total_size)
    }

    /// Opens a `PFS0` archive located at `[base_offset .. base_offset + total_size)` in `reader`.
    pub fn open_subrange(
        mut reader: R,
        base_offset: u64,
        total_size: u64,
    ) -> Result<Self, ContainerError> {
        let header_len = u64::try_from(PFS0_HEADER_SIZE).map_err(|_| ContainerError::Overflow)?;
        if total_size < header_len {
            return Err(ContainerError::Truncated {
                needed: header_len,
                actual: total_size,
            });
        }

        reader.seek(SeekFrom::Start(base_offset))?;
        let mut header = [0u8; PFS0_HEADER_SIZE];
        reader.read_exact(&mut header)?;

        let (entry_count, strtab_size, table_bytes) = parse_pfs0_header(&header, total_size)?;
        let mut meta = vec![0u8; table_bytes];
        reader.read_exact(&mut meta)?;

        let entries = parse_pfs0_entries(&meta, entry_count, strtab_size, total_size)?;
        Ok(Self {
            reader,
            base_offset,
            entries,
        })
    }

    /// Returns all parsed entries in archive order.
    #[must_use]
    pub fn entries(&self) -> &[Pfs0Entry] {
        &self.entries
    }

    /// Returns the absolute stream offset of `entry` inside the underlying reader.
    pub fn entry_stream_offset(&self, entry: &Pfs0Entry) -> Result<u64, ContainerError> {
        self.base_offset
            .checked_add(entry.offset)
            .ok_or(ContainerError::Overflow)
    }

    /// Reads the complete payload of `entry` into a `Vec<u8>`.
    ///
    /// Rejects entries larger than `max_bytes` before allocating.
    pub fn read_entry_bounded(
        &mut self,
        entry: &Pfs0Entry,
        max_bytes: usize,
    ) -> Result<Vec<u8>, ContainerError> {
        let len = usize::try_from(entry.size).map_err(|_| ContainerError::Overflow)?;
        if len > max_bytes {
            return Err(ContainerError::LimitExceeded {
                what: "pfs0 entry size",
                limit: max_bytes,
                actual: len,
            });
        }
        let stream_pos = self.entry_stream_offset(entry)?;
        self.reader.seek(SeekFrom::Start(stream_pos))?;
        let mut out = vec![0u8; len];
        self.reader.read_exact(&mut out)?;
        Ok(out)
    }

    /// Reads a bounded byte range `[rel_offset .. rel_offset + buf.len())` from `entry`.
    pub fn read_entry_range_exact(
        &mut self,
        entry: &Pfs0Entry,
        rel_offset: u64,
        buf: &mut [u8],
    ) -> Result<(), ContainerError> {
        let req_len = u64::try_from(buf.len()).map_err(|_| ContainerError::Overflow)?;
        let _ = check_range(rel_offset, req_len, entry.size)?;
        let stream_pos = self
            .entry_stream_offset(entry)?
            .checked_add(rel_offset)
            .ok_or(ContainerError::Overflow)?;
        self.reader.seek(SeekFrom::Start(stream_pos))?;
        self.reader.read_exact(buf)?;
        Ok(())
    }

    /// Consumes the archive wrapper and returns the underlying reader.
    #[must_use]
    pub fn into_inner(self) -> R {
        self.reader
    }
}

fn parse_pfs0_header(
    header: &[u8; PFS0_HEADER_SIZE],
    total_size: u64,
) -> Result<(usize, usize, usize), ContainerError> {
    let magic = read_array::<4>(header, 0)?;
    if magic != PFS0_MAGIC {
        return Err(ContainerError::InvalidMagic {
            expected: PFS0_MAGIC,
            found: magic,
        });
    }

    let entry_count =
        usize::try_from(read_u32_le(header, 4)?).map_err(|_| ContainerError::Overflow)?;
    if entry_count > MAX_PFS0_ENTRIES {
        return Err(ContainerError::LimitExceeded {
            what: "pfs0 entry count",
            limit: MAX_PFS0_ENTRIES,
            actual: entry_count,
        });
    }

    let strtab_size =
        usize::try_from(read_u32_le(header, 8)?).map_err(|_| ContainerError::Overflow)?;
    if strtab_size > MAX_PFS0_STRTAB_BYTES {
        return Err(ContainerError::LimitExceeded {
            what: "pfs0 string table",
            limit: MAX_PFS0_STRTAB_BYTES,
            actual: strtab_size,
        });
    }

    let entries_bytes = entry_count
        .checked_mul(PFS0_ENTRY_SIZE)
        .ok_or(ContainerError::Overflow)?;
    let table_bytes = entries_bytes
        .checked_add(strtab_size)
        .ok_or(ContainerError::Overflow)?;
    let data_offset = u64::try_from(
        PFS0_HEADER_SIZE
            .checked_add(table_bytes)
            .ok_or(ContainerError::Overflow)?,
    )
    .map_err(|_| ContainerError::Overflow)?;

    if data_offset > total_size {
        return Err(ContainerError::Truncated {
            needed: data_offset,
            actual: total_size,
        });
    }

    Ok((entry_count, strtab_size, table_bytes))
}

fn parse_pfs0_entries(
    meta: &[u8],
    entry_count: usize,
    strtab_size: usize,
    total_size: u64,
) -> Result<Vec<Pfs0Entry>, ContainerError> {
    let entries_bytes = entry_count
        .checked_mul(PFS0_ENTRY_SIZE)
        .ok_or(ContainerError::Overflow)?;
    let data_offset = u64::try_from(
        PFS0_HEADER_SIZE
            .checked_add(entries_bytes)
            .and_then(|v| v.checked_add(strtab_size))
            .ok_or(ContainerError::Overflow)?,
    )
    .map_err(|_| ContainerError::Overflow)?;

    let strtab = meta
        .get(entries_bytes..entries_bytes.saturating_add(strtab_size))
        .ok_or(ContainerError::Overflow)?;

    let mut entries = Vec::with_capacity(entry_count);
    for idx in 0..entry_count {
        let base = idx
            .checked_mul(PFS0_ENTRY_SIZE)
            .ok_or(ContainerError::Overflow)?;
        let rel_offset = read_u64_le(meta, base)?;
        let size = read_u64_le(meta, base.checked_add(8).ok_or(ContainerError::Overflow)?)?;
        let str_offset = usize::try_from(read_u32_le(
            meta,
            base.checked_add(16).ok_or(ContainerError::Overflow)?,
        )?)
        .map_err(|_| ContainerError::Overflow)?;

        let name_tail = strtab
            .get(str_offset..)
            .ok_or(ContainerError::OutOfBounds {
                offset: u64::try_from(str_offset).unwrap_or(u64::MAX),
                size: 1,
                limit: u64::try_from(strtab_size).unwrap_or(u64::MAX),
            })?;
        let nul_pos = name_tail
            .iter()
            .position(|&b| b == 0)
            .ok_or(ContainerError::InvalidField("unterminated pfs0 filename"))?;
        let name_bytes = name_tail.get(..nul_pos).ok_or(ContainerError::Overflow)?;
        let name = std::str::from_utf8(name_bytes)
            .map_err(|_| ContainerError::InvalidUtf8)?
            .to_owned();
        if name.is_empty() {
            return Err(ContainerError::InvalidField("empty pfs0 filename"));
        }

        let abs_offset = data_offset
            .checked_add(rel_offset)
            .ok_or(ContainerError::Overflow)?;
        let _ = check_range(abs_offset, size, total_size)?;

        entries.push(Pfs0Entry {
            name,
            offset: abs_offset,
            size,
        });
    }

    Ok(entries)
}

#[cfg(test)]
pub(crate) fn build_synthetic_pfs0(files: &[(&str, &[u8])]) -> Vec<u8> {
    let mut strtab = Vec::new();
    let mut str_offsets = Vec::with_capacity(files.len());
    for &(name, _) in files {
        str_offsets.push(u32::try_from(strtab.len()).unwrap_or(0));
        strtab.extend_from_slice(name.as_bytes());
        strtab.push(0);
    }

    let entry_count = u32::try_from(files.len()).unwrap_or(0);
    let strtab_size = u32::try_from(strtab.len()).unwrap_or(0);

    let mut out = Vec::new();
    out.extend_from_slice(&PFS0_MAGIC);
    out.extend_from_slice(&entry_count.to_le_bytes());
    out.extend_from_slice(&strtab_size.to_le_bytes());
    out.extend_from_slice(&0u32.to_le_bytes());

    let mut data_cursor = 0u64;
    for (&(_, payload), &str_off) in files.iter().zip(str_offsets.iter()) {
        let len = u64::try_from(payload.len()).unwrap_or(0);
        out.extend_from_slice(&data_cursor.to_le_bytes());
        out.extend_from_slice(&len.to_le_bytes());
        out.extend_from_slice(&str_off.to_le_bytes());
        out.extend_from_slice(&0u32.to_le_bytes());
        data_cursor = data_cursor.saturating_add(len);
    }

    out.extend_from_slice(&strtab);
    for &(_, payload) in files {
        out.extend_from_slice(payload);
    }
    out
}

#[cfg(test)]
mod tests {
    use std::io::Cursor;

    use super::{
        MAX_PFS0_ENTRIES, MAX_PFS0_STRTAB_BYTES, PFS0_MAGIC, Pfs0Archive, Pfs0View,
        build_synthetic_pfs0,
    };
    use crate::container::ContainerError;

    #[test]
    fn pfs0_view_and_archive_roundtrip_multiple_files() {
        let bytes = build_synthetic_pfs0(&[("main.npdm", b"META1234"), ("main", b"NSO0payload!")]);

        let view = match Pfs0View::parse(&bytes) {
            Ok(v) => v,
            Err(err) => {
                assert_eq!(err.to_string(), "");
                return;
            }
        };
        assert_eq!(view.entries().len(), 2);
        assert_eq!(view.file_bytes("main.npdm"), Some(&b"META1234"[..]));
        assert_eq!(view.file_bytes("main"), Some(&b"NSO0payload!"[..]));
        assert_eq!(view.file_bytes("missing"), None);

        let mut archive = match Pfs0Archive::open(Cursor::new(bytes.clone())) {
            Ok(a) => a,
            Err(err) => {
                assert_eq!(err.to_string(), "");
                return;
            }
        };
        let entries = archive.entries().to_vec();
        assert_eq!(entries.len(), 2);
        // Exact boundary max_bytes == entry.size must succeed.
        assert_eq!(
            archive.read_entry_bounded(&entries[0], 8),
            Ok(b"META1234".to_vec())
        );
        assert_eq!(
            archive.read_entry_bounded(&entries[0], 4),
            Err(ContainerError::LimitExceeded {
                what: "pfs0 entry size",
                limit: 4,
                actual: 8,
            })
        );

        // Minimal 16-byte empty PFS0 archive (total_size == header_len == data_offset).
        let empty_pfs0 = build_synthetic_pfs0(&[]);
        assert_eq!(empty_pfs0.len(), 16);
        let empty_view = Pfs0View::parse(&empty_pfs0);
        assert_eq!(empty_view.as_ref().map(|v| v.entries().len()), Ok(0));
        let empty_arch = Pfs0Archive::open(Cursor::new(empty_pfs0));
        assert_eq!(empty_arch.as_ref().map(|a| a.entries().len()), Ok(0));

        let mut sub = [0u8; 4];
        assert_eq!(
            archive.read_entry_range_exact(&entries[1], 4, &mut sub),
            Ok(())
        );
        assert_eq!(&sub, b"payl");

        // Subrange archive with non-zero base_offset.
        let mut padded = vec![0xeeu8; 32];
        padded.extend_from_slice(&bytes);
        let sub_len = u64::try_from(bytes.len()).unwrap_or(0);
        let mut sub_archive = match Pfs0Archive::open_subrange(Cursor::new(padded), 32, sub_len) {
            Ok(a) => a,
            Err(err) => {
                assert_eq!(err.to_string(), "");
                return;
            }
        };
        let sub_entry = sub_archive.entries()[1].clone();
        assert_eq!(
            sub_archive.entry_stream_offset(&sub_entry),
            Ok(32 + sub_entry.offset)
        );
        assert_eq!(
            sub_archive.read_entry_bounded(&sub_entry, 64),
            Ok(b"NSO0payload!".to_vec())
        );
        let _inner = sub_archive.into_inner();
    }

    #[test]
    fn pfs0_rejects_bad_magic_truncation_limits_and_corrupt_entries() {
        // Truncated header
        assert_eq!(
            Pfs0Archive::open(Cursor::new(vec![0u8; 8])).unwrap_err(),
            ContainerError::Truncated {
                needed: 16,
                actual: 8,
            }
        );

        // Bad magic
        let mut bad_magic = build_synthetic_pfs0(&[("a", b"x")]);
        bad_magic[0] = b'X';
        assert_eq!(
            Pfs0View::parse(&bad_magic),
            Err(ContainerError::InvalidMagic {
                expected: PFS0_MAGIC,
                found: *b"XFS0",
            })
        );

        // Excessive entry count
        let mut too_many = vec![0u8; 16];
        too_many[..4].copy_from_slice(&PFS0_MAGIC);
        let over_entries = u32::try_from(MAX_PFS0_ENTRIES + 1).unwrap_or(u32::MAX);
        too_many[4..8].copy_from_slice(&over_entries.to_le_bytes());
        assert_eq!(
            Pfs0View::parse(&too_many),
            Err(ContainerError::LimitExceeded {
                what: "pfs0 entry count",
                limit: MAX_PFS0_ENTRIES,
                actual: MAX_PFS0_ENTRIES + 1,
            })
        );

        // Excessive string table
        let mut big_strtab = vec![0u8; 16];
        big_strtab[..4].copy_from_slice(&PFS0_MAGIC);
        let over_strtab = u32::try_from(MAX_PFS0_STRTAB_BYTES + 1).unwrap_or(u32::MAX);
        big_strtab[8..12].copy_from_slice(&over_strtab.to_le_bytes());
        assert_eq!(
            Pfs0View::parse(&big_strtab),
            Err(ContainerError::LimitExceeded {
                what: "pfs0 string table",
                limit: MAX_PFS0_STRTAB_BYTES,
                actual: MAX_PFS0_STRTAB_BYTES + 1,
            })
        );

        // Exact MAX_PFS0_ENTRIES passes the limit check (fails later with Truncated).
        let mut at_max_entries = vec![0u8; 16];
        at_max_entries[..4].copy_from_slice(&PFS0_MAGIC);
        let max_entries_u32 = u32::try_from(MAX_PFS0_ENTRIES).unwrap_or(0);
        at_max_entries[4..8].copy_from_slice(&max_entries_u32.to_le_bytes());
        assert!(matches!(
            Pfs0View::parse(&at_max_entries),
            Err(ContainerError::Truncated { .. })
        ));

        // Exact MAX_PFS0_STRTAB_BYTES passes the limit check (fails later with Truncated).
        let mut at_max_strtab = vec![0u8; 16];
        at_max_strtab[..4].copy_from_slice(&PFS0_MAGIC);
        let max_strtab_u32 = u32::try_from(MAX_PFS0_STRTAB_BYTES).unwrap_or(0);
        at_max_strtab[8..12].copy_from_slice(&max_strtab_u32.to_le_bytes());
        assert!(matches!(
            Pfs0View::parse(&at_max_strtab),
            Err(ContainerError::Truncated { .. })
        ));

        // Truncated metadata table (data_offset > total_size by 24 bytes, not just +1).
        let mut trunc_meta = vec![0u8; 20];
        trunc_meta[..4].copy_from_slice(&PFS0_MAGIC);
        trunc_meta[4..8].copy_from_slice(&1u32.to_le_bytes());
        trunc_meta[8..12].copy_from_slice(&4u32.to_le_bytes());
        assert_eq!(
            Pfs0View::parse(&trunc_meta),
            Err(ContainerError::Truncated {
                needed: 44,
                actual: 20,
            })
        );
        // Also check when total_size == data_offset - 1 (distinguishes > from ==).
        let mut trunc_by_one = vec![0u8; 19];
        trunc_by_one[..4].copy_from_slice(&PFS0_MAGIC);
        trunc_by_one[8..12].copy_from_slice(&4u32.to_le_bytes());
        assert_eq!(
            Pfs0View::parse(&trunc_by_one),
            Err(ContainerError::Truncated {
                needed: 20,
                actual: 19,
            })
        );

        // Unterminated filename (no NUL byte)
        let mut no_nul = build_synthetic_pfs0(&[("ab", b"1")]);
        // strtab is at 16 + 24 = 40..43 ("ab\0")
        no_nul[42] = b'c';
        assert_eq!(
            Pfs0View::parse(&no_nul),
            Err(ContainerError::InvalidField("unterminated pfs0 filename"))
        );

        // Empty filename
        let empty_name = build_synthetic_pfs0(&[("", b"1")]);
        assert_eq!(
            Pfs0View::parse(&empty_name),
            Err(ContainerError::InvalidField("empty pfs0 filename"))
        );

        // Invalid UTF-8 filename
        let mut bad_utf8 = build_synthetic_pfs0(&[("ab", b"1")]);
        bad_utf8[40] = 0xff;
        assert_eq!(Pfs0View::parse(&bad_utf8), Err(ContainerError::InvalidUtf8));

        // Out-of-bounds payload size
        let mut oob = build_synthetic_pfs0(&[("a", b"1")]);
        // entry.size is at offset 16 + 8 = 24
        oob[24..32].copy_from_slice(&999u64.to_le_bytes());
        assert!(matches!(
            Pfs0View::parse(&oob),
            Err(ContainerError::OutOfBounds { .. })
        ));
    }
}
