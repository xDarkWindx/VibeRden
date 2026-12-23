//! Pure-Rust streaming Nintendo Switch Game Card Image (`.xci`) and Hashed File System
//! (`HFS0`) parser and program extractor.
//!
//! Only headers, entry tables, string tables, and `0xC00`-byte NCA headers are read at open
//! time; multi-gigabyte cartridge payloads are streamed on demand without loading into RAM.

use std::io::{Read, Seek, SeekFrom};

use crate::container::crypto::sha256;
use crate::container::keys::KeySet;
use crate::container::nca::{NCA_HEADER_SIZE, NcaArchive, NcaContentType};
use crate::container::nsp::{
    ExtractedNspProgram, ExtractedRomFs, find_ticket_titlekey, nca_has_romfs_section,
    parse_common_ticket, pick_program,
};
use crate::container::{ContainerError, check_range, read_array, read_u32_le, read_u64_le};

/// 4-byte ASCII `HEAD` magic located at offset `0x100` in an `.xci` cartridge header.
pub const XCI_MAGIC: [u8; 4] = *b"HEAD";

/// Byte size of the fixed `.xci` cartridge header (`0x200`).
pub const XCI_HEADER_SIZE: usize = 0x200;

/// Byte offset of the `HEAD` magic within the `.xci` header.
pub const XCI_MAGIC_OFFSET: usize = 0x100;

/// Optional prepended Key Area byte length (`0x1000`) present in full cartridge dumps.
pub const XCI_KEY_AREA_SIZE: usize = 0x1000;

/// Byte offset of the `HEAD` magic when a `0x1000`-byte Key Area is prepended (`0x1100`).
pub const XCI_KEY_AREA_MAGIC_OFFSET: usize = XCI_KEY_AREA_SIZE + XCI_MAGIC_OFFSET;

/// Byte offset of the root `HFS0` partition offset field (`u64` LE) in the `.xci` header.
pub const XCI_HFS0_OFFSET_FIELD: usize = 0x130;

/// Byte offset of the root `HFS0` header size field (`u64` LE) in the `.xci` header.
pub const XCI_HFS0_HEADER_SIZE_FIELD: usize = 0x138;

/// 4-byte ASCII `HFS0` magic header.
pub const HFS0_MAGIC: [u8; 4] = *b"HFS0";

/// Byte size of the fixed `HFS0` header (`magic`, `entry_count`, `strtab_size`, `reserved`).
pub const HFS0_HEADER_SIZE: usize = 16;

/// Byte size of one `HFS0` file entry descriptor (`offset`, `size`, `str_offset`, `hash_size`,
/// `reserved`, `sha256`).
pub const HFS0_ENTRY_SIZE: usize = 64;

/// Defensive upper bound on the number of entries in a single `HFS0` container.
pub const MAX_HFS0_ENTRIES: usize = 4096;

/// Defensive upper bound on the `HFS0` string table size in bytes (1 MiB).
pub const MAX_HFS0_STRTAB_BYTES: usize = 0x0010_0000;

/// Name of the primary application content partition inside an `.xci` root `HFS0`.
pub const XCI_SECURE_PARTITION: &str = "secure";

const MAX_TICKET_BYTES: usize = 4096;
/// Defensive upper bound on the leading hashed region of a single `HFS0` entry (16 MiB).
pub const MAX_HFS0_HASH_BYTES: usize = 0x0100_0000;

/// Parsed metadata for a single file or partition inside an `HFS0` archive.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Hfs0Entry {
    /// UTF-8 filename from the string table.
    pub name: String,
    /// Byte offset of the entry payload from the start of the enclosing `HFS0` container.
    pub offset: u64,
    /// Byte length of the entry payload.
    pub size: u64,
    /// Byte length of the leading region covered by `sha256`.
    pub hash_size: u32,
    /// Expected SHA-256 digest of the entry's leading `hash_size` bytes.
    pub sha256: [u8; 32],
}

/// Streaming `HFS0` archive reader over any `Read + Seek` source.
#[derive(Debug)]
pub struct Hfs0Archive<R> {
    reader: R,
    base_offset: u64,
    entries: Vec<Hfs0Entry>,
}

impl<R: Read + Seek> Hfs0Archive<R> {
    /// Opens an `HFS0` archive spanning the entire stream `reader`.
    pub fn open(mut reader: R) -> Result<Self, ContainerError> {
        let total_size = reader.seek(SeekFrom::End(0))?;
        Self::open_subrange(reader, 0, total_size)
    }

    /// Opens an `HFS0` archive located at `[base_offset .. base_offset + total_size)` in `reader`.
    pub fn open_subrange(
        mut reader: R,
        base_offset: u64,
        total_size: u64,
    ) -> Result<Self, ContainerError> {
        let header_len = u64::try_from(HFS0_HEADER_SIZE).map_err(|_| ContainerError::Overflow)?;
        if total_size < header_len {
            return Err(ContainerError::Truncated {
                needed: header_len,
                actual: total_size,
            });
        }

        reader.seek(SeekFrom::Start(base_offset))?;
        let mut header = [0u8; HFS0_HEADER_SIZE];
        reader.read_exact(&mut header)?;

        let (entry_count, strtab_size, table_bytes) = parse_hfs0_header(&header, total_size)?;
        let mut meta = vec![0u8; table_bytes];
        reader.read_exact(&mut meta)?;

        let entries = parse_hfs0_entries(&meta, entry_count, strtab_size, total_size)?;
        Ok(Self {
            reader,
            base_offset,
            entries,
        })
    }

    /// Returns all parsed entries in archive order.
    #[must_use]
    pub fn entries(&self) -> &[Hfs0Entry] {
        &self.entries
    }

    /// Looks up an entry by exact filename.
    #[must_use]
    pub fn find_entry(&self, name: &str) -> Option<&Hfs0Entry> {
        self.entries.iter().find(|e| e.name == name)
    }

    /// Returns the absolute stream offset of `entry` inside the underlying reader.
    pub fn entry_stream_offset(&self, entry: &Hfs0Entry) -> Result<u64, ContainerError> {
        self.base_offset
            .checked_add(entry.offset)
            .ok_or(ContainerError::Overflow)
    }

    /// Verifies the SHA-256 digest of `entry`'s leading `hash_size` bytes when `hash_size > 0`.
    ///
    /// Fails closed if `hash_size > entry.size`, exceeds [`MAX_HFS0_HASH_BYTES`], or if the
    /// computed digest does not match `entry.sha256`.
    pub fn verify_entry_hash(&mut self, entry: &Hfs0Entry) -> Result<(), ContainerError> {
        if entry.hash_size == 0 {
            return Ok(());
        }
        let hash_len_u64 = u64::from(entry.hash_size);
        let _ = check_range(0, hash_len_u64, entry.size)?;
        let hash_len = usize::try_from(entry.hash_size).map_err(|_| ContainerError::Overflow)?;
        if hash_len > MAX_HFS0_HASH_BYTES {
            return Err(ContainerError::LimitExceeded {
                what: "hfs0 entry hash_size",
                limit: MAX_HFS0_HASH_BYTES,
                actual: hash_len,
            });
        }
        let mut buf = vec![0u8; hash_len];
        self.read_entry_range_exact(entry, 0, &mut buf)?;
        if sha256(&buf) != entry.sha256 {
            return Err(ContainerError::InvalidField("hfs0 entry sha256 mismatch"));
        }
        Ok(())
    }

    /// Reads the complete payload of `entry` into a `Vec<u8>`, rejecting sizes above `max_bytes`
    /// and verifying the entry's SHA-256 digest when `hash_size > 0`.
    pub fn read_entry_bounded(
        &mut self,
        entry: &Hfs0Entry,
        max_bytes: usize,
    ) -> Result<Vec<u8>, ContainerError> {
        let len = usize::try_from(entry.size).map_err(|_| ContainerError::Overflow)?;
        if len > max_bytes {
            return Err(ContainerError::LimitExceeded {
                what: "hfs0 entry size",
                limit: max_bytes,
                actual: len,
            });
        }
        let stream_pos = self.entry_stream_offset(entry)?;
        self.reader.seek(SeekFrom::Start(stream_pos))?;
        let mut out = vec![0u8; len];
        self.reader.read_exact(&mut out)?;
        if entry.hash_size > 0 {
            let hash_len =
                usize::try_from(entry.hash_size).map_err(|_| ContainerError::Overflow)?;
            let prefix = out.get(..hash_len).ok_or(ContainerError::OutOfBounds {
                offset: 0,
                size: u64::from(entry.hash_size),
                limit: entry.size,
            })?;
            if sha256(prefix) != entry.sha256 {
                return Err(ContainerError::InvalidField("hfs0 entry sha256 mismatch"));
            }
        }
        Ok(out)
    }

    /// Reads a bounded byte range `[rel_offset .. rel_offset + buf.len())` from `entry`.
    pub fn read_entry_range_exact(
        &mut self,
        entry: &Hfs0Entry,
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

/// Parsed `.xci` cartridge header metadata.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct XciHeaderInfo {
    /// Absolute byte offset of the root `HFS0` partition table.
    pub hfs0_offset: u64,
    /// Declared byte size of the root `HFS0` header + entry table + string table.
    pub hfs0_header_size: u64,
}

/// Streaming `.xci` cartridge reader exposing the root `HFS0` partition table and inner
/// partitions (`"secure"`, `"normal"`, `"update"`, etc.).
#[derive(Debug)]
pub struct XciArchive<R> {
    header: XciHeaderInfo,
    root_hfs0: Hfs0Archive<R>,
}

impl<R: Read + Seek> XciArchive<R> {
    /// Opens and validates an `.xci` cartridge stream and its root `HFS0` partition table.
    pub fn open(mut reader: R) -> Result<Self, ContainerError> {
        let total_size = reader.seek(SeekFrom::End(0))?;
        let min_xci = u64::try_from(XCI_HEADER_SIZE).map_err(|_| ContainerError::Overflow)?;
        if total_size < min_xci {
            return Err(ContainerError::Truncated {
                needed: min_xci,
                actual: total_size,
            });
        }

        reader.seek(SeekFrom::Start(0))?;
        let mut raw_header = [0u8; XCI_HEADER_SIZE];
        reader.read_exact(&mut raw_header)?;

        let mut key_area_offset = 0u64;
        let magic = read_array::<4>(&raw_header, XCI_MAGIC_OFFSET)?;
        if magic != XCI_MAGIC {
            let ka_size = u64::try_from(XCI_KEY_AREA_SIZE).map_err(|_| ContainerError::Overflow)?;
            let ka_min = ka_size
                .checked_add(min_xci)
                .ok_or(ContainerError::Overflow)?;
            let mut found_key_area = false;
            if total_size >= ka_min {
                reader.seek(SeekFrom::Start(ka_size))?;
                let mut ka_header = [0u8; XCI_HEADER_SIZE];
                reader.read_exact(&mut ka_header)?;
                if read_array::<4>(&ka_header, XCI_MAGIC_OFFSET)? == XCI_MAGIC {
                    raw_header = ka_header;
                    key_area_offset = ka_size;
                    found_key_area = true;
                }
            }
            if !found_key_area {
                return Err(ContainerError::InvalidMagic {
                    expected: XCI_MAGIC,
                    found: magic,
                });
            }
        }

        let raw_hfs0_offset = read_u64_le(&raw_header, XCI_HFS0_OFFSET_FIELD)?;
        let hfs0_header_size = read_u64_le(&raw_header, XCI_HFS0_HEADER_SIZE_FIELD)?;
        let min_hfs0 = u64::try_from(HFS0_HEADER_SIZE).map_err(|_| ContainerError::Overflow)?;
        if raw_hfs0_offset < min_xci || hfs0_header_size < min_hfs0 {
            return Err(ContainerError::InvalidField("xci hfs0 header bounds"));
        }
        let hfs0_offset = raw_hfs0_offset
            .checked_add(key_area_offset)
            .ok_or(ContainerError::Overflow)?;
        let _ = check_range(hfs0_offset, hfs0_header_size, total_size)?;

        let root_span = total_size
            .checked_sub(hfs0_offset)
            .ok_or(ContainerError::Overflow)?;
        let root_hfs0 = Hfs0Archive::open_subrange(reader, hfs0_offset, root_span)?;
        Ok(Self {
            header: XciHeaderInfo {
                hfs0_offset,
                hfs0_header_size,
            },
            root_hfs0,
        })
    }

    /// Returns the parsed `.xci` cartridge header fields.
    #[must_use]
    pub const fn header(&self) -> XciHeaderInfo {
        self.header
    }

    /// Returns all root `HFS0` partition entries (e.g. `"update"`, `"normal"`, `"secure"`).
    #[must_use]
    pub fn root_entries(&self) -> &[Hfs0Entry] {
        self.root_hfs0.entries()
    }

    /// Opens a named inner `HFS0` partition (such as `"secure"`), verifying its root `HFS0`
    /// SHA-256 hash when `hash_size > 0` and consuming the outer reader.
    pub fn open_partition(mut self, name: &str) -> Result<Hfs0Archive<R>, ContainerError> {
        let entry = self
            .root_hfs0
            .find_entry(name)
            .ok_or(ContainerError::InvalidField("missing xci partition"))?
            .clone();
        self.root_hfs0.verify_entry_hash(&entry)?;
        let abs_offset = self.root_hfs0.entry_stream_offset(&entry)?;
        let reader = self.root_hfs0.into_inner();
        Hfs0Archive::open_subrange(reader, abs_offset, entry.size)
    }

    /// Opens the `"secure"` `HFS0` partition containing application `.nca` entries.
    pub fn open_secure_partition(self) -> Result<Hfs0Archive<R>, ContainerError> {
        self.open_partition(XCI_SECURE_PARTITION)
    }
}

/// Streaming `.xci` program and `RomFS` extractor reusing the NCA3 decryption pipeline.
#[derive(Debug, Clone, Copy, Default)]
pub struct XciProgramExtractor;

impl XciProgramExtractor {
    /// Extracts the first program ([`Self::extract_program`] with index 0).
    pub fn extract<R: Read + Seek>(
        reader: R,
        keys: &KeySet,
    ) -> Result<ExtractedNspProgram, ContainerError> {
        Self::extract_program(reader, keys, 0)
    }

    /// Extracts the `ExeFS` and lazy `RomFS` descriptor of program `index` from an `.xci` stream.
    pub fn extract_program<R: Read + Seek>(
        reader: R,
        keys: &KeySet,
        index: u8,
    ) -> Result<ExtractedNspProgram, ContainerError> {
        let xci = XciArchive::open(reader)?;
        let mut secure = xci.open_secure_partition()?;
        let entries = secure.entries().to_vec();

        let mut tickets = Vec::new();
        for entry in &entries {
            if has_ascii_extension(&entry.name, ".tik") {
                let raw_tik = secure.read_entry_bounded(entry, MAX_TICKET_BYTES)?;
                if let Ok(ticket) = parse_common_ticket(&raw_tik) {
                    tickets.push(ticket);
                }
            }
        }

        let min_hdr = u64::try_from(NCA_HEADER_SIZE).map_err(|_| ContainerError::Overflow)?;
        let mut programs = Vec::new();
        for entry in &entries {
            if !has_ascii_extension(&entry.name, ".nca") || entry.size < min_hdr {
                continue;
            }
            let mut raw_header = [0u8; NCA_HEADER_SIZE];
            secure.read_entry_range_exact(entry, 0, &mut raw_header)?;
            let hdr_info = NcaArchive::<R>::parse_header_only(&raw_header, keys)?;
            if hdr_info.content_type == NcaContentType::Program {
                programs.push((hdr_info.title_id, (entry, hdr_info.rights_id)));
            }
        }

        let (entry, rights_id) =
            pick_program(&programs, index).ok_or(ContainerError::MissingProgramNca)?;
        secure.verify_entry_hash(entry)?;
        let (program_nca_offset, program_nca_size) =
            (secure.entry_stream_offset(entry)?, entry.size);
        let ticket_titlekey = find_ticket_titlekey(&tickets, rights_id);

        let inner_reader = secure.into_inner();
        let mut nca = NcaArchive::open(
            inner_reader,
            program_nca_offset,
            program_nca_size,
            keys,
            ticket_titlekey,
        )?;
        let title_id = nca.header().title_id;
        let exefs = nca.read_exefs_files()?;
        let romfs_region = nca.romfs_view()?;

        Ok(ExtractedNspProgram {
            title_id,
            exefs,
            romfs_region,
            program_nca_offset,
            program_nca_size,
        })
    }

    /// Extracts the first `Data`, `PublicData`, or `Program` NCA `RomFS` region from an `.xci`
    /// stream (used for DLC / add-on content overlays).
    pub fn extract_romfs_region<R: Read + Seek>(
        reader: R,
        keys: &KeySet,
    ) -> Result<ExtractedRomFs, ContainerError> {
        let xci = XciArchive::open(reader)?;
        let mut secure = xci.open_secure_partition()?;
        let entries = secure.entries().to_vec();

        let mut tickets = Vec::new();
        for entry in &entries {
            if has_ascii_extension(&entry.name, ".tik") {
                let raw_tik = secure.read_entry_bounded(entry, MAX_TICKET_BYTES)?;
                if let Ok(ticket) = parse_common_ticket(&raw_tik) {
                    tickets.push(ticket);
                }
            }
        }

        let min_hdr = u64::try_from(NCA_HEADER_SIZE).map_err(|_| ContainerError::Overflow)?;
        let mut data_candidate = None;
        let mut program_fallback = None;
        for entry in &entries {
            if !has_ascii_extension(&entry.name, ".nca") || entry.size < min_hdr {
                continue;
            }
            let mut raw_header = [0u8; NCA_HEADER_SIZE];
            secure.read_entry_range_exact(entry, 0, &mut raw_header)?;
            let hdr_info = NcaArchive::<R>::parse_header_only(&raw_header, keys)?;
            if !nca_has_romfs_section(&hdr_info) {
                continue;
            }
            match hdr_info.content_type {
                NcaContentType::Data | NcaContentType::PublicData => {
                    secure.verify_entry_hash(entry)?;
                    let nca_offset = secure.entry_stream_offset(entry)?;
                    data_candidate = Some((nca_offset, entry.size, hdr_info.rights_id));
                    break;
                }
                NcaContentType::Program => {
                    secure.verify_entry_hash(entry)?;
                    let nca_offset = secure.entry_stream_offset(entry)?;
                    let _ = program_fallback.get_or_insert((
                        nca_offset,
                        entry.size,
                        hdr_info.rights_id,
                    ));
                }
                _ => {}
            }
        }

        let (nca_offset, nca_size, rights_id) = data_candidate
            .or(program_fallback)
            .ok_or(ContainerError::InvalidField("xci missing romfs nca"))?;
        let ticket_titlekey = find_ticket_titlekey(&tickets, rights_id);
        let inner_reader = secure.into_inner();
        let nca = NcaArchive::open(inner_reader, nca_offset, nca_size, keys, ticket_titlekey)?;
        let title_id = nca.header().title_id;
        let region = nca
            .romfs_view()?
            .ok_or(ContainerError::InvalidField("nca missing romfs section"))?;
        Ok(ExtractedRomFs {
            title_id,
            nca_offset,
            region,
        })
    }
}

fn parse_hfs0_header(
    header: &[u8; HFS0_HEADER_SIZE],
    total_size: u64,
) -> Result<(usize, usize, usize), ContainerError> {
    let magic = read_array::<4>(header, 0)?;
    if magic != HFS0_MAGIC {
        return Err(ContainerError::InvalidMagic {
            expected: HFS0_MAGIC,
            found: magic,
        });
    }

    let entry_count =
        usize::try_from(read_u32_le(header, 4)?).map_err(|_| ContainerError::Overflow)?;
    if entry_count > MAX_HFS0_ENTRIES {
        return Err(ContainerError::LimitExceeded {
            what: "hfs0 entry count",
            limit: MAX_HFS0_ENTRIES,
            actual: entry_count,
        });
    }

    let strtab_size =
        usize::try_from(read_u32_le(header, 8)?).map_err(|_| ContainerError::Overflow)?;
    if strtab_size > MAX_HFS0_STRTAB_BYTES {
        return Err(ContainerError::LimitExceeded {
            what: "hfs0 string table",
            limit: MAX_HFS0_STRTAB_BYTES,
            actual: strtab_size,
        });
    }

    let entries_bytes = entry_count
        .checked_mul(HFS0_ENTRY_SIZE)
        .ok_or(ContainerError::Overflow)?;
    let table_bytes = entries_bytes
        .checked_add(strtab_size)
        .ok_or(ContainerError::Overflow)?;
    let data_offset = u64::try_from(
        HFS0_HEADER_SIZE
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

fn parse_hfs0_entries(
    meta: &[u8],
    entry_count: usize,
    strtab_size: usize,
    total_size: u64,
) -> Result<Vec<Hfs0Entry>, ContainerError> {
    let entries_bytes = entry_count
        .checked_mul(HFS0_ENTRY_SIZE)
        .ok_or(ContainerError::Overflow)?;
    let data_offset = u64::try_from(
        HFS0_HEADER_SIZE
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
            .checked_mul(HFS0_ENTRY_SIZE)
            .ok_or(ContainerError::Overflow)?;
        let rel_offset = read_u64_le(meta, base)?;
        let size = read_u64_le(meta, base.checked_add(8).ok_or(ContainerError::Overflow)?)?;
        let str_offset = usize::try_from(read_u32_le(
            meta,
            base.checked_add(16).ok_or(ContainerError::Overflow)?,
        )?)
        .map_err(|_| ContainerError::Overflow)?;
        let hash_size = read_u32_le(meta, base.checked_add(20).ok_or(ContainerError::Overflow)?)?;
        let sha256 = read_array::<32>(meta, base.checked_add(32).ok_or(ContainerError::Overflow)?)?;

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
            .ok_or(ContainerError::InvalidField("unterminated hfs0 filename"))?;
        let name_bytes = name_tail.get(..nul_pos).ok_or(ContainerError::Overflow)?;
        let name = std::str::from_utf8(name_bytes)
            .map_err(|_| ContainerError::InvalidUtf8)?
            .to_owned();
        if name.is_empty() {
            return Err(ContainerError::InvalidField("empty hfs0 filename"));
        }

        let abs_offset = data_offset
            .checked_add(rel_offset)
            .ok_or(ContainerError::Overflow)?;
        let _ = check_range(abs_offset, size, total_size)?;

        entries.push(Hfs0Entry {
            name,
            offset: abs_offset,
            size,
            hash_size,
            sha256,
        });
    }

    Ok(entries)
}

fn has_ascii_extension(name: &str, ext: &str) -> bool {
    name.len() >= ext.len()
        && name
            .get(name.len().saturating_sub(ext.len())..)
            .is_some_and(|tail| tail.eq_ignore_ascii_case(ext))
}

/// Builds a synthetic `HFS0` container for deterministic tests.
#[must_use]
pub fn build_synthetic_hfs0(files: &[(&str, &[u8])]) -> Vec<u8> {
    let mut strtab = Vec::new();
    let mut str_offsets = Vec::with_capacity(files.len());
    for (name, _) in files {
        str_offsets.push(u32::try_from(strtab.len()).unwrap_or(0));
        strtab.extend_from_slice(name.as_bytes());
        strtab.push(0);
    }
    let rem = strtab.len() % 0x20;
    if rem != 0 {
        strtab.resize(
            strtab.len().saturating_add(0x20usize.saturating_sub(rem)),
            0,
        );
    }

    let mut out = Vec::new();
    out.extend_from_slice(&HFS0_MAGIC);
    out.extend_from_slice(&u32::try_from(files.len()).unwrap_or(0).to_le_bytes());
    out.extend_from_slice(&u32::try_from(strtab.len()).unwrap_or(0).to_le_bytes());
    out.extend_from_slice(&0u32.to_le_bytes());

    let mut rel_offset: u64 = 0;
    for (idx, (_, payload)) in files.iter().enumerate() {
        let size = u64::try_from(payload.len()).unwrap_or(0);
        let hash_size = u32::try_from(payload.len().min(0x200)).unwrap_or(0);
        let hash = crate::container::crypto::sha256(
            payload
                .get(..usize::try_from(hash_size).unwrap_or(0))
                .unwrap_or(&[]),
        );
        out.extend_from_slice(&rel_offset.to_le_bytes());
        out.extend_from_slice(&size.to_le_bytes());
        out.extend_from_slice(&str_offsets.get(idx).copied().unwrap_or(0).to_le_bytes());
        out.extend_from_slice(&hash_size.to_le_bytes());
        out.extend_from_slice(&0u64.to_le_bytes());
        out.extend_from_slice(&hash);
        rel_offset = rel_offset.saturating_add(size);
    }
    out.extend_from_slice(&strtab);
    for (_, payload) in files {
        out.extend_from_slice(payload);
    }
    out
}

/// Builds a synthetic `.xci` cartridge image containing a root `HFS0` with a `"secure"` `HFS0`
/// partition populated with `secure_files`.
#[must_use]
pub fn build_synthetic_xci(secure_files: &[(&str, &[u8])]) -> Vec<u8> {
    let secure_hfs0 = build_synthetic_hfs0(secure_files);
    let root_hfs0 = build_synthetic_hfs0(&[(XCI_SECURE_PARTITION, &secure_hfs0)]);
    let hfs0_offset = u64::try_from(XCI_HEADER_SIZE).unwrap_or(0x200);
    // Root HFS0 header size = 16 + 1*64 + strtab_len; read from root_hfs0 header.
    let strtab_len = u64::from(read_u32_le(&root_hfs0, 8).unwrap_or(0));
    let hfs0_header_size = 80u64.saturating_add(strtab_len);

    let mut out = vec![0u8; XCI_HEADER_SIZE];
    if let Some(slot) = out.get_mut(XCI_MAGIC_OFFSET..XCI_MAGIC_OFFSET + 4) {
        slot.copy_from_slice(&XCI_MAGIC);
    }
    if let Some(slot) = out.get_mut(XCI_HFS0_OFFSET_FIELD..XCI_HFS0_OFFSET_FIELD + 8) {
        slot.copy_from_slice(&hfs0_offset.to_le_bytes());
    }
    if let Some(slot) = out.get_mut(XCI_HFS0_HEADER_SIZE_FIELD..XCI_HFS0_HEADER_SIZE_FIELD + 8) {
        slot.copy_from_slice(&hfs0_header_size.to_le_bytes());
    }
    out.extend_from_slice(&root_hfs0);
    out
}

#[cfg(test)]
#[expect(
    clippy::arithmetic_side_effects,
    clippy::cast_possible_truncation,
    reason = "synthetic XCI/HFS0 test fixtures use concise offset arithmetic"
)]
mod tests {
    use std::io::Cursor;

    use super::{
        HFS0_ENTRY_SIZE, HFS0_HEADER_SIZE, HFS0_MAGIC, Hfs0Archive, MAX_HFS0_ENTRIES,
        MAX_HFS0_STRTAB_BYTES, XCI_HEADER_SIZE, XCI_HFS0_HEADER_SIZE_FIELD, XCI_HFS0_OFFSET_FIELD,
        XCI_MAGIC, XCI_MAGIC_OFFSET, XCI_SECURE_PARTITION, XciArchive, XciProgramExtractor,
        build_synthetic_hfs0, build_synthetic_xci,
    };
    use crate::container::ContainerError;
    use crate::container::crypto::{Aes128, NintendoAes128Xts, aes_128_ctr_apply};
    use crate::container::keys::KeySet;
    use crate::container::nca::{
        IVFC_MAGIC, NCA_HEADER_SIZE, NCA3_MAGIC, NcaContentType, NcaEncryptionType,
    };
    use crate::container::pfs0::build_synthetic_pfs0;

    fn build_minimal_program_nca(
        title_id: u64,
        exefs_files: Option<&[(&str, &[u8])]>,
        romfs_payload: Option<&[u8]>,
        content_type: NcaContentType,
    ) -> (Vec<u8>, KeySet) {
        let header_key = [0x11u8; 32];
        let kak_app = [0x22u8; 16];
        let section_key = [0x33u8; 16];

        let mut header = [0u8; NCA_HEADER_SIZE];
        header[0x200..0x204].copy_from_slice(&NCA3_MAGIC);
        header[0x205] = content_type as u8;
        header[0x210..0x218].copy_from_slice(&title_id.to_le_bytes());
        let enc_slot2 = Aes128::new(&kak_app).encrypt_block(&section_key);
        header[0x320..0x330].copy_from_slice(&enc_slot2);

        let mut body = Vec::new();
        let mut next_sector: u32 = 6;

        if let Some(files) = exefs_files {
            let pfs0 = build_synthetic_pfs0(files);
            let mut sec = vec![0u8; 0x200];
            sec.extend_from_slice(&pfs0);
            let rem = sec.len() & 0x1ff;
            if rem != 0 {
                sec.resize(sec.len() + (0x200 - rem), 0);
            }
            let start_sec = next_sector;
            let end_sec = start_sec + u32::try_from(sec.len() / 0x200).unwrap();
            next_sector = end_sec;

            header[0x240..0x244].copy_from_slice(&start_sec.to_le_bytes());
            header[0x244..0x248].copy_from_slice(&end_sec.to_le_bytes());
            header[0x400..0x402].copy_from_slice(&2u16.to_le_bytes());
            header[0x402] = 1; // PartitionFs
            header[0x403] = 2; // HierarchicalSha256
            header[0x404] = NcaEncryptionType::AesCtr as u8;
            header[0x408 + 0x24..0x408 + 0x28].copy_from_slice(&2u32.to_le_bytes());
            header[0x408 + 0x38..0x408 + 0x40].copy_from_slice(&0x200u64.to_le_bytes());
            header[0x408 + 0x40..0x408 + 0x48].copy_from_slice(&(pfs0.len() as u64).to_le_bytes());
            header[0x540..0x548].copy_from_slice(&0x0102_0304_0506_0708u64.to_le_bytes());

            let sec_offset = u64::from(start_sec) * 0x200;
            aes_128_ctr_apply(
                &section_key,
                0x0102_0304_0506_0708u64.to_be_bytes(),
                sec_offset,
                &mut sec,
            );
            body.extend_from_slice(&sec);
        }

        if let Some(romfs) = romfs_payload {
            let mut sec = romfs.to_vec();
            let rem = sec.len() & 0x1ff;
            if rem != 0 {
                sec.resize(sec.len() + (0x200 - rem), 0);
            }
            let start_sec = next_sector;
            let end_sec = start_sec + u32::try_from(sec.len() / 0x200).unwrap();

            let fs_off = 0x600;
            header[0x250..0x254].copy_from_slice(&start_sec.to_le_bytes());
            header[0x254..0x258].copy_from_slice(&end_sec.to_le_bytes());
            header[fs_off..fs_off + 2].copy_from_slice(&2u16.to_le_bytes());
            header[fs_off + 2] = 0; // RomFs
            header[fs_off + 3] = 3; // HierarchicalIntegrity
            header[fs_off + 4] = NcaEncryptionType::None as u8;
            header[fs_off + 8..fs_off + 12].copy_from_slice(&IVFC_MAGIC);
            header[fs_off + 0x14..fs_off + 0x18].copy_from_slice(&7u32.to_le_bytes());
            // Level 6 descriptor at fs_hdr + 0x18 + 5*0x18 = fs_hdr + 0x90
            let lvl6 = fs_off + 0x90;
            header[lvl6..lvl6 + 8].copy_from_slice(&0u64.to_le_bytes());
            header[lvl6 + 8..lvl6 + 16].copy_from_slice(&(romfs.len() as u64).to_le_bytes());
            body.extend_from_slice(&sec);
        }

        let xts = NintendoAes128Xts::new(&header_key);
        xts.encrypt_sectors(0, &mut header).unwrap();

        let mut nca = Vec::with_capacity(header.len() + body.len());
        nca.extend_from_slice(&header);
        nca.extend_from_slice(&body);

        let keys_txt = format!(
            "header_key = {}\nkey_area_key_application_00 = {}\n",
            hex_encode(&header_key),
            hex_encode(&kak_app)
        );
        let keys = KeySet::parse_prod_keys(&keys_txt).unwrap();
        (nca, keys)
    }

    fn hex_encode(bytes: &[u8]) -> String {
        let mut s = String::with_capacity(bytes.len() * 2);
        for &b in bytes {
            use std::fmt::Write as _;
            let _ = write!(s, "{b:02x}");
        }
        s
    }

    #[test]
    fn hfs0_and_xci_round_trip_program_and_romfs_extraction() {
        let (prog_nca, keys) = build_minimal_program_nca(
            0x0100_0000_0000_24C0,
            Some(&[("main.npdm", b"META_XCI"), ("main", b"NSO0_XCI")]),
            Some(b"ROMFS_XCI_PAYLOAD"),
            NcaContentType::Program,
        );
        let xci_bytes = build_synthetic_xci(&[
            ("meta.cnmt.nca", &[0u8; 32]),
            ("program.nca", &prog_nca),
            ("readme.txt", b"cart"),
        ]);

        let archive = XciArchive::open(Cursor::new(&xci_bytes)).unwrap();
        assert_eq!(archive.header().hfs0_offset, XCI_HEADER_SIZE as u64);
        assert!(archive.header().hfs0_header_size >= (HFS0_HEADER_SIZE + HFS0_ENTRY_SIZE) as u64);
        assert_eq!(archive.root_entries().len(), 1);
        assert_eq!(archive.root_entries()[0].name, XCI_SECURE_PARTITION);

        let mut secure = archive.open_secure_partition().unwrap();
        assert_eq!(secure.entries().len(), 3);
        let readme = secure.find_entry("readme.txt").unwrap().clone();
        assert_eq!(secure.read_entry_bounded(&readme, 4).unwrap(), b"cart");
        assert!(matches!(
            secure.read_entry_bounded(&readme, 3),
            Err(ContainerError::LimitExceeded { .. })
        ));
        let mut range_buf = [0u8; 2];
        secure
            .read_entry_range_exact(&readme, 1, &mut range_buf)
            .unwrap();
        assert_eq!(&range_buf, b"ar");
        assert!(matches!(
            secure.read_entry_range_exact(&readme, 3, &mut range_buf),
            Err(ContainerError::OutOfBounds { .. })
        ));

        let extracted = XciProgramExtractor::extract(Cursor::new(&xci_bytes), &keys).unwrap();
        assert_eq!(extracted.title_id, 0x0100_0000_0000_24C0);
        assert_eq!(extracted.exefs.npdm_bytes, b"META_XCI");
        assert_eq!(extracted.exefs.modules.len(), 1);
        assert_eq!(extracted.exefs.modules[0].name, "main");
        assert_eq!(extracted.exefs.modules[0].bytes, b"NSO0_XCI");
        assert!(extracted.romfs_region.is_some());

        // `24C [D2]`: optional 0x1000-byte Key Area prepended XCI dump (`HEAD` at 0x1100) shifts
        // `hfs0_offset` by `+0x1000` and extracts identically.
        let mut ka_xci = vec![0xCCu8; super::XCI_KEY_AREA_SIZE];
        ka_xci.extend_from_slice(&xci_bytes);
        let ka_archive = XciArchive::open(Cursor::new(&ka_xci)).unwrap();
        assert_eq!(
            ka_archive.header().hfs0_offset,
            (super::XCI_KEY_AREA_SIZE + XCI_HEADER_SIZE) as u64
        );
        let ka_extracted = XciProgramExtractor::extract(Cursor::new(&ka_xci), &keys).unwrap();
        assert_eq!(ka_extracted.title_id, 0x0100_0000_0000_24C0);
        assert_eq!(ka_extracted.exefs.npdm_bytes, b"META_XCI");

        // Exact `XCI_KEY_AREA_SIZE + XCI_HEADER_SIZE` with HEAD at 0x1100 parses header (and fails
        // on HFS0 bounds rather than InvalidMagic, killing `>= -> >` on `total_size >= ka_min`).
        let mut exact_ka_hdr = vec![0u8; super::XCI_KEY_AREA_SIZE + XCI_HEADER_SIZE];
        exact_ka_hdr[super::XCI_KEY_AREA_MAGIC_OFFSET..super::XCI_KEY_AREA_MAGIC_OFFSET + 4]
            .copy_from_slice(&XCI_MAGIC);
        assert!(matches!(
            XciArchive::open(Cursor::new(&exact_ka_hdr)),
            Err(ContainerError::InvalidField("xci hfs0 header bounds"))
        ));

        let (dlc_nca, dlc_keys) = build_minimal_program_nca(
            0x0100_0000_0000_24C1,
            None,
            Some(b"DLC_ROMFS_DATA"),
            NcaContentType::PublicData,
        );
        let dlc_xci = build_synthetic_xci(&[
            ("big_non_nca.txt", &[0u8; NCA_HEADER_SIZE + 16]),
            ("short.nca", &[0u8; 16]),
            ("dlc.nca", &dlc_nca),
        ]);
        let extracted_dlc =
            XciProgramExtractor::extract_romfs_region(Cursor::new(&dlc_xci), &dlc_keys).unwrap();
        assert_eq!(extracted_dlc.title_id, 0x0100_0000_0000_24C1);
        assert!(extracted_dlc.nca_offset > 0);
        assert_eq!(extracted_dlc.region.size, 14);

        // Exact NCA_HEADER_SIZE entries are not skipped as too short (kills `< -> <=`).
        let (hdr_only_prog, hdr_keys) =
            build_minimal_program_nca(0x0100_0000_0000_24C4, None, None, NcaContentType::Program);
        assert_eq!(hdr_only_prog.len(), NCA_HEADER_SIZE);
        let hdr_only_xci = build_synthetic_xci(&[("hdr.nca", &hdr_only_prog)]);
        assert_eq!(
            XciProgramExtractor::extract(Cursor::new(&hdr_only_xci), &hdr_keys),
            Err(ContainerError::MissingExefs)
        );
        assert_eq!(
            XciProgramExtractor::extract_romfs_region(Cursor::new(&hdr_only_xci), &hdr_keys),
            Err(ContainerError::InvalidField("xci missing romfs nca"))
        );

        // (a) Program ExeFS-only before PublicData with RomFS -> skips Program and picks PublicData.
        let (prog_exefs_only, _) = build_minimal_program_nca(
            0x0100_0000_0000_24C5,
            Some(&[("main.npdm", b"META")]),
            None,
            NcaContentType::Program,
        );
        let mixed_a = build_synthetic_xci(&[("prog.nca", &prog_exefs_only), ("dlc.nca", &dlc_nca)]);
        let res_a =
            XciProgramExtractor::extract_romfs_region(Cursor::new(&mixed_a), &dlc_keys).unwrap();
        assert_eq!(res_a.title_id, 0x0100_0000_0000_24C1);

        // (b) Program with RomFS before PublicData with RomFS -> prioritizes PublicData.
        let mixed_b = build_synthetic_xci(&[("prog.nca", &prog_nca), ("dlc.nca", &dlc_nca)]);
        let res_b =
            XciProgramExtractor::extract_romfs_region(Cursor::new(&mixed_b), &dlc_keys).unwrap();
        assert_eq!(res_b.title_id, 0x0100_0000_0000_24C1);

        // (c) Program with RomFS alone -> falls back to Program.
        let prog_only = build_synthetic_xci(&[("prog.nca", &prog_nca)]);
        let res_c =
            XciProgramExtractor::extract_romfs_region(Cursor::new(&prog_only), &keys).unwrap();
        assert_eq!(res_c.title_id, 0x0100_0000_0000_24C0);

        // Empty HFS0 (exact HFS0_HEADER_SIZE) succeeds and tests exact strtab 32-byte alignment.
        let empty_hfs0 = build_synthetic_hfs0(&[]);
        assert_eq!(empty_hfs0.len(), HFS0_HEADER_SIZE);
        assert_eq!(
            Hfs0Archive::open(Cursor::new(&empty_hfs0))
                .unwrap()
                .entries(),
            &[]
        );
        let aligned_name_hfs0 = build_synthetic_hfs0(&[("aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa", b"x")]);
        assert_eq!(
            aligned_name_hfs0.len(),
            HFS0_HEADER_SIZE + HFS0_ENTRY_SIZE + 32 + 1
        );
        let short_name_hfs0 = build_synthetic_hfs0(&[("a", b"x")]);
        assert_eq!(
            short_name_hfs0.len(),
            HFS0_HEADER_SIZE + HFS0_ENTRY_SIZE + 32 + 1
        );
    }

    #[test]
    fn hfs0_and_xci_reject_malformed_truncated_and_overflowing_inputs() {
        // Truncated XCI header vs exact XCI_HEADER_SIZE (fails with InvalidMagic, not Truncated).
        assert!(matches!(
            XciArchive::open(Cursor::new(&[0u8; XCI_HEADER_SIZE - 1])),
            Err(ContainerError::Truncated { .. })
        ));
        assert!(matches!(
            XciArchive::open(Cursor::new(&[0u8; XCI_HEADER_SIZE])),
            Err(ContainerError::InvalidMagic { .. })
        ));

        // Bad XCI magic.
        let mut bad_magic = vec![0u8; XCI_HEADER_SIZE + 64];
        bad_magic[XCI_MAGIC_OFFSET..XCI_MAGIC_OFFSET + 4].copy_from_slice(b"NOPE");
        assert!(matches!(
            XciArchive::open(Cursor::new(&bad_magic)),
            Err(ContainerError::InvalidMagic {
                expected,
                found
            }) if expected == XCI_MAGIC && found == *b"NOPE"
        ));

        // Invalid hfs0_offset < XCI_HEADER_SIZE and hfs0_header_size < HFS0_HEADER_SIZE.
        let mut bad_bounds = build_synthetic_xci(&[]);
        bad_bounds[XCI_HFS0_OFFSET_FIELD..XCI_HFS0_OFFSET_FIELD + 8]
            .copy_from_slice(&0x100u64.to_le_bytes());
        assert!(matches!(
            XciArchive::open(Cursor::new(&bad_bounds)),
            Err(ContainerError::InvalidField(_))
        ));
        let mut bad_hsize = build_synthetic_xci(&[]);
        bad_hsize[XCI_HFS0_HEADER_SIZE_FIELD..XCI_HFS0_HEADER_SIZE_FIELD + 8]
            .copy_from_slice(&8u64.to_le_bytes());
        assert!(matches!(
            XciArchive::open(Cursor::new(&bad_hsize)),
            Err(ContainerError::InvalidField(_))
        ));

        // Out-of-bounds hfs0_offset + hfs0_header_size.
        let mut oob = build_synthetic_xci(&[]);
        oob[XCI_HFS0_HEADER_SIZE_FIELD..XCI_HFS0_HEADER_SIZE_FIELD + 8]
            .copy_from_slice(&0x10_0000u64.to_le_bytes());
        assert!(matches!(
            XciArchive::open(Cursor::new(&oob)),
            Err(ContainerError::OutOfBounds { .. })
        ));

        // Missing secure partition.
        let normal_only = build_synthetic_hfs0(&[("normal", &build_synthetic_hfs0(&[]))]);
        let mut no_secure = vec![0u8; XCI_HEADER_SIZE];
        no_secure[XCI_MAGIC_OFFSET..XCI_MAGIC_OFFSET + 4].copy_from_slice(&XCI_MAGIC);
        no_secure[XCI_HFS0_OFFSET_FIELD..XCI_HFS0_OFFSET_FIELD + 8]
            .copy_from_slice(&(XCI_HEADER_SIZE as u64).to_le_bytes());
        no_secure[XCI_HFS0_HEADER_SIZE_FIELD..XCI_HFS0_HEADER_SIZE_FIELD + 8]
            .copy_from_slice(&(HFS0_HEADER_SIZE as u64).to_le_bytes());
        no_secure.extend_from_slice(&normal_only);
        let xci_no_sec = XciArchive::open(Cursor::new(&no_secure)).unwrap();
        assert!(matches!(
            xci_no_sec.open_secure_partition(),
            Err(ContainerError::InvalidField(_))
        ));

        // HFS0 header rejections: truncated, bad magic, entry count limit, strtab limit,
        // unterminated name, empty name, invalid UTF-8, entry out of bounds.
        assert!(matches!(
            Hfs0Archive::open(Cursor::new(&[0u8; HFS0_HEADER_SIZE - 1])),
            Err(ContainerError::Truncated { .. })
        ));
        let mut bad_hfs_magic = [0u8; HFS0_HEADER_SIZE];
        bad_hfs_magic[0..4].copy_from_slice(b"PFS0");
        assert!(matches!(
            Hfs0Archive::open(Cursor::new(&bad_hfs_magic)),
            Err(ContainerError::InvalidMagic {
                expected,
                found
            }) if expected == HFS0_MAGIC && found == *b"PFS0"
        ));
        let mut too_many = [0u8; HFS0_HEADER_SIZE];
        too_many[0..4].copy_from_slice(&HFS0_MAGIC);
        too_many[4..8].copy_from_slice(&((MAX_HFS0_ENTRIES as u32) + 1).to_le_bytes());
        assert!(matches!(
            Hfs0Archive::open(Cursor::new(&too_many)),
            Err(ContainerError::LimitExceeded { .. })
        ));
        too_many[4..8].copy_from_slice(&(MAX_HFS0_ENTRIES as u32).to_le_bytes());
        assert!(matches!(
            Hfs0Archive::open(Cursor::new(&too_many)),
            Err(ContainerError::Truncated { .. })
        ));
        let mut big_strtab = [0u8; HFS0_HEADER_SIZE];
        big_strtab[0..4].copy_from_slice(&HFS0_MAGIC);
        big_strtab[8..12].copy_from_slice(&((MAX_HFS0_STRTAB_BYTES as u32) + 1).to_le_bytes());
        assert!(matches!(
            Hfs0Archive::open(Cursor::new(&big_strtab)),
            Err(ContainerError::LimitExceeded { .. })
        ));
        big_strtab[8..12].copy_from_slice(&(MAX_HFS0_STRTAB_BYTES as u32).to_le_bytes());
        assert!(matches!(
            Hfs0Archive::open(Cursor::new(&big_strtab)),
            Err(ContainerError::Truncated { .. })
        ));
        let mut trunc_strtab = [0u8; HFS0_HEADER_SIZE];
        trunc_strtab[0..4].copy_from_slice(&HFS0_MAGIC);
        trunc_strtab[8..12].copy_from_slice(&2u32.to_le_bytes());
        assert!(matches!(
            Hfs0Archive::open(Cursor::new(&trunc_strtab)),
            Err(ContainerError::Truncated { .. })
        ));

        let mut bad_name = build_synthetic_hfs0(&[("a", b"1")]);
        // Overwrite filename byte with invalid UTF-8 0xFF.
        bad_name[HFS0_HEADER_SIZE + HFS0_ENTRY_SIZE] = 0xFF;
        assert!(matches!(
            Hfs0Archive::open(Cursor::new(&bad_name)),
            Err(ContainerError::InvalidUtf8)
        ));
        // Overwrite filename byte with NUL -> empty filename.
        bad_name[HFS0_HEADER_SIZE + HFS0_ENTRY_SIZE] = 0x00;
        assert!(matches!(
            Hfs0Archive::open(Cursor::new(&bad_name)),
            Err(ContainerError::InvalidField(_))
        ));

        // Truncate payload so entry range is out of bounds.
        let mut trunc_entry = build_synthetic_hfs0(&[("a.bin", b"123456")]);
        trunc_entry.truncate(trunc_entry.len() - 2);
        assert!(matches!(
            Hfs0Archive::open(Cursor::new(&trunc_entry)),
            Err(ContainerError::OutOfBounds { .. })
        ));
    }

    #[test]
    fn hfs0_sha256_verification_passes_intact_and_fails_closed_on_tamper() {
        let valid = build_synthetic_hfs0(&[("payload.bin", b"TRUSTED_HFS0_BYTES")]);
        let mut hfs0 = Hfs0Archive::open(Cursor::new(valid.clone())).expect("open valid hfs0");
        let entry = hfs0.find_entry("payload.bin").expect("entry").clone();
        hfs0.verify_entry_hash(&entry).expect("valid hash");
        assert_eq!(
            hfs0.read_entry_bounded(&entry, 128).expect("read"),
            b"TRUSTED_HFS0_BYTES"
        );

        // Flip 1 byte in the payload -> both verify_entry_hash and read_entry_bounded fail closed.
        let mut tampered = valid.clone();
        let last = tampered.len() - 1;
        tampered[last] ^= 0x01;
        let mut bad_hfs0 = Hfs0Archive::open(Cursor::new(tampered)).expect("open tampered hfs0");
        let bad_entry = bad_hfs0.find_entry("payload.bin").expect("entry").clone();
        assert_eq!(
            bad_hfs0.verify_entry_hash(&bad_entry),
            Err(ContainerError::InvalidField("hfs0 entry sha256 mismatch"))
        );
        assert_eq!(
            bad_hfs0.read_entry_bounded(&bad_entry, 128),
            Err(ContainerError::InvalidField("hfs0 entry sha256 mismatch"))
        );

        // hash_size == 0 skips hash check; hash_size > entry.size fails closed.
        let mut zero_hash = valid.clone();
        zero_hash[HFS0_HEADER_SIZE + 20..HFS0_HEADER_SIZE + 24]
            .copy_from_slice(&0u32.to_le_bytes());
        let zlast = zero_hash.len() - 1;
        zero_hash[zlast] ^= 0xFF;
        let mut zhfs0 = Hfs0Archive::open(Cursor::new(zero_hash)).expect("open zero hash_size");
        let zentry = zhfs0.find_entry("payload.bin").expect("entry").clone();
        zhfs0.verify_entry_hash(&zentry).expect("hash_size=0 ok");
        assert_eq!(
            zhfs0
                .read_entry_bounded(&zentry, 128)
                .expect("read hash_size=0 ok")
                .len(),
            b"TRUSTED_HFS0_BYTES".len()
        );
        // hash_size exceeding MAX_HFS0_HASH_BYTES fails closed with LimitExceeded.
        let mut fake_huge = zentry;
        fake_huge.size = (super::MAX_HFS0_HASH_BYTES as u64) + 1;
        fake_huge.hash_size = (super::MAX_HFS0_HASH_BYTES as u32) + 1;
        assert!(matches!(
            zhfs0.verify_entry_hash(&fake_huge),
            Err(ContainerError::LimitExceeded { .. })
        ));
        // Exact MAX_HFS0_HASH_BYTES passes the limit check (fails on short stream EOF, not LimitExceeded).
        fake_huge.size = super::MAX_HFS0_HASH_BYTES as u64;
        fake_huge.hash_size = super::MAX_HFS0_HASH_BYTES as u32;
        assert!(matches!(
            zhfs0.verify_entry_hash(&fake_huge),
            Err(ContainerError::Io(_))
        ));

        let mut oob_hash = valid;
        oob_hash[HFS0_HEADER_SIZE + 20..HFS0_HEADER_SIZE + 24]
            .copy_from_slice(&999u32.to_le_bytes());
        let mut ohfs0 = Hfs0Archive::open(Cursor::new(oob_hash)).expect("open oob hash_size");
        let oentry = ohfs0.find_entry("payload.bin").expect("entry").clone();
        assert!(matches!(
            ohfs0.verify_entry_hash(&oentry),
            Err(ContainerError::OutOfBounds { .. })
        ));
        assert!(matches!(
            ohfs0.read_entry_bounded(&oentry, 128),
            Err(ContainerError::OutOfBounds { .. })
        ));

        // Tampering the secure partition header inside an XCI fails closed in open_secure_partition.
        let mut xci = build_synthetic_xci(&[("a.bin", b"HELLO")]);
        let xci_last = xci.len() - 1;
        xci[xci_last] ^= 0x80;
        let parsed = XciArchive::open(Cursor::new(xci)).expect("open xci header");
        assert_eq!(
            parsed.open_secure_partition().unwrap_err(),
            ContainerError::InvalidField("hfs0 entry sha256 mismatch")
        );
    }
}
