//! Pure Layer 1 Horizon OS `BKTR` (`BucketTree`) decoder for `AesCtrEx` (`EncryptionType::AesCtrEx`)
//! NCA update `RomFS` sections (`#![forbid(unsafe_code)]`).
//!
//! Combines a base NCA's decrypted `RomFS` section (`storage_index == 0`) with a patch NCA's
//! `AesCtrEx`-encrypted section (`storage_index == 1`) via `IndirectStorage` relocation buckets
//! and `AesCtrExStorage` counter-extended subsections.
//!
//! Binary layout verified against `Vibeden/src/core/file_sys/fssystem/`:
//! `fssystem_bucket_tree.h`, `fssystem_indirect_storage.h`, and
//! `fssystem_aes_ctr_counter_extended_storage.{h,cpp}`.

use std::fmt;
use std::io::{Read, Seek, SeekFrom};
use std::sync::{Arc, Mutex};

use crate::container::crypto::aes_128_ctr_apply;
use crate::container::nca::{BKTR_MAGIC, NcaRomFsRegion, NcaSectionCrypto};
use crate::container::{ContainerError, read_array, read_u32_le};
use crate::result::ResultCode;
use crate::services::romfs::VirtualStorage;

/// Fixed `BucketTree` node/bucket size in bytes (`16 KiB`) used by `IndirectStorage` and
/// `AesCtrCounterExtendedStorage`.
pub const BKTR_NODE_SIZE: usize = 0x4000;

/// Supported `BucketTree::Header::version` value (`1`).
pub const BKTR_VERSION: u32 = 1;

/// Byte size of `BucketTree::NodeHeader` (`index: i32`, `count: i32`, `offset: i64`).
pub const BKTR_NODE_HEADER_SIZE: usize = 0x10;

/// Byte size of one `IndirectStorage::Entry` (`virt_offset: i64`, `phys_offset: i64`, `storage_index: i32`).
pub const BKTR_INDIRECT_ENTRY_SIZE: usize = 0x14;

/// Byte size of one `AesCtrCounterExtendedStorage::Entry` (`offset: i64`, `encryption: u8`, `reserved: [u8; 3]`, `generation: u32`).
pub const BKTR_AES_CTR_EX_ENTRY_SIZE: usize = 0x10;

/// Defensive upper bound on total entries in one BKTR table.
pub const MAX_BKTR_ENTRIES: usize = 1_048_576;

/// Defensive upper bound on a single decrypted BKTR metadata table in RAM (32 MiB).
pub const MAX_BKTR_TABLE_BYTES: usize = 0x0200_0000;

const OFFSETS_PER_NODE: usize = 2046;
const INDIRECT_ENTRIES_PER_NODE: usize = 818;
const AES_CTR_EX_ENTRIES_PER_NODE: usize = 1023;
const _: () = {
    assert!(OFFSETS_PER_NODE == (BKTR_NODE_SIZE - BKTR_NODE_HEADER_SIZE) / 8);
    assert!(
        INDIRECT_ENTRIES_PER_NODE
            == (BKTR_NODE_SIZE - BKTR_NODE_HEADER_SIZE) / BKTR_INDIRECT_ENTRY_SIZE
    );
    assert!(
        AES_CTR_EX_ENTRIES_PER_NODE
            == (BKTR_NODE_SIZE - BKTR_NODE_HEADER_SIZE) / BKTR_AES_CTR_EX_ENTRY_SIZE
    );
};

/// One `IndirectStorage` relocation bucket entry.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BktrRelocationEntry {
    /// Virtual byte offset within the patched NCA section.
    pub virt_offset: u64,
    /// Physical byte offset within the selected backing section (`base` or `patch`).
    pub phys_offset: u64,
    /// `false` = base NCA section (`storage_index == 0`); `true` = patch NCA section (`storage_index == 1`).
    pub is_patch: bool,
}

/// One `AesCtrCounterExtendedStorage` encryption subsection entry.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BktrAesCtrExEntry {
    /// Physical byte offset within the patch NCA section (16-byte AES block aligned).
    pub offset: u64,
    /// `true` = encrypted (`0`); `false` = plaintext (`1`).
    pub encrypted: bool,
    /// Counter generation placed into the low 32 bits of `NcaAesCtrUpperIv` (`iv_upper8[4..8]` BE).
    pub generation: u32,
}

/// Parsed and validated `IndirectStorage` bucket table.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BktrIndirectTable {
    end_offset: u64,
    entries: Vec<BktrRelocationEntry>,
}

/// Parsed and validated `AesCtrCounterExtendedStorage` subsection table.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BktrAesCtrExTable {
    end_offset: u64,
    entries: Vec<BktrAesCtrExEntry>,
}

pub(super) fn parse_bktr_header(header: &[u8; 16]) -> Result<usize, ContainerError> {
    let magic = read_array::<4>(header, 0)?;
    if magic != BKTR_MAGIC {
        return Err(ContainerError::InvalidMagic {
            expected: BKTR_MAGIC,
            found: magic,
        });
    }
    let version = read_u32_le(header, 4)?;
    if version != BKTR_VERSION {
        return Err(ContainerError::InvalidField("bktr header version"));
    }
    let raw_count = i32::from_le_bytes(read_array::<4>(header, 8)?);
    if raw_count < 0 {
        return Err(ContainerError::InvalidField("bktr negative entry_count"));
    }
    let reserved = read_u32_le(header, 12)?;
    if reserved != 0 {
        return Err(ContainerError::InvalidField("bktr non-zero reserved"));
    }
    let entry_count = usize::try_from(raw_count).map_err(|_| ContainerError::Overflow)?;
    if entry_count > MAX_BKTR_ENTRIES {
        return Err(ContainerError::LimitExceeded {
            what: "bktr entry_count",
            limit: MAX_BKTR_ENTRIES,
            actual: entry_count,
        });
    }
    Ok(entry_count)
}

pub(super) fn query_node_and_entry_layout(
    entry_size: usize,
    entry_count: usize,
) -> Result<(usize, usize, usize, usize), ContainerError> {
    if entry_count == 0 {
        return Ok((0, 0, 0, 0));
    }
    let entries_per_node = BKTR_NODE_SIZE
        .saturating_sub(BKTR_NODE_HEADER_SIZE)
        .checked_div(entry_size)
        .ok_or(ContainerError::Overflow)?;
    let entry_set_count = entry_count.div_ceil(entries_per_node);
    let node_l2_count = if entry_set_count <= OFFSETS_PER_NODE {
        0
    } else {
        entry_set_count.div_ceil(OFFSETS_PER_NODE)
    };
    let node_storage_size = 1usize
        .checked_add(node_l2_count)
        .and_then(|n| n.checked_mul(BKTR_NODE_SIZE))
        .ok_or(ContainerError::Overflow)?;
    let entry_storage_size = entry_set_count
        .checked_mul(BKTR_NODE_SIZE)
        .ok_or(ContainerError::Overflow)?;
    Ok((
        entries_per_node,
        entry_set_count,
        node_storage_size,
        entry_storage_size,
    ))
}

pub(super) fn read_non_negative_i64(
    buf: &[u8],
    offset: usize,
    field: &'static str,
) -> Result<u64, ContainerError> {
    let raw = i64::from_le_bytes(read_array::<8>(buf, offset)?);
    u64::try_from(raw).map_err(|_| ContainerError::InvalidField(field))
}

pub(super) fn parse_leaf_node_header(
    node: &[u8],
    expected_index: usize,
    max_entries_per_node: usize,
) -> Result<(usize, u64), ContainerError> {
    let raw_idx = i32::from_le_bytes(read_array::<4>(node, 0)?);
    let idx = usize::try_from(raw_idx)
        .map_err(|_| ContainerError::InvalidField("bktr node negative index"))?;
    if idx != expected_index {
        return Err(ContainerError::InvalidField("bktr node index mismatch"));
    }
    let raw_count = i32::from_le_bytes(read_array::<4>(node, 4)?);
    let count = usize::try_from(raw_count)
        .map_err(|_| ContainerError::InvalidField("bktr node negative count"))?;
    if count == 0 || count > max_entries_per_node {
        return Err(ContainerError::InvalidField("bktr node count out of range"));
    }
    let node_end = read_non_negative_i64(node, 8, "bktr node negative end_offset")?;
    Ok((count, node_end))
}

impl BktrIndirectTable {
    /// Parses and validates an `IndirectStorage` BKTR table from its 16-byte header and decrypted
    /// node+entry payload bytes.
    pub fn parse(header: [u8; 16], table_bytes: &[u8]) -> Result<Self, ContainerError> {
        let entry_count = parse_bktr_header(&header)?;
        if entry_count == 0 {
            return Ok(Self {
                end_offset: 0,
                entries: Vec::new(),
            });
        }
        let (entries_per_node, entry_set_count, node_size, entry_size) =
            query_node_and_entry_layout(BKTR_INDIRECT_ENTRY_SIZE, entry_count)?;
        let total_needed = node_size
            .checked_add(entry_size)
            .ok_or(ContainerError::Overflow)?;
        if table_bytes.len() < total_needed {
            return Err(ContainerError::Truncated {
                needed: u64::try_from(total_needed).map_err(|_| ContainerError::Overflow)?,
                actual: u64::try_from(table_bytes.len()).map_err(|_| ContainerError::Overflow)?,
            });
        }

        let root_node = table_bytes
            .get(0..BKTR_NODE_SIZE)
            .ok_or(ContainerError::Overflow)?;
        let root_idx = i32::from_le_bytes(read_array::<4>(root_node, 0)?);
        if root_idx != 0 {
            return Err(ContainerError::InvalidField("bktr root node index"));
        }
        let end_offset = read_non_negative_i64(root_node, 8, "bktr indirect end_offset")?;

        let mut entries: Vec<BktrRelocationEntry> = Vec::with_capacity(entry_count);
        for set_idx in 0..entry_set_count {
            let leaf_off = node_size
                .checked_add(
                    set_idx
                        .checked_mul(BKTR_NODE_SIZE)
                        .ok_or(ContainerError::Overflow)?,
                )
                .ok_or(ContainerError::Overflow)?;
            let leaf = table_bytes
                .get(leaf_off..leaf_off.saturating_add(BKTR_NODE_SIZE))
                .ok_or(ContainerError::Overflow)?;
            let (count, _leaf_end) = parse_leaf_node_header(leaf, set_idx, entries_per_node)?;
            for i in 0..count {
                let off = BKTR_NODE_HEADER_SIZE
                    .checked_add(
                        i.checked_mul(BKTR_INDIRECT_ENTRY_SIZE)
                            .ok_or(ContainerError::Overflow)?,
                    )
                    .ok_or(ContainerError::Overflow)?;
                let virt_offset =
                    read_non_negative_i64(leaf, off, "bktr indirect negative virt_offset")?;
                let phys_offset = read_non_negative_i64(
                    leaf,
                    off.checked_add(8).ok_or(ContainerError::Overflow)?,
                    "bktr indirect negative phys_offset",
                )?;
                let storage_index = i32::from_le_bytes(read_array::<4>(
                    leaf,
                    off.checked_add(16).ok_or(ContainerError::Overflow)?,
                )?);
                let is_patch = match storage_index {
                    0 => false,
                    1 => true,
                    _ => return Err(ContainerError::InvalidField("bktr indirect storage_index")),
                };
                if virt_offset >= end_offset {
                    return Err(ContainerError::InvalidField(
                        "bktr indirect virt_offset >= end_offset",
                    ));
                }
                if let Some(prev) = entries.last()
                    && virt_offset <= prev.virt_offset
                {
                    return Err(ContainerError::InvalidField(
                        "bktr indirect non-monotonic virt_offset",
                    ));
                }
                entries.push(BktrRelocationEntry {
                    virt_offset,
                    phys_offset,
                    is_patch,
                });
            }
        }

        if entries.len() != entry_count {
            return Err(ContainerError::InvalidField(
                "bktr indirect entry count mismatch",
            ));
        }

        Ok(Self {
            end_offset,
            entries,
        })
    }

    /// Returns the exclusive end virtual offset covered by this relocation table.
    #[must_use]
    pub const fn end_offset(&self) -> u64 {
        self.end_offset
    }

    /// Returns all parsed relocation entries in ascending virtual-offset order.
    #[must_use]
    pub fn entries(&self) -> &[BktrRelocationEntry] {
        &self.entries
    }

    /// Looks up the relocation entry covering `virt_offset`, returning `(entry, entry_end_virt)`.
    #[must_use]
    pub fn lookup(&self, virt_offset: u64) -> Option<(&BktrRelocationEntry, u64)> {
        if virt_offset >= self.end_offset || self.entries.is_empty() {
            return None;
        }
        let pos = self
            .entries
            .partition_point(|e| e.virt_offset <= virt_offset);
        let idx = pos.checked_sub(1)?;
        let entry = self.entries.get(idx)?;
        let next_end = self
            .entries
            .get(idx.saturating_add(1))
            .map_or(self.end_offset, |next| next.virt_offset);
        Some((entry, next_end))
    }
}

impl BktrAesCtrExTable {
    /// Parses and validates an `AesCtrCounterExtendedStorage` BKTR table from its 16-byte header
    /// and decrypted node+entry payload bytes.
    pub fn parse(header: [u8; 16], table_bytes: &[u8]) -> Result<Self, ContainerError> {
        let entry_count = parse_bktr_header(&header)?;
        if entry_count == 0 {
            return Ok(Self {
                end_offset: 0,
                entries: Vec::new(),
            });
        }
        let (entries_per_node, entry_set_count, node_size, entry_size) =
            query_node_and_entry_layout(BKTR_AES_CTR_EX_ENTRY_SIZE, entry_count)?;
        let total_needed = node_size
            .checked_add(entry_size)
            .ok_or(ContainerError::Overflow)?;
        if table_bytes.len() < total_needed {
            return Err(ContainerError::Truncated {
                needed: u64::try_from(total_needed).map_err(|_| ContainerError::Overflow)?,
                actual: u64::try_from(table_bytes.len()).map_err(|_| ContainerError::Overflow)?,
            });
        }

        let root_node = table_bytes
            .get(0..BKTR_NODE_SIZE)
            .ok_or(ContainerError::Overflow)?;
        let root_idx = i32::from_le_bytes(read_array::<4>(root_node, 0)?);
        if root_idx != 0 {
            return Err(ContainerError::InvalidField("bktr root node index"));
        }
        let end_offset = read_non_negative_i64(root_node, 8, "bktr aes_ctr_ex end_offset")?;

        let mut entries: Vec<BktrAesCtrExEntry> = Vec::with_capacity(entry_count);
        for set_idx in 0..entry_set_count {
            let leaf_off = node_size
                .checked_add(
                    set_idx
                        .checked_mul(BKTR_NODE_SIZE)
                        .ok_or(ContainerError::Overflow)?,
                )
                .ok_or(ContainerError::Overflow)?;
            let leaf = table_bytes
                .get(leaf_off..leaf_off.saturating_add(BKTR_NODE_SIZE))
                .ok_or(ContainerError::Overflow)?;
            let (count, _leaf_end) = parse_leaf_node_header(leaf, set_idx, entries_per_node)?;
            for i in 0..count {
                let off = BKTR_NODE_HEADER_SIZE
                    .checked_add(
                        i.checked_mul(BKTR_AES_CTR_EX_ENTRY_SIZE)
                            .ok_or(ContainerError::Overflow)?,
                    )
                    .ok_or(ContainerError::Overflow)?;
                let offset = read_non_negative_i64(leaf, off, "bktr aes_ctr_ex negative offset")?;
                if offset % 16 != 0 {
                    return Err(ContainerError::InvalidField(
                        "bktr aes_ctr_ex unaligned offset",
                    ));
                }
                let enc_raw = *leaf
                    .get(off.checked_add(8).ok_or(ContainerError::Overflow)?)
                    .ok_or(ContainerError::Overflow)?;
                let encrypted = match enc_raw {
                    0 => true,
                    1 => false,
                    _ => return Err(ContainerError::InvalidField("bktr aes_ctr_ex encryption")),
                };
                let generation =
                    read_u32_le(leaf, off.checked_add(12).ok_or(ContainerError::Overflow)?)?;
                if offset >= end_offset {
                    return Err(ContainerError::InvalidField(
                        "bktr aes_ctr_ex offset >= end_offset",
                    ));
                }
                if let Some(prev) = entries.last()
                    && offset <= prev.offset
                {
                    return Err(ContainerError::InvalidField(
                        "bktr aes_ctr_ex non-monotonic offset",
                    ));
                }
                entries.push(BktrAesCtrExEntry {
                    offset,
                    encrypted,
                    generation,
                });
            }
        }

        if entries.len() != entry_count {
            return Err(ContainerError::InvalidField(
                "bktr aes_ctr_ex entry count mismatch",
            ));
        }

        Ok(Self {
            end_offset,
            entries,
        })
    }

    /// Returns the exclusive end physical offset covered by this subsection table.
    #[must_use]
    pub const fn end_offset(&self) -> u64 {
        self.end_offset
    }

    /// Returns all parsed subsection entries in ascending physical-offset order.
    #[must_use]
    pub fn entries(&self) -> &[BktrAesCtrExEntry] {
        &self.entries
    }

    /// Looks up the subsection entry covering `phys_offset`, returning `(entry, entry_end_phys)`.
    #[must_use]
    pub fn lookup(&self, phys_offset: u64) -> Option<(&BktrAesCtrExEntry, u64)> {
        if phys_offset >= self.end_offset || self.entries.is_empty() {
            return None;
        }
        let pos = self.entries.partition_point(|e| e.offset <= phys_offset);
        let idx = pos.checked_sub(1)?;
        let entry = self.entries.get(idx)?;
        let next_end = self
            .entries
            .get(idx.saturating_add(1))
            .map_or(self.end_offset, |next| next.offset);
        Some((entry, next_end))
    }
}

/// Lazy [`VirtualStorage`] presenting the unified patched `RomFS` image produced by combining a
/// base NCA's decrypted `RomFS` section with a BKTR `AesCtrEx` update NCA.
pub struct BktrPatchedRomFsStorage<R: Read + Seek + Send> {
    base_section: Arc<dyn VirtualStorage>,
    patch_reader: Mutex<R>,
    patch_stream_section_base: u64,
    patch_nca_section_offset: u64,
    patch_data_size: u64,
    patch_crypto: NcaSectionCrypto,
    indirect: BktrIndirectTable,
    aes_ctr_ex: BktrAesCtrExTable,
    romfs_offset_in_section: u64,
    romfs_size: u64,
}

impl<R: Read + Seek + Send> fmt::Debug for BktrPatchedRomFsStorage<R> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("BktrPatchedRomFsStorage")
            .field("patch_stream_section_base", &self.patch_stream_section_base)
            .field("patch_nca_section_offset", &self.patch_nca_section_offset)
            .field("patch_data_size", &self.patch_data_size)
            .field("patch_crypto", &self.patch_crypto)
            .field("romfs_offset_in_section", &self.romfs_offset_in_section)
            .field("romfs_size", &self.romfs_size)
            .finish_non_exhaustive()
    }
}

impl<R: Read + Seek + Send> BktrPatchedRomFsStorage<R> {
    /// Opens and validates a BKTR patched `RomFS` storage combining `base_section` (the base NCA's
    /// decrypted `RomFS` section starting at section offset `0`) with the patch NCA stream.
    pub fn open(
        base_section: Arc<dyn VirtualStorage>,
        mut patch_reader: R,
        patch_nca_stream_offset: u64,
        patch_region: NcaRomFsRegion,
    ) -> Result<Self, ContainerError> {
        let bktr = patch_region.bktr.ok_or(ContainerError::InvalidField(
            "romfs region missing bktr info",
        ))?;

        let patch_stream_section_base = patch_nca_stream_offset
            .checked_add(patch_region.section_nca_offset)
            .ok_or(ContainerError::Overflow)?;

        let indirect_bytes = read_decrypted_table(
            &mut patch_reader,
            patch_stream_section_base,
            patch_region.section_nca_offset,
            bktr.indirect_offset,
            bktr.indirect_size,
            patch_region.crypto,
        )?;
        let aes_ctr_ex_bytes = read_decrypted_table(
            &mut patch_reader,
            patch_stream_section_base,
            patch_region.section_nca_offset,
            bktr.aes_ctr_ex_offset,
            bktr.aes_ctr_ex_size,
            patch_region.crypto,
        )?;

        let indirect = BktrIndirectTable::parse(bktr.indirect_header, &indirect_bytes)?;
        let aes_ctr_ex = BktrAesCtrExTable::parse(bktr.aes_ctr_ex_header, &aes_ctr_ex_bytes)?;

        let romfs_end = patch_region
            .data_offset_in_section
            .checked_add(patch_region.size)
            .ok_or(ContainerError::Overflow)?;
        if romfs_end > indirect.end_offset() {
            return Err(ContainerError::OutOfBounds {
                offset: patch_region.data_offset_in_section,
                size: patch_region.size,
                limit: indirect.end_offset(),
            });
        }

        Ok(Self {
            base_section,
            patch_reader: Mutex::new(patch_reader),
            patch_stream_section_base,
            patch_nca_section_offset: patch_region.section_nca_offset,
            patch_data_size: bktr.indirect_offset,
            patch_crypto: patch_region.crypto,
            indirect,
            aes_ctr_ex,
            romfs_offset_in_section: patch_region.data_offset_in_section,
            romfs_size: patch_region.size,
        })
    }

    /// Returns the parsed `IndirectStorage` relocation table.
    #[must_use]
    pub const fn indirect_table(&self) -> &BktrIndirectTable {
        &self.indirect
    }

    /// Returns the parsed `AesCtrCounterExtendedStorage` subsection table.
    #[must_use]
    pub const fn aes_ctr_ex_table(&self) -> &BktrAesCtrExTable {
        &self.aes_ctr_ex
    }

    fn read_patch_section(&self, phys_offset: u64, out: &mut [u8]) -> Result<(), ResultCode> {
        let req_len = u64::try_from(out.len()).map_err(|_| ResultCode::FS_OUT_OF_RANGE)?;
        let end_phys = phys_offset
            .checked_add(req_len)
            .ok_or(ResultCode::FS_OUT_OF_RANGE)?;
        if end_phys > self.patch_data_size {
            return Err(ResultCode::FS_OUT_OF_RANGE);
        }

        let mut guard = self
            .patch_reader
            .lock()
            .map_err(|_| ResultCode::FS_OUT_OF_RANGE)?;
        let mut cursor = 0usize;
        while cursor < out.len() {
            let cur_phys = phys_offset
                .checked_add(u64::try_from(cursor).map_err(|_| ResultCode::FS_OUT_OF_RANGE)?)
                .ok_or(ResultCode::FS_OUT_OF_RANGE)?;
            let (sub, sub_end) = self
                .aes_ctr_ex
                .lookup(cur_phys)
                .ok_or(ResultCode::FS_OUT_OF_RANGE)?;
            let avail = usize::try_from(sub_end.saturating_sub(cur_phys)).unwrap_or(usize::MAX);
            let step = out.len().saturating_sub(cursor).min(avail);
            if step == 0 {
                return Err(ResultCode::FS_OUT_OF_RANGE);
            }
            let chunk = out
                .get_mut(cursor..cursor.saturating_add(step))
                .ok_or(ResultCode::FS_OUT_OF_RANGE)?;
            let stream_pos = self
                .patch_stream_section_base
                .checked_add(cur_phys)
                .ok_or(ResultCode::FS_OUT_OF_RANGE)?;
            guard
                .seek(SeekFrom::Start(stream_pos))
                .map_err(|_| ResultCode::FS_OUT_OF_RANGE)?;
            guard
                .read_exact(chunk)
                .map_err(|_| ResultCode::FS_OUT_OF_RANGE)?;

            if sub.encrypted
                && let NcaSectionCrypto::AesCtr { key, iv_upper8 } = self.patch_crypto
            {
                let gen_be = sub.generation.to_be_bytes();
                let sub_iv_upper8 = [
                    iv_upper8[0],
                    iv_upper8[1],
                    iv_upper8[2],
                    iv_upper8[3],
                    gen_be[0],
                    gen_be[1],
                    gen_be[2],
                    gen_be[3],
                ];
                let ctr_offset = self
                    .patch_nca_section_offset
                    .checked_add(cur_phys)
                    .ok_or(ResultCode::FS_OUT_OF_RANGE)?;
                aes_128_ctr_apply(&key, sub_iv_upper8, ctr_offset, chunk);
            }
            cursor = cursor.saturating_add(step);
        }
        Ok(())
    }
}

impl<R: Read + Seek + Send> VirtualStorage for BktrPatchedRomFsStorage<R> {
    fn size(&self) -> u64 {
        self.romfs_size
    }

    fn read_at(&self, offset: u64, out: &mut [u8]) -> Result<(), ResultCode> {
        let req_len = u64::try_from(out.len()).map_err(|_| ResultCode::FS_OUT_OF_RANGE)?;
        let end = offset
            .checked_add(req_len)
            .ok_or(ResultCode::FS_OUT_OF_RANGE)?;
        if end > self.romfs_size {
            return Err(ResultCode::FS_OUT_OF_RANGE);
        }
        let mut cursor = 0usize;
        while cursor < out.len() {
            let cur_virt = self
                .romfs_offset_in_section
                .checked_add(offset)
                .and_then(|v| v.checked_add(u64::try_from(cursor).ok()?))
                .ok_or(ResultCode::FS_OUT_OF_RANGE)?;
            let (entry, bucket_end) = self
                .indirect
                .lookup(cur_virt)
                .ok_or(ResultCode::FS_OUT_OF_RANGE)?;
            let avail = usize::try_from(bucket_end.saturating_sub(cur_virt)).unwrap_or(usize::MAX);
            let step = out.len().saturating_sub(cursor).min(avail);
            if step == 0 {
                return Err(ResultCode::FS_OUT_OF_RANGE);
            }
            let delta = cur_virt
                .checked_sub(entry.virt_offset)
                .ok_or(ResultCode::FS_OUT_OF_RANGE)?;
            let phys_pos = entry
                .phys_offset
                .checked_add(delta)
                .ok_or(ResultCode::FS_OUT_OF_RANGE)?;
            let chunk = out
                .get_mut(cursor..cursor.saturating_add(step))
                .ok_or(ResultCode::FS_OUT_OF_RANGE)?;
            if entry.is_patch {
                self.read_patch_section(phys_pos, chunk)?;
            } else {
                self.base_section.read_at(phys_pos, chunk)?;
            }
            cursor = cursor.saturating_add(step);
        }
        Ok(())
    }
}

fn read_decrypted_table<R: Read + Seek>(
    reader: &mut R,
    stream_section_base: u64,
    nca_section_offset: u64,
    table_offset_in_section: u64,
    table_size: u64,
    crypto: NcaSectionCrypto,
) -> Result<Vec<u8>, ContainerError> {
    let len = usize::try_from(table_size).map_err(|_| ContainerError::Overflow)?;
    if len > MAX_BKTR_TABLE_BYTES {
        return Err(ContainerError::LimitExceeded {
            what: "bktr table size",
            limit: MAX_BKTR_TABLE_BYTES,
            actual: len,
        });
    }
    let stream_pos = stream_section_base
        .checked_add(table_offset_in_section)
        .ok_or(ContainerError::Overflow)?;
    reader.seek(SeekFrom::Start(stream_pos))?;
    let mut buf = vec![0u8; len];
    reader.read_exact(&mut buf)?;
    if let NcaSectionCrypto::AesCtr { key, iv_upper8 } = crypto {
        let ctr_offset = nca_section_offset
            .checked_add(table_offset_in_section)
            .ok_or(ContainerError::Overflow)?;
        aes_128_ctr_apply(&key, iv_upper8, ctr_offset, &mut buf);
    }
    Ok(buf)
}

fn write_slice_at(buf: &mut [u8], offset: usize, bytes: &[u8]) {
    if let Some(slot) = buf.get_mut(offset..offset.saturating_add(bytes.len())) {
        slot.copy_from_slice(bytes);
    }
}

/// Builds a synthetic `IndirectStorage` BKTR header + node/entry table for deterministic tests.
#[must_use]
pub fn build_synthetic_bktr_indirect(
    entries: &[BktrRelocationEntry],
    end_offset: u64,
) -> ([u8; 16], Vec<u8>) {
    let entry_count = u32::try_from(entries.len()).unwrap_or(0);
    let mut hdr = [0u8; 16];
    write_slice_at(&mut hdr, 0, &BKTR_MAGIC);
    write_slice_at(&mut hdr, 4, &BKTR_VERSION.to_le_bytes());
    write_slice_at(&mut hdr, 8, &entry_count.to_le_bytes());
    if entries.is_empty() {
        return (hdr, Vec::new());
    }
    let entries_per_node = INDIRECT_ENTRIES_PER_NODE;
    let entry_set_count = entries.len().div_ceil(entries_per_node);
    let mut table =
        vec![0u8; BKTR_NODE_SIZE.saturating_mul(1usize.saturating_add(entry_set_count))];
    write_slice_at(&mut table, 0, &0i32.to_le_bytes());
    write_slice_at(
        &mut table,
        4,
        &i32::try_from(entry_set_count).unwrap_or(0).to_le_bytes(),
    );
    write_slice_at(&mut table, 8, &end_offset.to_le_bytes());
    for (set_idx, chunk) in entries.chunks(entries_per_node).enumerate() {
        let base = BKTR_NODE_SIZE.saturating_mul(1usize.saturating_add(set_idx));
        let leaf_end = entries
            .get((set_idx.saturating_add(1)).saturating_mul(entries_per_node))
            .map_or(end_offset, |e| e.virt_offset);
        write_slice_at(
            &mut table,
            base,
            &i32::try_from(set_idx).unwrap_or(0).to_le_bytes(),
        );
        write_slice_at(
            &mut table,
            base.saturating_add(4),
            &i32::try_from(chunk.len()).unwrap_or(0).to_le_bytes(),
        );
        write_slice_at(&mut table, base.saturating_add(8), &leaf_end.to_le_bytes());
        for (i, entry) in chunk.iter().enumerate() {
            let off = base
                .saturating_add(BKTR_NODE_HEADER_SIZE)
                .saturating_add(i.saturating_mul(BKTR_INDIRECT_ENTRY_SIZE));
            write_slice_at(&mut table, off, &entry.virt_offset.to_le_bytes());
            write_slice_at(
                &mut table,
                off.saturating_add(8),
                &entry.phys_offset.to_le_bytes(),
            );
            let idx_val: i32 = i32::from(entry.is_patch);
            write_slice_at(&mut table, off.saturating_add(16), &idx_val.to_le_bytes());
        }
    }
    (hdr, table)
}

/// Builds a synthetic `AesCtrCounterExtendedStorage` BKTR header + node/entry table for tests.
#[must_use]
pub fn build_synthetic_bktr_aes_ctr_ex(
    entries: &[BktrAesCtrExEntry],
    end_offset: u64,
) -> ([u8; 16], Vec<u8>) {
    let entry_count = u32::try_from(entries.len()).unwrap_or(0);
    let mut hdr = [0u8; 16];
    write_slice_at(&mut hdr, 0, &BKTR_MAGIC);
    write_slice_at(&mut hdr, 4, &BKTR_VERSION.to_le_bytes());
    write_slice_at(&mut hdr, 8, &entry_count.to_le_bytes());
    if entries.is_empty() {
        return (hdr, Vec::new());
    }
    let entries_per_node = AES_CTR_EX_ENTRIES_PER_NODE;
    let entry_set_count = entries.len().div_ceil(entries_per_node);
    let mut table =
        vec![0u8; BKTR_NODE_SIZE.saturating_mul(1usize.saturating_add(entry_set_count))];
    write_slice_at(&mut table, 0, &0i32.to_le_bytes());
    write_slice_at(
        &mut table,
        4,
        &i32::try_from(entry_set_count).unwrap_or(0).to_le_bytes(),
    );
    write_slice_at(&mut table, 8, &end_offset.to_le_bytes());
    for (set_idx, chunk) in entries.chunks(entries_per_node).enumerate() {
        let base = BKTR_NODE_SIZE.saturating_mul(1usize.saturating_add(set_idx));
        let leaf_end = entries
            .get((set_idx.saturating_add(1)).saturating_mul(entries_per_node))
            .map_or(end_offset, |e| e.offset);
        write_slice_at(
            &mut table,
            base,
            &i32::try_from(set_idx).unwrap_or(0).to_le_bytes(),
        );
        write_slice_at(
            &mut table,
            base.saturating_add(4),
            &i32::try_from(chunk.len()).unwrap_or(0).to_le_bytes(),
        );
        write_slice_at(&mut table, base.saturating_add(8), &leaf_end.to_le_bytes());
        for (i, entry) in chunk.iter().enumerate() {
            let off = base
                .saturating_add(BKTR_NODE_HEADER_SIZE)
                .saturating_add(i.saturating_mul(BKTR_AES_CTR_EX_ENTRY_SIZE));
            write_slice_at(&mut table, off, &entry.offset.to_le_bytes());
            write_slice_at(
                &mut table,
                off.saturating_add(8),
                &[u8::from(!entry.encrypted)],
            );
            write_slice_at(
                &mut table,
                off.saturating_add(12),
                &entry.generation.to_le_bytes(),
            );
        }
    }
    (hdr, table)
}

#[cfg(test)]
mod tests {
    use std::io::Cursor;
    use std::sync::Arc;

    use super::{
        BKTR_NODE_HEADER_SIZE, BKTR_NODE_SIZE, BktrAesCtrExEntry, BktrAesCtrExTable,
        BktrIndirectTable, BktrPatchedRomFsStorage, BktrRelocationEntry,
        build_synthetic_bktr_aes_ctr_ex, build_synthetic_bktr_indirect,
    };
    use crate::container::ContainerError;
    use crate::container::crypto::aes_128_ctr_apply;
    use crate::container::nca::{NcaBktrInfo, NcaRomFsRegion, NcaSectionCrypto};
    use crate::result::ResultCode;
    use crate::services::romfs::{
        MemoryStorage, RomFsEntry, RomFsView, VirtualStorage, build_romfs_image,
        read_romfs_entries_from_storage,
    };

    fn encrypt_bktr_subrange(
        key: &[u8; 16],
        iv_upper8: [u8; 8],
        nca_section_offset: u64,
        generation: u32,
        buf: &mut [u8],
        start: usize,
        end: usize,
    ) {
        let g = generation.to_be_bytes();
        let sub_iv = [
            iv_upper8[0],
            iv_upper8[1],
            iv_upper8[2],
            iv_upper8[3],
            g[0],
            g[1],
            g[2],
            g[3],
        ];
        aes_128_ctr_apply(
            key,
            sub_iv,
            nca_section_offset.saturating_add(start as u64),
            &mut buf[start..end],
        );
    }

    fn build_bktr_patched_nca_fixture(
        patched_romfs: &[u8],
        romfs_off: u64,
        nca_section_offset: usize,
        key: [u8; 16],
        iv_upper8: [u8; 8],
    ) -> (Vec<u8>, NcaRomFsRegion) {
        let nca_section_offset_u64 = nca_section_offset as u64;
        let split1 = 0x200usize.min(patched_romfs.len());
        let split2 = 0x300usize.min(patched_romfs.len());
        let aligned_patch_len = patched_romfs.len().next_multiple_of(16);
        let mut patch_phys = vec![0u8; aligned_patch_len];
        patch_phys[..patched_romfs.len()].copy_from_slice(patched_romfs);
        encrypt_bktr_subrange(
            &key,
            iv_upper8,
            nca_section_offset_u64,
            2,
            &mut patch_phys,
            0,
            split1,
        );
        encrypt_bktr_subrange(
            &key,
            iv_upper8,
            nca_section_offset_u64,
            7,
            &mut patch_phys,
            split2,
            aligned_patch_len,
        );
        let (indirect_hdr, mut indirect_table) = build_synthetic_bktr_indirect(
            &[
                BktrRelocationEntry {
                    virt_offset: 0,
                    phys_offset: 0,
                    is_patch: false,
                },
                BktrRelocationEntry {
                    virt_offset: romfs_off,
                    phys_offset: 0,
                    is_patch: true,
                },
            ],
            romfs_off.saturating_add(patched_romfs.len() as u64),
        );
        let (aes_hdr, mut aes_table) = build_synthetic_bktr_aes_ctr_ex(
            &[
                BktrAesCtrExEntry {
                    offset: 0,
                    encrypted: true,
                    generation: 2,
                },
                BktrAesCtrExEntry {
                    offset: split1 as u64,
                    encrypted: false,
                    generation: 0,
                },
                BktrAesCtrExEntry {
                    offset: split2 as u64,
                    encrypted: true,
                    generation: 7,
                },
            ],
            aligned_patch_len as u64,
        );
        let indirect_off = aligned_patch_len as u64;
        let indirect_size = indirect_table.len() as u64;
        let aes_off = indirect_off.saturating_add(indirect_size);
        let aes_size = aes_table.len() as u64;
        aes_128_ctr_apply(
            &key,
            iv_upper8,
            nca_section_offset_u64.saturating_add(indirect_off),
            &mut indirect_table,
        );
        aes_128_ctr_apply(
            &key,
            iv_upper8,
            nca_section_offset_u64.saturating_add(aes_off),
            &mut aes_table,
        );
        let mut nca_stream = vec![0u8; nca_section_offset];
        nca_stream.extend_from_slice(&patch_phys);
        nca_stream.extend_from_slice(&indirect_table);
        nca_stream.extend_from_slice(&aes_table);
        let region = NcaRomFsRegion {
            section_index: 1,
            nca_offset: nca_section_offset_u64.saturating_add(romfs_off),
            size: patched_romfs.len() as u64,
            crypto: NcaSectionCrypto::AesCtr { key, iv_upper8 },
            section_nca_offset: nca_section_offset_u64,
            section_size: patch_phys
                .len()
                .saturating_add(indirect_table.len())
                .saturating_add(aes_table.len()) as u64,
            data_offset_in_section: romfs_off,
            bktr: Some(NcaBktrInfo {
                indirect_offset: indirect_off,
                indirect_size,
                indirect_header: indirect_hdr,
                aes_ctr_ex_offset: aes_off,
                aes_ctr_ex_size: aes_size,
                aes_ctr_ex_header: aes_hdr,
            }),
            compression: None,
        };
        (nca_stream, region)
    }

    #[test]
    fn bktr_patched_romfs_overrides_blocks_extends_size_and_decrypts_multi_generation() {
        let base_romfs = build_romfs_image(&[
            RomFsEntry {
                path: String::from("keep.txt"),
                data: b"BASE_KEEP_CONTENT".to_vec(),
            },
            RomFsEntry {
                path: String::from("patch.txt"),
                data: b"OLD_VERSION".to_vec(),
            },
        ])
        .expect("base romfs");
        let patched_romfs = build_romfs_image(&[
            RomFsEntry {
                path: String::from("keep.txt"),
                data: b"BASE_KEEP_CONTENT".to_vec(),
            },
            RomFsEntry {
                path: String::from("patch.txt"),
                data: b"UPDATED_VERSION_EXTENDED_PAYLOAD".to_vec(),
            },
            RomFsEntry {
                path: String::from("added.bin"),
                data: vec![0xA5; 96],
            },
        ])
        .expect("patched romfs");

        let romfs_off: usize = 0x200;
        let mut base_section_bytes = vec![0xEEu8; romfs_off];
        base_section_bytes.extend_from_slice(&base_romfs);
        let base_section: Arc<dyn VirtualStorage> =
            Arc::new(MemoryStorage::new(base_section_bytes));
        let (nca_stream, region) = build_bktr_patched_nca_fixture(
            &patched_romfs,
            romfs_off as u64,
            0x1000,
            [0x42u8; 16],
            [0x11, 0x22, 0x33, 0x44, 0x00, 0x00, 0x00, 0x01],
        );

        let storage = BktrPatchedRomFsStorage::open(
            Arc::clone(&base_section),
            Cursor::new(nca_stream),
            0,
            region,
        )
        .expect("open bktr patched romfs");
        assert_eq!(storage.size(), patched_romfs.len() as u64);
        assert_eq!(storage.indirect_table().entries().len(), 2);
        assert_eq!(storage.aes_ctr_ex_table().entries().len(), 3);
        assert!(storage.aes_ctr_ex_table().end_offset() > 16);
        assert!(
            storage
                .indirect_table()
                .lookup(storage.indirect_table().end_offset())
                .is_none()
        );
        assert!(
            storage
                .aes_ctr_ex_table()
                .lookup(storage.aes_ctr_ex_table().end_offset())
                .is_none()
        );
        assert!(format!("{storage:?}").contains("BktrPatchedRomFsStorage"));

        let spans = read_romfs_entries_from_storage(&storage).expect("read spans");
        assert_eq!(spans.len(), 3);
        let mut full_patched = vec![0u8; patched_romfs.len()];
        storage
            .read_at(0, &mut full_patched)
            .expect("read full patched romfs");
        let romfs = RomFsView::parse(&full_patched).expect("parse patched romfs");
        assert_eq!(
            romfs.read_file("keep.txt").expect("keep.txt"),
            Some(&b"BASE_KEEP_CONTENT"[..])
        );
        assert_eq!(
            romfs.read_file("patch.txt").expect("patch.txt"),
            Some(&b"UPDATED_VERSION_EXTENDED_PAYLOAD"[..])
        );
        assert_eq!(
            romfs.read_file("added.bin").expect("added.bin"),
            Some(&vec![0xA5; 96][..])
        );
    }

    #[test]
    fn bktr_cross_bucket_base_and_patch_splice_reads_exact_bytes() {
        let base_bytes: Vec<u8> = (0..64u8).collect();
        let base_section: Arc<dyn VirtualStorage> = Arc::new(MemoryStorage::new(base_bytes));
        let patch_bytes: Vec<u8> = (100..132u8).collect();

        let (indirect_hdr, indirect_table) = build_synthetic_bktr_indirect(
            &[
                BktrRelocationEntry {
                    virt_offset: 0,
                    phys_offset: 0,
                    is_patch: false,
                },
                BktrRelocationEntry {
                    virt_offset: 16,
                    phys_offset: 0,
                    is_patch: true,
                },
                BktrRelocationEntry {
                    virt_offset: 48,
                    phys_offset: 48,
                    is_patch: false,
                },
            ],
            64,
        );
        let (aes_hdr, aes_table) = build_synthetic_bktr_aes_ctr_ex(
            &[BktrAesCtrExEntry {
                offset: 0,
                encrypted: false,
                generation: 0,
            }],
            32,
        );

        let mut stream = patch_bytes.clone();
        let indirect_off = stream.len() as u64;
        stream.extend_from_slice(&indirect_table);
        let aes_off = stream.len() as u64;
        stream.extend_from_slice(&aes_table);

        let region = NcaRomFsRegion {
            section_index: 1,
            nca_offset: 0,
            size: 64,
            crypto: NcaSectionCrypto::None,
            section_nca_offset: 0,
            section_size: stream.len() as u64,
            data_offset_in_section: 0,
            bktr: Some(NcaBktrInfo {
                indirect_offset: indirect_off,
                indirect_size: indirect_table.len() as u64,
                indirect_header: indirect_hdr,
                aes_ctr_ex_offset: aes_off,
                aes_ctr_ex_size: aes_table.len() as u64,
                aes_ctr_ex_header: aes_hdr,
            }),
            compression: None,
        };

        let storage = BktrPatchedRomFsStorage::open(base_section, Cursor::new(stream), 0, region)
            .expect("open splice");
        let mut out = vec![0u8; 64];
        storage.read_at(0, &mut out).expect("read");
        assert_eq!(&out[0..16], &(0..16u8).collect::<Vec<_>>()[..]);
        assert_eq!(&out[16..48], &patch_bytes[..]);
        assert_eq!(&out[48..64], &(48..64u8).collect::<Vec<_>>()[..]);
        // Unaligned partial read spanning base -> patch -> base
        let mut mid = vec![0u8; 40];
        storage.read_at(12, &mut mid).expect("mid read");
        assert_eq!(&mid[..], &out[12..52]);
        // Out of range read fails closed with FS_OUT_OF_RANGE
        assert_eq!(
            storage.read_at(64, &mut mid),
            Err(ResultCode::FS_OUT_OF_RANGE)
        );
    }

    #[test]
    fn bktr_parsers_fail_closed_on_corrupt_headers_and_tables() {
        let (mut bad_magic, table) = build_synthetic_bktr_indirect(
            &[BktrRelocationEntry {
                virt_offset: 0,
                phys_offset: 0,
                is_patch: false,
            }],
            0x100,
        );
        bad_magic[0] = b'X';
        assert!(matches!(
            BktrIndirectTable::parse(bad_magic, &table),
            Err(ContainerError::InvalidMagic { .. })
        ));

        let (mut bad_ver, table) = build_synthetic_bktr_indirect(
            &[BktrRelocationEntry {
                virt_offset: 0,
                phys_offset: 0,
                is_patch: false,
            }],
            0x100,
        );
        bad_ver[4] = 2;
        assert_eq!(
            BktrIndirectTable::parse(bad_ver, &table),
            Err(ContainerError::InvalidField("bktr header version"))
        );

        let (mut bad_rsv, table) = build_synthetic_bktr_indirect(
            &[BktrRelocationEntry {
                virt_offset: 0,
                phys_offset: 0,
                is_patch: false,
            }],
            0x100,
        );
        bad_rsv[12] = 1;
        assert_eq!(
            BktrIndirectTable::parse(bad_rsv, &table),
            Err(ContainerError::InvalidField("bktr non-zero reserved"))
        );

        // Non-monotonic indirect entries
        let (hdr, table) = build_synthetic_bktr_indirect(
            &[
                BktrRelocationEntry {
                    virt_offset: 0x20,
                    phys_offset: 0,
                    is_patch: false,
                },
                BktrRelocationEntry {
                    virt_offset: 0x10,
                    phys_offset: 0,
                    is_patch: true,
                },
            ],
            0x100,
        );
        assert_eq!(
            BktrIndirectTable::parse(hdr, &table),
            Err(ContainerError::InvalidField(
                "bktr indirect non-monotonic virt_offset"
            ))
        );

        // Invalid storage_index
        let (hdr, mut bad_idx_table) = build_synthetic_bktr_indirect(
            &[BktrRelocationEntry {
                virt_offset: 0,
                phys_offset: 0,
                is_patch: false,
            }],
            0x100,
        );
        bad_idx_table[BKTR_NODE_SIZE + BKTR_NODE_HEADER_SIZE + 16
            ..BKTR_NODE_SIZE + BKTR_NODE_HEADER_SIZE + 20]
            .copy_from_slice(&2i32.to_le_bytes());
        assert_eq!(
            BktrIndirectTable::parse(hdr, &bad_idx_table),
            Err(ContainerError::InvalidField("bktr indirect storage_index"))
        );

        // Unaligned AesCtrEx offset
        let (aes_hdr, aes_table) = build_synthetic_bktr_aes_ctr_ex(
            &[BktrAesCtrExEntry {
                offset: 7,
                encrypted: true,
                generation: 1,
            }],
            0x100,
        );
        assert_eq!(
            BktrAesCtrExTable::parse(aes_hdr, &aes_table),
            Err(ContainerError::InvalidField(
                "bktr aes_ctr_ex unaligned offset"
            ))
        );

        // Truncated table
        let (hdr, table) = build_synthetic_bktr_aes_ctr_ex(
            &[BktrAesCtrExEntry {
                offset: 0,
                encrypted: true,
                generation: 1,
            }],
            0x100,
        );
        assert!(matches!(
            BktrAesCtrExTable::parse(hdr, &table[..BKTR_NODE_SIZE]),
            Err(ContainerError::Truncated { .. })
        ));

        // Empty table is valid
        let (empty_hdr, empty_bytes) = build_synthetic_bktr_indirect(&[], 0);
        let parsed_empty = BktrIndirectTable::parse(empty_hdr, &empty_bytes).expect("empty");
        assert_eq!(parsed_empty.end_offset(), 0);
        assert!(parsed_empty.lookup(0).is_none());
        let (empty_aes_hdr, empty_aes_bytes) = build_synthetic_bktr_aes_ctr_ex(&[], 0);
        let parsed_empty_aes =
            BktrAesCtrExTable::parse(empty_aes_hdr, &empty_aes_bytes).expect("empty aes");
        assert!(parsed_empty_aes.lookup(0).is_none());
    }

    #[test]
    fn bktr_storage_and_limits_fail_closed() {
        let (empty_hdr, _) = build_synthetic_bktr_indirect(&[], 0);
        // Extra trailing bytes in indirect table are accepted (kills < vs > mutation).
        let (hdr_ok, mut padded_table) = build_synthetic_bktr_indirect(
            &[BktrRelocationEntry {
                virt_offset: 0,
                phys_offset: 0,
                is_patch: false,
            }],
            0x100,
        );
        padded_table.push(0xAA);
        assert_eq!(
            BktrIndirectTable::parse(hdr_ok, &padded_table)
                .expect("padded ok")
                .end_offset(),
            0x100
        );

        // Header entry_count boundary: MAX_BKTR_ENTRIES + 1 -> LimitExceeded; MAX_BKTR_ENTRIES -> Truncated.
        let mut over_max = empty_hdr;
        over_max[8..12]
            .copy_from_slice(&(u32::try_from(super::MAX_BKTR_ENTRIES + 1).unwrap()).to_le_bytes());
        assert!(matches!(
            BktrIndirectTable::parse(over_max, &[]),
            Err(ContainerError::LimitExceeded { .. })
        ));
        let mut at_max = empty_hdr;
        at_max[8..12]
            .copy_from_slice(&(u32::try_from(super::MAX_BKTR_ENTRIES).unwrap()).to_le_bytes());
        assert!(matches!(
            BktrIndirectTable::parse(at_max, &[]),
            Err(ContainerError::Truncated { .. })
        ));

        // Leaf node count == 0 and count > max_entries_per_node fail closed.
        let (hdr_leaf, mut zero_leaf) = build_synthetic_bktr_indirect(
            &[BktrRelocationEntry {
                virt_offset: 0,
                phys_offset: 0,
                is_patch: false,
            }],
            0x100,
        );
        zero_leaf[BKTR_NODE_SIZE + 4..BKTR_NODE_SIZE + 8].copy_from_slice(&0i32.to_le_bytes());
        assert_eq!(
            BktrIndirectTable::parse(hdr_leaf, &zero_leaf),
            Err(ContainerError::InvalidField("bktr node count out of range"))
        );
        let mut over_leaf = zero_leaf;
        over_leaf[BKTR_NODE_SIZE + 4..BKTR_NODE_SIZE + 8].copy_from_slice(&819i32.to_le_bytes());
        assert_eq!(
            BktrIndirectTable::parse(hdr_leaf, &over_leaf),
            Err(ContainerError::InvalidField("bktr node count out of range"))
        );
        // Exact max_entries_per_node (818) is accepted by parse_leaf_node_header.
        let mut exact_leaf = [0u8; BKTR_NODE_SIZE];
        exact_leaf[4..8].copy_from_slice(&818i32.to_le_bytes());
        assert_eq!(
            super::parse_leaf_node_header(&exact_leaf, 0, 818),
            Ok((818, 0))
        );

        // BktrPatchedRomFsStorage::open rejects romfs_end > indirect.end_offset and table > MAX_BKTR_TABLE_BYTES.
        let base_mem: Arc<dyn VirtualStorage> = Arc::new(MemoryStorage::new(vec![0u8; 64]));
        let (ind_h, ind_t) = build_synthetic_bktr_indirect(
            &[BktrRelocationEntry {
                virt_offset: 0,
                phys_offset: 0,
                is_patch: true,
            }],
            32,
        );
        let (aes_h, aes_t) = build_synthetic_bktr_aes_ctr_ex(
            &[BktrAesCtrExEntry {
                offset: 0,
                encrypted: false,
                generation: 0,
            }],
            0x1_0000,
        );
        let mut stream = vec![0x55u8; 16];
        let ind_off = stream.len() as u64;
        stream.extend_from_slice(&ind_t);
        let aes_off = stream.len() as u64;
        stream.extend_from_slice(&aes_t);
        let mut region = NcaRomFsRegion {
            section_index: 1,
            nca_offset: 0,
            size: 33, // > indirect.end_offset (32)
            crypto: NcaSectionCrypto::None,
            section_nca_offset: 0,
            section_size: stream.len() as u64,
            data_offset_in_section: 0,
            bktr: Some(NcaBktrInfo {
                indirect_offset: ind_off,
                indirect_size: ind_t.len() as u64,
                indirect_header: ind_h,
                aes_ctr_ex_offset: aes_off,
                aes_ctr_ex_size: aes_t.len() as u64,
                aes_ctr_ex_header: aes_h,
            }),
            compression: None,
        };
        assert!(matches!(
            BktrPatchedRomFsStorage::open(
                Arc::clone(&base_mem),
                Cursor::new(stream.clone()),
                0,
                region
            ),
            Err(ContainerError::OutOfBounds { .. })
        ));
        // Relocation starts at (ind_off - 16) == 0: 16 bytes reaches exact patch_data_size (ok),
        // 17 bytes crosses into IndirectStorage metadata and fails closed with FS_OUT_OF_RANGE.
        let (tail_hdr, tail_tbl) = build_synthetic_bktr_indirect(
            &[BktrRelocationEntry {
                virt_offset: 0,
                phys_offset: ind_off.saturating_sub(16),
                is_patch: true,
            }],
            32,
        );
        let mut stream2 = vec![0x55u8; 16];
        stream2.extend_from_slice(&tail_tbl);
        stream2.extend_from_slice(&aes_t);
        region.size = 32;
        if let Some(b) = region.bktr.as_mut() {
            b.indirect_header = tail_hdr;
        }
        let st =
            BktrPatchedRomFsStorage::open(Arc::clone(&base_mem), Cursor::new(stream2), 0, region)
                .expect("open valid");
        let mut ok16 = [0u8; 16];
        st.read_at(0, &mut ok16)
            .expect("read exact patch_data_size");
        let mut bad17 = [0u8; 17];
        assert_eq!(st.read_at(0, &mut bad17), Err(ResultCode::FS_OUT_OF_RANGE));

        // Table size exceeding MAX_BKTR_TABLE_BYTES fails closed.
        let mut huge_region = region;
        if let Some(b) = huge_region.bktr.as_mut() {
            b.indirect_size = (super::MAX_BKTR_TABLE_BYTES as u64) + 1;
        }
        assert!(matches!(
            BktrPatchedRomFsStorage::open(
                Arc::clone(&base_mem),
                Cursor::new(stream.clone()),
                0,
                huge_region
            ),
            Err(ContainerError::LimitExceeded { .. })
        ));
        // Exact MAX_BKTR_TABLE_BYTES passes the limit check (fails on short stream EOF, not LimitExceeded).
        if let Some(b) = huge_region.bktr.as_mut() {
            b.indirect_size = super::MAX_BKTR_TABLE_BYTES as u64;
        }
        assert!(matches!(
            BktrPatchedRomFsStorage::open(base_mem, Cursor::new(stream), 0, huge_region),
            Err(ContainerError::Io(_))
        ));
    }
}
