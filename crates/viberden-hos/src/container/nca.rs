//! Pure-Rust Nintendo Content Archive (`NCA3`) header decryption, key resolution,
//! `ExeFS` extraction, and lazy streaming `RomFS` region reader.

use std::fmt;
use std::io::{self, Read, Seek, SeekFrom};

use crate::container::crypto::{Aes128, NintendoAes128Xts, aes_128_ctr_apply};
use crate::container::keys::KeySet;
use crate::container::pfs0::{Pfs0Archive, Pfs0View};
use crate::container::{
    ContainerError, check_range, read_array, read_u16_le, read_u32_le, read_u64_le,
};
use crate::loader::{EXEFS_NSO_LOAD_ORDER, ExefsModuleInput};

/// 4-byte ASCII magic for `NCA3` headers.
pub const NCA3_MAGIC: [u8; 4] = *b"NCA3";

/// 4-byte ASCII magic for IVFC `RomFS` integrity metadata.
pub const IVFC_MAGIC: [u8; 4] = *b"IVFC";

/// 4-byte ASCII magic for `BucketTree` (`BKTR`) patch metadata headers.
pub const BKTR_MAGIC: [u8; 4] = *b"BKTR";

/// Total encrypted NCA3 header size in bytes (`0x400` main header + `4 * 0x200` FS headers).
pub const NCA_HEADER_SIZE: usize = 0xC00;

/// NCA section media unit size in bytes (`0x200`).
pub const NCA_MEDIA_UNIT_SIZE: u64 = 0x200;

const NCA_SECTION_COUNT: usize = 4;
const NCA_FS_HEADER_OFFSET: usize = 0x400;
const NCA_FS_HEADER_SIZE: usize = 0x200;
/// Defensive upper bound on in-memory `ExeFS` section extraction (256 MiB).
pub const MAX_EXEFS_SECTION_BYTES: usize = 0x1000_0000;
const MAX_IVFC_LAYERS: u32 = 7;

/// NCA content type discriminant (`NcaHeader::ContentType` at offset `0x205`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum NcaContentType {
    /// Executable program (`0`).
    Program = 0,
    /// Content metadata (`1`).
    Meta = 1,
    /// Control NACP/icon (`2`).
    Control = 2,
    /// HTML manual (`3`).
    Manual = 3,
    /// Standalone data (`4`).
    Data = 4,
    /// Public data (`5`).
    PublicData = 5,
}

impl NcaContentType {
    fn from_byte(raw: u8) -> Result<Self, ContainerError> {
        match raw {
            0 => Ok(Self::Program),
            1 => Ok(Self::Meta),
            2 => Ok(Self::Control),
            3 => Ok(Self::Manual),
            4 => Ok(Self::Data),
            5 => Ok(Self::PublicData),
            _ => Err(ContainerError::InvalidField("nca content_type")),
        }
    }
}

/// NCA filesystem section type (`NcaFsHeader::FsType` at FS header `+0x02`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum NcaFsType {
    /// Read-only filesystem (`0`).
    RomFs = 0,
    /// Partition filesystem (`1`, used for `ExeFS` and Logo).
    PartitionFs = 1,
}

impl NcaFsType {
    fn from_byte(raw: u8) -> Result<Self, ContainerError> {
        match raw {
            0 => Ok(Self::RomFs),
            1 => Ok(Self::PartitionFs),
            _ => Err(ContainerError::InvalidField("nca fs_type")),
        }
    }
}

/// NCA section hash layer type (`NcaFsHeader::HashType` at FS header `+0x03`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum NcaHashType {
    /// Hierarchical SHA-256 (`2`, used for `ExeFS` `PFS0`).
    HierarchicalSha256 = 2,
    /// Hierarchical IVFC integrity (`3`, used for `RomFS`).
    HierarchicalIntegrity = 3,
}

impl NcaHashType {
    fn from_byte(raw: u8) -> Result<Self, ContainerError> {
        match raw {
            2 => Ok(Self::HierarchicalSha256),
            3 => Ok(Self::HierarchicalIntegrity),
            other => Err(ContainerError::UnsupportedHashType(other)),
        }
    }
}

/// NCA section encryption mode (`NcaFsHeader::EncryptionType` at FS header `+0x04`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum NcaEncryptionType {
    /// Plaintext / unencrypted section (`1`).
    None = 1,
    /// AES-128-CTR section (`3`).
    AesCtr = 3,
    /// AES-128-CTR counter-extended BKTR update section (`4`).
    AesCtrEx = 4,
}

impl NcaEncryptionType {
    fn from_byte(raw: u8) -> Result<Self, ContainerError> {
        match raw {
            1 => Ok(Self::None),
            3 => Ok(Self::AesCtr),
            4 => Ok(Self::AesCtrEx),
            other => Err(ContainerError::UnsupportedEncryption(other)),
        }
    }
}

/// Parsed `NcaPatchInfo` (`fs_hdr + 0x100..0x140`) metadata for BKTR `AesCtrEx` update sections.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct NcaBktrInfo {
    /// Section-relative byte offset of the `IndirectStorage` bucket tree table.
    pub indirect_offset: u64,
    /// Byte size of the `IndirectStorage` bucket tree table.
    pub indirect_size: u64,
    /// 16-byte `BucketTree::Header` for the `IndirectStorage` table.
    pub indirect_header: [u8; 16],
    /// Section-relative byte offset of the `AesCtrExStorage` bucket tree table.
    pub aes_ctr_ex_offset: u64,
    /// Byte size of the `AesCtrExStorage` bucket tree table.
    pub aes_ctr_ex_size: u64,
    /// 16-byte `BucketTree::Header` for the `AesCtrExStorage` table.
    pub aes_ctr_ex_header: [u8; 16],
}

/// Parsed `NcaCompressionInfo` (`fs_hdr + 0x178`): where the data level keeps its block table.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct NcaCompressionInfo {
    /// Byte offset of the block table in the data level of the section.
    pub table_offset: u64,
    /// Byte size of the block table.
    pub table_size: u64,
    /// 16-byte `BucketTree::Header` of the block table.
    pub table_header: [u8; 16],
}

/// Decrypted section table entry (`0x240 + 0x10 * i`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct NcaSectionEntry {
    /// Byte offset from the start of the NCA (`start_sector * 0x200`).
    pub offset: u64,
    /// Byte length of the section (`(end_sector - start_sector) * 0x200`).
    pub size: u64,
}

/// Parsed `NcaFsHeader` metadata for one active section (`0x400 + 0x200 * i`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct NcaFsHeaderInfo {
    /// FS header version (typically `2`).
    pub version: u16,
    /// Filesystem type (`RomFs` or `PartitionFs`).
    pub fs_type: NcaFsType,
    /// Hash / integrity layer type.
    pub hash_type: NcaHashType,
    /// Section encryption type (`None` or `AesCtr`).
    pub encryption_type: NcaEncryptionType,
    /// Byte offset of the inner filesystem payload relative to the section start.
    pub data_offset_in_section: u64,
    /// Byte length of the inner filesystem payload.
    pub data_size: u64,
    /// Big-endian upper 8 bytes of the AES-128-CTR IV (`u64::from_le_bytes(hdr[0x140..0x148]).to_be_bytes()`).
    pub ctr_iv_upper8: [u8; 8],
    /// Parsed BKTR `NcaPatchInfo` metadata when `encryption_type == NcaEncryptionType::AesCtrEx`.
    pub bktr: Option<NcaBktrInfo>,
    /// Whether parts of the section were left out of the file (`NcaSparseInfo::generation != 0`):
    /// publishers drop from the base what the title's update replaces.
    pub is_sparse: bool,
    /// Present when the data level holds the image compressed.
    pub compression: Option<NcaCompressionInfo>,
}

/// Decrypted `NCA3` header summary.
#[derive(Clone, PartialEq, Eq)]
pub struct NcaHeaderInfo {
    /// Content type (`Program`, `Meta`, `Control`, etc.).
    pub content_type: NcaContentType,
    /// 64-bit program / title ID (`0x210..0x218`).
    pub title_id: u64,
    /// Declared total NCA content size in bytes (`0x208..0x210`).
    pub content_size: u64,
    /// Normalized master key generation index (`0..=31`).
    pub key_generation: u8,
    /// 16-byte rights ID (`0x230..0x240`, all-zero for standard key-area crypto).
    pub rights_id: [u8; 16],
    /// Four section table slots (`None` if empty).
    pub sections: [Option<NcaSectionEntry>; NCA_SECTION_COUNT],
    /// Four FS headers matching active sections (`None` if inactive).
    pub fs_headers: [Option<NcaFsHeaderInfo>; NCA_SECTION_COUNT],
    encrypted_key_area_ctr: [u8; 16],
}

impl fmt::Debug for NcaHeaderInfo {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("NcaHeaderInfo")
            .field("content_type", &self.content_type)
            .field("title_id", &self.title_id)
            .field("content_size", &self.content_size)
            .field("key_generation", &self.key_generation)
            .field("rights_id", &self.rights_id)
            .field("sections", &self.sections)
            .field("fs_headers", &self.fs_headers)
            .field("encrypted_key_area_ctr", &"<redacted>")
            .finish()
    }
}

/// Cryptographic parameters for reading an NCA section lazily.
///
/// [`fmt::Debug`] always redacts AES key bytes.
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum NcaSectionCrypto {
    /// Section payload is plaintext (`EncryptionType::None`).
    None,
    /// Section payload uses Nintendo NCA AES-128-CTR.
    AesCtr {
        /// Decrypted 128-bit section key.
        key: [u8; 16],
        /// Big-endian upper 8 bytes of the 128-bit CTR IV.
        iv_upper8: [u8; 8],
    },
}

impl fmt::Debug for NcaSectionCrypto {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::None => f.write_str("NcaSectionCrypto::None"),
            Self::AesCtr { iv_upper8, .. } => f
                .debug_struct("NcaSectionCrypto::AesCtr")
                .field("key", &"<redacted>")
                .field("iv_upper8", iv_upper8)
                .finish(),
        }
    }
}

/// Lazy descriptor for an NCA's IVFC level-6 `RomFS` byte range and CTR state.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct NcaRomFsRegion {
    /// NCA section slot index (`0..4`).
    pub section_index: usize,
    /// Byte offset of the `RomFS` image relative to the start of the NCA.
    pub nca_offset: u64,
    /// Byte length of the `RomFS` image.
    pub size: u64,
    /// Decryption parameters for streaming reads over this region.
    pub crypto: NcaSectionCrypto,
    /// Byte offset of the enclosing NCA section relative to the start of the NCA.
    pub section_nca_offset: u64,
    /// Physical byte length of the enclosing NCA section.
    pub section_size: u64,
    /// Byte offset of the IVFC level-6 `RomFS` payload relative to the section start.
    pub data_offset_in_section: u64,
    /// Present when this `RomFS` section is an `AesCtrEx` BKTR patch section.
    pub bktr: Option<NcaBktrInfo>,
    /// Present when `size` bytes hold the image compressed: read it through
    /// [`CompressedRomFsStorage`](crate::container::CompressedRomFsStorage).
    pub compression: Option<NcaCompressionInfo>,
}

impl NcaRomFsRegion {
    /// Opens a streaming decrypted [`NcaSectionReader`] over this `RomFS` region.
    ///
    /// `nca_base_offset_in_stream` is the byte offset where the NCA begins inside `reader`
    /// (e.g. `0` for a standalone `.nca` file, or `program_nca_offset` inside an `.nsp`).
    pub fn open_reader<R: Read + Seek>(
        &self,
        reader: R,
        nca_base_offset_in_stream: u64,
    ) -> Result<NcaSectionReader<R>, ContainerError> {
        let stream_base = nca_base_offset_in_stream
            .checked_add(self.nca_offset)
            .ok_or(ContainerError::Overflow)?;
        Ok(NcaSectionReader::new(
            reader,
            stream_base,
            self.nca_offset,
            self.size,
            self.crypto,
        ))
    }

    /// Opens a streaming decrypted [`NcaSectionReader`] over the entire enclosing NCA section
    /// (used as base `storage[0]` for BKTR `IndirectStorage` patched updates).
    pub fn open_section_reader<R: Read + Seek>(
        &self,
        reader: R,
        nca_base_offset_in_stream: u64,
    ) -> Result<NcaSectionReader<R>, ContainerError> {
        let stream_base = nca_base_offset_in_stream
            .checked_add(self.section_nca_offset)
            .ok_or(ContainerError::Overflow)?;
        Ok(NcaSectionReader::new(
            reader,
            stream_base,
            self.section_nca_offset,
            self.section_size,
            self.crypto,
        ))
    }
}

/// Extracted `ExeFS` contents directly consumable by [`crate::loader::plan_exefs_load`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ExefsExtracted {
    /// Raw `main.npdm` bytes.
    pub npdm_bytes: Vec<u8>,
    /// Extracted NSO modules (`rtld`, `main`, `subsdk0..9`, `sdk`).
    pub modules: Vec<ExefsModuleInput>,
}

/// Applies an update `ExeFS` onto a base `ExeFS` following Horizon OS update semantics:
/// when the update supplies an `ExeFS` (`main.npdm` or any NSO module), it replaces the base
/// `ExeFS` completely in canonical HOS load order so stale base NSOs removed in the update are
/// never retained. When the update `ExeFS` is empty, the base `ExeFS` is preserved.
#[must_use]
pub fn overlay_exefs(base: &ExefsExtracted, update: &ExefsExtracted) -> ExefsExtracted {
    let source = if !update.npdm_bytes.is_empty() || !update.modules.is_empty() {
        update
    } else {
        base
    };
    let mut modules = Vec::new();
    for canonical_name in EXEFS_NSO_LOAD_ORDER {
        if let Some(m) = source.modules.iter().find(|m| m.name == canonical_name) {
            modules.push(m.clone());
        }
    }
    ExefsExtracted {
        npdm_bytes: source.npdm_bytes.clone(),
        modules,
    }
}

/// Streaming decrypted `Read + Seek` view over an NCA `NoCrypto` or `AesCtr` byte region.
pub struct NcaSectionReader<R> {
    reader: R,
    stream_base: u64,
    nca_data_offset: u64,
    len: u64,
    pos: u64,
    crypto: NcaSectionCrypto,
}

impl<R: fmt::Debug> fmt::Debug for NcaSectionReader<R> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("NcaSectionReader")
            .field("stream_base", &self.stream_base)
            .field("nca_data_offset", &self.nca_data_offset)
            .field("len", &self.len)
            .field("pos", &self.pos)
            .field("crypto", &self.crypto)
            .finish_non_exhaustive()
    }
}

impl<R> NcaSectionReader<R> {
    /// Creates a new streaming decrypted section reader.
    #[must_use]
    pub const fn new(
        reader: R,
        stream_base: u64,
        nca_data_offset: u64,
        len: u64,
        crypto: NcaSectionCrypto,
    ) -> Self {
        Self {
            reader,
            stream_base,
            nca_data_offset,
            len,
            pos: 0,
            crypto,
        }
    }

    /// Returns the total byte length of this section region.
    #[must_use]
    pub const fn len(&self) -> u64 {
        self.len
    }

    /// Returns `true` if this section region is empty.
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Consumes the section reader and returns the underlying stream.
    #[must_use]
    pub fn into_inner(self) -> R {
        self.reader
    }
}

impl<R: Read + Seek> Read for NcaSectionReader<R> {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        let remaining = self.len.saturating_sub(self.pos);
        let max_read = usize::try_from(remaining).unwrap_or(usize::MAX);
        let to_read = buf.len().min(max_read);
        if to_read == 0 {
            return Ok(0);
        }
        let Some(dst) = buf.get_mut(..to_read) else {
            return Ok(0);
        };

        let abs_stream_pos = self.stream_base.checked_add(self.pos).ok_or_else(|| {
            io::Error::new(
                io::ErrorKind::InvalidInput,
                "section stream offset overflow",
            )
        })?;
        self.reader.seek(SeekFrom::Start(abs_stream_pos))?;
        let read_len = self.reader.read(dst)?;

        if let NcaSectionCrypto::AesCtr { key, iv_upper8 } = self.crypto {
            let nca_byte_offset = self.nca_data_offset.checked_add(self.pos).ok_or_else(|| {
                io::Error::new(io::ErrorKind::InvalidInput, "section CTR offset overflow")
            })?;
            if let Some(filled) = dst.get_mut(..read_len) {
                aes_128_ctr_apply(&key, iv_upper8, nca_byte_offset, filled);
            }
        }
        let delta = u64::try_from(read_len)
            .map_err(|_| io::Error::new(io::ErrorKind::InvalidInput, "read length overflow"))?;
        self.pos = self.pos.saturating_add(delta);

        Ok(read_len)
    }
}

impl<R: Seek> Seek for NcaSectionReader<R> {
    fn seek(&mut self, style: SeekFrom) -> io::Result<u64> {
        let next_pos = match style {
            SeekFrom::Start(offset) => offset,
            SeekFrom::Current(delta) => apply_signed_seek(self.pos, delta)?,
            SeekFrom::End(delta) => apply_signed_seek(self.len, delta)?,
        };
        self.pos = next_pos;
        Ok(self.pos)
    }
}

fn apply_signed_seek(base: u64, delta: i64) -> io::Result<u64> {
    if delta >= 0 {
        let mag = delta.unsigned_abs();
        base.checked_add(mag)
            .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidInput, "seek overflow"))
    } else {
        let mag = delta.unsigned_abs();
        base.checked_sub(mag).ok_or_else(|| {
            io::Error::new(io::ErrorKind::InvalidInput, "seek before start of section")
        })
    }
}

/// Streaming `NCA3` archive reader over any `Read + Seek` source.
pub struct NcaArchive<R> {
    reader: R,
    base_offset: u64,
    nca_size: u64,
    header: NcaHeaderInfo,
    section_key: [u8; 16],
}

impl<R: fmt::Debug> fmt::Debug for NcaArchive<R> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("NcaArchive")
            .field("base_offset", &self.base_offset)
            .field("nca_size", &self.nca_size)
            .field("header", &self.header)
            .field("section_key", &"<redacted>")
            .finish_non_exhaustive()
    }
}

impl<R: Read + Seek> NcaArchive<R> {
    /// Decrypts and parses only the `0xC00`-byte `NCA3` header without reading section payloads.
    pub fn parse_header_only(
        encrypted_header: &[u8; NCA_HEADER_SIZE],
        keys: &KeySet,
    ) -> Result<NcaHeaderInfo, ContainerError> {
        if let Some(header_key) = keys.header_key {
            let xts = NintendoAes128Xts::new(&header_key);
            let mut decrypted = *encrypted_header;
            xts.decrypt_sectors(0, &mut decrypted)?;
            match parse_decrypted_nca3_header(&decrypted) {
                Ok(info) => return Ok(info),
                Err(ContainerError::InvalidMagic { .. })
                    if encrypted_header.get(0x200..0x204) == Some(&NCA3_MAGIC) =>
                {
                    // Standard HOS NcaReader fallback: accept plaintext NCA3 headers when
                    // AES-XTS decryption does not yield NCA3 magic.
                    return parse_decrypted_nca3_header(encrypted_header);
                }
                Err(err) => return Err(err),
            }
        }
        if encrypted_header.get(0x200..0x204) == Some(&NCA3_MAGIC) {
            return parse_decrypted_nca3_header(encrypted_header);
        }
        Err(ContainerError::MissingKey("header_key"))
    }

    /// Opens an `NCA3` archive at `[base_offset .. base_offset + nca_size)` inside `reader`.
    ///
    /// Decrypts only the `0xC00`-byte header and resolves the section AES-CTR key
    /// (via standard key area or the supplied encrypted ticket titlekey).
    pub fn open(
        mut reader: R,
        base_offset: u64,
        nca_size: u64,
        keys: &KeySet,
        ticket_titlekey: Option<[u8; 16]>,
    ) -> Result<Self, ContainerError> {
        let min_size = u64::try_from(NCA_HEADER_SIZE).map_err(|_| ContainerError::Overflow)?;
        if nca_size < min_size {
            return Err(ContainerError::Truncated {
                needed: min_size,
                actual: nca_size,
            });
        }

        reader.seek(SeekFrom::Start(base_offset))?;
        let mut raw_header = [0u8; NCA_HEADER_SIZE];
        reader.read_exact(&mut raw_header)?;

        let header = Self::parse_header_only(&raw_header, keys)?;
        if header.fs_headers.iter().flatten().any(|fs| fs.is_sparse) {
            return Err(ContainerError::SparseContent);
        }
        for section in header.sections.iter().flatten() {
            let _ = check_range(section.offset, section.size, nca_size)?;
        }

        let needs_section_key = header
            .fs_headers
            .iter()
            .flatten()
            .any(|fs| fs.encryption_type != NcaEncryptionType::None);
        let section_key = if needs_section_key {
            resolve_section_key(&header, keys, ticket_titlekey)?
        } else {
            [0u8; 16]
        };
        Ok(Self {
            reader,
            base_offset,
            nca_size,
            header,
            section_key,
        })
    }

    /// Returns the parsed `NCA3` header metadata.
    #[must_use]
    pub const fn header(&self) -> &NcaHeaderInfo {
        &self.header
    }

    /// Reads and extracts `main.npdm` and all canonical NSO modules from the `ExeFS` section.
    pub fn read_exefs_files(&mut self) -> Result<ExefsExtracted, ContainerError> {
        self.read_exefs_files_with_limit(MAX_EXEFS_SECTION_BYTES)
    }

    /// Reads and extracts `ExeFS` files with an explicit upper bound on section bytes.
    pub fn read_exefs_files_with_limit(
        &mut self,
        max_exefs_bytes: usize,
    ) -> Result<ExefsExtracted, ContainerError> {
        for idx in 0..NCA_SECTION_COUNT {
            let (Some(section), Some(fs_hdr)) = (
                self.header.sections.get(idx).copied().flatten(),
                self.header.fs_headers.get(idx).copied().flatten(),
            ) else {
                continue;
            };
            if fs_hdr.fs_type != NcaFsType::PartitionFs {
                continue;
            }

            let data_nca_offset = section
                .offset
                .checked_add(fs_hdr.data_offset_in_section)
                .ok_or(ContainerError::Overflow)?;
            let _ = check_range(
                fs_hdr.data_offset_in_section,
                fs_hdr.data_size,
                section.size,
            )?;

            let data_len =
                usize::try_from(fs_hdr.data_size).map_err(|_| ContainerError::Overflow)?;
            if data_len > max_exefs_bytes {
                return Err(ContainerError::LimitExceeded {
                    what: "exefs section size",
                    limit: max_exefs_bytes,
                    actual: data_len,
                });
            }

            let stream_offset = self
                .base_offset
                .checked_add(data_nca_offset)
                .ok_or(ContainerError::Overflow)?;
            self.reader.seek(SeekFrom::Start(stream_offset))?;
            let mut pfs0_bytes = vec![0u8; data_len];
            self.reader.read_exact(&mut pfs0_bytes)?;

            if fs_hdr.encryption_type == NcaEncryptionType::AesCtr {
                aes_128_ctr_apply(
                    &self.section_key,
                    fs_hdr.ctr_iv_upper8,
                    data_nca_offset,
                    &mut pfs0_bytes,
                );
            }

            let view = Pfs0View::parse(&pfs0_bytes)?;
            let Some(npdm_slice) = view.file_bytes("main.npdm") else {
                // Skip non-ExeFS PartitionFs sections (such as Logo) and continue searching.
                continue;
            };

            let mut modules = Vec::new();
            for entry in view.entries() {
                if EXEFS_NSO_LOAD_ORDER.contains(&entry.name.as_str()) {
                    let bytes = view.entry_bytes(entry)?.to_vec();
                    modules.push(ExefsModuleInput {
                        name: entry.name.clone(),
                        bytes,
                    });
                }
            }

            return Ok(ExefsExtracted {
                npdm_bytes: npdm_slice.to_vec(),
                modules,
            });
        }

        // Distinguish missing ExeFS section vs PartitionFs present without main.npdm.
        let has_partition_fs = self
            .header
            .fs_headers
            .iter()
            .flatten()
            .any(|hdr| hdr.fs_type == NcaFsType::PartitionFs);
        if has_partition_fs {
            Err(ContainerError::MissingNpdm)
        } else {
            Err(ContainerError::MissingExefs)
        }
    }

    /// Reads only `main.npdm` from the `ExeFS`, without loading the modules beside it.
    ///
    /// Returns `Ok(None)` if no partition of this NCA has the file.
    pub fn read_npdm(&mut self, max_bytes: usize) -> Result<Option<Vec<u8>>, ContainerError> {
        for (section, fs_hdr) in self.header.sections.iter().zip(&self.header.fs_headers) {
            let (Some(section), Some(fs_hdr)) = (section, fs_hdr) else {
                continue;
            };
            if fs_hdr.fs_type != NcaFsType::PartitionFs {
                continue;
            }
            let crypto = match fs_hdr.encryption_type {
                NcaEncryptionType::None => NcaSectionCrypto::None,
                NcaEncryptionType::AesCtr => NcaSectionCrypto::AesCtr {
                    key: self.section_key,
                    iv_upper8: fs_hdr.ctr_iv_upper8,
                },
                // A patch section holds differences, not a readable partition.
                NcaEncryptionType::AesCtrEx => continue,
            };
            let _ = check_range(
                fs_hdr.data_offset_in_section,
                fs_hdr.data_size,
                section.size,
            )?;
            let nca_offset = section
                .offset
                .checked_add(fs_hdr.data_offset_in_section)
                .ok_or(ContainerError::Overflow)?;
            let stream_offset = self
                .base_offset
                .checked_add(nca_offset)
                .ok_or(ContainerError::Overflow)?;
            let mut partition = Pfs0Archive::open(NcaSectionReader::new(
                &mut self.reader,
                stream_offset,
                nca_offset,
                fs_hdr.data_size,
                crypto,
            ))?;
            let npdm = partition.entries().iter().find(|e| e.name == "main.npdm");
            if let Some(entry) = npdm.cloned() {
                return partition.read_entry_bounded(&entry, max_bytes).map(Some);
            }
        }
        Ok(None)
    }

    /// Locates the IVFC level-6 `RomFS` byte range and CTR parameters for lazy streaming.
    ///
    /// Returns `Ok(None)` if this NCA has no `RomFS` section.
    pub fn romfs_view(&self) -> Result<Option<NcaRomFsRegion>, ContainerError> {
        for idx in 0..NCA_SECTION_COUNT {
            let (Some(section), Some(fs_hdr)) = (
                self.header.sections.get(idx).copied().flatten(),
                self.header.fs_headers.get(idx).copied().flatten(),
            ) else {
                continue;
            };
            if fs_hdr.fs_type != NcaFsType::RomFs {
                continue;
            }

            if fs_hdr.encryption_type == NcaEncryptionType::AesCtrEx {
                let bktr = fs_hdr
                    .bktr
                    .ok_or(ContainerError::InvalidField("bktr patch info missing"))?;
                let _ = fs_hdr
                    .data_offset_in_section
                    .checked_add(fs_hdr.data_size)
                    .ok_or(ContainerError::Overflow)?;
                let _ = check_range(bktr.indirect_offset, bktr.indirect_size, section.size)?;
                let _ = check_range(bktr.aes_ctr_ex_offset, bktr.aes_ctr_ex_size, section.size)?;
            } else {
                let _ = check_range(
                    fs_hdr.data_offset_in_section,
                    fs_hdr.data_size,
                    section.size,
                )?;
            }
            let nca_offset = section
                .offset
                .checked_add(fs_hdr.data_offset_in_section)
                .ok_or(ContainerError::Overflow)?;
            let crypto = match fs_hdr.encryption_type {
                NcaEncryptionType::None => NcaSectionCrypto::None,
                NcaEncryptionType::AesCtr | NcaEncryptionType::AesCtrEx => {
                    NcaSectionCrypto::AesCtr {
                        key: self.section_key,
                        iv_upper8: fs_hdr.ctr_iv_upper8,
                    }
                }
            };

            return Ok(Some(NcaRomFsRegion {
                section_index: idx,
                nca_offset,
                size: fs_hdr.data_size,
                crypto,
                section_nca_offset: section.offset,
                section_size: section.size,
                data_offset_in_section: fs_hdr.data_offset_in_section,
                bktr: fs_hdr.bktr,
                compression: fs_hdr.compression,
            }));
        }

        Ok(None)
    }

    /// Consumes the NCA archive and returns the underlying stream.
    #[must_use]
    pub fn into_inner(self) -> R {
        self.reader
    }
}

fn resolve_section_key(
    header: &NcaHeaderInfo,
    keys: &KeySet,
    ticket_titlekey: Option<[u8; 16]>,
) -> Result<[u8; 16], ContainerError> {
    let gen_idx = usize::from(header.key_generation);
    if header.rights_id == [0u8; 16] {
        let kak = keys
            .resolve_key_area_key_application(gen_idx)
            .ok_or(ContainerError::MissingKey("key_area_key_application"))?;
        Ok(Aes128::new(&kak).decrypt_block(&header.encrypted_key_area_ctr))
    } else {
        let encrypted_tk = ticket_titlekey.ok_or(ContainerError::MissingKey("titlekey"))?;
        let titlekek = keys
            .resolve_titlekek(gen_idx)
            .ok_or(ContainerError::MissingKey("titlekek"))?;
        Ok(Aes128::new(&titlekek).decrypt_block(&encrypted_tk))
    }
}

fn parse_decrypted_nca3_header(
    decrypted: &[u8; NCA_HEADER_SIZE],
) -> Result<NcaHeaderInfo, ContainerError> {
    let magic = read_array::<4>(decrypted, 0x200)?;
    if magic != NCA3_MAGIC {
        return Err(ContainerError::InvalidMagic {
            expected: NCA3_MAGIC,
            found: magic,
        });
    }

    let content_type = NcaContentType::from_byte(decrypted[0x205])?;
    let raw_key_gen = decrypted[0x206].max(decrypted[0x220]);
    if raw_key_gen > 32 {
        return Err(ContainerError::InvalidField("nca key_generation"));
    }
    let key_generation = raw_key_gen.saturating_sub(1);

    let content_size = read_u64_le(decrypted, 0x208)?;
    let title_id = read_u64_le(decrypted, 0x210)?;
    let rights_id = read_array::<16>(decrypted, 0x230)?;
    // Encrypted key area starts at 0x300; slot 2 (AES-CTR key) is at 0x320..0x330.
    let encrypted_key_area_ctr = read_array::<16>(decrypted, 0x320)?;

    let mut sections = [None; NCA_SECTION_COUNT];
    let mut fs_headers = [None; NCA_SECTION_COUNT];

    for idx in 0..NCA_SECTION_COUNT {
        let entry_off = 0x240usize
            .checked_add(idx.checked_mul(0x10).ok_or(ContainerError::Overflow)?)
            .ok_or(ContainerError::Overflow)?;
        let start_sector = read_u32_le(decrypted, entry_off)?;
        let end_sector = read_u32_le(
            decrypted,
            entry_off.checked_add(4).ok_or(ContainerError::Overflow)?,
        )?;
        if start_sector == 0 && end_sector == 0 {
            continue;
        }
        if end_sector <= start_sector {
            return Err(ContainerError::InvalidField("nca section sector range"));
        }

        let offset = u64::from(start_sector)
            .checked_mul(NCA_MEDIA_UNIT_SIZE)
            .ok_or(ContainerError::Overflow)?;
        let size = u64::from(end_sector.wrapping_sub(start_sector))
            .checked_mul(NCA_MEDIA_UNIT_SIZE)
            .ok_or(ContainerError::Overflow)?;

        let fs_hdr_off = NCA_FS_HEADER_OFFSET
            .checked_add(
                idx.checked_mul(NCA_FS_HEADER_SIZE)
                    .ok_or(ContainerError::Overflow)?,
            )
            .ok_or(ContainerError::Overflow)?;
        let fs_hdr_slice = decrypted
            .get(fs_hdr_off..fs_hdr_off.saturating_add(NCA_FS_HEADER_SIZE))
            .ok_or(ContainerError::Overflow)?;
        let fs_hdr = parse_fs_header(fs_hdr_slice)?;

        if let Some(slot) = sections.get_mut(idx) {
            *slot = Some(NcaSectionEntry { offset, size });
        }
        if let Some(slot) = fs_headers.get_mut(idx) {
            *slot = Some(fs_hdr);
        }
    }

    Ok(NcaHeaderInfo {
        content_type,
        title_id,
        content_size,
        key_generation,
        rights_id,
        sections,
        fs_headers,
        encrypted_key_area_ctr,
    })
}

fn parse_fs_header(fs_hdr: &[u8]) -> Result<NcaFsHeaderInfo, ContainerError> {
    let version = read_u16_le(fs_hdr, 0x00)?;
    let fs_type = NcaFsType::from_byte(*fs_hdr.get(0x02).ok_or(ContainerError::Overflow)?)?;
    let hash_type = NcaHashType::from_byte(*fs_hdr.get(0x03).ok_or(ContainerError::Overflow)?)?;
    let encryption_type =
        NcaEncryptionType::from_byte(*fs_hdr.get(0x04).ok_or(ContainerError::Overflow)?)?;

    let (data_offset_in_section, data_size) = match hash_type {
        NcaHashType::HierarchicalSha256 => {
            // HierarchicalSha256Data begins at +0x08:
            //   +0x08..0x28: master_hash (32B)
            //   +0x28..0x2C: hash_block_size
            //   +0x2C..0x30: hash_layer_count (must be 2)
            //   +0x30..0x40: layer 0 (hash table region)
            //   +0x40..0x50: layer 1 (PFS0 data region)
            let layer_count = read_u32_le(fs_hdr, 0x2C)?;
            if layer_count != 2 {
                return Err(ContainerError::InvalidField("sha256 hash_layer_count"));
            }
            let data_off = read_u64_le(fs_hdr, 0x40)?;
            let data_len = read_u64_le(fs_hdr, 0x48)?;
            (data_off, data_len)
        }
        NcaHashType::HierarchicalIntegrity => {
            // IntegrityMetaInfo begins at +0x08:
            //   +0x08..0x0C: "IVFC" magic
            //   +0x0C..0x10: version
            //   +0x10..0x14: master_hash_size
            //   +0x14..0x18: max_layers (typically 7 -> level 6 at index 5)
            //   +0x18..0xA8: 6 * LevelInformation (0x18 bytes each: offset u64, size u64, block_order u32, reserved u32)
            let ivfc_magic = read_array::<4>(fs_hdr, 0x08)?;
            if ivfc_magic != IVFC_MAGIC {
                return Err(ContainerError::InvalidMagic {
                    expected: IVFC_MAGIC,
                    found: ivfc_magic,
                });
            }
            let max_layers = read_u32_le(fs_hdr, 0x14)?;
            if !(2..=MAX_IVFC_LAYERS).contains(&max_layers) {
                return Err(ContainerError::InvalidField("ivfc max_layers"));
            }
            let data_level_idx = usize::try_from(max_layers.wrapping_sub(2))
                .map_err(|_| ContainerError::Overflow)?;
            let level_off = 0x18usize
                .checked_add(
                    data_level_idx
                        .checked_mul(0x18)
                        .ok_or(ContainerError::Overflow)?,
                )
                .ok_or(ContainerError::Overflow)?;
            let data_off = read_u64_le(fs_hdr, level_off)?;
            let data_len = read_u64_le(
                fs_hdr,
                level_off.checked_add(8).ok_or(ContainerError::Overflow)?,
            )?;
            (data_off, data_len)
        }
    };

    let bktr = if encryption_type == NcaEncryptionType::AesCtrEx {
        let indirect_offset = read_u64_le(fs_hdr, 0x100)?;
        let indirect_size = read_u64_le(fs_hdr, 0x108)?;
        let indirect_header = read_array::<16>(fs_hdr, 0x110)?;
        let aes_ctr_ex_offset = read_u64_le(fs_hdr, 0x120)?;
        let aes_ctr_ex_size = read_u64_le(fs_hdr, 0x128)?;
        let aes_ctr_ex_header = read_array::<16>(fs_hdr, 0x130)?;

        // A patch that only moves data of the base stores no bytes of its own: its table of counters
        // is empty (the manual of an update, for one).
        if indirect_size == 0 {
            return Err(ContainerError::InvalidField("bktr patch info empty table"));
        }
        let indirect_end = indirect_offset
            .checked_add(indirect_size)
            .ok_or(ContainerError::Overflow)?;
        if indirect_end > aes_ctr_ex_offset {
            return Err(ContainerError::InvalidField(
                "bktr indirect table overlaps aes_ctr_ex table",
            ));
        }
        if indirect_header[0..4] != BKTR_MAGIC || aes_ctr_ex_header[0..4] != BKTR_MAGIC {
            let found = if indirect_header[0..4] == BKTR_MAGIC {
                [
                    aes_ctr_ex_header[0],
                    aes_ctr_ex_header[1],
                    aes_ctr_ex_header[2],
                    aes_ctr_ex_header[3],
                ]
            } else {
                [
                    indirect_header[0],
                    indirect_header[1],
                    indirect_header[2],
                    indirect_header[3],
                ]
            };
            return Err(ContainerError::InvalidMagic {
                expected: BKTR_MAGIC,
                found,
            });
        }
        Some(NcaBktrInfo {
            indirect_offset,
            indirect_size,
            indirect_header,
            aes_ctr_ex_offset,
            aes_ctr_ex_size,
            aes_ctr_ex_header,
        })
    } else {
        None
    };

    let upper_iv_le = read_u64_le(fs_hdr, 0x140)?;
    let ctr_iv_upper8 = upper_iv_le.to_be_bytes();
    let is_sparse = read_u16_le(fs_hdr, 0x170)? != 0;
    let table_offset = read_u64_le(fs_hdr, 0x178)?;
    let table_size = read_u64_le(fs_hdr, 0x180)?;
    let compression = if table_offset != 0 && table_size != 0 {
        Some(NcaCompressionInfo {
            table_offset,
            table_size,
            table_header: read_array::<16>(fs_hdr, 0x188)?,
        })
    } else {
        None
    };

    Ok(NcaFsHeaderInfo {
        version,
        fs_type,
        hash_type,
        encryption_type,
        data_offset_in_section,
        data_size,
        ctr_iv_upper8,
        bktr,
        is_sparse,
        compression,
    })
}

#[cfg(test)]
mod tests {
    use super::{ExefsExtracted, overlay_exefs};
    use crate::loader::ExefsModuleInput;

    #[test]
    fn overlay_exefs_replaces_base_wholly_when_update_present_and_preserves_base_when_empty() {
        let base = ExefsExtracted {
            npdm_bytes: b"BASE_NPDM".to_vec(),
            modules: vec![
                ExefsModuleInput {
                    name: String::from("rtld"),
                    bytes: b"BASE_RTLD".to_vec(),
                },
                ExefsModuleInput {
                    name: String::from("main"),
                    bytes: b"BASE_MAIN".to_vec(),
                },
                ExefsModuleInput {
                    name: String::from("subsdk0"),
                    bytes: b"STALE_BASE_SUB0".to_vec(),
                },
                ExefsModuleInput {
                    name: String::from("sdk"),
                    bytes: b"BASE_SDK".to_vec(),
                },
            ],
        };
        let update = ExefsExtracted {
            npdm_bytes: b"UPD_NPDM".to_vec(),
            modules: vec![
                ExefsModuleInput {
                    name: String::from("sdk"),
                    bytes: b"UPD_SDK".to_vec(),
                },
                ExefsModuleInput {
                    name: String::from("main"),
                    bytes: b"UPD_MAIN".to_vec(),
                },
            ],
        };
        let replaced = overlay_exefs(&base, &update);
        assert_eq!(replaced.npdm_bytes, b"UPD_NPDM");
        let names: Vec<&str> = replaced.modules.iter().map(|m| m.name.as_str()).collect();
        assert_eq!(names, vec!["main", "sdk"]);
        assert_eq!(replaced.modules[0].bytes, b"UPD_MAIN");
        assert_eq!(replaced.modules[1].bytes, b"UPD_SDK");

        let empty_upd = ExefsExtracted {
            npdm_bytes: Vec::new(),
            modules: Vec::new(),
        };
        let fallback = overlay_exefs(&base, &empty_upd);
        assert_eq!(fallback.npdm_bytes, b"BASE_NPDM");
        let fallback_names: Vec<&str> = fallback.modules.iter().map(|m| m.name.as_str()).collect();
        assert_eq!(fallback_names, vec!["rtld", "main", "subsdk0", "sdk"]);

        // Update with only npdm_bytes (no modules) or only modules (no npdm_bytes) still replaces base.
        let npdm_only = ExefsExtracted {
            npdm_bytes: b"ONLY_NPDM".to_vec(),
            modules: Vec::new(),
        };
        let rep_npdm = overlay_exefs(&base, &npdm_only);
        assert_eq!(rep_npdm.npdm_bytes, b"ONLY_NPDM");
        assert_eq!(rep_npdm.modules.len(), 0);

        let mod_only = ExefsExtracted {
            npdm_bytes: Vec::new(),
            modules: vec![ExefsModuleInput {
                name: String::from("main"),
                bytes: b"ONLY_MAIN".to_vec(),
            }],
        };
        let rep_mod = overlay_exefs(&base, &mod_only);
        assert_eq!(rep_mod.npdm_bytes.len(), 0);
        assert_eq!(rep_mod.modules.len(), 1);
    }

    #[test]
    fn parse_fs_header_aes_ctr_ex_validates_bktr_patch_info_fail_closed() {
        use super::{BKTR_MAGIC, ContainerError, IVFC_MAGIC, NcaEncryptionType, parse_fs_header};
        let mut hdr = [0u8; 0x200];
        hdr[0..2].copy_from_slice(&2u16.to_le_bytes());
        hdr[2] = 0; // RomFs
        hdr[3] = 3; // HierarchicalIntegrity
        hdr[4] = 4; // AesCtrEx
        hdr[0x08..0x0C].copy_from_slice(&IVFC_MAGIC);
        hdr[0x14..0x18].copy_from_slice(&7u32.to_le_bytes());
        // Level 6 (index 5): offset 0x200, size 0x1000
        let lvl6 = 0x18 + 5 * 0x18;
        hdr[lvl6..lvl6 + 8].copy_from_slice(&0x200u64.to_le_bytes());
        hdr[lvl6 + 8..lvl6 + 16].copy_from_slice(&0x1000u64.to_le_bytes());
        // Valid NcaPatchInfo at 0x100..0x140
        hdr[0x100..0x108].copy_from_slice(&0x2000u64.to_le_bytes());
        hdr[0x108..0x110].copy_from_slice(&0x8000u64.to_le_bytes());
        hdr[0x110..0x114].copy_from_slice(&BKTR_MAGIC);
        hdr[0x120..0x128].copy_from_slice(&0xA000u64.to_le_bytes());
        hdr[0x128..0x130].copy_from_slice(&0x8000u64.to_le_bytes());
        hdr[0x130..0x134].copy_from_slice(&BKTR_MAGIC);

        let parsed = parse_fs_header(&hdr).expect("valid bktr fs header");
        assert_eq!(parsed.encryption_type, NcaEncryptionType::AesCtrEx);
        let bktr = parsed.bktr.expect("bktr present");
        assert_eq!(bktr.indirect_offset, 0x2000);
        assert_eq!(bktr.aes_ctr_ex_offset, 0xA000);

        // Empty indirect_size fails closed.
        let mut empty_ind = hdr;
        empty_ind[0x108..0x110].copy_from_slice(&0u64.to_le_bytes());
        assert_eq!(
            parse_fs_header(&empty_ind),
            Err(ContainerError::InvalidField("bktr patch info empty table"))
        );

        // An update that stores no bytes of its own has no counters.
        let mut only_moves = hdr;
        only_moves[0x128..0x130].copy_from_slice(&0u64.to_le_bytes());
        let bktr = parse_fs_header(&only_moves).unwrap().bktr.unwrap();
        assert_eq!((bktr.indirect_size, bktr.aes_ctr_ex_size), (0x8000, 0));

        // Overlapping indirect and aes_ctr_ex tables fail closed.
        let mut overlap = hdr;
        overlap[0x120..0x128].copy_from_slice(&0x9FFF_u64.to_le_bytes());
        assert_eq!(
            parse_fs_header(&overlap),
            Err(ContainerError::InvalidField(
                "bktr indirect table overlaps aes_ctr_ex table"
            ))
        );

        // Bad magic in indirect or aes_ctr_ex header fails closed with exact observed magic.
        let mut bad_ind_magic = hdr;
        bad_ind_magic[0x110] = b'X';
        assert_eq!(
            parse_fs_header(&bad_ind_magic),
            Err(ContainerError::InvalidMagic {
                expected: BKTR_MAGIC,
                found: *b"XKTR",
            })
        );
        let mut bad_aes_magic = hdr;
        bad_aes_magic[0x130] = b'Y';
        assert_eq!(
            parse_fs_header(&bad_aes_magic),
            Err(ContainerError::InvalidMagic {
                expected: BKTR_MAGIC,
                found: *b"YKTR",
            })
        );
    }
}
