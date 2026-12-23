//! Pure-Rust Horizon OS content container cryptography, key sets, and parsers.
//!
//! All modules are Layer 1 pure (`#![forbid(unsafe_code)]`) with zero external
//! dependencies and fail-closed validation on untrusted guest/container bytes.

pub mod bktr;
pub mod compressed;
pub mod control;
pub mod crypto;
pub mod keys;
pub mod nca;
pub mod nsp;
pub mod nup;
pub mod patch;
pub mod pfs0;
#[cfg(any(test, not(any(target_arch = "x86", target_arch = "x86_64"))))]
mod soft_aes;
pub mod xci;

use std::error::Error;
use std::fmt;
use std::io;

pub use bktr::{
    BKTR_AES_CTR_EX_ENTRY_SIZE, BKTR_INDIRECT_ENTRY_SIZE, BKTR_NODE_HEADER_SIZE, BKTR_NODE_SIZE,
    BKTR_VERSION, BktrAesCtrExEntry, BktrAesCtrExTable, BktrIndirectTable, BktrPatchedRomFsStorage,
    BktrRelocationEntry, MAX_BKTR_ENTRIES, MAX_BKTR_TABLE_BYTES, build_synthetic_bktr_aes_ctr_ex,
    build_synthetic_bktr_indirect,
};
pub use compressed::CompressedRomFsStorage;
pub use control::{PackageControl, read_package_control};
pub use crypto::{
    AES_BLOCK_SIZE, Aes128, CryptoError, NintendoAes128Xts, XTS_SECTOR_SIZE, aes_128_ctr_apply,
    sha256,
};
pub use keys::{KeyParseError, KeySet, MAX_KEY_GENERATIONS, generate_kek};
pub use nca::{
    BKTR_MAGIC, ExefsExtracted, IVFC_MAGIC, MAX_EXEFS_SECTION_BYTES, NCA_HEADER_SIZE,
    NCA_MEDIA_UNIT_SIZE, NCA3_MAGIC, NcaArchive, NcaBktrInfo, NcaCompressionInfo, NcaContentType,
    NcaEncryptionType, NcaFsHeaderInfo, NcaFsType, NcaHashType, NcaHeaderInfo, NcaRomFsRegion,
    NcaSectionCrypto, NcaSectionEntry, NcaSectionReader, overlay_exefs,
};
pub use nsp::{
    ExtractedNspProgram, ExtractedRomFs, NspProgramExtractor, TicketInfo, parse_common_ticket,
};
pub use nup::{
    MAX_NUP_DIR_DEPTH, MAX_NUP_TOC_BYTES, NUP_MAGIC, NupArchive, NupCodec, NupFileEntry,
    NupPackage, NupPackageKind, NupPackageMeta, NupProgramSelection, NupTreeFile, decompress_zstd,
    decompress_zstd_stream, is_nup_magic,
};
pub use patch::{
    IPS_EOF, IPS_MAGIC, IPS32_EOF, IPS32_MAGIC, MAX_PATCH_OUTPUT_BYTES, ParsedPatch, PatchChunk,
    PatchError, PatchFormat, apply_patch, parse_ips, parse_ips_or_ips32, parse_ips32, parse_pchtxt,
};
pub use pfs0::{
    MAX_PFS0_ENTRIES, MAX_PFS0_STRTAB_BYTES, PFS0_ENTRY_SIZE, PFS0_HEADER_SIZE, PFS0_MAGIC,
    Pfs0Archive, Pfs0Entry, Pfs0View,
};
pub use xci::{
    HFS0_ENTRY_SIZE, HFS0_HEADER_SIZE, HFS0_MAGIC, Hfs0Archive, Hfs0Entry, MAX_HFS0_ENTRIES,
    MAX_HFS0_STRTAB_BYTES, XCI_HEADER_SIZE, XCI_HFS0_HEADER_SIZE_FIELD, XCI_HFS0_OFFSET_FIELD,
    XCI_KEY_AREA_MAGIC_OFFSET, XCI_KEY_AREA_SIZE, XCI_MAGIC, XCI_MAGIC_OFFSET,
    XCI_SECURE_PARTITION, XciArchive, XciHeaderInfo, XciProgramExtractor, build_synthetic_hfs0,
    build_synthetic_xci,
};

/// Fail-closed error returned by PFS0, NCA3, ticket, and NSP container parsers.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ContainerError {
    /// Underlying `Read`/`Seek` stream failed.
    Io(io::ErrorKind),
    /// Input buffer or stream is shorter than required.
    Truncated {
        /// Minimum required byte length.
        needed: u64,
        /// Actual available byte length.
        actual: u64,
    },
    /// Header magic tag does not match the expected 4-byte ASCII signature.
    InvalidMagic {
        /// Expected 4-byte ASCII magic.
        expected: [u8; 4],
        /// Observed 4-byte magic.
        found: [u8; 4],
    },
    /// Checked integer arithmetic overflowed container bounds.
    Overflow,
    /// Declared sub-range extends beyond its enclosing container.
    OutOfBounds {
        /// Start byte offset.
        offset: u64,
        /// Declared byte size.
        size: u64,
        /// Enclosing container limit.
        limit: u64,
    },
    /// Declared metadata table size or count exceeds defensive bounds.
    LimitExceeded {
        /// Name of the bounded resource.
        what: &'static str,
        /// Maximum allowed value.
        limit: usize,
        /// Observed value.
        actual: usize,
    },
    /// Container filename or string table entry is not valid UTF-8.
    InvalidUtf8,
    /// Container header contains an invalid or unsupported field value.
    InvalidField(&'static str),
    /// NCA section uses an unsupported encryption type discriminant.
    UnsupportedEncryption(u8),
    /// NCA section uses an unsupported hash type discriminant.
    UnsupportedHashType(u8),
    /// Required decryption key is absent from the supplied [`KeySet`] or tickets.
    MissingKey(&'static str),
    /// Outer `.nsp` archive does not contain a `Program` NCA.
    MissingProgramNca,
    /// The archive has programs, but none with this index.
    MissingProgram {
        index: u8,
        /// ID of the first one that it has.
        first_id: u64,
    },
    /// `Program` NCA does not contain an `ExeFS` partition.
    MissingExefs,
    /// `ExeFS` partition does not contain `main.npdm`.
    MissingNpdm,
    /// Parts of an NCA were left out of the file because the title's update replaces them.
    SparseContent,
    /// Low-level cryptographic primitive error.
    Crypto(CryptoError),
}

impl From<io::Error> for ContainerError {
    fn from(err: io::Error) -> Self {
        Self::Io(err.kind())
    }
}

impl From<CryptoError> for ContainerError {
    fn from(err: CryptoError) -> Self {
        Self::Crypto(err)
    }
}

impl fmt::Display for ContainerError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Io(kind) => write!(f, "container I/O error: {kind:?}"),
            Self::Truncated { needed, actual } => {
                write!(
                    f,
                    "truncated container: needed {needed} bytes, got {actual}"
                )
            }
            Self::InvalidMagic { expected, found } => {
                write!(f, "invalid magic: expected {expected:?}, found {found:?}")
            }
            Self::Overflow => f.write_str("integer overflow in container layout"),
            Self::OutOfBounds {
                offset,
                size,
                limit,
            } => write!(
                f,
                "container range [0x{offset:x}..+0x{size:x}) exceeds limit 0x{limit:x}"
            ),
            Self::LimitExceeded {
                what,
                limit,
                actual,
            } => write!(f, "{what} {actual} exceeds limit {limit}"),
            Self::InvalidUtf8 => f.write_str("invalid UTF-8 string in container"),
            Self::InvalidField(field) => write!(f, "invalid container field: {field}"),
            Self::UnsupportedEncryption(ty) => {
                write!(f, "unsupported NCA encryption type {ty}")
            }
            Self::UnsupportedHashType(ty) => write!(f, "unsupported NCA hash type {ty}"),
            Self::MissingKey(name) => write!(f, "missing required key: {name}"),
            Self::MissingProgramNca => f.write_str("NSP archive contains no Program NCA"),
            Self::MissingProgram { index, first_id } => write!(
                f,
                "the archive has program 0x{first_id:016X}, but no program {index}"
            ),
            Self::MissingExefs => f.write_str("Program NCA contains no ExeFS section"),
            Self::MissingNpdm => f.write_str("ExeFS partition contains no main.npdm"),
            Self::SparseContent => f.write_str(
                "this file was published without the parts that the title's update replaces \
                 (sparse NCA); it cannot run without that update, and joining the two is not \
                 supported yet",
            ),
            Self::Crypto(err) => write!(f, "container crypto error: {err}"),
        }
    }
}

impl Error for ContainerError {
    fn source(&self) -> Option<&(dyn Error + 'static)> {
        match self {
            Self::Crypto(err) => Some(err),
            _ => None,
        }
    }
}

pub(crate) fn read_u16_le(data: &[u8], offset: usize) -> Result<u16, ContainerError> {
    let end = offset.checked_add(2).ok_or(ContainerError::Overflow)?;
    let bytes = data.get(offset..end).ok_or(ContainerError::Truncated {
        needed: u64::try_from(end).unwrap_or(u64::MAX),
        actual: u64::try_from(data.len()).unwrap_or(u64::MAX),
    })?;
    let arr: [u8; 2] = bytes.try_into().map_err(|_| ContainerError::Overflow)?;
    Ok(u16::from_le_bytes(arr))
}

pub(crate) fn read_u32_le(data: &[u8], offset: usize) -> Result<u32, ContainerError> {
    let end = offset.checked_add(4).ok_or(ContainerError::Overflow)?;
    let bytes = data.get(offset..end).ok_or(ContainerError::Truncated {
        needed: u64::try_from(end).unwrap_or(u64::MAX),
        actual: u64::try_from(data.len()).unwrap_or(u64::MAX),
    })?;
    let arr: [u8; 4] = bytes.try_into().map_err(|_| ContainerError::Overflow)?;
    Ok(u32::from_le_bytes(arr))
}

pub(crate) fn read_u64_le(data: &[u8], offset: usize) -> Result<u64, ContainerError> {
    let end = offset.checked_add(8).ok_or(ContainerError::Overflow)?;
    let bytes = data.get(offset..end).ok_or(ContainerError::Truncated {
        needed: u64::try_from(end).unwrap_or(u64::MAX),
        actual: u64::try_from(data.len()).unwrap_or(u64::MAX),
    })?;
    let arr: [u8; 8] = bytes.try_into().map_err(|_| ContainerError::Overflow)?;
    Ok(u64::from_le_bytes(arr))
}

pub(crate) fn read_array<const N: usize>(
    data: &[u8],
    offset: usize,
) -> Result<[u8; N], ContainerError> {
    let end = offset.checked_add(N).ok_or(ContainerError::Overflow)?;
    let bytes = data.get(offset..end).ok_or(ContainerError::Truncated {
        needed: u64::try_from(end).unwrap_or(u64::MAX),
        actual: u64::try_from(data.len()).unwrap_or(u64::MAX),
    })?;
    bytes.try_into().map_err(|_| ContainerError::Overflow)
}

pub(crate) fn check_range(offset: u64, size: u64, limit: u64) -> Result<u64, ContainerError> {
    let end = offset.checked_add(size).ok_or(ContainerError::Overflow)?;
    if end > limit {
        return Err(ContainerError::OutOfBounds {
            offset,
            size,
            limit,
        });
    }
    Ok(end)
}
