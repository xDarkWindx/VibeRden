//! Pure Horizon OS executable and metadata loaders (`NRO0`/`MOD0`, `NPDM`, `NSO0`).
//!
//! All parsers are Layer 1 pure (`#![forbid(unsafe_code)]`), fail-closed on malformed guest bytes,
//! and use checked arithmetic with zero panics or unchecked indexing.

pub mod exefs;
pub mod npdm;
pub mod nro;
#[cfg(any(test, feature = "test-fixtures"))]
pub mod nro_fixture;
pub mod nso;

use std::error::Error;
use std::fmt;

use crate::page_table::PageTableError;

pub use exefs::{
    EXEFS_NSO_LOAD_ORDER, ExefsLoadPlan, ExefsLoadResult, ExefsLoadSegment, ExefsLoadedModule,
    ExefsModuleInput, ExefsPlannedModule, load_exefs_into_page_table, plan_exefs_load,
};
pub use npdm::{AciHeader, AcidHeader, AcidLayout, NpdmHeader, NpdmMetadata, SacEntry};
pub use nro::{
    MOD0_HEADER_SIZE, Mod0Header, NRO_HEADER_SIZE, NroHeader, NroImage, NroLoadError, NroLoadPlan,
    NroLoadResult, NroLoadSegment, NroSegment, load_nro_into_page_table, plan_nro_load,
};
#[cfg(any(test, feature = "test-fixtures"))]
pub use nro_fixture::{
    MICRO_NRO_MUTEX_ITERATIONS, MICRO_NRO_NXDIAG_REPORT_BYTES, MICRO_NRO_NXDIAG_REPORT_DIR,
    MICRO_NRO_NXDIAG_REPORT_PATH, MICRO_NRO_SYSINFO_DEBUG_MSG, SyntheticNroLayout,
    SyntheticNroSpec, build_synthetic_nro, compute_synthetic_nro_layout,
    micro_nro_heap_shrink_reuse, micro_nro_libnx_initheap, micro_nro_long_block_then_exit,
    micro_nro_max_steps_block_tail, micro_nro_multithread_mutex, micro_nro_nxdiag_sd_export,
    micro_nro_sysinfo_debug,
};
pub use nso::{
    NSO_HEADER_SIZE, NsoExtent, NsoHeader, NsoImage, NsoSegmentHeader, NsoSegmentKind,
    decompress_lz4_block,
};

/// Fail-closed error returned by HOS binary/metadata loaders.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum LoaderError {
    /// Input buffer is shorter than the required header or declared payload size.
    Truncated {
        /// Minimum required byte length.
        needed: usize,
        /// Actual available byte length.
        actual: usize,
    },
    /// Header magic bytes do not match the expected 4-byte tag.
    InvalidMagic {
        /// Expected 4-byte ASCII magic.
        expected: [u8; 4],
        /// Observed 4-byte tag.
        found: [u8; 4],
    },
    /// Offset or size violates required alignment (e.g. 4 KiB page alignment).
    Misaligned {
        /// Offending value.
        value: u64,
        /// Required alignment in bytes.
        align: u64,
    },
    /// Offset + size overflowed integer bounds.
    Overflow,
    /// Declared sub-range extends beyond its enclosing container.
    OutOfBounds {
        /// Start offset.
        offset: u64,
        /// Length in bytes.
        size: u64,
        /// Enclosing container limit in bytes.
        limit: u64,
    },
    /// Two non-empty segments overlap in file or virtual memory layout.
    OverlappingSegments,
    /// Required segment (such as `.text`) is empty or invalid.
    EmptySegment,
    /// Invalid field value inside a binary header (e.g. reserved flags, invalid UTF-8, `min > max`).
    InvalidField(&'static str),
    /// Compressed segment uses an unsupported algorithm (e.g. ZBIC).
    UnsupportedCompression,
    /// LZ4 block stream is malformed (truncated token/literal/offset, invalid match distance, or overflow).
    Lz4Corrupt,
    /// ZBIC (Nintendo zstd variant) segment is malformed or decompresses to the wrong size.
    ZbicCorrupt,
    /// Decompressed LZ4 output length does not match the declared segment size.
    Lz4OutputSizeMismatch {
        /// Expected decompressed byte length.
        expected: usize,
        /// Actual decompressed byte length.
        actual: usize,
    },
    /// Physical memory allocator failed while loading an image.
    AllocationFailed,
    /// Underlying [`crate::KPageTable`] or [`crate::PublishedPageTable`] operation failed.
    PageTable(PageTableError),
}

impl From<PageTableError> for LoaderError {
    fn from(err: PageTableError) -> Self {
        Self::PageTable(err)
    }
}

impl fmt::Display for LoaderError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match *self {
            Self::Truncated { needed, actual } => {
                write!(f, "truncated binary: needed {needed} bytes, got {actual}")
            }
            Self::InvalidMagic { expected, found } => {
                write!(f, "invalid magic: expected {expected:?}, found {found:?}")
            }
            Self::Misaligned { value, align } => {
                write!(f, "value 0x{value:x} is not aligned to 0x{align:x}")
            }
            Self::Overflow => f.write_str("integer overflow in binary layout"),
            Self::OutOfBounds {
                offset,
                size,
                limit,
            } => write!(
                f,
                "range [0x{offset:x}..+0x{size:x}) exceeds limit 0x{limit:x}"
            ),
            Self::OverlappingSegments => f.write_str("binary segments overlap"),
            Self::EmptySegment => f.write_str("required binary segment is empty"),
            Self::InvalidField(msg) => write!(f, "invalid binary field: {msg}"),
            Self::UnsupportedCompression => f.write_str("unsupported compression algorithm"),
            Self::Lz4Corrupt => f.write_str("corrupt LZ4 block stream"),
            Self::ZbicCorrupt => f.write_str("corrupt ZBIC segment stream"),
            Self::Lz4OutputSizeMismatch { expected, actual } => write!(
                f,
                "LZ4 output size mismatch: expected {expected}, got {actual}"
            ),
            Self::AllocationFailed => f.write_str("physical frame allocation failed"),
            Self::PageTable(err) => write!(f, "page table error: {err}"),
        }
    }
}

impl Error for LoaderError {
    fn source(&self) -> Option<&(dyn Error + 'static)> {
        match self {
            Self::PageTable(err) => Some(err),
            _ => None,
        }
    }
}

pub(crate) fn slice_at(data: &[u8], offset: usize, len: usize) -> Result<&[u8], LoaderError> {
    let end = offset.checked_add(len).ok_or(LoaderError::Overflow)?;
    data.get(offset..end).ok_or(LoaderError::Truncated {
        needed: end,
        actual: data.len(),
    })
}

pub(crate) fn read_u32_le(data: &[u8], offset: usize) -> Result<u32, LoaderError> {
    let bytes = slice_at(data, offset, 4)?;
    let arr: [u8; 4] = bytes.try_into().map_err(|_| LoaderError::Truncated {
        needed: offset.saturating_add(4),
        actual: data.len(),
    })?;
    Ok(u32::from_le_bytes(arr))
}

pub(crate) fn read_u64_le(data: &[u8], offset: usize) -> Result<u64, LoaderError> {
    let bytes = slice_at(data, offset, 8)?;
    let arr: [u8; 8] = bytes.try_into().map_err(|_| LoaderError::Truncated {
        needed: offset.saturating_add(8),
        actual: data.len(),
    })?;
    Ok(u64::from_le_bytes(arr))
}

pub(crate) fn read_array<const N: usize>(
    data: &[u8],
    offset: usize,
) -> Result<[u8; N], LoaderError> {
    let bytes = slice_at(data, offset, N)?;
    bytes.try_into().map_err(|_| LoaderError::Truncated {
        needed: offset.saturating_add(N),
        actual: data.len(),
    })
}

pub(crate) fn check_bounds(offset: u64, size: u64, limit: u64) -> Result<u64, LoaderError> {
    let end = offset.checked_add(size).ok_or(LoaderError::Overflow)?;
    if end > limit {
        return Err(LoaderError::OutOfBounds {
            offset,
            size,
            limit,
        });
    }
    Ok(end)
}

#[cfg(test)]
mod tests {
    use std::error::Error as _;

    use super::LoaderError;
    use crate::page_table::PageTableError;

    #[test]
    fn loader_error_display_and_source_cover_all_variants() {
        let cases: &[(LoaderError, &str, bool)] = &[
            (
                LoaderError::Truncated {
                    needed: 128,
                    actual: 16,
                },
                "truncated",
                false,
            ),
            (
                LoaderError::InvalidMagic {
                    expected: *b"NRO0",
                    found: *b"BAD!",
                },
                "invalid magic",
                false,
            ),
            (
                LoaderError::Misaligned {
                    value: 0x100,
                    align: 0x1000,
                },
                "not aligned",
                false,
            ),
            (LoaderError::Overflow, "overflow", false),
            (
                LoaderError::OutOfBounds {
                    offset: 0x100,
                    size: 0x200,
                    limit: 0x180,
                },
                "exceeds limit",
                false,
            ),
            (LoaderError::OverlappingSegments, "overlap", false),
            (LoaderError::EmptySegment, "empty", false),
            (LoaderError::InvalidField("bad field"), "bad field", false),
            (
                LoaderError::UnsupportedCompression,
                "unsupported compression",
                false,
            ),
            (LoaderError::Lz4Corrupt, "corrupt LZ4", false),
            (
                LoaderError::Lz4OutputSizeMismatch {
                    expected: 64,
                    actual: 32,
                },
                "size mismatch",
                false,
            ),
            (LoaderError::AllocationFailed, "allocation failed", false),
            (
                LoaderError::PageTable(PageTableError::EmptyRange),
                "page table error",
                true,
            ),
        ];

        for &(err, needle, has_source) in cases {
            let msg = err.to_string();
            assert!(
                msg.contains(needle),
                "expected '{needle}' in Display output '{msg}'"
            );
            assert_eq!(err.source().is_some(), has_source);
        }
        assert_eq!(
            LoaderError::from(PageTableError::EmptyRange),
            LoaderError::PageTable(PageTableError::EmptyRange)
        );
    }
}
