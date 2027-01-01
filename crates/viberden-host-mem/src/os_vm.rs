//! OS-agnostic virtual-memory protection, alignment/bounds validation, and runtime host page-size
//! probing (`1.3.1c`, `docs/architecture.md` §15).
//!
//! Platform FFI calls live exclusively in thin shells (`os_vm_win.rs` / `os_vm_unix.rs`) with
//! **zero** Windows VEH and **zero** Linux/Android `sigaction`.

use std::error::Error;
use std::fmt;
use std::ptr::NonNull;

use viberden_types::HostPageSize;

use crate::coherence::GuestPagePerms;

#[cfg(unix)]
#[path = "os_vm_unix.rs"]
mod platform;
#[cfg(windows)]
#[path = "os_vm_win.rs"]
mod platform;

/// Minimum fastmem virtual address-space width in bits (`4 KiB`).
pub const MIN_ADDRESS_SPACE_BITS: u32 = 12;

/// Maximum fastmem virtual address-space width in bits (`256 TiB`).
pub const MAX_ADDRESS_SPACE_BITS: u32 = 48;

/// Host virtual-memory page protection level.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum VmProtect {
    /// Neither reads nor writes are permitted.
    NoAccess,
    /// Reads are permitted; writes fault.
    ReadOnly,
    /// Both reads and writes are permitted.
    ReadWrite,
}

impl VmProtect {
    /// Returns `true` if reads are permitted under this protection.
    #[must_use]
    pub const fn is_readable(self) -> bool {
        matches!(self, Self::ReadOnly | Self::ReadWrite)
    }

    /// Returns `true` if writes are permitted under this protection.
    #[must_use]
    pub const fn is_writable(self) -> bool {
        matches!(self, Self::ReadWrite)
    }

    /// Combines two protections by returning the more restrictive one (`NoAccess` dominates
    /// `ReadOnly`, which dominates `ReadWrite`).
    #[must_use]
    pub const fn most_restrictive(self, other: Self) -> Self {
        match (self, other) {
            (Self::NoAccess, _) | (_, Self::NoAccess) => Self::NoAccess,
            (Self::ReadOnly, _) | (_, Self::ReadOnly) => Self::ReadOnly,
            (Self::ReadWrite, Self::ReadWrite) => Self::ReadWrite,
        }
    }

    /// Maps logical guest page permissions to the corresponding host virtual-memory protection.
    #[must_use]
    pub const fn from_guest_perms(perms: GuestPagePerms) -> Self {
        if !perms.read {
            Self::NoAccess
        } else if !perms.write {
            Self::ReadOnly
        } else {
            Self::ReadWrite
        }
    }
}

/// Typed errors returned by host virtual-memory probing, validation, and arena operations.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum OsVmError {
    /// `address_space_bits` is outside [`MIN_ADDRESS_SPACE_BITS`]..=[`MAX_ADDRESS_SPACE_BITS`].
    InvalidAddressSpaceBits {
        /// Rejected bit width.
        bits: u32,
    },
    /// OS reported an invalid host page size (not a power of two `>= GUEST_PAGE_SIZE`).
    InvalidPageSize {
        /// Raw byte count reported by the OS.
        reported_bytes: u64,
    },
    /// OS reported an invalid allocation granularity (not a power of two `>= host_page_size`).
    InvalidAllocationGranularity {
        /// Raw byte count reported by the OS.
        reported_bytes: u64,
        /// Validated host page size used as the lower bound.
        host_page_size: u64,
    },
    /// Operation requires a non-empty range.
    ZeroLength,
    /// Range offset, length, or alignment violated a power-of-two alignment requirement.
    MisalignedRange {
        /// Requested byte offset.
        offset: u64,
        /// Requested byte length.
        len: u64,
        /// Required power-of-two alignment in bytes.
        align: u64,
    },
    /// Computing `offset + len` overflowed `u64`.
    RangeOverflow {
        /// Requested byte offset.
        offset: u64,
        /// Requested byte length.
        len: u64,
    },
    /// `[offset, offset + len)` exceeds the arena reservation size.
    OutOfBounds {
        /// Requested byte offset.
        offset: u64,
        /// Requested byte length.
        len: u64,
        /// Total arena size in bytes.
        arena_size: u64,
    },
    /// Requested byte size does not fit in host `usize`.
    SizeExceedsAddressSpace {
        /// Requested byte size.
        size: u64,
    },
    /// Subrange contains pages that are not currently committed.
    UncommittedRange {
        /// Requested byte offset.
        offset: u64,
        /// Requested byte length.
        len: u64,
    },
    /// Checked read/write violated the current protection of a committed subrange.
    ProtectionViolation {
        /// Requested byte offset.
        offset: u64,
        /// Requested byte length.
        len: u64,
    },
    /// Internal arena protection mutex was poisoned by a panicked thread.
    LockPoisoned,
    /// Arena does not share physical DRAM backing with guest RAM (`[B6]`).
    SharedPhysicalBackingRequired,
    /// Underlying OS virtual-memory call failed.
    OsCallFailed {
        /// Static operation name.
        op: &'static str,
        /// Raw OS error code (`GetLastError` / `errno`).
        code: u32,
    },
}

impl fmt::Display for OsVmError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidAddressSpaceBits { bits } => write!(
                f,
                "invalid fastmem address_space_bits {bits} (expected {MIN_ADDRESS_SPACE_BITS}..={MAX_ADDRESS_SPACE_BITS})"
            ),
            Self::InvalidPageSize { reported_bytes } => {
                write!(f, "invalid probed host page size {reported_bytes}")
            }
            Self::InvalidAllocationGranularity {
                reported_bytes,
                host_page_size,
            } => write!(
                f,
                "invalid probed allocation granularity {reported_bytes} (host page size {host_page_size})"
            ),
            Self::ZeroLength => f.write_str("virtual-memory range length must be non-zero"),
            Self::MisalignedRange { offset, len, align } => write!(
                f,
                "misaligned virtual-memory range offset={offset:#x} len={len:#x} align={align:#x}"
            ),
            Self::RangeOverflow { offset, len } => {
                write!(
                    f,
                    "virtual-memory range overflow offset={offset:#x} len={len:#x}"
                )
            }
            Self::OutOfBounds {
                offset,
                len,
                arena_size,
            } => write!(
                f,
                "virtual-memory range offset={offset:#x} len={len:#x} exceeds arena_size={arena_size:#x}"
            ),
            Self::SizeExceedsAddressSpace { size } => {
                write!(f, "virtual-memory size {size:#x} exceeds host usize")
            }
            Self::UncommittedRange { offset, len } => write!(
                f,
                "virtual-memory range offset={offset:#x} len={len:#x} is not committed"
            ),
            Self::ProtectionViolation { offset, len } => write!(
                f,
                "virtual-memory access violation at offset={offset:#x} len={len:#x}"
            ),
            Self::LockPoisoned => f.write_str("fastmem arena protection lock poisoned"),
            Self::SharedPhysicalBackingRequired => {
                f.write_str("fastmem arena does not share physical backing with guest DRAM")
            }
            Self::OsCallFailed { op, code } => {
                write!(f, "OS virtual-memory call {op} failed with code {code}")
            }
        }
    }
}

impl Error for OsVmError {}

/// Validates `address_space_bits` in `12..=48` and returns `1 << address_space_bits`.
pub const fn validate_address_space_bits(bits: u32) -> Result<u64, OsVmError> {
    if bits < MIN_ADDRESS_SPACE_BITS || bits > MAX_ADDRESS_SPACE_BITS {
        return Err(OsVmError::InvalidAddressSpaceBits { bits });
    }
    match 1_u64.checked_shl(bits) {
        Some(size) => Ok(size),
        None => Err(OsVmError::InvalidAddressSpaceBits { bits }),
    }
}

/// Validates a raw OS-reported host page size into a [`HostPageSize`].
pub const fn validate_probed_page_size(reported_bytes: u64) -> Result<HostPageSize, OsVmError> {
    match HostPageSize::new(reported_bytes) {
        Some(size) => Ok(size),
        None => Err(OsVmError::InvalidPageSize { reported_bytes }),
    }
}

/// Validates a raw OS-reported allocation granularity (must be a power of two `>= page_size`).
pub const fn validate_allocation_granularity(
    reported_bytes: u64,
    page_size: HostPageSize,
) -> Result<u64, OsVmError> {
    if reported_bytes >= page_size.get() && reported_bytes.is_power_of_two() {
        Ok(reported_bytes)
    } else {
        Err(OsVmError::InvalidAllocationGranularity {
            reported_bytes,
            host_page_size: page_size.get(),
        })
    }
}

/// Validates a non-empty, power-of-two aligned range `[offset, offset + len)` within `capacity`,
/// returning `offset + len`.
pub const fn validate_aligned_range(
    offset: u64,
    len: u64,
    align: u64,
    capacity: u64,
) -> Result<u64, OsVmError> {
    if len == 0 {
        return Err(OsVmError::ZeroLength);
    }
    if !align.is_power_of_two() {
        return Err(OsVmError::MisalignedRange { offset, len, align });
    }
    let mask = align.saturating_sub(1);
    if (offset & mask) != 0 || (len & mask) != 0 {
        return Err(OsVmError::MisalignedRange { offset, len, align });
    }
    let Some(end) = offset.checked_add(len) else {
        return Err(OsVmError::RangeOverflow { offset, len });
    };
    if end > capacity {
        return Err(OsVmError::OutOfBounds {
            offset,
            len,
            arena_size: capacity,
        });
    }
    Ok(end)
}

/// Validates an arbitrary byte range `[offset, offset + len)` within `capacity` (allowing
/// `len == 0` when `offset <= capacity`), returning `offset + len`.
pub const fn validate_byte_range(offset: u64, len: u64, capacity: u64) -> Result<u64, OsVmError> {
    let Some(end) = offset.checked_add(len) else {
        return Err(OsVmError::RangeOverflow { offset, len });
    };
    if end > capacity {
        return Err(OsVmError::OutOfBounds {
            offset,
            len,
            arena_size: capacity,
        });
    }
    Ok(end)
}

/// Converts a `u64` byte size or offset into host `usize` without silent truncation.
pub fn to_usize(size: u64) -> Result<usize, OsVmError> {
    usize::try_from(size).map_err(|_| OsVmError::SizeExceedsAddressSpace { size })
}

/// Probes the runtime host OS page size (`GetSystemInfo` on Windows, `sysconf(_SC_PAGESIZE)` on
/// Unix) and validates it as a [`HostPageSize`].
pub fn probe_host_page_size() -> Result<HostPageSize, OsVmError> {
    let raw = platform::raw_page_size()?;
    validate_probed_page_size(raw)
}

/// Probes the runtime host OS virtual-memory allocation granularity (`dwAllocationGranularity` on
/// Windows, page size on Unix) and validates it against [`probe_host_page_size`].
pub fn probe_allocation_granularity() -> Result<u64, OsVmError> {
    let page_size = probe_host_page_size()?;
    let raw = platform::raw_allocation_granularity()?;
    validate_allocation_granularity(raw, page_size)
}

pub(crate) fn reserve_virtual_range(size: usize) -> Result<NonNull<u8>, OsVmError> {
    platform::reserve_virtual_range(size)
}

pub(crate) fn alloc_committed_zero_range(size: usize) -> Result<NonNull<u8>, OsVmError> {
    platform::alloc_committed_zero_range(size)
}

/// # Safety
/// Same invariants as `platform::commit_virtual_range`.
pub(crate) unsafe fn commit_virtual_range(
    ptr: NonNull<u8>,
    len: usize,
    protect: VmProtect,
) -> Result<(), OsVmError> {
    // SAFETY: Invariants are forwarded directly from the caller.
    unsafe { platform::commit_virtual_range(ptr, len, protect) }
}

/// # Safety
/// Same invariants as `platform::uncommit_virtual_range`.
pub(crate) unsafe fn uncommit_virtual_range(ptr: NonNull<u8>, len: usize) -> Result<(), OsVmError> {
    // SAFETY: Invariants are forwarded directly from the caller.
    unsafe { platform::uncommit_virtual_range(ptr, len) }
}

/// # Safety
/// Same invariants as `platform::protect_virtual_range`.
pub(crate) unsafe fn protect_virtual_range(
    ptr: NonNull<u8>,
    len: usize,
    protect: VmProtect,
) -> Result<(), OsVmError> {
    // SAFETY: Invariants are forwarded directly from the caller.
    unsafe { platform::protect_virtual_range(ptr, len, protect) }
}

/// # Safety
/// Same invariants as `platform::release_virtual_range`.
pub(crate) unsafe fn release_virtual_range(ptr: NonNull<u8>, size: usize) -> Result<(), OsVmError> {
    // SAFETY: Invariants are forwarded directly from the caller.
    unsafe { platform::release_virtual_range(ptr, size) }
}

/// OS-backed shared physical memory section + linear RW service mapping.
pub(crate) use platform::PlaceholderOps;
pub(crate) use platform::SharedMemorySection;
#[cfg(any(test, windows))]
pub(crate) use platform::query_os_protect;
#[cfg(windows)]
pub(crate) use platform::query_os_protect_run;
#[cfg(all(test, any(windows, target_os = "linux", target_os = "android")))]
pub(crate) use platform::resident_pages;
pub(crate) use platform::touch_pages;
