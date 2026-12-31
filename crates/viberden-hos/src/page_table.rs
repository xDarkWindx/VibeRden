//! Horizon OS process page table ([`KPageTable`], 39-bit A64 and 32-bit A32).
//!
//! Pure Layer 1 model (`#![forbid(unsafe_code)]`) enforcing:
//! - Fail-closed rejection of 36-bit A64 (`AddressSpaceKind::Bit64Deprecated`) and 32-bit layouts
//!   on Switch 2 (`Platform::Switch2`).
//! - Strict separation (`[B9]`) between pure alias transitions (`map_memory_alias` /
//!   `unmap_memory_alias` targeting `stack_region` with `MemoryState::Stack` and `0` zeroed bytes)
//!   and real zeroing obligations via the 3-step `PendingZero` protocol (`reserve` -> zero outside
//!   `KernelLock` -> `commit` | `abort`).
//! - Full contiguous `Free` gaps and guest-visible coalescing in `query_memory`.
//!
//! Verified against `Vibeden/src/core/hle/kernel/{k_address_space_info.cpp,k_page_table_base.cpp,
//! svc/svc_memory.cpp}`, Atmosphère Mesosphere `kern_svc_memory.cpp:93-94, 117-118`, and `libnx`
//! `nx/source/kernel/thread.c:131-132`.

use std::collections::BTreeMap;
use std::error::Error;
use std::fmt;
use std::num::NonZeroU64;

use viberden_hw_spec::{DramLayout, PlatformFacts};
use viberden_memory_model::{KernelZeroKind, MappingEpochClock};
use viberden_types::{
    ByteLen, GUEST_PAGE_MASK, GUEST_PAGE_SIZE, GuestPAddr, GuestVAddr, MappingEpoch, Platform,
};

use crate::memory_types::{
    AddressSpaceKind, MemoryAttribute, MemoryInfo, MemoryPermission, MemoryState, PageInfo,
    RegionBounds,
};
use crate::published_table::{MappingChangeBatch, VaMappingUpdate};
use crate::result::ResultCode;

pub use crate::published_table::VaTranslation;

/// Architectural virtual address width in bits for standard 64-bit Horizon processes.
pub const HOS_VA_BITS_39: u8 = 39;
/// Whether the guest may run natively here (`viberden-cpu-nce`), at addresses that are the host's
/// too. The first and the last ones then belong to the host, and the guest is told of a smaller
/// space: it reads the bounds of its regions and depends on none of them.
const SHARES_ADDRESSES_WITH_HOST: bool = cfg!(all(
    target_arch = "aarch64",
    any(target_os = "linux", target_os = "android")
));
/// Exclusive upper bound of a 39-bit Horizon user address space (`512 GiB`).
pub const HOS_VA_LIMIT_39: u64 = if SHARES_ADDRESSES_WITH_HOST {
    1_u64 << 38
} else {
    1_u64 << 39
};
/// Base of the 39-bit ASLR/code space (`128 MiB`).
pub const HOS_ASLR_START_39: u64 = if SHARES_ADDRESSES_WITH_HOST {
    1_u64 << 36
} else {
    128 * 1024 * 1024
};
/// Architectural virtual address width in bits for 32-bit Horizon processes.
pub const HOS_VA_BITS_32: u8 = 32;
/// Exclusive upper bound of a 32-bit Horizon user address space (`4 GiB`).
pub const HOS_VA_LIMIT_32: u64 = 1_u64 << 32;
/// Base of the 32-bit `MapSmall`/code space (`2 MiB`).
pub const HOS_ASLR_START_32: u64 = 2 * 1024 * 1024;
/// Exclusive upper bound of the 32-bit `MapSmall` region (`1 GiB`); start of `MapLarge`.
pub const HOS_MAP_SMALL_END_32: u64 = 1_u64 << 30;
/// Required alignment for heap resizing and sub-region placement (`2 MiB`).
pub const HOS_REGION_ALIGNMENT: u64 = 2 * 1024 * 1024;
/// Default bounded cap on tracked VM regions in a single [`KPageTable`].
///
/// UE4 Switch titles (`MallocBinned3`) issue 80,000+ scattered `svcMapPhysicalMemory` calls across
/// size-class arenas in `alias_region` (Horizon OS allocates `KMemoryBlock` slabs from
/// `system_resource_size`, holding hundreds of thousands of entries).
pub const DEFAULT_MAX_VM_REGIONS: usize = 524_288;

const GIB: u64 = 1_u64 << 30;
const MIN_HEAP_REGION_SIZE: u64 = 8 * GIB;
const MAX_HEAP_REGION_SIZE: u64 = 32 * GIB;
const MAX_ALIAS_REGION_SIZE: u64 = 128 * GIB;
const STACK_REGION_SIZE_39: u64 = 2 * GIB;
const KERNEL_MAP_REGION_SIZE_39: u64 = 64 * GIB;
const ALLOWED_ATTR_MASK: u32 = 0x18; // UNCACHED (0x08) | PERMISSION_LOCKED (0x10)
const ATTR_CHANGE_FORBIDDEN_ATTRS: u32 = 0x03; // LOCKED (0x01) | IPC_LOCKED (0x02)
const HEAP_SHRINK_FORBIDDEN_ATTRS: u32 = 0x07; // LOCKED | IPC_LOCKED | DEVICE_SHARED

const fn align_up(value: u64, align: u64) -> Option<u64> {
    let mask = align.wrapping_sub(1);
    match value.checked_add(mask) {
        Some(v) => Some(v & !mask),
        None => None,
    }
}

const fn overlaps_region(region: RegionBounds, addr: GuestVAddr, size: ByteLen) -> bool {
    if region.size.is_zero() || size.is_zero() {
        return false;
    }
    let r_start = region.start.get();
    let Some(r_end) = r_start.checked_add(region.size.get()) else {
        return true;
    };
    let start = addr.get();
    let Some(end) = start.checked_add(size.get()) else {
        return true;
    };
    start < r_end && r_start < end
}

/// Configuration for creating a 39-bit Horizon [`KPageTable`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PageTableConfig {
    /// Process address space kind decoded from NPDM (`CreateProcessFlag`).
    pub address_space_kind: AddressSpaceKind,
    /// Target console platform facts.
    pub platform: PlatformFacts,
    /// Guest DRAM layout validated against `platform.application_memory_bytes`.
    pub dram_layout: DramLayout,
    /// Process code region `[start, start + size)` within `[HOS_ASLR_START_39, HOS_VA_LIMIT_39)`.
    pub code_range: RegionBounds,
    /// Upper bound on tracked VM regions (must be `>= 1`).
    pub max_regions: usize,
    /// Optional tighter application memory pool cap (must be non-zero, 2 MiB aligned, and
    /// `<= platform.application_memory_bytes(dram_layout)`). When `None`, uses the platform limit.
    pub application_memory_cap: Option<ByteLen>,
}

/// Structured error returned by [`KPageTable`] and [`crate::PublishedPageTable`] operations.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum PageTableError {
    /// Process requested a non-39-bit address space (e.g. 36-bit deprecated or 32-bit).
    UnsupportedAddressSpace {
        /// Requested address space kind.
        kind: AddressSpaceKind,
        /// Architectural VA width in bits.
        bits: u8,
    },
    /// `(platform, layout)` pair is unsupported by [`PlatformFacts::application_memory_bytes`].
    UnsupportedDramLayout {
        /// Console platform.
        platform: Platform,
        /// Requested DRAM layout.
        layout: DramLayout,
    },
    /// `max_regions` was zero.
    InvalidMaxRegions,
    /// `application_memory_cap` was zero, not 2 MiB aligned, or exceeded `platform_limit`.
    InvalidApplicationMemoryCap {
        /// Caller-supplied cap.
        requested: ByteLen,
        /// Platform upper bound for `(platform, dram_layout)`.
        platform_limit: ByteLen,
    },
    /// `code_range` is empty, misaligned, overflowing, or outside the configured code space.
    InvalidCodeRange {
        /// Configured code start address.
        start: GuestVAddr,
        /// Configured code size.
        size: ByteLen,
    },
    /// Operation received a zero-byte length where a non-empty range is required.
    EmptyRange,
    /// Virtual or physical address is not aligned to `required_align`.
    MisalignedAddress {
        /// Offending address value.
        addr: u64,
        /// Required alignment in bytes.
        required_align: u64,
    },
    /// Byte length is not aligned to `required_align`.
    MisalignedSize {
        /// Offending byte length.
        size: ByteLen,
        /// Required alignment in bytes.
        required_align: u64,
    },
    /// Virtual range `[addr, addr + len)` overflows `u64`.
    AddressOverflow {
        /// Starting virtual address.
        addr: GuestVAddr,
        /// Requested byte length.
        len: ByteLen,
    },
    /// Physical range `[paddr, paddr + len)` overflows `u64`.
    PhysicalOverflow {
        /// Starting physical address.
        paddr: GuestPAddr,
        /// Requested byte length.
        len: ByteLen,
    },
    /// Virtual range exceeds the configured process address-space limit.
    OutOfAddressSpace {
        /// Starting virtual address.
        addr: GuestVAddr,
        /// Requested byte length.
        len: ByteLen,
    },
    /// Range falls outside the required Horizon sub-region (e.g. `dst` outside `stack_region`)
    /// or `unmap_memory_alias` physical backing does not match `src`.
    InvalidMemoryRegion {
        /// Offending virtual address.
        addr: GuestVAddr,
        /// Requested byte length.
        len: ByteLen,
    },
    /// Current mapping state/attributes/permissions disallow the requested operation.
    InvalidCurrentMemory {
        /// Starting virtual address.
        addr: GuestVAddr,
        /// Requested byte length.
        len: ByteLen,
    },
    /// Permission mask violates Horizon W^X rules.
    InvalidPermission {
        /// Rejected permission mask.
        permission: MemoryPermission,
    },
    /// Attribute `(mask, value)` violates Horizon `svcSetMemoryAttribute` rules.
    InvalidAttributeCombination {
        /// Requested attribute mask.
        mask: MemoryAttribute,
        /// Requested attribute value.
        value: MemoryAttribute,
    },
    /// Requested heap or allocation size exceeds the platform/region limit.
    OutOfMemory {
        /// Requested size.
        requested: ByteLen,
        /// Applicable upper limit.
        limit: ByteLen,
    },
    /// Requested physical memory mapping exceeds the application memory pool limit.
    LimitReached {
        /// Requested unmapped size.
        requested: ByteLen,
        /// Remaining pool limit.
        limit: ByteLen,
    },
    /// Operation would exceed `max_regions` (atomic failure, state unchanged).
    CapacityExceeded {
        /// Configured region cap.
        max_regions: usize,
    },
    /// A `PendingZero` heap growth reservation is currently in flight in `heap_region`.
    HeapOperationInFlight,
    /// `commit_*` or `abort_*` token/receipt does not match the active `PendingZero` entry.
    PendingZeroMismatch,
    /// Virtual address is unmapped or still `PendingZero` (invisible to guest).
    Unmapped {
        /// First unmapped virtual address encountered.
        addr: GuestVAddr,
    },
    /// Shared [`MappingEpochClock`] reached `u64::MAX`.
    EpochExhausted,
    /// `PublishedPageTable::apply_batch` received a batch whose epoch moved backwards or reused
    /// the current epoch for a non-empty update list.
    NonMonotonicEpoch {
        /// Currently published epoch.
        current: MappingEpoch,
        /// Rejected batch epoch.
        proposed: MappingEpoch,
    },
}

impl PageTableError {
    /// Translates this error into the exact Horizon kernel [`ResultCode`].
    #[must_use]
    pub const fn to_result_code(self) -> ResultCode {
        match self {
            Self::UnsupportedAddressSpace { .. }
            | Self::UnsupportedDramLayout { .. }
            | Self::InvalidAttributeCombination { .. } => ResultCode::KERNEL_INVALID_COMBINATION,
            Self::InvalidMaxRegions
            | Self::InvalidApplicationMemoryCap { .. }
            | Self::EmptyRange
            | Self::MisalignedSize { .. } => ResultCode::KERNEL_INVALID_SIZE,
            Self::MisalignedAddress { .. }
            | Self::AddressOverflow { .. }
            | Self::PhysicalOverflow { .. } => ResultCode::KERNEL_INVALID_ADDRESS,
            Self::OutOfAddressSpace { .. } => ResultCode::KERNEL_OUT_OF_ADDRESS_SPACE,
            Self::InvalidCodeRange { .. } | Self::InvalidMemoryRegion { .. } => {
                ResultCode::KERNEL_INVALID_MEMORY_REGION
            }
            Self::InvalidCurrentMemory { .. } | Self::Unmapped { .. } => {
                ResultCode::KERNEL_INVALID_CURRENT_MEMORY
            }
            Self::InvalidPermission { .. } => ResultCode::KERNEL_INVALID_NEW_MEMORY_PERMISSION,
            Self::OutOfMemory { .. } | Self::CapacityExceeded { .. } => {
                ResultCode::KERNEL_OUT_OF_MEMORY
            }
            Self::LimitReached { .. } => ResultCode::KERNEL_LIMIT_REACHED,
            Self::HeapOperationInFlight
            | Self::PendingZeroMismatch
            | Self::EpochExhausted
            | Self::NonMonotonicEpoch { .. } => ResultCode::KERNEL_INVALID_STATE,
        }
    }
}

impl fmt::Display for PageTableError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match *self {
            Self::UnsupportedAddressSpace { kind, bits } => {
                write!(f, "unsupported address space {kind:?} ({bits}-bit)")
            }
            Self::UnsupportedDramLayout { platform, layout } => {
                write!(
                    f,
                    "unsupported DRAM layout {layout:?} for platform {platform:?}"
                )
            }
            Self::InvalidMaxRegions => f.write_str("max_regions must be greater than zero"),
            Self::InvalidApplicationMemoryCap {
                requested,
                platform_limit,
            } => write!(
                f,
                "invalid application memory cap {requested} (must be non-zero, 2 MiB aligned, and <= {platform_limit})"
            ),
            Self::InvalidCodeRange { start, size } => {
                write!(f, "invalid code region ({start}, {size})")
            }
            Self::EmptyRange => f.write_str("range length must be non-zero"),
            Self::MisalignedAddress {
                addr,
                required_align,
            } => write!(
                f,
                "address 0x{addr:x} is not aligned to {required_align} bytes"
            ),
            Self::MisalignedSize {
                size,
                required_align,
            } => write!(f, "size {size} is not aligned to {required_align} bytes"),
            Self::AddressOverflow { addr, len } => {
                write!(f, "virtual range ({addr}, {len}) overflows 64-bit space")
            }
            Self::PhysicalOverflow { paddr, len } => {
                write!(f, "physical range ({paddr}, {len}) overflows 64-bit space")
            }
            Self::OutOfAddressSpace { addr, len } => {
                write!(
                    f,
                    "virtual range ({addr}, {len}) exceeds process address space"
                )
            }
            Self::InvalidMemoryRegion { addr, len } => {
                write!(f, "invalid memory region ({addr}, {len})")
            }
            Self::InvalidCurrentMemory { addr, len } => {
                write!(f, "invalid current memory state for ({addr}, {len})")
            }
            Self::InvalidPermission { permission } => {
                write!(f, "invalid memory permission 0x{:x}", permission.raw())
            }
            Self::InvalidAttributeCombination { mask, value } => write!(
                f,
                "invalid memory attribute combination (mask=0x{:x}, value=0x{:x})",
                mask.raw(),
                value.raw()
            ),
            Self::OutOfMemory { requested, limit } | Self::LimitReached { requested, limit } => {
                write!(f, "requested {requested} exceeds limit {limit}")
            }
            Self::CapacityExceeded { max_regions } => {
                write!(f, "page table region cap exceeded (max={max_regions})")
            }
            Self::HeapOperationInFlight => {
                f.write_str("a heap growth PendingZero reservation is already in flight")
            }
            Self::PendingZeroMismatch => {
                f.write_str("PendingZero reservation or zeroing receipt mismatch")
            }
            Self::Unmapped { addr } => write!(f, "virtual address {addr} is unmapped"),
            Self::EpochExhausted => f.write_str("mapping epoch clock exhausted"),
            Self::NonMonotonicEpoch { current, proposed } => write!(
                f,
                "non-monotonic mapping epoch: proposed {} for current {}",
                proposed.get(),
                current.get()
            ),
        }
    }
}

impl Error for PageTableError {}

/// Error returned by [`KPageTable::begin_heap_growth`], preserving any physical base address
/// returned by `alloc_paddr` if [`KPageTable::reserve_fresh_pages`] subsequently fails.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct HeapGrowthError {
    /// Underlying page-table error.
    pub error: PageTableError,
    /// Physical base address returned by `alloc_paddr` that was not mapped and must be
    /// reclaimed by the caller (`None` if `alloc_paddr` was not invoked or returned `None`).
    pub unmapped_paddr: Option<GuestPAddr>,
}

impl HeapGrowthError {
    /// Translates the underlying [`PageTableError`] into the exact Horizon [`ResultCode`].
    #[must_use]
    pub const fn to_result_code(self) -> ResultCode {
        self.error.to_result_code()
    }

    const fn pre_alloc(error: PageTableError) -> Self {
        Self {
            error,
            unmapped_paddr: None,
        }
    }
}

impl fmt::Display for HeapGrowthError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self.unmapped_paddr {
            Some(paddr) => write!(f, "{} (unmapped_paddr={paddr})", self.error),
            None => write!(f, "{}", self.error),
        }
    }
}

impl Error for HeapGrowthError {
    fn source(&self) -> Option<&(dyn Error + 'static)> {
        Some(&self.error)
    }
}

/// Live gauges and monotonic diagnostic counters for [`KPageTable`].
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Hash)]
pub struct PageTableStats {
    /// Current number of tracked VM regions (`Mapped` + `PendingZero`).
    pub region_count: usize,
    /// Peak `region_count` observed during the table's lifetime.
    pub high_water_regions: usize,
    /// Configured `max_regions` cap.
    pub max_regions: usize,
    /// Number of operations rejected due to `CapacityExceeded`.
    pub capacity_rejections: u64,
    /// Current number of active `PendingZero` reservations.
    pub pending_zero_count: usize,
    /// Current committed heap size in bytes.
    pub current_heap_size: ByteLen,
    /// Platform application memory pool limit in bytes.
    pub application_memory_limit: ByteLen,
}

/// Linear reservation token for Step 1 -> Step 3 of fresh-page mapping (`PendingZero`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct FreshMapReservation {
    /// Reserved starting guest virtual address.
    pub va: GuestVAddr,
    /// Reserved starting guest physical address.
    pub paddr: GuestPAddr,
    /// Reserved length in bytes.
    pub len: ByteLen,
    /// Target [`MemoryState`] upon commit.
    pub state: MemoryState,
    /// Target [`MemoryPermission`] upon commit.
    pub permission: MemoryPermission,
    /// Required [`KernelZeroKind`] obligation to be fulfilled outside `KernelLock`.
    pub zero_kind: KernelZeroKind,
}

/// Linear reservation token for Step 1 -> Step 3 of `svcMapPhysicalMemory`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PhysicalMemoryMapReservation {
    /// Requested virtual base address inside `alias_region`.
    pub addr: GuestVAddr,
    /// Requested virtual byte length.
    pub size: ByteLen,
    /// Allocated contiguous physical base address for all unmapped holes.
    pub paddr: GuestPAddr,
    /// Total unmapped bytes across all holes (`0` is never reserved).
    pub total_unmapped: ByteLen,
    /// Individual unmapped `(hole_va, hole_paddr, hole_len)` segments reserved as `PendingZero`.
    pub holes: Vec<(GuestVAddr, GuestPAddr, ByteLen)>,
}

/// Linear reservation token for Step 1 -> Step 3 of heap growth (`svcSetHeapSize`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct HeapGrowthReservation {
    /// Committed heap size before growth.
    pub old_size: ByteLen,
    /// Target heap size after commit.
    pub new_size: ByteLen,
    /// Underlying delta-range reservation in `heap_region`.
    pub inner: FreshMapReservation,
}

/// Proof that `[paddr, paddr + len)` was zeroed outside `KernelLock` with `kind`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct ZeroedPhysicalReceipt {
    /// Zeroed physical base address.
    pub paddr: GuestPAddr,
    /// Zeroed byte length.
    pub len: ByteLen,
    /// Zeroing classification used by `HostMemory::kernel_zero_physical_range`.
    pub kind: KernelZeroKind,
}

/// Outcome of [`KPageTable::map_memory_alias`] (`zeroed_bytes` is always `0` per `[B9]`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct MapAliasOutcome {
    /// New session [`MappingEpoch`].
    pub epoch: MappingEpoch,
    /// Bytes zeroed by this transition (always `ByteLen::ZERO`).
    pub zeroed_bytes: ByteLen,
}

/// Outcome of [`KPageTable::unmap_memory_alias`] (`zeroed_bytes` is always `0` per `[B9]`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct UnmapAliasOutcome {
    /// New session [`MappingEpoch`].
    pub epoch: MappingEpoch,
    /// Bytes zeroed by this transition (always `ByteLen::ZERO`).
    pub zeroed_bytes: ByteLen,
}

/// Outcome of [`KPageTable::commit_heap_growth`] or [`KPageTable::shrink_heap`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct HeapResizeOutcome {
    /// Base virtual address of `heap_region`.
    pub heap_base: GuestVAddr,
    /// Heap size before the operation.
    pub old_size: ByteLen,
    /// Heap size after the operation.
    pub new_size: ByteLen,
    /// Session [`MappingEpoch`] after the operation.
    pub epoch: MappingEpoch,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, viberden_state::SaveState)]
enum RegionBacking {
    Mapped,
    PendingZero { kind: KernelZeroKind },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, viberden_state::SaveState)]
struct VmRegion {
    len: u64,
    paddr: GuestPAddr,
    backing: RegionBacking,
    state: MemoryState,
    permission: MemoryPermission,
    original_permission: MemoryPermission,
    attribute: MemoryAttribute,
    ipc_count: u32,
    device_count: u32,
}

#[derive(Debug, Clone, Copy)]
struct SubRun {
    va_start: u64,
    len: u64,
    paddr: GuestPAddr,
    region: VmRegion,
}

/// Horizon OS per-process page table (`KPageTable`), supporting 39-bit A64 (`Bit64`) and
/// 32-bit A32 (`Bit32` / `Bit32WithoutAlias`) address spaces.
#[derive(Debug, Clone, viberden_state::SaveState)]
pub struct KPageTable {
    clock: MappingEpochClock,
    aslr_start: u64,
    address_limit: u64,
    code_region: RegionBounds,
    alias_region: RegionBounds,
    heap_region: RegionBounds,
    stack_region: RegionBounds,
    kernel_map_region: RegionBounds,
    application_memory_limit: ByteLen,
    current_heap_size: ByteLen,
    mapped_physical_memory_size: ByteLen,
    max_regions: usize,
    high_water_regions: usize,
    capacity_rejections: u64,
    regions: BTreeMap<u64, VmRegion>,
}

impl KPageTable {
    /// Creates a 39-bit A64 (`Bit64`) or Switch 1 32-bit A32 (`Bit32` / `Bit32WithoutAlias`) page
    /// table, rejecting 36-bit (`Bit64Deprecated`), 32-bit on Switch 2, invalid
    /// `(platform, dram_layout)`, `max_regions == 0`, and invalid `code_range` fail-closed.
    pub fn new(config: PageTableConfig, clock: MappingEpochClock) -> Result<Self, PageTableError> {
        let is_32_bit = matches!(
            config.address_space_kind,
            AddressSpaceKind::Bit32 | AddressSpaceKind::Bit32WithoutAlias
        );
        if config.address_space_kind == AddressSpaceKind::Bit64Deprecated
            || (is_32_bit && config.platform.platform == Platform::Switch2)
        {
            return Err(PageTableError::UnsupportedAddressSpace {
                kind: config.address_space_kind,
                bits: config.address_space_kind.bits(),
            });
        }
        if config.max_regions == 0 {
            return Err(PageTableError::InvalidMaxRegions);
        }
        let Some(platform_app_limit) = config.platform.application_memory_bytes(config.dram_layout)
        else {
            return Err(PageTableError::UnsupportedDramLayout {
                platform: config.platform.platform,
                layout: config.dram_layout,
            });
        };
        let application_memory_limit = match config.application_memory_cap {
            Some(cap) => {
                if cap.is_zero()
                    || !cap.get().is_multiple_of(HOS_REGION_ALIGNMENT)
                    || cap > platform_app_limit
                {
                    return Err(PageTableError::InvalidApplicationMemoryCap {
                        requested: cap,
                        platform_limit: platform_app_limit,
                    });
                }
                cap
            }
            None => platform_app_limit,
        };

        let aslr_start = if is_32_bit {
            HOS_ASLR_START_32
        } else {
            HOS_ASLR_START_39
        };
        let address_limit = if is_32_bit {
            HOS_VA_LIMIT_32
        } else {
            HOS_VA_LIMIT_39
        };
        let code_limit = if is_32_bit {
            HOS_MAP_SMALL_END_32
        } else {
            HOS_VA_LIMIT_39
        };

        let code_start = config.code_range.start.get();
        let code_size = config.code_range.size.get();
        let Some(code_end) = code_start.checked_add(code_size) else {
            return Err(PageTableError::InvalidCodeRange {
                start: config.code_range.start,
                size: config.code_range.size,
            });
        };
        if code_size == 0
            || (code_start & GUEST_PAGE_MASK) != 0
            || (code_size & GUEST_PAGE_MASK) != 0
            || code_start < aslr_start
            || code_end > code_limit
        {
            return Err(PageTableError::InvalidCodeRange {
                start: config.code_range.start,
                size: config.code_range.size,
            });
        }

        let (alias_region, heap_region, stack_region, kernel_map_region) = if is_32_bit {
            Self::build_regions_32(config.address_space_kind)
        } else {
            Self::build_regions_39(config.dram_layout, code_start, code_end)?
        };
        // Horizon OS (`k_process.cpp:225-236`): `m_max_process_memory` is bounded by the process's
        // addressable heap capacity (`heap_region.size` for `Bit32`/`Bit64`, and
        // `heap_region.size + alias_region.size` for `Bit32WithoutAlias` where `alias_region` is
        // empty). Without this bound, 32-bit titles query `InfoType::TotalMemorySize`, receive the
        // 3.285 GiB physical DRAM cap, and fail `svcSetHeapSize` against the 1–2 GiB 32-bit heap
        // region.
        let application_memory_limit = application_memory_limit.min(heap_region.size);

        Ok(Self {
            clock,
            aslr_start,
            address_limit,
            code_region: config.code_range,
            alias_region,
            heap_region,
            stack_region,
            kernel_map_region,
            application_memory_limit,
            current_heap_size: ByteLen::ZERO,
            mapped_physical_memory_size: ByteLen::ZERO,
            max_regions: config.max_regions,
            high_water_regions: 0,
            capacity_rejections: 0,
            regions: BTreeMap::new(),
        })
    }

    /// Returns the exclusive virtual address limit (`512 GiB` for A64, `4 GiB` for A32).
    #[must_use]
    pub const fn address_limit(&self) -> u64 {
        self.address_limit
    }

    /// Returns the ASLR virtual address region (`[128 MiB, 512 GiB)` for A64, `[2 MiB, 4 GiB)` for A32).
    #[must_use]
    pub const fn aslr_region(&self) -> RegionBounds {
        RegionBounds::new(
            GuestVAddr::new(self.aslr_start),
            ByteLen::new(self.address_limit.saturating_sub(self.aslr_start)),
        )
    }

    /// Returns the configured process code region.
    #[must_use]
    pub const fn code_region(&self) -> RegionBounds {
        self.code_region
    }

    /// Returns the alias sub-region.
    #[must_use]
    pub const fn alias_region(&self) -> RegionBounds {
        self.alias_region
    }

    /// Returns the heap sub-region.
    #[must_use]
    pub const fn heap_region(&self) -> RegionBounds {
        self.heap_region
    }

    /// Returns the stack sub-region (target of `svcMapMemory` / `svcUnmapMemory`).
    #[must_use]
    pub const fn stack_region(&self) -> RegionBounds {
        self.stack_region
    }

    /// Returns the kernel-map sub-region.
    #[must_use]
    pub const fn kernel_map_region(&self) -> RegionBounds {
        self.kernel_map_region
    }

    /// Finds the lowest `align`-aligned free range `[va, va + size)` completely contained inside
    /// `region` that does not overlap `self.code_region` or any mapped/pending region.
    ///
    /// Used when `stack_region` / `kernel_map_region` overlap `code_region` (e.g. 32-bit
    /// `MapSmall = [2 MiB, 1 GiB)` per `Vibeden/src/core/hle/kernel/k_page_table_base.cpp:253-264`).
    #[must_use]
    pub fn find_free_area(
        &self,
        region: RegionBounds,
        size: ByteLen,
        align: u64,
    ) -> Option<GuestVAddr> {
        if size.is_zero() || align < GUEST_PAGE_SIZE || !align.is_power_of_two() {
            return None;
        }
        let region_end = region.end()?.get().min(self.address_limit);
        let code_start = self.code_region.start.get();
        let code_end = self.code_region.end()?.get();
        let mut cursor = align_up(region.start.get(), align)?;

        let max_iters = self.regions.len().saturating_add(2);
        for _ in 0..=max_iters {
            let end = cursor.checked_add(size.get())?;
            if end > region_end {
                return None;
            }
            // Skip reserved process code range when `region` overlaps `code_region` (32-bit).
            if cursor < code_end && code_start < end {
                cursor = align_up(code_end, align)?;
                continue;
            }
            // Check any existing mapping covering `cursor` from the left.
            if let Some((&r_start, &r)) = self.regions.range(..=cursor).next_back() {
                let r_end = r_start.checked_add(r.len)?;
                if r_end > cursor {
                    cursor = align_up(r_end, align)?;
                    continue;
                }
            }
            // Check the first existing mapping starting inside `(cursor, end)`.
            if let Some((&r_start, &r)) = self.regions.range(cursor..end).next() {
                let r_end = r_start.checked_add(r.len)?;
                cursor = align_up(r_end, align)?;
                continue;
            }
            return Some(GuestVAddr::new(cursor));
        }
        None
    }

    /// Returns the currently committed heap size in bytes.
    #[must_use]
    pub const fn current_heap_size(&self) -> ByteLen {
        self.current_heap_size
    }

    /// Returns the currently mapped physical memory size in `alias_region` (`svcMapPhysicalMemory`).
    #[must_use]
    pub const fn mapped_physical_memory_size(&self) -> ByteLen {
        self.mapped_physical_memory_size
    }

    /// Returns total used application memory (`current_heap_size + mapped_physical_memory_size`).
    #[must_use]
    pub const fn used_memory_size(&self) -> ByteLen {
        ByteLen::new(
            self.current_heap_size
                .get()
                .saturating_add(self.mapped_physical_memory_size.get()),
        )
    }

    /// Returns the platform application memory pool limit in bytes.
    #[must_use]
    pub const fn application_memory_limit(&self) -> ByteLen {
        self.application_memory_limit
    }

    /// Returns the shared session [`MappingEpochClock`].
    #[must_use]
    pub const fn clock(&self) -> &MappingEpochClock {
        &self.clock
    }

    /// Returns the current monotonic [`MappingEpoch`] from the shared clock.
    #[must_use]
    pub fn epoch(&self) -> MappingEpoch {
        self.clock.current()
    }

    /// Returns a snapshot of live gauges and failure counters.
    #[must_use]
    pub fn stats(&self) -> PageTableStats {
        let pending_zero_count = self
            .regions
            .values()
            .filter(|r| matches!(r.backing, RegionBacking::PendingZero { .. }))
            .count();
        PageTableStats {
            region_count: self.regions.len(),
            high_water_regions: self.high_water_regions,
            max_regions: self.max_regions,
            capacity_rejections: self.capacity_rejections,
            pending_zero_count,
            current_heap_size: self.current_heap_size,
            application_memory_limit: self.application_memory_limit,
        }
    }

    /// Checks whether `[addr, addr + size)` is a valid target region for `state`, matching
    /// Horizon OS `KPageTableBase::CanContain` (`Vibeden k_page_table_base.cpp:508-625`).
    #[must_use]
    pub const fn can_contain(&self, addr: GuestVAddr, size: ByteLen, state: MemoryState) -> bool {
        let in_heap = overlaps_region(self.heap_region, addr, size);
        let in_alias = overlaps_region(self.alias_region, addr, size);
        let aslr_region = self.aslr_region();
        match state {
            MemoryState::Normal => self.heap_region.contains_range(addr, size),
            MemoryState::Ipc | MemoryState::NonSecureIpc | MemoryState::NonDeviceIpc => {
                self.alias_region.contains_range(addr, size)
            }
            MemoryState::Stack => self.stack_region.contains_range(addr, size),
            MemoryState::Code | MemoryState::CodeData => {
                self.code_region.contains_range(addr, size)
            }
            MemoryState::Static | MemoryState::ThreadLocal => {
                self.kernel_map_region.contains_range(addr, size)
            }
            MemoryState::Io
            | MemoryState::Shared
            | MemoryState::AliasCode
            | MemoryState::AliasCodeData
            | MemoryState::Transferred
            | MemoryState::SharedTransferred
            | MemoryState::SharedCode
            | MemoryState::GeneratedCode
            | MemoryState::CodeOut
            | MemoryState::Coverage
            | MemoryState::Insecure => {
                aslr_region.contains_range(addr, size) && !in_heap && !in_alias
            }
            _ => false,
        }
    }

    /// Queries the Horizon memory region containing `addr`, returning coalesced guest-visible
    /// [`MemoryInfo`] (even across discontinuous `paddr`), full contiguous `Free` gaps, or
    /// `Inaccessible` `[512 GiB, 2^64)` without overflow. `PendingZero` entries are invisible.
    #[must_use]
    pub fn query_memory(&self, addr: GuestVAddr) -> (MemoryInfo, PageInfo) {
        let raw = addr.get();
        if raw >= self.address_limit {
            return (
                MemoryInfo::new(
                    GuestVAddr::new(self.address_limit),
                    ByteLen::new(0_u64.wrapping_sub(self.address_limit)),
                    MemoryState::Inaccessible,
                    MemoryAttribute::NONE,
                    MemoryPermission::NONE,
                    0,
                    0,
                ),
                PageInfo { flags: 0 },
            );
        }

        if let Some((&r_start, &region)) = self.regions.range(..=raw).next_back()
            && r_start.saturating_add(region.len) > raw
            && region.backing == RegionBacking::Mapped
        {
            let mut vis_start = r_start;
            for (&prev_start, &prev) in self.regions.range(..r_start).rev() {
                if prev.backing == RegionBacking::Mapped
                    && prev_start.saturating_add(prev.len) == vis_start
                    && Self::same_visible_meta(prev, region)
                {
                    vis_start = prev_start;
                } else {
                    break;
                }
            }

            let mut vis_end = r_start.saturating_add(region.len);
            for (&next_start, &next) in self.regions.range(vis_end..) {
                if next.backing == RegionBacking::Mapped
                    && next_start == vis_end
                    && Self::same_visible_meta(next, region)
                {
                    vis_end = next_start.saturating_add(next.len);
                } else {
                    break;
                }
            }

            return (
                MemoryInfo::new(
                    GuestVAddr::new(vis_start),
                    ByteLen::new(vis_end.saturating_sub(vis_start)),
                    region.state,
                    region.attribute,
                    region.permission,
                    region.ipc_count,
                    region.device_count,
                ),
                PageInfo { flags: 0 },
            );
        }

        let gap_start = self
            .regions
            .range(..=raw)
            .rev()
            .find(|(_, r)| r.backing == RegionBacking::Mapped)
            .map_or(0, |(&s, r)| s.saturating_add(r.len));

        let gap_end = self
            .regions
            .range(raw..)
            .find(|(_, r)| r.backing == RegionBacking::Mapped)
            .map_or(self.address_limit, |(&s, _)| s);

        (
            MemoryInfo::new(
                GuestVAddr::new(gap_start),
                ByteLen::new(gap_end.saturating_sub(gap_start)),
                MemoryState::Free,
                MemoryAttribute::NONE,
                MemoryPermission::NONE,
                0,
                0,
            ),
            PageInfo { flags: 0 },
        )
    }

    /// Maps an alias of `[src, src + size)` at `[dst, dst + size)` inside `stack_region` with
    /// [`MemoryState::Stack`] (`0x0B`), locking `src` (`NONE | LOCKED`) and zeroing `0` bytes.
    ///
    /// Verified against Atmosphère Mesosphere `kern_svc_memory.cpp:93-94, 117-118` and `libnx`
    /// `nx/source/kernel/thread.c:131-132` (`can_contain(dst, size, MemoryState::Stack)`).
    pub fn map_memory_alias(
        &mut self,
        dst: GuestVAddr,
        src: GuestVAddr,
        size: ByteLen,
    ) -> Result<(MapAliasOutcome, MappingChangeBatch), PageTableError> {
        let (dst_start, dst_end) = self.validate_page_aligned_range(dst, size)?;
        let (src_start, src_end) = self.validate_page_aligned_range(src, size)?;

        if !self.can_contain(dst, size, MemoryState::Stack) {
            return Err(PageTableError::InvalidMemoryRegion {
                addr: dst,
                len: size,
            });
        }
        if !self.is_range_completely_free(dst_start, dst_end) {
            return Err(PageTableError::InvalidCurrentMemory {
                addr: dst,
                len: size,
            });
        }

        let src_runs = self.collect_mapped_runs(src_start, src_end)?;
        Self::validate_alias_source_runs(&src_runs, src, size)?;

        let extra_splits = self.boundary_split_growth(src_start, src_end);
        let projected = self
            .regions
            .len()
            .saturating_add(extra_splits)
            .saturating_add(src_runs.len());
        self.check_capacity(projected)?;

        let epoch = self.advance_epoch()?;
        self.split_boundaries(src_start, src_end);

        let mut va_updates = Vec::with_capacity(src_runs.len().saturating_mul(2));
        let mut physical_stamps = Vec::with_capacity(src_runs.len());
        let mut dst_cursor = dst_start;

        for run in &src_runs {
            if let Some(entry) = self.regions.get_mut(&run.va_start) {
                entry.original_permission = entry.permission;
                entry.permission = MemoryPermission::NONE;
                entry.attribute = entry.attribute.with(MemoryAttribute::LOCKED);
            }
            va_updates.push(VaMappingUpdate::Map {
                va_start: GuestVAddr::new(run.va_start),
                len: ByteLen::new(run.len),
                paddr: run.paddr,
                perms: MemoryPermission::NONE,
            });

            self.regions.insert(
                dst_cursor,
                VmRegion {
                    len: run.len,
                    paddr: run.paddr,
                    backing: RegionBacking::Mapped,
                    state: MemoryState::Stack,
                    permission: MemoryPermission::READ_WRITE,
                    original_permission: MemoryPermission::NONE,
                    attribute: MemoryAttribute::NONE,
                    ipc_count: 0,
                    device_count: 0,
                },
            );
            va_updates.push(VaMappingUpdate::Map {
                va_start: GuestVAddr::new(dst_cursor),
                len: ByteLen::new(run.len),
                paddr: run.paddr,
                perms: MemoryPermission::READ_WRITE,
            });
            physical_stamps.push((run.paddr, ByteLen::new(run.len)));
            dst_cursor = dst_cursor.saturating_add(run.len);
        }

        self.coalesce_range(src_start, src_end);
        self.coalesce_range(dst_start, dst_end);
        self.record_high_water();

        Ok((
            MapAliasOutcome {
                epoch,
                zeroed_bytes: ByteLen::ZERO,
            },
            MappingChangeBatch {
                new_epoch: epoch,
                va_updates,
                physical_stamps,
                released_physical: Vec::new(),
            },
        ))
    }

    /// Unmaps a `stack_region` alias `[dst, dst + size)` and restores `[src, src + size)`
    /// permissions, zeroing `0` bytes (`[B9]`).
    ///
    /// Verified against Atmosphère Mesosphere `kern_svc_memory.cpp:117-118` and `libnx`
    /// `nx/source/kernel/thread.c:131-132`.
    pub fn unmap_memory_alias(
        &mut self,
        dst: GuestVAddr,
        src: GuestVAddr,
        size: ByteLen,
    ) -> Result<(UnmapAliasOutcome, MappingChangeBatch), PageTableError> {
        let (dst_start, dst_end) = self.validate_page_aligned_range(dst, size)?;
        let (src_start, src_end) = self.validate_page_aligned_range(src, size)?;

        if !self.can_contain(dst, size, MemoryState::Stack) {
            return Err(PageTableError::InvalidMemoryRegion {
                addr: dst,
                len: size,
            });
        }

        let dst_runs = self.collect_mapped_runs(dst_start, dst_end)?;
        for run in &dst_runs {
            if run.region.state != MemoryState::Stack
                || run.region.attribute != MemoryAttribute::NONE
            {
                return Err(PageTableError::InvalidCurrentMemory {
                    addr: dst,
                    len: size,
                });
            }
        }

        let src_runs = self.collect_mapped_runs(src_start, src_end)?;
        for run in &src_runs {
            if !run.region.state.can_map_alias_source() {
                return Err(PageTableError::InvalidCurrentMemory {
                    addr: src,
                    len: size,
                });
            }
            if run.region.attribute != MemoryAttribute::LOCKED {
                return Err(PageTableError::InvalidCurrentMemory {
                    addr: src,
                    len: size,
                });
            }
            if run.region.permission != MemoryPermission::NONE {
                return Err(PageTableError::InvalidCurrentMemory {
                    addr: src,
                    len: size,
                });
            }
        }

        if !Self::physical_runs_match(&dst_runs, &src_runs) {
            return Err(PageTableError::InvalidMemoryRegion {
                addr: src,
                len: size,
            });
        }

        let projected = self
            .regions
            .len()
            .saturating_add(self.boundary_split_growth(dst_start, dst_end))
            .saturating_add(self.boundary_split_growth(src_start, src_end))
            .saturating_sub(dst_runs.len());
        self.check_capacity(projected)?;

        let epoch = self.advance_epoch()?;
        self.split_boundaries(dst_start, dst_end);
        self.split_boundaries(src_start, src_end);

        for run in &dst_runs {
            let _ = self.regions.remove(&run.va_start);
        }

        let mut va_updates = Vec::with_capacity(src_runs.len().saturating_add(1));
        let mut physical_stamps = Vec::with_capacity(src_runs.len());
        va_updates.push(VaMappingUpdate::Unmap {
            va_start: dst,
            len: size,
        });

        for run in &src_runs {
            let restored = run.region.original_permission;
            if let Some(entry) = self.regions.get_mut(&run.va_start) {
                entry.permission = restored;
                entry.original_permission = MemoryPermission::NONE;
                entry.attribute = entry.attribute.without(MemoryAttribute::LOCKED);
            }
            va_updates.push(VaMappingUpdate::Map {
                va_start: GuestVAddr::new(run.va_start),
                len: ByteLen::new(run.len),
                paddr: run.paddr,
                perms: restored,
            });
            physical_stamps.push((run.paddr, ByteLen::new(run.len)));
        }

        self.coalesce_range(src_start, src_end);
        self.record_high_water();

        Ok((
            UnmapAliasOutcome {
                epoch,
                zeroed_bytes: ByteLen::ZERO,
            },
            MappingChangeBatch {
                new_epoch: epoch,
                va_updates,
                physical_stamps,
                released_physical: Vec::new(),
            },
        ))
    }

    /// Finds a page-aligned free range `[addr, addr + size)` inside `aslr_region` eligible for
    /// [`MemoryState::AliasCode`] / [`MemoryState::AliasCodeData`] with one unmapped guard page
    /// immediately before and after the mapping (matching Horizon `ro` `EnsureGuardPages`).
    #[must_use]
    pub fn find_free_alias_code_range(&self, size: ByteLen) -> Option<GuestVAddr> {
        if size.is_zero() || (size.get() & GUEST_PAGE_MASK) != 0 {
            return None;
        }
        let aslr = self.aslr_region();
        let aslr_start = aslr.start.get();
        let aslr_end = aslr.end()?.get().min(self.address_limit);
        let mut cursor = align_up(aslr_start.checked_add(GUEST_PAGE_SIZE)?, GUEST_PAGE_SIZE)?;

        let exclusions = [
            self.code_region,
            self.heap_region,
            self.alias_region,
            self.stack_region,
        ];
        let max_iters = self
            .regions
            .len()
            .saturating_add(exclusions.len())
            .saturating_add(8);
        for _ in 0..=max_iters {
            let guard_start = cursor.checked_sub(GUEST_PAGE_SIZE)?;
            let end = cursor.checked_add(size.get())?;
            let guard_end = end.checked_add(GUEST_PAGE_SIZE)?;
            if guard_end > aslr_end {
                return None;
            }
            let mut jumped = false;
            for ex in exclusions {
                if ex.size.is_zero() {
                    continue;
                }
                let ex_start = ex.start.get();
                let ex_end = ex.end()?.get();
                if guard_start < ex_end && ex_start < guard_end {
                    cursor = align_up(ex_end.checked_add(GUEST_PAGE_SIZE)?, GUEST_PAGE_SIZE)?;
                    jumped = true;
                    break;
                }
            }
            if jumped {
                continue;
            }
            if let Some((&r_start, &r)) = self.regions.range(..=guard_start).next_back() {
                let r_end = r_start.checked_add(r.len)?;
                if r_end > guard_start {
                    cursor = align_up(r_end.checked_add(GUEST_PAGE_SIZE)?, GUEST_PAGE_SIZE)?;
                    continue;
                }
            }
            if let Some((&r_start, &r)) = self.regions.range(guard_start..guard_end).next() {
                let r_end = r_start.checked_add(r.len)?;
                cursor = align_up(r_end.checked_add(GUEST_PAGE_SIZE)?, GUEST_PAGE_SIZE)?;
                continue;
            }
            let candidate = GuestVAddr::new(cursor);
            if self.can_contain(candidate, size, MemoryState::AliasCode) {
                return Some(candidate);
            }
            cursor = cursor.checked_add(GUEST_PAGE_SIZE)?;
        }
        None
    }

    /// Maps an `ldr:ro` NRO image `[nro_src, nro_src + nro_size)` plus optional BSS
    /// `[bss_src, bss_src + bss_size)` contiguously at `dst` with Horizon `AliasCode` (`RX`/`R`)
    /// and `AliasCodeData` (`RW`) permissions while locking source pages (`NONE | LOCKED`).
    ///
    /// Reference: `Vibeden/src/core/hle/service/ro/ro_nro_utils.cpp`.
    #[expect(
        clippy::too_many_arguments,
        reason = "mirrors Horizon ro::MapNro + SetNroPerms segment extents atomically"
    )]
    #[expect(
        clippy::too_many_lines,
        clippy::similar_names,
        reason = "atomic mapping of the segments, named rx, ro and rw as Horizon does"
    )]
    pub fn map_alias_code_nro(
        &mut self,
        dst: GuestVAddr,
        nro_src: GuestVAddr,
        nro_size: ByteLen,
        bss_src: GuestVAddr,
        bss_size: ByteLen,
        rx_size: ByteLen,
        ro_size: ByteLen,
        rw_size: ByteLen,
    ) -> Result<MappingChangeBatch, PageTableError> {
        let (nro_start, nro_end) = self.validate_page_aligned_range(nro_src, nro_size)?;
        let bss_bounds = if bss_size.is_zero() {
            if (bss_src.get() & GUEST_PAGE_MASK) != 0 {
                return Err(PageTableError::MisalignedAddress {
                    addr: bss_src.get(),
                    required_align: GUEST_PAGE_SIZE,
                });
            }
            None
        } else {
            let (bs, be) = self.validate_page_aligned_range(bss_src, bss_size)?;
            if nro_start < be && bs < nro_end {
                return Err(PageTableError::InvalidCurrentMemory {
                    addr: bss_src,
                    len: bss_size,
                });
            }
            Some((bs, be))
        };

        if (rx_size.get() & GUEST_PAGE_MASK) != 0
            || (ro_size.get() & GUEST_PAGE_MASK) != 0
            || (rw_size.get() & GUEST_PAGE_MASK) != 0
        {
            return Err(PageTableError::MisalignedSize {
                size: nro_size,
                required_align: GUEST_PAGE_SIZE,
            });
        }
        let seg_sum = rx_size
            .get()
            .checked_add(ro_size.get())
            .and_then(|v| v.checked_add(rw_size.get()));
        if seg_sum != Some(nro_size.get()) {
            return Err(PageTableError::InvalidMemoryRegion {
                addr: nro_src,
                len: nro_size,
            });
        }
        let total_bytes =
            nro_size
                .get()
                .checked_add(bss_size.get())
                .ok_or(PageTableError::AddressOverflow {
                    addr: dst,
                    len: nro_size,
                })?;
        let total_size = ByteLen::new(total_bytes);
        let (dst_start, dst_end) = self.validate_page_aligned_range(dst, total_size)?;

        if !self.can_contain(dst, total_size, MemoryState::AliasCode) {
            return Err(PageTableError::InvalidMemoryRegion {
                addr: dst,
                len: total_size,
            });
        }
        let guard_start =
            dst_start
                .checked_sub(GUEST_PAGE_SIZE)
                .ok_or(PageTableError::InvalidMemoryRegion {
                    addr: dst,
                    len: total_size,
                })?;
        let guard_end = dst_end
            .checked_add(GUEST_PAGE_SIZE)
            .filter(|&e| e <= self.address_limit)
            .ok_or(PageTableError::InvalidMemoryRegion {
                addr: dst,
                len: total_size,
            })?;
        if !self.is_range_completely_free(guard_start, guard_end) {
            return Err(PageTableError::InvalidCurrentMemory {
                addr: dst,
                len: total_size,
            });
        }

        let nro_runs = self.collect_mapped_runs(nro_start, nro_end)?;
        Self::validate_alias_source_runs(&nro_runs, nro_src, nro_size)?;
        let bss_runs = if let Some((bs, be)) = bss_bounds {
            let runs = self.collect_mapped_runs(bs, be)?;
            Self::validate_alias_source_runs(&runs, bss_src, bss_size)?;
            runs
        } else {
            Vec::new()
        };

        let mut extra_splits = self.boundary_split_growth(nro_start, nro_end);
        if let Some((bs, be)) = bss_bounds {
            extra_splits = extra_splits.saturating_add(self.boundary_split_growth(bs, be));
        }
        let dst_max_runs = nro_runs
            .len()
            .saturating_add(bss_runs.len())
            .saturating_add(2);
        let projected = self
            .regions
            .len()
            .saturating_add(extra_splits)
            .saturating_add(dst_max_runs);
        self.check_capacity(projected)?;

        let epoch = self.advance_epoch()?;
        self.split_boundaries(nro_start, nro_end);
        if let Some((bs, be)) = bss_bounds {
            self.split_boundaries(bs, be);
        }

        let mut va_updates = Vec::with_capacity(
            nro_runs
                .len()
                .saturating_add(bss_runs.len())
                .saturating_mul(2)
                .saturating_add(2),
        );
        let mut physical_stamps = Vec::with_capacity(dst_max_runs);

        for run in nro_runs.iter().chain(bss_runs.iter()) {
            if let Some(entry) = self.regions.get_mut(&run.va_start) {
                entry.original_permission = entry.permission;
                entry.permission = MemoryPermission::NONE;
                entry.attribute = entry.attribute.with(MemoryAttribute::LOCKED);
            }
            va_updates.push(VaMappingUpdate::Map {
                va_start: GuestVAddr::new(run.va_start),
                len: ByteLen::new(run.len),
                paddr: run.paddr,
                perms: MemoryPermission::NONE,
            });
        }

        let rx_end = rx_size.get();
        let ro_end = rx_end.saturating_add(ro_size.get());
        let mut offset = 0_u64;
        for run in nro_runs.iter().chain(bss_runs.iter()) {
            let mut rem_off = 0_u64;
            while rem_off < run.len {
                let cur_rel = offset.saturating_add(rem_off);
                let (seg_end, state, perm) = if cur_rel < rx_end {
                    (
                        rx_end,
                        MemoryState::AliasCode,
                        MemoryPermission::READ_EXECUTE,
                    )
                } else if cur_rel < ro_end {
                    (ro_end, MemoryState::AliasCode, MemoryPermission::READ)
                } else {
                    (
                        total_bytes,
                        MemoryState::AliasCodeData,
                        MemoryPermission::READ_WRITE,
                    )
                };
                let step = run
                    .len
                    .saturating_sub(rem_off)
                    .min(seg_end.saturating_sub(cur_rel));
                let slice_va = dst_start.saturating_add(cur_rel);
                let slice_paddr = GuestPAddr::new(run.paddr.get().saturating_add(rem_off));
                self.regions.insert(
                    slice_va,
                    VmRegion {
                        len: step,
                        paddr: slice_paddr,
                        backing: RegionBacking::Mapped,
                        state,
                        permission: perm,
                        original_permission: MemoryPermission::NONE,
                        attribute: MemoryAttribute::NONE,
                        ipc_count: 0,
                        device_count: 0,
                    },
                );
                va_updates.push(VaMappingUpdate::Map {
                    va_start: GuestVAddr::new(slice_va),
                    len: ByteLen::new(step),
                    paddr: slice_paddr,
                    perms: perm,
                });
                physical_stamps.push((slice_paddr, ByteLen::new(step)));
                rem_off = rem_off.saturating_add(step);
            }
            offset = offset.saturating_add(run.len);
        }

        self.coalesce_range(nro_start, nro_end);
        if let Some((bs, be)) = bss_bounds {
            self.coalesce_range(bs, be);
        }
        self.coalesce_range(dst_start, dst_end);
        self.record_high_water();

        Ok(MappingChangeBatch {
            new_epoch: epoch,
            va_updates,
            physical_stamps,
            released_physical: Vec::new(),
        })
    }

    /// Unmaps an `ldr:ro` NRO alias `[dst, dst + nro_size + bss_size)` and restores the locked
    /// source pages `[nro_src, nro_src + nro_size)` and optional `[bss_src, bss_src + bss_size)`.
    pub fn unmap_alias_code_nro(
        &mut self,
        dst: GuestVAddr,
        nro_src: GuestVAddr,
        nro_size: ByteLen,
        bss_src: GuestVAddr,
        bss_size: ByteLen,
    ) -> Result<MappingChangeBatch, PageTableError> {
        let (nro_start, nro_end) = self.validate_page_aligned_range(nro_src, nro_size)?;
        let bss_bounds = if bss_size.is_zero() {
            None
        } else {
            Some(self.validate_page_aligned_range(bss_src, bss_size)?)
        };
        let total_bytes =
            nro_size
                .get()
                .checked_add(bss_size.get())
                .ok_or(PageTableError::AddressOverflow {
                    addr: dst,
                    len: nro_size,
                })?;
        let total_size = ByteLen::new(total_bytes);
        let (dst_start, dst_end) = self.validate_page_aligned_range(dst, total_size)?;

        if !self.can_contain(dst, total_size, MemoryState::AliasCode) {
            return Err(PageTableError::InvalidMemoryRegion {
                addr: dst,
                len: total_size,
            });
        }

        let dst_runs = self.collect_mapped_runs(dst_start, dst_end)?;
        for run in &dst_runs {
            if !matches!(
                run.region.state,
                MemoryState::AliasCode | MemoryState::AliasCodeData
            ) || run.region.attribute != MemoryAttribute::NONE
                || run.region.ipc_count != 0
                || run.region.device_count != 0
            {
                return Err(PageTableError::InvalidCurrentMemory {
                    addr: dst,
                    len: total_size,
                });
            }
        }

        let mut all_src_runs = self.collect_mapped_runs(nro_start, nro_end)?;
        if let Some((bs, be)) = bss_bounds {
            all_src_runs.extend(self.collect_mapped_runs(bs, be)?);
        }
        for run in &all_src_runs {
            if !run.region.state.can_map_alias_source()
                || run.region.attribute != MemoryAttribute::LOCKED
                || run.region.permission != MemoryPermission::NONE
            {
                return Err(PageTableError::InvalidCurrentMemory {
                    addr: nro_src,
                    len: nro_size,
                });
            }
        }
        if !Self::physical_runs_match(&dst_runs, &all_src_runs) {
            return Err(PageTableError::InvalidMemoryRegion {
                addr: nro_src,
                len: nro_size,
            });
        }

        let mut extra_splits = self
            .boundary_split_growth(dst_start, dst_end)
            .saturating_add(self.boundary_split_growth(nro_start, nro_end));
        if let Some((bs, be)) = bss_bounds {
            extra_splits = extra_splits.saturating_add(self.boundary_split_growth(bs, be));
        }
        let projected = self
            .regions
            .len()
            .saturating_add(extra_splits)
            .saturating_sub(dst_runs.len());
        self.check_capacity(projected)?;

        let epoch = self.advance_epoch()?;
        self.split_boundaries(dst_start, dst_end);
        self.split_boundaries(nro_start, nro_end);
        if let Some((bs, be)) = bss_bounds {
            self.split_boundaries(bs, be);
        }

        for run in &dst_runs {
            let _ = self.regions.remove(&run.va_start);
        }

        let mut va_updates = Vec::with_capacity(all_src_runs.len().saturating_add(1));
        let mut physical_stamps = Vec::with_capacity(all_src_runs.len());
        va_updates.push(VaMappingUpdate::Unmap {
            va_start: dst,
            len: total_size,
        });

        for run in &all_src_runs {
            let restored = run.region.original_permission;
            if let Some(entry) = self.regions.get_mut(&run.va_start) {
                entry.permission = restored;
                entry.original_permission = MemoryPermission::NONE;
                entry.attribute = entry.attribute.without(MemoryAttribute::LOCKED);
            }
            va_updates.push(VaMappingUpdate::Map {
                va_start: GuestVAddr::new(run.va_start),
                len: ByteLen::new(run.len),
                paddr: run.paddr,
                perms: restored,
            });
            physical_stamps.push((run.paddr, ByteLen::new(run.len)));
        }

        self.coalesce_range(nro_start, nro_end);
        if let Some((bs, be)) = bss_bounds {
            self.coalesce_range(bs, be);
        }
        self.record_high_water();

        Ok(MappingChangeBatch {
            new_epoch: epoch,
            va_updates,
            physical_stamps,
            released_physical: Vec::new(),
        })
    }

    /// Updates user memory permissions (`svcSetMemoryPermission`), enforcing Horizon W^X rules.
    pub fn set_memory_permission(
        &mut self,
        addr: GuestVAddr,
        size: ByteLen,
        perm: MemoryPermission,
    ) -> Result<MappingChangeBatch, PageTableError> {
        if !perm.is_valid_user_reprotect() {
            return Err(PageTableError::InvalidPermission { permission: perm });
        }
        let (start, end) = self.validate_page_aligned_range(addr, size)?;
        let runs = self.collect_mapped_runs(start, end)?;

        for run in &runs {
            if !run.region.state.can_reprotect()
                || run.region.attribute.contains(MemoryAttribute::LOCKED)
                || run
                    .region
                    .attribute
                    .contains(MemoryAttribute::PERMISSION_LOCKED)
            {
                return Err(PageTableError::InvalidCurrentMemory { addr, len: size });
            }
        }

        let projected = self
            .regions
            .len()
            .saturating_add(self.boundary_split_growth(start, end));
        self.check_capacity(projected)?;

        let epoch = self.advance_epoch()?;
        self.split_boundaries(start, end);

        let mut va_updates = Vec::with_capacity(runs.len());
        let mut physical_stamps = Vec::with_capacity(runs.len());
        for run in &runs {
            if let Some(entry) = self.regions.get_mut(&run.va_start) {
                entry.permission = perm;
            }
            va_updates.push(VaMappingUpdate::Map {
                va_start: GuestVAddr::new(run.va_start),
                len: ByteLen::new(run.len),
                paddr: run.paddr,
                perms: perm,
            });
            physical_stamps.push((run.paddr, ByteLen::new(run.len)));
        }

        self.coalesce_range(start, end);
        self.record_high_water();

        Ok(MappingChangeBatch {
            new_epoch: epoch,
            va_updates,
            physical_stamps,
            released_physical: Vec::new(),
        })
    }

    /// Updates memory attributes (`svcSetMemoryAttribute`), enforcing `(value & !mask) == 0`,
    /// allowed bits `UNCACHED | PERMISSION_LOCKED`, and one-way `PERMISSION_LOCKED`.
    pub fn set_memory_attribute(
        &mut self,
        addr: GuestVAddr,
        size: ByteLen,
        mask: MemoryAttribute,
        value: MemoryAttribute,
    ) -> Result<MappingChangeBatch, PageTableError> {
        let perm_lock = MemoryAttribute::PERMISSION_LOCKED.raw();
        if (value.raw() & !mask.raw()) != 0
            || (mask.raw() & !ALLOWED_ATTR_MASK) != 0
            || (mask.raw() & perm_lock) != (value.raw() & perm_lock)
        {
            return Err(PageTableError::InvalidAttributeCombination { mask, value });
        }

        let (start, end) = self.validate_page_aligned_range(addr, size)?;
        let runs = self.collect_mapped_runs(start, end)?;
        for run in &runs {
            if !run.region.state.can_change_attribute()
                || (run.region.attribute.raw() & ATTR_CHANGE_FORBIDDEN_ATTRS) != 0
            {
                return Err(PageTableError::InvalidCurrentMemory { addr, len: size });
            }
        }

        let projected = self
            .regions
            .len()
            .saturating_add(self.boundary_split_growth(start, end));
        self.check_capacity(projected)?;

        let epoch = self.advance_epoch()?;
        self.split_boundaries(start, end);

        let mut va_updates = Vec::with_capacity(runs.len());
        let mut physical_stamps = Vec::with_capacity(runs.len());
        for run in &runs {
            if let Some(entry) = self.regions.get_mut(&run.va_start) {
                entry.attribute = entry.attribute.without(mask).with(value);
            }
            va_updates.push(VaMappingUpdate::Map {
                va_start: GuestVAddr::new(run.va_start),
                len: ByteLen::new(run.len),
                paddr: run.paddr,
                perms: run.region.permission,
            });
            physical_stamps.push((run.paddr, ByteLen::new(run.len)));
        }

        self.coalesce_range(start, end);
        self.record_high_water();

        Ok(MappingChangeBatch {
            new_epoch: epoch,
            va_updates,
            physical_stamps,
            released_physical: Vec::new(),
        })
    }

    /// Updates the Switch 2 `GPU_ACCESSIBLE` (`0x20`) memory attribute (`svcSetGpuMemoryAttribute`,
    /// SVC `0x80`), enforcing `(value & !mask) == 0` and `((mask | value) & !0x20) == 0`.
    pub fn set_gpu_memory_attribute(
        &mut self,
        addr: GuestVAddr,
        size: ByteLen,
        mask: MemoryAttribute,
        value: MemoryAttribute,
    ) -> Result<MappingChangeBatch, PageTableError> {
        let gpu_bit = MemoryAttribute::GPU_ACCESSIBLE.raw();
        if (value.raw() & !mask.raw()) != 0 || ((mask.raw() | value.raw()) & !gpu_bit) != 0 {
            return Err(PageTableError::InvalidAttributeCombination { mask, value });
        }

        let (start, end) = self.validate_page_aligned_range(addr, size)?;
        let runs = self.collect_mapped_runs(start, end)?;
        for run in &runs {
            if !run.region.state.can_change_attribute()
                || (run.region.attribute.raw() & ATTR_CHANGE_FORBIDDEN_ATTRS) != 0
            {
                return Err(PageTableError::InvalidCurrentMemory { addr, len: size });
            }
        }

        let projected = self
            .regions
            .len()
            .saturating_add(self.boundary_split_growth(start, end));
        self.check_capacity(projected)?;

        let epoch = self.advance_epoch()?;
        self.split_boundaries(start, end);

        let mut va_updates = Vec::with_capacity(runs.len());
        let mut physical_stamps = Vec::with_capacity(runs.len());
        for run in &runs {
            if let Some(entry) = self.regions.get_mut(&run.va_start) {
                entry.attribute = entry.attribute.without(mask).with(value);
            }
            va_updates.push(VaMappingUpdate::Map {
                va_start: GuestVAddr::new(run.va_start),
                len: ByteLen::new(run.len),
                paddr: run.paddr,
                perms: run.region.permission,
            });
            physical_stamps.push((run.paddr, ByteLen::new(run.len)));
        }

        self.coalesce_range(start, end);
        self.record_high_water();

        Ok(MappingChangeBatch {
            new_epoch: epoch,
            va_updates,
            physical_stamps,
            released_physical: Vec::new(),
        })
    }

    /// Maps an existing shared-memory backing `[paddr, paddr + size)` at `[addr, addr + size)`
    /// as [`MemoryState::Shared`], advancing [`MappingEpochClock`] and returning the
    /// [`MappingChangeBatch`] to publish.
    pub fn map_shared_memory(
        &mut self,
        addr: GuestVAddr,
        paddr: GuestPAddr,
        size: ByteLen,
        permission: MemoryPermission,
    ) -> Result<MappingChangeBatch, PageTableError> {
        let (start, end) = self.validate_page_aligned_range(addr, size)?;
        if !self.can_contain(addr, size, MemoryState::Shared) {
            return Err(PageTableError::InvalidMemoryRegion { addr, len: size });
        }
        if (paddr.get() & GUEST_PAGE_MASK) != 0 {
            return Err(PageTableError::MisalignedAddress {
                addr: paddr.get(),
                required_align: GUEST_PAGE_SIZE,
            });
        }
        if paddr.checked_add(size).is_none() {
            return Err(PageTableError::PhysicalOverflow { paddr, len: size });
        }
        if !self.is_range_completely_free(start, end) {
            return Err(PageTableError::InvalidCurrentMemory { addr, len: size });
        }
        self.check_capacity(self.regions.len().saturating_add(1))?;

        let epoch = self.advance_epoch()?;
        self.regions.insert(
            start,
            VmRegion {
                len: size.get(),
                paddr,
                backing: RegionBacking::Mapped,
                state: MemoryState::Shared,
                permission,
                original_permission: MemoryPermission::NONE,
                attribute: MemoryAttribute::NONE,
                ipc_count: 0,
                device_count: 0,
            },
        );
        self.coalesce_range(start, end);
        self.record_high_water();

        Ok(MappingChangeBatch {
            new_epoch: epoch,
            va_updates: vec![VaMappingUpdate::Map {
                va_start: addr,
                len: size,
                paddr,
                perms: permission,
            }],
            physical_stamps: vec![(paddr, size)],
            released_physical: Vec::new(),
        })
    }

    /// Unmaps a previously mapped [`MemoryState::Shared`] range `[addr, addr + size)` whose
    /// physical backing matches `[paddr, paddr + size)`, transitioning it back to
    /// [`MemoryState::Free`], advancing [`MappingEpochClock`], and returning the
    /// [`MappingChangeBatch`] to publish.
    pub fn unmap_shared_memory(
        &mut self,
        addr: GuestVAddr,
        paddr: GuestPAddr,
        size: ByteLen,
    ) -> Result<MappingChangeBatch, PageTableError> {
        let (start, end) = self.validate_page_aligned_range(addr, size)?;
        if (paddr.get() & GUEST_PAGE_MASK) != 0 {
            return Err(PageTableError::MisalignedAddress {
                addr: paddr.get(),
                required_align: GUEST_PAGE_SIZE,
            });
        }
        if paddr.checked_add(size).is_none() {
            return Err(PageTableError::PhysicalOverflow { paddr, len: size });
        }

        let runs = self.collect_mapped_runs(start, end)?;
        for run in &runs {
            let expected_paddr = paddr
                .get()
                .saturating_add(run.va_start.saturating_sub(start));
            if run.region.state != MemoryState::Shared
                || run.region.attribute != MemoryAttribute::NONE
                || run.paddr.get() != expected_paddr
            {
                return Err(PageTableError::InvalidCurrentMemory { addr, len: size });
            }
        }

        let projected = self
            .regions
            .len()
            .saturating_add(self.boundary_split_growth(start, end))
            .saturating_sub(runs.len());
        self.check_capacity(projected)?;

        let epoch = self.advance_epoch()?;
        self.split_boundaries(start, end);
        let mut physical_stamps = Vec::with_capacity(runs.len());
        for run in &runs {
            let _ = self.regions.remove(&run.va_start);
            physical_stamps.push((run.paddr, ByteLen::new(run.len)));
        }

        Ok(MappingChangeBatch {
            new_epoch: epoch,
            va_updates: vec![VaMappingUpdate::Unmap {
                va_start: addr,
                len: size,
            }],
            physical_stamps,
            released_physical: Vec::new(),
        })
    }

    /// Step 1 of the 3-step `PendingZero` protocol: reserves `[va, va + len)` as `PendingZero`
    /// (blocking overlapping reservations while staying invisible to `PublishedPageTable`,
    /// `translate_va`, and `query_memory`).
    pub fn reserve_fresh_pages(
        &mut self,
        va: GuestVAddr,
        paddr: GuestPAddr,
        len: ByteLen,
        state: MemoryState,
        permission: MemoryPermission,
        zero_kind: KernelZeroKind,
    ) -> Result<FreshMapReservation, PageTableError> {
        let (start, end) = self.validate_page_aligned_range(va, len)?;
        if (paddr.get() & GUEST_PAGE_MASK) != 0 {
            return Err(PageTableError::MisalignedAddress {
                addr: paddr.get(),
                required_align: GUEST_PAGE_SIZE,
            });
        }
        if paddr.checked_add(len).is_none() {
            return Err(PageTableError::PhysicalOverflow { paddr, len });
        }
        if matches!(state, MemoryState::Free | MemoryState::Inaccessible) {
            return Err(PageTableError::InvalidCurrentMemory { addr: va, len });
        }
        if !self.is_range_completely_free(start, end) {
            return Err(PageTableError::InvalidCurrentMemory { addr: va, len });
        }
        self.check_capacity(self.regions.len().saturating_add(1))?;

        self.regions.insert(
            start,
            VmRegion {
                len: len.get(),
                paddr,
                backing: RegionBacking::PendingZero { kind: zero_kind },
                state,
                permission,
                original_permission: MemoryPermission::NONE,
                attribute: MemoryAttribute::NONE,
                ipc_count: 0,
                device_count: 0,
            },
        );
        self.record_high_water();

        Ok(FreshMapReservation {
            va,
            paddr,
            len,
            state,
            permission,
            zero_kind,
        })
    }

    /// Step 3 (success) of the 3-step `PendingZero` protocol: validates `receipt` and promotes
    /// the reserved `PendingZero` entry to live `Mapped`, returning `Err((reservation, err))` on
    /// mismatch so the caller can call [`Self::abort_fresh_pages`] without leaking `PendingZero`.
    pub fn commit_fresh_pages(
        &mut self,
        reservation: FreshMapReservation,
        receipt: ZeroedPhysicalReceipt,
    ) -> Result<MappingChangeBatch, (FreshMapReservation, PageTableError)> {
        if receipt.paddr != reservation.paddr
            || receipt.len != reservation.len
            || receipt.kind != reservation.zero_kind
            || !self.matches_pending_zero(&reservation)
        {
            return Err((reservation, PageTableError::PendingZeroMismatch));
        }

        let epoch = match self.advance_epoch() {
            Ok(ep) => ep,
            Err(err) => return Err((reservation, err)),
        };

        let start = reservation.va.get();
        let end = start.saturating_add(reservation.len.get());
        if let Some(entry) = self.regions.get_mut(&start) {
            entry.backing = RegionBacking::Mapped;
        }
        self.coalesce_range(start, end);

        Ok(MappingChangeBatch {
            new_epoch: epoch,
            va_updates: vec![VaMappingUpdate::Map {
                va_start: reservation.va,
                len: reservation.len,
                paddr: reservation.paddr,
                perms: reservation.permission,
            }],
            physical_stamps: vec![(reservation.paddr, reservation.len)],
            released_physical: Vec::new(),
        })
    }

    /// Step 3 (failure) of the 3-step `PendingZero` protocol: removes the `PendingZero` entry and
    /// advances [`MappingEpochClock`] so no stale cached translation can survive the window.
    pub fn abort_fresh_pages(
        &mut self,
        reservation: FreshMapReservation,
    ) -> Result<MappingEpoch, PageTableError> {
        if !self.matches_pending_zero(&reservation) {
            return Err(PageTableError::PendingZeroMismatch);
        }
        let epoch = self.advance_epoch()?;
        let _ = self.regions.remove(&reservation.va.get());
        Ok(epoch)
    }

    /// Step 1 of heap growth (`svcSetHeapSize`): reserves the delta `[heap_base + old, heap_base + new)`
    /// as `PendingZero { kind: HeapGrowthZero }` without yet updating `current_heap_size`.
    ///
    /// Pre-allocation failures return `HeapGrowthError { error, unmapped_paddr: None }`. If
    /// `alloc_paddr(delta)` succeeds with a `GuestPAddr` that is subsequently rejected by
    /// [`Self::reserve_fresh_pages`] (e.g., misaligned or overflowing), the error carries
    /// `unmapped_paddr: Some(paddr)` so the caller can reclaim the physical frames without leaking.
    pub fn begin_heap_growth(
        &mut self,
        new_size: ByteLen,
        alloc_paddr: impl FnOnce(ByteLen) -> Option<GuestPAddr>,
    ) -> Result<HeapGrowthReservation, HeapGrowthError> {
        if self.has_pending_zero_in_heap() {
            return Err(HeapGrowthError::pre_alloc(
                PageTableError::HeapOperationInFlight,
            ));
        }
        if !new_size.get().is_multiple_of(HOS_REGION_ALIGNMENT) {
            return Err(HeapGrowthError::pre_alloc(PageTableError::MisalignedSize {
                size: new_size,
                required_align: HOS_REGION_ALIGNMENT,
            }));
        }
        if new_size <= self.current_heap_size {
            return Err(HeapGrowthError::pre_alloc(PageTableError::EmptyRange));
        }
        let available_pool = ByteLen::new(
            self.application_memory_limit
                .get()
                .saturating_sub(self.mapped_physical_memory_size.get()),
        );
        let effective_limit = self.heap_region.size.min(available_pool);
        if new_size > effective_limit {
            return Err(HeapGrowthError::pre_alloc(PageTableError::OutOfMemory {
                requested: new_size,
                limit: effective_limit,
            }));
        }

        let Some(delta) = new_size.checked_sub(self.current_heap_size) else {
            return Err(HeapGrowthError::pre_alloc(PageTableError::EmptyRange));
        };
        let Some(va) = self.heap_region.start.checked_add(self.current_heap_size) else {
            return Err(HeapGrowthError::pre_alloc(
                PageTableError::AddressOverflow {
                    addr: self.heap_region.start,
                    len: self.current_heap_size,
                },
            ));
        };
        let (start, end) = self
            .validate_page_aligned_range(va, delta)
            .map_err(HeapGrowthError::pre_alloc)?;
        if !self.is_range_completely_free(start, end) {
            return Err(HeapGrowthError::pre_alloc(
                PageTableError::InvalidCurrentMemory {
                    addr: va,
                    len: delta,
                },
            ));
        }
        self.check_capacity(self.regions.len().saturating_add(1))
            .map_err(HeapGrowthError::pre_alloc)?;

        let Some(paddr) = alloc_paddr(delta) else {
            return Err(HeapGrowthError::pre_alloc(PageTableError::OutOfMemory {
                requested: delta,
                limit: effective_limit,
            }));
        };

        let inner = self
            .reserve_fresh_pages(
                va,
                paddr,
                delta,
                MemoryState::Normal,
                MemoryPermission::READ_WRITE,
                KernelZeroKind::HeapGrowthZero,
            )
            .map_err(|error| HeapGrowthError {
                error,
                unmapped_paddr: Some(paddr),
            })?;
        Ok(HeapGrowthReservation {
            old_size: self.current_heap_size,
            new_size,
            inner,
        })
    }

    /// Step 3 (success) of heap growth: validates `current_heap_size == reservation.old_size` and
    /// `receipt`, commits the delta range, and updates `current_heap_size`.
    pub fn commit_heap_growth(
        &mut self,
        reservation: HeapGrowthReservation,
        receipt: ZeroedPhysicalReceipt,
    ) -> Result<(HeapResizeOutcome, MappingChangeBatch), (HeapGrowthReservation, PageTableError)>
    {
        if self.current_heap_size != reservation.old_size {
            return Err((reservation, PageTableError::PendingZeroMismatch));
        }
        let batch = match self.commit_fresh_pages(reservation.inner, receipt) {
            Ok(b) => b,
            Err((inner, err)) => {
                return Err((
                    HeapGrowthReservation {
                        old_size: reservation.old_size,
                        new_size: reservation.new_size,
                        inner,
                    },
                    err,
                ));
            }
        };
        self.current_heap_size = reservation.new_size;
        Ok((
            HeapResizeOutcome {
                heap_base: self.heap_region.start,
                old_size: reservation.old_size,
                new_size: reservation.new_size,
                epoch: batch.new_epoch,
            },
            batch,
        ))
    }

    /// Step 3 (failure) of heap growth: removes the `PendingZero` delta, advances
    /// [`MappingEpochClock`], and preserves `current_heap_size`.
    pub fn abort_heap_growth(
        &mut self,
        reservation: HeapGrowthReservation,
    ) -> Result<MappingEpoch, PageTableError> {
        if self.current_heap_size != reservation.old_size {
            return Err(PageTableError::PendingZeroMismatch);
        }
        self.abort_fresh_pages(reservation.inner)
    }

    /// Shrinks (or keeps equal) the heap without zeroing preserved pages.
    ///
    /// Rejects with [`PageTableError::HeapOperationInFlight`] while any `PendingZero` reservation
    /// is active inside `heap_region`.
    pub fn shrink_heap(
        &mut self,
        new_size: ByteLen,
    ) -> Result<(HeapResizeOutcome, Option<MappingChangeBatch>), PageTableError> {
        if self.has_pending_zero_in_heap() {
            return Err(PageTableError::HeapOperationInFlight);
        }
        if !new_size.get().is_multiple_of(HOS_REGION_ALIGNMENT) {
            return Err(PageTableError::MisalignedSize {
                size: new_size,
                required_align: HOS_REGION_ALIGNMENT,
            });
        }
        if new_size > self.current_heap_size {
            return Err(PageTableError::OutOfMemory {
                requested: new_size,
                limit: self.current_heap_size,
            });
        }

        let old_size = self.current_heap_size;
        if new_size == old_size {
            return Ok((
                HeapResizeOutcome {
                    heap_base: self.heap_region.start,
                    old_size,
                    new_size,
                    epoch: self.epoch(),
                },
                None,
            ));
        }

        let Some(tail_len) = old_size.checked_sub(new_size) else {
            return Err(PageTableError::EmptyRange);
        };
        let Some(tail_va) = self.heap_region.start.checked_add(new_size) else {
            return Err(PageTableError::AddressOverflow {
                addr: self.heap_region.start,
                len: new_size,
            });
        };
        let (tail_start, tail_end) = self.validate_page_aligned_range(tail_va, tail_len)?;
        let runs = self.collect_mapped_runs(tail_start, tail_end)?;
        for run in &runs {
            if run.region.state != MemoryState::Normal
                || (run.region.attribute.raw() & HEAP_SHRINK_FORBIDDEN_ATTRS) != 0
            {
                return Err(PageTableError::InvalidCurrentMemory {
                    addr: tail_va,
                    len: tail_len,
                });
            }
        }

        let projected = self
            .regions
            .len()
            .saturating_add(self.boundary_split_growth(tail_start, tail_end))
            .saturating_sub(runs.len());
        self.check_capacity(projected)?;

        let epoch = self.advance_epoch()?;
        self.split_boundaries(tail_start, tail_end);
        let mut physical_stamps = Vec::with_capacity(runs.len());
        let mut released_physical = Vec::with_capacity(runs.len());
        for run in &runs {
            let _ = self.regions.remove(&run.va_start);
            let range = (run.paddr, ByteLen::new(run.len));
            physical_stamps.push(range);
            released_physical.push(range);
        }
        self.current_heap_size = new_size;

        Ok((
            HeapResizeOutcome {
                heap_base: self.heap_region.start,
                old_size,
                new_size,
                epoch,
            },
            Some(MappingChangeBatch {
                new_epoch: epoch,
                va_updates: vec![VaMappingUpdate::Unmap {
                    va_start: tail_va,
                    len: tail_len,
                }],
                physical_stamps,
                released_physical,
            }),
        ))
    }

    /// Validates preconditions for `svcMapPhysicalMemory(addr, size)` without allocating physical
    /// frames, returning the total unmapped hole size (`ByteLen::ZERO` if already fully mapped).
    pub fn validate_map_physical_memory(
        &self,
        addr: GuestVAddr,
        size: ByteLen,
    ) -> Result<ByteLen, PageTableError> {
        let (start, end) = self.validate_page_aligned_range(addr, size)?;
        if !self.alias_region.contains_range(addr, size) {
            return Err(PageTableError::InvalidMemoryRegion { addr, len: size });
        }
        let holes = self.collect_unmapped_holes_in_alias(start, end, addr, size)?;
        let unmapped_bytes = holes
            .iter()
            .fold(0_u64, |acc, &(_, len)| acc.saturating_add(len));
        let used = self.used_memory_size().get();
        let remaining = self.application_memory_limit.get().saturating_sub(used);
        if unmapped_bytes > remaining {
            return Err(PageTableError::LimitReached {
                requested: ByteLen::new(unmapped_bytes),
                limit: ByteLen::new(remaining),
            });
        }
        if self.regions.len().saturating_add(holes.len()) > self.max_regions {
            return Err(PageTableError::CapacityExceeded {
                max_regions: self.max_regions,
            });
        }
        Ok(ByteLen::new(unmapped_bytes))
    }

    /// Step 1 of `svcMapPhysicalMemory`: validates `[addr, addr + size)` inside `alias_region`,
    /// checks the application memory pool limit for unmapped holes, allocates physical backing via
    /// `alloc_paddr`, and reserves all unmapped holes as `PendingZero`.
    pub fn begin_map_physical_memory(
        &mut self,
        addr: GuestVAddr,
        size: ByteLen,
        alloc_paddr: impl FnOnce(ByteLen) -> Option<GuestPAddr>,
    ) -> Result<PhysicalMemoryMapReservation, HeapGrowthError> {
        let (start, end) = self
            .validate_page_aligned_range(addr, size)
            .map_err(HeapGrowthError::pre_alloc)?;
        if !self.alias_region.contains_range(addr, size) {
            return Err(HeapGrowthError::pre_alloc(
                PageTableError::InvalidMemoryRegion { addr, len: size },
            ));
        }
        let holes_raw = self
            .collect_unmapped_holes_in_alias(start, end, addr, size)
            .map_err(HeapGrowthError::pre_alloc)?;
        let total_unmapped_u64 = holes_raw
            .iter()
            .fold(0_u64, |acc, &(_, len)| acc.saturating_add(len));
        let total_unmapped = ByteLen::new(total_unmapped_u64);
        let remaining = self
            .application_memory_limit
            .get()
            .saturating_sub(self.used_memory_size().get());
        if total_unmapped_u64 > remaining {
            return Err(HeapGrowthError::pre_alloc(PageTableError::LimitReached {
                requested: total_unmapped,
                limit: ByteLen::new(remaining),
            }));
        }
        self.check_capacity(self.regions.len().saturating_add(holes_raw.len()))
            .map_err(HeapGrowthError::pre_alloc)?;

        if holes_raw.is_empty() {
            return Ok(PhysicalMemoryMapReservation {
                addr,
                size,
                paddr: GuestPAddr::ZERO,
                total_unmapped: ByteLen::ZERO,
                holes: Vec::new(),
            });
        }

        let Some(paddr) = alloc_paddr(total_unmapped) else {
            return Err(HeapGrowthError::pre_alloc(PageTableError::OutOfMemory {
                requested: total_unmapped,
                limit: ByteLen::new(remaining),
            }));
        };

        let mut holes: Vec<(GuestVAddr, GuestPAddr, ByteLen)> = Vec::with_capacity(holes_raw.len());
        let mut paddr_offset = 0_u64;
        for &(hole_start, hole_len_u64) in &holes_raw {
            let hole_va = GuestVAddr::new(hole_start);
            let hole_len = ByteLen::new(hole_len_u64);
            let Some(hole_paddr) = paddr.checked_add(ByteLen::new(paddr_offset)) else {
                for &(prev_va, _, _) in &holes {
                    let _ = self.regions.remove(&prev_va.get());
                }
                return Err(HeapGrowthError {
                    error: PageTableError::PhysicalOverflow {
                        paddr,
                        len: total_unmapped,
                    },
                    unmapped_paddr: Some(paddr),
                });
            };
            if let Err(err) = self.reserve_fresh_pages(
                hole_va,
                hole_paddr,
                hole_len,
                MemoryState::Normal,
                MemoryPermission::READ_WRITE,
                KernelZeroKind::FreshAllocationZero,
            ) {
                for &(prev_va, _, _) in &holes {
                    let _ = self.regions.remove(&prev_va.get());
                }
                return Err(HeapGrowthError {
                    error: err,
                    unmapped_paddr: Some(paddr),
                });
            }
            holes.push((hole_va, hole_paddr, hole_len));
            paddr_offset = paddr_offset.saturating_add(hole_len_u64);
        }

        Ok(PhysicalMemoryMapReservation {
            addr,
            size,
            paddr,
            total_unmapped,
            holes,
        })
    }

    /// Step 3 (success) of `svcMapPhysicalMemory`: commits all reserved holes and updates
    /// `mapped_physical_memory_size`.
    pub fn commit_map_physical_memory(
        &mut self,
        reservation: PhysicalMemoryMapReservation,
        receipt: ZeroedPhysicalReceipt,
    ) -> Result<MappingChangeBatch, (PhysicalMemoryMapReservation, PageTableError)> {
        if reservation.holes.is_empty() {
            return Ok(MappingChangeBatch {
                new_epoch: self.epoch(),
                va_updates: Vec::new(),
                physical_stamps: Vec::new(),
                released_physical: Vec::new(),
            });
        }
        if receipt.paddr != reservation.paddr
            || receipt.len != reservation.total_unmapped
            || receipt.kind != KernelZeroKind::FreshAllocationZero
        {
            return Err((reservation, PageTableError::PendingZeroMismatch));
        }

        for &(hole_va, hole_paddr, hole_len) in &reservation.holes {
            let sub = FreshMapReservation {
                va: hole_va,
                paddr: hole_paddr,
                len: hole_len,
                state: MemoryState::Normal,
                permission: MemoryPermission::READ_WRITE,
                zero_kind: KernelZeroKind::FreshAllocationZero,
            };
            if !self.matches_pending_zero(&sub) {
                return Err((reservation, PageTableError::PendingZeroMismatch));
            }
        }

        let epoch = match self.advance_epoch() {
            Ok(ep) => ep,
            Err(err) => return Err((reservation, err)),
        };

        let mut va_updates = Vec::with_capacity(reservation.holes.len());
        let mut physical_stamps = Vec::with_capacity(reservation.holes.len());
        for &(hole_va, hole_paddr, hole_len) in &reservation.holes {
            if let Some(entry) = self.regions.get_mut(&hole_va.get()) {
                entry.backing = RegionBacking::Mapped;
            }
            va_updates.push(VaMappingUpdate::Map {
                va_start: hole_va,
                len: hole_len,
                paddr: hole_paddr,
                perms: MemoryPermission::READ_WRITE,
            });
            physical_stamps.push((hole_paddr, hole_len));
        }
        let start = reservation.addr.get();
        let end = start.saturating_add(reservation.size.get());
        self.coalesce_range(start, end);
        self.mapped_physical_memory_size = ByteLen::new(
            self.mapped_physical_memory_size
                .get()
                .saturating_add(reservation.total_unmapped.get()),
        );

        Ok(MappingChangeBatch {
            new_epoch: epoch,
            va_updates,
            physical_stamps,
            released_physical: Vec::new(),
        })
    }

    /// Step 3 (failure) of `svcMapPhysicalMemory`: aborts all reserved holes cleanly.
    pub fn abort_map_physical_memory(
        &mut self,
        reservation: &PhysicalMemoryMapReservation,
    ) -> Result<MappingEpoch, PageTableError> {
        let epoch = self.advance_epoch()?;
        for &(hole_va, _, _) in &reservation.holes {
            let _ = self.regions.remove(&hole_va.get());
        }
        Ok(epoch)
    }

    /// Implements `svcUnmapPhysicalMemory(addr, size)` inside `alias_region`, unmapping and
    /// refunding only the mapped pages within `[addr, addr + size)` (`None` if already unmapped).
    pub fn unmap_physical_memory(
        &mut self,
        addr: GuestVAddr,
        size: ByteLen,
    ) -> Result<Option<MappingChangeBatch>, PageTableError> {
        let (start, end) = self.validate_page_aligned_range(addr, size)?;
        if !self.alias_region.contains_range(addr, size) {
            return Err(PageTableError::InvalidMemoryRegion { addr, len: size });
        }

        let runs = self.collect_mapped_runs_allowing_holes(start, end, addr, size)?;
        if runs.is_empty() {
            return Ok(None);
        }

        let projected = self
            .regions
            .len()
            .saturating_add(self.boundary_split_growth(start, end))
            .saturating_sub(runs.len());
        self.check_capacity(projected)?;

        let epoch = self.advance_epoch()?;
        self.split_boundaries(start, end);
        let mut va_updates = Vec::with_capacity(runs.len());
        let mut physical_stamps = Vec::with_capacity(runs.len());
        let mut released_physical = Vec::with_capacity(runs.len());
        let mut unmapped_bytes = 0_u64;
        for run in &runs {
            let _ = self.regions.remove(&run.va_start);
            let run_len = ByteLen::new(run.len);
            va_updates.push(VaMappingUpdate::Unmap {
                va_start: GuestVAddr::new(run.va_start),
                len: run_len,
            });
            let range = (run.paddr, run_len);
            physical_stamps.push(range);
            released_physical.push(range);
            unmapped_bytes = unmapped_bytes.saturating_add(run.len);
        }
        self.mapped_physical_memory_size = ByteLen::new(
            self.mapped_physical_memory_size
                .get()
                .saturating_sub(unmapped_bytes),
        );

        Ok(Some(MappingChangeBatch {
            new_epoch: epoch,
            va_updates,
            physical_stamps,
            released_physical,
        }))
    }

    fn collect_unmapped_holes_in_alias(
        &self,
        start: u64,
        end: u64,
        addr: GuestVAddr,
        size: ByteLen,
    ) -> Result<Vec<(u64, u64)>, PageTableError> {
        let mut holes = Vec::new();
        let mut cursor = start;

        if let Some((&r_start, &region)) = self.regions.range(..start).next_back() {
            let r_end = r_start.saturating_add(region.len);
            if r_end > start {
                if region.backing != RegionBacking::Mapped {
                    return Err(PageTableError::InvalidCurrentMemory { addr, len: size });
                }
                cursor = r_end.min(end);
            }
        }

        for (&r_start, &region) in self.regions.range(cursor..end) {
            if region.backing != RegionBacking::Mapped {
                return Err(PageTableError::InvalidCurrentMemory { addr, len: size });
            }
            if r_start > cursor {
                holes.push((cursor, r_start.saturating_sub(cursor)));
            }
            cursor = r_start.saturating_add(region.len).min(end);
        }

        if cursor < end {
            holes.push((cursor, end.saturating_sub(cursor)));
        }

        Ok(holes)
    }

    fn collect_mapped_runs_allowing_holes(
        &self,
        start: u64,
        end: u64,
        addr: GuestVAddr,
        size: ByteLen,
    ) -> Result<Vec<SubRun>, PageTableError> {
        let mut runs = Vec::new();

        if let Some((&r_start, &region)) = self.regions.range(..start).next_back() {
            let r_end = r_start.saturating_add(region.len);
            if r_end > start {
                if region.backing != RegionBacking::Mapped
                    || region.state != MemoryState::Normal
                    || (region.attribute.raw() & HEAP_SHRINK_FORBIDDEN_ATTRS) != 0
                {
                    return Err(PageTableError::InvalidCurrentMemory { addr, len: size });
                }
                let seg_end = r_end.min(end);
                let seg_len = seg_end.saturating_sub(start);
                let offset = start.saturating_sub(r_start);
                runs.push(SubRun {
                    va_start: start,
                    len: seg_len,
                    paddr: GuestPAddr::new(region.paddr.get().saturating_add(offset)),
                    region,
                });
            }
        }

        for (&r_start, &region) in self.regions.range(start..end) {
            if region.backing != RegionBacking::Mapped
                || region.state != MemoryState::Normal
                || (region.attribute.raw() & HEAP_SHRINK_FORBIDDEN_ATTRS) != 0
            {
                return Err(PageTableError::InvalidCurrentMemory { addr, len: size });
            }
            let r_end = r_start.saturating_add(region.len);
            let seg_end = r_end.min(end);
            let seg_len = seg_end.saturating_sub(r_start);
            runs.push(SubRun {
                va_start: r_start,
                len: seg_len,
                paddr: region.paddr,
                region,
            });
        }

        Ok(runs)
    }

    /// Validates `[addr, addr + size)` and locks it (`MemoryAttribute::LOCKED`, saving
    /// `original_permission` and applying `perm`) for `svcCreateTransferMemory`.
    pub fn lock_transfer_memory_source(
        &mut self,
        addr: GuestVAddr,
        size: ByteLen,
        perm: MemoryPermission,
    ) -> Result<MappingChangeBatch, PageTableError> {
        let (start, end) = self.validate_page_aligned_range(addr, size)?;
        let runs = self.collect_mapped_runs(start, end)?;
        for run in &runs {
            let eligible_state = matches!(
                run.region.state,
                MemoryState::Normal | MemoryState::CodeData | MemoryState::AliasCodeData
            );
            if !eligible_state
                || run.region.permission != MemoryPermission::READ_WRITE
                || run.region.attribute != MemoryAttribute::NONE
            {
                return Err(PageTableError::InvalidCurrentMemory { addr, len: size });
            }
        }

        let projected = self
            .regions
            .len()
            .saturating_add(self.boundary_split_growth(start, end));
        self.check_capacity(projected)?;

        let epoch = self.advance_epoch()?;
        self.split_boundaries(start, end);

        let mut va_updates = Vec::with_capacity(runs.len());
        let mut physical_stamps = Vec::with_capacity(runs.len());
        for run in &runs {
            if let Some(entry) = self.regions.get_mut(&run.va_start) {
                entry.original_permission = entry.permission;
                entry.permission = perm;
                entry.attribute = entry.attribute.with(MemoryAttribute::LOCKED);
            }
            va_updates.push(VaMappingUpdate::Map {
                va_start: GuestVAddr::new(run.va_start),
                len: ByteLen::new(run.len),
                paddr: run.paddr,
                perms: perm,
            });
            physical_stamps.push((run.paddr, ByteLen::new(run.len)));
        }

        self.coalesce_range(start, end);
        self.record_high_water();

        Ok(MappingChangeBatch {
            new_epoch: epoch,
            va_updates,
            physical_stamps,
            released_physical: Vec::new(),
        })
    }

    /// Unlocks a previously locked `KTransferMemory` source range `[addr, addr + size)`,
    /// clearing `MemoryAttribute::LOCKED` and restoring `original_permission`.
    pub fn unlock_transfer_memory_source(
        &mut self,
        addr: GuestVAddr,
        size: ByteLen,
    ) -> Result<MappingChangeBatch, PageTableError> {
        let (start, end) = self.validate_page_aligned_range(addr, size)?;
        let runs = self.collect_mapped_runs(start, end)?;
        let projected = self
            .regions
            .len()
            .saturating_add(self.boundary_split_growth(start, end));
        self.check_capacity(projected)?;

        let epoch = self.advance_epoch()?;
        self.split_boundaries(start, end);

        let mut va_updates = Vec::with_capacity(runs.len());
        let mut physical_stamps = Vec::with_capacity(runs.len());
        for run in &runs {
            if let Some(entry) = self.regions.get_mut(&run.va_start)
                && entry.attribute.contains(MemoryAttribute::LOCKED)
            {
                let restored = if entry.original_permission == MemoryPermission::NONE {
                    MemoryPermission::READ_WRITE
                } else {
                    entry.original_permission
                };
                entry.attribute = entry.attribute.without(MemoryAttribute::LOCKED);
                entry.permission = restored;
                entry.original_permission = MemoryPermission::NONE;
                va_updates.push(VaMappingUpdate::Map {
                    va_start: GuestVAddr::new(run.va_start),
                    len: ByteLen::new(run.len),
                    paddr: run.paddr,
                    perms: restored,
                });
                physical_stamps.push((run.paddr, ByteLen::new(run.len)));
            }
        }

        self.coalesce_range(start, end);
        self.record_high_water();

        Ok(MappingChangeBatch {
            new_epoch: epoch,
            va_updates,
            physical_stamps,
            released_physical: Vec::new(),
        })
    }

    /// Maps physical runs from a `KTransferMemory` object at `[addr, addr + total_size)` with
    /// `state` (`Transferred` or `SharedTransferred`) and `permission`.
    pub fn map_transfer_memory(
        &mut self,
        addr: GuestVAddr,
        runs: &[VaTranslation],
        state: MemoryState,
        permission: MemoryPermission,
    ) -> Result<MappingChangeBatch, PageTableError> {
        if !matches!(
            state,
            MemoryState::Transferred | MemoryState::SharedTransferred
        ) {
            return Err(PageTableError::InvalidCurrentMemory {
                addr,
                len: ByteLen::ZERO,
            });
        }
        for run in runs {
            if run.len.is_zero() {
                return Err(PageTableError::EmptyRange);
            }
            if (run.len.get() & GUEST_PAGE_MASK) != 0 {
                return Err(PageTableError::MisalignedSize {
                    size: run.len,
                    required_align: GUEST_PAGE_SIZE,
                });
            }
            if (run.paddr.get() & GUEST_PAGE_MASK) != 0
                || run.paddr.get().checked_add(run.len.get()).is_none()
            {
                return Err(PageTableError::PhysicalOverflow {
                    paddr: run.paddr,
                    len: run.len,
                });
            }
        }
        let total_bytes = runs
            .iter()
            .try_fold(0_u64, |acc, r| acc.checked_add(r.len.get()))
            .ok_or(PageTableError::AddressOverflow {
                addr,
                len: ByteLen::new(u64::MAX),
            })?;
        let total_size = ByteLen::new(total_bytes);
        let (start, end) = self.validate_page_aligned_range(addr, total_size)?;
        if !self.can_contain(addr, total_size, state) {
            return Err(PageTableError::InvalidMemoryRegion {
                addr,
                len: total_size,
            });
        }
        if !self.is_range_completely_free(start, end) {
            return Err(PageTableError::InvalidCurrentMemory {
                addr,
                len: total_size,
            });
        }
        self.check_capacity(self.regions.len().saturating_add(runs.len()))?;

        let epoch = self.advance_epoch()?;
        let mut va_updates = Vec::with_capacity(runs.len());
        let mut physical_stamps = Vec::with_capacity(runs.len());
        let mut cursor = start;

        for run in runs {
            self.regions.insert(
                cursor,
                VmRegion {
                    len: run.len.get(),
                    paddr: run.paddr,
                    backing: RegionBacking::Mapped,
                    state,
                    permission,
                    original_permission: MemoryPermission::NONE,
                    attribute: MemoryAttribute::NONE,
                    ipc_count: 0,
                    device_count: 0,
                },
            );
            va_updates.push(VaMappingUpdate::Map {
                va_start: GuestVAddr::new(cursor),
                len: run.len,
                paddr: run.paddr,
                perms: permission,
            });
            physical_stamps.push((run.paddr, run.len));
            cursor = cursor.saturating_add(run.len.get());
        }

        self.coalesce_range(start, end);
        self.record_high_water();

        Ok(MappingChangeBatch {
            new_epoch: epoch,
            va_updates,
            physical_stamps,
            released_physical: Vec::new(),
        })
    }

    /// Unmaps a previously mapped `expected_state` (`Transferred` or `SharedTransferred`) range
    /// `[addr, addr + size)`.
    pub fn unmap_transfer_memory(
        &mut self,
        addr: GuestVAddr,
        size: ByteLen,
        expected_state: MemoryState,
    ) -> Result<MappingChangeBatch, PageTableError> {
        let (start, end) = self.validate_page_aligned_range(addr, size)?;
        if !self.can_contain(addr, size, expected_state) {
            return Err(PageTableError::InvalidMemoryRegion { addr, len: size });
        }

        let runs = self.collect_mapped_runs(start, end)?;
        for run in &runs {
            if run.region.state != expected_state || run.region.attribute != MemoryAttribute::NONE {
                return Err(PageTableError::InvalidCurrentMemory { addr, len: size });
            }
        }

        let projected = self
            .regions
            .len()
            .saturating_add(self.boundary_split_growth(start, end))
            .saturating_sub(runs.len());
        self.check_capacity(projected)?;

        let epoch = self.advance_epoch()?;
        self.split_boundaries(start, end);
        let mut physical_stamps = Vec::with_capacity(runs.len());
        for run in &runs {
            let _ = self.regions.remove(&run.va_start);
            physical_stamps.push((run.paddr, ByteLen::new(run.len)));
        }

        Ok(MappingChangeBatch {
            new_epoch: epoch,
            va_updates: vec![VaMappingUpdate::Unmap {
                va_start: addr,
                len: size,
            }],
            physical_stamps,
            released_physical: Vec::new(),
        })
    }

    /// Returns `true` when at least one `Mapped` region exists in this page table.
    ///
    /// Every live guest process always has mapped regions (code, stack, heap, TLS). Pure service
    /// unit tests using synthetic `MockGuestMem` fixtures may leave the page table empty.
    #[must_use]
    pub fn has_mapped_regions(&self) -> bool {
        self.regions
            .values()
            .any(|region| region.backing == RegionBacking::Mapped)
    }

    /// Validates that every byte in `[addr, addr + len)` is backed by live `RegionBacking::Mapped`
    /// regions possessing `required` permissions without address overflow or exceeding
    /// [`Self::address_limit`].
    ///
    /// Accepts arbitrary unaligned byte ranges (such as HIPC `A`/`B` buffer descriptors) and
    /// performs zero heap allocations.
    pub fn validate_mapped_permission(
        &self,
        addr: GuestVAddr,
        len: ByteLen,
        required: MemoryPermission,
    ) -> Result<(), PageTableError> {
        let Some(end) = addr.get().checked_add(len.get()) else {
            return Err(PageTableError::AddressOverflow { addr, len });
        };
        if end > self.address_limit() {
            return Err(PageTableError::InvalidCurrentMemory { addr, len });
        }
        if len.is_zero() {
            return Ok(());
        }
        let mut cursor = addr.get();
        while cursor < end {
            let Some((&r_start, &region)) = self.regions.range(..=cursor).next_back() else {
                return Err(PageTableError::InvalidCurrentMemory { addr, len });
            };
            let r_end = r_start.saturating_add(region.len);
            if r_end <= cursor
                || region.backing != RegionBacking::Mapped
                || !region.permission.contains(required)
            {
                return Err(PageTableError::InvalidCurrentMemory { addr, len });
            }
            cursor = r_end.min(end);
        }
        Ok(())
    }

    /// Validates `[addr, addr + size)` for `svcSendSyncRequestWithUserBuffer`
    /// (`Normal`/`CodeData`/`AliasCodeData`, `READ_WRITE`, `attribute == NONE`).
    pub fn validate_ipc_user_buffer(
        &self,
        addr: GuestVAddr,
        size: ByteLen,
    ) -> Result<(), PageTableError> {
        let Some(end) = addr.get().checked_add(size.get()) else {
            return Err(PageTableError::AddressOverflow { addr, len: size });
        };
        if end > self.address_limit() {
            return Err(PageTableError::InvalidCurrentMemory { addr, len: size });
        }
        let runs = self.collect_mapped_runs(addr.get(), end)?;
        for run in runs {
            let eligible_state = matches!(
                run.region.state,
                MemoryState::Normal | MemoryState::CodeData | MemoryState::AliasCodeData
            );
            if !eligible_state
                || !run.region.permission.contains(MemoryPermission::READ_WRITE)
                || run.region.attribute != MemoryAttribute::NONE
            {
                return Err(PageTableError::InvalidCurrentMemory { addr, len: size });
            }
        }
        Ok(())
    }

    /// Translates `[addr, addr + len)` directly against live `Mapped` regions.
    /// Any `PendingZero` entry is treated as `Unmapped`.
    pub fn translate_va(
        &self,
        addr: GuestVAddr,
        len: ByteLen,
    ) -> Result<Vec<VaTranslation>, PageTableError> {
        let Some(end) = addr.get().checked_add(len.get()) else {
            return Err(PageTableError::AddressOverflow { addr, len });
        };
        if len.is_zero() {
            return Ok(Vec::new());
        }

        let epoch = self.epoch();
        let mut out: Vec<VaTranslation> = Vec::new();
        let mut cursor = addr.get();

        while cursor < end {
            let Some((&r_start, &region)) = self.regions.range(..=cursor).next_back() else {
                return Err(PageTableError::Unmapped {
                    addr: GuestVAddr::new(cursor),
                });
            };
            let r_end = r_start.saturating_add(region.len);
            if r_end <= cursor || region.backing != RegionBacking::Mapped {
                return Err(PageTableError::Unmapped {
                    addr: GuestVAddr::new(cursor),
                });
            }

            let offset = cursor.saturating_sub(r_start);
            let seg_end = r_end.min(end);
            let seg_len = seg_end.saturating_sub(cursor);
            let Some(seg_paddr) = region.paddr.get().checked_add(offset) else {
                return Err(PageTableError::PhysicalOverflow {
                    paddr: region.paddr,
                    len: ByteLen::new(offset),
                });
            };

            if let Some(prev) = out.last_mut()
                && prev.permission == region.permission
                && prev.paddr.get().checked_add(prev.len.get()) == Some(seg_paddr)
            {
                prev.len = ByteLen::new(prev.len.get().saturating_add(seg_len));
            } else {
                out.push(VaTranslation {
                    paddr: GuestPAddr::new(seg_paddr),
                    len: ByteLen::new(seg_len),
                    permission: region.permission,
                    epoch,
                });
            }
            cursor = seg_end;
        }

        Ok(out)
    }

    const fn build_regions_32(
        kind: AddressSpaceKind,
    ) -> (RegionBounds, RegionBounds, RegionBounds, RegionBounds) {
        // 32-bit Horizon layout (`Vibeden/src/core/hle/kernel/k_page_table_base.cpp:253-264`):
        // MapSmall = [2 MiB, 1 GiB): `stack_region` and `kernel_map_region` span the entire
        // `MapSmall` range overlapping `code_region`.
        // MapLarge = [1 GiB, 4 GiB):
        //   Bit32:             alias [1 GiB, 2 GiB) (1 GiB), heap [2 GiB, 3 GiB) (1 GiB).
        //   Bit32WithoutAlias: alias empty (0),              heap [1 GiB, 3 GiB) (2 GiB).
        let map_small = RegionBounds::new(
            GuestVAddr::new(HOS_ASLR_START_32),
            ByteLen::new(HOS_MAP_SMALL_END_32.saturating_sub(HOS_ASLR_START_32)),
        );
        let (alias_region, heap_region) = match kind {
            AddressSpaceKind::Bit32 => (
                RegionBounds::new(GuestVAddr::new(HOS_MAP_SMALL_END_32), ByteLen::new(GIB)),
                RegionBounds::new(
                    GuestVAddr::new(HOS_MAP_SMALL_END_32.saturating_add(GIB)),
                    ByteLen::new(GIB),
                ),
            ),
            _ => (
                RegionBounds::new(GuestVAddr::new(HOS_MAP_SMALL_END_32), ByteLen::ZERO),
                RegionBounds::new(GuestVAddr::new(HOS_MAP_SMALL_END_32), ByteLen::new(2 * GIB)),
            ),
        };
        (alias_region, heap_region, map_small, map_small)
    }

    fn build_regions_39(
        dram_layout: DramLayout,
        code_start: u64,
        code_end: u64,
    ) -> Result<(RegionBounds, RegionBounds, RegionBounds, RegionBounds), PageTableError> {
        let dram_clamped = dram_layout.total_bytes().get().min(MAX_HEAP_REGION_SIZE);
        let heap_size = ByteLen::new(dram_clamped)
            .align_up(GIB)
            .map_or(MAX_HEAP_REGION_SIZE, ByteLen::get)
            .clamp(MIN_HEAP_REGION_SIZE, MAX_HEAP_REGION_SIZE);
        let alias_size = heap_size.saturating_mul(8).min(MAX_ALIAS_REGION_SIZE);

        let mut cursor = HOS_ASLR_START_39;
        let alias_region = Self::place_region(
            &mut cursor,
            alias_size,
            code_start,
            code_end,
            HOS_VA_LIMIT_39,
        )?;
        let heap_region = Self::place_region(
            &mut cursor,
            heap_size,
            code_start,
            code_end,
            HOS_VA_LIMIT_39,
        )?;
        let stack_region = Self::place_region(
            &mut cursor,
            STACK_REGION_SIZE_39,
            code_start,
            code_end,
            HOS_VA_LIMIT_39,
        )?;
        let kernel_map_region = Self::place_region(
            &mut cursor,
            KERNEL_MAP_REGION_SIZE_39,
            code_start,
            code_end,
            HOS_VA_LIMIT_39,
        )?;
        Ok((alias_region, heap_region, stack_region, kernel_map_region))
    }

    fn place_region(
        cursor: &mut u64,
        size: u64,
        code_start: u64,
        code_end: u64,
        limit: u64,
    ) -> Result<RegionBounds, PageTableError> {
        let Some(mut start) = ByteLen::new(*cursor)
            .align_up(HOS_REGION_ALIGNMENT)
            .map(ByteLen::get)
        else {
            return Err(PageTableError::OutOfAddressSpace {
                addr: GuestVAddr::new(*cursor),
                len: ByteLen::new(size),
            });
        };
        let Some(mut end) = start.checked_add(size) else {
            return Err(PageTableError::OutOfAddressSpace {
                addr: GuestVAddr::new(start),
                len: ByteLen::new(size),
            });
        };
        if code_end.saturating_sub(start) != 0 && end.saturating_sub(code_start) != 0 {
            let Some(after_code) = ByteLen::new(code_end)
                .align_up(HOS_REGION_ALIGNMENT)
                .map(ByteLen::get)
            else {
                return Err(PageTableError::OutOfAddressSpace {
                    addr: GuestVAddr::new(code_end),
                    len: ByteLen::new(size),
                });
            };
            start = after_code;
            let Some(new_end) = start.checked_add(size) else {
                return Err(PageTableError::OutOfAddressSpace {
                    addr: GuestVAddr::new(start),
                    len: ByteLen::new(size),
                });
            };
            end = new_end;
        }
        if end > limit {
            return Err(PageTableError::OutOfAddressSpace {
                addr: GuestVAddr::new(start),
                len: ByteLen::new(size),
            });
        }
        *cursor = end;
        Ok(RegionBounds::new(
            GuestVAddr::new(start),
            ByteLen::new(size),
        ))
    }

    fn validate_page_aligned_range(
        &self,
        addr: GuestVAddr,
        len: ByteLen,
    ) -> Result<(u64, u64), PageTableError> {
        if len.is_zero() {
            return Err(PageTableError::EmptyRange);
        }
        let start = addr.get();
        if (start & GUEST_PAGE_MASK) != 0 {
            return Err(PageTableError::MisalignedAddress {
                addr: start,
                required_align: GUEST_PAGE_SIZE,
            });
        }
        if (len.get() & GUEST_PAGE_MASK) != 0 {
            return Err(PageTableError::MisalignedSize {
                size: len,
                required_align: GUEST_PAGE_SIZE,
            });
        }
        let Some(end) = start.checked_add(len.get()) else {
            return Err(PageTableError::AddressOverflow { addr, len });
        };
        if end > self.address_limit {
            return Err(PageTableError::OutOfAddressSpace { addr, len });
        }
        Ok((start, end))
    }

    fn is_range_completely_free(&self, start: u64, end: u64) -> bool {
        if let Some((&r_start, &r)) = self.regions.range(..start).next_back()
            && r_start.saturating_add(r.len) > start
        {
            return false;
        }
        self.regions.range(start..end).next().is_none()
    }

    fn has_pending_zero_in_heap(&self) -> bool {
        let heap_start = self.heap_region.start.get();
        let heap_end = heap_start.saturating_add(self.heap_region.size.get());
        self.regions
            .range(heap_start..heap_end)
            .any(|(_, r)| matches!(r.backing, RegionBacking::PendingZero { .. }))
    }

    fn matches_pending_zero(&self, res: &FreshMapReservation) -> bool {
        let Some(&entry) = self.regions.get(&res.va.get()) else {
            return false;
        };
        entry.backing
            == RegionBacking::PendingZero {
                kind: res.zero_kind,
            }
            && entry.len == res.len.get()
            && entry.paddr == res.paddr
            && entry.state == res.state
            && entry.permission == res.permission
    }

    fn collect_mapped_runs(&self, start: u64, end: u64) -> Result<Vec<SubRun>, PageTableError> {
        let mut runs = Vec::new();
        let mut cursor = start;

        while let Some(remaining) = end.checked_sub(cursor).and_then(NonZeroU64::new) {
            let Some((&r_start, &region)) = self.regions.range(..=cursor).next_back() else {
                return Err(PageTableError::InvalidCurrentMemory {
                    addr: GuestVAddr::new(start),
                    len: ByteLen::new(end.saturating_sub(start)),
                });
            };
            let r_end = r_start.saturating_add(region.len);
            if r_end <= cursor || region.backing != RegionBacking::Mapped {
                return Err(PageTableError::InvalidCurrentMemory {
                    addr: GuestVAddr::new(start),
                    len: ByteLen::new(end.saturating_sub(start)),
                });
            }

            let offset = cursor.saturating_sub(r_start);
            let seg_len = r_end.saturating_sub(cursor).min(remaining.get());
            let seg_paddr = GuestPAddr::new(region.paddr.get().saturating_add(offset));
            runs.push(SubRun {
                va_start: cursor,
                len: seg_len,
                paddr: seg_paddr,
                region,
            });
            cursor = cursor.saturating_add(seg_len);
        }

        Ok(runs)
    }

    fn check_capacity(&mut self, projected: usize) -> Result<(), PageTableError> {
        if projected > self.max_regions {
            self.capacity_rejections = self.capacity_rejections.saturating_add(1);
            return Err(PageTableError::CapacityExceeded {
                max_regions: self.max_regions,
            });
        }
        Ok(())
    }

    fn boundary_split_growth(&self, start: u64, end: u64) -> usize {
        let mut growth = 0_usize;
        if let Some((&r_start, &r)) = self.regions.range(..start).next_back()
            && r_start.saturating_add(r.len) > start
        {
            growth = growth.saturating_add(1);
        }
        if let Some((&r_start, &r)) = self.regions.range(..end).next_back()
            && r_start.saturating_add(r.len) > end
        {
            growth = growth.saturating_add(1);
        }
        growth
    }

    fn split_boundaries(&mut self, start: u64, end: u64) {
        self.split_at(start);
        self.split_at(end);
    }

    fn split_at(&mut self, split: u64) {
        let Some((&r_start, &region)) = self.regions.range(..split).next_back() else {
            return;
        };
        let r_end = r_start.saturating_add(region.len);
        if r_end <= split {
            return;
        }
        let left_len = split.saturating_sub(r_start);
        let right_len = r_end.saturating_sub(split);
        let left = VmRegion {
            len: left_len,
            ..region
        };
        let right = VmRegion {
            len: right_len,
            paddr: GuestPAddr::new(region.paddr.get().saturating_add(left_len)),
            ..region
        };
        self.regions.insert(r_start, left);
        self.regions.insert(split, right);
    }

    fn coalesce_range(&mut self, start: u64, end: u64) {
        let mut cursor = self
            .regions
            .range(..start)
            .next_back()
            .map_or(start, |(&k, _)| k);

        while let Some((&a_start, &a_reg)) = self.regions.range(cursor.min(end)..end).next() {
            let a_end = a_start.saturating_add(a_reg.len);
            if let Some(&b_reg) = self.regions.get(&a_end)
                && Self::can_coalesce_internal(a_reg, b_reg)
            {
                let merged = VmRegion {
                    len: a_reg.len.saturating_add(b_reg.len),
                    ..a_reg
                };
                self.regions.insert(a_start, merged);
                let _ = self.regions.remove(&a_end);
                cursor = a_start;
                continue;
            }
            cursor = a_end;
        }
    }

    fn validate_alias_source_runs(
        src_runs: &[SubRun],
        src: GuestVAddr,
        size: ByteLen,
    ) -> Result<(), PageTableError> {
        let Some(first_state) = src_runs.first().map(|r| r.region.state) else {
            return Err(PageTableError::InvalidCurrentMemory {
                addr: src,
                len: size,
            });
        };
        if !first_state.can_map_alias_source() {
            return Err(PageTableError::InvalidCurrentMemory {
                addr: src,
                len: size,
            });
        }
        for run in src_runs {
            if run.region.state != first_state
                || run.region.permission != MemoryPermission::READ_WRITE
                || run.region.attribute != MemoryAttribute::NONE
            {
                return Err(PageTableError::InvalidCurrentMemory {
                    addr: src,
                    len: size,
                });
            }
        }
        Ok(())
    }

    const fn same_visible_meta(a: VmRegion, b: VmRegion) -> bool {
        (a.state as u32) == (b.state as u32)
            && a.attribute.raw() == b.attribute.raw()
            && a.permission.raw() == b.permission.raw()
            && a.ipc_count == b.ipc_count
            && a.device_count == b.device_count
    }

    const fn can_coalesce_internal(a: VmRegion, b: VmRegion) -> bool {
        if !matches!(a.backing, RegionBacking::Mapped)
            || !matches!(b.backing, RegionBacking::Mapped)
        {
            return false;
        }
        if !Self::same_visible_meta(a, b)
            || a.original_permission.raw() != b.original_permission.raw()
        {
            return false;
        }
        match a.paddr.get().checked_add(a.len) {
            Some(a_phys_end) => a_phys_end == b.paddr.get(),
            None => false,
        }
    }

    fn physical_runs_match(dst_runs: &[SubRun], src_runs: &[SubRun]) -> bool {
        let mut d_idx = 0_usize;
        let mut s_idx = 0_usize;
        let mut d_off = 0_u64;
        let mut s_off = 0_u64;

        while let (Some(d), Some(s)) = (dst_runs.get(d_idx), src_runs.get(s_idx)) {
            let d_rem = d.len.saturating_sub(d_off);
            let s_rem = s.len.saturating_sub(s_off);
            let step = d_rem.min(s_rem);
            if d.paddr.get().saturating_add(d_off) != s.paddr.get().saturating_add(s_off) {
                return false;
            }
            d_off = d_off.saturating_add(step);
            s_off = s_off.saturating_add(step);
            if d_off == d.len {
                d_idx = d_idx.saturating_add(1);
                d_off = 0;
            }
            if s_off == s.len {
                s_idx = s_idx.saturating_add(1);
                s_off = 0;
            }
        }
        true
    }

    /// Starts a new epoch of the session.
    pub(crate) fn advance_epoch(&self) -> Result<MappingEpoch, PageTableError> {
        self.clock
            .advance()
            .map_err(|_| PageTableError::EpochExhausted)
    }

    fn record_high_water(&mut self) {
        self.high_water_regions = self.high_water_regions.max(self.regions.len());
    }
}

#[cfg(test)]
mod tests {
    use viberden_hw_spec::{DramLayout, PlatformFacts};
    use viberden_memory_model::{KernelZeroKind, MappingEpochClock};
    use viberden_types::{
        ByteLen, GUEST_PAGE_SIZE, GuestPAddr, GuestVAddr, MappingEpoch, Platform,
    };

    use super::{
        DEFAULT_MAX_VM_REGIONS, HOS_ASLR_START_32, HOS_ASLR_START_39, HOS_MAP_SMALL_END_32,
        HOS_REGION_ALIGNMENT, HOS_VA_BITS_39, HOS_VA_LIMIT_32, HOS_VA_LIMIT_39, HeapGrowthError,
        KPageTable, PageTableConfig, PageTableError, ZeroedPhysicalReceipt,
    };
    use crate::memory_types::{
        AddressSpaceKind, MemoryAttribute, MemoryPermission, MemoryState, RegionBounds,
    };
    use crate::published_table::{PublishedPageTable, VaTranslation};
    use crate::result::ResultCode;

    const GIB: u64 = 1_u64 << 30;

    fn default_config(platform: PlatformFacts, dram_layout: DramLayout) -> PageTableConfig {
        PageTableConfig {
            address_space_kind: AddressSpaceKind::Bit64,
            platform,
            dram_layout,
            code_range: RegionBounds::new(
                GuestVAddr::new(HOS_ASLR_START_39),
                ByteLen::new(0x0040_0000),
            ),
            max_regions: DEFAULT_MAX_VM_REGIONS,
            application_memory_cap: None,
        }
    }

    fn map_and_commit(
        pt: &mut KPageTable,
        published: &mut PublishedPageTable,
        va: u64,
        paddr: u64,
        len: u64,
        state: MemoryState,
        perm: MemoryPermission,
    ) {
        let res = pt
            .reserve_fresh_pages(
                GuestVAddr::new(va),
                GuestPAddr::new(paddr),
                ByteLen::new(len),
                state,
                perm,
                KernelZeroKind::FreshAllocationZero,
            )
            .unwrap();
        let receipt = ZeroedPhysicalReceipt {
            paddr: res.paddr,
            len: res.len,
            kind: res.zero_kind,
        };
        let batch = pt.commit_fresh_pages(res, receipt).unwrap();
        assert_eq!(published.apply_batch(&batch), Ok(()));
    }

    #[test]
    fn new_accepts_39bit_switch1_and_switch2_and_rejects_36bit_32bit_and_invalid_layouts() {
        assert_eq!(HOS_VA_BITS_39, 39);
        let clock = MappingEpochClock::new();

        // Switch 1 4/6/8 GiB accepted.
        for layout in [DramLayout::Gb4, DramLayout::Gb6, DramLayout::Gb8] {
            let pt = KPageTable::new(
                default_config(PlatformFacts::SWITCH1, layout),
                clock.clone(),
            )
            .unwrap();
            assert_eq!(pt.address_limit(), HOS_VA_LIMIT_39);
            assert_eq!(pt.heap_region().size, ByteLen::new(8 * GIB));
            assert_eq!(pt.alias_region().size, ByteLen::new(64 * GIB));
            assert_eq!(pt.stack_region().size, ByteLen::new(2 * GIB));
            assert_eq!(pt.kernel_map_region().size, ByteLen::new(64 * GIB));
            assert_eq!(
                pt.application_memory_limit(),
                PlatformFacts::SWITCH1
                    .application_memory_bytes(layout)
                    .unwrap()
            );
        }

        // Switch 2 12 GiB accepted.
        let s2 = KPageTable::new(
            default_config(PlatformFacts::SWITCH2, DramLayout::Gb12),
            clock.clone(),
        )
        .unwrap();
        assert_eq!(s2.heap_region().size, ByteLen::new(12 * GIB));
        assert_eq!(s2.alias_region().size, ByteLen::new(96 * GIB));
        assert_eq!(s2.code_region().start, GuestVAddr::new(HOS_ASLR_START_39));
        assert_eq!(s2.clock().current(), MappingEpoch::ZERO);

        // [D3] 36-bit A64 deprecated remains rejected fail-closed.
        let mut cfg_36 = default_config(PlatformFacts::SWITCH1, DramLayout::Gb4);
        cfg_36.address_space_kind = AddressSpaceKind::Bit64Deprecated;
        let err = KPageTable::new(cfg_36, clock.clone()).unwrap_err();
        assert_eq!(
            err,
            PageTableError::UnsupportedAddressSpace {
                kind: AddressSpaceKind::Bit64Deprecated,
                bits: 36,
            }
        );
        assert_eq!(err.to_result_code(), ResultCode::KERNEL_INVALID_COMBINATION);
        assert!(err.to_string().contains("unsupported address space"));

        // 32-bit Bit32 and Bit32WithoutAlias layouts (docs/architecture.md §6.4.5).
        let mut cfg_32 = default_config(PlatformFacts::SWITCH1, DramLayout::Gb4);
        cfg_32.address_space_kind = AddressSpaceKind::Bit32;
        cfg_32.code_range = RegionBounds::new(
            GuestVAddr::new(HOS_ASLR_START_32),
            ByteLen::new(16 * 1024 * 1024),
        );
        let pt32 = KPageTable::new(cfg_32, clock.clone()).unwrap();
        assert_eq!(HOS_ASLR_START_32, 0x0020_0000);
        assert_eq!(pt32.address_limit(), HOS_VA_LIMIT_32);
        assert_eq!(pt32.aslr_region().start, GuestVAddr::new(HOS_ASLR_START_32));
        assert_eq!(
            pt32.aslr_region().size,
            ByteLen::new(HOS_VA_LIMIT_32 - HOS_ASLR_START_32)
        );
        assert_eq!(
            pt32.alias_region().start,
            GuestVAddr::new(HOS_MAP_SMALL_END_32)
        );
        assert_eq!(pt32.alias_region().size, ByteLen::new(GIB));
        assert_eq!(
            pt32.heap_region().start,
            GuestVAddr::new(HOS_MAP_SMALL_END_32 + GIB)
        );
        assert_eq!(pt32.heap_region().size, ByteLen::new(GIB));
        assert_eq!(pt32.application_memory_limit(), ByteLen::new(GIB));
        let expected_map_small = RegionBounds::new(
            GuestVAddr::new(HOS_ASLR_START_32),
            ByteLen::new(HOS_MAP_SMALL_END_32 - HOS_ASLR_START_32),
        );
        assert_eq!(pt32.stack_region(), expected_map_small);
        assert_eq!(pt32.kernel_map_region(), expected_map_small);
        assert_eq!(
            pt32.find_free_area(pt32.stack_region(), ByteLen::new(0x1_0000), GUEST_PAGE_SIZE),
            cfg_32.code_range.end()
        );
        let (inacc32, _) = pt32.query_memory(GuestVAddr::new(HOS_VA_LIMIT_32));
        assert_eq!(inacc32.state(), Some(MemoryState::Inaccessible));
        assert_eq!(inacc32.base_address, GuestVAddr::new(HOS_VA_LIMIT_32));

        let mut cfg_32_no_alias = cfg_32;
        cfg_32_no_alias.address_space_kind = AddressSpaceKind::Bit32WithoutAlias;
        let pt32_na = KPageTable::new(cfg_32_no_alias, clock.clone()).unwrap();
        assert_eq!(pt32_na.alias_region().size, ByteLen::ZERO);
        assert_eq!(
            pt32_na.heap_region().start,
            GuestVAddr::new(HOS_MAP_SMALL_END_32)
        );
        assert_eq!(pt32_na.heap_region().size, ByteLen::new(2 * GIB));
        assert_eq!(pt32_na.application_memory_limit(), ByteLen::new(2 * GIB));
        assert_eq!(pt32_na.stack_region(), expected_map_small);
        assert_eq!(pt32_na.kernel_map_region(), expected_map_small);
        // Code range past MapSmall (1 GiB) fails closed for 32-bit.
        let mut bad_code_32 = cfg_32;
        bad_code_32.code_range =
            RegionBounds::new(GuestVAddr::new(HOS_MAP_SMALL_END_32), ByteLen::new(0x1000));
        assert!(matches!(
            KPageTable::new(bad_code_32, clock.clone()),
            Err(PageTableError::InvalidCodeRange { .. })
        ));

        // 32-bit address spaces are rejected fail-closed on Switch 2 (architecture.md §6.4).
        for kind in [AddressSpaceKind::Bit32, AddressSpaceKind::Bit32WithoutAlias] {
            let mut s2_32 = default_config(PlatformFacts::SWITCH2, DramLayout::Gb12);
            s2_32.address_space_kind = kind;
            s2_32.code_range =
                RegionBounds::new(GuestVAddr::new(HOS_ASLR_START_32), ByteLen::new(0x1000));
            assert_eq!(
                KPageTable::new(s2_32, clock.clone()).unwrap_err(),
                PageTableError::UnsupportedAddressSpace { kind, bits: 32 }
            );
        }

        // Invalid (Platform, DramLayout) pairs rejected fail-closed.
        let err_s1_12 = KPageTable::new(
            default_config(PlatformFacts::SWITCH1, DramLayout::Gb12),
            clock.clone(),
        )
        .unwrap_err();
        assert_eq!(
            err_s1_12,
            PageTableError::UnsupportedDramLayout {
                platform: Platform::Switch1,
                layout: DramLayout::Gb12,
            }
        );
        let err_s2_4 = KPageTable::new(
            default_config(PlatformFacts::SWITCH2, DramLayout::Gb4),
            clock.clone(),
        )
        .unwrap_err();
        assert_eq!(
            err_s2_4,
            PageTableError::UnsupportedDramLayout {
                platform: Platform::Switch2,
                layout: DramLayout::Gb4,
            }
        );

        // max_regions == 0 and invalid code_range rejected.
        let mut zero_cap = default_config(PlatformFacts::SWITCH1, DramLayout::Gb4);
        zero_cap.max_regions = 0;
        let err_cap = KPageTable::new(zero_cap, clock.clone()).unwrap_err();
        assert_eq!(err_cap, PageTableError::InvalidMaxRegions);
        assert_eq!(err_cap.to_result_code(), ResultCode::KERNEL_INVALID_SIZE);

        let mut bad_code = default_config(PlatformFacts::SWITCH1, DramLayout::Gb4);
        bad_code.code_range = RegionBounds::new(GuestVAddr::new(0x1000), ByteLen::new(0x1000));
        let err_code = KPageTable::new(bad_code, clock).unwrap_err();
        assert_eq!(
            err_code.to_result_code(),
            ResultCode::KERNEL_INVALID_MEMORY_REGION
        );
    }

    #[test]
    fn query_memory_returns_full_free_gap_coalesced_mapped_and_inaccessible() {
        let clock = MappingEpochClock::new();
        let mut pt = KPageTable::new(
            default_config(PlatformFacts::SWITCH1, DramLayout::Gb4),
            clock,
        )
        .unwrap();
        let mut published = PublishedPageTable::new(pt.epoch());

        // Empty table: query_memory(0) and query_memory(0x1_0000) return full [0, 512 GiB) Free.
        for addr in [0_u64, 0x1_0000] {
            let (info, page) = pt.query_memory(GuestVAddr::new(addr));
            assert_eq!(info.base_address, GuestVAddr::new(0));
            assert_eq!(info.size, ByteLen::new(HOS_VA_LIMIT_39));
            assert_eq!(info.state(), Some(MemoryState::Free));
            assert_eq!(page.flags, 0);
        }

        // Map two disjoint regions A and B -> query in between returns full [A.end, B.start).
        let heap = pt.heap_region().start.get();
        let a_start = heap;
        let b_start = heap + 0x10_0000;
        map_and_commit(
            &mut pt,
            &mut published,
            a_start,
            0x1000_0000,
            0x2_0000,
            MemoryState::Normal,
            MemoryPermission::READ_WRITE,
        );
        map_and_commit(
            &mut pt,
            &mut published,
            b_start,
            0x2000_0000,
            0x1_0000,
            MemoryState::Normal,
            MemoryPermission::READ_WRITE,
        );
        let (gap, _) = pt.query_memory(GuestVAddr::new(a_start + 0x5_0000));
        assert_eq!(gap.base_address, GuestVAddr::new(a_start + 0x2_0000));
        assert_eq!(gap.size, ByteLen::new(b_start - (a_start + 0x2_0000)));
        assert_eq!(gap.state(), Some(MemoryState::Free));

        // Adjacent Normal RW with discontinuous paddr -> coalesced by query_memory.
        map_and_commit(
            &mut pt,
            &mut published,
            a_start + 0x2_0000,
            0x5000_0000,
            0x2_0000,
            MemoryState::Normal,
            MemoryPermission::READ_WRITE,
        );
        let (coalesced, _) = pt.query_memory(GuestVAddr::new(a_start + 0x1_0000));
        assert_eq!(coalesced.base_address, GuestVAddr::new(a_start));
        assert_eq!(coalesced.size, ByteLen::new(0x4_0000));
        assert_eq!(coalesced.state(), Some(MemoryState::Normal));
        assert_eq!(coalesced.permission, MemoryPermission::READ_WRITE);

        // Changing permission on the second half splits query_memory into two MemoryInfos.
        let perm_batch = pt
            .set_memory_permission(
                GuestVAddr::new(a_start + 0x2_0000),
                ByteLen::new(0x2_0000),
                MemoryPermission::READ,
            )
            .unwrap();
        assert_eq!(published.apply_batch(&perm_batch), Ok(()));

        let (left_info, _) = pt.query_memory(GuestVAddr::new(a_start));
        assert_eq!(left_info.size, ByteLen::new(0x2_0000));
        assert_eq!(left_info.permission, MemoryPermission::READ_WRITE);
        let (right_info, _) = pt.query_memory(GuestVAddr::new(a_start + 0x2_0000));
        assert_eq!(right_info.base_address, GuestVAddr::new(a_start + 0x2_0000));
        assert_eq!(right_info.size, ByteLen::new(0x2_0000));
        assert_eq!(right_info.permission, MemoryPermission::READ);

        // Out-of-bounds addresses return Inaccessible [512 GiB, 2^64) without overflow.
        for addr in [HOS_VA_LIMIT_39, u64::MAX] {
            let (inacc, _) = pt.query_memory(GuestVAddr::new(addr));
            assert_eq!(inacc.base_address, GuestVAddr::new(HOS_VA_LIMIT_39));
            assert_eq!(
                inacc.size,
                ByteLen::new(0_u64.wrapping_sub(HOS_VA_LIMIT_39))
            );
            assert_eq!(inacc.state(), Some(MemoryState::Inaccessible));
            assert_eq!(inacc.permission, MemoryPermission::NONE);
        }
    }

    #[test]
    fn pending_zero_protocol_hides_pages_until_commit_and_handles_reused_gpu_memory() {
        let clock = MappingEpochClock::new();
        let mut pt = KPageTable::new(
            default_config(PlatformFacts::SWITCH1, DramLayout::Gb4),
            clock,
        )
        .unwrap();
        let mut published = PublishedPageTable::new(pt.epoch());
        let va = pt.heap_region().start;
        let paddr = GuestPAddr::new(0x8000_0000);
        let len = ByteLen::new(0x4000);

        // Simulate a reused GPU-producer backing buffer filled with non-zero bytes.
        let mut mock_phys_ram = vec![0xA5_u8; 0x4000];

        // Step 1: reserve_fresh_pages under KernelLock.
        let res = pt
            .reserve_fresh_pages(
                va,
                paddr,
                len,
                MemoryState::Normal,
                MemoryPermission::READ_WRITE,
                KernelZeroKind::FreshAllocationZero,
            )
            .unwrap();
        assert_eq!(pt.stats().pending_zero_count, 1);

        // Overlapping reservation is blocked.
        let overlap_err = pt
            .reserve_fresh_pages(
                GuestVAddr::new(va.get() + 0x1000),
                GuestPAddr::new(0x9000_0000),
                ByteLen::new(0x1000),
                MemoryState::Normal,
                MemoryPermission::READ_WRITE,
                KernelZeroKind::FreshAllocationZero,
            )
            .unwrap_err();
        assert_eq!(
            overlap_err.to_result_code(),
            ResultCode::KERNEL_INVALID_CURRENT_MEMORY
        );

        // PendingZero is invisible to translate_va, query_memory, and PublishedPageTable.
        assert_eq!(
            pt.translate_va(va, len),
            Err(PageTableError::Unmapped { addr: va })
        );
        assert_eq!(pt.query_memory(va).0.state(), Some(MemoryState::Free));
        let mut out = Vec::new();
        assert_eq!(
            published.translate_range(va, len, &mut out),
            Err(PageTableError::Unmapped { addr: va })
        );

        // Step 2: zero physical memory OUTSIDE KernelLock.
        mock_phys_ram.fill(0);
        let receipt = ZeroedPhysicalReceipt {
            paddr: res.paddr,
            len: res.len,
            kind: res.zero_kind,
        };

        // Step 3: commit under KernelLock and publish batch.
        let batch = pt.commit_fresh_pages(res, receipt).unwrap();
        assert_eq!(pt.stats().pending_zero_count, 0);
        assert_eq!(published.apply_batch(&batch), Ok(()));
        assert_eq!(published.current_epoch(), batch.new_epoch);

        let ep = published.translate_range(va, len, &mut out).unwrap();
        assert_eq!(ep, batch.new_epoch);
        assert_eq!(
            out,
            vec![VaTranslation {
                paddr,
                len,
                permission: MemoryPermission::READ_WRITE,
                epoch: batch.new_epoch,
            }]
        );
        assert_eq!(pt.translate_va(va, len).unwrap(), out);
        assert!(mock_phys_ram.iter().all(|&b| b == 0));
    }

    #[test]
    fn heap_growth_shrink_abort_and_in_flight_exclusion() {
        let clock = MappingEpochClock::new();
        let mut pt = KPageTable::new(
            default_config(PlatformFacts::SWITCH1, DramLayout::Gb4),
            clock,
        )
        .unwrap();
        let mut published = PublishedPageTable::new(pt.epoch());
        let step = ByteLen::new(HOS_REGION_ALIGNMENT);

        // Grow heap 0 -> 2 MiB.
        let res1 = pt
            .begin_heap_growth(step, |_| Some(GuestPAddr::new(0x1000_0000)))
            .unwrap();
        assert_eq!(pt.current_heap_size(), ByteLen::ZERO);
        assert_eq!(res1.inner.zero_kind, KernelZeroKind::HeapGrowthZero);

        // While PendingZero is in flight, both shrink_heap and second begin_heap_growth fail.
        let shrink_err = pt.shrink_heap(ByteLen::ZERO).unwrap_err();
        assert_eq!(shrink_err, PageTableError::HeapOperationInFlight);
        assert_eq!(
            shrink_err.to_result_code(),
            ResultCode::KERNEL_INVALID_STATE
        );
        let second_err = pt
            .begin_heap_growth(ByteLen::new(HOS_REGION_ALIGNMENT * 2), |_| {
                Some(GuestPAddr::new(0x2000_0000))
            })
            .unwrap_err();
        assert_eq!(
            second_err,
            HeapGrowthError {
                error: PageTableError::HeapOperationInFlight,
                unmapped_paddr: None,
            }
        );

        // Mismatched receipt returns Err((reservation, PendingZeroMismatch)) without leaking.
        let bad_receipt = ZeroedPhysicalReceipt {
            paddr: GuestPAddr::new(0xDEAD_0000),
            len: res1.inner.len,
            kind: res1.inner.zero_kind,
        };
        let (returned_res, err) = pt.commit_heap_growth(res1, bad_receipt).unwrap_err();
        assert_eq!(err, PageTableError::PendingZeroMismatch);

        // Commit with valid receipt succeeds.
        let good_receipt = ZeroedPhysicalReceipt {
            paddr: returned_res.inner.paddr,
            len: returned_res.inner.len,
            kind: returned_res.inner.zero_kind,
        };
        let (out1, batch1) = pt.commit_heap_growth(returned_res, good_receipt).unwrap();
        assert_eq!(published.apply_batch(&batch1), Ok(()));
        assert_eq!(out1.old_size, ByteLen::ZERO);
        assert_eq!(out1.new_size, step);
        assert_eq!(pt.current_heap_size(), step);

        // Start a second growth 2 MiB -> 4 MiB, then abort it (zeroing failed).
        let res2 = pt
            .begin_heap_growth(ByteLen::new(HOS_REGION_ALIGNMENT * 2), |_| {
                Some(GuestPAddr::new(0x2000_0000))
            })
            .unwrap();
        assert_eq!(
            res2.inner.va,
            GuestVAddr::new(pt.heap_region().start.get() + step.get())
        );
        let epoch_before_abort = pt.epoch();
        let abort_epoch = pt.abort_heap_growth(res2).unwrap();
        assert!(abort_epoch > epoch_before_abort);
        assert_eq!(pt.current_heap_size(), step);
        assert_eq!(pt.stats().pending_zero_count, 0);

        // Grow 2 MiB -> 4 MiB and commit, then shrink back to 2 MiB (no-op shrink does not advance epoch).
        let res3 = pt
            .begin_heap_growth(ByteLen::new(HOS_REGION_ALIGNMENT * 2), |_| {
                Some(GuestPAddr::new(0x2000_0000))
            })
            .unwrap();
        let receipt3 = ZeroedPhysicalReceipt {
            paddr: res3.inner.paddr,
            len: res3.inner.len,
            kind: res3.inner.zero_kind,
        };
        let (_, batch3) = pt.commit_heap_growth(res3, receipt3).unwrap();
        assert_eq!(published.apply_batch(&batch3), Ok(()));

        let (noop_out, noop_batch) = pt
            .shrink_heap(ByteLen::new(HOS_REGION_ALIGNMENT * 2))
            .unwrap();
        assert_eq!(noop_out.epoch, batch3.new_epoch);
        assert!(noop_batch.is_none());

        let (shrink_out, shrink_batch) = pt.shrink_heap(step).unwrap();
        let shrink_batch = shrink_batch.unwrap();
        assert_eq!(published.apply_batch(&shrink_batch), Ok(()));
        assert_eq!(shrink_out.new_size, step);
        assert_eq!(pt.current_heap_size(), step);

        // Preserved first 2 MiB remains mapped; removed tail is Unmapped.
        let mut trans = Vec::new();
        assert!(
            published
                .translate_range(pt.heap_region().start, step, &mut trans)
                .is_ok()
        );
        assert_eq!(
            published.translate_range(
                GuestVAddr::new(pt.heap_region().start.get() + step.get()),
                step,
                &mut trans,
            ),
            Err(PageTableError::Unmapped {
                addr: GuestVAddr::new(pt.heap_region().start.get() + step.get())
            })
        );
    }

    #[test]
    fn map_and_unmap_memory_alias_enforce_stack_region_zero_bytes_and_validation() {
        let clock = MappingEpochClock::new();
        let mut pt = KPageTable::new(
            default_config(PlatformFacts::SWITCH1, DramLayout::Gb4),
            clock,
        )
        .unwrap();
        let mut published = PublishedPageTable::new(pt.epoch());

        let src = pt.heap_region().start;
        let other_src = GuestVAddr::new(src.get() + 0x1_0000);
        let dst = pt.stack_region().start;
        let len = ByteLen::new(0x8000);

        map_and_commit(
            &mut pt,
            &mut published,
            src.get(),
            0x3000_0000,
            len.get(),
            MemoryState::Normal,
            MemoryPermission::READ_WRITE,
        );
        map_and_commit(
            &mut pt,
            &mut published,
            other_src.get(),
            0x4000_0000,
            len.get(),
            MemoryState::Normal,
            MemoryPermission::READ_WRITE,
        );

        // dst in alias_region or heap_region MUST be rejected with KERNEL_INVALID_MEMORY_REGION.
        let ep_before = pt.epoch();
        for bad_dst in [
            pt.alias_region().start,
            GuestVAddr::new(pt.heap_region().start.get() + 0x4_0000),
        ] {
            let err = pt.map_memory_alias(bad_dst, src, len).unwrap_err();
            assert_eq!(
                err.to_result_code(),
                ResultCode::KERNEL_INVALID_MEMORY_REGION
            );
            let unmap_err = pt.unmap_memory_alias(bad_dst, src, len).unwrap_err();
            assert_eq!(
                unmap_err.to_result_code(),
                ResultCode::KERNEL_INVALID_MEMORY_REGION
            );
        }
        assert_eq!(pt.epoch(), ep_before);

        // Valid map_memory_alias into stack_region: State::Stack, 0 zeroed bytes, src locked.
        let (map_out, map_batch) = pt.map_memory_alias(dst, src, len).unwrap();
        assert_eq!(map_out.zeroed_bytes, ByteLen::ZERO);
        assert!(map_out.epoch > ep_before);
        assert_eq!(published.apply_batch(&map_batch), Ok(()));

        let (dst_info, _) = pt.query_memory(dst);
        assert_eq!(dst_info.state(), Some(MemoryState::Stack));
        assert_eq!(dst_info.permission, MemoryPermission::READ_WRITE);
        assert_eq!(dst_info.attribute, MemoryAttribute::NONE);

        let (src_info, _) = pt.query_memory(src);
        assert_eq!(src_info.permission, MemoryPermission::NONE);
        assert_eq!(src_info.attribute, MemoryAttribute::LOCKED);

        // Reprotecting locked src fails; unmapping with wrong src fails atomically.
        assert_eq!(
            pt.set_memory_permission(src, len, MemoryPermission::READ)
                .unwrap_err()
                .to_result_code(),
            ResultCode::KERNEL_INVALID_CURRENT_MEMORY
        );
        let ep_before_bad_unmap = pt.epoch();
        let wrong_src_err = pt.unmap_memory_alias(dst, other_src, len).unwrap_err();
        assert_eq!(
            wrong_src_err.to_result_code(),
            ResultCode::KERNEL_INVALID_CURRENT_MEMORY
        );
        assert_eq!(pt.epoch(), ep_before_bad_unmap);

        // Map second alias to test mismatched physical backing against a locked src.
        let dst2 = GuestVAddr::new(dst.get() + 0x1_0000);
        let (_, map_batch2) = pt.map_memory_alias(dst2, other_src, len).unwrap();
        assert_eq!(published.apply_batch(&map_batch2), Ok(()));
        let mismatch_err = pt.unmap_memory_alias(dst, other_src, len).unwrap_err();
        assert_eq!(
            mismatch_err.to_result_code(),
            ResultCode::KERNEL_INVALID_MEMORY_REGION
        );

        // Valid unmap_memory_alias restores src and removes dst with 0 zeroed bytes.
        let (unmap_out, unmap_batch) = pt.unmap_memory_alias(dst, src, len).unwrap();
        assert_eq!(unmap_out.zeroed_bytes, ByteLen::ZERO);
        assert_eq!(published.apply_batch(&unmap_batch), Ok(()));

        assert_eq!(pt.query_memory(dst).0.state(), Some(MemoryState::Free));
        let (restored, _) = pt.query_memory(src);
        assert_eq!(restored.permission, MemoryPermission::READ_WRITE);
        assert_eq!(restored.attribute, MemoryAttribute::NONE);
    }

    #[test]
    fn permissions_and_attributes_validation() {
        let clock = MappingEpochClock::new();
        let mut pt = KPageTable::new(
            default_config(PlatformFacts::SWITCH1, DramLayout::Gb4),
            clock,
        )
        .unwrap();
        let mut published = PublishedPageTable::new(pt.epoch());

        let base = pt.heap_region().start;
        map_and_commit(
            &mut pt,
            &mut published,
            base.get(),
            0x1000_0000,
            0x4000,
            MemoryState::Normal,
            MemoryPermission::READ_WRITE,
        );

        // W^X permission rejection.
        let wx = MemoryPermission::from_raw(
            MemoryPermission::READ_WRITE.raw() | MemoryPermission::EXECUTE.raw(),
        );
        assert_eq!(
            pt.set_memory_permission(base, ByteLen::new(0x1000), wx)
                .unwrap_err()
                .to_result_code(),
            ResultCode::KERNEL_INVALID_NEW_MEMORY_PERMISSION
        );

        // set_memory_attribute: invalid (value & !mask), unknown bit, clearing PERMISSION_LOCKED.
        assert_eq!(
            pt.set_memory_attribute(
                base,
                ByteLen::new(0x1000),
                MemoryAttribute::NONE,
                MemoryAttribute::UNCACHED,
            )
            .unwrap_err()
            .to_result_code(),
            ResultCode::KERNEL_INVALID_COMBINATION
        );
        assert_eq!(
            pt.set_memory_attribute(
                base,
                ByteLen::new(0x1000),
                MemoryAttribute::LOCKED,
                MemoryAttribute::LOCKED,
            )
            .unwrap_err()
            .to_result_code(),
            ResultCode::KERNEL_INVALID_COMBINATION
        );
        assert_eq!(
            pt.set_memory_attribute(
                base,
                ByteLen::new(0x1000),
                MemoryAttribute::PERMISSION_LOCKED,
                MemoryAttribute::NONE,
            )
            .unwrap_err()
            .to_result_code(),
            ResultCode::KERNEL_INVALID_COMBINATION
        );

        // Setting UNCACHED + PERMISSION_LOCKED on [base, base + 0x1000) succeeds, then blocks reprotect.
        let attr_batch = pt
            .set_memory_attribute(
                base,
                ByteLen::new(0x1000),
                MemoryAttribute::UNCACHED.with(MemoryAttribute::PERMISSION_LOCKED),
                MemoryAttribute::UNCACHED.with(MemoryAttribute::PERMISSION_LOCKED),
            )
            .unwrap();
        assert_eq!(published.apply_batch(&attr_batch), Ok(()));
        assert_eq!(
            pt.query_memory(base).0.attribute,
            MemoryAttribute::UNCACHED.with(MemoryAttribute::PERMISSION_LOCKED)
        );
        // Clearing UNCACHED while keeping PERMISSION_LOCKED works via (attr & !mask) | value.
        let clear_uncached = pt
            .set_memory_attribute(
                base,
                ByteLen::new(0x1000),
                MemoryAttribute::UNCACHED,
                MemoryAttribute::NONE,
            )
            .unwrap();
        assert_eq!(published.apply_batch(&clear_uncached), Ok(()));
        assert_eq!(
            pt.query_memory(base).0.attribute,
            MemoryAttribute::PERMISSION_LOCKED
        );
        assert_eq!(
            pt.set_memory_permission(base, ByteLen::new(0x1000), MemoryPermission::READ)
                .unwrap_err()
                .to_result_code(),
            ResultCode::KERNEL_INVALID_CURRENT_MEMORY
        );
    }

    #[test]
    fn alignment_overflow_and_capacity_limits() {
        let clock = MappingEpochClock::new();
        let mut cfg = default_config(PlatformFacts::SWITCH1, DramLayout::Gb4);
        cfg.max_regions = 2;
        let mut pt = KPageTable::new(cfg, clock).unwrap();
        let mut published = PublishedPageTable::new(pt.epoch());

        let base = pt.heap_region().start;
        map_and_commit(
            &mut pt,
            &mut published,
            base.get(),
            0x1000_0000,
            0x4000,
            MemoryState::Normal,
            MemoryPermission::READ_WRITE,
        );

        // Alignment, size == 0, and overflow rejections.
        assert_eq!(
            pt.set_memory_permission(
                GuestVAddr::new(base.get() + 1),
                ByteLen::new(0x1000),
                MemoryPermission::READ,
            )
            .unwrap_err()
            .to_result_code(),
            ResultCode::KERNEL_INVALID_ADDRESS
        );
        assert_eq!(
            pt.set_memory_permission(base, ByteLen::ZERO, MemoryPermission::READ)
                .unwrap_err()
                .to_result_code(),
            ResultCode::KERNEL_INVALID_SIZE
        );
        assert_eq!(
            pt.set_memory_permission(
                GuestVAddr::new(u64::MAX - 0xFFF),
                ByteLen::new(0x2000),
                MemoryPermission::READ,
            )
            .unwrap_err()
            .to_result_code(),
            ResultCode::KERNEL_INVALID_ADDRESS
        );

        // Split into 2 regions, then verify 3rd region is rejected atomically.
        let batch = pt
            .set_memory_permission(base, ByteLen::new(0x1000), MemoryPermission::READ)
            .unwrap();
        assert_eq!(published.apply_batch(&batch), Ok(()));

        let cap_err = pt
            .reserve_fresh_pages(
                GuestVAddr::new(base.get() + 0x1_0000),
                GuestPAddr::new(0x2000_0000),
                ByteLen::new(0x1000),
                MemoryState::Normal,
                MemoryPermission::READ_WRITE,
                KernelZeroKind::FreshAllocationZero,
            )
            .unwrap_err();
        assert_eq!(cap_err, PageTableError::CapacityExceeded { max_regions: 2 });
        assert_eq!(cap_err.to_result_code(), ResultCode::KERNEL_OUT_OF_MEMORY);
        assert_eq!(pt.stats().capacity_rejections, 1);
        assert_eq!(pt.stats().region_count, 2);
        assert_eq!(pt.stats().high_water_regions, 2);
    }

    #[test]
    fn can_contain_all_subregions_and_placement_around_code() {
        let clock = MappingEpochClock::new();
        // Place code right at HOS_ASLR_START_39 + 64 GiB so alias_region fits before code,
        // and heap_region collides with code and jumps past code_end.
        let mut cfg = default_config(PlatformFacts::SWITCH1, DramLayout::Gb4);
        cfg.code_range = RegionBounds::new(
            GuestVAddr::new(HOS_ASLR_START_39 + 64 * GIB),
            ByteLen::new(0x0040_0000),
        );
        let pt = KPageTable::new(cfg, clock.clone()).unwrap();
        assert_eq!(pt.alias_region().start, GuestVAddr::new(HOS_ASLR_START_39));
        assert!(pt.heap_region().start.get() >= cfg.code_range.end().unwrap().get());

        let page = ByteLen::new(0x1000);
        let aslr_free = GuestVAddr::new(pt.kernel_map_region().end().unwrap().get());
        assert!(pt.can_contain(pt.stack_region().start, page, MemoryState::Stack));
        assert!(pt.can_contain(pt.heap_region().start, page, MemoryState::Normal));
        assert!(pt.can_contain(pt.code_region().start, page, MemoryState::Code));
        assert!(pt.can_contain(pt.code_region().start, page, MemoryState::CodeData));
        assert!(pt.can_contain(pt.alias_region().start, page, MemoryState::Ipc));
        assert!(pt.can_contain(pt.kernel_map_region().start, page, MemoryState::ThreadLocal));
        assert!(pt.can_contain(aslr_free, page, MemoryState::AliasCode));
        assert!(pt.can_contain(aslr_free, page, MemoryState::AliasCodeData));
        assert!(pt.can_contain(aslr_free, page, MemoryState::Shared));
        assert!(pt.can_contain(pt.kernel_map_region().start, page, MemoryState::Shared));
        assert!(pt.can_contain(aslr_free, page, MemoryState::Transferred));
        assert!(pt.can_contain(aslr_free, page, MemoryState::SharedTransferred));
        assert!(pt.can_contain(aslr_free, page, MemoryState::Io));
        assert!(!pt.can_contain(pt.alias_region().start, page, MemoryState::Shared));
        assert!(!pt.can_contain(pt.heap_region().start, page, MemoryState::Shared));
        assert!(!pt.can_contain(pt.heap_region().start, page, MemoryState::Free));

        // Code range consuming 400 GiB from HOS_ASLR_START_39 leaves < 138 GiB -> OutOfAddressSpace.
        let mut huge_code = default_config(PlatformFacts::SWITCH1, DramLayout::Gb4);
        huge_code.code_range =
            RegionBounds::new(GuestVAddr::new(HOS_ASLR_START_39), ByteLen::new(400 * GIB));
        let err = KPageTable::new(huge_code, clock).unwrap_err();
        assert_eq!(
            err.to_result_code(),
            ResultCode::KERNEL_OUT_OF_ADDRESS_SPACE
        );
    }

    #[test]
    fn query_memory_left_expansion_exact_boundary_and_pending_zero_invisibility() {
        let clock = MappingEpochClock::new();
        let mut pt = KPageTable::new(
            default_config(PlatformFacts::SWITCH1, DramLayout::Gb4),
            clock,
        )
        .unwrap();
        let mut published = PublishedPageTable::new(pt.epoch());
        let base = pt.heap_region().start.get();

        // PendingZero just before two adjacent discontinuous-paddr Mapped regions.
        let _pz = pt
            .reserve_fresh_pages(
                GuestVAddr::new(base),
                GuestPAddr::new(0x0800_0000),
                ByteLen::new(0x1000),
                MemoryState::Normal,
                MemoryPermission::READ_WRITE,
                KernelZeroKind::FreshAllocationZero,
            )
            .unwrap();
        map_and_commit(
            &mut pt,
            &mut published,
            base + 0x1000,
            0x1000_0000,
            0x2000,
            MemoryState::Normal,
            MemoryPermission::READ_WRITE,
        );
        map_and_commit(
            &mut pt,
            &mut published,
            base + 0x3000,
            0x5000_0000,
            0x2000,
            MemoryState::Normal,
            MemoryPermission::READ_WRITE,
        );

        // Querying in the second region expands left to base + 0x1000 and stops before PendingZero.
        let (vis, _) = pt.query_memory(GuestVAddr::new(base + 0x4000));
        assert_eq!(vis.base_address, GuestVAddr::new(base + 0x1000));
        assert_eq!(vis.size, ByteLen::new(0x4000));

        // Querying at the exact end of the mapped region returns Free (not Mapped).
        let (after, _) = pt.query_memory(GuestVAddr::new(base + 0x5000));
        assert_eq!(after.state(), Some(MemoryState::Free));
        assert_eq!(after.base_address, GuestVAddr::new(base + 0x5000));

        // Exact VA upper boundary (HOS_VA_LIMIT_39 - 0x1000, 0x1000) is accepted; past it fails.
        let top = GuestVAddr::new(HOS_VA_LIMIT_39 - 0x1000);
        let top_res = pt
            .reserve_fresh_pages(
                top,
                GuestPAddr::new(0x6000_0000),
                ByteLen::new(0x1000),
                MemoryState::Normal,
                MemoryPermission::READ_WRITE,
                KernelZeroKind::FreshAllocationZero,
            )
            .unwrap();
        let _ = pt.abort_fresh_pages(top_res).unwrap();
        let oob = pt
            .reserve_fresh_pages(
                GuestVAddr::new(HOS_VA_LIMIT_39),
                GuestPAddr::new(0x6000_0000),
                ByteLen::new(0x1000),
                MemoryState::Normal,
                MemoryPermission::READ_WRITE,
                KernelZeroKind::FreshAllocationZero,
            )
            .unwrap_err();
        assert_eq!(
            oob.to_result_code(),
            ResultCode::KERNEL_OUT_OF_ADDRESS_SPACE
        );
    }

    #[test]
    fn alias_source_unmap_and_shrink_heap_reject_invalid_states() {
        let clock = MappingEpochClock::new();
        let mut pt = KPageTable::new(
            default_config(PlatformFacts::SWITCH1, DramLayout::Gb4),
            clock,
        )
        .unwrap();
        let mut published = PublishedPageTable::new(pt.epoch());
        let dst = pt.stack_region().start;
        let code_va = pt.code_region().start;
        let heap = pt.heap_region().start;

        // Non-aliasable state (Code) rejected as map_memory_alias source.
        map_and_commit(
            &mut pt,
            &mut published,
            code_va.get(),
            0x0100_0000,
            0x2000,
            MemoryState::Code,
            MemoryPermission::READ_EXECUTE,
        );
        assert_eq!(
            pt.map_memory_alias(dst, code_va, ByteLen::new(0x2000))
                .unwrap_err()
                .to_result_code(),
            ResultCode::KERNEL_INVALID_CURRENT_MEMORY
        );

        // Grow heap by 4 MiB so we can test alias source perms/attrs and shrink_heap on locked tail.
        let res = pt
            .begin_heap_growth(ByteLen::new(HOS_REGION_ALIGNMENT * 2), |_| {
                Some(GuestPAddr::new(0x1000_0000))
            })
            .unwrap();
        let (_, batch) = pt
            .commit_heap_growth(
                res,
                ZeroedPhysicalReceipt {
                    paddr: res.inner.paddr,
                    len: res.inner.len,
                    kind: res.inner.zero_kind,
                },
            )
            .unwrap();
        assert_eq!(published.apply_batch(&batch), Ok(()));

        // Source with READ (not RW) rejected; source with UNCACHED (not NONE) rejected.
        let _ = pt
            .set_memory_permission(heap, ByteLen::new(0x1000), MemoryPermission::READ)
            .unwrap();
        assert_eq!(
            pt.map_memory_alias(dst, heap, ByteLen::new(0x1000))
                .unwrap_err()
                .to_result_code(),
            ResultCode::KERNEL_INVALID_CURRENT_MEMORY
        );
        let unc_va = GuestVAddr::new(heap.get() + 0x1000);
        let _ = pt
            .set_memory_attribute(
                unc_va,
                ByteLen::new(0x1000),
                MemoryAttribute::UNCACHED,
                MemoryAttribute::UNCACHED,
            )
            .unwrap();
        assert_eq!(
            pt.map_memory_alias(dst, unc_va, ByteLen::new(0x1000))
                .unwrap_err()
                .to_result_code(),
            ResultCode::KERNEL_INVALID_CURRENT_MEMORY
        );

        // Aliasing a page in the heap tail locks it and prevents shrink_heap.
        let tail_va = GuestVAddr::new(heap.get() + HOS_REGION_ALIGNMENT);
        let _ = pt
            .map_memory_alias(dst, tail_va, ByteLen::new(0x1000))
            .unwrap();
        assert_eq!(
            pt.shrink_heap(ByteLen::new(HOS_REGION_ALIGNMENT))
                .unwrap_err()
                .to_result_code(),
            ResultCode::KERNEL_INVALID_CURRENT_MEMORY
        );

        // Heap growth exceeding application_memory_limit fails OutOfMemory.
        let over_limit = ByteLen::new(3286 * 1024 * 1024);
        assert_eq!(
            pt.begin_heap_growth(over_limit, |_| Some(GuestPAddr::new(0x3000_0000)))
                .unwrap_err()
                .to_result_code(),
            ResultCode::KERNEL_OUT_OF_MEMORY
        );
    }

    #[test]
    fn unmap_memory_alias_rejects_non_stack_dst_and_invalid_src() {
        let clock = MappingEpochClock::new();
        let mut pt = KPageTable::new(
            default_config(PlatformFacts::SWITCH1, DramLayout::Gb4),
            clock,
        )
        .unwrap();
        let mut published = PublishedPageTable::new(pt.epoch());
        let dst = pt.stack_region().start;
        let code_va = pt.code_region().start;
        let heap = pt.heap_region().start;

        map_and_commit(
            &mut pt,
            &mut published,
            code_va.get(),
            0x0100_0000,
            0x1000,
            MemoryState::Code,
            MemoryPermission::READ_EXECUTE,
        );
        map_and_commit(
            &mut pt,
            &mut published,
            heap.get(),
            0x1000_0000,
            0x2000,
            MemoryState::Normal,
            MemoryPermission::READ_WRITE,
        );
        let locked_src = GuestVAddr::new(heap.get() + 0x1000);
        let _ = pt
            .map_memory_alias(dst, locked_src, ByteLen::new(0x1000))
            .unwrap();

        // Unmap rejects non-Stack dst in stack_region and unlocked/wrong-state src.
        let non_stack_dst = GuestVAddr::new(dst.get() + 0x1_0000);
        map_and_commit(
            &mut pt,
            &mut published,
            non_stack_dst.get(),
            0x2000_0000,
            0x1000,
            MemoryState::Normal,
            MemoryPermission::READ_WRITE,
        );
        assert_eq!(
            pt.unmap_memory_alias(non_stack_dst, locked_src, ByteLen::new(0x1000))
                .unwrap_err()
                .to_result_code(),
            ResultCode::KERNEL_INVALID_CURRENT_MEMORY
        );
        assert_eq!(
            pt.unmap_memory_alias(dst, code_va, ByteLen::new(0x1000))
                .unwrap_err()
                .to_result_code(),
            ResultCode::KERNEL_INVALID_CURRENT_MEMORY
        );
        assert_eq!(
            pt.unmap_memory_alias(dst, heap, ByteLen::new(0x1000))
                .unwrap_err()
                .to_result_code(),
            ResultCode::KERNEL_INVALID_CURRENT_MEMORY
        );
    }

    #[test]
    fn pending_zero_receipt_and_token_mismatch_checks() {
        let clock = MappingEpochClock::new();
        let mut pt = KPageTable::new(
            default_config(PlatformFacts::SWITCH1, DramLayout::Gb4),
            clock,
        )
        .unwrap();
        let va = pt.heap_region().start;
        let res = pt
            .reserve_fresh_pages(
                va,
                GuestPAddr::new(0x1000_0000),
                ByteLen::new(0x2000),
                MemoryState::Normal,
                MemoryPermission::READ_WRITE,
                KernelZeroKind::FreshAllocationZero,
            )
            .unwrap();

        // Wrong len and wrong zero_kind in receipt are rejected and return reservation.
        let (res, err_len) = pt
            .commit_fresh_pages(
                res,
                ZeroedPhysicalReceipt {
                    paddr: res.paddr,
                    len: ByteLen::new(0x1000),
                    kind: res.zero_kind,
                },
            )
            .unwrap_err();
        assert_eq!(err_len, PageTableError::PendingZeroMismatch);

        let (res, err_kind) = pt
            .commit_fresh_pages(
                res,
                ZeroedPhysicalReceipt {
                    paddr: res.paddr,
                    len: res.len,
                    kind: KernelZeroKind::HeapGrowthZero,
                },
            )
            .unwrap_err();
        assert_eq!(err_kind, PageTableError::PendingZeroMismatch);

        // Altered reservation fields fail matches_pending_zero in abort_fresh_pages.
        let mut bad = res;
        bad.len = ByteLen::new(0x1000);
        assert_eq!(
            pt.abort_fresh_pages(bad),
            Err(PageTableError::PendingZeroMismatch)
        );
        let mut bad = res;
        bad.paddr = GuestPAddr::new(0x2000_0000);
        assert_eq!(
            pt.abort_fresh_pages(bad),
            Err(PageTableError::PendingZeroMismatch)
        );
        let mut bad = res;
        bad.state = MemoryState::CodeData;
        assert_eq!(
            pt.abort_fresh_pages(bad),
            Err(PageTableError::PendingZeroMismatch)
        );
        let mut bad = res;
        bad.permission = MemoryPermission::READ;
        assert_eq!(
            pt.abort_fresh_pages(bad),
            Err(PageTableError::PendingZeroMismatch)
        );

        // Valid abort succeeds; second abort on the removed entry fails PendingZeroMismatch.
        let _ = pt.abort_fresh_pages(res).unwrap();
        assert_eq!(
            pt.abort_fresh_pages(res),
            Err(PageTableError::PendingZeroMismatch)
        );
    }

    #[test]
    fn coalescing_splitting_translate_va_and_capacity_boundaries() {
        let clock = MappingEpochClock::new();
        let mut cfg = default_config(PlatformFacts::SWITCH1, DramLayout::Gb4);
        cfg.max_regions = 2;
        let mut pt = KPageTable::new(cfg, clock).unwrap();
        let mut published = PublishedPageTable::new(pt.epoch());
        let base = pt.heap_region().start.get();

        // Commit two adjacent contiguous runs -> internal coalescing keeps region_count == 1.
        map_and_commit(
            &mut pt,
            &mut published,
            base,
            0x1000_0000,
            0x2000,
            MemoryState::Normal,
            MemoryPermission::READ_WRITE,
        );
        map_and_commit(
            &mut pt,
            &mut published,
            base + 0x2000,
            0x1000_2000,
            0x2000,
            MemoryState::Normal,
            MemoryPermission::READ_WRITE,
        );
        assert_eq!(pt.stats().region_count, 1);

        // Middle split [base + 0x1000, base + 0x2000) needs 1 + 2 = 3 > max_regions (2) -> rejected.
        let mid_err = pt
            .set_memory_permission(
                GuestVAddr::new(base + 0x1000),
                ByteLen::new(0x1000),
                MemoryPermission::READ,
            )
            .unwrap_err();
        assert_eq!(mid_err, PageTableError::CapacityExceeded { max_regions: 2 });

        // Edge split [base, base + 0x1000) needs 1 + 1 = 2 <= max_regions (2) -> succeeds.
        let _ = pt
            .set_memory_permission(
                GuestVAddr::new(base),
                ByteLen::new(0x1000),
                MemoryPermission::READ,
            )
            .unwrap();
        assert_eq!(pt.stats().region_count, 2);

        // Verify split_at updated left.len, right.len, and right.paddr via translate_va.
        let runs = pt
            .translate_va(GuestVAddr::new(base), ByteLen::new(0x4000))
            .unwrap();
        assert_eq!(runs.len(), 2);
        assert_eq!(runs[0].paddr, GuestPAddr::new(0x1000_0000));
        assert_eq!(runs[0].len, ByteLen::new(0x1000));
        assert_eq!(runs[0].permission, MemoryPermission::READ);
        assert_eq!(runs[1].paddr, GuestPAddr::new(0x1000_1000));
        assert_eq!(runs[1].len, ByteLen::new(0x3000));
        assert_eq!(runs[1].permission, MemoryPermission::READ_WRITE);

        // Restoring permission to READ_WRITE coalesces back into 1 region (high_water stays 2).
        let _ = pt
            .set_memory_permission(
                GuestVAddr::new(base),
                ByteLen::new(0x1000),
                MemoryPermission::READ_WRITE,
            )
            .unwrap();
        assert_eq!(pt.stats().region_count, 1);
        assert_eq!(pt.stats().high_water_regions, 2);

        // Discontinuous adjacent physical backing does NOT coalesce in KPageTable or translate_va.
        map_and_commit(
            &mut pt,
            &mut published,
            base + 0x4000,
            0x2000_0000,
            0x1000,
            MemoryState::Normal,
            MemoryPermission::READ_WRITE,
        );
        assert_eq!(pt.stats().region_count, 2);
        let disc = pt
            .translate_va(GuestVAddr::new(base), ByteLen::new(0x5000))
            .unwrap();
        assert_eq!(disc.len(), 2);
        assert_eq!(disc[1].paddr, GuestPAddr::new(0x2000_0000));
    }

    #[test]
    fn boundary_edge_cases_exact_limits_pending_zero_and_multi_run_alias() {
        let clock = MappingEpochClock::new();

        // 1. Exact HOS_VA_LIMIT_39 upper placement boundary in place_region.
        let mut exact_va = default_config(PlatformFacts::SWITCH1, DramLayout::Gb4);
        exact_va.code_range = RegionBounds::new(
            GuestVAddr::new(HOS_ASLR_START_39),
            ByteLen::new(HOS_VA_LIMIT_39 - 138 * GIB - HOS_ASLR_START_39),
        );
        let exact_pt = KPageTable::new(exact_va, clock.clone()).unwrap();
        assert_eq!(
            exact_pt.kernel_map_region().end(),
            Some(GuestVAddr::new(HOS_VA_LIMIT_39))
        );

        // 2. Exact effective_limit heap growth on Switch 1 6 GiB (4916 MiB is 2 MiB-aligned).
        let mut gb6 = KPageTable::new(
            default_config(PlatformFacts::SWITCH1, DramLayout::Gb6),
            clock.clone(),
        )
        .unwrap();
        let exact_heap = ByteLen::new(4916 * 1024 * 1024);
        let gb6_res = gb6
            .begin_heap_growth(exact_heap, |_| Some(GuestPAddr::new(0x1000_0000)))
            .unwrap();
        let _ = gb6.abort_heap_growth(gb6_res).unwrap();

        // 3. Exact-boundary set_memory_permission with max_regions == 2 and two adjacent regions
        // (tests both r_end == start and r_end == end in boundary_split_growth == 0).
        let mut exact_cfg = default_config(PlatformFacts::SWITCH1, DramLayout::Gb4);
        exact_cfg.max_regions = 2;
        let mut one_pt = KPageTable::new(exact_cfg, clock).unwrap();
        let mut one_pub = PublishedPageTable::new(one_pt.epoch());
        let one_base = one_pt.heap_region().start;
        map_and_commit(
            &mut one_pt,
            &mut one_pub,
            one_base.get(),
            0x1000_0000,
            0x1000,
            MemoryState::Normal,
            MemoryPermission::READ_WRITE,
        );
        map_and_commit(
            &mut one_pt,
            &mut one_pub,
            one_base.get() + 0x1000,
            0x5000_0000,
            0x1000,
            MemoryState::Normal,
            MemoryPermission::READ_WRITE,
        );
        let _ = one_pt
            .set_memory_permission(
                GuestVAddr::new(one_base.get() + 0x1000),
                ByteLen::new(0x1000),
                MemoryPermission::READ,
            )
            .unwrap();
    }

    #[test]
    fn pending_zero_non_coalescing_and_multi_run_alias() {
        let clock = MappingEpochClock::new();
        // collect_mapped_runs on PendingZero + gap, Mapped->PendingZero non-coalescing, and multi-run alias.
        let mut pt = KPageTable::new(
            default_config(PlatformFacts::SWITCH1, DramLayout::Gb4),
            clock,
        )
        .unwrap();
        let mut published = PublishedPageTable::new(pt.epoch());
        let base = pt.heap_region().start.get();
        map_and_commit(
            &mut pt,
            &mut published,
            base,
            0x1000_0000,
            0x1000,
            MemoryState::Normal,
            MemoryPermission::READ_WRITE,
        );
        map_and_commit(
            &mut pt,
            &mut published,
            base + 0x1000,
            0x5000_0000,
            0x1000,
            MemoryState::Normal,
            MemoryPermission::READ_WRITE,
        );
        // PendingZero immediately after Mapped must not coalesce and must fail collect_mapped_runs.
        let pz = pt
            .reserve_fresh_pages(
                GuestVAddr::new(base + 0x2000),
                GuestPAddr::new(0x5000_1000),
                ByteLen::new(0x1000),
                MemoryState::Normal,
                MemoryPermission::READ_WRITE,
                KernelZeroKind::FreshAllocationZero,
            )
            .unwrap();
        assert_eq!(pt.stats().region_count, 3);
        // Trigger coalesce_range on the Mapped region immediately preceding PendingZero:
        // Mapped + PendingZero must NOT coalesce.
        let _ = pt
            .set_memory_permission(
                GuestVAddr::new(base + 0x1000),
                ByteLen::new(0x1000),
                MemoryPermission::READ_WRITE,
            )
            .unwrap();
        assert_eq!(pt.stats().region_count, 3);
        assert_eq!(
            pt.set_memory_permission(
                GuestVAddr::new(base + 0x2000),
                ByteLen::new(0x1000),
                MemoryPermission::READ,
            )
            .unwrap_err()
            .to_result_code(),
            ResultCode::KERNEL_INVALID_CURRENT_MEMORY
        );
        // Gap right after PendingZero also fails collect_mapped_runs.
        assert_eq!(
            pt.set_memory_permission(
                GuestVAddr::new(base + 0x4000),
                ByteLen::new(0x1000),
                MemoryPermission::READ,
            )
            .unwrap_err()
            .to_result_code(),
            ResultCode::KERNEL_INVALID_CURRENT_MEMORY
        );
        let _ = pt.abort_fresh_pages(pz).unwrap();

        // Multi-run (discontinuous paddr) map_memory_alias + unmap_memory_alias.
        let dst = pt.stack_region().start;
        let (_, map_b) = pt
            .map_memory_alias(dst, GuestVAddr::new(base), ByteLen::new(0x2000))
            .unwrap();
        assert_eq!(published.apply_batch(&map_b), Ok(()));
        let (_, unmap_b) = pt
            .unmap_memory_alias(dst, GuestVAddr::new(base), ByteLen::new(0x2000))
            .unwrap();
        assert_eq!(published.apply_batch(&unmap_b), Ok(()));
        assert_eq!(
            pt.query_memory(GuestVAddr::new(base)).0.permission,
            MemoryPermission::READ_WRITE
        );
    }

    #[test]
    fn set_memory_attribute_rejects_locked_alias_source_and_non_modifiable_state() {
        let clock = MappingEpochClock::new();
        let mut pt = KPageTable::new(
            default_config(PlatformFacts::SWITCH1, DramLayout::Gb4),
            clock,
        )
        .unwrap();
        let mut published = PublishedPageTable::new(pt.epoch());
        let src = pt.heap_region().start;
        let dst = pt.stack_region().start;
        let code_va = pt.code_region().start;
        let len = ByteLen::new(0x4000);

        map_and_commit(
            &mut pt,
            &mut published,
            src.get(),
            0x3000_0000,
            len.get(),
            MemoryState::Normal,
            MemoryPermission::READ_WRITE,
        );
        map_and_commit(
            &mut pt,
            &mut published,
            code_va.get(),
            0x0100_0000,
            0x1000,
            MemoryState::Code,
            MemoryPermission::READ_EXECUTE,
        );

        // Non-modifiable state (Code, attribute == NONE) fails without mutating epoch.
        let ep_before_code = pt.epoch();
        let code_err = pt
            .set_memory_attribute(
                code_va,
                ByteLen::new(0x1000),
                MemoryAttribute::UNCACHED,
                MemoryAttribute::UNCACHED,
            )
            .unwrap_err();
        assert_eq!(
            code_err.to_result_code(),
            ResultCode::KERNEL_INVALID_CURRENT_MEMORY
        );
        assert_eq!(pt.epoch(), ep_before_code);

        // Lock `src` via map_memory_alias, then verify set_memory_attribute fails for both
        // UNCACHED and PERMISSION_LOCKED without mutating state or epoch.
        let (_, map_batch) = pt.map_memory_alias(dst, src, len).unwrap();
        assert_eq!(published.apply_batch(&map_batch), Ok(()));
        let ep_locked = pt.epoch();

        for attr in [
            MemoryAttribute::UNCACHED,
            MemoryAttribute::PERMISSION_LOCKED,
        ] {
            let err = pt.set_memory_attribute(src, len, attr, attr).unwrap_err();
            assert_eq!(
                err.to_result_code(),
                ResultCode::KERNEL_INVALID_CURRENT_MEMORY
            );
        }
        assert_eq!(pt.epoch(), ep_locked);
        assert_eq!(pt.query_memory(src).0.attribute, MemoryAttribute::LOCKED);

        // Subsequent unmap_memory_alias succeeds cleanly.
        let (_, unmap_batch) = pt.unmap_memory_alias(dst, src, len).unwrap();
        assert_eq!(published.apply_batch(&unmap_batch), Ok(()));
        assert_eq!(
            pt.query_memory(src).0.permission,
            MemoryPermission::READ_WRITE
        );
        assert_eq!(pt.query_memory(src).0.attribute, MemoryAttribute::NONE);
    }

    #[test]
    fn begin_heap_growth_validates_capacity_and_free_range_before_alloc_paddr() {
        let clock = MappingEpochClock::new();
        let mut cfg = default_config(PlatformFacts::SWITCH1, DramLayout::Gb4);
        cfg.max_regions = 1;
        let mut pt = KPageTable::new(cfg, clock.clone()).unwrap();
        let mut published = PublishedPageTable::new(pt.epoch());

        // Fill the single allowed region outside heap_region so capacity is exhausted.
        let code_va = pt.code_region().start.get();
        map_and_commit(
            &mut pt,
            &mut published,
            code_va,
            0x0100_0000,
            0x1000,
            MemoryState::Code,
            MemoryPermission::READ_EXECUTE,
        );
        let mut alloc_called = false;
        let cap_err = pt
            .begin_heap_growth(ByteLen::new(HOS_REGION_ALIGNMENT), |_| {
                alloc_called = true;
                Some(GuestPAddr::new(0x1000_0000))
            })
            .unwrap_err();
        assert_eq!(
            cap_err,
            HeapGrowthError {
                error: PageTableError::CapacityExceeded { max_regions: 1 },
                unmapped_paddr: None,
            }
        );
        assert!(!alloc_called);

        // Occupied range inside heap_region also rejects before invoking alloc_paddr.
        let mut pt2 = KPageTable::new(
            default_config(PlatformFacts::SWITCH1, DramLayout::Gb4),
            clock,
        )
        .unwrap();
        let mut pub2 = PublishedPageTable::new(pt2.epoch());
        let heap_va = pt2.heap_region().start.get();
        map_and_commit(
            &mut pt2,
            &mut pub2,
            heap_va,
            0x1000_0000,
            0x1000,
            MemoryState::Normal,
            MemoryPermission::READ_WRITE,
        );
        let mut alloc_called_2 = false;
        let occ_err = pt2
            .begin_heap_growth(ByteLen::new(HOS_REGION_ALIGNMENT), |_| {
                alloc_called_2 = true;
                Some(GuestPAddr::new(0x2000_0000))
            })
            .unwrap_err();
        assert_eq!(
            occ_err.to_result_code(),
            ResultCode::KERNEL_INVALID_CURRENT_MEMORY
        );
        assert_eq!(occ_err.unmapped_paddr, None);
        assert!(!alloc_called_2);
    }

    #[test]
    fn begin_heap_growth_returns_unmapped_paddr_on_post_alloc_failure() {
        use std::error::Error as _;

        let clock = MappingEpochClock::new();
        let mut pt = KPageTable::new(
            default_config(PlatformFacts::SWITCH1, DramLayout::Gb4),
            clock,
        )
        .unwrap();
        let step = ByteLen::new(HOS_REGION_ALIGNMENT);

        // Pre-allocation failure (misaligned size) returns unmapped_paddr == None.
        let pre_err = pt
            .begin_heap_growth(ByteLen::new(0x1000), |_| Some(GuestPAddr::new(0x1000_0000)))
            .unwrap_err();
        assert_eq!(
            pre_err,
            HeapGrowthError {
                error: PageTableError::MisalignedSize {
                    size: ByteLen::new(0x1000),
                    required_align: HOS_REGION_ALIGNMENT,
                },
                unmapped_paddr: None,
            }
        );
        assert_eq!(pre_err.to_result_code(), ResultCode::KERNEL_INVALID_SIZE);
        assert!(pre_err.source().is_some());
        let pre_msg = pre_err.to_string();
        assert!(pre_msg.contains("not aligned"));
        assert!(!pre_msg.contains("unmapped_paddr"));

        // Allocator returning None produces OutOfMemory with unmapped_paddr == None.
        let oom_err = pt.begin_heap_growth(step, |_| None).unwrap_err();
        assert_eq!(oom_err.unmapped_paddr, None);
        assert_eq!(oom_err.to_result_code(), ResultCode::KERNEL_OUT_OF_MEMORY);

        // Post-allocation misaligned paddr is returned in unmapped_paddr so caller can reclaim it.
        let bad_paddr = GuestPAddr::new(0x1000_0100);
        let misaligned_err = pt.begin_heap_growth(step, |_| Some(bad_paddr)).unwrap_err();
        assert_eq!(
            misaligned_err,
            HeapGrowthError {
                error: PageTableError::MisalignedAddress {
                    addr: bad_paddr.get(),
                    required_align: viberden_types::GUEST_PAGE_SIZE,
                },
                unmapped_paddr: Some(bad_paddr),
            }
        );
        assert_eq!(
            misaligned_err.to_result_code(),
            ResultCode::KERNEL_INVALID_ADDRESS
        );
        let post_msg = misaligned_err.to_string();
        assert!(post_msg.contains("unmapped_paddr="));
        assert!(misaligned_err.source().is_some());
        assert_eq!(pt.stats().pending_zero_count, 0);
        assert_eq!(pt.current_heap_size(), ByteLen::ZERO);

        // Post-allocation physical overflow is also returned in unmapped_paddr.
        let ovf_paddr = GuestPAddr::new(u64::MAX - 0xFFF);
        let ovf_err = pt.begin_heap_growth(step, |_| Some(ovf_paddr)).unwrap_err();
        assert_eq!(
            ovf_err,
            HeapGrowthError {
                error: PageTableError::PhysicalOverflow {
                    paddr: ovf_paddr,
                    len: step,
                },
                unmapped_paddr: Some(ovf_paddr),
            }
        );
        assert_eq!(pt.stats().pending_zero_count, 0);
    }

    #[test]
    fn can_coalesce_internal_requires_matching_original_permission() {
        let base = super::VmRegion {
            len: 0x1000,
            paddr: GuestPAddr::new(0x1000_0000),
            backing: super::RegionBacking::Mapped,
            state: MemoryState::Normal,
            permission: MemoryPermission::NONE,
            original_permission: MemoryPermission::READ_WRITE,
            attribute: MemoryAttribute::LOCKED,
            ipc_count: 0,
            device_count: 0,
        };
        let matching = super::VmRegion {
            paddr: GuestPAddr::new(0x1000_1000),
            ..base
        };
        let mismatched_orig = super::VmRegion {
            paddr: GuestPAddr::new(0x1000_1000),
            original_permission: MemoryPermission::READ,
            ..base
        };
        assert!(KPageTable::can_coalesce_internal(base, matching));
        assert!(!KPageTable::can_coalesce_internal(base, mismatched_orig));
    }

    #[test]
    fn shared_memory_map_unmap_and_remap() {
        let mut pt = KPageTable::new(
            default_config(PlatformFacts::SWITCH1, DramLayout::Gb4),
            MappingEpochClock::new(),
        )
        .unwrap();
        let mut pub_pt = PublishedPageTable::new(pt.epoch());
        let va = pt.kernel_map_region().start;
        let paddr = GuestPAddr::new(0x40_0000);
        let size = ByteLen::new(0x2000);

        let epoch0 = pt.epoch();
        let map_batch = pt
            .map_shared_memory(va, paddr, size, MemoryPermission::READ_WRITE)
            .unwrap();
        assert!(map_batch.new_epoch > epoch0);
        pub_pt.apply_batch(&map_batch).unwrap();
        let (info, _) = pt.query_memory(va);
        assert_eq!(info.state(), Some(MemoryState::Shared));
        assert_eq!(info.size, size);

        // Overlapping map fails cleanly.
        assert_eq!(
            pt.map_shared_memory(va, paddr, size, MemoryPermission::READ_WRITE),
            Err(PageTableError::InvalidCurrentMemory {
                addr: va,
                len: size
            })
        );

        // Valid unmap transitions back to Free, advances epoch, and updates PublishedPageTable.
        let epoch_mapped = pt.epoch();
        let unmap_batch = pt.unmap_shared_memory(va, paddr, size).unwrap();
        assert!(unmap_batch.new_epoch > epoch_mapped);
        pub_pt.apply_batch(&unmap_batch).unwrap();
        assert_eq!(pt.query_memory(va).0.state(), Some(MemoryState::Free));
        assert!(pt.translate_va(va, size).is_err());
        assert!(pub_pt.translate_range(va, size, &mut Vec::new()).is_err());

        // Second unmap fails with InvalidCurrentMemory.
        assert_eq!(
            pt.unmap_shared_memory(va, paddr, size),
            Err(PageTableError::InvalidCurrentMemory {
                addr: va,
                len: size
            })
        );

        // Re-mapping the same VA succeeds.
        let remap_batch = pt
            .map_shared_memory(va, paddr, size, MemoryPermission::READ)
            .unwrap();
        pub_pt.apply_batch(&remap_batch).unwrap();
        let (re_info, _) = pt.query_memory(va);
        assert_eq!(re_info.state(), Some(MemoryState::Shared));
        assert_eq!(re_info.permission, MemoryPermission::READ);
    }

    #[test]
    fn shared_memory_rejects_invalid_paddr_and_partial_ranges() {
        let mut pt = KPageTable::new(
            default_config(PlatformFacts::SWITCH1, DramLayout::Gb4),
            MappingEpochClock::new(),
        )
        .unwrap();
        let va = pt.kernel_map_region().start;
        let paddr = GuestPAddr::new(0x40_0000);
        let size = ByteLen::new(0x2000);

        // Misaligned paddr and overflowing paddr fail closed on map.
        assert_eq!(
            pt.map_shared_memory(
                va,
                GuestPAddr::new(0x40_0001),
                size,
                MemoryPermission::READ_WRITE,
            ),
            Err(PageTableError::MisalignedAddress {
                addr: 0x40_0001,
                required_align: super::GUEST_PAGE_SIZE,
            })
        );
        assert_eq!(
            pt.map_shared_memory(
                va,
                GuestPAddr::new(u64::MAX - 0xFFF),
                size,
                MemoryPermission::READ_WRITE,
            ),
            Err(PageTableError::PhysicalOverflow {
                paddr: GuestPAddr::new(u64::MAX - 0xFFF),
                len: size,
            })
        );

        let _ = pt
            .map_shared_memory(va, paddr, size, MemoryPermission::READ_WRITE)
            .unwrap();
        let epoch_mapped = pt.epoch();

        // Misaligned, overflowing, mismatched paddr, and overrunning range fail without mutating.
        assert_eq!(
            pt.unmap_shared_memory(va, GuestPAddr::new(0x40_0001), size),
            Err(PageTableError::MisalignedAddress {
                addr: 0x40_0001,
                required_align: super::GUEST_PAGE_SIZE,
            })
        );
        assert_eq!(
            pt.unmap_shared_memory(va, GuestPAddr::new(u64::MAX - 0xFFF), size),
            Err(PageTableError::PhysicalOverflow {
                paddr: GuestPAddr::new(u64::MAX - 0xFFF),
                len: size,
            })
        );
        assert_eq!(
            pt.unmap_shared_memory(va, GuestPAddr::new(0x50_0000), size),
            Err(PageTableError::InvalidCurrentMemory {
                addr: va,
                len: size
            })
        );
        let shifted_va = GuestVAddr::new(va.get() + 0x1000);
        assert_eq!(
            pt.unmap_shared_memory(shifted_va, paddr, size),
            Err(PageTableError::InvalidCurrentMemory {
                addr: shifted_va,
                len: size,
            })
        );
        assert_eq!(pt.epoch(), epoch_mapped);
        assert_eq!(pt.query_memory(va).0.state(), Some(MemoryState::Shared));

        // Non-Shared region with MemoryAttribute::NONE and matching paddr must fail closed.
        let normal_va = GuestVAddr::new(va.get() + 0x10_0000);
        let normal_paddr = GuestPAddr::new(0x60_0000);
        let pending = pt
            .reserve_fresh_pages(
                normal_va,
                normal_paddr,
                size,
                MemoryState::Normal,
                MemoryPermission::READ_WRITE,
                KernelZeroKind::FreshAllocationZero,
            )
            .unwrap();
        let receipt = ZeroedPhysicalReceipt {
            paddr: pending.paddr,
            len: pending.len,
            kind: pending.zero_kind,
        };
        let _ = pt.commit_fresh_pages(pending, receipt).unwrap();
        assert_eq!(
            pt.unmap_shared_memory(normal_va, normal_paddr, size),
            Err(PageTableError::InvalidCurrentMemory {
                addr: normal_va,
                len: size,
            })
        );
    }

    #[test]
    fn map_shared_memory_rejects_disallowed_subregions() {
        let mut pt = KPageTable::new(
            default_config(PlatformFacts::SWITCH1, DramLayout::Gb4),
            MappingEpochClock::new(),
        )
        .unwrap();
        let paddr = GuestPAddr::new(0x40_0000);
        let size = ByteLen::new(0x1000);

        for forbidden_va in [
            pt.heap_region().start,
            pt.alias_region().start,
            GuestVAddr::new(HOS_ASLR_START_39 - 0x1000),
        ] {
            let err = pt
                .map_shared_memory(forbidden_va, paddr, size, MemoryPermission::READ_WRITE)
                .unwrap_err();
            assert_eq!(
                err,
                PageTableError::InvalidMemoryRegion {
                    addr: forbidden_va,
                    len: size,
                }
            );
            assert_eq!(
                err.to_result_code(),
                ResultCode::KERNEL_INVALID_MEMORY_REGION
            );
        }

        // ASLR space outside `heap_region` and `alias_region` (used by `libnx::virtmemFindAslr`)
        // is accepted for `MemoryState::Shared`.
        let aslr_va = GuestVAddr::new(pt.kernel_map_region().end().unwrap().get());
        let batch = pt
            .map_shared_memory(aslr_va, paddr, size, MemoryPermission::READ)
            .unwrap();
        assert_eq!(batch.va_updates.len(), 1);
    }

    #[test]
    fn application_memory_cap_overrides_limit_and_rejects_invalid_values() {
        let platform = PlatformFacts::SWITCH1;
        let layout = DramLayout::Gb4;
        let platform_limit = platform.application_memory_bytes(layout).unwrap();

        // Valid 2 MiB-aligned cap <= platform_limit succeeds and overrides application_memory_limit.
        let valid_cap = ByteLen::new(64 * 1024 * 1024);
        let mut cfg = default_config(platform, layout);
        cfg.application_memory_cap = Some(valid_cap);
        let pt = KPageTable::new(cfg, MappingEpochClock::new()).unwrap();
        assert_eq!(pt.application_memory_limit(), valid_cap);
        assert_eq!(pt.stats().application_memory_limit, valid_cap);

        // Largest 2 MiB-aligned cap <= platform_limit is also valid.
        let aligned_max = ByteLen::new(platform_limit.get() & !(HOS_REGION_ALIGNMENT - 1));
        cfg.application_memory_cap = Some(aligned_max);
        let pt_exact = KPageTable::new(cfg, MappingEpochClock::new()).unwrap();
        assert_eq!(pt_exact.application_memory_limit(), aligned_max);

        // Zero cap fails closed with InvalidApplicationMemoryCap -> KERNEL_INVALID_SIZE.
        cfg.application_memory_cap = Some(ByteLen::ZERO);
        let err_zero = KPageTable::new(cfg, MappingEpochClock::new()).unwrap_err();
        assert_eq!(
            err_zero,
            PageTableError::InvalidApplicationMemoryCap {
                requested: ByteLen::ZERO,
                platform_limit,
            }
        );
        assert_eq!(err_zero.to_result_code(), ResultCode::KERNEL_INVALID_SIZE);
        assert!(
            err_zero
                .to_string()
                .contains("invalid application memory cap")
        );

        // Misaligned cap (0x1000) fails closed.
        let misaligned = ByteLen::new(0x1000);
        cfg.application_memory_cap = Some(misaligned);
        let err_misaligned = KPageTable::new(cfg, MappingEpochClock::new()).unwrap_err();
        assert_eq!(
            err_misaligned,
            PageTableError::InvalidApplicationMemoryCap {
                requested: misaligned,
                platform_limit,
            }
        );
        assert_eq!(
            err_misaligned.to_result_code(),
            ResultCode::KERNEL_INVALID_SIZE
        );

        // 2 MiB-aligned cap exceeding platform_limit fails closed specifically on `cap > platform_limit`.
        let over_limit = ByteLen::new(aligned_max.get() + 2 * HOS_REGION_ALIGNMENT);
        assert!(over_limit.get().is_multiple_of(HOS_REGION_ALIGNMENT));
        assert!(over_limit > platform_limit);
        cfg.application_memory_cap = Some(over_limit);
        let err_over = KPageTable::new(cfg, MappingEpochClock::new()).unwrap_err();
        assert_eq!(
            err_over,
            PageTableError::InvalidApplicationMemoryCap {
                requested: over_limit,
                platform_limit,
            }
        );
        assert_eq!(err_over.to_result_code(), ResultCode::KERNEL_INVALID_SIZE);
    }

    #[test]
    fn shrink_heap_populates_released_physical_while_alias_and_shared_unmaps_do_not() {
        let mut pt = KPageTable::new(
            default_config(PlatformFacts::SWITCH1, DramLayout::Gb4),
            MappingEpochClock::new(),
        )
        .unwrap();
        let mut published = PublishedPageTable::new(pt.epoch());

        // Grow heap in two non-contiguous physical chunks: 2 MiB at 0x1000_0000, then +4 MiB at 0x2000_0000.
        let chunk1 = ByteLen::new(HOS_REGION_ALIGNMENT);
        let chunk2 = ByteLen::new(HOS_REGION_ALIGNMENT * 2);
        let pa1 = GuestPAddr::new(0x1000_0000);
        let pa2 = GuestPAddr::new(0x2000_0000);

        let res1 = pt.begin_heap_growth(chunk1, |_| Some(pa1)).unwrap();
        let (_, b1) = pt
            .commit_heap_growth(
                res1,
                ZeroedPhysicalReceipt {
                    paddr: pa1,
                    len: chunk1,
                    kind: KernelZeroKind::HeapGrowthZero,
                },
            )
            .unwrap();
        assert_eq!(b1.released_physical, Vec::new());
        published.apply_batch(&b1).unwrap();

        let total = ByteLen::new(chunk1.get() + chunk2.get());
        let res2 = pt.begin_heap_growth(total, |_| Some(pa2)).unwrap();
        let (_, b2) = pt
            .commit_heap_growth(
                res2,
                ZeroedPhysicalReceipt {
                    paddr: pa2,
                    len: chunk2,
                    kind: KernelZeroKind::HeapGrowthZero,
                },
            )
            .unwrap();
        assert_eq!(b2.released_physical, Vec::new());
        published.apply_batch(&b2).unwrap();

        // Map and unmap a stack alias over a page of heap -> released_physical MUST be empty.
        let alias_src = pt.heap_region().start;
        let alias_dst = pt.stack_region().start;
        let page = ByteLen::new(0x1000);
        let (_, map_alias_batch) = pt.map_memory_alias(alias_dst, alias_src, page).unwrap();
        assert_eq!(map_alias_batch.released_physical, Vec::new());
        published.apply_batch(&map_alias_batch).unwrap();

        let (_, unmap_alias_batch) = pt.unmap_memory_alias(alias_dst, alias_src, page).unwrap();
        assert_eq!(
            unmap_alias_batch.released_physical,
            Vec::new(),
            "alias unmap does not release physical ownership"
        );
        published.apply_batch(&unmap_alias_batch).unwrap();

        // Map and unmap shared memory -> released_physical MUST be empty.
        let shared_va = pt.kernel_map_region().start;
        let backing_pa = GuestPAddr::new(0x3000_0000);
        let map_shm_batch = pt
            .map_shared_memory(shared_va, backing_pa, page, MemoryPermission::READ_WRITE)
            .unwrap();
        assert_eq!(map_shm_batch.released_physical, Vec::new());
        published.apply_batch(&map_shm_batch).unwrap();

        let unmap_shm_batch = pt.unmap_shared_memory(shared_va, backing_pa, page).unwrap();
        assert_eq!(
            unmap_shm_batch.released_physical,
            Vec::new(),
            "shared memory unmap does not release physical ownership"
        );
        published.apply_batch(&unmap_shm_batch).unwrap();

        // Shrink heap all the way to 0 -> released_physical MUST contain both exact physical runs.
        let (_, shrink_opt) = pt.shrink_heap(ByteLen::ZERO).unwrap();
        let shrink_batch = shrink_opt.unwrap();
        assert_eq!(
            shrink_batch.released_physical,
            vec![(pa1, chunk1), (pa2, chunk2)]
        );
        assert_eq!(shrink_batch.released_physical, shrink_batch.physical_stamps);
    }

    #[test]
    fn overlaps_region_handles_empty_and_adjacent_boundaries() {
        use super::overlaps_region;
        let region = RegionBounds::new(GuestVAddr::new(0x10_0000), ByteLen::new(0x10_0000));
        let empty_region = RegionBounds::new(GuestVAddr::new(0x10_0000), ByteLen::ZERO);
        // Zero-size range strictly inside region and empty region straddled by range do not overlap.
        assert!(!overlaps_region(
            empty_region,
            GuestVAddr::new(0x0F_F000),
            ByteLen::new(0x2000)
        ));
        assert!(!overlaps_region(
            region,
            GuestVAddr::new(0x10_1000),
            ByteLen::ZERO
        ));
        // Adjacent before and after do not overlap.
        assert!(!overlaps_region(
            region,
            GuestVAddr::new(0x0F_F000),
            ByteLen::new(0x1000)
        ));
        assert!(!overlaps_region(
            region,
            GuestVAddr::new(0x20_0000),
            ByteLen::new(0x1000)
        ));
        // Partial overlap at start and end.
        assert!(overlaps_region(
            region,
            GuestVAddr::new(0x0F_F000),
            ByteLen::new(0x2000)
        ));
        assert!(overlaps_region(
            region,
            GuestVAddr::new(0x1F_F000),
            ByteLen::new(0x2000)
        ));
    }

    #[test]
    fn find_free_area_and_32bit_map_small_overlap_coherence() {
        let clock = MappingEpochClock::new();
        let code_start = GuestVAddr::new(HOS_ASLR_START_32 + 0x2_0000);
        let code_size = ByteLen::new(0x4_0000);
        let cfg = PageTableConfig {
            address_space_kind: AddressSpaceKind::Bit32,
            platform: PlatformFacts::SWITCH1,
            dram_layout: DramLayout::Gb4,
            code_range: RegionBounds::new(code_start, code_size),
            max_regions: DEFAULT_MAX_VM_REGIONS,
            application_memory_cap: None,
        };
        let mut pt = KPageTable::new(cfg, clock).unwrap();

        // Invalid queries fail closed.
        assert_eq!(
            pt.find_free_area(pt.stack_region(), ByteLen::ZERO, GUEST_PAGE_SIZE),
            None
        );
        assert_eq!(
            pt.find_free_area(pt.stack_region(), ByteLen::new(0x1000), 0x800),
            None
        );
        assert_eq!(
            pt.find_free_area(pt.stack_region(), ByteLen::new(0x1000), 0x3000),
            None
        );
        assert_eq!(
            pt.find_free_area(pt.stack_region(), ByteLen::new(2 * GIB), GUEST_PAGE_SIZE),
            None
        );

        // Request fitting exactly up to `code_start` (`end == code_start`) succeeds at MapSmall start.
        assert_eq!(
            pt.find_free_area(pt.stack_region(), ByteLen::new(0x2_0000), GUEST_PAGE_SIZE),
            Some(GuestVAddr::new(HOS_ASLR_START_32))
        );
        // Request fitting exact `region_end` (`end == region_end`) succeeds.
        assert_eq!(
            pt.find_free_area(
                RegionBounds::new(GuestVAddr::new(HOS_ASLR_START_32), ByteLen::new(0x1_0000)),
                ByteLen::new(0x1_0000),
                GUEST_PAGE_SIZE,
            ),
            Some(GuestVAddr::new(HOS_ASLR_START_32))
        );
        // Request too large to fit before `code_region` skips past `code_end`.
        assert_eq!(
            pt.find_free_area(pt.stack_region(), ByteLen::new(0x3_0000), GUEST_PAGE_SIZE),
            Some(GuestVAddr::new(code_start.get() + code_size.get()))
        );

        // Map code at `code_start` and a shared page at `HOS_ASLR_START_32 + 0x1_0000`, then
        // verify `find_free_area` skips both left-overlapping and interior-overlapping mappings.
        let mut published = PublishedPageTable::new(pt.epoch());
        map_and_commit(
            &mut pt,
            &mut published,
            code_start.get(),
            0x1000_0000,
            code_size.get(),
            MemoryState::Code,
            MemoryPermission::READ_EXECUTE,
        );
        let shm_batch = pt
            .map_shared_memory(
                GuestVAddr::new(HOS_ASLR_START_32 + 0x1_0000),
                GuestPAddr::new(0x1100_0000),
                ByteLen::new(0x1_0000),
                MemoryPermission::READ_WRITE,
            )
            .unwrap();
        assert_eq!(published.apply_batch(&shm_batch), Ok(()));
        // A 0x2_0000 request starting at HOS_ASLR_START_32 collides with the interior mapping at
        // +0x1_0000, then collides with `code_region` at +0x2_0000, landing at `code_end`.
        let stack_va = pt
            .find_free_area(pt.stack_region(), ByteLen::new(0x2_0000), GUEST_PAGE_SIZE)
            .unwrap();
        assert_eq!(
            stack_va,
            GuestVAddr::new(code_start.get() + code_size.get())
        );

        // A search starting inside the mapped shared page skips via the left-neighbor check.
        let left_skip = pt
            .find_free_area(
                RegionBounds::new(
                    GuestVAddr::new(HOS_ASLR_START_32 + 0x1_2000),
                    ByteLen::new(0x10_0000),
                ),
                ByteLen::new(0x1000),
                GUEST_PAGE_SIZE,
            )
            .unwrap();
        assert_eq!(
            left_skip,
            GuestVAddr::new(code_start.get() + code_size.get())
        );

        // Grow heap by 2 MiB and verify `map_memory_alias` succeeds at `stack_va` inside MapSmall,
        // while overlapping mapped `Code` fails closed with `InvalidCurrentMemory`.
        let heap_va = pt.heap_region().start;
        map_and_commit(
            &mut pt,
            &mut published,
            heap_va.get(),
            0x2000_0000,
            HOS_REGION_ALIGNMENT,
            MemoryState::Normal,
            MemoryPermission::READ_WRITE,
        );
        assert!(matches!(
            pt.map_memory_alias(code_start, heap_va, ByteLen::new(0x1000)),
            Err(PageTableError::InvalidCurrentMemory { .. })
        ));
        assert!(
            pt.map_memory_alias(stack_va, heap_va, ByteLen::new(0x1000))
                .is_ok()
        );

        // Defense-in-depth (D-A32-2-1 [D2]): external RegionBounds extending beyond
        // `self.address_limit` must be clamped to `self.address_limit`.
        let limit = pt.address_limit();
        let over_limit_region = RegionBounds::new(
            GuestVAddr::new(limit - GUEST_PAGE_SIZE),
            ByteLen::new(4 * GUEST_PAGE_SIZE),
        );
        assert_eq!(
            pt.find_free_area(
                over_limit_region,
                ByteLen::new(2 * GUEST_PAGE_SIZE),
                GUEST_PAGE_SIZE,
            ),
            None
        );
        assert_eq!(
            pt.find_free_area(
                over_limit_region,
                ByteLen::new(GUEST_PAGE_SIZE),
                GUEST_PAGE_SIZE,
            ),
            Some(GuestVAddr::new(limit - GUEST_PAGE_SIZE))
        );
    }

    #[test]
    fn map_and_unmap_physical_memory_and_transfer_memory_enforce_bounds_and_pool_limits() {
        let clock = MappingEpochClock::new();
        let mut pt = KPageTable::new(
            default_config(PlatformFacts::SWITCH1, DramLayout::Gb4),
            clock,
        )
        .unwrap();
        let mut published = PublishedPageTable::new(pt.epoch());

        let alias_va = pt.alias_region().start;
        let map_size = ByteLen::new(0x20_0000);

        // Outside alias_region fails with InvalidMemoryRegion.
        let heap_va = pt.heap_region().start;
        assert!(matches!(
            pt.validate_map_physical_memory(heap_va, map_size),
            Err(PageTableError::InvalidMemoryRegion { .. })
        ));

        // Misaligned address fails.
        assert!(matches!(
            pt.validate_map_physical_memory(
                GuestVAddr::new(alias_va.get().saturating_add(4)),
                map_size
            ),
            Err(PageTableError::MisalignedAddress { .. })
        ));

        // Exceeding application_memory_limit fails with LimitReached (KERNEL_LIMIT_REACHED).
        let over_pool = ByteLen::new(
            pt.application_memory_limit()
                .get()
                .saturating_add(GUEST_PAGE_SIZE),
        );
        let over_err = pt
            .validate_map_physical_memory(alias_va, over_pool)
            .unwrap_err();
        assert_eq!(over_err.to_result_code(), ResultCode::KERNEL_LIMIT_REACHED);

        // Unmap on empty range succeeds with None and leaves mapped_physical_memory_size at 0.
        assert_eq!(pt.unmap_physical_memory(alias_va, map_size), Ok(None));
        assert_eq!(pt.mapped_physical_memory_size(), ByteLen::ZERO);

        // Valid 3-step map_physical_memory of [alias_va, alias_va + map_size).
        let res = pt
            .begin_map_physical_memory(alias_va, map_size, |_| Some(GuestPAddr::new(0x8000_0000)))
            .unwrap();
        let receipt = ZeroedPhysicalReceipt {
            paddr: res.paddr,
            len: res.total_unmapped,
            kind: KernelZeroKind::FreshAllocationZero,
        };
        let batch = pt.commit_map_physical_memory(res, receipt).unwrap();
        published.apply_batch(&batch).unwrap();
        assert_eq!(pt.mapped_physical_memory_size(), map_size);
        assert_eq!(pt.used_memory_size(), map_size);

        // (a) Mapping fully already-mapped range succeeds with 0 additional bytes charged.
        assert_eq!(
            pt.validate_map_physical_memory(alias_va, map_size),
            Ok(ByteLen::ZERO)
        );
        assert_eq!(pt.mapped_physical_memory_size(), map_size);

        // (b) Mapping partial range [alias_va, alias_va + 2 * map_size) charges only the unmapped hole.
        let double_size = ByteLen::new(map_size.get().saturating_mul(2));
        let partial_res = pt
            .begin_map_physical_memory(alias_va, double_size, |needed| {
                assert_eq!(needed, map_size);
                Some(GuestPAddr::new(0x8100_0000))
            })
            .unwrap();
        let partial_receipt = ZeroedPhysicalReceipt {
            paddr: partial_res.paddr,
            len: partial_res.total_unmapped,
            kind: KernelZeroKind::FreshAllocationZero,
        };
        let partial_batch = pt
            .commit_map_physical_memory(partial_res, partial_receipt)
            .unwrap();
        published.apply_batch(&partial_batch).unwrap();
        assert_eq!(pt.mapped_physical_memory_size(), double_size);

        // Unmap first half, then (d) unmap across [alias_va, alias_va + 2 * map_size) refunds only
        // the remaining mapped half.
        let half_unmap = pt
            .unmap_physical_memory(alias_va, map_size)
            .unwrap()
            .unwrap();
        published.apply_batch(&half_unmap).unwrap();
        assert_eq!(pt.mapped_physical_memory_size(), map_size);

        let hole_unmap = pt
            .unmap_physical_memory(alias_va, double_size)
            .unwrap()
            .unwrap();
        published.apply_batch(&hole_unmap).unwrap();
        assert_eq!(pt.mapped_physical_memory_size(), ByteLen::ZERO);

        // TransferMemory map & unmap in ASLR region (after kernel_map_region, outside alias_region).
        let tmem_va = pt.kernel_map_region().end().unwrap();
        let tmem_runs = [VaTranslation {
            paddr: GuestPAddr::new(0x9000_0000),
            len: ByteLen::new(0x2000),
            permission: MemoryPermission::READ_WRITE,
            epoch: pt.epoch(),
        }];
        let map_batch = pt
            .map_transfer_memory(
                tmem_va,
                &tmem_runs,
                MemoryState::SharedTransferred,
                MemoryPermission::READ_WRITE,
            )
            .unwrap();
        published.apply_batch(&map_batch).unwrap();
        let (info, _) = pt.query_memory(tmem_va);
        assert_eq!(info.state(), Some(MemoryState::SharedTransferred));
        assert_eq!(info.permission, MemoryPermission::READ_WRITE);

        let unmap_batch = pt
            .unmap_transfer_memory(
                tmem_va,
                ByteLen::new(0x2000),
                MemoryState::SharedTransferred,
            )
            .unwrap();
        published.apply_batch(&unmap_batch).unwrap();
        let (free_info, _) = pt.query_memory(tmem_va);
        assert_eq!(free_info.state(), Some(MemoryState::Free));
    }

    #[test]
    fn map_transfer_memory_validates_all_runs_before_mutating_regions() {
        let mut pt = KPageTable::new(
            default_config(PlatformFacts::SWITCH1, DramLayout::Gb4),
            MappingEpochClock::new(),
        )
        .unwrap();
        let tmem_va = pt.kernel_map_region().end().unwrap();
        let epoch_before = pt.epoch();
        let regions_before = pt.stats().region_count;

        let bad_runs = [
            VaTranslation {
                paddr: GuestPAddr::new(0x9000_0000),
                len: ByteLen::new(0x1000),
                permission: MemoryPermission::READ_WRITE,
                epoch: epoch_before,
            },
            VaTranslation {
                paddr: GuestPAddr::new(0x9000_1000),
                len: ByteLen::ZERO,
                permission: MemoryPermission::READ_WRITE,
                epoch: epoch_before,
            },
        ];
        assert!(matches!(
            pt.map_transfer_memory(
                tmem_va,
                &bad_runs,
                MemoryState::Transferred,
                MemoryPermission::READ_WRITE,
            ),
            Err(PageTableError::EmptyRange)
        ));
        assert_eq!(pt.epoch(), epoch_before);
        assert_eq!(pt.stats().region_count, regions_before);
        assert_eq!(pt.query_memory(tmem_va).0.state(), Some(MemoryState::Free));

        let unaligned_paddr = [VaTranslation {
            paddr: GuestPAddr::new(0x9000_0800),
            len: ByteLen::new(0x1000),
            permission: MemoryPermission::READ_WRITE,
            epoch: epoch_before,
        }];
        assert!(matches!(
            pt.map_transfer_memory(
                tmem_va,
                &unaligned_paddr,
                MemoryState::Transferred,
                MemoryPermission::READ_WRITE,
            ),
            Err(PageTableError::PhysicalOverflow { .. })
        ));
        assert_eq!(pt.epoch(), epoch_before);

        let overflow_paddr = [VaTranslation {
            paddr: GuestPAddr::new(u64::MAX - 0xFFF),
            len: ByteLen::new(0x2000),
            permission: MemoryPermission::READ_WRITE,
            epoch: epoch_before,
        }];
        assert!(matches!(
            pt.map_transfer_memory(
                tmem_va,
                &overflow_paddr,
                MemoryState::Transferred,
                MemoryPermission::READ_WRITE,
            ),
            Err(PageTableError::PhysicalOverflow { .. })
        ));
        assert_eq!(pt.epoch(), epoch_before);
    }

    #[test]
    fn map_physical_memory_skips_locked_mapped_entries_and_rejects_pending_zero() {
        let mut pt = KPageTable::new(
            default_config(PlatformFacts::SWITCH1, DramLayout::Gb4),
            MappingEpochClock::new(),
        )
        .unwrap();
        let mut published = PublishedPageTable::new(pt.epoch());
        let alias_va = pt.alias_region().start;
        let page = ByteLen::new(GUEST_PAGE_SIZE);

        // Map page 0 in alias_region, then lock it (e.g. via TransferMemory).
        let resv = pt
            .begin_map_physical_memory(alias_va, page, |_| Some(GuestPAddr::new(0x8000_0000)))
            .unwrap();
        let receipt = ZeroedPhysicalReceipt {
            paddr: resv.paddr,
            len: resv.total_unmapped,
            kind: KernelZeroKind::FreshAllocationZero,
        };
        let batch = pt.commit_map_physical_memory(resv, receipt).unwrap();
        published.apply_batch(&batch).unwrap();
        let lock_batch = pt
            .lock_transfer_memory_source(alias_va, page, MemoryPermission::READ)
            .unwrap();
        published.apply_batch(&lock_batch).unwrap();

        // MapPhysicalMemory over [alias_va, alias_va + 2*page) must skip the LOCKED page 0
        // and only report page 1 (GUEST_PAGE_SIZE) as unmapped.
        let two_pages = ByteLen::new(GUEST_PAGE_SIZE * 2);
        assert_eq!(
            pt.validate_map_physical_memory(alias_va, two_pages)
                .unwrap(),
            page
        );

        // PendingZero reservation in the range must still be rejected.
        let page2_va = GuestVAddr::new(alias_va.get() + GUEST_PAGE_SIZE * 2);
        let _pending = pt
            .begin_map_physical_memory(page2_va, page, |_| Some(GuestPAddr::new(0x8000_2000)))
            .unwrap();
        assert!(matches!(
            pt.validate_map_physical_memory(alias_va, ByteLen::new(GUEST_PAGE_SIZE * 3)),
            Err(PageTableError::InvalidCurrentMemory { .. })
        ));
    }

    #[test]
    fn validate_mapped_permission_checks_contiguity_permissions_pending_zero_and_overflow() {
        let mut pt = KPageTable::new(
            default_config(PlatformFacts::SWITCH1, DramLayout::Gb4),
            MappingEpochClock::new(),
        )
        .unwrap();
        assert!(!pt.has_mapped_regions());

        let base = pt.heap_region().start;
        let page = ByteLen::new(GUEST_PAGE_SIZE);
        // Map page 0 as READ_WRITE and page 1 as READ only.
        let r0 = pt
            .reserve_fresh_pages(
                base,
                GuestPAddr::new(0x8000_0000),
                page,
                MemoryState::Normal,
                MemoryPermission::READ_WRITE,
                KernelZeroKind::HeapGrowthZero,
            )
            .unwrap();
        // While PendingZero, has_mapped_regions is still false and validation rejects.
        assert!(!pt.has_mapped_regions());
        assert!(matches!(
            pt.validate_mapped_permission(base, page, MemoryPermission::READ),
            Err(PageTableError::InvalidCurrentMemory { .. })
        ));
        pt.commit_fresh_pages(
            r0,
            ZeroedPhysicalReceipt {
                paddr: GuestPAddr::new(0x8000_0000),
                len: page,
                kind: KernelZeroKind::HeapGrowthZero,
            },
        )
        .unwrap();
        assert!(pt.has_mapped_regions());

        let page1 = GuestVAddr::new(base.get() + GUEST_PAGE_SIZE);
        let r1 = pt
            .reserve_fresh_pages(
                page1,
                GuestPAddr::new(0x8000_1000),
                page,
                MemoryState::Normal,
                MemoryPermission::READ,
                KernelZeroKind::HeapGrowthZero,
            )
            .unwrap();
        pt.commit_fresh_pages(
            r1,
            ZeroedPhysicalReceipt {
                paddr: GuestPAddr::new(0x8000_1000),
                len: page,
                kind: KernelZeroKind::HeapGrowthZero,
            },
        )
        .unwrap();

        // Unaligned sub-range spanning page 0 (RW) into page 1 (RO): READ ok, WRITE rejected.
        let span_va = GuestVAddr::new(base.get() + 0x123);
        let span_len = ByteLen::new(GUEST_PAGE_SIZE);
        assert!(
            pt.validate_mapped_permission(span_va, span_len, MemoryPermission::READ)
                .is_ok()
        );
        assert!(matches!(
            pt.validate_mapped_permission(span_va, span_len, MemoryPermission::WRITE),
            Err(PageTableError::InvalidCurrentMemory { .. })
        ));
        // Unaligned WRITE wholly inside page 0 succeeds.
        assert!(
            pt.validate_mapped_permission(
                span_va,
                ByteLen::new(GUEST_PAGE_SIZE - 0x123),
                MemoryPermission::WRITE,
            )
            .is_ok()
        );
        // Extending 1 byte past page 1 into unmapped space fails.
        assert!(matches!(
            pt.validate_mapped_permission(
                base,
                ByteLen::new(GUEST_PAGE_SIZE * 2 + 1),
                MemoryPermission::READ,
            ),
            Err(PageTableError::InvalidCurrentMemory { .. })
        ));
        // Overflow & past address_limit fail closed.
        assert!(matches!(
            pt.validate_mapped_permission(
                GuestVAddr::new(u64::MAX - 8),
                ByteLen::new(16),
                MemoryPermission::READ,
            ),
            Err(PageTableError::AddressOverflow { .. })
        ));
        assert!(matches!(
            pt.validate_mapped_permission(
                GuestVAddr::new(pt.address_limit()),
                ByteLen::new(1),
                MemoryPermission::READ,
            ),
            Err(PageTableError::InvalidCurrentMemory { .. })
        ));
        // Zero-length within or at exact address_limit succeeds; past address_limit fails closed.
        assert!(
            pt.validate_mapped_permission(base, ByteLen::ZERO, MemoryPermission::WRITE)
                .is_ok()
        );
        assert!(
            pt.validate_mapped_permission(
                GuestVAddr::new(pt.address_limit()),
                ByteLen::ZERO,
                MemoryPermission::READ,
            )
            .is_ok()
        );
        assert!(matches!(
            pt.validate_mapped_permission(
                GuestVAddr::new(pt.address_limit() + 1),
                ByteLen::ZERO,
                MemoryPermission::READ,
            ),
            Err(PageTableError::InvalidCurrentMemory { .. })
        ));
    }
}
