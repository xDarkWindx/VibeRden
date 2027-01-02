//! Horizon OS `nvdrv` / `nvdrv:a` / `nvdrv:s` / `nvdrv:t` pure Layer 1 service
//! (`#![forbid(unsafe_code)]`).
//!
//! Implements `nvdrv::INvDrvServices` and the Tegra X1 character devices required for Phase 1
//! homebrew, Switch 1 GPU, and multimedia initialization:
//! - `/dev/nvmap` (group `0x01`)
//! - `/dev/nvhost-ctrl` (group `0x00`)
//! - `/dev/nvhost-ctrl-gpu` (group `'G'` = `0x47`)
//! - `/dev/nvhost-as-gpu` (group `'A'` = `0x41`)
//! - `/dev/nvhost-gpu` (groups `0x00`, `'H'` = `0x48`, `'G'` = `0x47`)
//! - `/dev/nvhost-nvdec`, `/dev/nvhost-nvdec1`, `/dev/nvhost-vic` (groups `0x00`, `'H'` = `0x48`)

mod host1x_ahead;

use std::collections::{BTreeMap, VecDeque};
use std::fmt;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, MutexGuard};
use std::time::{Duration, Instant};

use viberden_hw_spec::GPU_TICKS_PER_SYSTEM_TICK;
use viberden_memory_model::GuestMemoryAccess;
use viberden_state::{SaveState, StateError, StateReader, StateWriter};
use viberden_types::{GuestVAddr, KernelObjectHandle, WriterId};
use viberden_video_core::host1x::{Host1xMemory, Host1xVideoEngine, Host1xVideoError};

use self::host1x_ahead::{Host1xAhead, Host1xJob, Host1xQueue};
use crate::guest_report::NvdrvCallEvent;
use crate::ipc::{
    IpcContext, IpcRequest, IpcResponse, MAX_BUFFER_COPY_BYTES_PER_DESC,
    MAX_BUFFER_COPY_BYTES_TOTAL, OutObject, ServiceCmdMeta, ServiceCmdStatus, ServiceHandler,
};
use crate::result::ResultCode;
use crate::services::graphics_supervisor::VideoFrameSink;
use crate::services::nvdec::{
    FailClosedNvdecSink, FailClosedVicSink, NullNvdecMemory, NvdecCodecId, NvdecDecodeRequest,
    NvdecError, NvdecMemoryAccess, NvdecVideoSink, VicExecuteRequest, VicVideoSink, nvdec_method,
    vic_method,
};

/// Invalid file descriptor sentinel returned by `nvdrv::Open` on failure.
pub const INVALID_NVDRV_FD: i32 = -1;
/// Number of Host1x hardware syncpoint slots on Tegra X1.
pub const MAX_SYNCPOINTS: usize = 192;
/// Maximum concurrent `/dev/nvhost-ctrl` syncpoint wait events.
pub const MAX_NV_EVENTS: usize = 64;
/// Standard 4 KiB page size used by `nvmap` and `/dev/nvhost-as-gpu`.
pub const NVDRV_PAGE_SIZE: u64 = 0x1000;

const DEFAULT_BIG_PAGE_SIZE: u32 = 0x2_0000;
const SUPPORTED_BIG_PAGE_SIZES: u32 = 0x3_0000;
const VA_START_SHIFT: u32 = 10;
const DEFAULT_VA_SPLIT: u64 = 1u64 << 34;
const DEFAULT_VA_RANGE: u64 = 1u64 << 37;
const NATIVE_VA_START: u64 = 0x800_0000;
const NATIVE_VA_SPLIT: u64 = 3u64 << 38;
const NATIVE_VA_RANGE: u64 = 1u64 << 40;
const SMALL_PAGE_BITS: u32 = 12;

/// Validates a Switch 2 small-pages-only shared `/dev/nvhost-as-gpu` view against its parent AS.
#[expect(
    clippy::too_many_arguments,
    reason = "compares every field of the request against its parent"
)]
const fn is_supported_native_as_view(
    flags: u32,
    big_page_size: u32,
    reserved: u32,
    req_start: u64,
    req_split: u64,
    req_end: u64,
    parent_start: u64,
    parent_split: u64,
) -> bool {
    let small_pages_only = (flags == 5 && req_split == 0) || (flags == 0 && req_split == req_end);
    small_pages_only
        && big_page_size == 0x1000
        && reserved == 0
        && req_start >= parent_start
        && req_start < req_end
        && req_end <= parent_split
        && req_start.is_multiple_of(0x1000)
        && req_end.is_multiple_of(0x1000)
}

const MAPPING_FLAG_FIXED: u32 = 1;
const MAPPING_FLAG_SPARSE: u32 = 1 << 1;
const MAPPING_FLAG_REMAP: u32 = 1 << 8;

const SUBMIT_FLAG_FENCE_WAIT: u32 = 1;
const SUBMIT_FLAG_FENCE_INCREMENT: u32 = 1 << 1;

const MAX_MULTIMEDIA_MAP_ENTRIES: usize = 64;
const MAX_MULTIMEDIA_SUBMIT_ITEMS: usize = 64;
const MAX_MULTIMEDIA_CMDBUF_WORDS: u32 = 1_048_576;
const MULTIMEDIA_IOVA_BASE: u32 = 0x1000_0000;
const NVDEC_NOMINAL_CLK_RATE_HZ: u32 = 614_400_000;
const HOST1X_CLASS_CONTROL: u32 = 0x01;
const HOST1X_CLASS_VIC: u32 = 0x5D;
const HOST1X_CLASS_NVDEC: u32 = 0xF0;
const CONTROL_METHOD_INC_SYNCPT: u32 = 0x00;
const CONTROL_METHOD_WAIT_SYNCPT: u32 = 0x08;
const CONTROL_METHOD_LOAD_SYNCPT_PAYLOAD_32: u32 = 0x4E;
const CONTROL_METHOD_WAIT_SYNCPT_32: u32 = 0x50;
const THI_METHOD_INC_SYNCPT: u32 = 0x00;
const THI_METHOD_SET_METHOD0: u32 = 0x10;
const THI_METHOD_SET_METHOD1: u32 = 0x11;
const SUBMIT_FLAG_INCREMENT_VALUE: u32 = 1 << 8;

const GPU_CHAR_STRUCT_SIZE: usize = 0xA0;
const GPU_CHAR_PACKET_SIZE: usize = 0x10 + GPU_CHAR_STRUCT_SIZE;
/// Byte size of the Switch 2 native `NVGPU_GPU_IOCTL_GET_CHARACTERISTICS` structure (`0xD0`).
pub const NATIVE_GPU_CHAR_SIZE: usize = 0xD0;
/// Byte size of the extended Switch 2 native GPU characteristics structure (`0xD8`).
pub const EXTENDED_NATIVE_GPU_CHAR_SIZE: usize = 0xD8;
/// Maximum subcontext count per TSG on Switch 2 GA10B (`64`).
pub const NATIVE_GPU_SUBCONTEXT_COUNT: u32 = 64;
/// Byte size of one Switch 2 `NativeSparseRemapEntry` (`40`).
pub const NATIVE_REMAP_ENTRY_SIZE: usize = 40;
/// Maximum entries per `NativeRemap` batch (`65536`).
pub const MAX_NATIVE_REMAP_ENTRIES: usize = 65_536;
const VA_REGION_SIZE: usize = 24;
const GET_VA_REGIONS_SIZE: usize = 16 + VA_REGION_SIZE * 2;
const REMAP_ENTRY_SIZE: usize = 20;
const GPFIFO_ENTRY_SIZE: u64 = 8;
const MAX_GPFIFO_ENTRIES_PER_SUBMIT: usize = 65_536;

/// Selected Turing/Ampere native PTE kind pair returned by [`select_native_memory_kind`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct NativeMemoryKind {
    /// Backend Tegra/Maxwell-equivalent PTE kind byte.
    pub backend: u8,
    /// Selected native Turing/Ampere kind byte echoed back to the SDK.
    pub selected: u8,
}

/// Decodes a Turing/Ampere native PTE kind pair `(requested, fallback)` into `(backend, selected)`.
///
/// Mirrors `Vibeden/src/core/hle/service/nvdrv/devices/native_gpu_kind.h`.
#[must_use]
pub const fn select_native_memory_kind(requested: u8, fallback: u8) -> Option<NativeMemoryKind> {
    if requested == fallback {
        let backend = match requested {
            0x00 => 0x00,        // PITCH
            0x01 => 0x01,        // Z16
            0x03 => 0xD0,        // S8Z24
            0x04 => 0xE6,        // ZF32_X24S8
            0x06 | 0x0F => 0xFE, // GENERIC_16BX2
            _ => return None,
        };
        return Some(NativeMemoryKind {
            backend,
            selected: requested,
        });
    }
    match (requested, fallback) {
        (0x08 | 0x09, 0x06) => Some(NativeMemoryKind {
            backend: 0xFE,
            selected: 0x06,
        }),
        (0x0B, 0x01) => Some(NativeMemoryKind {
            backend: 0x01,
            selected: 0x01,
        }),
        (0x0C, 0x03) => Some(NativeMemoryKind {
            backend: 0xD0,
            selected: 0x03,
        }),
        (0x0D, 0x04) => Some(NativeMemoryKind {
            backend: 0xE6,
            selected: 0x04,
        }),
        _ => None,
    }
}

/// 40-byte Switch 2 `/dev/nvhost-as-gpu` `NativeRemap` (cmd `0x0D`) entry.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct NativeSparseRemapEntry {
    /// Remap flags (`0x1000` = 4 KiB, `0x2000` = 64 KiB, `0x4000` = 128 KiB, `0x0004` = cacheable).
    pub flags: u32,
    /// Requested Turing/Ampere PTE kind (`0xFFFF` means use `fallback_kind`).
    pub kind: u16,
    /// Uncompressed fallback PTE kind (written back with selected kind on success).
    pub fallback_kind: u16,
    /// `/dev/nvmap` handle (`0` = unmap back to sparse).
    pub handle: u32,
    /// Reserved (must be `0`).
    pub reserved: u32,
    /// Offset in source `nvmap` handle in page units.
    pub source_pages: u64,
    /// Destination GPU VA in page units.
    pub destination_pages: u64,
    /// Number of pages to remap.
    pub pages: u64,
}

impl NativeSparseRemapEntry {
    /// Decodes a 40-byte little-endian `NativeSparseRemapEntry`.
    #[must_use]
    pub fn decode(bytes: &[u8]) -> Option<Self> {
        if bytes.len() < NATIVE_REMAP_ENTRY_SIZE {
            return None;
        }
        Some(Self {
            flags: get_u32_le(bytes, 0),
            kind: u16::from_le_bytes([*bytes.get(4)?, *bytes.get(5)?]),
            fallback_kind: u16::from_le_bytes([*bytes.get(6)?, *bytes.get(7)?]),
            handle: get_u32_le(bytes, 8),
            reserved: get_u32_le(bytes, 12),
            source_pages: get_u64_le(bytes, 16),
            destination_pages: get_u64_le(bytes, 24),
            pages: get_u64_le(bytes, 32),
        })
    }

    /// Encodes this entry into 40 little-endian bytes.
    #[must_use]
    pub fn encode(self) -> [u8; NATIVE_REMAP_ENTRY_SIZE] {
        let mut out = [0u8; NATIVE_REMAP_ENTRY_SIZE];
        put_u32_le(&mut out, 0, self.flags);
        if let Some(dst) = out.get_mut(4..6) {
            dst.copy_from_slice(&self.kind.to_le_bytes());
        }
        if let Some(dst) = out.get_mut(6..8) {
            dst.copy_from_slice(&self.fallback_kind.to_le_bytes());
        }
        put_u32_le(&mut out, 8, self.handle);
        put_u32_le(&mut out, 12, self.reserved);
        put_u64_le(&mut out, 16, self.source_pages);
        put_u64_le(&mut out, 24, self.destination_pages);
        put_u64_le(&mut out, 32, self.pages);
        out
    }
}

/// Validated byte-range representation of a [`NativeSparseRemapEntry`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct NativeSparseRange {
    /// Destination GPU virtual address.
    pub address: u64,
    /// Byte length of the remap range.
    pub size: u64,
    /// Byte offset inside the backing `nvmap` handle (`0` when unmapping).
    pub source_offset: u64,
    /// `/dev/nvmap` handle ID (`0` = unmap to sparse).
    pub handle: u32,
}

/// Validates and decodes a [`NativeSparseRemapEntry`] into byte coordinates.
#[must_use]
pub const fn decode_native_sparse_remap(
    entry: NativeSparseRemapEntry,
) -> Option<NativeSparseRange> {
    let page_flags = entry.flags & 0x7000;
    if entry.reserved != 0 || (entry.flags & !0xF004_u32) != 0 || !page_flags.is_power_of_two() {
        return None;
    }
    let shift: u32 = match page_flags {
        0x1000 => 12,
        0x2000 => 16,
        0x4000 => 17,
        _ => return None,
    };
    let limit = u64::MAX >> shift;
    if entry.pages == 0
        || entry.pages > limit
        || entry.source_pages > limit
        || entry.destination_pages > limit
    {
        return None;
    }
    let size = entry.pages << shift;
    let address = entry.destination_pages << shift;
    let source = entry.source_pages << shift;
    if address.checked_add(size).is_none()
        || source.checked_add(size).is_none()
        || (entry.handle == 0 && source != 0)
    {
        return None;
    }
    Some(NativeSparseRange {
        address,
        size,
        source_offset: source,
        handle: entry.handle,
    })
}

/// Maps a Switch 2 Ampere/Turing engine class number to its `ctx_objs` slot index.
#[must_use]
pub const fn native_gpu_context_slot(class_num: u32) -> Option<usize> {
    match class_num {
        0xC797 => Some(1), // Ampere 3D
        0xC7C0 => Some(2), // Ampere Compute
        0xC7B5 => Some(4), // Ampere DMA Copy
        0xC56F => Some(5), // Turing/Ampere GPFIFO
        _ => None,
    }
}

/// Updates SM/SPA version and channel interface level in a Switch 2 native characteristics buffer.
pub fn apply_native_gpu_profile(characteristics: &mut [u8], profile: u32) -> bool {
    if (profile != 0x807 && profile != 0x808) || characteristics.len() < 0x78 {
        return false;
    }
    put_u32_le(characteristics, 0x3C, profile);
    put_u32_le(characteristics, 0x40, profile);
    let channel_level: u16 = if profile == 0x808 { 0x1F } else { 0x1D };
    if let Some(dst) = characteristics.get_mut(0x76..0x78) {
        dst.copy_from_slice(&channel_level.to_le_bytes());
    }
    true
}

/// Builds the Switch 2 GA10B native GPU characteristics payload (`0xD0` or `0xD8` bytes).
#[must_use]
pub fn build_native_gpu_characteristics(extended: bool, profile: Option<u32>) -> Vec<u8> {
    let size = if extended {
        EXTENDED_NATIVE_GPU_CHAR_SIZE
    } else {
        NATIVE_GPU_CHAR_SIZE
    };
    let legacy = build_gpu_characteristics_struct();
    let mut out = vec![0u8; size];
    if let (Some(dst), Some(src)) = (out.get_mut(0..0x70), legacy.get(0..0x70)) {
        dst.copy_from_slice(src);
    }
    put_u32_le(&mut out, 0x00, 0x170); // GA10B arch
    put_u32_le(&mut out, 0x04, 0x0E); // GA10B impl
    let default_sm = if extended { 0x808 } else { 0x807 };
    put_u32_le(&mut out, 0x3C, default_sm);
    put_u32_le(&mut out, 0x40, default_sm);
    put_u32_le(&mut out, 0x28, 0x1000); // big_page_size = 4 KiB preferred
    let avail_pages = (get_u32_le(&legacy, 0x34) & 0x1_0000) | 0x1000;
    put_u32_le(&mut out, 0x34, avail_pages);
    let legacy_flags = get_u64_le(&legacy, 0x50);
    let native_flags = legacy_flags
        | (1u64 << 8)
        | (1u64 << 22)
        | (1u64 << 26)
        | (1u64 << 34)
        | (1u64 << 35)
        | (0xFu64 << 40);
    put_u64_le(&mut out, 0x50, native_flags);

    let channel_level: i16 = if extended { 0x1F } else { 0x1D };
    let levels: [i16; 9] = [0x1C, 0x0B, -1, channel_level, 0x14, 0, 0, 0, 0];
    for (idx, level) in levels.iter().enumerate() {
        let off = 0x70_usize.saturating_add(idx.saturating_mul(2));
        if let Some(dst) = out.get_mut(off..off.saturating_add(2)) {
            dst.copy_from_slice(&level.to_le_bytes());
        }
    }
    put_u32_le(&mut out, 0xB4, NATIVE_GPU_SUBCONTEXT_COUNT);
    if let Some(prof) = profile {
        let _ = apply_native_gpu_profile(&mut out, prof);
    }
    out
}

/// Static command table for `nvdrv::INvDrvServices` (matches `hos_catalog` 1:1).
pub const NVDRV_COMMANDS: &[ServiceCmdMeta] = &[
    ServiceCmdMeta {
        cmd_id: 0,
        name: "Open",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 1,
        name: "Ioctl",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 2,
        name: "Close",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 3,
        name: "Initialize",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 4,
        name: "QueryEvent",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 6,
        name: "GetStatus",
        status: ServiceCmdStatus::StubOk,
    },
    ServiceCmdMeta {
        cmd_id: 8,
        name: "SetAruid",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 9,
        name: "DumpGraphicsMemoryInfo",
        status: ServiceCmdStatus::StubOk,
    },
    ServiceCmdMeta {
        cmd_id: 11,
        name: "Ioctl2",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 12,
        name: "Ioctl3",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 13,
        name: "SetGraphicsFirmwareMemoryMarginEnabled",
        status: ServiceCmdStatus::StubOk,
    },
];

/// Nvidia driver status codes returned in `nvdrv` IPC payloads.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u32)]
#[derive(viberden_state::SaveState)]
pub enum NvResult {
    /// Operation succeeded.
    Success = 0x0,
    /// Operation is not implemented.
    NotImplemented = 0x1,
    /// Operation is not supported.
    NotSupported = 0x2,
    /// `nvdrv` session has not been initialized yet.
    NotInitialized = 0x3,
    /// Invalid parameter supplied by guest.
    BadParameter = 0x4,
    /// Wait timed out.
    Timeout = 0x5,
    /// Out of memory or VA space.
    InsufficientMemory = 0x6,
    /// Attempted write to read-only attribute.
    ReadOnlyAttribute = 0x7,
    /// Device or object is in an invalid state for the operation.
    InvalidState = 0x8,
    /// Invalid address supplied.
    InvalidAddress = 0x9,
    /// Invalid buffer or structure size.
    InvalidSize = 0xA,
    /// Invalid value supplied.
    BadValue = 0xB,
    /// Resource is already allocated.
    AlreadyAllocated = 0xD,
    /// Resource is busy.
    Busy = 0xE,
    /// Generic resource error.
    ResourceError = 0xF,
    /// Element count mismatch.
    CountMismatch = 0x10,
    /// Numeric or table overflow.
    OverFlow = 0x11,
    /// Character device open/close failure.
    FileOperationFailed = 0x3_0003,
    /// Configuration variable not found.
    ConfigVarNotFound = 0x3_0006,
    /// Generic ioctl failure.
    IoctlFailed = 0x3_000F,
    /// Access denied.
    AccessDenied = 0x3_0010,
    /// Device not found.
    DeviceNotFound = 0x3_0011,
    /// File descriptor not found.
    FileNotFound = 0x3_0013,
}

impl NvResult {
    /// Returns the raw `u32` wire value.
    #[must_use]
    pub const fn as_u32(self) -> u32 {
        self as u32
    }

    /// Encodes this result code as 4 little-endian bytes.
    #[must_use]
    pub const fn to_le_bytes(self) -> [u8; 4] {
        (self as u32).to_le_bytes()
    }
}

/// Decoded Linux/HOS `ioctl` command word.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Ioctl {
    /// Raw 32-bit ioctl code.
    pub raw: u32,
    /// Command number (bits `0..=7`).
    pub cmd: u8,
    /// Device group / magic byte (bits `8..=15`).
    pub group: u8,
    /// Parameter length in bytes (bits `16..=29`).
    pub length: u16,
    /// Whether the ioctl reads input from guest (bit `30`).
    pub is_in: bool,
    /// Whether the ioctl writes output back to guest (bit `31`).
    pub is_out: bool,
}

impl Ioctl {
    /// Decodes a raw 32-bit `ioctl` command word.
    #[must_use]
    pub const fn decode(raw: u32) -> Self {
        let [cmd, group, b2, b3] = raw.to_le_bytes();
        let length = u16::from_le_bytes([b2, b3 & 0x3F]);
        Self {
            raw,
            cmd,
            group,
            length,
            is_in: (raw & (1u32 << 30)) != 0,
            is_out: (raw & (1u32 << 31)) != 0,
        }
    }
}

/// Metadata for a single `/dev/nvmap` handle.
#[derive(Debug, Clone, PartialEq, Eq, viberden_state::SaveState)]
pub struct NvMapHandle {
    /// Handle ID (always non-zero).
    pub id: u32,
    /// 4 KiB-aligned size in bytes.
    pub size: u64,
    /// Original unaligned size requested in `IocCreate`.
    pub orig_size: u32,
    /// Effective alignment (>= 4 KiB once allocated).
    pub align: u32,
    /// Raw allocation flags from `IocAlloc`.
    pub flags: u32,
    /// Tegra PTE kind byte.
    pub kind: u8,
    /// Guest virtual address supplied in `IocAlloc`.
    pub guest_va: u64,
    /// Whether `IocAlloc` has been called on this handle.
    pub allocated: bool,
    /// Reference count of user duplicates (`IocCreate` starts at 1, `IocFromId` increments).
    pub dups: u32,
    /// Active pin count from GPU AS mappings.
    pub pins: u32,
}

/// Shared `/dev/nvmap` handle table owned by [`NvDrvState`].
#[derive(Debug, Clone, viberden_state::SaveState)]
pub struct NvMapTable {
    next_id: u32,
    handles: BTreeMap<u32, NvMapHandle>,
}

impl Default for NvMapTable {
    fn default() -> Self {
        Self::new()
    }
}

impl NvMapTable {
    /// Creates an empty [`NvMapTable`] starting handle IDs at `1`.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            next_id: 1,
            handles: BTreeMap::new(),
        }
    }

    /// Returns a handle by ID if its backing is still retained (`dups > 0 || pins > 0`).
    #[must_use]
    pub fn get(&self, id: u32) -> Option<&NvMapHandle> {
        self.handles.get(&id)
    }

    fn get_public(&self, id: u32) -> Option<&NvMapHandle> {
        self.handles.get(&id).filter(|h| h.dups > 0)
    }

    fn get_public_mut(&mut self, id: u32) -> Option<&mut NvMapHandle> {
        self.handles.get_mut(&id).filter(|h| h.dups > 0)
    }

    /// Returns the number of live handles.
    #[must_use]
    pub fn len(&self) -> usize {
        self.handles.len()
    }

    /// Returns `true` when no handles are live.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.handles.is_empty()
    }

    fn create_handle(&mut self, orig_size: u32) -> Result<u32, NvResult> {
        if orig_size == 0 {
            return Err(NvResult::BadValue);
        }
        self.create_handle_u64(u64::from(orig_size))
    }

    /// Creates a new `/dev/nvmap` handle with a 64-bit byte size (used by Switch 2 native memory).
    pub(crate) fn create_handle_u64(&mut self, orig_size: u64) -> Result<u32, NvResult> {
        if orig_size == 0 {
            return Err(NvResult::BadValue);
        }
        let aligned_size =
            align_up_u64(orig_size, NVDRV_PAGE_SIZE).ok_or(NvResult::InsufficientMemory)?;
        let id = self.next_id;
        if id == 0 {
            return Err(NvResult::InsufficientMemory);
        }
        self.next_id = id.checked_add(1).unwrap_or(0);
        self.handles.insert(
            id,
            NvMapHandle {
                id,
                size: aligned_size,
                orig_size: u32::try_from(orig_size).unwrap_or(u32::MAX),
                align: 0,
                flags: 0,
                kind: 0,
                guest_va: 0,
                allocated: false,
                dups: 1,
                pins: 0,
            },
        );
        Ok(id)
    }

    /// Allocates an existing handle at `guest_va` with 4 KiB alignment (used by Switch 2 supervisor).
    pub(crate) fn alloc_native(&mut self, id: u32, guest_va: u64) -> NvResult {
        let Some(h) = self.get_public_mut(id) else {
            return NvResult::BadValue;
        };
        if h.allocated {
            return NvResult::InvalidState;
        }
        h.align = 0x1000;
        h.guest_va = guest_va;
        h.allocated = true;
        NvResult::Success
    }

    /// Increments the user duplicate count of an existing handle.
    pub(crate) fn dup_handle(&mut self, id: u32) -> NvResult {
        let Some(h) = self.handles.get_mut(&id) else {
            return NvResult::BadValue;
        };
        let Some(next) = h.dups.checked_add(1) else {
            return NvResult::OverFlow;
        };
        h.dups = next;
        NvResult::Success
    }

    /// Decrements `dups` and removes the handle once `dups == 0 && pins == 0`.
    pub(crate) fn free_handle(&mut self, id: u32) -> Option<NvMapHandle> {
        let h = self.handles.get_mut(&id)?;
        h.dups = h.dups.saturating_sub(1);
        let snap = h.clone();
        if h.dups == 0 && h.pins == 0 {
            self.handles.remove(&id);
        }
        Some(snap)
    }

    fn can_pin(&self, id: u32, extra: u32) -> bool {
        self.handles
            .get(&id)
            .is_some_and(|h| h.pins.checked_add(extra).is_some())
    }

    fn pin(&mut self, id: u32) -> Option<u64> {
        let h = self.handles.get_mut(&id)?;
        h.pins = h.pins.saturating_add(1);
        Some(h.guest_va)
    }

    fn unpin(&mut self, id: u32) {
        let should_remove = if let Some(h) = self.handles.get_mut(&id) {
            h.pins = h.pins.saturating_sub(1);
            h.dups == 0 && h.pins == 0
        } else {
            false
        };
        if should_remove {
            self.handles.remove(&id);
        }
    }
}

/// State for one Host1x syncpoint slot.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, viberden_state::SaveState)]
pub struct SyncpointSlot {
    /// Whether this syncpoint is currently allocated to a channel.
    pub allocated: bool,
    /// Completed hardware value.
    pub min_val: u32,
    /// Submitted threshold value.
    pub max_val: u32,
}

/// Lock-free atomic mirror of committed Host1x syncpoint completed values (`min_val`).
///
/// Owned by [`NvDrvState`] and updated whenever its authoritative [`SyncpointTable`] changes a
/// slot's `min_val` (`Release`), allowing GPU front/back threads to read global syncpoint counters
/// (`Acquire`) without locking `Mutex<NvDrvState>`.
pub struct PublishedSyncpoints {
    min_vals: Box<[AtomicU32; MAX_SYNCPOINTS]>,
}

impl Default for PublishedSyncpoints {
    fn default() -> Self {
        Self::new()
    }
}

impl fmt::Debug for PublishedSyncpoints {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("PublishedSyncpoints")
            .field("slots", &MAX_SYNCPOINTS)
            .finish()
    }
}

impl PublishedSyncpoints {
    /// Creates a zeroed published syncpoint snapshot covering all [`MAX_SYNCPOINTS`] slots.
    #[must_use]
    pub fn new() -> Self {
        Self {
            min_vals: Box::new(std::array::from_fn(|_| AtomicU32::new(0))),
        }
    }

    /// Returns the latest committed `min_val` for syncpoint `id`, or `None` if out of range.
    #[must_use]
    pub fn read(&self, id: u32) -> Option<u32> {
        let idx = usize::try_from(id).ok()?;
        self.min_vals.get(idx).map(|a| a.load(Ordering::Acquire))
    }

    pub(crate) fn store(&self, idx: usize, val: u32) {
        if let Some(a) = self.min_vals.get(idx) {
            a.store(val, Ordering::Release);
        }
    }
}

/// Shared 192-slot Host1x syncpoint table owned by [`NvDrvState`].
#[derive(Debug)]
pub struct SyncpointTable {
    slots: Box<[SyncpointSlot; MAX_SYNCPOINTS]>,
    published: Option<Arc<PublishedSyncpoints>>,
}

/// Whoever reads the published values sees the restored ones as well.
impl SaveState for SyncpointTable {
    fn save(&self, w: &mut StateWriter) -> Result<(), StateError> {
        self.slots.save(w)
    }

    fn load(_r: &mut StateReader<'_>) -> Result<Self, StateError> {
        Err(StateError::MissingHost("SyncpointTable"))
    }

    fn restore(&mut self, r: &mut StateReader<'_>) -> Result<(), StateError> {
        self.slots.restore(r)?;
        if let Some(published) = &self.published {
            for (idx, slot) in self.slots.iter().enumerate() {
                published.store(idx, slot.min_val);
            }
        }
        Ok(())
    }
}

impl Clone for SyncpointTable {
    fn clone(&self) -> Self {
        Self {
            slots: self.slots.clone(),
            // A cloned table is a detached snapshot and must never overwrite live atomics.
            published: None,
        }
    }
}

impl Default for SyncpointTable {
    fn default() -> Self {
        Self::new()
    }
}

impl SyncpointTable {
    /// Creates a fresh [`SyncpointTable`] with all 192 slots unallocated.
    #[must_use]
    pub fn new() -> Self {
        Self {
            slots: Box::new([SyncpointSlot::default(); MAX_SYNCPOINTS]),
            published: None,
        }
    }

    pub(crate) fn with_published(published: Arc<PublishedSyncpoints>) -> Self {
        Self {
            slots: Box::new([SyncpointSlot::default(); MAX_SYNCPOINTS]),
            published: Some(published),
        }
    }

    fn publish_min_val(&self, idx: usize, val: u32) {
        if let Some(published) = &self.published {
            published.store(idx, val);
        }
    }

    /// Allocates the lowest free syncpoint ID (starting at `1`), returning `None` if exhausted.
    pub fn allocate_syncpoint(&mut self) -> Option<u32> {
        for (idx, slot) in self.slots.iter_mut().enumerate().skip(1) {
            if !slot.allocated {
                slot.allocated = true;
                slot.min_val = 0;
                slot.max_val = 0;
                self.publish_min_val(idx, 0);
                return u32::try_from(idx).ok();
            }
        }
        None
    }

    /// Frees syncpoint `id` and resets its counters.
    pub fn free_syncpoint(&mut self, id: u32) {
        if let Ok(idx) = usize::try_from(id)
            && let Some(slot) = self.slots.get_mut(idx)
        {
            *slot = SyncpointSlot::default();
            self.publish_min_val(idx, 0);
        }
    }

    /// Returns the slot at `id`, if in bounds.
    #[must_use]
    pub fn slot(&self, id: u32) -> Option<SyncpointSlot> {
        let idx = usize::try_from(id).ok()?;
        self.slots.get(idx).copied()
    }

    /// Returns the completed counter (`min_val`) of an allocated syncpoint, or `None` if free/OOB.
    #[must_use]
    pub fn read_allocated(&self, id: u32) -> Option<u32> {
        let s = self.slot(id)?;
        s.allocated.then_some(s.min_val)
    }

    /// Synchronously advances both `max_val` and `min_val` for `id` by `delta`, returning the new
    /// threshold value.
    pub fn increment_sync(&mut self, id: u32, delta: u32) -> Option<u32> {
        let idx = usize::try_from(id).ok()?;
        let slot = self.slots.get_mut(idx)?;
        let next = slot.max_val.wrapping_add(delta);
        slot.max_val = next;
        slot.min_val = next;
        self.publish_min_val(idx, next);
        Some(next)
    }

    /// Raises the submitted threshold (`max_val`) of `id` by `delta` for work that has not run
    /// yet, returning the new threshold.
    pub fn reserve(&mut self, id: u32, delta: u32) -> Option<u32> {
        let idx = usize::try_from(id).ok()?;
        let slot = self.slots.get_mut(idx)?;
        slot.max_val = slot.max_val.wrapping_add(delta);
        Some(slot.max_val)
    }

    /// Advances the completed counter (`min_val`) of `id` by `delta`, whoever made the increments,
    /// and returns it.
    ///
    /// Host1x only knows this counter. The submitted threshold already covers what a submission
    /// reserved; it only follows increments nobody declared, so that it is never behind.
    pub fn complete(&mut self, id: u32, delta: u32) -> Option<u32> {
        let idx = usize::try_from(id).ok()?;
        let slot = self.slots.get_mut(idx)?;
        let next = slot.min_val.wrapping_add(delta);
        slot.min_val = next;
        if next.wrapping_sub(slot.max_val).cast_signed() > 0 {
            slot.max_val = next;
        }
        self.publish_min_val(idx, next);
        Some(next)
    }

    /// Completes every increment that commands recorded in `local` (a table a backend ran
    /// against).
    pub fn complete_from(&mut self, local: &Self) {
        for (idx, slot) in local.slots.iter().enumerate() {
            if slot.max_val != 0
                && let Ok(id) = u32::try_from(idx)
            {
                let _ = self.complete(id, slot.max_val);
            }
        }
    }

    /// Counts currently allocated syncpoints.
    #[must_use]
    pub fn allocated_count(&self) -> usize {
        self.slots.iter().filter(|s| s.allocated).count()
    }
}

/// Zero-Bandwidth Clear (ZBC) color table entry.
#[derive(Debug, Clone, Copy, PartialEq, Eq, viberden_state::SaveState)]
pub struct ZbcColorEntry {
    /// DS clear color values.
    pub color_ds: [u32; 4],
    /// L2 clear color values.
    pub color_l2: [u32; 4],
    /// Clear color format.
    pub format: u32,
    /// Reference count for deduplicated registrations.
    pub ref_cnt: u32,
}

/// Zero-Bandwidth Clear (ZBC) depth table entry.
#[derive(Debug, Clone, Copy, PartialEq, Eq, viberden_state::SaveState)]
pub struct ZbcDepthEntry {
    /// Clear depth value.
    pub depth: u32,
    /// Clear depth format.
    pub format: u32,
    /// Reference count for deduplicated registrations.
    pub ref_cnt: u32,
}

/// Shared ZBC color/depth table owned by [`NvDrvState`].
#[derive(Debug, Clone, Default, viberden_state::SaveState)]
pub struct ZbcTable {
    /// Registered ZBC color entries.
    pub colors: Vec<ZbcColorEntry>,
    /// Registered ZBC depth entries.
    pub depths: Vec<ZbcDepthEntry>,
}

/// Deterministic page-granularity free-list allocator for `/dev/nvhost-as-gpu`.
#[derive(Debug, Clone, viberden_state::SaveState)]
struct GpuVaAllocator {
    start_page: u32,
    limit_page: u32,
    /// Sorted, non-overlapping, coalesced half-open intervals `[begin, end)`.
    free_ranges: Vec<(u32, u32)>,
}

impl GpuVaAllocator {
    fn new(start_page: u32, limit_page: u32) -> Self {
        let free_ranges = if start_page < limit_page {
            vec![(start_page, limit_page)]
        } else {
            Vec::new()
        };
        Self {
            start_page,
            limit_page,
            free_ranges,
        }
    }

    fn allocate(&mut self, pages: u32) -> Option<u32> {
        if pages == 0 {
            return None;
        }
        let pos = self
            .free_ranges
            .iter()
            .position(|&(begin, end)| end.saturating_sub(begin) >= pages)?;
        let (begin, end) = *self.free_ranges.get(pos)?;
        let new_begin = begin.checked_add(pages)?;
        if new_begin == end {
            self.free_ranges.remove(pos);
        } else if let Some(slot) = self.free_ranges.get_mut(pos) {
            slot.0 = new_begin;
        }
        Some(begin)
    }

    fn allocate_fixed(&mut self, page_offset: u32, pages: u32) -> bool {
        if pages == 0 {
            return false;
        }
        let Some(req_end) = page_offset.checked_add(pages) else {
            return false;
        };
        let Some(pos) = self
            .free_ranges
            .iter()
            .position(|&(begin, end)| begin <= page_offset && req_end <= end)
        else {
            return false;
        };
        let Some(&(begin, end)) = self.free_ranges.get(pos) else {
            return false;
        };
        match (begin < page_offset, req_end < end) {
            (false, false) => {
                self.free_ranges.remove(pos);
            }
            (false, true) => {
                if let Some(slot) = self.free_ranges.get_mut(pos) {
                    slot.0 = req_end;
                }
            }
            (true, false) => {
                if let Some(slot) = self.free_ranges.get_mut(pos) {
                    slot.1 = page_offset;
                }
            }
            (true, true) => {
                if let Some(slot) = self.free_ranges.get_mut(pos) {
                    slot.1 = page_offset;
                }
                if let Some(insert_pos) = pos.checked_add(1) {
                    self.free_ranges.insert(insert_pos, (req_end, end));
                }
            }
        }
        true
    }

    fn free(&mut self, page_offset: u32, pages: u32) -> bool {
        if pages == 0 {
            return false;
        }
        let Some(req_end) = page_offset.checked_add(pages) else {
            return false;
        };
        if page_offset < self.start_page || req_end > self.limit_page {
            return false;
        }
        if self
            .free_ranges
            .iter()
            .any(|&(begin, end)| page_offset < end && begin < req_end)
        {
            return false;
        }
        self.free_ranges.push((page_offset, req_end));
        self.free_ranges.sort_unstable_by_key(|&(begin, _)| begin);

        let mut merged: Vec<(u32, u32)> = Vec::with_capacity(self.free_ranges.len());
        for (begin, end) in self.free_ranges.drain(..) {
            if let Some(last) = merged.last_mut()
                && begin == last.1
            {
                last.1 = end;
                continue;
            }
            merged.push((begin, end));
        }
        self.free_ranges = merged;
        true
    }
}

#[derive(Debug, Clone, viberden_state::SaveState)]
struct AsAllocation {
    size: u64,
    page_size: u32,
    sparse: bool,
    big_pages: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, viberden_state::SaveState)]
enum MappingSource {
    MapBufferEx,
    SparseRemap,
}

#[derive(Debug, Clone, viberden_state::SaveState)]
struct AsMapping {
    handle: u32,
    guest_va: u64,
    gpu_va: u64,
    size: u64,
    fixed: bool,
    big_page: bool,
    sparse_alloc: bool,
    kind: u8,
    source: MappingSource,
}

#[derive(Debug, viberden_state::SaveState)]
struct NvHostAsGpuState {
    initialised: bool,
    native_abi: bool,
    shared_group: u64,
    syncpoint_shim_va: Option<u64>,
    big_page_size: u32,
    big_page_size_bits: u32,
    va_range_start: u64,
    va_range_split: u64,
    va_range_end: u64,
    small_page_allocator: Option<GpuVaAllocator>,
    big_page_allocator: Option<GpuVaAllocator>,
    allocation_map: BTreeMap<u64, AsAllocation>,
    mapping_map: BTreeMap<u64, AsMapping>,
    mapping_generation: AtomicU64,
    #[state(skip, reason = "made from the mappings")]
    cached_view: Mutex<Option<CachedAsView>>,
}

impl Clone for NvHostAsGpuState {
    fn clone(&self) -> Self {
        Self {
            initialised: self.initialised,
            native_abi: self.native_abi,
            shared_group: self.shared_group,
            syncpoint_shim_va: self.syncpoint_shim_va,
            big_page_size: self.big_page_size,
            big_page_size_bits: self.big_page_size_bits,
            va_range_start: self.va_range_start,
            va_range_split: self.va_range_split,
            va_range_end: self.va_range_end,
            small_page_allocator: self.small_page_allocator.clone(),
            big_page_allocator: self.big_page_allocator.clone(),
            allocation_map: self.allocation_map.clone(),
            mapping_map: self.mapping_map.clone(),
            mapping_generation: AtomicU64::new(self.mapping_generation.load(Ordering::Acquire)),
            cached_view: Mutex::new(None),
        }
    }
}

impl NvHostAsGpuState {
    fn mapping_generation(&self) -> u64 {
        self.mapping_generation.load(Ordering::Acquire)
    }

    fn bump_mapping_generation(&self) {
        self.mapping_generation.fetch_add(1, Ordering::Release);
    }

    fn has_overlap(&self, va: u64, end: u64) -> bool {
        if let Some((_, prev)) = self.mapping_map.range(..va).next_back()
            && prev.gpu_va.saturating_add(prev.size) > va
        {
            return true;
        }
        if let Some((&next_va, _)) = self.mapping_map.range(va..).next()
            && next_va < end
        {
            return true;
        }
        false
    }
}

impl Default for NvHostAsGpuState {
    fn default() -> Self {
        Self {
            initialised: false,
            native_abi: false,
            shared_group: 0,
            syncpoint_shim_va: None,
            big_page_size: DEFAULT_BIG_PAGE_SIZE,
            big_page_size_bits: DEFAULT_BIG_PAGE_SIZE.trailing_zeros(),
            va_range_start: u64::from(DEFAULT_BIG_PAGE_SIZE) << VA_START_SHIFT,
            va_range_split: DEFAULT_VA_SPLIT,
            va_range_end: DEFAULT_VA_RANGE,
            small_page_allocator: None,
            big_page_allocator: None,
            allocation_map: BTreeMap::new(),
            mapping_map: BTreeMap::new(),
            mapping_generation: AtomicU64::new(1),
            cached_view: Mutex::new(None),
        }
    }
}

#[derive(Debug, Clone, Copy, Default, viberden_state::SaveState)]
struct NvCtrlEventSlot {
    registered: bool,
    assigned_syncpt: u32,
    kevent: Option<KernelObjectHandle>,
}

#[derive(Debug, Clone, viberden_state::SaveState)]
struct NvHostCtrlState {
    events_mask: u64,
    slots: [NvCtrlEventSlot; MAX_NV_EVENTS],
}

impl Default for NvHostCtrlState {
    fn default() -> Self {
        Self {
            events_mask: 0,
            slots: [NvCtrlEventSlot::default(); MAX_NV_EVENTS],
        }
    }
}

fn resolve_host_ctrl_event_slot(ctrl: &NvHostCtrlState, event_id: u32) -> Option<usize> {
    if let Ok(id) = usize::try_from(event_id)
        && id < MAX_NV_EVENTS
    {
        return Some(id);
    }
    let allocated = (event_id & (1u32 << 28)) != 0;
    let (slot, syncpt) = if allocated {
        (
            usize::try_from(event_id & 0xFFFF).ok()?,
            (event_id >> 16) & 0xFFF,
        )
    } else {
        (usize::try_from(event_id & 0xF).ok()?, event_id >> 4)
    };
    let entry = ctrl.slots.get(slot)?;
    (entry.registered && entry.assigned_syncpt == syncpt).then_some(slot)
}

#[derive(Debug, Clone, viberden_state::SaveState)]
struct NvHostTsgGpuState {
    tsg_id: u32,
    timeslice_us: u32,
    channels: BTreeMap<i32, u32>,
}

impl NvHostTsgGpuState {
    const fn new(tsg_id: u32) -> Self {
        Self {
            tsg_id,
            timeslice_us: 0,
            channels: BTreeMap::new(),
        }
    }
}

#[derive(Debug, Clone, viberden_state::SaveState)]
struct NvHostGpuState {
    channel_syncpoint: u32,
    nvmap_fd: i32,
    timeout: u32,
    priority: u32,
    timeslice: u32,
    user_data: u64,
    zcull_gpu_va: u64,
    zcull_mode: u32,
    error_notifier_offset: u64,
    error_notifier_size: u64,
    error_notifier_mem: u32,
    bound_as_fd: Option<i32>,
    tsg_id: Option<u32>,
    tsg_fd: Option<i32>,
    tsg_subcontext: u32,
    graphics_preemption_mode: u32,
    compute_preemption_mode: u32,
    native_abi: bool,
    gpfifo_allocated: bool,
    next_obj_id: u64,
    ctx_objs: [Option<u64>; 6],
    submit_count: u64,
    /// Fence increments of submits that wait behind an unmet semaphore acquire, oldest first;
    /// each completes on the channel syncpoint when the backend reports its submit done.
    owed_fences: VecDeque<u32>,
    /// GPU timestamp of the newest submit, used when parked work resumes.
    last_gpu_ticks: u64,
}

impl NvHostGpuState {
    const fn new(channel_syncpoint: u32, native_abi: bool) -> Self {
        Self {
            channel_syncpoint,
            nvmap_fd: INVALID_NVDRV_FD,
            timeout: 0,
            priority: 0,
            timeslice: 0,
            user_data: 0,
            zcull_gpu_va: 0,
            zcull_mode: 0,
            error_notifier_offset: 0,
            error_notifier_size: 0,
            error_notifier_mem: 0,
            bound_as_fd: None,
            tsg_id: None,
            tsg_fd: None,
            tsg_subcontext: 0,
            graphics_preemption_mode: 0,
            compute_preemption_mode: 0,
            native_abi,
            gpfifo_allocated: false,
            next_obj_id: 1,
            ctx_objs: [None; 6],
            submit_count: 0,
            owed_fences: VecDeque::new(),
            last_gpu_ticks: 0,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, viberden_state::SaveState)]
enum MultimediaDeviceKind {
    Nvdec,
    Nvdec1,
    Vic,
}

impl MultimediaDeviceKind {
    const fn is_nvdec(self) -> bool {
        matches!(self, Self::Nvdec | Self::Nvdec1)
    }

    const fn expected_class(self) -> u32 {
        if self.is_nvdec() {
            HOST1X_CLASS_NVDEC
        } else {
            HOST1X_CLASS_VIC
        }
    }
}

#[derive(Debug, Clone, viberden_state::SaveState)]
struct NvHostMultimediaState {
    kind: MultimediaDeviceKind,
    channel_syncpoint: u32,
    nvmap_fd: i32,
    timeout: u32,
    gpfifo_allocated: bool,
    mapped_handles: BTreeMap<u32, u32>,
    next_iova: u32,
    current_class: u32,
    thi_method_0: u32,
    nvdec_req: NvdecDecodeRequest,
    vic_control_params: u32,
    vic_config_offset: u64,
    vic_luma_offset: u64,
    vic_chroma_u_offset: u64,
    vic_chroma_v_offset: u64,
    submit_count: u64,
}

impl NvHostMultimediaState {
    const fn new(kind: MultimediaDeviceKind, channel_syncpoint: u32) -> Self {
        Self {
            kind,
            channel_syncpoint,
            nvmap_fd: INVALID_NVDRV_FD,
            timeout: 0,
            gpfifo_allocated: false,
            mapped_handles: BTreeMap::new(),
            next_iova: MULTIMEDIA_IOVA_BASE,
            current_class: kind.expected_class(),
            thi_method_0: 0,
            nvdec_req: NvdecDecodeRequest {
                application_id: 0,
                codec: None,
                control_params: 0,
                in_buf_offset: 0,
                pic_info_offset: 0,
                luma_out_offset: 0,
                chroma_out_offset: 0,
            },
            vic_control_params: 0,
            vic_config_offset: 0,
            vic_luma_offset: 0,
            vic_chroma_u_offset: 0,
            vic_chroma_v_offset: 0,
            submit_count: 0,
        }
    }
}

#[derive(Debug, Clone, viberden_state::SaveState)]
enum OpenDevice {
    Map,
    HostCtrl(Box<NvHostCtrlState>),
    HostCtrlGpu,
    HostAsGpu(Box<NvHostAsGpuState>),
    HostGpu(Box<NvHostGpuState>),
    HostTsgGpu(Box<NvHostTsgGpuState>),
    HostMultimedia(Box<NvHostMultimediaState>),
    HostNvjpg { nvmap_fd: i32 },
}

/// Read-only view of a GPU channel's bound `/dev/nvhost-as-gpu` address space and `/dev/nvmap`
/// handle table, used by [`NvGpuChannelBackend`] to translate GPU virtual addresses into
/// contiguous guest virtual address chunks.
#[derive(Debug)]
pub struct NvGpuAsView<'a> {
    as_gpu: Option<&'a NvHostAsGpuState>,
    nvmap: &'a NvMapTable,
}

impl NvGpuAsView<'_> {
    /// Resolves a contiguous guest virtual address chunk starting at `gpu_va` (up to `len` bytes).
    ///
    /// Fails closed (`None`) if `len == 0`, `gpu_va + len` overflows, no address space is bound to
    /// the channel, `gpu_va` is unmapped, the backing `nvmap` handle is absent or has
    /// `guest_va == 0`, or the translated guest virtual address range overflows `u64`.
    #[must_use]
    pub fn translate_gpu_va(&self, gpu_va: u64, len: u64) -> Option<(GuestVAddr, u64)> {
        if len == 0 {
            return None;
        }
        let _ = gpu_va.checked_add(len)?;
        let as_gpu = self.as_gpu?;
        let (&map_va, mapping) = as_gpu.mapping_map.range(..=gpu_va).next_back()?;
        let offset_in_map = gpu_va.checked_sub(map_va)?;
        if offset_in_map >= mapping.size {
            return None;
        }
        let handle = self.nvmap.get(mapping.handle)?;
        if handle.guest_va == 0 {
            return None;
        }
        let avail = mapping.size.checked_sub(offset_in_map)?;
        let chunk_len = avail.min(len);
        let guest_addr = mapping.guest_va.checked_add(offset_in_map)?;
        let _ = guest_addr.checked_add(chunk_len)?;
        Some((GuestVAddr::new(guest_addr), chunk_len))
    }
}

/// Single resolved GPU-VA-to-guest-VA mapping entry captured in [`OwnedNvGpuAsView`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct ResolvedGpuMapping {
    guest_va: u64,
    size: u64,
}

/// Bounded ring buffer of recently unmapped or overwritten GPU VA ranges (`(gen, va_start, va_end)`).
const GPU_INVALIDATION_LOG_CAP: usize = 32;

#[derive(Debug, Clone, Copy, PartialEq, Eq, viberden_state::SaveState)]
struct GpuInvalidationLog {
    generation: u64,
    ring: [(u64, u64, u64); GPU_INVALIDATION_LOG_CAP],
}

impl Default for GpuInvalidationLog {
    fn default() -> Self {
        Self {
            generation: 1,
            ring: [(0, 0, 0); GPU_INVALIDATION_LOG_CAP],
        }
    }
}

impl GpuInvalidationLog {
    fn record_range(&mut self, va_start: u64, va_end: u64) {
        if va_end <= va_start {
            return;
        }
        self.generation = self.generation.saturating_add(1);
        let slot = usize::try_from(self.generation).unwrap_or(0) & (GPU_INVALIDATION_LOG_CAP - 1);
        if let Some(entry) = self.ring.get_mut(slot) {
            *entry = (self.generation, va_start, va_end);
        }
    }

    fn record_full_reset(&mut self) {
        self.generation = self
            .generation
            .saturating_add((GPU_INVALIDATION_LOG_CAP as u64).saturating_add(1));
    }

    fn collect_since(&self, prev_gen: u64, out: &mut Vec<(u64, u64)>) -> bool {
        if prev_gen == self.generation {
            return true;
        }
        if prev_gen > self.generation
            || self.generation.saturating_sub(prev_gen) > GPU_INVALIDATION_LOG_CAP as u64
        {
            return false;
        }
        for &(g, s, e) in &self.ring {
            if g > prev_gen && g <= self.generation && e > s {
                out.push((s, e));
            }
        }
        true
    }
}

/// Owned, immutable snapshot of a GPU channel's bound `/dev/nvhost-as-gpu` mappings with
/// resolved `/dev/nvmap` guest virtual addresses.
///
/// Captured during IPC Step 2 (pure, under `KernelLock` + `Mutex<NvDrvState>`) so IPC Step 3
/// can execute GPU pushbuffers outside `KernelLock` and `Mutex<NvDrvState>`.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct OwnedNvGpuAsView {
    address_space: u64,
    mappings: Option<Arc<[(u64, ResolvedGpuMapping)]>>,
    mapping_generation: u64,
    invalidation_log: GpuInvalidationLog,
    syncpoint_shim_va: Option<u64>,
}

/// Identifies an address space by its shared group, or by its descriptor when it shares with none.
fn view_address_space(as_fd: Option<i32>, shared_group: u64) -> u64 {
    if shared_group != 0 {
        // Groups are numbered apart from descriptors.
        return shared_group | (1 << 63);
    }
    as_fd.and_then(|fd| u64::try_from(fd).ok()).unwrap_or(0)
}

impl OwnedNvGpuAsView {
    /// Clips a DMA block to the first mapping or gap. Unbound spaces are errors.
    #[must_use]
    pub fn dma_segment(&self, va: u64, len: usize) -> Option<(usize, bool)> {
        let maps = self.mappings.as_ref()?;
        let end = va.checked_add(len as u64)?;
        if len == 0 || end > 1 << 40 {
            return None;
        }
        if let Some((_, n)) = self.translate_gpu_va(va, len as u64) {
            return Some((usize::try_from(n).ok()?, true));
        }
        let idx = maps.partition_point(|&(base, _)| base < va);
        let next = maps.get(idx).map_or(end, |&(base, _)| base.min(end));
        Some((usize::try_from(next.checked_sub(va)?).ok()?, false))
    }

    /// Creates an unbound [`OwnedNvGpuAsView`] where every translation returns `None`.
    #[must_use]
    pub const fn unbound() -> Self {
        Self {
            address_space: 0,
            mappings: None,
            mapping_generation: 0,
            invalidation_log: GpuInvalidationLog {
                generation: 1,
                ring: [(0, 0, 0); GPU_INVALIDATION_LOG_CAP],
            },
            syncpoint_shim_va: None,
        }
    }

    /// Returns the Switch 2 native syncpoint shim GPU VA page, if reserved on this address space.
    #[must_use]
    pub const fn syncpoint_shim_va(&self) -> Option<u64> {
        self.syncpoint_shim_va
    }

    /// Returns an identifier of the GPU address space, equal for the descriptors that share one.
    #[must_use]
    pub const fn address_space(&self) -> u64 {
        self.address_space
    }

    /// Builds an [`OwnedNvGpuAsView`] from explicit `(gpu_va, guest_va, size)` mappings and an
    /// optional syncpoint shim GPU VA page.
    #[must_use]
    pub fn from_mappings(
        mut mappings: Vec<(u64, u64, u64)>,
        syncpoint_shim_va: Option<u64>,
    ) -> Self {
        mappings.sort_by_key(|&(gpu_va, _, _)| gpu_va);
        let resolved: Vec<(u64, ResolvedGpuMapping)> = mappings
            .into_iter()
            .map(|(gpu_va, guest_va, size)| (gpu_va, ResolvedGpuMapping { guest_va, size }))
            .collect();
        Self {
            address_space: 0,
            mappings: Some(resolved.into()),
            mapping_generation: 1,
            invalidation_log: GpuInvalidationLog::default(),
            syncpoint_shim_va,
        }
    }

    /// Returns the monotonic GMMU mapping generation captured for the bound address space (`0` if unbound).
    #[must_use]
    pub const fn mapping_generation(&self) -> u64 {
        self.mapping_generation
    }

    /// Returns the monotonic GMMU unmap/overwrite generation (does NOT advance on pure maps into
    /// previously unmapped GPU VA space).
    #[must_use]
    pub const fn invalidation_generation(&self) -> u64 {
        self.invalidation_log.generation
    }

    /// Appends GPU VA ranges `(va_start, va_end)` unmapped or overwritten since `prev_gen`.
    /// Returns `false` if more than 32 invalidations occurred (caller must fall back to full scan).
    pub fn invalidated_ranges_since(&self, prev_gen: u64, out: &mut Vec<(u64, u64)>) -> bool {
        self.invalidation_log.collect_since(prev_gen, out)
    }

    /// Resolves the full contiguous GMMU mapping entry `(map_va, map_size, map_guest_va)` covering `gpu_va`.
    #[inline]
    #[must_use]
    pub fn translate_gpu_va_span(&self, gpu_va: u64) -> Option<(u64, u64, GuestVAddr)> {
        let mappings = self.mappings.as_ref()?;
        let idx = mappings.partition_point(|&(map_va, _)| map_va <= gpu_va);
        let &(map_va, mapping) = mappings.get(idx.checked_sub(1)?)?;
        let offset_in_map = gpu_va.checked_sub(map_va)?;
        if offset_in_map >= mapping.size {
            return None;
        }
        Some((map_va, mapping.size, GuestVAddr::new(mapping.guest_va)))
    }

    /// Resolves a contiguous guest virtual address chunk starting at `gpu_va` (up to `len` bytes).
    ///
    /// Identical fail-closed contract to [`NvGpuAsView::translate_gpu_va`].
    #[must_use]
    pub fn translate_gpu_va(&self, gpu_va: u64, len: u64) -> Option<(GuestVAddr, u64)> {
        if len == 0 {
            return None;
        }
        let _ = gpu_va.checked_add(len)?;
        let (map_va, map_size, map_guest_va) = self.translate_gpu_va_span(gpu_va)?;
        let offset_in_map = gpu_va.checked_sub(map_va)?;
        let avail = map_size.checked_sub(offset_in_map)?;
        let chunk_len = avail.min(len);
        let guest_addr = map_guest_va.get().checked_add(offset_in_map)?;
        let _ = guest_addr.checked_add(chunk_len)?;
        Some((GuestVAddr::new(guest_addr), chunk_len))
    }
}

/// GPFIFO entry source captured in IPC Step 2 for deferred execution in Step 3.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PendingGpfifoEntries {
    /// GPFIFO words already pre-copied from IPC input buffers (`Ioctl2` inline or `Ioctl1 0x08`
    /// trailing entries).
    Inline(Vec<u64>),
    /// Guest virtual address and entry count to read via [`NvGpuChannelBackend::read_guest_bytes`]
    /// in IPC Step 3 (`Ioctl1 0x1B` `KickoffPb`).
    KickoffGuest {
        /// Guest virtual address of the 64-bit GPFIFO entry array.
        va: GuestVAddr,
        /// Validated number of 64-bit entries (`1..=MAX_GPFIFO_ENTRIES_PER_SUBMIT`).
        num_entries: usize,
    },
}

/// Cross-thread Host1x syncpoint wakeup primitive used when `gpu_threading=split`.
///
/// Follows the zero-wakeup fast path from `docs/architecture.md` §5.3 rule 5: producers only lock
/// and signal the condvar when `waiters > 0`.
pub struct SyncpointNotify {
    generation: AtomicU64,
    in_flight: AtomicUsize,
    pending_native_waits: AtomicUsize,
    waiters: AtomicUsize,
    /// Threads that execute commands of the GPU now, and how often one was done with some.
    executing: AtomicUsize,
    executed: AtomicU64,
    /// Monotonic generation bumped when an async GPU VA unmap/free runs without draining the
    /// puller, and the highest generation already covered by a subsequent puller drain.
    async_unmap_gen: AtomicU64,
    drained_unmap_gen: AtomicU64,
    closing: AtomicBool,
    has_extra_wake: AtomicBool,
    extra_wake: Mutex<Option<Arc<Condvar>>>,
    lock: Mutex<()>,
    cvar: Condvar,
}

/// Commands of the GPU that are executed, until it is dropped.
#[derive(Debug)]
pub struct GpuAtWork<'a> {
    notify: &'a SyncpointNotify,
    done: bool,
}

impl GpuAtWork<'_> {
    /// There was nothing to execute after all, as in a channel that is still parked.
    pub fn nothing_done(mut self) {
        self.done = false;
    }
}

impl Drop for GpuAtWork<'_> {
    fn drop(&mut self) {
        if self.done {
            self.notify.executed.fetch_add(1, Ordering::SeqCst);
        }
        self.notify.executing.fetch_sub(1, Ordering::SeqCst);
    }
}

impl Default for SyncpointNotify {
    fn default() -> Self {
        Self::new()
    }
}

impl fmt::Debug for SyncpointNotify {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("SyncpointNotify")
            .field("generation", &self.generation.load(Ordering::Acquire))
            .field("in_flight", &self.in_flight.load(Ordering::Acquire))
            .field(
                "pending_native_waits",
                &self.pending_native_waits.load(Ordering::Acquire),
            )
            .field("waiters", &self.waiters.load(Ordering::Acquire))
            .finish_non_exhaustive()
    }
}

impl SyncpointNotify {
    /// Creates a new [`SyncpointNotify`] at generation `0` with no in-flight work.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            generation: AtomicU64::new(0),
            in_flight: AtomicUsize::new(0),
            pending_native_waits: AtomicUsize::new(0),
            waiters: AtomicUsize::new(0),
            executing: AtomicUsize::new(0),
            executed: AtomicU64::new(0),
            async_unmap_gen: AtomicU64::new(0),
            drained_unmap_gen: AtomicU64::new(0),
            closing: AtomicBool::new(false),
            has_extra_wake: AtomicBool::new(false),
            extra_wake: Mutex::new(None),
            lock: Mutex::new(()),
            cvar: Condvar::new(),
        }
    }

    /// Registers (or clears) an external [`Condvar`] (e.g. the multicore coordinator `timer_cv`)
    /// woken immediately whenever [`Self::bump_and_notify`] advances the completion generation.
    pub fn set_wake_condvar(&self, cv: Option<Arc<Condvar>>) {
        let mut slot = self
            .extra_wake
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        self.has_extra_wake.store(cv.is_some(), Ordering::Release);
        *slot = cv;
    }

    /// Returns the monotonic completion generation.
    #[must_use]
    pub fn generation(&self) -> u64 {
        self.generation.load(Ordering::Acquire)
    }

    /// Returns `true` when at least one async GPU submit is queued or executing on the puller.
    #[must_use]
    pub fn has_in_flight(&self) -> bool {
        self.in_flight.load(Ordering::Acquire) > 0
    }

    /// Publishes the current count of armed `nvhost-ctrl` / supervisor async syncpoint waits.
    pub fn set_pending_native_waits(&self, count: usize) {
        self.pending_native_waits.store(count, Ordering::Release);
    }

    /// Returns `true` when at least one guest thread has an armed async syncpoint `KEvent` wait.
    #[must_use]
    pub fn has_pending_native_waits(&self) -> bool {
        self.pending_native_waits.load(Ordering::Acquire) > 0
    }

    /// Marks one async GPU submit as queued/in-flight before sending it to the puller thread.
    pub fn begin_in_flight(&self) {
        self.in_flight.fetch_add(1, Ordering::AcqRel);
    }

    /// Marks one async GPU submit as finished (completed, parked, or failed).
    pub fn end_in_flight(&self) {
        let prev = self.in_flight.fetch_sub(1, Ordering::AcqRel);
        debug_assert!(prev > 0, "SyncpointNotify::end_in_flight underflow");
    }

    /// Records that a GPU VA unmap or `nvmap` free completed without draining in-flight submits.
    ///
    /// In-flight submits hold immutable [`OwnedNvGpuAsView`] snapshots, so their GPU VA lookups
    /// stay valid, while guest CPU unmap/physical reclaim (`publish_batch`) checks
    /// [`Self::has_pending_async_unmap`] to drain before releasing backing RAM.
    pub fn note_async_unmap(&self) {
        if self.has_in_flight() {
            self.async_unmap_gen.fetch_add(1, Ordering::Release);
        }
    }

    /// Returns `true` when async GPU submits are still in flight after an undrained GPU VA unmap.
    #[must_use]
    pub fn has_pending_async_unmap(&self) -> bool {
        self.has_in_flight()
            && self.async_unmap_gen.load(Ordering::Acquire)
                != self.drained_unmap_gen.load(Ordering::Acquire)
    }

    /// Snapshots the current async unmap generation prior to a puller drain.
    #[must_use]
    pub fn snapshot_async_unmap_gen(&self) -> u64 {
        self.async_unmap_gen.load(Ordering::Acquire)
    }

    /// Marks every async GPU VA unmap up to `up_to_gen` as retired after a puller drain completes.
    pub fn mark_async_unmap_drained(&self, up_to_gen: u64) {
        self.drained_unmap_gen
            .fetch_max(up_to_gen, Ordering::Release);
    }

    /// To be held while commands of the GPU are executed. A submit in flight is no sign of that: it
    /// may be parked, and frames on their way to the screen are in flight too.
    pub fn gpu_at_work(&self) -> GpuAtWork<'_> {
        self.executing.fetch_add(1, Ordering::SeqCst);
        GpuAtWork {
            notify: self,
            done: true,
        }
    }

    /// The session ends: nobody writes the values any more that parked work waits for.
    pub fn close(&self) {
        self.closing.store(true, Ordering::Release);
        self.bump_and_notify();
    }

    #[must_use]
    pub fn is_closing(&self) -> bool {
        self.closing.load(Ordering::Acquire)
    }

    /// Advances the generation and wakes sleeping waiters only if at least one waiter is active.
    pub fn bump_and_notify(&self) {
        self.generation.fetch_add(1, Ordering::SeqCst);
        if self.waiters.load(Ordering::SeqCst) > 0 {
            let _guard = self
                .lock
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            self.cvar.notify_all();
        }
        if self.has_extra_wake.load(Ordering::Acquire) {
            let slot = self
                .extra_wake
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            if let Some(cv) = slot.as_ref() {
                cv.notify_all();
            }
        }
    }

    /// Sleeps until `generation()` differs from `seen_gen` or `timeout` expires.
    pub fn wait_for_change(&self, seen_gen: u64, timeout: Option<Duration>) -> bool {
        struct WaiterGuard<'a>(&'a AtomicUsize);
        impl Drop for WaiterGuard<'_> {
            fn drop(&mut self) {
                self.0.fetch_sub(1, Ordering::SeqCst);
            }
        }
        self.waiters.fetch_add(1, Ordering::SeqCst);
        let _guard = WaiterGuard(&self.waiters);
        if self.generation.load(Ordering::SeqCst) != seen_gen {
            return true;
        }
        let lock_guard = self
            .lock
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if self.generation.load(Ordering::SeqCst) != seen_gen {
            return true;
        }
        match timeout {
            Some(dur) => {
                let _ = self
                    .cvar
                    .wait_timeout(lock_guard, dur)
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
            }
            None => {
                drop(
                    self.cvar
                        .wait(lock_guard)
                        .unwrap_or_else(std::sync::PoisonError::into_inner),
                );
            }
        }
        self.generation.load(Ordering::Acquire) != seen_gen
    }
}

/// Owned job sent to an asynchronous GPU puller thread (`gpu_threading=split`).
#[derive(Debug)]
pub struct AsyncGpuSubmitJob {
    /// Target `/dev/nvhost-gpu` file descriptor.
    pub channel_fd: i32,
    /// Channel's allocated Host1x syncpoint ID.
    pub channel_syncpoint: u32,
    /// Number of GPFIFO entries in this submit (for rejection accounting on failure).
    pub num_entries: u32,
    /// Reserved syncpoint delta to complete when this submit finishes.
    pub fence_delta: u32,
    /// Counter of the GPU.
    pub gpu_ticks: u64,
    /// Immutable GPU address space snapshot captured at submit time.
    pub as_view: OwnedNvGpuAsView,
    /// Resolved 64-bit GPFIFO entries copied before returning to the guest.
    pub entries: Vec<u64>,
    /// Shared `nvdrv` state updated when the puller completes, parks, or fails this job.
    pub nvdrv_state: Arc<Mutex<NvDrvState>>,
}

/// Shared leaf-locked GPU channel backend handle (never nested with `KernelLock` or
/// `Mutex<NvDrvState>`).
pub type SharedGpuChannelBackend = Arc<Mutex<Box<dyn NvGpuChannelBackend>>>;

/// Deferred `/dev/nvhost-gpu` `SubmitGpfifo` command executed in IPC Step 3 outside `KernelLock`
/// and outside `Mutex<NvDrvState>`.
#[derive(Clone)]
pub struct PendingGpuSubmit {
    /// Target `/dev/nvhost-gpu` file descriptor.
    pub channel_fd: i32,
    /// Optional Switch 2 TSG group ID bound to `channel_fd` (for shared MME64 state across channels).
    pub tsg_id: Option<u32>,
    /// Channel's allocated Host1x syncpoint ID.
    pub channel_syncpoint: u32,
    /// Number of GPFIFO entries in this submit (for rejection accounting on failure).
    pub num_entries: u32,
    /// Increments the driver makes on `channel_syncpoint` after the commands
    /// (`FENCE_INCREMENT`).
    pub fence_delta: u32,
    /// Increments the commands make themselves, declared by the guest (`INCREMENT_VALUE`): they
    /// raise the threshold handed out, and only the commands complete them.
    pub in_band_increments: u32,
    /// Optional pre-submit syncpoint dependency (`SUBMIT_FLAG_FENCE_WAIT`) satisfied before enqueue.
    pub wait_fence: Option<(u32, u32)>,
    /// Counter of the GPU captured in Step 2.
    pub gpu_ticks: u64,
    /// Original 24-byte `SubmitGpfifo` header copied from guest input.
    pub header_buf: [u8; 24],
    /// Whether the ioctl writes an output buffer (`ioctl.is_out`).
    pub ioctl_is_out: bool,
    /// Whether the outer IPC session is a CMIF domain session (for re-encoding `tls_out`).
    pub is_domain: bool,
    /// Immutable GPU address space snapshot captured in Step 2.
    pub as_view: OwnedNvGpuAsView,
    /// Pre-copied inline entries or guest kickoff descriptor.
    pub entries: PendingGpfifoEntries,
    /// Leaf GPU channel backend mutex (acquired alone in Step 3, never nested with `KernelLock`
    /// or `Mutex<NvDrvState>`).
    pub backend: SharedGpuChannelBackend,
    /// Shared `nvdrv` state (briefly acquired ONLY after dropping `backend` to commit syncpoints
    /// or record rejection counters).
    pub nvdrv_state: Arc<Mutex<NvDrvState>>,
}

/// Deferred `/dev/nvhost-nvdec`, `/dev/nvhost-nvdec1`, or `/dev/nvhost-vic` Host1x submission
/// executed in IPC Step 3 with direct `&mut dyn GuestMemoryAccess` outside `KernelLock` and
/// outside `Mutex<NvDrvState>` during video decoding/composition.
#[derive(Clone)]
pub struct PendingMultimediaSubmit {
    /// Target multimedia device file descriptor.
    pub fd: i32,
    /// Validated `(guest_va, byte_len)` guest command buffers referenced by `CommandBuffer` items.
    pub cmd_bufs: Vec<(u64, usize)>,
    /// Optional inline command words (for `ioctl2`).
    pub inline_words: Vec<u8>,
    /// Validated `(syncpt_id, increments)` pairs from the `Submit` descriptor.
    pub syncpt_incrs: Vec<(u32, u32)>,
    /// Byte offset of `fence_thresholds` inside `out_template`.
    pub fence_off: usize,
    /// Copy of the variable input payload echoed back on output (with `fence_thresholds` patched).
    pub out_template: Vec<u8>,
    /// Whether the ioctl returns an output buffer (`ioctl.is_out`).
    pub ioctl_is_out: bool,
    /// Whether the outer IPC session is a CMIF domain session (for re-encoding `tls_out`).
    pub is_domain: bool,
    /// Shared `nvdrv` state for IOVA snapshots, syncpoints, and Host1x video dispatch.
    pub nvdrv_state: Arc<Mutex<NvDrvState>>,
}

impl fmt::Debug for PendingMultimediaSubmit {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("PendingMultimediaSubmit")
            .field("fd", &self.fd)
            .field("cmd_bufs", &self.cmd_bufs.len())
            .field("syncpt_incrs", &self.syncpt_incrs.len())
            .field("ioctl_is_out", &self.ioctl_is_out)
            .field("is_domain", &self.is_domain)
            .finish_non_exhaustive()
    }
}

/// Resolved view of an address space, with the GMMU and handle table generations it was built from.
type CachedAsView = (u64, u64, Option<u64>, Arc<[(u64, ResolvedGpuMapping)]>);

/// First and last method state plus the `(class, method, value)` writes of one command buffer.
type ParsedMultimediaCommands = (u32, u32, Vec<(u32, u32, u32)>);

/// Internal dispatch union for deferred `nvdrv` submits returned by `dispatch_ioctl1/2`.
#[derive(Debug, Clone)]
enum PendingNvSubmit {
    Gpu(Box<PendingGpuSubmit>),
    Multimedia(PendingMultimediaSubmit),
}

/// Shared 32-bit Host1x SMMU IOVA address space across `/dev/nvhost-nvdec`, `/dev/nvhost-nvdec1`,
/// and `/dev/nvhost-vic`, matching Tegra X1 `nvmap.PinHandle(handle, low_area_pin=true)` so
/// buffers shared between NVDEC and VIC resolve to the exact same 32-bit IOVA.
#[derive(Debug, Clone, viberden_state::SaveState)]
struct Host1xIovaEntry {
    iova: u32,
    size: u32,
    refcount: u32,
}

#[derive(Debug, Clone, viberden_state::SaveState)]
struct Host1xIovaSpace {
    next_iova: u32,
    by_handle: BTreeMap<u32, Host1xIovaEntry>,
    ranges: BTreeMap<u32, (u32, u32)>,
    free: BTreeMap<u32, u32>,
    /// FIFO of unpinned-but-alive `nvmap` handles whose 32-bit Host1x IOVA remains cached across
    /// NVDEC `UnmapBuffer` -> VIC `MapBuffer` handoffs, mirroring Tegra X1 `nvmap` pin caching.
    unmap_queue: VecDeque<u32>,
}

impl Default for Host1xIovaSpace {
    fn default() -> Self {
        Self::new()
    }
}

impl Host1xIovaSpace {
    const fn new() -> Self {
        Self {
            next_iova: MULTIMEDIA_IOVA_BASE,
            by_handle: BTreeMap::new(),
            ranges: BTreeMap::new(),
            free: BTreeMap::new(),
            unmap_queue: VecDeque::new(),
        }
    }

    fn align_size(size: u32) -> Option<u32> {
        let aligned = size.div_ceil(0x1000).checked_mul(0x1000)?;
        (aligned > 0).then_some(aligned)
    }

    fn free_range(
        free: &mut BTreeMap<u32, u32>,
        next_iova: &mut u32,
        mut start: u32,
        mut len: u32,
    ) {
        if len == 0 {
            return;
        }
        if let Some((&prev_start, &prev_len)) = free.range(..start).next_back()
            && prev_start.checked_add(prev_len) == Some(start)
        {
            free.remove(&prev_start);
            start = prev_start;
            len = prev_len.saturating_add(len);
        }
        if let Some(end) = start.checked_add(len)
            && let Some(&next_len) = free.get(&end)
        {
            free.remove(&end);
            len = len.saturating_add(next_len);
        }
        if start.checked_add(len) == Some(*next_iova) {
            *next_iova = start;
        } else {
            free.insert(start, len);
        }
    }

    fn alloc_range(
        free: &mut BTreeMap<u32, u32>,
        next_iova: &mut u32,
        aligned: u32,
    ) -> Option<u32> {
        if aligned == 0 {
            return None;
        }
        let found = free
            .iter()
            .find(|&(_, &len)| len >= aligned)
            .map(|(&start, &len)| (start, len));
        if let Some((start, len)) = found {
            free.remove(&start);
            let rem = len.saturating_sub(aligned);
            if rem > 0
                && let Some(tail) = start.checked_add(aligned)
            {
                free.insert(tail, rem);
            }
            return Some(start);
        }
        let start = *next_iova;
        let end = start.checked_add(aligned)?;
        *next_iova = end;
        Some(start)
    }

    fn release_handle(&mut self, handle: u32, handle_alive: bool) {
        let zeroed = if let Some(entry) = self.by_handle.get_mut(&handle) {
            entry.refcount = entry.refcount.saturating_sub(1);
            entry.refcount == 0
        } else {
            false
        };
        if !zeroed {
            return;
        }
        if !handle_alive {
            self.evict_handle(handle);
            return;
        }
        if !self.unmap_queue.contains(&handle) {
            self.unmap_queue.push_back(handle);
        }
    }

    fn evict_handle(&mut self, handle: u32) {
        self.unmap_queue.retain(|&h| h != handle);
        let Some(entry) = self.by_handle.remove(&handle) else {
            return;
        };
        self.ranges.remove(&entry.iova);
        Self::free_range(&mut self.free, &mut self.next_iova, entry.iova, entry.size);
    }

    fn snapshot_guest_map(&self, nvmap: &NvMapTable) -> BTreeMap<u32, (u32, u64)> {
        let mut out = BTreeMap::new();
        for (&iova, &(size, handle)) in &self.ranges {
            if let Some(h) = nvmap.get(handle)
                && h.guest_va != 0
            {
                out.insert(iova, (size, h.guest_va));
            }
        }
        out
    }
}

/// Real Host1x IOVA -> Guest RAM memory bridge backed by IPC Step 3's `GuestMemoryAccess`.
/// Writes under `WriterId::HleService(0)` so `HostMemory` dirties GPU texture pages automatically.
struct Host1xGuestMemory<'a> {
    hle_mem: &'a mut dyn GuestMemoryAccess,
    iova_map: &'a BTreeMap<u32, (u32, u64)>,
}

/// Where the buffer that has `iova` is in guest memory, and how much of `len` it holds from there.
fn translate_iova(
    iova_map: &BTreeMap<u32, (u32, u64)>,
    iova: u64,
    len: usize,
) -> Option<(GuestVAddr, usize)> {
    if len == 0 {
        return None;
    }
    let iova32 = u32::try_from(iova).ok()?;
    let (&base, &(size, guest_va)) = iova_map.range(..=iova32).next_back()?;
    if guest_va == 0 {
        return None;
    }
    let rel = iova32.checked_sub(base)?;
    if rel >= size {
        return None;
    }
    let avail = usize::try_from(size.saturating_sub(rel)).ok()?;
    let chunk = avail.min(len);
    let va = guest_va.checked_add(u64::from(rel))?;
    Some((GuestVAddr::new(va), chunk))
}

impl Host1xGuestMemory<'_> {
    fn read_iova_inner(&mut self, mut iova: u64, mut dst: &mut [u8]) -> bool {
        while !dst.is_empty() {
            let Some((va, chunk)) = translate_iova(self.iova_map, iova, dst.len()) else {
                return false;
            };
            let (head, tail) = dst.split_at_mut(chunk);
            if self.hle_mem.read_bytes(va, head).is_err() {
                return false;
            }
            let Some(next_iova) = iova.checked_add(u64::try_from(chunk).unwrap_or(u64::MAX)) else {
                return false;
            };
            iova = next_iova;
            dst = tail;
        }
        true
    }

    fn write_iova_inner(&mut self, mut iova: u64, mut src: &[u8]) -> bool {
        while !src.is_empty() {
            let Some((va, chunk)) = translate_iova(self.iova_map, iova, src.len()) else {
                return false;
            };
            let (head, tail) = src.split_at(chunk);
            if self
                .hle_mem
                .write_bytes(va, WriterId::HleService(0), head)
                .is_err()
            {
                return false;
            }
            let Some(next_iova) = iova.checked_add(u64::try_from(chunk).unwrap_or(u64::MAX)) else {
                return false;
            };
            iova = next_iova;
            src = tail;
        }
        true
    }
}

/// Interior-mutable wrapper around `Host1xGuestMemory` so `&self` reads can invoke
/// `GuestMemoryAccess::read_bytes(&mut self, ...)` cleanly inside `#![forbid(unsafe_code)]`.
struct Host1xRefCellMemory<'a> {
    inner: std::cell::RefCell<Host1xGuestMemory<'a>>,
}

impl<'a> Host1xRefCellMemory<'a> {
    fn new(
        hle_mem: &'a mut dyn GuestMemoryAccess,
        iova_map: &'a BTreeMap<u32, (u32, u64)>,
    ) -> Self {
        Self {
            inner: std::cell::RefCell::new(Host1xGuestMemory { hle_mem, iova_map }),
        }
    }
}

impl Host1xMemory for Host1xRefCellMemory<'_> {
    fn read_bytes(&self, iova: u64, dst: &mut [u8]) -> Result<(), Host1xVideoError> {
        let Ok(mut guard) = self.inner.try_borrow_mut() else {
            return Err(Host1xVideoError::MemoryAccess);
        };
        if guard.read_iova_inner(iova, dst) {
            Ok(())
        } else {
            Err(Host1xVideoError::MemoryAccess)
        }
    }

    fn write_bytes(&mut self, iova: u64, src: &[u8]) -> Result<(), Host1xVideoError> {
        if self.inner.get_mut().write_iova_inner(iova, src) {
            Ok(())
        } else {
            Err(Host1xVideoError::MemoryAccess)
        }
    }
}

impl NvdecMemoryAccess for Host1xRefCellMemory<'_> {
    fn read_bytes(&self, iova: u64, dst: &mut [u8]) -> Result<(), NvdecError> {
        <Self as Host1xMemory>::read_bytes(self, iova, dst).map_err(|_| NvdecError::DecodeFailed)
    }

    fn write_bytes(&mut self, iova: u64, src: &[u8]) -> Result<(), NvdecError> {
        <Self as Host1xMemory>::write_bytes(self, iova, src).map_err(|_| NvdecError::DecodeFailed)
    }
}

impl PendingMultimediaSubmit {
    /// Executes the deferred Host1x multimedia submit in IPC Step 3 with live guest memory.
    #[must_use]
    #[expect(
        clippy::too_many_lines,
        reason = "single sequence from the command buffers to the syncpoint"
    )]
    pub fn execute(&self, hle_mem: &mut dyn GuestMemoryAccess) -> (NvResult, Vec<u8>) {
        // 1. Fetch all guest CommandBuffers outside `Mutex<NvDrvState>`.
        let mut fetched_bufs: Vec<Vec<u8>> = Vec::with_capacity(self.cmd_bufs.len());
        for &(va, byte_len) in &self.cmd_bufs {
            let mut raw = vec![0u8; byte_len];
            if byte_len > 0 && hle_mem.read_bytes(GuestVAddr::new(va), &mut raw).is_err() {
                if let Ok(mut st) = self.nvdrv_state.lock() {
                    st.record_multimedia_error(self.fd);
                }
                return (NvResult::BadValue, self.out_template.clone());
            }
            fetched_bufs.push(raw);
        }

        // 2. Snapshot IOVA map, validate all command streams, and determine execution engine.
        let queue = (self.nvdrv_state.lock())
            .ok()
            .and_then(|mut st| st.host1x_queue(&self.nvdrv_state));
        if let Some(queue) = &queue {
            queue.wait_for_room();
        }
        let (kind, initial_method0, final_class, ops, iova_map, host1x_engine) = {
            let Ok(mut st) = self.nvdrv_state.lock() else {
                return (NvResult::InvalidState, self.out_template.clone());
            };
            let Some(OpenDevice::HostMultimedia(mm)) = st.open_fds.get(&self.fd) else {
                return (NvResult::FileNotFound, self.out_template.clone());
            };
            let kind = mm.kind;
            let mut sim_class = mm.current_class;
            let mut sim_method0 = mm.thi_method_0;
            let initial_method0 = sim_method0;
            let mut all_ops = Vec::new();
            for buf in &fetched_bufs {
                if buf.is_empty() {
                    continue;
                }
                match st.parse_multimedia_command_bytes(kind, sim_class, sim_method0, buf) {
                    Ok((next_class, next_m0, mut chunk_ops)) => {
                        sim_class = next_class;
                        sim_method0 = next_m0;
                        all_ops.append(&mut chunk_ops);
                    }
                    Err(err) => {
                        st.record_multimedia_error(self.fd);
                        return (err, self.out_template.clone());
                    }
                }
            }
            if !self.inline_words.is_empty() {
                match st.parse_multimedia_command_bytes(
                    kind,
                    sim_class,
                    sim_method0,
                    &self.inline_words,
                ) {
                    Ok((next_class, _next_m0, mut chunk_ops)) => {
                        sim_class = next_class;
                        all_ops.append(&mut chunk_ops);
                    }
                    Err(err) => {
                        st.record_multimedia_error(self.fd);
                        return (err, self.out_template.clone());
                    }
                }
            }
            let iova_map = st.host1x_iova.snapshot_guest_map(&st.nvmap);
            let use_custom = if kind.is_nvdec() {
                st.custom_nvdec_sink
            } else {
                st.custom_vic_sink
            };
            let engine = if use_custom {
                None
            } else {
                st.host1x_video.as_ref().map(Arc::clone)
            };
            if engine.is_some()
                && let Some(queue) = &queue
            {
                return st.queue_multimedia(self, queue, (kind, sim_class), all_ops, iova_map);
            }
            (kind, initial_method0, sim_class, all_ops, iova_map, engine)
        };

        // When running with an async GPU puller (`gpu_threading=split`), drain any in-flight GPU
        // draws before VIC overwrites its output surface in guest RAM so the GPU never samples a
        // half-written luma/chroma frame (prevents horizontal tearing and luma/chroma frame split).
        if !kind.is_nvdec() {
            drain_gpu_backend(&self.nvdrv_state);
        }

        let mut mem = Host1xRefCellMemory::new(hle_mem, &iova_map);

        // 3. Execute against `Host1xVideoEngine` (outside `Mutex<NvDrvState>`!) or custom/fail-closed sink.
        let mut inc_syncpts: Vec<u32> = Vec::new();
        let mut exec_count = 0u64;
        let mut final_method0 = initial_method0;

        if let Some(engine_arc) = host1x_engine {
            let outcome = execute_host1x_ops(
                &self.nvdrv_state,
                &engine_arc,
                (self.fd, kind, initial_method0),
                &ops,
                &mut mem,
            );
            if outcome.failed {
                if let Ok(mut st) = self.nvdrv_state.lock() {
                    st.count_multimedia(kind, &outcome);
                }
                return (NvResult::NotSupported, self.out_template.clone());
            }
            inc_syncpts = outcome.inc_syncpts;
            exec_count = outcome.executed;
            final_method0 = outcome.method0;
        } else {
            let Ok(mut st) = self.nvdrv_state.lock() else {
                return (NvResult::InvalidState, self.out_template.clone());
            };
            for (class_id, method, arg) in ops {
                if class_id == HOST1X_CLASS_CONTROL {
                    if method == CONTROL_METHOD_INC_SYNCPT {
                        inc_syncpts.push(arg & 0xFF);
                    }
                    continue;
                }
                match method {
                    THI_METHOD_INC_SYNCPT => {
                        inc_syncpts.push(arg & 0xFF);
                    }
                    THI_METHOD_SET_METHOD0 => {
                        final_method0 = arg;
                        if let Some(OpenDevice::HostMultimedia(mm)) = st.open_fds.get_mut(&self.fd)
                        {
                            mm.thi_method_0 = arg;
                        }
                    }
                    THI_METHOD_SET_METHOD1 => {
                        let res = if kind.is_nvdec() {
                            st.dispatch_nvdec_method_with_mem(self.fd, final_method0, arg, &mut mem)
                        } else {
                            st.dispatch_vic_method_with_mem(self.fd, final_method0, arg, &mut mem)
                        };
                        if let Err(err) = res {
                            return (err, self.out_template.clone());
                        }
                    }
                    _ => {}
                }
            }
        }

        // 4. Commit registers, counters, and Host1x syncpoints (`reserve` -> `complete` -> catch-up).
        let mut out_copy = self.out_template.clone();
        let Ok(mut st) = self.nvdrv_state.lock() else {
            return (NvResult::InvalidState, out_copy);
        };
        if kind.is_nvdec() {
            st.nvdec_submits = st.nvdec_submits.saturating_add(exec_count);
        } else {
            st.vic_submits = st.vic_submits.saturating_add(exec_count);
        }
        if let Some(OpenDevice::HostMultimedia(mm)) = st.open_fds.get_mut(&self.fd) {
            mm.current_class = final_class;
            mm.thi_method_0 = final_method0;
            mm.submit_count = mm.submit_count.saturating_add(1);
        }
        st.commit_multimedia_syncpoints(
            &self.syncpt_incrs,
            &inc_syncpts,
            self.fence_off,
            &mut out_copy,
        );
        st.syncpoint_notify.bump_and_notify();
        (NvResult::Success, out_copy)
    }
}

/// What executing the commands of a Host1x submit left.
#[derive(Debug, Default)]
struct Host1xOutcome {
    /// Syncpoints that the commands increment.
    inc_syncpts: Vec<u32>,
    /// Pictures decoded or composed.
    executed: u64,
    /// The method that the channel has selected by now.
    method0: u32,
    /// A command failed, and those after it did not run.
    failed: bool,
}

/// Executes the commands of a submit to the channel `(fd, kind, selected method)`. Holds no lock
/// while it waits for a syncpoint, which another submit may have to reach.
fn execute_host1x_ops(
    nvdrv: &Mutex<NvDrvState>,
    engine: &Mutex<Host1xVideoEngine>,
    (fd, kind, method0): (i32, MultimediaDeviceKind, u32),
    ops: &[(u32, u32, u32)],
    mem: &mut dyn Host1xMemory,
) -> Host1xOutcome {
    let mut out = Host1xOutcome {
        method0,
        ..Host1xOutcome::default()
    };
    let mut control_payload = 0u32;
    for &(class_id, method, arg) in ops {
        if class_id == HOST1X_CLASS_CONTROL {
            match method {
                CONTROL_METHOD_LOAD_SYNCPT_PAYLOAD_32 => control_payload = arg,
                CONTROL_METHOD_WAIT_SYNCPT => {
                    wait_for_host1x_syncpoint(nvdrv, (arg >> 24) & 0xFF, arg & 0x00FF_FFFF);
                }
                CONTROL_METHOD_WAIT_SYNCPT_32 => {
                    wait_for_host1x_syncpoint(nvdrv, arg & 0xFF, control_payload);
                }
                CONTROL_METHOD_INC_SYNCPT => out.inc_syncpts.push(arg & 0xFF),
                _ => {}
            }
            continue;
        }
        match method {
            THI_METHOD_INC_SYNCPT => out.inc_syncpts.push(arg & 0xFF),
            THI_METHOD_SET_METHOD0 => out.method0 = arg,
            THI_METHOD_SET_METHOD1 => {
                let executed = engine.lock().is_ok_and(|mut engine| {
                    let done = if kind.is_nvdec() {
                        engine.write_nvdec_method(fd, out.method0, arg, mem)
                    } else {
                        engine.write_vic_method(fd, out.method0, arg, mem)
                    };
                    out.failed = done.is_err();
                    done == Ok(true)
                });
                if out.failed {
                    return out;
                }
                out.executed = out.executed.saturating_add(u64::from(executed));
            }
            _ => {}
        }
    }
    out
}

/// Waits for a syncpoint that the commands of a submit name.
fn wait_for_host1x_syncpoint(nvdrv: &Mutex<NvDrvState>, syncpt_id: u32, thresh: u32) {
    let deadline = super::deadline_after(Duration::from_millis(200));
    loop {
        let (notify, seen_gen) = {
            let Ok(st) = nvdrv.lock() else {
                return;
            };
            let done = st.syncpoints.slot(syncpt_id).is_none_or(|slot| {
                !slot.allocated || slot.min_val.wrapping_sub(thresh).cast_signed() >= 0
            });
            if done || !st.gpu_backend_is_async {
                return;
            }
            let notify = Arc::clone(&st.syncpoint_notify);
            let g = notify.generation();
            (notify, g)
        };
        let now = Instant::now();
        if now >= deadline {
            return;
        }
        let _ = notify.wait_for_change(seen_gen, Some(deadline.saturating_duration_since(now)));
    }
}

impl fmt::Debug for PendingGpuSubmit {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("PendingGpuSubmit")
            .field("channel_fd", &self.channel_fd)
            .field("channel_syncpoint", &self.channel_syncpoint)
            .field("num_entries", &self.num_entries)
            .field("fence_delta", &self.fence_delta)
            .field("in_band_increments", &self.in_band_increments)
            .field("gpu_ticks", &self.gpu_ticks)
            .field("ioctl_is_out", &self.ioctl_is_out)
            .field("is_domain", &self.is_domain)
            .field("entries", &self.entries)
            .finish_non_exhaustive()
    }
}

impl PendingGpuSubmit {
    /// Executes the deferred GPU GPFIFO submission outside `KernelLock` and outside
    /// `Mutex<NvDrvState>`.
    ///
    /// Lock discipline:
    /// 1. Acquires ONLY `self.backend` (leaf mutex) to read guest kickoff entries (if any) and
    ///    run `submit_gpfifo` against an isolated local [`SyncpointTable`].
    /// 2. Drops `self.backend` BEFORE briefly acquiring `self.nvdrv_state` to either commit
    ///    syncpoint deltas + channel fence on `NvResult::Success` or record rejection counters
    ///    on failure (with zero syncpoint/fence mutations).
    #[must_use]
    pub fn execute(&self) -> (NvResult, [u8; 24]) {
        let is_async = self
            .nvdrv_state
            .lock()
            .is_ok_and(|s| s.gpu_backend_is_async);
        if is_async {
            return self.execute_async();
        }
        let mut local_syncpoints = SyncpointTable::new();
        let mut parked = false;
        let exec_res = {
            if let Ok(mut backend) = self.backend.lock() {
                let res = match &self.entries {
                    PendingGpfifoEntries::Inline(entries) => backend.submit_gpfifo(
                        self.channel_fd,
                        entries,
                        &self.as_view,
                        &mut local_syncpoints,
                        self.gpu_ticks,
                    ),
                    PendingGpfifoEntries::KickoffGuest { va, num_entries } => {
                        match num_entries.checked_mul(8) {
                            None => NvResult::InvalidSize,
                            Some(byte_len) => {
                                let mut raw = vec![0u8; byte_len];
                                match backend.read_guest_bytes(*va, &mut raw) {
                                    Err(err) => err,
                                    Ok(()) => match decode_gpfifo_entries(Some(&raw)) {
                                        None => NvResult::InvalidSize,
                                        Some(entries) => backend.submit_gpfifo(
                                            self.channel_fd,
                                            &entries,
                                            &self.as_view,
                                            &mut local_syncpoints,
                                            self.gpu_ticks,
                                        ),
                                    },
                                }
                            }
                        }
                    }
                };
                parked = res == NvResult::Success && backend.channel_parked(self.channel_fd);
                res
            } else {
                NvResult::InvalidState
            }
        };

        if exec_res != NvResult::Success {
            return self.record_failure(exec_res);
        }

        let mut out_header = self.header_buf;
        let Ok(mut state) = self.nvdrv_state.lock() else {
            return (NvResult::InvalidState, out_header);
        };
        let new_val = self.reserve_threshold(&mut state);
        state.syncpoints.complete_from(&local_syncpoints);
        let mut owes = false;
        if let Some(OpenDevice::HostGpu(gpu)) = state.open_fds.get_mut(&self.channel_fd) {
            gpu.submit_count = gpu.submit_count.saturating_add(1);
            gpu.last_gpu_ticks = self.gpu_ticks;
            // Work behind a parked acquire completes later: hand out the threshold now and
            // complete it when the backend reports this submit done.
            if parked {
                gpu.owed_fences.push_back(self.fence_delta);
                owes = true;
            }
        }
        if !owes {
            let _ = state
                .syncpoints
                .complete(self.channel_syncpoint, self.fence_delta);
        }
        let fence_id = i32::try_from(self.channel_syncpoint).unwrap_or(0);
        put_u32_le(&mut out_header, 12, 0);
        put_i32_le(&mut out_header, 16, fence_id);
        put_u32_le(&mut out_header, 20, new_val);
        (NvResult::Success, out_header)
    }

    fn execute_async(&self) -> (NvResult, [u8; 24]) {
        if let Some((wid, wthresh)) = self.wait_fence {
            let (wait_res, _) = wait_syncpoint_blocking(
                &self.nvdrv_state,
                wid,
                wthresh,
                SyncpointWaitLimit::Whole(Duration::from_secs(10)),
            );
            if wait_res != NvResult::Success {
                return self.record_failure(wait_res);
            }
        }
        let resolved_entries = match &self.entries {
            PendingGpfifoEntries::Inline(entries) => Ok(entries.clone()),
            PendingGpfifoEntries::KickoffGuest { va, num_entries } => match num_entries
                .checked_mul(8)
            {
                None => Err(NvResult::InvalidSize),
                Some(byte_len) => {
                    let mut raw = vec![0u8; byte_len];
                    let read_res = self
                        .backend
                        .lock()
                        .map_or(Err(NvResult::InvalidState), |mut b| {
                            b.read_guest_bytes(*va, &mut raw)
                        });
                    match read_res {
                        Err(err) => Err(err),
                        Ok(()) => decode_gpfifo_entries(Some(&raw)).ok_or(NvResult::InvalidSize),
                    }
                }
            },
        };
        let entries = match resolved_entries {
            Ok(e) => e,
            Err(err) => return self.record_failure(err),
        };
        let (new_val, notify) = {
            let Ok(mut state) = self.nvdrv_state.lock() else {
                return (NvResult::InvalidState, self.header_buf);
            };
            if let Some(err) = state.async_gpu_error {
                drop(state);
                return self.record_failure(err);
            }
            if let Some(OpenDevice::HostGpu(gpu)) = state.open_fds.get_mut(&self.channel_fd) {
                gpu.submit_count = gpu.submit_count.saturating_add(1);
                gpu.last_gpu_ticks = self.gpu_ticks;
            }
            let val = self.reserve_threshold(&mut state);
            state.syncpoint_notify.begin_in_flight();
            (val, Arc::clone(&state.syncpoint_notify))
        };
        let job = AsyncGpuSubmitJob {
            channel_fd: self.channel_fd,
            channel_syncpoint: self.channel_syncpoint,
            num_entries: self.num_entries,
            fence_delta: self.fence_delta,
            gpu_ticks: self.gpu_ticks,
            as_view: self.as_view.clone(),
            entries,
            nvdrv_state: Arc::clone(&self.nvdrv_state),
        };
        let enqueue_res = self
            .backend
            .lock()
            .map_or(NvResult::InvalidState, |mut b| b.enqueue_async_submit(job));
        if enqueue_res != NvResult::Success {
            notify.end_in_flight();
            notify.bump_and_notify();
            return self.record_failure(enqueue_res);
        }
        let mut out_header = self.header_buf;
        let fence_id = i32::try_from(self.channel_syncpoint).unwrap_or(0);
        put_u32_le(&mut out_header, 12, 0);
        put_i32_le(&mut out_header, 16, fence_id);
        put_u32_le(&mut out_header, 20, new_val);
        (NvResult::Success, out_header)
    }

    /// Raises the submitted threshold by every increment this submission will cause, whoever makes
    /// it, and returns it. Comes before any of them is applied.
    fn reserve_threshold(&self, state: &mut NvDrvState) -> u32 {
        let total = self.fence_delta.wrapping_add(self.in_band_increments);
        state
            .syncpoints
            .reserve(self.channel_syncpoint, total)
            .unwrap_or(0)
    }

    fn record_failure(&self, err: NvResult) -> (NvResult, [u8; 24]) {
        if let Ok(mut state) = self.nvdrv_state.lock() {
            state.gpfifo_submits_rejected = state.gpfifo_submits_rejected.saturating_add(1);
            state.gpfifo_entries_rejected = state
                .gpfifo_entries_rejected
                .saturating_add(u64::from(self.num_entries));
        }
        (err, self.header_buf)
    }
}

/// Retries every `/dev/nvhost-gpu` channel that waits behind a semaphore acquire and completes
/// the fences of the submits that finished. Called where waits are resolved (IPC Step 3).
///
/// Lock discipline matches [`PendingGpuSubmit::execute`]: `nvdrv` to snapshot, then the backend
/// alone, then `nvdrv` again to commit.
pub fn resume_parked_gpu_channels(state_arc: &Arc<Mutex<NvDrvState>>) -> Result<(), NvResult> {
    let (backend, is_async, channels, notify) = {
        let state = state_arc.lock().map_err(|_| NvResult::InvalidState)?;
        let Some(backend) = state.gpu_backend.as_ref().map(Arc::clone) else {
            return Ok(());
        };
        let channels: Vec<(i32, OwnedNvGpuAsView, u64)> = state
            .open_fds
            .iter()
            .filter_map(|(&fd, dev)| match dev {
                OpenDevice::HostGpu(gpu) if !gpu.owed_fences.is_empty() => Some((
                    fd,
                    state.snapshot_as_view(gpu.bound_as_fd),
                    gpu.last_gpu_ticks,
                )),
                _ => None,
            })
            .collect();
        if state.gpu_backend_is_async && !channels.is_empty() {
            state.syncpoint_notify.begin_in_flight();
        }
        (
            backend,
            state.gpu_backend_is_async,
            channels,
            Arc::clone(&state.syncpoint_notify),
        )
    };
    if channels.is_empty() {
        return Ok(());
    }
    if is_async {
        let accepted = backend
            .lock()
            .is_ok_and(|mut b| b.kick_resume_parked(channels));
        if !accepted {
            notify.end_in_flight();
            notify.bump_and_notify();
        }
        return Ok(());
    }
    let mut local = SyncpointTable::new();
    let mut progress = Vec::with_capacity(channels.len());
    {
        let mut backend = backend.lock().map_err(|_| NvResult::InvalidState)?;
        for (fd, view, time) in &channels {
            progress.push((*fd, backend.resume_channel(*fd, view, &mut local, *time)));
        }
    }
    let mut state = state_arc.lock().map_err(|_| NvResult::InvalidState)?;
    state.syncpoints.complete_from(&local);
    for (fd, outcome) in progress {
        let Some(OpenDevice::HostGpu(gpu)) = state.open_fds.get_mut(&fd) else {
            continue;
        };
        let syncpoint = gpu.channel_syncpoint;
        let (finished, dropped): (Vec<u32>, usize) = if let Ok(done) = outcome {
            let done = done.min(gpu.owed_fences.len());
            (gpu.owed_fences.drain(..done).collect(), 0)
        } else {
            // A channel error ends its work, as on hardware; its fences never complete.
            let dropped = gpu.owed_fences.len();
            gpu.owed_fences.clear();
            (Vec::new(), dropped)
        };
        state.gpfifo_submits_rejected = state
            .gpfifo_submits_rejected
            .saturating_add(u64::try_from(dropped).unwrap_or(u64::MAX));
        for delta in finished {
            let _ = state.syncpoints.complete(syncpoint, delta);
        }
    }
    Ok(())
}

/// Blocks until all queued/executing submits on an async GPU puller thread have completed or parked.
/// No-op when the attached backend is synchronous or nothing is in flight.
pub fn drain_gpu_backend(state_arc: &Arc<Mutex<NvDrvState>>) {
    let (backend, notify, unmap_gen) = {
        let Ok(state) = state_arc.lock() else {
            return;
        };
        if !state.gpu_backend_is_async || !state.syncpoint_notify.has_in_flight() {
            return;
        }
        let unmap_gen = state.syncpoint_notify.snapshot_async_unmap_gen();
        (
            state.gpu_backend.as_ref().map(Arc::clone),
            Arc::clone(&state.syncpoint_notify),
            unmap_gen,
        )
    };
    if let Some(backend_arc) = backend
        && let Ok(mut b) = backend_arc.lock()
    {
        b.drain_pending();
        notify.mark_async_unmap_drained(unmap_gen);
    }
}

/// Drains the async GPU puller only when an earlier GPU VA unmap or `nvmap` free was deferred
/// while GPU submits were still in flight. Used before guest CPU memory unmap/reclaim so backing
/// physical RAM is never freed while an in-flight submit still references it through its snapshot.
pub fn drain_gpu_backend_if_unmap_pending(state_arc: &Arc<Mutex<NvDrvState>>) {
    let (backend, notify, unmap_gen) = {
        let Ok(state) = state_arc.lock() else {
            return;
        };
        if !state.gpu_backend_is_async || !state.syncpoint_notify.has_pending_async_unmap() {
            return;
        }
        let unmap_gen = state.syncpoint_notify.snapshot_async_unmap_gen();
        (
            state.gpu_backend.as_ref().map(Arc::clone),
            Arc::clone(&state.syncpoint_notify),
            unmap_gen,
        )
    };
    if let Some(backend_arc) = backend
        && let Ok(mut b) = backend_arc.lock()
    {
        b.drain_pending();
        notify.mark_async_unmap_drained(unmap_gen);
    }
}

/// When a wait for a syncpoint gives up.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SyncpointWaitLimit {
    /// After this time, whatever the GPU does. For a wait that is part of its work.
    Whole(Duration),
    /// After this time in which the GPU executed nothing, or almost at once if the session ends
    /// meanwhile. As long as it executes something the value may still come, and a frame with many
    /// new pipelines takes long.
    Idle(Duration),
}

/// How long the GPU does nothing before a session that ends takes it to be done.
const IDLE_AT_CLOSE: Duration = Duration::from_millis(100);

/// Waits outside `Mutex<NvDrvState>` until Host1x syncpoint `fence_id` reaches `threshold`.
#[must_use]
pub fn wait_syncpoint_blocking(
    state_arc: &Arc<Mutex<NvDrvState>>,
    fence_id: u32,
    threshold: u32,
    limit: SyncpointWaitLimit,
) -> (NvResult, u32) {
    let mut last_look = Instant::now();
    let mut executed = None;
    let (SyncpointWaitLimit::Whole(mut left) | SyncpointWaitLimit::Idle(mut left)) = limit;
    loop {
        let (notify, seen_gen, cur_min, has_pending, async_err) = {
            let Ok(state) = state_arc.lock() else {
                return (NvResult::InvalidState, 0);
            };
            let Some(slot) = state.syncpoints.slot(fence_id) else {
                return (NvResult::BadParameter, 0);
            };
            if slot.min_val.wrapping_sub(threshold).cast_signed() >= 0 {
                return (NvResult::Success, slot.min_val);
            }
            let notify = Arc::clone(&state.syncpoint_notify);
            let seen_gen = notify.generation();
            let has_pending = notify.has_in_flight() || state.any_channel_has_owed_fences();
            (
                notify,
                seen_gen,
                slot.min_val,
                has_pending,
                state.async_gpu_error,
            )
        };
        if let Some(err) = async_err {
            return (err, cur_min);
        }
        if !has_pending {
            return (NvResult::Timeout, cur_min);
        }
        let now = Instant::now();
        let executing = notify.executing.load(Ordering::SeqCst) > 0;
        let before = executed.replace(notify.executed.load(Ordering::SeqCst));
        if matches!(limit, SyncpointWaitLimit::Idle(_)) {
            if notify.is_closing() {
                left = left.min(IDLE_AT_CLOSE);
            }
            if before != executed {
                last_look = now;
            }
        }
        // Whether what is executed now is any work shows when it ends.
        if !executing || matches!(limit, SyncpointWaitLimit::Whole(_)) {
            left = left.saturating_sub(now.duration_since(last_look));
            last_look = now;
        }
        if left.is_zero() {
            return (NvResult::Timeout, cur_min);
        }
        let _ = notify.wait_for_change(seen_gen, Some(left.min(Duration::from_millis(50))));
    }
}

/// Pure Layer 1 GPU command-channel backend hook invoked by `/dev/nvhost-gpu` `SubmitGpfifo`
/// when attached to [`NvDrvState`].
pub trait NvGpuChannelBackend: Send {
    /// Returns `true` when this backend runs GPFIFO submits asynchronously on a puller thread.
    fn is_async(&self) -> bool {
        false
    }

    /// Enqueues `job` for asynchronous execution on the puller thread.
    fn enqueue_async_submit(&mut self, _job: AsyncGpuSubmitJob) -> NvResult {
        NvResult::NotImplemented
    }

    /// Blocks until every previously enqueued async submit has finished or parked.
    fn drain_pending(&mut self) {}

    /// Schedules asynchronous retry of parked channels on an async puller thread.
    ///
    /// Returns `true` iff the async backend accepted ownership of one `in_flight` token on
    /// [`SyncpointNotify`] and guarantees calling `end_in_flight()` + `bump_and_notify()` once
    /// the resume pass completes (or fails/shuts down). Returns `false` if not enqueued.
    fn kick_resume_parked(&mut self, _channels: Vec<(i32, OwnedNvGpuAsView, u64)>) -> bool {
        false
    }

    /// Executes `entries` (64-bit Maxwell GPFIFO words) on `channel_fd` using `as_space` for
    /// GPU-VA-to-guest-VA translation and `syncpoints` for Host1x syncpoint increments.
    fn submit_gpfifo(
        &mut self,
        channel_fd: i32,
        entries: &[u64],
        as_space: &OwnedNvGpuAsView,
        syncpoints: &mut SyncpointTable,
        gpu_ticks: u64,
    ) -> NvResult;

    /// Reads `dst.len()` bytes from guest virtual address `va` (used by `Ioctl1` `KickoffPb` when
    /// the GPFIFO entry array resides in guest memory rather than inline in the IPC buffer).
    fn read_guest_bytes(&mut self, va: GuestVAddr, dst: &mut [u8]) -> Result<(), NvResult> {
        let _ = (va, dst);
        Err(NvResult::NotImplemented)
    }

    /// Invoked when a `/dev/nvhost-gpu` channel file descriptor is closed so the backend can
    /// release per-channel executor state.
    fn on_channel_close(&mut self, _channel_fd: i32) {}

    /// Whether `channel_fd` holds work stopped at a semaphore acquire whose value is not in
    /// memory yet (the hardware puller stalls there; later submits queue behind it).
    fn channel_parked(&self, _channel_fd: i32) -> bool {
        false
    }

    /// Retries the parked work of `channel_fd`. Returns how many whole submits completed;
    /// the channel may stay parked at a later acquire.
    fn resume_channel(
        &mut self,
        _channel_fd: i32,
        _as_space: &OwnedNvGpuAsView,
        _syncpoints: &mut SyncpointTable,
        _gpu_ticks: u64,
    ) -> Result<usize, NvResult> {
        Ok(0)
    }

    /// Optional hook invoked when a Switch 2 `/dev/nvhost-gpu` channel is bound to or unbound from
    /// a `/dev/nvhost-tsg-gpu` group (`tsg_id = None` on unbind) so the GPU executor can share
    /// MME64 macro state per TSG.
    fn on_channel_tsg_bound(
        &mut self,
        _channel_fd: i32,
        _tsg_id: Option<u32>,
        _subcontext_id: u32,
    ) {
    }

    /// Writes the channels into a save state, one part for each stage. All work is done.
    fn save_channels(
        &mut self,
        _channels: Vec<GpuChannelView>,
    ) -> Result<Vec<Vec<u8>>, StateError> {
        Err(StateError::Unsupported("this mode of the GPU".to_owned()))
    }

    /// Opens `channels` as [`Self::save_channels`] found them.
    fn restore_channels(
        &mut self,
        _channels: Vec<GpuChannelView>,
        _parts: Vec<Vec<u8>>,
    ) -> Result<(), StateError> {
        Err(StateError::Unsupported("this mode of the GPU".to_owned()))
    }
}

/// An open channel, its memory and the time of its last submit.
pub type GpuChannelView = (i32, OwnedNvGpuAsView, u64);

/// The backend and every channel that has a FIFO, with the group it is in.
type GpuChannels = (
    SharedGpuChannelBackend,
    Vec<(GpuChannelView, Option<u32>, u32)>,
);

fn gpu_channels(state: &Arc<Mutex<NvDrvState>>) -> Result<Option<GpuChannels>, StateError> {
    let state = (state.lock()).map_err(|_| StateError::MissingHost("the GPU driver"))?;
    let Some(backend) = state.gpu_backend.as_ref().map(Arc::clone) else {
        return Ok(None);
    };
    let channels = (state.open_fds.iter())
        .filter_map(|(&fd, dev)| match dev {
            OpenDevice::HostGpu(gpu) => {
                let view = state.snapshot_as_view(gpu.bound_as_fd);
                Some((
                    (fd, view, gpu.last_gpu_ticks),
                    gpu.tsg_id,
                    gpu.tsg_subcontext,
                ))
            }
            _ => None,
        })
        .collect();
    Ok(Some((backend, channels)))
}

/// What the stages of the GPU have of each channel, for a save state. The guest stands still and
/// the driver is not locked.
pub fn save_gpu_channels(state: &Arc<Mutex<NvDrvState>>) -> Result<Vec<Vec<u8>>, StateError> {
    let Some((backend, channels)) = gpu_channels(state)? else {
        return Ok(Vec::new());
    };
    let channels = channels.into_iter().map(|(view, ..)| view).collect();
    let mut backend = (backend.lock()).map_err(|_| StateError::MissingHost("the GPU"))?;
    backend.drain_pending();
    backend.save_channels(channels)
}

/// Opens the channels of a driver that was just restored and gives them what
/// [`save_gpu_channels`] returned.
pub fn restore_gpu_channels(
    state: &Arc<Mutex<NvDrvState>>,
    parts: Vec<Vec<u8>>,
) -> Result<(), StateError> {
    let Some((backend, channels)) = gpu_channels(state)? else {
        return Ok(());
    };
    let mut backend = (backend.lock()).map_err(|_| StateError::MissingHost("the GPU"))?;
    for ((fd, ..), group, subcontext) in &channels {
        backend.on_channel_tsg_bound(*fd, *group, *subcontext);
    }
    let channels = channels.into_iter().map(|(view, ..)| view).collect();
    backend.restore_channels(channels, parts)
}

/// Per-emulator-session shared `nvdrv` driver state (`Arc<Mutex<NvDrvState>>`).
#[derive(viberden_state::SaveState)]
#[state(in_place)]
pub struct NvDrvState {
    pub(crate) native_waits: Vec<(KernelObjectHandle, u32, u64, bool)>,
    #[state(skip, reason = "belongs to the session")]
    pub(crate) video_backend: Arc<dyn viberden_video_core::backend::VideoBackend>,
    /// Present: native decoders work beside the guest's calls (`video_decode=ahead`).
    #[state(skip, reason = "belongs to the session")]
    video_frame_sink: Option<Arc<dyn VideoFrameSink>>,
    /// Guest syncpoint cache bound by `IGraphicsSupervisor::BindSyncpointMemory`.
    pub(crate) syncpoint_cache: Option<crate::services::graphics_supervisor::SyncpointCacheBinding>,
    next_fd: i32,
    next_tsg_id: u32,
    next_as_group: u64,
    open_fds: BTreeMap<i32, OpenDevice>,
    nvmap: NvMapTable,
    syncpoints: SyncpointTable,
    #[state(skip, reason = "belongs to the session")]
    published_syncpoints: Arc<PublishedSyncpoints>,
    zbc: ZbcTable,
    #[state(skip, reason = "only a report")]
    gpfifo_submits_rejected: u64,
    #[state(skip, reason = "only a report")]
    gpfifo_entries_rejected: u64,
    #[state(skip, reason = "only a report")]
    gpfifo_empty_submits: u64,
    #[state(skip, reason = "belongs to the session")]
    gpu_backend: Option<SharedGpuChannelBackend>,
    #[state(skip, reason = "belongs to the session")]
    gpu_backend_is_async: bool,
    async_gpu_error: Option<NvResult>,
    #[state(skip, reason = "belongs to the session")]
    syncpoint_notify: Arc<SyncpointNotify>,
    #[state(skip, reason = "belongs to the session")]
    nvdec_sink: Box<dyn NvdecVideoSink>,
    #[state(skip, reason = "belongs to the session")]
    vic_sink: Box<dyn VicVideoSink>,
    #[state(skip, reason = "belongs to the session")]
    custom_nvdec_sink: bool,
    #[state(skip, reason = "belongs to the session")]
    custom_vic_sink: bool,
    #[state(skip, reason = "none is open at a cut")]
    host1x_video: Option<Arc<Mutex<Host1xVideoEngine>>>,
    #[state(skip, reason = "belongs to the session, and has nothing to do at a cut")]
    host1x_ahead: Option<Host1xAhead>,
    host1x_iova: Host1xIovaSpace,
    #[state(skip, reason = "only a report")]
    nvdec_submits: u64,
    #[state(skip, reason = "only a report")]
    vic_submits: u64,
    #[state(skip, reason = "only a report")]
    nvdec_errors: u64,
    #[state(skip, reason = "only a report")]
    vic_errors: u64,
    mapping_generation: AtomicU64,
    invalidation_log: GpuInvalidationLog,
}

impl fmt::Debug for NvDrvState {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("NvDrvState")
            .field("next_fd", &self.next_fd)
            .field("open_fd_count", &self.open_fds.len())
            .field("nvmap_len", &self.nvmap.len())
            .field("syncpoints", &self.syncpoints)
            .field("zbc", &self.zbc)
            .field("gpfifo_submits_rejected", &self.gpfifo_submits_rejected)
            .field("gpfifo_entries_rejected", &self.gpfifo_entries_rejected)
            .field("gpfifo_empty_submits", &self.gpfifo_empty_submits)
            .field("gpu_backend_attached", &self.gpu_backend.is_some())
            .field("nvdec_submits", &self.nvdec_submits)
            .field("vic_submits", &self.vic_submits)
            .field("nvdec_errors", &self.nvdec_errors)
            .field("vic_errors", &self.vic_errors)
            .finish_non_exhaustive()
    }
}

impl Default for NvDrvState {
    fn default() -> Self {
        Self::new()
    }
}

impl NvDrvState {
    /// Installs the native decoder factory for this session, enabling both Switch 2
    /// `INativeVideoCodec` and Tegra X1 Host1x NVDEC/VIC video decoding when a real backend
    /// (`name() != "none"`) is provided.
    pub fn set_video_backend(
        &mut self,
        backend: Arc<dyn viberden_video_core::backend::VideoBackend>,
    ) {
        let has_real_backend = backend.name() != "none";
        self.video_backend = Arc::clone(&backend);
        if has_real_backend {
            let mut engine = Host1xVideoEngine::new(backend);
            for (&fd, dev) in &self.open_fds {
                if let OpenDevice::HostMultimedia(mm) = dev {
                    if mm.kind.is_nvdec() {
                        engine.open_nvdec(fd);
                    } else {
                        engine.open_vic(fd);
                    }
                }
            }
            self.host1x_video = Some(Arc::new(Mutex::new(engine)));
        } else {
            self.host1x_video = None;
        }
    }

    /// Lets the decoders of `INativeVideoCodec` opened from now on work beside the calls of the
    /// guest and write their pictures through `sink`.
    pub fn set_video_frame_sink(&mut self, sink: Arc<dyn VideoFrameSink>) {
        self.video_frame_sink = Some(sink);
    }

    pub(crate) fn video_frame_sink(&self) -> Option<Arc<dyn VideoFrameSink>> {
        self.video_frame_sink.clone()
    }

    /// Creates a deterministic fresh [`NvDrvState`] with zero open file descriptors.
    #[must_use]
    pub fn new() -> Self {
        let published_syncpoints = Arc::new(PublishedSyncpoints::new());
        Self {
            native_waits: Vec::new(),
            video_backend: Arc::new(viberden_video_core::backend::NoBackend),
            video_frame_sink: None,
            syncpoint_cache: None,
            next_fd: 1,
            next_tsg_id: 1,
            next_as_group: 1,
            open_fds: BTreeMap::new(),
            nvmap: NvMapTable::new(),
            syncpoints: SyncpointTable::with_published(Arc::clone(&published_syncpoints)),
            published_syncpoints,
            zbc: ZbcTable::default(),
            gpfifo_submits_rejected: 0,
            gpfifo_entries_rejected: 0,
            gpfifo_empty_submits: 0,
            gpu_backend: None,
            gpu_backend_is_async: false,
            async_gpu_error: None,
            syncpoint_notify: Arc::new(SyncpointNotify::new()),
            nvdec_sink: Box::new(FailClosedNvdecSink),
            vic_sink: Box::new(FailClosedVicSink),
            custom_nvdec_sink: false,
            custom_vic_sink: false,
            host1x_video: None,
            host1x_ahead: None,
            host1x_iova: Host1xIovaSpace::new(),
            nvdec_submits: 0,
            vic_submits: 0,
            nvdec_errors: 0,
            vic_errors: 0,
            mapping_generation: AtomicU64::new(1),
            invalidation_log: GpuInvalidationLog::default(),
        }
    }

    /// Returns the monotonic GMMU mapping generation across `/dev/nvhost-as-gpu` address spaces.
    #[must_use]
    pub fn mapping_generation(&self) -> u64 {
        self.mapping_generation.load(Ordering::Acquire)
    }

    /// Replaces the [`NvdecVideoSink`] invoked on `/dev/nvhost-nvdec` and `/dev/nvhost-nvdec1`
    /// `EXECUTE` commands.
    pub fn set_nvdec_sink(&mut self, sink: Box<dyn NvdecVideoSink>) {
        self.nvdec_sink = sink;
        self.custom_nvdec_sink = true;
    }

    /// Replaces the [`VicVideoSink`] invoked on `/dev/nvhost-vic` `EXECUTE` commands.
    pub fn set_vic_sink(&mut self, sink: Box<dyn VicVideoSink>) {
        self.vic_sink = sink;
        self.custom_vic_sink = true;
    }

    /// Returns the monotonic count of NVDEC `EXECUTE` submissions processed.
    #[must_use]
    pub const fn nvdec_submits(&self) -> u64 {
        self.nvdec_submits
    }

    /// Returns the monotonic count of successful VIC `EXECUTE` submissions processed.
    #[must_use]
    pub const fn vic_submits(&self) -> u64 {
        self.vic_submits
    }

    /// Returns the monotonic count of failed NVDEC decode submissions.
    #[must_use]
    pub const fn nvdec_errors(&self) -> u64 {
        self.nvdec_errors
    }

    /// Returns the monotonic count of failed VIC `EXECUTE` submissions.
    #[must_use]
    pub const fn vic_errors(&self) -> u64 {
        self.vic_errors
    }

    /// Attaches a GPU command-channel backend for non-empty `/dev/nvhost-gpu` `SubmitGpfifo`
    /// calls.
    pub fn attach_gpu_backend(&mut self, backend: Box<dyn NvGpuChannelBackend>) {
        self.gpu_backend_is_async = backend.is_async();
        self.async_gpu_error = None;
        self.gpu_backend = Some(Arc::new(Mutex::new(backend)));
    }

    /// Takes ownership of any attached GPU channel backend so callers can drop/join it strictly
    /// outside `Mutex<NvDrvState>`.
    pub fn take_gpu_backend(&mut self) -> Option<SharedGpuChannelBackend> {
        self.gpu_backend_is_async = false;
        self.async_gpu_error = None;
        self.gpu_backend.take()
    }

    /// Detaches any attached GPU channel backend so its `Drop` runs deterministically while
    /// preserving NVDEC/VIC telemetry counters on [`NvDrvState`].
    pub fn detach_gpu_backend(&mut self) {
        let _ = self.take_gpu_backend();
    }

    /// Returns the shared [`SyncpointNotify`] signaled by an async GPU puller thread.
    #[must_use]
    pub fn syncpoint_notify(&self) -> Arc<SyncpointNotify> {
        Arc::clone(&self.syncpoint_notify)
    }

    /// Returns the lock-free published mirror of committed syncpoint `min_val` counters.
    #[must_use]
    pub fn published_syncpoints(&self) -> Arc<PublishedSyncpoints> {
        Arc::clone(&self.published_syncpoints)
    }

    pub(crate) fn sync_native_waits_count(&self) {
        self.syncpoint_notify
            .set_pending_native_waits(self.native_waits.len());
    }

    /// Records the first fatal asynchronous GPU error observed on the puller thread.
    pub fn record_async_gpu_error(&mut self, err: NvResult) {
        if self.async_gpu_error.is_none() {
            self.async_gpu_error = Some(err);
        }
    }

    /// Returns the first fatal asynchronous GPU error, if any.
    #[must_use]
    pub const fn async_gpu_error(&self) -> Option<NvResult> {
        self.async_gpu_error
    }

    /// Records a failed async GPFIFO submit's counters and optional fatal error.
    pub fn record_async_submit_failure(&mut self, num_entries: u32, err: NvResult) {
        self.gpfifo_submits_rejected = self.gpfifo_submits_rejected.saturating_add(1);
        self.gpfifo_entries_rejected = self
            .gpfifo_entries_rejected
            .saturating_add(u64::from(num_entries));
        self.record_async_gpu_error(err);
    }

    /// Records a channel submit timestamp / owed-fence entry after async puller execution.
    pub fn record_async_submit_outcome(
        &mut self,
        channel_fd: i32,
        channel_syncpoint: u32,
        fence_delta: u32,
        local_syncpoints: &SyncpointTable,
        parked: bool,
    ) {
        self.syncpoints.complete_from(local_syncpoints);
        if parked && let Some(OpenDevice::HostGpu(gpu)) = self.open_fds.get_mut(&channel_fd) {
            gpu.owed_fences.push_back(fence_delta);
        } else {
            let _ = self.syncpoints.complete(channel_syncpoint, fence_delta);
        }
    }

    /// Commits resumed parked-channel progress from an async GPU puller thread.
    pub fn commit_async_resumed_channel(
        &mut self,
        channel_fd: i32,
        local_syncpoints: &SyncpointTable,
        outcome: Result<usize, NvResult>,
    ) {
        self.syncpoints.complete_from(local_syncpoints);
        let Some(OpenDevice::HostGpu(gpu)) = self.open_fds.get_mut(&channel_fd) else {
            return;
        };
        let syncpoint = gpu.channel_syncpoint;
        let (finished, dropped): (Vec<u32>, usize) = if let Ok(done) = outcome {
            let done = done.min(gpu.owed_fences.len());
            (gpu.owed_fences.drain(..done).collect(), 0)
        } else {
            let dropped = gpu.owed_fences.len();
            gpu.owed_fences.clear();
            (Vec::new(), dropped)
        };
        self.gpfifo_submits_rejected = self
            .gpfifo_submits_rejected
            .saturating_add(u64::try_from(dropped).unwrap_or(u64::MAX));
        for delta in finished {
            let _ = self.syncpoints.complete(syncpoint, delta);
        }
    }

    fn any_channel_has_owed_fences(&self) -> bool {
        self.open_fds
            .values()
            .any(|dev| matches!(dev, OpenDevice::HostGpu(gpu) if !gpu.owed_fences.is_empty()))
    }

    /// Returns the number of currently open device file descriptors.
    #[must_use]
    pub fn open_fd_count(&self) -> usize {
        self.open_fds.len()
    }

    /// Returns a reference to the shared [`NvMapTable`].
    #[must_use]
    pub const fn nvmap(&self) -> &NvMapTable {
        &self.nvmap
    }

    /// Returns a reference to the shared [`SyncpointTable`].
    #[must_use]
    pub const fn syncpoints(&self) -> &SyncpointTable {
        &self.syncpoints
    }

    /// Returns a mutable reference to the shared [`SyncpointTable`].
    pub const fn syncpoints_mut(&mut self) -> &mut SyncpointTable {
        &mut self.syncpoints
    }

    /// Returns a reference to the shared [`ZbcTable`].
    #[must_use]
    pub const fn zbc(&self) -> &ZbcTable {
        &self.zbc
    }

    /// Returns the monotonic count of rejected `SubmitGpfifo` calls (non-empty pushbuffer or
    /// unsatisfied `FENCE_WAIT` in Phase 1 headless mode).
    #[must_use]
    pub const fn gpfifo_submits_rejected(&self) -> u64 {
        self.gpfifo_submits_rejected
    }

    /// Returns the monotonic count of rejected GPFIFO entries across failed `SubmitGpfifo` calls.
    #[must_use]
    pub const fn gpfifo_entries_rejected(&self) -> u64 {
        self.gpfifo_entries_rejected
    }

    /// Returns the monotonic count of accepted empty (`num_entries == 0`) `SubmitGpfifo` fence
    /// query/increment calls.
    #[must_use]
    pub const fn gpfifo_empty_submits(&self) -> u64 {
        self.gpfifo_empty_submits
    }

    /// Returns the Switch 2 TSG group ID bound to `/dev/nvhost-gpu` `channel_fd`, if any.
    #[must_use]
    pub fn channel_tsg_id(&self, channel_fd: i32) -> Option<u32> {
        match self.open_fds.get(&channel_fd) {
            Some(OpenDevice::HostGpu(gpu)) => gpu.tsg_id,
            _ => None,
        }
    }

    /// Returns a mutable reference to the shared [`NvMapTable`] (crate-internal for `IGraphicsSupervisor`).
    pub(crate) const fn nvmap_mut(&mut self) -> &mut NvMapTable {
        &mut self.nvmap
    }

    /// Opens a character device using the Switch 1 legacy ABI (`native_abi = false`).
    #[cfg(test)]
    fn open_device(&mut self, path: &str) -> Result<i32, NvResult> {
        self.open_device_with_abi(path, false)
    }

    /// Opens a character device, enabling Switch 2 native ABI features when `native_abi` is true.
    pub(crate) fn open_device_with_abi(
        &mut self,
        path: &str,
        native_abi: bool,
    ) -> Result<i32, NvResult> {
        let device = match path {
            "/dev/nvmap" => OpenDevice::Map,
            "/dev/nvhost-ctrl" => OpenDevice::HostCtrl(Box::default()),
            "/dev/nvhost-ctrl-gpu" => OpenDevice::HostCtrlGpu,
            "/dev/nvhost-as-gpu" => {
                let group = self.next_as_group;
                self.next_as_group = group.saturating_add(1);
                OpenDevice::HostAsGpu(Box::new(NvHostAsGpuState {
                    native_abi,
                    shared_group: group,
                    ..NvHostAsGpuState::default()
                }))
            }
            "/dev/nvhost-gpu" => {
                let Some(syncpt) = self.syncpoints.allocate_syncpoint() else {
                    return Err(NvResult::InsufficientMemory);
                };
                OpenDevice::HostGpu(Box::new(NvHostGpuState::new(syncpt, native_abi)))
            }
            "/dev/nvhost-tsg-gpu" if native_abi => {
                let tsg_id = self.next_tsg_id;
                let Some(next_id) = tsg_id.checked_add(1) else {
                    return Err(NvResult::InsufficientMemory);
                };
                self.next_tsg_id = next_id;
                OpenDevice::HostTsgGpu(Box::new(NvHostTsgGpuState::new(tsg_id)))
            }
            "/dev/nvhost-nvdec" => {
                let Some(syncpt) = self.syncpoints.allocate_syncpoint() else {
                    return Err(NvResult::InsufficientMemory);
                };
                OpenDevice::HostMultimedia(Box::new(NvHostMultimediaState::new(
                    MultimediaDeviceKind::Nvdec,
                    syncpt,
                )))
            }
            "/dev/nvhost-nvdec1" => {
                let Some(syncpt) = self.syncpoints.allocate_syncpoint() else {
                    return Err(NvResult::InsufficientMemory);
                };
                OpenDevice::HostMultimedia(Box::new(NvHostMultimediaState::new(
                    MultimediaDeviceKind::Nvdec1,
                    syncpt,
                )))
            }
            "/dev/nvhost-vic" => {
                let Some(syncpt) = self.syncpoints.allocate_syncpoint() else {
                    return Err(NvResult::InsufficientMemory);
                };
                OpenDevice::HostMultimedia(Box::new(NvHostMultimediaState::new(
                    MultimediaDeviceKind::Vic,
                    syncpt,
                )))
            }
            "/dev/nvhost-nvjpg" => OpenDevice::HostNvjpg {
                nvmap_fd: INVALID_NVDRV_FD,
            },
            _ => return Err(NvResult::FileOperationFailed),
        };

        let fd = self.next_fd;
        let Some(next_fd) = fd.checked_add(1) else {
            match device {
                OpenDevice::HostGpu(gpu) => {
                    self.syncpoints.free_syncpoint(gpu.channel_syncpoint);
                }
                OpenDevice::HostMultimedia(mm) => {
                    self.syncpoints.free_syncpoint(mm.channel_syncpoint);
                }
                OpenDevice::Map
                | OpenDevice::HostCtrl(_)
                | OpenDevice::HostCtrlGpu
                | OpenDevice::HostAsGpu(_)
                | OpenDevice::HostTsgGpu(_)
                | OpenDevice::HostNvjpg { .. } => {}
            }
            return Err(NvResult::ResourceError);
        };
        self.next_fd = next_fd;
        let mm_opened = match &device {
            OpenDevice::HostMultimedia(mm) => Some(mm.kind),
            _ => None,
        };
        self.open_fds.insert(fd, device);
        // The thread beside the guest may hold the engine for long, and opens a channel by itself
        // with the first command.
        if self.host1x_ahead.is_none()
            && let (Some(kind), Some(hv)) = (mm_opened, self.host1x_video.as_ref())
            && let Ok(mut engine) = hv.lock()
        {
            if kind.is_nvdec() {
                engine.open_nvdec(fd);
            } else {
                engine.open_vic(fd);
            }
        }
        Ok(fd)
    }

    pub(crate) fn close_fd(&mut self, fd: i32) -> (NvResult, Option<SharedGpuChannelBackend>) {
        let Some(dev) = self.open_fds.remove(&fd) else {
            return (NvResult::FileNotFound, None);
        };
        let mut closed_gpu_backend = None;
        match dev {
            OpenDevice::HostGpu(gpu) => {
                if let Some(tsg_fd) = gpu.tsg_fd
                    && let Some(OpenDevice::HostTsgGpu(tsg)) = self.open_fds.get_mut(&tsg_fd)
                {
                    tsg.channels.remove(&fd);
                }
                self.syncpoints.free_syncpoint(gpu.channel_syncpoint);
                closed_gpu_backend = self.gpu_backend.as_ref().map(Arc::clone);
            }
            OpenDevice::HostTsgGpu(tsg) => {
                for &chan_fd in tsg.channels.keys() {
                    if let Some(OpenDevice::HostGpu(gpu)) = self.open_fds.get_mut(&chan_fd)
                        && gpu.tsg_fd == Some(fd)
                    {
                        gpu.tsg_id = None;
                        gpu.tsg_fd = None;
                        gpu.tsg_subcontext = 0;
                    }
                }
            }
            OpenDevice::HostAsGpu(as_gpu) => {
                if !as_gpu.mapping_map.is_empty() {
                    if as_gpu.mapping_map.len() > GPU_INVALIDATION_LOG_CAP {
                        self.invalidation_log.record_full_reset();
                    } else {
                        for mapping in as_gpu.mapping_map.values() {
                            self.invalidation_log.record_range(
                                mapping.gpu_va,
                                mapping.gpu_va.saturating_add(mapping.size),
                            );
                        }
                    }
                }
                for mapping in as_gpu.mapping_map.values() {
                    self.nvmap.unpin(mapping.handle);
                }
            }
            OpenDevice::HostMultimedia(mm) => {
                self.syncpoints.free_syncpoint(mm.channel_syncpoint);
                for &handle in mm.mapped_handles.keys() {
                    self.nvmap.unpin(handle);
                    let alive = self.nvmap.get(handle).is_some();
                    self.host1x_iova.release_handle(handle, alive);
                }
                if let Some(queue) = self.host1x_ahead.as_ref().and_then(Host1xAhead::queue) {
                    queue.close(fd, mm.kind);
                } else if let Some(hv) = self.host1x_video.as_ref()
                    && let Ok(mut engine) = hv.lock()
                {
                    if mm.kind.is_nvdec() {
                        engine.close_nvdec(fd);
                    } else {
                        engine.close_vic(fd);
                    }
                }
            }
            OpenDevice::HostCtrl(ctrl) => {
                let dead_events: Vec<KernelObjectHandle> =
                    ctrl.slots.iter().filter_map(|s| s.kevent).collect();
                if !dead_events.is_empty() {
                    self.native_waits.retain(|w| !dead_events.contains(&w.0));
                    self.sync_native_waits_count();
                }
            }
            OpenDevice::Map | OpenDevice::HostCtrlGpu | OpenDevice::HostNvjpg { .. } => {}
        }
        (NvResult::Success, closed_gpu_backend)
    }

    #[cfg(test)]
    fn validate_query_event(&self, fd: i32, event_id: u32) -> Result<bool, NvResult> {
        self.validate_query_event_with_abi(fd, event_id, false)
    }

    fn validate_query_event_with_abi(
        &self,
        fd: i32,
        event_id: u32,
        native_abi: bool,
    ) -> Result<bool, NvResult> {
        let Some(dev) = self.open_fds.get(&fd) else {
            return Err(NvResult::FileNotFound);
        };
        match dev {
            OpenDevice::HostCtrl(ctrl) => {
                if resolve_host_ctrl_event_slot(ctrl, event_id).is_some() {
                    Ok(usize::try_from(event_id).is_ok_and(|id| id < MAX_NV_EVENTS)
                        && !self.gpu_backend_is_async)
                } else {
                    Err(NvResult::BadParameter)
                }
            }
            OpenDevice::HostCtrlGpu => match event_id {
                1 | 2 => Ok(false),
                _ => Err(NvResult::BadParameter),
            },
            OpenDevice::HostGpu(gpu) => match event_id {
                1..=3 => Ok(false),
                7 if native_abi || gpu.native_abi => Ok(false),
                _ => Err(NvResult::BadParameter),
            },
            OpenDevice::Map
            | OpenDevice::HostAsGpu(_)
            | OpenDevice::HostTsgGpu(_)
            | OpenDevice::HostMultimedia(_)
            | OpenDevice::HostNvjpg { .. } => Err(NvResult::BadParameter),
        }
    }

    #[cfg(test)]
    fn dispatch_ioctl1(
        &mut self,
        state_arc: &Arc<Mutex<Self>>,
        fd: i32,
        ioctl: Ioctl,
        input: &[u8],
        output: &mut [u8],
        gpu_ticks: u64,
    ) -> (NvResult, Option<&'static str>, Option<PendingGpuSubmit>) {
        let (r, p, ps, _, _) =
            self.dispatch_ioctl1_with_abi(state_arc, fd, ioctl, input, output, gpu_ticks, false);
        let gpu_pending = match ps {
            Some(PendingNvSubmit::Gpu(g)) => Some(*g),
            _ => None,
        };
        (r, p, gpu_pending)
    }

    #[expect(
        clippy::too_many_arguments,
        clippy::type_complexity,
        reason = "forwards ioctl1 parameters, ABI flag, and deferred GPU/multimedia/TSG/zero-fill outcomes"
    )]
    fn dispatch_ioctl1_with_abi(
        &mut self,
        state_arc: &Arc<Mutex<Self>>,
        fd: i32,
        ioctl: Ioctl,
        input: &[u8],
        output: &mut [u8],
        gpu_ticks: u64,
        native_abi: bool,
    ) -> (
        NvResult,
        Option<&'static str>,
        Option<PendingNvSubmit>,
        Option<(u64, usize)>,
        Option<(i32, Option<u32>, u32)>,
    ) {
        let Some(dev_tag) = self.open_fds.get(&fd).map(device_kind) else {
            return (NvResult::FileNotFound, None, None, None, None);
        };
        let mut zero_fill = None;
        let mut tsg_notify = None;
        let (res, pending) = match dev_tag {
            DeviceKind::Map => (self.nvmap_ioctl1(ioctl, input, output), None),
            DeviceKind::HostCtrl => (self.nvhost_ctrl_ioctl1(fd, ioctl, input, output), None),
            DeviceKind::HostCtrlGpu => (
                self.nvhost_ctrl_gpu_ioctl1(ioctl, input, output, gpu_ticks),
                None,
            ),
            DeviceKind::HostAsGpu => (
                self.nvhost_as_gpu_ioctl1(fd, ioctl, input, output, native_abi),
                None,
            ),
            DeviceKind::HostGpu => {
                let (r, p, zf) = self
                    .nvhost_gpu_ioctl1(state_arc, fd, ioctl, input, output, gpu_ticks, native_abi);
                zero_fill = zf;
                (r, p.map(Box::new).map(PendingNvSubmit::Gpu))
            }
            DeviceKind::HostTsgGpu => {
                let (r, tn) = self.nvhost_tsg_gpu_ioctl1(fd, ioctl, input, output);
                tsg_notify = tn;
                (r, None)
            }
            DeviceKind::NvHostNvdec | DeviceKind::NvHostNvdec1 | DeviceKind::NvHostVic => {
                let (r, mp) = self.nvhost_multimedia_ioctl1(state_arc, fd, ioctl, input, output);
                (r, mp.map(PendingNvSubmit::Multimedia))
            }
            DeviceKind::NvHostNvjpg => (self.nvhost_nvjpg_ioctl1(fd, ioctl, input, output), None),
        };
        (res, Some(dev_tag.path()), pending, zero_fill, tsg_notify)
    }

    #[cfg(test)]
    #[expect(
        clippy::too_many_arguments,
        reason = "test convenience wrapper matching legacy ioctl2 signature"
    )]
    fn dispatch_ioctl2(
        &mut self,
        state_arc: &Arc<Mutex<Self>>,
        fd: i32,
        ioctl: Ioctl,
        input: &[u8],
        inline_input: &[u8],
        output: &mut [u8],
        gpu_ticks: u64,
    ) -> (NvResult, Option<&'static str>, Option<PendingGpuSubmit>) {
        let (r, p, ps) = self.dispatch_ioctl2_with_abi(
            state_arc,
            fd,
            ioctl,
            input,
            inline_input,
            output,
            gpu_ticks,
            false,
        );
        let gpu_pending = match ps {
            Some(PendingNvSubmit::Gpu(g)) => Some(*g),
            _ => None,
        };
        (r, p, gpu_pending)
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "forwards ioctl2 input, inline input, output, and shared state handle for deferred submit"
    )]
    fn dispatch_ioctl2_with_abi(
        &mut self,
        state_arc: &Arc<Mutex<Self>>,
        fd: i32,
        ioctl: Ioctl,
        input: &[u8],
        inline_input: &[u8],
        output: &mut [u8],
        gpu_ticks: u64,
        native_abi: bool,
    ) -> (NvResult, Option<&'static str>, Option<PendingNvSubmit>) {
        let Some(dev_tag) = self.open_fds.get(&fd).map(device_kind) else {
            return (NvResult::FileNotFound, None, None);
        };
        let (res, pending) = match dev_tag {
            DeviceKind::HostGpu => {
                let (r, p) = self.nvhost_gpu_ioctl2(
                    state_arc,
                    fd,
                    ioctl,
                    input,
                    inline_input,
                    output,
                    gpu_ticks,
                    native_abi,
                );
                (r, p.map(Box::new).map(PendingNvSubmit::Gpu))
            }
            DeviceKind::NvHostNvdec | DeviceKind::NvHostNvdec1 | DeviceKind::NvHostVic => {
                let (r, mp) = self.nvhost_multimedia_ioctl2(
                    state_arc,
                    fd,
                    ioctl,
                    input,
                    inline_input,
                    output,
                );
                (r, mp.map(PendingNvSubmit::Multimedia))
            }
            DeviceKind::Map
            | DeviceKind::HostCtrl
            | DeviceKind::HostCtrlGpu
            | DeviceKind::HostAsGpu
            | DeviceKind::HostTsgGpu
            | DeviceKind::NvHostNvjpg => (NvResult::NotImplemented, None),
        };
        (res, Some(dev_tag.path()), pending)
    }

    #[cfg(test)]
    fn dispatch_ioctl3(
        &mut self,
        fd: i32,
        ioctl: Ioctl,
        input: &[u8],
        output: &mut [u8],
        inline_output: &mut [u8],
    ) -> (NvResult, Option<&'static str>) {
        self.dispatch_ioctl3_with_abi(fd, ioctl, input, output, inline_output, false, None)
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "forwards ioctl3 buffers along with Switch 2 native ABI profile"
    )]
    fn dispatch_ioctl3_with_abi(
        &mut self,
        fd: i32,
        ioctl: Ioctl,
        input: &[u8],
        output: &mut [u8],
        inline_output: &mut [u8],
        native_abi: bool,
        native_gpu_profile: Option<u32>,
    ) -> (NvResult, Option<&'static str>) {
        let Some(dev_tag) = self.open_fds.get(&fd).map(device_kind) else {
            return (NvResult::FileNotFound, None);
        };
        let res = match dev_tag {
            DeviceKind::HostCtrlGpu => Self::nvhost_ctrl_gpu_ioctl3(
                ioctl,
                input,
                output,
                inline_output,
                native_abi,
                native_gpu_profile,
            ),
            DeviceKind::HostAsGpu => {
                self.nvhost_as_gpu_ioctl3(fd, ioctl, input, output, inline_output, native_abi)
            }
            DeviceKind::Map
            | DeviceKind::HostCtrl
            | DeviceKind::HostGpu
            | DeviceKind::HostTsgGpu
            | DeviceKind::NvHostNvdec
            | DeviceKind::NvHostNvdec1
            | DeviceKind::NvHostVic
            | DeviceKind::NvHostNvjpg => NvResult::NotImplemented,
        };
        (res, Some(dev_tag.path()))
    }

    // -------------------------------------------------------------------------
    // Device 1: /dev/nvmap (group 0x01)
    // -------------------------------------------------------------------------

    fn nvmap_ioctl1(&mut self, ioctl: Ioctl, input: &[u8], output: &mut [u8]) -> NvResult {
        if ioctl.group != 0x01 {
            return NvResult::NotImplemented;
        }
        match ioctl.cmd {
            0x01 => self.nvmap_ioc_create(input, output),
            0x03 => self.nvmap_ioc_from_id(input, output),
            0x04 => self.nvmap_ioc_alloc(input, output),
            0x05 => self.nvmap_ioc_free(input, output),
            0x09 => self.nvmap_ioc_param(input, output),
            0x0E => self.nvmap_ioc_get_id(input, output),
            _ => NvResult::NotImplemented,
        }
    }

    fn nvmap_ioc_create(&mut self, input: &[u8], output: &mut [u8]) -> NvResult {
        let mut buf = load_fixed::<8>(input);
        let size = get_u32_le(&buf, 0);
        let res = match self.nvmap.create_handle(size) {
            Ok(id) => {
                put_u32_le(&mut buf, 4, id);
                NvResult::Success
            }
            Err(e) => e,
        };
        store_fixed(output, &buf);
        res
    }

    fn nvmap_ioc_from_id(&mut self, input: &[u8], output: &mut [u8]) -> NvResult {
        let mut buf = load_fixed::<8>(input);
        let id = get_u32_le(&buf, 0);
        let res = if id == 0 {
            NvResult::BadValue
        } else if let Some(h) = self.nvmap.get_public_mut(id) {
            if let Some(next_dups) = h.dups.checked_add(1) {
                h.dups = next_dups;
                put_u32_le(&mut buf, 4, h.id);
                NvResult::Success
            } else {
                NvResult::OverFlow
            }
        } else {
            NvResult::BadValue
        };
        store_fixed(output, &buf);
        res
    }

    fn nvmap_ioc_alloc(&mut self, input: &[u8], output: &mut [u8]) -> NvResult {
        let mut buf = load_fixed::<32>(input);
        let handle = get_u32_le(&buf, 0);
        let flags = get_u32_le(&buf, 8);
        let raw_align = get_u32_le(&buf, 12);
        let kind = buf.get(16).copied().unwrap_or(0);
        let address = get_u64_le(&buf, 24);

        let res = if handle == 0 || (raw_align != 0 && !raw_align.is_power_of_two()) {
            NvResult::BadValue
        } else {
            let eff_align = raw_align.max(0x1000);
            put_u32_le(&mut buf, 12, eff_align);
            if let Some(h) = self.nvmap.get_public_mut(handle) {
                if h.allocated {
                    NvResult::InsufficientMemory
                } else {
                    h.flags = flags;
                    h.align = eff_align;
                    h.kind = kind;
                    h.guest_va = address;
                    h.allocated = true;
                    NvResult::Success
                }
            } else {
                NvResult::BadValue
            }
        };
        store_fixed(output, &buf);
        res
    }

    fn nvmap_ioc_free(&mut self, input: &[u8], output: &mut [u8]) -> NvResult {
        let mut buf = load_fixed::<24>(input);
        let handle = get_u32_le(&buf, 0);
        if handle != 0
            && let Some(h) = self.nvmap.get_public_mut(handle)
        {
            h.dups = h.dups.saturating_sub(1);
            let should_remove = h.dups == 0 && h.pins == 0;
            let addr = h.guest_va;
            let size = u32::try_from(h.size).unwrap_or(u32::MAX);
            let out_flags = h.flags & 1;
            if should_remove {
                self.nvmap.handles.remove(&handle);
                self.host1x_iova.evict_handle(handle);
                if self.gpu_backend_is_async {
                    self.syncpoint_notify.note_async_unmap();
                }
                put_u64_le(&mut buf, 8, addr);
                put_u32_le(&mut buf, 16, size);
                put_u32_le(&mut buf, 20, out_flags);
            }
        }
        store_fixed(output, &buf);
        NvResult::Success
    }

    fn nvmap_ioc_param(&self, input: &[u8], output: &mut [u8]) -> NvResult {
        let mut buf = load_fixed::<12>(input);
        let handle = get_u32_le(&buf, 0);
        let param = get_u32_le(&buf, 4);
        let res = if handle == 0 {
            NvResult::BadValue
        } else if let Some(h) = self.nvmap.get_public(handle) {
            let val = match param {
                1 => Some(h.orig_size),
                2 => Some(h.align),
                3 => Some(u32::from_ne_bytes((-22_i32).to_ne_bytes())),
                4 => Some(if h.allocated { 0x4000_0000 } else { 0 }),
                5 => Some(u32::from(h.kind)),
                6 => Some(0),
                _ => None,
            };
            if let Some(v) = val {
                put_u32_le(&mut buf, 8, v);
                NvResult::Success
            } else {
                NvResult::BadValue
            }
        } else {
            NvResult::BadValue
        };
        store_fixed(output, &buf);
        res
    }

    fn nvmap_ioc_get_id(&self, input: &[u8], output: &mut [u8]) -> NvResult {
        let mut buf = load_fixed::<8>(input);
        let handle = get_u32_le(&buf, 4);
        let res = if handle == 0 {
            NvResult::BadValue
        } else if let Some(h) = self.nvmap.get_public(handle) {
            put_u32_le(&mut buf, 0, h.id);
            NvResult::Success
        } else {
            NvResult::AccessDenied
        };
        store_fixed(output, &buf);
        res
    }

    // -------------------------------------------------------------------------
    // Device 2: /dev/nvhost-ctrl (group 0x00)
    // -------------------------------------------------------------------------

    fn nvhost_ctrl_ioctl1(
        &mut self,
        fd: i32,
        ioctl: Ioctl,
        input: &[u8],
        output: &mut [u8],
    ) -> NvResult {
        if ioctl.group != 0x00 {
            return NvResult::NotImplemented;
        }
        match ioctl.cmd {
            0x1B => {
                // NvOsGetConfigU32 (387 B) always returns ConfigVarNotFound in production.
                let buf = load_fixed::<387>(input);
                store_fixed(output, &buf);
                NvResult::ConfigVarNotFound
            }
            0x1C => {
                let buf = load_fixed::<4>(input);
                let slot = get_u32_le(&buf, 0) & 0xFFFF;
                store_fixed(output, &buf);
                if let Ok(s) = usize::try_from(slot)
                    && s < MAX_NV_EVENTS
                {
                    let cancel_ev = if let Some(OpenDevice::HostCtrl(ctrl)) = self.open_fds.get(&fd)
                    {
                        ctrl.slots.get(s).and_then(|e| e.kevent)
                    } else {
                        None
                    };
                    if let Some(ev) = cancel_ev {
                        self.native_waits.retain(|w| w.0 != ev);
                        self.sync_native_waits_count();
                    }
                    NvResult::Success
                } else {
                    NvResult::BadParameter
                }
            }
            0x1D | 0x1E => self.nvhost_ctrl_event_wait(input, output),
            0x1F => {
                let buf = load_fixed::<4>(input);
                let event_id = get_u32_le(&buf, 0);
                store_fixed(output, &buf);
                if let Ok(id) = usize::try_from(event_id)
                    && id < MAX_NV_EVENTS
                {
                    if let Some(OpenDevice::HostCtrl(ctrl)) = self.open_fds.get_mut(&fd) {
                        ctrl.events_mask |= 1u64 << id;
                        if let Some(entry) = ctrl.slots.get_mut(id) {
                            entry.registered = true;
                            entry.assigned_syncpt = 0;
                        }
                    }
                    NvResult::Success
                } else {
                    NvResult::BadParameter
                }
            }
            0x20 => {
                let buf = load_fixed::<4>(input);
                let event_id = get_u32_le(&buf, 0) & 0xFF;
                store_fixed(output, &buf);
                if let Ok(id) = usize::try_from(event_id)
                    && id < MAX_NV_EVENTS
                {
                    let cancel_ev =
                        if let Some(OpenDevice::HostCtrl(ctrl)) = self.open_fds.get_mut(&fd) {
                            ctrl.events_mask &= !(1u64 << id);
                            ctrl.slots.get_mut(id).and_then(|entry| {
                                entry.registered = false;
                                entry.assigned_syncpt = 0;
                                entry.kevent
                            })
                        } else {
                            None
                        };
                    if let Some(ev) = cancel_ev {
                        self.native_waits.retain(|w| w.0 != ev);
                        self.sync_native_waits_count();
                    }
                    NvResult::Success
                } else {
                    NvResult::BadParameter
                }
            }
            0x21 => {
                let buf = load_fixed::<8>(input);
                let mask = get_u64_le(&buf, 0);
                store_fixed(output, &buf);
                let mut cancel_evs = Vec::new();
                if let Some(OpenDevice::HostCtrl(ctrl)) = self.open_fds.get_mut(&fd) {
                    ctrl.events_mask &= !mask;
                    let mut rem = mask;
                    while rem != 0 {
                        let bit = rem.trailing_zeros() as usize;
                        rem &= rem.wrapping_sub(1);
                        if let Some(entry) = ctrl.slots.get_mut(bit) {
                            entry.registered = false;
                            entry.assigned_syncpt = 0;
                            if let Some(ev) = entry.kevent {
                                cancel_evs.push(ev);
                            }
                        }
                    }
                }
                if !cancel_evs.is_empty() {
                    self.native_waits.retain(|w| !cancel_evs.contains(&w.0));
                    self.sync_native_waits_count();
                }
                NvResult::Success
            }
            _ => NvResult::NotImplemented,
        }
    }

    fn nvhost_ctrl_event_wait(&self, input: &[u8], output: &mut [u8]) -> NvResult {
        let mut buf = load_fixed::<16>(input);
        let fence_id = get_i32_le(&buf, 0);
        let threshold = get_u32_le(&buf, 4);
        let timeout = get_i32_le(&buf, 8);
        let Ok(id_u32) = u32::try_from(fence_id) else {
            store_fixed(output, &buf);
            return NvResult::BadParameter;
        };
        let Some(slot) = self.syncpoints.slot(id_u32) else {
            store_fixed(output, &buf);
            return NvResult::BadParameter;
        };
        put_u32_le(&mut buf, 12, slot.min_val);
        store_fixed(output, &buf);
        // Signed modular comparison matches Host1x syncpoint wrap-around semantics.
        if slot.min_val.wrapping_sub(threshold).cast_signed() >= 0 {
            NvResult::Success
        } else if timeout == 0 {
            NvResult::Timeout
        } else {
            // The caller waits, or records an `UnknownNvdrvIoctl` gap when nothing would end that.
            NvResult::NotImplemented
        }
    }

    // -------------------------------------------------------------------------
    // Device 3: /dev/nvhost-ctrl-gpu (group 'G' = 0x47)
    // -------------------------------------------------------------------------

    fn nvhost_ctrl_gpu_ioctl1(
        &mut self,
        ioctl: Ioctl,
        input: &[u8],
        output: &mut [u8],
        gpu_ticks: u64,
    ) -> NvResult {
        if ioctl.group != b'G' {
            return NvResult::NotImplemented;
        }
        match ioctl.cmd {
            0x01 => {
                let mut buf = load_fixed::<4>(input);
                put_u32_le(&mut buf, 0, 1);
                store_fixed(output, &buf);
                NvResult::Success
            }
            0x02 => {
                const INFO: [u32; 10] =
                    [0x20, 0x20, 0x400, 0x800, 0x20, 0x20, 0xC0, 0x20, 0x40, 0x10];
                let mut buf = [0u8; 40];
                for (i, &val) in INFO.iter().enumerate() {
                    if let Some(off) = i.checked_mul(4) {
                        put_u32_le(&mut buf, off, val);
                    }
                }
                store_fixed(output, &buf);
                NvResult::Success
            }
            0x03 => self.zbc_set_table(input, output),
            0x04 => self.zbc_query_table(input, output),
            0x05 => {
                let packet = build_gpu_characteristics_packet();
                store_fixed(output, &packet);
                NvResult::Success
            }
            0x06 => {
                let mut buf = load_fixed::<24>(input);
                let mask_buf_size = get_u32_le(&buf, 0);
                if mask_buf_size != 0 {
                    put_u32_le(&mut buf, 16, 3);
                }
                store_fixed(output, &buf);
                NvResult::Success
            }
            0x07 => {
                let buf = load_fixed::<8>(input);
                store_fixed(output, &buf);
                NvResult::Success
            }
            0x14 => {
                let mut buf = [0u8; 8];
                put_u32_le(&mut buf, 0, 7);
                put_u32_le(&mut buf, 4, 1);
                store_fixed(output, &buf);
                NvResult::Success
            }
            0x15 => {
                let mut buf = [0u8; 4];
                put_u32_le(&mut buf, 0, 100);
                store_fixed(output, &buf);
                NvResult::Success
            }
            0x1C => {
                let mut buf = [0u8; 16];
                put_u64_le(&mut buf, 0, gpu_ticks);
                store_fixed(output, &buf);
                NvResult::Success
            }
            _ => NvResult::NotImplemented,
        }
    }

    fn nvhost_ctrl_gpu_ioctl3(
        ioctl: Ioctl,
        input: &[u8],
        output: &mut [u8],
        inline_output: &mut [u8],
        native_abi: bool,
        native_gpu_profile: Option<u32>,
    ) -> NvResult {
        if ioctl.group != b'G' {
            return NvResult::NotImplemented;
        }
        match ioctl.cmd {
            0x05 => {
                if ioctl.raw == 0xC0E0_4705 || ioctl.raw == 0xC0E8_4705 {
                    if !native_abi {
                        return NvResult::NotImplemented;
                    }
                    let extended = ioctl.raw == 0xC0E8_4705;
                    let native_size = if extended {
                        EXTENDED_NATIVE_GPU_CHAR_SIZE
                    } else {
                        NATIVE_GPU_CHAR_SIZE
                    };
                    let packet_size = 0x10_usize.saturating_add(native_size);
                    if input.len() < packet_size
                        || output.len() < packet_size
                        || inline_output.len() < native_size
                    {
                        return NvResult::BadParameter;
                    }
                    let native = build_native_gpu_characteristics(extended, native_gpu_profile);
                    output.fill(0);
                    inline_output.fill(0);
                    if let (Some(dst), Some(src)) = (output.get_mut(0..0x10), input.get(0..0x10)) {
                        dst.copy_from_slice(src);
                    }
                    put_u64_le(output, 0, u64::try_from(native_size).unwrap_or(0));
                    if let Some(dst) = output.get_mut(0x10..packet_size) {
                        dst.copy_from_slice(&native);
                    }
                    if let Some(dst) = inline_output.get_mut(0..native_size) {
                        dst.copy_from_slice(&native);
                    }
                    return NvResult::Success;
                }
                let packet = build_gpu_characteristics_packet();
                store_fixed(output, &packet);
                let gc = build_gpu_characteristics_struct();
                store_fixed(inline_output, &gc);
                NvResult::Success
            }
            0x06 => {
                let mut buf = load_fixed::<24>(input);
                let mask_buf_size = get_u32_le(&buf, 0);
                if mask_buf_size != 0 {
                    put_u32_le(&mut buf, 16, 3);
                }
                let tcp_mask = get_u32_le(&buf, 16);
                store_fixed(output, &buf);
                store_fixed(inline_output, &tcp_mask.to_le_bytes());
                NvResult::Success
            }
            0x13 if native_abi => {
                // NVGPU_GPU_IOCTL_VSMS_MAPPING: 1 GPC with 2 TPCs of 2 SMs each (4 virtual SMs).
                const SM_COUNT: usize = 4;
                if ioctl.raw != 0xC008_4713
                    || input.len() != 8
                    || output.len() != 8
                    || inline_output.len() < SM_COUNT * 2
                {
                    return NvResult::BadParameter;
                }
                store_fixed(output, input);
                for sm in 0..SM_COUNT {
                    let off = sm.saturating_mul(2);
                    if let Some(slot) = inline_output.get_mut(off) {
                        *slot = 0; // gpc_index
                    }
                    if let Some(slot) = inline_output.get_mut(off.saturating_add(1)) {
                        *slot = u8::try_from(sm / 2).unwrap_or(0); // tpc_index
                    }
                }
                NvResult::Success
            }
            _ => NvResult::NotImplemented,
        }
    }

    fn zbc_set_table(&mut self, input: &[u8], output: &mut [u8]) -> NvResult {
        let buf = load_fixed::<44>(input);
        let color_ds = [
            get_u32_le(&buf, 0),
            get_u32_le(&buf, 4),
            get_u32_le(&buf, 8),
            get_u32_le(&buf, 12),
        ];
        let color_l2 = [
            get_u32_le(&buf, 16),
            get_u32_le(&buf, 20),
            get_u32_le(&buf, 24),
            get_u32_le(&buf, 28),
        ];
        let depth = get_u32_le(&buf, 32);
        let format = get_u32_le(&buf, 36);
        let zbc_type = get_u32_le(&buf, 40);

        let res = match zbc_type {
            1 => {
                if let Some(existing) = self.zbc.colors.iter_mut().find(|e| {
                    e.format == format && e.color_ds == color_ds && e.color_l2 == color_l2
                }) {
                    existing.ref_cnt = existing.ref_cnt.saturating_add(1);
                } else {
                    self.zbc.colors.push(ZbcColorEntry {
                        color_ds,
                        color_l2,
                        format,
                        ref_cnt: 1,
                    });
                }
                NvResult::Success
            }
            2 => {
                if let Some(existing) = self
                    .zbc
                    .depths
                    .iter_mut()
                    .find(|e| e.format == format && e.depth == depth)
                {
                    existing.ref_cnt = existing.ref_cnt.saturating_add(1);
                } else {
                    self.zbc.depths.push(ZbcDepthEntry {
                        depth,
                        format,
                        ref_cnt: 1,
                    });
                }
                NvResult::Success
            }
            _ => NvResult::BadParameter,
        };
        store_fixed(output, &buf);
        res
    }

    fn zbc_query_table(&self, input: &[u8], output: &mut [u8]) -> NvResult {
        let mut buf = load_fixed::<52>(input);
        let zbc_type = get_u32_le(&buf, 44);
        let index = get_u32_le(&buf, 48);

        let res = match zbc_type {
            1 => {
                if let Ok(idx) = usize::try_from(index)
                    && let Some(entry) = self.zbc.colors.get(idx)
                {
                    for (i, &c) in entry.color_ds.iter().enumerate() {
                        if let Some(off) = i.checked_mul(4) {
                            put_u32_le(&mut buf, off, c);
                        }
                    }
                    for (i, &c) in entry.color_l2.iter().enumerate() {
                        if let Some(off) = i.checked_mul(4).and_then(|v| v.checked_add(16)) {
                            put_u32_le(&mut buf, off, c);
                        }
                    }
                    put_u32_le(&mut buf, 32, 0);
                    put_u32_le(&mut buf, 36, entry.ref_cnt);
                    put_u32_le(&mut buf, 40, entry.format);
                    put_u32_le(
                        &mut buf,
                        48,
                        u32::try_from(self.zbc.colors.len()).unwrap_or(u32::MAX),
                    );
                    NvResult::Success
                } else {
                    NvResult::BadParameter
                }
            }
            2 => {
                if let Ok(idx) = usize::try_from(index)
                    && let Some(entry) = self.zbc.depths.get(idx)
                {
                    if let Some(head) = buf.get_mut(0..32) {
                        head.fill(0);
                    }
                    put_u32_le(&mut buf, 32, entry.depth);
                    put_u32_le(&mut buf, 36, entry.ref_cnt);
                    put_u32_le(&mut buf, 40, entry.format);
                    put_u32_le(
                        &mut buf,
                        48,
                        u32::try_from(self.zbc.depths.len()).unwrap_or(u32::MAX),
                    );
                    NvResult::Success
                } else {
                    NvResult::BadParameter
                }
            }
            _ => NvResult::BadParameter,
        };
        store_fixed(output, &buf);
        res
    }

    // -------------------------------------------------------------------------
    // Device 4: /dev/nvhost-as-gpu (group 'A' = 0x41)
    // -------------------------------------------------------------------------

    fn nvhost_as_gpu_ioctl1(
        &mut self,
        fd: i32,
        ioctl: Ioctl,
        input: &[u8],
        output: &mut [u8],
        native_abi: bool,
    ) -> NvResult {
        if ioctl.group != b'A' {
            return NvResult::NotImplemented;
        }
        match ioctl.cmd {
            0x01 => self.as_bind_channel(fd, input, output),
            0x02 => self.as_allocate_space(fd, input, output, native_abi),
            0x03 => self.as_free_space(fd, input, output),
            0x05 => self.as_unmap_buffer(fd, input, output),
            0x06 => self.as_map_buffer_ex(fd, input, output),
            0x08 => self.as_get_va_regions(fd, input, output, None, native_abi),
            0x09 => self.as_alloc_as_ex(fd, input, output, native_abi),
            0x0B => self.as_get_syncpoint_shim_info(fd, input, output, native_abi),
            0x0C => self.as_modify_kind(fd, input, output, native_abi),
            0x0D if native_abi => self.as_native_remap_ioctl(fd, input, output),
            0x14 => self.as_remap(fd, input, output),
            _ => NvResult::NotImplemented,
        }
    }

    fn nvhost_as_gpu_ioctl3(
        &self,
        fd: i32,
        ioctl: Ioctl,
        input: &[u8],
        output: &mut [u8],
        inline_output: &mut [u8],
        native_abi: bool,
    ) -> NvResult {
        if ioctl.group != b'A' {
            return NvResult::NotImplemented;
        }
        match ioctl.cmd {
            0x08 => self.as_get_va_regions(fd, input, output, Some(inline_output), native_abi),
            _ => NvResult::NotImplemented,
        }
    }

    fn as_get_syncpoint_shim_info(
        &mut self,
        fd: i32,
        input: &[u8],
        output: &mut [u8],
        native_abi: bool,
    ) -> NvResult {
        let mut buf = load_fixed::<16>(input);
        let (is_native, va_split, existing_shim) = match self.open_fds.get(&fd) {
            Some(OpenDevice::HostAsGpu(as_gpu)) if as_gpu.initialised => (
                native_abi || as_gpu.native_abi,
                as_gpu.va_range_split,
                as_gpu.syncpoint_shim_va,
            ),
            _ => {
                store_fixed(output, &buf);
                return NvResult::NotSupported;
            }
        };
        if !is_native || va_split < NVDRV_PAGE_SIZE {
            store_fixed(output, &buf);
            return NvResult::NotSupported;
        }
        let shim_va = if let Some(va) = existing_shim {
            va
        } else {
            let address = va_split.saturating_sub(NVDRV_PAGE_SIZE);
            let mut alloc_in = [0u8; 24];
            let mut alloc_out = [0u8; 24];
            put_u32_le(&mut alloc_in, 0, 1); // pages
            put_u32_le(
                &mut alloc_in,
                4,
                u32::try_from(NVDRV_PAGE_SIZE).unwrap_or(0x1000),
            );
            put_u32_le(&mut alloc_in, 8, MAPPING_FLAG_FIXED);
            put_u64_le(&mut alloc_in, 16, address);
            let res = self.as_allocate_space(fd, &alloc_in, &mut alloc_out, true);
            if res != NvResult::Success {
                store_fixed(output, &buf);
                return res;
            }
            if let Some(OpenDevice::HostAsGpu(as_gpu)) = self.open_fds.get_mut(&fd) {
                as_gpu.syncpoint_shim_va = Some(address);
            }
            address
        };
        put_u64_le(&mut buf, 0, shim_va);
        put_u32_le(&mut buf, 8, 4); // stride = sizeof(u32)
        put_u32_le(&mut buf, 12, u32::try_from(MAX_SYNCPOINTS).unwrap_or(192));
        store_fixed(output, &buf);
        NvResult::Success
    }

    fn as_modify_kind(
        &mut self,
        fd: i32,
        input: &[u8],
        output: &mut [u8],
        native_abi: bool,
    ) -> NvResult {
        let buf = load_fixed::<32>(input);
        let compressed_kind = u16::from_le_bytes([buf[0], buf[1]]);
        let uncompressed_kind = u16::from_le_bytes([buf[2], buf[3]]);
        let reserved = get_u32_le(&buf, 4);
        let buffer_offset = get_u64_le(&buf, 8);
        let size = get_u64_le(&buf, 16);
        let mapping_base = get_u64_le(&buf, 24);
        store_fixed(output, &buf);

        if reserved != 0
            || uncompressed_kind > 255
            || (compressed_kind > 255 && compressed_kind != 0xFFFF)
            || size == 0
            || !size.is_multiple_of(NVDRV_PAGE_SIZE)
        {
            return NvResult::BadParameter;
        }
        let Some(address) = mapping_base.checked_add(buffer_offset) else {
            return NvResult::BadParameter;
        };
        if !address.is_multiple_of(NVDRV_PAGE_SIZE) {
            return NvResult::BadParameter;
        }

        if !native_abi {
            let Some(OpenDevice::HostAsGpu(as_gpu)) = self.open_fds.get(&fd) else {
                return NvResult::FileNotFound;
            };
            if !as_gpu.initialised {
                return NvResult::BadParameter;
            }
            let Some((&map_start, mapping)) = as_gpu.mapping_map.range(..=address).next_back()
            else {
                return NvResult::BadParameter;
            };
            let delta = address.saturating_sub(map_start);
            if delta >= mapping.size || size > mapping.size.saturating_sub(delta) {
                return NvResult::BadParameter;
            }
            return NvResult::NotSupported;
        }

        let req_u8 = if compressed_kind == 0xFFFF {
            u8::try_from(uncompressed_kind).unwrap_or(0)
        } else {
            u8::try_from(compressed_kind).unwrap_or(0)
        };
        let fb_u8 = u8::try_from(uncompressed_kind).unwrap_or(0);
        self.as_modify_native_kind(fd, address, size, req_u8, fb_u8)
            .map_or_else(|err| err, |_| NvResult::Success)
    }

    /// Initializes a `/dev/nvhost-as-gpu` address space with default 128 KiB big pages (used by `IGpuSession`).
    pub(crate) fn as_init_native(&mut self, fd: i32) -> NvResult {
        let mut input = [0u8; 40];
        let mut output = [0u8; 40];
        put_u32_le(&mut input, 8, DEFAULT_BIG_PAGE_SIZE);
        self.as_alloc_as_ex(fd, &input, &mut output, true)
    }

    /// Returns `(va_start, va_end_inclusive)` for an initialized `/dev/nvhost-as-gpu` fd.
    pub(crate) fn as_va_bounds(&self, fd: i32) -> Option<(u64, u64)> {
        let OpenDevice::HostAsGpu(as_gpu) = self.open_fds.get(&fd)? else {
            return None;
        };
        if !as_gpu.initialised {
            return None;
        }
        let small = as_gpu.small_page_allocator.as_ref()?;
        let big = as_gpu.big_page_allocator.as_ref()?;
        let begin = u64::from(small.start_page) << SMALL_PAGE_BITS;
        let big_end = u64::from(big.limit_page) << as_gpu.big_page_size_bits;
        Some((begin, big_end.saturating_sub(1)))
    }

    /// Maps a 4 KiB-aligned native GPU buffer at a fixed GPU VA in `fd` (used by `IGpuWorker`).
    pub(crate) fn as_map_native_4k(
        &mut self,
        fd: i32,
        handle_id: u32,
        address: u64,
        buffer_offset: u64,
        size: u64,
        kind: u8,
    ) -> NvResult {
        if size == 0
            || !address.is_multiple_of(NVDRV_PAGE_SIZE)
            || !size.is_multiple_of(NVDRV_PAGE_SIZE)
            || !buffer_offset.is_multiple_of(NVDRV_PAGE_SIZE)
        {
            return NvResult::BadParameter;
        }
        let Some(handle) = self.nvmap.get(handle_id).cloned() else {
            return NvResult::BadParameter;
        };
        if !handle.allocated
            || buffer_offset > handle.size
            || size > handle.size.saturating_sub(buffer_offset)
        {
            return NvResult::BadParameter;
        }
        let Ok(pages) = u32::try_from(size >> SMALL_PAGE_BITS) else {
            return NvResult::BadParameter;
        };
        {
            let Some(OpenDevice::HostAsGpu(as_gpu)) = self.open_fds.get(&fd) else {
                return NvResult::FileNotFound;
            };
            if !as_gpu.initialised
                || address < as_gpu.va_range_start
                || address >= as_gpu.va_range_split
                || size > as_gpu.va_range_split.saturating_sub(address)
            {
                return NvResult::BadParameter;
            }
            if let Some(end) = address.checked_add(size) {
                if let Some((&next_va, _)) = as_gpu.allocation_map.range(address..).next()
                    && next_va < end
                {
                    return NvResult::BadParameter;
                }
                if let Some((&prev_va, prev)) = as_gpu.allocation_map.range(..address).next_back()
                    && prev_va.saturating_add(prev.size) > address
                {
                    return NvResult::BadParameter;
                }
            } else {
                return NvResult::BadParameter;
            }
        }
        let mut alloc_in = [0u8; 24];
        let mut alloc_out = [0u8; 24];
        put_u32_le(&mut alloc_in, 0, pages);
        put_u32_le(
            &mut alloc_in,
            4,
            u32::try_from(NVDRV_PAGE_SIZE).unwrap_or(0x1000),
        );
        put_u32_le(&mut alloc_in, 8, MAPPING_FLAG_FIXED);
        put_u64_le(&mut alloc_in, 16, address);
        let res = self.as_allocate_space(fd, &alloc_in, &mut alloc_out, true);
        if res != NvResult::Success {
            return res;
        }
        let Some(device_va) = handle.guest_va.checked_add(buffer_offset) else {
            let _ = self.as_unmap_native_4k(fd, address, size);
            return NvResult::BadParameter;
        };
        let can_pin = self.nvmap.can_pin(handle_id, 1);
        let Ok(offset_i64) = i64::try_from(address) else {
            let _ = self.as_unmap_native_4k(fd, address, size);
            return NvResult::BadParameter;
        };
        match self.as_map_buffer_ex_commit(
            fd, handle_id, 0x1000, device_va, size, offset_i64, true, can_pin, kind,
        ) {
            Ok(_) => {
                let _ = self.nvmap.pin(handle_id);
                NvResult::Success
            }
            Err(err) => {
                let _ = self.as_unmap_native_4k(fd, address, size);
                err
            }
        }
    }

    /// Dynamically allocates a free 4 KiB-aligned GPU VA range in `fd` and maps `[buffer_offset ..
    /// buffer_offset + size)` of `handle_id` into it (Switch 2 `IGraphicsSupervisor` cmd `426`,
    /// matching Vibeden `nvhost_as_gpu::MapNativeImage`).
    pub(crate) fn as_map_native_image_4k(
        &mut self,
        fd: i32,
        handle_id: u32,
        buffer_offset: u64,
        size: u64,
        kind: u8,
    ) -> Result<u64, NvResult> {
        if size == 0
            || !size.is_multiple_of(NVDRV_PAGE_SIZE)
            || !buffer_offset.is_multiple_of(NVDRV_PAGE_SIZE)
        {
            return Err(NvResult::BadParameter);
        }
        let Some(handle) = self.nvmap.get(handle_id).cloned() else {
            return Err(NvResult::BadParameter);
        };
        if !handle.allocated
            || buffer_offset > handle.size
            || size > handle.size.saturating_sub(buffer_offset)
        {
            return Err(NvResult::BadParameter);
        }
        let Ok(pages) = u32::try_from(size >> SMALL_PAGE_BITS) else {
            return Err(NvResult::BadParameter);
        };
        let mut alloc_in = [0u8; 24];
        let mut alloc_out = [0u8; 24];
        put_u32_le(&mut alloc_in, 0, pages);
        put_u32_le(
            &mut alloc_in,
            4,
            u32::try_from(NVDRV_PAGE_SIZE).unwrap_or(0x1000),
        );
        let res = self.as_allocate_space(fd, &alloc_in, &mut alloc_out, true);
        if res != NvResult::Success {
            return Err(res);
        }
        let address = get_u64_le(&alloc_out, 16);
        let Some(device_va) = handle.guest_va.checked_add(buffer_offset) else {
            let _ = self.as_unmap_native_4k(fd, address, size);
            return Err(NvResult::BadParameter);
        };
        let can_pin = self.nvmap.can_pin(handle_id, 1);
        let Ok(offset_i64) = i64::try_from(address) else {
            let _ = self.as_unmap_native_4k(fd, address, size);
            return Err(NvResult::BadParameter);
        };
        match self.as_map_buffer_ex_commit(
            fd, handle_id, 0x1000, device_va, size, offset_i64, true, can_pin, kind,
        ) {
            Ok(_) => {
                let _ = self.nvmap.pin(handle_id);
                Ok(address)
            }
            Err(err) => {
                let _ = self.as_unmap_native_4k(fd, address, size);
                Err(err)
            }
        }
    }

    /// Reserves a 4 KiB-page sparse VA range at `address` in `fd` (used by `IGpuWorker`).
    pub(crate) fn as_reserve_native_sparse_4k(
        &mut self,
        fd: i32,
        address: u64,
        size: u64,
    ) -> NvResult {
        if size == 0
            || !address.is_multiple_of(NVDRV_PAGE_SIZE)
            || !size.is_multiple_of(NVDRV_PAGE_SIZE)
        {
            return NvResult::BadParameter;
        }
        let Ok(pages) = u32::try_from(size >> SMALL_PAGE_BITS) else {
            return NvResult::BadParameter;
        };
        {
            let Some(OpenDevice::HostAsGpu(as_gpu)) = self.open_fds.get(&fd) else {
                return NvResult::FileNotFound;
            };
            if !as_gpu.initialised
                || address < as_gpu.va_range_start
                || address >= as_gpu.va_range_split
                || size > as_gpu.va_range_split.saturating_sub(address)
            {
                return NvResult::BadParameter;
            }
        }
        let mut alloc_in = [0u8; 24];
        let mut alloc_out = [0u8; 24];
        put_u32_le(&mut alloc_in, 0, pages);
        put_u32_le(
            &mut alloc_in,
            4,
            u32::try_from(NVDRV_PAGE_SIZE).unwrap_or(0x1000),
        );
        put_u32_le(&mut alloc_in, 8, MAPPING_FLAG_FIXED | MAPPING_FLAG_SPARSE);
        put_u64_le(&mut alloc_in, 16, address);
        self.as_allocate_space(fd, &alloc_in, &mut alloc_out, true)
    }

    /// Unmaps and frees a 4 KiB-page native VA range in `fd` (used by `IGpuWorker`).
    pub(crate) fn as_unmap_native_4k(&mut self, fd: i32, address: u64, size: u64) -> NvResult {
        if size == 0
            || !address.is_multiple_of(NVDRV_PAGE_SIZE)
            || !size.is_multiple_of(NVDRV_PAGE_SIZE)
        {
            return NvResult::BadParameter;
        }
        let Ok(pages) = u32::try_from(size >> SMALL_PAGE_BITS) else {
            return NvResult::BadParameter;
        };
        let mut free_in = [0u8; 16];
        let mut free_out = [0u8; 16];
        put_u64_le(&mut free_in, 0, address);
        put_u32_le(&mut free_in, 8, pages);
        put_u32_le(
            &mut free_in,
            12,
            u32::try_from(NVDRV_PAGE_SIZE).unwrap_or(0x1000),
        );
        self.as_free_space(fd, &free_in, &mut free_out)
    }

    /// Updates the native PTE kind for an existing GPU VA mapping in `fd`, returning `selected`.
    pub(crate) fn as_modify_native_kind(
        &mut self,
        fd: i32,
        address: u64,
        size: u64,
        requested: u8,
        fallback: u8,
    ) -> Result<u8, NvResult> {
        let Some(kind) = select_native_memory_kind(requested, fallback) else {
            return Err(NvResult::NotSupported);
        };
        let Some(OpenDevice::HostAsGpu(as_gpu)) = self.open_fds.get_mut(&fd) else {
            return Err(NvResult::FileNotFound);
        };
        if !as_gpu.initialised {
            return Err(NvResult::BadParameter);
        }
        let Some((&map_start, mapping)) = as_gpu.mapping_map.range_mut(..=address).next_back()
        else {
            return Err(NvResult::BadParameter);
        };
        let delta = address.saturating_sub(map_start);
        if delta >= mapping.size || size > mapping.size.saturating_sub(delta) {
            return Err(NvResult::BadParameter);
        }
        mapping.kind = kind.backend;
        as_gpu.bump_mapping_generation();
        self.mapping_generation.fetch_add(1, Ordering::Release);
        Ok(kind.selected)
    }

    /// Applies a Switch 2 `NativeRemap` batch (up to 65536 40-byte entries) atomically to `fd`.
    pub(crate) fn as_remap_native_sparse(
        &mut self,
        fd: i32,
        entries: &mut [NativeSparseRemapEntry],
    ) -> NvResult {
        if entries.is_empty() || entries.len() > MAX_NATIVE_REMAP_ENTRIES {
            return NvResult::BadParameter;
        }
        let (staged, pin_deltas, selected_kinds) = {
            let Some(OpenDevice::HostAsGpu(as_gpu)) = self.open_fds.get(&fd) else {
                return NvResult::FileNotFound;
            };
            if !as_gpu.initialised {
                return NvResult::BadParameter;
            }
            let mut staged = as_gpu.mapping_map.clone();
            let mut pin_deltas: BTreeMap<u32, i64> = BTreeMap::new();
            let mut selected_kinds: Vec<Option<NativeMemoryKind>> =
                Vec::with_capacity(entries.len());

            for entry in entries.iter() {
                let Some(range) = decode_native_sparse_remap(*entry) else {
                    return NvResult::BadParameter;
                };
                let Some(end) = range.address.checked_add(range.size) else {
                    return NvResult::BadParameter;
                };
                let Some((&alloc_base, alloc)) =
                    as_gpu.allocation_map.range(..=range.address).next_back()
                else {
                    return NvResult::BadParameter;
                };
                let Some(rel) = range.address.checked_sub(alloc_base) else {
                    return NvResult::BadParameter;
                };
                if !alloc.sparse
                    || alloc.big_pages
                    || rel > alloc.size
                    || range.size > alloc.size.saturating_sub(rel)
                {
                    return NvResult::BadParameter;
                }

                let (guest_va, selected) = if range.handle != 0 {
                    let Some(h) = self.nvmap.get(range.handle) else {
                        return NvResult::BadParameter;
                    };
                    if !h.allocated
                        || range.source_offset > h.size
                        || range.size > h.size.saturating_sub(range.source_offset)
                    {
                        return NvResult::BadParameter;
                    }
                    let req_k = if entry.kind == 0xFFFF {
                        entry.fallback_kind
                    } else {
                        entry.kind
                    };
                    let fb_k = if entry.fallback_kind == 0xFFFF {
                        req_k
                    } else {
                        entry.fallback_kind
                    };
                    if req_k > 255 || fb_k > 255 {
                        return NvResult::NotImplemented;
                    }
                    let Some(kind) = select_native_memory_kind(
                        u8::try_from(req_k).unwrap_or(0),
                        u8::try_from(fb_k).unwrap_or(0),
                    ) else {
                        return NvResult::NotImplemented;
                    };
                    let Some(gva) = h.guest_va.checked_add(range.source_offset) else {
                        return NvResult::BadParameter;
                    };
                    (gva, Some(kind))
                } else {
                    (0, None)
                };

                if let Err(err) = apply_staged_sparse_remap(
                    &mut staged,
                    &mut pin_deltas,
                    range.address,
                    end,
                    range.size,
                    range.handle,
                    guest_va,
                    false,
                    selected.map_or(0, |k| k.backend),
                ) {
                    return err;
                }
                selected_kinds.push(selected);
            }

            if staged.len() > MAX_NATIVE_REMAP_ENTRIES {
                return NvResult::InsufficientMemory;
            }
            for (&h, &delta) in &pin_deltas {
                if delta.is_positive() {
                    let Ok(extra) = u32::try_from(delta) else {
                        return NvResult::OverFlow;
                    };
                    if !self.nvmap.can_pin(h, extra) {
                        return NvResult::OverFlow;
                    }
                }
            }
            (staged, pin_deltas, selected_kinds)
        };

        let mut inval_ranges: Vec<(u64, u64)> = Vec::new();
        if let Some(OpenDevice::HostAsGpu(as_gpu)) = self.open_fds.get_mut(&fd) {
            for (&va, old) in &as_gpu.mapping_map {
                let unchanged = staged
                    .get(&va)
                    .is_some_and(|n| n.guest_va == old.guest_va && n.size == old.size);
                if !unchanged {
                    inval_ranges.push((va, va.saturating_add(old.size)));
                }
            }
            as_gpu.mapping_map = staged;
            as_gpu.bump_mapping_generation();
        }
        if inval_ranges.len() > GPU_INVALIDATION_LOG_CAP {
            self.invalidation_log.record_full_reset();
        } else {
            for (s, e) in inval_ranges {
                self.invalidation_log.record_range(s, e);
            }
        }
        self.mapping_generation.fetch_add(1, Ordering::Release);
        for (handle, delta) in pin_deltas {
            match delta.cmp(&0) {
                std::cmp::Ordering::Greater => {
                    for _ in 0..delta {
                        let _ = self.nvmap.pin(handle);
                    }
                }
                std::cmp::Ordering::Less => {
                    for _ in 0..delta.unsigned_abs() {
                        self.nvmap.unpin(handle);
                    }
                }
                std::cmp::Ordering::Equal => {}
            }
        }
        for (entry, selected) in entries.iter_mut().zip(selected_kinds) {
            if let Some(kind) = selected {
                if entry.kind != u16::from(kind.selected) {
                    entry.kind = 0xFFFF;
                }
                entry.fallback_kind = u16::from(kind.selected);
            }
        }
        NvResult::Success
    }

    fn as_native_remap_ioctl(&mut self, fd: i32, input: &[u8], output: &mut [u8]) -> NvResult {
        store_fixed(output, input);
        if input.is_empty() || !input.len().is_multiple_of(NATIVE_REMAP_ENTRY_SIZE) {
            return NvResult::BadParameter;
        }
        let count = input.len() / NATIVE_REMAP_ENTRY_SIZE;
        if count > MAX_NATIVE_REMAP_ENTRIES {
            return NvResult::BadParameter;
        }
        let mut entries = Vec::with_capacity(count);
        for chunk in input.as_chunks::<NATIVE_REMAP_ENTRY_SIZE>().0 {
            let Some(entry) = NativeSparseRemapEntry::decode(chunk) else {
                return NvResult::BadParameter;
            };
            entries.push(entry);
        }
        let res = self.as_remap_native_sparse(fd, &mut entries);
        if res == NvResult::Success {
            for (idx, entry) in entries.iter().enumerate() {
                let off = idx.saturating_mul(NATIVE_REMAP_ENTRY_SIZE);
                let end = off.saturating_add(NATIVE_REMAP_ENTRY_SIZE);
                if let Some(dst) = output.get_mut(off..end) {
                    dst.copy_from_slice(&entry.encode());
                }
            }
        }
        res
    }

    fn as_bind_channel(&mut self, fd: i32, input: &[u8], output: &mut [u8]) -> NvResult {
        let buf = load_fixed::<4>(input);
        let channel_fd = get_i32_le(&buf, 0);
        store_fixed(output, &buf);

        let as_init = matches!(
            self.open_fds.get(&fd),
            Some(OpenDevice::HostAsGpu(as_gpu)) if as_gpu.initialised
        );
        if !as_init {
            return NvResult::InvalidState;
        }
        let Some(OpenDevice::HostGpu(gpu)) = self.open_fds.get_mut(&channel_fd) else {
            return NvResult::BadParameter;
        };
        if gpu.gpfifo_allocated && gpu.bound_as_fd.is_some_and(|bound| bound != fd) {
            return NvResult::InvalidState;
        }
        gpu.bound_as_fd = Some(fd);
        if let Some(OpenDevice::HostAsGpu(as_gpu)) = self.open_fds.get(&fd) {
            as_gpu.bump_mapping_generation();
        }
        self.mapping_generation.fetch_add(1, Ordering::Release);
        NvResult::Success
    }

    fn as_alloc_as_ex(
        &mut self,
        fd: i32,
        input: &[u8],
        output: &mut [u8],
        native_abi: bool,
    ) -> NvResult {
        let buf = load_fixed::<40>(input);
        let flags = get_u32_le(&buf, 0);
        let shared_as_fd = get_i32_le(&buf, 4);
        let big_page_size_in = get_u32_le(&buf, 8);
        let reserved = get_u32_le(&buf, 12);
        let va_start_in = get_u64_le(&buf, 16);
        let va_end_in = get_u64_le(&buf, 24);
        let va_split_in = get_u64_le(&buf, 32);
        store_fixed(output, &buf);

        let is_native = match self.open_fds.get(&fd) {
            Some(OpenDevice::HostAsGpu(as_gpu)) => {
                if as_gpu.initialised {
                    return NvResult::InvalidState;
                }
                native_abi || as_gpu.native_abi
            }
            _ => return NvResult::FileNotFound,
        };

        let shared_parent_group = if is_native && shared_as_fd != 0 {
            if shared_as_fd == fd {
                return NvResult::BadParameter;
            }
            let Some(OpenDevice::HostAsGpu(parent)) = self.open_fds.get(&shared_as_fd) else {
                return NvResult::BadParameter;
            };
            if !parent.native_abi
                || !parent.initialised
                || !is_supported_native_as_view(
                    flags,
                    big_page_size_in,
                    reserved,
                    va_start_in,
                    va_split_in,
                    va_end_in,
                    parent.va_range_start,
                    parent.va_range_split,
                )
            {
                return NvResult::BadParameter;
            }
            Some(parent.shared_group)
        } else {
            None
        };

        // Switch 2 native SDK passes 0x1000 as its preferred 4 KiB allocation size; keep a
        // separate 64 KiB big-page pool internally matching NVDRV hardware behavior.
        let effective_big_in = if is_native && big_page_size_in == 0x1000 {
            0x1_0000
        } else {
            big_page_size_in
        };

        let big_page_size = if effective_big_in == 0 {
            DEFAULT_BIG_PAGE_SIZE
        } else {
            if !effective_big_in.is_power_of_two()
                || (effective_big_in & SUPPORTED_BIG_PAGE_SIZES) == 0
            {
                return NvResult::BadValue;
            }
            effective_big_in
        };
        let big_page_bits = big_page_size.trailing_zeros();

        let (va_start, va_split, va_end) = if shared_parent_group.is_some() {
            // Native small-pages-only view reserves inside the parent's region with empty big pool.
            (va_start_in, va_end_in, va_end_in)
        } else if va_start_in != 0 {
            if va_start_in > va_split_in || va_split_in > va_end_in {
                return NvResult::BadValue;
            }
            (va_start_in, va_split_in, va_end_in)
        } else if is_native {
            (NATIVE_VA_START, NATIVE_VA_SPLIT, NATIVE_VA_RANGE)
        } else {
            (
                u64::from(big_page_size) << VA_START_SHIFT,
                DEFAULT_VA_SPLIT,
                DEFAULT_VA_RANGE,
            )
        };

        let Ok(small_start) = u32::try_from(va_start >> SMALL_PAGE_BITS) else {
            return NvResult::BadValue;
        };
        let Ok(small_limit) = u32::try_from(va_split >> SMALL_PAGE_BITS) else {
            return NvResult::BadValue;
        };
        let Ok(big_start) = u32::try_from(va_split >> big_page_bits) else {
            return NvResult::BadValue;
        };
        let Ok(big_limit) = u32::try_from(va_end >> big_page_bits) else {
            return NvResult::BadValue;
        };

        let Some(OpenDevice::HostAsGpu(as_gpu)) = self.open_fds.get_mut(&fd) else {
            return NvResult::FileNotFound;
        };
        if let Some(group) = shared_parent_group {
            as_gpu.shared_group = group;
        }
        as_gpu.native_abi = is_native;
        as_gpu.big_page_size = big_page_size;
        as_gpu.big_page_size_bits = big_page_bits;
        as_gpu.va_range_start = va_start;
        as_gpu.va_range_split = va_split;
        as_gpu.va_range_end = va_end;
        as_gpu.small_page_allocator = Some(GpuVaAllocator::new(small_start, small_limit));
        as_gpu.big_page_allocator = Some(GpuVaAllocator::new(big_start, big_limit));
        as_gpu.initialised = true;
        NvResult::Success
    }

    fn as_allocate_space(
        &mut self,
        fd: i32,
        input: &[u8],
        output: &mut [u8],
        native_abi: bool,
    ) -> NvResult {
        let mut buf = load_fixed::<24>(input);
        let pages = get_u32_le(&buf, 0);
        let page_size = get_u32_le(&buf, 4);
        let flags = get_u32_le(&buf, 8);
        let req_offset = get_u64_le(&buf, 16);

        let res = (|| {
            let Some(OpenDevice::HostAsGpu(as_gpu)) = self.open_fds.get_mut(&fd) else {
                return NvResult::FileNotFound;
            };
            if !as_gpu.initialised || pages == 0 {
                return NvResult::BadValue;
            }
            let is_small = u64::from(page_size) == NVDRV_PAGE_SIZE;
            let is_big = page_size == as_gpu.big_page_size;
            if !is_small && !is_big {
                return NvResult::BadValue;
            }
            let is_fixed = (flags & MAPPING_FLAG_FIXED) != 0;
            let is_sparse = (flags & MAPPING_FLAG_SPARSE) != 0;
            if is_sparse && !is_big && !native_abi {
                return NvResult::NotImplemented;
            }
            let Some(size) = u64::from(pages).checked_mul(u64::from(page_size)) else {
                return NvResult::BadValue;
            };

            let bits = if is_big {
                as_gpu.big_page_size_bits
            } else {
                SMALL_PAGE_BITS
            };
            let allocator = if is_big {
                as_gpu.big_page_allocator.as_mut()
            } else {
                as_gpu.small_page_allocator.as_mut()
            };
            let Some(allocator) = allocator else {
                return NvResult::InvalidState;
            };

            let assigned_offset = if is_fixed {
                let ps_u64 = u64::from(page_size);
                if req_offset.checked_rem(ps_u64) != Some(0) {
                    return NvResult::BadValue;
                }
                let Ok(page_off) = u32::try_from(req_offset >> bits) else {
                    return NvResult::BadValue;
                };
                if !allocator.allocate_fixed(page_off, pages) {
                    return NvResult::InsufficientMemory;
                }
                req_offset
            } else {
                let Some(page_off) = allocator.allocate(pages) else {
                    return NvResult::InsufficientMemory;
                };
                u64::from(page_off) << bits
            };

            as_gpu.allocation_map.insert(
                assigned_offset,
                AsAllocation {
                    size,
                    page_size,
                    sparse: is_sparse,
                    big_pages: is_big,
                },
            );
            put_u64_le(&mut buf, 16, assigned_offset);
            NvResult::Success
        })();

        store_fixed(output, &buf);
        res
    }

    fn as_free_space(&mut self, fd: i32, input: &[u8], output: &mut [u8]) -> NvResult {
        let buf = load_fixed::<16>(input);
        let offset = get_u64_le(&buf, 0);
        let pages = get_u32_le(&buf, 8);
        let page_size = get_u32_le(&buf, 12);
        store_fixed(output, &buf);

        let Some(expected_size) = u64::from(pages).checked_mul(u64::from(page_size)) else {
            return NvResult::BadValue;
        };

        let mut handles_to_unpin = Vec::new();
        let mut inval_ranges: Vec<(u64, u64)> = Vec::new();
        let res = {
            let Some(OpenDevice::HostAsGpu(as_gpu)) = self.open_fds.get_mut(&fd) else {
                return NvResult::FileNotFound;
            };
            if !as_gpu.initialised {
                return NvResult::BadValue;
            }
            let valid = as_gpu
                .allocation_map
                .get(&offset)
                .is_some_and(|a| a.page_size == page_size && a.size == expected_size);
            if !valid {
                return NvResult::BadValue;
            }
            let Some(alloc) = as_gpu.allocation_map.remove(&offset) else {
                return NvResult::BadValue;
            };
            let alloc_end = offset.saturating_add(alloc.size);
            let mapping_keys: Vec<u64> = as_gpu
                .mapping_map
                .range(offset..alloc_end)
                .map(|(&va, _)| va)
                .collect();
            for mapping_offset in mapping_keys {
                if let Some(m) = as_gpu.mapping_map.remove(&mapping_offset) {
                    inval_ranges.push((m.gpu_va, m.gpu_va.saturating_add(m.size)));
                    handles_to_unpin.push(m.handle);
                }
            }
            if !handles_to_unpin.is_empty() {
                as_gpu.bump_mapping_generation();
            }
            let bits = if alloc.big_pages {
                as_gpu.big_page_size_bits
            } else {
                SMALL_PAGE_BITS
            };
            let allocator = if alloc.big_pages {
                as_gpu.big_page_allocator.as_mut()
            } else {
                as_gpu.small_page_allocator.as_mut()
            };
            if let Some(allocator) = allocator
                && let Ok(page_off) = u32::try_from(offset >> bits)
            {
                let _ = allocator.free(page_off, pages);
            }
            NvResult::Success
        };

        let bumped = !handles_to_unpin.is_empty();
        if !inval_ranges.is_empty() {
            if inval_ranges.len() > GPU_INVALIDATION_LOG_CAP {
                self.invalidation_log.record_full_reset();
            } else {
                for (s, e) in inval_ranges {
                    self.invalidation_log.record_range(s, e);
                }
            }
        }
        for handle in handles_to_unpin {
            self.nvmap.unpin(handle);
        }
        if bumped {
            self.mapping_generation.fetch_add(1, Ordering::Release);
            if self.gpu_backend_is_async {
                self.syncpoint_notify.note_async_unmap();
            }
        }
        res
    }

    fn as_map_buffer_ex(&mut self, fd: i32, input: &[u8], output: &mut [u8]) -> NvResult {
        let mut buf = load_fixed::<40>(input);
        let flags = get_u32_le(&buf, 0);
        let handle_id = get_u32_le(&buf, 8);
        let buffer_offset = get_i64_le(&buf, 16);
        let mapping_size = get_u64_le(&buf, 24);
        let offset = get_i64_le(&buf, 32);

        if (flags & MAPPING_FLAG_REMAP) != 0 {
            let res = self.as_map_buffer_ex_remap(fd, offset, mapping_size);
            store_fixed(output, &buf);
            return res;
        }

        let Some((orig_size, handle_align, handle_guest_va)) = self
            .nvmap
            .get_public(handle_id)
            .map(|h| (h.orig_size, h.align, h.guest_va))
        else {
            store_fixed(output, &buf);
            return NvResult::BadValue;
        };
        let size = if mapping_size != 0 {
            mapping_size
        } else {
            u64::from(orig_size)
        };
        let (Ok(buf_off_u64), true) = (u64::try_from(buffer_offset), size != 0) else {
            store_fixed(output, &buf);
            return NvResult::BadValue;
        };
        let Some(device_va) = handle_guest_va.checked_add(buf_off_u64) else {
            store_fixed(output, &buf);
            return NvResult::BadValue;
        };

        let is_fixed = (flags & MAPPING_FLAG_FIXED) != 0;
        let can_pin = self.nvmap.can_pin(handle_id, 1);
        let assigned = match self.as_map_buffer_ex_commit(
            fd,
            handle_id,
            handle_align,
            device_va,
            size,
            offset,
            is_fixed,
            can_pin,
            buf.get(4).copied().unwrap_or(0),
        ) {
            Ok(va) => va,
            Err(err) => {
                store_fixed(output, &buf);
                return err;
            }
        };

        let _ = self.nvmap.pin(handle_id);
        let Ok(assigned_i64) = i64::try_from(assigned) else {
            store_fixed(output, &buf);
            return NvResult::OverFlow;
        };
        put_i64_le(&mut buf, 32, assigned_i64);
        store_fixed(output, &buf);
        NvResult::Success
    }

    fn as_map_buffer_ex_remap(&self, fd: i32, offset: i64, mapping_size: u64) -> NvResult {
        let Some(OpenDevice::HostAsGpu(as_gpu)) = self.open_fds.get(&fd) else {
            return NvResult::FileNotFound;
        };
        if !as_gpu.initialised {
            return NvResult::BadValue;
        }
        if let Ok(va) = u64::try_from(offset)
            && let Some(existing) = as_gpu.mapping_map.get(&va)
            && existing.source == MappingSource::MapBufferEx
            && existing.size >= mapping_size
        {
            NvResult::Success
        } else {
            NvResult::BadValue
        }
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "internal helper splitting MapBufferEx commit from validation"
    )]
    fn as_map_buffer_ex_commit(
        &mut self,
        fd: i32,
        handle_id: u32,
        handle_align: u32,
        device_va: u64,
        size: u64,
        offset: i64,
        is_fixed: bool,
        can_pin: bool,
        kind: u8,
    ) -> Result<u64, NvResult> {
        let Some(OpenDevice::HostAsGpu(as_gpu)) = self.open_fds.get_mut(&fd) else {
            return Err(NvResult::FileNotFound);
        };
        if !as_gpu.initialised {
            return Err(NvResult::BadValue);
        }
        let big_page = handle_align != 0
            && u64::from(handle_align).checked_rem(u64::from(as_gpu.big_page_size)) == Some(0);

        if is_fixed {
            let va = u64::try_from(offset).map_err(|_| NvResult::BadValue)?;
            let end = va.checked_add(size).ok_or(NvResult::BadValue)?;
            let (&alloc_base, alloc) = as_gpu
                .allocation_map
                .range(..=va)
                .next_back()
                .ok_or(NvResult::BadValue)?;
            let rel = va.checked_sub(alloc_base).ok_or(NvResult::BadValue)?;
            let end_rel = rel.checked_add(size).ok_or(NvResult::BadValue)?;
            if end_rel > alloc.size {
                return Err(NvResult::BadValue);
            }
            if as_gpu.has_overlap(va, end) {
                return Err(NvResult::AlreadyAllocated);
            }
            if !can_pin {
                return Err(NvResult::OverFlow);
            }
            let use_big = alloc.big_pages && big_page;
            let is_sparse = alloc.sparse;
            as_gpu.mapping_map.insert(
                va,
                AsMapping {
                    handle: handle_id,
                    guest_va: device_va,
                    gpu_va: va,
                    size,
                    fixed: true,
                    big_page: use_big,
                    sparse_alloc: is_sparse,
                    kind,
                    source: MappingSource::MapBufferEx,
                },
            );
            as_gpu.bump_mapping_generation();
            self.mapping_generation.fetch_add(1, Ordering::Release);
            Ok(va)
        } else {
            if !can_pin {
                return Err(NvResult::OverFlow);
            }
            let (ps, bits) = if big_page {
                (u64::from(as_gpu.big_page_size), as_gpu.big_page_size_bits)
            } else {
                (NVDRV_PAGE_SIZE, SMALL_PAGE_BITS)
            };
            let aligned = align_up_u64(size, ps).ok_or(NvResult::BadValue)?;
            let pages = u32::try_from(aligned >> bits).map_err(|_| NvResult::BadValue)?;
            let page_off = {
                let allocator = if big_page {
                    as_gpu.big_page_allocator.as_mut()
                } else {
                    as_gpu.small_page_allocator.as_mut()
                };
                allocator
                    .and_then(|a| a.allocate(pages))
                    .ok_or(NvResult::InsufficientMemory)?
            };
            let va = u64::from(page_off) << bits;
            let invalid = va
                .checked_add(size)
                .is_none_or(|end| as_gpu.has_overlap(va, end));
            if invalid {
                let allocator = if big_page {
                    as_gpu.big_page_allocator.as_mut()
                } else {
                    as_gpu.small_page_allocator.as_mut()
                };
                if let Some(a) = allocator {
                    let _ = a.free(page_off, pages);
                }
                return Err(NvResult::OverFlow);
            }
            as_gpu.mapping_map.insert(
                va,
                AsMapping {
                    handle: handle_id,
                    guest_va: device_va,
                    gpu_va: va,
                    size,
                    fixed: false,
                    big_page,
                    sparse_alloc: false,
                    kind,
                    source: MappingSource::MapBufferEx,
                },
            );
            as_gpu.bump_mapping_generation();
            self.mapping_generation.fetch_add(1, Ordering::Release);
            Ok(va)
        }
    }

    fn as_unmap_buffer(&mut self, fd: i32, input: &[u8], output: &mut [u8]) -> NvResult {
        let buf = load_fixed::<8>(input);
        let offset = get_i64_le(&buf, 0);
        store_fixed(output, &buf);

        let unpinned_handle = {
            let Some(OpenDevice::HostAsGpu(as_gpu)) = self.open_fds.get_mut(&fd) else {
                return NvResult::FileNotFound;
            };
            if !as_gpu.initialised {
                return NvResult::BadValue;
            }
            if let Ok(va) = u64::try_from(offset)
                && as_gpu
                    .mapping_map
                    .get(&va)
                    .is_some_and(|m| m.source == MappingSource::MapBufferEx)
                && let Some(mapping) = as_gpu.mapping_map.remove(&va)
            {
                if !mapping.fixed {
                    let (ps, bits) = if mapping.big_page {
                        (u64::from(as_gpu.big_page_size), as_gpu.big_page_size_bits)
                    } else {
                        (NVDRV_PAGE_SIZE, SMALL_PAGE_BITS)
                    };
                    if let Some(aligned) = align_up_u64(mapping.size, ps)
                        && let Ok(page_off) = u32::try_from(mapping.gpu_va >> bits)
                        && let Ok(pages) = u32::try_from(aligned >> bits)
                    {
                        let allocator = if mapping.big_page {
                            as_gpu.big_page_allocator.as_mut()
                        } else {
                            as_gpu.small_page_allocator.as_mut()
                        };
                        if let Some(allocator) = allocator {
                            let _ = allocator.free(page_off, pages);
                        }
                    }
                }
                as_gpu.bump_mapping_generation();
                Some((
                    mapping.handle,
                    mapping.gpu_va,
                    mapping.gpu_va.saturating_add(mapping.size),
                ))
            } else {
                None
            }
        };

        if let Some((handle, va_start, va_end)) = unpinned_handle {
            self.invalidation_log.record_range(va_start, va_end);
            self.nvmap.unpin(handle);
            self.mapping_generation.fetch_add(1, Ordering::Release);
            if self.gpu_backend_is_async {
                self.syncpoint_notify.note_async_unmap();
            }
        }
        NvResult::Success
    }

    fn as_get_va_regions(
        &self,
        fd: i32,
        input: &[u8],
        output: &mut [u8],
        inline_output: Option<&mut [u8]>,
        native_abi: bool,
    ) -> NvResult {
        let mut buf = load_fixed::<GET_VA_REGIONS_SIZE>(input);
        let Some(OpenDevice::HostAsGpu(as_gpu)) = self.open_fds.get(&fd) else {
            store_fixed(output, &buf);
            return NvResult::FileNotFound;
        };
        if !as_gpu.initialised {
            store_fixed(output, &buf);
            return NvResult::BadValue;
        }
        let (Some(small), Some(big)) = (
            as_gpu.small_page_allocator.as_ref(),
            as_gpu.big_page_allocator.as_ref(),
        ) else {
            store_fixed(output, &buf);
            return NvResult::InvalidState;
        };

        let small_offset = u64::from(small.start_page) << SMALL_PAGE_BITS;
        let small_pages = u64::from(small.limit_page.saturating_sub(small.start_page));
        let big_offset = u64::from(big.start_page) << as_gpu.big_page_size_bits;
        let big_pages = u64::from(big.limit_page.saturating_sub(big.start_page));
        let single_region = (native_abi || as_gpu.native_abi) && big_pages == 0;

        put_u32_le(&mut buf, 8, if single_region { 24 } else { 48 });
        put_u32_le(&mut buf, 12, 0);

        let mut regions = [0u8; VA_REGION_SIZE * 2];
        put_u64_le(&mut regions, 0, small_offset);
        put_u32_le(&mut regions, 8, 0x1000);
        put_u32_le(&mut regions, 12, 0);
        put_u64_le(&mut regions, 16, small_pages);

        if !single_region {
            put_u64_le(&mut regions, 24, big_offset);
            put_u32_le(&mut regions, 32, as_gpu.big_page_size);
            put_u32_le(&mut regions, 36, 0);
            put_u64_le(&mut regions, 40, big_pages);
        }

        if let Some(dst) = buf.get_mut(16..64) {
            dst.copy_from_slice(&regions);
        }
        store_fixed(output, &buf);
        if let Some(inl) = inline_output {
            store_fixed(inl, &regions);
        }
        NvResult::Success
    }

    fn as_remap(&mut self, fd: i32, input: &[u8], output: &mut [u8]) -> NvResult {
        store_fixed(output, input);
        if !input.len().is_multiple_of(REMAP_ENTRY_SIZE) {
            return NvResult::InvalidSize;
        }

        // Pass 1 (dry-run on staged interval map): zero mutations to `as_gpu.mapping_map` or
        // `self.nvmap` until every entry and net pin delta is validated.
        let (staged, pin_deltas) = {
            let Some(OpenDevice::HostAsGpu(as_gpu)) = self.open_fds.get(&fd) else {
                return NvResult::FileNotFound;
            };
            if !as_gpu.initialised {
                return NvResult::BadValue;
            }
            let big_page_size = u64::from(as_gpu.big_page_size);
            let mut staged = as_gpu.mapping_map.clone();
            let mut pin_deltas: BTreeMap<u32, i64> = BTreeMap::new();

            for chunk in input.as_chunks::<REMAP_ENTRY_SIZE>().0 {
                let handle = get_u32_le(chunk, 4);
                let mem_off_pages = get_u32_le(chunk, 8);
                let as_off_pages = get_u32_le(chunk, 12);
                let big_pages = get_u32_le(chunk, 16);

                if big_pages == 0 {
                    return NvResult::BadValue;
                }
                let Some(va) = u64::from(as_off_pages).checked_mul(big_page_size) else {
                    return NvResult::BadValue;
                };
                let Some(size) = u64::from(big_pages).checked_mul(big_page_size) else {
                    return NvResult::BadValue;
                };
                let Some(end) = va.checked_add(size) else {
                    return NvResult::BadValue;
                };
                let Some((&alloc_base, alloc)) = as_gpu.allocation_map.range(..=va).next_back()
                else {
                    return NvResult::BadValue;
                };
                let Some(rel) = va.checked_sub(alloc_base) else {
                    return NvResult::BadValue;
                };
                let Some(end_rel) = rel.checked_add(size) else {
                    return NvResult::BadValue;
                };
                if end_rel > alloc.size || !alloc.sparse || !alloc.big_pages {
                    return NvResult::BadValue;
                }
                let guest_va = if handle != 0 {
                    let Some(h) = self.nvmap.get_public(handle) else {
                        return NvResult::BadValue;
                    };
                    h.guest_va
                        .saturating_add(u64::from(mem_off_pages).saturating_mul(big_page_size))
                } else {
                    0
                };

                if let Err(err) = apply_staged_sparse_remap(
                    &mut staged,
                    &mut pin_deltas,
                    va,
                    end,
                    size,
                    handle,
                    guest_va,
                    true,
                    0,
                ) {
                    return err;
                }
            }

            for (&h, &delta) in &pin_deltas {
                if delta.is_positive() {
                    let Ok(extra) = u32::try_from(delta) else {
                        return NvResult::OverFlow;
                    };
                    if !self.nvmap.can_pin(h, extra) {
                        return NvResult::OverFlow;
                    }
                }
            }

            (staged, pin_deltas)
        };

        // Pass 2 (infallible commit): replace `mapping_map` and apply exact pin deltas.
        let mut inval_ranges: Vec<(u64, u64)> = Vec::new();
        if let Some(OpenDevice::HostAsGpu(as_gpu)) = self.open_fds.get_mut(&fd) {
            for (&va, old) in &as_gpu.mapping_map {
                let unchanged = staged
                    .get(&va)
                    .is_some_and(|n| n.guest_va == old.guest_va && n.size == old.size);
                if !unchanged {
                    inval_ranges.push((va, va.saturating_add(old.size)));
                }
            }
            as_gpu.mapping_map = staged;
            as_gpu.bump_mapping_generation();
        }
        if inval_ranges.len() > GPU_INVALIDATION_LOG_CAP {
            self.invalidation_log.record_full_reset();
        } else {
            for (s, e) in inval_ranges {
                self.invalidation_log.record_range(s, e);
            }
        }
        self.mapping_generation.fetch_add(1, Ordering::Release);
        for (handle, delta) in pin_deltas {
            match delta.cmp(&0) {
                std::cmp::Ordering::Greater => {
                    for _ in 0..delta {
                        let _ = self.nvmap.pin(handle);
                    }
                }
                std::cmp::Ordering::Less => {
                    for _ in 0..delta.unsigned_abs() {
                        self.nvmap.unpin(handle);
                    }
                }
                std::cmp::Ordering::Equal => {}
            }
        }
        NvResult::Success
    }

    // -------------------------------------------------------------------------
    // Device 5: /dev/nvhost-gpu (groups 0x00, 'H' = 0x48, 'G' = 0x47)
    // and /dev/nvhost-tsg-gpu (group 'T' = 0x54, Switch 2)
    // -------------------------------------------------------------------------

    fn nvhost_tsg_gpu_ioctl1(
        &mut self,
        fd: i32,
        ioctl: Ioctl,
        input: &[u8],
        output: &mut [u8],
    ) -> (NvResult, Option<(i32, Option<u32>, u32)>) {
        if ioctl.raw == 0xC004_5408 {
            if input.len() != 4 || output.len() != 4 {
                return (NvResult::BadParameter, None);
            }
            let timeslice_us = get_u32_le(input, 0);
            if timeslice_us == 0 {
                return (NvResult::BadParameter, None);
            }
            if let Some(OpenDevice::HostTsgGpu(tsg)) = self.open_fds.get_mut(&fd) {
                tsg.timeslice_us = timeslice_us;
            }
            store_fixed(output, input);
            return (NvResult::Success, None);
        }
        if ioctl.raw != 0xC004_5401 && ioctl.raw != 0xC004_5402 && ioctl.raw != 0xC018_540B {
            return (NvResult::NotImplemented, None);
        }
        let extended = ioctl.raw == 0xC018_540B;
        let expected_len = if extended { 24 } else { 4 };
        if input.len() != expected_len || output.len() != expected_len {
            return (NvResult::BadParameter, None);
        }
        let channel_fd = get_i32_le(input, 0);
        if channel_fd < 0 {
            return (NvResult::BadParameter, None);
        }
        let subcontext_id = if extended {
            let sub = get_u32_le(input, 4);
            if sub >= NATIVE_GPU_SUBCONTEXT_COUNT
                || input
                    .get(8..)
                    .is_some_and(|rest| rest.iter().any(|&b| b != 0))
            {
                return (NvResult::BadParameter, None);
            }
            sub
        } else {
            0
        };

        if ioctl.cmd == 0x01 || ioctl.cmd == 0x0B {
            let (tsg_id, already_in_tsg, channel_count) = match self.open_fds.get(&fd) {
                Some(OpenDevice::HostTsgGpu(tsg)) => (
                    tsg.tsg_id,
                    tsg.channels.contains_key(&channel_fd),
                    tsg.channels.len(),
                ),
                _ => return (NvResult::FileNotFound, None),
            };
            if already_in_tsg {
                return (NvResult::Busy, None);
            }
            if channel_count >= usize::try_from(NATIVE_GPU_SUBCONTEXT_COUNT).unwrap_or(64) {
                return (NvResult::InsufficientMemory, None);
            }
            match self.open_fds.get_mut(&channel_fd) {
                Some(OpenDevice::HostGpu(gpu)) => {
                    if gpu.tsg_fd.is_some() {
                        return (NvResult::Busy, None);
                    }
                    gpu.tsg_id = Some(tsg_id);
                    gpu.tsg_fd = Some(fd);
                    gpu.tsg_subcontext = subcontext_id;
                }
                _ => return (NvResult::BadParameter, None),
            }
            if let Some(OpenDevice::HostTsgGpu(tsg)) = self.open_fds.get_mut(&fd) {
                tsg.channels.insert(channel_fd, subcontext_id);
            }
            store_fixed(output, input);
            (
                NvResult::Success,
                Some((channel_fd, Some(tsg_id), subcontext_id)),
            )
        } else {
            let was_bound = match self.open_fds.get_mut(&fd) {
                Some(OpenDevice::HostTsgGpu(tsg)) => tsg.channels.remove(&channel_fd).is_some(),
                _ => return (NvResult::FileNotFound, None),
            };
            if !was_bound {
                return (NvResult::BadParameter, None);
            }
            if let Some(OpenDevice::HostGpu(gpu)) = self.open_fds.get_mut(&channel_fd)
                && gpu.tsg_fd == Some(fd)
            {
                gpu.tsg_id = None;
                gpu.tsg_fd = None;
                gpu.tsg_subcontext = 0;
            }
            store_fixed(output, input);
            (NvResult::Success, Some((channel_fd, None, 0)))
        }
    }

    #[expect(
        clippy::too_many_arguments,
        clippy::too_many_lines,
        reason = "forwards ioctl1 parameters across /dev/nvhost-gpu command surface"
    )]
    fn nvhost_gpu_ioctl1(
        &mut self,
        state_arc: &Arc<Mutex<Self>>,
        fd: i32,
        ioctl: Ioctl,
        input: &[u8],
        output: &mut [u8],
        gpu_ticks: u64,
        native_abi: bool,
    ) -> (NvResult, Option<PendingGpuSubmit>, Option<(u64, usize)>) {
        match (ioctl.group, ioctl.cmd) {
            (0x00, 0x03) => {
                let mut buf = load_fixed::<8>(input);
                put_u32_le(&mut buf, 4, 0);
                store_fixed(output, &buf);
                (NvResult::Success, None, None)
            }
            (b'H', 0x01) => {
                let buf = load_fixed::<4>(input);
                let nvmap_fd = get_i32_le(&buf, 0);
                if let Some(OpenDevice::HostGpu(gpu)) = self.open_fds.get_mut(&fd) {
                    gpu.nvmap_fd = nvmap_fd;
                }
                store_fixed(output, &buf);
                (NvResult::Success, None, None)
            }
            (b'H', 0x03) => {
                let buf = load_fixed::<4>(input);
                let timeout = get_u32_le(&buf, 0);
                if let Some(OpenDevice::HostGpu(gpu)) = self.open_fds.get_mut(&fd) {
                    gpu.timeout = timeout;
                }
                store_fixed(output, &buf);
                (NvResult::Success, None, None)
            }
            (b'H', 0x08) => {
                let (r, p) = self.gpu_submit_gpfifo(
                    state_arc,
                    fd,
                    ioctl.is_out,
                    input,
                    None,
                    output,
                    false,
                    gpu_ticks,
                    native_abi,
                );
                (r, p, None)
            }
            (b'H', 0x09) => (
                self.gpu_alloc_obj_ctx(fd, input, output, native_abi),
                None,
                None,
            ),
            (b'H', 0x0B) => {
                let buf = load_fixed::<16>(input);
                if let Some(OpenDevice::HostGpu(gpu)) = self.open_fds.get_mut(&fd) {
                    gpu.zcull_gpu_va = get_u64_le(&buf, 0);
                    gpu.zcull_mode = get_u32_le(&buf, 8);
                }
                store_fixed(output, &buf);
                (NvResult::Success, None, None)
            }
            (b'H', 0x0C) => {
                let buf = load_fixed::<24>(input);
                let offset = get_u64_le(&buf, 0);
                let size = get_u64_le(&buf, 8);
                let mem = get_u32_le(&buf, 16);
                if let Some(OpenDevice::HostGpu(gpu)) = self.open_fds.get_mut(&fd) {
                    gpu.error_notifier_offset = offset;
                    gpu.error_notifier_size = size;
                    gpu.error_notifier_mem = mem;
                }
                let zero_fill = self.nvmap.get(mem).and_then(|h| {
                    if h.guest_va != 0
                        && size > 0
                        && size <= 0x1_0000
                        && offset.checked_add(size).is_some_and(|end| end <= h.size)
                    {
                        let va = h.guest_va.checked_add(offset)?;
                        let len = usize::try_from(size).ok()?;
                        Some((va, len))
                    } else {
                        None
                    }
                });
                store_fixed(output, &buf);
                (NvResult::Success, None, zero_fill)
            }
            (b'H', 0x0D) => {
                let buf = load_fixed::<4>(input);
                let prio = get_u32_le(&buf, 0);
                store_fixed(output, &buf);
                let timeslice = match prio {
                    0x32 => 1300,
                    0x64 => 2600,
                    0x96 => 5200,
                    _ => return (NvResult::BadParameter, None, None),
                };
                if let Some(OpenDevice::HostGpu(gpu)) = self.open_fds.get_mut(&fd) {
                    gpu.priority = prio;
                    gpu.timeslice = timeslice;
                }
                (NvResult::Success, None, None)
            }
            (b'H', 0x18 | 0x1A) => (self.gpu_alloc_gpfifo_ex(fd, input, output), None, None),
            (b'H', 0x1B) => {
                let (r, p) = self.gpu_submit_gpfifo(
                    state_arc,
                    fd,
                    ioctl.is_out,
                    input,
                    None,
                    output,
                    true,
                    gpu_ticks,
                    native_abi,
                );
                (r, p, None)
            }
            (b'H', 0x1D) => {
                let buf = load_fixed::<4>(input);
                let ts = get_u32_le(&buf, 0);
                store_fixed(output, &buf);
                if !(1000..=5000).contains(&ts) {
                    return (NvResult::BadParameter, None, None);
                }
                if let Some(OpenDevice::HostGpu(gpu)) = self.open_fds.get_mut(&fd) {
                    gpu.timeslice = ts;
                }
                (NvResult::Success, None, None)
            }
            (b'H', 0x1F) if native_abi && ioctl.raw == 0xC008_481F => {
                let buf = load_fixed::<8>(input);
                let graphics = get_u32_le(&buf, 0);
                let compute = get_u32_le(&buf, 4);
                store_fixed(output, &buf);
                let Some(OpenDevice::HostGpu(gpu)) = self.open_fds.get_mut(&fd) else {
                    return (NvResult::FileNotFound, None, None);
                };
                if !gpu.gpfifo_allocated {
                    return (NvResult::InvalidState, None, None);
                }
                if graphics > 1 || compute > 2 {
                    return (NvResult::NotSupported, None, None);
                }
                if graphics != 0 {
                    gpu.graphics_preemption_mode = graphics;
                }
                if compute != 0 {
                    gpu.compute_preemption_mode = compute;
                }
                (NvResult::Success, None, None)
            }
            (b'G', 0x14) => {
                let buf = load_fixed::<8>(input);
                let data = get_u64_le(&buf, 0);
                if let Some(OpenDevice::HostGpu(gpu)) = self.open_fds.get_mut(&fd) {
                    gpu.user_data = data;
                }
                store_fixed(output, &buf);
                (NvResult::Success, None, None)
            }
            (b'G', 0x15) => {
                let mut buf = load_fixed::<8>(input);
                if let Some(OpenDevice::HostGpu(gpu)) = self.open_fds.get(&fd) {
                    put_u64_le(&mut buf, 0, gpu.user_data);
                }
                store_fixed(output, &buf);
                (NvResult::Success, None, None)
            }
            _ => (NvResult::NotImplemented, None, None),
        }
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "forwards ioctl2 parameters and shared state handle for deferred GPU submit"
    )]
    fn nvhost_gpu_ioctl2(
        &mut self,
        state_arc: &Arc<Mutex<Self>>,
        fd: i32,
        ioctl: Ioctl,
        input: &[u8],
        inline_input: &[u8],
        output: &mut [u8],
        gpu_ticks: u64,
        native_abi: bool,
    ) -> (NvResult, Option<PendingGpuSubmit>) {
        if ioctl.group == b'H' && ioctl.cmd == 0x1B {
            self.gpu_submit_gpfifo(
                state_arc,
                fd,
                ioctl.is_out,
                input,
                Some(inline_input),
                output,
                false,
                gpu_ticks,
                native_abi,
            )
        } else {
            (NvResult::NotImplemented, None)
        }
    }

    fn gpu_alloc_obj_ctx(
        &mut self,
        fd: i32,
        input: &[u8],
        output: &mut [u8],
        native_abi: bool,
    ) -> NvResult {
        let mut buf = load_fixed::<16>(input);
        let class_num = get_u32_le(&buf, 0);
        let Some(OpenDevice::HostGpu(gpu)) = self.open_fds.get_mut(&fd) else {
            store_fixed(output, &buf);
            return NvResult::FileNotFound;
        };
        let allow_native = native_abi || gpu.native_abi;
        let slot_idx: usize = match class_num {
            0x902D => 0,
            0xB197 => 1,
            0xB1C0 => 2,
            0xA140 => 3,
            0xB0B5 => 4,
            0xB06F => 5,
            other if allow_native => {
                if let Some(slot) = native_gpu_context_slot(other) {
                    slot
                } else {
                    store_fixed(output, &buf);
                    return NvResult::BadParameter;
                }
            }
            _ => {
                store_fixed(output, &buf);
                return NvResult::BadParameter;
            }
        };
        let Some(slot) = gpu.ctx_objs.get_mut(slot_idx) else {
            store_fixed(output, &buf);
            return NvResult::BadParameter;
        };
        if slot.is_some() {
            store_fixed(output, &buf);
            return NvResult::AlreadyAllocated;
        }
        let obj_id = gpu.next_obj_id;
        gpu.next_obj_id = obj_id.saturating_add(1);
        *slot = Some(obj_id);
        put_u32_le(&mut buf, 4, 0);
        put_u64_le(&mut buf, 8, obj_id);
        store_fixed(output, &buf);
        NvResult::Success
    }

    fn gpu_alloc_gpfifo_ex(&mut self, fd: i32, input: &[u8], output: &mut [u8]) -> NvResult {
        let mut buf = load_fixed::<32>(input);
        let syncpoint_id = {
            let Some(OpenDevice::HostGpu(gpu)) = self.open_fds.get_mut(&fd) else {
                store_fixed(output, &buf);
                return NvResult::FileNotFound;
            };
            if gpu.gpfifo_allocated {
                store_fixed(output, &buf);
                return NvResult::AlreadyAllocated;
            }
            gpu.gpfifo_allocated = true;
            gpu.channel_syncpoint
        };
        let max_val = self
            .syncpoints
            .slot(syncpoint_id)
            .map_or(0, |slot| slot.max_val);
        let fence_id = i32::try_from(syncpoint_id).unwrap_or(0);
        put_i32_le(&mut buf, 12, fence_id);
        put_u32_le(&mut buf, 16, max_val);
        store_fixed(output, &buf);
        NvResult::Success
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "pure Step 2 validation and deferred Step 3 capture for all 3 SubmitGpfifo variants"
    )]
    fn gpu_submit_gpfifo(
        &mut self,
        state_arc: &Arc<Mutex<Self>>,
        fd: i32,
        ioctl_is_out: bool,
        input: &[u8],
        inline_input: Option<&[u8]>,
        output: &mut [u8],
        kickoff: bool,
        gpu_ticks: u64,
        native_abi: bool,
    ) -> (NvResult, Option<PendingGpuSubmit>) {
        let mut buf = load_fixed::<24>(input);
        let num_entries = get_u32_le(&buf, 8);
        let flags = get_u32_le(&buf, 12);
        let fence_val_in = get_u32_le(&buf, 20);

        let fence_wait = (flags & SUBMIT_FLAG_FENCE_WAIT) != 0;
        let fence_increment = (flags & SUBMIT_FLAG_FENCE_INCREMENT) != 0;
        let increment_value = (flags & SUBMIT_FLAG_INCREMENT_VALUE) != 0;

        if fence_wait && increment_value {
            store_fixed(output, &buf);
            return (NvResult::BadParameter, None);
        }

        if !has_enough_inline_entries(input, inline_input, kickoff, num_entries) {
            store_fixed(output, &buf);
            return (NvResult::InvalidSize, None);
        }

        let (syncpoint_id, bound_as_fd, tsg_id, chan_native) = {
            let Some(OpenDevice::HostGpu(gpu)) = self.open_fds.get(&fd) else {
                store_fixed(output, &buf);
                return (NvResult::FileNotFound, None);
            };
            (
                gpu.channel_syncpoint,
                gpu.bound_as_fd,
                gpu.tsg_id,
                gpu.native_abi,
            )
        };

        let is_native = native_abi || chan_native;
        let native_completion = if is_native && increment_value && !fence_increment {
            fence_val_in
        } else {
            0
        };
        if native_completion > 64 {
            store_fixed(output, &buf);
            return (NvResult::BadParameter, None);
        }

        let mut wait_fence = None;
        if fence_wait {
            let wait_fence_id = get_i32_le(&buf, 16);
            let wait_threshold = fence_val_in;
            let Ok(wait_id) = u32::try_from(wait_fence_id) else {
                store_fixed(output, &buf);
                return (NvResult::BadParameter, None);
            };
            let Some(slot) = self.syncpoints.slot(wait_id) else {
                store_fixed(output, &buf);
                return (NvResult::BadParameter, None);
            };
            if slot.min_val.wrapping_sub(wait_threshold).cast_signed() < 0 {
                if self.gpu_backend_is_async {
                    wait_fence = Some((wait_id, wait_threshold));
                } else {
                    self.gpfifo_submits_rejected = self.gpfifo_submits_rejected.saturating_add(1);
                    self.gpfifo_entries_rejected = self
                        .gpfifo_entries_rejected
                        .saturating_add(u64::from(num_entries));
                    store_fixed(output, &buf);
                    return (NvResult::NotImplemented, None);
                }
            }
        }

        // On the Switch 2 ABI the driver makes the increments of `INCREMENT_VALUE`; on Switch 1 the
        // guest declares with it how many its own commands make.
        let fence_delta = if fence_increment {
            2
        } else {
            native_completion
        };
        let in_band_increments = if increment_value && native_completion == 0 {
            fence_val_in
        } else {
            0
        };

        if num_entries == 0 {
            self.gpfifo_empty_submits = self.gpfifo_empty_submits.saturating_add(1);
        }

        // Without commands the driver's increments still come after the work already queued.
        if num_entries > 0 || self.gpu_backend_is_async {
            let Some(backend_arc) = self.gpu_backend.as_ref().map(Arc::clone) else {
                // No GPU pushbuffer backend attached: fail closed rather than silently discarding
                // entries and advancing the syncpoint.
                self.gpfifo_submits_rejected = self.gpfifo_submits_rejected.saturating_add(1);
                self.gpfifo_entries_rejected = self
                    .gpfifo_entries_rejected
                    .saturating_add(u64::from(num_entries));
                store_fixed(output, &buf);
                return (NvResult::NotImplemented, None);
            };

            let prepared = if num_entries == 0 {
                Ok(PendingGpfifoEntries::Inline(Vec::new()))
            } else {
                Self::prepare_gpfifo_entries(&buf, input, inline_input, kickoff, num_entries)
            };
            let pending_entries = match prepared {
                Ok(entries) => entries,
                Err(err) => {
                    self.gpfifo_submits_rejected = self.gpfifo_submits_rejected.saturating_add(1);
                    self.gpfifo_entries_rejected = self
                        .gpfifo_entries_rejected
                        .saturating_add(u64::from(num_entries));
                    store_fixed(output, &buf);
                    return (err, None);
                }
            };

            let as_view = self.snapshot_as_view(bound_as_fd);
            store_fixed(output, &buf);
            return (
                NvResult::Success,
                Some(PendingGpuSubmit {
                    channel_fd: fd,
                    tsg_id,
                    channel_syncpoint: syncpoint_id,
                    num_entries,
                    fence_delta,
                    in_band_increments,
                    wait_fence,
                    gpu_ticks,
                    header_buf: buf,
                    ioctl_is_out,
                    is_domain: false,
                    as_view,
                    entries: pending_entries,
                    backend: backend_arc,
                    nvdrv_state: Arc::clone(state_arc),
                }),
            );
        }

        if let Some(OpenDevice::HostGpu(gpu)) = self.open_fds.get_mut(&fd) {
            gpu.submit_count = gpu.submit_count.saturating_add(1);
        }

        let new_val = self
            .syncpoints
            .reserve(syncpoint_id, fence_delta.wrapping_add(in_band_increments))
            .unwrap_or(0);
        let _ = self.syncpoints.complete(syncpoint_id, fence_delta);

        let fence_id = i32::try_from(syncpoint_id).unwrap_or(0);
        put_u32_le(&mut buf, 12, 0);
        put_i32_le(&mut buf, 16, fence_id);
        put_u32_le(&mut buf, 20, new_val);
        store_fixed(output, &buf);
        (NvResult::Success, None)
    }

    fn prepare_gpfifo_entries(
        header: &[u8; 24],
        input: &[u8],
        inline_input: Option<&[u8]>,
        kickoff: bool,
        num_entries: u32,
    ) -> Result<PendingGpfifoEntries, NvResult> {
        let entry_count = usize::try_from(num_entries).map_err(|_| NvResult::InvalidSize)?;
        if entry_count > MAX_GPFIFO_ENTRIES_PER_SUBMIT {
            return Err(NvResult::InvalidSize);
        }
        let byte_len = entry_count.checked_mul(8).ok_or(NvResult::InvalidSize)?;
        if let Some(inl) = inline_input {
            let entries =
                decode_gpfifo_entries(inl.get(..byte_len)).ok_or(NvResult::InvalidSize)?;
            Ok(PendingGpfifoEntries::Inline(entries))
        } else if !kickoff {
            let entries =
                decode_gpfifo_entries(input.get(24..).and_then(|tail| tail.get(..byte_len)))
                    .ok_or(NvResult::InvalidSize)?;
            Ok(PendingGpfifoEntries::Inline(entries))
        } else {
            let gpfifo_va = get_u64_le(header, 0);
            if gpfifo_va == 0 {
                return Err(NvResult::InvalidAddress);
            }
            Ok(PendingGpfifoEntries::KickoffGuest {
                va: GuestVAddr::new(gpfifo_va),
                num_entries: entry_count,
            })
        }
    }

    fn snapshot_as_view(&self, bound_as_fd: Option<i32>) -> OwnedNvGpuAsView {
        let Some(as_gpu) = bound_as_fd.and_then(|as_fd| match self.open_fds.get(&as_fd) {
            Some(OpenDevice::HostAsGpu(state)) => Some(state.as_ref()),
            _ => None,
        }) else {
            return OwnedNvGpuAsView::unbound();
        };
        let global_gen = self.mapping_generation.load(Ordering::Acquire);
        let as_gen = as_gpu.mapping_generation();
        let group = as_gpu.shared_group;
        let address_space = view_address_space(bound_as_fd, group);
        let mut syncpoint_shim_va = as_gpu.syncpoint_shim_va;
        let mut has_shared_peer = false;
        if group != 0 {
            for dev in self.open_fds.values() {
                let OpenDevice::HostAsGpu(peer) = dev else {
                    continue;
                };
                if peer.shared_group == group && !std::ptr::eq(peer.as_ref(), as_gpu) {
                    has_shared_peer = true;
                    if syncpoint_shim_va.is_none() {
                        syncpoint_shim_va = peer.syncpoint_shim_va;
                    }
                }
            }
        }
        let eff_gen = if has_shared_peer { global_gen } else { as_gen };
        if let Ok(guard) = as_gpu.cached_view.lock()
            && let Some((cg, cag, cshim, ref arc)) = *guard
            && cg == global_gen
            && cag == as_gen
            && cshim == syncpoint_shim_va
        {
            return OwnedNvGpuAsView {
                address_space,
                mappings: Some(Arc::clone(arc)),
                mapping_generation: eff_gen,
                invalidation_log: self.invalidation_log,
                syncpoint_shim_va,
            };
        }
        let mut mappings = BTreeMap::new();
        for dev in self.open_fds.values() {
            let OpenDevice::HostAsGpu(peer) = dev else {
                continue;
            };
            let include = if group != 0 {
                peer.shared_group == group
            } else {
                std::ptr::eq(peer.as_ref(), as_gpu)
            };
            if !include {
                continue;
            }
            for (&map_va, mapping) in &peer.mapping_map {
                if let Some(handle) = self.nvmap.get(mapping.handle)
                    && handle.guest_va != 0
                {
                    mappings.insert(
                        map_va,
                        ResolvedGpuMapping {
                            guest_va: mapping.guest_va,
                            size: mapping.size,
                        },
                    );
                }
            }
        }
        let arc: Arc<[(u64, ResolvedGpuMapping)]> = Arc::from(
            mappings
                .into_iter()
                .collect::<Vec<(u64, ResolvedGpuMapping)>>(),
        );
        if let Ok(mut guard) = as_gpu.cached_view.lock() {
            *guard = Some((global_gen, as_gen, syncpoint_shim_va, Arc::clone(&arc)));
        }
        OwnedNvGpuAsView {
            address_space,
            mappings: Some(arc),
            mapping_generation: eff_gen,
            invalidation_log: self.invalidation_log,
            syncpoint_shim_va,
        }
    }

    // -------------------------------------------------------------------------
    // Devices 6-8: /dev/nvhost-nvdec, /dev/nvhost-nvdec1, /dev/nvhost-vic
    // -------------------------------------------------------------------------

    fn nvhost_multimedia_ioctl1(
        &mut self,
        state_arc: &Arc<Mutex<Self>>,
        fd: i32,
        ioctl: Ioctl,
        input: &[u8],
        output: &mut [u8],
    ) -> (NvResult, Option<PendingMultimediaSubmit>) {
        match (ioctl.group, ioctl.cmd) {
            (0x00, 0x01) => self.mm_submit(state_arc, fd, ioctl.is_out, input, None, output),
            (0x00, 0x02) => (self.mm_get_syncpoint(fd, input, output), None),
            (0x00, 0x03) => {
                if output.len() < 8 {
                    return (NvResult::InvalidSize, None);
                }
                let mut buf = load_fixed::<8>(input);
                put_u32_le(&mut buf, 4, 0);
                store_fixed(output, &buf);
                (NvResult::Success, None)
            }
            (0x00, 0x07) | (b'H', 0x03) => {
                if ioctl.is_out && output.len() < 4 {
                    return (NvResult::InvalidSize, None);
                }
                let buf = load_fixed::<4>(input);
                let timeout = get_u32_le(&buf, 0);
                if let Some(OpenDevice::HostMultimedia(mm)) = self.open_fds.get_mut(&fd) {
                    mm.timeout = timeout;
                }
                store_fixed(output, &buf);
                (NvResult::Success, None)
            }
            (0x00, 0x09) => (self.mm_map_buffer(fd, input, output), None),
            (0x00, 0x0A) => (self.mm_unmap_buffer(fd, input, output), None),
            (0x00, 0x23) => (self.mm_get_clk_rate(fd, input, output), None),
            (b'H', 0x01) => {
                if ioctl.is_out && output.len() < 4 {
                    return (NvResult::InvalidSize, None);
                }
                let buf = load_fixed::<4>(input);
                let nvmap_fd = get_i32_le(&buf, 0);
                if let Some(OpenDevice::HostMultimedia(mm)) = self.open_fds.get_mut(&fd) {
                    mm.nvmap_fd = nvmap_fd;
                }
                store_fixed(output, &buf);
                (NvResult::Success, None)
            }
            (b'H', 0x08 | 0x1B) => (self.mm_submit_gpfifo(fd, input, None, output), None),
            (b'H', 0x18 | 0x1A) => (self.mm_alloc_gpfifo_ex(fd, input, output), None),
            _ => (NvResult::NotImplemented, None),
        }
    }

    fn nvhost_nvjpg_ioctl1(
        &mut self,
        fd: i32,
        ioctl: Ioctl,
        input: &[u8],
        output: &mut [u8],
    ) -> NvResult {
        if ioctl.group != b'H' || ioctl.cmd != 0x01 {
            return NvResult::NotImplemented;
        }
        if ioctl.is_out && output.len() < 4 {
            return NvResult::InvalidSize;
        }
        let buf = load_fixed::<4>(input);
        let fd_val = get_i32_le(&buf, 0);
        if let Some(OpenDevice::HostNvjpg { nvmap_fd }) = self.open_fds.get_mut(&fd) {
            *nvmap_fd = fd_val;
        }
        store_fixed(output, &buf);
        NvResult::Success
    }

    fn nvhost_multimedia_ioctl2(
        &mut self,
        state_arc: &Arc<Mutex<Self>>,
        fd: i32,
        ioctl: Ioctl,
        input: &[u8],
        inline_input: &[u8],
        output: &mut [u8],
    ) -> (NvResult, Option<PendingMultimediaSubmit>) {
        match (ioctl.group, ioctl.cmd) {
            (0x00, 0x01) => self.mm_submit(
                state_arc,
                fd,
                ioctl.is_out,
                input,
                Some(inline_input),
                output,
            ),
            (b'H', 0x08 | 0x1B) => (
                self.mm_submit_gpfifo(fd, input, Some(inline_input), output),
                None,
            ),
            _ => (NvResult::NotImplemented, None),
        }
    }

    fn mm_get_syncpoint(&self, fd: i32, input: &[u8], output: &mut [u8]) -> NvResult {
        if output.len() < 8 {
            return NvResult::InvalidSize;
        }
        let mut buf = load_fixed::<8>(input);
        let Some(OpenDevice::HostMultimedia(mm)) = self.open_fds.get(&fd) else {
            store_fixed(output, &buf);
            return NvResult::FileNotFound;
        };
        put_u32_le(&mut buf, 4, mm.channel_syncpoint);
        store_fixed(output, &buf);
        NvResult::Success
    }

    fn mm_get_clk_rate(&self, fd: i32, input: &[u8], output: &mut [u8]) -> NvResult {
        if output.len() < 8 {
            return NvResult::InvalidSize;
        }
        let mut buf = load_fixed::<8>(input);
        let Some(OpenDevice::HostMultimedia(mm)) = self.open_fds.get(&fd) else {
            store_fixed(output, &buf);
            return NvResult::FileNotFound;
        };
        if !mm.kind.is_nvdec() {
            store_fixed(output, &buf);
            return NvResult::NotImplemented;
        }
        put_u32_le(&mut buf, 0, NVDEC_NOMINAL_CLK_RATE_HZ);
        store_fixed(output, &buf);
        NvResult::Success
    }

    fn mm_alloc_gpfifo_ex(&mut self, fd: i32, input: &[u8], output: &mut [u8]) -> NvResult {
        if output.len() < 32 {
            return NvResult::InvalidSize;
        }
        let mut buf = load_fixed::<32>(input);
        let syncpoint_id = {
            let Some(OpenDevice::HostMultimedia(mm)) = self.open_fds.get_mut(&fd) else {
                store_fixed(output, &buf);
                return NvResult::FileNotFound;
            };
            if mm.gpfifo_allocated {
                store_fixed(output, &buf);
                return NvResult::AlreadyAllocated;
            }
            mm.gpfifo_allocated = true;
            mm.channel_syncpoint
        };
        let max_val = self
            .syncpoints
            .slot(syncpoint_id)
            .map_or(0, |slot| slot.max_val);
        let fence_id = i32::try_from(syncpoint_id).unwrap_or(0);
        put_i32_le(&mut buf, 12, fence_id);
        put_u32_le(&mut buf, 16, max_val);
        store_fixed(output, &buf);
        NvResult::Success
    }

    fn mm_map_buffer(&mut self, fd: i32, input: &[u8], output: &mut [u8]) -> NvResult {
        if input.len() < 12 {
            return NvResult::InvalidSize;
        }
        let num_entries = usize::try_from(get_u32_le(input, 0)).unwrap_or(usize::MAX);
        if num_entries > MAX_MULTIMEDIA_MAP_ENTRIES {
            return NvResult::BadValue;
        }
        let Some(needed_bytes) = num_entries.checked_mul(8).and_then(|n| n.checked_add(12)) else {
            return NvResult::InvalidSize;
        };
        if input.len() < needed_bytes || output.len() < needed_bytes {
            return NvResult::InvalidSize;
        }

        // Pass 1 (dry-run): validate every handle, 32-bit size fit, pin headroom, and shared
        // Host1x IOVA allocation before mutating `mapped_handles`, `host1x_iova`, or `nvmap` pins.
        let mut new_fd_mappings: BTreeMap<u32, u32> = BTreeMap::new();
        let mut new_host1x_allocs: BTreeMap<u32, (u32, u32)> = BTreeMap::new();
        let mut reused_host1x_handles: Vec<u32> = Vec::new();
        let mut evicted_host1x_handles: Vec<u32> = Vec::new();
        let mut resolved_addrs = Vec::with_capacity(num_entries);
        let mut sim_free = self.host1x_iova.free.clone();
        let mut sim_next = self.host1x_iova.next_iova;
        let mut sim_unmap_queue = self.host1x_iova.unmap_queue.clone();
        {
            let Some(OpenDevice::HostMultimedia(mm)) = self.open_fds.get(&fd) else {
                return NvResult::FileNotFound;
            };
            for idx in 0..num_entries {
                let off = 12usize.saturating_add(idx.saturating_mul(8));
                let handle = get_u32_le(input, off);
                if handle == 0 {
                    return NvResult::BadValue;
                }
                let Some(h) = self.nvmap.get_public(handle) else {
                    return NvResult::BadValue;
                };
                if let Some(&existing) = mm.mapped_handles.get(&handle) {
                    resolved_addrs.push(existing);
                } else if let Some(&staged) = new_fd_mappings.get(&handle) {
                    resolved_addrs.push(staged);
                } else if !evicted_host1x_handles.contains(&handle)
                    && let Some(shared_entry) = self.host1x_iova.by_handle.get(&handle)
                {
                    if !self.nvmap.can_pin(handle, 1) {
                        return NvResult::InsufficientMemory;
                    }
                    new_fd_mappings.insert(handle, shared_entry.iova);
                    reused_host1x_handles.push(handle);
                    sim_unmap_queue.retain(|&qh| qh != handle);
                    resolved_addrs.push(shared_entry.iova);
                } else {
                    let Ok(size_u32) = u32::try_from(h.size) else {
                        return NvResult::InsufficientMemory;
                    };
                    let Some(aligned) = Host1xIovaSpace::align_size(size_u32) else {
                        return NvResult::InsufficientMemory;
                    };
                    if !self.nvmap.can_pin(handle, 1) {
                        return NvResult::InsufficientMemory;
                    }
                    let mut addr =
                        Host1xIovaSpace::alloc_range(&mut sim_free, &mut sim_next, aligned);
                    while addr.is_none() {
                        let Some(victim) = sim_unmap_queue.pop_front() else {
                            break;
                        };
                        if reused_host1x_handles.contains(&victim)
                            || new_fd_mappings.contains_key(&victim)
                        {
                            continue;
                        }
                        if let Some(entry) = self.host1x_iova.by_handle.get(&victim)
                            && entry.refcount == 0
                        {
                            Host1xIovaSpace::free_range(
                                &mut sim_free,
                                &mut sim_next,
                                entry.iova,
                                entry.size,
                            );
                            evicted_host1x_handles.push(victim);
                            addr =
                                Host1xIovaSpace::alloc_range(&mut sim_free, &mut sim_next, aligned);
                        }
                    }
                    let Some(addr) = addr else {
                        return NvResult::InsufficientMemory;
                    };
                    new_fd_mappings.insert(handle, addr);
                    new_host1x_allocs.insert(handle, (addr, aligned));
                    resolved_addrs.push(addr);
                }
            }
        }

        // Pass 2 (commit): all validations succeeded, so apply atomically.
        for victim in evicted_host1x_handles {
            if let Some(entry) = self.host1x_iova.by_handle.remove(&victim) {
                self.host1x_iova.ranges.remove(&entry.iova);
            }
        }
        self.host1x_iova.free = sim_free;
        self.host1x_iova.next_iova = sim_next;
        self.host1x_iova.unmap_queue = sim_unmap_queue;
        for handle in reused_host1x_handles {
            if let Some(entry) = self.host1x_iova.by_handle.get_mut(&handle) {
                entry.refcount = entry.refcount.saturating_add(1);
            }
        }
        for (&handle, &(addr, aligned)) in &new_host1x_allocs {
            self.host1x_iova.by_handle.insert(
                handle,
                Host1xIovaEntry {
                    iova: addr,
                    size: aligned,
                    refcount: 1,
                },
            );
            self.host1x_iova.ranges.insert(addr, (aligned, handle));
        }
        {
            let Some(OpenDevice::HostMultimedia(mm)) = self.open_fds.get_mut(&fd) else {
                return NvResult::FileNotFound;
            };
            mm.next_iova = sim_next;
            for (&handle, &addr) in &new_fd_mappings {
                mm.mapped_handles.insert(handle, addr);
            }
        }
        for &handle in new_fd_mappings.keys() {
            let _ = self.nvmap.pin(handle);
        }

        let mut out_copy = input.get(..needed_bytes).unwrap_or(&[]).to_vec();
        for (idx, mapped_addr) in resolved_addrs.into_iter().enumerate() {
            let addr_off = 12usize
                .saturating_add(idx.saturating_mul(8))
                .saturating_add(4);
            put_u32_le(&mut out_copy, addr_off, mapped_addr);
        }

        store_fixed(output, &out_copy);
        NvResult::Success
    }

    fn mm_unmap_buffer(&mut self, fd: i32, input: &[u8], output: &mut [u8]) -> NvResult {
        if input.len() < 12 {
            return NvResult::InvalidSize;
        }
        let num_entries = usize::try_from(get_u32_le(input, 0)).unwrap_or(usize::MAX);
        if num_entries > MAX_MULTIMEDIA_MAP_ENTRIES {
            return NvResult::BadValue;
        }
        let Some(needed_bytes) = num_entries.checked_mul(8).and_then(|n| n.checked_add(12)) else {
            return NvResult::InvalidSize;
        };
        if input.len() < needed_bytes || output.len() < needed_bytes {
            return NvResult::InvalidSize;
        }

        let mut out_copy = input.get(..needed_bytes).unwrap_or(&[]).to_vec();
        let mut to_unpin = Vec::new();
        {
            let Some(OpenDevice::HostMultimedia(mm)) = self.open_fds.get_mut(&fd) else {
                return NvResult::FileNotFound;
            };
            for idx in 0..num_entries {
                let off = 12usize.saturating_add(idx.saturating_mul(8));
                let handle = get_u32_le(input, off);
                if mm.mapped_handles.remove(&handle).is_some() {
                    to_unpin.push(handle);
                }
                put_u32_le(&mut out_copy, off.saturating_add(4), 0);
            }
        }
        for handle in to_unpin {
            self.nvmap.unpin(handle);
            let alive = self.nvmap.get(handle).is_some();
            self.host1x_iova.release_handle(handle, alive);
        }
        if let Some(OpenDevice::HostMultimedia(mm)) = self.open_fds.get_mut(&fd) {
            mm.next_iova = self.host1x_iova.next_iova;
        }
        store_fixed(output, &out_copy);
        NvResult::Success
    }

    fn mm_submit(
        &mut self,
        state_arc: &Arc<Mutex<Self>>,
        fd: i32,
        ioctl_is_out: bool,
        input: &[u8],
        inline_words: Option<&[u8]>,
        output: &mut [u8],
    ) -> (NvResult, Option<PendingMultimediaSubmit>) {
        if input.len() < 16 {
            return (NvResult::InvalidSize, None);
        }
        let cmd_buf_count = usize::try_from(get_u32_le(input, 0)).unwrap_or(usize::MAX);
        let reloc_count = usize::try_from(get_u32_le(input, 4)).unwrap_or(usize::MAX);
        let syncpt_count = usize::try_from(get_u32_le(input, 8)).unwrap_or(usize::MAX);
        let fence_count = usize::try_from(get_u32_le(input, 12)).unwrap_or(usize::MAX);
        if cmd_buf_count > MAX_MULTIMEDIA_SUBMIT_ITEMS
            || reloc_count > MAX_MULTIMEDIA_SUBMIT_ITEMS
            || syncpt_count > MAX_MULTIMEDIA_SUBMIT_ITEMS
            || fence_count > MAX_MULTIMEDIA_SUBMIT_ITEMS
        {
            return (NvResult::BadValue, None);
        }

        let cmd_bytes = cmd_buf_count.saturating_mul(12);
        let reloc_bytes = reloc_count.saturating_mul(16);
        let shift_bytes = reloc_count.saturating_mul(4);
        let syncpt_bytes = syncpt_count.saturating_mul(20);
        let fence_bytes = fence_count.saturating_mul(4);

        let syncpt_off = 16usize
            .saturating_add(cmd_bytes)
            .saturating_add(reloc_bytes)
            .saturating_add(shift_bytes);
        let fence_off = syncpt_off.saturating_add(syncpt_bytes);
        let total_needed = fence_off.saturating_add(fence_bytes);
        if input.len() < total_needed || output.len() < total_needed {
            return (NvResult::InvalidSize, None);
        }

        // Validate every SyncptIncr before mutating any state.
        let mut syncpt_incrs = Vec::with_capacity(syncpt_count);
        for idx in 0..syncpt_count {
            let off = syncpt_off.saturating_add(idx.saturating_mul(20));
            let id = get_u32_le(input, off);
            let increments = get_u32_le(input, off.saturating_add(4));
            if self.syncpoints.slot(id).is_none() {
                return (NvResult::BadValue, None);
            }
            syncpt_incrs.push((id, increments));
        }

        // Resolve guest CommandBuffer descriptors (`{ mem_handle, offset, words }`) via `nvmap`.
        if cmd_buf_count > 0 {
            let mut cmd_bufs = Vec::with_capacity(cmd_buf_count);
            for idx in 0..cmd_buf_count {
                let off = 16usize.saturating_add(idx.saturating_mul(12));
                let mem_handle = get_u32_le(input, off);
                let buf_offset = u64::from(get_u32_le(input, off.saturating_add(4)));
                let word_count = get_u32_le(input, off.saturating_add(8));
                if word_count > MAX_MULTIMEDIA_CMDBUF_WORDS {
                    self.record_multimedia_error(fd);
                    return (NvResult::BadValue, None);
                }
                let Some(handle) = self.nvmap.get(mem_handle) else {
                    self.record_multimedia_error(fd);
                    return (NvResult::InvalidState, None);
                };
                if !handle.allocated || handle.guest_va == 0 {
                    self.record_multimedia_error(fd);
                    return (NvResult::InvalidState, None);
                }
                let byte_len_u64 = u64::from(word_count).saturating_mul(4);
                let Some(end_off) = buf_offset.checked_add(byte_len_u64) else {
                    self.record_multimedia_error(fd);
                    return (NvResult::BadValue, None);
                };
                if end_off > handle.size {
                    self.record_multimedia_error(fd);
                    return (NvResult::BadValue, None);
                }
                let Some(guest_va) = handle.guest_va.checked_add(buf_offset) else {
                    self.record_multimedia_error(fd);
                    return (NvResult::BadValue, None);
                };
                let Ok(byte_len) = usize::try_from(byte_len_u64) else {
                    self.record_multimedia_error(fd);
                    return (NvResult::BadValue, None);
                };
                cmd_bufs.push((guest_va, byte_len));
            }
            let out_template = input.get(..total_needed).unwrap_or(&[]).to_vec();
            store_fixed(output, &out_template);
            return (
                NvResult::Success,
                Some(PendingMultimediaSubmit {
                    fd,
                    cmd_bufs,
                    inline_words: inline_words.map_or_else(Vec::new, <[u8]>::to_vec),
                    syncpt_incrs,
                    fence_off,
                    out_template,
                    ioctl_is_out,
                    is_domain: false,
                    nvdrv_state: Arc::clone(state_arc),
                }),
            );
        }

        let mut inc_syncpts = Vec::new();
        if let Some(raw_words) = inline_words
            && !raw_words.is_empty()
        {
            match self.execute_multimedia_command_bytes_collect_syncpts(fd, raw_words) {
                Ok(inc) => inc_syncpts = inc,
                Err(err) => return (err, None),
            }
        }

        let mut out_copy = input.get(..total_needed).unwrap_or(&[]).to_vec();
        self.commit_multimedia_syncpoints(&syncpt_incrs, &inc_syncpts, fence_off, &mut out_copy);
        if let Some(OpenDevice::HostMultimedia(mm)) = self.open_fds.get_mut(&fd) {
            mm.submit_count = mm.submit_count.saturating_add(1);
        }
        self.syncpoint_notify.bump_and_notify();
        store_fixed(output, &out_copy);
        (NvResult::Success, None)
    }

    /// Commits Host1x `Submit` syncpoints using real Tegra Host1x semantics:
    /// `SyncptIncr` advances `max_val` (threshold written into `fence_thresholds`), command-buffer
    /// `INC_SYNCPT` advances `min_val`, and synchronous completion catches `min_val` up to `max_val`.
    fn commit_multimedia_syncpoints(
        &mut self,
        syncpt_incrs: &[(u32, u32)],
        cmdbuf_inc_syncpts: &[u32],
        fence_off: usize,
        out_copy: &mut [u8],
    ) {
        let fences = self.reserve_multimedia_fences(syncpt_incrs, fence_off, out_copy);
        self.reach_multimedia_fences(&fences, cmdbuf_inc_syncpts);
    }

    /// Hands out the values that stand for the end of a submit, and returns them by syncpoint.
    fn reserve_multimedia_fences(
        &mut self,
        syncpt_incrs: &[(u32, u32)],
        fence_off: usize,
        out_copy: &mut [u8],
    ) -> Vec<(u32, u32)> {
        let mut fences = Vec::with_capacity(syncpt_incrs.len());
        for (idx, &(id, increments)) in syncpt_incrs.iter().enumerate() {
            let thresh = self.syncpoints.reserve(id, increments).unwrap_or(0);
            let dst_off = fence_off.saturating_add(idx.saturating_mul(4));
            if let Some(slot) = out_copy.get_mut(dst_off..dst_off.saturating_add(4)) {
                slot.copy_from_slice(&thresh.to_le_bytes());
            }
            fences.push((id, thresh));
        }
        fences
    }

    /// The submit that `fences` were handed out for is done.
    fn reach_multimedia_fences(&mut self, fences: &[(u32, u32)], cmdbuf_inc_syncpts: &[u32]) {
        for &sp_id in cmdbuf_inc_syncpts {
            let _ = self.syncpoints.complete(sp_id, 1);
        }
        for &(id, thresh) in fences {
            if let Some(slot) = self.syncpoints.slot(id) {
                let behind = thresh.wrapping_sub(slot.min_val);
                if behind.cast_signed() > 0 {
                    let _ = self.syncpoints.complete(id, behind);
                }
            }
        }
    }

    /// Hands out the fences of `submit` and leaves its commands to the thread of `queue`. Under one
    /// lock, so that the values rise in the order of the queue.
    fn queue_multimedia(
        &mut self,
        submit: &PendingMultimediaSubmit,
        queue: &Host1xQueue,
        (kind, final_class): (MultimediaDeviceKind, u32),
        ops: Vec<(u32, u32, u32)>,
        iova_map: BTreeMap<u32, (u32, u64)>,
    ) -> (NvResult, Vec<u8>) {
        let mut out_copy = submit.out_template.clone();
        let fences =
            self.reserve_multimedia_fences(&submit.syncpt_incrs, submit.fence_off, &mut out_copy);
        let Some(OpenDevice::HostMultimedia(mm)) = self.open_fds.get_mut(&submit.fd) else {
            return (NvResult::FileNotFound, out_copy);
        };
        let method0 = mm.thi_method_0;
        let last_selected = ops.iter().rev().find(|&&(class, method, _)| {
            class != HOST1X_CLASS_CONTROL && method == THI_METHOD_SET_METHOD0
        });
        mm.thi_method_0 = last_selected.map_or(method0, |&(_, _, arg)| arg);
        mm.current_class = final_class;
        mm.submit_count = mm.submit_count.saturating_add(1);
        let job = Host1xJob {
            fd: submit.fd,
            kind,
            channel_syncpoint: mm.channel_syncpoint,
            method0,
            ops,
            iova_map,
            fences,
        };
        if queue.push(job) {
            (NvResult::Success, out_copy)
        } else {
            (NvResult::InvalidState, out_copy)
        }
    }

    fn count_multimedia(&mut self, kind: MultimediaDeviceKind, outcome: &Host1xOutcome) {
        let failed = u64::from(outcome.failed);
        if kind.is_nvdec() {
            // A decode that fails is a submit as well.
            self.nvdec_submits = (self.nvdec_submits)
                .saturating_add(outcome.executed)
                .saturating_add(failed);
            self.nvdec_errors = self.nvdec_errors.saturating_add(failed);
        } else {
            self.vic_submits = self.vic_submits.saturating_add(outcome.executed);
            self.vic_errors = self.vic_errors.saturating_add(failed);
        }
    }

    /// Ends a submit that was executed beside the guest, or left out (`None`). Its fences are
    /// reached either way, as the console recovers a channel whose commands failed: the guest has
    /// gone on and waits for them.
    fn finish_multimedia(&mut self, job: &Host1xJob, outcome: Option<&Host1xOutcome>) {
        let none = Host1xOutcome::default();
        let outcome = outcome.unwrap_or(&none);
        self.count_multimedia(job.kind, outcome);
        if self.open_fds.contains_key(&job.fd) {
            self.reach_multimedia_fences(&job.fences, &outcome.inc_syncpts);
            return;
        }
        // The syncpoint of a closed channel belongs to nobody, or to somebody else by now.
        let is_left = |id: u32| id != job.channel_syncpoint;
        let fences: Vec<_> = (job.fences.iter().copied())
            .filter(|&(id, _)| is_left(id))
            .collect();
        let inc: Vec<_> = (outcome.inc_syncpts.iter().copied())
            .filter(|&id| is_left(id))
            .collect();
        self.reach_multimedia_fences(&fences, &inc);
    }

    /// The thread that executes Host1x submits beside the guest, `None` if they run within the
    /// call. `own` is this state.
    fn host1x_queue(&mut self, own: &Arc<Mutex<Self>>) -> Option<Host1xQueue> {
        if self.host1x_ahead.is_none() {
            let engine = self.host1x_video.as_ref().map(Arc::clone)?;
            let memory = self.video_frame_sink()?;
            if !self.gpu_backend_is_async {
                return None;
            }
            self.host1x_ahead = Host1xAhead::start(
                Arc::downgrade(own),
                engine,
                memory,
                Arc::clone(&self.syncpoint_notify),
            );
        }
        self.host1x_ahead.as_ref()?.queue().cloned()
    }

    /// Takes the thread that decodes movies beside the guest. To be dropped without the lock of
    /// this state.
    pub const fn take_host1x_ahead(&mut self) -> Option<Host1xAhead> {
        self.host1x_ahead.take()
    }

    fn mm_submit_gpfifo(
        &mut self,
        fd: i32,
        input: &[u8],
        inline_input: Option<&[u8]>,
        output: &mut [u8],
    ) -> NvResult {
        if input.len() < 24 || output.len() < 24 {
            return NvResult::InvalidSize;
        }
        let mut buf = load_fixed::<24>(input);
        let num_entries = get_u32_le(&buf, 8);
        let flags = get_u32_le(&buf, 12);
        let fence_val_in = get_u32_le(&buf, 20);
        let fence_wait = (flags & SUBMIT_FLAG_FENCE_WAIT) != 0;
        let fence_increment = (flags & SUBMIT_FLAG_FENCE_INCREMENT) != 0;
        let increment_value = (flags & SUBMIT_FLAG_INCREMENT_VALUE) != 0;

        if fence_wait && increment_value {
            store_fixed(output, &buf);
            return NvResult::BadParameter;
        }

        if fence_wait {
            let wait_fence_id = get_i32_le(&buf, 16);
            let Ok(wait_id) = u32::try_from(wait_fence_id) else {
                store_fixed(output, &buf);
                return NvResult::BadParameter;
            };
            let Some(slot) = self.syncpoints.slot(wait_id) else {
                store_fixed(output, &buf);
                return NvResult::BadParameter;
            };
            if slot.min_val.wrapping_sub(fence_val_in).cast_signed() < 0 {
                store_fixed(output, &buf);
                return NvResult::NotImplemented;
            }
        }

        let cmd_bytes = match inline_input {
            Some(inl) => inl,
            None => input.get(24..).unwrap_or(&[]),
        };
        if num_entries > 0 && cmd_bytes.is_empty() {
            self.record_multimedia_error(fd);
            store_fixed(output, &buf);
            return NvResult::NotImplemented;
        }
        if !cmd_bytes.is_empty()
            && let Err(err) = self.execute_multimedia_command_bytes(fd, cmd_bytes)
        {
            store_fixed(output, &buf);
            return err;
        }

        let syncpoint_id = {
            let Some(OpenDevice::HostMultimedia(mm)) = self.open_fds.get_mut(&fd) else {
                store_fixed(output, &buf);
                return NvResult::FileNotFound;
            };
            mm.submit_count = mm.submit_count.saturating_add(1);
            mm.channel_syncpoint
        };
        let inc_base = if fence_increment { 2u32 } else { 0u32 };
        let inc_extra = if increment_value { fence_val_in } else { 0u32 };
        let delta = inc_base.wrapping_add(inc_extra);
        let new_val = self
            .syncpoints
            .increment_sync(syncpoint_id, delta)
            .unwrap_or(0);
        let fence_id = i32::try_from(syncpoint_id).unwrap_or(0);
        put_u32_le(&mut buf, 12, 0);
        put_i32_le(&mut buf, 16, fence_id);
        put_u32_le(&mut buf, 20, new_val);
        store_fixed(output, &buf);
        NvResult::Success
    }

    fn record_multimedia_error(&mut self, fd: i32) {
        if let Some(OpenDevice::HostMultimedia(mm)) = self.open_fds.get(&fd) {
            if mm.kind.is_nvdec() {
                self.nvdec_errors = self.nvdec_errors.saturating_add(1);
            } else {
                self.vic_errors = self.vic_errors.saturating_add(1);
            }
        }
    }

    const fn is_supported_multimedia_method(kind: MultimediaDeviceKind, method: u32) -> bool {
        if kind.is_nvdec() {
            method < 0x178
        } else {
            matches!(method, 0x000..=0x1E7 | 0x444..=0x445)
        }
    }

    fn parse_multimedia_command_bytes(
        &self,
        kind: MultimediaDeviceKind,
        initial_class: u32,
        initial_method0: u32,
        cmd_bytes: &[u8],
    ) -> Result<ParsedMultimediaCommands, NvResult> {
        if !cmd_bytes.len().is_multiple_of(4) {
            return Err(NvResult::InvalidSize);
        }
        let mut count: u32 = 0;
        let mut method_offset: u32 = 0;
        let mut mask: u32 = 0;
        let mut incrementing = false;
        let mut sim_class = initial_class;
        let mut staged_method0 = initial_method0;
        let mut ops = Vec::new();

        for chunk in cmd_bytes.as_chunks::<4>().0 {
            let word = u32::from_le_bytes(*chunk);
            if mask != 0 {
                let lsb = mask.trailing_zeros();
                mask &= !(1u32 << lsb);
                let target = method_offset.wrapping_add(lsb);
                self.validate_thi_dispatch(kind, sim_class, &mut staged_method0, target, word)?;
                ops.push((sim_class, target, word));
                continue;
            }
            if count != 0 {
                count = count.saturating_sub(1);
                self.validate_thi_dispatch(
                    kind,
                    sim_class,
                    &mut staged_method0,
                    method_offset,
                    word,
                )?;
                ops.push((sim_class, method_offset, word));
                if incrementing {
                    method_offset = method_offset.wrapping_add(1);
                }
                continue;
            }
            let mode = word >> 28;
            let offset = (word >> 16) & 0x0FFF;
            let value = word & 0xFFFF;
            match mode {
                0 => {
                    mask = value & 0x3F;
                    method_offset = offset;
                    sim_class = (value >> 6) & 0x03FF;
                }
                1 | 2 => {
                    count = value;
                    method_offset = offset;
                    incrementing = mode == 1;
                }
                3 => {
                    mask = value;
                    method_offset = offset;
                }
                4 => {
                    let arg = value & 0x0FFF;
                    self.validate_thi_dispatch(kind, sim_class, &mut staged_method0, offset, arg)?;
                    ops.push((sim_class, offset, arg));
                }
                _ => return Err(NvResult::BadValue),
            }
        }
        if count != 0 || mask != 0 {
            return Err(NvResult::InvalidSize);
        }
        Ok((sim_class, staged_method0, ops))
    }

    fn validate_thi_dispatch(
        &self,
        kind: MultimediaDeviceKind,
        active_class: u32,
        staged_method0: &mut u32,
        thi_method: u32,
        arg: u32,
    ) -> Result<(), NvResult> {
        if active_class == HOST1X_CLASS_CONTROL {
            return match thi_method {
                CONTROL_METHOD_LOAD_SYNCPT_PAYLOAD_32
                | CONTROL_METHOD_WAIT_SYNCPT
                | CONTROL_METHOD_WAIT_SYNCPT_32 => Ok(()),
                CONTROL_METHOD_INC_SYNCPT => {
                    if self.syncpoints.slot(arg & 0xFF).is_none() {
                        return Err(NvResult::BadValue);
                    }
                    Ok(())
                }
                _ => Err(NvResult::NotSupported),
            };
        }
        if active_class != kind.expected_class() {
            return Err(NvResult::NotSupported);
        }
        match thi_method {
            THI_METHOD_INC_SYNCPT => {
                if self.syncpoints.slot(arg & 0xFF).is_none() {
                    return Err(NvResult::BadValue);
                }
                Ok(())
            }
            THI_METHOD_SET_METHOD0 => {
                *staged_method0 = arg;
                Ok(())
            }
            THI_METHOD_SET_METHOD1 => {
                if !Self::is_supported_multimedia_method(kind, *staged_method0) {
                    return Err(NvResult::NotSupported);
                }
                Ok(())
            }
            _ => Err(NvResult::NotSupported),
        }
    }

    fn execute_multimedia_command_bytes(
        &mut self,
        fd: i32,
        cmd_bytes: &[u8],
    ) -> Result<(), NvResult> {
        let inc = self.execute_multimedia_command_bytes_collect_syncpts(fd, cmd_bytes)?;
        for sp_id in inc {
            if self.syncpoints.increment_sync(sp_id, 1).is_none() {
                return Err(NvResult::BadValue);
            }
        }
        Ok(())
    }

    fn execute_multimedia_command_bytes_collect_syncpts(
        &mut self,
        fd: i32,
        cmd_bytes: &[u8],
    ) -> Result<Vec<u32>, NvResult> {
        let (kind, initial_class, initial_method0) = {
            let Some(OpenDevice::HostMultimedia(mm)) = self.open_fds.get(&fd) else {
                return Err(NvResult::FileNotFound);
            };
            (mm.kind, mm.current_class, mm.thi_method_0)
        };
        // Read-only framing, class, THI/indirect method, and syncpoint pre-validation before any mutation.
        let (final_class, _final_m0, ops) =
            self.parse_multimedia_command_bytes(kind, initial_class, initial_method0, cmd_bytes)?;

        let mut inc_syncpts = Vec::new();
        let mut mem = NullNvdecMemory;
        for (class_id, thi_method, arg) in ops {
            if class_id == HOST1X_CLASS_CONTROL {
                if thi_method == CONTROL_METHOD_INC_SYNCPT {
                    inc_syncpts.push(arg & 0xFF);
                }
                continue;
            }
            match thi_method {
                THI_METHOD_INC_SYNCPT => inc_syncpts.push(arg & 0xFF),
                THI_METHOD_SET_METHOD0 => {
                    if let Some(OpenDevice::HostMultimedia(mm)) = self.open_fds.get_mut(&fd) {
                        mm.thi_method_0 = arg;
                    }
                }
                THI_METHOD_SET_METHOD1 => {
                    let dev_method = self
                        .open_fds
                        .get(&fd)
                        .and_then(|d| match d {
                            OpenDevice::HostMultimedia(mm) => Some(mm.thi_method_0),
                            _ => None,
                        })
                        .ok_or(NvResult::FileNotFound)?;
                    if kind.is_nvdec() {
                        self.dispatch_nvdec_method_with_mem(fd, dev_method, arg, &mut mem)?;
                    } else {
                        self.dispatch_vic_method_with_mem(fd, dev_method, arg, &mut mem)?;
                    }
                }
                _ => return Err(NvResult::NotSupported),
            }
        }
        if let Some(OpenDevice::HostMultimedia(mm)) = self.open_fds.get_mut(&fd) {
            mm.current_class = final_class;
        }
        Ok(inc_syncpts)
    }

    fn dispatch_nvdec_method_with_mem(
        &mut self,
        fd: i32,
        method: u32,
        arg: u32,
        mem: &mut dyn NvdecMemoryAccess,
    ) -> Result<(), NvResult> {
        let mut execute_req: Option<NvdecDecodeRequest> = None;
        {
            let Some(OpenDevice::HostMultimedia(mm)) = self.open_fds.get_mut(&fd) else {
                return Err(NvResult::FileNotFound);
            };
            match method {
                nvdec_method::SET_APPLICATION_ID => {
                    mm.nvdec_req.application_id = arg;
                    mm.nvdec_req.codec = NvdecCodecId::from_application_id(arg);
                }
                nvdec_method::SET_CONTROL_PARAMS => {
                    mm.nvdec_req.control_params = arg;
                }
                nvdec_method::SET_PICTURE_INFO_OFFSET => {
                    mm.nvdec_req.pic_info_offset = u64::from(arg) << 8;
                }
                nvdec_method::SET_IN_BUF_BASE_OFFSET => {
                    mm.nvdec_req.in_buf_offset = u64::from(arg) << 8;
                }
                nvdec_method::SET_OUTPUT_SURFACE_LUMA_OFFSET => {
                    mm.nvdec_req.luma_out_offset = u64::from(arg) << 8;
                }
                nvdec_method::SET_OUTPUT_SURFACE_CHROMA_OFFSET => {
                    mm.nvdec_req.chroma_out_offset = u64::from(arg) << 8;
                }
                nvdec_method::EXECUTE => {
                    execute_req = Some(mm.nvdec_req);
                }
                m if m < 0x178 => {}
                _ => return Err(NvResult::NotSupported),
            }
        }
        if let Some(req) = execute_req {
            self.nvdec_submits = self.nvdec_submits.saturating_add(1);
            if self.nvdec_sink.decode_frame(&req, mem).is_err() {
                self.nvdec_errors = self.nvdec_errors.saturating_add(1);
                return Err(NvResult::NotSupported);
            }
        }
        Ok(())
    }

    fn dispatch_vic_method_with_mem(
        &mut self,
        fd: i32,
        method: u32,
        arg: u32,
        mem: &mut dyn NvdecMemoryAccess,
    ) -> Result<(), NvResult> {
        let mut execute_req: Option<VicExecuteRequest> = None;
        {
            let Some(OpenDevice::HostMultimedia(mm)) = self.open_fds.get_mut(&fd) else {
                return Err(NvResult::FileNotFound);
            };
            match method {
                vic_method::SET_CONTROL_PARAMS => {
                    mm.vic_control_params = arg;
                }
                vic_method::SET_CONFIG_STRUCT_OFFSET => {
                    mm.vic_config_offset = u64::from(arg) << 8;
                }
                vic_method::SET_OUTPUT_SURFACE_LUMA_OFFSET => {
                    mm.vic_luma_offset = u64::from(arg) << 8;
                }
                vic_method::SET_OUTPUT_SURFACE_CHROMA_U_OFFSET => {
                    mm.vic_chroma_u_offset = u64::from(arg) << 8;
                }
                vic_method::SET_OUTPUT_SURFACE_CHROMA_V_OFFSET => {
                    mm.vic_chroma_v_offset = u64::from(arg) << 8;
                }
                vic_method::EXECUTE => {
                    execute_req = Some(VicExecuteRequest {
                        control_params: mm.vic_control_params,
                        config_struct_offset: mm.vic_config_offset,
                        output_luma_offset: mm.vic_luma_offset,
                        output_chroma_u_offset: mm.vic_chroma_u_offset,
                        output_chroma_v_offset: mm.vic_chroma_v_offset,
                    });
                }
                0x000..=0x1E7 | 0x444..=0x445 => {}
                _ => return Err(NvResult::NotSupported),
            }
        }
        if let Some(req) = execute_req {
            if self.vic_sink.execute_compose(&req, mem).is_err() {
                self.vic_errors = self.vic_errors.saturating_add(1);
                return Err(NvResult::NotSupported);
            }
            self.vic_submits = self.vic_submits.saturating_add(1);
        }
        Ok(())
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "staged sparse remap helper shared by legacy Remap and Switch 2 NativeRemap"
)]
fn apply_staged_sparse_remap(
    staged: &mut BTreeMap<u64, AsMapping>,
    pin_deltas: &mut BTreeMap<u32, i64>,
    va: u64,
    end: u64,
    size: u64,
    handle: u32,
    guest_va: u64,
    big_page: bool,
    kind: u8,
) -> Result<(), NvResult> {
    let mut overlap_keys = Vec::new();
    if let Some((&prev_va, prev)) = staged.range(..va).next_back()
        && prev_va.saturating_add(prev.size) > va
    {
        overlap_keys.push(prev_va);
    }
    for (&k, _) in staged.range(va..end) {
        overlap_keys.push(k);
    }

    for &k in &overlap_keys {
        if staged
            .get(&k)
            .is_some_and(|m| m.source == MappingSource::MapBufferEx)
        {
            return Err(NvResult::InvalidState);
        }
    }

    let mut split_inserts = Vec::new();
    for k in overlap_keys {
        if let Some(m) = staged.remove(&k) {
            let entry = pin_deltas.entry(m.handle).or_insert(0);
            *entry = entry.saturating_sub(1);
            let s = m.gpu_va;
            let e = m.gpu_va.saturating_add(m.size);
            if s < va {
                split_inserts.push(AsMapping {
                    handle: m.handle,
                    guest_va: m.guest_va,
                    gpu_va: s,
                    size: va.saturating_sub(s),
                    fixed: true,
                    big_page: m.big_page,
                    sparse_alloc: true,
                    kind: m.kind,
                    source: MappingSource::SparseRemap,
                });
            }
            if e > end {
                let right_off = end.saturating_sub(s);
                split_inserts.push(AsMapping {
                    handle: m.handle,
                    guest_va: m.guest_va.saturating_add(right_off),
                    gpu_va: end,
                    size: e.saturating_sub(end),
                    fixed: true,
                    big_page: m.big_page,
                    sparse_alloc: true,
                    kind: m.kind,
                    source: MappingSource::SparseRemap,
                });
            }
        }
    }

    for piece in split_inserts {
        let entry = pin_deltas.entry(piece.handle).or_insert(0);
        *entry = entry.saturating_add(1);
        staged.insert(piece.gpu_va, piece);
    }

    if handle != 0 {
        let entry = pin_deltas.entry(handle).or_insert(0);
        *entry = entry.saturating_add(1);
        staged.insert(
            va,
            AsMapping {
                handle,
                guest_va,
                gpu_va: va,
                size,
                fixed: true,
                big_page,
                sparse_alloc: true,
                kind,
                source: MappingSource::SparseRemap,
            },
        );
    }
    Ok(())
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum DeviceKind {
    Map,
    HostCtrl,
    HostCtrlGpu,
    HostAsGpu,
    HostGpu,
    HostTsgGpu,
    NvHostNvdec,
    NvHostNvdec1,
    NvHostVic,
    NvHostNvjpg,
}

impl DeviceKind {
    const fn path(self) -> &'static str {
        match self {
            Self::Map => "/dev/nvmap",
            Self::HostCtrl => "/dev/nvhost-ctrl",
            Self::HostCtrlGpu => "/dev/nvhost-ctrl-gpu",
            Self::HostAsGpu => "/dev/nvhost-as-gpu",
            Self::HostGpu => "/dev/nvhost-gpu",
            Self::HostTsgGpu => "/dev/nvhost-tsg-gpu",
            Self::NvHostNvdec => "/dev/nvhost-nvdec",
            Self::NvHostNvdec1 => "/dev/nvhost-nvdec1",
            Self::NvHostVic => "/dev/nvhost-vic",
            Self::NvHostNvjpg => "/dev/nvhost-nvjpg",
        }
    }
}

const fn device_kind(dev: &OpenDevice) -> DeviceKind {
    match dev {
        OpenDevice::Map => DeviceKind::Map,
        OpenDevice::HostCtrl(_) => DeviceKind::HostCtrl,
        OpenDevice::HostCtrlGpu => DeviceKind::HostCtrlGpu,
        OpenDevice::HostAsGpu(_) => DeviceKind::HostAsGpu,
        OpenDevice::HostGpu(_) => DeviceKind::HostGpu,
        OpenDevice::HostTsgGpu(_) => DeviceKind::HostTsgGpu,
        OpenDevice::HostMultimedia(mm) => match mm.kind {
            MultimediaDeviceKind::Nvdec => DeviceKind::NvHostNvdec,
            MultimediaDeviceKind::Nvdec1 => DeviceKind::NvHostNvdec1,
            MultimediaDeviceKind::Vic => DeviceKind::NvHostVic,
        },
        OpenDevice::HostNvjpg { .. } => DeviceKind::NvHostNvjpg,
    }
}

/// Horizon OS `nvdrv::INvDrvServices` session handler (`"nvdrv"`, `"nvdrv:a"`, `"nvdrv:s"`,
/// `"nvdrv:t"`).
#[derive(Debug, viberden_state::SaveState)]
pub struct NvDrvService {
    service_name: &'static str,
    state: Arc<Mutex<NvDrvState>>,
    initialized: bool,
    aruid: u64,
    native_gpu_profile: Option<u32>,
    session_fds: Vec<i32>,
    owned_events: BTreeMap<(i32, u32), KernelObjectHandle>,
}

impl NvDrvService {
    /// Creates a new `nvdrv::INvDrvServices` handler for `service_name` sharing `state`.
    #[must_use]
    pub const fn new(service_name: &'static str, state: Arc<Mutex<NvDrvState>>) -> Self {
        Self {
            service_name,
            state,
            initialized: false,
            aruid: 0,
            native_gpu_profile: None,
            session_fds: Vec::new(),
            owned_events: BTreeMap::new(),
        }
    }

    /// Creates a pre-initialized Switch 2 `"nvdrv:gsv"` session bound to `aruid` and the
    /// negotiated `native_gpu_profile` (`0x807` or `0x808`), returned by
    /// `IGraphicsSupervisor::GetNvidiaDriver` (TIPC cmd `1402`).
    #[must_use]
    pub const fn new_gsv(
        state: Arc<Mutex<NvDrvState>>,
        aruid: u64,
        native_gpu_profile: u32,
    ) -> Self {
        Self {
            service_name: "nvdrv:gsv",
            state,
            initialized: true,
            aruid,
            native_gpu_profile: Some(native_gpu_profile),
            session_fds: Vec::new(),
            owned_events: BTreeMap::new(),
        }
    }

    /// Returns the negotiated Switch 2 native GPU profile (`0x807`/`0x808`), if set.
    #[must_use]
    pub const fn native_gpu_profile(&self) -> Option<u32> {
        self.native_gpu_profile
    }

    fn uses_native_abi(&self, ctx: Option<&IpcContext<'_>>) -> bool {
        self.native_gpu_profile.is_some()
            || ctx.is_some_and(|c| c.platform() == viberden_hw_spec::PlatformFacts::SWITCH2)
    }

    /// Returns whether `Initialize` has been completed on this session.
    #[must_use]
    pub const fn is_initialized(&self) -> bool {
        self.initialized
    }

    /// Returns the ARUID registered via `SetAruid`.
    #[must_use]
    pub const fn aruid(&self) -> u64 {
        self.aruid
    }

    fn lock_state(&self) -> MutexGuard<'_, NvDrvState> {
        self.state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }

    fn handle_open(&mut self, ctx: &mut IpcContext<'_>, req: &IpcRequest<'_>) -> IpcResponse {
        if !self.initialized {
            return open_response(0, NvResult::NotInitialized);
        }
        let raw_path = req.auto_in(0);
        let path_len = raw_path
            .iter()
            .position(|&b| b == 0)
            .unwrap_or(raw_path.len());
        let path_bytes = raw_path.get(..path_len).unwrap_or(&[]);
        let Ok(path) = std::str::from_utf8(path_bytes) else {
            return open_response(INVALID_NVDRV_FD, NvResult::FileOperationFailed);
        };
        if path == "/dev/nvhost-prof-gpu" {
            ctx.record_nvdrv_event(NvdrvCallEvent {
                op: "open",
                device: String::from(path),
                fd: 0,
                ioctl: 0,
                in_len: path.len(),
                out_len: 0,
                result: NvResult::NotSupported as u32,
            });
            return open_response(0, NvResult::NotSupported);
        }
        let native_abi = self.uses_native_abi(Some(ctx));
        let res = self.lock_state().open_device_with_abi(path, native_abi);
        match res {
            Ok(fd) => {
                self.session_fds.push(fd);
                ctx.record_nvdrv_event(NvdrvCallEvent {
                    op: "open",
                    device: String::from(path),
                    fd,
                    ioctl: 0,
                    in_len: path.len(),
                    out_len: 0,
                    result: NvResult::Success as u32,
                });
                open_response(fd, NvResult::Success)
            }
            Err(err) => {
                ctx.record_nvdrv_event(NvdrvCallEvent {
                    op: "open",
                    device: String::from(path),
                    fd: INVALID_NVDRV_FD,
                    ioctl: 0,
                    in_len: path.len(),
                    out_len: 0,
                    result: err as u32,
                });
                open_response(INVALID_NVDRV_FD, err)
            }
        }
    }

    fn handle_ioctl1(&mut self, ctx: &mut IpcContext<'_>, req: &IpcRequest<'_>) -> IpcResponse {
        let gpu_ticks = gpu_ticks_at(ctx);
        self.handle_ioctl1_with_time(Some(ctx), req, gpu_ticks)
    }

    fn handle_ioctl1_with_time(
        &mut self,
        ctx: Option<&mut IpcContext<'_>>,
        req: &IpcRequest<'_>,
        gpu_ticks: u64,
    ) -> IpcResponse {
        let (Some(fd), Some(raw_ioctl)) = (read_i32_le(req.raw_in, 0), read_u32_le(req.raw_in, 4))
        else {
            return IpcResponse::err(ResultCode::CMIF_INVALID_IN_RAW_SIZE);
        };
        if !self.initialized {
            return nv_response(NvResult::NotInitialized);
        }
        let ioctl = Ioctl::decode(raw_ioctl);
        let input = req.auto_in(0);
        let mut out_buf = if ioctl.is_out {
            let out_cap = req.auto_out_cap(0);
            if out_cap > MAX_BUFFER_COPY_BYTES_PER_DESC {
                return IpcResponse::err(ResultCode::KERNEL_OUT_OF_MEMORY);
            }
            vec![0u8; out_cap]
        } else {
            Vec::new()
        };

        // In-flight async submits hold immutable `OwnedNvGpuAsView` snapshots and `as_free_space`/
        // `as_unmap_buffer`/`nvmap_ioc_free` mark `syncpoint_notify.note_async_unmap()` so guest
        // CPU memory unmap/reclaim drains only if backing RAM is released before the GPU finishes.
        // Avoiding a synchronous GPU drain here prevents stalling all guest cores behind the
        // global kernel lock during GPU VA unmaps.
        let native_abi = self.uses_native_abi(ctx.as_deref());
        let (
            mut nv_res,
            dev_path,
            pending_submit,
            zero_fill,
            tsg_notify,
            backend_arc,
            wait_may_end,
        ) = {
            let mut state = self.lock_state();
            let (r, p, ps, zf, tn) = state.dispatch_ioctl1_with_abi(
                &self.state,
                fd,
                ioctl,
                input,
                &mut out_buf,
                gpu_ticks,
                native_abi,
            );
            let backend = if tn.is_some() {
                state.gpu_backend.as_ref().map(Arc::clone)
            } else {
                None
            };
            // What is not parked is done at once without a thread of the GPU, so that nothing would
            // end a wait for more.
            let may_end = state.gpu_backend_is_async || state.any_channel_has_owed_fences();
            (r, p, ps, zf, tn, backend, may_end)
        };
        let mut ctx = ctx;
        if dev_path == Some("/dev/nvhost-ctrl")
            && ioctl.group == 0x00
            && ioctl.cmd == 0x1C
            && nv_res == NvResult::Success
            && let Some(ctx_ref) = ctx.as_deref_mut()
        {
            let params = load_fixed::<4>(input);
            let slot = usize::try_from(get_u32_le(&params, 0) & 0xFFFF).ok();
            let ev_to_clear = slot.and_then(|s| {
                self.lock_state()
                    .open_fds
                    .get(&fd)
                    .and_then(|dev| match dev {
                        OpenDevice::HostCtrl(ctrl) => ctrl.slots.get(s).and_then(|e| e.kevent),
                        _ => None,
                    })
            });
            if let Some(ev) = ev_to_clear {
                let _ = ctx_ref.clear_event(ev);
            }
        } else if wait_may_end
            && dev_path == Some("/dev/nvhost-ctrl")
            && ioctl.group == 0x00
            && matches!(ioctl.cmd, 0x1D | 0x1E)
            && nv_res == NvResult::NotImplemented
            && let Some(ctx_ref) = ctx.as_deref_mut()
        {
            nv_res = self.handle_host_ctrl_event_wait(
                ctx_ref,
                fd,
                ioctl.cmd == 0x1D,
                input,
                &mut out_buf,
            );
        }
        if let (Some((chan_fd, tsg_id, subctx)), Some(backend_arc)) = (tsg_notify, backend_arc)
            && let Ok(mut backend) = backend_arc.lock()
        {
            backend.on_channel_tsg_bound(chan_fd, tsg_id, subctx);
        }
        if let Some(ctx) = ctx.as_deref_mut() {
            ctx.record_nvdrv_event(NvdrvCallEvent {
                op: "ioctl1",
                device: String::from(dev_path.unwrap_or("<unknown>")),
                fd,
                ioctl: raw_ioctl,
                in_len: input.len(),
                out_len: out_buf.len(),
                result: nv_res as u32,
            });
        }
        if let Some(submit) = pending_submit {
            let Some(ctx) = ctx else {
                return nv_response(NvResult::InvalidState);
            };
            match submit {
                PendingNvSubmit::Gpu(gpu_submit) => ctx.defer_gpu_submit(*gpu_submit),
                PendingNvSubmit::Multimedia(mm_submit) => ctx.defer_multimedia_submit(mm_submit),
            }
        } else if should_record_nvdrv_gap(nv_res, ioctl) {
            if let (Some(ctx), Some(dev_path)) = (ctx, dev_path) {
                ctx.record_unknown_nvdrv_ioctl(dev_path, raw_ioctl, req);
            }
        } else if nv_res == NvResult::Success
            && let (Some((va, len)), Some(ctx)) = (zero_fill, ctx)
            && ctx.is_range_mapped(GuestVAddr::new(va), u64::try_from(len).unwrap_or(0))
        {
            ctx.defer_guest_write(GuestVAddr::new(va), vec![0u8; len]);
        }
        let mut resp = nv_response(nv_res);
        if ioctl.is_out {
            resp.push_auto_out(req, 0, out_buf);
        }
        resp
    }

    fn handle_ioctl2(&self, ctx: &mut IpcContext<'_>, req: &IpcRequest<'_>) -> IpcResponse {
        let gpu_ticks = gpu_ticks_at(ctx);
        self.handle_ioctl2_inner(Some(ctx), req, gpu_ticks)
    }

    fn handle_ioctl2_inner(
        &self,
        ctx: Option<&mut IpcContext<'_>>,
        req: &IpcRequest<'_>,
        gpu_ticks: u64,
    ) -> IpcResponse {
        let (Some(fd), Some(raw_ioctl)) = (read_i32_le(req.raw_in, 0), read_u32_le(req.raw_in, 4))
        else {
            return IpcResponse::err(ResultCode::CMIF_INVALID_IN_RAW_SIZE);
        };
        if !self.initialized {
            return nv_response(NvResult::NotInitialized);
        }
        let ioctl = Ioctl::decode(raw_ioctl);
        let input = req.auto_in(0);
        let inline_input = req.auto_in(1);
        let mut out_buf = if ioctl.is_out {
            let out_cap = req.auto_out_cap(0);
            if out_cap > MAX_BUFFER_COPY_BYTES_PER_DESC {
                return IpcResponse::err(ResultCode::KERNEL_OUT_OF_MEMORY);
            }
            vec![0u8; out_cap]
        } else {
            Vec::new()
        };

        let native_abi = self.uses_native_abi(ctx.as_deref());
        let (nv_res, dev_path, pending_submit) = self.lock_state().dispatch_ioctl2_with_abi(
            &self.state,
            fd,
            ioctl,
            input,
            inline_input,
            &mut out_buf,
            gpu_ticks,
            native_abi,
        );
        let mut ctx = ctx;
        if let Some(ctx) = ctx.as_deref_mut() {
            ctx.record_nvdrv_event(NvdrvCallEvent {
                op: "ioctl2",
                device: String::from(dev_path.unwrap_or("<unknown>")),
                fd,
                ioctl: raw_ioctl,
                in_len: input.len().saturating_add(inline_input.len()),
                out_len: out_buf.len(),
                result: nv_res as u32,
            });
        }
        if let Some(submit) = pending_submit {
            let Some(ctx) = ctx else {
                return nv_response(NvResult::InvalidState);
            };
            match submit {
                PendingNvSubmit::Gpu(gpu_submit) => ctx.defer_gpu_submit(*gpu_submit),
                PendingNvSubmit::Multimedia(mm_submit) => ctx.defer_multimedia_submit(mm_submit),
            }
        } else if should_record_nvdrv_gap(nv_res, ioctl)
            && let (Some(ctx), Some(dev_path)) = (ctx, dev_path)
        {
            ctx.record_unknown_nvdrv_ioctl(dev_path, raw_ioctl, req);
        }
        let mut resp = nv_response(nv_res);
        if ioctl.is_out {
            resp.push_auto_out(req, 0, out_buf);
        }
        resp
    }

    fn handle_ioctl3(&self, ctx: &mut IpcContext<'_>, req: &IpcRequest<'_>) -> IpcResponse {
        self.handle_ioctl3_inner(Some(ctx), req)
    }

    fn handle_ioctl3_inner(
        &self,
        ctx: Option<&mut IpcContext<'_>>,
        req: &IpcRequest<'_>,
    ) -> IpcResponse {
        let (Some(fd), Some(raw_ioctl)) = (read_i32_le(req.raw_in, 0), read_u32_le(req.raw_in, 4))
        else {
            return IpcResponse::err(ResultCode::CMIF_INVALID_IN_RAW_SIZE);
        };
        if !self.initialized {
            return nv_response(NvResult::NotInitialized);
        }
        let ioctl = Ioctl::decode(raw_ioctl);
        let input = req.auto_in(0);
        let (mut out_buf, mut inl_out_buf) = if ioctl.is_out {
            let out_cap = req.auto_out_cap(0);
            let inl_out_cap = req.auto_out_cap(1);
            let total_cap = out_cap.checked_add(inl_out_cap);
            if out_cap > MAX_BUFFER_COPY_BYTES_PER_DESC
                || inl_out_cap > MAX_BUFFER_COPY_BYTES_PER_DESC
                || total_cap.is_none_or(|t| t > MAX_BUFFER_COPY_BYTES_TOTAL)
            {
                return IpcResponse::err(ResultCode::KERNEL_OUT_OF_MEMORY);
            }
            (vec![0u8; out_cap], vec![0u8; inl_out_cap])
        } else {
            (Vec::new(), Vec::new())
        };

        let native_abi = self.uses_native_abi(ctx.as_deref());
        let (nv_res, dev_path) = self.lock_state().dispatch_ioctl3_with_abi(
            fd,
            ioctl,
            input,
            &mut out_buf,
            &mut inl_out_buf,
            native_abi,
            self.native_gpu_profile,
        );
        let mut ctx = ctx;
        if let Some(ctx) = ctx.as_deref_mut() {
            ctx.record_nvdrv_event(NvdrvCallEvent {
                op: "ioctl3",
                device: String::from(dev_path.unwrap_or("<unknown>")),
                fd,
                ioctl: raw_ioctl,
                in_len: input.len(),
                out_len: out_buf.len().saturating_add(inl_out_buf.len()),
                result: nv_res as u32,
            });
        }
        if should_record_nvdrv_gap(nv_res, ioctl)
            && let (Some(ctx), Some(dev_path)) = (ctx, dev_path)
        {
            ctx.record_unknown_nvdrv_ioctl(dev_path, raw_ioctl, req);
        }
        let mut resp = nv_response(nv_res);
        if ioctl.is_out {
            resp.push_auto_out(req, 0, out_buf);
            resp.push_auto_out(req, 1, inl_out_buf);
        }
        resp
    }

    fn handle_close(&mut self, ctx: &mut IpcContext<'_>, req: &IpcRequest<'_>) -> IpcResponse {
        let Some(fd) = read_i32_le(req.raw_in, 0) else {
            return IpcResponse::err(ResultCode::CMIF_INVALID_IN_RAW_SIZE);
        };
        if !self.initialized {
            return nv_response(NvResult::NotInitialized);
        }
        let dev_name = self
            .lock_state()
            .open_fds
            .get(&fd)
            .map_or("<unknown>", |dev| device_kind(dev).path());
        let (nv_res, closed_gpu_backend) = self.lock_state().close_fd(fd);
        ctx.record_nvdrv_event(NvdrvCallEvent {
            op: "close",
            device: String::from(dev_name),
            fd,
            ioctl: 0,
            in_len: 0,
            out_len: 0,
            result: nv_res as u32,
        });
        if let Some(backend_arc) = closed_gpu_backend
            && let Ok(mut backend) = backend_arc.lock()
        {
            backend.on_channel_close(fd);
        }
        self.session_fds.retain(|&open_fd| open_fd != fd);
        let stale_keys: Vec<(i32, u32)> = self
            .owned_events
            .keys()
            .copied()
            .filter(|&(ev_fd, _)| ev_fd == fd)
            .collect();
        for key in stale_keys {
            if let Some(obj_h) = self.owned_events.remove(&key) {
                let _ = ctx.release_service_ref(obj_h);
            }
        }
        nv_response(nv_res)
    }

    fn handle_initialize(&mut self, req: &IpcRequest<'_>) -> IpcResponse {
        if req.raw_in.len() < 4 {
            return IpcResponse::err(ResultCode::CMIF_INVALID_IN_RAW_SIZE);
        }
        if req.copy_handles.len() < 2 {
            return IpcResponse::err(ResultCode::KERNEL_INVALID_ARGUMENT);
        }
        self.initialized = true;
        nv_response(NvResult::Success)
    }

    fn handle_host_ctrl_event_wait(
        &mut self,
        ctx: &mut IpcContext<'_>,
        fd: i32,
        is_allocation: bool,
        input: &[u8],
        out_buf: &mut [u8],
    ) -> NvResult {
        let mut reply_buf = load_fixed::<16>(input);
        let fence_id = get_i32_le(&reply_buf, 0);
        let threshold = get_u32_le(&reply_buf, 4);
        let input_val = get_u32_le(&reply_buf, 12);
        let Ok(id_u32) = u32::try_from(fence_id) else {
            return NvResult::BadParameter;
        };
        let (ev_slot, existing_ev) = {
            let mut state = self.lock_state();
            let Some(slot) = state.syncpoints.slot(id_u32) else {
                return NvResult::BadParameter;
            };
            if slot.min_val.wrapping_sub(threshold).cast_signed() >= 0 {
                put_u32_le(&mut reply_buf, 12, slot.min_val);
                store_fixed(out_buf, &reply_buf);
                return NvResult::Success;
            }
            let waiting_evs: Vec<KernelObjectHandle> =
                state.native_waits.iter().map(|w| w.0).collect();
            let Some(OpenDevice::HostCtrl(ctrl)) = state.open_fds.get_mut(&fd) else {
                return NvResult::FileNotFound;
            };
            let picked = if is_allocation {
                let is_busy = |entry: &NvCtrlEventSlot| {
                    entry.kevent.is_some_and(|ev| waiting_evs.contains(&ev))
                };
                let same_sp = ctrl
                    .slots
                    .iter()
                    .position(|s| s.registered && s.assigned_syncpt == id_u32 && !is_busy(s));
                let unreg = ctrl.slots.iter().position(|s| !s.registered);
                let any_free = ctrl.slots.iter().position(|s| s.registered && !is_busy(s));
                let idx = same_sp.or(unreg).or(any_free).unwrap_or(0);
                ctrl.events_mask |= 1u64 << idx;
                if let Some(entry) = ctrl.slots.get_mut(idx) {
                    entry.registered = true;
                    entry.assigned_syncpt = id_u32;
                }
                idx
            } else {
                let Ok(idx) = usize::try_from(input_val & 0xFFFF) else {
                    return NvResult::BadParameter;
                };
                let Some(entry) = ctrl.slots.get_mut(idx) else {
                    return NvResult::BadParameter;
                };
                if !entry.registered {
                    return NvResult::BadParameter;
                }
                entry.assigned_syncpt = id_u32;
                idx
            };
            let ev = ctrl.slots.get(picked).and_then(|s| s.kevent);
            (picked, ev)
        };
        let key = (fd, u32::try_from(ev_slot).unwrap_or(0));
        let kevent = if let Some(ev) = existing_ev.or_else(|| self.owned_events.get(&key).copied())
        {
            ev
        } else {
            match ctx.create_owned_event(false) {
                Ok(h) => {
                    self.owned_events.insert(key, h);
                    h
                }
                Err(_) => return NvResult::InsufficientMemory,
            }
        };
        let _ = ctx.clear_event(kevent);
        let satisfied_now = {
            let mut state = self.lock_state();
            if let Some(OpenDevice::HostCtrl(ctrl)) = state.open_fds.get_mut(&fd)
                && let Some(entry) = ctrl.slots.get_mut(ev_slot)
            {
                entry.kevent = Some(kevent);
            }
            state.native_waits.retain(|w| w.0 != kevent);
            let res = match state.syncpoints.slot(id_u32) {
                Some(slot) if slot.min_val.wrapping_sub(threshold).cast_signed() >= 0 => {
                    Some(slot.min_val)
                }
                _ => {
                    state
                        .native_waits
                        .push((kevent, id_u32, u64::from(threshold), false));
                    None
                }
            };
            state.sync_native_waits_count();
            res
        };
        if let Some(cur_min) = satisfied_now {
            let _ = ctx.signal_event(kevent);
            put_u32_le(&mut reply_buf, 12, cur_min);
            store_fixed(out_buf, &reply_buf);
            return NvResult::Success;
        }
        let slot_u32 = u32::try_from(ev_slot).unwrap_or(0);
        let raw_val = if is_allocation {
            (1u32 << 28) | ((id_u32 & 0xFFF) << 16) | slot_u32
        } else {
            (id_u32 << 4) | slot_u32
        };
        put_u32_le(&mut reply_buf, 12, raw_val);
        store_fixed(out_buf, &reply_buf);
        NvResult::Timeout
    }

    fn handle_query_event(
        &mut self,
        ctx: &mut IpcContext<'_>,
        req: &IpcRequest<'_>,
    ) -> IpcResponse {
        let (Some(fd), Some(event_id)) = (read_i32_le(req.raw_in, 0), read_u32_le(req.raw_in, 4))
        else {
            return IpcResponse::err(ResultCode::CMIF_INVALID_IN_RAW_SIZE);
        };
        if !self.initialized {
            return nv_response(NvResult::NotInitialized);
        }
        let native_abi = self.uses_native_abi(Some(ctx));
        let (dev_name, host_ctrl_slot) = {
            let state = self.lock_state();
            let dev = state.open_fds.get(&fd);
            let name = dev.map_or("<unknown>", |d| device_kind(d).path());
            let ctrl_slot = dev.and_then(|d| match d {
                OpenDevice::HostCtrl(ctrl) => resolve_host_ctrl_event_slot(ctrl, event_id),
                _ => None,
            });
            (name, ctrl_slot)
        };
        let signaled = match self
            .lock_state()
            .validate_query_event_with_abi(fd, event_id, native_abi)
        {
            Ok(s) => {
                ctx.record_nvdrv_event(NvdrvCallEvent {
                    op: "query_event",
                    device: String::from(dev_name),
                    fd,
                    ioctl: event_id,
                    in_len: 0,
                    out_len: 0,
                    result: NvResult::Success as u32,
                });
                s
            }
            Err(nv_err) => {
                ctx.record_nvdrv_event(NvdrvCallEvent {
                    op: "query_event",
                    device: String::from(dev_name),
                    fd,
                    ioctl: event_id,
                    in_len: 0,
                    out_len: 0,
                    result: nv_err as u32,
                });
                return nv_response(nv_err);
            }
        };
        let key_event_id = host_ctrl_slot
            .and_then(|s| u32::try_from(s).ok())
            .unwrap_or(event_id);
        let key = (fd, key_event_id);
        let obj_h = if let Some(&existing) = self.owned_events.get(&key) {
            existing
        } else {
            match ctx.create_owned_event(signaled) {
                Ok(h) => {
                    self.owned_events.insert(key, h);
                    h
                }
                Err(rc) => return IpcResponse::err(rc),
            }
        };
        if let Some(slot_idx) = host_ctrl_slot
            && let Some(OpenDevice::HostCtrl(ctrl)) = self.lock_state().open_fds.get_mut(&fd)
            && let Some(entry) = ctrl.slots.get_mut(slot_idx)
        {
            entry.kevent = Some(obj_h);
        }
        IpcResponse {
            result: ResultCode::SUCCESS,
            raw_out: NvResult::Success.to_le_bytes().to_vec(),
            out_buffers_b: Vec::new(),
            out_buffers_c: Vec::new(),
            out_objects: vec![OutObject::CopyHandle(obj_h)],
            always_move_handles: false,
        }
    }

    fn handle_set_aruid(&mut self, req: &IpcRequest<'_>) -> IpcResponse {
        let Some(aruid) = read_u64_le(req.raw_in, 0) else {
            return IpcResponse::err(ResultCode::CMIF_INVALID_IN_RAW_SIZE);
        };
        self.aruid = aruid;
        nv_response(NvResult::Success)
    }
}

impl ServiceHandler for NvDrvService {
    crate::ipc::saved_service!(NvDrvService);

    fn service_name(&self) -> &'static str {
        self.service_name
    }

    fn interface_name(&self) -> &'static str {
        "nvdrv::INvDrvServices"
    }

    fn command_table(&self) -> &'static [ServiceCmdMeta] {
        NVDRV_COMMANDS
    }

    fn handle_request(&mut self, ctx: &mut IpcContext<'_>, req: &IpcRequest<'_>) -> IpcResponse {
        match req.cmd_id {
            0 => self.handle_open(ctx, req),
            1 => self.handle_ioctl1(ctx, req),
            2 => self.handle_close(ctx, req),
            3 => self.handle_initialize(req),
            4 => self.handle_query_event(ctx, req),
            6 => {
                ctx.record_stub_ok(self.interface_name(), 6);
                nv_response(NvResult::Success)
            }
            8 => self.handle_set_aruid(req),
            9 => {
                ctx.record_stub_ok(self.interface_name(), 9);
                IpcResponse::ok()
            }
            11 => self.handle_ioctl2(ctx, req),
            12 => self.handle_ioctl3(ctx, req),
            13 => {
                ctx.record_stub_ok(self.interface_name(), 13);
                IpcResponse::ok()
            }
            _ => {
                ctx.record_unimplemented(self.interface_name(), req.cmd_id, req);
                IpcResponse::err(ResultCode::KERNEL_NOT_IMPLEMENTED)
            }
        }
    }

    fn stand_still(&self, still: bool) {
        let queue = (self.lock_state().host1x_ahead.as_ref())
            .and_then(Host1xAhead::queue)
            .filter(|_| still)
            .cloned();
        if let Some(queue) = queue {
            queue.finish();
        }
    }

    fn on_close(&mut self, ctx: &mut IpcContext<'_>) {
        let events: Vec<KernelObjectHandle> = self.owned_events.values().copied().collect();
        self.owned_events.clear();
        for obj_h in events {
            let _ = ctx.release_service_ref(obj_h);
        }
        let fds = std::mem::take(&mut self.session_fds);
        let closed_gpu_fds: Vec<(i32, SharedGpuChannelBackend)> = {
            let mut state = self.lock_state();
            fds.into_iter()
                .filter_map(|fd| {
                    let (_res, backend) = state.close_fd(fd);
                    backend.map(|b| (fd, b))
                })
                .collect()
        };
        for (fd, backend_arc) in closed_gpu_fds {
            if let Ok(mut backend) = backend_arc.lock() {
                backend.on_channel_close(fd);
            }
        }
    }
}

/// Static command table for `nvmemp` (`nvdrv::NVMEMP`).
pub const NVMEMP_COMMANDS: &[ServiceCmdMeta] = &[
    ServiceCmdMeta {
        cmd_id: 0,
        name: "Open",
        status: ServiceCmdStatus::StubOk,
    },
    ServiceCmdMeta {
        cmd_id: 1,
        name: "GetAruid",
        status: ServiceCmdStatus::StubOk,
    },
];

/// Horizon OS `nvmemp` service handler (`0:Open`, `1:GetAruid`).
#[derive(Debug, Default, viberden_state::SaveState)]
pub struct NvMempService;

impl NvMempService {
    /// Creates a fresh `nvmemp` service handler.
    #[must_use]
    pub const fn new() -> Self {
        Self
    }
}

impl ServiceHandler for NvMempService {
    crate::ipc::saved_service!(NvMempService);

    fn service_name(&self) -> &'static str {
        "nvmemp"
    }

    fn interface_name(&self) -> &'static str {
        "nvdrv::NVMEMP"
    }

    fn command_table(&self) -> &'static [ServiceCmdMeta] {
        NVMEMP_COMMANDS
    }

    fn handle_request(&mut self, ctx: &mut IpcContext<'_>, req: &IpcRequest<'_>) -> IpcResponse {
        match req.cmd_id {
            0 => {
                ctx.record_stub_ok(self.interface_name(), 0);
                IpcResponse::ok()
            }
            1 => {
                ctx.record_stub_ok(self.interface_name(), 1);
                IpcResponse::ok_raw(0_u64.to_le_bytes().to_vec())
            }
            _ => {
                ctx.record_unimplemented(self.interface_name(), req.cmd_id, req);
                IpcResponse::err(ResultCode::KERNEL_NOT_IMPLEMENTED)
            }
        }
    }
}

// -----------------------------------------------------------------------------
// Wire & AutoSelect helpers
// -----------------------------------------------------------------------------

const fn should_record_nvdrv_gap(nv_res: NvResult, ioctl: Ioctl) -> bool {
    matches!(nv_res, NvResult::NotImplemented)
        || (matches!(nv_res, NvResult::NotSupported) && ioctl.group == b'A' && ioctl.cmd == 0x0C)
}

fn open_response(fd: i32, res: NvResult) -> IpcResponse {
    let mut raw = Vec::with_capacity(8);
    raw.extend_from_slice(&fd.to_le_bytes());
    raw.extend_from_slice(&res.to_le_bytes());
    IpcResponse::ok_raw(raw)
}

fn nv_response(res: NvResult) -> IpcResponse {
    IpcResponse::ok_raw(res.to_le_bytes().to_vec())
}

fn gpu_ticks_at(ctx: &IpcContext<'_>) -> u64 {
    ctx.system_tick().saturating_mul(GPU_TICKS_PER_SYSTEM_TICK)
}

fn align_up_u64(val: u64, align: u64) -> Option<u64> {
    if !align.is_power_of_two() {
        return None;
    }
    let mask = align.checked_sub(1)?;
    val.checked_add(mask).map(|v| v & !mask)
}

fn load_fixed<const N: usize>(input: &[u8]) -> [u8; N] {
    let mut out = [0u8; N];
    let n = input.len().min(N);
    if let (Some(dst), Some(src)) = (out.get_mut(..n), input.get(..n)) {
        dst.copy_from_slice(src);
    }
    out
}

fn store_fixed(output: &mut [u8], src: &[u8]) {
    let n = output.len().min(src.len());
    if let (Some(dst), Some(s)) = (output.get_mut(..n), src.get(..n)) {
        dst.copy_from_slice(s);
    }
}

fn read_u32_le(buf: &[u8], off: usize) -> Option<u32> {
    let end = off.checked_add(4)?;
    let slice = buf.get(off..end)?;
    let arr: [u8; 4] = slice.try_into().ok()?;
    Some(u32::from_le_bytes(arr))
}

fn read_i32_le(buf: &[u8], off: usize) -> Option<i32> {
    read_u32_le(buf, off).map(|v| i32::from_le_bytes(v.to_le_bytes()))
}

fn read_u64_le(buf: &[u8], off: usize) -> Option<u64> {
    let end = off.checked_add(8)?;
    let slice = buf.get(off..end)?;
    let arr: [u8; 8] = slice.try_into().ok()?;
    Some(u64::from_le_bytes(arr))
}

fn has_enough_inline_entries(
    input: &[u8],
    inline_input: Option<&[u8]>,
    kickoff: bool,
    num_entries: u32,
) -> bool {
    let available_bytes = if let Some(inl) = inline_input {
        inl.len()
    } else if !kickoff {
        input.len().saturating_sub(24)
    } else {
        return true;
    };
    let avail_entries = u64::try_from(available_bytes)
        .unwrap_or(0)
        .checked_div(GPFIFO_ENTRY_SIZE)
        .unwrap_or(0);
    u64::from(num_entries) <= avail_entries
}

fn decode_gpfifo_entries(bytes: Option<&[u8]>) -> Option<Vec<u64>> {
    let (chunks, rem) = bytes?.as_chunks::<8>();
    if !rem.is_empty() {
        return None;
    }
    Some(chunks.iter().copied().map(u64::from_le_bytes).collect())
}

fn get_u32_le(buf: &[u8], off: usize) -> u32 {
    read_u32_le(buf, off).unwrap_or(0)
}

fn get_i32_le(buf: &[u8], off: usize) -> i32 {
    read_i32_le(buf, off).unwrap_or(0)
}

fn get_u64_le(buf: &[u8], off: usize) -> u64 {
    read_u64_le(buf, off).unwrap_or(0)
}

fn get_i64_le(buf: &[u8], off: usize) -> i64 {
    i64::from_le_bytes(get_u64_le(buf, off).to_le_bytes())
}

fn put_u32_le(buf: &mut [u8], off: usize, val: u32) {
    if let Some(end) = off.checked_add(4)
        && let Some(dst) = buf.get_mut(off..end)
    {
        dst.copy_from_slice(&val.to_le_bytes());
    }
}

fn put_i32_le(buf: &mut [u8], off: usize, val: i32) {
    put_u32_le(buf, off, u32::from_le_bytes(val.to_le_bytes()));
}

fn put_u64_le(buf: &mut [u8], off: usize, val: u64) {
    if let Some(end) = off.checked_add(8)
        && let Some(dst) = buf.get_mut(off..end)
    {
        dst.copy_from_slice(&val.to_le_bytes());
    }
}

fn put_i64_le(buf: &mut [u8], off: usize, val: i64) {
    put_u64_le(buf, off, u64::from_le_bytes(val.to_le_bytes()));
}

/// Builds the exact 160-byte Switch 1 GM20B `IoctlGpuCharacteristics` payload.
fn build_gpu_characteristics_struct() -> [u8; GPU_CHAR_STRUCT_SIZE] {
    let mut gc = [0u8; GPU_CHAR_STRUCT_SIZE];
    put_u32_le(&mut gc, 0x00, 0x120); // arch (NVGPU_GPU_ARCH_GM200)
    put_u32_le(&mut gc, 0x04, 0xB); // impl (NVGPU_GPU_IMPL_GM20B)
    put_u32_le(&mut gc, 0x08, 0xA1); // rev
    put_u32_le(&mut gc, 0x0C, 0x1); // num_gpc
    put_u64_le(&mut gc, 0x10, 0x4_0000); // l2_cache_size
    put_u64_le(&mut gc, 0x18, 0x0); // on_board_video_memory_size
    put_u32_le(&mut gc, 0x20, 0x2); // num_tpc_per_gpc
    put_u32_le(&mut gc, 0x24, 0x20); // bus_type (AXI)
    put_u32_le(&mut gc, 0x28, 0x2_0000); // big_page_size
    put_u32_le(&mut gc, 0x2C, 0x2_0000); // compression_page_size
    put_u32_le(&mut gc, 0x30, 0x1B); // pde_coverage_bit_count
    put_u32_le(&mut gc, 0x34, 0x3_0000); // available_big_page_sizes
    put_u32_le(&mut gc, 0x38, 0x1); // gpc_mask
    put_u32_le(&mut gc, 0x3C, 0x503); // sm_arch_sm_version
    put_u32_le(&mut gc, 0x40, 0x503); // sm_arch_spa_version
    put_u32_le(&mut gc, 0x44, 0x80); // sm_arch_warp_count
    put_u32_le(&mut gc, 0x48, 0x28); // gpu_va_bit_count
    put_u32_le(&mut gc, 0x4C, 0x0); // reserved
    put_u64_le(&mut gc, 0x50, 0x55); // flags
    put_u32_le(&mut gc, 0x58, 0x902D); // twod_class
    put_u32_le(&mut gc, 0x5C, 0xB197); // threed_class
    put_u32_le(&mut gc, 0x60, 0xB1C0); // compute_class
    put_u32_le(&mut gc, 0x64, 0xB06F); // gpfifo_class
    put_u32_le(&mut gc, 0x68, 0xA140); // inline_to_memory_class
    put_u32_le(&mut gc, 0x6C, 0xB0B5); // dma_copy_class
    put_u32_le(&mut gc, 0x70, 0x1); // max_fbps_count
    put_u32_le(&mut gc, 0x74, 0x0); // fbp_en_mask
    put_u32_le(&mut gc, 0x78, 0x2); // max_ltc_per_fbp
    put_u32_le(&mut gc, 0x7C, 0x1); // max_lts_per_ltc
    put_u32_le(&mut gc, 0x80, 0x0); // max_tex_per_tpc
    put_u32_le(&mut gc, 0x84, 0x1); // max_gpc_count
    put_u32_le(&mut gc, 0x88, 0x2_1D70); // rop_l2_en_mask_0
    put_u32_le(&mut gc, 0x8C, 0x0); // rop_l2_en_mask_1
    put_u64_le(&mut gc, 0x90, 0x62_3032_6D67); // chipname ("gm20b")
    put_u64_le(&mut gc, 0x98, 0x0); // gr_compbit_store_base_hw
    gc
}

fn build_gpu_characteristics_packet() -> [u8; GPU_CHAR_PACKET_SIZE] {
    let mut pkt = [0u8; GPU_CHAR_PACKET_SIZE];
    put_u64_le(&mut pkt, 0x00, 0xA0);
    put_u64_le(&mut pkt, 0x08, 0xDEAD_BEEF);
    let gc = build_gpu_characteristics_struct();
    if let Some(dst) = pkt.get_mut(0x10..GPU_CHAR_PACKET_SIZE) {
        dst.copy_from_slice(&gc);
    }
    pkt
}

#[cfg(test)]
#[expect(
    clippy::cast_possible_truncation,
    reason = "unit tests for nvdrv service and devices"
)]
mod tests {
    use viberden_hw_spec::{PlatformFacts, hos_catalog};
    use viberden_types::KernelObjectHandle;

    use super::*;

    use crate::handle_table::PSEUDO_HANDLE_CURRENT_PROCESS;
    use crate::ipc::wire::{BufferDescriptorABW, BufferDescriptorC, BufferDescriptorX};
    use crate::ipc::{IpcBridge, IpcRouter};
    use crate::services::test_harness::{
        BUF_A0_VA, BUF_B0_VA, BUF_C0_VA, BUF_X0_VA, BUF_X1_VA, MockGuestMem, build_cmif_req,
        make_kernel, open_direct_session, send_cmif,
    };
    use crate::svc::KernelState;

    const BUF_A1_VA: u64 = 0x2011_0000;
    const BUF_B1_VA: u64 = 0x2021_0000;

    const fn make_ioctl(group: u8, cmd: u8, len: u16, is_in: bool, is_out: bool) -> u32 {
        (cmd as u32)
            | ((group as u32) << 8)
            | (((len as u32) & 0x3FFF) << 16)
            | (if is_in { 1u32 << 30 } else { 0 })
            | (if is_out { 1u32 << 31 } else { 0 })
    }

    struct NvTestEnv {
        kernel: KernelState,
        caller: KernelObjectHandle,
        router: IpcRouter,
        mem: MockGuestMem,
        session: KernelObjectHandle,
        state: Arc<Mutex<NvDrvState>>,
        tmem_handle: u32,
    }

    impl NvTestEnv {
        fn new(service_name: &'static str) -> Self {
            let (mut kernel, caller) = make_kernel(PlatformFacts::SWITCH1);
            let mut router = IpcRouter::new().expect("router");
            let state = Arc::new(Mutex::new(NvDrvState::new()));
            let st_clone = Arc::clone(&state);
            router
                .registry_mut()
                .register(service_name, move || {
                    Box::new(NvDrvService::new(service_name, Arc::clone(&st_clone)))
                })
                .expect("register nvdrv");
            let (_gh, session) = open_direct_session(&mut kernel, &mut router, service_name);
            let tmem_obj = kernel.create_event_object(false).expect("tmem placeholder");
            let tmem_handle = kernel
                .insert_ipc_handle(tmem_obj)
                .expect("insert tmem")
                .raw();
            Self {
                kernel,
                caller,
                router,
                mem: MockGuestMem::new(),
                session,
                state,
                tmem_handle,
            }
        }

        fn initialize(&mut self) -> u32 {
            let req = build_cmif_req(
                false,
                &[PSEUDO_HANDLE_CURRENT_PROCESS, self.tmem_handle],
                &[],
                &[],
                &[],
                &[],
                3,
                &0x0001_0000_u32.to_le_bytes(),
            );
            let resp = send_cmif(
                &mut self.router,
                &mut self.kernel,
                self.caller,
                self.session,
                &mut self.mem,
                &req,
            );
            assert_eq!(resp.result, ResultCode::SUCCESS);
            u32::from_le_bytes(resp.raw_out[0..4].try_into().expect("nvres"))
        }

        fn open(&mut self, path: &str) -> (i32, u32) {
            let mut bytes = path.as_bytes().to_vec();
            bytes.push(0);
            self.mem.write_raw(BUF_A0_VA, &bytes);
            let desc_a = BufferDescriptorABW {
                address: BUF_A0_VA,
                size: bytes.len() as u64,
                flags: 0,
            };
            let req = build_cmif_req(false, &[], &[], &[desc_a], &[], &[], 0, &[]);
            let resp = send_cmif(
                &mut self.router,
                &mut self.kernel,
                self.caller,
                self.session,
                &mut self.mem,
                &req,
            );
            assert_eq!(resp.result, ResultCode::SUCCESS);
            let fd = i32::from_le_bytes(resp.raw_out[0..4].try_into().expect("fd"));
            let nv_res = u32::from_le_bytes(resp.raw_out[4..8].try_into().expect("nvres"));
            (fd, nv_res)
        }

        fn close(&mut self, fd: i32) -> u32 {
            let req = build_cmif_req(false, &[], &[], &[], &[], &[], 2, &fd.to_le_bytes());
            let resp = send_cmif(
                &mut self.router,
                &mut self.kernel,
                self.caller,
                self.session,
                &mut self.mem,
                &req,
            );
            assert_eq!(resp.result, ResultCode::SUCCESS);
            u32::from_le_bytes(resp.raw_out[0..4].try_into().expect("nvres"))
        }

        fn ioctl1(&mut self, fd: i32, ioctl: u32, input: &[u8], out_len: usize) -> (u32, Vec<u8>) {
            self.mem.write_raw(BUF_A0_VA, input);
            self.mem.write_raw(BUF_B0_VA, &vec![0xAA; out_len]);
            let a = BufferDescriptorABW {
                address: BUF_A0_VA,
                size: input.len() as u64,
                flags: 0,
            };
            let b = BufferDescriptorABW {
                address: BUF_B0_VA,
                size: out_len as u64,
                flags: 0,
            };
            let mut raw_in = Vec::with_capacity(8);
            raw_in.extend_from_slice(&fd.to_le_bytes());
            raw_in.extend_from_slice(&ioctl.to_le_bytes());
            let req = build_cmif_req(false, &[], &[], &[a], &[b], &[], 1, &raw_in);
            let resp = send_cmif(
                &mut self.router,
                &mut self.kernel,
                self.caller,
                self.session,
                &mut self.mem,
                &req,
            );
            assert_eq!(resp.result, ResultCode::SUCCESS);
            let nv_res = u32::from_le_bytes(resp.raw_out[0..4].try_into().expect("nvres"));
            let out = self.mem.read_raw(BUF_B0_VA, out_len);
            (nv_res, out)
        }

        fn ioctl2(
            &mut self,
            fd: i32,
            ioctl: u32,
            input: &[u8],
            inline_in: &[u8],
            out_len: usize,
        ) -> (u32, Vec<u8>) {
            self.mem.write_raw(BUF_A0_VA, input);
            self.mem.write_raw(BUF_A1_VA, inline_in);
            self.mem.write_raw(BUF_B0_VA, &vec![0xAA; out_len]);
            let a0 = BufferDescriptorABW {
                address: BUF_A0_VA,
                size: input.len() as u64,
                flags: 0,
            };
            let a1 = BufferDescriptorABW {
                address: BUF_A1_VA,
                size: inline_in.len() as u64,
                flags: 0,
            };
            let b0 = BufferDescriptorABW {
                address: BUF_B0_VA,
                size: out_len as u64,
                flags: 0,
            };
            let mut raw_in = Vec::with_capacity(8);
            raw_in.extend_from_slice(&fd.to_le_bytes());
            raw_in.extend_from_slice(&ioctl.to_le_bytes());
            let req = build_cmif_req(false, &[], &[], &[a0, a1], &[b0], &[], 11, &raw_in);
            let resp = send_cmif(
                &mut self.router,
                &mut self.kernel,
                self.caller,
                self.session,
                &mut self.mem,
                &req,
            );
            assert_eq!(resp.result, ResultCode::SUCCESS);
            let nv_res = u32::from_le_bytes(resp.raw_out[0..4].try_into().expect("nvres"));
            let out = self.mem.read_raw(BUF_B0_VA, out_len);
            (nv_res, out)
        }

        fn ioctl3(
            &mut self,
            fd: i32,
            ioctl: u32,
            input: &[u8],
            out_len: usize,
            inl_out_len: usize,
        ) -> (u32, Vec<u8>, Vec<u8>) {
            self.mem.write_raw(BUF_A0_VA, input);
            self.mem.write_raw(BUF_B0_VA, &vec![0xAA; out_len]);
            self.mem.write_raw(BUF_B1_VA, &vec![0xBB; inl_out_len]);
            let a0 = BufferDescriptorABW {
                address: BUF_A0_VA,
                size: input.len() as u64,
                flags: 0,
            };
            let b0 = BufferDescriptorABW {
                address: BUF_B0_VA,
                size: out_len as u64,
                flags: 0,
            };
            let b1 = BufferDescriptorABW {
                address: BUF_B1_VA,
                size: inl_out_len as u64,
                flags: 0,
            };
            let mut raw_in = Vec::with_capacity(8);
            raw_in.extend_from_slice(&fd.to_le_bytes());
            raw_in.extend_from_slice(&ioctl.to_le_bytes());
            let req = build_cmif_req(false, &[], &[], &[a0], &[b0, b1], &[], 12, &raw_in);
            let resp = send_cmif(
                &mut self.router,
                &mut self.kernel,
                self.caller,
                self.session,
                &mut self.mem,
                &req,
            );
            assert_eq!(resp.result, ResultCode::SUCCESS);
            let nv_res = u32::from_le_bytes(resp.raw_out[0..4].try_into().expect("nvres"));
            let out0 = self.mem.read_raw(BUF_B0_VA, out_len);
            let out1 = self.mem.read_raw(BUF_B1_VA, inl_out_len);
            (nv_res, out0, out1)
        }

        fn query_event(&mut self, fd: i32, event_id: u32) -> (u32, Vec<u32>) {
            let mut raw_in = Vec::with_capacity(8);
            raw_in.extend_from_slice(&fd.to_le_bytes());
            raw_in.extend_from_slice(&event_id.to_le_bytes());
            let req = build_cmif_req(false, &[], &[], &[], &[], &[], 4, &raw_in);
            let resp = send_cmif(
                &mut self.router,
                &mut self.kernel,
                self.caller,
                self.session,
                &mut self.mem,
                &req,
            );
            assert_eq!(resp.result, ResultCode::SUCCESS);
            let nv_res = u32::from_le_bytes(resp.raw_out[0..4].try_into().expect("nvres"));
            (nv_res, resp.copy_handles)
        }
    }

    #[test]
    fn a_wait_for_a_shown_frame_gives_up_only_when_the_gpu_does_nothing() {
        const LIMIT: Duration = Duration::from_millis(60);
        let mut nvdrv = NvDrvState::new();
        let sp = nvdrv.syncpoints_mut().allocate_syncpoint().unwrap();
        let mut parked = NvHostGpuState::new(sp, false);
        parked.owed_fences.push_back(1);
        (nvdrv.open_fds).insert(7, OpenDevice::HostGpu(Box::new(parked)));
        let notify = nvdrv.syncpoint_notify();
        let state = Arc::new(Mutex::new(nvdrv));
        let wait = |limit| {
            let state = Arc::clone(&state);
            std::thread::spawn(move || {
                let start = Instant::now();
                let result = wait_syncpoint_blocking(&state, sp, 1, limit);
                (result, start.elapsed())
            })
        };

        // The channel is parked, and nobody comes. The frame that waits is itself in flight, and
        // the channel is looked at again and again without a command that can go on.
        notify.begin_in_flight();
        let waiter = wait(SyncpointWaitLimit::Idle(LIMIT));
        let start = Instant::now();
        while !waiter.is_finished() && start.elapsed() < 100 * LIMIT {
            notify.begin_in_flight();
            notify.gpu_at_work().nothing_done();
            notify.end_in_flight();
            notify.bump_and_notify();
            std::thread::sleep(Duration::from_millis(1));
        }
        assert!(waiter.is_finished());
        let (idle, took) = waiter.join().unwrap();
        assert_eq!(idle, (NvResult::Timeout, 0));
        assert!(took >= LIMIT);

        // Many short pieces of work, together much longer than the limit.
        let waiter = wait(SyncpointWaitLimit::Idle(LIMIT));
        let start = Instant::now();
        while start.elapsed() < 4 * LIMIT {
            drop(notify.gpu_at_work());
            std::thread::sleep(Duration::from_millis(1));
        }
        assert!(!waiter.is_finished());
        // One long piece.
        let at_work = notify.gpu_at_work();
        // What is part of that work does not wait for itself for ever.
        let whole = wait_syncpoint_blocking(&state, sp, 1, SyncpointWaitLimit::Whole(LIMIT));
        assert_eq!(whole, (NvResult::Timeout, 0));
        std::thread::sleep(4 * LIMIT);
        assert!(!waiter.is_finished());
        (state.lock().unwrap().syncpoints_mut()).increment_sync(sp, 1);
        drop(at_work);
        notify.end_in_flight();
        notify.bump_and_notify();
        assert_eq!(waiter.join().unwrap().0, (NvResult::Success, 1));
    }

    #[test]
    fn a_session_that_ends_waits_for_the_work_of_the_gpu_but_not_for_parked_work() {
        const NEVER: SyncpointWaitLimit = SyncpointWaitLimit::Idle(Duration::from_secs(3600));
        let mut nvdrv = NvDrvState::new();
        let sp = nvdrv.syncpoints_mut().allocate_syncpoint().unwrap();
        let mut parked = NvHostGpuState::new(sp, false);
        parked.owed_fences.push_back(1);
        (nvdrv.open_fds).insert(7, OpenDevice::HostGpu(Box::new(parked)));
        let notify = nvdrv.syncpoint_notify();
        let state = Arc::new(Mutex::new(nvdrv));

        let at_work = notify.gpu_at_work();
        let waiter = std::thread::spawn({
            let state = Arc::clone(&state);
            move || wait_syncpoint_blocking(&state, sp, 1, NEVER)
        });
        notify.close();
        std::thread::sleep(3 * IDLE_AT_CLOSE);
        assert!(!waiter.is_finished());
        drop(at_work);
        let start = Instant::now();
        while !waiter.is_finished() && start.elapsed() < Duration::from_secs(20) {
            std::thread::sleep(Duration::from_millis(1));
        }
        assert!(waiter.is_finished());
        assert_eq!(waiter.join().unwrap(), (NvResult::Timeout, 0));
    }

    #[test]
    fn a_reserved_fence_passes_only_when_its_parked_work_completes() {
        let mut table = SyncpointTable::new();
        let id = table.allocate_syncpoint().unwrap();
        // A finished submit (+2), then a parked one whose fence is handed out at 4.
        assert_eq!(table.increment_sync(id, 2), Some(2));
        assert_eq!(table.reserve(id, 2), Some(4));
        assert_eq!(table.read_allocated(id), Some(2));
        // An increment the commands make moves the completed counter alone, as on Host1x.
        let mut local = SyncpointTable::new();
        let _ = local.increment_sync(id, 1);
        table.complete_from(&local);
        assert_eq!(table.read_allocated(id), Some(3));
        assert_eq!(table.slot(id).unwrap().max_val, 4);
        // The parked submit completes; the undeclared increment leaves no threshold behind.
        assert_eq!(table.complete(id, 2), Some(5));
        assert_eq!(table.slot(id).unwrap().max_val, 5);
    }

    /// A GPU thread that has not run anything yet.
    struct HeldBackend(Arc<Mutex<Vec<AsyncGpuSubmitJob>>>);

    impl NvGpuChannelBackend for HeldBackend {
        fn is_async(&self) -> bool {
            true
        }

        fn enqueue_async_submit(&mut self, job: AsyncGpuSubmitJob) -> NvResult {
            self.0.lock().expect("jobs").push(job);
            NvResult::Success
        }

        fn submit_gpfifo(
            &mut self,
            _: i32,
            _: &[u64],
            _: &OwnedNvGpuAsView,
            _: &mut SyncpointTable,
            _: u64,
        ) -> NvResult {
            NvResult::NotImplemented
        }
    }

    #[test]
    fn only_the_commands_complete_the_increments_the_guest_declares() {
        let mut env = NvTestEnv::new("nvdrv");
        assert_eq!(env.initialize(), NvResult::Success.as_u32());
        let (fd, _) = env.open("/dev/nvhost-gpu");
        let (_, out) = env.ioctl1(fd, make_ioctl(b'H', 0x18, 32, true, true), &[0u8; 32], 32);
        let sp = u32::try_from(get_i32_le(&out, 12)).expect("sp");
        let jobs = Arc::new(Mutex::new(Vec::new()));
        env.state
            .lock()
            .expect("lock")
            .attach_gpu_backend(Box::new(HeldBackend(Arc::clone(&jobs))));
        let completed = |env: &NvTestEnv| {
            let st = env.state.lock().expect("lock");
            st.syncpoints().read_allocated(sp).expect("allocated")
        };

        // One entry whose commands make the 4 increments declared; the driver adds none.
        let mut hdr = [0u8; 24];
        put_u32_le(&mut hdr, 8, 1);
        put_u32_le(&mut hdr, 12, SUBMIT_FLAG_INCREMENT_VALUE);
        put_u32_le(&mut hdr, 20, 4);
        let submit = make_ioctl(b'H', 0x1B, 24, true, true);
        let (rc, out) = env.ioctl2(fd, submit, &hdr, &[0u8; 8], 24);
        assert_eq!(rc, NvResult::Success.as_u32());
        assert_eq!(get_u32_le(&out, 20), 4);
        assert_eq!(completed(&env), 0, "nothing has run");

        // A submission without commands waits for its turn too.
        let mut empty = [0u8; 24];
        put_u32_le(&mut empty, 12, SUBMIT_FLAG_FENCE_INCREMENT);
        let (rc, out) = env.ioctl1(fd, submit, &empty, 24);
        assert_eq!(rc, NvResult::Success.as_u32());
        assert_eq!(get_u32_le(&out, 20), 6);
        assert_eq!(completed(&env), 0, "the work before it has not run");
        assert_eq!(jobs.lock().expect("jobs").len(), 2);

        let job = jobs.lock().expect("jobs").remove(0);
        let mut by_commands = SyncpointTable::new();
        for _ in 0..4 {
            let _ = by_commands.increment_sync(sp, 1);
        }
        env.state.lock().expect("lock").record_async_submit_outcome(
            job.channel_fd,
            job.channel_syncpoint,
            job.fence_delta,
            &by_commands,
            false,
        );
        assert_eq!(completed(&env), 4, "the threshold handed out, and no more");
    }

    #[test]
    fn nvdrv_command_table_matches_hos_catalog() {
        for cmd in NVDRV_COMMANDS {
            assert_eq!(
                hos_catalog::lookup_command("nvdrv::INvDrvServices", cmd.cmd_id),
                Some(cmd.name)
            );
        }
        let decoded = Ioctl::decode(make_ioctl(b'G', 0x05, 0xB0, true, true));
        assert_eq!(decoded.group, b'G');
        assert_eq!(decoded.cmd, 0x05);
        assert_eq!(decoded.length, 0xB0);
        assert!(decoded.is_in);
        assert!(decoded.is_out);
    }

    #[test]
    fn open_uninitialized_all_devices_prof_gpu_and_unknown() {
        let mut env = NvTestEnv::new("nvdrv");
        // Before Initialize -> (0, NotInitialized)
        assert_eq!(
            env.open("/dev/nvmap"),
            (0, NvResult::NotInitialized.as_u32())
        );

        // Initialize requires 2 copy handles
        let bad_init = build_cmif_req(
            false,
            &[PSEUDO_HANDLE_CURRENT_PROCESS],
            &[],
            &[],
            &[],
            &[],
            3,
            &0x1000_u32.to_le_bytes(),
        );
        let bad_resp = send_cmif(
            &mut env.router,
            &mut env.kernel,
            env.caller,
            env.session,
            &mut env.mem,
            &bad_init,
        );
        assert_eq!(bad_resp.result, ResultCode::KERNEL_INVALID_ARGUMENT);

        assert_eq!(env.initialize(), NvResult::Success.as_u32());

        // /dev/nvhost-prof-gpu -> (0, NotSupported)
        assert_eq!(
            env.open("/dev/nvhost-prof-gpu"),
            (0, NvResult::NotSupported.as_u32())
        );

        // Unknown -> (-1, FileOperationFailed)
        assert_eq!(
            env.open("/dev/nonexistent"),
            (INVALID_NVDRV_FD, NvResult::FileOperationFailed.as_u32())
        );

        // Open all 5 valid devices
        let mut fds = Vec::new();
        for dev in [
            "/dev/nvmap",
            "/dev/nvhost-ctrl",
            "/dev/nvhost-ctrl-gpu",
            "/dev/nvhost-as-gpu",
            "/dev/nvhost-gpu",
        ] {
            let (fd, res) = env.open(dev);
            assert_eq!(res, NvResult::Success.as_u32(), "failed to open {dev}");
            assert!(fd > 0);
            fds.push(fd);
        }
        assert_eq!(env.state.lock().expect("lock").open_fd_count(), 5);

        for fd in fds {
            assert_eq!(env.close(fd), NvResult::Success.as_u32());
        }
        assert_eq!(env.state.lock().expect("lock").open_fd_count(), 0);
    }

    #[test]
    fn nvmap_full_lifecycle() {
        let mut env = NvTestEnv::new("nvdrv");
        assert_eq!(env.initialize(), NvResult::Success.as_u32());
        let (fd, res) = env.open("/dev/nvmap");
        assert_eq!(res, NvResult::Success.as_u32());

        // Create handle (orig_size = 0x1234 -> aligned to 0x2000)
        let mut create_in = [0u8; 8];
        put_u32_le(&mut create_in, 0, 0x1234);
        let (res, out) = env.ioctl1(fd, make_ioctl(0x01, 0x01, 8, true, true), &create_in, 8);
        assert_eq!(res, NvResult::Success.as_u32());
        let handle = get_u32_le(&out, 4);
        assert_eq!(handle, 1);

        // GetId
        let mut get_id_in = [0u8; 8];
        put_u32_le(&mut get_id_in, 4, handle);
        let (res, out) = env.ioctl1(fd, make_ioctl(0x01, 0x0E, 8, true, true), &get_id_in, 8);
        assert_eq!(res, NvResult::Success.as_u32());
        assert_eq!(get_u32_le(&out, 0), handle);

        // GetId missing -> AccessDenied; handle 0 -> BadValue
        put_u32_le(&mut get_id_in, 4, 999);
        let (res, _) = env.ioctl1(fd, make_ioctl(0x01, 0x0E, 8, true, true), &get_id_in, 8);
        assert_eq!(res, NvResult::AccessDenied.as_u32());
        put_u32_le(&mut get_id_in, 4, 0);
        let (res, _) = env.ioctl1(fd, make_ioctl(0x01, 0x0E, 8, true, true), &get_id_in, 8);
        assert_eq!(res, NvResult::BadValue.as_u32());

        // Alloc with invalid non-power-of-2 align -> BadValue
        let mut alloc_in = [0u8; 32];
        put_u32_le(&mut alloc_in, 0, handle);
        put_u32_le(&mut alloc_in, 8, 1); // uncached flag
        put_u32_le(&mut alloc_in, 12, 3000);
        alloc_in[16] = 0xFE;
        put_u64_le(&mut alloc_in, 24, 0x8000_0000);
        let (res, _) = env.ioctl1(fd, make_ioctl(0x01, 0x04, 32, true, true), &alloc_in, 32);
        assert_eq!(res, NvResult::BadValue.as_u32());

        // Alloc with align 0x100 -> clamped to 0x1000
        put_u32_le(&mut alloc_in, 12, 0x100);
        let (res, out) = env.ioctl1(fd, make_ioctl(0x01, 0x04, 32, true, true), &alloc_in, 32);
        assert_eq!(res, NvResult::Success.as_u32());
        assert_eq!(get_u32_le(&out, 12), 0x1000);

        // Duplicate alloc -> InsufficientMemory
        let (res, _) = env.ioctl1(fd, make_ioctl(0x01, 0x04, 32, true, true), &alloc_in, 32);
        assert_eq!(res, NvResult::InsufficientMemory.as_u32());

        // Param queries (1..=6 + invalid 7)
        for (param, expected) in [
            (1u32, 0x1234u32),
            (2, 0x1000),
            (3, u32::from_ne_bytes((-22_i32).to_ne_bytes())),
            (4, 0x4000_0000),
            (5, 0xFE),
            (6, 0),
        ] {
            let mut p_in = [0u8; 12];
            put_u32_le(&mut p_in, 0, handle);
            put_u32_le(&mut p_in, 4, param);
            let (res, out) = env.ioctl1(fd, make_ioctl(0x01, 0x09, 12, true, true), &p_in, 12);
            assert_eq!(res, NvResult::Success.as_u32());
            assert_eq!(get_u32_le(&out, 8), expected);
        }
        let mut p_bad = [0u8; 12];
        put_u32_le(&mut p_bad, 0, handle);
        put_u32_le(&mut p_bad, 4, 7);
        let (res, _) = env.ioctl1(fd, make_ioctl(0x01, 0x09, 12, true, true), &p_bad, 12);
        assert_eq!(res, NvResult::BadValue.as_u32());

        // FromId duplicates handle (dups: 1 -> 2)
        let mut from_in = [0u8; 8];
        put_u32_le(&mut from_in, 0, handle);
        let (res, out) = env.ioctl1(fd, make_ioctl(0x01, 0x03, 8, true, true), &from_in, 8);
        assert_eq!(res, NvResult::Success.as_u32());
        assert_eq!(get_u32_le(&out, 4), handle);

        // First Free decrements dups (2 -> 1), handle still live
        let mut free_in = [0u8; 24];
        put_u32_le(&mut free_in, 0, handle);
        let (res, _) = env.ioctl1(fd, make_ioctl(0x01, 0x05, 24, true, true), &free_in, 24);
        assert_eq!(res, NvResult::Success.as_u32());
        assert_eq!(env.state.lock().expect("lock").nvmap().len(), 1);

        // Second Free drops dups to 0, removes handle and writes freed info
        let (res, out) = env.ioctl1(fd, make_ioctl(0x01, 0x05, 24, true, true), &free_in, 24);
        assert_eq!(res, NvResult::Success.as_u32());
        assert_eq!(get_u64_le(&out, 8), 0x8000_0000);
        assert_eq!(get_u32_le(&out, 16), 0x2000);
        assert_eq!(get_u32_le(&out, 20), 1);
        assert!(env.state.lock().expect("lock").nvmap().is_empty());
    }

    #[test]
    fn nvhost_ctrl_config_events_and_wait() {
        let mut env = NvTestEnv::new("nvdrv");
        assert_eq!(env.initialize(), NvResult::Success.as_u32());
        let (fd, res) = env.open("/dev/nvhost-ctrl");
        assert_eq!(res, NvResult::Success.as_u32());

        // NvOsGetConfigU32 -> ConfigVarNotFound
        let cfg_in = [0u8; 387];
        let (res, _) = env.ioctl1(fd, make_ioctl(0x00, 0x1B, 387, true, true), &cfg_in, 387);
        assert_eq!(res, NvResult::ConfigVarNotFound.as_u32());

        // Register / Unregister / UnregisterBatch
        let ev_in = 5u32.to_le_bytes();
        let (res, _) = env.ioctl1(fd, make_ioctl(0x00, 0x1F, 4, true, false), &ev_in, 4);
        assert_eq!(res, NvResult::Success.as_u32());
        let (res, _) = env.ioctl1(fd, make_ioctl(0x00, 0x20, 4, true, false), &ev_in, 4);
        assert_eq!(res, NvResult::Success.as_u32());
        let (res, _) = env.ioctl1(
            fd,
            make_ioctl(0x00, 0x21, 8, true, false),
            &0xFFu64.to_le_bytes(),
            8,
        );
        assert_eq!(res, NvResult::Success.as_u32());

        // EventWait valid syncpoint -> Success; out-of-range -> BadParameter
        let mut wait_in = [0u8; 16];
        put_i32_le(&mut wait_in, 0, 1);
        put_u32_le(&mut wait_in, 4, 0);
        let (res, out) = env.ioctl1(fd, make_ioctl(0x00, 0x1D, 16, true, true), &wait_in, 16);
        assert_eq!(res, NvResult::Success.as_u32());
        assert_eq!(get_u32_le(&out, 12), 0);

        put_i32_le(&mut wait_in, 0, 192);
        let (res, _) = env.ioctl1(fd, make_ioctl(0x00, 0x1E, 16, true, true), &wait_in, 16);
        assert_eq!(res, NvResult::BadParameter.as_u32());

        // QueryEvent valid (< 64) returns signaled KEvent; 64 -> BadParameter
        let (res, handles) = env.query_event(fd, 0);
        assert_eq!(res, NvResult::Success.as_u32());
        assert_eq!(handles.len(), 1);
        let (res, handles) = env.query_event(fd, 64);
        assert_eq!(res, NvResult::BadParameter.as_u32());
        assert_eq!(handles, Vec::<u32>::new());
    }

    #[test]
    fn nvhost_ctrl_gpu_characteristics_tpc_zcull_zbc_time_and_events() {
        let mut env = NvTestEnv::new("nvdrv");
        assert_eq!(env.initialize(), NvResult::Success.as_u32());
        let (fd, res) = env.open("/dev/nvhost-ctrl-gpu");
        assert_eq!(res, NvResult::Success.as_u32());

        // GetCharacteristics Ioctl1 & Ioctl3
        let (res, out1) = env.ioctl1(
            fd,
            make_ioctl(b'G', 0x05, 176, true, true),
            &[0u8; 176],
            176,
        );
        assert_eq!(res, NvResult::Success.as_u32());
        assert_eq!(get_u64_le(&out1, 0), 0xA0);
        assert_eq!(get_u64_le(&out1, 8), 0xDEAD_BEEF);
        assert_eq!(get_u32_le(&out1, 0x10), 0x120); // arch
        assert_eq!(get_u32_le(&out1, 0x10 + 0x5C), 0xB197); // threed_class
        assert_eq!(get_u64_le(&out1, 0x10 + 0x90), 0x62_3032_6D67); // gm20b

        let (res, out3, inl3) = env.ioctl3(
            fd,
            make_ioctl(b'G', 0x05, 176, true, true),
            &[0u8; 176],
            176,
            160,
        );
        assert_eq!(res, NvResult::Success.as_u32());
        assert_eq!(&out3[0x10..0xB0], inl3.as_slice());

        // GetTPCMasks Ioctl1 & Ioctl3
        let mut tpc_in = [0u8; 24];
        put_u32_le(&mut tpc_in, 0, 4);
        let (res, out1) = env.ioctl1(fd, make_ioctl(b'G', 0x06, 24, true, true), &tpc_in, 24);
        assert_eq!(res, NvResult::Success.as_u32());
        assert_eq!(get_u32_le(&out1, 16), 3);

        let (res, out3, inl3) =
            env.ioctl3(fd, make_ioctl(b'G', 0x06, 24, true, true), &tpc_in, 24, 4);
        assert_eq!(res, NvResult::Success.as_u32());
        assert_eq!(get_u32_le(&out3, 16), 3);
        assert_eq!(get_u32_le(&inl3, 0), 3);

        // ZCullGetCtxSize & ZCullGetInfo
        let (res, out) = env.ioctl1(fd, make_ioctl(b'G', 0x01, 4, false, true), &[], 4);
        assert_eq!(res, NvResult::Success.as_u32());
        assert_eq!(get_u32_le(&out, 0), 1);

        let (res, out) = env.ioctl1(fd, make_ioctl(b'G', 0x02, 40, false, true), &[], 40);
        assert_eq!(res, NvResult::Success.as_u32());
        assert_eq!(get_u32_le(&out, 8), 0x400);
        assert_eq!(get_u32_le(&out, 36), 0x10);

        // ZBCSetTable & ZBCQueryTable (color dedup + depth + invalid)
        let mut zbc_set = [0u8; 44];
        put_u32_le(&mut zbc_set, 0, 0x3F80_0000);
        put_u32_le(&mut zbc_set, 36, 0x28);
        put_u32_le(&mut zbc_set, 40, 1); // color
        assert_eq!(
            env.ioctl1(fd, make_ioctl(b'G', 0x03, 44, true, false), &zbc_set, 44)
                .0,
            NvResult::Success.as_u32()
        );
        assert_eq!(
            env.ioctl1(fd, make_ioctl(b'G', 0x03, 44, true, false), &zbc_set, 44)
                .0,
            NvResult::Success.as_u32()
        );
        let mut zbc_q = [0u8; 52];
        put_u32_le(&mut zbc_q, 44, 1);
        put_u32_le(&mut zbc_q, 48, 0);
        let (res, out) = env.ioctl1(fd, make_ioctl(b'G', 0x04, 52, true, true), &zbc_q, 52);
        assert_eq!(res, NvResult::Success.as_u32());
        assert_eq!(get_u32_le(&out, 0), 0x3F80_0000);
        assert_eq!(get_u32_le(&out, 36), 2); // deduplicated ref_cnt
        assert_eq!(get_u32_le(&out, 48), 1); // table len

        put_u32_le(&mut zbc_set, 40, 0);
        assert_eq!(
            env.ioctl1(fd, make_ioctl(b'G', 0x03, 44, true, false), &zbc_set, 44)
                .0,
            NvResult::BadParameter.as_u32()
        );

        // GetActiveSlotMask, PmuGetGpuLoad, FlushL2
        let (res, out) = env.ioctl1(fd, make_ioctl(b'G', 0x14, 8, false, true), &[], 8);
        assert_eq!(res, NvResult::Success.as_u32());
        assert_eq!((get_u32_le(&out, 0), get_u32_le(&out, 4)), (7, 1));
        let (res, out) = env.ioctl1(fd, make_ioctl(b'G', 0x15, 4, false, true), &[], 4);
        assert_eq!(res, NvResult::Success.as_u32());
        assert_eq!(get_u32_le(&out, 0), 100);
        assert_eq!(
            env.ioctl1(fd, make_ioctl(b'G', 0x07, 8, true, false), &[1u8; 8], 8)
                .0,
            NvResult::Success.as_u32()
        );

        // GetGpuTime determinism from system_tick
        let _ = env.kernel.advance_ticks(19_200_000);
        let (res, out) = env.ioctl1(fd, make_ioctl(b'G', 0x1C, 16, false, true), &[], 16);
        assert_eq!(res, NvResult::Success.as_u32());
        assert_eq!(get_u64_le(&out, 0), 614_400_000);

        // QueryEvent 1 & 2 succeed; 3 fails
        assert_eq!(env.query_event(fd, 1).0, NvResult::Success.as_u32());
        assert_eq!(env.query_event(fd, 2).0, NvResult::Success.as_u32());
        assert_eq!(env.query_event(fd, 3).0, NvResult::BadParameter.as_u32());
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "end-to-end AS lifecycle test covering AllocAsEx, BindChannel, GetVARegions, MapBufferEx, Remap, and FreeSpace"
    )]
    fn nvhost_as_gpu_alloc_map_unmap_free_remap_and_bind() {
        let mut env = NvTestEnv::new("nvdrv");
        assert_eq!(env.initialize(), NvResult::Success.as_u32());
        let (nvmap_fd, _) = env.open("/dev/nvmap");
        let (as_fd, _) = env.open("/dev/nvhost-as-gpu");
        let (gpu_fd, _) = env.open("/dev/nvhost-gpu");

        // Create + alloc nvmap handle (0x20000 bytes, 0x20000 align)
        let mut c_in = [0u8; 8];
        put_u32_le(&mut c_in, 0, 0x2_0000);
        let (_, c_out) = env.ioctl1(nvmap_fd, make_ioctl(0x01, 0x01, 8, true, true), &c_in, 8);
        let h_big = get_u32_le(&c_out, 4);
        let mut a_in = [0u8; 32];
        put_u32_le(&mut a_in, 0, h_big);
        put_u32_le(&mut a_in, 12, 0x2_0000);
        put_u64_le(&mut a_in, 24, 0x9000_0000);
        assert_eq!(
            env.ioctl1(nvmap_fd, make_ioctl(0x01, 0x04, 32, true, true), &a_in, 32)
                .0,
            NvResult::Success.as_u32()
        );

        // AllocAsEx (default big_page_size = 0x20000)
        let as_ex_in = [0u8; 40];
        assert_eq!(
            env.ioctl1(as_fd, make_ioctl(b'A', 0x09, 40, true, true), &as_ex_in, 40)
                .0,
            NvResult::Success.as_u32()
        );
        // Duplicate AllocAsEx -> InvalidState
        assert_eq!(
            env.ioctl1(as_fd, make_ioctl(b'A', 0x09, 40, true, true), &as_ex_in, 40)
                .0,
            NvResult::InvalidState.as_u32()
        );

        // BindChannel
        assert_eq!(
            env.ioctl1(
                as_fd,
                make_ioctl(b'A', 0x01, 4, true, false),
                &gpu_fd.to_le_bytes(),
                4
            )
            .0,
            NvResult::Success.as_u32()
        );
        assert_eq!(
            env.ioctl1(
                as_fd,
                make_ioctl(b'A', 0x01, 4, true, false),
                &nvmap_fd.to_le_bytes(),
                4
            )
            .0,
            NvResult::BadParameter.as_u32()
        );

        // GetVARegions Ioctl1 & Ioctl3
        let (res, out1) = env.ioctl1(
            as_fd,
            make_ioctl(b'A', 0x08, 64, true, true),
            &[0u8; 64],
            64,
        );
        assert_eq!(res, NvResult::Success.as_u32());
        assert_eq!(get_u32_le(&out1, 8), 48);
        assert_eq!(get_u32_le(&out1, 24), 0x1000);
        assert_eq!(get_u32_le(&out1, 48), 0x2_0000);

        let (res, out3, inl3) = env.ioctl3(
            as_fd,
            make_ioctl(b'A', 0x08, 64, true, true),
            &[0u8; 64],
            64,
            48,
        );
        assert_eq!(res, NvResult::Success.as_u32());
        assert_eq!(&out3[16..64], inl3.as_slice());

        // Auto MapBufferEx + UnmapBuffer
        let mut map_in = [0u8; 40];
        put_u32_le(&mut map_in, 8, h_big);
        let (res, out) = env.ioctl1(as_fd, make_ioctl(b'A', 0x06, 40, true, true), &map_in, 40);
        assert_eq!(res, NvResult::Success.as_u32());
        let auto_va = get_i64_le(&out, 32);
        assert!(auto_va >= (1i64 << 34));

        assert_eq!(
            env.ioctl1(
                as_fd,
                make_ioctl(b'A', 0x05, 8, true, true),
                &auto_va.to_le_bytes(),
                8
            )
            .0,
            NvResult::Success.as_u32()
        );

        // AllocateSpace (sparse big pages) + MapBufferEx (Fixed) + Remap + FreeSpace
        let mut sp_in = [0u8; 24];
        put_u32_le(&mut sp_in, 0, 4); // 4 big pages
        put_u32_le(&mut sp_in, 4, 0x2_0000);
        put_u32_le(&mut sp_in, 8, MAPPING_FLAG_SPARSE);
        let (res, sp_out) = env.ioctl1(as_fd, make_ioctl(b'A', 0x02, 24, true, true), &sp_in, 24);
        assert_eq!(res, NvResult::Success.as_u32());
        let reserved_va = get_u64_le(&sp_out, 16);

        let mut fixed_map = [0u8; 40];
        put_u32_le(&mut fixed_map, 0, MAPPING_FLAG_FIXED);
        put_u32_le(&mut fixed_map, 8, h_big);
        put_i64_le(&mut fixed_map, 32, i64::try_from(reserved_va).expect("i64"));
        assert_eq!(
            env.ioctl1(
                as_fd,
                make_ioctl(b'A', 0x06, 40, true, true),
                &fixed_map,
                40
            )
            .0,
            NvResult::Success.as_u32()
        );

        // Remap (0x14) into unmapped page 1 of sparse big-page reservation
        // (_IOWR preserves input bytes in output; page 0 is owned by MapBufferEx -> InvalidState).
        let mut remap_entry = [0u8; 20];
        put_u32_le(&mut remap_entry, 4, h_big);
        put_u32_le(&mut remap_entry, 12, ((reserved_va >> 17) as u32) + 1);
        put_u32_le(&mut remap_entry, 16, 1);
        let (remap_res, remap_out) = env.ioctl1(
            as_fd,
            make_ioctl(b'A', 0x14, 20, true, true),
            &remap_entry,
            20,
        );
        assert_eq!(remap_res, NvResult::Success.as_u32());
        assert_eq!(remap_out.as_slice(), &remap_entry);

        // Oversized B output descriptor fails closed with KERNEL_OUT_OF_MEMORY (no OOM panic).
        let huge_b = BufferDescriptorABW {
            size: u64::try_from(MAX_BUFFER_COPY_BYTES_PER_DESC).expect("cap") + 1,
            address: BUF_B0_VA,
            flags: 0,
        };
        let mut raw_in = [0u8; 8];
        put_u32_le(&mut raw_in, 0, as_fd.cast_unsigned());
        put_u32_le(&mut raw_in, 4, make_ioctl(b'A', 0x08, 64, true, true));
        for cmd_id in [1_u32, 11, 12] {
            let req = build_cmif_req(false, &[], &[], &[], &[huge_b], &[], cmd_id, &raw_in);
            let resp = send_cmif(
                &mut env.router,
                &mut env.kernel,
                env.caller,
                env.session,
                &mut env.mem,
                &req,
            );
            assert_eq!(resp.result, ResultCode::KERNEL_OUT_OF_MEMORY);
        }

        // GetSyncpointShimInfo -> NotSupported
        assert_eq!(
            env.ioctl1(
                as_fd,
                make_ioctl(b'A', 0x0B, 16, true, true),
                &[0u8; 16],
                16
            )
            .0,
            NvResult::NotSupported.as_u32()
        );

        // FreeSpace
        let mut free_sp = [0u8; 16];
        put_u64_le(&mut free_sp, 0, reserved_va);
        put_u32_le(&mut free_sp, 8, 4);
        put_u32_le(&mut free_sp, 12, 0x2_0000);
        assert_eq!(
            env.ioctl1(as_fd, make_ioctl(b'A', 0x03, 16, true, true), &free_sp, 16)
                .0,
            NvResult::Success.as_u32()
        );
    }

    #[test]
    fn nvhost_gpu_gpfifo_obj_ctx_submit_client_data_and_is_out_gating() {
        let mut env = NvTestEnv::new("nvdrv");
        assert_eq!(env.initialize(), NvResult::Success.as_u32());
        let (fd, _) = env.open("/dev/nvhost-gpu");

        // AllocGpfifoEx2
        let (res, out) = env.ioctl1(fd, make_ioctl(b'H', 0x1A, 32, true, true), &[0u8; 32], 32);
        assert_eq!(res, NvResult::Success.as_u32());
        let syncpt_id = get_i32_le(&out, 12);
        assert!(syncpt_id > 0);
        assert_eq!(get_u32_le(&out, 16), 0);

        // Duplicate AllocGpfifoEx -> AlreadyAllocated
        assert_eq!(
            env.ioctl1(fd, make_ioctl(b'H', 0x18, 32, true, true), &[0u8; 32], 32)
                .0,
            NvResult::AlreadyAllocated.as_u32()
        );

        // AllocObjCtx (Maxwell 3D = 0xB197) + duplicate + invalid
        let mut obj_in = [0u8; 16];
        put_u32_le(&mut obj_in, 0, 0xB197);
        let (res, out) = env.ioctl1(fd, make_ioctl(b'H', 0x09, 16, true, true), &obj_in, 16);
        assert_eq!(res, NvResult::Success.as_u32());
        assert_eq!(get_u64_le(&out, 8), 1);
        assert_eq!(
            env.ioctl1(fd, make_ioctl(b'H', 0x09, 16, true, true), &obj_in, 16)
                .0,
            NvResult::AlreadyAllocated.as_u32()
        );
        put_u32_le(&mut obj_in, 0, 0x1234);
        assert_eq!(
            env.ioctl1(fd, make_ioctl(b'H', 0x09, 16, true, true), &obj_in, 16)
                .0,
            NvResult::BadParameter.as_u32()
        );

        // SubmitGpfifo via Ioctl1 (kickoff 0x1B) and Ioctl2 (inline 0x1B):
        // Empty (num_entries == 0) fence increment succeeds; non-empty pushbuffers fail closed.
        let mut sub_empty = [0u8; 24];
        put_u32_le(&mut sub_empty, 8, 0);
        put_u32_le(&mut sub_empty, 12, SUBMIT_FLAG_FENCE_INCREMENT);
        let (res, out) = env.ioctl1(fd, make_ioctl(b'H', 0x1B, 24, true, true), &sub_empty, 24);
        assert_eq!(res, NvResult::Success.as_u32());
        assert_eq!(get_i32_le(&out, 16), syncpt_id);
        assert_eq!(get_u32_le(&out, 20), 2);

        let mut sub_non_empty = [0u8; 24];
        put_u32_le(&mut sub_non_empty, 8, 1);
        put_u32_le(&mut sub_non_empty, 12, SUBMIT_FLAG_FENCE_INCREMENT);
        let inline_entries = 0xDEAD_BEEF_CAFE_BABE_u64.to_le_bytes();
        let (res, _) = env.ioctl2(
            fd,
            make_ioctl(b'H', 0x1B, 24, true, true),
            &sub_non_empty,
            &inline_entries,
            24,
        );
        assert_eq!(res, NvResult::NotImplemented.as_u32());
        // Syncpoint must remain at 2 after rejected non-empty submit.
        let sp = u32::try_from(syncpt_id).expect("positive syncpt");
        let min_val = env
            .state
            .lock()
            .expect("lock")
            .syncpoints()
            .slot(sp)
            .expect("slot")
            .min_val;
        assert_eq!(min_val, 2);

        // SetClientData & GetClientData
        let data = 0x1122_3344_5566_7788_u64.to_le_bytes();
        assert_eq!(
            env.ioctl1(fd, make_ioctl(b'G', 0x14, 8, true, false), &data, 8)
                .0,
            NvResult::Success.as_u32()
        );
        let (res, out) = env.ioctl1(fd, make_ioctl(b'G', 0x15, 8, false, true), &[], 8);
        assert_eq!(res, NvResult::Success.as_u32());
        assert_eq!(get_u64_le(&out, 0), 0x1122_3344_5566_7788);

        // Verify is_out == false does NOT overwrite guest output buffer!
        let (res, untouched) = env.ioctl1(fd, make_ioctl(b'G', 0x15, 8, false, false), &[], 8);
        assert_eq!(res, NvResult::Success.as_u32());
        assert_eq!(untouched, vec![0xAA; 8]);

        // SetChannelPriority & ChannelSetTimeslice
        assert_eq!(
            env.ioctl1(
                fd,
                make_ioctl(b'H', 0x0D, 4, true, false),
                &0x64u32.to_le_bytes(),
                4
            )
            .0,
            NvResult::Success.as_u32()
        );
        assert_eq!(
            env.ioctl1(
                fd,
                make_ioctl(b'H', 0x0D, 4, true, false),
                &0x99u32.to_le_bytes(),
                4
            )
            .0,
            NvResult::BadParameter.as_u32()
        );
        assert_eq!(
            env.ioctl1(
                fd,
                make_ioctl(b'H', 0x1D, 4, true, false),
                &2000u32.to_le_bytes(),
                4
            )
            .0,
            NvResult::Success.as_u32()
        );
    }

    #[test]
    fn autoselect_x_and_c_buffers_and_on_close_cleanup_zero_leaks() {
        let mut env = NvTestEnv::new("nvdrv:a");
        assert_eq!(env.initialize(), NvResult::Success.as_u32());

        // Open /dev/nvhost-ctrl-gpu using X buffer instead of A buffer
        let path = b"/dev/nvhost-ctrl-gpu\0";
        env.mem.write_raw(BUF_X0_VA, path);
        let x0 = BufferDescriptorX {
            address: BUF_X0_VA,
            size: path.len() as u16,
            counter: 0,
        };
        let req = build_cmif_req(false, &[], &[x0], &[], &[], &[], 0, &[]);
        let resp = send_cmif(
            &mut env.router,
            &mut env.kernel,
            env.caller,
            env.session,
            &mut env.mem,
            &req,
        );
        let ctrl_gpu_fd = i32::from_le_bytes(resp.raw_out[0..4].try_into().expect("fd"));
        assert!(ctrl_gpu_fd > 0);

        // Call ZCullGetCtxSize using C output buffer instead of B buffer
        env.mem.write_raw(BUF_C0_VA, &[0u8; 4]);
        let c0 = BufferDescriptorC {
            address: BUF_C0_VA,
            size: 4,
        };
        let mut raw_in = Vec::with_capacity(8);
        raw_in.extend_from_slice(&ctrl_gpu_fd.to_le_bytes());
        raw_in.extend_from_slice(&make_ioctl(b'G', 0x01, 4, false, true).to_le_bytes());
        let req = build_cmif_req(false, &[], &[], &[], &[], &[c0], 1, &raw_in);
        let resp = send_cmif(
            &mut env.router,
            &mut env.kernel,
            env.caller,
            env.session,
            &mut env.mem,
            &req,
        );
        assert_eq!(
            u32::from_le_bytes(resp.raw_out[0..4].try_into().expect("res")),
            NvResult::Success.as_u32()
        );
        assert_eq!(get_u32_le(&env.mem.read_raw(BUF_C0_VA, 4), 0), 1);

        // Open /dev/nvhost-gpu and query events (creating owned KEvents + channel syncpoint)
        let (gpu_fd, _) = env.open("/dev/nvhost-gpu");
        let (res, h1) = env.query_event(ctrl_gpu_fd, 1);
        assert_eq!(res, NvResult::Success.as_u32());
        let (res, h2) = env.query_event(gpu_fd, 1);
        assert_eq!(res, NvResult::Success.as_u32());
        assert_eq!(
            env.state
                .lock()
                .expect("lock")
                .syncpoints()
                .allocated_count(),
            1
        );

        // Close guest copies of events, then close session -> on_close releases all service refs & fds
        for h in h1.into_iter().chain(h2) {
            let _ = env.kernel.dispatch_svc(
                env.caller,
                crate::svc::SvcRequest::CloseHandle { handle: h },
                None,
            );
        }
        let baseline_objects = env.kernel.objects().len();
        env.router.reclaim_session(&mut env.kernel, env.session);
        assert_eq!(env.state.lock().expect("lock").open_fd_count(), 0);
        assert_eq!(
            env.state
                .lock()
                .expect("lock")
                .syncpoints()
                .allocated_count(),
            0
        );
        // Both owned KEvents must be fully reclaimed (objects count decreased by 2)
        assert_eq!(env.kernel.objects().len(), baseline_objects - 2);
        let _ = BUF_X1_VA;
    }

    fn make_direct_req<'a>(
        cmd_id: u32,
        raw_in: &'a [u8],
        b_lens: &'a [usize],
        c_lens: &'a [usize],
        copy_handles: &'a [crate::handle_table::ResolvedHandle],
    ) -> IpcRequest<'a> {
        IpcRequest {
            is_tipc: false,
            cmd_id,
            caller_pid: None,
            raw_in,
            buffers_x: &[],
            buffers_a: &[],
            buffer_b_lens: b_lens,
            buffer_c_lens: c_lens,
            copy_handles,
            move_handles: &[],
            domain_in_objects: &[],
        }
    }

    #[test]
    fn constants_ioctl_decode_and_wire_helpers() {
        assert_eq!(INVALID_NVDRV_FD, -1);
        assert_eq!(MAPPING_FLAG_FIXED, 1);
        assert_eq!(MAPPING_FLAG_SPARSE, 2);
        assert_eq!(MAPPING_FLAG_REMAP, 0x100);
        assert_eq!(SUBMIT_FLAG_FENCE_WAIT, 1);
        assert_eq!(SUBMIT_FLAG_FENCE_INCREMENT, 2);
        assert_eq!(SUBMIT_FLAG_INCREMENT_VALUE, 0x100);
        assert_eq!(GET_VA_REGIONS_SIZE, 64);

        let d_out = Ioctl::decode(make_ioctl(b'G', 0x01, 4, false, true));
        assert!(!d_out.is_in);
        assert!(d_out.is_out);
        let d_in = Ioctl::decode(make_ioctl(b'H', 0x03, 0x3FFF, true, false));
        assert!(d_in.is_in);
        assert!(!d_in.is_out);
        assert_eq!(d_in.length, 0x3FFF);
        let d_none = Ioctl::decode(make_ioctl(0, 0, 0, false, false));
        assert!(!d_none.is_in);
        assert!(!d_none.is_out);

        assert_eq!(align_up_u64(1, 0), None);
        assert_eq!(align_up_u64(1, 3), None);
        assert_eq!(align_up_u64(0, 0x1000), Some(0));
        assert_eq!(align_up_u64(1, 0x1000), Some(0x1000));

        // auto_out_cap / push_auto_out: b_len == 0 falls back to c_len > 0; both 0 pushes nothing.
        let req_fallback = make_direct_req(1, &[], &[0], &[16], &[]);
        assert_eq!(req_fallback.auto_out_cap(0), 16);
        let mut resp = IpcResponse::ok();
        resp.push_auto_out(&req_fallback, 0, vec![1, 2, 3, 4]);
        assert_eq!(resp.out_buffers_b, Vec::new());
        assert_eq!(resp.out_buffers_c.len(), 1);

        let req_zero = make_direct_req(1, &[], &[], &[0], &[]);
        assert_eq!(req_zero.auto_out_cap(0), 0);
        let mut resp_zero = IpcResponse::ok();
        resp_zero.push_auto_out(&req_zero, 0, Vec::new());
        assert_eq!(resp_zero.out_buffers_b, Vec::new());
        assert_eq!(resp_zero.out_buffers_c, Vec::new());
    }

    #[test]
    fn nvmap_table_len_empty_pin_unpin_and_free_flags_mask() {
        let mut table = NvMapTable::new();
        assert_eq!(table.len(), 0);
        assert!(table.is_empty());

        let h1 = table.create_handle(0x1000).expect("h1");
        let h2 = table.create_handle(0x2000).expect("h2");
        assert_eq!(table.len(), 2);
        assert!(!table.is_empty());

        table.handles.get_mut(&h1).expect("h1").guest_va = 0x8000_0000;
        assert_eq!(table.pin(999), None);
        assert_eq!(table.pin(h1), Some(0x8000_0000));
        assert_eq!(table.get(h1).expect("h1").pins, 1);
        assert_eq!(table.pin(h1), Some(0x8000_0000));
        assert_eq!(table.get(h1).expect("h1").pins, 2);
        table.unpin(h1);
        assert_eq!(table.get(h1).expect("h1").pins, 1);
        table.unpin(h1);
        assert_eq!(table.get(h1).expect("h1").pins, 0);
        table.unpin(999);
        assert_eq!(table.get(h2).expect("h2").pins, 0);

        // nvmap_ioc_free masks flags with & 1 (flags = 2 must report out_flags = 0).
        let mut env = NvTestEnv::new("nvdrv");
        assert_eq!(env.initialize(), NvResult::Success.as_u32());
        let (fd, _) = env.open("/dev/nvmap");
        let mut c_in = [0u8; 8];
        put_u32_le(&mut c_in, 0, 0x1000);
        let (_, c_out) = env.ioctl1(fd, make_ioctl(0x01, 0x01, 8, true, true), &c_in, 8);
        let handle = get_u32_le(&c_out, 4);
        let mut a_in = [0u8; 32];
        put_u32_le(&mut a_in, 0, handle);
        put_u32_le(&mut a_in, 8, 2);
        put_u32_le(&mut a_in, 12, 0x1000);
        assert_eq!(
            env.ioctl1(fd, make_ioctl(0x01, 0x04, 32, true, true), &a_in, 32)
                .0,
            NvResult::Success.as_u32()
        );
        let mut f_in = [0u8; 24];
        put_u32_le(&mut f_in, 0, handle);
        let (res, f_out) = env.ioctl1(fd, make_ioctl(0x01, 0x05, 24, true, true), &f_in, 24);
        assert_eq!(res, NvResult::Success.as_u32());
        assert_eq!(get_u32_le(&f_out, 20), 0);
    }

    #[test]
    fn gpu_va_allocator_fixed_and_free_coalescing() {
        let mut alloc = GpuVaAllocator::new(10, 30);
        assert!(!alloc.allocate_fixed(10, 0));
        assert!(!alloc.allocate_fixed(5, 2));
        assert!(!alloc.allocate_fixed(29, 2));
        assert!(!alloc.allocate_fixed(u32::MAX, 2));

        // Middle split (true, true): [10, 30) -> [10, 14), [16, 30)
        assert!(alloc.allocate_fixed(14, 2));
        assert!(!alloc.allocate_fixed(14, 2));
        assert!(!alloc.allocate_fixed(13, 2));
        assert!(!alloc.allocate_fixed(15, 2));

        // Prefix shrink (false, true): [10, 14) -> [12, 14)
        assert!(alloc.allocate_fixed(10, 2));
        assert!(!alloc.allocate_fixed(10, 2));

        // Suffix shrink (true, false): [16, 30) -> [16, 28)
        assert!(alloc.allocate_fixed(28, 2));
        assert!(!alloc.allocate_fixed(28, 2));

        // Exact match (false, false): [12, 14) removed
        assert!(alloc.allocate_fixed(12, 2));
        assert!(!alloc.allocate_fixed(12, 2));
        assert_eq!(alloc.free_ranges, vec![(16, 28)]);

        // Free 0 pages / overflow / OOB / double-free return false without mutating free_ranges.
        assert!(!alloc.free(12, 0));
        assert!(!alloc.free(u32::MAX, 2));
        assert!(!alloc.free(9, 2));
        assert!(!alloc.free(29, 2));
        assert!(!alloc.free(16, 2)); // already free (double-free)
        assert!(!alloc.free(15, 2)); // partially overlaps [16, 28)
        assert_eq!(alloc.free_ranges, vec![(16, 28)]);

        // Free non-adjacent then bridge coalesces strictly adjacent ranges on both sides.
        assert!(alloc.free(12, 2));
        assert_eq!(alloc.free_ranges, vec![(12, 14), (16, 28)]);
        assert!(alloc.free(14, 2));
        assert_eq!(alloc.free_ranges, vec![(12, 28)]);
        assert_eq!(alloc.allocate(16), Some(12));
        assert_eq!(alloc.free_ranges, Vec::new());

        // Out-of-order frees sort; overlapping free is rejected without mutating free_ranges.
        assert!(alloc.free(20, 2));
        assert!(alloc.free(10, 2));
        assert!(alloc.free(14, 2));
        assert_eq!(alloc.free_ranges, vec![(10, 12), (14, 16), (20, 22)]);
        assert!(!alloc.free(14, 4));
        assert_eq!(alloc.free_ranges, vec![(10, 12), (14, 16), (20, 22)]);
        assert!(alloc.free(16, 2));
        assert_eq!(alloc.free_ranges, vec![(10, 12), (14, 18), (20, 22)]);
        // Exact upper-limit boundary (`req_end == limit_page`) must succeed.
        assert!(alloc.free(28, 2));
        assert_eq!(
            alloc.free_ranges,
            vec![(10, 12), (14, 18), (20, 22), (28, 30)]
        );
    }

    #[test]
    fn nvhost_ctrl_event_signal_and_mask_bit_mutations() {
        let mut env = NvTestEnv::new("nvdrv");
        assert_eq!(env.initialize(), NvResult::Success.as_u32());
        let (fd, _) = env.open("/dev/nvhost-ctrl");

        // 0x1C EventSignal: low 16 bits masked, valid < 64
        for (raw_slot, expected) in [
            (0x0001_0005u32, NvResult::Success),
            (0, NvResult::Success),
            (63, NvResult::Success),
            (64, NvResult::BadParameter),
            (65, NvResult::BadParameter),
        ] {
            let (res, _) = env.ioctl1(
                fd,
                make_ioctl(0x00, 0x1C, 4, true, false),
                &raw_slot.to_le_bytes(),
                4,
            );
            assert_eq!(res, expected.as_u32());
        }

        // 0x1F Register & 0x20 Unregister boundary == 64 -> BadParameter
        assert_eq!(
            env.ioctl1(
                fd,
                make_ioctl(0x00, 0x1F, 4, true, false),
                &64u32.to_le_bytes(),
                4
            )
            .0,
            NvResult::BadParameter.as_u32()
        );
        assert_eq!(
            env.ioctl1(
                fd,
                make_ioctl(0x00, 0x20, 4, true, false),
                &64u32.to_le_bytes(),
                4
            )
            .0,
            NvResult::BadParameter.as_u32()
        );

        // Verify events_mask bit manipulations across 0x1F, 0x20, 0x21
        let read_mask = |state: &Arc<Mutex<NvDrvState>>| -> u64 {
            match state.lock().expect("lock").open_fds.get(&fd) {
                Some(OpenDevice::HostCtrl(ctrl)) => ctrl.events_mask,
                _ => 0,
            }
        };
        assert_eq!(
            env.ioctl1(
                fd,
                make_ioctl(0x00, 0x1F, 4, true, false),
                &5u32.to_le_bytes(),
                4
            )
            .0,
            NvResult::Success.as_u32()
        );
        assert_eq!(
            env.ioctl1(
                fd,
                make_ioctl(0x00, 0x1F, 4, true, false),
                &7u32.to_le_bytes(),
                4
            )
            .0,
            NvResult::Success.as_u32()
        );
        assert_eq!(read_mask(&env.state), (1u64 << 5) | (1u64 << 7));

        assert_eq!(
            env.ioctl1(
                fd,
                make_ioctl(0x00, 0x20, 4, true, false),
                &5u32.to_le_bytes(),
                4
            )
            .0,
            NvResult::Success.as_u32()
        );
        assert_eq!(read_mask(&env.state), 1u64 << 7);

        for ev in [1u32, 2, 3] {
            assert_eq!(
                env.ioctl1(
                    fd,
                    make_ioctl(0x00, 0x1F, 4, true, false),
                    &ev.to_le_bytes(),
                    4
                )
                .0,
                NvResult::Success.as_u32()
            );
        }
        assert_eq!(
            env.ioctl1(
                fd,
                make_ioctl(0x00, 0x21, 8, true, false),
                &(1u64 << 2).to_le_bytes(),
                8
            )
            .0,
            NvResult::Success.as_u32()
        );
        assert_eq!(
            read_mask(&env.state),
            (1u64 << 7) | (1u64 << 1) | (1u64 << 3)
        );
    }

    #[test]
    fn zbc_color_dedup_fields_and_depth_set_query() {
        let mut env = NvTestEnv::new("nvdrv");
        assert_eq!(env.initialize(), NvResult::Success.as_u32());
        let (fd, _) = env.open("/dev/nvhost-ctrl-gpu");

        let mut set_color = |fmt: u32, ds0: u32, l2_0: u32| {
            let mut buf = [0u8; 44];
            put_u32_le(&mut buf, 0, ds0);
            put_u32_le(&mut buf, 16, l2_0);
            put_u32_le(&mut buf, 36, fmt);
            put_u32_le(&mut buf, 40, 1);
            assert_eq!(
                env.ioctl1(fd, make_ioctl(b'G', 0x03, 44, true, false), &buf, 44)
                    .0,
                NvResult::Success.as_u32()
            );
        };
        set_color(1, 10, 20);
        set_color(1, 99, 20); // diff ds -> new
        set_color(1, 10, 99); // diff l2 -> new
        set_color(2, 10, 20); // diff format -> new
        assert_eq!(env.state.lock().expect("lock").zbc().colors.len(), 4);

        let zbc_state = Arc::clone(&env.state);
        let mut set_depth = |fmt: u32, depth: u32| {
            let mut buf = [0u8; 44];
            put_u32_le(&mut buf, 32, depth);
            put_u32_le(&mut buf, 36, fmt);
            put_u32_le(&mut buf, 40, 2);
            assert_eq!(
                env.ioctl1(fd, make_ioctl(b'G', 0x03, 44, true, false), &buf, 44)
                    .0,
                NvResult::Success.as_u32()
            );
        };
        set_depth(1, 0x3F80_0000);
        set_depth(1, 0x3F80_0000); // dedup
        assert_eq!(zbc_state.lock().expect("lock").zbc().depths.len(), 1);
        set_depth(1, 0); // diff depth
        assert_eq!(zbc_state.lock().expect("lock").zbc().depths.len(), 2);
        set_depth(2, 0x3F80_0000); // diff format
        assert_eq!(zbc_state.lock().expect("lock").zbc().depths.len(), 3);

        let mut q = [0xFFu8; 52];
        put_u32_le(&mut q, 44, 2);
        put_u32_le(&mut q, 48, 0);
        let (res, out) = env.ioctl1(fd, make_ioctl(b'G', 0x04, 52, true, true), &q, 52);
        assert_eq!(res, NvResult::Success.as_u32());
        assert_eq!(&out[0..32], &[0u8; 32]);
        assert_eq!(get_u32_le(&out, 32), 0x3F80_0000);
        assert_eq!(get_u32_le(&out, 36), 2);
        assert_eq!(get_u32_le(&out, 40), 1);
        assert_eq!(get_u32_le(&out, 48), 3);

        put_u32_le(&mut q, 48, 99);
        assert_eq!(
            env.ioctl1(fd, make_ioctl(b'G', 0x04, 52, true, true), &q, 52)
                .0,
            NvResult::BadParameter.as_u32()
        );
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "covers AllocAsEx, BindChannel, AllocateSpace, FreeSpace, MapBufferEx, UnmapBuffer, and Remap edge branches"
    )]
    fn as_gpu_edge_cases_alloc_bind_space_map_unmap_remap() {
        let mut env = NvTestEnv::new("nvdrv");
        assert_eq!(env.initialize(), NvResult::Success.as_u32());
        let (nvmap_fd, _) = env.open("/dev/nvmap");
        let (as_fd1, _) = env.open("/dev/nvhost-as-gpu");
        let (as_fd2, _) = env.open("/dev/nvhost-as-gpu");
        let (as_fd3, _) = env.open("/dev/nvhost-as-gpu");
        let (gpu_fd, _) = env.open("/dev/nvhost-gpu");

        // Uninitialized AS checks: AllocateSpace (pages=1) and MapBufferEx(REMAP) -> BadValue
        let mut sp_uninit = [0u8; 24];
        put_u32_le(&mut sp_uninit, 0, 1);
        put_u32_le(&mut sp_uninit, 4, 0x1000);
        assert_eq!(
            env.ioctl1(
                as_fd1,
                make_ioctl(b'A', 0x02, 24, true, true),
                &sp_uninit,
                24
            )
            .0,
            NvResult::BadValue.as_u32()
        );
        let mut remap_flag_map = [0u8; 40];
        put_u32_le(&mut remap_flag_map, 0, MAPPING_FLAG_REMAP);
        assert_eq!(
            env.ioctl1(
                as_fd1,
                make_ioctl(b'A', 0x06, 40, true, true),
                &remap_flag_map,
                40
            )
            .0,
            NvResult::BadValue.as_u32()
        );

        // AllocAsEx validation: non-pow2 (0x30000), unsupported pow2 (0x40000), bad VA ordering
        for (bps, start, split, end, expected) in [
            (0x3_0000u32, 0u64, 0u64, 0u64, NvResult::BadValue),
            (0x4_0000, 0, 0, 0, NvResult::BadValue),
            (
                0x1_0000,
                0x3000_0000,
                0x2000_0000,
                0x4000_0000,
                NvResult::BadValue,
            ),
            (
                0x1_0000,
                0x1000_0000,
                0x5000_0000,
                0x4000_0000,
                NvResult::BadValue,
            ),
            (
                0x1_0000,
                0x1000_0000,
                0x1000_0000,
                0x1000_0000,
                NvResult::Success,
            ),
        ] {
            let mut ex = [0u8; 40];
            put_u32_le(&mut ex, 8, bps);
            put_u64_le(&mut ex, 16, start);
            put_u64_le(&mut ex, 24, end);
            put_u64_le(&mut ex, 32, split);
            assert_eq!(
                env.ioctl1(as_fd3, make_ioctl(b'A', 0x09, 40, true, true), &ex, 40)
                    .0,
                expected.as_u32()
            );
        }

        // Custom ascending VA range on as_fd2, default range on as_fd1
        let mut ex2 = [0u8; 40];
        put_u32_le(&mut ex2, 8, 0x1_0000);
        put_u64_le(&mut ex2, 16, 0x1000_0000);
        put_u64_le(&mut ex2, 24, 0x4000_0000);
        put_u64_le(&mut ex2, 32, 0x2000_0000);
        assert_eq!(
            env.ioctl1(as_fd2, make_ioctl(b'A', 0x09, 40, true, true), &ex2, 40)
                .0,
            NvResult::Success.as_u32()
        );
        assert_eq!(
            env.ioctl1(
                as_fd1,
                make_ioctl(b'A', 0x09, 40, true, true),
                &[0u8; 40],
                40
            )
            .0,
            NvResult::Success.as_u32()
        );

        // Verify GetVARegions exact default offsets (small_offset = 0x20000 << 10, big_offset = 1 << 34)
        let (res, va_out) = env.ioctl1(
            as_fd1,
            make_ioctl(b'A', 0x08, 64, true, true),
            &[0u8; 64],
            64,
        );
        assert_eq!(res, NvResult::Success.as_u32());
        assert_eq!(
            get_u64_le(&va_out, 16),
            u64::from(DEFAULT_BIG_PAGE_SIZE) << 10
        );
        assert_eq!(get_u64_le(&va_out, 40), DEFAULT_VA_SPLIT);

        // BindChannel: rebinding before AllocGpfifoEx succeeds; after AllocGpfifoEx same fd ok, different fd fails
        assert_eq!(
            env.ioctl1(
                as_fd1,
                make_ioctl(b'A', 0x01, 4, true, false),
                &gpu_fd.to_le_bytes(),
                4
            )
            .0,
            NvResult::Success.as_u32()
        );
        assert_eq!(
            env.ioctl1(
                as_fd2,
                make_ioctl(b'A', 0x01, 4, true, false),
                &gpu_fd.to_le_bytes(),
                4
            )
            .0,
            NvResult::Success.as_u32()
        );
        assert_eq!(
            env.ioctl1(
                gpu_fd,
                make_ioctl(b'H', 0x1A, 32, true, true),
                &[0u8; 32],
                32
            )
            .0,
            NvResult::Success.as_u32()
        );
        assert_eq!(
            env.ioctl1(
                as_fd2,
                make_ioctl(b'A', 0x01, 4, true, false),
                &gpu_fd.to_le_bytes(),
                4
            )
            .0,
            NvResult::Success.as_u32()
        );
        assert_eq!(
            env.ioctl1(
                as_fd1,
                make_ioctl(b'A', 0x01, 4, true, false),
                &gpu_fd.to_le_bytes(),
                4
            )
            .0,
            NvResult::InvalidState.as_u32()
        );

        // AllocateSpace: pages=0, invalid page_size, small non-sparse, small fixed (unaligned, ok, duplicate)
        let mut sp = [0u8; 24];
        put_u32_le(&mut sp, 4, 0x1000);
        assert_eq!(
            env.ioctl1(as_fd1, make_ioctl(b'A', 0x02, 24, true, true), &sp, 24)
                .0,
            NvResult::BadValue.as_u32()
        );
        put_u32_le(&mut sp, 0, 2);
        put_u32_le(&mut sp, 4, 0x8000);
        assert_eq!(
            env.ioctl1(as_fd1, make_ioctl(b'A', 0x02, 24, true, true), &sp, 24)
                .0,
            NvResult::BadValue.as_u32()
        );
        put_u32_le(&mut sp, 4, 0x1000);
        assert_eq!(
            env.ioctl1(as_fd1, make_ioctl(b'A', 0x02, 24, true, true), &sp, 24)
                .0,
            NvResult::Success.as_u32()
        );

        // Fixed small-page allocation at 0x900_0000
        let fixed_small_va = 0x900_0000u64;
        put_u32_le(&mut sp, 8, MAPPING_FLAG_FIXED);
        put_u64_le(&mut sp, 16, fixed_small_va + 0x123);
        assert_eq!(
            env.ioctl1(as_fd1, make_ioctl(b'A', 0x02, 24, true, true), &sp, 24)
                .0,
            NvResult::BadValue.as_u32()
        );
        put_u64_le(&mut sp, 16, fixed_small_va);
        assert_eq!(
            env.ioctl1(as_fd1, make_ioctl(b'A', 0x02, 24, true, true), &sp, 24)
                .0,
            NvResult::Success.as_u32()
        );
        assert_eq!(
            env.ioctl1(as_fd1, make_ioctl(b'A', 0x02, 24, true, true), &sp, 24)
                .0,
            NvResult::InsufficientMemory.as_u32()
        );

        // FreeSpace: wrong pages -> BadValue, wrong page_size -> BadValue, valid free -> re-alloc fixed succeeds
        let mut fsp = [0u8; 16];
        put_u64_le(&mut fsp, 0, fixed_small_va);
        put_u32_le(&mut fsp, 8, 1);
        put_u32_le(&mut fsp, 12, 0x1000);
        assert_eq!(
            env.ioctl1(as_fd1, make_ioctl(b'A', 0x03, 16, true, true), &fsp, 16)
                .0,
            NvResult::BadValue.as_u32()
        );
        put_u32_le(&mut fsp, 8, 1);
        put_u32_le(&mut fsp, 12, 0x2000);
        assert_eq!(
            env.ioctl1(as_fd1, make_ioctl(b'A', 0x03, 16, true, true), &fsp, 16)
                .0,
            NvResult::BadValue.as_u32()
        );
        put_u32_le(&mut fsp, 8, 2);
        put_u32_le(&mut fsp, 12, 0x1000);
        assert_eq!(
            env.ioctl1(as_fd1, make_ioctl(b'A', 0x03, 16, true, true), &fsp, 16)
                .0,
            NvResult::Success.as_u32()
        );
        assert_eq!(
            env.ioctl1(as_fd1, make_ioctl(b'A', 0x02, 24, true, true), &sp, 24)
                .0,
            NvResult::Success.as_u32()
        );

        // Unallocated nvmap handle (align == 0) auto-maps into small VA (< DEFAULT_VA_SPLIT);
        // unmapping returns VA to allocator so re-mapping yields identical VA.
        let mut c_in = [0u8; 8];
        put_u32_le(&mut c_in, 0, 0x1000);
        let (_, c_out) = env.ioctl1(nvmap_fd, make_ioctl(0x01, 0x01, 8, true, true), &c_in, 8);
        let h_unalloc = get_u32_le(&c_out, 4);
        let mut map_in = [0u8; 40];
        put_u32_le(&mut map_in, 8, h_unalloc);
        let (res, m_out1) = env.ioctl1(as_fd1, make_ioctl(b'A', 0x06, 40, true, true), &map_in, 40);
        assert_eq!(res, NvResult::Success.as_u32());
        let auto_va1 = get_i64_le(&m_out1, 32);
        assert!(u64::try_from(auto_va1).expect("va") < DEFAULT_VA_SPLIT);
        let (res, m_out_adj) =
            env.ioctl1(as_fd1, make_ioctl(b'A', 0x06, 40, true, true), &map_in, 40);
        assert_eq!(res, NvResult::Success.as_u32());
        let auto_va_adj = u64::try_from(get_i64_le(&m_out_adj, 32)).expect("va");
        assert_eq!(
            env.ioctl1(
                as_fd1,
                make_ioctl(b'A', 0x05, 8, true, true),
                &auto_va1.to_le_bytes(),
                8
            )
            .0,
            NvResult::Success.as_u32()
        );
        // Adjacent page must still be occupied (kills aligned >> bits mutated to <<)
        let mut probe_adj = [0u8; 24];
        put_u32_le(&mut probe_adj, 0, 1);
        put_u32_le(&mut probe_adj, 4, 0x1000);
        put_u32_le(&mut probe_adj, 8, MAPPING_FLAG_FIXED);
        put_u64_le(&mut probe_adj, 16, auto_va_adj);
        assert_eq!(
            env.ioctl1(
                as_fd1,
                make_ioctl(b'A', 0x02, 24, true, true),
                &probe_adj,
                24
            )
            .0,
            NvResult::InsufficientMemory.as_u32()
        );
        let (res, m_out2) = env.ioctl1(as_fd1, make_ioctl(b'A', 0x06, 40, true, true), &map_in, 40);
        assert_eq!(res, NvResult::Success.as_u32());
        assert_eq!(get_i64_le(&m_out2, 32), auto_va1);

        // Non-sparse big-page alloc + fixed MapBufferEx with small-aligned handle:
        // tests exact end_rel == alloc.size, end_rel > alloc.size, use_big == false, MAPPING_FLAG_REMAP,
        // and fixed UnmapBuffer NOT freeing the underlying VA reservation.
        let mut big_sp = [0u8; 24];
        put_u32_le(&mut big_sp, 0, 1);
        put_u32_le(&mut big_sp, 4, DEFAULT_BIG_PAGE_SIZE);
        let (res, big_out) =
            env.ioctl1(as_fd1, make_ioctl(b'A', 0x02, 24, true, true), &big_sp, 24);
        assert_eq!(res, NvResult::Success.as_u32());
        let non_sparse_va = get_u64_le(&big_out, 16);

        let mut c_small = [0u8; 8];
        put_u32_le(&mut c_small, 0, DEFAULT_BIG_PAGE_SIZE);
        let (_, small_handle_out) =
            env.ioctl1(nvmap_fd, make_ioctl(0x01, 0x01, 8, true, true), &c_small, 8);
        let h_small = get_u32_le(&small_handle_out, 4);
        let mut a_small = [0u8; 32];
        put_u32_le(&mut a_small, 0, h_small);
        put_u32_le(&mut a_small, 12, 0x1000);
        assert_eq!(
            env.ioctl1(
                nvmap_fd,
                make_ioctl(0x01, 0x04, 32, true, true),
                &a_small,
                32
            )
            .0,
            NvResult::Success.as_u32()
        );

        let mut fmap = [0u8; 40];
        put_u32_le(&mut fmap, 0, MAPPING_FLAG_FIXED);
        put_u32_le(&mut fmap, 8, h_small);
        put_u64_le(&mut fmap, 24, u64::from(DEFAULT_BIG_PAGE_SIZE) + 0x1000);
        put_i64_le(&mut fmap, 32, i64::try_from(non_sparse_va).expect("i64"));
        assert_eq!(
            env.ioctl1(as_fd1, make_ioctl(b'A', 0x06, 40, true, true), &fmap, 40)
                .0,
            NvResult::BadValue.as_u32()
        );
        put_u64_le(&mut fmap, 24, u64::from(DEFAULT_BIG_PAGE_SIZE));
        assert_eq!(
            env.ioctl1(as_fd1, make_ioctl(b'A', 0x06, 40, true, true), &fmap, 40)
                .0,
            NvResult::Success.as_u32()
        );
        {
            let st = env.state.lock().expect("lock");
            let Some(OpenDevice::HostAsGpu(as_gpu)) = st.open_fds.get(&as_fd1) else {
                panic!("expected HostAsGpu");
            };
            assert!(
                !as_gpu
                    .mapping_map
                    .get(&non_sparse_va)
                    .expect("map")
                    .big_page
            );
        }

        // MAPPING_FLAG_REMAP: exact size succeeds, larger size fails
        put_u32_le(&mut fmap, 0, MAPPING_FLAG_REMAP);
        assert_eq!(
            env.ioctl1(as_fd1, make_ioctl(b'A', 0x06, 40, true, true), &fmap, 40)
                .0,
            NvResult::Success.as_u32()
        );
        put_u64_le(&mut fmap, 24, u64::from(DEFAULT_BIG_PAGE_SIZE) + 1);
        assert_eq!(
            env.ioctl1(as_fd1, make_ioctl(b'A', 0x06, 40, true, true), &fmap, 40)
                .0,
            NvResult::BadValue.as_u32()
        );

        // Unmap fixed mapping -> reservation still occupied in allocator
        assert_eq!(
            env.ioctl1(
                as_fd1,
                make_ioctl(b'A', 0x05, 8, true, true),
                &i64::try_from(non_sparse_va).expect("i64").to_le_bytes(),
                8
            )
            .0,
            NvResult::Success.as_u32()
        );
        put_u32_le(&mut big_sp, 8, MAPPING_FLAG_FIXED);
        put_u64_le(&mut big_sp, 16, non_sparse_va);
        assert_eq!(
            env.ioctl1(as_fd1, make_ioctl(b'A', 0x02, 24, true, true), &big_sp, 24)
                .0,
            NvResult::InsufficientMemory.as_u32()
        );

        // as_remap (0x14): non-sparse fails; sparse exact size ok, overflow fails, handle=0 ok, missing handle fails
        let mut remap_non_sparse = [0u8; 20];
        put_u32_le(&mut remap_non_sparse, 4, h_small);
        put_u32_le(&mut remap_non_sparse, 12, (non_sparse_va >> 17) as u32);
        put_u32_le(&mut remap_non_sparse, 16, 1);
        assert_eq!(
            env.ioctl1(
                as_fd1,
                make_ioctl(b'A', 0x14, 20, true, true),
                &remap_non_sparse,
                20
            )
            .0,
            NvResult::BadValue.as_u32()
        );

        let mut sparse_sp = [0u8; 24];
        put_u32_le(&mut sparse_sp, 0, 4);
        put_u32_le(&mut sparse_sp, 4, DEFAULT_BIG_PAGE_SIZE);
        put_u32_le(&mut sparse_sp, 8, MAPPING_FLAG_SPARSE);
        let (_, sp_out) = env.ioctl1(
            as_fd1,
            make_ioctl(b'A', 0x02, 24, true, true),
            &sparse_sp,
            24,
        );
        let sparse_va = get_u64_le(&sp_out, 16);
        let mut remap_sp = [0u8; 20];
        put_u32_le(&mut remap_sp, 4, h_small);
        put_u32_le(&mut remap_sp, 12, (sparse_va >> 17) as u32);
        put_u32_le(&mut remap_sp, 16, 4); // exact alloc.size
        assert_eq!(
            env.ioctl1(
                as_fd1,
                make_ioctl(b'A', 0x14, 20, true, true),
                &remap_sp,
                20
            )
            .0,
            NvResult::Success.as_u32()
        );
        put_u32_le(&mut remap_sp, 16, 5); // > alloc.size
        assert_eq!(
            env.ioctl1(
                as_fd1,
                make_ioctl(b'A', 0x14, 20, true, true),
                &remap_sp,
                20
            )
            .0,
            NvResult::BadValue.as_u32()
        );
        put_u32_le(&mut remap_sp, 16, 1);
        put_u32_le(&mut remap_sp, 4, 0); // handle == 0 unmaps sparse
        assert_eq!(
            env.ioctl1(
                as_fd1,
                make_ioctl(b'A', 0x14, 20, true, true),
                &remap_sp,
                20
            )
            .0,
            NvResult::Success.as_u32()
        );
        put_u32_le(&mut remap_sp, 4, 999); // missing handle
        assert_eq!(
            env.ioctl1(
                as_fd1,
                make_ioctl(b'A', 0x14, 20, true, true),
                &remap_sp,
                20
            )
            .0,
            NvResult::BadValue.as_u32()
        );
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "covers all nvhost-gpu ioctls, all 6 obj_ctx classes, and submit_gpfifo flag/entry combinations"
    )]
    fn nvhost_gpu_all_ioctls_obj_ctx_and_submit_flags() {
        let mut env = NvTestEnv::new("nvdrv");
        assert_eq!(env.initialize(), NvResult::Success.as_u32());
        let (fd, _) = env.open("/dev/nvhost-gpu");

        // (0x00, 0x03)
        let (res, out) = env.ioctl1(fd, make_ioctl(0x00, 0x03, 8, true, true), &[0xFFu8; 8], 8);
        assert_eq!(res, NvResult::Success.as_u32());
        assert_eq!(get_u32_le(&out, 4), 0);

        // (b'H', 0x01) SetNvmapFd, (b'H', 0x03) SetSubmitTimeout, (b'H', 0x0B) ZcullBind, (b'H', 0x0C) SetErrorNotifier
        assert_eq!(
            env.ioctl1(
                fd,
                make_ioctl(b'H', 0x01, 4, true, false),
                &7i32.to_le_bytes(),
                4
            )
            .0,
            NvResult::Success.as_u32()
        );
        assert_eq!(
            env.ioctl1(
                fd,
                make_ioctl(b'H', 0x03, 4, true, false),
                &500u32.to_le_bytes(),
                4
            )
            .0,
            NvResult::Success.as_u32()
        );
        let mut zcull = [0u8; 16];
        put_u64_le(&mut zcull, 0, 0x1234_0000);
        put_u32_le(&mut zcull, 8, 2);
        assert_eq!(
            env.ioctl1(fd, make_ioctl(b'H', 0x0B, 16, true, false), &zcull, 16)
                .0,
            NvResult::Success.as_u32()
        );
        let mut err_not = [0u8; 24];
        put_u64_le(&mut err_not, 0, 0x100);
        put_u64_le(&mut err_not, 8, 0x200);
        put_u32_le(&mut err_not, 16, 3);
        assert_eq!(
            env.ioctl1(fd, make_ioctl(b'H', 0x0C, 24, true, false), &err_not, 24)
                .0,
            NvResult::Success.as_u32()
        );

        // Priorities 0x32 -> 1300 and 0x96 -> 5200
        assert_eq!(
            env.ioctl1(
                fd,
                make_ioctl(b'H', 0x0D, 4, true, false),
                &0x32u32.to_le_bytes(),
                4
            )
            .0,
            NvResult::Success.as_u32()
        );
        {
            let st = env.state.lock().expect("lock");
            let Some(OpenDevice::HostGpu(gpu)) = st.open_fds.get(&fd) else {
                panic!("expected HostGpu");
            };
            assert_eq!(gpu.nvmap_fd, 7);
            assert_eq!(gpu.timeout, 500);
            assert_eq!(gpu.zcull_gpu_va, 0x1234_0000);
            assert_eq!(gpu.zcull_mode, 2);
            assert_eq!(gpu.error_notifier_mem, 3);
            assert_eq!(gpu.timeslice, 1300);
        }
        assert_eq!(
            env.ioctl1(
                fd,
                make_ioctl(b'H', 0x0D, 4, true, false),
                &0x96u32.to_le_bytes(),
                4
            )
            .0,
            NvResult::Success.as_u32()
        );
        {
            let st = env.state.lock().expect("lock");
            let Some(OpenDevice::HostGpu(gpu)) = st.open_fds.get(&fd) else {
                panic!("expected HostGpu");
            };
            assert_eq!(gpu.timeslice, 5200);
        }

        // ioctl2 wrong group or wrong cmd -> NotImplemented
        assert_eq!(
            env.ioctl2(
                fd,
                make_ioctl(b'H', 0x99, 24, true, true),
                &[0u8; 24],
                &[],
                24
            )
            .0,
            NvResult::NotImplemented.as_u32()
        );
        assert_eq!(
            env.ioctl2(
                fd,
                make_ioctl(b'G', 0x1B, 24, true, true),
                &[0u8; 24],
                &[],
                24
            )
            .0,
            NvResult::NotImplemented.as_u32()
        );

        // AllocObjCtx for all 6 valid Maxwell classes
        for (idx, class_num) in [0x902Du32, 0xB197, 0xB1C0, 0xA140, 0xB0B5, 0xB06F]
            .into_iter()
            .enumerate()
        {
            let mut obj_in = [0u8; 16];
            put_u32_le(&mut obj_in, 0, class_num);
            let (res, out) = env.ioctl1(fd, make_ioctl(b'H', 0x09, 16, true, true), &obj_in, 16);
            assert_eq!(res, NvResult::Success.as_u32());
            assert_eq!(get_u64_le(&out, 8), (idx as u64) + 1);
        }

        // SubmitGpfifo flag combinations & entry count validation
        let mut sub = [0u8; 24];
        put_u32_le(&mut sub, 8, 0);
        put_u32_le(
            &mut sub,
            12,
            SUBMIT_FLAG_FENCE_WAIT | SUBMIT_FLAG_INCREMENT_VALUE,
        );
        assert_eq!(
            env.ioctl1(fd, make_ioctl(b'H', 0x1B, 24, true, true), &sub, 24)
                .0,
            NvResult::BadParameter.as_u32()
        );

        // FENCE_WAIT alone with satisfied threshold (0 <= 0) -> Success, delta = 0
        put_u32_le(&mut sub, 12, SUBMIT_FLAG_FENCE_WAIT);
        put_i32_le(&mut sub, 16, 1);
        put_u32_le(&mut sub, 20, 0);
        let (res, out) = env.ioctl1(fd, make_ioctl(b'H', 0x1B, 24, true, true), &sub, 24);
        assert_eq!(res, NvResult::Success.as_u32());
        assert_eq!(get_u32_le(&out, 20), 0);

        // FENCE_WAIT with unsatisfied threshold (9 > 0) -> NotImplemented, syncpoint unchanged
        put_u32_le(&mut sub, 12, SUBMIT_FLAG_FENCE_WAIT);
        put_i32_le(&mut sub, 16, 1);
        put_u32_le(&mut sub, 20, 9);
        assert_eq!(
            env.ioctl1(fd, make_ioctl(b'H', 0x1B, 24, true, true), &sub, 24)
                .0,
            NvResult::NotImplemented.as_u32()
        );

        // flags = 0 -> Success, delta = 0
        put_u32_le(&mut sub, 12, 0);
        put_u32_le(&mut sub, 20, 7);
        let (res, out) = env.ioctl1(fd, make_ioctl(b'H', 0x1B, 24, true, true), &sub, 24);
        assert_eq!(res, NvResult::Success.as_u32());
        assert_eq!(get_u32_le(&out, 20), 0);

        // INCREMENT_VALUE alone -> delta = 5
        put_u32_le(&mut sub, 12, SUBMIT_FLAG_INCREMENT_VALUE);
        put_u32_le(&mut sub, 20, 5);
        let (res, out) = env.ioctl1(fd, make_ioctl(b'H', 0x1B, 24, true, true), &sub, 24);
        assert_eq!(res, NvResult::Success.as_u32());
        assert_eq!(get_u32_le(&out, 20), 5);

        // FENCE_INCREMENT | INCREMENT_VALUE -> delta = 2 + 3 = 5 (total 10)
        put_u32_le(
            &mut sub,
            12,
            SUBMIT_FLAG_FENCE_INCREMENT | SUBMIT_FLAG_INCREMENT_VALUE,
        );
        put_u32_le(&mut sub, 20, 3);
        let (res, out) = env.ioctl1(fd, make_ioctl(b'H', 0x1B, 24, true, true), &sub, 24);
        assert_eq!(res, NvResult::Success.as_u32());
        assert_eq!(get_u32_le(&out, 20), 10);

        // ioctl2 inline entries: avail=2 -> num_entries=1 NotImplemented (fail-closed), num_entries=3 -> InvalidSize
        let inl16 = [0u8; 16];
        put_u32_le(&mut sub, 12, 0);
        put_u32_le(&mut sub, 8, 1);
        assert_eq!(
            env.ioctl2(fd, make_ioctl(b'H', 0x1B, 24, true, true), &sub, &inl16, 24)
                .0,
            NvResult::NotImplemented.as_u32()
        );
        put_u32_le(&mut sub, 8, 3);
        assert_eq!(
            env.ioctl2(fd, make_ioctl(b'H', 0x1B, 24, true, true), &sub, &inl16, 24)
                .0,
            NvResult::InvalidSize.as_u32()
        );

        // ioctl1 (b'H', 0x08) trailing entries: 24 + 16 bytes (avail=2) -> 1/2 NotImplemented, 3 InvalidSize
        let mut sub_trail = [0u8; 40];
        put_u32_le(&mut sub_trail, 8, 1);
        assert_eq!(
            env.ioctl1(fd, make_ioctl(b'H', 0x08, 40, true, true), &sub_trail, 24)
                .0,
            NvResult::NotImplemented.as_u32()
        );
        put_u32_le(&mut sub_trail, 8, 2);
        assert_eq!(
            env.ioctl1(fd, make_ioctl(b'H', 0x08, 40, true, true), &sub_trail, 24)
                .0,
            NvResult::NotImplemented.as_u32()
        );
        put_u32_le(&mut sub_trail, 8, 3);
        assert_eq!(
            env.ioctl1(fd, make_ioctl(b'H', 0x08, 40, true, true), &sub_trail, 24)
                .0,
            NvResult::InvalidSize.as_u32()
        );
    }

    #[test]
    fn nvdrv_service_cmds_close_retention_and_ioctl_cap_boundaries() {
        // Direct NvDrvService unit checks: is_initialized, aruid, handle_initialize raw_in bounds,
        // and exact MAX_BUFFER_COPY_BYTES_PER_DESC / MAX_BUFFER_COPY_BYTES_TOTAL boundaries.
        let state = Arc::new(Mutex::new(NvDrvState::new()));
        let mut svc = NvDrvService::new("nvdrv", Arc::clone(&state));
        assert_eq!(svc.service_name(), "nvdrv");
        assert_eq!(svc.interface_name(), "nvdrv::INvDrvServices");
        assert_eq!(svc.command_table().len(), NVDRV_COMMANDS.len());
        assert!(!svc.is_initialized());
        assert_eq!(svc.aruid(), 0);

        let dummy_handles = [
            crate::handle_table::ResolvedHandle::CurrentProcess,
            crate::handle_table::ResolvedHandle::CurrentProcess,
        ];
        // raw_in.len() == 0 (< 4) -> CMIF_INVALID_IN_RAW_SIZE
        let req_short = make_direct_req(3, &[], &[], &[], &dummy_handles);
        assert_eq!(
            svc.handle_initialize(&req_short).result,
            ResultCode::CMIF_INVALID_IN_RAW_SIZE
        );
        assert!(!svc.is_initialized());

        // raw_in.len() == 4 with 2 handles -> SUCCESS
        let req_init = make_direct_req(3, &[0u8; 4], &[], &[], &dummy_handles);
        assert_eq!(svc.handle_initialize(&req_init).result, ResultCode::SUCCESS);
        assert!(svc.is_initialized());

        // SetAruid updates aruid()
        let aruid_val = 0x1234_5678_9ABC_DEF0u64;
        let aruid_bytes = aruid_val.to_le_bytes();
        let req_aruid = make_direct_req(8, &aruid_bytes, &[], &[], &[]);
        assert_eq!(svc.handle_set_aruid(&req_aruid).result, ResultCode::SUCCESS);
        assert_eq!(svc.aruid(), aruid_val);

        // Exact buffer cap boundaries for ioctl1, ioctl2, ioctl3
        let fd = state
            .lock()
            .expect("lock")
            .open_device("/dev/nvmap")
            .expect("open");
        let mut raw_in = [0u8; 8];
        put_i32_le(&mut raw_in, 0, fd);
        put_u32_le(&mut raw_in, 4, make_ioctl(0x01, 0xFF, 4, false, true));

        let cap = MAX_BUFFER_COPY_BYTES_PER_DESC;
        let cap_over = cap + 1;
        assert_eq!(
            svc.handle_ioctl1_with_time(None, &make_direct_req(1, &raw_in, &[cap], &[], &[]), 0)
                .result,
            ResultCode::SUCCESS
        );
        assert_eq!(
            svc.handle_ioctl1_with_time(
                None,
                &make_direct_req(1, &raw_in, &[cap_over], &[], &[]),
                0
            )
            .result,
            ResultCode::KERNEL_OUT_OF_MEMORY
        );
        assert_eq!(
            svc.handle_ioctl2_inner(None, &make_direct_req(11, &raw_in, &[cap], &[], &[]), 0)
                .result,
            ResultCode::SUCCESS
        );
        assert_eq!(
            svc.handle_ioctl2_inner(
                None,
                &make_direct_req(11, &raw_in, &[cap_over], &[], &[]),
                0
            )
            .result,
            ResultCode::KERNEL_OUT_OF_MEMORY
        );
        assert_eq!(
            svc.handle_ioctl3_inner(None, &make_direct_req(12, &raw_in, &[cap, cap], &[], &[]))
                .result,
            ResultCode::SUCCESS
        );
        assert_eq!(
            svc.handle_ioctl3_inner(
                None,
                &make_direct_req(12, &raw_in, &[cap_over, 0], &[], &[])
            )
            .result,
            ResultCode::KERNEL_OUT_OF_MEMORY
        );
        assert_eq!(
            svc.handle_ioctl3_inner(
                None,
                &make_direct_req(12, &raw_in, &[0, cap_over], &[], &[])
            )
            .result,
            ResultCode::KERNEL_OUT_OF_MEMORY
        );

        // Full CMIF env: cmds 6, 8, 9, 13 + handle_close retaining other fds & events
        let mut env = NvTestEnv::new("nvdrv");
        assert_eq!(env.initialize(), NvResult::Success.as_u32());

        for (cmd_id, payload) in [
            (6u32, &[][..]),
            (8u32, &aruid_bytes[..]),
            (9u32, &[][..]),
            (13u32, &[][..]),
        ] {
            let req = build_cmif_req(false, &[], &[], &[], &[], &[], cmd_id, payload);
            let resp = send_cmif(
                &mut env.router,
                &mut env.kernel,
                env.caller,
                env.session,
                &mut env.mem,
                &req,
            );
            assert_eq!(resp.result, ResultCode::SUCCESS, "cmd {cmd_id} failed");
        }

        let (ctrl_fd, _) = env.open("/dev/nvhost-ctrl");
        let (gpu_fd, _) = env.open("/dev/nvhost-ctrl-gpu");
        let (ctrl_ev0_res, ctrl_ev0_h) = env.query_event(ctrl_fd, 0);
        let (ctrl_ev1_res, ctrl_ev1_h) = env.query_event(ctrl_fd, 1);
        let (gpu_ev_res, gpu_ev_h) = env.query_event(gpu_fd, 1);
        assert_eq!(ctrl_ev0_res, NvResult::Success.as_u32());
        assert_eq!(ctrl_ev1_res, NvResult::Success.as_u32());
        assert_eq!(gpu_ev_res, NvResult::Success.as_u32());
        for h in ctrl_ev0_h.into_iter().chain(ctrl_ev1_h).chain(gpu_ev_h) {
            let _ = env.kernel.dispatch_svc(
                env.caller,
                crate::svc::SvcRequest::CloseHandle { handle: h },
                None,
            );
        }
        let objects_before_close = env.kernel.objects().len();
        // Close ONLY ctrl_fd: releases ctrl_fd's 2 events (-2 objects), retains gpu_fd & its 1 event
        assert_eq!(env.close(ctrl_fd), NvResult::Success.as_u32());
        assert_eq!(env.state.lock().expect("lock").open_fd_count(), 1);
        assert_eq!(env.kernel.objects().len(), objects_before_close - 2);

        // Reclaiming session must close remaining gpu_fd and release gpu_fd's event (-1 more object)
        env.router.reclaim_session(&mut env.kernel, env.session);
        assert_eq!(env.state.lock().expect("lock").open_fd_count(), 0);
        assert_eq!(env.kernel.objects().len(), objects_before_close - 3);
    }

    #[test]
    fn unknown_nvdrv_ioctl_records_gaps_across_ioctl1_2_3_and_preserves_causal_pointer() {
        use crate::ipc::{ServiceGapKey, ServiceGapKind};

        let mut env = NvTestEnv::new("nvdrv:a");
        assert_eq!(env.initialize(), NvResult::Success.as_u32());
        let (nvmap_fd, _) = env.open("/dev/nvmap");
        let (ctrl_fd, _) = env.open("/dev/nvhost-ctrl");
        let (gpu_fd, _) = env.open("/dev/nvhost-gpu");

        // 1. Two distinct unknown ioctls on the same CMIF cmd_id (Ioctl1 = 1) and same device.
        let code_a = make_ioctl(0x01, 0xEE, 8, true, true);
        let code_b = make_ioctl(0x01, 0xEF, 8, true, true);
        assert_eq!(
            env.ioctl1(nvmap_fd, code_a, &[1u8; 8], 8).0,
            NvResult::NotImplemented.as_u32()
        );
        assert_eq!(
            env.ioctl1(nvmap_fd, code_b, &[2u8; 8], 8).0,
            NvResult::NotImplemented.as_u32()
        );
        // Repeat code_a -> hit_count == 2.
        assert_eq!(
            env.ioctl1(nvmap_fd, code_a, &[1u8; 8], 8).0,
            NvResult::NotImplemented.as_u32()
        );

        // 2. Same ioctl code on a different device (/dev/nvhost-ctrl) -> distinct key.
        assert_eq!(
            env.ioctl1(ctrl_fd, code_a, &[3u8; 8], 8).0,
            NvResult::NotImplemented.as_u32()
        );

        // 3. Unknown ioctl via Ioctl2 (cmd 11) and Ioctl3 (cmd 12).
        let code_i2 = make_ioctl(b'H', 0xFE, 8, true, true);
        assert_eq!(
            env.ioctl2(gpu_fd, code_i2, &[4u8; 8], &[5u8; 8], 8).0,
            NvResult::NotImplemented.as_u32()
        );
        let code_i3 = make_ioctl(b'G', 0xFD, 8, true, true);
        assert_eq!(
            env.ioctl3(gpu_fd, code_i3, &[6u8; 8], 8, 8).0,
            NvResult::NotImplemented.as_u32()
        );

        // Even though the outer CMIF reply returned ResultCode::SUCCESS, mark_last_causal()
        // must mark the exact last recorded UnknownNvdrvIoctl entry (code_i3 on /dev/nvhost-gpu).
        assert!(env.router.mark_last_causal());

        let gaps = env.router.gaps();
        let key_nvmap_a = ServiceGapKey {
            service_name: String::from("nvdrv:a:/dev/nvmap"),
            cmd_id: code_a,
            gap_kind: ServiceGapKind::UnknownNvdrvIoctl,
        };
        let key_nvmap_b = ServiceGapKey {
            service_name: String::from("nvdrv:a:/dev/nvmap"),
            cmd_id: code_b,
            gap_kind: ServiceGapKind::UnknownNvdrvIoctl,
        };
        let key_ctrl_a = ServiceGapKey {
            service_name: String::from("nvdrv:a:/dev/nvhost-ctrl"),
            cmd_id: code_a,
            gap_kind: ServiceGapKind::UnknownNvdrvIoctl,
        };
        let key_gpu_i2 = ServiceGapKey {
            service_name: String::from("nvdrv:a:/dev/nvhost-gpu"),
            cmd_id: code_i2,
            gap_kind: ServiceGapKind::UnknownNvdrvIoctl,
        };
        let key_gpu_i3 = ServiceGapKey {
            service_name: String::from("nvdrv:a:/dev/nvhost-gpu"),
            cmd_id: code_i3,
            gap_kind: ServiceGapKind::UnknownNvdrvIoctl,
        };

        let e_a = gaps.get(&key_nvmap_a).expect("nvmap code_a gap");
        assert_eq!(e_a.hit_count, 2);
        assert!(!e_a.triggered_fault_or_break);
        let ws = e_a.wire_summary.expect("wire_summary captured");
        assert!(!ws.is_tipc);
        assert!(ws.raw_bytes_len >= 8);
        assert_eq!(&ws.payload_sample[0..4], &nvmap_fd.to_le_bytes());
        assert_eq!(&ws.payload_sample[4..8], &code_a.to_le_bytes());
        assert_eq!(ws.buf_a_count, 1);
        assert_eq!(ws.buf_b_count, 1);

        assert_eq!(
            gaps.get(&key_nvmap_b).expect("nvmap code_b gap").hit_count,
            1
        );
        assert_eq!(gaps.get(&key_ctrl_a).expect("ctrl code_a gap").hit_count, 1);
        assert_eq!(gaps.get(&key_gpu_i2).expect("gpu ioctl2 gap").hit_count, 1);
        let e_i3 = gaps.get(&key_gpu_i3).expect("gpu ioctl3 gap");
        assert_eq!(e_i3.hit_count, 1);
        assert!(e_i3.triggered_fault_or_break);

        // Invalid fd returns FileNotFound and must NOT record an UnknownNvdrvIoctl gap.
        let count_before = env.router.gaps().len();
        assert_eq!(
            env.ioctl1(9999, code_a, &[], 8).0,
            NvResult::FileNotFound.as_u32()
        );
        assert_eq!(env.router.gaps().len(), count_before);
    }

    #[test]
    fn gpfifo_submit_fails_closed_with_counters_and_gaps() {
        let mut env = NvTestEnv::new("nvdrv");
        assert_eq!(env.initialize(), NvResult::Success.as_u32());
        let (gpu_fd, _) = env.open("/dev/nvhost-gpu");

        let (res, out) = env.ioctl1(
            gpu_fd,
            make_ioctl(b'H', 0x1A, 32, true, true),
            &[0u8; 32],
            32,
        );
        assert_eq!(res, NvResult::Success.as_u32());
        let syncpt_id = get_i32_le(&out, 12);
        let syncpt_u32 = u32::try_from(syncpt_id).expect("positive syncpt");

        // 1. Ioctl1 0x08 (inline trailing) with num_entries = 2 -> NotImplemented + gap + counters.
        let ioctl_inline = make_ioctl(b'H', 0x08, 40, true, true);
        let mut buf_inline = [0u8; 40];
        put_u32_le(&mut buf_inline, 8, 2);
        put_u32_le(&mut buf_inline, 12, SUBMIT_FLAG_FENCE_INCREMENT);
        assert_eq!(
            env.ioctl1(gpu_fd, ioctl_inline, &buf_inline, 24).0,
            NvResult::NotImplemented.as_u32()
        );

        // 2. Ioctl1 0x1B (kickoff) with num_entries = 3 -> NotImplemented + gap + counters.
        let ioctl_kickoff = make_ioctl(b'H', 0x1B, 24, true, true);
        let mut buf_kickoff = [0u8; 24];
        put_u32_le(&mut buf_kickoff, 8, 3);
        put_u32_le(&mut buf_kickoff, 12, SUBMIT_FLAG_FENCE_INCREMENT);
        assert_eq!(
            env.ioctl1(gpu_fd, ioctl_kickoff, &buf_kickoff, 24).0,
            NvResult::NotImplemented.as_u32()
        );

        // 3. Ioctl2 0x1B (inline) with num_entries = 1 -> NotImplemented + gap + counters.
        put_u32_le(&mut buf_kickoff, 8, 1);
        assert_eq!(
            env.ioctl2(gpu_fd, ioctl_kickoff, &buf_kickoff, &[0u8; 8], 24)
                .0,
            NvResult::NotImplemented.as_u32()
        );

        // 4. Empty submit (num_entries == 0) with unsatisfied FENCE_WAIT (threshold 5 > min 0)
        //    -> NotImplemented + counter (+1 submit, +0 entries) + syncpoint unchanged.
        let mut buf_wait = [0u8; 24];
        put_u32_le(&mut buf_wait, 8, 0);
        put_u32_le(&mut buf_wait, 12, SUBMIT_FLAG_FENCE_WAIT);
        put_i32_le(&mut buf_wait, 16, syncpt_id);
        put_u32_le(&mut buf_wait, 20, 5);
        assert_eq!(
            env.ioctl1(gpu_fd, ioctl_kickoff, &buf_wait, 24).0,
            NvResult::NotImplemented.as_u32()
        );

        // Invalid wait fence_id -> BadParameter (not counted as rejected gpfifo).
        put_i32_le(&mut buf_wait, 16, -1);
        assert_eq!(
            env.ioctl1(gpu_fd, ioctl_kickoff, &buf_wait, 24).0,
            NvResult::BadParameter.as_u32()
        );
        put_i32_le(&mut buf_wait, 16, 192);
        assert_eq!(
            env.ioctl1(gpu_fd, ioctl_kickoff, &buf_wait, 24).0,
            NvResult::BadParameter.as_u32()
        );

        {
            let st = env.state.lock().expect("lock");
            assert_eq!(st.gpfifo_submits_rejected(), 4);
            assert_eq!(st.gpfifo_entries_rejected(), 2 + 3 + 1);
            assert_eq!(st.gpfifo_empty_submits(), 0);
            assert_eq!(st.syncpoints().slot(syncpt_u32).expect("slot").min_val, 0);
        }

        // 5. Supported empty submit (num_entries == 0, FENCE_INCREMENT) succeeds -> min_val = 2.
        let mut buf_empty = [0u8; 24];
        put_u32_le(&mut buf_empty, 8, 0);
        put_u32_le(&mut buf_empty, 12, SUBMIT_FLAG_FENCE_INCREMENT);
        let (res, out) = env.ioctl1(gpu_fd, ioctl_kickoff, &buf_empty, 24);
        assert_eq!(res, NvResult::Success.as_u32());
        assert_eq!(get_i32_le(&out, 16), syncpt_id);
        assert_eq!(get_u32_le(&out, 20), 2);

        // 6. Supported empty submit with satisfied FENCE_WAIT (threshold 2 <= min_val 2) succeeds.
        put_u32_le(&mut buf_wait, 12, SUBMIT_FLAG_FENCE_WAIT);
        put_i32_le(&mut buf_wait, 16, syncpt_id);
        put_u32_le(&mut buf_wait, 20, 2);
        assert_eq!(
            env.ioctl1(gpu_fd, ioctl_kickoff, &buf_wait, 24).0,
            NvResult::Success.as_u32()
        );
        assert_eq!(env.state.lock().expect("lock").gpfifo_empty_submits(), 2);
    }

    #[test]
    fn nvhost_ctrl_event_wait_fails_closed_for_unsatisfied_blocking_wait() {
        use crate::ipc::{ServiceGapKey, ServiceGapKind};

        let mut env = NvTestEnv::new("nvdrv");
        assert_eq!(env.initialize(), NvResult::Success.as_u32());
        let (gpu_fd, _) = env.open("/dev/nvhost-gpu");
        let (ctrl_fd, _) = env.open("/dev/nvhost-ctrl");

        let (res, out) = env.ioctl1(
            gpu_fd,
            make_ioctl(b'H', 0x1A, 32, true, true),
            &[0u8; 32],
            32,
        );
        assert_eq!(res, NvResult::Success.as_u32());
        let syncpt_id = get_i32_le(&out, 12);

        // Advance syncpoint to 2 via empty submit.
        let mut buf_empty = [0u8; 24];
        put_u32_le(&mut buf_empty, 12, SUBMIT_FLAG_FENCE_INCREMENT);
        assert_eq!(
            env.ioctl1(
                gpu_fd,
                make_ioctl(b'H', 0x1B, 24, true, true),
                &buf_empty,
                24
            )
            .0,
            NvResult::Success.as_u32()
        );

        let ioctl_wait = make_ioctl(0x00, 0x1D, 16, true, true);
        let ioctl_wait_async = make_ioctl(0x00, 0x1E, 16, true, true);
        let mut w_in = [0u8; 16];
        put_i32_le(&mut w_in, 0, syncpt_id);
        put_u32_le(&mut w_in, 4, 2); // satisfied (min_val == 2)
        put_i32_le(&mut w_in, 8, 100);
        let (res, w_out) = env.ioctl1(ctrl_fd, ioctl_wait, &w_in, 16);
        assert_eq!(res, NvResult::Success.as_u32());
        assert_eq!(get_u32_le(&w_out, 12), 2);

        put_u32_le(&mut w_in, 4, 5); // unsatisfied
        put_i32_le(&mut w_in, 8, 0); // timeout == 0 -> Timeout, no gap
        let (res, w_out) = env.ioctl1(ctrl_fd, ioctl_wait, &w_in, 16);
        assert_eq!(res, NvResult::Timeout.as_u32());
        assert_eq!(get_u32_le(&w_out, 12), 2);
        assert!(
            env.router
                .gaps()
                .get(&ServiceGapKey {
                    service_name: String::from("nvdrv:/dev/nvhost-ctrl"),
                    cmd_id: ioctl_wait,
                    gap_kind: ServiceGapKind::UnknownNvdrvIoctl,
                })
                .is_none()
        );

        put_i32_le(&mut w_in, 8, -1); // blocking wait -> NotImplemented + gap
        let (res, w_out) = env.ioctl1(ctrl_fd, ioctl_wait_async, &w_in, 16);
        assert_eq!(res, NvResult::NotImplemented.as_u32());
        assert_eq!(get_u32_le(&w_out, 12), 2);
        assert!(env.router.mark_last_causal());
        let wait_gap = env
            .router
            .gaps()
            .get(&ServiceGapKey {
                service_name: String::from("nvdrv:/dev/nvhost-ctrl"),
                cmd_id: ioctl_wait_async,
                gap_kind: ServiceGapKind::UnknownNvdrvIoctl,
            })
            .expect("blocking event_wait must record UnknownNvdrvIoctl gap");
        assert_eq!(wait_gap.hit_count, 1);
        assert!(wait_gap.triggered_fault_or_break);
    }

    /// Without a thread of the GPU, too, work that is parked goes on once the guest wrote what it
    /// waits for.
    #[test]
    fn a_wait_for_parked_work_lasts_until_that_is_done_without_a_thread_of_the_gpu() {
        struct ParkedBackend(Arc<AtomicBool>);

        impl NvGpuChannelBackend for ParkedBackend {
            fn channel_parked(&self, _: i32) -> bool {
                true
            }

            fn resume_channel(
                &mut self,
                _: i32,
                _: &OwnedNvGpuAsView,
                _: &mut SyncpointTable,
                _: u64,
            ) -> Result<usize, NvResult> {
                Ok(usize::from(self.0.load(Ordering::SeqCst)))
            }

            fn submit_gpfifo(
                &mut self,
                _: i32,
                _: &[u64],
                _: &OwnedNvGpuAsView,
                _: &mut SyncpointTable,
                _: u64,
            ) -> NvResult {
                NvResult::Success
            }

            fn read_guest_bytes(&mut self, _: GuestVAddr, _: &mut [u8]) -> Result<(), NvResult> {
                Ok(())
            }
        }

        let mut env = NvTestEnv::new("nvdrv");
        assert_eq!(env.initialize(), NvResult::Success.as_u32());
        let (ctrl_fd, _) = env.open("/dev/nvhost-ctrl");
        env.router.attach_nvdrv_state(Arc::clone(&env.state));
        let is_released = Arc::new(AtomicBool::new(false));
        let syncpoint = {
            let mut state = env.state.lock().unwrap();
            let syncpoint = state.syncpoints_mut().allocate_syncpoint().unwrap();
            let mut parked = NvHostGpuState::new(syncpoint, false);
            parked.owed_fences.push_back(1);
            (state.open_fds).insert(77, OpenDevice::HostGpu(Box::new(parked)));
            state.attach_gpu_backend(Box::new(ParkedBackend(Arc::clone(&is_released))));
            syncpoint
        };
        let mut input = [0_u8; 16];
        put_u32_le(&mut input, 0, syncpoint);
        put_u32_le(&mut input, 4, 1);
        put_i32_le(&mut input, 8, -1);
        let wait = |env: &mut NvTestEnv| {
            let (result, _) =
                env.ioctl1(ctrl_fd, make_ioctl(0x00, 0x1D, 16, true, true), &input, 16);
            result
        };
        let is_signaled = |env: &NvTestEnv| {
            let state = env.state.lock().unwrap();
            let Some(OpenDevice::HostCtrl(ctrl)) = state.open_fds.get(&ctrl_fd) else {
                panic!("the device is open");
            };
            let event = ctrl.slots.iter().find_map(|slot| slot.kevent).unwrap();
            env.kernel.objects().get(event).unwrap().is_signaled() == Some(true)
        };
        assert_eq!(wait(&mut env), NvResult::Timeout.as_u32());
        assert!(!is_signaled(&env));

        is_released.store(true, Ordering::SeqCst);
        // Any request lets the work go on.
        let _ = env.open("/dev/nvmap");
        assert!(is_signaled(&env));
        assert_eq!(wait(&mut env), NvResult::Success.as_u32());
    }

    fn make_remap_entry(
        handle: u32,
        mem_off_pages: u32,
        as_off_pages: u32,
        big_pages: u32,
    ) -> [u8; 20] {
        let mut entry = [0u8; 20];
        put_u32_le(&mut entry, 4, handle);
        put_u32_le(&mut entry, 8, mem_off_pages);
        put_u32_le(&mut entry, 12, as_off_pages);
        put_u32_le(&mut entry, 16, big_pages);
        entry
    }

    #[test]
    fn as_gpu_sparse_remap_transactional_splitting_and_pin_accounting() {
        let mut env = NvTestEnv::new("nvdrv");
        assert_eq!(env.initialize(), NvResult::Success.as_u32());
        let (nvmap_fd, _) = env.open("/dev/nvmap");
        let (as_fd, _) = env.open("/dev/nvhost-as-gpu");

        // Init AS with default 128 KiB big pages.
        assert_eq!(
            env.ioctl1(
                as_fd,
                make_ioctl(b'A', 0x09, 40, true, false),
                &[0u8; 40],
                40
            )
            .0,
            NvResult::Success.as_u32()
        );

        // Create two nvmap handles A and B (512 KiB each).
        let mut create_in = [0u8; 8];
        put_u32_le(&mut create_in, 0, 0x8_0000);
        let (_, out_a) = env.ioctl1(
            nvmap_fd,
            make_ioctl(0x01, 0x01, 8, true, true),
            &create_in,
            8,
        );
        let handle_a = get_u32_le(&out_a, 4);
        let (_, out_b) = env.ioctl1(
            nvmap_fd,
            make_ioctl(0x01, 0x01, 8, true, true),
            &create_in,
            8,
        );
        let handle_b = get_u32_le(&out_b, 4);

        // Allocate 3 big-page sparse space.
        let mut sp_in = [0u8; 24];
        put_u32_le(&mut sp_in, 0, 3);
        put_u32_le(&mut sp_in, 4, DEFAULT_BIG_PAGE_SIZE);
        put_u32_le(&mut sp_in, 8, MAPPING_FLAG_SPARSE);
        let (res, sp_out) = env.ioctl1(as_fd, make_ioctl(b'A', 0x02, 24, true, true), &sp_in, 24);
        assert_eq!(res, NvResult::Success.as_u32());
        let sparse_va = get_u64_le(&sp_out, 16);
        let base_page =
            u32::try_from(sparse_va >> DEFAULT_BIG_PAGE_SIZE.trailing_zeros()).expect("page");

        let remap_ioctl = make_ioctl(b'A', 0x14, 20, true, true);
        let pins = |env: &NvTestEnv, h: u32| {
            env.state
                .lock()
                .expect("lock")
                .nvmap()
                .get(h)
                .expect("h")
                .pins
        };

        // 1. Map A over all 3 pages -> A: 1 pin, B: 0 pins.
        let e_a = make_remap_entry(handle_a, 0, base_page, 3);
        assert_eq!(
            env.ioctl1(as_fd, remap_ioctl, &e_a, 20).0,
            NvResult::Success.as_u32()
        );
        assert_eq!((pins(&env, handle_a), pins(&env, handle_b)), (1, 0));

        // 2. Partial split: map B over middle page (base_page + 1) -> A splits into left & right (2 pins), B has 1 pin.
        let e_b_mid = make_remap_entry(handle_b, 0, base_page + 1, 1);
        assert_eq!(
            env.ioctl1(as_fd, remap_ioctl, &e_b_mid, 20).0,
            NvResult::Success.as_u32()
        );
        assert_eq!((pins(&env, handle_a), pins(&env, handle_b)), (2, 1));

        // 3. Rejected multi-entry batch (entry 0 valid unmap, entry 1 bad handle) must preserve ALL prior state!
        let mut bad_batch = Vec::with_capacity(40);
        bad_batch.extend_from_slice(&make_remap_entry(0, 0, base_page, 3));
        bad_batch.extend_from_slice(&make_remap_entry(9999, 0, base_page, 1));
        assert_eq!(
            env.ioctl1(as_fd, remap_ioctl, &bad_batch, 40).0,
            NvResult::BadValue.as_u32()
        );
        assert_eq!((pins(&env, handle_a), pins(&env, handle_b)), (2, 1));

        // Unaligned input length -> InvalidSize, pins untouched.
        assert_eq!(
            env.ioctl1(as_fd, remap_ioctl, &[0u8; 19], 19).0,
            NvResult::InvalidSize.as_u32()
        );
        assert_eq!((pins(&env, handle_a), pins(&env, handle_b)), (2, 1));

        // big_pages == 0 -> BadValue, pins untouched.
        let e_zero_pages = make_remap_entry(handle_a, 0, base_page, 0);
        assert_eq!(
            env.ioctl1(as_fd, remap_ioctl, &e_zero_pages, 20).0,
            NvResult::BadValue.as_u32()
        );
        assert_eq!((pins(&env, handle_a), pins(&env, handle_b)), (2, 1));

        // 4. Unmap all 3 pages (handle == 0) -> both A and B pins back to 0.
        let e_unmap = make_remap_entry(0, 0, base_page, 3);
        assert_eq!(
            env.ioctl1(as_fd, remap_ioctl, &e_unmap, 20).0,
            NvResult::Success.as_u32()
        );
        assert_eq!((pins(&env, handle_a), pins(&env, handle_b)), (0, 0));

        // 5. Remap A -> B -> FreeSpace unpins B.
        assert_eq!(
            env.ioctl1(as_fd, remap_ioctl, &e_a, 20).0,
            NvResult::Success.as_u32()
        );
        let e_b_all = make_remap_entry(handle_b, 0, base_page, 3);
        assert_eq!(
            env.ioctl1(as_fd, remap_ioctl, &e_b_all, 20).0,
            NvResult::Success.as_u32()
        );
        assert_eq!((pins(&env, handle_a), pins(&env, handle_b)), (0, 1));

        let mut free_in = [0u8; 16];
        put_u64_le(&mut free_in, 0, sparse_va);
        put_u32_le(&mut free_in, 8, 3);
        put_u32_le(&mut free_in, 12, DEFAULT_BIG_PAGE_SIZE);
        assert_eq!(
            env.ioctl1(as_fd, make_ioctl(b'A', 0x03, 16, true, true), &free_in, 16)
                .0,
            NvResult::Success.as_u32()
        );
        assert_eq!((pins(&env, handle_a), pins(&env, handle_b)), (0, 0));

        // 6. Remap into a fresh sparse space then close_fd -> unpins everything cleanly.
        let (res, sp_out2) = env.ioctl1(as_fd, make_ioctl(b'A', 0x02, 24, true, true), &sp_in, 24);
        assert_eq!(res, NvResult::Success.as_u32());
        let base_page2 =
            u32::try_from(get_u64_le(&sp_out2, 16) >> DEFAULT_BIG_PAGE_SIZE.trailing_zeros())
                .expect("page");
        assert_eq!(
            env.ioctl1(
                as_fd,
                remap_ioctl,
                &make_remap_entry(handle_a, 0, base_page2, 2),
                20
            )
            .0,
            NvResult::Success.as_u32()
        );
        assert_eq!(pins(&env, handle_a), 1);
        assert_eq!(env.close(as_fd), NvResult::Success.as_u32());
        assert_eq!(pins(&env, handle_a), 0);
    }

    #[test]
    fn as_gpu_fixed_map_overlap_rejection_and_repeated_unmap_zero_growth() {
        let mut env = NvTestEnv::new("nvdrv");
        assert_eq!(env.initialize(), NvResult::Success.as_u32());
        let (nvmap_fd, _) = env.open("/dev/nvmap");
        let (as_fd, _) = env.open("/dev/nvhost-as-gpu");

        assert_eq!(
            env.ioctl1(
                as_fd,
                make_ioctl(b'A', 0x09, 40, true, false),
                &[0u8; 40],
                40
            )
            .0,
            NvResult::Success.as_u32()
        );

        let mut create_in = [0u8; 8];
        put_u32_le(&mut create_in, 0, DEFAULT_BIG_PAGE_SIZE);
        let (_, out_h) = env.ioctl1(
            nvmap_fd,
            make_ioctl(0x01, 0x01, 8, true, true),
            &create_in,
            8,
        );
        let handle = get_u32_le(&out_h, 4);

        // Allocate a 2 big-page sparse space.
        let mut sp_in = [0u8; 24];
        put_u32_le(&mut sp_in, 0, 2);
        put_u32_le(&mut sp_in, 4, DEFAULT_BIG_PAGE_SIZE);
        put_u32_le(&mut sp_in, 8, MAPPING_FLAG_SPARSE);
        let (res, sp_out) = env.ioctl1(as_fd, make_ioctl(b'A', 0x02, 24, true, true), &sp_in, 24);
        assert_eq!(res, NvResult::Success.as_u32());
        let space_va = get_u64_le(&sp_out, 16);
        let base_page =
            u32::try_from(space_va >> DEFAULT_BIG_PAGE_SIZE.trailing_zeros()).expect("page");

        let map_ioctl = make_ioctl(b'A', 0x06, 40, true, true);
        let unmap_ioctl = make_ioctl(b'A', 0x05, 8, true, true);
        let remap_ioctl = make_ioctl(b'A', 0x14, 20, true, true);

        let mut map_in = [0u8; 40];
        put_u32_le(&mut map_in, 0, MAPPING_FLAG_FIXED);
        put_u32_le(&mut map_in, 8, handle);
        put_u64_le(&mut map_in, 24, u64::from(DEFAULT_BIG_PAGE_SIZE));
        put_i64_le(&mut map_in, 32, i64::try_from(space_va).expect("va"));

        // 20 cycles of fixed MapBufferEx -> UnmapBuffer: pins return to 0 and zero metadata growth.
        for _ in 0..20 {
            assert_eq!(
                env.ioctl1(as_fd, map_ioctl, &map_in, 40).0,
                NvResult::Success.as_u32()
            );
            assert_eq!(
                env.state
                    .lock()
                    .expect("lock")
                    .nvmap()
                    .get(handle)
                    .expect("h")
                    .pins,
                1
            );
            let unmap_in = i64::try_from(space_va).expect("va").to_le_bytes();
            assert_eq!(
                env.ioctl1(as_fd, unmap_ioctl, &unmap_in, 8).0,
                NvResult::Success.as_u32()
            );
            assert_eq!(
                env.state
                    .lock()
                    .expect("lock")
                    .nvmap()
                    .get(handle)
                    .expect("h")
                    .pins,
                0
            );
        }

        // Map once, then attempt overlapping fixed MapBufferEx -> AlreadyAllocated BEFORE pinning!
        assert_eq!(
            env.ioctl1(as_fd, map_ioctl, &map_in, 40).0,
            NvResult::Success.as_u32()
        );
        assert_eq!(
            env.ioctl1(as_fd, map_ioctl, &map_in, 40).0,
            NvResult::AlreadyAllocated.as_u32()
        );
        assert_eq!(
            env.state
                .lock()
                .expect("lock")
                .nvmap()
                .get(handle)
                .expect("h")
                .pins,
            1
        );

        // Sparse Remap overlapping a MapBufferEx interval -> InvalidState, pins unchanged.
        let e_overlap = make_remap_entry(handle, 0, base_page, 1);
        assert_eq!(
            env.ioctl1(as_fd, remap_ioctl, &e_overlap, 20).0,
            NvResult::InvalidState.as_u32()
        );
        assert_eq!(
            env.state
                .lock()
                .expect("lock")
                .nvmap()
                .get(handle)
                .expect("h")
                .pins,
            1
        );

        // Sparse Remap on second page succeeds; UnmapBuffer and MAPPING_FLAG_REMAP ignore/reject SparseRemap.
        let e_second = make_remap_entry(handle, 0, base_page + 1, 1);
        assert_eq!(
            env.ioctl1(as_fd, remap_ioctl, &e_second, 20).0,
            NvResult::Success.as_u32()
        );
        assert_eq!(
            env.state
                .lock()
                .expect("lock")
                .nvmap()
                .get(handle)
                .expect("h")
                .pins,
            2
        );

        let second_va = space_va + u64::from(DEFAULT_BIG_PAGE_SIZE);
        let mut remap_flag_in = [0u8; 40];
        put_u32_le(&mut remap_flag_in, 0, MAPPING_FLAG_REMAP);
        put_u64_le(&mut remap_flag_in, 24, u64::from(DEFAULT_BIG_PAGE_SIZE));
        put_i64_le(
            &mut remap_flag_in,
            32,
            i64::try_from(second_va).expect("va"),
        );
        assert_eq!(
            env.ioctl1(as_fd, map_ioctl, &remap_flag_in, 40).0,
            NvResult::BadValue.as_u32()
        );

        let unmap_second = i64::try_from(second_va).expect("va").to_le_bytes();
        assert_eq!(
            env.ioctl1(as_fd, unmap_ioctl, &unmap_second, 8).0,
            NvResult::Success.as_u32()
        );
        // SparseRemap entry was NOT removed by UnmapBuffer, so pins remain 2.
        assert_eq!(
            env.state
                .lock()
                .expect("lock")
                .nvmap()
                .get(handle)
                .expect("h")
                .pins,
            2
        );
    }

    #[test]
    fn nvmap_pin_overflow_refuses_map_and_remap_without_mutation() {
        let mut env = NvTestEnv::new("nvdrv");
        assert_eq!(env.initialize(), NvResult::Success.as_u32());
        let (nvmap_fd, _) = env.open("/dev/nvmap");
        let (as_fd, _) = env.open("/dev/nvhost-as-gpu");

        let mut create_in = [0u8; 8];
        put_u32_le(&mut create_in, 0, DEFAULT_BIG_PAGE_SIZE);
        let (_, out_h) = env.ioctl1(
            nvmap_fd,
            make_ioctl(0x01, 0x01, 8, true, true),
            &create_in,
            8,
        );
        let handle = get_u32_le(&out_h, 4);

        let mut alloc_as_in = [0u8; 40];
        put_u32_le(&mut alloc_as_in, 8, DEFAULT_BIG_PAGE_SIZE);
        assert_eq!(
            env.ioctl1(
                as_fd,
                make_ioctl(b'A', 0x09, 40, true, false),
                &alloc_as_in,
                40
            )
            .0,
            NvResult::Success.as_u32()
        );

        let mut space_in = [0u8; 24];
        put_u32_le(&mut space_in, 0, 2);
        put_u32_le(&mut space_in, 4, DEFAULT_BIG_PAGE_SIZE);
        put_u32_le(&mut space_in, 8, MAPPING_FLAG_SPARSE);
        let (rc, space_out) =
            env.ioctl1(as_fd, make_ioctl(b'A', 0x02, 24, true, true), &space_in, 24);
        assert_eq!(rc, NvResult::Success.as_u32());
        let space_va = get_u64_le(&space_out, 16);

        // Saturate pin count on `handle` so `can_pin(handle, 1)` returns false.
        {
            let mut st = env.state.lock().expect("lock");
            assert!(st.nvmap.can_pin(handle, 1));
            st.nvmap.handles.get_mut(&handle).expect("h").pins = u32::MAX;
            assert!(!st.nvmap.can_pin(handle, 1));
            assert!(st.nvmap.can_pin(handle, 0));
        }

        // Fixed MapBufferEx must reject with OverFlow before mutating mapping_map or pins.
        let map_ioctl = make_ioctl(b'A', 0x06, 40, true, true);
        let mut fixed_in = [0u8; 40];
        put_u32_le(&mut fixed_in, 0, MAPPING_FLAG_FIXED);
        put_u32_le(&mut fixed_in, 8, handle);
        put_u64_le(&mut fixed_in, 24, u64::from(DEFAULT_BIG_PAGE_SIZE));
        put_i64_le(&mut fixed_in, 32, i64::try_from(space_va).expect("va"));
        assert_eq!(
            env.ioctl1(as_fd, map_ioctl, &fixed_in, 40).0,
            NvResult::OverFlow.as_u32()
        );

        // Dynamic MapBufferEx must reject with OverFlow.
        let mut dyn_in = [0u8; 40];
        put_u32_le(&mut dyn_in, 8, handle);
        put_u64_le(&mut dyn_in, 24, u64::from(DEFAULT_BIG_PAGE_SIZE));
        assert_eq!(
            env.ioctl1(as_fd, map_ioctl, &dyn_in, 40).0,
            NvResult::OverFlow.as_u32()
        );

        // Sparse Remap with positive pin delta must reject with OverFlow before mutating.
        let remap_ioctl = make_ioctl(b'A', 0x14, 20, true, true);
        let mut remap_in = [0u8; 20];
        put_u32_le(&mut remap_in, 4, handle);
        put_u32_le(
            &mut remap_in,
            12,
            u32::try_from(space_va >> DEFAULT_BIG_PAGE_SIZE.trailing_zeros()).expect("pages"),
        );
        put_u32_le(&mut remap_in, 16, 1);
        assert_eq!(
            env.ioctl1(as_fd, remap_ioctl, &remap_in, 20).0,
            NvResult::OverFlow.as_u32()
        );

        // Verify mapping_map remained completely empty and pins stayed at u32::MAX.
        {
            let st = env.state.lock().expect("lock");
            assert_eq!(st.nvmap().get(handle).expect("h").pins, u32::MAX);
            if let Some(OpenDevice::HostAsGpu(as_gpu)) = st.open_fds.get(&as_fd) {
                assert!(as_gpu.mapping_map.is_empty());
            } else {
                panic!("expected HostAsGpu");
            }
        }
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "covers Free-while-pinned, split with B and 0, public-handle rejection, FreeSpace, and close_fd reclamation"
    )]
    fn nvmap_free_while_pinned_preserves_backing_across_sparse_split_and_reclaims_on_last_unpin() {
        let mut env = NvTestEnv::new("nvdrv");
        assert_eq!(env.initialize(), NvResult::Success.as_u32());
        let (nvmap_fd, _) = env.open("/dev/nvmap");
        let (as_fd, _) = env.open("/dev/nvhost-as-gpu");

        assert_eq!(
            env.ioctl1(
                as_fd,
                make_ioctl(b'A', 0x09, 40, true, false),
                &[0u8; 40],
                40
            )
            .0,
            NvResult::Success.as_u32()
        );

        let create_ioctl = make_ioctl(0x01, 0x01, 8, true, true);
        let from_id_ioctl = make_ioctl(0x01, 0x03, 8, true, true);
        let alloc_ioctl = make_ioctl(0x01, 0x04, 32, true, true);
        let free_ioctl = make_ioctl(0x01, 0x05, 24, true, true);
        let param_ioctl = make_ioctl(0x01, 0x09, 12, true, true);
        let get_id_ioctl = make_ioctl(0x01, 0x0E, 8, true, true);
        let map_ioctl = make_ioctl(b'A', 0x06, 40, true, true);
        let remap_ioctl = make_ioctl(b'A', 0x14, 20, true, true);
        let space_ioctl = make_ioctl(b'A', 0x02, 24, true, true);
        let free_space_ioctl = make_ioctl(b'A', 0x03, 16, true, true);

        let create_handle = |env: &mut NvTestEnv, guest_va: u64| -> u32 {
            let mut create_in = [0u8; 8];
            put_u32_le(&mut create_in, 0, DEFAULT_BIG_PAGE_SIZE * 3);
            let (rc, out_h) = env.ioctl1(nvmap_fd, create_ioctl, &create_in, 8);
            assert_eq!(rc, NvResult::Success.as_u32());
            let h = get_u32_le(&out_h, 4);
            let mut a_in = [0u8; 32];
            put_u32_le(&mut a_in, 0, h);
            put_u32_le(&mut a_in, 12, DEFAULT_BIG_PAGE_SIZE);
            put_u64_le(&mut a_in, 24, guest_va);
            assert_eq!(
                env.ioctl1(nvmap_fd, alloc_ioctl, &a_in, 32).0,
                NvResult::Success.as_u32()
            );
            h
        };

        let handle_a = create_handle(&mut env, 0x1_0000_0000);
        let handle_b = create_handle(&mut env, 0x2_0000_0000);
        let handle_c = create_handle(&mut env, 0x3_0000_0000);

        // Allocate two 3-big-page sparse spaces: space1 for A+B, space2 for C (central 0-removal).
        let alloc_sparse_3 = |env: &mut NvTestEnv| -> u64 {
            let mut sp_in = [0u8; 24];
            put_u32_le(&mut sp_in, 0, 3);
            put_u32_le(&mut sp_in, 4, DEFAULT_BIG_PAGE_SIZE);
            put_u32_le(&mut sp_in, 8, MAPPING_FLAG_SPARSE);
            let (rc, sp_out) = env.ioctl1(as_fd, space_ioctl, &sp_in, 24);
            assert_eq!(rc, NvResult::Success.as_u32());
            get_u64_le(&sp_out, 16)
        };
        let space1_va = alloc_sparse_3(&mut env);
        let space2_va = alloc_sparse_3(&mut env);
        let big_bits = DEFAULT_BIG_PAGE_SIZE.trailing_zeros();
        let base1 = u32::try_from(space1_va >> big_bits).expect("p1");
        let base2 = u32::try_from(space2_va >> big_bits).expect("p2");

        // Map A across [0..3) in space1, and C across [0..3) in space2.
        let e_a = make_remap_entry(handle_a, 0, base1, 3);
        assert_eq!(
            env.ioctl1(as_fd, remap_ioctl, &e_a, 20).0,
            NvResult::Success.as_u32()
        );
        let e_c = make_remap_entry(handle_c, 0, base2, 3);
        assert_eq!(
            env.ioctl1(as_fd, remap_ioctl, &e_c, 20).0,
            NvResult::Success.as_u32()
        );

        // Free last public dup of A while A is still pinned -> Success, backing retained (dups=0, pins=1),
        // unlock fields remain zero while pinned.
        let mut free_a = [0u8; 24];
        put_u32_le(&mut free_a, 0, handle_a);
        let (rc, free_out) = env.ioctl1(nvmap_fd, free_ioctl, &free_a, 24);
        assert_eq!(rc, NvResult::Success.as_u32());
        assert_eq!(get_u64_le(&free_out, 8), 0);
        assert_eq!(get_u32_le(&free_out, 16), 0);
        {
            let st = env.state.lock().expect("lock");
            let h = st.nvmap().get(handle_a).expect("retained while pinned");
            assert_eq!(h.dups, 0);
            assert_eq!(h.pins, 1);
        }

        // Second Free(A) is a clean no-op (no double-free).
        assert_eq!(
            env.ioctl1(nvmap_fd, free_ioctl, &free_a, 24).0,
            NvResult::Success.as_u32()
        );

        // All public guest lookups on freed handle A must fail closed.
        let mut from_in = [0u8; 8];
        put_u32_le(&mut from_in, 0, handle_a);
        assert_eq!(
            env.ioctl1(nvmap_fd, from_id_ioctl, &from_in, 8).0,
            NvResult::BadValue.as_u32()
        );
        let mut alloc_again = [0u8; 32];
        put_u32_le(&mut alloc_again, 0, handle_a);
        assert_eq!(
            env.ioctl1(nvmap_fd, alloc_ioctl, &alloc_again, 32).0,
            NvResult::BadValue.as_u32()
        );
        let mut param_in = [0u8; 12];
        put_u32_le(&mut param_in, 0, handle_a);
        put_u32_le(&mut param_in, 4, 1);
        assert_eq!(
            env.ioctl1(nvmap_fd, param_ioctl, &param_in, 12).0,
            NvResult::BadValue.as_u32()
        );
        let mut get_id_in = [0u8; 8];
        put_u32_le(&mut get_id_in, 4, handle_a);
        assert_eq!(
            env.ioctl1(nvmap_fd, get_id_ioctl, &get_id_in, 8).0,
            NvResult::AccessDenied.as_u32()
        );
        let mut map_a = [0u8; 40];
        put_u32_le(&mut map_a, 8, handle_a);
        put_u64_le(&mut map_a, 24, u64::from(DEFAULT_BIG_PAGE_SIZE));
        assert_eq!(
            env.ioctl1(as_fd, map_ioctl, &map_a, 40).0,
            NvResult::BadValue.as_u32()
        );
        let e_new_a = make_remap_entry(handle_a, 0, base1 + 1, 1);
        assert_eq!(
            env.ioctl1(as_fd, remap_ioctl, &e_new_a, 20).0,
            NvResult::BadValue.as_u32()
        );

        // Split freed-but-pinned A by mapping B over middle page [1..2): MUST succeed (no false OverFlow!),
        // A pins becomes 2 (left + right slices), B pins becomes 1.
        let e_b_mid = make_remap_entry(handle_b, 0, base1 + 1, 1);
        assert_eq!(
            env.ioctl1(as_fd, remap_ioctl, &e_b_mid, 20).0,
            NvResult::Success.as_u32()
        );
        {
            let st = env.state.lock().expect("lock");
            let ha = st.nvmap().get(handle_a).expect("A still pinned");
            assert_eq!(ha.dups, 0);
            assert_eq!(ha.pins, 2);
            let hb = st.nvmap().get(handle_b).expect("B live");
            assert_eq!(hb.dups, 1);
            assert_eq!(hb.pins, 1);
        }

        // Also Free(C) while pinned, then split C by unmapping middle page [1..2) with handle 0.
        let mut free_c = [0u8; 24];
        put_u32_le(&mut free_c, 0, handle_c);
        assert_eq!(
            env.ioctl1(nvmap_fd, free_ioctl, &free_c, 24).0,
            NvResult::Success.as_u32()
        );
        let e_zero_mid = make_remap_entry(0, 0, base2 + 1, 1);
        assert_eq!(
            env.ioctl1(as_fd, remap_ioctl, &e_zero_mid, 20).0,
            NvResult::Success.as_u32()
        );
        {
            let st = env.state.lock().expect("lock");
            let hc = st.nvmap().get(handle_c).expect("C still pinned");
            assert_eq!(hc.dups, 0);
            assert_eq!(hc.pins, 2);
        }

        // Unmap only left slice [0..1) of space1 first: A's pins drop 2 -> 1, so A MUST stay retained!
        let e_zero_left1 = make_remap_entry(0, 0, base1, 1);
        assert_eq!(
            env.ioctl1(as_fd, remap_ioctl, &e_zero_left1, 20).0,
            NvResult::Success.as_u32()
        );
        {
            let st = env.state.lock().expect("lock");
            let ha = st
                .nvmap()
                .get(handle_a)
                .expect("A still has 1 pin on right slice");
            assert_eq!(ha.dups, 0);
            assert_eq!(ha.pins, 1);
        }

        // Unmap remaining [1..3) of space1 with handle 0: A's last pin drops 1 -> 0 -> A automatically reclaimed; B pins=0 (dups=1).
        let e_zero_rest1 = make_remap_entry(0, 0, base1 + 1, 2);
        assert_eq!(
            env.ioctl1(as_fd, remap_ioctl, &e_zero_rest1, 20).0,
            NvResult::Success.as_u32()
        );
        {
            let st = env.state.lock().expect("lock");
            assert!(st.nvmap().get(handle_a).is_none());
            let hb = st.nvmap().get(handle_b).expect("B still has dup");
            assert_eq!(hb.dups, 1);
            assert_eq!(hb.pins, 0);
        }

        // FreeSpace on space2 releases C's 2 split pins -> C automatically reclaimed!
        let mut fs2_in = [0u8; 16];
        put_u64_le(&mut fs2_in, 0, space2_va);
        put_u32_le(&mut fs2_in, 8, 3);
        put_u32_le(&mut fs2_in, 12, DEFAULT_BIG_PAGE_SIZE);
        assert_eq!(
            env.ioctl1(as_fd, free_space_ioctl, &fs2_in, 16).0,
            NvResult::Success.as_u32()
        );
        assert!(
            env.state
                .lock()
                .expect("lock")
                .nvmap()
                .get(handle_c)
                .is_none()
        );

        // Free(B) now that B.pins == 0 removes B immediately and returns unlock addr/size; nvmap is empty.
        let mut free_b = [0u8; 24];
        put_u32_le(&mut free_b, 0, handle_b);
        let (rc, fb_out) = env.ioctl1(nvmap_fd, free_ioctl, &free_b, 24);
        assert_eq!(rc, NvResult::Success.as_u32());
        assert_eq!(get_u64_le(&fb_out, 8), 0x2_0000_0000);
        assert_eq!(get_u32_le(&fb_out, 16), DEFAULT_BIG_PAGE_SIZE * 3);
        assert!(env.state.lock().expect("lock").nvmap().is_empty());

        // Close AS fd cleanly with zero leftover pins or handles.
        assert_eq!(env.close(as_fd), NvResult::Success.as_u32());
        assert!(env.state.lock().expect("lock").nvmap().is_empty());
    }

    type SubmittedLog = Arc<Mutex<Vec<(i32, Vec<u64>, u64)>>>;
    type TranslatedLog = Arc<Mutex<Vec<Option<(GuestVAddr, u64)>>>>;

    struct RecordingGpuBackend {
        submitted: SubmittedLog,
        translated: TranslatedLog,
        probe_va_len: Option<(u64, u64)>,
        increment_sp: Option<u32>,
        guest_mem: BTreeMap<u64, Vec<u8>>,
        next_result: NvResult,
        read_err: Option<NvResult>,
    }

    impl NvGpuChannelBackend for RecordingGpuBackend {
        fn submit_gpfifo(
            &mut self,
            channel_fd: i32,
            entries: &[u64],
            as_space: &OwnedNvGpuAsView,
            syncpoints: &mut SyncpointTable,
            gpu_ticks: u64,
        ) -> NvResult {
            self.submitted
                .lock()
                .expect("lock")
                .push((channel_fd, entries.to_vec(), gpu_ticks));
            if let Some((va, len)) = self.probe_va_len {
                self.translated
                    .lock()
                    .expect("lock")
                    .push(as_space.translate_gpu_va(va, len));
            }
            if let Some(sp) = self.increment_sp {
                let _ = syncpoints.increment_sync(sp, 1);
            }
            self.next_result
        }

        fn read_guest_bytes(&mut self, va: GuestVAddr, dst: &mut [u8]) -> Result<(), NvResult> {
            if let Some(err) = self.read_err {
                return Err(err);
            }
            let Some(src) = self.guest_mem.get(&va.get()) else {
                return Err(NvResult::InvalidAddress);
            };
            if src.len() < dst.len() {
                return Err(NvResult::InvalidSize);
            }
            dst.copy_from_slice(src.get(..dst.len()).expect("len checked"));
            Ok(())
        }
    }

    #[test]
    fn nv_gpu_as_view_translate_gpu_va_boundaries_and_fail_closed() {
        let mut env = NvTestEnv::new("nvdrv");
        assert_eq!(env.initialize(), NvResult::Success.as_u32());
        let nvmap_fd = env.open("/dev/nvmap").0;
        let as_fd = env.open("/dev/nvhost-as-gpu").0;

        // Initialize AS with 0x20000 big page size.
        let init_ioctl = make_ioctl(b'A', 0x09, 40, true, true);
        let mut init_in = [0u8; 40];
        put_u32_le(&mut init_in, 0, DEFAULT_BIG_PAGE_SIZE);
        assert_eq!(
            env.ioctl1(as_fd, init_ioctl, &init_in, 40).0,
            NvResult::Success.as_u32()
        );

        let create_ioctl = make_ioctl(0x01, 0x01, 8, true, true);
        let alloc_ioctl = make_ioctl(0x01, 0x04, 32, true, true);
        let alloc_space_ioctl = make_ioctl(b'A', 0x02, 24, true, true);
        let map_ex_ioctl = make_ioctl(b'A', 0x06, 40, true, true);

        // Allocate 2 handles: h1 backed by guest VA 0x1_0000_0000 (size 0x2000),
        // h2 backed by guest VA 0 (must fail closed on translate!).
        let create_and_alloc = |env: &mut NvTestEnv, size: u32, guest_va: u64| -> u32 {
            let mut c = [0u8; 8];
            put_u32_le(&mut c, 0, size);
            let (rc, co) = env.ioctl1(nvmap_fd, create_ioctl, &c, 8);
            assert_eq!(rc, NvResult::Success.as_u32());
            let h = get_u32_le(&co, 4);
            let mut a = [0u8; 32];
            put_u32_le(&mut a, 0, h);
            put_u32_le(&mut a, 12, 0x1000);
            put_u64_le(&mut a, 24, guest_va);
            assert_eq!(
                env.ioctl1(nvmap_fd, alloc_ioctl, &a, 32).0,
                NvResult::Success.as_u32()
            );
            h
        };

        let h1 = create_and_alloc(&mut env, 0x2000, 0x1_0000_0000);
        let h2 = create_and_alloc(&mut env, 0x1000, 0);
        let h3 = create_and_alloc(&mut env, 0x1000, 0x2_0000_0000);

        // Reserve 4 contiguous 4 KiB pages at fixed GPU VA 0x1000_0000 (inside small-page range).
        let gpu_base = 0x1000_0000u64;
        let mut sp_in = [0u8; 24];
        put_u32_le(&mut sp_in, 0, 4); // 4 pages
        put_u32_le(&mut sp_in, 4, 0x1000);
        put_u32_le(&mut sp_in, 8, MAPPING_FLAG_FIXED);
        put_u64_le(&mut sp_in, 16, gpu_base);
        assert_eq!(
            env.ioctl1(as_fd, alloc_space_ioctl, &sp_in, 24).0,
            NvResult::Success.as_u32()
        );

        let map_fixed = |env: &mut NvTestEnv, h: u32, gpu_va: u64, size: u64| {
            let mut m = [0u8; 40];
            put_u32_le(&mut m, 0, MAPPING_FLAG_FIXED);
            put_u32_le(&mut m, 8, h);
            put_u64_le(&mut m, 16, 0);
            put_u64_le(&mut m, 24, size);
            put_u64_le(&mut m, 32, gpu_va);
            assert_eq!(
                env.ioctl1(as_fd, map_ex_ioctl, &m, 40).0,
                NvResult::Success.as_u32()
            );
        };
        // h1 at [0x40_0000, 0x40_2000), h3 at [0x40_2000, 0x40_3000), h2(guest_va=0) at [0x40_3000, 0x40_4000).
        map_fixed(&mut env, h1, gpu_base, 0x2000);
        map_fixed(&mut env, h3, gpu_base + 0x2000, 0x1000);
        map_fixed(&mut env, h2, gpu_base + 0x3000, 0x1000);

        let st = env.state.lock().expect("lock");
        let Some(OpenDevice::HostAsGpu(as_gpu)) = st.open_fds.get(&as_fd) else {
            panic!("expected HostAsGpu");
        };
        let view = NvGpuAsView {
            as_gpu: Some(as_gpu.as_ref()),
            nvmap: st.nvmap(),
        };

        // 1. Mapped start & mid-offset.
        assert_eq!(
            view.translate_gpu_va(gpu_base, 0x100),
            Some((GuestVAddr::new(0x1_0000_0000), 0x100))
        );
        assert_eq!(
            view.translate_gpu_va(gpu_base + 0x1800, 0x800),
            Some((GuestVAddr::new(0x1_0000_1800), 0x800))
        );

        // 2. Multi-chunk boundary: request spanning h1 -> h3 clamps to remaining bytes in h1.
        assert_eq!(
            view.translate_gpu_va(gpu_base + 0x1800, 0x1000),
            Some((GuestVAddr::new(0x1_0000_1800), 0x800))
        );
        // Next chunk starts at h3.
        assert_eq!(
            view.translate_gpu_va(gpu_base + 0x2000, 0x800),
            Some((GuestVAddr::new(0x2_0000_0000), 0x800))
        );

        // 3. Fail-closed cases: len==0, overflow, unmapped before/after, guest_va==0, unbound AS.
        assert_eq!(view.translate_gpu_va(gpu_base, 0), None);
        assert_eq!(view.translate_gpu_va(u64::MAX - 0x10, 0x20), None);
        assert_eq!(view.translate_gpu_va(gpu_base - 0x1000, 0x100), None);
        assert_eq!(view.translate_gpu_va(gpu_base + 0x4000, 0x100), None);
        assert_eq!(view.translate_gpu_va(gpu_base + 0x3000, 0x100), None);

        let unbound = NvGpuAsView {
            as_gpu: None,
            nvmap: st.nvmap(),
        };
        assert_eq!(unbound.translate_gpu_va(gpu_base, 0x100), None);

        // OwnedNvGpuAsView snapshot must match NvGpuAsView 1:1 on every mapped & fail-closed edge.
        let owned = st.snapshot_as_view(Some(as_fd));
        assert_eq!(owned.dma_segment(gpu_base - 512, 1024), Some((512, false)));
        assert_eq!(owned.dma_segment(gpu_base, 512), Some((512, true)));
        assert_eq!(OwnedNvGpuAsView::unbound().dma_segment(gpu_base, 1), None);
        for &(va, len) in &[
            (gpu_base, 0x100),
            (gpu_base + 0x1800, 0x800),
            (gpu_base + 0x1800, 0x1000),
            (gpu_base + 0x2000, 0x800),
            (gpu_base, 0),
            (u64::MAX - 0x10, 0x20),
            (gpu_base - 0x1000, 0x100),
            (gpu_base + 0x4000, 0x100),
            (gpu_base + 0x3000, 0x100),
        ] {
            assert_eq!(
                owned.translate_gpu_va(va, len),
                view.translate_gpu_va(va, len)
            );
        }
        assert_eq!(
            st.snapshot_as_view(None).translate_gpu_va(gpu_base, 0x100),
            None
        );
        assert_eq!(
            OwnedNvGpuAsView::unbound().translate_gpu_va(gpu_base, 0x100),
            None
        );
    }

    struct DefaultReadBackend;

    impl NvGpuChannelBackend for DefaultReadBackend {
        fn submit_gpfifo(
            &mut self,
            _channel_fd: i32,
            _entries: &[u64],
            _as_space: &OwnedNvGpuAsView,
            _syncpoints: &mut SyncpointTable,
            _gpu_ticks: u64,
        ) -> NvResult {
            NvResult::Success
        }
    }

    #[expect(
        clippy::too_many_lines,
        reason = "end-to-end backend SubmitGpfifo test exercises ioctl2, ioctl1 0x08/0x1B, and fail-closed rollback"
    )]
    #[test]
    fn gpu_backend_submit_gpfifo_ioctl1_ioctl2_and_fail_closed_semantics() {
        let mut env = NvTestEnv::new("nvdrv");
        assert_eq!(env.initialize(), NvResult::Success.as_u32());
        let nvmap_fd = env.open("/dev/nvmap").0;
        let as_fd = env.open("/dev/nvhost-as-gpu").0;
        let gpu_fd = env.open("/dev/nvhost-gpu").0;

        // Initialize AS, bind channel, map 1 page.
        let init_ioctl = make_ioctl(b'A', 0x09, 40, true, true);
        let mut init_in = [0u8; 40];
        put_u32_le(&mut init_in, 0, DEFAULT_BIG_PAGE_SIZE);
        assert_eq!(
            env.ioctl1(as_fd, init_ioctl, &init_in, 40).0,
            NvResult::Success.as_u32()
        );
        let bind_ioctl = make_ioctl(b'A', 0x01, 4, true, false);
        let mut bind_in = [0u8; 4];
        put_i32_le(&mut bind_in, 0, gpu_fd);
        assert_eq!(
            env.ioctl1(as_fd, bind_ioctl, &bind_in, 0).0,
            NvResult::Success.as_u32()
        );

        let create_ioctl = make_ioctl(0x01, 0x01, 8, true, true);
        let alloc_ioctl = make_ioctl(0x01, 0x04, 32, true, true);
        let map_ex_ioctl = make_ioctl(b'A', 0x06, 40, true, true);
        let mut c = [0u8; 8];
        put_u32_le(&mut c, 0, 0x1000);
        let h = get_u32_le(&env.ioctl1(nvmap_fd, create_ioctl, &c, 8).1, 4);
        let mut a = [0u8; 32];
        put_u32_le(&mut a, 0, h);
        put_u32_le(&mut a, 12, 0x1000);
        put_u64_le(&mut a, 24, 0x5_0000_0000);
        assert_eq!(
            env.ioctl1(nvmap_fd, alloc_ioctl, &a, 32).0,
            NvResult::Success.as_u32()
        );
        let mut m = [0u8; 40];
        put_u32_le(&mut m, 8, h);
        put_u64_le(&mut m, 24, 0x1000);
        let (mrc, mout) = env.ioctl1(as_fd, map_ex_ioctl, &m, 40);
        assert_eq!(mrc, NvResult::Success.as_u32());
        let mapped_gpu_va = get_u64_le(&mout, 32);

        // AllocGpfifoEx to discover channel syncpoint.
        let alloc_gp_ioctl = make_ioctl(b'H', 0x18, 32, true, true);
        let (arc, aout) = env.ioctl1(gpu_fd, alloc_gp_ioctl, &[0u8; 32], 32);
        assert_eq!(arc, NvResult::Success.as_u32());
        let ch_sp = u32::try_from(get_i32_le(&aout, 12)).expect("sp");

        // Attach recording backend.
        let submitted = Arc::new(Mutex::new(Vec::new()));
        let translated = Arc::new(Mutex::new(Vec::new()));
        let mut guest_mem = BTreeMap::new();
        let entry0 = 0x1122_3344_5566_7788u64;
        let entry1 = 0xAABB_CCDD_EEFF_0011u64;
        let mut kickoff_bytes = Vec::new();
        kickoff_bytes.extend_from_slice(&entry0.to_le_bytes());
        kickoff_bytes.extend_from_slice(&entry1.to_le_bytes());
        guest_mem.insert(0x8_0000_1000u64, kickoff_bytes);

        {
            let mut st = env.state.lock().expect("lock");
            st.attach_gpu_backend(Box::new(RecordingGpuBackend {
                submitted: Arc::clone(&submitted),
                translated: Arc::clone(&translated),
                probe_va_len: Some((mapped_gpu_va, 0x100)),
                increment_sp: Some(ch_sp),
                guest_mem,
                next_result: NvResult::Success,
                read_err: None,
            }));
            // Verify Debug formatting works with backend attached.
            assert!(format!("{st:?}").contains("gpu_backend_attached: true"));
        }

        let counters = |env: &NvTestEnv| {
            let st = env.state.lock().expect("lock");
            let slot = st.syncpoints().slot(ch_sp).expect("slot");
            (slot.min_val, slot.max_val)
        };

        // 1. Ioctl2 non-empty SubmitGpfifo succeeds and hands out FENCE_INCREMENT's threshold (2). The commands also
        // increment once, undeclared: 3 completed.
        let submit_i2 = make_ioctl(b'H', 0x1B, 24, true, true);
        let mut hdr = [0u8; 24];
        put_u32_le(&mut hdr, 8, 2);
        put_u32_le(&mut hdr, 12, SUBMIT_FLAG_FENCE_INCREMENT);
        let mut inl = [0u8; 16];
        put_u64_le(&mut inl, 0, entry0);
        put_u64_le(&mut inl, 8, entry1);
        let (rc, out) = env.ioctl2(gpu_fd, submit_i2, &hdr, &inl, 24);
        assert_eq!(rc, NvResult::Success.as_u32());
        assert_eq!(get_u32_le(&out, 12), 0);
        assert_eq!(get_i32_le(&out, 16), i32::try_from(ch_sp).expect("sp"));
        assert_eq!(get_u32_le(&out, 20), 2);
        assert_eq!(counters(&env), (3, 3));
        assert_eq!(
            translated.lock().expect("lock").as_slice(),
            &[Some((GuestVAddr::new(0x5_0000_0000), 0x100))]
        );

        // 2. Ioctl1 0x08 (trailing inline entries): INCREMENT_VALUE declares 4 increments. The
        // commands made one, and nobody makes the others for them.
        let submit_trailing = make_ioctl(b'H', 0x08, 24, true, true);
        let mut trailing_buf = vec![0u8; 32];
        put_u32_le(&mut trailing_buf, 8, 1);
        put_u32_le(&mut trailing_buf, 12, SUBMIT_FLAG_INCREMENT_VALUE);
        put_u32_le(&mut trailing_buf, 20, 4);
        put_u64_le(&mut trailing_buf, 24, entry0);
        let (trailing_rc, trailing_out) = env.ioctl1(gpu_fd, submit_trailing, &trailing_buf, 24);
        assert_eq!(trailing_rc, NvResult::Success.as_u32());
        assert_eq!(get_u32_le(&trailing_out, 20), 7);
        assert_eq!(counters(&env), (4, 7));

        // 3. Ioctl1 0x1B (kickoff reading entries from guest VA) succeeds, declaring nothing.
        let submit_kickoff = make_ioctl(b'H', 0x1B, 24, true, true);
        let mut kickoff_hdr = [0u8; 24];
        put_u64_le(&mut kickoff_hdr, 0, 0x8_0000_1000);
        put_u32_le(&mut kickoff_hdr, 8, 2);
        let (kickoff_rc, kickoff_out) = env.ioctl1(gpu_fd, submit_kickoff, &kickoff_hdr, 24);
        assert_eq!(kickoff_rc, NvResult::Success.as_u32());
        assert_eq!(get_u32_le(&kickoff_out, 20), 7);
        assert_eq!(counters(&env), (5, 7));

        // Kickoff with null gpfifo_va fails closed without advancing syncpoint.
        let mut bad_kickoff = [0u8; 24];
        put_u64_le(&mut bad_kickoff, 0, 0);
        put_u32_le(&mut bad_kickoff, 8, 1);
        put_u32_le(&mut bad_kickoff, 12, SUBMIT_FLAG_FENCE_INCREMENT);
        let (rc_null, _) = env.ioctl1(gpu_fd, submit_kickoff, &bad_kickoff, 24);
        assert_eq!(rc_null, NvResult::InvalidAddress.as_u32());
        assert_eq!(counters(&env), (5, 7));

        // Kickoff at exact MAX_GPFIFO_ENTRIES_PER_SUBMIT boundary passes the size cap (reaches
        // read_guest_bytes and fails with InvalidAddress for unmapped VA), while +1 fails with InvalidSize.
        let mut exact_cap_kickoff = [0u8; 24];
        put_u64_le(&mut exact_cap_kickoff, 0, 0x9_0000_0000);
        put_u32_le(
            &mut exact_cap_kickoff,
            8,
            u32::try_from(MAX_GPFIFO_ENTRIES_PER_SUBMIT).expect("cap fits u32"),
        );
        let (rc_exact, _) = env.ioctl1(gpu_fd, submit_kickoff, &exact_cap_kickoff, 24);
        assert_eq!(rc_exact, NvResult::InvalidAddress.as_u32());

        let mut huge_kickoff = [0u8; 24];
        put_u64_le(&mut huge_kickoff, 0, 0x8_0000_1000);
        put_u32_le(
            &mut huge_kickoff,
            8,
            u32::try_from(MAX_GPFIFO_ENTRIES_PER_SUBMIT + 1).expect("cap+1 fits u32"),
        );
        let (rc_huge, _) = env.ioctl1(gpu_fd, submit_kickoff, &huge_kickoff, 24);
        assert_eq!(rc_huge, NvResult::InvalidSize.as_u32());

        // Default NvGpuChannelBackend::read_guest_bytes fails closed with NotImplemented.
        let mut default_backend = DefaultReadBackend;
        let mut scratch = [0u8; 8];
        assert_eq!(
            default_backend.read_guest_bytes(GuestVAddr::new(0x1000), &mut scratch),
            Err(NvResult::NotImplemented)
        );

        // 4. Backend error fails closed: does NOT advance channel fence, increments rejection counters,
        //    and restores backend for future submits.
        {
            let mut st = env.state.lock().expect("lock");
            st.attach_gpu_backend(Box::new(RecordingGpuBackend {
                submitted: Arc::clone(&submitted),
                translated: Arc::clone(&translated),
                probe_va_len: None,
                increment_sp: None,
                guest_mem: BTreeMap::new(),
                next_result: NvResult::NotSupported,
                read_err: None,
            }));
        }
        let (rc_err, _) = env.ioctl2(gpu_fd, submit_i2, &hdr, &inl, 24);
        assert_eq!(rc_err, NvResult::NotSupported.as_u32());
        {
            let mut st = env.state.lock().expect("lock");
            let slot = st.syncpoints().slot(ch_sp).expect("slot");
            assert_eq!((slot.min_val, slot.max_val), (5, 7));
            assert_eq!(st.gpfifo_submits_rejected(), 4);
            assert!(st.gpu_backend.is_some());
            st.detach_gpu_backend();
            assert!(st.gpu_backend.is_none());
        }

        // Verify all 4 backend invocations recorded exact entries.
        let calls = submitted.lock().expect("lock");
        assert_eq!(calls.len(), 4);
        assert_eq!(calls[0].0, gpu_fd);
        assert_eq!(calls[0].1, vec![entry0, entry1]);
        assert_eq!(calls[1].1, vec![entry0]);
        assert_eq!(calls[2].1, vec![entry0, entry1]);
    }

    struct InstrumentedStep3Backend {
        submit_calls: Arc<std::sync::atomic::AtomicUsize>,
        read_calls: Arc<std::sync::atomic::AtomicUsize>,
        closed_fds: Arc<Mutex<Vec<i32>>>,
        guest_mem: BTreeMap<u64, Vec<u8>>,
        increment_sp: Option<u32>,
        next_submit_result: NvResult,
        next_read_err: Option<NvResult>,
    }

    impl NvGpuChannelBackend for InstrumentedStep3Backend {
        fn submit_gpfifo(
            &mut self,
            _channel_fd: i32,
            _entries: &[u64],
            _as_space: &OwnedNvGpuAsView,
            syncpoints: &mut SyncpointTable,
            _gpu_ticks: u64,
        ) -> NvResult {
            self.submit_calls
                .fetch_add(1, std::sync::atomic::Ordering::SeqCst);
            if let Some(sp) = self.increment_sp {
                let _ = syncpoints.increment_sync(sp, 1);
            }
            self.next_submit_result
        }

        fn read_guest_bytes(&mut self, va: GuestVAddr, dst: &mut [u8]) -> Result<(), NvResult> {
            self.read_calls
                .fetch_add(1, std::sync::atomic::Ordering::SeqCst);
            if let Some(err) = self.next_read_err {
                return Err(err);
            }
            let Some(src) = self.guest_mem.get(&va.get()) else {
                return Err(NvResult::InvalidAddress);
            };
            if src.len() < dst.len() {
                return Err(NvResult::InvalidSize);
            }
            dst.copy_from_slice(src.get(..dst.len()).expect("len checked"));
            Ok(())
        }

        fn on_channel_close(&mut self, channel_fd: i32) {
            self.closed_fds.lock().expect("lock").push(channel_fd);
        }
    }

    #[test]
    fn gpu_backend_on_channel_close_invoked_on_close_and_session_reclaim() {
        let mut env = NvTestEnv::new("nvdrv");
        assert_eq!(env.initialize(), NvResult::Success.as_u32());
        let closed_fds = Arc::new(Mutex::new(Vec::new()));
        {
            let mut st = env.state.lock().expect("lock");
            st.attach_gpu_backend(Box::new(InstrumentedStep3Backend {
                submit_calls: Arc::new(std::sync::atomic::AtomicUsize::new(0)),
                read_calls: Arc::new(std::sync::atomic::AtomicUsize::new(0)),
                closed_fds: Arc::clone(&closed_fds),
                guest_mem: BTreeMap::new(),
                increment_sp: None,
                next_submit_result: NvResult::Success,
                next_read_err: None,
            }));
        }

        let nvmap_fd = env.open("/dev/nvmap").0;
        let gpu_fd1 = env.open("/dev/nvhost-gpu").0;
        let gpu_fd2 = env.open("/dev/nvhost-gpu").0;

        // Closing non-GPU fd (/dev/nvmap) must NOT invoke on_channel_close.
        assert_eq!(env.close(nvmap_fd), NvResult::Success.as_u32());
        assert!(closed_fds.lock().expect("lock").is_empty());

        // Explicit nvdrv::Close on gpu_fd1 invokes on_channel_close(gpu_fd1).
        assert_eq!(env.close(gpu_fd1), NvResult::Success.as_u32());
        assert_eq!(closed_fds.lock().expect("lock").as_slice(), &[gpu_fd1]);

        // Reclaiming the nvdrv session invokes on_close -> on_channel_close(gpu_fd2).
        env.router.reclaim_session(&mut env.kernel, env.session);
        assert_eq!(
            closed_fds.lock().expect("lock").as_slice(),
            &[gpu_fd1, gpu_fd2]
        );
    }

    #[expect(
        clippy::too_many_lines,
        reason = "verifies IPC Step 2 purity and Step 3 deferred execution across Ioctl2, KickoffPb, domain C-buf, and failure rollback"
    )]
    #[test]
    fn ipc_step2_purity_and_step3_deferred_gpu_submit_ioctl2_and_kickoff() {
        use std::sync::atomic::{AtomicUsize, Ordering};

        use crate::ipc::wire::{
            BufferCFlags, CMIF_ALIGNMENT_WORDS, CMIF_IN_MAGIC, CommandHeader, CommandType,
            IPC_BUFFER_SIZE,
        };
        use crate::services::test_harness::{TLS_VA, decode_cmif_resp};

        let mut env = NvTestEnv::new("nvdrv");
        assert_eq!(env.initialize(), NvResult::Success.as_u32());
        let gpu_fd = env.open("/dev/nvhost-gpu").0;
        let alloc_gp_ioctl = make_ioctl(b'H', 0x18, 32, true, true);
        let (arc, aout) = env.ioctl1(gpu_fd, alloc_gp_ioctl, &[0u8; 32], 32);
        assert_eq!(arc, NvResult::Success.as_u32());
        let ch_sp = u32::try_from(get_i32_le(&aout, 12)).expect("sp");

        let submit_calls = Arc::new(AtomicUsize::new(0));
        let read_calls = Arc::new(AtomicUsize::new(0));
        let closed_fds = Arc::new(Mutex::new(Vec::new()));
        let mut guest_mem = BTreeMap::new();
        let entry0 = 0x1122_3344_5566_7788u64;
        let entry1 = 0xAABB_CCDD_EEFF_0011u64;
        let mut kickoff_bytes = Vec::new();
        kickoff_bytes.extend_from_slice(&entry0.to_le_bytes());
        kickoff_bytes.extend_from_slice(&entry1.to_le_bytes());
        guest_mem.insert(0x8_0000_2000u64, kickoff_bytes);

        let attach_backend =
            |env: &NvTestEnv, next_submit_result: NvResult, next_read_err: Option<NvResult>| {
                let mut st = env.state.lock().expect("lock");
                st.attach_gpu_backend(Box::new(InstrumentedStep3Backend {
                    submit_calls: Arc::clone(&submit_calls),
                    read_calls: Arc::clone(&read_calls),
                    closed_fds: Arc::clone(&closed_fds),
                    guest_mem: guest_mem.clone(),
                    increment_sp: Some(ch_sp),
                    next_submit_result,
                    next_read_err,
                }));
            };
        attach_backend(&env, NvResult::Success, None);

        // Helper: run step1 + step2 only, returning PreparedIpcWriteback so we can assert
        // ZERO backend calls occurred during Step 2!
        let run_step1_step2 = |env: &mut NvTestEnv, req: &[u8; IPC_BUFFER_SIZE]| {
            env.mem.write_raw(TLS_VA.get(), req);
            let precopied = env
                .router
                .step1_precopy(TLS_VA, &mut env.mem)
                .expect("step1");
            env.router
                .step2_dispatch(&mut env.kernel, env.caller, env.session, &precopied)
        };

        // 1. Ioctl2 (inline, B output buffer, plain session):
        let submit_i2 = make_ioctl(b'H', 0x1B, 24, true, true);
        let mut hdr = [0u8; 24];
        put_u32_le(&mut hdr, 8, 2);
        put_u32_le(&mut hdr, 12, SUBMIT_FLAG_FENCE_INCREMENT);
        let mut inl = [0u8; 16];
        put_u64_le(&mut inl, 0, entry0);
        put_u64_le(&mut inl, 8, entry1);
        env.mem.write_raw(BUF_A0_VA, &hdr);
        env.mem.write_raw(BUF_A1_VA, &inl);
        env.mem.write_raw(BUF_B0_VA, &[0u8; 24]);
        let mut raw_i2 = [0u8; 8];
        put_i32_le(&mut raw_i2, 0, gpu_fd);
        put_u32_le(&mut raw_i2, 4, submit_i2);
        let req_i2 = build_cmif_req(
            false,
            &[],
            &[],
            &[
                BufferDescriptorABW {
                    address: BUF_A0_VA,
                    size: 24,
                    flags: 0,
                },
                BufferDescriptorABW {
                    address: BUF_A1_VA,
                    size: 16,
                    flags: 0,
                },
            ],
            &[BufferDescriptorABW {
                address: BUF_B0_VA,
                size: 24,
                flags: 0,
            }],
            &[],
            11,
            &raw_i2,
        );

        let wb_i2 = run_step1_step2(&mut env, &req_i2);
        assert!(wb_i2.pending_gpu_submit.is_some());
        assert!(format!("{wb_i2:?}").contains("PendingGpuSubmit"));
        assert_eq!(
            submit_calls.load(Ordering::SeqCst),
            0,
            "Step 2 must make ZERO backend submit_gpfifo calls"
        );
        assert_eq!(
            read_calls.load(Ordering::SeqCst),
            0,
            "Step 2 must make ZERO backend read_guest_bytes calls"
        );

        let rc_i2 =
            env.router
                .step3_writeback_or_rollback(&mut env.kernel, TLS_VA, &mut env.mem, &wb_i2);
        assert_eq!(rc_i2, ResultCode::SUCCESS);
        assert_eq!(submit_calls.load(Ordering::SeqCst), 1);
        assert_eq!(read_calls.load(Ordering::SeqCst), 0);
        let tls_i2 = env.mem.read_raw(TLS_VA.get(), IPC_BUFFER_SIZE);
        let parsed_i2 = decode_cmif_resp(&tls_i2);
        assert_eq!(parsed_i2.result, ResultCode::SUCCESS);
        assert_eq!(
            get_u32_le(&parsed_i2.raw_out, 0),
            NvResult::Success.as_u32()
        );
        let out_b = env.mem.read_raw(BUF_B0_VA, 24);
        assert_eq!(get_u32_le(&out_b, 12), 0);
        assert_eq!(get_i32_le(&out_b, 16), i32::try_from(ch_sp).expect("sp"));
        assert_eq!(get_u32_le(&out_b, 20), 2);

        // 2. Ioctl1 0x1B (KickoffPb) failure in submit_gpfifo:
        //    Step 2 makes ZERO calls; Step 3 returns error and commits ZERO syncpoints!
        attach_backend(&env, NvResult::BadValue, None);
        let submit_kickoff = make_ioctl(b'H', 0x1B, 24, true, true);
        let mut khdr = [0u8; 24];
        put_u64_le(&mut khdr, 0, 0x8_0000_2000);
        put_u32_le(&mut khdr, 8, 2);
        put_u32_le(&mut khdr, 12, SUBMIT_FLAG_FENCE_INCREMENT);
        put_u32_le(&mut khdr, 20, 0xDEAD_BEEF);
        env.mem.write_raw(BUF_A0_VA, &khdr);
        env.mem.write_raw(BUF_B0_VA, &[0u8; 24]);
        let mut raw_k = [0u8; 8];
        put_i32_le(&mut raw_k, 0, gpu_fd);
        put_u32_le(&mut raw_k, 4, submit_kickoff);
        let req_k = build_cmif_req(
            false,
            &[],
            &[],
            &[BufferDescriptorABW {
                address: BUF_A0_VA,
                size: 24,
                flags: 0,
            }],
            &[BufferDescriptorABW {
                address: BUF_B0_VA,
                size: 24,
                flags: 0,
            }],
            &[],
            1,
            &raw_k,
        );

        let wb_fail = run_step1_step2(&mut env, &req_k);
        assert!(wb_fail.pending_gpu_submit.is_some());
        assert_eq!(submit_calls.load(Ordering::SeqCst), 1);
        assert_eq!(read_calls.load(Ordering::SeqCst), 0);

        let rc_fail =
            env.router
                .step3_writeback_or_rollback(&mut env.kernel, TLS_VA, &mut env.mem, &wb_fail);
        assert_eq!(rc_fail, ResultCode::SUCCESS);
        assert_eq!(read_calls.load(Ordering::SeqCst), 1);
        assert_eq!(submit_calls.load(Ordering::SeqCst), 2);
        let tls_fail = env.mem.read_raw(TLS_VA.get(), IPC_BUFFER_SIZE);
        let parsed_fail = decode_cmif_resp(&tls_fail);
        assert_eq!(
            get_u32_le(&parsed_fail.raw_out, 0),
            NvResult::BadValue.as_u32()
        );
        // Output header must remain unmodified (no success fence) and syncpoint must stay at 3!
        let out_b_fail = env.mem.read_raw(BUF_B0_VA, 24);
        assert_eq!(get_u32_le(&out_b_fail, 20), 0xDEAD_BEEF);
        {
            let st = env.state.lock().expect("lock");
            assert_eq!(st.syncpoints().slot(ch_sp).expect("slot").max_val, 3);
            assert_eq!(st.gpfifo_submits_rejected(), 1);
            assert_eq!(st.gpfifo_entries_rejected(), 2);
        }

        // 3. Ioctl1 0x1B (KickoffPb) failure in read_guest_bytes:
        attach_backend(&env, NvResult::Success, Some(NvResult::InvalidAddress));
        let wb_rerr = run_step1_step2(&mut env, &req_k);
        assert_eq!(read_calls.load(Ordering::SeqCst), 1);
        assert_eq!(submit_calls.load(Ordering::SeqCst), 2);

        let rc_rerr =
            env.router
                .step3_writeback_or_rollback(&mut env.kernel, TLS_VA, &mut env.mem, &wb_rerr);
        assert_eq!(rc_rerr, ResultCode::SUCCESS);
        assert_eq!(read_calls.load(Ordering::SeqCst), 2);
        assert_eq!(submit_calls.load(Ordering::SeqCst), 2);
        let tls_rerr = env.mem.read_raw(TLS_VA.get(), IPC_BUFFER_SIZE);
        let parsed_rerr = decode_cmif_resp(&tls_rerr);
        assert_eq!(
            get_u32_le(&parsed_rerr.raw_out, 0),
            NvResult::InvalidAddress.as_u32()
        );
        {
            let st = env.state.lock().expect("lock");
            assert_eq!(st.syncpoints().slot(ch_sp).expect("slot").max_val, 3);
            assert_eq!(st.gpfifo_submits_rejected(), 2);
            assert_eq!(st.gpfifo_entries_rejected(), 4);
        }

        // 4. Ioctl1 0x1B (KickoffPb) success over a CMIF Domain session with C output buffer:
        attach_backend(&env, NvResult::Success, None);
        let mut convert_req = [0u8; IPC_BUFFER_SIZE];
        let conv_hdr = CommandHeader {
            command_type: CommandType::Control,
            num_buf_x: 0,
            num_buf_a: 0,
            num_buf_b: 0,
            num_buf_w: 0,
            data_words: 8,
            c_descriptor_flags: BufferCFlags::Disabled,
            enable_handle_descriptor: false,
        };
        let [cw0, cw1] = conv_hdr.encode();
        convert_req[0..4].copy_from_slice(&cw0.to_le_bytes());
        convert_req[4..8].copy_from_slice(&cw1.to_le_bytes());
        convert_req[16..20].copy_from_slice(&CMIF_IN_MAGIC.to_le_bytes());
        convert_req[24..28].copy_from_slice(&0u32.to_le_bytes()); // Control cmd 0
        let conv_resp = send_cmif(
            &mut env.router,
            &mut env.kernel,
            env.caller,
            env.session,
            &mut env.mem,
            &convert_req,
        );
        assert_eq!(conv_resp.result, ResultCode::SUCCESS);

        env.mem.write_raw(BUF_A0_VA, &khdr);
        env.mem.write_raw(BUF_C0_VA, &[0u8; 24]);
        let mut words = vec![0u32, 0u32];
        let a_desc = BufferDescriptorABW {
            address: BUF_A0_VA,
            size: 24,
            flags: 0,
        };
        words.extend_from_slice(&a_desc.encode());
        let raw_start = words.len();
        let pad_words =
            (CMIF_ALIGNMENT_WORDS - (raw_start % CMIF_ALIGNMENT_WORDS)) % CMIF_ALIGNMENT_WORDS;
        words.extend(std::iter::repeat_n(0u32, pad_words));
        // CmifDomainInHeader (16 bytes): cmd=SendMessage(1), num_in_objs=0, data_len=24, obj_id=1.
        let data_len: u16 = 16 + 8; // CmifInHeader(16) + raw_k(8)
        words.push(1u32 | (u32::from(data_len) << 16));
        words.push(1u32); // object_id = 1 (root)
        words.push(0u32);
        words.push(0u32);
        // CmifInHeader (16 bytes) + raw_k (8 bytes)
        words.push(CMIF_IN_MAGIC);
        words.push(0u32);
        words.push(1u32); // cmd_id = 1 (Ioctl)
        words.push(0u32);
        words.push(u32::from_le_bytes(raw_k[0..4].try_into().expect("u32")));
        words.push(u32::from_le_bytes(raw_k[4..8].try_into().expect("u32")));
        let post_pad = CMIF_ALIGNMENT_WORDS.saturating_sub(pad_words);
        words.extend(std::iter::repeat_n(0u32, post_pad));
        let data_words = u16::try_from(words.len().saturating_sub(raw_start)).expect("words");
        let c_desc = BufferDescriptorC {
            address: BUF_C0_VA,
            size: 24,
        };
        words.extend_from_slice(&c_desc.encode());
        let dom_hdr = CommandHeader {
            command_type: CommandType::Request,
            num_buf_x: 0,
            num_buf_a: 1,
            num_buf_b: 0,
            num_buf_w: 0,
            data_words,
            c_descriptor_flags: BufferCFlags::Single,
            enable_handle_descriptor: false,
        };
        let [dw0, dw1] = dom_hdr.encode();
        words[0] = dw0;
        words[1] = dw1;
        let mut req_domain_c = [0u8; IPC_BUFFER_SIZE];
        for (i, &w) in words.iter().enumerate() {
            req_domain_c[i * 4..i * 4 + 4].copy_from_slice(&w.to_le_bytes());
        }

        let wb_dom = run_step1_step2(&mut env, &req_domain_c);
        assert!(
            wb_dom
                .pending_gpu_submit
                .as_ref()
                .is_some_and(|s| s.is_domain)
        );
        assert_eq!(read_calls.load(Ordering::SeqCst), 2);
        assert_eq!(submit_calls.load(Ordering::SeqCst), 2);

        let rc_dom =
            env.router
                .step3_writeback_or_rollback(&mut env.kernel, TLS_VA, &mut env.mem, &wb_dom);
        assert_eq!(rc_dom, ResultCode::SUCCESS);
        assert_eq!(read_calls.load(Ordering::SeqCst), 3);
        assert_eq!(submit_calls.load(Ordering::SeqCst), 3);
        let tls_dom = env.mem.read_raw(TLS_VA.get(), IPC_BUFFER_SIZE);
        // Domain response: 8-byte header + 8-byte pad = offset 16; CmifDomainOutHeader (16B) at
        // 16..32; CmifOutHeader (16B: SFCO at 32..36, ResultCode at 40..44); raw_out (NvResult) at 48..52.
        assert_eq!(get_u32_le(&tls_dom, 32), 0x4F43_4653); // SFCO
        assert_eq!(get_u32_le(&tls_dom, 40), ResultCode::SUCCESS.raw());
        assert_eq!(get_u32_le(&tls_dom, 48), NvResult::Success.as_u32());
        let out_c = env.mem.read_raw(BUF_C0_VA, 24);
        assert_eq!(get_u32_le(&out_c, 12), 0);
        assert_eq!(get_i32_le(&out_c, 16), i32::try_from(ch_sp).expect("sp"));
        assert_eq!(get_u32_le(&out_c, 20), 5); // 2 + 1 (undeclared, by the commands) + 2
    }

    fn encode_ch_cmd(mode: u32, offset: u32, value: u32) -> u32 {
        (mode << 28) | ((offset & 0x0FFF) << 16) | (value & 0xFFFF)
    }

    fn words_to_le_bytes(words: &[u32]) -> Vec<u8> {
        let mut out = Vec::with_capacity(words.len().saturating_mul(4));
        for &w in words {
            out.extend_from_slice(&w.to_le_bytes());
        }
        out
    }

    fn push_thi_method(words: &mut Vec<u32>, dev_method: u32, arg: u32) {
        // Incrementing write of 2 words starting at THI_METHOD_SET_METHOD0 (0x10 -> 0x11)
        words.push(encode_ch_cmd(1, THI_METHOD_SET_METHOD0, 2));
        words.push(dev_method);
        words.push(arg);
    }

    struct RecordingNvdecSink {
        requests: Arc<Mutex<Vec<NvdecDecodeRequest>>>,
    }

    impl NvdecVideoSink for RecordingNvdecSink {
        fn decode_frame(
            &mut self,
            req: &NvdecDecodeRequest,
            _mem: &mut dyn crate::services::nvdec::NvdecMemoryAccess,
        ) -> Result<crate::services::nvdec::NvdecDecodedFrame, crate::services::nvdec::NvdecError>
        {
            self.requests
                .lock()
                .expect("recording sink lock")
                .push(*req);
            Ok(crate::services::nvdec::NvdecDecodedFrame {
                width: 2,
                height: 2,
                luma: vec![16; 4],
                chroma: vec![128; 2],
            })
        }
    }

    #[test]
    fn multimedia_devices_open_ioctls_map_unmap_and_close() {
        let state = Arc::new(Mutex::new(NvDrvState::new()));
        let mut s = state.lock().expect("lock");

        let nvmap_fd = s.open_device("/dev/nvmap").expect("open nvmap");
        let nvdec_fd = s.open_device("/dev/nvhost-nvdec").expect("open nvdec");
        let secondary_nvdec_fd = s.open_device("/dev/nvhost-nvdec1").expect("open nvdec1");
        let vic_fd = s.open_device("/dev/nvhost-vic").expect("open vic");
        assert_eq!(s.syncpoints().allocated_count(), 3);
        assert_eq!(
            s.validate_query_event(nvdec_fd, 0),
            Err(NvResult::BadParameter)
        );

        // Create & allocate an nvmap handle for MAP_BUFFER / UNMAP_BUFFER
        let mut out8 = [0u8; 8];
        let mut create_in = [0u8; 8];
        put_u32_le(&mut create_in, 0, 0x2000);
        let io_create = Ioctl::decode((3u32 << 30) | (8u32 << 16) | (0x01u32 << 8) | 0x01);
        assert_eq!(
            s.dispatch_ioctl1(&state, nvmap_fd, io_create, &create_in, &mut out8, 0)
                .0,
            NvResult::Success
        );
        let handle = get_u32_le(&out8, 4);

        // SET_NVMAP_FD, SET_TIMEOUT (both group 0x00 cmd 0x07 and group 'H' cmd 0x03)
        let mut fd_in = [0u8; 4];
        put_i32_le(&mut fd_in, 0, nvmap_fd);
        let mut out4 = [0u8; 4];
        let io_set_nvmap =
            Ioctl::decode((1u32 << 30) | (4u32 << 16) | (u32::from(b'H') << 8) | 0x01);
        assert_eq!(
            s.dispatch_ioctl1(&state, nvdec_fd, io_set_nvmap, &fd_in, &mut out4, 0)
                .0,
            NvResult::Success
        );

        let mut timeout_in = [0u8; 4];
        put_u32_le(&mut timeout_in, 0, 5000);
        let io_timeout_00 = Ioctl::decode((1u32 << 30) | (4u32 << 16) | 0x07);
        let io_timeout_h =
            Ioctl::decode((1u32 << 30) | (4u32 << 16) | (u32::from(b'H') << 8) | 0x03);
        assert_eq!(
            s.dispatch_ioctl1(&state, nvdec_fd, io_timeout_00, &timeout_in, &mut out4, 0)
                .0,
            NvResult::Success
        );
        assert_eq!(
            s.dispatch_ioctl1(&state, vic_fd, io_timeout_h, &timeout_in, &mut out4, 0)
                .0,
            NvResult::Success
        );

        // GET_SYNCPOINT & GET_WAITBASE
        let io_get_sp = Ioctl::decode((3u32 << 30) | (8u32 << 16) | 0x02);
        let io_get_wb = Ioctl::decode((3u32 << 30) | (8u32 << 16) | 0x03);
        let mut sp_out = [0u8; 8];
        assert_eq!(
            s.dispatch_ioctl1(&state, nvdec_fd, io_get_sp, &[0u8; 8], &mut sp_out, 0)
                .0,
            NvResult::Success
        );
        let nvdec_sp = get_u32_le(&sp_out, 4);
        assert_ne!(nvdec_sp, 0);
        let mut wb_out = [0xFFu8; 8];
        assert_eq!(
            s.dispatch_ioctl1(&state, nvdec_fd, io_get_wb, &[0u8; 8], &mut wb_out, 0)
                .0,
            NvResult::Success
        );
        assert_eq!(get_u32_le(&wb_out, 4), 0);

        // GET_CLK_RATE succeeds on nvdec & nvdec1, NotImplemented on vic
        let io_clk = Ioctl::decode((3u32 << 30) | (8u32 << 16) | 0x23);
        let mut clk_out = [0xFFu8; 8];
        assert_eq!(
            s.dispatch_ioctl1(&state, nvdec_fd, io_clk, &[0u8; 8], &mut clk_out, 0)
                .0,
            NvResult::Success
        );
        assert_eq!(get_u32_le(&clk_out, 0), NVDEC_NOMINAL_CLK_RATE_HZ);
        assert_eq!(
            s.dispatch_ioctl1(
                &state,
                secondary_nvdec_fd,
                io_clk,
                &[0u8; 8],
                &mut clk_out,
                0
            )
            .0,
            NvResult::Success
        );
        assert_eq!(
            s.dispatch_ioctl1(&state, vic_fd, io_clk, &[0u8; 8], &mut clk_out, 0)
                .0,
            NvResult::NotImplemented
        );

        // ALLOC_GPFIFO_EX2 succeeds once, AlreadyAllocated on second call
        let io_alloc_gp =
            Ioctl::decode((3u32 << 30) | (32u32 << 16) | (u32::from(b'H') << 8) | 0x1A);
        let mut gp_out = [0u8; 32];
        assert_eq!(
            s.dispatch_ioctl1(&state, nvdec_fd, io_alloc_gp, &[0u8; 32], &mut gp_out, 0)
                .0,
            NvResult::Success
        );
        assert_eq!(
            get_i32_le(&gp_out, 12),
            i32::try_from(nvdec_sp).expect("sp")
        );
        assert_eq!(
            s.dispatch_ioctl1(&state, nvdec_fd, io_alloc_gp, &[0u8; 32], &mut gp_out, 0)
                .0,
            NvResult::AlreadyAllocated
        );

        // MAP_BUFFER pins handle and returns deterministic IOVA; re-mapping reuses same IOVA; UNMAP_BUFFER unpins
        let mut map_in = vec![0u8; 20];
        put_u32_le(&mut map_in, 0, 1);
        put_u32_le(&mut map_in, 12, handle);
        let mut map_out = vec![0u8; 20];
        let io_map = Ioctl::decode((3u32 << 30) | (20u32 << 16) | 0x09);
        let io_unmap = Ioctl::decode((3u32 << 30) | (20u32 << 16) | 0x0A);
        assert_eq!(
            s.dispatch_ioctl1(&state, nvdec_fd, io_map, &map_in, &mut map_out, 0)
                .0,
            NvResult::Success
        );
        let iova1 = get_u32_le(&map_out, 16);
        assert_eq!(iova1, MULTIMEDIA_IOVA_BASE);
        assert_eq!(s.nvmap().get(handle).expect("handle").pins, 1);
        assert_eq!(
            s.dispatch_ioctl1(&state, nvdec_fd, io_map, &map_in, &mut map_out, 0)
                .0,
            NvResult::Success
        );
        assert_eq!(get_u32_le(&map_out, 16), iova1);
        assert_eq!(s.nvmap().get(handle).expect("handle").pins, 1);
        assert_eq!(
            s.dispatch_ioctl1(&state, nvdec_fd, io_unmap, &map_in, &mut map_out, 0)
                .0,
            NvResult::Success
        );
        assert_eq!(get_u32_le(&map_out, 16), 0);
        assert_eq!(s.nvmap().get(handle).expect("handle").pins, 0);

        // Map on vic_fd then close vic_fd -> auto-unpins handle and frees syncpoint
        assert_eq!(
            s.dispatch_ioctl1(&state, vic_fd, io_map, &map_in, &mut map_out, 0)
                .0,
            NvResult::Success
        );
        assert_eq!(s.nvmap().get(handle).expect("handle").pins, 1);
        assert_eq!(s.close_fd(vic_fd).0, NvResult::Success);
        assert_eq!(s.nvmap().get(handle).expect("handle").pins, 0);
        assert_eq!(s.syncpoints().allocated_count(), 2);
    }

    #[test]
    fn nvdec_submit_decodes_methods_and_invokes_sink() {
        let state = Arc::new(Mutex::new(NvDrvState::new()));
        let recorded = Arc::new(Mutex::new(Vec::new()));
        let mut s = state.lock().expect("lock");
        let nvdec_fd = s.open_device("/dev/nvhost-nvdec").expect("open nvdec");
        assert_eq!(s.nvdec_submits(), 0);
        assert_eq!(s.vic_submits(), 0);
        assert_eq!(s.nvdec_errors(), 0);

        // Build NVDEC THI command stream: SET_APPLICATION_ID(H264=3), SET_CONTROL_PARAMS,
        // SET_PICTURE_INFO_OFFSET, SET_IN_BUF_BASE_OFFSET, LUMA, CHROMA, EXECUTE, INC_SYNCPT
        let mut nvdec_words = Vec::new();
        nvdec_words.push(encode_ch_cmd(0, 0, 0xF0 << 6)); // SetClass NvDec
        push_thi_method(&mut nvdec_words, nvdec_method::SET_APPLICATION_ID, 0x3);
        push_thi_method(&mut nvdec_words, nvdec_method::SET_CONTROL_PARAMS, 0x2003);
        push_thi_method(
            &mut nvdec_words,
            nvdec_method::SET_PICTURE_INFO_OFFSET,
            0x10,
        );
        push_thi_method(&mut nvdec_words, nvdec_method::SET_IN_BUF_BASE_OFFSET, 0x20);
        push_thi_method(
            &mut nvdec_words,
            nvdec_method::SET_OUTPUT_SURFACE_LUMA_OFFSET,
            0x30,
        );
        push_thi_method(
            &mut nvdec_words,
            nvdec_method::SET_OUTPUT_SURFACE_CHROMA_OFFSET,
            0x40,
        );
        push_thi_method(&mut nvdec_words, nvdec_method::EXECUTE, 0x1);
        let nvdec_cmd_bytes = words_to_le_bytes(&nvdec_words);

        // Default FailClosedNvdecSink must reject EXECUTE with NotSupported and increment nvdec_errors
        let io_submit_gp =
            Ioctl::decode((3u32 << 30) | (24u32 << 16) | (u32::from(b'H') << 8) | 0x1B);
        let mut gp_in = [0u8; 24];
        put_u32_le(&mut gp_in, 12, SUBMIT_FLAG_FENCE_INCREMENT);
        let mut gp_out = [0u8; 24];
        assert_eq!(
            s.dispatch_ioctl2(
                &state,
                nvdec_fd,
                io_submit_gp,
                &gp_in,
                &nvdec_cmd_bytes,
                &mut gp_out,
                0
            )
            .0,
            NvResult::NotSupported
        );
        assert_eq!(s.nvdec_submits(), 1);
        assert_eq!(s.nvdec_errors(), 1);

        // Attach RecordingNvdecSink -> succeeds, captures exact shifted offsets, increments syncpoint
        s.set_nvdec_sink(Box::new(RecordingNvdecSink {
            requests: Arc::clone(&recorded),
        }));
        assert_eq!(
            s.dispatch_ioctl2(
                &state,
                nvdec_fd,
                io_submit_gp,
                &gp_in,
                &nvdec_cmd_bytes,
                &mut gp_out,
                0
            )
            .0,
            NvResult::Success
        );
        assert_eq!(s.nvdec_submits(), 2);
        assert_eq!(s.nvdec_errors(), 1);
        assert_eq!(get_u32_le(&gp_out, 20), 2); // SUBMIT_FLAG_FENCE_INCREMENT adds 2
        let reqs = recorded.lock().expect("recorded");
        assert_eq!(reqs.len(), 1);
        assert_eq!(
            reqs[0],
            NvdecDecodeRequest {
                application_id: 0x3,
                codec: Some(NvdecCodecId::H264),
                control_params: 0x2003,
                in_buf_offset: 0x2000,
                pic_info_offset: 0x1000,
                luma_out_offset: 0x3000,
                chroma_out_offset: 0x4000,
            }
        );
        drop(reqs);

        // SUBMIT_GPFIFO with flags=0 and fence_val_in=5 must add 0; SUBMIT_FLAG_INCREMENT_VALUE adds 5
        let mut gp_zero = [0u8; 24];
        put_u32_le(&mut gp_zero, 20, 5);
        assert_eq!(
            s.dispatch_ioctl2(
                &state,
                nvdec_fd,
                io_submit_gp,
                &gp_zero,
                &[],
                &mut gp_out,
                0
            )
            .0,
            NvResult::Success
        );
        assert_eq!(get_u32_le(&gp_out, 20), 2);
        let mut gp_inc_val = [0u8; 24];
        put_u32_le(&mut gp_inc_val, 12, SUBMIT_FLAG_INCREMENT_VALUE);
        put_u32_le(&mut gp_inc_val, 20, 5);
        assert_eq!(
            s.dispatch_ioctl2(
                &state,
                nvdec_fd,
                io_submit_gp,
                &gp_inc_val,
                &[],
                &mut gp_out,
                0
            )
            .0,
            NvResult::Success
        );
        assert_eq!(get_u32_le(&gp_out, 20), 7);
    }

    struct RecordingVicSink {
        requests: Arc<Mutex<Vec<VicExecuteRequest>>>,
    }

    impl VicVideoSink for RecordingVicSink {
        fn execute_compose(
            &mut self,
            req: &VicExecuteRequest,
            _mem: &mut dyn crate::services::nvdec::NvdecMemoryAccess,
        ) -> Result<(), crate::services::nvdec::NvdecError> {
            self.requests
                .lock()
                .expect("recording vic sink lock")
                .push(*req);
            Ok(())
        }
    }

    #[test]
    fn vic_submit_decodes_methods_and_increments_syncpoint() {
        let state = Arc::new(Mutex::new(NvDrvState::new()));
        let recorded = Arc::new(Mutex::new(Vec::new()));
        let mut s = state.lock().expect("lock");
        let vic_fd = s.open_device("/dev/nvhost-vic").expect("open vic");
        assert_eq!(s.vic_submits(), 0);
        assert_eq!(s.vic_errors(), 0);

        // Build VIC command stream using Mask (mode 3), NonIncrementing (mode 2), and Immediate (mode 4)
        let io_get_sp = Ioctl::decode((3u32 << 30) | (8u32 << 16) | 0x02);
        let mut sp_out = [0u8; 8];
        assert_eq!(
            s.dispatch_ioctl1(&state, vic_fd, io_get_sp, &[0u8; 8], &mut sp_out, 0)
                .0,
            NvResult::Success
        );
        let vic_sp = get_u32_le(&sp_out, 4);

        let mut vic_words = Vec::new();
        // Mask write to THI_METHOD_SET_METHOD0 (bit 0) and THI_METHOD_SET_METHOD1 (bit 1)
        vic_words.push(encode_ch_cmd(3, THI_METHOD_SET_METHOD0, 0b11));
        vic_words.push(vic_method::SET_CONFIG_STRUCT_OFFSET);
        vic_words.push(0x50);
        push_thi_method(
            &mut vic_words,
            vic_method::SET_OUTPUT_SURFACE_LUMA_OFFSET,
            0x60,
        );
        push_thi_method(
            &mut vic_words,
            vic_method::SET_OUTPUT_SURFACE_CHROMA_U_OFFSET,
            0x70,
        );
        push_thi_method(
            &mut vic_words,
            vic_method::SET_OUTPUT_SURFACE_CHROMA_V_OFFSET,
            0x80,
        );
        push_thi_method(&mut vic_words, vic_method::SET_CONTROL_PARAMS, 0x1);
        // NonIncrementing write to SET_METHOD0 then SET_METHOD1(EXECUTE)
        vic_words.push(encode_ch_cmd(2, THI_METHOD_SET_METHOD0, 1));
        vic_words.push(vic_method::EXECUTE);
        vic_words.push(encode_ch_cmd(2, THI_METHOD_SET_METHOD1, 1));
        vic_words.push(0x1);
        // Immediate IncSyncpt on vic_sp
        vic_words.push(encode_ch_cmd(4, THI_METHOD_INC_SYNCPT, vic_sp));
        let vic_cmd_bytes = words_to_le_bytes(&vic_words);

        // Submit via Host1x ioctl2 (group 0x00, cmd 0x01) with 1 SyncptIncr (+3) and 1 fence slot
        let mut submit_in = vec![0u8; 16 + 20 + 4];
        put_u32_le(&mut submit_in, 8, 1); // syncpoint_count = 1
        put_u32_le(&mut submit_in, 12, 1); // fence_count = 1
        put_u32_le(&mut submit_in, 16, vic_sp);
        put_u32_le(&mut submit_in, 20, 3); // increments = 3
        let mut submit_out = vec![0u8; submit_in.len()];
        let io_submit = Ioctl::decode((3u32 << 30) | (40u32 << 16) | 0x01);

        // Default FailClosedVicSink must reject EXECUTE with NotSupported without advancing syncpoint
        assert_eq!(
            s.dispatch_ioctl2(
                &state,
                vic_fd,
                io_submit,
                &submit_in,
                &vic_cmd_bytes,
                &mut submit_out,
                0
            )
            .0,
            NvResult::NotSupported
        );
        assert_eq!(s.vic_submits(), 0);
        assert_eq!(s.vic_errors(), 1);
        assert_eq!(s.syncpoints().slot(vic_sp).expect("vic_sp").min_val, 0);

        // Attach RecordingVicSink -> succeeds, captures VicExecuteRequest, increments syncpoints
        s.set_vic_sink(Box::new(RecordingVicSink {
            requests: Arc::clone(&recorded),
        }));
        assert_eq!(
            s.dispatch_ioctl2(
                &state,
                vic_fd,
                io_submit,
                &submit_in,
                &vic_cmd_bytes,
                &mut submit_out,
                0
            )
            .0,
            NvResult::Success
        );
        assert_eq!(s.vic_submits(), 1);
        assert_eq!(s.vic_errors(), 1);
        // Real Tegra Host1x semantics: SyncptIncr reserves threshold (+3), command buffer
        // Immediate THI IncSyncpt completes 1 of those increments, and synchronous completion
        // brings min_val to max_val (= 3) without double-counting.
        assert_eq!(get_u32_le(&submit_out, 36), 3);
        assert_eq!(s.syncpoints().slot(vic_sp).expect("vic_sp").min_val, 3);
        let reqs = recorded.lock().expect("vic recorded");
        assert_eq!(reqs.len(), 1);
        assert_eq!(
            reqs[0],
            VicExecuteRequest {
                control_params: 0x1,
                config_struct_offset: 0x5000,
                output_luma_offset: 0x6000,
                output_chroma_u_offset: 0x7000,
                output_chroma_v_offset: 0x8000,
            }
        );
    }

    #[test]
    fn multimedia_devices_fail_closed_on_malformed_ioctls_and_commands() {
        let state = Arc::new(Mutex::new(NvDrvState::new()));
        let mut s = state.lock().expect("lock");
        let nvdec_fd = s.open_device("/dev/nvhost-nvdec").expect("open nvdec");

        let mut out = [0u8; 64];
        let io_map = Ioctl::decode((3u32 << 30) | (20u32 << 16) | 0x09);
        let io_unmap = Ioctl::decode((3u32 << 30) | (20u32 << 16) | 0x0A);
        let io_submit = Ioctl::decode((3u32 << 30) | (16u32 << 16) | 0x01);
        let io_submit_gp =
            Ioctl::decode((3u32 << 30) | (24u32 << 16) | (u32::from(b'H') << 8) | 0x08);
        let io_unknown = Ioctl::decode((3u32 << 30) | (8u32 << 16) | 0x7F);

        // Truncated MAP_BUFFER / UNMAP_BUFFER / SUBMIT / SUBMIT_GPFIFO
        assert_eq!(
            s.dispatch_ioctl1(&state, nvdec_fd, io_map, &[0u8; 8], &mut out, 0)
                .0,
            NvResult::InvalidSize
        );
        assert_eq!(
            s.dispatch_ioctl1(&state, nvdec_fd, io_unmap, &[0u8; 8], &mut out, 0)
                .0,
            NvResult::InvalidSize
        );
        assert_eq!(
            s.dispatch_ioctl1(&state, nvdec_fd, io_submit, &[0u8; 8], &mut out, 0)
                .0,
            NvResult::InvalidSize
        );
        assert_eq!(
            s.dispatch_ioctl1(&state, nvdec_fd, io_submit_gp, &[0u8; 12], &mut out, 0)
                .0,
            NvResult::InvalidSize
        );
        assert_eq!(
            s.dispatch_ioctl1(&state, nvdec_fd, io_unknown, &[0u8; 8], &mut out, 0)
                .0,
            NvResult::NotImplemented
        );
        assert_eq!(
            s.dispatch_ioctl2(&state, nvdec_fd, io_unknown, &[0u8; 8], &[], &mut out, 0)
                .0,
            NvResult::NotImplemented
        );
        assert_eq!(
            s.dispatch_ioctl3(nvdec_fd, io_unknown, &[0u8; 8], &mut out, &mut [])
                .0,
            NvResult::NotImplemented
        );

        // MAP_BUFFER with unknown handle and with num_entries > cap
        let mut bad_map = vec![0u8; 20];
        put_u32_le(&mut bad_map, 0, 1);
        put_u32_le(&mut bad_map, 12, 999);
        assert_eq!(
            s.dispatch_ioctl1(&state, nvdec_fd, io_map, &bad_map, &mut out, 0)
                .0,
            NvResult::BadValue
        );
        put_u32_le(&mut bad_map, 0, 65);
        assert_eq!(
            s.dispatch_ioctl1(&state, nvdec_fd, io_map, &bad_map, &mut out, 0)
                .0,
            NvResult::BadValue
        );

        // SUBMIT with out-of-range syncpoint ID fails closed without mutating syncpoints
        let mut bad_submit = vec![0u8; 16 + 20];
        put_u32_le(&mut bad_submit, 8, 1);
        put_u32_le(&mut bad_submit, 16, 250); // >= MAX_SYNCPOINTS (192)
        put_u32_le(&mut bad_submit, 20, 1);
        assert_eq!(
            s.dispatch_ioctl1(&state, nvdec_fd, io_submit, &bad_submit, &mut out, 0)
                .0,
            NvResult::BadValue
        );

        // Bad command stream: unaligned bytes, unknown mode (mode 7), truncated count, bad IncSyncpt ID
        let gp_in = [0u8; 24];
        assert_eq!(
            s.dispatch_ioctl2(
                &state,
                nvdec_fd,
                io_submit_gp,
                &gp_in,
                &[1, 2, 3],
                &mut out,
                0
            )
            .0,
            NvResult::InvalidSize
        );
        let bad_mode = words_to_le_bytes(&[encode_ch_cmd(7, 0, 0)]);
        assert_eq!(
            s.dispatch_ioctl2(
                &state,
                nvdec_fd,
                io_submit_gp,
                &gp_in,
                &bad_mode,
                &mut out,
                0
            )
            .0,
            NvResult::BadValue
        );
        let truncated_cmd = words_to_le_bytes(&[encode_ch_cmd(1, THI_METHOD_SET_METHOD0, 2), 0x80]);
        assert_eq!(
            s.dispatch_ioctl2(
                &state,
                nvdec_fd,
                io_submit_gp,
                &gp_in,
                &truncated_cmd,
                &mut out,
                0
            )
            .0,
            NvResult::InvalidSize
        );
        let bad_syncpt = words_to_le_bytes(&[encode_ch_cmd(4, THI_METHOD_INC_SYNCPT, 250)]);
        assert_eq!(
            s.dispatch_ioctl2(
                &state,
                nvdec_fd,
                io_submit_gp,
                &gp_in,
                &bad_syncpt,
                &mut out,
                0
            )
            .0,
            NvResult::BadValue
        );
    }

    #[test]
    fn multimedia_ioctl_exact_boundary_caps_and_trailing_lengths() {
        let state = Arc::new(Mutex::new(NvDrvState::new()));
        let mut s = state.lock().expect("lock");
        let nvmap_fd = s.open_device("/dev/nvmap").expect("open nvmap");
        let nvdec_fd = s.open_device("/dev/nvhost-nvdec").expect("open nvdec");

        let mut create_in = [0u8; 8];
        put_u32_le(&mut create_in, 0, 0x1000);
        let mut create_out = [0u8; 8];
        let io_create = Ioctl::decode((3u32 << 30) | (8u32 << 16) | (0x01u32 << 8) | 0x01);
        assert_eq!(
            s.dispatch_ioctl1(&state, nvmap_fd, io_create, &create_in, &mut create_out, 0)
                .0,
            NvResult::Success
        );
        let handle = get_u32_le(&create_out, 4);

        let io_map = Ioctl::decode((3u32 << 30) | (12u32 << 16) | 0x09);
        let io_unmap = Ioctl::decode((3u32 << 30) | (12u32 << 16) | 0x0A);
        let io_submit = Ioctl::decode((3u32 << 30) | (16u32 << 16) | 0x01);

        // Exact 12-byte MAP/UNMAP (num_entries=0) and 11-byte rejection; oversized buffer (> needed)
        let mut out_big = vec![0u8; 600];
        assert_eq!(
            s.dispatch_ioctl1(&state, nvdec_fd, io_map, &[0u8; 11], &mut out_big, 0)
                .0,
            NvResult::InvalidSize
        );
        assert_eq!(
            s.dispatch_ioctl1(&state, nvdec_fd, io_map, &[0u8; 12], &mut out_big, 0)
                .0,
            NvResult::Success
        );
        assert_eq!(
            s.dispatch_ioctl1(&state, nvdec_fd, io_map, &[0u8; 16], &mut out_big, 0)
                .0,
            NvResult::Success
        );
        assert_eq!(
            s.dispatch_ioctl1(&state, nvdec_fd, io_unmap, &[0u8; 11], &mut out_big, 0)
                .0,
            NvResult::InvalidSize
        );
        assert_eq!(
            s.dispatch_ioctl1(&state, nvdec_fd, io_unmap, &[0u8; 12], &mut out_big, 0)
                .0,
            NvResult::Success
        );
        assert_eq!(
            s.dispatch_ioctl1(&state, nvdec_fd, io_unmap, &[0u8; 16], &mut out_big, 0)
                .0,
            NvResult::Success
        );

        // Exact MAX_MULTIMEDIA_MAP_ENTRIES (64) succeeds for MAP & UNMAP; 65 fails with BadValue
        let mut map64 = vec![0u8; 12 + 64 * 8];
        put_u32_le(&mut map64, 0, 64);
        for idx in 0..64usize {
            put_u32_le(
                &mut map64,
                12usize.saturating_add(idx.saturating_mul(8)),
                handle,
            );
        }
        assert_eq!(
            s.dispatch_ioctl1(&state, nvdec_fd, io_map, &map64, &mut out_big, 0)
                .0,
            NvResult::Success
        );
        assert_eq!(
            s.dispatch_ioctl1(&state, nvdec_fd, io_unmap, &map64, &mut out_big, 0)
                .0,
            NvResult::Success
        );
        let mut unmap65 = vec![0u8; 12];
        put_u32_le(&mut unmap65, 0, 65);
        assert_eq!(
            s.dispatch_ioctl1(&state, nvdec_fd, io_unmap, &unmap65, &mut out_big, 0)
                .0,
            NvResult::BadValue
        );

        // Exact 16-byte SUBMIT (0,0,0,0), 15-byte rejection, oversized 20-byte SUBMIT
        assert_eq!(
            s.dispatch_ioctl1(&state, nvdec_fd, io_submit, &[0u8; 15], &mut out_big, 0)
                .0,
            NvResult::InvalidSize
        );
        assert_eq!(
            s.dispatch_ioctl1(&state, nvdec_fd, io_submit, &[0u8; 16], &mut out_big, 0)
                .0,
            NvResult::Success
        );
        assert_eq!(
            s.dispatch_ioctl1(&state, nvdec_fd, io_submit, &[0u8; 20], &mut out_big, 0)
                .0,
            NvResult::Success
        );

        // Each of the 4 SUBMIT count fields at exact cap (64) passes cap check (cmd_buf_count=64
        // with zero/invalid nvmap handles fails closed with InvalidState), and at 65 fails individually with BadValue
        let caps = [
            (0usize, 16 + 64 * 12, NvResult::InvalidState),
            (4usize, 16 + 64 * 20, NvResult::Success),
            (8usize, 16 + 64 * 20, NvResult::Success),
            (12usize, 16 + 64 * 4, NvResult::Success),
        ];
        for (field_off, buf_len, expected_at_cap) in caps {
            let mut ok_buf = vec![0u8; buf_len];
            put_u32_le(&mut ok_buf, field_off, 64);
            let mut ok_out = vec![0u8; buf_len];
            assert_eq!(
                s.dispatch_ioctl1(&state, nvdec_fd, io_submit, &ok_buf, &mut ok_out, 0)
                    .0,
                expected_at_cap
            );
            let mut bad_buf = vec![0u8; 16];
            put_u32_le(&mut bad_buf, field_off, 65);
            assert_eq!(
                s.dispatch_ioctl1(&state, nvdec_fd, io_submit, &bad_buf, &mut ok_out, 0)
                    .0,
                NvResult::BadValue
            );
        }

        // syncpt_count=1, fence_count=0 must NOT write past fence_off (sentinel stays untouched)
        let mut sub_no_fence = vec![0u8; 16 + 20];
        put_u32_le(&mut sub_no_fence, 8, 1);
        put_u32_le(&mut sub_no_fence, 16, 1);
        put_u32_le(&mut sub_no_fence, 20, 1);
        let mut out_sentinel = vec![0xAAu8; 40];
        assert_eq!(
            s.dispatch_ioctl1(
                &state,
                nvdec_fd,
                io_submit,
                &sub_no_fence,
                &mut out_sentinel,
                0
            )
            .0,
            NvResult::Success
        );
        assert_eq!(&out_sentinel[36..40], &[0xAA, 0xAA, 0xAA, 0xAA]);
    }

    #[test]
    fn multimedia_submit_and_gpfifo_fail_closed_on_cmd_buf_num_entries_and_fence_wait() {
        let state = Arc::new(Mutex::new(NvDrvState::new()));
        let mut s = state.lock().expect("lock");
        let nvdec_fd = s.open_device("/dev/nvhost-nvdec").expect("open nvdec");
        let vic_fd = s.open_device("/dev/nvhost-vic").expect("open vic");
        let io_get_sp = Ioctl::decode((3u32 << 30) | (8u32 << 16) | 0x02);
        let mut sp_out = [0u8; 8];
        assert_eq!(
            s.dispatch_ioctl1(&state, nvdec_fd, io_get_sp, &[0u8; 8], &mut sp_out, 0)
                .0,
            NvResult::Success
        );
        let sp = get_u32_le(&sp_out, 4);

        // mm_submit with cmd_buf_count=1 and invalid nvmap handle=0 must fail closed without advancing sp
        // and record observable nvdec_errors / vic_errors (#323 D1).
        let mut sub_cmd = vec![0u8; 16 + 12 + 20];
        put_u32_le(&mut sub_cmd, 0, 1); // cmd_buf_count = 1
        put_u32_le(&mut sub_cmd, 8, 1); // syncpt_count = 1
        put_u32_le(&mut sub_cmd, 28, sp);
        put_u32_le(&mut sub_cmd, 32, 3);
        let mut sub_out = vec![0u8; sub_cmd.len()];
        let io_submit = Ioctl::decode((3u32 << 30) | (48u32 << 16) | 0x01);
        assert_eq!(
            s.dispatch_ioctl1(&state, nvdec_fd, io_submit, &sub_cmd, &mut sub_out, 0)
                .0,
            NvResult::InvalidState
        );
        assert_eq!(s.syncpoints().slot(sp).expect("sp").min_val, 0);
        assert_eq!(s.nvdec_errors(), 1);
        assert_eq!(s.vic_errors(), 0);
        assert_eq!(
            s.dispatch_ioctl1(&state, vic_fd, io_submit, &sub_cmd, &mut sub_out, 0)
                .0,
            NvResult::InvalidState
        );
        assert_eq!(s.nvdec_errors(), 1);
        assert_eq!(s.vic_errors(), 1);

        // mm_submit_gpfifo checks: fence_wait && increment_value -> BadParameter
        let io_gp = Ioctl::decode((3u32 << 30) | (24u32 << 16) | (u32::from(b'H') << 8) | 0x1B);
        let mut gp_out = [0u8; 24];
        let mut gp_conflict = [0u8; 24];
        put_u32_le(
            &mut gp_conflict,
            12,
            SUBMIT_FLAG_FENCE_WAIT | SUBMIT_FLAG_INCREMENT_VALUE,
        );
        assert_eq!(
            s.dispatch_ioctl1(&state, nvdec_fd, io_gp, &gp_conflict, &mut gp_out, 0)
                .0,
            NvResult::BadParameter
        );

        // fence_wait with negative or out-of-range syncpoint -> BadParameter
        let mut gp_bad_sp = [0u8; 24];
        put_u32_le(&mut gp_bad_sp, 12, SUBMIT_FLAG_FENCE_WAIT);
        put_i32_le(&mut gp_bad_sp, 16, -1);
        assert_eq!(
            s.dispatch_ioctl1(&state, nvdec_fd, io_gp, &gp_bad_sp, &mut gp_out, 0)
                .0,
            NvResult::BadParameter
        );
        put_i32_le(&mut gp_bad_sp, 16, 250);
        assert_eq!(
            s.dispatch_ioctl1(&state, nvdec_fd, io_gp, &gp_bad_sp, &mut gp_out, 0)
                .0,
            NvResult::BadParameter
        );

        // fence_wait unsatisfied -> NotImplemented without advancing syncpoint
        let mut gp_wait = [0u8; 24];
        put_u32_le(
            &mut gp_wait,
            12,
            SUBMIT_FLAG_FENCE_WAIT | SUBMIT_FLAG_FENCE_INCREMENT,
        );
        put_i32_le(&mut gp_wait, 16, i32::try_from(sp).expect("sp"));
        put_u32_le(&mut gp_wait, 20, 5);
        assert_eq!(
            s.dispatch_ioctl1(&state, nvdec_fd, io_gp, &gp_wait, &mut gp_out, 0)
                .0,
            NvResult::NotImplemented
        );
        assert_eq!(s.syncpoints().slot(sp).expect("sp").min_val, 0);

        // fence_wait satisfied (threshold == 0) -> Success
        put_u32_le(&mut gp_wait, 20, 0);
        assert_eq!(
            s.dispatch_ioctl1(&state, nvdec_fd, io_gp, &gp_wait, &mut gp_out, 0)
                .0,
            NvResult::Success
        );
        assert_eq!(s.syncpoints().slot(sp).expect("sp").min_val, 2);

        // num_entries > 0 with empty cmd_bytes -> NotImplemented without advancing syncpoint,
        // incrementing nvdec_errors / vic_errors (#323 D1).
        let mut gp_nonempty = [0u8; 24];
        put_u32_le(&mut gp_nonempty, 8, 1);
        put_u32_le(&mut gp_nonempty, 12, SUBMIT_FLAG_FENCE_INCREMENT);
        assert_eq!(
            s.dispatch_ioctl1(&state, nvdec_fd, io_gp, &gp_nonempty, &mut gp_out, 0)
                .0,
            NvResult::NotImplemented
        );
        assert_eq!(s.syncpoints().slot(sp).expect("sp").min_val, 2);
        assert_eq!(s.nvdec_errors(), 2);
        assert_eq!(s.vic_errors(), 1);
        assert_eq!(
            s.dispatch_ioctl1(&state, vic_fd, io_gp, &gp_nonempty, &mut gp_out, 0)
                .0,
            NvResult::NotImplemented
        );
        assert_eq!(s.nvdec_errors(), 2);
        assert_eq!(s.vic_errors(), 2);
    }

    #[test]
    fn multimedia_command_stream_enforces_class_and_atomic_framing() {
        let state = Arc::new(Mutex::new(NvDrvState::new()));
        let mut s = state.lock().expect("lock");
        let nvdec_fd = s.open_device("/dev/nvhost-nvdec").expect("open nvdec");
        let io_get_sp = Ioctl::decode((3u32 << 30) | (8u32 << 16) | 0x02);
        let mut sp_out = [0u8; 8];
        assert_eq!(
            s.dispatch_ioctl1(&state, nvdec_fd, io_get_sp, &[0u8; 8], &mut sp_out, 0)
                .0,
            NvResult::Success
        );
        let sp = get_u32_le(&sp_out, 4);

        let io_gp = Ioctl::decode((3u32 << 30) | (24u32 << 16) | (u32::from(b'H') << 8) | 0x1B);
        let gp_in = [0u8; 24];
        let mut gp_out = [0u8; 24];

        // SetClass(VIC = 0x5D) on an NVDEC fd followed by THI write must fail closed with NotSupported
        let wrong_class_words = [
            encode_ch_cmd(0, 0, HOST1X_CLASS_VIC << 6),
            encode_ch_cmd(4, THI_METHOD_INC_SYNCPT, sp),
        ];
        assert_eq!(
            s.dispatch_ioctl2(
                &state,
                nvdec_fd,
                io_gp,
                &gp_in,
                &words_to_le_bytes(&wrong_class_words),
                &mut gp_out,
                0
            )
            .0,
            NvResult::NotSupported
        );
        assert_eq!(s.syncpoints().slot(sp).expect("sp").min_val, 0);

        // IncSyncpt followed by truncated command or bad mode must roll back atomically (sp == 0)
        let trunc_after_inc = [
            encode_ch_cmd(4, THI_METHOD_INC_SYNCPT, sp),
            encode_ch_cmd(1, THI_METHOD_SET_METHOD0, 2),
            0x80,
        ];
        assert_eq!(
            s.dispatch_ioctl2(
                &state,
                nvdec_fd,
                io_gp,
                &gp_in,
                &words_to_le_bytes(&trunc_after_inc),
                &mut gp_out,
                0
            )
            .0,
            NvResult::InvalidSize
        );
        assert_eq!(s.syncpoints().slot(sp).expect("sp").min_val, 0);

        let bad_mode_after_inc = [
            encode_ch_cmd(4, THI_METHOD_INC_SYNCPT, sp),
            encode_ch_cmd(7, 0, 0),
        ];
        assert_eq!(
            s.dispatch_ioctl2(
                &state,
                nvdec_fd,
                io_gp,
                &gp_in,
                &words_to_le_bytes(&bad_mode_after_inc),
                &mut gp_out,
                0
            )
            .0,
            NvResult::BadValue
        );
        assert_eq!(s.syncpoints().slot(sp).expect("sp").min_val, 0);
    }

    #[test]
    fn multimedia_map_buffer_atomic_staging_4gib_rejection_and_cmif_session_cleanup() {
        let mut env = NvTestEnv::new("nvdrv");
        assert_eq!(env.initialize(), NvResult::Success.as_u32());
        let (nvmap_fd, open_map_res) = env.open("/dev/nvmap");
        assert_eq!(open_map_res, NvResult::Success.as_u32());
        let (nvdec_fd, open_dec_res) = env.open("/dev/nvhost-nvdec");
        assert_eq!(open_dec_res, NvResult::Success.as_u32());

        // Create handle h1 (0x2000) and h_4gib (orig_size=0xFFFF_F001 -> aligned_size=0x1_0000_0000)
        let io_create = make_ioctl(0x01, 0x01, 8, true, true);
        let mut c1 = [0u8; 8];
        put_u32_le(&mut c1, 0, 0x2000);
        let (res1, out1) = env.ioctl1(nvmap_fd, io_create, &c1, 8);
        assert_eq!(res1, NvResult::Success.as_u32());
        let h1 = get_u32_le(&out1, 4);

        let mut c_big = [0u8; 8];
        put_u32_le(&mut c_big, 0, 0xFFFF_F001);
        let (res_big, out_big) = env.ioctl1(nvmap_fd, io_create, &c_big, 8);
        assert_eq!(res_big, NvResult::Success.as_u32());
        let h_4gib = get_u32_le(&out_big, 4);

        // Batch [h1, h_4gib] must fail atomically with InsufficientMemory (h1 stays unpinned)
        let io_map = make_ioctl(0x00, 0x09, 28, true, true);
        let mut batch_bad = vec![0u8; 28];
        put_u32_le(&mut batch_bad, 0, 2);
        put_u32_le(&mut batch_bad, 12, h1);
        put_u32_le(&mut batch_bad, 20, h_4gib);
        let (res_batch, _) = env.ioctl1(nvdec_fd, io_map, &batch_bad, 28);
        assert_eq!(res_batch, NvResult::InsufficientMemory.as_u32());
        {
            let st = env.state.lock().expect("lock");
            assert_eq!(st.nvmap().get(h1).expect("h1").pins, 0);
            let Some(OpenDevice::HostMultimedia(mm)) = st.open_fds.get(&nvdec_fd) else {
                panic!("expected HostMultimedia");
            };
            assert_eq!(mm.next_iova, MULTIMEDIA_IOVA_BASE);
        }

        // Duplicate [h1, h1] in one batch pins h1 only once and returns identical IOVA for both
        let mut batch_dup = vec![0u8; 28];
        put_u32_le(&mut batch_dup, 0, 2);
        put_u32_le(&mut batch_dup, 12, h1);
        put_u32_le(&mut batch_dup, 20, h1);
        let (res_dup, out_dup) = env.ioctl1(nvdec_fd, io_map, &batch_dup, 28);
        assert_eq!(res_dup, NvResult::Success.as_u32());
        assert_eq!(get_u32_le(&out_dup, 16), MULTIMEDIA_IOVA_BASE);
        assert_eq!(get_u32_le(&out_dup, 24), MULTIMEDIA_IOVA_BASE);
        {
            let st = env.state.lock().expect("lock");
            assert_eq!(st.nvmap().get(h1).expect("h1").pins, 1);
            assert_eq!(st.syncpoints().allocated_count(), 1);
        }

        // Close via CMIF Close(nvdec_fd) -> auto-unpins h1 and frees syncpoint
        assert_eq!(env.close(nvdec_fd), NvResult::Success.as_u32());
        {
            let st = env.state.lock().expect("lock");
            assert_eq!(st.nvmap().get(h1).expect("h1").pins, 0);
            assert_eq!(st.syncpoints().allocated_count(), 0);
            assert_eq!(st.open_fd_count(), 1); // only nvmap_fd remains
        }
    }

    #[test]
    fn multimedia_thi_and_indirect_method_prevalidation_fails_closed() {
        let state = Arc::new(Mutex::new(NvDrvState::new()));
        let mut s = state.lock().expect("lock");
        let nvdec_fd = s.open_device("/dev/nvhost-nvdec").expect("open nvdec");
        let vic_fd = s.open_device("/dev/nvhost-vic").expect("open vic");

        let io_get_sp = Ioctl::decode((3u32 << 30) | (8u32 << 16) | 0x02);
        let mut sp_out = [0u8; 8];
        assert_eq!(
            s.dispatch_ioctl1(&state, nvdec_fd, io_get_sp, &[0u8; 8], &mut sp_out, 0)
                .0,
            NvResult::Success
        );
        let nvdec_sp = get_u32_le(&sp_out, 4);
        assert_eq!(
            s.dispatch_ioctl1(&state, vic_fd, io_get_sp, &[0u8; 8], &mut sp_out, 0)
                .0,
            NvResult::Success
        );
        let vic_sp = get_u32_le(&sp_out, 4);

        let io_gp = Ioctl::decode((3u32 << 30) | (24u32 << 16) | (u32::from(b'H') << 8) | 0x1B);
        let gp_in = [0u8; 24];
        let mut gp_out = [0u8; 24];

        // Unknown THI offset (0x12) before or after INC_SYNCPT fails closed without advancing sp
        for words in [
            vec![
                encode_ch_cmd(1, 0x12, 1),
                0xDEAD,
                encode_ch_cmd(4, THI_METHOD_INC_SYNCPT, nvdec_sp),
            ],
            vec![
                encode_ch_cmd(4, THI_METHOD_INC_SYNCPT, nvdec_sp),
                encode_ch_cmd(4, 0x12, 1),
            ],
        ] {
            assert_eq!(
                s.dispatch_ioctl2(
                    &state,
                    nvdec_fd,
                    io_gp,
                    &gp_in,
                    &words_to_le_bytes(&words),
                    &mut gp_out,
                    0
                )
                .0,
                NvResult::NotSupported
            );
            assert_eq!(s.syncpoints().slot(nvdec_sp).expect("sp").min_val, 0);
        }

        // Unknown NVDEC indirect method via SET_METHOD0 + SET_METHOD1 before/after INC_SYNCPT
        let bad_nvdec_indirect = [
            encode_ch_cmd(4, THI_METHOD_INC_SYNCPT, nvdec_sp),
            encode_ch_cmd(1, THI_METHOD_SET_METHOD0, 1),
            0x1FF,
            encode_ch_cmd(1, THI_METHOD_SET_METHOD1, 1),
            0x1234,
        ];
        assert_eq!(
            s.dispatch_ioctl2(
                &state,
                nvdec_fd,
                io_gp,
                &gp_in,
                &words_to_le_bytes(&bad_nvdec_indirect),
                &mut gp_out,
                0
            )
            .0,
            NvResult::NotSupported
        );
        assert_eq!(s.syncpoints().slot(nvdec_sp).expect("sp").min_val, 0);

        // Unknown VIC indirect method via SET_METHOD0 + SET_METHOD1 before/after INC_SYNCPT
        let bad_vic_indirect = [
            encode_ch_cmd(4, THI_METHOD_INC_SYNCPT, vic_sp),
            encode_ch_cmd(1, THI_METHOD_SET_METHOD0, 1),
            0x1FF,
            encode_ch_cmd(1, THI_METHOD_SET_METHOD1, 1),
            0x5678,
        ];
        assert_eq!(
            s.dispatch_ioctl2(
                &state,
                vic_fd,
                io_gp,
                &gp_in,
                &words_to_le_bytes(&bad_vic_indirect),
                &mut gp_out,
                0
            )
            .0,
            NvResult::NotSupported
        );
        assert_eq!(s.syncpoints().slot(vic_sp).expect("sp").min_val, 0);

        // Mode 3 (mask) updating SET_METHOD0 + SET_METHOD1 with unknown indirect method fails closed
        let bad_mask_stream = [
            encode_ch_cmd(4, THI_METHOD_INC_SYNCPT, nvdec_sp),
            encode_ch_cmd(3, THI_METHOD_SET_METHOD0, 0b11),
            0x1FF,
            0x42,
        ];
        assert_eq!(
            s.dispatch_ioctl2(
                &state,
                nvdec_fd,
                io_gp,
                &gp_in,
                &words_to_le_bytes(&bad_mask_stream),
                &mut gp_out,
                0
            )
            .0,
            NvResult::NotSupported
        );
        assert_eq!(s.syncpoints().slot(nvdec_sp).expect("sp").min_val, 0);
    }

    #[test]
    fn multimedia_direct_dispatch_and_supported_method_sets() {
        let state = Arc::new(Mutex::new(NvDrvState::new()));
        let mut s = state.lock().expect("lock");
        let nvdec_fd = s.open_device("/dev/nvhost-nvdec").expect("open nvdec");
        let vic_fd = s.open_device("/dev/nvhost-vic").expect("open vic");

        // Direct dispatch helpers also fail closed on unknown methods
        let mut null_mem = NullNvdecMemory;
        let mut dummy_m0 = 0u32;
        assert_eq!(
            s.validate_thi_dispatch(
                MultimediaDeviceKind::Nvdec,
                MultimediaDeviceKind::Nvdec.expected_class(),
                &mut dummy_m0,
                0x12,
                0,
            ),
            Err(NvResult::NotSupported)
        );
        assert_eq!(
            s.dispatch_nvdec_method_with_mem(nvdec_fd, 0x1FF, 0, &mut null_mem),
            Err(NvResult::NotSupported)
        );
        assert_eq!(
            s.dispatch_vic_method_with_mem(vic_fd, 0x1FF, 0, &mut null_mem),
            Err(NvResult::NotSupported)
        );

        // Verify supported indirect method sets explicitly
        for method in [
            nvdec_method::SET_APPLICATION_ID,
            nvdec_method::SET_CONTROL_PARAMS,
            nvdec_method::SET_PICTURE_INFO_OFFSET,
            nvdec_method::SET_IN_BUF_BASE_OFFSET,
            nvdec_method::SET_OUTPUT_SURFACE_LUMA_OFFSET,
            nvdec_method::SET_OUTPUT_SURFACE_CHROMA_OFFSET,
            nvdec_method::EXECUTE,
        ] {
            assert!(NvDrvState::is_supported_multimedia_method(
                MultimediaDeviceKind::Nvdec,
                method
            ));
        }
        assert!(!NvDrvState::is_supported_multimedia_method(
            MultimediaDeviceKind::Nvdec,
            0x1FF
        ));
        for method in [
            vic_method::SET_CONFIG_STRUCT_OFFSET,
            vic_method::SET_OUTPUT_SURFACE_LUMA_OFFSET,
            vic_method::SET_OUTPUT_SURFACE_CHROMA_U_OFFSET,
            vic_method::SET_OUTPUT_SURFACE_CHROMA_V_OFFSET,
            vic_method::EXECUTE,
        ] {
            assert!(NvDrvState::is_supported_multimedia_method(
                MultimediaDeviceKind::Vic,
                method
            ));
        }
        assert!(!NvDrvState::is_supported_multimedia_method(
            MultimediaDeviceKind::Vic,
            0x1FF
        ));
    }

    #[test]
    fn multimedia_map_unmap_and_submit_short_output_fails_closed_before_commit() {
        let mut env = NvTestEnv::new("nvdrv");
        assert_eq!(env.initialize(), NvResult::Success.as_u32());
        let (nvmap_fd, _) = env.open("/dev/nvmap");
        let (nvdec_fd, _) = env.open("/dev/nvhost-nvdec");

        // Create a single nvmap handle h1
        let io_create = make_ioctl(0x01, 0x01, 8, true, true);
        let mut c1 = [0u8; 8];
        put_u32_le(&mut c1, 0, 0x2000);
        let (res, out) = env.ioctl1(nvmap_fd, io_create, &c1, 8);
        assert_eq!(res, NvResult::Success.as_u32());
        let h1 = get_u32_le(&out, 4);

        // #322 [B4] probe: MAP_BUFFER with 20-byte input (1 handle) and 12-byte or 19-byte output
        let io_map = make_ioctl(0x00, 0x09, 20, true, true);
        let mut map_in = vec![0u8; 20];
        put_u32_le(&mut map_in, 0, 1);
        put_u32_le(&mut map_in, 12, h1);
        for short_out in [12usize, 19usize] {
            let (r, _) = env.ioctl1(nvdec_fd, io_map, &map_in, short_out);
            assert_eq!(r, NvResult::InvalidSize.as_u32());
            let st = env.state.lock().expect("lock");
            assert_eq!(st.nvmap().get(h1).expect("h1").pins, 0);
            let Some(OpenDevice::HostMultimedia(mm)) = st.open_fds.get(&nvdec_fd) else {
                panic!("expected HostMultimedia");
            };
            assert!(mm.mapped_handles.is_empty());
            assert_eq!(mm.next_iova, MULTIMEDIA_IOVA_BASE);
        }
        // Exact 20-byte output succeeds and pins h1
        let (r_ok, map_out) = env.ioctl1(nvdec_fd, io_map, &map_in, 20);
        assert_eq!(r_ok, NvResult::Success.as_u32());
        assert_eq!(get_u32_le(&map_out, 16), MULTIMEDIA_IOVA_BASE);
        assert_eq!(
            env.state
                .lock()
                .expect("lock")
                .nvmap()
                .get(h1)
                .expect("h1")
                .pins,
            1
        );

        // UNMAP_BUFFER with 19-byte output fails closed without unpinning; 20-byte succeeds
        let io_unmap = make_ioctl(0x00, 0x0A, 20, true, true);
        assert_eq!(
            env.ioctl1(nvdec_fd, io_unmap, &map_in, 19).0,
            NvResult::InvalidSize.as_u32()
        );
        assert_eq!(
            env.state
                .lock()
                .expect("lock")
                .nvmap()
                .get(h1)
                .expect("h1")
                .pins,
            1
        );
        assert_eq!(
            env.ioctl1(nvdec_fd, io_unmap, &map_in, 20).0,
            NvResult::Success.as_u32()
        );
        assert_eq!(
            env.state
                .lock()
                .expect("lock")
                .nvmap()
                .get(h1)
                .expect("h1")
                .pins,
            0
        );

        // SUBMIT with 36-byte input (1 syncpt) and 35-byte output fails closed without advancing sp
        let io_get_sp = make_ioctl(0x00, 0x02, 8, true, true);
        let (r_sp, sp_out) = env.ioctl1(nvdec_fd, io_get_sp, &[0u8; 8], 8);
        assert_eq!(r_sp, NvResult::Success.as_u32());
        let sp = get_u32_le(&sp_out, 4);

        let io_submit = make_ioctl(0x00, 0x01, 36, true, true);
        let mut sub_in = vec![0u8; 36];
        put_u32_le(&mut sub_in, 8, 1);
        put_u32_le(&mut sub_in, 16, sp);
        put_u32_le(&mut sub_in, 20, 1);
        assert_eq!(
            env.ioctl1(nvdec_fd, io_submit, &sub_in, 35).0,
            NvResult::InvalidSize.as_u32()
        );
        assert_eq!(
            env.state
                .lock()
                .expect("lock")
                .syncpoints()
                .slot(sp)
                .expect("sp")
                .min_val,
            0
        );
        assert_eq!(
            env.ioctl1(nvdec_fd, io_submit, &sub_in, 36).0,
            NvResult::Success.as_u32()
        );
        assert_eq!(
            env.state
                .lock()
                .expect("lock")
                .syncpoints()
                .slot(sp)
                .expect("sp")
                .min_val,
            1
        );

        // SUBMIT_GPFIFO with 24-byte input and 23-byte output fails closed without advancing sp
        let io_submit_gp = make_ioctl(b'H', 0x1B, 24, true, true);
        let mut gp_in = [0u8; 24];
        put_u32_le(&mut gp_in, 12, SUBMIT_FLAG_FENCE_INCREMENT);
        assert_eq!(
            env.ioctl1(nvdec_fd, io_submit_gp, &gp_in, 23).0,
            NvResult::InvalidSize.as_u32()
        );
        assert_eq!(
            env.state
                .lock()
                .expect("lock")
                .syncpoints()
                .slot(sp)
                .expect("sp")
                .min_val,
            1
        );
        assert_eq!(
            env.ioctl1(nvdec_fd, io_submit_gp, &gp_in, 24).0,
            NvResult::Success.as_u32()
        );
        assert_eq!(
            env.state
                .lock()
                .expect("lock")
                .syncpoints()
                .slot(sp)
                .expect("sp")
                .min_val,
            3
        );
    }

    #[test]
    fn multimedia_query_and_config_ioctls_short_output_fails_closed() {
        let mut env = NvTestEnv::new("nvdrv");
        assert_eq!(env.initialize(), NvResult::Success.as_u32());
        let (nvmap_fd, _) = env.open("/dev/nvmap");
        let (nvdec_fd, _) = env.open("/dev/nvhost-nvdec");

        // GET_SYNCPOINT / GET_WAITBASE / GET_CLK_RATE reject 7-byte output and accept 8-byte
        let io_get_sp = make_ioctl(0x00, 0x02, 8, true, true);
        let io_get_wb = make_ioctl(0x00, 0x03, 8, true, true);
        let io_get_clk = make_ioctl(0x00, 0x23, 8, true, true);
        assert_eq!(
            env.ioctl1(nvdec_fd, io_get_sp, &[0u8; 8], 7).0,
            NvResult::InvalidSize.as_u32()
        );
        assert_eq!(
            env.ioctl1(nvdec_fd, io_get_sp, &[0u8; 8], 8).0,
            NvResult::Success.as_u32()
        );
        assert_eq!(
            env.ioctl1(nvdec_fd, io_get_wb, &[0u8; 8], 7).0,
            NvResult::InvalidSize.as_u32()
        );
        assert_eq!(
            env.ioctl1(nvdec_fd, io_get_wb, &[0u8; 8], 8).0,
            NvResult::Success.as_u32()
        );
        assert_eq!(
            env.ioctl1(nvdec_fd, io_get_clk, &[0u8; 8], 7).0,
            NvResult::InvalidSize.as_u32()
        );
        assert_eq!(
            env.ioctl1(nvdec_fd, io_get_clk, &[0u8; 8], 8).0,
            NvResult::Success.as_u32()
        );

        // ALLOC_GPFIFO_EX2 rejects 31-byte output without setting gpfifo_allocated; 32-byte succeeds
        let io_alloc_gp = make_ioctl(b'H', 0x1A, 32, true, true);
        assert_eq!(
            env.ioctl1(nvdec_fd, io_alloc_gp, &[0u8; 32], 31).0,
            NvResult::InvalidSize.as_u32()
        );
        assert_eq!(
            env.ioctl1(nvdec_fd, io_alloc_gp, &[0u8; 32], 32).0,
            NvResult::Success.as_u32()
        );

        // SET_TIMEOUT & SET_NVMAP_FD: IOWR < 4B fails closed without mutating; IOWR 4B & IOW 0B succeed
        let timeout_iowr = make_ioctl(0x00, 0x07, 4, true, true);
        let timeout_iow = make_ioctl(0x00, 0x07, 4, true, false);
        assert_eq!(
            env.ioctl1(nvdec_fd, timeout_iowr, &777u32.to_le_bytes(), 3)
                .0,
            NvResult::InvalidSize.as_u32()
        );
        {
            let st = env.state.lock().expect("lock");
            let Some(OpenDevice::HostMultimedia(mm)) = st.open_fds.get(&nvdec_fd) else {
                panic!("expected HostMultimedia");
            };
            assert_eq!(mm.timeout, 0);
        }
        assert_eq!(
            env.ioctl1(nvdec_fd, timeout_iowr, &777u32.to_le_bytes(), 4)
                .0,
            NvResult::Success.as_u32()
        );
        assert_eq!(
            env.ioctl1(nvdec_fd, timeout_iow, &888u32.to_le_bytes(), 0)
                .0,
            NvResult::Success.as_u32()
        );

        let nvmap_iowr = make_ioctl(b'H', 0x01, 4, true, true);
        let nvmap_iow = make_ioctl(b'H', 0x01, 4, true, false);
        assert_eq!(
            env.ioctl1(nvdec_fd, nvmap_iowr, &nvmap_fd.to_le_bytes(), 3)
                .0,
            NvResult::InvalidSize.as_u32()
        );
        {
            let st = env.state.lock().expect("lock");
            let Some(OpenDevice::HostMultimedia(mm)) = st.open_fds.get(&nvdec_fd) else {
                panic!("expected HostMultimedia");
            };
            assert_eq!(mm.nvmap_fd, INVALID_NVDRV_FD);
        }
        assert_eq!(
            env.ioctl1(nvdec_fd, nvmap_iowr, &nvmap_fd.to_le_bytes(), 4)
                .0,
            NvResult::Success.as_u32()
        );
        assert_eq!(
            env.ioctl1(nvdec_fd, nvmap_iow, &nvmap_fd.to_le_bytes(), 0)
                .0,
            NvResult::Success.as_u32()
        );
    }

    #[test]
    fn as_gpu_modify_kind_nvjpg_and_nvmemp() {
        let mut env = NvTestEnv::new("nvdrv");
        assert_eq!(env.initialize(), NvResult::Success.as_u32());

        // 1. /dev/nvhost-as-gpu ioctl 0x0C ModifyKind.
        let (as_fd, as_err) = env.open("/dev/nvhost-as-gpu");
        assert_eq!(as_err, NvResult::Success.as_u32());
        let (nvmap_fd, nvmap_err) = env.open("/dev/nvmap");
        assert_eq!(nvmap_err, NvResult::Success.as_u32());

        // AllocAsEx (0x09) + Create nvmap + MapBufferEx (0x06) so a mapping exists.
        let mut alloc_as = [0u8; 40];
        put_u32_le(&mut alloc_as, 8, DEFAULT_BIG_PAGE_SIZE);
        assert_eq!(
            env.ioctl1(as_fd, make_ioctl(b'A', 0x09, 40, true, true), &alloc_as, 40)
                .0,
            NvResult::Success.as_u32()
        );

        let mut nvmap_create = [0u8; 8];
        put_u32_le(&mut nvmap_create, 0, 0x1_0000);
        let (res_c, out_c) = env.ioctl1(
            nvmap_fd,
            make_ioctl(0x01, 0x01, 8, true, true),
            &nvmap_create,
            8,
        );
        assert_eq!(res_c, NvResult::Success.as_u32());
        let handle = get_u32_le(&out_c, 4);

        let mut nvmap_alloc = [0u8; 24];
        put_u32_le(&mut nvmap_alloc, 0, handle);
        put_u32_le(&mut nvmap_alloc, 12, 0x1000);
        assert_eq!(
            env.ioctl1(
                nvmap_fd,
                make_ioctl(0x01, 0x04, 24, true, true),
                &nvmap_alloc,
                24
            )
            .0,
            NvResult::Success.as_u32()
        );

        let mut map_ex = [0u8; 40];
        put_u32_le(&mut map_ex, 8, handle);
        put_u64_le(&mut map_ex, 24, 0x1_0000);
        let (res_m, out_m) = env.ioctl1(as_fd, make_ioctl(b'A', 0x06, 40, true, true), &map_ex, 40);
        assert_eq!(res_m, NvResult::Success.as_u32());
        let mapped_va = get_u64_le(&out_m, 32);

        let modify_ioctl = make_ioctl(b'A', 0x0C, 32, true, true);
        let mut mod_ok = [0u8; 32];
        mod_ok[0..2].copy_from_slice(&0xFE_u16.to_le_bytes());
        mod_ok[2..4].copy_from_slice(&0x00_u16.to_le_bytes());
        put_u64_le(&mut mod_ok, 8, 0);
        put_u64_le(&mut mod_ok, 16, 0x1000);
        put_u64_le(&mut mod_ok, 24, mapped_va);
        assert_eq!(
            env.ioctl1(as_fd, modify_ioctl, &mod_ok, 32).0,
            NvResult::NotSupported.as_u32()
        );

        // Invalid: reserved != 0 -> BadParameter.
        let mut mod_bad_res = mod_ok;
        put_u32_le(&mut mod_bad_res, 4, 1);
        assert_eq!(
            env.ioctl1(as_fd, modify_ioctl, &mod_bad_res, 32).0,
            NvResult::BadParameter.as_u32()
        );

        // Invalid: unmapped VA -> BadParameter.
        let mut mod_unmapped = mod_ok;
        put_u64_le(&mut mod_unmapped, 24, mapped_va.saturating_add(0x20_0000));
        assert_eq!(
            env.ioctl1(as_fd, modify_ioctl, &mod_unmapped, 32).0,
            NvResult::BadParameter.as_u32()
        );

        // 2. /dev/nvhost-nvjpg SetNVMAPfd.
        let (nvjpg_fd, nvjpg_err) = env.open("/dev/nvhost-nvjpg");
        assert_eq!(nvjpg_err, NvResult::Success.as_u32());
        let nvmap_iowr = make_ioctl(b'H', 0x01, 4, true, true);
        assert_eq!(
            env.ioctl1(nvjpg_fd, nvmap_iowr, &nvmap_fd.to_le_bytes(), 4)
                .0,
            NvResult::Success.as_u32()
        );
        {
            let st = env.state.lock().expect("lock");
            assert!(matches!(
                st.open_fds.get(&nvjpg_fd),
                Some(OpenDevice::HostNvjpg { nvmap_fd: fd }) if *fd == nvmap_fd
            ));
        }
        assert_eq!(
            env.ioctl1(nvjpg_fd, make_ioctl(b'H', 0x99, 4, true, true), &[0; 4], 4)
                .0,
            NvResult::NotImplemented.as_u32()
        );

        // 3. NvMempService ("nvmemp": 0:Open, 1:GetAruid).
        let mut router = IpcRouter::new().expect("router");
        router
            .registry_mut()
            .register("nvmemp", || Box::new(NvMempService::new()))
            .expect("register nvmemp");
        let (gh, sess) = open_direct_session(&mut env.kernel, &mut router, "nvmemp");
        let r0 = send_cmif(
            &mut router,
            &mut env.kernel,
            env.caller,
            sess,
            &mut env.mem,
            &build_cmif_req(false, &[], &[], &[], &[], &[], 0, &[]),
        );
        assert_eq!(r0.result, ResultCode::SUCCESS);
        let r1 = send_cmif(
            &mut router,
            &mut env.kernel,
            env.caller,
            sess,
            &mut env.mem,
            &build_cmif_req(false, &[], &[], &[], &[], &[], 1, &[]),
        );
        assert_eq!(r1.result, ResultCode::SUCCESS);
        assert_eq!(&r1.raw_out[..8], &0_u64.to_le_bytes());
        let r_unk = send_cmif(
            &mut router,
            &mut env.kernel,
            env.caller,
            sess,
            &mut env.mem,
            &build_cmif_req(false, &[], &[], &[], &[], &[], 99, &[]),
        );
        assert_eq!(r_unk.result, ResultCode::KERNEL_NOT_IMPLEMENTED);

        let svc = NvMempService;
        assert_eq!(svc.service_name(), "nvmemp");
        assert_eq!(svc.interface_name(), "nvdrv::NVMEMP");
        assert_eq!(svc.command_table(), NVMEMP_COMMANDS);
        router.reclaim_session(&mut env.kernel, sess);
        let _ = env.kernel.handle_table_mut().remove(gh.raw());
    }

    #[test]
    fn as_gpu_mapping_generation_increments_on_bind_map_unmap_and_remap() {
        let mut env = NvTestEnv::new("nvdrv");
        assert_eq!(env.initialize(), NvResult::Success.as_u32());
        let (nvmap_fd, _) = env.open("/dev/nvmap");
        let (as_fd, _) = env.open("/dev/nvhost-as-gpu");
        let (gpu_fd, _) = env.open("/dev/nvhost-gpu");

        assert_eq!(env.state.lock().unwrap().mapping_generation(), 1);

        // AllocAsEx (does not bump mapping_generation).
        let mut alloc_as = [0u8; 40];
        put_u32_le(&mut alloc_as, 8, DEFAULT_BIG_PAGE_SIZE);
        assert_eq!(
            env.ioctl1(as_fd, make_ioctl(b'A', 0x09, 40, true, true), &alloc_as, 40)
                .0,
            NvResult::Success.as_u32()
        );
        let gen_after_init = env.state.lock().unwrap().mapping_generation();
        assert_eq!(gen_after_init, 1);

        // BindChannel increments mapping_generation.
        let mut bind = [0u8; 4];
        put_i32_le(&mut bind, 0, gpu_fd);
        assert_eq!(
            env.ioctl1(as_fd, make_ioctl(b'A', 0x01, 4, true, true), &bind, 4)
                .0,
            NvResult::Success.as_u32()
        );
        let gen_after_bind = env.state.lock().unwrap().mapping_generation();
        assert!(gen_after_bind > gen_after_init);
        let snap_after_bind = env
            .state
            .lock()
            .unwrap()
            .snapshot_as_view(Some(as_fd))
            .mapping_generation();
        assert!(snap_after_bind > 1);

        // Create and alloc nvmap handle.
        let mut create = [0u8; 8];
        put_u32_le(&mut create, 0, DEFAULT_BIG_PAGE_SIZE * 2);
        let (rc, out) = env.ioctl1(nvmap_fd, make_ioctl(0x01, 0x01, 8, true, true), &create, 8);
        assert_eq!(rc, NvResult::Success.as_u32());
        let handle = get_u32_le(&out, 4);
        let mut alloc = [0u8; 32];
        put_u32_le(&mut alloc, 0, handle);
        put_u32_le(&mut alloc, 12, DEFAULT_BIG_PAGE_SIZE);
        put_u64_le(&mut alloc, 24, 0x2000_0000);
        assert_eq!(
            env.ioctl1(nvmap_fd, make_ioctl(0x01, 0x04, 32, true, true), &alloc, 32)
                .0,
            NvResult::Success.as_u32()
        );

        // MapBufferEx increments mapping_generation.
        let mut map_req = [0u8; 40];
        put_u32_le(&mut map_req, 8, handle);
        let (rc, map_out) = env.ioctl1(as_fd, make_ioctl(b'A', 0x06, 40, true, true), &map_req, 40);
        assert_eq!(rc, NvResult::Success.as_u32());
        let mapped_va = get_i64_le(&map_out, 32);
        let gen_after_map = env.state.lock().unwrap().mapping_generation();
        assert!(gen_after_map > gen_after_bind);
        let snap_after_map = env
            .state
            .lock()
            .unwrap()
            .snapshot_as_view(Some(as_fd))
            .mapping_generation();
        assert!(snap_after_map > snap_after_bind);

        // UnmapBuffer increments mapping_generation.
        let mut unmap_req = [0u8; 8];
        put_i64_le(&mut unmap_req, 0, mapped_va);
        assert_eq!(
            env.ioctl1(as_fd, make_ioctl(b'A', 0x05, 8, true, true), &unmap_req, 8)
                .0,
            NvResult::Success.as_u32()
        );
        let gen_after_unmap = env.state.lock().unwrap().mapping_generation();
        assert!(gen_after_unmap > gen_after_map);
        let snap_after_unmap = env
            .state
            .lock()
            .unwrap()
            .snapshot_as_view(Some(as_fd))
            .mapping_generation();
        assert!(snap_after_unmap > snap_after_map);

        // Allocate sparse big-page space and Remap increments mapping_generation.
        let mut sp = [0u8; 24];
        put_u32_le(&mut sp, 0, 2);
        put_u32_le(&mut sp, 4, DEFAULT_BIG_PAGE_SIZE);
        put_u32_le(&mut sp, 8, 2); // ALLOC_SPACE_FLAG_SPARSE
        let (rc, sp_out) = env.ioctl1(as_fd, make_ioctl(b'A', 0x02, 24, true, true), &sp, 24);
        assert_eq!(rc, NvResult::Success.as_u32());
        let space_va = get_u64_le(&sp_out, 16);
        let as_off_pages = u32::try_from(space_va / u64::from(DEFAULT_BIG_PAGE_SIZE)).unwrap();

        let mut remap_req = [0u8; REMAP_ENTRY_SIZE];
        put_u32_le(&mut remap_req, 4, handle);
        put_u32_le(&mut remap_req, 12, as_off_pages);
        put_u32_le(&mut remap_req, 16, 2);
        assert_eq!(
            env.ioctl1(
                as_fd,
                make_ioctl(
                    b'A',
                    0x14,
                    u16::try_from(REMAP_ENTRY_SIZE).unwrap(),
                    true,
                    true
                ),
                &remap_req,
                REMAP_ENTRY_SIZE
            )
            .0,
            NvResult::Success.as_u32()
        );
        let gen_after_remap = env.state.lock().unwrap().mapping_generation();
        assert!(gen_after_remap > gen_after_unmap);
        let snap_after_remap = env
            .state
            .lock()
            .unwrap()
            .snapshot_as_view(Some(as_fd))
            .mapping_generation();
        assert!(snap_after_remap > snap_after_unmap);
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "comprehensive Switch 2 native nvdrv ctrl-gpu, tsg-gpu, gpu, and as-gpu test"
    )]
    fn switch2_native_nvdrv_ctrl_tsg_gpu_and_as_ioctls() {
        use std::sync::atomic::{AtomicU32, Ordering};

        #[derive(Debug, Default)]
        struct TsgRecordingBackend {
            last_bound_tsg: AtomicU32,
            last_bound_subctx: AtomicU32,
        }

        impl NvGpuChannelBackend for TsgRecordingBackend {
            fn submit_gpfifo(
                &mut self,
                _channel_fd: i32,
                _entries: &[u64],
                _as_view: &OwnedNvGpuAsView,
                _syncpoints: &mut SyncpointTable,
                _gpu_ticks: u64,
            ) -> NvResult {
                NvResult::Success
            }

            fn on_channel_tsg_bound(
                &mut self,
                _channel_fd: i32,
                tsg_id: Option<u32>,
                subcontext_id: u32,
            ) {
                self.last_bound_tsg
                    .store(tsg_id.unwrap_or(0), Ordering::Relaxed);
                self.last_bound_subctx
                    .store(subcontext_id, Ordering::Relaxed);
            }
        }

        let state = Arc::new(Mutex::new(NvDrvState::new()));
        state
            .lock()
            .unwrap()
            .attach_gpu_backend(Box::new(TsgRecordingBackend::default()));

        // 1. Native GPU characteristics (0xD0 and 0xD8) and VSMS_MAPPING on /dev/nvhost-ctrl-gpu.
        let ctrl_gpu_fd = state
            .lock()
            .unwrap()
            .open_device_with_abi("/dev/nvhost-ctrl-gpu", true)
            .expect("open ctrl-gpu");
        let io_char_d0 = Ioctl::decode(0xC0E0_4705);
        let io_char_d8 = Ioctl::decode(0xC0E8_4705);
        let io_vsms = Ioctl::decode(0xC008_4713);

        // Switch 1 (native_abi == false) rejects native characteristic ioctls.
        let mut out_hdr_d0 = [0u8; 0xE0];
        let mut out_d0 = [0u8; NATIVE_GPU_CHAR_SIZE];
        let mut in_hdr_d0 = [0u8; 0xE0];
        put_u64_le(&mut in_hdr_d0, 0, NATIVE_GPU_CHAR_SIZE as u64);
        assert_eq!(
            state
                .lock()
                .unwrap()
                .dispatch_ioctl3_with_abi(
                    ctrl_gpu_fd,
                    io_char_d0,
                    &in_hdr_d0,
                    &mut out_hdr_d0,
                    &mut out_d0,
                    false,
                    None
                )
                .0,
            NvResult::NotImplemented
        );

        // Switch 2 (native_abi == true, profile 0x808) returns GA10B characteristics.
        assert_eq!(
            state
                .lock()
                .unwrap()
                .dispatch_ioctl3_with_abi(
                    ctrl_gpu_fd,
                    io_char_d0,
                    &in_hdr_d0,
                    &mut out_hdr_d0,
                    &mut out_d0,
                    true,
                    Some(0x808)
                )
                .0,
            NvResult::Success
        );
        assert_eq!(get_u32_le(&out_d0, 0x00), 0x170); // GA10B arch
        assert_eq!(get_u32_le(&out_d0, 0x04), 0xE); // GA10B impl
        assert_eq!(get_u32_le(&out_d0, 0x28), 0x1000); // big_page_size = 4 KiB
        assert_eq!(get_u32_le(&out_d0, 0x3C), 0x808); // negotiated SM profile
        assert_eq!(get_u32_le(&out_d0, 0x40), 0x808); // SPA profile
        assert_eq!(get_u32_le(&out_d0, 0xB4), NATIVE_GPU_SUBCONTEXT_COUNT);
        let flags = get_u64_le(&out_d0, 0x50);
        assert_ne!(flags & (1u64 << 8), 0);
        assert_ne!(flags & (1u64 << 35), 0);
        assert_eq!((flags >> 40) & 0xF, 0xF);

        let mut in_hdr_d8 = [0u8; 0xE8];
        let mut out_hdr_d8 = [0u8; 0xE8];
        let mut out_d8 = [0u8; EXTENDED_NATIVE_GPU_CHAR_SIZE];
        put_u64_le(&mut in_hdr_d8, 0, EXTENDED_NATIVE_GPU_CHAR_SIZE as u64);
        assert_eq!(
            state
                .lock()
                .unwrap()
                .dispatch_ioctl3_with_abi(
                    ctrl_gpu_fd,
                    io_char_d8,
                    &in_hdr_d8,
                    &mut out_hdr_d8,
                    &mut out_d8,
                    true,
                    Some(0x807)
                )
                .0,
            NvResult::Success
        );
        assert_eq!(get_u32_le(&out_d8, 0x3C), 0x807);

        let vsms_hdr = [0u8; 8];
        let mut vsms_out = [0u8; 32];
        assert_eq!(
            state
                .lock()
                .unwrap()
                .dispatch_ioctl3_with_abi(
                    ctrl_gpu_fd,
                    io_vsms,
                    &vsms_hdr,
                    &mut [0u8; 8],
                    &mut vsms_out,
                    true,
                    Some(0x807)
                )
                .0,
            NvResult::Success
        );
        assert_eq!(&vsms_out[0..8], &[0, 0, 0, 0, 0, 1, 0, 1]);

        // 2. /dev/nvhost-tsg-gpu bind / bind_ex / timeslice / unbind + Ampere classes & QueryEvent(7).
        let tsg_fd = state
            .lock()
            .unwrap()
            .open_device_with_abi("/dev/nvhost-tsg-gpu", true)
            .expect("open tsg");
        let gpu_fd = state
            .lock()
            .unwrap()
            .open_device_with_abi("/dev/nvhost-gpu", true)
            .expect("open gpu");
        let as_fd = state
            .lock()
            .unwrap()
            .open_device_with_abi("/dev/nvhost-as-gpu", true)
            .expect("open as");
        assert_eq!(
            state.lock().unwrap().as_init_native(as_fd),
            NvResult::Success
        );

        // QueryEvent(7) succeeds on native ABI, fails on legacy Switch 1 fd.
        assert_eq!(
            state
                .lock()
                .unwrap()
                .validate_query_event_with_abi(gpu_fd, 7, true),
            Ok(false)
        );
        let legacy_gpu_fd = state
            .lock()
            .unwrap()
            .open_device("/dev/nvhost-gpu")
            .expect("open legacy gpu");
        assert_eq!(
            state
                .lock()
                .unwrap()
                .validate_query_event_with_abi(legacy_gpu_fd, 7, false),
            Err(NvResult::BadParameter)
        );

        // AllocObjCtx accepts Ampere/Turing classes (0xC797, 0xC7C0, 0xC7B5, 0xC56F).
        let io_alloc_obj = Ioctl::decode(make_ioctl(b'H', 0x09, 16, true, true));
        for class_num in [0xC797_u32, 0xC7C0, 0xC7B5, 0xC56F] {
            let mut obj_in = [0u8; 16];
            let mut obj_out = [0u8; 16];
            put_u32_le(&mut obj_in, 0, class_num);
            assert_eq!(
                state
                    .lock()
                    .unwrap()
                    .dispatch_ioctl1_with_abi(
                        &state,
                        gpu_fd,
                        io_alloc_obj,
                        &obj_in,
                        &mut obj_out,
                        0,
                        true
                    )
                    .0,
                NvResult::Success,
                "class {class_num:#x} should succeed on Switch 2"
            );
        }

        // AllocGpfifoEx + SetPreemptionModes (0xC008481F): valid (1, 2) ok, invalid (2, 2) -> NotSupported.
        let mut gpfifo_in = [0u8; 32];
        put_u32_le(&mut gpfifo_in, 0, 16);
        assert_eq!(
            state
                .lock()
                .unwrap()
                .dispatch_ioctl1_with_abi(
                    &state,
                    gpu_fd,
                    Ioctl::decode(make_ioctl(b'H', 0x1A, 32, true, true)),
                    &gpfifo_in,
                    &mut [0u8; 32],
                    0,
                    true
                )
                .0,
            NvResult::Success
        );
        let mut preempt_in = [0u8; 8];
        put_u32_le(&mut preempt_in, 0, 1);
        put_u32_le(&mut preempt_in, 4, 2);
        assert_eq!(
            state
                .lock()
                .unwrap()
                .dispatch_ioctl1_with_abi(
                    &state,
                    gpu_fd,
                    Ioctl::decode(0xC008_481F),
                    &preempt_in,
                    &mut [0u8; 8],
                    0,
                    true
                )
                .0,
            NvResult::Success
        );
        put_u32_le(&mut preempt_in, 0, 2);
        assert_eq!(
            state
                .lock()
                .unwrap()
                .dispatch_ioctl1_with_abi(
                    &state,
                    gpu_fd,
                    Ioctl::decode(0xC008_481F),
                    &preempt_in,
                    &mut [0u8; 8],
                    0,
                    true
                )
                .0,
            NvResult::NotSupported
        );

        // TSG SET_TIMESLICE + BIND_CHANNEL_EX (subcontext 3 valid, subcontext 64 invalid) + UNBIND.
        assert_eq!(
            state
                .lock()
                .unwrap()
                .dispatch_ioctl1_with_abi(
                    &state,
                    tsg_fd,
                    Ioctl::decode(0xC004_5408),
                    &2000u32.to_le_bytes(),
                    &mut [0u8; 4],
                    0,
                    true
                )
                .0,
            NvResult::Success
        );
        let mut bind_ex = [0u8; 24];
        put_i32_le(&mut bind_ex, 0, gpu_fd);
        put_u32_le(&mut bind_ex, 4, 3);
        let (bind_rc, _, _, _, tsg_notify) = state.lock().unwrap().dispatch_ioctl1_with_abi(
            &state,
            tsg_fd,
            Ioctl::decode(0xC018_540B),
            &bind_ex,
            &mut [0u8; 24],
            0,
            true,
        );
        assert_eq!(bind_rc, NvResult::Success);
        let (chan, tsg_id_opt, subctx) = tsg_notify.expect("tsg notify");
        assert_eq!(chan, gpu_fd);
        assert!(tsg_id_opt.is_some());
        assert_eq!(subctx, 3);
        assert_eq!(state.lock().unwrap().channel_tsg_id(gpu_fd), tsg_id_opt);

        // Out-of-range subcontext (>= 64) rejected.
        put_u32_le(&mut bind_ex, 4, NATIVE_GPU_SUBCONTEXT_COUNT);
        assert_eq!(
            state
                .lock()
                .unwrap()
                .dispatch_ioctl1_with_abi(
                    &state,
                    tsg_fd,
                    Ioctl::decode(0xC018_540B),
                    &bind_ex,
                    &mut [0u8; 24],
                    0,
                    true
                )
                .0,
            NvResult::BadParameter
        );

        // Unbind clears channel_tsg_id.
        assert_eq!(
            state
                .lock()
                .unwrap()
                .dispatch_ioctl1_with_abi(
                    &state,
                    tsg_fd,
                    Ioctl::decode(0xC004_5402),
                    &gpu_fd.to_le_bytes(),
                    &mut [0u8; 4],
                    0,
                    true
                )
                .0,
            NvResult::Success
        );
        assert_eq!(state.lock().unwrap().channel_tsg_id(gpu_fd), None);

        // 3. /dev/nvhost-as-gpu ModifyKind (0x0C) and NativeRemap (0x0D) with kind downgrade writeback.
        let mem_id = {
            let mut s = state.lock().unwrap();
            let id = s.nvmap_mut().create_handle_u64(0x2_0000).expect("nvmap");
            assert_eq!(s.nvmap_mut().alloc_native(id, 0x10_0000), NvResult::Success);
            id
        };
        let (va_start, _) = state
            .lock()
            .unwrap()
            .as_va_bounds(as_fd)
            .expect("va bounds");
        let sparse_va = (va_start + 0x10_0000) & !0xFFFF;
        assert_eq!(
            state
                .lock()
                .unwrap()
                .as_reserve_native_sparse_4k(as_fd, sparse_va, 0x2_0000),
            NvResult::Success
        );
        // NativeRemap cmd 0x0D: 40-byte entry mapping 64 KiB page with downgrade kind (0x08 -> 0x06).
        let mut remap_in = [0u8; NATIVE_REMAP_ENTRY_SIZE];
        let mut remap_out = [0u8; NATIVE_REMAP_ENTRY_SIZE];
        put_u32_le(&mut remap_in, 0, 0x1004); // 4K flag + cacheable
        remap_in[4..6].copy_from_slice(&0x08u16.to_le_bytes()); // requested kind -> downgrades to fallback 0x06
        remap_in[6..8].copy_from_slice(&0x06u16.to_le_bytes()); // fallback_kind
        put_u32_le(&mut remap_in, 8, mem_id);
        put_u64_le(&mut remap_in, 16, 0);
        put_u64_le(&mut remap_in, 24, sparse_va >> 12);
        put_u64_le(&mut remap_in, 32, 16); // 16 * 4 KiB = 64 KiB
        assert_eq!(
            state
                .lock()
                .unwrap()
                .dispatch_ioctl1_with_abi(
                    &state,
                    as_fd,
                    Ioctl::decode(make_ioctl(
                        b'A',
                        0x0D,
                        u16::try_from(NATIVE_REMAP_ENTRY_SIZE).unwrap(),
                        true,
                        true,
                    )),
                    &remap_in,
                    &mut remap_out,
                    0,
                    true
                )
                .0,
            NvResult::Success
        );
        // Selected kind written back into fallback_kind (offset 6).
        assert_eq!(u16::from_le_bytes([remap_out[6], remap_out[7]]), 0x06);

        // ModifyKind cmd 0x0C updates kind to 0x00 (pitch linear).
        let mut mod_in = [0u8; 32];
        let mut mod_out = [0u8; 32];
        mod_in[0..2].copy_from_slice(&0x0000u16.to_le_bytes()); // compressed_kind
        mod_in[2..4].copy_from_slice(&0x0000u16.to_le_bytes()); // uncompressed_kind
        put_u64_le(&mut mod_in, 8, 0); // buffer_offset
        put_u64_le(&mut mod_in, 16, 0x1_0000); // size
        put_u64_le(&mut mod_in, 24, sparse_va); // mapping_base
        assert_eq!(
            state
                .lock()
                .unwrap()
                .dispatch_ioctl1_with_abi(
                    &state,
                    as_fd,
                    Ioctl::decode(make_ioctl(b'A', 0x0C, 32, true, true)),
                    &mod_in,
                    &mut mod_out,
                    0,
                    true
                )
                .0,
            NvResult::Success
        );
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "one Host1x submit checked end to end"
    )]
    fn multimedia_sticky_host1x_iova_and_cmdbuf_submit_roundtrip() {
        use crate::NvdecDecodedFrame;
        use std::sync::atomic::{AtomicU64, Ordering};
        use viberden_memory_model::{GuestAccessError, GuestMemoryAccess, KernelZeroKind};
        use viberden_types::ByteLen;

        struct DummyMem {
            base: u64,
            buf: Vec<u8>,
        }
        impl GuestMemoryAccess for DummyMem {
            fn read_bytes(
                &mut self,
                va: GuestVAddr,
                dst: &mut [u8],
            ) -> Result<(), GuestAccessError> {
                let err = GuestAccessError::Unmapped {
                    addr: va,
                    len: ByteLen::new(dst.len() as u64),
                };
                let off = usize::try_from(va.get().checked_sub(self.base).ok_or(err)?)
                    .map_err(|_| err)?;
                let src = self
                    .buf
                    .get(off..off.saturating_add(dst.len()))
                    .ok_or(err)?;
                dst.copy_from_slice(src);
                Ok(())
            }
            fn write_bytes(
                &mut self,
                va: GuestVAddr,
                _writer: WriterId,
                src: &[u8],
            ) -> Result<(), GuestAccessError> {
                let err = GuestAccessError::Unmapped {
                    addr: va,
                    len: ByteLen::new(src.len() as u64),
                };
                let off = usize::try_from(va.get().checked_sub(self.base).ok_or(err)?)
                    .map_err(|_| err)?;
                let dst = self
                    .buf
                    .get_mut(off..off.saturating_add(src.len()))
                    .ok_or(err)?;
                dst.copy_from_slice(src);
                Ok(())
            }
            fn zero_range(
                &mut self,
                va: GuestVAddr,
                len: ByteLen,
                writer: WriterId,
            ) -> Result<(), GuestAccessError> {
                let err = GuestAccessError::Unmapped { addr: va, len };
                let zeros = vec![0u8; usize::try_from(len.get()).map_err(|_| err)?];
                self.write_bytes(va, writer, &zeros)
            }
            fn kernel_zero_range(
                &mut self,
                va: GuestVAddr,
                len: ByteLen,
                writer: WriterId,
                _kind: KernelZeroKind,
            ) -> Result<(), GuestAccessError> {
                self.zero_range(va, len, writer)
            }
        }

        struct CountingNvdecSink {
            calls: Arc<AtomicU64>,
        }
        impl NvdecVideoSink for CountingNvdecSink {
            fn decode_frame(
                &mut self,
                req: &NvdecDecodeRequest,
                mem: &mut dyn NvdecMemoryAccess,
            ) -> Result<NvdecDecodedFrame, NvdecError> {
                let mut probe = [0u8; 4];
                mem.read_bytes(req.pic_info_offset, &mut probe)?;
                assert_eq!(probe, [0xDE, 0xAD, 0xBE, 0xEF]);
                self.calls.fetch_add(1, Ordering::Relaxed);
                Ok(NvdecDecodedFrame {
                    width: 16,
                    height: 16,
                    luma: Vec::new(),
                    chroma: Vec::new(),
                })
            }
        }

        let state = Arc::new(Mutex::new(NvDrvState::new()));
        let nvdec_calls = Arc::new(AtomicU64::new(0));
        let (nvmap_fd, nvdec_fd, vic_fd, cmd_h, dpb_h, sp_nvdec) = {
            let mut s = state.lock().expect("lock");
            s.set_nvdec_sink(Box::new(CountingNvdecSink {
                calls: Arc::clone(&nvdec_calls),
            }));
            let nvmap_fd = s.open_device("/dev/nvmap").expect("nvmap");
            let nvdec_fd = s.open_device("/dev/nvhost-nvdec").expect("nvdec");
            let vic_fd = s.open_device("/dev/nvhost-vic").expect("vic");

            let create_alloc = |s: &mut NvDrvState, va: u64, size: u32| -> u32 {
                let mut c_in = [0u8; 8];
                put_u32_le(&mut c_in, 0, size);
                let mut c_out = [0u8; 8];
                assert_eq!(
                    s.dispatch_ioctl1(
                        &state,
                        nvmap_fd,
                        Ioctl::decode(make_ioctl(0x01, 0x01, 8, true, true)),
                        &c_in,
                        &mut c_out,
                        0
                    )
                    .0,
                    NvResult::Success
                );
                let h = get_u32_le(&c_out, 4);
                let mut a_in = [0u8; 32];
                put_u32_le(&mut a_in, 0, h);
                put_u32_le(&mut a_in, 4, 1);
                put_u32_le(&mut a_in, 12, 0x1000);
                put_u64_le(&mut a_in, 24, va);
                let mut a_out = [0u8; 32];
                assert_eq!(
                    s.dispatch_ioctl1(
                        &state,
                        nvmap_fd,
                        Ioctl::decode(make_ioctl(0x01, 0x04, 32, true, true)),
                        &a_in,
                        &mut a_out,
                        0
                    )
                    .0,
                    NvResult::Success
                );
                h
            };

            let cmd_h = create_alloc(&mut s, 0x8000_0000, 0x1000);
            let dpb_h = create_alloc(&mut s, 0x8000_2000, 0x4000);
            let mut sp_out = [0u8; 8];
            assert_eq!(
                s.dispatch_ioctl1(
                    &state,
                    nvdec_fd,
                    Ioctl::decode((3u32 << 30) | (8u32 << 16) | 0x02),
                    &[0u8; 8],
                    &mut sp_out,
                    0
                )
                .0,
                NvResult::Success
            );
            (
                nvmap_fd,
                nvdec_fd,
                vic_fd,
                cmd_h,
                dpb_h,
                get_u32_le(&sp_out, 4),
            )
        };

        // 1. Sticky Host1x IOVA across NVDEC Map -> Unmap -> VIC Map for the same nvmap handle.
        let io_map = Ioctl::decode((3u32 << 30) | (20u32 << 16) | 0x09);
        let io_unmap = Ioctl::decode((3u32 << 30) | (20u32 << 16) | 0x0A);
        let mut map_in = [0u8; 20];
        put_u32_le(&mut map_in, 0, 1);
        put_u32_le(&mut map_in, 12, dpb_h);
        let mut map_out_nvdec = [0u8; 20];
        let mut map_out_vic = [0u8; 20];
        let mut unmap_out = [0u8; 20];
        let dpb_iova = {
            let mut s = state.lock().expect("lock");
            assert_eq!(
                s.dispatch_ioctl1(&state, nvdec_fd, io_map, &map_in, &mut map_out_nvdec, 0)
                    .0,
                NvResult::Success
            );
            let nvdec_iova = get_u32_le(&map_out_nvdec, 16);
            assert!(nvdec_iova >= MULTIMEDIA_IOVA_BASE);
            assert_eq!(
                s.dispatch_ioctl1(&state, nvdec_fd, io_unmap, &map_in, &mut unmap_out, 0)
                    .0,
                NvResult::Success
            );
            // Map a different handle first on VIC so a non-sticky allocator would shift dpb_h's IOVA!
            let mut map_cmd = [0u8; 20];
            put_u32_le(&mut map_cmd, 0, 1);
            put_u32_le(&mut map_cmd, 12, cmd_h);
            let mut tmp_out = [0u8; 20];
            assert_eq!(
                s.dispatch_ioctl1(&state, vic_fd, io_map, &map_cmd, &mut tmp_out, 0)
                    .0,
                NvResult::Success
            );
            assert_eq!(
                s.dispatch_ioctl1(&state, vic_fd, io_map, &map_in, &mut map_out_vic, 0)
                    .0,
                NvResult::Success
            );
            let vic_iova = get_u32_le(&map_out_vic, 16);
            assert_eq!(
                vic_iova, nvdec_iova,
                "VIC must receive identical sticky 32-bit Host1x IOVA after NVDEC unmap"
            );
            nvdec_iova
        };

        // 2. Real CommandBuffer mm_submit with HOST1X_CLASS_CONTROL wait + NVDEC SetClass + EXECUTE
        let cmd_words = [
            encode_ch_cmd(0, 0, HOST1X_CLASS_CONTROL << 6),
            encode_ch_cmd(4, CONTROL_METHOD_LOAD_SYNCPT_PAYLOAD_32, 0),
            encode_ch_cmd(4, CONTROL_METHOD_WAIT_SYNCPT_32, sp_nvdec),
            encode_ch_cmd(0, 0, HOST1X_CLASS_NVDEC << 6),
            encode_ch_cmd(1, THI_METHOD_SET_METHOD0, 2),
            nvdec_method::SET_APPLICATION_ID,
            3, // H.264
            encode_ch_cmd(1, THI_METHOD_SET_METHOD0, 2),
            nvdec_method::SET_PICTURE_INFO_OFFSET,
            dpb_iova >> 8,
            encode_ch_cmd(1, THI_METHOD_SET_METHOD0, 2),
            nvdec_method::EXECUTE,
            0,
            encode_ch_cmd(4, THI_METHOD_INC_SYNCPT, sp_nvdec),
        ];
        let mut guest_mem = DummyMem {
            base: 0x8000_0000,
            buf: vec![0u8; 0x8000],
        };
        let cmd_bytes = words_to_le_bytes(&cmd_words);
        guest_mem.buf[..cmd_bytes.len()].copy_from_slice(&cmd_bytes);
        guest_mem.buf[0x2000..0x2004].copy_from_slice(&[0xDE, 0xAD, 0xBE, 0xEF]);

        let mut sub_in = vec![0u8; 16 + 12 + 20 + 4];
        put_u32_le(&mut sub_in, 0, 1); // cmd_buf_count
        put_u32_le(&mut sub_in, 8, 1); // syncpt_count
        put_u32_le(&mut sub_in, 12, 1); // fence_count
        put_u32_le(&mut sub_in, 16, cmd_h); // CommandBuffer.memory_id
        put_u32_le(&mut sub_in, 20, 0); // offset
        put_u32_le(&mut sub_in, 24, u32::try_from(cmd_words.len()).unwrap()); // word_count
        put_u32_le(&mut sub_in, 28, sp_nvdec);
        put_u32_le(&mut sub_in, 32, 2); // increments = 2
        let mut sub_out = vec![0u8; sub_in.len()];
        let io_submit = Ioctl::decode((3u32 << 30) | ((sub_in.len() as u32) << 16) | 0x01);
        let pending = {
            let mut s = state.lock().expect("lock");
            let (res, _tag, pending, _zf, _tn) = s.dispatch_ioctl1_with_abi(
                &state,
                nvdec_fd,
                io_submit,
                &sub_in,
                &mut sub_out,
                0,
                false,
            );
            assert_eq!(res, NvResult::Success);
            match pending {
                Some(PendingNvSubmit::Multimedia(p)) => p,
                other => panic!("expected PendingNvSubmit::Multimedia, got {other:?}"),
            }
        };

        let (exec_res, patched_out) = pending.execute(&mut guest_mem);
        assert_eq!(exec_res, NvResult::Success);
        assert_eq!(nvdec_calls.load(Ordering::Relaxed), 1);
        assert_eq!(get_u32_le(&patched_out, 48), 2);
        {
            let mut s = state.lock().expect("lock");
            assert_eq!(s.nvdec_submits(), 1);
            assert_eq!(s.nvdec_errors(), 0);
            assert_eq!(s.syncpoints().slot(sp_nvdec).expect("sp").min_val, 2);
            // Unmap + NVMAP_IOC_FREE evicts sticky IOVA cleanly.
            assert_eq!(
                s.dispatch_ioctl1(&state, vic_fd, io_unmap, &map_in, &mut unmap_out, 0)
                    .0,
                NvResult::Success
            );
            let mut free_in = [0u8; 24];
            put_u32_le(&mut free_in, 0, dpb_h);
            let mut free_out = [0u8; 24];
            assert_eq!(
                s.dispatch_ioctl1(
                    &state,
                    nvmap_fd,
                    Ioctl::decode(make_ioctl(0x01, 0x05, 24, true, true)),
                    &free_in,
                    &mut free_out,
                    0
                )
                .0,
                NvResult::Success
            );
            assert!(!s.host1x_iova.by_handle.contains_key(&dpb_h));
        }
    }

    #[test]
    fn published_syncpoints_mirrors_authoritative_min_val_and_ignores_detached_clones() {
        let mut state = NvDrvState::new();
        let published = state.published_syncpoints();
        let sp = state.syncpoints_mut().allocate_syncpoint().expect("alloc");
        assert_eq!(published.read(sp), Some(0));
        assert_eq!(published.read(MAX_SYNCPOINTS as u32), None);

        // `reserve` raises `max_val` only and must not publish an uncompleted `min_val`.
        assert_eq!(state.syncpoints_mut().reserve(sp, 3), Some(3));
        assert_eq!(published.read(sp), Some(0));

        // `complete` advances `min_val` and publishes immediately.
        assert_eq!(state.syncpoints_mut().complete(sp, 2), Some(2));
        assert_eq!(published.read(sp), Some(2));

        // `complete_from` aggregates local increments into the published mirror.
        let mut local = SyncpointTable::new();
        assert_eq!(local.increment_sync(sp, 5), Some(5));
        state.syncpoints_mut().complete_from(&local);
        assert_eq!(published.read(sp), Some(7));

        // `increment_sync` publishes the synchronized value.
        assert_eq!(state.syncpoints_mut().increment_sync(sp, 2), Some(9));
        assert_eq!(published.read(sp), Some(9));

        // A cloned snapshot table is detached and must not overwrite live published values.
        let mut detached = state.syncpoints().clone();
        assert_eq!(detached.increment_sync(sp, 99), Some(108));
        assert_eq!(published.read(sp), Some(9));

        // Freeing resets the published value back to 0.
        state.syncpoints_mut().free_syncpoint(sp);
        assert_eq!(published.read(sp), Some(0));
    }

    #[test]
    fn drain_gpu_backend_waits_for_in_flight_async_resume_and_unrolls_rejected_kick() {
        use std::sync::mpsc;

        struct GateAsyncResumeBackend {
            notify: Arc<SyncpointNotify>,
            accept: bool,
            resume_started_tx: Option<mpsc::Sender<()>>,
            allow_finish_rx: Option<mpsc::Receiver<()>>,
            drain_called: Arc<AtomicBool>,
            worker: Option<std::thread::JoinHandle<()>>,
        }

        impl Drop for GateAsyncResumeBackend {
            fn drop(&mut self) {
                if let Some(h) = self.worker.take() {
                    let _ = h.join();
                }
            }
        }

        impl NvGpuChannelBackend for GateAsyncResumeBackend {
            fn is_async(&self) -> bool {
                true
            }

            fn kick_resume_parked(&mut self, _channels: Vec<(i32, OwnedNvGpuAsView, u64)>) -> bool {
                if !self.accept {
                    return false;
                }
                let notify = Arc::clone(&self.notify);
                let started_tx = self.resume_started_tx.take().expect("started_tx");
                let finish_rx = self.allow_finish_rx.take().expect("finish_rx");
                self.worker = Some(std::thread::spawn(move || {
                    let _ = started_tx.send(());
                    let _ = finish_rx.recv();
                    notify.end_in_flight();
                    notify.bump_and_notify();
                }));
                true
            }

            fn drain_pending(&mut self) {
                self.drain_called.store(true, Ordering::SeqCst);
                if let Some(h) = self.worker.take() {
                    let _ = h.join();
                }
            }

            fn submit_gpfifo(
                &mut self,
                _channel_fd: i32,
                _entries: &[u64],
                _as_space: &OwnedNvGpuAsView,
                _syncpoints: &mut SyncpointTable,
                _gpu_ticks: u64,
            ) -> NvResult {
                NvResult::Success
            }

            fn read_guest_bytes(
                &mut self,
                _va: GuestVAddr,
                _dst: &mut [u8],
            ) -> Result<(), NvResult> {
                Ok(())
            }
        }

        // Helper: create NvDrvState with one parked HostGpu channel carrying an owed fence.
        let make_parked_state = || -> Arc<Mutex<NvDrvState>> {
            let state = Arc::new(Mutex::new(NvDrvState::new()));
            {
                let mut st = state.lock().unwrap();
                let sp = st.syncpoints_mut().allocate_syncpoint().unwrap();
                let mut gpu = NvHostGpuState::new(sp, false);
                gpu.owed_fences.push_back(1);
                st.open_fds.insert(7, OpenDevice::HostGpu(Box::new(gpu)));
            }
            state
        };

        // 1. Rejected kick (`false`) must balance `in_flight` back to 0.
        {
            let state = make_parked_state();
            let notify = state.lock().unwrap().syncpoint_notify();
            let drain_called = Arc::new(AtomicBool::new(false));
            state
                .lock()
                .unwrap()
                .attach_gpu_backend(Box::new(GateAsyncResumeBackend {
                    notify: Arc::clone(&notify),
                    accept: false,
                    resume_started_tx: None,
                    allow_finish_rx: None,
                    drain_called: Arc::clone(&drain_called),
                    worker: None,
                }));
            assert!(!notify.has_in_flight());
            assert_eq!(resume_parked_gpu_channels(&state), Ok(()));
            assert!(!notify.has_in_flight());
            drain_gpu_backend(&state);
            assert!(!drain_called.load(Ordering::SeqCst));
            let _ = state.lock().unwrap().take_gpu_backend();
        }

        // 2. Accepted async resume holds `in_flight > 0` so concurrent `drain_gpu_backend`
        //    (e.g. during unmap) MUST block until the resume finishes rather than returning early.
        {
            let state = make_parked_state();
            let notify = state.lock().unwrap().syncpoint_notify();
            let drain_called = Arc::new(AtomicBool::new(false));
            let (started_tx, started_rx) = mpsc::channel();
            let (finish_tx, finish_rx) = mpsc::channel();
            state
                .lock()
                .unwrap()
                .attach_gpu_backend(Box::new(GateAsyncResumeBackend {
                    notify: Arc::clone(&notify),
                    accept: true,
                    resume_started_tx: Some(started_tx),
                    allow_finish_rx: Some(finish_rx),
                    drain_called: Arc::clone(&drain_called),
                    worker: None,
                }));

            assert_eq!(resume_parked_gpu_channels(&state), Ok(()));
            started_rx
                .recv_timeout(Duration::from_secs(2))
                .expect("resume worker started");
            assert!(
                notify.has_in_flight(),
                "async ResumeParked must keep in_flight > 0 until completion"
            );

            let state_for_drain = Arc::clone(&state);
            let (drain_done_tx, drain_done_rx) = mpsc::channel();
            let drain_thread = std::thread::spawn(move || {
                drain_gpu_backend(&state_for_drain);
                let _ = drain_done_tx.send(());
            });
            // Drain must stay blocked while resume is still running.
            assert!(
                drain_done_rx
                    .recv_timeout(Duration::from_millis(50))
                    .is_err(),
                "drain_gpu_backend returned early while async ResumeParked was still in flight"
            );

            // Release the resume worker -> drain completes and `in_flight` drops to 0.
            finish_tx.send(()).unwrap();
            drain_done_rx
                .recv_timeout(Duration::from_secs(2))
                .expect("drain_gpu_backend finished after resume completed");
            drain_thread.join().unwrap();
            assert!(drain_called.load(Ordering::SeqCst));
            assert!(!notify.has_in_flight());
            let _ = state.lock().unwrap().take_gpu_backend();
        }
    }

    #[test]
    fn async_unmap_defers_drain_until_cpu_unmap_barrier() {
        struct CountingAsyncBackend {
            drain_calls: Arc<AtomicUsize>,
        }

        impl NvGpuChannelBackend for CountingAsyncBackend {
            fn is_async(&self) -> bool {
                true
            }

            fn drain_pending(&mut self) {
                self.drain_calls.fetch_add(1, Ordering::SeqCst);
            }

            fn submit_gpfifo(
                &mut self,
                _channel_fd: i32,
                _entries: &[u64],
                _as_space: &OwnedNvGpuAsView,
                _syncpoints: &mut SyncpointTable,
                _gpu_ticks: u64,
            ) -> NvResult {
                NvResult::Success
            }

            fn read_guest_bytes(
                &mut self,
                _va: GuestVAddr,
                _dst: &mut [u8],
            ) -> Result<(), NvResult> {
                Ok(())
            }
        }

        let state = Arc::new(Mutex::new(NvDrvState::new()));
        let drain_calls = Arc::new(AtomicUsize::new(0));
        let notify = {
            let mut st = state.lock().unwrap();
            st.attach_gpu_backend(Box::new(CountingAsyncBackend {
                drain_calls: Arc::clone(&drain_calls),
            }));
            st.syncpoint_notify()
        };

        let as_fd = {
            let mut st = state.lock().unwrap();
            let as_fd = st.open_device("/dev/nvhost-as-gpu").unwrap();
            let mut alloc_ex = [0u8; 40];
            put_u32_le(&mut alloc_ex, 8, 0x1_0000);
            let mut out = [0u8; 40];
            assert_eq!(
                st.as_alloc_as_ex(as_fd, &alloc_ex, &mut out, true),
                NvResult::Success
            );
            let mem_id = st.nvmap.create_handle(0x4000).unwrap();
            assert_eq!(st.nvmap.alloc_native(mem_id, 0x4000_0000), NvResult::Success);
            assert_eq!(
                st.as_map_native_4k(as_fd, mem_id, NATIVE_VA_START, 0, 0x4000, 0),
                NvResult::Success
            );
            as_fd
        };

        // Simulate an in-flight async GPU submit.
        notify.begin_in_flight();
        assert!(!notify.has_pending_async_unmap());
        // No unmap happened yet, so conditional barrier must be a no-op.
        drain_gpu_backend_if_unmap_pending(&state);
        assert_eq!(drain_calls.load(Ordering::SeqCst), 0);

        // GPU VA unmap completes without draining the backend under the kernel lock,
        // while marking `has_pending_async_unmap()` for CPU memory reclaim barriers.
        assert_eq!(
            state
                .lock()
                .unwrap()
                .as_unmap_native_4k(as_fd, NATIVE_VA_START, 0x4000),
            NvResult::Success
        );
        assert_eq!(drain_calls.load(Ordering::SeqCst), 0);
        assert!(notify.has_pending_async_unmap());

        // CPU unmap barrier drains exactly once and clears pending status.
        drain_gpu_backend_if_unmap_pending(&state);
        assert_eq!(drain_calls.load(Ordering::SeqCst), 1);
        assert!(!notify.has_pending_async_unmap());

        // Repeated barrier without another unmap does not drain again.
        drain_gpu_backend_if_unmap_pending(&state);
        assert_eq!(drain_calls.load(Ordering::SeqCst), 1);

        notify.end_in_flight();
        let _ = state.lock().unwrap().take_gpu_backend();
    }
}
