//! Horizon OS 64-bit Supervisor Call (SVC) identifiers, `svcGetInfo` queries, and pure
//! [`KernelState`] dispatcher.
//!
//! ABI numbers verified against `Vibeden/src/core/hle/kernel/svc.h` and `svc_types.h`.
//! Enforces lock-free guest RAM separation (`[B2]`): SVCs that touch guest memory outside
//! `KernelLock` operate on pre-copied buffers, explicit [`SvcEffect`] handoffs, or the 3-step
//! `PendingZero` protocol.

use std::collections::BTreeMap;

use viberden_hw_spec::{DramLayout, PlatformFacts};
use viberden_memory_model::MappingEpochClock;
use viberden_state::StateError;
use viberden_types::{
    ByteLen, GUEST_PAGE_MASK, GUEST_PAGE_SIZE, GuestVAddr, KernelObjectHandle, MappingEpoch,
    Platform, SlotMap, TitleId,
};

use crate::handle_table::{
    GuestHandle, HandleTableError, INVALID_GUEST_HANDLE, KHandleTable, ResolvedHandle,
};
use crate::kernel_objects::{
    IDEAL_CORE_DONT_CARE, KClientPort, KClientSession, KEvent, KObject, KResourceLimit,
    KSharedMemory, KThread, KTransferMemory, KWritableEvent, KernelObjectStore, LimitableResource,
    ThreadActivity, ThreadState, valid_core_mask,
};
use crate::memory_types::{MemoryAttribute, MemoryInfo, MemoryPermission, MemoryState, PageInfo};
use crate::page_table::{
    HOS_REGION_ALIGNMENT, HeapResizeOutcome, KPageTable, PageTableConfig, PageTableError,
};
use crate::published_table::{MappingChangeBatch, PublishedPageTable, VaMappingUpdate};
use crate::result::ResultCode;
use crate::scheduler::{KernelScheduler, ThreadCreateParams, WaitSyncOutcome};
use crate::services::FramesShown;
use crate::user_mutex::{
    ArbitrateLockRequest, ArbitrationType, HANDLE_WAIT_MASK, SignalType, UserWordMemory,
    WaitForAddressParams, WaitProcessWideKeyParams, arbitrate_lock_with_owner, arbitrate_unlock,
    signal_process_wide_key_with_handles, signal_to_address, wait_for_address,
    wait_process_wide_key_atomic,
};

mod reply_delay;

use reply_delay::FrameWait;

/// Bounded maximum number of recorded `svcBreak` events retained by [`KernelState`].
pub const MAX_BREAK_EVENTS: usize = 64;
/// Bounded maximum number of recorded `svcOutputDebugString` messages retained by [`KernelState`].
pub const MAX_DEBUG_LOG_ENTRIES: usize = 256;
/// Maximum byte length accepted per `svcOutputDebugString` entry.
pub const MAX_DEBUG_STRING_BYTES: usize = 4096;
/// Maximum handle count accepted by `svcWaitSynchronization` (`0x40`).
pub const MAX_WAIT_HANDLES: usize = 0x40;

/// Horizon OS 64-bit SVC immediate numbers (`Vibeden/src/core/hle/kernel/svc.h`).
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum SvcId {
    /// `svcSetHeapSize` (`0x01`).
    SetHeapSize = 0x01,
    /// `svcSetMemoryPermission` (`0x02`).
    SetMemoryPermission = 0x02,
    /// `svcSetMemoryAttribute` (`0x03`).
    SetMemoryAttribute = 0x03,
    /// `svcMapMemory` (`0x04`).
    MapMemory = 0x04,
    /// `svcUnmapMemory` (`0x05`).
    UnmapMemory = 0x05,
    /// `svcQueryMemory` (`0x06`).
    QueryMemory = 0x06,
    /// `svcExitProcess` (`0x07`).
    ExitProcess = 0x07,
    /// `svcCreateThread` (`0x08`).
    CreateThread = 0x08,
    /// `svcStartThread` (`0x09`).
    StartThread = 0x09,
    /// `svcExitThread` (`0x0A`).
    ExitThread = 0x0A,
    /// `svcSleepThread` (`0x0B`).
    SleepThread = 0x0B,
    /// `svcGetThreadPriority` (`0x0C`).
    GetThreadPriority = 0x0C,
    /// `svcSetThreadPriority` (`0x0D`).
    SetThreadPriority = 0x0D,
    /// `svcGetThreadCoreMask` (`0x0E`).
    GetThreadCoreMask = 0x0E,
    /// `svcSetThreadCoreMask` (`0x0F`).
    SetThreadCoreMask = 0x0F,
    /// `svcGetCurrentProcessorNumber` (`0x10`).
    GetCurrentProcessorNumber = 0x10,
    /// `svcSignalEvent` (`0x11`).
    SignalEvent = 0x11,
    /// `svcClearEvent` (`0x12`).
    ClearEvent = 0x12,
    /// `svcMapSharedMemory` (`0x13`).
    MapSharedMemory = 0x13,
    /// `svcUnmapSharedMemory` (`0x14`).
    UnmapSharedMemory = 0x14,
    /// `svcCreateTransferMemory` (`0x15`).
    CreateTransferMemory = 0x15,
    /// `svcCloseHandle` (`0x16`).
    CloseHandle = 0x16,
    /// `svcResetSignal` (`0x17`).
    ResetSignal = 0x17,
    /// `svcWaitSynchronization` (`0x18`).
    WaitSynchronization = 0x18,
    /// `svcCancelSynchronization` (`0x19`).
    CancelSynchronization = 0x19,
    /// `svcArbitrateLock` (`0x1A`).
    ArbitrateLock = 0x1A,
    /// `svcArbitrateUnlock` (`0x1B`).
    ArbitrateUnlock = 0x1B,
    /// `svcWaitProcessWideKeyAtomic` (`0x1C`).
    WaitProcessWideKeyAtomic = 0x1C,
    /// `svcSignalProcessWideKey` (`0x1D`).
    SignalProcessWideKey = 0x1D,
    /// `svcGetSystemTick` (`0x1E`).
    GetSystemTick = 0x1E,
    /// `svcConnectToNamedPort` (`0x1F`).
    ConnectToNamedPort = 0x1F,
    /// `svcSendSyncRequest` (`0x21`).
    SendSyncRequest = 0x21,
    /// `svcSendSyncRequestWithUserBuffer` (`0x22`).
    SendSyncRequestWithUserBuffer = 0x22,
    /// `svcGetProcessId` (`0x24`).
    GetProcessId = 0x24,
    /// `svcGetThreadId` (`0x25`).
    GetThreadId = 0x25,
    /// `svcBreak` (`0x26`).
    Break = 0x26,
    /// `svcOutputDebugString` (`0x27`).
    OutputDebugString = 0x27,
    /// `svcGetInfo` (`0x29`).
    GetInfo = 0x29,
    /// `svcFlushEntireDataCache` (`0x2A`).
    FlushEntireDataCache = 0x2A,
    /// `svcFlushDataCache` (`0x2B`).
    FlushDataCache = 0x2B,
    /// `svcMapPhysicalMemory` (`0x2C`).
    MapPhysicalMemory = 0x2C,
    /// `svcUnmapPhysicalMemory` (`0x2D`).
    UnmapPhysicalMemory = 0x2D,
    /// `svcGetResourceLimitLimitValue` (`0x30`).
    GetResourceLimitLimitValue = 0x30,
    /// `svcGetResourceLimitCurrentValue` (`0x31`).
    GetResourceLimitCurrentValue = 0x31,
    /// `svcSetThreadActivity` (`0x32`).
    SetThreadActivity = 0x32,
    /// `svcGetThreadContext3` (`0x33`).
    GetThreadContext3 = 0x33,
    /// `svcWaitForAddress` (`0x34`).
    WaitForAddress = 0x34,
    /// `svcSignalToAddress` (`0x35`).
    SignalToAddress = 0x35,
    /// `svcSynchronizePreemptionState` (`0x36`).
    SynchronizePreemptionState = 0x36,
    /// `svcCreateEvent` (`0x45`).
    CreateEvent = 0x45,
    /// `svcMapTransferMemory` (`0x51`).
    MapTransferMemory = 0x51,
    /// `svcUnmapTransferMemory` (`0x52`).
    UnmapTransferMemory = 0x52,
    /// `svcFlushProcessDataCache` (`0x5F`).
    FlushProcessDataCache = 0x5F,
    /// `svcSetGpuMemoryAttribute` (`0x80`, Switch 2 / NX2).
    SetGpuMemoryAttribute = 0x80,
}

impl SvcId {
    /// Decodes a raw 8-bit SVC immediate into a known core [`SvcId`], returning `None` for
    /// unimplemented or unknown immediates.
    #[must_use]
    pub const fn from_imm(imm: u8) -> Option<Self> {
        match imm {
            0x01 => Some(Self::SetHeapSize),
            0x02 => Some(Self::SetMemoryPermission),
            0x03 => Some(Self::SetMemoryAttribute),
            0x04 => Some(Self::MapMemory),
            0x05 => Some(Self::UnmapMemory),
            0x06 => Some(Self::QueryMemory),
            0x07 => Some(Self::ExitProcess),
            0x08 => Some(Self::CreateThread),
            0x09 => Some(Self::StartThread),
            0x0A => Some(Self::ExitThread),
            0x0B => Some(Self::SleepThread),
            0x0C => Some(Self::GetThreadPriority),
            0x0D => Some(Self::SetThreadPriority),
            0x0E => Some(Self::GetThreadCoreMask),
            0x0F => Some(Self::SetThreadCoreMask),
            0x10 => Some(Self::GetCurrentProcessorNumber),
            0x11 => Some(Self::SignalEvent),
            0x12 => Some(Self::ClearEvent),
            0x13 => Some(Self::MapSharedMemory),
            0x14 => Some(Self::UnmapSharedMemory),
            0x15 => Some(Self::CreateTransferMemory),
            0x16 => Some(Self::CloseHandle),
            0x17 => Some(Self::ResetSignal),
            0x18 => Some(Self::WaitSynchronization),
            0x19 => Some(Self::CancelSynchronization),
            0x1A => Some(Self::ArbitrateLock),
            0x1B => Some(Self::ArbitrateUnlock),
            0x1C => Some(Self::WaitProcessWideKeyAtomic),
            0x1D => Some(Self::SignalProcessWideKey),
            0x1E => Some(Self::GetSystemTick),
            0x1F => Some(Self::ConnectToNamedPort),
            0x21 => Some(Self::SendSyncRequest),
            0x22 => Some(Self::SendSyncRequestWithUserBuffer),
            0x24 => Some(Self::GetProcessId),
            0x25 => Some(Self::GetThreadId),
            0x26 => Some(Self::Break),
            0x27 => Some(Self::OutputDebugString),
            0x29 => Some(Self::GetInfo),
            0x2A => Some(Self::FlushEntireDataCache),
            0x2B => Some(Self::FlushDataCache),
            0x2C => Some(Self::MapPhysicalMemory),
            0x2D => Some(Self::UnmapPhysicalMemory),
            0x30 => Some(Self::GetResourceLimitLimitValue),
            0x31 => Some(Self::GetResourceLimitCurrentValue),
            0x32 => Some(Self::SetThreadActivity),
            0x33 => Some(Self::GetThreadContext3),
            0x34 => Some(Self::WaitForAddress),
            0x35 => Some(Self::SignalToAddress),
            0x36 => Some(Self::SynchronizePreemptionState),
            0x45 => Some(Self::CreateEvent),
            0x51 => Some(Self::MapTransferMemory),
            0x52 => Some(Self::UnmapTransferMemory),
            0x5F => Some(Self::FlushProcessDataCache),
            0x80 => Some(Self::SetGpuMemoryAttribute),
            _ => None,
        }
    }

    /// Returns the raw 8-bit SVC immediate value.
    #[must_use]
    pub const fn as_u8(self) -> u8 {
        self as u8
    }

    /// Returns a concise static display name for `imm` (`"Unknown"` when unmapped).
    #[must_use]
    pub const fn name_for_imm(imm: u8) -> &'static str {
        match Self::from_imm(imm) {
            Some(Self::SetHeapSize) => "SetHeapSize",
            Some(Self::SetMemoryPermission) => "SetMemoryPermission",
            Some(Self::SetMemoryAttribute) => "SetMemoryAttribute",
            Some(Self::MapMemory) => "MapMemory",
            Some(Self::UnmapMemory) => "UnmapMemory",
            Some(Self::QueryMemory) => "QueryMemory",
            Some(Self::ExitProcess) => "ExitProcess",
            Some(Self::CreateThread) => "CreateThread",
            Some(Self::StartThread) => "StartThread",
            Some(Self::ExitThread) => "ExitThread",
            Some(Self::SleepThread) => "SleepThread",
            Some(Self::GetThreadPriority) => "GetThreadPriority",
            Some(Self::SetThreadPriority) => "SetThreadPriority",
            Some(Self::GetThreadCoreMask) => "GetThreadCoreMask",
            Some(Self::SetThreadCoreMask) => "SetThreadCoreMask",
            Some(Self::GetCurrentProcessorNumber) => "GetCurrentProcessorNumber",
            Some(Self::SignalEvent) => "SignalEvent",
            Some(Self::ClearEvent) => "ClearEvent",
            Some(Self::MapSharedMemory) => "MapSharedMemory",
            Some(Self::UnmapSharedMemory) => "UnmapSharedMemory",
            Some(Self::CreateTransferMemory) => "CreateTransferMemory",
            Some(Self::CloseHandle) => "CloseHandle",
            Some(Self::ResetSignal) => "ResetSignal",
            Some(Self::WaitSynchronization) => "WaitSynchronization",
            Some(Self::CancelSynchronization) => "CancelSynchronization",
            Some(Self::ArbitrateLock) => "ArbitrateLock",
            Some(Self::ArbitrateUnlock) => "ArbitrateUnlock",
            Some(Self::WaitProcessWideKeyAtomic) => "WaitProcessWideKeyAtomic",
            Some(Self::SignalProcessWideKey) => "SignalProcessWideKey",
            Some(Self::GetSystemTick) => "GetSystemTick",
            Some(Self::ConnectToNamedPort) => "ConnectToNamedPort",
            Some(Self::SendSyncRequest) => "SendSyncRequest",
            Some(Self::SendSyncRequestWithUserBuffer) => "SendSyncRequestWithUserBuffer",
            Some(Self::GetProcessId) => "GetProcessId",
            Some(Self::GetThreadId) => "GetThreadId",
            Some(Self::Break) => "Break",
            Some(Self::OutputDebugString) => "OutputDebugString",
            Some(Self::GetInfo) => "GetInfo",
            Some(Self::FlushEntireDataCache) => "FlushEntireDataCache",
            Some(Self::FlushDataCache) => "FlushDataCache",
            Some(Self::MapPhysicalMemory) => "MapPhysicalMemory",
            Some(Self::UnmapPhysicalMemory) => "UnmapPhysicalMemory",
            Some(Self::GetResourceLimitLimitValue) => "GetResourceLimitLimitValue",
            Some(Self::GetResourceLimitCurrentValue) => "GetResourceLimitCurrentValue",
            Some(Self::SetThreadActivity) => "SetThreadActivity",
            Some(Self::GetThreadContext3) => "GetThreadContext3",
            Some(Self::WaitForAddress) => "WaitForAddress",
            Some(Self::SignalToAddress) => "SignalToAddress",
            Some(Self::SynchronizePreemptionState) => "SynchronizePreemptionState",
            Some(Self::CreateEvent) => "CreateEvent",
            Some(Self::MapTransferMemory) => "MapTransferMemory",
            Some(Self::UnmapTransferMemory) => "UnmapTransferMemory",
            Some(Self::FlushProcessDataCache) => "FlushProcessDataCache",
            Some(Self::SetGpuMemoryAttribute) => "SetGpuMemoryAttribute",
            None => "Unknown",
        }
    }
}

/// Horizon OS `svcGetInfo` query identifiers (`Vibeden/src/core/hle/kernel/svc_types.h`).
#[repr(u32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum InfoType {
    /// Application CPU core mask (`0`).
    CoreMask = 0,
    /// Permitted thread priority mask (`1`).
    PriorityMask = 1,
    /// Alias region base address (`2`).
    AliasRegionAddress = 2,
    /// Alias region size in bytes (`3`).
    AliasRegionSize = 3,
    /// Heap region base address (`4`).
    HeapRegionAddress = 4,
    /// Heap region size in bytes (`5`).
    HeapRegionSize = 5,
    /// Total application memory pool size (`6`).
    TotalMemorySize = 6,
    /// Currently used application memory size (`7`).
    UsedMemorySize = 7,
    /// Whether a debugger is attached (`8`).
    DebuggerAttached = 8,
    /// Process resource limit handle (`9`).
    ResourceLimit = 9,
    /// Idle tick count (`10`).
    IdleTickCount = 10,
    /// Process random entropy (`11`, `sub_id` in `0..=3`).
    RandomEntropy = 11,
    /// ASLR region base address (`12`).
    AslrRegionAddress = 12,
    /// ASLR region size in bytes (`13`).
    AslrRegionSize = 13,
    /// Stack region base address (`14`).
    StackRegionAddress = 14,
    /// Stack region size in bytes (`15`).
    StackRegionSize = 15,
    /// Total system resource size (`16`).
    SystemResourceSizeTotal = 16,
    /// Used system resource size (`17`).
    SystemResourceSizeUsed = 17,
    /// Title / program identifier (`18`).
    ProgramId = 18,
    /// Initial process ID range (`19`).
    InitialProcessIdRange = 19,
    /// User exception context address (`20`).
    UserExceptionContextAddress = 20,
    /// Total non-system memory pool size (`21`).
    TotalNonSystemMemorySize = 21,
    /// Used non-system memory size (`22`).
    UsedNonSystemMemorySize = 22,
    /// Whether the process is an application (`23`).
    IsApplication = 23,
    /// Number of free thread slots remaining (`24`).
    FreeThreadCount = 24,
    /// Thread CPU tick count (`25`).
    ThreadTickCount = 25,
    /// Alias region extra size (`28`).
    AliasRegionExtraSize = 28,
    /// Switch 2 remote region start (`29`); identified from the extended SDK's
    /// `RemoteRegionManager` (`Vibeden` `svc_info.cpp`).
    RemoteRegionAddress = 29,
    /// Switch 2 remote region size (`30`).
    RemoteRegionSize = 30,
    /// Switch 2 remote memory in use (`31`).
    RemoteMemoryUsed = 31,
    /// Switch 2 remote memory total (`32`).
    RemoteMemoryTotal = 32,
    /// Switch 2 memory mapping alignment (`33`).
    MemoryMappingAlignment = 33,
}

impl InfoType {
    /// Decodes a raw `u32` info type, failing closed (`None`) on unknown values.
    #[must_use]
    pub const fn from_raw(raw: u32) -> Option<Self> {
        match raw {
            0 => Some(Self::CoreMask),
            1 => Some(Self::PriorityMask),
            2 => Some(Self::AliasRegionAddress),
            3 => Some(Self::AliasRegionSize),
            4 => Some(Self::HeapRegionAddress),
            5 => Some(Self::HeapRegionSize),
            6 => Some(Self::TotalMemorySize),
            7 => Some(Self::UsedMemorySize),
            8 => Some(Self::DebuggerAttached),
            9 => Some(Self::ResourceLimit),
            10 => Some(Self::IdleTickCount),
            11 => Some(Self::RandomEntropy),
            12 => Some(Self::AslrRegionAddress),
            13 => Some(Self::AslrRegionSize),
            14 => Some(Self::StackRegionAddress),
            15 => Some(Self::StackRegionSize),
            16 => Some(Self::SystemResourceSizeTotal),
            17 => Some(Self::SystemResourceSizeUsed),
            18 => Some(Self::ProgramId),
            19 => Some(Self::InitialProcessIdRange),
            20 => Some(Self::UserExceptionContextAddress),
            21 => Some(Self::TotalNonSystemMemorySize),
            22 => Some(Self::UsedNonSystemMemorySize),
            23 => Some(Self::IsApplication),
            24 => Some(Self::FreeThreadCount),
            25 => Some(Self::ThreadTickCount),
            28 => Some(Self::AliasRegionExtraSize),
            29 => Some(Self::RemoteRegionAddress),
            30 => Some(Self::RemoteRegionSize),
            31 => Some(Self::RemoteMemoryUsed),
            32 => Some(Self::RemoteMemoryTotal),
            33 => Some(Self::MemoryMappingAlignment),
            _ => None,
        }
    }
}

/// Recorded `svcBreak` diagnostic event.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, viberden_state::SaveState)]
pub struct BreakEvent {
    /// Raw break reason word (`X0`).
    pub reason: u32,
    /// Optional guest pointer argument (`X1`).
    pub address: u64,
    /// Optional size argument (`X2`).
    pub size: u64,
    /// Optional 32-bit little-endian payload read from `address` when `size == 4` (e.g. Horizon
    /// `ResultCode` passed by `libnx::diagAbortWithResult`).
    pub payload_u32: Option<u32>,
}

/// Configuration for initializing a pure [`KernelState`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct KernelConfig {
    /// 39-bit process page table configuration.
    pub page_table: PageTableConfig,
    /// Process handle table capacity (`1..=1024`).
    pub handle_table_size: u16,
    /// Maximum live kernel objects in [`KernelObjectStore`].
    pub max_kernel_objects: u32,
    /// Maximum thread resource limit (used for `InfoType::FreeThreadCount`).
    pub max_threads: u32,
    /// Process title / program ID (`InfoType::ProgramId`).
    pub program_id: TitleId,
    /// Kernel process ID (`svcGetProcessId`).
    pub process_id: u64,
}

/// Typed request for [`KernelState::dispatch_svc`].
///
/// Guest memory inputs (handle arrays, port names, debug strings) are pre-copied outside
/// `KernelLock` by the caller so [`KernelState`] never holds a lock over guest RAM (`[B2]`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SvcRequest {
    /// `svcSetHeapSize(size)`
    SetHeapSize {
        /// Requested total heap size in bytes.
        size: ByteLen,
    },
    /// `svcSetMemoryPermission(addr, size, perm)`
    SetMemoryPermission {
        /// Base virtual address.
        addr: GuestVAddr,
        /// Byte length.
        size: ByteLen,
        /// Requested permission bits.
        permission: MemoryPermission,
    },
    /// `svcSetMemoryAttribute(addr, size, mask, value)`
    SetMemoryAttribute {
        /// Base virtual address.
        addr: GuestVAddr,
        /// Byte length.
        size: ByteLen,
        /// Attribute mask.
        mask: MemoryAttribute,
        /// Attribute value.
        value: MemoryAttribute,
    },
    /// `svcSetGpuMemoryAttribute(addr, size, mask, value)` (`0x80`, Switch 2).
    SetGpuMemoryAttribute {
        /// Base virtual address.
        addr: GuestVAddr,
        /// Byte length.
        size: ByteLen,
        /// Attribute mask (only `MemoryAttribute::GPU_ACCESSIBLE` = `0x20`).
        mask: MemoryAttribute,
        /// Attribute value (`0` or `0x20`).
        value: MemoryAttribute,
    },
    /// `svcMapMemory(dst, src, size)`
    MapMemory {
        /// Destination virtual address inside `stack_region`.
        dst: GuestVAddr,
        /// Source virtual address.
        src: GuestVAddr,
        /// Byte length.
        size: ByteLen,
    },
    /// `svcUnmapMemory(dst, src, size)`
    UnmapMemory {
        /// Destination virtual address inside `stack_region`.
        dst: GuestVAddr,
        /// Source virtual address.
        src: GuestVAddr,
        /// Byte length.
        size: ByteLen,
    },
    /// `svcQueryMemory(addr)`
    QueryMemory {
        /// Queried guest virtual address.
        addr: GuestVAddr,
    },
    /// `svcExitProcess()`
    ExitProcess,
    /// `svcCreateThread(...)`
    CreateThread(ThreadCreateParams),
    /// `svcStartThread(handle)`
    StartThread {
        /// Raw 32-bit guest thread handle.
        handle: u32,
    },
    /// `svcExitThread()`
    ExitThread,
    /// `svcSleepThread(ns)`
    SleepThread {
        /// Sleep duration in nanoseconds (`<= 0` yields).
        timeout_ns: i64,
    },
    /// `svcGetThreadPriority(handle)`
    GetThreadPriority {
        /// Raw 32-bit guest thread handle (supports `CURRENT_THREAD`).
        handle: u32,
    },
    /// `svcSetThreadPriority(handle, priority)`
    SetThreadPriority {
        /// Raw 32-bit guest thread handle (supports `CURRENT_THREAD`).
        handle: u32,
        /// New priority (`0..=63`).
        priority: u8,
    },
    /// `svcGetThreadCoreMask(handle)`
    GetThreadCoreMask {
        /// Raw 32-bit guest thread handle (supports `CURRENT_THREAD`).
        handle: u32,
    },
    /// `svcSetThreadCoreMask(handle, ideal_core, affinity_mask)`
    SetThreadCoreMask {
        /// Raw 32-bit guest thread handle (supports `CURRENT_THREAD`).
        handle: u32,
        /// New ideal core (`0..core_count` or sentinel).
        ideal_core: i32,
        /// New core affinity bitmask.
        affinity_mask: u64,
    },
    /// `svcGetCurrentProcessorNumber()`
    GetCurrentProcessorNumber,
    /// `svcSignalEvent(handle)`
    SignalEvent {
        /// Raw 32-bit guest event handle.
        handle: u32,
    },
    /// `svcClearEvent(handle)`
    ClearEvent {
        /// Raw 32-bit guest event handle.
        handle: u32,
    },
    /// `svcMapSharedMemory(handle, addr, size, perm)`
    MapSharedMemory {
        /// Raw 32-bit guest shared memory handle.
        handle: u32,
        /// Target guest virtual address.
        addr: GuestVAddr,
        /// Byte length.
        size: ByteLen,
        /// Requested mapping permission.
        permission: MemoryPermission,
    },
    /// `svcUnmapSharedMemory(handle, addr, size)`
    UnmapSharedMemory {
        /// Raw 32-bit guest shared memory handle.
        handle: u32,
        /// Mapped guest virtual address.
        addr: GuestVAddr,
        /// Byte length.
        size: ByteLen,
    },
    /// `svcCreateTransferMemory(addr, size, perm)`
    CreateTransferMemory {
        /// Base guest virtual address.
        addr: GuestVAddr,
        /// Byte length.
        size: ByteLen,
        /// Permission granted to the receiver.
        permission: MemoryPermission,
    },
    /// `svcCloseHandle(handle)`
    CloseHandle {
        /// Raw 32-bit guest handle.
        handle: u32,
    },
    /// `svcResetSignal(handle)`
    ResetSignal {
        /// Raw 32-bit guest handle.
        handle: u32,
    },
    /// `svcWaitSynchronization(handles, timeout_ns)` (handle array pre-copied outside lock).
    WaitSynchronization {
        /// Pre-copied guest handle array.
        handles: Vec<u32>,
        /// Timeout in nanoseconds (`< 0` infinite, `0` poll, `> 0` relative).
        timeout_ns: i64,
    },
    /// `svcCancelSynchronization(handle)`
    CancelSynchronization {
        /// Raw 32-bit guest thread handle.
        handle: u32,
    },
    /// `svcCreateEvent()`
    CreateEvent,
    /// `svcArbitrateLock(holding_handle, mutex_addr, requesting_handle)`
    ArbitrateLock {
        /// Expected current owner handle.
        holding_handle: u32,
        /// Guest mutex word address.
        mutex_addr: GuestVAddr,
        /// Requesting thread's guest handle.
        requesting_handle: u32,
    },
    /// `svcArbitrateUnlock(mutex_addr)`
    ArbitrateUnlock {
        /// Guest mutex word address.
        mutex_addr: GuestVAddr,
    },
    /// `svcWaitProcessWideKeyAtomic(mutex_addr, condvar_addr, thread_handle, timeout_ns)`
    WaitProcessWideKeyAtomic {
        /// Guest mutex word address.
        mutex_addr: GuestVAddr,
        /// Guest condition variable address.
        condvar_addr: GuestVAddr,
        /// Calling thread's guest handle.
        thread_handle: u32,
        /// Timeout in nanoseconds.
        timeout_ns: i64,
    },
    /// `svcSignalProcessWideKey(condvar_addr, count)`
    SignalProcessWideKey {
        /// Guest condition variable address.
        condvar_addr: GuestVAddr,
        /// Number of waiters to wake (`<= 0` wakes all).
        count: i32,
    },
    /// `svcGetSystemTick()`
    GetSystemTick,
    /// `svcConnectToNamedPort(name)` (port name pre-copied outside lock).
    ConnectToNamedPort {
        /// Pre-copied port name.
        name: String,
    },
    /// `svcSendSyncRequest(session_handle)`
    SendSyncRequest {
        /// Raw 32-bit guest session handle.
        session_handle: u32,
    },
    /// `svcSendSyncRequestWithUserBuffer(message_buffer, message_buffer_size, session_handle)`
    SendSyncRequestWithUserBuffer {
        /// Guest user-space IPC message buffer address.
        message_buffer: GuestVAddr,
        /// Byte length of the user-space IPC message buffer.
        message_buffer_size: ByteLen,
        /// Raw 32-bit guest session handle.
        session_handle: u32,
    },
    /// `svcFlushEntireDataCache()`
    FlushEntireDataCache,
    /// `svcFlushDataCache(addr, size)`
    FlushDataCache {
        /// Guest virtual base address.
        addr: GuestVAddr,
        /// Byte length.
        size: ByteLen,
    },
    /// `svcMapPhysicalMemory(addr, size)`
    MapPhysicalMemory {
        /// Guest virtual base address inside `alias_region`.
        addr: GuestVAddr,
        /// Byte length.
        size: ByteLen,
    },
    /// `svcUnmapPhysicalMemory(addr, size)`
    UnmapPhysicalMemory {
        /// Guest virtual base address inside `alias_region`.
        addr: GuestVAddr,
        /// Byte length.
        size: ByteLen,
    },
    /// `svcGetResourceLimitLimitValue(handle, resource)`
    GetResourceLimitLimitValue {
        /// Raw 32-bit `KResourceLimit` handle.
        handle: u32,
        /// Raw `LimitableResource` enum discriminant.
        resource: u32,
    },
    /// `svcGetResourceLimitCurrentValue(handle, resource)`
    GetResourceLimitCurrentValue {
        /// Raw 32-bit `KResourceLimit` handle.
        handle: u32,
        /// Raw `LimitableResource` enum discriminant.
        resource: u32,
    },
    /// `svcSetThreadActivity(handle, activity)`
    SetThreadActivity {
        /// Raw 32-bit target thread handle.
        handle: u32,
        /// Raw `ThreadActivity` enum discriminant.
        activity: u32,
    },
    /// `svcGetThreadContext3(out_context, handle)`
    GetThreadContext3 {
        /// Guest virtual address of `0x320`-byte output `ThreadContext`.
        out_context: GuestVAddr,
        /// Raw 32-bit target thread handle.
        handle: u32,
    },
    /// `svcWaitForAddress(addr, arb_type, value, timeout_ns)`
    WaitForAddress {
        /// Guest user-space arbitration address.
        addr: GuestVAddr,
        /// Raw `ArbitrationType` enum discriminant.
        arb_type: u32,
        /// Comparison value.
        value: i64,
        /// Timeout in nanoseconds.
        timeout_ns: i64,
    },
    /// `svcSignalToAddress(addr, signal_type, value, count)`
    SignalToAddress {
        /// Guest user-space arbitration address.
        addr: GuestVAddr,
        /// Raw `SignalType` enum discriminant.
        signal_type: u32,
        /// Comparison value.
        value: i32,
        /// Number of waiters to wake (`<= 0` wakes all).
        count: i32,
    },
    /// `svcSynchronizePreemptionState()`
    SynchronizePreemptionState,
    /// `svcMapTransferMemory(handle, addr, size, permission)`
    MapTransferMemory {
        /// Raw 32-bit `KTransferMemory` handle.
        handle: u32,
        /// Target guest virtual address.
        addr: GuestVAddr,
        /// Byte length.
        size: ByteLen,
        /// Mapping permission.
        permission: MemoryPermission,
    },
    /// `svcUnmapTransferMemory(handle, addr, size)`
    UnmapTransferMemory {
        /// Raw 32-bit `KTransferMemory` handle.
        handle: u32,
        /// Mapped guest virtual address.
        addr: GuestVAddr,
        /// Byte length.
        size: ByteLen,
    },
    /// `svcFlushProcessDataCache(handle, addr, size)`
    FlushProcessDataCache {
        /// Raw 32-bit process handle.
        handle: u32,
        /// Guest virtual base address.
        addr: GuestVAddr,
        /// Byte length.
        size: ByteLen,
    },
    /// `svcGetProcessId(handle)`
    GetProcessId {
        /// Raw 32-bit process or thread handle.
        handle: u32,
    },
    /// `svcGetThreadId(handle)`
    GetThreadId {
        /// Raw 32-bit thread handle.
        handle: u32,
    },
    /// `svcBreak(reason, address, size)`
    Break {
        /// Raw break reason word.
        reason: u32,
        /// Optional guest address.
        address: u64,
        /// Optional size.
        size: u64,
        /// Optional 32-bit payload pre-copied from `address` when `size == 4`.
        payload_u32: Option<u32>,
    },
    /// `svcOutputDebugString(bytes)` (message pre-copied outside lock).
    OutputDebugString {
        /// Pre-copied UTF-8/raw debug string bytes.
        bytes: Vec<u8>,
    },
    /// `svcGetInfo(info_type, handle, info_sub_id)`
    GetInfo {
        /// Raw `InfoType` discriminant.
        info_type: u32,
        /// Raw handle (typically `0` or `CURRENT_PROCESS`).
        handle: u32,
        /// Sub-identifier (`0` for most info types; `0..=3` for `RandomEntropy`).
        info_sub_id: u64,
    },
    /// Any unknown or unimplemented SVC immediate.
    Unknown {
        /// Raw 8-bit SVC immediate.
        imm: u8,
    },
}

impl SvcRequest {
    /// Returns the raw 8-bit SVC immediate for histogram accounting.
    #[must_use]
    pub const fn imm(&self) -> u8 {
        match *self {
            Self::SetHeapSize { .. } => SvcId::SetHeapSize.as_u8(),
            Self::SetMemoryPermission { .. } => SvcId::SetMemoryPermission.as_u8(),
            Self::SetMemoryAttribute { .. } => SvcId::SetMemoryAttribute.as_u8(),
            Self::SetGpuMemoryAttribute { .. } => SvcId::SetGpuMemoryAttribute.as_u8(),
            Self::MapMemory { .. } => SvcId::MapMemory.as_u8(),
            Self::UnmapMemory { .. } => SvcId::UnmapMemory.as_u8(),
            Self::QueryMemory { .. } => SvcId::QueryMemory.as_u8(),
            Self::ExitProcess => SvcId::ExitProcess.as_u8(),
            Self::CreateThread(_) => SvcId::CreateThread.as_u8(),
            Self::StartThread { .. } => SvcId::StartThread.as_u8(),
            Self::ExitThread => SvcId::ExitThread.as_u8(),
            Self::SleepThread { .. } => SvcId::SleepThread.as_u8(),
            Self::GetThreadPriority { .. } => SvcId::GetThreadPriority.as_u8(),
            Self::SetThreadPriority { .. } => SvcId::SetThreadPriority.as_u8(),
            Self::GetThreadCoreMask { .. } => SvcId::GetThreadCoreMask.as_u8(),
            Self::SetThreadCoreMask { .. } => SvcId::SetThreadCoreMask.as_u8(),
            Self::GetCurrentProcessorNumber => SvcId::GetCurrentProcessorNumber.as_u8(),
            Self::SignalEvent { .. } => SvcId::SignalEvent.as_u8(),
            Self::ClearEvent { .. } => SvcId::ClearEvent.as_u8(),
            Self::MapSharedMemory { .. } => SvcId::MapSharedMemory.as_u8(),
            Self::UnmapSharedMemory { .. } => SvcId::UnmapSharedMemory.as_u8(),
            Self::CreateTransferMemory { .. } => SvcId::CreateTransferMemory.as_u8(),
            Self::CloseHandle { .. } => SvcId::CloseHandle.as_u8(),
            Self::ResetSignal { .. } => SvcId::ResetSignal.as_u8(),
            Self::WaitSynchronization { .. } => SvcId::WaitSynchronization.as_u8(),
            Self::CancelSynchronization { .. } => SvcId::CancelSynchronization.as_u8(),
            Self::CreateEvent => SvcId::CreateEvent.as_u8(),
            Self::ArbitrateLock { .. } => SvcId::ArbitrateLock.as_u8(),
            Self::ArbitrateUnlock { .. } => SvcId::ArbitrateUnlock.as_u8(),
            Self::WaitProcessWideKeyAtomic { .. } => SvcId::WaitProcessWideKeyAtomic.as_u8(),
            Self::SignalProcessWideKey { .. } => SvcId::SignalProcessWideKey.as_u8(),
            Self::GetSystemTick => SvcId::GetSystemTick.as_u8(),
            Self::ConnectToNamedPort { .. } => SvcId::ConnectToNamedPort.as_u8(),
            Self::SendSyncRequest { .. } => SvcId::SendSyncRequest.as_u8(),
            Self::SendSyncRequestWithUserBuffer { .. } => {
                SvcId::SendSyncRequestWithUserBuffer.as_u8()
            }
            Self::FlushEntireDataCache => SvcId::FlushEntireDataCache.as_u8(),
            Self::FlushDataCache { .. } => SvcId::FlushDataCache.as_u8(),
            Self::MapPhysicalMemory { .. } => SvcId::MapPhysicalMemory.as_u8(),
            Self::UnmapPhysicalMemory { .. } => SvcId::UnmapPhysicalMemory.as_u8(),
            Self::GetResourceLimitLimitValue { .. } => SvcId::GetResourceLimitLimitValue.as_u8(),
            Self::GetResourceLimitCurrentValue { .. } => {
                SvcId::GetResourceLimitCurrentValue.as_u8()
            }
            Self::SetThreadActivity { .. } => SvcId::SetThreadActivity.as_u8(),
            Self::GetThreadContext3 { .. } => SvcId::GetThreadContext3.as_u8(),
            Self::WaitForAddress { .. } => SvcId::WaitForAddress.as_u8(),
            Self::SignalToAddress { .. } => SvcId::SignalToAddress.as_u8(),
            Self::SynchronizePreemptionState => SvcId::SynchronizePreemptionState.as_u8(),
            Self::MapTransferMemory { .. } => SvcId::MapTransferMemory.as_u8(),
            Self::UnmapTransferMemory { .. } => SvcId::UnmapTransferMemory.as_u8(),
            Self::FlushProcessDataCache { .. } => SvcId::FlushProcessDataCache.as_u8(),
            Self::GetProcessId { .. } => SvcId::GetProcessId.as_u8(),
            Self::GetThreadId { .. } => SvcId::GetThreadId.as_u8(),
            Self::Break { .. } => SvcId::Break.as_u8(),
            Self::OutputDebugString { .. } => SvcId::OutputDebugString.as_u8(),
            Self::GetInfo { .. } => SvcId::GetInfo.as_u8(),
            Self::Unknown { imm } => imm,
        }
    }
}

/// Output register payload returned alongside [`ResultCode`] from an SVC.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SvcPayload {
    /// No additional output values.
    None,
    /// Single 64-bit output value (`X1`, e.g. `GetInfo`, `GetSystemTick`, `GetProcessId`, `GetThreadId`, `SetHeapSize`).
    U64(u64),
    /// Single 32-bit output value (`W1`, e.g. `GetThreadPriority`, `GetCurrentProcessorNumber`, `WaitSynchronization` index).
    U32(u32),
    /// Newly created 32-bit guest handle (`W1`).
    Handle(GuestHandle),
    /// Newly created pair of 32-bit guest handles (`W1`, `W2`, e.g. `svcCreateEvent`).
    HandlePair {
        /// First output handle (`W1`, writable event handle).
        first: GuestHandle,
        /// Second output handle (`W2`, readable event handle).
        second: GuestHandle,
    },
    /// `(ideal_core, affinity_mask)` returned by `svcGetThreadCoreMask`.
    CoreMask {
        /// Ideal CPU core, or `IDEAL_CORE_DONT_CARE`.
        ideal_core: i32,
        /// Core affinity bitmask.
        affinity_mask: u64,
    },
    /// `(MemoryInfo, PageInfo)` returned by `svcQueryMemory` (written to guest RAM outside lock).
    QueryMemory {
        /// Queried memory region metadata.
        info: MemoryInfo,
        /// Page info flags.
        page_info: PageInfo,
    },
}

/// Lock-free post-SVC side effect to execute outside `KernelLock` (`[B2]`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SvcEffect {
    /// No external action needed.
    None,
    /// Caller must run the 3-step `PendingZero` heap growth protocol outside `KernelLock`.
    HeapGrowthRequired {
        /// Target total heap size in bytes.
        target_size: ByteLen,
        /// Additional bytes to allocate and zero.
        delta_bytes: ByteLen,
    },
    /// Caller must run the 3-step `PendingZero` physical memory mapping protocol outside `KernelLock`.
    PhysicalMemoryMapRequired {
        /// Target virtual address inside `alias_region`.
        addr: GuestVAddr,
        /// Byte length to allocate and zero.
        size: ByteLen,
    },
    /// Runner must read live registers of `thread` and write `0x320`-byte `Svc::ThreadContext`
    /// to `out_context`.
    ReadThreadContext {
        /// Target paused `KThread` kernel object handle.
        thread: KernelObjectHandle,
        /// Destination guest virtual address.
        out_context: GuestVAddr,
    },
    /// Caller must route an IPC `SendSyncRequest` using the guest TLS outside `KernelLock`.
    IpcSendSyncRequest {
        /// Validated kernel session object handle.
        session: KernelObjectHandle,
    },
    /// A new client session was connected via `svcConnectToNamedPort` and must be attached to the
    /// IPC router.
    SessionConnected {
        /// Newly created kernel session object handle.
        session: KernelObjectHandle,
        /// Connected named port.
        port_name: String,
    },
    /// The final guest handle to a `KClientSession` was closed; IPC router must reclaim it.
    SessionClosed {
        /// Reclaimed kernel session object handle.
        session: KernelObjectHandle,
    },
    /// The final guest handle to an unstarted (`ThreadState::Created`) `KThread` was closed;
    /// the runner must reclaim its `ThreadExecState` and TLS slot.
    ThreadReclaimed {
        /// Reclaimed kernel thread object handle.
        thread: KernelObjectHandle,
    },
    /// Calling thread requested process termination (`svcExitProcess`).
    ProcessExited,
    /// Guest triggered `svcBreak`.
    BreakTriggered(BreakEvent),
}

/// Converts an internal 19.2 MHz scheduler tick count into the target platform's generic timer
/// domain (`31_250_000` Hz on Switch 2, identity on Switch 1), matching `Vibeden/src/core/guest_clock.h`.
#[must_use]
pub const fn convert_19_2mhz_ticks_to_platform(ticks_19_2mhz: u64, platform: PlatformFacts) -> u64 {
    const SWITCH1_HZ: u64 = 19_200_000;
    let target_hz = platform.cntfrq_hz as u64;
    if target_hz == SWITCH1_HZ {
        return ticks_19_2mhz;
    }
    let whole_secs = ticks_19_2mhz / SWITCH1_HZ;
    let rem_ticks = ticks_19_2mhz % SWITCH1_HZ;
    whole_secs
        .saturating_mul(target_hz)
        .saturating_add(rem_ticks.saturating_mul(target_hz) / SWITCH1_HZ)
}

/// Complete response from [`KernelState::dispatch_svc`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SvcResponse {
    /// Horizon OS 32-bit result code (`W0`).
    pub result: ResultCode,
    /// Optional typed output register payload.
    pub payload: SvcPayload,
    /// Optional lock-free post-SVC effect.
    pub effect: SvcEffect,
    /// Optional page-table mapping batch produced by memory SVCs for external publication.
    pub mapping_batch: Option<MappingChangeBatch>,
}

impl SvcResponse {
    const fn ok(payload: SvcPayload) -> Self {
        Self {
            result: ResultCode::SUCCESS,
            payload,
            effect: SvcEffect::None,
            mapping_batch: None,
        }
    }

    const fn ok_with_batch(payload: SvcPayload, batch: MappingChangeBatch) -> Self {
        Self {
            result: ResultCode::SUCCESS,
            payload,
            effect: SvcEffect::None,
            mapping_batch: Some(batch),
        }
    }

    const fn err(result: ResultCode) -> Self {
        Self {
            result,
            payload: SvcPayload::None,
            effect: SvcEffect::None,
            mapping_batch: None,
        }
    }
}

/// Diagnostic record of a non-success SVC return (bounded per session).
#[derive(Debug, Clone, Copy, PartialEq, Eq, viberden_state::SaveState)]
pub struct FailedSvcEvent {
    /// 8-bit SVC immediate.
    pub imm: u8,
    /// Returned Horizon OS result code.
    pub result: ResultCode,
    /// Context-specific argument (e.g. `info_id` for `GetInfo`, `size` for memory SVCs).
    pub detail: u64,
}

/// Diagnostic record of a recent SVC call (bounded ring per session).
#[derive(Debug, Clone, Copy, PartialEq, Eq, viberden_state::SaveState)]
pub struct RecentSvcEvent {
    /// 8-bit SVC immediate.
    pub imm: u8,
    /// Primary input argument (`info_type`, `addr`, `size`, etc.).
    pub arg0: u64,
    /// Secondary input argument (`info_sub_id`, `size`, etc.).
    pub arg1: u64,
    /// Returned Horizon OS result code.
    pub result: ResultCode,
    /// Returned `X1`/`W1` payload value (`0` if none).
    pub out_val: u64,
}

const MAX_FAILED_SVC_EVENTS: usize = 32;
const MAX_RECENT_SVC_EVENTS: usize = 24;

/// Pure Layer 1 Horizon OS kernel state (`#![forbid(unsafe_code)]`).
///
/// Owns `KPageTable`, `PublishedPageTable`, `KHandleTable`, `KernelObjectStore`,
/// `KernelScheduler`, `PlatformFacts`, `DramLayout`, SVC histogram, and bounded diagnostic logs.
#[derive(Debug, viberden_state::SaveState)]
#[state(in_place)]
pub struct KernelState {
    page_table: KPageTable,
    published_page_table: PublishedPageTable,
    handle_table: KHandleTable,
    objects: KernelObjectStore,
    scheduler: KernelScheduler,
    #[state(skip, reason = "the same in every session that takes the state")]
    platform: PlatformFacts,
    #[state(skip, reason = "the same in every session that takes the state")]
    dram_layout: DramLayout,
    program_id: TitleId,
    process_id: u64,
    process_exited: bool,
    system_tick: u64,
    next_preemption_tick: u64,
    system_resource_size: u64,
    process_local_region: Option<GuestVAddr>,
    max_threads: u32,
    active_thread_count: u32,
    svc_counts: [u64; 256],
    unimplemented_a32_svc_count: u64,
    break_events: Vec<BreakEvent>,
    failed_svcs: Vec<FailedSvcEvent>,
    recent_svcs: std::collections::VecDeque<RecentSvcEvent>,
    #[state(skip, reason = "only a report")]
    debug_log: Vec<String>,
    named_ports: BTreeMap<String, KernelObjectHandle>,
    object_ref_counts: BTreeMap<KernelObjectHandle, u32>,
    service_ref_counts: BTreeMap<KernelObjectHandle, u32>,
    resource_limit_handle: Option<KernelObjectHandle>,
    mapped_transfer_memories: BTreeMap<KernelObjectHandle, GuestVAddr>,
    pending_reclaim_batches: Vec<MappingChangeBatch>,
    pending_reply_tick: Option<u64>,
    #[state(skip, reason = "no call is in the middle when the state is saved")]
    pending_reply_frame: Option<(u64, FramesShown)>,
    #[state(
        skip,
        reason = "the services show their frames before the state is saved"
    )]
    frame_waits: Vec<FrameWait>,
}

impl KernelState {
    /// Constructs a new pure [`KernelState`] from validated [`KernelConfig`] and shared clock.
    pub fn new(config: KernelConfig, clock: MappingEpochClock) -> Result<Self, ResultCode> {
        let page_table =
            KPageTable::new(config.page_table, clock).map_err(PageTableError::to_result_code)?;
        let published_page_table = PublishedPageTable::new(MappingEpoch::ZERO);
        let handle_table = KHandleTable::new(config.handle_table_size)
            .map_err(HandleTableError::to_result_code)?;
        let objects = SlotMap::with_max_slots(config.max_kernel_objects)
            .ok_or(ResultCode::KERNEL_INVALID_ARGUMENT)?;
        let scheduler = KernelScheduler::new(config.page_table.platform);

        Ok(Self {
            page_table,
            published_page_table,
            handle_table,
            objects,
            scheduler,
            platform: config.page_table.platform,
            dram_layout: config.page_table.dram_layout,
            program_id: config.program_id,
            process_id: config.process_id,
            process_exited: false,
            system_tick: 0,
            next_preemption_tick: 0,
            system_resource_size: 0,
            process_local_region: None,
            max_threads: config.max_threads,
            active_thread_count: 0,
            svc_counts: [0; 256],
            unimplemented_a32_svc_count: 0,
            break_events: Vec::new(),
            failed_svcs: Vec::new(),
            recent_svcs: std::collections::VecDeque::with_capacity(MAX_RECENT_SVC_EVENTS),
            debug_log: Vec::new(),
            named_ports: BTreeMap::new(),
            object_ref_counts: BTreeMap::new(),
            service_ref_counts: BTreeMap::new(),
            resource_limit_handle: None,
            mapped_transfer_memories: BTreeMap::new(),
            pending_reclaim_batches: Vec::new(),
            pending_reply_tick: None,
            pending_reply_frame: None,
            frame_waits: Vec::new(),
        })
    }

    /// Rebuilds the scheduler's derived per-address waiter indices after `SaveState::restore`.
    pub(crate) fn rebuild_scheduler_waiter_indices(&mut self) {
        self.scheduler.rebuild_waiter_indices(&self.objects);
    }

    /// After a save state was read into this kernel: what takes the host from the mappings of
    /// `before` to those of the process that is there now.
    pub(crate) fn remap_batch(
        &mut self,
        before: &PublishedPageTable,
    ) -> Result<MappingChangeBatch, StateError> {
        // The host has seen the epochs of this session until now, so it takes only a later one.
        let mut new_epoch = self.published_page_table.current_epoch();
        while new_epoch <= before.current_epoch() {
            new_epoch = (self.page_table.advance_epoch())
                .map_err(|_| StateError::Value("mapping epoch"))?;
        }
        let after = self.published_page_table.runs();
        let gone = before.runs().iter().map(|run| VaMappingUpdate::Unmap {
            va_start: run.va_start,
            len: run.len,
        });
        let there = after.iter().map(|run| VaMappingUpdate::Map {
            va_start: run.va_start,
            len: run.len,
            paddr: run.paddr,
            perms: run.perms,
        });
        let batch = MappingChangeBatch {
            new_epoch,
            va_updates: gone.chain(there).collect(),
            physical_stamps: after.iter().map(|run| (run.paddr, run.len)).collect(),
            released_physical: Vec::new(),
        };
        self.published_page_table.set_epoch(new_epoch);
        Ok(batch)
    }

    /// Returns the configured system resource size (`InfoType::SystemResourceSizeTotal`).
    #[must_use]
    pub const fn system_resource_size(&self) -> u64 {
        self.system_resource_size
    }

    /// Sets the process system resource size from NPDM metadata (`0` disables `MapPhysicalMemory`).
    pub fn set_system_resource_size(&mut self, size: u64) {
        self.system_resource_size = size;
    }

    /// Publishes the `0x200`-byte process-local region reported as `UserExceptionContextAddress`.
    ///
    /// `nnSdk` stores the user exception handler there, so the address must be mapped read-write
    /// before guest code runs.
    pub fn set_process_local_region(&mut self, region: GuestVAddr) {
        self.process_local_region = Some(region);
    }

    /// Returns the recorded non-success SVC events (bounded to `MAX_FAILED_SVC_EVENTS`).
    #[must_use]
    pub fn failed_svcs(&self) -> &[FailedSvcEvent] {
        &self.failed_svcs
    }

    /// Returns the most recent SVC calls in chronological order (bounded ring).
    #[must_use]
    pub fn recent_svcs(&self) -> &std::collections::VecDeque<RecentSvcEvent> {
        &self.recent_svcs
    }

    /// Returns the immutable [`PlatformFacts`] for this kernel instance.
    #[must_use]
    pub const fn platform(&self) -> PlatformFacts {
        self.platform
    }

    /// Increments the observable counter for A32 SVCs without a declared A32 entry.
    pub fn record_unimplemented_a32_svc(&mut self) {
        self.unimplemented_a32_svc_count = self.unimplemented_a32_svc_count.saturating_add(1);
    }

    /// Returns the cumulative count of unimplemented A32 SVC invocations.
    #[must_use]
    pub const fn unimplemented_a32_svc_count(&self) -> u64 {
        self.unimplemented_a32_svc_count
    }

    /// Returns the configured [`DramLayout`].
    #[must_use]
    pub const fn dram_layout(&self) -> DramLayout {
        self.dram_layout
    }

    /// Returns a shared reference to the 39-bit [`KPageTable`].
    #[must_use]
    pub const fn page_table(&self) -> &KPageTable {
        &self.page_table
    }

    /// Returns a mutable reference to the 39-bit [`KPageTable`].
    #[must_use]
    pub fn page_table_mut(&mut self) -> &mut KPageTable {
        &mut self.page_table
    }

    /// Returns a shared reference to the [`PublishedPageTable`].
    #[must_use]
    pub const fn published_page_table(&self) -> &PublishedPageTable {
        &self.published_page_table
    }

    /// Returns a mutable reference to the [`PublishedPageTable`].
    #[must_use]
    pub fn published_page_table_mut(&mut self) -> &mut PublishedPageTable {
        &mut self.published_page_table
    }

    /// Returns a shared reference to the process [`KHandleTable`].
    #[must_use]
    pub const fn handle_table(&self) -> &KHandleTable {
        &self.handle_table
    }

    /// Returns a mutable reference to the process [`KHandleTable`].
    #[must_use]
    pub fn handle_table_mut(&mut self) -> &mut KHandleTable {
        &mut self.handle_table
    }

    /// Returns a shared reference to the generational [`KernelObjectStore`].
    #[must_use]
    pub const fn objects(&self) -> &KernelObjectStore {
        &self.objects
    }

    /// Returns a mutable reference to the generational [`KernelObjectStore`].
    #[must_use]
    pub fn objects_mut(&mut self) -> &mut KernelObjectStore {
        &mut self.objects
    }

    /// Returns a shared reference to the deterministic [`KernelScheduler`].
    #[must_use]
    pub const fn scheduler(&self) -> &KernelScheduler {
        &self.scheduler
    }

    /// Returns a mutable reference to the deterministic [`KernelScheduler`].
    #[must_use]
    pub fn scheduler_mut(&mut self) -> &mut KernelScheduler {
        &mut self.scheduler
    }

    /// Lends the core of `caller` to a waiting thread when SVC `imm` was an IPC request.
    ///
    /// Returns `true` when another thread took the core. The runner then gives it at most
    /// [`CORE_LOAN_TICKS`](crate::scheduler::CORE_LOAN_TICKS) and calls [`Self::end_core_loan`].
    pub(crate) fn lend_core_during_request(
        &mut self,
        imm: u16,
        caller: KernelObjectHandle,
    ) -> bool {
        let now_tick = self.system_tick;
        self.lend_core_during_request_at(imm, caller, now_tick)
    }

    /// Like [`Self::lend_core_during_request`], stamping the loan start with `now_tick` (clamped
    /// to at least `self.system_tick`) so slow synchronous IPC handlers do not leave a newly
    /// granted loan already expired.
    pub(crate) fn lend_core_during_request_at(
        &mut self,
        imm: u16,
        caller: KernelObjectHandle,
        now_tick: u64,
    ) -> bool {
        const REQUESTS: [SvcId; 2] = [SvcId::SendSyncRequest, SvcId::SendSyncRequestWithUserBuffer];
        let tick = now_tick.max(self.system_tick);
        REQUESTS.iter().any(|id| u16::from(id.as_u8()) == imm)
            && self
                .scheduler
                .lend_core_during_request_at(&mut self.objects, caller, tick)
    }

    /// Keeps `thread` on `core` until it calls `svcSynchronizePreemptionState`.
    pub(crate) fn pin_thread(&mut self, core: u8, thread: KernelObjectHandle) -> bool {
        self.scheduler.pin_thread(&mut self.objects, core, thread)
    }

    /// Gives a lent core back to the thread that priority order puts there.
    pub(crate) fn end_core_loan(&mut self) {
        self.scheduler.reschedule(&mut self.objects);
    }

    /// Returns the 256-entry SVC call histogram (`svc_counts[imm]`).
    #[must_use]
    pub const fn svc_counts(&self) -> &[u64; 256] {
        &self.svc_counts
    }

    /// Resets all 256 SVC call histogram counters back to zero.
    pub fn reset_svc_counts(&mut self) {
        self.svc_counts = [0; 256];
    }

    /// Returns the bounded list of recorded `svcBreak` events.
    #[must_use]
    pub fn break_events(&self) -> &[BreakEvent] {
        &self.break_events
    }

    /// Returns the bounded list of recorded `svcOutputDebugString` entries.
    #[must_use]
    pub fn debug_log(&self) -> &[String] {
        &self.debug_log
    }

    /// Returns `true` if `svcExitProcess` has been invoked.
    #[must_use]
    pub const fn is_process_exited(&self) -> bool {
        self.process_exited
    }

    /// Returns the current monotonic guest system tick (`CNTPCT_EL0`).
    #[must_use]
    pub const fn system_tick(&self) -> u64 {
        self.system_tick
    }

    /// Returns the configured kernel process identifier (`svcGetProcessId`).
    #[must_use]
    pub const fn process_id(&self) -> u64 {
        self.process_id
    }

    /// Returns the configured guest program identifier (`TitleId`).
    #[must_use]
    pub const fn program_id(&self) -> TitleId {
        self.program_id
    }

    /// Returns the earliest pending timer deadline among sleeping and timed-waiting threads.
    #[must_use]
    pub fn next_wake_tick(&self) -> Option<u64> {
        self.scheduler.next_wake_tick(&self.objects)
    }

    /// Advances the monotonic guest system tick by `delta` and wakes expired timers/waiters.
    pub fn advance_ticks(&mut self, delta: u64) -> usize {
        self.set_system_tick(self.system_tick.saturating_add(delta))
    }

    /// Returns `true` if calling [`Self::set_system_tick`] with `tick` may wake timers, expire
    /// core loans, or rotate preemption priorities.
    #[inline]
    #[must_use]
    pub fn tick_may_reschedule(&self, tick: u64) -> bool {
        let effective = self.system_tick.max(tick);
        effective >= self.next_preemption_tick || self.scheduler.tick_may_reschedule(effective)
    }

    /// Monotonically records `tick` when [`Self::tick_may_reschedule`] returned `false`.
    #[inline]
    pub fn note_system_tick_noop(&mut self, tick: u64) {
        self.system_tick = self.system_tick.max(tick);
        self.scheduler.note_tick(self.system_tick);
    }

    /// Drains incrementally dirty address-arbiter waiter buckets into `apply(bucket, count)`.
    pub(crate) fn drain_dirty_arbiter_buckets(
        &mut self,
        force_all: bool,
        apply: impl FnMut(usize, u32),
    ) {
        self.scheduler
            .drain_dirty_arbiter_buckets(&self.objects, force_all, apply);
    }

    /// Drains incrementally dirty condvar waiter buckets into `apply(bucket, count)`.
    pub(crate) fn drain_dirty_condvar_buckets(
        &mut self,
        force_all: bool,
        apply: impl FnMut(usize, u32),
    ) {
        self.scheduler
            .drain_dirty_condvar_buckets(&self.objects, force_all, apply);
    }

    /// Advances the monotonic guest system tick and wakes expired timers/waiters.
    pub fn set_system_tick(&mut self, tick: u64) -> usize {
        self.system_tick = self.system_tick.max(tick);
        let woken = self
            .scheduler
            .advance_tick(&mut self.objects, self.system_tick);
        if self.system_tick >= self.next_preemption_tick {
            let interval = (u64::from(self.platform.cntfrq_hz)
                / crate::scheduler::PREEMPTION_ROTATIONS_PER_SECOND)
                .max(1);
            self.next_preemption_tick = self.system_tick.saturating_add(interval);
            self.scheduler
                .rotate_preemption_priorities(&mut self.objects);
        }
        woken
    }

    /// Creates a new unowned/transferred [`KEvent`] kernel object in the object store without
    /// inserting a guest handle. Reclaimed automatically once its last guest handle closes.
    pub fn create_event_object(
        &mut self,
        signaled: bool,
    ) -> Result<KernelObjectHandle, ResultCode> {
        self.objects
            .insert(KObject::Event(KEvent::new(signaled)))
            .map_err(|_| ResultCode::KERNEL_OUT_OF_RESOURCE)
    }

    /// Creates a new persistent service-owned [`KEvent`] kernel object with an initial service
    /// reference count of `1`, consuming zero guest handle slots in `KHandleTable`.
    ///
    /// The object remains alive across guest `CloseHandle` and IPC rollbacks until both its
    /// guest handle count and service reference count reach `0`.
    pub fn create_owned_event_object(
        &mut self,
        signaled: bool,
    ) -> Result<KernelObjectHandle, ResultCode> {
        let obj_h = self
            .objects
            .insert(KObject::Event(KEvent::new_readable(signaled)))
            .map_err(|_| ResultCode::KERNEL_OUT_OF_RESOURCE)?;
        self.service_ref_counts.insert(obj_h, 1);
        Ok(obj_h)
    }

    /// Signals a [`KEvent`] kernel object by internal handle and immediately wakes any thread
    /// blocked in `WaitSynchronization` on it.
    pub fn signal_event_object(&mut self, handle: KernelObjectHandle) -> Result<(), ResultCode> {
        self.scheduler.signal_event(&mut self.objects, handle)
    }

    /// Clears the signaled state of a [`KEvent`] kernel object by internal handle.
    pub fn clear_event_object(&mut self, handle: KernelObjectHandle) -> Result<(), ResultCode> {
        self.scheduler.clear_event(&mut self.objects, handle)
    }

    /// Returns `true` if at least one guest thread is currently blocked in `WaitSynchronization`
    /// awaiting `handle`.
    #[must_use]
    pub fn event_has_waiter(&self, handle: KernelObjectHandle) -> bool {
        self.scheduler.has_sync_waiter_for(&self.objects, handle)
    }

    /// Creates a new unowned/transferred [`KSharedMemory`] kernel object in the object store
    /// without inserting a guest handle. Reclaimed automatically once its last guest handle closes.
    pub fn create_shared_memory_object(
        &mut self,
        shm: KSharedMemory,
    ) -> Result<KernelObjectHandle, ResultCode> {
        self.objects
            .insert(KObject::SharedMemory(shm))
            .map_err(|_| ResultCode::KERNEL_OUT_OF_RESOURCE)
    }

    /// Creates a new persistent service-owned [`KSharedMemory`] kernel object with an initial
    /// service reference count of `1`, consuming zero guest handle slots in `KHandleTable`.
    ///
    /// The object remains alive across guest `CloseHandle` and IPC rollbacks until both its
    /// guest handle count and service reference count reach `0`.
    pub fn create_owned_shared_memory_object(
        &mut self,
        shm: KSharedMemory,
    ) -> Result<KernelObjectHandle, ResultCode> {
        let obj_h = self
            .objects
            .insert(KObject::SharedMemory(shm))
            .map_err(|_| ResultCode::KERNEL_OUT_OF_RESOURCE)?;
        self.service_ref_counts.insert(obj_h, 1);
        Ok(obj_h)
    }

    /// Returns the current persistent service reference count for `obj_h` (`0` if unowned).
    #[must_use]
    pub fn service_ref_count(&self, obj_h: KernelObjectHandle) -> u32 {
        self.service_ref_counts.get(&obj_h).copied().unwrap_or(0)
    }

    /// Acquires an additional persistent service reference on a live kernel object.
    pub fn acquire_service_ref(&mut self, obj_h: KernelObjectHandle) -> Result<(), ResultCode> {
        if self.objects.get(obj_h).is_err() {
            return Err(ResultCode::KERNEL_INVALID_HANDLE);
        }
        let next = self
            .service_ref_count(obj_h)
            .checked_add(1)
            .ok_or(ResultCode::KERNEL_OUT_OF_RESOURCE)?;
        self.service_ref_counts.insert(obj_h, next);
        Ok(())
    }

    /// Releases one persistent service reference on `obj_h`.
    ///
    /// Fails closed with [`ResultCode::KERNEL_INVALID_HANDLE`] if `obj_h` has no active service
    /// reference. Reclaims the object slot exact once and returns `Ok(true)` when both service and
    /// guest reference counts reach `0`; otherwise leaves the object alive and returns `Ok(false)`.
    pub fn release_service_ref(&mut self, obj_h: KernelObjectHandle) -> Result<bool, ResultCode> {
        let Some(count) = self.service_ref_counts.get_mut(&obj_h) else {
            return Err(ResultCode::KERNEL_INVALID_HANDLE);
        };
        let Some(remaining) = count.checked_sub(1) else {
            return Err(ResultCode::KERNEL_INVALID_HANDLE);
        };
        if remaining == 0 {
            let _ = self.service_ref_counts.remove(&obj_h);
        } else {
            *count = remaining;
        }
        let guest_refs = self.object_ref_counts.get(&obj_h).copied().unwrap_or(0);
        if remaining == 0 && guest_refs == 0 {
            if let (_, Some(batch)) = self.reclaim_unreferenced_object(obj_h) {
                self.pending_reclaim_batches.push(batch);
            }
            return Ok(true);
        }
        Ok(false)
    }

    /// Drains any [`MappingChangeBatch`]es produced by IPC/service page-table mutations (such as
    /// `KTransferMemory` release or `ldr:ro` NRO map/unmap).
    pub fn take_pending_reclaim_batches(&mut self) -> Vec<MappingChangeBatch> {
        core::mem::take(&mut self.pending_reclaim_batches)
    }

    /// Maps an `ldr:ro` NRO + optional BSS into `AliasCode`/`AliasCodeData`, updating both
    /// `KPageTable` and `PublishedPageTable` and queueing the resulting batch and icache
    /// invalidation for the SVC host.
    #[expect(
        clippy::too_many_arguments,
        reason = "forwards NRO source/BSS/segment extents to KPageTable::map_alias_code_nro"
    )]
    #[expect(
        clippy::similar_names,
        reason = "rx, ro and rw are the NRO segment names"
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
    ) -> Result<(), ResultCode> {
        let batch = self
            .page_table
            .map_alias_code_nro(
                dst, nro_src, nro_size, bss_src, bss_size, rx_size, ro_size, rw_size,
            )
            .map_err(PageTableError::to_result_code)?;
        self.published_page_table
            .apply_batch(&batch)
            .map_err(PageTableError::to_result_code)?;
        self.pending_reclaim_batches.push(batch);
        Ok(())
    }

    /// Unmaps an `ldr:ro` NRO alias, restoring source pages in `KPageTable` and
    /// `PublishedPageTable` and queueing the resulting batch and icache invalidation.
    pub fn unmap_alias_code_nro(
        &mut self,
        dst: GuestVAddr,
        nro_src: GuestVAddr,
        nro_size: ByteLen,
        bss_src: GuestVAddr,
        bss_size: ByteLen,
    ) -> Result<(), ResultCode> {
        let batch = self
            .page_table
            .unmap_alias_code_nro(dst, nro_src, nro_size, bss_src, bss_size)
            .map_err(PageTableError::to_result_code)?;
        self.published_page_table
            .apply_batch(&batch)
            .map_err(PageTableError::to_result_code)?;
        self.pending_reclaim_batches.push(batch);
        Ok(())
    }

    /// Creates an IPC-owned [`KClientSession`] (not backed by a `KClientPort`) in the object store.
    ///
    /// Prefer [`Self::create_and_insert_ipc_session`] so a handle-table exhaustion failure cannot
    /// leave an uninserted session object in the kernel object store. If inserting the handle
    /// separately fails, call [`Self::discard_uninserted_ipc_object`] to reclaim the slot.
    pub fn create_ipc_session(
        &mut self,
        port_name: impl Into<String>,
    ) -> Result<KernelObjectHandle, ResultCode> {
        self.objects
            .insert(KObject::ClientSession(KClientSession {
                port_handle: None,
                port_name: port_name.into(),
                closed: false,
            }))
            .map_err(|_| ResultCode::KERNEL_OUT_OF_RESOURCE)
    }

    /// Transactionally creates an IPC-owned [`KClientSession`] and inserts its guest handle.
    ///
    /// If `KHandleTable` insertion fails (e.g. [`ResultCode::KERNEL_OUT_OF_HANDLES`]), the newly
    /// allocated session object is immediately removed so the kernel object arena never leaks.
    pub fn create_and_insert_ipc_session(
        &mut self,
        port_name: impl Into<String>,
    ) -> Result<(KernelObjectHandle, GuestHandle), ResultCode> {
        let sess_h = self.create_ipc_session(port_name)?;
        match self.insert_guest_handle(sess_h) {
            Ok(gh) => Ok((sess_h, gh)),
            Err(e) => {
                let _ = self.objects.remove(sess_h);
                Err(e.to_result_code())
            }
        }
    }

    /// Reclaims an uninserted kernel object that has zero guest handles and zero service
    /// references (e.g. after a separate `insert_ipc_handle` call failed).
    pub fn discard_uninserted_ipc_object(
        &mut self,
        obj_h: KernelObjectHandle,
    ) -> Result<(), ResultCode> {
        if self.objects.get(obj_h).is_err() {
            return Err(ResultCode::KERNEL_INVALID_HANDLE);
        }
        let guest_refs = self.object_ref_counts.get(&obj_h).copied().unwrap_or(0);
        if guest_refs > 0 || self.service_ref_count(obj_h) > 0 {
            return Err(ResultCode::KERNEL_INVALID_STATE);
        }
        let _ = self.objects.remove(obj_h);
        Ok(())
    }

    /// Inserts a guest handle for an existing live kernel object, incrementing its reference count.
    pub fn insert_ipc_handle(
        &mut self,
        obj_h: KernelObjectHandle,
    ) -> Result<GuestHandle, ResultCode> {
        if self.objects.get(obj_h).is_err() {
            return Err(ResultCode::KERNEL_INVALID_HANDLE);
        }
        self.insert_guest_handle(obj_h)
            .map_err(HandleTableError::to_result_code)
    }

    /// Marks an existing [`KClientSession`] as closed (used by IPC `Close`/`TipcClose`).
    pub fn mark_session_closed(&mut self, session: KernelObjectHandle) -> Result<(), ResultCode> {
        match self.objects.get_mut(session) {
            Ok(KObject::ClientSession(sess)) => {
                sess.closed = true;
                Ok(())
            }
            _ => Err(ResultCode::KERNEL_INVALID_HANDLE),
        }
    }

    /// Rolls back newly created IPC guest handles (e.g. when step-3 guest TLS writeback fails).
    ///
    /// Closes each handle in `handles` using standard kernel refcount semantics (without touching
    /// `svc_counts`) and returns every [`KClientSession`] whose reference count reached `0`.
    pub fn close_ipc_handles_rollback(
        &mut self,
        handles: &[GuestHandle],
    ) -> Vec<KernelObjectHandle> {
        let mut dead_sessions = Vec::new();
        for &gh in handles {
            let resp = self.handle_close_handle(gh.raw());
            if let SvcEffect::SessionClosed { session } = resp.effect {
                dead_sessions.push(session);
            }
        }
        dead_sessions
    }

    /// Registers a named HOS client port (e.g. `"sm:"`) connectable via `svcConnectToNamedPort`.
    pub fn register_named_port(
        &mut self,
        name: impl Into<String>,
        max_sessions: u32,
    ) -> Result<KernelObjectHandle, ResultCode> {
        let port_name = name.into();
        let handle = self
            .objects
            .insert(KObject::ClientPort(KClientPort {
                name: port_name.clone(),
                max_sessions,
                active_sessions: 0,
            }))
            .map_err(|_| ResultCode::KERNEL_OUT_OF_RESOURCE)?;
        self.named_ports.insert(port_name, handle);
        Ok(handle)
    }

    /// Duplicates an existing live guest handle, incrementing the target object's handle
    /// reference count so the underlying [`KObject`] stays alive until all handles are closed.
    pub fn duplicate_handle(&mut self, handle: u32) -> Result<u32, ResultCode> {
        let obj_h = self
            .handle_table
            .resolve_without_pseudo(handle)
            .map_err(HandleTableError::to_result_code)?;
        if self.objects.get(obj_h).is_err() {
            return Err(ResultCode::KERNEL_INVALID_HANDLE);
        }
        let gh = self
            .handle_table
            .insert(obj_h)
            .map_err(HandleTableError::to_result_code)?;
        let count = self.object_ref_counts.entry(obj_h).or_insert(1);
        *count = count.saturating_add(1);
        Ok(gh.raw())
    }

    fn insert_guest_handle(
        &mut self,
        obj_h: KernelObjectHandle,
    ) -> Result<GuestHandle, HandleTableError> {
        let gh = self.handle_table.insert(obj_h)?;
        let count = self.object_ref_counts.entry(obj_h).or_insert(0);
        *count = count.saturating_add(1);
        Ok(gh)
    }

    /// Dispatches a typed [`SvcRequest`] for `caller`, updating `svc_counts[imm]` on every call.
    ///
    /// Pass `user_mem = Some(...)` for user-mutex CAS SVCs (`ArbitrateLock`, `ArbitrateUnlock`,
    /// `WaitProcessWideKeyAtomic`, `SignalProcessWideKey`).
    #[expect(clippy::too_many_lines, reason = "one arm per SVC")]
    pub fn dispatch_svc(
        &mut self,
        caller: KernelObjectHandle,
        req: SvcRequest,
        user_mem: Option<&mut dyn UserWordMemory>,
    ) -> SvcResponse {
        let imm = req.imm();
        if let Some(slot) = self.svc_counts.get_mut(usize::from(imm)) {
            *slot = slot.saturating_add(1);
        }

        let (arg0, arg1) = match &req {
            SvcRequest::GetInfo {
                info_type,
                info_sub_id,
                ..
            } => (u64::from(*info_type), *info_sub_id),
            SvcRequest::SetHeapSize { size } => (size.get(), 0),
            SvcRequest::MapPhysicalMemory { addr, size }
            | SvcRequest::UnmapPhysicalMemory { addr, size }
            | SvcRequest::CreateTransferMemory { addr, size, .. }
            | SvcRequest::SetMemoryPermission { addr, size, .. }
            | SvcRequest::SetMemoryAttribute { addr, size, .. }
            | SvcRequest::SetGpuMemoryAttribute { addr, size, .. } => (addr.get(), size.get()),
            SvcRequest::QueryMemory { addr } => (addr.get(), 0),
            SvcRequest::MapMemory { dst, src, size } => (dst.get(), src.get() ^ size.get()),
            SvcRequest::CreateThread(p) => (u64::from(p.ideal_core.cast_unsigned()), p.entry.get()),
            SvcRequest::SetThreadCoreMask {
                ideal_core,
                affinity_mask,
                ..
            } => (u64::from(ideal_core.cast_unsigned()), *affinity_mask),
            SvcRequest::WaitForAddress {
                addr,
                arb_type,
                value,
                ..
            } => (
                addr.get(),
                (u64::from(*arb_type) << 32) | (value.cast_unsigned() & 0xFFFF_FFFF),
            ),
            SvcRequest::SignalToAddress {
                addr,
                signal_type,
                value,
                count,
            } => (
                addr.get(),
                (u64::from(*signal_type) << 48)
                    | (u64::from(value.cast_unsigned()) << 16)
                    | (u64::from(count.cast_unsigned()) & 0xFFFF),
            ),
            SvcRequest::ArbitrateLock {
                holding_handle,
                mutex_addr,
                ..
            } => (mutex_addr.get(), u64::from(*holding_handle)),
            SvcRequest::ArbitrateUnlock { mutex_addr } => (mutex_addr.get(), 0),
            SvcRequest::WaitProcessWideKeyAtomic {
                mutex_addr,
                condvar_addr,
                ..
            } => (condvar_addr.get(), mutex_addr.get()),
            SvcRequest::SignalProcessWideKey {
                condvar_addr,
                count,
            } => (condvar_addr.get(), u64::from(count.cast_unsigned())),
            SvcRequest::Unknown { imm: raw } => (u64::from(*raw), 0),
            _ => (0, 0),
        };
        let detail = if imm == SvcId::GetInfo.as_u8() {
            (arg0 << 32) | (arg1 & 0xFFFF_FFFF)
        } else {
            arg0
        };

        let resp = match req {
            SvcRequest::SetHeapSize { .. }
            | SvcRequest::SetMemoryPermission { .. }
            | SvcRequest::SetMemoryAttribute { .. }
            | SvcRequest::SetGpuMemoryAttribute { .. }
            | SvcRequest::MapMemory { .. }
            | SvcRequest::UnmapMemory { .. }
            | SvcRequest::QueryMemory { .. }
            | SvcRequest::MapSharedMemory { .. }
            | SvcRequest::UnmapSharedMemory { .. }
            | SvcRequest::CreateTransferMemory { .. }
            | SvcRequest::MapPhysicalMemory { .. }
            | SvcRequest::UnmapPhysicalMemory { .. }
            | SvcRequest::MapTransferMemory { .. }
            | SvcRequest::UnmapTransferMemory { .. }
            | SvcRequest::FlushEntireDataCache
            | SvcRequest::FlushDataCache { .. }
            | SvcRequest::FlushProcessDataCache { .. } => self.dispatch_memory_svc(&req),
            SvcRequest::CreateThread(_)
            | SvcRequest::StartThread { .. }
            | SvcRequest::ExitThread
            | SvcRequest::SleepThread { .. }
            | SvcRequest::GetThreadPriority { .. }
            | SvcRequest::SetThreadPriority { .. }
            | SvcRequest::GetThreadCoreMask { .. }
            | SvcRequest::SetThreadCoreMask { .. }
            | SvcRequest::GetCurrentProcessorNumber
            | SvcRequest::GetThreadId { .. }
            | SvcRequest::SetThreadActivity { .. }
            | SvcRequest::GetThreadContext3 { .. } => self.dispatch_thread_svc(caller, &req),
            SvcRequest::SignalEvent { .. }
            | SvcRequest::ClearEvent { .. }
            | SvcRequest::ResetSignal { .. }
            | SvcRequest::WaitSynchronization { .. }
            | SvcRequest::CancelSynchronization { .. }
            | SvcRequest::CreateEvent => self.dispatch_sync_svc(caller, req),
            SvcRequest::ArbitrateLock { .. }
            | SvcRequest::ArbitrateUnlock { .. }
            | SvcRequest::WaitProcessWideKeyAtomic { .. }
            | SvcRequest::SignalProcessWideKey { .. }
            | SvcRequest::WaitForAddress { .. }
            | SvcRequest::SignalToAddress { .. } => {
                self.dispatch_user_mutex_svc(caller, &req, user_mem)
            }
            SvcRequest::ExitProcess
            | SvcRequest::CloseHandle { .. }
            | SvcRequest::GetSystemTick
            | SvcRequest::ConnectToNamedPort { .. }
            | SvcRequest::SendSyncRequest { .. }
            | SvcRequest::SendSyncRequestWithUserBuffer { .. }
            | SvcRequest::GetProcessId { .. }
            | SvcRequest::Break { .. }
            | SvcRequest::OutputDebugString { .. }
            | SvcRequest::GetInfo { .. }
            | SvcRequest::GetResourceLimitLimitValue { .. }
            | SvcRequest::GetResourceLimitCurrentValue { .. }
            | SvcRequest::SynchronizePreemptionState => self.dispatch_misc_svc(caller, req),
            SvcRequest::Unknown { .. } => SvcResponse::err(ResultCode::KERNEL_NOT_IMPLEMENTED),
        };
        let out_val = match resp.payload {
            SvcPayload::U64(v) => v,
            SvcPayload::U32(v) => u64::from(v),
            SvcPayload::Handle(h) => u64::from(h.raw()),
            SvcPayload::QueryMemory { info, .. } => info.base_address.get(),
            _ => 0,
        };
        if imm != SvcId::QueryMemory.as_u8() {
            if self.recent_svcs.len() >= MAX_RECENT_SVC_EVENTS {
                let _ = self.recent_svcs.pop_front();
            }
            self.recent_svcs.push_back(RecentSvcEvent {
                imm,
                arg0,
                arg1,
                result: resp.result,
                out_val,
            });
        }
        if !resp.result.is_success()
            && resp.result != ResultCode::KERNEL_TIMED_OUT
            && self.failed_svcs.len() < MAX_FAILED_SVC_EVENTS
        {
            self.failed_svcs.push(FailedSvcEvent {
                imm,
                result: resp.result,
                detail,
            });
        }
        resp
    }

    fn dispatch_memory_svc(&mut self, req: &SvcRequest) -> SvcResponse {
        match *req {
            SvcRequest::SetHeapSize { size } => self.handle_set_heap_size(size),
            SvcRequest::SetMemoryPermission {
                addr,
                size,
                permission,
            } => match self
                .page_table
                .set_memory_permission(addr, size, permission)
            {
                Ok(batch) => match self.published_page_table.apply_batch(&batch) {
                    Ok(()) => SvcResponse::ok_with_batch(SvcPayload::None, batch),
                    Err(e) => SvcResponse::err(e.to_result_code()),
                },
                Err(e) => SvcResponse::err(e.to_result_code()),
            },
            SvcRequest::SetMemoryAttribute {
                addr,
                size,
                mask,
                value,
            } => match self
                .page_table
                .set_memory_attribute(addr, size, mask, value)
            {
                Ok(batch) => match self.published_page_table.apply_batch(&batch) {
                    Ok(()) => SvcResponse::ok_with_batch(SvcPayload::None, batch),
                    Err(e) => SvcResponse::err(e.to_result_code()),
                },
                Err(e) => SvcResponse::err(e.to_result_code()),
            },
            SvcRequest::SetGpuMemoryAttribute {
                addr,
                size,
                mask,
                value,
            } => {
                if self.platform() != PlatformFacts::SWITCH2 {
                    return SvcResponse::err(ResultCode::KERNEL_NOT_IMPLEMENTED);
                }
                match self
                    .page_table
                    .set_gpu_memory_attribute(addr, size, mask, value)
                {
                    Ok(batch) => match self.published_page_table.apply_batch(&batch) {
                        Ok(()) => SvcResponse::ok_with_batch(SvcPayload::None, batch),
                        Err(e) => SvcResponse::err(e.to_result_code()),
                    },
                    Err(e) => SvcResponse::err(e.to_result_code()),
                }
            }
            SvcRequest::MapMemory { dst, src, size } => {
                match self.page_table.map_memory_alias(dst, src, size) {
                    Ok((_, batch)) => match self.published_page_table.apply_batch(&batch) {
                        Ok(()) => SvcResponse::ok_with_batch(SvcPayload::None, batch),
                        Err(e) => SvcResponse::err(e.to_result_code()),
                    },
                    Err(e) => SvcResponse::err(e.to_result_code()),
                }
            }
            SvcRequest::UnmapMemory { dst, src, size } => {
                match self.page_table.unmap_memory_alias(dst, src, size) {
                    Ok((_, batch)) => match self.published_page_table.apply_batch(&batch) {
                        Ok(()) => SvcResponse::ok_with_batch(SvcPayload::None, batch),
                        Err(e) => SvcResponse::err(e.to_result_code()),
                    },
                    Err(e) => SvcResponse::err(e.to_result_code()),
                }
            }
            SvcRequest::QueryMemory { addr } => {
                let (info, page_info) = self.page_table.query_memory(addr);
                SvcResponse::ok(SvcPayload::QueryMemory { info, page_info })
            }
            SvcRequest::MapSharedMemory {
                handle,
                addr,
                size,
                permission,
            } => self.handle_map_shared_memory(handle, addr, size, permission),
            SvcRequest::UnmapSharedMemory { handle, addr, size } => {
                self.handle_unmap_shared_memory(handle, addr, size)
            }
            SvcRequest::CreateTransferMemory {
                addr,
                size,
                permission,
            } => self.handle_create_transfer_memory(addr, size, permission),
            SvcRequest::MapPhysicalMemory { addr, size } => {
                self.handle_map_physical_memory(addr, size)
            }
            SvcRequest::UnmapPhysicalMemory { addr, size } => {
                if self.system_resource_size == 0 {
                    return SvcResponse::err(ResultCode::KERNEL_INVALID_STATE);
                }
                match self.page_table.unmap_physical_memory(addr, size) {
                    Ok(Some(batch)) => match self.published_page_table.apply_batch(&batch) {
                        Ok(()) => SvcResponse::ok_with_batch(SvcPayload::None, batch),
                        Err(e) => SvcResponse::err(e.to_result_code()),
                    },
                    Ok(None) => SvcResponse::ok(SvcPayload::None),
                    Err(e) => SvcResponse::err(e.to_result_code()),
                }
            }
            SvcRequest::MapTransferMemory {
                handle,
                addr,
                size,
                permission,
            } => self.handle_map_transfer_memory(handle, addr, size, permission),
            SvcRequest::UnmapTransferMemory { handle, addr, size } => {
                self.handle_unmap_transfer_memory(handle, addr, size)
            }
            SvcRequest::FlushEntireDataCache => SvcResponse::ok(SvcPayload::None),
            SvcRequest::FlushDataCache { addr, size } => self.handle_flush_data_cache(addr, size),
            SvcRequest::FlushProcessDataCache { handle, addr, size } => {
                self.handle_flush_process_data_cache(handle, addr, size)
            }
            _ => SvcResponse::err(ResultCode::KERNEL_NOT_IMPLEMENTED),
        }
    }

    fn handle_map_physical_memory(&self, addr: GuestVAddr, size: ByteLen) -> SvcResponse {
        // Match Vibeden svc_physical_memory.cpp:68-94 validation order.
        if (addr.get() & GUEST_PAGE_MASK) != 0 {
            return SvcResponse::err(ResultCode::KERNEL_INVALID_ADDRESS);
        }
        if size.is_zero() || (size.get() & GUEST_PAGE_MASK) != 0 {
            return SvcResponse::err(ResultCode::KERNEL_INVALID_SIZE);
        }
        if addr.get().checked_add(size.get()).is_none() {
            return SvcResponse::err(ResultCode::KERNEL_INVALID_MEMORY_REGION);
        }
        if self.system_resource_size == 0 {
            return SvcResponse::err(ResultCode::KERNEL_INVALID_STATE);
        }
        match self.page_table.validate_map_physical_memory(addr, size) {
            Ok(unmapped) if unmapped.is_zero() => SvcResponse::ok(SvcPayload::None),
            Ok(_) => SvcResponse {
                result: ResultCode::SUCCESS,
                payload: SvcPayload::None,
                effect: SvcEffect::PhysicalMemoryMapRequired { addr, size },
                mapping_batch: None,
            },
            Err(e) => SvcResponse::err(e.to_result_code()),
        }
    }

    fn handle_map_transfer_memory(
        &mut self,
        handle: u32,
        addr: GuestVAddr,
        size: ByteLen,
        permission: MemoryPermission,
    ) -> SvcResponse {
        if (addr.get() & GUEST_PAGE_MASK) != 0 {
            return SvcResponse::err(ResultCode::KERNEL_INVALID_ADDRESS);
        }
        if size.is_zero() || (size.get() & GUEST_PAGE_MASK) != 0 {
            return SvcResponse::err(ResultCode::KERNEL_INVALID_SIZE);
        }
        let Some(end) = addr.get().checked_add(size.get()) else {
            return SvcResponse::err(ResultCode::KERNEL_INVALID_CURRENT_MEMORY);
        };
        if end > self.page_table.address_limit() {
            return SvcResponse::err(ResultCode::KERNEL_INVALID_CURRENT_MEMORY);
        }
        if !permission.is_valid_user_reprotect() {
            return SvcResponse::err(ResultCode::KERNEL_INVALID_STATE);
        }

        let Ok(obj_h) = self.handle_table.resolve_without_pseudo(handle) else {
            return SvcResponse::err(ResultCode::KERNEL_INVALID_HANDLE);
        };
        let Some(&KObject::TransferMemory(trmem)) = self.objects.get(obj_h).ok() else {
            return SvcResponse::err(ResultCode::KERNEL_INVALID_HANDLE);
        };
        if size != trmem.size {
            return SvcResponse::err(ResultCode::KERNEL_INVALID_SIZE);
        }
        if permission != trmem.permission || self.mapped_transfer_memories.contains_key(&obj_h) {
            return SvcResponse::err(ResultCode::KERNEL_INVALID_STATE);
        }
        let target_state = if trmem.permission == MemoryPermission::NONE {
            MemoryState::Transferred
        } else {
            MemoryState::SharedTransferred
        };
        if !self.page_table.can_contain(addr, size, target_state) {
            return SvcResponse::err(ResultCode::KERNEL_INVALID_MEMORY_REGION);
        }
        let Ok(runs) = self.page_table.translate_va(trmem.address, trmem.size) else {
            return SvcResponse::err(ResultCode::KERNEL_INVALID_CURRENT_MEMORY);
        };

        match self.page_table.map_transfer_memory(
            addr,
            &runs,
            target_state,
            MemoryPermission::READ_WRITE,
        ) {
            Ok(batch) => match self.published_page_table.apply_batch(&batch) {
                Ok(()) => {
                    self.mapped_transfer_memories.insert(obj_h, addr);
                    SvcResponse::ok_with_batch(SvcPayload::None, batch)
                }
                Err(e) => SvcResponse::err(e.to_result_code()),
            },
            Err(e) => SvcResponse::err(e.to_result_code()),
        }
    }

    fn handle_unmap_transfer_memory(
        &mut self,
        handle: u32,
        addr: GuestVAddr,
        size: ByteLen,
    ) -> SvcResponse {
        if (addr.get() & GUEST_PAGE_MASK) != 0 {
            return SvcResponse::err(ResultCode::KERNEL_INVALID_ADDRESS);
        }
        if size.is_zero() || (size.get() & GUEST_PAGE_MASK) != 0 {
            return SvcResponse::err(ResultCode::KERNEL_INVALID_SIZE);
        }
        let Some(end) = addr.get().checked_add(size.get()) else {
            return SvcResponse::err(ResultCode::KERNEL_INVALID_CURRENT_MEMORY);
        };
        if end > self.page_table.address_limit() {
            return SvcResponse::err(ResultCode::KERNEL_INVALID_CURRENT_MEMORY);
        }

        let Ok(obj_h) = self.handle_table.resolve_without_pseudo(handle) else {
            return SvcResponse::err(ResultCode::KERNEL_INVALID_HANDLE);
        };
        let Some(&KObject::TransferMemory(trmem)) = self.objects.get(obj_h).ok() else {
            return SvcResponse::err(ResultCode::KERNEL_INVALID_HANDLE);
        };
        if size != trmem.size {
            return SvcResponse::err(ResultCode::KERNEL_INVALID_SIZE);
        }
        if self.mapped_transfer_memories.get(&obj_h) != Some(&addr) {
            return SvcResponse::err(ResultCode::KERNEL_INVALID_STATE);
        }
        let target_state = if trmem.permission == MemoryPermission::NONE {
            MemoryState::Transferred
        } else {
            MemoryState::SharedTransferred
        };
        if !self.page_table.can_contain(addr, size, target_state) {
            return SvcResponse::err(ResultCode::KERNEL_INVALID_MEMORY_REGION);
        }

        match self
            .page_table
            .unmap_transfer_memory(addr, size, target_state)
        {
            Ok(batch) => match self.published_page_table.apply_batch(&batch) {
                Ok(()) => {
                    let _ = self.mapped_transfer_memories.remove(&obj_h);
                    SvcResponse::ok_with_batch(SvcPayload::None, batch)
                }
                Err(e) => SvcResponse::err(e.to_result_code()),
            },
            Err(e) => SvcResponse::err(e.to_result_code()),
        }
    }

    fn handle_flush_data_cache(&self, addr: GuestVAddr, size: ByteLen) -> SvcResponse {
        if size.is_zero() {
            return SvcResponse::err(ResultCode::KERNEL_INVALID_SIZE);
        }
        let Some(end) = addr.get().checked_add(size.get()) else {
            return SvcResponse::err(ResultCode::KERNEL_INVALID_CURRENT_MEMORY);
        };
        if end > self.page_table.address_limit() {
            return SvcResponse::err(ResultCode::KERNEL_INVALID_CURRENT_MEMORY);
        }
        SvcResponse::ok(SvcPayload::None)
    }

    fn handle_flush_process_data_cache(
        &self,
        handle: u32,
        addr: GuestVAddr,
        size: ByteLen,
    ) -> SvcResponse {
        if size.is_zero() {
            return SvcResponse::err(ResultCode::KERNEL_INVALID_SIZE);
        }
        let Some(end) = addr.get().checked_add(size.get()) else {
            return SvcResponse::err(ResultCode::KERNEL_INVALID_CURRENT_MEMORY);
        };
        if !matches!(
            self.handle_table.resolve(handle),
            Ok(ResolvedHandle::CurrentProcess)
        ) {
            return SvcResponse::err(ResultCode::KERNEL_INVALID_HANDLE);
        }
        if end > self.page_table.address_limit() {
            return SvcResponse::err(ResultCode::KERNEL_INVALID_CURRENT_MEMORY);
        }
        SvcResponse::ok(SvcPayload::None)
    }

    fn handle_set_heap_size(&mut self, size: ByteLen) -> SvcResponse {
        let cur = self.page_table.current_heap_size();
        if size.get() > cur.get() {
            if !size.get().is_multiple_of(HOS_REGION_ALIGNMENT) {
                return SvcResponse::err(ResultCode::KERNEL_INVALID_SIZE);
            }
            let available_pool = ByteLen::new(
                self.page_table
                    .application_memory_limit()
                    .get()
                    .saturating_sub(self.page_table.mapped_physical_memory_size().get()),
            );
            let effective_limit = self.page_table.heap_region().size.min(available_pool);
            if size > effective_limit {
                return SvcResponse::err(ResultCode::KERNEL_OUT_OF_MEMORY);
            }
            let delta = size.get().saturating_sub(cur.get());
            return SvcResponse {
                result: ResultCode::SUCCESS,
                payload: SvcPayload::U64(self.page_table.heap_region().start.get()),
                effect: SvcEffect::HeapGrowthRequired {
                    target_size: size,
                    delta_bytes: ByteLen::new(delta),
                },
                mapping_batch: None,
            };
        }
        match self.page_table.shrink_heap(size) {
            Ok((HeapResizeOutcome { heap_base, .. }, batch)) => {
                if let Some(b) = batch {
                    if let Err(e) = self.published_page_table.apply_batch(&b) {
                        return SvcResponse::err(e.to_result_code());
                    }
                    return SvcResponse::ok_with_batch(SvcPayload::U64(heap_base.get()), b);
                }
                SvcResponse::ok(SvcPayload::U64(heap_base.get()))
            }
            Err(e) => SvcResponse::err(e.to_result_code()),
        }
    }

    fn handle_map_shared_memory(
        &mut self,
        handle: u32,
        addr: GuestVAddr,
        size: ByteLen,
        permission: MemoryPermission,
    ) -> SvcResponse {
        let Ok(obj_h) = self.handle_table.resolve_without_pseudo(handle) else {
            return SvcResponse::err(ResultCode::KERNEL_INVALID_HANDLE);
        };
        let Some(&KObject::SharedMemory(shm)) = self.objects.get(obj_h).ok() else {
            return SvcResponse::err(ResultCode::KERNEL_INVALID_HANDLE);
        };
        if size != shm.size {
            return SvcResponse::err(ResultCode::KERNEL_INVALID_SIZE);
        }
        if permission != shm.user_permission && permission != shm.owner_permission {
            return SvcResponse::err(ResultCode::KERNEL_INVALID_NEW_MEMORY_PERMISSION);
        }
        match self
            .page_table
            .map_shared_memory(addr, shm.paddr, size, permission)
        {
            Ok(batch) => match self.published_page_table.apply_batch(&batch) {
                Ok(()) => SvcResponse::ok_with_batch(SvcPayload::None, batch),
                Err(e) => SvcResponse::err(e.to_result_code()),
            },
            Err(e) => SvcResponse::err(e.to_result_code()),
        }
    }

    fn handle_unmap_shared_memory(
        &mut self,
        handle: u32,
        addr: GuestVAddr,
        size: ByteLen,
    ) -> SvcResponse {
        let Ok(obj_h) = self.handle_table.resolve_without_pseudo(handle) else {
            return SvcResponse::err(ResultCode::KERNEL_INVALID_HANDLE);
        };
        let Some(&KObject::SharedMemory(shm)) = self.objects.get(obj_h).ok() else {
            return SvcResponse::err(ResultCode::KERNEL_INVALID_HANDLE);
        };
        if size != shm.size {
            return SvcResponse::err(ResultCode::KERNEL_INVALID_SIZE);
        }
        match self.page_table.unmap_shared_memory(addr, shm.paddr, size) {
            Ok(batch) => match self.published_page_table.apply_batch(&batch) {
                Ok(()) => SvcResponse::ok_with_batch(SvcPayload::None, batch),
                Err(e) => SvcResponse::err(e.to_result_code()),
            },
            Err(e) => SvcResponse::err(e.to_result_code()),
        }
    }

    fn handle_create_transfer_memory(
        &mut self,
        addr: GuestVAddr,
        size: ByteLen,
        permission: MemoryPermission,
    ) -> SvcResponse {
        if (addr.get() & GUEST_PAGE_MASK) != 0 {
            return SvcResponse::err(ResultCode::KERNEL_INVALID_ADDRESS);
        }
        if size.is_zero() || (size.get() & GUEST_PAGE_MASK) != 0 {
            return SvcResponse::err(ResultCode::KERNEL_INVALID_SIZE);
        }
        let Some(end) = addr.get().checked_add(size.get()) else {
            return SvcResponse::err(ResultCode::KERNEL_INVALID_CURRENT_MEMORY);
        };
        if end > self.page_table.address_limit() {
            return SvcResponse::err(ResultCode::KERNEL_INVALID_CURRENT_MEMORY);
        }
        if !permission.is_valid_user_reprotect() {
            return SvcResponse::err(ResultCode::KERNEL_INVALID_NEW_MEMORY_PERMISSION);
        }

        let batch = match self
            .page_table
            .lock_transfer_memory_source(addr, size, permission)
        {
            Ok(b) => b,
            Err(e) => return SvcResponse::err(e.to_result_code()),
        };

        let Ok(obj_h) = self
            .objects
            .insert(KObject::TransferMemory(KTransferMemory {
                address: addr,
                size,
                permission,
            }))
        else {
            let _ = self.page_table.unlock_transfer_memory_source(addr, size);
            return SvcResponse::err(ResultCode::KERNEL_OUT_OF_RESOURCE);
        };
        let gh = match self.insert_guest_handle(obj_h) {
            Ok(gh) => gh,
            Err(e) => {
                let _ = self.objects.remove(obj_h);
                let _ = self.page_table.unlock_transfer_memory_source(addr, size);
                return SvcResponse::err(e.to_result_code());
            }
        };
        if let Err(e) = self.published_page_table.apply_batch(&batch) {
            let _ = self.handle_table.remove(gh.raw());
            let _ = self.object_ref_counts.remove(&obj_h);
            let _ = self.objects.remove(obj_h);
            let _ = self.page_table.unlock_transfer_memory_source(addr, size);
            return SvcResponse::err(e.to_result_code());
        }
        SvcResponse::ok_with_batch(SvcPayload::Handle(gh), batch)
    }

    fn dispatch_thread_svc(&mut self, caller: KernelObjectHandle, req: &SvcRequest) -> SvcResponse {
        match *req {
            SvcRequest::CreateThread(params) => self.handle_create_thread(params),
            SvcRequest::StartThread { handle } => {
                let Ok(obj_h) = self.handle_table.resolve_without_pseudo(handle) else {
                    return SvcResponse::err(ResultCode::KERNEL_INVALID_HANDLE);
                };
                result_to_empty_response(self.scheduler.start_thread(&mut self.objects, obj_h))
            }
            SvcRequest::ExitThread => match self.scheduler.exit_thread(&mut self.objects, caller) {
                Ok(()) => {
                    self.active_thread_count = self.active_thread_count.saturating_sub(1);
                    if !self.object_ref_counts.contains_key(&caller) {
                        let _ = self.objects.remove(caller);
                    }
                    SvcResponse::ok(SvcPayload::None)
                }
                Err(rc) => SvcResponse::err(rc),
            },
            SvcRequest::SleepThread { timeout_ns } => {
                result_to_empty_response(self.scheduler.sleep_thread(
                    &mut self.objects,
                    caller,
                    timeout_ns,
                    self.system_tick,
                    self.platform,
                ))
            }
            SvcRequest::GetThreadPriority { handle } => {
                self.query_thread_field(caller, handle, |t| SvcPayload::U32(u32::from(t.priority)))
            }
            SvcRequest::SetThreadPriority { handle, priority } => {
                let Ok(obj_h) = self.resolve_thread_handle(caller, handle) else {
                    return SvcResponse::err(ResultCode::KERNEL_INVALID_HANDLE);
                };
                result_to_empty_response(self.scheduler.set_thread_priority(
                    &mut self.objects,
                    obj_h,
                    priority,
                ))
            }
            SvcRequest::GetThreadCoreMask { handle } => {
                self.query_thread_field(caller, handle, |t| SvcPayload::CoreMask {
                    ideal_core: t.ideal_core.map_or(IDEAL_CORE_DONT_CARE, i32::from),
                    affinity_mask: t.affinity_mask,
                })
            }
            SvcRequest::SetThreadCoreMask {
                handle,
                ideal_core,
                affinity_mask,
            } => {
                let Ok(obj_h) = self.resolve_thread_handle(caller, handle) else {
                    return SvcResponse::err(ResultCode::KERNEL_INVALID_HANDLE);
                };
                result_to_empty_response(self.scheduler.set_thread_core_mask(
                    &mut self.objects,
                    obj_h,
                    ideal_core,
                    affinity_mask,
                ))
            }
            SvcRequest::GetCurrentProcessorNumber => {
                let core = self
                    .objects
                    .get(caller)
                    .ok()
                    .and_then(KObject::as_thread)
                    .map_or(0, KThread::core_number);
                SvcResponse::ok(SvcPayload::U32(u32::from(core)))
            }
            SvcRequest::GetThreadId { handle } => {
                self.query_thread_field(caller, handle, |t| SvcPayload::U64(t.thread_id))
            }
            SvcRequest::SetThreadActivity { handle, activity } => {
                self.handle_set_thread_activity(caller, handle, activity)
            }
            SvcRequest::GetThreadContext3 {
                out_context,
                handle,
            } => self.handle_get_thread_context3(caller, out_context, handle),
            _ => SvcResponse::err(ResultCode::KERNEL_NOT_IMPLEMENTED),
        }
    }

    fn handle_set_thread_activity(
        &mut self,
        caller: KernelObjectHandle,
        handle: u32,
        raw_activity: u32,
    ) -> SvcResponse {
        let Some(activity) = ThreadActivity::from_raw(raw_activity) else {
            return SvcResponse::err(ResultCode::KERNEL_INVALID_ENUM_VALUE);
        };
        let obj_h = match self.handle_table.resolve(handle) {
            Ok(ResolvedHandle::CurrentThread) => return SvcResponse::err(ResultCode::KERNEL_BUSY),
            Ok(ResolvedHandle::Object(h)) if h == caller => {
                return SvcResponse::err(ResultCode::KERNEL_BUSY);
            }
            Ok(ResolvedHandle::Object(h)) => h,
            Ok(ResolvedHandle::CurrentProcess) | Err(_) => {
                return SvcResponse::err(ResultCode::KERNEL_INVALID_HANDLE);
            }
        };
        let Some(thread) = self.objects.get(obj_h).ok().and_then(KObject::as_thread) else {
            return SvcResponse::err(ResultCode::KERNEL_INVALID_HANDLE);
        };
        if thread.state == ThreadState::Terminated {
            return SvcResponse::err(ResultCode::KERNEL_INVALID_STATE);
        }
        match activity {
            ThreadActivity::Paused => {
                let paused = self.scheduler.pause_thread(&mut self.objects, obj_h);
                if paused.is_ok() {
                    self.scheduler
                        .wait_for_stop(&mut self.objects, caller, obj_h);
                }
                result_to_empty_response(paused)
            }
            ThreadActivity::Runnable => {
                result_to_empty_response(self.scheduler.resume_thread(&mut self.objects, obj_h))
            }
        }
    }

    fn handle_get_thread_context3(
        &mut self,
        caller: KernelObjectHandle,
        out_context: GuestVAddr,
        handle: u32,
    ) -> SvcResponse {
        let obj_h = match self.handle_table.resolve(handle) {
            Ok(ResolvedHandle::CurrentThread) => return SvcResponse::err(ResultCode::KERNEL_BUSY),
            Ok(ResolvedHandle::Object(h)) if h == caller => {
                return SvcResponse::err(ResultCode::KERNEL_BUSY);
            }
            Ok(ResolvedHandle::Object(h)) => h,
            Ok(ResolvedHandle::CurrentProcess) | Err(_) => {
                return SvcResponse::err(ResultCode::KERNEL_INVALID_HANDLE);
            }
        };
        let Some(thread) = self.objects.get(obj_h).ok().and_then(KObject::as_thread) else {
            return SvcResponse::err(ResultCode::KERNEL_INVALID_HANDLE);
        };
        if thread.state == ThreadState::Terminated || !self.scheduler.is_paused(obj_h) {
            return SvcResponse::err(ResultCode::KERNEL_INVALID_STATE);
        }
        self.scheduler
            .wait_for_stop(&mut self.objects, caller, obj_h);
        SvcResponse {
            result: ResultCode::KERNEL_NOT_IMPLEMENTED,
            payload: SvcPayload::None,
            effect: SvcEffect::ReadThreadContext {
                thread: obj_h,
                out_context,
            },
            mapping_batch: None,
        }
    }

    fn handle_create_thread(&mut self, params: ThreadCreateParams) -> SvcResponse {
        if self.active_thread_count >= self.max_threads {
            return SvcResponse::err(ResultCode::KERNEL_LIMIT_REACHED);
        }
        let obj_h = match self.scheduler.create_thread(&mut self.objects, params) {
            Ok(h) => h,
            Err(rc) => return SvcResponse::err(rc),
        };
        match self.insert_guest_handle(obj_h) {
            Ok(gh) => {
                self.active_thread_count = self.active_thread_count.saturating_add(1);
                SvcResponse::ok(SvcPayload::Handle(gh))
            }
            Err(e) => {
                let _ = self.objects.remove(obj_h);
                SvcResponse::err(e.to_result_code())
            }
        }
    }

    fn query_thread_field<F>(&self, caller: KernelObjectHandle, handle: u32, f: F) -> SvcResponse
    where
        F: FnOnce(&crate::kernel_objects::KThread) -> SvcPayload,
    {
        let Ok(obj_h) = self.resolve_thread_handle(caller, handle) else {
            return SvcResponse::err(ResultCode::KERNEL_INVALID_HANDLE);
        };
        match self.objects.get(obj_h).ok().and_then(KObject::as_thread) {
            Some(t) => SvcResponse::ok(f(t)),
            None => SvcResponse::err(ResultCode::KERNEL_INVALID_HANDLE),
        }
    }

    fn dispatch_sync_svc(&mut self, caller: KernelObjectHandle, req: SvcRequest) -> SvcResponse {
        match req {
            SvcRequest::SignalEvent { handle } => {
                let Ok(obj_h) = self.handle_table.resolve_without_pseudo(handle) else {
                    return SvcResponse::err(ResultCode::KERNEL_INVALID_HANDLE);
                };
                let target = match self.objects.get(obj_h) {
                    Ok(KObject::WritableEvent(w)) => w.readable_event,
                    Ok(KObject::Event(ev)) if !ev.is_readable_only() => obj_h,
                    _ => return SvcResponse::err(ResultCode::KERNEL_INVALID_HANDLE),
                };
                result_to_empty_response(self.scheduler.signal_event(&mut self.objects, target))
            }
            SvcRequest::ClearEvent { handle } => {
                let Ok(obj_h) = self.handle_table.resolve_without_pseudo(handle) else {
                    return SvcResponse::err(ResultCode::KERNEL_INVALID_HANDLE);
                };
                let target = match self.objects.get(obj_h) {
                    Ok(KObject::WritableEvent(w)) => w.readable_event,
                    Ok(KObject::Event(_)) => obj_h,
                    _ => return SvcResponse::err(ResultCode::KERNEL_INVALID_HANDLE),
                };
                result_to_empty_response(self.scheduler.clear_event(&mut self.objects, target))
            }
            SvcRequest::ResetSignal { handle } => {
                let Ok(obj_h) = self.handle_table.resolve_without_pseudo(handle) else {
                    return SvcResponse::err(ResultCode::KERNEL_INVALID_HANDLE);
                };
                result_to_empty_response(self.scheduler.reset_signal(&mut self.objects, obj_h))
            }
            SvcRequest::WaitSynchronization {
                handles,
                timeout_ns,
            } => {
                if handles.len() > MAX_WAIT_HANDLES {
                    return SvcResponse::err(ResultCode::KERNEL_OUT_OF_RANGE);
                }
                let mut resolved = Vec::with_capacity(handles.len());
                for raw in handles {
                    match self.handle_table.resolve_without_pseudo(raw) {
                        Ok(h) => resolved.push(h),
                        Err(e) => return SvcResponse::err(e.to_result_code()),
                    }
                }
                match self.scheduler.wait_synchronization(
                    &mut self.objects,
                    caller,
                    &resolved,
                    timeout_ns,
                    self.system_tick,
                    self.platform,
                ) {
                    Ok(WaitSyncOutcome::Signaled(idx)) => SvcResponse::ok(SvcPayload::U32(idx)),
                    Ok(WaitSyncOutcome::Blocked) => SvcResponse::ok(SvcPayload::None),
                    Err(rc) => SvcResponse::err(rc),
                }
            }
            SvcRequest::CancelSynchronization { handle } => {
                let Ok(obj_h) = self.resolve_thread_handle(caller, handle) else {
                    return SvcResponse::err(ResultCode::KERNEL_INVALID_HANDLE);
                };
                result_to_empty_response(
                    self.scheduler
                        .cancel_synchronization(&mut self.objects, obj_h),
                )
            }
            SvcRequest::CreateEvent => self.handle_create_event(),
            _ => SvcResponse::err(ResultCode::KERNEL_NOT_IMPLEMENTED),
        }
    }

    fn handle_create_event(&mut self) -> SvcResponse {
        let Ok(read_obj) = self
            .objects
            .insert(KObject::Event(KEvent::new_readable(false)))
        else {
            return SvcResponse::err(ResultCode::KERNEL_OUT_OF_RESOURCE);
        };
        let Ok(write_obj) = self.objects.insert(KObject::WritableEvent(KWritableEvent {
            readable_event: read_obj,
        })) else {
            let _ = self.objects.remove(read_obj);
            return SvcResponse::err(ResultCode::KERNEL_OUT_OF_RESOURCE);
        };
        // Hold one internal reference on `read_obj` owned by `write_obj` so the underlying
        // signaled state stays alive regardless of which handle the guest closes first.
        self.service_ref_counts.insert(read_obj, 1);

        let write_gh = match self.insert_guest_handle(write_obj) {
            Ok(gh) => gh,
            Err(e) => {
                let _ = self.service_ref_counts.remove(&read_obj);
                let _ = self.objects.remove(write_obj);
                let _ = self.objects.remove(read_obj);
                return SvcResponse::err(e.to_result_code());
            }
        };
        match self.insert_guest_handle(read_obj) {
            Ok(read_gh) => SvcResponse::ok(SvcPayload::HandlePair {
                first: write_gh,
                second: read_gh,
            }),
            Err(e) => {
                let _ = self.handle_close_handle(write_gh.raw());
                SvcResponse::err(e.to_result_code())
            }
        }
    }

    fn dispatch_user_mutex_svc(
        &mut self,
        caller: KernelObjectHandle,
        req: &SvcRequest,
        user_mem: Option<&mut dyn UserWordMemory>,
    ) -> SvcResponse {
        let Some(mem) = user_mem else {
            return SvcResponse::err(ResultCode::KERNEL_INVALID_STATE);
        };
        match *req {
            SvcRequest::ArbitrateLock {
                holding_handle,
                mutex_addr,
                requesting_handle,
            } => {
                let owner_raw = holding_handle & !HANDLE_WAIT_MASK;
                let owner_thread = self
                    .handle_table
                    .resolve_without_pseudo(owner_raw)
                    .ok()
                    .filter(|&h| {
                        self.objects
                            .get(h)
                            .ok()
                            .and_then(KObject::as_thread)
                            .is_some()
                    });
                match arbitrate_lock_with_owner(
                    &mut self.scheduler,
                    &mut self.objects,
                    mem,
                    ArbitrateLockRequest {
                        current_thread: caller,
                        holding_handle,
                        mutex_addr,
                        requesting_handle,
                        owner_thread,
                    },
                ) {
                    Ok(_) => SvcResponse::ok(SvcPayload::None),
                    Err(rc) => SvcResponse::err(rc),
                }
            }
            SvcRequest::ArbitrateUnlock { mutex_addr } => {
                match arbitrate_unlock(&mut self.scheduler, &mut self.objects, mem, mutex_addr) {
                    Ok(_) => SvcResponse::ok(SvcPayload::None),
                    Err(rc) => SvcResponse::err(rc),
                }
            }
            SvcRequest::WaitProcessWideKeyAtomic {
                mutex_addr,
                condvar_addr,
                thread_handle,
                timeout_ns,
            } => {
                let params = WaitProcessWideKeyParams {
                    current_thread: caller,
                    mutex_addr,
                    condvar_addr,
                    current_guest_handle: thread_handle,
                    timeout_ns,
                    now_tick: self.system_tick,
                    platform: self.platform,
                };
                result_to_empty_response(wait_process_wide_key_atomic(
                    &mut self.scheduler,
                    &mut self.objects,
                    mem,
                    params,
                ))
            }
            SvcRequest::SignalProcessWideKey {
                condvar_addr,
                count,
            } => match signal_process_wide_key_with_handles(
                &mut self.scheduler,
                &mut self.objects,
                Some(&self.handle_table),
                mem,
                condvar_addr,
                count,
            ) {
                Ok(_) => SvcResponse::ok(SvcPayload::None),
                Err(rc) => SvcResponse::err(rc),
            },
            SvcRequest::WaitForAddress {
                addr,
                arb_type,
                value,
                timeout_ns,
            } => {
                let Some(kind) = ArbitrationType::from_raw(arb_type) else {
                    return SvcResponse::err(ResultCode::KERNEL_INVALID_ENUM_VALUE);
                };
                result_to_empty_response(wait_for_address(
                    &mut self.scheduler,
                    &mut self.objects,
                    mem,
                    WaitForAddressParams {
                        current_thread: caller,
                        addr,
                        arb_type: kind,
                        value,
                        timeout_ns,
                        now_tick: self.system_tick,
                        platform: self.platform,
                    },
                ))
            }
            SvcRequest::SignalToAddress {
                addr,
                signal_type,
                value,
                count,
            } => {
                let Some(kind) = SignalType::from_raw(signal_type) else {
                    return SvcResponse::err(ResultCode::KERNEL_INVALID_ENUM_VALUE);
                };
                match signal_to_address(
                    &mut self.scheduler,
                    &mut self.objects,
                    mem,
                    addr,
                    kind,
                    value,
                    count,
                ) {
                    Ok(_) => SvcResponse::ok(SvcPayload::None),
                    Err(rc) => SvcResponse::err(rc),
                }
            }
            _ => SvcResponse::err(ResultCode::KERNEL_NOT_IMPLEMENTED),
        }
    }

    fn dispatch_misc_svc(&mut self, caller: KernelObjectHandle, req: SvcRequest) -> SvcResponse {
        match req {
            SvcRequest::ExitProcess => {
                self.process_exited = true;
                SvcResponse {
                    result: ResultCode::SUCCESS,
                    payload: SvcPayload::None,
                    effect: SvcEffect::ProcessExited,
                    mapping_batch: None,
                }
            }
            SvcRequest::CloseHandle { handle } => self.handle_close_handle(handle),
            SvcRequest::GetSystemTick => SvcResponse::ok(SvcPayload::U64(self.system_tick)),
            SvcRequest::ConnectToNamedPort { name } => self.handle_connect_to_named_port(&name),
            SvcRequest::SendSyncRequest { session_handle } => {
                self.handle_send_sync_request(session_handle)
            }
            SvcRequest::SendSyncRequestWithUserBuffer {
                message_buffer,
                message_buffer_size,
                session_handle,
            } => self.handle_send_sync_request_with_user_buffer(
                message_buffer,
                message_buffer_size,
                session_handle,
            ),
            SvcRequest::GetResourceLimitLimitValue { handle, resource } => {
                self.handle_get_resource_limit_limit_value(handle, resource)
            }
            SvcRequest::GetResourceLimitCurrentValue { handle, resource } => {
                self.handle_get_resource_limit_current_value(handle, resource)
            }
            SvcRequest::SynchronizePreemptionState => {
                self.scheduler.unpin_thread(&mut self.objects, caller);
                SvcResponse::ok(SvcPayload::None)
            }
            SvcRequest::GetProcessId { handle } => match self.handle_table.resolve(handle) {
                Ok(ResolvedHandle::CurrentProcess | ResolvedHandle::CurrentThread) => {
                    SvcResponse::ok(SvcPayload::U64(self.process_id))
                }
                Ok(ResolvedHandle::Object(obj_h)) => {
                    if self
                        .objects
                        .get(obj_h)
                        .ok()
                        .and_then(KObject::as_thread)
                        .is_some()
                    {
                        SvcResponse::ok(SvcPayload::U64(self.process_id))
                    } else {
                        SvcResponse::err(ResultCode::KERNEL_INVALID_HANDLE)
                    }
                }
                Err(e) => SvcResponse::err(e.to_result_code()),
            },
            SvcRequest::Break {
                reason,
                address,
                size,
                payload_u32,
            } => {
                // Horizon OS `BreakReason::NotificationOnlyFlag` (bit 31) is a non-fatal
                // debugger/runtime notification (e.g. DLL load/unload or SDK markers) and
                // returns `ResultSuccess` without halting the process.
                const BREAK_REASON_NOTIFICATION_ONLY_FLAG: u32 = 0x8000_0000;
                if (reason & BREAK_REASON_NOTIFICATION_ONLY_FLAG) != 0 {
                    return SvcResponse::ok(SvcPayload::None);
                }
                let ev = BreakEvent {
                    reason,
                    address,
                    size,
                    payload_u32,
                };
                if self.break_events.len() < MAX_BREAK_EVENTS {
                    self.break_events.push(ev);
                }
                SvcResponse {
                    result: ResultCode::SUCCESS,
                    payload: SvcPayload::None,
                    effect: SvcEffect::BreakTriggered(ev),
                    mapping_batch: None,
                }
            }
            SvcRequest::OutputDebugString { bytes } => {
                if self.debug_log.len() < MAX_DEBUG_LOG_ENTRIES {
                    let capped = bytes
                        .get(..bytes.len().min(MAX_DEBUG_STRING_BYTES))
                        .unwrap_or(&[]);
                    self.debug_log
                        .push(String::from_utf8_lossy(capped).into_owned());
                }
                SvcResponse::ok(SvcPayload::None)
            }
            SvcRequest::GetInfo {
                info_type,
                handle,
                info_sub_id,
            } => self.handle_get_info(caller, info_type, handle, info_sub_id),
            _ => SvcResponse::err(ResultCode::KERNEL_NOT_IMPLEMENTED),
        }
    }

    fn handle_close_handle(&mut self, handle: u32) -> SvcResponse {
        let obj_h = match self.handle_table.remove(handle) {
            Ok(h) => h,
            Err(e) => return SvcResponse::err(e.to_result_code()),
        };

        let remaining = match self.object_ref_counts.get_mut(&obj_h) {
            Some(count) => {
                *count = count.saturating_sub(1);
                *count
            }
            None => 0,
        };

        if remaining > 0 {
            return SvcResponse::ok(SvcPayload::None);
        }

        let _ = self.object_ref_counts.remove(&obj_h);
        if self.service_ref_count(obj_h) > 0 {
            return SvcResponse::ok(SvcPayload::None);
        }

        let (effect, mapping_batch) = self.reclaim_unreferenced_object(obj_h);
        SvcResponse {
            result: ResultCode::SUCCESS,
            payload: SvcPayload::None,
            effect,
            mapping_batch,
        }
    }

    /// Reclaims a kernel object once both guest handle and service reference counts reach zero.
    ///
    /// Returns [`SvcEffect::SessionClosed`] when a `KClientSession` is reclaimed,
    /// [`SvcEffect::ThreadReclaimed`] when an unstarted (`ThreadState::Created`) `KThread` is
    /// reclaimed, and [`SvcEffect::None`] otherwise.
    fn reclaim_unreferenced_object(
        &mut self,
        obj_h: KernelObjectHandle,
    ) -> (SvcEffect, Option<MappingChangeBatch>) {
        let mut reclaim_object = false;
        let mut decrement_port = None;
        let mut decrement_thread_quota = false;
        let mut release_paired_readable = None;
        let mut unlock_transfer_mem = None;
        let mut effect = SvcEffect::None;

        match self.objects.get(obj_h) {
            Ok(KObject::ClientSession(sess)) => {
                reclaim_object = true;
                decrement_port = sess.port_handle;
                effect = SvcEffect::SessionClosed { session: obj_h };
            }
            Ok(KObject::WritableEvent(w)) => {
                reclaim_object = true;
                release_paired_readable = Some(w.readable_event);
            }
            Ok(KObject::TransferMemory(trmem)) => {
                reclaim_object = true;
                unlock_transfer_mem = Some((trmem.address, trmem.size));
                let _ = self.mapped_transfer_memories.remove(&obj_h);
            }
            Ok(
                KObject::Event(_)
                | KObject::SharedMemory(_)
                | KObject::ClientPort(_)
                | KObject::ResourceLimit(_),
            ) => {
                reclaim_object = true;
            }
            Ok(KObject::Thread(t)) if t.state == ThreadState::Created => {
                reclaim_object = true;
                decrement_thread_quota = true;
                effect = SvcEffect::ThreadReclaimed { thread: obj_h };
            }
            Ok(KObject::Thread(t)) if t.state == ThreadState::Terminated => {
                reclaim_object = true;
            }
            Ok(KObject::Thread(_)) | Err(_) => {}
        }

        if let Some(port_h) = decrement_port
            && let Ok(KObject::ClientPort(port)) = self.objects.get_mut(port_h)
        {
            port.active_sessions = port.active_sessions.saturating_sub(1);
        }
        if decrement_thread_quota {
            self.active_thread_count = self.active_thread_count.saturating_sub(1);
        }
        if reclaim_object {
            let _ = self.objects.remove(obj_h);
        }
        if let Some(read_obj) = release_paired_readable {
            let _ = self.release_service_ref(read_obj);
        }
        let mapping_batch = if let Some((addr, size)) = unlock_transfer_mem {
            if let Ok(batch) = self.page_table.unlock_transfer_memory_source(addr, size) {
                let _ = self.published_page_table.apply_batch(&batch);
                Some(batch)
            } else {
                None
            }
        } else {
            None
        };

        (effect, mapping_batch)
    }

    fn handle_connect_to_named_port(&mut self, name: &str) -> SvcResponse {
        let Some(&port_h) = self.named_ports.get(name) else {
            return SvcResponse::err(ResultCode::KERNEL_NOT_FOUND);
        };
        let port_name = match self.objects.get_mut(port_h) {
            Ok(KObject::ClientPort(port)) => {
                if port.active_sessions >= port.max_sessions {
                    return SvcResponse::err(ResultCode::KERNEL_OUT_OF_SESSIONS);
                }
                port.active_sessions = port.active_sessions.saturating_add(1);
                port.name.clone()
            }
            _ => return SvcResponse::err(ResultCode::KERNEL_PORT_CLOSED),
        };
        let Ok(sess_h) = self.objects.insert(KObject::ClientSession(KClientSession {
            port_handle: Some(port_h),
            port_name: port_name.clone(),
            closed: false,
        })) else {
            if let Ok(KObject::ClientPort(port)) = self.objects.get_mut(port_h) {
                port.active_sessions = port.active_sessions.saturating_sub(1);
            }
            return SvcResponse::err(ResultCode::KERNEL_OUT_OF_RESOURCE);
        };
        match self.insert_guest_handle(sess_h) {
            Ok(gh) => SvcResponse {
                result: ResultCode::SUCCESS,
                payload: SvcPayload::Handle(gh),
                effect: SvcEffect::SessionConnected {
                    session: sess_h,
                    port_name,
                },
                mapping_batch: None,
            },
            Err(e) => {
                let _ = self.objects.remove(sess_h);
                if let Ok(KObject::ClientPort(port)) = self.objects.get_mut(port_h) {
                    port.active_sessions = port.active_sessions.saturating_sub(1);
                }
                SvcResponse::err(e.to_result_code())
            }
        }
    }

    fn handle_send_sync_request(&self, session_handle: u32) -> SvcResponse {
        let Ok(obj_h) = self.handle_table.resolve_without_pseudo(session_handle) else {
            return SvcResponse::err(ResultCode::KERNEL_INVALID_HANDLE);
        };
        match self.objects.get(obj_h) {
            Ok(KObject::ClientSession(sess)) if !sess.closed => SvcResponse {
                result: ResultCode::SUCCESS,
                payload: SvcPayload::None,
                effect: SvcEffect::IpcSendSyncRequest { session: obj_h },
                mapping_batch: None,
            },
            Ok(KObject::ClientSession(_)) => SvcResponse::err(ResultCode::KERNEL_SESSION_CLOSED),
            _ => SvcResponse::err(ResultCode::KERNEL_INVALID_HANDLE),
        }
    }

    fn handle_send_sync_request_with_user_buffer(
        &self,
        message_buffer: GuestVAddr,
        message_buffer_size: ByteLen,
        session_handle: u32,
    ) -> SvcResponse {
        if (message_buffer.get() & GUEST_PAGE_MASK) != 0 {
            return SvcResponse::err(ResultCode::KERNEL_INVALID_ADDRESS);
        }
        if message_buffer_size.is_zero() || (message_buffer_size.get() & GUEST_PAGE_MASK) != 0 {
            return SvcResponse::err(ResultCode::KERNEL_INVALID_SIZE);
        }
        if self
            .page_table
            .validate_ipc_user_buffer(message_buffer, message_buffer_size)
            .is_err()
        {
            return SvcResponse::err(ResultCode::KERNEL_INVALID_CURRENT_MEMORY);
        }
        self.handle_send_sync_request(session_handle)
    }

    fn handle_get_resource_limit_limit_value(&self, handle: u32, raw_resource: u32) -> SvcResponse {
        let Some(resource) = LimitableResource::from_raw(raw_resource) else {
            return SvcResponse::err(ResultCode::KERNEL_INVALID_ENUM_VALUE);
        };
        let Ok(obj_h) = self.handle_table.resolve_without_pseudo(handle) else {
            return SvcResponse::err(ResultCode::KERNEL_INVALID_HANDLE);
        };
        let Ok(KObject::ResourceLimit(rl)) = self.objects.get(obj_h) else {
            return SvcResponse::err(ResultCode::KERNEL_INVALID_HANDLE);
        };
        let idx = resource as usize;
        let val = rl.limits.get(idx).copied().unwrap_or(0);
        SvcResponse::ok(SvcPayload::U64(val.cast_unsigned()))
    }

    fn handle_get_resource_limit_current_value(
        &self,
        handle: u32,
        raw_resource: u32,
    ) -> SvcResponse {
        let Some(resource) = LimitableResource::from_raw(raw_resource) else {
            return SvcResponse::err(ResultCode::KERNEL_INVALID_ENUM_VALUE);
        };
        let Ok(obj_h) = self.handle_table.resolve_without_pseudo(handle) else {
            return SvcResponse::err(ResultCode::KERNEL_INVALID_HANDLE);
        };
        let Ok(KObject::ResourceLimit(_)) = self.objects.get(obj_h) else {
            return SvcResponse::err(ResultCode::KERNEL_INVALID_HANDLE);
        };
        let current = match resource {
            LimitableResource::PhysicalMemoryMax => {
                i64::try_from(self.page_table.used_memory_size().get()).unwrap_or(i64::MAX)
            }
            LimitableResource::ThreadCountMax => i64::from(self.active_thread_count),
            LimitableResource::EventCountMax => self.count_objects(|o| o.as_event().is_some()),
            LimitableResource::TransferMemoryCountMax => {
                self.count_objects(|o| matches!(o, KObject::TransferMemory(_)))
            }
            LimitableResource::SessionCountMax => {
                self.count_objects(|o| matches!(o, KObject::ClientSession(_)))
            }
        };
        SvcResponse::ok(SvcPayload::U64(current.cast_unsigned()))
    }

    fn count_objects(&self, mut pred: impl FnMut(&KObject) -> bool) -> i64 {
        let mut count = 0_i64;
        let _ = self.objects.try_for_each(|_, obj| {
            if pred(obj) {
                count = count.saturating_add(1);
            }
            std::ops::ControlFlow::<()>::Continue(())
        });
        count
    }

    fn handle_get_info(
        &mut self,
        caller: KernelObjectHandle,
        raw_info_type: u32,
        handle: u32,
        info_sub_id: u64,
    ) -> SvcResponse {
        let Some(info_type) = InfoType::from_raw(raw_info_type) else {
            return SvcResponse::err(ResultCode::KERNEL_INVALID_ENUM_VALUE);
        };

        if let Some(response) = self.switch2_extended_info(info_type, handle, info_sub_id) {
            return response;
        }

        if info_type == InfoType::RandomEntropy {
            if handle != 0 {
                return SvcResponse::err(ResultCode::KERNEL_INVALID_HANDLE);
            }
            if info_sub_id > 3 {
                return SvcResponse::err(ResultCode::KERNEL_INVALID_COMBINATION);
            }
            let entropy = 0x5649_4245_5244_454Eu64.wrapping_mul(info_sub_id.wrapping_add(1))
                ^ self.program_id.get();
            return SvcResponse::ok(SvcPayload::U64(entropy));
        }

        if info_type == InfoType::ResourceLimit {
            if handle != INVALID_GUEST_HANDLE {
                return SvcResponse::err(ResultCode::KERNEL_INVALID_HANDLE);
            }
            if info_sub_id != 0 {
                return SvcResponse::err(ResultCode::KERNEL_INVALID_COMBINATION);
            }
            let rl_handle = if let Some(h) = self.resource_limit_handle {
                h
            } else {
                // Unrelated quotas must not grow with the guest thread budget.
                let obj_cap = 256;
                let rl = KResourceLimit {
                    limits: [
                        i64::try_from(self.page_table.application_memory_limit().get())
                            .unwrap_or(i64::MAX),
                        i64::from(self.max_threads),
                        obj_cap,
                        obj_cap,
                        obj_cap,
                    ],
                };
                let Ok(h) = self.objects.insert(KObject::ResourceLimit(rl)) else {
                    return SvcResponse::err(ResultCode::KERNEL_OUT_OF_RESOURCE);
                };
                self.service_ref_counts.insert(h, 1);
                self.resource_limit_handle = Some(h);
                h
            };
            return match self.insert_guest_handle(rl_handle) {
                Ok(gh) => SvcResponse::ok(SvcPayload::U64(u64::from(gh.raw()))),
                Err(e) => SvcResponse::err(e.to_result_code()),
            };
        }

        if info_type == InfoType::IdleTickCount {
            let core_valid =
                info_sub_id == u64::MAX || info_sub_id < u64::from(self.platform.application_cores);
            if !core_valid {
                return SvcResponse::err(ResultCode::KERNEL_INVALID_COMBINATION);
            }
            if handle != INVALID_GUEST_HANDLE {
                return SvcResponse::err(ResultCode::KERNEL_INVALID_HANDLE);
            }
            return SvcResponse::ok(SvcPayload::U64(0));
        }

        if info_type == InfoType::InitialProcessIdRange {
            if handle != INVALID_GUEST_HANDLE {
                return SvcResponse::err(ResultCode::KERNEL_INVALID_HANDLE);
            }
            return match info_sub_id {
                0 => SvcResponse::ok(SvcPayload::U64(0)),
                1 => SvcResponse::ok(SvcPayload::U64(64)),
                _ => SvcResponse::err(ResultCode::KERNEL_INVALID_COMBINATION),
            };
        }

        if info_type == InfoType::ThreadTickCount {
            let core_valid =
                info_sub_id == u64::MAX || info_sub_id < u64::from(self.platform.application_cores);
            if !core_valid {
                return SvcResponse::err(ResultCode::KERNEL_INVALID_COMBINATION);
            }
            let Ok(obj_h) = self.resolve_thread_handle(caller, handle) else {
                return SvcResponse::err(ResultCode::KERNEL_INVALID_HANDLE);
            };
            let Some(thread) = self.objects.get(obj_h).ok().and_then(KObject::as_thread) else {
                return SvcResponse::err(ResultCode::KERNEL_INVALID_HANDLE);
            };
            let ticks = if obj_h == caller
                && (info_sub_id == u64::MAX || u64::from(thread.core_number()) == info_sub_id)
            {
                self.system_tick
            } else {
                0
            };
            return SvcResponse::ok(SvcPayload::U64(ticks));
        }

        if info_sub_id != 0 {
            return SvcResponse::err(ResultCode::KERNEL_INVALID_COMBINATION);
        }

        if handle != 0
            && !matches!(
                self.handle_table.resolve(handle),
                Ok(ResolvedHandle::CurrentProcess)
            )
        {
            return SvcResponse::err(ResultCode::KERNEL_INVALID_HANDLE);
        }

        let value = match info_type {
            InfoType::CoreMask => valid_core_mask(self.platform.application_cores),
            InfoType::PriorityMask => u64::MAX,
            InfoType::AliasRegionAddress => self.page_table.alias_region().start.get(),
            InfoType::AliasRegionSize => self.page_table.alias_region().size.get(),
            InfoType::HeapRegionAddress => self.page_table.heap_region().start.get(),
            InfoType::HeapRegionSize => self.page_table.heap_region().size.get(),
            InfoType::TotalMemorySize | InfoType::TotalNonSystemMemorySize => {
                self.page_table.application_memory_limit().get()
            }
            InfoType::UsedMemorySize | InfoType::UsedNonSystemMemorySize => {
                self.page_table.used_memory_size().get()
            }
            InfoType::SystemResourceSizeTotal => self.system_resource_size,
            InfoType::DebuggerAttached
            | InfoType::RandomEntropy
            | InfoType::ResourceLimit
            | InfoType::IdleTickCount
            | InfoType::SystemResourceSizeUsed
            | InfoType::InitialProcessIdRange
            | InfoType::ThreadTickCount
            | InfoType::AliasRegionExtraSize
            | InfoType::RemoteRegionAddress
            | InfoType::RemoteRegionSize
            | InfoType::RemoteMemoryUsed
            | InfoType::RemoteMemoryTotal
            | InfoType::MemoryMappingAlignment => 0,
            InfoType::UserExceptionContextAddress => {
                self.process_local_region.map_or(0, GuestVAddr::get)
            }
            InfoType::AslrRegionAddress => self.page_table.aslr_region().start.get(),
            InfoType::AslrRegionSize => self.page_table.aslr_region().size.get(),
            InfoType::StackRegionAddress => self.page_table.stack_region().start.get(),
            InfoType::StackRegionSize => self.page_table.stack_region().size.get(),
            InfoType::ProgramId => self.program_id.get(),
            InfoType::IsApplication => 1,
            InfoType::FreeThreadCount => {
                u64::from(self.max_threads.saturating_sub(self.active_thread_count))
            }
        };
        SvcResponse::ok(SvcPayload::U64(value))
    }

    /// `GetInfo` types only the Switch 2 kernel knows (`29..=33`): there are no remote mappings,
    /// and ordinary mappings align to the page size. `None` for every other type.
    fn switch2_extended_info(
        &self,
        info_type: InfoType,
        handle: u32,
        info_sub_id: u64,
    ) -> Option<SvcResponse> {
        if !matches!(
            info_type,
            InfoType::RemoteRegionAddress
                | InfoType::RemoteRegionSize
                | InfoType::RemoteMemoryUsed
                | InfoType::RemoteMemoryTotal
                | InfoType::MemoryMappingAlignment
        ) {
            return None;
        }
        if self.platform.platform != Platform::Switch2 || info_sub_id != 0 {
            return Some(SvcResponse::err(ResultCode::KERNEL_INVALID_ENUM_VALUE));
        }
        if handle != 0
            && !matches!(
                self.handle_table.resolve(handle),
                Ok(ResolvedHandle::CurrentProcess)
            )
        {
            return Some(SvcResponse::err(ResultCode::KERNEL_INVALID_HANDLE));
        }
        let value = if info_type == InfoType::MemoryMappingAlignment {
            GUEST_PAGE_SIZE
        } else {
            0
        };
        Some(SvcResponse::ok(SvcPayload::U64(value)))
    }

    fn resolve_thread_handle(
        &self,
        caller: KernelObjectHandle,
        raw: u32,
    ) -> Result<KernelObjectHandle, ResultCode> {
        match self.handle_table.resolve(raw) {
            Ok(ResolvedHandle::CurrentThread) => Ok(caller),
            Ok(ResolvedHandle::Object(h)) => Ok(h),
            Ok(ResolvedHandle::CurrentProcess) | Err(_) => Err(ResultCode::KERNEL_INVALID_HANDLE),
        }
    }
}

const fn result_to_empty_response(res: Result<(), ResultCode>) -> SvcResponse {
    match res {
        Ok(()) => SvcResponse::ok(SvcPayload::None),
        Err(rc) => SvcResponse::err(rc),
    }
}

#[cfg(test)]
mod tests {
    use viberden_hw_spec::{DramLayout, PlatformFacts};
    use viberden_memory_model::MappingEpochClock;
    use viberden_types::{ByteLen, GuestVAddr, TitleId};

    use super::{
        BreakEvent, InfoType, KernelConfig, KernelState, SvcEffect, SvcId, SvcPayload, SvcRequest,
    };
    use crate::handle_table::{PSEUDO_HANDLE_CURRENT_PROCESS, PSEUDO_HANDLE_CURRENT_THREAD};
    use crate::kernel_objects::{DEFAULT_MAX_KERNEL_OBJECTS, ThreadState};
    use crate::memory_types::{AddressSpaceKind, MemoryPermission, MemoryState, RegionBounds};
    use crate::page_table::{DEFAULT_MAX_VM_REGIONS, HOS_ASLR_START_39, PageTableConfig};
    use crate::result::ResultCode;
    use crate::scheduler::ThreadCreateParams;

    fn make_kernel(
        platform: PlatformFacts,
        dram_layout: DramLayout,
    ) -> (KernelState, viberden_types::KernelObjectHandle) {
        let cfg = KernelConfig {
            page_table: PageTableConfig {
                address_space_kind: AddressSpaceKind::Bit64,
                platform,
                dram_layout,
                code_range: RegionBounds::new(
                    GuestVAddr::new(HOS_ASLR_START_39),
                    ByteLen::new(0x40_0000),
                ),
                max_regions: DEFAULT_MAX_VM_REGIONS,
                application_memory_cap: None,
            },
            handle_table_size: 256,
            max_kernel_objects: DEFAULT_MAX_KERNEL_OBJECTS,
            max_threads: 64,
            program_id: TitleId::new(0x0400_A3A0_1EE4_C000),
            process_id: 42,
        };
        let mut kernel = KernelState::new(cfg, MappingEpochClock::new()).unwrap();
        let main_thread = kernel
            .scheduler
            .create_thread(
                &mut kernel.objects,
                ThreadCreateParams {
                    entry: GuestVAddr::new(HOS_ASLR_START_39),
                    arg: 0,
                    stack_top: GuestVAddr::new(0x1_0000_0000),
                    tls_addr: GuestVAddr::new(0x1_0001_0000),
                    priority: 44,
                    ideal_core: 0,
                    affinity_mask: 0,
                },
            )
            .unwrap();
        kernel.active_thread_count = 1;
        kernel
            .scheduler
            .start_thread(&mut kernel.objects, main_thread)
            .unwrap();
        (kernel, main_thread)
    }

    fn get_info(
        k: &mut KernelState,
        t: viberden_types::KernelObjectHandle,
        ty: u32,
        h: u32,
        sub: u64,
    ) -> crate::svc::SvcResponse {
        k.dispatch_svc(
            t,
            SvcRequest::GetInfo {
                info_type: ty,
                handle: h,
                info_sub_id: sub,
            },
            None,
        )
    }

    #[test]
    fn svc_get_info_derives_switch1_and_switch2_values_from_platform_facts() {
        let (mut k1, t1) = make_kernel(PlatformFacts::SWITCH1, DramLayout::Gb4);
        let (mut k2, t2) = make_kernel(PlatformFacts::SWITCH2, DramLayout::Gb12);

        assert_eq!(
            get_info(
                &mut k1,
                t1,
                InfoType::CoreMask as u32,
                PSEUDO_HANDLE_CURRENT_PROCESS,
                0
            )
            .payload,
            SvcPayload::U64(0x0F)
        );
        assert_eq!(
            get_info(
                &mut k2,
                t2,
                InfoType::CoreMask as u32,
                PSEUDO_HANDLE_CURRENT_PROCESS,
                0
            )
            .payload,
            SvcPayload::U64(0x3F)
        );
        assert_eq!(
            get_info(
                &mut k1,
                t1,
                InfoType::TotalMemorySize as u32,
                PSEUDO_HANDLE_CURRENT_PROCESS,
                0,
            )
            .payload,
            SvcPayload::U64(
                PlatformFacts::SWITCH1
                    .application_memory_bytes(DramLayout::Gb4)
                    .unwrap()
                    .get()
            )
        );
        assert_eq!(
            get_info(
                &mut k2,
                t2,
                InfoType::TotalMemorySize as u32,
                PSEUDO_HANDLE_CURRENT_PROCESS,
                0,
            )
            .payload,
            SvcPayload::U64(
                PlatformFacts::SWITCH2
                    .application_memory_bytes(DramLayout::Gb12)
                    .unwrap()
                    .get()
            )
        );
        assert_eq!(
            get_info(
                &mut k2,
                t2,
                InfoType::ProgramId as u32,
                PSEUDO_HANDLE_CURRENT_PROCESS,
                0
            )
            .payload,
            SvcPayload::U64(0x0400_A3A0_1EE4_C000)
        );
        assert_eq!(
            get_info(
                &mut k2,
                t2,
                InfoType::FreeThreadCount as u32,
                PSEUDO_HANDLE_CURRENT_PROCESS,
                0,
            )
            .payload,
            SvcPayload::U64(63)
        );
        assert_eq!(
            get_info(&mut k2, t2, InfoType::RandomEntropy as u32, 0, 2).result,
            ResultCode::SUCCESS
        );
        assert_eq!(
            get_info(&mut k2, t2, 999, PSEUDO_HANDLE_CURRENT_PROCESS, 0).result,
            ResultCode::KERNEL_INVALID_ENUM_VALUE
        );
        assert_eq!(
            get_info(
                &mut k2,
                t2,
                InfoType::CoreMask as u32,
                PSEUDO_HANDLE_CURRENT_PROCESS,
                1
            )
            .result,
            ResultCode::KERNEL_INVALID_COMBINATION
        );
    }

    #[test]
    fn core_svc_dispatch_histogram_memory_and_unknown_svc() {
        let (mut k, main_t) = make_kernel(PlatformFacts::SWITCH1, DramLayout::Gb4);

        assert_eq!(SvcId::from_imm(0x01), Some(SvcId::SetHeapSize));
        assert_eq!(SvcId::from_imm(0x21), Some(SvcId::SendSyncRequest));
        assert_eq!(SvcId::from_imm(0x29), Some(SvcId::GetInfo));
        assert_eq!(SvcId::from_imm(0xFF), None);

        let unk = k.dispatch_svc(main_t, SvcRequest::Unknown { imm: 0xEE }, None);
        assert_eq!(unk.result, ResultCode::KERNEL_NOT_IMPLEMENTED);
        assert_eq!(k.svc_counts()[0xEE], 1);

        let q = k.dispatch_svc(
            main_t,
            SvcRequest::QueryMemory {
                addr: GuestVAddr::new(HOS_ASLR_START_39),
            },
            None,
        );
        assert_eq!(q.result, ResultCode::SUCCESS);
        match q.payload {
            SvcPayload::QueryMemory { info, .. } => {
                assert_eq!(info.state(), Some(MemoryState::Free));
            }
            other => panic!("unexpected payload: {other:?}"),
        }

        let grow = k.dispatch_svc(
            main_t,
            SvcRequest::SetHeapSize {
                size: ByteLen::new(0x20_0000),
            },
            None,
        );
        assert_eq!(grow.result, ResultCode::SUCCESS);
        assert_eq!(
            grow.effect,
            SvcEffect::HeapGrowthRequired {
                target_size: ByteLen::new(0x20_0000),
                delta_bytes: ByteLen::new(0x20_0000),
            }
        );

        let heap_va = k.page_table().heap_region().start;
        let resv = k
            .page_table_mut()
            .begin_heap_growth(ByteLen::new(0x20_0000), |_| {
                Some(viberden_types::GuestPAddr::new(0x8000_0000))
            })
            .unwrap();
        let receipt = crate::page_table::ZeroedPhysicalReceipt {
            paddr: resv.inner.paddr,
            len: resv.inner.len,
            kind: viberden_memory_model::KernelZeroKind::HeapGrowthZero,
        };
        let (_, batch) = k
            .page_table_mut()
            .commit_heap_growth(resv, receipt)
            .unwrap();
        k.published_page_table_mut().apply_batch(&batch).unwrap();

        let tmem = k.dispatch_svc(
            main_t,
            SvcRequest::CreateTransferMemory {
                addr: heap_va,
                size: ByteLen::new(0x1000),
                permission: MemoryPermission::READ_WRITE,
            },
            None,
        );
        let tmem_h = match tmem.payload {
            SvcPayload::Handle(h) => h.raw(),
            other => panic!("expected handle, got {other:?}"),
        };
        assert_eq!(
            k.dispatch_svc(main_t, SvcRequest::CloseHandle { handle: tmem_h }, None)
                .result,
            ResultCode::SUCCESS
        );
    }

    #[test]
    fn core_svc_dispatch_threads_ports_debug_break_and_exit() {
        let (mut k, main_t) = make_kernel(PlatformFacts::SWITCH1, DramLayout::Gb4);

        let prio = k.dispatch_svc(
            main_t,
            SvcRequest::GetThreadPriority {
                handle: PSEUDO_HANDLE_CURRENT_THREAD,
            },
            None,
        );
        assert_eq!(prio.payload, SvcPayload::U32(44));

        k.set_system_tick(12_345);
        assert_eq!(
            k.dispatch_svc(main_t, SvcRequest::GetSystemTick, None)
                .payload,
            SvcPayload::U64(12_345)
        );
        assert_eq!(
            k.dispatch_svc(
                main_t,
                SvcRequest::GetProcessId {
                    handle: PSEUDO_HANDLE_CURRENT_PROCESS,
                },
                None,
            )
            .payload,
            SvcPayload::U64(42)
        );

        assert_eq!(
            k.dispatch_svc(
                main_t,
                SvcRequest::OutputDebugString {
                    bytes: b"hello hos".to_vec(),
                },
                None,
            )
            .result,
            ResultCode::SUCCESS
        );
        assert_eq!(k.debug_log(), &["hello hos"]);

        let brk = k.dispatch_svc(
            main_t,
            SvcRequest::Break {
                reason: 2,
                address: 0x1000,
                size: 4,
                payload_u32: Some(0x1234),
            },
            None,
        );
        assert_eq!(
            brk.effect,
            SvcEffect::BreakTriggered(BreakEvent {
                reason: 2,
                address: 0x1000,
                size: 4,
                payload_u32: Some(0x1234),
            })
        );
        assert_eq!(k.break_events().len(), 1);

        // NotificationOnlyFlag (bit 31) breaks are non-fatal and must return SvcEffect::None.
        let notif = k.dispatch_svc(
            main_t,
            SvcRequest::Break {
                reason: 0x8000_0007,
                address: 0,
                size: 0,
                payload_u32: None,
            },
            None,
        );
        assert_eq!(notif.result, ResultCode::SUCCESS);
        assert_eq!(notif.effect, SvcEffect::None);
        assert_eq!(k.break_events().len(), 1);

        k.register_named_port("sm:", 4).unwrap();
        let conn = k.dispatch_svc(
            main_t,
            SvcRequest::ConnectToNamedPort {
                name: String::from("sm:"),
            },
            None,
        );
        let sess_handle = match conn.payload {
            SvcPayload::Handle(h) => h.raw(),
            other => panic!("expected handle, got {other:?}"),
        };
        let ipc = k.dispatch_svc(
            main_t,
            SvcRequest::SendSyncRequest {
                session_handle: sess_handle,
            },
            None,
        );
        assert_eq!(ipc.result, ResultCode::SUCCESS);
        let SvcEffect::IpcSendSyncRequest { session } = ipc.effect else {
            panic!("expected IpcSendSyncRequest, got {:?}", ipc.effect);
        };
        assert!(matches!(
            k.objects().get(session),
            Ok(crate::kernel_objects::KObject::ClientSession(s)) if s.port_name == "sm:"
        ));

        assert!(!k.is_process_exited());
        let exit = k.dispatch_svc(main_t, SvcRequest::ExitProcess, None);
        assert_eq!(exit.effect, SvcEffect::ProcessExited);
        assert!(k.is_process_exited());
        assert_eq!(k.svc_counts()[SvcId::ExitProcess.as_u8() as usize], 1);
    }

    #[test]
    fn all_svc_ids_and_info_types_round_trip_and_validate_bounds() {
        let all_svcs = [
            SvcId::SetHeapSize,
            SvcId::SetMemoryPermission,
            SvcId::SetMemoryAttribute,
            SvcId::MapMemory,
            SvcId::UnmapMemory,
            SvcId::QueryMemory,
            SvcId::ExitProcess,
            SvcId::CreateThread,
            SvcId::StartThread,
            SvcId::ExitThread,
            SvcId::SleepThread,
            SvcId::GetThreadPriority,
            SvcId::SetThreadPriority,
            SvcId::GetThreadCoreMask,
            SvcId::SetThreadCoreMask,
            SvcId::GetCurrentProcessorNumber,
            SvcId::SignalEvent,
            SvcId::ClearEvent,
            SvcId::MapSharedMemory,
            SvcId::UnmapSharedMemory,
            SvcId::CreateTransferMemory,
            SvcId::CloseHandle,
            SvcId::ResetSignal,
            SvcId::WaitSynchronization,
            SvcId::CancelSynchronization,
            SvcId::ArbitrateLock,
            SvcId::ArbitrateUnlock,
            SvcId::WaitProcessWideKeyAtomic,
            SvcId::SignalProcessWideKey,
            SvcId::GetSystemTick,
            SvcId::ConnectToNamedPort,
            SvcId::SendSyncRequest,
            SvcId::GetProcessId,
            SvcId::GetThreadId,
            SvcId::Break,
            SvcId::OutputDebugString,
            SvcId::GetInfo,
            SvcId::CreateEvent,
            SvcId::SendSyncRequestWithUserBuffer,
            SvcId::FlushEntireDataCache,
            SvcId::FlushDataCache,
            SvcId::MapPhysicalMemory,
            SvcId::UnmapPhysicalMemory,
            SvcId::GetResourceLimitLimitValue,
            SvcId::GetResourceLimitCurrentValue,
            SvcId::SetThreadActivity,
            SvcId::GetThreadContext3,
            SvcId::WaitForAddress,
            SvcId::SignalToAddress,
            SvcId::SynchronizePreemptionState,
            SvcId::MapTransferMemory,
            SvcId::UnmapTransferMemory,
            SvcId::FlushProcessDataCache,
            SvcId::SetGpuMemoryAttribute,
        ];
        for id in all_svcs {
            assert_eq!(SvcId::from_imm(id.as_u8()), Some(id));
        }

        let (mut k, t) = make_kernel(PlatformFacts::SWITCH1, DramLayout::Gb4);
        let non_entropy_infos = [
            InfoType::CoreMask,
            InfoType::PriorityMask,
            InfoType::AliasRegionAddress,
            InfoType::AliasRegionSize,
            InfoType::HeapRegionAddress,
            InfoType::HeapRegionSize,
            InfoType::TotalMemorySize,
            InfoType::UsedMemorySize,
            InfoType::DebuggerAttached,
            InfoType::AslrRegionAddress,
            InfoType::AslrRegionSize,
            InfoType::StackRegionAddress,
            InfoType::StackRegionSize,
            InfoType::ProgramId,
            InfoType::TotalNonSystemMemorySize,
            InfoType::UsedNonSystemMemorySize,
            InfoType::IsApplication,
            InfoType::FreeThreadCount,
        ];
        for ty in non_entropy_infos {
            assert_eq!(InfoType::from_raw(ty as u32), Some(ty));
            assert_eq!(
                get_info(&mut k, t, ty as u32, PSEUDO_HANDLE_CURRENT_PROCESS, 0).result,
                ResultCode::SUCCESS
            );
        }
        assert_eq!(
            get_info(&mut k, t, InfoType::IsApplication as u32, 0, 0).payload,
            SvcPayload::U64(1)
        );
        assert_eq!(
            get_info(&mut k, t, InfoType::IsApplication as u32, 0x1234, 0).result,
            ResultCode::KERNEL_INVALID_HANDLE
        );
        let expected_ent3 = 0x5649_4245_5244_454Eu64.wrapping_mul(4) ^ 0x0400_A3A0_1EE4_C000;
        assert_eq!(
            get_info(&mut k, t, InfoType::RandomEntropy as u32, 0, 3).payload,
            SvcPayload::U64(expected_ent3)
        );
        assert_eq!(
            get_info(&mut k, t, InfoType::RandomEntropy as u32, 0, 4).result,
            ResultCode::KERNEL_INVALID_COMBINATION
        );
        assert_eq!(
            get_info(&mut k, t, InfoType::RandomEntropy as u32, 1, 0).result,
            ResultCode::KERNEL_INVALID_HANDLE
        );
    }

    #[test]
    fn memory_svcs_cover_heap_limits_reprotect_and_alias() {
        let (mut k, t) = make_kernel(PlatformFacts::SWITCH1, DramLayout::Gb4);
        let heap_base = k.page_table().heap_region().start;
        let limit = k.page_table().application_memory_limit();
        let aligned_limit = ByteLen::new(limit.get() & !(super::HOS_REGION_ALIGNMENT - 1));

        let zero = k.dispatch_svc(
            t,
            SvcRequest::SetHeapSize {
                size: ByteLen::ZERO,
            },
            None,
        );
        assert_eq!(zero.result, ResultCode::SUCCESS);
        assert_eq!(zero.effect, SvcEffect::None);
        assert_eq!(zero.payload, SvcPayload::U64(heap_base.get()));
        assert_eq!(
            k.dispatch_svc(
                t,
                SvcRequest::SetHeapSize {
                    size: aligned_limit,
                },
                None,
            )
            .result,
            ResultCode::SUCCESS
        );
        assert_eq!(
            k.dispatch_svc(
                t,
                SvcRequest::SetHeapSize {
                    size: ByteLen::new(
                        aligned_limit
                            .get()
                            .saturating_add(super::HOS_REGION_ALIGNMENT),
                    ),
                },
                None,
            )
            .result,
            ResultCode::KERNEL_OUT_OF_MEMORY
        );
    }

    #[test]
    fn memory_svcs_cover_reprotect_attribute_and_alias() {
        use crate::memory_types::MemoryAttribute;
        use viberden_types::GuestPAddr;

        let (mut k, t) = make_kernel(PlatformFacts::SWITCH1, DramLayout::Gb4);
        let src_va = GuestVAddr::new(HOS_ASLR_START_39);
        let res = k
            .page_table_mut()
            .reserve_fresh_pages(
                src_va,
                GuestPAddr::new(0x10_0000),
                ByteLen::new(0x1000),
                MemoryState::CodeData,
                MemoryPermission::READ_WRITE,
                viberden_memory_model::KernelZeroKind::FreshAllocationZero,
            )
            .unwrap();
        let batch = k
            .page_table_mut()
            .commit_fresh_pages(
                res,
                crate::page_table::ZeroedPhysicalReceipt {
                    paddr: res.paddr,
                    len: res.len,
                    kind: res.zero_kind,
                },
            )
            .unwrap();
        k.published_page_table_mut().apply_batch(&batch).unwrap();

        let dst_va = k.page_table().stack_region().start;
        assert_eq!(
            k.dispatch_svc(
                t,
                SvcRequest::MapMemory {
                    dst: dst_va,
                    src: src_va,
                    size: ByteLen::new(0x1000),
                },
                None,
            )
            .result,
            ResultCode::SUCCESS
        );
        assert_eq!(
            k.dispatch_svc(
                t,
                SvcRequest::UnmapMemory {
                    dst: dst_va,
                    src: src_va,
                    size: ByteLen::new(0x1000),
                },
                None,
            )
            .result,
            ResultCode::SUCCESS
        );
        assert_eq!(
            k.dispatch_svc(
                t,
                SvcRequest::SetMemoryPermission {
                    addr: src_va,
                    size: ByteLen::new(0x1000),
                    permission: MemoryPermission::READ,
                },
                None,
            )
            .result,
            ResultCode::SUCCESS
        );
        assert_eq!(
            k.dispatch_svc(
                t,
                SvcRequest::SetMemoryAttribute {
                    addr: src_va,
                    size: ByteLen::new(0x1000),
                    mask: MemoryAttribute::UNCACHED,
                    value: MemoryAttribute::UNCACHED,
                },
                None,
            )
            .result,
            ResultCode::SUCCESS
        );
    }

    #[test]
    fn shared_memory_and_bounded_log_svcs_validate_all_edges() {
        use crate::kernel_objects::{KObject, KSharedMemory};
        use viberden_types::GuestPAddr;

        let (mut k, t) = make_kernel(PlatformFacts::SWITCH1, DramLayout::Gb4);
        let shm_obj = k
            .objects_mut()
            .insert(KObject::SharedMemory(KSharedMemory {
                paddr: GuestPAddr::new(0x20_0000),
                size: ByteLen::new(0x1000),
                owner_permission: MemoryPermission::READ_WRITE,
                user_permission: MemoryPermission::READ,
            }))
            .unwrap();
        let shm_h = k.handle_table_mut().insert(shm_obj).unwrap().raw();
        let shm_va = k.page_table().kernel_map_region().start;

        assert_eq!(
            k.dispatch_svc(
                t,
                SvcRequest::MapSharedMemory {
                    handle: shm_h,
                    addr: shm_va,
                    size: ByteLen::new(0x2000),
                    permission: MemoryPermission::READ,
                },
                None,
            )
            .result,
            ResultCode::KERNEL_INVALID_SIZE
        );
        assert_eq!(
            k.dispatch_svc(
                t,
                SvcRequest::MapSharedMemory {
                    handle: shm_h,
                    addr: shm_va,
                    size: ByteLen::new(0x1000),
                    permission: MemoryPermission::NONE,
                },
                None,
            )
            .result,
            ResultCode::KERNEL_INVALID_NEW_MEMORY_PERMISSION
        );
        assert_eq!(
            k.dispatch_svc(
                t,
                SvcRequest::UnmapSharedMemory {
                    handle: shm_h,
                    addr: shm_va,
                    size: ByteLen::new(0x1000),
                },
                None,
            )
            .result,
            ResultCode::KERNEL_INVALID_CURRENT_MEMORY
        );
        assert_eq!(
            k.dispatch_svc(
                t,
                SvcRequest::MapSharedMemory {
                    handle: shm_h,
                    addr: shm_va,
                    size: ByteLen::new(0x1000),
                    permission: MemoryPermission::READ,
                },
                None,
            )
            .result,
            ResultCode::SUCCESS
        );
        assert_eq!(
            k.dispatch_svc(
                t,
                SvcRequest::UnmapSharedMemory {
                    handle: shm_h,
                    addr: shm_va,
                    size: ByteLen::new(0x2000),
                },
                None,
            )
            .result,
            ResultCode::KERNEL_INVALID_SIZE
        );
        assert_eq!(
            k.dispatch_svc(
                t,
                SvcRequest::UnmapSharedMemory {
                    handle: shm_h,
                    addr: shm_va,
                    size: ByteLen::new(0x1000),
                },
                None,
            )
            .result,
            ResultCode::SUCCESS
        );
    }

    #[test]
    fn closed_session_and_bounded_break_debug_caps_are_enforced() {
        use crate::kernel_objects::KObject;

        let (mut k, t) = make_kernel(PlatformFacts::SWITCH1, DramLayout::Gb4);
        k.register_named_port("closed:", 1).unwrap();
        let conn = k.dispatch_svc(
            t,
            SvcRequest::ConnectToNamedPort {
                name: String::from("closed:"),
            },
            None,
        );
        let sess_raw = match conn.payload {
            SvcPayload::Handle(h) => h.raw(),
            other => panic!("expected handle, got {other:?}"),
        };
        let sess_obj = k.handle_table().resolve_without_pseudo(sess_raw).unwrap();
        if let Ok(KObject::ClientSession(s)) = k.objects_mut().get_mut(sess_obj) {
            s.closed = true;
        }
        assert_eq!(
            k.dispatch_svc(
                t,
                SvcRequest::SendSyncRequest {
                    session_handle: sess_raw
                },
                None
            )
            .result,
            ResultCode::KERNEL_SESSION_CLOSED
        );
        for _ in 0..=super::MAX_BREAK_EVENTS {
            let _ = k.dispatch_svc(
                t,
                SvcRequest::Break {
                    reason: 1,
                    address: 0,
                    size: 0,
                    payload_u32: None,
                },
                None,
            );
        }
        assert_eq!(k.break_events().len(), super::MAX_BREAK_EVENTS);
        for _ in 0..=super::MAX_DEBUG_LOG_ENTRIES {
            let _ = k.dispatch_svc(
                t,
                SvcRequest::OutputDebugString {
                    bytes: b"x".to_vec(),
                },
                None,
            );
        }
        assert_eq!(k.debug_log().len(), super::MAX_DEBUG_LOG_ENTRIES);
    }

    #[test]
    fn thread_svcs_dispatch_cleanly() {
        let (mut k, main_t) = make_kernel(PlatformFacts::SWITCH1, DramLayout::Gb4);
        k.max_threads = 2;

        let t_params = ThreadCreateParams {
            entry: GuestVAddr::new(HOS_ASLR_START_39),
            arg: 0,
            stack_top: GuestVAddr::new(0x1_0000_0000),
            tls_addr: GuestVAddr::new(0x1_0002_0000),
            priority: 40,
            ideal_core: 1,
            affinity_mask: 0b1111,
        };
        let t2_h = match k
            .dispatch_svc(main_t, SvcRequest::CreateThread(t_params), None)
            .payload
        {
            SvcPayload::Handle(h) => h.raw(),
            other => panic!("expected thread handle, got {other:?}"),
        };
        assert_eq!(
            k.dispatch_svc(main_t, SvcRequest::CreateThread(t_params), None)
                .result,
            ResultCode::KERNEL_LIMIT_REACHED
        );
        assert_eq!(
            k.dispatch_svc(main_t, SvcRequest::StartThread { handle: t2_h }, None)
                .result,
            ResultCode::SUCCESS
        );
        assert_eq!(
            k.dispatch_svc(
                main_t,
                SvcRequest::SetThreadPriority {
                    handle: t2_h,
                    priority: 30
                },
                None,
            )
            .result,
            ResultCode::SUCCESS
        );
        assert_eq!(
            k.dispatch_svc(main_t, SvcRequest::GetThreadCoreMask { handle: t2_h }, None)
                .payload,
            SvcPayload::CoreMask {
                ideal_core: 1,
                affinity_mask: 0b1111
            }
        );
        assert_eq!(
            k.dispatch_svc(
                main_t,
                SvcRequest::SetThreadCoreMask {
                    handle: t2_h,
                    ideal_core: 2,
                    affinity_mask: 0b1111
                },
                None,
            )
            .result,
            ResultCode::SUCCESS
        );
        assert_eq!(
            k.dispatch_svc(main_t, SvcRequest::GetCurrentProcessorNumber, None)
                .payload,
            SvcPayload::U32(0)
        );
        assert_eq!(
            k.dispatch_svc(main_t, SvcRequest::GetThreadId { handle: t2_h }, None)
                .payload,
            SvcPayload::U64(2)
        );
        assert_eq!(
            k.dispatch_svc(main_t, SvcRequest::SleepThread { timeout_ns: 0 }, None)
                .result,
            ResultCode::SUCCESS
        );
        assert_eq!(
            k.dispatch_svc(main_t, SvcRequest::ExitThread, None).result,
            ResultCode::SUCCESS
        );
    }

    /// The scheduler gives a core to a more important thread while the host core that runs the old
    /// one has not noticed yet; what the old thread asks in between must not change its core.
    #[test]
    fn a_thread_that_has_just_lost_its_core_still_knows_its_number() {
        let (mut k, main_t) = make_kernel(PlatformFacts::SWITCH1, DramLayout::Gb4);
        let start = |k: &mut KernelState, priority: u8, tls_addr: u64| {
            let params = ThreadCreateParams {
                entry: GuestVAddr::new(HOS_ASLR_START_39),
                arg: 0,
                stack_top: GuestVAddr::new(0x1_0001_0000),
                tls_addr: GuestVAddr::new(tls_addr),
                priority,
                ideal_core: 2,
                affinity_mask: 0b0100,
            };
            let created = k.dispatch_svc(main_t, SvcRequest::CreateThread(params), None);
            let SvcPayload::Handle(handle) = created.payload else {
                panic!("expected thread handle, got {:?}", created.payload);
            };
            let handle = handle.raw();
            let object = k.resolve_thread_handle(main_t, handle).unwrap();
            let started = k.dispatch_svc(main_t, SvcRequest::StartThread { handle }, None);
            assert_eq!(started.result, ResultCode::SUCCESS);
            object
        };
        let old = start(&mut k, 56, 0x1_0002_0000);
        assert_eq!(k.scheduler().running_thread(2), Some(old));
        let new = start(&mut k, 44, 0x1_0002_0200);
        assert_eq!(k.scheduler().running_thread(2), Some(new));
        for thread in [old, new] {
            assert_eq!(
                k.dispatch_svc(thread, SvcRequest::GetCurrentProcessorNumber, None)
                    .payload,
                SvcPayload::U32(2)
            );
        }
    }

    #[test]
    fn sync_svcs_dispatch_cleanly() {
        use crate::kernel_objects::{KEvent, KObject};

        let (mut k, main_t) = make_kernel(PlatformFacts::SWITCH1, DramLayout::Gb4);
        let t2_h = match k
            .dispatch_svc(
                main_t,
                SvcRequest::CreateThread(ThreadCreateParams {
                    entry: GuestVAddr::new(HOS_ASLR_START_39),
                    arg: 0,
                    stack_top: GuestVAddr::new(0x1_0000_0000),
                    tls_addr: GuestVAddr::new(0x1_0002_0000),
                    priority: 40,
                    ideal_core: 1,
                    affinity_mask: 0b1111,
                }),
                None,
            )
            .payload
        {
            SvcPayload::Handle(h) => h.raw(),
            other => panic!("expected thread handle, got {other:?}"),
        };

        let ev_obj = k
            .objects_mut()
            .insert(KObject::Event(KEvent::new(false)))
            .unwrap();
        let ev_h = k.handle_table_mut().insert(ev_obj).unwrap().raw();
        assert_eq!(
            k.dispatch_svc(main_t, SvcRequest::SignalEvent { handle: ev_h }, None)
                .result,
            ResultCode::SUCCESS
        );
        assert_eq!(
            k.dispatch_svc(
                main_t,
                SvcRequest::WaitSynchronization {
                    handles: vec![ev_h],
                    timeout_ns: 0
                },
                None,
            )
            .payload,
            SvcPayload::U32(0)
        );
        assert_eq!(
            k.dispatch_svc(main_t, SvcRequest::ResetSignal { handle: ev_h }, None)
                .result,
            ResultCode::SUCCESS
        );
        assert_eq!(
            k.dispatch_svc(main_t, SvcRequest::ClearEvent { handle: ev_h }, None)
                .result,
            ResultCode::SUCCESS
        );
        assert_eq!(
            k.dispatch_svc(
                main_t,
                SvcRequest::CancelSynchronization { handle: t2_h },
                None
            )
            .result,
            ResultCode::SUCCESS
        );
    }

    #[test]
    fn user_mutex_svcs_dispatch_cleanly() {
        use crate::user_mutex::UserWordMemory;

        struct SingleWordMem(u32);
        impl UserWordMemory for SingleWordMem {
            fn load_u32(&mut self, _: GuestVAddr) -> Result<u32, ResultCode> {
                Ok(self.0)
            }
            fn compare_exchange_u32(
                &mut self,
                _: GuestVAddr,
                expected: u32,
                desired: u32,
            ) -> Result<Result<u32, u32>, ResultCode> {
                if self.0 == expected {
                    self.0 = desired;
                    Ok(Ok(expected))
                } else {
                    Ok(Err(self.0))
                }
            }
        }

        let (mut k, main_t) = make_kernel(PlatformFacts::SWITCH1, DramLayout::Gb4);
        let mut mem = SingleWordMem(1);
        let m_va = GuestVAddr::new(0x4000_0000);
        let c_va = GuestVAddr::new(0x4000_0004);
        assert_eq!(
            k.dispatch_svc(
                main_t,
                SvcRequest::ArbitrateLock {
                    holding_handle: 2,
                    mutex_addr: m_va,
                    requesting_handle: 1,
                },
                Some(&mut mem),
            )
            .result,
            ResultCode::SUCCESS
        );
        assert_eq!(
            k.dispatch_svc(
                main_t,
                SvcRequest::ArbitrateUnlock { mutex_addr: m_va },
                Some(&mut mem)
            )
            .result,
            ResultCode::SUCCESS
        );
        assert_eq!(
            k.dispatch_svc(
                main_t,
                SvcRequest::WaitProcessWideKeyAtomic {
                    mutex_addr: m_va,
                    condvar_addr: c_va,
                    thread_handle: 1,
                    timeout_ns: -1,
                },
                Some(&mut mem),
            )
            .result,
            ResultCode::SUCCESS
        );
        assert_eq!(
            k.dispatch_svc(
                main_t,
                SvcRequest::SignalProcessWideKey {
                    condvar_addr: c_va,
                    count: 1
                },
                Some(&mut mem),
            )
            .result,
            ResultCode::SUCCESS
        );
        assert_eq!(
            k.dispatch_svc(main_t, SvcRequest::ExitThread, None).result,
            ResultCode::SUCCESS
        );
    }

    #[test]
    fn shared_memory_unmap_frees_mapping_and_allows_remap() {
        use crate::kernel_objects::{KObject, KSharedMemory};
        use crate::memory_types::MemoryState;
        use viberden_types::GuestPAddr;

        let (mut k, t) = make_kernel(PlatformFacts::SWITCH1, DramLayout::Gb4);
        let page = ByteLen::new(0x1000);
        let insert_shm = |k: &mut KernelState, paddr: u64| {
            let obj = k
                .objects_mut()
                .insert(KObject::SharedMemory(KSharedMemory {
                    paddr: GuestPAddr::new(paddr),
                    size: page,
                    owner_permission: MemoryPermission::READ_WRITE,
                    user_permission: MemoryPermission::READ,
                }))
                .unwrap();
            k.handle_table_mut().insert(obj).unwrap().raw()
        };
        let shm_h = insert_shm(&mut k, 0x20_0000);
        let other_shm_h = insert_shm(&mut k, 0x30_0000);
        let shm_va = k.page_table().kernel_map_region().start;

        let map_req = |handle, permission| SvcRequest::MapSharedMemory {
            handle,
            addr: shm_va,
            size: page,
            permission,
        };
        let unmap_req = |handle| SvcRequest::UnmapSharedMemory {
            handle,
            addr: shm_va,
            size: page,
        };

        assert_eq!(
            k.dispatch_svc(t, map_req(shm_h, MemoryPermission::READ), None)
                .result,
            ResultCode::SUCCESS
        );
        assert!(
            k.published_page_table()
                .translate_range(shm_va, page, &mut Vec::new())
                .is_ok()
        );

        // Unmapping with a different SharedMemory (mismatched paddr) fails without mutating.
        assert_eq!(
            k.dispatch_svc(t, unmap_req(other_shm_h), None).result,
            ResultCode::KERNEL_INVALID_CURRENT_MEMORY
        );
        assert_eq!(
            k.page_table().query_memory(shm_va).0.state(),
            Some(MemoryState::Shared)
        );

        // Unmap transitions back to Free in both KPageTable and PublishedPageTable.
        assert_eq!(
            k.dispatch_svc(t, unmap_req(shm_h), None).result,
            ResultCode::SUCCESS
        );
        let q = k.dispatch_svc(t, SvcRequest::QueryMemory { addr: shm_va }, None);
        assert_eq!(q.result, ResultCode::SUCCESS);
        assert!(matches!(
            q.payload,
            SvcPayload::QueryMemory { info, .. } if info.state() == Some(MemoryState::Free)
        ));
        assert!(
            k.published_page_table()
                .translate_range(shm_va, page, &mut Vec::new())
                .is_err()
        );

        // Second unmap fails; re-mapping the same VA succeeds.
        assert_eq!(
            k.dispatch_svc(t, unmap_req(shm_h), None).result,
            ResultCode::KERNEL_INVALID_CURRENT_MEMORY
        );
        assert_eq!(
            k.dispatch_svc(t, map_req(shm_h, MemoryPermission::READ_WRITE), None)
                .result,
            ResultCode::SUCCESS
        );
        assert_eq!(
            k.page_table().query_memory(shm_va).0.state(),
            Some(MemoryState::Shared)
        );
    }

    #[test]
    fn set_heap_size_growth_validates_alignment_and_heap_region_bounds() {
        let (mut k, t) = make_kernel(PlatformFacts::SWITCH1, DramLayout::Gb4);

        // Unaligned growth size fails with KERNEL_INVALID_SIZE.
        let unaligned = k.dispatch_svc(
            t,
            SvcRequest::SetHeapSize {
                size: ByteLen::new(0x1000),
            },
            None,
        );
        assert_eq!(unaligned.result, ResultCode::KERNEL_INVALID_SIZE);
        assert_eq!(unaligned.effect, SvcEffect::None);

        // Growth beyond heap_region().size (and application_memory_limit) fails with OOM.
        let over_limit = k.dispatch_svc(
            t,
            SvcRequest::SetHeapSize {
                size: ByteLen::new(
                    k.page_table()
                        .heap_region()
                        .size
                        .get()
                        .saturating_add(super::HOS_REGION_ALIGNMENT),
                ),
            },
            None,
        );
        assert_eq!(over_limit.result, ResultCode::KERNEL_OUT_OF_MEMORY);
        assert_eq!(over_limit.effect, SvcEffect::None);

        // Exact boundary size == effective_limit succeeds with HeapGrowthRequired on a 2 MiB-aligned pool.
        let (mut k2, t2) = make_kernel(PlatformFacts::SWITCH1, DramLayout::Gb6);
        let effective_limit = k2
            .page_table()
            .heap_region()
            .size
            .min(k2.page_table().application_memory_limit());
        assert!(
            effective_limit
                .get()
                .is_multiple_of(super::HOS_REGION_ALIGNMENT)
        );
        let exact = k2.dispatch_svc(
            t2,
            SvcRequest::SetHeapSize {
                size: effective_limit,
            },
            None,
        );
        assert_eq!(exact.result, ResultCode::SUCCESS);
        assert_eq!(
            exact.effect,
            SvcEffect::HeapGrowthRequired {
                target_size: effective_limit,
                delta_bytes: effective_limit,
            }
        );

        // Aligned valid growth returns HeapGrowthRequired.
        let valid = k.dispatch_svc(
            t,
            SvcRequest::SetHeapSize {
                size: ByteLen::new(super::HOS_REGION_ALIGNMENT),
            },
            None,
        );
        assert_eq!(valid.result, ResultCode::SUCCESS);
        assert_eq!(
            valid.effect,
            SvcEffect::HeapGrowthRequired {
                target_size: ByteLen::new(super::HOS_REGION_ALIGNMENT),
                delta_bytes: ByteLen::new(super::HOS_REGION_ALIGNMENT),
            }
        );
    }

    #[test]
    fn connect_to_named_port_rolls_back_active_sessions_on_insert_failure() {
        use crate::kernel_objects::{KEvent, KObject};
        use crate::page_table::DEFAULT_MAX_VM_REGIONS;

        let base_pt = PageTableConfig {
            address_space_kind: AddressSpaceKind::Bit64,
            platform: PlatformFacts::SWITCH1,
            dram_layout: DramLayout::Gb4,
            code_range: RegionBounds::new(
                GuestVAddr::new(HOS_ASLR_START_39),
                ByteLen::new(0x20_0000),
            ),
            max_regions: DEFAULT_MAX_VM_REGIONS,
            application_memory_cap: None,
        };
        let main_params = ThreadCreateParams {
            entry: GuestVAddr::new(HOS_ASLR_START_39),
            arg: 0,
            stack_top: GuestVAddr::new(0x1_0000_0000),
            tls_addr: GuestVAddr::new(0x1_0001_0000),
            priority: 44,
            ideal_core: 0,
            affinity_mask: 0,
        };

        // 1. Object arena exhaustion rolls back port.active_sessions.
        let cfg = KernelConfig {
            page_table: base_pt,
            handle_table_size: 16,
            max_kernel_objects: 3, // main_t + port + 1 filler -> session insert fails
            max_threads: 4,
            program_id: TitleId::new(0x0100_0000_0000_0001),
            process_id: 1,
        };
        let mut k = KernelState::new(cfg, MappingEpochClock::new()).unwrap();
        let main_t = k
            .scheduler
            .create_thread(&mut k.objects, main_params)
            .unwrap();
        k.scheduler.start_thread(&mut k.objects, main_t).unwrap();
        k.register_named_port("lim:", 1).unwrap();
        let filler = k
            .objects_mut()
            .insert(KObject::Event(KEvent::new(false)))
            .unwrap();
        assert_eq!(
            k.dispatch_svc(
                main_t,
                SvcRequest::ConnectToNamedPort {
                    name: String::from("lim:"),
                },
                None,
            )
            .result,
            ResultCode::KERNEL_OUT_OF_RESOURCE
        );
        // Free filler: if active_sessions was rolled back (0 < max_sessions=1), connect succeeds.
        let _ = k.objects_mut().remove(filler);
        assert_eq!(
            k.dispatch_svc(
                main_t,
                SvcRequest::ConnectToNamedPort {
                    name: String::from("lim:"),
                },
                None,
            )
            .result,
            ResultCode::SUCCESS
        );

        // 2. Handle table exhaustion rolls back port.active_sessions.
        let cfg2 = KernelConfig {
            handle_table_size: 1,
            max_kernel_objects: 16,
            ..cfg
        };
        let mut k2 = KernelState::new(cfg2, MappingEpochClock::new()).unwrap();
        let main_t2 = k2
            .scheduler
            .create_thread(&mut k2.objects, main_params)
            .unwrap();
        k2.scheduler.start_thread(&mut k2.objects, main_t2).unwrap();
        // Occupy the single handle table slot so ConnectToNamedPort fails on handle_table.insert.
        let _occupied = k2.handle_table_mut().insert(main_t2).unwrap();
        k2.register_named_port("hlim:", 1).unwrap();
        assert_eq!(
            k2.dispatch_svc(
                main_t2,
                SvcRequest::ConnectToNamedPort {
                    name: String::from("hlim:"),
                },
                None,
            )
            .result,
            ResultCode::KERNEL_OUT_OF_HANDLES
        );
        // Verify port.active_sessions is 0 after rollback.
        let port_h = *k2.named_ports.get("hlim:").unwrap();
        match k2.objects().get(port_h) {
            Ok(KObject::ClientPort(port)) => assert_eq!(port.active_sessions, 0),
            other => panic!("expected ClientPort, got {other:?}"),
        }
    }

    #[test]
    fn close_handle_reclaims_sessions_and_bounded_object_store() {
        let base_pt = PageTableConfig {
            address_space_kind: AddressSpaceKind::Bit64,
            platform: PlatformFacts::SWITCH1,
            dram_layout: DramLayout::Gb4,
            code_range: RegionBounds::new(
                GuestVAddr::new(HOS_ASLR_START_39),
                ByteLen::new(0x20_0000),
            ),
            max_regions: DEFAULT_MAX_VM_REGIONS,
            application_memory_cap: None,
        };
        let max_objects = 8u32;
        let cfg = KernelConfig {
            page_table: base_pt,
            handle_table_size: 16,
            max_kernel_objects: max_objects,
            max_threads: 4,
            program_id: TitleId::new(0x0100_0000_0000_0002),
            process_id: 2,
        };
        let mut k = KernelState::new(cfg, MappingEpochClock::new()).unwrap();
        let main_t = k
            .scheduler
            .create_thread(
                &mut k.objects,
                ThreadCreateParams {
                    entry: GuestVAddr::new(HOS_ASLR_START_39),
                    arg: 0,
                    stack_top: GuestVAddr::new(0x1_0000_0000),
                    tls_addr: GuestVAddr::new(0x1_0001_0000),
                    priority: 44,
                    ideal_core: 0,
                    affinity_mask: 0,
                },
            )
            .unwrap();
        k.scheduler.start_thread(&mut k.objects, main_t).unwrap();
        k.register_named_port("sm:", 1).unwrap();

        // sm: with max_sessions = 1: Connect -> CloseHandle -> reconnect for max_objects + 16
        // iterations proves both active_sessions decrement and SlotMap slot reclamation.
        for _ in 0..(max_objects + 16) {
            let conn = k.dispatch_svc(
                main_t,
                SvcRequest::ConnectToNamedPort {
                    name: String::from("sm:"),
                },
                None,
            );
            assert_eq!(conn.result, ResultCode::SUCCESS);
            let h = match conn.payload {
                SvcPayload::Handle(gh) => gh.raw(),
                other => panic!("expected handle, got {other:?}"),
            };
            assert_eq!(
                k.dispatch_svc(
                    main_t,
                    SvcRequest::ConnectToNamedPort {
                        name: String::from("sm:"),
                    },
                    None,
                )
                .result,
                ResultCode::KERNEL_OUT_OF_SESSIONS
            );
            assert_eq!(
                k.dispatch_svc(main_t, SvcRequest::CloseHandle { handle: h }, None)
                    .result,
                ResultCode::SUCCESS
            );
            assert_eq!(
                k.dispatch_svc(main_t, SvcRequest::CloseHandle { handle: h }, None)
                    .result,
                ResultCode::KERNEL_INVALID_HANDLE
            );
        }
    }

    #[test]
    fn close_handle_respects_duplicate_refcounts_and_rejects_invalid_handles() {
        let (mut k, main_t) = make_kernel(PlatformFacts::SWITCH1, DramLayout::Gb4);
        k.register_named_port("sm:", 1).unwrap();

        let conn = k.dispatch_svc(
            main_t,
            SvcRequest::ConnectToNamedPort {
                name: String::from("sm:"),
            },
            None,
        );
        let h1 = match conn.payload {
            SvcPayload::Handle(gh) => gh.raw(),
            other => panic!("expected handle, got {other:?}"),
        };
        let h2 = k.duplicate_handle(h1).unwrap();

        // Closing invalid / pseudo handles fails without disturbing live h1/h2.
        assert_eq!(
            k.dispatch_svc(main_t, SvcRequest::CloseHandle { handle: 0 }, None)
                .result,
            ResultCode::KERNEL_INVALID_HANDLE
        );
        assert_eq!(
            k.dispatch_svc(
                main_t,
                SvcRequest::CloseHandle {
                    handle: PSEUDO_HANDLE_CURRENT_THREAD
                },
                None,
            )
            .result,
            ResultCode::KERNEL_INVALID_HANDLE
        );

        // Close 1st handle: 2nd stays live and port still has active_sessions == 1.
        assert_eq!(
            k.dispatch_svc(main_t, SvcRequest::CloseHandle { handle: h1 }, None)
                .result,
            ResultCode::SUCCESS
        );
        assert_eq!(
            k.dispatch_svc(
                main_t,
                SvcRequest::SendSyncRequest { session_handle: h2 },
                None,
            )
            .result,
            ResultCode::SUCCESS
        );
        assert_eq!(
            k.dispatch_svc(
                main_t,
                SvcRequest::ConnectToNamedPort {
                    name: String::from("sm:"),
                },
                None,
            )
            .result,
            ResultCode::KERNEL_OUT_OF_SESSIONS
        );

        // Close 2nd handle: session is reclaimed and reconnect succeeds.
        assert_eq!(
            k.dispatch_svc(main_t, SvcRequest::CloseHandle { handle: h2 }, None)
                .result,
            ResultCode::SUCCESS
        );
        assert_eq!(
            k.dispatch_svc(
                main_t,
                SvcRequest::ConnectToNamedPort {
                    name: String::from("sm:"),
                },
                None,
            )
            .result,
            ResultCode::SUCCESS
        );
    }

    #[test]
    fn close_handle_on_thread_reclaims_created_but_keeps_running_alive() {
        let (mut k, main_t) = make_kernel(PlatformFacts::SWITCH1, DramLayout::Gb4);
        let params = ThreadCreateParams {
            entry: GuestVAddr::new(HOS_ASLR_START_39),
            arg: 0,
            stack_top: GuestVAddr::new(0x1_0000_0000),
            tls_addr: GuestVAddr::new(0x1_0002_0000),
            priority: 40,
            ideal_core: 1,
            affinity_mask: 0b1111,
        };

        // Created (not started) thread is reclaimed on CloseHandle.
        let created_h = match k
            .dispatch_svc(main_t, SvcRequest::CreateThread(params), None)
            .payload
        {
            SvcPayload::Handle(gh) => gh.raw(),
            other => panic!("expected handle, got {other:?}"),
        };
        let created_obj = k.handle_table().resolve_without_pseudo(created_h).unwrap();
        assert_eq!(
            k.dispatch_svc(main_t, SvcRequest::CloseHandle { handle: created_h }, None)
                .result,
            ResultCode::SUCCESS
        );
        assert!(k.objects().get(created_obj).is_err());

        // Running thread stays in objects when its guest handle is closed.
        let running_h = match k
            .dispatch_svc(main_t, SvcRequest::CreateThread(params), None)
            .payload
        {
            SvcPayload::Handle(gh) => gh.raw(),
            other => panic!("expected handle, got {other:?}"),
        };
        let running_obj = k.handle_table().resolve_without_pseudo(running_h).unwrap();
        assert_eq!(
            k.dispatch_svc(main_t, SvcRequest::StartThread { handle: running_h }, None)
                .result,
            ResultCode::SUCCESS
        );
        assert_eq!(
            k.dispatch_svc(main_t, SvcRequest::CloseHandle { handle: running_h }, None)
                .result,
            ResultCode::SUCCESS
        );
        assert!(k.objects().get(running_obj).is_ok());
    }

    #[test]
    fn wait_synchronization_caps_handles_at_max_wait_handles() {
        use crate::kernel_objects::{KEvent, KObject};

        let (mut k, main_t) = make_kernel(PlatformFacts::SWITCH1, DramLayout::Gb4);
        let ev_obj = k
            .objects_mut()
            .insert(KObject::Event(KEvent::new(true)))
            .unwrap();
        let ev_h = k.handle_table_mut().insert(ev_obj).unwrap().raw();

        // Exact boundary (0x40 handles) succeeds.
        let ok_resp = k.dispatch_svc(
            main_t,
            SvcRequest::WaitSynchronization {
                handles: vec![ev_h; super::MAX_WAIT_HANDLES],
                timeout_ns: 0,
            },
            None,
        );
        assert_eq!(ok_resp.result, ResultCode::SUCCESS);
        assert_eq!(ok_resp.payload, SvcPayload::U32(0));

        // Over limit (0x41 handles) fails closed with KERNEL_OUT_OF_RANGE.
        let over_resp = k.dispatch_svc(
            main_t,
            SvcRequest::WaitSynchronization {
                handles: vec![ev_h; super::MAX_WAIT_HANDLES + 1],
                timeout_ns: 0,
            },
            None,
        );
        assert_eq!(over_resp.result, ResultCode::KERNEL_OUT_OF_RANGE);
    }

    fn make_tight_thread_kernel() -> (KernelState, viberden_types::KernelObjectHandle) {
        let cfg = KernelConfig {
            page_table: PageTableConfig {
                address_space_kind: AddressSpaceKind::Bit64,
                platform: PlatformFacts::SWITCH1,
                dram_layout: DramLayout::Gb4,
                code_range: RegionBounds::new(
                    GuestVAddr::new(HOS_ASLR_START_39),
                    ByteLen::new(0x40_0000),
                ),
                max_regions: DEFAULT_MAX_VM_REGIONS,
                application_memory_cap: None,
            },
            handle_table_size: 256,
            max_kernel_objects: 4,
            max_threads: 2,
            program_id: TitleId::new(0x0400_A3A0_1EE4_C000),
            process_id: 42,
        };
        let mut kernel = KernelState::new(cfg, MappingEpochClock::new()).unwrap();
        let caller = kernel
            .scheduler
            .create_thread(
                &mut kernel.objects,
                ThreadCreateParams {
                    entry: GuestVAddr::new(HOS_ASLR_START_39),
                    arg: 0,
                    stack_top: GuestVAddr::new(0x1_0000_0000),
                    tls_addr: GuestVAddr::new(0x1_0001_0000),
                    priority: 44,
                    ideal_core: 0,
                    affinity_mask: 0,
                },
            )
            .unwrap();
        kernel
            .scheduler
            .start_thread(&mut kernel.objects, caller)
            .unwrap();
        (kernel, caller)
    }

    fn child_thread_params() -> ThreadCreateParams {
        ThreadCreateParams {
            entry: GuestVAddr::new(HOS_ASLR_START_39),
            arg: 0,
            stack_top: GuestVAddr::new(0x1_0000_0000),
            tls_addr: GuestVAddr::new(0x1_0002_0000),
            priority: 40,
            ideal_core: 1,
            affinity_mask: 0b1111,
        }
    }

    fn free_thread_count(k: &mut KernelState, caller: viberden_types::KernelObjectHandle) -> u64 {
        match get_info(
            k,
            caller,
            InfoType::FreeThreadCount as u32,
            PSEUDO_HANDLE_CURRENT_PROCESS,
            0,
        )
        .payload
        {
            SvcPayload::U64(v) => v,
            other => panic!("expected U64 FreeThreadCount, got {other:?}"),
        }
    }

    fn create_child_handle(
        k: &mut KernelState,
        caller: viberden_types::KernelObjectHandle,
        params: ThreadCreateParams,
    ) -> u32 {
        let resp = k.dispatch_svc(caller, SvcRequest::CreateThread(params), None);
        assert_eq!(resp.result, ResultCode::SUCCESS);
        match resp.payload {
            SvcPayload::Handle(gh) => gh.raw(),
            other => panic!("expected handle, got {other:?}"),
        }
    }

    #[test]
    fn thread_create_then_close_without_start_reclaims_quota_and_slots() {
        let (mut k, caller) = make_tight_thread_kernel();
        let params = child_thread_params();

        for _ in 0..6 {
            let h = create_child_handle(&mut k, caller, params);
            let obj_h = k.handle_table().resolve_without_pseudo(h).unwrap();
            assert_eq!(free_thread_count(&mut k, caller), 1);

            assert_eq!(
                k.dispatch_svc(caller, SvcRequest::CloseHandle { handle: h }, None)
                    .result,
                ResultCode::SUCCESS
            );
            assert!(k.objects().get(obj_h).is_err());
            assert_eq!(free_thread_count(&mut k, caller), 2);
        }
    }

    #[test]
    fn thread_start_close_then_exit_reclaims_quota_and_slots() {
        let (mut k, caller) = make_tight_thread_kernel();
        let params = child_thread_params();

        for _ in 0..6 {
            let h = create_child_handle(&mut k, caller, params);
            let child_obj = k.handle_table().resolve_without_pseudo(h).unwrap();

            assert_eq!(
                k.dispatch_svc(caller, SvcRequest::StartThread { handle: h }, None)
                    .result,
                ResultCode::SUCCESS
            );
            assert_eq!(
                k.dispatch_svc(caller, SvcRequest::CloseHandle { handle: h }, None)
                    .result,
                ResultCode::SUCCESS
            );
            // Running thread remains allocated until it exits.
            assert!(k.objects().get(child_obj).is_ok());

            assert_eq!(
                k.dispatch_svc(child_obj, SvcRequest::ExitThread, None)
                    .result,
                ResultCode::SUCCESS
            );
            assert!(k.objects().get(child_obj).is_err());
            assert_eq!(k.objects().len(), 1);
            assert_eq!(free_thread_count(&mut k, caller), 2);
        }
    }

    #[test]
    fn thread_duplicate_handles_wait_sync_exit_and_double_exit_semantics() {
        let (mut k, parent) = make_tight_thread_kernel();
        let params = child_thread_params();

        let h1 = create_child_handle(&mut k, parent, params);
        let child_obj = k.handle_table().resolve_without_pseudo(h1).unwrap();
        let h2 = k.duplicate_handle(h1).unwrap();

        assert_eq!(
            k.dispatch_svc(parent, SvcRequest::StartThread { handle: h1 }, None)
                .result,
            ResultCode::SUCCESS
        );
        assert_eq!(
            k.dispatch_svc(parent, SvcRequest::CloseHandle { handle: h1 }, None)
                .result,
            ResultCode::SUCCESS
        );

        // Parent waits on the remaining duplicate handle h2.
        let wait_resp = k.dispatch_svc(
            parent,
            SvcRequest::WaitSynchronization {
                handles: vec![h2],
                timeout_ns: -1,
            },
            None,
        );
        assert_eq!(wait_resp.result, ResultCode::SUCCESS);
        assert_eq!(wait_resp.payload, SvcPayload::None);
        assert_eq!(
            k.objects().get(parent).unwrap().as_thread().unwrap().state,
            ThreadState::WaitingSync
        );

        // Child exits: wakes parent with SUCCESS, compensates quota once, keeps slot for h2.
        assert_eq!(
            k.dispatch_svc(child_obj, SvcRequest::ExitThread, None)
                .result,
            ResultCode::SUCCESS
        );
        let parent_t = k.objects().get(parent).unwrap().as_thread().unwrap();
        assert_ne!(parent_t.state, ThreadState::WaitingSync);
        assert_eq!(parent_t.wait_result, ResultCode::SUCCESS);
        assert_eq!(parent_t.wait_index, Some(0));
        assert!(k.objects().get(child_obj).is_ok());
        assert_eq!(free_thread_count(&mut k, parent), 2);

        // Allocate a bystander thread so active_thread_count == 1 (FreeThreadCount == 1),
        // ensuring double-decrement bugs cannot be masked by saturating_sub at 0.
        let bystander_h = create_child_handle(&mut k, parent, params);
        assert_eq!(free_thread_count(&mut k, parent), 1);

        // Second ExitThread on already-terminated child fails closed without touching quota.
        assert_eq!(
            k.dispatch_svc(child_obj, SvcRequest::ExitThread, None)
                .result,
            ResultCode::KERNEL_INVALID_STATE
        );
        assert_eq!(free_thread_count(&mut k, parent), 1);

        // Closing the final handle h2 on the terminated child reclaims the slot without
        // decrementing active_thread_count again.
        assert_eq!(
            k.dispatch_svc(parent, SvcRequest::CloseHandle { handle: h2 }, None)
                .result,
            ResultCode::SUCCESS
        );
        assert!(k.objects().get(child_obj).is_err());
        assert_eq!(free_thread_count(&mut k, parent), 1);

        // Cleanup bystander.
        assert_eq!(
            k.dispatch_svc(
                parent,
                SvcRequest::CloseHandle {
                    handle: bystander_h
                },
                None
            )
            .result,
            ResultCode::SUCCESS
        );
        assert_eq!(free_thread_count(&mut k, parent), 2);
    }

    #[test]
    fn memory_svcs_perm_attr_alias_and_shrink_populate_mapping_batch() {
        use crate::memory_types::MemoryAttribute;
        use crate::page_table::{HOS_REGION_ALIGNMENT, ZeroedPhysicalReceipt};
        use viberden_memory_model::KernelZeroKind;
        use viberden_types::GuestPAddr;

        let (mut k, main_t) = make_kernel(PlatformFacts::SWITCH1, DramLayout::Gb4);

        let grow_target = ByteLen::new(HOS_REGION_ALIGNMENT * 2);
        let resv = k
            .page_table_mut()
            .begin_heap_growth(grow_target, |_| Some(GuestPAddr::new(0x1_0000_0000)))
            .unwrap();
        let receipt = ZeroedPhysicalReceipt {
            paddr: resv.inner.paddr,
            len: resv.inner.len,
            kind: KernelZeroKind::HeapGrowthZero,
        };
        let (_, grow_batch) = k
            .page_table_mut()
            .commit_heap_growth(resv, receipt)
            .unwrap();
        k.published_page_table_mut()
            .apply_batch(&grow_batch)
            .unwrap();

        let heap_base = k.page_table().heap_region().start;
        let stack_base = k.page_table().stack_region().start;
        let page_size = ByteLen::new(0x1000);

        // 1. SetMemoryPermission (READ, then restore READ_WRITE)
        for perm in [MemoryPermission::READ, MemoryPermission::READ_WRITE] {
            let r = k.dispatch_svc(
                main_t,
                SvcRequest::SetMemoryPermission {
                    addr: heap_base,
                    size: page_size,
                    permission: perm,
                },
                None,
            );
            assert_eq!(r.result, ResultCode::SUCCESS);
            assert!(r.mapping_batch.is_some());
        }

        // 2. SetMemoryAttribute (UNCACHED, then restore NONE)
        for val in [MemoryAttribute::UNCACHED, MemoryAttribute::NONE] {
            let r = k.dispatch_svc(
                main_t,
                SvcRequest::SetMemoryAttribute {
                    addr: heap_base,
                    size: page_size,
                    mask: MemoryAttribute::UNCACHED,
                    value: val,
                },
                None,
            );
            assert_eq!(r.result, ResultCode::SUCCESS);
            assert!(r.mapping_batch.is_some());
        }

        // 3. MapMemory & 4. UnmapMemory
        let map_r = k.dispatch_svc(
            main_t,
            SvcRequest::MapMemory {
                dst: stack_base,
                src: heap_base,
                size: page_size,
            },
            None,
        );
        assert_eq!(map_r.result, ResultCode::SUCCESS);
        assert!(map_r.mapping_batch.is_some());

        let unmap_r = k.dispatch_svc(
            main_t,
            SvcRequest::UnmapMemory {
                dst: stack_base,
                src: heap_base,
                size: page_size,
            },
            None,
        );
        assert_eq!(unmap_r.result, ResultCode::SUCCESS);
        assert!(unmap_r.mapping_batch.is_some());

        // 5. SetHeapSize (shrink vs unchanged)
        let shrink_r = k.dispatch_svc(
            main_t,
            SvcRequest::SetHeapSize {
                size: ByteLen::new(HOS_REGION_ALIGNMENT),
            },
            None,
        );
        assert_eq!(shrink_r.result, ResultCode::SUCCESS);
        assert!(shrink_r.mapping_batch.is_some());

        let same_r = k.dispatch_svc(
            main_t,
            SvcRequest::SetHeapSize {
                size: ByteLen::new(HOS_REGION_ALIGNMENT),
            },
            None,
        );
        assert_eq!(same_r.result, ResultCode::SUCCESS);
        assert!(same_r.mapping_batch.is_none());
    }

    #[test]
    fn shared_memory_svcs_populate_mapping_batch() {
        use crate::kernel_objects::KSharedMemory;
        use viberden_types::GuestPAddr;

        let (mut k, main_t) = make_kernel(PlatformFacts::SWITCH1, DramLayout::Gb4);
        let page_size = ByteLen::new(0x1000);
        let shm_obj = k
            .create_shared_memory_object(KSharedMemory {
                paddr: GuestPAddr::new(0x2_0000_0000),
                size: page_size,
                owner_permission: MemoryPermission::READ_WRITE,
                user_permission: MemoryPermission::READ,
            })
            .unwrap();
        let shm_gh = k.insert_ipc_handle(shm_obj).unwrap();
        let shm_va = k.page_table().kernel_map_region().start;

        // 6. MapSharedMemory & 7. UnmapSharedMemory
        let map_shm_r = k.dispatch_svc(
            main_t,
            SvcRequest::MapSharedMemory {
                handle: shm_gh.raw(),
                addr: shm_va,
                size: page_size,
                permission: MemoryPermission::READ,
            },
            None,
        );
        assert_eq!(map_shm_r.result, ResultCode::SUCCESS);
        assert!(map_shm_r.mapping_batch.is_some());

        let unmap_shm_r = k.dispatch_svc(
            main_t,
            SvcRequest::UnmapSharedMemory {
                handle: shm_gh.raw(),
                addr: shm_va,
                size: page_size,
            },
            None,
        );
        assert_eq!(unmap_shm_r.result, ResultCode::SUCCESS);
        assert!(unmap_shm_r.mapping_batch.is_some());
    }

    #[test]
    fn named_port_session_effects_and_ipc_rollback_semantics() {
        let (mut k, main_t) = make_kernel(PlatformFacts::SWITCH1, DramLayout::Gb4);
        assert_eq!(k.platform(), PlatformFacts::SWITCH1);
        assert_eq!(k.process_id(), 42);
        assert_eq!(k.system_tick(), 0);
        assert_eq!(k.advance_ticks(123), 0);
        assert_eq!(k.system_tick(), 123);
        assert_eq!(k.next_wake_tick(), None);

        // Sleep main_t briefly to verify KernelState::next_wake_tick() surfaces the deadline.
        let sleep_r = k.dispatch_svc(
            main_t,
            SvcRequest::SleepThread {
                timeout_ns: 1_000_000,
            },
            None,
        );
        assert_eq!(sleep_r.result, ResultCode::SUCCESS);
        let wake_deadline = k.next_wake_tick().unwrap();
        assert!(wake_deadline > 123);
        assert_eq!(k.set_system_tick(wake_deadline), 1);
        assert_eq!(k.next_wake_tick(), None);

        k.register_named_port("sm:", 2).unwrap();
        let conn = k.dispatch_svc(
            main_t,
            SvcRequest::ConnectToNamedPort {
                name: String::from("sm:"),
            },
            None,
        );
        assert_eq!(conn.result, ResultCode::SUCCESS);
        let SvcPayload::Handle(gh1) = conn.payload else {
            panic!("expected session handle");
        };
        let SvcEffect::SessionConnected {
            session: sess1,
            port_name,
        } = conn.effect
        else {
            panic!("expected SessionConnected effect");
        };
        assert_eq!(port_name, "sm:");

        // Duplicate handle: closing first handle must NOT emit SessionClosed.
        let dup_raw = k.duplicate_handle(gh1.raw()).unwrap();
        let close_first =
            k.dispatch_svc(main_t, SvcRequest::CloseHandle { handle: gh1.raw() }, None);
        assert_eq!(close_first.result, ResultCode::SUCCESS);
        assert_eq!(close_first.effect, SvcEffect::None);

        // Closing final handle emits SessionClosed.
        let close_last = k.dispatch_svc(main_t, SvcRequest::CloseHandle { handle: dup_raw }, None);
        assert_eq!(close_last.result, ResultCode::SUCCESS);
        assert_eq!(
            close_last.effect,
            SvcEffect::SessionClosed { session: sess1 }
        );

        // Test IPC helpers + close_ipc_handles_rollback with multiple sessions + event + dup.
        let ev_obj = k.create_event_object(true).unwrap();
        let ev_gh = k.insert_ipc_handle(ev_obj).unwrap();
        let ipc_s1 = k.create_ipc_session("fsp-srv").unwrap();
        let ipc_s1_gh = k.insert_ipc_handle(ipc_s1).unwrap();
        let ipc_s2 = k.create_ipc_session("time:u").unwrap();
        let ipc_s2_gh = k.insert_ipc_handle(ipc_s2).unwrap();
        let ipc_s3 = k.create_ipc_session("hid").unwrap();
        let ipc_s3_gh_a = k.insert_ipc_handle(ipc_s3).unwrap();
        let _ipc_s3_gh_b = k.insert_ipc_handle(ipc_s3).unwrap();

        k.mark_session_closed(ipc_s2).unwrap();
        assert_eq!(
            k.dispatch_svc(
                main_t,
                SvcRequest::SendSyncRequest {
                    session_handle: ipc_s2_gh.raw(),
                },
                None,
            )
            .result,
            ResultCode::KERNEL_SESSION_CLOSED
        );

        let dead = k.close_ipc_handles_rollback(&[ev_gh, ipc_s1_gh, ipc_s2_gh, ipc_s3_gh_a]);
        assert_eq!(dead, vec![ipc_s1, ipc_s2]);
        assert!(k.objects().get(ev_obj).is_err());
        assert!(k.objects().get(ipc_s1).is_err());
        assert!(k.objects().get(ipc_s2).is_err());
        // ipc_s3 still has one live guest handle (_ipc_s3_gh_b).
        assert!(k.objects().get(ipc_s3).is_ok());
    }

    #[test]
    fn persistent_service_owned_event_lifecycle_both_orders_and_rollback() {
        let (mut k, main_t) = make_kernel(PlatformFacts::SWITCH1, DramLayout::Gb4);
        let handles_before = k.handle_table().len();
        let objects_before = k.objects().len();

        // Creating a persistent service-owned event must NOT consume any guest handle slot.
        let ev = k.create_owned_event_object(false).unwrap();
        assert_eq!(k.handle_table().len(), handles_before);
        assert_eq!(k.objects().len(), objects_before + 1);
        assert_eq!(k.service_ref_count(ev), 1);

        // First IPC delivery -> guest SignalEvent is rejected (readable-only); kernel service
        // signals it -> IPC rollback must keep event alive and signaled.
        let h1 = k.insert_ipc_handle(ev).unwrap();
        assert_eq!(k.handle_table().len(), handles_before + 1);
        let sig_r = k.dispatch_svc(main_t, SvcRequest::SignalEvent { handle: h1.raw() }, None);
        assert_eq!(sig_r.result, ResultCode::KERNEL_INVALID_HANDLE);
        k.signal_event_object(ev).unwrap();
        let dead = k.close_ipc_handles_rollback(&[h1]);
        assert_eq!(dead, Vec::new());
        assert_eq!(k.handle_table().len(), handles_before);
        assert_eq!(k.service_ref_count(ev), 1);
        assert!(matches!(
            k.objects().get(ev),
            Ok(crate::kernel_objects::KObject::Event(e)) if e.signaled
        ));

        // Second delivery -> guest CloseHandle must still preserve the event and its signaled state.
        let h2 = k.insert_ipc_handle(ev).unwrap();
        let close_r = k.dispatch_svc(main_t, SvcRequest::CloseHandle { handle: h2.raw() }, None);
        assert_eq!(close_r.result, ResultCode::SUCCESS);
        assert!(matches!(
            k.objects().get(ev),
            Ok(crate::kernel_objects::KObject::Event(e)) if e.signaled
        ));

        // Releasing the final service ref reclaims the object slot exact once.
        assert_eq!(k.release_service_ref(ev), Ok(true));
        assert_eq!(k.service_ref_count(ev), 0);
        assert!(k.objects().get(ev).is_err());
        assert_eq!(k.objects().len(), objects_before);
        // Second release fails closed with KERNEL_INVALID_HANDLE.
        assert_eq!(
            k.release_service_ref(ev),
            Err(ResultCode::KERNEL_INVALID_HANDLE)
        );
        // Acquiring a service ref on a stale handle also fails closed.
        assert_eq!(
            k.acquire_service_ref(ev),
            Err(ResultCode::KERNEL_INVALID_HANDLE)
        );

        // Reverse order: release service ref while guest handle is live -> guest copy stays usable
        // (ResetSignal / ClearEvent / WaitSynchronization) until CloseHandle reclaims the slot.
        let ev2 = k.create_owned_event_object(true).unwrap();
        let gh2 = k.insert_ipc_handle(ev2).unwrap();
        assert_eq!(k.release_service_ref(ev2), Ok(false));
        assert_eq!(k.service_ref_count(ev2), 0);
        assert!(k.objects().get(ev2).is_ok());
        assert_eq!(
            k.dispatch_svc(main_t, SvcRequest::ResetSignal { handle: gh2.raw() }, None)
                .result,
            ResultCode::SUCCESS
        );
        assert!(matches!(
            k.objects().get(ev2),
            Ok(crate::kernel_objects::KObject::Event(e)) if !e.signaled
        ));
        assert_eq!(
            k.dispatch_svc(main_t, SvcRequest::CloseHandle { handle: gh2.raw() }, None)
                .result,
            ResultCode::SUCCESS
        );
        assert!(k.objects().get(ev2).is_err());
        assert_eq!(k.objects().len(), objects_before);

        // Multiple service refs: acquire increments to 2; first release returns Ok(false),
        // second release returns Ok(true) and reclaims.
        let ev3 = k.create_owned_event_object(false).unwrap();
        assert_eq!(k.acquire_service_ref(ev3), Ok(()));
        assert_eq!(k.service_ref_count(ev3), 2);
        assert_eq!(k.release_service_ref(ev3), Ok(false));
        assert_eq!(k.service_ref_count(ev3), 1);
        assert!(k.objects().get(ev3).is_ok());
        assert_eq!(k.release_service_ref(ev3), Ok(true));
        assert!(k.objects().get(ev3).is_err());
        assert_eq!(k.objects().len(), objects_before);

        // Service refcount overflow fails closed with KERNEL_OUT_OF_RESOURCE.
        let ev4 = k.create_owned_event_object(false).unwrap();
        k.service_ref_counts.insert(ev4, u32::MAX);
        assert_eq!(
            k.acquire_service_ref(ev4),
            Err(ResultCode::KERNEL_OUT_OF_RESOURCE)
        );
        k.service_ref_counts.insert(ev4, 1);
        assert_eq!(k.release_service_ref(ev4), Ok(true));
    }

    #[test]
    fn persistent_service_owned_shared_memory_lifecycle_both_orders_and_rollback() {
        use crate::kernel_objects::KSharedMemory;
        use viberden_types::GuestPAddr;

        let (mut k, main_t) = make_kernel(PlatformFacts::SWITCH1, DramLayout::Gb4);
        let page_size = ByteLen::new(0x1000);
        let shm_desc = KSharedMemory {
            paddr: GuestPAddr::new(0x2_1000_0000),
            size: page_size,
            owner_permission: MemoryPermission::READ_WRITE,
            user_permission: MemoryPermission::READ,
        };
        let handles_before = k.handle_table().len();
        let objects_before = k.objects().len();

        let shm = k.create_owned_shared_memory_object(shm_desc).unwrap();
        assert_eq!(k.handle_table().len(), handles_before);
        assert_eq!(k.service_ref_count(shm), 1);

        // Delivery 1 rolled back -> shared memory remains alive.
        let h1 = k.insert_ipc_handle(shm).unwrap();
        assert_eq!(k.close_ipc_handles_rollback(&[h1]), Vec::new());
        assert!(k.objects().get(shm).is_ok());

        // Delivery 2 mapped, unmapped, and closed -> shared memory still remains alive.
        let h2 = k.insert_ipc_handle(shm).unwrap();
        let shm_va = k.page_table().kernel_map_region().start;
        assert_eq!(
            k.dispatch_svc(
                main_t,
                SvcRequest::MapSharedMemory {
                    handle: h2.raw(),
                    addr: shm_va,
                    size: page_size,
                    permission: MemoryPermission::READ,
                },
                None,
            )
            .result,
            ResultCode::SUCCESS
        );
        assert_eq!(
            k.dispatch_svc(
                main_t,
                SvcRequest::UnmapSharedMemory {
                    handle: h2.raw(),
                    addr: shm_va,
                    size: page_size,
                },
                None,
            )
            .result,
            ResultCode::SUCCESS
        );
        assert_eq!(
            k.dispatch_svc(main_t, SvcRequest::CloseHandle { handle: h2.raw() }, None)
                .result,
            ResultCode::SUCCESS
        );
        assert!(k.objects().get(shm).is_ok());

        // Release service ref -> reclaimed exact once.
        assert_eq!(k.release_service_ref(shm), Ok(true));
        assert!(k.objects().get(shm).is_err());
        assert_eq!(k.objects().len(), objects_before);
        assert_eq!(
            k.release_service_ref(shm),
            Err(ResultCode::KERNEL_INVALID_HANDLE)
        );

        // Reverse order: release service ref while guest handle is live -> guest still maps/unmaps
        // and CloseHandle reclaims the slot exact once.
        let shm2 = k.create_owned_shared_memory_object(shm_desc).unwrap();
        let gh2 = k.insert_ipc_handle(shm2).unwrap();
        assert_eq!(k.release_service_ref(shm2), Ok(false));
        assert!(k.objects().get(shm2).is_ok());
        assert_eq!(
            k.dispatch_svc(
                main_t,
                SvcRequest::MapSharedMemory {
                    handle: gh2.raw(),
                    addr: shm_va,
                    size: page_size,
                    permission: MemoryPermission::READ,
                },
                None,
            )
            .result,
            ResultCode::SUCCESS
        );
        assert_eq!(
            k.dispatch_svc(
                main_t,
                SvcRequest::UnmapSharedMemory {
                    handle: gh2.raw(),
                    addr: shm_va,
                    size: page_size,
                },
                None,
            )
            .result,
            ResultCode::SUCCESS
        );
        assert_eq!(
            k.dispatch_svc(main_t, SvcRequest::CloseHandle { handle: gh2.raw() }, None)
                .result,
            ResultCode::SUCCESS
        );
        assert!(k.objects().get(shm2).is_err());
        assert_eq!(k.objects().len(), objects_before);
    }

    #[test]
    fn transactional_ipc_session_creation_prevents_arena_leak_and_discard_validates_state() {
        let cfg = KernelConfig {
            page_table: PageTableConfig {
                address_space_kind: AddressSpaceKind::Bit64,
                platform: PlatformFacts::SWITCH1,
                dram_layout: DramLayout::Gb4,
                code_range: RegionBounds::new(
                    GuestVAddr::new(HOS_ASLR_START_39),
                    ByteLen::new(0x40_0000),
                ),
                max_regions: DEFAULT_MAX_VM_REGIONS,
                application_memory_cap: None,
            },
            handle_table_size: 16,
            max_kernel_objects: 32,
            max_threads: 8,
            program_id: TitleId::new(0x0400_A3A0_1EE4_C000),
            process_id: 99,
        };
        let mut k = KernelState::new(cfg, MappingEpochClock::new()).unwrap();
        let main_t = k
            .scheduler
            .create_thread(
                &mut k.objects,
                ThreadCreateParams {
                    entry: GuestVAddr::new(HOS_ASLR_START_39),
                    arg: 0,
                    stack_top: GuestVAddr::new(0x1_0000_0000),
                    tls_addr: GuestVAddr::new(0x1_0001_0000),
                    priority: 44,
                    ideal_core: 0,
                    affinity_mask: 0,
                },
            )
            .unwrap();
        k.active_thread_count = 1;

        // Fill all 16 guest handle slots using the transactional helper.
        let mut live_handles = Vec::with_capacity(16);
        for _ in 0..16 {
            let (sess_h, gh) = k.create_and_insert_ipc_session("svc").unwrap();
            assert!(k.objects().get(sess_h).is_ok());
            live_handles.push((sess_h, gh));
        }
        assert_eq!(k.handle_table().len(), 16);
        let objects_full = k.objects().len();

        // Repeat 40 times (> max_kernel_objects = 32): every attempt must fail with
        // KERNEL_OUT_OF_HANDLES and leave objects.len() completely unchanged (zero arena leak).
        for _ in 0..40 {
            assert_eq!(
                k.create_and_insert_ipc_session("svc"),
                Err(ResultCode::KERNEL_OUT_OF_HANDLES)
            );
            assert_eq!(k.objects().len(), objects_full);
        }

        // Manual two-step flow: create_ipc_session + failed insert_ipc_handle +
        // discard_uninserted_ipc_object must free the uninserted slot.
        let orphan = k.create_ipc_session("orphan").unwrap();
        assert_eq!(k.objects().len(), objects_full + 1);
        assert_eq!(
            k.insert_ipc_handle(orphan),
            Err(ResultCode::KERNEL_OUT_OF_HANDLES)
        );
        assert_eq!(k.discard_uninserted_ipc_object(orphan), Ok(()));
        assert_eq!(k.objects().len(), objects_full);
        assert!(k.objects().get(orphan).is_err());

        // Stale handle rejected with KERNEL_INVALID_HANDLE.
        assert_eq!(
            k.discard_uninserted_ipc_object(orphan),
            Err(ResultCode::KERNEL_INVALID_HANDLE)
        );

        // Object with live guest handle rejected with KERNEL_INVALID_STATE.
        let (first_sess, first_gh) = live_handles[0];
        assert_eq!(
            k.discard_uninserted_ipc_object(first_sess),
            Err(ResultCode::KERNEL_INVALID_STATE)
        );
        assert!(k.objects().get(first_sess).is_ok());

        // Object with live service ref rejected with KERNEL_INVALID_STATE.
        let owned_ev = k.create_owned_event_object(false).unwrap();
        assert_eq!(
            k.discard_uninserted_ipc_object(owned_ev),
            Err(ResultCode::KERNEL_INVALID_STATE)
        );
        assert!(k.objects().get(owned_ev).is_ok());
        assert_eq!(k.release_service_ref(owned_ev), Ok(true));

        // Closing 1 guest handle frees a handle slot so the next transactional creation succeeds.
        assert_eq!(
            k.dispatch_svc(
                main_t,
                SvcRequest::CloseHandle {
                    handle: first_gh.raw(),
                },
                None,
            )
            .result,
            ResultCode::SUCCESS
        );
        let (new_sess, new_gh) = k.create_and_insert_ipc_session("svc").unwrap();
        assert!(k.objects().get(new_sess).is_ok());
        assert_eq!(
            k.handle_table().resolve_without_pseudo(new_gh.raw()),
            Ok(new_sess)
        );
    }

    #[test]
    fn close_handle_emits_thread_reclaimed_only_for_unstarted_created_threads() {
        let (mut k, main_t) = make_kernel(PlatformFacts::SWITCH1, DramLayout::Gb4);
        let free_before = match k
            .dispatch_svc(
                main_t,
                SvcRequest::GetInfo {
                    info_type: InfoType::FreeThreadCount as u32,
                    handle: 0,
                    info_sub_id: 0,
                },
                None,
            )
            .payload
        {
            SvcPayload::U64(v) => v,
            other => panic!("expected U64, got {other:?}"),
        };

        let mk_params = |entry: u64| ThreadCreateParams {
            entry: GuestVAddr::new(entry),
            arg: 0,
            stack_top: GuestVAddr::new(0x1_0002_0000),
            tls_addr: GuestVAddr::new(0x1_0003_0000),
            priority: 44,
            ideal_core: 0,
            affinity_mask: 0,
        };

        // 1. Created (never started) with duplicated handle: first CloseHandle emits None,
        //    last CloseHandle emits ThreadReclaimed and restores quota.
        let r1 = k.dispatch_svc(main_t, SvcRequest::CreateThread(mk_params(0x1000)), None);
        let SvcPayload::Handle(gh1) = r1.payload else {
            panic!("expected handle");
        };
        let t1 = k.handle_table().resolve_without_pseudo(gh1.raw()).unwrap();
        let gh1_dup = k.duplicate_handle(gh1.raw()).unwrap();
        let close_dup = k.dispatch_svc(main_t, SvcRequest::CloseHandle { handle: gh1_dup }, None);
        assert_eq!(close_dup.result, ResultCode::SUCCESS);
        assert_eq!(close_dup.effect, SvcEffect::None);
        assert!(k.objects().get(t1).is_ok());

        let close_last =
            k.dispatch_svc(main_t, SvcRequest::CloseHandle { handle: gh1.raw() }, None);
        assert_eq!(close_last.result, ResultCode::SUCCESS);
        assert_eq!(close_last.effect, SvcEffect::ThreadReclaimed { thread: t1 });
        assert!(k.objects().get(t1).is_err());

        // 2. Live thread: CloseHandle while live emits None and keeps KThread alive until ExitThread.
        let r2 = k.dispatch_svc(main_t, SvcRequest::CreateThread(mk_params(0x2000)), None);
        let SvcPayload::Handle(gh2) = r2.payload else {
            panic!("expected handle");
        };
        let t2 = k.handle_table().resolve_without_pseudo(gh2.raw()).unwrap();
        assert_eq!(
            k.dispatch_svc(main_t, SvcRequest::StartThread { handle: gh2.raw() }, None)
                .result,
            ResultCode::SUCCESS
        );
        let close_live =
            k.dispatch_svc(main_t, SvcRequest::CloseHandle { handle: gh2.raw() }, None);
        assert_eq!(close_live.result, ResultCode::SUCCESS);
        assert_eq!(close_live.effect, SvcEffect::None);
        assert!(k.objects().get(t2).is_ok());
        assert_eq!(
            k.dispatch_svc(t2, SvcRequest::ExitThread, None).result,
            ResultCode::SUCCESS
        );
        assert!(k.objects().get(t2).is_err());

        // 3. Terminated thread: CloseHandle reclaims KThread with SvcEffect::None (already exited).
        let r3 = k.dispatch_svc(main_t, SvcRequest::CreateThread(mk_params(0x3000)), None);
        let SvcPayload::Handle(gh3) = r3.payload else {
            panic!("expected handle");
        };
        let t3 = k.handle_table().resolve_without_pseudo(gh3.raw()).unwrap();
        assert_eq!(
            k.dispatch_svc(main_t, SvcRequest::StartThread { handle: gh3.raw() }, None)
                .result,
            ResultCode::SUCCESS
        );
        assert_eq!(
            k.dispatch_svc(t3, SvcRequest::ExitThread, None).result,
            ResultCode::SUCCESS
        );
        assert!(k.objects().get(t3).is_ok());
        let close_term =
            k.dispatch_svc(main_t, SvcRequest::CloseHandle { handle: gh3.raw() }, None);
        assert_eq!(close_term.result, ResultCode::SUCCESS);
        assert_eq!(close_term.effect, SvcEffect::None);
        assert!(k.objects().get(t3).is_err());

        // Thread quota fully restored.
        assert_eq!(
            k.dispatch_svc(
                main_t,
                SvcRequest::GetInfo {
                    info_type: InfoType::FreeThreadCount as u32,
                    handle: 0,
                    info_sub_id: 0,
                },
                None,
            )
            .payload,
            SvcPayload::U64(free_before)
        );
    }

    #[test]
    fn reset_svc_counts_zeroes_histogram() {
        let (mut k, main_t) = make_kernel(PlatformFacts::SWITCH1, DramLayout::Gb4);
        let _ = k.dispatch_svc(main_t, SvcRequest::GetSystemTick, None);
        let _ = k.dispatch_svc(main_t, SvcRequest::GetCurrentProcessorNumber, None);
        assert_eq!(k.svc_counts()[usize::from(SvcId::GetSystemTick.as_u8())], 1);
        assert_eq!(
            k.svc_counts()[usize::from(SvcId::GetCurrentProcessorNumber.as_u8())],
            1
        );

        k.reset_svc_counts();
        assert!(k.svc_counts().iter().all(|&c| c == 0));
    }

    struct MockWordMemory {
        words: std::collections::BTreeMap<u64, u32>,
    }

    impl MockWordMemory {
        fn new() -> Self {
            Self {
                words: std::collections::BTreeMap::new(),
            }
        }

        fn set(&mut self, addr: GuestVAddr, val: u32) {
            self.words.insert(addr.get(), val);
        }
    }

    impl crate::user_mutex::UserWordMemory for MockWordMemory {
        fn load_u32(&mut self, addr: GuestVAddr) -> Result<u32, ResultCode> {
            self.words
                .get(&addr.get())
                .copied()
                .ok_or(ResultCode::KERNEL_INVALID_ADDRESS)
        }

        fn compare_exchange_u32(
            &mut self,
            addr: GuestVAddr,
            expected: u32,
            desired: u32,
        ) -> Result<Result<u32, u32>, ResultCode> {
            let slot = self
                .words
                .get_mut(&addr.get())
                .ok_or(ResultCode::KERNEL_INVALID_ADDRESS)?;
            if *slot == expected {
                let prev = *slot;
                *slot = desired;
                Ok(Ok(prev))
            } else {
                Ok(Err(*slot))
            }
        }
    }

    fn spawn_pinned_thread(
        k: &mut KernelState,
        main_t: viberden_types::KernelObjectHandle,
        prio: u8,
        core: i32,
    ) -> (u32, viberden_types::KernelObjectHandle) {
        let r = k.dispatch_svc(
            main_t,
            SvcRequest::CreateThread(ThreadCreateParams {
                entry: GuestVAddr::new(HOS_ASLR_START_39),
                arg: 0,
                stack_top: GuestVAddr::new(0x1000_0000),
                tls_addr: GuestVAddr::new(0x2000_0000),
                priority: prio,
                ideal_core: core,
                affinity_mask: 1u64 << u8::try_from(core).unwrap(),
            }),
            None,
        );
        let SvcPayload::Handle(gh) = r.payload else {
            panic!("create thread failed");
        };
        let obj = k.handle_table().resolve_without_pseudo(gh.raw()).unwrap();
        assert_eq!(
            k.dispatch_svc(main_t, SvcRequest::StartThread { handle: gh.raw() }, None)
                .result,
            ResultCode::SUCCESS
        );
        (gh.raw(), obj)
    }

    fn query_prio(
        k: &mut KernelState,
        main_t: viberden_types::KernelObjectHandle,
        handle: u32,
    ) -> u32 {
        let SvcPayload::U32(prio) = k
            .dispatch_svc(main_t, SvcRequest::GetThreadPriority { handle }, None)
            .payload
        else {
            panic!("expected priority payload");
        };
        prio
    }

    #[test]
    fn only_an_ipc_request_lends_the_core_until_the_loan_ends() {
        let (mut k, main_t) = make_kernel(PlatformFacts::SWITCH1, DramLayout::Gb4);
        let (_, waiter) = spawn_pinned_thread(&mut k, main_t, 50, 1);
        let (_, sender) = spawn_pinned_thread(&mut k, main_t, 30, 1);
        assert!(!k.lend_core_during_request(u16::from(SvcId::GetSystemTick.as_u8()), sender));
        assert_eq!(k.scheduler().running_thread(1), Some(sender));

        assert!(k.lend_core_during_request(u16::from(SvcId::SendSyncRequest.as_u8()), sender));
        assert_eq!(k.scheduler().running_thread(1), Some(waiter));
        k.end_core_loan();
        assert_eq!(k.scheduler().running_thread(1), Some(sender));
    }

    #[test]
    fn lend_core_during_request_at_uses_post_svc_tick_not_stale_system_tick() {
        let (mut k, main_t) = make_kernel(PlatformFacts::SWITCH1, DramLayout::Gb4);
        let (_, waiter) = spawn_pinned_thread(&mut k, main_t, 50, 1);
        let (_, sender) = spawn_pinned_thread(&mut k, main_t, 30, 1);
        let _ = k.set_system_tick(1_000); // next_preemption_tick = 193_000 (10 ms)

        // Simulate a ~5 ms synchronous IPC request whose wall-clock finished at tick 100_000 while
        // `system_tick` remained at pre-SVC tick 1_000.
        assert!(k.lend_core_during_request_at(
            u16::from(SvcId::SendSyncRequest.as_u8()),
            sender,
            100_000,
        ));
        assert_eq!(k.scheduler().running_thread(1), Some(waiter));

        // 5_000 ticks (< 1 ms at 19.2 MHz = 19_200 ticks) after post-SVC tick: loan stays active.
        let _ = k.set_system_tick(105_000);
        assert_eq!(k.scheduler().running_thread(1), Some(waiter));
        assert_eq!(k.scheduler().core_loan_max_ticks(), 0);

        // 25_000 ticks (>= 1 ms) after post-SVC tick: loan expires with true 25_000-tick duration
        // (not 124_000 ticks from stale pre-SVC system_tick).
        let _ = k.set_system_tick(125_000);
        assert_eq!(k.scheduler().running_thread(1), Some(sender));
        assert_eq!(k.scheduler().core_loan_max_ticks(), 25_000);

        // Even after a multi-second blocking IPC request past next_preemption_tick, the recorded
        // loan duration uses the post-SVC timestamp rather than stale pre-SVC system_tick.
        assert!(k.lend_core_during_request_at(
            u16::from(SvcId::SendSyncRequest.as_u8()),
            sender,
            50_000_000,
        ));
        let _ = k.set_system_tick(50_005_000);
        assert_eq!(k.scheduler().running_thread(1), Some(sender));
        assert_eq!(k.scheduler().core_loan_max_ticks(), 25_000);
    }

    #[test]
    fn transitive_mutex_priority_inheritance_boosts_preempts_and_restores() {
        let (mut k, main_t) = make_kernel(PlatformFacts::SWITCH1, DramLayout::Gb4);

        // Core 0: low-priority A (50), medium-priority spinner (35) currently preempting A.
        let (gh_a, obj_a) = spawn_pinned_thread(&mut k, main_t, 50, 0);
        let (_gh_spin, obj_spin) = spawn_pinned_thread(&mut k, main_t, 35, 0);
        assert_eq!(k.scheduler().running_thread(0), Some(obj_spin));

        // Core 1: B (30). Core 2: C (10). Core 3: D (25).
        let (gh_b, obj_b) = spawn_pinned_thread(&mut k, main_t, 30, 1);
        let (gh_c, obj_c) = spawn_pinned_thread(&mut k, main_t, 10, 2);
        let (gh_d, obj_d) = spawn_pinned_thread(&mut k, main_t, 25, 3);

        let m1 = GuestVAddr::new(0x3000_0000);
        let m2 = GuestVAddr::new(0x3000_0004);
        let mut mem = MockWordMemory::new();
        mem.set(m1, gh_a);
        mem.set(m2, gh_b);

        // B (30) blocks on M1 held by A (50) -> A inherits 30 and preempts spinner (35) on core 0.
        let lock = |k: &mut KernelState,
                    mem: &mut MockWordMemory,
                    waiter: viberden_types::KernelObjectHandle,
                    owner_gh: u32,
                    addr: GuestVAddr,
                    waiter_gh: u32| {
            assert_eq!(
                k.dispatch_svc(
                    waiter,
                    SvcRequest::ArbitrateLock {
                        holding_handle: owner_gh,
                        mutex_addr: addr,
                        requesting_handle: waiter_gh,
                    },
                    Some(mem),
                )
                .result,
                ResultCode::SUCCESS
            );
        };
        lock(&mut k, &mut mem, obj_b, gh_a, m1, gh_b);
        assert_eq!(query_prio(&mut k, main_t, gh_a), 30);
        assert_eq!(k.scheduler().running_thread(0), Some(obj_a));

        // C (10) blocks on M2 held by B (30) -> transitive PI boosts BOTH B and A to 10.
        lock(&mut k, &mut mem, obj_c, gh_b, m2, gh_c);
        assert_eq!(query_prio(&mut k, main_t, gh_b), 10);
        assert_eq!(query_prio(&mut k, main_t, gh_a), 10);

        // D (25) also blocks on M1 (behind B on M1).
        lock(&mut k, &mut mem, obj_d, gh_a, m1, gh_d);

        // A unlocks M1 -> ownership transfers to B (10 < 25), D now waits on B, A restores to 50,
        // and spinner (35) re-preempts A on core 0.
        assert_eq!(
            k.dispatch_svc(
                obj_a,
                SvcRequest::ArbitrateUnlock { mutex_addr: m1 },
                Some(&mut mem)
            )
            .result,
            ResultCode::SUCCESS
        );
        assert_eq!(query_prio(&mut k, main_t, gh_a), 50);
        assert_eq!(k.scheduler().running_thread(0), Some(obj_spin));
        assert_eq!(query_prio(&mut k, main_t, gh_b), 10);

        // B lowers base_priority to 40 while holding M2 (waiter C=10) and M1 (waiter D=25).
        assert_eq!(
            k.dispatch_svc(
                main_t,
                SvcRequest::SetThreadPriority {
                    handle: gh_b,
                    priority: 40,
                },
                None,
            )
            .result,
            ResultCode::SUCCESS
        );
        assert_eq!(query_prio(&mut k, main_t, gh_b), 10);

        // B unlocks M2 -> C wakes, B drops from 10 to 25 (inherited from D on M1).
        assert_eq!(
            k.dispatch_svc(
                obj_b,
                SvcRequest::ArbitrateUnlock { mutex_addr: m2 },
                Some(&mut mem)
            )
            .result,
            ResultCode::SUCCESS
        );
        assert_eq!(query_prio(&mut k, main_t, gh_b), 25);

        // B unlocks M1 -> D wakes, B restores to base_priority 40.
        assert_eq!(
            k.dispatch_svc(
                obj_b,
                SvcRequest::ArbitrateUnlock { mutex_addr: m1 },
                Some(&mut mem)
            )
            .result,
            ResultCode::SUCCESS
        );
        assert_eq!(query_prio(&mut k, main_t, gh_b), 40);
    }

    #[test]
    fn priority_inheritance_condvar_handover_cycle_guard_and_waiter_exit() {
        let (mut k, main_t) = make_kernel(PlatformFacts::SWITCH1, DramLayout::Gb4);

        let (gh_owner, obj_owner) = spawn_pinned_thread(&mut k, main_t, 50, 1);
        let (gh_waiter, obj_waiter) = spawn_pinned_thread(&mut k, main_t, 15, 2);

        let mtx = GuestVAddr::new(0x3000_1000);
        let cv = GuestVAddr::new(0x3000_1004);
        let mut mem = MockWordMemory::new();
        mem.set(mtx, gh_waiter);
        mem.set(cv, 0);

        // Waiter blocks on condvar, owner grabs mutex, SignalProcessWideKey moves waiter to
        // WaitingMutex and boosts owner's priority from 50 to 15.
        assert_eq!(
            k.dispatch_svc(
                obj_waiter,
                SvcRequest::WaitProcessWideKeyAtomic {
                    mutex_addr: mtx,
                    condvar_addr: cv,
                    thread_handle: gh_waiter,
                    timeout_ns: -1,
                },
                Some(&mut mem),
            )
            .result,
            ResultCode::SUCCESS
        );
        mem.set(mtx, gh_owner);
        assert_eq!(
            k.dispatch_svc(
                obj_owner,
                SvcRequest::SignalProcessWideKey {
                    condvar_addr: cv,
                    count: 1,
                },
                Some(&mut mem),
            )
            .result,
            ResultCode::SUCCESS
        );
        assert_eq!(query_prio(&mut k, main_t, gh_owner), 15);

        // Waiter exits while blocked on mutex -> owner's priority restores to base 50.
        assert_eq!(
            k.dispatch_svc(obj_waiter, SvcRequest::ExitThread, None)
                .result,
            ResultCode::SUCCESS
        );
        assert_eq!(query_prio(&mut k, main_t, gh_owner), 50);

        // Adversarial cyclic lock graph (X waits on Y, Y waits on X) terminates cleanly.
        let (gh_x, obj_x) = spawn_pinned_thread(&mut k, main_t, 30, 2);
        let (gh_y, obj_y) = spawn_pinned_thread(&mut k, main_t, 20, 3);
        let mx = GuestVAddr::new(0x3000_2000);
        let my = GuestVAddr::new(0x3000_2004);
        mem.set(mx, gh_y);
        mem.set(my, gh_x);
        for (waiter, owner_gh, addr, waiter_gh) in
            [(obj_x, gh_y, mx, gh_x), (obj_y, gh_x, my, gh_y)]
        {
            assert_eq!(
                k.dispatch_svc(
                    waiter,
                    SvcRequest::ArbitrateLock {
                        holding_handle: owner_gh,
                        mutex_addr: addr,
                        requesting_handle: waiter_gh,
                    },
                    Some(&mut mem),
                )
                .result,
                ResultCode::SUCCESS
            );
        }
        assert_eq!(query_prio(&mut k, main_t, gh_x), 20);
        assert_eq!(
            k.dispatch_svc(obj_x, SvcRequest::ExitThread, None).result,
            ResultCode::SUCCESS
        );
        assert_eq!(
            k.objects()
                .get(obj_y)
                .unwrap()
                .as_thread()
                .unwrap()
                .waiting_mutex_owner,
            None
        );
    }

    #[test]
    fn create_event_full_lifecycle() {
        assert_eq!(SvcId::from_imm(0x45), Some(SvcId::CreateEvent));
        assert_eq!(SvcRequest::CreateEvent.imm(), 0x45);

        let (mut k, main_t) = make_kernel(PlatformFacts::SWITCH1, DramLayout::Gb4);
        let objects_before = k.objects().len();

        let r = k.dispatch_svc(main_t, SvcRequest::CreateEvent, None);
        assert_eq!(r.result, ResultCode::SUCCESS);
        let SvcPayload::HandlePair {
            first: write_gh,
            second: read_gh,
        } = r.payload
        else {
            panic!("expected HandlePair");
        };
        assert_ne!(write_gh, read_gh);
        assert_eq!(k.objects().len(), objects_before + 2);

        let w = write_gh.raw();
        let rd = read_gh.raw();
        let wait0 = |k: &mut KernelState, handle: u32| {
            k.dispatch_svc(
                main_t,
                SvcRequest::WaitSynchronization {
                    handles: vec![handle],
                    timeout_ns: 0,
                },
                None,
            )
        };
        let call = |k: &mut KernelState, req: SvcRequest| k.dispatch_svc(main_t, req, None).result;

        // Directionality checks:
        // - WaitSynchronization / ResetSignal on writable handle -> KERNEL_INVALID_HANDLE.
        // - SignalEvent on readable handle -> KERNEL_INVALID_HANDLE.
        assert_eq!(wait0(&mut k, w).result, ResultCode::KERNEL_INVALID_HANDLE);
        assert_eq!(
            call(&mut k, SvcRequest::ResetSignal { handle: w }),
            ResultCode::KERNEL_INVALID_HANDLE
        );
        assert_eq!(
            call(&mut k, SvcRequest::SignalEvent { handle: rd }),
            ResultCode::KERNEL_INVALID_HANDLE
        );

        assert_eq!(wait0(&mut k, rd).result, ResultCode::KERNEL_TIMED_OUT);
        assert_eq!(
            call(&mut k, SvcRequest::ResetSignal { handle: rd }),
            ResultCode::KERNEL_INVALID_STATE
        );

        assert_eq!(
            call(&mut k, SvcRequest::SignalEvent { handle: w }),
            ResultCode::SUCCESS
        );
        let wait_ok = wait0(&mut k, rd);
        assert_eq!(wait_ok.result, ResultCode::SUCCESS);
        assert_eq!(wait_ok.payload, SvcPayload::U32(0));

        assert_eq!(
            call(&mut k, SvcRequest::ResetSignal { handle: rd }),
            ResultCode::SUCCESS
        );
        assert_eq!(
            call(&mut k, SvcRequest::ResetSignal { handle: rd }),
            ResultCode::KERNEL_INVALID_STATE
        );

        // ClearEvent works on BOTH writable and readable ends.
        assert_eq!(
            call(&mut k, SvcRequest::SignalEvent { handle: w }),
            ResultCode::SUCCESS
        );
        assert_eq!(
            call(&mut k, SvcRequest::ClearEvent { handle: w }),
            ResultCode::SUCCESS
        );
        assert_eq!(wait0(&mut k, rd).result, ResultCode::KERNEL_TIMED_OUT);

        assert_eq!(
            call(&mut k, SvcRequest::SignalEvent { handle: w }),
            ResultCode::SUCCESS
        );
        assert_eq!(
            call(&mut k, SvcRequest::ClearEvent { handle: rd }),
            ResultCode::SUCCESS
        );
        assert_eq!(wait0(&mut k, rd).result, ResultCode::KERNEL_TIMED_OUT);

        assert_eq!(
            call(&mut k, SvcRequest::CloseHandle { handle: w }),
            ResultCode::SUCCESS
        );
        assert_eq!(k.objects().len(), objects_before + 1);
        assert_eq!(
            call(&mut k, SvcRequest::CloseHandle { handle: rd }),
            ResultCode::SUCCESS
        );
        assert_eq!(k.objects().len(), objects_before);
    }

    #[test]
    fn create_event_close_order_reclaims_both_objects() {
        let (mut k, main_t) = make_kernel(PlatformFacts::SWITCH1, DramLayout::Gb4);
        let objects_before = k.objects().len();
        let call = |k: &mut KernelState, req: SvcRequest| k.dispatch_svc(main_t, req, None).result;

        // Close order 1: close writable first -> readable stays alive and usable until closed.
        let SvcPayload::HandlePair {
            first: w1,
            second: rd1,
        } = k
            .dispatch_svc(main_t, SvcRequest::CreateEvent, None)
            .payload
        else {
            panic!("expected HandlePair");
        };
        assert_eq!(
            call(&mut k, SvcRequest::SignalEvent { handle: w1.raw() }),
            ResultCode::SUCCESS
        );
        assert_eq!(
            call(&mut k, SvcRequest::CloseHandle { handle: w1.raw() }),
            ResultCode::SUCCESS
        );
        assert_eq!(k.objects().len(), objects_before + 1);
        assert_eq!(
            k.dispatch_svc(
                main_t,
                SvcRequest::WaitSynchronization {
                    handles: vec![rd1.raw()],
                    timeout_ns: 0,
                },
                None,
            )
            .result,
            ResultCode::SUCCESS
        );
        assert_eq!(
            call(&mut k, SvcRequest::CloseHandle { handle: rd1.raw() }),
            ResultCode::SUCCESS
        );
        assert_eq!(k.objects().len(), objects_before);

        // Close order 2: close readable first -> writable stays alive and SignalEvent/ClearEvent
        // succeed until writable is closed, which reclaims both objects.
        let SvcPayload::HandlePair {
            first: w2,
            second: rd2,
        } = k
            .dispatch_svc(main_t, SvcRequest::CreateEvent, None)
            .payload
        else {
            panic!("expected HandlePair");
        };
        assert_eq!(k.objects().len(), objects_before + 2);
        assert_eq!(
            call(&mut k, SvcRequest::CloseHandle { handle: rd2.raw() }),
            ResultCode::SUCCESS
        );
        assert_eq!(k.objects().len(), objects_before + 2);
        assert_eq!(
            call(&mut k, SvcRequest::SignalEvent { handle: w2.raw() }),
            ResultCode::SUCCESS
        );
        assert_eq!(
            call(&mut k, SvcRequest::ClearEvent { handle: w2.raw() }),
            ResultCode::SUCCESS
        );
        assert_eq!(
            call(&mut k, SvcRequest::CloseHandle { handle: w2.raw() }),
            ResultCode::SUCCESS
        );
        assert_eq!(k.objects().len(), objects_before);
    }

    #[test]
    fn create_event_atomic_rollback_on_handle_and_object_exhaustion() {
        let small_cfg = KernelConfig {
            page_table: PageTableConfig {
                address_space_kind: AddressSpaceKind::Bit64,
                platform: PlatformFacts::SWITCH1,
                dram_layout: DramLayout::Gb4,
                code_range: RegionBounds::new(
                    GuestVAddr::new(HOS_ASLR_START_39),
                    ByteLen::new(0x40_0000),
                ),
                max_regions: DEFAULT_MAX_VM_REGIONS,
                application_memory_cap: None,
            },
            handle_table_size: 2,
            max_kernel_objects: 3,
            max_threads: 4,
            program_id: TitleId::new(0x0100_0000_0000_0001),
            process_id: 1,
        };
        let mut k2 = KernelState::new(small_cfg, MappingEpochClock::new()).unwrap();
        let dummy = viberden_types::KernelObjectHandle::from_raw_parts(0, 1).unwrap();
        let ev_obj = k2.create_event_object(false).unwrap();
        let _gh1 = k2.insert_ipc_handle(ev_obj).unwrap();

        // Only 1 handle slot left -> rolls back first inserted handle and both newly created objects.
        let fail_1_slot = k2.dispatch_svc(dummy, SvcRequest::CreateEvent, None);
        assert_eq!(fail_1_slot.result, ResultCode::KERNEL_OUT_OF_HANDLES);
        assert_eq!(k2.handle_table().len(), 1);
        assert_eq!(k2.objects().len(), 1);

        // 0 handle slots left -> rolls back both newly created objects.
        let _gh2 = k2.insert_ipc_handle(ev_obj).unwrap();
        let fail_0_slots = k2.dispatch_svc(dummy, SvcRequest::CreateEvent, None);
        assert_eq!(fail_0_slots.result, ResultCode::KERNEL_OUT_OF_HANDLES);
        assert_eq!(k2.handle_table().len(), 2);
        assert_eq!(k2.objects().len(), 1);

        // 1 object slot left -> rolls back the readable event and returns KERNEL_OUT_OF_RESOURCE.
        let _ev_obj2 = k2.create_event_object(false).unwrap();
        let fail_1_obj_slot = k2.dispatch_svc(dummy, SvcRequest::CreateEvent, None);
        assert_eq!(fail_1_obj_slot.result, ResultCode::KERNEL_OUT_OF_RESOURCE);
        assert_eq!(k2.objects().len(), 2);

        // 0 object slots left -> returns KERNEL_OUT_OF_RESOURCE.
        let _ev_obj3 = k2.create_event_object(false).unwrap();
        let fail_obj_full = k2.dispatch_svc(dummy, SvcRequest::CreateEvent, None);
        assert_eq!(fail_obj_full.result, ResultCode::KERNEL_OUT_OF_RESOURCE);
        assert_eq!(k2.objects().len(), 3);
    }

    #[test]
    fn new_get_info_and_resource_limit_svcs() {
        use crate::kernel_objects::LimitableResource;

        let (mut k, main_t) = make_kernel(PlatformFacts::SWITCH1, DramLayout::Gb4);

        // InfoType::ResourceLimit + GetResourceLimitLimitValue / CurrentValue.
        let rl_resp = get_info(&mut k, main_t, InfoType::ResourceLimit as u32, 0, 0);
        assert_eq!(rl_resp.result, ResultCode::SUCCESS);
        let SvcPayload::U64(rl_raw) = rl_resp.payload else {
            panic!("expected U64 handle");
        };
        let rl_handle = u32::try_from(rl_raw).unwrap();
        let lim = k.dispatch_svc(
            main_t,
            SvcRequest::GetResourceLimitLimitValue {
                handle: rl_handle,
                resource: LimitableResource::ThreadCountMax as u32,
            },
            None,
        );
        assert_eq!(lim.result, ResultCode::SUCCESS);
        assert_eq!(lim.payload, SvcPayload::U64(64));
        let cur = k.dispatch_svc(
            main_t,
            SvcRequest::GetResourceLimitCurrentValue {
                handle: rl_handle,
                resource: LimitableResource::ThreadCountMax as u32,
            },
            None,
        );
        assert_eq!(cur.result, ResultCode::SUCCESS);
        assert_eq!(cur.payload, SvcPayload::U64(1));
        assert_eq!(
            k.dispatch_svc(
                main_t,
                SvcRequest::GetResourceLimitLimitValue {
                    handle: rl_handle,
                    resource: 99,
                },
                None,
            )
            .result,
            ResultCode::KERNEL_INVALID_ENUM_VALUE
        );

        // New GetInfo types: IdleTickCount, SystemResourceSizeTotal/Used, InitialProcessIdRange,
        // UserExceptionContextAddress, ThreadTickCount, AliasRegionExtraSize (28).
        assert_eq!(
            get_info(&mut k, main_t, InfoType::IdleTickCount as u32, 0, u64::MAX).result,
            ResultCode::SUCCESS
        );
        assert_eq!(
            get_info(&mut k, main_t, InfoType::IdleTickCount as u32, 0, 99).result,
            ResultCode::KERNEL_INVALID_COMBINATION
        );
        assert_eq!(
            get_info(&mut k, main_t, InfoType::InitialProcessIdRange as u32, 0, 1).payload,
            SvcPayload::U64(64)
        );
        k.set_system_tick(777);
        assert_eq!(
            get_info(
                &mut k,
                main_t,
                InfoType::ThreadTickCount as u32,
                PSEUDO_HANDLE_CURRENT_THREAD,
                u64::MAX,
            )
            .payload,
            SvcPayload::U64(777)
        );
        k.set_system_resource_size(0x20_0000);
        assert_eq!(
            get_info(
                &mut k,
                main_t,
                InfoType::SystemResourceSizeTotal as u32,
                PSEUDO_HANDLE_CURRENT_PROCESS,
                0,
            )
            .payload,
            SvcPayload::U64(0x20_0000)
        );
        assert_eq!(InfoType::from_raw(28), Some(InfoType::AliasRegionExtraSize));
        assert_eq!(InfoType::from_raw(26), None);
        assert_eq!(
            get_info(&mut k, main_t, 26, PSEUDO_HANDLE_CURRENT_PROCESS, 0).result,
            ResultCode::KERNEL_INVALID_ENUM_VALUE
        );
        for ty in [
            InfoType::SystemResourceSizeTotal,
            InfoType::SystemResourceSizeUsed,
            InfoType::UserExceptionContextAddress,
            InfoType::AliasRegionExtraSize,
        ] {
            assert_eq!(
                get_info(&mut k, main_t, ty as u32, PSEUDO_HANDLE_CURRENT_PROCESS, 0).result,
                ResultCode::SUCCESS
            );
        }
    }

    #[test]
    fn new_cache_and_thread_activity_svcs() {
        use crate::kernel_objects::ThreadActivity;

        let (mut k, main_t) = make_kernel(PlatformFacts::SWITCH1, DramLayout::Gb4);

        // FlushEntireDataCache, FlushDataCache, FlushProcessDataCache, SynchronizePreemptionState.
        assert_eq!(
            k.dispatch_svc(main_t, SvcRequest::FlushEntireDataCache, None)
                .result,
            ResultCode::SUCCESS
        );
        assert_eq!(
            k.dispatch_svc(main_t, SvcRequest::SynchronizePreemptionState, None)
                .result,
            ResultCode::SUCCESS
        );
        assert_eq!(
            k.dispatch_svc(
                main_t,
                SvcRequest::FlushDataCache {
                    addr: GuestVAddr::new(0x1000),
                    size: ByteLen::ZERO,
                },
                None,
            )
            .result,
            ResultCode::KERNEL_INVALID_SIZE
        );
        assert_eq!(
            k.dispatch_svc(
                main_t,
                SvcRequest::FlushProcessDataCache {
                    handle: PSEUDO_HANDLE_CURRENT_PROCESS,
                    addr: GuestVAddr::new(0x1000),
                    size: ByteLen::new(0x1000),
                },
                None,
            )
            .result,
            ResultCode::SUCCESS
        );

        // SetThreadActivity & GetThreadContext3 on a second thread.
        let t2_resp = k.dispatch_svc(
            main_t,
            SvcRequest::CreateThread(ThreadCreateParams {
                entry: GuestVAddr::new(HOS_ASLR_START_39),
                arg: 0xDEAD_BEEF,
                stack_top: GuestVAddr::new(0x1_0000_0000),
                tls_addr: GuestVAddr::new(0x1_0001_0000),
                priority: 44,
                ideal_core: 1,
                affinity_mask: 0,
            }),
            None,
        );
        let SvcPayload::Handle(t2_gh) = t2_resp.payload else {
            panic!("expected thread handle");
        };
        assert_eq!(
            k.dispatch_svc(
                main_t,
                SvcRequest::SetThreadActivity {
                    handle: PSEUDO_HANDLE_CURRENT_THREAD,
                    activity: ThreadActivity::Paused as u32,
                },
                None,
            )
            .result,
            ResultCode::KERNEL_BUSY
        );
        assert_eq!(
            k.dispatch_svc(
                main_t,
                SvcRequest::GetThreadContext3 {
                    out_context: GuestVAddr::new(0x2000_0000),
                    handle: t2_gh.raw(),
                },
                None,
            )
            .result,
            ResultCode::KERNEL_INVALID_STATE
        );
        assert_eq!(
            k.dispatch_svc(
                main_t,
                SvcRequest::SetThreadActivity {
                    handle: t2_gh.raw(),
                    activity: ThreadActivity::Paused as u32,
                },
                None,
            )
            .result,
            ResultCode::KERNEL_INVALID_STATE
        );
        assert_eq!(
            k.dispatch_svc(
                main_t,
                SvcRequest::StartThread {
                    handle: t2_gh.raw(),
                },
                None,
            )
            .result,
            ResultCode::SUCCESS
        );
        assert_eq!(
            k.dispatch_svc(
                main_t,
                SvcRequest::SetThreadActivity {
                    handle: t2_gh.raw(),
                    activity: ThreadActivity::Paused as u32,
                },
                None,
            )
            .result,
            ResultCode::SUCCESS
        );
        let ctx_resp = k.dispatch_svc(
            main_t,
            SvcRequest::GetThreadContext3 {
                out_context: GuestVAddr::new(0x2000_0000),
                handle: t2_gh.raw(),
            },
            None,
        );
        assert_eq!(ctx_resp.result, ResultCode::KERNEL_NOT_IMPLEMENTED);
        assert!(matches!(
            ctx_resp.effect,
            SvcEffect::ReadThreadContext { .. }
        ));
    }

    #[test]
    fn new_transfer_memory_map_unmap_svc() {
        use viberden_types::GuestPAddr;

        let (mut k, main_t) = make_kernel(PlatformFacts::SWITCH1, DramLayout::Gb4);
        let src_va = GuestVAddr::new(HOS_ASLR_START_39);
        let res = k
            .page_table_mut()
            .reserve_fresh_pages(
                src_va,
                GuestPAddr::new(0x100_0000),
                ByteLen::new(0x1000),
                MemoryState::CodeData,
                MemoryPermission::READ_WRITE,
                viberden_memory_model::KernelZeroKind::FreshAllocationZero,
            )
            .unwrap();
        let batch = k
            .page_table_mut()
            .commit_fresh_pages(
                res,
                crate::page_table::ZeroedPhysicalReceipt {
                    paddr: res.paddr,
                    len: res.len,
                    kind: res.zero_kind,
                },
            )
            .unwrap();
        k.published_page_table_mut().apply_batch(&batch).unwrap();

        let SvcPayload::Handle(tmem_gh) = k
            .dispatch_svc(
                main_t,
                SvcRequest::CreateTransferMemory {
                    addr: src_va,
                    size: ByteLen::new(0x1000),
                    permission: MemoryPermission::READ,
                },
                None,
            )
            .payload
        else {
            panic!("expected tmem handle");
        };
        let dst_va = k.page_table().kernel_map_region().end().unwrap();
        assert_eq!(
            k.dispatch_svc(
                main_t,
                SvcRequest::MapTransferMemory {
                    handle: tmem_gh.raw(),
                    addr: dst_va,
                    size: ByteLen::new(0x1000),
                    permission: MemoryPermission::READ,
                },
                None,
            )
            .result,
            ResultCode::SUCCESS
        );
        let (q_info, _) = k.page_table().query_memory(dst_va);
        assert_eq!(q_info.state(), Some(MemoryState::SharedTransferred));
        assert_eq!(q_info.permission, MemoryPermission::READ_WRITE);
        assert_eq!(
            k.dispatch_svc(
                main_t,
                SvcRequest::UnmapTransferMemory {
                    handle: tmem_gh.raw(),
                    addr: dst_va,
                    size: ByteLen::new(0x1000),
                },
                None,
            )
            .result,
            ResultCode::SUCCESS
        );
    }

    #[test]
    fn create_transfer_memory_validates_range_locks_and_unlocks_on_close() {
        use crate::memory_types::MemoryAttribute;
        use crate::page_table::{HOS_REGION_ALIGNMENT, ZeroedPhysicalReceipt};
        use viberden_memory_model::KernelZeroKind;
        use viberden_types::GuestPAddr;

        let (mut k, main_t) = make_kernel(PlatformFacts::SWITCH1, DramLayout::Gb4);
        let heap_va = k.page_table().heap_region().start;
        let growth = k
            .dispatch_svc(
                main_t,
                SvcRequest::SetHeapSize {
                    size: ByteLen::new(HOS_REGION_ALIGNMENT),
                },
                None,
            )
            .effect;
        let SvcEffect::HeapGrowthRequired { target_size, .. } = growth else {
            panic!("expected HeapGrowthRequired");
        };
        let mut paddr_cursor = 0x8000_0000_u64;
        let resv = k
            .page_table_mut()
            .begin_heap_growth(target_size, |delta| {
                let p = GuestPAddr::new(paddr_cursor);
                paddr_cursor = paddr_cursor.saturating_add(delta.get());
                Some(p)
            })
            .unwrap();
        let receipt = ZeroedPhysicalReceipt {
            paddr: resv.inner.paddr,
            len: resv.inner.len,
            kind: KernelZeroKind::HeapGrowthZero,
        };
        let (_, commit_batch) = k
            .page_table_mut()
            .commit_heap_growth(resv, receipt)
            .unwrap();
        k.published_page_table_mut()
            .apply_batch(&commit_batch)
            .unwrap();

        // Validation order: unaligned addr, zero/unaligned size, overflow/limit.
        assert_eq!(
            k.dispatch_svc(
                main_t,
                SvcRequest::CreateTransferMemory {
                    addr: GuestVAddr::new(heap_va.get() + 0x100),
                    size: ByteLen::new(0x1000),
                    permission: MemoryPermission::READ,
                },
                None,
            )
            .result,
            ResultCode::KERNEL_INVALID_ADDRESS
        );
        assert_eq!(
            k.dispatch_svc(
                main_t,
                SvcRequest::CreateTransferMemory {
                    addr: heap_va,
                    size: ByteLen::ZERO,
                    permission: MemoryPermission::READ,
                },
                None,
            )
            .result,
            ResultCode::KERNEL_INVALID_SIZE
        );
        assert_eq!(
            k.dispatch_svc(
                main_t,
                SvcRequest::CreateTransferMemory {
                    addr: heap_va,
                    size: ByteLen::new(0x1800),
                    permission: MemoryPermission::READ,
                },
                None,
            )
            .result,
            ResultCode::KERNEL_INVALID_SIZE
        );
        assert_eq!(
            k.dispatch_svc(
                main_t,
                SvcRequest::CreateTransferMemory {
                    addr: GuestVAddr::new(u64::MAX - 0xFFF),
                    size: ByteLen::new(0x2000),
                    permission: MemoryPermission::READ,
                },
                None,
            )
            .result,
            ResultCode::KERNEL_INVALID_CURRENT_MEMORY
        );

        // Creating TransferMemory locks the source range and applies READ permission.
        let create_resp = k.dispatch_svc(
            main_t,
            SvcRequest::CreateTransferMemory {
                addr: heap_va,
                size: ByteLen::new(0x2000),
                permission: MemoryPermission::READ,
            },
            None,
        );
        assert_eq!(create_resp.result, ResultCode::SUCCESS);
        let SvcPayload::Handle(tmem_gh) = create_resp.payload else {
            panic!("expected transfer memory handle");
        };
        let (locked_info, _) = k.page_table().query_memory(heap_va);
        assert_eq!(locked_info.attribute, MemoryAttribute::LOCKED);
        assert_eq!(locked_info.permission, MemoryPermission::READ);

        // SetHeapSize shrink is blocked while TransferMemory holds LOCKED on the range.
        assert_eq!(
            k.dispatch_svc(
                main_t,
                SvcRequest::SetHeapSize {
                    size: ByteLen::ZERO,
                },
                None,
            )
            .result,
            ResultCode::KERNEL_INVALID_CURRENT_MEMORY
        );

        // Closing the TransferMemory handle unlocks the source range and restores READ_WRITE.
        let close_resp = k.dispatch_svc(
            main_t,
            SvcRequest::CloseHandle {
                handle: tmem_gh.raw(),
            },
            None,
        );
        assert_eq!(close_resp.result, ResultCode::SUCCESS);
        let (unlocked_info, _) = k.page_table().query_memory(heap_va);
        assert_eq!(unlocked_info.attribute, MemoryAttribute::NONE);
        assert_eq!(unlocked_info.permission, MemoryPermission::READ_WRITE);

        // SetHeapSize shrink now succeeds cleanly.
        assert_eq!(
            k.dispatch_svc(
                main_t,
                SvcRequest::SetHeapSize {
                    size: ByteLen::ZERO,
                },
                None,
            )
            .result,
            ResultCode::SUCCESS
        );
    }

    #[test]
    fn map_physical_memory_validates_align_size_overflow_before_system_resource_check() {
        let (mut k, main_t) = make_kernel(PlatformFacts::SWITCH1, DramLayout::Gb4);
        assert_eq!(k.system_resource_size(), 0);
        let alias_va = k.page_table().alias_region().start;

        // Unaligned addr -> KERNEL_INVALID_ADDRESS even when system_resource_size == 0.
        assert_eq!(
            k.dispatch_svc(
                main_t,
                SvcRequest::MapPhysicalMemory {
                    addr: GuestVAddr::new(alias_va.get() + 4),
                    size: ByteLen::new(0x1000),
                },
                None,
            )
            .result,
            ResultCode::KERNEL_INVALID_ADDRESS
        );
        // Zero / unaligned size -> KERNEL_INVALID_SIZE even when system_resource_size == 0.
        assert_eq!(
            k.dispatch_svc(
                main_t,
                SvcRequest::MapPhysicalMemory {
                    addr: alias_va,
                    size: ByteLen::ZERO,
                },
                None,
            )
            .result,
            ResultCode::KERNEL_INVALID_SIZE
        );
        // Overflow -> KERNEL_INVALID_MEMORY_REGION even when system_resource_size == 0.
        assert_eq!(
            k.dispatch_svc(
                main_t,
                SvcRequest::MapPhysicalMemory {
                    addr: GuestVAddr::new(u64::MAX - 0xFFF),
                    size: ByteLen::new(0x2000),
                },
                None,
            )
            .result,
            ResultCode::KERNEL_INVALID_MEMORY_REGION
        );
        // Valid align/size/range with system_resource_size == 0 -> KERNEL_INVALID_STATE.
        assert_eq!(
            k.dispatch_svc(
                main_t,
                SvcRequest::MapPhysicalMemory {
                    addr: alias_va,
                    size: ByteLen::new(0x1000),
                },
                None,
            )
            .result,
            ResultCode::KERNEL_INVALID_STATE
        );
    }

    #[test]
    fn svc_0x80_set_gpu_memory_attribute_switch2_and_switch1_gating() {
        use crate::memory_types::MemoryAttribute;

        // Switch 1 rejects SVC 0x80 fail-closed with KERNEL_NOT_IMPLEMENTED.
        let (mut k1, main_t1) = make_kernel(PlatformFacts::SWITCH1, DramLayout::Gb4);
        assert_eq!(
            k1.dispatch_svc(
                main_t1,
                SvcRequest::SetGpuMemoryAttribute {
                    addr: GuestVAddr::new(0x1_0000_0000),
                    size: ByteLen::new(0x1000),
                    mask: MemoryAttribute::GPU_ACCESSIBLE,
                    value: MemoryAttribute::GPU_ACCESSIBLE,
                },
                None,
            )
            .result,
            ResultCode::KERNEL_NOT_IMPLEMENTED
        );

        // Switch 2 sets and clears GPU_ACCESSIBLE on mapped heap pages and rejects bad inputs.
        let (mut k2, main_t2) = make_kernel(PlatformFacts::SWITCH2, DramLayout::Gb12);
        let heap_base = k2.page_table().heap_region().start;
        let resv = k2
            .page_table_mut()
            .begin_heap_growth(ByteLen::new(0x20_0000), |_| {
                Some(viberden_types::GuestPAddr::new(0x8000_0000))
            })
            .unwrap();
        let receipt = crate::page_table::ZeroedPhysicalReceipt {
            paddr: resv.inner.paddr,
            len: resv.inner.len,
            kind: viberden_memory_model::KernelZeroKind::HeapGrowthZero,
        };
        k2.page_table_mut()
            .commit_heap_growth(resv, receipt)
            .unwrap();

        // Invalid mask (does not include GPU_ACCESSIBLE) -> KERNEL_INVALID_COMBINATION.
        assert_eq!(
            k2.dispatch_svc(
                main_t2,
                SvcRequest::SetGpuMemoryAttribute {
                    addr: heap_base,
                    size: ByteLen::new(0x4000),
                    mask: MemoryAttribute::from_raw(0x08),
                    value: MemoryAttribute::from_raw(0x08),
                },
                None,
            )
            .result,
            ResultCode::KERNEL_INVALID_COMBINATION
        );
        // Unaligned addr -> KERNEL_INVALID_ADDRESS.
        assert_eq!(
            k2.dispatch_svc(
                main_t2,
                SvcRequest::SetGpuMemoryAttribute {
                    addr: GuestVAddr::new(heap_base.get() + 0x100),
                    size: ByteLen::new(0x1000),
                    mask: MemoryAttribute::GPU_ACCESSIBLE,
                    value: MemoryAttribute::GPU_ACCESSIBLE,
                },
                None,
            )
            .result,
            ResultCode::KERNEL_INVALID_ADDRESS
        );
        // Zero size -> KERNEL_INVALID_SIZE.
        assert_eq!(
            k2.dispatch_svc(
                main_t2,
                SvcRequest::SetGpuMemoryAttribute {
                    addr: heap_base,
                    size: ByteLen::ZERO,
                    mask: MemoryAttribute::GPU_ACCESSIBLE,
                    value: MemoryAttribute::GPU_ACCESSIBLE,
                },
                None,
            )
            .result,
            ResultCode::KERNEL_INVALID_SIZE
        );

        // Set GPU_ACCESSIBLE on first 0x4000 bytes.
        assert_eq!(
            k2.dispatch_svc(
                main_t2,
                SvcRequest::SetGpuMemoryAttribute {
                    addr: heap_base,
                    size: ByteLen::new(0x4000),
                    mask: MemoryAttribute::GPU_ACCESSIBLE,
                    value: MemoryAttribute::GPU_ACCESSIBLE,
                },
                None,
            )
            .result,
            ResultCode::SUCCESS
        );
        let (info, _) = k2.page_table().query_memory(heap_base);
        assert!(info.attribute.contains(MemoryAttribute::GPU_ACCESSIBLE));
        let (tail_info, _) = k2
            .page_table()
            .query_memory(GuestVAddr::new(heap_base.get() + 0x4000));
        assert!(
            !tail_info
                .attribute
                .contains(MemoryAttribute::GPU_ACCESSIBLE)
        );

        // Clear GPU_ACCESSIBLE back off.
        assert_eq!(
            k2.dispatch_svc(
                main_t2,
                SvcRequest::SetGpuMemoryAttribute {
                    addr: heap_base,
                    size: ByteLen::new(0x4000),
                    mask: MemoryAttribute::GPU_ACCESSIBLE,
                    value: MemoryAttribute::NONE,
                },
                None,
            )
            .result,
            ResultCode::SUCCESS
        );
        let (cleared_info, _) = k2.page_table().query_memory(heap_base);
        assert!(
            !cleared_info
                .attribute
                .contains(MemoryAttribute::GPU_ACCESSIBLE)
        );
    }

    #[test]
    fn switch2_six_cores_and_31_25_mhz_clock() {
        use crate::handle_table::PSEUDO_HANDLE_CURRENT_PROCESS;

        let (mut k, main_t) = make_kernel(PlatformFacts::SWITCH2, DramLayout::Gb12);
        assert_eq!(k.scheduler().core_count(), 6);
        assert_eq!(k.platform().cntfrq_hz, 31_250_000);

        // InfoType::CoreMask reports 6 cores (0x3F).
        let core_mask_resp = k.dispatch_svc(
            main_t,
            SvcRequest::GetInfo {
                info_type: InfoType::CoreMask as u32,
                handle: PSEUDO_HANDLE_CURRENT_PROCESS,
                info_sub_id: 0,
            },
            None,
        );
        assert_eq!(core_mask_resp.result, ResultCode::SUCCESS);
        assert_eq!(core_mask_resp.payload, SvcPayload::U64(0x3F));

        // CreateThread accepts cores 0..=5 and rejects core 6.
        let mut last_thread_handle = 0u32;
        for core in 0..6_i32 {
            let resp = k.dispatch_svc(
                main_t,
                SvcRequest::CreateThread(ThreadCreateParams {
                    entry: GuestVAddr::new(0x0800_1000),
                    arg: 0,
                    stack_top: GuestVAddr::new(0x0900_0000),
                    tls_addr: GuestVAddr::new(0x0A00_0000),
                    priority: 44,
                    ideal_core: core,
                    affinity_mask: 0,
                }),
                None,
            );
            assert_eq!(resp.result, ResultCode::SUCCESS, "core {core} failed");
            let SvcPayload::Handle(gh) = resp.payload else {
                panic!("expected handle");
            };
            last_thread_handle = gh.raw();
        }
        assert_eq!(
            k.dispatch_svc(
                main_t,
                SvcRequest::CreateThread(ThreadCreateParams {
                    entry: GuestVAddr::new(0x0800_1000),
                    arg: 0,
                    stack_top: GuestVAddr::new(0x0900_0000),
                    tls_addr: GuestVAddr::new(0x0A00_0000),
                    priority: 44,
                    ideal_core: 6,
                    affinity_mask: 0,
                }),
                None,
            )
            .result,
            ResultCode::KERNEL_INVALID_CORE_ID
        );

        // SetThreadCoreMask allows mask 0x3F and core 5, rejects bit 6 (0x40).
        assert_eq!(
            k.dispatch_svc(
                main_t,
                SvcRequest::SetThreadCoreMask {
                    handle: last_thread_handle,
                    ideal_core: 5,
                    affinity_mask: 0x3F,
                },
                None,
            )
            .result,
            ResultCode::SUCCESS
        );
        assert_eq!(
            k.dispatch_svc(
                main_t,
                SvcRequest::SetThreadCoreMask {
                    handle: last_thread_handle,
                    ideal_core: 6,
                    affinity_mask: 0x40,
                },
                None,
            )
            .result,
            ResultCode::KERNEL_INVALID_CORE_ID
        );

        // GetSystemTick advances natively at 31.25 MHz and conversion matches guest_clock.h.
        k.advance_ticks(31_250_000);
        let tick_resp = k.dispatch_svc(main_t, SvcRequest::GetSystemTick, None);
        assert_eq!(tick_resp.result, ResultCode::SUCCESS);
        assert_eq!(tick_resp.payload, SvcPayload::U64(31_250_000));
        assert_eq!(
            super::convert_19_2mhz_ticks_to_platform(19_200_000, PlatformFacts::SWITCH2),
            31_250_000
        );
        assert_eq!(
            super::convert_19_2mhz_ticks_to_platform(19_200_000, PlatformFacts::SWITCH1),
            19_200_000
        );
    }
}
