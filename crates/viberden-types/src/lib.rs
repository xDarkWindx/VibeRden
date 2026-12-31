#![forbid(unsafe_code)]

//! Foundational pure domain types for VibeRden (Layer 1).
//!
//! Contains:
//! - Distinct address spaces (`GuestVAddr`, `GuestPAddr`, `DeviceAddr`, `GpuVAddr`), units
//!   (`ByteLen`, `WordCount`, `PageIndex`, `HostPageSize`, `HostPageIndex`), and [`SpanSegment`].
//! - Separated typed facts (`ContentEpoch`, `MappingEpoch`, `ViewGen`, `WorkSeq`, `DepTicket`,
//!   `GpuFenceSeq`, `PublishSeq`, `GpuLifetimeEpoch`, `InvalidationEvent`, `VisibilityState`),
//!   [`HostRole`], [`Platform`], [`TitleId`], [`WriterId`], [`FrameId`], and [`SerialU32`].
//! - [`Handle<D>`] (8-byte generational handles for all 9 resource domains) and bounded
//!   [`SlotMap<D, T>`] with non-wrapping retirement and `ControlFlow` scans.
//! - [`CachePadded`] for false-sharing isolation without hardcoded alignment literals.
//! - Pure AArch64 CPU contract types ([`cpu`]): [`CpuContext`], [`Pstate`], [`Fpcr`], [`Fpsr`],
//!   [`InterruptMask`], [`ActiveInterrupts`], [`CpuMemoryFault`], [`HaltReason`],
//!   [`CpuInterruptController`], [`CpuInterruptHandle`], [`InterruptWake`],
//!   [`InterruptControlError`], [`CpuStateError`], [`CpuControlError`], [`CpuCore`], [`CpuEnv`],
//!   [`DataCacheOp`], and [`InstructionCacheOp`].

pub mod addr;
pub mod cache_padded;
pub mod cpu;
pub mod facts;
pub mod handle;

pub use addr::{
    ByteLen, DeviceAddr, GUEST_PAGE_MASK, GUEST_PAGE_SHIFT, GUEST_PAGE_SIZE, GpuVAddr, GuestPAddr,
    GuestVAddr, HostPageIndex, HostPageSize, PageIndex, REGION_WRITE_EPOCH_BYTES,
    REGION_WRITE_EPOCH_PAGE_SHIFT, REGION_WRITE_EPOCH_SHIFT, SUBREGION_ARMED_EPOCH_BYTES,
    SUBREGION_ARMED_EPOCH_PAGE_SHIFT, SUBREGION_ARMED_EPOCH_SHIFT, SpanSegment, WORD_BYTES,
    WordCount,
};
pub use cache_padded::CachePadded;
pub use cpu::{
    A32_EXT_REG_COUNT, A32_GPR_COUNT, ActiveInterrupts, CodeStats, Cpsr, CpuContext, CpuContextA32,
    CpuControlError, CpuCore, CpuCoreA32, CpuEnv, CpuInterruptController, CpuInterruptHandle,
    CpuMemoryFault, CpuStateError, DataCacheOp, FpRoundingMode, Fpcr, Fpscr, Fpsr, GPR_COUNT,
    GuestArch, HaltReason, InstructionCacheOp, InternalFaultKind, InterruptControlError,
    InterruptMask, InterruptWake, JitBlockMapEntry, MemoryAccessKind, MemoryFaultKind, Pstate,
    SIMD_COUNT, u128_from_le_u64_pair, u128_to_le_u64_pair,
};
pub use facts::{
    ContentEpoch, DepKind, DepTicket, FrameId, GpuFenceSeq, GpuLifetimeEpoch, HostRole,
    InvalidationEvent, InvalidationReason, InvalidationSeq, MappingEpoch, Platform, PublishSeq,
    SerialU32, TitleId, ViewGen, VisibilityState, WorkSeq, WriterId,
};
pub use handle::{
    AddressSpaceDomain, AddressSpaceHandle, BufferDomain, BufferHandle, ChannelDomain,
    ChannelHandle, Handle, HandleError, ImageDomain, ImageHandle, ImageViewDomain, ImageViewHandle,
    KernelObjectDomain, KernelObjectHandle, PipelineDomain, PipelineHandle, QueryDomain,
    QueryHandle, SamplerDomain, SamplerHandle, SlotInsertError, SlotMap, SlotMapStats,
};
