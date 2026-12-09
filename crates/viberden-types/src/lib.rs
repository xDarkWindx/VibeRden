#![forbid(unsafe_code)]

//! Foundational pure domain types for VibeRden (Layer 1).
//!
//! Contains:
//! - Distinct address spaces (`GuestVAddr`, `GuestPAddr`, `DeviceAddr`, `GpuVAddr`), units
//!   (`ByteLen`, `WordCount`, `PageIndex`, `HostPageSize`, `HostPageIndex`), and [`SpanSegment`].
//! - Separated typed facts (`ContentEpoch`, `MappingEpoch`, `ViewGen`, `WorkSeq`, `DepTicket`,
//!   `GpuFenceSeq`, `PublishSeq`, `GpuLifetimeEpoch`, `InvalidationEvent`, `VisibilityState`),
//!   [`HostRole`], [`Platform`], [`TitleId`], [`WriterId`], [`FrameId`], and [`SerialU32`].
//! - [`CachePadded`] for false-sharing isolation without hardcoded alignment literals.

pub mod addr;
pub mod cache_padded;
pub mod facts;

pub use addr::{
    ByteLen, DeviceAddr, GUEST_PAGE_MASK, GUEST_PAGE_SHIFT, GUEST_PAGE_SIZE, GpuVAddr, GuestPAddr,
    GuestVAddr, HostPageIndex, HostPageSize, PageIndex, SpanSegment, WORD_BYTES, WordCount,
};
pub use cache_padded::CachePadded;
pub use facts::{
    ContentEpoch, DepKind, DepTicket, FrameId, GpuFenceSeq, GpuLifetimeEpoch, HostRole,
    InvalidationEvent, InvalidationReason, InvalidationSeq, MappingEpoch, Platform, PublishSeq,
    SerialU32, TitleId, ViewGen, VisibilityState, WorkSeq, WriterId,
};
