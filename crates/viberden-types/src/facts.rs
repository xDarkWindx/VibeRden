//! Separated typed facts (`docs/architecture.md` §4.1–§4.3) and serial sequence arithmetic.
//!
//! No two distinct facts share a generic "version" integer: bytes, mappings, descriptor views,
//! guest command work order, dependency tickets, physical GPU fences, cross-thread publications,
//! Vulkan GC lifetimes, invalidation events, and host/device visibility each carry their own type.

use std::fmt;

/// Ownership role of any host-side object relative to guest RAM (`docs/architecture.md` §4.1).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum HostRole {
    /// Discardable copy of bytes whose authoritative truth lives in guest RAM.
    Cache,
    /// Holds GPU-written data not yet landed back into guest RAM; requires a readback path.
    Producer,
}

/// Target console platform derived from the loaded title (`docs/architecture.md` §6.3, D3).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, viberden_state::SaveState)]
pub enum Platform {
    /// Nintendo Switch 1 (64-bit bring-up scaffold).
    Switch1,
    /// Nintendo Switch 2 / NX2 (primary target).
    Switch2,
}

/// 64-bit HOS title / program identifier.
#[repr(transparent)]
#[derive(
    Debug, Default, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, viberden_state::SaveState,
)]
pub struct TitleId(u64);

impl TitleId {
    /// Wraps a raw 64-bit title ID.
    #[must_use]
    pub const fn new(raw: u64) -> Self {
        Self(raw)
    }

    /// Returns the raw 64-bit title ID.
    #[must_use]
    pub const fn get(self) -> u64 {
        self.0
    }
}

impl fmt::Display for TitleId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{:016X}", self.0)
    }
}

/// Distinct writer identity for per-writer `CpuWriteLog` queues (`docs/architecture.md` §7.2, §8.2.1).
///
/// Separates guest CPU cores from HLE service writers so neither shares a lock-free queue.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, viberden_state::SaveState)]
pub enum WriterId {
    /// Guest virtual CPU core (`0..4` on Switch 1, `0..6` on Switch 2).
    CpuCore(u8),
    /// Host-side HLE service / kernel writer.
    HleService(u16),
}

macro_rules! define_u64_fact {
    ($(#[$meta:meta])* $name:ident) => {
        $(#[$meta])*
        #[repr(transparent)]
        #[derive(Debug, Default, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
        #[derive(viberden_state::SaveState)]
        pub struct $name(u64);

        impl $name {
            /// Initial zero value.
            pub const ZERO: Self = Self(0);

            /// Wraps a raw monotonic `u64` sequence/epoch value.
            #[must_use]
            pub const fn new(raw: u64) -> Self {
                Self(raw)
            }

            /// Returns the raw `u64` value.
            #[must_use]
            pub const fn get(self) -> u64 {
                self.0
            }

            /// Advances by 1 without silent wraparound.
            #[must_use]
            pub const fn checked_next(self) -> Option<Self> {
                match self.0.checked_add(1) {
                    Some(next) => Some(Self(next)),
                    None => None,
                }
            }
        }
    };
}

define_u64_fact!(
    /// Fact 1: byte content mutation epoch for a memory range or resource.
    ContentEpoch
);

define_u64_fact!(
    /// Fact 2: address-space mapping epoch (`GpuVAddr`/`GuestVAddr` → `GuestPAddr`).
    MappingEpoch
);

define_u64_fact!(
    /// Fact 3: TIC/TSC descriptor or `VkImageView`/`VkSampler` view revision.
    ViewGen
);

define_u64_fact!(
    /// Fact 4: monotonic session-global GPU work order position across all channels/producers.
    WorkSeq
);

define_u64_fact!(
    /// Fact 6: physical Vulkan host-GPU submission completion timeline value.
    GpuFenceSeq
);

define_u64_fact!(
    /// Fact 7: cross-thread publication / snapshot sequence (`Release` write / `Acquire` read).
    PublishSeq
);

define_u64_fact!(
    /// Fact 8: Vulkan garbage-collector lifetime retention epoch.
    GpuLifetimeEpoch
);

define_u64_fact!(
    /// Monotonic sequence number for [`InvalidationEvent`] (Fact 9).
    InvalidationSeq
);

define_u64_fact!(
    /// Monotonic guest frame identifier flowing from `BeginFrame` through `Present` (§8.6.3).
    FrameId
);

/// Kind of logical GPU/kernel synchronization dependency (Fact 5).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum DepKind {
    /// Host1x syncpoint threshold.
    Syncpoint,
    /// Guest GPU semaphore release at a watched address/slot.
    Semaphore,
    /// Explicit logical barrier between ordered GPU operations.
    Barrier,
}

/// Fact 5: named dependency condition that a wait can target without global drains.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct DepTicket {
    /// Kind of dependency primitive.
    pub kind: DepKind,
    /// Identifier of the syncpoint, semaphore slot, or barrier domain.
    pub id: u32,
    /// Target value or sequence that satisfies the dependency.
    pub value: u64,
}

/// Reason why a cached or host-owned resource was invalidated or discarded (Fact 9).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum InvalidationReason {
    /// Guest CPU or HLE wrote into the backing range.
    CpuWrite,
    /// Backing guest/GPU address range was unmapped or remapped.
    Unmap,
    /// Incompatible format/layout reinterpretation over the same physical range.
    FormatMismatch,
    /// Replaced by a newer overlapping resource.
    OverlapReplace,
    /// Discarded under an explicit, declared mitigation policy.
    PolicyMitigation,
    /// Session shutdown / reset teardown.
    SessionShutdown,
}

/// Fact 9: sequenced invalidation/discard record with explicit reason.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct InvalidationEvent {
    /// Monotonic invalidation sequence number.
    pub seq: InvalidationSeq,
    /// Why the invalidation or discard occurred.
    pub reason: InvalidationReason,
}

/// Fact 10: where the newest authoritative bytes of a resource currently reside.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum VisibilityState {
    /// Guest RAM holds the newest bytes.
    GuestAuthoritative,
    /// Device (GPU) holds newer writes not yet scheduled for readback.
    DeviceDirty,
    /// A GPU → host readback is in flight and completes at the given [`GpuFenceSeq`].
    ReadbackInFlight(GpuFenceSeq),
    /// Readback bytes have reached host staging memory and await safe landing into guest RAM.
    HostStaged,
}

/// 32-bit serial sequence number using RFC 1982 modular comparison (`docs/architecture.md` §4.3).
///
/// Only for compact per-page stamps truncated to 32 bits; full 64-bit facts above never truncate.
/// Two values are unambiguously ordered while their forward distance is `< 2^31` (`1..=i32::MAX`).
/// The exact half-space distance `2^31` (`0x8000_0000`) is ambiguous and returns `false` from
/// [`Self::is_after`] and `None` from [`Self::checked_distance`].
#[repr(transparent)]
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Hash, viberden_state::SaveState)]
pub struct SerialU32(u32);

impl SerialU32 {
    /// Zero serial stamp.
    pub const ZERO: Self = Self(0);

    /// Wraps a raw 32-bit serial counter.
    #[must_use]
    pub const fn new(raw: u32) -> Self {
        Self(raw)
    }

    /// Returns the raw `u32` value.
    #[must_use]
    pub const fn get(self) -> u32 {
        self.0
    }

    /// Advances by 1 modulo `2^32`.
    #[must_use]
    pub const fn wrapping_next(self) -> Self {
        Self(self.0.wrapping_add(1))
    }

    /// Returns the signed distance `self - other` in `-(2^31 - 1)..=(2^31 - 1)`, or `None` when
    /// the two stamps sit exactly `2^31` apart (ambiguous half-space boundary).
    #[must_use]
    pub const fn checked_distance(self, other: Self) -> Option<i32> {
        let raw_diff = self.0.wrapping_sub(other.0);
        if raw_diff == 0x8000_0000 {
            return None;
        }
        Some(i32::from_ne_bytes(raw_diff.to_ne_bytes()))
    }

    /// Returns `true` iff `self` is strictly ahead of `other` within the serial window `< 2^31`.
    #[must_use]
    pub const fn is_after(self, other: Self) -> bool {
        match self.checked_distance(other) {
            Some(d) => d > 0,
            None => false,
        }
    }

    /// Returns `true` iff `self == other` or `self` is ahead of `other` within `< 2^31`.
    #[must_use]
    pub const fn is_at_least(self, other: Self) -> bool {
        self.0 == other.0 || self.is_after(other)
    }
}

#[cfg(test)]
mod tests {
    use super::{
        ContentEpoch, DepKind, DepTicket, FrameId, GpuFenceSeq, GpuLifetimeEpoch, HostRole,
        InvalidationEvent, InvalidationReason, InvalidationSeq, MappingEpoch, Platform, PublishSeq,
        SerialU32, TitleId, ViewGen, VisibilityState, WorkSeq, WriterId,
    };

    #[test]
    fn monotonic_u64_facts_advance_and_refuse_silent_wrap() {
        assert_eq!(
            ContentEpoch::ZERO.checked_next(),
            Some(ContentEpoch::new(1))
        );
        assert_eq!(ContentEpoch::new(u64::MAX).checked_next(), None);
        assert_eq!(
            MappingEpoch::new(4).checked_next().map(MappingEpoch::get),
            Some(5)
        );
        assert_eq!(ViewGen::new(10).checked_next().map(ViewGen::get), Some(11));
        assert_eq!(WorkSeq::new(99).checked_next().map(WorkSeq::get), Some(100));
        assert_eq!(
            GpuFenceSeq::new(1).checked_next().map(GpuFenceSeq::get),
            Some(2)
        );
        assert_eq!(
            PublishSeq::new(2).checked_next().map(PublishSeq::get),
            Some(3)
        );
        assert_eq!(
            GpuLifetimeEpoch::new(7)
                .checked_next()
                .map(GpuLifetimeEpoch::get),
            Some(8)
        );
        assert_eq!(
            InvalidationSeq::new(3)
                .checked_next()
                .map(InvalidationSeq::get),
            Some(4)
        );
        assert_eq!(FrameId::new(59).checked_next().map(FrameId::get), Some(60));
    }

    #[test]
    fn composite_facts_and_title_id_preserve_distinct_semantics() {
        let title = TitleId::new(0x0400_4860_24DE_C000);
        assert_eq!(title.get(), 0x0400_4860_24DE_C000);
        assert_eq!(title.to_string(), "0400486024DEC000");

        let ticket = DepTicket {
            kind: DepKind::Syncpoint,
            id: 12,
            value: 45,
        };
        assert_eq!(ticket.kind, DepKind::Syncpoint);
        assert_ne!(
            ticket,
            DepTicket {
                kind: DepKind::Semaphore,
                id: 12,
                value: 45,
            }
        );

        let ev = InvalidationEvent {
            seq: InvalidationSeq::new(1),
            reason: InvalidationReason::CpuWrite,
        };
        assert_eq!(ev.reason, InvalidationReason::CpuWrite);

        assert_ne!(HostRole::Cache, HostRole::Producer);
        assert_ne!(Platform::Switch1, Platform::Switch2);
        assert_ne!(WriterId::CpuCore(0), WriterId::HleService(0));
        assert_eq!(
            VisibilityState::ReadbackInFlight(GpuFenceSeq::new(9)),
            VisibilityState::ReadbackInFlight(GpuFenceSeq::new(9))
        );
        assert_ne!(
            VisibilityState::GuestAuthoritative,
            VisibilityState::DeviceDirty
        );
    }

    #[test]
    fn serial_u32_orders_across_wraparound_and_flags_half_space_ambiguity() {
        let before_wrap = SerialU32::new(u32::MAX - 2);
        assert_eq!(SerialU32::ZERO.wrapping_next(), SerialU32::new(1));
        assert_eq!(before_wrap.wrapping_next(), SerialU32::new(u32::MAX - 1));
        let at_max = SerialU32::new(u32::MAX);
        let wrapped = at_max.wrapping_next();
        assert_eq!(wrapped, SerialU32::ZERO);
        assert_eq!(wrapped.get(), 0);

        let after_wrap = SerialU32::new(5);
        assert_eq!(after_wrap.get(), 5);
        assert!(at_max.is_after(before_wrap));
        assert!(wrapped.is_after(at_max));
        assert!(after_wrap.is_after(before_wrap));
        assert!(!before_wrap.is_after(after_wrap));
        assert_eq!(after_wrap.checked_distance(before_wrap), Some(8));
        assert_eq!(before_wrap.checked_distance(after_wrap), Some(-8));

        // Equality and at-least semantics.
        assert!(!after_wrap.is_after(after_wrap));
        assert!(after_wrap.is_at_least(after_wrap));
        assert!(after_wrap.is_at_least(before_wrap));
        assert!(!before_wrap.is_at_least(after_wrap));

        // Exact half-space (2^31) is ambiguous in both directions.
        let zero = SerialU32::ZERO;
        let half = SerialU32::new(0x8000_0000);
        assert_eq!(half.checked_distance(zero), None);
        assert_eq!(zero.checked_distance(half), None);
        assert!(!half.is_after(zero));
        assert!(!zero.is_after(half));
        assert!(!half.is_at_least(zero));

        // One step below half-space is still unambiguously ahead.
        let max_ahead = SerialU32::new(0x7FFF_FFFF);
        assert_eq!(max_ahead.checked_distance(zero), Some(i32::MAX));
        assert!(max_ahead.is_after(zero));
        assert!(!zero.is_after(max_ahead));
    }
}
