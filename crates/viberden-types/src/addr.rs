//! Typed address spaces, length/page units, and segment translations.
//!
//! Enforces `docs/architecture.md` §2, §7.1, and §15:
//! - Guest virtual, guest physical, device (SMMU), and GPU virtual addresses are distinct types.
//! - Byte lengths (`ByteLen`), 32-bit word counts (`WordCount`), guest 4 KiB page indices
//!   (`PageIndex`), and runtime-probed host pages (`HostPageSize` / `HostPageIndex`) cannot be
//!   mixed accidentally.
//! - Translation returns explicit [`SpanSegment`] runs instead of assuming contiguous backing.

use std::fmt;

use crate::facts::MappingEpoch;

/// Log2 of the Nintendo Switch / Switch 2 logical guest page size (4 KiB).
pub const GUEST_PAGE_SHIFT: u32 = 12;

/// Logical guest page size in bytes (4 KiB).
pub const GUEST_PAGE_SIZE: u64 = 1_u64 << GUEST_PAGE_SHIFT;

/// Bitmask for the byte offset within a 4 KiB guest page (`0xFFF`).
pub const GUEST_PAGE_MASK: u64 = GUEST_PAGE_SIZE - 1;

/// Log2 of the physical region write-epoch bucket size (2 MiB = 512 guest 4 KiB pages).
pub const REGION_WRITE_EPOCH_SHIFT: u32 = 21;

/// Physical region write-epoch bucket size in bytes (2 MiB).
pub const REGION_WRITE_EPOCH_BYTES: u64 = 1_u64 << REGION_WRITE_EPOCH_SHIFT;

/// Right-shift converting a 4 KiB [`PageIndex`] into a physical region write-epoch bucket index.
pub const REGION_WRITE_EPOCH_PAGE_SHIFT: u32 = REGION_WRITE_EPOCH_SHIFT - GUEST_PAGE_SHIFT;

/// Log2 of the physical 64 KiB armed-invalidation sub-region size (`16` guest 4 KiB pages).
pub const SUBREGION_ARMED_EPOCH_SHIFT: u32 = 16;

/// Physical 64 KiB armed-invalidation sub-region size in bytes (`64 KiB`).
pub const SUBREGION_ARMED_EPOCH_BYTES: u64 = 1_u64 << SUBREGION_ARMED_EPOCH_SHIFT;

/// Right-shift converting a 4 KiB [`PageIndex`] into a 64 KiB armed-invalidation sub-region index.
pub const SUBREGION_ARMED_EPOCH_PAGE_SHIFT: u32 =
    SUBREGION_ARMED_EPOCH_SHIFT - GUEST_PAGE_SHIFT;

/// Size of a 32-bit command/register word in bytes.
pub const WORD_BYTES: u64 = 4;

/// Byte count, distinct from [`WordCount`] and [`PageIndex`].
#[repr(transparent)]
#[derive(
    Debug, Default, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, viberden_state::SaveState,
)]
pub struct ByteLen(u64);

impl ByteLen {
    /// Zero bytes.
    pub const ZERO: Self = Self(0);

    /// Wraps a raw byte length.
    #[must_use]
    pub const fn new(bytes: u64) -> Self {
        Self(bytes)
    }

    /// Returns the raw byte count.
    #[must_use]
    pub const fn get(self) -> u64 {
        self.0
    }

    /// Returns `true` when the length is zero.
    #[must_use]
    pub const fn is_zero(self) -> bool {
        self.0 == 0
    }

    /// Adds two byte lengths without silent overflow.
    #[must_use]
    pub const fn checked_add(self, rhs: Self) -> Option<Self> {
        match self.0.checked_add(rhs.0) {
            Some(v) => Some(Self(v)),
            None => None,
        }
    }

    /// Subtracts `rhs` without silent underflow.
    #[must_use]
    pub const fn checked_sub(self, rhs: Self) -> Option<Self> {
        match self.0.checked_sub(rhs.0) {
            Some(v) => Some(Self(v)),
            None => None,
        }
    }

    /// Rounds up to the next multiple of `align`. Returns `None` if `align` is not a power of two
    /// or if rounding overflows `u64`.
    #[must_use]
    pub const fn align_up(self, align: u64) -> Option<Self> {
        if !align.is_power_of_two() {
            return None;
        }
        let mask = align.saturating_sub(1);
        match self.0.checked_add(mask) {
            Some(sum) => Some(Self(sum & !mask)),
            None => None,
        }
    }

    /// Returns the number of 4 KiB guest pages needed to cover this byte length (rounding up).
    #[must_use]
    pub const fn guest_page_count_ceil(self) -> Option<u64> {
        match self.align_up(GUEST_PAGE_SIZE) {
            Some(aligned) => Some(aligned.0 >> GUEST_PAGE_SHIFT),
            None => None,
        }
    }

    /// Converts to a 32-bit [`WordCount`] only when the byte length is an exact multiple of 4.
    #[must_use]
    pub const fn to_word_count_exact(self) -> Option<WordCount> {
        if !self.0.is_multiple_of(WORD_BYTES) {
            return None;
        }
        Some(WordCount(self.0 / WORD_BYTES))
    }
}

impl fmt::Display for ByteLen {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{} B", self.0)
    }
}

/// Count of 32-bit words (distinct from [`ByteLen`] to prevent word/byte confusion).
#[repr(transparent)]
#[derive(
    Debug, Default, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, viberden_state::SaveState,
)]
pub struct WordCount(u64);

impl WordCount {
    /// Zero words.
    pub const ZERO: Self = Self(0);

    /// Wraps a raw 32-bit word count.
    #[must_use]
    pub const fn new(words: u64) -> Self {
        Self(words)
    }

    /// Returns the raw word count.
    #[must_use]
    pub const fn get(self) -> u64 {
        self.0
    }

    /// Returns `true` when the word count is zero.
    #[must_use]
    pub const fn is_zero(self) -> bool {
        self.0 == 0
    }

    /// Adds two word counts without silent overflow.
    #[must_use]
    pub const fn checked_add(self, rhs: Self) -> Option<Self> {
        match self.0.checked_add(rhs.0) {
            Some(v) => Some(Self(v)),
            None => None,
        }
    }

    /// Subtracts `rhs` without silent underflow.
    #[must_use]
    pub const fn checked_sub(self, rhs: Self) -> Option<Self> {
        match self.0.checked_sub(rhs.0) {
            Some(v) => Some(Self(v)),
            None => None,
        }
    }

    /// Converts to [`ByteLen`] (`words * 4`), returning `None` on overflow.
    #[must_use]
    pub const fn to_byte_len(self) -> Option<ByteLen> {
        match self.0.checked_mul(WORD_BYTES) {
            Some(bytes) => Some(ByteLen(bytes)),
            None => None,
        }
    }
}

impl fmt::Display for WordCount {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{} words", self.0)
    }
}

/// Logical 4 KiB guest page index (distinct from byte addresses and [`HostPageIndex`]).
#[repr(transparent)]
#[derive(
    Debug, Default, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, viberden_state::SaveState,
)]
pub struct PageIndex(u64);

impl PageIndex {
    /// First guest page (`0`).
    pub const ZERO: Self = Self(0);

    /// Wraps a raw 4 KiB guest page index.
    #[must_use]
    pub const fn new(index: u64) -> Self {
        Self(index)
    }

    /// Returns the raw guest page index.
    #[must_use]
    pub const fn get(self) -> u64 {
        self.0
    }

    /// Adds `delta` pages without silent overflow.
    #[must_use]
    pub const fn checked_add(self, delta: u64) -> Option<Self> {
        match self.0.checked_add(delta) {
            Some(v) => Some(Self(v)),
            None => None,
        }
    }

    /// Subtracts `delta` pages without silent underflow.
    #[must_use]
    pub const fn checked_sub(self, delta: u64) -> Option<Self> {
        match self.0.checked_sub(delta) {
            Some(v) => Some(Self(v)),
            None => None,
        }
    }

    /// Converts a guest physical byte address into its containing 4 KiB page index.
    #[must_use]
    pub const fn from_paddr(addr: GuestPAddr) -> Self {
        Self(addr.0 >> GUEST_PAGE_SHIFT)
    }

    /// Returns the starting [`GuestPAddr`] of this 4 KiB page, or `None` on overflow.
    #[must_use]
    pub const fn base_paddr(self) -> Option<GuestPAddr> {
        match self.0.checked_mul(GUEST_PAGE_SIZE) {
            Some(addr) => Some(GuestPAddr(addr)),
            None => None,
        }
    }
}

/// Index of a host OS protection page whose byte size is probed at runtime via [`HostPageSize`].
#[repr(transparent)]
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct HostPageIndex(u64);

impl HostPageIndex {
    /// First host page (`0`).
    pub const ZERO: Self = Self(0);

    /// Wraps a raw host page index.
    #[must_use]
    pub const fn new(index: u64) -> Self {
        Self(index)
    }

    /// Returns the raw host page index.
    #[must_use]
    pub const fn get(self) -> u64 {
        self.0
    }
}

/// Runtime-probed OS page size (e.g. 4 KiB on Windows/x86, 16 KiB on Android 15+, 64 KiB on ARM64
/// servers). Never hardcoded as a compile-time constant (`docs/architecture.md` §15).
#[repr(transparent)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct HostPageSize(u64);

impl HostPageSize {
    /// Creates a validated host page size. Must be a power of two `>= GUEST_PAGE_SIZE` (4 KiB).
    #[must_use]
    pub const fn new(bytes: u64) -> Option<Self> {
        if bytes >= GUEST_PAGE_SIZE && bytes.is_power_of_two() {
            Some(Self(bytes))
        } else {
            None
        }
    }

    /// Returns the host page size in bytes.
    #[must_use]
    pub const fn get(self) -> u64 {
        self.0
    }

    /// Returns how many logical 4 KiB guest pages fit inside a single host page.
    #[must_use]
    pub const fn guest_pages_per_host_page(self) -> u64 {
        self.0 >> GUEST_PAGE_SHIFT
    }

    /// Returns `true` if `byte_offset` is aligned to this host page size.
    #[must_use]
    pub const fn is_aligned(self, byte_offset: u64) -> bool {
        (byte_offset & self.0.saturating_sub(1)) == 0
    }

    /// Maps a logical 4 KiB [`PageIndex`] to its containing [`HostPageIndex`].
    #[must_use]
    pub const fn host_page_of(self, guest_page: PageIndex) -> HostPageIndex {
        let shift = self.0.trailing_zeros().saturating_sub(GUEST_PAGE_SHIFT);
        HostPageIndex(guest_page.0 >> shift)
    }

    /// Returns the half-open `[start, end)` range of logical 4 KiB [`PageIndex`] values covered by
    /// `host_page`, or `None` if computing the range overflows `u64`.
    #[must_use]
    pub const fn guest_page_range(
        self,
        host_page: HostPageIndex,
    ) -> Option<(PageIndex, PageIndex)> {
        let ratio = self.guest_pages_per_host_page();
        let Some(start) = host_page.0.checked_mul(ratio) else {
            return None;
        };
        let Some(end) = start.checked_add(ratio) else {
            return None;
        };
        Some((PageIndex(start), PageIndex(end)))
    }
}

macro_rules! define_addr_type {
    ($(#[$meta:meta])* $name:ident) => {
        $(#[$meta])*
        #[repr(transparent)]
        #[derive(Debug, Default, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
        #[derive(viberden_state::SaveState)]
        pub struct $name(u64);

        impl $name {
            /// Null / zero address.
            pub const ZERO: Self = Self(0);

            /// Wraps a raw 64-bit address value.
            #[must_use]
            pub const fn new(raw: u64) -> Self {
                Self(raw)
            }

            /// Returns the raw 64-bit address value.
            #[must_use]
            pub const fn get(self) -> u64 {
                self.0
            }

            /// Returns `true` when the address is zero.
            #[must_use]
            pub const fn is_null(self) -> bool {
                self.0 == 0
            }

            /// Advances the address by `offset` bytes without silent overflow.
            #[must_use]
            pub const fn checked_add(self, offset: ByteLen) -> Option<Self> {
                match self.0.checked_add(offset.0) {
                    Some(v) => Some(Self(v)),
                    None => None,
                }
            }

            /// Moves the address backwards by `offset` bytes without silent underflow.
            #[must_use]
            pub const fn checked_sub(self, offset: ByteLen) -> Option<Self> {
                match self.0.checked_sub(offset.0) {
                    Some(v) => Some(Self(v)),
                    None => None,
                }
            }

            /// Returns the byte distance `self - earlier`, or `None` if `self < earlier`.
            #[must_use]
            pub const fn checked_diff(self, earlier: Self) -> Option<ByteLen> {
                match self.0.checked_sub(earlier.0) {
                    Some(diff) => Some(ByteLen(diff)),
                    None => None,
                }
            }

            /// Returns `true` if `align` is a power of two and `self` is aligned to it.
            #[must_use]
            pub const fn is_aligned(self, align: u64) -> bool {
                align.is_power_of_two() && (self.0 & align.saturating_sub(1)) == 0
            }

            /// Rounds down to the nearest multiple of `align` (must be a power of two).
            #[must_use]
            pub const fn align_down(self, align: u64) -> Option<Self> {
                if !align.is_power_of_two() {
                    return None;
                }
                Some(Self(self.0 & !align.saturating_sub(1)))
            }

            /// Rounds up to the nearest multiple of `align` (must be a power of two).
            #[must_use]
            pub const fn align_up(self, align: u64) -> Option<Self> {
                if !align.is_power_of_two() {
                    return None;
                }
                let mask = align.saturating_sub(1);
                match self.0.checked_add(mask) {
                    Some(sum) => Some(Self(sum & !mask)),
                    None => None,
                }
            }
        }

        impl fmt::Display for $name {
            fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                write!(f, "0x{:016x}", self.0)
            }
        }
    };
}

define_addr_type!(
    /// Guest process virtual address (39-bit or 48-bit HOS virtual address space).
    GuestVAddr
);

define_addr_type!(
    /// Linear byte offset within the session's guest physical RAM (`DeviceMemory`).
    GuestPAddr
);

define_addr_type!(
    /// SMMU / Host1x device address space.
    DeviceAddr
);

define_addr_type!(
    /// Per-`AddressSpaceHandle` GPU virtual address (40-bit GMMU).
    GpuVAddr
);

impl GuestPAddr {
    /// Returns the 4 KiB logical [`PageIndex`] containing this physical address.
    #[must_use]
    pub const fn page_index(self) -> PageIndex {
        PageIndex::from_paddr(self)
    }

    /// Returns the byte offset (`0..4096`) inside the containing 4 KiB guest page.
    #[must_use]
    pub const fn page_offset(self) -> u32 {
        (self.0 & GUEST_PAGE_MASK) as u32
    }
}

/// One contiguous physical segment returned by `AddressSpace::translate_span` (`docs/architecture.md` §7.1).
///
/// Operations must consume the exact validated segments rather than assuming `(GpuVAddr, len)` maps
/// to a single contiguous physical range or re-translating after a wait.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum SpanSegment {
    /// Mapped physical run tagged with the [`MappingEpoch`] observed when translated.
    Mapped {
        /// Starting physical address in guest RAM.
        paddr: GuestPAddr,
        /// Contiguous mapped byte length.
        len: ByteLen,
        /// Address-space mapping epoch active when this segment was produced.
        epoch: MappingEpoch,
    },
    /// Unmapped or sparse hole of `len` bytes.
    Unmapped {
        /// Contiguous unmapped byte length.
        len: ByteLen,
    },
}

impl SpanSegment {
    /// Returns the byte length of this segment (mapped or unmapped).
    #[must_use]
    pub const fn len(self) -> ByteLen {
        match self {
            Self::Mapped { len, .. } | Self::Unmapped { len } => len,
        }
    }

    /// Returns `true` when the segment has zero length.
    #[must_use]
    pub const fn is_empty(self) -> bool {
        self.len().is_zero()
    }

    /// Returns `true` for [`SpanSegment::Mapped`] and `false` for [`SpanSegment::Unmapped`].
    #[must_use]
    pub const fn is_mapped(self) -> bool {
        matches!(self, Self::Mapped { .. })
    }
}

#[cfg(test)]
mod tests {
    use super::{
        ByteLen, DeviceAddr, GUEST_PAGE_MASK, GUEST_PAGE_SHIFT, GUEST_PAGE_SIZE, GpuVAddr,
        GuestPAddr, GuestVAddr, HostPageIndex, HostPageSize, PageIndex, SpanSegment, WordCount,
    };
    use crate::facts::MappingEpoch;

    #[test]
    fn byte_len_and_word_count_conversions_reject_misaligned_and_overflow() {
        assert!(ByteLen::ZERO.is_zero());
        assert!(!ByteLen::new(4).is_zero());
        assert_eq!(
            ByteLen::new(16).to_word_count_exact(),
            Some(WordCount::new(4))
        );
        assert_eq!(ByteLen::new(17).to_word_count_exact(), None);
        assert_eq!(WordCount::new(4).to_byte_len(), Some(ByteLen::new(16)));
        assert_eq!(WordCount::new(u64::MAX).to_byte_len(), None);
        assert!(WordCount::ZERO.is_zero());
        assert!(!WordCount::new(1).is_zero());
        assert_eq!(
            WordCount::new(3).checked_add(WordCount::new(2)),
            Some(WordCount::new(5))
        );
        assert_eq!(
            WordCount::new(u64::MAX).checked_add(WordCount::new(1)),
            None
        );
        assert_eq!(
            WordCount::new(5).checked_sub(WordCount::new(2)),
            Some(WordCount::new(3))
        );
        assert_eq!(WordCount::new(1).checked_sub(WordCount::new(2)), None);
        assert_eq!(
            ByteLen::new(10).checked_add(ByteLen::new(5)),
            Some(ByteLen::new(15))
        );
        assert_eq!(ByteLen::new(u64::MAX).checked_add(ByteLen::new(1)), None);
        assert_eq!(
            ByteLen::new(10).checked_sub(ByteLen::new(4)),
            Some(ByteLen::new(6))
        );
        assert_eq!(ByteLen::new(3).checked_sub(ByteLen::new(4)), None);
        assert_eq!(ByteLen::new(42).get(), 42);
        assert_eq!(ByteLen::new(42).to_string(), "42 B");
        assert_eq!(WordCount::new(7).get(), 7);
        assert_eq!(WordCount::new(7).to_string(), "7 words");
    }

    #[test]
    fn byte_len_alignment_and_page_count_handle_edges() {
        assert_eq!(ByteLen::new(0).align_up(4096), Some(ByteLen::new(0)));
        assert_eq!(ByteLen::new(1).align_up(4096), Some(ByteLen::new(4096)));
        assert_eq!(ByteLen::new(4096).align_up(4096), Some(ByteLen::new(4096)));
        assert_eq!(ByteLen::new(4097).align_up(4096), Some(ByteLen::new(8192)));
        assert_eq!(ByteLen::new(10).align_up(0), None);
        assert_eq!(ByteLen::new(10).align_up(3), None);
        assert_eq!(ByteLen::new(u64::MAX).align_up(4096), None);

        assert_eq!(ByteLen::new(0).guest_page_count_ceil(), Some(0));
        assert_eq!(ByteLen::new(1).guest_page_count_ceil(), Some(1));
        assert_eq!(
            ByteLen::new(GUEST_PAGE_SIZE).guest_page_count_ceil(),
            Some(1)
        );
        assert_eq!(
            ByteLen::new(GUEST_PAGE_SIZE + 1).guest_page_count_ceil(),
            Some(2)
        );
        assert_eq!(ByteLen::new(u64::MAX).guest_page_count_ceil(), None);
    }

    #[test]
    fn address_arithmetic_alignment_and_formatting() {
        assert_eq!(GUEST_PAGE_SIZE, 1_u64 << GUEST_PAGE_SHIFT);
        assert_eq!(GUEST_PAGE_MASK, 0xFFF);

        let base = GuestPAddr::new(0x0010_0000);
        assert!(GuestPAddr::ZERO.is_null());
        assert!(!base.is_null());
        assert_eq!(base.get(), 0x0010_0000);
        assert_eq!(base.to_string(), "0x0000000000100000");
        assert_eq!(
            base.checked_add(ByteLen::new(0x123)),
            Some(GuestPAddr::new(0x0010_0123))
        );
        assert_eq!(GuestPAddr::new(u64::MAX).checked_add(ByteLen::new(1)), None);
        assert_eq!(
            base.checked_sub(ByteLen::new(0x1000)),
            Some(GuestPAddr::new(0x000F_F000))
        );
        assert_eq!(GuestPAddr::new(0x10).checked_sub(ByteLen::new(0x20)), None);
        assert_eq!(
            GuestPAddr::new(0x2000).checked_diff(GuestPAddr::new(0x1500)),
            Some(ByteLen::new(0xB00))
        );
        assert_eq!(
            GuestPAddr::new(0x1000).checked_diff(GuestPAddr::new(0x2000)),
            None
        );

        let unaligned = GpuVAddr::new(0x1234_5678);
        assert!(unaligned.is_aligned(8));
        assert!(!unaligned.is_aligned(16));
        assert!(!unaligned.is_aligned(0));
        assert!(!unaligned.is_aligned(6));
        assert_eq!(unaligned.align_down(4096), Some(GpuVAddr::new(0x1234_5000)));
        assert_eq!(unaligned.align_down(3), None);
        assert_eq!(unaligned.align_up(4096), Some(GpuVAddr::new(0x1234_6000)));
        assert_eq!(unaligned.align_up(3), None);
        assert_eq!(GpuVAddr::new(u64::MAX).align_up(4096), None);

        // Exercise GuestVAddr and DeviceAddr distinct types.
        let va = GuestVAddr::new(0x0000_0080_0000_1000);
        assert_eq!(va.to_string(), "0x0000008000001000");
        assert_eq!(
            va.checked_add(ByteLen::new(0x100)),
            Some(GuestVAddr::new(0x0000_0080_0000_1100))
        );
        let da = DeviceAddr::new(0x4000_0000);
        assert_eq!(da.to_string(), "0x0000000040000000");
        assert!(da.is_aligned(4096));
    }

    #[test]
    fn guest_page_index_and_host_page_sizes_4k_16k_64k() {
        let addr = GuestPAddr::new(0x2345);
        assert_eq!(addr.page_index(), PageIndex::new(2));
        assert_eq!(addr.page_offset(), 0x345);
        assert_eq!(
            PageIndex::new(2).base_paddr(),
            Some(GuestPAddr::new(0x2000))
        );
        assert_eq!(PageIndex::new(u64::MAX).base_paddr(), None);
        assert_eq!(PageIndex::ZERO.get(), 0);
        assert_eq!(PageIndex::new(5).get(), 5);
        assert_eq!(PageIndex::new(5).checked_add(3), Some(PageIndex::new(8)));
        assert_eq!(PageIndex::new(u64::MAX).checked_add(1), None);
        assert_eq!(PageIndex::new(5).checked_sub(3), Some(PageIndex::new(2)));
        assert_eq!(PageIndex::new(2).checked_sub(3), None);

        // Invalid host page sizes are rejected.
        assert_eq!(HostPageSize::new(0), None);
        assert_eq!(HostPageSize::new(2048), None);
        assert_eq!(HostPageSize::new(12_288), None);

        // 4 KiB, 16 KiB (Android 15+), and 64 KiB host pages.
        for (bytes, ratio) in [(4_096_u64, 1_u64), (16_384, 4), (65_536, 16)] {
            let hps = HostPageSize::new(bytes).unwrap();
            assert_eq!(hps.get(), bytes);
            assert_eq!(hps.guest_pages_per_host_page(), ratio);
            assert!(hps.is_aligned(bytes * 3));
            assert!(!hps.is_aligned(bytes * 3 + 4));

            let host_idx = hps.host_page_of(PageIndex::new(ratio * 2 + ratio - 1));
            assert_eq!(host_idx, HostPageIndex::new(2));
            assert_eq!(host_idx.get(), 2);
            assert_eq!(
                hps.guest_page_range(host_idx),
                Some((PageIndex::new(ratio * 2), PageIndex::new(ratio * 3)))
            );
            assert_eq!(hps.guest_page_range(HostPageIndex::new(u64::MAX)), None);
        }
        assert_eq!(HostPageIndex::ZERO.get(), 0);
    }

    #[test]
    fn span_segment_reports_len_and_mapped_state() {
        let mapped = SpanSegment::Mapped {
            paddr: GuestPAddr::new(0x1000),
            len: ByteLen::new(0x2000),
            epoch: MappingEpoch::new(7),
        };
        assert!(mapped.is_mapped());
        assert!(!mapped.is_empty());
        assert_eq!(mapped.len(), ByteLen::new(0x2000));

        let empty_hole = SpanSegment::Unmapped { len: ByteLen::ZERO };
        assert!(!empty_hole.is_mapped());
        assert!(empty_hole.is_empty());
        assert_eq!(empty_hole.len(), ByteLen::ZERO);

        let nonzero_hole = SpanSegment::Unmapped {
            len: ByteLen::new(0x1000),
        };
        assert!(!nonzero_hole.is_mapped());
        assert!(!nonzero_hole.is_empty());
        assert_eq!(nonzero_hole.len(), ByteLen::new(0x1000));
    }
}
