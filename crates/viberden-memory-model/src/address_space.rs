//! Segmented GMMU/SMMU address spaces and epoch-validated spans (`docs/architecture.md` §7.1).
//!
//! Enforces two core invariants:
//! 1. Translation has a single entry point ([`AddressSpace::translate_span`]) that yields exact
//!    [`SpanSegment`] runs rather than assuming physical contiguity across a virtual range.
//! 2. Consumers guard, inspect, and execute using the exact [`ValidatedSpan`] they validated,
//!    revalidating the entire operation if [`MappingEpoch`] changed after a wait.

use std::collections::BTreeMap;
use std::error::Error;
use std::fmt;
use std::hash::Hash;
use std::num::NonZeroU64;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use viberden_types::{
    AddressSpaceHandle, ByteLen, DeviceAddr, GUEST_PAGE_MASK, GUEST_PAGE_SHIFT, GUEST_PAGE_SIZE,
    GpuVAddr, GuestPAddr, MappingEpoch, PageIndex, SpanSegment,
};

/// Default upper cap on tracked mapping intervals inside a single [`AddressSpace`].
pub const DEFAULT_MAX_MAPPINGS: usize = 65_536;

/// Minimum supported virtual address space width (strictly larger than one 4 KiB page).
const MIN_ADDRESS_BITS: u32 = GUEST_PAGE_SHIFT + 1;

/// Maximum supported virtual address space width (48-bit HOS/SMMU virtual limit).
const MAX_ADDRESS_BITS: u32 = 48;

mod private {
    pub trait Sealed {}
    impl Sealed for viberden_types::GpuVAddr {}
    impl Sealed for viberden_types::DeviceAddr {}
}

/// Sealed marker trait for virtual address spaces managed by [`AddressSpace`].
pub trait VirtualAddress:
    Copy + Eq + Ord + Hash + fmt::Debug + fmt::Display + private::Sealed
{
    /// Default address space width in bits for this domain.
    const DEFAULT_ADDRESS_BITS: u32;

    /// Returns the raw 64-bit address value.
    fn raw(self) -> u64;

    /// Wraps a raw 64-bit address value.
    fn from_raw(raw: u64) -> Self;
}

impl VirtualAddress for GpuVAddr {
    const DEFAULT_ADDRESS_BITS: u32 = 40;

    fn raw(self) -> u64 {
        self.get()
    }

    fn from_raw(raw: u64) -> Self {
        Self::new(raw)
    }
}

impl VirtualAddress for DeviceAddr {
    const DEFAULT_ADDRESS_BITS: u32 = 40;

    fn raw(self) -> u64 {
        self.get()
    }

    fn from_raw(raw: u64) -> Self {
        Self::new(raw)
    }
}

/// 40-bit GMMU GPU virtual address space.
pub type GmmuAddressSpace = AddressSpace<GpuVAddr>;

/// SMMU / Host1x device virtual address space.
pub type SmmuAddressSpace = AddressSpace<DeviceAddr>;

/// Contiguous guest physical byte range replaced or unmapped by an address-space mutation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct PhysicalRange {
    /// Starting physical address in guest RAM.
    pub paddr: GuestPAddr,
    /// Contiguous physical byte length.
    pub len: ByteLen,
}

impl PhysicalRange {
    /// Returns the half-open `[start, end)` range of 4 KiB guest pages covered by this range,
    /// or `None` if the range is empty or overflows `u64`.
    #[must_use]
    pub const fn page_range(self) -> Option<(PageIndex, PageIndex)> {
        if self.len.is_zero() {
            return None;
        }
        let Some(end_addr) = self.paddr.get().checked_add(self.len.get()) else {
            return None;
        };
        let start = self.paddr.page_index();
        let end = PageIndex::new(end_addr.div_ceil(GUEST_PAGE_SIZE));
        Some((start, end))
    }
}

/// Structured error returned by [`AddressSpace`] construction, mapping, unmapping, and translation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum AddressSpaceError {
    /// Requested `address_bits` outside `13..=48`.
    InvalidAddressBits {
        /// Unsupported width supplied by caller.
        bits: u32,
    },
    /// `max_mappings` cannot be zero.
    ZeroMaxMappings,
    /// Map or unmap called with a zero-byte length.
    EmptyRange,
    /// Map or unmap address or length is not aligned to the 4 KiB guest page size.
    Misaligned {
        /// Offending value in bytes.
        value: u64,
        /// Required alignment in bytes (`4096`).
        required_align: u64,
    },
    /// Range `[start, start + len)` overflows `u64` or exceeds the address-space limit.
    OutOfRange {
        /// Virtual start address.
        start: u64,
        /// Requested byte length.
        len: u64,
        /// Exclusive upper limit of the address space.
        limit: u64,
    },
    /// Physical backing range `paddr + len` overflows `u64`.
    PhysicalRangeOverflow {
        /// Physical base address.
        paddr: GuestPAddr,
        /// Requested byte length.
        len: ByteLen,
    },
    /// Operation would exceed the bounded `max_mappings` cap (no state mutated).
    CapacityExceeded {
        /// Configured mapping interval limit.
        limit: usize,
    },
    /// `MappingEpoch` reached `u64::MAX` and cannot advance without silent wraparound.
    EpochExhausted,
}

impl fmt::Display for AddressSpaceError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match *self {
            Self::InvalidAddressBits { bits } => write!(
                f,
                "invalid address space width {bits} bits (expected {MIN_ADDRESS_BITS}..={MAX_ADDRESS_BITS})"
            ),
            Self::ZeroMaxMappings => write!(f, "max_mappings must be greater than zero"),
            Self::EmptyRange => write!(f, "map/unmap range length cannot be zero"),
            Self::Misaligned {
                value,
                required_align,
            } => write!(
                f,
                "value 0x{value:x} is not aligned to {required_align} bytes"
            ),
            Self::OutOfRange { start, len, limit } => write!(
                f,
                "virtual range [0x{start:x}, +0x{len:x}) exceeds address limit 0x{limit:x}"
            ),
            Self::PhysicalRangeOverflow { paddr, len } => write!(
                f,
                "physical range ({paddr}, {len}) overflows 64-bit guest physical space"
            ),
            Self::CapacityExceeded { limit } => {
                write!(f, "address space mapping limit exceeded (max={limit})")
            }
            Self::EpochExhausted => {
                write!(
                    f,
                    "address space mapping epoch exhausted without wraparound"
                )
            }
        }
    }
}

impl Error for AddressSpaceError {}

/// Shared session-wide monotonic [`MappingEpoch`] generator (`docs/architecture.md` §7.1).
///
/// Every GMMU/SMMU [`AddressSpace`] in a session shares one [`MappingEpochClock`] so epoch stamps
/// written to [`crate::PageLedger`] remain strictly monotonic across aliased physical pages.
#[derive(Debug, Clone, viberden_state::SaveState)]
pub struct MappingEpochClock(Arc<AtomicU64>);

impl Default for MappingEpochClock {
    fn default() -> Self {
        Self::new()
    }
}

impl MappingEpochClock {
    /// Creates a clean session clock starting at [`MappingEpoch::ZERO`].
    #[must_use]
    pub fn new() -> Self {
        Self(Arc::new(AtomicU64::new(0)))
    }

    /// Reads the current monotonic [`MappingEpoch`] with `Acquire` ordering.
    #[must_use]
    pub fn current(&self) -> MappingEpoch {
        MappingEpoch::new(self.0.load(Ordering::Acquire))
    }

    /// Advances the shared clock by 1, returning `EpochExhausted` without wrapping at `u64::MAX`.
    pub fn advance(&self) -> Result<MappingEpoch, AddressSpaceError> {
        let prev = self
            .0
            .try_update(Ordering::AcqRel, Ordering::Acquire, |cur| {
                cur.checked_add(1)
            })
            .map_err(|_| AddressSpaceError::EpochExhausted)?;
        Ok(MappingEpoch::new(prev.saturating_add(1)))
    }
}

/// Outcome of a successful [`AddressSpace::map`] call.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MapOutcome {
    /// New [`MappingEpoch`] after inserting the mapping.
    pub epoch: MappingEpoch,
    /// Always `true` when `map` completes without error.
    pub changed: bool,
    /// Physical backing ranges from prior mappings overwritten by this `map`.
    pub replaced: Vec<PhysicalRange>,
}

/// Outcome of a successful [`AddressSpace::unmap`] call.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct UnmapOutcome {
    /// Current [`MappingEpoch`] after the call (unchanged if `changed == false`).
    pub epoch: MappingEpoch,
    /// `true` if at least one mapped byte was removed; `false` on an unmapped gap.
    pub changed: bool,
    /// Physical backing ranges removed by this `unmap`.
    pub removed: Vec<PhysicalRange>,
}

/// Error returned when a [`ValidatedSpan`] is checked against the wrong [`AddressSpace`] or a
/// newer [`MappingEpoch`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum StaleSpanError {
    /// Span was validated against a different [`AddressSpaceHandle`] (or a recycled slot generation).
    AddressSpaceMismatch {
        /// Handle bound when the span was validated.
        expected: AddressSpaceHandle,
        /// Handle of the address space checked against.
        actual: AddressSpaceHandle,
    },
    /// Shared session [`MappingEpoch`] advanced after the span was validated.
    EpochMismatch {
        /// Epoch captured when the span was translated and validated.
        validated_epoch: MappingEpoch,
        /// Current session epoch observed when checking validity.
        current_epoch: MappingEpoch,
    },
}

impl fmt::Display for StaleSpanError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match *self {
            Self::AddressSpaceMismatch { expected, actual } => write!(
                f,
                "validated span belongs to address space ({}:{}), checked against ({}:{})",
                expected.index(),
                expected.generation(),
                actual.index(),
                actual.generation()
            ),
            Self::EpochMismatch {
                validated_epoch,
                current_epoch,
            } => write!(
                f,
                "validated span is stale: validated epoch {}, current epoch {}",
                validated_epoch.get(),
                current_epoch.get()
            ),
        }
    }
}

impl Error for StaleSpanError {}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Region {
    len: u64,
    paddr: GuestPAddr,
}

#[derive(Debug, Clone)]
struct PlannedEdit {
    to_remove: Vec<u64>,
    to_insert: Vec<(u64, Region)>,
    affected_physical: Vec<PhysicalRange>,
    projected_len: usize,
}

/// Segmented virtual-to-physical mapping table (`docs/architecture.md` §7.1).
///
/// Supports arbitrary 4 KiB-page aliasing, sparse unmapped holes, partial overwrites/unmaps,
/// bounded mapping capacity with high-water tracking, and atomic error handling.
#[derive(Debug, Clone)]
pub struct AddressSpace<A: VirtualAddress> {
    handle: AddressSpaceHandle,
    clock: MappingEpochClock,
    regions: BTreeMap<u64, Region>,
    address_bits: u32,
    address_limit: u64,
    max_mappings: usize,
    high_water_mappings: usize,
    capacity_rejections: u64,
    _marker: std::marker::PhantomData<fn() -> A>,
}

impl<A: VirtualAddress> AddressSpace<A> {
    /// Creates an empty [`AddressSpace`] bound to `handle` and the session's shared `clock` with
    /// `A::DEFAULT_ADDRESS_BITS` and [`DEFAULT_MAX_MAPPINGS`].
    #[must_use]
    pub fn new(handle: AddressSpaceHandle, clock: MappingEpochClock) -> Self {
        Self {
            handle,
            clock,
            regions: BTreeMap::new(),
            address_bits: A::DEFAULT_ADDRESS_BITS,
            address_limit: 1_u64 << A::DEFAULT_ADDRESS_BITS,
            max_mappings: DEFAULT_MAX_MAPPINGS,
            high_water_mappings: 0,
            capacity_rejections: 0,
            _marker: std::marker::PhantomData,
        }
    }

    /// Creates an empty [`AddressSpace`] bound to `handle` and `clock`, with explicit width
    /// (`13..=48`) and mapping interval cap.
    pub fn with_config(
        handle: AddressSpaceHandle,
        clock: MappingEpochClock,
        address_bits: u32,
        max_mappings: usize,
    ) -> Result<Self, AddressSpaceError> {
        if !(MIN_ADDRESS_BITS..=MAX_ADDRESS_BITS).contains(&address_bits) {
            return Err(AddressSpaceError::InvalidAddressBits { bits: address_bits });
        }
        if max_mappings == 0 {
            return Err(AddressSpaceError::ZeroMaxMappings);
        }
        Ok(Self {
            handle,
            clock,
            regions: BTreeMap::new(),
            address_bits,
            address_limit: 1_u64 << address_bits,
            max_mappings,
            high_water_mappings: 0,
            capacity_rejections: 0,
            _marker: std::marker::PhantomData,
        })
    }

    /// Returns the owning generational [`AddressSpaceHandle`].
    #[must_use]
    pub const fn handle(&self) -> AddressSpaceHandle {
        self.handle
    }

    /// Returns the shared session [`MappingEpochClock`].
    #[must_use]
    pub const fn clock(&self) -> &MappingEpochClock {
        &self.clock
    }

    /// Returns the current monotonic [`MappingEpoch`] from the shared session clock.
    #[must_use]
    pub fn epoch(&self) -> MappingEpoch {
        self.clock.current()
    }

    /// Returns the configured virtual address width in bits.
    #[must_use]
    pub const fn address_bits(&self) -> u32 {
        self.address_bits
    }

    /// Returns the exclusive virtual address upper bound (`1 << address_bits`).
    #[must_use]
    pub const fn address_limit(&self) -> u64 {
        self.address_limit
    }

    /// Returns the current number of active disjoint mapping intervals.
    #[must_use]
    pub fn mapping_count(&self) -> usize {
        self.regions.len()
    }

    /// Returns the configured mapping interval limit.
    #[must_use]
    pub const fn max_mappings(&self) -> usize {
        self.max_mappings
    }

    /// Returns the peak number of concurrent mapping intervals observed in this address space.
    #[must_use]
    pub const fn high_water_mappings(&self) -> usize {
        self.high_water_mappings
    }

    /// Returns how many map/unmap operations were rejected due to [`AddressSpaceError::CapacityExceeded`].
    #[must_use]
    pub const fn capacity_rejections(&self) -> u64 {
        self.capacity_rejections
    }

    /// Maps `[va, va + len)` to `[paddr, paddr + len)`, overwriting any overlapping mappings.
    ///
    /// Multiple distinct `va` ranges may alias the same `paddr` range. Validates alignment, range,
    /// capacity, and epoch advance atomically before mutating internal state.
    pub fn map(
        &mut self,
        va: A,
        paddr: GuestPAddr,
        len: ByteLen,
    ) -> Result<MapOutcome, AddressSpaceError> {
        let (start, end) = self.validate_page_aligned_range(va, len)?;
        if !paddr.is_aligned(GUEST_PAGE_SIZE) {
            return Err(AddressSpaceError::Misaligned {
                value: paddr.get(),
                required_align: GUEST_PAGE_SIZE,
            });
        }
        if paddr.checked_add(len).is_none() {
            return Err(AddressSpaceError::PhysicalRangeOverflow { paddr, len });
        }

        let mut plan = self.plan_cut(start, end);
        Self::coalesce_adjacent_mapping(&self.regions, &mut plan, start, end, paddr, len.get());

        if plan.projected_len > self.max_mappings {
            self.capacity_rejections = self.capacity_rejections.saturating_add(1);
            return Err(AddressSpaceError::CapacityExceeded {
                limit: self.max_mappings,
            });
        }

        let next_epoch = self.clock.advance()?;
        self.apply_plan(plan.to_remove, plan.to_insert);

        Ok(MapOutcome {
            epoch: next_epoch,
            changed: true,
            replaced: plan.affected_physical,
        })
    }

    /// Unmaps `[va, va + len)`, splitting any partially overlapping intervals.
    ///
    /// If the range is already completely unmapped, `epoch` does not advance and
    /// `UnmapOutcome { changed: false, .. }` is returned.
    pub fn unmap(&mut self, va: A, len: ByteLen) -> Result<UnmapOutcome, AddressSpaceError> {
        let (start, end) = self.validate_page_aligned_range(va, len)?;
        let plan = self.plan_cut(start, end);

        if plan.affected_physical.is_empty() {
            return Ok(UnmapOutcome {
                epoch: self.epoch(),
                changed: false,
                removed: Vec::new(),
            });
        }

        if plan.projected_len > self.max_mappings {
            self.capacity_rejections = self.capacity_rejections.saturating_add(1);
            return Err(AddressSpaceError::CapacityExceeded {
                limit: self.max_mappings,
            });
        }

        let next_epoch = self.clock.advance()?;
        self.apply_plan(plan.to_remove, plan.to_insert);

        Ok(UnmapOutcome {
            epoch: next_epoch,
            changed: true,
            removed: plan.affected_physical,
        })
    }

    /// Single canonical translation entrypoint (`docs/architecture.md` §2, §7.1).
    ///
    /// Accepts arbitrary byte-level `(va, len)` spans, returning an iterator of physically
    /// contiguous [`SpanSegment::Mapped`] runs (coalescing adjacent virtual regions only when their
    /// physical backing is also contiguous) interleaved with [`SpanSegment::Unmapped`] holes.
    pub fn translate_span(&self, va: A, len: ByteLen) -> Result<SpanIter<'_>, AddressSpaceError> {
        self.translate_span_at(va, len, self.epoch())
    }

    /// Translates `(va, len)` and captures the segments together with [`AddressSpaceHandle`] and
    /// current [`MappingEpoch`] into a single [`ValidatedSpan`] value for reuse across waits.
    pub fn validate_span(
        &self,
        va: A,
        len: ByteLen,
    ) -> Result<ValidatedSpan<A>, AddressSpaceError> {
        let epoch = self.epoch();
        let segments: Vec<SpanSegment> = self.translate_span_at(va, len, epoch)?.collect();
        Ok(ValidatedSpan {
            address_space: self.handle,
            base_va: va,
            total_len: len,
            epoch,
            segments,
        })
    }

    fn translate_span_at(
        &self,
        va: A,
        len: ByteLen,
        epoch: MappingEpoch,
    ) -> Result<SpanIter<'_>, AddressSpaceError> {
        let (start, end) = self.validate_byte_span(va, len)?;
        Ok(SpanIter {
            cursor: start,
            end,
            epoch,
            regions: &self.regions,
        })
    }

    fn validate_byte_span(&self, va: A, len: ByteLen) -> Result<(u64, u64), AddressSpaceError> {
        let start = va.raw();
        let len_bytes = len.get();
        let Some(end) = start.checked_add(len_bytes) else {
            return Err(AddressSpaceError::OutOfRange {
                start,
                len: len_bytes,
                limit: self.address_limit,
            });
        };
        if start >= self.address_limit || end > self.address_limit {
            return Err(AddressSpaceError::OutOfRange {
                start,
                len: len_bytes,
                limit: self.address_limit,
            });
        }
        Ok((start, end))
    }

    fn validate_page_aligned_range(
        &self,
        va: A,
        len: ByteLen,
    ) -> Result<(u64, u64), AddressSpaceError> {
        if len.is_zero() {
            return Err(AddressSpaceError::EmptyRange);
        }
        let start = va.raw();
        if (start & GUEST_PAGE_MASK) != 0 {
            return Err(AddressSpaceError::Misaligned {
                value: start,
                required_align: GUEST_PAGE_SIZE,
            });
        }
        let len_bytes = len.get();
        if (len_bytes & GUEST_PAGE_MASK) != 0 {
            return Err(AddressSpaceError::Misaligned {
                value: len_bytes,
                required_align: GUEST_PAGE_SIZE,
            });
        }
        self.validate_byte_span(va, len)
    }

    fn plan_cut(&self, start: u64, end: u64) -> PlannedEdit {
        let mut to_remove = Vec::new();
        let mut to_insert = Vec::new();
        let mut affected_physical = Vec::new();

        // Check the single interval starting strictly before `start` that could extend into `[start, end)`.
        if let Some((&r_start, &region)) = self.regions.range(..start).next_back() {
            let r_end = r_start.saturating_add(region.len);
            if r_end > start {
                Self::cut_overlapping_region(
                    r_start,
                    region,
                    start,
                    end,
                    &mut to_remove,
                    &mut to_insert,
                    &mut affected_physical,
                );
            }
        }

        // Check all intervals starting within `[start, end)`.
        for (&r_start, &region) in self.regions.range(start..end) {
            Self::cut_overlapping_region(
                r_start,
                region,
                start,
                end,
                &mut to_remove,
                &mut to_insert,
                &mut affected_physical,
            );
        }

        let projected_len = self
            .regions
            .len()
            .saturating_sub(to_remove.len())
            .saturating_add(to_insert.len());

        PlannedEdit {
            to_remove,
            to_insert,
            affected_physical,
            projected_len,
        }
    }

    fn cut_overlapping_region(
        r_start: u64,
        region: Region,
        cut_start: u64,
        cut_end: u64,
        to_remove: &mut Vec<u64>,
        to_insert: &mut Vec<(u64, Region)>,
        affected_physical: &mut Vec<PhysicalRange>,
    ) {
        let r_end = r_start.saturating_add(region.len);
        to_remove.push(r_start);

        if r_start < cut_start {
            to_insert.push((
                r_start,
                Region {
                    len: cut_start.saturating_sub(r_start),
                    paddr: region.paddr,
                },
            ));
        }

        let ov_start = r_start.max(cut_start);
        let ov_end = r_end.min(cut_end);
        let ov_len = ov_end.saturating_sub(ov_start);
        let ov_offset = ov_start.saturating_sub(r_start);
        affected_physical.push(PhysicalRange {
            paddr: GuestPAddr::new(region.paddr.get().saturating_add(ov_offset)),
            len: ByteLen::new(ov_len),
        });

        if r_end > cut_end {
            let right_offset = cut_end.saturating_sub(r_start);
            to_insert.push((
                cut_end,
                Region {
                    len: r_end.saturating_sub(cut_end),
                    paddr: GuestPAddr::new(region.paddr.get().saturating_add(right_offset)),
                },
            ));
        }
    }

    fn apply_plan(&mut self, to_remove: Vec<u64>, to_insert: Vec<(u64, Region)>) {
        for key in to_remove {
            let _ = self.regions.remove(&key);
        }
        for (key, region) in to_insert {
            let _ = self.regions.insert(key, region);
        }
        self.high_water_mappings = self.high_water_mappings.max(self.regions.len());
    }

    fn coalesce_adjacent_mapping(
        regions: &BTreeMap<u64, Region>,
        plan: &mut PlannedEdit,
        start: u64,
        end: u64,
        paddr: GuestPAddr,
        len: u64,
    ) {
        let mut merged_start = start;
        let mut merged_paddr = paddr;
        let mut merged_len = len;
        let mut absorbed = 0_usize;

        if let Some((pos, &(l_start, l_reg))) = plan
            .to_insert
            .iter()
            .enumerate()
            .find(|(_, (r_start, r))| r_start.saturating_add(r.len) == start)
        {
            if l_reg.paddr.get().checked_add(l_reg.len) == Some(merged_paddr.get()) {
                plan.to_insert.swap_remove(pos);
                merged_start = l_start;
                merged_paddr = l_reg.paddr;
                merged_len = merged_len.saturating_add(l_reg.len);
                absorbed = absorbed.saturating_add(1);
            }
        } else if let Some((&l_start, &l_reg)) = regions.range(..start).next_back()
            && l_start.saturating_add(l_reg.len) == start
            && l_reg.paddr.get().checked_add(l_reg.len) == Some(merged_paddr.get())
        {
            plan.to_remove.push(l_start);
            merged_start = l_start;
            merged_paddr = l_reg.paddr;
            merged_len = merged_len.saturating_add(l_reg.len);
            absorbed = absorbed.saturating_add(1);
        }

        if let Some((pos, &(_, r_reg))) = plan
            .to_insert
            .iter()
            .enumerate()
            .find(|(_, (r_start, _))| *r_start == end)
        {
            if merged_paddr.get().checked_add(merged_len) == Some(r_reg.paddr.get()) {
                plan.to_insert.swap_remove(pos);
                merged_len = merged_len.saturating_add(r_reg.len);
                absorbed = absorbed.saturating_add(1);
            }
        } else if let Some(&r_reg) = regions.get(&end)
            && merged_paddr.get().checked_add(merged_len) == Some(r_reg.paddr.get())
        {
            plan.to_remove.push(end);
            merged_len = merged_len.saturating_add(r_reg.len);
            absorbed = absorbed.saturating_add(1);
        }

        plan.to_insert.push((
            merged_start,
            Region {
                len: merged_len,
                paddr: merged_paddr,
            },
        ));
        plan.projected_len = plan
            .projected_len
            .saturating_sub(absorbed)
            .saturating_add(1);
    }

    #[cfg(test)]
    fn set_epoch_for_test(&self, epoch: MappingEpoch) {
        self.clock.0.store(epoch.get(), Ordering::Release);
    }
}

/// Zero-allocation iterator producing contiguous physical [`SpanSegment`] runs for a virtual span.
#[derive(Debug, Clone)]
pub struct SpanIter<'a> {
    cursor: u64,
    end: u64,
    epoch: MappingEpoch,
    regions: &'a BTreeMap<u64, Region>,
}

impl Iterator for SpanIter<'_> {
    type Item = SpanSegment;

    fn next(&mut self) -> Option<Self::Item> {
        let remaining = self
            .end
            .checked_sub(self.cursor)
            .and_then(NonZeroU64::new)?;

        if let Some((&r_start, &region)) = self.regions.range(..=self.cursor).next_back() {
            let r_end = r_start.saturating_add(region.len);
            if let Some(in_region_len) = r_end.checked_sub(self.cursor).and_then(NonZeroU64::new) {
                let offset_in_region = self.cursor.saturating_sub(r_start);
                let base_paddr =
                    GuestPAddr::new(region.paddr.get().saturating_add(offset_in_region));
                let mut seg_len = in_region_len.get().min(remaining.get());
                let mut seg_end = self.cursor.saturating_add(seg_len);

                while let Some(tail_budget) =
                    self.end.checked_sub(seg_end).and_then(NonZeroU64::new)
                {
                    let Some(next_region) = self.regions.get(&seg_end) else {
                        break;
                    };
                    let covered = seg_end.saturating_sub(self.cursor);
                    let Some(expected_paddr) = base_paddr.get().checked_add(covered) else {
                        break;
                    };
                    if next_region.paddr.get() != expected_paddr {
                        break;
                    }
                    let step = next_region.len.min(tail_budget.get());
                    seg_end = seg_end.saturating_add(step);
                    seg_len = seg_len.saturating_add(step);
                }

                self.cursor = seg_end;
                return Some(SpanSegment::Mapped {
                    paddr: base_paddr,
                    len: ByteLen::new(seg_len),
                    epoch: self.epoch,
                });
            }
        }

        let next_mapped_start = self
            .regions
            .range(self.cursor..self.end)
            .next()
            .map_or(self.end, |(&start, _)| start);
        let gap_len = next_mapped_start.saturating_sub(self.cursor);
        self.cursor = next_mapped_start;
        Some(SpanSegment::Unmapped {
            len: ByteLen::new(gap_len),
        })
    }
}

/// Snapshot of translated segments bound to the [`MappingEpoch`] observed at validation time.
///
/// Operations must consume this exact segment list and abort/revalidate via
/// [`Self::check_current`] whenever `MappingEpoch` advances across a wait (`docs/architecture.md` §7.1).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ValidatedSpan<A: VirtualAddress> {
    address_space: AddressSpaceHandle,
    base_va: A,
    total_len: ByteLen,
    epoch: MappingEpoch,
    segments: Vec<SpanSegment>,
}

impl<A: VirtualAddress> ValidatedSpan<A> {
    /// Returns the address-space handle this span was validated against.
    #[must_use]
    pub const fn address_space(&self) -> AddressSpaceHandle {
        self.address_space
    }

    /// Returns the virtual base address of the validated span.
    #[must_use]
    pub const fn base_va(&self) -> A {
        self.base_va
    }

    /// Returns the total requested byte length.
    #[must_use]
    pub const fn total_len(&self) -> ByteLen {
        self.total_len
    }

    /// Returns the [`MappingEpoch`] captured when this span was validated.
    #[must_use]
    pub const fn epoch(&self) -> MappingEpoch {
        self.epoch
    }

    /// Returns total mapped bytes summed across all [`SpanSegment::Mapped`] entries.
    #[must_use]
    pub fn mapped_len(&self) -> ByteLen {
        let total = self.segments.iter().fold(0_u64, |acc, seg| match *seg {
            SpanSegment::Mapped { len, .. } => acc.saturating_add(len.get()),
            SpanSegment::Unmapped { .. } => acc,
        });
        ByteLen::new(total)
    }

    /// Returns total unmapped bytes summed across all [`SpanSegment::Unmapped`] entries.
    #[must_use]
    pub fn unmapped_len(&self) -> ByteLen {
        let total = self.segments.iter().fold(0_u64, |acc, seg| match *seg {
            SpanSegment::Mapped { .. } => acc,
            SpanSegment::Unmapped { len } => acc.saturating_add(len.get()),
        });
        ByteLen::new(total)
    }

    /// Returns `true` if any sub-range of this span is unmapped/sparse.
    #[must_use]
    pub fn has_unmapped(&self) -> bool {
        self.segments.iter().any(|seg| !seg.is_mapped())
    }

    /// Returns `true` when the span is non-empty and backed entirely by mapped physical segments.
    #[must_use]
    pub fn is_fully_mapped(&self) -> bool {
        !self.total_len.is_zero() && !self.has_unmapped()
    }

    /// Returns the validated segments captured at validation time.
    #[must_use]
    pub fn segments_at_validation(&self) -> &[SpanSegment] {
        &self.segments
    }

    /// Verifies that `space` matches the span's [`AddressSpaceHandle`] and current [`MappingEpoch`]
    /// before executing against the cached segments (`docs/architecture.md` §7.1).
    pub fn check_current(&self, space: &AddressSpace<A>) -> Result<&[SpanSegment], StaleSpanError> {
        let actual_handle = space.handle();
        if actual_handle != self.address_space {
            return Err(StaleSpanError::AddressSpaceMismatch {
                expected: self.address_space,
                actual: actual_handle,
            });
        }
        let current_epoch = space.epoch();
        if current_epoch != self.epoch {
            return Err(StaleSpanError::EpochMismatch {
                validated_epoch: self.epoch,
                current_epoch,
            });
        }
        Ok(&self.segments)
    }

    /// Returns the half-open `[start, end)` guest physical page ranges for every mapped segment.
    #[must_use]
    pub fn mapped_page_ranges(&self) -> Vec<(PageIndex, PageIndex)> {
        let mut ranges = Vec::new();
        for &seg in &self.segments {
            if let SpanSegment::Mapped { paddr, len, .. } = seg
                && !len.is_zero()
            {
                let start = paddr.page_index();
                let end_addr = paddr.get().saturating_add(len.get());
                let end = PageIndex::new(end_addr.div_ceil(GUEST_PAGE_SIZE));
                ranges.push((start, end));
            }
        }
        ranges
    }
}

#[cfg(test)]
mod tests {
    use viberden_types::{
        AddressSpaceDomain, AddressSpaceHandle, ByteLen, DeviceAddr, GUEST_PAGE_SIZE, GpuVAddr,
        GuestPAddr, HostPageSize, MappingEpoch, PageIndex, SlotMap, SpanSegment,
    };

    use super::{
        AddressSpaceError, DEFAULT_MAX_MAPPINGS, GmmuAddressSpace, MapOutcome, MappingEpochClock,
        PhysicalRange, SmmuAddressSpace, StaleSpanError, UnmapOutcome, VirtualAddress,
    };
    use crate::page_ledger::{PageLedger, PageRewatchConfig};

    const PAGE: u64 = GUEST_PAGE_SIZE;

    fn test_handle(idx: u32) -> AddressSpaceHandle {
        AddressSpaceHandle::from_raw_parts(idx, 1).unwrap()
    }

    #[test]
    fn config_validation_and_defaults_enforce_bounds() {
        let clock = MappingEpochClock::default();
        let gmmu_handle = test_handle(0);
        let gmmu_default = GmmuAddressSpace::new(gmmu_handle, clock.clone());
        assert_eq!(gmmu_default.handle(), gmmu_handle);
        assert_eq!(gmmu_default.clock().current(), MappingEpoch::ZERO);
        assert_eq!(gmmu_default.address_bits(), GpuVAddr::DEFAULT_ADDRESS_BITS);
        assert_eq!(gmmu_default.address_bits(), 40);
        assert_eq!(gmmu_default.address_limit(), 1_u64 << 40);
        assert_eq!(gmmu_default.max_mappings(), DEFAULT_MAX_MAPPINGS);
        assert_eq!(gmmu_default.mapping_count(), 0);
        assert_eq!(gmmu_default.high_water_mappings(), 0);
        assert_eq!(gmmu_default.capacity_rejections(), 0);
        assert_eq!(gmmu_default.epoch(), MappingEpoch::ZERO);

        let smmu_handle = test_handle(1);
        let smmu_default = SmmuAddressSpace::new(smmu_handle, clock.clone());
        assert_eq!(smmu_default.handle(), smmu_handle);
        assert_eq!(smmu_default.address_bits(), 40);
        assert_eq!(smmu_default.address_limit(), 1_u64 << 40);

        assert_eq!(
            GmmuAddressSpace::with_config(gmmu_handle, clock.clone(), 12, 8).unwrap_err(),
            AddressSpaceError::InvalidAddressBits { bits: 12 }
        );
        assert_eq!(
            GmmuAddressSpace::with_config(gmmu_handle, clock.clone(), 49, 8).unwrap_err(),
            AddressSpaceError::InvalidAddressBits { bits: 49 }
        );
        assert_eq!(
            GmmuAddressSpace::with_config(gmmu_handle, clock.clone(), 13, 0).unwrap_err(),
            AddressSpaceError::ZeroMaxMappings
        );

        let min_bits = GmmuAddressSpace::with_config(gmmu_handle, clock.clone(), 13, 4).unwrap();
        assert_eq!(min_bits.address_bits(), 13);
        assert_eq!(min_bits.address_limit(), 2 * PAGE);
        assert_eq!(min_bits.max_mappings(), 4);

        let max_bits = SmmuAddressSpace::with_config(smmu_handle, clock, 48, 2).unwrap();
        assert_eq!(max_bits.address_bits(), 48);
        assert_eq!(max_bits.address_limit(), 1_u64 << 48);
    }

    #[test]
    fn map_and_unmap_validate_empty_range_and_alignment() {
        let mut space =
            GmmuAddressSpace::with_config(test_handle(0), MappingEpochClock::new(), 16, 16)
                .unwrap();

        assert_eq!(
            space
                .map(GpuVAddr::new(0), GuestPAddr::new(0), ByteLen::ZERO)
                .unwrap_err(),
            AddressSpaceError::EmptyRange
        );
        assert_eq!(
            space.unmap(GpuVAddr::new(0), ByteLen::ZERO).unwrap_err(),
            AddressSpaceError::EmptyRange
        );
        assert_eq!(
            space
                .map(GpuVAddr::new(1), GuestPAddr::new(0), ByteLen::new(PAGE))
                .unwrap_err(),
            AddressSpaceError::Misaligned {
                value: 1,
                required_align: PAGE,
            }
        );
        assert_eq!(
            space
                .map(
                    GpuVAddr::new(0),
                    GuestPAddr::new(PAGE + 4),
                    ByteLen::new(PAGE)
                )
                .unwrap_err(),
            AddressSpaceError::Misaligned {
                value: PAGE + 4,
                required_align: PAGE,
            }
        );
        assert_eq!(
            space
                .map(GpuVAddr::new(0), GuestPAddr::new(0), ByteLen::new(PAGE + 1))
                .unwrap_err(),
            AddressSpaceError::Misaligned {
                value: PAGE + 1,
                required_align: PAGE,
            }
        );
        assert_eq!(
            space
                .unmap(GpuVAddr::new(0x100), ByteLen::new(PAGE))
                .unwrap_err(),
            AddressSpaceError::Misaligned {
                value: 0x100,
                required_align: PAGE,
            }
        );
        assert_eq!(
            space
                .unmap(GpuVAddr::new(0), ByteLen::new(PAGE + 8))
                .unwrap_err(),
            AddressSpaceError::Misaligned {
                value: PAGE + 8,
                required_align: PAGE,
            }
        );
    }

    #[test]
    fn map_and_translate_enforce_address_and_physical_bounds() {
        let mut space =
            GmmuAddressSpace::with_config(test_handle(0), MappingEpochClock::new(), 16, 16)
                .unwrap();
        let limit = space.address_limit();
        assert_eq!(limit, 65_536);

        assert!(
            space
                .map(
                    GpuVAddr::new(limit - PAGE),
                    GuestPAddr::new(u64::MAX - 2 * PAGE + 1),
                    ByteLen::new(PAGE)
                )
                .is_ok()
        );
        assert!(
            space
                .translate_span(GpuVAddr::new(limit - 1), ByteLen::new(1))
                .is_ok()
        );
        assert_eq!(
            space
                .map(
                    GpuVAddr::new(0),
                    GuestPAddr::new(u64::MAX - PAGE + 1),
                    ByteLen::new(PAGE)
                )
                .unwrap_err(),
            AddressSpaceError::PhysicalRangeOverflow {
                paddr: GuestPAddr::new(u64::MAX - PAGE + 1),
                len: ByteLen::new(PAGE),
            }
        );
        assert_eq!(
            space
                .map(
                    GpuVAddr::new(limit),
                    GuestPAddr::new(0x2_0000),
                    ByteLen::new(PAGE)
                )
                .unwrap_err(),
            AddressSpaceError::OutOfRange {
                start: limit,
                len: PAGE,
                limit,
            }
        );
        assert_eq!(
            space
                .map(
                    GpuVAddr::new(u64::MAX - PAGE + 1),
                    GuestPAddr::new(0),
                    ByteLen::new(2 * PAGE)
                )
                .unwrap_err(),
            AddressSpaceError::OutOfRange {
                start: u64::MAX - PAGE + 1,
                len: 2 * PAGE,
                limit,
            }
        );
        assert_eq!(
            space
                .map(
                    GpuVAddr::new(0),
                    GuestPAddr::new(u64::MAX - PAGE + 1),
                    ByteLen::new(2 * PAGE)
                )
                .unwrap_err(),
            AddressSpaceError::PhysicalRangeOverflow {
                paddr: GuestPAddr::new(u64::MAX - PAGE + 1),
                len: ByteLen::new(2 * PAGE),
            }
        );

        assert_eq!(
            space
                .translate_span(GpuVAddr::new(limit), ByteLen::new(1))
                .unwrap_err(),
            AddressSpaceError::OutOfRange {
                start: limit,
                len: 1,
                limit,
            }
        );
        assert_eq!(
            space
                .translate_span(GpuVAddr::new(u64::MAX - 8), ByteLen::new(16))
                .unwrap_err(),
            AddressSpaceError::OutOfRange {
                start: u64::MAX - 8,
                len: 16,
                limit,
            }
        );
    }

    #[test]
    fn map_handles_interior_left_right_and_multi_region_overwrites() {
        let mut space =
            GmmuAddressSpace::with_config(test_handle(0), MappingEpochClock::new(), 20, 16)
                .unwrap();

        let m1 = space
            .map(
                GpuVAddr::new(0x1000),
                GuestPAddr::new(0x10_0000),
                ByteLen::new(4 * PAGE),
            )
            .unwrap();
        assert_eq!(
            m1,
            MapOutcome {
                epoch: MappingEpoch::new(1),
                changed: true,
                replaced: Vec::new(),
            }
        );
        assert_eq!(space.mapping_count(), 1);
        assert_eq!(space.high_water_mappings(), 1);

        let m2 = space
            .map(
                GpuVAddr::new(0x2000),
                GuestPAddr::new(0x20_0000),
                ByteLen::new(PAGE),
            )
            .unwrap();
        assert_eq!(m2.epoch, MappingEpoch::new(2));
        assert_eq!(
            m2.replaced,
            vec![PhysicalRange {
                paddr: GuestPAddr::new(0x10_1000),
                len: ByteLen::new(PAGE),
            }]
        );
        assert_eq!(space.mapping_count(), 3);
        assert_eq!(space.high_water_mappings(), 3);

        let m3 = space
            .map(
                GpuVAddr::new(0x1000),
                GuestPAddr::new(0x30_0000),
                ByteLen::new(3 * PAGE),
            )
            .unwrap();
        assert_eq!(m3.epoch, MappingEpoch::new(3));
        assert_eq!(
            m3.replaced,
            vec![
                PhysicalRange {
                    paddr: GuestPAddr::new(0x10_0000),
                    len: ByteLen::new(PAGE),
                },
                PhysicalRange {
                    paddr: GuestPAddr::new(0x20_0000),
                    len: ByteLen::new(PAGE),
                },
                PhysicalRange {
                    paddr: GuestPAddr::new(0x10_2000),
                    len: ByteLen::new(PAGE),
                },
            ]
        );
        assert_eq!(space.mapping_count(), 2);
        assert_eq!(space.high_water_mappings(), 3);

        let m4 = space
            .map(
                GpuVAddr::new(0x3000),
                GuestPAddr::new(0x40_0000),
                ByteLen::new(PAGE),
            )
            .unwrap();
        assert_eq!(m4.epoch, MappingEpoch::new(4));
        assert_eq!(
            m4.replaced,
            vec![PhysicalRange {
                paddr: GuestPAddr::new(0x30_2000),
                len: ByteLen::new(PAGE),
            }]
        );
        assert_eq!(space.mapping_count(), 3);
    }

    #[test]
    fn unmap_handles_noop_left_right_interior_and_exact_cuts() {
        let mut space =
            GmmuAddressSpace::with_config(test_handle(0), MappingEpochClock::new(), 20, 16)
                .unwrap();

        let noop = space
            .unmap(GpuVAddr::new(0x1000), ByteLen::new(2 * PAGE))
            .unwrap();
        assert_eq!(
            noop,
            UnmapOutcome {
                epoch: MappingEpoch::ZERO,
                changed: false,
                removed: Vec::new(),
            }
        );

        space
            .map(
                GpuVAddr::new(0x2000),
                GuestPAddr::new(0x50_0000),
                ByteLen::new(5 * PAGE),
            )
            .unwrap();

        let left = space
            .unmap(GpuVAddr::new(0x1000), ByteLen::new(2 * PAGE))
            .unwrap();
        assert_eq!(
            left,
            UnmapOutcome {
                epoch: MappingEpoch::new(2),
                changed: true,
                removed: vec![PhysicalRange {
                    paddr: GuestPAddr::new(0x50_0000),
                    len: ByteLen::new(PAGE),
                }],
            }
        );

        let right = space
            .unmap(GpuVAddr::new(0x6000), ByteLen::new(2 * PAGE))
            .unwrap();
        assert_eq!(
            right,
            UnmapOutcome {
                epoch: MappingEpoch::new(3),
                changed: true,
                removed: vec![PhysicalRange {
                    paddr: GuestPAddr::new(0x50_4000),
                    len: ByteLen::new(PAGE),
                }],
            }
        );

        let mid = space
            .unmap(GpuVAddr::new(0x4000), ByteLen::new(PAGE))
            .unwrap();
        assert_eq!(mid.epoch, MappingEpoch::new(4));
        assert_eq!(
            mid.removed,
            vec![PhysicalRange {
                paddr: GuestPAddr::new(0x50_2000),
                len: ByteLen::new(PAGE),
            }]
        );
        assert_eq!(space.mapping_count(), 2);

        let segs: Vec<SpanSegment> = space
            .translate_span(GpuVAddr::new(0x2000), ByteLen::new(5 * PAGE))
            .unwrap()
            .collect();
        assert_eq!(
            segs,
            vec![
                SpanSegment::Unmapped {
                    len: ByteLen::new(PAGE),
                },
                SpanSegment::Mapped {
                    paddr: GuestPAddr::new(0x50_1000),
                    len: ByteLen::new(PAGE),
                    epoch: MappingEpoch::new(4),
                },
                SpanSegment::Unmapped {
                    len: ByteLen::new(PAGE),
                },
                SpanSegment::Mapped {
                    paddr: GuestPAddr::new(0x50_3000),
                    len: ByteLen::new(PAGE),
                    epoch: MappingEpoch::new(4),
                },
                SpanSegment::Unmapped {
                    len: ByteLen::new(PAGE),
                },
            ]
        );
    }

    #[test]
    fn capacity_exceeded_is_atomic_on_map_and_unmap_splits() {
        let mut space =
            GmmuAddressSpace::with_config(test_handle(0), MappingEpochClock::new(), 20, 2).unwrap();
        space
            .map(
                GpuVAddr::new(0x1000),
                GuestPAddr::new(0x10_0000),
                ByteLen::new(3 * PAGE),
            )
            .unwrap();
        let before_epoch = space.epoch();
        assert_eq!(space.mapping_count(), 1);

        assert_eq!(
            space
                .map(
                    GpuVAddr::new(0x2000),
                    GuestPAddr::new(0x20_0000),
                    ByteLen::new(PAGE),
                )
                .unwrap_err(),
            AddressSpaceError::CapacityExceeded { limit: 2 }
        );
        assert_eq!(space.epoch(), before_epoch);
        assert_eq!(space.mapping_count(), 1);
        assert_eq!(space.capacity_rejections(), 1);

        space
            .unmap(GpuVAddr::new(0x2000), ByteLen::new(PAGE))
            .unwrap();
        assert_eq!(space.mapping_count(), 2);

        let epoch_at_cap = space.epoch();
        assert_eq!(
            space
                .map(
                    GpuVAddr::new(0x8000),
                    GuestPAddr::new(0x80_0000),
                    ByteLen::new(PAGE),
                )
                .unwrap_err(),
            AddressSpaceError::CapacityExceeded { limit: 2 }
        );
        assert_eq!(space.epoch(), epoch_at_cap);
        assert_eq!(space.capacity_rejections(), 2);

        let mut full_one =
            GmmuAddressSpace::with_config(test_handle(1), MappingEpochClock::new(), 20, 1).unwrap();
        full_one
            .map(
                GpuVAddr::new(0x1000),
                GuestPAddr::new(0x10_0000),
                ByteLen::new(3 * PAGE),
            )
            .unwrap();
        assert_eq!(
            full_one
                .unmap(GpuVAddr::new(0x2000), ByteLen::new(PAGE))
                .unwrap_err(),
            AddressSpaceError::CapacityExceeded { limit: 1 }
        );
        assert_eq!(full_one.mapping_count(), 1);
        assert_eq!(full_one.epoch(), MappingEpoch::new(1));
        assert_eq!(full_one.capacity_rejections(), 1);
    }

    #[test]
    fn translate_span_coalesces_physical_runs_preserves_discontinuities_and_supports_aliasing() {
        let mut smmu = SmmuAddressSpace::new(test_handle(0), MappingEpochClock::new());

        assert_eq!(
            smmu.translate_span(DeviceAddr::new(0x123), ByteLen::ZERO)
                .unwrap()
                .collect::<Vec<_>>(),
            Vec::new()
        );

        smmu.map(
            DeviceAddr::new(0x1000),
            GuestPAddr::new(0xA_0000),
            ByteLen::new(PAGE),
        )
        .unwrap();
        smmu.map(
            DeviceAddr::new(0x2000),
            GuestPAddr::new(0xA_1000),
            ByteLen::new(PAGE),
        )
        .unwrap();
        smmu.map(
            DeviceAddr::new(0x3000),
            GuestPAddr::new(0xF_0000),
            ByteLen::new(PAGE),
        )
        .unwrap();
        smmu.map(
            DeviceAddr::new(0x6000),
            GuestPAddr::new(0xA_0000),
            ByteLen::new(PAGE),
        )
        .unwrap();

        let expected_epoch = MappingEpoch::new(4);
        assert_eq!(smmu.epoch(), expected_epoch);

        let segments: Vec<SpanSegment> = smmu
            .translate_span(DeviceAddr::new(0x0800), ByteLen::new(0x6000))
            .unwrap()
            .collect();
        assert_eq!(
            segments,
            vec![
                SpanSegment::Unmapped {
                    len: ByteLen::new(0x0800),
                },
                SpanSegment::Mapped {
                    paddr: GuestPAddr::new(0xA_0000),
                    len: ByteLen::new(2 * PAGE),
                    epoch: expected_epoch,
                },
                SpanSegment::Mapped {
                    paddr: GuestPAddr::new(0xF_0000),
                    len: ByteLen::new(PAGE),
                    epoch: expected_epoch,
                },
                SpanSegment::Unmapped {
                    len: ByteLen::new(2 * PAGE),
                },
                SpanSegment::Mapped {
                    paddr: GuestPAddr::new(0xA_0000),
                    len: ByteLen::new(0x0800),
                    epoch: expected_epoch,
                },
            ]
        );

        let unaligned: Vec<SpanSegment> = smmu
            .translate_span(DeviceAddr::new(0x1234), ByteLen::new(0x1000))
            .unwrap()
            .collect();
        assert_eq!(
            unaligned,
            vec![SpanSegment::Mapped {
                paddr: GuestPAddr::new(0xA_0234),
                len: ByteLen::new(0x1000),
                epoch: expected_epoch,
            }]
        );
    }

    #[test]
    fn validated_span_detects_stale_epoch_and_computes_page_ranges() {
        let as_handle = test_handle(0);
        let mut gmmu = GmmuAddressSpace::new(as_handle, MappingEpochClock::new());
        gmmu.map(
            GpuVAddr::new(0x2000),
            GuestPAddr::new(0x30_0000),
            ByteLen::new(2 * PAGE),
        )
        .unwrap();
        gmmu.map(
            GpuVAddr::new(0x5000),
            GuestPAddr::new(0x40_0000),
            ByteLen::new(PAGE),
        )
        .unwrap();

        let span = gmmu
            .validate_span(GpuVAddr::new(0x2800), ByteLen::new(0x3000))
            .unwrap();
        assert_eq!(span.address_space(), as_handle);
        assert_eq!(span.base_va(), GpuVAddr::new(0x2800));
        assert_eq!(span.total_len(), ByteLen::new(0x3000));
        assert_eq!(span.epoch(), MappingEpoch::new(2));
        assert_eq!(span.mapped_len(), ByteLen::new(0x2000));
        assert_eq!(span.unmapped_len(), ByteLen::new(0x1000));
        assert!(span.has_unmapped());
        assert!(!span.is_fully_mapped());
        assert_eq!(span.segments_at_validation().len(), 3);
        assert!(span.check_current(&gmmu).is_ok());

        assert_eq!(
            span.mapped_page_ranges(),
            vec![
                (PageIndex::new(0x300), PageIndex::new(0x302)),
                (PageIndex::new(0x400), PageIndex::new(0x401)),
            ]
        );

        let full_span = gmmu
            .validate_span(GpuVAddr::new(0x2000), ByteLen::new(2 * PAGE))
            .unwrap();
        assert!(full_span.is_fully_mapped());
        assert!(!full_span.has_unmapped());
        assert_eq!(full_span.mapped_len(), ByteLen::new(2 * PAGE));
        assert_eq!(full_span.unmapped_len(), ByteLen::ZERO);

        gmmu.unmap(GpuVAddr::new(0x5000), ByteLen::new(PAGE))
            .unwrap();
        let stale = span.check_current(&gmmu).unwrap_err();
        assert_eq!(
            stale,
            StaleSpanError::EpochMismatch {
                validated_epoch: MappingEpoch::new(2),
                current_epoch: MappingEpoch::new(3),
            }
        );
        assert!(stale.to_string().contains("validated epoch 2"));
        assert!(stale.to_string().contains("current epoch 3"));
    }

    #[test]
    fn validated_span_rejects_foreign_space_and_recreated_slot_generations() {
        let clock = MappingEpochClock::new();
        let mut spaces: SlotMap<AddressSpaceDomain, ()> = SlotMap::with_max_slots(4).unwrap();
        let h_a = spaces.insert(()).unwrap();
        let h_b = spaces.insert(()).unwrap();

        let mut space_a = GmmuAddressSpace::new(h_a, clock.clone());
        let space_b = GmmuAddressSpace::new(h_b, clock.clone());
        space_a
            .map(
                GpuVAddr::new(0x1000),
                GuestPAddr::new(0x10_0000),
                ByteLen::new(PAGE),
            )
            .unwrap();
        let span_a = space_a
            .validate_span(GpuVAddr::new(0x1000), ByteLen::new(PAGE))
            .unwrap();

        // Even with an identical shared epoch (1), span_a is rejected by space B.
        let err_foreign = span_a.check_current(&space_b).unwrap_err();
        assert_eq!(
            err_foreign,
            StaleSpanError::AddressSpaceMismatch {
                expected: h_a,
                actual: h_b,
            }
        );
        assert!(err_foreign.to_string().contains("address space"));

        // Removing space A and recreating a fresh space in the exact same slot index bumps generation
        // so old span_a is rejected even against the new occupant of slot 0.
        spaces.remove(h_a).unwrap();
        let h_a2 = spaces.insert(()).unwrap();
        assert_eq!(h_a2.index(), h_a.index());
        assert_ne!(h_a2.generation(), h_a.generation());

        let space_a2 = GmmuAddressSpace::new(h_a2, clock);
        let err_recreated = span_a.check_current(&space_a2).unwrap_err();
        assert_eq!(
            err_recreated,
            StaleSpanError::AddressSpaceMismatch {
                expected: h_a,
                actual: h_a2,
            }
        );
    }

    #[test]
    fn shared_mapping_epoch_clock_keeps_aliased_page_epochs_monotonic() {
        let clock = MappingEpochClock::new();
        let mut space_a = GmmuAddressSpace::new(test_handle(0), clock.clone());
        let mut space_b = GmmuAddressSpace::new(test_handle(1), clock);
        let mut ledger = PageLedger::new(
            0x200,
            HostPageSize::new(4096).unwrap(),
            PageRewatchConfig::Always,
        )
        .unwrap();

        let shared_paddr = GuestPAddr::new(0x10_0000);
        let m1 = space_a
            .map(GpuVAddr::new(0x1000), shared_paddr, ByteLen::new(PAGE))
            .unwrap();
        assert_eq!(m1.epoch, MappingEpoch::new(1));
        ledger
            .record_mapping_change(shared_paddr, ByteLen::new(PAGE), m1.epoch)
            .unwrap();

        let m2 = space_b
            .map(GpuVAddr::new(0x2000), shared_paddr, ByteLen::new(PAGE))
            .unwrap();
        assert_eq!(m2.epoch, MappingEpoch::new(2));
        ledger
            .record_mapping_change(shared_paddr, ByteLen::new(PAGE), m2.epoch)
            .unwrap();
        assert_eq!(
            ledger
                .page_snapshot(shared_paddr.page_index())
                .unwrap()
                .mapping_epoch,
            MappingEpoch::new(2)
        );

        let u3 = space_b
            .unmap(GpuVAddr::new(0x2000), ByteLen::new(PAGE))
            .unwrap();
        assert_eq!(u3.epoch, MappingEpoch::new(3));
        assert_eq!(space_a.epoch(), MappingEpoch::new(3));
        ledger
            .record_mapping_change(shared_paddr, ByteLen::new(PAGE), u3.epoch)
            .unwrap();
        assert_eq!(
            ledger
                .page_snapshot(shared_paddr.page_index())
                .unwrap()
                .mapping_epoch,
            MappingEpoch::new(3)
        );
    }

    #[test]
    fn epoch_exhaustion_and_error_formatting_do_not_wrap() {
        let mut space = GmmuAddressSpace::new(test_handle(0), MappingEpochClock::new());
        space.set_epoch_for_test(MappingEpoch::new(u64::MAX));
        assert_eq!(
            space
                .map(
                    GpuVAddr::new(0),
                    GuestPAddr::new(0x1_0000),
                    ByteLen::new(PAGE)
                )
                .unwrap_err(),
            AddressSpaceError::EpochExhausted
        );
        assert_eq!(space.mapping_count(), 0);

        space.set_epoch_for_test(MappingEpoch::new(1));
        space
            .map(
                GpuVAddr::new(0),
                GuestPAddr::new(0x1_0000),
                ByteLen::new(PAGE),
            )
            .unwrap();
        space.set_epoch_for_test(MappingEpoch::new(u64::MAX));
        assert_eq!(
            space
                .unmap(GpuVAddr::new(0), ByteLen::new(PAGE))
                .unwrap_err(),
            AddressSpaceError::EpochExhausted
        );
        assert_eq!(space.mapping_count(), 1);

        assert_eq!(
            PhysicalRange {
                paddr: GuestPAddr::new(0),
                len: ByteLen::ZERO,
            }
            .page_range(),
            None
        );
        assert_eq!(
            PhysicalRange {
                paddr: GuestPAddr::new(u64::MAX - 10),
                len: ByteLen::new(20),
            }
            .page_range(),
            None
        );
        assert_eq!(
            PhysicalRange {
                paddr: GuestPAddr::new(0x1800),
                len: ByteLen::new(0x1000),
            }
            .page_range(),
            Some((PageIndex::new(1), PageIndex::new(3)))
        );

        let errors = [
            AddressSpaceError::InvalidAddressBits { bits: 8 },
            AddressSpaceError::ZeroMaxMappings,
            AddressSpaceError::EmptyRange,
            AddressSpaceError::Misaligned {
                value: 1,
                required_align: PAGE,
            },
            AddressSpaceError::OutOfRange {
                start: 0,
                len: PAGE,
                limit: PAGE,
            },
            AddressSpaceError::PhysicalRangeOverflow {
                paddr: GuestPAddr::new(u64::MAX),
                len: ByteLen::new(PAGE),
            },
            AddressSpaceError::CapacityExceeded { limit: 4 },
            AddressSpaceError::EpochExhausted,
        ];
        for err in errors {
            assert_ne!(err.to_string(), "");
        }
    }

    #[test]
    fn exact_adjacent_cuts_exact_edge_trims_and_virtual_from_raw_are_exact() {
        assert_eq!(
            <GpuVAddr as VirtualAddress>::from_raw(0x1234_5000),
            GpuVAddr::new(0x1234_5000)
        );
        assert_eq!(
            <DeviceAddr as VirtualAddress>::from_raw(0x2345_6000),
            DeviceAddr::new(0x2345_6000)
        );

        let mut space =
            GmmuAddressSpace::with_config(test_handle(0), MappingEpochClock::new(), 20, 16)
                .unwrap();
        let first = space
            .map(
                GpuVAddr::new(0x1000),
                GuestPAddr::new(0x10_0000),
                ByteLen::new(PAGE),
            )
            .unwrap();
        assert_eq!(first.replaced, Vec::new());

        let adjacent = space
            .map(
                GpuVAddr::new(0x2000),
                GuestPAddr::new(0x20_0000),
                ByteLen::new(2 * PAGE),
            )
            .unwrap();
        assert_eq!(adjacent.replaced, Vec::new());
        assert_eq!(space.mapping_count(), 2);

        let left_exact = space
            .unmap(GpuVAddr::new(0x2000), ByteLen::new(PAGE))
            .unwrap();
        assert!(left_exact.changed);
        assert_eq!(
            left_exact.removed,
            vec![PhysicalRange {
                paddr: GuestPAddr::new(0x20_0000),
                len: ByteLen::new(PAGE),
            }]
        );
        assert_eq!(space.mapping_count(), 2);

        let _ = space
            .map(
                GpuVAddr::new(0x3000),
                GuestPAddr::new(0x30_0000),
                ByteLen::new(2 * PAGE),
            )
            .unwrap();
        let right_exact = space
            .unmap(GpuVAddr::new(0x4000), ByteLen::new(PAGE))
            .unwrap();
        assert!(right_exact.changed);
        assert_eq!(
            right_exact.removed,
            vec![PhysicalRange {
                paddr: GuestPAddr::new(0x30_1000),
                len: ByteLen::new(PAGE),
            }]
        );
        assert_eq!(space.mapping_count(), 2);

        let full_exact = space
            .unmap(GpuVAddr::new(0x3000), ByteLen::new(PAGE))
            .unwrap();
        assert!(full_exact.changed);
        assert_eq!(space.mapping_count(), 1);
    }

    #[test]
    fn validate_byte_span_rejects_limit_start_when_zero_len_and_empty_span_is_not_fully_mapped() {
        let mut space =
            GmmuAddressSpace::with_config(test_handle(0), MappingEpochClock::new(), 16, 16)
                .unwrap();
        let limit = space.address_limit();
        space
            .map(
                GpuVAddr::new(limit - PAGE),
                GuestPAddr::new(0x10_0000),
                ByteLen::new(PAGE),
            )
            .unwrap();

        let empty_inside = space
            .validate_span(GpuVAddr::new(limit - 1), ByteLen::ZERO)
            .unwrap();
        assert!(!empty_inside.is_fully_mapped());
        assert!(!empty_inside.has_unmapped());
        assert_eq!(
            space
                .translate_span(GpuVAddr::new(limit - 1), ByteLen::ZERO)
                .unwrap()
                .count(),
            0
        );

        assert_eq!(
            space
                .translate_span(GpuVAddr::new(limit), ByteLen::ZERO)
                .unwrap_err(),
            AddressSpaceError::OutOfRange {
                start: limit,
                len: 0,
                limit,
            }
        );
        assert_eq!(
            space
                .validate_span(GpuVAddr::new(limit), ByteLen::ZERO)
                .unwrap_err(),
            AddressSpaceError::OutOfRange {
                start: limit,
                len: 0,
                limit,
            }
        );
    }

    #[test]
    fn map_coalesces_adjacent_and_bridged_contiguous_mappings_under_cap() {
        let mut cap1 =
            GmmuAddressSpace::with_config(test_handle(1), MappingEpochClock::new(), 20, 1).unwrap();
        cap1.map(
            GpuVAddr::new(0x2000),
            GuestPAddr::new(0x20_0000),
            ByteLen::new(PAGE),
        )
        .unwrap();
        cap1.map(
            GpuVAddr::new(0x1000),
            GuestPAddr::new(0x1f_f000),
            ByteLen::new(PAGE),
        )
        .unwrap();
        assert_eq!(cap1.mapping_count(), 1);

        cap1.map(
            GpuVAddr::new(0x3000),
            GuestPAddr::new(0x20_1000),
            ByteLen::new(PAGE),
        )
        .unwrap();
        assert_eq!(cap1.mapping_count(), 1);
        assert_eq!(
            cap1.map(
                GpuVAddr::new(0x4000),
                GuestPAddr::new(0x90_0000),
                ByteLen::new(PAGE),
            )
            .unwrap_err(),
            AddressSpaceError::CapacityExceeded { limit: 1 }
        );
        let merged = cap1
            .validate_span(GpuVAddr::new(0x1000), ByteLen::new(3 * PAGE))
            .unwrap();
        assert!(merged.is_fully_mapped());
        assert_eq!(merged.segments_at_validation().len(), 1);

        let mut cap2 =
            GmmuAddressSpace::with_config(test_handle(2), MappingEpochClock::new(), 20, 2).unwrap();
        cap2.map(
            GpuVAddr::new(0x1000),
            GuestPAddr::new(0x10_0000),
            ByteLen::new(PAGE),
        )
        .unwrap();
        cap2.map(
            GpuVAddr::new(0x3000),
            GuestPAddr::new(0x10_2000),
            ByteLen::new(PAGE),
        )
        .unwrap();
        assert_eq!(cap2.mapping_count(), 2);
        cap2.map(
            GpuVAddr::new(0x2000),
            GuestPAddr::new(0x10_1000),
            ByteLen::new(PAGE),
        )
        .unwrap();
        assert_eq!(cap2.mapping_count(), 1);
    }

    #[test]
    fn map_coalesces_split_remnants_when_contiguous_and_preserves_split_when_not() {
        let mut cap1 =
            GmmuAddressSpace::with_config(test_handle(3), MappingEpochClock::new(), 20, 1).unwrap();
        cap1.map(
            GpuVAddr::new(0x1000),
            GuestPAddr::new(0x10_0000),
            ByteLen::new(3 * PAGE),
        )
        .unwrap();

        // Contiguous middle, tail, and head overwrites coalesce with plan_cut remnants.
        cap1.map(
            GpuVAddr::new(0x2000),
            GuestPAddr::new(0x10_1000),
            ByteLen::new(PAGE),
        )
        .unwrap();
        assert_eq!(cap1.mapping_count(), 1);

        cap1.map(
            GpuVAddr::new(0x3000),
            GuestPAddr::new(0x10_2000),
            ByteLen::new(PAGE),
        )
        .unwrap();
        assert_eq!(cap1.mapping_count(), 1);

        cap1.map(
            GpuVAddr::new(0x1000),
            GuestPAddr::new(0x10_0000),
            ByteLen::new(PAGE),
        )
        .unwrap();
        assert_eq!(cap1.mapping_count(), 1);

        assert_eq!(
            cap1.map(
                GpuVAddr::new(0x3000),
                GuestPAddr::new(0x50_0000),
                ByteLen::new(PAGE),
            )
            .unwrap_err(),
            AddressSpaceError::CapacityExceeded { limit: 1 }
        );
        assert_eq!(
            cap1.map(
                GpuVAddr::new(0x1000),
                GuestPAddr::new(0x50_0000),
                ByteLen::new(PAGE),
            )
            .unwrap_err(),
            AddressSpaceError::CapacityExceeded { limit: 1 }
        );

        let mut cap3 =
            GmmuAddressSpace::with_config(test_handle(4), MappingEpochClock::new(), 20, 3).unwrap();
        cap3.map(
            GpuVAddr::new(0x1000),
            GuestPAddr::new(0x10_0000),
            ByteLen::new(3 * PAGE),
        )
        .unwrap();
        cap3.map(
            GpuVAddr::new(0x2000),
            GuestPAddr::new(0x70_0000),
            ByteLen::new(PAGE),
        )
        .unwrap();
        assert_eq!(cap3.mapping_count(), 3);
    }
}
