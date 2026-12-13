//! Physical 64-byte granule exclusive monitor (`1.3.1b`, rank `3b` leaf lock).
//!
//! Tracks per-core reservations keyed by `paddr >> 6` under a leaf `Mutex` acquired strictly
//! inside `SessionCoherenceGate -> 3b` during Phase 2 commits, or standalone in `clear_exclusive`.
//! Never acquires any other lock and never blocks on GPU fences (`[B3]`).

use std::fmt;
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};
use std::sync::{Mutex, MutexGuard, TryLockError};

use viberden_types::{ByteLen, GUEST_PAGE_SHIFT, GuestPAddr, PageIndex};

use crate::coherence::GuestMappedSegment;

/// Architectural exclusive monitor granule size in bytes on Switch 1/2 (AArch64 cache line).
pub const EXCLUSIVE_GRANULE_BYTES: u64 = 64;
const EXCLUSIVE_GRANULE_SHIFT: u32 = 6;

/// Physical 64-byte granule reservation held by a virtual CPU core.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct ExclusiveReservation {
    granule: u64,
}

impl ExclusiveReservation {
    /// Computes the 64-byte physical granule containing `paddr`.
    #[must_use]
    pub const fn from_paddr(paddr: GuestPAddr) -> Self {
        Self {
            granule: paddr.get() >> EXCLUSIVE_GRANULE_SHIFT,
        }
    }

    /// Returns the raw granule index (`paddr >> 6`).
    #[must_use]
    pub const fn granule(self) -> u64 {
        self.granule
    }

    /// Returns the 64-byte-aligned base physical address of this granule.
    #[must_use]
    pub const fn base_paddr(self) -> GuestPAddr {
        GuestPAddr::new(self.granule << EXCLUSIVE_GRANULE_SHIFT)
    }
}

/// Hook notified during Phase 2 physical RAM commits to invalidate overlapping reservations.
pub trait ExclusiveCommitHook {
    /// Invalidates all exclusive reservations overlapping `[paddr, paddr + len)`.
    fn on_physical_write(&self, paddr: GuestPAddr, len: ByteLen);
}

fn granule_bounds(paddr: GuestPAddr, len: ByteLen) -> Option<(u64, u64)> {
    if len.is_zero() {
        return None;
    }
    let last_byte = paddr.get().saturating_add(len.get().saturating_sub(1));
    Some((
        paddr.get() >> EXCLUSIVE_GRANULE_SHIFT,
        last_byte >> EXCLUSIVE_GRANULE_SHIFT,
    ))
}

fn push_unique_page(pages: &mut Vec<PageIndex>, page: PageIndex) {
    if !pages.contains(&page) {
        pages.push(page);
    }
}

fn invalidate_slots_for_range_collecting(
    slots: &mut [Option<u64>],
    paddr: GuestPAddr,
    len: ByteLen,
    cleared: &mut Vec<PageIndex>,
) -> u32 {
    let Some((start_g, end_g)) = granule_bounds(paddr, len) else {
        return 0;
    };
    let mut removed = 0_u32;
    for slot in slots {
        if let Some(g) = *slot
            && g >= start_g
            && g <= end_g
        {
            *slot = None;
            removed = removed.saturating_add(1);
            push_unique_page(cleared, PhysicalExclusiveMonitor::granule_to_guest_page(g));
        }
    }
    removed
}

/// Session-owned physical exclusive monitor (`Send + Sync`, leaf lock rank `3b`).
pub struct PhysicalExclusiveMonitor {
    processor_count: u32,
    active_count: AtomicU32,
    reservations: Mutex<Vec<Option<u64>>>,
    poison_errors: AtomicU64,
}

impl PhysicalExclusiveMonitor {
    /// Creates a clean monitor with `processor_count` per-core reservation slots.
    #[must_use]
    pub fn new(processor_count: u32) -> Self {
        let count = usize::try_from(processor_count).unwrap_or(0);
        Self {
            processor_count,
            active_count: AtomicU32::new(0),
            reservations: Mutex::new(vec![None; count]),
            poison_errors: AtomicU64::new(0),
        }
    }

    /// Returns `true` when at least one core currently holds an exclusive reservation.
    #[must_use]
    pub fn has_active_reservations(&self) -> bool {
        self.active_count.load(Ordering::Acquire) != 0
    }

    /// Returns the number of cores currently holding an active exclusive reservation.
    #[must_use]
    pub fn active_count(&self) -> u32 {
        self.active_count.load(Ordering::Acquire)
    }

    /// Maps a 64-byte physical granule index (`paddr >> 6`) to its 4 KiB guest physical page index.
    #[must_use]
    pub const fn granule_to_guest_page(granule: u64) -> PageIndex {
        PageIndex::new((granule << EXCLUSIVE_GRANULE_SHIFT) >> GUEST_PAGE_SHIFT)
    }

    /// Returns the number of poisoned mutex acquisitions observed by this monitor.
    #[must_use]
    pub fn poison_errors(&self) -> u64 {
        self.poison_errors.load(Ordering::Relaxed)
    }

    fn lock_reservations(&self) -> Option<MutexGuard<'_, Vec<Option<u64>>>> {
        if let Ok(guard) = self.reservations.lock() {
            Some(guard)
        } else {
            self.poison_errors.fetch_add(1, Ordering::Relaxed);
            None
        }
    }

    /// Returns the fixed number of virtual CPU cores tracked by this monitor.
    #[must_use]
    pub const fn processor_count(&self) -> u32 {
        self.processor_count
    }

    /// Returns the 64-byte physical granule index (`paddr >> 6`) for `paddr`.
    #[must_use]
    pub const fn granule_for_paddr(paddr: GuestPAddr) -> u64 {
        paddr.get() >> EXCLUSIVE_GRANULE_SHIFT
    }

    /// Returns the active reservation for `core_id`, if any.
    #[must_use]
    pub fn reservation_of(&self, core_id: u32) -> Option<ExclusiveReservation> {
        let idx = usize::try_from(core_id).ok()?;
        let slots = self.lock_reservations()?;
        let granule = (*slots.get(idx)?)?;
        Some(ExclusiveReservation { granule })
    }

    /// Records a 64-byte physical granule reservation for `core_id`, returning `Some(prev_page)`
    /// on success or `None` if `core_id >= processor_count` or the monitor lock is poisoned.
    pub fn mark_granule_returning_prev(
        &self,
        core_id: u32,
        paddr: GuestPAddr,
    ) -> Option<Option<PageIndex>> {
        let idx = usize::try_from(core_id).ok()?;
        let mut slots = self.lock_reservations()?;
        let slot = slots.get_mut(idx)?;
        let prev = slot.replace(Self::granule_for_paddr(paddr));
        if prev.is_none() {
            self.active_count.fetch_add(1, Ordering::Release);
        }
        Some(prev.map(Self::granule_to_guest_page))
    }

    /// Records a 64-byte physical granule reservation for `core_id`.
    ///
    /// Returns `false` if `core_id >= processor_count` or the monitor lock is poisoned.
    pub fn mark_granule(&self, core_id: u32, paddr: GuestPAddr) -> bool {
        self.mark_granule_returning_prev(core_id, paddr).is_some()
    }

    /// Checks whether `core_id` holds the reservation for `paddr`; if valid, invalidates all
    /// overlapping 64-byte granules across every core and returns `true`.
    ///
    /// On failure, clears only `core_id`'s local reservation and returns `false`.
    pub fn check_and_clear_on_commit(&self, core_id: u32, paddr: GuestPAddr, len: ByteLen) -> bool {
        let Ok(idx) = usize::try_from(core_id) else {
            return false;
        };
        let Some(mut slots) = self.lock_reservations() else {
            return false;
        };
        let expected = Self::granule_for_paddr(paddr);
        let Some(slot) = slots.get_mut(idx) else {
            return false;
        };
        if *slot != Some(expected) {
            if slot.take().is_some() {
                self.active_count.fetch_sub(1, Ordering::Release);
            }
            return false;
        }
        *slot = None;
        let mut cleared = Vec::new();
        let removed = 1_u32.saturating_add(invalidate_slots_for_range_collecting(
            &mut slots,
            paddr,
            len,
            &mut cleared,
        ));
        self.active_count.fetch_sub(removed, Ordering::Release);
        true
    }

    /// Indivisibly validates `core_id`'s reservation under leaf lock `3b`, invokes `commit_fn` to
    /// compare `expected` and write physical RAM, and invalidates all overlapping granules across
    /// every core iff `commit_fn` committed (`Ok(true)`).
    ///
    /// Returns `(committed, cleared_pages)` where `cleared_pages` lists every 4 KiB guest physical
    /// page whose reservation was cleared (including `core_id`'s local reservation on both commit
    /// and failure, plus any other core's invalidated page on commit).
    pub(crate) fn commit_segments_with_lock<E, F>(
        &self,
        core_id: u32,
        segments: &[GuestMappedSegment],
        commit_fn: F,
    ) -> Result<(bool, Vec<PageIndex>), E>
    where
        F: FnOnce() -> Result<bool, E>,
    {
        let Ok(idx) = usize::try_from(core_id) else {
            return Ok((false, Vec::new()));
        };
        let Some(first) = segments.first() else {
            return Ok((false, Vec::new()));
        };
        let Some(mut slots) = self.lock_reservations() else {
            return Ok((false, Vec::new()));
        };
        let expected = Self::granule_for_paddr(first.paddr);
        let Some(slot) = slots.get_mut(idx) else {
            return Ok((false, Vec::new()));
        };
        let mut cleared = Vec::new();
        if *slot != Some(expected) {
            if let Some(old_g) = slot.take() {
                self.active_count.fetch_sub(1, Ordering::Release);
                push_unique_page(&mut cleared, Self::granule_to_guest_page(old_g));
            }
            return Ok((false, cleared));
        }
        let committed = commit_fn()?;
        let mut removed = 0_u32;
        if let Some(local) = slots.get_mut(idx)
            && let Some(old_g) = local.take()
        {
            removed = removed.saturating_add(1);
            push_unique_page(&mut cleared, Self::granule_to_guest_page(old_g));
        }
        if committed {
            for seg in segments {
                removed = removed.saturating_add(invalidate_slots_for_range_collecting(
                    &mut slots,
                    seg.paddr,
                    seg.len,
                    &mut cleared,
                ));
            }
        }
        self.active_count.fetch_sub(removed, Ordering::Release);
        Ok((committed, cleared))
    }

    /// Clears only `core_id`'s local exclusive reservation (acquires leaf `3b` only) and returns
    /// the previously reserved 4 KiB physical page, if any.
    pub fn clear_core_returning_prev(&self, core_id: u32) -> Option<PageIndex> {
        if self.active_count.load(Ordering::Acquire) == 0 {
            return None;
        }
        let idx = usize::try_from(core_id).ok()?;
        let mut slots = self.lock_reservations()?;
        let old_g = slots.get_mut(idx)?.take()?;
        self.active_count.fetch_sub(1, Ordering::Release);
        Some(Self::granule_to_guest_page(old_g))
    }

    /// Clears only `core_id`'s local exclusive reservation (acquires leaf `3b` only).
    pub fn clear_processor(&self, core_id: u32) {
        let _ = self.clear_core_returning_prev(core_id);
    }

    /// Clears every processor's exclusive reservation.
    pub fn clear_all(&self) {
        if self.active_count.load(Ordering::Acquire) == 0 {
            return;
        }
        if let Some(mut slots) = self.lock_reservations() {
            for slot in slots.iter_mut() {
                *slot = None;
            }
            self.active_count.store(0, Ordering::Release);
        }
    }

    /// Invalidates all reservations whose 64-byte physical granule overlaps `[paddr, paddr + len)`,
    /// returning the unique 4 KiB guest physical pages whose reservations were cleared.
    #[must_use]
    pub fn invalidate_physical_range_returning_cleared(
        &self,
        paddr: GuestPAddr,
        len: ByteLen,
    ) -> Vec<PageIndex> {
        if len.is_zero() {
            return Vec::new();
        }
        if self.active_count.load(Ordering::Acquire) == 0 {
            return Vec::new();
        }
        let mut cleared = Vec::new();
        if let Some(mut slots) = self.lock_reservations() {
            let removed =
                invalidate_slots_for_range_collecting(&mut slots, paddr, len, &mut cleared);
            if removed != 0 {
                self.active_count.fetch_sub(removed, Ordering::Release);
            }
        }
        cleared
    }

    /// Invalidates all reservations whose 64-byte physical granule overlaps `[paddr, paddr + len)`.
    pub fn invalidate_physical_range(&self, paddr: GuestPAddr, len: ByteLen) {
        let _ = self.invalidate_physical_range_returning_cleared(paddr, len);
    }

    /// Returns a snapshot of all unique 4 KiB guest physical pages currently reserved by any core.
    #[must_use]
    pub fn snapshot_reserved_pages(&self) -> Vec<PageIndex> {
        if self.active_count.load(Ordering::Acquire) == 0 {
            return Vec::new();
        }
        let mut pages = Vec::new();
        if let Some(slots) = self.lock_reservations() {
            for &slot in slots.iter() {
                if let Some(g) = slot {
                    push_unique_page(&mut pages, Self::granule_to_guest_page(g));
                }
            }
        }
        pages
    }

    /// Returns `true` when the leaf `3b` monitor mutex is currently unlocked.
    #[must_use]
    pub fn try_lock_is_free(&self) -> bool {
        match self.reservations.try_lock() {
            Ok(_guard) => true,
            Err(TryLockError::WouldBlock) => false,
            Err(TryLockError::Poisoned(_)) => {
                self.poison_errors.fetch_add(1, Ordering::Relaxed);
                false
            }
        }
    }
}

impl ExclusiveCommitHook for PhysicalExclusiveMonitor {
    fn on_physical_write(&self, paddr: GuestPAddr, len: ByteLen) {
        self.invalidate_physical_range(paddr, len);
    }
}

impl fmt::Debug for PhysicalExclusiveMonitor {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("PhysicalExclusiveMonitor")
            .field("processor_count", &self.processor_count)
            .finish_non_exhaustive()
    }
}
