//! Physical 64-byte granule exclusive monitor (`1.3.1b`, rank `3b` leaf lock).
//!
//! Tracks per-core reservations keyed by `paddr >> 6` under a leaf `Mutex` acquired strictly
//! inside `SessionCoherenceGate -> 3b` during Phase 2 commits, or standalone in `clear_exclusive`.
//! Never acquires any other lock and never blocks on GPU fences (`[B3]`).

use std::fmt;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Mutex, MutexGuard, TryLockError};

use viberden_types::{ByteLen, GuestPAddr};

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

fn invalidate_slots_for_range(slots: &mut [Option<u64>], paddr: GuestPAddr, len: ByteLen) {
    let Some((start_g, end_g)) = granule_bounds(paddr, len) else {
        return;
    };
    for slot in slots {
        if let Some(g) = *slot
            && g >= start_g
            && g <= end_g
        {
            *slot = None;
        }
    }
}

/// Session-owned physical exclusive monitor (`Send + Sync`, leaf lock rank `3b`).
pub struct PhysicalExclusiveMonitor {
    processor_count: u32,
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
            reservations: Mutex::new(vec![None; count]),
            poison_errors: AtomicU64::new(0),
        }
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

    /// Records a 64-byte physical granule reservation for `core_id`.
    ///
    /// Returns `false` if `core_id >= processor_count` or the monitor lock is poisoned.
    pub fn mark_granule(&self, core_id: u32, paddr: GuestPAddr) -> bool {
        let Ok(idx) = usize::try_from(core_id) else {
            return false;
        };
        let Some(mut slots) = self.lock_reservations() else {
            return false;
        };
        let Some(slot) = slots.get_mut(idx) else {
            return false;
        };
        *slot = Some(Self::granule_for_paddr(paddr));
        true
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
            *slot = None;
            return false;
        }
        *slot = None;
        invalidate_slots_for_range(&mut slots, paddr, len);
        true
    }

    /// Indivisibly validates `core_id`'s reservation under leaf lock `3b`, invokes `commit_fn` to
    /// compare `expected` and write physical RAM, and invalidates all overlapping granules across
    /// every core iff `commit_fn` committed (`Ok(true)`).
    pub(crate) fn commit_segments_with_lock<E, F>(
        &self,
        core_id: u32,
        segments: &[GuestMappedSegment],
        commit_fn: F,
    ) -> Result<bool, E>
    where
        F: FnOnce() -> Result<bool, E>,
    {
        let Ok(idx) = usize::try_from(core_id) else {
            return Ok(false);
        };
        let Some(first) = segments.first() else {
            return Ok(false);
        };
        let Some(mut slots) = self.lock_reservations() else {
            return Ok(false);
        };
        let expected = Self::granule_for_paddr(first.paddr);
        let Some(slot) = slots.get_mut(idx) else {
            return Ok(false);
        };
        if *slot != Some(expected) {
            *slot = None;
            return Ok(false);
        }
        let committed = commit_fn()?;
        if let Some(local) = slots.get_mut(idx) {
            *local = None;
        }
        if committed {
            for seg in segments {
                invalidate_slots_for_range(&mut slots, seg.paddr, seg.len);
            }
        }
        Ok(committed)
    }

    /// Clears only `core_id`'s local exclusive reservation (acquires leaf `3b` only).
    pub fn clear_processor(&self, core_id: u32) {
        let Ok(idx) = usize::try_from(core_id) else {
            return;
        };
        if let Some(mut slots) = self.lock_reservations()
            && let Some(slot) = slots.get_mut(idx)
        {
            *slot = None;
        }
    }

    /// Clears every processor's exclusive reservation.
    pub fn clear_all(&self) {
        if let Some(mut slots) = self.lock_reservations() {
            for slot in slots.iter_mut() {
                *slot = None;
            }
        }
    }

    /// Invalidates all reservations whose 64-byte physical granule overlaps `[paddr, paddr + len)`.
    pub fn invalidate_physical_range(&self, paddr: GuestPAddr, len: ByteLen) {
        if len.is_zero() {
            return;
        }
        if let Some(mut slots) = self.lock_reservations() {
            invalidate_slots_for_range(&mut slots, paddr, len);
        }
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
