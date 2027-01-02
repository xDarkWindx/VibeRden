//! Storage buffers taken for landing whose bytes have not reached guest RAM yet.
//!
//! A landing takes the dirty record, waits for the GPU copy and only then writes guest RAM. Until
//! that write, another thread that finds no dirty record must neither read RAM (the bytes are old)
//! nor report the page as landed (the ledger still names the GPU as its producer): it waits here.
//! Waiting holds no landing, so two landings can never wait for each other.

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex, PoisonError};
use std::thread::{self, ThreadId};

use crate::resident_surfaces::{ChunkBloom, ranges_overlap};

/// The buffer of one taken record, with its page-level and exact physical `(paddr, len)` ranges.
pub(super) struct TakenBuffer {
    pub(super) content_id: u64,
    pub(super) pages: Arc<[(u64, u64)]>,
    pub(super) bytes: Arc<[(u64, u64)]>,
}

struct Land {
    id: u64,
    thread: ThreadId,
    buffers: Vec<TakenBuffer>,
}

#[derive(Default)]
struct Table {
    next_id: u64,
    lands: Vec<Land>,
}

/// Landings between taking their dirty records and writing guest RAM.
pub(super) struct LandsInFlight {
    count: AtomicU64,
    bbox_min: AtomicU64,
    bbox_max: AtomicU64,
    pa_bloom: ChunkBloom,
    waits: AtomicU64,
    table: Mutex<Table>,
    finished: Condvar,
}

impl Default for LandsInFlight {
    fn default() -> Self {
        Self {
            count: AtomicU64::new(0),
            bbox_min: AtomicU64::new(u64::MAX),
            bbox_max: AtomicU64::new(0),
            pa_bloom: ChunkBloom::default(),
            waits: AtomicU64::new(0),
            table: Mutex::new(Table::default()),
            finished: Condvar::new(),
        }
    }
}

/// One landing in flight; dropping it, after the commit or on failure, wakes the waiting threads.
#[must_use = "the landing counts as finished as soon as this is dropped"]
pub(super) struct InFlightLand {
    lands: Arc<LandsInFlight>,
    id: u64,
}

impl LandsInFlight {
    pub(super) fn count(&self) -> u64 {
        self.count.load(Ordering::Acquire)
    }

    /// Lock-free conservative physical overlap check against all currently in-flight landings.
    /// Returns `false` only when `[start, start + len)` is proven disjoint from every in-flight
    /// landing's page-aligned physical ranges (a superset of its exact byte ranges).
    #[inline]
    pub(super) fn may_overlap_phys_lockfree(&self, start: u64, len: u64) -> bool {
        if len == 0 || self.count.load(Ordering::Acquire) == 0 {
            return false;
        }
        let end = start.saturating_add(len);
        start < self.bbox_max.load(Ordering::Acquire)
            && self.bbox_min.load(Ordering::Acquire) < end
            && self.pa_bloom.may_overlap_range(start, len)
    }

    /// Times a thread waited for another thread's landing.
    pub(super) fn waits(&self) -> u64 {
        self.waits.load(Ordering::Relaxed)
    }

    /// Whether some thread, this one included, has writes to the buffer `content_id` that are not in
    /// guest RAM yet.
    pub(super) fn holds(&self, content_id: u64) -> bool {
        self.count() != 0
            && (self.table.lock())
                .unwrap_or_else(PoisonError::into_inner)
                .lands
                .iter()
                .flat_map(|land| &land.buffers)
                .any(|buffer| buffer.content_id == content_id)
    }

    /// Whether another thread is landing bytes in `phys_ranges`. The thread that owns a landing is
    /// excluded because committing it goes through the same memory paths.
    pub(super) fn overlaps_other_thread(&self, phys_ranges: &[(u64, u64)], exact: bool) -> bool {
        if self.count() == 0
            || !phys_ranges
                .iter()
                .any(|&(start, len)| self.may_overlap_phys_lockfree(start, len))
        {
            return false;
        }
        Self::overlaps(
            &self.table.lock().unwrap_or_else(PoisonError::into_inner),
            phys_ranges,
            exact,
        )
    }

    fn overlaps(table: &Table, phys_ranges: &[(u64, u64)], exact: bool) -> bool {
        let this_thread = thread::current().id();
        table
            .lands
            .iter()
            .filter(|land| land.thread != this_thread)
            .flat_map(|land| &land.buffers)
            .any(|buffer| {
                let ranges = if exact { &buffer.bytes } else { &buffer.pages };
                ranges_overlap(ranges, phys_ranges)
            })
    }

    /// Waits until no other thread is landing bytes in `phys_ranges`.
    pub(super) fn wait_for_other_threads(&self, phys_ranges: &[(u64, u64)], exact: bool) {
        let mut table = self.table.lock().unwrap_or_else(PoisonError::into_inner);
        if !Self::overlaps(&table, phys_ranges, exact) {
            return;
        }
        self.waits.fetch_add(1, Ordering::Relaxed);
        while Self::overlaps(&table, phys_ranges, exact) {
            table = self
                .finished
                .wait(table)
                .unwrap_or_else(PoisonError::into_inner);
        }
    }

    /// Registers a landing. Call it while the dirty records are still locked, so that no thread can
    /// see the record gone and the landing missing.
    pub(super) fn begin(self: &Arc<Self>, buffers: Vec<TakenBuffer>) -> InFlightLand {
        let mut table = self.table.lock().unwrap_or_else(PoisonError::into_inner);
        let id = table.next_id;
        table.next_id = id.wrapping_add(1);
        let mut min_pa = u64::MAX;
        let mut max_pa = 0_u64;
        for buf in &buffers {
            for &(start, len) in buf.pages.iter() {
                if len == 0 {
                    continue;
                }
                self.pa_bloom.insert_range(start, len);
                min_pa = min_pa.min(start);
                max_pa = max_pa.max(start.saturating_add(len));
            }
        }
        if min_pa < max_pa {
            self.bbox_min.fetch_min(min_pa, Ordering::AcqRel);
            self.bbox_max.fetch_max(max_pa, Ordering::AcqRel);
        }
        table.lands.push(Land {
            id,
            thread: thread::current().id(),
            buffers,
        });
        self.count
            .store(table.lands.len() as u64, Ordering::Release);
        InFlightLand {
            lands: Arc::clone(self),
            id,
        }
    }
}

impl std::fmt::Debug for InFlightLand {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("InFlightLand")
            .field("id", &self.id)
            .finish_non_exhaustive()
    }
}

impl Drop for InFlightLand {
    fn drop(&mut self) {
        let mut table = self
            .lands
            .table
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        table.lands.retain(|land| land.id != self.id);
        let mut min_pa = u64::MAX;
        let mut max_pa = 0_u64;
        self.lands.pa_bloom.rebuild_from_ranges(
            table
                .lands
                .iter()
                .flat_map(|land| land.buffers.iter())
                .flat_map(|buf| buf.pages.iter().copied())
                .filter(|&(_, len)| len > 0)
                .inspect(|&(start, len)| {
                    min_pa = min_pa.min(start);
                    max_pa = max_pa.max(start.saturating_add(len));
                }),
        );
        self.lands.bbox_min.store(min_pa, Ordering::Release);
        self.lands.bbox_max.store(max_pa, Ordering::Release);
        self.lands
            .count
            .store(table.lands.len() as u64, Ordering::Release);
        drop(table);
        self.lands.finished.notify_all();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn taken(cid: u64, pages: &[(u64, u64)]) -> TakenBuffer {
        let arc: Arc<[(u64, u64)]> = Arc::from(pages);
        TakenBuffer {
            content_id: cid,
            pages: Arc::clone(&arc),
            bytes: arc,
        }
    }

    #[test]
    fn in_flight_lockfree_filter_tracks_begin_and_drop() {
        let lands = Arc::new(LandsInFlight::default());
        assert!(!lands.may_overlap_phys_lockfree(0x1000_0000, 0x1000));

        let g1 = lands.begin(vec![taken(1, &[(0x1000_0000, 0x2000)])]);
        assert!(lands.may_overlap_phys_lockfree(0x1000_1000, 0x1000));
        assert!(!lands.may_overlap_phys_lockfree(0x2000_0000, 0x1000));

        let g2 = lands.begin(vec![taken(2, &[(0x4000_0000, 0x1000)])]);
        assert!(lands.may_overlap_phys_lockfree(0x1000_0000, 0x1000));
        assert!(lands.may_overlap_phys_lockfree(0x4000_0000, 0x1000));
        assert!(!lands.may_overlap_phys_lockfree(0x2800_0000, 0x1000));

        drop(g1);
        assert!(!lands.may_overlap_phys_lockfree(0x1000_0000, 0x1000));
        assert!(lands.may_overlap_phys_lockfree(0x4000_0000, 0x1000));

        drop(g2);
        assert!(!lands.may_overlap_phys_lockfree(0x4000_0000, 0x1000));
    }
}
