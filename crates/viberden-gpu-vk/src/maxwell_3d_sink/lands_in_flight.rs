//! Storage buffers taken for landing whose bytes have not reached guest RAM yet.
//!
//! A landing takes the dirty record, waits for the GPU copy and only then writes guest RAM. Until
//! that write, another thread that finds no dirty record must neither read RAM (the bytes are old)
//! nor report the page as landed (the ledger still names the GPU as its producer): it waits here.
//! Waiting holds no landing, so two landings can never wait for each other.

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex, PoisonError};
use std::thread::{self, ThreadId};

use crate::resident_surfaces::ranges_overlap;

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
#[derive(Default)]
pub(super) struct LandsInFlight {
    count: AtomicU64,
    waits: AtomicU64,
    table: Mutex<Table>,
    finished: Condvar,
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
        self.count() != 0
            && Self::overlaps(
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
        self.lands
            .count
            .store(table.lands.len() as u64, Ordering::Release);
        drop(table);
        self.lands.finished.notify_all();
    }
}
