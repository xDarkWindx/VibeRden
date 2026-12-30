//! What a thread may know of a guest page without the coherence gate, and when it may write there.
//!
//! Most small writes of the GPU go to pages of plain guest memory, where the gate has nothing to
//! decide: no cache watches them and no producer holds them. Such a page is *open*. A write to it
//! needs no gate, only that whoever closes the page, with the gate in hand, waits for it.

use std::ops::Deref;
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering, fence};

use viberden_types::ContentEpoch;

use crate::page_ledger::{
    PAGE_STAMP_CLOSED_BIT, PAGE_STAMP_EPOCH_MASK, PAGE_STAMP_GPU_DIRTY_BIT,
    PAGE_STAMP_LEFT_CLOSED_BIT,
};

/// Looks at the count of writes this often before it lets another thread run.
const SPINS_BEFORE_YIELD: u32 = 256;

/// The stamp of every guest page ([`crate::PageLedger::packed_page_stamp`]), readable without the
/// gate. The epoch of an open page may be newer here than in the ledger, which takes it over.
#[derive(Debug)]
pub struct PageStampMirror {
    stamps: Box<[AtomicU64]>,
    /// Writes that are under way without the gate.
    writing: AtomicU32,
}

impl Deref for PageStampMirror {
    type Target = [AtomicU64];

    #[inline]
    fn deref(&self) -> &Self::Target {
        &self.stamps
    }
}

impl PageStampMirror {
    /// The stamps of `pages` pages that nobody wrote, watches or holds.
    #[must_use]
    pub fn new(pages: usize) -> Self {
        Self {
            stamps: (0..pages).map(|_| AtomicU64::new(0)).collect(),
            writing: AtomicU32::new(0),
        }
    }

    /// The stamp of `page` as a cache keeps it: its epoch, and whether a GPU producer holds it.
    #[inline]
    #[must_use]
    pub fn stamp(&self, page: u64) -> Option<u64> {
        let slot = self.stamps.get(usize::try_from(page).ok()?)?;
        Some(slot.load(Ordering::Acquire) & !(PAGE_STAMP_CLOSED_BIT | PAGE_STAMP_LEFT_CLOSED_BIT))
    }

    /// Raw packed stamp of `page` including `PAGE_STAMP_CLOSED_BIT`, `PAGE_STAMP_LEFT_CLOSED_BIT`,
    /// and `PAGE_STAMP_GPU_DIRTY_BIT`.
    #[inline]
    #[must_use]
    pub fn raw_stamp(&self, page: u64) -> Option<u64> {
        let slot = self.stamps.get(usize::try_from(page).ok()?)?;
        Some(slot.load(Ordering::Acquire))
    }

    /// Whether GPU inline writes may update `page` directly in backing DRAM without the coherence
    /// gate: no producer holds a byte of it and no cache has an active `Armed` watch on it.
    /// (`Volatile` and non-armed `left_closed` pages are open for ungated GPU inline writes.)
    #[inline]
    #[must_use]
    pub fn is_open(&self, page: u64) -> bool {
        let closed = PAGE_STAMP_CLOSED_BIT | PAGE_STAMP_GPU_DIRTY_BIT;
        self.stamps
            .get(usize::try_from(page).ok().unwrap_or(usize::MAX))
            .is_some_and(|slot| (slot.load(Ordering::Acquire) & closed) == 0)
    }

    /// The stamp of `page` while it is open for CPU software reads (including host fastmem PTE
    /// open). Whoever finds the same one after a read knows that nobody closed the page meanwhile,
    /// not even for a moment, as when a producer lands.
    #[inline]
    #[must_use]
    pub fn open_stamp(&self, page: u64) -> Option<u64> {
        let closed = PAGE_STAMP_CLOSED_BIT | PAGE_STAMP_GPU_DIRTY_BIT | PAGE_STAMP_LEFT_CLOSED_BIT;
        let slot = self.stamps.get(usize::try_from(page).ok()?)?;
        Some(slot.load(Ordering::Acquire)).filter(|stamp| stamp & closed == 0)
    }

    /// Begins a write without the gate. The gate must not be taken before the guard is dropped:
    /// its holder may be waiting for this very write.
    #[inline]
    #[must_use]
    pub fn begin_write(&self) -> UngatedWrite<'_> {
        self.writing.fetch_add(1, Ordering::SeqCst);
        // Pairs with the one of `wait_for_writes`: either this write sees what was changed before
        // that wait, or the wait sees this write.
        fence(Ordering::SeqCst);
        UngatedWrite { mirror: self }
    }

    /// Waits until no write is under way that may not have seen what the caller, who holds the
    /// gate, changed: a page that was closed, a mapping, a reservation.
    pub fn wait_for_writes(&self) {
        fence(Ordering::SeqCst);
        let mut looks = 0_u32;
        while self.writing.load(Ordering::Acquire) != 0 {
            looks = looks.saturating_add(1);
            if looks.is_multiple_of(SPINS_BEFORE_YIELD) {
                std::thread::yield_now();
            } else {
                std::hint::spin_loop();
            }
        }
    }
}

/// Takes over in `slot` what the ledger says of a page, with the gate held, and returns the epoch
/// that the page has now: one never goes back. `is_closing` is set when this closes the page, and
/// the caller then waits for the writes before anything goes by the page being closed.
#[inline]
pub(crate) fn settle(slot: &AtomicU64, packed: u64, is_closing: &mut bool) -> ContentEpoch {
    let merged = |old: u64| {
        let epoch = (old & PAGE_STAMP_EPOCH_MASK).max(packed & PAGE_STAMP_EPOCH_MASK);
        epoch | (packed & !PAGE_STAMP_EPOCH_MASK)
    };
    let old = slot.load(Ordering::Acquire);
    let new = if old & PAGE_STAMP_CLOSED_BIT != 0 {
        // No write is left on a page that was closed before. One that was closed a moment ago, as
        // the ledger named it twice, has all of `packed` already, and is not touched.
        let new = merged(old);
        if new != old {
            slot.store(new, Ordering::Release);
        }
        new
    } else {
        let (Ok(old) | Err(old)) =
            slot.try_update(Ordering::AcqRel, Ordering::Acquire, |old| Some(merged(old)));
        *is_closing |= packed & PAGE_STAMP_CLOSED_BIT != 0;
        merged(old)
    };
    ContentEpoch::new(new & PAGE_STAMP_EPOCH_MASK)
}

/// A write under way without the gate, until it is dropped.
#[derive(Debug)]
pub struct UngatedWrite<'a> {
    mirror: &'a PageStampMirror,
}

impl UngatedWrite<'_> {
    /// Whether every page of `[start_page, end_page)` is open. It stays so for this write.
    #[inline]
    #[must_use]
    pub fn are_open(&self, start_page: u64, end_page: u64) -> bool {
        (start_page..end_page).all(|page| self.mirror.is_open(page))
    }

    /// Tells of the bytes that were written to `[start_page, end_page)`.
    #[inline]
    pub fn publish(&self, start_page: u64, end_page: u64, epoch: ContentEpoch) {
        for page in start_page..end_page {
            let slot = usize::try_from(page).ok();
            if let Some(slot) = slot.and_then(|at| self.mirror.stamps.get(at)) {
                // The page may have been closed since: its holder waits, and keeps this epoch.
                let _ = slot.try_update(Ordering::AcqRel, Ordering::Acquire, |old| {
                    let newest = (old & PAGE_STAMP_EPOCH_MASK).max(epoch.get());
                    Some(newest | (old & !PAGE_STAMP_EPOCH_MASK))
                });
            }
        }
    }
}

impl Drop for UngatedWrite<'_> {
    #[inline]
    fn drop(&mut self) {
        self.mirror.writing.fetch_sub(1, Ordering::Release);
    }
}

#[cfg(test)]
mod tests {
    use std::sync::mpsc;
    use std::time::Duration;

    use viberden_types::{
        BufferHandle, ByteLen, FrameId, GUEST_PAGE_SIZE, GpuFenceSeq, GuestPAddr, HostPageSize,
        ImageHandle, PageIndex, WorkSeq,
    };

    use super::*;
    use crate::page_ledger::{
        EmulatorWriteKind, PageLedger, PageProtectionState, PageRewatchConfig, ProducerOwner,
        ResourceOwner,
    };

    const PAGES: u64 = 8;

    fn ledger() -> (PageLedger, PageStampMirror) {
        let host_page = HostPageSize::new(GUEST_PAGE_SIZE).unwrap();
        let ledger = PageLedger::new(PAGES, host_page, PageRewatchConfig::Always).unwrap();
        (ledger, PageStampMirror::new(8))
    }

    fn bytes(page: u64, at: u64, len: u64) -> (GuestPAddr, ByteLen) {
        let paddr = GuestPAddr::new(page.saturating_mul(GUEST_PAGE_SIZE).saturating_add(at));
        (paddr, ByteLen::new(len))
    }

    fn watch(ledger: &mut PageLedger, page: u64, at: u64) {
        let range = [bytes(page, at, 0x10)];
        let _ = ledger
            .arm_ro_and_snapshot_pages(&[PageIndex::new(page)], &range)
            .unwrap();
    }

    fn write(ledger: &mut PageLedger, page: u64) {
        let (paddr, len) = bytes(page, 0, 0x10);
        let _ = ledger
            .record_guest_ram_write(paddr, len, EmulatorWriteKind::CpuTrapWrite, None)
            .unwrap();
    }

    fn draw_to(ledger: &mut PageLedger, page: u64) {
        let (paddr, len) = bytes(page, 0, 0x100);
        let owner = ProducerOwner::Image(ImageHandle::from_raw_parts(7, 1).unwrap());
        let (work, fence) = (WorkSeq::new(1), GpuFenceSeq::new(1));
        let _ = ledger
            .mark_gpu_producer_batch_only(owner, paddr, len, work, fence)
            .unwrap();
    }

    fn is_open(mirror: &PageStampMirror, page: u64) -> bool {
        mirror.begin_write().are_open(page, page.saturating_add(1))
    }

    #[test]
    fn a_page_is_open_unless_it_is_watched_or_held_by_a_producer() {
        let (mut ledger, mirror) = ledger();
        write(&mut ledger, 0);
        watch(&mut ledger, 1, 0);
        draw_to(&mut ledger, 2);
        draw_to(&mut ledger, 3);
        // Beside what was drawn: a cache may go by its stamp, but a write there is still the
        // gate's to order with the producer.
        watch(&mut ledger, 3, 0x200);
        ledger.flush_dirty_page_stamps_into_mirror(&mirror);
        let open: Vec<bool> = (0..5).map(|page| is_open(&mirror, page)).collect();
        assert_eq!(open, [true, false, false, false, true]);
        assert_ne!(mirror.stamp(2).unwrap() & PAGE_STAMP_GPU_DIRTY_BIT, 0);
        assert_eq!(mirror.stamp(3).unwrap() & PAGE_STAMP_GPU_DIRTY_BIT, 0);
        assert_eq!(mirror.stamp(1).unwrap() & PAGE_STAMP_CLOSED_BIT, 0);
        assert!(!mirror.begin_write().are_open(0, 2));
        assert!(!is_open(&mirror, PAGES));

        // The write that the watch was for opens the page again.
        write(&mut ledger, 1);
        ledger.flush_dirty_page_stamps_into_mirror(&mirror);
        assert!(is_open(&mirror, 1));
        let (paddr, len) = bytes(1, 0, 0x10);
        let _ = ledger.rearm_write_watch(paddr, len).unwrap();
        ledger.flush_dirty_page_stamps_into_mirror(&mirror);
        assert!(!is_open(&mirror, 1));
    }

    #[test]
    fn a_page_is_closed_from_the_watch_of_a_cache_to_its_end() {
        let host_page = HostPageSize::new(GUEST_PAGE_SIZE).unwrap();
        let often_written = PageRewatchConfig::learned(1, 1).unwrap();
        let mut ledger = PageLedger::new(PAGES, host_page, often_written).unwrap();
        let mirror = PageStampMirror::new(8);
        let cache = ResourceOwner::Buffer(BufferHandle::from_raw_parts(3, 1).unwrap());
        let (paddr, len) = bytes(1, 0, 0x10);
        let _ = ledger.watch_write(cache, paddr, len).unwrap();
        ledger.flush_dirty_page_stamps_into_mirror(&mirror);
        assert!(!is_open(&mirror, 1));

        // Written in every frame: promoted to `Volatile`, which is open for ungated GPU inline
        // writes and stays `Volatile` as long as `mirror` advances before `advance_frame`.
        let kind = EmulatorWriteKind::CpuTrapWrite;
        let _ = ledger
            .record_guest_ram_write(paddr, len, kind, Some(FrameId::new(1)))
            .unwrap();
        ledger.flush_dirty_page_stamps_into_mirror(&mirror);
        let page = ledger.page_snapshot(PageIndex::new(1)).unwrap();
        assert_eq!(page.protection_state, PageProtectionState::Volatile);
        assert!(is_open(&mirror, 1));

        // An ungated write keeps the `Volatile` page from demoting on the next frame.
        let newer = ContentEpoch::new(page.content_epoch.get().saturating_add(1));
        mirror.begin_write().publish(1, 2, newer);
        ledger.sync_volatile_pages_from_mirror(&mirror, FrameId::new(2));
        let (demoted, _) = ledger.advance_frame(FrameId::new(2));
        assert!(demoted.is_empty());
        assert_eq!(
            ledger.page_snapshot(PageIndex::new(1)).unwrap().protection_state,
            PageProtectionState::Volatile
        );

        // A quiet frame demotes the `Volatile` page back to `Armed` and closes it in `mirror`.
        ledger.sync_volatile_pages_from_mirror(&mirror, FrameId::new(3));
        let (demoted, _) = ledger.advance_frame(FrameId::new(3));
        assert_eq!(demoted, vec![PageIndex::new(1)]);
        ledger.flush_dirty_page_stamps_into_mirror(&mirror);
        assert!(!is_open(&mirror, 1));

        let _ = ledger.unwatch_write(cache);
        ledger.flush_dirty_page_stamps_into_mirror(&mirror);
        assert!(is_open(&mirror, 1));
    }

    #[test]
    fn the_ledger_takes_over_a_newer_epoch_and_never_brings_an_older_one() {
        let (mut ledger, mirror) = ledger();
        write(&mut ledger, 1);
        ledger.flush_dirty_page_stamps_into_mirror(&mirror);
        let newer = ContentEpoch::new(90);
        mirror.begin_write().publish(1, 2, newer);
        assert_eq!(mirror.stamp(1), Some(newer.get()));
        // An older write that is told of later.
        mirror.begin_write().publish(1, 2, ContentEpoch::new(80));
        assert_eq!(mirror.stamp(1), Some(newer.get()));

        for close in [watch, |ledger: &mut PageLedger, page, _| {
            draw_to(ledger, page);
        }] {
            close(&mut ledger, 1, 0);
            ledger.flush_dirty_page_stamps_into_mirror(&mirror);
            let stamp = mirror.stamp(1).unwrap();
            assert_eq!(stamp & PAGE_STAMP_EPOCH_MASK, newer.get());
            let of_ledger = ledger.page_snapshot(PageIndex::new(1)).unwrap();
            assert_eq!(of_ledger.content_epoch, newer);
        }

        // A write that found the page open and ends after it was closed does not open it.
        let late = ContentEpoch::new(95);
        mirror.begin_write().publish(1, 2, late);
        assert!(!is_open(&mirror, 1));
        assert_eq!(mirror.stamp(1), Some(PAGE_STAMP_GPU_DIRTY_BIT | late.get()));
    }

    #[test]
    fn whoever_closes_a_page_waits_for_the_write_that_found_it_open() {
        let (mut ledger, mirror) = ledger();
        let (closed, is_closed) = mpsc::channel();
        std::thread::scope(|scope| {
            let writing = mirror.begin_write();
            assert!(writing.are_open(1, 2));
            let mirror = &mirror;
            scope.spawn(move || {
                watch(&mut ledger, 1, 0);
                ledger.flush_dirty_page_stamps_into_mirror(mirror);
                let page = ledger.page_snapshot(PageIndex::new(1)).unwrap();
                closed.send(page.content_epoch).unwrap();
            });
            let early = is_closed.recv_timeout(Duration::from_millis(100));
            assert_eq!(early, Err(mpsc::RecvTimeoutError::Timeout));
            writing.publish(1, 2, ContentEpoch::new(5));
            drop(writing);
            let epoch = is_closed.recv_timeout(Duration::from_secs(10));
            assert_eq!(epoch, Ok(ContentEpoch::new(5)));
        });
        assert!(!is_open(&mirror, 1));
        assert_eq!(mirror.stamp(1), Some(5));
    }
}
