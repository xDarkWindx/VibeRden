//! Bounded undo journal keeping pre-write guest bytes for `DataStage || ImageStage` (`§5.4` Rule 3).
//!
//! When `DataStage` applies a small RAM write (`InlineCbufBatch`, `I2mUpload`, or CPU overlay) at
//! command position `op_seq = S`, it records `(pa, prev_bytes, S)` here before modifying guest RAM.
//! `ImageStage` reads guest RAM at position `P` and replays entries with `op_seq > P` newest-first.
//! Landings (`ImageStage`, CPU fault, `DataStage`, or `VulkanWorker` early land) patch the FIRST
//! entry with `op_seq > P` without creating new entries and without ever blocking on a full journal.

use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Condvar, Mutex, PoisonError};
use std::time::Instant;

use viberden_gpu_core::maxwell::GpuExecError;

/// Default maximum buffered undo entries before `DataStage` waits for `ImageStage` to prune.
pub(super) const DEFAULT_UNDO_JOURNAL_MAX_ENTRIES: usize = 65_536;
/// Default maximum buffered pre-write bytes before `DataStage` waits for `ImageStage` to prune.
pub(super) const DEFAULT_UNDO_JOURNAL_MAX_BYTES: usize = 16 * 1024 * 1024;
/// Number of `u64` words in the 4096-bit 4 KiB-page bucket bitmask (low false-positive contention
/// between `DataStage` inline writes and `ImageStage` reads).
const BUCKET_WORDS: usize = 64;
const BUCKET_COUNT: usize = BUCKET_WORDS * 64;
/// Entries spanning more than this many 4 KiB pages flip `has_wide` instead of walking buckets.
const MAX_BUCKET_PAGES_PER_ENTRY: u64 = 64;
/// Minimum arena length before mid-stream compaction drains consumed prefix bytes.
const MIN_COMPACT_ARENA_BYTES: usize = 1_048_576;

#[inline]
const fn page_bucket(pg: u64) -> usize {
    ((pg ^ (pg >> 12)) & 4095) as usize
}

#[inline]
fn flush_dirty_bucket_words(
    atomics: &[AtomicU64; BUCKET_WORDS],
    bits: &[u64; BUCKET_WORDS],
    mut dirty_mask: u64,
) {
    while dirty_mask != 0 {
        let word = dirty_mask.trailing_zeros() as usize;
        if let (Some(dst), Some(&val)) = (atomics.get(word), bits.get(word)) {
            dst.store(val, Ordering::Release);
        }
        dirty_mask &= dirty_mask - 1;
    }
}

#[inline]
fn add_entry_buckets_deferred(
    counts: &mut [u32; BUCKET_COUNT],
    bits: &mut [u64; BUCKET_WORDS],
    dirty_mask: &mut u64,
    wide_entries: &mut usize,
    has_wide: &AtomicBool,
    pa: u64,
    len: usize,
) {
    if len == 0 {
        return;
    }
    let p0 = pa >> 12;
    let p1 = pa.saturating_add(len as u64).saturating_sub(1) >> 12;
    if p1.saturating_sub(p0).saturating_add(1) > MAX_BUCKET_PAGES_PER_ENTRY {
        let was_zero = *wide_entries == 0;
        *wide_entries = wide_entries.saturating_add(1);
        if was_zero {
            has_wide.store(true, Ordering::Release);
        }
        return;
    }
    let mut pg = p0;
    while pg <= p1 {
        let b = page_bucket(pg);
        if let Some(cnt) = counts.get_mut(b) {
            if *cnt == 0 {
                let word = b >> 6;
                let bit = 1_u64 << (b & 63);
                if let Some(w) = bits.get_mut(word) {
                    *w |= bit;
                    *dirty_mask |= 1_u64 << word;
                }
            }
            *cnt = cnt.saturating_add(1);
        }
        pg = pg.saturating_add(1);
    }
}

#[inline]
fn remove_entry_buckets_deferred(
    counts: &mut [u32; BUCKET_COUNT],
    bits: &mut [u64; BUCKET_WORDS],
    dirty_mask: &mut u64,
    wide_entries: &mut usize,
    has_wide: &AtomicBool,
    pa: u64,
    len: usize,
) {
    if len == 0 {
        return;
    }
    let p0 = pa >> 12;
    let p1 = pa.saturating_add(len as u64).saturating_sub(1) >> 12;
    if p1.saturating_sub(p0).saturating_add(1) > MAX_BUCKET_PAGES_PER_ENTRY {
        *wide_entries = wide_entries.saturating_sub(1);
        if *wide_entries == 0 {
            has_wide.store(false, Ordering::Release);
        }
        return;
    }
    let mut pg = p0;
    while pg <= p1 {
        let b = page_bucket(pg);
        if let Some(cnt) = counts.get_mut(b) {
            *cnt = cnt.saturating_sub(1);
            if *cnt == 0 {
                let word = b >> 6;
                let bit = 1_u64 << (b & 63);
                if let Some(w) = bits.get_mut(word) {
                    *w &= !bit;
                    *dirty_mask |= 1_u64 << word;
                }
            }
        }
        pg = pg.saturating_add(1);
    }
}

#[derive(Debug, Clone, Copy)]
struct UndoEntry {
    op_seq: u64,
    pa: u64,
    len: usize,
    arena_off: usize,
}

#[derive(Debug)]
struct UndoJournalInner {
    entries: VecDeque<UndoEntry>,
    arena: Vec<u8>,
    arena_head: usize,
    /// Live written tail inside `arena` (`arena_end <= arena.len()`). Keeping `arena.len()` at
    /// high-water mark avoids per-batch `Vec::resize(..., 0)` zero-fills on hot inline writes.
    arena_end: usize,
    live_bytes: usize,
    bucket_counts: Box<[u32; BUCKET_COUNT]>,
    bucket_bits: Box<[u64; BUCKET_WORDS]>,
    wide_entries: usize,
    max_entries: usize,
    max_bytes: usize,
    disconnected: bool,
}

/// Reusable caller-owned scratch for [`UndoJournal::record_batch_before_write_with_scratch`]
/// avoiding both 5.5 KiB per-call stack zero-fills and per-call heap allocations.
#[derive(Debug, Default)]
pub struct UndoWriteScratch {
    bytes: Vec<u8>,
    meta: Vec<(u64, usize, usize)>,
    prebuilt_bytes: usize,
}

impl UndoWriteScratch {
    /// Resets prebuilt scratch buffers before staging a candidate batch of writes.
    pub fn prebuilt_begin(&mut self, max_bytes: usize, max_entries: usize) {
        self.meta.clear();
        self.prebuilt_bytes = 0;
        if self.meta.capacity() < max_entries {
            self.meta.reserve(max_entries);
        }
        if self.bytes.len() < max_bytes {
            self.bytes.resize(max_bytes, 0);
        }
    }

    /// Compares `new_bytes` directly against the current bytes at `pa` and copies the old bytes
    /// into scratch at `*offset` only when they differ (`Some(true)` -> staged, `Some(false)` ->
    /// equal, nothing copied or staged, `None` -> read/compare failed).
    pub fn prebuilt_stage_if_changed(
        &mut self,
        pa: u64,
        new_bytes: &[u8],
        offset: &mut usize,
        read_if_changed: impl FnOnce(u64, &[u8], &mut [u8]) -> Option<bool>,
    ) -> Option<bool> {
        let len = new_bytes.len();
        let start = *offset;
        let end = start.checked_add(len)?;
        if self.bytes.len() < end {
            self.bytes.resize(end, 0);
        }
        let dst = self.bytes.get_mut(start..end)?;
        let changed = read_if_changed(pa, new_bytes, dst)?;
        if !changed {
            return Some(false);
        }
        self.meta.push((pa, len, start));
        *offset = end;
        self.prebuilt_bytes = end;
        Some(true)
    }

    /// Reads the current bytes at `pa` once into scratch at `*offset` and compares them against
    /// `new_bytes`. Returns `Some(false)` when equal (nothing staged), `Some(true)` when
    /// different (staged in `self.meta` and `*offset` advanced), or `None` if `read_prev` failed.
    pub fn prebuilt_read_and_stage_if_diff(
        &mut self,
        pa: u64,
        new_bytes: &[u8],
        offset: &mut usize,
        read_prev: impl FnOnce(u64, &mut [u8]) -> bool,
    ) -> Option<bool> {
        let len = new_bytes.len();
        let start = *offset;
        let end = start.checked_add(len)?;
        if self.bytes.len() < end {
            self.bytes.resize(end, 0);
        }
        let dst = self.bytes.get_mut(start..end)?;
        if !read_prev(pa, dst) {
            return None;
        }
        if dst == new_bytes {
            return Some(false);
        }
        self.meta.push((pa, len, start));
        *offset = end;
        self.prebuilt_bytes = end;
        Some(true)
    }
}

/// Snapshot of [`UndoJournal`] diagnostic counters.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct UndoJournalDiag {
    pub records_pushed: u64,
    pub full_waits: u64,
    pub full_wait_ns: u64,
    pub reverts_applied: u64,
    pub landing_patches_applied: u64,
}

/// Shared bounded undo journal coordinating `DataStage`, `ImageStage`, CPU faults, and early
/// worker landings (`docs/architecture.md` §5.4 Rule 3).
#[derive(Debug)]
pub struct UndoJournal {
    // Lock-free fast-reject page-bucket bitmask and capacity watermarks.
    active_count: AtomicUsize,
    front_op_seq: AtomicU64,
    live_bytes_atomic: AtomicUsize,
    disconnected_atomic: AtomicBool,
    waiting_count: AtomicUsize,
    max_entries: usize,
    max_bytes: usize,
    has_wide: AtomicBool,
    active_buckets: [AtomicU64; BUCKET_WORDS],
    inner: Mutex<UndoJournalInner>,
    space_cv: Condvar,
    // Diagnostics.
    records_pushed: AtomicU64,
    full_waits: AtomicU64,
    full_wait_ns: AtomicU64,
    reverts_applied: AtomicU64,
    landing_patches_applied: AtomicU64,
}

impl Default for UndoJournal {
    fn default() -> Self {
        Self::new()
    }
}

impl UndoJournal {
    /// Creates a journal with the default entry and byte caps.
    #[must_use]
    pub fn new() -> Self {
        Self::with_limits(
            DEFAULT_UNDO_JOURNAL_MAX_ENTRIES,
            DEFAULT_UNDO_JOURNAL_MAX_BYTES,
        )
    }

    /// Creates a journal with explicit entry and byte caps.
    #[must_use]
    pub fn with_limits(max_entries: usize, max_bytes: usize) -> Self {
        let max_entries = max_entries.max(1);
        let max_bytes = max_bytes.max(1);
        Self {
            active_count: AtomicUsize::new(0),
            front_op_seq: AtomicU64::new(u64::MAX),
            live_bytes_atomic: AtomicUsize::new(0),
            disconnected_atomic: AtomicBool::new(false),
            waiting_count: AtomicUsize::new(0),
            max_entries,
            max_bytes,
            has_wide: AtomicBool::new(false),
            active_buckets: std::array::from_fn(|_| AtomicU64::new(0)),
            inner: Mutex::new(UndoJournalInner {
                entries: VecDeque::new(),
                arena: Vec::new(),
                arena_head: 0,
                arena_end: 0,
                live_bytes: 0,
                bucket_counts: Box::new([0_u32; BUCKET_COUNT]),
                bucket_bits: Box::new([0_u64; BUCKET_WORDS]),
                wide_entries: 0,
                max_entries,
                max_bytes,
                disconnected: false,
            }),
            space_cv: Condvar::new(),
            records_pushed: AtomicU64::new(0),
            full_waits: AtomicU64::new(0),
            full_wait_ns: AtomicU64::new(0),
            reverts_applied: AtomicU64::new(0),
            landing_patches_applied: AtomicU64::new(0),
        }
    }

    #[inline]
    fn may_overlap_span_lockfree(&self, pa: u64, len: u64) -> bool {
        if len == 0 {
            return false;
        }
        if self.has_wide.load(Ordering::Acquire) {
            return true;
        }
        let p0 = pa >> 12;
        let p1 = pa.saturating_add(len).saturating_sub(1) >> 12;
        if p1.saturating_sub(p0).saturating_add(1) > MAX_BUCKET_PAGES_PER_ENTRY {
            return true;
        }
        let mut pg = p0;
        while pg <= p1 {
            let b = page_bucket(pg);
            let word = b >> 6;
            let bit = 1_u64 << (b & 63);
            if self
                .active_buckets
                .get(word)
                .is_some_and(|w| (w.load(Ordering::Acquire) & bit) != 0)
            {
                return true;
            }
            pg = pg.saturating_add(1);
        }
        false
    }

    #[inline]
    fn may_overlap_ranges_lockfree(&self, phys_ranges: &[(u64, u64)]) -> bool {
        if self.has_wide.load(Ordering::Acquire) {
            return true;
        }
        let mut checked_pages = 0_u64;
        for &(pa, len) in phys_ranges {
            if len == 0 {
                continue;
            }
            let p0 = pa >> 12;
            let p1 = pa.saturating_add(len).saturating_sub(1) >> 12;
            let span = p1.saturating_sub(p0).saturating_add(1);
            checked_pages = checked_pages.saturating_add(span);
            if checked_pages > MAX_BUCKET_PAGES_PER_ENTRY {
                return true;
            }
            let mut pg = p0;
            while pg <= p1 {
                let b = page_bucket(pg);
                let word = b >> 6;
                let bit = 1_u64 << (b & 63);
                if self
                    .active_buckets
                    .get(word)
                    .is_some_and(|w| (w.load(Ordering::Acquire) & bit) != 0)
                {
                    return true;
                }
                pg = pg.saturating_add(1);
            }
        }
        false
    }

    /// Lock-free check for whether no undo entries are currently buffered.
    #[inline]
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.active_count.load(Ordering::Acquire) == 0
    }

    /// Returns a snapshot of diagnostic counters.
    #[must_use]
    pub fn diag(&self) -> UndoJournalDiag {
        UndoJournalDiag {
            records_pushed: self.records_pushed.load(Ordering::Relaxed),
            full_waits: self.full_waits.load(Ordering::Relaxed),
            full_wait_ns: self.full_wait_ns.load(Ordering::Relaxed),
            reverts_applied: self.reverts_applied.load(Ordering::Relaxed),
            landing_patches_applied: self.landing_patches_applied.load(Ordering::Relaxed),
        }
    }

    /// Records the pre-write guest bytes for `writes = [(pa, len), ...]` at command position
    /// `op_seq` BEFORE `DataStage` writes RAM.
    ///
    /// If the journal is full and non-empty, `before_wait` is invoked (so `DataStage` flushes
    /// pending `ImageOp`s and drops `SubmitGate::CommandsRun` to avoid deadlock) before waiting
    /// for `ImageStage` to prune older entries, and `after_wait` is invoked after waking (so
    /// `DataStage` re-acquires `SubmitGate::CommandsRun` before reading pre-write bytes).
    #[expect(
        clippy::type_complexity,
        reason = "spelled out where it is used, and nowhere else"
    )]
    pub fn record_batch_before_write(
        &self,
        op_seq: u64,
        writes: &[(u64, usize)],
        read_prev: impl FnMut(u64, &mut [u8]) -> Result<(), GpuExecError>,
        before_wait: impl FnMut(),
        after_wait: impl FnMut(),
    ) -> Result<(), GpuExecError> {
        let mut scratch = UndoWriteScratch::default();
        self.record_batch_before_write_with_scratch(
            op_seq,
            writes,
            &mut scratch,
            read_prev,
            before_wait,
            after_wait,
        )
    }

    /// Like [`Self::record_batch_before_write`], reusing caller-owned `scratch` to avoid both
    /// 5.5 KiB per-call stack zero-fills and per-call heap allocations on hot `InlineCbufBatch`es.
    #[expect(
        clippy::type_complexity,
        reason = "spelled out where it is used, and nowhere else"
    )]
    #[expect(
        clippy::too_many_lines,
        reason = "one sequence of steps over the same state, in the order that they happen"
    )]
    pub fn record_batch_before_write_with_scratch(
        &self,
        op_seq: u64,
        writes: &[(u64, usize)],
        scratch: &mut UndoWriteScratch,
        read_prev: impl FnMut(u64, &mut [u8]) -> Result<(), GpuExecError>,
        before_wait: impl FnMut(),
        after_wait: impl FnMut(),
    ) -> Result<(), GpuExecError> {
        self.record_batch_inner(
            op_seq,
            writes,
            scratch,
            false,
            read_prev,
            before_wait,
            after_wait,
        )
    }

    /// Like [`Self::record_batch_before_write_with_scratch`], reusing pre-read previous bytes
    /// already staged in `scratch` via [`UndoWriteScratch::prebuilt_read_and_stage_if_diff`]
    /// when the journal fits without waiting (avoiding a second guest-DRAM read per dirty write).
    /// If the journal was full and the caller had to yield the gate, `read_prev` is invoked again
    /// after waiting to refresh the snapshot.
    #[expect(
        clippy::too_many_arguments,
        reason = "mirrors record_batch_before_write_with_scratch with caller-owned prebuilt scratch"
    )]
    pub fn record_batch_prebuilt_with_scratch(
        &self,
        op_seq: u64,
        writes: &[(u64, usize)],
        scratch: &mut UndoWriteScratch,
        read_prev: impl FnMut(u64, &mut [u8]) -> Result<(), GpuExecError>,
        before_wait: impl FnMut(),
        after_wait: impl FnMut(),
    ) -> Result<(), GpuExecError> {
        self.record_batch_inner(
            op_seq,
            writes,
            scratch,
            true,
            read_prev,
            before_wait,
            after_wait,
        )
    }

    #[expect(
        clippy::too_many_lines,
        clippy::too_many_arguments,
        reason = "one sequence of steps over the same state, in the order that they happen"
    )]
    fn record_batch_inner(
        &self,
        op_seq: u64,
        writes: &[(u64, usize)],
        scratch: &mut UndoWriteScratch,
        prebuilt: bool,
        mut read_prev: impl FnMut(u64, &mut [u8]) -> Result<(), GpuExecError>,
        mut before_wait: impl FnMut(),
        mut after_wait: impl FnMut(),
    ) -> Result<(), GpuExecError> {
        let (needed_entries, needed_bytes) = if prebuilt {
            (scratch.meta.len(), scratch.prebuilt_bytes)
        } else {
            let mut ne = 0_usize;
            let mut nb = 0_usize;
            for &(_, len) in writes {
                if len > 0 {
                    ne = ne.saturating_add(1);
                    nb = nb.saturating_add(len);
                }
            }
            (ne, nb)
        };
        if needed_entries == 0 {
            return Ok(());
        }

        if self.disconnected_atomic.load(Ordering::Relaxed) {
            return Err(GpuExecError::InvalidSurface("undo_journal_disconnected"));
        }
        // Fast path: skip the pre-check mutex lock when atomic watermarks show room.
        let active = self.active_count.load(Ordering::Relaxed);
        let fast_fits = active == 0
            || (active.saturating_add(needed_entries) <= self.max_entries
                && self
                    .live_bytes_atomic
                    .load(Ordering::Relaxed)
                    .saturating_add(needed_bytes)
                    <= self.max_bytes);
        let mut waited_once = false;
        if !fast_fits {
            let t0 = Instant::now();
            self.full_waits.fetch_add(1, Ordering::Relaxed);
            before_wait();
            let mut guard = self.inner.lock().unwrap_or_else(PoisonError::into_inner);
            self.waiting_count.fetch_add(1, Ordering::SeqCst);
            let wait_res = loop {
                if guard.disconnected {
                    break Err(GpuExecError::InvalidSurface("undo_journal_disconnected"));
                }
                let fits = guard.entries.is_empty()
                    || (guard.entries.len().saturating_add(needed_entries) <= guard.max_entries
                        && guard.live_bytes.saturating_add(needed_bytes) <= guard.max_bytes);
                if fits {
                    break Ok(());
                }
                guard = self
                    .space_cv
                    .wait(guard)
                    .unwrap_or_else(PoisonError::into_inner);
            };
            self.waiting_count.fetch_sub(1, Ordering::SeqCst);
            let ns = u64::try_from(t0.elapsed().as_nanos()).unwrap_or(u64::MAX);
            self.full_wait_ns.fetch_add(ns, Ordering::Relaxed);
            drop(guard);
            wait_res?;
            after_wait();
            waited_once = true;
        }

        // Read previous bytes outside the journal mutex into reusable caller scratch so slow
        // memory reads never stall `ImageStage` or early landings and hot inline writes avoid
        // 5.5 KiB stack zero-fills and heap allocations.
        let read_into_scratch =
            |read_prev: &mut dyn FnMut(u64, &mut [u8]) -> Result<(), GpuExecError>,
             scratch: &mut UndoWriteScratch|
             -> Result<(), GpuExecError> {
                if scratch.bytes.len() < needed_bytes {
                    scratch.bytes.resize(needed_bytes, 0);
                }
                scratch.meta.clear();
                if scratch.meta.capacity() < needed_entries {
                    scratch.meta.reserve(needed_entries);
                }
                let mut off = 0_usize;
                for &(pa, len) in writes {
                    if len == 0 {
                        continue;
                    }
                    let end = off.saturating_add(len);
                    if let Some(dst) = scratch.bytes.get_mut(off..end) {
                        read_prev(pa, dst)?;
                    }
                    scratch.meta.push((pa, len, off));
                    off = end;
                }
                Ok(())
            };
        if !prebuilt || waited_once {
            read_into_scratch(&mut read_prev, scratch)?;
        }

        let mut guard = loop {
            let g = self.inner.lock().unwrap_or_else(PoisonError::into_inner);
            if g.disconnected {
                return Err(GpuExecError::InvalidSurface("undo_journal_disconnected"));
            }
            let fits = g.entries.is_empty()
                || (g.entries.len().saturating_add(needed_entries) <= g.max_entries
                    && g.live_bytes.saturating_add(needed_bytes) <= g.max_bytes);
            if fits {
                break g;
            }
            // Rare race where the journal filled between the lock-free check and final lock.
            drop(g);
            let t0 = Instant::now();
            self.full_waits.fetch_add(1, Ordering::Relaxed);
            before_wait();
            let mut wg = self.inner.lock().unwrap_or_else(PoisonError::into_inner);
            self.waiting_count.fetch_add(1, Ordering::SeqCst);
            let wait_res = loop {
                if wg.disconnected {
                    break Err(GpuExecError::InvalidSurface("undo_journal_disconnected"));
                }
                let ok = wg.entries.is_empty()
                    || (wg.entries.len().saturating_add(needed_entries) <= wg.max_entries
                        && wg.live_bytes.saturating_add(needed_bytes) <= wg.max_bytes);
                if ok {
                    break Ok(());
                }
                wg = self
                    .space_cv
                    .wait(wg)
                    .unwrap_or_else(PoisonError::into_inner);
            };
            self.waiting_count.fetch_sub(1, Ordering::SeqCst);
            let ns = u64::try_from(t0.elapsed().as_nanos()).unwrap_or(u64::MAX);
            self.full_wait_ns.fetch_add(ns, Ordering::Relaxed);
            drop(wg);
            wait_res?;
            after_wait();
            waited_once = true;
            // Re-read previous bytes in case a guest fault landed GPU bytes while waiting.
            if !prebuilt || waited_once {
            read_into_scratch(&mut read_prev, scratch)?;
        }
        };
        let _ = waited_once;
        Self::maybe_compact(&mut guard);
        let was_empty = guard.entries.is_empty();
        let base_off = guard.arena_end;
        let Some(new_end) = base_off.checked_add(needed_bytes) else {
            return Err(GpuExecError::InvalidSurface("undo_arena_overflow"));
        };
        if new_end > guard.arena.len() {
            guard.arena.resize(new_end, 0);
        }
        if let (Some(dst), Some(src)) = (
            guard.arena.get_mut(base_off..new_end),
            scratch.bytes.get(..needed_bytes),
        ) {
            dst.copy_from_slice(src);
        }
        guard.arena_end = new_end;
        let mut dirty_words = 0_u64;
        for &(pa, len, rel) in &scratch.meta {
            let entry = UndoEntry {
                op_seq,
                pa,
                len,
                arena_off: base_off.saturating_add(rel),
            };
            guard.entries.push_back(entry);
            guard.live_bytes = guard.live_bytes.saturating_add(len);
            let UndoJournalInner {
                bucket_counts,
                bucket_bits,
                wide_entries,
                ..
            } = &mut *guard;
            add_entry_buckets_deferred(
                bucket_counts,
                bucket_bits,
                &mut dirty_words,
                wide_entries,
                &self.has_wide,
                pa,
                len,
            );
        }
        if dirty_words != 0 {
            flush_dirty_bucket_words(&self.active_buckets, &guard.bucket_bits, dirty_words);
        }
        self.live_bytes_atomic
            .store(guard.live_bytes, Ordering::Release);
        if was_empty {
            self.front_op_seq.store(
                guard.entries.front().map_or(u64::MAX, |e| e.op_seq),
                Ordering::Release,
            );
        }
        self.active_count
            .store(guard.entries.len(), Ordering::Release);
        self.records_pushed
            .fetch_add(needed_entries as u64, Ordering::Relaxed);
        Ok(())
    }

    /// Replays all undo entries with `entry.op_seq > p_op_seq` overlapping `[pa, pa + buf.len())`
    /// in reverse order (`newest -> oldest`). Returns `true` if any byte in `buf` was replaced.
    #[inline]
    pub fn apply_undo_after(&self, p_op_seq: u64, pa: u64, buf: &mut [u8]) -> bool {
        if buf.is_empty() || self.active_count.load(Ordering::Acquire) == 0 {
            return false;
        }
        std::sync::atomic::fence(Ordering::Acquire);
        let end = pa.saturating_add(buf.len() as u64);
        if !self.may_overlap_span_lockfree(pa, buf.len() as u64) {
            return false;
        }
        let guard = self.inner.lock().unwrap_or_else(PoisonError::into_inner);
        let mut reverted = false;
        for entry in guard.entries.iter().rev() {
            if entry.op_seq <= p_op_seq {
                break;
            }
            let e_end = entry.pa.saturating_add(entry.len as u64);
            let ov_start = pa.max(entry.pa);
            let ov_end = end.min(e_end);
            if ov_start >= ov_end {
                continue;
            }
            let (Ok(dst_off), Ok(src_off), Ok(copy_len)) = (
                usize::try_from(ov_start.saturating_sub(pa)),
                usize::try_from(ov_start.saturating_sub(entry.pa)),
                usize::try_from(ov_end.saturating_sub(ov_start)),
            ) else {
                continue;
            };
            let arena_start = entry.arena_off.saturating_add(src_off);
            let arena_end = arena_start.saturating_add(copy_len);
            let dst_end = dst_off.saturating_add(copy_len);
            if let (Some(src_slice), Some(dst_slice)) = (
                guard.arena.get(arena_start..arena_end),
                buf.get_mut(dst_off..dst_end),
            ) {
                dst_slice.copy_from_slice(src_slice);
                reverted = true;
            }
        }
        drop(guard);
        if reverted {
            self.reverts_applied.fetch_add(1, Ordering::Relaxed);
        }
        reverted
    }

    /// Returns `true` if any undo entry with `entry.op_seq > p_op_seq` overlaps `phys_ranges`.
    #[inline]
    pub fn overlaps_after(&self, p_op_seq: u64, phys_ranges: &[(u64, u64)]) -> bool {
        if phys_ranges.is_empty() || self.active_count.load(Ordering::Acquire) == 0 {
            return false;
        }
        std::sync::atomic::fence(Ordering::Acquire);
        if !self.may_overlap_ranges_lockfree(phys_ranges) {
            return false;
        }
        let guard = self.inner.lock().unwrap_or_else(PoisonError::into_inner);
        for entry in guard.entries.iter().rev() {
            if entry.op_seq <= p_op_seq {
                break;
            }
            let e_end = entry.pa.saturating_add(entry.len as u64);
            for &(pa, len) in phys_ranges {
                if len > 0 && pa < e_end && entry.pa < pa.saturating_add(len) {
                    return true;
                }
            }
        }
        false
    }

    /// Returns the earliest `entry.op_seq > p_op_seq` overlapping `phys_ranges`, if any.
    #[inline]
    pub fn first_op_seq_after(&self, p_op_seq: u64, phys_ranges: &[(u64, u64)]) -> Option<u64> {
        if phys_ranges.is_empty() || self.active_count.load(Ordering::Acquire) == 0 {
            return None;
        }
        std::sync::atomic::fence(Ordering::Acquire);
        if !self.may_overlap_ranges_lockfree(phys_ranges) {
            return None;
        }
        let guard = self.inner.lock().unwrap_or_else(PoisonError::into_inner);
        let first_idx = guard.entries.partition_point(|e| e.op_seq <= p_op_seq);
        for entry in guard.entries.range(first_idx..) {
            let e_end = entry.pa.saturating_add(entry.len as u64);
            for &(pa, len) in phys_ranges {
                if len > 0 && pa < e_end && entry.pa < pa.saturating_add(len) {
                    return Some(entry.op_seq);
                }
            }
        }
        None
    }

    /// Patches the `"previous bytes"` of the FIRST undo entry with `entry.op_seq > p_op_seq`
    /// covering each byte of `[pa, pa + gpu_bytes.len())` (`docs/architecture.md` §5.4 Rule 3).
    ///
    /// Never creates new entries and never blocks on a full journal.
    pub fn patch_first_after(&self, p_op_seq: u64, pa: u64, gpu_bytes: &[u8]) {
        if gpu_bytes.is_empty() || self.active_count.load(Ordering::Acquire) == 0 {
            return;
        }
        std::sync::atomic::fence(Ordering::Acquire);
        let end = pa.saturating_add(gpu_bytes.len() as u64);
        if !self.may_overlap_span_lockfree(pa, gpu_bytes.len() as u64) {
            return;
        }
        let mut guard = self.inner.lock().unwrap_or_else(PoisonError::into_inner);
        let total = guard.entries.len();
        let first_idx = guard.entries.partition_point(|e| e.op_seq <= p_op_seq);
        if first_idx >= total {
            return;
        }
        let mut stack_patched = [0_u64; 64]; // covers <= 4096 bytes without heap alloc.
        let mut heap_patched: Vec<bool> = Vec::new();
        let use_stack = gpu_bytes.len() <= 4096;
        let mut remaining_unpatched = gpu_bytes.len();
        let mut patched_any = false;
        for idx in first_idx..total {
            let Some(entry) = guard.entries.get(idx).copied() else {
                break;
            };
            let e_end = entry.pa.saturating_add(entry.len as u64);
            let ov_start = pa.max(entry.pa);
            let ov_end = end.min(e_end);
            if ov_start >= ov_end {
                continue;
            }
            let (Ok(src_base), Ok(entry_rel), Ok(copy_len)) = (
                usize::try_from(ov_start.saturating_sub(pa)),
                usize::try_from(ov_start.saturating_sub(entry.pa)),
                usize::try_from(ov_end.saturating_sub(ov_start)),
            ) else {
                continue;
            };
            let arena_base = entry.arena_off.saturating_add(entry_rel);
            let arena_end = arena_base.saturating_add(copy_len);
            let src_end = src_base.saturating_add(copy_len);
            if !patched_any {
                // First overlapping entry after `p_op_seq`: zero bytes are patched yet, so copy the
                // entire overlap slice directly with `copy_from_slice` and bulk-mark the bitset.
                if let (Some(src), Some(dst)) = (
                    gpu_bytes.get(src_base..src_end),
                    guard.arena.get_mut(arena_base..arena_end),
                ) {
                    dst.copy_from_slice(src);
                    patched_any = true;
                    remaining_unpatched = remaining_unpatched.saturating_sub(copy_len);
                    if remaining_unpatched == 0 {
                        break;
                    }
                    if use_stack {
                        let first_word = src_base >> 6;
                        let last_word = src_end.saturating_sub(1) >> 6;
                        if first_word == last_word {
                            let mask =
                                (u64::MAX >> (64 - copy_len)) << (src_base & 63);
                            if let Some(w) = stack_patched.get_mut(first_word) {
                                *w |= mask;
                            }
                        } else {
                            if let Some(w) = stack_patched.get_mut(first_word) {
                                *w |= u64::MAX << (src_base & 63);
                            }
                            if let Some(mid) =
                                stack_patched.get_mut(first_word.saturating_add(1)..last_word)
                            {
                                mid.fill(u64::MAX);
                            }
                            let tail_bits = ((src_end - 1) & 63) + 1;
                            if let Some(w) = stack_patched.get_mut(last_word) {
                                *w |= u64::MAX >> (64 - tail_bits);
                            }
                        }
                    } else {
                        heap_patched.resize(gpu_bytes.len(), false);
                        if let Some(slice) = heap_patched.get_mut(src_base..src_end) {
                            slice.fill(true);
                        }
                    }
                }
                continue;
            }
            for i in 0..copy_len {
                let s_idx = src_base.saturating_add(i);
                let already = if use_stack {
                    let word = s_idx >> 6;
                    let bit = 1_u64 << (s_idx & 63);
                    stack_patched.get(word).is_some_and(|w| (*w & bit) != 0)
                } else {
                    heap_patched.get(s_idx).copied().unwrap_or(true)
                };
                if already {
                    continue;
                }
                if let (Some(&b), Some(dst)) = (
                    gpu_bytes.get(s_idx),
                    guard.arena.get_mut(arena_base.saturating_add(i)),
                ) {
                    *dst = b;
                    patched_any = true;
                    remaining_unpatched = remaining_unpatched.saturating_sub(1);
                }
                if use_stack {
                    let word = s_idx >> 6;
                    let bit = 1_u64 << (s_idx & 63);
                    if let Some(w) = stack_patched.get_mut(word) {
                        *w |= bit;
                    }
                } else if let Some(slot) = heap_patched.get_mut(s_idx) {
                    *slot = true;
                }
            }
            if remaining_unpatched == 0 {
                break;
            }
        }
        drop(guard);
        if patched_any {
            self.landing_patches_applied.fetch_add(1, Ordering::Relaxed);
        }
    }

    /// Single-pass direct inline-write recording for `DataGpuMemoryBus::write_inline_cbuf_batch_fast`:
    /// compares `pw_slice` directly against guest DRAM into `guard.arena` without an intermediate
    /// scratch copy or `RefCell` borrow, lazily prunes consumed prefix entries inside the same
    /// uncontended lock, and fills `out_dirty` with only the changed writes.
    ///
    /// Returns:
    /// - `Ok(Some(dirty_n))` when handled completely (`dirty_n == 0` means nothing differed and
    ///   nothing was appended to the journal),
    /// - `Ok(None)` when the journal lacks room (caller falls back to the wait-capable slow path)
    ///   or a guest-DRAM read failed (any partial entries from this call are rolled back cleanly).
    #[expect(
        clippy::too_many_arguments,
        clippy::too_many_lines,
        reason = "single-lock direct read-compare-record fast path for hot inline cbuf batches"
    )]
    pub fn try_record_inline_changed_direct<'a, PA: Copy, F>(
        &self,
        op_seq: u64,
        consumed_seq: u64,
        pw_slice: &[(PA, &'a [u8])],
        total_bytes: usize,
        scratch: &mut UndoWriteScratch,
        pa_raw: impl Fn(PA) -> u64,
        mut read_if_changed: F,
        out_dirty: &mut [(PA, &'a [u8])],
    ) -> Result<Option<usize>, GpuExecError>
    where
        F: FnMut(PA, &[u8], &mut [u8]) -> Option<bool>,
    {
        if self.disconnected_atomic.load(Ordering::Relaxed) {
            return Err(GpuExecError::InvalidSurface("undo_journal_disconnected"));
        }
        let n = pw_slice.len();
        if n == 0 || n > out_dirty.len() {
            return Ok(Some(0));
        }
        let active = self.active_count.load(Ordering::Relaxed);
        let live = self.live_bytes_atomic.load(Ordering::Relaxed);
        let fast_fits = active == 0
            || (active.saturating_add(n) <= self.max_entries
                && live.saturating_add(total_bytes) <= self.max_bytes);
        if !fast_fits {
            return Ok(None);
        }
        // Small-batch lock-free pre-stage: compare against guest DRAM directly into caller's
        // already-warm `scratch.bytes` (avoiding per-call stack zero-fills!) BEFORE acquiring
        // `self.inner.lock()` so unchanged inline cbuf writes skip the mutex entirely and changed
        // writes hold `self.inner` only for an L1 memcpy (zero DRAM latency under lock).
        const STAGE_MAX_BYTES: usize = 4096;
        const STAGE_MAX_RUNS: usize = 64;
        if total_bytes <= STAGE_MAX_BYTES && n <= STAGE_MAX_RUNS {
            if scratch.bytes.len() < total_bytes {
                scratch.bytes.resize(total_bytes, 0);
            }
            scratch.meta.clear();
            let mut stage_off = 0_usize;
            let mut dirty_n = 0_usize;
            for &(pa, src) in pw_slice {
                let len = src.len();
                if len == 0 {
                    continue;
                }
                let next_off = stage_off.saturating_add(len);
                let Some(dst) = scratch.bytes.get_mut(stage_off..next_off) else {
                    return Ok(None);
                };
                match read_if_changed(pa, src, dst) {
                    Some(false) => continue,
                    Some(true) => {
                        let Some(out_slot) = out_dirty.get_mut(dirty_n) else {
                            return Ok(None);
                        };
                        *out_slot = (pa, src);
                        scratch.meta.push((pa_raw(pa), len, stage_off));
                        dirty_n = dirty_n.saturating_add(1);
                        stage_off = next_off;
                    }
                    None => return Ok(None),
                }
            }
            if dirty_n == 0 {
                return Ok(Some(0));
            }
            let mut guard = self.inner.lock().unwrap_or_else(PoisonError::into_inner);
            if guard.disconnected {
                return Err(GpuExecError::InvalidSurface("undo_journal_disconnected"));
            }
            if (guard.entries.len() >= 512 || guard.live_bytes >= 1_048_576)
                && guard
                    .entries
                    .front()
                    .is_some_and(|front| front.op_seq <= consumed_seq)
            {
                Self::prune_locked(&self.active_buckets, &self.has_wide, &mut guard, consumed_seq);
                self.live_bytes_atomic
                    .store(guard.live_bytes, Ordering::Release);
                self.front_op_seq.store(
                    guard.entries.front().map_or(u64::MAX, |e| e.op_seq),
                    Ordering::Release,
                );
                self.active_count
                    .store(guard.entries.len(), Ordering::Release);
            }
            let fits = guard.entries.is_empty()
                || (guard.entries.len().saturating_add(dirty_n) <= guard.max_entries
                    && guard.live_bytes.saturating_add(stage_off) <= guard.max_bytes);
            if !fits {
                return Ok(None);
            }
            Self::maybe_compact(&mut guard);
            let was_empty = guard.entries.is_empty();
            let base_off = guard.arena_end;
            let Some(arena_end) = base_off.checked_add(stage_off) else {
                return Ok(None);
            };
            if arena_end > guard.arena.len() {
                guard.arena.resize(arena_end, 0);
            }
            guard.arena[base_off..arena_end].copy_from_slice(&scratch.bytes[..stage_off]);
            guard.arena_end = arena_end;
            let mut dirty_words = 0_u64;
            for &(raw, len, rel_off) in &scratch.meta {
                guard.entries.push_back(UndoEntry {
                    op_seq,
                    pa: raw,
                    len,
                    arena_off: base_off.saturating_add(rel_off),
                });
                guard.live_bytes = guard.live_bytes.saturating_add(len);
                let UndoJournalInner {
                    bucket_counts,
                    bucket_bits,
                    wide_entries,
                    ..
                } = &mut *guard;
                add_entry_buckets_deferred(
                    bucket_counts,
                    bucket_bits,
                    &mut dirty_words,
                    wide_entries,
                    &self.has_wide,
                    raw,
                    len,
                );
            }
            if dirty_words != 0 {
                flush_dirty_bucket_words(&self.active_buckets, &guard.bucket_bits, dirty_words);
            }
            if was_empty && !guard.entries.is_empty() {
                self.front_op_seq.store(op_seq, Ordering::Release);
            }
            self.live_bytes_atomic
                .store(guard.live_bytes, Ordering::Release);
            self.active_count
                .store(guard.entries.len(), Ordering::Release);
            return Ok(Some(dirty_n));
        }
        let mut guard = self.inner.lock().unwrap_or_else(PoisonError::into_inner);
        if guard.disconnected {
            return Err(GpuExecError::InvalidSurface("undo_journal_disconnected"));
        }
        // Lazily reclaim consumed prefix entries under the producer's own uncontended lock so
        // `ImageStage` rarely needs to contend on `self.inner` between submit boundaries.
        if (guard.entries.len() >= 512 || guard.live_bytes >= 1_048_576)
            && guard
                .entries
                .front()
                .is_some_and(|front| front.op_seq <= consumed_seq)
        {
            Self::prune_locked(&self.active_buckets, &self.has_wide, &mut guard, consumed_seq);
            self.live_bytes_atomic
                .store(guard.live_bytes, Ordering::Release);
            self.front_op_seq.store(
                guard.entries.front().map_or(u64::MAX, |e| e.op_seq),
                Ordering::Release,
            );
            self.active_count
                .store(guard.entries.len(), Ordering::Release);
        }
        let fits = guard.entries.is_empty()
            || (guard.entries.len().saturating_add(n) <= guard.max_entries
                && guard.live_bytes.saturating_add(total_bytes) <= guard.max_bytes);
        if !fits {
            return Ok(None);
        }
        Self::maybe_compact(&mut guard);
        let was_empty = guard.entries.is_empty();
        let base_off = guard.arena_end;
        let Some(arena_end) = base_off.checked_add(total_bytes) else {
            return Ok(None);
        };
        if arena_end > guard.arena.len() {
            guard.arena.resize(arena_end, 0);
        }
        let mut cur_off = base_off;
        let mut dirty_n = 0_usize;
        let mut dirty_words = 0_u64;
        for &(pa, src) in pw_slice {
            let len = src.len();
            if len == 0 {
                continue;
            }
            let next_off = cur_off.saturating_add(len);
            let Some(dst) = guard.arena.get_mut(cur_off..next_off) else {
                dirty_n = usize::MAX;
                break;
            };
            match read_if_changed(pa, src, dst) {
                Some(false) => continue,
                Some(true) => {
                    let Some(out_slot) = out_dirty.get_mut(dirty_n) else {
                        dirty_n = usize::MAX;
                        break;
                    };
                    *out_slot = (pa, src);
                    dirty_n = dirty_n.saturating_add(1);
                    let raw = pa_raw(pa);
                    guard.entries.push_back(UndoEntry {
                        op_seq,
                        pa: raw,
                        len,
                        arena_off: cur_off,
                    });
                    guard.live_bytes = guard.live_bytes.saturating_add(len);
                    let UndoJournalInner {
                        bucket_counts,
                        bucket_bits,
                        wide_entries,
                        ..
                    } = &mut *guard;
                    add_entry_buckets_deferred(
                        bucket_counts,
                        bucket_bits,
                        &mut dirty_words,
                        wide_entries,
                        &self.has_wide,
                        raw,
                        len,
                    );
                    cur_off = next_off;
                }
                None => {
                    // Roll back any entries staged by earlier items in this batch.
                    for _ in 0..dirty_n {
                        if let Some(entry) = guard.entries.pop_back() {
                            guard.live_bytes = guard.live_bytes.saturating_sub(entry.len);
                            let UndoJournalInner {
                                bucket_counts,
                                bucket_bits,
                                wide_entries,
                                ..
                            } = &mut *guard;
                            remove_entry_buckets_deferred(
                                bucket_counts,
                                bucket_bits,
                                &mut dirty_words,
                                wide_entries,
                                &self.has_wide,
                                entry.pa,
                                entry.len,
                            );
                        }
                    }
                    guard.arena_end = base_off;
                    if dirty_words != 0 {
                        flush_dirty_bucket_words(
                            &self.active_buckets,
                            &guard.bucket_bits,
                            dirty_words,
                        );
                    }
                    return Ok(None);
                }
            }
        }
        if dirty_n == usize::MAX {
            guard.arena_end = base_off;
            return Ok(None);
        }
        guard.arena_end = cur_off;
        if dirty_n == 0 {
            return Ok(Some(0));
        }
        if dirty_words != 0 {
            flush_dirty_bucket_words(&self.active_buckets, &guard.bucket_bits, dirty_words);
        }
        self.live_bytes_atomic
            .store(guard.live_bytes, Ordering::Release);
        if was_empty {
            self.front_op_seq.store(
                guard.entries.front().map_or(u64::MAX, |e| e.op_seq),
                Ordering::Release,
            );
        }
        self.active_count
            .store(guard.entries.len(), Ordering::Release);
        self.records_pushed
            .fetch_add(dirty_n as u64, Ordering::Relaxed);
        Ok(Some(dirty_n))
    }

    /// Removes all entries with `entry.op_seq <= images_seq` while the caller holds `guard`.
    fn prune_locked(
        active_buckets: &[AtomicU64; BUCKET_WORDS],
        has_wide: &AtomicBool,
        guard: &mut UndoJournalInner,
        images_seq: u64,
    ) -> usize {
        let mut popped = 0_usize;
        let mut dirty_words = 0_u64;
        while let Some(front) = guard.entries.front().copied() {
            if front.op_seq <= images_seq {
                let _ = guard.entries.pop_front();
                guard.live_bytes = guard.live_bytes.saturating_sub(front.len);
                guard.arena_head = front.arena_off.saturating_add(front.len);
                let UndoJournalInner {
                    bucket_counts,
                    bucket_bits,
                    wide_entries,
                    ..
                } = &mut *guard;
                remove_entry_buckets_deferred(
                    bucket_counts,
                    bucket_bits,
                    &mut dirty_words,
                    wide_entries,
                    has_wide,
                    front.pa,
                    front.len,
                );
                popped = popped.saturating_add(1);
            } else {
                break;
            }
        }
        if popped > 0 {
            if dirty_words != 0 {
                flush_dirty_bucket_words(active_buckets, &guard.bucket_bits, dirty_words);
            }
            Self::maybe_compact(guard);
        }
        popped
    }

    /// Low-contention prune used on per-batch `ImageStage` progress ticks: skips acquiring
    /// `self.inner` unless the producer is waiting or buffered entries/bytes cross a high-water
    /// threshold (entries with `op_seq <= consumed_seq` are inert to all readers and are reclaimed
    /// lazily by the producer under its own lock or at submit boundaries).
    #[inline]
    pub fn prune_up_to_lazy(&self, images_seq: u64) {
        if self.waiting_count.load(Ordering::Acquire) == 0
            && self.active_count.load(Ordering::Relaxed) < 4096
            && self.live_bytes_atomic.load(Ordering::Relaxed) < 4 * 1024 * 1024
        {
            return;
        }
        self.prune_up_to(images_seq);
    }

    /// Removes all entries with `entry.op_seq <= images_seq` and wakes any waiting `DataStage`.
    pub fn prune_up_to(&self, images_seq: u64) {
        if self.front_op_seq.load(Ordering::Acquire) > images_seq {
            return;
        }
        let mut guard = self.inner.lock().unwrap_or_else(PoisonError::into_inner);
        let popped = Self::prune_locked(&self.active_buckets, &self.has_wide, &mut guard, images_seq);
        if popped == 0 {
            return;
        }
        self.live_bytes_atomic
            .store(guard.live_bytes, Ordering::Release);
        self.front_op_seq.store(
            guard.entries.front().map_or(u64::MAX, |e| e.op_seq),
            Ordering::Release,
        );
        self.active_count
            .store(guard.entries.len(), Ordering::Release);
        drop(guard);
        if self.waiting_count.load(Ordering::SeqCst) > 0 {
            self.space_cv.notify_all();
        }
    }

    /// Marks the journal disconnected so any waiting `DataStage` exits promptly with an error.
    pub fn mark_disconnected(&self) {
        self.disconnected_atomic.store(true, Ordering::Release);
        let mut guard = self.inner.lock().unwrap_or_else(PoisonError::into_inner);
        guard.disconnected = true;
        drop(guard);
        self.space_cv.notify_all();
    }

    fn maybe_compact(inner: &mut UndoJournalInner) {
        const ARENA_WARM_CAP_BYTES: usize = 2 * 1024 * 1024;
        if inner.entries.is_empty() {
            if inner.arena.len() > ARENA_WARM_CAP_BYTES {
                inner.arena.truncate(ARENA_WARM_CAP_BYTES);
            }
            inner.arena_head = 0;
            inner.arena_end = 0;
            inner.live_bytes = 0;
            return;
        }
        if inner.arena_end >= MIN_COMPACT_ARENA_BYTES && inner.arena_head >= inner.arena_end / 2 {
            let drain_bytes = inner.arena_head;
            if drain_bytes <= inner.arena_end && inner.arena_end <= inner.arena.len() {
                inner.arena.copy_within(drain_bytes..inner.arena_end, 0);
                inner.arena_end = inner.arena_end.saturating_sub(drain_bytes);
                for entry in &mut inner.entries {
                    entry.arena_off = entry.arena_off.saturating_sub(drain_bytes);
                }
                inner.arena_head = 0;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::{Arc, mpsc};
    use std::thread;
    use std::time::Duration;

    #[test]
    fn replay_restores_newest_first_after_p_and_patch_updates_only_first_entry() {
        let j = UndoJournal::new();
        let mut ram = [0x10_u8; 16];
        // op 2 writes [0..8) over 0x10..
        j.record_batch_before_write(
            2,
            &[(0x1000, 8)],
            |pa, dst| {
                let off = usize::try_from(pa - 0x1000).unwrap();
                dst.copy_from_slice(&ram[off..off + dst.len()]);
                Ok(())
            },
            || {},
            || {},
        )
        .unwrap();
        ram[0..8].fill(0x22);

        // op 4 writes [4..12) over [0x22, 0x10]..
        j.record_batch_before_write(
            4,
            &[(0x1004, 8)],
            |pa, dst| {
                let off = usize::try_from(pa - 0x1000).unwrap();
                dst.copy_from_slice(&ram[off..off + dst.len()]);
                Ok(())
            },
            || {},
            || {},
        )
        .unwrap();
        ram[4..12].fill(0x44);

        // Reading at P=1 sees original 0x10 everywhere.
        let mut view = ram;
        assert!(j.apply_undo_after(1, 0x1000, &mut view));
        assert_eq!(view, [0x10; 16]);

        // Reading at P=2 sees op2 bytes [0..8)=0x22, [8..16)=0x10.
        let mut view2 = ram;
        assert!(j.apply_undo_after(2, 0x1000, &mut view2));
        assert_eq!(&view2[0..8], &[0x22; 8]);
        assert_eq!(&view2[8..16], &[0x10; 8]);

        // Landing GPU bytes 0xAA on [0..10) at P=1 patches op2 on [0..8) and op4 on [8..10)
        // WITHOUT modifying RAM or op4's overlapping [4..8) bytes!
        j.patch_first_after(1, 0x1000, &[0xAA; 10]);
        let mut view1_after = ram;
        assert!(j.apply_undo_after(1, 0x1000, &mut view1_after));
        assert_eq!(&view1_after[0..10], &[0xAA; 10]);
        assert_eq!(&view1_after[10..16], &[0x10; 6]);

        // Reading at P=2 still sees op2's bytes (0x22) on [4..8) (NOT overwritten by GPU landing
        // at P=1!), and sees GPU bytes 0xAA on [8..10) via op4.
        let mut view2_after = ram;
        assert!(j.apply_undo_after(2, 0x1000, &mut view2_after));
        assert_eq!(&view2_after[0..8], &[0x22; 8]);
        assert_eq!(&view2_after[8..10], &[0xAA; 2]);
        assert_eq!(&view2_after[10..16], &[0x10; 6]);

        // Prune op2; op4 remains.
        j.prune_up_to(2);
        assert!(j.overlaps_after(2, &[(0x1004, 4)]));
        assert!(!j.overlaps_after(2, &[(0x1000, 4)]));
        j.prune_up_to(4);
        assert!(!j.overlaps_after(0, &[(0x1000, 16)]));
    }

    #[test]
    fn full_journal_waits_for_prune_and_wakes_on_disconnect() {
        let j = Arc::new(UndoJournal::with_limits(1, 8));
        j.record_batch_before_write(
            1,
            &[(0x2000, 4)],
            |_, dst| {
                dst.fill(1);
                Ok(())
            },
            || {},
            || {},
        )
        .unwrap();

        let (entered_tx, entered_rx) = mpsc::channel();
        let (done_tx, done_rx) = mpsc::channel();
        let j2 = Arc::clone(&j);
        let t = thread::spawn(move || {
            let res = j2.record_batch_before_write(
                2,
                &[(0x3000, 4)],
                |_, dst| {
                    dst.fill(2);
                    Ok(())
                },
                || {
                    let _ = entered_tx.send(());
                },
                || {},
            );
            let _ = done_tx.send(res);
        });
        entered_rx.recv_timeout(Duration::from_secs(5)).unwrap();
        assert!(done_rx.recv_timeout(Duration::from_millis(30)).is_err());

        // `patch_first_after` never blocks even while full.
        j.patch_first_after(0, 0x2000, &[9; 4]);
        j.prune_up_to(1);
        assert!(
            done_rx
                .recv_timeout(Duration::from_secs(5))
                .unwrap()
                .is_ok()
        );
        t.join().unwrap();

        // Now full again with op 2; disconnect wakes waiter with explicit error.
        let (entered2_tx, entered2_rx) = mpsc::channel();
        let (done2_tx, done2_rx) = mpsc::channel();
        let j3 = Arc::clone(&j);
        let t2 = thread::spawn(move || {
            let res = j3.record_batch_before_write(
                3,
                &[(0x4000, 4)],
                |_, dst| {
                    dst.fill(3);
                    Ok(())
                },
                || {
                    let _ = entered2_tx.send(());
                },
                || {},
            );
            let _ = done2_tx.send(res);
        });
        entered2_rx.recv_timeout(Duration::from_secs(5)).unwrap();
        j.mark_disconnected();
        assert_eq!(
            done2_rx.recv_timeout(Duration::from_secs(5)).unwrap(),
            Err(GpuExecError::InvalidSurface("undo_journal_disconnected"))
        );
        t2.join().unwrap();
    }

    #[test]
    fn bucket_refcounting_and_wide_entries_track_prune_accurately() {
        let j = UndoJournal::new();
        // Two overlapping entries on page 0x10_0000 at ops 1 and 2.
        j.record_batch_before_write(
            1,
            &[(0x10_0000, 16)],
            |_, dst| {
                dst.fill(1);
                Ok(())
            },
            || {},
            || {},
        )
        .unwrap();
        j.record_batch_before_write(
            2,
            &[(0x10_0008, 16)],
            |_, dst| {
                dst.fill(2);
                Ok(())
            },
            || {},
            || {},
        )
        .unwrap();
        assert!(j.overlaps_after(0, &[(0x10_0000, 8)]));
        assert!(!j.overlaps_after(0, &[(0x20_0000, 8)]));

        // Pruning op 1 must keep the bucket active for op 2.
        j.prune_up_to(1);
        assert!(j.overlaps_after(1, &[(0x10_0010, 8)]));
        j.prune_up_to(2);
        assert!(j.is_empty());
        assert!(!j.overlaps_after(0, &[(0x10_0000, 16)]));

        // Wide entry (> 64 pages = 300 KiB) flips `has_wide` until pruned.
        j.record_batch_before_write(
            3,
            &[(0x30_0000, 300 * 1024)],
            |_, dst| {
                dst.fill(3);
                Ok(())
            },
            || {},
            || {},
        )
        .unwrap();
        assert!(j.has_wide.load(Ordering::Acquire));
        assert!(j.overlaps_after(2, &[(0x34_0000, 4)]));
        assert!(!j.overlaps_after(2, &[(0x50_0000, 4)]));
        j.prune_up_to(3);
        assert!(!j.has_wide.load(Ordering::Acquire));
        assert!(j.is_empty());
    }
}
