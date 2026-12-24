//! Storage buffers the GPU wrote and the guest has not received yet.

use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, PoisonError};

use viberden_types::PageIndex;

use super::lands_in_flight::{InFlightLand, LandsInFlight};
use crate::resident_surfaces::{
    FxHashMap, FxHashSet, PhysBlockBitmap, normalize_phys_ranges, ranges_overlap,
};

/// Cache entry and physical segments an SSBO is landed into.
type EarlyLandTarget = (u64, Arc<[(u64, u64, u64)]>);

/// Sorted disjoint byte intervals `[start, end)` relative to an SSBO entry base.
pub(super) type DirtySsboSpanList = Vec<(u64, u64)>;

/// Paired `(page_aligned_spans, exact_byte_spans)` for one GPU-dirty SSBO entry.
pub(super) type DirtySsboSpanPair = (DirtySsboSpanList, DirtySsboSpanList);

/// What a record holds after bytes were added to it.
pub(super) struct AddedSpans {
    /// All pages and all bytes that the record holds.
    pub(super) held: DirtySsboSpanPair,
    /// Where the bytes that it did not hold before are in memory.
    pub(super) new_phys: Arc<[(u64, u64)]>,
    /// The generation of the index from now on.
    pub(super) index_gen: u64,
}

/// Result of advancing a dirty SSBO record's `write_seq`.
pub(super) enum EarlyLandWriteSeqStatus {
    /// No early landing is in flight; `HostMemory` pages are already armed.
    Updated,
    /// An async early landing is currently committing; caller must synchronize `HostMemory`.
    EarlyLandingActive(Arc<[(u64, u64)]>),
}

#[derive(Debug, Clone)]
pub(super) struct DirtySsboRecord {
    pub(super) entry_base: u64,
    /// Sorted, disjoint, non-adjacent page-aligned `[off_pg, end_pg)` spans within `entry_base`.
    dirty_spans: Vec<(u64, u64)>,
    /// Sorted, disjoint, exact byte `[raw_off, raw_end)` spans actually writable by compute
    /// shaders within `entry_base` (always a subset of `dirty_spans`). Used for read-only bus
    /// overlap checks so unrelated sub-page data (e.g. CPU-written cbufs in the same 4 KiB page)
    /// does not trigger false-sharing GPU readbacks.
    exact_dirty_spans: Vec<(u64, u64)>,
    pub(super) content_id: u64,
    /// Exact Puller `WorkSeq` of the latest GPU write covering this SSBO (used to guard async
    /// early landing against races with newer Puller dispatches).
    write_seq: u64,
    /// Temporarily blocks CPU write overlays while `VulkanWorker` commits an early landing.
    block_overlays: bool,
    /// Exact `(va_offset_in_entry, seg_paddr, seg_len)` segments covering ONLY `dirty_spans`.
    pub(super) phys_segments: Arc<[(u64, u64, u64)]>,
    /// Flat `(seg_paddr, seg_len)` projection of `phys_segments` for page-level overlap checks.
    phys_ranges: Arc<[(u64, u64)]>,
    /// Normalized physical `(paddr, len)` projection of `phys_segments` clipped to
    /// `exact_dirty_spans` for sub-page exact read overlap checks.
    exact_phys_ranges: Arc<[(u64, u64)]>,
    pub(super) pending_overlays: Vec<(u64, Vec<u8>)>,
}

/// Clips sorted `(va_offset, seg_paddr, seg_len)` segments against sorted disjoint `[s, e)`
/// byte spans and returns normalized `(paddr, len)` physical ranges.
fn clip_segments_to_spans(
    phys_segments: &[(u64, u64, u64)],
    spans: &[(u64, u64)],
) -> Arc<[(u64, u64)]> {
    if phys_segments.is_empty() || spans.is_empty() {
        return Arc::from([]);
    }
    let mut out: Vec<(u64, u64)> = Vec::with_capacity(spans.len());
    let mut span_idx = 0usize;
    for &(seg_off, seg_pa, seg_len) in phys_segments {
        if seg_len == 0 {
            continue;
        }
        let seg_end = seg_off.saturating_add(seg_len);
        while let Some(&(_, se)) = spans.get(span_idx) {
            if se <= seg_off {
                span_idx = span_idx.saturating_add(1);
            } else {
                break;
            }
        }
        let mut scan = span_idx;
        while let Some(&(ss, se)) = spans.get(scan) {
            if ss >= seg_end {
                break;
            }
            let lo = seg_off.max(ss);
            let hi = seg_end.min(se);
            if lo < hi {
                let pa = seg_pa.saturating_add(lo.saturating_sub(seg_off));
                out.push((pa, hi.saturating_sub(lo)));
            }
            if se <= seg_end {
                scan = scan.saturating_add(1);
            } else {
                break;
            }
        }
    }
    normalize_phys_ranges(&mut out);
    Arc::from(out)
}

/// The parts of `spans` that `held` does not cover, both in order and apart from each other.
fn spans_not_held(spans: &[(u64, u64)], held: &[(u64, u64)]) -> Vec<(u64, u64)> {
    spans
        .iter()
        .flat_map(|&(start, end)| subtract_dirty_spans(start, end, held))
        .collect()
}

/// Returns the sub-intervals of `[off_pg, end_pg)` not already covered by sorted disjoint `existing`.
pub(super) fn subtract_dirty_spans(
    off_pg: u64,
    end_pg: u64,
    existing: &[(u64, u64)],
) -> Vec<(u64, u64)> {
    if off_pg >= end_pg {
        return Vec::new();
    }
    let mut cur = off_pg;
    let mut missing = Vec::new();
    for &(s, e) in existing {
        if e <= cur {
            continue;
        }
        if s >= end_pg {
            break;
        }
        if s > cur {
            missing.push((cur, s));
        }
        cur = cur.max(e);
        if cur >= end_pg {
            break;
        }
    }
    if cur < end_pg {
        missing.push((cur, end_pg));
    }
    missing
}

/// Inserts sorted/unsorted `[s, e)` spans into sorted disjoint `dst`, merging only touching or
/// overlapping intervals (never bridging clean gaps).
fn merge_disjoint_dirty_spans(dst: &mut Vec<(u64, u64)>, add: &[(u64, u64)]) {
    dst.extend(add.iter().copied().filter(|&(s, e)| s < e));
    if dst.len() <= 1 {
        return;
    }
    dst.sort_unstable();
    let mut w = 0usize;
    for r in 1..dst.len() {
        if let (Some(&(s, e)), Some(&(_, cur_end))) = (dst.get(r), dst.get(w)) {
            if s <= cur_end {
                if let Some(slot) = dst.get_mut(w) {
                    slot.1 = cur_end.max(e);
                }
            } else {
                w = w.saturating_add(1);
                if let Some(slot) = dst.get_mut(w) {
                    *slot = (s, e);
                }
            }
        }
    }
    dst.truncate(w.saturating_add(1));
}

/// Takes the bytes from `start` to `end` out of `overlays`.
fn cut_overlays(overlays: &mut Vec<(u64, Vec<u8>)>, (start, end): (u64, u64)) {
    let mut kept = Vec::with_capacity(overlays.len());
    for (off, mut bytes) in std::mem::take(overlays) {
        let overlay_end = off.saturating_add(bytes.len() as u64);
        if overlay_end <= start || off >= end {
            kept.push((off, bytes));
            continue;
        }
        if overlay_end > end {
            let from = usize::try_from(end.saturating_sub(off)).unwrap_or(usize::MAX);
            kept.push((end, bytes.get(from..).unwrap_or(&[]).to_vec()));
        }
        if off < start {
            bytes.truncate(usize::try_from(start.saturating_sub(off)).unwrap_or(0));
            kept.push((off, bytes));
        }
    }
    *overlays = kept;
}

/// Guest pages are tracked in this size.
const REPORT_PAGE_BYTES: u64 = 0x1000;

const MAX_PENDING_SSBO_OVERLAYS: usize = 16_384;
const MAX_COALESCED_SSBO_OVERLAY_BYTES: usize = 65_536;

pub(super) fn merge_pending_overlays(
    mut spans: Vec<(usize, Vec<u8>)>,
    overlays: &[(u64, Vec<u8>)],
) -> Vec<(usize, Vec<u8>)> {
    if overlays.is_empty() {
        return spans;
    }
    spans.reserve(overlays.len());
    for (off, bytes) in overlays {
        if !bytes.is_empty()
            && let Ok(off_usize) = usize::try_from(*off)
        {
            spans.push((off_usize, bytes.clone()));
        }
    }
    spans
}

/// Shared lock-free-checked index of GPU-dirty writable resident SSBOs whose latest bytes live on
/// the Vulkan worker and must be landed before overlapping bus reads/writes or CPU resume.
/// Producer `image_id` namespace for GPU-dirty resident SSBOs (high generation bit keeps it
/// strictly disjoint from [`ResidentSurfaceTable`] image IDs).
#[must_use]
pub(super) const fn ssbo_producer_id(content_id: u64) -> u64 {
    (0x8000_0000u64 << 32) | (content_id & 0xFFFF_FFFF)
}

const READ_HISTORY_INITIAL_LEASE_SUBMITS: u64 = 64;
const READ_HISTORY_MAX_LEASE_SUBMITS: u64 = 512;
const READ_HISTORY_PROBE_WINDOW_SUBMITS: u64 = 16;

#[derive(Debug, Clone, Copy)]
struct ReadHistoryLease {
    lease_submits: u64,
    probe_at_submit: u64,
    probe_started_at: u64,
}

/// Records taken out of the index, plus the landing that keeps other threads off their bytes.
/// Keep `in_flight` until the bytes are in guest RAM or the records are restored.
pub(super) struct TakenSsbos {
    pub(super) records: Vec<DirtySsboRecord>,
    pub(super) in_flight: Option<InFlightLand>,
}

pub(super) struct DirtySsboIndex {
    pub(super) count: AtomicU64,
    pub(super) mutation_gen: AtomicU64,
    phys_bbox_min: AtomicU64,
    phys_bbox_max: AtomicU64,
    pub(super) va_bbox_min: AtomicU64,
    pub(super) va_bbox_max: AtomicU64,
    phys_bitmap: PhysBlockBitmap,
    pub(super) va_bitmap: PhysBlockBitmap,
    pub(super) bus_lands: AtomicU64,
    pub(super) host_lands: AtomicU64,
    pub(super) has_pending_syncs: AtomicBool,
    pub(super) has_pending_overlays: AtomicBool,
    early_landing_active: AtomicBool,
    has_read_history: AtomicBool,
    read_history_gen: AtomicU64,
    current_submit_seq: AtomicU64,
    next_probe_submit: AtomicU64,
    overlay_hits: AtomicU64,
    pub(super) overlay_fallbacks: AtomicU64,
    records: Mutex<Vec<DirtySsboRecord>>,
    /// Records taken by a landing that has not written guest RAM yet.
    in_flight: Arc<LandsInFlight>,
    /// Start and buffer of the windows whose writes came to memory.
    pending_host_syncs: Mutex<Vec<(u64, u64)>>,
    read_history_leases: Mutex<FxHashMap<u64, ReadHistoryLease>>,
}

impl Default for DirtySsboIndex {
    fn default() -> Self {
        Self {
            count: AtomicU64::new(0),
            mutation_gen: AtomicU64::new(1),
            phys_bbox_min: AtomicU64::new(u64::MAX),
            phys_bbox_max: AtomicU64::new(0),
            va_bbox_min: AtomicU64::new(u64::MAX),
            va_bbox_max: AtomicU64::new(0),
            phys_bitmap: PhysBlockBitmap::default(),
            va_bitmap: PhysBlockBitmap::default(),
            bus_lands: AtomicU64::new(0),
            host_lands: AtomicU64::new(0),
            has_pending_syncs: AtomicBool::new(false),
            has_pending_overlays: AtomicBool::new(false),
            early_landing_active: AtomicBool::new(false),
            has_read_history: AtomicBool::new(false),
            read_history_gen: AtomicU64::new(1),
            current_submit_seq: AtomicU64::new(0),
            next_probe_submit: AtomicU64::new(u64::MAX),
            overlay_hits: AtomicU64::new(0),
            overlay_fallbacks: AtomicU64::new(0),
            records: Mutex::new(Vec::new()),
            in_flight: Arc::default(),
            pending_host_syncs: Mutex::new(Vec::new()),
            read_history_leases: Mutex::new(FxHashMap::default()),
        }
    }
}

impl DirtySsboIndex {
    fn recompute_bboxes(&self, records: &[DirtySsboRecord]) {
        self.mutation_gen.fetch_add(1, Ordering::Release);
        let mut p_lo = u64::MAX;
        let mut p_hi = 0u64;
        let mut v_lo = u64::MAX;
        let mut v_hi = 0u64;
        let mut p_words = [0u64; PhysBlockBitmap::WORDS];
        let mut v_words = [0u64; PhysBlockBitmap::WORDS];
        for rec in records {
            for &(s, e) in &rec.dirty_spans {
                if e > s {
                    let va = rec.entry_base.saturating_add(s);
                    let span_len = e.saturating_sub(s);
                    v_lo = v_lo.min(va);
                    v_hi = v_hi.max(rec.entry_base.saturating_add(e));
                    PhysBlockBitmap::mark_range_words(&mut v_words, va, span_len);
                }
            }
            for &(pa, len) in rec.phys_ranges.iter() {
                if len > 0 {
                    p_lo = p_lo.min(pa);
                    p_hi = p_hi.max(pa.saturating_add(len));
                    PhysBlockBitmap::mark_range_words(&mut p_words, pa, len);
                }
            }
        }
        self.phys_bitmap.or_words(&p_words);
        self.va_bitmap.or_words(&v_words);
        self.phys_bbox_min.store(p_lo, Ordering::Release);
        self.phys_bbox_max.store(p_hi, Ordering::Release);
        self.va_bbox_min.store(v_lo, Ordering::Release);
        self.va_bbox_max.store(v_hi, Ordering::Release);
        self.phys_bitmap.store_words(&p_words);
        self.va_bitmap.store_words(&v_words);
    }

    fn widen_va_bbox(&self, va: u64, len: u64) {
        if len > 0 {
            self.va_bbox_min.fetch_min(va, Ordering::AcqRel);
            self.va_bbox_max
                .fetch_max(va.saturating_add(len), Ordering::AcqRel);
        }
    }

    /// Buffers whose GPU writes are not in guest RAM yet, counting landings in flight.
    pub(super) fn count(&self) -> u64 {
        // Records first: a landing is registered before its record leaves the index.
        let records = self.count.load(Ordering::Acquire);
        records.saturating_add(self.in_flight.count())
    }

    /// Times a thread waited for another thread's landing.
    pub(super) fn land_waits(&self) -> u64 {
        self.in_flight.waits()
    }

    pub(super) fn bus_lands(&self) -> u64 {
        self.bus_lands.load(Ordering::Relaxed)
    }

    pub(super) fn host_lands(&self) -> u64 {
        self.host_lands.load(Ordering::Relaxed)
    }

    pub(super) fn has_pending_syncs(&self) -> bool {
        self.has_pending_syncs.load(Ordering::Acquire)
    }

    pub(super) fn has_pending_overlays(&self) -> bool {
        self.has_pending_overlays.load(Ordering::Acquire)
    }

    pub(super) fn early_landing_active(&self) -> bool {
        self.early_landing_active.load(Ordering::Acquire)
    }

    pub(super) fn read_history_gen(&self) -> u64 {
        self.read_history_gen.load(Ordering::Acquire)
    }

    fn recompute_read_history_probe_deadline(&self, leases: &FxHashMap<u64, ReadHistoryLease>) {
        let mut next = u64::MAX;
        let mut any_active = false;
        for lease in leases.values() {
            if lease.probe_started_at == 0 {
                any_active = true;
                next = next.min(lease.probe_at_submit);
            } else {
                next = next.min(
                    lease
                        .probe_started_at
                        .saturating_add(READ_HISTORY_PROBE_WINDOW_SUBMITS),
                );
            }
        }
        self.next_probe_submit.store(next, Ordering::Release);
        self.has_read_history.store(any_active, Ordering::Release);
    }

    /// Advances decaying eager-readback leases at each GPFIFO submit boundary.
    ///
    /// Fast path is lock-free (`submit_seq < next_probe_submit`). When a lease reaches its probe
    /// deadline, eager early-landing pauses for `16` submits (`~2+` frames): active CPU-read
    /// SSBOs trigger one synchronous land that immediately doubles their lease (up to `512`
    /// submits), while one-shot boot/load SSBOs expire cleanly out of `read_history`.
    pub(super) fn on_submit_boundary(&self, submit_seq: u64) {
        self.current_submit_seq.store(submit_seq, Ordering::Relaxed);
        if submit_seq < self.next_probe_submit.load(Ordering::Acquire) {
            return;
        }
        let mut leases = self
            .read_history_leases
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        let mut changed = false;
        leases.retain(|_, lease| {
            if lease.probe_started_at == 0 {
                if submit_seq >= lease.probe_at_submit {
                    lease.probe_started_at = submit_seq.max(1);
                    changed = true;
                }
                true
            } else if submit_seq
                >= lease
                    .probe_started_at
                    .saturating_add(READ_HISTORY_PROBE_WINDOW_SUBMITS)
            {
                changed = true;
                false
            } else {
                true
            }
        });
        self.recompute_read_history_probe_deadline(&leases);
        if changed {
            self.read_history_gen.fetch_add(1, Ordering::Release);
        }
    }

    pub(super) fn record_read_history(&self, entry_base: u64) {
        let cur_sub = self.current_submit_seq.load(Ordering::Relaxed);
        let mut leases = self
            .read_history_leases
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        let active_changed = if let Some(lease) = leases.get_mut(&entry_base) {
            let was_probing = lease.probe_started_at != 0;
            lease.lease_submits = lease.lease_submits.saturating_mul(2).clamp(
                READ_HISTORY_INITIAL_LEASE_SUBMITS,
                READ_HISTORY_MAX_LEASE_SUBMITS,
            );
            lease.probe_at_submit = cur_sub.saturating_add(lease.lease_submits);
            lease.probe_started_at = 0;
            was_probing
        } else {
            leases.insert(
                entry_base,
                ReadHistoryLease {
                    lease_submits: READ_HISTORY_INITIAL_LEASE_SUBMITS,
                    probe_at_submit: cur_sub.saturating_add(READ_HISTORY_INITIAL_LEASE_SUBMITS),
                    probe_started_at: 0,
                },
            );
            true
        };
        self.recompute_read_history_probe_deadline(&leases);
        if active_changed {
            self.read_history_gen.fetch_add(1, Ordering::Release);
        }
    }

    pub(super) fn snapshot_active_read_history(&self, out: &mut FxHashSet<u64>) -> u64 {
        if !self.has_read_history.load(Ordering::Acquire) {
            out.clear();
            return self.read_history_gen.load(Ordering::Acquire);
        }
        let leases = self
            .read_history_leases
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        out.clear();
        for (&base, lease) in leases.iter() {
            if lease.probe_started_at == 0 {
                out.insert(base);
            }
        }
        self.read_history_gen.load(Ordering::Acquire)
    }

    #[cfg(test)]
    pub(super) fn is_in_read_history(&self, entry_base: u64) -> bool {
        if !self.has_read_history.load(Ordering::Acquire) {
            return false;
        }
        let guard = self
            .read_history_leases
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        guard
            .get(&entry_base)
            .is_some_and(|lease| lease.probe_started_at == 0)
    }

    pub(super) fn try_record_overlays(&self, writes: &[(u64, &[u8])]) -> bool {
        if writes.is_empty() || self.count.load(Ordering::Acquire) == 0 {
            self.overlay_fallbacks.fetch_add(1, Ordering::Relaxed);
            return false;
        }
        let mut guard = self.records.lock().unwrap_or_else(PoisonError::into_inner);
        let mut total_existing: usize = guard.iter().map(|r| r.pending_overlays.len()).sum();
        let mut staged: Vec<(usize, u64, &[u8])> = Vec::with_capacity(writes.len());
        let mut tail_span: Vec<Option<(u64, usize)>> = guard
            .iter()
            .map(|r| r.pending_overlays.last().map(|(o, b)| (*o, b.len())))
            .collect();

        for &(pa, bytes) in writes {
            if bytes.is_empty() {
                continue;
            }
            let mut cur_pa = pa;
            let mut rem = bytes;
            while !rem.is_empty() {
                let mut hit: Option<(usize, u64, usize)> = None;
                let mut ambiguous = false;
                for (idx, rec) in guard.iter().enumerate() {
                    for &(seg_off, seg_pa, seg_len) in rec.phys_segments.iter() {
                        let seg_end = seg_pa.saturating_add(seg_len);
                        if cur_pa >= seg_pa && cur_pa < seg_end {
                            if rec.block_overlays {
                                self.overlay_fallbacks.fetch_add(1, Ordering::Relaxed);
                                return false;
                            }
                            if hit.is_some() {
                                ambiguous = true;
                                break;
                            }
                            let in_seg = cur_pa.saturating_sub(seg_pa);
                            let avail = usize::try_from(seg_len.saturating_sub(in_seg))
                                .unwrap_or(usize::MAX)
                                .min(rem.len());
                            hit = Some((idx, seg_off.saturating_add(in_seg), avail));
                            break;
                        }
                    }
                    if ambiguous {
                        break;
                    }
                }
                let Some((idx, rel_off, take)) = hit else {
                    self.overlay_fallbacks.fetch_add(1, Ordering::Relaxed);
                    return false;
                };
                if ambiguous || take == 0 {
                    self.overlay_fallbacks.fetch_add(1, Ordering::Relaxed);
                    return false;
                }
                let (Some((chunk, rest)), Some(tail)) =
                    (rem.split_at_checked(take), tail_span.get_mut(idx))
                else {
                    self.overlay_fallbacks.fetch_add(1, Ordering::Relaxed);
                    return false;
                };
                if let Some((last_off, last_len)) = *tail
                    && last_off.saturating_add(last_len as u64) == rel_off
                    && last_len.saturating_add(take) <= MAX_COALESCED_SSBO_OVERLAY_BYTES
                {
                    *tail = Some((last_off, last_len.saturating_add(take)));
                } else {
                    total_existing = total_existing.saturating_add(1);
                    if total_existing > MAX_PENDING_SSBO_OVERLAYS {
                        self.overlay_fallbacks.fetch_add(1, Ordering::Relaxed);
                        return false;
                    }
                    *tail = Some((rel_off, take));
                }
                staged.push((idx, rel_off, chunk));
                cur_pa = cur_pa.saturating_add(take as u64);
                rem = rest;
            }
        }
        if staged.is_empty() {
            return true;
        }
        for (idx, rel_off, chunk) in staged {
            let Some(record) = guard.get_mut(idx) else {
                continue;
            };
            let overlays = &mut record.pending_overlays;
            // Coalesce sequential appends or exact-range overwrites against the last 4 entries
            // so interleaved struct writes do not blow the pending overlay cap.
            let mut merged = false;
            for (prev_off, prev_bytes) in overlays.iter_mut().rev().take(4) {
                if *prev_off == rel_off && prev_bytes.len() == chunk.len() {
                    prev_bytes.copy_from_slice(chunk);
                    merged = true;
                    break;
                }
                if prev_off.saturating_add(prev_bytes.len() as u64) == rel_off
                    && prev_bytes.len().saturating_add(chunk.len())
                        <= MAX_COALESCED_SSBO_OVERLAY_BYTES
                {
                    prev_bytes.extend_from_slice(chunk);
                    merged = true;
                    break;
                }
            }
            if !merged {
                overlays.push((rel_off, chunk.to_vec()));
            }
        }
        self.has_pending_overlays.store(true, Ordering::Release);
        self.overlay_hits.fetch_add(1, Ordering::Relaxed);
        true
    }

    pub(super) fn take_overlays_for(&self, content_id: u64) -> Vec<(u64, Vec<u8>)> {
        if !self.has_pending_overlays.load(Ordering::Acquire) {
            return Vec::new();
        }
        let mut guard = self.records.lock().unwrap_or_else(PoisonError::into_inner);
        let mut taken = Vec::new();
        if let Some(rec) = guard.iter_mut().find(|r| r.content_id == content_id) {
            taken = std::mem::take(&mut rec.pending_overlays);
        }
        let any_left = guard.iter().any(|r| !r.pending_overlays.is_empty());
        self.has_pending_overlays.store(any_left, Ordering::Release);
        taken
    }

    pub(super) fn mutation_gen(&self) -> u64 {
        self.mutation_gen.load(Ordering::Acquire)
    }

    pub(super) fn clone_dirty_and_exact_spans(&self, content_id: u64) -> DirtySsboSpanPair {
        if self.count.load(Ordering::Acquire) == 0 {
            return (Vec::new(), Vec::new());
        }
        let guard = self.records.lock().unwrap_or_else(PoisonError::into_inner);
        guard
            .iter()
            .find(|r| r.content_id == content_id)
            .map_or_else(
                || (Vec::new(), Vec::new()),
                |r| (r.dirty_spans.clone(), r.exact_dirty_spans.clone()),
            )
    }

    /// Adds bytes on pages that the record holds already. Returns `None` when the record landed.
    pub(super) fn add_exact_dirty_span(
        &self,
        content_id: u64,
        exact_span: (u64, u64),
    ) -> Option<AddedSpans> {
        let mut guard = self.records.lock().unwrap_or_else(PoisonError::into_inner);
        let rec = guard.iter_mut().find(|r| r.content_id == content_id)?;
        let new = spans_not_held(&[exact_span], &rec.exact_dirty_spans);
        let index_gen = if new.is_empty() {
            self.mutation_gen.load(Ordering::Acquire)
        } else {
            merge_disjoint_dirty_spans(&mut rec.exact_dirty_spans, &new);
            rec.exact_phys_ranges =
                clip_segments_to_spans(&rec.phys_segments, &rec.exact_dirty_spans);
            self.next_mutation_gen()
        };
        let added = AddedSpans {
            held: (rec.dirty_spans.clone(), rec.exact_dirty_spans.clone()),
            new_phys: clip_segments_to_spans(&rec.phys_segments, &new),
            index_gen,
        };
        self.drop_overlays_of_others(&mut guard, content_id, &added.new_phys);
        Some(added)
    }

    /// Advances `rec.write_seq` to at least `write_seq` and returns `EarlyLandingActive(phys)`
    /// only when an asynchronous early landing is actively in flight (`block_overlays == true`),
    /// avoiding redundant `HostMemory` `PageLedger` page walks on repeated compute dispatches.
    pub(super) fn set_write_seq_if_early_landing(
        &self,
        content_id: u64,
        write_seq: u64,
    ) -> Option<EarlyLandWriteSeqStatus> {
        let mut guard = self.records.lock().unwrap_or_else(PoisonError::into_inner);
        let rec = guard.iter_mut().find(|r| r.content_id == content_id)?;
        rec.write_seq = rec.write_seq.max(write_seq);
        if rec.block_overlays {
            Some(EarlyLandWriteSeqStatus::EarlyLandingActive(Arc::clone(
                &rec.exact_phys_ranges,
            )))
        } else {
            Some(EarlyLandWriteSeqStatus::Updated)
        }
    }

    pub(super) fn begin_early_land(
        &self,
        content_id: u64,
        expected_write_seq: u64,
    ) -> Option<EarlyLandTarget> {
        let mut guard = self.records.lock().unwrap_or_else(PoisonError::into_inner);
        let rec = guard.iter_mut().find(|r| r.content_id == content_id)?;
        if rec.write_seq != expected_write_seq
            || !rec.pending_overlays.is_empty()
            || rec.block_overlays
        {
            return None;
        }
        rec.block_overlays = true;
        self.early_landing_active.store(true, Ordering::Release);
        Some((rec.entry_base, Arc::clone(&rec.phys_segments)))
    }

    pub(super) fn finish_early_land(&self, content_id: u64, expected_write_seq: u64, landed: bool) {
        let mut landed_base: Option<u64> = None;
        {
            let mut guard = self.records.lock().unwrap_or_else(PoisonError::into_inner);
            if let Some(pos) = guard.iter().position(|r| r.content_id == content_id) {
                let matches_seq = guard
                    .get(pos)
                    .is_some_and(|r| r.write_seq == expected_write_seq);
                if landed && matches_seq {
                    let removed = guard.swap_remove(pos);
                    landed_base = Some(removed.entry_base);
                    self.recompute_bboxes(&guard);
                    self.count.store(guard.len() as u64, Ordering::Release);
                    let any_left = guard.iter().any(|r| !r.pending_overlays.is_empty());
                    self.has_pending_overlays.store(any_left, Ordering::Release);
                } else if let Some(slot) = guard.get_mut(pos) {
                    slot.block_overlays = false;
                }
                let any_early = guard.iter().any(|r| r.block_overlays);
                self.early_landing_active
                    .store(any_early, Ordering::Release);
            }
        }
        if let Some(entry_base) = landed_base {
            self.push_host_sync(entry_base, content_id);
        }
    }

    pub(super) fn insert_dirty_spans(
        &self,
        entry_base: u64,
        content_id: u64,
        write_seq: u64,
        add_spans: &[(u64, u64)],
        add_exact_spans: &[(u64, u64)],
        add_segments: &[(u64, u64, u64)],
    ) -> AddedSpans {
        let mut guard = self.records.lock().unwrap_or_else(PoisonError::into_inner);
        for &(s, e) in add_spans {
            if e > s {
                let va = entry_base.saturating_add(s);
                let span_len = e.saturating_sub(s);
                self.va_bitmap.insert_range(va, span_len);
                self.widen_va_bbox(va, span_len);
            }
        }
        for &(_, pa, len) in add_segments {
            if len > 0 {
                self.phys_bitmap.insert_range(pa, len);
                self.phys_bbox_min.fetch_min(pa, Ordering::AcqRel);
                self.phys_bbox_max
                    .fetch_max(pa.saturating_add(len), Ordering::AcqRel);
            }
        }
        if let Some(rec) = guard.iter_mut().find(|r| r.content_id == content_id) {
            rec.write_seq = rec.write_seq.max(write_seq);
            let new = spans_not_held(add_exact_spans, &rec.exact_dirty_spans);
            merge_disjoint_dirty_spans(&mut rec.dirty_spans, add_spans);
            merge_disjoint_dirty_spans(&mut rec.exact_dirty_spans, add_exact_spans);
            let mut segs: Vec<(u64, u64, u64)> =
                Vec::with_capacity(rec.phys_segments.len().saturating_add(add_segments.len()));
            segs.extend_from_slice(&rec.phys_segments);
            segs.extend_from_slice(add_segments);
            segs.sort_unstable_by_key(|&(va_off, _, _)| va_off);
            let mut ranges: Vec<(u64, u64)> = segs.iter().map(|&(_, pa, len)| (pa, len)).collect();
            normalize_phys_ranges(&mut ranges);
            rec.exact_phys_ranges = clip_segments_to_spans(&segs, &rec.exact_dirty_spans);
            let new_phys = clip_segments_to_spans(&segs, &new);
            rec.phys_segments = Arc::from(segs);
            rec.phys_ranges = Arc::from(ranges);
            let held = (rec.dirty_spans.clone(), rec.exact_dirty_spans.clone());
            self.drop_overlays_of_others(&mut guard, content_id, &new_phys);
            return AddedSpans {
                held,
                new_phys,
                index_gen: self.next_mutation_gen(),
            };
        }
        let mut dirty_spans = Vec::with_capacity(add_spans.len());
        merge_disjoint_dirty_spans(&mut dirty_spans, add_spans);
        let mut exact_dirty_spans = Vec::with_capacity(add_exact_spans.len());
        merge_disjoint_dirty_spans(&mut exact_dirty_spans, add_exact_spans);
        let mut segs: Vec<(u64, u64, u64)> = add_segments.to_vec();
        segs.sort_unstable_by_key(|&(va_off, _, _)| va_off);
        let mut ranges: Vec<(u64, u64)> = segs.iter().map(|&(_, pa, len)| (pa, len)).collect();
        normalize_phys_ranges(&mut ranges);
        let exact_phys_ranges = clip_segments_to_spans(&segs, &exact_dirty_spans);
        let held = (dirty_spans.clone(), exact_dirty_spans.clone());
        let new_phys = Arc::clone(&exact_phys_ranges);
        guard.push(DirtySsboRecord {
            entry_base,
            dirty_spans,
            exact_dirty_spans,
            content_id,
            write_seq,
            block_overlays: false,
            phys_segments: Arc::from(segs),
            phys_ranges: Arc::from(ranges),
            exact_phys_ranges,
            pending_overlays: Vec::new(),
        });
        self.count.store(guard.len() as u64, Ordering::Release);
        self.drop_overlays_of_others(&mut guard, content_id, &new_phys);
        AddedSpans {
            held,
            new_phys,
            index_gen: self.next_mutation_gen(),
        }
    }

    fn next_mutation_gen(&self) -> u64 {
        self.mutation_gen
            .fetch_add(1, Ordering::Release)
            .wrapping_add(1)
    }

    /// Whether bytes on the page at `pa` belong to a record other than `content_id`.
    pub(super) fn page_has_other_record(&self, content_id: u64, pa: u64) -> bool {
        let page = [(pa, REPORT_PAGE_BYTES)];
        if !self.overlaps_record_pages(&page) {
            return false;
        }
        let guard = self.records.lock().unwrap_or_else(PoisonError::into_inner);
        guard
            .iter()
            .any(|r| r.content_id != content_id && ranges_overlap(&r.phys_ranges, &page))
    }

    pub(super) fn has_record(&self, content_id: u64) -> bool {
        let guard = self.records.lock().unwrap_or_else(PoisonError::into_inner);
        guard.iter().any(|r| r.content_id == content_id)
    }

    /// Registers the bytes of a report on the page `(virtual, physical)`. Returns where those that
    /// were not registered yet are in memory, and whether the page had a record before.
    pub(super) fn insert_report(
        &self,
        content_id: u64,
        (page, frame): (u64, u64),
        span: (u64, u64),
        write_seq: u64,
    ) -> (Arc<[(u64, u64)]>, bool) {
        self.drop_overlays_under(content_id, span);
        if let Some(added) = self.add_exact_dirty_span(content_id, span) {
            return (added.new_phys, true);
        }
        // The end of a landing frees the page from its producer, which must not undo this report.
        self.in_flight
            .wait_for_other_threads(&[(frame, REPORT_PAGE_BYTES)], false);
        let added = self.insert_dirty_spans(
            page,
            content_id,
            write_seq,
            &[(0, REPORT_PAGE_BYTES)],
            &[span],
            &[(0, frame, REPORT_PAGE_BYTES)],
        );
        (added.new_phys, false)
    }

    /// Forgets what the CPU wrote under `span`, because the GPU writes there after it.
    fn drop_overlays_under(&self, content_id: u64, (start, end): (u64, u64)) {
        if !self.has_pending_overlays.load(Ordering::Acquire) {
            return;
        }
        let mut guard = self.records.lock().unwrap_or_else(PoisonError::into_inner);
        let Some(rec) = guard.iter_mut().find(|r| r.content_id == content_id) else {
            return;
        };
        cut_overlays(&mut rec.pending_overlays, (start, end));
    }

    /// Forgets what the CPU wrote at `written`, in memory, for the other buffers: `content_id` is
    /// written there after it. Memory has those bytes too.
    fn drop_overlays_of_others(
        &self,
        records: &mut [DirtySsboRecord],
        content_id: u64,
        written: &[(u64, u64)],
    ) {
        if !self.has_pending_overlays.load(Ordering::Acquire) {
            return;
        }
        for record in records.iter_mut().filter(|r| r.content_id != content_id) {
            for &(offset, address, len) in record.phys_segments.iter() {
                for &(start, written) in written {
                    let from = start.max(address);
                    let to = (start.saturating_add(written)).min(address.saturating_add(len));
                    if from < to {
                        let place = |at: u64| offset.saturating_add(at.saturating_sub(address));
                        cut_overlays(&mut record.pending_overlays, (place(from), place(to)));
                    }
                }
            }
        }
    }

    /// Snapshots exact byte-granular GPU-dirty VA intervals `(start, end)` for read-only caches
    /// (e.g. `CbufReadCache`), avoiding sub-page false sharing with unrelated CPU-written data.
    pub(super) fn snapshot_exact_va_spans(&self, out: &mut Vec<(u64, u64)>) -> u64 {
        let guard = self.records.lock().unwrap_or_else(PoisonError::into_inner);
        out.clear();
        for r in guard.iter() {
            for &(s, e) in &r.exact_dirty_spans {
                if e > s {
                    out.push((
                        r.entry_base.saturating_add(s),
                        r.entry_base.saturating_add(e),
                    ));
                }
            }
        }
        let cur_gen = self.mutation_gen.load(Ordering::Acquire);
        drop(guard);
        if out.len() > 1 {
            out.sort_unstable();
            let mut w = 0usize;
            for r in 1..out.len() {
                if let (Some(&(s, e)), Some(&(_, cur_end))) = (out.get(r), out.get(w)) {
                    if s <= cur_end {
                        if let Some(slot) = out.get_mut(w) {
                            slot.1 = cur_end.max(e);
                        }
                    } else {
                        w = w.saturating_add(1);
                        if let Some(slot) = out.get_mut(w) {
                            *slot = (s, e);
                        }
                    }
                }
            }
            out.truncate(w.saturating_add(1));
        }
        cur_gen
    }

    pub(super) fn overlaps_va(&self, va: u64, len: u64) -> bool {
        if len == 0 || self.count.load(Ordering::Acquire) == 0 {
            return false;
        }
        let end = va.saturating_add(len);
        let lo = self.va_bbox_min.load(Ordering::Acquire);
        let hi = self.va_bbox_max.load(Ordering::Acquire);
        if lo >= hi || end <= lo || va >= hi || !self.va_bitmap.may_overlap_range(va, len) {
            return false;
        }
        let guard = self.records.lock().unwrap_or_else(PoisonError::into_inner);
        guard.iter().any(|r| {
            r.dirty_spans.iter().any(|&(s, e)| {
                let r_start = r.entry_base.saturating_add(s);
                let r_end = r.entry_base.saturating_add(e);
                va < r_end && r_start < end
            })
        })
    }

    pub(super) fn sole_overlapping_record(&self, va: u64, len: u64) -> Option<(u64, u64, bool)> {
        if len == 0 || self.count.load(Ordering::Acquire) == 0 {
            return None;
        }
        let end = va.saturating_add(len);
        let lo = self.va_bbox_min.load(Ordering::Acquire);
        let hi = self.va_bbox_max.load(Ordering::Acquire);
        if lo >= hi || end <= lo || va >= hi || !self.va_bitmap.may_overlap_range(va, len) {
            return None;
        }
        let guard = self.records.lock().unwrap_or_else(PoisonError::into_inner);
        let mut found: Option<(u64, u64, bool)> = None;
        for r in guard.iter() {
            let mut overlaps = false;
            let mut fully_covered = false;
            for &(s, e) in &r.dirty_spans {
                let r_start = r.entry_base.saturating_add(s);
                let r_end = r.entry_base.saturating_add(e);
                if va < r_end && r_start < end {
                    overlaps = true;
                    if va >= r_start && end <= r_end {
                        fully_covered = true;
                    }
                }
            }
            if overlaps {
                if found.is_some() {
                    return None;
                }
                found = Some((r.entry_base, r.content_id, fully_covered));
            }
        }
        found
    }

    /// Whether the GPU wrote bytes on these pages that are not in guest RAM yet, including those
    /// that another thread is landing right now.
    pub(super) fn overlaps_phys(&self, phys_ranges: &[(u64, u64)]) -> bool {
        // Records first: a landing is registered before its record leaves the index.
        self.overlaps_record_pages(phys_ranges)
            || self.in_flight.overlaps_other_thread(phys_ranges, false)
    }

    pub(super) fn overlaps_record_pages(&self, phys_ranges: &[(u64, u64)]) -> bool {
        if phys_ranges.is_empty() || self.count.load(Ordering::Acquire) == 0 {
            return false;
        }
        let lo = self.phys_bbox_min.load(Ordering::Acquire);
        let hi = self.phys_bbox_max.load(Ordering::Acquire);
        if lo >= hi
            || !phys_ranges
                .iter()
                .any(|&(s, l)| l > 0 && s < hi && s.saturating_add(l) > lo)
            || !phys_ranges
                .iter()
                .any(|&(s, l)| self.phys_bitmap.may_overlap_range(s, l))
        {
            return false;
        }
        let guard = self.records.lock().unwrap_or_else(PoisonError::into_inner);
        guard.iter().any(|r| {
            phys_ranges
                .iter()
                .filter(|&&(_, len)| len > 0)
                .any(|&(start, len)| {
                    let end = start.saturating_add(len);
                    let idx = r
                        .phys_ranges
                        .partition_point(|&(rs, rl)| rs.saturating_add(rl) <= start);
                    r.phys_ranges.get(idx).is_some_and(|&(rs, _)| rs < end)
                })
        })
    }

    /// Returns `true` if `phys_ranges` overlaps the exact compute-written byte spans of any
    /// GPU-dirty SSBO (avoiding sub-page false sharing on read-only bus accesses), including
    /// those that another thread is landing right now.
    pub(super) fn overlaps_exact_phys(&self, phys_ranges: &[(u64, u64)]) -> bool {
        self.overlaps_record_bytes(phys_ranges)
            || self.in_flight.overlaps_other_thread(phys_ranges, true)
    }

    fn overlaps_record_bytes(&self, phys_ranges: &[(u64, u64)]) -> bool {
        if phys_ranges.is_empty() || self.count.load(Ordering::Acquire) == 0 {
            return false;
        }
        let lo = self.phys_bbox_min.load(Ordering::Acquire);
        let hi = self.phys_bbox_max.load(Ordering::Acquire);
        if lo >= hi
            || !phys_ranges
                .iter()
                .any(|&(s, l)| l > 0 && s < hi && s.saturating_add(l) > lo)
            || !phys_ranges
                .iter()
                .any(|&(s, l)| self.phys_bitmap.may_overlap_range(s, l))
        {
            return false;
        }
        let guard = self.records.lock().unwrap_or_else(PoisonError::into_inner);
        guard.iter().any(|r| {
            phys_ranges
                .iter()
                .filter(|&&(_, len)| len > 0)
                .any(|&(start, len)| {
                    let end = start.saturating_add(len);
                    let idx = r
                        .exact_phys_ranges
                        .partition_point(|&(rs, rl)| rs.saturating_add(rl) <= start);
                    r.exact_phys_ranges
                        .get(idx)
                        .is_some_and(|&(rs, _)| rs < end)
                })
        })
    }

    /// Returns `true` iff every non-empty range in `phys_ranges` is fully covered by active
    /// page-aligned dirty SSBO records (proving the `Producer` page is owned by `DirtySsboIndex`),
    /// none of those records is mid-early-land (`block_overlays == true`), and NO dirty SSBO
    /// record's exact compute-written byte spans overlap `phys_ranges`.
    pub(super) fn can_bypass_exact_read(&self, phys_ranges: &[(u64, u64)]) -> bool {
        if phys_ranges.is_empty() || self.count.load(Ordering::Acquire) == 0 {
            return false;
        }
        let guard = self.records.lock().unwrap_or_else(PoisonError::into_inner);
        if self.in_flight.overlaps_other_thread(phys_ranges, false) {
            return false;
        }
        for &(start, len) in phys_ranges {
            if len == 0 {
                continue;
            }
            let end = start.saturating_add(len);
            let mut covered_by_ssbo = false;
            for r in guard.iter() {
                // Reject immediately if any record's exact GPU-written bytes overlap this read.
                let ex_idx = r
                    .exact_phys_ranges
                    .partition_point(|&(rs, rl)| rs.saturating_add(rl) <= start);
                if r.exact_phys_ranges
                    .get(ex_idx)
                    .is_some_and(|&(rs, _)| rs < end)
                {
                    return false;
                }
                // Check whether this record owns the page-aligned backing covering `[start, end)`.
                let pg_idx = r
                    .phys_ranges
                    .partition_point(|&(rs, rl)| rs.saturating_add(rl) <= start);
                if let Some(&(rs, rl)) = r.phys_ranges.get(pg_idx)
                    && rs < end
                {
                    if r.block_overlays {
                        return false;
                    }
                    if start >= rs && end <= rs.saturating_add(rl) {
                        covered_by_ssbo = true;
                    }
                }
            }
            if !covered_by_ssbo {
                return false;
            }
        }
        true
    }

    /// Whether the buffer `content_id` holds bytes of this range that memory does not have yet.
    pub(super) fn owns_va(&self, content_id: u64, va: u64, len: u64) -> bool {
        if !self.overlaps_va(va, len) {
            return false;
        }
        let end = va.saturating_add(len);
        let guard = self.records.lock().unwrap_or_else(PoisonError::into_inner);
        guard
            .iter()
            .filter(|r| r.content_id == content_id)
            .any(|r| {
                r.dirty_spans.iter().any(|&(s, e)| {
                    va < r.entry_base.saturating_add(e) && r.entry_base.saturating_add(s) < end
                })
            })
    }

    /// Keeps the pages whose newest bytes are not in the buffer `content_id`.
    pub(super) fn retain_pages_not_owned_by(&self, content_id: u64, pages: &mut Vec<PageIndex>) {
        if pages.is_empty() || self.count.load(Ordering::Acquire) == 0 {
            return;
        }
        let lo = self.phys_bbox_min.load(Ordering::Acquire);
        let hi = self.phys_bbox_max.load(Ordering::Acquire);
        if lo >= hi
            || !pages.iter().any(|&pg| {
                let s = pg.get().wrapping_shl(12);
                s < hi && s.saturating_add(0x1000) > lo
            })
        {
            return;
        }
        let guard = self.records.lock().unwrap_or_else(PoisonError::into_inner);
        pages.retain(|&pg| {
            let s = pg.get().wrapping_shl(12);
            let e = s.saturating_add(0x1000);
            if s >= hi || e <= lo {
                return true;
            }
            !guard.iter().any(|r| {
                if r.content_id != content_id {
                    return false;
                }
                let idx = r
                    .phys_ranges
                    .partition_point(|&(rs, rl)| rs.saturating_add(rl) <= s);
                r.phys_ranges.get(idx).is_some_and(|&(rs, _)| rs < e)
            })
        });
    }

    /// Takes the records on these pages. Returns nothing when another thread was already landing
    /// them, and only after that landing reached guest RAM.
    pub(super) fn take_overlapping_phys(&self, phys_ranges: &[(u64, u64)]) -> TakenSsbos {
        self.take_overlapping_phys_inner(phys_ranges, false)
    }

    /// Like [`Self::take_overlapping_phys`], for the exact bytes the GPU wrote.
    pub(super) fn take_overlapping_exact_phys(&self, phys_ranges: &[(u64, u64)]) -> TakenSsbos {
        self.take_overlapping_phys_inner(phys_ranges, true)
    }

    fn take_overlapping_phys_inner(&self, phys_ranges: &[(u64, u64)], exact: bool) -> TakenSsbos {
        let nothing = TakenSsbos {
            records: Vec::new(),
            in_flight: None,
        };
        if phys_ranges.is_empty() || self.count() == 0 {
            return nothing;
        }
        let mut guard = loop {
            let guard = self.records.lock().unwrap_or_else(PoisonError::into_inner);
            if !self.in_flight.overlaps_other_thread(phys_ranges, exact) {
                break guard;
            }
            drop(guard);
            self.in_flight.wait_for_other_threads(phys_ranges, exact);
        };
        let mut matched = Vec::new();
        let mut i = 0;
        while let Some(record) = guard.get(i) {
            let candidate = if exact {
                &record.exact_phys_ranges
            } else {
                &record.phys_ranges
            };
            if ranges_overlap(candidate, phys_ranges) {
                matched.push(guard.swap_remove(i));
            } else {
                i = i.saturating_add(1);
            }
        }
        if matched.is_empty() {
            return nothing;
        }
        let in_flight = Some(self.begin_land(&matched));
        self.recompute_bboxes(&guard);
        self.count.store(guard.len() as u64, Ordering::Release);
        let any_left = guard.iter().any(|r| !r.pending_overlays.is_empty());
        self.has_pending_overlays.store(any_left, Ordering::Release);
        let any_early = guard.iter().any(|r| r.block_overlays);
        self.early_landing_active
            .store(any_early, Ordering::Release);
        TakenSsbos {
            records: matched,
            in_flight,
        }
    }

    fn begin_land(&self, records: &[DirtySsboRecord]) -> InFlightLand {
        self.in_flight.begin(
            records
                .iter()
                .map(|r| (Arc::clone(&r.phys_ranges), Arc::clone(&r.exact_phys_ranges)))
                .collect(),
        )
    }

    pub(super) fn take_all(&self) -> TakenSsbos {
        if self.count.load(Ordering::Acquire) == 0 {
            return TakenSsbos {
                records: Vec::new(),
                in_flight: None,
            };
        }
        let mut guard = self.records.lock().unwrap_or_else(PoisonError::into_inner);
        let taken = std::mem::take(&mut *guard);
        let in_flight = (!taken.is_empty()).then(|| self.begin_land(&taken));
        if !taken.is_empty() {
            self.mutation_gen.fetch_add(1, Ordering::Release);
        }
        self.phys_bbox_min.store(u64::MAX, Ordering::Release);
        self.phys_bbox_max.store(0, Ordering::Release);
        self.va_bbox_min.store(u64::MAX, Ordering::Release);
        self.va_bbox_max.store(0, Ordering::Release);
        self.count.store(0, Ordering::Release);
        self.phys_bitmap.clear_all();
        self.va_bitmap.clear_all();
        self.has_pending_overlays.store(false, Ordering::Release);
        self.early_landing_active.store(false, Ordering::Release);
        TakenSsbos {
            records: taken,
            in_flight,
        }
    }

    /// Restores dirty SSBO records taken by `take_overlapping_phys` or `take_all` when the
    /// synchronous worker readback fails before completing, preventing silent loss of GPU writes.
    pub(super) fn restore_records(&self, records: Vec<DirtySsboRecord>) {
        if records.is_empty() {
            return;
        }
        let mut guard = self.records.lock().unwrap_or_else(PoisonError::into_inner);
        for rec in records {
            if let Some(existing) = guard.iter_mut().find(|r| r.content_id == rec.content_id) {
                merge_disjoint_dirty_spans(&mut existing.dirty_spans, &rec.dirty_spans);
                merge_disjoint_dirty_spans(&mut existing.exact_dirty_spans, &rec.exact_dirty_spans);
                let mut segs: Vec<(u64, u64, u64)> = Vec::with_capacity(
                    existing
                        .phys_segments
                        .len()
                        .saturating_add(rec.phys_segments.len()),
                );
                segs.extend_from_slice(&existing.phys_segments);
                segs.extend_from_slice(&rec.phys_segments);
                segs.sort_unstable_by_key(|&(va_off, _, _)| va_off);
                segs.dedup();
                let mut ranges: Vec<(u64, u64)> =
                    segs.iter().map(|&(_, pa, len)| (pa, len)).collect();
                normalize_phys_ranges(&mut ranges);
                existing.exact_phys_ranges =
                    clip_segments_to_spans(&segs, &existing.exact_dirty_spans);
                existing.phys_segments = Arc::from(segs);
                existing.phys_ranges = Arc::from(ranges);
                if !rec.pending_overlays.is_empty() {
                    let mut combined = rec.pending_overlays;
                    combined.append(&mut existing.pending_overlays);
                    existing.pending_overlays = combined;
                }
            } else {
                guard.push(rec);
            }
        }
        self.recompute_bboxes(&guard);
        self.count.store(guard.len() as u64, Ordering::Release);
        let any_overlays = guard.iter().any(|r| !r.pending_overlays.is_empty());
        self.has_pending_overlays
            .store(any_overlays, Ordering::Release);
        let any_early = guard.iter().any(|r| r.block_overlays);
        self.early_landing_active
            .store(any_early, Ordering::Release);
    }

    pub(super) fn push_host_sync(&self, entry_base: u64, content_id: u64) {
        let mut guard = self
            .pending_host_syncs
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        guard.push((entry_base, content_id));
        self.has_pending_syncs.store(true, Ordering::Release);
    }

    pub(super) fn take_host_syncs(&self) -> Vec<(u64, u64)> {
        if !self.has_pending_syncs.load(Ordering::Acquire) {
            return Vec::new();
        }
        let mut guard = self
            .pending_host_syncs
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        self.has_pending_syncs.store(false, Ordering::Release);
        std::mem::take(&mut *guard)
    }
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::{AtomicBool, Ordering};

    use super::{DirtySsboIndex, EarlyLandWriteSeqStatus};

    #[test]
    fn set_write_seq_if_early_landing_skips_host_sync_unless_early_land_active() {
        let idx = DirtySsboIndex::default();
        let _ = idx.insert_dirty_spans(
            0x10_0000,
            42,
            1,
            &[(0, 0x1000)],
            &[(0, 0x100)],
            &[(0, 0x50_0000, 0x1000)],
        );

        // Idle case: bumps write_seq without returning phys ranges.
        assert!(matches!(
            idx.set_write_seq_if_early_landing(42, 2),
            Some(EarlyLandWriteSeqStatus::Updated)
        ));
        // Stale early land (expected=1 vs current=2) is rejected in O(1).
        assert!(idx.begin_early_land(42, 1).is_none());

        // Matching early land sets `block_overlays = true`.
        assert!(idx.begin_early_land(42, 2).is_some());
        // Concurrent dispatch arriving mid-early-land MUST receive phys ranges to synchronize HostMemory.
        match idx.set_write_seq_if_early_landing(42, 3) {
            Some(EarlyLandWriteSeqStatus::EarlyLandingActive(ranges)) => {
                assert_eq!(&*ranges, &[(0x50_0000, 0x100)]);
            }
            _ => panic!("expected EarlyLandingActive while begin_early_land is in flight"),
        }
        // Finishing the stale early land (expected=2 != 3) retains the record and clears block_overlays.
        idx.finish_early_land(42, 2, true);
        assert!(matches!(
            idx.set_write_seq_if_early_landing(42, 4),
            Some(EarlyLandWriteSeqStatus::Updated)
        ));
    }

    fn dirty_page(idx: &DirtySsboIndex) {
        // The GPU wrote bytes [0, 0x100) of one page.
        let _ = idx.insert_dirty_spans(
            0x10_0000,
            42,
            1,
            &[(0, 0x1000)],
            &[(0, 0x100)],
            &[(0, 0x50_0000, 0x1000)],
        );
    }

    /// Runs `other` on a second thread while this thread is landing the page, and returns whether
    /// the bytes had been committed when `other` returned, plus its result.
    fn while_landing<T: Send>(
        idx: &DirtySsboIndex,
        other: impl FnOnce(&DirtySsboIndex) -> T + Send,
    ) -> (bool, T) {
        let taken = idx.take_overlapping_phys(&[(0x50_0000, 4)]);
        assert_eq!(taken.records.len(), 1);
        let committed = AtomicBool::new(false);
        std::thread::scope(|scope| {
            let waits_before = idx.land_waits();
            let second = scope.spawn(|| {
                let out = other(idx);
                (committed.load(Ordering::SeqCst), out)
            });
            while idx.land_waits() == waits_before && !second.is_finished() {
                std::thread::yield_now();
            }
            committed.store(true, Ordering::SeqCst);
            drop(taken);
            second.join().expect("second thread")
        })
    }

    #[test]
    fn second_reader_waits_until_the_landing_reaches_guest_ram() {
        // Ocarina (0400486024DEC000): two guest cores read one GPU-written page. The second found
        // no dirty record, was told "landed" at once and used up its retries before the first one
        // had written guest RAM, which stopped the game with a memory fault.
        for exact in [false, true] {
            let idx = DirtySsboIndex::default();
            dirty_page(&idx);
            let (committed, records) = while_landing(&idx, |idx| {
                let ranges = [(0x50_0000, 4)];
                let taken = if exact {
                    idx.take_overlapping_exact_phys(&ranges)
                } else {
                    idx.take_overlapping_phys(&ranges)
                };
                taken.records.len()
            });
            assert!(committed, "exact={exact}: returned before the commit");
            assert_eq!(records, 0);
            assert_eq!(idx.count(), 0);
        }
    }

    #[test]
    fn flushing_every_buffer_is_a_landing_too() {
        let idx = DirtySsboIndex::default();
        assert!(idx.take_all().in_flight.is_none());
        dirty_page(&idx);
        let taken = idx.take_all();
        assert_eq!(taken.records.len(), 1);
        let seen = std::thread::scope(|scope| {
            scope
                .spawn(|| idx.overlaps_phys(&[(0x50_0000, 4)]))
                .join()
                .expect("second thread")
        });
        assert!(seen);
        drop(taken);
        assert_eq!(idx.count(), 0);
    }

    #[test]
    fn bytes_being_landed_stay_dirty_for_other_threads_only() {
        let idx = DirtySsboIndex::default();
        dirty_page(&idx);
        let (_, seen) = while_landing(&idx, |idx| {
            (
                idx.count(),
                idx.overlaps_phys(&[(0x50_0800, 4)]),
                idx.overlaps_exact_phys(&[(0x50_0080, 4)]),
                idx.overlaps_exact_phys(&[(0x50_0800, 4)]),
                idx.overlaps_phys(&[(0x50_1000, 4)]),
                // Nothing to wait for on the neighbouring page.
                idx.take_overlapping_phys(&[(0x50_1000, 4)]).records.len(),
            )
        });
        assert_eq!(seen, (1, true, true, false, false, 0));

        // A second buffer on the same page does not let a read go to RAM behind the landing.
        dirty_page(&idx);
        let (_, bypass) = while_landing(&idx, |idx| {
            let _ = idx.insert_dirty_spans(
                0x20_0000,
                43,
                2,
                &[(0, 0x1000)],
                &[(0x800, 0x900)],
                &[(0, 0x50_0000, 0x1000)],
            );
            idx.can_bypass_exact_read(&[(0x50_0010, 4)])
        });
        assert!(!bypass);

        // The landing thread commits through the same memory paths, so it must not see itself.
        let taken = idx.take_overlapping_phys(&[(0x50_0000, 4)]);
        assert!(!idx.overlaps_phys(&[(0x50_0000, 4)]));
        assert!(
            idx.take_overlapping_phys(&[(0x50_0000, 4)])
                .records
                .is_empty()
        );
        drop(taken);
        assert_eq!(idx.count(), 0);
    }

    #[test]
    fn dirty_ssbo_bitmap_tracks_insert_remove_restore_and_take_all() {
        let idx = DirtySsboIndex::default();
        let _ = idx.insert_dirty_spans(
            0x100_0000,
            1,
            1,
            &[(0, 0x2000)],
            &[(0, 0x2000)],
            &[(0, 0x100_0000, 0x2000)],
        );
        let _ = idx.insert_dirty_spans(
            0x900_0000,
            2,
            2,
            &[(0, 0x2000)],
            &[(0, 0x2000)],
            &[(0, 0x900_0000, 0x2000)],
        );
        // Inside the global bbox [0x100_0000, 0x900_2000) but outside every 1 MiB dirty block.
        assert!(!idx.overlaps_phys(&[(0x500_0000, 0x1000)]));
        assert!(!idx.overlaps_va(0x500_0000, 0x1000));
        assert!(idx.overlaps_phys(&[(0x100_1000, 0x1000)]));
        assert!(idx.overlaps_phys(&[(0x900_0000, 0x1000)]));
        assert!(idx.overlaps_va(0x900_1000, 0x1000));

        // Remove record 1; its bitmap bit clears while record 2 remains set.
        let taken = idx.take_overlapping_phys(&[(0x100_0000, 0x1000)]);
        assert_eq!(taken.records.len(), 1);
        assert!(!idx.overlaps_phys(&[(0x100_0000, 0x1000)]));
        assert!(idx.overlaps_phys(&[(0x900_0000, 0x1000)]));

        // Restoring record 1 re-sets its bitmap bits.
        idx.restore_records(taken.records);
        assert!(idx.overlaps_phys(&[(0x100_0000, 0x1000)]));
        assert!(idx.overlaps_va(0x100_0000, 0x1000));

        // `take_all` clears both bitmaps.
        let all = idx.take_all();
        assert_eq!(all.records.len(), 2);
        assert!(!idx.overlaps_phys(&[(0x100_0000, 0x1000)]));
        assert!(!idx.overlaps_va(0x900_0000, 0x1000));
    }

    #[test]
    fn exact_subpage_spans_eliminate_false_sharing_and_track_subsequent_writes() {
        let idx = DirtySsboIndex::default();
        // Compute wrote only [0x000..0x2D0) inside a 4 KiB page whose physical backing is 0x50_0000.
        let first = idx.insert_dirty_spans(
            0x9065_27000,
            48,
            1,
            &[(0, 0x1000)],
            &[(0, 0x2D0)],
            &[(0, 0x50_0000, 0x1000)],
        );
        assert_eq!(first.held, (vec![(0, 0x1000)], vec![(0, 0x2D0)]));
        assert_eq!(&*first.new_phys, &[(0x50_0000, 0x2D0)]);

        // Page-level queries (CPU fault / write_gpu) still match the entire 4 KiB page.
        assert!(idx.overlaps_phys(&[(0x50_0E30, 4)]));
        // Exact read-only queries match written bytes [0..0x2D0) and skip sibling [0xE30..0xE34).
        assert!(idx.overlaps_exact_phys(&[(0x50_0100, 4)]));
        assert!(!idx.overlaps_exact_phys(&[(0x50_02D0, 4)]));
        assert!(!idx.overlaps_exact_phys(&[(0x50_0E30, 4)]));
        assert!(
            idx.take_overlapping_exact_phys(&[(0x50_0E30, 4)])
                .records
                .is_empty()
        );

        let mut va_spans = Vec::new();
        let _ = idx.snapshot_exact_va_spans(&mut va_spans);
        assert_eq!(va_spans, vec![(0x9065_27000, 0x9065_272D0)]);

        // A second compute dispatch writes a disjoint sub-page range [0xE00..0xF00) on the same
        // already-dirty page; `add_exact_dirty_span` must expose it to exact queries immediately.
        let second = idx.add_exact_dirty_span(48, (0xE00, 0xF00)).unwrap();
        assert!(second.index_gen > first.index_gen);
        assert_eq!(second.held.1, vec![(0, 0x2D0), (0xE00, 0xF00)]);
        assert_eq!(&*second.new_phys, &[(0x50_0E00, 0x100)]);
        let known = idx.add_exact_dirty_span(48, (0xE10, 0xF00)).unwrap();
        assert_eq!(known.index_gen, second.index_gen);
        assert!(known.new_phys.is_empty());
        assert!(idx.overlaps_exact_phys(&[(0x50_0E30, 4)]));
        assert!(!idx.overlaps_exact_phys(&[(0x50_0F30, 4)]));

        let _ = idx.snapshot_exact_va_spans(&mut va_spans);
        assert_eq!(
            va_spans,
            vec![(0x9065_27000, 0x9065_272D0), (0x9065_27E00, 0x9065_27F00)]
        );

        // Bytes that go on into the next page are new only from where the held ones end.
        let next = idx.insert_dirty_spans(
            0x9065_27000,
            48,
            1,
            &[(0x1000, 0x2000)],
            &[(0xE80, 0x1080)],
            &[(0x1000, 0x70_0000, 0x1000)],
        );
        assert_eq!(&*next.new_phys, &[(0x50_0F00, 0x100), (0x70_0000, 0x80)]);
        assert_eq!(next.held.1, vec![(0, 0x2D0), (0xE00, 0x1080)]);

        let taken = idx.take_overlapping_exact_phys(&[(0x50_0E30, 4)]);
        assert_eq!(taken.records.len(), 1);
        assert!(!idx.overlaps_exact_phys(&[(0x50_0E30, 4)]));

        // Restoring the record preserves exact sub-page ranges without widening to the full page.
        idx.restore_records(taken.records);
        assert!(idx.overlaps_exact_phys(&[(0x50_0E30, 4)]));
        assert!(!idx.overlaps_exact_phys(&[(0x50_0D30, 4)]));

        // `can_bypass_exact_read` allows clean sibling reads on the SSBO-owned page, rejects
        // reads overlapping exact written bytes, rejects unowned pages, and rejects mid-early-land.
        assert!(idx.can_bypass_exact_read(&[(0x50_0D30, 4)]));
        assert!(!idx.can_bypass_exact_read(&[(0x50_0E30, 4)]));
        assert!(!idx.can_bypass_exact_read(&[(0x50_0100, 4)]));
        assert!(!idx.can_bypass_exact_read(&[(0x60_0000, 4)]));
        assert!(idx.begin_early_land(48, 1).is_some());
        assert!(idx.early_landing_active());
        assert!(!idx.can_bypass_exact_read(&[(0x50_0D30, 4)]));
        idx.finish_early_land(48, 1, false);
        assert!(!idx.early_landing_active());
        assert!(idx.can_bypass_exact_read(&[(0x50_0D30, 4)]));
    }

    #[test]
    fn a_later_write_of_the_gpu_takes_the_place_of_what_the_cpu_wrote() {
        const FRAME: u64 = 0x50_0000;
        let whole = (0, 0x1000);
        for case in ["first write", "page of a known buffer", "known page"] {
            let index = DirtySsboIndex::default();
            let insert = |id: u64, bytes, frame| {
                let segment = (0, frame, 0x1000);
                index.insert_dirty_spans(id << 32, id, 1, &[whole], &[bytes], &[segment]);
            };
            insert(1, (0, 0x100), FRAME);
            if case == "page of a known buffer" {
                insert(2, (0, 4), 0x70_0000);
            }
            // At first only one buffer is on the page.
            assert!(index.try_record_overlays(&[(FRAME + 0x7F0, &[0x11; 0x20])]));
            if case == "known page" {
                insert(2, (0x400, 0x410), FRAME);
                index.add_exact_dirty_span(2, (0x800, 0x808)).unwrap();
            } else {
                let segment = (0x2000, FRAME, 0x1000);
                let bytes = (0x2800, 0x2808);
                let pages = (0x2000, 0x3000);
                index.insert_dirty_spans(2 << 32, 2, 1, &[pages], &[bytes], &[segment]);
            }
            let left = vec![(0x808, vec![0x11; 8]), (0x7F0, vec![0x11; 0x10])];
            assert_eq!(index.take_overlays_for(1), left, "{case}");
        }
    }

    #[test]
    fn read_history_lease_probes_expires_unused_and_extends_active() {
        let idx = DirtySsboIndex::default();
        idx.on_submit_boundary(10);
        idx.record_read_history(0x1000_0000);
        idx.record_read_history(0x2000_0000);
        let mut active = crate::resident_surfaces::FxHashSet::default();
        let g1 = idx.snapshot_active_read_history(&mut active);
        assert!(active.contains(&0x1000_0000));
        assert!(active.contains(&0x2000_0000));
        assert!(idx.is_in_read_history(0x1000_0000));

        // Before 64 submits elapse (`10 + 64 = 74`), both leases stay active with unchanged gen.
        idx.on_submit_boundary(73);
        assert_eq!(idx.read_history_gen(), g1);
        assert!(idx.is_in_read_history(0x1000_0000));
        assert!(idx.is_in_read_history(0x2000_0000));

        // At submit 74, probe window opens: both pause eager early-landing.
        idx.on_submit_boundary(74);
        let g2 = idx.snapshot_active_read_history(&mut active);
        assert!(g2 > g1);
        assert!(active.is_empty());

        // Base 0x1000_0000 is confirmed read during probe -> immediately reactivated with 128-submit lease!
        idx.on_submit_boundary(76);
        idx.record_read_history(0x1000_0000);
        let g3 = idx.snapshot_active_read_history(&mut active);
        assert!(g3 > g2);
        assert!(active.contains(&0x1000_0000));
        assert!(!active.contains(&0x2000_0000));

        // After 16 un-read probe submits (`74 + 16 = 90`), 0x2000_0000 expires while 0x1000_0000 stays active until `76 + 128 = 204`.
        idx.on_submit_boundary(90);
        assert!(idx.is_in_read_history(0x1000_0000));
        assert!(!idx.is_in_read_history(0x2000_0000));
        idx.on_submit_boundary(203);
        assert!(idx.is_in_read_history(0x1000_0000));
        idx.on_submit_boundary(204);
        assert!(!idx.is_in_read_history(0x1000_0000));
    }
}
