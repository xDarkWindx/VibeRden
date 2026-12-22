//! Storage buffers the GPU wrote and the guest has not received yet.

use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, PoisonError};

use viberden_types::PageIndex;

use crate::maxwell_3d::SsboReadback;
use crate::resident_surfaces::{FxHashSet, PhysBlockBitmap, normalize_phys_ranges, ranges_overlap};

/// Cache entry and physical segments an SSBO is landed into.
type EarlyLandTarget = (u64, Arc<[(u64, u64, u64)]>);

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
    pub(super) content_id: u64,
    /// Exact Puller `WorkSeq` of the latest GPU write covering this SSBO (used to guard async
    /// early landing against races with newer Puller dispatches).
    write_seq: u64,
    /// Temporarily blocks CPU write overlays while `VulkanWorker` commits an early landing.
    block_overlays: bool,
    /// Exact `(va_offset_in_entry, seg_paddr, seg_len)` segments covering ONLY `dirty_spans`.
    pub(super) phys_segments: Arc<[(u64, u64, u64)]>,
    /// Flat `(seg_paddr, seg_len)` projection of `phys_segments` for fast overlap checks.
    phys_ranges: Arc<[(u64, u64)]>,
    pub(super) pending_overlays: Vec<(u64, Vec<u8>)>,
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
    has_read_history: AtomicBool,
    overlay_hits: AtomicU64,
    pub(super) overlay_fallbacks: AtomicU64,
    records: Mutex<Vec<DirtySsboRecord>>,
    pending_host_syncs: Mutex<Vec<SsboReadback>>,
    read_history_bases: Mutex<FxHashSet<u64>>,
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
            has_read_history: AtomicBool::new(false),
            overlay_hits: AtomicU64::new(0),
            overlay_fallbacks: AtomicU64::new(0),
            records: Mutex::new(Vec::new()),
            pending_host_syncs: Mutex::new(Vec::new()),
            read_history_bases: Mutex::new(FxHashSet::default()),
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

    pub(super) fn count(&self) -> u64 {
        self.count.load(Ordering::Acquire)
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

    pub(super) fn record_read_history(&self, entry_base: u64) {
        let mut guard = self
            .read_history_bases
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        if guard.insert(entry_base) {
            self.has_read_history.store(true, Ordering::Release);
        }
    }

    pub(super) fn is_in_read_history(&self, entry_base: u64) -> bool {
        if !self.has_read_history.load(Ordering::Acquire) {
            return false;
        }
        let guard = self
            .read_history_bases
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        guard.contains(&entry_base)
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

    pub(super) fn clone_dirty_spans(&self, content_id: u64) -> Vec<(u64, u64)> {
        if self.count.load(Ordering::Acquire) == 0 {
            return Vec::new();
        }
        let guard = self.records.lock().unwrap_or_else(PoisonError::into_inner);
        guard
            .iter()
            .find(|r| r.content_id == content_id)
            .map_or_else(Vec::new, |r| r.dirty_spans.clone())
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
                &rec.phys_ranges,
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
        if rec.write_seq != expected_write_seq || !rec.pending_overlays.is_empty() {
            return None;
        }
        rec.block_overlays = true;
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
            }
        }
        if let Some(entry_base) = landed_base {
            self.push_host_sync(entry_base, Vec::new());
        }
    }

    pub(super) fn insert_dirty_spans(
        &self,
        entry_base: u64,
        content_id: u64,
        write_seq: u64,
        add_spans: &[(u64, u64)],
        add_segments: &[(u64, u64, u64)],
    ) -> (Vec<(u64, u64)>, u64) {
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
            merge_disjoint_dirty_spans(&mut rec.dirty_spans, add_spans);
            let mut segs: Vec<(u64, u64, u64)> =
                Vec::with_capacity(rec.phys_segments.len().saturating_add(add_segments.len()));
            segs.extend_from_slice(&rec.phys_segments);
            segs.extend_from_slice(add_segments);
            segs.sort_unstable_by_key(|&(va_off, _, _)| va_off);
            let mut ranges: Vec<(u64, u64)> = segs.iter().map(|&(_, pa, len)| (pa, len)).collect();
            normalize_phys_ranges(&mut ranges);
            rec.phys_segments = Arc::from(segs);
            rec.phys_ranges = Arc::from(ranges);
            let spans_clone = rec.dirty_spans.clone();
            let next_gen = self
                .mutation_gen
                .fetch_add(1, Ordering::Release)
                .wrapping_add(1);
            return (spans_clone, next_gen);
        }
        let mut dirty_spans = Vec::with_capacity(add_spans.len());
        merge_disjoint_dirty_spans(&mut dirty_spans, add_spans);
        let mut segs: Vec<(u64, u64, u64)> = add_segments.to_vec();
        segs.sort_unstable_by_key(|&(va_off, _, _)| va_off);
        let mut ranges: Vec<(u64, u64)> = segs.iter().map(|&(_, pa, len)| (pa, len)).collect();
        normalize_phys_ranges(&mut ranges);
        let spans_clone = dirty_spans.clone();
        guard.push(DirtySsboRecord {
            entry_base,
            dirty_spans,
            content_id,
            write_seq,
            block_overlays: false,
            phys_segments: Arc::from(segs),
            phys_ranges: Arc::from(ranges),
            pending_overlays: Vec::new(),
        });
        self.count.store(guard.len() as u64, Ordering::Release);
        let next_gen = self
            .mutation_gen
            .fetch_add(1, Ordering::Release)
            .wrapping_add(1);
        (spans_clone, next_gen)
    }

    pub(super) fn snapshot_va_spans(&self, out: &mut Vec<(u64, u64)>) -> u64 {
        let guard = self.records.lock().unwrap_or_else(PoisonError::into_inner);
        out.clear();
        for r in guard.iter() {
            for &(s, e) in &r.dirty_spans {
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

    pub(super) fn overlaps_phys(&self, phys_ranges: &[(u64, u64)]) -> bool {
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

    pub(super) fn retain_non_overlapping_pages(&self, pages: &mut Vec<PageIndex>) {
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
                let idx = r
                    .phys_ranges
                    .partition_point(|&(rs, rl)| rs.saturating_add(rl) <= s);
                r.phys_ranges.get(idx).is_some_and(|&(rs, _)| rs < e)
            })
        });
    }

    pub(super) fn take_overlapping_phys(&self, phys_ranges: &[(u64, u64)]) -> Vec<DirtySsboRecord> {
        if phys_ranges.is_empty() || self.count.load(Ordering::Acquire) == 0 {
            return Vec::new();
        }
        let mut guard = self.records.lock().unwrap_or_else(PoisonError::into_inner);
        let mut matched = Vec::new();
        let mut i = 0;
        while let Some(record) = guard.get(i) {
            if ranges_overlap(&record.phys_ranges, phys_ranges) {
                matched.push(guard.swap_remove(i));
            } else {
                i = i.saturating_add(1);
            }
        }
        if !matched.is_empty() {
            self.recompute_bboxes(&guard);
        }
        self.count.store(guard.len() as u64, Ordering::Release);
        let any_left = guard.iter().any(|r| !r.pending_overlays.is_empty());
        self.has_pending_overlays.store(any_left, Ordering::Release);
        matched
    }

    pub(super) fn take_all(&self) -> Vec<DirtySsboRecord> {
        if self.count.load(Ordering::Acquire) == 0 {
            return Vec::new();
        }
        let mut guard = self.records.lock().unwrap_or_else(PoisonError::into_inner);
        let taken = std::mem::take(&mut *guard);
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
        taken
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
    }

    pub(super) fn push_host_sync(&self, entry_base: u64, spans: Vec<(usize, Vec<u8>)>) {
        let mut guard = self
            .pending_host_syncs
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        guard.push((entry_base, spans));
        self.has_pending_syncs.store(true, Ordering::Release);
    }

    pub(super) fn take_host_syncs(&self) -> Vec<SsboReadback> {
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
    use super::{DirtySsboIndex, EarlyLandWriteSeqStatus};

    #[test]
    fn set_write_seq_if_early_landing_skips_host_sync_unless_early_land_active() {
        let idx = DirtySsboIndex::default();
        let _ = idx.insert_dirty_spans(0x10_0000, 42, 1, &[(0, 0x1000)], &[(0, 0x50_0000, 0x1000)]);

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
                assert_eq!(&*ranges, &[(0x50_0000, 0x1000)]);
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

    #[test]
    fn dirty_ssbo_bitmap_tracks_insert_remove_restore_and_take_all() {
        let idx = DirtySsboIndex::default();
        let _ = idx.insert_dirty_spans(
            0x100_0000,
            1,
            1,
            &[(0, 0x2000)],
            &[(0, 0x100_0000, 0x2000)],
        );
        let _ = idx.insert_dirty_spans(
            0x900_0000,
            2,
            2,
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
        assert_eq!(taken.len(), 1);
        assert!(!idx.overlaps_phys(&[(0x100_0000, 0x1000)]));
        assert!(idx.overlaps_phys(&[(0x900_0000, 0x1000)]));

        // Restoring record 1 re-sets its bitmap bits.
        idx.restore_records(taken);
        assert!(idx.overlaps_phys(&[(0x100_0000, 0x1000)]));
        assert!(idx.overlaps_va(0x100_0000, 0x1000));

        // `take_all` clears both bitmaps.
        let all = idx.take_all();
        assert_eq!(all.len(), 2);
        assert!(!idx.overlaps_phys(&[(0x100_0000, 0x1000)]));
        assert!(!idx.overlaps_va(0x900_0000, 0x1000));
    }
}
