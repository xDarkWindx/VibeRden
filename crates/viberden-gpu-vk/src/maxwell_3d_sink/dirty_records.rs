//! What each buffer holds that guest memory does not have yet, found by buffer and by memory.
//!
//! A game may leave thousands of written buffers on the card, and every draw asks about the memory
//! that it reads. What a question costs must not depend on how many there are.

use std::cell::OnceCell;
use std::collections::VecDeque;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use viberden_types::{ContentEpoch, PageIndex};

use super::dirty_ssbo::{DirtySsboSpanList, DirtySsboSpanPair, clip_segments_to_spans};
use super::left_out::LeftOutPages;
use crate::by_address::ByAddress;
use crate::resident_surfaces::{FxHashMap, normalize_phys_ranges};
use crate::spans;

/// Effect of updating [`DirtySsboRecord::written_meta`] on lock-free `entry_va` bounds.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum MetaBoundsChange {
    Unchanged,
    Widened(u64),
    Shrunk,
}

/// Read-only metadata published by `DataStage` on [`DirtySsboRecord`] so `ImageStage`
/// (`WrittenBuffers`) can validate 1D buffer texture bindings without touching `SsboContentCache`.
#[derive(Debug, Clone, Default)]
pub(super) struct WrittenBufferMeta {
    pub(super) meta_rev: u64,
    pub(super) entry_len: u64,
    pub(super) gmmu_gen: u64,
    pub(super) host_epoch: Option<u64>,
    pub(super) cap_hit: bool,
    pub(super) armed_invalidation_epoch: Option<u64>,
    pub(super) has_hot_pages: bool,
    pub(super) page_stamps: Arc<[(PageIndex, ContentEpoch)]>,
    pub(super) left_out: LeftOutPages,
}

impl WrittenBufferMeta {
    #[inline]
    pub(super) fn matches_header(&self, other: &Self) -> bool {
        self.meta_rev == other.meta_rev
            && self.entry_len == other.entry_len
            && self.gmmu_gen == other.gmmu_gen
            && self.host_epoch == other.host_epoch
            && self.cap_hit == other.cap_hit
            && self.armed_invalidation_epoch == other.armed_invalidation_epoch
            && self.has_hot_pages == other.has_hot_pages
    }
}

/// Offset in the window, physical address and length.
pub(super) type Segment = (u64, u64, u64);

/// Buffers come to memory in pieces of this size, counted by address, as programs may be free to
/// write megabytes of which somebody reads a few bytes.
pub(super) const PIECE_BYTES: u64 = 0x1_0000;
/// The largest step of a landing is this power of two of pieces.
const MAX_PIECES_LOG2: u32 = 16;

/// Flat arena storing pending CPU write overlays for one dirty SSBO record without per-write
/// heap allocations.
#[derive(Debug, Default, Clone)]
pub(super) struct OverlayRuns {
    data: Vec<u8>,
    /// `(rel_off, data_off, len)` in chronological write order.
    runs: Vec<(u64, u32, u32)>,
    /// Parallel `DataStage` command `op_seq` (`0` for guest CPU overlays).
    start_ops: Vec<u64>,
}

impl OverlayRuns {
    #[inline]
    pub(super) const fn is_empty(&self) -> bool {
        self.runs.is_empty()
    }

    #[inline]
    pub(super) const fn len(&self) -> usize {
        self.runs.len()
    }

    #[inline]
    pub(super) fn last_meta(&self) -> Option<(u64, usize)> {
        self.runs.last().map(|&(off, _, len)| (off, len as usize))
    }

    /// Clips all stored runs to `spans`.
    pub(super) fn on_spans(&self, spans: &[(u64, u64)]) -> Self {
        let mut kept = Self::default();
        for (offset, bytes, start_op) in self.iter_with_op() {
            let end = offset.saturating_add(bytes.len() as u64);
            let there = spans::within(&[(offset, end)], spans);
            for (start, end) in there {
                if let (Ok(from), Ok(to)) = (
                    usize::try_from(start.saturating_sub(offset)),
                    usize::try_from(end.saturating_sub(offset)),
                ) && let Some(slice) = bytes.get(from..to)
                {
                    let _ = kept.push_with_op(start, slice, start_op);
                }
            }
        }
        kept
    }

    #[inline]
    pub(super) fn overlaps(&self, start: u64, end: u64) -> bool {
        if start >= end || self.runs.is_empty() {
            return false;
        }
        self.runs.iter().any(|&(off, _, len)| {
            len > 0 && off < end && start < off.saturating_add(u64::from(len))
        })
    }

    #[inline]
    pub(super) fn iter(&self) -> impl Iterator<Item = (u64, &[u8])> + '_ {
        self.runs.iter().filter_map(|&(off, d_off, len)| {
            let start = d_off as usize;
            let end = start.saturating_add(len as usize);
            self.data.get(start..end).map(|bytes| (off, bytes))
        })
    }

    #[inline]
    pub(super) fn iter_with_op(&self) -> impl Iterator<Item = (u64, &[u8], u64)> + '_ {
        self.runs
            .iter()
            .enumerate()
            .filter_map(|(idx, &(off, d_off, len))| {
                let start = d_off as usize;
                let end = start.saturating_add(len as usize);
                let op = self.start_ops.get(idx).copied().unwrap_or(0);
                self.data.get(start..end).map(|bytes| (off, bytes, op))
            })
    }

    /// Coalesces a sequential tail append or exact-range overwrite within the last 4 runs
    /// (stopping at any newer overlapping run so write order is never reordered).
    /// Returns `true` if `bytes` was absorbed into an existing run.
    #[cfg(test)]
    pub(super) fn try_coalesce(
        &mut self,
        rel_off: u64,
        bytes: &[u8],
        max_coalesced: usize,
    ) -> bool {
        self.try_coalesce_with_op(rel_off, bytes, 0, max_coalesced)
    }

    pub(super) fn try_coalesce_with_op(
        &mut self,
        rel_off: u64,
        bytes: &[u8],
        start_op: u64,
        max_coalesced: usize,
    ) -> bool {
        let Ok(len_u32) = u32::try_from(bytes.len()) else {
            return false;
        };
        let end = rel_off.saturating_add(bytes.len() as u64);
        let run_count = self.runs.len();
        let data_len = self.data.len();
        for (rev_idx, &(prev_off, prev_data_off, prev_len)) in
            self.runs.iter().enumerate().rev().take(4)
        {
            let prev_len_usize = prev_len as usize;
            let prev_data_start = prev_data_off as usize;
            let prev_data_end = prev_data_start.saturating_add(prev_len_usize);
            let prev_end = prev_off.saturating_add(u64::from(prev_len));
            let prev_op = self.start_ops.get(rev_idx).copied().unwrap_or(0);
            if prev_op == start_op && prev_off == rel_off && prev_len == len_u32 {
                if let Some(dst) = self.data.get_mut(prev_data_start..prev_data_end) {
                    dst.copy_from_slice(bytes);
                    return true;
                }
                return false;
            }
            if prev_op == start_op
                && rev_idx == run_count.saturating_sub(1)
                && prev_end == rel_off
                && prev_data_end == data_len
                && prev_len_usize.saturating_add(bytes.len()) <= max_coalesced
                && prev_len.checked_add(len_u32).is_some()
            {
                self.data.extend_from_slice(bytes);
                if let Some(last) = self.runs.last_mut() {
                    last.2 = last.2.saturating_add(len_u32);
                }
                return true;
            }
            if prev_op == start_op
                && prev_end == rel_off
                && prev_len_usize <= 256
                && prev_len_usize.saturating_add(bytes.len()) <= max_coalesced
                && data_len
                    .saturating_add(prev_len_usize)
                    .saturating_add(bytes.len())
                    <= 4 * 1024 * 1024
                && let (Ok(new_data_off), Some(new_len)) =
                    (u32::try_from(data_len), prev_len.checked_add(len_u32))
            {
                self.data.extend_from_within(prev_data_start..prev_data_end);
                self.data.extend_from_slice(bytes);
                if let Some(slot) = self.runs.get_mut(rev_idx) {
                    *slot = (prev_off, new_data_off, new_len);
                }
                return true;
            }
            // Stop at any newer overlapping entry so coalescing never reorders writes past it.
            if prev_off < end && rel_off < prev_end {
                return false;
            }
        }
        false
    }

    /// Appends a new run without coalescing. Returns `false` if offsets/lengths exceed `u32`.
    #[cfg(test)]
    pub(super) fn push(&mut self, rel_off: u64, bytes: &[u8]) -> bool {
        self.push_with_op(rel_off, bytes, 0)
    }

    pub(super) fn push_with_op(&mut self, rel_off: u64, bytes: &[u8], start_op: u64) -> bool {
        let Ok(d_off) = u32::try_from(self.data.len()) else {
            return false;
        };
        let Ok(len) = u32::try_from(bytes.len()) else {
            return false;
        };
        self.data.extend_from_slice(bytes);
        self.runs.push((rel_off, d_off, len));
        self.start_ops.push(start_op);
        true
    }

    /// Removes `[start, end)` from all stored runs, preserving left/right remainders in order.
    pub(super) fn cut(&mut self, (start, end): (u64, u64)) {
        if self.runs.is_empty() || start >= end {
            return;
        }
        let mut kept = Self {
            data: Vec::with_capacity(self.data.len()),
            runs: Vec::with_capacity(self.runs.len()),
            start_ops: Vec::with_capacity(self.start_ops.len()),
        };
        for (off, bytes, start_op) in self.iter_with_op() {
            let overlay_end = off.saturating_add(bytes.len() as u64);
            if overlay_end <= start || off >= end {
                let _ = kept.push_with_op(off, bytes, start_op);
                continue;
            }
            if overlay_end > end {
                let from = usize::try_from(end.saturating_sub(off)).unwrap_or(usize::MAX);
                if let Some(tail) = bytes.get(from..) {
                    let _ = kept.push_with_op(end, tail, start_op);
                }
            }
            if off < start {
                let to = usize::try_from(start.saturating_sub(off)).unwrap_or(0);
                if let Some(head) = bytes.get(..to) {
                    let _ = kept.push_with_op(off, head, start_op);
                }
            }
        }
        *self = kept;
    }

    /// Appends all runs from `other` into `self` and clears `other`.
    pub(super) fn append(&mut self, other: &mut Self) {
        if other.runs.is_empty() {
            return;
        }
        let base = self.data.len();
        self.data.extend_from_slice(&other.data);
        self.runs.reserve(other.runs.len());
        self.start_ops.reserve(other.runs.len());
        for (idx, &(off, d_off, len)) in other.runs.iter().enumerate() {
            if let Ok(new_d_off) = u32::try_from(base.saturating_add(d_off as usize)) {
                self.runs.push((off, new_d_off, len));
                self.start_ops
                    .push(other.start_ops.get(idx).copied().unwrap_or(0));
            }
        }
        other.data.clear();
        other.runs.clear();
        other.start_ops.clear();
    }

    /// Converts all runs into owned `(rel_off, Vec<u8>)` pairs for worker patch delivery.
    pub(super) fn into_owned_pairs(self) -> Vec<(u64, Vec<u8>)> {
        self.runs
            .into_iter()
            .filter_map(|(off, d_off, len)| {
                let start = d_off as usize;
                let end = start.saturating_add(len as usize);
                self.data.get(start..end).map(|s| (off, s.to_vec()))
            })
            .collect()
    }
}

#[derive(Debug, Clone)]
pub(super) struct DirtySsboRecord {
    pub(super) entry_base: u64,
    /// Sorted, disjoint, non-adjacent page-aligned `[off_pg, end_pg)` spans within `entry_base`.
    dirty_spans: DirtySsboSpanList,
    /// Sorted, disjoint, exact byte `[raw_off, raw_end)` spans actually writable by compute
    /// shaders within `entry_base` (always a subset of `dirty_spans`). Used for read-only bus
    /// overlap checks so unrelated sub-page data (e.g. CPU-written cbufs in the same 4 KiB page)
    /// does not trigger false-sharing GPU readbacks.
    exact_dirty_spans: DirtySsboSpanList,
    pub(super) content_id: u64,
    /// Exact Puller `WorkSeq` of the latest GPU write covering this SSBO (used to guard async
    /// early landing against races with newer Puller dispatches). Stored atomically so `DataStage`
    /// can advance it lock-free when no early copy is active (paired with `record_gen` via Dekker).
    write_seq: Arc<AtomicU64>,
    /// Per-record generation bumped whenever this record begins early landing, is partially taken,
    /// is removed, or transitions from 0 to 1 CPU overlays; replaces global `non_report_inval_gen`
    /// wipes of `DataStage::local_dirty_ssbo_spans`.
    record_gen: Arc<AtomicU64>,
    /// Temporarily blocks CPU write overlays while `VulkanWorker` commits an early landing.
    block_overlays: bool,
    /// Exact segments covering ONLY `dirty_spans`.
    phys_segments: Arc<[Segment]>,
    /// Flat `(seg_paddr, seg_len)` projection of `phys_segments` for page-level overlap checks.
    phys_ranges: Arc<[(u64, u64)]>,
    /// Normalized physical `(paddr, len)` projection of `phys_segments` clipped to
    /// `exact_dirty_spans` for sub-page exact read overlap checks. Made when somebody asks, as a
    /// record may grow hundreds of times before that.
    exact_phys_ranges: OnceCell<Arc<[(u64, u64)]>>,
    pub(super) pending_overlays: OverlayRuns,
    /// CPU overlays already taken into `ResidentSsboUpdate::Patch`es that `VulkanWorker` has not
    /// yet acknowledged applying. Kept until delivery so neither early landings nor interleaving
    /// synchronous landings can overwrite CPU bytes in guest RAM.
    pub(super) in_flight_overlays: VecDeque<(u64, OverlayRuns)>,
    /// Landings that took a part of it since the last write.
    parts_taken: u32,
    /// Frame index when the GPU last registered a write on this record.
    written_frame: Arc<AtomicU64>,
    /// Number of CPU write overlays absorbed since the last GPU write on this record.
    pub(super) overlay_hit_count: u32,
    /// `true` while `HostMemory` tracks the full 4 KiB page for this `ZPass` report owner.
    pub(super) whole_page_registered: bool,
    /// `true` while every registered write overlapping this record had a proven bounded extent.
    pub(super) write_bounded: bool,
    /// Earliest command stream position (`op_seq`) that registered a GPU write on this record.
    pub(super) first_op_seq: u64,
    /// Latest command stream position (`op_seq`) that registered a GPU write on this record.
    /// Stored atomically so `DataStage` can advance it lock-free on the already-registered path.
    last_op_seq: Arc<AtomicU64>,
    /// Stream position (`op_seq`) at which `written_meta.page_stamps` was last published.
    pub(super) clean_stamps_op_seq: u64,
    /// Sorted disjoint `(start, end, first_written_op)` intervals recording the earliest `op_seq`
    /// that made each sub-span GPU-dirty, for read-only `WrittenBuffers` lookup at position `P`.
    dirty_span_ops: Vec<(u64, u64, u64)>,
    /// Read-only `SsboContentCache` metadata snapshot for `WrittenBuffers` lookup.
    pub(super) written_meta: Option<Arc<WrittenBufferMeta>>,
}

/// The parts of `segments` on `spans` of the window.
fn segments_on(segments: &[Segment], spans: &[(u64, u64)]) -> Vec<Segment> {
    segments
        .iter()
        .flat_map(|&(offset, address, len)| {
            let there = spans::within(&[(offset, offset.saturating_add(len))], spans);
            there.into_iter().map(move |(start, end)| {
                let address = address.saturating_add(start.saturating_sub(offset));
                (start, address, end.saturating_sub(start))
            })
        })
        .collect()
}

impl DirtySsboRecord {
    pub(super) fn new(
        (entry_base, content_id, write_seq): (u64, u64, u64),
        spans: &[(u64, u64)],
        exact_spans: &[(u64, u64)],
        segments: &[Segment],
    ) -> Self {
        let mut record = Self {
            entry_base,
            dirty_spans: Vec::new(),
            exact_dirty_spans: Vec::new(),
            content_id,
            write_seq: Arc::new(AtomicU64::new(write_seq)),
            record_gen: Arc::new(AtomicU64::new(1)),
            block_overlays: false,
            phys_segments: Arc::from([]),
            phys_ranges: super::worker::empty_phys_ranges(),
            exact_phys_ranges: OnceCell::new(),
            pending_overlays: OverlayRuns::default(),
            in_flight_overlays: VecDeque::new(),
            parts_taken: 0,
            written_frame: Arc::new(AtomicU64::new(0)),
            overlay_hit_count: 0,
            whole_page_registered: false,
            write_bounded: true,
            first_op_seq: 0,
            last_op_seq: Arc::new(AtomicU64::new(0)),
            clean_stamps_op_seq: 0,
            dirty_span_ops: Vec::new(),
            written_meta: None,
        };
        record.extend(spans, exact_spans, segments);
        record
    }

    #[inline]
    pub(super) fn write_seq(&self) -> u64 {
        self.write_seq.load(Ordering::Acquire)
    }

    #[inline]
    pub(super) fn write_seq_seqcst(&self) -> u64 {
        self.write_seq.load(Ordering::SeqCst)
    }

    #[inline]
    pub(super) fn write_seq_handle(&self) -> Arc<AtomicU64> {
        Arc::clone(&self.write_seq)
    }

    #[inline]
    pub(super) fn record_gen(&self) -> u64 {
        self.record_gen.load(Ordering::Acquire)
    }

    #[inline]
    pub(super) fn record_gen_handle(&self) -> Arc<AtomicU64> {
        Arc::clone(&self.record_gen)
    }

    #[inline]
    pub(super) fn bump_record_gen(&self) {
        self.record_gen.fetch_add(1, Ordering::SeqCst);
    }

    #[inline]
    pub(super) fn written_frame(&self) -> u64 {
        self.written_frame.load(Ordering::Relaxed)
    }

    #[inline]
    pub(super) fn written_frame_handle(&self) -> Arc<AtomicU64> {
        Arc::clone(&self.written_frame)
    }

    #[inline]
    pub(super) fn set_written_frame(&self, frame: u64) {
        if self.written_frame.load(Ordering::Relaxed) != frame {
            self.written_frame.store(frame, Ordering::Relaxed);
        }
    }

    #[inline]
    pub(super) fn last_op_seq(&self) -> u64 {
        self.last_op_seq.load(Ordering::Acquire)
    }

    #[inline]
    pub(super) fn last_op_seq_handle(&self) -> Arc<AtomicU64> {
        Arc::clone(&self.last_op_seq)
    }

    #[inline]
    pub(super) fn bump_last_op_seq(&self, op_seq: u64) {
        if op_seq > self.last_op_seq.load(Ordering::Relaxed) {
            self.last_op_seq.store(op_seq, Ordering::Release);
        }
    }

    fn dirty_span_ops_covers(&self, start: u64, end: u64) -> bool {
        if start >= end {
            return true;
        }
        let first = self.dirty_span_ops.partition_point(|&(_, e, _)| e <= start);
        let mut cur = start;
        for &(s, e, _) in self.dirty_span_ops.get(first..).unwrap_or_default() {
            if s > cur {
                return false;
            }
            cur = e.min(end);
            if cur >= end {
                return true;
            }
        }
        cur >= end
    }

    /// Inserts uncovered sub-ranges of `[s, e)` into sorted, disjoint `dirty_span_ops` with
    /// `op_seq`, coalescing adjacent intervals carrying the same `op_seq` in O(log N + K) without
    /// allocating an auxiliary `existing` vector or sorting the entire list.
    fn insert_dirty_span_op(&mut self, s: u64, e: u64, op_seq: u64) {
        if s >= e {
            return;
        }
        // Fast monotonic append path (most common for sequential GPU buffer writes).
        if self
            .dirty_span_ops
            .last()
            .is_none_or(|&(_, last_e, _)| s >= last_e)
        {
            if let Some(last) = self.dirty_span_ops.last_mut()
                && last.2 == op_seq
                && s <= last.1
            {
                last.1 = last.1.max(e);
            } else {
                self.dirty_span_ops.push((s, e, op_seq));
            }
            return;
        }
        let first = self.dirty_span_ops.partition_point(|&(_, oe, _)| oe <= s);
        let mut after = first;
        while let Some(&(os, _, _)) = self.dirty_span_ops.get(after) {
            if os >= e {
                break;
            }
            after = after.saturating_add(1);
        }
        // Check if `[s, e)` is already fully covered before building any replacement slice.
        let mut covered = s;
        for &(os, oe, _) in self.dirty_span_ops.get(first..after).unwrap_or_default() {
            if os > covered {
                break;
            }
            covered = oe.min(e);
            if covered >= e {
                return;
            }
        }
        // Include touching left/right neighbors that share `op_seq` so they coalesce in place.
        let splice_start = if first > 0
            && self
                .dirty_span_ops
                .get(first.saturating_sub(1))
                .is_some_and(|&(_, le, lop)| lop == op_seq && le == s)
        {
            first.saturating_sub(1)
        } else {
            first
        };
        let splice_end = if self
            .dirty_span_ops
            .get(after)
            .is_some_and(|&(rs, _, rop)| rop == op_seq && rs == e)
        {
            after.saturating_add(1)
        } else {
            after
        };
        let mut merged: Vec<(u64, u64, u64)> =
            Vec::with_capacity(splice_end.saturating_sub(splice_start).saturating_add(2));
        let push_merged = |out: &mut Vec<(u64, u64, u64)>, ns: u64, ne: u64, nop: u64| {
            if ns >= ne {
                return;
            }
            if let Some(last) = out.last_mut()
                && last.2 == nop
                && ns <= last.1
            {
                last.1 = last.1.max(ne);
            } else {
                out.push((ns, ne, nop));
            }
        };
        if splice_start < first
            && let Some(&(ls, le, lop)) = self.dirty_span_ops.get(splice_start)
        {
            push_merged(&mut merged, ls, le, lop);
        }
        let mut cur = s;
        for &(os, oe, oop) in self.dirty_span_ops.get(first..after).unwrap_or_default() {
            if cur < os {
                push_merged(&mut merged, cur, os.min(e), op_seq);
            }
            push_merged(&mut merged, os, oe, oop);
            cur = cur.max(oe);
        }
        if cur < e {
            push_merged(&mut merged, cur, e, op_seq);
        }
        if splice_end > after
            && let Some(&(rs, re, rop)) = self.dirty_span_ops.get(after)
        {
            push_merged(&mut merged, rs, re, rop);
        }
        let _ = self.dirty_span_ops.splice(splice_start..splice_end, merged);
    }

    /// Lightweight `op_seq` update for `ZPass` report pages (which are skipped by
    /// `lookup_written_buffer_window` and therefore never query `dirty_span_ops`).
    #[inline]
    pub(super) fn note_report_op(&mut self, op_seq: u64) {
        if self.first_op_seq == 0 || (op_seq != 0 && op_seq < self.first_op_seq) {
            self.first_op_seq = op_seq;
        }
        self.bump_last_op_seq(op_seq);
    }

    /// Stamps `(first_op_seq, last_op_seq)` and records `first_written_op` for any newly covered
    /// bytes in `exact_spans`, preserving earlier `first_written_op` values for existing bytes.
    /// Returns how `written_meta.entry_len` changed so the caller can maintain `entry_va` bounds
    /// without rebuilding on metadata-only refreshes.
    pub(super) fn note_write_op(
        &mut self,
        op_seq: u64,
        exact_spans: &[(u64, u64)],
        written_meta: Option<Arc<WrittenBufferMeta>>,
    ) -> MetaBoundsChange {
        if self.first_op_seq == 0 || (op_seq != 0 && op_seq < self.first_op_seq) {
            self.first_op_seq = op_seq;
        }
        self.bump_last_op_seq(op_seq);
        if let &[(s, e)] = exact_spans {
            if s < e && !self.dirty_span_ops_covers(s, e) {
                self.insert_dirty_span_op(s, e, op_seq);
            }
        } else {
            for &(s, e) in exact_spans {
                if s < e && !self.dirty_span_ops_covers(s, e) {
                    self.insert_dirty_span_op(s, e, op_seq);
                }
            }
        }
        written_meta.map_or(MetaBoundsChange::Unchanged, |meta| {
            self.update_written_meta(meta, op_seq)
        })
    }

    pub(super) fn update_written_meta(
        &mut self,
        meta: Arc<WrittenBufferMeta>,
        op_seq: u64,
    ) -> MetaBoundsChange {
        let unchanged = self
            .written_meta
            .as_ref()
            .is_some_and(|cur| Arc::ptr_eq(cur, &meta) || cur.matches_header(&meta));
        if unchanged {
            return MetaBoundsChange::Unchanged;
        }
        let old_len = self.written_meta.as_ref().map_or(0, |m| m.entry_len);
        let new_len = meta.entry_len;
        self.written_meta = Some(meta);
        self.clean_stamps_op_seq = op_seq;
        match new_len.cmp(&old_len) {
            std::cmp::Ordering::Equal => MetaBoundsChange::Unchanged,
            std::cmp::Ordering::Greater => MetaBoundsChange::Widened(new_len),
            std::cmp::Ordering::Less => MetaBoundsChange::Shrunk,
        }
    }

    /// Returns `true` when every byte of `[start, end)` is covered by GPU-written spans whose
    /// `first_written_op < op_seq`.
    pub(super) fn covers_dirty_before(&self, start: u64, end: u64, op_seq: u64) -> bool {
        if start >= end || self.dirty_span_ops.is_empty() {
            return false;
        }
        let mut covered = start;
        for &(s, e, first_op) in &self.dirty_span_ops {
            if first_op >= op_seq || e <= covered {
                continue;
            }
            if s > covered {
                return false;
            }
            covered = e.min(end);
            if covered >= end {
                return true;
            }
        }
        covered >= end
    }

    /// Returns exact byte spans written strictly before `op_seq` (`first_written_op < op_seq`).
    /// Falls back to `exact_dirty_spans` when `dirty_span_ops` is empty and `first_op_seq < op_seq`.
    pub(super) fn exact_spans_before(&self, op_seq: u64) -> Vec<(u64, u64)> {
        if self.first_op_seq >= op_seq {
            return Vec::new();
        }
        if self.dirty_span_ops.is_empty() {
            return self.exact_dirty_spans.clone();
        }
        let mut out = Vec::new();
        for &(s, e, op) in &self.dirty_span_ops {
            if op < op_seq && s < e {
                out.push((s, e));
            }
        }
        if out.len() > 1 {
            let mut merged = Vec::new();
            spans::merge(&mut merged, &out);
            merged
        } else {
            out
        }
    }

    /// Returns `Err(())` when any write visible at `cur_op` (`op < cur_op`) overlaps `phys_ranges`.
    /// Otherwise returns `Ok(min_future_op)` with the earliest `op >= cur_op` overlapping
    /// `phys_ranges` (`None` if no future span overlaps).
    pub(super) fn classify_phys_overlap_at_op(
        &self,
        phys_ranges: &[(u64, u64)],
        cur_op: u64,
    ) -> Result<Option<u64>, ()> {
        if self.whole_page_registered {
            return if self.first_op_seq < cur_op {
                Err(())
            } else {
                Ok(Some(self.first_op_seq))
            };
        }
        if self.exact_phys_overlaps_before(phys_ranges, cur_op) {
            return Err(());
        }
        let mut min_future: Option<u64> = None;
        if !self.dirty_span_ops.is_empty() {
            for &(s, e, op) in &self.dirty_span_ops {
                if op < cur_op || s >= e {
                    continue;
                }
                if min_future.is_some_and(|m| op >= m) {
                    continue;
                }
                let clipped = clip_segments_to_spans(&self.phys_segments, &[(s, e)]);
                let hits = phys_ranges.iter().any(|&(start, len)| {
                    let end = start.saturating_add(len);
                    clipped
                        .iter()
                        .any(|&(cs, cl)| start < cs.saturating_add(cl) && cs < end)
                });
                if hits {
                    min_future = Some(op);
                }
            }
        } else if self.exact_phys_overlaps(phys_ranges) {
            min_future = Some(self.first_op_seq);
        }
        Ok(min_future)
    }

    /// Returns `true` when any exact GPU-written byte span from `op < op_seq` overlaps `phys_ranges`.
    pub(super) fn exact_phys_overlaps_before(
        &self,
        phys_ranges: &[(u64, u64)],
        op_seq: u64,
    ) -> bool {
        if self.first_op_seq >= op_seq {
            return false;
        }
        if self.last_op_seq() < op_seq {
            return self.exact_phys_overlaps(phys_ranges);
        }
        let pre = self.exact_spans_before(op_seq);
        if pre.is_empty() {
            return false;
        }
        let clipped = clip_segments_to_spans(&self.phys_segments, &pre);
        phys_ranges.iter().any(|&(start, len)| {
            let end = start.saturating_add(len);
            clipped
                .iter()
                .any(|&(s, l)| start < s.saturating_add(l) && s < end)
        })
    }

    /// Returns `true` when any 4 KiB page containing a GPU write with `op < op_seq` overlaps
    /// `phys_ranges` (preserves page-level coherence while ignoring pages whose only writes are
    /// `>= op_seq` or already clamped/overwritten at `op_seq`).
    pub(super) fn page_phys_overlaps_before(
        &self,
        phys_ranges: &[(u64, u64)],
        op_seq: u64,
    ) -> bool {
        if self.first_op_seq >= op_seq {
            return false;
        }
        if self.last_op_seq() < op_seq || self.whole_page_registered {
            return true;
        }
        let pre = self.exact_spans_before(op_seq);
        if pre.is_empty() {
            return false;
        }
        let clipped = clip_segments_to_spans(&self.phys_segments, &pre);
        const PAGE_MASK: u64 = !0xFFF;
        phys_ranges.iter().any(|&(start, len)| {
            if len == 0 {
                return false;
            }
            let p_start = start & PAGE_MASK;
            let p_end = start
                .saturating_add(len)
                .saturating_add(0xFFF)
                & PAGE_MASK;
            clipped.iter().any(|&(s, l)| {
                if l == 0 {
                    return false;
                }
                let cs = s & PAGE_MASK;
                let ce = s.saturating_add(l).saturating_add(0xFFF) & PAGE_MASK;
                p_start < ce && cs < p_end
            })
        })
    }

    /// Advances `dirty_span_ops` entries inside `part` with `op < op_seq` up to `op_seq` and
    /// recomputes `first_op_seq`, so a second read during the same `ImageStage` command `op_seq`
    /// does not re-land already-landed pre-`op_seq` spans.
    pub(super) fn clamp_ops_before_on(&mut self, part: &[(u64, u64)], op_seq: u64) {
        if self.dirty_span_ops.is_empty() {
            if self.first_op_seq < op_seq {
                self.first_op_seq = op_seq;
            }
            return;
        }
        if part.is_empty() || self.first_op_seq >= op_seq {
            return;
        }
        let sorted_owned;
        let part_sorted: &[(u64, u64)] = if part.windows(2).all(|w| w[0].1 <= w[1].0) {
            part
        } else {
            let mut normalized = Vec::new();
            spans::merge(&mut normalized, part);
            sorted_owned = normalized;
            &sorted_owned
        };
        let mut next: Vec<(u64, u64, u64)> = Vec::with_capacity(self.dirty_span_ops.len());
        let mut min_op = u64::MAX;
        let mut push_coalesced = |ns: u64, ne: u64, nop: u64| {
            if ns >= ne {
                return;
            }
            min_op = min_op.min(nop);
            if let Some(last) = next.last_mut()
                && last.2 == nop
                && ns <= last.1
            {
                last.1 = last.1.max(ne);
            } else {
                next.push((ns, ne, nop));
            }
        };
        let mut pi = 0usize;
        for &(s, e, op) in &self.dirty_span_ops {
            if op >= op_seq {
                push_coalesced(s, e, op);
                continue;
            }
            while let Some(&(_, pe)) = part_sorted.get(pi) {
                if pe <= s {
                    pi = pi.saturating_add(1);
                } else {
                    break;
                }
            }
            let mut cur = s;
            let mut scan = pi;
            while let Some(&(ps, pe)) = part_sorted.get(scan) {
                if ps >= e {
                    break;
                }
                if cur < ps {
                    push_coalesced(cur, ps.min(e), op);
                }
                let lo = cur.max(ps);
                let hi = e.min(pe);
                if lo < hi {
                    push_coalesced(lo, hi, op_seq);
                }
                cur = cur.max(hi);
                if pe <= e {
                    scan = scan.saturating_add(1);
                } else {
                    break;
                }
            }
            if cur < e {
                push_coalesced(cur, e, op);
            }
        }
        self.first_op_seq = if min_op == u64::MAX { op_seq } else { min_op };
        self.dirty_span_ops = next;
    }

    /// Reverts `clamp_ops_before_on` when a `keep_producer` readback fails before committing.
    pub(super) fn restore_ops_from(&mut self, partial: &Self) {
        if partial.first_op_seq < self.first_op_seq {
            self.first_op_seq = partial.first_op_seq;
        }
        if partial.dirty_span_ops.is_empty() {
            return;
        }
        let mut merged: Vec<(u64, u64, u64)> = Vec::new();
        for &(ps, pe, pop) in &partial.dirty_span_ops {
            merged.push((ps, pe, pop));
        }
        let partial_spans: Vec<(u64, u64)> = partial
            .dirty_span_ops
            .iter()
            .map(|&(s, e, _)| (s, e))
            .collect();
        for &(s, e, op) in &self.dirty_span_ops {
            for (ls, le) in spans::without(&[(s, e)], &partial_spans) {
                if ls < le {
                    merged.push((ls, le, op));
                }
            }
        }
        merged.sort_unstable_by_key(|&(s, _, _)| s);
        merged.dedup_by(|n, last| {
            if n.2 == last.2 && n.0 <= last.1 {
                last.1 = last.1.max(n.1);
                true
            } else {
                false
            }
        });
        self.first_op_seq = merged
            .iter()
            .map(|&(_, _, op)| op)
            .min()
            .unwrap_or(self.first_op_seq);
        self.dirty_span_ops = merged;
    }

    /// What it holds on `spans` of the window.
    pub(super) fn on(&self, spans: &[(u64, u64)]) -> Self {
        let mut part = Self::new(
            (self.entry_base, self.content_id, self.write_seq()),
            &spans::within(&self.dirty_spans, spans),
            &spans::within(&self.exact_dirty_spans, spans),
            &segments_on(&self.phys_segments, spans),
        );
        part.block_overlays = self.block_overlays;
        part.parts_taken = self.parts_taken;
        part.set_written_frame(self.written_frame());
        part.overlay_hit_count = self.overlay_hit_count;
        part.write_bounded = self.write_bounded;
        part.first_op_seq = self.first_op_seq;
        part.last_op_seq = Arc::new(AtomicU64::new(self.last_op_seq()));
        part.clean_stamps_op_seq = self.clean_stamps_op_seq;
        part.written_meta = self.written_meta.as_ref().map(Arc::clone);
        let mut span_idx = 0_usize;
        for &(s, e, op) in &self.dirty_span_ops {
            while let Some(&(_, sp_end)) = spans.get(span_idx) {
                if sp_end <= s {
                    span_idx = span_idx.saturating_add(1);
                } else {
                    break;
                }
            }
            let mut scan = span_idx;
            while let Some(&(sp_start, sp_end)) = spans.get(scan) {
                if sp_start >= e {
                    break;
                }
                let lo = s.max(sp_start);
                let hi = e.min(sp_end);
                if lo < hi {
                    part.dirty_span_ops.push((lo, hi, op));
                }
                if sp_end <= e {
                    scan = scan.saturating_add(1);
                } else {
                    break;
                }
            }
        }
        part.pending_overlays = self.pending_overlays.on_spans(spans);
        for (seq, runs) in &self.in_flight_overlays {
            let clipped = runs.on_spans(spans);
            if !clipped.is_empty() {
                part.in_flight_overlays.push_back((*seq, clipped));
            }
        }
        part
    }

    /// Returns `true` while any CPU overlay has not yet been acknowledged as applied by `VulkanWorker`.
    #[inline]
    pub(super) fn has_undelivered_overlays(&self) -> bool {
        !self.pending_overlays.is_empty() || !self.in_flight_overlays.is_empty()
    }

    /// Returns sorted disjoint `[start, end)` spans covered by CPU overlays that were NOT yet
    /// applied to the GPU buffer when `applied_overlay_patch_seq` was captured (all pending
    /// overlays plus in-flight overlays with `patch_seq > applied_overlay_patch_seq`).
    /// Classifies undelivered overlays at landing position `cutoff_op_seq` (`P`) per
    /// `docs/architecture.md` §5.4 Rule 3:
    /// - `discard_le_unapplied`: unapplied overlays (`pending` or `in_flight` with
    ///   `patch_seq > applied_overlay_patch_seq`) with `start_op <= P` (GPU bytes dropped; RAM
    ///   already holds the newer value).
    /// - `gt_only`: overlays with `start_op > P` not already covered by `discard_le_unapplied`
    ///   (GPU bytes routed into `UndoJournal::patch_first_after(P, ...)` instead of RAM).
    #[expect(
        clippy::type_complexity,
        reason = "spelled out where it is used, and nowhere else"
    )]
    pub(super) fn classify_overlays_at(
        &self,
        applied_overlay_patch_seq: u64,
        cutoff_op_seq: Option<u64>,
    ) -> (Vec<(u64, u64)>, Vec<(u64, u64)>) {
        if !self.has_undelivered_overlays() {
            return (Vec::new(), Vec::new());
        }
        let Some(cutoff) = cutoff_op_seq else {
            return (
                self.unapplied_overlay_spans(applied_overlay_patch_seq),
                Vec::new(),
            );
        };
        let mut raw_le = Vec::new();
        let mut raw_gt = Vec::new();
        for (off, bytes, start_op) in self.pending_overlays.iter_with_op() {
            if bytes.is_empty() {
                continue;
            }
            let span = (off, off.saturating_add(bytes.len() as u64));
            if start_op > cutoff {
                raw_gt.push(span);
            } else {
                raw_le.push(span);
            }
        }
        for (patch_seq, runs) in &self.in_flight_overlays {
            let applied = *patch_seq <= applied_overlay_patch_seq;
            for (off, bytes, start_op) in runs.iter_with_op() {
                if bytes.is_empty() {
                    continue;
                }
                let span = (off, off.saturating_add(bytes.len() as u64));
                if start_op > cutoff {
                    raw_gt.push(span);
                } else if !applied {
                    raw_le.push(span);
                }
            }
        }
        let mut merged_le = Vec::with_capacity(raw_le.len());
        if !raw_le.is_empty() {
            spans::merge(&mut merged_le, &raw_le);
        }
        let mut merged_gt = Vec::with_capacity(raw_gt.len());
        if !raw_gt.is_empty() {
            spans::merge(&mut merged_gt, &raw_gt);
            if !merged_le.is_empty() {
                merged_gt = spans::without(&merged_gt, &merged_le);
            }
        }
        (merged_le, merged_gt)
    }

    pub(super) fn unapplied_overlay_spans(
        &self,
        applied_overlay_patch_seq: u64,
    ) -> Vec<(u64, u64)> {
        if !self.has_undelivered_overlays() {
            return Vec::new();
        }
        let mut raw = Vec::new();
        for (off, bytes) in self.pending_overlays.iter() {
            if !bytes.is_empty() {
                raw.push((off, off.saturating_add(bytes.len() as u64)));
            }
        }
        for (patch_seq, runs) in &self.in_flight_overlays {
            if *patch_seq <= applied_overlay_patch_seq {
                continue;
            }
            for (off, bytes) in runs.iter() {
                if !bytes.is_empty() {
                    raw.push((off, off.saturating_add(bytes.len() as u64)));
                }
            }
        }
        if raw.is_empty() {
            return raw;
        }
        let mut merged = Vec::with_capacity(raw.len());
        spans::merge(&mut merged, &raw);
        merged
    }

    /// Returns `true` when any un-taken or in-flight CPU overlay overlaps `[start, end)`.
    #[inline]
    pub(super) fn has_undelivered_overlay_overlapping(&self, start: u64, end: u64) -> bool {
        self.pending_overlays.overlaps(start, end)
            || self
                .in_flight_overlays
                .iter()
                .any(|(_, runs)| runs.overlaps(start, end))
    }

    #[inline]
    pub(super) fn total_overlay_runs(&self) -> usize {
        self.pending_overlays.len().saturating_add(
            self.in_flight_overlays
                .iter()
                .map(|(_, runs)| runs.len())
                .sum::<usize>(),
        )
    }

    /// Moves `pending_overlays` into `in_flight_overlays` tagged with caller-supplied global
    /// monotonic `patch_seq`, returning owned `(offset, bytes)` pairs for `ResidentSsboUpdate::Patch`.
    pub(super) fn take_pending_overlays_in_flight(
        &mut self,
        patch_seq: u64,
    ) -> Option<Vec<(u64, Vec<u8>)>> {
        if self.pending_overlays.is_empty() {
            return None;
        }
        let taken = std::mem::take(&mut self.pending_overlays);
        self.in_flight_overlays
            .push_back((patch_seq, taken.clone()));
        Some(taken.into_owned_pairs())
    }

    /// Drops all in-flight overlay batches up to and including `ack_seq`.
    pub(super) fn ack_overlay_patch(&mut self, ack_seq: u64) {
        while let Some(&(seq, _)) = self.in_flight_overlays.front() {
            if seq <= ack_seq {
                let _ = self.in_flight_overlays.pop_front();
            } else {
                break;
            }
        }
    }

    /// Cuts `[start, end)` from both `pending_overlays` and `in_flight_overlays`.
    pub(super) fn cut_all_overlays(&mut self, range: (u64, u64)) {
        self.pending_overlays.cut(range);
        for (_, runs) in &mut self.in_flight_overlays {
            runs.cut(range);
        }
        self.in_flight_overlays.retain(|(_, runs)| !runs.is_empty());
    }

    /// `[start, end)` of the window, widened to whole steps of `bytes` by address.
    fn in_steps(&self, (start, end): (u64, u64), bytes: u64) -> (u64, u64) {
        let step = |offset: u64| self.entry_base.saturating_add(offset).div_euclid(bytes);
        let place = |step: u64| step.saturating_mul(bytes).saturating_sub(self.entry_base);
        let last = step(end.saturating_sub(1).max(start));
        (place(step(start)), place(last.saturating_add(1)))
    }

    /// The spans of the window that are on `ranges` of memory.
    fn spans_at(&self, ranges: &[(u64, u64)]) -> Vec<(u64, u64)> {
        let mut found = Vec::new();
        for &(offset, address, len) in self.phys_segments.iter() {
            for &(start, asked) in ranges {
                let from = start.max(address);
                let to = (start.saturating_add(asked)).min(address.saturating_add(len));
                if from < to {
                    let place = |at: u64| offset.saturating_add(at.saturating_sub(address));
                    found.push((place(from), place(to)));
                }
            }
        }
        found
    }

    /// The spans of the window that are on `pages` of memory, if none of them is in the window a second
    /// time. `pages` are whole pages.
    pub(super) fn spans_on_pages(&self, pages: &[(u64, u64)]) -> Vec<(u64, u64)> {
        let mut spans = Vec::new();
        if !self.repeats_memory() {
            spans::merge(&mut spans, &self.spans_at(pages));
        }
        spans
    }

    /// Whether the window has some of its memory in two places.
    fn repeats_memory(&self) -> bool {
        let sum = |lens: &mut dyn Iterator<Item = u64>| lens.fold(0, u64::saturating_add);
        sum(&mut self.phys_segments.iter().map(|&(_, _, len)| len))
            != sum(&mut self.phys_ranges.iter().map(|&(_, len)| len))
    }

    /// The spans of the window that a landing takes for somebody who asks for `ranges` of memory,
    /// and the numbers of the pieces that were asked for.
    ///
    /// Every further landing of the same writes takes twice as much, so reading a whole buffer
    /// piece by piece needs few of them.
    pub(super) fn part_for(&self, ranges: &[(u64, u64)]) -> (Vec<(u64, u64)>, Vec<u64>) {
        let asked = self.spans_at(ranges);
        let mut pieces = Vec::new();
        for &(start, end) in &asked {
            let piece = |offset: u64| self.entry_base.saturating_add(offset) / PIECE_BYTES;
            pieces.extend(piece(start)..=piece(end.saturating_sub(1)));
        }
        // Pages that are apart in memory may be on one piece.
        pieces.sort_unstable();
        pieces.dedup();
        let step = PIECE_BYTES << self.parts_taken.min(MAX_PIECES_LOG2);
        let mut part = Vec::new();
        let mut next = asked;
        loop {
            let steps: Vec<_> = (next.iter())
                .map(|&span| self.in_steps(span, step))
                .collect();
            let before = part.clone();
            spans::merge(&mut part, &steps);
            // Memory belongs to its writer page by page, so all places of a page land together.
            if part == before || !self.repeats_memory() {
                return (part, pieces);
            }
            next = self.spans_at(&clip_segments_to_spans(&self.phys_segments, &part));
        }
    }

    pub(super) fn written_bytes(&self) -> u64 {
        let spans = self.exact_dirty_spans.iter();
        spans.fold(0, |sum, &(start, end)| {
            sum.saturating_add(end.saturating_sub(start))
        })
    }

    fn extend(&mut self, spans: &[(u64, u64)], exact_spans: &[(u64, u64)], segments: &[Segment]) {
        spans::merge(&mut self.dirty_spans, spans);
        spans::merge(&mut self.exact_dirty_spans, exact_spans);
        if !segments.is_empty() {
            let mut all = [&self.phys_segments[..], segments].concat();
            all.sort_unstable();
            all.dedup();
            let mut ranges: Vec<_> = all.iter().map(|&(_, pa, len)| (pa, len)).collect();
            normalize_phys_ranges(&mut ranges);
            self.phys_segments = Arc::from(all);
            self.phys_ranges = Arc::from(ranges);
        }
        self.exact_phys_ranges = OnceCell::new();
    }

    /// All pages and all bytes that it holds, in its window.
    pub(super) fn held(&self) -> DirtySsboSpanPair {
        (self.dirty_spans.clone(), self.exact_dirty_spans.clone())
    }

    /// Whether it is being written to memory while it stays here.
    pub(super) const fn lands_early(&self) -> bool {
        self.block_overlays
    }

    pub(super) fn exact_dirty_spans(&self) -> &[(u64, u64)] {
        &self.exact_dirty_spans
    }

    /// Where the pages of `part` are that can land apart from the others, if they can.
    pub(super) fn segments_of(&self, part: &[(u64, u64)]) -> Option<Arc<[Segment]>> {
        if spans::without(&self.dirty_spans, part).is_empty() {
            return Some(Arc::clone(&self.phys_segments));
        }
        let segments = segments_on(&self.phys_segments, part);
        (!segments.is_empty() && !self.repeats_memory()).then(|| Arc::from(segments))
    }

    pub(super) fn dirty_spans(&self) -> &[(u64, u64)] {
        &self.dirty_spans
    }

    /// The GPU wrote to it again.
    pub(super) fn written_again(&mut self, write_seq: u64) {
        if self.write_seq.load(Ordering::Relaxed) < write_seq {
            self.write_seq.store(write_seq, Ordering::Release);
        }
        self.parts_taken = 0;
        self.overlay_hit_count = 0;
    }

    /// The GPU wrote to it again during `frame_seq`.
    pub(super) fn written_again_at(&mut self, write_seq: u64, frame_seq: u64) {
        self.written_again(write_seq);
        self.set_written_frame(frame_seq);
    }

    /// Extends `exact_dirty_spans` in place for a whole-page-registered report without computing
    /// physical byte deltas; returns `true` only when the exact span grew.
    pub(super) fn extend_report_exact_span_inline(&mut self, span: (u64, u64)) -> bool {
        if span.0 >= span.1 || spans::covers(&self.exact_dirty_spans, span) {
            return false;
        }
        if let &[(0, _frame, 0x1000)] = self.phys_segments.as_ref()
            && let Some(last) = self.exact_dirty_spans.last_mut()
            && span.0 >= last.1
        {
            if span.0 == last.1 {
                last.1 = span.1;
            } else {
                self.exact_dirty_spans.push(span);
            }
            self.exact_phys_ranges = OnceCell::new();
            return true;
        }
        let new_bytes = spans::without(&[span], &self.exact_dirty_spans);
        if new_bytes.is_empty() {
            return false;
        }
        spans::merge(&mut self.exact_dirty_spans, &new_bytes);
        self.exact_phys_ranges = OnceCell::new();
        true
    }

    pub(super) const fn phys_segments(&self) -> &Arc<[Segment]> {
        &self.phys_segments
    }

    pub(super) const fn phys_ranges(&self) -> &Arc<[(u64, u64)]> {
        &self.phys_ranges
    }

    pub(super) fn exact_phys_ranges(&self) -> &Arc<[(u64, u64)]> {
        self.exact_phys_ranges
            .get_or_init(|| clip_segments_to_spans(&self.phys_segments, &self.exact_dirty_spans))
    }

    /// How many of the bytes `start..end` of the record's content the GPU wrote: none, some or all.
    pub(super) fn exact_cover(&self, start: u64, end: u64) -> SpanCover {
        if !sorted_spans_overlap_range(&self.exact_dirty_spans, start, end) {
            SpanCover::Nothing
        } else if spans::covers(&self.exact_dirty_spans, (start, end)) {
            SpanCover::All
        } else {
            SpanCover::Part
        }
    }

    /// Returns `true` when any `(paddr, len)` in `phys_ranges` overlaps this record's exact
    /// GPU-written bytes. Fast zero-alloc path for single-segment records; `O(M log N)` binary
    /// search against `exact_phys_ranges` otherwise.
    pub(super) fn exact_phys_overlaps(&self, phys_ranges: &[(u64, u64)]) -> bool {
        if phys_ranges.is_empty() || self.exact_dirty_spans.is_empty() {
            return false;
        }
        if let &[(seg_off, seg_pa, seg_len)] = self.phys_segments.as_ref() {
            if seg_len == 0 {
                return false;
            }
            let seg_pa_end = seg_pa.saturating_add(seg_len);
            return phys_ranges.iter().any(|&(q_start, q_len)| {
                if q_len == 0 {
                    return false;
                }
                let q_end = q_start.saturating_add(q_len);
                let lo = q_start.max(seg_pa);
                let hi = q_end.min(seg_pa_end);
                if lo >= hi {
                    return false;
                }
                let rel_start = seg_off.saturating_add(lo.saturating_sub(seg_pa));
                let rel_end = seg_off.saturating_add(hi.saturating_sub(seg_pa));
                sorted_spans_overlap_range(&self.exact_dirty_spans, rel_start, rel_end)
            });
        }
        sorted_phys_ranges_overlap(phys_ranges, self.exact_phys_ranges())
    }

    /// `spans` of the window as `(virtual address, length)`.
    fn placed(&self, spans: &[(u64, u64)]) -> Vec<(u64, u64)> {
        spans
            .iter()
            .map(|&(s, e)| (self.entry_base.saturating_add(s), e.saturating_sub(s)))
            .collect()
    }
}

/// What was added to a record.
#[derive(Default)]
pub(super) struct Growth {
    /// Whether the record did not hold all of it.
    pub(super) any: bool,
    /// Where the bytes that it did not hold before are in memory.
    pub(super) new_phys: Arc<[(u64, u64)]>,
}

/// Stack-friendly physical ranges returned when extending a `ZPass` report page.
#[derive(Debug)]
pub(super) enum AddedReportPhys {
    Empty,
    Single((u64, u64)),
    Multi(Arc<[(u64, u64)]>),
}

impl AddedReportPhys {
    #[inline]
    pub(super) fn is_empty(&self) -> bool {
        match self {
            Self::Empty => true,
            Self::Single((_, len)) => *len == 0,
            Self::Multi(s) => s.is_empty(),
        }
    }

    #[inline]
    pub(super) fn as_slice(&self) -> &[(u64, u64)] {
        match self {
            Self::Empty => &[],
            Self::Single(pair) => std::slice::from_ref(pair),
            Self::Multi(s) => s.as_ref(),
        }
    }
}

/// How much of a range a list of spans covers.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum SpanCover {
    Nothing,
    Part,
    All,
}

/// Returns `true` when any sorted disjoint `[from, to)` span overlaps `[start, end)`.
fn sorted_spans_overlap_range(spans: &[(u64, u64)], start: u64, end: u64) -> bool {
    if start >= end || spans.is_empty() {
        return false;
    }
    let idx = spans.partition_point(|&(_, s_end)| s_end <= start);
    spans
        .get(idx)
        .is_some_and(|&(s_start, s_end)| s_start < end && start < s_end)
}

/// Returns `true` when any `(paddr, len)` in `queried` overlaps a sorted disjoint `(paddr, len)`
/// slice in `O(M log N)`.
fn sorted_phys_ranges_overlap(queried: &[(u64, u64)], sorted_disjoint: &[(u64, u64)]) -> bool {
    if queried.is_empty() || sorted_disjoint.is_empty() {
        return false;
    }
    queried.iter().any(|&(q_start, q_len)| {
        if q_len == 0 {
            return false;
        }
        let q_end = q_start.saturating_add(q_len);
        let idx = sorted_disjoint.partition_point(|&(s, l)| s.saturating_add(l) <= q_start);
        sorted_disjoint.get(idx).is_some_and(|&(s_start, s_len)| {
            s_len > 0 && s_start < q_end && q_start < s_start.saturating_add(s_len)
        })
    })
}

/// All records, with one per buffer.
#[derive(Default)]
pub(super) struct DirtyRecords {
    list: Vec<DirtySsboRecord>,
    /// Where the record of each buffer is in `list`.
    places: FxHashMap<u64, usize>,
    /// The buffers with a record on each stretch of physical memory, by whole pages.
    pages: ByAddress<u64>,
    pages_va: ByAddress<u64>,
    /// Report page frames that were narrowed due to sibling watch/access, mapped to the frame
    /// sequence until which they must stay exact.
    exact_report_pages: FxHashMap<u64, u64>,
    /// Number of live records with `whole_page_registered == true`.
    whole_page_reports: u64,
    /// 1-slot cache for consecutive single-slice CPU write overlays hitting the same sole
    /// physical segment: `(seg_pa_start, seg_pa_end, content_id, seg_rel_base)`.
    /// Invalidated on every mutation of `DirtyRecords`.
    last_overlay_hit: Option<(u64, u64, u64, u64)>,
    /// Pending un-flushed hits for `last_overlay_shape` to keep hot-path overlay tracking O(1).
    last_overlay_shape: (u64, bool),
    last_overlay_pending_hits: u64,
    /// Histogram of `(written_bytes, write_bounded) -> overlay_hits` (updated on cache misses).
    overlay_targets: FxHashMap<(u64, bool), u64>,
}

impl DirtyRecords {
    #[inline]
    pub(super) fn flush_overlay_diag(&mut self) {
        if self.last_overlay_pending_hits > 0 {
            let count = std::mem::take(&mut self.last_overlay_pending_hits);
            let hits = (self.overlay_targets)
                .entry(self.last_overlay_shape)
                .or_insert(0);
            *hits = hits.saturating_add(count);
        }
    }

    #[inline]
    pub(super) fn invalidate_overlay_cache(&mut self) {
        self.flush_overlay_diag();
        self.last_overlay_hit = None;
    }

    pub(super) fn top_overlay_targets(&mut self, max: usize) -> Vec<((u64, bool), u64)> {
        self.flush_overlay_diag();
        let mut out: Vec<((u64, bool), u64)> =
            self.overlay_targets.iter().map(|(&k, &v)| (k, v)).collect();
        out.sort_unstable_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        out.truncate(max);
        out
    }

    pub(super) fn check_overlay_cache(&mut self, pa: u64, len: usize) -> Option<(u64, u64)> {
        let (seg_start, seg_end, cid, seg_rel_base) = self.last_overlay_hit?;
        let end = pa.checked_add(len as u64)?;
        if pa >= seg_start && end <= seg_end {
            self.last_overlay_pending_hits = self.last_overlay_pending_hits.saturating_add(1);
            return Some((
                cid,
                seg_rel_base.saturating_add(pa.saturating_sub(seg_start)),
            ));
        }
        None
    }

    pub(super) fn record_overlay_miss_and_cache(
        &mut self,
        seg_start: u64,
        seg_end: u64,
        cid: u64,
        seg_rel_base: u64,
        shape: (u64, bool),
    ) {
        self.flush_overlay_diag();
        self.last_overlay_hit = Some((seg_start, seg_end, cid, seg_rel_base));
        self.last_overlay_shape = shape;
        self.last_overlay_pending_hits = 1;
    }

    pub(super) fn record_overlay_target_other(&mut self) {
        self.invalidate_overlay_cache();
        let hits = self.overlay_targets.entry((u64::MAX, false)).or_insert(0);
        *hits = hits.saturating_add(1);
    }

    pub(super) fn iter(&self) -> std::slice::Iter<'_, DirtySsboRecord> {
        self.list.iter()
    }

    pub(super) const fn len(&self) -> usize {
        self.list.len()
    }

    pub(super) const fn whole_page_reports(&self) -> u64 {
        self.whole_page_reports
    }

    pub(super) fn is_exact_report_page(&self, frame: u64, cur_frame: u64) -> bool {
        self.exact_report_pages
            .get(&frame)
            .is_some_and(|&until| cur_frame < until)
    }

    pub(super) fn mark_exact_report_page(&mut self, frame: u64, cur_frame: u64) {
        if self.exact_report_pages.len() >= 4096 {
            self.exact_report_pages
                .retain(|_, &mut until| cur_frame < until);
        }
        if self.exact_report_pages.len() < 4096 || self.exact_report_pages.contains_key(&frame) {
            self.exact_report_pages
                .insert(frame, cur_frame.saturating_add(60));
        }
    }

    pub(super) fn set_whole_page_registered(&mut self, content_id: u64, enabled: bool) -> bool {
        let Some(record) = self.get_mut(content_id) else {
            return false;
        };
        if record.whole_page_registered == enabled {
            return false;
        }
        record.whole_page_registered = enabled;
        if enabled {
            self.whole_page_reports = self.whole_page_reports.saturating_add(1);
        } else {
            self.whole_page_reports = self.whole_page_reports.saturating_sub(1);
        }
        self.invalidate_overlay_cache();
        true
    }

    pub(super) fn set_lands_early(&mut self, content_id: u64, lands: bool) {
        if let Some(record) = self.get_mut(content_id) {
            record.block_overlays = lands;
            if lands {
                record.bump_record_gen();
            }
            self.invalidate_overlay_cache();
        }
    }

    fn place_of(&self, content_id: u64) -> Option<usize> {
        self.places.get(&content_id).copied()
    }

    pub(super) fn get(&self, content_id: u64) -> Option<&DirtySsboRecord> {
        self.list.get(self.place_of(content_id)?)
    }

    pub(super) fn get_mut(&mut self, content_id: u64) -> Option<&mut DirtySsboRecord> {
        let place = self.place_of(content_id)?;
        self.list.get_mut(place)
    }

    /// Puts a record in whose buffer has none.
    pub(super) fn insert(&mut self, record: DirtySsboRecord) {
        self.invalidate_overlay_cache();
        let id = record.content_id;
        if record.whole_page_registered {
            self.whole_page_reports = self.whole_page_reports.saturating_add(1);
        }
        self.pages.add(id, &record.phys_ranges);
        self.pages_va.add(id, &record.placed(&record.dirty_spans));
        self.places.insert(id, self.list.len());
        self.list.push(record);
    }

    pub(super) fn remove(&mut self, content_id: u64) -> Option<DirtySsboRecord> {
        self.invalidate_overlay_cache();
        let place = self.places.remove(&content_id)?;
        let record = self.list.swap_remove(place);
        record.bump_record_gen();
        if record.whole_page_registered {
            self.whole_page_reports = self.whole_page_reports.saturating_sub(1);
        }
        if let Some(moved) = self.list.get(place) {
            self.places.insert(moved.content_id, place);
        }
        self.pages.remove(content_id, &record.phys_ranges);
        self.pages_va
            .remove(content_id, &record.placed(&record.dirty_spans));
        Some(record)
    }

    /// A copy of what [`Self::take_for`] would take.
    pub(super) fn look_for(
        &self,
        content_id: u64,
        ranges: &[(u64, u64)],
    ) -> Option<(DirtySsboRecord, Vec<u64>)> {
        let record = self.get(content_id)?;
        let (part, pieces) = record.part_for(ranges);
        Some((record.on(&part), pieces))
    }

    /// Takes what a landing for `ranges` of memory brings of `content_id`, with the numbers of the
    /// pieces that were asked for.
    pub(super) fn take_for(
        &mut self,
        content_id: u64,
        ranges: &[(u64, u64)],
    ) -> Option<(DirtySsboRecord, Vec<u64>)> {
        let (part, pieces) = self.get(content_id)?.part_for(ranges);
        Some((self.take_part(content_id, &part)?, pieces))
    }

    /// Takes the pages on `part` of the window of `content_id`, and all of them if no others stay.
    /// No page may be in the window a second time outside of `part`.
    pub(super) fn take_part(
        &mut self,
        content_id: u64,
        part: &[(u64, u64)],
    ) -> Option<DirtySsboRecord> {
        let place = self.place_of(content_id)?;
        let record = self.list.get_mut(place)?;
        let stay = spans::without(&record.dirty_spans, part);
        if stay.is_empty() {
            return self.remove(content_id);
        }
        let taken = record.on(part);
        if taken.dirty_spans.is_empty() {
            return None;
        }
        record.bump_record_gen();
        *record = record.on(&stay);
        record.parts_taken = record.parts_taken.saturating_add(1);
        self.invalidate_overlay_cache();
        self.pages.remove(content_id, &taken.phys_ranges);
        self.pages_va
            .remove(content_id, &taken.placed(&taken.dirty_spans));
        Some(taken)
    }

    pub(super) fn take(&mut self) -> Vec<DirtySsboRecord> {
        self.invalidate_overlay_cache();
        let exact_report_pages = std::mem::take(&mut self.exact_report_pages);
        let overlay_targets = std::mem::take(&mut self.overlay_targets);
        let last_overlay_shape = self.last_overlay_shape;
        let list = std::mem::take(self).list;
        for record in &list {
            record.bump_record_gen();
        }
        self.exact_report_pages = exact_report_pages;
        self.overlay_targets = overlay_targets;
        self.last_overlay_shape = last_overlay_shape;
        list
    }

    /// Puts back what a landing took and could not write to memory.
    pub(super) fn restore(&mut self, mut record: DirtySsboRecord) {
        self.invalidate_overlay_cache();
        let id = record.content_id;
        let (pages, bytes) = (&record.dirty_spans, &record.exact_dirty_spans);
        if self
            .extend(id, pages, bytes, &record.phys_segments)
            .is_none()
        {
            self.insert(record);
        } else if let Some(there) = self.get_mut(id) {
            // What the CPU wrote since then is newer.
            record.pending_overlays.append(&mut there.pending_overlays);
            there.pending_overlays = record.pending_overlays;
            for item in record.in_flight_overlays.into_iter().rev() {
                there.in_flight_overlays.push_front(item);
            }
        }
    }

    /// Adds to the record of `content_id`. Returns `None` without one.
    pub(super) fn extend(
        &mut self,
        content_id: u64,
        spans: &[(u64, u64)],
        exact_spans: &[(u64, u64)],
        segments: &[Segment],
    ) -> Option<Growth> {
        let place = self.place_of(content_id)?;
        let record = self.list.get_mut(place)?;
        let new_pages = if spans.is_empty() {
            Vec::new()
        } else {
            spans::without(spans, &record.dirty_spans)
        };
        let new_bytes = if exact_spans.is_empty() {
            Vec::new()
        } else {
            spans::without(exact_spans, &record.exact_dirty_spans)
        };
        let new_segments = if segments.is_empty() {
            Vec::new()
        } else {
            let mut segs = segments.to_vec();
            segs.sort_unstable();
            segs.retain(|segment| record.phys_segments.binary_search(segment).is_err());
            segs
        };
        if new_bytes.is_empty() && new_pages.is_empty() && new_segments.is_empty() {
            return Some(Growth::default());
        }
        self.invalidate_overlay_cache();
        let place = self.place_of(content_id)?;
        let record = self.list.get_mut(place)?;
        record.extend(&new_pages, &new_bytes, &new_segments);
        let mut new_phys = clip_segments_to_spans(&record.phys_segments, &new_bytes);
        if !new_segments.is_empty() {
            // Bytes that were there may have had no memory until now.
            let of_old = clip_segments_to_spans(&new_segments, &record.exact_dirty_spans);
            let mut all = [&new_phys[..], &of_old].concat();
            normalize_phys_ranges(&mut all);
            new_phys = Arc::from(all);
        }
        let ranges: Vec<_> = new_segments.iter().map(|&(_, pa, len)| (pa, len)).collect();
        self.pages.add(content_id, &ranges);
        self.pages_va.add(content_id, &record.placed(&new_pages));
        Some(Growth {
            any: true,
            new_phys,
        })
    }

    /// Fast path for adding a sub-report byte span to an already-registered `ZPass` report page.
    /// Skips `pages`, `pages_va`, and segment merging since the full 4 KiB page is already tracked.
    /// Returns newly added byte-exact physical ranges without heap allocation on monotonic appends.
    pub(super) fn extend_report_exact_span(
        &mut self,
        content_id: u64,
        span: (u64, u64),
    ) -> Option<AddedReportPhys> {
        let place = self.place_of(content_id)?;
        let record = self.list.get_mut(place)?;
        if span.0 >= span.1 || spans::covers(&record.exact_dirty_spans, span) {
            return Some(AddedReportPhys::Empty);
        }
        // Zero-alloc monotonic append fast path for single-page ZPass reports.
        if let &[(0, frame, 0x1000)] = record.phys_segments.as_ref()
            && let Some(last) = record.exact_dirty_spans.last_mut()
            && span.0 >= last.1
        {
            if span.0 == last.1 {
                last.1 = span.1;
            } else {
                record.exact_dirty_spans.push(span);
            }
            record.exact_phys_ranges = OnceCell::new();
            let len = span.1.saturating_sub(span.0);
            let new_phys = (frame.saturating_add(span.0), len);
            self.invalidate_overlay_cache();
            return Some(AddedReportPhys::Single(new_phys));
        }
        let new_bytes = spans::without(&[span], &record.exact_dirty_spans);
        if new_bytes.is_empty() {
            return Some(AddedReportPhys::Empty);
        }
        spans::merge(&mut record.exact_dirty_spans, &new_bytes);
        record.exact_phys_ranges = OnceCell::new();
        let new_phys = clip_segments_to_spans(&record.phys_segments, &new_bytes);
        self.invalidate_overlay_cache();
        Some(AddedReportPhys::Multi(new_phys))
    }

    /// The only record with the byte at `address` on its pages, with the offset of that byte in its
    /// window and how many follow in one piece.
    pub(super) fn sole_at(&self, address: u64) -> Option<(&DirtySsboRecord, u64, u64)> {
        let &[id] = self.pages.on(&[(address, 1)]).as_slice() else {
            return None;
        };
        let record = self.get(id)?;
        record
            .phys_segments
            .iter()
            .find_map(|&(offset, start, len)| {
                let within = address.checked_sub(start).filter(|&within| within < len)?;
                Some((
                    record,
                    offset.saturating_add(within),
                    len.saturating_sub(within),
                ))
            })
    }

    /// Like [`Self::sole_at`], also returning `(seg_pa_start, seg_pa_end, seg_rel_base)` when
    /// `self.pages.on(&[(seg_start, seg_len)])` names only `id`, guaranteeing sole ownership across
    /// the entire segment so single-slice callers can safely cache it.
    #[expect(
        clippy::type_complexity,
        reason = "spelled out where it is used, and nowhere else"
    )]
    pub(super) fn sole_at_with_seg(
        &self,
        address: u64,
    ) -> Option<(&DirtySsboRecord, u64, u64, Option<(u64, u64, u64)>)> {
        let &[id] = self.pages.on(&[(address, 1)]).as_slice() else {
            return None;
        };
        let record = self.get(id)?;
        let (rel_off, avail, seg_start, seg_len, seg_off) =
            record
                .phys_segments
                .iter()
                .find_map(|&(offset, start, len)| {
                    let within = address.checked_sub(start).filter(|&within| within < len)?;
                    Some((
                        offset.saturating_add(within),
                        len.saturating_sub(within),
                        start,
                        len,
                        offset,
                    ))
                })?;
        let cacheable = (self.pages.on(&[(seg_start, seg_len)]).as_slice() == [id])
            .then(|| (seg_start, seg_start.saturating_add(seg_len), seg_off));
        Some((record, rel_off, avail, cacheable))
    }

    /// The physical memory of all records, by whole pages.
    pub(super) const fn pages(&self) -> &ByAddress<u64> {
        &self.pages
    }

    pub(super) const fn pages_va(&self) -> &ByAddress<u64> {
        &self.pages_va
    }

    /// Returns `true` if any record's exact GPU-written VA spans overlap `[va, va + len)`.
    pub(super) fn any_exact_va_on(&self, va: u64, len: u64) -> bool {
        if len == 0 {
            return false;
        }
        let va_end = va.saturating_add(len);
        self.pages_va.any_id_on(&[(va, len)], |id| {
            let Some(rec) = self.get(id) else {
                return false;
            };
            if va_end <= rec.entry_base {
                return false;
            }
            let rel_start = va.saturating_sub(rec.entry_base);
            let rel_end = va_end.saturating_sub(rec.entry_base);
            sorted_spans_overlap_range(&rec.exact_dirty_spans, rel_start, rel_end)
        })
    }

    /// Returns `true` if any record has an exact GPU-written VA span from `op < op_seq`
    /// overlapping `[va, va + len)`.
    pub(super) fn any_exact_va_before(&self, va: u64, len: u64, op_seq: u64) -> bool {
        if len == 0 {
            return false;
        }
        let va_end = va.saturating_add(len);
        self.pages_va.any_id_on(&[(va, len)], |id| {
            let Some(rec) = self.get(id) else {
                return false;
            };
            if rec.first_op_seq >= op_seq || va_end <= rec.entry_base {
                return false;
            }
            let rel_start = va.saturating_sub(rec.entry_base);
            let rel_end = va_end.saturating_sub(rec.entry_base);
            if rec.last_op_seq() < op_seq || rec.dirty_span_ops.is_empty() {
                return sorted_spans_overlap_range(&rec.exact_dirty_spans, rel_start, rel_end);
            }
            rec.dirty_span_ops
                .iter()
                .any(|&(s, e, op)| op < op_seq && s < rel_end && rel_start < e)
        })
    }

    /// Batched version of [`Self::any_exact_va_before`] returning `(overlaps_exact, overlaps_any_page)`
    /// under a single caller lock. When `overlaps_any_page` is `false`, no dirty record at any
    /// `op_seq` occupies any 4 KiB page intersecting `ranges`, so future sub-report extensions on
    /// already-registered whole-page reports cannot invalidate the caller.
    pub(super) fn any_exact_or_page_va_before(
        &self,
        ranges: &[(u64, u64)],
        op_seq: u64,
    ) -> (bool, bool) {
        let mut any_page = false;
        for &(va, len) in ranges {
            if len == 0 {
                continue;
            }
            let va_end = va.saturating_add(len);
            let exact = self.pages_va.any_id_on(&[(va, len)], |id| {
                any_page = true;
                let Some(rec) = self.get(id) else {
                    return false;
                };
                if rec.first_op_seq >= op_seq || va_end <= rec.entry_base {
                    return false;
                }
                let rel_start = va.saturating_sub(rec.entry_base);
                let rel_end = va_end.saturating_sub(rec.entry_base);
                if rec.last_op_seq() < op_seq || rec.dirty_span_ops.is_empty() {
                    return sorted_spans_overlap_range(&rec.exact_dirty_spans, rel_start, rel_end);
                }
                rec.dirty_span_ops
                    .iter()
                    .any(|&(s, e, op)| op < op_seq && s < rel_end && rel_start < e)
            });
            if exact {
                return (true, true);
            }
        }
        (false, any_page)
    }

    /// Returns `true` if any record's exact GPU-written physical spans overlap `phys_ranges`.
    pub(super) fn any_exact_phys_on(&self, phys_ranges: &[(u64, u64)]) -> bool {
        self.pages.any_id_on(phys_ranges, |id| {
            self.get(id)
                .is_some_and(|rec| rec.exact_phys_overlaps(phys_ranges))
        })
    }

    /// Returns record IDs whose exact GPU-written physical spans overlap `phys_ranges`.
    pub(super) fn ids_exact_phys_on(&self, phys_ranges: &[(u64, u64)]) -> Vec<u64> {
        self.pages
            .on(phys_ranges)
            .into_iter()
            .filter(|&id| {
                self.get(id)
                    .is_some_and(|rec| rec.exact_phys_overlaps(phys_ranges))
            })
            .collect()
    }

    /// Those of `ids` in the order of the records, which is the one in which they land.
    pub(super) fn in_order(&self, mut ids: Vec<u64>) -> Vec<u64> {
        ids.sort_unstable_by_key(|&id| self.place_of(id));
        ids
    }
}

#[cfg(test)]
#[expect(
    clippy::arithmetic_side_effects,
    reason = "test offsets are small constants"
)]
mod tests {
    use std::collections::{BTreeMap, BTreeSet};

    use super::super::dirty_ssbo::DirtySsboIndex;
    use super::{DirtySsboRecord, PIECE_BYTES};
    use crate::by_address::tests::Dice;
    use crate::spans;

    const PAGE: u64 = 16;
    const PAGES: u64 = 24;

    /// A buffer of two pages, with the places of the bytes that the GPU wrote.
    #[derive(Debug, Clone, PartialEq, Eq)]
    struct Buffer {
        id: u64,
        base: u64,
        frames: [u64; 2],
        pages: BTreeSet<u64>,
        written: BTreeSet<u64>,
    }

    impl Buffer {
        fn at(&self, offset: u64) -> u64 {
            self.frames[usize::try_from(offset / PAGE).unwrap()] + offset % PAGE
        }

        /// Whether a byte of `offsets` is one of the `len` from `start` on, in memory.
        fn has(&self, offsets: &BTreeSet<u64>, start: u64, len: u64) -> bool {
            offsets
                .iter()
                .any(|&offset| (start..start + len).contains(&self.at(offset)))
        }

        fn has_va(&self, offsets: &BTreeSet<u64>, start: u64, len: u64) -> bool {
            offsets
                .iter()
                .any(|&offset| (start..start + len).contains(&(self.base + offset)))
        }
    }

    fn write(index: &DirtySsboIndex, buffer: &mut Buffer, (page, from, len): (u64, u64, u64)) {
        let start = page * PAGE;
        let written = (start + from, start + from + len);
        let new: Vec<u64> = (written.0..written.1)
            .filter(|offset| !buffer.written.contains(offset))
            .map(|offset| buffer.at(offset))
            .collect();
        let frame = buffer.frames[usize::try_from(page).unwrap()];
        let missing = !buffer.pages.contains(&start);
        let segments = [(start, frame, PAGE)];
        let segments = if missing { &segments[..] } else { &[] };
        let added = index.insert_dirty_spans(
            buffer.base,
            buffer.id,
            1,
            &[(start, start + PAGE)],
            &[written],
            segments,
        );
        let told: BTreeSet<u64> = (added.new_phys.iter())
            .flat_map(|&(start, len)| start..start + len)
            .collect();
        assert_eq!(told, new.into_iter().collect());
        buffer.pages.extend(start..start + PAGE);
        buffer.written.extend(written.0..written.1);
    }

    #[test]
    fn the_index_answers_what_a_search_through_all_buffers_does() {
        let mut dice = Dice(11);
        let index = DirtySsboIndex::default();
        let mut buffers: Vec<Buffer> = Vec::new();
        for round in 0..2_000 {
            match dice.roll(5) {
                0..3 if buffers.len() < 9 => {
                    let mut buffer = Buffer {
                        id: round,
                        base: dice.roll(PAGES) * PAGE + 0x1000,
                        frames: [dice.roll(PAGES) * PAGE, dice.roll(PAGES) * PAGE],
                        pages: BTreeSet::new(),
                        written: BTreeSet::new(),
                    };
                    let from = dice.roll(PAGE - 1);
                    let place = (dice.roll(2), from, 1 + dice.roll(PAGE - from));
                    write(&index, &mut buffer, place);
                    buffers.push(buffer);
                }
                3 if !buffers.is_empty() => {
                    let at = usize::try_from(dice.roll(buffers.len() as u64)).unwrap();
                    let from = dice.roll(PAGE - 1);
                    let place = (dice.roll(2), from, 1 + dice.roll(PAGE - from));
                    write(&index, &mut buffers[at], place);
                }
                _ => {
                    let at = (dice.roll(PAGES * PAGE), 1 + dice.roll(20));
                    let exact = dice.roll(2) == 0;
                    let taken = if exact {
                        index.take_overlapping_exact_phys(&[at])
                    } else {
                        index.take_overlapping_phys(&[at])
                    };
                    let (gone, left): (Vec<_>, Vec<_>) = buffers.iter().cloned().partition(|b| {
                        b.has(if exact { &b.written } else { &b.pages }, at.0, at.1)
                    });
                    let ids: BTreeSet<u64> = taken.records.iter().map(|r| r.content_id).collect();
                    assert_eq!(ids, gone.iter().map(|b| b.id).collect());
                    if dice.roll(3) == 0 {
                        index.restore_records(taken.records);
                    } else {
                        buffers = left;
                    }
                }
            }
            assert_eq!(index.count(), buffers.len() as u64);
            for _ in 0..12 {
                let (start, len) = (dice.roll(PAGES * PAGE), 1 + dice.roll(24));
                let at = [(start, len)];
                let on_pages = || buffers.iter().filter(|b| b.has(&b.pages, start, len));
                let written = buffers.iter().any(|b| b.has(&b.written, start, len));
                assert_eq!(index.overlaps_phys(&at), on_pages().next().is_some());
                assert_eq!(index.overlaps_exact_phys(&at), written);
                let whole_page = start / PAGE == (start + len - 1) / PAGE;
                if whole_page {
                    let unwritten = on_pages().next().is_some() && !written;
                    assert_eq!(index.can_bypass_exact_read(&at), unwritten);
                }
                let va = 0x1000 + start;
                let there: Vec<_> = (buffers.iter())
                    .filter(|b| b.has_va(&b.pages, va, len))
                    .collect();
                assert_eq!(index.overlaps_va(va, len), !there.is_empty());
                let written = buffers.iter().any(|b| b.has_va(&b.written, va, len));
                assert_eq!(index.overlaps_exact_va(va, len), written);
                let sole = index.sole_overlapping_record(va, len);
                let wanted = <[_; 1]>::try_from(there).ok().map(|[b]| {
                    let all = (va..va + len).all(|at| {
                        at.checked_sub(b.base)
                            .is_some_and(|o| b.written.contains(&o))
                    });
                    (b.base, b.id, all)
                });
                assert_eq!(sole, wanted);
            }
        }
        let all = index.take_all();
        assert_eq!(all.records.len(), buffers.len());
        drop(all);
        assert_eq!(index.count(), 0);
        assert!(!index.overlaps_phys(&[(0, 0x10_0000)]));
    }

    /// A page of memory; a piece has two of them.
    const LARGE: u64 = PIECE_BYTES / 2;

    /// Where a page is, its exact bytes, and those that the CPU wrote over them.
    type PageOfRecord = (u64, BTreeSet<(u64, u64)>, BTreeSet<(u64, u8)>);

    /// What `records` hold of each page of their windows, with the exact bytes and the CPU's.
    fn contents<'a>(
        records: impl IntoIterator<Item = &'a DirtySsboRecord>,
    ) -> BTreeMap<u64, PageOfRecord> {
        let mut pages = BTreeMap::new();
        for record in records {
            for &(offset, address, len) in record.phys_segments.iter() {
                for page in (0..len).step_by(usize::try_from(LARGE).unwrap()) {
                    let place = [(offset + page, offset + page + LARGE)];
                    let bytes = spans::within(&record.exact_dirty_spans, &place);
                    let overlays = (record.pending_overlays.iter())
                        .flat_map(|(at, bytes)| (at..).zip(bytes.iter().copied()))
                        .filter(|(at, _)| (place[0].0..place[0].1).contains(at));
                    let page = (
                        address + page,
                        bytes.into_iter().collect(),
                        overlays.collect(),
                    );
                    assert!(pages.insert(place[0].0, page).is_none(), "twice");
                }
            }
            let held: Vec<_> = (record.phys_segments.iter())
                .map(|&(offset, _, len)| (offset, offset + len))
                .collect();
            assert_eq!(spans::without(&record.dirty_spans, &held), []);
            assert_eq!(spans::without(&held, &record.dirty_spans), []);
        }
        pages
    }

    #[test]
    fn a_landing_takes_whole_pages_of_what_was_asked_and_leaves_the_rest() {
        let mut dice = Dice(23);
        let mut parts = 0;
        for round in 0..3_000 {
            let base = 0x10_0000 + dice.roll(4) * LARGE;
            let frames = if round % 3 == 0 { 6 } else { 1_000 };
            let mut segments = Vec::new();
            let mut pages = Vec::new();
            let mut bytes = Vec::new();
            for page in 0..12 {
                if dice.roll(4) > 0 {
                    let start = page * LARGE;
                    segments.push((start, dice.roll(frames) * LARGE, LARGE));
                    pages.push((start, start + LARGE));
                    let from = start + dice.roll(LARGE - 1);
                    bytes.push((from, from + 1 + dice.roll(start + LARGE - from)));
                }
            }
            if pages.is_empty() {
                continue;
            }
            let index = DirtySsboIndex::default();
            index.insert_dirty_spans(base, 7, 1, &pages, &bytes, &segments);
            let (_, frame, _) = segments[0];
            index.try_record_overlays(&[(frame + LARGE - 2, &[1, 2])]);
            let before = contents(index.records().iter());

            let (_, wanted, _) =
                segments[usize::try_from(dice.roll(segments.len() as u64)).unwrap()];
            let asked = (wanted + dice.roll(LARGE), 1 + dice.roll(LARGE));
            let taken = index.take_overlapping_phys(&[asked]).records;
            let (part, rest) = (contents(&taken), contents(index.records().iter()));
            let mut both = part.clone();
            both.extend(rest.clone());
            assert_eq!(both.len(), part.len() + rest.len());
            assert_eq!(both, before);
            let on = |address: u64| address < asked.0 + asked.1 && asked.0 < address + LARGE;
            assert!(rest.values().all(|&(address, ..)| !on(address)));
            let shared = |&(address, ..): &(u64, _, _)| rest.values().any(|page| page.0 == address);
            assert!(!part.values().any(shared), "a page of memory in both");
            let distinct: BTreeSet<u64> = before.values().map(|page| page.0).collect();
            if distinct.len() == before.len() {
                let piece = |offset: &u64| (base + offset) / PIECE_BYTES;
                let asked: BTreeSet<u64> = (before.iter())
                    .filter(|(_, page)| on(page.0))
                    .map(|(offset, _)| piece(offset))
                    .collect();
                let there: BTreeSet<u64> = part.keys().map(piece).collect();
                assert_eq!(there, asked, "nothing that nobody asked for");
            }
            parts += u32::from(!rest.is_empty());
            let left = BTreeSet::from_iter(rest.values().map(|page| page.0));
            for address in distinct {
                let there = index.overlaps_phys(&[(address, LARGE)]);
                assert_eq!(there, left.contains(&address));
            }
            index.restore_records(taken);
            assert_eq!(contents(index.records().iter()), before);
        }
        assert!(parts > 1_000, "{parts}");
    }

    #[test]
    fn an_early_landing_of_a_part_leaves_the_rest() {
        let write = |segments: &[(u64, u64, u64)]| {
            let index = DirtySsboIndex::default();
            let all = [(0, 3 * LARGE)];
            index.insert_dirty_spans(0x10_0000, 7, 1, &all, &all, segments);
            index
        };
        let index = write(&[(0, 5 * LARGE, LARGE), (LARGE, 9 * LARGE, 2 * LARGE)]);
        let part = [(LARGE, 2 * LARGE)];
        let crate::maxwell_3d_sink::dirty_ssbo::EarlyLandTarget {
            entry_base: base,
            phys_segments: segments,
            ..
        } = index.begin_early_land(7, 1, &part, &part).unwrap();
        assert_eq!(
            (base, &segments[..]),
            (0x10_0000, &[(LARGE, 9 * LARGE, LARGE)][..])
        );
        index.finish_early_land(7, 1, &part, true);
        assert!(!index.lands_early(7));
        assert!(!index.overlaps_phys(&[(9 * LARGE, LARGE)]));
        assert!(!index.overlaps_va(0x10_0000 + LARGE, LARGE));
        assert!(!index.overlaps_exact_va(0x10_0000 + LARGE, LARGE));
        assert!(!index.overlaps_exact_phys(&[(9 * LARGE, LARGE)]));
        for page in [5, 10] {
            assert!(index.overlaps_exact_phys(&[(page * LARGE, LARGE)]));
        }
        // A write that was about to go on the pages that landed must register them again.
        let written_on = |pages| index.set_write_seq_if_early_landing(7, pages, 2).is_some();
        assert!(!written_on(part[0]));
        assert!(!written_on((0, 2 * LARGE)), "one of them is gone");
        assert!(index.begin_early_land(7, 1, &[(0, LARGE)], &[]).is_some());
        index.finish_early_land(7, 1, &[(0, LARGE)], false);
        assert!(written_on((0, LARGE)));
        assert!(index.begin_early_land(7, 1, &[(0, LARGE)], &[]).is_none());

        // Memory that is in the window twice lands as a whole, which an early copy does not have.
        let index = write(&[(0, 9 * LARGE, LARGE), (LARGE, 9 * LARGE, 2 * LARGE)]);
        assert!(index.begin_early_land(7, 1, &part, &part).is_none());
        assert!(!index.lands_early(7));
        assert!(
            index
                .begin_early_land(7, 1, &[(0, 3 * LARGE)], &[])
                .is_some()
        );
    }

    #[test]
    fn a_command_takes_the_whole_pages_that_it_writes_over_and_no_others() {
        use crate::maxwell_3d_sink::dirty_ssbo::enter_image_op_seq;
        let write = |segments: &[(u64, u64, u64)]| {
            let index = DirtySsboIndex::default();
            let (pages, bytes) = ([(0, 0x4000)], [(0x10, 0x3FF0)]);
            index.insert_dirty_spans_with_op(
                0x10_0000, 7, 1, &pages, &bytes, segments, true, 5, None,
            );
            index
        };
        let index = write(&[(0, 0x8000, 0x2000), (0x2000, 0x1_0000, 0x2000)]);
        // Two ranges make one page together, and the last one ends within a page.
        let written_over = [(0x9800, 0x800), (0x8800, 0x1000), (0x1_0000, 0x1800)];
        for earlier in [4, 5] {
            let _command = enter_image_op_seq(earlier);
            let taken = index.take_overwritten(&written_over);
            assert!(taken.records.is_empty(), "the buffer is written later");
        }
        let _command = enter_image_op_seq(6);
        assert!(
            index
                .take_overwritten(&[(0x8800, 0xFFF)])
                .records
                .is_empty()
        );
        let landings = index.land_gen();
        let taken = index.take_overwritten(&written_over);
        assert_ne!(
            index.land_gen(),
            landings,
            "whoever knew the buffer looks again"
        );
        assert_eq!(taken.records.len(), 1);
        assert_eq!(taken.records[0].dirty_spans(), [(0x1000, 0x3000)]);
        assert_eq!(taken.asked, [], "nobody reads them");
        drop(taken);
        for (page, stays) in [
            (0x8000, true),
            (0x9000, false),
            (0x1_0000, false),
            (0x1_1000, true),
        ] {
            assert_eq!(
                index.overlaps_exact_phys(&[(page, 0x1000)]),
                stays,
                "{page:#x}"
            );
        }

        let rest = [(0x8000, 0x1000), (0x1_1000, 0x1000)];
        assert_eq!(index.take_overwritten(&rest).records.len(), 1);
        assert_eq!(index.count(), 0);

        // A page of reports is no buffer, and the owner of its numbers brings them back.
        let reports = DirtySsboIndex::default();
        let id = crate::maxwell_3d::report_page_id(0);
        let page = [(0, 0x1000)];
        reports.insert_dirty_spans(0x10_0000, id, 1, &page, &page, &[(0, 0x8000, 0x1000)]);
        assert!(
            reports
                .take_overwritten(&[(0x8000, 0x1000)])
                .records
                .is_empty()
        );

        // Memory that is in the window twice stays, as a landing brings all of its places.
        let index = write(&[(0, 0x8000, 0x2000), (0x2000, 0x8000, 0x2000)]);
        assert!(
            index
                .take_overwritten(&[(0x8000, 0x1000)])
                .records
                .is_empty()
        );
        assert_eq!(index.count(), 1);
    }

    #[test]
    fn an_early_copy_does_not_land_what_somebody_else_took() {
        let index = DirtySsboIndex::default();
        let size = 2 * PIECE_BYTES;
        let all = [(0, size)];
        index.insert_dirty_spans(0, 7, 1, &all, &all, &[(0, 0, size)]);
        let taken = index.take_overlapping_phys(&[(0, 4)]);
        assert_eq!(taken.records[0].dirty_spans(), [(0, PIECE_BYTES)]);
        // The copy has the first piece as well, which the other landing brings.
        assert!(index.begin_early_land(7, 1, &all, &all).is_none());
        let rest = [(PIECE_BYTES, size)];
        assert!(index.begin_early_land(7, 1, &all, &rest).is_some());
    }

    #[test]
    fn a_piece_that_is_apart_in_memory_was_read_once() {
        let index = DirtySsboIndex::default();
        let all = [(0, 3 * LARGE)];
        let apart = [(0, 5 * LARGE, LARGE), (LARGE, 9 * LARGE, 2 * LARGE)];
        index.insert_dirty_spans(0, 7, 1, &all, &all, &apart);
        let (_, pieces) = (index.records())
            .take_for(7, &[(5 * LARGE, LARGE), (9 * LARGE, LARGE)])
            .unwrap();
        let asked: Vec<u64> = (0..2 * LARGE)
            .step_by(0x1000)
            .map(|at| at / PIECE_BYTES)
            .collect();
        assert_eq!(
            pieces,
            BTreeSet::from_iter(asked).into_iter().collect::<Vec<_>>()
        );
    }

    #[test]
    fn bytes_whose_pages_landed_are_new_to_memory_again() {
        let index = DirtySsboIndex::default();
        let all = [(0, 3 * LARGE)];
        let segments = [(0, 5 * LARGE, 3 * LARGE)];
        index.insert_dirty_spans(0, 7, 1, &all, &[(0, 4)], &segments);
        let first = [(0, LARGE)];
        index.begin_early_land(7, 1, &first, &first).unwrap();
        index.finish_early_land(7, 1, &first, true);
        // The pages of these bytes are not there, so they do not go in without them.
        assert!(index.add_exact_dirty_span(7, first[0], (0, 8)).is_none());
        let page = [(0, 5 * LARGE, LARGE)];
        let added = index.insert_dirty_spans(0, 7, 2, &first, &[(0, 8)], &page);
        assert_eq!(&*added.new_phys, [(5 * LARGE, 8)]);
        // Bytes that were in the record before the memory for them count as new too.
        let grown = {
            let mut records = index.records();
            records
                .extend(7, &[], &[(4 * LARGE, 4 * LARGE + 4)], &[])
                .unwrap();
            let late = [(4 * LARGE, 20 * LARGE, LARGE)];
            records
                .extend(7, &[(4 * LARGE, 5 * LARGE)], &[], &late)
                .unwrap()
        };
        assert_eq!(&*grown.new_phys, [(20 * LARGE, 4)]);
    }

    #[test]
    fn reading_a_whole_buffer_piece_by_piece_takes_few_landings() {
        const PIECES: u64 = 256;
        let index = DirtySsboIndex::default();
        let size = PIECES * PIECE_BYTES;
        let write = |seq| {
            index.insert_dirty_spans(0, 7, seq, &[(0, size)], &[(0, size)], &[(0, 0, size)]);
        };
        write(1);
        let mut landings = Vec::new();
        for piece in 0..PIECES {
            let taken = index.take_overlapping_phys(&[(piece * PIECE_BYTES, 4)]);
            if let [record] = &taken.records[..] {
                assert_eq!(taken.asked, [piece]);
                landings.push(record.dirty_spans.clone());
            }
        }
        assert_eq!(index.count(), 0);
        assert!(landings.len() <= 9, "{}", landings.len());
        assert_eq!(landings[0], [(0, PIECE_BYTES)]);

        // What the GPU writes later is not a further piece of the same read.
        write(2);
        for seq in 3..9 {
            let taken = index.take_overlapping_phys(&[(0, 4)]);
            assert_eq!(taken.records[0].dirty_spans, [(0, PIECE_BYTES)]);
            write(seq);
        }
    }

    #[test]
    fn exact_phys_overlaps_matches_bruteforce_and_avoids_single_seg_alloc() {
        let single = DirtySsboRecord::new(
            (0x2000, 1, 1),
            &[(0, 0x1000)],
            &[(0x10, 0x20), (0x100, 0x108)],
            &[(0, 0x5000, 0x1000)],
        );
        for query in [
            vec![(0x5000, 0x10)],
            vec![(0x5010, 1)],
            vec![(0x501f, 0x20)],
            vec![(0x5020, 0xe0)],
            vec![(0x50ff, 2)],
            vec![(0x5108, 0x100)],
            vec![(0x4ff0, 0x10), (0x5104, 1)],
        ] {
            let expected = single.exact_dirty_spans.iter().any(|&(s, e)| {
                query
                    .iter()
                    .any(|&(qs, ql)| qs < 0x5000 + e && 0x5000 + s < qs + ql)
            });
            assert_eq!(
                single.exact_phys_overlaps(&query),
                expected,
                "single query={query:?}"
            );
        }
        assert!(
            single.exact_phys_ranges.get().is_none(),
            "single-segment overlap check must not materialize exact_phys_ranges"
        );

        let multi = DirtySsboRecord::new(
            (0x2000, 2, 1),
            &[(0, 0x2000)],
            &[(0x10, 0x20), (0x1040, 0x1080)],
            &[(0, 0x8000, 0x1000), (0x1000, 0x3000, 0x1000)],
        );
        let expected_spans = [(0x8010u64, 0x8020u64), (0x3040u64, 0x3080u64)];
        for query in [
            vec![(0x3000, 0x40)],
            vec![(0x303f, 2)],
            vec![(0x3080, 0x10)],
            vec![(0x8015, 2)],
            vec![(0x8020, 0x10), (0x307f, 1)],
        ] {
            let expected = expected_spans
                .iter()
                .any(|&(s, e)| query.iter().any(|&(qs, ql)| qs < e && s < qs + ql));
            assert_eq!(
                multi.exact_phys_overlaps(&query),
                expected,
                "multi query={query:?}"
            );
        }
        assert!(multi.exact_phys_ranges.get().is_some());
    }

    #[test]
    fn overlay_runs_coalesce_interleaved_sequential_streams() {
        let mut runs = super::OverlayRuns::default();
        for (off, bytes) in [
            (0x000u64, [1u8, 2, 3, 4]),
            (0x100u64, [10u8, 11, 12, 13]),
            (0x004u64, [5u8, 6, 7, 8]),
            (0x104u64, [14u8, 15, 16, 17]),
            (0x008u64, [9u8, 10, 11, 12]),
            (0x108u64, [18u8, 19, 20, 21]),
        ] {
            if !runs.try_coalesce(off, &bytes, 64) {
                assert!(runs.push(off, &bytes));
            }
        }
        assert_eq!(runs.len(), 2);
        let pairs = runs.into_owned_pairs();
        assert_eq!(pairs.len(), 2);
        assert_eq!(pairs.first().map(|(o, _)| *o), Some(0x000));
        assert_eq!(
            pairs.first().map(|(_, b)| b.as_slice()),
            Some(&[1u8, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12][..])
        );
        assert_eq!(pairs.get(1).map(|(o, _)| *o), Some(0x100));
        assert_eq!(
            pairs.get(1).map(|(_, b)| b.as_slice()),
            Some(&[10u8, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21][..])
        );
    }
}
