//! Storage buffers the GPU wrote and the guest has not received yet.

use std::cell::Cell;
use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};

use super::dirty_records::{
    AddedReportPhys, DirtyRecords, DirtySsboRecord, MetaBoundsChange, OverlayRuns, PIECE_BYTES,
    Segment, SpanCover, WrittenBufferMeta,
};
use super::landings::WrittenBytes;
use super::lands_in_flight::{InFlightLand, LandsInFlight, TakenBuffer};
use super::ranges::effective_mapping_epochs;
use crate::maxwell_3d::{SsboPart, TexelWindow, is_report_page_id};
use crate::resident_surfaces::{ChunkBloom, DirtySurfaceIndex, FxHashMap, normalize_phys_ranges};
use crate::spans;
use viberden_gpu_core::maxwell::GpuMemoryBus;
use viberden_types::{ByteLen, GpuVAddr};

/// Cache entry, physical segments, and overlay masks on early land (`docs/architecture.md` §5.4 Rule 3).
#[derive(Debug, PartialEq, Eq)]
pub(super) struct EarlyLandTarget {
    pub(super) entry_base: u64,
    pub(super) phys_segments: Arc<[Segment]>,
    /// Unapplied overlays with `start_op <= P` (discard GPU bytes; RAM already has newer value).
    pub(super) masked_overlays: Vec<(u64, u64)>,
    /// Overlays with `start_op > P` (route GPU bytes into `UndoJournal::patch_first_after(P, ...)`).
    pub(super) gt_overlays: Vec<(u64, u64)>,
    /// `true` when `cutoff_op_seq` is set and the record still has writes with `last_op_seq > P`.
    pub(super) keep_producer: bool,
}

/// Request descriptor for [`DirtySsboIndex::begin_early_land_batch`].
pub(super) struct EarlyLandRequest<'a> {
    pub(super) content_id: u64,
    pub(super) expected_write_seq: u64,
    pub(super) part: &'a [(u64, u64)],
    pub(super) copied: &'a [(u64, u64)],
    pub(super) applied_overlay_patch_seq: u64,
    pub(super) cutoff_op_seq: Option<u64>,
}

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
    /// Where all its bytes are, while an early copy of some of them comes to memory.
    pub(super) landing: Option<Arc<[(u64, u64)]>>,
    /// The generation of the index before this and from now on.
    #[cfg_attr(
        not(test),
        expect(dead_code, reason = "kept for mutation_gen contract tests")
    )]
    pub(super) index_gens: (u64, u64),
    /// Invalidation generation (only bumped on removals/clears/early-land start, not span additions).
    #[cfg_attr(
        not(test),
        expect(dead_code, reason = "kept for invalidation generation tests")
    )]
    pub(super) inval_gen: u64,
    /// Shared atomic `last_op_seq` handle for lock-free Data-phase advancement on repeated writes.
    pub(super) last_op_seq: Arc<AtomicU64>,
    /// Per-record invalidation handle + expected snapshot so `DataStage` caches survive unrelated
    /// early landings and can lock-free advance `write_seq` via Dekker pairing.
    pub(super) record_gen: Arc<AtomicU64>,
    pub(super) record_gen_val: u64,
    pub(super) write_seq: Arc<AtomicU64>,
    pub(super) written_frame: Arc<AtomicU64>,
}

/// What a report added to the record of its page.
pub(super) struct AddedReport {
    /// Whether this call created the page record (requiring initial `HostMemory` registration).
    pub(super) is_new_record: bool,
    /// Whether this new report page is eligible for whole-page registration in `HostMemory`.
    pub(super) allow_whole_page: bool,
    /// Whether this existing report page is currently registered whole-page in `HostMemory`.
    pub(super) whole_page_registered: bool,
    /// Newly added byte-exact physical ranges (stack-allocated on monotonic sub-report appends).
    pub(super) new_phys: AddedReportPhys,
    /// Whether an async early landing is currently active on this report page.
    pub(super) early_landing: bool,
    /// [`AddedSpans::landing`] (populated only for non-whole-page records).
    pub(super) landing: Option<Arc<[(u64, u64)]>>,
    /// Lock-free Dekker handles populated for `whole_page_registered` records (and new records
    /// eligible for whole-page registration) so repeated sub-reports on already-covered slots skip
    /// locking `DirtySsboIndex::records`.
    pub(super) lockfree_handles: Option<(Arc<AtomicU64>, u64, Arc<AtomicU64>, Arc<AtomicU64>)>,
}

/// Result of advancing a dirty SSBO record's `write_seq`.
pub(super) enum EarlyLandWriteSeqStatus {
    /// No early landing is in flight; `HostMemory` pages are already armed.
    Updated,
    /// An async early landing is currently committing; caller must synchronize `HostMemory`.
    EarlyLandingActive(Arc<[(u64, u64)]>),
}

/// Clips sorted `(va_offset, seg_paddr, seg_len)` segments against sorted disjoint `[s, e)`
/// byte spans and returns normalized `(paddr, len)` physical ranges.
pub(super) fn clip_segments_to_spans(
    phys_segments: &[Segment],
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

/// Takes the bytes from `start` to `end` out of `overlays`.
fn cut_overlays(overlays: &mut OverlayRuns, (start, end): (u64, u64)) {
    overlays.cut((start, end));
}

/// Guest pages are tracked in this size.
pub(super) const REPORT_PAGE_BYTES: u64 = 0x1000;

const MAX_PENDING_SSBO_OVERLAYS: usize = 16_384;
const MAX_COALESCED_SSBO_OVERLAY_BYTES: usize = 65_536;
const OVERLAY_HISTORY_TRIGGER_HITS: u32 = 8;
const OVERLAY_STALE_FRAME_LAND_HITS: u32 = 16;

/// Subtracts sorted disjoint `[s, e)` spans from an owned `(offset, Vec<u8>)` GPU diff span list.
/// When `patch_fn` is `Some`, overlapping sub-slices are passed to `patch_fn(offset, slice)` first.
#[expect(
    clippy::type_complexity,
    reason = "spelled out where it is used, and nowhere else"
)]
fn filter_owned_spans(
    spans: Vec<(usize, Vec<u8>)>,
    excluded: &[(u64, u64)],
    mut patch_fn: Option<&mut dyn FnMut(u64, &[u8])>,
) -> Vec<(usize, Vec<u8>)> {
    if excluded.is_empty() || spans.is_empty() {
        return spans;
    }
    let mut out = Vec::with_capacity(spans.len());
    for (off, bytes) in spans {
        if bytes.is_empty() {
            continue;
        }
        let mut cur = off as u64;
        let end = cur.saturating_add(bytes.len() as u64);
        let first = excluded.partition_point(|&(_, e)| e <= cur);
        for &(ex_s, ex_e) in excluded.get(first..).unwrap_or(&[]) {
            if ex_s >= end {
                break;
            }
            if ex_s > cur {
                let s_rel = usize::try_from(cur.saturating_sub(off as u64)).unwrap_or(0);
                let e_rel = usize::try_from(ex_s.saturating_sub(off as u64)).unwrap_or(0);
                if let (Ok(abs), Some(slice)) = (usize::try_from(cur), bytes.get(s_rel..e_rel))
                    && !slice.is_empty()
                {
                    out.push((abs, slice.to_vec()));
                }
            }
            let ov_s = cur.max(ex_s);
            let ov_e = end.min(ex_e);
            if ov_s < ov_e
                && let Some(cb) = patch_fn.as_deref_mut()
            {
                let s_rel = usize::try_from(ov_s.saturating_sub(off as u64)).unwrap_or(0);
                let e_rel = usize::try_from(ov_e.saturating_sub(off as u64)).unwrap_or(0);
                if let Some(slice) = bytes.get(s_rel..e_rel) {
                    cb(ov_s, slice);
                }
            }
            cur = cur.max(ex_e);
            if cur >= end {
                break;
            }
        }
        if cur < end {
            let s_rel = usize::try_from(cur.saturating_sub(off as u64)).unwrap_or(0);
            if let (Ok(abs), Some(slice)) = (usize::try_from(cur), bytes.get(s_rel..))
                && !slice.is_empty()
            {
                out.push((abs, slice.to_vec()));
            }
        }
    }
    out
}

/// Translates `(entry_off, slice)` through `segments` and invokes `f(paddr, sub_slice)`.
/// Handles both contiguous segments and sparse segments separated by unmapped VA gaps.
pub(super) fn for_each_segment_slice(
    segments: &[Segment],
    entry_off: u64,
    data: &[u8],
    mut f: impl FnMut(u64, &[u8]),
) {
    if data.is_empty() || segments.is_empty() {
        return;
    }
    let data_end = entry_off.saturating_add(data.len() as u64);
    let is_sorted = segments.windows(2).all(|w| w[0].0 <= w[1].0);
    let start_idx = if is_sorted && segments.len() > 8 {
        segments.partition_point(|&(s, _, l)| s.saturating_add(l) <= entry_off)
    } else {
        0
    };
    for &(seg_start, seg_pa, seg_len) in segments.get(start_idx..).unwrap_or(segments) {
        if is_sorted && seg_start >= data_end {
            break;
        }
        let seg_end = seg_start.saturating_add(seg_len);
        let lo = entry_off.max(seg_start);
        let hi = data_end.min(seg_end);
        if lo < hi {
            let rel_start = usize::try_from(lo.saturating_sub(entry_off)).unwrap_or(usize::MAX);
            let rel_end = usize::try_from(hi.saturating_sub(entry_off)).unwrap_or(usize::MAX);
            if let Some(sub) = data.get(rel_start..rel_end) {
                f(seg_pa.saturating_add(lo.saturating_sub(seg_start)), sub);
            }
        }
    }
}

/// Sequential-mode overlay merge (appends unapplied overlays on top of GPU spans).
pub(super) fn merge_record_overlays(
    mut spans: Vec<(usize, Vec<u8>)>,
    rec: &DirtySsboRecord,
    applied_overlay_patch_seq: u64,
) -> Vec<(usize, Vec<u8>)> {
    if !rec.has_undelivered_overlays() {
        return spans;
    }
    spans.reserve(rec.total_overlay_runs());
    for (patch_seq, runs) in &rec.in_flight_overlays {
        if *patch_seq <= applied_overlay_patch_seq {
            continue;
        }
        for (off, bytes) in runs.iter() {
            if !bytes.is_empty()
                && let Ok(off_usize) = usize::try_from(off)
            {
                spans.push((off_usize, bytes.to_vec()));
            }
        }
    }
    for (off, bytes) in rec.pending_overlays.iter() {
        if !bytes.is_empty()
            && let Ok(off_usize) = usize::try_from(off)
        {
            spans.push((off_usize, bytes.to_vec()));
        }
    }
    spans
}

/// Split-mode Rule 3 overlay merge at landing position `cutoff_op_seq` (`P`):
/// - unapplied overlays with `start_op <= P`: GPU bytes discarded (RAM keeps newer value);
/// - overlays with `start_op > P`: GPU bytes routed to `undo_journal.patch_first_after(P, ...)`
///   and excluded from RAM writes;
/// - remaining GPU bytes: returned to write to RAM normally.
pub(super) fn merge_record_overlays_at(
    spans: Vec<(usize, Vec<u8>)>,
    rec: &DirtySsboRecord,
    applied_overlay_patch_seq: u64,
    cutoff_op_seq: Option<u64>,
    undo_journal: Option<&super::undo_journal::UndoJournal>,
) -> Vec<(usize, Vec<u8>)> {
    let Some(cutoff) = cutoff_op_seq else {
        return merge_record_overlays(spans, rec, applied_overlay_patch_seq);
    };
    if !rec.has_undelivered_overlays() {
        return spans;
    }
    let (discard_le, gt_only) = rec.classify_overlays_at(applied_overlay_patch_seq, Some(cutoff));
    let spans = filter_owned_spans(spans, &discard_le, None);
    if gt_only.is_empty() {
        return spans;
    }
    let segs = rec.phys_segments();
    let mut patch_cb = |entry_off: u64, slice: &[u8]| {
        if let Some(j) = undo_journal {
            for_each_segment_slice(segs, entry_off, slice, |pa, sub| {
                j.patch_first_after(cutoff, pa, sub);
            });
        }
    };
    filter_owned_spans(spans, &gt_only, Some(&mut patch_cb))
}

/// Shared lock-free-checked index of GPU-dirty writable resident SSBOs whose latest bytes live on
/// the Vulkan worker and must be landed before overlapping bus reads/writes or CPU resume.
/// Producer `image_id` namespace for GPU-dirty resident SSBOs (high generation bit keeps it
/// strictly disjoint from [`ResidentSurfaceTable`] image IDs).
#[must_use]
pub(super) const fn ssbo_producer_id(content_id: u64) -> u64 {
    (0x8000_0000u64 << 32) | (content_id & 0xFFFF_FFFF)
}

const READ_HISTORY_INITIAL_LEASE_SUBMITS: u64 = 256;
const READ_HISTORY_MAX_LEASE_SUBMITS: u64 = 4096;
const READ_HISTORY_PROBE_WINDOW_SUBMITS: u64 = 16;

#[derive(Debug, Clone, Copy)]
struct ReadHistoryLease {
    lease_submits: u64,
    probe_at_submit: u64,
    probe_started_at: u64,
}

thread_local! {
    /// Active `ImageStage` command `op_seq` (`P`, `0` = inactive) on the current thread
    /// (`docs/architecture.md` §5.4 Rule 4). While non-zero, overlapping SSBO landings skip
    /// records with `first_op_seq >= P` and keep the `HostMemory` producer armed when
    /// `first_op_seq < P && last_op_seq >= P`.
    static CURRENT_IMAGE_OP_SEQ: Cell<u64> = const { Cell::new(0) };
    /// Active `DataStage` write `op_seq` (`S`, `0` = inactive) on the current thread
    /// (`docs/architecture.md` §5.4 Rule 3). Overlays recorded while non-zero stamp `start_op = S`.
    static CURRENT_DATA_OP_SEQ: Cell<u64> = const { Cell::new(0) };
    /// Whether this thread reads for a [`SpeculativeRead`].
    static IS_SPECULATIVE_READ: Cell<bool> = const { Cell::new(false) };
}

/// While it lives, what this thread reads of buffers that only the GPU has does not make
/// `readback_eager=history` copy them back early: nobody knows whether the bytes are of any use.
#[derive(Debug)]
pub(super) struct SpeculativeRead {
    was_one: bool,
}

impl SpeculativeRead {
    #[must_use]
    pub(super) fn enter() -> Self {
        let was_one = IS_SPECULATIVE_READ.with(|c| c.replace(true));
        Self { was_one }
    }

    pub(super) fn is_active() -> bool {
        IS_SPECULATIVE_READ.with(Cell::get)
    }
}

impl Drop for SpeculativeRead {
    fn drop(&mut self) {
        IS_SPECULATIVE_READ.with(|c| c.set(self.was_one));
    }
}

/// RAII guard binding the current thread's `DataStage` small write `op_seq` (`S`) so overlays
/// recorded into `DirtySsboRecord::pending_overlays` carry their exact `start_op`.
#[derive(Debug)]
pub struct DataOpSeqGuard {
    prev: u64,
}

impl DataOpSeqGuard {
    #[inline]
    #[must_use]
    pub fn enter(op_seq: u64) -> Self {
        let prev = CURRENT_DATA_OP_SEQ.with(|c| c.replace(op_seq));
        Self { prev }
    }
}

impl Drop for DataOpSeqGuard {
    #[inline]
    fn drop(&mut self) {
        CURRENT_DATA_OP_SEQ.with(|c| c.set(self.prev));
    }
}

/// Binds `op_seq` as the current thread's `DataStage` small-write sequence (`S`).
#[inline]
#[must_use]
pub fn enter_data_op_seq(op_seq: u64) -> DataOpSeqGuard {
    DataOpSeqGuard::enter(op_seq)
}

#[inline]
fn current_data_op_seq() -> u64 {
    CURRENT_DATA_OP_SEQ.with(Cell::get)
}

/// RAII guard binding the current thread's `ImageStage` command `op_seq` (`P`) for Rule 4
/// self-landing prevention.
#[derive(Debug)]
pub struct ImageOpSeqGuard {
    prev: u64,
}

impl ImageOpSeqGuard {
    #[inline]
    #[must_use]
    pub fn enter(op_seq: u64) -> Self {
        let prev = CURRENT_IMAGE_OP_SEQ.with(|c| c.replace(op_seq));
        Self { prev }
    }
}

impl Drop for ImageOpSeqGuard {
    #[inline]
    fn drop(&mut self) {
        CURRENT_IMAGE_OP_SEQ.with(|c| c.set(self.prev));
    }
}

/// Binds `op_seq` as the current thread's `ImageStage` command sequence (`P`).
#[inline]
#[must_use]
pub fn enter_image_op_seq(op_seq: u64) -> ImageOpSeqGuard {
    ImageOpSeqGuard::enter(op_seq)
}

#[inline]
pub(super) fn current_image_op_seq() -> Option<u64> {
    let op = CURRENT_IMAGE_OP_SEQ.with(Cell::get);
    (op != 0).then_some(op)
}

/// Records taken out of the index, plus the landing that keeps other threads off their bytes.
/// Keep `in_flight` until the bytes are in guest RAM or the records are restored.
#[derive(Default)]
pub(super) struct TakenSsbos {
    pub(super) records: Vec<DirtySsboRecord>,
    /// Parallel to `records`: `true` when the record stayed in `DirtySsboIndex` for `op >= P`
    /// and the caller must write pre-`P` bytes without disarming the `HostMemory` producer.
    pub(super) keep_producer: Vec<bool>,
    /// The numbers of the pieces that somebody asked for, which are fewer than those taken.
    pub(super) asked: Vec<u64>,
    pub(super) in_flight: Option<InFlightLand>,
}

impl TakenSsbos {
    fn add(&mut self, record: DirtySsboRecord, pieces: Vec<u64>, keep_producer: bool) {
        // Pages of reports come back early without anybody having asked for them.
        if !is_report_page_id(record.content_id) {
            self.asked.extend(pieces);
        }
        self.records.push(record);
        self.keep_producer.push(keep_producer);
    }

    /// What the worker brings for them.
    pub(super) fn parts(&self) -> Vec<SsboPart> {
        let part = |record: &DirtySsboRecord| SsboPart {
            content_id: record.content_id,
            spans: record.dirty_spans().to_vec(),
        };
        self.records.iter().map(part).collect()
    }

    /// Early-copy descriptors preserving each record's live Puller `write_seq`.
    pub(super) fn early_copies(&self) -> Vec<crate::maxwell_3d::EarlyCopy> {
        self.records
            .iter()
            .map(|record| crate::maxwell_3d::EarlyCopy {
                part: SsboPart {
                    content_id: record.content_id,
                    spans: record.dirty_spans().to_vec(),
                },
                write_seq: record.write_seq(),
            })
            .collect()
    }

    /// What the GPU may have written to these buffers, `None` if there is none.
    pub(super) fn written(&self) -> Option<WrittenBytes> {
        let written = self.records.iter().map(|record| WrittenBytes {
            bytes: record.written_bytes(),
            reports: is_report_page_id(record.content_id),
        });
        written.reduce(|all, record| WrittenBytes {
            bytes: all.bytes.saturating_add(record.bytes),
            reports: all.reports || record.reports,
        })
    }
}

/// Why a whole-page `ZPass` report was narrowed down to byte-exact tracking.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ZPassNarrowReason {
    Write,
    Watch,
    Producer,
}

pub(crate) struct DirtySsboIndex {
    pub(super) count: AtomicU64,
    /// Bumped on every insertion, span growth, report addition, removal/landing, restore, or clear.
    pub(super) mutation_gen: AtomicU64,
    /// Bumped whenever dirty 4 KiB page membership or non-whole-page exact spans change, but NOT
    /// when a `whole_page_registered` ZPass sub-report extends within its already-registered page.
    pub(super) dirty_pages_gen: AtomicU64,
    /// Monotonic counter bumped only when non-report SSBO dirty pages change (or a ZPass report
    /// overlaps an existing non-report entry VA), so `try_bind_dirty_ssbo_as_vb` memos survive
    /// hundreds of thousands of disjoint ZPass reports.
    pub(super) non_report_dirty_pages_gen: AtomicU64,
    /// Bumped ONLY on removals/landings (`publish`), early-land start (`begin_early_land`),
    /// restores, or clears — never on monotonic span/report additions (`insert_dirty_spans`,
    /// `grow`, `try_insert_report`). Safe for `local_dirty_ssbo_spans` (monotonic subset) and
    /// `SsboContentCache::last_validated_fast` (which independently includes
    /// `non_inline_write_epoch` — or `global_write_epoch` when `non_inline` is unavailable —
    /// and `armed_invalidation_epoch`, both bumped by `HostMemory` whenever any GPU producer
    /// registers new bytes).
    pub(super) inval_gen: AtomicU64,
    /// Like [`Self::inval_gen`], but bumped ONLY when a non-report SSBO record is removed/landed,
    /// restored, cleared, or begins an early landing. Keeps `DataStage::local_dirty_ssbo_spans`
    /// (which tracks only non-report SSBOs) from being wiped by `ZPass` report early landings.
    pub(super) non_report_inval_gen: AtomicU64,
    /// Monotonic generation bumped only when SSBO records are landed, removed, cleared, or synced
    /// to host (not on unrelated dirty span or `ZPass` report insertions).
    pub(super) land_gen: AtomicU64,
    whole_page_report_count: AtomicU64,
    whole_page_min: AtomicU64,
    whole_page_max: AtomicU64,
    /// Conservative physical bbox covering ALL active `ZPass` report pages (both whole-page and
    /// exact-byte records) so `verify_constants_ahead_batch` can decouple from ZPass report churn.
    report_phys_min: AtomicU64,
    report_phys_max: AtomicU64,
    /// Conservative GPU VA bbox covering ALL active `ZPass` report pages so `StageTexBankMemo` and
    /// `DescriptorPoolCache::tsc_l0` can survive disjoint `ZPass` report churn without locking.
    report_va_min: AtomicU64,
    report_va_max: AtomicU64,
    phys_bbox_min: AtomicU64,
    phys_bbox_max: AtomicU64,
    pub(super) va_bbox_min: AtomicU64,
    pub(super) va_bbox_max: AtomicU64,
    pa_bloom: ChunkBloom,
    pub(super) va_bloom: ChunkBloom,
    /// Lock-free filter covering full `[entry_base, entry_base + written_meta.entry_len)` windows
    /// for non-report records, enabling O(1) fast-reject in `lookup_written_buffer_window`.
    entry_va_bbox_min: AtomicU64,
    entry_va_bbox_max: AtomicU64,
    entry_va_bloom: ChunkBloom,
    pub(super) bus_lands: AtomicU64,
    pub(super) host_lands: AtomicU64,
    pub(super) has_pending_syncs: AtomicBool,
    pub(super) has_pending_overlays: AtomicBool,
    /// Exact single `content_id` with pending CPU overlays (`0` = empty, `u64::MAX` = multiple or
    /// reserved CID), eliminating 64-bit bloom false positives when one dirty SSBO holds overlays.
    pending_overlay_single_cid: AtomicU64,
    /// 256-bit 2-hash bloom filter of `content_id`s with pending overlays (used when `>= 2` CIDs
    /// simultaneously hold pending overlays).
    pending_overlay_bloom: [AtomicU64; 4],
    /// Exact count of undelivered overlay runs (`pending_overlays` + `in_flight_overlays`) across
    /// all records, enabling O(1) capacity checks and O(1) fast exit in `drop_overlays_of_others`.
    undelivered_overlay_runs: AtomicUsize,
    /// Global monotonic sequence number allocated for each taken overlay `Patch` batch across the
    /// lifetime of this index (starts at 1; never resets when a record is landed and re-created).
    next_overlay_patch_seq: AtomicU64,
    has_read_history: AtomicBool,
    read_history_gen: AtomicU64,
    current_submit_seq: AtomicU64,
    last_present_submit_seq: AtomicU64,
    observed_submits_per_frame: AtomicU64,
    frame_seq: AtomicU64,
    /// Shown frames that the GPU still draws: `frame_seq` after each, and the fence that ends it.
    frames_on_gpu: Mutex<VecDeque<(u64, u64)>>,
    /// The GPU is done with everything written before `frame_seq` became this.
    frames_done: AtomicU64,
    next_probe_submit: AtomicU64,
    overlay_hits: AtomicU64,
    pub(super) overlay_fallbacks: AtomicU64,
    /// Counts `begin_early_land_batch` rejections where `pending_overlays` was already empty
    /// (`take_overlays_for` ran) but `VulkanWorker` had not yet acknowledged applying the `Patch`.
    early_land_blocked_in_flight_overlay: AtomicU64,
    pub(super) zpass_narrowed: AtomicU64,
    zpass_narrow_write: AtomicU64,
    zpass_narrow_watch: AtomicU64,
    zpass_narrow_prod: AtomicU64,
    records: Mutex<DirtyRecords>,
    /// Records taken by a landing that has not written guest RAM yet.
    in_flight: Arc<LandsInFlight>,
    /// Start, buffer, and landed 2 MiB physical regions (empty = full reset) of windows whose
    /// writes came to memory.
    #[expect(
        clippy::type_complexity,
        reason = "spelled out where it is used, and nowhere else"
    )]
    pending_host_syncs: Mutex<
        Vec<(
            u64,
            u64,
            Vec<usize>,
            Vec<viberden_types::PageIndex>,
            Vec<(
                viberden_types::PageIndex,
                viberden_types::ContentEpoch,
                viberden_types::ContentEpoch,
            )>,
        )>,
    >,
    /// By the number of the piece (`PIECE_BYTES`), in the memory of the GPU.
    read_history_leases: Mutex<FxHashMap<u64, ReadHistoryLease>>,
}

impl Default for DirtySsboIndex {
    fn default() -> Self {
        Self {
            count: AtomicU64::new(0),
            mutation_gen: AtomicU64::new(1),
            dirty_pages_gen: AtomicU64::new(1),
            non_report_dirty_pages_gen: AtomicU64::new(1),
            inval_gen: AtomicU64::new(1),
            non_report_inval_gen: AtomicU64::new(1),
            land_gen: AtomicU64::new(1),
            whole_page_report_count: AtomicU64::new(0),
            whole_page_min: AtomicU64::new(u64::MAX),
            whole_page_max: AtomicU64::new(0),
            report_phys_min: AtomicU64::new(u64::MAX),
            report_phys_max: AtomicU64::new(0),
            report_va_min: AtomicU64::new(u64::MAX),
            report_va_max: AtomicU64::new(0),
            phys_bbox_min: AtomicU64::new(u64::MAX),
            phys_bbox_max: AtomicU64::new(0),
            va_bbox_min: AtomicU64::new(u64::MAX),
            va_bbox_max: AtomicU64::new(0),
            pa_bloom: ChunkBloom::default(),
            va_bloom: ChunkBloom::default(),
            entry_va_bbox_min: AtomicU64::new(u64::MAX),
            entry_va_bbox_max: AtomicU64::new(0),
            entry_va_bloom: ChunkBloom::default(),
            bus_lands: AtomicU64::new(0),
            host_lands: AtomicU64::new(0),
            has_pending_syncs: AtomicBool::new(false),
            has_pending_overlays: AtomicBool::new(false),
            pending_overlay_single_cid: AtomicU64::new(0),
            pending_overlay_bloom: [
                AtomicU64::new(0),
                AtomicU64::new(0),
                AtomicU64::new(0),
                AtomicU64::new(0),
            ],
            undelivered_overlay_runs: AtomicUsize::new(0),
            next_overlay_patch_seq: AtomicU64::new(1),
            has_read_history: AtomicBool::new(false),
            read_history_gen: AtomicU64::new(1),
            current_submit_seq: AtomicU64::new(0),
            last_present_submit_seq: AtomicU64::new(0),
            observed_submits_per_frame: AtomicU64::new(8),
            frame_seq: AtomicU64::new(0),
            frames_on_gpu: Mutex::new(VecDeque::new()),
            frames_done: AtomicU64::new(0),
            next_probe_submit: AtomicU64::new(u64::MAX),
            overlay_hits: AtomicU64::new(0),
            overlay_fallbacks: AtomicU64::new(0),
            early_land_blocked_in_flight_overlay: AtomicU64::new(0),
            zpass_narrowed: AtomicU64::new(0),
            zpass_narrow_write: AtomicU64::new(0),
            zpass_narrow_watch: AtomicU64::new(0),
            zpass_narrow_prod: AtomicU64::new(0),
            records: Mutex::default(),
            in_flight: Arc::default(),
            pending_host_syncs: Mutex::new(Vec::new()),
            read_history_leases: Mutex::new(FxHashMap::default()),
        }
    }
}

#[cfg(test)]
impl DirtySsboIndex {
    pub(super) fn lands_early(&self, content_id: u64) -> bool {
        (self.records().get(content_id)).is_some_and(DirtySsboRecord::lands_early)
    }
}

/// Classification of a physical range query against [`DirtySsboIndex`] for non-blocking render
/// condition reads, computed under at most one `records()` mutex acquisition.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ReportPhysOverlap {
    /// Neither an in-flight landing nor any exact written SSBO/report span overlaps the range.
    None,
    /// Only one or more active GPU `ZPass` report spans (with no undelivered CPU overlays) overlap.
    ReportOnly,
    /// An in-flight landing, a non-report dirty SSBO, or a report page with undelivered overlays overlaps.
    NonReportOrInFlight,
}

impl DirtySsboIndex {
    pub(super) fn land_gen(&self) -> u64 {
        self.land_gen.load(Ordering::Acquire)
    }

    pub(super) fn records(&self) -> MutexGuard<'_, DirtyRecords> {
        self.records.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// Tells the checks that take no lock what `records` holds, after some left or came back.
    fn publish(&self, records: &DirtyRecords) {
        self.publish_inner(records, true);
    }

    /// Like [`Self::publish`], skipping `non_report_inval_gen` and `entry_va_bounds` rebuilds when
    /// only `ZPass` report pages changed (report pages never enter `local_dirty_ssbo_spans` or
    /// `entry_va_bloom`).
    fn publish_inner(&self, records: &DirtyRecords, affect_non_report: bool) {
        self.mutation_gen.fetch_add(1, Ordering::Release);
        self.dirty_pages_gen.fetch_add(1, Ordering::Release);
        self.inval_gen.fetch_add(1, Ordering::Release);
        if affect_non_report {
            self.non_report_dirty_pages_gen
                .fetch_add(1, Ordering::Release);
            self.non_report_inval_gen.fetch_add(1, Ordering::Release);
        }
        self.publish_whole_page_bounds(records, false);
        for (index, bloom, first, last) in [
            (
                records.pages(),
                &self.pa_bloom,
                &self.phys_bbox_min,
                &self.phys_bbox_max,
            ),
            (
                records.pages_va(),
                &self.va_bloom,
                &self.va_bbox_min,
                &self.va_bbox_max,
            ),
        ] {
            // Single diff-stored rebuild BEFORE publishing widened bounds/count so live bits
            // stay set across old and new words and unchanged cache lines stay Shared.
            bloom.rebuild_from_ranges(index.covered());
            let (start, end) = index.bounds();
            first.store(start, Ordering::Release);
            last.store(end, Ordering::Release);
        }
        if affect_non_report {
            self.publish_entry_va_bounds(records);
        }
        self.count.store(records.len() as u64, Ordering::Release);
        self.publish_overlays(records);
    }

    /// Rebuilds the lock-free entry-VA bbox and bloom covering full `[entry_base, entry_base + entry_len)`
    /// windows of all non-report records that carry `written_meta` without heap allocation.
    fn publish_entry_va_bounds(&self, records: &DirtyRecords) {
        let mut min_va = u64::MAX;
        let mut max_va = 0_u64;
        self.entry_va_bloom
            .rebuild_from_ranges(records.iter().filter_map(|rec| {
                if is_report_page_id(rec.content_id) {
                    return None;
                }
                let len = rec.written_meta.as_ref().map_or(0, |m| m.entry_len);
                if len == 0 {
                    return None;
                }
                let start = rec.entry_base;
                let end = start.saturating_add(len);
                min_va = min_va.min(start);
                max_va = max_va.max(end);
                Some((start, len))
            }));
        self.entry_va_bbox_min.store(min_va, Ordering::Release);
        self.entry_va_bbox_max.store(max_va, Ordering::Release);
    }

    #[inline]
    fn apply_meta_bounds_change(
        &self,
        records: &DirtyRecords,
        content_id: u64,
        entry_base: u64,
        change: MetaBoundsChange,
    ) {
        match change {
            MetaBoundsChange::Unchanged => {}
            MetaBoundsChange::Widened(new_len) => {
                if !is_report_page_id(content_id) {
                    self.widen_entry_va_bounds(entry_base, new_len);
                }
            }
            MetaBoundsChange::Shrunk => {
                self.publish_entry_va_bounds(records);
            }
        }
    }

    #[inline]
    fn widen_entry_va_bounds(&self, entry_base: u64, entry_len: u64) {
        if entry_len > 0 {
            self.entry_va_bloom.insert_range(entry_base, entry_len);
            self.entry_va_bbox_min
                .fetch_min(entry_base, Ordering::AcqRel);
            self.entry_va_bbox_max
                .fetch_max(entry_base.saturating_add(entry_len), Ordering::AcqRel);
        }
    }

    /// Lock-free conservative check whether `[va, va + len)` may overlap any non-report dirty SSBO
    /// entry's full VA window.
    #[inline]
    pub(super) fn may_overlap_entry_va_lockfree(&self, va: u64, len: u64) -> bool {
        len > 0
            && self.count.load(Ordering::Acquire) != 0
            && va < self.entry_va_bbox_max.load(Ordering::Acquire)
            && self.entry_va_bbox_min.load(Ordering::Acquire) < va.saturating_add(len)
            && self.entry_va_bloom.may_overlap_range(va, len)
    }

    const OVERLAY_SINGLE_NONE: u64 = 0;
    const OVERLAY_SINGLE_MULTI: u64 = u64::MAX;

    #[inline]
    const fn overlay_bloom_pos(content_id: u64) -> ((usize, u64), (usize, u64)) {
        let b1 = (content_id as usize) & 255;
        let b2 = ((content_id.wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 56) as usize) & 255;
        ((b1 >> 6, 1_u64 << (b1 & 63)), (b2 >> 6, 1_u64 << (b2 & 63)))
    }

    /// Marks `content_id` as having pending CPU overlays (caller MUST hold `self.records`).
    #[inline]
    fn mark_pending_overlay_cid(&self, content_id: u64) {
        let ((w1, m1), (w2, m2)) = Self::overlay_bloom_pos(content_id);
        self.pending_overlay_bloom[w1].fetch_or(m1, Ordering::Release);
        self.pending_overlay_bloom[w2].fetch_or(m2, Ordering::Release);
        let prev = self.pending_overlay_single_cid.load(Ordering::Relaxed);
        let next = if content_id == Self::OVERLAY_SINGLE_NONE
            || content_id == Self::OVERLAY_SINGLE_MULTI
        {
            Self::OVERLAY_SINGLE_MULTI
        } else if prev == Self::OVERLAY_SINGLE_NONE || prev == content_id {
            content_id
        } else {
            Self::OVERLAY_SINGLE_MULTI
        };
        if next != prev {
            self.pending_overlay_single_cid
                .store(next, Ordering::Release);
        }
    }

    #[inline]
    fn adjust_undelivered_overlay_runs(&self, before: usize, after: usize) {
        if after > before {
            self.undelivered_overlay_runs
                .fetch_add(after.saturating_sub(before), Ordering::Release);
        } else if before > after {
            self.undelivered_overlay_runs
                .fetch_sub(before.saturating_sub(after), Ordering::Release);
        }
    }

    #[inline]
    fn debug_assert_undelivered_runs(&self, records: &DirtyRecords) {
        #[cfg(debug_assertions)]
        {
            let expected: usize = records
                .iter()
                .map(DirtySsboRecord::total_overlay_runs)
                .sum();
            debug_assert_eq!(
                self.undelivered_overlay_runs.load(Ordering::Relaxed),
                expected,
                "undelivered_overlay_runs drifted from DirtyRecords"
            );
        }
        #[cfg(not(debug_assertions))]
        let _ = records;
    }

    /// After overlays were taken or records changed structurally. Those that are added update the
    /// flag, bit, and `undelivered_overlay_runs` on their own.
    fn publish_overlays(&self, records: &DirtyRecords) {
        let mut bloom = [0_u64; 4];
        let mut single = Self::OVERLAY_SINGLE_NONE;
        let mut any_pending = false;
        let mut total_undelivered = 0_usize;
        if self.undelivered_overlay_runs.load(Ordering::Acquire) != 0
            || self.has_pending_overlays.load(Ordering::Acquire)
        {
            for r in records.iter() {
                if !r.pending_overlays.is_empty() {
                    any_pending = true;
                    let cid = r.content_id;
                    let ((w1, m1), (w2, m2)) = Self::overlay_bloom_pos(cid);
                    bloom[w1] |= m1;
                    bloom[w2] |= m2;
                    single = if cid == Self::OVERLAY_SINGLE_NONE
                        || cid == Self::OVERLAY_SINGLE_MULTI
                    {
                        Self::OVERLAY_SINGLE_MULTI
                    } else if single == Self::OVERLAY_SINGLE_NONE || single == cid {
                        cid
                    } else {
                        Self::OVERLAY_SINGLE_MULTI
                    };
                }
                total_undelivered = total_undelivered.saturating_add(r.total_overlay_runs());
            }
        }
        self.undelivered_overlay_runs
            .store(total_undelivered, Ordering::Release);
        for (dst, &bits) in self.pending_overlay_bloom.iter().zip(bloom.iter()) {
            dst.store(bits, Ordering::Release);
        }
        self.pending_overlay_single_cid
            .store(single, Ordering::Release);
        self.has_pending_overlays
            .store(any_pending, Ordering::Release);
        self.debug_assert_undelivered_runs(records);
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

    #[cfg(test)]
    pub(super) fn has_pending_overlays(&self) -> bool {
        self.has_pending_overlays.load(Ordering::Acquire)
    }

    #[inline]
    pub(super) fn has_pending_overlays_for(&self, content_id: u64) -> bool {
        if !self.has_pending_overlays.load(Ordering::Acquire) {
            return false;
        }
        let single = self.pending_overlay_single_cid.load(Ordering::Acquire);
        if single != Self::OVERLAY_SINGLE_NONE && single != Self::OVERLAY_SINGLE_MULTI {
            return single == content_id;
        }
        let ((w1, m1), (w2, m2)) = Self::overlay_bloom_pos(content_id);
        (self.pending_overlay_bloom[w1].load(Ordering::Acquire) & m1) != 0
            && (self.pending_overlay_bloom[w2].load(Ordering::Acquire) & m2) != 0
    }

    pub(super) fn read_history_gen(&self) -> u64 {
        self.read_history_gen.load(Ordering::Acquire)
    }

    pub(super) fn on_frame_presented(&self) {
        self.frame_seq.fetch_add(1, Ordering::Relaxed);
        let cur = self.current_submit_seq.load(Ordering::Relaxed);
        let prev = self.last_present_submit_seq.swap(cur, Ordering::Relaxed);
        if prev > 0 && cur > prev {
            let delta = cur.saturating_sub(prev);
            let _ = self.observed_submits_per_frame.try_update(
                Ordering::Relaxed,
                Ordering::Relaxed,
                |old| {
                    let next = if delta > old {
                        old.saturating_add(delta) / 2
                    } else {
                        old.saturating_mul(3).saturating_add(delta) / 4
                    };
                    Some(next.clamp(8, 4096))
                },
            );
        }
    }

    #[inline]
    pub(super) fn frame_seq(&self) -> u64 {
        self.frame_seq.load(Ordering::Relaxed)
    }

    /// The frame that was just presented is drawn once the GPU reaches `fence`.
    pub(super) fn note_frame_fence(&self, fence: u64) {
        let mut frames = (self.frames_on_gpu.lock()).unwrap_or_else(PoisonError::into_inner);
        // A new session counts its fences from the start, and the GPU was idle before it.
        if frames.back().is_some_and(|&(_, last)| last > fence) {
            frames.clear();
        }
        frames.push_back((self.frame_seq(), fence));
    }

    /// The GPU has reached `completed`.
    pub(super) fn note_gpu_reached(&self, completed: u64) {
        let mut frames = (self.frames_on_gpu.lock()).unwrap_or_else(PoisonError::into_inner);
        while let Some((frame, _)) = frames.pop_front_if(|&mut (_, fence)| fence <= completed) {
            self.frames_done.store(frame, Ordering::Relaxed);
        }
    }

    /// Whether the CPU can have what was written in `written_frame` without waiting for the GPU.
    /// Nothing relies on it: a landing that comes too early waits.
    fn is_drawn(&self, written_frame: u64) -> bool {
        written_frame < self.frames_done.load(Ordering::Relaxed)
    }

    #[inline]
    pub(super) fn observed_submits_per_frame(&self) -> u64 {
        self.observed_submits_per_frame.load(Ordering::Relaxed)
    }

    fn initial_lease_submits(&self) -> u64 {
        self.observed_submits_per_frame
            .load(Ordering::Relaxed)
            .saturating_mul(64)
            .max(READ_HISTORY_INITIAL_LEASE_SUBMITS)
    }

    fn max_lease_submits(&self) -> u64 {
        self.observed_submits_per_frame
            .load(Ordering::Relaxed)
            .saturating_mul(4096)
            .max(READ_HISTORY_MAX_LEASE_SUBMITS)
    }

    fn probe_window_submits(&self) -> u64 {
        if self.last_present_submit_seq.load(Ordering::Relaxed) == 0 {
            return READ_HISTORY_PROBE_WINDOW_SUBMITS;
        }
        self.observed_submits_per_frame
            .load(Ordering::Relaxed)
            .saturating_mul(3)
            .max(READ_HISTORY_PROBE_WINDOW_SUBMITS)
    }

    fn recompute_read_history_probe_deadline(&self, leases: &FxHashMap<u64, ReadHistoryLease>) {
        let probe_window = self.probe_window_submits();
        let mut next = u64::MAX;
        let mut any_active = false;
        for lease in leases.values() {
            if lease.probe_started_at == 0 {
                any_active = true;
                next = next.min(lease.probe_at_submit);
            } else {
                next = next.min(lease.probe_started_at.saturating_add(probe_window));
            }
        }
        self.next_probe_submit.store(next, Ordering::Release);
        self.has_read_history.store(any_active, Ordering::Release);
    }

    /// Advances decaying eager-readback leases at each GPFIFO submit boundary.
    ///
    /// Fast path is lock-free (`submit_seq < next_probe_submit`). When a lease reaches its probe
    /// deadline, eager early-landing pauses for one probe window (adapted to observed submits per
    /// frame, minimum `16` submits): active CPU-read SSBOs trigger one synchronous land that
    /// immediately doubles their lease (up to `max_lease_submits`), while one-shot boot/load SSBOs
    /// expire cleanly out of `read_history`.
    pub(super) fn on_submit_boundary(&self, submit_seq: u64) {
        self.current_submit_seq.store(submit_seq, Ordering::Relaxed);
        if submit_seq < self.next_probe_submit.load(Ordering::Acquire) {
            return;
        }
        let probe_window = self.probe_window_submits();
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
            } else if submit_seq >= lease.probe_started_at.saturating_add(probe_window) {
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

    /// Somebody read a piece of a buffer that only the GPU had.
    pub(super) fn record_read_history(&self, piece: u64) {
        let cur_sub = self.current_submit_seq.load(Ordering::Relaxed);
        let initial = self.initial_lease_submits();
        let max_lease = self.max_lease_submits();
        let mut leases = self
            .read_history_leases
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        let active_changed = if let Some(lease) = leases.get_mut(&piece) {
            let was_probing = lease.probe_started_at != 0;
            lease.lease_submits = lease
                .lease_submits
                .saturating_mul(2)
                .clamp(initial, max_lease);
            lease.probe_at_submit = cur_sub.saturating_add(lease.lease_submits);
            lease.probe_started_at = 0;
            was_probing
        } else {
            leases.insert(
                piece,
                ReadHistoryLease {
                    lease_submits: initial,
                    probe_at_submit: cur_sub.saturating_add(initial),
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

    pub(super) fn snapshot_active_read_history(&self, out: &mut Vec<u64>) -> u64 {
        out.clear();
        if !self.has_read_history.load(Ordering::Acquire) {
            return self.read_history_gen.load(Ordering::Acquire);
        }
        let leases = self
            .read_history_leases
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        let active = leases
            .iter()
            .filter(|(_, lease)| lease.probe_started_at == 0);
        out.extend(active.map(|(&piece, _)| piece));
        out.sort_unstable();
        self.read_history_gen.load(Ordering::Acquire)
    }

    #[cfg(test)]
    pub(super) fn is_in_read_history(&self, piece: u64) -> bool {
        if !self.has_read_history.load(Ordering::Acquire) {
            return false;
        }
        let guard = self
            .read_history_leases
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        guard
            .get(&piece)
            .is_some_and(|lease| lease.probe_started_at == 0)
    }

    pub(super) fn top_overlay_targets(&self, max: usize) -> Vec<((u64, bool), u64)> {
        self.records().top_overlay_targets(max)
    }

    #[expect(
        clippy::too_many_lines,
        reason = "one sequence of steps over the same state, in the order that they happen"
    )]
    pub(super) fn try_record_overlays(&self, writes: &[(u64, &[u8])]) -> bool {
        if writes.is_empty() || self.count.load(Ordering::Acquire) == 0 {
            self.overlay_fallbacks.fetch_add(1, Ordering::Relaxed);
            return false;
        }
        let start_op = current_data_op_seq();
        let mut history_piece: Option<u64> = None;
        let mut guard = self.records();
        if let &[(pa, bytes)] = writes {
            if bytes.is_empty() {
                return true;
            }
            let cached = guard.check_overlay_cache(pa, bytes.len());
            let single_target = if let Some((cid, rel)) = cached {
                Some((cid, rel))
            } else {
                let Some((record, rel_off, available, cacheable)) = guard.sole_at_with_seg(pa)
                else {
                    self.overlay_fallbacks.fetch_add(1, Ordering::Relaxed);
                    return false;
                };
                if record.lands_early() {
                    self.overlay_fallbacks.fetch_add(1, Ordering::Relaxed);
                    return false;
                }
                if (bytes.len() as u64) <= available {
                    let cid = record.content_id;
                    let shape = (record.written_bytes(), record.write_bounded);
                    if let Some((seg_start, seg_end, seg_off)) = cacheable {
                        guard
                            .record_overlay_miss_and_cache(seg_start, seg_end, cid, seg_off, shape);
                    } else {
                        guard.record_overlay_target_other();
                    }
                    Some((cid, rel_off))
                } else {
                    // Spans multiple physical segments; fall through to the general loop.
                    None
                }
            };
            if let Some((content_id, rel_off)) = single_target {
                if !is_report_page_id(content_id) {
                    let mut stale_piece = None;
                    if let Some(rec) = guard.get_mut(content_id) {
                        if rec.overlay_hit_count == 0 {
                            rec.bump_record_gen();
                        }
                        rec.overlay_hit_count = rec.overlay_hit_count.saturating_add(1);
                        let hits = rec.overlay_hit_count;
                        if hits == OVERLAY_HISTORY_TRIGGER_HITS
                            || hits >= OVERLAY_STALE_FRAME_LAND_HITS
                        {
                            let piece = rec.entry_base.saturating_add(rel_off) / PIECE_BYTES;
                            history_piece = Some(piece);
                            if hits >= OVERLAY_STALE_FRAME_LAND_HITS
                                && self.is_drawn(rec.written_frame())
                            {
                                stale_piece = Some(piece);
                            }
                        }
                    }
                    if let Some(piece) = stale_piece {
                        drop(guard);
                        self.record_read_history(piece);
                        self.overlay_fallbacks.fetch_add(1, Ordering::Relaxed);
                        return false;
                    }
                }
                let merged = guard.get_mut(content_id).is_some_and(|r| {
                    r.pending_overlays.try_coalesce_with_op(
                        rel_off,
                        bytes,
                        start_op,
                        MAX_COALESCED_SSBO_OVERLAY_BYTES,
                    )
                });
                if !merged {
                    let total_existing = self.undelivered_overlay_runs.load(Ordering::Relaxed);
                    if total_existing.saturating_add(1) > MAX_PENDING_SSBO_OVERLAYS {
                        self.overlay_fallbacks.fetch_add(1, Ordering::Relaxed);
                        return false;
                    }
                    let pushed = guard.get_mut(content_id).is_some_and(|record| {
                        let before = record.total_overlay_runs();
                        let ok = record
                            .pending_overlays
                            .push_with_op(rel_off, bytes, start_op);
                        let after = record.total_overlay_runs();
                        self.adjust_undelivered_overlay_runs(before, after);
                        ok
                    });
                    if !pushed {
                        self.overlay_fallbacks.fetch_add(1, Ordering::Relaxed);
                        return false;
                    }
                }
                self.mark_pending_overlay_cid(content_id);
                self.has_pending_overlays.store(true, Ordering::Release);
                self.overlay_hits.fetch_add(1, Ordering::Relaxed);
                self.debug_assert_undelivered_runs(&guard);
                drop(guard);
                if let Some(piece) = history_piece {
                    self.record_read_history(piece);
                }
                return true;
            }
        }
        let mut total_existing = self.undelivered_overlay_runs.load(Ordering::Relaxed);
        let mut staged: Vec<(u64, u64, &[u8])> = Vec::with_capacity(writes.len());
        // Offset and length of the last overlay of each buffer, with those of `staged`.
        let mut tails: FxHashMap<u64, Option<(u64, usize)>> = FxHashMap::default();

        for &(pa, bytes) in writes {
            if bytes.is_empty() {
                continue;
            }
            let mut cur_pa = pa;
            let mut rem = bytes;
            while !rem.is_empty() {
                let Some((record, rel_off, available)) = guard.sole_at(cur_pa) else {
                    self.overlay_fallbacks.fetch_add(1, Ordering::Relaxed);
                    return false;
                };
                let take = usize::try_from(available)
                    .unwrap_or(usize::MAX)
                    .min(rem.len());
                let split = rem.split_at_checked(take).filter(|_| take > 0);
                let (Some((chunk, rest)), false) = (split, record.lands_early()) else {
                    self.overlay_fallbacks.fetch_add(1, Ordering::Relaxed);
                    return false;
                };
                let tail = tails
                    .entry(record.content_id)
                    .or_insert_with(|| record.pending_overlays.last_meta());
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
                staged.push((record.content_id, rel_off, chunk));
                cur_pa = cur_pa.saturating_add(take as u64);
                rem = rest;
            }
        }
        if staged.is_empty() {
            return true;
        }
        let mut added_any = false;
        let mut stale_piece: Option<u64> = None;
        for (content_id, rel_off, chunk) in staged {
            let Some(record) = guard.get_mut(content_id) else {
                continue;
            };
            if !is_report_page_id(content_id) {
                if record.overlay_hit_count == 0 {
                    record.bump_record_gen();
                }
                record.overlay_hit_count = record.overlay_hit_count.saturating_add(1);
                let hits = record.overlay_hit_count;
                if hits == OVERLAY_HISTORY_TRIGGER_HITS || hits >= OVERLAY_STALE_FRAME_LAND_HITS {
                    let piece = record.entry_base.saturating_add(rel_off) / PIECE_BYTES;
                    history_piece = Some(piece);
                    if hits >= OVERLAY_STALE_FRAME_LAND_HITS
                        && self.is_drawn(record.written_frame())
                    {
                        stale_piece = Some(piece);
                        break;
                    }
                }
            }
            self.mark_pending_overlay_cid(content_id);
            added_any = true;
            let before = record.total_overlay_runs();
            let overlays = &mut record.pending_overlays;
            // Coalesce sequential appends or exact-range overwrites against the last 4 entries
            // without crossing a newer overlapping write.
            if !overlays.try_coalesce_with_op(
                rel_off,
                chunk,
                start_op,
                MAX_COALESCED_SSBO_OVERLAY_BYTES,
            ) && !overlays.push_with_op(rel_off, chunk, start_op)
            {
                let after = record.total_overlay_runs();
                self.adjust_undelivered_overlay_runs(before, after);
                self.overlay_fallbacks.fetch_add(1, Ordering::Relaxed);
                return false;
            }
            let after = record.total_overlay_runs();
            self.adjust_undelivered_overlay_runs(before, after);
        }
        if let Some(piece) = stale_piece {
            if added_any {
                self.has_pending_overlays.store(true, Ordering::Release);
            }
            self.debug_assert_undelivered_runs(&guard);
            drop(guard);
            self.record_read_history(piece);
            self.overlay_fallbacks.fetch_add(1, Ordering::Relaxed);
            return false;
        }
        self.has_pending_overlays.store(true, Ordering::Release);
        self.overlay_hits.fetch_add(1, Ordering::Relaxed);
        self.debug_assert_undelivered_runs(&guard);
        drop(guard);
        if let Some(piece) = history_piece {
            self.record_read_history(piece);
        }
        true
    }

    #[expect(
        clippy::type_complexity,
        reason = "spelled out where it is used, and nowhere else"
    )]
    pub(super) fn take_overlays_for(&self, content_id: u64) -> Option<(u64, Vec<(u64, Vec<u8>)>)> {
        if !self.has_pending_overlays.load(Ordering::Acquire) {
            return None;
        }
        let mut guard = self.records();
        let taken = guard.get_mut(content_id).and_then(|rec| {
            if rec.pending_overlays.is_empty() {
                return None;
            }
            let patch_seq = self.next_overlay_patch_seq.fetch_add(1, Ordering::Relaxed);
            let patches = rec.take_pending_overlays_in_flight(patch_seq)?;
            Some((patch_seq, patches))
        });
        self.publish_overlays(&guard);
        taken
    }

    /// Acknowledges that `VulkanWorker` has recorded `ResidentSsboUpdate::Patch` copies for the
    /// listed `(content_id, overlay_patch_seq)` batches, allowing early landings to proceed.
    pub(super) fn ack_overlay_patches_delivered(&self, acked: &[(u64, u64)]) {
        if acked.is_empty()
            || self.count.load(Ordering::Acquire) == 0
            || self.undelivered_overlay_runs.load(Ordering::Acquire) == 0
        {
            return;
        }
        let mut guard = self.records();
        for &(content_id, patch_seq) in acked {
            if let Some(rec) = guard.get_mut(content_id) {
                let before = rec.total_overlay_runs();
                rec.ack_overlay_patch(patch_seq);
                let after = rec.total_overlay_runs();
                self.adjust_undelivered_overlay_runs(before, after);
            }
        }
        self.debug_assert_undelivered_runs(&guard);
    }

    pub(super) fn early_land_blocked_in_flight_overlay(&self) -> u64 {
        self.early_land_blocked_in_flight_overlay
            .load(Ordering::Relaxed)
    }

    pub(super) fn mutation_gen(&self) -> u64 {
        self.mutation_gen.load(Ordering::Acquire)
    }

    /// Returns `Some(mutation_gen)` when no async/synchronous SSBO landing is currently in flight,
    /// allowing `DataGpuMemoryBus` to memoize non-overlapping constant-buffer pages safely.
    #[inline]
    pub(super) fn mutation_gen_if_no_in_flight(&self) -> Option<u64> {
        if self.in_flight.count() != 0 {
            return None;
        }
        let mut_gen = self.mutation_gen.load(Ordering::Acquire);
        if self.in_flight.count() != 0 {
            return None;
        }
        Some(mut_gen)
    }

    #[cfg(test)]
    #[inline]
    pub(super) fn dirty_pages_gen(&self) -> u64 {
        self.dirty_pages_gen.load(Ordering::Acquire)
    }

    /// Returns `Some(dirty_pages_gen)` when no SSBO landing is currently in flight, allowing
    /// 4 KiB page-granularity not-owed caches to stay valid across sub-page report/SSBO growth.
    /// Returns `Some((non_report_dirty_pages_gen, report_phys_min, report_phys_max))` when no
    /// SSBO landing is currently in flight, allowing constant-buffer not-owed caches to survive
    /// `ZPass` report churn with an O(1) bbox check against `[report_phys_min, report_phys_max)`.
    #[inline]
    pub(super) fn non_report_dirty_pages_gen_and_report_bbox_if_no_in_flight(
        &self,
    ) -> Option<(u64, u64, u64)> {
        if self.in_flight.count() != 0 {
            return None;
        }
        let pages_gen = self.non_report_dirty_pages_gen.load(Ordering::Acquire);
        let rep_min = self.report_phys_min.load(Ordering::Acquire);
        let rep_max = self.report_phys_max.load(Ordering::Acquire);
        if self.in_flight.count() != 0 {
            return None;
        }
        Some((pages_gen, rep_min, rep_max))
    }

    /// Returns `(non_report_dirty_pages_gen, report_va_min, report_va_max)` so GPU-VA caches
    /// (`StageTexBankMemo`, `DescriptorPoolCache`) can survive disjoint `ZPass` report churn.
    #[inline]
    pub(super) fn non_report_dirty_pages_gen_and_report_va_bbox(&self) -> (u64, u64, u64) {
        (
            self.non_report_dirty_pages_gen.load(Ordering::Acquire),
            self.report_va_min.load(Ordering::Acquire),
            self.report_va_max.load(Ordering::Acquire),
        )
    }

    #[inline]
    pub(super) fn dirty_pages_gen_if_no_in_flight(&self) -> Option<u64> {
        if self.in_flight.count() != 0 {
            return None;
        }
        let pages_gen = self.dirty_pages_gen.load(Ordering::Acquire);
        if self.in_flight.count() != 0 {
            return None;
        }
        Some(pages_gen)
    }

    #[cfg(test)]
    pub(super) fn inval_gen(&self) -> u64 {
        self.inval_gen.load(Ordering::Acquire)
    }

    #[inline]
    pub(super) fn non_report_inval_gen(&self) -> u64 {
        self.non_report_inval_gen.load(Ordering::Acquire)
    }

    #[inline]
    pub(super) fn has_whole_page_reports(&self) -> bool {
        self.whole_page_report_count.load(Ordering::Acquire) != 0
    }

    #[inline]
    pub(super) fn may_overlap_whole_page_report_phys(&self, phys_ranges: &[(u64, u64)]) -> bool {
        if self.whole_page_report_count.load(Ordering::Acquire) == 0 {
            return false;
        }
        let lo = self.whole_page_min.load(Ordering::Acquire);
        let hi = self.whole_page_max.load(Ordering::Acquire);
        phys_ranges
            .iter()
            .any(|&(start, len)| len > 0 && start < hi && lo < start.saturating_add(len))
    }

    fn publish_whole_page_bounds(&self, records: &DirtyRecords, growing: bool) {
        let mut count = 0_u64;
        let mut lo = u64::MAX;
        let mut hi = 0_u64;
        let mut rep_lo = u64::MAX;
        let mut rep_hi = 0_u64;
        let mut rep_va_lo = u64::MAX;
        let mut rep_va_hi = 0_u64;
        for r in records.iter() {
            if is_report_page_id(r.content_id) {
                for &(s, e) in r.dirty_spans() {
                    if e > s {
                        let va = r.entry_base.saturating_add(s);
                        let va_end = r.entry_base.saturating_add(e);
                        rep_va_lo = rep_va_lo.min(va);
                        rep_va_hi = rep_va_hi.max(va_end);
                    }
                }
                for &(_, pa, len) in r.phys_segments().iter() {
                    if len > 0 {
                        rep_lo = rep_lo.min(pa);
                        rep_hi = rep_hi.max(pa.saturating_add(len));
                        if r.whole_page_registered {
                            lo = lo.min(pa);
                            hi = hi.max(pa.saturating_add(len));
                        }
                    }
                }
                if r.whole_page_registered {
                    count = count.saturating_add(1);
                }
            }
        }
        if rep_va_lo >= rep_va_hi {
            if self.report_va_min.load(Ordering::Relaxed) != u64::MAX {
                self.report_va_min.store(u64::MAX, Ordering::Release);
            }
            if self.report_va_max.load(Ordering::Relaxed) != 0 {
                self.report_va_max.store(0, Ordering::Release);
            }
        } else if growing {
            self.report_va_min.fetch_min(rep_va_lo, Ordering::AcqRel);
            self.report_va_max.fetch_max(rep_va_hi, Ordering::AcqRel);
        } else {
            if self.report_va_min.load(Ordering::Relaxed) != rep_va_lo {
                self.report_va_min.store(rep_va_lo, Ordering::Release);
            }
            if self.report_va_max.load(Ordering::Relaxed) != rep_va_hi {
                self.report_va_max.store(rep_va_hi, Ordering::Release);
            }
        }
        if rep_lo >= rep_hi {
            if self.report_phys_min.load(Ordering::Relaxed) != u64::MAX {
                self.report_phys_min.store(u64::MAX, Ordering::Release);
            }
            if self.report_phys_max.load(Ordering::Relaxed) != 0 {
                self.report_phys_max.store(0, Ordering::Release);
            }
        } else if growing {
            self.report_phys_min.fetch_min(rep_lo, Ordering::AcqRel);
            self.report_phys_max.fetch_max(rep_hi, Ordering::AcqRel);
        } else {
            if self.report_phys_min.load(Ordering::Relaxed) != rep_lo {
                self.report_phys_min.store(rep_lo, Ordering::Release);
            }
            if self.report_phys_max.load(Ordering::Relaxed) != rep_hi {
                self.report_phys_max.store(rep_hi, Ordering::Release);
            }
        }
        if count == 0 {
            self.whole_page_report_count.store(0, Ordering::Release);
            if self.whole_page_min.load(Ordering::Relaxed) != u64::MAX {
                self.whole_page_min.store(u64::MAX, Ordering::Release);
            }
            if self.whole_page_max.load(Ordering::Relaxed) != 0 {
                self.whole_page_max.store(0, Ordering::Release);
            }
            return;
        }
        if growing {
            self.whole_page_min.fetch_min(lo, Ordering::AcqRel);
            self.whole_page_max.fetch_max(hi, Ordering::AcqRel);
            self.whole_page_report_count.store(count, Ordering::Release);
        } else {
            if self.whole_page_min.load(Ordering::Relaxed) != lo {
                self.whole_page_min.store(lo, Ordering::Release);
            }
            if self.whole_page_max.load(Ordering::Relaxed) != hi {
                self.whole_page_max.store(hi, Ordering::Release);
            }
            self.whole_page_report_count.store(count, Ordering::Release);
        }
    }

    pub(super) fn exact_phys_ranges_of(&self, content_id: u64) -> Option<Arc<[(u64, u64)]>> {
        self.records()
            .get(content_id)
            .map(|rec| Arc::clone(rec.exact_phys_ranges()))
    }

    pub(super) fn set_whole_page_report(&self, content_id: u64, enabled: bool) {
        let mut guard = self.records();
        if guard.set_whole_page_registered(content_id, enabled) {
            if enabled {
                if let Some(rec) = guard.get(content_id) {
                    let mut lo = u64::MAX;
                    let mut hi = 0_u64;
                    for &(_, pa, len) in rec.phys_segments().iter() {
                        if len > 0 {
                            lo = lo.min(pa);
                            hi = hi.max(pa.saturating_add(len));
                        }
                    }
                    if lo < hi {
                        self.whole_page_min.fetch_min(lo, Ordering::AcqRel);
                        self.whole_page_max.fetch_max(hi, Ordering::AcqRel);
                    }
                }
                self.whole_page_report_count
                    .store(guard.whole_page_reports(), Ordering::Release);
            } else {
                self.publish_whole_page_bounds(&guard, false);
            }
        }
    }

    /// Transitions any whole-page `ZPass` report records overlapping `phys_ranges` to exact-byte
    /// tracking and returns `(producer_id, page_paddr, exact_phys_ranges)` to narrow in `HostMemory`.
    ///
    /// When `only_for_sibling_bytes` is `true`, accesses that overlap the report's own exact bytes
    /// are skipped so normal report reads/landings do not permanently ban the page from whole-page
    /// mode.
    #[expect(
        clippy::type_complexity,
        reason = "spelled out where it is used, and nowhere else"
    )]
    pub(super) fn take_whole_page_reports_to_narrow(
        &self,
        phys_ranges: &[(u64, u64)],
        only_for_sibling_bytes: bool,
        reason: ZPassNarrowReason,
    ) -> Vec<(u64, u64, Arc<[(u64, u64)]>)> {
        if !self.may_overlap_whole_page_report_phys(phys_ranges) {
            return Vec::new();
        }
        let mut guard = self.records();
        if guard.whole_page_reports() == 0 {
            return Vec::new();
        }
        let ids = guard.pages().on(phys_ranges);
        if ids.is_empty() {
            return Vec::new();
        }
        let cur_frame = self.frame_seq.load(Ordering::Relaxed);
        let mut out = Vec::new();
        for id in ids {
            let Some(rec) = guard.get(id) else {
                continue;
            };
            if !rec.whole_page_registered {
                continue;
            }
            if only_for_sibling_bytes && rec.exact_phys_overlaps(phys_ranges) {
                continue;
            }
            let frame = rec.phys_segments().first().map_or(0, |&(_, pa, _)| pa);
            let exact = Arc::clone(rec.exact_phys_ranges());
            guard.set_whole_page_registered(id, false);
            guard.mark_exact_report_page(frame, cur_frame);
            self.zpass_narrowed.fetch_add(1, Ordering::Relaxed);
            match reason {
                ZPassNarrowReason::Write => {
                    self.zpass_narrow_write.fetch_add(1, Ordering::Relaxed);
                }
                ZPassNarrowReason::Watch => {
                    self.zpass_narrow_watch.fetch_add(1, Ordering::Relaxed);
                }
                ZPassNarrowReason::Producer => {
                    self.zpass_narrow_prod.fetch_add(1, Ordering::Relaxed);
                }
            }
            out.push((ssbo_producer_id(id), frame, exact));
        }
        if !out.is_empty() {
            self.publish_whole_page_bounds(&guard, false);
        }
        out
    }

    pub(super) fn zpass_narrowed(&self) -> u64 {
        self.zpass_narrowed.load(Ordering::Relaxed)
    }

    pub(super) fn zpass_narrow_counts(&self) -> (u64, u64, u64) {
        (
            self.zpass_narrow_write.load(Ordering::Relaxed),
            self.zpass_narrow_watch.load(Ordering::Relaxed),
            self.zpass_narrow_prod.load(Ordering::Relaxed),
        )
    }

    #[cfg_attr(
        not(test),
        expect(dead_code, reason = "used by dirty_ssbo unit tests")
    )]
    pub(super) fn clone_dirty_and_exact_spans(&self, content_id: u64) -> DirtySsboSpanPair {
        if self.count.load(Ordering::Acquire) == 0 {
            return (Vec::new(), Vec::new());
        }
        let guard = self.records();
        guard
            .get(content_id)
            .map_or_else(Default::default, DirtySsboRecord::held)
    }

    /// Single-lock combined check + exact-span addition for `DataStage::unregistered_uncached`:
    /// returns `Ok(AddedSpans)` when `pages` are already covered by `content_id`'s record, or
    /// `Err(missing_pages)` without cloning held spans or acquiring `self.records()` twice.
    #[expect(
        clippy::too_many_arguments,
        reason = "mirrors add_exact_dirty_span_with_op with combined missing-page check"
    )]
    pub(super) fn try_add_covered_exact_dirty_span_with_op(
        &self,
        content_id: u64,
        pages: (u64, u64),
        exact_span: (u64, u64),
        write_bounded: bool,
        op_seq: u64,
        written_meta: Option<Arc<WrittenBufferMeta>>,
    ) -> Result<AddedSpans, Vec<(u64, u64)>> {
        if self.count.load(Ordering::Acquire) == 0 {
            return Err(vec![pages]);
        }
        let mut guard = self.records();
        let Some(rec) = guard.get_mut(content_id) else {
            return Err(vec![pages]);
        };
        let missing = spans::without(&[pages], rec.dirty_spans());
        if !missing.is_empty() {
            return Err(missing);
        }
        rec.write_bounded &= write_bounded;
        let entry_base = rec.entry_base;
        let bounds_change = rec.note_write_op(op_seq, &[exact_span], written_meta);
        self.apply_meta_bounds_change(&guard, content_id, entry_base, bounds_change);
        self.add_to_record(&mut guard, content_id, &[], &[exact_span], &[])
            .ok_or_else(|| vec![pages])
    }

    #[cfg_attr(
        not(test),
        expect(dead_code, reason = "used by dirty_ssbo unit tests")
    )]
    pub(super) fn add_exact_dirty_span_with_op(
        &self,
        content_id: u64,
        pages: (u64, u64),
        exact_span: (u64, u64),
        write_bounded: bool,
        op_seq: u64,
        written_meta: Option<Arc<WrittenBufferMeta>>,
    ) -> Option<AddedSpans> {
        let mut guard = self.records();
        let rec = guard.get_mut(content_id)?;
        if !spans::covers(rec.dirty_spans(), pages) {
            return None;
        }
        rec.write_bounded &= write_bounded;
        let entry_base = rec.entry_base;
        let bounds_change = rec.note_write_op(op_seq, &[exact_span], written_meta);
        self.apply_meta_bounds_change(&guard, content_id, entry_base, bounds_change);
        self.add_to_record(&mut guard, content_id, &[], &[exact_span], &[])
    }

    /// Adds bytes on `pages`, which the record holds already. Returns `None` when they landed. The
    /// caller tells the number of the write.
    #[cfg(test)]
    pub(super) fn add_exact_dirty_span_bounded(
        &self,
        content_id: u64,
        pages: (u64, u64),
        exact_span: (u64, u64),
        write_bounded: bool,
    ) -> Option<AddedSpans> {
        self.add_exact_dirty_span_with_op(content_id, pages, exact_span, write_bounded, 0, None)
    }

    #[cfg(test)]
    pub(super) fn add_exact_dirty_span(
        &self,
        content_id: u64,
        pages: (u64, u64),
        exact_span: (u64, u64),
    ) -> Option<AddedSpans> {
        self.add_exact_dirty_span_bounded(content_id, pages, exact_span, true)
    }

    /// Returns `None` without a record of that buffer.
    fn add_to_record(
        &self,
        records: &mut DirtyRecords,
        content_id: u64,
        spans: &[(u64, u64)],
        exact_spans: &[(u64, u64)],
        segments: &[Segment],
    ) -> Option<AddedSpans> {
        let (added, index_gens) = self.grow(records, content_id, spans, exact_spans, segments)?;
        let new_phys = match added.new_phys {
            AddedReportPhys::Multi(arc) => arc,
            AddedReportPhys::Single(pair) => Arc::from([pair]),
            AddedReportPhys::Empty => Arc::from([]),
        };
        let rec = records.get(content_id)?;
        Some(AddedSpans {
            held: rec.held(),
            new_phys,
            landing: added.landing,
            index_gens,
            inval_gen: self.non_report_inval_gen(),
            last_op_seq: rec.last_op_seq_handle(),
            record_gen: rec.record_gen_handle(),
            record_gen_val: rec.record_gen(),
            write_seq: rec.write_seq_handle(),
            written_frame: rec.written_frame_handle(),
        })
    }

    /// Adds to a record, and says what was new and [`AddedSpans::index_gens`].
    fn grow(
        &self,
        records: &mut DirtyRecords,
        content_id: u64,
        spans: &[(u64, u64)],
        exact_spans: &[(u64, u64)],
        segments: &[Segment],
    ) -> Option<(AddedReport, (u64, u64))> {
        let grown = records.extend(content_id, spans, exact_spans, segments)?;
        let record = records.get(content_id)?;
        let whole_page_registered = record.whole_page_registered;
        let early_landing = record.lands_early();
        let landing = early_landing.then(|| Arc::clone(record.exact_phys_ranges()));
        // Whoever changes it holds the lock on the records, as here.
        let before = self.mutation_gen();
        let after = if grown.any {
            self.next_mutation_and_pages_gen(!is_report_page_id(content_id))
        } else {
            before
        };
        self.drop_overlays_of_others(records, content_id, &grown.new_phys);
        let added = AddedReport {
            is_new_record: false,
            allow_whole_page: false,
            whole_page_registered,
            new_phys: AddedReportPhys::Multi(grown.new_phys),
            early_landing,
            landing,
            lockfree_handles: None,
        };
        Some((added, (before, after)))
    }

    /// Advances `rec.write_seq` to at least `write_seq` and returns `EarlyLandingActive(phys)`
    /// only when an asynchronous early landing is actively in flight (`block_overlays == true`),
    /// avoiding redundant `HostMemory` `PageLedger` page walks on repeated compute dispatches.
    ///
    /// Returns `None` when `pages`, which the write is on, are not in the record any more: the part
    /// of it with them landed.
    pub(super) fn set_write_seq_if_early_landing_with_op(
        &self,
        content_id: u64,
        pages: (u64, u64),
        exact_span: (u64, u64),
        write_seq: u64,
        op_seq: u64,
        written_meta: Option<Arc<WrittenBufferMeta>>,
    ) -> Option<EarlyLandWriteSeqStatus> {
        let mut guard = self.records();
        let rec = guard.get_mut(content_id)?;
        if !spans::covers(rec.dirty_spans(), pages) {
            return None;
        }
        rec.written_again_at(write_seq, self.frame_seq());
        let lands_early = rec.lands_early();
        let early_phys = lands_early.then(|| Arc::clone(rec.exact_phys_ranges()));
        let entry_base = rec.entry_base;
        let bounds_change = rec.note_write_op(op_seq, &[exact_span], written_meta);
        self.apply_meta_bounds_change(&guard, content_id, entry_base, bounds_change);
        if let Some(phys) = early_phys {
            Some(EarlyLandWriteSeqStatus::EarlyLandingActive(phys))
        } else {
            Some(EarlyLandWriteSeqStatus::Updated)
        }
    }

    pub(super) fn update_written_meta(
        &self,
        content_id: u64,
        meta: Arc<WrittenBufferMeta>,
        op_seq: u64,
    ) {
        let mut guard = self.records();
        if let Some(rec) = guard.get_mut(content_id) {
            let entry_base = rec.entry_base;
            let bounds_change = rec.update_written_meta(meta, op_seq);
            self.apply_meta_bounds_change(&guard, content_id, entry_base, bounds_change);
        }
    }

    /// Read-only `WrittenBuffers` lookup (`docs/architecture.md` §5.4 Rule 4): binds a resident
    /// `TexelWindow` for a 1D buffer texture at command stream position `op_seq` without mutating
    /// `SsboContentCache`, flushing overlays, or emitting `pending_updates`.
    pub(super) fn lookup_written_buffer_window(
        &self,
        address: u64,
        len: u64,
        texel_align: u64,
        op_seq: u64,
        dirty_surfaces: &DirtySurfaceIndex,
        bus: &mut dyn GpuMemoryBus,
    ) -> Option<TexelWindow> {
        if !self.may_overlap_entry_va_lockfree(address, len) {
            return None;
        }
        let end_va = address.checked_add(len)?;
        let align = texel_align.max(1);
        let ep = bus.bus_epoch_snapshot(false);
        let mut eff_epochs: Option<(Option<u64>, Option<u64>)> = None;

        #[expect(
            clippy::items_after_statements,
            reason = "next to the only code that uses it"
        )]
        enum Candidate {
            Direct(TexelWindow),
            VerifyClean {
                window: TexelWindow,
                armed: Option<u64>,
                has_hot: bool,
                page_stamps: Arc<[(viberden_types::PageIndex, viberden_types::ContentEpoch)]>,
            },
        }

        let candidate = {
            let guard = self.records();
            let mut found = None;
            for rec in guard.iter() {
                if is_report_page_id(rec.content_id) || rec.first_op_seq >= op_seq {
                    continue;
                }
                let Some(meta) = rec.written_meta.as_ref() else {
                    continue;
                };
                if address < rec.entry_base {
                    continue;
                }
                let entry_end = rec.entry_base.saturating_add(meta.entry_len);
                if end_va > entry_end {
                    continue;
                }
                let rel_off = address.saturating_sub(rec.entry_base);
                if !rel_off.is_multiple_of(align) {
                    continue;
                }
                let (cur_gmmu, cur_host) = if meta.cap_hit {
                    *eff_epochs.get_or_insert_with(|| effective_mapping_epochs(bus))
                } else {
                    (ep.gmmu_raw, ep.host_raw)
                };
                if cur_gmmu != Some(meta.gmmu_gen) || cur_host != meta.host_epoch {
                    continue;
                }
                let rel_end = rel_off.saturating_add(len);
                if rec.has_undelivered_overlay_overlapping(rel_off, rel_end) {
                    continue;
                }
                let window = TexelWindow {
                    content_id: rec.content_id,
                    offset: rel_off,
                    len,
                };
                if rec.covers_dirty_before(rel_off, rel_end, op_seq) {
                    found = Some(Candidate::Direct(window));
                    break;
                }
                if rec.clean_stamps_op_seq >= op_seq {
                    continue;
                }
                let (Ok(off_u), Ok(end_u)) = (usize::try_from(rel_off), usize::try_from(rel_end))
                else {
                    continue;
                };
                if meta.left_out.overlaps(&(off_u..end_u)) || meta.page_stamps.is_empty() {
                    continue;
                }
                found = Some(Candidate::VerifyClean {
                    window,
                    armed: meta.armed_invalidation_epoch,
                    has_hot: meta.has_hot_pages,
                    page_stamps: Arc::clone(&meta.page_stamps),
                });
                break;
            }
            found
        }?;

        match candidate {
            Candidate::Direct(window) => Some(window),
            Candidate::VerifyClean {
                window,
                armed,
                has_hot,
                page_stamps,
            } => {
                if dirty_surfaces.count() > 0 {
                    let mut phys = Vec::new();
                    if bus
                        .resolve_gpu_physical_ranges(
                            GpuVAddr::new(address),
                            ByteLen::new(len),
                            &mut phys,
                        )
                        .is_err()
                        || dirty_surfaces.overlaps(&phys)
                    {
                        return None;
                    }
                }
                let stamps_ok = (!has_hot && ep.armed.is_some() && armed == ep.armed)
                    || bus.validate_gpu_page_epochs(&page_stamps);
                stamps_ok.then_some(window)
            }
        }
    }

    #[cfg(test)]
    pub(super) fn set_write_seq_if_early_landing(
        &self,
        content_id: u64,
        pages: (u64, u64),
        write_seq: u64,
    ) -> Option<EarlyLandWriteSeqStatus> {
        self.set_write_seq_if_early_landing_with_op(content_id, pages, (0, 0), write_seq, 0, None)
    }

    /// Where the pages on `part` of a window go, if no write came after the one of that number.
    /// `copied` are the bytes there that the GPU wrote and that the copy has. A landing that
    /// somebody asked for may have taken some of them: then it brings them, and the copy is of no
    /// use.
    #[cfg(test)]
    pub(super) fn begin_early_land(
        &self,
        content_id: u64,
        expected_write_seq: u64,
        part: &[(u64, u64)],
        copied: &[(u64, u64)],
    ) -> Option<EarlyLandTarget> {
        self.begin_early_land_batch(&[EarlyLandRequest {
            content_id,
            expected_write_seq,
            part,
            copied,
            applied_overlay_patch_seq: 0,
            cutoff_op_seq: None,
        }])
        .into_iter()
        .next()
        .flatten()
    }

    /// Begins multiple early landings under a single records lock, bumping `inval_gen` at most
    /// once if any entry succeeded. Unapplied CPU overlays (`pending_overlays` and
    /// `in_flight_overlays` with `patch_seq > applied_overlay_patch_seq`) are returned in
    /// [`EarlyLandTarget::masked_overlays`] so the caller preserves newer CPU writes in RAM.
    pub(super) fn begin_early_land_batch(
        &self,
        items: &[EarlyLandRequest<'_>],
    ) -> Vec<Option<EarlyLandTarget>> {
        if items.is_empty() {
            return Vec::new();
        }
        let mut guard = self.records();
        let mut out = Vec::with_capacity(items.len());
        let mut any_begun = false;
        let mut any_non_report_begun = false;
        for req in items {
            let content_id = req.content_id;
            let target = guard.get(content_id).and_then(|rec| {
                if rec.lands_early()
                    || rec.write_seq() != req.expected_write_seq
                    || !spans::without(req.copied, rec.dirty_spans()).is_empty()
                {
                    return None;
                }
                // Dekker pair with `DataStage`'s lock-free `write_seq.store(SeqCst)` +
                // `record_gen.load(SeqCst)`: bump `record_gen` before final `write_seq` verify so
                // neither thread can miss the other's transition.
                rec.bump_record_gen();
                if rec.write_seq_seqcst() != req.expected_write_seq {
                    return None;
                }
                let (masked_overlays, gt_overlays) =
                    rec.classify_overlays_at(req.applied_overlay_patch_seq, req.cutoff_op_seq);
                let keep_producer = req.cutoff_op_seq.is_some_and(|c| rec.last_op_seq() > c);
                Some(EarlyLandTarget {
                    entry_base: rec.entry_base,
                    phys_segments: rec.segments_of(req.part)?,
                    masked_overlays,
                    gt_overlays,
                    keep_producer,
                })
            });
            if target.is_some() {
                guard.set_lands_early(content_id, true);
                any_begun = true;
                if !is_report_page_id(content_id) {
                    any_non_report_begun = true;
                }
            }
            out.push(target);
        }
        if any_begun {
            self.inval_gen.fetch_add(1, Ordering::Release);
        }
        if any_non_report_begun {
            self.non_report_inval_gen.fetch_add(1, Ordering::Release);
        }
        out
    }

    #[cfg(test)]
    pub(super) fn finish_early_land(
        &self,
        content_id: u64,
        expected_write_seq: u64,
        part: &[(u64, u64)],
        landed: bool,
    ) {
        self.finish_early_land_batch(&[(content_id, expected_write_seq, part, landed)]);
    }

    /// Completes multiple early landings under one lock, clearing `lands_early` for every entry
    /// (including failed or superseded ones) and calling `publish` at most once.
    #[expect(
        clippy::type_complexity,
        reason = "spelled out where it is used, and nowhere else"
    )]
    #[cfg_attr(not(test), expect(dead_code, reason = "used by unit tests"))]
    pub(super) fn finish_early_land_batch(&self, items: &[(u64, u64, &[(u64, u64)], bool)]) {
        let mut wrapped: Vec<_> = items
            .iter()
            .map(|&(cid, wseq, part, landed)| (cid, wseq, part, landed, Vec::new()))
            .collect();
        self.finish_early_land_batch_with_rearm(&mut wrapped);
    }

    /// Completes multiple early landings under one lock, clearing `lands_early` for every entry
    /// (including failed or superseded ones), calling `publish` at most once, and forwarding
    /// optional atomically re-armed `(page, pre_epoch, post_epoch)` stamps to `SsboContentCache`.
    #[expect(
        clippy::type_complexity,
        reason = "spelled out where it is used, and nowhere else"
    )]
    pub(super) fn finish_early_land_batch_with_rearm(
        &self,
        items: &mut [(
            u64,
            u64,
            &[(u64, u64)],
            bool,
            Vec<(
                viberden_types::PageIndex,
                viberden_types::ContentEpoch,
                viberden_types::ContentEpoch,
            )>,
        )],
    ) {
        if items.is_empty() {
            return;
        }
        let mut landed_syncs: Vec<(
            u64,
            u64,
            Vec<usize>,
            Vec<viberden_types::PageIndex>,
            Vec<(
                viberden_types::PageIndex,
                viberden_types::ContentEpoch,
                viberden_types::ContentEpoch,
            )>,
        )> = Vec::new();
        {
            let mut guard = self.records();
            let mut any_published = false;
            let mut landed_non_report = false;
            for (content_id, expected_write_seq, part, landed, rearmed) in items.iter_mut() {
                let content_id = *content_id;
                let expected_write_seq = *expected_write_seq;
                let part = *part;
                let landed = *landed;
                guard.set_lands_early(content_id, false);
                if landed
                    && (guard.get(content_id))
                        .is_some_and(|rec| rec.write_seq() == expected_write_seq)
                {
                    if let Some(taken) = guard.take_part(content_id, part)
                        && !is_report_page_id(content_id)
                    {
                        landed_non_report = true;
                        let regions = regions_from_segments(taken.phys_segments());
                        let pages = pages_from_segments(taken.phys_segments());
                        let stamps = std::mem::take(rearmed);
                        landed_syncs.push((taken.entry_base, content_id, regions, pages, stamps));
                    }
                    any_published = true;
                }
            }
            if landed_non_report {
                self.land_gen.fetch_add(1, Ordering::Release);
            }
            if any_published {
                self.publish_inner(&guard, landed_non_report);
            }
        }
        // Push host syncs only AFTER `publish` releases the records lock.
        for (entry_base, content_id, regions, pages, rearmed_stamps) in landed_syncs {
            self.push_host_sync_regions_with_rearm(
                entry_base,
                content_id,
                regions,
                pages,
                rearmed_stamps,
            );
        }
    }

    #[cfg(test)]
    pub(super) fn insert_dirty_spans(
        &self,
        entry_base: u64,
        content_id: u64,
        write_seq: u64,
        add_spans: &[(u64, u64)],
        add_exact_spans: &[(u64, u64)],
        add_segments: &[(u64, u64, u64)],
    ) -> AddedSpans {
        self.insert_dirty_spans_bounded(
            entry_base,
            content_id,
            write_seq,
            add_spans,
            add_exact_spans,
            add_segments,
            true,
        )
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "records dirty page spans, exact byte spans, segments, op_seq, written_meta, and boundedness"
    )]
    pub(super) fn insert_dirty_spans_with_op(
        &self,
        entry_base: u64,
        content_id: u64,
        write_seq: u64,
        add_spans: &[(u64, u64)],
        add_exact_spans: &[(u64, u64)],
        add_segments: &[(u64, u64, u64)],
        write_bounded: bool,
        op_seq: u64,
        written_meta: Option<Arc<WrittenBufferMeta>>,
    ) -> AddedSpans {
        let mut guard = self.records();
        let is_report = is_report_page_id(content_id);
        let mut report_overlaps_entry_va = false;
        for &(s, e) in add_spans {
            if e > s {
                let va = entry_base.saturating_add(s);
                let span_len = e.saturating_sub(s);
                self.va_bloom.insert_range(va, span_len);
                self.widen_va_bbox(va, span_len);
                if is_report {
                    self.report_va_min.fetch_min(va, Ordering::AcqRel);
                    self.report_va_max
                        .fetch_max(va.saturating_add(span_len), Ordering::AcqRel);
                    if !report_overlaps_entry_va
                        && self.may_overlap_entry_va_lockfree(va, span_len)
                    {
                        report_overlaps_entry_va = true;
                    }
                }
            }
        }
        for &(_, pa, len) in add_segments {
            if len > 0 {
                let end = pa.saturating_add(len);
                self.pa_bloom.insert_range(pa, len);
                self.phys_bbox_min.fetch_min(pa, Ordering::AcqRel);
                self.phys_bbox_max.fetch_max(end, Ordering::AcqRel);
                if is_report {
                    self.report_phys_min.fetch_min(pa, Ordering::AcqRel);
                    self.report_phys_max.fetch_max(end, Ordering::AcqRel);
                }
            }
        }
        let mut entry_va_len = 0_u64;
        if let Some(ref meta) = written_meta {
            entry_va_len = meta.entry_len;
        }
        let cur_frame = self.frame_seq();
        if let Some(rec) = guard.get_mut(content_id) {
            rec.written_again_at(write_seq, cur_frame);
            rec.write_bounded &= write_bounded;
            let bounds_change = rec.note_write_op(
                op_seq,
                add_exact_spans,
                written_meta.as_ref().map(Arc::clone),
            );
            self.apply_meta_bounds_change(&guard, content_id, entry_base, bounds_change);
        }
        if let Some(added) = self.add_to_record(
            &mut guard,
            content_id,
            add_spans,
            add_exact_spans,
            add_segments,
        ) {
            return added;
        }
        let buffer = (entry_base, content_id, write_seq);
        let mut record = DirtySsboRecord::new(buffer, add_spans, add_exact_spans, add_segments);
        record.write_bounded = write_bounded;
        record.set_written_frame(cur_frame);
        let _ = record.note_write_op(op_seq, add_exact_spans, written_meta);
        let held = record.held();
        let new_phys = Arc::clone(record.exact_phys_ranges());
        let last_op_seq = record.last_op_seq_handle();
        let record_gen = record.record_gen_handle();
        let record_gen_val = record.record_gen();
        let write_seq_handle = record.write_seq_handle();
        let written_frame = record.written_frame_handle();
        guard.insert(record);
        if !is_report_page_id(content_id) && entry_va_len > 0 {
            self.widen_entry_va_bounds(entry_base, entry_va_len);
        }
        self.count.store(guard.len() as u64, Ordering::Release);
        self.drop_overlays_of_others(&mut guard, content_id, &new_phys);
        let before = self.mutation_gen();
        let inval_gen = self.non_report_inval_gen();
        let affect_non_report = !is_report || report_overlaps_entry_va;
        AddedSpans {
            held,
            new_phys,
            landing: None,
            index_gens: (before, self.next_mutation_and_pages_gen(affect_non_report)),
            inval_gen,
            last_op_seq,
            record_gen,
            record_gen_val,
            write_seq: write_seq_handle,
            written_frame,
        }
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "records dirty page spans, exact byte spans, segments, and whether write extent was proven bounded"
    )]
    #[cfg(test)]
    pub(super) fn insert_dirty_spans_bounded(
        &self,
        entry_base: u64,
        content_id: u64,
        write_seq: u64,
        add_spans: &[(u64, u64)],
        add_exact_spans: &[(u64, u64)],
        add_segments: &[(u64, u64, u64)],
        write_bounded: bool,
    ) -> AddedSpans {
        self.insert_dirty_spans_with_op(
            entry_base,
            content_id,
            write_seq,
            add_spans,
            add_exact_spans,
            add_segments,
            write_bounded,
            0,
            None,
        )
    }

    fn next_mutation_gen(&self) -> u64 {
        self.mutation_gen
            .fetch_add(1, Ordering::Release)
            .wrapping_add(1)
    }

    fn next_mutation_and_pages_gen(&self, affect_non_report: bool) -> u64 {
        self.dirty_pages_gen.fetch_add(1, Ordering::Release);
        if affect_non_report {
            self.non_report_dirty_pages_gen
                .fetch_add(1, Ordering::Release);
        }
        self.next_mutation_gen()
    }

    /// Single-lock fast path combining page ownership check, overlay trimming, and report growth.
    /// Returns `None` when another record owns `frame` or when `require_existing` is `true` and
    /// `content_id` is absent.
    #[cfg(test)]
    pub(super) fn try_insert_report(
        &self,
        content_id: u64,
        page_frame: (u64, u64),
        span: (u64, u64),
        write_seq: u64,
        require_existing: bool,
    ) -> Option<AddedReport> {
        self.try_insert_report_with_op(content_id, page_frame, span, write_seq, require_existing, 0)
    }

    /// Like [`Self::try_insert_report`], recording `op_seq` on the report record so split-mode
    /// §5.4 Rules 4 & 5 respect deferred `ZPass` report ordering.
    pub(super) fn try_insert_report_with_op(
        &self,
        content_id: u64,
        (page, frame): (u64, u64),
        span: (u64, u64),
        write_seq: u64,
        require_existing: bool,
        op_seq: u64,
    ) -> Option<AddedReport> {
        let page_range = [(frame, REPORT_PAGE_BYTES)];
        let mut guard = self.records();
        if let Some(rec) = guard.get_mut(content_id)
            && rec.whole_page_registered
        {
            let mut cleared_overlay = false;
            if self.has_pending_overlays_for(content_id) {
                let before = rec.total_overlay_runs();
                cut_overlays(&mut rec.pending_overlays, span);
                let after = rec.total_overlay_runs();
                self.adjust_undelivered_overlay_runs(before, after);
                cleared_overlay = rec.pending_overlays.is_empty();
            }
            rec.written_again(write_seq);
            rec.note_report_op(op_seq);
            let early_landing = rec.lands_early();
            let grew = rec.extend_report_exact_span_inline(span);
            let lockfree_handles = (!early_landing).then(|| {
                (
                    rec.record_gen_handle(),
                    rec.record_gen(),
                    rec.write_seq_handle(),
                    rec.last_op_seq_handle(),
                )
            });
            if grew {
                guard.invalidate_overlay_cache();
                let _ = self.next_mutation_gen();
            }
            if cleared_overlay {
                self.publish_overlays(&guard);
            }
            return Some(AddedReport {
                is_new_record: false,
                allow_whole_page: false,
                whole_page_registered: true,
                new_phys: AddedReportPhys::Empty,
                early_landing,
                landing: None,
                lockfree_handles,
            });
        }
        if guard.pages().any_other_on(&page_range, content_id) {
            return None;
        }
        if let Some(rec) = guard.get_mut(content_id) {
            let mut cleared_overlay = false;
            if self.has_pending_overlays_for(content_id) {
                let before = rec.total_overlay_runs();
                cut_overlays(&mut rec.pending_overlays, span);
                let after = rec.total_overlay_runs();
                self.adjust_undelivered_overlay_runs(before, after);
                cleared_overlay = rec.pending_overlays.is_empty();
            }
            rec.written_again(write_seq);
            rec.note_report_op(op_seq);
            let early_landing = rec.lands_early();
            if cleared_overlay {
                self.publish_overlays(&guard);
            }
            let new_phys = guard.extend_report_exact_span(content_id, span)?;
            if !new_phys.is_empty() {
                let ovl_entry = self.may_overlap_entry_va_lockfree(page, 4096);
                let _ = self.next_mutation_and_pages_gen(ovl_entry);
            }
            let landing = early_landing.then(|| {
                guard.get(content_id).map_or_else(
                    || Arc::from(new_phys.as_slice()),
                    |r| Arc::clone(r.exact_phys_ranges()),
                )
            });
            return Some(AddedReport {
                is_new_record: false,
                allow_whole_page: false,
                whole_page_registered: false,
                new_phys,
                early_landing,
                landing,
                lockfree_handles: None,
            });
        }
        if require_existing {
            return None;
        }
        let cur_frame = self.frame_seq.load(Ordering::Relaxed);
        let allow_whole_page = !guard.is_exact_report_page(frame, cur_frame);
        drop(guard);
        let whole = (0, REPORT_PAGE_BYTES);
        // The end of a landing frees the page from its producer, which must not undo this report.
        self.in_flight.wait_for_other_threads(&page_range, false);
        let added = self.insert_dirty_spans_with_op(
            page,
            content_id,
            write_seq,
            &[whole],
            &[span],
            &[(0, frame, REPORT_PAGE_BYTES)],
            true,
            op_seq,
            None,
        );
        let lockfree_handles = (allow_whole_page && added.landing.is_none()).then(|| {
            (
                added.record_gen,
                added.record_gen_val,
                added.write_seq,
                added.last_op_seq,
            )
        });
        Some(AddedReport {
            is_new_record: true,
            allow_whole_page,
            whole_page_registered: false,
            new_phys: AddedReportPhys::Multi(added.new_phys),
            early_landing: added.landing.is_some(),
            landing: added.landing,
            lockfree_handles,
        })
    }

    /// Whether writes to the buffer `content_id` are yet to reach guest RAM: they are registered, or
    /// a landing took them and still reads them from the buffer.
    pub(super) fn owes_memory(&self, content_id: u64) -> bool {
        // A landing takes records, and gives them back, with the lock held.
        let guard = self.records();
        guard.get(content_id).is_some() || self.in_flight.holds(content_id)
    }

    /// Forgets what the CPU wrote at `written`, in memory, for the other buffers: `content_id` is
    /// written there after it. Memory has those bytes too.
    fn drop_overlays_of_others(
        &self,
        records: &mut DirtyRecords,
        content_id: u64,
        written: &[(u64, u64)],
    ) {
        if self.undelivered_overlay_runs.load(Ordering::Acquire) == 0 {
            return;
        }
        for id in records.pages().on(written) {
            let Some(record) = records.get_mut(id).filter(|r| r.content_id != content_id) else {
                continue;
            };
            if !record.has_undelivered_overlays() {
                continue;
            }
            let before = record.total_overlay_runs();
            for &(offset, address, len) in Arc::clone(record.phys_segments()).iter() {
                for &(start, written) in written {
                    let from = start.max(address);
                    let to = (start.saturating_add(written)).min(address.saturating_add(len));
                    if from < to {
                        let place = |at: u64| offset.saturating_add(at.saturating_sub(address));
                        record.cut_all_overlays((place(from), place(to)));
                    }
                }
            }
            let after = record.total_overlay_runs();
            self.adjust_undelivered_overlay_runs(before, after);
        }
        self.debug_assert_undelivered_runs(records);
    }

    /// Whether a record may be on the pages of this range, without a lock.
    pub(super) fn may_overlap_va_lockfree(&self, va: u64, len: u64) -> bool {
        len > 0
            && self.count.load(Ordering::Acquire) != 0
            && va < self.va_bbox_max.load(Ordering::Acquire)
            && self.va_bbox_min.load(Ordering::Acquire) < va.saturating_add(len)
            && self.va_bloom.may_overlap_range(va, len)
    }

    pub(super) fn overlaps_va(&self, va: u64, len: u64) -> bool {
        self.may_overlap_va_lockfree(va, len) && self.records().pages_va().any_on(&[(va, len)])
    }

    /// Whether any GPU-dirty SSBO record overlapping `[va, va + len)` currently carries pending
    /// CPU/inline overlays (diagnostic for M15 Stage 3 overlay ordering).
    pub(super) fn overlaps_va_with_pending_overlays(&self, va: u64, len: u64) -> bool {
        if !self.may_overlap_va_lockfree(va, len) {
            return false;
        }
        let guard = self.records();
        guard.pages_va().on(&[(va, len)]).iter().any(|&id| {
            guard
                .get(id)
                .is_some_and(|rec| !rec.pending_overlays.is_empty())
        })
    }

    /// Whether the GPU wrote bytes of this range. Others on their pages do not count.
    pub(super) fn overlaps_exact_va(&self, va: u64, len: u64) -> bool {
        self.may_overlap_va_lockfree(va, len) && self.records().any_exact_va_on(va, len)
    }

    /// Whether the GPU wrote bytes of this range strictly before command `op_seq`.
    pub(super) fn overlaps_exact_va_before(&self, va: u64, len: u64, op_seq: u64) -> bool {
        self.may_overlap_va_lockfree(va, len) && self.records().any_exact_va_before(va, len, op_seq)
    }

    /// Batched version of [`Self::overlaps_exact_va_before`] returning `(overlaps_exact, overlaps_any_page)`
    /// with lock-free per-range pre-filtering and at most ONE mutex acquisition across `ranges`.
    pub(super) fn overlaps_exact_or_page_va_before(
        &self,
        ranges: &[(viberden_types::GpuVAddr, viberden_types::ByteLen)],
        op_seq: u64,
    ) -> (bool, bool) {
        if ranges.is_empty() || self.count.load(Ordering::Acquire) == 0 {
            return (false, false);
        }
        let va_min = self.va_bbox_min.load(Ordering::Acquire);
        let va_max = self.va_bbox_max.load(Ordering::Acquire);
        if va_min >= va_max {
            return (false, false);
        }
        let mut stack_cands = [(0_u64, 0_u64); 16];
        let mut stack_len = 0_usize;
        let mut heap_cands: Vec<(u64, u64)> = Vec::new();
        for &(va, len) in ranges {
            let va_u64 = va.get();
            let len_u64 = len.get();
            if len_u64 == 0
                || va_u64 >= va_max
                || va_min >= va_u64.saturating_add(len_u64)
                || !self.va_bloom.may_overlap_range(va_u64, len_u64)
            {
                continue;
            }
            if heap_cands.is_empty()
                && let Some(slot) = stack_cands.get_mut(stack_len)
            {
                *slot = (va_u64, len_u64);
                stack_len = stack_len.saturating_add(1);
            } else {
                if heap_cands.is_empty() {
                    heap_cands.extend_from_slice(stack_cands.get(..stack_len).unwrap_or(&[]));
                }
                heap_cands.push((va_u64, len_u64));
            }
        }
        let cands: &[(u64, u64)] = if heap_cands.is_empty() {
            stack_cands.get(..stack_len).unwrap_or(&[])
        } else {
            heap_cands.as_slice()
        };
        if cands.is_empty() {
            return (false, false);
        }
        self.records().any_exact_or_page_va_before(cands, op_seq)
    }

    /// Start and buffer of the only record on the pages of this range, and whether the GPU wrote all
    /// of it.
    pub(super) fn sole_overlapping_record(&self, va: u64, len: u64) -> Option<(u64, u64, bool)> {
        if !self.may_overlap_va_lockfree(va, len) {
            return None;
        }
        let guard = self.records();
        let id = guard.pages_va().sole_id_on(&[(va, len)])?;
        let record = guard.get(id)?;
        let end = va.saturating_add(len);
        let fully_covered = record.exact_dirty_spans().iter().any(|&(from, to)| {
            record.entry_base.saturating_add(from) <= va
                && end <= record.entry_base.saturating_add(to)
        });
        Some((record.entry_base, id, fully_covered))
    }

    /// Like [`Self::sole_overlapping_record`], additionally returning a whole-record lock-free
    /// cache snapshot when `id` is the sole dirty record across `[entry_base .. entry_base + span_end)`
    /// and has `<= 4` page-dirty spans and `<= 4` exact-dirty spans.
    #[expect(
        clippy::type_complexity,
        reason = "internal tuple returning sole-record match plus inline whole-entry spans for lock-free VB memo"
    )]
    pub(super) fn sole_overlapping_record_with_entry_spans(
        &self,
        va: u64,
        len: u64,
    ) -> Option<(
        u64,
        u64,
        bool,
        Option<(u64, [(u64, u64); 4], u8, [(u64, u64); 4], u8)>,
    )> {
        if !self.may_overlap_va_lockfree(va, len) {
            return None;
        }
        let guard = self.records();
        let id = guard.pages_va().sole_id_on(&[(va, len)])?;
        let record = guard.get(id)?;
        let end = va.saturating_add(len);
        let exact_spans = record.exact_dirty_spans();
        let fully_covered = exact_spans.iter().any(|&(from, to)| {
            record.entry_base.saturating_add(from) <= va
                && end <= record.entry_base.saturating_add(to)
        });
        let dirty_spans = record.dirty_spans();
        let entry_cache = if !dirty_spans.is_empty()
            && dirty_spans.len() <= 4
            && exact_spans.len() <= 4
            && let Some(&(_, span_end)) = dirty_spans.last()
            && span_end > 0
            && guard
                .pages_va()
                .sole_id_on(&[(record.entry_base, span_end)])
                == Some(id)
        {
            let mut d_arr = [(0_u64, 0_u64); 4];
            for (dst, &sp) in d_arr.iter_mut().zip(dirty_spans.iter()) {
                *dst = sp;
            }
            let mut e_arr = [(0_u64, 0_u64); 4];
            for (dst, &sp) in e_arr.iter_mut().zip(exact_spans.iter()) {
                *dst = sp;
            }
            Some((
                span_end,
                d_arr,
                dirty_spans.len() as u8,
                e_arr,
                exact_spans.len() as u8,
            ))
        } else {
            None
        };
        Some((record.entry_base, id, fully_covered, entry_cache))
    }

    /// Whether the GPU wrote bytes on these pages that are not in guest RAM yet, including those
    /// that another thread is landing right now.
    pub(super) fn overlaps_phys(&self, phys_ranges: &[(u64, u64)]) -> bool {
        // Records first: a landing is registered before its record leaves the index.
        self.overlaps_record_pages(phys_ranges)
            || self.in_flight.overlaps_other_thread(phys_ranges, false)
    }

    /// Whether a record may be on the pages of these ranges, without a lock.
    pub(super) fn may_overlap_phys(&self, phys_ranges: &[(u64, u64)]) -> bool {
        if phys_ranges.is_empty() || self.count.load(Ordering::Acquire) == 0 {
            return false;
        }
        let first = self.phys_bbox_min.load(Ordering::Acquire);
        let last = self.phys_bbox_max.load(Ordering::Acquire);
        phys_ranges.iter().any(|&(start, len)| {
            start < last
                && first < start.saturating_add(len)
                && self.pa_bloom.may_overlap_range(start, len)
        })
    }

    /// Lock-free conservative overlap check for a single physical range `[start, start + len)`
    /// against both active dirty SSBO/report records AND in-flight landings. Returns `false` only
    /// when guaranteed disjoint so `verify_constants_ahead_batch` can decouple `dirty_ssbos` from
    /// `cbuf_not_owed_pages` resets.
    #[inline]
    pub(super) fn may_overlap_phys_single_lockfree(&self, start: u64, len: u64) -> bool {
        if len == 0 {
            return false;
        }
        let record_hit = self.count.load(Ordering::Acquire) != 0
            && start < self.phys_bbox_max.load(Ordering::Acquire)
            && self.phys_bbox_min.load(Ordering::Acquire) < start.saturating_add(len)
            && self.pa_bloom.may_overlap_range(start, len);
        record_hit || self.in_flight.may_overlap_phys_lockfree(start, len)
    }

    /// Lock-free snapshot of `(has_records, has_in_flight, phys_bbox_min, phys_bbox_max)` hoisted
    /// once per batch so per-cbuf loops avoid repeating 4 atomic `Acquire` loads per binding.
    #[inline]
    pub(super) fn phys_bbox_snapshot_lockfree(&self) -> (bool, bool, u64, u64) {
        let has_records = self.count.load(Ordering::Acquire) != 0;
        let (first, last) = if has_records {
            (
                self.phys_bbox_min.load(Ordering::Acquire),
                self.phys_bbox_max.load(Ordering::Acquire),
            )
        } else {
            (u64::MAX, 0)
        };
        // Records first: a landing is registered before its record leaves the index.
        (has_records, self.in_flight.count() != 0, first, last)
    }

    /// Lock-free physical bloom check for a range already confirmed to fall within
    /// `[phys_bbox_min, phys_bbox_max)`. A record that left the index since that was asked may still
    /// be on its way to memory, so in-flight landings are checked via their lock-free bbox+bloom.
    #[inline]
    pub(super) fn pa_bloom_may_overlap_lockfree(&self, start: u64, len: u64) -> bool {
        len > 0
            && (self.pa_bloom.may_overlap_range(start, len)
                || self.in_flight.may_overlap_phys_lockfree(start, len))
    }

    /// Lock-free conservative physical overlap check against active in-flight landings only.
    #[inline]
    pub(super) fn in_flight_may_overlap_phys_lockfree(&self, start: u64, len: u64) -> bool {
        self.in_flight.may_overlap_phys_lockfree(start, len)
    }

    pub(super) fn overlaps_record_pages(&self, phys_ranges: &[(u64, u64)]) -> bool {
        if !self.may_overlap_phys(phys_ranges) {
            return false;
        }
        let guard = self.records();
        if let Some(op_p) = current_image_op_seq() {
            guard.pages().any_id_on(phys_ranges, |id| {
                guard
                    .get(id)
                    .is_some_and(|rec| rec.page_phys_overlaps_before(phys_ranges, op_p))
            })
        } else {
            guard.pages().any_on(phys_ranges)
        }
    }

    /// Classifies `phys_ranges` in a single lock-free pre-check and at most one `records()` lock,
    /// fusing [`Self::overlaps_non_report_exact_phys_or_in_flight`] and
    /// [`Self::overlaps_report_exact_phys`] for `try_read_reports_nonblocking`.
    pub(super) fn classify_report_phys_overlap(
        &self,
        phys_ranges: &[(u64, u64)],
    ) -> ReportPhysOverlap {
        // Records first: a landing is registered before its record leaves the index.
        let in_records = self.classify_report_records(phys_ranges);
        if self.in_flight.overlaps_other_thread(phys_ranges, true) {
            return ReportPhysOverlap::NonReportOrInFlight;
        }
        in_records
    }

    fn classify_report_records(&self, phys_ranges: &[(u64, u64)]) -> ReportPhysOverlap {
        if !self.may_overlap_phys(phys_ranges) {
            return ReportPhysOverlap::None;
        }
        let guard = self.records();
        let mut saw_report = false;
        let non_report = guard.pages().any_id_on(phys_ranges, |id| {
            guard.get(id).is_some_and(|rec| {
                if is_report_page_id(id) {
                    if rec.exact_phys_overlaps(phys_ranges) {
                        if rec.has_undelivered_overlays() {
                            return true;
                        }
                        saw_report = true;
                    }
                    false
                } else {
                    rec.exact_phys_overlaps(phys_ranges)
                }
            })
        });
        if non_report {
            ReportPhysOverlap::NonReportOrInFlight
        } else if saw_report {
            ReportPhysOverlap::ReportOnly
        } else {
            ReportPhysOverlap::None
        }
    }

    /// Returns `true` if `phys_ranges` overlaps an in-flight landing, any non-report GPU-dirty
    /// SSBO's exact written bytes, or any report record with undelivered CPU write overlays.
    pub(super) fn overlaps_non_report_exact_phys_or_in_flight(
        &self,
        phys_ranges: &[(u64, u64)],
    ) -> bool {
        // Records first: a landing is registered before its record leaves the index.
        let in_records = self.may_overlap_phys(phys_ranges) && {
            let guard = self.records();
            guard.pages().any_id_on(phys_ranges, |id| {
                guard.get(id).is_some_and(|rec| {
                    if is_report_page_id(id) {
                        rec.has_undelivered_overlays() && rec.exact_phys_overlaps(phys_ranges)
                    } else {
                        rec.exact_phys_overlaps(phys_ranges)
                    }
                })
            })
        };
        in_records || self.in_flight.overlaps_other_thread(phys_ranges, true)
    }

    /// Whether another thread is bringing bytes of `phys_ranges` to memory. Ask this after the
    /// questions about records: a landing is registered before its record leaves the index.
    pub(super) fn another_thread_lands(&self, phys_ranges: &[(u64, u64)]) -> bool {
        self.in_flight.overlaps_other_thread(phys_ranges, true)
    }

    /// Returns `true` if `phys_ranges` overlaps the exact written byte spans of any active GPU
    /// `ZPass` report page.
    pub(super) fn overlaps_report_exact_phys(&self, phys_ranges: &[(u64, u64)]) -> bool {
        if !self.may_overlap_phys(phys_ranges) {
            return false;
        }
        let guard = self.records();
        guard.pages().any_id_on(phys_ranges, |id| {
            is_report_page_id(id)
                && guard
                    .get(id)
                    .is_some_and(|rec| rec.exact_phys_overlaps(phys_ranges))
        })
    }

    /// Who has the 8 bytes at each of `offsets` in a page of reports: memory, or reports that did
    /// not land yet. `None` when a report covers only part of a slot.
    pub(super) fn report_slots_waiting(
        &self,
        page_id: u64,
        offsets: [u16; 2],
    ) -> Option<[bool; 2]> {
        if self.count.load(Ordering::Acquire) == 0 {
            return Some([false; 2]);
        }
        let guard = self.records();
        let Some(rec) = guard.get(page_id) else {
            return Some([false; 2]);
        };
        let mut waiting = [false; 2];
        for (waits, offset) in waiting.iter_mut().zip(offsets) {
            let start = u64::from(offset);
            *waits = match rec.exact_cover(start, start.saturating_add(8)) {
                SpanCover::Nothing => false,
                SpanCover::Part => return None,
                SpanCover::All => true,
            };
        }
        Some(waiting)
    }

    /// Returns `true` if `phys_ranges` overlaps the exact compute-written byte spans of any
    /// GPU-dirty SSBO (avoiding sub-page false sharing on read-only bus accesses), including
    /// those that another thread is landing right now.
    pub(super) fn overlaps_exact_phys(&self, phys_ranges: &[(u64, u64)]) -> bool {
        self.overlaps_record_bytes(phys_ranges)
            || self.in_flight.overlaps_other_thread(phys_ranges, true)
    }

    /// Marks every `Pending` item in `items` that overlaps exact compute-written SSBO bytes or an
    /// active in-flight landing from another thread as `Skipped`, taking `self.records()` at most
    /// once for the entire batch.
    pub(super) fn mark_overlaps_exact_phys_hot_batch(
        &self,
        env_min: u64,
        env_max: u64,
        items: &mut [viberden_gpu_core::maxwell::HotPageDiffItem<'_>],
    ) {
        if items.is_empty() || env_min >= env_max {
            return;
        }
        let env = [(env_min, env_max.saturating_sub(env_min))];
        // Records first: a landing is registered before its record leaves the index.
        self.mark_overlaps_exact_records_hot_batch(&env, items);
        if self.in_flight.overlaps_other_thread(&env, true) {
            for item in items.iter_mut() {
                if matches!(
                    item.outcome,
                    viberden_gpu_core::maxwell::HotPageDiffOutcome::Pending
                ) {
                    let single = [(item.phys_addr, item.shadow.len() as u64)];
                    if self.in_flight.overlaps_other_thread(&single, true) {
                        item.outcome = viberden_gpu_core::maxwell::HotPageDiffOutcome::Skipped;
                    }
                }
            }
        }
    }

    fn mark_overlaps_exact_records_hot_batch(
        &self,
        env: &[(u64, u64)],
        items: &mut [viberden_gpu_core::maxwell::HotPageDiffItem<'_>],
    ) {
        if !self.may_overlap_phys(env) {
            return;
        }
        let guard = self.records();
        let op_p_opt = current_image_op_seq();
        for item in items.iter_mut() {
            if !matches!(
                item.outcome,
                viberden_gpu_core::maxwell::HotPageDiffOutcome::Pending
            ) {
                continue;
            }
            let len = item.shadow.len() as u64;
            if len == 0 {
                continue;
            }
            let single = [(item.phys_addr, len)];
            let hit = if let Some(op_p) = op_p_opt {
                guard.pages().any_id_on(&single, |id| {
                    guard
                        .get(id)
                        .is_some_and(|rec| rec.exact_phys_overlaps_before(&single, op_p))
                })
            } else {
                guard.any_exact_phys_on(&single)
            };
            if hit {
                item.outcome = viberden_gpu_core::maxwell::HotPageDiffOutcome::Skipped;
            }
        }
    }

    fn overlaps_record_bytes(&self, phys_ranges: &[(u64, u64)]) -> bool {
        if !self.may_overlap_phys(phys_ranges) {
            return false;
        }
        let guard = self.records();
        if let Some(op_p) = current_image_op_seq() {
            guard.pages().any_id_on(phys_ranges, |id| {
                guard
                    .get(id)
                    .is_some_and(|rec| rec.exact_phys_overlaps_before(phys_ranges, op_p))
            })
        } else {
            guard.any_exact_phys_on(phys_ranges)
        }
    }

    /// Classifies dirty SSBO records overlapping `phys_ranges` at `ImageStage` command `cur_op`.
    /// Returns `None` if an in-flight landing or any write with `op < cur_op` overlaps
    /// `phys_ranges`; otherwise returns `Some((allowed_producer_ids, earliest_future_op_seq))`.
    pub(super) fn future_ssbo_producers_for_image_read(
        &self,
        cur_op: u64,
        phys_ranges: &[(u64, u64)],
    ) -> Option<(Vec<u64>, Option<u64>)> {
        if phys_ranges.is_empty() {
            return Some((Vec::new(), None));
        }
        // Records first: a landing is registered before its record leaves the index.
        let in_records = self.future_ssbo_producers_in_records(cur_op, phys_ranges)?;
        (!self.in_flight.overlaps_other_thread(phys_ranges, true)).then_some(in_records)
    }

    fn future_ssbo_producers_in_records(
        &self,
        cur_op: u64,
        phys_ranges: &[(u64, u64)],
    ) -> Option<(Vec<u64>, Option<u64>)> {
        if !self.may_overlap_phys(phys_ranges) {
            return Some((Vec::new(), None));
        }
        let guard = self.records();
        let mut allowed_ids = Vec::new();
        let mut min_future: Option<u64> = None;
        for id in guard.pages().on(phys_ranges) {
            let Some(rec) = guard.get(id) else {
                continue;
            };
            let future_op = rec.classify_phys_overlap_at_op(phys_ranges, cur_op).ok()?;
            if let Some(op) = future_op {
                allowed_ids.push(ssbo_producer_id(id));
                min_future = Some(min_future.map_or(op, |m| m.min(op)));
            }
        }
        Some((allowed_ids, min_future))
    }

    /// Returns `true` iff every non-empty range in `phys_ranges` is fully covered by active
    /// page-aligned dirty SSBO records (proving the `Producer` page is owned by `DirtySsboIndex`),
    /// none of those records is mid-early-land (`block_overlays == true`), and NO dirty SSBO
    /// record's exact compute-written byte spans overlap `phys_ranges`.
    pub(super) fn can_bypass_exact_read(&self, phys_ranges: &[(u64, u64)]) -> bool {
        if phys_ranges.is_empty() || self.count.load(Ordering::Acquire) == 0 {
            return false;
        }
        let guard = self.records();
        if self.in_flight.overlaps_other_thread(phys_ranges, false) {
            return false;
        }
        if guard.any_exact_phys_on(phys_ranges) {
            return false;
        }
        let read = |&&(_, len): &&(u64, u64)| len > 0;
        phys_ranges.iter().filter(read).all(|&(start, len)| {
            let end = start.saturating_add(len);
            let there = guard.pages().on(&[(start, len)]);
            let mut owned = false;
            for record in there.iter().filter_map(|&id| guard.get(id)) {
                if record.lands_early() {
                    return false;
                }
                let holds =
                    |&(from, len): &(u64, u64)| from <= start && end <= from.saturating_add(len);
                owned |= record.phys_ranges().iter().any(holds);
            }
            owned
        })
    }

    /// The bytes of its window, in order, that only the buffer `content_id` has.
    pub(super) fn written_of(&self, content_id: u64) -> Vec<(u64, u64)> {
        let mut out = Vec::new();
        self.copy_written_of_into(content_id, &mut out);
        out
    }

    /// Copies the exact GPU-written spans of `content_id` into `out`, reusing its capacity.
    pub(super) fn copy_written_of_into(&self, content_id: u64, out: &mut Vec<(u64, u64)>) {
        out.clear();
        if self.count.load(Ordering::Acquire) == 0 {
            return;
        }
        let guard = self.records();
        if let Some(record) = guard.get(content_id) {
            out.extend_from_slice(record.exact_dirty_spans());
        }
    }

    /// Classifies each window-relative `(start, end)` interval in `intervals` against `content_id`'s
    /// active GPU-written spans:
    /// - `0`: disjoint from GPU writes (safe to diff against guest RAM)
    /// - `1`: 100% covered by GPU writes (`written_covered` — GPU owns the entire interval)
    /// - `2`: partially overlapped by GPU writes (caller diffs `beside = span \ out_written`)
    ///
    /// Populates `out_written` with `record.exact_dirty_spans()` only when at least one interval
    /// is classified as `2`, and returns `land_gen` captured under the records lock.
    #[inline]
    pub(super) fn classify_spans_written(
        &self,
        content_id: u64,
        intervals: &[(u64, u64)],
        out_states: &mut [u8],
        out_written: &mut Vec<(u64, u64)>,
    ) -> u64 {
        out_written.clear();
        let land_gen = self.land_gen();
        if intervals.is_empty() || self.count.load(Ordering::Acquire) == 0 {
            out_states.fill(0);
            return land_gen;
        }
        let guard = self.records();
        let Some(record) = guard.get(content_id) else {
            out_states.fill(0);
            return land_gen;
        };
        let spans = record.exact_dirty_spans();
        if spans.is_empty() {
            out_states.fill(0);
            return land_gen;
        }
        let mut any_partial = false;
        for (&(start, end), dst) in intervals.iter().zip(out_states.iter_mut()) {
            if start >= end {
                *dst = 0;
                continue;
            }
            let idx = spans.partition_point(|&(_, e)| e <= start);
            match spans.get(idx) {
                Some(&(s, e)) if s < end => {
                    if s <= start && e >= end {
                        *dst = 1;
                    } else {
                        *dst = 2;
                        any_partial = true;
                    }
                }
                _ => *dst = 0,
            }
        }
        if any_partial {
            out_written.extend_from_slice(spans);
        }
        self.land_gen()
    }

    /// Copies of what [`Self::take_overlapping_phys`] would take, which stays here.
    pub(super) fn look_at_phys(&self, phys_ranges: &[(u64, u64)]) -> TakenSsbos {
        let mut there = TakenSsbos::default();
        if self.may_overlap_phys(phys_ranges) {
            let guard = self.records();
            for id in guard.in_order(guard.pages().on(phys_ranges)) {
                if let Some((record, pieces)) = guard.look_for(id, phys_ranges) {
                    there.add(record, pieces, false);
                }
            }
        }
        there
    }

    /// Returns the maximum `last_op_seq` among dirty SSBO records overlapping `phys_ranges`,
    /// without taking ownership or creating an `InFlightLand` (`docs/architecture.md` §5.4 Rule 5).
    #[must_use]
    pub(super) fn max_op_seq_overlapping_phys(
        &self,
        phys_ranges: &[(u64, u64)],
        exact: bool,
    ) -> u64 {
        if !self.may_overlap_phys(phys_ranges) {
            return 0;
        }
        let guard = self.records();
        let ids = if exact {
            guard.ids_exact_phys_on(phys_ranges)
        } else {
            guard.pages().on(phys_ranges)
        };
        let mut max_op = 0_u64;
        for id in ids {
            if let Some(rec) = guard.get(id) {
                max_op = max_op.max(rec.last_op_seq());
            }
        }
        max_op
    }

    /// Takes the parts of the records on these pages. Returns nothing when another thread was already
    /// landing them, and only after that landing reached guest RAM.
    pub(super) fn take_overlapping_phys(&self, phys_ranges: &[(u64, u64)]) -> TakenSsbos {
        self.take_overlapping_phys_inner(phys_ranges, false, None)
    }

    /// Like [`Self::take_overlapping_phys`], for the exact bytes the GPU wrote.
    pub(super) fn take_overlapping_exact_phys(&self, phys_ranges: &[(u64, u64)]) -> TakenSsbos {
        self.take_overlapping_phys_inner(phys_ranges, true, None)
    }

    /// Like [`Self::take_overlapping_phys`], with an explicit non-chasing `cutoff_op_seq`
    /// (`docs/architecture.md` §5.4 Rules 4 & 5).
    pub(super) fn take_overlapping_phys_at(
        &self,
        phys_ranges: &[(u64, u64)],
        exact: bool,
        cutoff_op_seq: Option<u64>,
    ) -> TakenSsbos {
        self.take_overlapping_phys_inner(phys_ranges, exact, cutoff_op_seq)
    }

    /// The records, once no other thread brings any of these bytes to memory.
    fn records_after_landings(
        &self,
        phys_ranges: &[(u64, u64)],
        exact: bool,
    ) -> MutexGuard<'_, DirtyRecords> {
        loop {
            let guard = self.records();
            if !self.in_flight.overlaps_other_thread(phys_ranges, exact) {
                return guard;
            }
            drop(guard);
            self.in_flight.wait_for_other_threads(phys_ranges, exact);
        }
    }

    /// Takes the pages of the buffers that are wholly on `overwritten`, for a command that writes
    /// every byte there: nobody needs what the GPU has of them. The other pages stay, and so do all
    /// of a buffer that a command after this one writes as well.
    pub(super) fn take_overwritten(&self, overwritten: &[(u64, u64)]) -> TakenSsbos {
        let mut taken = TakenSsbos::default();
        let pages = whole_pages(overwritten);
        if !self.may_overlap_phys(&pages) {
            return taken;
        }
        let command = current_image_op_seq();
        let mut guard = self.records_after_landings(&pages, false);
        let mut removed_any = false;
        for id in guard.in_order(guard.pages().on(&pages)) {
            if is_report_page_id(id) {
                continue;
            }
            let Some(record) = guard.get(id) else {
                continue;
            };
            if let Some(op_p) = command {
                if record.first_op_seq >= op_p {
                    continue;
                }
                if record.last_op_seq() >= op_p {
                    // DataStage already scheduled a newer write >= op_p on this SSBO; discard only
                    // the overwritten pre-op_p spans in `pages` and keep producer ownership alive
                    // for the newer write >= op_p without a synchronous GPU readback.
                    let part = record.spans_on_pages(&pages);
                    if part.is_empty() {
                        continue;
                    }
                    let pre_exact = record.exact_spans_before(op_p);
                    if pre_exact.is_empty() {
                        continue;
                    }
                    let pre_in_part = spans::within(&pre_exact, &part);
                    if pre_in_part.is_empty() {
                        continue;
                    }
                    let partial = record.on(&part);
                    if let Some(live) = guard.get_mut(id) {
                        live.clamp_ops_before_on(&part, op_p);
                    }
                    taken.add(partial, Vec::new(), true);
                    continue;
                }
            }
            let part = record.spans_on_pages(&pages);
            if let Some(record) = guard.take_part(id, &part) {
                taken.add(record, Vec::new(), false);
                removed_any = true;
            }
        }
        if !taken.records.is_empty() {
            taken.in_flight = Some(self.begin_land(&taken.records));
            self.land_gen.fetch_add(1, Ordering::Release);
            if removed_any {
                self.publish_inner(&guard, true);
            }
        }
        taken
    }

    fn take_overlapping_phys_inner(
        &self,
        phys_ranges: &[(u64, u64)],
        exact: bool,
        explicit_cutoff: Option<u64>,
    ) -> TakenSsbos {
        if phys_ranges.is_empty() || self.count() == 0 {
            return TakenSsbos::default();
        }
        let mut guard = self.records_after_landings(phys_ranges, exact);
        let ids = if exact {
            guard.ids_exact_phys_on(phys_ranges)
        } else {
            guard.pages().on(phys_ranges)
        };
        let there = guard.in_order(ids);
        if there.is_empty() {
            return TakenSsbos::default();
        }
        let op_p = explicit_cutoff
            .map(|c| c.saturating_add(1))
            .or_else(current_image_op_seq);
        let mut taken = TakenSsbos::default();
        let mut removed_any = false;
        let mut removed_non_report = false;
        for id in there {
            if let Some(op_p) = op_p {
                let Some(rec) = guard.get(id) else {
                    continue;
                };
                if rec.first_op_seq >= op_p {
                    continue;
                }
                if rec.last_op_seq() >= op_p {
                    let pre_exact = rec.exact_spans_before(op_p);
                    if pre_exact.is_empty() {
                        continue;
                    }
                    let (part, pieces) = rec.part_for(phys_ranges);
                    let pre_in_part = spans::within(&pre_exact, &part);
                    if pre_in_part.is_empty() {
                        continue;
                    }
                    if exact {
                        let pre_phys = clip_segments_to_spans(rec.phys_segments(), &pre_in_part);
                        let overlaps = phys_ranges.iter().any(|&(start, len)| {
                            let end = start.saturating_add(len);
                            pre_phys
                                .iter()
                                .any(|&(s, l)| start < s.saturating_add(l) && s < end)
                        });
                        if !overlaps {
                            continue;
                        }
                    }
                    let partial = rec.on(&part);
                    if let Some(live) = guard.get_mut(id) {
                        live.clamp_ops_before_on(&part, op_p);
                    }
                    taken.add(partial, pieces, true);
                    continue;
                }
            }
            if let Some((record, pieces)) = guard.take_for(id, phys_ranges) {
                if !is_report_page_id(id) {
                    removed_non_report = true;
                }
                taken.add(record, pieces, false);
                removed_any = true;
            }
        }
        if taken.records.is_empty() {
            return taken;
        }
        taken.in_flight = Some(self.begin_land(&taken.records));
        self.land_gen.fetch_add(1, Ordering::Release);
        if removed_any {
            self.publish_inner(&guard, removed_non_report);
        }
        taken
    }

    fn begin_land(&self, records: &[DirtySsboRecord]) -> InFlightLand {
        self.in_flight.begin(
            records
                .iter()
                .map(|r| TakenBuffer {
                    content_id: r.content_id,
                    pages: Arc::clone(r.phys_ranges()),
                    bytes: Arc::clone(r.exact_phys_ranges()),
                })
                .collect(),
        )
    }

    pub(super) fn take_all(&self) -> TakenSsbos {
        if self.count.load(Ordering::Acquire) == 0 {
            return TakenSsbos::default();
        }
        let mut guard = self.records();
        let records = guard.take();
        let keep_producer = vec![false; records.len()];
        let in_flight = (!records.is_empty()).then(|| self.begin_land(&records));
        if !records.is_empty() {
            self.land_gen.fetch_add(1, Ordering::Release);
        }
        self.publish(&guard);
        TakenSsbos {
            records,
            keep_producer,
            asked: Vec::new(),
            in_flight,
        }
    }

    /// Restores records taken by `take_overlapping_phys*`, handling both removed records
    /// (`keep_producer == false`) and partial pre-`P` snapshots (`keep_producer == true`, which
    /// stayed in the index and only need their pre-`P` `dirty_span_ops` / `first_op_seq` reverted).
    pub(super) fn restore_taken_records(
        &self,
        records: Vec<DirtySsboRecord>,
        keep_producer: &[bool],
    ) {
        if records.is_empty() {
            return;
        }
        let mut to_restore = Vec::new();
        let mut partials = Vec::new();
        for (idx, rec) in records.into_iter().enumerate() {
            if keep_producer.get(idx).copied().unwrap_or(false) {
                partials.push(rec);
            } else {
                to_restore.push(rec);
            }
        }
        if !partials.is_empty() {
            let mut guard = self.records();
            for partial in &partials {
                if let Some(live) = guard.get_mut(partial.content_id) {
                    live.restore_ops_from(partial);
                }
            }
            self.land_gen.fetch_add(1, Ordering::Release);
        }
        if !to_restore.is_empty() {
            self.restore_records(to_restore);
        }
    }

    /// Restores dirty SSBO records taken by `take_overlapping_phys` or `take_all` when the
    /// synchronous worker readback fails before completing, preventing silent loss of GPU writes.
    pub(super) fn restore_records(&self, records: Vec<DirtySsboRecord>) {
        if records.is_empty() {
            return;
        }
        let mut guard = self.records();
        let any_overlays = records.iter().any(|r| !r.pending_overlays.is_empty());
        let restored_runs: usize = records
            .iter()
            .map(DirtySsboRecord::total_overlay_runs)
            .sum();
        if restored_runs != 0 {
            self.undelivered_overlay_runs
                .fetch_add(restored_runs, Ordering::AcqRel);
        }
        self.has_pending_overlays
            .fetch_or(any_overlays, Ordering::AcqRel);
        for record in records {
            guard.restore(record);
        }
        // Publish restored bounds/bloom/count before advancing `land_gen` so concurrent readers
        // observing the new `land_gen` cannot cache a stale clean stamp.
        self.publish(&guard);
        self.land_gen.fetch_add(1, Ordering::Release);
    }

    pub(super) fn push_host_sync(&self, entry_base: u64, content_id: u64) {
        self.push_host_sync_regions(entry_base, content_id, Vec::new(), Vec::new());
    }

    pub(super) fn push_host_sync_regions(
        &self,
        entry_base: u64,
        content_id: u64,
        regions: Vec<usize>,
        pages: Vec<viberden_types::PageIndex>,
    ) {
        self.push_host_sync_regions_with_rearm(
            entry_base,
            content_id,
            regions,
            pages,
            Vec::new(),
        );
    }

    #[expect(
        clippy::type_complexity,
        reason = "spelled out where it is used, and nowhere else"
    )]
    pub(super) fn push_host_sync_regions_with_rearm(
        &self,
        entry_base: u64,
        content_id: u64,
        regions: Vec<usize>,
        pages: Vec<viberden_types::PageIndex>,
        rearmed_stamps: Vec<(
            viberden_types::PageIndex,
            viberden_types::ContentEpoch,
            viberden_types::ContentEpoch,
        )>,
    ) {
        let mut guard = self
            .pending_host_syncs
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        guard.push((entry_base, content_id, regions, pages, rearmed_stamps));
        // Publish `has_pending_syncs` before advancing `land_gen` so any concurrent reader
        // observing the new `land_gen` cannot cache a clean stamp while missing this sync.
        self.has_pending_syncs.store(true, Ordering::Release);
        self.land_gen.fetch_add(1, Ordering::Release);
    }

    #[expect(
        clippy::type_complexity,
        reason = "spelled out where it is used, and nowhere else"
    )]
    pub(super) fn take_host_syncs(
        &self,
    ) -> Vec<(
        u64,
        u64,
        Vec<usize>,
        Vec<viberden_types::PageIndex>,
        Vec<(
            viberden_types::PageIndex,
            viberden_types::ContentEpoch,
            viberden_types::ContentEpoch,
        )>,
    )> {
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

/// The whole pages that are on `ranges`, sorted.
fn whole_pages(ranges: &[(u64, u64)]) -> Vec<(u64, u64)> {
    const PAGE: u64 = 0x1000;
    let mut joined = ranges.to_vec();
    crate::resident_surfaces::normalize_phys_ranges(&mut joined);
    let inside = |(start, len): (u64, u64)| {
        let end = start
            .saturating_add(len)
            .div_euclid(PAGE)
            .saturating_mul(PAGE);
        let start = start.checked_next_multiple_of(PAGE)?;
        let len = end.checked_sub(start).filter(|&len| len > 0)?;
        Some((start, len))
    };
    joined.into_iter().filter_map(inside).collect()
}

const MAX_HOST_SYNC_PAGES: usize = 256;

fn pages_from_segments(segments: &[(u64, u64, u64)]) -> Vec<viberden_types::PageIndex> {
    let mut pages = Vec::new();
    for &(_, pa, len) in segments {
        if len == 0 {
            continue;
        }
        let first = pa >> 12;
        let last = pa.saturating_add(len).saturating_sub(1) >> 12;
        let span = last.saturating_sub(first).saturating_add(1);
        if span > MAX_HOST_SYNC_PAGES as u64 {
            return Vec::new();
        }
        for idx in first..=last {
            if pages.len() >= MAX_HOST_SYNC_PAGES {
                return Vec::new();
            }
            let pg = viberden_types::PageIndex::new(idx);
            if !pages.contains(&pg) {
                pages.push(pg);
            }
        }
    }
    pages
}

fn regions_from_segments(segments: &[(u64, u64, u64)]) -> Vec<usize> {
    let mut regions = Vec::new();
    for &(_, pa, len) in segments {
        if len == 0 {
            continue;
        }
        let first = usize::try_from(pa >> viberden_types::REGION_WRITE_EPOCH_SHIFT).ok();
        let last = usize::try_from(
            pa.saturating_add(len).saturating_sub(1) >> viberden_types::REGION_WRITE_EPOCH_SHIFT,
        )
        .ok();
        if let (Some(lo), Some(hi)) = (first, last) {
            for r in lo..=hi {
                if regions.last() != Some(&r) && !regions.contains(&r) {
                    regions.push(r);
                }
            }
        }
    }
    regions
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

    use super::{
        ByteLen, DirtySsboIndex, DirtySurfaceIndex, EarlyLandRequest, EarlyLandTarget,
        EarlyLandWriteSeqStatus, FxHashMap, GpuMemoryBus, GpuVAddr, PIECE_BYTES, REPORT_PAGE_BYTES,
        ReportPhysOverlap, TexelWindow, WrittenBufferMeta, ZPassNarrowReason,
    };
    use crate::maxwell_3d::report_page_id;

    #[test]
    fn a_report_during_the_landing_of_its_page_is_not_lost() {
        const VA: u64 = 0x5000;
        const FRAME: u64 = 0x50_0000;
        let index = DirtySsboIndex::default();
        let id = report_page_id(5);
        let whole = [(0, REPORT_PAGE_BYTES)];
        let copied = [(0x10, 0x20)];
        let report = |span, number| {
            index
                .try_insert_report(id, (VA, FRAME), span, number, false)
                .expect("report inserted")
        };
        let begin = |number| {
            let target = index.begin_early_land(id, number, &whole, &copied);
            target.map(
                |EarlyLandTarget {
                     entry_base,
                     phys_segments,
                     ..
                 }| (entry_base, phys_segments.to_vec()),
            )
        };
        let there = Some((VA, vec![(0, FRAME, REPORT_PAGE_BYTES)]));

        assert_eq!(report((0x10, 0x20), 1).landing, None);
        assert_eq!(report((0x10, 0x20), 2).landing, None);
        assert_eq!(begin(1), None, "older than the last report");
        assert_eq!(begin(2), there);
        let during = report((0x10, 0x14), 3);
        assert!(!during.is_new_record);
        assert!(during.new_phys.is_empty(), "{:?}", during.new_phys);
        assert_eq!(during.landing.as_deref(), Some(&[(FRAME + 0x10, 0x10)][..]));
        index.finish_early_land(id, 2, &whole, true);
        assert!(
            index.records().get(id).is_some(),
            "memory has the report before"
        );
        assert_eq!(begin(3), there);
        index.finish_early_land(id, 3, &whole, true);
        assert!(index.records().get(id).is_none());
        assert!(
            index.take_host_syncs().is_empty(),
            "no storage buffer landed"
        );
    }

    #[test]
    fn set_write_seq_if_early_landing_skips_host_sync_unless_early_land_active() {
        const PAGE: [(u64, u64); 1] = [(0, 0x1000)];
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
            idx.set_write_seq_if_early_landing(42, PAGE[0], 2),
            Some(EarlyLandWriteSeqStatus::Updated)
        ));
        // Stale early land (expected=1 vs current=2) is rejected in O(1).
        assert!(idx.begin_early_land(42, 1, &PAGE, &PAGE).is_none());

        // Matching early land sets `block_overlays = true`.
        assert!(idx.begin_early_land(42, 2, &PAGE, &PAGE).is_some());
        // Concurrent dispatch arriving mid-early-land MUST receive phys ranges to synchronize HostMemory.
        match idx.set_write_seq_if_early_landing(42, PAGE[0], 3) {
            Some(EarlyLandWriteSeqStatus::EarlyLandingActive(ranges)) => {
                assert_eq!(&*ranges, &[(0x50_0000, 0x100)]);
            }
            _ => panic!("expected EarlyLandingActive while begin_early_land is in flight"),
        }
        // Finishing the stale early land (expected=2 != 3) retains the record and clears block_overlays.
        idx.finish_early_land(42, 2, &PAGE, true);
        assert!(matches!(
            idx.set_write_seq_if_early_landing(42, PAGE[0], 4),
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
    fn a_landing_that_begins_between_two_questions_is_seen() {
        // Whoever hears that nothing is on its way to memory reads memory next.
        type IsOwed = fn(&DirtySsboIndex, &[(u64, u64)]) -> bool;
        const BYTES: [(u64, u64); 1] = [(0x50_0080, 4)];
        const ROUNDS: u64 = 30_000;
        let questions: [(&str, IsOwed); 6] = [
            ("the bounds and the filter", |idx, at| {
                let (records, landings, first, last) = idx.phys_bbox_snapshot_lockfree();
                let (start, len) = at[0];
                let inside = start < last && first < start + len;
                landings || (records && inside && idx.pa_bloom_may_overlap_lockfree(start, len))
            }),
            ("a render condition", |idx, at| {
                idx.classify_report_phys_overlap(at) != ReportPhysOverlap::None
            }),
            ("the bytes of no report", |idx, at| {
                idx.overlaps_non_report_exact_phys_or_in_flight(at)
            }),
            ("a page that is compared", |idx, at| {
                let mut shadow = [0_u8; 4];
                let mut items = [viberden_gpu_core::maxwell::HotPageDiffItem {
                    phys_addr: at[0].0,
                    shadow: &mut shadow,
                    outcome: viberden_gpu_core::maxwell::HotPageDiffOutcome::Pending,
                }];
                idx.mark_overlaps_exact_phys_hot_batch(at[0].0, at[0].0 + at[0].1, &mut items);
                items[0].outcome == viberden_gpu_core::maxwell::HotPageDiffOutcome::Skipped
            }),
            ("an image that is watched", |idx, at| {
                idx.future_ssbo_producers_for_image_read(u64::MAX, at).is_none()
            }),
            ("the exact bytes", |idx, at| idx.overlaps_exact_phys(at)),
        ];
        for (name, is_owed) in questions {
            let idx = DirtySsboIndex::default();
            let (by_gpu, memory) = (AtomicU64::new(0), AtomicU64::new(0));
            std::thread::scope(|scope| {
                scope.spawn(|| {
                    for round in 1..=ROUNDS {
                        dirty_page(&idx);
                        by_gpu.store(round, Ordering::SeqCst);
                        let taken = idx.take_overlapping_phys(&BYTES);
                        for _ in 0..50 {
                            std::hint::spin_loop();
                        }
                        memory.store(round, Ordering::SeqCst);
                        drop(taken);
                    }
                });
                while memory.load(Ordering::SeqCst) < ROUNDS {
                    let written = by_gpu.load(Ordering::SeqCst);
                    if !is_owed(&idx, &BYTES) {
                        let read = memory.load(Ordering::SeqCst);
                        assert!(read >= written, "{name}: {read} read, {written} written");
                    }
                }
            });
        }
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

        let written = |offset: u64| idx.overlaps_exact_va(0x9065_27000 + offset, 0x10);
        assert_eq!(
            [0, 0x2C0, 0x2D0, 0xDF0, 0xE00, 0xEF0, 0xF00].map(written),
            [true, true, false, false, false, false, false]
        );

        // A second compute dispatch writes a disjoint sub-page range [0xE00..0xF00) on the same
        // already-dirty page; `add_exact_dirty_span` must expose it to exact queries immediately.
        let second = idx
            .add_exact_dirty_span(48, (0, 0x1000), (0xE00, 0xF00))
            .unwrap();
        assert_eq!(second.index_gens.0, first.index_gens.1);
        assert!(second.index_gens.1 > first.index_gens.1);
        assert_eq!(second.held.1, vec![(0, 0x2D0), (0xE00, 0xF00)]);
        assert_eq!(&*second.new_phys, &[(0x50_0E00, 0x100)]);
        let known = idx
            .add_exact_dirty_span(48, (0, 0x1000), (0xE10, 0xF00))
            .unwrap();
        assert_eq!(known.index_gens, (second.index_gens.1, second.index_gens.1));
        assert!(known.new_phys.is_empty());
        assert!(idx.overlaps_exact_phys(&[(0x50_0E30, 4)]));
        assert!(!idx.overlaps_exact_phys(&[(0x50_0F30, 4)]));

        assert_eq!(
            [0, 0x2C0, 0x2D0, 0xDF0, 0xE00, 0xEF0, 0xF00].map(written),
            [true, true, false, false, true, true, false]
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
        assert!(idx.begin_early_land(48, 1, &[(0, 0x2000)], &[]).is_some());
        assert!(idx.lands_early(48));
        assert!(!idx.can_bypass_exact_read(&[(0x50_0D30, 4)]));
        idx.finish_early_land(48, 1, &[(0, 0x2000)], false);
        assert!(!idx.lands_early(48));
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
                index
                    .add_exact_dirty_span(2, (0, 0x1000), (0x800, 0x808))
                    .unwrap();
            } else {
                let segment = (0x2000, FRAME, 0x1000);
                let bytes = (0x2800, 0x2808);
                let pages = (0x2000, 0x3000);
                index.insert_dirty_spans(2 << 32, 2, 1, &[pages], &[bytes], &[segment]);
            }
            let left = vec![(0x808, vec![0x11; 8]), (0x7F0, vec![0x11; 0x10])];
            assert_eq!(
                index.take_overlays_for(1).map(|(_, p)| p),
                Some(left),
                "{case}"
            );
        }
    }

    #[test]
    fn read_history_lease_probes_expires_unused_and_extends_active() {
        let idx = DirtySsboIndex::default();
        idx.on_submit_boundary(10);
        idx.record_read_history(0x1000_0000);
        idx.record_read_history(0x2000_0000);
        let mut active = Vec::new();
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
        assert_eq!(active, []);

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

    #[test]
    #[expect(clippy::cast_possible_truncation, reason = "small numbers of the test")]
    fn single_write_overlay_fast_path_coalesces_and_enforces_limits() {
        const PA_BASE: u64 = 0x80_0000;
        let idx = DirtySsboIndex::default();
        // Dirty record holds 2 contiguous pages with 12-byte exact dirty span at offset 0.
        idx.insert_dirty_spans(
            0x2_0000_0000,
            7,
            1,
            &[(0, 0x2000)],
            &[(0, 0x0C)],
            &[(0, PA_BASE, 0x1000), (0x1000, PA_BASE + 0x1000, 0x1000)],
        );

        // 1) Disjoint same-page write overlays cleanly via single-write fast path.
        assert!(idx.try_record_overlays(&[(PA_BASE + 0x100, &[0xAA; 16])]));
        // 2) Exact-range overwrite coalesces in place without growing entry count.
        assert!(idx.try_record_overlays(&[(PA_BASE + 0x100, &[0xBB; 16])]));
        // 3) Sequential append coalesces onto the previous entry.
        assert!(idx.try_record_overlays(&[(PA_BASE + 0x110, &[0xCC; 8])]));
        // 4) Unowned address fails cleanly.
        assert!(!idx.try_record_overlays(&[(PA_BASE + 0x9000, &[0x11; 4])]));
        // 5) Write across the page boundary inside the single record (merges via fast path).
        assert!(idx.try_record_overlays(&[(PA_BASE + 0xFF0, &[0xDD; 0x20])]));
        // 6) Multi-write slice goes through the general loop.
        assert!(idx.try_record_overlays(&[
            (PA_BASE + 0x300, &[0x12; 4]),
            (PA_BASE + 0x1300, &[0x34; 4])
        ]));
        assert_eq!(idx.records().get(7).unwrap().pending_overlays.len(), 4);
        // 7) Verify coalesced contents.
        let (seq1, taken) = idx.take_overlays_for(7).expect("expected 4 overlays");
        assert_eq!(taken.len(), 4);
        assert_eq!(taken[0].0, 0x100);
        let mut expected = vec![0xBB; 16];
        expected.extend_from_slice(&[0xCC; 8]);
        assert_eq!(taken[0].1, expected);
        assert_eq!(taken[1], (0xFF0, vec![0xDD; 0x20]));
        assert_eq!(taken[2], (0x300, vec![0x12; 4]));
        assert_eq!(taken[3], (0x1300, vec![0x34; 4]));

        // Early landing masks all unapplied in-flight overlays until VulkanWorker acknowledges
        // applying the taken Patch.
        let masked = idx
            .begin_early_land(7, 1, &[(0, 0x1000)], &[])
            .expect("overlay-aware early land must proceed with masked overlays");
        assert_eq!(idx.early_land_blocked_in_flight_overlay(), 0);
        assert_eq!(
            masked.masked_overlays,
            vec![
                (0x100, 0x118),
                (0x300, 0x304),
                (0xFF0, 0x1010),
                (0x1300, 0x1304)
            ]
        );
        idx.finish_early_land(7, 1, &[(0, 0x1000)], false);
        idx.ack_overlay_patches_delivered(&[(7, seq1)]);

        // 7b) `lands_early` rejects single-write overlays and has empty mask after ack.
        let clean = idx
            .begin_early_land(7, 1, &[(0, 0x1000)], &[])
            .expect("clean early land");
        assert_eq!(clean.masked_overlays.len(), 0);
        assert!(!idx.try_record_overlays(&[(PA_BASE + 0x200, &[0xEE; 4])]));
        idx.finish_early_land(7, 1, &[(0, 0x1000)], false);
        assert!(idx.try_record_overlays(&[(PA_BASE + 0x200, &[0xEE; 4])]));
        let (seq2, _) = idx.take_overlays_for(7).expect("expected 1 overlay");
        idx.ack_overlay_patches_delivered(&[(7, seq2)]);

        // 8) Cap enforcement (`MAX_PENDING_SSBO_OVERLAYS`).
        for i in 0..super::MAX_PENDING_SSBO_OVERLAYS {
            let off = ((i as u64) * 2) % 0x0FF0;
            // Disjoint 1-byte writes spaced by 2 bytes won't coalesce after 4 distinct entries.
            assert!(
                idx.try_record_overlays(&[(PA_BASE + off, &[i as u8])]),
                "overlay {i} should succeed"
            );
        }
        assert!(!idx.try_record_overlays(&[(PA_BASE + 0x0FF8, &[0xFF])]));
    }

    #[test]
    fn read_history_lease_adapts_to_high_submit_rate_frames() {
        let idx = DirtySsboIndex::default();
        let mut seq = 0_u64;
        // Simulate 4 warm-up frames at 200 submits/frame so EWMA settles near ~200.
        for _ in 0..4 {
            seq += 200;
            idx.on_submit_boundary(seq);
            idx.on_frame_presented();
        }
        let spf = idx.observed_submits_per_frame.load(Ordering::Relaxed);
        assert!(spf >= 100, "expected adapted spf >= 100, got {spf}");
        let initial = idx.initial_lease_submits();
        let probe_win = idx.probe_window_submits();
        assert_eq!(initial, spf * 8);
        assert_eq!(probe_win, spf * 3);

        // Two pieces read once at `seq`: piece A re-read during probe, piece B unread.
        idx.record_read_history(0x100);
        idx.record_read_history(0x200);

        // After 1 full frame (200 submits) — much more than the old fixed 64 — both stay active!
        seq += 200;
        idx.on_submit_boundary(seq);
        assert!(idx.is_in_read_history(0x100));
        assert!(idx.is_in_read_history(0x200));

        // Advance right up to probe deadline: still active.
        let probe_start = seq - 200 + initial;
        idx.on_submit_boundary(probe_start - 1);
        assert!(idx.is_in_read_history(0x100));
        assert!(idx.is_in_read_history(0x200));

        // Enter probe window: both pause eager early-landing.
        idx.on_submit_boundary(probe_start);
        assert!(!idx.is_in_read_history(0x100));
        assert!(!idx.is_in_read_history(0x200));

        // Re-read piece A within the 3-frame probe window -> reactivated with doubled lease.
        let renew_at = probe_start + 200;
        idx.on_submit_boundary(renew_at);
        idx.record_read_history(0x100);
        assert!(idx.is_in_read_history(0x100));
        assert!(!idx.is_in_read_history(0x200));

        // After probe window ends, piece B expires while piece A survives up to `renew_at + 2*initial`.
        idx.on_submit_boundary(probe_start + probe_win);
        assert!(idx.is_in_read_history(0x100));
        assert!(!idx.is_in_read_history(0x200));
        idx.on_submit_boundary(renew_at + initial * 2 - 1);
        assert!(idx.is_in_read_history(0x100));
        idx.on_submit_boundary(renew_at + initial * 2);
        assert!(!idx.is_in_read_history(0x100));
    }

    #[test]
    fn overlay_coalescing_never_reorders_past_newer_overlapping_write() {
        const PA_BASE: u64 = 0x90_0000;
        let idx = DirtySsboIndex::default();
        idx.insert_dirty_spans(
            0x2_0000_0000,
            11,
            1,
            &[(0, 0x1000)],
            &[(0, 0x0C)],
            &[(0, PA_BASE, 0x1000)],
        );

        // Single-write fast path: AA (0x100..0x110), BB (0x100..0x104), CC (0x100..0x110).
        // CC must NOT coalesce into AA before BB.
        assert!(idx.try_record_overlays(&[(PA_BASE + 0x100, &[0xAA; 16])]));
        assert!(idx.try_record_overlays(&[(PA_BASE + 0x100, &[0xBB; 4])]));
        assert!(idx.try_record_overlays(&[(PA_BASE + 0x100, &[0xCC; 16])]));
        let mut buf = vec![0u8; 0x200];
        for (off, data) in idx.take_overlays_for(11).map_or_else(Vec::new, |(_, p)| p) {
            let start = usize::try_from(off).unwrap();
            buf.get_mut(start..start + data.len())
                .unwrap()
                .copy_from_slice(&data);
        }
        assert_eq!(buf.get(0x100..0x110), Some(&[0xCC; 16][..]));

        // Same case via sequential append past a newer overlapping entry.
        assert!(idx.try_record_overlays(&[(PA_BASE + 0x100, &[0xAA; 16])]));
        assert!(idx.try_record_overlays(&[(PA_BASE + 0x10C, &[0xBB; 8])]));
        assert!(idx.try_record_overlays(&[(PA_BASE + 0x110, &[0xCC; 4])]));
        buf.fill(0);
        for (off, data) in idx.take_overlays_for(11).map_or_else(Vec::new, |(_, p)| p) {
            let start = usize::try_from(off).unwrap();
            buf.get_mut(start..start + data.len())
                .unwrap()
                .copy_from_slice(&data);
        }
        assert_eq!(buf.get(0x10C..0x110), Some(&[0xBB; 4][..]));
        assert_eq!(buf.get(0x110..0x114), Some(&[0xCC; 4][..]));

        // General multi-write path must preserve the same ordering guarantee.
        assert!(idx.try_record_overlays(&[
            (PA_BASE + 0x100, &[0xAA; 16]),
            (PA_BASE + 0x100, &[0xBB; 4]),
            (PA_BASE + 0x100, &[0xCC; 16]),
        ]));
        buf.fill(0);
        for (off, data) in idx.take_overlays_for(11).map_or_else(Vec::new, |(_, p)| p) {
            let start = usize::try_from(off).unwrap();
            buf.get_mut(start..start + data.len())
                .unwrap()
                .copy_from_slice(&data);
        }
        assert_eq!(buf.get(0x100..0x110), Some(&[0xCC; 16][..]));
    }

    #[test]
    fn pending_overlay_cid_mask_filters_unrelated_records_and_clears_on_drain() {
        const PA_BASE: u64 = 0xA0_0000;
        let idx = DirtySsboIndex::default();
        idx.insert_dirty_spans(
            0x2_0000_0000,
            10,
            1,
            &[(0, 0x1000)],
            &[(0, 0x04)],
            &[(0, PA_BASE, 0x1000)],
        );
        idx.insert_dirty_spans(
            0x2_0001_0000,
            11,
            1,
            &[(0, 0x1000)],
            &[(0, 0x04)],
            &[(0, PA_BASE + 0x1000, 0x1000)],
        );
        assert!(!idx.has_pending_overlays_for(10));
        assert!(!idx.has_pending_overlays_for(11));

        assert!(idx.try_record_overlays(&[(PA_BASE + 0x100, &[0x42; 4])]));
        assert!(idx.has_pending_overlays_for(10));
        assert!(!idx.has_pending_overlays_for(11));

        // Draining record 10 clears both the mask bit and the global flag.
        let (seq, patches) = idx.take_overlays_for(10).expect("expected 1 overlay");
        assert_eq!(patches.len(), 1);
        assert!(!idx.has_pending_overlays_for(10));
        assert!(!idx.has_pending_overlays());
        idx.ack_overlay_patches_delivered(&[(10, seq)]);
    }

    #[test]
    fn overlay_blocks_early_land_and_merges_into_landing_until_worker_acks_patch() {
        const PA_BASE: u64 = 0xC0_0000;
        let idx = DirtySsboIndex::default();
        idx.insert_dirty_spans(
            0x2_0000_0000,
            77,
            5,
            &[(0, 0x1000)],
            &[(0, 0x40)],
            &[(0, PA_BASE, 0x1000)],
        );

        // CPU writes over GPU-dirty bytes.
        assert!(idx.try_record_overlays(&[(PA_BASE + 0x10, &[0xDE, 0xAD, 0xBE, 0xEF])]));

        // Read-only draw takes the overlay into a `Patch` that has not reached VulkanWorker yet.
        let (patch_seq, taken) = idx.take_overlays_for(77).expect("overlay must be taken");
        assert_eq!(taken, vec![(0x10, vec![0xDE, 0xAD, 0xBE, 0xEF])]);
        assert!(!idx.has_pending_overlays_for(77));

        // 1) Before worker ack, early landing MUST mask the unapplied overlay so stale GPU bytes
        //    cannot overwrite CPU bytes in guest RAM.
        let target = idx
            .begin_early_land(77, 5, &[(0, 0x1000)], &[(0, 0x40)])
            .expect("overlay-aware early land must mask unapplied overlay");
        assert_eq!(idx.early_land_blocked_in_flight_overlay(), 0);
        assert_eq!(target.masked_overlays, vec![(0x10, 0x14)]);
        idx.finish_early_land(77, 5, &[(0, 0x1000)], false);

        // 2) Before worker ack, a synchronous landing MUST merge the in-flight overlay on top of
        //    the pre-Patch GPU readback when the worker has not yet applied `patch_seq`.
        let landed = idx.take_overlapping_phys(&[(PA_BASE, 0x40)]);
        assert_eq!(landed.records.len(), 1);
        let merged = super::merge_record_overlays(
            vec![(0x10, vec![0x11, 0x22, 0x33, 0x44])],
            &landed.records[0],
            0,
        );
        assert_eq!(
            merged,
            vec![
                (0x10, vec![0x11, 0x22, 0x33, 0x44]),
                (0x10, vec![0xDE, 0xAD, 0xBE, 0xEF]),
            ]
        );

        // 3) Restoring the record preserves in_flight_overlays (still masked before ack); once
        //    VulkanWorker acks delivery, early landing has empty mask and synchronous landings no
        //    longer duplicate the acked patch.
        idx.restore_records(landed.records);
        let restored = idx
            .begin_early_land(77, 5, &[(0, 0x1000)], &[(0, 0x40)])
            .expect("restored overlay-aware early land");
        assert_eq!(restored.masked_overlays, vec![(0x10, 0x14)]);
        idx.finish_early_land(77, 5, &[(0, 0x1000)], false);
        idx.ack_overlay_patches_delivered(&[(77, patch_seq)]);
        let after_ack = idx
            .begin_early_land(77, 5, &[(0, 0x1000)], &[(0, 0x40)])
            .expect("clean early land after ack");
        assert_eq!(after_ack.masked_overlays.len(), 0);
        idx.finish_early_land(77, 5, &[(0, 0x1000)], false);
        let landed_after = idx.take_overlapping_phys(&[(PA_BASE, 0x40)]);
        let merged_after = super::merge_record_overlays(
            vec![(0x10, vec![0xDE, 0xAD, 0xBE, 0xEF])],
            &landed_after.records[0],
            patch_seq,
        );
        assert_eq!(merged_after, vec![(0x10, vec![0xDE, 0xAD, 0xBE, 0xEF])]);
    }

    #[test]
    fn requested_landing_keeps_gpu_write_when_worker_applied_in_flight_overlay_patch() {
        const PA_BASE: u64 = 0xC1_0000;
        let idx = DirtySsboIndex::default();
        idx.insert_dirty_spans(
            0x2_0001_0000,
            81,
            1,
            &[(0, 0x1000)],
            &[(0, 4)],
            &[(0, PA_BASE, 0x1000)],
        );
        // CPU zeroes counter at offset 0 via overlay; compute takes it into `in_flight_overlays`
        // and then increments the counter to 7 on the GPU.
        assert!(idx.try_record_overlays(&[(PA_BASE, &0u32.to_le_bytes())]));
        let (patch_seq, _) = idx.take_overlays_for(81).expect("overlay expected");

        // Requested landing takes the record BEFORE VulkanWorker acks `patch_seq`, then
        // `ReadbackDirtySsbos` runs behind `Patch` + compute and reports `applied >= patch_seq`.
        let landed = idx.take_overlapping_phys(&[(PA_BASE, 4)]);
        assert_eq!(landed.records.len(), 1);
        let merged = super::merge_record_overlays(
            vec![(0, 7u32.to_le_bytes().to_vec())],
            &landed.records[0],
            patch_seq,
        );
        assert_eq!(merged, vec![(0, 7u32.to_le_bytes().to_vec())]);
    }

    #[test]
    fn requested_landing_merges_in_flight_overlay_when_worker_has_not_applied_patch() {
        const PA_BASE: u64 = 0xC2_0000;
        let idx = DirtySsboIndex::default();
        idx.insert_dirty_spans(
            0x2_0002_0000,
            82,
            1,
            &[(0, 0x1000)],
            &[(0, 4)],
            &[(0, PA_BASE, 0x1000)],
        );
        // CPU zeroes counter via overlay; draw/compute takes it into `Patch(patch_seq)` that has
        // NOT reached VulkanWorker yet (`applied_overlay_patch_seq < patch_seq`).
        assert!(idx.try_record_overlays(&[(PA_BASE, &0u32.to_le_bytes())]));
        let (patch_seq, _) = idx.take_overlays_for(82).expect("overlay expected");
        let landed = idx.take_overlapping_phys(&[(PA_BASE, 4)]);
        assert_eq!(landed.records.len(), 1);
        let merged = super::merge_record_overlays(
            vec![(0, 42u32.to_le_bytes().to_vec())],
            &landed.records[0],
            patch_seq - 1,
        );
        assert_eq!(
            merged,
            vec![
                (0, 42u32.to_le_bytes().to_vec()),
                (0, 0u32.to_le_bytes().to_vec()),
            ]
        );
    }

    #[test]
    fn recreated_record_gets_higher_patch_seq_so_old_ack_cannot_release_new_overlay() {
        const PA_BASE: u64 = 0xC3_0000;
        let idx = DirtySsboIndex::default();
        let insert = |write_seq| {
            idx.insert_dirty_spans(
                0x2_0003_0000,
                83,
                write_seq,
                &[(0, 0x1000)],
                &[(0, 0x40)],
                &[(0, PA_BASE, 0x1000)],
            );
        };
        insert(1);
        assert!(idx.try_record_overlays(&[(PA_BASE, &[0xAA; 4])]));
        let (seq1, _) = idx.take_overlays_for(83).expect("first overlay expected");

        // Synchronous landing removes record 83 before `seq1` is acknowledged.
        let taken1 = idx.take_overlapping_phys(&[(PA_BASE, 4)]);
        assert_eq!(taken1.records.len(), 1);
        assert_eq!(idx.undelivered_overlay_runs.load(Ordering::Acquire), 0);

        // Record 83 is re-registered and takes a second overlay: its sequence must advance past
        // `seq1` so a late ack of `seq1` cannot release the newer in-flight overlay.
        insert(2);
        assert!(idx.try_record_overlays(&[(PA_BASE, &[0xBB; 4])]));
        let (seq2, _) = idx.take_overlays_for(83).expect("second overlay expected");
        assert!(seq2 > seq1, "seq2 ({seq2}) must exceed seq1 ({seq1})");

        idx.ack_overlay_patches_delivered(&[(83, seq1)]);
        let target = idx
            .begin_early_land(83, 2, &[(0, 0x1000)], &[(0, 0x40)])
            .expect("overlay-aware early land must mask seq2");
        assert_eq!(
            target.masked_overlays,
            vec![(0, 4)],
            "stale ack of seq1 must not release seq2"
        );
        assert_eq!(idx.early_land_blocked_in_flight_overlay(), 0);
        idx.finish_early_land(83, 2, &[(0, 0x1000)], false);

        let taken2 = idx.take_overlapping_phys(&[(PA_BASE, 4)]);
        assert_eq!(
            super::merge_record_overlays(vec![(0, vec![0x11; 4])], &taken2.records[0], seq1,),
            vec![(0, vec![0x11; 4]), (0, vec![0xBB; 4])],
            "worker applied only seq1, so seq2 must still merge"
        );
        idx.restore_records(taken2.records);

        idx.ack_overlay_patches_delivered(&[(83, seq2)]);
        assert_eq!(idx.undelivered_overlay_runs.load(Ordering::Acquire), 0);
        assert!(
            idx.begin_early_land(83, 2, &[(0, 0x1000)], &[(0, 0x40)])
                .is_some(),
            "ack of seq2 must release early landing"
        );
    }

    #[test]
    fn try_insert_report_checks_owner_trims_overlays_and_handles_require_existing() {
        const PA_PAGE: u64 = 0xB0_0000;
        const VA_PAGE: u64 = 0x3_0000_0000;
        let idx = DirtySsboIndex::default();

        // Missing record: rejected when `require_existing == true`, created when `false`.
        assert!(
            idx.try_insert_report(20, (VA_PAGE, PA_PAGE), (0x10, 0x20), 1, true)
                .is_none()
        );
        let first = idx
            .try_insert_report(20, (VA_PAGE, PA_PAGE), (0x10, 0x20), 1, false)
            .expect("new report page should insert");
        assert!(first.is_new_record);
        assert_eq!(first.new_phys.as_slice(), &[(PA_PAGE + 0x10, 0x10)]);
        let gen_after_first = idx.mutation_gen();

        // Another content_id owning the same physical page is rejected.
        assert!(
            idx.try_insert_report(21, (VA_PAGE, PA_PAGE), (0x30, 0x40), 2, false)
                .is_none()
        );

        // Existing record with an overlay overlapping the new report span: trims overlay and
        // clears the pending overlay flag/mask when empty.
        assert!(idx.try_record_overlays(&[(PA_PAGE + 0x40, &[0x55; 8])]));
        assert!(idx.has_pending_overlays_for(20));
        let second = idx
            .try_insert_report(20, (VA_PAGE, PA_PAGE), (0x40, 0x48), 3, true)
            .expect("existing report page should grow");
        assert!(!second.is_new_record);
        assert_eq!(second.new_phys.as_slice(), &[(PA_PAGE + 0x40, 0x08)]);
        assert!(idx.mutation_gen() > gen_after_first);
        assert!(idx.overlaps_exact_va(VA_PAGE + 0x40, 8));
        assert!(idx.overlaps_exact_phys(&[(PA_PAGE + 0x40, 8)]));
        assert!(!idx.overlaps_exact_va(VA_PAGE + 0x100, 8));
        assert!(!idx.overlaps_exact_phys(&[(PA_PAGE + 0x100, 8)]));
        assert!(!idx.has_pending_overlays_for(20));
        assert!(!idx.has_pending_overlays());

        // Re-inserting an already-covered span does not bump `mutation_gen`.
        let gen_before_dup = idx.mutation_gen();
        let dup = idx
            .try_insert_report(20, (VA_PAGE, PA_PAGE), (0x40, 0x48), 4, true)
            .expect("covered report span should still succeed");
        assert!(!dup.is_new_record);
        assert!(dup.new_phys.is_empty());
        assert_eq!(idx.mutation_gen(), gen_before_dup);

        // Whole-page-registered record skips building `new_phys`, still bumps `mutation_gen` only
        // when the exact span grows, and preserves exact overlap tracking.
        idx.set_whole_page_report(20, true);
        let gen_before_whole = idx.mutation_gen();
        let whole_grow = idx
            .try_insert_report(20, (VA_PAGE, PA_PAGE), (0x80, 0x90), 5, true)
            .expect("whole-page report should grow in place");
        assert!(whole_grow.whole_page_registered);
        assert!(whole_grow.new_phys.is_empty());
        assert!(idx.mutation_gen() > gen_before_whole);
        assert!(idx.overlaps_exact_va(VA_PAGE + 0x80, 0x10));
        let gen_before_whole_dup = idx.mutation_gen();
        let whole_dup = idx
            .try_insert_report(20, (VA_PAGE, PA_PAGE), (0x80, 0x90), 6, true)
            .expect("duplicate whole-page span should succeed");
        assert!(whole_dup.new_phys.is_empty());
        assert_eq!(idx.mutation_gen(), gen_before_whole_dup);
    }

    #[test]
    fn dirty_ssbo_bloom_filters_wide_bbox_and_rebuilds_on_take() {
        let idx = DirtySsboIndex::default();
        idx.insert_dirty_spans(
            0x01_0000_0000,
            100,
            1,
            &[(0, 0x1000)],
            &[(0, 0x100)],
            &[(0, 0x01_0000_0000, 0x1000)],
        );
        idx.insert_dirty_spans(
            0x10_2000_0000,
            101,
            2,
            &[(0, 0x1000)],
            &[(0, 0x100)],
            &[(0, 0x10_2000_0000, 0x1000)],
        );
        assert!(!idx.may_overlap_va_lockfree(0x08_1000_0000, 0x1000));
        assert!(!idx.overlaps_exact_va(0x08_1000_0000, 0x1000));
        assert!(!idx.overlaps_phys(&[(0x08_1000_0000, 0x1000)]));
        assert!(idx.overlaps_exact_va(0x01_0000_0000, 0x100));
        assert!(idx.overlaps_phys(&[(0x10_2000_0000, 0x1000)]));

        let taken = idx.take_overlapping_phys(&[(0x01_0000_0000, 0x1000)]);
        assert_eq!(taken.records.len(), 1);
        assert!(!idx.may_overlap_va_lockfree(0x01_0000_0000, 0x1000));
        assert!(!idx.overlaps_phys(&[(0x01_0000_0000, 0x1000)]));
        assert!(idx.overlaps_phys(&[(0x10_2000_0000, 0x1000)]));
    }

    #[test]
    fn whole_page_report_bbox_filters_disjoint_dirty_ssbos_and_clears_on_narrow() {
        let idx = DirtySsboIndex::default();
        // Unrelated dirty SSBOs around a separate whole-page report page must not trigger overlap.
        idx.insert_dirty_spans(
            0x2000_0000,
            200,
            1,
            &[(0, 0x1000)],
            &[(0, 0x100)],
            &[(0, 0x2000_0000, 0x1000)],
        );
        let report_id = crate::maxwell_3d::report_page_id(7);
        let rep = idx
            .try_insert_report(report_id, (0x3000_0000, 0x3000_0000), (0, 16), 2, false)
            .unwrap();
        assert!(rep.allow_whole_page);
        idx.set_whole_page_report(report_id, true);

        assert!(idx.has_whole_page_reports());
        assert!(!idx.may_overlap_whole_page_report_phys(&[(0x2000_0000, 0x1000)]));
        assert!(idx.may_overlap_whole_page_report_phys(&[(0x3000_0000, 0x1000)]));

        let narrowed = idx.take_whole_page_reports_to_narrow(
            &[(0x3000_0000, 0x1000)],
            false,
            ZPassNarrowReason::Producer,
        );
        assert_eq!(narrowed.len(), 1);
        assert_eq!(idx.zpass_narrow_counts(), (0, 0, 1));
        assert!(!idx.has_whole_page_reports());
        assert!(!idx.may_overlap_whole_page_report_phys(&[(0x3000_0000, 0x1000)]));
    }

    #[test]
    fn whole_page_report_skips_narrow_on_self_bytes_and_narrows_on_sibling_bytes() {
        let idx = DirtySsboIndex::default();
        let report_id = crate::maxwell_3d::report_page_id(9);
        let page = 0x4000_0000_u64;
        let rep = idx
            .try_insert_report(report_id, (page, page), (0x10, 0x20), 1, false)
            .unwrap();
        assert!(rep.allow_whole_page);
        idx.set_whole_page_report(report_id, true);

        // Self-overlapping access must NOT narrow or poison the page.
        assert_eq!(
            idx.take_whole_page_reports_to_narrow(
                &[(page + 0x10, 0x10)],
                true,
                ZPassNarrowReason::Watch,
            )
            .len(),
            0
        );
        assert!(idx.has_whole_page_reports());
        assert_eq!(idx.zpass_narrowed(), 0);
        // Simulate landing the whole page and inserting a new report on the same frame.
        let taken = idx.take_overlapping_phys(&[(page, 0x1000)]);
        assert_eq!(taken.records.len(), 1);
        let rep2 = idx
            .try_insert_report(report_id, (page, page), (0x10, 0x20), 2, false)
            .unwrap();
        assert!(rep2.allow_whole_page);
        idx.set_whole_page_report(report_id, true);

        // Exact helpers distinguish report bytes from disjoint sibling bytes on the same page.
        assert!(idx.overlaps_exact_va(page + 0x10, 0x10));
        assert!(!idx.overlaps_exact_va(page + 0x100, 0x10));
        assert!(idx.overlaps_exact_phys(&[(page + 0x10, 0x10)]));
        assert!(!idx.overlaps_exact_phys(&[(page + 0x100, 0x10)]));

        // Disjoint sibling byte access narrows and bans the page until lease expiry.
        let narrowed = idx.take_whole_page_reports_to_narrow(
            &[(page + 0x100, 0x10)],
            true,
            ZPassNarrowReason::Watch,
        );
        assert_eq!(narrowed.len(), 1);
        assert!(!idx.has_whole_page_reports());
        assert_eq!(idx.zpass_narrowed(), 1);
        assert_eq!(idx.zpass_narrow_counts(), (0, 1, 0));
        let _ = idx.take_overlapping_phys(&[(page, 0x1000)]);
        let rep3 = idx
            .try_insert_report(report_id, (page, page), (0x10, 0x20), 3, false)
            .unwrap();
        assert!(!rep3.allow_whole_page);
        let _ = idx.take_overlapping_phys(&[(page, 0x1000)]);
        // After 60 frames without narrowing, the page is eligible for whole-page mode again.
        for _ in 0..60 {
            idx.on_frame_presented();
        }
        let rep4 = idx
            .try_insert_report(report_id, (page, page), (0x10, 0x20), 4, false)
            .unwrap();
        assert!(rep4.allow_whole_page);
    }

    #[test]
    fn finish_early_land_batch_checks_write_seq_clears_failed_and_publishes_once() {
        use crate::maxwell_3d_sink::dirty_records::PIECE_BYTES;
        let idx = DirtySsboIndex::default();
        let part = [(0_u64, PIECE_BYTES)];
        let _ = idx.insert_dirty_spans(
            0x10_0000,
            1,
            10,
            &part,
            &[(0, 64)],
            &[(0, 0x10_0000, PIECE_BYTES)],
        );
        let _ = idx.insert_dirty_spans(
            0x20_0000,
            2,
            20,
            &part,
            &[(0, 64)],
            &[(0, 0x20_0000, PIECE_BYTES)],
        );
        let _ = idx.insert_dirty_spans(
            0x30_0000,
            3,
            30,
            &part,
            &[(0, 64)],
            &[(0, 0x30_0000, PIECE_BYTES)],
        );
        assert!(idx.begin_early_land(1, 10, &part, &[(0, 64)]).is_some());
        assert!(idx.begin_early_land(2, 20, &part, &[(0, 64)]).is_some());
        assert!(idx.begin_early_land(3, 30, &part, &[(0, 64)]).is_some());
        let gen_before = idx.mutation_gen();
        // Item 1 lands cleanly; item 2 has stale write_seq; item 3 failed (`landed = false`).
        idx.finish_early_land_batch(&[
            (1, 10, &part, true),
            (2, 19, &part, true),
            (3, 30, &part, false),
        ]);
        assert!(!idx.lands_early(1));
        assert!(!idx.lands_early(2));
        assert!(!idx.lands_early(3));
        assert_eq!(idx.mutation_gen(), gen_before.wrapping_add(1));
        assert_eq!(idx.count(), 2);
    }

    #[test]
    fn overlay_runs_coalesce_cut_and_invalidate_segment_cache() {
        const PA_BASE: u64 = 0xD0_0000;
        let mut runs = super::OverlayRuns::default();
        assert!(runs.push(0x10, &[1, 2, 3, 4]));
        // Sequential append grows tail run in place.
        assert!(runs.try_coalesce(0x14, &[5, 6], super::MAX_COALESCED_SSBO_OVERLAY_BYTES));
        assert_eq!(runs.len(), 1);
        // Exact overwrite within last 4 runs updates in place.
        assert!(runs.try_coalesce(
            0x10,
            &[9, 8, 7, 6, 5, 6],
            super::MAX_COALESCED_SSBO_OVERLAY_BYTES
        ));
        assert_eq!(runs.len(), 1);
        // Non-tail overlapping run prevents reordering past newer write.
        assert!(runs.push(0x12, &[0xAA, 0xBB]));
        assert!(!runs.try_coalesce(0x10, &[0xCC; 6], super::MAX_COALESCED_SSBO_OVERLAY_BYTES));
        assert!(runs.push(0x10, &[0xCC; 6]));
        // Cut middle `[0x12, 0x14)` keeps left and right remainders.
        runs.cut((0x12, 0x14));
        let mut buf = [0_u8; 0x20];
        for (off, bytes) in runs.iter() {
            let start = usize::try_from(off).unwrap();
            buf.get_mut(start..start + bytes.len())
                .unwrap()
                .copy_from_slice(bytes);
        }
        assert_eq!(&buf[0x10..0x12], &[0xCC, 0xCC]);
        assert_eq!(&buf[0x12..0x14], &[0, 0]);
        assert_eq!(&buf[0x14..0x16], &[0xCC, 0xCC]);

        // Segment cache hit, diag shape counting, and invalidation on overlapping insert/remove.
        let idx = DirtySsboIndex::default();
        idx.insert_dirty_spans(
            0x4_0000_0000,
            50,
            1,
            &[(0, 0x1000)],
            &[(0, 0x40)],
            &[(0, PA_BASE, 0x1000)],
        );
        assert!(idx.try_record_overlays(&[(PA_BASE + 0x100, &[1, 2, 3, 4])]));
        assert!(idx.try_record_overlays(&[(PA_BASE + 0x104, &[5, 6, 7, 8])]));
        let targets = idx.top_overlay_targets(4);
        assert_eq!(targets, vec![((0x40, true), 2)]);

        // Inserting a second overlapping record must invalidate `last_overlay_hit` so the next
        // overlay rejects instead of silently targeting record 50!
        idx.insert_dirty_spans(
            0x4_0001_0000,
            51,
            2,
            &[(0, 0x1000)],
            &[(0, 0x40)],
            &[(0, PA_BASE, 0x1000)],
        );
        assert!(!idx.try_record_overlays(&[(PA_BASE + 0x108, &[9, 10, 11, 12])]));

        // Removing record 51 restores sole ownership of PA_BASE to record 50.
        let _ = idx.take_overlapping_phys(&[(PA_BASE, 0x1000)]);
        assert!(!idx.try_record_overlays(&[(PA_BASE + 0x108, &[9, 10, 11, 12])]));
    }

    #[test]
    fn land_gen_ignores_begin_and_report_early_land_but_tracks_ssbo_landings() {
        let idx = DirtySsboIndex::default();
        let g0 = idx.land_gen();

        // Inserting a report page and landing it early must NOT bump `land_gen`.
        let rep_id = crate::maxwell_3d::report_page_id(0);
        let rep = idx
            .try_insert_report(rep_id, (0x10_0000, 0x20_0000), (0, 16), 1, false)
            .expect("initial report insert");
        assert!(rep.is_new_record);
        idx.set_whole_page_report(rep_id, true);
        // Whole-page fast path accepts repeated reports for the same `rep_id` on the same frame
        // and still rejects a different `content_id` on the same physical frame.
        let sub = idx
            .try_insert_report(rep_id, (0x10_0000, 0x20_0000), (16, 32), 2, false)
            .expect("repeated whole-page report");
        assert!(!sub.is_new_record);
        assert!(sub.whole_page_registered);
        let other_rep = crate::maxwell_3d::report_page_id(1);
        assert!(
            idx.try_insert_report(other_rep, (0x11_0000, 0x20_0000), (0, 16), 3, false)
                .is_none(),
            "conflicting report page id on the same physical frame must be rejected"
        );
        assert!(
            idx.begin_early_land(rep_id, 2, &[(0, 0x1000)], &[(0, 0x1000)])
                .is_some()
        );
        assert_eq!(idx.land_gen(), g0);
        idx.finish_early_land_batch(&[(rep_id, 2, &[(0, 0x1000)], true)]);
        assert_eq!(idx.land_gen(), g0);

        // Inserting an SSBO and starting early land must NOT bump `land_gen`, while finishing
        // the non-report SSBO early land MUST bump `land_gen`.
        idx.insert_dirty_spans(
            0x4_0000_0000,
            77,
            10,
            &[(0, 0x1000)],
            &[(0, 0x1000)],
            &[(0, 0x30_0000, 0x1000)],
        );
        assert_eq!(idx.land_gen(), g0);
        assert!(
            idx.begin_early_land(77, 10, &[(0, 0x1000)], &[(0, 0x1000)])
                .is_some()
        );
        assert_eq!(idx.land_gen(), g0);
        idx.finish_early_land_batch(&[(77, 10, &[(0, 0x1000)], true)]);
        assert!(idx.land_gen() > g0);
    }

    #[test]
    fn begin_early_land_batch_bumps_inval_gen_once_and_rejects_stale_seq() {
        let idx = DirtySsboIndex::default();
        let part = [(0, 0x1000)];
        let rep_id = crate::maxwell_3d::report_page_id(4);
        let rep = idx
            .try_insert_report(rep_id, (0x10_0000, 0x20_0000), (0, 16), 5, false)
            .expect("initial report insert");
        assert!(rep.is_new_record);
        idx.set_whole_page_report(rep_id, true);
        let mut_before = idx.mutation_gen();
        // Repeated covered span keeps mutation_gen unchanged; new span bumps it once.
        let dup = idx
            .try_insert_report(rep_id, (0x10_0000, 0x20_0000), (0, 16), 6, false)
            .expect("covered whole-page report");
        assert!(dup.whole_page_registered);
        assert_eq!(idx.mutation_gen(), mut_before);
        let grown = idx
            .try_insert_report(rep_id, (0x10_0000, 0x20_0000), (16, 32), 7, false)
            .expect("grown whole-page report");
        assert!(grown.whole_page_registered);
        assert_eq!(idx.mutation_gen(), mut_before + 1);

        idx.insert_dirty_spans(
            0x4_0000_0000,
            101,
            11,
            &part,
            &[(0, 64)],
            &[(0, 0x40_0000, 0x1000)],
        );
        idx.insert_dirty_spans(
            0x4_0001_0000,
            102,
            22,
            &part,
            &[(0, 64)],
            &[(0, 0x41_0000, 0x1000)],
        );

        let inval0 = idx.inval_gen();
        // Batch: 101 matches, 102 has stale seq (21 != 22), rep_id matches.
        let targets = idx.begin_early_land_batch(&[
            EarlyLandRequest {
                content_id: 101,
                expected_write_seq: 11,
                part: &part,
                copied: &[(0, 64)],
                applied_overlay_patch_seq: 0,
                cutoff_op_seq: None,
            },
            EarlyLandRequest {
                content_id: 102,
                expected_write_seq: 21,
                part: &part,
                copied: &[(0, 64)],
                applied_overlay_patch_seq: 0,
                cutoff_op_seq: None,
            },
            EarlyLandRequest {
                content_id: rep_id,
                expected_write_seq: 7,
                part: &part,
                copied: &[(0, 32)],
                applied_overlay_patch_seq: 0,
                cutoff_op_seq: None,
            },
        ]);
        assert_eq!(targets.len(), 3);
        assert!(targets[0].is_some());
        assert!(targets[1].is_none());
        assert!(targets[2].is_some());
        // Multiple begun entries bump `inval_gen` exactly once.
        assert_eq!(idx.inval_gen(), inval0 + 1);

        // Starting again while in flight returns None and does NOT bump `inval_gen`.
        let again = idx.begin_early_land_batch(&[EarlyLandRequest {
            content_id: 101,
            expected_write_seq: 11,
            part: &part,
            copied: &[(0, 64)],
            applied_overlay_patch_seq: 0,
            cutoff_op_seq: None,
        }]);
        assert!(again[0].is_none());
        assert_eq!(idx.inval_gen(), inval0 + 1);
    }

    #[test]
    fn restore_records_and_push_host_sync_regions_bump_land_gen() {
        let idx = DirtySsboIndex::default();
        let part = [(0, 0x1000)];
        idx.insert_dirty_spans(
            0x4_0000_0000,
            201,
            1,
            &part,
            &[(0, 64)],
            &[(0, 0x50_0000, 0x1000)],
        );
        let taken = idx.take_overlapping_phys(&[(0x50_0000, 0x1000)]);
        assert_eq!(taken.records.len(), 1);
        let gen_after_take = idx.land_gen();

        idx.restore_records(taken.records);
        let gen_after_restore = idx.land_gen();
        assert!(
            gen_after_restore > gen_after_take,
            "restore_records must advance land_gen to invalidate cached fast stamps"
        );

        assert!(!idx.has_pending_syncs());
        idx.push_host_sync_regions(0x4_0000_0000, 201, vec![0], Vec::new());
        assert!(idx.has_pending_syncs());
        assert!(
            idx.land_gen() > gen_after_restore,
            "push_host_sync_regions must advance land_gen after setting has_pending_syncs"
        );
    }

    #[test]
    fn overlaps_va_with_pending_overlays_distinguishes_clean_and_overlaid_records() {
        let idx = DirtySsboIndex::default();
        let part = [(0, 0x1000)];
        idx.insert_dirty_spans(
            0x4_0000_0000,
            205,
            1,
            &part,
            &[(0, 64)],
            &[(0, 0x55_0000, 0x1000)],
        );
        assert!(idx.overlaps_va(0x4_0000_0000, 0x1000));
        assert!(!idx.overlaps_va_with_pending_overlays(0x4_0000_0000, 0x1000));

        assert!(idx.try_record_overlays(&[(0x55_0010, &[1, 2, 3, 4])]));
        assert!(idx.overlaps_va_with_pending_overlays(0x4_0000_0000, 0x1000));
        assert!(!idx.overlaps_va_with_pending_overlays(0x4_0001_0000, 0x1000));
    }

    struct StubWrittenBus {
        gmmu_gen: u64,
        host_epoch: Option<u64>,
        armed_epoch: Option<u64>,
        page_epochs: FxHashMap<viberden_types::PageIndex, viberden_types::ContentEpoch>,
        pa_base: u64,
        va_base: u64,
    }

    impl viberden_gpu_core::maxwell::GpuMemoryReader for StubWrittenBus {
        fn read_gpu(
            &mut self,
            _addr: GpuVAddr,
            dst: &mut [u8],
        ) -> Result<(), viberden_gpu_core::maxwell::GpuExecError> {
            dst.fill(0);
            Ok(())
        }
    }

    impl GpuMemoryBus for StubWrittenBus {
        fn write_gpu(
            &mut self,
            _addr: GpuVAddr,
            _src: &[u8],
        ) -> Result<(), viberden_gpu_core::maxwell::GpuExecError> {
            Ok(())
        }

        fn increment_syncpoint(
            &mut self,
            _id: u32,
        ) -> Result<(), viberden_gpu_core::maxwell::GpuExecError> {
            Ok(())
        }

        fn gpu_ticks(&self) -> u64 {
            0
        }

        fn resolve_gpu_physical_ranges(
            &self,
            addr: GpuVAddr,
            len: ByteLen,
            out: &mut Vec<(u64, u64)>,
        ) -> Result<(), viberden_gpu_core::maxwell::GpuExecError> {
            out.clear();
            let off = addr.get().saturating_sub(self.va_base);
            out.push((self.pa_base.saturating_add(off), len.get()));
            Ok(())
        }

        fn gmmu_mapping_generation(&self) -> Option<u64> {
            Some(self.gmmu_gen)
        }

        fn host_mapping_epoch(&self) -> Option<u64> {
            self.host_epoch
        }

        fn armed_invalidation_epoch(&self) -> Option<u64> {
            self.armed_epoch
        }

        fn validate_gpu_page_epochs(
            &self,
            stamps: &[(viberden_types::PageIndex, viberden_types::ContentEpoch)],
        ) -> bool {
            stamps
                .iter()
                .all(|&(pg, ep)| self.page_epochs.get(&pg).copied() == Some(ep))
        }
    }

    fn make_written_meta(
        entry_len: u64,
        gmmu_gen: u64,
        host_epoch: Option<u64>,
        armed_invalidation_epoch: Option<u64>,
        page_stamps: &[(u64, u64)],
        left_out: super::super::left_out::LeftOutPages,
    ) -> std::sync::Arc<WrittenBufferMeta> {
        std::sync::Arc::new(WrittenBufferMeta {
            meta_rev: 1,
            entry_len,
            gmmu_gen,
            host_epoch,
            cap_hit: false,
            armed_invalidation_epoch,
            has_hot_pages: false,
            page_stamps: page_stamps
                .iter()
                .map(|&(p, e)| {
                    (
                        viberden_types::PageIndex::new(p),
                        viberden_types::ContentEpoch::new(e),
                    )
                })
                .collect(),
            left_out,
        })
    }

    #[test]
    fn written_buffers_lookup_binds_when_written_before_p_and_rejects_unaligned_or_at_or_after_p() {
        const VA: u64 = 0x5_0000_0000;
        const PA: u64 = 0x60_0000;
        let idx = DirtySsboIndex::default();
        let surfaces = DirtySurfaceIndex::default();
        let mut bus = StubWrittenBus {
            gmmu_gen: 7,
            host_epoch: Some(3),
            armed_epoch: Some(11),
            page_epochs: FxHashMap::default(),
            pa_base: PA,
            va_base: VA,
        };
        let meta = make_written_meta(
            0x2000,
            7,
            Some(3),
            Some(11),
            &[(PA >> 12, 1), ((PA >> 12) + 1, 1)],
            super::super::left_out::LeftOutPages::default(),
        );
        idx.insert_dirty_spans_with_op(
            VA,
            55,
            1,
            &[(0, 0x1000)],
            &[(0, 0x100)],
            &[(0, PA, 0x1000)],
            true,
            10,
            Some(meta),
        );

        // Read at op_seq <= 10 must be rejected (`first_op_seq < P` required).
        assert_eq!(
            idx.lookup_written_buffer_window(VA + 0x20, 0x40, 16, 10, &surfaces, &mut bus),
            None
        );
        // Read at op_seq > 10 with aligned offset binds directly.
        assert_eq!(
            idx.lookup_written_buffer_window(VA + 0x20, 0x40, 16, 11, &surfaces, &mut bus),
            Some(TexelWindow {
                content_id: 55,
                offset: 0x20,
                len: 0x40,
            })
        );
        // Misaligned offset falls back to None.
        assert_eq!(
            idx.lookup_written_buffer_window(VA + 0x20, 0x40, 64, 11, &surfaces, &mut bus),
            None
        );
        // Mapping epoch mismatch (Rule 6) falls back to None.
        bus.gmmu_gen = 8;
        assert_eq!(
            idx.lookup_written_buffer_window(VA + 0x20, 0x40, 16, 11, &surfaces, &mut bus),
            None
        );
    }

    #[test]
    fn written_buffers_lookup_falls_back_when_pending_or_in_flight_overlay_intersects_range() {
        const VA: u64 = 0x5_1000_0000;
        const PA: u64 = 0x70_0000;
        let idx = DirtySsboIndex::default();
        let surfaces = DirtySurfaceIndex::default();
        let mut bus = StubWrittenBus {
            gmmu_gen: 1,
            host_epoch: Some(1),
            armed_epoch: Some(1),
            page_epochs: FxHashMap::default(),
            pa_base: PA,
            va_base: VA,
        };
        let meta = make_written_meta(
            0x1000,
            1,
            Some(1),
            Some(1),
            &[(PA >> 12, 1)],
            super::super::left_out::LeftOutPages::default(),
        );
        idx.insert_dirty_spans_with_op(
            VA,
            66,
            1,
            &[(0, 0x1000)],
            &[(0, 0x200)],
            &[(0, PA, 0x1000)],
            true,
            5,
            Some(meta),
        );

        // Pending CPU overlay at [0x40..0x48) blocks overlapping slice, allows disjoint slice.
        assert!(idx.try_record_overlays(&[(PA + 0x40, &[0xAA; 8])]));
        assert_eq!(
            idx.lookup_written_buffer_window(VA + 0x30, 0x20, 16, 6, &surfaces, &mut bus),
            None
        );
        assert!(
            idx.lookup_written_buffer_window(VA + 0x100, 0x20, 16, 6, &surfaces, &mut bus)
                .is_some()
        );

        // Taken into in_flight_overlays (not yet acked by VulkanWorker) still blocks overlap.
        let (seq, _) = idx.take_overlays_for(66).expect("overlay expected");
        assert_eq!(
            idx.lookup_written_buffer_window(VA + 0x30, 0x20, 16, 6, &surfaces, &mut bus),
            None
        );

        // Once VulkanWorker acks Patch delivery, lookup binds again.
        idx.ack_overlay_patches_delivered(&[(66, seq)]);
        assert_eq!(
            idx.lookup_written_buffer_window(VA + 0x30, 0x20, 16, 6, &surfaces, &mut bus),
            Some(TexelWindow {
                content_id: 66,
                offset: 0x30,
                len: 0x20,
            })
        );
    }

    #[test]
    fn written_buffers_lookup_clean_pages_validates_stamps_and_left_out() {
        const VA: u64 = 0x5_2000_0000;
        const PA: u64 = 0x80_0000;
        let idx = DirtySsboIndex::default();
        let surfaces = DirtySurfaceIndex::default();
        let mut page_epochs = FxHashMap::default();
        page_epochs.insert(
            viberden_types::PageIndex::new(PA >> 12),
            viberden_types::ContentEpoch::new(4),
        );
        page_epochs.insert(
            viberden_types::PageIndex::new((PA >> 12) + 1),
            viberden_types::ContentEpoch::new(4),
        );
        let mut bus = StubWrittenBus {
            gmmu_gen: 2,
            host_epoch: Some(9),
            armed_epoch: Some(50),
            page_epochs,
            pa_base: PA,
            va_base: VA,
        };
        let mut left_out = super::super::left_out::LeftOutPages::default();
        left_out.add(
            &[viberden_types::PageIndex::new((PA >> 12) + 1)],
            &[(PA, 0x2000, 0)],
        );
        let meta = make_written_meta(
            0x2000,
            2,
            Some(9),
            Some(50),
            &[(PA >> 12, 4), ((PA >> 12) + 1, 4)],
            left_out,
        );
        // Only [0..0x40) is GPU-written; [0x100..0x140) is clean on page 0; [0x1000..0x1040) is left_out on page 1.
        idx.insert_dirty_spans_with_op(
            VA,
            88,
            1,
            &[(0, 0x1000)],
            &[(0, 0x40)],
            &[(0, PA, 0x1000)],
            true,
            10,
            Some(meta),
        );

        // Clean slice on page 0 binds when stamps match.
        assert_eq!(
            idx.lookup_written_buffer_window(VA + 0x100, 0x40, 16, 11, &surfaces, &mut bus),
            Some(TexelWindow {
                content_id: 88,
                offset: 0x100,
                len: 0x40,
            })
        );
        // Slice on left_out page 1 falls back to None.
        assert_eq!(
            idx.lookup_written_buffer_window(VA + 0x1000, 0x40, 16, 11, &surfaces, &mut bus),
            None
        );
        // When armed_epoch advances and page epoch mutates, clean slice falls back to None while
        // GPU-written slice [0..0x40) still binds directly.
        bus.armed_epoch = Some(51);
        bus.page_epochs.insert(
            viberden_types::PageIndex::new(PA >> 12),
            viberden_types::ContentEpoch::new(5),
        );
        assert_eq!(
            idx.lookup_written_buffer_window(VA + 0x100, 0x40, 16, 11, &surfaces, &mut bus),
            None
        );
        assert_eq!(
            idx.lookup_written_buffer_window(VA, 0x40, 16, 11, &surfaces, &mut bus),
            Some(TexelWindow {
                content_id: 88,
                offset: 0,
                len: 0x40,
            })
        );
    }

    #[test]
    fn image_op_seq_guard_skips_current_and_keeps_producer_for_mixed_pre_and_cur_ops() {
        const VA_A: u64 = 0x5_0000_0000;
        const PA_A: u64 = 0x500_0000;
        const VA_B: u64 = 0x5_0001_0000;
        const PA_B: u64 = 0x501_0000;
        let idx = DirtySsboIndex::default();

        // Record A was dirtied only at op_seq = 5 (current ImageStage command).
        idx.insert_dirty_spans_with_op(
            VA_A,
            91,
            1,
            &[(0, 0x1000)],
            &[(0, 0x40)],
            &[(0, PA_A, 0x1000)],
            true,
            5,
            None,
        );
        // Record B was dirtied at op_seq = 1 ([0..0x40)) and again at op_seq = 5 ([0x40..0x80)).
        idx.insert_dirty_spans_with_op(
            VA_B,
            92,
            1,
            &[(0, 0x1000)],
            &[(0, 0x40)],
            &[(0, PA_B, 0x1000)],
            true,
            1,
            None,
        );
        assert!(
            idx.add_exact_dirty_span_with_op(92, (0, 0x1000), (0x40, 0x80), true, 5, None)
                .is_some()
        );

        {
            let _guard = super::ImageOpSeqGuard::enter(5);
            // A (first_op_seq == 5) must be invisible to op 5.
            assert!(!idx.overlaps_exact_va_before(VA_A, 0x40, 5));
            assert!(!idx.overlaps_exact_phys(&[(PA_A, 0x40)]));
            assert!(
                idx.take_overlapping_exact_phys(&[(PA_A, 0x40)])
                    .records
                    .is_empty()
            );

            // B's [0..0x40) span (op 1 < 5) must land with keep_producer == true, while B stays
            // in the index with first_op_seq advanced to 5 so a second read at op 5 skips it.
            assert!(idx.overlaps_exact_va_before(VA_B, 0x40, 5));
            assert!(!idx.overlaps_exact_va_before(VA_B + 0x40, 0x40, 5));
            assert!(idx.overlaps_exact_phys(&[(PA_B, 0x40)]));
            assert!(!idx.overlaps_exact_phys(&[(PA_B + 0x40, 0x40)]));

            let taken_b = idx.take_overlapping_exact_phys(&[(PA_B, 0x40)]);
            assert_eq!(taken_b.records.len(), 1);
            assert_eq!(taken_b.keep_producer, vec![true]);
            drop(taken_b);

            assert_eq!(
                idx.count(),
                2,
                "record B must remain in DirtySsboIndex for op 5"
            );
            assert_eq!(idx.records().get(92).unwrap().first_op_seq, 5);
            assert!(
                idx.take_overlapping_exact_phys(&[(PA_B, 0x40)])
                    .records
                    .is_empty(),
                "second read at op 5 must not re-land already-landed pre-5 span"
            );
        }

        // After ImageOpSeqGuard drops, both A and B land normally with keep_producer == false.
        let taken_after = idx.take_overlapping_exact_phys(&[(PA_A, 0x40), (PA_B + 0x40, 0x40)]);
        assert_eq!(taken_after.records.len(), 2);
        assert_eq!(taken_after.keep_producer, vec![false, false]);
        drop(taken_after);
        assert_eq!(idx.count(), 0);
    }

    #[test]
    fn lookup_written_buffer_window_uses_entry_va_filter_and_finds_clean_subrange_outside_dirty_spans()
     {
        const VA: u64 = 0x6_0000_0000;
        const PA: u64 = 0x600_0000;
        let idx = DirtySsboIndex::default();
        let surfaces = DirtySurfaceIndex::default();
        let mut bus = StubWrittenBus {
            gmmu_gen: 2,
            host_epoch: Some(9),
            armed_epoch: Some(50),
            page_epochs: FxHashMap::default(),
            pa_base: PA,
            va_base: VA,
        };
        bus.page_epochs.insert(
            viberden_types::PageIndex::new((PA >> 12) + 2),
            viberden_types::ContentEpoch::new(4),
        );
        let meta = make_written_meta(
            0x4000,
            2,
            Some(9),
            Some(50),
            &[(PA >> 12, 4), ((PA >> 12) + 2, 4)],
            super::super::left_out::LeftOutPages::default(),
        );
        // Dirty span is only on page 0 ([0..0x40)), while window covers [VA..VA+0x4000).
        idx.insert_dirty_spans_with_op(
            VA,
            99,
            1,
            &[(0, 0x1000)],
            &[(0, 0x40)],
            &[(0, PA, 0x1000)],
            true,
            10,
            Some(meta),
        );

        // Far-away VA is rejected lock-free without scanning records.
        assert!(!idx.may_overlap_entry_va_lockfree(VA + 0x10_0000, 0x40));
        assert_eq!(
            idx.lookup_written_buffer_window(VA + 0x10_0000, 0x40, 16, 11, &surfaces, &mut bus),
            None
        );
        // Clean subrange on page 2 ([0x2000..0x2040)) is OUTSIDE dirty_spans ([0..0x1000)) yet
        // INSIDE entry_va bounds ([0..0x4000)) and must still bind.
        assert!(idx.may_overlap_entry_va_lockfree(VA + 0x2000, 0x40));
        assert_eq!(
            idx.lookup_written_buffer_window(VA + 0x2000, 0x40, 16, 11, &surfaces, &mut bus),
            Some(TexelWindow {
                content_id: 99,
                offset: 0x2000,
                len: 0x40,
            })
        );
    }

    #[test]
    fn report_page_early_land_does_not_bump_non_report_inval_gen_or_clear_entry_va_bounds() {
        const SSBO_VA: u64 = 0x6_1000_0000;
        const SSBO_PA: u64 = 0x700_0000;
        const REP_VA: u64 = 0x8_0000_0000;
        const REP_PA: u64 = 0x800_0000;
        let idx = DirtySsboIndex::default();
        let meta = make_written_meta(
            0x4000,
            1,
            Some(1),
            Some(1),
            &[(SSBO_PA >> 12, 1)],
            super::super::left_out::LeftOutPages::default(),
        );
        idx.insert_dirty_spans_with_op(
            SSBO_VA,
            101,
            1,
            &[(0, 0x1000)],
            &[(0, 0x100)],
            &[(0, SSBO_PA, 0x1000)],
            true,
            5,
            Some(meta),
        );
        let rep_id = crate::maxwell_3d::report_page_id(42);
        assert!(
            idx.try_insert_report(rep_id, (REP_VA, REP_PA), (0, 16), 2, false)
                .is_some()
        );
        let inval0 = idx.inval_gen();
        let non_rep0 = idx.non_report_inval_gen();
        assert!(idx.may_overlap_entry_va_lockfree(SSBO_VA + 0x2000, 0x40));

        // Report-page early land bumps `inval_gen` but leaves `non_report_inval_gen` and `entry_va` intact.
        assert!(
            idx.begin_early_land(rep_id, 2, &[(0, 0x1000)], &[(0, 0x1000)])
                .is_some()
        );
        assert_eq!(idx.inval_gen(), inval0 + 1);
        assert_eq!(idx.non_report_inval_gen(), non_rep0);
        idx.finish_early_land(rep_id, 2, &[(0, 0x1000)], true);
        assert_eq!(idx.inval_gen(), inval0 + 2);
        assert_eq!(idx.non_report_inval_gen(), non_rep0);
        assert!(idx.may_overlap_entry_va_lockfree(SSBO_VA + 0x2000, 0x40));

        // Non-report SSBO early land DOES bump `non_report_inval_gen` and clears `entry_va` on finish.
        assert!(
            idx.begin_early_land(101, 1, &[(0, 0x1000)], &[(0, 0x1000)])
                .is_some()
        );
        assert_eq!(idx.non_report_inval_gen(), non_rep0 + 1);
        idx.finish_early_land(101, 1, &[(0, 0x1000)], true);
        assert_eq!(idx.non_report_inval_gen(), non_rep0 + 2);
        assert!(!idx.may_overlap_entry_va_lockfree(SSBO_VA + 0x2000, 0x40));
    }

    #[test]
    fn begin_early_land_batch_masks_unapplied_overlays_and_keeps_applied_in_flight() {
        let idx = DirtySsboIndex::default();
        #[expect(
            clippy::items_after_statements,
            reason = "next to the only code that uses it"
        )]
        const VA: u64 = 0x5_0000_0000;
        #[expect(
            clippy::items_after_statements,
            reason = "next to the only code that uses it"
        )]
        const PA: u64 = 0x5000_0000;
        let part = [(0, 0x1000)];
        idx.insert_dirty_spans(VA, 301, 10, &part, &[(0, 0x100)], &[(0, PA, 0x1000)]);

        // First overlay gets taken into in_flight with patch_seq = 1 (already applied on GPU copy).
        assert!(idx.try_record_overlays(&[(PA + 0x10, &[0xAA; 8])]));
        let (seq1, _) = idx.take_overlays_for(301).expect("patch_seq 1");
        // Second overlay gets taken into in_flight with patch_seq = 2 (NOT yet applied on GPU copy).
        assert!(idx.try_record_overlays(&[(PA + 0x40, &[0xBB; 16])]));
        let (seq2, _) = idx.take_overlays_for(301).expect("patch_seq 2");
        assert!(seq2 > seq1);
        // Third overlay stays in pending_overlays (always unapplied).
        assert!(idx.try_record_overlays(&[(PA + 0x80, &[0xCC; 4])]));

        let targets = idx.begin_early_land_batch(&[EarlyLandRequest {
            content_id: 301,
            expected_write_seq: 10,
            part: &part,
            copied: &[(0, 0x100)],
            applied_overlay_patch_seq: seq1,
            cutoff_op_seq: None,
        }]);
        let target = targets[0]
            .as_ref()
            .expect("overlay-aware early land allowed");
        assert_eq!(idx.early_land_blocked_in_flight_overlay(), 0);
        // seq1 (`0x10..0x18`) is NOT masked; seq2 (`0x40..0x50`) and pending (`0x80..0x84`) ARE masked.
        assert_eq!(target.masked_overlays, vec![(0x40, 0x50), (0x80, 0x84)]);
        idx.finish_early_land(301, 10, &part, true);
    }

    #[test]
    fn try_record_overlays_triggers_read_history_at_8_and_stale_frame_fallback_at_16() {
        let idx = DirtySsboIndex::default();
        #[expect(
            clippy::items_after_statements,
            reason = "next to the only code that uses it"
        )]
        const VA: u64 = 0x6_0000_0000;
        #[expect(
            clippy::items_after_statements,
            reason = "next to the only code that uses it"
        )]
        const PA: u64 = 0x6000_0000;
        let part = [(0, 0x1000)];
        let piece = VA / PIECE_BYTES;

        idx.on_frame_presented();
        idx.insert_dirty_spans(VA, 401, 1, &part, &[(0, 0x1000)], &[(0, PA, 0x1000)]);

        // Same frame: hits 1..=20 all succeed, and hit #8 records read history.
        for i in 0..20_u64 {
            assert!(idx.try_record_overlays(&[(PA + (i * 16), &[0x11; 4])]));
            if i == 7 {
                assert!(idx.is_in_read_history(piece));
            }
        }
        assert!(idx.is_in_read_history(piece));

        // Next frame: the write goes on beside the GPU while that still draws the frame before.
        idx.on_frame_presented();
        idx.note_frame_fence(7);
        idx.note_gpu_reached(6);
        assert!(idx.try_record_overlays(&[(PA + 0x180, &[0x22; 4])]));
        let two_writes: [(u64, &[u8]); 2] = [(PA + 0x190, &[0x22; 4]), (PA + 0x1a0, &[0x22; 4])];
        assert!(idx.try_record_overlays(&two_writes));

        // Drawn: at >= 16 hits it falls back so HostMemory lands this piece, which waits for nothing.
        idx.note_gpu_reached(7);
        assert!(!idx.try_record_overlays(&two_writes));
        let fb_before = idx.overlay_fallbacks.load(Ordering::Relaxed);
        assert!(!idx.try_record_overlays(&[(PA + 0x200, &[0x22; 4])]));
        assert_eq!(idx.overlay_fallbacks.load(Ordering::Relaxed), fb_before + 1);
    }
}
