//! Resident storage buffers and their readback.

use std::ops::BitOr;
use std::sync::Arc;

use ash::vk;
use ash::vk::{
    AccessFlags as Acc, BufferUsageFlags as BufUse, MemoryPropertyFlags as Mpf,
    PipelineStageFlags as Stg,
};
use viberden_shader::{MAX_SSBO_BIND_RANGE, ShaderStage};
use viberden_types::GpuFenceSeq;

use super::barriers::{buffer_writers, graphics_shader_stages};
use super::batch::MAX_EAGER_STAGING_POOL;
use super::descriptors::alloc_transient_buffer;
use super::fused_draw::DrawTransient;
use super::perf::Vk3dPerfAtomics;
use super::requests::ResidentSsboUpdate;
use super::{Maxwell3dVkSession, Res, SsboReadback, finished_err};
use crate::cmd_ops::wait_timeline_semaphore_raw;
use crate::context_probe::vk_err;
use crate::resident_surfaces::FxHashMap;
use crate::resources::{VkBufferEntry, dev_handles};
use crate::spans;
use crate::upload_arena::UploadArena;
use crate::{VkBackendError as E, VkHeadlessContext};

/// An eager SSBO readback once its staging buffer exists.
pub(super) type StagedEagerReadback = (u64, PendingEagerSsboReadback);

/// Flat buffer storing diff runs `(abs_off, data_off, len)` without per-run `Vec` allocations.
#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub(crate) struct FlatByteDiffs {
    pub(crate) data: Vec<u8>,
    pub(crate) runs: Vec<(usize, usize, usize)>,
}

/// Completed eager SSBO readback awaiting batched landing into `HostMemory`.
pub(crate) struct PreparedEarlySsboCopy {
    pub(crate) content_id: u64,
    pub(crate) write_seq: u64,
    pub(crate) applied_overlay_patch_seq: u64,
    pub(crate) part: Vec<(u64, u64)>,
    pub(crate) copied: Vec<(u64, u64)>,
    pub(crate) changes: FlatByteDiffs,
    eager: PendingEagerSsboReadback,
}

/// Content id, source buffer, `(start, end, staging offset)` copies and sizes of an eager SSBO readback.
pub(super) type EagerReadbackJob = (u64, vk::Buffer, EarlyCopyPlan);

/// Content id, source buffer, dirty `start..end` and staging offset of one SSBO copy.
type DirtyCopyJob = (u64, vk::Buffer, usize, usize, u64);

/// Offset of the first 32-bit word at or after `from` that is equal in both slices (`equal`), or that
/// differs. Both slices have the same length; a shorter tail counts as a word.
fn next_word(old: &[u8], new: &[u8], from: usize, equal: bool) -> Option<usize> {
    let old_rem = old.get(from..)?;
    let new_rem = new.get(from..)?;
    let mut off = 0usize;
    if !equal {
        // Skip identical 32-byte blocks first (auto-vectorizes to AVX2 `vpcmpeqb`/`vpmovmskb`)
        // before scanning individual 32-bit words inside the first differing block.
        let (old32, _) = old_rem.as_chunks::<32>();
        let (new32, _) = new_rem.as_chunks::<32>();
        let skip_blocks = old32
            .iter()
            .zip(new32)
            .take_while(|(a, b)| a == b)
            .count();
        off = skip_blocks.saturating_mul(32);
    } else {
        // Skip 32-byte blocks where all eight 32-bit lanes differ before narrowing to 4-byte words.
        let (old32, _) = old_rem.as_chunks::<32>();
        let (new32, _) = new_rem.as_chunks::<32>();
        for (a, b) in old32.iter().zip(new32) {
            let (aw, _) = a.as_chunks::<4>();
            let (bw, _) = b.as_chunks::<4>();
            if aw[0] == bw[0]
                || aw[1] == bw[1]
                || aw[2] == bw[2]
                || aw[3] == bw[3]
                || aw[4] == bw[4]
                || aw[5] == bw[5]
                || aw[6] == bw[6]
                || aw[7] == bw[7]
            {
                break;
            }
            off = off.saturating_add(32);
        }
    }
    let (old_words, old_tail) = old_rem.get(off..)?.as_chunks::<4>();
    let (new_words, new_tail) = new_rem.get(off..)?.as_chunks::<4>();
    let words = old_words
        .iter()
        .zip(new_words)
        .position(|(a, b)| (a == b) == equal)
        .or_else(|| {
            (!old_tail.is_empty() && (old_tail == new_tail) == equal).then_some(old_words.len())
        })?;
    Some(from.saturating_add(off).saturating_add(words.saturating_mul(4)))
}

/// Runs of 32-bit words, as `(offset, bytes)`, that the GPU changed in a buffer since `shadow` was
/// taken. `shadow` stays as it is.
///
/// Equal words between two runs are left out. The GPU did not change them, but the guest CPU may
/// have done so after the upload, and writing them back would undo that.
pub(crate) fn diff_against_shadow(shadow: &[u8], live: &[u8]) -> Vec<(usize, Vec<u8>)> {
    const PAGE: usize = 4096;
    let mut out: Vec<(usize, Vec<u8>)> = Vec::new();
    for (page, (old, new)) in shadow.chunks(PAGE).zip(live.chunks(PAGE)).enumerate() {
        let len = old.len().min(new.len());
        let (Some(old), Some(new)) = (old.get(..len), new.get(..len)) else {
            continue;
        };
        if old == new {
            continue;
        }
        let page_start = page.saturating_mul(PAGE);
        let mut at = 0;
        while let Some(start) = next_word(old, new, at, false) {
            at = next_word(old, new, start, true).unwrap_or(len);
            let abs_start = page_start.saturating_add(start);
            let bytes = new.get(start..at).unwrap_or_default();
            match out.last_mut() {
                Some((prev, run)) if prev.saturating_add(run.len()) == abs_start => {
                    run.extend_from_slice(bytes);
                }
                _ => out.push((abs_start, bytes.to_vec())),
            }
        }
    }
    out
}

/// Appends runs of 32-bit words that differ between `shadow` and `live` into `out`, offsetting
/// absolute positions by `base_off` and coalescing contiguous runs across page boundaries without
/// per-run heap allocations.
pub(crate) fn diff_against_shadow_flat_into(
    shadow: &[u8],
    live: &[u8],
    base_off: usize,
    out: &mut FlatByteDiffs,
) {
    const PAGE: usize = 4096;
    for (page, (old, new)) in shadow.chunks(PAGE).zip(live.chunks(PAGE)).enumerate() {
        let len = old.len().min(new.len());
        let (Some(old), Some(new)) = (old.get(..len), new.get(..len)) else {
            continue;
        };
        if old == new {
            continue;
        }
        let page_start = base_off.saturating_add(page.saturating_mul(PAGE));
        let mut at = 0;
        while let Some(start) = next_word(old, new, at, false) {
            at = next_word(old, new, start, true).unwrap_or(len);
            let abs_start = page_start.saturating_add(start);
            let bytes = new.get(start..at).unwrap_or_default();
            let data_off = out.data.len();
            out.data.extend_from_slice(bytes);
            match out.runs.last_mut() {
                Some((prev_abs, prev_data, prev_len))
                    if prev_abs.saturating_add(*prev_len) == abs_start
                        && prev_data.saturating_add(*prev_len) == data_off =>
                {
                    *prev_len = prev_len.saturating_add(bytes.len());
                }
                _ => out.runs.push((abs_start, data_off, bytes.len())),
            }
        }
    }
}

/// Like [`diff_against_shadow`], and brings `shadow` up to date.
pub(crate) fn diff_and_update_shadow(shadow: &mut [u8], live: &[u8]) -> Vec<(usize, Vec<u8>)> {
    let spans = diff_against_shadow(shadow, live);
    for (start, bytes) in &spans {
        if let Some(stale) = shadow.get_mut(*start..start.saturating_add(bytes.len())) {
            stale.copy_from_slice(bytes);
        }
    }
    spans
}

/// Stretches of a storage buffer, counted from its first byte.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct SsboPart {
    pub(crate) content_id: u64,
    pub(crate) spans: Vec<(u64, u64)>,
}

/// What the worker copies back without being asked, as of the write numbered `write_seq`. Without
/// spans it only tells that number, for the copies that were asked for before.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct EarlyCopy {
    pub(crate) part: SsboPart,
    pub(crate) write_seq: u64,
}

impl EarlyCopy {
    /// Whether it asks for bytes, and not only tells the number of a write.
    pub(crate) const fn has_bytes(&self) -> bool {
        !self.part.spans.is_empty()
    }
}

/// Controls which history-predicted SSBOs are skipped when coalescing eager DMA copies on batch
/// submission (e.g. to avoid duplicating copies already recorded by `readback_dirty_resident_ssbos`).
#[derive(Clone, Copy)]
pub(super) enum EagerSkip<'a> {
    None,
    All,
    Ids(&'a [u64]),
}

pub(super) struct SsboPatchCopy {
    src_buf: vk::Buffer,
    src_off: u64,
    dst_buf: vk::Buffer,
    dst_off: u64,
    size: u64,
}

impl SsboPatchCopy {
    const fn dst_end(&self) -> u64 {
        self.dst_off.saturating_add(self.size)
    }

    fn writes_over(&self, other: &Self) -> bool {
        self.dst_buf == other.dst_buf
            && self.dst_off < other.dst_end()
            && other.dst_off < self.dst_end()
    }
}

/// Whether the copy at `next` writes bytes that a copy since `first` has already written.
fn overwrites_unordered_copy(copies: &[SsboPatchCopy], first: usize, next: usize) -> bool {
    let (Some(earlier), Some(copy)) = (copies.get(first..next), copies.get(next)) else {
        return false;
    };
    earlier.iter().any(|e| copy.writes_over(e))
}

/// Reserved `content_id` for shared zero-filled dummy buffers backing NULL guest SSBO pointers.
pub(crate) const NULL_SSBO_CONTENT_ID: u64 = u64::MAX;

/// Reserved `content_id` of the buffers that back NULL guest pointers that a shader may write
/// through. Each use gets zeros of its own, and nobody reads them back.
pub(crate) const SCRATCH_SSBO_CONTENT_ID: u64 = u64::MAX - 1;

/// What a [`SCRATCH_SSBO_CONTENT_ID`] buffer holds before its use, and the most bytes it can have.
pub(crate) static NULL_SSBO_BYTES: [u8; 4096] = [0; 4096];

/// Tag bit identifying resident geometry (VB/IB) buffers, which are managed exclusively by
/// `GeomBufferCache` and never LRU-evicted by `ResidentSsboBuffers`.
const GEOM_CONTENT_ID_BIT: u64 = 1u64 << 62;
const GEOM_BUF_CACHE_SLOTS: usize = 2048;
const GEOM_BUF_CACHE_MASK: usize = GEOM_BUF_CACHE_SLOTS - 1;

/// Whether shaders may write the buffer that a draw takes its vertices or indices from.
pub(super) const fn is_shared_geometry(content_id: u64) -> bool {
    content_id & GEOM_CONTENT_ID_BIT == 0
}

/// 2048-slot 1-way direct-mapped L1/L2 cache (~48 KiB) fronting `ResidentSsboBuffers::buffers` with
/// Fibonacci-hashed single-branch lookup on the hot `vk-worker` draw path.
struct GeomBufDirectCache {
    slots: Box<[(u64, vk::Buffer, u64)]>,
}

impl Default for GeomBufDirectCache {
    fn default() -> Self {
        Self {
            slots: vec![(0, vk::Buffer::null(), 0); GEOM_BUF_CACHE_SLOTS].into_boxed_slice(),
        }
    }
}

impl GeomBufDirectCache {
    #[inline]
    fn slot_idx(cid: u64) -> usize {
        let mixed = cid.wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 53;
        usize::try_from(mixed & (GEOM_BUF_CACHE_MASK as u64)).unwrap_or(0)
    }

    #[inline]
    fn get(&self, cid: u64) -> Option<(vk::Buffer, u64)> {
        let &(cached_cid, buf, size_bytes) = self.slots.get(Self::slot_idx(cid))?;
        (cached_cid == cid && cached_cid != 0).then_some((buf, size_bytes))
    }

    #[inline]
    fn put(&mut self, cid: u64, buf: vk::Buffer, size_bytes: u64) {
        if let Some(slot) = self.slots.get_mut(Self::slot_idx(cid)) {
            *slot = (cid, buf, size_bytes);
        }
    }

    #[inline]
    fn invalidate(&mut self, cid: u64) {
        if let Some(slot) = self.slots.get_mut(Self::slot_idx(cid))
            && slot.0 == cid
        {
            slot.0 = 0;
        }
    }

    #[inline]
    fn clear(&mut self) {
        self.slots.fill((0, vk::Buffer::null(), 0));
    }
}

/// An early copy that the GPU finished and that no later write made stale.
#[cfg(test)]
pub(crate) struct FinishedEarlyCopy<'a> {
    pub(crate) content_id: u64,
    /// Number of the last write that it has.
    pub(crate) write_seq: u64,
    /// The part of the window that was asked for.
    pub(crate) part: &'a [(u64, u64)],
    /// The bytes there that the GPU wrote.
    pub(crate) copied: &'a [(u64, u64)],
    /// Those of them that are not as before, by offset.
    pub(crate) changes: &'a [(usize, Vec<u8>)],
}

/// Which bytes of a buffer an early copy takes, and as of which write.
pub(super) struct EarlyCopyPlan {
    /// What was asked for. The bytes of it that the GPU did not write are in memory already.
    part: Vec<(u64, u64)>,
    /// Those that the GPU wrote, as `(start, end, offset in the copy)`.
    pub(super) spans: Vec<(usize, usize, u64)>,
    pub(super) total_bytes: u64,
    write_gen: u64,
    puller_write_seq: u64,
}

pub(super) struct PendingEagerSsboReadback {
    pub(super) plan: EarlyCopyPlan,
    pub(super) fence: u64,
    pub(super) on_side_queue: bool,
    pub(super) staging: VkBufferEntry,
    /// Highest global `overlay_patch_seq` already recorded on resident buffers before this copy.
    pub(super) applied_overlay_patch_seq: u64,
    /// It was finished and memory did not take it. It stays for whoever asks for the bytes.
    pub(super) refused: bool,
}

/// Non-blocking wait target returned by [`Maxwell3dVkSession::prepare_urgent_early_land_nonblocking`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum UrgentLandWait {
    Main(u64),
    Side(u64),
}

impl PendingEagerSsboReadback {
    /// Where the bytes from `start` to `end` of the buffer are in the copy, if it has them.
    fn place_of(&self, start: usize, end: usize) -> Option<std::ops::Range<usize>> {
        let holds = |&&(s, e, _): &&(usize, usize, u64)| s <= start && end <= e;
        let &(s, _, offset) = self.plan.spans.iter().find(holds)?;
        let from = (usize::try_from(offset).ok()?).checked_add(start.checked_sub(s)?)?;
        Some(from..from.checked_add(end.checked_sub(start)?)?)
    }

    /// Whether nobody wrote to `buffer` since.
    const fn is_current(&self, buffer: &ResidentSsboBuffer) -> bool {
        self.plan.write_gen == buffer.write_gen
    }

    /// Whether another early copy of `buffer` would have nothing that this one lacks.
    fn is_enough(&self, buffer: &ResidentSsboBuffer) -> bool {
        if !self.is_current(buffer) {
            return false;
        }
        if self.plan.part == buffer.early_part {
            return true;
        }
        if buffer.early_part.is_empty() || buffer.shadow.is_none() || buffer.dirty_spans.is_empty() {
            return true;
        }
        // Zero-alloc two-pointer intersection of sorted `dirty_spans` and sorted `early_part`.
        let mut di = 0_usize;
        let mut pi = 0_usize;
        while let (Some(&(ds, de)), Some(&(ps, pe))) =
            (buffer.dirty_spans.get(di), buffer.early_part.get(pi))
        {
            let ps = usize::try_from(ps).unwrap_or(usize::MAX);
            let pe = usize::try_from(pe).unwrap_or(usize::MAX);
            if de <= ps {
                di += 1;
            } else if pe <= ds {
                pi += 1;
            } else {
                let s = ds.max(ps);
                let e = de.min(pe);
                if s < e && self.place_of(s, e).is_none() {
                    return false;
                }
                if de <= pe {
                    di += 1;
                } else {
                    pi += 1;
                }
            }
        }
        true
    }
}

/// Resolved resident SSBO binding for descriptor set 0 preparation.
pub(super) enum ResolvedResidentSsbo {
    Scratch(&'static [u8]),
    Buffer(vk::Buffer, u64, u64),
}

const MAX_INLINE_BUF_RANGES: usize = 8;
const MAX_OVERFLOW_BUF_RANGES: usize = 1024;
const UNSORTED_TAIL_COMPACT_THRESHOLD: usize = 128;

/// Compact per-`vk::Buffer` touched byte-range set (up to 8 inline sorted merged spans, spilling
/// into a pooled `Vec` with O(1) append + lazy sort/merge compaction up to 1024 merged spans before
/// conservatively overflowing to `whole = true`) for zero-alloc upload-reordering dependency
/// tracking.
#[derive(Default)]
struct BufRangeEntry {
    whole: bool,
    len: u8,
    /// Number of sorted, merged prefix spans in `overflow` (`0..sorted_len`); elements in
    /// `sorted_len..v.len()` are unsorted O(1)-appended spans compacted lazily.
    sorted_len: u16,
    spans: [(u64, u64); MAX_INLINE_BUF_RANGES],
    overflow: Option<Vec<(u64, u64)>>,
}

impl BufRangeEntry {
    #[inline]
    fn mark_whole(&mut self, pool: &mut Vec<Vec<(u64, u64)>>) {
        self.whole = true;
        self.sorted_len = 0;
        if let Some(mut v) = self.overflow.take() {
            v.clear();
            if pool.len() < 32 {
                pool.push(v);
            }
        }
    }

    #[cold]
    fn compact_overflow(&mut self, pool: &mut Vec<Vec<(u64, u64)>>) {
        let Some(ref mut v) = self.overflow else {
            return;
        };
        if v.len() <= 1 {
            self.sorted_len = v.len() as u16;
            return;
        }
        v.sort_unstable_by_key(|&(s, _)| s);
        let mut w = 0usize;
        for r in 1..v.len() {
            let (rs, re) = v[r];
            if rs <= v[w].1 {
                if re > v[w].1 {
                    v[w].1 = re;
                }
            } else {
                w += 1;
                v[w] = (rs, re);
            }
        }
        v.truncate(w + 1);
        if v.len() > MAX_OVERFLOW_BUF_RANGES {
            self.mark_whole(pool);
        } else {
            self.sorted_len = v.len() as u16;
        }
    }

    #[inline]
    fn mark_range(&mut self, start: u64, end: u64, pool: &mut Vec<Vec<(u64, u64)>>) {
        if self.whole || start >= end {
            return;
        }
        if let Some(ref mut v) = self.overflow {
            let v_len = v.len();
            if let Some(&mut (ref mut ls, ref mut le)) = v.last_mut()
                && start <= *le
                && end >= *ls
            {
                if start < *ls {
                    *ls = start;
                    // Extending the last sorted element leftward could break sorted order against
                    // its predecessor, so pull it into the unsorted tail.
                    if v_len == usize::from(self.sorted_len) {
                        self.sorted_len = self.sorted_len.saturating_sub(1);
                    }
                }
                if end > *le {
                    *le = end;
                }
                return;
            }
            v.push((start, end));
            if v.len().saturating_sub(usize::from(self.sorted_len))
                >= UNSORTED_TAIL_COMPACT_THRESHOLD
            {
                self.compact_overflow(pool);
            }
            return;
        }
        let n = usize::from(self.len);
        // Fast path: merge into or append after the last span.
        if n > 0 {
            let (ls, le) = self.spans[n - 1];
            if start >= ls && start <= le {
                if end > le {
                    self.spans[n - 1].1 = end;
                }
                return;
            }
            if start > le && n < MAX_INLINE_BUF_RANGES {
                self.spans[n] = (start, end);
                self.len = (n + 1) as u8;
                return;
            }
        } else {
            self.spans[0] = (start, end);
            self.len = 1;
            return;
        }
        // General sorted insert/merge into small fixed array; spill to pooled Vec if > 8 spans.
        let mut cur_s = start;
        let mut cur_e = end;
        let mut out = [(0u64, 0u64); MAX_INLINE_BUF_RANGES];
        let mut out_n = 0usize;
        let mut inserted = false;
        let mut spilled = false;
        for &(s, e) in &self.spans[..n] {
            if e < cur_s {
                if out_n >= MAX_INLINE_BUF_RANGES {
                    spilled = true;
                    break;
                }
                out[out_n] = (s, e);
                out_n += 1;
            } else if cur_e < s {
                if !inserted {
                    if out_n >= MAX_INLINE_BUF_RANGES {
                        spilled = true;
                        break;
                    }
                    out[out_n] = (cur_s, cur_e);
                    out_n += 1;
                    inserted = true;
                }
                if out_n >= MAX_INLINE_BUF_RANGES {
                    spilled = true;
                    break;
                }
                out[out_n] = (s, e);
                out_n += 1;
            } else {
                cur_s = cur_s.min(s);
                cur_e = cur_e.max(e);
            }
        }
        if !spilled && !inserted {
            if out_n >= MAX_INLINE_BUF_RANGES {
                spilled = true;
            } else {
                out[out_n] = (cur_s, cur_e);
                out_n += 1;
            }
        }
        if spilled {
            let mut v = pool.pop().unwrap_or_else(|| Vec::with_capacity(64));
            v.clear();
            v.extend_from_slice(&self.spans[..n]);
            v.push((start, end));
            self.sorted_len = n as u16;
            self.overflow = Some(v);
            self.len = 0;
            return;
        }
        self.spans = out;
        self.len = out_n as u8;
    }

    #[inline]
    fn overlaps(&self, start: u64, end: u64) -> bool {
        if start >= end {
            return false;
        }
        if self.whole {
            return true;
        }
        if let Some(ref v) = self.overflow {
            if start == 0 && end == u64::MAX {
                return !v.is_empty();
            }
            let sorted_n = usize::from(self.sorted_len).min(v.len());
            let sorted = &v[..sorted_n];
            let idx = sorted.partition_point(|&(_, e)| e <= start);
            if sorted.get(idx).is_some_and(|&(s, _)| s < end) {
                return true;
            }
            for &(s, e) in &v[sorted_n..] {
                if s < end && e > start {
                    return true;
                }
            }
            return false;
        }
        for &(s, e) in &self.spans[..usize::from(self.len)] {
            if e <= start {
                continue;
            }
            return s < end;
        }
        false
    }

    #[inline]
    fn overlaps_mut(
        &mut self,
        start: u64,
        end: u64,
        pool: &mut Vec<Vec<(u64, u64)>>,
    ) -> bool {
        if start >= end {
            return false;
        }
        if self.whole {
            return true;
        }
        if let Some(ref v) = self.overflow
            && v.len() > usize::from(self.sorted_len)
        {
            self.compact_overflow(pool);
        }
        self.overlaps(start, end)
    }
}

/// Per-batch tracker of `(vk::Buffer, start, end)` ranges read or written in a command buffer.
#[derive(Default)]
pub(super) struct BatchBufUsage {
    /// 8-entry L0 cache of recently marked `(buf_raw, start, end)` ranges (with
    /// `(buf_raw, 0, u64::MAX)` for `whole` buffers), updated in place per buffer so repeated
    /// per-draw VB/IB/SSBO bindings on hot buffers skip `FxHashMap` hashing and avoid evicting
    /// sibling buffers in the same draw.
    l0: [(u64, u64, u64); 8],
    l0_next: u8,
    by_buf: FxHashMap<u64, u32>,
    entries: Vec<BufRangeEntry>,
    vec_pool: Vec<Vec<(u64, u64)>>,
}

impl BatchBufUsage {
    #[inline]
    pub(super) fn clear(&mut self) {
        self.l0 = [(0, 0, 0); 8];
        self.l0_next = 0;
        if !self.entries.is_empty() {
            for mut entry in self.entries.drain(..) {
                if let Some(mut v) = entry.overflow.take() {
                    v.clear();
                    if self.vec_pool.len() < 32 {
                        self.vec_pool.push(v);
                    }
                }
            }
            self.by_buf.clear();
        }
    }

    #[inline]
    fn get_or_alloc_entry(&mut self, raw: u64) -> u32 {
        if let Some(&idx) = self.by_buf.get(&raw) {
            return idx;
        }
        let idx = self.entries.len() as u32;
        self.entries.push(BufRangeEntry::default());
        self.by_buf.insert(raw, idx);
        idx
    }

    #[inline]
    pub(super) fn mark_range(&mut self, buf: vk::Buffer, start: u64, end: u64) {
        let _ = self.mark_range_check_whole(buf, start, end);
    }

    /// Marks `[start, end)` on `buf` as touched in this batch and returns `true` if `buf` is now
    /// conservatively marked `whole` (all byte ranges covered for the remainder of the batch).
    #[inline]
    pub(super) fn mark_range_check_whole(&mut self, buf: vk::Buffer, start: u64, end: u64) -> bool {
        if start >= end {
            return false;
        }
        let raw = vk::Handle::as_raw(buf);
        let mut match_idx: Option<usize> = None;
        for (i, &(r, s, e)) in self.l0.iter().enumerate() {
            if r == raw {
                if start >= s && end <= e {
                    return s == 0 && e == u64::MAX;
                }
                match_idx = Some(i);
                break;
            }
        }
        let idx = self.get_or_alloc_entry(raw);
        let entry = &mut self.entries[idx as usize];
        entry.mark_range(start, end, &mut self.vec_pool);
        let is_whole = entry.whole;
        let slot_idx = match_idx.unwrap_or_else(|| {
            let i = usize::from(self.l0_next) & 7;
            self.l0_next = self.l0_next.wrapping_add(1);
            i
        });
        if is_whole {
            self.l0[slot_idx] = (raw, 0, u64::MAX);
            true
        } else {
            if let Some((_, cur_s, cur_e)) = self.l0.get_mut(slot_idx)
                && match_idx.is_some()
                && start <= *cur_e
                && end >= *cur_s
            {
                *cur_s = (*cur_s).min(start);
                *cur_e = (*cur_e).max(end);
            } else {
                self.l0[slot_idx] = (raw, start, end);
            }
            false
        }
    }

    /// Marks `[start, end)` on `buf` and returns `(is_whole, entry_idx)` so callers caching
    /// per-batch buffer handles can follow up via O(1) [`Self::mark_range_by_idx`].
    #[inline]
    pub(super) fn mark_range_check_whole_with_idx(
        &mut self,
        buf: vk::Buffer,
        start: u64,
        end: u64,
    ) -> (bool, u32) {
        let raw = vk::Handle::as_raw(buf);
        let idx = self.get_or_alloc_entry(raw);
        if start >= end {
            return (self.entries[idx as usize].whole, idx);
        }
        let entry = &mut self.entries[idx as usize];
        entry.mark_range(start, end, &mut self.vec_pool);
        (entry.whole, idx)
    }

    /// Direct O(1) range mark bypassing both `l0` scan and `FxHashMap` lookup via a batch-scoped
    /// `entry_idx` returned by [`Self::mark_range_check_whole_with_idx`].
    #[inline]
    pub(super) fn mark_range_by_idx(&mut self, idx: u32, start: u64, end: u64) -> Option<bool> {
        let entry = self.entries.get_mut(idx as usize)?;
        if start < end {
            entry.mark_range(start, end, &mut self.vec_pool);
        }
        Some(entry.whole)
    }

    #[inline]
    pub(super) fn overlaps(&self, buf: vk::Buffer, start: u64, end: u64) -> bool {
        if self.by_buf.is_empty() || start >= end {
            return false;
        }
        self.by_buf
            .get(&vk::Handle::as_raw(buf))
            .and_then(|&idx| self.entries.get(idx as usize))
            .is_some_and(|e| e.overlaps(start, end))
    }

    /// Overlap check that lazily sorts and compacts any unsorted append tail before binary search.
    #[inline]
    pub(super) fn overlaps_mut(&mut self, buf: vk::Buffer, start: u64, end: u64) -> bool {
        if self.by_buf.is_empty() || start >= end {
            return false;
        }
        let Some(&idx) = self.by_buf.get(&vk::Handle::as_raw(buf)) else {
            return false;
        };
        self.entries
            .get_mut(idx as usize)
            .is_some_and(|e| e.overlaps_mut(start, end, &mut self.vec_pool))
    }
}

const GEOM_BATCH_MEMO_SLOTS: usize = 512;
const GEOM_BATCH_MEMO_MASK: usize = GEOM_BATCH_MEMO_SLOTS - 1;

#[derive(Clone, Copy)]
struct GeomBatchMemoSlot {
    batch_gen: u64,
    content_id: u64,
    marked_start: u64,
    marked_end: u64,
    cap: u64,
    buf: vk::Buffer,
    read_gen: u64,
    usage_idx: u32,
}

impl GeomBatchMemoSlot {
    const EMPTY: Self = Self {
        batch_gen: 0,
        content_id: 0,
        marked_start: 0,
        marked_end: 0,
        cap: 0,
        buf: vk::Buffer::null(),
        read_gen: 0,
        usage_idx: u32::MAX,
    };
}

struct GeomBatchMemo {
    slots: Box<[GeomBatchMemoSlot]>,
    batch_gen: u64,
}

impl Default for GeomBatchMemo {
    fn default() -> Self {
        Self {
            slots: vec![GeomBatchMemoSlot::EMPTY; GEOM_BATCH_MEMO_SLOTS].into_boxed_slice(),
            batch_gen: 1,
        }
    }
}

impl GeomBatchMemo {
    #[inline]
    const fn slot_idx(content_id: u64) -> usize {
        ((content_id.wrapping_mul(0x9E37_79B9_7F4A_7C15)) >> 55) as usize & GEOM_BATCH_MEMO_MASK
    }

    #[inline]
    fn clear_batch(&mut self) {
        self.batch_gen = self.batch_gen.wrapping_add(1);
        if self.batch_gen == 0 {
            self.batch_gen = 1;
            self.slots.fill(GeomBatchMemoSlot::EMPTY);
        }
    }

    #[inline]
    fn invalidate(&mut self, content_id: u64) {
        let idx = Self::slot_idx(content_id);
        if let Some(slot) = self.slots.get_mut(idx)
            && slot.content_id == content_id
        {
            slot.content_id = 0;
        }
    }
}

#[derive(Default)]
pub(crate) struct ResidentSsboBuffers {
    /// Copies of the upload being recorded, kept only to reuse the allocation.
    copy_scratch: Vec<SsboPatchCopy>,
    /// Reusable split scratch for copies reorderable onto `pending_upload_cb`.
    reordered_copy_scratch: Vec<SsboPatchCopy>,
    /// Reusable split scratch for copies that must execute in-order on `pending_cb`.
    in_order_copy_scratch: Vec<SsboPatchCopy>,
    /// Buffer byte ranges already read or written by commands recorded in `pending_cb`.
    main_buf_usage: BatchBufUsage,
    /// Buffer byte ranges written (shader storage, transfer copy/fill, or in-order patch) by
    /// commands recorded in `pending_cb`. Subset of `main_buf_usage` used to allow read-only
    /// `list_slots` snapshots to hoist onto `pending_upload_cb` even when the source SSBO was
    /// bound read-only earlier in `pending_cb`.
    main_buf_writes: BatchBufUsage,
    /// Buffer byte ranges already written by reordered copies in `pending_upload_cb`.
    upload_buf_usage: BatchBufUsage,
    /// Content IDs whose GPU shader writes were recorded into the currently open `pending_cb`.
    pending_cb_dirty_ssbos: Vec<u64>,
    /// Reusable scratch buffer list for `record_ssbo_patch_copies` barriers.
    patched_bufs_scratch: Vec<vk::Buffer>,
    /// Reusable scratch region list for coalesced `vkCmdCopyBuffer` calls.
    copy_regions_scratch: Vec<vk::BufferCopy>,
    /// Flat `(stage, descriptor_binding, content_id, offset, len)` list for resident SSBOs whose
    /// backing bytes already live in `self.buffers` (avoids per-draw `FxHashMap` hashing/probing).
    pub(super) draw_resident_bindings: Vec<(u8, u32, u64, u64, usize)>,
    /// Previous draw's `draw_resident_bindings` kept for O(1) equality check in
    /// `finish_resident_bindings`, allowing `PipeSet0CacheEntry` to match `draw_ssbo_gen` without
    /// re-resolving SSBOs across consecutive draws inside the same batch.
    prev_draw_resident_bindings: Vec<(u8, u32, u64, u64, usize)>,
    /// Monotonic generation bumped whenever `draw_resident_bindings` changes, a backing `VkBuffer`
    /// is created/evicted, or a new command buffer batch begins (`main_buf_usage` cleared).
    draw_ssbo_gen: u64,
    /// Forces `finish_resident_bindings` to bump `draw_ssbo_gen` on the next draw after any
    /// batch reset or backing buffer mutation.
    draw_ssbo_dirty: bool,
    /// Flat `(stage, cbuf_slot, content_id, offset, len)` list for 3D UBOs backed directly by a
    /// live GPU-dirty resident SSBO `vk::Buffer` (zero GPU-to-CPU landing).
    draw_resident_ubos: Vec<(u8, u32, u64, u64, usize)>,
    pub(super) buffers: FxHashMap<u64, ResidentSsboBuffer>,
    /// 256-slot direct-mapped L1 cache `(content_id, vk::Buffer, size_bytes)` fronting
    /// `self.buffers` for both resident SSBOs and geometry buffers.
    geom_buf_cache: GeomBufDirectCache,
    /// 512-slot batch-local memo keyed by `content_id` skipping `geom_buf_cache` lookups and
    /// repeated `main_buf_usage.mark_range` calls on resident VB/IB bindings inside the same batch.
    geom_batch_memo: GeomBatchMemo,
    /// Reusable `HOST_CACHED` staging buffer for DMA readbacks of `DEVICE_LOCAL` dirty SSBOs.
    readback_staging: Option<VkBufferEntry>,
    /// Non-blocking eager readback copies already submitted on the GPU for history-predicted SSBOs.
    pub(super) eager_readbacks: FxHashMap<u64, PendingEagerSsboReadback>,
    /// The buffers with an `early_part`, and some that had one. There are few of them.
    asked_early: Vec<u64>,
    /// Completed `HOST_CACHED` staging buffers ready to be reused by future eager readbacks.
    pub(super) eager_staging_pool: Vec<VkBufferEntry>,
    /// `(content_id, overlay_patch_seq)` pairs whose `ResidentSsboUpdate::Patch` copies have been
    /// recorded into the batch and are ready to be acknowledged in `DirtySsboIndex`.
    applied_overlay_patches: Vec<(u64, u64)>,
    /// Highest global `overlay_patch_seq` whose `ResidentSsboUpdate::Patch` has been recorded into
    /// a command buffer (or dropped because the target buffer was already evicted).
    last_applied_overlay_patch_seq: u64,
    /// Highest Puller `write_seq` seen by [`Self::ask_early_copies`].
    pub(super) max_write_seq: u64,
    total_bytes: u64,
    seq: u64,
}

pub(super) struct ResidentSsboBuffer {
    pub(super) entry: VkBufferEntry,
    pub(super) shadow: Option<Vec<u8>>,
    /// Sorted, disjoint, non-adjacent dirty byte intervals `[start, end)` within `entry`.
    pub(super) dirty_spans: Vec<(usize, usize)>,
    pub(super) write_gen: u64,
    pub(super) puller_write_seq: u64,
    /// True while `pending_cb` holds an unsubmitted GPU write to this buffer.
    pub(super) dirty_in_pending_cb: bool,
    /// Main-queue timeline fence of the newest submitted GPU write to this buffer (`0` if none).
    pub(super) last_write_fence: u64,
    /// What of it is copied back as soon as the GPU wrote it, because it is read again and again.
    early_part: Vec<(u64, u64)>,
    last_used: u64,
}

impl ResidentSsboBuffer {
    /// The bytes on `part` that only the GPU has.
    fn dirty_on(&self, part: &[(u64, u64)]) -> Vec<(usize, usize)> {
        let place = |offset: u64| usize::try_from(offset).unwrap_or(usize::MAX);
        let part: Vec<_> = (part.iter())
            .map(|&(start, end)| (place(start), place(end)))
            .collect();
        spans::within(&self.dirty_spans, &part)
    }

    /// Those of them that were asked for early.
    pub(super) fn early_spans(&self) -> Vec<(usize, usize)> {
        if self.early_part.is_empty() || self.shadow.is_none() {
            return Vec::new();
        }
        self.dirty_on(&self.early_part)
    }

    /// The next early copy of it, unless none of its bytes were asked for.
    pub(super) fn plan_early_copy(&self) -> Option<EarlyCopyPlan> {
        let mut total_bytes = 0_u64;
        let place = |(start, end): (usize, usize)| {
            let offset = total_bytes.next_multiple_of(16);
            total_bytes = offset.saturating_add(end.saturating_sub(start) as u64);
            (start, end, offset)
        };
        let spans: Vec<_> = self.early_spans().into_iter().map(place).collect();
        (!spans.is_empty()).then(|| EarlyCopyPlan {
            part: self.early_part.clone(),
            spans,
            total_bytes,
            write_gen: self.write_gen,
            puller_write_seq: self.puller_write_seq,
        })
    }

    /// Zero-alloc check of whether any dirty span overlaps sorted `part`.
    #[inline]
    fn has_dirty_overlap(&self, part: &[(u64, u64)]) -> bool {
        if self.dirty_spans.is_empty() || part.is_empty() {
            return false;
        }
        let mut di = 0_usize;
        let mut pi = 0_usize;
        while let (Some(&(ds, de)), Some(&(ps, pe))) = (self.dirty_spans.get(di), part.get(pi)) {
            let ps = usize::try_from(ps).unwrap_or(usize::MAX);
            let pe = usize::try_from(pe).unwrap_or(usize::MAX);
            if de <= ps {
                di += 1;
            } else if pe <= ds {
                pi += 1;
            } else {
                return true;
            }
        }
        false
    }

    #[inline]
    fn wants_early_copy(&self) -> bool {
        self.shadow.is_some() && self.has_dirty_overlap(&self.early_part)
    }

    /// Adds to `out` what the GPU changed of the bytes from `start` on, which are `live` now.
    fn changes(
        &mut self,
        content_id: u64,
        start: usize,
        live: &[u8],
        out: &mut Vec<SsboReadback>,
    ) -> Res<()> {
        let end = start.saturating_add(live.len());
        let Some(ref mut shadow) = self.shadow else {
            return Err(E::RecorderStateViolation("missing_resident_ssbo_shadow"));
        };
        if shadow.len() < end {
            shadow.resize(end, 0);
        }
        let stale =
            (shadow.get_mut(start..end)).ok_or(E::RecorderStateViolation("ssbo_range_overflow"))?;
        let changed = diff_and_update_shadow(stale, live)
            .into_iter()
            .map(|(at, bytes)| (start.saturating_add(at), bytes));
        if let Some((_, known)) = out.iter_mut().find(|(id, _)| *id == content_id) {
            known.extend(changed);
        } else {
            out.push((content_id, changed.collect()));
        }
        Ok(())
    }

    /// The bytes on `part`, which has whole pages, came to memory.
    fn landed(&mut self, part: &[(u64, u64)]) {
        self.dirty_spans = spans::without(&self.dirty_spans, &self.dirty_on(part));
        self.early_part = spans::without(&self.early_part, part);
    }

    fn insert_dirty_span(&mut self, start: usize, end: usize) {
        if start >= end {
            return;
        }
        spans::merge(&mut self.dirty_spans, &[(start, end)]);
    }
}

impl ResidentSsboBuffers {
    pub(super) const fn bytes(&self) -> u64 {
        self.total_bytes
    }

    #[inline]
    pub(super) fn clear_batch_buf_usage(&mut self) {
        self.main_buf_usage.clear();
        self.main_buf_writes.clear();
        self.upload_buf_usage.clear();
        self.geom_batch_memo.clear_batch();
        self.draw_ssbo_dirty = true;
        self.draw_ssbo_gen = self.draw_ssbo_gen.wrapping_add(1).max(1);
    }

    #[inline]
    pub(super) fn note_main_buf_range(&mut self, buf: vk::Buffer, start: u64, end: u64) {
        self.main_buf_usage.mark_range(buf, start, end);
    }

    #[inline]
    pub(super) fn note_main_buf_write_range(&mut self, buf: vk::Buffer, start: u64, end: u64) {
        self.main_buf_usage.mark_range(buf, start, end);
        self.main_buf_writes.mark_range(buf, start, end);
    }

    #[inline]
    pub(super) fn main_buf_writes_overlaps(&self, buf: vk::Buffer, start: u64, end: u64) -> bool {
        self.main_buf_writes.overlaps(buf, start, end)
    }

    #[inline]
    pub(super) fn upload_buf_writes_overlaps(&self, buf: vk::Buffer, start: u64, end: u64) -> bool {
        self.upload_buf_usage.overlaps(buf, start, end)
    }

    #[inline]
    pub(crate) fn begin_resident_bindings(&mut self) {
        self.seq = self.seq.saturating_add(1);
        std::mem::swap(
            &mut self.prev_draw_resident_bindings,
            &mut self.draw_resident_bindings,
        );
        self.draw_resident_bindings.clear();
    }

    #[inline]
    pub(crate) fn finish_resident_bindings(&mut self) {
        if self.draw_ssbo_gen == 0
            || self.draw_ssbo_dirty
            || self.draw_resident_bindings != self.prev_draw_resident_bindings
        {
            self.draw_ssbo_gen = self.draw_ssbo_gen.wrapping_add(1).max(1);
            self.draw_ssbo_dirty = false;
        }
    }

    #[inline]
    pub(crate) fn clear_draw_resident_bindings(&mut self) {
        if !self.draw_resident_bindings.is_empty() {
            self.prev_draw_resident_bindings.clear();
            self.draw_resident_bindings.clear();
            self.draw_ssbo_dirty = true;
            self.draw_ssbo_gen = self.draw_ssbo_gen.wrapping_add(1).max(1);
        }
    }

    #[inline]
    #[must_use]
    pub(super) fn draw_ssbo_gen(&self) -> u64 {
        self.draw_ssbo_gen
    }

    #[inline]
    pub(crate) fn push_resident_binding(
        &mut self,
        stage: ShaderStage,
        binding: u32,
        content_id: u64,
        offset: u64,
        len: usize,
    ) {
        self.draw_resident_bindings
            .push((stage.as_u8(), binding, content_id, offset, len));
    }

    #[cfg(test)]
    pub(crate) fn note_resident_bindings(
        &mut self,
        bindings: impl IntoIterator<Item = (ShaderStage, u32, u64, u64, usize)>,
    ) {
        self.begin_resident_bindings();
        self.draw_resident_bindings.extend(
            bindings
                .into_iter()
                .map(|(st, b, id, offset, len)| (st.as_u8(), b, id, offset, len)),
        );
        self.finish_resident_bindings();
    }

    pub(crate) fn note_resident_ubos(
        &mut self,
        bindings: impl IntoIterator<Item = (ShaderStage, u32, u64, u64, usize)>,
    ) {
        self.seq = self.seq.saturating_add(1);
        self.draw_resident_ubos.clear();
        self.draw_resident_ubos.extend(
            bindings
                .into_iter()
                .map(|(st, slot, id, offset, len)| (st.as_u8(), slot, id, offset, len)),
        );
    }

    #[inline]
    pub(crate) fn clear_resident_ubos(&mut self) {
        if !self.draw_resident_ubos.is_empty() {
            self.draw_resident_ubos.clear();
        }
    }

    /// The buffers of guest memory that the draw to come reads as storage.
    pub(super) fn bound_ssbo_contents(&self) -> impl Iterator<Item = u64> + '_ {
        self.draw_resident_bindings
            .iter()
            .map(|&(_, _, content_id, ..)| content_id)
            .filter(|&id| id != NULL_SSBO_CONTENT_ID && id != SCRATCH_SSBO_CONTENT_ID)
    }

    /// The buffers of guest memory that the draw to come reads as resident constants (UBOs).
    pub(super) fn bound_ubo_contents(&self) -> impl Iterator<Item = u64> + '_ {
        self.draw_resident_ubos
            .iter()
            .map(|&(_, _, content_id, ..)| content_id)
            .filter(|&id| id != NULL_SSBO_CONTENT_ID && id != SCRATCH_SSBO_CONTENT_ID)
    }

    #[inline]
    pub(super) fn has_resident_ubos(&self) -> bool {
        !self.draw_resident_ubos.is_empty()
    }

    #[inline]
    pub(super) fn resident_ubo_binding(
        &self,
        stage: ShaderStage,
        slot: u32,
    ) -> Option<(u64, u64, usize)> {
        if self.draw_resident_ubos.is_empty() {
            return None;
        }
        let st = stage.as_u8();
        self.draw_resident_ubos
            .iter()
            .rev()
            .find(|&&(s, sl, ..)| s == st && sl == slot)
            .map(|&(_, _, id, offset, len)| (id, offset, len))
    }

    #[inline]
    pub(super) fn buffer_for_content_id(&self, content_id: u64) -> Option<(vk::Buffer, u64)> {
        if let Some(hit) = self.geom_buf_cache.get(content_id) {
            return Some(hit);
        }
        let buf = self.buffers.get(&content_id)?;
        Some((buf.entry.buffer, buf.entry.size_bytes))
    }

    #[inline]
    pub(super) fn mark_dirty_span_for_content_id(
        &mut self,
        content_id: u64,
        start: usize,
        end: usize,
    ) {
        if let Some(buf) = self.buffers.get_mut(&content_id) {
            buf.insert_dirty_span(start, end);
            buf.write_gen = buf.write_gen.wrapping_add(1);
            self.main_buf_usage
                .mark_range(buf.entry.buffer, start as u64, end as u64);
            self.main_buf_writes
                .mark_range(buf.entry.buffer, start as u64, end as u64);
        }
    }

    /// Stages the bytes of `updates` in `arena` and lists the copies that move them.
    ///
    /// Only [`Maxwell3dVkSession::upload_resident_ssbos`] calls it: the copies have to be recorded
    /// before anything can submit the batch that owns `arena`.
    #[expect(
        clippy::too_many_arguments,
        reason = "separate parts of the state that the caller has split already"
    )]
    fn apply_updates_into(
        &mut self,
        ctx: &VkHeadlessContext,
        arena: &mut UploadArena,
        host_flags: Mpf,
        updates: &[ResidentSsboUpdate],
        transient: &mut DrawTransient,
        copies: &mut Vec<SsboPatchCopy>,
        staged_overlay_acks: &mut Vec<(u64, u64)>,
    ) -> Res<()> {
        copies.clear();
        staged_overlay_acks.clear();
        let seq = self.seq;
        let captures = if ctx.transform_feedback_enabled() {
            BufUse::TRANSFORM_FEEDBACK_BUFFER_EXT
        } else {
            BufUse::empty()
        };
        let ssbo_usage = BufUse::STORAGE_BUFFER
            .bitor(captures)
            .bitor(BufUse::UNIFORM_BUFFER)
            .bitor(BufUse::TRANSFER_DST)
            .bitor(BufUse::TRANSFER_SRC)
            .bitor(BufUse::VERTEX_BUFFER)
            .bitor(BufUse::INDEX_BUFFER)
            .bitor(BufUse::STORAGE_TEXEL_BUFFER)
            .bitor(BufUse::UNIFORM_TEXEL_BUFFER)
            .bitor(BufUse::INDIRECT_BUFFER);
        for upd in updates {
            match upd {
                ResidentSsboUpdate::Evict { content_id } => {
                    self.draw_ssbo_dirty = true;
                    self.draw_ssbo_gen = self.draw_ssbo_gen.wrapping_add(1).max(1);
                    self.geom_buf_cache.invalidate(*content_id);
                    self.geom_batch_memo.invalidate(*content_id);
                    self.drop_early_copy(*content_id, transient);
                    if let Some(removed) = self.buffers.remove(content_id) {
                        self.total_bytes =
                            self.total_bytes.saturating_sub(removed.entry.size_bytes);
                        transient.owned_buffers.push(removed.entry);
                    }
                }
                ResidentSsboUpdate::Upload {
                    content_id,
                    bytes,
                    host_cached,
                } => {
                    self.draw_ssbo_dirty = true;
                    self.draw_ssbo_gen = self.draw_ssbo_gen.wrapping_add(1).max(1);
                    self.geom_buf_cache.invalidate(*content_id);
                    self.geom_batch_memo.invalidate(*content_id);
                    self.drop_early_copy(*content_id, transient);
                    if let Some(prev) = self.buffers.remove(content_id) {
                        self.total_bytes = self.total_bytes.saturating_sub(prev.entry.size_bytes);
                        transient.owned_buffers.push(prev.entry);
                    }
                    let len = u64::try_from(bytes.len())
                        .map_err(|_| E::RecorderStateViolation("ssbo_range_overflow"))?
                        .max(4);
                    // Keep all resident SSBOs in `DEVICE_LOCAL` VRAM (falling back to host-visible
                    // only on software/UMA devices) so compute/3D shaders run at full VRAM bandwidth
                    // instead of across PCIe. Initial bytes transfer via `vkCmdCopyBuffer`.
                    let entry =
                        VkBufferEntry::create(ctx, len, ssbo_usage, Mpf::DEVICE_LOCAL, true)?;
                    if !bytes.is_empty() {
                        let dst_buf = entry.buffer;
                        let (src_buf, src_off) = match alloc_transient_buffer(
                            ctx,
                            arena,
                            bytes,
                            4,
                            BufUse::TRANSFER_SRC,
                            host_flags,
                            transient,
                        ) {
                            Ok(v) => v,
                            Err(e) => {
                                entry.destroy(ctx);
                                return Err(e);
                            }
                        };
                        copies.push(SsboPatchCopy {
                            src_buf,
                            src_off,
                            dst_buf,
                            dst_off: 0,
                            size: bytes.len() as u64,
                        });
                    }
                    let uploaded_buf = entry.buffer;
                    self.total_bytes = self.total_bytes.saturating_add(len);
                    self.geom_buf_cache.put(*content_id, uploaded_buf, len);
                    self.buffers.insert(
                        *content_id,
                        ResidentSsboBuffer {
                            entry,
                            shadow: host_cached.then(|| bytes.as_ref().clone()),
                            dirty_spans: Vec::new(),
                            write_gen: 1,
                            puller_write_seq: 0,
                            dirty_in_pending_cb: false,
                            last_write_fence: 0,
                            early_part: Vec::new(),
                            last_used: seq,
                        },
                    );
                }
                ResidentSsboUpdate::Patch {
                    content_id,
                    patches,
                    overlay_patch_seq,
                } => {
                    let Some(buf) = self.buffers.get_mut(content_id) else {
                        if let Some(patch_seq) = *overlay_patch_seq {
                            staged_overlay_acks.push((*content_id, patch_seq));
                        }
                        continue;
                    };
                    buf.last_used = seq;
                    buf.write_gen = buf.write_gen.wrapping_add(1);
                    let dst_buf = buf.entry.buffer;
                    let dst_size = buf.entry.size_bytes;
                    for (dst_off, patch_bytes) in patches {
                        let size = u64::try_from(patch_bytes.len()).unwrap_or(0);
                        if size == 0 || dst_off.saturating_add(size) > dst_size {
                            continue;
                        }
                        if let Some(ref mut shadow) = buf.shadow
                            && let Ok(off_u) = usize::try_from(*dst_off)
                            && let Some(dst_slice) =
                                shadow.get_mut(off_u..off_u.saturating_add(patch_bytes.len()))
                        {
                            dst_slice.copy_from_slice(patch_bytes);
                        }
                        let (src_buf, src_off) = alloc_transient_buffer(
                            ctx,
                            arena,
                            patch_bytes,
                            4,
                            BufUse::TRANSFER_SRC,
                            host_flags,
                            transient,
                        )?;
                        copies.push(SsboPatchCopy {
                            src_buf,
                            src_off,
                            dst_buf,
                            dst_off: *dst_off,
                            size,
                        });
                    }
                    if let Some(patch_seq) = *overlay_patch_seq {
                        staged_overlay_acks.push((*content_id, patch_seq));
                    }
                }
                ResidentSsboUpdate::PatchPacked {
                    content_id,
                    spans,
                    data,
                } => {
                    let Some(buf) = self.buffers.get_mut(content_id) else {
                        continue;
                    };
                    if spans.is_empty() || data.is_empty() {
                        continue;
                    }
                    buf.last_used = seq;
                    buf.write_gen = buf.write_gen.wrapping_add(1);
                    let dst_buf = buf.entry.buffer;
                    let dst_size = buf.entry.size_bytes;
                    let (src_buf, src_base_off) = alloc_transient_buffer(
                        ctx,
                        arena,
                        data,
                        4,
                        BufUse::TRANSFER_SRC,
                        host_flags,
                        transient,
                    )?;
                    for &(dst_off, data_off, data_len) in spans {
                        let size = u64::from(data_len);
                        if size == 0 || dst_off.saturating_add(size) > dst_size {
                            continue;
                        }
                        let d_start = data_off as usize;
                        let d_end = d_start.saturating_add(data_len as usize);
                        let Some(patch_bytes) = data.get(d_start..d_end) else {
                            continue;
                        };
                        if let Some(ref mut shadow) = buf.shadow
                            && let Ok(off_u) = usize::try_from(dst_off)
                            && let Some(dst_slice) =
                                shadow.get_mut(off_u..off_u.saturating_add(patch_bytes.len()))
                        {
                            dst_slice.copy_from_slice(patch_bytes);
                        }
                        let src_off = src_base_off.saturating_add(u64::from(data_off));
                        if let Some(prev) = copies.last_mut()
                            && prev.dst_buf == dst_buf
                            && prev.src_buf == src_buf
                            && prev.dst_off.saturating_add(prev.size) == dst_off
                            && prev.src_off.saturating_add(prev.size) == src_off
                        {
                            prev.size = prev.size.saturating_add(size);
                        } else {
                            copies.push(SsboPatchCopy {
                                src_buf,
                                src_off,
                                dst_buf,
                                dst_off,
                                size,
                            });
                        }
                    }
                }
            }
        }
        Ok(())
    }

    /// For a buffer that goes away: the next one of that name counts its writes from the start, and
    /// the copy would pass for one of it.
    fn drop_early_copy(&mut self, content_id: u64, transient: &mut DrawTransient) {
        if let Some(early) = self.eager_readbacks.remove(&content_id) {
            transient.owned_buffers.push(early.staging);
        }
    }

    /// Resolves a draw SSBO binding in one lookup (checking `hint_idx` first for O(1) in-order
    /// hits, then scanning the small flat binding list, and resolving `vk::Buffer` via the L1
    /// direct-mapped buffer cache before falling back to `self.buffers`).
    pub(super) fn resolve_resident_binding(
        &mut self,
        ctx: &VkHeadlessContext,
        stage: ShaderStage,
        binding: u32,
        hint_idx: usize,
        host_flags: Mpf,
    ) -> Res<Option<ResolvedResidentSsbo>> {
        if self.draw_resident_bindings.is_empty() {
            return Ok(None);
        }
        let st = stage.as_u8();
        let found = if let Some(&(s, b, id, off, len)) = self.draw_resident_bindings.get(hint_idx)
            && s == st
            && b == binding
        {
            Some((id, off, len))
        } else {
            self.draw_resident_bindings
                .iter()
                .rev()
                .find(|&&(s, b, ..)| s == st && b == binding)
                .map(|&(_, _, id, off, len)| (id, off, len))
        };
        let Some((content_id, offset_u64, len_usize)) = found else {
            return Ok(None);
        };
        if content_id == SCRATCH_SSBO_CONTENT_ID {
            let zeros = NULL_SSBO_BYTES
                .get(..len_usize)
                .filter(|z| !z.is_empty())
                .ok_or(E::RecorderStateViolation("ssbo_range_overflow"))?;
            return Ok(Some(ResolvedResidentSsbo::Scratch(zeros)));
        }
        let len_u64 = u64::try_from(len_usize)
            .map_err(|_| E::RecorderStateViolation("ssbo_range_overflow"))?;
        if len_u64 == 0 || len_u64 > MAX_SSBO_BIND_RANGE {
            return Err(E::RecorderStateViolation("ssbo_range_overflow"));
        }
        let end_u64 = offset_u64
            .checked_add(len_u64)
            .ok_or(E::RecorderStateViolation("ssbo_range_overflow"))?;
        if let Some((buf, cap)) = self.geom_buf_cache.get(content_id)
            && cap >= end_u64
        {
            self.main_buf_usage.mark_range(buf, offset_u64, end_u64);
            return Ok(Some(ResolvedResidentSsbo::Buffer(buf, offset_u64, len_u64)));
        }
        let seq = self.seq;
        if let Some(buf) = self.buffers.get_mut(&content_id)
            && buf.entry.size_bytes >= end_u64
        {
            buf.last_used = seq;
            let vk_buf = buf.entry.buffer;
            let cap = buf.entry.size_bytes;
            self.geom_buf_cache.put(content_id, vk_buf, cap);
            self.main_buf_usage.mark_range(vk_buf, offset_u64, end_u64);
            return Ok(Some(ResolvedResidentSsbo::Buffer(
                vk_buf, offset_u64, len_u64,
            )));
        }
        if content_id == NULL_SSBO_CONTENT_ID && offset_u64 == 0 {
            let alloc_len = len_u64.max(4096);
            let ssbo_usage = BufUse::STORAGE_BUFFER
                .bitor(BufUse::TRANSFER_DST)
                .bitor(BufUse::VERTEX_BUFFER)
                .bitor(BufUse::INDEX_BUFFER)
                .bitor(BufUse::INDIRECT_BUFFER);
            let entry = VkBufferEntry::create(ctx, alloc_len, ssbo_usage, host_flags, false)?;
            let zeros = vec![0u8; usize::try_from(alloc_len).unwrap_or(4096)];
            if let Err(e) = entry.write_host(ctx, &zeros) {
                entry.destroy(ctx);
                return Err(e);
            }
            let buffer = entry.buffer;
            self.total_bytes = self.total_bytes.saturating_add(alloc_len);
            self.geom_buf_cache.put(content_id, buffer, alloc_len);
            self.buffers.insert(
                content_id,
                ResidentSsboBuffer {
                    entry,
                    shadow: None,
                    dirty_spans: Vec::new(),
                    write_gen: 0,
                    puller_write_seq: 0,
                    dirty_in_pending_cb: false,
                    last_write_fence: 0,
                    early_part: Vec::new(),
                    last_used: seq,
                },
            );
            self.main_buf_usage.mark_range(buffer, 0, len_u64);
            return Ok(Some(ResolvedResidentSsbo::Buffer(buffer, 0, len_u64)));
        }
        Ok(None)
    }

    pub(super) fn resident_geom_buffer_tracked(
        &mut self,
        content_id: u64,
        offset: u64,
        size_bytes: u64,
        track_read_gen: u64,
    ) -> Option<(vk::Buffer, u64, u64, bool)> {
        self.resident_geom_buffer_for_bind_tracked(
            content_id,
            offset,
            size_bytes,
            u32::try_from(size_bytes).unwrap_or(u32::MAX),
            track_read_gen,
        )
    }

    /// Resolves a resident geometry buffer while tracking exact coherence only for
    /// `[offset, offset + size_bytes)` and returning a stable Vulkan bind size clamped to
    /// `bind_limit` (`u32::MAX` = unbounded / full buffer) and buffer capacity, so
    /// `vkCmdBindVertexBuffers2` state caching hits across draws with varying `vertex_end` on the
    /// same stream.
    ///
    /// When `track_read_gen != 0`, returns `needs_read_record = false` if `content_id` was already
    /// recorded in `PendingReads` at `track_read_gen`, skipping per-draw read-set hashing.
    pub(super) fn resident_geom_buffer_for_bind_tracked(
        &mut self,
        content_id: u64,
        offset: u64,
        size_bytes: u64,
        bind_limit: u32,
        track_read_gen: u64,
    ) -> Option<(vk::Buffer, u64, u64, bool)> {
        if content_id == 0 {
            return None;
        }
        let bind_limit_u64 = if bind_limit == u32::MAX {
            u64::MAX
        } else {
            u64::from(bind_limit)
        };
        let end = offset.checked_add(size_bytes)?;
        let slot_idx = GeomBatchMemo::slot_idx(content_id);
        let cur_gen = self.geom_batch_memo.batch_gen;
        if let Some(slot) = self.geom_batch_memo.slots.get_mut(slot_idx)
            && slot.batch_gen == cur_gen
            && slot.content_id == content_id
        {
            if end > slot.cap {
                return None;
            }
            let needs_record = if track_read_gen != 0 {
                let fresh = slot.read_gen != track_read_gen;
                if fresh {
                    slot.read_gen = track_read_gen;
                }
                fresh
            } else {
                true
            };
            let bind_sz = slot
                .cap
                .saturating_sub(offset)
                .min(bind_limit_u64)
                .max(size_bytes);
            if offset >= slot.marked_start && end <= slot.marked_end {
                return Some((slot.buf, offset, bind_sz, needs_record));
            }
            let buf = slot.buf;
            let whole = if let Some(w) =
                self.main_buf_usage
                    .mark_range_by_idx(slot.usage_idx, offset, end)
            {
                w
            } else {
                let (w, new_idx) = self
                    .main_buf_usage
                    .mark_range_check_whole_with_idx(buf, offset, end);
                slot.usage_idx = new_idx;
                w
            };
            if whole {
                slot.marked_start = 0;
                slot.marked_end = u64::MAX;
            } else if offset <= slot.marked_end && end >= slot.marked_start {
                slot.marked_start = slot.marked_start.min(offset);
                slot.marked_end = slot.marked_end.max(end);
            } else {
                slot.marked_start = offset;
                slot.marked_end = end;
            }
            return Some((buf, offset, bind_sz, needs_record));
        }
        let (vk_buf, cap) = if let Some((buf, cap)) = self.geom_buf_cache.get(content_id) {
            if cap < end {
                return None;
            }
            (buf, cap)
        } else {
            let seq = self.seq;
            let buf = self.buffers.get_mut(&content_id)?;
            if buf.entry.size_bytes < end {
                return None;
            }
            buf.last_used = seq;
            let vk_buf = buf.entry.buffer;
            let cap = buf.entry.size_bytes;
            self.geom_buf_cache.put(content_id, vk_buf, cap);
            (vk_buf, cap)
        };
        let (whole, usage_idx) = self
            .main_buf_usage
            .mark_range_check_whole_with_idx(vk_buf, offset, end);
        let (marked_start, marked_end) = if whole { (0, u64::MAX) } else { (offset, end) };
        if let Some(slot) = self.geom_batch_memo.slots.get_mut(slot_idx) {
            *slot = GeomBatchMemoSlot {
                batch_gen: cur_gen,
                content_id,
                marked_start,
                marked_end,
                cap,
                buf: vk_buf,
                read_gen: track_read_gen,
                usage_idx,
            };
        }
        let bind_sz = cap
            .saturating_sub(offset)
            .min(bind_limit_u64)
            .max(size_bytes);
        Some((vk_buf, offset, bind_sz, true))
    }

    pub(super) fn buffer_range_by_content_id(
        &mut self,
        ctx: &VkHeadlessContext,
        content_id: u64,
        start_u64: u64,
        end_u64: u64,
        host_flags: Mpf,
    ) -> Res<Option<vk::Buffer>> {
        if let Some((buf, cap)) = self.geom_buf_cache.get(content_id)
            && cap >= end_u64
        {
            self.main_buf_usage.mark_range(buf, start_u64, end_u64);
            return Ok(Some(buf));
        }
        let seq = self.seq;
        if let Some(buf) = self.buffers.get_mut(&content_id)
            && buf.entry.size_bytes >= end_u64
        {
            buf.last_used = seq;
            let vk_buf = buf.entry.buffer;
            let cap = buf.entry.size_bytes;
            self.geom_buf_cache.put(content_id, vk_buf, cap);
            self.main_buf_usage.mark_range(vk_buf, start_u64, end_u64);
            return Ok(Some(vk_buf));
        }
        if content_id == NULL_SSBO_CONTENT_ID {
            let alloc_len = end_u64.max(4096);
            let ssbo_usage = BufUse::STORAGE_BUFFER
                .bitor(BufUse::TRANSFER_DST)
                .bitor(BufUse::VERTEX_BUFFER)
                .bitor(BufUse::INDEX_BUFFER)
                .bitor(BufUse::INDIRECT_BUFFER);
            let entry = VkBufferEntry::create(ctx, alloc_len, ssbo_usage, host_flags, false)?;
            let zeros = vec![0u8; usize::try_from(alloc_len).unwrap_or(4096)];
            if let Err(e) = entry.write_host(ctx, &zeros) {
                entry.destroy(ctx);
                return Err(e);
            }
            let buffer = entry.buffer;
            self.total_bytes = self.total_bytes.saturating_add(alloc_len);
            self.geom_buf_cache.put(content_id, buffer, alloc_len);
            self.buffers.insert(
                content_id,
                ResidentSsboBuffer {
                    entry,
                    shadow: None,
                    dirty_spans: Vec::new(),
                    write_gen: 0,
                    puller_write_seq: 0,
                    dirty_in_pending_cb: false,
                    last_write_fence: 0,
                    early_part: Vec::new(),
                    last_used: seq,
                },
            );
            self.main_buf_usage.mark_range(buffer, start_u64, end_u64);
            return Ok(Some(buffer));
        }
        Ok(None)
    }

    pub(super) fn mark_dirty_range(
        &mut self,
        content_id: u64,
        dirty_start: u64,
        dirty_len: usize,
    ) -> Res<()> {
        let Some(buf) = self.buffers.get_mut(&content_id) else {
            return Err(E::RecorderStateViolation("missing_resident_writable_ssbo"));
        };
        let start = usize::try_from(dirty_start)
            .map_err(|_| E::RecorderStateViolation("ssbo_range_overflow"))?;
        let max_size = usize::try_from(buf.entry.size_bytes).unwrap_or(usize::MAX);
        let end = start
            .checked_add(dirty_len)
            .ok_or(E::RecorderStateViolation("ssbo_range_overflow"))?
            .min(max_size);
        if start < end {
            buf.insert_dirty_span(start, end);
            buf.write_gen = buf.write_gen.wrapping_add(1);
            if !buf.dirty_in_pending_cb {
                buf.dirty_in_pending_cb = true;
                self.pending_cb_dirty_ssbos.push(content_id);
            }
            self.main_buf_usage
                .mark_range(buf.entry.buffer, start as u64, end as u64);
            self.main_buf_writes
                .mark_range(buf.entry.buffer, start as u64, end as u64);
        }
        Ok(())
    }

    /// Stamps `submitted_fence` onto every SSBO written in the just-submitted main-queue batch so
    /// subsequent readbacks know the latest write is already submitted on the main queue.
    pub(super) fn on_batch_submitted(&mut self, submitted_fence: u64) {
        for cid in self.pending_cb_dirty_ssbos.drain(..) {
            if let Some(buf) = self.buffers.get_mut(&cid) {
                buf.dirty_in_pending_cb = false;
                buf.last_write_fence = buf.last_write_fence.max(submitted_fence);
            }
        }
    }

    /// Returns `true` when `pending_cb` or `pending_upload_cb` already has an unsubmitted write
    /// overlapping `vk_buf`.
    #[inline]
    pub(super) fn has_pending_write_to(&self, vk_buf: vk::Buffer) -> bool {
        self.main_buf_writes.overlaps(vk_buf, 0, u64::MAX)
            || self.upload_buf_usage.overlaps(vk_buf, 0, u64::MAX)
    }

    /// Copies these parts back with the batch that writes them.
    pub(super) fn ask_early_copies(&mut self, copies: &[EarlyCopy]) {
        for copy in copies {
            let EarlyCopy { part, write_seq } = copy;
            self.max_write_seq = self.max_write_seq.max(*write_seq);
            let Some(buf) = self.buffers.get_mut(&part.content_id) else {
                continue;
            };
            let is_first = buf.early_part.is_empty() && copy.has_bytes();
            spans::merge(&mut buf.early_part, &part.spans);
            buf.puller_write_seq = buf.puller_write_seq.max(*write_seq);
            if is_first {
                let buffers = &self.buffers;
                self.asked_early.retain(|id| {
                    let buf = buffers.get(id).filter(|buf| !buf.early_part.is_empty());
                    *id != part.content_id && buf.is_some()
                });
                self.asked_early.push(part.content_id);
            }
        }
    }

    /// The buffers with bytes to copy early that no copy has as they are now.
    pub(super) fn without_early_copy(&self) -> impl Iterator<Item = (u64, &ResidentSsboBuffer)> {
        let asked = self.asked_early.iter();
        let asked = asked.filter_map(|&id| Some((id, self.buffers.get(&id)?)));
        asked.filter(|(id, buf)| {
            let there = self.eager_readbacks.get(id);
            there.is_none_or(|early| !early.is_enough(buf)) && buf.wants_early_copy()
        })
    }

    /// The copies that bring `parts` back, or all that the GPU wrote.
    fn collect_dirty_copy_jobs(&self, parts: Option<&[SsboPart]>) -> (Vec<DirtyCopyJob>, u64) {
        let mut jobs = Vec::new();
        let mut cur_off = 0u64;
        for (&content_id, buf) in &self.buffers {
            if buf.dirty_spans.is_empty() {
                continue;
            }
            let part = parts.map(|parts| parts.iter().find(|part| part.content_id == content_id));
            let spans = match part {
                Some(Some(part)) => buf.dirty_on(&part.spans),
                Some(None) => continue,
                None => buf.dirty_spans.clone(),
            };
            for (start, end) in spans {
                let len_u64 = end.saturating_sub(start) as u64;
                let stg_off = (cur_off.saturating_add(15)) & !15;
                cur_off = stg_off.saturating_add(len_u64);
                jobs.push((content_id, buf.entry.buffer, start, end, stg_off));
            }
        }
        (jobs, cur_off)
    }

    fn diff_dirty_from_staging(
        &mut self,
        jobs: &[DirtyCopyJob],
        total_staging_bytes: u64,
    ) -> Res<Vec<SsboReadback>> {
        let total_usize = usize::try_from(total_staging_bytes)
            .map_err(|_| E::RecorderStateViolation("ssbo_range_overflow"))?;
        let Some(ref staging) = self.readback_staging else {
            return Err(E::RecorderStateViolation("missing_ssbo_readback_staging"));
        };
        let live_all = staging.mapped_slice(total_usize)?;
        let mut out: Vec<SsboReadback> = Vec::with_capacity(jobs.len());
        for &(content_id, _, start, end, offset) in jobs {
            let Some(buf) = self.buffers.get_mut(&content_id) else {
                continue;
            };
            let from = usize::try_from(offset).unwrap_or(usize::MAX);
            let live = live_all
                .get(from..from.saturating_add(end.saturating_sub(start)))
                .ok_or(E::RecorderStateViolation("ssbo_range_overflow"))?;
            buf.changes(content_id, start, live, &mut out)?;
        }
        Ok(out)
    }

    /// Somebody writes these parts to memory now, or all that the GPU wrote.
    fn landed(&mut self, parts: Option<&[SsboPart]>) {
        if let Some(parts) = parts {
            for part in parts {
                if let Some(buf) = self.buffers.get_mut(&part.content_id) {
                    buf.landed(&part.spans);
                }
            }
        } else {
            for buf in self.buffers.values_mut() {
                buf.dirty_spans.clear();
                buf.early_part.clear();
            }
        }
    }

    /// The `(main_fence, side_fence)` pair after which early copies have all the bytes of `jobs`,
    /// if they do. Either component is `0` when no job uses that queue.
    fn early_copies_of(&self, jobs: &[DirtyCopyJob]) -> Option<(u64, u64)> {
        jobs.iter()
            .try_fold((0_u64, 0_u64), |(mf, sf), &(content_id, _, start, end, _)| {
                let early = self.eager_readbacks.get(&content_id)?;
                let buf = self.buffers.get(&content_id)?;
                (buf.shadow.is_some() && early.is_current(buf)).then_some(())?;
                early.place_of(start, end)?;
                if early.on_side_queue {
                    Some((mf, sf.max(early.fence)))
                } else {
                    Some((mf.max(early.fence), sf))
                }
            })
    }

    /// Like [`Self::diff_dirty_from_staging`], with the bytes of early copies. A copy stays until
    /// all of it came to memory.
    fn diff_dirty_from_early_copies(&mut self, jobs: &[DirtyCopyJob]) -> Res<Vec<SsboReadback>> {
        let overflow = || E::RecorderStateViolation("ssbo_range_overflow");
        let mut out: Vec<SsboReadback> = Vec::with_capacity(jobs.len());
        for &(content_id, _, start, end, _) in jobs {
            let early = self.eager_readbacks.get(&content_id);
            let (Some(early), Some(buf)) = (early, self.buffers.get_mut(&content_id)) else {
                continue;
            };
            let total = usize::try_from(early.plan.total_bytes).map_err(|_| overflow())?;
            let live_all = early.staging.mapped_slice(total)?;
            let live = early.place_of(start, end).and_then(|at| live_all.get(at));
            buf.changes(content_id, start, live.ok_or_else(overflow)?, &mut out)?;
        }
        Ok(out)
    }

    pub(super) fn destroy(&mut self, ctx: &VkHeadlessContext) {
        if let Some(stg) = self.readback_staging.take() {
            stg.destroy(ctx);
        }
        for (_, eager) in self.eager_readbacks.drain() {
            eager.staging.destroy(ctx);
        }
        for stg in self.eager_staging_pool.drain(..) {
            stg.destroy(ctx);
        }
        for (_, buf) in self.buffers.drain() {
            buf.entry.destroy(ctx);
        }
        self.asked_early.clear();
        self.pending_cb_dirty_ssbos.clear();
        self.geom_buf_cache.clear();
        self.geom_batch_memo.clear_batch();
        self.draw_resident_bindings.clear();
        self.prev_draw_resident_bindings.clear();
        self.draw_ssbo_dirty = true;
        self.draw_ssbo_gen = self.draw_ssbo_gen.wrapping_add(1).max(1);
        self.total_bytes = 0;
    }
}

impl Maxwell3dVkSession {
    /// Returns `true` when at least one submitted eager SSBO readback copy is still awaiting
    /// completion or early host landing.
    #[must_use]
    pub(crate) fn has_pending_eager_readbacks(&self) -> bool {
        let mut copies = self.resident_ssbos.eager_readbacks.values();
        copies.any(|early| !early.refused)
    }

    /// Returns the lowest main-queue timeline fence among active eager SSBO readbacks, if any.
    #[must_use]
    pub(crate) fn min_pending_eager_readback_fence(&self) -> Option<u64> {
        self.resident_ssbos
            .eager_readbacks
            .values()
            .filter(|early| !early.refused && !early.on_side_queue)
            .map(|early| early.fence)
            .min()
    }

    /// Returns the lowest side-queue timeline fence among active eager SSBO readbacks, if any.
    #[must_use]
    pub(crate) fn min_pending_side_eager_readback_fence(&self) -> Option<u64> {
        self.resident_ssbos
            .eager_readbacks
            .values()
            .filter(|early| !early.refused && early.on_side_queue)
            .map(|early| early.fence)
            .min()
    }

    /// Completed eager SSBO readback prepared for batched landing into `HostMemory`.
    pub(crate) fn collect_completed_eager_ssbo_readbacks(
        &mut self,
    ) -> Res<Vec<PreparedEarlySsboCopy>> {
        if !self.has_pending_eager_readbacks() {
            return Ok(Vec::new());
        }
        let completed = self.query_completed_timeline().unwrap_or(0);
        self.collect_completed_eager_ssbo_readbacks_at(completed)
    }

    /// Completed eager SSBO readbacks at an already-queried `completed` main timeline counter
    /// (also querying the side-queue timeline counter when any side-queue copy is pending).
    pub(crate) fn collect_completed_eager_ssbo_readbacks_at(
        &mut self,
        completed: u64,
    ) -> Res<Vec<PreparedEarlySsboCopy>> {
        let has_side = self
            .resident_ssbos
            .eager_readbacks
            .values()
            .any(|eager| eager.on_side_queue && !eager.refused);
        let side_completed = if has_side {
            self.query_completed_side_timeline().unwrap_or(0)
        } else {
            0
        };
        if !self.resident_ssbos.eager_readbacks.values().any(|eager| {
            !eager.refused
                && if eager.on_side_queue {
                    eager.fence <= side_completed
                } else {
                    eager.fence <= completed
                }
        }) {
            return Ok(Vec::new());
        }
        let ready_cids: Vec<u64> = self
            .resident_ssbos
            .eager_readbacks
            .iter()
            .filter(|(_, eager)| {
                !eager.refused
                    && if eager.on_side_queue {
                        eager.fence <= side_completed
                    } else {
                        eager.fence <= completed
                    }
            })
            .map(|(&cid, _)| cid)
            .collect();
        if ready_cids.is_empty() {
            return Ok(Vec::new());
        }
        let mut prepared = Vec::with_capacity(ready_cids.len());
        for cid in ready_cids {
            let Some(mut eager) = self.resident_ssbos.eager_readbacks.remove(&cid) else {
                continue;
            };
            let is_fresh = self.resident_ssbos.buffers.get(&cid).is_some_and(|buf| {
                eager.is_current(buf)
                    && buf.shadow.is_some()
                    && buf.has_dirty_overlap(&eager.plan.part)
            });
            if !is_fresh {
                eager.refused = true;
                let _ = self.resident_ssbos.eager_readbacks.insert(cid, eager);
                continue;
            }
            if eager.plan.puller_write_seq > 0
                && let Ok(total_usize) = usize::try_from(eager.plan.total_bytes)
                && let Ok(live_all) = eager.staging.mapped_slice(total_usize)
                && let Some(buf) = self.resident_ssbos.buffers.get_mut(&cid)
                && let due = buf.dirty_on(&eager.plan.part)
                && let Some(ref mut shadow) = buf.shadow
            {
                if let Some(&(_, max_end)) = due.last()
                    && shadow.len() < max_end
                {
                    shadow.resize(max_end, 0);
                }
                let mut changes = FlatByteDiffs::default();
                let mut spans_ok = true;
                for &(start, end) in &due {
                    let live = eager.place_of(start, end).and_then(|at| live_all.get(at));
                    let (Some(live), Some(shadow_slice)) = (live, shadow.get(start..end)) else {
                        spans_ok = false;
                        break;
                    };
                    diff_against_shadow_flat_into(shadow_slice, live, start, &mut changes);
                }
                if spans_ok {
                    let place = |&(start, end): &(usize, usize)| (start as u64, end as u64);
                    let part = eager.plan.part.clone();
                    let copied = due.iter().map(place).collect();
                    let write_seq = eager.plan.puller_write_seq;
                    let applied_overlay_patch_seq = eager.applied_overlay_patch_seq;
                    prepared.push(PreparedEarlySsboCopy {
                        content_id: cid,
                        write_seq,
                        applied_overlay_patch_seq,
                        part,
                        copied,
                        changes,
                        eager,
                    });
                    continue;
                }
            }
            eager.refused = true;
            let _ = self.resident_ssbos.eager_readbacks.insert(cid, eager);
        }
        Ok(prepared)
    }

    /// Applies the landing results for every item returned by [`Self::collect_completed_eager_ssbo_readbacks`].
    pub(crate) fn finalize_completed_eager_ssbo_readbacks(
        &mut self,
        items: Vec<(PreparedEarlySsboCopy, bool)>,
    ) {
        for (item, landed) in items {
            let PreparedEarlySsboCopy {
                content_id: cid,
                part,
                changes,
                mut eager,
                ..
            } = item;
            if landed
                && let Some(buf) = self.resident_ssbos.buffers.get_mut(&cid)
                && let Some(ref mut shadow) = buf.shadow
            {
                for &(abs_off, data_off, len) in &changes.runs {
                    if let (Some(src), Some(dst)) = (
                        changes.data.get(data_off..data_off.saturating_add(len)),
                        shadow.get_mut(abs_off..abs_off.saturating_add(len)),
                    ) {
                        dst.copy_from_slice(src);
                    }
                }
                buf.landed(&part);
                if self.resident_ssbos.eager_staging_pool.len() < MAX_EAGER_STAGING_POOL {
                    self.resident_ssbos.eager_staging_pool.push(eager.staging);
                } else if let Some(ctx) = self.context.as_ref() {
                    eager.staging.destroy(ctx);
                }
            } else {
                eager.refused = true;
                let _ = self.resident_ssbos.eager_readbacks.insert(cid, eager);
            }
        }
    }

    /// Polls the timeline semaphore (non-blocking) and invokes `try_land` for any completed fresh
    /// eager SSBO readback so guest CPU reads find the bytes already landed in `HostMemory` without
    /// faulting or draining the Puller. Offers each copy once: one that is refused stays, and
    /// serves [`Self::readback_dirty_resident_ssbos`] until somebody writes to the buffer again.
    #[cfg(test)]
    pub(crate) fn drain_completed_eager_ssbo_readbacks<F>(&mut self, mut try_land: F) -> Res<()>
    where
        F: FnMut(&FinishedEarlyCopy<'_>) -> bool,
    {
        if !self.has_pending_eager_readbacks() {
            return Ok(());
        }
        let completed = {
            let Some(ctx) = self.context.as_ref() else {
                return Ok(());
            };
            let (h, dev) = dev_handles(ctx)?;
            // SAFETY: `h.timeline_semaphore` is live for the lifetime of `ctx`.
            unsafe { dev.get_semaphore_counter_value(h.timeline_semaphore) }.unwrap_or(0)
        };
        let ready_cids: Vec<u64> = self
            .resident_ssbos
            .eager_readbacks
            .iter()
            .filter(|(_, eager)| eager.fence <= completed && !eager.refused)
            .map(|(&cid, _)| cid)
            .collect();
        if ready_cids.is_empty() {
            return Ok(());
        }
        for cid in ready_cids {
            let Some(mut eager) = self.resident_ssbos.eager_readbacks.remove(&cid) else {
                continue;
            };
            let is_fresh = self.resident_ssbos.buffers.get(&cid).is_some_and(|buf| {
                eager.is_current(buf)
                    && buf.shadow.is_some()
                    && buf.has_dirty_overlap(&eager.plan.part)
            });
            let mut is_done = !is_fresh;
            if is_fresh
                && eager.plan.puller_write_seq > 0
                && let Ok(total_usize) = usize::try_from(eager.plan.total_bytes)
                && let Ok(live_all) = eager.staging.mapped_slice(total_usize)
                && let Some(buf) = self.resident_ssbos.buffers.get_mut(&cid)
                && let due = buf.dirty_on(&eager.plan.part)
                && let Some(ref mut shadow) = buf.shadow
            {
                if let Some(&(_, max_end)) = due.last()
                    && shadow.len() < max_end
                {
                    shadow.resize(max_end, 0);
                }
                let mut shifted: Vec<(usize, Vec<u8>)> = Vec::new();
                let mut spans_ok = true;
                for &(start, end) in &due {
                    let live = eager.place_of(start, end).and_then(|at| live_all.get(at));
                    let (Some(live), Some(shadow_slice)) = (live, shadow.get(start..end)) else {
                        spans_ok = false;
                        break;
                    };
                    let diffs = diff_against_shadow(shadow_slice, live);
                    shifted.reserve(diffs.len());
                    for (rel, bytes) in diffs {
                        shifted.push((start.saturating_add(rel), bytes));
                    }
                }
                let place = |&(start, end): &(usize, usize)| (start as u64, end as u64);
                let part = &eager.plan.part;
                let copy = FinishedEarlyCopy {
                    content_id: cid,
                    write_seq: eager.plan.puller_write_seq,
                    part,
                    copied: &due.iter().map(place).collect::<Vec<_>>(),
                    changes: &shifted,
                };
                if spans_ok && try_land(&copy) {
                    // Only copy the sparse changed spans into `shadow`: every untouched byte in
                    // `eager.spans` already matches `live`, avoiding 20+ MiB full-buffer memcpys.
                    for (abs_off, bytes) in &shifted {
                        if let Some(dst) =
                            shadow.get_mut(*abs_off..abs_off.saturating_add(bytes.len()))
                        {
                            dst.copy_from_slice(bytes);
                        }
                    }
                    buf.landed(part);
                    is_done = true;
                }
            }
            if !is_done {
                eager.refused = true;
                let _ = self.resident_ssbos.eager_readbacks.insert(cid, eager);
            } else if self.resident_ssbos.eager_staging_pool.len() < MAX_EAGER_STAGING_POOL {
                self.resident_ssbos.eager_staging_pool.push(eager.staging);
            } else if let Some(ctx) = self.context.as_ref() {
                eager.staging.destroy(ctx);
            }
        }
        Ok(())
    }

    pub(super) fn recycle_stale_eager_readbacks(&mut self, completed_fence: u64) {
        if self.resident_ssbos.eager_readbacks.is_empty() {
            return;
        }
        let has_side = self
            .resident_ssbos
            .eager_readbacks
            .values()
            .any(|e| e.on_side_queue);
        let side_completed = if completed_fence == u64::MAX {
            u64::MAX
        } else if has_side {
            self.query_completed_side_timeline().unwrap_or(0)
        } else {
            0
        };
        let stale_cids: Vec<u64> = self
            .resident_ssbos
            .eager_readbacks
            .iter()
            .filter_map(|(&cid, eager)| {
                let stale = self.resident_ssbos.buffers.get(&cid).is_none_or(|buf| {
                    !eager.is_current(buf) || buf.dirty_on(&eager.plan.part).is_empty()
                });
                let done = if eager.on_side_queue {
                    eager.fence <= side_completed
                } else {
                    eager.fence <= completed_fence
                };
                (done && stale).then_some(cid)
            })
            .collect();
        for cid in stale_cids {
            if let Some(eager) = self.resident_ssbos.eager_readbacks.remove(&cid) {
                if self.resident_ssbos.eager_staging_pool.len() < MAX_EAGER_STAGING_POOL {
                    self.resident_ssbos.eager_staging_pool.push(eager.staging);
                } else if let Some(ctx) = self.context.as_ref() {
                    eager.staging.destroy(ctx);
                }
            }
        }
    }

    /// Lets every command recorded so far finish with the storage buffers it reads, before a draw
    /// writes them.
    pub(super) fn wait_for_ssbo_readers(&mut self, dev: &ash::Device, cb: vk::CommandBuffer) {
        let shaders = graphics_shader_stages(&self.device_limits);
        let readers = Stg::VERTEX_INPUT
            .bitor(Stg::DRAW_INDIRECT)
            .bitor(shaders)
            .bitor(Stg::COMPUTE_SHADER)
            .bitor(Stg::TRANSFER);
        let writers = if self.device_limits.transform_feedback {
            shaders.bitor(Stg::TRANSFORM_FEEDBACK_EXT)
        } else {
            shaders
        };
        // SAFETY: `cb` is recording outside any render pass.
        unsafe {
            dev.cmd_pipeline_barrier(
                cb,
                readers,
                writers,
                vk::DependencyFlags::empty(),
                &[],
                &[],
                &[],
            );
        }
    }

    /// Drains `(content_id, overlay_patch_seq)` pairs whose `Patch` copies have been recorded into
    /// the command buffer by [`Self::upload_resident_ssbos`].
    pub(crate) fn take_applied_overlay_patches(&mut self) -> Vec<(u64, u64)> {
        std::mem::take(&mut self.resident_ssbos.applied_overlay_patches)
    }

    /// Returns the highest global `overlay_patch_seq` whose `Patch` has already been applied to
    /// resident SSBOs before any subsequent readback on this session.
    #[must_use]
    pub(crate) const fn last_applied_overlay_patch_seq(&self) -> u64 {
        self.resident_ssbos.last_applied_overlay_patch_seq
    }

    /// Applies pending resident SSBO/geometry buffer updates and registers any eager-copy plans
    /// without executing a draw or compute dispatch (Rule 7 when `ImageStage` rejects a command).
    pub(crate) fn apply_buffer_updates(
        &mut self,
        ssbo_updates: &[ResidentSsboUpdate],
        early_copies: &[EarlyCopy],
    ) -> Res<()> {
        if !ssbo_updates.is_empty() {
            self.upload_resident_ssbos(ssbo_updates)?;
        }
        if !early_copies.is_empty() {
            self.resident_ssbos.ask_early_copies(early_copies);
        }
        Ok(())
    }

    /// Stages updates of resident buffers and records their copies in the same step.
    ///
    /// The staged bytes live in the upload arena of the batch being recorded, and that starts
    /// over once the batch completes. A submission between staging and recording would leave the
    /// copies in a later batch, reading an arena that other uploads may already have overwritten.
    pub(super) fn upload_resident_ssbos(&mut self, updates: &[ResidentSsboUpdate]) -> Res<()> {
        if updates.is_empty() {
            return Ok(());
        }
        if self.list_slots.has_direct_indexed() {
            self.materialize_direct_list_slots_overlapping_updates(updates)?;
        }
        let cb = self.acquire_batched_command_buffer()?;
        let mut copies = std::mem::take(&mut self.resident_ssbos.copy_scratch);
        copies.clear();
        let mut staged_overlay_acks = Vec::new();
        let ctx = self.context.as_ref().ok_or_else(finished_err)?;
        let arena = &mut self.upload_arena;
        // The batch that records the copies also keeps their sources and the replaced buffers.
        let applied = self.resident_ssbos.apply_updates_into(
            ctx,
            arena,
            Mpf::HOST_VISIBLE.bitor(Mpf::HOST_COHERENT),
            updates,
            &mut self.pending_transient,
            &mut copies,
            &mut staged_overlay_acks,
        );
        // Copies listed before a failure fill buffers that later draws already count as uploaded.
        if !copies.is_empty() {
            let mut reordered = std::mem::take(&mut self.resident_ssbos.reordered_copy_scratch);
            let mut in_order = std::mem::take(&mut self.resident_ssbos.in_order_copy_scratch);
            reordered.clear();
            in_order.clear();
            // Any copy whose `(dst_buf, dst_off..dst_off+size)` has NOT yet been read or written
            // by commands recorded into `pending_cb` of this batch can reorder onto `upload_cb`
            // (submitted immediately before `pending_cb` in the same `vkQueueSubmit`) without
            // ending the active Vulkan render pass or emitting mid-pass full-pipeline barriers.
            for c in copies.drain(..) {
                let end = c.dst_off.saturating_add(c.size);
                if self.resident_ssbos.main_buf_usage.overlaps_mut(c.dst_buf, c.dst_off, end) {
                    self.resident_ssbos.main_buf_usage.mark_range(c.dst_buf, c.dst_off, end);
                    self.resident_ssbos.main_buf_writes.mark_range(c.dst_buf, c.dst_off, end);
                    in_order.push(c);
                } else {
                    reordered.push(c);
                }
            }
            if !reordered.is_empty() {
                let ucb = self.acquire_upload_command_buffer()?;
                let ctx = self.context.as_ref().ok_or_else(finished_err)?;
                let (_, dev) = dev_handles(ctx)?;
                let dev = dev.clone();
                Self::record_upload_cb_copies(
                    &dev,
                    ucb,
                    &reordered,
                    &mut self.resident_ssbos.upload_buf_usage,
                    &mut self.resident_ssbos.copy_regions_scratch,
                );
            }
            if !in_order.is_empty() {
                let ctx = self.context.as_ref().ok_or_else(finished_err)?;
                let (_, dev) = dev_handles(ctx)?;
                let dev = dev.clone();
                if self.active_render_pass.is_some() {
                    super::resident_draw::record_rp_end_cause(4);
                }
                self.end_active_render_pass(&dev, cb);
                Self::record_ssbo_patch_copies(
                    &dev,
                    cb,
                    &in_order,
                    buffer_writers(&self.device_limits),
                    &mut self.resident_ssbos.patched_bufs_scratch,
                    &mut self.resident_ssbos.copy_regions_scratch,
                );
            }
            reordered.clear();
            in_order.clear();
            self.resident_ssbos.reordered_copy_scratch = reordered;
            self.resident_ssbos.in_order_copy_scratch = in_order;
        }
        if !staged_overlay_acks.is_empty() {
            for &(_, patch_seq) in &staged_overlay_acks {
                self.resident_ssbos.last_applied_overlay_patch_seq = self
                    .resident_ssbos
                    .last_applied_overlay_patch_seq
                    .max(patch_seq);
            }
            self.resident_ssbos
                .applied_overlay_patches
                .extend(staged_overlay_acks);
        }
        copies.clear();
        self.resident_ssbos.copy_scratch = copies;
        applied
    }

    fn record_upload_cb_copies(
        dev: &ash::Device,
        ucb: vk::CommandBuffer,
        copies: &[SsboPatchCopy],
        upload_usage: &mut BatchBufUsage,
        copy_regions: &mut Vec<vk::BufferCopy>,
    ) {
        copy_regions.clear();
        let mut cur_pair: Option<(vk::Buffer, vk::Buffer)> = None;
        let flush_regions = |pair: &mut Option<(vk::Buffer, vk::Buffer)>,
                             regions: &mut Vec<vk::BufferCopy>| {
            if let Some((src_buf, dst_buf)) = pair.take()
                && !regions.is_empty()
            {
                // SAFETY: `ucb` is outside any render pass and all queued buffers/ranges are valid.
                unsafe { dev.cmd_copy_buffer(ucb, src_buf, dst_buf, regions) };
                regions.clear();
            }
        };
        let mut first_unordered = 0usize;
        let mut needs_prior_barrier = false;
        for c in copies {
            if upload_usage.overlaps_mut(c.dst_buf, c.dst_off, c.dst_off.saturating_add(c.size)) {
                needs_prior_barrier = true;
                break;
            }
        }
        if needs_prior_barrier {
            let bar = vk::MemoryBarrier::default()
                .src_access_mask(Acc::TRANSFER_WRITE)
                .dst_access_mask(Acc::TRANSFER_WRITE);
            // SAFETY: `ucb` is recording outside any render pass.
            unsafe {
                dev.cmd_pipeline_barrier(
                    ucb,
                    Stg::TRANSFER,
                    Stg::TRANSFER,
                    vk::DependencyFlags::empty(),
                    std::slice::from_ref(&bar),
                    &[],
                    &[],
                );
            }
        }
        for (i, c) in copies.iter().enumerate() {
            if overwrites_unordered_copy(copies, first_unordered, i) {
                flush_regions(&mut cur_pair, copy_regions);
                let bar = vk::MemoryBarrier::default()
                    .src_access_mask(Acc::TRANSFER_WRITE)
                    .dst_access_mask(Acc::TRANSFER_WRITE);
                // SAFETY: `ucb` is recording outside any render pass.
                unsafe {
                    dev.cmd_pipeline_barrier(
                        ucb,
                        Stg::TRANSFER,
                        Stg::TRANSFER,
                        vk::DependencyFlags::empty(),
                        std::slice::from_ref(&bar),
                        &[],
                        &[],
                    );
                }
                first_unordered = i;
            }
            let pair = (c.src_buf, c.dst_buf);
            if cur_pair != Some(pair) {
                flush_regions(&mut cur_pair, copy_regions);
                cur_pair = Some(pair);
            }
            copy_regions.push(vk::BufferCopy {
                src_offset: c.src_off,
                dst_offset: c.dst_off,
                size: c.size,
            });
            upload_usage.mark_range(c.dst_buf, c.dst_off, c.dst_off.saturating_add(c.size));
        }
        flush_regions(&mut cur_pair, copy_regions);
    }

    fn record_ssbo_patch_copies(
        dev: &ash::Device,
        cb: vk::CommandBuffer,
        copies: &[SsboPatchCopy],
        (writers, write_access): (Stg, Acc),
        patched_bufs: &mut Vec<vk::Buffer>,
        copy_regions: &mut Vec<vk::BufferCopy>,
    ) {
        patched_bufs.clear();
        for c in copies {
            if !patched_bufs.contains(&c.dst_buf) {
                patched_bufs.push(c.dst_buf);
            }
        }
        // What writes storage buffers are the shaders, and every shader also reads them.
        let user_stages = writers
            .bitor(Stg::VERTEX_INPUT)
            .bitor(Stg::DRAW_INDIRECT)
            .bitor(Stg::TRANSFER);
        let user_access = write_access
            .bitor(Acc::SHADER_READ)
            .bitor(Acc::UNIFORM_READ)
            .bitor(Acc::VERTEX_ATTRIBUTE_READ)
            .bitor(Acc::INDEX_READ)
            .bitor(Acc::INDIRECT_COMMAND_READ)
            .bitor(Acc::TRANSFER_READ)
            .bitor(Acc::TRANSFER_WRITE);
        let barrier = |src_stage, src_access, dst_stage, dst_access| {
            let make_bar = |buf: vk::Buffer| {
                vk::BufferMemoryBarrier::default()
                    .src_access_mask(src_access)
                    .dst_access_mask(dst_access)
                    .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                    .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                    .buffer(buf)
                    .offset(0)
                    .size(vk::WHOLE_SIZE)
            };
            if patched_bufs.len() <= 16 {
                let mut stack_bars = [vk::BufferMemoryBarrier::default(); 16];
                for (dst, &buf) in stack_bars.iter_mut().zip(patched_bufs.iter()) {
                    *dst = make_bar(buf);
                }
                let bars = stack_bars.get(..patched_bufs.len()).unwrap_or(&[]);
                // SAFETY: `cb` is recording outside any render pass and every buffer is live.
                unsafe {
                    dev.cmd_pipeline_barrier(
                        cb,
                        src_stage,
                        dst_stage,
                        vk::DependencyFlags::empty(),
                        &[],
                        bars,
                        &[],
                    );
                }
            } else {
                let bars: Vec<vk::BufferMemoryBarrier<'_>> =
                    patched_bufs.iter().map(|&buf| make_bar(buf)).collect();
                // SAFETY: `cb` is recording outside any render pass and every buffer is live.
                unsafe {
                    dev.cmd_pipeline_barrier(
                        cb,
                        src_stage,
                        dst_stage,
                        vk::DependencyFlags::empty(),
                        &[],
                        &bars,
                        &[],
                    );
                }
            }
        };
        barrier(user_stages, user_access, Stg::TRANSFER, Acc::TRANSFER_WRITE);
        copy_regions.clear();
        let mut cur_pair: Option<(vk::Buffer, vk::Buffer)> = None;
        let flush_regions = |pair: &mut Option<(vk::Buffer, vk::Buffer)>,
                             regions: &mut Vec<vk::BufferCopy>| {
            if let Some((src_buf, dst_buf)) = pair.take()
                && !regions.is_empty()
            {
                // SAFETY: `src_buf` and `dst_buf` are live and all queued regions are bounds-checked.
                unsafe { dev.cmd_copy_buffer(cb, src_buf, dst_buf, regions) };
                regions.clear();
            }
        };
        let mut first_unordered = 0;
        for (i, c) in copies.iter().enumerate() {
            // One list may carry several writes of the guest to the same bytes; the last one wins.
            if overwrites_unordered_copy(copies, first_unordered, i) {
                flush_regions(&mut cur_pair, copy_regions);
                barrier(
                    Stg::TRANSFER,
                    Acc::TRANSFER_WRITE,
                    Stg::TRANSFER,
                    Acc::TRANSFER_WRITE,
                );
                first_unordered = i;
            }
            let pair = (c.src_buf, c.dst_buf);
            if cur_pair != Some(pair) {
                flush_regions(&mut cur_pair, copy_regions);
                cur_pair = Some(pair);
            }
            copy_regions.push(vk::BufferCopy {
                src_offset: c.src_off,
                dst_offset: c.dst_off,
                size: c.size,
            });
        }
        flush_regions(&mut cur_pair, copy_regions);
        barrier(Stg::TRANSFER, Acc::TRANSFER_WRITE, user_stages, user_access);
    }

    pub(super) fn wait_for_early_copies(&self, fence: u64) -> Res<()> {
        if fence == 0 {
            return Ok(());
        }
        let ctx = self.context.as_ref().ok_or_else(finished_err)?;
        let (h, dev) = dev_handles(ctx)?;
        // SAFETY: `h.timeline_semaphore` is live for the lifetime of `ctx`.
        let completed =
            unsafe { dev.get_semaphore_counter_value(h.timeline_semaphore) }.unwrap_or(0);
        if completed < fence {
            let t0 = self.perf.start_timer();
            let fence = GpuFenceSeq::new(fence);
            wait_timeline_semaphore_raw(dev, h.timeline_semaphore, fence)
                .map_err(|e| vk_err("vkWaitSemaphores", e))?;
            Vk3dPerfAtomics::add_ns_opt(&self.perf.vk_submit_wait_ns, t0);
        }
        Ok(())
    }

    pub(super) fn wait_for_early_ssbo_copies(
        &mut self,
        (main_fence, side_fence): (u64, u64),
    ) -> Res<()> {
        self.wait_for_early_copies(main_fence)?;
        if side_fence > 0 {
            let ctx = self.context.as_ref().ok_or_else(finished_err)?;
            let (_, dev) = dev_handles(ctx)?;
            if let Some(sq) = self.side_queue.as_mut() {
                let t0 = self.perf.start_timer();
                sq.wait_value(dev, side_fence)?;
                Vk3dPerfAtomics::add_ns_opt(&self.perf.vk_submit_wait_ns, t0);
            }
        }
        Ok(())
    }

    /// Submits eager readback copies on the dedicated `SideCopyQueue` for all already-submitted
    /// `without_early_copy()` SSBOs (optionally restricted to `filter_cids`), leaving active render
    /// passes and `pending_cb` completely untouched. Returns `true` if at least one buffer was
    /// submitted on the side queue.
    pub(super) fn try_submit_eager_ssbos_on_side_queue(
        &mut self,
        filter_cids: Option<&[u64]>,
    ) -> Res<bool> {
        if self.side_queue.is_none() {
            return Ok(false);
        }
        let submitted_main = self.fence_seq.get();
        if submitted_main == 0 {
            return Ok(false);
        }
        let mut jobs: Vec<(u64, vk::Buffer, EarlyCopyPlan, u64)> = Vec::new();
        for (cid, buf) in self.resident_ssbos.without_early_copy() {
            if let Some(filter) = filter_cids
                && !filter.contains(&cid)
            {
                continue;
            }
            if buf.dirty_in_pending_cb
                || buf.last_write_fence == 0
                || buf.last_write_fence > submitted_main
                || self.resident_ssbos.has_pending_write_to(buf.entry.buffer)
            {
                continue;
            }
            if let Some(plan) = buf.plan_early_copy() {
                jobs.push((cid, buf.entry.buffer, plan, buf.last_write_fence));
            }
        }
        if jobs.is_empty() {
            return Ok(false);
        }
        let mut max_writer_fence = 0_u64;
        let mut staged: Vec<(u64, vk::Buffer, EarlyCopyPlan, VkBufferEntry, Vec<vk::BufferCopy>)> =
            Vec::with_capacity(jobs.len());
        let ctx = self.context.as_ref().ok_or_else(finished_err)?;
        for (cid, vk_buf, plan, writer_fence) in jobs {
            max_writer_fence = max_writer_fence.max(writer_fence);
            let total_bytes = plan.total_bytes;
            let pool_idx = self
                .resident_ssbos
                .eager_staging_pool
                .iter()
                .position(|b| b.size_bytes >= total_bytes);
            let stg = if let Some(idx) = pool_idx {
                self.resident_ssbos.eager_staging_pool.swap_remove(idx)
            } else {
                let alloc_bytes = total_bytes.next_power_of_two().max(4096);
                match VkBufferEntry::create_readback(ctx, alloc_bytes, BufUse::TRANSFER_DST) {
                    Ok(b) => b,
                    Err(e) => {
                        for (_, _, _, b, _) in staged.drain(..) {
                            if self.resident_ssbos.eager_staging_pool.len() < MAX_EAGER_STAGING_POOL
                            {
                                self.resident_ssbos.eager_staging_pool.push(b);
                            } else {
                                b.destroy(ctx);
                            }
                        }
                        return Err(e);
                    }
                }
            };
            let mut regions = Vec::with_capacity(plan.spans.len());
            for &(start, end, stg_off) in &plan.spans {
                regions.push(vk::BufferCopy {
                    src_offset: start as u64,
                    dst_offset: stg_off,
                    size: (end.saturating_sub(start)) as u64,
                });
            }
            staged.push((cid, vk_buf, plan, stg, regions));
        }
        let (h, dev) = dev_handles(ctx)?;
        let main_sem = h.timeline_semaphore;
        let copy_slices: Vec<(vk::Buffer, vk::Buffer, &[vk::BufferCopy])> = staged
            .iter()
            .map(|&(_, src, _, ref stg, ref regs)| (src, stg.buffer, regs.as_slice()))
            .collect();
        let side_res = match self.side_queue.as_mut() {
            Some(sq) => sq.submit_copies(
                dev,
                main_sem,
                submitted_main,
                max_writer_fence,
                &copy_slices,
            ),
            None => Ok(None),
        };
        let side_val = match side_res {
            Ok(Some(v)) => v,
            Ok(None) => {
                for (_, _, _, b, _) in staged {
                    if self.resident_ssbos.eager_staging_pool.len() < MAX_EAGER_STAGING_POOL {
                        self.resident_ssbos.eager_staging_pool.push(b);
                    } else {
                        b.destroy(ctx);
                    }
                }
                return Ok(false);
            }
            Err(e) => {
                for (_, _, _, b, _) in staged {
                    if self.resident_ssbos.eager_staging_pool.len() < MAX_EAGER_STAGING_POOL {
                        self.resident_ssbos.eager_staging_pool.push(b);
                    } else {
                        b.destroy(ctx);
                    }
                }
                return Err(e);
            }
        };
        let applied_overlay_patch_seq = self.last_applied_overlay_patch_seq();
        let mut retired_staging: Vec<VkBufferEntry> = Vec::new();
        for (cid, _, plan, stg, _) in staged {
            let early = PendingEagerSsboReadback {
                plan,
                fence: side_val,
                on_side_queue: true,
                staging: stg,
                applied_overlay_patch_seq,
                refused: false,
            };
            if let Some(old) = self.resident_ssbos.eager_readbacks.insert(cid, early) {
                retired_staging.push(old.staging);
            }
        }
        if !retired_staging.is_empty() {
            let mut gone = DrawTransient::empty();
            gone.owned_buffers = retired_staging;
            self.retire(gone);
        }
        if let Some(counter) = self
            .perf
            .vk_submits_by_cause
            .get(super::perf::SubmitCause::SideCopy as usize)
        {
            counter.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        }
        Ok(true)
    }

    pub(super) fn try_submit_all_ready_eager_ssbos_on_side_queue(&mut self) -> Res<bool> {
        self.try_submit_eager_ssbos_on_side_queue(None)
    }

    /// Returns the live Vulkan device and timeline semaphore for off-worker fence waits.
    #[must_use]
    pub(crate) fn timeline_wait_handle(&self) -> Option<(Arc<ash::Device>, vk::Semaphore)> {
        let ctx = self.context.as_ref()?;
        let (h, dev) = dev_handles(ctx).ok()?;
        Some((Arc::clone(dev), h.timeline_semaphore))
    }

    /// Highest Puller `write_seq` processed so far across resident SSBOs and `ZPass` reports.
    #[must_use]
    pub(crate) fn max_processed_write_seq(&self) -> u64 {
        self.resident_ssbos
            .max_write_seq
            .max(self.zpass.ledger.max_report_write_seq)
    }

    /// Fused non-blocking urgent early-land preparation for `wait_for_dirty_ssbos`:
    /// submits at most ONE Vulkan batch covering `primary_ssbos` and `primary_report_ids` when a
    /// submit is actually required, preserves each record's Puller `write_seq`, re-arms refused
    /// copies, settles completed `ZPass` fences, and returns `Ok(Some(fence))` only when the
    /// caller still needs to wait on the GPU timeline semaphore.
    pub(crate) fn prepare_urgent_early_land_nonblocking(
        &mut self,
        primary_ssbos: Vec<EarlyCopy>,
        primary_report_ids: &[u64],
    ) -> Res<Option<UrgentLandWait>> {
        let primary_parts: Vec<SsboPart> = primary_ssbos.iter().map(|c| c.part.clone()).collect();
        let (primary_jobs, _) = if primary_parts.is_empty() {
            (Vec::new(), 0)
        } else {
            self.resident_ssbos
                .collect_dirty_copy_jobs(Some(&primary_parts))
        };
        let mut need_ssbo_submit = !primary_jobs.is_empty()
            && self.resident_ssbos.early_copies_of(&primary_jobs).is_none();
        let need_report_submit = self.has_recorded_zpass_reports(primary_report_ids);
        if need_ssbo_submit && !need_report_submit && self.side_queue.is_some() {
            if !primary_ssbos.is_empty() {
                self.resident_ssbos.ask_early_copies(&primary_ssbos);
            }
            let primary_cids: Vec<u64> = primary_jobs.iter().map(|&(cid, ..)| cid).collect();
            let _ = self.try_submit_eager_ssbos_on_side_queue(Some(&primary_cids))?;
            need_ssbo_submit = self.resident_ssbos.early_copies_of(&primary_jobs).is_none();
        }
        if need_ssbo_submit || need_report_submit {
            if !primary_ssbos.is_empty() {
                self.resident_ssbos.ask_early_copies(&primary_ssbos);
            }
            if need_ssbo_submit
                || (self.pending_cb.is_none() && self.has_unsubmitted_eager_ssbo_readbacks())
            {
                let _ = self.acquire_batched_command_buffer()?;
            }
            let cause = if need_ssbo_submit {
                super::perf::SubmitCause::SsboRb
            } else {
                super::perf::SubmitCause::ZpassSync
            };
            self.submit_pending_batch_async_with_cause(cause)?;
            self.seal_zpass_without_batch();
        }
        for &(cid, ..) in &primary_jobs {
            if let Some(early) = self.resident_ssbos.eager_readbacks.get_mut(&cid) {
                early.refused = false;
            }
        }
        let ssbo_fences = (!primary_jobs.is_empty())
            .then(|| self.resident_ssbos.early_copies_of(&primary_jobs))
            .flatten();
        let (ssbo_main_fence, ssbo_side_fence) = ssbo_fences.unwrap_or((0, 0));
        let completed_side = if ssbo_side_fence > 0 {
            self.query_completed_side_timeline()?
        } else {
            0
        };
        if ssbo_side_fence > completed_side && primary_report_ids.is_empty() && ssbo_main_fence == 0
        {
            return Ok(Some(UrgentLandWait::Side(ssbo_side_fence)));
        }
        let completed = self.query_completed_timeline()?;
        let report_fence = self.settle_and_find_zpass_report_fence(primary_report_ids, completed)?;
        let main_wait = match (
            (ssbo_main_fence > 0).then_some(ssbo_main_fence),
            report_fence,
        ) {
            (Some(a), Some(b)) => Some(a.max(b)),
            (a, b) => a.or(b),
        }
        .filter(|&f| f > completed);
        if let Some(f) = main_wait {
            return Ok(Some(UrgentLandWait::Main(f)));
        }
        if ssbo_side_fence > completed_side {
            return Ok(Some(UrgentLandWait::Side(ssbo_side_fence)));
        }
        Ok(None)
    }

    /// Makes early copies of `copies`, unless there are some, and waits until the GPU made them.
    pub(crate) fn finish_early_copies(&mut self, copies: Vec<EarlyCopy>) -> Res<()> {
        let parts: Vec<SsboPart> = copies.iter().map(|c| c.part.clone()).collect();
        let (jobs, _) = self.resident_ssbos.collect_dirty_copy_jobs(Some(&parts));
        if jobs.is_empty() {
            return Ok(());
        }
        if self.resident_ssbos.early_copies_of(&jobs).is_none() {
            self.resident_ssbos.ask_early_copies(&copies);
            if self.side_queue.is_some() {
                let cids: Vec<u64> = jobs.iter().map(|&(cid, ..)| cid).collect();
                let _ = self.try_submit_eager_ssbos_on_side_queue(Some(&cids))?;
            }
            if self.resident_ssbos.early_copies_of(&jobs).is_none() {
                let _ = self.acquire_batched_command_buffer()?;
                self.submit_pending_batch_async_with_cause(super::perf::SubmitCause::SsboRb)?;
            }
        }
        match self.resident_ssbos.early_copies_of(&jobs) {
            Some(fences) => {
                // Re-arm any previously refused (still current) eager copy covering `jobs` so the
                // caller's immediate `finish_copies()` lands it instead of falling back to a
                // synchronous `SubmitGate` + `readback_dirty_resident_ssbos` round-trip.
                for &(cid, ..) in &jobs {
                    if let Some(early) = self.resident_ssbos.eager_readbacks.get_mut(&cid) {
                        early.refused = false;
                    }
                }
                self.wait_for_early_ssbo_copies(fences)
            }
            None => Ok(()),
        }
    }

    pub(crate) fn readback_dirty_resident_ssbos(
        &mut self,
        parts: Option<&[SsboPart]>,
    ) -> Res<Vec<SsboReadback>> {
        let (jobs, total_bytes) = self.resident_ssbos.collect_dirty_copy_jobs(parts);
        if jobs.is_empty() || total_bytes == 0 {
            return Ok(Vec::new());
        }
        if let Some((main_fence, side_fence)) = self.resident_ssbos.early_copies_of(&jobs) {
            let main_done = if main_fence > 0 {
                self.query_completed_timeline().unwrap_or(0) >= main_fence
            } else {
                true
            };
            let side_done = if side_fence > 0 {
                self.query_completed_side_timeline().unwrap_or(0) >= side_fence
            } else {
                true
            };
            if main_done && side_done {
                self.perf
                    .ssbo_rb_early_ready
                    .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            } else {
                self.perf
                    .ssbo_rb_early_inflight
                    .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            }
            // Every asked byte is on its way: neither a submission nor another copy is needed.
            self.wait_for_early_ssbo_copies((main_fence, side_fence))?;
            let changed = self.resident_ssbos.diff_dirty_from_early_copies(&jobs)?;
            self.resident_ssbos.landed(parts);
            return Ok(changed);
        }
        self.perf
            .ssbo_rb_early_absent
            .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        {
            let mut no_shadow = false;
            let mut not_asked = false;
            let mut unsubmitted = false;
            let mut span_miss = false;
            for &(cid, _, start, end, _) in &jobs {
                let Some(buf) = self.resident_ssbos.buffers.get(&cid) else {
                    continue;
                };
                if buf.shadow.is_none() {
                    no_shadow = true;
                } else if buf.early_part.is_empty() {
                    not_asked = true;
                } else if let Some(early) = self.resident_ssbos.eager_readbacks.get(&cid) {
                    if !early.is_current(buf) {
                        unsubmitted = true;
                    } else if early.place_of(start, end).is_none() {
                        span_miss = true;
                    }
                } else {
                    unsubmitted = true;
                }
            }
            if no_shadow {
                self.perf
                    .ssbo_rb_early_absent_no_shadow
                    .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            } else if not_asked {
                self.perf
                    .ssbo_rb_early_absent_not_asked
                    .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            } else if unsubmitted {
                self.perf
                    .ssbo_rb_early_absent_unsubmitted
                    .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            } else if span_miss {
                self.perf
                    .ssbo_rb_early_absent_span_miss
                    .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            }
        }
        // An early copy that a later write made worthless is not waited for.
        for &(cid, ..) in &jobs {
            let ssbos = &mut self.resident_ssbos;
            let old = (ssbos.eager_readbacks.get(&cid))
                .zip(ssbos.buffers.get(&cid))
                .is_some_and(|(early, buf)| !early.is_current(buf));
            if old && let Some(early) = ssbos.eager_readbacks.remove(&cid) {
                self.pending_transient.owned_buffers.push(early.staging);
            }
        }
        // Grow the reusable `HOST_CACHED` DMA readback staging buffer if needed.
        let need_alloc = self
            .resident_ssbos
            .readback_staging
            .as_ref()
            .is_none_or(|b| b.size_bytes < total_bytes);
        if need_alloc {
            let ctx = self.context.as_ref().ok_or_else(finished_err)?;
            let alloc_bytes = total_bytes.next_power_of_two().max(4096);
            let new_stg = VkBufferEntry::create_readback(ctx, alloc_bytes, BufUse::TRANSFER_DST)?;
            if let Some(old_stg) = self.resident_ssbos.readback_staging.replace(new_stg) {
                self.pending_transient.owned_buffers.push(old_stg);
            }
        }
        let stg_vk_buf = self
            .resident_ssbos
            .readback_staging
            .as_ref()
            .map(|b| b.buffer)
            .ok_or(E::RecorderStateViolation("missing_ssbo_readback_staging"))?;
        let cb = self.acquire_batched_command_buffer()?;
        {
            let ctx = self.context.as_ref().ok_or_else(finished_err)?;
            let (_, dev) = dev_handles(ctx)?;
            let dev = dev.clone();
            self.end_active_render_pass(&dev, cb);
            let (writers, write_access) = buffer_writers(&self.device_limits);
            let pre_bar = vk::MemoryBarrier::default()
                .src_access_mask(write_access)
                .dst_access_mask(Acc::TRANSFER_READ);
            // SAFETY: `cb` is recording outside any render pass.
            unsafe {
                dev.cmd_pipeline_barrier(
                    cb,
                    writers,
                    Stg::TRANSFER,
                    vk::DependencyFlags::empty(),
                    std::slice::from_ref(&pre_bar),
                    &[],
                    &[],
                );
            }
            for &(_, vk_buf, start, end, stg_off) in &jobs {
                let region = [vk::BufferCopy {
                    src_offset: start as u64,
                    dst_offset: stg_off,
                    size: end.saturating_sub(start) as u64,
                }];
                // SAFETY: `vk_buf` and `stg_vk_buf` are live and copy ranges are bounds-checked.
                unsafe { dev.cmd_copy_buffer(cb, vk_buf, stg_vk_buf, &region) };
            }
            let post_bar = vk::MemoryBarrier::default()
                .src_access_mask(Acc::TRANSFER_WRITE)
                .dst_access_mask(Acc::HOST_READ);
            // SAFETY: `cb` is recording; publishes DMA writes to host read.
            unsafe {
                dev.cmd_pipeline_barrier(
                    cb,
                    Stg::TRANSFER,
                    Stg::HOST,
                    vk::DependencyFlags::empty(),
                    std::slice::from_ref(&post_bar),
                    &[],
                    &[],
                );
            }
        }
        let ids: Vec<u64> = jobs.iter().map(|&(cid, ..)| cid).collect();
        let skip_eager = match parts {
            Some(_) => EagerSkip::Ids(&ids),
            None => EagerSkip::All,
        };
        let target_fence = self
            .submit_pending_batch_async_inner(skip_eager, super::perf::SubmitCause::SsboRb)?
            .or_else(|| self.in_flight_batches.back().map(|b| b.fence));
        if let Some(fence) = target_fence {
            {
                let ctx = self.context.as_ref().ok_or_else(finished_err)?;
                let (h, dev) = dev_handles(ctx)?;
                let t0 = self.perf.start_timer();
                wait_timeline_semaphore_raw(dev, h.timeline_semaphore, fence)
                    .map_err(|e| vk_err("vkWaitSemaphores", e))?;
                Vk3dPerfAtomics::add_ns_opt(&self.perf.vk_submit_wait_ns, t0);
            }
            self.recycle_completed_in_flight_batches(false)?;
        }
        let changed = (self.resident_ssbos).diff_dirty_from_staging(&jobs, total_bytes)?;
        self.resident_ssbos.landed(parts);
        Ok(changed)
    }
}

#[cfg(test)]
mod tests {
    use ash::vk::{self, Handle};

    use super::{
        GEOM_CONTENT_ID_BIT, GeomBufDirectCache, diff_against_shadow, diff_and_update_shadow,
    };

    #[test]
    fn geom_buf_direct_cache_hits_and_invalidates_cleanly() {
        let mut cache = GeomBufDirectCache::default();
        let cid_a = GEOM_CONTENT_ID_BIT | 0x0001;
        // Another ID in the same slot, whatever the number of slots.
        let cid_b = (cid_a + 1..)
            .find(|&cid| GeomBufDirectCache::slot_idx(cid) == GeomBufDirectCache::slot_idx(cid_a))
            .unwrap();
        let buf_a = vk::Buffer::from_raw(0x1001);
        let buf_b = vk::Buffer::from_raw(0x2002);

        assert_eq!(cache.get(cid_a), None);
        cache.put(cid_a, buf_a, 4096);
        assert_eq!(cache.get(cid_a), Some((buf_a, 4096)));

        // Evicting a non-matching colliding ID must not evict `cid_a`.
        cache.invalidate(cid_b);
        assert_eq!(cache.get(cid_a), Some((buf_a, 4096)));

        // Overwriting with `cid_b` replaces slot; invalidating `cid_b` clears it.
        cache.put(cid_b, buf_b, 8192);
        assert_eq!(cache.get(cid_b), Some((buf_b, 8192)));
        assert_eq!(cache.get(cid_a), None);
        cache.invalidate(cid_b);
        assert_eq!(cache.get(cid_b), None);

        cache.put(cid_a, buf_a, 4096);
        cache.clear();
        assert_eq!(cache.get(cid_a), None);
    }

    #[test]
    fn a_landing_leaves_out_the_words_the_gpu_did_not_change() {
        let shadow = vec![0_u8; 4096 * 2];
        let mut gpu = shadow.clone();
        gpu[8] = 1;
        gpu[400..408].fill(2);
        gpu[4096 + 4092] = 3;
        // The guest CPU wrote these after the upload, one in every gap.
        let mut ram = shadow.clone();
        for at in [0, 12, 396, 408, 4000, 4096, 8184] {
            ram[at] = 9;
        }
        let mut expected = ram.clone();
        expected[8] = 1;
        expected[400..408].fill(2);
        expected[4096 + 4092] = 3;
        for (at, bytes) in diff_against_shadow(&shadow, &gpu) {
            ram[at..at + bytes.len()].copy_from_slice(&bytes);
        }
        assert_eq!(ram, expected);
    }

    #[test]
    fn diff_against_shadow_word_scan_matches_unaligned_and_multi_page_changes() {
        let mut shadow = vec![0xA5_u8; 4096 * 3 + 13];
        let mut live = shadow.clone();
        // Unaligned change inside page 0 (bytes 17..=25).
        for (i, b) in live[17..=25].iter_mut().enumerate() {
            *b = u8::try_from(i).unwrap().wrapping_add(1);
        }
        // Contiguous change crossing page 1 -> page 2 boundary (4096 + 4090 .. 8192 + 11).
        for (i, b) in live[8186..8203].iter_mut().enumerate() {
            *b = u8::try_from(i).unwrap().wrapping_add(0x40);
        }
        // Tail byte change past last 8-byte word boundary.
        let last = live.len() - 1;
        live[last] = 0x5A;

        let spans = diff_against_shadow(&shadow, &live);
        assert_eq!(spans.len(), 3);
        assert_eq!(spans[0].0, 16);
        assert_eq!(spans[0].1, &live[16..28]);
        assert_eq!(spans[1].0, 8184);
        assert_eq!(spans[1].1, &live[8184..8204]);
        assert_eq!(spans[2].0, last);
        assert_eq!(spans[2].1, &[0x5A]);

        // Sparse update of `shadow` using only `spans` must match `live` byte-for-byte.
        let updated = diff_and_update_shadow(&mut shadow, &live);
        assert_eq!(updated, spans);
        assert_eq!(shadow, live);
        assert_eq!(diff_against_shadow(&shadow, &live), Vec::new());

        let mut flat = super::FlatByteDiffs::default();
        super::diff_against_shadow_flat_into(&shadow, &live, 0, &mut flat);
        assert_eq!(flat.runs.len(), 0);
        assert_eq!(flat.data.len(), 0);
    }

    #[test]
    fn diff_against_shadow_flat_matches_owned_across_page_boundary() {
        let shadow = vec![0x11_u8; 8192];
        let mut live = shadow.clone();
        live[4088..4104].fill(0x22);
        live[4120..4128].fill(0x33);
        let owned = diff_against_shadow(&shadow, &live);
        let mut flat = super::FlatByteDiffs::default();
        super::diff_against_shadow_flat_into(&shadow, &live, 128, &mut flat);
        let reconstructed: Vec<(usize, Vec<u8>)> = flat
            .runs
            .iter()
            .map(|&(abs_off, data_off, len)| {
                (abs_off - 128, flat.data[data_off..data_off + len].to_vec())
            })
            .collect();
        assert_eq!(reconstructed, owned);
    }
}

#[cfg(test)]
mod copy_order_tests {
    use ash::vk::{self, Handle};

    use super::{SsboPatchCopy, overwrites_unordered_copy};

    fn copy(buf: u64, dst_off: u64, size: u64) -> SsboPatchCopy {
        SsboPatchCopy {
            src_buf: vk::Buffer::null(),
            src_off: 0,
            dst_buf: vk::Buffer::from_raw(buf),
            dst_off,
            size,
        }
    }

    #[test]
    fn only_copies_that_share_bytes_of_one_buffer_need_an_order() {
        let copies = [
            copy(1, 0x1000, 0x34),
            copy(1, 0x1034, 0x10),
            copy(2, 0x1000, 0x34),
            copy(1, 0xFF0, 0x10),
            copy(1, 0x1030, 0x1C),
        ];
        for next in 0..4 {
            assert!(!overwrites_unordered_copy(&copies, 0, next), "{next}");
        }
        assert!(overwrites_unordered_copy(&copies, 0, 4));
        assert!(overwrites_unordered_copy(&copies, 1, 4));
        // A barrier before the third copy already orders the ones that came first.
        assert!(!overwrites_unordered_copy(&copies, 2, 4));
    }
}

impl Maxwell3dVkSession {
    /// Records a device-local `vkCmdFillBuffer` into a resident SSBO (used to emulate linear
    /// 4-bpp buffer clears such as `nvnCommandBufferClearBuffer` without promoting the buffer to
    /// a `VkImage` in `ResidentSurfaceTable`).
    ///
    /// Leaves `buf.shadow` untouched at the last host-RAM state so `diff_against_shadow` reports
    /// every word whose GPU-filled value differs from guest RAM on readback.
    pub(crate) fn execute_resident_ssbo_fill(
        &mut self,
        content_id: u64,
        offset: u64,
        len: u64,
        data: u32,
        ssbo_updates: &[ResidentSsboUpdate],
        early_copies: &[EarlyCopy],
    ) -> Res<()> {
        if len == 0 || (offset & 3) != 0 || (len & 3) != 0 {
            return Err(E::RecorderStateViolation("resident_ssbo_fill_unaligned"));
        }
        if !ssbo_updates.is_empty() {
            self.upload_resident_ssbos(ssbo_updates)?;
        }
        if self.list_slots.has_direct_indexed() {
            self.materialize_direct_list_slots_except(Some(content_id), None)?;
        }
        let cb = self.acquire_batched_command_buffer()?;
        let dev = {
            let ctx = self.context.as_ref().ok_or_else(finished_err)?;
            let (_, dev) = dev_handles(ctx)?;
            dev.clone()
        };
        self.end_active_render_pass(&dev, cb);
        self.flush_pending_cp_barriers_all(&dev, cb);
        let Some((dst_buf, dst_size)) = self.resident_ssbos.buffer_for_content_id(content_id)
        else {
            return Err(E::RecorderStateViolation("resident_ssbo_fill_missing_ssbo"));
        };
        if offset.saturating_add(len) > dst_size {
            return Err(E::RecorderStateViolation("resident_ssbo_fill_oob"));
        }
        self.resident_ssbos
            .note_main_buf_write_range(dst_buf, offset, offset.saturating_add(len));
        let before = vk::BufferMemoryBarrier::default()
            .src_access_mask(Acc::MEMORY_READ.bitor(Acc::MEMORY_WRITE))
            .dst_access_mask(Acc::TRANSFER_WRITE)
            .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .buffer(dst_buf)
            .offset(offset)
            .size(len);
        let all_stages = Stg::ALL_GRAPHICS
            .bitor(Stg::COMPUTE_SHADER)
            .bitor(Stg::TRANSFER)
            .bitor(Stg::DRAW_INDIRECT);
        // SAFETY: `cb` is recording outside any render pass and `dst_buf` covers `[offset..+len)`.
        unsafe {
            dev.cmd_pipeline_barrier(
                cb,
                all_stages,
                Stg::TRANSFER,
                vk::DependencyFlags::empty(),
                &[],
                std::slice::from_ref(&before),
                &[],
            );
        }
        // SAFETY: `cb` is recording outside any render pass, `dst_buf` has `TRANSFER_DST`, and
        // `offset`/`len` are 4-byte aligned within `dst_size`.
        unsafe { dev.cmd_fill_buffer(cb, dst_buf, offset, len, data) };
        let after = vk::BufferMemoryBarrier::default()
            .src_access_mask(Acc::TRANSFER_WRITE)
            .dst_access_mask(Acc::MEMORY_READ.bitor(Acc::MEMORY_WRITE))
            .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .buffer(dst_buf)
            .offset(offset)
            .size(len);
        // SAFETY: `cb` is recording outside any render pass; publishes fill to all subsequent users.
        unsafe {
            dev.cmd_pipeline_barrier(
                cb,
                Stg::TRANSFER,
                all_stages,
                vk::DependencyFlags::empty(),
                &[],
                std::slice::from_ref(&after),
                &[],
            );
        }
        let len_u =
            usize::try_from(len).map_err(|_| E::RecorderStateViolation("ssbo_range_overflow"))?;
        self.resident_ssbos
            .mark_dirty_range(content_id, offset, len_u)?;
        if !early_copies.is_empty() {
            self.resident_ssbos.ask_early_copies(early_copies);
        }
        self.cp_dirty_ssbos.insert(content_id);
        self.pending_ops = self.pending_ops.saturating_add(1);
        Ok(())
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "resident SSBO-to-SSBO GPU copy with updates and early copies"
    )]
    pub(crate) fn execute_resident_ssbo_copy(
        &mut self,
        src_content_id: u64,
        src_offset: u64,
        dst_content_id: u64,
        dst_offset: u64,
        len: u64,
        ssbo_updates: &[ResidentSsboUpdate],
        early_copies: &[EarlyCopy],
    ) -> Res<()> {
        if len == 0 {
            return Err(E::RecorderStateViolation("resident_ssbo_copy_empty"));
        }
        if !ssbo_updates.is_empty() {
            self.upload_resident_ssbos(ssbo_updates)?;
        }
        if self.list_slots.has_direct_indexed() {
            self.materialize_direct_list_slots_except(Some(dst_content_id), None)?;
        }
        let cb = self.acquire_batched_command_buffer()?;
        let dev = {
            let ctx = self.context.as_ref().ok_or_else(finished_err)?;
            let (_, dev) = dev_handles(ctx)?;
            dev.clone()
        };
        self.end_active_render_pass(&dev, cb);
        self.flush_pending_cp_barriers_all(&dev, cb);
        let Some((src_buf, src_size)) = self.resident_ssbos.buffer_for_content_id(src_content_id)
        else {
            return Err(E::RecorderStateViolation("resident_ssbo_copy_missing_src"));
        };
        let Some((dst_buf, dst_size)) = self.resident_ssbos.buffer_for_content_id(dst_content_id)
        else {
            return Err(E::RecorderStateViolation("resident_ssbo_copy_missing_dst"));
        };
        let src_end = src_offset
            .checked_add(len)
            .ok_or(E::RecorderStateViolation("resident_ssbo_copy_src_oob"))?;
        let dst_end = dst_offset
            .checked_add(len)
            .ok_or(E::RecorderStateViolation("resident_ssbo_copy_dst_oob"))?;
        if src_end > src_size {
            return Err(E::RecorderStateViolation("resident_ssbo_copy_src_oob"));
        }
        if dst_end > dst_size {
            return Err(E::RecorderStateViolation("resident_ssbo_copy_dst_oob"));
        }
        if src_buf == dst_buf && src_offset < dst_end && dst_offset < src_end {
            return Err(E::RecorderStateViolation("resident_ssbo_copy_overlap"));
        }
        self.resident_ssbos
            .note_main_buf_range(src_buf, src_offset, src_end);
        self.resident_ssbos
            .note_main_buf_write_range(dst_buf, dst_offset, dst_end);
        let all_stages = Stg::ALL_GRAPHICS
            .bitor(Stg::COMPUTE_SHADER)
            .bitor(Stg::TRANSFER)
            .bitor(Stg::DRAW_INDIRECT);
        let before = [
            vk::BufferMemoryBarrier::default()
                .src_access_mask(Acc::MEMORY_READ.bitor(Acc::MEMORY_WRITE))
                .dst_access_mask(Acc::TRANSFER_READ)
                .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .buffer(src_buf)
                .offset(src_offset)
                .size(len),
            vk::BufferMemoryBarrier::default()
                .src_access_mask(Acc::MEMORY_READ.bitor(Acc::MEMORY_WRITE))
                .dst_access_mask(Acc::TRANSFER_WRITE)
                .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .buffer(dst_buf)
                .offset(dst_offset)
                .size(len),
        ];
        // SAFETY: `cb` is recording outside any render pass and both buffer ranges are valid.
        unsafe {
            dev.cmd_pipeline_barrier(
                cb,
                all_stages,
                Stg::TRANSFER,
                vk::DependencyFlags::empty(),
                &[],
                &before,
                &[],
            );
        }
        let region = vk::BufferCopy {
            src_offset,
            dst_offset,
            size: len,
        };
        // SAFETY: `cb` is recording outside any render pass; `src_buf` has `TRANSFER_SRC`,
        // `dst_buf` has `TRANSFER_DST`, both ranges are in bounds, and same-buffer copies do not
        // overlap.
        unsafe { dev.cmd_copy_buffer(cb, src_buf, dst_buf, std::slice::from_ref(&region)) };
        let after = vk::BufferMemoryBarrier::default()
            .src_access_mask(Acc::TRANSFER_WRITE)
            .dst_access_mask(Acc::MEMORY_READ.bitor(Acc::MEMORY_WRITE))
            .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .buffer(dst_buf)
            .offset(dst_offset)
            .size(len);
        // SAFETY: `cb` is recording outside any render pass; publishes copy to all subsequent users.
        unsafe {
            dev.cmd_pipeline_barrier(
                cb,
                Stg::TRANSFER,
                all_stages,
                vk::DependencyFlags::empty(),
                &[],
                std::slice::from_ref(&after),
                &[],
            );
        }
        let len_u =
            usize::try_from(len).map_err(|_| E::RecorderStateViolation("ssbo_range_overflow"))?;
        self.resident_ssbos
            .mark_dirty_range(dst_content_id, dst_offset, len_u)?;
        if !early_copies.is_empty() {
            self.resident_ssbos.ask_early_copies(early_copies);
        }
        self.cp_dirty_ssbos.insert(dst_content_id);
        self.pending_ops = self.pending_ops.saturating_add(1);
        Ok(())
    }
}
