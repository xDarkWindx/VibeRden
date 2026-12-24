//! Resident storage buffers and their readback.

use std::ops::BitOr;
use std::time::Instant;

use ash::vk;
use ash::vk::{
    AccessFlags as Acc, BufferUsageFlags as BufUse, MemoryPropertyFlags as Mpf,
    PipelineStageFlags as Stg,
};
use viberden_shader::{MAX_SSBO_BIND_RANGE, ShaderStage};
use viberden_types::GpuFenceSeq;

use super::barriers::graphics_shader_stages;
use super::batch::MAX_EAGER_STAGING_POOL;
use super::descriptors::{alloc_transient_buffer, ensure_upload_ring};
use super::fused_draw::DrawTransient;
use super::perf::Vk3dPerfAtomics;
use super::requests::ResidentSsboUpdate;
use super::{Maxwell3dVkSession, Res, SsboReadback, finished_err};
use crate::cache_budget::{CacheBudget, collect_lru};
use crate::cmd_ops::wait_timeline_semaphore_raw;
use crate::context_probe::vk_err;
use crate::resident_surfaces::FxHashMap;
use crate::resources::{VkBufferEntry, VkUploadStreamRing, dev_handles};
use crate::{VkBackendError as E, VkHeadlessContext};

/// An eager SSBO readback once its staging buffer exists.
pub(super) type StagedEagerReadback = (u64, Vec<(usize, usize, u64)>, u64, u64, u64, VkBufferEntry);

/// Content id, source buffer, `(start, end, staging offset)` copies and sizes of an eager SSBO readback.
pub(super) type EagerReadbackJob = (u64, vk::Buffer, Vec<(usize, usize, u64)>, u64, u64, u64);

/// Content id, source buffer, dirty `start..end` and staging offset of one SSBO copy.
type DirtyCopyJob = (u64, vk::Buffer, usize, usize, u64);

/// Offset of the first 32-bit word at or after `from` that is equal in both slices (`equal`), or that
/// differs. Both slices have the same length; a shorter tail counts as a word.
fn next_word(old: &[u8], new: &[u8], from: usize, equal: bool) -> Option<usize> {
    let (old_words, old_tail) = old.get(from..)?.as_chunks::<4>();
    let (new_words, new_tail) = new.get(from..)?.as_chunks::<4>();
    let words = old_words
        .iter()
        .zip(new_words)
        .position(|(a, b)| (a == b) == equal)
        .or_else(|| {
            (!old_tail.is_empty() && (old_tail == new_tail) == equal).then_some(old_words.len())
        })?;
    Some(from.saturating_add(words.saturating_mul(4)))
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

/// Sparse changed-byte readback for a writable resident compute SSBO.
pub(crate) struct ResidentComputeSsboDiff {
    pub(crate) binding: u32,
    pub(crate) spans: Vec<(usize, Vec<u8>)>,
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
const GEOM_BUF_CACHE_SLOTS: usize = 64;
const GEOM_BUF_CACHE_MASK: usize = GEOM_BUF_CACHE_SLOTS - 1;

/// Whether shaders may write the buffer that a draw takes its vertices or indices from.
pub(super) const fn is_shared_geometry(content_id: u64) -> bool {
    content_id & GEOM_CONTENT_ID_BIT == 0
}

struct GeomBufDirectCache {
    slots: [(u64, vk::Buffer, u64); GEOM_BUF_CACHE_SLOTS],
}

impl Default for GeomBufDirectCache {
    fn default() -> Self {
        Self {
            slots: [(0, vk::Buffer::null(), 0); GEOM_BUF_CACHE_SLOTS],
        }
    }
}

impl GeomBufDirectCache {
    #[inline]
    fn slot_idx(cid: u64) -> usize {
        let mixed = cid ^ (cid >> 6);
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

pub(super) struct PendingEagerSsboReadback {
    /// Sorted disjoint dirty spans `(start, end, stg_off)` copied into `staging`.
    pub(super) spans: Vec<(usize, usize, u64)>,
    pub(super) total_bytes: u64,
    pub(super) write_gen: u64,
    pub(super) puller_write_seq: u64,
    pub(super) fence: u64,
    pub(super) staging: VkBufferEntry,
}

#[derive(Default)]
pub(crate) struct ResidentSsboBuffers {
    /// Copies of the upload being recorded, kept only to reuse the allocation.
    copy_scratch: Vec<SsboPatchCopy>,
    /// This draw's slices that name cached content, by `(data address, len)`. The request owning
    /// those bytes outlives the draw; the map is set before the draw and cleared once its
    /// descriptors are prepared.
    pub(super) draw_contents: FxHashMap<(usize, usize), u64>,
    /// Direct `(stage, descriptor_binding) -> (content_id, offset, len)` bindings for resident SSBOs
    /// whose backing bytes already live in `self.buffers` (avoids cloning `Arc<Vec<u8>>`).
    pub(super) draw_resident_bindings: FxHashMap<(u8, u32), (u64, u64, usize)>,
    /// Direct `(stage, cbuf_slot) -> (content_id, offset, len)` bindings for 3D UBOs backed directly
    /// by a live GPU-dirty resident SSBO `vk::Buffer` (zero GPU-to-CPU landing).
    draw_resident_ubos: FxHashMap<(u8, u32), (u64, u64, usize)>,
    pub(super) buffers: FxHashMap<u64, ResidentSsboBuffer>,
    /// L1 direct-mapped cache for hot resident geometry (`GEOM_CONTENT_ID_BIT`) buffers, avoiding
    /// per-VB/IB `FxHashMap` probes inside `execute_resident_draw_inner`.
    geom_buf_cache: GeomBufDirectCache,
    /// Reusable `HOST_CACHED` staging buffer for DMA readbacks of `DEVICE_LOCAL` dirty SSBOs.
    readback_staging: Option<VkBufferEntry>,
    /// Non-blocking eager readback copies already submitted on the GPU for history-predicted SSBOs.
    pub(super) eager_readbacks: FxHashMap<u64, PendingEagerSsboReadback>,
    /// Completed `HOST_CACHED` staging buffers ready to be reused by future eager readbacks.
    pub(super) eager_staging_pool: Vec<VkBufferEntry>,
    total_bytes: u64,
    seq: u64,
}

pub(super) struct ResidentSsboBuffer {
    pub(super) entry: VkBufferEntry,
    pub(super) shadow: Option<Vec<u8>>,
    dirty_min: usize,
    dirty_max: usize,
    /// Sorted, disjoint, non-adjacent dirty byte intervals `[start, end)` within `entry`.
    pub(super) dirty_spans: Vec<(usize, usize)>,
    pub(super) write_gen: u64,
    pub(super) puller_write_seq: u64,
    pub(super) eager_history: bool,
    last_used: u64,
}

impl ResidentSsboBuffer {
    fn clear_dirty(&mut self) {
        self.dirty_min = usize::MAX;
        self.dirty_max = 0;
        self.dirty_spans.clear();
    }

    fn insert_dirty_span(&mut self, start: usize, end: usize) {
        if start >= end {
            return;
        }
        self.dirty_min = self.dirty_min.min(start);
        self.dirty_max = self.dirty_max.max(end);
        // Fast path: already contained in an existing interval.
        if self
            .dirty_spans
            .iter()
            .any(|&(s, e)| start >= s && end <= e)
        {
            return;
        }
        let pos = self.dirty_spans.partition_point(|&(s, _)| s < start);
        self.dirty_spans.insert(pos, (start, end));
        // Merge any touching or overlapping intervals.
        let mut w = 0usize;
        for r in 1..self.dirty_spans.len() {
            if let (Some(&(s, e)), Some(&(_, cur_end))) =
                (self.dirty_spans.get(r), self.dirty_spans.get(w))
            {
                if s <= cur_end {
                    if let Some(slot) = self.dirty_spans.get_mut(w) {
                        slot.1 = cur_end.max(e);
                    }
                } else {
                    w = w.saturating_add(1);
                    if let Some(slot) = self.dirty_spans.get_mut(w) {
                        *slot = (s, e);
                    }
                }
            }
        }
        self.dirty_spans.truncate(w.saturating_add(1));
    }
}

impl ResidentSsboBuffers {
    pub(crate) fn note_draw_contents(
        &mut self,
        contents: impl IntoIterator<Item = (usize, usize, u64)>,
    ) {
        self.seq = self.seq.saturating_add(1);
        self.draw_contents.clear();
        self.draw_contents.extend(
            contents
                .into_iter()
                .map(|(addr, len, id)| ((addr, len), id)),
        );
    }

    pub(crate) fn note_resident_bindings(
        &mut self,
        bindings: impl IntoIterator<Item = (ShaderStage, u32, u64, u64, usize)>,
    ) {
        self.seq = self.seq.saturating_add(1);
        self.draw_resident_bindings.clear();
        self.draw_resident_bindings.extend(
            bindings
                .into_iter()
                .map(|(st, b, id, offset, len)| ((st.as_u8(), b), (id, offset, len))),
        );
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
                .map(|(st, slot, id, offset, len)| ((st.as_u8(), slot), (id, offset, len))),
        );
    }

    #[inline]
    pub(crate) fn clear_resident_ubos(&mut self) {
        if !self.draw_resident_ubos.is_empty() {
            self.draw_resident_ubos.clear();
        }
    }

    /// The buffers of guest memory that the draw to come reads as storage or constants.
    pub(super) fn bound_contents(&self) -> impl Iterator<Item = u64> + '_ {
        (self.draw_resident_bindings.values())
            .chain(self.draw_resident_ubos.values())
            .map(|&(content_id, ..)| content_id)
            .filter(|&id| id != NULL_SSBO_CONTENT_ID && id != SCRATCH_SSBO_CONTENT_ID)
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
        self.draw_resident_ubos.get(&(stage.as_u8(), slot)).copied()
    }

    /// Stages the bytes of `updates` in `ring` and lists the copies that move them.
    ///
    /// Only [`Maxwell3dVkSession::upload_resident_ssbos`] calls it: the copies have to be recorded
    /// before anything can submit the batch that owns `ring`.
    fn apply_updates_into(
        &mut self,
        ctx: &VkHeadlessContext,
        ring: &mut VkUploadStreamRing,
        host_flags: Mpf,
        updates: &[ResidentSsboUpdate],
        transient: &mut DrawTransient,
        copies: &mut Vec<SsboPatchCopy>,
    ) -> Res<()> {
        copies.clear();
        let seq = self.seq;
        let ssbo_usage = BufUse::STORAGE_BUFFER
            .bitor(BufUse::UNIFORM_BUFFER)
            .bitor(BufUse::TRANSFER_DST)
            .bitor(BufUse::TRANSFER_SRC)
            .bitor(BufUse::VERTEX_BUFFER)
            .bitor(BufUse::INDEX_BUFFER);
        for upd in updates {
            match upd {
                ResidentSsboUpdate::Evict { content_id } => {
                    self.geom_buf_cache.invalidate(*content_id);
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
                    self.geom_buf_cache.invalidate(*content_id);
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
                            ring,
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
                    if (*content_id & GEOM_CONTENT_ID_BIT) != 0 {
                        self.geom_buf_cache.put(*content_id, uploaded_buf, len);
                    }
                    self.buffers.insert(
                        *content_id,
                        ResidentSsboBuffer {
                            entry,
                            shadow: host_cached.then(|| bytes.as_ref().clone()),
                            dirty_min: usize::MAX,
                            dirty_max: 0,
                            dirty_spans: Vec::new(),
                            write_gen: 1,
                            puller_write_seq: 0,
                            eager_history: false,
                            last_used: seq,
                        },
                    );
                }
                ResidentSsboUpdate::Patch {
                    content_id,
                    patches,
                } => {
                    let Some(buf) = self.buffers.get_mut(content_id) else {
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
                            ring,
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
                }
            }
        }
        Ok(())
    }

    /// The zeros to bind for a NULL pointer that the shader may write through, `None` for any other.
    pub(super) fn scratch_for_binding(
        &self,
        stage: ShaderStage,
        binding: u32,
    ) -> Res<Option<&'static [u8]>> {
        match self.draw_resident_bindings.get(&(stage.as_u8(), binding)) {
            Some(&(SCRATCH_SSBO_CONTENT_ID, _, len)) => (NULL_SSBO_BYTES.get(..len))
                .filter(|zeros| !zeros.is_empty())
                .map(Some)
                .ok_or(E::RecorderStateViolation("ssbo_range_overflow")),
            _ => Ok(None),
        }
    }

    pub(super) fn resident_for_binding(
        &mut self,
        ctx: &VkHeadlessContext,
        stage: ShaderStage,
        binding: u32,
        host_flags: Mpf,
    ) -> Res<Option<(vk::Buffer, u64, u64)>> {
        let Some(&(content_id, offset_u64, len_usize)) =
            self.draw_resident_bindings.get(&(stage.as_u8(), binding))
        else {
            return Ok(None);
        };
        let len_u64 = u64::try_from(len_usize)
            .map_err(|_| E::RecorderStateViolation("ssbo_range_overflow"))?;
        if len_u64 == 0 || len_u64 > MAX_SSBO_BIND_RANGE {
            return Err(E::RecorderStateViolation("ssbo_range_overflow"));
        }
        let end_u64 = offset_u64
            .checked_add(len_u64)
            .ok_or(E::RecorderStateViolation("ssbo_range_overflow"))?;
        let seq = self.seq;
        if let Some(buf) = self.buffers.get_mut(&content_id)
            && buf.entry.size_bytes >= end_u64
        {
            buf.last_used = seq;
            return Ok(Some((buf.entry.buffer, offset_u64, len_u64)));
        }
        if content_id == NULL_SSBO_CONTENT_ID && offset_u64 == 0 {
            let alloc_len = len_u64.max(4096);
            let ssbo_usage = BufUse::STORAGE_BUFFER
                .bitor(BufUse::TRANSFER_DST)
                .bitor(BufUse::VERTEX_BUFFER)
                .bitor(BufUse::INDEX_BUFFER);
            let entry = VkBufferEntry::create(ctx, alloc_len, ssbo_usage, host_flags, false)?;
            let zeros = vec![0u8; usize::try_from(alloc_len).unwrap_or(4096)];
            if let Err(e) = entry.write_host(ctx, &zeros) {
                entry.destroy(ctx);
                return Err(e);
            }
            let buffer = entry.buffer;
            self.total_bytes = self.total_bytes.saturating_add(alloc_len);
            self.buffers.insert(
                content_id,
                ResidentSsboBuffer {
                    entry,
                    shadow: None,
                    dirty_min: usize::MAX,
                    dirty_max: 0,
                    dirty_spans: Vec::new(),
                    write_gen: 0,
                    puller_write_seq: 0,
                    eager_history: false,
                    last_used: seq,
                },
            );
            return Ok(Some((buffer, 0, len_u64)));
        }
        Ok(None)
    }

    pub(super) fn resident_geom_buffer(
        &mut self,
        content_id: u64,
        offset: u64,
        size_bytes: u64,
    ) -> Option<(vk::Buffer, u64, u64)> {
        let end = offset.checked_add(size_bytes)?;
        if (content_id & GEOM_CONTENT_ID_BIT) != 0
            && let Some((buf, cap)) = self.geom_buf_cache.get(content_id)
        {
            return (cap >= end).then_some((buf, offset, size_bytes));
        }
        let seq = self.seq;
        let buf = self.buffers.get_mut(&content_id)?;
        if buf.entry.size_bytes >= end {
            buf.last_used = seq;
            if (content_id & GEOM_CONTENT_ID_BIT) != 0 {
                self.geom_buf_cache
                    .put(content_id, buf.entry.buffer, buf.entry.size_bytes);
            }
            Some((buf.entry.buffer, offset, size_bytes))
        } else {
            None
        }
    }

    pub(super) fn buffer_by_content_id(
        &mut self,
        ctx: &VkHeadlessContext,
        content_id: u64,
        len_u64: u64,
        host_flags: Mpf,
    ) -> Res<Option<vk::Buffer>> {
        let seq = self.seq;
        if let Some(buf) = self.buffers.get_mut(&content_id)
            && buf.entry.size_bytes >= len_u64
        {
            buf.last_used = seq;
            return Ok(Some(buf.entry.buffer));
        }
        if content_id == NULL_SSBO_CONTENT_ID {
            let alloc_len = len_u64.max(4096);
            let ssbo_usage = BufUse::STORAGE_BUFFER
                .bitor(BufUse::TRANSFER_DST)
                .bitor(BufUse::VERTEX_BUFFER)
                .bitor(BufUse::INDEX_BUFFER);
            let entry = VkBufferEntry::create(ctx, alloc_len, ssbo_usage, host_flags, false)?;
            let zeros = vec![0u8; usize::try_from(alloc_len).unwrap_or(4096)];
            if let Err(e) = entry.write_host(ctx, &zeros) {
                entry.destroy(ctx);
                return Err(e);
            }
            let buffer = entry.buffer;
            self.total_bytes = self.total_bytes.saturating_add(alloc_len);
            self.buffers.insert(
                content_id,
                ResidentSsboBuffer {
                    entry,
                    shadow: None,
                    dirty_min: usize::MAX,
                    dirty_max: 0,
                    dirty_spans: Vec::new(),
                    write_gen: 0,
                    puller_write_seq: 0,
                    eager_history: false,
                    last_used: seq,
                },
            );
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
        }
        Ok(())
    }

    /// Copies `(content_id, write_seq)` back with the batch that writes them, because the CPU reads
    /// them again and again.
    pub(super) fn ask_early_copies(&mut self, ids: &[(u64, u64)]) {
        for (content_id, write_seq) in ids {
            if let Some(buf) = self.buffers.get_mut(content_id) {
                buf.eager_history = true;
                buf.puller_write_seq = buf.puller_write_seq.max(*write_seq);
            }
        }
    }

    fn collect_dirty_copy_jobs(&self, filter_ids: Option<&[u64]>) -> (Vec<DirtyCopyJob>, u64) {
        let mut jobs = Vec::new();
        let mut cur_off = 0u64;
        for (&content_id, buf) in &self.buffers {
            if buf.dirty_spans.is_empty() {
                continue;
            }
            if let Some(ids) = filter_ids
                && !ids.contains(&content_id)
            {
                continue;
            }
            for &(start, end) in &buf.dirty_spans {
                if start >= end {
                    continue;
                }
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
        for &(content_id, _, start, end, stg_off) in jobs {
            let Some(buf) = self.buffers.get_mut(&content_id) else {
                continue;
            };
            buf.clear_dirty();
            let Some(ref mut shadow) = buf.shadow else {
                return Err(E::RecorderStateViolation("missing_resident_ssbo_shadow"));
            };
            if shadow.len() < end {
                shadow.resize(end, 0);
            }
            let stg_start = usize::try_from(stg_off)
                .map_err(|_| E::RecorderStateViolation("ssbo_range_overflow"))?;
            let stg_end = stg_start
                .checked_add(end.saturating_sub(start))
                .ok_or(E::RecorderStateViolation("ssbo_range_overflow"))?;
            let live = live_all
                .get(stg_start..stg_end)
                .ok_or(E::RecorderStateViolation("ssbo_range_overflow"))?;
            let stale = shadow
                .get_mut(start..end)
                .ok_or(E::RecorderStateViolation("ssbo_range_overflow"))?;
            let spans = diff_and_update_shadow(stale, live);
            if let Some((_, existing)) = out.iter_mut().find(|(cid, _)| *cid == content_id) {
                existing.reserve(spans.len());
                for (rel, bytes) in spans {
                    existing.push((start.saturating_add(rel), bytes));
                }
            } else {
                let shifted: Vec<(usize, Vec<u8>)> = spans
                    .into_iter()
                    .map(|(rel, bytes)| (start.saturating_add(rel), bytes))
                    .collect();
                out.push((content_id, shifted));
            }
        }
        Ok(out)
    }

    /// The device buffer holding `data` when it names cached content, uploading it on first use.
    /// Buffers collected to make room are destroyed with this draw's transient resources, after
    /// the GPU work that may still read them.
    pub(super) fn buffer_for(
        &mut self,
        ctx: &VkHeadlessContext,
        data: &[u8],
        host_flags: Mpf,
        transient: &mut DrawTransient,
    ) -> Res<Option<vk::Buffer>> {
        let Some(&content_id) = self
            .draw_contents
            .get(&(data.as_ptr() as usize, data.len()))
        else {
            return Ok(None);
        };
        let len = u64::try_from(data.len())
            .map_err(|_| E::RecorderStateViolation("ssbo_range_overflow"))?;
        let seq = self.seq;
        if let Some(buf) = self.buffers.get_mut(&content_id) {
            if buf.entry.size_bytes >= len {
                buf.last_used = seq;
                return Ok(Some(buf.entry.buffer));
            }
            // Previous draw bound a shorter trimmed prefix of this same `content_id`; replace
            // with the larger prefix and defer-destroy the smaller buffer safely.
            if let Some(smaller) = self.buffers.remove(&content_id) {
                self.total_bytes = self.total_bytes.saturating_sub(smaller.entry.size_bytes);
                transient.owned_buffers.push(smaller.entry);
            }
        }
        let alloc_len = if content_id == NULL_SSBO_CONTENT_ID {
            len.max(4096)
        } else {
            len
        };
        let budget = CacheBudget::ssbos_from_device_local(ctx.handles().map_or(0, |h| {
            crate::context::sum_device_local_vram_bytes(&h.memory_properties)
        }));
        for victim in collect_lru(
            budget,
            self.total_bytes,
            alloc_len,
            self.buffers
                .iter()
                .filter(|(id, b)| {
                    **id != NULL_SSBO_CONTENT_ID
                        && (**id & (1u64 << 62)) == 0
                        && b.last_used != seq
                        && b.dirty_min >= b.dirty_max
                })
                .map(|(k, b)| (*k, b.last_used, b.entry.size_bytes)),
        ) {
            if let Some(removed) = self.buffers.remove(&victim) {
                self.total_bytes = self.total_bytes.saturating_sub(removed.entry.size_bytes);
                transient.owned_buffers.push(removed.entry);
            }
        }
        let ssbo_usage = BufUse::STORAGE_BUFFER
            .bitor(BufUse::TRANSFER_DST)
            .bitor(BufUse::VERTEX_BUFFER)
            .bitor(BufUse::INDEX_BUFFER);
        let entry = VkBufferEntry::create(ctx, alloc_len, ssbo_usage, host_flags, false)?;
        let write_res = if content_id == NULL_SSBO_CONTENT_ID {
            let zeros = vec![0u8; usize::try_from(alloc_len).unwrap_or(4096)];
            entry.write_host(ctx, &zeros)
        } else {
            entry.write_host(ctx, data)
        };
        if let Err(e) = write_res {
            entry.destroy(ctx);
            return Err(e);
        }
        let buffer = entry.buffer;
        self.total_bytes = self.total_bytes.saturating_add(alloc_len);
        self.buffers.insert(
            content_id,
            ResidentSsboBuffer {
                entry,
                shadow: None,
                dirty_min: usize::MAX,
                dirty_max: 0,
                dirty_spans: Vec::new(),
                write_gen: 0,
                puller_write_seq: 0,
                eager_history: false,
                last_used: seq,
            },
        );
        Ok(Some(buffer))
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
        self.geom_buf_cache.clear();
        self.draw_contents.clear();
        self.draw_resident_bindings.clear();
        self.total_bytes = 0;
    }
}

impl Maxwell3dVkSession {
    /// Returns `true` when at least one submitted eager SSBO readback copy is still awaiting
    /// completion or early host landing.
    #[must_use]
    pub(crate) fn has_pending_eager_readbacks(&self) -> bool {
        !self.resident_ssbos.eager_readbacks.is_empty()
    }

    /// Polls the timeline semaphore (non-blocking) and invokes `try_land(cid, puller_write_seq,
    /// diff_spans)` for any completed fresh eager SSBO readback so guest CPU reads find the bytes
    /// already landed in `HostMemory` without faulting or draining the Puller.
    pub(crate) fn drain_completed_eager_ssbo_readbacks<F>(&mut self, mut try_land: F) -> Res<()>
    where
        F: FnMut(u64, u64, &[(usize, Vec<u8>)]) -> bool,
    {
        if self.resident_ssbos.eager_readbacks.is_empty() {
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
            .filter_map(|(&cid, eager)| (eager.fence <= completed).then_some(cid))
            .collect();
        if ready_cids.is_empty() {
            return Ok(());
        }
        for cid in ready_cids {
            let Some(eager) = self.resident_ssbos.eager_readbacks.remove(&cid) else {
                continue;
            };
            let is_fresh = self.resident_ssbos.buffers.get(&cid).is_some_and(|buf| {
                buf.write_gen == eager.write_gen
                    && buf.shadow.is_some()
                    && !buf.dirty_spans.is_empty()
                    && eager.puller_write_seq > 0
            });
            if is_fresh
                && let Ok(total_usize) = usize::try_from(eager.total_bytes)
                && let Ok(live_all) = eager.staging.mapped_slice(total_usize)
                && let Some(buf) = self.resident_ssbos.buffers.get_mut(&cid)
                && let Some(ref mut shadow) = buf.shadow
            {
                if let Some(&(_, max_end, _)) = eager.spans.last()
                    && shadow.len() < max_end
                {
                    shadow.resize(max_end, 0);
                }
                let mut shifted: Vec<(usize, Vec<u8>)> = Vec::new();
                let mut spans_ok = true;
                for &(start, end, stg_off) in &eager.spans {
                    let Ok(stg_start) = usize::try_from(stg_off) else {
                        spans_ok = false;
                        break;
                    };
                    let Some(stg_end) = stg_start.checked_add(end.saturating_sub(start)) else {
                        spans_ok = false;
                        break;
                    };
                    let (Some(live), Some(shadow_slice)) =
                        (live_all.get(stg_start..stg_end), shadow.get(start..end))
                    else {
                        spans_ok = false;
                        break;
                    };
                    let diffs = diff_against_shadow(shadow_slice, live);
                    shifted.reserve(diffs.len());
                    for (rel, bytes) in diffs {
                        shifted.push((start.saturating_add(rel), bytes));
                    }
                }
                if spans_ok && try_land(cid, eager.puller_write_seq, &shifted) {
                    // Only copy the sparse changed spans into `shadow`: every untouched byte in
                    // `eager.spans` already matches `live`, avoiding 20+ MiB full-buffer memcpys.
                    for (abs_off, bytes) in &shifted {
                        if let Some(dst) =
                            shadow.get_mut(*abs_off..abs_off.saturating_add(bytes.len()))
                        {
                            dst.copy_from_slice(bytes);
                        }
                    }
                    buf.clear_dirty();
                }
            }
            if self.resident_ssbos.eager_staging_pool.len() < MAX_EAGER_STAGING_POOL {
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
        let stale_cids: Vec<u64> = self
            .resident_ssbos
            .eager_readbacks
            .iter()
            .filter_map(|(&cid, eager)| {
                let stale = self.resident_ssbos.buffers.get(&cid).is_none_or(|buf| {
                    buf.write_gen != eager.write_gen || buf.dirty_min >= buf.dirty_max
                });
                (eager.fence <= completed_fence && stale).then_some(cid)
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
            .bitor(shaders)
            .bitor(Stg::COMPUTE_SHADER)
            .bitor(Stg::TRANSFER);
        // SAFETY: `cb` is recording outside any render pass.
        unsafe {
            dev.cmd_pipeline_barrier(
                cb,
                readers,
                shaders,
                vk::DependencyFlags::empty(),
                &[],
                &[],
                &[],
            );
        }
    }

    /// Stages updates of resident buffers and records their copies in the same step.
    ///
    /// The staged bytes live in the upload ring of the batch being recorded, and that ring starts
    /// over once the batch completes. A submission between staging and recording would leave the
    /// copies in a later batch, reading a ring that other uploads may already have overwritten.
    pub(super) fn upload_resident_ssbos(&mut self, updates: &[ResidentSsboUpdate]) -> Res<()> {
        if updates.is_empty() {
            return Ok(());
        }
        let cb = self.acquire_batched_command_buffer()?;
        let mut copies = std::mem::take(&mut self.resident_ssbos.copy_scratch);
        copies.clear();
        let ctx = self.context.as_ref().ok_or_else(finished_err)?;
        let ring = ensure_upload_ring(&mut self.upload_ring, ctx)?;
        // The batch that records the copies also keeps their sources and the replaced buffers.
        let applied = self.resident_ssbos.apply_updates_into(
            ctx,
            ring,
            Mpf::HOST_VISIBLE.bitor(Mpf::HOST_COHERENT),
            updates,
            &mut self.pending_transient,
            &mut copies,
        );
        // Copies listed before a failure fill buffers that later draws already count as uploaded.
        if !copies.is_empty() {
            let (_, dev) = dev_handles(ctx)?;
            let dev = dev.clone();
            self.end_active_render_pass(&dev, cb);
            Self::record_ssbo_patch_copies(
                &dev,
                cb,
                &copies,
                graphics_shader_stages(&self.device_limits),
            );
        }
        copies.clear();
        self.resident_ssbos.copy_scratch = copies;
        applied
    }

    fn record_ssbo_patch_copies(
        dev: &ash::Device,
        cb: vk::CommandBuffer,
        copies: &[SsboPatchCopy],
        graphics_stages: Stg,
    ) {
        let mut patched_bufs: Vec<vk::Buffer> = Vec::with_capacity(copies.len());
        for c in copies {
            if !patched_bufs.contains(&c.dst_buf) {
                patched_bufs.push(c.dst_buf);
            }
        }
        let user_stages = Stg::VERTEX_INPUT
            .bitor(graphics_stages)
            .bitor(Stg::COMPUTE_SHADER)
            .bitor(Stg::TRANSFER);
        let user_access = Acc::SHADER_READ
            .bitor(Acc::SHADER_WRITE)
            .bitor(Acc::UNIFORM_READ)
            .bitor(Acc::VERTEX_ATTRIBUTE_READ)
            .bitor(Acc::INDEX_READ)
            .bitor(Acc::TRANSFER_READ)
            .bitor(Acc::TRANSFER_WRITE);
        let barrier = |src_stage, src_access, dst_stage, dst_access| {
            let bars: Vec<vk::BufferMemoryBarrier<'_>> = patched_bufs
                .iter()
                .map(|&buf| {
                    vk::BufferMemoryBarrier::default()
                        .src_access_mask(src_access)
                        .dst_access_mask(dst_access)
                        .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                        .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                        .buffer(buf)
                        .offset(0)
                        .size(vk::WHOLE_SIZE)
                })
                .collect();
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
        };
        barrier(user_stages, user_access, Stg::TRANSFER, Acc::TRANSFER_WRITE);
        let mut first_unordered = 0;
        for (i, c) in copies.iter().enumerate() {
            // One list may carry several writes of the guest to the same bytes; the last one wins.
            if overwrites_unordered_copy(copies, first_unordered, i) {
                barrier(
                    Stg::TRANSFER,
                    Acc::TRANSFER_WRITE,
                    Stg::TRANSFER,
                    Acc::TRANSFER_WRITE,
                );
                first_unordered = i;
            }
            let region = [vk::BufferCopy {
                src_offset: c.src_off,
                dst_offset: c.dst_off,
                size: c.size,
            }];
            // SAFETY: `src_buf` and `dst_buf` are live and ranges are bounds-checked.
            unsafe { dev.cmd_copy_buffer(cb, c.src_buf, c.dst_buf, &region) };
        }
        barrier(Stg::TRANSFER, Acc::TRANSFER_WRITE, user_stages, user_access);
    }

    #[expect(
        clippy::too_many_lines,
        reason = "covers the eager and the flushing readback paths"
    )]
    pub(crate) fn readback_dirty_resident_ssbos(
        &mut self,
        filter_ids: Option<&[u64]>,
    ) -> Res<Vec<SsboReadback>> {
        let (jobs, total_bytes) = self.resident_ssbos.collect_dirty_copy_jobs(filter_ids);
        if jobs.is_empty() || total_bytes == 0 {
            return Ok(Vec::new());
        }
        // Fast path: if every requested dirty SSBO already has a fresh eager DMA copy submitted
        // for the exact current `write_gen`, wait only for that copy's fence (no batch flush or
        // `wait_all_in_flight_batches`).
        let all_covered_by_eager = jobs.iter().all(|&(cid, ..)| {
            self.resident_ssbos
                .eager_readbacks
                .get(&cid)
                .is_some_and(|e| {
                    self.resident_ssbos
                        .buffers
                        .get(&cid)
                        .is_some_and(|b| b.shadow.is_some() && e.write_gen == b.write_gen)
                })
        });
        if all_covered_by_eager {
            let mut taken: Vec<(u64, PendingEagerSsboReadback)> = Vec::with_capacity(jobs.len());
            let mut max_fence = 0u64;
            for &(cid, ..) in &jobs {
                if let Some(eager) = self.resident_ssbos.eager_readbacks.remove(&cid) {
                    max_fence = max_fence.max(eager.fence);
                    taken.push((cid, eager));
                }
            }
            {
                let ctx = self.context.as_ref().ok_or_else(finished_err)?;
                let (h, dev) = dev_handles(ctx)?;
                // SAFETY: `h.timeline_semaphore` is live for the lifetime of `ctx`.
                let completed =
                    unsafe { dev.get_semaphore_counter_value(h.timeline_semaphore) }.unwrap_or(0);
                if completed < max_fence {
                    let t0 = Instant::now();
                    wait_timeline_semaphore_raw(
                        dev,
                        h.timeline_semaphore,
                        GpuFenceSeq::new(max_fence),
                    )
                    .map_err(|e| vk_err("vkWaitSemaphores", e))?;
                    Vk3dPerfAtomics::add_ns(&self.perf.vk_submit_wait_ns, t0);
                }
            }
            let mut out = Vec::with_capacity(taken.len());
            for (cid, eager) in taken {
                let total_usize = usize::try_from(eager.total_bytes)
                    .map_err(|_| E::RecorderStateViolation("ssbo_range_overflow"))?;
                if let Some(buf) = self.resident_ssbos.buffers.get_mut(&cid) {
                    buf.clear_dirty();
                    if let Some(ref mut shadow) = buf.shadow {
                        if let Some(&(_, max_end, _)) = eager.spans.last()
                            && shadow.len() < max_end
                        {
                            shadow.resize(max_end, 0);
                        }
                        let live_all = eager.staging.mapped_slice(total_usize)?;
                        let mut shifted: Vec<(usize, Vec<u8>)> = Vec::new();
                        for &(start, end, stg_off) in &eager.spans {
                            let stg_start = usize::try_from(stg_off)
                                .map_err(|_| E::RecorderStateViolation("ssbo_range_overflow"))?;
                            let stg_end = stg_start
                                .checked_add(end.saturating_sub(start))
                                .ok_or(E::RecorderStateViolation("ssbo_range_overflow"))?;
                            let live = live_all
                                .get(stg_start..stg_end)
                                .ok_or(E::RecorderStateViolation("ssbo_range_overflow"))?;
                            let Some(shadow_slice) = shadow.get_mut(start..end) else {
                                return Err(E::RecorderStateViolation("ssbo_range_overflow"));
                            };
                            let spans = diff_and_update_shadow(shadow_slice, live);
                            shifted.reserve(spans.len());
                            for (rel, bytes) in spans {
                                shifted.push((start.saturating_add(rel), bytes));
                            }
                        }
                        out.push((cid, shifted));
                    }
                }
                if self.resident_ssbos.eager_staging_pool.len() < MAX_EAGER_STAGING_POOL {
                    self.resident_ssbos.eager_staging_pool.push(eager.staging);
                } else if let Some(ctx) = self.context.as_ref() {
                    eager.staging.destroy(ctx);
                }
            }
            return Ok(out);
        }
        // Fallback: retire any stale eager staging buffers covering `jobs` after the sync wait.
        for &(cid, ..) in &jobs {
            if let Some(stale) = self.resident_ssbos.eager_readbacks.remove(&cid) {
                self.pending_transient.owned_buffers.push(stale.staging);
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
            let pre_bar = vk::MemoryBarrier::default()
                .src_access_mask(Acc::SHADER_WRITE)
                .dst_access_mask(Acc::TRANSFER_READ);
            // SAFETY: `cb` is recording outside any render pass.
            unsafe {
                dev.cmd_pipeline_barrier(
                    cb,
                    Stg::COMPUTE_SHADER.bitor(graphics_shader_stages(&self.device_limits)),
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
        let skip_eager = match filter_ids {
            Some(ids) => EagerSkip::Ids(ids),
            None => EagerSkip::All,
        };
        let target_fence = self
            .submit_pending_batch_async_inner(skip_eager)?
            .or_else(|| self.in_flight_batches.back().map(|b| b.fence));
        if let Some(fence) = target_fence {
            {
                let ctx = self.context.as_ref().ok_or_else(finished_err)?;
                let (h, dev) = dev_handles(ctx)?;
                let t0 = Instant::now();
                wait_timeline_semaphore_raw(dev, h.timeline_semaphore, fence)
                    .map_err(|e| vk_err("vkWaitSemaphores", e))?;
                Vk3dPerfAtomics::add_ns(&self.perf.vk_submit_wait_ns, t0);
            }
            self.recycle_completed_in_flight_batches(false)?;
        }
        self.resident_ssbos
            .diff_dirty_from_staging(&jobs, total_bytes)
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
        let cid_b = GEOM_CONTENT_ID_BIT | 0x0040; // collides with cid_a in slot_idx (both map to 1)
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
