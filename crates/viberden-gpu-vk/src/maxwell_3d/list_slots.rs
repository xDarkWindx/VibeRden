//! Device-local Vulkan indirect-argument slot buffer for SL-5 GPU-written command lists.
//!
//! Each of the `4096` slots occupies `64` bytes (256 KiB total `DEVICE_LOCAL` buffer) with
//! disjoint sub-regions so compute `DispatchIndirect`, 3D `DrawIndirect`, and mesh
//! `DrawMeshTasksIndirectEXT` never clobber one another's zeroed upper 16-bit halves:
//! - `[0..12)`: raw 32-bit words `[w0, w1, w2]` (used for rare CPU readback & `LandListWord`).
//! - `[16..28)`: `VkDispatchIndirectCommand { x = w0, y = w1 & 0xFFFF, z = w2 & 0xFFFF }`.
//! - `[32..48)`: `VkDrawIndirectCommand { vertexCount = w[count], instanceCount = 1, firstVertex = w[first], firstInstance = 0 }`.
//! - `[48..60)`: `VkDrawMeshTasksIndirectCommandEXT { groupCountX = w[count], groupCountY = 1, groupCountZ = 1 }`.
//!
//! Verified against `Vibeden/src/video_core/renderer_vulkan/vk_list_slots.cpp`.

use std::ops::BitOr;

use ash::vk;
use ash::vk::{
    AccessFlags as Acc, BufferUsageFlags as BufUse, MemoryPropertyFlags as Mpf,
    PipelineStageFlags as Stg,
};
use viberden_gpu_core::maxwell::list_indirect::{
    COMPUTE_SLOT_WORDS, DRAW_CALL_WORDS, INDEXED_DRAW_CALL_WORDS, ListDrawWords, SLOT_COUNT,
    SLOT_WORDS,
};

use super::requests::ResidentSsboUpdate;
use super::ssbos::EarlyCopy;
use super::{Maxwell3dVkSession, Res, finished_err};
use crate::resources::{VkBufferEntry, dev_handles};
use crate::{VkBackendError as E, VkHeadlessContext};

/// Stride in bytes of one slot in [`ListSlotBuffer`] (cache-line aligned, disjoint sub-regions):
/// - `[0..20)`: raw 5 words (`VkDrawIndexedIndirectCommand` when `count == 5`, readback, `LandListWord`)
/// - `[20..32)`: `VkDispatchIndirectCommand` (`x, y & 0xFFFF, z & 0xFFFF`)
/// - `[32..48)`: `VkDrawIndirectCommand` (`vertexCount, 1, firstVertex, 0`)
/// - `[48..60)`: `VkDrawMeshTasksIndirectCommandEXT` (`groupCountX, 1, 1`)
pub(super) const SLOT_BYTES: u64 = 64;
const RAW_WORD_BYTES: u64 = (SLOT_WORDS as u64) * 4;
const DISPATCH_OFFSET: u64 = 20;
const DRAW_OFFSET: u64 = 32;
const MESH_DRAW_OFFSET: u64 = 48;
const READBACK_CHUNK_SLOTS: usize = 16;
/// Extra physical renaming slots appended to `ListSlotBuffer` (`SLOT_COUNT..SLOT_COUNT+1024`)
/// so non-indexed indirect `snapshot_list_words` calls whose source SSBO was not written earlier
/// in `pending_cb` can hoist their copies/fills onto `pending_upload_cb` without breaking the
/// active Vulkan render pass or overwriting earlier draws' indirect slots.
const UPLOAD_RING_SLOTS: u32 = 1024;
const TOTAL_PHYS_SLOTS: u32 = SLOT_COUNT + UPLOAD_RING_SLOTS;

/// Source payload for [`Maxwell3dVkSession::snapshot_list_words`].
pub(crate) enum ListSnapshotSrc {
    /// GPU-to-GPU copy from a live resident SSBO buffer (`content_id`, byte `offset`).
    ResidentSsbo { content_id: u64, offset: u64 },
    /// Fallback CPU-read words (when the entry was already landed or CPU-written).
    InlineWords([u32; SLOT_WORDS as usize]),
}

/// CPU-resident payload for [`ListSnapshotSrc::InlineWords`] slots. Keeping CPU-known indirect
/// words on the host avoids ending the active Vulkan render pass, issuing 2 full pipeline barriers,
/// and recording up to 11 `vkCmdFillBuffer` calls per draw, and lets draws/dispatches emit direct
/// `vkCmdDraw*`/`vkCmdDispatch` calls right inside the open render pass (major TBDR & CPU win).
#[derive(Clone, Copy)]
struct InlineListSlot {
    raw: [u32; SLOT_WORDS as usize],
    count: u8,
    draw_words: Option<ListDrawWords>,
}

/// Device-local Vulkan buffer storing indirect dispatch/draw arguments for carried SL-5 slots.
#[derive(Default)]
pub(super) struct ListSlotBuffer {
    buffer: Option<VkBufferEntry>,
    readback: Option<VkBufferEntry>,
    /// Direct zero-copy resident-SSBO bindings `(content_id, vk_buf, offset)` for 5-word
    /// `DrawElementsIndirect` slots whose arguments already live in a `VkDrawIndexedIndirectCommand`-
    /// compatible resident SSBO. Avoids ending the active render pass and copying 20 bytes per draw!
    direct_indexed: Vec<Option<(u64, vk::Buffer, u64)>>,
    /// Compact list of slot indices currently populated in `direct_indexed` (typically 0 or 1).
    direct_indexed_slots: Vec<u32>,
    /// CPU-resident `InlineWords` slots kept off GPU until a rare GPU-only consumer needs them.
    inline_slots: Vec<Option<InlineListSlot>>,
    /// Logical slot (`0..SLOT_COUNT`) -> physical slot (`0..TOTAL_PHYS_SLOTS`). Empty means
    /// identity mapping (`phys == logical`).
    slot_phys: Vec<u32>,
    /// For each ring slot `r` in `0..UPLOAD_RING_SLOTS`, which logical slot currently points to
    /// `SLOT_COUNT + r`, or `u32::MAX` if no live logical slot references it.
    ring_owner_logical: Vec<u32>,
    /// Batch generation when ring slot `r` was last written or retired; prevents reusing a ring
    /// slot on `upload_cb` while commands already recorded in `pending_cb` of the same batch may
    /// still read it.
    ring_last_batch: Vec<u64>,
    upload_ring_cursor: u32,
    batch_gen: u64,
    upload_cb_has_src_barrier: bool,
}

fn barrier_before_write(
    dev: &ash::Device,
    cb: vk::CommandBuffer,
    src: Option<(vk::Buffer, u64, u64)>,
    dst: vk::Buffer,
    dst_offset: u64,
    dst_size: u64,
) {
    let from = src.map(|(src_buf, src_off, src_size)| {
        vk::BufferMemoryBarrier::default()
            .src_access_mask(Acc::MEMORY_WRITE)
            .dst_access_mask(Acc::TRANSFER_READ)
            .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .buffer(src_buf)
            .offset(src_off)
            .size(src_size)
    });
    let to = vk::BufferMemoryBarrier::default()
        .src_access_mask(
            Acc::INDIRECT_COMMAND_READ
                .bitor(Acc::SHADER_READ)
                .bitor(Acc::TRANSFER_READ)
                .bitor(Acc::TRANSFER_WRITE),
        )
        .dst_access_mask(Acc::TRANSFER_WRITE)
        .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
        .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
        .buffer(dst)
        .offset(dst_offset)
        .size(dst_size);
    let both = [from.unwrap_or_default(), to];
    let barriers: &[vk::BufferMemoryBarrier<'_>] = if from.is_some() {
        &both
    } else {
        std::slice::from_ref(&to)
    };
    let src_stage = if src.is_some() {
        Stg::ALL_GRAPHICS
            .bitor(Stg::COMPUTE_SHADER)
            .bitor(Stg::TRANSFER)
            .bitor(Stg::DRAW_INDIRECT)
    } else {
        Stg::DRAW_INDIRECT
            .bitor(Stg::COMPUTE_SHADER)
            .bitor(Stg::TRANSFER)
    };
    // SAFETY: `cb` is recording outside any render pass; buffer handles and ranges are valid.
    unsafe {
        dev.cmd_pipeline_barrier(
            cb,
            src_stage,
            Stg::TRANSFER,
            vk::DependencyFlags::empty(),
            &[],
            barriers,
            &[],
        );
    }
}

fn barrier_after_write(
    dev: &ash::Device,
    cb: vk::CommandBuffer,
    dst: vk::Buffer,
    dst_offset: u64,
    dst_size: u64,
) {
    let barrier = vk::BufferMemoryBarrier::default()
        .src_access_mask(Acc::TRANSFER_WRITE)
        .dst_access_mask(
            Acc::INDIRECT_COMMAND_READ
                .bitor(Acc::SHADER_READ)
                .bitor(Acc::TRANSFER_READ),
        )
        .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
        .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
        .buffer(dst)
        .offset(dst_offset)
        .size(dst_size);
    // SAFETY: `cb` is recording outside any render pass; `dst` covers `[dst_offset..+dst_size]`.
    unsafe {
        dev.cmd_pipeline_barrier(
            cb,
            Stg::TRANSFER,
            Stg::DRAW_INDIRECT
                .bitor(Stg::COMPUTE_SHADER)
                .bitor(Stg::TRANSFER),
            vk::DependencyFlags::empty(),
            &[],
            std::slice::from_ref(&barrier),
            &[],
        );
    }
}

impl ListSlotBuffer {
    fn ensure_buffer(
        &mut self,
        ctx: &VkHeadlessContext,
        dev: &ash::Device,
        cb: vk::CommandBuffer,
    ) -> Res<vk::Buffer> {
        if let Some(ref entry) = self.buffer {
            return Ok(entry.buffer);
        }
        let total_size = u64::from(TOTAL_PHYS_SLOTS).saturating_mul(SLOT_BYTES);
        let usage = BufUse::TRANSFER_SRC
            .bitor(BufUse::TRANSFER_DST)
            .bitor(BufUse::INDIRECT_BUFFER);
        let entry = VkBufferEntry::create(ctx, total_size, usage, Mpf::DEVICE_LOCAL, true)?;
        let buf = entry.buffer;
        // Zero-fill once so upper 16-bit halves of `DISPATCH_OFFSET + {4, 8}` stay 0 forever.
        // SAFETY: `cb` is recording outside any render pass; `buf` is 4-byte aligned and valid.
        unsafe { dev.cmd_fill_buffer(cb, buf, 0, vk::WHOLE_SIZE, 0) };
        barrier_after_write(dev, cb, buf, 0, vk::WHOLE_SIZE);
        self.buffer = Some(entry);
        Ok(buf)
    }

    #[inline]
    pub(super) fn on_batch_submit(&mut self) {
        self.batch_gen = self.batch_gen.wrapping_add(1);
        self.upload_cb_has_src_barrier = false;
    }

    #[inline]
    fn phys_slot(&self, slot: u32) -> u32 {
        self.slot_phys.get(slot as usize).copied().unwrap_or(slot)
    }

    /// Retires any physical ring slot currently owned by logical `slot` (marking it busy until the
    /// next batch so earlier draws in `pending_cb` can finish reading it) and maps `slot` back to
    /// its home physical slot `slot`.
    #[inline]
    fn reset_slot_to_home(&mut self, slot: u32) {
        let Some(cur) = self.slot_phys.get_mut(slot as usize) else {
            return;
        };
        let old_phys = *cur;
        if old_phys != slot {
            *cur = slot;
            if let Some(ring_idx) = old_phys.checked_sub(SLOT_COUNT)
                && let Some(owner) = self.ring_owner_logical.get_mut(ring_idx as usize)
                && *owner == slot
            {
                *owner = u32::MAX;
                if let Some(b) = self.ring_last_batch.get_mut(ring_idx as usize) {
                    *b = self.batch_gen;
                }
            }
        }
    }

    /// Allocates a free physical ring slot (`SLOT_COUNT..TOTAL_PHYS_SLOTS`) for `slot` on
    /// `upload_cb`. Returns `None` if all ring slots are live or already used in this batch.
    fn alloc_upload_ring_slot(&mut self, slot: u32) -> Option<u32> {
        if slot >= SLOT_COUNT {
            return None;
        }
        if self.slot_phys.is_empty() {
            self.slot_phys.extend(0..SLOT_COUNT);
            self.ring_owner_logical
                .resize(UPLOAD_RING_SLOTS as usize, u32::MAX);
            self.ring_last_batch.resize(UPLOAD_RING_SLOTS as usize, u64::MAX);
        }
        let cur_batch = self.batch_gen;
        let len = UPLOAD_RING_SLOTS;
        let mut chosen: Option<u32> = None;
        for step in 0..len {
            let r = (self.upload_ring_cursor.wrapping_add(step)) % len;
            let r_u = r as usize;
            if self.ring_owner_logical.get(r_u).copied() == Some(u32::MAX)
                && self.ring_last_batch.get(r_u).copied() != Some(cur_batch)
            {
                chosen = Some(r);
                self.upload_ring_cursor = r.wrapping_add(1) % len;
                break;
            }
        }
        let r = chosen?;
        // Release any prior ring slot held by `slot` (kept busy for the rest of this batch).
        self.reset_slot_to_home(slot);
        let phys = SLOT_COUNT.saturating_add(r);
        if let Some(cell) = self.slot_phys.get_mut(slot as usize) {
            *cell = phys;
        }
        if let Some(owner) = self.ring_owner_logical.get_mut(r as usize) {
            *owner = slot;
        }
        if let Some(b) = self.ring_last_batch.get_mut(r as usize) {
            *b = cur_batch;
        }
        Some(phys)
    }

    pub(super) fn dispatch_arguments(&self, slot: u32) -> Option<(vk::Buffer, u64)> {
        if slot >= SLOT_COUNT {
            return None;
        }
        let buf = self.buffer.as_ref()?.buffer;
        Some((
            buf,
            u64::from(self.phys_slot(slot))
                .saturating_mul(SLOT_BYTES)
                .saturating_add(DISPATCH_OFFSET),
        ))
    }

    pub(super) fn draw_arguments(&self, slot: u32) -> Option<(vk::Buffer, u64)> {
        if slot >= SLOT_COUNT {
            return None;
        }
        let buf = self.buffer.as_ref()?.buffer;
        Some((
            buf,
            u64::from(self.phys_slot(slot))
                .saturating_mul(SLOT_BYTES)
                .saturating_add(DRAW_OFFSET),
        ))
    }

    #[inline]
    pub(super) fn has_direct_indexed(&self) -> bool {
        !self.direct_indexed_slots.is_empty()
    }

    #[inline]
    pub(super) fn direct_indexed_content_id(&self, slot: u32) -> Option<u64> {
        self.direct_indexed
            .get(slot as usize)
            .and_then(|entry| *entry)
            .map(|(cid, _, _)| cid)
    }

    #[inline]
    pub(super) fn direct_indexed_buf_range(&self, slot: u32) -> Option<(u64, vk::Buffer, u64)> {
        self.direct_indexed
            .get(slot as usize)
            .and_then(|entry| *entry)
    }

    #[inline]
    pub(super) fn set_direct_indexed(
        &mut self,
        slot: u32,
        content_id: u64,
        buf: vk::Buffer,
        offset: u64,
    ) {
        if slot >= SLOT_COUNT {
            return;
        }
        let idx = slot as usize;
        if self.direct_indexed.is_empty() {
            self.direct_indexed.resize(SLOT_COUNT as usize, None);
        }
        if let Some(cell) = self.direct_indexed.get_mut(idx) {
            if cell.is_none() {
                self.direct_indexed_slots.push(slot);
            }
            *cell = Some((content_id, buf, offset));
        }
    }

    #[inline]
    pub(super) fn clear_direct_indexed(&mut self, slot: u32) {
        if self.direct_indexed_slots.is_empty() || slot >= SLOT_COUNT {
            return;
        }
        if let Some(cell) = self.direct_indexed.get_mut(slot as usize)
            && cell.take().is_some()
            && let Some(pos) = self.direct_indexed_slots.iter().position(|&s| s == slot)
        {
            self.direct_indexed_slots.swap_remove(pos);
        }
    }

    pub(super) fn indexed_draw_arguments(&self, slot: u32) -> Option<(vk::Buffer, u64)> {
        if slot >= SLOT_COUNT {
            return None;
        }
        if let Some(&Some((_, buf, off))) = self.direct_indexed.get(slot as usize) {
            return Some((buf, off));
        }
        let buf = self.buffer.as_ref()?.buffer;
        Some((buf, u64::from(self.phys_slot(slot)).saturating_mul(SLOT_BYTES)))
    }

    pub(super) fn mesh_draw_arguments(&self, slot: u32) -> Option<(vk::Buffer, u64)> {
        if slot >= SLOT_COUNT {
            return None;
        }
        let buf = self.buffer.as_ref()?.buffer;
        Some((
            buf,
            u64::from(self.phys_slot(slot))
                .saturating_mul(SLOT_BYTES)
                .saturating_add(MESH_DRAW_OFFSET),
        ))
    }

    #[inline]
    pub(super) fn set_inline(
        &mut self,
        slot: u32,
        raw: [u32; SLOT_WORDS as usize],
        count: u8,
        draw_words: Option<ListDrawWords>,
    ) {
        if slot >= SLOT_COUNT {
            return;
        }
        if self.inline_slots.is_empty() {
            self.inline_slots.resize(SLOT_COUNT as usize, None);
        }
        if let Some(cell) = self.inline_slots.get_mut(slot as usize) {
            *cell = Some(InlineListSlot {
                raw,
                count,
                draw_words,
            });
        }
    }

    #[inline]
    pub(super) fn clear_inline(&mut self, slot: u32) {
        if let Some(cell) = self.inline_slots.get_mut(slot as usize) {
            *cell = None;
        }
    }

    #[inline]
    pub(super) fn is_inline(&self, slot: u32) -> bool {
        self.inline_slots
            .get(slot as usize)
            .is_some_and(Option::is_some)
    }

    #[inline]
    fn inline_slot(&self, slot: u32) -> Option<InlineListSlot> {
        self.inline_slots.get(slot as usize).and_then(|s| *s)
    }

    #[inline]
    pub(super) fn inline_dispatch_args(&self, slot: u32) -> Option<(u32, u32, u32)> {
        let inl = self.inline_slot(slot)?;
        if u32::from(inl.count) == COMPUTE_SLOT_WORDS {
            Some((inl.raw[0], inl.raw[1] & 0xFFFF, inl.raw[2] & 0xFFFF))
        } else {
            None
        }
    }

    #[inline]
    pub(super) fn inline_draw_args(&self, slot: u32) -> Option<(u32, u32, u32, u32)> {
        let inl = self.inline_slot(slot)?;
        let dw = inl.draw_words?;
        let word = |at: u8| inl.raw.get(usize::from(at & 1)).copied().unwrap_or(0);
        let [vc, fv] = [dw.count, dw.first].map(word);
        Some((vc, 1, fv, 0))
    }

    #[inline]
    pub(super) fn inline_mesh_draw_args(&self, slot: u32) -> Option<(u32, u32, u32)> {
        let inl = self.inline_slot(slot)?;
        let dw = inl.draw_words?;
        let vc = inl.raw.get(usize::from(dw.count & 1)).copied().unwrap_or(0);
        Some((vc, 1, 1))
    }

    #[inline]
    pub(super) fn inline_indexed_draw_args(&self, slot: u32) -> Option<(u32, u32, u32, i32, u32)> {
        let inl = self.inline_slot(slot)?;
        Some((
            inl.raw[0],
            inl.raw[1],
            inl.raw[2],
            inl.raw[3].cast_signed(),
            inl.raw[4],
        ))
    }

    pub(super) fn destroy(&mut self, ctx: &VkHeadlessContext) {
        self.direct_indexed.clear();
        self.direct_indexed_slots.clear();
        self.inline_slots.clear();
        self.slot_phys.clear();
        self.ring_owner_logical.clear();
        self.ring_last_batch.clear();
        self.upload_ring_cursor = 0;
        self.upload_cb_has_src_barrier = false;
        if let Some(entry) = self.buffer.take() {
            entry.destroy(ctx);
        }
        if let Some(entry) = self.readback.take() {
            entry.destroy(ctx);
        }
    }
}

impl Maxwell3dVkSession {
    /// Materializes only those direct resident-SSBO indirect slots whose exact 20-byte range
    /// `[slot_off, slot_off + 20)` is actually evicted, replaced, or overwritten by `updates`.
    /// Avoids breaking the active render pass when an unrelated slice of a shared 16 MiB buffer
    /// is patched.
    pub(super) fn materialize_direct_list_slots_overlapping_updates(
        &mut self,
        updates: &[ResidentSsboUpdate],
    ) -> Res<()> {
        if self.list_slots.direct_indexed_slots.is_empty() || updates.is_empty() {
            return Ok(());
        }
        let word_bytes = u64::from(INDEXED_DRAW_CALL_WORDS).saturating_mul(4);
        let mut to_copy: Vec<(u32, vk::Buffer, u64)> = Vec::new();
        for &slot in &self.list_slots.direct_indexed_slots {
            let Some(&Some((cid, buf, off))) = self.list_slots.direct_indexed.get(slot as usize)
            else {
                continue;
            };
            let slot_end = off.saturating_add(word_bytes);
            let overlaps = updates.iter().any(|upd| match upd {
                ResidentSsboUpdate::Evict { content_id }
                | ResidentSsboUpdate::Upload { content_id, .. } => *content_id == cid,
                ResidentSsboUpdate::Patch {
                    content_id,
                    patches,
                    ..
                } => {
                    *content_id == cid
                        && patches.iter().any(|(poff, bytes)| {
                            let pend = poff.saturating_add(bytes.len() as u64);
                            *poff < slot_end && off < pend
                        })
                }
                ResidentSsboUpdate::PatchPacked {
                    content_id, spans, ..
                } => {
                    *content_id == cid
                        && spans.iter().any(|&(poff, _, plen)| {
                            let pend = poff.saturating_add(u64::from(plen));
                            poff < slot_end && off < pend
                        })
                }
            });
            if overlaps {
                to_copy.push((slot, buf, off));
            }
        }
        if to_copy.is_empty() {
            return Ok(());
        }
        self.materialize_direct_list_slots_copy(&to_copy)
    }

    /// Materializes any live direct resident-SSBO indirect slots matching `filter_content_id`
    /// (or all live direct slots when `None`), skipping `except_slot`, by copying their 20-byte
    /// payload into `list_slots.buffer` before the backing SSBO is mutated, evicted, or read back.
    pub(super) fn materialize_direct_list_slots_except(
        &mut self,
        filter_content_id: Option<u64>,
        except_slot: Option<u32>,
    ) -> Res<()> {
        if self.list_slots.direct_indexed_slots.is_empty() {
            return Ok(());
        }
        let mut to_copy: Vec<(u32, vk::Buffer, u64)> = Vec::new();
        for &slot in &self.list_slots.direct_indexed_slots {
            if except_slot == Some(slot) {
                continue;
            }
            if let Some(&Some((cid, buf, off))) = self.list_slots.direct_indexed.get(slot as usize)
                && filter_content_id.is_none_or(|want| want == cid)
            {
                to_copy.push((slot, buf, off));
            }
        }
        if to_copy.is_empty() {
            return Ok(());
        }
        self.materialize_direct_list_slots_copy(&to_copy)
    }

    fn materialize_direct_list_slots_copy(&mut self, to_copy: &[(u32, vk::Buffer, u64)]) -> Res<()> {
        let cb = self.acquire_batched_command_buffer()?;
        let dev = {
            let ctx = self.context.as_ref().ok_or_else(finished_err)?;
            let (_, dev) = dev_handles(ctx)?;
            dev.clone()
        };
        if self.active_render_pass.is_some() {
            super::resident_draw::record_rp_end_cause(2);
        }
        self.end_active_render_pass(&dev, cb);
        self.flush_pending_cp_barriers_all(&dev, cb);
        let dst = {
            let ctx = self.context.as_ref().ok_or_else(finished_err)?;
            self.list_slots.ensure_buffer(ctx, &dev, cb)?
        };
        let word_bytes = u64::from(INDEXED_DRAW_CALL_WORDS).saturating_mul(4);
        for &(slot, src_buf, src_off) in to_copy {
            self.list_slots.reset_slot_to_home(slot);
            self.resident_ssbos
                .note_main_buf_range(src_buf, src_off, src_off.saturating_add(word_bytes));
            let base = u64::from(slot).saturating_mul(SLOT_BYTES);
            barrier_before_write(
                &dev,
                cb,
                Some((src_buf, src_off, word_bytes)),
                dst,
                base,
                SLOT_BYTES,
            );
            let region = [vk::BufferCopy {
                src_offset: src_off,
                dst_offset: base,
                size: word_bytes,
            }];
            // SAFETY: `cb` is outside any render pass; `src_buf` and `dst` ranges are validated.
            unsafe { dev.cmd_copy_buffer(cb, src_buf, dst, &region) };
            barrier_after_write(&dev, cb, dst, base, SLOT_BYTES);
            self.list_slots.clear_direct_indexed(slot);
        }
        self.pending_ops = self.pending_ops.saturating_add(1);
        Ok(())
    }

    /// Materializes a single CPU-resident `InlineWords` slot into `list_slots.buffer` when a rare
    /// GPU-only path (e.g. `indirect_ubo_patch` or unaligned `LandListWordsAsync`) needs a VkBuffer.
    pub(super) fn materialize_inline_list_slot(&mut self, slot: u32) -> Res<()> {
        let Some(inl) = self.list_slots.inline_slot(slot) else {
            return Ok(());
        };
        self.list_slots.clear_inline(slot);
        self.list_slots.reset_slot_to_home(slot);
        let cb = self.acquire_batched_command_buffer()?;
        let dev = {
            let ctx = self.context.as_ref().ok_or_else(finished_err)?;
            let (_, dev) = dev_handles(ctx)?;
            dev.clone()
        };
        if self.active_render_pass.is_some() {
            super::resident_draw::record_rp_end_cause(2);
        }
        self.end_active_render_pass(&dev, cb);
        self.flush_pending_cp_barriers_all(&dev, cb);
        let dst = {
            let ctx = self.context.as_ref().ok_or_else(finished_err)?;
            self.list_slots.ensure_buffer(ctx, &dev, cb)?
        };
        let base = u64::from(slot).saturating_mul(SLOT_BYTES);
        let mut slot_bytes = [0_u8; SLOT_BYTES as usize];
        let mut write_u32 = |off: usize, val: u32| {
            if let Some(d) = slot_bytes.get_mut(off..off.saturating_add(4)) {
                d.copy_from_slice(&val.to_le_bytes());
            }
        };
        for (i, &w) in inl.raw.iter().take(usize::from(inl.count)).enumerate() {
            write_u32(i.saturating_mul(4), w);
        }
        if let Some(dw) = inl.draw_words {
            let word = |at: u8| inl.raw.get(usize::from(at & 1)).copied().unwrap_or(0);
            let [vc, fv] = [dw.count, dw.first].map(word);
            write_u32(DRAW_OFFSET as usize, vc);
            write_u32((DRAW_OFFSET + 4) as usize, 1);
            write_u32((DRAW_OFFSET + 8) as usize, fv);
            write_u32((DRAW_OFFSET + 12) as usize, 0);
            write_u32(MESH_DRAW_OFFSET as usize, vc);
            write_u32((MESH_DRAW_OFFSET + 4) as usize, 1);
            write_u32((MESH_DRAW_OFFSET + 8) as usize, 1);
        } else if u32::from(inl.count) == COMPUTE_SLOT_WORDS {
            write_u32(DISPATCH_OFFSET as usize, inl.raw[0]);
            write_u32((DISPATCH_OFFSET + 4) as usize, inl.raw[1] & 0xFFFF);
            write_u32((DISPATCH_OFFSET + 8) as usize, inl.raw[2] & 0xFFFF);
        }
        barrier_before_write(&dev, cb, None, dst, base, SLOT_BYTES);
        // SAFETY: `cb` is outside any render pass; `base` and `slot_bytes` (64B) are 4B-aligned.
        unsafe { dev.cmd_update_buffer(cb, dst, base, &slot_bytes) };
        barrier_after_write(&dev, cb, dst, base, SLOT_BYTES);
        self.pending_ops = self.pending_ops.saturating_add(1);
        Ok(())
    }

    /// Records an SL-5 snapshot copying `count` 32-bit words into `slot` (outside any render pass).
    pub(crate) fn snapshot_list_words(
        &mut self,
        slot: u32,
        src: &ListSnapshotSrc,
        count: u8,
        draw_words: Option<ListDrawWords>,
        ssbo_updates: &[ResidentSsboUpdate],
    ) -> Res<()> {
        if slot >= SLOT_COUNT || count == 0 || u32::from(count) > SLOT_WORDS {
            return Ok(());
        }
        if draw_words.is_some_and(|words| {
            u32::from(count) < DRAW_CALL_WORDS || words.count.max(words.first) >= count
        }) {
            return Err(E::RecorderStateViolation("list_snapshot_draw_word_oob"));
        }
        if !ssbo_updates.is_empty() {
            self.upload_resident_ssbos(ssbo_updates)?;
        }
        // Zero-command, zero-render-pass-break fast path for CPU-known `InlineWords`: keep the
        // 3..=5 u32 words on the host so subsequent draws/dispatches emit direct `vkCmdDraw*`/
        // `vkCmdDispatch` calls right inside the open render pass.
        if let ListSnapshotSrc::InlineWords(raw) = *src {
            self.list_slots.clear_direct_indexed(slot);
            self.list_slots.reset_slot_to_home(slot);
            self.list_slots.set_inline(slot, raw, count, draw_words);
            return Ok(());
        }
        self.list_slots.clear_inline(slot);
        let word_bytes = u64::from(count).saturating_mul(4);
        // Zero-copy, zero-render-pass-break fast path for 5-word `DrawElementsIndirect`: the 5
        // words in the resident SSBO are already a native 20-byte `VkDrawIndexedIndirectCommand`.
        // `flush_pending_cp_barriers_all` (with `Acc::INDIRECT_COMMAND_READ`) synchronizes any
        // prior compute/transfer write once before the render pass begins, so consecutive indirect
        // draws stay inside one unbroken render pass with zero copies or barriers!
        if u32::from(count) == INDEXED_DRAW_CALL_WORDS
            && draw_words.is_none()
            && let ListSnapshotSrc::ResidentSsbo { content_id, offset } = *src
        {
            let Some((src_buf, src_size)) = self.resident_ssbos.buffer_for_content_id(content_id)
            else {
                return Err(E::RecorderStateViolation("list_snapshot_missing_ssbo"));
            };
            if offset.saturating_add(word_bytes) > src_size {
                return Err(E::RecorderStateViolation("list_snapshot_ssbo_oob"));
            }
            self.resident_ssbos
                .note_main_buf_range(src_buf, offset, offset.saturating_add(word_bytes));
            self.list_slots.reset_slot_to_home(slot);
            self.list_slots
                .set_direct_indexed(slot, content_id, src_buf, offset);
            return Ok(());
        }
        self.list_slots.clear_direct_indexed(slot);
        let cb = self.acquire_batched_command_buffer()?;
        let dev = {
            let ctx = self.context.as_ref().ok_or_else(finished_err)?;
            let (_, dev) = dev_handles(ctx)?;
            dev.clone()
        };
        // Fast path: hoist ResidentSsbo indirect-argument snapshots onto `pending_upload_cb`
        // (submitted immediately before `pending_cb` in the same `vkQueueSubmit`, which already
        // emits the final `TRANSFER_WRITE -> INDIRECT_COMMAND_READ` barrier) into a freshly
        // renamed physical ring slot whenever `src_buf[offset..+word_bytes)` was NOT written
        // earlier in `pending_cb`. Eliminates `end.list` render-pass breaks and mid-pass barriers!
        if let ListSnapshotSrc::ResidentSsbo { content_id, offset } = *src {
            let Some((src_buf, src_size)) = self.resident_ssbos.buffer_for_content_id(content_id)
            else {
                return Err(E::RecorderStateViolation("list_snapshot_missing_ssbo"));
            };
            if offset.saturating_add(word_bytes) > src_size {
                return Err(E::RecorderStateViolation("list_snapshot_ssbo_oob"));
            }
            let src_end = offset.saturating_add(word_bytes);
            let can_hoist = !self.cp_dirty_ssbos.contains(&content_id)
                && !self.gfx_dirty_ssbos.contains(&content_id)
                && !self
                    .resident_ssbos
                    .main_buf_writes_overlaps(src_buf, offset, src_end);
            if can_hoist && let Some(phys_slot) = self.list_slots.alloc_upload_ring_slot(slot) {
                let ucb = self.acquire_upload_command_buffer()?;
                let dst = {
                    let ctx = self.context.as_ref().ok_or_else(finished_err)?;
                    self.list_slots.ensure_buffer(ctx, &dev, ucb)?
                };
                let need_upload_raw = self
                    .resident_ssbos
                    .upload_buf_writes_overlaps(src_buf, offset, src_end);
                if !self.list_slots.upload_cb_has_src_barrier || need_upload_raw {
                    let bar = vk::MemoryBarrier::default()
                        .src_access_mask(if !self.list_slots.upload_cb_has_src_barrier {
                            Acc::MEMORY_WRITE
                        } else {
                            Acc::TRANSFER_WRITE
                        })
                        .dst_access_mask(Acc::TRANSFER_READ.bitor(Acc::TRANSFER_WRITE));
                    let src_stage = if !self.list_slots.upload_cb_has_src_barrier {
                        Stg::ALL_GRAPHICS
                            .bitor(Stg::COMPUTE_SHADER)
                            .bitor(Stg::TRANSFER)
                            .bitor(Stg::DRAW_INDIRECT)
                    } else {
                        Stg::TRANSFER
                    };
                    // SAFETY: `ucb` is always recording outside any render pass.
                    unsafe {
                        dev.cmd_pipeline_barrier(
                            ucb,
                            src_stage,
                            Stg::TRANSFER,
                            vk::DependencyFlags::empty(),
                            std::slice::from_ref(&bar),
                            &[],
                            &[],
                        );
                    }
                    self.list_slots.upload_cb_has_src_barrier = true;
                }
                self.resident_ssbos
                    .note_main_buf_range(src_buf, offset, src_end);
                let base = u64::from(phys_slot).saturating_mul(SLOT_BYTES);
                if let Some(dw) = draw_words {
                    let count_off = offset.saturating_add(u64::from(dw.count).saturating_mul(4));
                    let first_off = offset.saturating_add(u64::from(dw.first).saturating_mul(4));
                    let copies = [
                        vk::BufferCopy {
                            src_offset: offset,
                            dst_offset: base,
                            size: u64::from(DRAW_CALL_WORDS).saturating_mul(4),
                        },
                        vk::BufferCopy {
                            src_offset: count_off,
                            dst_offset: base.saturating_add(DRAW_OFFSET),
                            size: 4,
                        },
                        vk::BufferCopy {
                            src_offset: first_off,
                            dst_offset: base.saturating_add(DRAW_OFFSET).saturating_add(8),
                            size: 4,
                        },
                        vk::BufferCopy {
                            src_offset: count_off,
                            dst_offset: base.saturating_add(MESH_DRAW_OFFSET),
                            size: 4,
                        },
                    ];
                    // SAFETY: `ucb` is outside any render pass; `src_buf` and `dst` ranges are validated.
                    unsafe { dev.cmd_copy_buffer(ucb, src_buf, dst, &copies) };
                    // SAFETY: 4-byte aligned offsets within `dst` slot `[base..base + 64)`.
                    unsafe {
                        dev.cmd_fill_buffer(ucb, dst, base.saturating_add(DRAW_OFFSET + 4), 4, 1);
                        dev.cmd_fill_buffer(ucb, dst, base.saturating_add(DRAW_OFFSET + 12), 4, 0);
                        dev.cmd_fill_buffer(
                            ucb,
                            dst,
                            base.saturating_add(MESH_DRAW_OFFSET + 4),
                            8,
                            1,
                        );
                    }
                } else {
                    let copy = |from: u64, to: u64, size: u64| vk::BufferCopy {
                        src_offset: offset.saturating_add(from),
                        dst_offset: base.saturating_add(to),
                        size,
                    };
                    let words = [copy(0, 0, word_bytes)];
                    let with_grid = [
                        words[0],
                        copy(0, DISPATCH_OFFSET, 4),
                        copy(4, DISPATCH_OFFSET + 4, 2),
                        copy(8, DISPATCH_OFFSET + 8, 2),
                    ];
                    let copies: &[vk::BufferCopy] = if u32::from(count) == COMPUTE_SLOT_WORDS {
                        &with_grid
                    } else {
                        &words
                    };
                    // SAFETY: `ucb` is outside any render pass; `src_buf` and `dst` ranges are validated.
                    unsafe { dev.cmd_copy_buffer(ucb, src_buf, dst, copies) };
                }
                self.pending_ops = self.pending_ops.saturating_add(1);
                return Ok(());
            }
        }
        self.list_slots.reset_slot_to_home(slot);
        if self.active_render_pass.is_some() {
            super::resident_draw::record_rp_end_cause(2);
        }
        self.end_active_render_pass(&dev, cb);
        self.flush_pending_cp_barriers_all(&dev, cb);

        let dst = {
            let ctx = self.context.as_ref().ok_or_else(finished_err)?;
            self.list_slots.ensure_buffer(ctx, &dev, cb)?
        };
        let base = u64::from(slot).saturating_mul(SLOT_BYTES);

        match *src {
            ListSnapshotSrc::ResidentSsbo { content_id, offset } => {
                let Some((src_buf, src_size)) =
                    self.resident_ssbos.buffer_for_content_id(content_id)
                else {
                    return Err(E::RecorderStateViolation("list_snapshot_missing_ssbo"));
                };
                if offset.saturating_add(word_bytes) > src_size {
                    return Err(E::RecorderStateViolation("list_snapshot_ssbo_oob"));
                }
                self.resident_ssbos
                    .note_main_buf_range(src_buf, offset, offset.saturating_add(word_bytes));
                barrier_before_write(
                    &dev,
                    cb,
                    Some((src_buf, offset, word_bytes)),
                    dst,
                    base,
                    SLOT_BYTES,
                );
                if let Some(dw) = draw_words {
                    let count_off = offset.saturating_add(u64::from(dw.count).saturating_mul(4));
                    let first_off = offset.saturating_add(u64::from(dw.first).saturating_mul(4));
                    let copies = [
                        vk::BufferCopy {
                            src_offset: offset,
                            dst_offset: base,
                            size: u64::from(DRAW_CALL_WORDS).saturating_mul(4),
                        },
                        vk::BufferCopy {
                            src_offset: count_off,
                            dst_offset: base.saturating_add(DRAW_OFFSET),
                            size: 4,
                        },
                        vk::BufferCopy {
                            src_offset: first_off,
                            dst_offset: base.saturating_add(DRAW_OFFSET).saturating_add(8),
                            size: 4,
                        },
                        vk::BufferCopy {
                            src_offset: count_off,
                            dst_offset: base.saturating_add(MESH_DRAW_OFFSET),
                            size: 4,
                        },
                    ];
                    // SAFETY: `cb` is outside any render pass; `src_buf` and `dst` ranges are validated.
                    unsafe { dev.cmd_copy_buffer(cb, src_buf, dst, &copies) };
                    // SAFETY: 4-byte aligned offsets within `dst` slot `[base..base + 64)`.
                    unsafe {
                        dev.cmd_fill_buffer(cb, dst, base.saturating_add(DRAW_OFFSET + 4), 4, 1);
                    }
                    // SAFETY: 4-byte aligned offsets within `dst` slot `[base..base + 64)`.
                    unsafe {
                        dev.cmd_fill_buffer(cb, dst, base.saturating_add(DRAW_OFFSET + 12), 4, 0);
                    }
                    // SAFETY: 4-byte aligned offsets within `dst` slot `[base..base + 64)`.
                    unsafe {
                        dev.cmd_fill_buffer(
                            cb,
                            dst,
                            base.saturating_add(MESH_DRAW_OFFSET + 4),
                            8,
                            1,
                        );
                    }
                } else {
                    let copy = |from: u64, to: u64, size: u64| vk::BufferCopy {
                        src_offset: offset.saturating_add(from),
                        dst_offset: base.saturating_add(to),
                        size,
                    };
                    let words = [copy(0, 0, word_bytes)];
                    let with_grid = [
                        words[0],
                        copy(0, DISPATCH_OFFSET, 4),
                        copy(4, DISPATCH_OFFSET + 4, 2),
                        copy(8, DISPATCH_OFFSET + 8, 2),
                    ];
                    let copies: &[vk::BufferCopy] = if u32::from(count) == COMPUTE_SLOT_WORDS {
                        &with_grid
                    } else {
                        &words
                    };
                    // SAFETY: `cb` is outside any render pass; `src_buf` and `dst` ranges are validated.
                    unsafe { dev.cmd_copy_buffer(cb, src_buf, dst, copies) };
                }
                barrier_after_write(&dev, cb, dst, base, SLOT_BYTES);
            }
            ListSnapshotSrc::InlineWords(raw) => {
                barrier_before_write(&dev, cb, None, dst, base, SLOT_BYTES);
                for (off, &word) in (base..).step_by(4).zip(raw.iter().take(usize::from(count))) {
                    // SAFETY: `off` is 4-byte aligned inside `dst` slot.
                    unsafe { dev.cmd_fill_buffer(cb, dst, off, 4, word) };
                }
                if let Some(dw) = draw_words {
                    let word = |at: u8| raw.get(usize::from(at & 1)).copied().unwrap_or(0);
                    let [vc, fv] = [dw.count, dw.first].map(word);
                    let draw_vals = [vc, 1_u32, fv, 0_u32];
                    for (k, &v) in draw_vals.iter().enumerate() {
                        let off = base
                            .saturating_add(DRAW_OFFSET)
                            .saturating_add((k as u64).saturating_mul(4));
                        // SAFETY: `off` is 4-byte aligned inside `dst` slot.
                        unsafe { dev.cmd_fill_buffer(cb, dst, off, 4, v) };
                    }
                    // SAFETY: 4-byte aligned offsets within `dst` slot.
                    unsafe {
                        dev.cmd_fill_buffer(cb, dst, base.saturating_add(MESH_DRAW_OFFSET), 4, vc);
                    }
                    // SAFETY: 4-byte aligned offsets within `dst` slot.
                    unsafe {
                        dev.cmd_fill_buffer(
                            cb,
                            dst,
                            base.saturating_add(MESH_DRAW_OFFSET + 4),
                            8,
                            1,
                        );
                    }
                } else if u32::from(count) == COMPUTE_SLOT_WORDS {
                    let disp_vals = [raw[0], raw[1] & 0xFFFF, raw[2] & 0xFFFF];
                    for (k, &v) in disp_vals.iter().enumerate() {
                        let off = base
                            .saturating_add(DISPATCH_OFFSET)
                            .saturating_add((k as u64).saturating_mul(4));
                        // SAFETY: `off` is 4-byte aligned inside `dst` slot.
                        unsafe { dev.cmd_fill_buffer(cb, dst, off, 4, v) };
                    }
                }
                barrier_after_write(&dev, cb, dst, base, SLOT_BYTES);
            }
        }
        self.pending_ops = self.pending_ops.saturating_add(1);
        Ok(())
    }

    /// Copies `count` contiguous 32-bit carried words from `slot[first_word..first_word+count]`
    /// into a resident SSBO buffer on GPU.
    #[expect(
        clippy::too_many_arguments,
        reason = "separate parts of the state that the caller has split already"
    )]
    pub(crate) fn copy_list_words_to_ssbo(
        &mut self,
        slot: u32,
        first_word: u8,
        count: u8,
        dst_content_id: u64,
        dst_offset: u64,
        ssbo_updates: &[ResidentSsboUpdate],
        early_copies: &[EarlyCopy],
    ) -> Res<()> {
        if slot >= SLOT_COUNT
            || count == 0
            || u32::from(first_word).saturating_add(u32::from(count)) > SLOT_WORDS
        {
            return Ok(());
        }
        let byte_len = u64::from(count).saturating_mul(4);
        if !ssbo_updates.is_empty() {
            self.upload_resident_ssbos(ssbo_updates)?;
        }
        if self.list_slots.has_direct_indexed() {
            self.materialize_direct_list_slots_except(None, None)?;
        }
        let inline_payload = if let Some(inl) = self.list_slots.inline_slot(slot) {
            if dst_offset.is_multiple_of(4) {
                Some(inl.raw)
            } else {
                self.materialize_inline_list_slot(slot)?;
                None
            }
        } else {
            None
        };
        let cb = self.acquire_batched_command_buffer()?;
        let dev = {
            let ctx = self.context.as_ref().ok_or_else(finished_err)?;
            let (_, dev) = dev_handles(ctx)?;
            dev.clone()
        };
        if self.active_render_pass.is_some() {
            super::resident_draw::record_rp_end_cause(2);
        }
        self.end_active_render_pass(&dev, cb);
        self.flush_pending_cp_barriers_all(&dev, cb);

        let src = if inline_payload.is_none() {
            let ctx = self.context.as_ref().ok_or_else(finished_err)?;
            Some(self.list_slots.ensure_buffer(ctx, &dev, cb)?)
        } else {
            None
        };
        let Some((dst_buf, dst_size)) = self.resident_ssbos.buffer_for_content_id(dst_content_id)
        else {
            return Err(E::RecorderStateViolation("list_land_words_missing_ssbo"));
        };
        if dst_offset.saturating_add(byte_len) > dst_size {
            return Err(E::RecorderStateViolation("list_land_words_ssbo_oob"));
        }
        self.resident_ssbos
            .note_main_buf_range(dst_buf, dst_offset, dst_offset.saturating_add(byte_len));
        let before = vk::BufferMemoryBarrier::default()
            .src_access_mask(Acc::MEMORY_READ.bitor(Acc::MEMORY_WRITE))
            .dst_access_mask(Acc::TRANSFER_WRITE)
            .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .buffer(dst_buf)
            .offset(dst_offset)
            .size(byte_len);
        // SAFETY: `cb` is recording outside any render pass; `dst_buf` covers `[dst_offset..+byte_len)`.
        unsafe {
            dev.cmd_pipeline_barrier(
                cb,
                Stg::ALL_GRAPHICS
                    .bitor(Stg::COMPUTE_SHADER)
                    .bitor(Stg::TRANSFER)
                    .bitor(Stg::DRAW_INDIRECT),
                Stg::TRANSFER,
                vk::DependencyFlags::empty(),
                &[],
                std::slice::from_ref(&before),
                &[],
            );
        }
        if let Some(raw) = inline_payload {
            let mut bytes = [0_u8; (SLOT_WORDS as usize) * 4];
            let start = usize::from(first_word);
            let len_u = usize::from(count);
            for (i, &w) in raw
                .get(start..start.saturating_add(len_u))
                .unwrap_or(&[])
                .iter()
                .enumerate()
            {
                let off = i.saturating_mul(4);
                if let Some(d) = bytes.get_mut(off..off.saturating_add(4)) {
                    d.copy_from_slice(&w.to_le_bytes());
                }
            }
            let slice = bytes.get(..len_u.saturating_mul(4)).unwrap_or(&[]);
            // SAFETY: `cb` is outside any render pass; `dst_offset` and `slice.len()` are 4B-aligned
            // and bounds-checked against `dst_size`.
            unsafe { dev.cmd_update_buffer(cb, dst_buf, dst_offset, slice) };
        } else if let Some(src) = src {
            let copy = vk::BufferCopy {
                src_offset: u64::from(self.list_slots.phys_slot(slot))
                    .saturating_mul(SLOT_BYTES)
                    .saturating_add(u64::from(first_word).saturating_mul(4)),
                dst_offset,
                size: byte_len,
            };
            // SAFETY: `src` and `dst_buf` are valid and bounds-checked.
            unsafe { dev.cmd_copy_buffer(cb, src, dst_buf, std::slice::from_ref(&copy)) };
        }
        let after = vk::BufferMemoryBarrier::default()
            .src_access_mask(Acc::TRANSFER_WRITE)
            .dst_access_mask(Acc::MEMORY_READ.bitor(Acc::MEMORY_WRITE))
            .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .buffer(dst_buf)
            .offset(dst_offset)
            .size(byte_len);
        // SAFETY: `cb` is recording outside any render pass; publishes copy to all stages.
        unsafe {
            dev.cmd_pipeline_barrier(
                cb,
                Stg::TRANSFER,
                Stg::ALL_GRAPHICS
                    .bitor(Stg::COMPUTE_SHADER)
                    .bitor(Stg::TRANSFER)
                    .bitor(Stg::DRAW_INDIRECT),
                vk::DependencyFlags::empty(),
                &[],
                std::slice::from_ref(&after),
                &[],
            );
        }
        if let (Ok(off_u), Ok(len_u)) = (usize::try_from(dst_offset), usize::try_from(byte_len)) {
            self.resident_ssbos.mark_dirty_span_for_content_id(
                dst_content_id,
                off_u,
                off_u.saturating_add(len_u),
            );
        }
        if !early_copies.is_empty() {
            self.resident_ssbos.ask_early_copies(early_copies);
        }
        self.cp_dirty_ssbos.insert(dst_content_id);
        self.pending_ops = self.pending_ops.saturating_add(1);
        Ok(())
    }

    /// Downloads the raw 3-word payloads for `slots` to host memory (rare fallback/concretization).
    pub(crate) fn read_list_slots(&mut self, slots: &[u32]) -> Res<Vec<u32>> {
        let mut out = vec![0_u32; slots.len().saturating_mul(SLOT_WORDS as usize)];
        if slots.is_empty() {
            return Ok(out);
        }
        let mut any_gpu = false;
        for (i, &s) in slots.iter().enumerate() {
            if let Some(inl) = self.list_slots.inline_slot(s) {
                let base = i.saturating_mul(SLOT_WORDS as usize);
                if let Some(dst) = out.get_mut(base..base.saturating_add(SLOT_WORDS as usize)) {
                    dst.copy_from_slice(&inl.raw);
                }
            } else {
                any_gpu = true;
            }
        }
        if !any_gpu {
            return Ok(out);
        }
        if self.list_slots.has_direct_indexed() {
            self.materialize_direct_list_slots_except(None, None)?;
        }
        let Some(src_buf) = self.list_slots.buffer.as_ref().map(|e| e.buffer) else {
            return Ok(out);
        };
        if self.list_slots.readback.is_none() {
            let ctx = self.context.as_ref().ok_or_else(finished_err)?;
            let stg_bytes = (READBACK_CHUNK_SLOTS as u64).saturating_mul(RAW_WORD_BYTES);
            let stg = VkBufferEntry::create_readback(ctx, stg_bytes, BufUse::TRANSFER_DST)?;
            self.list_slots.readback = Some(stg);
        }
        let dst_buf = self
            .list_slots
            .readback
            .as_ref()
            .ok_or_else(finished_err)?
            .buffer;

        for (chunk_idx, chunk) in slots.chunks(READBACK_CHUNK_SLOTS).enumerate() {
            let cb = self.acquire_batched_command_buffer()?;
            let dev = {
                let ctx = self.context.as_ref().ok_or_else(finished_err)?;
                let (_, dev) = dev_handles(ctx)?;
                dev.clone()
            };
            self.end_active_render_pass(&dev, cb);
            let copies: Vec<vk::BufferCopy> = (chunk.iter().zip(0_u64..))
                .map(|(&s, i)| vk::BufferCopy {
                    src_offset: u64::from(
                        self.list_slots
                            .phys_slot(s.min(SLOT_COUNT.saturating_sub(1))),
                    )
                    .saturating_mul(SLOT_BYTES),
                    dst_offset: i.saturating_mul(RAW_WORD_BYTES),
                    size: RAW_WORD_BYTES,
                })
                .collect();
            let pre = vk::BufferMemoryBarrier::default()
                .src_access_mask(Acc::TRANSFER_WRITE)
                .dst_access_mask(Acc::TRANSFER_READ)
                .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .buffer(src_buf)
                .offset(0)
                .size(vk::WHOLE_SIZE);
            // SAFETY: `cb` is recording outside any render pass.
            unsafe {
                dev.cmd_pipeline_barrier(
                    cb,
                    Stg::TRANSFER,
                    Stg::TRANSFER,
                    vk::DependencyFlags::empty(),
                    &[],
                    std::slice::from_ref(&pre),
                    &[],
                );
            }
            // SAFETY: `src_buf` and `dst_buf` cover all `chunk.len()` copy regions.
            unsafe { dev.cmd_copy_buffer(cb, src_buf, dst_buf, &copies) };
            let post = vk::BufferMemoryBarrier::default()
                .src_access_mask(Acc::TRANSFER_WRITE)
                .dst_access_mask(Acc::HOST_READ)
                .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .buffer(dst_buf)
                .offset(0)
                .size(vk::WHOLE_SIZE);
            // SAFETY: `cb` is recording outside any render pass; makes readback visible to host.
            unsafe {
                dev.cmd_pipeline_barrier(
                    cb,
                    Stg::TRANSFER,
                    Stg::HOST,
                    vk::DependencyFlags::empty(),
                    &[],
                    std::slice::from_ref(&post),
                    &[],
                );
            }
            self.submit_pending_batch_async_with_cause(super::perf::SubmitCause::ListSlot)?;
            self.wait_all_in_flight_batches()?;
            let bytes_len = chunk
                .len()
                .saturating_mul(size_of::<[u32; SLOT_WORDS as usize]>());
            let mapped = self
                .list_slots
                .readback
                .as_ref()
                .ok_or_else(finished_err)?
                .mapped_slice(bytes_len)?;
            let base_word = chunk_idx
                .saturating_mul(READBACK_CHUNK_SLOTS)
                .saturating_mul(SLOT_WORDS as usize);
            for (k, c4) in mapped.as_chunks::<4>().0.iter().enumerate() {
                let slot_i = k / (SLOT_WORDS as usize);
                if chunk
                    .get(slot_i)
                    .is_some_and(|&s| self.list_slots.is_inline(s))
                {
                    continue;
                }
                if let Some(slot_out) = out.get_mut(base_word.saturating_add(k)) {
                    *slot_out = u32::from_le_bytes(*c4);
                }
            }
        }
        Ok(out)
    }
}
