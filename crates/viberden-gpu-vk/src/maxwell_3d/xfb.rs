//! Transform feedback capture.

use std::ops::BitOr;

use ash::vk;
use ash::vk::{AccessFlags as Acc, BufferUsageFlags as BufUse, PipelineStageFlags as Stg};

use super::ssbos::ResidentSsboBuffers;
use super::{Maxwell3dVkSession, Res, finished_err};
use crate::kepler_compute_sink::HOST_VISIBLE_COHERENT;
use crate::resources::VkBufferEntry;
use crate::{VkBackendError as E, VkHeadlessContext};

/// Per-slot transform feedback capture target sizing (`slot: 0..4`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct XfbBufferTarget {
    pub(crate) slot: u8,
    pub(crate) size_bytes: u32,
    /// `(content id, offset)` of the buffer that the GPU keeps, the same for all slots or none.
    pub(crate) kept: Option<(u64, u64)>,
}

/// Where a draw captures vertices.
pub(super) enum XfbCapture {
    /// `(buffer, offset, size)` by slot, in buffers that live on.
    Kept([Option<(vk::Buffer, u64, u64)>; 4]),
    /// Buffers of this draw, which brings them back to memory.
    ReadBack(Box<TransientXfbCapture>),
}

pub(super) struct TransientXfbCapture {
    buffers: [Option<(u32, VkBufferEntry)>; 4],
    counter_buf: VkBufferEntry,
}

impl TransientXfbCapture {
    fn destroy(self, ctx: &VkHeadlessContext) {
        for (_, buf) in self.buffers.into_iter().flatten() {
            buf.destroy(ctx);
        }
        self.counter_buf.destroy(ctx);
    }
}

impl XfbCapture {
    pub(super) fn is_read_back(&self) -> bool {
        matches!(self, Self::ReadBack(_))
    }

    pub(super) fn destroy(self, ctx: &VkHeadlessContext) {
        if let Self::ReadBack(own) = self {
            own.destroy(ctx);
        }
    }

    /// `(buffer, offset, size)` by slot.
    fn bound(&self) -> [Option<(vk::Buffer, u64, u64)>; 4] {
        match self {
            Self::Kept(bound) => *bound,
            Self::ReadBack(own) => own.buffers.each_ref().map(|slot| {
                let (size, entry) = slot.as_ref()?;
                Some((entry.buffer, 0, u64::from(*size)))
            }),
        }
    }
}

/// Finds or makes the buffers of `targets`.
pub(super) fn prepare_xfb(
    ctx: &VkHeadlessContext,
    targets: &[XfbBufferTarget],
    kept: &mut ResidentSsboBuffers,
) -> Res<Option<XfbCapture>> {
    if targets.iter().any(|target| target.kept.is_none()) {
        let own = allocate_transient_xfb(ctx, targets)?;
        return Ok(own.map(|own| XfbCapture::ReadBack(Box::new(own))));
    }
    let mut bound = [None; 4];
    for target in targets {
        let Some((content_id, offset)) = target.kept else {
            continue;
        };
        let size = u64::from(target.size_bytes);
        let end = (offset.checked_add(size)).ok_or(E::RecorderStateViolation("xfb_overflow"))?;
        let buffer = kept
            .buffer_range_by_content_id(ctx, content_id, offset, end, HOST_VISIBLE_COHERENT)?
            .ok_or(E::RecorderStateViolation("missing_resident_xfb_buffer"))?;
        *(bound.get_mut(usize::from(target.slot)))
            .ok_or(E::RecorderStateViolation("invalid_xfb_buffer_target"))? =
            Some((buffer, offset, size));
    }
    Ok(Some(XfbCapture::Kept(bound)))
}

fn allocate_transient_xfb(
    ctx: &VkHeadlessContext,
    targets: &[XfbBufferTarget],
) -> Res<Option<TransientXfbCapture>> {
    if targets.is_empty() {
        return Ok(None);
    }
    let counter_buf = VkBufferEntry::create_readback(
        ctx,
        16,
        BufUse::TRANSFORM_FEEDBACK_COUNTER_BUFFER_EXT.bitor(BufUse::TRANSFER_DST),
    )?;
    if let Err(err) = counter_buf.write_host_at(0, &[0u8; 16]) {
        counter_buf.destroy(ctx);
        return Err(err);
    }
    let mut buffers: [Option<(u32, VkBufferEntry)>; 4] = [None, None, None, None];
    for t in targets {
        let slot_idx = usize::from(t.slot);
        if slot_idx >= 4 || t.size_bytes == 0 {
            for (_, buf) in buffers.into_iter().flatten() {
                buf.destroy(ctx);
            }
            counter_buf.destroy(ctx);
            return Err(E::RecorderStateViolation("invalid_xfb_buffer_target"));
        }
        let alloc_bytes = u64::from(t.size_bytes).max(4);
        let entry = match VkBufferEntry::create_readback(
            ctx,
            alloc_bytes,
            BufUse::TRANSFORM_FEEDBACK_BUFFER_EXT.bitor(BufUse::TRANSFER_SRC),
        ) {
            Ok(b) => b,
            Err(err) => {
                for (_, buf) in buffers.into_iter().flatten() {
                    buf.destroy(ctx);
                }
                counter_buf.destroy(ctx);
                return Err(err);
            }
        };
        if let Some(slot) = buffers.get_mut(slot_idx) {
            if let Some((_, old)) = slot.replace((t.size_bytes, entry)) {
                old.destroy(ctx);
            }
        } else {
            entry.destroy(ctx);
        }
    }
    Ok(Some(TransientXfbCapture {
        buffers,
        counter_buf,
    }))
}

pub(super) fn cmd_begin_xfb(
    tfb_dev: &ash::ext::transform_feedback::Device,
    cb: vk::CommandBuffer,
    xfb: &XfbCapture,
) {
    for (binding, opt) in (0u32..).zip(xfb.bound()) {
        if let Some((buf, off, size)) = opt {
            // SAFETY: `cb` is recording and transform feedback is inactive; `buf` has
            // `TRANSFORM_FEEDBACK_BUFFER_EXT` usage and covers `size` bytes from the word `off`, and
            // `VK_EXT_transform_feedback` was enabled on this logical device.
            unsafe {
                (tfb_dev.fp().cmd_bind_transform_feedback_buffers_ext)(
                    cb,
                    binding,
                    1,
                    &raw const buf,
                    &raw const off,
                    &raw const size,
                );
            }
        }
    }
    // SAFETY: `cb` is inside dynamic rendering with bound XFB buffers; zero counter buffers reset
    // stream-out write offsets to 0 per `VK_EXT_transform_feedback`.
    unsafe {
        (tfb_dev.fp().cmd_begin_transform_feedback_ext)(
            cb,
            0,
            0,
            std::ptr::null(),
            std::ptr::null(),
        );
    }
}

pub(super) fn cmd_end_xfb(
    tfb_dev: &ash::ext::transform_feedback::Device,
    cb: vk::CommandBuffer,
    xfb: &XfbCapture,
) {
    // Only a draw that reads its vertices back asks how many there are.
    let XfbCapture::ReadBack(xfb) = xfb else {
        // SAFETY: `cb` is inside dynamic rendering with active transform feedback, and no counter
        // is written.
        unsafe {
            (tfb_dev.fp().cmd_end_transform_feedback_ext)(
                cb,
                0,
                0,
                std::ptr::null(),
                std::ptr::null(),
            );
        }
        return;
    };
    let mut active_end = 0usize;
    let mut counter_bufs = [vk::Buffer::null(); 4];
    let mut counter_offs = [0u64; 4];
    for (slot, opt) in xfb.buffers.iter().enumerate() {
        if opt.is_some() {
            if let Some(b) = counter_bufs.get_mut(slot) {
                *b = xfb.counter_buf.buffer;
            }
            if let Some(o) = counter_offs.get_mut(slot) {
                *o = u64::try_from(slot).unwrap_or(0).saturating_mul(4);
            }
            active_end = slot.saturating_add(1);
        }
    }
    let count = u32::try_from(active_end).unwrap_or(0);
    let (bufs_ptr, offs_ptr) = if count > 0 {
        (counter_bufs.as_ptr(), counter_offs.as_ptr())
    } else {
        (std::ptr::null(), std::ptr::null())
    };
    // SAFETY: `cb` is inside dynamic rendering with active transform feedback; `counter_buf` has
    // `TRANSFORM_FEEDBACK_COUNTER_BUFFER_EXT` usage and 4-byte-aligned 16-byte capacity covering
    // `count` entries.
    unsafe {
        (tfb_dev.fp().cmd_end_transform_feedback_ext)(cb, 0, count, bufs_ptr, offs_ptr);
    }
}

pub(super) fn cmd_xfb_host_barrier(dev: &ash::Device, cb: vk::CommandBuffer, xfb: &XfbCapture) {
    // Whoever uses a buffer that lives on waits for what was written there.
    let XfbCapture::ReadBack(xfb) = xfb else {
        return;
    };
    let mut bars = Vec::with_capacity(5);
    for (sz, entry) in xfb.buffers.iter().flatten() {
        bars.push(
            vk::BufferMemoryBarrier::default()
                .src_access_mask(Acc::TRANSFORM_FEEDBACK_WRITE_EXT)
                .dst_access_mask(Acc::HOST_READ)
                .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .buffer(entry.buffer)
                .offset(0)
                .size(u64::from(*sz)),
        );
    }
    bars.push(
        vk::BufferMemoryBarrier::default()
            .src_access_mask(Acc::TRANSFORM_FEEDBACK_COUNTER_WRITE_EXT)
            .dst_access_mask(Acc::HOST_READ)
            .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .buffer(xfb.counter_buf.buffer)
            .offset(0)
            .size(16),
    );
    // SAFETY: `cb` is outside any render pass; publishes XFB vertex & counter writes to host reads.
    unsafe {
        dev.cmd_pipeline_barrier(
            cb,
            Stg::TRANSFORM_FEEDBACK_EXT,
            Stg::HOST,
            vk::DependencyFlags::empty(),
            &[],
            &bars,
            &[],
        );
    }
}

impl Maxwell3dVkSession {
    pub(super) fn readback_transient_xfb(
        &self,
        xfb: Option<&XfbCapture>,
    ) -> Res<Vec<(u8, Vec<u8>)>> {
        let Some(XfbCapture::ReadBack(xfb)) = xfb else {
            return Ok(Vec::new());
        };
        let Some(ctx) = self.context.as_ref() else {
            return Ok(Vec::new());
        };
        let counts_raw = xfb.counter_buf.mapped_slice(16)?;
        let mut out = Vec::new();
        for (slot, opt) in xfb.buffers.iter().enumerate() {
            let Some((alloc_sz, entry)) = opt else {
                continue;
            };
            let off = slot.saturating_mul(4);
            let bytes4 = counts_raw
                .get(off..off.saturating_add(4))
                .ok_or_else(finished_err)?;
            let written = u32::from_le_bytes([
                *bytes4.first().unwrap_or(&0),
                *bytes4.get(1).unwrap_or(&0),
                *bytes4.get(2).unwrap_or(&0),
                *bytes4.get(3).unwrap_or(&0),
            ]);
            let copy_len = usize::try_from(written.min(*alloc_sz)).unwrap_or(0);
            if copy_len > 0 {
                let data = entry.read_host(ctx, copy_len)?;
                let slot_u8 = u8::try_from(slot).unwrap_or(0);
                out.push((slot_u8, data));
            }
        }
        Ok(out)
    }
}
