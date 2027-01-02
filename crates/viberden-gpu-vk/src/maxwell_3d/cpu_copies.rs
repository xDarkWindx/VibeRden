//! Copies of drawn images into memory of the PC, without waiting for them.

use ash::vk;
use viberden_types::WorkSeq;

use super::barriers::{cmd_resident_surface_barrier_layers, make_readback_host_barrier};
use super::requests::DirtySurfaceReadback;
use super::ssbos::EagerSkip;
use super::{Maxwell3dVkSession, Res, finished_err};
use crate::VkBackendError as E;
use crate::context::VkHeadlessContext;
use crate::maxwell_3d_state::Maxwell3dSampleCount;
use crate::resident_surfaces::{ResidentSurfaceKey, ResidentSurfacePackingMeta};
use crate::resources::{VkBufferEntry, dev_handles};

/// Buffers kept for the next copies.
const MAX_FREE_BUFFERS: usize = 8;

struct Copy {
    image_id: u64,
    written: WorkSeq,
    producer_gen: u64,
    key: ResidentSurfaceKey,
    packing_meta: ResidentSurfacePackingMeta,
    bytes: usize,
    buffer: VkBufferEntry,
    /// Value of the timeline that finishes it.
    fence: u64,
}

/// Copies that the GPU has not finished, and buffers for others.
#[derive(Default)]
pub(super) struct CpuCopiesInFlight {
    copies: Vec<Copy>,
    free: Vec<VkBufferEntry>,
}

impl CpuCopiesInFlight {
    fn buffer(&mut self, ctx: &VkHeadlessContext, bytes: u64) -> Res<VkBufferEntry> {
        let fits = self.free.iter().position(|b| b.size_bytes >= bytes);
        match fits {
            Some(at) => Ok(self.free.swap_remove(at)),
            None => VkBufferEntry::create_readback(ctx, bytes, vk::BufferUsageFlags::TRANSFER_DST),
        }
    }

    fn recycle(&mut self, ctx: &VkHeadlessContext, buffer: VkBufferEntry) {
        if self.free.len() < MAX_FREE_BUFFERS {
            self.free.push(buffer);
        } else {
            buffer.destroy(ctx);
        }
    }

    pub(super) fn destroy(&mut self, ctx: &VkHeadlessContext) {
        for copy in self.copies.drain(..) {
            copy.buffer.destroy(ctx);
        }
        for buffer in self.free.drain(..) {
            buffer.destroy(ctx);
        }
    }

    pub(super) fn has_unsubmitted(&self) -> bool {
        self.copies.iter().any(|c| c.fence == u64::MAX)
    }

    pub(super) fn unsubmitted_count(&self) -> usize {
        self.copies.iter().filter(|c| c.fence == u64::MAX).count()
    }

    pub(super) fn seal_unsubmitted(&mut self, fence: u64) {
        for copy in &mut self.copies {
            if copy.fence == u64::MAX {
                copy.fence = fence;
            }
        }
    }
}

impl Maxwell3dVkSession {
    /// Copies each `(image, last write)` into `pending_cb`, coalescing small-image readbacks onto
    /// the active batch when a render pass is open or a recent submit just fired, and submitting
    /// immediately once enough copies accumulate or the batch is quiet. Returns those that it
    /// cannot copy this way.
    pub(crate) fn copy_surfaces_for_cpu(
        &mut self,
        images: &[(u64, WorkSeq)],
    ) -> Res<Vec<(u64, WorkSeq)>> {
        if !self.pending_surface_clears.is_empty() {
            self.flush_all_pending_surface_clears()?;
        }
        const CPU_COPY_COALESCE_CAP: usize = 8;
        const CPU_COPY_MIN_SUBMIT_INTERVAL: std::time::Duration =
            std::time::Duration::from_micros(600);
        let mut missing = Vec::new();
        let mut recorded = Vec::new();
        for &(image_id, written) in images {
            match self.record_copy_for_cpu(image_id, written) {
                Ok(Some(copy)) => recorded.push(copy),
                Ok(None) => missing.push((image_id, written)),
                Err(err) => {
                    // The batch may still be submitted, and it writes to these.
                    self.pending_transient
                        .owned_buffers
                        .extend(recorded.into_iter().map(|copy: Copy| copy.buffer));
                    return Err(err);
                }
            }
        }
        if recorded.is_empty() {
            return Ok(missing);
        }
        self.cpu_copies.copies.extend(recorded);
        let should_submit = self.cpu_copies.unsubmitted_count() >= CPU_COPY_COALESCE_CAP
            || (self.active_render_pass.is_none()
                && self
                    .last_submit_at
                    .is_none_or(|t| t.elapsed() >= CPU_COPY_MIN_SUBMIT_INTERVAL));
        if should_submit {
            let _ = self.submit_pending_batch_async_inner(
                EagerSkip::None,
                super::perf::SubmitCause::CpuCopy,
            )?;
        }
        Ok(missing)
    }

    fn record_copy_for_cpu(&mut self, image_id: u64, written: WorkSeq) -> Res<Option<Copy>> {
        if !self.deferred_rests.is_empty()
            && self
                .resident_surfaces
                .find_by_image_id(image_id)
                .is_some_and(|e| e.deferred_leftover)
        {
            self.materialize_deferred_leftover_by_id(image_id)?;
        }
        let Some(entry) = self.resident_surfaces.find_by_image_id(image_id) else {
            return Ok(None);
        };
        let key = entry.key.clone();
        if !entry.content.is_drawn()
            || key.is_depth_stencil
            || key.sample_count != Maxwell3dSampleCount::S1
        {
            return Ok(None);
        }
        let (image, old_layout) = (entry.image, entry.current_layout);
        let (producer_gen, packing_meta) =
            (entry.content.producer_gen(), entry.packing_meta.clone());
        let layers = key.array_layers.max(1);
        let extent = vk::Extent3D {
            width: key.width.max(1),
            height: key.height.max(1),
            depth: key.depth.max(1),
        };
        let size = [extent.height, extent.depth, layers, key.bpp_bytes]
            .into_iter()
            .try_fold(u64::from(extent.width), |size, n| {
                size.checked_mul(u64::from(n))
            })
            .ok_or_else(|| E::ReadbackError(String::from("readback_size_overflow")))?;
        let bytes = usize::try_from(size)
            .map_err(|_| E::ReadbackError(String::from("readback_size_overflow")))?;

        let cb = self.acquire_batched_command_buffer()?;
        let dev = dev_handles(self.context.as_ref().ok_or_else(finished_err)?)?
            .1
            .clone();
        self.end_active_render_pass(&dev, cb);
        let ctx = self.context.as_ref().ok_or_else(finished_err)?;
        let buffer = self.cpu_copies.buffer(ctx, size)?;
        let read_layout = if self.use_general_resident_layout {
            vk::ImageLayout::GENERAL
        } else {
            vk::ImageLayout::TRANSFER_SRC_OPTIMAL
        };
        let aspect = vk::ImageAspectFlags::COLOR;
        cmd_resident_surface_barrier_layers(
            &dev,
            cb,
            image,
            aspect,
            layers,
            old_layout,
            read_layout,
        );
        let copy = vk::BufferImageCopy::default()
            .image_subresource(vk::ImageSubresourceLayers {
                aspect_mask: aspect,
                mip_level: 0,
                base_array_layer: 0,
                layer_count: layers,
            })
            .image_extent(extent);
        // SAFETY: `cb` records outside a render pass, `image` is in `read_layout` and `buffer` has
        // room for `size` bytes.
        unsafe { dev.cmd_copy_image_to_buffer(cb, image, read_layout, buffer.buffer, &[copy]) };
        if read_layout == vk::ImageLayout::GENERAL {
            // No change of layout makes the next write wait for this read.
            cmd_resident_surface_barrier_layers(
                &dev,
                cb,
                image,
                aspect,
                layers,
                read_layout,
                read_layout,
            );
        }
        // SAFETY: `cb` records outside a render pass and `buffer` is live.
        unsafe {
            dev.cmd_pipeline_barrier(
                cb,
                vk::PipelineStageFlags::TRANSFER,
                vk::PipelineStageFlags::HOST,
                vk::DependencyFlags::empty(),
                &[],
                &[make_readback_host_barrier(buffer.buffer, size)],
                &[],
            );
        }
        if let Some(entry) = self.resident_surfaces.get_mut(&key) {
            entry.current_layout = read_layout;
        }
        self.pending_ops = self.pending_ops.saturating_add(1);
        Ok(Some(Copy {
            image_id,
            written,
            producer_gen,
            key,
            packing_meta,
            bytes,
            buffer,
            fence: u64::MAX,
        }))
    }

    pub(crate) fn has_cpu_copies_coming(&self) -> bool {
        !self.cpu_copies.copies.is_empty()
    }

    /// The copies that the GPU has finished, with the last write that each has. One that cannot be
    /// read comes without bytes.
    pub(crate) fn take_finished_cpu_copies(&mut self) -> Vec<(WorkSeq, DirtySurfaceReadback)> {
        let Some(ctx) = self.context.as_ref() else {
            return Vec::new();
        };
        let Ok((h, dev)) = dev_handles(ctx) else {
            return Vec::new();
        };
        // SAFETY: `h.timeline_semaphore` is live for the lifetime of `ctx`.
        let done = unsafe { dev.get_semaphore_counter_value(h.timeline_semaphore) }.unwrap_or(0);
        let copies = std::mem::take(&mut self.cpu_copies.copies);
        let (finished, coming) = copies.into_iter().partition(|copy| copy.fence <= done);
        self.cpu_copies.copies = coming;
        let finished: Vec<Copy> = finished;
        finished
            .into_iter()
            .map(|copy| {
                let bytes = copy.buffer.read_host(ctx, copy.bytes).unwrap_or_default();
                self.cpu_copies.recycle(ctx, copy.buffer);
                let readback = DirtySurfaceReadback {
                    key: copy.key,
                    owned_rows: None,
                    image_id: copy.image_id,
                    producer_gen: copy.producer_gen,
                    packing_meta: copy.packing_meta,
                    color_or_depth_bytes: bytes,
                    stencil_bytes: None,
                    origin: crate::resident_surfaces::SurfaceOrigin::Unknown,
                };
                (copy.written, readback)
            })
            .collect()
    }
}
