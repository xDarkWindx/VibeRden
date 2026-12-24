//! Command buffer batches, submission and fences.

use std::ops::BitOr;
use std::sync::Arc;
use std::sync::atomic::Ordering;
use std::time::Instant;

use ash::vk;
use ash::vk::{
    AccessFlags as Acc, BufferUsageFlags as BufUse, ImageLayout as Lay, PipelineStageFlags as Stg,
};
use viberden_types::{ContentEpoch, GpuFenceSeq, ImageHandle, PageIndex};

use super::barriers::{
    cmd_post_render_pass_general_barrier, cmd_resident_surface_barrier_layers,
    graphics_shader_stages,
};
use super::descriptors::create_reusable_descriptor_pool;
use super::fused_draw::DrawTransient;
use super::perf::Vk3dPerfAtomics;
use super::present::LastPresentedSource;
use super::ssbos::{EagerReadbackJob, EagerSkip, PendingEagerSsboReadback, StagedEagerReadback};
use super::targets::{PooledFeedbackImage, reclaim_transient_pools};
use super::{FeedbackCopyKey, Maxwell3dVkSession, Res, finished_err};
use crate::VkBackendError as E;
use crate::cmd_ops::wait_timeline_semaphore_raw;
use crate::context_probe::vk_err;
use crate::resident_surfaces::{ResidentSurfaceEntry, ResidentSurfaceKey};
use crate::resources::{VkBufferEntry, VkUploadStreamRing, dev_handles};

pub(super) const SOFT_BATCHED_RESIDENT_OPS: u32 = 2048;
pub(super) const MAX_BATCHED_RESIDENT_OPS: u32 = 4096;
const MAX_IN_FLIGHT_BATCHES: usize = 8;
pub(super) const MAX_EAGER_STAGING_POOL: usize = 8;

pub(super) struct InFlightBatch {
    cb: vk::CommandBuffer,
    pub(super) desc_pool: vk::DescriptorPool,
    pub(super) upload_ring: Option<VkUploadStreamRing>,
    pub(super) transient: DrawTransient,
    pub(super) fence: GpuFenceSeq,
}

pub(super) struct FreeBatchSlot {
    cb: vk::CommandBuffer,
    pub(super) desc_pool: vk::DescriptorPool,
    pub(super) upload_ring: Option<VkUploadStreamRing>,
    pub(super) transient: DrawTransient,
}
const MIN_BATCH_RING_HEADROOM_BYTES: u64 = 2 * 1024 * 1024;

pub(super) type PendingCoherenceCommit = (
    ResidentSurfaceKey,
    Option<u64>,
    Arc<[(PageIndex, ContentEpoch)]>,
);

impl Maxwell3dVkSession {
    fn begin_command_buffer_raw(&self) -> Res<vk::CommandBuffer> {
        let ctx = self.context.as_ref().ok_or_else(finished_err)?;
        let (h, dev) = dev_handles(ctx)?;
        let cb = h.command_buffer;
        // SAFETY: Previous command buffer submission completed on `self.fence_seq`.
        unsafe { dev.reset_command_buffer(cb, vk::CommandBufferResetFlags::empty()) }
            .map_err(|e| vk_err("vkResetCommandBuffer", e))?;
        let begin_info = vk::CommandBufferBeginInfo::default()
            .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT);
        // SAFETY: `cb` was reset above and belongs to `dev`.
        unsafe { dev.begin_command_buffer(cb, &begin_info) }
            .map_err(|e| vk_err("vkBeginCommandBuffer", e))?;
        Ok(cb)
    }

    pub(super) fn begin_command_buffer(&mut self) -> Res<vk::CommandBuffer> {
        self.flush_pending_batch()?;
        self.begin_command_buffer_raw()
    }

    fn alloc_primary_command_buffer(&self) -> Res<vk::CommandBuffer> {
        let ctx = self.context.as_ref().ok_or_else(finished_err)?;
        let (h, dev) = dev_handles(ctx)?;
        let info = vk::CommandBufferAllocateInfo::default()
            .command_pool(h.command_pool)
            .level(vk::CommandBufferLevel::PRIMARY)
            .command_buffer_count(1);
        // SAFETY: `h.command_pool` belongs to `dev` and is single-owner on this thread.
        let cbs = unsafe { dev.allocate_command_buffers(&info) }
            .map_err(|e| vk_err("vkAllocateCommandBuffers", e))?;
        cbs.first()
            .copied()
            .ok_or(E::RecorderStateViolation("empty_command_buffer_alloc"))
    }

    pub(super) fn acquire_batched_command_buffer(&mut self) -> Res<vk::CommandBuffer> {
        if let Some(cb) = self.pending_cb {
            return Ok(cb);
        }
        let cb = if let Some(cb) = self.active_batch_cb {
            cb
        } else {
            let cb = self.alloc_primary_command_buffer()?;
            self.active_batch_cb = Some(cb);
            cb
        };
        let ctx = self.context.as_ref().ok_or_else(finished_err)?;
        let (_, dev) = dev_handles(ctx)?;
        // SAFETY: `cb` is not in-flight (recycled only after its timeline semaphore signaled).
        unsafe { dev.reset_command_buffer(cb, vk::CommandBufferResetFlags::empty()) }
            .map_err(|e| vk_err("vkResetCommandBuffer", e))?;
        let begin_info = vk::CommandBufferBeginInfo::default()
            .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT);
        // SAFETY: `cb` was reset above and belongs to `dev`.
        unsafe { dev.begin_command_buffer(cb, &begin_info) }
            .map_err(|e| vk_err("vkBeginCommandBuffer", e))?;
        self.pending_cb = Some(cb);
        self.batch_retained_pipelines.clear();
        self.active_render_pass = None;
        self.active_pass_fast = None;
        self.bound_graphics_pipeline = vk::Pipeline::null();
        self.bound_set0 = None;
        self.bound_heap_set = (vk::PipelineLayout::null(), vk::DescriptorSet::null());
        self.bound_viewport = None;
        self.bound_scissor = None;
        self.bound_blend_constants = None;
        self.bound_depth_bias = None;
        self.bound_depth_bounds = None;
        self.bound_vbs = [None; 16];
        self.bound_ib = None;
        self.gpu_prof_pass_begins = 0;
        self.gpu_prof_pass_reuses = 0;
        self.gpu_profiler.command_buffer_span = None;
        if self
            .gpu_profiler
            .profiles_command_buffers(self.perf.vk_submits.load(Ordering::Relaxed))
        {
            let ctx = self.context.as_ref().ok_or_else(finished_err)?;
            self.gpu_profiler.command_buffer_span = self.gpu_profiler.begin(ctx, cb)?;
        }
        Ok(cb)
    }

    pub(super) fn end_active_render_pass(&mut self, dev: &ash::Device, cb: vk::CommandBuffer) {
        self.active_pass_fast = None;
        if self.active_render_pass.take().is_some() {
            self.zpass.end_query(dev, cb);
            // SAFETY: `cb` is recording with an open dynamic rendering pass started by `cmd_begin_rendering`.
            unsafe { dev.cmd_end_rendering(cb) };
            if self.use_general_resident_layout {
                cmd_post_render_pass_general_barrier(dev, cb);
            }
        }
        self.bound_graphics_pipeline = vk::Pipeline::null();
        self.bound_set0 = None;
        self.bound_heap_set = (vk::PipelineLayout::null(), vk::DescriptorSet::null());
    }

    pub(super) fn restore_resident_to_general_if_needed(
        &mut self,
        dev: &ash::Device,
        cb: vk::CommandBuffer,
        key: &ResidentSurfaceKey,
    ) {
        if !self.use_general_resident_layout {
            return;
        }
        if let Some(entry) = self.resident_surfaces.get_mut(key)
            && entry.current_layout != Lay::GENERAL
        {
            let aspect = if entry.key.is_depth_stencil {
                if entry.base_format == vk::Format::D32_SFLOAT {
                    vk::ImageAspectFlags::DEPTH
                } else {
                    vk::ImageAspectFlags::DEPTH.bitor(vk::ImageAspectFlags::STENCIL)
                }
            } else {
                vk::ImageAspectFlags::COLOR
            };
            cmd_resident_surface_barrier_layers(
                dev,
                cb,
                entry.image,
                aspect,
                entry.key.array_layers.max(1),
                entry.current_layout,
                Lay::GENERAL,
            );
            entry.current_layout = Lay::GENERAL;
        }
    }

    /// Honors a guest 3D barrier (`WAIT_FOR_IDLE`, `FRAGMENT_BARRIER`, `TILED_CACHE_BARRIER`) by
    /// ending any active render pass so subsequent draws observe prior attachment writes.
    pub(crate) fn record_graphics_barrier(&mut self) -> Res<()> {
        if self.active_render_pass.is_none() {
            return Ok(());
        }
        if let Some(cb) = self.pending_cb {
            let dev = {
                let ctx = self.context.as_ref().ok_or_else(finished_err)?;
                let (_, dev) = dev_handles(ctx)?;
                dev.clone()
            };
            self.end_active_render_pass(&dev, cb);
        }
        Ok(())
    }

    pub(super) fn apply_coherence_with_rollback_by_handle(
        &mut self,
        handle: ImageHandle,
        key: &ResidentSurfaceKey,
        epoch: Option<u64>,
        stamps: &Arc<[(PageIndex, ContentEpoch)]>,
    ) {
        if epoch.is_none() && stamps.is_empty() {
            return;
        }
        let mut changed = false;
        if let Some(entry) = self.resident_surfaces.get_mut_by_handle(handle) {
            let epoch_changed = epoch.is_some() && entry.region_write_epoch != epoch;
            let stamps_changed = !stamps.is_empty()
                && !Arc::ptr_eq(&entry.page_stamps, stamps)
                && entry.page_stamps.as_ref() != stamps.as_ref();
            if epoch_changed || stamps_changed {
                self.pending_coherence_commits.push((
                    key.clone(),
                    entry.region_write_epoch,
                    Arc::clone(&entry.page_stamps),
                ));
                if epoch_changed {
                    entry.region_write_epoch = epoch;
                }
                if stamps_changed {
                    entry.page_stamps = Arc::clone(stamps);
                }
                changed = true;
            }
        }
        if changed {
            self.resident_surfaces.mark_snapshot_changed();
        }
    }

    pub(super) fn apply_coherence_with_rollback(
        &mut self,
        key: &ResidentSurfaceKey,
        epoch: Option<u64>,
        stamps: &Arc<[(PageIndex, ContentEpoch)]>,
    ) {
        if epoch.is_none() && stamps.is_empty() {
            return;
        }
        let mut changed = false;
        if let Some(entry) = self.resident_surfaces.get_mut(key) {
            let epoch_changed = epoch.is_some() && entry.region_write_epoch != epoch;
            let stamps_changed =
                !stamps.is_empty() && entry.page_stamps.as_ref() != stamps.as_ref();
            if epoch_changed || stamps_changed {
                self.pending_coherence_commits.push((
                    key.clone(),
                    entry.region_write_epoch,
                    Arc::clone(&entry.page_stamps),
                ));
                if epoch_changed {
                    entry.region_write_epoch = epoch;
                }
                if stamps_changed {
                    entry.page_stamps = Arc::clone(stamps);
                }
                changed = true;
            }
        }
        if changed {
            self.resident_surfaces.mark_snapshot_changed();
        }
    }

    pub(super) fn rollback_pending_coherence(&mut self) {
        let mut changed = false;
        for (key, prev_epoch, prev_stamps) in self.pending_coherence_commits.drain(..).rev() {
            if let Some(entry) = self.resident_surfaces.get_mut(&key)
                && (entry.region_write_epoch != prev_epoch
                    || entry.page_stamps.as_ref() != prev_stamps.as_ref())
            {
                entry.region_write_epoch = prev_epoch;
                entry.page_stamps = prev_stamps;
                changed = true;
            }
        }
        if changed {
            self.resident_surfaces.mark_snapshot_changed();
        }
    }

    pub(super) fn recycle_completed_in_flight_batches(&mut self, wait_oldest: bool) -> Res<()> {
        if self.in_flight_batches.is_empty() {
            return Ok(());
        }
        let ctx = self.context.as_ref().ok_or_else(finished_err)?;
        let (h, dev) = dev_handles(ctx)?;
        // SAFETY: `h.timeline_semaphore` belongs to `dev`.
        let mut completed = unsafe { dev.get_semaphore_counter_value(h.timeline_semaphore) }
            .map_err(|e| vk_err("vkGetSemaphoreCounterValue", e))?;
        if wait_oldest
            && let Some(front) = self.in_flight_batches.front()
            && completed < front.fence.get()
        {
            let t0 = Instant::now();
            wait_timeline_semaphore_raw(dev, h.timeline_semaphore, front.fence)
                .map_err(|e| vk_err("vkWaitSemaphores", e))?;
            Vk3dPerfAtomics::add_ns(&self.perf.vk_submit_wait_ns, t0);
            completed = front.fence.get();
        }
        while let Some(front) = self.in_flight_batches.front() {
            if front.fence.get() > completed {
                break;
            }
            if let Some(mut batch) = self.in_flight_batches.pop_front() {
                let t_ret = Instant::now();
                reclaim_transient_pools(
                    &mut self.feedback_image_pool,
                    &mut self.depth_to_r32_pool,
                    &mut self.surface_image_pool,
                    &mut self.compute_state,
                    &mut batch.transient,
                );
                batch.transient.destroy_contents(ctx);
                if let Some(ring) = batch.upload_ring.as_mut() {
                    ring.reset_idle();
                }
                if batch.desc_pool != vk::DescriptorPool::null() {
                    // SAFETY: `batch.fence` completed, so no GPU work references `batch.desc_pool`.
                    let _ = unsafe {
                        dev.reset_descriptor_pool(
                            batch.desc_pool,
                            vk::DescriptorPoolResetFlags::empty(),
                        )
                    };
                }
                Vk3dPerfAtomics::add_ns(&self.perf.wk_retire_ns, t_ret);
                self.free_batch_slots.push(FreeBatchSlot {
                    cb: batch.cb,
                    desc_pool: batch.desc_pool,
                    upload_ring: batch.upload_ring,
                    transient: batch.transient,
                });
            }
        }
        if let Some(heap) = self.bindless_heap.as_mut() {
            heap.on_fence_completed(completed);
        }
        let counted = self.zpass.settle(dev, completed);
        self.recycle_stale_eager_readbacks(completed);
        counted
    }

    pub(super) fn retire_resident_surfaces(
        &mut self,
        retired: Vec<ResidentSurfaceEntry>,
    ) -> Res<()> {
        if retired.is_empty() {
            return Ok(());
        }
        let mut evicted_fb: Vec<PooledFeedbackImage> = Vec::new();
        for r in &retired {
            if let Some(h) = r.handle {
                let stale_keys: Vec<FeedbackCopyKey> = self
                    .feedback_copy_cache
                    .keys()
                    .copied()
                    .filter(|&(fh, ..)| fh == h)
                    .collect();
                for k in stale_keys {
                    if let Some(old) = self.feedback_copy_cache.remove(&k) {
                        evicted_fb.push(old.fb);
                    }
                }
            }
        }
        let hits_last_presented = matches!(
            &self.last_presented,
            LastPresentedSource::Resident { key, .. } if retired.iter().any(|r| r.key == *key)
        );
        if hits_last_presented {
            self.wait_swapchain_idle()?;
            self.last_presented = LastPresentedSource::None;
        }
        if self.pending_cb.is_some() {
            self.pending_transient.retired_surfaces.extend(retired);
            self.pending_transient
                .pooled_feedback_images
                .extend(evicted_fb);
        } else if let Some(last_batch) = self.in_flight_batches.back_mut() {
            last_batch.transient.retired_surfaces.extend(retired);
            last_batch
                .transient
                .pooled_feedback_images
                .extend(evicted_fb);
        } else if let Some(ctx) = self.context.as_ref()
            && let Ok((_, dev)) = dev_handles(ctx)
        {
            for r in retired {
                r.destroy(dev);
            }
            self.feedback_image_pool.extend(evicted_fb);
        }
        Ok(())
    }

    pub(crate) fn wait_all_in_flight_batches(&mut self) -> Res<()> {
        if self.in_flight_batches.is_empty() {
            return Ok(());
        }
        let target_fence = self
            .in_flight_batches
            .back()
            .map_or(self.fence_seq, |b| b.fence);
        let ctx = self.context.as_ref().ok_or_else(finished_err)?;
        let (h, dev) = dev_handles(ctx)?;
        let t0 = Instant::now();
        wait_timeline_semaphore_raw(dev, h.timeline_semaphore, target_fence)
            .map_err(|e| vk_err("vkWaitSemaphores", e))?;
        Vk3dPerfAtomics::add_ns(&self.perf.vk_submit_wait_ns, t0);
        while let Some(mut batch) = self.in_flight_batches.pop_front() {
            let t_ret = Instant::now();
            reclaim_transient_pools(
                &mut self.feedback_image_pool,
                &mut self.depth_to_r32_pool,
                &mut self.surface_image_pool,
                &mut self.compute_state,
                &mut batch.transient,
            );
            batch.transient.destroy_contents(ctx);
            if let Some(ring) = batch.upload_ring.as_mut() {
                ring.reset_idle();
            }
            if batch.desc_pool != vk::DescriptorPool::null() {
                // SAFETY: `target_fence >= batch.fence` completed above.
                let _ = unsafe {
                    dev.reset_descriptor_pool(
                        batch.desc_pool,
                        vk::DescriptorPoolResetFlags::empty(),
                    )
                };
            }
            Vk3dPerfAtomics::add_ns(&self.perf.wk_retire_ns, t_ret);
            self.free_batch_slots.push(FreeBatchSlot {
                cb: batch.cb,
                desc_pool: batch.desc_pool,
                upload_ring: batch.upload_ring,
                transient: batch.transient,
            });
        }
        if let Some(heap) = self.bindless_heap.as_mut() {
            heap.on_fence_completed(u64::MAX);
        }
        self.recycle_stale_eager_readbacks(u64::MAX);
        self.flush_gpu_prof_timestamps();
        Ok(())
    }

    fn flush_gpu_prof_timestamps(&mut self) {
        if let Some(ctx) = self.context.as_ref()
            && let Ok((_, dev)) = dev_handles(ctx)
        {
            let submit = self.perf.vk_submits.load(Ordering::Relaxed);
            self.gpu_profiler.flush(dev, submit);
        }
    }

    /// Closes the profiled span of a command buffer about to be submitted.
    fn end_command_buffer_profile(&mut self, dev: &ash::Device, cb: vk::CommandBuffer) {
        if let Some(span) = self.gpu_profiler.command_buffer_span.take() {
            self.gpu_profiler.end(dev, cb, span);
            let label = format!(
                "CB_TOTAL ops={} pass_begins={} pass_reuses={}",
                self.pending_ops, self.gpu_prof_pass_begins, self.gpu_prof_pass_reuses
            );
            self.gpu_profiler.label(span, label);
        }
    }

    /// Returns `true` when at least one dirty history-predicted SSBO has not yet had its current
    /// `write_gen` submitted with an eager DMA readback copy (regardless of whether `pending_cb`
    /// is currently open).
    pub(crate) fn has_unsubmitted_eager_ssbo_readbacks(&self) -> bool {
        self.resident_ssbos.buffers.iter().any(|(&cid, buf)| {
            buf.eager_history
                && !buf.dirty_spans.is_empty()
                && buf.shadow.is_some()
                && self
                    .resident_ssbos
                    .eager_readbacks
                    .get(&cid)
                    .is_none_or(|e| e.write_gen != buf.write_gen)
        })
    }

    /// Returns `true` when `pending_cb` contains at least one dirty history-predicted SSBO whose
    /// current `write_gen` has not yet been submitted with an eager DMA readback copy.
    pub(crate) fn has_pending_eager_ssbo_readbacks(&self) -> bool {
        self.pending_cb.is_some() && self.has_unsubmitted_eager_ssbo_readbacks()
    }

    /// Submits `pending_cb` asynchronously when the worker is about to block waiting for messages
    /// and either an eager SSBO readback is pending or enough non-render-pass ops accumulated.
    pub(crate) fn maybe_submit_idle_batch(&mut self) -> Res<()> {
        if self.pending_cb.is_none() {
            return Ok(());
        }
        if self.has_pending_eager_ssbo_readbacks()
            || (self.pending_ops >= 256 && self.active_render_pass.is_none())
        {
            self.submit_pending_batch_async()?;
        }
        Ok(())
    }

    /// Submits one coalesced eager DMA readback batch if any history-predicted dirty SSBO is
    /// awaiting copy (called at compute-to-graphics phase boundaries or `EndSubmitEagerLand`).
    pub(crate) fn submit_if_eager_ssbo_pending(&mut self) -> Res<()> {
        if self.has_unsubmitted_eager_ssbo_readbacks() {
            let _ = self.acquire_batched_command_buffer()?;
            let _ = self.submit_pending_batch_async_inner(EagerSkip::None)?;
        }
        Ok(())
    }

    pub(crate) fn submit_pending_batch_async(&mut self) -> Res<()> {
        let _ = self.submit_pending_batch_async_inner(EagerSkip::None)?;
        Ok(())
    }

    #[expect(
        clippy::too_many_lines,
        reason = "the submit order of eager copies, fences and recycling is the contract"
    )]
    pub(super) fn submit_pending_batch_async_inner(
        &mut self,
        skip_eager: EagerSkip<'_>,
    ) -> Res<Option<GpuFenceSeq>> {
        let Some(cb) = self.pending_cb else {
            return Ok(None);
        };
        // `early-no-flush`: coalesce eager readback copies for history-predicted dirty SSBOs into
        // this batch right before submission so zero extra `vkQueueSubmit`s are forced. Only the
        // exact disjoint `dirty_spans` are packed into staging (never the unmapped/clean gaps).
        let eager_jobs: Vec<EagerReadbackJob> = if matches!(skip_eager, EagerSkip::All) {
            Vec::new()
        } else {
            self.resident_ssbos
                .buffers
                .iter()
                .filter_map(|(&cid, buf)| {
                    if !buf.eager_history || buf.dirty_spans.is_empty() || buf.shadow.is_none() {
                        return None;
                    }
                    if let EagerSkip::Ids(ids) = skip_eager
                        && ids.contains(&cid)
                    {
                        return None;
                    }
                    let already_fresh = self
                        .resident_ssbos
                        .eager_readbacks
                        .get(&cid)
                        .is_some_and(|e| e.write_gen == buf.write_gen);
                    if already_fresh {
                        return None;
                    }
                    let mut spans: Vec<(usize, usize, u64)> =
                        Vec::with_capacity(buf.dirty_spans.len());
                    let mut cur_off = 0u64;
                    for &(start, end) in &buf.dirty_spans {
                        if start >= end {
                            continue;
                        }
                        let stg_off = (cur_off.saturating_add(15)) & !15;
                        let len_u64 = (end.saturating_sub(start)) as u64;
                        cur_off = stg_off.saturating_add(len_u64);
                        spans.push((start, end, stg_off));
                    }
                    if spans.is_empty() || cur_off == 0 {
                        return None;
                    }
                    Some((
                        cid,
                        buf.entry.buffer,
                        spans,
                        cur_off,
                        buf.write_gen,
                        buf.puller_write_seq,
                    ))
                })
                .collect()
        };
        let mut staged_eager: Vec<StagedEagerReadback> = Vec::new();
        if !eager_jobs.is_empty() {
            let dev = {
                let ctx = self.context.as_ref().ok_or_else(finished_err)?;
                let (_, dev) = dev_handles(ctx)?;
                dev.clone()
            };
            self.end_active_render_pass(&dev, cb);
            let ctx = self.context.as_ref().ok_or_else(finished_err)?;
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
            staged_eager.reserve(eager_jobs.len());
            let mut regions: Vec<vk::BufferCopy> = Vec::new();
            for (cid, vk_buf, spans, total_bytes, write_gen, puller_write_seq) in eager_jobs {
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
                            for (_, _, _, _, _, b) in staged_eager.drain(..) {
                                if self.resident_ssbos.eager_staging_pool.len()
                                    < MAX_EAGER_STAGING_POOL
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
                regions.clear();
                regions.reserve(spans.len());
                for &(start, end, stg_off) in &spans {
                    regions.push(vk::BufferCopy {
                        src_offset: start as u64,
                        dst_offset: stg_off,
                        size: (end.saturating_sub(start)) as u64,
                    });
                }
                // SAFETY: `vk_buf` and `stg.buffer` are live and all copy ranges are bounds-checked.
                unsafe { dev.cmd_copy_buffer(cb, vk_buf, stg.buffer, &regions) };
                staged_eager.push((cid, spans, total_bytes, write_gen, puller_write_seq, stg));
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
        let Some(cb) = self.pending_cb.take() else {
            return Ok(None);
        };
        let _ = self.active_batch_cb.take();
        self.resident_batch_flushes = self.resident_batch_flushes.saturating_add(1);
        self.perf.vk_batch_flushes.fetch_add(1, Ordering::Relaxed);
        let submit_res = self.submit_async(cb);
        let next_fence = match submit_res {
            Ok(f) => {
                if let Some(heap) = self.bindless_heap.as_mut() {
                    heap.on_batch_submitted(f.get());
                }
                self.pending_coherence_commits.clear();
                for (cid, spans, total_bytes, write_gen, puller_write_seq, staging) in staged_eager
                {
                    if let Some(old) = self.resident_ssbos.eager_readbacks.insert(
                        cid,
                        PendingEagerSsboReadback {
                            spans,
                            total_bytes,
                            write_gen,
                            puller_write_seq,
                            fence: f.get(),
                            staging,
                        },
                    ) {
                        self.pending_transient.owned_buffers.push(old.staging);
                    }
                }
                f
            }
            Err(err) => {
                if let Some(ctx) = self.context.as_ref() {
                    for (_, _, _, _, _, staging) in staged_eager {
                        if self.resident_ssbos.eager_staging_pool.len() < MAX_EAGER_STAGING_POOL {
                            self.resident_ssbos.eager_staging_pool.push(staging);
                        } else {
                            staging.destroy(ctx);
                        }
                    }
                }
                if let Some(heap) = self.bindless_heap.as_mut() {
                    heap.on_batch_submitted(0);
                }
                self.rollback_pending_coherence();
                self.active_batch_cb = Some(cb);
                if let Some(ctx) = self.context.as_ref() {
                    self.pending_transient.destroy_contents(ctx);
                }
                self.batch_retained_pipelines.clear();
                self.reset_transient_draw_pools();
                self.pending_ops = 0;
                return Err(err);
            }
        };
        let old_desc_pool =
            std::mem::replace(&mut self.reusable_desc_pool, vk::DescriptorPool::null());
        let old_ring = self.upload_ring.take();
        self.uniform_keep_cache.clear();
        self.desc_set_cache.clear();
        let old_transient = std::mem::replace(&mut self.pending_transient, DrawTransient::empty());
        self.batch_retained_pipelines.clear();
        self.pending_ops = 0;
        self.in_flight_batches.push_back(InFlightBatch {
            cb,
            desc_pool: old_desc_pool,
            upload_ring: old_ring,
            transient: old_transient,
            fence: next_fence,
        });
        let must_wait = self.free_batch_slots.is_empty()
            && self.in_flight_batches.len() > MAX_IN_FLIGHT_BATCHES;
        self.recycle_completed_in_flight_batches(must_wait)?;
        if let Some(slot) = self.free_batch_slots.pop() {
            self.active_batch_cb = Some(slot.cb);
            self.reusable_desc_pool = slot.desc_pool;
            self.upload_ring = slot.upload_ring;
            self.pending_transient = slot.transient;
        } else {
            let new_cb = self.alloc_primary_command_buffer()?;
            let ctx = self.context.as_ref().ok_or_else(finished_err)?;
            let (_, dev) = dev_handles(ctx)?;
            let new_pool = create_reusable_descriptor_pool(dev)?;
            self.active_batch_cb = Some(new_cb);
            self.reusable_desc_pool = new_pool;
            self.upload_ring = None;
        }
        Ok(Some(next_fence))
    }

    pub(crate) fn flush_pending_batch(&mut self) -> Res<()> {
        if self.pending_cb.is_some() {
            self.submit_pending_batch_async()?;
        }
        self.wait_all_in_flight_batches()
    }

    pub(super) fn can_defer_current_op(
        &self,
        force_flush: bool,
        has_writable_resources: bool,
        desc_pool: vk::DescriptorPool,
    ) -> bool {
        if force_flush {
            self.perf
                .vk_defer_reject_force
                .fetch_add(1, Ordering::Relaxed);
            return false;
        }
        if has_writable_resources {
            self.perf
                .vk_defer_reject_writable
                .fetch_add(1, Ordering::Relaxed);
            return false;
        }
        if desc_pool != vk::DescriptorPool::null() {
            self.perf
                .vk_defer_reject_pool
                .fetch_add(1, Ordering::Relaxed);
            return false;
        }
        if self.pending_ops >= MAX_BATCHED_RESIDENT_OPS
            || (self.pending_ops >= SOFT_BATCHED_RESIDENT_OPS && self.active_render_pass.is_none())
        {
            self.perf
                .vk_defer_reject_cap
                .fetch_add(1, Ordering::Relaxed);
            return false;
        }
        if self
            .upload_ring
            .as_ref()
            .is_some_and(|r| r.remaining_before_wrap() < MIN_BATCH_RING_HEADROOM_BYTES)
        {
            self.perf
                .vk_defer_reject_ring
                .fetch_add(1, Ordering::Relaxed);
            return false;
        }
        true
    }

    /// The writes of transform feedback, which only devices that have it know.
    fn capture_writes(&self) -> Acc {
        if self.device_limits.transform_feedback {
            Acc::TRANSFORM_FEEDBACK_WRITE_EXT
        } else {
            Acc::empty()
        }
    }

    /// Lets a dispatch see what the commands before it wrote. A draw that comes next still has to
    /// wait for the same writes.
    pub(super) fn flush_pending_cp_barriers(&mut self, dev: &ash::Device, cb: vk::CommandBuffer) {
        let (stages, writes) = self.take_pending_writes();
        self.writes_unseen_by_draws.0 |= stages;
        self.writes_unseen_by_draws.1 |= writes;
        let reads = Acc::SHADER_READ
            .bitor(Acc::SHADER_WRITE)
            .bitor(Acc::UNIFORM_READ)
            .bitor(Acc::TRANSFER_READ)
            .bitor(Acc::TRANSFER_WRITE);
        let readers = Stg::COMPUTE_SHADER.bitor(Stg::TRANSFER);
        self.wait_for_writes(dev, cb, (stages, writes), (readers, reads));
    }

    /// The writes that no later command waited for yet, which from now on count as waited for.
    fn take_pending_writes(&mut self) -> (Stg, Acc) {
        let has_cp = !self.cp_dirty_surfaces.is_empty()
            || !self.cp_dirty_ssbos.is_empty()
            || self.cp_dirty_any_inline;
        let mut pending = (Stg::empty(), Acc::empty());
        if has_cp {
            pending = (Stg::COMPUTE_SHADER, Acc::SHADER_WRITE);
        }
        if self.gfx_wrote_general_surface {
            pending.0 |= Stg::ALL_GRAPHICS;
            pending.1 |= Acc::SHADER_WRITE | self.capture_writes();
        }
        self.cp_dirty_surfaces.clear();
        self.cp_dirty_ssbos.clear();
        self.cp_dirty_any_inline = false;
        self.gfx_wrote_general_surface = false;
        pending
    }

    fn wait_for_writes(
        &mut self,
        dev: &ash::Device,
        cb: vk::CommandBuffer,
        (writers, writes): (Stg, Acc),
        (readers, reads): (Stg, Acc),
    ) {
        if writers.is_empty() {
            return;
        }
        self.end_active_render_pass(dev, cb);
        let mem_bar = vk::MemoryBarrier::default()
            .src_access_mask(writes)
            .dst_access_mask(reads);
        // SAFETY: `cb` is recording outside any render pass.
        unsafe {
            dev.cmd_pipeline_barrier(
                cb,
                writers,
                readers,
                vk::DependencyFlags::empty(),
                std::slice::from_ref(&mem_bar),
                &[],
                &[],
            );
        }
        self.pending_reads.barrier(src_stage, dst_stage);
        self.cp_dirty_surfaces.clear();
        self.cp_dirty_ssbos.clear();
        self.cp_dirty_any_inline = false;
        self.gfx_wrote_general_surface = false;
    }

    pub(super) fn flush_pending_cp_barriers_all(
        &mut self,
        dev: &ash::Device,
        cb: vk::CommandBuffer,
    ) {
        let (stages, writes) = self.take_pending_writes();
        let unseen = std::mem::take(&mut self.writes_unseen_by_draws);
        let pending = (stages | unseen.0, writes | unseen.1);
        let reads = Acc::HOST_READ
            .bitor(Acc::TRANSFER_READ)
            .bitor(Acc::TRANSFER_WRITE)
            .bitor(Acc::SHADER_READ)
            .bitor(Acc::SHADER_WRITE)
            .bitor(Acc::VERTEX_ATTRIBUTE_READ)
            .bitor(Acc::INDEX_READ)
            .bitor(Acc::UNIFORM_READ)
            .bitor(Acc::COLOR_ATTACHMENT_READ)
            .bitor(Acc::COLOR_ATTACHMENT_WRITE)
            .bitor(Acc::DEPTH_STENCIL_ATTACHMENT_READ)
            .bitor(Acc::DEPTH_STENCIL_ATTACHMENT_WRITE)
            .bitor(self.capture_writes());
        // `ALL_COMMANDS` leaves the host out.
        let readers = Stg::ALL_COMMANDS.bitor(Stg::HOST);
        self.wait_for_writes(dev, cb, pending, (readers, reads));
    }

    fn submit_async(&mut self, cb: vk::CommandBuffer) -> Res<GpuFenceSeq> {
        let ctx = self.context.as_ref().ok_or_else(finished_err)?;
        let (h, dev) = dev_handles(ctx)?;
        let dev = dev.clone();
        let queue = h.queue;
        let timeline_semaphore = h.timeline_semaphore;
        self.end_active_render_pass(&dev, cb);
        self.flush_pending_cp_barriers_all(&dev, cb);
        self.end_command_buffer_profile(&dev, cb);
        // SAFETY: `cb` is recording outside any render pass.
        unsafe { dev.end_command_buffer(cb) }.map_err(|e| vk_err("vkEndCommandBuffer", e))?;
        let next_val = self
            .fence_seq
            .get()
            .checked_add(1)
            .ok_or(E::FenceExhausted)?;
        let next_fence = GpuFenceSeq::new(next_val);
        let vals = [next_fence.get()];
        let sems = [timeline_semaphore];
        let cbs = [cb];
        let mut tl = vk::TimelineSemaphoreSubmitInfo::default().signal_semaphore_values(&vals);
        let sub = vk::SubmitInfo::default()
            .command_buffers(&cbs)
            .signal_semaphores(&sems)
            .push_next(&mut tl);
        // SAFETY: `cb` is executable and `timeline_semaphore` belongs to `dev`.
        unsafe { dev.queue_submit(queue, &[sub], vk::Fence::null()) }
            .map_err(|e| vk_err("vkQueueSubmit", e))?;
        self.fence_seq = next_fence;
        self.seal_zpass_of_submission(cb, next_fence);
        self.perf.vk_submits.fetch_add(1, Ordering::Relaxed);
        Ok(next_fence)
    }

    pub(super) fn submit_and_wait(&mut self, cb: vk::CommandBuffer) -> Res<()> {
        let t0 = Instant::now();
        let ctx = self.context.as_ref().ok_or_else(finished_err)?;
        let (h, dev) = dev_handles(ctx)?;
        let dev = dev.clone();
        let queue = h.queue;
        let timeline_semaphore = h.timeline_semaphore;
        self.end_active_render_pass(&dev, cb);
        self.flush_pending_cp_barriers_all(&dev, cb);
        self.end_command_buffer_profile(&dev, cb);
        // SAFETY: `cb` is recording outside any render pass.
        unsafe { dev.end_command_buffer(cb) }.map_err(|e| vk_err("vkEndCommandBuffer", e))?;
        let next_val = self
            .fence_seq
            .get()
            .checked_add(1)
            .ok_or(E::FenceExhausted)?;
        let next_fence = GpuFenceSeq::new(next_val);
        let vals = [next_fence.get()];
        let sems = [timeline_semaphore];
        let cbs = [cb];
        let mut tl = vk::TimelineSemaphoreSubmitInfo::default().signal_semaphore_values(&vals);
        let sub = vk::SubmitInfo::default()
            .command_buffers(&cbs)
            .signal_semaphores(&sems)
            .push_next(&mut tl);
        // SAFETY: `cb` is executable and `timeline_semaphore` belongs to `dev`.
        unsafe { dev.queue_submit(queue, &[sub], vk::Fence::null()) }
            .map_err(|e| vk_err("vkQueueSubmit", e))?;
        self.fence_seq = next_fence;
        self.seal_zpass_of_submission(cb, next_fence);
        let res = wait_timeline_semaphore_raw(&dev, timeline_semaphore, next_fence)
            .map_err(|e| vk_err("vkWaitSemaphores", e));
        self.perf.vk_submits.fetch_add(1, Ordering::Relaxed);
        Vk3dPerfAtomics::add_ns(&self.perf.vk_submit_wait_ns, t0);
        if res.is_ok() {
            let counted = self.zpass.settle(&dev, next_fence.get());
            self.flush_gpu_prof_timestamps();
            return counted;
        }
        res
    }
}
