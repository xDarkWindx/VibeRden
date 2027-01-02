//! Command buffer batches, submission and fences.

use std::ops::BitOr;
use std::sync::Arc;
use std::sync::atomic::Ordering;

use ash::vk;
use ash::vk::{
    AccessFlags as Acc, BufferUsageFlags as BufUse, ImageLayout as Lay, PipelineStageFlags as Stg,
};
use viberden_types::{ContentEpoch, GpuFenceSeq, ImageHandle, PageIndex};

use super::barriers::{
    buffer_writers, cmd_post_render_pass_general_barrier, cmd_resident_surface_barrier_layers,
};
use super::descriptors::{create_persistent_descriptor_pool, create_reusable_descriptor_pool};
use super::fused_draw::DrawTransient;
use super::perf::{SubmitCause, Vk3dPerfAtomics};
use super::present::LastPresentedSource;
use super::ssbos::{EagerReadbackJob, EagerSkip, PendingEagerSsboReadback, StagedEagerReadback};
use super::{Maxwell3dVkSession, Res, finished_err};
use crate::VkBackendError as E;
use crate::cmd_ops::wait_timeline_semaphore_raw;
use crate::context_probe::vk_err;
use crate::gpu_profiler::ProfileSpan;
use crate::resident_surfaces::{ResidentSurfaceEntry, ResidentSurfaceKey};
use crate::resources::{VkBufferEntry, dev_handles};
use crate::upload_arena::UploadArena;

pub(super) const SOFT_BATCHED_RESIDENT_OPS: u32 = 4096;
pub(super) const MAX_BATCHED_RESIDENT_OPS: u32 = 8192;
const MAX_IN_FLIGHT_BATCHES: usize = 64;
pub(super) const MAX_EAGER_STAGING_POOL: usize = 8;

pub(super) struct InFlightBatch {
    cb: vk::CommandBuffer,
    upload_cb: Option<vk::CommandBuffer>,
    pub(super) desc_pool: Option<vk::DescriptorPool>,
    pub(super) retired_persistent_pools: Vec<vk::DescriptorPool>,
    pub(super) upload_arena: Option<UploadArena>,
    pub(super) ubo_ring_min_ref_abs: Option<u64>,
    pub(super) ubo_static_min_ref_abs: Option<u64>,
    pub(super) ubo_back_min_ref_abs: Option<u64>,
    pub(super) ubo_front_min_ref_abs: Option<u64>,
    pub(super) transient: DrawTransient,
    pub(super) fence: GpuFenceSeq,
}

const MIN_BATCH_UPLOAD_HEADROOM_BYTES: u64 = 2 * 1024 * 1024;
const MAX_REUSABLE_DESC_POOL_ALLOCS_BEFORE_ROTATE: u32 = 6144;
pub(super) const MAX_PERSISTENT_DESC_POOL_ALLOCS_BEFORE_ROTATE: u32 = 65_536;
const MIN_PERSISTENT_DESC_POOL_ALLOCS_OF_A_FULL_ONE: u32 = 1024;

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
        self.pending_upload_cb = None;
        self.resident_ssbos.clear_batch_buf_usage();
        self.batch_retained_pipelines.clear();
        self.active_render_pass = None;
        self.active_pass_fast = None;
        self.active_pass_memo = None;
        self.active_pass_wrote_zeta = false;
        self.active_pass_wrote_color = false;
        self.bound_graphics_pipeline = vk::Pipeline::null();
        self.bound_set0 = None;
        self.bound_heap_set = (vk::PipelineLayout::null(), vk::DescriptorSet::null());
        self.bound_compute_pipeline = vk::Pipeline::null();
        self.bound_compute_set0 = None;
        self.bound_compute_set0_dyn_offsets = [0; super::descriptors::MAX_DYNAMIC_UBOS];
        self.bound_compute_heap_set = (vk::PipelineLayout::null(), vk::DescriptorSet::null());
        self.bound_viewport = None;
        self.bound_scissor = None;
        self.blend_constants_dirty = true;
        self.bound_depth_bias = None;
        self.bound_depth_bias_zero = false;
        self.bound_depth_bounds = None;
        self.bound_vbs = [None; 16];
        self.bound_ib = None;
        self.bound_instance_id_offset = None;
        self.gpu_prof_pass_begins = 0;
        self.gpu_prof_pass_reuses = 0;
        self.gpu_profiler.command_buffer_span = None;
        self.gpu_profiler.pass_span = None;
        if self
            .gpu_profiler
            .profiles_command_buffers(self.perf.vk_submits.load(Ordering::Relaxed))
        {
            let ctx = self.context.as_ref().ok_or_else(finished_err)?;
            self.gpu_profiler.command_buffer_span = self.gpu_profiler.begin(ctx, cb)?;
        }
        Ok(cb)
    }

    /// Lazily acquires and begins the per-batch pre-pass upload command buffer (`upload_cb`)
    /// submitted immediately before `pending_cb` in the same `vkQueueSubmit`. Recording
    /// dependency-free SSBO uploads here avoids ending active Vulkan render passes mid-frame.
    pub(super) fn acquire_upload_command_buffer(&mut self) -> Res<vk::CommandBuffer> {
        if let Some(ucb) = self.pending_upload_cb {
            return Ok(ucb);
        }
        let ucb = if let Some(cb) = self.free_cbs.pop() {
            cb
        } else {
            self.alloc_primary_command_buffer()?
        };
        let ctx = self.context.as_ref().ok_or_else(finished_err)?;
        let (_, dev) = dev_handles(ctx)?;
        // SAFETY: `ucb` is not in-flight (freshly allocated or recycled after timeline completion).
        unsafe { dev.reset_command_buffer(ucb, vk::CommandBufferResetFlags::empty()) }
            .map_err(|e| vk_err("vkResetCommandBuffer", e))?;
        let begin_info = vk::CommandBufferBeginInfo::default()
            .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT);
        // SAFETY: `ucb` was reset above and belongs to `dev`.
        unsafe { dev.begin_command_buffer(ucb, &begin_info) }
            .map_err(|e| vk_err("vkBeginCommandBuffer", e))?;
        self.pending_upload_cb = Some(ucb);
        Ok(ucb)
    }

    #[track_caller]
    pub(super) fn end_active_render_pass(&mut self, dev: &ash::Device, cb: vk::CommandBuffer) {
        self.active_pass_fast = None;
        self.active_pass_memo = None;
        self.active_pass_wrote_zeta = false;
        self.active_pass_wrote_color = false;
        self.deferred_fragment_barrier = false;
        if self.active_render_pass.take().is_some() {
            self.zpass.end_query(dev, cb);
            // SAFETY: `cb` is recording with an open dynamic rendering pass started by `cmd_begin_rendering`.
            unsafe { dev.cmd_end_rendering(cb) };
            if self.crash_trail.is_enabled() {
                let step = self.pass_step.take();
                if let Some(ctx) = self.context.as_ref() {
                    self.crash_trail.end(ctx, cb, step);
                }
            }
            if let Some((span, draws, size)) = self.gpu_profiler.pass_span.take() {
                self.gpu_profiler.end(dev, cb, span);
                // Who ended the pass is why it ended.
                let by = std::panic::Location::caller();
                let file = by.file().rsplit(['/', '\\']).next().unwrap_or_default();
                let label = format!(
                    "RP draws={draws} size={}x{} ended_by={file}:{}",
                    size.width,
                    size.height,
                    by.line()
                );
                let submit = self.perf.vk_submits.load(Ordering::Relaxed);
                self.gpu_profiler.label(submit, span, label);
            }
            if self.use_general_resident_layout {
                cmd_post_render_pass_general_barrier(dev, cb);
            }
        }
    }

    #[inline]
    pub(super) fn reset_bound_compute_state(&mut self) {
        self.bound_compute_pipeline = vk::Pipeline::null();
        self.bound_compute_set0 = None;
        self.bound_compute_heap_set = (vk::PipelineLayout::null(), vk::DescriptorSet::null());
        self.bound_instance_id_offset = None;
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
            && !entry.deferred_leftover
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

    /// Honors a guest 3D barrier (`WAIT_FOR_IDLE` or `FRAGMENT_BARRIER`). `FRAGMENT_BARRIER` is
    /// deferred until a subsequent draw in the same pass actually samples an active attachment or
    /// depends on shader stores; `WAIT_FOR_IDLE` closes any open pass and publishes pending writes.
    pub(crate) fn record_graphics_barrier(&mut self, kind: super::GraphicsBarrierKind) -> Res<()> {
        match kind {
            super::GraphicsBarrierKind::Fragment => {
                if self.active_render_pass.is_some()
                    || self.gfx_wrote_general_surface
                    || !self.gfx_dirty_ssbos.is_empty()
                {
                    self.deferred_fragment_barrier = true;
                }
                Ok(())
            }
            super::GraphicsBarrierKind::WaitForIdle => {
                let has_pending_writes = !self.cp_dirty_surfaces.is_empty()
                    || !self.cp_dirty_ssbos.is_empty()
                    || self.cp_dirty_any_inline
                    || self.gfx_wrote_general_surface
                    || !self.gfx_dirty_ssbos.is_empty()
                    || !self.writes_unseen_by_draws.0.is_empty();
                if !has_pending_writes {
                    // No compute/storage/inline writes are pending: the only in-flight GPU work
                    // is the active render pass's color/depth attachments, which stay coherent in
                    // raster order unless a subsequent draw samples an active attachment (handled
                    // lazily by `deferred_fragment_barrier`).
                    if self.active_render_pass.is_some() {
                        self.deferred_fragment_barrier = true;
                    }
                    return Ok(());
                }
                self.deferred_fragment_barrier = false;
                if let Some(cb) = self.pending_cb {
                    let dev = {
                        let ctx = self.context.as_ref().ok_or_else(finished_err)?;
                        let (_, dev) = dev_handles(ctx)?;
                        dev.clone()
                    };
                    if self.active_render_pass.is_some() {
                        super::resident_draw::record_rp_end_cause(0);
                        self.end_active_render_pass(&dev, cb);
                    }
                    self.flush_pending_cp_barriers_all(&dev, cb);
                }
                Ok(())
            }
        }
    }

    #[inline]
    pub(super) fn clear_pending_coherence(&mut self) {
        self.pending_coherence_epochs.clear();
        if !self.pending_coherence_stamps.is_empty() {
            self.pending_coherence_stamps.clear();
        }
    }

    pub(super) fn apply_coherence_with_rollback_by_handle(
        &mut self,
        handle: ImageHandle,
        epoch: Option<u64>,
        stamps: &Arc<[(PageIndex, ContentEpoch)]>,
    ) {
        if epoch.is_none() && stamps.is_empty() {
            return;
        }
        let mut changed = false;
        if let Some(entry) = self.resident_surfaces.get_mut_by_handle(handle) {
            let has_effective_stamps = !stamps.is_empty() || !entry.page_stamps.is_empty();
            let epoch_changed =
                has_effective_stamps && epoch.is_some() && entry.region_write_epoch != epoch;
            let stamps_changed = !stamps.is_empty()
                && !Arc::ptr_eq(&entry.page_stamps, stamps)
                && entry.page_stamps.as_ref() != stamps.as_ref();
            if epoch_changed {
                self.pending_coherence_epochs
                    .push((handle, entry.region_write_epoch));
                entry.region_write_epoch = epoch;
                changed = true;
            }
            if stamps_changed {
                self.pending_coherence_stamps
                    .push((handle, Arc::clone(&entry.page_stamps)));
                entry.page_stamps = Arc::clone(stamps);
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
        let Some(handle) = self.resident_surfaces.handle_for_key(key) else {
            return;
        };
        self.apply_coherence_with_rollback_by_handle(handle, epoch, stamps);
    }

    pub(super) fn rollback_pending_coherence(&mut self) {
        let mut changed = false;
        for (handle, prev_epoch) in self.pending_coherence_epochs.drain(..).rev() {
            if let Some(entry) = self.resident_surfaces.get_mut_by_handle(handle)
                && entry.region_write_epoch != prev_epoch
            {
                entry.region_write_epoch = prev_epoch;
                changed = true;
            }
        }
        for (handle, prev_stamps) in self.pending_coherence_stamps.drain(..).rev() {
            if let Some(entry) = self.resident_surfaces.get_mut_by_handle(handle)
                && entry.page_stamps.as_ref() != prev_stamps.as_ref()
            {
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
            let t0 = self.perf.start_timer();
            wait_timeline_semaphore_raw(dev, h.timeline_semaphore, front.fence)
                .map_err(|e| vk_err("vkWaitSemaphores", e))?;
            Vk3dPerfAtomics::add_ns_opt(&self.perf.vk_submit_wait_ns, t0);
            completed = front.fence.get();
        }
        self.last_completed_timeline = self.last_completed_timeline.max(completed);
        if let Some(heap) = self.bindless_heap.as_mut() {
            heap.on_fence_completed(completed);
        }
        let mut popped_any = false;
        while let Some(batch) =
            (self.in_flight_batches).pop_front_if(|front| front.fence.get() <= completed)
        {
            popped_any = true;
            self.free_batch(batch);
        }
        if popped_any {
            self.recompute_oldest_in_flight_ubo_ref();
            // A game that keeps the GPU busy never lets the whole queue go by.
            if self.gpu_profiler.has_all_up_to(completed) {
                self.flush_gpu_prof_timestamps();
            }
        }
        let ctx = self.context.as_ref().ok_or_else(finished_err)?;
        let (_, dev) = dev_handles(ctx)?;
        let counted = self.zpass.settle(dev, completed);
        self.recycle_stale_eager_readbacks(completed);
        if !self.ready_rest_copies.is_empty() {
            let stale_rest_ids: Vec<u64> = self
                .ready_rest_copies
                .iter()
                .filter_map(|(&id, copy)| {
                    let done = copy.fence.is_some_and(|f| f <= completed);
                    let live = self
                        .resident_surfaces
                        .find_by_image_id(id)
                        .is_some_and(|e| {
                            e.content.is_drawn() && e.content.producer_gen() == copy.producer_gen
                        });
                    (done && !live).then_some(id)
                })
                .collect();
            if !stale_rest_ids.is_empty()
                && let Some(ctx) = self.context.as_ref()
            {
                for id in stale_rest_ids {
                    if let Some(copy) = self.ready_rest_copies.remove(&id) {
                        if self.ready_rest_staging_pool.len()
                            < super::hand_over::MAX_READY_REST_STAGING_POOL
                        {
                            self.ready_rest_staging_pool.push(copy.staging);
                        } else {
                            copy.staging.destroy(ctx);
                        }
                    }
                }
            }
        }
        if !self.hand_over_created_batch.is_empty() {
            let surfaces = &self.resident_surfaces;
            self.hand_over_created_batch
                .retain(|&id, _| surfaces.find_by_image_id(id).is_some());
        }
        counted
    }

    #[inline]
    fn recompute_oldest_in_flight_ubo_ref(&mut self) {
        let mut min_dyn: Option<u64> = None;
        let mut min_static: Option<u64> = None;
        let mut min_back: Option<u64> = None;
        let mut min_front: Option<u64> = None;
        for b in &self.in_flight_batches {
            if let Some(m) = b.ubo_ring_min_ref_abs {
                min_dyn = Some(min_dyn.map_or(m, |cur| cur.min(m)));
            }
            if let Some(m) = b.ubo_static_min_ref_abs {
                min_static = Some(min_static.map_or(m, |cur| cur.min(m)));
            }
            if let Some(m) = b.ubo_back_min_ref_abs {
                min_back = Some(min_back.map_or(m, |cur| cur.min(m)));
            }
            if let Some(m) = b.ubo_front_min_ref_abs {
                min_front = Some(min_front.map_or(m, |cur| cur.min(m)));
            }
        }
        self.oldest_in_flight_ubo_ref_abs = min_dyn;
        self.oldest_in_flight_ubo_static_ref_abs = min_static;
        self.oldest_in_flight_ubo_back_ref_abs = min_back;
        self.oldest_in_flight_ubo_front_ref_abs = min_front;
        let effective_back_min = match (min_back, self.ubo_ring.batch_back_min_ref_abs()) {
            (Some(a), Some(b)) => Some(a.min(b)),
            (a, b) => a.or(b),
        };
        // Every unconsumed draw still queued in FIFO channels was produced at or after
        // `last_consumed_*_end_abs`, so any same-submit reuse it carries is at
        // `>= last_consumed_*_end_abs - *_UBO_REUSE_WINDOW`. Taking the minimum of that
        // channel floor with live GPU/pending refs makes overwrite impossible even across batches.
        let back_channel_floor = self
            .ubo_ring
            .last_consumed_back_end_abs()
            .saturating_sub(crate::upload_arena::BACK_UBO_REUSE_WINDOW);
        let oldest_live_back =
            effective_back_min.map_or(back_channel_floor, |m| m.min(back_channel_floor));
        self.ubo_ring.publish_back_safe_end(
            oldest_live_back.saturating_add(crate::upload_arena::BACK_UBO_RING_BYTES),
        );
        let effective_front_min = match (min_front, self.ubo_ring.batch_front_min_ref_abs()) {
            (Some(a), Some(b)) => Some(a.min(b)),
            (a, b) => a.or(b),
        };
        let front_channel_floor = self
            .ubo_ring
            .last_consumed_front_end_abs()
            .saturating_sub(crate::upload_arena::FRONT_UBO_REUSE_WINDOW);
        let oldest_live_front =
            effective_front_min.map_or(front_channel_floor, |m| m.min(front_channel_floor));
        self.ubo_ring.publish_front_safe_end(
            oldest_live_front.saturating_add(crate::upload_arena::FRONT_UBO_RING_BYTES),
        );
    }

    /// Ensures `self.ubo_ring` has at least `need_bytes` of safe non-overlapping headroom in its
    /// dynamic ring and `256 KiB` in its static slab, returning `(dyn_safe_end, static_safe_end)`.
    #[inline]
    pub(super) fn ensure_ubo_ring_headroom(&mut self, need_bytes: u64) -> Res<(u64, u64)> {
        const STATIC_HEADROOM_BYTES: u64 = 256 * 1024;
        let ring_size = self.ubo_ring.size_bytes();
        let head = self.ubo_ring.head_abs();
        let effective_min = match (
            self.oldest_in_flight_ubo_ref_abs,
            self.ubo_ring.batch_min_ref_abs(),
        ) {
            (Some(a), Some(b)) => Some(a.min(b)),
            (a, b) => a.or(b),
        };
        let safe_end = effective_min.map_or(u64::MAX, |m| m.saturating_add(ring_size));

        let static_size = self.ubo_ring.static_size_bytes();
        let static_head = self.ubo_ring.static_head_abs();
        let effective_static_min = match (
            self.oldest_in_flight_ubo_static_ref_abs,
            self.ubo_ring.batch_static_min_ref_abs(),
        ) {
            (Some(a), Some(b)) => Some(a.min(b)),
            (a, b) => a.or(b),
        };
        let static_safe_end =
            effective_static_min.map_or(u64::MAX, |m| m.saturating_add(static_size));

        if head.saturating_add(need_bytes) <= safe_end
            && static_head.saturating_add(STATIC_HEADROOM_BYTES) <= static_safe_end
        {
            return Ok((safe_end, static_safe_end));
        }
        self.ensure_ubo_ring_headroom_slow(need_bytes, STATIC_HEADROOM_BYTES)
    }

    #[cold]
    #[inline(never)]
    fn ensure_ubo_ring_headroom_slow(
        &mut self,
        need_bytes: u64,
        static_need_bytes: u64,
    ) -> Res<(u64, u64)> {
        let ring_size = self.ubo_ring.size_bytes();
        let static_size = self.ubo_ring.static_size_bytes();
        loop {
            let head = self.ubo_ring.head_abs();
            let oldest_in_flight = self.oldest_in_flight_ubo_ref_abs;
            let cur_batch_min = self.ubo_ring.batch_min_ref_abs();
            let effective_min = match (oldest_in_flight, cur_batch_min) {
                (Some(a), Some(b)) => Some(a.min(b)),
                (a, b) => a.or(b),
            };
            let safe_end = effective_min.map_or(u64::MAX, |m| m.saturating_add(ring_size));

            let static_head = self.ubo_ring.static_head_abs();
            let oldest_static = self.oldest_in_flight_ubo_static_ref_abs;
            let cur_static_min = self.ubo_ring.batch_static_min_ref_abs();
            let effective_static_min = match (oldest_static, cur_static_min) {
                (Some(a), Some(b)) => Some(a.min(b)),
                (a, b) => a.or(b),
            };
            let static_safe_end =
                effective_static_min.map_or(u64::MAX, |m| m.saturating_add(static_size));

            let dyn_ok = head.saturating_add(need_bytes) <= safe_end;
            let static_ok = static_head.saturating_add(static_need_bytes) <= static_safe_end;
            if dyn_ok && static_ok {
                return Ok((safe_end, static_safe_end));
            }
            let can_recycle_dyn = !dyn_ok
                && oldest_in_flight.is_some()
                && oldest_in_flight.unwrap_or(u64::MAX) <= cur_batch_min.unwrap_or(u64::MAX);
            let can_recycle_static = !static_ok
                && oldest_static.is_some()
                && oldest_static.unwrap_or(u64::MAX) <= cur_static_min.unwrap_or(u64::MAX);
            if can_recycle_dyn || can_recycle_static {
                self.recycle_completed_in_flight_batches(true)?;
                continue;
            }
            if self.pending_cb.is_some() {
                self.submit_pending_batch_async()?;
                continue;
            }
            return Ok((safe_end, static_safe_end));
        }
    }

    /// Changes the persistent pool after it refused a set, which a driver that counts bytes does
    /// long before [`MAX_PERSISTENT_DESC_POOL_ALLOCS_BEFORE_ROTATE`]. A pool that gave only a few
    /// sets is not full: a new one would refuse the same set, as every pool does after a device loss.
    pub(super) fn retire_full_persistent_desc_pool(&mut self) {
        if self.persistent_desc_pool_allocs >= MIN_PERSISTENT_DESC_POOL_ALLOCS_OF_A_FULL_ONE {
            self.retire_persistent_desc_pool();
        }
    }

    /// Retires the current `persistent_desc_pool` (reset after GPU fence completion) and clears
    /// `persistent_desc_cache` so newly-allocated sets never reference destroyed/reused handles.
    pub(super) fn retire_persistent_desc_pool(&mut self) {
        super::descriptors::record_pers_rotate();
        self.persistent_desc_cache.clear();
        self.persistent_desc_pool_allocs = 0;
        let old = std::mem::replace(&mut self.persistent_desc_pool, vk::DescriptorPool::null());
        if old != vk::DescriptorPool::null() {
            if self.pending_cb.is_some() {
                self.pending_retired_persistent_pools.push(old);
            } else if let Some(last) = self.in_flight_batches.back_mut() {
                last.retired_persistent_pools.push(old);
            } else if let Some(ctx) = self.context.as_ref()
                && let Ok((_, dev)) = dev_handles(ctx)
            {
                // SAFETY: No pending or in-flight batch references `old`.
                let _ = unsafe {
                    dev.reset_descriptor_pool(old, vk::DescriptorPoolResetFlags::empty())
                };
                self.free_persistent_desc_pools.push(old);
            }
        }
        if let Some(pool) = self.free_persistent_desc_pools.pop() {
            self.persistent_desc_pool = pool;
        } else if let Some(ctx) = self.context.as_ref()
            && let Ok((_, dev)) = dev_handles(ctx)
            && let Ok(pool) = create_persistent_descriptor_pool(dev)
        {
            self.persistent_desc_pool = pool;
        }
    }

    /// Makes what `batch`, whose fence completed, holds of use to others.
    fn free_batch(&mut self, mut batch: InFlightBatch) {
        let t_ret = self.perf.start_timer();
        self.recycle_transient(&mut batch.transient);
        if let Some(ctx) = self.context.as_ref()
            && let Ok((_, dev)) = dev_handles(ctx)
        {
            if let Some(mut arena) = batch.upload_arena {
                arena.reset(ctx);
                self.free_arenas.push(arena);
            }
            if let Some(pool) = batch.desc_pool {
                if pool != vk::DescriptorPool::null() {
                    let flags = vk::DescriptorPoolResetFlags::empty();
                    // SAFETY: `batch.fence` completed, so no GPU work references `pool`.
                    let _ = unsafe { dev.reset_descriptor_pool(pool, flags) };
                    self.free_desc_pools.push(pool);
                }
            }
            for pool in batch.retired_persistent_pools {
                if pool != vk::DescriptorPool::null() {
                    let flags = vk::DescriptorPoolResetFlags::empty();
                    // SAFETY: `batch.fence` completed, so no GPU work references `pool`.
                    let _ = unsafe { dev.reset_descriptor_pool(pool, flags) };
                    self.free_persistent_desc_pools.push(pool);
                }
            }
        }
        Vk3dPerfAtomics::add_ns_opt(&self.perf.wk_retire_ns, t_ret);
        self.free_cbs.push(batch.cb);
        if let Some(ucb) = batch.upload_cb {
            self.free_cbs.push(ucb);
        }
        self.free_transients.push(batch.transient);
    }

    pub(super) fn retire_resident_surfaces(
        &mut self,
        retired: Vec<ResidentSurfaceEntry>,
    ) -> Res<()> {
        if retired.is_empty() {
            return Ok(());
        }
        if !self.pending_surface_clears.is_empty() {
            self.pending_surface_clears
                .retain(|pc| !retired.iter().any(|r| r.handle == Some(pc.handle)));
        }
        let mut real_retired = Vec::with_capacity(retired.len());
        for entry in retired {
            if entry.deferred_leftover {
                self.release_deferred_rest(entry.image_id, &mut real_retired);
            } else {
                real_retired.push(entry);
            }
        }
        if real_retired.is_empty() {
            return Ok(());
        }
        let retired = real_retired;
        // Both `feedback_copy_cache` and `mip_chain_cache` own `PooledFeedbackImage`s keyed by
        // physical backing span and validate `(image_id, producer_gen)` / `RecentChanges`, so
        // keeping both alive across hand-overs avoids redundant pool churn and `BindlessHeap` /
        // persistent descriptor invalidation.
        let hits_last_presented = matches!(
            &self.last_presented,
            LastPresentedSource::Resident { key, .. } if retired.iter().any(|r| r.key == *key)
        );
        let hits_in_flight_present = self.swapchain.as_ref().is_some_and(|sc| {
            retired
                .iter()
                .any(|r| sc.references_in_flight_image(r.image))
        });
        if hits_last_presented || hits_in_flight_present {
            self.wait_swapchain_idle()?;
            if hits_last_presented {
                self.last_presented = LastPresentedSource::None;
            }
        }
        // Retired surfaces keep their `VkImageView`s alive in `SurfaceImagePool`; descriptor
        // caches are invalidated in `recycle_transient` / `destroy_transient` right before actual
        // Vulkan destruction.
        self.retire(DrawTransient {
            retired_surfaces: retired,
            ..DrawTransient::empty()
        });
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
        let t0 = self.perf.start_timer();
        wait_timeline_semaphore_raw(dev, h.timeline_semaphore, target_fence)
            .map_err(|e| vk_err("vkWaitSemaphores", e))?;
        Vk3dPerfAtomics::add_ns_opt(&self.perf.vk_submit_wait_ns, t0);
        self.last_completed_timeline = self.last_completed_timeline.max(target_fence.get());
        if let Some(heap) = self.bindless_heap.as_mut() {
            heap.on_fence_completed(u64::MAX);
        }
        while let Some(batch) = self.in_flight_batches.pop_front() {
            self.free_batch(batch);
        }
        self.oldest_in_flight_ubo_ref_abs = None;
        self.oldest_in_flight_ubo_static_ref_abs = None;
        self.oldest_in_flight_ubo_back_ref_abs = None;
        self.oldest_in_flight_ubo_front_ref_abs = None;
        self.recompute_oldest_in_flight_ubo_ref();
        self.wait_side_queue_idle()?;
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

    /// Opens a GPU profile span for one operation of the submit being recorded, when its window
    /// asks for them. `cb` must be recording outside any render pass.
    pub(super) fn begin_operation_profile(
        &mut self,
        cb: vk::CommandBuffer,
    ) -> Res<Option<(u64, ProfileSpan)>> {
        let submit = self.perf.vk_submits.load(Ordering::Relaxed);
        if !self.gpu_profiler.profiles_operations(submit) {
            return Ok(None);
        }
        let ctx = self.context.as_ref().ok_or_else(finished_err)?;
        let span = self.gpu_profiler.begin(ctx, cb)?;
        Ok(span.map(|span| (submit, span)))
    }

    /// Closes the profiled span of a command buffer about to be submitted.
    fn end_command_buffer_profile(&mut self, dev: &ash::Device, cb: vk::CommandBuffer) {
        super::resident_draw::record_rp_batch_totals(
            self.gpu_prof_pass_begins,
            self.gpu_prof_pass_reuses,
        );
        if let Some(span) = self.gpu_profiler.command_buffer_span.take() {
            self.gpu_profiler.end(dev, cb, span);
            let label = format!(
                "CB_TOTAL ops={} pass_begins={} pass_reuses={}",
                self.pending_ops, self.gpu_prof_pass_begins, self.gpu_prof_pass_reuses
            );
            let submit = self.perf.vk_submits.load(Ordering::Relaxed);
            self.gpu_profiler.label(submit, span, label);
            self.gpu_profiler.last_fence = self.fence_seq.get().saturating_add(1);
        }
    }

    /// Returns the highest side-queue timeline value observed as completed so far.
    #[must_use]
    pub(crate) fn last_completed_side_timeline(&self) -> u64 {
        self.side_queue
            .as_ref()
            .map_or(0, super::side_queue::SideCopyQueue::last_completed)
    }

    /// Queries the side-queue timeline semaphore counter once, returning 0 when unavailable.
    pub(crate) fn query_completed_side_timeline(&mut self) -> Res<u64> {
        let Some(ctx) = self.context.as_ref() else {
            return Ok(self.last_completed_side_timeline());
        };
        let (_, dev) = dev_handles(ctx)?;
        let Some(sq) = self.side_queue.as_mut() else {
            return Ok(0);
        };
        sq.query_completed(dev)
    }

    /// Waits for all in-flight `SideCopyQueue` buffer readbacks to finish, if any.
    pub(super) fn wait_side_queue_idle(&mut self) -> Res<()> {
        let Some(ctx) = self.context.as_ref() else {
            return Ok(());
        };
        let (_, dev) = dev_handles(ctx)?;
        let Some(sq) = self.side_queue.as_mut() else {
            return Ok(());
        };
        if !sq.is_idle_known() {
            sq.wait_idle(dev)?;
        }
        Ok(())
    }

    /// Returns the live Vulkan device and side-queue timeline semaphore for off-worker waits.
    #[must_use]
    pub(crate) fn side_timeline_wait_handle(&self) -> Option<(Arc<ash::Device>, vk::Semaphore)> {
        let ctx = self.context.as_ref()?;
        let (_, dev) = dev_handles(ctx).ok()?;
        let sq = self.side_queue.as_ref()?;
        Some(sq.wait_handle(dev))
    }

    /// Returns the highest timeline semaphore value observed as completed so far.
    #[must_use]
    pub(crate) const fn last_completed_timeline(&self) -> u64 {
        self.last_completed_timeline
    }

    /// Fence of the last batch that went to the GPU.
    pub(crate) const fn last_sent_fence(&self) -> u64 {
        self.fence_seq.get()
    }

    /// Queries the Vulkan timeline semaphore counter once and updates `last_completed_timeline`.
    pub(crate) fn query_completed_timeline(&mut self) -> Res<u64> {
        let Some(ctx) = self.context.as_ref() else {
            return Ok(self.last_completed_timeline);
        };
        let (h, dev) = dev_handles(ctx)?;
        // SAFETY: `h.timeline_semaphore` is live for the lifetime of `ctx`.
        let completed = unsafe { dev.get_semaphore_counter_value(h.timeline_semaphore) }
            .map_err(|e| vk_err("vkGetSemaphoreCounterValue", e))?;
        self.last_completed_timeline = self.last_completed_timeline.max(completed);
        Ok(self.last_completed_timeline)
    }

    /// Returns the number of operations recorded into the currently open command-buffer batch.
    pub(crate) const fn pending_ops(&self) -> u32 {
        self.pending_ops
    }

    /// Returns `true` when the open command buffer is currently inside an active Vulkan render pass.
    pub(crate) const fn has_active_render_pass(&self) -> bool {
        self.active_render_pass.is_some()
    }

    /// Returns `true` when any direct-indexed indirect list slot references a live resident buffer.
    #[cfg_attr(not(test), expect(dead_code, reason = "retained for list-slot diagnostics"))]
    pub(crate) fn has_direct_list_slots(&self) -> bool {
        self.list_slots.has_direct_indexed()
    }

    /// Returns the resident SSBO `content_id` bound directly to `slot`, if any.
    #[inline]
    pub(crate) fn direct_list_slot_content_id(&self, slot: u32) -> Option<u64> {
        self.list_slots.direct_indexed_content_id(slot)
    }

    /// Returns `true` when at least one dirty history-predicted SSBO has not yet had its current
    /// `write_gen` submitted with an eager DMA readback copy (regardless of whether `pending_cb`
    /// is currently open).
    pub(crate) fn has_unsubmitted_eager_ssbo_readbacks(&self) -> bool {
        self.resident_ssbos.without_early_copy().next().is_some()
    }

    /// Returns `true` when `pending_cb` contains at least one dirty history-predicted SSBO whose
    /// current `write_gen` has not yet been submitted with an eager DMA readback copy.
    pub(crate) fn has_pending_eager_ssbo_readbacks(&self) -> bool {
        self.pending_cb.is_some() && self.has_unsubmitted_eager_ssbo_readbacks()
    }

    /// Submits `pending_cb` asynchronously when the worker is about to block waiting for messages
    /// and either an eager SSBO readback is pending (after a short coalescing floor so micro-bubbles
    /// in the worker queue don't fracture batches) or enough non-render-pass ops accumulated.
    pub(crate) fn maybe_submit_idle_batch(&mut self) -> Res<()> {
        const IDLE_EAGER_MIN_INTERVAL_RP: std::time::Duration =
            std::time::Duration::from_micros(1200);
        const IDLE_EAGER_MIN_INTERVAL_NON_RP: std::time::Duration =
            std::time::Duration::from_micros(450);
        const IDLE_REPORT_MIN_INTERVAL_RP: std::time::Duration =
            std::time::Duration::from_micros(1200);
        const IDLE_REPORT_MIN_INTERVAL: std::time::Duration =
            std::time::Duration::from_micros(100);
        if self.pending_cb.is_none() {
            return Ok(());
        }
        if self.has_pending_eager_ssbo_readbacks() {
            let _ = self.try_submit_all_ready_eager_ssbos_on_side_queue();
            if self.has_pending_eager_ssbo_readbacks() {
                let min_interval = if self.active_render_pass.is_some() {
                    IDLE_EAGER_MIN_INTERVAL_RP
                } else {
                    IDLE_EAGER_MIN_INTERVAL_NON_RP
                };
                if self
                    .last_submit_at
                    .is_none_or(|t| t.elapsed() >= min_interval)
                {
                    self.submit_pending_batch_async_with_cause(SubmitCause::IdleEager)?;
                }
            }
        } else if self.zpass.ledger.records_report_of(None) {
            let min_interval = if self.active_render_pass.is_some() {
                IDLE_REPORT_MIN_INTERVAL_RP
            } else {
                IDLE_REPORT_MIN_INTERVAL
            };
            if self
                .last_submit_at
                .is_none_or(|t| t.elapsed() >= min_interval)
            {
                self.submit_recorded_reports()?;
            }
        } else if self.cpu_copies.has_unsubmitted() {
            let min_interval = if self.active_render_pass.is_some() {
                IDLE_REPORT_MIN_INTERVAL_RP
            } else {
                IDLE_REPORT_MIN_INTERVAL
            };
            if self
                .last_submit_at
                .is_none_or(|t| t.elapsed() >= min_interval)
            {
                self.submit_pending_batch_async_with_cause(SubmitCause::CpuCopy)?;
            }
        } else if self.pending_ops >= 256 && self.active_render_pass.is_none() {
            self.submit_pending_batch_async_with_cause(SubmitCause::IdleOps)?;
        }
        Ok(())
    }

    /// Submits one coalesced eager DMA readback batch if any history-predicted dirty SSBO is
    /// awaiting copy (called at compute-to-graphics phase boundaries or `EndSubmitEagerLand`).
    pub(crate) fn submit_if_eager_ssbo_pending(&mut self, cause: SubmitCause) -> Res<()> {
        if self.has_unsubmitted_eager_ssbo_readbacks() {
            let _ = self.try_submit_all_ready_eager_ssbos_on_side_queue();
            if self.has_unsubmitted_eager_ssbo_readbacks() {
                let _ = self.acquire_batched_command_buffer()?;
                let _ = self.submit_pending_batch_async_inner(EagerSkip::None, cause)?;
            }
        }
        Ok(())
    }

    pub(crate) fn submit_pending_batch_async(&mut self) -> Res<()> {
        self.submit_pending_batch_async_with_cause(SubmitCause::Other)
    }

    pub(crate) fn submit_pending_batch_async_with_cause(&mut self, cause: SubmitCause) -> Res<()> {
        let _ = self.submit_pending_batch_async_inner(EagerSkip::None, cause)?;
        Ok(())
    }

    #[expect(
        clippy::too_many_lines,
        reason = "the submit order of eager copies, fences and recycling is the contract"
    )]
    pub(super) fn submit_pending_batch_async_inner(
        &mut self,
        skip_eager: EagerSkip<'_>,
        cause: SubmitCause,
    ) -> Res<Option<GpuFenceSeq>> {
        if !self.pending_surface_clears.is_empty() {
            self.flush_all_pending_surface_clears()?;
        }
        let Some(cb) = self.pending_cb else {
            return Ok(None);
        };
        // `early-no-flush`: coalesce eager readback copies for history-predicted dirty SSBOs into
        // this batch right before submission so zero extra `vkQueueSubmit`s are forced. Only the
        // exact disjoint `dirty_spans` are packed into staging (never the unmapped/clean gaps).
        let eager_jobs: Vec<EagerReadbackJob> = if matches!(skip_eager, EagerSkip::All) {
            Vec::new()
        } else {
            let buffers = self.resident_ssbos.without_early_copy();
            buffers
                .filter(|(cid, _)| !matches!(skip_eager, EagerSkip::Ids(ids) if ids.contains(cid)))
                .filter_map(|(cid, buf)| Some((cid, buf.entry.buffer, buf.plan_early_copy()?)))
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
            staged_eager.reserve(eager_jobs.len());
            let mut regions: Vec<vk::BufferCopy> = Vec::new();
            for (cid, vk_buf, plan) in eager_jobs {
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
                            for (_, PendingEagerSsboReadback { staging: b, .. }) in
                                staged_eager.drain(..)
                            {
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
                regions.reserve(plan.spans.len());
                for &(start, end, stg_off) in &plan.spans {
                    regions.push(vk::BufferCopy {
                        src_offset: start as u64,
                        dst_offset: stg_off,
                        size: (end.saturating_sub(start)) as u64,
                    });
                }
                // SAFETY: `vk_buf` and `stg.buffer` are live and all copy ranges are bounds-checked.
                unsafe { dev.cmd_copy_buffer(cb, vk_buf, stg.buffer, &regions) };
                self.pending_reads.copy_buffer(cid);
                let applied_overlay_patch_seq = self.last_applied_overlay_patch_seq();
                let early = PendingEagerSsboReadback {
                    plan,
                    // Known once it is submitted.
                    fence: u64::MAX,
                    on_side_queue: false,
                    staging: stg,
                    applied_overlay_patch_seq,
                    refused: false,
                };
                staged_eager.push((cid, early));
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
        let submit_res = self.submit_async(cb, cause);
        let (next_fence, upload_cb) = match submit_res {
            Ok((f, ucb)) => {
                if let Some(heap) = self.bindless_heap.as_mut() {
                    heap.on_batch_submitted(f.get());
                }
                self.clear_pending_coherence();
                for (cid, mut early) in staged_eager {
                    early.fence = f.get();
                    if let Some(old) = self.resident_ssbos.eager_readbacks.insert(cid, early) {
                        self.pending_transient.owned_buffers.push(old.staging);
                    }
                }
                for copy in self.ready_rest_copies.values_mut() {
                    if copy.fence.is_none() {
                        copy.fence = Some(f.get());
                    }
                }
                (f, ucb)
            }
            Err(err) => {
                if let Some(ctx) = self.context.as_ref() {
                    for (_, PendingEagerSsboReadback { staging, .. }) in staged_eager {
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
                let gone = std::mem::replace(&mut self.pending_transient, DrawTransient::empty());
                self.retire(gone);
                self.batch_retained_pipelines.clear();
                self.reset_all_draw_pools_on_error();
                self.pending_ops = 0;
                return Err(err);
            }
        };
        // Keep `upload_arena`, `reusable_desc_pool`, `uniform_keep_cache`, and `desc_set_cache`
        // hot across intra-frame submits (e.g. `IdleEager`, `EagerEnd`, `QuietReport`), rotating
        // them only on `Present` or when capacity/fallback requires a fresh pool/arena. Because
        // both are strictly append-only during a frame and are only retired with the fence of the
        // rotating submit, all earlier submits referencing them have completed before reset.
        let rotate_pools = matches!(cause, SubmitCause::Present)
            || self.pending_transient.desc_pool != vk::DescriptorPool::null()
            || self.reusable_desc_pool_allocs >= MAX_REUSABLE_DESC_POOL_ALLOCS_BEFORE_ROTATE
            || !self
                .upload_arena
                .has_room(MIN_BATCH_UPLOAD_HEADROOM_BYTES, 1);
        let (old_desc_pool, old_arena) = if rotate_pools {
            let p = std::mem::replace(&mut self.reusable_desc_pool, vk::DescriptorPool::null());
            let a = std::mem::take(&mut self.upload_arena);
            self.desc_set_cache.clear();
            self.reusable_desc_pool_allocs = 0;
            (Some(p), Some(a))
        } else {
            (None, None)
        };
        let old_transient = std::mem::replace(&mut self.pending_transient, DrawTransient::empty());
        let (
            ubo_ring_min_ref_abs,
            ubo_static_min_ref_abs,
            ubo_back_min_ref_abs,
            ubo_front_min_ref_abs,
        ) = self.ubo_ring.take_batch_watermarks();
        let retired_persistent_pools = std::mem::take(&mut self.pending_retired_persistent_pools);
        self.batch_retained_pipelines.clear();
        self.pending_ops = 0;
        if let Some(m) = ubo_ring_min_ref_abs {
            self.oldest_in_flight_ubo_ref_abs = Some(
                self.oldest_in_flight_ubo_ref_abs
                    .map_or(m, |cur| cur.min(m)),
            );
        }
        if let Some(m) = ubo_static_min_ref_abs {
            self.oldest_in_flight_ubo_static_ref_abs = Some(
                self.oldest_in_flight_ubo_static_ref_abs
                    .map_or(m, |cur| cur.min(m)),
            );
        }
        if let Some(m) = ubo_back_min_ref_abs {
            self.oldest_in_flight_ubo_back_ref_abs = Some(
                self.oldest_in_flight_ubo_back_ref_abs
                    .map_or(m, |cur| cur.min(m)),
            );
        }
        if let Some(m) = ubo_front_min_ref_abs {
            self.oldest_in_flight_ubo_front_ref_abs = Some(
                self.oldest_in_flight_ubo_front_ref_abs
                    .map_or(m, |cur| cur.min(m)),
            );
        }
        self.in_flight_batches.push_back(InFlightBatch {
            cb,
            upload_cb,
            desc_pool: old_desc_pool,
            retired_persistent_pools,
            upload_arena: old_arena,
            ubo_ring_min_ref_abs,
            ubo_static_min_ref_abs,
            ubo_back_min_ref_abs,
            ubo_front_min_ref_abs,
            transient: old_transient,
            fence: next_fence,
        });
        let must_wait =
            self.free_cbs.is_empty() && self.in_flight_batches.len() > MAX_IN_FLIGHT_BATCHES;
        self.recycle_completed_in_flight_batches(must_wait)?;
        self.active_batch_cb = Some(if let Some(cb) = self.free_cbs.pop() {
            cb
        } else {
            self.alloc_primary_command_buffer()?
        });
        if let Some(transient) = self.free_transients.pop() {
            self.pending_transient = transient;
        }
        if rotate_pools {
            self.upload_arena = self.free_arenas.pop().unwrap_or_default();
            self.reusable_desc_pool = if let Some(pool) = self.free_desc_pools.pop() {
                pool
            } else {
                let ctx = self.context.as_ref().ok_or_else(finished_err)?;
                let (_, dev) = dev_handles(ctx)?;
                create_reusable_descriptor_pool(dev)?
            };
        }
        Ok(Some(next_fence))
    }

    pub(crate) fn flush_pending_batch(&mut self) -> Res<()> {
        self.flush_pending_batch_with_cause(SubmitCause::Other)
    }

    pub(crate) fn flush_pending_batch_with_cause(&mut self, cause: SubmitCause) -> Res<()> {
        if !self.pending_surface_clears.is_empty() {
            self.flush_all_pending_surface_clears()?;
        }
        if self.pending_cb.is_some() {
            self.submit_pending_batch_async_with_cause(cause)?;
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
        if !(self.upload_arena).has_room(MIN_BATCH_UPLOAD_HEADROOM_BYTES, 1) {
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
        if self.gfx_wrote_general_surface || !self.gfx_dirty_ssbos.is_empty() {
            pending.0 |= Stg::ALL_GRAPHICS;
            pending.1 |= Acc::SHADER_WRITE | self.capture_writes();
        }
        self.cp_dirty_surfaces.clear();
        self.cp_dirty_ssbos.clear();
        self.cp_dirty_any_inline = false;
        self.gfx_wrote_general_surface = false;
        self.gfx_dirty_ssbos.clear();
        pending
    }

    /// Flushes pending write barriers needed before a graphics draw: always flushes compute,
    /// storage-image, and unseen writes, while deferring per-SSBO graphics writes unless this draw
    /// reads one of those dirty SSBOs via a non-RW path (VB/IB/UBO/indirect/texel/RO-SSBO).
    pub(super) fn flush_pending_cp_barriers_for_draw(
        &mut self,
        dev: &ash::Device,
        cb: vk::CommandBuffer,
        non_rw_reads: &[u64],
    ) {
        let must_flush = !self.cp_dirty_surfaces.is_empty()
            || !self.cp_dirty_ssbos.is_empty()
            || self.cp_dirty_any_inline
            || self.gfx_wrote_general_surface
            || !self.writes_unseen_by_draws.0.is_empty()
            || (!self.gfx_dirty_ssbos.is_empty()
                && non_rw_reads
                    .iter()
                    .any(|id| self.gfx_dirty_ssbos.contains(id)));
        if must_flush {
            self.flush_pending_cp_barriers_all(dev, cb);
        }
    }

    fn wait_for_writes(
        &mut self,
        dev: &ash::Device,
        cb: vk::CommandBuffer,
        (writers, write_access): (Stg, Acc),
        (readers, read_access): (Stg, Acc),
    ) {
        if writers.is_empty() {
            return;
        }
        if self.active_render_pass.is_some() {
            super::resident_draw::record_rp_end_cause(1);
            self.end_active_render_pass(dev, cb);
        }
        let mem_bar = vk::MemoryBarrier::default()
            .src_access_mask(write_access)
            .dst_access_mask(read_access);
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
        self.pending_reads.barrier(writers, readers);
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
            .bitor(Acc::INDIRECT_COMMAND_READ)
            .bitor(self.capture_writes());
        // `ALL_COMMANDS` leaves the host out.
        let readers = Stg::ALL_COMMANDS.bitor(Stg::HOST);
        self.wait_for_writes(dev, cb, pending, (readers, reads));
    }

    fn submit_async(
        &mut self,
        cb: vk::CommandBuffer,
        cause: SubmitCause,
    ) -> Res<(GpuFenceSeq, Option<vk::CommandBuffer>)> {
        viberden_frame_trace::point(viberden_frame_trace::Kind::VkSubmit, self.fence_seq.get());
        let t0 = self.perf.start_timer();
        let ctx = self.context.as_ref().ok_or_else(finished_err)?;
        let (h, dev) = dev_handles(ctx)?;
        let dev = dev.clone();
        let queue = h.queue;
        let timeline_semaphore = h.timeline_semaphore;
        let upload_cb = self.pending_upload_cb.take();
        self.resident_ssbos.clear_batch_buf_usage();
        self.list_slots.on_batch_submit();
        self.end_active_render_pass(&dev, cb);
        self.flush_pending_cp_barriers_all(&dev, cb);
        self.end_command_buffer_profile(&dev, cb);
        if let Some(ucb) = upload_cb {
            let (writers, write_access) = buffer_writers(&self.device_limits);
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
            let bar = vk::MemoryBarrier::default()
                .src_access_mask(Acc::TRANSFER_WRITE)
                .dst_access_mask(user_access);
            // SAFETY: `ucb` is recording outside any render pass; publishes all reordered uploads
            // to every stage of the following `cb` in the same `vkQueueSubmit`.
            unsafe {
                dev.cmd_pipeline_barrier(
                    ucb,
                    Stg::TRANSFER,
                    user_stages,
                    vk::DependencyFlags::empty(),
                    std::slice::from_ref(&bar),
                    &[],
                    &[],
                );
            }
            // SAFETY: `ucb` is recording outside any render pass.
            unsafe { dev.end_command_buffer(ucb) }.map_err(|e| vk_err("vkEndCommandBuffer", e))?;
        }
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
        let cbs_two = [upload_cb.unwrap_or(cb), cb];
        let cbs_one = [cb];
        let cbs: &[vk::CommandBuffer] = if upload_cb.is_some() {
            &cbs_two
        } else {
            &cbs_one
        };
        let side_wait = self.side_queue.as_ref().and_then(|sq| sq.peek_main_wait());
        let wait_sems = [side_wait.map_or(vk::Semaphore::null(), |(s, _)| s)];
        let wait_vals = [side_wait.map_or(0, |(_, v)| v)];
        let wait_stages = [Stg::ALL_COMMANDS];
        let mut tl = vk::TimelineSemaphoreSubmitInfo::default().signal_semaphore_values(&vals);
        let mut sub = vk::SubmitInfo::default()
            .command_buffers(cbs)
            .signal_semaphores(&sems);
        if side_wait.is_some() {
            tl = tl.wait_semaphore_values(&wait_vals);
            sub = sub
                .wait_semaphores(&wait_sems)
                .wait_dst_stage_mask(&wait_stages);
        }
        sub = sub.push_next(&mut tl);
        // SAFETY: `cbs` are executable and `timeline_semaphore` (plus optional side semaphore) belong to `dev`.
        unsafe { dev.queue_submit(queue, &[sub], vk::Fence::null()) }
            .map_err(|e| vk_err("vkQueueSubmit", e))?;
        if let Some((_, val)) = side_wait
            && let Some(sq) = self.side_queue.as_mut()
        {
            sq.mark_main_waited(val);
        }
        self.resident_ssbos.on_batch_submitted(next_fence.get());
        self.fence_seq = next_fence;
        self.last_submit_at = Some(std::time::Instant::now());
        if let Some(clock) = &self.clock_hold {
            clock.note_submit();
        }
        self.seal_zpass_of_submission(cb, next_fence);
        self.cpu_copies.seal_unsubmitted(next_fence.get());
        self.perf.vk_submits.fetch_add(1, Ordering::Relaxed);
        if let Some(counter) = self.perf.vk_submits_by_cause.get(cause as usize) {
            counter.fetch_add(1, Ordering::Relaxed);
        }
        Vk3dPerfAtomics::add_ns_opt(&self.perf.wk_sub_ns, t0);
        Ok((next_fence, upload_cb))
    }

    /// Runs `cb`, which has all that was recorded: no batch may be open beside it.
    pub(super) fn submit_and_wait(&mut self, cb: vk::CommandBuffer) -> Res<()> {
        self.submit_and_wait_with_cause(cb, SubmitCause::Other)
    }

    pub(super) fn submit_and_wait_with_cause(
        &mut self,
        cb: vk::CommandBuffer,
        cause: SubmitCause,
    ) -> Res<()> {
        debug_assert!(self.pending_cb.is_none(), "a batch is open");
        let t0 = self.perf.start_timer();
        let sent = self.submit_async(cb, cause);
        if let Some(heap) = self.bindless_heap.as_mut() {
            heap.on_batch_submitted(sent.as_ref().map_or(0, |(fence, _)| fence.get()));
        }
        let (fence, upload_cb) = sent?;
        let ctx = self.context.as_ref().ok_or_else(finished_err)?;
        let (h, dev) = dev_handles(ctx)?;
        let dev = dev.clone();
        let done = wait_timeline_semaphore_raw(&dev, h.timeline_semaphore, fence)
            .map_err(|e| vk_err("vkWaitSemaphores", e));
        Vk3dPerfAtomics::add_ns_opt(&self.perf.vk_submit_wait_ns, t0);
        done?;
        if let Some(ucb) = upload_cb {
            self.free_cbs.push(ucb);
        }
        if let Some(heap) = self.bindless_heap.as_mut() {
            heap.on_fence_completed(fence.get());
        }
        self.zpass.settle(&dev, fence.get())
    }
}
