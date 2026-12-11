//! Vulkan 1.3+ headless frame renderer over `VK_EXT_headless_surface` + `dynamicRendering`
//! (`0.6d3b`, `unsafe-island`, `docs/tasks/lote-0.6d.md` §3.4).
//!
//! Consumes [`RenderPacket`] batches validated by [`RecorderState`], manages GPU resources and
//! [`HeadlessSwapchain`], synchronizes frames with named timeline-semaphore waits (zero
//! `vkDeviceWaitIdle` in the frame path), and returns deterministic RGBA8 readbacks + XXH3 hashes.

use std::cell::Cell;
use std::collections::{BTreeMap, BTreeSet};
use std::fmt;
use std::marker::PhantomData;
use std::ops::BitOr;

use ash::vk::{self, BufferUsageFlags as BufUse, ImageLayout as Lay, MemoryPropertyFlags as Mpf};
use viberden_gpu_core::{PipelineKind, PresentPacket, RenderPacket, ReplayOutcome, Xxh3Hash128};
use viberden_types::{BufferHandle, FrameId, GpuFenceSeq, ImageHandle, PipelineHandle};

use crate::cmd_ops::{
    QuadDrawArgs, ValidatedPresentPlan as Plan, WaitOutcome, classify_wait_result,
    cmd_begin_color_rendering, cmd_copy_buffer_with_barriers, cmd_copy_or_blit_and_readback,
    cmd_draw_quad, cmd_image_barrier, validate_draw_vb_range, validate_frame_present_multiplicity,
    validate_present_bounds, validate_render_pass_init, validate_upload_range,
    wait_timeline_semaphore_raw,
};
use crate::context_probe::vk_err;
use crate::resources::{
    VkBufferEntry, VkImageEntry, create_quad_pipeline, create_quad_pipeline_layout, dev_handles,
};
use crate::swapchain::{HeadlessSwapchain, ensure_swapchain};
use crate::{
    DriverVersion, RecordedAction as A, RecorderState, SwapchainHookState, ValidationReport,
    VkBackendError as E, VkHeadlessContext,
};

#[derive(Default)]
struct PendingImageStates {
    layouts: BTreeMap<ImageHandle, Lay>,
    initialized: BTreeSet<ImageHandle>,
}

impl PendingImageStates {
    fn layout(&self, handle: ImageHandle, committed: Lay) -> Lay {
        self.layouts.get(&handle).copied().unwrap_or(committed)
    }

    fn is_initialized(&self, handle: ImageHandle, committed: bool) -> bool {
        committed || self.initialized.contains(&handle)
    }

    fn commit_into(self, images: &mut BTreeMap<ImageHandle, VkImageEntry>) {
        for (handle, lay) in self.layouts {
            if let Some(img) = images.get_mut(&handle) {
                img.layout = lay;
            }
        }
        for handle in self.initialized {
            if let Some(img) = images.get_mut(&handle) {
                img.initialized = true;
            }
        }
    }
}

type PrepOut = (vk::Image, Lay, Plan, VkBufferEntry, GpuFenceSeq);

struct SubmittedPresent(u32, vk::Semaphore);

struct SubmittedFrame<'a> {
    pkt: &'a PresentPacket,
    plan: Plan,
    fence_seq: GpuFenceSeq,
    pres_res: Result<bool, E>,
    readback: VkBufferEntry,
    stagings: Vec<VkBufferEntry>,
}

#[derive(Default)]
struct FrameCreatedHandles {
    buffers: Vec<BufferHandle>,
    images: Vec<ImageHandle>,
    pipelines: Vec<PipelineHandle>,
}

#[derive(Default)]
struct FrameRecordingState {
    pending: PendingImageStates,
    stagings: Vec<VkBufferEntry>,
    created: FrameCreatedHandles,
}

/// Single rendered headless frame with deterministic RGBA8 pixels and XXH3-128 hash.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RenderedFrame {
    pub frame_id: FrameId,
    pub width: u32,
    pub height: u32,
    pub fence_seq: GpuFenceSeq,
    pub pixel_hash: Xxh3Hash128,
    pub rgba_bytes: Vec<u8>,
}

/// Summary of replaying and rendering a `.vrtrace` [`ReplayOutcome`] headlessly.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HeadlessRenderSummary {
    pub device_name: String,
    pub driver_version: DriverVersion,
    pub is_software_renderer: bool,
    pub validation_enabled: bool,
    pub quirk_logs: Vec<String>,
    pub frames: Vec<RenderedFrame>,
}

const fn viol(reason: &'static str) -> E {
    E::RecorderStateViolation(reason)
}

const fn unk(kind: &'static str) -> E {
    E::UnknownResourceHandle(kind)
}

const fn finished_err() -> E {
    vk_err("renderer_finished", vk::Result::ERROR_DEVICE_LOST)
}

fn destroy_buffers(ctx: &VkHeadlessContext, bufs: Vec<VkBufferEntry>) {
    for buf in bufs {
        buf.destroy(ctx);
    }
}

fn wait_in_flight(
    dev: &ash::Device,
    timeline: vk::Semaphore,
    queue: vk::Queue,
    fence_seq: GpuFenceSeq,
    wait_tl: impl FnOnce(&ash::Device, vk::Semaphore, GpuFenceSeq) -> Result<(), vk::Result>,
    wait_q: impl FnOnce(&ash::Device, vk::Queue) -> Result<(), vk::Result>,
) -> WaitOutcome {
    match classify_wait_result("vkWaitSemaphores", wait_tl(dev, timeline, fence_seq)) {
        WaitOutcome::StillInFlight(_) => {
            classify_wait_result("vkQueueWaitIdle", wait_q(dev, queue))
        }
        done => done,
    }
}

/// Single-owner Vulkan 1.3 headless renderer (`!Sync`, belongs to the GPU Reference Thread).
pub struct VkHeadlessRenderer {
    context: Option<VkHeadlessContext>,
    recorder: RecorderState,
    swapchain_hook: SwapchainHookState,
    swapchain: Option<HeadlessSwapchain>,
    buffers: BTreeMap<BufferHandle, VkBufferEntry>,
    images: BTreeMap<ImageHandle, VkImageEntry>,
    pipelines: BTreeMap<PipelineHandle, vk::Pipeline>,
    pipeline_layout: vk::PipelineLayout,
    retained_buffers: Vec<VkBufferEntry>,
    retained_swapchains: Vec<HeadlessSwapchain>,
    pending_in_flight: Option<GpuFenceSeq>,
    _not_sync: PhantomData<Cell<()>>,
}

impl VkHeadlessRenderer {
    /// Creates a headless renderer owning `context` and a shared quad `VkPipelineLayout`.
    pub fn new(context: VkHeadlessContext) -> Result<Self, E> {
        let pipeline_layout = create_quad_pipeline_layout(&context)?;
        let pol = context.policy();
        let recorder = RecorderState::new(pol.caps, pol.force_strict_vb_rebind);
        Ok(Self {
            context: Some(context),
            recorder,
            swapchain_hook: SwapchainHookState::new(),
            swapchain: None,
            buffers: BTreeMap::new(),
            images: BTreeMap::new(),
            pipelines: BTreeMap::new(),
            pipeline_layout,
            retained_buffers: Vec::new(),
            retained_swapchains: Vec::new(),
            pending_in_flight: None,
            _not_sync: PhantomData,
        })
    }

    #[must_use]
    pub fn context(&self) -> Option<&VkHeadlessContext> {
        self.context.as_ref()
    }

    #[must_use]
    pub const fn swapchain_hook(&self) -> &SwapchainHookState {
        &self.swapchain_hook
    }

    #[must_use]
    pub const fn recorder(&self) -> &RecorderState {
        &self.recorder
    }

    fn rollback_created(&mut self, created: FrameCreatedHandles) {
        let Some(ctx) = self.context.as_ref() else {
            return;
        };
        if let Ok((_, dev)) = dev_handles(ctx) {
            for id in created.pipelines {
                if let Some(pipe) = self.pipelines.remove(&id) {
                    // SAFETY: Frame aborted before `vkQueueSubmit`; `pipe` was never submitted and belongs to `dev`.
                    unsafe { dev.destroy_pipeline(pipe, None) };
                }
            }
        }
        for id in created.images {
            if let Some(img) = self.images.remove(&id) {
                img.destroy(ctx);
            }
        }
        for id in created.buffers {
            if let Some(buf) = self.buffers.remove(&id) {
                buf.destroy(ctx);
            }
        }
    }

    fn abort_pre_acquire(&mut self, stagings: Vec<VkBufferEntry>, created: FrameCreatedHandles) {
        self.rollback_created(created);
        self.recorder.abort_recording();
        if let Some(ctx) = self.context.as_ref() {
            destroy_buffers(ctx, stagings);
        }
    }

    fn abort_post_acquire(
        &mut self,
        readback: VkBufferEntry,
        stagings: Vec<VkBufferEntry>,
        created: FrameCreatedHandles,
    ) {
        if let Some(ctx) = self.context.as_ref() {
            if let Some(sc) = self.swapchain.take() {
                if let Err(kept) = sc.try_destroy(ctx) {
                    self.retained_swapchains.push(kept.0);
                }
                self.swapchain_hook.suspend();
            }
            readback.destroy(ctx);
        }
        self.abort_pre_acquire(stagings, created);
    }

    fn destroy_resources_with_wait(
        &mut self,
        wait_device: impl FnOnce(&ash::Device) -> Result<(), vk::Result>,
    ) -> WaitOutcome {
        let Some(ctx) = self.context.as_ref() else {
            return WaitOutcome::Completed;
        };
        let Ok((_, dev)) = dev_handles(ctx) else {
            return WaitOutcome::Completed;
        };
        let outcome = classify_wait_result("vkDeviceWaitIdle", wait_device(dev));
        if matches!(outcome, WaitOutcome::StillInFlight(_)) {
            return outcome;
        }
        if let Some(sc) = self.swapchain.take() {
            sc.destroy_after_device_idle(dev);
            self.swapchain_hook.suspend();
        }
        for sc in std::mem::take(&mut self.retained_swapchains) {
            sc.destroy_after_device_idle(dev);
        }
        for (_, pipe) in std::mem::take(&mut self.pipelines) {
            // SAFETY: Device is idle (or lost) and `pipe` was created on `dev`.
            unsafe { dev.destroy_pipeline(pipe, None) };
        }
        if self.pipeline_layout != vk::PipelineLayout::null() {
            let lay = std::mem::replace(&mut self.pipeline_layout, vk::PipelineLayout::null());
            // SAFETY: All pipelines are destroyed and device is idle (or lost).
            unsafe { dev.destroy_pipeline_layout(lay, None) };
        }
        for (_, img) in std::mem::take(&mut self.images) {
            img.destroy(ctx);
        }
        for (_, buf) in std::mem::take(&mut self.buffers) {
            buf.destroy(ctx);
        }
        destroy_buffers(ctx, std::mem::take(&mut self.retained_buffers));
        self.pending_in_flight = None;
        outcome
    }

    fn drop_with_wait(&mut self, wait_device: impl FnOnce(&ash::Device) -> Result<(), vk::Result>) {
        let outcome = self.destroy_resources_with_wait(wait_device);
        if let Some(ctx) = self.context.as_mut() {
            match outcome {
                WaitOutcome::Completed | WaitOutcome::DeviceLost => {
                    ctx.destroy_handles_after_idle();
                }
                WaitOutcome::StillInFlight(_) => ctx.abandon_in_flight(),
            }
        }
    }

    pub(crate) fn finish_with_wait(
        mut self,
        wait_device: impl FnOnce(&ash::Device) -> Result<(), vk::Result>,
    ) -> Result<ValidationReport, E> {
        let res_outcome = self.destroy_resources_with_wait(wait_device);
        let mut ctx = self.context.take().ok_or_else(finished_err)?;
        match res_outcome {
            WaitOutcome::Completed => {
                ctx.destroy_handles_after_idle();
                ctx.finish()
            }
            WaitOutcome::DeviceLost => {
                ctx.destroy_handles_after_idle();
                Err(vk_err("vkDeviceWaitIdle", vk::Result::ERROR_DEVICE_LOST))
            }
            WaitOutcome::StillInFlight(err) => {
                ctx.abandon_in_flight();
                Err(err)
            }
        }
    }

    /// Destroys all child Vulkan resources, closes `VkHeadlessContext`, and fails closed on leaks.
    pub fn finish(self) -> Result<ValidationReport, E> {
        self.finish_with_wait(|dev| {
            // SAFETY: Single-owner shutdown drain before destroying all Vulkan handles.
            unsafe { dev.device_wait_idle() }
        })
    }

    fn apply_upload(
        ctx: &VkHeadlessContext,
        dst: &VkBufferEntry,
        off: u64,
        data: &[u8],
        stagings: &mut Vec<VkBufferEntry>,
    ) -> Result<(), E> {
        let sz = validate_upload_range(off, data.len(), dst.size_bytes)?;
        let (h, dev) = dev_handles(ctx)?;
        let host = Mpf::HOST_VISIBLE.bitor(Mpf::HOST_COHERENT);
        let stg = VkBufferEntry::create(ctx, sz, BufUse::TRANSFER_SRC, host, false)?;
        let r = stg.write_host(ctx, data).and_then(|()| {
            cmd_copy_buffer_with_barriers(dev, h.command_buffer, &stg, dst, off, sz)
        });
        if let Err(e) = r {
            stg.destroy(ctx);
            return Err(e);
        }
        stagings.push(stg);
        Ok(())
    }

    fn apply_non_present(
        &mut self,
        action: &A<'_>,
        pending: &mut PendingImageStates,
        stagings: &mut Vec<VkBufferEntry>,
        created: &mut FrameCreatedHandles,
    ) -> Result<(), E> {
        let ctx = self.context.as_ref().ok_or_else(finished_err)?;
        let (h, dev) = dev_handles(ctx)?;
        let cb = h.command_buffer;
        match *action {
            A::CreateBuffer {
                handle: id,
                size_bytes: sz,
                ..
            } => {
                if self.buffers.contains_key(&id) {
                    return Err(viol("duplicate_buffer_handle"));
                }
                let u = BufUse::VERTEX_BUFFER.bitor(BufUse::TRANSFER_DST);
                let buf = VkBufferEntry::create(ctx, sz, u, Mpf::DEVICE_LOCAL, true)?;
                self.buffers.insert(id, buf);
                created.buffers.push(id);
            }
            A::CreateImage {
                handle: id,
                width: w,
                height: ht,
                format: fmt,
            } => {
                if self.images.contains_key(&id) {
                    return Err(viol("duplicate_image_handle"));
                }
                let img = VkImageEntry::create_color(ctx, w, ht, fmt)?;
                self.images.insert(id, img);
                created.images.push(id);
            }
            A::CreatePipeline {
                handle: id,
                kind: PipelineKind::SyntheticColoredQuad,
            } => {
                if self.pipelines.contains_key(&id) {
                    return Err(viol("duplicate_pipeline_handle"));
                }
                let pipe = create_quad_pipeline(ctx, self.pipeline_layout)?;
                self.pipelines.insert(id, pipe);
                created.pipelines.push(id);
            }
            A::UploadBuffer {
                buffer: id,
                offset_bytes: off,
                data,
            } => {
                let dst = self.buffers.get(&id).ok_or(unk("BufferHandle"))?;
                Self::apply_upload(ctx, dst, off, data, stagings)?;
            }
            A::BeginDynamicRendering {
                target: t,
                width: w,
                height: ht,
                clear_color: cc,
            } => {
                let img = self.images.get(&t).ok_or(unk("ImageHandle"))?;
                let old = pending.layout(t, img.layout);
                let initialized = pending.is_initialized(t, img.initialized);
                validate_render_pass_init(initialized, w, ht, img.width, img.height, cc.is_some())?;
                cmd_image_barrier(dev, cb, img.image, old, Lay::COLOR_ATTACHMENT_OPTIMAL)?;
                cmd_begin_color_rendering(dev, cb, img, w, ht, cc)?;
                pending.layouts.insert(t, Lay::COLOR_ATTACHMENT_OPTIMAL);
                pending.initialized.insert(t);
            }
            A::DrawQuad {
                pipeline: p,
                vertex_buffer: vb_id,
                vertex_offset_bytes: off,
                vertex_count: vc,
                binds,
            } => {
                let &pipe = self.pipelines.get(&p).ok_or(unk("PipelineHandle"))?;
                let vb = self.buffers.get(&vb_id).ok_or(unk("BufferHandle"))?;
                validate_draw_vb_range(off, vc, vb.size_bytes)?;
                let pass = self
                    .recorder
                    .open_pass()
                    .ok_or(viol("draw_outside_render_pass"))?;
                let args = QuadDrawArgs {
                    pipeline: pipe,
                    vb: vb.buffer,
                    offset_bytes: off,
                    vertex_count: vc,
                    binds,
                    extent: [pass.width, pass.height],
                };
                cmd_draw_quad(dev, cb, args)?;
            }
            A::EndDynamicRendering => {
                // SAFETY: `RecorderState` verified an open dynamic rendering pass on `cb`.
                unsafe { dev.cmd_end_rendering(cb) };
            }
            A::Present(_) => return Err(viol("unexpected_present_in_non_present")),
        }
        Ok(())
    }

    fn prepare_present(
        &mut self,
        pkt: &PresentPacket,
        pending: &PendingImageStates,
    ) -> Result<PrepOut, E> {
        let img = self.images.get(&pkt.target).ok_or(unk("ImageHandle"))?;
        if img.format != pkt.swapchain_format {
            return Err(E::UnsupportedSwapchainFormat(pkt.swapchain_format));
        }
        if !pending.is_initialized(pkt.target, img.initialized) {
            return Err(viol("present_uninitialized_image"));
        }
        let (target_vk, old_lay) = (img.image, pending.layout(pkt.target, img.layout));
        let plan = validate_present_bounds(pkt, img.width, img.height)?;
        let rb_sz = u64::try_from(plan.readback_bytes)
            .map_err(|_| E::ReadbackError(String::from("readback_size_overflow")))?;
        let ctx = self.context.as_ref().ok_or_else(finished_err)?;
        let host = Mpf::HOST_VISIBLE.bitor(Mpf::HOST_COHERENT);
        let rb = VkBufferEntry::create(ctx, rb_sz, BufUse::TRANSFER_DST, host, false)?;
        let (sw, sh, fmt) = (
            pkt.swapchain_width,
            pkt.swapchain_height,
            pkt.swapchain_format,
        );
        let r = ensure_swapchain(
            ctx,
            &mut self.swapchain,
            &mut self.swapchain_hook,
            sw,
            sh,
            fmt,
        )
        .and_then(|()| self.recorder.prepare_submit());
        match r {
            Ok(next_fence) => Ok((target_vk, old_lay, plan, rb, next_fence)),
            Err(e) => {
                rb.destroy(ctx);
                Err(e)
            }
        }
    }

    fn acquire_and_submit_with(
        &mut self,
        pkt: &PresentPacket,
        prep: &PrepOut,
        pending: &mut PendingImageStates,
        submit_queue: impl FnOnce(
            &ash::Device,
            vk::Queue,
            &[vk::SubmitInfo<'_>],
        ) -> Result<(), vk::Result>,
    ) -> Result<SubmittedPresent, E> {
        let (target_vk, old_lay, ref plan, ref readback, next_fence) = *prep;
        let ctx = self.context.as_ref().ok_or_else(finished_err)?;
        let (h, dev) = dev_handles(ctx)?;
        let cb = h.command_buffer;
        let sc = self.swapchain.as_ref().ok_or(E::SwapchainNotSuspended)?;
        let (nil, f) = (vk::Semaphore::null(), sc.acquire_fence);
        // SAFETY: `sc.swapchain` and `sc.acquire_fence` are live on `dev`.
        let (img_idx, _) = unsafe { sc.loader.acquire_next_image(sc.swapchain, u64::MAX, nil, f) }
            .map_err(|e| vk_err("vkAcquireNextImageKHR", e))?;
        // SAFETY: `sc.acquire_fence` was submitted to `acquire_next_image` above.
        unsafe { dev.wait_for_fences(&[f], true, u64::MAX) }
            .map_err(|e| vk_err("vkWaitForFences", e))?;
        // SAFETY: `sc.acquire_fence` is signaled and idle after `wait_for_fences`.
        unsafe { dev.reset_fences(&[f]) }.map_err(|e| vk_err("vkResetFences", e))?;
        self.swapchain_hook.record_acquire()?;
        let ood = || vk_err("vkAcquireNextImageKHR", vk::Result::ERROR_OUT_OF_DATE_KHR);
        let idx = usize::try_from(img_idx).map_err(|_| ood())?;
        let sc_img = sc.images.get(idx).copied().ok_or_else(ood)?;
        let render_done = sc.render_finished.get(idx).copied().ok_or_else(ood)?;
        let (t_src, t_dst, p_lay) = (
            Lay::TRANSFER_SRC_OPTIMAL,
            Lay::TRANSFER_DST_OPTIMAL,
            Lay::PRESENT_SRC_KHR,
        );
        cmd_image_barrier(dev, cb, target_vk, old_lay, t_src)?;
        pending.layouts.insert(pkt.target, t_src);
        cmd_image_barrier(dev, cb, sc_img, Lay::UNDEFINED, t_dst)?;
        cmd_copy_or_blit_and_readback(dev, cb, target_vk, sc_img, readback, plan)?;
        cmd_image_barrier(dev, cb, sc_img, t_dst, p_lay)?;
        // SAFETY: `cb` is recording outside any render pass.
        unsafe { dev.end_command_buffer(cb) }.map_err(|e| vk_err("vkEndCommandBuffer", e))?;
        let (vals, sems, cbs) = (
            [next_fence.get(), 0],
            [h.timeline_semaphore, render_done],
            [cb],
        );
        let mut tl = vk::TimelineSemaphoreSubmitInfo::default().signal_semaphore_values(&vals);
        let sub = vk::SubmitInfo::default()
            .command_buffers(&cbs)
            .signal_semaphores(&sems)
            .push_next(&mut tl);
        submit_queue(dev, h.queue, &[sub]).map_err(|e| vk_err("vkQueueSubmit", e))?;
        Ok(SubmittedPresent(img_idx, render_done))
    }

    fn try_reclaim_in_flight_with_wait(
        &mut self,
        wait_tl: impl FnOnce(&ash::Device, vk::Semaphore, GpuFenceSeq) -> Result<(), vk::Result>,
        mut wait_q: impl FnMut(&ash::Device, vk::Queue) -> Result<(), vk::Result>,
    ) -> Result<(), E> {
        if self.pending_in_flight.is_none() && self.retained_swapchains.is_empty() {
            return Ok(());
        }
        let ctx = self.context.as_ref().ok_or_else(finished_err)?;
        let (h, dev) = dev_handles(ctx)?;
        if let Some(fence_seq) = self.pending_in_flight {
            match wait_in_flight(
                dev,
                h.timeline_semaphore,
                h.queue,
                fence_seq,
                wait_tl,
                &mut wait_q,
            ) {
                WaitOutcome::Completed => {
                    destroy_buffers(ctx, std::mem::take(&mut self.retained_buffers));
                    self.pending_in_flight = None;
                }
                WaitOutcome::DeviceLost => {
                    for sc in std::mem::take(&mut self.retained_swapchains) {
                        sc.destroy_after_device_idle(dev);
                    }
                    destroy_buffers(ctx, std::mem::take(&mut self.retained_buffers));
                    self.pending_in_flight = None;
                    return Err(vk_err("vkWaitSemaphores", vk::Result::ERROR_DEVICE_LOST));
                }
                WaitOutcome::StillInFlight(err) => return Err(err),
            }
        }
        let mut remaining = std::mem::take(&mut self.retained_swapchains).into_iter();
        while let Some(sc) = remaining.next() {
            if let Err(kept) = sc.try_destroy_with_wait(ctx, &mut wait_q) {
                self.retained_swapchains.push(kept.0);
                self.retained_swapchains.extend(remaining);
                return Err(kept.1);
            }
        }
        Ok(())
    }

    fn complete_submitted_present_with_wait(
        &mut self,
        sub: SubmittedFrame<'_>,
        wait_tl: impl FnOnce(&ash::Device, vk::Semaphore, GpuFenceSeq) -> Result<(), vk::Result>,
        mut wait_q: impl FnMut(&ash::Device, vk::Queue) -> Result<(), vk::Result>,
    ) -> Result<RenderedFrame, E> {
        let ctx = self.context.as_ref().ok_or_else(finished_err)?;
        let (h, dev) = dev_handles(ctx)?;
        // Wait on submitted timeline fence (or queue fallback) before freeing buffers (`VUID-00922`).
        let wait_outcome = wait_in_flight(
            dev,
            h.timeline_semaphore,
            h.queue,
            sub.fence_seq,
            wait_tl,
            &mut wait_q,
        );
        match wait_outcome {
            WaitOutcome::StillInFlight(err) => {
                self.retained_buffers.push(sub.readback);
                self.retained_buffers.extend(sub.stagings);
                self.pending_in_flight = Some(sub.fence_seq);
                if sub.pres_res.is_err() {
                    if let Some(old_sc) = self.swapchain.take() {
                        self.retained_swapchains.push(old_sc);
                        self.swapchain_hook.suspend();
                    }
                } else {
                    let _ = self.swapchain_hook.record_present();
                }
                Err(err)
            }
            WaitOutcome::DeviceLost => {
                if sub.pres_res.is_err()
                    && let Some(old_sc) = self.swapchain.take()
                {
                    old_sc.destroy_after_device_idle(dev);
                    self.swapchain_hook.suspend();
                }
                sub.readback.destroy(ctx);
                destroy_buffers(ctx, sub.stagings);
                Err(vk_err("vkWaitSemaphores", vk::Result::ERROR_DEVICE_LOST))
            }
            WaitOutcome::Completed => {
                let outcome = match sub.pres_res {
                    Err(e) => {
                        if let Some(old_sc) = self.swapchain.take() {
                            if let Err(kept) = old_sc.try_destroy_with_wait(ctx, &mut wait_q) {
                                self.retained_swapchains.push(kept.0);
                            }
                            self.swapchain_hook.suspend();
                        }
                        Err(e)
                    }
                    Ok(_) => self
                        .swapchain_hook
                        .record_present()
                        .and_then(|()| sub.readback.read_host(ctx, sub.plan.readback_bytes)),
                };
                sub.readback.destroy(ctx);
                destroy_buffers(ctx, sub.stagings);
                let rgba_bytes = outcome?;
                ctx.assert_no_validation_errors()?;
                Ok(RenderedFrame {
                    frame_id: sub.pkt.frame_id,
                    width: sub.plan.rect_extent[0],
                    height: sub.plan.rect_extent[1],
                    fence_seq: sub.fence_seq,
                    pixel_hash: Xxh3Hash128::of(&rgba_bytes),
                    rgba_bytes,
                })
            }
        }
    }

    fn execute_present_with_hooks(
        &mut self,
        pkt: &PresentPacket,
        mut rec: FrameRecordingState,
        submit_queue: impl FnOnce(
            &ash::Device,
            vk::Queue,
            &[vk::SubmitInfo<'_>],
        ) -> Result<(), vk::Result>,
        wait_tl: impl FnOnce(&ash::Device, vk::Semaphore, GpuFenceSeq) -> Result<(), vk::Result>,
        wait_q: impl FnMut(&ash::Device, vk::Queue) -> Result<(), vk::Result>,
    ) -> Result<RenderedFrame, E> {
        let prep = match self.prepare_present(pkt, &rec.pending) {
            Ok(p) => p,
            Err(e) => {
                self.abort_pre_acquire(rec.stagings, rec.created);
                return Err(e);
            }
        };
        let SubmittedPresent(img_idx, render_done) =
            match self.acquire_and_submit_with(pkt, &prep, &mut rec.pending, submit_queue) {
                Ok(v) => v,
                Err(e) => {
                    self.abort_post_acquire(prep.3, rec.stagings, rec.created);
                    return Err(e);
                }
            };
        rec.pending.commit_into(&mut self.images);
        let fence_seq = self.recorder.finish_and_advance_fence()?;
        let (_, _, plan, readback, _) = prep;
        let pres_res = {
            let ctx = self.context.as_ref().ok_or_else(finished_err)?;
            let (h, _) = dev_handles(ctx)?;
            let sc = self.swapchain.as_ref().ok_or(E::SwapchainNotSuspended)?;
            let (wait_sems, scs, idxs) = ([render_done], [sc.swapchain], [img_idx]);
            let p_info = vk::PresentInfoKHR::default()
                .wait_semaphores(&wait_sems)
                .swapchains(&scs)
                .image_indices(&idxs);
            // SAFETY: `img_idx` was acquired above and `render_done` is signaled by `queue_submit`.
            unsafe { sc.loader.queue_present(h.queue, &p_info) }
                .map_err(|e| vk_err("vkQueuePresentKHR", e))
        };
        let sub = SubmittedFrame {
            pkt,
            plan,
            fence_seq,
            pres_res,
            readback,
            stagings: rec.stagings,
        };
        self.complete_submitted_present_with_wait(sub, wait_tl, wait_q)
    }

    fn render_frame_packets_with_hooks(
        &mut self,
        packets: &[RenderPacket],
        submit_queue: impl FnOnce(
            &ash::Device,
            vk::Queue,
            &[vk::SubmitInfo<'_>],
        ) -> Result<(), vk::Result>,
        mut wait_tl: impl FnMut(&ash::Device, vk::Semaphore, GpuFenceSeq) -> Result<(), vk::Result>,
        mut wait_q: impl FnMut(&ash::Device, vk::Queue) -> Result<(), vk::Result>,
    ) -> Result<RenderedFrame, E> {
        self.try_reclaim_in_flight_with_wait(&mut wait_tl, &mut wait_q)?;
        validate_frame_present_multiplicity(packets)?;
        let (cb, dev_begin) = {
            let (h, dev) = dev_handles(self.context.as_ref().ok_or_else(finished_err)?)?;
            (h.command_buffer, dev.clone())
        };
        self.recorder.begin()?;
        let info = vk::CommandBufferBeginInfo::default()
            .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT);
        // SAFETY: Prior frame completed (or reclaimed above), so `cb` is idle and resettable.
        let reset =
            unsafe { dev_begin.reset_command_buffer(cb, vk::CommandBufferResetFlags::empty()) }
                .map_err(|e| vk_err("vkResetCommandBuffer", e))
                .and_then(|()| {
                    // SAFETY: `cb` is in initial state immediately after reset.
                    unsafe { dev_begin.begin_command_buffer(cb, &info) }
                        .map_err(|e| vk_err("vkBeginCommandBuffer", e))
                });
        if let Err(e) = reset {
            self.recorder.abort_recording();
            return Err(e);
        }
        let mut rec = FrameRecordingState::default();
        for pkt in packets {
            match self.recorder.record_packet(pkt) {
                Ok(A::Present(present_pkt)) => {
                    return self.execute_present_with_hooks(
                        present_pkt,
                        rec,
                        submit_queue,
                        wait_tl,
                        wait_q,
                    );
                }
                Ok(ref action) => {
                    if let Err(e) = self.apply_non_present(
                        action,
                        &mut rec.pending,
                        &mut rec.stagings,
                        &mut rec.created,
                    ) {
                        self.abort_pre_acquire(rec.stagings, rec.created);
                        return Err(e);
                    }
                }
                Err(e) => {
                    self.abort_pre_acquire(rec.stagings, rec.created);
                    return Err(e);
                }
            }
        }
        self.abort_pre_acquire(rec.stagings, rec.created);
        Err(viol("frame_missing_present"))
    }

    fn render_frame_packets_with_waits(
        &mut self,
        packets: &[RenderPacket],
        wait_tl: impl FnMut(&ash::Device, vk::Semaphore, GpuFenceSeq) -> Result<(), vk::Result>,
        wait_q: impl FnMut(&ash::Device, vk::Queue) -> Result<(), vk::Result>,
    ) -> Result<RenderedFrame, E> {
        self.render_frame_packets_with_hooks(
            packets,
            |dev, queue, subs| {
                // SAFETY: `queue`, command buffer, and semaphores in `subs` belong to live `dev`.
                unsafe { dev.queue_submit(queue, subs, vk::Fence::null()) }
            },
            wait_tl,
            wait_q,
        )
    }

    /// Executes a single presented frame's [`RenderPacket`] sequence headlessly.
    pub fn render_frame_packets(&mut self, packets: &[RenderPacket]) -> Result<RenderedFrame, E> {
        self.render_frame_packets_with_waits(packets, wait_timeline_semaphore_raw, |dev, queue| {
            // SAFETY: Single-owner fallback queue drain when timeline wait fails.
            unsafe { dev.queue_wait_idle(queue) }
        })
    }

    /// Renders every frame in a Layer 1 [`ReplayOutcome`], enforcing `frame_id` parity.
    pub fn render_replay_outcome(
        &mut self,
        outcome: &ReplayOutcome,
    ) -> Result<HeadlessRenderSummary, E> {
        let mut frames = Vec::with_capacity(outcome.frames.len());
        for frame in &outcome.frames {
            let rendered = self.render_frame_packets(&frame.packets)?;
            if rendered.frame_id != frame.frame_id {
                return Err(viol("replay_frame_id_mismatch"));
            }
            frames.push(rendered);
        }
        let ctx = self.context.as_ref().ok_or_else(finished_err)?;
        let pol = ctx.policy();
        Ok(HeadlessRenderSummary {
            device_name: ctx.device_name().to_owned(),
            driver_version: pol.driver_version,
            is_software_renderer: pol.is_software_renderer,
            validation_enabled: pol.validation_enabled,
            quirk_logs: ctx.quirk_logs(),
            frames,
        })
    }
}

impl fmt::Debug for VkHeadlessRenderer {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("VkHeadlessRenderer")
            .field("active", &self.context.is_some())
            .field("buffers", &self.buffers.len())
            .field("images", &self.images.len())
            .field("pipelines", &self.pipelines.len())
            .field("swapchain_phase", &self.swapchain_hook.phase())
            .field("submits", &self.recorder.submits())
            .finish_non_exhaustive()
    }
}

impl Drop for VkHeadlessRenderer {
    fn drop(&mut self) {
        self.drop_with_wait(|dev| {
            // SAFETY: Single-owner shutdown drain before destroying all Vulkan handles.
            unsafe { dev.device_wait_idle() }
        });
    }
}

#[cfg(test)]
mod tests {
    use std::num::NonZeroU64;

    use ash::vk::ImageLayout as Lay;
    use viberden_gpu_core::{
        BufferUsage, PassEndCounters, PipelineKind, PixelFormat, PresentPacket, PresentTransform,
        QuadVertex, RecordFromConfig, RenderPacket as RP, ReplayFramePackets, ReplayLimits,
        ReplayOutcome, SurfaceRect, TraceReplaySession, VrTraceCodec, VrTraceLimits,
        build_synthetic_clear_quad_trace, decode_trace, encode_quad_vertices_le, encode_trace,
    };
    use viberden_types::{BufferHandle, FrameId, GpuFenceSeq, ImageHandle, PipelineHandle};

    use super::{VkHeadlessRenderer, finished_err};
    use crate::{VkBackendError, VkHeadlessConfig, VkHeadlessContext};

    fn val_ctx() -> VkHeadlessContext {
        VkHeadlessContext::new(&VkHeadlessConfig {
            require_validation: true,
            extra_instance_extensions: Vec::new(),
            extra_device_extensions: Vec::new(),
        })
        .unwrap()
    }

    fn bh(i: u32) -> BufferHandle {
        BufferHandle::from_raw_parts(i, 1).unwrap()
    }

    fn ih(i: u32) -> ImageHandle {
        ImageHandle::from_raw_parts(i, 1).unwrap()
    }

    fn ph(i: u32) -> PipelineHandle {
        PipelineHandle::from_raw_parts(i, 1).unwrap()
    }

    fn mk_present_pkt(
        frame_id: u64,
        target: ImageHandle,
        guest_rect: SurfaceRect,
        sw_w: u32,
        sw_h: u32,
    ) -> PresentPacket {
        PresentPacket {
            frame_id: FrameId::new(frame_id),
            target,
            has_temporal_inputs: false,
            reset: false,
            guest_rect,
            transform: PresentTransform::Identity,
            swapchain_width: sw_w,
            swapchain_height: sw_h,
            swapchain_format: PixelFormat::Rgba8Unorm,
            filter: viberden_gpu_core::PresentFilterMode::Bilinear,
            free_present_slots: 2,
        }
    }

    fn mk_present(
        frame_id: u64,
        target: ImageHandle,
        guest_rect: SurfaceRect,
        sw_w: u32,
        sw_h: u32,
    ) -> RP {
        RP::Present(Box::new(mk_present_pkt(
            frame_id, target, guest_rect, sw_w, sw_h,
        )))
    }

    fn solid_quad_bytes(x0: f32, y0: f32, x1: f32, y1: f32, color: [f32; 4]) -> Box<[u8]> {
        let q = |pos_ndc| QuadVertex {
            pos_ndc,
            color_rgba: color,
        };
        encode_quad_vertices_le(&[
            q([x0, y0]),
            q([x1, y0]),
            q([x1, y1]),
            q([x0, y0]),
            q([x1, y1]),
            q([x0, y1]),
        ])
        .into_boxed_slice()
    }

    fn px(rgba: &[u8], width: u32, x: u32, y: u32) -> &[u8] {
        let idx = usize::try_from(y.saturating_mul(width).saturating_add(x))
            .unwrap()
            .saturating_mul(4);
        &rgba[idx..idx.saturating_add(4)]
    }

    #[test]
    fn synthetic_three_frame_replay_and_lz4_record_from_2_round_trip() {
        let doc_a = build_synthetic_clear_quad_trace(3, 64, 64).unwrap();
        let rec_cfg = RecordFromConfig {
            from_frame: NonZeroU64::new(2).unwrap(),
            producer_build: String::from("0.6d3b-test"),
        };
        let outcome_a = TraceReplaySession::new(ReplayLimits::default())
            .unwrap()
            .replay_document_from(&doc_a, &rec_cfg)
            .unwrap();
        assert_eq!(outcome_a.frames.len(), 3);

        let mut renderer_a = VkHeadlessRenderer::new(val_ctx()).unwrap();
        assert!(renderer_a.context().is_some());
        let summary_a = renderer_a.render_replay_outcome(&outcome_a).unwrap();

        assert_ne!(summary_a.device_name, "");
        assert!(summary_a.validation_enabled);
        assert_ne!(summary_a.quirk_logs.len(), 0);
        assert_eq!(summary_a.frames.len(), 3);
        assert_eq!(renderer_a.swapchain_hook().present_count(), 3);
        assert_eq!(renderer_a.recorder().submits(), 3);
        assert_eq!(
            renderer_a.recorder().last_submitted_fence(),
            GpuFenceSeq::new(3)
        );
        let dbg = format!("{renderer_a:?}");
        assert!(dbg.contains("VkHeadlessRenderer"));
        assert!(dbg.contains("active: true"));

        for (i, frame) in summary_a.frames.iter().enumerate() {
            let expected_seq = u64::try_from(i).unwrap().saturating_add(1);
            assert_eq!(frame.fence_seq, GpuFenceSeq::new(expected_seq));
            assert_eq!(frame.width, 64);
            assert_eq!(frame.height, 64);
            assert_eq!(frame.rgba_bytes.len(), 64 * 64 * 4);
            let corner = px(&frame.rgba_bytes, 64, 0, 0);
            let center = px(&frame.rgba_bytes, 64, 32, 32);
            assert_eq!(corner[3], 255);
            assert_eq!(center[3], 255);
            assert_ne!(corner, center);
        }
        assert_ne!(
            summary_a.frames[0].pixel_hash,
            summary_a.frames[1].pixel_hash
        );
        assert_ne!(
            summary_a.frames[1].pixel_hash,
            summary_a.frames[2].pixel_hash
        );
        assert_ne!(
            summary_a.frames[0].pixel_hash,
            summary_a.frames[2].pixel_hash
        );
        assert_eq!(renderer_a.finish().unwrap().error_count, 0);

        let doc_b_orig = outcome_a.recorded_trace.as_ref().unwrap();
        let limits = VrTraceLimits::default();
        let encoded = encode_trace(doc_b_orig, VrTraceCodec::Lz4Chunks, &limits).unwrap();
        let doc_b = decode_trace(&encoded, &limits).unwrap();
        let outcome_b = TraceReplaySession::new(ReplayLimits::default())
            .unwrap()
            .replay_document(&doc_b)
            .unwrap();
        assert_eq!(outcome_b.frames.len(), 2);

        let mut renderer_b = VkHeadlessRenderer::new(val_ctx()).unwrap();
        let summary_b = renderer_b.render_replay_outcome(&outcome_b).unwrap();
        assert_eq!(summary_b.frames.len(), 2);
        assert_eq!(
            summary_b.frames[0].pixel_hash,
            summary_a.frames[1].pixel_hash
        );
        assert_eq!(
            summary_b.frames[1].pixel_hash,
            summary_a.frames[2].pixel_hash
        );
        assert_eq!(
            summary_b.frames[0].rgba_bytes,
            summary_a.frames[1].rgba_bytes
        );
        assert_eq!(
            summary_b.frames[1].rgba_bytes,
            summary_a.frames[2].rgba_bytes
        );
        assert_eq!(renderer_b.finish().unwrap().error_count, 0);
    }

    fn mk_draw(pipeline: PipelineHandle, vb: BufferHandle, off: u64, count: u32) -> RP {
        RP::DrawQuad {
            pipeline,
            vertex_buffer: vb,
            vertex_offset_bytes: off,
            vertex_count: count,
            late_indirect: None,
        }
    }

    #[test]
    fn clear_only_multi_draw_uploads_resize_and_crop_blit_on_llvmpipe() {
        let mut r = VkHeadlessRenderer::new(val_ctx()).unwrap();
        let (img, pipe, vb_a, vb_b) = (ih(0), ph(0), bh(0), bh(1));
        let full64 = SurfaceRect {
            x: 0,
            y: 0,
            width: 64,
            height: 64,
        };

        let f1 = r
            .render_frame_packets(&[
                RP::CreateImage {
                    handle: img,
                    width: 64,
                    height: 64,
                    format: PixelFormat::Rgba8Unorm,
                },
                RP::CreateBuffer {
                    handle: vb_a,
                    size_bytes: 144,
                    usage: BufferUsage::Vertex,
                },
                RP::BeginRenderPass {
                    target: img,
                    width: 64,
                    height: 64,
                    clear_color: Some([0.0, 1.0, 0.0, 1.0]),
                },
                RP::EndRenderPass,
                mk_present(1, img, full64, 64, 64),
            ])
            .unwrap();
        assert_eq!(px(&f1.rgba_bytes, 64, 0, 0), &[0, 255, 0, 255]);
        assert_eq!(
            r.images.get(&img).unwrap().layout,
            Lay::TRANSFER_SRC_OPTIMAL
        );

        let left_red = solid_quad_bytes(-0.9, -0.5, -0.1, 0.5, [1.0, 0.0, 0.0, 1.0]);
        let right_blue = solid_quad_bytes(0.1, -0.5, 0.9, 0.5, [0.0, 0.0, 1.0, 1.0]);
        let f2 = r
            .render_frame_packets(&[
                RP::CreatePipeline {
                    handle: pipe,
                    kind: PipelineKind::SyntheticColoredQuad,
                },
                RP::CreateBuffer {
                    handle: vb_b,
                    size_bytes: 144,
                    usage: BufferUsage::Vertex,
                },
                RP::UploadBuffer {
                    buffer: vb_a,
                    offset_bytes: 0,
                    data: left_red,
                },
                RP::UploadBuffer {
                    buffer: vb_b,
                    offset_bytes: 0,
                    data: right_blue,
                },
                RP::BeginRenderPass {
                    target: img,
                    width: 64,
                    height: 64,
                    clear_color: Some([0.0, 0.0, 0.0, 1.0]),
                },
                mk_draw(pipe, vb_a, 0, 6),
                mk_draw(pipe, vb_b, 0, 6),
                RP::EndRenderPass,
                mk_present(2, img, full64, 96, 64),
            ])
            .unwrap();
        assert_eq!(px(&f2.rgba_bytes, 64, 16, 32), &[255, 0, 0, 255]);
        assert_eq!(px(&f2.rgba_bytes, 64, 48, 32), &[0, 0, 255, 255]);
        assert_eq!(px(&f2.rgba_bytes, 64, 0, 0), &[0, 0, 0, 255]);
        assert_eq!(r.swapchain_hook().create_count(), 2);

        let crop = SurfaceRect {
            x: 0,
            y: 16,
            width: 32,
            height: 32,
        };
        let f3 = r
            .render_frame_packets(&[mk_present(3, img, crop, 64, 64)])
            .unwrap();
        assert_eq!(
            (f3.width, f3.height, f3.rgba_bytes.len()),
            (32, 32, 32 * 32 * 4)
        );
        assert_eq!(px(&f3.rgba_bytes, 32, 16, 16), &[255, 0, 0, 255]);
        assert_eq!(r.finish().unwrap().error_count, 0);
    }

    #[test]
    fn drop_without_finish_destroys_all_child_handles_cleanly() {
        let (r_drop, _, _, _) = seed_32x32_renderer();
        let sink = r_drop.context().unwrap().validation_sink_handle();
        assert!(!r_drop.buffers.is_empty());
        assert!(!r_drop.images.is_empty());
        assert!(!r_drop.pipelines.is_empty());
        assert!(r_drop.swapchain.is_some());
        drop(r_drop);
        assert_eq!(sink.lock().unwrap().error_count, 0);
    }

    fn seed_32x32_renderer() -> (
        VkHeadlessRenderer,
        ImageHandle,
        PipelineHandle,
        BufferHandle,
    ) {
        let mut r = VkHeadlessRenderer::new(val_ctx()).unwrap();
        let (img, pipe, vb) = (ih(0), ph(0), bh(0));
        let full32 = SurfaceRect {
            x: 0,
            y: 0,
            width: 32,
            height: 32,
        };
        r.render_frame_packets(&[
            RP::CreateImage {
                handle: img,
                width: 32,
                height: 32,
                format: PixelFormat::Rgba8Unorm,
            },
            RP::CreateBuffer {
                handle: vb,
                size_bytes: 144,
                usage: BufferUsage::Vertex,
            },
            RP::CreatePipeline {
                handle: pipe,
                kind: PipelineKind::SyntheticColoredQuad,
            },
            RP::BeginRenderPass {
                target: img,
                width: 32,
                height: 32,
                clear_color: Some([0.0, 0.0, 1.0, 1.0]),
            },
            RP::EndRenderPass,
            mk_present(1, img, full32, 32, 32),
        ])
        .unwrap();
        (r, img, pipe, vb)
    }

    const fn r32(x: u32, y: u32, w: u32, h: u32) -> SurfaceRect {
        SurfaceRect {
            x,
            y,
            width: w,
            height: h,
        }
    }

    #[test]
    fn fail_closed_create_and_multiplicity_errors_recover_cleanly() {
        use VkBackendError::{
            RecorderStateViolation as V, UnknownResourceHandle as U, UnsupportedPacket as P,
        };
        let (mut r, img, pipe, vb) = seed_32x32_renderer();
        let full32 = r32(0, 0, 32, 32);
        let pres = mk_present(2, img, full32, 32, 32);
        let up = |buffer, offset_bytes, data: &[u8]| RP::UploadBuffer {
            buffer,
            offset_bytes,
            data: data.to_vec().into_boxed_slice(),
        };
        let begin = |target, width| RP::BeginRenderPass {
            target,
            width,
            height: 32,
            clear_color: None,
        };
        let mk_img = |handle, format| RP::CreateImage {
            handle,
            width: 32,
            height: 32,
            format,
        };
        let dup_buf = RP::CreateBuffer {
            handle: vb,
            size_bytes: 24,
            usage: BufferUsage::Vertex,
        };
        let dup_pipe = RP::CreatePipeline {
            handle: pipe,
            kind: PipelineKind::SyntheticColoredQuad,
        };
        let cases = [
            (vec![], V("frame_missing_present")),
            (
                vec![pres.clone(), pres.clone()],
                V("frame_multiple_presents"),
            ),
            (
                vec![pres.clone(), RP::EndRenderPass],
                V("packet_after_present"),
            ),
            (vec![dup_buf, pres.clone()], V("duplicate_buffer_handle")),
            (
                vec![mk_img(img, PixelFormat::Rgba8Unorm), pres.clone()],
                V("duplicate_image_handle"),
            ),
            (vec![dup_pipe, pres.clone()], V("duplicate_pipeline_handle")),
            (
                vec![mk_img(ih(1), PixelFormat::Bgra8Unorm), pres.clone()],
                P("non_rgba8_image_format"),
            ),
            (vec![up(vb, 0, &[]), pres.clone()], V("upload_buffer_empty")),
            (
                vec![up(vb, 140, &[1, 2, 3, 4, 5]), pres.clone()],
                V("upload_buffer_range_oob"),
            ),
            (
                vec![up(bh(9), 0, &[1, 2, 3, 4]), pres.clone()],
                U("BufferHandle"),
            ),
            (
                vec![begin(ih(9), 32), RP::EndRenderPass, pres.clone()],
                U("ImageHandle"),
            ),
            (
                vec![begin(img, 64), RP::EndRenderPass, pres],
                V("render_area_exceeds_image"),
            ),
        ];
        for (packets, expected) in &cases {
            assert_eq!(r.render_frame_packets(packets), Err(expected.clone()));
        }
        assert_eq!(
            r.images.get(&img).unwrap().layout,
            Lay::TRANSFER_SRC_OPTIMAL
        );
        let ok = r
            .render_frame_packets(&[
                RP::BeginRenderPass {
                    target: img,
                    width: 32,
                    height: 32,
                    clear_color: Some([1.0, 0.0, 1.0, 1.0]),
                },
                RP::EndRenderPass,
                mk_present(2, img, full32, 32, 32),
            ])
            .unwrap();
        assert_eq!(ok.fence_seq, GpuFenceSeq::new(2));
        assert_eq!(px(&ok.rgba_bytes, 32, 16, 16), &[255, 0, 255, 255]);
        assert_eq!(r.finish().unwrap().error_count, 0);
    }

    #[test]
    fn fail_closed_draw_present_and_replay_id_errors_recover_cleanly() {
        use VkBackendError::{
            RecorderStateViolation as V, UnknownResourceHandle as U,
            UnsupportedSwapchainFormat as F,
        };
        let (mut r, img, pipe, vb) = seed_32x32_renderer();
        let full32 = r32(0, 0, 32, 32);
        let pres = mk_present(2, img, full32, 32, 32);
        let begin = RP::BeginRenderPass {
            target: img,
            width: 32,
            height: 32,
            clear_color: None,
        };
        let quad = solid_quad_bytes(-0.5, -0.5, 0.5, 0.5, [1.0; 4]);
        let bad_fmt_pres = RP::Present(Box::new(PresentPacket {
            frame_id: FrameId::new(2),
            target: img,
            has_temporal_inputs: false,
            reset: false,
            guest_rect: full32,
            transform: PresentTransform::Identity,
            swapchain_width: 32,
            swapchain_height: 32,
            swapchain_format: PixelFormat::Bgra8Unorm,
            filter: viberden_gpu_core::PresentFilterMode::Bilinear,
            free_present_slots: 2,
        }));
        let up_quad = RP::UploadBuffer {
            buffer: vb,
            offset_bytes: 0,
            data: quad,
        };
        let cases = [
            (
                vec![
                    up_quad,
                    begin.clone(),
                    mk_draw(ph(9), vb, 0, 6),
                    RP::EndRenderPass,
                    pres.clone(),
                ],
                U("PipelineHandle"),
            ),
            (
                vec![
                    begin.clone(),
                    mk_draw(pipe, bh(9), 0, 6),
                    RP::EndRenderPass,
                    pres.clone(),
                ],
                U("BufferHandle"),
            ),
            (
                vec![begin, mk_draw(pipe, vb, 24, 6), RP::EndRenderPass, pres],
                V("draw_vertex_buffer_oob"),
            ),
            (vec![mk_present(2, ih(9), full32, 32, 32)], U("ImageHandle")),
            (
                vec![mk_present(2, img, r32(16, 0, 32, 32), 32, 32)],
                V("present_guest_rect_oob"),
            ),
            (vec![bad_fmt_pres], F(PixelFormat::Bgra8Unorm)),
        ];
        for (packets, expected) in &cases {
            assert_eq!(r.render_frame_packets(packets), Err(expected.clone()));
        }
        assert_eq!(
            r.images.get(&img).unwrap().layout,
            Lay::TRANSFER_SRC_OPTIMAL
        );

        let bad_outcome = ReplayOutcome {
            frames: vec![ReplayFramePackets {
                frame_id: FrameId::new(99),
                packets: vec![mk_present(2, img, full32, 32, 32)],
            }],
            pass_counters: PassEndCounters::default(),
            recorded_trace: None,
        };
        assert_eq!(
            r.render_replay_outcome(&bad_outcome),
            Err(V("replay_frame_id_mismatch"))
        );
        assert!(matches!(finished_err(), VkBackendError::VulkanApi { .. }));
        assert_eq!(r.finish().unwrap().error_count, 0);
    }

    #[test]
    fn validation_leak_warning_and_frame_error_surface_from_renderer() {
        use ash::vk;

        // (a) Leaked child Vulkan handle on renderer's device makes `finish()` fail closed.
        let (r_leak, _, _, _) = seed_32x32_renderer();
        {
            let dev = r_leak
                .context()
                .unwrap()
                .handles()
                .unwrap()
                .device()
                .unwrap();
            let info = vk::BufferCreateInfo::default()
                .size(64)
                .usage(vk::BufferUsageFlags::TRANSFER_SRC);
            // SAFETY: Intentionally creates an unfreed child buffer on live `dev` to prove leak detection.
            let leaked = unsafe { dev.create_buffer(&info, None) }.unwrap();
            assert_ne!(leaked, vk::Buffer::null());
        }
        assert!(matches!(
            r_leak.finish(),
            Err(VkBackendError::ValidationError(_))
        ));

        // (b) Warning recorded in validation sink is preserved in `finish()`'s `ValidationReport`.
        let (r_warn, _, _, _) = seed_32x32_renderer();
        {
            let sink = r_warn.context().unwrap().validation_sink_handle();
            sink.lock().unwrap().warning_count = 1;
        }
        let report = r_warn.finish().unwrap();
        assert_eq!(report.error_count, 0);
        assert_eq!(report.warning_count, 1);

        // (c) Validation error recorded in sink makes `render_frame_packets()` fail closed.
        let (mut r_err, img, _, _) = seed_32x32_renderer();
        {
            let sink = r_err.context().unwrap().validation_sink_handle();
            let mut guard = sink.lock().unwrap();
            guard.error_count = 1;
            guard.first_error = Some(String::from("synthetic_vuid_error"));
        }
        let full32 = SurfaceRect {
            x: 0,
            y: 0,
            width: 32,
            height: 32,
        };
        assert!(matches!(
            r_err.render_frame_packets(&[mk_present(2, img, full32, 32, 32)]),
            Err(VkBackendError::ValidationError(msg)) if msg.contains("synthetic_vuid_error")
        ));
        assert!(matches!(
            r_err.finish(),
            Err(VkBackendError::ValidationError(_))
        ));
    }

    #[test]
    fn abort_post_acquire_cleans_swapchain_and_buffers_and_recovers_cleanly() {
        use std::ops::BitOr;

        use ash::vk::{BufferUsageFlags as BufUse, MemoryPropertyFlags as Mpf};

        use super::FrameCreatedHandles;
        use crate::SwapchainHookPhase;
        use crate::resources::{VkBufferEntry, VkImageEntry, create_quad_pipeline};

        let (mut r, img, _, _) = seed_32x32_renderer();
        assert!(r.swapchain.is_some());
        let host = Mpf::HOST_VISIBLE.bitor(Mpf::HOST_COHERENT);
        let (rb, stg, extra_buf, extra_img, extra_pipe) = {
            let ctx = r.context().unwrap();
            let rb = VkBufferEntry::create(ctx, 64, BufUse::TRANSFER_DST, host, false).unwrap();
            let stg = VkBufferEntry::create(ctx, 64, BufUse::TRANSFER_SRC, host, false).unwrap();
            let eb = VkBufferEntry::create(ctx, 64, BufUse::VERTEX_BUFFER, host, false).unwrap();
            let ei = VkImageEntry::create_color(ctx, 16, 16, PixelFormat::Rgba8Unorm).unwrap();
            let ep = create_quad_pipeline(ctx, r.pipeline_layout).unwrap();
            (rb, stg, eb, ei, ep)
        };
        r.buffers.insert(bh(7), extra_buf);
        r.images.insert(ih(7), extra_img);
        r.pipelines.insert(ph(7), extra_pipe);
        let created = FrameCreatedHandles {
            buffers: vec![bh(7)],
            images: vec![ih(7)],
            pipelines: vec![ph(7)],
        };
        r.recorder.begin().unwrap();
        r.abort_post_acquire(rb, vec![stg], created);
        assert!(r.swapchain.is_none());
        assert_eq!(r.swapchain_hook().phase(), SwapchainHookPhase::Suspended);
        assert!(!r.recorder().is_recording());
        assert!(!r.buffers.contains_key(&bh(7)));
        assert!(!r.images.contains_key(&ih(7)));
        assert!(!r.pipelines.contains_key(&ph(7)));

        let full32 = SurfaceRect {
            x: 0,
            y: 0,
            width: 32,
            height: 32,
        };
        let ok = r
            .render_frame_packets(&[mk_present(2, img, full32, 32, 32)])
            .unwrap();
        assert_eq!(ok.fence_seq, GpuFenceSeq::new(2));
        assert_eq!(r.finish().unwrap().error_count, 0);
    }

    #[test]
    fn aborted_frame_rolls_back_created_handles_and_rejects_undefined_present() {
        use VkBackendError::RecorderStateViolation as V;

        let mut r = VkHeadlessRenderer::new(val_ctx()).unwrap();
        let (img, vb, pipe) = (ih(0), bh(0), ph(0));
        let full32 = r32(0, 0, 32, 32);
        let create_all = || {
            vec![
                RP::CreateImage {
                    handle: img,
                    width: 32,
                    height: 32,
                    format: PixelFormat::Rgba8Unorm,
                },
                RP::CreateBuffer {
                    handle: vb,
                    size_bytes: 144,
                    usage: BufferUsage::Vertex,
                },
                RP::CreatePipeline {
                    handle: pipe,
                    kind: PipelineKind::SyntheticColoredQuad,
                },
            ]
        };
        let clear_pass = RP::BeginRenderPass {
            target: img,
            width: 32,
            height: 32,
            clear_color: Some([0.0, 0.0, 1.0, 1.0]),
        };
        let quad = solid_quad_bytes(-0.5, -0.5, 0.5, 0.5, [1.0, 0.0, 0.0, 1.0]);

        // 1. Presenting a freshly created UNDEFINED image fails closed and rolls back handles.
        let mut undef_frame = create_all();
        undef_frame.push(mk_present(1, img, full32, 32, 32));
        assert_eq!(
            r.render_frame_packets(&undef_frame),
            Err(V("present_uninitialized_image"))
        );
        assert!(r.buffers.is_empty() && r.images.is_empty() && r.pipelines.is_empty());

        // 2. Pre-submit DrawQuad OOB rolls back all newly created Buffer/Image/Pipeline handles.
        let mut bad_draw = create_all();
        bad_draw.extend([
            RP::UploadBuffer {
                buffer: vb,
                offset_bytes: 0,
                data: quad.clone(),
            },
            clear_pass.clone(),
            mk_draw(pipe, vb, 24, 6),
            RP::EndRenderPass,
            mk_present(1, img, full32, 32, 32),
        ]);
        assert_eq!(
            r.render_frame_packets(&bad_draw),
            Err(V("draw_vertex_buffer_oob"))
        );
        assert!(r.buffers.is_empty() && r.images.is_empty() && r.pipelines.is_empty());

        // 3. Pre-submit Present guest_rect OOB rolls back all newly created handles.
        let mut bad_present = create_all();
        bad_present.extend([
            clear_pass.clone(),
            RP::EndRenderPass,
            mk_present(1, img, r32(16, 0, 32, 32), 32, 32),
        ]);
        assert_eq!(
            r.render_frame_packets(&bad_present),
            Err(V("present_guest_rect_oob"))
        );
        assert!(r.buffers.is_empty() && r.images.is_empty() && r.pipelines.is_empty());

        // 4. Resubmitting the corrected frame with the EXACT same handles succeeds on submit #1.
        let mut fixed = create_all();
        fixed.extend([
            RP::UploadBuffer {
                buffer: vb,
                offset_bytes: 0,
                data: quad,
            },
            clear_pass,
            mk_draw(pipe, vb, 0, 6),
            RP::EndRenderPass,
            mk_present(1, img, full32, 32, 32),
        ]);
        let rendered = r.render_frame_packets(&fixed).unwrap();
        assert_eq!(rendered.fence_seq, GpuFenceSeq::new(1));
        assert_eq!(r.swapchain_hook().present_count(), 1);
        assert_eq!(r.recorder().submits(), 1);
        assert_eq!(px(&rendered.rgba_bytes, 32, 0, 0), &[0, 0, 255, 255]);
        assert_eq!(px(&rendered.rgba_bytes, 32, 16, 16), &[255, 0, 0, 255]);
        assert_eq!(r.finish().unwrap().error_count, 0);
    }

    #[test]
    fn wait_error_retains_submitted_buffers_blocks_reset_and_reclaims_cleanly() {
        use ash::vk;

        let mut r = VkHeadlessRenderer::new(val_ctx()).unwrap();
        let (img, vb, pipe) = (ih(0), bh(0), ph(0));
        let full32 = r32(0, 0, 32, 32);
        let quad = solid_quad_bytes(-0.5, -0.5, 0.5, 0.5, [1.0, 0.0, 0.0, 1.0]);
        let frame1 = vec![
            RP::CreateImage {
                handle: img,
                width: 32,
                height: 32,
                format: PixelFormat::Rgba8Unorm,
            },
            RP::CreateBuffer {
                handle: vb,
                size_bytes: 144,
                usage: BufferUsage::Vertex,
            },
            RP::CreatePipeline {
                handle: pipe,
                kind: PipelineKind::SyntheticColoredQuad,
            },
            RP::UploadBuffer {
                buffer: vb,
                offset_bytes: 0,
                data: quad,
            },
            RP::BeginRenderPass {
                target: img,
                width: 32,
                height: 32,
                clear_color: Some([0.0, 0.0, 1.0, 1.0]),
            },
            mk_draw(pipe, vb, 0, 6),
            RP::EndRenderPass,
            mk_present(1, img, full32, 32, 32),
        ];

        // 1. Inject OUT_OF_HOST_MEMORY after real vkQueueSubmit -> retain readback + staging.
        let err1 = r
            .render_frame_packets_with_waits(
                &frame1,
                |_, _, _| Err(vk::Result::ERROR_OUT_OF_HOST_MEMORY),
                |_, _| Err(vk::Result::ERROR_OUT_OF_HOST_MEMORY),
            )
            .unwrap_err();
        assert_eq!(
            err1,
            VkBackendError::VulkanApi {
                op: "vkQueueWaitIdle",
                code: vk::Result::ERROR_OUT_OF_HOST_MEMORY.as_raw(),
            }
        );
        assert!(r.retained_buffers.len() >= 2);
        assert_eq!(r.pending_in_flight, Some(GpuFenceSeq::new(1)));
        assert_eq!(r.recorder().submits(), 1);

        // 2. Next frame while wait still fails refuses to reset cb or free retained buffers.
        let frame2 = vec![
            RP::BeginRenderPass {
                target: img,
                width: 32,
                height: 32,
                clear_color: Some([0.0, 1.0, 0.0, 1.0]),
            },
            RP::EndRenderPass,
            mk_present(2, img, full32, 32, 32),
        ];
        let err2 = r
            .render_frame_packets_with_waits(
                &frame2,
                |_, _, _| Err(vk::Result::ERROR_OUT_OF_HOST_MEMORY),
                |_, _| Err(vk::Result::ERROR_OUT_OF_HOST_MEMORY),
            )
            .unwrap_err();
        assert_eq!(err2, err1);
        assert!(r.retained_buffers.len() >= 2);
        assert_eq!(r.pending_in_flight, Some(GpuFenceSeq::new(1)));
        assert_eq!(r.recorder().submits(), 1);
        assert!(!r.recorder().is_recording());

        // 3. Fallback queue_wait_idle succeeds when timeline wait fails -> drains and reclaims.
        r.try_reclaim_in_flight_with_wait(
            |_, _, _| Err(vk::Result::ERROR_OUT_OF_HOST_MEMORY),
            |dev, q| {
                // SAFETY: Real queue drain in test fallback path.
                unsafe { dev.queue_wait_idle(q) }
            },
        )
        .unwrap();
        assert!(r.retained_buffers.is_empty());
        assert_eq!(r.pending_in_flight, None);

        // 4. Subsequent normal frame renders cleanly and teardown reports 0 validation errors.
        let f2 = r.render_frame_packets(&frame2).unwrap();
        assert_eq!(f2.fence_seq, GpuFenceSeq::new(2));
        assert_eq!(px(&f2.rgba_bytes, 32, 0, 0), &[0, 255, 0, 255]);
        assert_eq!(r.finish().unwrap().error_count, 0);
    }

    #[test]
    fn device_lost_wait_frees_submitted_buffers_and_propagates_error() {
        use ash::vk;

        let mut r = VkHeadlessRenderer::new(val_ctx()).unwrap();
        let (img, vb) = (ih(0), bh(0));
        let full32 = r32(0, 0, 32, 32);
        let quad = solid_quad_bytes(-0.5, -0.5, 0.5, 0.5, [1.0, 0.0, 0.0, 1.0]);
        let frame1 = vec![
            RP::CreateImage {
                handle: img,
                width: 32,
                height: 32,
                format: PixelFormat::Rgba8Unorm,
            },
            RP::CreateBuffer {
                handle: vb,
                size_bytes: 144,
                usage: BufferUsage::Vertex,
            },
            RP::UploadBuffer {
                buffer: vb,
                offset_bytes: 0,
                data: quad,
            },
            RP::BeginRenderPass {
                target: img,
                width: 32,
                height: 32,
                clear_color: Some([0.0, 0.0, 1.0, 1.0]),
            },
            RP::EndRenderPass,
            mk_present(1, img, full32, 32, 32),
        ];

        // Inject ERROR_DEVICE_LOST (after real device idle so llvmpipe present/submit has no false VUID).
        let err = r
            .render_frame_packets_with_waits(
                &frame1,
                |dev, _, _| {
                    // SAFETY: Real idle drain in test before returning synthetic `ERROR_DEVICE_LOST`.
                    unsafe { dev.device_wait_idle() }.unwrap();
                    Err(vk::Result::ERROR_DEVICE_LOST)
                },
                |_, _| Err(vk::Result::ERROR_DEVICE_LOST),
            )
            .unwrap_err();
        assert_eq!(
            err,
            VkBackendError::VulkanApi {
                op: "vkWaitSemaphores",
                code: vk::Result::ERROR_DEVICE_LOST.as_raw(),
            }
        );
        assert!(r.retained_buffers.is_empty());
        assert_eq!(r.pending_in_flight, None);
        assert_eq!(r.finish().unwrap().error_count, 0);
    }

    #[test]
    fn complete_submitted_present_handles_present_error_under_in_flight_device_lost_and_completed()
    {
        use std::ops::BitOr;

        use ash::vk::{self, BufferUsageFlags as BufUse, MemoryPropertyFlags as Mpf};

        use super::SubmittedFrame;
        use crate::SwapchainHookPhase;
        use crate::cmd_ops::{validate_present_bounds, wait_timeline_semaphore_raw};
        use crate::context_probe::vk_err;
        use crate::resources::VkBufferEntry;
        use crate::swapchain::ensure_swapchain;

        let (mut r, img, _, _) = seed_32x32_renderer();
        let pkt = mk_present_pkt(2, img, r32(0, 0, 32, 32), 32, 32);
        let plan = validate_present_bounds(&pkt, 32, 32).unwrap();
        let host = Mpf::HOST_VISIBLE.bitor(Mpf::HOST_COHERENT);
        let ood = || vk_err("vkQueuePresentKHR", vk::Result::ERROR_OUT_OF_DATE_KHR);
        let mk_sub = |ctx: &VkHeadlessContext| SubmittedFrame {
            pkt: &pkt,
            plan,
            fence_seq: GpuFenceSeq::new(1),
            pres_res: Err(ood()),
            readback: VkBufferEntry::create(ctx, 4096, BufUse::TRANSFER_DST, host, false).unwrap(),
            stagings: vec![
                VkBufferEntry::create(ctx, 64, BufUse::TRANSFER_SRC, host, false).unwrap(),
            ],
        };
        let lost_tl = |dev: &ash::Device, _sem: vk::Semaphore, _val: GpuFenceSeq| {
            // SAFETY: Real idle drain in test before returning synthetic `ERROR_DEVICE_LOST`.
            unsafe { dev.device_wait_idle() }.unwrap();
            Err(vk::Result::ERROR_DEVICE_LOST)
        };
        let lost_err = VkBackendError::VulkanApi {
            op: "vkWaitSemaphores",
            code: vk::Result::ERROR_DEVICE_LOST.as_raw(),
        };

        // 1. pres_res = Err + StillInFlight -> retains swapchain & buffers, then reclaims via DeviceLost.
        let sub1 = mk_sub(r.context().unwrap());
        assert_eq!(
            r.complete_submitted_present_with_wait(
                sub1,
                |_, _, _| Err(vk::Result::ERROR_OUT_OF_HOST_MEMORY),
                |_, _| Err(vk::Result::ERROR_OUT_OF_HOST_MEMORY),
            )
            .unwrap_err(),
            VkBackendError::VulkanApi {
                op: "vkQueueWaitIdle",
                code: vk::Result::ERROR_OUT_OF_HOST_MEMORY.as_raw(),
            }
        );
        assert_eq!(
            (
                r.retained_swapchains.len(),
                r.retained_buffers.len(),
                r.swapchain_hook().phase()
            ),
            (1, 2, SwapchainHookPhase::Suspended)
        );
        assert_eq!(
            r.try_reclaim_in_flight_with_wait(lost_tl, |_, _| Err(vk::Result::ERROR_DEVICE_LOST)),
            Err(lost_err.clone())
        );
        assert!(r.retained_swapchains.is_empty() && r.retained_buffers.is_empty());

        let recreate_sc = |r: &mut VkHeadlessRenderer| {
            ensure_swapchain(
                r.context.as_ref().unwrap(),
                &mut r.swapchain,
                &mut r.swapchain_hook,
                32,
                32,
                PixelFormat::Rgba8Unorm,
            )
            .unwrap();
        };

        // 2. pres_res = Err + DeviceLost -> destroys swapchain & buffers cleanly.
        recreate_sc(&mut r);
        let sub2 = mk_sub(r.context().unwrap());
        assert_eq!(
            r.complete_submitted_present_with_wait(sub2, lost_tl, |_, _| Err(
                vk::Result::ERROR_DEVICE_LOST
            ))
            .unwrap_err(),
            lost_err
        );
        assert!(r.swapchain.is_none() && r.retained_swapchains.is_empty());

        // 3. pres_res = Err + Completed -> destroys swapchain & propagates present error.
        recreate_sc(&mut r);
        let sub3 = mk_sub(r.context().unwrap());
        assert_eq!(
            r.complete_submitted_present_with_wait(sub3, wait_timeline_semaphore_raw, |dev, q| {
                // SAFETY: Real queue drain in test.
                unsafe { dev.queue_wait_idle(q) }
            })
            .unwrap_err(),
            ood()
        );
        assert!(r.swapchain.is_none() && r.retained_swapchains.is_empty());
        assert_eq!(r.finish().unwrap().error_count, 0);
    }

    #[test]
    fn destroy_resources_and_finish_with_wait_honor_in_flight_and_device_lost() {
        use ash::vk;

        use crate::cmd_ops::WaitOutcome;

        // 1. destroy_resources_with_wait with OUT_OF_HOST_MEMORY keeps all resources intact;
        //    subsequent real finish() tears down cleanly with 0 leaks.
        let (mut r_keep, _, _, _) = seed_32x32_renderer();
        let out = r_keep.destroy_resources_with_wait(|_| Err(vk::Result::ERROR_OUT_OF_HOST_MEMORY));
        assert_eq!(
            out,
            WaitOutcome::StillInFlight(VkBackendError::VulkanApi {
                op: "vkDeviceWaitIdle",
                code: vk::Result::ERROR_OUT_OF_HOST_MEMORY.as_raw(),
            })
        );
        assert!(!r_keep.buffers.is_empty());
        assert!(!r_keep.images.is_empty());
        assert!(!r_keep.pipelines.is_empty());
        assert!(r_keep.swapchain.is_some());
        assert_ne!(r_keep.pipeline_layout, vk::PipelineLayout::null());
        assert_eq!(r_keep.finish().unwrap().error_count, 0);

        // 2. finish_with_wait under ERROR_DEVICE_LOST destroys everything cleanly and returns -4.
        let (r_lost, _, _, _) = seed_32x32_renderer();
        let sink_lost = r_lost.context().unwrap().validation_sink_handle();
        let err_lost = r_lost
            .finish_with_wait(|dev| {
                // SAFETY: Real idle drain before returning synthetic `ERROR_DEVICE_LOST` in test.
                unsafe { dev.device_wait_idle() }.unwrap();
                Err(vk::Result::ERROR_DEVICE_LOST)
            })
            .unwrap_err();
        assert_eq!(
            err_lost,
            VkBackendError::VulkanApi {
                op: "vkDeviceWaitIdle",
                code: vk::Result::ERROR_DEVICE_LOST.as_raw(),
            }
        );
        assert_eq!(sink_lost.lock().unwrap().error_count, 0);

        // 3. finish_with_wait calls wait_device EXACTLY ONCE even if a 2nd call would return Ok(()).
        let (r_busy, _, _, _) = seed_32x32_renderer();
        let sink_busy = r_busy.context().unwrap().validation_sink_handle();
        let mut finish_calls = 0_u32;
        let err_busy = r_busy
            .finish_with_wait(|_| {
                finish_calls = finish_calls.saturating_add(1);
                if finish_calls == 1 {
                    Err(vk::Result::ERROR_OUT_OF_HOST_MEMORY)
                } else {
                    Ok(())
                }
            })
            .unwrap_err();
        assert_eq!(finish_calls, 1);
        assert_eq!(
            err_busy,
            VkBackendError::VulkanApi {
                op: "vkDeviceWaitIdle",
                code: vk::Result::ERROR_OUT_OF_HOST_MEMORY.as_raw(),
            }
        );
        assert_eq!(sink_busy.lock().unwrap().error_count, 0);

        // 4. Drop path (`drop_with_wait`) under StillInFlight calls wait_device once and abandons
        //    context handles so subsequent Drop does not run a second wait or destroy VkDevice.
        let (mut r_drop, _, _, _) = seed_32x32_renderer();
        let sink_drop = r_drop.context().unwrap().validation_sink_handle();
        let mut drop_calls = 0_u32;
        r_drop.drop_with_wait(|_| {
            drop_calls = drop_calls.saturating_add(1);
            if drop_calls == 1 {
                Err(vk::Result::ERROR_OUT_OF_HOST_MEMORY)
            } else {
                Ok(())
            }
        });
        assert_eq!(drop_calls, 1);
        assert!(r_drop.context.as_ref().unwrap().handles().is_err());
        assert!(!r_drop.buffers.is_empty());
        drop(r_drop);
        assert_eq!(sink_drop.lock().unwrap().error_count, 0);
    }

    #[test]
    fn retained_swapchain_drains_even_without_pending_in_flight_before_recreate() {
        use std::ops::BitOr;

        use ash::vk::{self, BufferUsageFlags as BufUse, MemoryPropertyFlags as Mpf};

        use super::SubmittedFrame;
        use crate::SwapchainHookPhase;
        use crate::cmd_ops::{validate_present_bounds, wait_timeline_semaphore_raw};
        use crate::context_probe::vk_err;
        use crate::resources::VkBufferEntry;

        let (mut r, img, _, _) = seed_32x32_renderer();
        let full32 = r32(0, 0, 32, 32);
        let pkt = PresentPacket {
            frame_id: FrameId::new(2),
            target: img,
            has_temporal_inputs: false,
            reset: false,
            guest_rect: full32,
            transform: PresentTransform::Identity,
            swapchain_width: 32,
            swapchain_height: 32,
            swapchain_format: PixelFormat::Rgba8Unorm,
            filter: viberden_gpu_core::PresentFilterMode::Bilinear,
            free_present_slots: 2,
        };
        let plan = validate_present_bounds(&pkt, 32, 32).unwrap();
        let host = Mpf::HOST_VISIBLE.bitor(Mpf::HOST_COHERENT);
        let ood = vk_err("vkQueuePresentKHR", vk::Result::ERROR_OUT_OF_DATE_KHR);
        let oom = VkBackendError::VulkanApi {
            op: "vkQueueWaitIdle",
            code: vk::Result::ERROR_OUT_OF_HOST_MEMORY.as_raw(),
        };
        let sub = SubmittedFrame {
            pkt: &pkt,
            plan,
            fence_seq: GpuFenceSeq::new(1),
            pres_res: Err(ood.clone()),
            readback: VkBufferEntry::create(
                r.context().unwrap(),
                4096,
                BufUse::TRANSFER_DST,
                host,
                false,
            )
            .unwrap(),
            stagings: Vec::new(),
        };

        // 1. pres_res = Err + wait_tl = Ok + wait_q = OOM -> retains swapchain with pending_in_flight = None.
        assert_eq!(
            r.complete_submitted_present_with_wait(sub, wait_timeline_semaphore_raw, |_, _| Err(
                vk::Result::ERROR_OUT_OF_HOST_MEMORY
            ),)
                .unwrap_err(),
            ood
        );
        assert_eq!(r.retained_swapchains.len(), 1);
        assert_eq!(r.pending_in_flight, None);
        assert!(r.swapchain.is_none());
        assert_eq!(r.swapchain_hook().phase(), SwapchainHookPhase::Suspended);

        // 2. Next frame with failing wait_q rejects BEFORE recreating swapchain.
        let next_frame = [mk_present(2, img, full32, 32, 32)];
        assert_eq!(
            r.render_frame_packets_with_waits(
                &next_frame,
                wait_timeline_semaphore_raw,
                |_, _| Err(vk::Result::ERROR_OUT_OF_HOST_MEMORY),
            )
            .unwrap_err(),
            oom
        );
        assert_eq!(r.retained_swapchains.len(), 1);
        assert!(r.swapchain.is_none());
        assert_eq!(r.swapchain_hook().create_count(), 1);

        // 3. Once wait_q succeeds, retained swapchain drains before swapchain recreation & frame renders.
        let rendered = r.render_frame_packets(&next_frame).unwrap();
        assert!(r.retained_swapchains.is_empty());
        assert!(r.swapchain.is_some());
        assert_eq!(r.swapchain_hook().create_count(), 2);
        assert_eq!(rendered.fence_seq, GpuFenceSeq::new(2));
        assert_eq!(r.finish().unwrap().error_count, 0);
    }

    #[test]
    fn begin_render_pass_rejects_load_on_uninitialized_image_and_allows_load_after_clear() {
        let mut r = VkHeadlessRenderer::new(val_ctx()).unwrap();
        let img = ih(1);
        let full32 = r32(0, 0, 32, 32);

        // 1. Audit reproduction: LOAD (`clear_color: None`) on a fresh UNDEFINED image fails closed
        //    and rolls back the newly created image cleanly.
        let bad_load = [
            RP::CreateImage {
                handle: img,
                width: 32,
                height: 32,
                format: PixelFormat::Rgba8Unorm,
            },
            RP::BeginRenderPass {
                target: img,
                width: 32,
                height: 32,
                clear_color: None,
            },
            RP::EndRenderPass,
            mk_present(1, img, full32, 32, 32),
        ];
        assert_eq!(
            r.render_frame_packets(&bad_load).unwrap_err(),
            VkBackendError::RecorderStateViolation("load_uninitialized_image")
        );
        assert!(!r.images.contains_key(&img));

        // 2. Initial CLEAR initializes layout, allowing subsequent LOAD both in the same frame and next frame.
        let clear_then_load = [
            RP::CreateImage {
                handle: img,
                width: 32,
                height: 32,
                format: PixelFormat::Rgba8Unorm,
            },
            RP::BeginRenderPass {
                target: img,
                width: 32,
                height: 32,
                clear_color: Some([0.25, 0.5, 0.75, 1.0]),
            },
            RP::EndRenderPass,
            RP::BeginRenderPass {
                target: img,
                width: 32,
                height: 32,
                clear_color: None,
            },
            RP::EndRenderPass,
            mk_present(1, img, full32, 32, 32),
        ];
        let f1 = r.render_frame_packets(&clear_then_load).unwrap();
        let next_load = [
            RP::BeginRenderPass {
                target: img,
                width: 32,
                height: 32,
                clear_color: None,
            },
            RP::EndRenderPass,
            mk_present(2, img, full32, 32, 32),
        ];
        let f2 = r.render_frame_packets(&next_load).unwrap();
        assert_eq!(f1.pixel_hash, f2.pixel_hash);

        // 3. Cross-frame UNDEFINED guard: create img2 in frame 3 without clearing it, then reject
        //    LOAD on img2 in frame 4 (testing `img.layout == UNDEFINED` outside `pending`).
        let img2 = ih(2);
        let create_unused_img2 = [
            RP::CreateImage {
                handle: img2,
                width: 32,
                height: 32,
                format: PixelFormat::Rgba8Unorm,
            },
            mk_present(3, img, full32, 32, 32),
        ];
        r.render_frame_packets(&create_unused_img2).unwrap();
        let bad_cross_frame_load = [
            RP::BeginRenderPass {
                target: img2,
                width: 32,
                height: 32,
                clear_color: None,
            },
            RP::EndRenderPass,
            mk_present(4, img2, full32, 32, 32),
        ];
        assert_eq!(
            r.render_frame_packets(&bad_cross_frame_load).unwrap_err(),
            VkBackendError::RecorderStateViolation("load_uninitialized_image")
        );
        assert!(r.images.contains_key(&img2));
        assert_eq!(r.finish().unwrap().error_count, 0);
    }

    #[test]
    fn b2_rejects_partial_initial_clear_and_allows_partial_ops_after_full_clear() {
        let mut r = VkHeadlessRenderer::new(val_ctx()).unwrap();
        let img = ih(10);
        let full16 = r32(0, 0, 16, 16);
        let create16 = RP::CreateImage {
            handle: img,
            width: 16,
            height: 16,
            format: PixelFormat::Rgba8Unorm,
        };

        // 1. Audit B2 repro: 8x8 clear -> 16x16 present (plus 8x16 and 16x8) rejected before submit.
        for (w, h) in [(8, 8), (8, 16), (16, 8)] {
            let partial_init = [
                create16.clone(),
                RP::BeginRenderPass {
                    target: img,
                    width: w,
                    height: h,
                    clear_color: Some([1.0, 0.0, 0.0, 1.0]),
                },
                RP::EndRenderPass,
                mk_present(1, img, full16, 16, 16),
            ];
            assert_eq!(
                r.render_frame_packets(&partial_init).unwrap_err(),
                VkBackendError::RecorderStateViolation("partial_initial_clear_uninitialized_image")
            );
            assert!(!r.images.contains_key(&img));
        }

        // 2. Positive control: full 16x16 blue clear -> same-frame partial 8x8 red clear preserves blue outside 8x8.
        let full_then_partial = [
            create16,
            RP::BeginRenderPass {
                target: img,
                width: 16,
                height: 16,
                clear_color: Some([0.0, 0.0, 1.0, 1.0]),
            },
            RP::EndRenderPass,
            RP::BeginRenderPass {
                target: img,
                width: 8,
                height: 8,
                clear_color: Some([1.0, 0.0, 0.0, 1.0]),
            },
            RP::EndRenderPass,
            mk_present(1, img, full16, 16, 16),
        ];
        let f1 = r.render_frame_packets(&full_then_partial).unwrap();
        assert!(r.images.get(&img).unwrap().initialized);
        assert_eq!(px(&f1.rgba_bytes, 16, 0, 0), &[255, 0, 0, 255]);
        assert_eq!(px(&f1.rgba_bytes, 16, 7, 7), &[255, 0, 0, 255]);
        assert_eq!(px(&f1.rgba_bytes, 16, 8, 0), &[0, 0, 255, 255]);
        assert_eq!(px(&f1.rgba_bytes, 16, 0, 8), &[0, 0, 255, 255]);
        assert_eq!(px(&f1.rgba_bytes, 16, 15, 15), &[0, 0, 255, 255]);

        // 3. Subsequent frame: partial 4x4 green clear + partial LOAD preserves all untouched regions.
        let next_partial = [
            RP::BeginRenderPass {
                target: img,
                width: 4,
                height: 4,
                clear_color: Some([0.0, 1.0, 0.0, 1.0]),
            },
            RP::EndRenderPass,
            RP::BeginRenderPass {
                target: img,
                width: 8,
                height: 8,
                clear_color: None,
            },
            RP::EndRenderPass,
            mk_present(2, img, full16, 16, 16),
        ];
        let f2 = r.render_frame_packets(&next_partial).unwrap();
        assert_eq!(px(&f2.rgba_bytes, 16, 0, 0), &[0, 255, 0, 255]);
        assert_eq!(px(&f2.rgba_bytes, 16, 6, 6), &[255, 0, 0, 255]);
        assert_eq!(px(&f2.rgba_bytes, 16, 12, 12), &[0, 0, 255, 255]);
        assert_eq!(r.finish().unwrap().error_count, 0);
    }

    #[test]
    fn b2_submit_failure_discards_provisional_init_and_recreated_image_starts_undefined() {
        use ash::vk;

        use crate::cmd_ops::wait_timeline_semaphore_raw;

        let mut r = VkHeadlessRenderer::new(val_ctx()).unwrap();
        let (img1, img2, img3) = (ih(1), ih(2), ih(3));
        let full16 = r32(0, 0, 16, 16);
        let mk_img = |handle| RP::CreateImage {
            handle,
            width: 16,
            height: 16,
            format: PixelFormat::Rgba8Unorm,
        };
        let mk_pass = |target, width, height, clear_color| RP::BeginRenderPass {
            target,
            width,
            height,
            clear_color,
        };

        // 1. Frame 1 initializes img1 and creates unused img2 (persists with initialized=false).
        r.render_frame_packets(&[
            mk_img(img1),
            mk_img(img2),
            mk_pass(img1, 16, 16, Some([0.0, 0.0, 1.0, 1.0])),
            RP::EndRenderPass,
            mk_present(1, img1, full16, 16, 16),
        ])
        .unwrap();
        assert!(!r.images.get(&img2).unwrap().initialized);

        // 2. Frame 2 full-clears img2 but fails at vkQueueSubmit -> provisional init is discarded.
        let full_clear_img2 = [
            mk_pass(img2, 16, 16, Some([0.0, 1.0, 1.0, 1.0])),
            RP::EndRenderPass,
            mk_present(2, img2, full16, 16, 16),
        ];
        let submit_err = r
            .render_frame_packets_with_hooks(
                &full_clear_img2,
                |_, _, _| Err(vk::Result::ERROR_OUT_OF_HOST_MEMORY),
                wait_timeline_semaphore_raw,
                |dev, q| {
                    // SAFETY: Real queue drain if called.
                    unsafe { dev.queue_wait_idle(q) }
                },
            )
            .unwrap_err();
        assert_eq!(
            submit_err,
            VkBackendError::VulkanApi {
                op: "vkQueueSubmit",
                code: vk::Result::ERROR_OUT_OF_HOST_MEMORY.as_raw(),
            }
        );
        assert!(!r.images.get(&img2).unwrap().initialized);
        assert_eq!(r.images.get(&img2).unwrap().layout, Lay::UNDEFINED);

        // 3. LOAD, partial clear, and bare present on img2 still fail closed after failed submit.
        assert_eq!(
            r.render_frame_packets(&[mk_present(2, img2, full16, 16, 16)])
                .unwrap_err(),
            VkBackendError::RecorderStateViolation("present_uninitialized_image")
        );
        assert_eq!(
            r.render_frame_packets(&[
                mk_pass(img2, 8, 8, Some([1.0, 0.0, 0.0, 1.0])),
                RP::EndRenderPass,
                mk_present(2, img2, full16, 16, 16),
            ])
            .unwrap_err(),
            VkBackendError::RecorderStateViolation("partial_initial_clear_uninitialized_image")
        );

        // 4. Retry with full clear succeeds and publishes initialized=true.
        let retried = r.render_frame_packets(&full_clear_img2).unwrap();
        assert!(r.images.get(&img2).unwrap().initialized);
        assert_eq!(px(&retried.rgba_bytes, 16, 8, 8), &[0, 255, 255, 255]);

        // 5. Recreated image after pre-submit abort starts undefined (rejects bare present/LOAD).
        assert_eq!(
            r.render_frame_packets(&[
                mk_img(img3),
                mk_pass(img3, 16, 16, Some([1.0, 1.0, 0.0, 1.0])),
                RP::EndRenderPass,
                mk_present(3, img3, r32(8, 0, 16, 16), 16, 16),
            ])
            .unwrap_err(),
            VkBackendError::RecorderStateViolation("present_guest_rect_oob")
        );
        assert!(!r.images.contains_key(&img3));
        assert_eq!(
            r.render_frame_packets(&[mk_img(img3), mk_present(3, img3, full16, 16, 16)])
                .unwrap_err(),
            VkBackendError::RecorderStateViolation("present_uninitialized_image")
        );
        assert_eq!(r.finish().unwrap().error_count, 0);
    }

    #[test]
    fn pure_pending_image_states_tracks_provisional_layout_and_init() {
        use super::PendingImageStates;

        let mut pending = PendingImageStates::default();
        let (a, b) = (ih(1), ih(2));
        assert_eq!(
            pending.layout(a, Lay::COLOR_ATTACHMENT_OPTIMAL),
            Lay::COLOR_ATTACHMENT_OPTIMAL
        );
        assert!(!pending.is_initialized(a, false));
        assert!(pending.is_initialized(a, true));

        pending.layouts.insert(a, Lay::TRANSFER_SRC_OPTIMAL);
        pending.initialized.insert(a);
        assert_eq!(
            pending.layout(a, Lay::COLOR_ATTACHMENT_OPTIMAL),
            Lay::TRANSFER_SRC_OPTIMAL
        );
        assert_eq!(
            pending.layout(b, Lay::TRANSFER_DST_OPTIMAL),
            Lay::TRANSFER_DST_OPTIMAL
        );
        assert!(pending.is_initialized(a, false));
        assert!(!pending.is_initialized(b, false));
    }
}
