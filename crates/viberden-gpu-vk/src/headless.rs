//! Vulkan 1.3+ headless frame renderer (`VK_EXT_headless_surface` / Windows `VK_KHR_win32_surface`
//! + `dynamicRendering`, `unsafe-island`, `docs/architecture.md` §8.4).
//!
//! Consumes [`RenderPacket`] batches validated by [`RecorderState`], manages GPU resources and
//! [`HeadlessSwapchain`], synchronizes frames with named timeline-semaphore waits (zero
//! `vkDeviceWaitIdle` in the frame path), and returns deterministic RGBA8 readbacks + XXH3 hashes.

use std::cell::Cell;
use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::fmt;
use std::marker::PhantomData;
use std::ops::BitOr;

use ash::vk::{self, BufferUsageFlags as BufUse, ImageLayout as Lay, MemoryPropertyFlags as Mpf};
use viberden_gpu_core::{
    PipelineKind, PresentLifecycleTracker, PresentPacket, RenderPacket, ReplayOutcome, Xxh3Hash128,
};
use viberden_types::{BufferHandle, FrameId, GpuFenceSeq, ImageHandle, PipelineHandle};

use crate::cmd_ops::{
    PresentTransferArgs, QuadDrawArgs, ValidatedPresentPlan as Plan, WaitOutcome,
    classify_wait_result, cmd_begin_color_rendering, cmd_copy_buffer_with_barriers, cmd_draw_quad,
    cmd_image_barrier, cmd_present_via_intermediate, normalize_present_readback_rgba8,
    validate_draw_vb_range, validate_frame_present_multiplicity, validate_present_bounds,
    validate_render_pass_init, validate_upload_range, wait_timeline_semaphore_raw,
};
use crate::context_probe::vk_err;
use crate::resources::{
    VkBufferEntry, VkImageEntry, VkTransferImage, create_quad_pipeline,
    create_quad_pipeline_layout, dev_handles,
};
use crate::swapchain::{
    HeadlessSwapchain, RetiredSwapchain, RetirementProof, ensure_swapchain,
    reap_retired_swapchains, retire_old_swapchain, validate_present_format_features,
};
use crate::{
    DriverVersion, GlobalDrainReason, HeadlessSurfaceKind, PresentSlotQueue, PresentSlotToken,
    RecordedAction as A, RecorderState, SwapchainHookState, ValidationReport, VkBackendError as E,
    VkHeadlessContext,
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
    slot_token: PresentSlotToken,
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
    pub surface_kind: HeadlessSurfaceKind,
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

fn destroy_transfer_images(ctx: &VkHeadlessContext, imgs: Vec<VkTransferImage>) {
    for img in imgs {
        img.destroy(ctx);
    }
}

fn ensure_transfer_image(
    ctx: &VkHeadlessContext,
    slot: &mut Option<VkTransferImage>,
    width: u32,
    height: u32,
    vk_format: vk::Format,
) -> Result<(), E> {
    if slot
        .as_ref()
        .is_some_and(|t| t.matches(width, height, vk_format))
    {
        return Ok(());
    }
    let next = VkTransferImage::create(ctx, width, height, vk_format)?;
    if let Some(old) = slot.replace(next) {
        old.destroy(ctx);
    }
    Ok(())
}

/// Single-owner Vulkan 1.3 headless renderer (`!Send + !Sync`, belongs to the GPU Reference Thread).
pub struct VkHeadlessRenderer {
    context: Option<VkHeadlessContext>,
    recorder: RecorderState,
    present_slots: PresentSlotQueue,
    present_lifecycle: PresentLifecycleTracker,
    swapchain_hook: SwapchainHookState,
    swapchain: Option<HeadlessSwapchain>,
    present_intermediate: Option<VkTransferImage>,
    present_crop_aux: Option<VkTransferImage>,
    buffers: BTreeMap<BufferHandle, VkBufferEntry>,
    images: BTreeMap<ImageHandle, VkImageEntry>,
    pipelines: BTreeMap<PipelineHandle, vk::Pipeline>,
    pipeline_layout: vk::PipelineLayout,
    retained_buffers: Vec<VkBufferEntry>,
    retained_transfer_images: Vec<VkTransferImage>,
    retired_swapchains: VecDeque<RetiredSwapchain>,
    pending_in_flight: Option<GpuFenceSeq>,
    last_completed_fence: GpuFenceSeq,
    global_drain_count: u64,
    last_global_drain_reason: Option<GlobalDrainReason>,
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
            present_slots: PresentSlotQueue::exact_sync(),
            present_lifecycle: PresentLifecycleTracker::new(),
            swapchain_hook: SwapchainHookState::new(),
            swapchain: None,
            present_intermediate: None,
            present_crop_aux: None,
            buffers: BTreeMap::new(),
            images: BTreeMap::new(),
            pipelines: BTreeMap::new(),
            pipeline_layout,
            retained_buffers: Vec::new(),
            retained_transfer_images: Vec::new(),
            retired_swapchains: VecDeque::new(),
            pending_in_flight: None,
            last_completed_fence: GpuFenceSeq::ZERO,
            global_drain_count: 0,
            last_global_drain_reason: None,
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

    #[must_use]
    pub const fn present_slots(&self) -> &PresentSlotQueue {
        &self.present_slots
    }

    #[must_use]
    pub fn free_present_slots(&self) -> u32 {
        self.present_slots.free_slots()
    }

    #[must_use]
    pub const fn present_lifecycle(&self) -> &PresentLifecycleTracker {
        &self.present_lifecycle
    }

    #[must_use]
    pub const fn global_drain_count(&self) -> u64 {
        self.global_drain_count
    }

    #[must_use]
    pub const fn last_global_drain_reason(&self) -> Option<GlobalDrainReason> {
        self.last_global_drain_reason
    }

    #[must_use]
    pub fn retired_swapchain_count(&self) -> usize {
        self.retired_swapchains.len()
    }

    /// Runs an explicit global device drain (`vkDeviceWaitIdle`) at a permitted §5.3 boundary,
    /// recording reason and count and reclaiming retired swapchains, retained buffers, and slots.
    pub fn global_drain(&mut self, reason: GlobalDrainReason) -> Result<(), E> {
        self.global_drain_with_wait(reason, |dev| {
            // SAFETY: Single-owner explicit §5.3 boundary drain (`reason` recorded).
            unsafe { dev.device_wait_idle() }
        })
    }

    pub(crate) fn global_drain_with_wait(
        &mut self,
        reason: GlobalDrainReason,
        wait_device: impl FnOnce(&ash::Device) -> Result<(), vk::Result>,
    ) -> Result<(), E> {
        let ctx = self.context.as_ref().ok_or_else(finished_err)?;
        let (_, dev) = dev_handles(ctx)?;
        self.global_drain_count = self.global_drain_count.saturating_add(1);
        self.last_global_drain_reason = Some(reason);
        let outcome = classify_wait_result("vkDeviceWaitIdle", wait_device(dev));
        match outcome {
            WaitOutcome::StillInFlight(err) => Err(err),
            WaitOutcome::Completed | WaitOutcome::DeviceLost => {
                for entry in std::mem::take(&mut self.retired_swapchains) {
                    entry.swapchain.destroy_after_device_idle(dev);
                }
                destroy_buffers(ctx, std::mem::take(&mut self.retained_buffers));
                destroy_transfer_images(ctx, std::mem::take(&mut self.retained_transfer_images));
                self.pending_in_flight = None;
                let _ = self.present_slots.recover_all_after_drain();
                let _ = self.present_lifecycle.abort_to_close();
                if matches!(outcome, WaitOutcome::DeviceLost) {
                    Err(vk_err("vkDeviceWaitIdle", vk::Result::ERROR_DEVICE_LOST))
                } else {
                    Ok(())
                }
            }
        }
    }

    /// Explicitly recovers retained present slots once no in-flight GPU work or retired swapchain remains.
    pub fn recover_retained_present_slots(&mut self) -> Result<u32, E> {
        if self.pending_in_flight.is_some() || !self.retired_swapchains.is_empty() {
            return Err(E::PresentSlotViolation("in_flight_work_still_pending"));
        }
        let recovered = self.present_slots.recover_all_after_drain();
        let _ = self.present_lifecycle.abort_to_close();
        Ok(recovered)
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
            if let Some(sc) = self.swapchain.as_ref() {
                if sc.acquire_fence_in_flight
                    && let Some(sc) = self.swapchain.take()
                    && let Ok((_, dev)) = dev_handles(ctx)
                {
                    retire_old_swapchain(
                        dev,
                        Some(sc),
                        &mut self.retired_swapchains,
                        false,
                        ctx.swapchain_maintenance1_enabled(),
                    );
                }
                self.swapchain_hook.suspend();
            }
            readback.destroy(ctx);
        }
        self.abort_pre_acquire(stagings, created);
    }

    fn destroy_resources_with_wait(
        &mut self,
        reason: GlobalDrainReason,
        wait_device: impl FnOnce(&ash::Device) -> Result<(), vk::Result>,
    ) -> WaitOutcome {
        let Some(ctx) = self.context.as_ref() else {
            return WaitOutcome::Completed;
        };
        let Ok((_, dev)) = dev_handles(ctx) else {
            return WaitOutcome::Completed;
        };
        self.global_drain_count = self.global_drain_count.saturating_add(1);
        self.last_global_drain_reason = Some(reason);
        let outcome = classify_wait_result("vkDeviceWaitIdle", wait_device(dev));
        if matches!(outcome, WaitOutcome::StillInFlight(_)) {
            return outcome;
        }
        if let Some(sc) = self.swapchain.take() {
            sc.destroy_after_device_idle(dev);
            self.swapchain_hook.suspend();
        }
        for entry in std::mem::take(&mut self.retired_swapchains) {
            entry.swapchain.destroy_after_device_idle(dev);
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
        if let Some(img) = self.present_intermediate.take() {
            img.destroy(ctx);
        }
        if let Some(img) = self.present_crop_aux.take() {
            img.destroy(ctx);
        }
        destroy_transfer_images(ctx, std::mem::take(&mut self.retained_transfer_images));
        for (_, img) in std::mem::take(&mut self.images) {
            img.destroy(ctx);
        }
        for (_, buf) in std::mem::take(&mut self.buffers) {
            buf.destroy(ctx);
        }
        destroy_buffers(ctx, std::mem::take(&mut self.retained_buffers));
        self.pending_in_flight = None;
        let _ = self.present_slots.recover_all_after_drain();
        let _ = self.present_lifecycle.abort_to_close();
        outcome
    }

    fn drop_with_wait(&mut self, wait_device: impl FnOnce(&ash::Device) -> Result<(), vk::Result>) {
        let outcome = self.destroy_resources_with_wait(GlobalDrainReason::Shutdown, wait_device);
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
        let res_outcome =
            self.destroy_resources_with_wait(GlobalDrainReason::Shutdown, wait_device);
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
        let (target_vk, old_lay, src_w, src_h) = (
            img.image,
            pending.layout(pkt.target, img.layout),
            img.width,
            img.height,
        );
        // Validate packet fields fail-closed before creating or resizing the swapchain.
        validate_present_bounds(pkt, src_w, src_h, vk::Format::R8G8B8A8_UNORM)?;
        let ctx = self.context.as_ref().ok_or_else(finished_err)?;
        let (sw, sh, fmt) = (
            pkt.swapchain_width,
            pkt.swapchain_height,
            pkt.swapchain_format,
        );
        ensure_swapchain(
            ctx,
            &mut self.swapchain,
            &mut self.retired_swapchains,
            &mut self.swapchain_hook,
            self.last_completed_fence,
            sw,
            sh,
            fmt,
        )?;
        let sc_vk_fmt = self
            .swapchain
            .as_ref()
            .ok_or(E::SwapchainNotSuspended)?
            .vk_format;
        let plan = validate_present_bounds(pkt, src_w, src_h, sc_vk_fmt)?;
        let (h, _) = dev_handles(ctx)?;
        // SAFETY: `h.instance` and `h.physical_device` are live handles.
        let guest_props = unsafe {
            h.instance.get_physical_device_format_properties(
                h.physical_device,
                vk::Format::R8G8B8A8_UNORM,
            )
        };
        // SAFETY: `h.instance` and `h.physical_device` are live handles.
        let dst_props = unsafe {
            h.instance
                .get_physical_device_format_properties(h.physical_device, sc_vk_fmt)
        };
        validate_present_format_features(
            plan.use_copy,
            plan.needs_crop_aux,
            plan.vk_filter,
            guest_props.optimal_tiling_features,
            dst_props.optimal_tiling_features,
        )?;
        ensure_transfer_image(ctx, &mut self.present_intermediate, sw, sh, sc_vk_fmt)?;
        if plan.needs_crop_aux {
            ensure_transfer_image(
                ctx,
                &mut self.present_crop_aux,
                plan.rect_extent[0],
                plan.rect_extent[1],
                vk::Format::R8G8B8A8_UNORM,
            )?;
        }
        let rb_sz = u64::try_from(plan.readback_bytes)
            .map_err(|_| E::ReadbackError(String::from("readback_size_overflow")))?;
        let rb = VkBufferEntry::create_readback(ctx, rb_sz, BufUse::TRANSFER_DST)?;
        match self.recorder.prepare_submit() {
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
        let (img_idx, sc_img, render_done, reacquired) = {
            let sc = self.swapchain.as_mut().ok_or(E::SwapchainNotSuspended)?;
            let (nil, f) = (vk::Semaphore::null(), sc.acquire_fence);
            sc.acquire_fence_in_flight = true;
            let _dpi = h.enter_surface_dpi_scope();
            // SAFETY: `sc.swapchain` and `sc.acquire_fence` are live on `dev`.
            let acquire_res =
                unsafe { sc.loader.acquire_next_image(sc.swapchain, u64::MAX, nil, f) };
            let (img_idx, _) = match acquire_res {
                Ok(pair) => pair,
                Err(e) => {
                    sc.acquire_fence_in_flight = false;
                    return Err(vk_err("vkAcquireNextImageKHR", e));
                }
            };
            // SAFETY: `sc.acquire_fence` was submitted to `acquire_next_image` above.
            unsafe { dev.wait_for_fences(&[f], true, u64::MAX) }
                .map_err(|e| vk_err("vkWaitForFences", e))?;
            sc.acquire_fence_in_flight = false;
            // SAFETY: `sc.acquire_fence` is signaled and idle after `wait_for_fences`.
            unsafe { dev.reset_fences(&[f]) }.map_err(|e| vk_err("vkResetFences", e))?;
            let ood = || vk_err("vkAcquireNextImageKHR", vk::Result::ERROR_OUT_OF_DATE_KHR);
            let idx = usize::try_from(img_idx).map_err(|_| ood())?;
            let sc_img = sc.images.get(idx).copied().ok_or_else(ood)?;
            let render_done = sc.render_finished.get(idx).copied().ok_or_else(ood)?;
            sc.wait_and_reset_present_fence(dev, idx)?;
            let reacquired = sc.on_image_acquired(img_idx);
            (img_idx, sc_img, render_done, reacquired)
        };
        self.swapchain_hook.record_acquire()?;
        reap_retired_swapchains(
            dev,
            &mut self.retired_swapchains,
            reacquired,
            self.last_completed_fence,
        )?;
        let inter = self
            .present_intermediate
            .as_ref()
            .ok_or(viol("missing_present_intermediate"))?;
        let aux_crop = if plan.needs_crop_aux {
            let aux = self
                .present_crop_aux
                .as_ref()
                .ok_or(viol("missing_present_crop_aux"))?;
            Some((aux.image, aux.layout))
        } else {
            None
        };
        cmd_image_barrier(dev, cb, target_vk, old_lay, Lay::TRANSFER_SRC_OPTIMAL)?;
        pending
            .layouts
            .insert(pkt.target, Lay::TRANSFER_SRC_OPTIMAL);
        cmd_present_via_intermediate(
            dev,
            cb,
            PresentTransferArgs {
                src_img: target_vk,
                aux_crop,
                inter_img: inter.image,
                inter_old_layout: inter.layout,
                sc_img,
                rb_buf: readback,
                plan,
            },
        )?;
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
    ) -> Result<(), E> {
        if self.pending_in_flight.is_none() && self.retired_swapchains.is_empty() {
            return Ok(());
        }
        let ctx = self.context.as_ref().ok_or_else(finished_err)?;
        let (h, dev) = dev_handles(ctx)?;
        let mut completed_fence = None;
        if let Some(fence_seq) = self.pending_in_flight {
            match classify_wait_result(
                "vkWaitSemaphores",
                wait_tl(dev, h.timeline_semaphore, fence_seq),
            ) {
                WaitOutcome::Completed => {
                    destroy_buffers(ctx, std::mem::take(&mut self.retained_buffers));
                    destroy_transfer_images(
                        ctx,
                        std::mem::take(&mut self.retained_transfer_images),
                    );
                    self.pending_in_flight = None;
                    self.last_completed_fence = self.last_completed_fence.max(fence_seq);
                    completed_fence = Some(fence_seq);
                }
                WaitOutcome::DeviceLost => {
                    for entry in std::mem::take(&mut self.retired_swapchains) {
                        entry.swapchain.destroy_after_device_idle(dev);
                    }
                    destroy_buffers(ctx, std::mem::take(&mut self.retained_buffers));
                    destroy_transfer_images(
                        ctx,
                        std::mem::take(&mut self.retained_transfer_images),
                    );
                    self.pending_in_flight = None;
                    let _ = self.present_slots.recover_all_after_drain();
                    let _ = self.present_lifecycle.abort_to_close();
                    return Err(vk_err("vkWaitSemaphores", vk::Result::ERROR_DEVICE_LOST));
                }
                WaitOutcome::StillInFlight(err) => return Err(err),
            }
        }
        reap_retired_swapchains(
            dev,
            &mut self.retired_swapchains,
            false,
            self.last_completed_fence,
        )?;
        let needs_global_drain = self
            .retired_swapchains
            .iter()
            .any(|r| r.proof == RetirementProof::RequireGlobalDrain);
        if needs_global_drain {
            return Err(E::SwapchainStateViolation(
                "retired_swapchain_requires_global_drain",
            ));
        }
        if let Some(fence_seq) = completed_fence {
            let _ = self.present_slots.release_retained_up_to(fence_seq);
            let _ = self.present_lifecycle.abort_to_close();
        }
        Ok(())
    }

    fn retire_failed_present_swapchain(
        swapchain: &mut Option<HeadlessSwapchain>,
        retired: &mut VecDeque<RetiredSwapchain>,
        hook: &mut SwapchainHookState,
    ) {
        if let Some(old_sc) = swapchain.take() {
            retired.push_back(RetiredSwapchain {
                swapchain: old_sc,
                proof: RetirementProof::RequireGlobalDrain,
            });
            hook.suspend();
        }
    }

    fn finalize_completed_present(
        present_slots: &mut PresentSlotQueue,
        present_lifecycle: &mut PresentLifecycleTracker,
        swapchain_hook: &mut SwapchainHookState,
        ctx: &VkHeadlessContext,
        sub: &SubmittedFrame<'_>,
        reap_res: Result<usize, E>,
    ) -> Result<Vec<u8>, E> {
        present_slots.release_on_fence(sub.slot_token, sub.fence_seq)?;
        present_lifecycle
            .close_present(sub.pkt.frame_id, sub.fence_seq)
            .map_err(|_| E::PresentSlotViolation("present_lifecycle_close_failed"))?;
        swapchain_hook.record_present()?;
        let _ = reap_res?;
        let mut bytes = sub.readback.read_host(ctx, sub.plan.readback_bytes)?;
        normalize_present_readback_rgba8(&mut bytes, sub.plan.dst_vk_format)?;
        Ok(bytes)
    }

    fn complete_submitted_present_with_wait(
        &mut self,
        sub: SubmittedFrame<'_>,
        wait_tl: impl FnOnce(&ash::Device, vk::Semaphore, GpuFenceSeq) -> Result<(), vk::Result>,
    ) -> Result<RenderedFrame, E> {
        let ctx = self.context.as_ref().ok_or_else(finished_err)?;
        let (h, dev) = dev_handles(ctx)?;
        // Named timeline wait only (zero frame-path `vkQueueWaitIdle`, §5.3).
        let wait_outcome = classify_wait_result(
            "vkWaitSemaphores",
            wait_tl(dev, h.timeline_semaphore, sub.fence_seq),
        );
        match wait_outcome {
            WaitOutcome::StillInFlight(err) => {
                self.retained_buffers.push(sub.readback);
                self.retained_buffers.extend(sub.stagings);
                if let Some(inter) = self.present_intermediate.take() {
                    self.retained_transfer_images.push(inter);
                }
                if let Some(aux) = self.present_crop_aux.take() {
                    self.retained_transfer_images.push(aux);
                }
                self.pending_in_flight = Some(sub.fence_seq);
                let _ = self.present_slots.retain_on_error(sub.slot_token);
                if sub.pres_res.is_err() {
                    Self::retire_failed_present_swapchain(
                        &mut self.swapchain,
                        &mut self.retired_swapchains,
                        &mut self.swapchain_hook,
                    );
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
                for entry in std::mem::take(&mut self.retired_swapchains) {
                    entry.swapchain.destroy_after_device_idle(dev);
                }
                sub.readback.destroy(ctx);
                destroy_buffers(ctx, sub.stagings);
                let _ = self.present_slots.recover_all_after_drain();
                let _ = self.present_lifecycle.abort_to_close();
                Err(vk_err("vkWaitSemaphores", vk::Result::ERROR_DEVICE_LOST))
            }
            WaitOutcome::Completed => {
                self.last_completed_fence = self.last_completed_fence.max(sub.fence_seq);
                let reap_res = reap_retired_swapchains(
                    dev,
                    &mut self.retired_swapchains,
                    false,
                    self.last_completed_fence,
                );
                let outcome = match sub.pres_res {
                    Err(e) => {
                        let _ = self.present_slots.retain_on_error(sub.slot_token);
                        Self::retire_failed_present_swapchain(
                            &mut self.swapchain,
                            &mut self.retired_swapchains,
                            &mut self.swapchain_hook,
                        );
                        Err(e)
                    }
                    Ok(_) => Self::finalize_completed_present(
                        &mut self.present_slots,
                        &mut self.present_lifecycle,
                        &mut self.swapchain_hook,
                        ctx,
                        &sub,
                        reap_res,
                    ),
                };
                sub.readback.destroy(ctx);
                destroy_buffers(ctx, sub.stagings);
                let rgba_bytes = outcome?;
                ctx.assert_no_validation_errors()?;
                Ok(RenderedFrame {
                    frame_id: sub.pkt.frame_id,
                    width: sub.plan.swapchain_dims[0],
                    height: sub.plan.swapchain_dims[1],
                    fence_seq: sub.fence_seq,
                    pixel_hash: Xxh3Hash128::of(&rgba_bytes),
                    rgba_bytes,
                })
            }
        }
    }

    fn queue_present_image(
        &mut self,
        img_idx: u32,
        render_done: vk::Semaphore,
        fence_seq: GpuFenceSeq,
    ) -> Result<bool, E> {
        let ctx = self.context.as_ref().ok_or_else(finished_err)?;
        let use_maint1 = ctx.swapchain_maintenance1_enabled();
        let (h, _) = dev_handles(ctx)?;
        let sc = self.swapchain.as_mut().ok_or(E::SwapchainNotSuspended)?;
        let idx = usize::try_from(img_idx)
            .map_err(|_| vk_err("vkQueuePresentKHR", vk::Result::ERROR_OUT_OF_DATE_KHR))?;
        let present_fence = if use_maint1 {
            sc.present_fences.get(idx).copied()
        } else {
            None
        };
        let (wait_sems, scs, idxs) = ([render_done], [sc.swapchain], [img_idx]);
        let fences = present_fence.map(|f| [f]);
        let mut fence_info = fences
            .as_ref()
            .map(|fs| vk::SwapchainPresentFenceInfoEXT::default().fences(fs));
        let mut p_info = vk::PresentInfoKHR::default()
            .wait_semaphores(&wait_sems)
            .swapchains(&scs)
            .image_indices(&idxs);
        if let Some(fi) = fence_info.as_mut() {
            p_info = p_info.push_next(fi);
        }
        let _dpi = h.enter_surface_dpi_scope();
        // SAFETY: `img_idx` was acquired above, `render_done` is signaled by `queue_submit`,
        // and any `present_fence` is unsignaled and idle after `wait_and_reset_present_fence`.
        let res = unsafe { sc.loader.queue_present(h.queue, &p_info) }
            .map_err(|e| vk_err("vkQueuePresentKHR", e));
        if res.is_ok() {
            sc.on_present_succeeded(img_idx, idx, present_fence.is_some(), fence_seq);
            viberden_frame_trace::point(viberden_frame_trace::Kind::Present, 0);
        }
        res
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
    ) -> Result<RenderedFrame, E> {
        let reservation = match self.present_slots.reserve(pkt.frame_id) {
            Ok(res) => res,
            Err(e) => {
                self.abort_pre_acquire(rec.stagings, rec.created);
                return Err(e);
            }
        };
        let prep = match self.prepare_present(pkt, &rec.pending) {
            Ok(p) => p,
            Err(e) => {
                let _ = self.present_slots.abort_reservation(reservation);
                self.abort_pre_acquire(rec.stagings, rec.created);
                return Err(e);
            }
        };
        let SubmittedPresent(img_idx, render_done) =
            match self.acquire_and_submit_with(pkt, &prep, &mut rec.pending, submit_queue) {
                Ok(v) => v,
                Err(e) => {
                    let _ = self.present_slots.abort_reservation(reservation);
                    self.abort_post_acquire(prep.3, rec.stagings, rec.created);
                    return Err(e);
                }
            };
        rec.pending.commit_into(&mut self.images);
        if let Some(inter) = self.present_intermediate.as_mut() {
            inter.layout = Lay::TRANSFER_SRC_OPTIMAL;
        }
        if prep.2.needs_crop_aux
            && let Some(aux) = self.present_crop_aux.as_mut()
        {
            aux.layout = Lay::TRANSFER_SRC_OPTIMAL;
        }
        let fence_seq = self.recorder.finish_and_advance_fence()?;
        let slot_token = self.present_slots.bind_submit(reservation, fence_seq)?;
        self.present_lifecycle
            .begin_frame(pkt.frame_id)
            .and_then(|()| self.present_lifecycle.end_frame(pkt.frame_id))
            .and_then(|()| self.present_lifecycle.before_present(pkt.frame_id))
            .and_then(|()| {
                self.present_lifecycle
                    .after_present(pkt.frame_id, fence_seq)
            })
            .map_err(|_| E::PresentSlotViolation("present_lifecycle_submit_failed"))?;
        let (_, _, plan, readback, _) = prep;
        let pres_res = self.queue_present_image(img_idx, render_done, fence_seq);
        let sub = SubmittedFrame {
            pkt,
            plan,
            fence_seq,
            slot_token,
            pres_res,
            readback,
            stagings: rec.stagings,
        };
        self.complete_submitted_present_with_wait(sub, wait_tl)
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
    ) -> Result<RenderedFrame, E> {
        self.try_reclaim_in_flight_with_wait(&mut wait_tl)?;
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
    ) -> Result<RenderedFrame, E> {
        self.render_frame_packets_with_hooks(
            packets,
            |dev, queue, subs| {
                // SAFETY: `queue`, command buffer, and semaphores in `subs` belong to live `dev`.
                unsafe { dev.queue_submit(queue, subs, vk::Fence::null()) }
            },
            wait_tl,
        )
    }

    /// Executes a single presented frame's [`RenderPacket`] sequence headlessly.
    pub fn render_frame_packets(&mut self, packets: &[RenderPacket]) -> Result<RenderedFrame, E> {
        self.render_frame_packets_with_waits(packets, wait_timeline_semaphore_raw)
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
            surface_kind: ctx.headless_surface_kind(),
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
            device_name_filter: None,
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
        assert_eq!(
            (f2.width, f2.height, f2.rgba_bytes.len()),
            (96, 64, 96 * 64 * 4)
        );
        assert_eq!(px(&f2.rgba_bytes, 96, 24, 32), &[255, 0, 0, 255]);
        assert_eq!(px(&f2.rgba_bytes, 96, 72, 32), &[0, 0, 255, 255]);
        assert_eq!(px(&f2.rgba_bytes, 96, 0, 0), &[0, 0, 0, 255]);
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
            (64, 64, 64 * 64 * 4)
        );
        assert_eq!(px(&f3.rgba_bytes, 64, 32, 32), &[255, 0, 0, 255]);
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
            vb_alias_scan_stats: viberden_gpu_core::VbAliasScanStats::default(),
            materialized_packets: 1,
            materialized_bytes: 128,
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
        let old_sc_handle = r.swapchain.as_ref().unwrap().swapchain;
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
        // Without an in-flight acquire fence, keep `sc` in `self.swapchain` (hook Suspended) so
        // the next `ensure_swapchain` passes it as `oldSwapchain` and enforces `MAX_RETIRED_SWAPCHAINS`.
        assert!(r.swapchain.is_some());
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
        assert_ne!(r.swapchain.as_ref().unwrap().swapchain, old_sc_handle);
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

        use crate::cmd_ops::wait_timeline_semaphore_raw;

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

        // 1. Inject TIMEOUT after real vkQueueSubmit -> retain readback + staging with zero global drain.
        let err1 = r
            .render_frame_packets_with_waits(&frame1, |_, _, _| Err(vk::Result::TIMEOUT))
            .unwrap_err();
        assert_eq!(
            err1,
            VkBackendError::VulkanApi {
                op: "vkWaitSemaphores",
                code: vk::Result::TIMEOUT.as_raw(),
            }
        );
        assert!(r.retained_buffers.len() >= 2);
        assert_eq!(r.pending_in_flight, Some(GpuFenceSeq::new(1)));
        assert_eq!(r.recorder().submits(), 1);
        assert_eq!(r.global_drain_count(), 0);

        // 2. Next frame while timeline wait still returns StillInFlight refuses to reset cb or free buffers.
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
            .render_frame_packets_with_waits(&frame2, |_, _, _| {
                Err(vk::Result::ERROR_OUT_OF_HOST_MEMORY)
            })
            .unwrap_err();
        assert_eq!(
            err2,
            VkBackendError::VulkanApi {
                op: "vkWaitSemaphores",
                code: vk::Result::ERROR_OUT_OF_HOST_MEMORY.as_raw(),
            }
        );
        assert!(r.retained_buffers.len() >= 2);
        assert_eq!(r.pending_in_flight, Some(GpuFenceSeq::new(1)));
        assert_eq!(r.recorder().submits(), 1);
        assert!(!r.recorder().is_recording());
        assert_eq!(r.global_drain_count(), 0);

        // 3. Named timeline semaphore wait succeeds -> reclaims retained buffers with zero global drain.
        r.try_reclaim_in_flight_with_wait(wait_timeline_semaphore_raw)
            .unwrap();
        assert!(r.retained_buffers.is_empty());
        assert_eq!(r.pending_in_flight, None);
        assert_eq!(r.global_drain_count(), 0);

        // 4. Subsequent normal frame renders cleanly and teardown reports 0 validation errors.
        let f2 = r.render_frame_packets(&frame2).unwrap();
        assert_eq!(f2.fence_seq, GpuFenceSeq::new(2));
        assert_eq!(px(&f2.rgba_bytes, 32, 0, 0), &[0, 255, 0, 255]);
        assert_eq!(r.global_drain_count(), 0);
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
            .render_frame_packets_with_waits(&frame1, |dev, _, _| {
                // SAFETY: Real idle drain in test before returning synthetic `ERROR_DEVICE_LOST`.
                unsafe { dev.device_wait_idle() }.unwrap();
                Err(vk::Result::ERROR_DEVICE_LOST)
            })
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

    fn mk_submitted_present_err<'a>(
        r: &mut VkHeadlessRenderer,
        pkt: &'a PresentPacket,
        plan: crate::cmd_ops::ValidatedPresentPlan,
        seq: u64,
    ) -> super::SubmittedFrame<'a> {
        use std::ops::BitOr;

        use ash::vk::{self, BufferUsageFlags as BufUse, MemoryPropertyFlags as Mpf};

        use crate::context_probe::vk_err;
        use crate::resources::VkBufferEntry;

        let host = Mpf::HOST_VISIBLE.bitor(Mpf::HOST_COHERENT);
        let res = r.present_slots.reserve(pkt.frame_id).unwrap();
        let fence = GpuFenceSeq::new(seq);
        let slot_token = r.present_slots.bind_submit(res, fence).unwrap();
        let ctx = r.context().unwrap();
        super::SubmittedFrame {
            pkt,
            plan,
            fence_seq: fence,
            slot_token,
            pres_res: Err(vk_err(
                "vkQueuePresentKHR",
                vk::Result::ERROR_OUT_OF_DATE_KHR,
            )),
            readback: VkBufferEntry::create(ctx, 4096, BufUse::TRANSFER_DST, host, false).unwrap(),
            stagings: vec![
                VkBufferEntry::create(ctx, 64, BufUse::TRANSFER_SRC, host, false).unwrap(),
            ],
        }
    }

    fn recreate_sc_32x32(r: &mut VkHeadlessRenderer) {
        crate::swapchain::ensure_swapchain(
            r.context.as_ref().unwrap(),
            &mut r.swapchain,
            &mut r.retired_swapchains,
            &mut r.swapchain_hook,
            r.last_completed_fence,
            32,
            32,
            PixelFormat::Rgba8Unorm,
        )
        .unwrap();
    }

    #[test]
    fn complete_submitted_present_handles_present_error_under_in_flight_device_lost_and_completed()
    {
        use ash::vk;

        use crate::cmd_ops::{validate_present_bounds, wait_timeline_semaphore_raw};
        use crate::context_probe::vk_err;
        use crate::{GlobalDrainReason, SwapchainHookPhase};

        let (mut r, img, _, _) = seed_32x32_renderer();
        let pkt2 = mk_present_pkt(2, img, r32(0, 0, 32, 32), 32, 32);
        let pkt3 = mk_present_pkt(3, img, r32(0, 0, 32, 32), 32, 32);
        let pkt4 = mk_present_pkt(4, img, r32(0, 0, 32, 32), 32, 32);
        let plan = validate_present_bounds(&pkt2, 32, 32, vk::Format::R8G8B8A8_UNORM).unwrap();
        let ood = || vk_err("vkQueuePresentKHR", vk::Result::ERROR_OUT_OF_DATE_KHR);
        let lost_tl = |dev: &ash::Device, _sem: vk::Semaphore, _val: GpuFenceSeq| {
            // SAFETY: Real idle drain in test before returning synthetic `ERROR_DEVICE_LOST`.
            unsafe { dev.device_wait_idle() }.unwrap();
            Err(vk::Result::ERROR_DEVICE_LOST)
        };
        let lost_err = VkBackendError::VulkanApi {
            op: "vkWaitSemaphores",
            code: vk::Result::ERROR_DEVICE_LOST.as_raw(),
        };
        let wait_seeded_tl = |dev: &ash::Device, sem: vk::Semaphore, _: GpuFenceSeq| {
            wait_timeline_semaphore_raw(dev, sem, GpuFenceSeq::new(1))
        };

        // 1. pres_res = Err + StillInFlight -> retains swapchain, buffers & slot with 0 global drain.
        let sub1 = mk_submitted_present_err(&mut r, &pkt2, plan, 2);
        assert_eq!(
            r.complete_submitted_present_with_wait(sub1, |_, _, _| Err(vk::Result::TIMEOUT))
                .unwrap_err(),
            VkBackendError::VulkanApi {
                op: "vkWaitSemaphores",
                code: vk::Result::TIMEOUT.as_raw(),
            }
        );
        assert_eq!(
            (
                r.retired_swapchain_count(),
                r.retained_buffers.len(),
                r.swapchain_hook().phase(),
                r.free_present_slots(),
                r.present_slots().retained_slots(),
                r.global_drain_count(),
            ),
            (1, 2, SwapchainHookPhase::Suspended, 0, 1, 0)
        );
        assert_eq!(
            r.recover_retained_present_slots(),
            Err(VkBackendError::PresentSlotViolation(
                "in_flight_work_still_pending"
            ))
        );
        assert_eq!(
            r.try_reclaim_in_flight_with_wait(lost_tl),
            Err(lost_err.clone())
        );
        assert!(r.retired_swapchains.is_empty() && r.retained_buffers.is_empty());
        assert_eq!(r.free_present_slots(), 1);

        // 2. pres_res = Err + DeviceLost -> destroys swapchain & buffers and recovers slot cleanly.
        recreate_sc_32x32(&mut r);
        let sub2 = mk_submitted_present_err(&mut r, &pkt3, plan, 3);
        assert_eq!(
            r.complete_submitted_present_with_wait(sub2, lost_tl)
                .unwrap_err(),
            lost_err
        );
        assert!(r.swapchain.is_none() && r.retired_swapchains.is_empty());
        assert_eq!(r.free_present_slots(), 1);

        // 3. pres_res = Err + Completed -> retains swapchain & slot without vkQueueWaitIdle until explicit global_drain.
        recreate_sc_32x32(&mut r);
        let sub3 = mk_submitted_present_err(&mut r, &pkt4, plan, 4);
        assert_eq!(
            r.complete_submitted_present_with_wait(sub3, wait_seeded_tl)
                .unwrap_err(),
            ood()
        );
        assert!(r.swapchain.is_none());
        assert_eq!(
            (
                r.retired_swapchain_count(),
                r.free_present_slots(),
                r.present_slots().retained_slots(),
                r.global_drain_count()
            ),
            (1, 0, 1, 0)
        );
        assert_eq!(r.global_drain(GlobalDrainReason::Reset), Ok(()));
        assert_eq!(
            (
                r.retired_swapchain_count(),
                r.free_present_slots(),
                r.global_drain_count(),
                r.last_global_drain_reason()
            ),
            (0, 1, 1, Some(GlobalDrainReason::Reset))
        );
        assert_eq!(r.finish().unwrap().error_count, 0);
    }

    #[test]
    fn destroy_resources_and_finish_with_wait_honor_in_flight_and_device_lost() {
        use ash::vk;

        use crate::GlobalDrainReason;
        use crate::cmd_ops::WaitOutcome;

        // 1. destroy_resources_with_wait with OUT_OF_HOST_MEMORY keeps all resources intact;
        //    subsequent real finish() tears down cleanly with 0 leaks.
        let (mut r_keep, _, _, _) = seed_32x32_renderer();
        let out = r_keep.destroy_resources_with_wait(GlobalDrainReason::Shutdown, |_| {
            Err(vk::Result::ERROR_OUT_OF_HOST_MEMORY)
        });
        assert_eq!(
            out,
            WaitOutcome::StillInFlight(VkBackendError::VulkanApi {
                op: "vkDeviceWaitIdle",
                code: vk::Result::ERROR_OUT_OF_HOST_MEMORY.as_raw(),
            })
        );
        assert_eq!(
            (
                r_keep.global_drain_count(),
                r_keep.last_global_drain_reason()
            ),
            (1, Some(GlobalDrainReason::Shutdown))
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
        use crate::cmd_ops::{validate_present_bounds, wait_timeline_semaphore_raw};
        use crate::context_probe::vk_err;
        use crate::resources::VkBufferEntry;
        use crate::{GlobalDrainReason, SwapchainHookPhase};

        let (mut r, img, _, _) = seed_32x32_renderer();
        let full32 = r32(0, 0, 32, 32);
        let pkt = mk_present_pkt(2, img, full32, 32, 32);
        let plan = validate_present_bounds(&pkt, 32, 32, vk::Format::R8G8B8A8_UNORM).unwrap();
        let host = Mpf::HOST_VISIBLE.bitor(Mpf::HOST_COHERENT);
        let ood = vk_err("vkQueuePresentKHR", vk::Result::ERROR_OUT_OF_DATE_KHR);
        r.recorder.begin().unwrap();
        let f2 = r.recorder.finish_and_advance_fence().unwrap();
        let res2 = r.present_slots.reserve(pkt.frame_id).unwrap();
        let tok2 = r.present_slots.bind_submit(res2, f2).unwrap();
        let sub = SubmittedFrame {
            pkt: &pkt,
            plan,
            fence_seq: f2,
            slot_token: tok2,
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
        let wait_seeded_tl = |dev: &ash::Device, sem: vk::Semaphore, _: GpuFenceSeq| {
            wait_timeline_semaphore_raw(dev, sem, GpuFenceSeq::new(1))
        };

        // 1. pres_res = Err + wait_tl = Ok -> retains swapchain (RequireGlobalDrain) & slot with 0 global drain.
        assert_eq!(
            r.complete_submitted_present_with_wait(sub, wait_seeded_tl)
                .unwrap_err(),
            ood
        );
        assert_eq!(
            (
                r.retired_swapchain_count(),
                r.pending_in_flight,
                r.free_present_slots(),
                r.global_drain_count(),
            ),
            (1, None, 0, 0)
        );
        assert!(r.swapchain.is_none());
        assert_eq!(r.swapchain_hook().phase(), SwapchainHookPhase::Suspended);

        // 2. Next frame rejects BEFORE recreating swapchain (never runs silent vkQueueWaitIdle).
        let next_frame = [mk_present(3, img, full32, 32, 32)];
        assert_eq!(
            r.render_frame_packets(&next_frame).unwrap_err(),
            VkBackendError::SwapchainStateViolation("retired_swapchain_requires_global_drain")
        );
        assert_eq!(
            (
                r.retired_swapchain_count(),
                r.free_present_slots(),
                r.global_drain_count()
            ),
            (1, 0, 0)
        );
        assert!(r.swapchain.is_none());
        assert_eq!(r.swapchain_hook().create_count(), 1);

        // 3. Explicit §5.3 global_drain(Reset) records reason/count, frees retired swapchain & slot,
        //    and allows subsequent swapchain recreation & frame rendering with zero VVL errors.
        assert_eq!(r.global_drain(GlobalDrainReason::Reset), Ok(()));
        assert_eq!(
            (
                r.retired_swapchain_count(),
                r.free_present_slots(),
                r.global_drain_count(),
                r.last_global_drain_reason(),
            ),
            (0, 1, 1, Some(GlobalDrainReason::Reset))
        );
        let rendered = r.render_frame_packets(&next_frame).unwrap();
        assert!(r.retired_swapchains.is_empty());
        assert!(r.swapchain.is_some());
        assert_eq!(r.swapchain_hook().create_count(), 2);
        assert_eq!(r.free_present_slots(), 1);
        assert_eq!(rendered.fence_seq, GpuFenceSeq::new(3));
        assert_eq!(r.global_drain_count(), 1);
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

    fn i2_crop_texel(cx: usize, cy: usize) -> [u8; 4] {
        // 5x5 crop inside 8x8 target: 4 asymmetric-R/B quadrants completely distinct from outer border.
        match (cx < 2, cy < 2) {
            (true, true) => [240, 20, 40, 255],
            (false, true) => [20, 220, 60, 255],
            (true, false) => [40, 60, 240, 255],
            (false, false) => [200, 180, 20, 255],
        }
    }

    fn i2_linear_axis(coord: u32, dst_len: u32) -> (usize, usize, u64, u64) {
        let dst = u64::from(dst_len);
        let den = dst.saturating_mul(2);
        let raw = u64::from(coord)
            .saturating_mul(2)
            .saturating_add(1)
            .saturating_mul(5);
        if raw <= dst {
            return (0, 0, 0, den);
        }
        let shifted = raw.saturating_sub(dst);
        if shifted >= den.saturating_mul(4) {
            return (4, 4, 0, den);
        }
        let i0 = usize::try_from(shifted.checked_div(den).unwrap()).unwrap();
        let frac = shifted.checked_rem(den).unwrap();
        (i0, i0.saturating_add(1).min(4), frac, den)
    }

    fn i2_ref_scaled_pixel(dx: u32, dy: u32, dst_w: u32, dst_h: u32, linear: bool) -> [u8; 4] {
        if !linear {
            let horiz_num = u64::from(dx)
                .saturating_mul(2)
                .saturating_add(1)
                .saturating_mul(5);
            let vert_num = u64::from(dy)
                .saturating_mul(2)
                .saturating_add(1)
                .saturating_mul(5);
            let sx = usize::try_from(
                horiz_num
                    .checked_div(u64::from(dst_w).saturating_mul(2))
                    .unwrap()
                    .min(4),
            )
            .unwrap();
            let sy = usize::try_from(
                vert_num
                    .checked_div(u64::from(dst_h).saturating_mul(2))
                    .unwrap()
                    .min(4),
            )
            .unwrap();
            return i2_crop_texel(sx, sy);
        }
        let (x0, x1, frac_x, scale_x) = i2_linear_axis(dx, dst_w);
        let (y0, y1, frac_y, scale_y) = i2_linear_axis(dy, dst_h);
        let (c00, c10, c01, c11) = (
            i2_crop_texel(x0, y0),
            i2_crop_texel(x1, y0),
            i2_crop_texel(x0, y1),
            i2_crop_texel(x1, y1),
        );
        let (inv_x, inv_y) = (
            scale_x.saturating_sub(frac_x),
            scale_y.saturating_sub(frac_y),
        );
        let (w00, w10, w01, w11) = (
            inv_x.saturating_mul(inv_y),
            frac_x.saturating_mul(inv_y),
            inv_x.saturating_mul(frac_y),
            frac_x.saturating_mul(frac_y),
        );
        let denom = scale_x.saturating_mul(scale_y);
        let half = denom.checked_div(2).unwrap();
        let mut out = [0_u8; 4];
        for ch in 0..4 {
            let sum = u64::from(c00[ch])
                .saturating_mul(w00)
                .saturating_add(u64::from(c10[ch]).saturating_mul(w10))
                .saturating_add(u64::from(c01[ch]).saturating_mul(w01))
                .saturating_add(u64::from(c11[ch]).saturating_mul(w11));
            let rounded = sum.saturating_add(half).checked_div(denom).unwrap();
            out[ch] = u8::try_from(rounded).unwrap();
        }
        out
    }

    fn i2_seed_two_targets(r: &mut VkHeadlessRenderer) -> (ImageHandle, ImageHandle) {
        let (img_a, img_b, pipe, vb) = (ih(10), ih(11), ph(10), bh(10));
        let ndc = |px_edge: f32| px_edge / 4.0 - 1.0;
        let q = |x0, y0, x1, y1, rgb: [u8; 4]| {
            let c = [
                f32::from(rgb[0]) / 255.0,
                f32::from(rgb[1]) / 255.0,
                f32::from(rgb[2]) / 255.0,
                1.0,
            ];
            solid_quad_bytes(ndc(x0), ndc(y0), ndc(x1), ndc(y1), c)
        };
        let mut verts = Vec::with_capacity(4 * 144);
        verts.extend_from_slice(&q(2.0, 1.0, 4.0, 3.0, i2_crop_texel(0, 0)));
        verts.extend_from_slice(&q(4.0, 1.0, 7.0, 3.0, i2_crop_texel(2, 0)));
        verts.extend_from_slice(&q(2.0, 3.0, 4.0, 6.0, i2_crop_texel(0, 2)));
        verts.extend_from_slice(&q(4.0, 3.0, 7.0, 6.0, i2_crop_texel(2, 2)));
        let crop5 = r32(2, 1, 5, 5);
        let setup = [
            RP::CreateImage {
                handle: img_a,
                width: 8,
                height: 8,
                format: PixelFormat::Rgba8Unorm,
            },
            RP::CreateImage {
                handle: img_b,
                width: 8,
                height: 8,
                format: PixelFormat::Rgba8Unorm,
            },
            RP::CreatePipeline {
                handle: pipe,
                kind: PipelineKind::SyntheticColoredQuad,
            },
            RP::CreateBuffer {
                handle: vb,
                size_bytes: 576,
                usage: BufferUsage::Vertex,
            },
            RP::UploadBuffer {
                buffer: vb,
                offset_bytes: 0,
                data: verts.into_boxed_slice(),
            },
            // Target A: distinct magenta outer border [255, 0, 200, 255] + 4 asymmetric quads in [2..7, 1..6).
            RP::BeginRenderPass {
                target: img_a,
                width: 8,
                height: 8,
                clear_color: Some([1.0, 0.0, 200.0 / 255.0, 1.0]),
            },
            mk_draw(pipe, vb, 0, 24),
            RP::EndRenderPass,
            // Target B: distinct solid teal [10, 240, 180, 255].
            RP::BeginRenderPass {
                target: img_b,
                width: 8,
                height: 8,
                clear_color: Some([10.0 / 255.0, 240.0 / 255.0, 180.0 / 255.0, 1.0]),
            },
            RP::EndRenderPass,
            mk_present(1, img_a, crop5, 5, 5),
        ];
        let copy_frame = r.render_frame_packets(&setup).unwrap();
        assert_eq!((copy_frame.width, copy_frame.height), (5, 5));
        for y in 0..5_u32 {
            for x in 0..5_u32 {
                let got = px(&copy_frame.rgba_bytes, 5, x, y);
                let exp = i2_crop_texel(usize::try_from(x).unwrap(), usize::try_from(y).unwrap());
                assert_eq!(got, &exp, "1:1 copy mismatch at ({x},{y})");
            }
        }
        (img_a, img_b)
    }

    #[test]
    fn i1_i2_i6_acceptance_two_targets_crop_isolation_filters_reference_and_resize_on_llvmpipe() {
        use viberden_gpu_core::PresentFilterMode as Fm;

        let mut r = VkHeadlessRenderer::new(val_ctx()).unwrap();
        let (img_a, img_b) = i2_seed_two_targets(&mut r);
        let crop5 = r32(2, 1, 5, 5);
        let pres = |fid, target, w, h, filter| {
            let mut pkt = mk_present_pkt(fid, target, crop5, w, h);
            pkt.filter = filter;
            RP::Present(Box::new(pkt))
        };

        // 1. Non-tie scaling 5x5 -> 8x6 with Nearest: exact match against independent CPU reference.
        let near = r
            .render_frame_packets(&[pres(2, img_a, 8, 6, Fm::Nearest)])
            .unwrap();
        assert_eq!((near.width, near.height), (8, 6));
        for y in 0..6_u32 {
            for x in 0..8_u32 {
                let got = px(&near.rgba_bytes, 8, x, y);
                let exp = i2_ref_scaled_pixel(x, y, 8, 6, false);
                assert_eq!(got, &exp, "nearest mismatch at ({x},{y})");
            }
        }

        // 2. Non-tie scaling 5x5 -> 8x6 with Bilinear: isolated crop (zero outer magenta bleed) + <= 1/ch.
        let lin = r
            .render_frame_packets(&[pres(3, img_a, 8, 6, Fm::Bilinear)])
            .unwrap();
        assert_eq!((lin.width, lin.height), (8, 6));
        assert_ne!(lin.pixel_hash, near.pixel_hash);
        // Corners sample near crop edges (u=0.3125, v=0.4167 and u=4.6875, v=4.5833): zero outer bleed.
        assert_eq!(px(&lin.rgba_bytes, 8, 0, 0), &[240, 20, 40, 255]);
        assert_eq!(px(&lin.rgba_bytes, 8, 7, 5), &[200, 180, 20, 255]);
        for y in 0..6_u32 {
            for x in 0..8_u32 {
                let got = px(&lin.rgba_bytes, 8, x, y);
                let exp = i2_ref_scaled_pixel(x, y, 8, 6, true);
                for ch in 0..4 {
                    assert!(
                        got[ch].abs_diff(exp[ch]) <= 1,
                        "bilinear mismatch at ({x},{y}) ch={ch}: got={got:?} exp={exp:?}"
                    );
                }
            }
        }

        // 3. Same-config repeat produces identical hash; inverted target (B instead of A) differs.
        let lin_repeat = r
            .render_frame_packets(&[pres(4, img_a, 8, 6, Fm::Bilinear)])
            .unwrap();
        assert_eq!(lin_repeat.pixel_hash, lin.pixel_hash);
        let inverted = r
            .render_frame_packets(&[pres(5, img_b, 8, 6, Fm::Bilinear)])
            .unwrap();
        assert_ne!(inverted.pixel_hash, lin.pixel_hash);
        assert_eq!(px(&inverted.rgba_bytes, 8, 4, 3), &[10, 240, 180, 255]);

        // 4. Unsupported filters fail closed without breaking subsequent resize & present.
        assert_eq!(
            r.render_frame_packets(&[pres(6, img_a, 8, 6, Fm::Lanczos)])
                .unwrap_err(),
            VkBackendError::UnsupportedPacket("unsupported_present_filter")
        );
        let resized = r
            .render_frame_packets(&[pres(6, img_a, 10, 8, Fm::Bilinear)])
            .unwrap();
        assert_eq!((resized.width, resized.height), (10, 8));
        assert_eq!(resized.rgba_bytes.len(), 10 * 8 * 4);
        assert_eq!(r.finish().unwrap().error_count, 0);
    }

    fn c1_half_tri_bytes(right_half: bool, color: [f32; 4]) -> Vec<u8> {
        let (x0, x1) = if right_half {
            (0.05, 0.95)
        } else {
            (-0.95, -0.05)
        };
        let v = [
            QuadVertex {
                pos_ndc: [x0, -0.95],
                color_rgba: color,
            },
            QuadVertex {
                pos_ndc: [x1, -0.95],
                color_rgba: color,
            },
            QuadVertex {
                pos_ndc: [x0, 0.95],
                color_rgba: color,
            },
        ];
        encode_quad_vertices_le(&v)
    }

    fn init_c1_vk_writer(
        s: viberden_types::AddressSpaceHandle,
        c: viberden_types::ChannelHandle,
        both: &[u8],
        blue_right: &[u8],
    ) -> viberden_gpu_core::VrTraceWriter {
        use viberden_gpu_core::{
            AddressSpaceKind, VrTraceMetadata, VrTraceRecord, VrTraceWriter,
            encode_clear_color_words, encode_draw_quad_words, encode_set_target_words,
        };
        use viberden_types::{
            ByteLen, GUEST_PAGE_SIZE, GpuVAddr, GuestPAddr, Platform, TitleId, WorkSeq,
        };
        let meta = VrTraceMetadata {
            platform: Platform::Switch1,
            title_id: TitleId::new(0x0100_0000_0000_00C1),
            trace_revision: 1,
            producer_build: String::from("test-c1-vk"),
            memory_layout: String::from("4gb"),
            effective_policies: String::from("read_trap=exact"),
            surface_width: 16,
            surface_height: 16,
        };
        let mut w = VrTraceWriter::new(meta, VrTraceLimits::default()).unwrap();
        w.push_record(VrTraceRecord::AddressSpaceCreate {
            space: s,
            kind: AddressSpaceKind::Gmmu,
            address_bits: 40,
        })
        .unwrap();
        for (va, pa) in [(0x10_0000, 0x1000), (0x20_0000, 0x1_0000)] {
            w.push_record(VrTraceRecord::GmmuMap {
                space: s,
                gpu_va: GpuVAddr::new(va),
                paddr: GuestPAddr::new(pa),
                len: ByteLen::new(GUEST_PAGE_SIZE),
            })
            .unwrap();
        }
        w.push_record(VrTraceRecord::ChannelCreate {
            channel: c,
            address_space: s,
        })
        .unwrap();
        w.push_snapshot_memory(GuestPAddr::new(0x1000), both)
            .unwrap();
        w.push_snapshot_memory(GuestPAddr::new(0x2000), blue_right)
            .unwrap();
        w.end_snapshot().unwrap();
        let mut sub1 = Vec::new();
        sub1.extend_from_slice(&encode_set_target_words(GpuVAddr::new(0x20_0000), 16, 16));
        sub1.extend_from_slice(&encode_clear_color_words([0.0, 0.0, 0.0, 1.0]));
        sub1.extend_from_slice(&encode_draw_quad_words(GpuVAddr::new(0x10_0000), 3));
        w.push_record(VrTraceRecord::GpuSubmit {
            channel: c,
            work_seq: WorkSeq::new(1),
            gpfifo_entries: Vec::new(),
            inline_words: sub1,
        })
        .unwrap();
        w
    }

    fn build_c1_vk_case(case: u8) -> viberden_gpu_core::VrTraceDocument {
        use viberden_gpu_core::{
            PresentLayer, SurfaceBacking, SurfaceMemoryLayout, VrTraceRecord,
            encode_clear_color_words, encode_draw_quad_words,
        };
        use viberden_types::{
            AddressSpaceHandle, ByteLen, ChannelHandle, GUEST_PAGE_SIZE, GpuVAddr, GuestPAddr,
            WorkSeq,
        };

        let s = AddressSpaceHandle::from_raw_parts(0, 1).unwrap();
        let c = ChannelHandle::from_raw_parts(0, 1).unwrap();
        let red_left = c1_half_tri_bytes(false, [1.0, 0.0, 0.0, 1.0]);
        let green_right = c1_half_tri_bytes(true, [0.0, 1.0, 0.0, 1.0]);
        let blue_right = c1_half_tri_bytes(true, [0.0, 0.0, 1.0, 1.0]);
        let mut both = red_left;
        both.extend_from_slice(&green_right);
        let mut w = init_c1_vk_writer(s, c, &both, &blue_right);

        let second_vc = match case {
            0 => 3,
            1 => {
                w.push_record(VrTraceRecord::CpuWrite {
                    work_seq: WorkSeq::new(1),
                    paddr: GuestPAddr::new(0x1000),
                    bytes: green_right,
                })
                .unwrap();
                3
            }
            2 => {
                w.push_record(VrTraceRecord::GmmuMap {
                    space: s,
                    gpu_va: GpuVAddr::new(0x10_0000),
                    paddr: GuestPAddr::new(0x2000),
                    len: ByteLen::new(GUEST_PAGE_SIZE),
                })
                .unwrap();
                3
            }
            _ => 6,
        };
        w.push_record(VrTraceRecord::GpuSubmit {
            channel: c,
            work_seq: WorkSeq::new(2),
            gpfifo_entries: Vec::new(),
            inline_words: encode_draw_quad_words(GpuVAddr::new(0x10_0000), second_vc).to_vec(),
        })
        .unwrap();
        let layer = PresentLayer {
            backing: SurfaceBacking::GpuVirtual {
                address_space: s,
                gpu_va: GpuVAddr::new(0x20_0000),
            },
            layout: SurfaceMemoryLayout::Linear { stride_bytes: 64 },
            width: 16,
            height: 16,
            format: PixelFormat::Rgba8Unorm,
            crop: SurfaceRect {
                x: 0,
                y: 0,
                width: 16,
                height: 16,
            },
            transform: PresentTransform::Identity,
        };
        w.push_record(VrTraceRecord::Present {
            frame_id: FrameId::new(1),
            layers: vec![layer],
            fences: Vec::new(),
        })
        .unwrap();
        if case == 0 {
            let mut f2 = Vec::new();
            f2.extend_from_slice(&encode_clear_color_words([0.0, 0.0, 0.0, 1.0]));
            f2.extend_from_slice(&encode_draw_quad_words(GpuVAddr::new(0x10_0000), 3));
            w.push_record(VrTraceRecord::GpuSubmit {
                channel: c,
                work_seq: WorkSeq::new(3),
                gpfifo_entries: Vec::new(),
                inline_words: f2,
            })
            .unwrap();
            w.push_record(VrTraceRecord::Present {
                frame_id: FrameId::new(2),
                layers: vec![layer],
                fences: Vec::new(),
            })
            .unwrap();
        }
        w.push_record(VrTraceRecord::End).unwrap();
        w.finish().unwrap()
    }

    #[test]
    fn c1_vulkan_pixels_verify_upload_reuse_new_cb_rebind_cpu_write_remap_and_larger_read() {
        let px = |rgba: &[u8], x: usize, y: usize| -> [u8; 4] {
            let i = (y * 16 + x) * 4;
            [rgba[i], rgba[i + 1], rgba[i + 2], rgba[i + 3]]
        };

        for case in 0..4_u8 {
            let outcome = TraceReplaySession::new(ReplayLimits::default())
                .unwrap()
                .replay_document(&build_c1_vk_case(case))
                .unwrap();
            let mut r = VkHeadlessRenderer::new(val_ctx()).unwrap();
            let summary = r.render_replay_outcome(&outcome).unwrap();
            let f1 = &summary.frames[0];
            assert_eq!(px(&f1.rgba_bytes, 2, 4), [255, 0, 0, 255], "case={case}");
            match case {
                0 => {
                    assert_eq!(r.recorder().rebinds_after_reset(), 2);
                    assert_eq!(px(&f1.rgba_bytes, 10, 4), [0, 0, 0, 255]);
                    assert_eq!(px(&summary.frames[1].rgba_bytes, 2, 4), [255, 0, 0, 255]);
                }
                1 | 3 => {
                    assert_eq!(px(&f1.rgba_bytes, 10, 4), [0, 255, 0, 255], "case={case}");
                }
                _ => {
                    assert_eq!(px(&f1.rgba_bytes, 10, 4), [0, 0, 255, 255]);
                }
            }
            let report = r.finish().unwrap();
            assert_eq!(report.error_count, 0, "case={case}: {:?}", report.messages);
            assert_eq!(
                report.warning_count, 0,
                "case={case}: {:?}",
                report.messages
            );
        }
    }

    #[test]
    fn c7_renderer_enforces_exact_slot_backpressure_abort_and_retention() {
        use ash::vk;

        use crate::cmd_ops::wait_timeline_semaphore_raw;

        let mut r = VkHeadlessRenderer::new(val_ctx()).unwrap();
        assert_eq!(r.present_slots().capacity(), 1);
        assert_eq!(r.free_present_slots(), 1);
        assert_eq!(r.present_lifecycle().completed_frames(), 0);

        let img = ih(1);
        let full16 = r32(0, 0, 16, 16);
        let frame1 = [
            RP::CreateImage {
                handle: img,
                width: 16,
                height: 16,
                format: PixelFormat::Rgba8Unorm,
            },
            RP::BeginRenderPass {
                target: img,
                width: 16,
                height: 16,
                clear_color: Some([0.0, 0.5, 1.0, 1.0]),
            },
            RP::EndRenderPass,
            mk_present(1, img, full16, 16, 16),
        ];

        // 1. Pre-submit failure releases reservation immediately and preserves FrameId(1) retry.
        assert!(
            r.render_frame_packets_with_hooks(
                &frame1,
                |_, _, _| Err(vk::Result::ERROR_OUT_OF_HOST_MEMORY),
                wait_timeline_semaphore_raw,
            )
            .is_err()
        );
        assert_eq!(r.free_present_slots(), 1);
        assert_eq!(r.present_lifecycle().completed_frames(), 0);

        // 2. Retry succeeds with fence-proved release and closes guest present lifecycle.
        let f1 = r.render_frame_packets(&frame1).unwrap();
        assert_eq!(f1.fence_seq, GpuFenceSeq::new(1));
        assert_eq!(r.free_present_slots(), 1);
        assert_eq!(r.present_slots().completed_releases(), 1);
        assert_eq!(r.present_lifecycle().completed_frames(), 1);

        // 3. Reusing FrameId(1) after submit fails closed before touching Vulkan.
        let dup_f1 = [mk_present(1, img, full16, 16, 16)];
        assert_eq!(
            r.render_frame_packets(&dup_f1).unwrap_err(),
            VkBackendError::PresentSlotViolation("non_monotonic_present_frame_id")
        );
        assert_eq!(r.free_present_slots(), 1);

        // 4. Post-submit timeout retains the slot until fence completion proves the read finished.
        let frame2 = [mk_present(2, img, full16, 16, 16)];
        assert!(
            r.render_frame_packets_with_waits(&frame2, |_, _, _| Err(vk::Result::TIMEOUT))
                .is_err()
        );
        assert_eq!(
            (
                r.free_present_slots(),
                r.present_slots().retained_slots(),
                r.global_drain_count(),
            ),
            (0, 1, 0)
        );
        assert_eq!(
            r.recover_retained_present_slots(),
            Err(VkBackendError::PresentSlotViolation(
                "in_flight_work_still_pending"
            ))
        );
        r.try_reclaim_in_flight_with_wait(wait_timeline_semaphore_raw)
            .unwrap();
        assert_eq!(
            (
                r.free_present_slots(),
                r.present_slots().retained_slots(),
                r.global_drain_count(),
            ),
            (1, 0, 0)
        );
        assert_eq!(r.present_slots().completed_releases(), 2);
        assert_eq!(r.finish().unwrap().error_count, 0);
    }

    #[test]
    fn c6_consecutive_resizes_under_swapchain_maintenance1_use_zero_global_drains() {
        use std::time::Duration;

        use crate::cmd_ops::wait_timeline_semaphore_raw;

        let ctx = val_ctx();
        let maint1 = ctx.swapchain_maintenance1_enabled();
        let is_sw = ctx.policy().is_software_renderer;
        if is_sw {
            assert!(maint1);
        }
        let mut r = VkHeadlessRenderer::new(ctx).unwrap();
        let img = ih(1);
        let full16 = r32(0, 0, 16, 16);

        let f1 = r
            .render_frame_packets(&[
                RP::CreateImage {
                    handle: img,
                    width: 16,
                    height: 16,
                    format: PixelFormat::Rgba8Unorm,
                },
                RP::BeginRenderPass {
                    target: img,
                    width: 16,
                    height: 16,
                    clear_color: Some([0.2, 0.4, 0.8, 1.0]),
                },
                RP::EndRenderPass,
                mk_present(1, img, full16, 16, 16),
            ])
            .unwrap();
        assert_eq!((f1.width, f1.height, r.global_drain_count()), (16, 16, 0));

        // 8 consecutive resizes (> MAX_RETIRED_SWAPCHAINS) succeed with 0 drains; on GPUs with
        // maintenance1, production `ensure_swapchain` waits bounded present fences if cap is hit;
        // without maintenance1, steady frames per size reap via SuccessorReacquire.
        let mut fid = 2_u64;
        for step in 2_u32..=9 {
            let dim = 16_u32.saturating_add(step.saturating_mul(4));
            let rendered = r
                .render_frame_packets(&[mk_present(fid, img, full16, dim, dim)])
                .unwrap();
            assert_eq!((rendered.width, rendered.height), (dim, dim));
            assert_eq!(r.global_drain_count(), 0);
            assert_eq!(r.last_global_drain_reason(), None);
            fid = fid.saturating_add(1);
            if !maint1 {
                for _ in 0..8 {
                    if r.retired_swapchain_count() == 0 {
                        break;
                    }
                    let reacquired = r
                        .render_frame_packets(&[mk_present(fid, img, full16, dim, dim)])
                        .unwrap();
                    assert_eq!((reacquired.width, reacquired.height), (dim, dim));
                    assert_eq!(r.global_drain_count(), 0);
                    fid = fid.saturating_add(1);
                }
            }
        }
        let steady = r
            .render_frame_packets(&[mk_present(fid, img, full16, 52, 52)])
            .unwrap();
        assert_eq!((steady.width, steady.height), (52, 52));
        if maint1 && !is_sw {
            for _ in 0..40 {
                if r.retired_swapchain_count() == 0 {
                    break;
                }
                std::thread::sleep(Duration::from_millis(5));
                r.try_reclaim_in_flight_with_wait(wait_timeline_semaphore_raw)
                    .unwrap();
            }
        }
        assert_eq!(r.global_drain_count(), 0);
        assert_eq!(r.retired_swapchain_count(), 0);
        assert_eq!(r.finish().unwrap().error_count, 0);
    }

    #[test]
    fn c6_fallback_without_maintenance1_reaps_on_successor_reacquire_and_enforces_cap() {
        use crate::swapchain::MAX_RETIRED_SWAPCHAINS;

        let ctx = VkHeadlessContext::new_with_maintenance1(
            &VkHeadlessConfig {
                require_validation: true,
                extra_instance_extensions: Vec::new(),
                extra_device_extensions: Vec::new(),
                device_name_filter: None,
            },
            false,
        )
        .unwrap();
        assert!(!ctx.swapchain_maintenance1_enabled());
        let mut r = VkHeadlessRenderer::new(ctx).unwrap();
        let img = ih(1);
        let full16 = r32(0, 0, 16, 16);

        r.render_frame_packets(&[
            RP::CreateImage {
                handle: img,
                width: 16,
                height: 16,
                format: PixelFormat::Rgba8Unorm,
            },
            RP::BeginRenderPass {
                target: img,
                width: 16,
                height: 16,
                clear_color: Some([0.9, 0.2, 0.1, 1.0]),
            },
            RP::EndRenderPass,
            mk_present(1, img, full16, 16, 16),
        ])
        .unwrap();
        assert_eq!(
            (r.retired_swapchain_count(), r.global_drain_count()),
            (0, 0)
        );

        // Four consecutive resizes fill the retired swapchain chain without global drain.
        let mut fid = 2_u64;
        for step in 1..=MAX_RETIRED_SWAPCHAINS {
            let dim = 16_u32.saturating_add(u32::try_from(step).unwrap().saturating_mul(8));
            r.render_frame_packets(&[mk_present(fid, img, full16, dim, dim)])
                .unwrap();
            assert_eq!(r.retired_swapchain_count(), step);
            assert_eq!(r.global_drain_count(), 0);
            fid = fid.saturating_add(1);
        }

        // Fifth resize without re-acquiring successor's first presented image fails closed at the cap.
        assert_eq!(
            r.render_frame_packets(&[mk_present(fid, img, full16, 80, 80)])
                .unwrap_err(),
            VkBackendError::SwapchainStateViolation("retired_swapchain_limit_exceeded")
        );
        assert_eq!(r.retired_swapchain_count(), MAX_RETIRED_SWAPCHAINS);
        assert_eq!(r.global_drain_count(), 0);
        assert_eq!(r.free_present_slots(), 1);

        // Steady rendering at the successor's size re-acquires its first presented image and reaps all 4!
        let steady_dim = 16_u32.saturating_add(
            u32::try_from(MAX_RETIRED_SWAPCHAINS)
                .unwrap()
                .saturating_mul(8),
        );
        for _ in 0..8 {
            r.render_frame_packets(&[mk_present(fid, img, full16, steady_dim, steady_dim)])
                .unwrap();
            fid = fid.saturating_add(1);
            if r.retired_swapchain_count() == 0 {
                break;
            }
        }
        assert_eq!(r.retired_swapchain_count(), 0);
        assert_eq!(r.global_drain_count(), 0);

        // Next resize succeeds again once the retired chain was reaped.
        let resized = r
            .render_frame_packets(&[mk_present(fid, img, full16, 80, 80)])
            .unwrap();
        assert_eq!((resized.width, resized.height), (80, 80));
        assert_eq!(r.global_drain_count(), 0);
        assert_eq!(r.finish().unwrap().error_count, 0);
    }

    #[test]
    fn c6_global_drain_tracks_reasons_errors_and_teardown_with_pending_work() {
        use ash::vk;

        use crate::GlobalDrainReason;

        let (mut r, img, _, _) = seed_32x32_renderer();
        let full32 = r32(0, 0, 32, 32);

        // StillInFlight on global_drain keeps pending state intact while recording count/reason.
        let frame2 = [mk_present(2, img, full32, 32, 32)];
        assert!(
            r.render_frame_packets_with_waits(&frame2, |_, _, _| Err(vk::Result::TIMEOUT))
                .is_err()
        );
        assert_eq!(r.pending_in_flight, Some(GpuFenceSeq::new(2)));
        assert_eq!(r.global_drain_count(), 0);
        assert_eq!(
            r.global_drain_with_wait(GlobalDrainReason::TraceSnapshot, |_| {
                Err(vk::Result::ERROR_OUT_OF_HOST_MEMORY)
            }),
            Err(VkBackendError::VulkanApi {
                op: "vkDeviceWaitIdle",
                code: vk::Result::ERROR_OUT_OF_HOST_MEMORY.as_raw(),
            })
        );
        assert_eq!(
            (r.global_drain_count(), r.last_global_drain_reason()),
            (1, Some(GlobalDrainReason::TraceSnapshot))
        );
        assert_eq!(r.pending_in_flight, Some(GpuFenceSeq::new(2)));

        // DeviceLost on global_drain cleans up pending state and propagates ERROR_DEVICE_LOST.
        assert_eq!(
            r.global_drain_with_wait(GlobalDrainReason::DeviceLostRecovery, |dev| {
                // SAFETY: Real idle drain before returning synthetic `ERROR_DEVICE_LOST` in test.
                unsafe { dev.device_wait_idle() }.unwrap();
                Err(vk::Result::ERROR_DEVICE_LOST)
            }),
            Err(VkBackendError::VulkanApi {
                op: "vkDeviceWaitIdle",
                code: vk::Result::ERROR_DEVICE_LOST.as_raw(),
            })
        );
        assert_eq!(
            (
                r.global_drain_count(),
                r.last_global_drain_reason(),
                r.pending_in_flight,
                r.free_present_slots(),
            ),
            (2, Some(GlobalDrainReason::DeviceLostRecovery), None, 1)
        );

        // Teardown with pending timeout work drains cleanly with Shutdown and 0 VVL leaks.
        let frame3 = [mk_present(3, img, full32, 32, 32)];
        assert!(
            r.render_frame_packets_with_waits(&frame3, |_, _, _| Err(vk::Result::TIMEOUT))
                .is_err()
        );
        assert_eq!(r.pending_in_flight, Some(GpuFenceSeq::new(3)));
        assert_eq!(r.finish().unwrap().error_count, 0);
    }

    #[test]
    fn c6_reclaim_and_recovery_respect_retired_swapchains_and_fence_progress() {
        use std::time::Duration;

        use ash::vk;

        use crate::GlobalDrainReason;
        use crate::cmd_ops::wait_timeline_semaphore_raw;

        let (mut r, img, _, _) = seed_32x32_renderer();
        let maint1 = r.context().unwrap().swapchain_maintenance1_enabled();
        let is_sw = r.context().unwrap().policy().is_software_renderer;
        let full32 = r32(0, 0, 32, 32);

        // Idle renderer (no pending work, no retired swapchains) allows slot recovery cleanly.
        assert_eq!(r.recover_retained_present_slots(), Ok(0));

        // Resize + post-submit timeout keeps swapchain 1 retired (fence 1) until reclaim advances fence to 2.
        let resize_f2 = [mk_present(2, img, full32, 40, 40)];
        assert!(
            r.render_frame_packets_with_waits(&resize_f2, |_, _, _| Err(vk::Result::TIMEOUT))
                .is_err()
        );
        assert_eq!(
            (
                r.last_completed_fence,
                r.pending_in_flight,
                r.retired_swapchain_count()
            ),
            (GpuFenceSeq::new(1), Some(GpuFenceSeq::new(2)), 1)
        );
        r.try_reclaim_in_flight_with_wait(wait_timeline_semaphore_raw)
            .unwrap();
        assert_eq!(
            (r.last_completed_fence, r.pending_in_flight),
            (GpuFenceSeq::new(2), None)
        );
        if maint1 {
            if !is_sw {
                for _ in 0..40 {
                    if r.retired_swapchain_count() == 0 {
                        break;
                    }
                    std::thread::sleep(Duration::from_millis(5));
                    r.try_reclaim_in_flight_with_wait(wait_timeline_semaphore_raw)
                        .unwrap();
                }
            }
            assert_eq!(r.retired_swapchain_count(), 0);
        } else {
            assert_eq!(r.retired_swapchain_count(), 1);
        }
        assert_eq!(r.finish().unwrap().error_count, 0);

        // Without maintenance1, resize leaves pending_in_flight=None and retired=1:
        // recover_retained_present_slots must fail closed until global_drain clears retired swapchains.
        let ctx_fb = VkHeadlessContext::new_with_maintenance1(
            &VkHeadlessConfig {
                require_validation: true,
                extra_instance_extensions: Vec::new(),
                extra_device_extensions: Vec::new(),
                device_name_filter: None,
            },
            false,
        )
        .unwrap();
        let mut r_fb = VkHeadlessRenderer::new(ctx_fb).unwrap();
        let img_fb = ih(1);
        let full16 = r32(0, 0, 16, 16);
        r_fb.render_frame_packets(&[
            RP::CreateImage {
                handle: img_fb,
                width: 16,
                height: 16,
                format: PixelFormat::Rgba8Unorm,
            },
            RP::BeginRenderPass {
                target: img_fb,
                width: 16,
                height: 16,
                clear_color: Some([0.3, 0.6, 0.9, 1.0]),
            },
            RP::EndRenderPass,
            mk_present(1, img_fb, full16, 16, 16),
        ])
        .unwrap();
        r_fb.render_frame_packets(&[mk_present(2, img_fb, full16, 24, 24)])
            .unwrap();
        assert_eq!(
            (r_fb.pending_in_flight, r_fb.retired_swapchain_count()),
            (None, 1)
        );
        assert_eq!(
            r_fb.recover_retained_present_slots(),
            Err(VkBackendError::PresentSlotViolation(
                "in_flight_work_still_pending"
            ))
        );
        r_fb.global_drain(GlobalDrainReason::Reset).unwrap();
        assert_eq!(
            (r_fb.retired_swapchain_count(), r_fb.global_drain_count()),
            (0, 1)
        );
        assert_eq!(r_fb.recover_retained_present_slots(), Ok(0));
        assert_eq!(r_fb.finish().unwrap().error_count, 0);
    }

    #[test]
    fn c6_submit_failure_recovers_without_maintenance1_and_enforces_retired_cap() {
        use ash::vk;

        use crate::SwapchainHookPhase;
        use crate::cmd_ops::wait_timeline_semaphore_raw;
        use crate::swapchain::MAX_RETIRED_SWAPCHAINS;

        let ctx = VkHeadlessContext::new_with_maintenance1(
            &VkHeadlessConfig {
                require_validation: true,
                extra_instance_extensions: Vec::new(),
                extra_device_extensions: Vec::new(),
                device_name_filter: None,
            },
            false,
        )
        .unwrap();
        let mut r = VkHeadlessRenderer::new(ctx).unwrap();
        let img = ih(1);
        let full16 = r32(0, 0, 16, 16);
        r.render_frame_packets(&[
            RP::CreateImage {
                handle: img,
                width: 16,
                height: 16,
                format: PixelFormat::Rgba8Unorm,
            },
            RP::BeginRenderPass {
                target: img,
                width: 16,
                height: 16,
                clear_color: Some([0.1, 0.7, 0.3, 1.0]),
            },
            RP::EndRenderPass,
            mk_present(1, img, full16, 16, 16),
        ])
        .unwrap();

        // 1. Same-size submit failure under maint1=false keeps `sc` suspended for `oldSwapchain`
        // handoff and recovers via `SuccessorReacquire` with 0 global drains.
        let prev_handle = r.swapchain.as_ref().unwrap().swapchain;
        let err = r
            .render_frame_packets_with_hooks(
                &[mk_present(2, img, full16, 16, 16)],
                |_, _, _| Err(vk::Result::ERROR_OUT_OF_HOST_MEMORY),
                wait_timeline_semaphore_raw,
            )
            .unwrap_err();
        assert_eq!(
            err,
            VkBackendError::VulkanApi {
                op: "vkQueueSubmit",
                code: vk::Result::ERROR_OUT_OF_HOST_MEMORY.as_raw(),
            }
        );
        assert!(r.swapchain.is_some());
        assert_eq!(r.swapchain_hook().phase(), SwapchainHookPhase::Suspended);
        let ok = r
            .render_frame_packets(&[mk_present(2, img, full16, 16, 16)])
            .unwrap();
        assert_eq!(ok.frame_id, FrameId::new(2));
        assert_ne!(r.swapchain.as_ref().unwrap().swapchain, prev_handle);
        assert_eq!(
            (r.retired_swapchain_count(), r.global_drain_count()),
            (1, 0)
        );

        // 2. Fill remaining retired slots via resizes, then verify post-acquire abort still enforces
        // MAX_RETIRED_SWAPCHAINS on the next recovery frame.
        let mut fid = 3_u64;
        for step in 2..=MAX_RETIRED_SWAPCHAINS {
            let dim = 16_u32.saturating_add(u32::try_from(step).unwrap().saturating_mul(8));
            r.render_frame_packets(&[mk_present(fid, img, full16, dim, dim)])
                .unwrap();
            assert_eq!(r.retired_swapchain_count(), step);
            fid = fid.saturating_add(1);
        }
        let dim = 16_u32.saturating_add(
            u32::try_from(MAX_RETIRED_SWAPCHAINS)
                .unwrap()
                .saturating_mul(8),
        );
        let rb = {
            use ash::vk::{BufferUsageFlags as BufUse, MemoryPropertyFlags as Mpf};
            use std::ops::BitOr;
            let ctx = r.context().unwrap();
            let host = Mpf::HOST_VISIBLE.bitor(Mpf::HOST_COHERENT);
            crate::resources::VkBufferEntry::create(ctx, 64, BufUse::TRANSFER_DST, host, false)
                .unwrap()
        };
        r.recorder.begin().unwrap();
        r.abort_post_acquire(rb, Vec::new(), super::FrameCreatedHandles::default());
        assert!(r.swapchain.is_some());
        assert_eq!(r.swapchain_hook().phase(), SwapchainHookPhase::Suspended);
        assert_eq!(
            r.render_frame_packets(&[mk_present(fid, img, full16, dim, dim)])
                .unwrap_err(),
            VkBackendError::SwapchainStateViolation("retired_swapchain_limit_exceeded")
        );
        assert_eq!(r.retired_swapchain_count(), MAX_RETIRED_SWAPCHAINS);
        assert_eq!(r.finish().unwrap().error_count, 0);
    }

    #[test]
    fn c6_abort_post_acquire_with_in_flight_acquire_fence_requires_global_drain() {
        use std::ops::BitOr;

        use ash::vk::{BufferUsageFlags as BufUse, MemoryPropertyFlags as Mpf};

        use super::FrameCreatedHandles;
        use crate::resources::VkBufferEntry;
        use crate::{GlobalDrainReason, SwapchainHookPhase};

        let (mut r, img, _, _) = seed_32x32_renderer();
        r.swapchain.as_mut().unwrap().acquire_fence_in_flight = true;
        let rb = {
            let ctx = r.context().unwrap();
            let host = Mpf::HOST_VISIBLE.bitor(Mpf::HOST_COHERENT);
            VkBufferEntry::create(ctx, 64, BufUse::TRANSFER_DST, host, false).unwrap()
        };
        r.recorder.begin().unwrap();
        r.abort_post_acquire(rb, Vec::new(), FrameCreatedHandles::default());
        assert!(r.swapchain.is_none());
        assert_eq!(r.swapchain_hook().phase(), SwapchainHookPhase::Suspended);
        assert_eq!(r.retired_swapchain_count(), 1);
        assert_eq!(
            r.render_frame_packets(&[mk_present(2, img, r32(0, 0, 32, 32), 32, 32)])
                .unwrap_err(),
            VkBackendError::SwapchainStateViolation("retired_swapchain_requires_global_drain")
        );
        r.global_drain(GlobalDrainReason::Reset).unwrap();
        assert_eq!(r.retired_swapchain_count(), 0);
        let ok = r
            .render_frame_packets(&[mk_present(2, img, r32(0, 0, 32, 32), 32, 32)])
            .unwrap();
        assert_eq!(ok.frame_id, FrameId::new(2));
        assert_eq!(r.finish().unwrap().error_count, 0);
    }

    #[test]
    fn c6_finalize_completed_present_closes_slot_and_lifecycle_on_reap_error() {
        use std::ops::BitOr;

        use ash::vk::{self, BufferUsageFlags as BufUse, MemoryPropertyFlags as Mpf};
        use viberden_gpu_core::PresentPhase;

        use super::{SubmittedFrame, vk_err};
        use crate::cmd_ops::validate_present_bounds;
        use crate::resources::VkBufferEntry;

        let (mut r, img, _, _) = seed_32x32_renderer();
        let prev_presents = r.swapchain_hook().present_count();
        let RP::Present(pkt) = mk_present(2, img, r32(0, 0, 32, 32), 32, 32) else {
            panic!("expected Present packet");
        };
        let pkt = *pkt;
        let plan = validate_present_bounds(&pkt, 32, 32, vk::Format::R8G8B8A8_UNORM).unwrap();
        let fence = GpuFenceSeq::new(2);
        let res = r.present_slots.reserve(pkt.frame_id).unwrap();
        let slot_token = r.present_slots.bind_submit(res, fence).unwrap();
        r.present_lifecycle.begin_frame(pkt.frame_id).unwrap();
        r.present_lifecycle.end_frame(pkt.frame_id).unwrap();
        r.present_lifecycle.before_present(pkt.frame_id).unwrap();
        r.present_lifecycle
            .after_present(pkt.frame_id, fence)
            .unwrap();
        let rb = {
            let ctx = r.context().unwrap();
            let host = Mpf::HOST_VISIBLE.bitor(Mpf::HOST_COHERENT);
            VkBufferEntry::create(
                ctx,
                u64::try_from(plan.readback_bytes).unwrap(),
                BufUse::TRANSFER_DST,
                host,
                false,
            )
            .unwrap()
        };
        let sub = SubmittedFrame {
            pkt: &pkt,
            plan,
            fence_seq: fence,
            slot_token,
            pres_res: Ok(false),
            readback: rb,
            stagings: Vec::new(),
        };
        let reap_err = vk_err("vkWaitForFences", vk::Result::TIMEOUT);
        let out = {
            let ctx = r.context.as_ref().unwrap();
            VkHeadlessRenderer::finalize_completed_present(
                &mut r.present_slots,
                &mut r.present_lifecycle,
                &mut r.swapchain_hook,
                ctx,
                &sub,
                Err(reap_err.clone()),
            )
        };
        sub.readback.destroy(r.context.as_ref().unwrap());
        assert_eq!(out, Err(reap_err));
        assert_eq!(r.present_slots.free_slots(), 1);
        assert_eq!(r.present_slots.retained_slots(), 0);
        assert_eq!(r.present_slots.completed_releases(), 2);
        assert_eq!(r.present_lifecycle.phase(), PresentPhase::Idle);
        assert_eq!(
            r.swapchain_hook().present_count(),
            prev_presents.saturating_add(1)
        );
        assert_eq!(r.finish().unwrap().error_count, 0);
    }
}
