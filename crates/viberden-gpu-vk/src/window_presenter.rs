//! Direct Vulkan 1.3 WSI swapchain presenter targeting an externally owned Win32 `HWND`
//! (`unsafe-island`, `docs/architecture.md` §8.4).
//!
//! Renders any [`viberden_session::DisplayConfig`] filter/AA/aspect chain directly onto acquired
//! `VK_KHR_swapchain` image views via [`crate::PresentPassExecutor`] with persistent upload
//! staging/source images (zero per-frame allocation churn) and optional on-demand screenshot
//! readback. No `ash::vk::*` types appear in `pub` items; every `unsafe` block holds at most one
//! Vulkan operation with an explicit `// SAFETY:` invariant.

use std::collections::VecDeque;
use std::fmt;
use std::marker::PhantomData;
use std::ops::BitOr;

use ash::vk;
use viberden_session::{DisplayConfig, Extent2D, VSyncMode, plan_present_chain};
use viberden_types::GpuFenceSeq;

use crate::VkBackendError as E;
use crate::cmd_ops::{WaitOutcome, classify_wait_result};
use crate::context::{VkHeadlessConfig, VkHeadlessContext};
use crate::context_probe::vk_err;
use crate::present_passes::{
    MAX_PRESENT_FRAME_SLOTS, PresentPassExecutor, ScratchImage, checked_rgba8_byte_len,
    resolve_wait_teardown, transition_image,
};
use crate::resources::{VkBufferEntry, dev_handles};
use crate::swapchain::{
    HeadlessSwapchain, MAX_RETIRED_SWAPCHAINS, RetiredSwapchain, WindowSwapchainParams,
    create_window_swapchain, query_window_surface_params, reap_retired_swapchains,
    retire_old_swapchain, try_wait_reap_oldest_present_fences, vk_format_name,
};

type Res<T> = Result<T, E>;

const ACQUIRE_TIMEOUT_NS: u64 = 2_000_000_000;
const SUBMIT_WAIT_TIMEOUT_NS: u64 = 5_000_000_000;

/// Configuration for creating a [`VkSwapchainPresenter`] bound to an externally owned Win32 `HWND`.
#[derive(Debug, Clone)]
pub struct SwapchainPresentConfig {
    /// Raw Win32 `HWND` owned by the caller (destroyed by the caller strictly after [`VkSwapchainPresenter::destroy`]).
    pub hwnd: isize,
    /// When `true`, enables `VK_LAYER_KHRONOS_validation` + Synchronization Validation and fails closed on any error.
    pub require_validation: bool,
    /// Optional ASCII case-insensitive Vulkan adapter substring filter (e.g. `"RTX"` or `"Radeon"`).
    pub device_name_filter: Option<String>,
    /// Declarative display presentation config (filter, post-AA, aspect ratio, letterbox color, `VSync`).
    pub display: DisplayConfig,
}

/// Cumulative runtime telemetry and negotiated WSI state for [`VkSwapchainPresenter`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SwapchainPresentStats {
    pub frames_presented: u64,
    pub resident_vram_presents: u64,
    pub fallback_cpu_presents: u64,
    pub out_of_date_recreates: u64,
    pub suboptimal_events: u64,
    pub zero_extent_skips: u64,
    pub present_errors: u64,
    pub present_mode_requested: VSyncMode,
    pub present_mode_actual: VSyncMode,
    pub present_mode_fell_back: bool,
    pub swapchain_format: &'static str,
    pub image_count: u32,
    pub last_extent: (u32, u32),
    pub last_error: Option<String>,
}

impl SwapchainPresentStats {
    #[must_use]
    pub(crate) const fn initial(vsync: VSyncMode) -> Self {
        Self {
            frames_presented: 0,
            resident_vram_presents: 0,
            fallback_cpu_presents: 0,
            out_of_date_recreates: 0,
            suboptimal_events: 0,
            zero_extent_skips: 0,
            present_errors: 0,
            present_mode_requested: vsync,
            present_mode_actual: vsync,
            present_mode_fell_back: false,
            swapchain_format: "UNINITIALIZED",
            image_count: 0,
            last_extent: (0, 0),
            last_error: None,
        }
    }
}

/// Canonical RGBA8 screenshot captured on demand from a presented swapchain frame.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PresentedScreenshot {
    pub width: u32,
    pub height: u32,
    pub rgba8: Vec<u8>,
}

struct CachedSourceSurface {
    upload_buf: VkBufferEntry,
    src_img: ScratchImage,
    width: u32,
    height: u32,
}

impl CachedSourceSurface {
    fn destroy(self, ctx: &VkHeadlessContext) {
        if let Ok((_, dev)) = dev_handles(ctx) {
            self.src_img.destroy(dev);
        }
        self.upload_buf.destroy(ctx);
    }
}

struct PendingScreenshotResources {
    readback_buf: VkBufferEntry,
    offscreen_img: Option<ScratchImage>,
    width: u32,
    height: u32,
    byte_len: usize,
    needs_bgra_swizzle: bool,
}

impl PendingScreenshotResources {
    fn destroy(self, ctx: &VkHeadlessContext) {
        if let Some(img) = self.offscreen_img
            && let Ok((_, dev)) = dev_handles(ctx)
        {
            img.destroy(dev);
        }
        self.readback_buf.destroy(ctx);
    }
}

/// Swizzles tightly packed `BGRA8` pixels into canonical `RGBA8` in place.
pub(crate) fn swizzle_bgra8_to_rgba8_in_place(pixels: &mut [u8]) {
    for px in pixels.as_chunks_mut::<4>().0 {
        px.swap(0, 2);
    }
}

fn color_subresource_layers() -> vk::ImageSubresourceLayers {
    vk::ImageSubresourceLayers {
        aspect_mask: vk::ImageAspectFlags::COLOR,
        mip_level: 0,
        base_array_layer: 0,
        layer_count: 1,
    }
}

fn record_buffer_to_image_upload(
    dev: &ash::Device,
    cmd: vk::CommandBuffer,
    src: &CachedSourceSurface,
) {
    transition_image(
        dev,
        cmd,
        src.src_img.image,
        vk::ImageLayout::UNDEFINED,
        vk::ImageLayout::TRANSFER_DST_OPTIMAL,
        vk::PipelineStageFlags::TOP_OF_PIPE,
        vk::AccessFlags::empty(),
        vk::PipelineStageFlags::TRANSFER,
        vk::AccessFlags::TRANSFER_WRITE,
    );
    let region = vk::BufferImageCopy::default()
        .image_subresource(color_subresource_layers())
        .image_extent(vk::Extent3D {
            width: src.width,
            height: src.height,
            depth: 1,
        });
    // SAFETY: `upload_buf` contains `src.byte_len` RGBA8 bytes and `src_img` is in `TRANSFER_DST_OPTIMAL`.
    unsafe {
        dev.cmd_copy_buffer_to_image(
            cmd,
            src.upload_buf.buffer,
            src.src_img.image,
            vk::ImageLayout::TRANSFER_DST_OPTIMAL,
            &[region],
        );
    }
    transition_image(
        dev,
        cmd,
        src.src_img.image,
        vk::ImageLayout::TRANSFER_DST_OPTIMAL,
        vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
        vk::PipelineStageFlags::TRANSFER,
        vk::AccessFlags::TRANSFER_WRITE,
        vk::PipelineStageFlags::FRAGMENT_SHADER,
        vk::AccessFlags::SHADER_READ,
    );
}

fn record_offscreen_to_swapchain_transfer(
    dev: &ash::Device,
    cmd: vk::CommandBuffer,
    offscreen_img: vk::Image,
    swapchain_img: vk::Image,
    dst_w: u32,
    dst_h: u32,
    swapchain_format: vk::Format,
) -> Res<()> {
    transition_image(
        dev,
        cmd,
        swapchain_img,
        vk::ImageLayout::UNDEFINED,
        vk::ImageLayout::TRANSFER_DST_OPTIMAL,
        vk::PipelineStageFlags::TRANSFER,
        vk::AccessFlags::empty(),
        vk::PipelineStageFlags::TRANSFER,
        vk::AccessFlags::TRANSFER_WRITE,
    );
    if swapchain_format == vk::Format::R8G8B8A8_UNORM {
        let copy = vk::ImageCopy::default()
            .src_subresource(color_subresource_layers())
            .dst_subresource(color_subresource_layers())
            .extent(vk::Extent3D {
                width: dst_w,
                height: dst_h,
                depth: 1,
            });
        // SAFETY: Both images are `R8G8B8A8_UNORM` of equal extent in `TRANSFER_SRC`/`TRANSFER_DST`.
        unsafe {
            dev.cmd_copy_image(
                cmd,
                offscreen_img,
                vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                swapchain_img,
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                &[copy],
            );
        }
    } else {
        let w_i32 = i32::try_from(dst_w).map_err(|_| E::InvalidSwapchainExtent {
            width: dst_w,
            height: dst_h,
        })?;
        let h_i32 = i32::try_from(dst_h).map_err(|_| E::InvalidSwapchainExtent {
            width: dst_w,
            height: dst_h,
        })?;
        let bounds = [
            vk::Offset3D { x: 0, y: 0, z: 0 },
            vk::Offset3D {
                x: w_i32,
                y: h_i32,
                z: 1,
            },
        ];
        let blit = vk::ImageBlit::default()
            .src_subresource(color_subresource_layers())
            .src_offsets(bounds)
            .dst_subresource(color_subresource_layers())
            .dst_offsets(bounds);
        // SAFETY: Both images are in `TRANSFER_SRC`/`TRANSFER_DST` with valid `i32` extents.
        unsafe {
            dev.cmd_blit_image(
                cmd,
                offscreen_img,
                vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                swapchain_img,
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                &[blit],
                vk::Filter::NEAREST,
            );
        }
    }
    transition_image(
        dev,
        cmd,
        swapchain_img,
        vk::ImageLayout::TRANSFER_DST_OPTIMAL,
        vk::ImageLayout::PRESENT_SRC_KHR,
        vk::PipelineStageFlags::TRANSFER,
        vk::AccessFlags::TRANSFER_WRITE,
        vk::PipelineStageFlags::BOTTOM_OF_PIPE,
        vk::AccessFlags::empty(),
    );
    Ok(())
}

fn record_image_to_readback_copy(
    dev: &ash::Device,
    cmd: vk::CommandBuffer,
    src_image: vk::Image,
    readback_buf: vk::Buffer,
    dst_w: u32,
    dst_h: u32,
) {
    transition_image(
        dev,
        cmd,
        src_image,
        vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
        vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
        vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT,
        vk::AccessFlags::COLOR_ATTACHMENT_WRITE,
        vk::PipelineStageFlags::TRANSFER,
        vk::AccessFlags::TRANSFER_READ,
    );
    let copy = vk::BufferImageCopy::default()
        .image_subresource(color_subresource_layers())
        .image_extent(vk::Extent3D {
            width: dst_w,
            height: dst_h,
            depth: 1,
        });
    // SAFETY: `src_image` is in `TRANSFER_SRC_OPTIMAL` and `readback_buf` fits `dst_w * dst_h * 4`.
    unsafe {
        dev.cmd_copy_image_to_buffer(
            cmd,
            src_image,
            vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
            readback_buf,
            &[copy],
        );
    }
}

fn stage_access_for_external_src_layout(
    layout: vk::ImageLayout,
) -> (vk::PipelineStageFlags, vk::AccessFlags) {
    match layout {
        vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL => (
            vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT,
            vk::AccessFlags::COLOR_ATTACHMENT_WRITE,
        ),
        vk::ImageLayout::TRANSFER_DST_OPTIMAL => (
            vk::PipelineStageFlags::TRANSFER,
            vk::AccessFlags::TRANSFER_WRITE,
        ),
        vk::ImageLayout::TRANSFER_SRC_OPTIMAL => (
            vk::PipelineStageFlags::TRANSFER,
            vk::AccessFlags::TRANSFER_READ,
        ),
        vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL => (
            vk::PipelineStageFlags::FRAGMENT_SHADER,
            vk::AccessFlags::SHADER_READ,
        ),
        vk::ImageLayout::GENERAL => (
            vk::PipelineStageFlags::ALL_COMMANDS,
            vk::AccessFlags::MEMORY_WRITE.bitor(vk::AccessFlags::MEMORY_READ),
        ),
        _ => (
            vk::PipelineStageFlags::TOP_OF_PIPE,
            vk::AccessFlags::empty(),
        ),
    }
}

#[derive(Clone, Copy)]
enum PresentSourceKind {
    Cached {
        upload_src: bool,
    },
    External {
        image: vk::Image,
        view: vk::ImageView,
        layout: vk::ImageLayout,
        src_format: vk::Format,
        width: u32,
        height: u32,
        crop: Option<[u32; 4]>,
    },
}

/// Chooses the `cached_crop` Vulkan format and whether to use raw `vkCmdCopyImage` instead of
/// `vkCmdBlitImage` when copying an external subrect for presentation into a UNORM swapchain.
///
/// Per Vulkan §19.5, `vkCmdBlitImage` from an `*_SRGB` image into a `*_UNORM` image converts
/// sRGB->linear in hardware, causing double-gamma (`c^2.2`) darkening on UNORM `SRGB_NONLINEAR`
/// swapchains. Per Vulkan §19.3, `vkCmdCopyImage` between size-compatible `*_SRGB` and `*_UNORM`
/// twins copies the guest's sRGB-encoded bytes bit-for-bit without format conversion.
#[must_use]
const fn external_crop_plan(src_format: vk::Format) -> (vk::Format, bool) {
    match src_format {
        vk::Format::R8G8B8A8_SRGB => (vk::Format::R8G8B8A8_UNORM, true),
        vk::Format::B8G8R8A8_SRGB => (vk::Format::B8G8R8A8_UNORM, true),
        _ => (vk::Format::R8G8B8A8_UNORM, false),
    }
}

struct PresentFrameSlot {
    cmd_buf: vk::CommandBuffer,
    submit_fence: vk::Fence,
    image_available: vk::Semaphore,
    submit_in_flight: bool,
    submitted_raw: u64,
    external_image: Option<vk::Image>,
    pending_screenshot: Option<PendingScreenshotResources>,
    cached_crop: Option<(ScratchImage, u32, u32, vk::Format)>,
}

/// Borrowable Vulkan 1.3 WSI swapchain core operating on a caller-owned [`VkHeadlessContext`].
///
/// Owns a dedicated `present_cmd_pool` and a ring of [`MAX_PRESENT_FRAME_SLOTS`] command buffers,
/// fences, and acquire semaphores so it can be hosted directly inside
/// [`crate::Maxwell3dVkSession`] without conflicting with 3D command recording, presenting resident
/// VRAM `VkImageView`s with zero CPU readback or swizzle.
pub(crate) struct WindowSwapchainCore {
    hwnd: isize,
    display: DisplayConfig,
    executor: Option<PresentPassExecutor>,
    swapchain: Option<HeadlessSwapchain>,
    retired_swapchains: VecDeque<RetiredSwapchain>,
    present_cmd_pool: vk::CommandPool,
    frame_slots: [PresentFrameSlot; MAX_PRESENT_FRAME_SLOTS],
    next_frame_slot: usize,
    next_fence_raw: u64,
    completed_fence_raw: u64,
    cached_src: Option<CachedSourceSurface>,
    cached_window_params: Option<(
        (u32, u32),
        viberden_session::VSyncMode,
        WindowSwapchainParams,
    )>,
    needs_recreate: bool,
    /// The presentation config changed since the last present, so a still image is stale too.
    display_changed: bool,
    stats: SwapchainPresentStats,
    #[cfg(test)]
    source_allocations: u64,
}

impl fmt::Debug for WindowSwapchainCore {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("WindowSwapchainCore")
            .field("hwnd", &self.hwnd)
            .field("has_swapchain", &self.swapchain.is_some())
            .field("retired_swapchains", &self.retired_swapchains.len())
            .field("has_cached_src", &self.cached_src.is_some())
            .field("stats", &self.stats)
            .finish_non_exhaustive()
    }
}

impl WindowSwapchainCore {
    pub(crate) fn new(ctx: &VkHeadlessContext, hwnd: isize, display: DisplayConfig) -> Res<Self> {
        let executor = PresentPassExecutor::new(ctx)?;
        let (h, dev) = match dev_handles(ctx) {
            Ok(pair) => pair,
            Err(err) => {
                let _ = executor.destroy(ctx);
                return Err(err);
            }
        };
        let pool_info = vk::CommandPoolCreateInfo::default()
            .flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER)
            .queue_family_index(h.queue_family_index);
        // SAFETY: `dev` is live and `h.queue_family_index` is the graphics/present queue family.
        let present_cmd_pool = match unsafe { dev.create_command_pool(&pool_info, None) } {
            Ok(pool) => pool,
            Err(e) => {
                let _ = executor.destroy(ctx);
                return Err(vk_err("vkCreateCommandPool", e));
            }
        };
        let slot_count_u32 = u32::try_from(MAX_PRESENT_FRAME_SLOTS).unwrap_or(3);
        let alloc_info = vk::CommandBufferAllocateInfo::default()
            .command_pool(present_cmd_pool)
            .level(vk::CommandBufferLevel::PRIMARY)
            .command_buffer_count(slot_count_u32);
        // SAFETY: `dev` and `present_cmd_pool` are live.
        let alloc_res = unsafe { dev.allocate_command_buffers(&alloc_info) }
            .map_err(|e| vk_err("vkAllocateCommandBuffers", e))
            .and_then(|cbs| {
                if cbs.len() == MAX_PRESENT_FRAME_SLOTS {
                    Ok(cbs)
                } else {
                    Err(E::VulkanApi {
                        op: "vkAllocateCommandBuffers",
                        code: vk::Result::ERROR_UNKNOWN.as_raw(),
                    })
                }
            });
        let cmd_bufs = match alloc_res {
            Ok(cbs) => cbs,
            Err(err) => {
                // SAFETY: `present_cmd_pool` is unused after allocation failure.
                unsafe { dev.destroy_command_pool(present_cmd_pool, None) };
                let _ = executor.destroy(ctx);
                return Err(err);
            }
        };
        let mut slots_vec: Vec<PresentFrameSlot> = Vec::with_capacity(MAX_PRESENT_FRAME_SLOTS);
        for &cmd_buf in &cmd_bufs {
            // SAFETY: `dev` is live; creates unsignaled fence for frame-submit synchronization.
            let submit_fence =
                match unsafe { dev.create_fence(&vk::FenceCreateInfo::default(), None) } {
                    Ok(f) => f,
                    Err(e) => {
                        for slot in slots_vec {
                            // SAFETY: The unsubmitted semaphore of a slot from above belongs to `dev`.
                            unsafe { dev.destroy_semaphore(slot.image_available, None) };
                            // SAFETY: So does its fence.
                            unsafe { dev.destroy_fence(slot.submit_fence, None) };
                        }
                        // SAFETY: `present_cmd_pool` is unused after fence creation failure.
                        unsafe { dev.destroy_command_pool(present_cmd_pool, None) };
                        let _ = executor.destroy(ctx);
                        return Err(vk_err("vkCreateFence", e));
                    }
                };
            // SAFETY: `dev` is live; creates binary semaphore for swapchain image acquisition.
            let image_available =
                match unsafe { dev.create_semaphore(&vk::SemaphoreCreateInfo::default(), None) } {
                    Ok(s) => s,
                    Err(e) => {
                        // SAFETY: `submit_fence` was just created and is unused.
                        unsafe { dev.destroy_fence(submit_fence, None) };
                        for slot in slots_vec {
                            // SAFETY: The unsubmitted semaphore of a slot from above belongs to `dev`.
                            unsafe { dev.destroy_semaphore(slot.image_available, None) };
                            // SAFETY: So does its fence.
                            unsafe { dev.destroy_fence(slot.submit_fence, None) };
                        }
                        // SAFETY: `present_cmd_pool` is unused after semaphore creation failure.
                        unsafe { dev.destroy_command_pool(present_cmd_pool, None) };
                        let _ = executor.destroy(ctx);
                        return Err(vk_err("vkCreateSemaphore", e));
                    }
                };
            slots_vec.push(PresentFrameSlot {
                cmd_buf,
                submit_fence,
                image_available,
                submit_in_flight: false,
                submitted_raw: 0,
                external_image: None,
                pending_screenshot: None,
                cached_crop: None,
            });
        }
        let Ok(frame_slots) = <[PresentFrameSlot; MAX_PRESENT_FRAME_SLOTS]>::try_from(slots_vec)
        else {
            // SAFETY: `present_cmd_pool` is unused if slot conversion somehow failed.
            unsafe { dev.destroy_command_pool(present_cmd_pool, None) };
            let _ = executor.destroy(ctx);
            return Err(E::RecorderStateViolation("present_frame_slot_init"));
        };
        let mut core = Self {
            hwnd,
            display,
            executor: Some(executor),
            swapchain: None,
            retired_swapchains: VecDeque::new(),
            present_cmd_pool,
            frame_slots,
            next_frame_slot: 0,
            next_fence_raw: 0,
            completed_fence_raw: 0,
            cached_src: None,
            cached_window_params: None,
            needs_recreate: false,
            display_changed: false,
            stats: SwapchainPresentStats::initial(display.vsync),
            #[cfg(test)]
            source_allocations: 0,
        };
        // Eagerly create the initial swapchain when the HWND currently has a non-zero extent;
        // if the window starts minimized (`0x0`), defer swapchain creation cleanly.
        if let Some(params) = core.query_live_window_params(ctx)? {
            core.recreate_swapchain(ctx, params)?;
        }
        Ok(core)
    }

    pub(crate) fn present_rgba8_with_flip(
        &mut self,
        ctx: &VkHeadlessContext,
        src_rgba: &[u8],
        src_w: u32,
        src_h: u32,
        flip_v: bool,
        screenshot_out: Option<&mut Option<PresentedScreenshot>>,
    ) -> Res<()> {
        if src_w == 0 || src_h == 0 {
            return Err(E::InvalidSwapchainExtent {
                width: src_w,
                height: src_h,
            });
        }
        let (_, expected_bytes) = checked_rgba8_byte_len(src_w, src_h, "src_size_overflow")?;
        if src_rgba.len() != expected_bytes {
            return Err(E::ReadbackError(String::from("src_rgba_len_mismatch")));
        }

        let Some(params) = self.query_live_window_params(ctx)? else {
            self.stats.zero_extent_skips = self.stats.zero_extent_skips.saturating_add(1);
            return Ok(());
        };
        self.wait_previous_submit(ctx)?;
        self.ensure_cached_source(ctx, src_w, src_h)?;
        if let Some(cached) = self.cached_src.as_ref() {
            cached.upload_buf.write_host(ctx, src_rgba)?;
        }
        let slot_idx = self.next_frame_slot;
        let _ = self.render_and_present(
            ctx,
            params,
            slot_idx,
            PresentSourceKind::Cached { upload_src: true },
            None,
            flip_v,
            screenshot_out,
        )?;
        Ok(())
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "presents caller-owned resident VkImage/VkImageView directly onto swapchain with layout tracking"
    )]
    pub(crate) fn present_external_image_view(
        &mut self,
        ctx: &VkHeadlessContext,
        src_image: vk::Image,
        src_view: vk::ImageView,
        src_layout: &mut vk::ImageLayout,
        src_format: vk::Format,
        src_w: u32,
        src_h: u32,
        crop: Option<[u32; 4]>,
        flip_v: bool,
        screenshot_out: Option<&mut Option<PresentedScreenshot>>,
    ) -> Res<()> {
        if src_w == 0 || src_h == 0 {
            return Err(E::InvalidSwapchainExtent {
                width: src_w,
                height: src_h,
            });
        }
        let Some(params) = self.query_live_window_params(ctx)? else {
            self.stats.zero_extent_skips = self.stats.zero_extent_skips.saturating_add(1);
            return Ok(());
        };
        let _ = self.present_external_image_view_with_params(
            ctx,
            params,
            src_image,
            src_view,
            src_layout,
            src_format,
            src_w,
            src_h,
            crop,
            flip_v,
            screenshot_out,
        )?;
        Ok(())
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "presents caller-owned resident VkImage/VkImageView using pre-queried window params"
    )]
    pub(crate) fn present_external_image_view_with_params(
        &mut self,
        ctx: &VkHeadlessContext,
        params: WindowSwapchainParams,
        src_image: vk::Image,
        src_view: vk::ImageView,
        src_layout: &mut vk::ImageLayout,
        src_format: vk::Format,
        src_w: u32,
        src_h: u32,
        crop: Option<[u32; 4]>,
        flip_v: bool,
        screenshot_out: Option<&mut Option<PresentedScreenshot>>,
    ) -> Res<bool> {
        let slot_idx = self.next_frame_slot;
        if screenshot_out.is_some() {
            self.wait_previous_submit(ctx)?;
        } else {
            self.wait_slot(ctx, slot_idx)?;
        }
        if let Some([_, _, cw, ch]) = crop {
            let (crop_fmt, _) = external_crop_plan(src_format);
            self.ensure_cached_crop(ctx, slot_idx, cw, ch, crop_fmt)?;
        }
        let layout_val = *src_layout;
        self.render_and_present(
            ctx,
            params,
            slot_idx,
            PresentSourceKind::External {
                image: src_image,
                view: src_view,
                layout: layout_val,
                src_format,
                width: src_w,
                height: src_h,
                crop,
            },
            Some(src_layout),
            flip_v,
            screenshot_out,
        )
    }

    fn ensure_cached_crop(
        &mut self,
        ctx: &VkHeadlessContext,
        slot_idx: usize,
        w: u32,
        h: u32,
        format: vk::Format,
    ) -> Res<()> {
        let slot = self
            .frame_slots
            .get_mut(slot_idx)
            .ok_or(E::RecorderStateViolation("present_frame_slot_oob"))?;
        if slot
            .cached_crop
            .as_ref()
            .is_some_and(|(_, cw, ch, cf)| *cw == w && *ch == h && *cf == format)
        {
            return Ok(());
        }
        if let Some((old, _, _, _)) = slot.cached_crop.take()
            && let Ok((_, dev)) = dev_handles(ctx)
        {
            old.destroy(dev);
        }
        let img = ScratchImage::create(ctx, w, h, format, vk::ImageUsageFlags::TRANSFER_DST)?;
        slot.cached_crop = Some((img, w, h, format));
        Ok(())
    }

    /// Uses `display` from the next present on.
    pub(crate) fn set_display(&mut self, display: DisplayConfig) {
        self.display_changed |= self.display != display;
        self.display = display;
    }

    pub(crate) fn needs_repaint(
        &mut self,
        ctx: &VkHeadlessContext,
        force_repaint: bool,
        has_screenshot: bool,
    ) -> Res<Option<WindowSwapchainParams>> {
        let Some(params) = self.query_live_window_params(ctx)? else {
            self.stats.zero_extent_skips = self.stats.zero_extent_skips.saturating_add(1);
            return Ok(None);
        };
        let live_extent = (params.surface.extent.width, params.surface.extent.height);
        let needs_present = force_repaint
            || self.needs_recreate
            || self.display_changed
            || has_screenshot
            || self.swapchain.is_none()
            || live_extent != self.stats.last_extent;
        if !needs_present {
            return Ok(None);
        }
        Ok(Some(params))
    }

    pub(crate) fn repaint_if_resized_or_requested_with_flip(
        &mut self,
        ctx: &VkHeadlessContext,
        force_repaint: bool,
        flip_v: bool,
        screenshot_out: Option<&mut Option<PresentedScreenshot>>,
    ) -> Res<bool> {
        if self.cached_src.is_none() {
            return Ok(false);
        }
        let Some(params) = self.needs_repaint(ctx, force_repaint, screenshot_out.is_some())? else {
            return Ok(false);
        };
        self.wait_previous_submit(ctx)?;
        let slot_idx = self.next_frame_slot;
        self.render_and_present(
            ctx,
            params,
            slot_idx,
            PresentSourceKind::Cached { upload_src: false },
            None,
            flip_v,
            screenshot_out,
        )
    }

    #[must_use]
    pub(crate) fn stats(&self) -> SwapchainPresentStats {
        self.stats.clone()
    }

    #[cfg(all(test, windows))]
    #[must_use]
    pub(crate) const fn source_allocations(&self) -> u64 {
        self.source_allocations
    }

    fn record_error(&mut self, err: &E) {
        self.stats.last_error = Some(err.to_string());
    }

    fn record_swapchain_stats(&mut self, sc: &HeadlessSwapchain) {
        self.stats.present_mode_requested = sc.present_mode_selection.requested;
        self.stats.present_mode_actual = sc.present_mode_selection.actual;
        self.stats.present_mode_fell_back = sc.present_mode_selection.fell_back;
        self.stats.swapchain_format = vk_format_name(sc.vk_format);
        self.stats.image_count = u32::try_from(sc.images.len()).unwrap_or(u32::MAX);
        self.stats.last_extent = (sc.width, sc.height);
    }

    fn query_live_window_params(
        &mut self,
        ctx: &VkHeadlessContext,
    ) -> Res<Option<WindowSwapchainParams>> {
        #[cfg(windows)]
        let queried_extent = match crate::win32_headless::query_hwnd_client_extent(self.hwnd) {
            Ok(ext) => ext,
            Err(err) => {
                self.record_error(&err);
                return Err(err);
            }
        };
        #[cfg(not(windows))]
        let queried_extent = (0_u32, 0_u32);

        if queried_extent.0 == 0 || queried_extent.1 == 0 {
            self.cached_window_params = None;
            return Ok(None);
        }
        if self.swapchain.is_some()
            && !self.needs_recreate
            && !self.display_changed
            && let Some((ext, vsync, params)) = self.cached_window_params
            && ext == queried_extent
            && vsync == self.display.vsync
        {
            return Ok(Some(params));
        }
        let (h, _) = dev_handles(ctx)?;
        let max_dim = ctx.policy().caps.max_image_dimension_2d;
        match query_window_surface_params(h, queried_extent, max_dim, self.display.vsync) {
            Ok(opt) => {
                self.cached_window_params =
                    opt.map(|params| (queried_extent, self.display.vsync, params));
                Ok(opt)
            }
            Err(err) => {
                self.cached_window_params = None;
                self.record_error(&err);
                Err(err)
            }
        }
    }

    #[must_use]
    pub(crate) fn references_in_flight_image(&self, image: vk::Image) -> bool {
        self.frame_slots
            .iter()
            .any(|slot| slot.submit_in_flight && slot.external_image == Some(image))
    }

    fn wait_slot(&mut self, ctx: &VkHeadlessContext, slot_idx: usize) -> Res<()> {
        let Some((submit_fence, submitted_raw)) = self
            .frame_slots
            .get(slot_idx)
            .filter(|slot| slot.submit_in_flight)
            .map(|slot| (slot.submit_fence, slot.submitted_raw))
        else {
            return Ok(());
        };
        let (_, dev) = dev_handles(ctx)?;
        // SAFETY: `submit_fence` was submitted to `h.queue` on `dev` and is still owned here.
        let wait_raw =
            unsafe { dev.wait_for_fences(&[submit_fence], true, SUBMIT_WAIT_TIMEOUT_NS) };
        let (wait_res, safe_to_destroy) = resolve_wait_teardown(wait_raw);
        if !safe_to_destroy {
            if let Err(err) = &wait_res {
                self.record_error(err);
            }
            return wait_res;
        }
        let pending = if let Some(slot) = self.frame_slots.get_mut(slot_idx) {
            slot.submit_in_flight = false;
            slot.external_image = None;
            slot.pending_screenshot.take()
        } else {
            None
        };
        self.completed_fence_raw = self.completed_fence_raw.max(submitted_raw);
        if let Some(pending) = pending {
            pending.destroy(ctx);
        }
        if wait_res.is_ok() {
            // SAFETY: `submit_fence` signaled above and is idle on `dev`.
            unsafe { dev.reset_fences(&[submit_fence]) }.map_err(|e| vk_err("vkResetFences", e))?;
        } else if let Err(err) = &wait_res {
            self.record_error(err);
        }
        wait_res
    }

    pub(crate) fn wait_previous_submit(&mut self, ctx: &VkHeadlessContext) -> Res<()> {
        for slot_idx in 0..MAX_PRESENT_FRAME_SLOTS {
            self.wait_slot(ctx, slot_idx)?;
        }
        Ok(())
    }

    fn ensure_cached_source(&mut self, ctx: &VkHeadlessContext, src_w: u32, src_h: u32) -> Res<()> {
        if self
            .cached_src
            .as_ref()
            .is_some_and(|c| c.width == src_w && c.height == src_h)
        {
            return Ok(());
        }
        if let Some(old) = self.cached_src.take() {
            old.destroy(ctx);
        }
        let (byte_len_u64, _) = checked_rgba8_byte_len(src_w, src_h, "src_size_overflow")?;
        let host_flags =
            vk::MemoryPropertyFlags::HOST_VISIBLE.bitor(vk::MemoryPropertyFlags::HOST_COHERENT);
        let upload_buf = VkBufferEntry::create(
            ctx,
            byte_len_u64,
            vk::BufferUsageFlags::TRANSFER_SRC,
            host_flags,
            false,
        )?;
        let src_img = match ScratchImage::create(
            ctx,
            src_w,
            src_h,
            vk::Format::R8G8B8A8_UNORM,
            vk::ImageUsageFlags::TRANSFER_DST,
        ) {
            Ok(img) => img,
            Err(err) => {
                upload_buf.destroy(ctx);
                return Err(err);
            }
        };
        self.cached_src = Some(CachedSourceSurface {
            upload_buf,
            src_img,
            width: src_w,
            height: src_h,
        });
        #[cfg(test)]
        {
            self.source_allocations = self.source_allocations.saturating_add(1);
        }
        Ok(())
    }

    fn recreate_swapchain(
        &mut self,
        ctx: &VkHeadlessContext,
        params: WindowSwapchainParams,
    ) -> Res<()> {
        let (h, dev) = dev_handles(ctx)?;
        let completed_seq = GpuFenceSeq::new(self.completed_fence_raw);
        let _ = reap_retired_swapchains(dev, &mut self.retired_swapchains, false, completed_seq)?;
        let old_needs_retirement = self
            .swapchain
            .as_ref()
            .is_some_and(|s| s.has_presented || s.acquire_fence_in_flight);
        if old_needs_retirement && self.retired_swapchains.len() >= MAX_RETIRED_SWAPCHAINS {
            let _ = try_wait_reap_oldest_present_fences(
                dev,
                &mut self.retired_swapchains,
                completed_seq,
            )?;
            if self.retired_swapchains.len() >= MAX_RETIRED_SWAPCHAINS {
                // Explicit §5.3 global drain when rapid resizes outpace non-maint1 retirement proofs.
                // SAFETY: Single-owner device drain on retired-swapchain cap overflow only.
                let wait = unsafe { dev.device_wait_idle() };
                match classify_wait_result("vkDeviceWaitIdle", wait) {
                    WaitOutcome::Completed | WaitOutcome::DeviceLost => {
                        while let Some(entry) = self.retired_swapchains.pop_front() {
                            entry.swapchain.destroy_after_device_idle(dev);
                        }
                    }
                    WaitOutcome::StillInFlight(err) => {
                        self.record_error(&err);
                        return Err(err);
                    }
                }
            }
        }
        let old = self.swapchain.take();
        let old_handle = old
            .as_ref()
            .map_or(vk::SwapchainKHR::null(), |o| o.swapchain);
        let maint1 = ctx.swapchain_maintenance1_enabled();
        match create_window_swapchain(h, dev, params, old_handle, maint1) {
            Ok(created) => {
                retire_old_swapchain(dev, old, &mut self.retired_swapchains, true, maint1);
                self.record_swapchain_stats(&created);
                self.swapchain = Some(created);
                self.needs_recreate = false;
                Ok(())
            }
            Err(err) => {
                retire_old_swapchain(dev, old, &mut self.retired_swapchains, false, maint1);
                self.record_error(&err);
                Err(err)
            }
        }
    }

    fn recreate_slot_acquire_semaphore(
        &mut self,
        ctx: &VkHeadlessContext,
        slot_idx: usize,
    ) -> Res<()> {
        let (_, dev) = dev_handles(ctx)?;
        // Error path only: ensure any pending WSI signal on `image_available` has retired before
        // destroying and replacing the binary semaphore.
        // SAFETY: Single-owner device drain on rare post-acquire error before `vkQueueSubmit`.
        let _ = unsafe { dev.device_wait_idle() };
        // SAFETY: `dev` is live, and the create info has no pointers.
        let fresh = unsafe { dev.create_semaphore(&vk::SemaphoreCreateInfo::default(), None) }
            .map_err(|e| vk_err("vkCreateSemaphore", e))?;
        if let Some(slot) = self.frame_slots.get_mut(slot_idx) {
            let old = std::mem::replace(&mut slot.image_available, fresh);
            if old != vk::Semaphore::null() {
                // SAFETY: Device is idle and `old` belongs to `dev`.
                unsafe { dev.destroy_semaphore(old, None) };
            }
        } else {
            // SAFETY: `fresh` was never stored and belongs to `dev`.
            unsafe { dev.destroy_semaphore(fresh, None) };
        }
        self.needs_recreate = true;
        Ok(())
    }

    fn acquire_swapchain_image(
        &mut self,
        ctx: &VkHeadlessContext,
        slot_idx: usize,
    ) -> Res<Option<(u32, usize)>> {
        for attempt in 0..2_u8 {
            let acquire_sem = self
                .frame_slots
                .get(slot_idx)
                .map(|s| s.image_available)
                .ok_or(E::RecorderStateViolation("present_frame_slot_oob"))?;
            let (_, dev) = dev_handles(ctx)?;
            let acquire_res = {
                let sc = self
                    .swapchain
                    .as_mut()
                    .ok_or(E::SwapchainStateViolation("window_swapchain_missing"))?;
                // SAFETY: `sc.swapchain` and `acquire_sem` are live on `dev`; `slot_idx`'s prior
                // submit fence has completed, so `acquire_sem` is unsignaled and idle.
                unsafe {
                    sc.loader.acquire_next_image(
                        sc.swapchain,
                        ACQUIRE_TIMEOUT_NS,
                        acquire_sem,
                        vk::Fence::null(),
                    )
                }
            };
            match acquire_res {
                Ok((img_idx, suboptimal)) => {
                    let idx = usize::try_from(img_idx)
                        .map_err(|_| E::SwapchainStateViolation("swapchain_image_index_oob"))?;
                    let sc = self
                        .swapchain
                        .as_mut()
                        .ok_or(E::SwapchainStateViolation("window_swapchain_missing"))?;
                    if suboptimal {
                        self.stats.suboptimal_events =
                            self.stats.suboptimal_events.saturating_add(1);
                        self.needs_recreate = true;
                    }
                    let successor_reacquired = sc.on_image_acquired(img_idx);
                    let post_acquire_res =
                        sc.wait_and_reset_present_fence(dev, idx).and_then(|()| {
                            let completed_seq = GpuFenceSeq::new(self.completed_fence_raw);
                            reap_retired_swapchains(
                                dev,
                                &mut self.retired_swapchains,
                                successor_reacquired,
                                completed_seq,
                            )
                            .map(|_| ())
                        });
                    if let Err(err) = post_acquire_res {
                        let _ = self.recreate_slot_acquire_semaphore(ctx, slot_idx);
                        return Err(err);
                    }
                    return Ok(Some((img_idx, idx)));
                }
                Err(vk::Result::ERROR_OUT_OF_DATE_KHR) => {
                    self.stats.out_of_date_recreates =
                        self.stats.out_of_date_recreates.saturating_add(1);
                    if attempt == 0 {
                        self.wait_previous_submit(ctx)?;
                        let Some(fresh) = self.query_live_window_params(ctx)? else {
                            self.stats.zero_extent_skips =
                                self.stats.zero_extent_skips.saturating_add(1);
                            return Ok(None);
                        };
                        self.recreate_swapchain(ctx, fresh)?;
                        continue;
                    }
                    self.needs_recreate = true;
                    self.stats.present_errors = self.stats.present_errors.saturating_add(1);
                    let err = vk_err("vkAcquireNextImageKHR", vk::Result::ERROR_OUT_OF_DATE_KHR);
                    self.record_error(&err);
                    return Err(err);
                }
                Err(code) => {
                    self.stats.present_errors = self.stats.present_errors.saturating_add(1);
                    let err = vk_err("vkAcquireNextImageKHR", code);
                    self.record_error(&err);
                    return Err(err);
                }
            }
        }
        Ok(None)
    }

    fn allocate_screenshot_resources(
        ctx: &VkHeadlessContext,
        dst_w: u32,
        dst_h: u32,
        vk_format: vk::Format,
        supports_transfer_src: bool,
        supports_transfer_dst: bool,
    ) -> Res<PendingScreenshotResources> {
        let (dst_bytes_u64, dst_bytes) =
            checked_rgba8_byte_len(dst_w, dst_h, "screenshot_size_overflow")?;
        if !supports_transfer_src && !supports_transfer_dst {
            return Err(E::MissingBaselineFeature("swapchain_transfer_dst"));
        }
        let readback_buf =
            VkBufferEntry::create_readback(ctx, dst_bytes_u64, vk::BufferUsageFlags::TRANSFER_DST)?;
        let offscreen_img = if supports_transfer_src {
            None
        } else {
            match ScratchImage::create(
                ctx,
                dst_w,
                dst_h,
                vk::Format::R8G8B8A8_UNORM,
                vk::ImageUsageFlags::TRANSFER_SRC,
            ) {
                Ok(img) => Some(img),
                Err(err) => {
                    readback_buf.destroy(ctx);
                    return Err(err);
                }
            }
        };
        Ok(PendingScreenshotResources {
            readback_buf,
            offscreen_img,
            width: dst_w,
            height: dst_h,
            byte_len: dst_bytes,
            needs_bgra_swizzle: supports_transfer_src && vk_format == vk::Format::B8G8R8A8_UNORM,
        })
    }

    fn source_view_and_extent(
        &self,
        slot_idx: usize,
        source: PresentSourceKind,
    ) -> Res<(vk::ImageView, u32, u32)> {
        match source {
            PresentSourceKind::Cached { .. } => {
                let src = self
                    .cached_src
                    .as_ref()
                    .ok_or(E::RecorderStateViolation("missing_cached_source_surface"))?;
                Ok((src.src_img.view, src.width, src.height))
            }
            PresentSourceKind::External {
                crop: Some([_, _, cw, ch]),
                ..
            } => {
                let slot = self
                    .frame_slots
                    .get(slot_idx)
                    .ok_or(E::RecorderStateViolation("present_frame_slot_oob"))?;
                let (crop_img, _, _, _) = slot
                    .cached_crop
                    .as_ref()
                    .ok_or(E::RecorderStateViolation("missing_cached_crop_surface"))?;
                Ok((crop_img.view, cw, ch))
            }
            PresentSourceKind::External {
                view,
                width,
                height,
                crop: None,
                ..
            } => Ok((view, width, height)),
        }
    }

    #[expect(
        clippy::too_many_lines,
        reason = "one sequence of steps over the same state, in the order that they happen"
    )]
    #[expect(
        clippy::too_many_arguments,
        reason = "separate parts of the state that the caller has split already"
    )]
    fn record_frame_commands(
        &mut self,
        ctx: &VkHeadlessContext,
        slot_idx: usize,
        chain: &viberden_session::PresentPassChain,
        source: PresentSourceKind,
        swapchain_img: vk::Image,
        swapchain_view: vk::ImageView,
        dst_w: u32,
        dst_h: u32,
        vk_format: vk::Format,
        flip_v: bool,
        screenshot: Option<&PendingScreenshotResources>,
    ) -> Res<()> {
        let (src_view, src_w, src_h) = self.source_view_and_extent(slot_idx, source)?;
        self.display_changed = false;
        let (_, dev) = dev_handles(ctx)?;
        let cmd = self
            .frame_slots
            .get(slot_idx)
            .map(|s| s.cmd_buf)
            .ok_or(E::RecorderStateViolation("present_frame_slot_oob"))?;
        // SAFETY: Previous submission for `slot_idx` waited on its `submit_fence`, so `cmd` is idle and resettable.
        unsafe { dev.reset_command_buffer(cmd, vk::CommandBufferResetFlags::empty()) }
            .map_err(|e| vk_err("vkResetCommandBuffer", e))?;
        let begin = vk::CommandBufferBeginInfo::default()
            .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT);
        // SAFETY: `cmd` is in initial state on `dev`.
        unsafe { dev.begin_command_buffer(cmd, &begin) }
            .map_err(|e| vk_err("vkBeginCommandBuffer", e))?;

        match source {
            PresentSourceKind::Cached { upload_src: true } => {
                if let Some(src) = self.cached_src.as_ref() {
                    record_buffer_to_image_upload(dev, cmd, src);
                }
            }
            PresentSourceKind::Cached { upload_src: false } => {}
            PresentSourceKind::External {
                image,
                layout,
                src_format,
                crop: Some([cx, cy, cw, ch]),
                ..
            } => {
                let (crop_img, _, _, _) = self
                    .frame_slots
                    .get(slot_idx)
                    .and_then(|s| s.cached_crop.as_ref())
                    .ok_or(E::RecorderStateViolation("missing_cached_crop_surface"))?;
                if layout != vk::ImageLayout::TRANSFER_SRC_OPTIMAL {
                    let (src_stage, src_access) = stage_access_for_external_src_layout(layout);
                    transition_image(
                        dev,
                        cmd,
                        image,
                        layout,
                        vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                        src_stage,
                        src_access,
                        vk::PipelineStageFlags::TRANSFER,
                        vk::AccessFlags::TRANSFER_READ,
                    );
                }
                transition_image(
                    dev,
                    cmd,
                    crop_img.image,
                    vk::ImageLayout::UNDEFINED,
                    vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                    vk::PipelineStageFlags::TOP_OF_PIPE,
                    vk::AccessFlags::empty(),
                    vk::PipelineStageFlags::TRANSFER,
                    vk::AccessFlags::TRANSFER_WRITE,
                );
                let x0 = i32::try_from(cx).unwrap_or(0);
                let y0 = i32::try_from(cy).unwrap_or(0);
                let (_, use_raw_copy) = external_crop_plan(src_format);
                if use_raw_copy {
                    let copy = vk::ImageCopy::default()
                        .src_subresource(color_subresource_layers())
                        .src_offset(vk::Offset3D { x: x0, y: y0, z: 0 })
                        .dst_subresource(color_subresource_layers())
                        .dst_offset(vk::Offset3D { x: 0, y: 0, z: 0 })
                        .extent(vk::Extent3D {
                            width: cw,
                            height: ch,
                            depth: 1,
                        });
                    // SAFETY: `image` is in `TRANSFER_SRC_OPTIMAL`, `crop_img.image` is in
                    // `TRANSFER_DST_OPTIMAL` with a size-compatible UNORM twin format, and the
                    // crop region is validated within bounds.
                    unsafe {
                        dev.cmd_copy_image(
                            cmd,
                            image,
                            vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                            crop_img.image,
                            vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                            &[copy],
                        );
                    }
                } else {
                    let x1 = i32::try_from(cx.saturating_add(cw)).unwrap_or(i32::MAX);
                    let y1 = i32::try_from(cy.saturating_add(ch)).unwrap_or(i32::MAX);
                    let dw = i32::try_from(cw).unwrap_or(1);
                    let dh = i32::try_from(ch).unwrap_or(1);
                    let blit = vk::ImageBlit::default()
                        .src_subresource(color_subresource_layers())
                        .src_offsets([
                            vk::Offset3D { x: x0, y: y0, z: 0 },
                            vk::Offset3D { x: x1, y: y1, z: 1 },
                        ])
                        .dst_subresource(color_subresource_layers())
                        .dst_offsets([
                            vk::Offset3D { x: 0, y: 0, z: 0 },
                            vk::Offset3D { x: dw, y: dh, z: 1 },
                        ]);
                    // SAFETY: `image` is in `TRANSFER_SRC_OPTIMAL`, `crop_img.image` in `TRANSFER_DST_OPTIMAL`, and coordinates are validated within bounds.
                    unsafe {
                        dev.cmd_blit_image(
                            cmd,
                            image,
                            vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                            crop_img.image,
                            vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                            &[blit],
                            vk::Filter::NEAREST,
                        );
                    }
                }
                transition_image(
                    dev,
                    cmd,
                    crop_img.image,
                    vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                    vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                    vk::PipelineStageFlags::TRANSFER,
                    vk::AccessFlags::TRANSFER_WRITE,
                    vk::PipelineStageFlags::FRAGMENT_SHADER,
                    vk::AccessFlags::SHADER_READ,
                );
            }
            PresentSourceKind::External {
                image,
                layout,
                crop: None,
                ..
            } => {
                if layout != vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL {
                    let (src_stage, src_access) = stage_access_for_external_src_layout(layout);
                    transition_image(
                        dev,
                        cmd,
                        image,
                        layout,
                        vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                        src_stage,
                        src_access,
                        vk::PipelineStageFlags::FRAGMENT_SHADER,
                        vk::AccessFlags::SHADER_READ,
                    );
                }
            }
        }
        self.record_present_passes_and_screenshot(
            ctx,
            dev,
            cmd,
            slot_idx,
            chain,
            src_view,
            src_w,
            src_h,
            swapchain_img,
            swapchain_view,
            dst_w,
            dst_h,
            vk_format,
            flip_v,
            screenshot,
        )?;
        // SAFETY: `cmd` is recording on `dev`.
        unsafe { dev.end_command_buffer(cmd) }.map_err(|e| vk_err("vkEndCommandBuffer", e))
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "records present pass chain, optional screenshot readback copy, and final PRESENT_SRC_KHR transition"
    )]
    fn record_present_passes_and_screenshot(
        &mut self,
        ctx: &VkHeadlessContext,
        dev: &ash::Device,
        cmd: vk::CommandBuffer,
        slot_idx: usize,
        chain: &viberden_session::PresentPassChain,
        src_view: vk::ImageView,
        src_w: u32,
        src_h: u32,
        swapchain_img: vk::Image,
        swapchain_view: vk::ImageView,
        dst_w: u32,
        dst_h: u32,
        vk_format: vk::Format,
        flip_v: bool,
        screenshot: Option<&PendingScreenshotResources>,
    ) -> Res<()> {
        let executor = self
            .executor
            .as_mut()
            .ok_or(E::RecorderStateViolation("present_executor_destroyed"))?;
        let Some(shot) = screenshot else {
            executor.record_chain_for_slot(
                ctx,
                cmd,
                chain,
                src_view,
                src_w,
                src_h,
                swapchain_img,
                swapchain_view,
                dst_w,
                dst_h,
                vk_format,
                self.display.background_rgba,
                flip_v,
                slot_idx,
            )?;
            transition_image(
                dev,
                cmd,
                swapchain_img,
                vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
                vk::ImageLayout::PRESENT_SRC_KHR,
                vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT,
                vk::AccessFlags::COLOR_ATTACHMENT_WRITE,
                vk::PipelineStageFlags::BOTTOM_OF_PIPE,
                vk::AccessFlags::empty(),
            );
            return Ok(());
        };
        if let Some(offscreen) = shot.offscreen_img.as_ref() {
            executor.record_chain_for_slot(
                ctx,
                cmd,
                chain,
                src_view,
                src_w,
                src_h,
                offscreen.image,
                offscreen.view,
                dst_w,
                dst_h,
                offscreen.format,
                self.display.background_rgba,
                flip_v,
                slot_idx,
            )?;
            record_image_to_readback_copy(
                dev,
                cmd,
                offscreen.image,
                shot.readback_buf.buffer,
                dst_w,
                dst_h,
            );
            record_offscreen_to_swapchain_transfer(
                dev,
                cmd,
                offscreen.image,
                swapchain_img,
                dst_w,
                dst_h,
                vk_format,
            )?;
        } else {
            executor.record_chain_for_slot(
                ctx,
                cmd,
                chain,
                src_view,
                src_w,
                src_h,
                swapchain_img,
                swapchain_view,
                dst_w,
                dst_h,
                vk_format,
                self.display.background_rgba,
                flip_v,
                slot_idx,
            )?;
            record_image_to_readback_copy(
                dev,
                cmd,
                swapchain_img,
                shot.readback_buf.buffer,
                dst_w,
                dst_h,
            );
            transition_image(
                dev,
                cmd,
                swapchain_img,
                vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                vk::ImageLayout::PRESENT_SRC_KHR,
                vk::PipelineStageFlags::TRANSFER,
                vk::AccessFlags::TRANSFER_READ,
                vk::PipelineStageFlags::BOTTOM_OF_PIPE,
                vk::AccessFlags::empty(),
            );
        }
        Ok(())
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "orchestrates swapchain recreation, pipelined slot acquire, command recording, submit, and present"
    )]
    #[expect(
        clippy::too_many_lines,
        reason = "one sequence of steps over the same state, in the order that they happen"
    )]
    fn render_and_present(
        &mut self,
        ctx: &VkHeadlessContext,
        params: WindowSwapchainParams,
        slot_idx: usize,
        source: PresentSourceKind,
        external_layout_out: Option<&mut vk::ImageLayout>,
        flip_v: bool,
        screenshot_out: Option<&mut Option<PresentedScreenshot>>,
    ) -> Res<bool> {
        let is_external = matches!(source, PresentSourceKind::External { .. });
        let live_extent = (params.surface.extent.width, params.surface.extent.height);
        let must_recreate = self.needs_recreate
            || self.swapchain.as_ref().is_none_or(|sc| {
                sc.width != live_extent.0
                    || sc.height != live_extent.1
                    || sc.present_mode_selection.requested != self.display.vsync
            });
        if must_recreate {
            self.wait_previous_submit(ctx)?;
            self.recreate_swapchain(ctx, params)?;
        }
        let (_, src_w, src_h) = self.source_view_and_extent(slot_idx, source)?;
        let (planned_w, planned_h) = self
            .swapchain
            .as_ref()
            .map_or(live_extent, |sc| (sc.width, sc.height));
        let chain = plan_present_chain(
            Extent2D {
                width: src_w,
                height: src_h,
            },
            Extent2D {
                width: planned_w,
                height: planned_h,
            },
            &self.display,
        )
        .map_err(|_| E::RecorderStateViolation("invalid_display_config"))?;
        // Multi-pass chains share `PresentPassExecutor::scratches` across slots.
        if chain.iter().count() > 1 {
            self.wait_previous_submit(ctx)?;
        }
        let Some((img_idx, idx)) = self.acquire_swapchain_image(ctx, slot_idx)? else {
            return Ok(false);
        };
        let (
            swapchain_img,
            swapchain_view,
            dst_w,
            dst_h,
            vk_format,
            sup_tsrc,
            sup_tdst,
            render_sem,
        ) = {
            let sc = self
                .swapchain
                .as_ref()
                .ok_or(E::SwapchainStateViolation("window_swapchain_missing"))?;
            let img = sc
                .images
                .get(idx)
                .copied()
                .ok_or(E::SwapchainStateViolation("swapchain_image_index_oob"))?;
            let view = sc
                .image_views
                .get(idx)
                .copied()
                .ok_or(E::SwapchainStateViolation("swapchain_image_view_oob"))?;
            let sem = sc
                .render_finished
                .get(idx)
                .copied()
                .ok_or(E::SwapchainStateViolation("swapchain_semaphore_oob"))?;
            (
                img,
                view,
                sc.width,
                sc.height,
                sc.vk_format,
                sc.supports_transfer_src(),
                sc.supports_transfer_dst(),
                sem,
            )
        };
        // Re-plan if `acquire_swapchain_image` recreated the swapchain on `ERROR_OUT_OF_DATE_KHR`.
        let chain = if (dst_w, dst_h) == (planned_w, planned_h) {
            chain
        } else {
            let replanned = plan_present_chain(
                Extent2D {
                    width: src_w,
                    height: src_h,
                },
                Extent2D {
                    width: dst_w,
                    height: dst_h,
                },
                &self.display,
            )
            .map_err(|_| E::RecorderStateViolation("invalid_display_config"));
            match replanned {
                Ok(c) => c,
                Err(err) => {
                    let _ = self.recreate_slot_acquire_semaphore(ctx, slot_idx);
                    self.record_error(&err);
                    return Err(err);
                }
            }
        };

        let shot_res = if screenshot_out.is_some() {
            match Self::allocate_screenshot_resources(
                ctx, dst_w, dst_h, vk_format, sup_tsrc, sup_tdst,
            ) {
                Ok(res) => Some(res),
                Err(err) => {
                    let _ = self.recreate_slot_acquire_semaphore(ctx, slot_idx);
                    self.record_error(&err);
                    return Err(err);
                }
            }
        } else {
            None
        };
        if let Err(err) = self.record_frame_commands(
            ctx,
            slot_idx,
            &chain,
            source,
            swapchain_img,
            swapchain_view,
            dst_w,
            dst_h,
            vk_format,
            flip_v,
            shot_res.as_ref(),
        ) {
            if let Some(shot) = shot_res {
                shot.destroy(ctx);
            }
            let _ = self.recreate_slot_acquire_semaphore(ctx, slot_idx);
            self.record_error(&err);
            return Err(err);
        }

        let Some(submitted_raw) = self.next_fence_raw.checked_add(1) else {
            if let Some(shot) = shot_res {
                shot.destroy(ctx);
            }
            let _ = self.recreate_slot_acquire_semaphore(ctx, slot_idx);
            let err = E::FenceExhausted;
            self.record_error(&err);
            return Err(err);
        };
        let (slot_cmd_buf, slot_fence, acquire_sem) = self
            .frame_slots
            .get(slot_idx)
            .map(|s| (s.cmd_buf, s.submit_fence, s.image_available))
            .ok_or(E::RecorderStateViolation("present_frame_slot_oob"))?;
        let (h, dev) = dev_handles(ctx)?;
        let wait_sems = [acquire_sem];
        let wait_stages =
            [vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT
                .bitor(vk::PipelineStageFlags::TRANSFER)];
        let cmds = [slot_cmd_buf];
        let sig_sems = [render_sem];
        let submit = vk::SubmitInfo::default()
            .wait_semaphores(&wait_sems)
            .wait_dst_stage_mask(&wait_stages)
            .command_buffers(&cmds)
            .signal_semaphores(&sig_sems);
        // SAFETY: `h.queue`, `slot_cmd_buf`, `acquire_sem`, `render_sem`, and `slot_fence` are
        // live on `dev`; `slot_fence` is idle and `acquire_sem` was signaled by `acquire_next_image`.
        if let Err(code) = unsafe { dev.queue_submit(h.queue, &[submit], slot_fence) } {
            if let Some(shot) = shot_res {
                shot.destroy(ctx);
            }
            let _ = self.recreate_slot_acquire_semaphore(ctx, slot_idx);
            let err = vk_err("vkQueueSubmit", code);
            self.record_error(&err);
            return Err(err);
        }
        if let Some(layout_slot) = external_layout_out {
            *layout_slot = match source {
                PresentSourceKind::External { crop: Some(_), .. } => {
                    vk::ImageLayout::TRANSFER_SRC_OPTIMAL
                }
                _ => vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
            };
        }
        if let Some(slot) = self.frame_slots.get_mut(slot_idx) {
            slot.submit_in_flight = true;
            slot.submitted_raw = submitted_raw;
            slot.external_image = match source {
                PresentSourceKind::External { image, .. } => Some(image),
                PresentSourceKind::Cached { .. } => None,
            };
            slot.pending_screenshot = shot_res;
        }
        self.next_fence_raw = submitted_raw;
        self.next_frame_slot = slot_idx.saturating_add(1) % MAX_PRESENT_FRAME_SLOTS;

        let present_res = self.queue_present(
            ctx,
            img_idx,
            idx,
            render_sem,
            GpuFenceSeq::new(submitted_raw),
            is_external,
        );
        if let Some(slot) = screenshot_out {
            self.finish_screenshot_readback(ctx, slot_idx, slot)?;
        }
        present_res?;
        Ok(true)
    }

    fn queue_present(
        &mut self,
        ctx: &VkHeadlessContext,
        img_idx: u32,
        idx: usize,
        render_sem: vk::Semaphore,
        submitted_seq: GpuFenceSeq,
        is_external: bool,
    ) -> Res<()> {
        let (h, _) = dev_handles(ctx)?;
        let maint1 = ctx.swapchain_maintenance1_enabled();
        let sc = self
            .swapchain
            .as_mut()
            .ok_or(E::SwapchainStateViolation("window_swapchain_missing"))?;
        let wait_sems = [render_sem];
        let swapchains = [sc.swapchain];
        let image_indices = [img_idx];
        let mut present_fence_slice = [vk::Fence::null()];
        let mut used_present_fence = false;
        let mut pf_info = vk::SwapchainPresentFenceInfoEXT::default();
        let mut present_info = vk::PresentInfoKHR::default()
            .wait_semaphores(&wait_sems)
            .swapchains(&swapchains)
            .image_indices(&image_indices);
        if maint1 && let Some(&pf) = sc.present_fences.get(idx) {
            present_fence_slice[0] = pf;
            pf_info = pf_info.fences(&present_fence_slice);
            present_info = present_info.push_next(&mut pf_info);
            used_present_fence = true;
        }
        // SAFETY: `h.queue`, `sc.swapchain`, `render_sem`, and optional `pf` are live; `img_idx`
        // was acquired and transitioned to `PRESENT_SRC_KHR` by the submit signaling `render_sem`.
        match unsafe { sc.loader.queue_present(h.queue, &present_info) } {
            Ok(suboptimal) => {
                sc.on_present_succeeded(img_idx, idx, used_present_fence, submitted_seq);
                viberden_frame_trace::point(viberden_frame_trace::Kind::Present, 0);
                self.stats.frames_presented = self.stats.frames_presented.saturating_add(1);
                if is_external {
                    self.stats.resident_vram_presents =
                        self.stats.resident_vram_presents.saturating_add(1);
                } else {
                    self.stats.fallback_cpu_presents =
                        self.stats.fallback_cpu_presents.saturating_add(1);
                }
                if suboptimal {
                    self.stats.suboptimal_events = self.stats.suboptimal_events.saturating_add(1);
                    self.needs_recreate = true;
                }
                Ok(())
            }
            Err(vk::Result::ERROR_OUT_OF_DATE_KHR) => {
                // Present rejected as out-of-date; keep swapchain marked presented so retirement
                // respects in-flight semaphore/queue usage, and schedule clean recreation next frame.
                sc.has_presented = true;
                sc.last_presented_fence = submitted_seq;
                self.stats.out_of_date_recreates =
                    self.stats.out_of_date_recreates.saturating_add(1);
                self.needs_recreate = true;
                Ok(())
            }
            Err(code) => {
                sc.has_presented = true;
                sc.last_presented_fence = submitted_seq;
                self.stats.present_errors = self.stats.present_errors.saturating_add(1);
                let err = vk_err("vkQueuePresentKHR", code);
                self.record_error(&err);
                Err(err)
            }
        }
    }

    fn finish_screenshot_readback(
        &mut self,
        ctx: &VkHeadlessContext,
        slot_idx: usize,
        slot_out: &mut Option<PresentedScreenshot>,
    ) -> Res<()> {
        let Some((submit_fence, submitted_raw)) = self
            .frame_slots
            .get(slot_idx)
            .filter(|s| s.submit_in_flight)
            .map(|s| (s.submit_fence, s.submitted_raw))
        else {
            return Ok(());
        };
        let (_, dev) = dev_handles(ctx)?;
        // SAFETY: `submit_fence` was submitted above and belongs to `dev`.
        let wait_raw =
            unsafe { dev.wait_for_fences(&[submit_fence], true, SUBMIT_WAIT_TIMEOUT_NS) };
        let (wait_res, safe_to_destroy) = resolve_wait_teardown(wait_raw);
        if !safe_to_destroy {
            if let Err(err) = &wait_res {
                self.record_error(err);
            }
            return wait_res;
        }
        let pending_shot = if let Some(slot) = self.frame_slots.get_mut(slot_idx) {
            slot.submit_in_flight = false;
            slot.external_image = None;
            slot.pending_screenshot.take()
        } else {
            None
        };
        self.completed_fence_raw = self.completed_fence_raw.max(submitted_raw);
        let read_res = match (&wait_res, pending_shot.as_ref()) {
            (Ok(()), Some(pending_shot)) => pending_shot
                .readback_buf
                .read_host(ctx, pending_shot.byte_len)
                .map(|mut rgba8| {
                    if pending_shot.needs_bgra_swizzle {
                        swizzle_bgra8_to_rgba8_in_place(&mut rgba8);
                    }
                    Some(PresentedScreenshot {
                        width: pending_shot.width,
                        height: pending_shot.height,
                        rgba8,
                    })
                }),
            (Err(err), _) => Err(err.clone()),
            (Ok(()), None) => Ok(None),
        };
        if let Some(pending) = pending_shot {
            pending.destroy(ctx);
        }
        if wait_res.is_ok() {
            // SAFETY: `submit_fence` signaled and is idle immediately after wait.
            unsafe { dev.reset_fences(&[submit_fence]) }.map_err(|e| vk_err("vkResetFences", e))?;
        }
        match read_res {
            Ok(Some(captured)) => {
                *slot_out = Some(captured);
                Ok(())
            }
            Ok(None) => Ok(()),
            Err(err) => {
                self.record_error(&err);
                Err(err)
            }
        }
    }

    /// Destroys all swapchain, staging, command-pool, fence, semaphore, and pass-executor handles
    /// assuming the caller has already drained the device via `vkDeviceWaitIdle`.
    pub(crate) fn teardown_handles_after_device_idle(
        &mut self,
        ctx: &VkHeadlessContext,
    ) -> Res<()> {
        for slot in &mut self.frame_slots {
            slot.submit_in_flight = false;
            slot.external_image = None;
            if let Some(pending) = slot.pending_screenshot.take() {
                pending.destroy(ctx);
            }
            if let Some((crop_img, _, _, _)) = slot.cached_crop.take()
                && let Ok((_, dev)) = dev_handles(ctx)
            {
                crop_img.destroy(dev);
            }
        }
        if let Some(cached) = self.cached_src.take() {
            cached.destroy(ctx);
        }
        if let Ok((_, dev)) = dev_handles(ctx) {
            if let Some(sc) = self.swapchain.take() {
                sc.destroy_after_device_idle(dev);
            }
            while let Some(entry) = self.retired_swapchains.pop_front() {
                entry.swapchain.destroy_after_device_idle(dev);
            }
            for slot in &mut self.frame_slots {
                if slot.submit_fence != vk::Fence::null() {
                    // SAFETY: Device is idle (or lost) and `submit_fence` belongs to `dev`.
                    unsafe { dev.destroy_fence(slot.submit_fence, None) };
                    slot.submit_fence = vk::Fence::null();
                }
                if slot.image_available != vk::Semaphore::null() {
                    // SAFETY: Device is idle (or lost) and `image_available` belongs to `dev`.
                    unsafe { dev.destroy_semaphore(slot.image_available, None) };
                    slot.image_available = vk::Semaphore::null();
                }
                slot.cmd_buf = vk::CommandBuffer::null();
            }
            if self.present_cmd_pool != vk::CommandPool::null() {
                // SAFETY: Device is idle (or lost) and `present_cmd_pool` belongs to `dev`.
                unsafe { dev.destroy_command_pool(self.present_cmd_pool, None) };
                self.present_cmd_pool = vk::CommandPool::null();
            }
        }
        if let Some(executor) = self.executor.take()
            && let Err((_, err)) = executor.destroy(ctx)
        {
            return Err(err);
        }
        Ok(())
    }

    pub(crate) fn teardown_handles(
        &mut self,
        ctx: &mut VkHeadlessContext,
        destroy_ctx_after_idle: bool,
    ) -> Res<()> {
        let Ok((_, dev)) = dev_handles(ctx) else {
            return Ok(());
        };
        // SAFETY: Single-owner teardown drain before destroying swapchain, views, staging, and device.
        let wait = unsafe { dev.device_wait_idle() };
        let mut device_lost = false;
        match classify_wait_result("vkDeviceWaitIdle", wait) {
            WaitOutcome::Completed => {}
            WaitOutcome::DeviceLost => device_lost = true,
            WaitOutcome::StillInFlight(err) => {
                ctx.abandon_in_flight();
                return Err(err);
            }
        }
        if let Err(err) = self.teardown_handles_after_device_idle(ctx) {
            ctx.abandon_in_flight();
            return Err(err);
        }
        if destroy_ctx_after_idle {
            ctx.destroy_handles_after_idle();
        }
        if device_lost {
            return Err(vk_err("vkDeviceWaitIdle", vk::Result::ERROR_DEVICE_LOST));
        }
        Ok(())
    }
}

/// Thread-affine (`!Send + !Sync`) single-queue Vulkan WSI presenter bound to an external Win32
/// `HWND`.
pub struct VkSwapchainPresenter {
    ctx: VkHeadlessContext,
    core: WindowSwapchainCore,
    _not_send_or_sync: PhantomData<*const ()>,
}

impl fmt::Debug for VkSwapchainPresenter {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("VkSwapchainPresenter")
            .field("core", &self.core)
            .finish_non_exhaustive()
    }
}

impl VkSwapchainPresenter {
    /// Initializes a Vulkan 1.3 WSI presenter targeting `cfg.hwnd` over `VK_KHR_win32_surface`.
    ///
    /// Fails closed when `cfg.hwnd` is null/invalid, on non-Windows hosts, or if Vulkan 1.3
    /// baseline/validation requirements are not satisfied.
    pub fn new(cfg: &SwapchainPresentConfig) -> Res<Self> {
        let headless_cfg = VkHeadlessConfig {
            require_validation: cfg.require_validation,
            extra_instance_extensions: Vec::new(),
            extra_device_extensions: Vec::new(),
            device_name_filter: cfg.device_name_filter.clone(),
        };
        let ctx = VkHeadlessContext::new_for_external_win32_hwnd(&headless_cfg, cfg.hwnd)?;
        let core = match WindowSwapchainCore::new(&ctx, cfg.hwnd, cfg.display) {
            Ok(core) => core,
            Err(err) => {
                let _ = ctx.finish();
                return Err(err);
            }
        };
        Ok(Self {
            ctx,
            core,
            _not_send_or_sync: PhantomData,
        })
    }

    /// Uploads `src_rgba` (`src_w * src_h * 4` bytes) into persistent GPU staging/source storage,
    /// executes the configured [`DisplayConfig`] pass chain directly onto the swapchain image, and
    /// presents it.
    ///
    /// When `screenshot_out` is `Some(slot)`, captures the presented swapchain pixels on demand
    /// (zero readback overhead on normal frames) and stores them as canonical `RGBA8` in `*slot`.
    pub fn present_rgba8(
        &mut self,
        src_rgba: &[u8],
        src_w: u32,
        src_h: u32,
        screenshot_out: Option<&mut Option<PresentedScreenshot>>,
    ) -> Res<()> {
        self.core
            .present_rgba8_with_flip(&self.ctx, src_rgba, src_w, src_h, false, screenshot_out)
    }

    /// Re-presents the last uploaded GPU source frame without re-uploading CPU pixels when
    /// `force_repaint` is set, the window extent changed, a prior frame signaled
    /// `SUBOPTIMAL`/`OUT_OF_DATE`, or an on-demand screenshot was requested.
    ///
    /// Returns `Ok(true)` if a frame was presented, or `Ok(false)` when no source frame exists
    /// yet, the window is `0x0` (minimized), or no repaint was required.
    pub fn repaint_if_resized_or_requested(
        &mut self,
        force_repaint: bool,
        screenshot_out: Option<&mut Option<PresentedScreenshot>>,
    ) -> Res<bool> {
        self.core.repaint_if_resized_or_requested_with_flip(
            &self.ctx,
            force_repaint,
            false,
            screenshot_out,
        )
    }

    /// Returns a snapshot of cumulative presentation stats and negotiated WSI parameters.
    #[must_use]
    pub fn stats(&self) -> SwapchainPresentStats {
        self.core.stats()
    }

    #[cfg(all(test, windows))]
    #[must_use]
    pub(crate) fn validation_report(&self) -> crate::ValidationReport {
        self.ctx.validation_report()
    }

    #[cfg(all(test, windows))]
    #[must_use]
    pub(crate) const fn source_allocations(&self) -> u64 {
        self.core.source_allocations()
    }

    /// Drains all in-flight GPU work and destroys swapchain, views, retired swapchains, staging,
    /// executor, and Vulkan context cleanly without destroying the externally owned Win32 `HWND`.
    pub fn destroy(mut self) -> Res<()> {
        let teardown_res = self.teardown_handles();
        let validation_res = self.ctx.assert_no_validation_errors();
        teardown_res?;
        validation_res
    }

    fn teardown_handles(&mut self) -> Res<()> {
        self.core.teardown_handles(&mut self.ctx, true)
    }
}

impl Drop for VkSwapchainPresenter {
    fn drop(&mut self) {
        let _ = self.teardown_handles();
    }
}

#[cfg(test)]
mod tests {
    #[cfg(windows)]
    use viberden_gpu_core::PresentFilterMode;
    use viberden_session::DisplayConfig;
    #[cfg(windows)]
    use viberden_session::{PresentAaMode, VSyncMode};

    #[cfg(windows)]
    use super::PresentedScreenshot;
    use super::{
        SwapchainPresentConfig, VkSwapchainPresenter, external_crop_plan,
        swizzle_bgra8_to_rgba8_in_place,
    };
    use crate::VkBackendError;

    #[test]
    fn pure_bgra_to_rgba_swizzle_preserves_green_and_alpha_channels() {
        let mut buf = vec![10, 20, 30, 255, 40, 50, 60, 128];
        swizzle_bgra8_to_rgba8_in_place(&mut buf);
        assert_eq!(buf, vec![30, 20, 10, 255, 60, 50, 40, 128]);
    }

    #[test]
    fn null_hwnd_fails_closed_cleanly() {
        let cfg = SwapchainPresentConfig {
            hwnd: 0,
            require_validation: false,
            device_name_filter: None,
            display: DisplayConfig::default(),
        };
        let err = VkSwapchainPresenter::new(&cfg).unwrap_err();
        #[cfg(windows)]
        assert_eq!(
            err,
            VkBackendError::VulkanApi {
                op: "IsWindow",
                code: ash::vk::Result::ERROR_SURFACE_LOST_KHR.as_raw(),
            }
        );
        #[cfg(not(windows))]
        assert_eq!(
            err,
            VkBackendError::MissingBaselineFeature("VK_KHR_win32_surface")
        );
    }

    #[cfg(windows)]
    fn solid_rgba(w: u32, h: u32, rgba: [u8; 4]) -> Vec<u8> {
        let px_count = usize::try_from(w)
            .unwrap()
            .checked_mul(usize::try_from(h).unwrap())
            .unwrap();
        let mut out = Vec::with_capacity(px_count.checked_mul(4).unwrap());
        for _ in 0..px_count {
            out.extend_from_slice(&rgba);
        }
        out
    }

    #[cfg(windows)]
    #[test]
    fn live_win32_swapchain_presenter_validates_present_resize_screenshot_and_zero_vl_errors() {
        use crate::win32_headless::{ThreadDpiScope, Win32HiddenWindow};

        let _dpi = ThreadDpiScope::enter_per_monitor_v2();
        let win = Win32HiddenWindow::create().unwrap();
        win.resize(160, 120, 8192).unwrap();

        let cfg = SwapchainPresentConfig {
            hwnd: win.hwnd(),
            require_validation: true,
            device_name_filter: None,
            display: DisplayConfig {
                present_filter: PresentFilterMode::ScaleForce,
                present_aa: PresentAaMode::None,
                vsync: VSyncMode::Fifo,
                background_rgba: [0, 0, 0, 255],
                ..DisplayConfig::default()
            },
        };
        let mut presenter = VkSwapchainPresenter::new(&cfg).unwrap();
        assert_eq!(presenter.stats().last_extent, (160, 120));
        assert!(
            matches!(
                presenter.stats().swapchain_format,
                "R8G8B8A8_UNORM" | "B8G8R8A8_UNORM"
            ),
            "unexpected format: {}",
            presenter.stats().swapchain_format
        );

        // Frame 1 & Frame 2 at identical 64x64 dimensions reuse persistent staging + src image.
        let frame1 = solid_rgba(64, 64, [240, 32, 16, 255]);
        let frame2 = solid_rgba(64, 64, [24, 220, 48, 255]);
        presenter.present_rgba8(&frame1, 64, 64, None).unwrap();
        presenter.present_rgba8(&frame2, 64, 64, None).unwrap();
        assert_eq!(presenter.source_allocations(), 1);
        assert_eq!(presenter.stats().frames_presented, 2);

        // Frame 3 changes source dimensions (96x54), rebuilding cached staging once.
        let frame3 = solid_rgba(96, 54, [30, 80, 240, 255]);
        presenter.present_rgba8(&frame3, 96, 54, None).unwrap();
        assert_eq!(presenter.source_allocations(), 2);
        assert_eq!(presenter.stats().frames_presented, 3);

        // No-op repaint when window size did not change and no screenshot/force requested.
        assert!(
            !presenter
                .repaint_if_resized_or_requested(false, None)
                .unwrap()
        );

        // Resize external HWND and repaint from cached GPU source with on-demand screenshot.
        win.resize(256, 144, 8192).unwrap();
        let mut shot: Option<PresentedScreenshot> = None;
        let repainted = presenter
            .repaint_if_resized_or_requested(false, Some(&mut shot))
            .unwrap();
        assert!(repainted);
        assert_eq!(presenter.stats().last_extent, (256, 144));
        assert_eq!(presenter.stats().frames_presented, 4);
        assert_eq!(presenter.source_allocations(), 2);

        let captured = shot.expect("on-demand screenshot must be captured");
        assert_eq!(captured.width, 256);
        assert_eq!(captured.height, 144);
        assert_eq!(captured.rgba8.len(), 256 * 144 * 4);
        // Verify center pixel carries the blue-dominant frame3 color (canonical RGBA8, not BGRA8).
        let center_offset = (72 * 256 + 128) * 4;
        let center_px = &captured.rgba8[center_offset..center_offset + 4];
        assert!(
            center_px[2] > 200 && center_px[0] < 80,
            "expected canonical RGBA8 blue-dominant pixel at center, got {center_px:?}"
        );

        assert_eq!(presenter.validation_report().error_count, 0);
        presenter.destroy().unwrap();

        // External HWND must still be alive after presenter.destroy() and owned by the caller.
        assert_eq!(
            crate::win32_headless::query_hwnd_client_extent(win.hwnd()).unwrap(),
            (256, 144)
        );
        win.destroy();
    }

    #[cfg(windows)]
    #[test]
    fn pipelined_resident_presents_six_frames_with_zero_vl_errors() {
        use ash::vk;
        use viberden_gpu_core::PresentFilterMode;
        use viberden_session::{DisplayConfig, PresentAaMode, VSyncMode};

        use super::WindowSwapchainCore;
        use crate::context::{VkHeadlessConfig, VkHeadlessContext};
        use crate::present_passes::ScratchImage;
        use crate::win32_headless::{ThreadDpiScope, Win32HiddenWindow};

        let _dpi = ThreadDpiScope::enter_per_monitor_v2();
        let win = Win32HiddenWindow::create().unwrap();
        win.resize(160, 120, 8192).unwrap();

        let headless_cfg = VkHeadlessConfig {
            require_validation: true,
            extra_instance_extensions: Vec::new(),
            extra_device_extensions: Vec::new(),
            device_name_filter: None,
        };
        let mut ctx =
            VkHeadlessContext::new_for_external_win32_hwnd(&headless_cfg, win.hwnd()).unwrap();
        let display = DisplayConfig {
            present_filter: PresentFilterMode::Bilinear,
            present_aa: PresentAaMode::None,
            vsync: VSyncMode::Immediate,
            background_rgba: [0, 0, 0, 255],
            ..DisplayConfig::default()
        };
        let mut core = WindowSwapchainCore::new(&ctx, win.hwnd(), display).unwrap();
        let src = ScratchImage::create(
            &ctx,
            64,
            64,
            vk::Format::R8G8B8A8_UNORM,
            vk::ImageUsageFlags::TRANSFER_DST,
        )
        .unwrap();
        let mut src_layout = vk::ImageLayout::UNDEFINED;

        for _ in 0..6_u32 {
            core.present_external_image_view(
                &ctx,
                src.image,
                src.view,
                &mut src_layout,
                vk::Format::R8G8B8A8_UNORM,
                64,
                64,
                None,
                false,
                None,
            )
            .unwrap();
        }
        assert!(core.references_in_flight_image(src.image));
        core.wait_previous_submit(&ctx).unwrap();
        assert!(!core.references_in_flight_image(src.image));

        let stats = core.stats();
        assert_eq!(stats.frames_presented, 6);
        assert_eq!(stats.resident_vram_presents, 6);
        assert_eq!(stats.present_errors, 0);

        core.teardown_handles(&mut ctx, false).unwrap();
        if let Ok((_, dev)) = crate::resources::dev_handles(&ctx) {
            src.destroy(dev);
        }
        assert_eq!(ctx.validation_report().error_count, 0);
        ctx.finish().unwrap();
        win.destroy();
    }

    #[test]
    fn external_crop_plan_uses_raw_copy_for_srgb_sources() {
        use ash::vk;
        assert_eq!(
            external_crop_plan(vk::Format::R8G8B8A8_SRGB),
            (vk::Format::R8G8B8A8_UNORM, true)
        );
        assert_eq!(
            external_crop_plan(vk::Format::B8G8R8A8_SRGB),
            (vk::Format::B8G8R8A8_UNORM, true)
        );
        assert_eq!(
            external_crop_plan(vk::Format::R8G8B8A8_UNORM),
            (vk::Format::R8G8B8A8_UNORM, false)
        );
        assert_eq!(
            external_crop_plan(vk::Format::B8G8R8A8_UNORM),
            (vk::Format::R8G8B8A8_UNORM, false)
        );
        assert_eq!(
            external_crop_plan(vk::Format::A2B10G10R10_UNORM_PACK32),
            (vk::Format::R8G8B8A8_UNORM, false)
        );
    }
}
