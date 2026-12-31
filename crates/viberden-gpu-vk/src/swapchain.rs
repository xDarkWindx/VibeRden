//! Headless `VK_KHR_swapchain` surface negotiation and lifecycle (`VK_EXT_headless_surface` /
//! Windows `VK_KHR_win32_surface`, `unsafe-island`, `docs/architecture.md` §8.4).
//!
//! All handles (`ash::vk::*`) remain `pub(crate)`; every `unsafe` block holds at most one
//! operation with an explicit `// SAFETY:` invariant.

use std::collections::VecDeque;

use ash::vk;
use viberden_gpu_core::PixelFormat;
use viberden_session::VSyncMode;
use viberden_types::GpuFenceSeq;

use crate::context::VkHeadlessContext;
use crate::context_probe::vk_err;
use crate::resources::dev_handles;
use crate::{SwapchainHookPhase, SwapchainHookState, VkBackendError as E};

type Res<T> = Result<T, E>;

/// Maximum number of retired swapchains kept alive awaiting completion proof before failing closed.
pub(crate) const MAX_RETIRED_SWAPCHAINS: usize = 4;

/// Proof mechanism authorizing destruction of a retired swapchain without `vkQueueWaitIdle` (§5.3).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum RetirementProof {
    /// `VK_EXT_swapchain_maintenance1` present fences prove every submitted present finished once
    /// a subsequent queue timeline submission (`> retired_after_fence`) has also retired.
    PresentFences { retired_after_fence: GpuFenceSeq },
    /// Fallback without `VK_EXT_swapchain_maintenance1`: safe once the active successor swapchain
    /// re-acquires its first presented image with completed acquire fence on the same queue.
    SuccessorReacquire,
    /// No frame-path completion proof exists (present error, failed successor creation, or pending
    /// acquire fence); retained until an explicit §5.3 global drain.
    RequireGlobalDrain,
}

/// Retired `VK_KHR_swapchain` waiting for its completion proof before handle destruction.
pub(crate) struct RetiredSwapchain {
    pub(crate) swapchain: HeadlessSwapchain,
    pub(crate) proof: RetirementProof,
}

/// Outcome of negotiating a Vulkan present mode from a requested [`VSyncMode`].
///
/// Returned explicitly so callers always log fallback from the requested mode to `FIFO`
/// (nothing fails or degrades silently).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PresentModeSelection {
    /// Requested vertical-sync mode.
    pub requested: VSyncMode,
    /// Negotiated vertical-sync mode actually selected for the swapchain.
    pub actual: VSyncMode,
    /// Corresponding Vulkan `VkPresentModeKHR` (`pub(crate)` to keep `ash::vk` internal).
    pub(crate) vk_mode: vk::PresentModeKHR,
    /// `true` when `requested` was not supported by the surface and fell back to `FIFO`.
    pub fell_back: bool,
}

/// Maps a declarative [`VSyncMode`] to its canonical Vulkan [`vk::PresentModeKHR`].
#[must_use]
pub(crate) const fn vsync_mode_to_vk(mode: VSyncMode) -> vk::PresentModeKHR {
    match mode {
        VSyncMode::Fifo => vk::PresentModeKHR::FIFO,
        VSyncMode::FifoRelaxed => vk::PresentModeKHR::FIFO_RELAXED,
        VSyncMode::Mailbox => vk::PresentModeKHR::MAILBOX,
        VSyncMode::Immediate => vk::PresentModeKHR::IMMEDIATE,
    }
}

/// Negotiates a Vulkan present mode from `requested` against the surface's `supported` list,
/// falling back deterministically to `FIFO` when `requested` is unavailable.
pub(crate) fn negotiate_present_mode(
    requested: VSyncMode,
    supported: &[vk::PresentModeKHR],
) -> Res<PresentModeSelection> {
    let target = vsync_mode_to_vk(requested);
    if supported.contains(&target) {
        return Ok(PresentModeSelection {
            requested,
            actual: requested,
            vk_mode: target,
            fell_back: false,
        });
    }
    if supported.contains(&vk::PresentModeKHR::FIFO) {
        return Ok(PresentModeSelection {
            requested,
            actual: VSyncMode::Fifo,
            vk_mode: vk::PresentModeKHR::FIFO,
            fell_back: true,
        });
    }
    Err(E::MissingBaselineFeature("swapchain_fifo_present_mode"))
}

/// Purely negotiated `VkSwapchainCreateInfoKHR` parameters derived from surface queries.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct SwapchainSurfaceParams {
    pub(crate) format: vk::Format,
    pub(crate) color_space: vk::ColorSpaceKHR,
    pub(crate) min_image_count: u32,
    pub(crate) extent: vk::Extent2D,
    pub(crate) pre_transform: vk::SurfaceTransformFlagsKHR,
    pub(crate) composite_alpha: vk::CompositeAlphaFlagsKHR,
    pub(crate) present_mode: vk::PresentModeKHR,
    pub(crate) present_mode_selection: PresentModeSelection,
}

/// Purely negotiated parameters for a live window WSI swapchain rendered directly by
/// [`crate::PresentPassExecutor`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct WindowSwapchainParams {
    pub(crate) surface: SwapchainSurfaceParams,
    pub(crate) image_usage: vk::ImageUsageFlags,
    pub(crate) supports_transfer_src: bool,
    pub(crate) supports_transfer_dst: bool,
}

/// Canonical display name for a negotiated WSI swapchain [`vk::Format`].
#[must_use]
pub(crate) const fn vk_format_name(format: vk::Format) -> &'static str {
    match format {
        vk::Format::R8G8B8A8_UNORM => "R8G8B8A8_UNORM",
        vk::Format::B8G8R8A8_UNORM => "B8G8R8A8_UNORM",
        _ => "UNKNOWN",
    }
}

fn select_srgb_surface_format(
    formats: &[vk::SurfaceFormatKHR],
    logical_format: PixelFormat,
) -> Res<vk::SurfaceFormatKHR> {
    let find_srgb = |vk_fmt: vk::Format| {
        formats
            .iter()
            .find(|f| f.format == vk_fmt && f.color_space == vk::ColorSpaceKHR::SRGB_NONLINEAR)
            .copied()
    };
    find_srgb(vk::Format::R8G8B8A8_UNORM)
        .or_else(|| find_srgb(vk::Format::B8G8R8A8_UNORM))
        .ok_or(E::UnsupportedSwapchainFormat(logical_format))
}

fn select_min_image_count(caps: &vk::SurfaceCapabilitiesKHR) -> u32 {
    // Request 3 images when caps permit so `vkAcquireNextImageKHR` does not stall behind a
    // single in-flight/displayed frame in `IMMEDIATE`/`MAILBOX` presentation.
    let mut min_image_count = caps.min_image_count.max(3);
    if caps.max_image_count > 0 {
        min_image_count = min_image_count
            .min(caps.max_image_count)
            .max(caps.min_image_count);
    }
    min_image_count
}

fn select_pre_transform(caps: &vk::SurfaceCapabilitiesKHR) -> Res<vk::SurfaceTransformFlagsKHR> {
    if caps.current_transform.as_raw().is_power_of_two()
        && caps.supported_transforms.contains(caps.current_transform)
    {
        Ok(caps.current_transform)
    } else if caps
        .supported_transforms
        .contains(vk::SurfaceTransformFlagsKHR::IDENTITY)
    {
        Ok(vk::SurfaceTransformFlagsKHR::IDENTITY)
    } else {
        Err(E::MissingBaselineFeature("swapchain_pre_transform"))
    }
}

fn select_composite_alpha(caps: &vk::SurfaceCapabilitiesKHR) -> Res<vk::CompositeAlphaFlagsKHR> {
    [
        vk::CompositeAlphaFlagsKHR::OPAQUE,
        vk::CompositeAlphaFlagsKHR::PRE_MULTIPLIED,
        vk::CompositeAlphaFlagsKHR::POST_MULTIPLIED,
        vk::CompositeAlphaFlagsKHR::INHERIT,
    ]
    .into_iter()
    .find(|&flag| caps.supported_composite_alpha.contains(flag))
    .ok_or(E::MissingBaselineFeature("swapchain_composite_alpha"))
}

/// Validates live window swapchain parameters for direct [`crate::PresentPassExecutor`] rendering.
///
/// Prefers `(R8G8B8A8_UNORM, SRGB_NONLINEAR)` with fallback to `(B8G8R8A8_UNORM, SRGB_NONLINEAR)`,
/// requires `COLOR_ATTACHMENT`, requests `TRANSFER_DST` and `TRANSFER_SRC` whenever exposed by the
/// surface, clamps live extent against `min..=max`, and returns `Ok(None)` cleanly on `0x0` extent
/// (minimized/hidden window).
pub(crate) fn select_window_swapchain_params(
    caps: &vk::SurfaceCapabilitiesKHR,
    formats: &[vk::SurfaceFormatKHR],
    present_modes: &[vk::PresentModeKHR],
    queried_extent: (u32, u32),
    max_image_dimension_2d: u32,
    vsync: VSyncMode,
) -> Res<Option<WindowSwapchainParams>> {
    let (live_w, live_h) =
        if caps.current_extent.width != u32::MAX && caps.current_extent.height != u32::MAX {
            (caps.current_extent.width, caps.current_extent.height)
        } else {
            queried_extent
        };
    if live_w == 0 || live_h == 0 {
        return Ok(None);
    }
    let max_w = caps.max_image_extent.width.min(max_image_dimension_2d);
    let max_h = caps.max_image_extent.height.min(max_image_dimension_2d);
    if max_w == 0 || max_h == 0 {
        return Ok(None);
    }
    let min_w = caps.min_image_extent.width;
    let min_h = caps.min_image_extent.height;
    if min_w > max_w || min_h > max_h {
        return Err(E::InvalidSwapchainExtent {
            width: live_w,
            height: live_h,
        });
    }
    let width = live_w.clamp(min_w, max_w);
    let height = live_h.clamp(min_h, max_h);
    if !caps
        .supported_usage_flags
        .contains(vk::ImageUsageFlags::COLOR_ATTACHMENT)
    {
        return Err(E::MissingBaselineFeature("swapchain_color_attachment"));
    }
    let supports_transfer_dst = caps
        .supported_usage_flags
        .contains(vk::ImageUsageFlags::TRANSFER_DST);
    let supports_transfer_src = caps
        .supported_usage_flags
        .contains(vk::ImageUsageFlags::TRANSFER_SRC);
    let mut image_usage = vk::ImageUsageFlags::COLOR_ATTACHMENT;
    if supports_transfer_dst {
        image_usage |= vk::ImageUsageFlags::TRANSFER_DST;
    }
    if supports_transfer_src {
        image_usage |= vk::ImageUsageFlags::TRANSFER_SRC;
    }
    let surf_fmt = select_srgb_surface_format(formats, PixelFormat::Rgba8Unorm)?;
    let min_image_count = select_min_image_count(caps);
    let pre_transform = select_pre_transform(caps)?;
    let composite_alpha = select_composite_alpha(caps)?;
    let present_mode_selection = negotiate_present_mode(vsync, present_modes)?;
    Ok(Some(WindowSwapchainParams {
        surface: SwapchainSurfaceParams {
            format: surf_fmt.format,
            color_space: surf_fmt.color_space,
            min_image_count,
            extent: vk::Extent2D { width, height },
            pre_transform,
            composite_alpha,
            present_mode: present_mode_selection.vk_mode,
            present_mode_selection,
        },
        image_usage,
        supports_transfer_src,
        supports_transfer_dst,
    }))
}

/// Validates requested swapchain parameters against queried Vulkan surface capabilities/modes (`I6`).
///
/// Separates logical guest `PixelFormat::Rgba8Unorm` from the negotiated WSI pair: prefers
/// `(R8G8B8A8_UNORM, SRGB_NONLINEAR)`, falls back to `(B8G8R8A8_UNORM, SRGB_NONLINEAR)`, rejects
/// other color spaces, and requires only `TRANSFER_DST` usage on the surface.
#[cfg(test)]
pub(crate) fn select_swapchain_surface_params(
    caps: &vk::SurfaceCapabilitiesKHR,
    formats: &[vk::SurfaceFormatKHR],
    present_modes: &[vk::PresentModeKHR],
    width: u32,
    height: u32,
    format: PixelFormat,
    max_image_dimension_2d: u32,
) -> Res<SwapchainSurfaceParams> {
    select_swapchain_surface_params_with_vsync(
        caps,
        formats,
        present_modes,
        width,
        height,
        format,
        max_image_dimension_2d,
        VSyncMode::Fifo,
    )
}

/// Validates requested swapchain parameters with explicit [`VSyncMode`] present-mode negotiation.
#[expect(
    clippy::too_many_arguments,
    reason = "pure surface-query negotiation helper taking queried Vulkan surface properties directly"
)]
pub(crate) fn select_swapchain_surface_params_with_vsync(
    caps: &vk::SurfaceCapabilitiesKHR,
    formats: &[vk::SurfaceFormatKHR],
    present_modes: &[vk::PresentModeKHR],
    width: u32,
    height: u32,
    format: PixelFormat,
    max_image_dimension_2d: u32,
    vsync: VSyncMode,
) -> Res<SwapchainSurfaceParams> {
    if width == 0 || height == 0 {
        return Err(E::InvalidSwapchainExtent { width, height });
    }
    if format != PixelFormat::Rgba8Unorm {
        return Err(E::UnsupportedSwapchainFormat(format));
    }
    let surf_fmt = select_srgb_surface_format(formats, format)?;
    if !caps
        .supported_usage_flags
        .contains(vk::ImageUsageFlags::TRANSFER_DST)
    {
        return Err(E::MissingBaselineFeature("swapchain_transfer_dst"));
    }
    let max_w = caps.max_image_extent.width.min(max_image_dimension_2d);
    let max_h = caps.max_image_extent.height.min(max_image_dimension_2d);
    let extent_ok = width >= caps.min_image_extent.width
        && width <= max_w
        && height >= caps.min_image_extent.height
        && height <= max_h;
    if !extent_ok {
        return Err(E::InvalidSwapchainExtent { width, height });
    }
    let min_image_count = select_min_image_count(caps);
    let pre_transform = select_pre_transform(caps)?;
    let composite_alpha = select_composite_alpha(caps)?;
    let present_mode_selection = negotiate_present_mode(vsync, present_modes)?;
    Ok(SwapchainSurfaceParams {
        format: surf_fmt.format,
        color_space: surf_fmt.color_space,
        min_image_count,
        extent: vk::Extent2D { width, height },
        pre_transform,
        composite_alpha,
        present_mode: present_mode_selection.vk_mode,
        present_mode_selection,
    })
}

/// Validates physical-device optimal-tiling format features required by the selected present op (`I6`).
pub(crate) fn validate_present_format_features(
    use_copy: bool,
    needs_crop_aux: bool,
    filter: vk::Filter,
    guest_optimal: vk::FormatFeatureFlags,
    dst_optimal: vk::FormatFeatureFlags,
) -> Res<()> {
    use vk::FormatFeatureFlags as Ff;

    if !guest_optimal.contains(Ff::TRANSFER_SRC) {
        return Err(E::MissingBaselineFeature("guest_format_transfer_src"));
    }
    if !dst_optimal.contains(Ff::TRANSFER_DST) || !dst_optimal.contains(Ff::TRANSFER_SRC) {
        return Err(E::MissingBaselineFeature("present_format_transfer"));
    }
    if !use_copy {
        if !guest_optimal.contains(Ff::BLIT_SRC) {
            return Err(E::MissingBaselineFeature("guest_format_blit_src"));
        }
        if !dst_optimal.contains(Ff::BLIT_DST) {
            return Err(E::MissingBaselineFeature("present_format_blit_dst"));
        }
        if filter == vk::Filter::LINEAR && !guest_optimal.contains(Ff::SAMPLED_IMAGE_FILTER_LINEAR)
        {
            return Err(E::MissingBaselineFeature("guest_format_linear_filter"));
        }
        if needs_crop_aux && !guest_optimal.contains(Ff::TRANSFER_DST) {
            return Err(E::MissingBaselineFeature("guest_format_transfer_dst"));
        }
    }
    Ok(())
}

/// Active `VK_KHR_swapchain` over `VK_EXT_headless_surface` with per-image present sync handles.
pub(crate) struct HeadlessSwapchain {
    pub(crate) loader: ash::khr::swapchain::Device,
    pub(crate) swapchain: vk::SwapchainKHR,
    pub(crate) images: Vec<vk::Image>,
    pub(crate) image_views: Vec<vk::ImageView>,
    pub(crate) render_finished: Vec<vk::Semaphore>,
    pub(crate) present_fences: Vec<vk::Fence>,
    pub(crate) present_fence_pending: Vec<bool>,
    pub(crate) acquire_fence: vk::Fence,
    pub(crate) acquire_fence_in_flight: bool,
    pub(crate) has_presented: bool,
    pub(crate) last_presented_fence: GpuFenceSeq,
    pub(crate) first_presented_image: Option<u32>,
    pub(crate) width: u32,
    pub(crate) height: u32,
    pub(crate) format: PixelFormat,
    pub(crate) vk_format: vk::Format,
    pub(crate) image_usage: vk::ImageUsageFlags,
    pub(crate) present_mode_selection: PresentModeSelection,
}

impl HeadlessSwapchain {
    #[must_use]
    pub(crate) const fn supports_transfer_src(&self) -> bool {
        self.image_usage.contains(vk::ImageUsageFlags::TRANSFER_SRC)
    }

    #[must_use]
    pub(crate) const fn supports_transfer_dst(&self) -> bool {
        self.image_usage.contains(vk::ImageUsageFlags::TRANSFER_DST)
    }

    /// Returns the negotiated `VkPresentModeKHR` selection (requested, actual, fallback flag).
    #[cfg(test)]
    #[must_use]
    pub(crate) const fn present_mode_selection(&self) -> PresentModeSelection {
        self.present_mode_selection
    }
    fn destroy_handles(self, dev: &ash::Device) {
        for view in self.image_views {
            // SAFETY: Caller proved all rendering referencing `view` completed (or device idle/lost);
            // views must be destroyed strictly before `vkDestroySwapchainKHR`.
            unsafe { dev.destroy_image_view(view, None) };
        }
        if self.acquire_fence != vk::Fence::null() {
            // SAFETY: Caller proved all presentations/acquires completed (or device idle/lost).
            unsafe { dev.destroy_fence(self.acquire_fence, None) };
        }
        for fence in self.present_fences {
            // SAFETY: Caller proved all present fences signaled (or device idle/lost).
            unsafe { dev.destroy_fence(fence, None) };
        }
        for sem in self.render_finished {
            // SAFETY: Caller proved all waits on `render_finished` completed (or device idle/lost).
            unsafe { dev.destroy_semaphore(sem, None) };
        }
        // SAFETY: Caller proved swapchain retirement completed (or device idle/lost).
        unsafe { self.loader.destroy_swapchain(self.swapchain, None) };
    }

    /// Destroys swapchain handles after the caller already confirmed `vkDeviceWaitIdle`
    /// returned `Completed` or `DeviceLost`.
    pub(crate) fn destroy_after_device_idle(self, dev: &ash::Device) {
        self.destroy_handles(dev);
    }

    /// Destroys a swapchain immediately only if no present was ever submitted and no acquire fence
    /// is in flight; otherwise returns `Some(self)` untouched for proof-based retirement.
    pub(crate) fn destroy_if_unused(self, dev: &ash::Device) -> Option<Self> {
        if self.has_presented || self.acquire_fence_in_flight {
            return Some(self);
        }
        self.destroy_handles(dev);
        None
    }

    const PRESENT_FENCE_WAIT_TIMEOUT_NS: u64 = 2_000_000_000;

    /// Returns the pending present fence for `idx` if a prior `vkQueuePresentKHR` used it.
    #[must_use]
    pub(crate) fn pending_present_fence(&self, idx: usize) -> Option<vk::Fence> {
        let &true = self.present_fence_pending.get(idx)? else {
            return None;
        };
        self.present_fences.get(idx).copied()
    }

    /// Waits on and resets the per-image present fence (when `VK_EXT_swapchain_maintenance1` is
    /// active and that image index had a pending present fence) before reusing its sync handles.
    pub(crate) fn wait_and_reset_present_fence(
        &mut self,
        dev: &ash::Device,
        idx: usize,
    ) -> Res<()> {
        let Some(fence) = self.pending_present_fence(idx) else {
            return Ok(());
        };
        // SAFETY: `fence` was passed to a prior successful `vkQueuePresentKHR` on `dev`.
        unsafe { dev.wait_for_fences(&[fence], true, Self::PRESENT_FENCE_WAIT_TIMEOUT_NS) }
            .map_err(|e| vk_err("vkWaitForFences", e))?;
        // SAFETY: `fence` is signaled and idle immediately after `vkWaitForFences`.
        unsafe { dev.reset_fences(&[fence]) }.map_err(|e| vk_err("vkResetFences", e))?;
        if let Some(pending) = self.present_fence_pending.get_mut(idx) {
            *pending = false;
        }
        Ok(())
    }

    /// Returns `true` when `img_idx` re-acquires the first image previously presented on this
    /// swapchain (fallback retirement proof when `VK_EXT_swapchain_maintenance1` is absent).
    #[must_use]
    pub(crate) fn on_image_acquired(&self, img_idx: u32) -> bool {
        self.first_presented_image == Some(img_idx)
    }

    /// Records a successful `vkQueuePresentKHR` for `img_idx` after `fence_seq`.
    pub(crate) fn on_present_succeeded(
        &mut self,
        img_idx: u32,
        idx: usize,
        used_present_fence: bool,
        fence_seq: GpuFenceSeq,
    ) {
        self.has_presented = true;
        self.last_presented_fence = fence_seq;
        let _ = self.first_presented_image.get_or_insert(img_idx);
        if used_present_fence && let Some(pending) = self.present_fence_pending.get_mut(idx) {
            *pending = true;
        }
    }

    /// Non-blocking poll (`timeout_ns == 0`) or bounded wait (`timeout_ns > 0`) on every pending
    /// `VK_EXT_swapchain_maintenance1` present fence. Returns `Ok(true)` iff all pending present
    /// fences have signaled.
    pub(crate) fn poll_or_wait_present_fences_complete(
        &mut self,
        dev: &ash::Device,
        timeout_ns: u64,
    ) -> Res<bool> {
        for (&fence, pending) in self
            .present_fences
            .iter()
            .zip(self.present_fence_pending.iter_mut())
        {
            if !*pending {
                continue;
            }
            // SAFETY: `fence` belongs to `dev` and was associated with a submitted presentation.
            match unsafe { dev.wait_for_fences(&[fence], true, timeout_ns) } {
                Ok(()) => *pending = false,
                Err(vk::Result::TIMEOUT) => {}
                Err(e) => return Err(vk_err("vkWaitForFences", e)),
            }
        }
        Ok(!self.present_fence_pending.iter().any(|&p| p))
    }

    /// Non-blocking poll of every pending `VK_EXT_swapchain_maintenance1` present fence.
    /// Returns `Ok(true)` iff all pending present fences have signaled.
    pub(crate) fn poll_present_fences_complete(&mut self, dev: &ash::Device) -> Res<bool> {
        self.poll_or_wait_present_fences_complete(dev, 0)
    }

    /// Bounded wait on pending `VK_EXT_swapchain_maintenance1` present fences (zero
    /// `vkQueueWaitIdle`/`vkDeviceWaitIdle`, §5.3) used only when the retired swapchain cap is hit
    /// on rapid resize sequences while an async compositor (e.g. Windows DWM) is still retiring.
    pub(crate) fn wait_present_fences_complete(&mut self, dev: &ash::Device) -> Res<bool> {
        self.poll_or_wait_present_fences_complete(dev, Self::PRESENT_FENCE_WAIT_TIMEOUT_NS)
    }
}

/// Non-blocking reap of retired swapchains whose completion proof is satisfied (zero `vkQueueWaitIdle`).
pub(crate) fn reap_retired_swapchains(
    dev: &ash::Device,
    retired: &mut VecDeque<RetiredSwapchain>,
    successor_reacquired: bool,
    completed_fence: GpuFenceSeq,
) -> Res<usize> {
    let mut reaped = 0_usize;
    let count = retired.len();
    for _ in 0..count {
        let Some(mut entry) = retired.pop_front() else {
            break;
        };
        let ready = match entry.proof {
            RetirementProof::PresentFences {
                retired_after_fence,
            } => {
                if completed_fence <= retired_after_fence {
                    false
                } else {
                    match entry.swapchain.poll_present_fences_complete(dev) {
                        Ok(done) => done,
                        Err(err) => {
                            retired.push_front(entry);
                            return Err(err);
                        }
                    }
                }
            }
            RetirementProof::SuccessorReacquire => successor_reacquired,
            RetirementProof::RequireGlobalDrain => false,
        };
        if ready {
            entry.swapchain.destroy_handles(dev);
            reaped = reaped.saturating_add(1);
        } else {
            retired.push_back(entry);
        }
    }
    Ok(reaped)
}

/// Performs a bounded named `vkWaitForFences` on the oldest retired `PresentFences` swapchain
/// whose submission fence has already retired (`completed_fence > retired_after_fence`), reaping
/// it if signaled so rapid resizes under async compositors (DWM) do not spuriously hit the cap.
pub(crate) fn try_wait_reap_oldest_present_fences(
    dev: &ash::Device,
    retired: &mut VecDeque<RetiredSwapchain>,
    completed_fence: GpuFenceSeq,
) -> Res<bool> {
    let candidate_idx = retired.iter().position(|entry| {
        matches!(
            entry.proof,
            RetirementProof::PresentFences {
                retired_after_fence,
            } if completed_fence > retired_after_fence
        )
    });
    let Some(idx) = candidate_idx else {
        return Ok(false);
    };
    let Some(mut entry) = retired.remove(idx) else {
        return Ok(false);
    };
    match entry.swapchain.wait_present_fences_complete(dev) {
        Ok(true) => {
            entry.swapchain.destroy_handles(dev);
            Ok(true)
        }
        Ok(false) => {
            retired.insert(idx, entry);
            Ok(false)
        }
        Err(err) => {
            retired.insert(idx, entry);
            Err(err)
        }
    }
}

fn destroy_sync_handles(
    dev: &ash::Device,
    sems: Vec<vk::Semaphore>,
    acquire_fence: Option<vk::Fence>,
    present_fences: Vec<vk::Fence>,
) {
    if let Some(f) = acquire_fence {
        // SAFETY: Cleanup of freshly created unused acquire fence on `dev`.
        unsafe { dev.destroy_fence(f, None) };
    }
    for f in present_fences {
        // SAFETY: Cleanup of freshly created unused present fence on `dev`.
        unsafe { dev.destroy_fence(f, None) };
    }
    for s in sems {
        // SAFETY: Cleanup of freshly created unused semaphore on `dev`.
        unsafe { dev.destroy_semaphore(s, None) };
    }
}

fn alloc_swapchain_sync(
    dev: &ash::Device,
    image_count: usize,
    allocate_present_fences: bool,
) -> Res<(Vec<vk::Semaphore>, vk::Fence, Vec<vk::Fence>)> {
    let mut sems = Vec::with_capacity(image_count);
    let sem_info = vk::SemaphoreCreateInfo::default();
    for _ in 0..image_count {
        // SAFETY: `dev` is a live logical device; creates one binary semaphore per image.
        match unsafe { dev.create_semaphore(&sem_info, None) } {
            Ok(s) => sems.push(s),
            Err(e) => {
                destroy_sync_handles(dev, sems, None, Vec::new());
                return Err(vk_err("vkCreateSemaphore", e));
            }
        }
    }
    // SAFETY: `dev` is a live logical device; creates unsignaled acquire fence.
    let fence = match unsafe { dev.create_fence(&vk::FenceCreateInfo::default(), None) } {
        Ok(f) => f,
        Err(e) => {
            destroy_sync_handles(dev, sems, None, Vec::new());
            return Err(vk_err("vkCreateFence", e));
        }
    };
    let mut present_fences = Vec::new();
    if allocate_present_fences {
        present_fences.reserve(image_count);
        for _ in 0..image_count {
            // SAFETY: `dev` is a live logical device; creates one unsignaled present fence per image.
            match unsafe { dev.create_fence(&vk::FenceCreateInfo::default(), None) } {
                Ok(f) => present_fences.push(f),
                Err(e) => {
                    destroy_sync_handles(dev, sems, Some(fence), present_fences);
                    return Err(vk_err("vkCreateFence", e));
                }
            }
        }
    }
    Ok((sems, fence, present_fences))
}

fn query_surface_params(
    h: &crate::context::VkContextHandles,
    width: u32,
    height: u32,
    format: PixelFormat,
    max_image_dimension_2d: u32,
    vsync: VSyncMode,
) -> Res<SwapchainSurfaceParams> {
    // SAFETY: `h.surface_loader`, `h.physical_device`, and `h.surface` belong to live `h.instance`.
    let caps = unsafe {
        h.surface_loader
            .get_physical_device_surface_capabilities(h.physical_device, h.surface)
    }
    .map_err(|e| vk_err("vkGetPhysicalDeviceSurfaceCapabilitiesKHR", e))?;
    // SAFETY: `h.surface_loader`, `h.physical_device`, and `h.surface` belong to live `h.instance`.
    let fmts = unsafe {
        h.surface_loader
            .get_physical_device_surface_formats(h.physical_device, h.surface)
    }
    .map_err(|e| vk_err("vkGetPhysicalDeviceSurfaceFormatsKHR", e))?;
    // SAFETY: `h.surface_loader`, `h.physical_device`, and `h.surface` belong to live `h.instance`.
    let modes = unsafe {
        h.surface_loader
            .get_physical_device_surface_present_modes(h.physical_device, h.surface)
    }
    .map_err(|e| vk_err("vkGetPhysicalDeviceSurfacePresentModesKHR", e))?;
    select_swapchain_surface_params_with_vsync(
        &caps,
        &fmts,
        &modes,
        width,
        height,
        format,
        max_image_dimension_2d,
        vsync,
    )
}

pub(crate) const fn select_retirement_proof(
    acquire_fence_in_flight: bool,
    has_successor: bool,
    maint1_enabled: bool,
    last_presented_fence: GpuFenceSeq,
) -> RetirementProof {
    if acquire_fence_in_flight {
        RetirementProof::RequireGlobalDrain
    } else if maint1_enabled {
        RetirementProof::PresentFences {
            retired_after_fence: last_presented_fence,
        }
    } else if has_successor {
        RetirementProof::SuccessorReacquire
    } else {
        RetirementProof::RequireGlobalDrain
    }
}

pub(crate) fn retire_old_swapchain(
    dev: &ash::Device,
    old: Option<HeadlessSwapchain>,
    retired: &mut VecDeque<RetiredSwapchain>,
    has_successor: bool,
    maint1_enabled: bool,
) {
    let Some(old_sc) = old else {
        return;
    };
    let Some(old_sc) = old_sc.destroy_if_unused(dev) else {
        return;
    };
    let proof = select_retirement_proof(
        old_sc.acquire_fence_in_flight,
        has_successor,
        maint1_enabled,
        old_sc.last_presented_fence,
    );
    retired.push_back(RetiredSwapchain {
        swapchain: old_sc,
        proof,
    });
}

pub(crate) fn query_window_surface_params(
    h: &crate::context::VkContextHandles,
    queried_extent: (u32, u32),
    max_image_dimension_2d: u32,
    vsync: VSyncMode,
) -> Res<Option<WindowSwapchainParams>> {
    let _dpi = h.enter_surface_dpi_scope();
    // SAFETY: `h.surface_loader`, `h.physical_device`, and `h.surface` belong to live `h.instance`.
    let caps = unsafe {
        h.surface_loader
            .get_physical_device_surface_capabilities(h.physical_device, h.surface)
    }
    .map_err(|e| vk_err("vkGetPhysicalDeviceSurfaceCapabilitiesKHR", e))?;
    // SAFETY: `h.surface_loader`, `h.physical_device`, and `h.surface` belong to live `h.instance`.
    let fmts = unsafe {
        h.surface_loader
            .get_physical_device_surface_formats(h.physical_device, h.surface)
    }
    .map_err(|e| vk_err("vkGetPhysicalDeviceSurfaceFormatsKHR", e))?;
    // SAFETY: `h.surface_loader`, `h.physical_device`, and `h.surface` belong to live `h.instance`.
    let modes = unsafe {
        h.surface_loader
            .get_physical_device_surface_present_modes(h.physical_device, h.surface)
    }
    .map_err(|e| vk_err("vkGetPhysicalDeviceSurfacePresentModesKHR", e))?;
    select_window_swapchain_params(
        &caps,
        &fmts,
        &modes,
        queried_extent,
        max_image_dimension_2d,
        vsync,
    )
}

fn create_swapchain_image_views(
    dev: &ash::Device,
    images: &[vk::Image],
    format: vk::Format,
) -> Res<Vec<vk::ImageView>> {
    let subresource_range = vk::ImageSubresourceRange {
        aspect_mask: vk::ImageAspectFlags::COLOR,
        base_mip_level: 0,
        level_count: 1,
        base_array_layer: 0,
        layer_count: 1,
    };
    let mut views = Vec::with_capacity(images.len());
    for &image in images {
        let info = vk::ImageViewCreateInfo::default()
            .image(image)
            .view_type(vk::ImageViewType::TYPE_2D)
            .format(format)
            .subresource_range(subresource_range);
        // SAFETY: `image` is a live swapchain image on `dev` with matching `format`.
        match unsafe { dev.create_image_view(&info, None) } {
            Ok(view) => views.push(view),
            Err(e) => {
                for created in views {
                    // SAFETY: Rollback of freshly created unused swapchain image view on error.
                    unsafe { dev.destroy_image_view(created, None) };
                }
                return Err(vk_err("vkCreateImageView", e));
            }
        }
    }
    Ok(views)
}

#[expect(
    clippy::too_many_arguments,
    reason = "internal swapchain constructor shared by headless transfer and direct window color-attachment paths"
)]
fn create_swapchain_with_usage(
    h: &crate::context::VkContextHandles,
    dev: &ash::Device,
    p: SwapchainSurfaceParams,
    format: PixelFormat,
    image_usage: vk::ImageUsageFlags,
    create_views: bool,
    old_handle: vk::SwapchainKHR,
    maint1: bool,
) -> Res<HeadlessSwapchain> {
    #[cfg(target_os = "android")]
    if crate::driver_file::driver_file().is_some() {
        return Err(E::MissingBaselineFeature("VK_KHR_swapchain"));
    }
    let loader = ash::khr::swapchain::Device::new(&h.instance, dev);
    let sc_info = vk::SwapchainCreateInfoKHR::default()
        .surface(h.surface)
        .min_image_count(p.min_image_count)
        .image_format(p.format)
        .image_color_space(p.color_space)
        .image_extent(p.extent)
        .image_array_layers(1)
        .image_usage(image_usage)
        .image_sharing_mode(vk::SharingMode::EXCLUSIVE)
        .pre_transform(p.pre_transform)
        .composite_alpha(p.composite_alpha)
        .present_mode(p.present_mode)
        .clipped(true)
        .old_swapchain(old_handle);
    // SAFETY: `dev` and `h.surface` are live, surface params passed negotiation, and `oldSwapchain`
    // is retired via proof-tracked retention rather than frame-path `vkQueueWaitIdle`.
    let swapchain = unsafe { loader.create_swapchain(&sc_info, None) }
        .map_err(|e| vk_err("vkCreateSwapchainKHR", e))?;
    // SAFETY: `swapchain` is a live handle created on `dev` via `loader`.
    let images = match unsafe { loader.get_swapchain_images(swapchain) }.and_then(|imgs| {
        if imgs.is_empty() {
            Err(vk::Result::ERROR_INITIALIZATION_FAILED)
        } else {
            Ok(imgs)
        }
    }) {
        Ok(imgs) => imgs,
        Err(e) => {
            // SAFETY: Cleanup of newly created swapchain on `dev` after image query failure.
            unsafe { loader.destroy_swapchain(swapchain, None) };
            return Err(vk_err("vkGetSwapchainImagesKHR", e));
        }
    };
    let image_views = if create_views {
        match create_swapchain_image_views(dev, &images, p.format) {
            Ok(views) => views,
            Err(e) => {
                // SAFETY: Cleanup of newly created swapchain on `dev` after view creation failure.
                unsafe { loader.destroy_swapchain(swapchain, None) };
                return Err(e);
            }
        }
    } else {
        Vec::new()
    };
    let (render_finished, acquire_fence, present_fences) =
        match alloc_swapchain_sync(dev, images.len(), maint1) {
            Ok(sync) => sync,
            Err(e) => {
                for view in image_views {
                    // SAFETY: Cleanup of newly created unused swapchain image view after sync failure.
                    unsafe { dev.destroy_image_view(view, None) };
                }
                // SAFETY: Cleanup of newly created swapchain on `dev` after sync allocation failure.
                unsafe { loader.destroy_swapchain(swapchain, None) };
                return Err(e);
            }
        };
    let present_fence_pending = vec![false; present_fences.len()];
    Ok(HeadlessSwapchain {
        loader,
        swapchain,
        images,
        image_views,
        render_finished,
        present_fences,
        present_fence_pending,
        acquire_fence,
        acquire_fence_in_flight: false,
        has_presented: false,
        last_presented_fence: GpuFenceSeq::ZERO,
        first_presented_image: None,
        width: p.extent.width,
        height: p.extent.height,
        format,
        vk_format: p.format,
        image_usage,
        present_mode_selection: p.present_mode_selection,
    })
}

pub(crate) fn create_window_swapchain(
    h: &crate::context::VkContextHandles,
    dev: &ash::Device,
    params: WindowSwapchainParams,
    old_handle: vk::SwapchainKHR,
    maint1: bool,
) -> Res<HeadlessSwapchain> {
    let _dpi = h.enter_surface_dpi_scope();
    create_swapchain_with_usage(
        h,
        dev,
        params.surface,
        PixelFormat::Rgba8Unorm,
        params.image_usage,
        true,
        old_handle,
        maint1,
    )
}

fn create_headless_swapchain(
    h: &crate::context::VkContextHandles,
    dev: &ash::Device,
    p: SwapchainSurfaceParams,
    format: PixelFormat,
    old_handle: vk::SwapchainKHR,
    maint1: bool,
) -> Res<HeadlessSwapchain> {
    create_swapchain_with_usage(
        h,
        dev,
        p,
        format,
        vk::ImageUsageFlags::TRANSFER_DST,
        false,
        old_handle,
        maint1,
    )
}

fn validate_swapchain_request_prelim(
    width: u32,
    height: u32,
    format: PixelFormat,
    max_image_dimension_2d: u32,
) -> Res<()> {
    if width == 0 || height == 0 {
        return Err(E::InvalidSwapchainExtent { width, height });
    }
    if format != PixelFormat::Rgba8Unorm {
        return Err(E::UnsupportedSwapchainFormat(format));
    }
    if width > max_image_dimension_2d || height > max_image_dimension_2d {
        return Err(E::InvalidSwapchainExtent { width, height });
    }
    Ok(())
}

/// Ensures `slot` holds an active swapchain matching `(width, height, format)` atomically with `hook`,
/// retiring any prior swapchain under bounded completion proofs without calling `vkQueueWaitIdle`.
#[expect(
    clippy::too_many_arguments,
    reason = "internal swapchain transition helper keeps explicit mutable state without hidden globals"
)]
pub(crate) fn ensure_swapchain(
    ctx: &VkHeadlessContext,
    slot: &mut Option<HeadlessSwapchain>,
    retired: &mut VecDeque<RetiredSwapchain>,
    hook: &mut SwapchainHookState,
    completed_fence: GpuFenceSeq,
    width: u32,
    height: u32,
    format: PixelFormat,
) -> Res<()> {
    let _ = ensure_swapchain_with_vsync(
        ctx,
        slot,
        retired,
        hook,
        completed_fence,
        width,
        height,
        format,
        VSyncMode::Fifo,
    )?;
    Ok(())
}

/// Ensures `slot` holds an active swapchain matching `(width, height, format, vsync)` atomically
/// with `hook` and returns the negotiated [`PresentModeSelection`] (`26A2 [D4]`).
#[expect(
    clippy::too_many_arguments,
    reason = "internal swapchain transition helper keeps explicit mutable state without hidden globals"
)]
pub(crate) fn ensure_swapchain_with_vsync(
    ctx: &VkHeadlessContext,
    slot: &mut Option<HeadlessSwapchain>,
    retired: &mut VecDeque<RetiredSwapchain>,
    hook: &mut SwapchainHookState,
    completed_fence: GpuFenceSeq,
    width: u32,
    height: u32,
    format: PixelFormat,
    vsync: VSyncMode,
) -> Res<PresentModeSelection> {
    let expected_phase = SwapchainHookPhase::Active {
        format,
        width,
        height,
    };
    if hook.phase() == expected_phase
        && let Some(active) = slot.as_ref()
        && (
            active.width,
            active.height,
            active.format,
            active.present_mode_selection.requested,
        ) == (width, height, format, vsync)
    {
        return Ok(active.present_mode_selection);
    }
    let (h, dev) = dev_handles(ctx)?;
    let max_dim = ctx.policy().caps.max_image_dimension_2d;
    validate_swapchain_request_prelim(width, height, format, max_dim)?;

    let mut next_hook = *hook;
    let had_old = slot.is_some();
    if had_old {
        next_hook.suspend();
        next_hook.begin_resize(format, width, height, false)?;
    } else {
        next_hook.create(format, width, height, false)?;
    }

    let old_needs_retirement = slot
        .as_ref()
        .is_some_and(|s| s.has_presented || s.acquire_fence_in_flight);
    if old_needs_retirement && retired.len() >= MAX_RETIRED_SWAPCHAINS {
        let _ = try_wait_reap_oldest_present_fences(dev, retired, completed_fence)?;
        if retired.len() >= MAX_RETIRED_SWAPCHAINS {
            return Err(E::SwapchainStateViolation(
                "retired_swapchain_limit_exceeded",
            ));
        }
    }

    // Hold Per-Monitor-V2 DPI scope across HWND resize, capability query, and swapchain creation
    // so Windows Vulkan ICDs calling `GetClientRect` observe exact 1:1 physical pixels.
    let _dpi = h.enter_surface_dpi_scope();
    h.prepare_surface_extent(width, height, max_dim)?;
    let p = match query_surface_params(h, width, height, format, max_dim, vsync) {
        Ok(params) => params,
        Err(err) => {
            if let Some(active) = slot.as_ref() {
                let _ = h.prepare_surface_extent(active.width, active.height, max_dim);
            }
            return Err(err);
        }
    };

    let selection = p.present_mode_selection;
    let old = slot.take();
    let old_handle = old
        .as_ref()
        .map_or(vk::SwapchainKHR::null(), |o| o.swapchain);
    let maint1 = ctx.swapchain_maintenance1_enabled();
    match create_headless_swapchain(h, dev, p, format, old_handle, maint1) {
        Ok(created) => {
            retire_old_swapchain(dev, old, retired, true, maint1);
            *hook = next_hook;
            *slot = Some(created);
            Ok(selection)
        }
        Err(e) => {
            retire_old_swapchain(dev, old, retired, false, maint1);
            if had_old {
                hook.suspend();
            }
            Err(e)
        }
    }
}

#[cfg(test)]
mod tests {
    use std::collections::VecDeque;
    use std::ops::BitOr;

    use ash::vk;
    use viberden_gpu_core::PixelFormat;

    use super::{
        HeadlessSwapchain, MAX_RETIRED_SWAPCHAINS, RetiredSwapchain, RetirementProof,
        SwapchainSurfaceParams, ensure_swapchain, reap_retired_swapchains,
        select_swapchain_surface_params, validate_present_format_features,
        validate_swapchain_request_prelim,
    };
    use crate::resources::dev_handles;
    use crate::{
        SwapchainHookPhase, SwapchainHookState, VkBackendError, VkHeadlessConfig, VkHeadlessContext,
    };

    #[test]
    fn pure_validate_swapchain_request_prelim_enforces_extent_and_format_bounds() {
        assert_eq!(
            validate_swapchain_request_prelim(1, 1, PixelFormat::Rgba8Unorm, 8192),
            Ok(())
        );
        assert_eq!(
            validate_swapchain_request_prelim(8192, 64, PixelFormat::Rgba8Unorm, 8192),
            Ok(())
        );
        assert_eq!(
            validate_swapchain_request_prelim(64, 8192, PixelFormat::Rgba8Unorm, 8192),
            Ok(())
        );
        for (w, h) in [(0, 64), (64, 0), (8193, 64), (64, 8193)] {
            assert_eq!(
                validate_swapchain_request_prelim(w, h, PixelFormat::Rgba8Unorm, 8192),
                Err(VkBackendError::InvalidSwapchainExtent {
                    width: w,
                    height: h
                })
            );
        }
        assert_eq!(
            validate_swapchain_request_prelim(64, 64, PixelFormat::Bgra8Unorm, 8192),
            Err(VkBackendError::UnsupportedSwapchainFormat(
                PixelFormat::Bgra8Unorm
            ))
        );
    }

    fn val_ctx() -> VkHeadlessContext {
        VkHeadlessContext::new(&VkHeadlessConfig {
            require_validation: true,
            extra_instance_extensions: Vec::new(),
            extra_device_extensions: Vec::new(),
            device_name_filter: None,
        })
        .unwrap()
    }

    fn base_caps() -> vk::SurfaceCapabilitiesKHR {
        vk::SurfaceCapabilitiesKHR {
            min_image_count: 1,
            max_image_count: 4,
            current_extent: vk::Extent2D {
                width: u32::MAX,
                height: u32::MAX,
            },
            min_image_extent: vk::Extent2D {
                width: 1,
                height: 1,
            },
            max_image_extent: vk::Extent2D {
                width: 4096,
                height: 4096,
            },
            max_image_array_layers: 1,
            supported_transforms: vk::SurfaceTransformFlagsKHR::IDENTITY,
            current_transform: vk::SurfaceTransformFlagsKHR::IDENTITY,
            supported_composite_alpha: vk::CompositeAlphaFlagsKHR::OPAQUE,
            supported_usage_flags: vk::ImageUsageFlags::TRANSFER_DST
                .bitor(vk::ImageUsageFlags::COLOR_ATTACHMENT),
        }
    }

    #[test]
    fn select_swapchain_surface_params_validates_format_usage_and_extents() {
        let caps = base_caps();
        let fmts = [
            vk::SurfaceFormatKHR {
                format: vk::Format::B8G8R8A8_UNORM,
                color_space: vk::ColorSpaceKHR::SRGB_NONLINEAR,
            },
            vk::SurfaceFormatKHR {
                format: vk::Format::R8G8B8A8_UNORM,
                color_space: vk::ColorSpaceKHR::SRGB_NONLINEAR,
            },
        ];
        let modes = [vk::PresentModeKHR::IMMEDIATE, vk::PresentModeKHR::FIFO];
        let sel = |c: &vk::SurfaceCapabilitiesKHR, f: &[vk::SurfaceFormatKHR], w, h, fmt| {
            select_swapchain_surface_params(c, f, &modes, w, h, fmt, 8192)
        };

        // Pure negotiation: prefers RGBA8_UNORM + SRGB_NONLINEAR when both RGBA8 and BGRA8 exist.
        assert_eq!(
            sel(&caps, &fmts, 64, 32, PixelFormat::Rgba8Unorm).unwrap(),
            SwapchainSurfaceParams {
                format: vk::Format::R8G8B8A8_UNORM,
                color_space: vk::ColorSpaceKHR::SRGB_NONLINEAR,
                min_image_count: 3,
                extent: vk::Extent2D {
                    width: 64,
                    height: 32,
                },
                pre_transform: vk::SurfaceTransformFlagsKHR::IDENTITY,
                composite_alpha: vk::CompositeAlphaFlagsKHR::OPAQUE,
                present_mode: vk::PresentModeKHR::FIFO,
                present_mode_selection: super::PresentModeSelection {
                    requested: viberden_session::VSyncMode::Fifo,
                    actual: viberden_session::VSyncMode::Fifo,
                    vk_mode: vk::PresentModeKHR::FIFO,
                    fell_back: false,
                },
            }
        );

        let mut zero_min = caps;
        zero_min.min_image_extent = vk::Extent2D {
            width: 0,
            height: 0,
        };
        for (w, h) in [(0, 32), (32, 0)] {
            assert_eq!(
                sel(&zero_min, &fmts, w, h, PixelFormat::Rgba8Unorm),
                Err(VkBackendError::InvalidSwapchainExtent {
                    width: w,
                    height: h
                })
            );
        }
        assert_eq!(
            sel(&caps, &fmts, 32, 32, PixelFormat::Bgra8Unorm),
            Err(VkBackendError::UnsupportedSwapchainFormat(
                PixelFormat::Bgra8Unorm
            ))
        );

        let mut no_tdst = caps;
        no_tdst.supported_usage_flags = vk::ImageUsageFlags::COLOR_ATTACHMENT;
        assert_eq!(
            sel(&no_tdst, &fmts, 32, 32, PixelFormat::Rgba8Unorm),
            Err(VkBackendError::MissingBaselineFeature(
                "swapchain_transfer_dst"
            ))
        );

        let mut tight = caps;
        tight.min_image_extent = vk::Extent2D {
            width: 16,
            height: 16,
        };
        tight.max_image_extent = vk::Extent2D {
            width: 128,
            height: 128,
        };
        for (w, h) in [(15, 32), (32, 15), (129, 32), (32, 129)] {
            assert_eq!(
                sel(&tight, &fmts, w, h, PixelFormat::Rgba8Unorm),
                Err(VkBackendError::InvalidSwapchainExtent {
                    width: w,
                    height: h
                })
            );
        }
        assert!(sel(&tight, &fmts, 16, 128, PixelFormat::Rgba8Unorm).is_ok());
        assert!(sel(&tight, &fmts, 128, 16, PixelFormat::Rgba8Unorm).is_ok());
    }

    #[test]
    fn pure_select_swapchain_negotiates_bgra_srgb_and_transfer_dst_only() {
        let caps = base_caps();
        let modes = [vk::PresentModeKHR::FIFO];
        let sel = |c: &vk::SurfaceCapabilitiesKHR, f: &[vk::SurfaceFormatKHR]| {
            select_swapchain_surface_params(c, f, &modes, 32, 32, PixelFormat::Rgba8Unorm, 8192)
        };
        let bgra_srgb = [vk::SurfaceFormatKHR {
            format: vk::Format::B8G8R8A8_UNORM,
            color_space: vk::ColorSpaceKHR::SRGB_NONLINEAR,
        }];
        let mut transfer_dst_only = caps;
        transfer_dst_only.supported_usage_flags = vk::ImageUsageFlags::TRANSFER_DST;
        let bgra_ok = sel(&transfer_dst_only, &bgra_srgb).unwrap();
        assert_eq!(bgra_ok.format, vk::Format::B8G8R8A8_UNORM);
        assert_eq!(bgra_ok.color_space, vk::ColorSpaceKHR::SRGB_NONLINEAR);

        let bad_cs = [
            vk::SurfaceFormatKHR {
                format: vk::Format::R8G8B8A8_UNORM,
                color_space: vk::ColorSpaceKHR::EXTENDED_SRGB_LINEAR_EXT,
            },
            vk::SurfaceFormatKHR {
                format: vk::Format::B8G8R8A8_UNORM,
                color_space: vk::ColorSpaceKHR::HDR10_ST2084_EXT,
            },
        ];
        assert_eq!(
            sel(&caps, &bad_cs),
            Err(VkBackendError::UnsupportedSwapchainFormat(
                PixelFormat::Rgba8Unorm
            ))
        );
        let srgb_only = [vk::SurfaceFormatKHR {
            format: vk::Format::R8G8B8A8_SRGB,
            color_space: vk::ColorSpaceKHR::SRGB_NONLINEAR,
        }];
        assert_eq!(
            sel(&caps, &srgb_only),
            Err(VkBackendError::UnsupportedSwapchainFormat(
                PixelFormat::Rgba8Unorm
            ))
        );
    }

    #[test]
    fn pure_validate_present_format_features_enforces_required_bits_per_operation() {
        use VkBackendError::MissingBaselineFeature as Miss;
        use vk::FormatFeatureFlags as Ff;

        let copy_src = Ff::TRANSFER_SRC;
        let copy_dst = Ff::TRANSFER_DST.bitor(Ff::TRANSFER_SRC);
        assert_eq!(
            validate_present_format_features(true, false, vk::Filter::LINEAR, copy_src, copy_dst),
            Ok(())
        );
        assert_eq!(
            validate_present_format_features(
                true,
                false,
                vk::Filter::LINEAR,
                Ff::empty(),
                copy_dst
            ),
            Err(Miss("guest_format_transfer_src"))
        );
        assert_eq!(
            validate_present_format_features(
                true,
                false,
                vk::Filter::LINEAR,
                copy_src,
                Ff::TRANSFER_DST
            ),
            Err(Miss("present_format_transfer"))
        );
        assert_eq!(
            validate_present_format_features(
                true,
                false,
                vk::Filter::LINEAR,
                copy_src,
                Ff::TRANSFER_SRC
            ),
            Err(Miss("present_format_transfer"))
        );

        // Nearest blit requires BLIT_SRC + BLIT_DST, not SAMPLED_IMAGE_FILTER_LINEAR or TRANSFER_DST.
        let blit_src = copy_src.bitor(Ff::BLIT_SRC);
        let blit_dst = copy_dst.bitor(Ff::BLIT_DST);
        assert_eq!(
            validate_present_format_features(false, false, vk::Filter::NEAREST, blit_src, blit_dst),
            Ok(())
        );
        assert_eq!(
            validate_present_format_features(false, false, vk::Filter::NEAREST, copy_src, blit_dst),
            Err(Miss("guest_format_blit_src"))
        );
        assert_eq!(
            validate_present_format_features(false, false, vk::Filter::NEAREST, blit_src, copy_dst),
            Err(Miss("present_format_blit_dst"))
        );

        // Linear blit additionally requires SAMPLED_IMAGE_FILTER_LINEAR; crop-aux requires TRANSFER_DST.
        assert_eq!(
            validate_present_format_features(false, false, vk::Filter::LINEAR, blit_src, blit_dst),
            Err(Miss("guest_format_linear_filter"))
        );
        let lin_src = blit_src.bitor(Ff::SAMPLED_IMAGE_FILTER_LINEAR);
        assert_eq!(
            validate_present_format_features(false, false, vk::Filter::LINEAR, lin_src, blit_dst),
            Ok(())
        );
        assert_eq!(
            validate_present_format_features(false, true, vk::Filter::LINEAR, lin_src, blit_dst),
            Err(Miss("guest_format_transfer_dst"))
        );
        let aux_src = lin_src.bitor(Ff::TRANSFER_DST);
        assert_eq!(
            validate_present_format_features(false, true, vk::Filter::LINEAR, aux_src, blit_dst),
            Ok(())
        );
    }

    #[test]
    fn select_swapchain_surface_params_validates_counts_transforms_alpha_and_fifo() {
        let caps = base_caps();
        let fmts = [vk::SurfaceFormatKHR {
            format: vk::Format::R8G8B8A8_UNORM,
            color_space: vk::ColorSpaceKHR::SRGB_NONLINEAR,
        }];
        let fifo = [vk::PresentModeKHR::FIFO];
        let sel = |c: &vk::SurfaceCapabilitiesKHR, m: &[vk::PresentModeKHR], w, h| {
            select_swapchain_surface_params(c, &fmts, m, w, h, PixelFormat::Rgba8Unorm, 8192)
        };

        // Clamped against `max_image_dimension_2d` even when surface reports `u32::MAX` ([B2]).
        let mut unlimited = caps;
        unlimited.min_image_count = 3;
        unlimited.max_image_count = 0;
        unlimited.max_image_extent = vk::Extent2D {
            width: u32::MAX,
            height: u32::MAX,
        };
        assert_eq!(
            sel(&unlimited, &fifo, 8192, 4096).unwrap().min_image_count,
            3
        );
        assert!(sel(&unlimited, &fifo, 4096, 8192).is_ok());
        assert_eq!(
            sel(&unlimited, &fifo, 8193, 64),
            Err(VkBackendError::InvalidSwapchainExtent {
                width: 8193,
                height: 64
            })
        );
        assert_eq!(
            sel(&unlimited, &fifo, 64, 8193),
            Err(VkBackendError::InvalidSwapchainExtent {
                width: 64,
                height: 8193
            })
        );

        let mut clamped = caps;
        clamped.min_image_count = 1;
        clamped.max_image_count = 1;
        assert_eq!(sel(&clamped, &fifo, 32, 32).unwrap().min_image_count, 1);

        let mut clamped_two = caps;
        clamped_two.min_image_count = 1;
        clamped_two.max_image_count = 2;
        assert_eq!(sel(&clamped_two, &fifo, 32, 32).unwrap().min_image_count, 2);

        let mut triple = caps;
        triple.min_image_count = 1;
        triple.max_image_count = 0;
        assert_eq!(sel(&triple, &fifo, 32, 32).unwrap().min_image_count, 3);

        let mut four = caps;
        four.min_image_count = 4;
        four.max_image_count = 0;
        assert_eq!(sel(&four, &fifo, 32, 32).unwrap().min_image_count, 4);

        // Single-bit supported `current_transform` preferred; multi-bit or empty falls back to IDENTITY ([D1]).
        let mut rot_xform = caps;
        rot_xform.current_transform = vk::SurfaceTransformFlagsKHR::ROTATE_90;
        rot_xform.supported_transforms =
            vk::SurfaceTransformFlagsKHR::IDENTITY.bitor(vk::SurfaceTransformFlagsKHR::ROTATE_90);
        assert_eq!(
            sel(&rot_xform, &fifo, 32, 32).unwrap().pre_transform,
            vk::SurfaceTransformFlagsKHR::ROTATE_90
        );

        let mut multi_bit = rot_xform;
        multi_bit.current_transform = rot_xform.supported_transforms;
        assert_eq!(
            sel(&multi_bit, &fifo, 32, 32).unwrap().pre_transform,
            vk::SurfaceTransformFlagsKHR::IDENTITY
        );

        let mut unsupported_cur = caps;
        unsupported_cur.current_transform = vk::SurfaceTransformFlagsKHR::ROTATE_180;
        assert_eq!(
            sel(&unsupported_cur, &fifo, 32, 32).unwrap().pre_transform,
            vk::SurfaceTransformFlagsKHR::IDENTITY
        );

        let mut empty_xform = caps;
        empty_xform.current_transform = vk::SurfaceTransformFlagsKHR::empty();
        assert_eq!(
            sel(&empty_xform, &fifo, 32, 32).unwrap().pre_transform,
            vk::SurfaceTransformFlagsKHR::IDENTITY
        );

        let mut no_xform = caps;
        no_xform.supported_transforms = vk::SurfaceTransformFlagsKHR::ROTATE_90;
        assert_eq!(
            sel(&no_xform, &fifo, 32, 32),
            Err(VkBackendError::MissingBaselineFeature(
                "swapchain_pre_transform"
            ))
        );

        // Prefers OPAQUE when multiple alpha modes are available; falls back or rejects when empty.
        let mut multi_alpha = caps;
        multi_alpha.supported_composite_alpha =
            vk::CompositeAlphaFlagsKHR::OPAQUE.bitor(vk::CompositeAlphaFlagsKHR::INHERIT);
        assert_eq!(
            sel(&multi_alpha, &fifo, 32, 32).unwrap().composite_alpha,
            vk::CompositeAlphaFlagsKHR::OPAQUE
        );

        let mut alt_alpha = caps;
        alt_alpha.supported_composite_alpha = vk::CompositeAlphaFlagsKHR::INHERIT;
        assert_eq!(
            sel(&alt_alpha, &fifo, 32, 32).unwrap().composite_alpha,
            vk::CompositeAlphaFlagsKHR::INHERIT
        );

        let mut no_alpha = caps;
        no_alpha.supported_composite_alpha = vk::CompositeAlphaFlagsKHR::empty();
        assert_eq!(
            sel(&no_alpha, &fifo, 32, 32),
            Err(VkBackendError::MissingBaselineFeature(
                "swapchain_composite_alpha"
            ))
        );

        assert_eq!(
            sel(&caps, &[vk::PresentModeKHR::IMMEDIATE], 32, 32),
            Err(VkBackendError::MissingBaselineFeature(
                "swapchain_fifo_present_mode"
            ))
        );
    }

    fn ensure_sc(
        ctx: &VkHeadlessContext,
        slot: &mut Option<HeadlessSwapchain>,
        retired: &mut VecDeque<RetiredSwapchain>,
        hook: &mut SwapchainHookState,
        w: u32,
        h: u32,
        fmt: PixelFormat,
    ) -> Result<(), VkBackendError> {
        ensure_swapchain(
            ctx,
            slot,
            retired,
            hook,
            viberden_types::GpuFenceSeq::ZERO,
            w,
            h,
            fmt,
        )
    }

    #[test]
    fn headless_swapchain_create_reuse_and_resize_on_llvmpipe() {
        let ctx = val_ctx();
        let (_, dev) = dev_handles(&ctx).unwrap();
        let mut slot: Option<HeadlessSwapchain> = None;
        let mut retired: VecDeque<RetiredSwapchain> = VecDeque::new();
        let mut hook = SwapchainHookState::new();
        let rgba = PixelFormat::Rgba8Unorm;

        // First create.
        ensure_sc(&ctx, &mut slot, &mut retired, &mut hook, 64, 64, rgba).unwrap();
        assert_eq!(hook.create_count(), 1);
        assert_eq!(
            hook.phase(),
            SwapchainHookPhase::Active {
                format: rgba,
                width: 64,
                height: 64,
            }
        );
        let sc0 = slot.as_ref().unwrap();
        let first_handle = sc0.swapchain;
        assert_ne!(sc0.images.len(), 0);
        assert_eq!(sc0.render_finished.len(), sc0.images.len());
        let exp_pf = if ctx.swapchain_maintenance1_enabled() {
            sc0.images.len()
        } else {
            0
        };
        assert_eq!(sc0.present_fences.len(), exp_pf);
        assert_ne!(sc0.acquire_fence, vk::Fence::null());

        // Same extent/format while Active is a no-op reuse.
        ensure_sc(&ctx, &mut slot, &mut retired, &mut hook, 64, 64, rgba).unwrap();
        assert_eq!(hook.create_count(), 1);
        assert_eq!(slot.as_ref().unwrap().swapchain, first_handle);

        // Resize height only, then width only (unused old swapchains destroy immediately with 0 retired).
        ensure_sc(&ctx, &mut slot, &mut retired, &mut hook, 64, 96, rgba).unwrap();
        assert_eq!(
            (hook.suspend_count(), hook.create_count(), retired.len()),
            (1, 2, 0)
        );
        ensure_sc(&ctx, &mut slot, &mut retired, &mut hook, 128, 96, rgba).unwrap();
        assert_eq!(
            (hook.suspend_count(), hook.create_count(), retired.len()),
            (2, 3, 0)
        );
        assert_eq!(
            hook.phase(),
            SwapchainHookPhase::Active {
                format: rgba,
                width: 128,
                height: 96,
            }
        );

        // Suspended hook with live slot recreates rather than silently reusing.
        hook.suspend();
        ensure_sc(&ctx, &mut slot, &mut retired, &mut hook, 128, 96, rgba).unwrap();
        assert_eq!(hook.create_count(), 4);

        assert!(slot.take().unwrap().destroy_if_unused(dev).is_none());
        hook.suspend();
        hook.detach().unwrap();

        assert_eq!(ctx.finish().unwrap().error_count, 0);
    }

    #[test]
    fn headless_swapchain_rejects_oversized_and_invalid_hook_states_on_llvmpipe() {
        let ctx = val_ctx();
        let (_, dev) = dev_handles(&ctx).unwrap();
        let max_dim = ctx.policy().caps.max_image_dimension_2d;
        let mut slot: Option<HeadlessSwapchain> = None;
        let mut retired: VecDeque<RetiredSwapchain> = VecDeque::new();
        let mut hook = SwapchainHookState::new();
        let rgba = PixelFormat::Rgba8Unorm;

        assert_eq!(
            ensure_sc(
                &ctx,
                &mut slot,
                &mut retired,
                &mut hook,
                64,
                64,
                PixelFormat::Rgb565Unorm
            ),
            Err(VkBackendError::UnsupportedSwapchainFormat(
                PixelFormat::Rgb565Unorm
            ))
        );
        assert_eq!(
            ensure_sc(&ctx, &mut slot, &mut retired, &mut hook, 0, 64, rgba),
            Err(VkBackendError::InvalidSwapchainExtent {
                width: 0,
                height: 64
            })
        );
        assert_eq!(hook.phase(), SwapchainHookPhase::Detached);
        assert!(slot.is_none());

        ensure_sc(&ctx, &mut slot, &mut retired, &mut hook, 64, 64, rgba).unwrap();
        let active_handle = slot.as_ref().unwrap().swapchain;

        let over = max_dim.saturating_add(1);
        for (w, h) in [(over, 64), (64, over)] {
            assert_eq!(
                ensure_sc(&ctx, &mut slot, &mut retired, &mut hook, w, h, rgba),
                Err(VkBackendError::InvalidSwapchainExtent {
                    width: w,
                    height: h
                })
            );
            assert_eq!(slot.as_ref().unwrap().swapchain, active_handle);
            assert_eq!((hook.create_count(), hook.suspend_count()), (1, 0));
        }
        assert_eq!(
            ensure_sc(
                &ctx,
                &mut slot,
                &mut retired,
                &mut hook,
                64,
                64,
                PixelFormat::Bgra8Unorm
            ),
            Err(VkBackendError::UnsupportedSwapchainFormat(
                PixelFormat::Bgra8Unorm
            ))
        );
        assert_eq!(hook.create_count(), 1);

        let mut detached_hook = SwapchainHookState::new();
        assert_eq!(
            ensure_sc(
                &ctx,
                &mut slot,
                &mut retired,
                &mut detached_hook,
                48,
                48,
                rgba
            ),
            Err(VkBackendError::SwapchainStateViolation(
                "begin_resize_while_detached"
            ))
        );
        assert_eq!(slot.as_ref().unwrap().swapchain, active_handle);

        assert!(slot.take().unwrap().destroy_if_unused(dev).is_none());
        assert_eq!(
            ensure_sc(&ctx, &mut slot, &mut retired, &mut hook, 48, 48, rgba),
            Err(VkBackendError::SwapchainNotSuspended)
        );
        assert!(slot.is_none());
        hook.suspend();
        ensure_sc(&ctx, &mut slot, &mut retired, &mut hook, 48, 48, rgba).unwrap();
        assert_eq!(hook.create_count(), 2);

        assert!(slot.take().unwrap().destroy_if_unused(dev).is_none());
        hook.suspend();
        hook.detach().unwrap();

        assert_eq!(ctx.finish().unwrap().error_count, 0);
    }

    #[test]
    fn retired_swapchains_enforce_proof_reaping_and_bounded_cap_without_queue_wait_idle() {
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
        let (_, dev) = dev_handles(&ctx).unwrap();
        let mut slot: Option<HeadlessSwapchain> = None;
        let mut retired: VecDeque<RetiredSwapchain> = VecDeque::new();
        let mut hook = SwapchainHookState::new();
        let rgba = PixelFormat::Rgba8Unorm;

        // Create initial swapchain, mark presented -> resize pushes SuccessorReacquire onto retired.
        ensure_sc(&ctx, &mut slot, &mut retired, &mut hook, 32, 32, rgba).unwrap();
        assert_eq!(slot.as_ref().unwrap().present_fences.len(), 0);
        for i in 1..=MAX_RETIRED_SWAPCHAINS {
            let seq = viberden_types::GpuFenceSeq::new(u64::try_from(i).unwrap());
            slot.as_mut()
                .unwrap()
                .on_present_succeeded(0, 0, false, seq);
            assert!(slot.as_ref().unwrap().on_image_acquired(0));
            assert!(!slot.as_ref().unwrap().on_image_acquired(1));
            let w = 32_u32.saturating_add(u32::try_from(i).unwrap().saturating_mul(8));
            ensure_sc(&ctx, &mut slot, &mut retired, &mut hook, w, 32, rgba).unwrap();
            assert_eq!(retired.len(), i);
            assert_eq!(
                retired.back().unwrap().proof,
                RetirementProof::SuccessorReacquire
            );
        }

        // At cap: next resize with a presented active swapchain fails closed without mutating slot/hook.
        slot.as_mut().unwrap().on_present_succeeded(
            0,
            0,
            false,
            viberden_types::GpuFenceSeq::new(9),
        );
        let active_before = slot.as_ref().unwrap().swapchain;
        let creates_before = hook.create_count();
        assert_eq!(
            ensure_sc(&ctx, &mut slot, &mut retired, &mut hook, 128, 32, rgba),
            Err(VkBackendError::SwapchainStateViolation(
                "retired_swapchain_limit_exceeded"
            ))
        );
        assert_eq!(slot.as_ref().unwrap().swapchain, active_before);
        assert_eq!(hook.create_count(), creates_before);

        // Without successor re-acquire, reaping destroys 0; with re-acquire, all 4 reap cleanly.
        let z = viberden_types::GpuFenceSeq::ZERO;
        assert_eq!(
            reap_retired_swapchains(dev, &mut retired, false, z).unwrap(),
            0
        );
        assert_eq!(retired.len(), MAX_RETIRED_SWAPCHAINS);
        assert_eq!(
            reap_retired_swapchains(dev, &mut retired, true, z).unwrap(),
            MAX_RETIRED_SWAPCHAINS
        );
        assert!(retired.is_empty());

        // Presented swapchain refuses destroy_if_unused; RequireGlobalDrain stays retained across reap.
        let kept = slot.take().unwrap().destroy_if_unused(dev).unwrap();
        retired.push_back(RetiredSwapchain {
            swapchain: kept,
            proof: RetirementProof::RequireGlobalDrain,
        });
        assert_eq!(
            reap_retired_swapchains(dev, &mut retired, true, z).unwrap(),
            0
        );
        assert_eq!(retired.len(), 1);
        retired
            .pop_front()
            .unwrap()
            .swapchain
            .destroy_after_device_idle(dev);
        hook.suspend();
        hook.detach().unwrap();

        assert_eq!(ctx.finish().unwrap().error_count, 0);
    }

    #[test]
    fn retirement_proof_selection_fence_boundary_reap_and_sync_cleanup_work() {
        use viberden_types::GpuFenceSeq;

        use super::{alloc_swapchain_sync, destroy_sync_handles, select_retirement_proof};

        let seq = GpuFenceSeq::new(5);
        for has_succ in [false, true] {
            for maint1 in [false, true] {
                assert_eq!(
                    select_retirement_proof(true, has_succ, maint1, seq),
                    RetirementProof::RequireGlobalDrain
                );
            }
            assert_eq!(
                select_retirement_proof(false, has_succ, true, seq),
                RetirementProof::PresentFences {
                    retired_after_fence: seq
                }
            );
        }
        assert_eq!(
            select_retirement_proof(false, true, false, seq),
            RetirementProof::SuccessorReacquire
        );
        assert_eq!(
            select_retirement_proof(false, false, false, seq),
            RetirementProof::RequireGlobalDrain
        );

        let ctx = val_ctx();
        let (_, dev) = dev_handles(&ctx).unwrap();

        // `destroy_sync_handles` releases every allocated semaphore/fence with 0 VVL leaks.
        let (sems, acq, pfences) = alloc_swapchain_sync(dev, 2, true).unwrap();
        destroy_sync_handles(dev, sems, Some(acq), pfences);

        // `pending_present_fence` reflects pending bit and `PresentFences` requires completed > retired_after.
        let mut slot: Option<HeadlessSwapchain> = None;
        let mut retired: VecDeque<RetiredSwapchain> = VecDeque::new();
        let mut hook = SwapchainHookState::new();
        ensure_sc(
            &ctx,
            &mut slot,
            &mut retired,
            &mut hook,
            32,
            32,
            PixelFormat::Rgba8Unorm,
        )
        .unwrap();
        let sc = slot.as_mut().unwrap();
        assert_eq!(sc.pending_present_fence(0), None);
        sc.on_present_succeeded(0, 0, ctx.swapchain_maintenance1_enabled(), seq);
        if ctx.swapchain_maintenance1_enabled() {
            assert_eq!(sc.pending_present_fence(0), Some(sc.present_fences[0]));
            sc.present_fence_pending[0] = false;
            assert_eq!(sc.pending_present_fence(0), None);
        } else {
            assert_eq!(sc.present_fences.len(), 0);
            assert_eq!(sc.pending_present_fence(0), None);
        }

        retired.push_back(RetiredSwapchain {
            swapchain: slot.take().unwrap(),
            proof: RetirementProof::PresentFences {
                retired_after_fence: seq,
            },
        });
        assert_eq!(
            reap_retired_swapchains(dev, &mut retired, false, GpuFenceSeq::new(4)).unwrap(),
            0
        );
        assert_eq!(
            reap_retired_swapchains(dev, &mut retired, false, GpuFenceSeq::new(5)).unwrap(),
            0
        );
        assert_eq!(retired.len(), 1);
        assert_eq!(
            reap_retired_swapchains(dev, &mut retired, false, GpuFenceSeq::new(6)).unwrap(),
            1
        );
        assert_eq!(retired.len(), 0);

        hook.suspend();
        hook.detach().unwrap();
        assert_eq!(ctx.finish().unwrap().error_count, 0);
    }

    #[test]
    fn ensure_swapchain_reaps_oldest_present_fences_when_retired_cap_is_hit() {
        use viberden_types::GpuFenceSeq;

        let ctx = val_ctx();
        let (_, dev) = dev_handles(&ctx).unwrap();
        let mut slot: Option<HeadlessSwapchain> = None;
        let mut retired: VecDeque<RetiredSwapchain> = VecDeque::new();
        let mut hook = SwapchainHookState::new();
        let rgba = PixelFormat::Rgba8Unorm;

        ensure_sc(&ctx, &mut slot, &mut retired, &mut hook, 32, 32, rgba).unwrap();
        // Fill retired queue to MAX_RETIRED_SWAPCHAINS with PresentFences entries.
        for i in 1..=MAX_RETIRED_SWAPCHAINS {
            let seq = GpuFenceSeq::new(u64::try_from(i).unwrap());
            slot.as_mut()
                .unwrap()
                .on_present_succeeded(0, 0, false, seq);
            // Win32 requires the active swapchain as oldSwapchain while it owns the HWND.
            let previous = slot.as_ref().unwrap().swapchain;
            let w = 32_u32.saturating_add(u32::try_from(i).unwrap().saturating_mul(8));
            ensure_sc(&ctx, &mut slot, &mut retired, &mut hook, w, 32, rgba).unwrap();
            assert_eq!(retired.len(), i);
            let entry = retired.back_mut().unwrap();
            assert_eq!(entry.swapchain.swapchain, previous);
            let proof = RetirementProof::PresentFences {
                retired_after_fence: seq,
            };
            if ctx.swapchain_maintenance1_enabled() {
                assert_eq!(entry.proof, proof);
            } else {
                // No real presents were submitted. Model completed present fences even on
                // devices without maintenance1 so the cap test exercises the same boundary.
                assert_eq!(entry.proof, RetirementProof::SuccessorReacquire);
                entry.proof = proof;
            }
        }
        assert_eq!(retired.len(), MAX_RETIRED_SWAPCHAINS);
        slot.as_mut()
            .unwrap()
            .on_present_succeeded(0, 0, false, GpuFenceSeq::new(5));

        // While completed_fence <= oldest retired_after_fence (1), cap still fails closed.
        assert_eq!(
            ensure_swapchain(
                &ctx,
                &mut slot,
                &mut retired,
                &mut hook,
                GpuFenceSeq::new(1),
                96,
                32,
                rgba,
            ),
            Err(VkBackendError::SwapchainStateViolation(
                "retired_swapchain_limit_exceeded"
            ))
        );
        assert_eq!(retired.len(), MAX_RETIRED_SWAPCHAINS);

        // Once completed_fence > oldest retired_after_fence (2 > 1), ensure_swapchain reaps the
        // oldest entry and succeeds while preserving the bounded retired count.
        ensure_swapchain(
            &ctx,
            &mut slot,
            &mut retired,
            &mut hook,
            GpuFenceSeq::new(2),
            96,
            32,
            rgba,
        )
        .unwrap();
        assert_eq!(retired.len(), MAX_RETIRED_SWAPCHAINS);
        assert_eq!(
            retired.front().unwrap().proof,
            RetirementProof::PresentFences {
                retired_after_fence: GpuFenceSeq::new(2),
            }
        );

        slot.take().unwrap().destroy_after_device_idle(dev);
        for entry in retired {
            entry.swapchain.destroy_after_device_idle(dev);
        }
        hook.suspend();
        hook.detach().unwrap();
        assert_eq!(ctx.finish().unwrap().error_count, 0);
    }

    #[test]
    fn negotiate_present_mode_maps_all_vsync_modes_and_falls_back_to_fifo() {
        use super::{negotiate_present_mode, select_swapchain_surface_params_with_vsync};
        use viberden_session::VSyncMode;

        let all_modes = [
            vk::PresentModeKHR::FIFO,
            vk::PresentModeKHR::FIFO_RELAXED,
            vk::PresentModeKHR::MAILBOX,
            vk::PresentModeKHR::IMMEDIATE,
        ];
        for (mode, expected_vk) in [
            (VSyncMode::Fifo, vk::PresentModeKHR::FIFO),
            (VSyncMode::FifoRelaxed, vk::PresentModeKHR::FIFO_RELAXED),
            (VSyncMode::Mailbox, vk::PresentModeKHR::MAILBOX),
            (VSyncMode::Immediate, vk::PresentModeKHR::IMMEDIATE),
        ] {
            let sel = negotiate_present_mode(mode, &all_modes).unwrap();
            assert_eq!(sel.requested, mode);
            assert_eq!(sel.actual, mode);
            assert_eq!(sel.vk_mode, expected_vk);
            assert!(!sel.fell_back);
        }

        let fifo_only = [vk::PresentModeKHR::FIFO];
        for mode in [
            VSyncMode::FifoRelaxed,
            VSyncMode::Mailbox,
            VSyncMode::Immediate,
        ] {
            let sel = negotiate_present_mode(mode, &fifo_only).unwrap();
            assert_eq!(sel.requested, mode);
            assert_eq!(sel.actual, VSyncMode::Fifo);
            assert_eq!(sel.vk_mode, vk::PresentModeKHR::FIFO);
            assert!(sel.fell_back);
        }

        // Missing FIFO fails closed.
        assert_eq!(
            negotiate_present_mode(VSyncMode::Mailbox, &[vk::PresentModeKHR::IMMEDIATE]),
            Err(VkBackendError::MissingBaselineFeature(
                "swapchain_fifo_present_mode"
            ))
        );

        // select_swapchain_surface_params_with_vsync propagates negotiated mode + selection.
        let caps = vk::SurfaceCapabilitiesKHR {
            min_image_count: 2,
            max_image_count: 4,
            current_extent: vk::Extent2D {
                width: 1280,
                height: 720,
            },
            min_image_extent: vk::Extent2D {
                width: 1,
                height: 1,
            },
            max_image_extent: vk::Extent2D {
                width: 4096,
                height: 4096,
            },
            supported_transforms: vk::SurfaceTransformFlagsKHR::IDENTITY,
            current_transform: vk::SurfaceTransformFlagsKHR::IDENTITY,
            supported_composite_alpha: vk::CompositeAlphaFlagsKHR::OPAQUE,
            supported_usage_flags: vk::ImageUsageFlags::TRANSFER_DST,
            ..Default::default()
        };
        let fmts = [vk::SurfaceFormatKHR {
            format: vk::Format::R8G8B8A8_UNORM,
            color_space: vk::ColorSpaceKHR::SRGB_NONLINEAR,
        }];
        let params = select_swapchain_surface_params_with_vsync(
            &caps,
            &fmts,
            &all_modes,
            1280,
            720,
            PixelFormat::Rgba8Unorm,
            4096,
            VSyncMode::Mailbox,
        )
        .unwrap();
        assert_eq!(params.present_mode, vk::PresentModeKHR::MAILBOX);
        assert_eq!(params.present_mode_selection.actual, VSyncMode::Mailbox);
        assert!(!params.present_mode_selection.fell_back);

        // Live swapchain creation with explicit VSyncMode propagates PresentModeSelection (26A2 [D4]).
        let ctx = VkHeadlessContext::new(&VkHeadlessConfig {
            require_validation: true,
            ..VkHeadlessConfig::default()
        })
        .unwrap();
        let mut slot = None;
        let mut retired = VecDeque::new();
        let mut hook = SwapchainHookState::new();
        let sel_fifo = super::ensure_swapchain_with_vsync(
            &ctx,
            &mut slot,
            &mut retired,
            &mut hook,
            viberden_types::GpuFenceSeq::ZERO,
            64,
            64,
            PixelFormat::Rgba8Unorm,
            VSyncMode::Fifo,
        )
        .unwrap();
        assert_eq!(sel_fifo.requested, VSyncMode::Fifo);
        assert_eq!(sel_fifo.actual, VSyncMode::Fifo);
        assert_eq!(slot.as_ref().unwrap().present_mode_selection(), sel_fifo);

        // Calling again with same VSyncMode hits the fast path.
        let sel_same = super::ensure_swapchain_with_vsync(
            &ctx,
            &mut slot,
            &mut retired,
            &mut hook,
            viberden_types::GpuFenceSeq::ZERO,
            64,
            64,
            PixelFormat::Rgba8Unorm,
            VSyncMode::Fifo,
        )
        .unwrap();
        assert_eq!(sel_same, sel_fifo);

        // Switching VSyncMode recreates swapchain and propagates the new selection.
        let sel_mbox = super::ensure_swapchain_with_vsync(
            &ctx,
            &mut slot,
            &mut retired,
            &mut hook,
            viberden_types::GpuFenceSeq::ZERO,
            64,
            64,
            PixelFormat::Rgba8Unorm,
            VSyncMode::Mailbox,
        )
        .unwrap();
        assert_eq!(sel_mbox.requested, VSyncMode::Mailbox);
        assert_eq!(slot.as_ref().unwrap().present_mode_selection(), sel_mbox);

        let dev = ctx.handles().unwrap().device().unwrap();
        if let Some(sc) = slot.take() {
            sc.destroy_after_device_idle(dev);
        }
        assert_eq!(ctx.finish().unwrap().error_count, 0);
    }

    #[test]
    fn pure_select_window_swapchain_params_covers_format_usage_zero_extent_and_vsync() {
        use viberden_session::VSyncMode;

        let mut caps = base_caps();
        caps.supported_usage_flags = vk::ImageUsageFlags::COLOR_ATTACHMENT
            .bitor(vk::ImageUsageFlags::TRANSFER_DST)
            .bitor(vk::ImageUsageFlags::TRANSFER_SRC);
        caps.current_extent = vk::Extent2D {
            width: 1280,
            height: 720,
        };
        let rgba_and_bgra = [
            vk::SurfaceFormatKHR {
                format: vk::Format::B8G8R8A8_UNORM,
                color_space: vk::ColorSpaceKHR::SRGB_NONLINEAR,
            },
            vk::SurfaceFormatKHR {
                format: vk::Format::R8G8B8A8_UNORM,
                color_space: vk::ColorSpaceKHR::SRGB_NONLINEAR,
            },
        ];
        let fifo_only = [vk::PresentModeKHR::FIFO];

        // Prefers RGBA8_UNORM + includes TRANSFER_SRC when supported + logs Mailbox -> FIFO fallback.
        let sel = super::select_window_swapchain_params(
            &caps,
            &rgba_and_bgra,
            &fifo_only,
            (800, 600),
            8192,
            VSyncMode::Mailbox,
        )
        .unwrap()
        .unwrap();
        assert_eq!(sel.surface.format, vk::Format::R8G8B8A8_UNORM);
        assert_eq!(super::vk_format_name(sel.surface.format), "R8G8B8A8_UNORM");
        assert_eq!(
            sel.surface.extent,
            vk::Extent2D {
                width: 1280,
                height: 720
            }
        );
        assert!(sel.supports_transfer_src);
        assert!(sel.supports_transfer_dst);
        assert!(
            sel.image_usage
                .contains(vk::ImageUsageFlags::COLOR_ATTACHMENT)
        );
        assert!(sel.image_usage.contains(vk::ImageUsageFlags::TRANSFER_DST));
        assert!(sel.image_usage.contains(vk::ImageUsageFlags::TRANSFER_SRC));
        assert_eq!(
            sel.surface.present_mode_selection.requested,
            VSyncMode::Mailbox
        );
        assert_eq!(sel.surface.present_mode_selection.actual, VSyncMode::Fifo);
        assert!(sel.surface.present_mode_selection.fell_back);

        // Falls back to BGRA8_UNORM and omits TRANSFER_SRC when surface lacks it.
        let mut no_tsrc = caps;
        no_tsrc.supported_usage_flags =
            vk::ImageUsageFlags::COLOR_ATTACHMENT.bitor(vk::ImageUsageFlags::TRANSFER_DST);
        let bgra_only = [vk::SurfaceFormatKHR {
            format: vk::Format::B8G8R8A8_UNORM,
            color_space: vk::ColorSpaceKHR::SRGB_NONLINEAR,
        }];
        let sel_bgra = super::select_window_swapchain_params(
            &no_tsrc,
            &bgra_only,
            &[vk::PresentModeKHR::FIFO, vk::PresentModeKHR::IMMEDIATE],
            (800, 600),
            8192,
            VSyncMode::Immediate,
        )
        .unwrap()
        .unwrap();
        assert_eq!(sel_bgra.surface.format, vk::Format::B8G8R8A8_UNORM);
        assert_eq!(
            super::vk_format_name(sel_bgra.surface.format),
            "B8G8R8A8_UNORM"
        );
        assert!(!sel_bgra.supports_transfer_src);
        assert!(sel_bgra.supports_transfer_dst);
        assert!(
            !sel_bgra
                .image_usage
                .contains(vk::ImageUsageFlags::TRANSFER_SRC)
        );
        assert_eq!(
            sel_bgra.surface.present_mode_selection.actual,
            VSyncMode::Immediate
        );
        assert!(!sel_bgra.surface.present_mode_selection.fell_back);

        // COLOR_ATTACHMENT is mandatory.
        let mut no_color = caps;
        no_color.supported_usage_flags = vk::ImageUsageFlags::TRANSFER_DST;
        assert_eq!(
            super::select_window_swapchain_params(
                &no_color,
                &rgba_and_bgra,
                &fifo_only,
                (640, 480),
                8192,
                VSyncMode::Fifo,
            ),
            Err(VkBackendError::MissingBaselineFeature(
                "swapchain_color_attachment"
            ))
        );
    }

    #[test]
    fn pure_select_window_swapchain_params_zero_clamping_and_extent_bounds() {
        use viberden_session::VSyncMode;

        let mut caps = base_caps();
        caps.supported_usage_flags = vk::ImageUsageFlags::COLOR_ATTACHMENT
            .bitor(vk::ImageUsageFlags::TRANSFER_DST)
            .bitor(vk::ImageUsageFlags::TRANSFER_SRC);
        caps.current_extent = vk::Extent2D {
            width: 1280,
            height: 720,
        };
        let rgba_and_bgra = [
            vk::SurfaceFormatKHR {
                format: vk::Format::B8G8R8A8_UNORM,
                color_space: vk::ColorSpaceKHR::SRGB_NONLINEAR,
            },
            vk::SurfaceFormatKHR {
                format: vk::Format::R8G8B8A8_UNORM,
                color_space: vk::ColorSpaceKHR::SRGB_NONLINEAR,
            },
        ];
        let fifo_only = [vk::PresentModeKHR::FIFO];
        let eval = |c: &vk::SurfaceCapabilitiesKHR, q: (u32, u32), m: u32| {
            super::select_window_swapchain_params(
                c,
                &rgba_and_bgra,
                &fifo_only,
                q,
                m,
                VSyncMode::Fifo,
            )
        };

        // Zero extent (minimized window via current_extent or queried_extent) returns Ok(None).
        let mut zero_cur = caps;
        zero_cur.current_extent = vk::Extent2D {
            width: 0,
            height: 720,
        };
        assert_eq!(eval(&zero_cur, (640, 480), 8192), Ok(None));
        let mut special_cur = caps;
        special_cur.current_extent = vk::Extent2D {
            width: u32::MAX,
            height: u32::MAX,
        };
        assert_eq!(eval(&special_cur, (640, 0), 8192), Ok(None));

        // Special u32::MAX current_extent clamps queried HWND extent to min..=min(max, max_dim).
        special_cur.min_image_extent = vk::Extent2D {
            width: 64,
            height: 64,
        };
        special_cur.max_image_extent = vk::Extent2D {
            width: 1920,
            height: 1080,
        };
        let clamped = eval(&special_cur, (4096, 32), 1024).unwrap().unwrap();
        assert_eq!(
            clamped.surface.extent,
            vk::Extent2D {
                width: 1024,
                height: 64,
            }
        );

        // Zero max_image_extent on either axis returns Ok(None); exact min==max succeeds;
        // inverted min > max on either axis fails closed with InvalidSwapchainExtent.
        let mut zero_max_w = caps;
        zero_max_w.max_image_extent = vk::Extent2D {
            width: 0,
            height: 720,
        };
        assert_eq!(eval(&zero_max_w, (640, 480), 8192), Ok(None));
        let mut exact_min_max = caps;
        exact_min_max.min_image_extent = vk::Extent2D {
            width: 256,
            height: 256,
        };
        exact_min_max.max_image_extent = vk::Extent2D {
            width: 256,
            height: 256,
        };
        assert_eq!(
            eval(&exact_min_max, (256, 256), 256)
                .unwrap()
                .unwrap()
                .surface
                .extent,
            vk::Extent2D {
                width: 256,
                height: 256,
            }
        );
        for (min_e, max_e) in [
            (
                vk::Extent2D {
                    width: 300,
                    height: 1,
                },
                vk::Extent2D {
                    width: 256,
                    height: 256,
                },
            ),
            (
                vk::Extent2D {
                    width: 1,
                    height: 300,
                },
                vk::Extent2D {
                    width: 256,
                    height: 256,
                },
            ),
        ] {
            let mut inv = caps;
            inv.min_image_extent = min_e;
            inv.max_image_extent = max_e;
            assert!(matches!(
                eval(&inv, (640, 480), 8192),
                Err(VkBackendError::InvalidSwapchainExtent { .. })
            ));
        }
    }
}
