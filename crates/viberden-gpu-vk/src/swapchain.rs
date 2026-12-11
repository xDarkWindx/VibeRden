//! Headless `VK_KHR_swapchain` surface negotiation and lifecycle over `VK_EXT_headless_surface`
//! (`0.6d2b`, `unsafe-island`, `docs/tasks/lote-0.6d.md` §3.3).
//!
//! All handles (`ash::vk::*`) remain `pub(crate)`; every `unsafe` block holds at most one
//! operation with an explicit `// SAFETY:` invariant.

use ash::vk;
use viberden_gpu_core::PixelFormat;

use crate::cmd_ops::{WaitOutcome, classify_wait_result};
use crate::context::VkHeadlessContext;
use crate::context_probe::vk_err;
use crate::resources::dev_handles;
use crate::{SwapchainHookPhase, SwapchainHookState, VkBackendError as E};

type Res<T> = Result<T, E>;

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
}

/// Validates requested swapchain parameters against queried Vulkan surface capabilities/modes (`I6`).
///
/// Separates logical guest `PixelFormat::Rgba8Unorm` from the negotiated WSI pair: prefers
/// `(R8G8B8A8_UNORM, SRGB_NONLINEAR)`, falls back to `(B8G8R8A8_UNORM, SRGB_NONLINEAR)`, rejects
/// other color spaces, and requires only `TRANSFER_DST` usage on the surface.
pub(crate) fn select_swapchain_surface_params(
    caps: &vk::SurfaceCapabilitiesKHR,
    formats: &[vk::SurfaceFormatKHR],
    present_modes: &[vk::PresentModeKHR],
    width: u32,
    height: u32,
    format: PixelFormat,
    max_image_dimension_2d: u32,
) -> Res<SwapchainSurfaceParams> {
    if width == 0 || height == 0 {
        return Err(E::InvalidSwapchainExtent { width, height });
    }
    if format != PixelFormat::Rgba8Unorm {
        return Err(E::UnsupportedSwapchainFormat(format));
    }
    let find_srgb = |vk_fmt: vk::Format| {
        formats
            .iter()
            .find(|f| f.format == vk_fmt && f.color_space == vk::ColorSpaceKHR::SRGB_NONLINEAR)
    };
    let surf_fmt = find_srgb(vk::Format::R8G8B8A8_UNORM)
        .or_else(|| find_srgb(vk::Format::B8G8R8A8_UNORM))
        .ok_or(E::UnsupportedSwapchainFormat(format))?;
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
    let mut min_image_count = caps.min_image_count.max(2);
    if caps.max_image_count > 0 {
        min_image_count = min_image_count.min(caps.max_image_count);
    }
    let pre_transform = if caps.current_transform.as_raw().is_power_of_two()
        && caps.supported_transforms.contains(caps.current_transform)
    {
        caps.current_transform
    } else if caps
        .supported_transforms
        .contains(vk::SurfaceTransformFlagsKHR::IDENTITY)
    {
        vk::SurfaceTransformFlagsKHR::IDENTITY
    } else {
        return Err(E::MissingBaselineFeature("swapchain_pre_transform"));
    };
    let composite_alpha = [
        vk::CompositeAlphaFlagsKHR::OPAQUE,
        vk::CompositeAlphaFlagsKHR::PRE_MULTIPLIED,
        vk::CompositeAlphaFlagsKHR::POST_MULTIPLIED,
        vk::CompositeAlphaFlagsKHR::INHERIT,
    ]
    .into_iter()
    .find(|&flag| caps.supported_composite_alpha.contains(flag))
    .ok_or(E::MissingBaselineFeature("swapchain_composite_alpha"))?;
    if !present_modes.contains(&vk::PresentModeKHR::FIFO) {
        return Err(E::MissingBaselineFeature("swapchain_fifo_present_mode"));
    }
    Ok(SwapchainSurfaceParams {
        format: surf_fmt.format,
        color_space: surf_fmt.color_space,
        min_image_count,
        extent: vk::Extent2D { width, height },
        pre_transform,
        composite_alpha,
        present_mode: vk::PresentModeKHR::FIFO,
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

/// Active `VK_KHR_swapchain` over `VK_EXT_headless_surface` with per-image present semaphores.
pub(crate) struct HeadlessSwapchain {
    pub(crate) loader: ash::khr::swapchain::Device,
    pub(crate) swapchain: vk::SwapchainKHR,
    pub(crate) images: Vec<vk::Image>,
    pub(crate) render_finished: Vec<vk::Semaphore>,
    pub(crate) acquire_fence: vk::Fence,
    pub(crate) width: u32,
    pub(crate) height: u32,
    pub(crate) format: PixelFormat,
    pub(crate) vk_format: vk::Format,
}

impl HeadlessSwapchain {
    fn destroy_handles(self, dev: &ash::Device) {
        if self.acquire_fence != vk::Fence::null() {
            // SAFETY: Queue/device is idle (or lost) and `self.acquire_fence` was created on `dev`.
            unsafe { dev.destroy_fence(self.acquire_fence, None) };
        }
        for sem in self.render_finished {
            // SAFETY: Queue/device is idle (or lost) and each semaphore was created on `dev`.
            unsafe { dev.destroy_semaphore(sem, None) };
        }
        // SAFETY: Queue/device is idle (or lost) and `self.swapchain` was created on `dev`.
        unsafe { self.loader.destroy_swapchain(self.swapchain, None) };
    }

    /// Destroys swapchain handles after the caller already confirmed `vkDeviceWaitIdle`
    /// returned `Completed` or `DeviceLost`.
    pub(crate) fn destroy_after_device_idle(self, dev: &ash::Device) {
        self.destroy_handles(dev);
    }

    /// Drains the graphics queue via `wait_queue` and destroys swapchain/sync handles only on
    /// `Completed | DeviceLost`; on `StillInFlight`, returns `Err(Box::new((self, err)))` untouched.
    pub(crate) fn try_destroy_with_wait(
        self,
        ctx: &VkHeadlessContext,
        wait_queue: impl FnOnce(&ash::Device, vk::Queue) -> Result<(), vk::Result>,
    ) -> Result<(), Box<(Self, E)>> {
        let (h, dev) = match dev_handles(ctx) {
            Ok(pair) => pair,
            Err(err) => return Err(Box::new((self, err))),
        };
        match classify_wait_result("vkQueueWaitIdle", wait_queue(dev, h.queue)) {
            WaitOutcome::Completed | WaitOutcome::DeviceLost => {
                self.destroy_handles(dev);
                Ok(())
            }
            WaitOutcome::StillInFlight(err) => Err(Box::new((self, err))),
        }
    }

    /// Drains the graphics queue via `vkQueueWaitIdle` and destroys swapchain/sync handles.
    pub(crate) fn try_destroy(self, ctx: &VkHeadlessContext) -> Result<(), Box<(Self, E)>> {
        self.try_destroy_with_wait(ctx, |dev, queue| {
            // SAFETY: Single-owner teardown drain on `queue` before destroying swapchain/syncs.
            unsafe { dev.queue_wait_idle(queue) }
        })
    }
}

fn alloc_swapchain_sync(
    dev: &ash::Device,
    image_count: usize,
) -> Res<(Vec<vk::Semaphore>, vk::Fence)> {
    let mut sems = Vec::with_capacity(image_count);
    let sem_info = vk::SemaphoreCreateInfo::default();
    for _ in 0..image_count {
        // SAFETY: `dev` is a live logical device; creates one binary semaphore per image.
        match unsafe { dev.create_semaphore(&sem_info, None) } {
            Ok(s) => sems.push(s),
            Err(e) => {
                for s in sems {
                    // SAFETY: Cleanup of freshly created unused semaphore on `dev`.
                    unsafe { dev.destroy_semaphore(s, None) };
                }
                return Err(vk_err("vkCreateSemaphore", e));
            }
        }
    }
    // SAFETY: `dev` is a live logical device; creates unsignaled acquire fence.
    let fence = match unsafe { dev.create_fence(&vk::FenceCreateInfo::default(), None) } {
        Ok(f) => f,
        Err(e) => {
            for s in sems {
                // SAFETY: Cleanup of freshly created unused semaphore on `dev`.
                unsafe { dev.destroy_semaphore(s, None) };
            }
            return Err(vk_err("vkCreateFence", e));
        }
    };
    Ok((sems, fence))
}

fn query_surface_params(
    h: &crate::context::VkContextHandles,
    width: u32,
    height: u32,
    format: PixelFormat,
    max_image_dimension_2d: u32,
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
    select_swapchain_surface_params(
        &caps,
        &fmts,
        &modes,
        width,
        height,
        format,
        max_image_dimension_2d,
    )
}

/// Ensures `slot` holds an active swapchain matching `(width, height, format)` atomically with `hook`.
pub(crate) fn ensure_swapchain(
    ctx: &VkHeadlessContext,
    slot: &mut Option<HeadlessSwapchain>,
    hook: &mut SwapchainHookState,
    width: u32,
    height: u32,
    format: PixelFormat,
) -> Res<()> {
    let expected_phase = SwapchainHookPhase::Active {
        format,
        width,
        height,
    };
    if hook.phase() == expected_phase
        && slot
            .as_ref()
            .is_some_and(|s| (s.width, s.height, s.format) == (width, height, format))
    {
        return Ok(());
    }
    let (h, dev) = dev_handles(ctx)?;
    let max_dim = ctx.policy().caps.max_image_dimension_2d;
    let p = query_surface_params(h, width, height, format, max_dim)?;

    let mut next_hook = *hook;
    let had_old = slot.is_some();
    if had_old {
        next_hook.suspend();
        next_hook.begin_resize(format, width, height, false)?;
    } else {
        next_hook.create(format, width, height, false)?;
    }

    if had_old {
        // SAFETY: Queue drain on `h.queue` before retiring `old_swapchain` (VUID-01282/05149);
        // fails closed before mutating `slot` or `hook` if `vkQueueWaitIdle` returns an error.
        unsafe { dev.queue_wait_idle(h.queue) }.map_err(|e| vk_err("vkQueueWaitIdle", e))?;
    }
    let old = slot.take();
    let loader = ash::khr::swapchain::Device::new(&h.instance, dev);
    let sc_info = vk::SwapchainCreateInfoKHR::default()
        .surface(h.surface)
        .min_image_count(p.min_image_count)
        .image_format(p.format)
        .image_color_space(p.color_space)
        .image_extent(p.extent)
        .image_array_layers(1)
        .image_usage(vk::ImageUsageFlags::TRANSFER_DST)
        .image_sharing_mode(vk::SharingMode::EXCLUSIVE)
        .pre_transform(p.pre_transform)
        .composite_alpha(p.composite_alpha)
        .present_mode(p.present_mode)
        .clipped(true)
        .old_swapchain(
            old.as_ref()
                .map_or(vk::SwapchainKHR::null(), |o| o.swapchain),
        );
    // SAFETY: `dev` and `h.surface` are live, surface params passed negotiation, and `old` queue is idle.
    let create_res = unsafe { loader.create_swapchain(&sc_info, None) }
        .map_err(|e| vk_err("vkCreateSwapchainKHR", e));
    // Spec: `oldSwapchain` is retired unconditionally regardless of `vkCreateSwapchainKHR` outcome.
    if let Some(old_sc) = old {
        old_sc.destroy_handles(dev);
    }
    let swapchain = match create_res {
        Ok(sc) => sc,
        Err(e) => {
            if had_old {
                hook.suspend();
            }
            return Err(e);
        }
    };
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
            if had_old {
                hook.suspend();
            }
            return Err(vk_err("vkGetSwapchainImagesKHR", e));
        }
    };
    let (render_finished, acquire_fence) = match alloc_swapchain_sync(dev, images.len()) {
        Ok(sync) => sync,
        Err(e) => {
            // SAFETY: Cleanup of newly created swapchain on `dev` after sync allocation failure.
            unsafe { loader.destroy_swapchain(swapchain, None) };
            if had_old {
                hook.suspend();
            }
            return Err(e);
        }
    };
    *hook = next_hook;
    *slot = Some(HeadlessSwapchain {
        loader,
        swapchain,
        images,
        render_finished,
        acquire_fence,
        width,
        height,
        format,
        vk_format: p.format,
    });
    Ok(())
}

#[cfg(test)]
mod tests {
    use std::ops::BitOr;

    use ash::vk;
    use viberden_gpu_core::PixelFormat;

    use super::{
        HeadlessSwapchain, SwapchainSurfaceParams, ensure_swapchain,
        select_swapchain_surface_params, validate_present_format_features,
    };
    use crate::{
        SwapchainHookPhase, SwapchainHookState, VkBackendError, VkHeadlessConfig, VkHeadlessContext,
    };

    fn val_ctx() -> VkHeadlessContext {
        VkHeadlessContext::new(&VkHeadlessConfig {
            require_validation: true,
            extra_instance_extensions: Vec::new(),
            extra_device_extensions: Vec::new(),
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
                min_image_count: 2,
                extent: vk::Extent2D {
                    width: 64,
                    height: 32,
                },
                pre_transform: vk::SurfaceTransformFlagsKHR::IDENTITY,
                composite_alpha: vk::CompositeAlphaFlagsKHR::OPAQUE,
                present_mode: vk::PresentModeKHR::FIFO,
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

    #[test]
    fn headless_swapchain_create_reuse_and_resize_on_llvmpipe() {
        let ctx = val_ctx();
        let mut slot: Option<HeadlessSwapchain> = None;
        let mut hook = SwapchainHookState::new();

        // First create.
        ensure_swapchain(&ctx, &mut slot, &mut hook, 64, 64, PixelFormat::Rgba8Unorm).unwrap();
        assert_eq!(hook.create_count(), 1);
        assert_eq!(
            hook.phase(),
            SwapchainHookPhase::Active {
                format: PixelFormat::Rgba8Unorm,
                width: 64,
                height: 64,
            }
        );
        let first_handle = slot.as_ref().unwrap().swapchain;
        assert_ne!(slot.as_ref().unwrap().images.len(), 0);
        assert_eq!(
            slot.as_ref().unwrap().render_finished.len(),
            slot.as_ref().unwrap().images.len()
        );
        assert_ne!(slot.as_ref().unwrap().acquire_fence, vk::Fence::null());

        // Same extent/format while Active is a no-op reuse.
        ensure_swapchain(&ctx, &mut slot, &mut hook, 64, 64, PixelFormat::Rgba8Unorm).unwrap();
        assert_eq!(hook.create_count(), 1);
        assert_eq!(slot.as_ref().unwrap().swapchain, first_handle);

        // Resize height only, then resize width only (each retires `old_swapchain`).
        ensure_swapchain(&ctx, &mut slot, &mut hook, 64, 96, PixelFormat::Rgba8Unorm).unwrap();
        assert_eq!(hook.suspend_count(), 1);
        assert_eq!(hook.create_count(), 2);
        ensure_swapchain(&ctx, &mut slot, &mut hook, 128, 96, PixelFormat::Rgba8Unorm).unwrap();
        assert_eq!(hook.suspend_count(), 2);
        assert_eq!(hook.create_count(), 3);
        assert_eq!(
            hook.phase(),
            SwapchainHookPhase::Active {
                format: PixelFormat::Rgba8Unorm,
                width: 128,
                height: 96,
            }
        );

        // Suspended hook with live slot recreates rather than silently reusing.
        hook.suspend();
        ensure_swapchain(&ctx, &mut slot, &mut hook, 128, 96, PixelFormat::Rgba8Unorm).unwrap();
        assert_eq!(hook.create_count(), 4);

        slot.take()
            .unwrap()
            .try_destroy(&ctx)
            .map_err(|b| b.1)
            .unwrap();
        hook.suspend();
        hook.detach().unwrap();

        let report = ctx.finish().unwrap();
        assert_eq!(report.error_count, 0);
    }

    #[test]
    fn headless_swapchain_rejects_oversized_and_invalid_hook_states_on_llvmpipe() {
        let ctx = val_ctx();
        let max_dim = ctx.policy().caps.max_image_dimension_2d;
        let mut slot: Option<HeadlessSwapchain> = None;
        let mut hook = SwapchainHookState::new();

        // Invalid format and zero extent fail closed without mutating hook state.
        assert_eq!(
            ensure_swapchain(&ctx, &mut slot, &mut hook, 64, 64, PixelFormat::Rgb565Unorm),
            Err(VkBackendError::UnsupportedSwapchainFormat(
                PixelFormat::Rgb565Unorm
            ))
        );
        assert_eq!(
            ensure_swapchain(&ctx, &mut slot, &mut hook, 0, 64, PixelFormat::Rgba8Unorm),
            Err(VkBackendError::InvalidSwapchainExtent {
                width: 0,
                height: 64
            })
        );
        assert_eq!(hook.phase(), SwapchainHookPhase::Detached);
        assert!(slot.is_none());

        ensure_swapchain(&ctx, &mut slot, &mut hook, 64, 64, PixelFormat::Rgba8Unorm).unwrap();
        let active_handle = slot.as_ref().unwrap().swapchain;

        // Oversized resize above `max_image_dimension_2d` leaves `slot` and `hook` intact ([B2]).
        let over = max_dim.saturating_add(1);
        for (w, h) in [(over, 64), (64, over)] {
            assert_eq!(
                ensure_swapchain(&ctx, &mut slot, &mut hook, w, h, PixelFormat::Rgba8Unorm),
                Err(VkBackendError::InvalidSwapchainExtent {
                    width: w,
                    height: h
                })
            );
            assert_eq!(slot.as_ref().unwrap().swapchain, active_handle);
            assert_eq!(hook.create_count(), 1);
            assert_eq!(hook.suspend_count(), 0);
        }

        // Same extent with unsupported format must NOT hit reuse fast-path.
        assert_eq!(
            ensure_swapchain(&ctx, &mut slot, &mut hook, 64, 64, PixelFormat::Bgra8Unorm),
            Err(VkBackendError::UnsupportedSwapchainFormat(
                PixelFormat::Bgra8Unorm
            ))
        );
        assert_eq!(hook.create_count(), 1);

        // Detached hook with live slot rejects fail-closed leaving `slot` intact.
        let mut detached_hook = SwapchainHookState::new();
        assert_eq!(
            ensure_swapchain(
                &ctx,
                &mut slot,
                &mut detached_hook,
                48,
                48,
                PixelFormat::Rgba8Unorm
            ),
            Err(VkBackendError::SwapchainStateViolation(
                "begin_resize_while_detached"
            ))
        );
        assert_eq!(slot.as_ref().unwrap().swapchain, active_handle);

        // Destroy + Active hook with empty slot rejects (`SwapchainNotSuspended`); suspend + recreate passes.
        slot.take()
            .unwrap()
            .try_destroy(&ctx)
            .map_err(|b| b.1)
            .unwrap();
        assert_eq!(
            ensure_swapchain(&ctx, &mut slot, &mut hook, 48, 48, PixelFormat::Rgba8Unorm),
            Err(VkBackendError::SwapchainNotSuspended)
        );
        assert!(slot.is_none());
        hook.suspend();
        ensure_swapchain(&ctx, &mut slot, &mut hook, 48, 48, PixelFormat::Rgba8Unorm).unwrap();
        assert_eq!(hook.create_count(), 2);

        slot.take()
            .unwrap()
            .try_destroy(&ctx)
            .map_err(|b| b.1)
            .unwrap();
        hook.suspend();
        hook.detach().unwrap();

        let report = ctx.finish().unwrap();
        assert_eq!(report.error_count, 0);
    }

    #[test]
    fn try_destroy_with_wait_retains_on_in_flight_and_destroys_on_device_lost_and_idle() {
        let ctx = val_ctx();
        let mut slot: Option<HeadlessSwapchain> = None;
        let mut hook = SwapchainHookState::new();

        ensure_swapchain(&ctx, &mut slot, &mut hook, 64, 64, PixelFormat::Rgba8Unorm).unwrap();
        let sc = slot.take().unwrap();
        let orig_handle = sc.swapchain;

        // StillInFlight returns `Err(Box::new((sc, err)))` without destroying the swapchain.
        let (sc_kept, err) = *sc
            .try_destroy_with_wait(&ctx, |_, _| Err(vk::Result::ERROR_OUT_OF_HOST_MEMORY))
            .err()
            .unwrap();
        assert_eq!(sc_kept.swapchain, orig_handle);
        assert_eq!(
            err,
            VkBackendError::VulkanApi {
                op: "vkQueueWaitIdle",
                code: vk::Result::ERROR_OUT_OF_HOST_MEMORY.as_raw(),
            }
        );

        // Subsequent real `try_destroy` drains and frees all swapchain handles cleanly.
        sc_kept.try_destroy(&ctx).map_err(|b| b.1).unwrap();
        hook.suspend();

        // DeviceLost destroys swapchain handles cleanly (permitted by Vulkan spec).
        ensure_swapchain(&ctx, &mut slot, &mut hook, 64, 64, PixelFormat::Rgba8Unorm).unwrap();
        let sc2 = slot.take().unwrap();
        sc2.try_destroy_with_wait(&ctx, |dev, q| {
            // SAFETY: Real queue idle before returning synthetic `ERROR_DEVICE_LOST` in test.
            unsafe { dev.queue_wait_idle(q) }.unwrap();
            Err(vk::Result::ERROR_DEVICE_LOST)
        })
        .map_err(|b| b.1)
        .unwrap();
        hook.suspend();
        hook.detach().unwrap();

        assert_eq!(ctx.finish().unwrap().error_count, 0);
    }
}
