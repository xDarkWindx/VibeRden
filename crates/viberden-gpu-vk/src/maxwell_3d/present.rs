//! Window swapchain and presentation.

use std::time::Instant;

use ash::vk;
use ash::vk::ImageLayout as Lay;
use viberden_session::DisplayConfig;

use super::perf::Vk3dPerfAtomics;
use super::{Maxwell3dVkSession, Res, finished_err};
use crate::VkBackendError as E;
use crate::resident_surfaces::{IDENTITY_SWIZZLE, ResidentSurfaceKey};
use crate::resources::dev_handles;
use crate::swapchain::WindowSwapchainParams;
use crate::window_presenter::{PresentedScreenshot, SwapchainPresentStats, WindowSwapchainCore};

#[derive(Debug, Clone)]
pub(super) enum LastPresentedSource {
    None,
    Resident {
        key: ResidentSurfaceKey,
        crop: Option<[u32; 4]>,
        flip_v: bool,
    },
    CpuFallback {
        flip_v: bool,
    },
}

impl Maxwell3dVkSession {
    pub(super) fn wait_swapchain_idle(&mut self) -> Res<()> {
        if let (Some(ctx), Some(sc)) = (self.context.as_ref(), self.swapchain.as_mut()) {
            sc.wait_previous_submit(ctx)?;
        }
        Ok(())
    }

    /// Attaches a direct WSI swapchain presenter sharing this session's single `VkHeadlessContext`.
    pub(crate) fn attach_window_swapchain(
        &mut self,
        hwnd: isize,
        display: DisplayConfig,
    ) -> Res<()> {
        if self.swapchain.is_some() {
            return Ok(());
        }
        let ctx = self.context.as_ref().ok_or_else(finished_err)?;
        let core = WindowSwapchainCore::new(ctx, hwnd, display)?;
        self.swapchain = Some(core);
        Ok(())
    }

    /// Presents with `display` from now on, and repaints the last frame with it if `repaint`.
    ///
    /// Returns `false` when this session hosts no window.
    pub(crate) fn set_window_display(
        &mut self,
        display: DisplayConfig,
        repaint: bool,
    ) -> Res<bool> {
        let Some(core) = self.swapchain.as_mut() else {
            return Ok(false);
        };
        core.set_display(display);
        if repaint {
            self.poll_window_repaint()?;
        }
        Ok(true)
    }

    /// Returns a snapshot of the attached swapchain's presentation telemetry, if present.
    #[must_use]
    pub(crate) fn swapchain_stats(&self) -> Option<SwapchainPresentStats> {
        self.swapchain.as_ref().map(WindowSwapchainCore::stats)
    }

    pub(super) fn present_sample_view_format(format: vk::Format) -> vk::Format {
        // The Win32 swapchain (`R8G8B8A8_UNORM` / `B8G8R8A8_UNORM`, `SRGB_NONLINEAR`) displays
        // sRGB-encoded bytes directly without hardware linear->sRGB encode on store. Sampling an
        // `*_SRGB` resident RT through an `*_SRGB` view decodes sRGB->linear in hardware and
        // causes double-gamma (`c^2.2`) darkening; aliasing to the mutable `*_UNORM` twin preserves
        // the exact sRGB bytes produced by the guest (matching `try_readback_resident_rgba8`).
        match format {
            vk::Format::R8G8B8A8_SRGB => vk::Format::R8G8B8A8_UNORM,
            vk::Format::B8G8R8A8_SRGB => vk::Format::B8G8R8A8_UNORM,
            other => other,
        }
    }

    pub(super) const fn normalize_present_crop(
        crop: Option<[u32; 4]>,
        width: u32,
        height: u32,
    ) -> Option<[u32; 4]> {
        match crop {
            Some([0, 0, cw, ch]) if cw == width && ch == height => None,
            other => other,
        }
    }

    pub(super) fn present_resident_by_key(
        &mut self,
        key: &ResidentSurfaceKey,
        crop: Option<[u32; 4]>,
        flip_v: bool,
        params_override: Option<WindowSwapchainParams>,
        screenshot_out: Option<&mut Option<PresentedScreenshot>>,
    ) -> Res<bool> {
        if !self.deferred_rests.is_empty()
            && self
                .resident_surfaces
                .get(key)
                .is_some_and(|e| e.deferred_leftover)
        {
            self.materialize_deferred_leftover(key)?;
        }
        if screenshot_out.is_some() {
            self.flush_pending_batch_with_cause(super::perf::SubmitCause::Present)?;
        } else {
            self.submit_pending_batch_async_with_cause(super::perf::SubmitCause::Present)?;
        }
        let ctx = self.context.as_ref().ok_or_else(finished_err)?;
        let (_, dev) = dev_handles(ctx)?;
        let (image, view, mut layout, base_format, w, h) = {
            let Some(entry) = self.resident_surfaces.get_mut(key) else {
                return Ok(false);
            };
            let base_format = entry.base_format;
            let view = entry.get_or_create_view(
                dev,
                (
                    Self::present_sample_view_format(base_format),
                    vk::ImageAspectFlags::COLOR,
                    IDENTITY_SWIZZLE,
                    vk::ImageViewType::TYPE_2D,
                ),
            )?;
            (
                entry.image,
                view,
                entry.current_layout,
                base_format,
                key.width,
                key.height,
            )
        };
        self.resident_surfaces.touch(key);
        let eff_crop = Self::normalize_present_crop(crop, w, h);
        let sc = self
            .swapchain
            .as_mut()
            .ok_or(E::SwapchainStateViolation("window_swapchain_not_attached"))?;
        let present_res = if let Some(params) = params_override {
            sc.present_external_image_view_with_params(
                ctx,
                params,
                image,
                view,
                &mut layout,
                base_format,
                w,
                h,
                eff_crop,
                flip_v,
                screenshot_out,
            )
        } else {
            sc.present_external_image_view(
                ctx,
                image,
                view,
                &mut layout,
                base_format,
                w,
                h,
                eff_crop,
                flip_v,
                screenshot_out,
            )
            .map(|()| true)
        };
        if let Some(entry) = self.resident_surfaces.get_mut(key) {
            entry.current_layout = layout;
        }
        if present_res.is_ok() && self.use_general_resident_layout && layout != Lay::GENERAL {
            let cb = self.acquire_batched_command_buffer()?;
            let dev = {
                let ctx = self.context.as_ref().ok_or_else(finished_err)?;
                let (_, dev) = dev_handles(ctx)?;
                dev.clone()
            };
            self.restore_resident_to_general_if_needed(&dev, cb, key);
        }
        present_res
    }

    /// Presents a live resident Color RT directly from VRAM onto the attached swapchain without
    /// CPU readback or swizzle. Returns `Ok(true)` if matched and presented, or `Ok(false)` to
    /// fall back to CPU upload.
    /// Non-destructively reads back a live resident Color RT covering `phys_ranges` into tightly
    /// packed linear `RGBA8888` pixels (without clearing `dirty_on_gpu` or landing to guest RAM).
    #[expect(clippy::similar_names, reason = "w and h pairs of source and output")]
    pub(crate) fn try_readback_resident_rgba8(
        &mut self,
        phys_ranges: &[(u64, u64)],
        width: u32,
        height: u32,
        crop: Option<[u32; 4]>,
        flip_v: bool,
        force_opaque_alpha: bool,
    ) -> Res<Option<(u32, u32, Vec<u8>)>> {
        self.recycle_completed_in_flight_batches(false)?;
        let Some(key) =
            self.resident_surfaces
                .find_presentable_color_key(phys_ranges, width, height)
        else {
            return Ok(None);
        };
        if !self.deferred_rests.is_empty()
            && self
                .resident_surfaces
                .get(&key)
                .is_some_and(|e| e.deferred_leftover)
        {
            self.materialize_deferred_leftover(&key)?;
        }
        let Some(base_format) = self.resident_surfaces.get(&key).and_then(|e| {
            let valid_dims =
                e.key.bpp_bytes == 4 && e.key.depth.max(1) == 1 && e.key.array_layers.max(1) == 1;
            let supported_fmt = matches!(
                e.base_format,
                vk::Format::R8G8B8A8_UNORM
                    | vk::Format::R8G8B8A8_SRGB
                    | vk::Format::B8G8R8A8_UNORM
                    | vk::Format::B8G8R8A8_SRGB
                    | vk::Format::A2B10G10R10_UNORM_PACK32
            );
            (valid_dims && supported_fmt).then_some(e.base_format)
        }) else {
            return Ok(None);
        };
        let (crop_x, crop_y, out_w, out_h) = match crop {
            None => (0usize, 0usize, width, height),
            Some([cx, cy, cw, ch]) => {
                if cw == 0
                    || ch == 0
                    || cx.saturating_add(cw) > width
                    || cy.saturating_add(ch) > height
                {
                    return Ok(None);
                }
                let (Ok(cxu), Ok(cyu)) = (usize::try_from(cx), usize::try_from(cy)) else {
                    return Ok(None);
                };
                (cxu, cyu, cw, ch)
            }
        };
        self.flush_pending_batch()?;
        let Some((linear, _)) = self.readback_resident_surface_by_key(&key)? else {
            return Ok(None);
        };
        let (Ok(w_usize), Ok(out_w_usize), Ok(out_h_usize)) = (
            usize::try_from(width),
            usize::try_from(out_w),
            usize::try_from(out_h),
        ) else {
            return Ok(None);
        };
        let Some(row_bytes) = out_w_usize.checked_mul(4) else {
            return Ok(None);
        };
        let Some(out_len) = row_bytes.checked_mul(out_h_usize) else {
            return Ok(None);
        };
        let mut rgba = vec![0u8; out_len];
        for (dst_y, dst_row) in rgba.chunks_exact_mut(row_bytes).enumerate() {
            let rel_y = if flip_v {
                out_h_usize.saturating_sub(1).saturating_sub(dst_y)
            } else {
                dst_y
            };
            let Some(src_off) = crop_y
                .checked_add(rel_y)
                .and_then(|y| y.checked_mul(w_usize))
                .and_then(|o| o.checked_add(crop_x))
                .and_then(|o| o.checked_mul(4))
            else {
                return Ok(None);
            };
            let Some(src_end) = src_off.checked_add(row_bytes) else {
                return Ok(None);
            };
            let Some(src_row) = linear.get(src_off..src_end) else {
                return Ok(None);
            };
            dst_row.copy_from_slice(src_row);
            let (pixels, _) = dst_row.as_chunks_mut::<4>();
            match base_format {
                vk::Format::R8G8B8A8_UNORM | vk::Format::R8G8B8A8_SRGB => {
                    if force_opaque_alpha {
                        for px in pixels {
                            px[3] = 0xFF;
                        }
                    }
                }
                vk::Format::B8G8R8A8_UNORM | vk::Format::B8G8R8A8_SRGB => {
                    for px in pixels {
                        px.swap(0, 2);
                        if force_opaque_alpha {
                            px[3] = 0xFF;
                        }
                    }
                }
                vk::Format::A2B10G10R10_UNORM_PACK32 => {
                    for px in pixels {
                        let word = u32::from_le_bytes(*px);
                        let r = u8::try_from(
                            (word & 0x3FF).saturating_mul(255).saturating_add(511) / 1023,
                        )
                        .unwrap_or(0);
                        let g = u8::try_from(
                            ((word >> 10) & 0x3FF)
                                .saturating_mul(255)
                                .saturating_add(511)
                                / 1023,
                        )
                        .unwrap_or(0);
                        let b = u8::try_from(
                            ((word >> 20) & 0x3FF)
                                .saturating_mul(255)
                                .saturating_add(511)
                                / 1023,
                        )
                        .unwrap_or(0);
                        let a = if force_opaque_alpha {
                            255
                        } else {
                            match (word >> 30) & 0x3 {
                                0 => 0,
                                1 => 85,
                                2 => 170,
                                _ => 255,
                            }
                        };
                        *px = [r, g, b, a];
                    }
                }
                _ => return Ok(None),
            }
        }
        Ok(Some((out_w, out_h, rgba)))
    }

    pub(crate) fn try_present_resident(
        &mut self,
        phys_ranges: &[(u64, u64)],
        width: u32,
        height: u32,
        crop: Option<[u32; 4]>,
        flip_v: bool,
        screenshot_out: Option<&mut Option<PresentedScreenshot>>,
    ) -> Res<bool> {
        let t_pres = Instant::now();
        if self.swapchain.is_none() {
            return Err(E::SwapchainStateViolation("window_swapchain_not_attached"));
        }
        self.recycle_completed_in_flight_batches(false)?;
        let Some(key) =
            self.resident_surfaces
                .find_presentable_color_key(phys_ranges, width, height)
        else {
            self.flush_pending_batch()?;
            Vk3dPerfAtomics::add_ns(&self.perf.wk_pres_ns, t_pres);
            return Ok(false);
        };
        // The surface may have more rows than the frame.
        let crop = crop.or(Some([0, 0, width, height]));
        let presented = self.present_resident_by_key(&key, crop, flip_v, None, screenshot_out)?;
        if presented {
            self.last_presented = LastPresentedSource::Resident { key, crop, flip_v };
        }
        Vk3dPerfAtomics::add_ns(&self.perf.wk_pres_ns, t_pres);
        Ok(presented)
    }

    /// Presents CPU RGBA8 pixels onto the attached swapchain (fallback when not resident in VRAM).
    pub(crate) fn present_rgba8_fallback(
        &mut self,
        src_rgba: &[u8],
        src_w: u32,
        src_h: u32,
        flip_v: bool,
        screenshot_out: Option<&mut Option<PresentedScreenshot>>,
    ) -> Res<()> {
        let ctx = self.context.as_ref().ok_or_else(finished_err)?;
        let sc = self
            .swapchain
            .as_mut()
            .ok_or(E::SwapchainStateViolation("window_swapchain_not_attached"))?;
        sc.present_rgba8_with_flip(ctx, src_rgba, src_w, src_h, flip_v, screenshot_out)?;
        self.last_presented = LastPresentedSource::CpuFallback { flip_v };
        Ok(())
    }

    /// Polls for idle/paused window resize or out-of-date repaint on the attached swapchain.
    pub(crate) fn poll_window_repaint(&mut self) -> Res<bool> {
        if self.swapchain.is_none() {
            return Ok(false);
        }
        match self.last_presented.clone() {
            LastPresentedSource::None => Ok(false),
            LastPresentedSource::Resident { key, crop, flip_v } => {
                if self.resident_surfaces.get(&key).is_some() {
                    let params = {
                        let ctx = self.context.as_ref().ok_or_else(finished_err)?;
                        let sc = self
                            .swapchain
                            .as_mut()
                            .ok_or(E::SwapchainStateViolation("window_swapchain_not_attached"))?;
                        sc.needs_repaint(ctx, false, false)?
                    };
                    let Some(params) = params else {
                        return Ok(false);
                    };
                    return self.present_resident_by_key(&key, crop, flip_v, Some(params), None);
                }
                let ctx = self.context.as_ref().ok_or_else(finished_err)?;
                let sc = self
                    .swapchain
                    .as_mut()
                    .ok_or(E::SwapchainStateViolation("window_swapchain_not_attached"))?;
                sc.repaint_if_resized_or_requested_with_flip(ctx, false, false, None)
            }
            LastPresentedSource::CpuFallback { flip_v } => {
                let ctx = self.context.as_ref().ok_or_else(finished_err)?;
                let sc = self
                    .swapchain
                    .as_mut()
                    .ok_or(E::SwapchainStateViolation("window_swapchain_not_attached"))?;
                sc.repaint_if_resized_or_requested_with_flip(ctx, false, flip_v, None)
            }
        }
    }

    /// Captures a canonical RGBA8 screenshot of the most recently presented swapchain frame.
    pub(crate) fn capture_window_screenshot(&mut self) -> Res<PresentedScreenshot> {
        if self.swapchain.is_none() {
            return Err(E::SwapchainStateViolation("window_swapchain_not_attached"));
        }
        let mut shot: Option<PresentedScreenshot> = None;
        match self.last_presented.clone() {
            LastPresentedSource::None => {
                return Err(E::SwapchainStateViolation(
                    "no_presented_frame_for_screenshot",
                ));
            }
            LastPresentedSource::Resident { key, crop, flip_v } => {
                if self.resident_surfaces.get(&key).is_some() {
                    let params = {
                        let ctx = self.context.as_ref().ok_or_else(finished_err)?;
                        let sc = self
                            .swapchain
                            .as_mut()
                            .ok_or(E::SwapchainStateViolation("window_swapchain_not_attached"))?;
                        sc.needs_repaint(ctx, true, true)?
                    };
                    if let Some(params) = params {
                        let _ = self.present_resident_by_key(
                            &key,
                            crop,
                            flip_v,
                            Some(params),
                            Some(&mut shot),
                        )?;
                    }
                } else {
                    let ctx = self.context.as_ref().ok_or_else(finished_err)?;
                    let sc = self
                        .swapchain
                        .as_mut()
                        .ok_or(E::SwapchainStateViolation("window_swapchain_not_attached"))?;
                    let _ = sc.repaint_if_resized_or_requested_with_flip(
                        ctx,
                        true,
                        false,
                        Some(&mut shot),
                    )?;
                }
            }
            LastPresentedSource::CpuFallback { flip_v } => {
                let ctx = self.context.as_ref().ok_or_else(finished_err)?;
                let sc = self
                    .swapchain
                    .as_mut()
                    .ok_or(E::SwapchainStateViolation("window_swapchain_not_attached"))?;
                let _ = sc.repaint_if_resized_or_requested_with_flip(
                    ctx,
                    true,
                    flip_v,
                    Some(&mut shot),
                )?;
            }
        }
        shot.ok_or(E::SwapchainStateViolation("screenshot_unavailable"))
    }
}
