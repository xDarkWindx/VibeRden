//! Viewports, scissors and resolution scaling.

use ash::vk;
use viberden_session::{Extent2D, ResolutionScale};

use super::Res;
use super::limits::Maxwell3dDeviceLimits;
use crate::VkBackendError as E;
use crate::maxwell_3d_state::{f32_to_z24, z24_to_f32};

/// Viewport state for a Maxwell 3D draw.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Maxwell3dViewport {
    pub x: f32,
    pub y: f32,
    pub width: f32,
    pub height: f32,
    pub min_depth: f32,
    pub max_depth: f32,
}

impl Maxwell3dViewport {
    /// Full-target viewport covering `0..width`, `0..height`, depth `0.0..1.0`.
    pub fn full_target(width: u32, height: u32) -> Res<Self> {
        let to_f = |v: u32| {
            u16::try_from(v)
                .map(f32::from)
                .map_err(|_| E::RecorderStateViolation("viewport_exceeds_u16_max"))
        };
        Ok(Self {
            x: 0.0,
            y: 0.0,
            width: to_f(width)?,
            height: to_f(height)?,
            min_depth: 0.0,
            max_depth: 1.0,
        })
    }

    pub(crate) fn to_vk_against(self, limits: &Maxwell3dDeviceLimits) -> Res<vk::Viewport> {
        let min_b = f64::from(limits.viewport_bounds_range[0]);
        let max_b = f64::from(limits.viewport_bounds_range[1]);
        let x = f64::from(self.x);
        let y = f64::from(self.y);
        let raw_w = f64::from(self.width);
        let raw_h = f64::from(self.height);
        if !(self.min_depth >= 0.0
            && self.min_depth <= 1.0
            && self.max_depth >= 0.0
            && self.max_depth <= 1.0
            && x.is_finite()
            && y.is_finite()
            && raw_w > 0.0
            && raw_h != 0.0
            && raw_w.is_finite()
            && raw_h.is_finite())
        {
            return Err(E::RecorderStateViolation("invalid_viewport"));
        }
        let max_w = f64::from(limits.max_viewport_dimensions[0]);
        let max_h = f64::from(limits.max_viewport_dimensions[1]);
        let w = raw_w.min(max_w);
        let h = if raw_h < 0.0 {
            raw_h.max(-max_h)
        } else {
            raw_h.min(max_h)
        };
        let x_end = x + w;
        let y_end = y + h;
        if !(x >= min_b
            && x_end <= max_b
            && y >= min_b
            && y <= max_b
            && y_end >= min_b
            && y_end <= max_b)
        {
            return Err(E::RecorderStateViolation("invalid_viewport"));
        }
        #[expect(
            clippy::cast_possible_truncation,
            reason = "clamped viewport dimensions are within max_viewport_dimensions (u32) <= f32 range"
        )]
        Ok(vk::Viewport {
            x: self.x,
            y: self.y,
            width: w as f32,
            height: h as f32,
            min_depth: self.min_depth,
            max_depth: self.max_depth,
        })
    }
}

/// Quantizes `VkViewport` depth clamp bounds to exact 24-bit UNORM spacing when emulating
/// `D24_UNORM_S8_UINT` via `D32_SFLOAT_S8_UINT` (`D-Δ14-1`) with `depthClampEnable = true`,
/// keeping post-FS depth clamp (§28.7) bit-exact with quantized depth buffer values.
pub(crate) fn effective_vk_viewport_for_depth_clamp(
    vk_vp: vk::Viewport,
    emulated_d24_via_d32: bool,
    depth_clamp_enable: bool,
) -> vk::Viewport {
    if emulated_d24_via_d32 && depth_clamp_enable {
        vk::Viewport {
            min_depth: z24_to_f32(f32_to_z24(vk_vp.min_depth)),
            max_depth: z24_to_f32(f32_to_z24(vk_vp.max_depth)),
            ..vk_vp
        }
    } else {
        vk_vp
    }
}

/// Scissor rectangle for a Maxwell 3D draw.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Maxwell3dScissor {
    pub x: i32,
    pub y: i32,
    pub width: u32,
    pub height: u32,
}

impl Maxwell3dScissor {
    /// Full-target scissor covering `(0, 0, width, height)`.
    #[must_use]
    pub const fn full_target(width: u32, height: u32) -> Self {
        Self {
            x: 0,
            y: 0,
            width,
            height,
        }
    }

    pub(super) fn to_vk(self) -> Res<vk::Rect2D> {
        if self.x < 0 || self.y < 0 {
            return Err(E::RecorderStateViolation("invalid_scissor"));
        }
        let max_i32 = i64::from(i32::MAX);
        let x_end = i64::from(self.x)
            .checked_add(i64::from(self.width))
            .ok_or(E::RecorderStateViolation("invalid_scissor"))?;
        let y_end = i64::from(self.y)
            .checked_add(i64::from(self.height))
            .ok_or(E::RecorderStateViolation("invalid_scissor"))?;
        if x_end > max_i32 || y_end > max_i32 {
            return Err(E::RecorderStateViolation("invalid_scissor"));
        }
        Ok(vk::Rect2D {
            offset: vk::Offset2D {
                x: self.x,
                y: self.y,
            },
            extent: vk::Extent2D {
                width: self.width,
                height: self.height,
            },
        })
    }
}

/// Validates native viewport/scissor BEFORE scaling, then scales and re-validates against limits (`[B5]`).
pub(super) fn resolve_draw_viewport_and_scissor(
    viewport: Maxwell3dViewport,
    scissor: Maxwell3dScissor,
    scale: ResolutionScale,
    limits: &Maxwell3dDeviceLimits,
) -> Res<(vk::Viewport, vk::Rect2D)> {
    let native_vp = viewport.to_vk_against(limits)?;
    let native_sc = scissor.to_vk()?;
    if scale == ResolutionScale::Native {
        return Ok((native_vp, native_sc));
    }
    let scaled_vp = scale_viewport_for_resolution(viewport, scale).to_vk_against(limits)?;
    let scaled_sc = scale_scissor_for_resolution(scissor, scale).to_vk()?;
    Ok((scaled_vp, scaled_sc))
}

/// Validates a native-space `clear_color_rect` against `native_extent`, scales its endpoints
/// accurately under `scale` (preserving odd edges without exceeding `render_extent`), and returns
/// the Vulkan `vk::Rect2D` in render-target space (`[B6]`, `[D4]`).
pub(super) fn resolve_scaled_clear_rect(
    rect: Maxwell3dScissor,
    native_extent: (u32, u32),
    render_extent: (u32, u32),
    scale: ResolutionScale,
) -> Res<Option<vk::Rect2D>> {
    let x0_i = i64::from(rect.x).max(0);
    let y0_i = i64::from(rect.y).max(0);
    let x1_i = i64::from(rect.x)
        .saturating_add(i64::from(rect.width))
        .min(i64::from(native_extent.0));
    let y1_i = i64::from(rect.y)
        .saturating_add(i64::from(rect.height))
        .min(i64::from(native_extent.1));
    if x1_i <= x0_i || y1_i <= y0_i {
        return Ok(None);
    }
    let x_u32 = u32::try_from(x0_i).map_err(|_| E::RecorderStateViolation("invalid_clear_rect"))?;
    let y_u32 = u32::try_from(y0_i).map_err(|_| E::RecorderStateViolation("invalid_clear_rect"))?;
    let x_end = u64::try_from(x1_i).map_err(|_| E::RecorderStateViolation("invalid_clear_rect"))?;
    let y_end = u64::try_from(y1_i).map_err(|_| E::RecorderStateViolation("invalid_clear_rect"))?;
    if scale == ResolutionScale::Native {
        let clamped = Maxwell3dScissor {
            x: i32::try_from(x_u32).map_err(|_| E::RecorderStateViolation("invalid_clear_rect"))?,
            y: i32::try_from(y_u32).map_err(|_| E::RecorderStateViolation("invalid_clear_rect"))?,
            width: u32::try_from(x_end.saturating_sub(u64::from(x_u32)))
                .map_err(|_| E::RecorderStateViolation("invalid_clear_rect"))?,
            height: u32::try_from(y_end.saturating_sub(u64::from(y_u32)))
                .map_err(|_| E::RecorderStateViolation("invalid_clear_rect"))?,
        };
        return clamped.to_vk().map(Some);
    }
    let spec = scale.spec();
    let num = u64::from(spec.numerator);
    let den = u64::from(spec.denominator);
    let sx0 = u64::from(x_u32)
        .checked_mul(num)
        .and_then(|v| v.checked_div(den))
        .ok_or(E::RecorderStateViolation("invalid_clear_rect"))?;
    let sy0 = u64::from(y_u32)
        .checked_mul(num)
        .and_then(|v| v.checked_div(den))
        .ok_or(E::RecorderStateViolation("invalid_clear_rect"))?;
    let sx1 = x_end
        .checked_mul(num)
        .map(|v| v.div_ceil(den).min(u64::from(render_extent.0)))
        .ok_or(E::RecorderStateViolation("invalid_clear_rect"))?;
    let sy1 = y_end
        .checked_mul(num)
        .map(|v| v.div_ceil(den).min(u64::from(render_extent.1)))
        .ok_or(E::RecorderStateViolation("invalid_clear_rect"))?;
    if sx1 <= sx0 || sy1 <= sy0 {
        return Ok(None);
    }
    let scaled = Maxwell3dScissor {
        x: i32::try_from(sx0).map_err(|_| E::RecorderStateViolation("invalid_clear_rect"))?,
        y: i32::try_from(sy0).map_err(|_| E::RecorderStateViolation("invalid_clear_rect"))?,
        width: u32::try_from(sx1.saturating_sub(sx0))
            .map_err(|_| E::RecorderStateViolation("invalid_clear_rect"))?,
        height: u32::try_from(sy1.saturating_sub(sy0))
            .map_err(|_| E::RecorderStateViolation("invalid_clear_rect"))?,
    };
    scaled.to_vk().map(Some)
}

/// Returns `true` when scaled render target dimensions differ from native guest dimensions.
pub(super) const fn needs_scaled_readback(
    render_w: u32,
    render_h: u32,
    native_w: u32,
    native_h: u32,
) -> bool {
    render_w != native_w || render_h != native_h
}

/// Computes internal render target dimensions `(render_w, render_h)` for a native guest extent
/// under `scale`, failing closed if either native or scaled dimensions violate device limits.
pub(crate) fn scale_session_extent(
    native_w: u32,
    native_h: u32,
    scale: ResolutionScale,
    limits: &Maxwell3dDeviceLimits,
) -> Res<(u32, u32)> {
    limits.validate_target_dimensions(native_w, native_h)?;
    let max_dim = limits
        .max_image_dimension_2d
        .min(limits.max_framebuffer_width)
        .min(limits.max_framebuffer_height);
    let scaled = scale
        .scale_extent(Extent2D::new(native_w, native_h), max_dim)
        .map_err(|_| E::InvalidSwapchainExtent {
            width: native_w,
            height: native_h,
        })?;
    limits.validate_target_dimensions(scaled.width, scaled.height)?;
    Ok((scaled.width, scaled.height))
}

/// Scales a guest viewport proportionally for `scale`, returning the input unchanged for `Native`.
#[must_use]
pub(crate) fn scale_viewport_for_resolution(
    vp: Maxwell3dViewport,
    scale: ResolutionScale,
) -> Maxwell3dViewport {
    if scale == ResolutionScale::Native {
        return vp;
    }
    let spec = scale.spec();
    let factor = f64::from(spec.numerator) / f64::from(spec.denominator);
    let scale_f32 = |v: f32| -> f32 {
        #[expect(
            clippy::cast_possible_truncation,
            reason = "f64->f32 viewport scaling preserves full IEEE-754 single precision"
        )]
        {
            (f64::from(v) * factor) as f32
        }
    };
    Maxwell3dViewport {
        x: scale_f32(vp.x),
        y: scale_f32(vp.y),
        width: scale_f32(vp.width),
        height: scale_f32(vp.height),
        min_depth: vp.min_depth,
        max_depth: vp.max_depth,
    }
}

/// Scales a guest scissor rectangle proportionally for `scale`, returning the input unchanged for `Native`.
#[must_use]
pub(crate) fn scale_scissor_for_resolution(
    sc: Maxwell3dScissor,
    scale: ResolutionScale,
) -> Maxwell3dScissor {
    if scale == ResolutionScale::Native {
        return sc;
    }
    let spec = scale.spec();
    let num = i128::from(spec.numerator);
    let den = i128::from(spec.denominator);
    let sx = i128::from(sc.x)
        .checked_mul(num)
        .and_then(|v| v.checked_div(den))
        .and_then(|v| i32::try_from(v.clamp(i128::from(i32::MIN), i128::from(i32::MAX))).ok())
        .unwrap_or(sc.x);
    let sy = i128::from(sc.y)
        .checked_mul(num)
        .and_then(|v| v.checked_div(den))
        .and_then(|v| i32::try_from(v.clamp(i128::from(i32::MIN), i128::from(i32::MAX))).ok())
        .unwrap_or(sc.y);
    let sw = u32::try_from(
        u64::from(sc.width)
            .saturating_mul(u64::from(spec.numerator))
            .div_ceil(u64::from(spec.denominator)),
    )
    .unwrap_or(u32::MAX);
    let sh = u32::try_from(
        u64::from(sc.height)
            .saturating_mul(u64::from(spec.numerator))
            .div_ceil(u64::from(spec.denominator)),
    )
    .unwrap_or(u32::MAX);
    Maxwell3dScissor {
        x: sx,
        y: sy,
        width: sw,
        height: sh,
    }
}
