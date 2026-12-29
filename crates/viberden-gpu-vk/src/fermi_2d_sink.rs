//! Vulkan 1.3+ execution backend for Fermi 2D (`0x902D`) blits (`VkFermi2dSink`).
//!
//! Bridges Layer 1 [`Fermi2dBlitSink`] to a lazily spawned single-owner Vulkan 1.3 worker thread
//! executing linear and Tegra block-linear (`GOB`) 2D blits via `vkCmdBlitImage` with format
//! conversion, nearest/bilinear filtering, clip-rectangle intersection, and GOB-padding-preserving
//! readback.

use std::fmt;
use std::ops::BitOr;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{self, SyncSender};
use std::thread::{self, JoinHandle};

use ash::vk;
use viberden_gpu_core::maxwell::{
    BlockLinearSubrect, BlockLinearSurfaceDesc, Fermi2dBlitSink, Fermi2dFilter, Fermi2dOperation,
    Fermi2dOrigin, Fermi2dRect, Fermi2dSurface, Fermi2dSurfaceLayout, GpuExecError, GpuMemoryBus,
    Maxwell2dBlitOp, block_linear_footprint_bytes, swizzle_subrect_with_gob_swap,
    unswizzle_subrect_with_gob_swap,
};
use viberden_hw_spec::maxwell::MaxwellRtFormat;
use viberden_types::GpuVAddr;

use crate::cmd_ops::{WaitOutcome, classify_wait_result};
use crate::maxwell_3d::map_rt_format_to_vk;
use crate::maxwell_3d_sink::check_surface_limit;
use crate::resources::{VkBufferEntry, VkTransferImage};
use crate::{ValidationReport, VkBackendError as E, VkHeadlessConfig, VkHeadlessContext};

type Res<T> = Result<T, E>;
type Lay = vk::ImageLayout;
type Stg = vk::PipelineStageFlags;
type Acc = vk::AccessFlags;
type BufUse = vk::BufferUsageFlags;
type Mpf = vk::MemoryPropertyFlags;

const COLOR_SUBRESOURCE: vk::ImageSubresourceRange = vk::ImageSubresourceRange {
    aspect_mask: vk::ImageAspectFlags::COLOR,
    base_mip_level: 0,
    level_count: 1,
    base_array_layer: 0,
    layer_count: 1,
};

const COLOR_LAYERS: vk::ImageSubresourceLayers = vk::ImageSubresourceLayers {
    aspect_mask: vk::ImageAspectFlags::COLOR,
    mip_level: 0,
    base_array_layer: 0,
    layer_count: 1,
};

fn vk_err(op: &'static str, err: vk::Result) -> E {
    E::VulkanApi {
        op,
        code: err.as_raw(),
    }
}

/// Configuration for [`VkFermi2dSink`].
#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub struct VkFermi2dSinkConfig {
    /// Enable `VK_LAYER_KHRONOS_validation` on the dedicated 2D blit worker context.
    pub validation: bool,
    /// Optional ASCII case-insensitive substring filter for Vulkan adapter selection (`--gpu`).
    pub device_name_filter: Option<String>,
    /// Apply Turing/Ampere intra-GOB bit 5 <-> bit 6 swap on block-linear surfaces (Switch 2).
    pub turing_gob_swap: bool,
}

/// Numeric class of a `vk::Format` for `vkCmdBlitImage` compatibility (`VUID-00229/00230/00231`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Fermi2dFormatClass {
    NormalizedOrFloat,
    Uint,
    Sint,
}

const fn vk_format_numeric_class(fmt: vk::Format) -> Fermi2dFormatClass {
    match fmt {
        vk::Format::R8_UINT
        | vk::Format::R16_UINT
        | vk::Format::R32_UINT
        | vk::Format::R8G8_UINT
        | vk::Format::R16G16_UINT
        | vk::Format::R32G32_UINT
        | vk::Format::R8G8B8A8_UINT
        | vk::Format::R16G16B16A16_UINT
        | vk::Format::R32G32B32A32_UINT
        | vk::Format::A2B10G10R10_UINT_PACK32 => Fermi2dFormatClass::Uint,
        vk::Format::R8_SINT
        | vk::Format::R16_SINT
        | vk::Format::R32_SINT
        | vk::Format::R8G8_SINT
        | vk::Format::R16G16_SINT
        | vk::Format::R32G32_SINT
        | vk::Format::R8G8B8A8_SINT
        | vk::Format::R16G16B16A16_SINT
        | vk::Format::R32G32B32A32_SINT => Fermi2dFormatClass::Sint,
        _ => Fermi2dFormatClass::NormalizedOrFloat,
    }
}

/// Validates `vkCmdBlitImage` numeric class equivalence (`VUID-00229/00230/00231`):
/// `Uint`↔`Uint`, `Sint`↔`Sint`, and normalized/float↔normalized/float only.
pub(crate) fn validate_fermi2d_format_class_pair(
    src_fmt: vk::Format,
    dst_fmt: vk::Format,
) -> Result<(), GpuExecError> {
    if vk_format_numeric_class(src_fmt) != vk_format_numeric_class(dst_fmt) {
        return Err(GpuExecError::UnsupportedOp {
            op: "fermi2d_cross_class_format",
        });
    }
    Ok(())
}

/// Maps a raw Maxwell `RenderTargetFormat` code to `(vk::Format, bytes_per_pixel)`, failing closed
/// on unsupported or unknown formats.
pub(crate) fn map_fermi2d_format_to_vk(raw_format: u32) -> Result<(vk::Format, u32), GpuExecError> {
    let rt_fmt = MaxwellRtFormat::from_raw(raw_format).ok_or(GpuExecError::UnsupportedOp {
        op: "fermi2d_format",
    })?;
    let vk_fmt = map_rt_format_to_vk(rt_fmt);
    if vk_fmt == vk::Format::UNDEFINED {
        return Err(GpuExecError::UnsupportedOp {
            op: "fermi2d_format",
        });
    }
    Ok((vk_fmt, rt_fmt.bytes_per_pixel()))
}

/// Computes the linear or block-linear byte footprint of a [`Fermi2dSurface`] in guest memory.
pub fn fermi2d_surface_footprint_bytes(surf: &Fermi2dSurface) -> Result<u64, GpuExecError> {
    let (_, bpp) = map_fermi2d_format_to_vk(surf.format)?;
    let row_bytes = surf
        .width
        .checked_mul(bpp)
        .ok_or(GpuExecError::InvalidSurface("fermi2d_size_overflow"))?;
    match surf.layout {
        Fermi2dSurfaceLayout::Linear { pitch } => u64::from(pitch)
            .checked_mul(u64::from(surf.height))
            .ok_or(GpuExecError::InvalidSurface("fermi2d_size_overflow")),
        Fermi2dSurfaceLayout::BlockLinear {
            block_height_log2,
            block_depth_log2,
        } => viberden_gpu_core::maxwell::BlockLinearRuns::new(
            row_bytes,
            surf.height,
            1,
            block_height_log2,
            block_depth_log2,
        )
        .map(|runs| runs.extent().get())
        .map_err(|_| GpuExecError::InvalidSurface("fermi2d_size_overflow")),
    }
}

fn intersect_rects(a: Fermi2dRect, b: Fermi2dRect) -> Option<Fermi2dRect> {
    let x0 = a.x0.max(b.x0);
    let y0 = a.y0.max(b.y0);
    let x1 = a.x1.min(b.x1);
    let y1 = a.y1.min(b.y1);
    if x0 < x1 && y0 < y1 {
        Some(Fermi2dRect { x0, y0, x1, y1 })
    } else {
        None
    }
}

/// Where `vkCmdBlitImage` has to read one axis of a blit, `[start, end)` in whole source texels, for
/// the destination pixels `from..to` counted from the start of the rectangle.
///
/// Vulkan samples pixel `d` at `start + (d + 0.5) * step`. The engine samples it at
/// `src_0 + d * step`, plus half a texel for [`Fermi2dOrigin::Center`].
fn source_span(
    (src_0, step): (i64, i64),
    origin: Fermi2dOrigin,
    (from, to): (u32, u32),
    limit: u32,
) -> Result<(i32, i32), GpuExecError> {
    let (src_0, step) = (i128::from(src_0), i128::from(step));
    let at = |start: i128, pixel: u32| start.saturating_add(step.saturating_mul(i128::from(pixel)));
    let (start, end) = match origin {
        // A start or an end between two texels can only be approached (Vibeden `fermi_2d.cpp:79-99`):
        // `floor(step / 2)` whole texels stand for the half step, and the length is rounded, since
        // drivers cut the step off after a few digits.
        Fermi2dOrigin::Corner => {
            let start = at(src_0.saturating_sub((step >> 33) << 32), from) >> 32;
            let len = at(0, to).saturating_sub(at(0, from));
            let texels = len.saturating_add((1 << 31) - 1) >> 32;
            (start, start.saturating_add(texels))
        }
        Fermi2dOrigin::Center => {
            let start = src_0.saturating_add(1 << 31).saturating_sub(step >> 1);
            (whole_texel(at(start, from))?, whole_texel(at(start, to))?)
        }
    };
    if start.min(end) < 0 || start.max(end) > i128::from(limit) {
        return Err(GpuExecError::InvalidSurface("fermi2d_src_coord_oob"));
    }
    let to_i32 = |texel: i128| {
        i32::try_from(texel).map_err(|_| GpuExecError::InvalidSurface("fermi2d_coord_overflow"))
    };
    Ok((to_i32(start)?, to_i32(end)?))
}

/// The texel boundary that a 32.32 coordinate stands on.
///
/// The step is rounded, so the far end of a wide blit is off by a little. Samplers place a sample
/// with 8 bits below the texel; anything farther from a boundary would show and is refused.
fn whole_texel(coord: i128) -> Result<i128, GpuExecError> {
    const SAMPLER_PRECISION: i128 = 1 << 24;
    let nearest = coord.saturating_add(1 << 31) >> 32;
    if coord.abs_diff(nearest << 32) > SAMPLER_PRECISION.unsigned_abs() {
        return Err(GpuExecError::UnsupportedOp {
            op: "fermi2d_fractional_src_coord",
        });
    }
    Ok(nearest)
}

pub(crate) type BlitOffsetPair = ([vk::Offset3D; 2], [vk::Offset3D; 2]);

/// Validates blit parameters, applies `clip_rect`, and computes Vulkan `[src_offsets, dst_offsets]`.
/// Returns `Ok(None)` when `clip_rect` yields an empty destination intersection (clean no-op).
pub(crate) fn compute_fermi2d_blit_regions(
    op: &Maxwell2dBlitOp,
) -> Result<Option<BlitOffsetPair>, GpuExecError> {
    match op.operation {
        Fermi2dOperation::SrcCopy | Fermi2dOperation::SrcCopyAnd => {}
    }
    if op.src.width == 0
        || op.src.height == 0
        || op.dst.width == 0
        || op.dst.height == 0
        || op.src.layer >= op.src.depth
        || op.dst.layer >= op.dst.depth
    {
        return Err(GpuExecError::InvalidSurface("fermi2d_invalid_surface_dims"));
    }
    if op.du_dx == 0 || op.dv_dy == 0 {
        return Err(GpuExecError::InvalidSurface("fermi2d_zero_step"));
    }
    if op.dst_rect.x0 >= op.dst_rect.x1
        || op.dst_rect.y0 >= op.dst_rect.y1
        || op.dst_rect.x1 > op.dst.width
        || op.dst_rect.y1 > op.dst.height
    {
        return Err(GpuExecError::InvalidSurface("fermi2d_dst_rect_oob"));
    }

    let clipped_dst = match op.clip_rect {
        Some(clip) => match intersect_rects(op.dst_rect, clip) {
            Some(r) => r,
            None => return Ok(None),
        },
        None => op.dst_rect,
    };

    let columns = (
        clipped_dst.x0.saturating_sub(op.dst_rect.x0),
        clipped_dst.x1.saturating_sub(op.dst_rect.x0),
    );
    let rows = (
        clipped_dst.y0.saturating_sub(op.dst_rect.y0),
        clipped_dst.y1.saturating_sub(op.dst_rect.y0),
    );
    let (left_s, right_s) = source_span((op.src_x0, op.du_dx), op.origin, columns, op.src.width)?;
    let (top_s, bottom_s) = source_span((op.src_y0, op.dv_dy), op.origin, rows, op.src.height)?;
    if left_s == right_s || top_s == bottom_s {
        return Err(GpuExecError::InvalidSurface("fermi2d_degenerate_src_rect"));
    }

    let left_d = i32::try_from(clipped_dst.x0)
        .map_err(|_| GpuExecError::InvalidSurface("fermi2d_coord_overflow"))?;
    let top_d = i32::try_from(clipped_dst.y0)
        .map_err(|_| GpuExecError::InvalidSurface("fermi2d_coord_overflow"))?;
    let right_d = i32::try_from(clipped_dst.x1)
        .map_err(|_| GpuExecError::InvalidSurface("fermi2d_coord_overflow"))?;
    let bottom_d = i32::try_from(clipped_dst.y1)
        .map_err(|_| GpuExecError::InvalidSurface("fermi2d_coord_overflow"))?;

    Ok(Some((
        [
            vk::Offset3D {
                x: left_s,
                y: top_s,
                z: 0,
            },
            vk::Offset3D {
                x: right_s,
                y: bottom_s,
                z: 1,
            },
        ],
        [
            vk::Offset3D {
                x: left_d,
                y: top_d,
                z: 0,
            },
            vk::Offset3D {
                x: right_d,
                y: bottom_d,
                z: 1,
            },
        ],
    )))
}

pub(crate) fn read_fermi2d_surface_layer(
    surf: &Fermi2dSurface,
    bpp: u32,
    bus: &mut dyn GpuMemoryBus,
) -> Result<Vec<u8>, GpuExecError> {
    read_fermi2d_surface_layer_with_gob_swap(surf, bpp, false, bus)
}

pub(crate) fn read_fermi2d_surface_layer_with_gob_swap(
    surf: &Fermi2dSurface,
    bpp: u32,
    turing_gob_swap: bool,
    bus: &mut dyn GpuMemoryBus,
) -> Result<Vec<u8>, GpuExecError> {
    let row_bytes = surf
        .width
        .checked_mul(bpp)
        .ok_or(GpuExecError::InvalidSurface("fermi2d_size_overflow"))?;
    let total_linear = usize::try_from(row_bytes)
        .ok()
        .and_then(|r| r.checked_mul(usize::try_from(surf.height).ok()?))
        .ok_or(GpuExecError::InvalidSurface("fermi2d_size_overflow"))?;
    check_surface_limit(total_linear)?;

    match surf.layout {
        Fermi2dSurfaceLayout::Linear { pitch } => {
            if pitch < row_bytes {
                return Err(GpuExecError::InvalidSurface(
                    "fermi2d_linear_pitch_too_small",
                ));
            }
            let pitch_u64 = u64::from(pitch);
            let row_usize = usize::try_from(row_bytes)
                .map_err(|_| GpuExecError::InvalidSurface("fermi2d_size_overflow"))?;
            let mut out = vec![0u8; total_linear];
            for y in 0..surf.height {
                let y_usize = usize::try_from(y)
                    .map_err(|_| GpuExecError::InvalidSurface("fermi2d_size_overflow"))?;
                let src_va = surf
                    .address
                    .get()
                    .checked_add(u64::from(y).saturating_mul(pitch_u64))
                    .ok_or(GpuExecError::InvalidSurface("fermi2d_va_overflow"))?;
                let dst_start = y_usize
                    .checked_mul(row_usize)
                    .ok_or(GpuExecError::InvalidSurface("fermi2d_size_overflow"))?;
                let dst_end = dst_start
                    .checked_add(row_usize)
                    .ok_or(GpuExecError::InvalidSurface("fermi2d_size_overflow"))?;
                let dst_row = out
                    .get_mut(dst_start..dst_end)
                    .ok_or(GpuExecError::InvalidSurface("fermi2d_size_overflow"))?;
                bus.read_gpu(GpuVAddr::new(src_va), dst_row)?;
            }
            Ok(out)
        }
        Fermi2dSurfaceLayout::BlockLinear {
            block_height_log2,
            block_depth_log2,
        } => {
            let footprint = block_linear_footprint_bytes(
                row_bytes,
                surf.height,
                surf.depth,
                block_height_log2,
                block_depth_log2,
            )?;
            let footprint_usize = usize::try_from(footprint.get())
                .map_err(|_| GpuExecError::InvalidSurface("fermi2d_size_overflow"))?;
            check_surface_limit(footprint_usize)?;
            let mut swizzled = vec![0u8; footprint_usize];
            bus.read_gpu(surf.address, &mut swizzled)?;
            let subrect = BlockLinearSubrect {
                surface: BlockLinearSurfaceDesc {
                    width_bytes: row_bytes,
                    height: surf.height,
                    depth: surf.depth,
                    block_height_log2,
                    block_depth_log2,
                },
                origin_x_bytes: 0,
                origin_y: 0,
                origin_z: surf.layer,
                extent_x_bytes: row_bytes,
                num_lines: surf.height,
                pitch_linear: row_bytes,
                reverse_linear_rows: false,
            };
            let mut out = vec![0u8; total_linear];
            unswizzle_subrect_with_gob_swap(&mut out, &swizzled, subrect, turing_gob_swap)?;
            Ok(out)
        }
    }
}

pub(crate) fn write_fermi2d_surface_layer(
    surf: &Fermi2dSurface,
    bpp: u32,
    linear_pixels: &[u8],
    bus: &mut dyn GpuMemoryBus,
) -> Result<(), GpuExecError> {
    write_fermi2d_surface_layer_with_gob_swap(surf, bpp, linear_pixels, false, bus)
}

pub(crate) fn write_fermi2d_surface_layer_with_gob_swap(
    surf: &Fermi2dSurface,
    bpp: u32,
    linear_pixels: &[u8],
    turing_gob_swap: bool,
    bus: &mut dyn GpuMemoryBus,
) -> Result<(), GpuExecError> {
    let row_bytes = surf
        .width
        .checked_mul(bpp)
        .ok_or(GpuExecError::InvalidSurface("fermi2d_size_overflow"))?;
    let row_usize = usize::try_from(row_bytes)
        .map_err(|_| GpuExecError::InvalidSurface("fermi2d_size_overflow"))?;
    let expected_len = row_usize
        .checked_mul(usize::try_from(surf.height).unwrap_or(usize::MAX))
        .ok_or(GpuExecError::InvalidSurface("fermi2d_size_overflow"))?;
    if linear_pixels.len() != expected_len {
        return Err(GpuExecError::InvalidSurface(
            "fermi2d_readback_len_mismatch",
        ));
    }

    match surf.layout {
        Fermi2dSurfaceLayout::Linear { pitch } => {
            let pitch_u64 = u64::from(pitch);
            for y in 0..surf.height {
                let y_usize = usize::try_from(y)
                    .map_err(|_| GpuExecError::InvalidSurface("fermi2d_size_overflow"))?;
                let dst_va = surf
                    .address
                    .get()
                    .checked_add(u64::from(y).saturating_mul(pitch_u64))
                    .ok_or(GpuExecError::InvalidSurface("fermi2d_va_overflow"))?;
                let src_start = y_usize
                    .checked_mul(row_usize)
                    .ok_or(GpuExecError::InvalidSurface("fermi2d_size_overflow"))?;
                let src_end = src_start
                    .checked_add(row_usize)
                    .ok_or(GpuExecError::InvalidSurface("fermi2d_size_overflow"))?;
                let row_slice = linear_pixels
                    .get(src_start..src_end)
                    .ok_or(GpuExecError::InvalidSurface("fermi2d_size_overflow"))?;
                bus.write_gpu(GpuVAddr::new(dst_va), row_slice)?;
            }
            Ok(())
        }
        Fermi2dSurfaceLayout::BlockLinear {
            block_height_log2,
            block_depth_log2,
        } => {
            let footprint = block_linear_footprint_bytes(
                row_bytes,
                surf.height,
                surf.depth,
                block_height_log2,
                block_depth_log2,
            )?;
            let footprint_usize = usize::try_from(footprint.get())
                .map_err(|_| GpuExecError::InvalidSurface("fermi2d_size_overflow"))?;
            check_surface_limit(footprint_usize)?;
            // Pre-read guest backing so GOB padding and untouched slices are preserved.
            let mut swizzled = vec![0u8; footprint_usize];
            bus.read_gpu(surf.address, &mut swizzled)?;
            let subrect = BlockLinearSubrect {
                surface: BlockLinearSurfaceDesc {
                    width_bytes: row_bytes,
                    height: surf.height,
                    depth: surf.depth,
                    block_height_log2,
                    block_depth_log2,
                },
                origin_x_bytes: 0,
                origin_y: 0,
                origin_z: surf.layer,
                extent_x_bytes: row_bytes,
                num_lines: surf.height,
                pitch_linear: row_bytes,
                reverse_linear_rows: false,
            };
            swizzle_subrect_with_gob_swap(&mut swizzled, linear_pixels, subrect, turing_gob_swap)?;
            bus.write_gpu(surf.address, &swizzled)
        }
    }
}

struct Fermi2dWorkerReq {
    src_vk_format: vk::Format,
    dst_vk_format: vk::Format,
    src_width: u32,
    src_height: u32,
    dst_width: u32,
    dst_height: u32,
    src_offsets: [vk::Offset3D; 2],
    dst_offsets: [vk::Offset3D; 2],
    filter: vk::Filter,
    src_pixels: Vec<u8>,
    dst_initial_pixels: Vec<u8>,
}

enum Fermi2dWorkerMsg {
    Blit {
        req: Box<Fermi2dWorkerReq>,
        reply: SyncSender<Res<Vec<u8>>>,
    },
    Finish {
        reply: SyncSender<Res<ValidationReport>>,
    },
}

struct Fermi2dWorkerHandle {
    tx: mpsc::Sender<Fermi2dWorkerMsg>,
    join: Option<JoinHandle<()>>,
    #[cfg(test)]
    alive: Arc<AtomicBool>,
}

struct BlitTransient {
    src_img: Option<VkTransferImage>,
    dst_img: Option<VkTransferImage>,
    src_buf: Option<VkBufferEntry>,
    dst_init_buf: Option<VkBufferEntry>,
    dst_rb_buf: Option<VkBufferEntry>,
}

impl BlitTransient {
    fn destroy(self, ctx: &VkHeadlessContext) {
        if let Some(b) = self.dst_rb_buf {
            b.destroy(ctx);
        }
        if let Some(b) = self.dst_init_buf {
            b.destroy(ctx);
        }
        if let Some(b) = self.src_buf {
            b.destroy(ctx);
        }
        if let Some(i) = self.dst_img {
            i.destroy(ctx);
        }
        if let Some(i) = self.src_img {
            i.destroy(ctx);
        }
    }
}

fn cmd_barrier(
    dev: &ash::Device,
    cb: vk::CommandBuffer,
    img: vk::Image,
    layouts: (Lay, Lay),
    stages: (Stg, Stg),
    access: (Acc, Acc),
) {
    let barrier = vk::ImageMemoryBarrier::default()
        .old_layout(layouts.0)
        .new_layout(layouts.1)
        .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
        .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
        .image(img)
        .subresource_range(COLOR_SUBRESOURCE)
        .src_access_mask(access.0)
        .dst_access_mask(access.1);
    // SAFETY: `cb` is recording and `img` belongs to `dev`.
    unsafe {
        dev.cmd_pipeline_barrier(
            cb,
            stages.0,
            stages.1,
            vk::DependencyFlags::empty(),
            &[],
            &[],
            std::slice::from_ref(&barrier),
        );
    }
}

fn verify_blit_format_features(
    ctx: &VkHeadlessContext,
    src_fmt: vk::Format,
    dst_fmt: vk::Format,
    filter: vk::Filter,
) -> Res<()> {
    if vk_format_numeric_class(src_fmt) != vk_format_numeric_class(dst_fmt) {
        return Err(E::UnsupportedPacket("fermi2d_cross_class_format"));
    }
    let h = ctx.handles()?;
    // SAFETY: `h.instance` and `h.physical_device` are live Vulkan handles.
    let src_props = unsafe {
        h.instance
            .get_physical_device_format_properties(h.physical_device, src_fmt)
    };
    let mut req_src = vk::FormatFeatureFlags::TRANSFER_DST.bitor(vk::FormatFeatureFlags::BLIT_SRC);
    if filter == vk::Filter::LINEAR {
        req_src = req_src.bitor(vk::FormatFeatureFlags::SAMPLED_IMAGE_FILTER_LINEAR);
    }
    if !src_props.optimal_tiling_features.contains(req_src) {
        return Err(E::UnsupportedPacket("fermi2d_src_format_blit_unsupported"));
    }
    // SAFETY: `h.instance` and `h.physical_device` are live Vulkan handles.
    let dst_props = unsafe {
        h.instance
            .get_physical_device_format_properties(h.physical_device, dst_fmt)
    };
    let req_dst = vk::FormatFeatureFlags::TRANSFER_DST
        .bitor(vk::FormatFeatureFlags::TRANSFER_SRC)
        .bitor(vk::FormatFeatureFlags::BLIT_DST);
    if !dst_props.optimal_tiling_features.contains(req_dst) {
        return Err(E::UnsupportedPacket("fermi2d_dst_format_blit_unsupported"));
    }
    Ok(())
}

/// Returns `true` iff it is safe to destroy the command buffer, fence, and transient images/buffers.
/// Pre-submit failures and `Completed` / `DeviceLost` waits may be torn down; `StillInFlight` must
/// skip teardown so host does not free resources referenced by a live GPU submission (`[B1]`).
const fn should_teardown_blit_resources(
    submitted: bool,
    wait_outcome: Option<&WaitOutcome>,
) -> bool {
    if !submitted {
        return true;
    }
    matches!(
        wait_outcome,
        Some(WaitOutcome::Completed | WaitOutcome::DeviceLost)
    )
}

fn record_fermi2d_commands(
    dev: &ash::Device,
    cb: vk::CommandBuffer,
    req: &Fermi2dWorkerReq,
    tr: &BlitTransient,
) -> Res<()> {
    let src_img = tr
        .src_img
        .as_ref()
        .ok_or(E::RecorderStateViolation("no_src"))?;
    let dst_img = tr
        .dst_img
        .as_ref()
        .ok_or(E::RecorderStateViolation("no_dst"))?;
    let src_buf = tr
        .src_buf
        .as_ref()
        .ok_or(E::RecorderStateViolation("no_sbuf"))?;
    let dst_init = tr
        .dst_init_buf
        .as_ref()
        .ok_or(E::RecorderStateViolation("no_dibuf"))?;
    let dst_rb = tr
        .dst_rb_buf
        .as_ref()
        .ok_or(E::RecorderStateViolation("no_rbuf"))?;

    let begin =
        vk::CommandBufferBeginInfo::default().flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT);
    // SAFETY: `cb` is newly allocated from `cmd_pool`.
    unsafe { dev.begin_command_buffer(cb, &begin) }
        .map_err(|e| vk_err("vkBeginCommandBuffer", e))?;

    cmd_barrier(
        dev,
        cb,
        src_img.image,
        (Lay::UNDEFINED, Lay::TRANSFER_DST_OPTIMAL),
        (Stg::TOP_OF_PIPE, Stg::TRANSFER),
        (Acc::empty(), Acc::TRANSFER_WRITE),
    );
    cmd_barrier(
        dev,
        cb,
        dst_img.image,
        (Lay::UNDEFINED, Lay::TRANSFER_DST_OPTIMAL),
        (Stg::TOP_OF_PIPE, Stg::TRANSFER),
        (Acc::empty(), Acc::TRANSFER_WRITE),
    );

    let src_copy = vk::BufferImageCopy::default()
        .image_subresource(COLOR_LAYERS)
        .image_extent(vk::Extent3D {
            width: req.src_width,
            height: req.src_height,
            depth: 1,
        });
    // SAFETY: `src_buf` holds `req.src_pixels` and `src_img` is in `TRANSFER_DST_OPTIMAL`.
    unsafe {
        dev.cmd_copy_buffer_to_image(
            cb,
            src_buf.buffer,
            src_img.image,
            Lay::TRANSFER_DST_OPTIMAL,
            std::slice::from_ref(&src_copy),
        );
    }
    let dst_copy = vk::BufferImageCopy::default()
        .image_subresource(COLOR_LAYERS)
        .image_extent(vk::Extent3D {
            width: req.dst_width,
            height: req.dst_height,
            depth: 1,
        });
    // SAFETY: `dst_init` holds `req.dst_initial_pixels` and `dst_img` is in `TRANSFER_DST_OPTIMAL`.
    unsafe {
        dev.cmd_copy_buffer_to_image(
            cb,
            dst_init.buffer,
            dst_img.image,
            Lay::TRANSFER_DST_OPTIMAL,
            std::slice::from_ref(&dst_copy),
        );
    }

    cmd_barrier(
        dev,
        cb,
        src_img.image,
        (Lay::TRANSFER_DST_OPTIMAL, Lay::TRANSFER_SRC_OPTIMAL),
        (Stg::TRANSFER, Stg::TRANSFER),
        (Acc::TRANSFER_WRITE, Acc::TRANSFER_READ),
    );
    cmd_barrier(
        dev,
        cb,
        dst_img.image,
        (Lay::TRANSFER_DST_OPTIMAL, Lay::TRANSFER_DST_OPTIMAL),
        (Stg::TRANSFER, Stg::TRANSFER),
        (Acc::TRANSFER_WRITE, Acc::TRANSFER_WRITE),
    );

    let region = vk::ImageBlit::default()
        .src_subresource(COLOR_LAYERS)
        .src_offsets(req.src_offsets)
        .dst_subresource(COLOR_LAYERS)
        .dst_offsets(req.dst_offsets);
    // SAFETY: Both images are in required transfer layouts and regions are validated in-bounds.
    unsafe {
        dev.cmd_blit_image(
            cb,
            src_img.image,
            Lay::TRANSFER_SRC_OPTIMAL,
            dst_img.image,
            Lay::TRANSFER_DST_OPTIMAL,
            std::slice::from_ref(&region),
            req.filter,
        );
    }

    cmd_barrier(
        dev,
        cb,
        dst_img.image,
        (Lay::TRANSFER_DST_OPTIMAL, Lay::TRANSFER_SRC_OPTIMAL),
        (Stg::TRANSFER, Stg::TRANSFER),
        (Acc::TRANSFER_WRITE, Acc::TRANSFER_READ),
    );
    // SAFETY: `dst_img` is in `TRANSFER_SRC_OPTIMAL` and `dst_rb` fits `req.dst_initial_pixels.len()`.
    unsafe {
        dev.cmd_copy_image_to_buffer(
            cb,
            dst_img.image,
            Lay::TRANSFER_SRC_OPTIMAL,
            dst_rb.buffer,
            std::slice::from_ref(&dst_copy),
        );
    }
    // SAFETY: Command buffer recording is balanced.
    unsafe { dev.end_command_buffer(cb) }.map_err(|e| vk_err("vkEndCommandBuffer", e))
}

/// Records, submits, and waits for a `Fermi2D` blit. Returns `(result, still_in_flight)`.
/// On any pre-submit error, `cb` (and `fence` if created) are freed deterministically.
/// On `WaitOutcome::StillInFlight`, `cb`/`fence` are NOT destroyed so GPU memory stays valid.
fn record_and_submit_fermi2d_blit(
    ctx: &VkHeadlessContext,
    cmd_pool: vk::CommandPool,
    req: &Fermi2dWorkerReq,
    tr: &BlitTransient,
) -> (Res<Vec<u8>>, bool) {
    let h = match ctx.handles() {
        Ok(h) => h,
        Err(e) => return (Err(e), false),
    };
    let dev = match h.device() {
        Ok(d) => d,
        Err(e) => return (Err(e), false),
    };
    let Some(dst_rb) = tr.dst_rb_buf.as_ref() else {
        return (Err(E::RecorderStateViolation("no_rbuf")), false);
    };

    let alloc = vk::CommandBufferAllocateInfo::default()
        .command_pool(cmd_pool)
        .level(vk::CommandBufferLevel::PRIMARY)
        .command_buffer_count(1);
    // SAFETY: `dev` and `cmd_pool` are live.
    let cbs = match unsafe { dev.allocate_command_buffers(&alloc) } {
        Ok(cbs) => cbs,
        Err(e) => return (Err(vk_err("vkAllocateCommandBuffers", e)), false),
    };
    let Some(&cb) = cbs.first() else {
        return (Err(E::RecorderStateViolation("no_cb")), false);
    };

    if let Err(e) = record_fermi2d_commands(dev, cb, req, tr) {
        // SAFETY: `cb` was never submitted, so freeing it back to `cmd_pool` is safe.
        unsafe { dev.free_command_buffers(cmd_pool, std::slice::from_ref(&cb)) };
        return (Err(e), false);
    }

    let fence_ci = vk::FenceCreateInfo::default();
    // SAFETY: `dev` is live.
    let fence = match unsafe { dev.create_fence(&fence_ci, None) } {
        Ok(f) => f,
        Err(e) => {
            // SAFETY: `cb` was never submitted.
            unsafe { dev.free_command_buffers(cmd_pool, std::slice::from_ref(&cb)) };
            return (Err(vk_err("vkCreateFence", e)), false);
        }
    };

    let submit = vk::SubmitInfo::default().command_buffers(std::slice::from_ref(&cb));
    // SAFETY: `h.queue`, `cb`, and `fence` belong to `dev` and stay alive until wait completes.
    if let Err(e) = unsafe { dev.queue_submit(h.queue, std::slice::from_ref(&submit), fence) } {
        // SAFETY: Submit failed before GPU accepted `cb` or `fence`.
        unsafe { dev.destroy_fence(fence, None) };
        // SAFETY: Submit failed before GPU accepted `cb`.
        unsafe { dev.free_command_buffers(cmd_pool, std::slice::from_ref(&cb)) };
        return (Err(vk_err("vkQueueSubmit", e)), false);
    }

    // SAFETY: `fence` was just submitted on `h.queue`.
    let wait_raw = unsafe { dev.wait_for_fences(std::slice::from_ref(&fence), true, u64::MAX) };
    let outcome = classify_wait_result("vkWaitForFences", wait_raw);
    if !should_teardown_blit_resources(true, Some(&outcome)) {
        let err = match outcome {
            WaitOutcome::StillInFlight(e) => e,
            WaitOutcome::Completed | WaitOutcome::DeviceLost => {
                vk_err("vkWaitForFences", vk::Result::ERROR_UNKNOWN)
            }
        };
        return (Err(err), true);
    }
    // SAFETY: Wait completed or device is lost; fence is no longer in flight.
    unsafe { dev.destroy_fence(fence, None) };
    // SAFETY: Wait completed or device is lost; command buffer is no longer in flight.
    unsafe { dev.free_command_buffers(cmd_pool, std::slice::from_ref(&cb)) };
    match outcome {
        WaitOutcome::Completed => (dst_rb.read_host(ctx, req.dst_initial_pixels.len()), false),
        WaitOutcome::DeviceLost => (
            Err(vk_err("vkWaitForFences", vk::Result::ERROR_DEVICE_LOST)),
            false,
        ),
        WaitOutcome::StillInFlight(e) => (Err(e), true),
    }
}

fn execute_vk_fermi2d_blit(
    ctx: &VkHeadlessContext,
    cmd_pool: vk::CommandPool,
    req: &Fermi2dWorkerReq,
) -> (Res<Vec<u8>>, bool) {
    if let Err(e) =
        verify_blit_format_features(ctx, req.src_vk_format, req.dst_vk_format, req.filter)
    {
        return (Err(e), false);
    }
    let host_flags = Mpf::HOST_VISIBLE.bitor(Mpf::HOST_COHERENT);
    let mut tr = BlitTransient {
        src_img: None,
        dst_img: None,
        src_buf: None,
        dst_init_buf: None,
        dst_rb_buf: None,
    };
    let setup_res = (|| -> Res<()> {
        let src_len = u64::try_from(req.src_pixels.len())
            .map_err(|_| E::RecorderStateViolation("fermi2d_src_len"))?;
        let dst_len = u64::try_from(req.dst_initial_pixels.len())
            .map_err(|_| E::RecorderStateViolation("fermi2d_dst_len"))?;
        let src_buf = VkBufferEntry::create(ctx, src_len, BufUse::TRANSFER_SRC, host_flags, false)?;
        tr.src_buf = Some(src_buf);
        if let Some(b) = tr.src_buf.as_ref() {
            b.write_host(ctx, &req.src_pixels)?;
        }
        let dst_init =
            VkBufferEntry::create(ctx, dst_len, BufUse::TRANSFER_SRC, host_flags, false)?;
        tr.dst_init_buf = Some(dst_init);
        if let Some(b) = tr.dst_init_buf.as_ref() {
            b.write_host(ctx, &req.dst_initial_pixels)?;
        }
        let dst_rb = VkBufferEntry::create_readback(ctx, dst_len, BufUse::TRANSFER_DST)?;
        tr.dst_rb_buf = Some(dst_rb);
        let src_img =
            VkTransferImage::create(ctx, req.src_width, req.src_height, req.src_vk_format)?;
        tr.src_img = Some(src_img);
        let dst_img =
            VkTransferImage::create(ctx, req.dst_width, req.dst_height, req.dst_vk_format)?;
        tr.dst_img = Some(dst_img);
        Ok(())
    })();
    if let Err(e) = setup_res {
        tr.destroy(ctx);
        return (Err(e), false);
    }
    let (res, still_in_flight) = record_and_submit_fermi2d_blit(ctx, cmd_pool, req, &tr);
    if !still_in_flight {
        tr.destroy(ctx);
    }
    (res, still_in_flight)
}

fn run_fermi2d_worker(
    validation: bool,
    device_name_filter: Option<String>,
    init_tx: &SyncSender<Res<()>>,
    rx: mpsc::Receiver<Fermi2dWorkerMsg>,
    alive: &AtomicBool,
) {
    let cfg = VkHeadlessConfig {
        require_validation: validation,
        extra_instance_extensions: Vec::new(),
        extra_device_extensions: Vec::new(),
        device_name_filter,
    };
    let ctx = match VkHeadlessContext::new(&cfg) {
        Ok(c) => c,
        Err(e) => {
            let _ = init_tx.send(Err(e));
            return;
        }
    };
    let pool_res = (|| -> Res<vk::CommandPool> {
        let h = ctx.handles()?;
        let pool_ci = vk::CommandPoolCreateInfo::default()
            .queue_family_index(h.queue_family_index)
            .flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER);
        let dev = h.device()?;
        // SAFETY: `dev` is live and `queue_family_index` is valid.
        unsafe { dev.create_command_pool(&pool_ci, None) }
            .map_err(|e| vk_err("vkCreateCommandPool", e))
    })();
    let cmd_pool = match pool_res {
        Ok(p) => {
            let _ = init_tx.send(Ok(()));
            p
        }
        Err(e) => {
            let _ = ctx.finish();
            let _ = init_tx.send(Err(e));
            return;
        }
    };

    let mut finish_reply: Option<SyncSender<Res<ValidationReport>>> = None;
    let mut any_still_in_flight = false;
    for msg in rx {
        match msg {
            Fermi2dWorkerMsg::Blit { req, reply } => {
                let (res, in_flight) = execute_vk_fermi2d_blit(&ctx, cmd_pool, &req);
                if in_flight {
                    any_still_in_flight = true;
                }
                let _ = reply.send(res);
            }
            Fermi2dWorkerMsg::Finish { reply } => {
                finish_reply = Some(reply);
                break;
            }
        }
    }
    if !any_still_in_flight
        && let Ok(h) = ctx.handles()
        && let Ok(dev) = h.device()
    {
        // SAFETY: No command buffers remain in flight on this single-owner thread.
        unsafe { dev.destroy_command_pool(cmd_pool, None) };
    }
    let report = ctx.finish();
    alive.store(false, Ordering::Release);
    if let Some(reply) = finish_reply {
        let _ = reply.send(report);
    }
}

/// Safe `Send` Vulkan 1.3+ implementation of [`Fermi2dBlitSink`].
pub struct VkFermi2dSink {
    config: VkFermi2dSinkConfig,
    worker: Option<Fermi2dWorkerHandle>,
    blits_executed: u64,
    last_vk_error: Option<String>,
}

impl fmt::Debug for VkFermi2dSink {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("VkFermi2dSink")
            .field("validation", &self.config.validation)
            .field("worker_spawned", &self.worker.is_some())
            .field("blits_executed", &self.blits_executed)
            .finish_non_exhaustive()
    }
}

const _: fn() = || {
    fn assert_send<T: Send>() {}
    assert_send::<VkFermi2dSink>();
};

impl VkFermi2dSink {
    /// Creates a new [`VkFermi2dSink`] without opening Vulkan or spawning any OS thread.
    #[must_use]
    pub fn new(config: VkFermi2dSinkConfig) -> Self {
        Self {
            config,
            worker: None,
            blits_executed: 0,
            last_vk_error: None,
        }
    }

    /// Cumulative count of non-empty 2D blits executed by this sink.
    #[must_use]
    pub const fn blits_executed(&self) -> u64 {
        self.blits_executed
    }

    /// Most recent Vulkan backend error message recorded by this sink, if any.
    #[must_use]
    pub fn last_vk_error(&self) -> Option<&str> {
        self.last_vk_error.as_deref()
    }

    fn ensure_worker(&mut self) -> Result<&mpsc::Sender<Fermi2dWorkerMsg>, GpuExecError> {
        if self.worker.is_none() {
            let (tx, rx) = mpsc::channel();
            let (init_tx, init_rx) = mpsc::sync_channel(1);
            let validation = self.config.validation;
            let device_name_filter = self.config.device_name_filter.clone();
            let alive = Arc::new(AtomicBool::new(true));
            let alive_worker = Arc::clone(&alive);
            let join = thread::Builder::new()
                .name(String::from("viberden-vk-fermi2d"))
                .spawn(move || {
                    run_fermi2d_worker(validation, device_name_filter, &init_tx, rx, &alive_worker);
                })
                .map_err(|_| GpuExecError::UnsupportedOp {
                    op: "fermi2d_worker_spawn",
                })?;
            match init_rx.recv() {
                Ok(Ok(())) => {
                    self.worker = Some(Fermi2dWorkerHandle {
                        tx,
                        join: Some(join),
                        #[cfg(test)]
                        alive,
                    });
                }
                Ok(Err(e)) => {
                    let _ = join.join();
                    self.last_vk_error = Some(e.to_string());
                    return Err(GpuExecError::UnsupportedOp {
                        op: "fermi2d_vk_init",
                    });
                }
                Err(_) => {
                    let _ = join.join();
                    return Err(GpuExecError::UnsupportedOp {
                        op: "fermi2d_vk_init",
                    });
                }
            }
        }
        self.worker
            .as_ref()
            .map(|w| &w.tx)
            .ok_or(GpuExecError::UnsupportedOp {
                op: "fermi2d_worker_dead",
            })
    }

    /// Returns a human-readable diagnostic reason when [`Self::can_execute_2d_blit`] returns
    /// `false`, or `None` when `op` is eligible for GPU execution.
    #[must_use]
    pub fn explain_2d_blit_reject(&self, op: &Maxwell2dBlitOp) -> Option<String> {
        let reason = match map_fermi2d_format_to_vk(op.src.format) {
            Err(e) => format!("src_format=0x{:x} ({e})", op.src.format),
            Ok((src_vk, _)) => match map_fermi2d_format_to_vk(op.dst.format) {
                Err(e) => format!("dst_format=0x{:x} ({e})", op.dst.format),
                Ok((dst_vk, _)) => match validate_fermi2d_format_class_pair(src_vk, dst_vk) {
                    Err(e) => format!("class_pair({src_vk:?}->{dst_vk:?}): {e}"),
                    Ok(()) => match compute_fermi2d_blit_regions(op) {
                        Err(e) => format!("regions: {e}"),
                        Ok(_) => return None,
                    },
                },
            },
        };
        Some(format!(
            "{reason} src={}x{} fmt=0x{:x} dst={}x{} fmt=0x{:x} origin={:?} filter={:?} du_dx={:#x} dv_dy={:#x} src0=({:#x},{:#x})",
            op.src.width,
            op.src.height,
            op.src.format,
            op.dst.width,
            op.dst.height,
            op.dst.format,
            op.origin,
            op.filter,
            op.du_dx,
            op.dv_dy,
            op.src_x0,
            op.src_y0,
        ))
    }

    /// Cleanly tears down the Vulkan worker thread and returns its [`ValidationReport`].
    pub fn finish(&mut self) -> Res<ValidationReport> {
        let Some(mut worker) = self.worker.take() else {
            return Ok(ValidationReport::default());
        };
        let (reply_tx, reply_rx) = mpsc::sync_channel(1);
        let send_ok = worker
            .tx
            .send(Fermi2dWorkerMsg::Finish { reply: reply_tx })
            .is_ok();
        let res = if send_ok {
            reply_rx.recv().unwrap_or_else(|_| {
                Err(E::ReadbackError(String::from(
                    "fermi2d worker channel closed",
                )))
            })
        } else {
            Err(E::ReadbackError(String::from(
                "fermi2d worker channel closed",
            )))
        };
        if let Some(j) = worker.join.take() {
            let _ = j.join();
        }
        res
    }
}

impl Drop for VkFermi2dSink {
    fn drop(&mut self) {
        if let Some(mut worker) = self.worker.take() {
            drop(worker.tx);
            if let Some(j) = worker.join.take() {
                let _ = j.join();
            }
        }
    }
}

impl Fermi2dBlitSink for VkFermi2dSink {
    fn can_execute_2d_blit(&self, op: &Maxwell2dBlitOp) -> bool {
        let Ok((src_vk, _)) = map_fermi2d_format_to_vk(op.src.format) else {
            return false;
        };
        let Ok((dst_vk, _)) = map_fermi2d_format_to_vk(op.dst.format) else {
            return false;
        };
        if validate_fermi2d_format_class_pair(src_vk, dst_vk).is_err() {
            return false;
        }
        compute_fermi2d_blit_regions(op).is_ok()
    }

    fn blit_2d(
        &mut self,
        op: &Maxwell2dBlitOp,
        bus: &mut dyn GpuMemoryBus,
    ) -> Result<(), GpuExecError> {
        let (src_vk_format, src_bpp) = map_fermi2d_format_to_vk(op.src.format)?;
        let (dst_vk_format, dst_bpp) = map_fermi2d_format_to_vk(op.dst.format)?;
        validate_fermi2d_format_class_pair(src_vk_format, dst_vk_format)?;
        let Some((src_offsets, dst_offsets)) = compute_fermi2d_blit_regions(op)? else {
            return Ok(());
        };
        let src_pixels = read_fermi2d_surface_layer_with_gob_swap(
            &op.src,
            src_bpp,
            self.config.turing_gob_swap,
            bus,
        )?;
        let dst_initial_pixels = read_fermi2d_surface_layer_with_gob_swap(
            &op.dst,
            dst_bpp,
            self.config.turing_gob_swap,
            bus,
        )?;
        let filter = match op.filter {
            Fermi2dFilter::Point => vk::Filter::NEAREST,
            Fermi2dFilter::Bilinear => vk::Filter::LINEAR,
        };
        let req = Box::new(Fermi2dWorkerReq {
            src_vk_format,
            dst_vk_format,
            src_width: op.src.width,
            src_height: op.src.height,
            dst_width: op.dst.width,
            dst_height: op.dst.height,
            src_offsets,
            dst_offsets,
            filter,
            src_pixels,
            dst_initial_pixels,
        });
        let (reply_tx, reply_rx) = mpsc::sync_channel(1);
        self.ensure_worker()?
            .send(Fermi2dWorkerMsg::Blit {
                req,
                reply: reply_tx,
            })
            .map_err(|_| GpuExecError::UnsupportedOp {
                op: "fermi2d_worker_send",
            })?;
        let dst_out = match reply_rx.recv() {
            Ok(Ok(bytes)) => bytes,
            Ok(Err(e)) => {
                self.last_vk_error = Some(e.to_string());
                return Err(GpuExecError::UnsupportedOp {
                    op: "fermi2d_vk_blit",
                });
            }
            Err(_) => {
                return Err(GpuExecError::UnsupportedOp {
                    op: "fermi2d_worker_recv",
                });
            }
        };
        write_fermi2d_surface_layer_with_gob_swap(
            &op.dst,
            dst_bpp,
            &dst_out,
            self.config.turing_gob_swap,
            bus,
        )?;
        self.blits_executed = self.blits_executed.saturating_add(1);
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;

    use viberden_gpu_core::maxwell::{
        BlockLinearSubrect, BlockLinearSurfaceDesc, Fermi2dBlitSink, Fermi2dFilter,
        Fermi2dOperation, Fermi2dOrigin, Fermi2dRect, Fermi2dSurface, Fermi2dSurfaceLayout,
        GpuExecError, GpuMemoryBus, GpuMemoryReader, Maxwell2dBlitOp, block_linear_footprint_bytes,
        swizzle_subrect, unswizzle_subrect,
    };
    use viberden_hw_spec::maxwell::MaxwellRtFormat;
    use viberden_types::{ByteLen, ChannelHandle, GpuVAddr};

    use super::{
        VkFermi2dSink, VkFermi2dSinkConfig, compute_fermi2d_blit_regions,
        fermi2d_surface_footprint_bytes, map_fermi2d_format_to_vk, source_span,
    };

    #[derive(Default)]
    struct TestGpuBus {
        mem: BTreeMap<u64, u8>,
    }

    impl TestGpuBus {
        fn write_bytes(&mut self, va: u64, data: &[u8]) {
            for (i, &b) in data.iter().enumerate() {
                self.mem
                    .insert(va.saturating_add(u64::try_from(i).unwrap()), b);
            }
        }

        fn read_bytes(&self, va: u64, len: usize) -> Vec<u8> {
            (0..len)
                .map(|i| {
                    *self
                        .mem
                        .get(&va.saturating_add(u64::try_from(i).unwrap()))
                        .unwrap_or(&0)
                })
                .collect()
        }
    }

    impl GpuMemoryReader for TestGpuBus {
        fn read_gpu(&mut self, gpu_va: GpuVAddr, dst: &mut [u8]) -> Result<(), GpuExecError> {
            for (i, slot) in dst.iter_mut().enumerate() {
                let addr = gpu_va.get().saturating_add(u64::try_from(i).unwrap());
                *slot = *self.mem.get(&addr).ok_or(GpuExecError::UnmappedGpuVa {
                    gpu_va: GpuVAddr::new(addr),
                    len: ByteLen::new(1),
                })?;
            }
            Ok(())
        }
    }

    impl GpuMemoryBus for TestGpuBus {
        fn write_gpu(&mut self, gpu_va: GpuVAddr, src: &[u8]) -> Result<(), GpuExecError> {
            self.write_bytes(gpu_va.get(), src);
            Ok(())
        }

        fn increment_syncpoint(&mut self, _syncpoint_id: u32) -> Result<(), GpuExecError> {
            Ok(())
        }

        fn gpu_ticks(&self) -> u64 {
            0
        }
    }

    fn base_op(src: Fermi2dSurface, dst: Fermi2dSurface) -> Maxwell2dBlitOp {
        #[expect(
            clippy::default_trait_access,
            reason = "WritePos is internal to viberden-memory-model"
        )]
        let pos = Default::default();
        Maxwell2dBlitOp {
            pos,
            channel: ChannelHandle::from_raw_parts(1, 1).unwrap(),
            reads: Vec::new(),
            guest_memory_writes: Vec::new(),
            src,
            dst,
            src_rect: Fermi2dRect {
                x0: 0,
                y0: 0,
                x1: src.width,
                y1: src.height,
            },
            dst_rect: Fermi2dRect {
                x0: 0,
                y0: 0,
                x1: dst.width,
                y1: dst.height,
            },
            src_x0: 0,
            src_y0: 0,
            du_dx: 1i64 << 32,
            dv_dy: 1i64 << 32,
            origin: Fermi2dOrigin::Corner,
            filter: Fermi2dFilter::Point,
            operation: Fermi2dOperation::SrcCopy,
            clip_rect: None,
        }
    }

    #[test]
    fn w26a1_fermi2d_validation_and_empty_clip_guards() {
        assert!(map_fermi2d_format_to_vk(0xFFFF).is_err());
        let (vk_fmt, bpp) = map_fermi2d_format_to_vk(MaxwellRtFormat::A8B8G8R8Unorm.raw()).unwrap();
        assert_eq!(vk_fmt, ash::vk::Format::R8G8B8A8_UNORM);
        assert_eq!(bpp, 4);

        let surf = Fermi2dSurface {
            address: GpuVAddr::new(0x1_0000),
            format: MaxwellRtFormat::A8B8G8R8Unorm.raw(),
            width: 4,
            height: 4,
            depth: 1,
            layer: 0,
            layout: Fermi2dSurfaceLayout::Linear { pitch: 16 },
        };
        let mut op = base_op(surf, surf);
        // Empty clip intersection returns Ok(None) clean no-op.
        op.clip_rect = Some(Fermi2dRect {
            x0: 10,
            y0: 10,
            x1: 12,
            y1: 12,
        });
        assert_eq!(compute_fermi2d_blit_regions(&op).unwrap(), None);

        // Zero step fails closed with exact error (both du_dx and dv_dy individually).
        op.clip_rect = None;
        op.du_dx = 0;
        assert_eq!(
            compute_fermi2d_blit_regions(&op),
            Err(GpuExecError::InvalidSurface("fermi2d_zero_step"))
        );
        op.du_dx = 1i64 << 32;
        op.dv_dy = 0;
        assert_eq!(
            compute_fermi2d_blit_regions(&op),
            Err(GpuExecError::InvalidSurface("fermi2d_zero_step"))
        );
        op.dv_dy = 1i64 << 32;

        // Every invalid surface dim / layer condition fails closed with exact error.
        for mutate in [
            |o: &mut Maxwell2dBlitOp| o.src.width = 0,
            |o: &mut Maxwell2dBlitOp| o.src.height = 0,
            |o: &mut Maxwell2dBlitOp| o.dst.width = 0,
            |o: &mut Maxwell2dBlitOp| o.dst.height = 0,
            |o: &mut Maxwell2dBlitOp| o.src.depth = 0,
            |o: &mut Maxwell2dBlitOp| o.dst.depth = 0,
            |o: &mut Maxwell2dBlitOp| o.src.layer = 1,
            |o: &mut Maxwell2dBlitOp| o.dst.layer = 1,
        ] {
            let mut bad = base_op(surf, surf);
            mutate(&mut bad);
            assert_eq!(
                compute_fermi2d_blit_regions(&bad),
                Err(GpuExecError::InvalidSurface("fermi2d_invalid_surface_dims"))
            );
        }
        // Every dst_rect OOB/empty condition fails closed with exact error.
        for mutate in [
            |o: &mut Maxwell2dBlitOp| o.dst_rect.x0 = o.dst_rect.x1,
            |o: &mut Maxwell2dBlitOp| o.dst_rect.y0 = o.dst_rect.y1,
            |o: &mut Maxwell2dBlitOp| o.dst_rect.x1 = o.dst.width + 1,
            |o: &mut Maxwell2dBlitOp| o.dst_rect.y1 = o.dst.height + 1,
        ] {
            let mut bad = base_op(surf, surf);
            mutate(&mut bad);
            assert_eq!(
                compute_fermi2d_blit_regions(&bad),
                Err(GpuExecError::InvalidSurface("fermi2d_dst_rect_oob"))
            );
        }

        // Exact touching clip edges (x0 == x1 or y0 == y1) yield empty intersection None.
        let r = Fermi2dRect {
            x0: 0,
            y0: 0,
            x1: 4,
            y1: 4,
        };
        assert_eq!(
            super::intersect_rects(
                r,
                Fermi2dRect {
                    x0: 4,
                    y0: 0,
                    x1: 8,
                    y1: 4
                }
            ),
            None
        );
        assert_eq!(
            super::intersect_rects(
                r,
                Fermi2dRect {
                    x0: 0,
                    y0: 4,
                    x1: 4,
                    y1: 8
                }
            ),
            None
        );

        // Linear pitch too small vs exact pitch.
        let mut bus = TestGpuBus::default();
        bus.write_bytes(0x1_0000, &[0u8; 64]);
        let mut bad_pitch = surf;
        bad_pitch.layout = Fermi2dSurfaceLayout::Linear { pitch: 12 };
        assert!(super::read_fermi2d_surface_layer(&bad_pitch, 4, &mut bus).is_err());
        let mut big_pitch = surf;
        big_pitch.layout = Fermi2dSurfaceLayout::Linear { pitch: 32 };
        bus.write_bytes(0x1_0000, &[0u8; 128]);
        assert!(super::read_fermi2d_surface_layer(&big_pitch, 4, &mut bus).is_ok());

        // Debug & last_vk_error initial state.
        let sink = VkFermi2dSink::new(VkFermi2dSinkConfig::default());
        assert!(format!("{sink:?}").contains("VkFermi2dSink"));
        assert_eq!(sink.last_vk_error(), None);
    }

    #[test]
    fn w26a1_b1_b2_fermi2d_format_class_coords_and_teardown() {
        let surf = Fermi2dSurface {
            address: GpuVAddr::new(0x1_0000),
            format: MaxwellRtFormat::A8B8G8R8Unorm.raw(),
            width: 4,
            height: 4,
            depth: 1,
            layer: 0,
            layout: Fermi2dSurfaceLayout::Linear { pitch: 16 },
        };
        // Degenerate src rect -> rejected as OOB (no silent clamp!) when src_x0 >= src.width.
        let mut oob_x = base_op(surf, surf);
        oob_x.src_x0 = 4i64 << 32;
        assert_eq!(
            compute_fermi2d_blit_regions(&oob_x),
            Err(GpuExecError::InvalidSurface("fermi2d_src_coord_oob"))
        );
        let mut oob_neg = base_op(surf, surf);
        oob_neg.src_y0 = -(1i64 << 32);
        assert_eq!(
            compute_fermi2d_blit_regions(&oob_neg),
            Err(GpuExecError::InvalidSurface("fermi2d_src_coord_oob"))
        );

        // [B2] Fractional 32.32 src coords (for Center or scaled blits) and cross-class format
        // pairs fail closed (no silent truncation/clamp, VUID-00229/00230/00231). Negative steps
        // (X/Y flips) produce reversed Vulkan `src_offsets` handled natively by `vkCmdBlitImage`.
        let mut frac = base_op(surf, surf);
        frac.origin = Fermi2dOrigin::Center;
        frac.src_x0 = 0x8000_0000; // 0.5
        assert_eq!(
            compute_fermi2d_blit_regions(&frac),
            Err(GpuExecError::UnsupportedOp {
                op: "fermi2d_fractional_src_coord"
            })
        );
        let mut flip_x = base_op(surf, surf);
        flip_x.origin = Fermi2dOrigin::Center;
        flip_x.src_x0 = i64::from(surf.width - 1) << 32;
        flip_x.du_dx = -(1i64 << 32);
        let (fx_src, fx_dst) = compute_fermi2d_blit_regions(&flip_x).unwrap().unwrap();
        assert_eq!(fx_src[0].x, i32::try_from(surf.width).unwrap());
        assert_eq!(fx_src[1].x, 0);
        assert_eq!(fx_dst[0].x, 0);
        assert_eq!(fx_dst[1].x, i32::try_from(surf.width).unwrap());
        let mut flip_y = base_op(surf, surf);
        flip_y.origin = Fermi2dOrigin::Center;
        flip_y.src_y0 = i64::from(surf.height - 1) << 32;
        flip_y.dv_dy = -(1i64 << 32);
        let (fy_src, fy_dst) = compute_fermi2d_blit_regions(&flip_y).unwrap().unwrap();
        assert_eq!(fy_src[0].y, i32::try_from(surf.height).unwrap());
        assert_eq!(fy_src[1].y, 0);
        assert_eq!(fy_dst[0].y, 0);
        assert_eq!(fy_dst[1].y, i32::try_from(surf.height).unwrap());
        let mut corner_lin = base_op(surf, surf);
        corner_lin.origin = Fermi2dOrigin::Corner;
        corner_lin.filter = Fermi2dFilter::Bilinear;
        assert_eq!(
            compute_fermi2d_blit_regions(&corner_lin),
            compute_fermi2d_blit_regions(&base_op(surf, surf))
        );
        assert!(
            super::validate_fermi2d_format_class_pair(
                ash::vk::Format::R8G8B8A8_UNORM,
                ash::vk::Format::B8G8R8A8_UNORM,
            )
            .is_ok()
        );
        assert!(
            super::validate_fermi2d_format_class_pair(
                ash::vk::Format::R32_UINT,
                ash::vk::Format::R8G8B8A8_UINT,
            )
            .is_ok()
        );
        assert!(
            super::validate_fermi2d_format_class_pair(
                ash::vk::Format::R32_SINT,
                ash::vk::Format::R8G8B8A8_SINT,
            )
            .is_ok()
        );
        for (a, b) in [
            (ash::vk::Format::R8G8B8A8_UNORM, ash::vk::Format::R32_UINT),
            (ash::vk::Format::R8G8B8A8_UNORM, ash::vk::Format::R32_SINT),
            (ash::vk::Format::R32_UINT, ash::vk::Format::R32_SINT),
        ] {
            assert_eq!(
                super::validate_fermi2d_format_class_pair(a, b),
                Err(GpuExecError::UnsupportedOp {
                    op: "fermi2d_cross_class_format"
                })
            );
        }

        // [B1] Teardown policy: pre-submit, Completed, DeviceLost -> teardown; StillInFlight -> skip.
        assert!(super::should_teardown_blit_resources(false, None));
        assert!(super::should_teardown_blit_resources(
            true,
            Some(&super::WaitOutcome::Completed)
        ));
        assert!(super::should_teardown_blit_resources(
            true,
            Some(&super::WaitOutcome::DeviceLost)
        ));
        assert!(!super::should_teardown_blit_resources(
            true,
            Some(&super::WaitOutcome::StillInFlight(
                crate::VkBackendError::VulkanApi {
                    op: "vkWaitForFences",
                    code: ash::vk::Result::TIMEOUT.as_raw(),
                }
            ))
        ));
    }

    #[test]
    fn rtx_w26a1_fermi2d_block_linear_and_linear_blit() {
        let mut bus = TestGpuBus::default();
        let src_va = 0x0010_0000u64;
        let dst_lin_va = 0x0020_0000u64;
        let dst_bl_va = 0x0030_0000u64;

        // 1) BlockLinear BGRA8 (2x2) -> Linear RGBA8 (4x4, clipped to [1..3, 1..3]).
        let bl_size =
            usize::try_from(block_linear_footprint_bytes(8, 2, 1, 0, 0).unwrap().get()).unwrap();
        let bl_rect = BlockLinearSubrect {
            surface: BlockLinearSurfaceDesc {
                width_bytes: 8,
                height: 2,
                depth: 1,
                block_height_log2: 0,
                block_depth_log2: 0,
            },
            origin_x_bytes: 0,
            origin_y: 0,
            origin_z: 0,
            extent_x_bytes: 8,
            num_lines: 2,
            pitch_linear: 8,
            reverse_linear_rows: false,
        };
        // BGRA pixels: (0,0)=red (0,0,255,255), (1,0)=green (0,255,0,255),
        // (0,1)=blue (255,0,0,255), (1,1)=white (255,255,255,255).
        let src_bgra: [u8; 16] = [
            0, 0, 255, 255, 0, 255, 0, 255, 255, 0, 0, 255, 255, 255, 255, 255,
        ];
        let mut src_swizzled = vec![0xA5u8; bl_size];
        swizzle_subrect(&mut src_swizzled, &src_bgra, bl_rect).unwrap();
        bus.write_bytes(src_va, &src_swizzled);
        bus.write_bytes(dst_lin_va, &[0x11u8; 64]);

        let src_bl = Fermi2dSurface {
            address: GpuVAddr::new(src_va),
            format: MaxwellRtFormat::A8R8G8B8Unorm.raw(),
            width: 2,
            height: 2,
            depth: 1,
            layer: 0,
            layout: Fermi2dSurfaceLayout::BlockLinear {
                block_height_log2: 0,
                block_depth_log2: 0,
            },
        };
        let dst_lin = Fermi2dSurface {
            address: GpuVAddr::new(dst_lin_va),
            format: MaxwellRtFormat::A8B8G8R8Unorm.raw(),
            width: 4,
            height: 4,
            depth: 1,
            layer: 0,
            layout: Fermi2dSurfaceLayout::Linear { pitch: 16 },
        };
        let mut op1 = base_op(src_bl, dst_lin);
        op1.dst_rect = Fermi2dRect {
            x0: 1,
            y0: 1,
            x1: 3,
            y1: 3,
        };
        op1.clip_rect = Some(Fermi2dRect {
            x0: 1,
            y0: 1,
            x1: 2,
            y1: 3,
        }); // Clips right column x=2!

        let mut sink = VkFermi2dSink::new(VkFermi2dSinkConfig {
            validation: true,
            ..VkFermi2dSinkConfig::default()
        });
        sink.blit_2d(&op1, &mut bus).unwrap();
        assert_eq!(sink.blits_executed(), 1);
        let dst_bytes = bus.read_bytes(dst_lin_va, 64);
        // Untouched border (0,0) stays 0x11; clipped column (2,1) stays 0x11;
        // (1,1) = RGBA red [255,0,0,255], (1,2) = RGBA blue [0,0,255,255].
        assert_eq!(&dst_bytes[0..4], &[0x11, 0x11, 0x11, 0x11]);
        assert_eq!(&dst_bytes[16 + 4..16 + 8], &[255, 0, 0, 255]);
        assert_eq!(&dst_bytes[16 + 8..16 + 12], &[0x11, 0x11, 0x11, 0x11]);
        assert_eq!(&dst_bytes[32 + 4..32 + 8], &[0, 0, 255, 255]);

        // 2) Linear RGBA8 (4x4) -> BlockLinear RGBA8 (2x2) with Bilinear filter + GOB sentinel preservation.
        let mut dst_bl_buf = vec![0x5Au8; bl_size];
        bus.write_bytes(dst_bl_va, &dst_bl_buf);
        let dst_bl = Fermi2dSurface {
            address: GpuVAddr::new(dst_bl_va),
            format: MaxwellRtFormat::A8B8G8R8Unorm.raw(),
            width: 2,
            height: 2,
            depth: 1,
            layer: 0,
            layout: Fermi2dSurfaceLayout::BlockLinear {
                block_height_log2: 0,
                block_depth_log2: 0,
            },
        };
        let mut op2 = base_op(dst_lin, dst_bl);
        op2.du_dx = 2i64 << 32;
        op2.dv_dy = 2i64 << 32;
        (op2.src_x0, op2.src_y0) = (1 << 31, 1 << 31);
        op2.origin = Fermi2dOrigin::Center;
        op2.filter = Fermi2dFilter::Bilinear;
        sink.blit_2d(&op2, &mut bus).unwrap();
        assert_eq!(sink.blits_executed(), 2);
        dst_bl_buf = bus.read_bytes(dst_bl_va, bl_size);
        // Sentinel GOB padding byte past 2x2 stays 0x5A!
        assert_eq!(dst_bl_buf[bl_size - 1], 0x5A);
        let mut out_lin = vec![0u8; 16];
        unswizzle_subrect(&mut out_lin, &dst_bl_buf, bl_rect).unwrap();
        // Top-left 2x2 quad averaged 3x 0x11 and 1x [255,0,0,255] -> R > 60, A > 60.
        assert!(out_lin[0] > 60);
        assert!(out_lin[3] > 60);

        // 3) Integer format (R32_UINT) supports Nearest blit_src but rejects Bilinear filter
        // (with Center origin), recording last_vk_error() cleanly.
        let mut op_uint = base_op(dst_lin, dst_lin);
        op_uint.src.format = MaxwellRtFormat::R32Uint.raw();
        op_uint.dst.format = MaxwellRtFormat::R32Uint.raw();
        op_uint.origin = Fermi2dOrigin::Center;
        op_uint.filter = Fermi2dFilter::Bilinear;
        assert!(sink.blit_2d(&op_uint, &mut bus).is_err());
        assert!(
            sink.last_vk_error()
                .is_some_and(|m| m.contains("fermi2d_src_format_blit_unsupported"))
        );

        let report = sink.finish().unwrap();
        assert_eq!(report.error_count, 0);

        // 4) Dropping a live VkFermi2dSink without finish() cleanly stops & joins its worker.
        let mut sink_drop = VkFermi2dSink::new(VkFermi2dSinkConfig {
            validation: true,
            ..VkFermi2dSinkConfig::default()
        });
        sink_drop.blit_2d(&op1, &mut bus).unwrap();
        let alive = std::sync::Arc::clone(&sink_drop.worker.as_ref().unwrap().alive);
        assert!(alive.load(std::sync::atomic::Ordering::Acquire));
        drop(sink_drop);
        assert!(!alive.load(std::sync::atomic::Ordering::Acquire));
    }

    #[test]
    fn rtx_w26_delta1_b1_fermi2d_corner_vs_center_and_linear_fallback() {
        use viberden_gpu_core::maxwell::{
            FailClosed3dSink, FailClosedComputeSink, MaxwellChannelExecutor, fermi2d_reg,
        };
        use viberden_types::WorkSeq;

        let mut bus = TestGpuBus::default();
        let src_va = 0x0010_0000_u64;
        let dst_va = 0x0011_0000_u64;
        let pb_va = 0x0012_0000_u64;
        // 4x1 RGBA8 row with distinct red channel bytes [10, 20, 30, 40].
        let src_row: [u8; 16] = [10, 0, 0, 255, 20, 0, 0, 255, 30, 0, 0, 255, 40, 0, 0, 255];
        bus.write_bytes(src_va, &src_row);
        bus.write_bytes(dst_va, &[0_u8; 16]);

        let hdr_inc = |method: u16, count: u32| -> u32 {
            (1_u32 << 29) | (count << 16) | (3_u32 << 13) | u32::from(method)
        };
        let build_blit_pb = |dst_w: u32,
                             sample_mode: u32,
                             du_dx_frac: u32,
                             du_dx_int: u32,
                             src_x0: (u32, u32),
                             dst_block_linear: bool|
         -> Vec<u32> {
            let (src_x0_frac, src_x0_int) = src_x0;
            let mut pb = Vec::new();
            pb.extend_from_slice(&[hdr_inc(0x0000, 1), 0x902D]);
            pb.push(hdr_inc(fermi2d_reg::DST_BASE, 10));
            pb.extend_from_slice(&[
                0xD5,
                u32::from(!dst_block_linear),
                0,
                1,
                0,
                dst_w * 4,
                dst_w,
                1,
                0,
                u32::try_from(dst_va).unwrap(),
            ]);
            pb.push(hdr_inc(fermi2d_reg::SRC_BASE, 10));
            pb.extend_from_slice(&[
                0xD5,
                1,
                0,
                1,
                0,
                16,
                4,
                1,
                0,
                u32::try_from(src_va).unwrap(),
            ]);
            pb.extend_from_slice(&[hdr_inc(fermi2d_reg::OPERATION, 1), 3]);
            pb.extend_from_slice(&[
                hdr_inc(fermi2d_reg::PIXELS_FROM_MEMORY_SAMPLE_MODE, 1),
                sample_mode,
            ]);
            pb.push(hdr_inc(fermi2d_reg::PIXELS_FROM_MEMORY_DST_X0, 12));
            pb.extend_from_slice(&[
                0,
                0,
                dst_w,
                1,
                du_dx_frac,
                du_dx_int,
                0,
                1,
                src_x0_frac,
                src_x0_int,
                0,
                0,
            ]);
            pb
        };
        let gpfifo_entry = |va: u64, words: usize| -> u64 { (va & !0x3) | ((words as u64) << 42) };

        let mut exec =
            MaxwellChannelExecutor::with_defaults(ChannelHandle::from_raw_parts(1, 1).unwrap())
                .unwrap();
        let mut sink_3d = FailClosed3dSink;
        let mut sink_compute = FailClosedComputeSink;
        let mut sink_2d = VkFermi2dSink::new(VkFermi2dSinkConfig {
            validation: true,
            ..VkFermi2dSinkConfig::default()
        });
        let mut seq = 1_u64;
        let mut submit_pb = |pb: &[u32], bus: &mut TestGpuBus, sink_2d: &mut VkFermi2dSink| {
            let pb_bytes: Vec<u8> = pb.iter().flat_map(|w| w.to_le_bytes()).collect();
            bus.write_bytes(pb_va, &pb_bytes);
            let res = exec.submit_gpfifo_with_all_sinks(
                WorkSeq::new(seq),
                &[gpfifo_entry(pb_va, pb.len())],
                bus,
                &mut sink_3d,
                &mut sink_compute,
                sink_2d,
            );
            seq += 1;
            res
        };

        // 1. Corner + Point 4->2 (origin=Corner=1<<0, du_dx=2.0): CPU fallback yields exact corners [10, 30], 0 Vk blits.
        let pb_corner = build_blit_pb(2, 0x01, 0, 2, (0, 0), false);
        submit_pb(&pb_corner, &mut bus, &mut sink_2d).unwrap();
        let out_corner = bus.read_bytes(dst_va, 8);
        assert_eq!([out_corner[0], out_corner[4]], [10, 30]);
        assert_eq!(sink_2d.blits_executed(), 0);

        // 2. Center 4->2 (origin=Center=0, du_dx=2.0) samples the middles of texels 0 and 2, which a
        // Vulkan blit cannot reach. From 0.5 it samples between two texels, as a Vulkan blit does.
        let pb_center = build_blit_pb(2, 0x00, 0, 2, (0, 0), false);
        submit_pb(&pb_center, &mut bus, &mut sink_2d).unwrap();
        let out_center = bus.read_bytes(dst_va, 8);
        assert_eq!([out_center[0], out_center[4]], [10, 30]);
        assert_eq!(sink_2d.blits_executed(), 0);
        let pb_average = build_blit_pb(2, 0x10, 0, 2, (1 << 31, 0), false);
        submit_pb(&pb_average, &mut bus, &mut sink_2d).unwrap();
        let out_average = bus.read_bytes(dst_va, 8);
        assert_eq!([out_average[0], out_average[4]], [15, 35]);
        assert_eq!(sink_2d.blits_executed(), 1);

        // 3. Negative step (du_dx = -1.0, src_x0 = 3) on linear surfaces -> CPU fallback reverses row [40, 30, 20, 10].
        let pb_neg = build_blit_pb(4, 0x01, 0, (-1_i32).cast_unsigned(), (0, 3), false);
        submit_pb(&pb_neg, &mut bus, &mut sink_2d).unwrap();
        let out_neg = bus.read_bytes(dst_va, 16);
        assert_eq!(
            [out_neg[0], out_neg[4], out_neg[8], out_neg[12]],
            [40, 30, 20, 10]
        );

        // 4. Fractional step (du_dx = 1.5) & Corner+Bilinear (0x11) on linear surfaces -> CPU fallback succeeds.
        let pb_frac = build_blit_pb(2, 0x01, 0x8000_0000, 1, (0, 0), false);
        submit_pb(&pb_frac, &mut bus, &mut sink_2d).unwrap();
        let pb_corner_lin = build_blit_pb(2, 0x11, 0, 2, (0, 0), false);
        submit_pb(&pb_corner_lin, &mut bus, &mut sink_2d).unwrap();

        // 5. Corner scaled (du_dx = 2.0) onto BlockLinear falls back cleanly to CPU `execute_blit2d`
        // without invoking `sink_2d` (closing `#315 [B1]`).
        let before_bl_blits = sink_2d.blits_executed();
        bus.write_bytes(dst_va, &[0u8; 512]);
        let pb_bl_fallback = build_blit_pb(2, 0x01, 0, 2, (0, 0), true);
        submit_pb(&pb_bl_fallback, &mut bus, &mut sink_2d).unwrap();
        assert_eq!(sink_2d.blits_executed(), before_bl_blits);

        assert_eq!(sink_2d.finish().unwrap().error_count, 0);
    }

    #[test]
    fn rtx_w26_delta1_b1_fermi2d_differential_vs_cpu_oracle() {
        use viberden_gpu_core::maxwell::{
            FailClosed3dSink, FailClosedComputeSink, MaxwellChannelExecutor, fermi2d_reg,
        };
        use viberden_types::WorkSeq;

        let src_va = 0x0020_0000_u64;
        let dst_va = 0x0021_0000_u64;
        let pb_va = 0x0022_0000_u64;
        // 12x1 RGBA8 ramp: red = (i * 10 + 1) => [1, 11, 21, 31, 41, 51, 61, 71, 81, 91, 101, 111].
        let mut src_row = Vec::with_capacity(12 * 4);
        for i in 0_u8..12 {
            src_row.extend_from_slice(&[i * 10 + 1, i * 20, 0x80, 0xFF]);
        }

        let hdr_inc = |method: u16, count: u32| -> u32 {
            (1_u32 << 29) | (count << 16) | (3_u32 << 13) | u32::from(method)
        };
        let gpfifo_entry = |va: u64, words: usize| -> u64 { (va & !0x3) | ((words as u64) << 42) };
        let run_pair = |src_w: u32,
                        dst_w: u32,
                        sample_mode: u32,
                        du_dx_frac: u32,
                        du_dx_int: u32,
                        src_x0: (u32, u32)|
         -> (Vec<u8>, Vec<u8>, u64) {
            let (src_x0_frac, src_x0_int) = src_x0;
            let mut pb = Vec::new();
            pb.extend_from_slice(&[hdr_inc(0x0000, 1), 0x902D]);
            pb.push(hdr_inc(fermi2d_reg::DST_BASE, 10));
            pb.extend_from_slice(&[
                0xD5,
                1,
                0,
                1,
                0,
                dst_w * 4,
                dst_w,
                1,
                0,
                u32::try_from(dst_va).unwrap(),
            ]);
            pb.push(hdr_inc(fermi2d_reg::SRC_BASE, 10));
            pb.extend_from_slice(&[
                0xD5,
                1,
                0,
                1,
                0,
                src_w * 4,
                src_w,
                1,
                0,
                u32::try_from(src_va).unwrap(),
            ]);
            pb.extend_from_slice(&[hdr_inc(fermi2d_reg::OPERATION, 1), 3]);
            pb.extend_from_slice(&[
                hdr_inc(fermi2d_reg::PIXELS_FROM_MEMORY_SAMPLE_MODE, 1),
                sample_mode,
            ]);
            pb.push(hdr_inc(fermi2d_reg::PIXELS_FROM_MEMORY_DST_X0, 12));
            pb.extend_from_slice(&[
                0,
                0,
                dst_w,
                1,
                du_dx_frac,
                du_dx_int,
                0,
                1,
                src_x0_frac,
                src_x0_int,
                0,
                0,
            ]);
            let pb_bytes: Vec<u8> = pb.iter().flat_map(|w| w.to_le_bytes()).collect();

            // Pure CPU oracle (`submit_gpfifo` without 2D sink).
            let mut bus_cpu = TestGpuBus::default();
            bus_cpu.write_bytes(src_va, &src_row[..(src_w as usize * 4)]);
            bus_cpu.write_bytes(dst_va, &vec![0_u8; dst_w as usize * 4]);
            bus_cpu.write_bytes(pb_va, &pb_bytes);
            let mut exec_cpu =
                MaxwellChannelExecutor::with_defaults(ChannelHandle::from_raw_parts(1, 1).unwrap())
                    .unwrap();
            exec_cpu
                .submit_gpfifo(
                    WorkSeq::new(1),
                    &[gpfifo_entry(pb_va, pb.len())],
                    &mut bus_cpu,
                )
                .unwrap();

            // Vulkan + CPU-fallback path (`submit_gpfifo_with_all_sinks`).
            let mut bus_vk = TestGpuBus::default();
            bus_vk.write_bytes(src_va, &src_row[..(src_w as usize * 4)]);
            bus_vk.write_bytes(dst_va, &vec![0_u8; dst_w as usize * 4]);
            bus_vk.write_bytes(pb_va, &pb_bytes);
            let mut exec_vk =
                MaxwellChannelExecutor::with_defaults(ChannelHandle::from_raw_parts(2, 1).unwrap())
                    .unwrap();
            let mut s3d = FailClosed3dSink;
            let mut sc = FailClosedComputeSink;
            let mut s2d = VkFermi2dSink::new(VkFermi2dSinkConfig {
                validation: true,
                ..VkFermi2dSinkConfig::default()
            });
            exec_vk
                .submit_gpfifo_with_all_sinks(
                    WorkSeq::new(1),
                    &[gpfifo_entry(pb_va, pb.len())],
                    &mut bus_vk,
                    &mut s3d,
                    &mut sc,
                    &mut s2d,
                )
                .unwrap();
            let blits = s2d.blits_executed();
            assert_eq!(s2d.finish().unwrap().error_count, 0);
            (
                bus_cpu.read_bytes(dst_va, dst_w as usize * 4),
                bus_vk.read_bytes(dst_va, dst_w as usize * 4),
                blits,
            )
        };

        // 0. Vulkan-accelerated Center/Bilinear 4->2 average: direct GPU vs CPU oracle parity.
        let (cpu_center, vk_center, blits_center) = run_pair(4, 2, 0x10, 0, 2, (1 << 31, 0));
        assert_eq!(blits_center, 1);
        assert_eq!(vk_center, cpu_center);
        assert_eq!([vk_center[0], vk_center[4]], [6, 26]);

        // 1. 4->6 Center/Point du_dx = 2/3 (0xAAAA_AAAA).
        let (cpu_two_thirds, vk_two_thirds, _) = run_pair(4, 6, 0x00, 0xAAAA_AAAA, 0, (0, 0));
        assert_eq!(vk_two_thirds, cpu_two_thirds);

        // 2. Mirrored du_dx = -1.
        let (cpu_neg, vk_neg, _) = run_pair(4, 4, 0x01, 0, (-1_i32).cast_unsigned(), (0, 3));
        assert_eq!(vk_neg, cpu_neg);

        // 3. Corner/Point 2x reduction -> red bytes [1, 21, 41, 61].
        let (cpu_half, vk_half, _) = run_pair(8, 4, 0x01, 0, 2, (0, 0));
        assert_eq!(vk_half, cpu_half);
        assert_eq!(
            [vk_half[0], vk_half[4], vk_half[8], vk_half[12]],
            [1, 21, 41, 61]
        );

        // 4. Corner/Point 3x reduction -> red bytes [1, 31, 61, 91].
        let (cpu_third, vk_third, _) = run_pair(12, 4, 0x01, 0, 3, (0, 0));
        assert_eq!(vk_third, cpu_third);
        assert_eq!(
            [vk_third[0], vk_third[4], vk_third[8], vk_third[12]],
            [1, 31, 61, 91]
        );

        // 5. Corner + Bilinear (0x11).
        let (cpu_cb, vk_cb, _) = run_pair(8, 4, 0x11, 0, 2, (0, 0));
        assert_eq!(vk_cb, cpu_cb);
    }

    #[test]
    fn rtx_w26_delta2_b1_fermi2d_blocklinear_corner_fallback_and_unsupported_error() {
        use viberden_gpu_core::maxwell::{
            FailClosed3dSink, FailClosedComputeSink, MaxwellChannelExecutor, fermi2d_reg,
        };
        use viberden_types::WorkSeq;

        let src_va = 0x0030_0000_u64;
        let dst_va = 0x0031_0000_u64;
        let pb_va = 0x0032_0000_u64;
        // 4x1 RGBA8 ramp: red = [10, 20, 30, 40].
        let src_pixels: [u8; 16] = [10, 0, 0, 255, 20, 0, 0, 255, 30, 0, 0, 255, 40, 0, 0, 255];
        // For a 4x1 RGBA8 BlockLinear surface (16 bytes <= 16-byte GOB x-row chunk), bytes 0..16
        // in the 512-byte GOB match linear row 0; fill the rest with non-zero sentinel bytes.
        let mut src_gob: Vec<u8> = vec![0xA5_u8; 512];
        src_gob[..16].copy_from_slice(&src_pixels);
        // Pre-fill destination 512-byte GOB with a distinctive sentinel pattern to verify padding preservation.
        let initial_gob: Vec<u8> = (0_usize..512)
            .map(|i| u8::try_from((i.wrapping_mul(7).wrapping_add(0x5A)) & 0xFF).unwrap())
            .collect();

        let hdr_inc = |method: u16, count: u32| -> u32 {
            (1_u32 << 29) | (count << 16) | (3_u32 << 13) | u32::from(method)
        };
        let gpfifo_entry = |va: u64, words: usize| -> u64 { (va & !0x3) | ((words as u64) << 42) };
        let build_pb =
            |src_bl: bool, dst_bl: bool, sample_mode: u32, target_dst_va: u64| -> Vec<u8> {
                // Center samples at 1.0 and 3.0, on the texels that Vulkan samples too.
                let src_x0_frac = if sample_mode & 1 == 0 { 1 << 31 } else { 0 };
                let mut pb = Vec::new();
                pb.extend_from_slice(&[hdr_inc(0x0000, 1), 0x902D]);
                pb.push(hdr_inc(fermi2d_reg::DST_BASE, 10));
                pb.extend_from_slice(&[
                    0xD5,
                    u32::from(!dst_bl),
                    0,
                    1,
                    0,
                    if dst_bl { 0 } else { 8 },
                    2,
                    1,
                    0,
                    u32::try_from(target_dst_va).unwrap(),
                ]);
                pb.push(hdr_inc(fermi2d_reg::SRC_BASE, 10));
                pb.extend_from_slice(&[
                    0xD5,
                    u32::from(!src_bl),
                    0,
                    1,
                    0,
                    if src_bl { 0 } else { 16 },
                    4,
                    1,
                    0,
                    u32::try_from(src_va).unwrap(),
                ]);
                pb.extend_from_slice(&[hdr_inc(fermi2d_reg::OPERATION, 1), 3]);
                pb.extend_from_slice(&[
                    hdr_inc(fermi2d_reg::PIXELS_FROM_MEMORY_SAMPLE_MODE, 1),
                    sample_mode,
                ]);
                pb.push(hdr_inc(fermi2d_reg::PIXELS_FROM_MEMORY_DST_X0, 12));
                pb.extend_from_slice(&[0, 0, 2, 1, 0, 2, 0, 1, src_x0_frac, 0, 0, 0]);
                pb.iter().flat_map(|w| w.to_le_bytes()).collect()
            };

        let mut s3d = FailClosed3dSink;
        let mut sc = FailClosedComputeSink;
        let mut s2d = VkFermi2dSink::new(VkFermi2dSinkConfig {
            validation: true,
            ..VkFermi2dSinkConfig::default()
        });
        let mut seq = 1_u64;

        // 1. Differential parity for ALL 3 BlockLinear combinations under Corner/Point 4->2 fallback:
        //    (Linear->BlockLinear, BlockLinear->Linear, BlockLinear->BlockLinear).
        for (src_bl, dst_bl) in [(false, true), (true, false), (true, true)] {
            let pb = build_pb(src_bl, dst_bl, 0x01, dst_va);
            let words = pb.len() / 4;
            let src_mem: &[u8] = if src_bl { &src_gob } else { &src_pixels };
            let dst_len = if dst_bl { 512 } else { 8 };
            let dst_init: &[u8] = &initial_gob[..dst_len];

            let mut bus_cpu = TestGpuBus::default();
            bus_cpu.write_bytes(src_va, src_mem);
            bus_cpu.write_bytes(dst_va, dst_init);
            bus_cpu.write_bytes(pb_va, &pb);
            let mut exec_cpu =
                MaxwellChannelExecutor::with_defaults(ChannelHandle::from_raw_parts(1, 1).unwrap())
                    .unwrap();
            let cpu_stats = exec_cpu
                .submit_gpfifo(
                    WorkSeq::new(seq),
                    &[gpfifo_entry(pb_va, words)],
                    &mut bus_cpu,
                )
                .unwrap();
            assert_eq!(cpu_stats.blits_2d_cpu_fallback, 0);

            let mut bus_vk = TestGpuBus::default();
            bus_vk.write_bytes(src_va, src_mem);
            bus_vk.write_bytes(dst_va, dst_init);
            bus_vk.write_bytes(pb_va, &pb);
            let mut exec_vk =
                MaxwellChannelExecutor::with_defaults(ChannelHandle::from_raw_parts(2, 1).unwrap())
                    .unwrap();
            let vk_stats = exec_vk
                .submit_gpfifo_with_all_sinks(
                    WorkSeq::new(seq),
                    &[gpfifo_entry(pb_va, words)],
                    &mut bus_vk,
                    &mut s3d,
                    &mut sc,
                    &mut s2d,
                )
                .unwrap();
            seq += 1;

            assert_eq!(vk_stats.blits_2d, 1);
            assert_eq!(vk_stats.blits_2d_cpu_fallback, 1);
            assert_eq!(s2d.blits_executed(), 0);

            let out_cpu = bus_cpu.read_bytes(dst_va, dst_len);
            let out_vk = bus_vk.read_bytes(dst_va, dst_len);
            assert_eq!(out_vk, out_cpu);
            assert_eq!(&out_vk[..8], &[10, 0, 0, 255, 30, 0, 0, 255]);
            if dst_bl {
                assert_eq!(&out_vk[8..], &initial_gob[8..]);
            }
        }

        // 2. Vulkan-accelerated Center/Point 4->2 Linear->Linear increments `s2d.blits_executed()`
        //    and leaves `blits_2d_cpu_fallback == 0`.
        let pb_accel = build_pb(false, false, 0x00, dst_va);
        let mut bus_accel = TestGpuBus::default();
        bus_accel.write_bytes(src_va, &src_pixels);
        bus_accel.write_bytes(dst_va, &[0_u8; 8]);
        bus_accel.write_bytes(pb_va, &pb_accel);
        let mut exec_accel =
            MaxwellChannelExecutor::with_defaults(ChannelHandle::from_raw_parts(3, 1).unwrap())
                .unwrap();
        let accel_stats = exec_accel
            .submit_gpfifo_with_all_sinks(
                WorkSeq::new(seq),
                &[gpfifo_entry(pb_va, pb_accel.len() / 4)],
                &mut bus_accel,
                &mut s3d,
                &mut sc,
                &mut s2d,
            )
            .unwrap();
        seq += 1;
        assert_eq!(accel_stats.blits_2d, 1);
        assert_eq!(accel_stats.blits_2d_cpu_fallback, 0);
        assert_eq!(s2d.blits_executed(), 1);

        // 3. Fallback path still fails closed with an explicit error when the BlockLinear target is unmapped.
        let pb_bad = build_pb(false, true, 0x01, 0x0040_0000);
        bus_accel.write_bytes(pb_va, &pb_bad);
        let err = exec_accel
            .submit_gpfifo_with_all_sinks(
                WorkSeq::new(seq),
                &[gpfifo_entry(pb_va, pb_bad.len() / 4)],
                &mut bus_accel,
                &mut s3d,
                &mut sc,
                &mut s2d,
            )
            .unwrap_err();
        assert!(matches!(err, GpuExecError::UnmappedGpuVa { .. }));
        assert_eq!(s2d.finish().unwrap().error_count, 0);
    }

    #[test]
    fn fermi2d_surface_footprint_bytes_linear_block_linear_and_errors() {
        let linear = Fermi2dSurface {
            address: GpuVAddr::new(0x1000),
            width: 64,
            height: 32,
            depth: 1,
            layer: 0,
            format: MaxwellRtFormat::A8B8G8R8Unorm.raw(),
            layout: Fermi2dSurfaceLayout::Linear { pitch: 512 },
        };
        assert_eq!(fermi2d_surface_footprint_bytes(&linear).unwrap(), 512 * 32);

        let block_linear = Fermi2dSurface {
            address: GpuVAddr::new(0x2000),
            width: 64,
            height: 32,
            depth: 1,
            layer: 0,
            format: MaxwellRtFormat::A8B8G8R8Unorm.raw(),
            layout: Fermi2dSurfaceLayout::BlockLinear {
                block_height_log2: 4,
                block_depth_log2: 0,
            },
        };
        assert_eq!(
            fermi2d_surface_footprint_bytes(&block_linear).unwrap(),
            64 * 128 * 4
        );

        let width_overflow = Fermi2dSurface {
            width: u32::MAX,
            ..linear
        };
        assert!(matches!(
            fermi2d_surface_footprint_bytes(&width_overflow),
            Err(GpuExecError::InvalidSurface("fermi2d_size_overflow"))
        ));

        let bad_fmt = Fermi2dSurface {
            format: 0xFFFF_FFFF,
            ..linear
        };
        assert!(matches!(
            fermi2d_surface_footprint_bytes(&bad_fmt),
            Err(GpuExecError::UnsupportedOp {
                op: "fermi2d_format"
            })
        ));
    }

    #[test]
    fn a_source_is_placed_where_the_engine_samples_it() {
        const ONE: i64 = 1 << 32;
        let span = |src_0, step, origin, width, limit| {
            source_span((src_0, step), origin, (0, width), limit)
        };
        let (center, corner) = (Fermi2dOrigin::Center, Fermi2dOrigin::Corner);
        // Halving a surface, as Lovers in a Dangerous Spacetime does with its two samples a pixel.
        assert_eq!(span(ONE / 2, 2 * ONE, center, 1920, 3840), Ok((0, 3840)));
        assert_eq!(span(0, ONE, center, 1080, 1080), Ok((0, 1080)));
        // Enlarging 1280 texels to 1920 pixels: the last digit of the step is lost.
        let step = 2 * ONE / 3;
        assert_eq!(
            span(step / 2 - ONE / 2, step, center, 1920, 1280),
            Ok((0, 1280))
        );
        let part = source_span((step / 2 - ONE / 2, step), center, (3, 9), 1280);
        assert_eq!(part, Ok((2, 6)));
        // Between two texels, a Vulkan blit would show another picture.
        let refused = Err(GpuExecError::UnsupportedOp {
            op: "fermi2d_fractional_src_coord",
        });
        assert_eq!(span(0, 2 * ONE, center, 1920, 3840), refused);
        assert_eq!(
            span(ONE / 2 + ONE / 200, 2 * ONE, center, 1920, 4000),
            refused
        );
        assert_eq!(
            span(ONE / 2 + ONE / 300, 2 * ONE, center, 1920, 4000),
            Ok((0, 3840))
        );
        // The step of Pokémon Legends: Z-A for two texels over 160 pixels has ten digits.
        assert_eq!(span(0, 0x0332_0000, corner, 160, 240), Ok((0, 2)));
        assert_eq!(span(0, 0x02D8_0000, corner, 90, 135), Ok((0, 1)));

        let outside = Err(GpuExecError::InvalidSurface("fermi2d_src_coord_oob"));
        assert_eq!(span(ONE / 2, 2 * ONE, center, 1920, 3839), outside);
        assert_eq!(span(-ONE, ONE, center, 8, 8), outside);
    }

    #[test]
    fn probe29_fermi2d_corner_point_1to1_fractional_coords_and_resident_eligibility() {
        use crate::{VkMaxwell3dSink, VkMaxwell3dSinkConfig};
        use viberden_policy::GpuResidencyMode;

        let surf = Fermi2dSurface {
            address: GpuVAddr::new(0x1_0000),
            format: 0xE5, // R8G8B8A8/A8R8G8B8 linear/BL format used in NVN blits
            width: 8,
            height: 8,
            depth: 1,
            layer: 0,
            layout: Fermi2dSurfaceLayout::Linear { pitch: 32 },
        };

        // 1) Full 1:1 Corner+Point copy with src0 = (0.5, 0.5) -> exact integer [0, 8] x [0, 8].
        let mut op = base_op(surf, surf);
        op.src_x0 = 0x8000_0000;
        op.src_y0 = 0x8000_0000;
        let (src_off, dst_off) = compute_fermi2d_blit_regions(&op).unwrap().unwrap();
        assert_eq!(
            (src_off[0].x, src_off[0].y, src_off[1].x, src_off[1].y),
            (0, 0, 8, 8)
        );
        assert_eq!(
            (dst_off[0].x, dst_off[0].y, dst_off[1].x, dst_off[1].y),
            (0, 0, 8, 8)
        );

        // Both standalone VkFermi2dSink and resident VkMaxwell3dSink accept this blit.
        let s2d = VkFermi2dSink::new(VkFermi2dSinkConfig::default());
        assert!(s2d.can_execute_2d_blit(&op));
        assert_eq!(s2d.explain_2d_blit_reject(&op), None);
        let s3d = VkMaxwell3dSink::new(VkMaxwell3dSinkConfig {
            residency_mode: GpuResidencyMode::Resident,
            ..VkMaxwell3dSinkConfig::default()
        });
        assert!(s3d.can_execute_resident_2d_blit(&op));

        // 2) Non-zero integer base (2.5, 1.5) + clip_rect intersecting dst_rect [1..5, 2..6] ->
        //    off_start = (1, 2), off_end = (5, 6) => src = [3..7, 3..7], dst = [1..5, 2..6].
        let mut clipped = base_op(surf, surf);
        clipped.src_x0 = (2_i64 << 32) | 0x8000_0000;
        clipped.src_y0 = (1_i64 << 32) | 0x8000_0000;
        clipped.clip_rect = Some(Fermi2dRect {
            x0: 1,
            y0: 2,
            x1: 5,
            y1: 6,
        });
        let (c_src, c_dst) = compute_fermi2d_blit_regions(&clipped).unwrap().unwrap();
        assert_eq!(
            (c_src[0].x, c_src[0].y, c_src[1].x, c_src[1].y),
            (3, 3, 7, 7)
        );
        assert_eq!(
            (c_dst[0].x, c_dst[0].y, c_dst[1].x, c_dst[1].y),
            (1, 2, 5, 6)
        );

        // 3) Center + 0.5 MUST still fail closed with `fermi2d_fractional_src_coord`.
        let mut center_frac = op.clone();
        center_frac.origin = Fermi2dOrigin::Center;
        assert_eq!(
            compute_fermi2d_blit_regions(&center_frac),
            Err(GpuExecError::UnsupportedOp {
                op: "fermi2d_fractional_src_coord"
            })
        );

        // 4) Scaled Corner floors after shifting the start by floor(step / 2) whole texels:
        //    start 1.5 - 1 = 0.5 -> 0, end 0.5 + 4 * 2 = 8.5 -> 8.
        let mut scaled = op.clone();
        scaled.src_x0 = (1_i64 << 32) | 0x8000_0000;
        scaled.du_dx = 2_i64 << 32;
        scaled.clip_rect = Some(Fermi2dRect {
            x0: 0,
            y0: 0,
            x1: 4,
            y1: 8,
        });
        let (s_src, s_dst) = compute_fermi2d_blit_regions(&scaled).unwrap().unwrap();
        assert_eq!((s_src[0].x, s_src[1].x), (0, 8));
        assert_eq!((s_dst[0].x, s_dst[1].x), (0, 4));
        // Without the clip the same step reads past the source.
        scaled.clip_rect = None;
        assert_eq!(
            compute_fermi2d_blit_regions(&scaled),
            Err(GpuExecError::InvalidSurface("fermi2d_src_coord_oob"))
        );

        // 5) OOB Corner + Point + 0.5 (negative start or right > width) MUST fail closed with OOB.
        let mut neg_frac = op.clone();
        neg_frac.src_x0 = -0x8000_0000;
        assert_eq!(
            compute_fermi2d_blit_regions(&neg_frac),
            Err(GpuExecError::InvalidSurface("fermi2d_src_coord_oob"))
        );
        let mut oob_frac = op;
        oob_frac.src_x0 = (1_i64 << 32) | 0x8000_0000;
        assert_eq!(
            compute_fermi2d_blit_regions(&oob_frac),
            Err(GpuExecError::InvalidSurface("fermi2d_src_coord_oob"))
        );
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "differential Vulkan VL vs CPU oracle test for Linear and Turing BlockLinear Corner+Point 0.5 blits"
    )]
    fn probe29_fermi2d_corner_point_half_pixel_vk_vs_cpu_oracle_linear_and_turing_bl() {
        use viberden_gpu_core::maxwell::{
            FailClosed3dSink, FailClosedComputeSink, MaxwellChannelExecutor, fermi2d_reg,
            swizzle_subrect_with_gob_swap,
        };
        use viberden_hw_spec::maxwell::MaxwellEngineClass;
        use viberden_types::WorkSeq;

        let hdr_inc = |subch: u32, method: u16, count: u32| -> u32 {
            (1u32 << 29)
                | ((count & 0x1FFF) << 16)
                | ((subch & 7) << 13)
                | (u32::from(method) & 0x1FFF)
        };
        let gpfifo_entry = |va: u64, words: usize| -> u64 {
            let len = u64::try_from(words).unwrap();
            (va & 0x00FF_FFFF_FFFC) | (len << 42)
        };

        let pb_va = 0x0001_0000_u64;
        let src_va = 0x0002_0000_u64;
        let dst_va = 0x0004_0000_u64;
        let width = 16_u32;
        let height = 8_u32;
        let row_bytes = width * 4;
        let lin_len = usize::try_from(row_bytes * height).unwrap();
        let src_linear: Vec<u8> = (0..lin_len)
            .map(|i| u8::try_from((i.wrapping_mul(37).wrapping_add(19)) & 0xFF).unwrap())
            .collect();

        // 1) Linear -> Linear with origin=Corner (bit 0 = 1), filter=Point (bit 4 = 0),
        //    du_dx = 1.0, dv_dy = 1.0, src0 = (0.5, 0.5) [frac = 0x8000_0000], format = 0xE5.
        {
            let mut pb = Vec::new();
            pb.extend_from_slice(&[hdr_inc(3, 0x0000, 1), MaxwellEngineClass::Fermi2d as u32]);
            pb.push(hdr_inc(3, fermi2d_reg::DST_BASE, 10));
            pb.extend_from_slice(&[
                0xE5,
                1,
                0,
                1,
                0,
                row_bytes,
                width,
                height,
                0,
                u32::try_from(dst_va).unwrap(),
            ]);
            pb.push(hdr_inc(3, fermi2d_reg::SRC_BASE, 10));
            pb.extend_from_slice(&[
                0xE5,
                1,
                0,
                1,
                0,
                row_bytes,
                width,
                height,
                0,
                u32::try_from(src_va).unwrap(),
            ]);
            pb.extend_from_slice(&[hdr_inc(3, fermi2d_reg::OPERATION, 1), 3]);
            pb.extend_from_slice(&[
                hdr_inc(3, fermi2d_reg::PIXELS_FROM_MEMORY_SAMPLE_MODE, 1),
                0x01,
            ]);
            pb.push(hdr_inc(3, fermi2d_reg::PIXELS_FROM_MEMORY_DST_X0, 12));
            pb.extend_from_slice(&[
                0,
                0,
                width,
                height,
                0,
                1,
                0,
                1,
                0x8000_0000,
                0,
                0x8000_0000,
                0,
            ]);
            let pb_bytes: Vec<u8> = pb.iter().flat_map(|w| w.to_le_bytes()).collect();

            let mut bus_cpu = TestGpuBus::default();
            bus_cpu.write_bytes(src_va, &src_linear);
            bus_cpu.write_bytes(dst_va, &vec![0xAA_u8; lin_len]);
            bus_cpu.write_bytes(pb_va, &pb_bytes);
            let mut exec_cpu =
                MaxwellChannelExecutor::with_defaults(ChannelHandle::from_raw_parts(1, 1).unwrap())
                    .unwrap();
            exec_cpu
                .submit_gpfifo(
                    WorkSeq::new(1),
                    &[gpfifo_entry(pb_va, pb.len())],
                    &mut bus_cpu,
                )
                .unwrap();

            let mut bus_vk = TestGpuBus::default();
            bus_vk.write_bytes(src_va, &src_linear);
            bus_vk.write_bytes(dst_va, &vec![0xAA_u8; lin_len]);
            bus_vk.write_bytes(pb_va, &pb_bytes);
            let mut exec_vk =
                MaxwellChannelExecutor::with_defaults(ChannelHandle::from_raw_parts(2, 1).unwrap())
                    .unwrap();
            let mut s3d = FailClosed3dSink;
            let mut sc = FailClosedComputeSink;
            let mut s2d = VkFermi2dSink::new(VkFermi2dSinkConfig {
                validation: true,
                ..VkFermi2dSinkConfig::default()
            });
            let stats = exec_vk
                .submit_gpfifo_with_all_sinks(
                    WorkSeq::new(1),
                    &[gpfifo_entry(pb_va, pb.len())],
                    &mut bus_vk,
                    &mut s3d,
                    &mut sc,
                    &mut s2d,
                )
                .unwrap();
            assert_eq!(stats.blits_2d, 1);
            assert_eq!(stats.blits_2d_cpu_fallback, 0);
            assert_eq!(s2d.blits_executed(), 1);
            assert_eq!(s2d.finish().unwrap().error_count, 0);
            assert_eq!(
                bus_vk.read_bytes(dst_va, lin_len),
                bus_cpu.read_bytes(dst_va, lin_len)
            );
            assert_eq!(bus_vk.read_bytes(dst_va, lin_len), src_linear);
        }

        // 2) BlockLinear -> BlockLinear with Turing GOB swap (`turing_gob_swap: true`, Ampere 3D
        //    class `0xC797` bound on subch 0), origin=Corner, filter=Point, src0=(0.5, 0.5), 0xE5.
        {
            let bl_size = usize::try_from(
                block_linear_footprint_bytes(row_bytes, height, 1, 0, 0)
                    .unwrap()
                    .get(),
            )
            .unwrap();
            let full_rect = BlockLinearSubrect {
                surface: BlockLinearSurfaceDesc {
                    width_bytes: row_bytes,
                    height,
                    depth: 1,
                    block_height_log2: 0,
                    block_depth_log2: 0,
                },
                origin_x_bytes: 0,
                origin_y: 0,
                origin_z: 0,
                extent_x_bytes: row_bytes,
                num_lines: height,
                pitch_linear: row_bytes,
                reverse_linear_rows: false,
            };
            let mut src_turing = vec![0_u8; bl_size];
            swizzle_subrect_with_gob_swap(&mut src_turing, &src_linear, full_rect, true).unwrap();

            let mut pb = Vec::new();
            pb.extend_from_slice(&[hdr_inc(0, 0x0000, 1), MaxwellEngineClass::Ampere3d as u32]);
            pb.extend_from_slice(&[hdr_inc(3, 0x0000, 1), MaxwellEngineClass::Fermi2d as u32]);
            pb.push(hdr_inc(3, fermi2d_reg::DST_BASE, 10));
            pb.extend_from_slice(&[
                0xE5,
                0,
                0,
                1,
                0,
                0,
                width,
                height,
                0,
                u32::try_from(dst_va).unwrap(),
            ]);
            pb.push(hdr_inc(3, fermi2d_reg::SRC_BASE, 10));
            pb.extend_from_slice(&[
                0xE5,
                0,
                0,
                1,
                0,
                0,
                width,
                height,
                0,
                u32::try_from(src_va).unwrap(),
            ]);
            pb.extend_from_slice(&[hdr_inc(3, fermi2d_reg::OPERATION, 1), 3]);
            pb.extend_from_slice(&[
                hdr_inc(3, fermi2d_reg::PIXELS_FROM_MEMORY_SAMPLE_MODE, 1),
                0x01,
            ]);
            pb.push(hdr_inc(3, fermi2d_reg::PIXELS_FROM_MEMORY_DST_X0, 12));
            pb.extend_from_slice(&[
                0,
                0,
                width,
                height,
                0,
                1,
                0,
                1,
                0x8000_0000,
                0,
                0x8000_0000,
                0,
            ]);
            let pb_bytes: Vec<u8> = pb.iter().flat_map(|w| w.to_le_bytes()).collect();

            let mut bus_cpu = TestGpuBus::default();
            bus_cpu.write_bytes(src_va, &src_turing);
            bus_cpu.write_bytes(dst_va, &vec![0x55_u8; bl_size]);
            bus_cpu.write_bytes(pb_va, &pb_bytes);
            let mut exec_cpu =
                MaxwellChannelExecutor::with_defaults(ChannelHandle::from_raw_parts(3, 1).unwrap())
                    .unwrap();
            exec_cpu
                .submit_gpfifo(
                    WorkSeq::new(1),
                    &[gpfifo_entry(pb_va, pb.len())],
                    &mut bus_cpu,
                )
                .unwrap();

            let mut bus_vk = TestGpuBus::default();
            bus_vk.write_bytes(src_va, &src_turing);
            bus_vk.write_bytes(dst_va, &vec![0x55_u8; bl_size]);
            bus_vk.write_bytes(pb_va, &pb_bytes);
            let mut exec_vk =
                MaxwellChannelExecutor::with_defaults(ChannelHandle::from_raw_parts(4, 1).unwrap())
                    .unwrap();
            let mut s3d = FailClosed3dSink;
            let mut sc = FailClosedComputeSink;
            let mut s2d = VkFermi2dSink::new(VkFermi2dSinkConfig {
                validation: true,
                turing_gob_swap: true,
                ..VkFermi2dSinkConfig::default()
            });
            let stats = exec_vk
                .submit_gpfifo_with_all_sinks(
                    WorkSeq::new(1),
                    &[gpfifo_entry(pb_va, pb.len())],
                    &mut bus_vk,
                    &mut s3d,
                    &mut sc,
                    &mut s2d,
                )
                .unwrap();
            assert_eq!(stats.blits_2d, 1);
            assert_eq!(stats.blits_2d_cpu_fallback, 0);
            assert_eq!(s2d.blits_executed(), 1);
            assert_eq!(s2d.finish().unwrap().error_count, 0);
            assert_eq!(
                bus_vk.read_bytes(dst_va, bl_size),
                bus_cpu.read_bytes(dst_va, bl_size)
            );
            assert_eq!(bus_vk.read_bytes(dst_va, bl_size), src_turing);
        }
    }
}
