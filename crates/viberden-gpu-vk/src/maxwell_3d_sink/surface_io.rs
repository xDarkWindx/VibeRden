//! Render target and depth surfaces read from and written to guest memory.

use std::borrow::Cow;

use viberden_gpu_core::maxwell::{
    BlockLinearRuns, BlockLinearSubrect, BlockLinearSurfaceDesc, Fermi2dSurfaceLayout,
    GpuExecError, GpuMemoryBus, Maxwell3dDrawSnapshot, Maxwell3dRenderTarget, Maxwell3dSurfaceClip,
    Maxwell3dSurfaceLayout, Maxwell3dWindowOrigin, Maxwell3dWindowOriginMode,
    block_linear_footprint_bytes, swizzle_subrect_with_gob_swap, unswizzle_subrect_with_gob_swap,
};
use viberden_hw_spec::maxwell::{MaxwellRtFormat, MaxwellZetaFormat};
use viberden_types::{ByteLen, GpuVAddr};

use super::exact_draw::span_to_gpu_range;
use super::ssbos::{SsboWritebackEntry, for_each_changed_byte_span};
use super::state::map_maxwell_rt_format;
use super::texture_cache::DrawScratchBuffers;
use super::tic::check_surface_limit;
use crate::maxwell_3d::{DirtySurfaceReadback, Maxwell3dScissor, map_zeta_format_to_host_depth};
use crate::maxwell_3d_state::{DepthState, MaxwellDepthFormat, f32_to_z24};
use crate::resident_surfaces::ResidentSurfacePackingMeta;

pub(super) fn rt_pixel_width_and_format(
    rt: &Maxwell3dRenderTarget,
) -> Result<(u32, MaxwellRtFormat), GpuExecError> {
    let format = map_maxwell_rt_format(rt.format)?;
    let bpp = format.bytes_per_pixel();
    if rt.height == 0 || rt.address.get() == 0 {
        return Err(GpuExecError::InvalidSurface("maxwell3d_rt_invalid_dims"));
    }
    let pixel_width = match rt.layout {
        Maxwell3dSurfaceLayout::Linear => {
            if rt.width < bpp || !rt.width.is_multiple_of(bpp) {
                return Err(GpuExecError::InvalidSurface("maxwell3d_rt_linear_pitch"));
            }
            rt.width
                .checked_div(bpp)
                .ok_or(GpuExecError::InvalidSurface("maxwell3d_rt_linear_pitch"))?
        }
        Maxwell3dSurfaceLayout::BlockLinear { .. } => {
            if rt.width == 0 {
                return Err(GpuExecError::InvalidSurface("maxwell3d_rt_invalid_dims"));
            }
            rt.width
        }
    };
    Ok((pixel_width, format))
}

/// Writes native target-format readback bytes from Vulkan back into guest GPU RAM for `rt`,
/// swizzling into Tegra X1 block-linear layout when tiled.
pub fn write_rt_readback_to_bus(
    rt: &Maxwell3dRenderTarget,
    native_pixels: &[u8],
    bus: &mut dyn GpuMemoryBus,
) -> Result<(), GpuExecError> {
    write_rt_readback_with_swizzled(rt, native_pixels, None, bus)
}

/// Writes native target-format readback bytes from Vulkan back into guest GPU RAM for `rt`,
/// reusing `pre_read_swizzled` when its length matches the block-linear footprint to avoid
/// re-reading guest RAM.
pub fn write_rt_readback_with_swizzled(
    rt: &Maxwell3dRenderTarget,
    native_pixels: &[u8],
    mut pre_read_swizzled: Option<Vec<u8>>,
    bus: &mut dyn GpuMemoryBus,
) -> Result<(), GpuExecError> {
    write_rt_readback_with_swizzled_mut(rt, native_pixels, pre_read_swizzled.as_mut(), bus)
}

/// Reads only the parts of `dst`, which starts at `address`, that belong to the surface.
///
/// For single-slice surfaces with `block_depth_log2 > 0`, reading only [`BlockLinearRuns`] avoids
/// overlapping interleaved sibling slices (e.g. other Z slices of a 3D target) and prevents
/// false synchronous readbacks of those dirty sibling surfaces.
fn read_runs(
    bus: &mut dyn GpuMemoryBus,
    address: GpuVAddr,
    runs: BlockLinearRuns,
    dst: &mut [u8],
) -> Result<(), GpuExecError> {
    if runs.is_contiguous() {
        return bus.read_gpu(address, dst);
    }
    const OUT_OF_RANGE: GpuExecError = GpuExecError::InvalidSurface("maxwell3d_rt_size_overflow");
    for (offset, len) in runs.iter() {
        let start = usize::try_from(offset).map_err(|_| OUT_OF_RANGE)?;
        let end = usize::try_from(offset.saturating_add(len)).map_err(|_| OUT_OF_RANGE)?;
        let run = dst.get_mut(start..end).ok_or(OUT_OF_RANGE)?;
        let va = address.get().checked_add(offset).ok_or(OUT_OF_RANGE)?;
        bus.read_gpu(GpuVAddr::new(va), run)?;
    }
    Ok(())
}

/// Writes the parts of `bytes`, which starts at `address`, that belong to the surface.
fn write_runs(
    bus: &mut dyn GpuMemoryBus,
    address: GpuVAddr,
    runs: BlockLinearRuns,
    bytes: &[u8],
) -> Result<(), GpuExecError> {
    const OUT_OF_RANGE: GpuExecError = GpuExecError::InvalidSurface("maxwell3d_rt_size_overflow");
    for (offset, len) in runs.iter() {
        let start = usize::try_from(offset).map_err(|_| OUT_OF_RANGE)?;
        let end = usize::try_from(offset.saturating_add(len)).map_err(|_| OUT_OF_RANGE)?;
        let run = bytes.get(start..end).ok_or(OUT_OF_RANGE)?;
        let va = address.get().checked_add(offset).ok_or(OUT_OF_RANGE)?;
        bus.write_gpu(GpuVAddr::new(va), run)?;
    }
    Ok(())
}

fn write_rt_readback_with_swizzled_mut(
    rt: &Maxwell3dRenderTarget,
    native_pixels: &[u8],
    pre_read_swizzled: Option<&mut Vec<u8>>,
    bus: &mut dyn GpuMemoryBus,
) -> Result<(), GpuExecError> {
    write_rt_readback_with_swizzled_mut_gob_swap(rt, native_pixels, pre_read_swizzled, false, bus)
}

fn write_rt_readback_with_swizzled_mut_gob_swap(
    rt: &Maxwell3dRenderTarget,
    native_pixels: &[u8],
    pre_read_swizzled: Option<&mut Vec<u8>>,
    turing_gob_swap: bool,
    bus: &mut dyn GpuMemoryBus,
) -> Result<(), GpuExecError> {
    write_rt_readback_slice_gob_swap(
        rt,
        0,
        native_pixels,
        pre_read_swizzled,
        turing_gob_swap,
        bus,
    )
}

pub(super) fn write_rt_readback_slice_gob_swap(
    rt: &Maxwell3dRenderTarget,
    origin_z: u32,
    native_pixels: &[u8],
    pre_read_swizzled: Option<&mut Vec<u8>>,
    turing_gob_swap: bool,
    bus: &mut dyn GpuMemoryBus,
) -> Result<(), GpuExecError> {
    let (pixel_width, format) = rt_pixel_width_and_format(rt)?;
    let row_bytes = pixel_width
        .checked_mul(format.bytes_per_pixel())
        .ok_or(GpuExecError::InvalidSurface("maxwell3d_rt_size_overflow"))?;
    let expected_u64 = u64::from(row_bytes)
        .checked_mul(u64::from(rt.height))
        .ok_or(GpuExecError::InvalidSurface("maxwell3d_rt_size_overflow"))?;
    let expected_usize = usize::try_from(expected_u64)
        .map_err(|_| GpuExecError::InvalidSurface("maxwell3d_rt_size_overflow"))?;
    if native_pixels.len() != expected_usize {
        return Err(GpuExecError::InvalidSurface(
            "maxwell3d_readback_size_mismatch",
        ));
    }

    match rt.layout {
        Maxwell3dSurfaceLayout::Linear => {
            let row_usize = usize::try_from(row_bytes)
                .map_err(|_| GpuExecError::InvalidSurface("maxwell3d_rt_size_overflow"))?;
            for y in 0..rt.height {
                let dst_va = u64::from(y)
                    .checked_mul(u64::from(rt.width))
                    .and_then(|o| rt.address.get().checked_add(o))
                    .ok_or(GpuExecError::UnmappedGpuVa {
                        gpu_va: rt.address,
                        len: ByteLen::new(u64::from(row_bytes)),
                    })?;
                let src_start = usize::try_from(y)
                    .ok()
                    .and_then(|yi| yi.checked_mul(row_usize))
                    .ok_or(GpuExecError::InvalidSurface("maxwell3d_rt_size_overflow"))?;
                let src_end = src_start
                    .checked_add(row_usize)
                    .ok_or(GpuExecError::InvalidSurface("maxwell3d_rt_size_overflow"))?;
                let row_slice = native_pixels
                    .get(src_start..src_end)
                    .ok_or(GpuExecError::InvalidSurface("maxwell3d_rt_size_overflow"))?;
                bus.write_gpu(GpuVAddr::new(dst_va), row_slice)?;
            }
            Ok(())
        }
        Maxwell3dSurfaceLayout::BlockLinear {
            block_height_log2,
            block_depth_log2,
        } => {
            let bl_depth = if rt.is_volume || origin_z > 0 {
                u32::from(rt.depth.max(1))
            } else {
                1
            };
            let runs = BlockLinearRuns::new(
                row_bytes,
                rt.height,
                bl_depth,
                block_height_log2,
                block_depth_log2,
            )?;
            let foot_usize = usize::try_from(runs.extent().get())
                .map_err(|_| GpuExecError::InvalidSurface("maxwell3d_rt_size_overflow"))?;
            check_surface_limit(foot_usize)?;
            let mut fallback_swizzled = Vec::new();
            let swizzled: &mut [u8] = match pre_read_swizzled {
                Some(buf) if buf.len() == foot_usize => buf,
                _ => {
                    fallback_swizzled.resize(foot_usize, 0);
                    read_runs(bus, rt.address, runs, &mut fallback_swizzled)?;
                    &mut fallback_swizzled
                }
            };
            let rect = BlockLinearSubrect {
                surface: BlockLinearSurfaceDesc {
                    width_bytes: row_bytes,
                    height: rt.height,
                    depth: bl_depth,
                    block_height_log2,
                    block_depth_log2,
                },
                origin_x_bytes: 0,
                origin_y: 0,
                origin_z,
                extent_x_bytes: row_bytes,
                num_lines: rt.height,
                pitch_linear: row_bytes,
                reverse_linear_rows: false,
            };
            swizzle_subrect_with_gob_swap(swizzled, native_pixels, rect, turing_gob_swap)?;
            write_runs(bus, rt.address, runs, swizzled)
        }
    }
}

/// Reads tightly-packed native target-format pixels (`width * height * bpp` bytes in native
/// Vulkan/Maxwell byte order) from guest GPU RAM for `rt`, unswizzling Tegra X1 block-linear
/// layouts when tiled.
pub fn read_rt_pixels_from_bus(
    rt: &Maxwell3dRenderTarget,
    bus: &mut dyn GpuMemoryBus,
) -> Result<Vec<u8>, GpuExecError> {
    read_rt_pixels_with_swizzled(rt, bus).map(|(linear, _)| linear)
}

pub(super) fn read_rt_pixels_from_bus_gob_swap(
    rt: &Maxwell3dRenderTarget,
    turing_gob_swap: bool,
    bus: &mut dyn GpuMemoryBus,
) -> Result<Vec<u8>, GpuExecError> {
    read_rt_pixels_with_swizzled_inner(rt, bus, None, turing_gob_swap).map(|(linear, _)| linear)
}

pub(super) fn read_rt_pixels_slice_from_bus_gob_swap(
    rt: &Maxwell3dRenderTarget,
    origin_z: u32,
    turing_gob_swap: bool,
    bus: &mut dyn GpuMemoryBus,
) -> Result<Vec<u8>, GpuExecError> {
    read_rt_pixels_with_swizzled_slice(rt, origin_z, bus, None, turing_gob_swap)
        .map(|(linear, _)| linear)
}

/// Reads tightly-packed native target-format pixels from guest GPU RAM for `rt`, also returning
/// the raw block-linear buffer when `rt.layout` is `BlockLinear` so writeback can avoid re-reading.
pub fn read_rt_pixels_with_swizzled(
    rt: &Maxwell3dRenderTarget,
    bus: &mut dyn GpuMemoryBus,
) -> Result<(Vec<u8>, Option<Vec<u8>>), GpuExecError> {
    read_rt_pixels_with_swizzled_inner(rt, bus, None, false)
}

fn read_rt_pixels_with_swizzled_inner(
    rt: &Maxwell3dRenderTarget,
    bus: &mut dyn GpuMemoryBus,
    scratch: Option<&mut DrawScratchBuffers>,
    turing_gob_swap: bool,
) -> Result<(Vec<u8>, Option<Vec<u8>>), GpuExecError> {
    read_rt_pixels_with_swizzled_slice(rt, 0, bus, scratch, turing_gob_swap)
}

fn read_rt_pixels_with_swizzled_slice(
    rt: &Maxwell3dRenderTarget,
    origin_z: u32,
    bus: &mut dyn GpuMemoryBus,
    mut scratch: Option<&mut DrawScratchBuffers>,
    turing_gob_swap: bool,
) -> Result<(Vec<u8>, Option<Vec<u8>>), GpuExecError> {
    let (pixel_width, format) = rt_pixel_width_and_format(rt)?;
    let row_bytes = pixel_width
        .checked_mul(format.bytes_per_pixel())
        .ok_or(GpuExecError::InvalidSurface("maxwell3d_rt_size_overflow"))?;
    let total_u64 = u64::from(row_bytes)
        .checked_mul(u64::from(rt.height))
        .ok_or(GpuExecError::InvalidSurface("maxwell3d_rt_size_overflow"))?;
    let total_usize = usize::try_from(total_u64)
        .map_err(|_| GpuExecError::InvalidSurface("maxwell3d_rt_size_overflow"))?;
    check_surface_limit(total_usize)?;

    match rt.layout {
        Maxwell3dSurfaceLayout::Linear => {
            let row_usize = usize::try_from(row_bytes)
                .map_err(|_| GpuExecError::InvalidSurface("maxwell3d_rt_size_overflow"))?;
            let mut linear = match scratch {
                Some(sc) => sc.take_rt_linear(total_usize),
                None => vec![0u8; total_usize],
            };
            for y in 0..rt.height {
                let src_va = u64::from(y)
                    .checked_mul(u64::from(rt.width))
                    .and_then(|o| rt.address.get().checked_add(o))
                    .ok_or(GpuExecError::UnmappedGpuVa {
                        gpu_va: rt.address,
                        len: ByteLen::new(u64::from(row_bytes)),
                    })?;
                let dst_start = usize::try_from(y)
                    .ok()
                    .and_then(|yi| yi.checked_mul(row_usize))
                    .ok_or(GpuExecError::InvalidSurface("maxwell3d_rt_size_overflow"))?;
                let dst_end = dst_start
                    .checked_add(row_usize)
                    .ok_or(GpuExecError::InvalidSurface("maxwell3d_rt_size_overflow"))?;
                let dst_row = linear
                    .get_mut(dst_start..dst_end)
                    .ok_or(GpuExecError::InvalidSurface("maxwell3d_rt_size_overflow"))?;
                bus.read_gpu(GpuVAddr::new(src_va), dst_row)?;
            }
            Ok((linear, None))
        }
        Maxwell3dSurfaceLayout::BlockLinear {
            block_height_log2,
            block_depth_log2,
        } => {
            let bl_depth = if rt.is_volume || origin_z > 0 {
                u32::from(rt.depth.max(1))
            } else {
                1
            };
            let runs = BlockLinearRuns::new(
                row_bytes,
                rt.height,
                bl_depth,
                block_height_log2,
                block_depth_log2,
            )?;
            let foot_usize = usize::try_from(runs.extent().get())
                .map_err(|_| GpuExecError::InvalidSurface("maxwell3d_rt_size_overflow"))?;
            check_surface_limit(foot_usize)?;
            let mut tiled = match scratch.as_deref_mut() {
                Some(sc) => sc.take_rt_swizzled(foot_usize),
                None => vec![0u8; foot_usize],
            };
            read_runs(bus, rt.address, runs, &mut tiled)?;
            let mut linear = match scratch {
                Some(sc) => sc.take_rt_linear(total_usize),
                None => vec![0u8; total_usize],
            };
            let rect = BlockLinearSubrect {
                surface: BlockLinearSurfaceDesc {
                    width_bytes: row_bytes,
                    height: rt.height,
                    depth: bl_depth,
                    block_height_log2,
                    block_depth_log2,
                },
                origin_x_bytes: 0,
                origin_y: 0,
                origin_z,
                extent_x_bytes: row_bytes,
                num_lines: rt.height,
                pitch_linear: row_bytes,
                reverse_linear_rows: false,
            };
            unswizzle_subrect_with_gob_swap(&mut linear, &tiled, rect, turing_gob_swap)?;
            Ok((linear, Some(tiled)))
        }
    }
}

pub(super) fn decode_supported_zeta_format(raw: u32) -> Result<MaxwellZetaFormat, GpuExecError> {
    let fmt = MaxwellZetaFormat::from_raw(raw).ok_or(GpuExecError::UnsupportedOp {
        op: "maxwell3d_zeta_format",
    })?;
    let _ = map_zeta_host_depth(fmt)?;
    Ok(fmt)
}

pub(super) fn map_zeta_host_depth(
    fmt: MaxwellZetaFormat,
) -> Result<MaxwellDepthFormat, GpuExecError> {
    map_zeta_format_to_host_depth(fmt).map_err(|_| GpuExecError::UnsupportedOp {
        op: "maxwell3d_zeta_format",
    })
}

pub(super) fn validate_zeta_surface(
    zeta: &viberden_gpu_core::Maxwell3dZetaTarget,
) -> Result<(MaxwellZetaFormat, u32, usize), GpuExecError> {
    let fmt = decode_supported_zeta_format(zeta.format)?;
    if zeta.width == 0 || zeta.height == 0 || zeta.address.get() == 0 {
        return Err(GpuExecError::InvalidSurface("maxwell3d_zeta_invalid_dims"));
    }
    let row_bytes = zeta
        .width
        .checked_mul(fmt.bytes_per_pixel())
        .ok_or(GpuExecError::InvalidSurface("maxwell3d_zeta_size_overflow"))?;
    let total_u64 = u64::from(row_bytes)
        .checked_mul(u64::from(zeta.height))
        .ok_or(GpuExecError::InvalidSurface("maxwell3d_zeta_size_overflow"))?;
    let total_usize = usize::try_from(total_u64)
        .map_err(|_| GpuExecError::InvalidSurface("maxwell3d_zeta_size_overflow"))?;
    check_surface_limit(total_usize)?;
    Ok((fmt, row_bytes, total_usize))
}

pub(super) fn read_zeta_raw_from_bus(
    zeta: &viberden_gpu_core::Maxwell3dZetaTarget,
    bus: &mut dyn GpuMemoryBus,
) -> Result<(MaxwellZetaFormat, Vec<u8>), GpuExecError> {
    read_zeta_raw_with_swizzled_gob_swap(zeta, bus, None, false).map(|(fmt, raw, _)| (fmt, raw))
}

type ZetaRawWithSwizzled = (MaxwellZetaFormat, Vec<u8>, Option<Vec<u8>>);

pub(super) fn read_zeta_raw_with_swizzled_gob_swap(
    zeta: &viberden_gpu_core::Maxwell3dZetaTarget,
    bus: &mut dyn GpuMemoryBus,
    scratch: Option<&mut DrawScratchBuffers>,
    turing_gob_swap: bool,
) -> Result<ZetaRawWithSwizzled, GpuExecError> {
    read_zeta_raw_with_swizzled_slice(zeta, 0, bus, scratch, turing_gob_swap)
}

fn read_zeta_raw_with_swizzled_slice(
    zeta: &viberden_gpu_core::Maxwell3dZetaTarget,
    origin_z: u32,
    bus: &mut dyn GpuMemoryBus,
    mut scratch: Option<&mut DrawScratchBuffers>,
    turing_gob_swap: bool,
) -> Result<ZetaRawWithSwizzled, GpuExecError> {
    let (fmt, row_bytes, total_usize) = validate_zeta_surface(zeta)?;
    match zeta.layout {
        Maxwell3dSurfaceLayout::Linear => {
            let mut buf = match scratch {
                Some(sc) => sc.take_zeta_linear(total_usize),
                None => vec![0u8; total_usize],
            };
            bus.read_gpu(zeta.address, &mut buf)?;
            Ok((fmt, buf, None))
        }
        Maxwell3dSurfaceLayout::BlockLinear {
            block_height_log2,
            block_depth_log2,
        } => {
            let bl_depth = if zeta.is_volume || origin_z > 0 {
                u32::from(zeta.depth.max(1))
            } else {
                1
            };
            let runs = BlockLinearRuns::new(
                row_bytes,
                zeta.height,
                bl_depth,
                block_height_log2,
                block_depth_log2,
            )?;
            let foot_usize = usize::try_from(runs.extent().get())
                .map_err(|_| GpuExecError::InvalidSurface("maxwell3d_zeta_size_overflow"))?;
            check_surface_limit(foot_usize)?;
            let mut tiled = match scratch.as_deref_mut() {
                Some(sc) => sc.take_zeta_swizzled(foot_usize),
                None => vec![0u8; foot_usize],
            };
            read_runs(bus, zeta.address, runs, &mut tiled)?;
            let mut linear = match scratch {
                Some(sc) => sc.take_zeta_linear(total_usize),
                None => vec![0u8; total_usize],
            };
            let rect = BlockLinearSubrect {
                surface: BlockLinearSurfaceDesc {
                    width_bytes: row_bytes,
                    height: zeta.height,
                    depth: bl_depth,
                    block_height_log2,
                    block_depth_log2,
                },
                origin_x_bytes: 0,
                origin_y: 0,
                origin_z,
                extent_x_bytes: row_bytes,
                num_lines: zeta.height,
                pitch_linear: row_bytes,
                reverse_linear_rows: false,
            };
            unswizzle_subrect_with_gob_swap(&mut linear, &tiled, rect, turing_gob_swap)?;
            Ok((fmt, linear, Some(tiled)))
        }
    }
}

pub(super) fn write_zeta_raw_to_bus(
    zeta: &viberden_gpu_core::Maxwell3dZetaTarget,
    bytes: &[u8],
    bus: &mut dyn GpuMemoryBus,
) -> Result<(), GpuExecError> {
    write_zeta_raw_with_swizzled_gob_swap(zeta, bytes, None, false, bus)
}

fn write_zeta_raw_with_swizzled_gob_swap(
    zeta: &viberden_gpu_core::Maxwell3dZetaTarget,
    bytes: &[u8],
    pre_read_swizzled: Option<&mut Vec<u8>>,
    turing_gob_swap: bool,
    bus: &mut dyn GpuMemoryBus,
) -> Result<(), GpuExecError> {
    write_zeta_raw_slice_gob_swap(zeta, 0, bytes, pre_read_swizzled, turing_gob_swap, bus)
}

pub(super) fn write_zeta_raw_slice_gob_swap(
    zeta: &viberden_gpu_core::Maxwell3dZetaTarget,
    origin_z: u32,
    bytes: &[u8],
    pre_read_swizzled: Option<&mut Vec<u8>>,
    turing_gob_swap: bool,
    bus: &mut dyn GpuMemoryBus,
) -> Result<(), GpuExecError> {
    let (_fmt, row_bytes, total_usize) = validate_zeta_surface(zeta)?;
    if bytes.len() != total_usize {
        return Err(GpuExecError::InvalidSurface("maxwell3d_zeta_size_mismatch"));
    }
    match zeta.layout {
        Maxwell3dSurfaceLayout::Linear => bus.write_gpu(zeta.address, bytes),
        Maxwell3dSurfaceLayout::BlockLinear {
            block_height_log2,
            block_depth_log2,
        } => {
            let bl_depth = if zeta.is_volume || origin_z > 0 {
                u32::from(zeta.depth.max(1))
            } else {
                1
            };
            let runs = BlockLinearRuns::new(
                row_bytes,
                zeta.height,
                bl_depth,
                block_height_log2,
                block_depth_log2,
            )?;
            let foot_usize = usize::try_from(runs.extent().get())
                .map_err(|_| GpuExecError::InvalidSurface("maxwell3d_zeta_size_overflow"))?;
            check_surface_limit(foot_usize)?;
            let mut fallback_swizzled = Vec::new();
            let swizzled: &mut [u8] = match pre_read_swizzled {
                Some(buf) if buf.len() == foot_usize => buf,
                _ => {
                    fallback_swizzled.resize(foot_usize, 0);
                    read_runs(bus, zeta.address, runs, &mut fallback_swizzled)?;
                    &mut fallback_swizzled
                }
            };
            let rect = BlockLinearSubrect {
                surface: BlockLinearSurfaceDesc {
                    width_bytes: row_bytes,
                    height: zeta.height,
                    depth: bl_depth,
                    block_height_log2,
                    block_depth_log2,
                },
                origin_x_bytes: 0,
                origin_y: 0,
                origin_z,
                extent_x_bytes: row_bytes,
                num_lines: zeta.height,
                pitch_linear: row_bytes,
                reverse_linear_rows: false,
            };
            swizzle_subrect_with_gob_swap(swizzled, bytes, rect, turing_gob_swap)?;
            write_runs(bus, zeta.address, runs, swizzled)
        }
    }
}

/// Reads tightly-packed `D32_SFLOAT` depth bytes (`width * height * 4`) from guest GPU RAM for
/// `zeta`, unswizzling Tegra X1 block-linear layout when tiled.
pub fn read_zeta_d32_from_bus(
    zeta: &viberden_gpu_core::Maxwell3dZetaTarget,
    bus: &mut dyn GpuMemoryBus,
) -> Result<Vec<u8>, GpuExecError> {
    let (fmt, raw) = read_zeta_raw_from_bus(zeta, bus)?;
    if fmt != MaxwellZetaFormat::Z32Float {
        return Err(GpuExecError::UnsupportedOp {
            op: "maxwell3d_zeta_format",
        });
    }
    Ok(raw)
}

/// Writes tightly-packed `D32_SFLOAT` depth bytes (`width * height * 4`) back into guest GPU RAM
/// for `zeta`, swizzling into Tegra X1 block-linear layout when tiled.
pub fn write_zeta_d32_to_bus(
    zeta: &viberden_gpu_core::Maxwell3dZetaTarget,
    d32_bytes: &[u8],
    bus: &mut dyn GpuMemoryBus,
) -> Result<(), GpuExecError> {
    if decode_supported_zeta_format(zeta.format)? != MaxwellZetaFormat::Z32Float {
        return Err(GpuExecError::UnsupportedOp {
            op: "maxwell3d_zeta_format",
        });
    }
    write_zeta_raw_to_bus(zeta, d32_bytes, bus)
}

pub(super) type UnpackedZetaDs = (Option<Vec<u8>>, Option<Vec<u8>>);

fn unpack_z24_s8(raw: &[u8], depth_out: Option<&mut [u8]>, stencil_out: Option<&mut [u8]>) {
    let (src_chunks, _) = raw.as_chunks::<4>();
    match (depth_out, stencil_out) {
        (Some(d), Some(st)) => {
            let (d_chunks, _) = d.as_chunks_mut::<4>();
            for ((dst_d, dst_s), &[s0, s1, s2, s3]) in
                d_chunks.iter_mut().zip(st.iter_mut()).zip(src_chunks)
            {
                *dst_d = [s1, s2, s3, 0];
                *dst_s = s0;
            }
        }
        (Some(d), None) => {
            let (d_chunks, _) = d.as_chunks_mut::<4>();
            for (dst_d, &[_, s1, s2, s3]) in d_chunks.iter_mut().zip(src_chunks) {
                *dst_d = [s1, s2, s3, 0];
            }
        }
        (None, Some(st)) => {
            for (dst_s, &[s0, _, _, _]) in st.iter_mut().zip(src_chunks) {
                *dst_s = s0;
            }
        }
        (None, None) => {}
    }
}

fn z16_to_f32(raw: [u8; 2]) -> f32 {
    f32::from(u16::from_le_bytes(raw)) / f32::from(u16::MAX)
}

fn f32_to_z16(depth: f32) -> [u8; 2] {
    let scaled = (depth.clamp(0.0, 1.0) * f32::from(u16::MAX)).round();
    #[expect(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        reason = "clamped to the u16 range; NaN becomes zero"
    )]
    let word = scaled as u16;
    word.to_le_bytes()
}

fn unpack_s8_z24(raw: &[u8], depth_out: Option<&mut [u8]>, stencil_out: Option<&mut [u8]>) {
    let (src_chunks, _) = raw.as_chunks::<4>();
    match (depth_out, stencil_out) {
        (Some(d), Some(st)) => {
            let (d_chunks, _) = d.as_chunks_mut::<4>();
            for ((dst_d, dst_s), &[s0, s1, s2, s3]) in
                d_chunks.iter_mut().zip(st.iter_mut()).zip(src_chunks)
            {
                *dst_d = [s0, s1, s2, 0];
                *dst_s = s3;
            }
        }
        (Some(d), None) => {
            let (d_chunks, _) = d.as_chunks_mut::<4>();
            for (dst_d, &[s0, s1, s2, _]) in d_chunks.iter_mut().zip(src_chunks) {
                *dst_d = [s0, s1, s2, 0];
            }
        }
        (None, Some(st)) => {
            for (dst_s, &[_, _, _, s3]) in st.iter_mut().zip(src_chunks) {
                *dst_s = s3;
            }
        }
        (None, None) => {}
    }
}

fn unpack_z32_x24_s8(raw: &[u8], depth_out: Option<&mut [u8]>, stencil_out: Option<&mut [u8]>) {
    let (src_chunks, _) = raw.as_chunks::<8>();
    match (depth_out, stencil_out) {
        (Some(d), Some(st)) => {
            let (d_chunks, _) = d.as_chunks_mut::<4>();
            for ((dst_d, dst_s), &[d0, d1, d2, d3, s, _, _, _]) in
                d_chunks.iter_mut().zip(st.iter_mut()).zip(src_chunks)
            {
                *dst_d = [d0, d1, d2, d3];
                *dst_s = s;
            }
        }
        (Some(d), None) => {
            let (d_chunks, _) = d.as_chunks_mut::<4>();
            for (dst_d, &[d0, d1, d2, d3, _, _, _, _]) in d_chunks.iter_mut().zip(src_chunks) {
                *dst_d = [d0, d1, d2, d3];
            }
        }
        (None, Some(st)) => {
            for (dst_s, &[_, _, _, _, s, _, _, _]) in st.iter_mut().zip(src_chunks) {
                *dst_s = s;
            }
        }
        (None, None) => {}
    }
}

pub(super) fn unpack_zeta_depth_stencil(
    fmt: MaxwellZetaFormat,
    raw: &[u8],
    want_depth: bool,
    want_stencil: bool,
) -> Result<UnpackedZetaDs, GpuExecError> {
    let bpp = usize::try_from(fmt.bytes_per_pixel())
        .map_err(|_| GpuExecError::InvalidSurface("maxwell3d_zeta_size_overflow"))?;
    if !raw.len().is_multiple_of(bpp) {
        return Err(GpuExecError::InvalidSurface("maxwell3d_zeta_size_mismatch"));
    }
    let px_count = raw
        .len()
        .checked_div(bpp)
        .ok_or(GpuExecError::InvalidSurface("maxwell3d_zeta_size_overflow"))?;
    let depth_bytes = px_count
        .checked_mul(4)
        .ok_or(GpuExecError::InvalidSurface("maxwell3d_zeta_size_overflow"))?;
    let mut depth_out = want_depth.then(|| vec![0u8; depth_bytes]);
    let mut stencil_out = want_stencil.then(|| vec![0u8; px_count]);
    match fmt {
        MaxwellZetaFormat::Z32Float => {
            if let Some(d) = depth_out.as_deref_mut() {
                d.copy_from_slice(raw);
            }
        }
        MaxwellZetaFormat::Z24UnormS8Uint => {
            unpack_z24_s8(raw, depth_out.as_deref_mut(), stencil_out.as_deref_mut());
        }
        MaxwellZetaFormat::S8Z24Unorm => {
            unpack_s8_z24(raw, depth_out.as_deref_mut(), stencil_out.as_deref_mut());
        }
        MaxwellZetaFormat::S8Uint => {
            if let Some(s) = stencil_out.as_deref_mut() {
                s.copy_from_slice(raw);
            }
        }
        MaxwellZetaFormat::Z32FloatX24S8Uint => {
            unpack_z32_x24_s8(raw, depth_out.as_deref_mut(), stencil_out.as_deref_mut());
        }
        MaxwellZetaFormat::X8Z24Unorm | MaxwellZetaFormat::V8Z24Unorm => {
            unpack_s8_z24(raw, depth_out.as_deref_mut(), None);
        }
        MaxwellZetaFormat::Z16Unorm => {
            if let Some(d) = depth_out.as_deref_mut() {
                let texels = raw.as_chunks::<2>().0;
                for (dst, &src) in d.as_chunks_mut::<4>().0.iter_mut().zip(texels) {
                    *dst = z16_to_f32(src).to_le_bytes();
                }
            }
        }
    }
    Ok((depth_out, stencil_out))
}

fn write_zeta_pixel_ds(
    fmt: MaxwellZetaFormat,
    dst: &mut [u8],
    depth_raw_4b: Option<[u8; 4]>,
    stencil_u8: Option<u8>,
) -> Result<(), GpuExecError> {
    match fmt {
        MaxwellZetaFormat::Z32Float => {
            if let Some(d) = depth_raw_4b {
                dst.copy_from_slice(&d);
            }
        }
        MaxwellZetaFormat::Z24UnormS8Uint => {
            if let Some(s) = stencil_u8 {
                let dst_s = dst
                    .first_mut()
                    .ok_or(GpuExecError::InvalidSurface("maxwell3d_zeta_size_mismatch"))?;
                *dst_s = s;
            }
            if let Some([z0, z1, z2, _]) = depth_raw_4b {
                let dst_z = dst
                    .get_mut(1..4)
                    .ok_or(GpuExecError::InvalidSurface("maxwell3d_zeta_size_mismatch"))?;
                dst_z.copy_from_slice(&[z0, z1, z2]);
            }
        }
        MaxwellZetaFormat::S8Z24Unorm => {
            if let Some([z0, z1, z2, _]) = depth_raw_4b {
                let dst_z = dst
                    .get_mut(0..3)
                    .ok_or(GpuExecError::InvalidSurface("maxwell3d_zeta_size_mismatch"))?;
                dst_z.copy_from_slice(&[z0, z1, z2]);
            }
            if let Some(s) = stencil_u8 {
                let dst_s = dst
                    .get_mut(3)
                    .ok_or(GpuExecError::InvalidSurface("maxwell3d_zeta_size_mismatch"))?;
                *dst_s = s;
            }
        }
        MaxwellZetaFormat::S8Uint => {
            if let (Some(s), Some(byte)) = (stencil_u8, dst.first_mut()) {
                *byte = s;
            }
        }
        MaxwellZetaFormat::Z32FloatX24S8Uint => {
            if let (Some(d), Some(d_dst)) = (depth_raw_4b, dst.get_mut(0..4)) {
                d_dst.copy_from_slice(&d);
            }
            if let (Some(s), Some(s_dst)) = (stencil_u8, dst.get_mut(4)) {
                *s_dst = s;
            }
        }
        MaxwellZetaFormat::X8Z24Unorm | MaxwellZetaFormat::V8Z24Unorm => {
            if let (Some([z0, z1, z2, _]), Some(d_dst)) = (depth_raw_4b, dst.get_mut(0..3)) {
                d_dst.copy_from_slice(&[z0, z1, z2]);
            }
        }
        MaxwellZetaFormat::Z16Unorm => {
            if let (Some(d), Some(d_dst)) = (depth_raw_4b, dst.get_mut(0..2)) {
                d_dst.copy_from_slice(&f32_to_z16(f32::from_le_bytes(d)));
            }
        }
    }
    Ok(())
}

fn pack_z24_s8(existing_raw: &mut [u8], depth_d32: Option<&[u8]>, stencil_u8: Option<&[u8]>) {
    let (dst_chunks, _) = existing_raw.as_chunks_mut::<4>();
    match (depth_d32, stencil_u8) {
        (Some(d), Some(st)) => {
            let (d_chunks, _) = d.as_chunks::<4>();
            for ((dst, &[z0, z1, z2, _]), &s) in dst_chunks.iter_mut().zip(d_chunks).zip(st) {
                *dst = [s, z0, z1, z2];
            }
        }
        (Some(d), None) => {
            let (d_chunks, _) = d.as_chunks::<4>();
            for ([_, d1, d2, d3], &[z0, z1, z2, _]) in dst_chunks.iter_mut().zip(d_chunks) {
                *d1 = z0;
                *d2 = z1;
                *d3 = z2;
            }
        }
        (None, Some(st)) => {
            for ([d0, _, _, _], &s) in dst_chunks.iter_mut().zip(st) {
                *d0 = s;
            }
        }
        (None, None) => {}
    }
}

fn pack_s8_z24(existing_raw: &mut [u8], depth_d32: Option<&[u8]>, stencil_u8: Option<&[u8]>) {
    let (dst_chunks, _) = existing_raw.as_chunks_mut::<4>();
    match (depth_d32, stencil_u8) {
        (Some(d), Some(st)) => {
            let (d_chunks, _) = d.as_chunks::<4>();
            for ((dst, &[z0, z1, z2, _]), &s) in dst_chunks.iter_mut().zip(d_chunks).zip(st) {
                *dst = [z0, z1, z2, s];
            }
        }
        (Some(d), None) => {
            let (d_chunks, _) = d.as_chunks::<4>();
            for ([d0, d1, d2, _], &[z0, z1, z2, _]) in dst_chunks.iter_mut().zip(d_chunks) {
                *d0 = z0;
                *d1 = z1;
                *d2 = z2;
            }
        }
        (None, Some(st)) => {
            for ([_, _, _, d3], &s) in dst_chunks.iter_mut().zip(st) {
                *d3 = s;
            }
        }
        (None, None) => {}
    }
}

fn pack_z32_x24_s8(existing_raw: &mut [u8], depth_d32: Option<&[u8]>, stencil_u8: Option<&[u8]>) {
    let (dst_chunks, _) = existing_raw.as_chunks_mut::<8>();
    match (depth_d32, stencil_u8) {
        (Some(d), Some(st)) => {
            let (d_chunks, _) = d.as_chunks::<4>();
            for (([d0, d1, d2, d3, ds, _, _, _], &[z0, z1, z2, z3]), &s) in
                dst_chunks.iter_mut().zip(d_chunks).zip(st)
            {
                *d0 = z0;
                *d1 = z1;
                *d2 = z2;
                *d3 = z3;
                *ds = s;
            }
        }
        (Some(d), None) => {
            let (d_chunks, _) = d.as_chunks::<4>();
            for ([d0, d1, d2, d3, _, _, _, _], &[z0, z1, z2, z3]) in
                dst_chunks.iter_mut().zip(d_chunks)
            {
                *d0 = z0;
                *d1 = z1;
                *d2 = z2;
                *d3 = z3;
            }
        }
        (None, Some(st)) => {
            for ([_, _, _, _, ds, _, _, _], &s) in dst_chunks.iter_mut().zip(st) {
                *ds = s;
            }
        }
        (None, None) => {}
    }
}

pub(super) fn pack_zeta_depth_stencil(
    fmt: MaxwellZetaFormat,
    existing_raw: &mut [u8],
    depth_d32: Option<&[u8]>,
    stencil_u8: Option<&[u8]>,
) -> Result<(), GpuExecError> {
    let bpp = usize::try_from(fmt.bytes_per_pixel())
        .map_err(|_| GpuExecError::InvalidSurface("maxwell3d_zeta_size_overflow"))?;
    if !existing_raw.len().is_multiple_of(bpp) {
        return Err(GpuExecError::InvalidSurface("maxwell3d_zeta_size_mismatch"));
    }
    let px_count = existing_raw
        .len()
        .checked_div(bpp)
        .ok_or(GpuExecError::InvalidSurface("maxwell3d_zeta_size_overflow"))?;
    let expected_depth = px_count
        .checked_mul(4)
        .ok_or(GpuExecError::InvalidSurface("maxwell3d_zeta_size_overflow"))?;
    if let Some(d) = depth_d32
        && d.len() != expected_depth
    {
        return Err(GpuExecError::InvalidSurface("maxwell3d_zeta_size_mismatch"));
    }
    if let Some(s) = stencil_u8
        && s.len() != px_count
    {
        return Err(GpuExecError::InvalidSurface("maxwell3d_zeta_size_mismatch"));
    }
    match fmt {
        MaxwellZetaFormat::Z32Float => {
            if let Some(d) = depth_d32 {
                existing_raw.copy_from_slice(d);
            }
        }
        MaxwellZetaFormat::Z24UnormS8Uint => {
            pack_z24_s8(existing_raw, depth_d32, stencil_u8);
        }
        MaxwellZetaFormat::S8Z24Unorm => {
            pack_s8_z24(existing_raw, depth_d32, stencil_u8);
        }
        MaxwellZetaFormat::S8Uint => {
            if let Some(s) = stencil_u8 {
                existing_raw.copy_from_slice(s);
            }
        }
        MaxwellZetaFormat::Z32FloatX24S8Uint => {
            pack_z32_x24_s8(existing_raw, depth_d32, stencil_u8);
        }
        MaxwellZetaFormat::X8Z24Unorm | MaxwellZetaFormat::V8Z24Unorm => {
            pack_s8_z24(existing_raw, depth_d32, None);
        }
        MaxwellZetaFormat::Z16Unorm => {
            if let Some(d) = depth_d32 {
                let texels = existing_raw.as_chunks_mut::<2>().0;
                for (dst, &src) in texels.iter_mut().zip(d.as_chunks::<4>().0) {
                    *dst = f32_to_z16(f32::from_le_bytes(src));
                }
            }
        }
    }
    Ok(())
}

/// Block depth of the bytes that [`pack_dirty_surface_for_guest`] returns. They go to the physical
/// ranges of a single slice, which leave out the other slices of a block ([`BlockLinearRuns`]).
const PACKED_BLOCK_DEPTH_LOG2: u8 = 0;

#[expect(
    clippy::too_many_lines,
    reason = "packs Color RT, Depth/Stencil ZETA, and Fermi2d surfaces back to guest layout"
)]
pub(super) fn pack_dirty_surface_for_guest(
    rb: &DirtySurfaceReadback,
    turing_gob_swap: bool,
) -> Result<Cow<'_, [u8]>, GpuExecError> {
    match &rb.packing_meta {
        ResidentSurfacePackingMeta::Color { rt, .. } => {
            let (pixel_width, format) = rt_pixel_width_and_format(rt)?;
            let row_bytes = pixel_width
                .checked_mul(format.bytes_per_pixel())
                .ok_or(GpuExecError::InvalidSurface("maxwell3d_rt_size_overflow"))?;
            match rt.layout {
                Maxwell3dSurfaceLayout::Linear => {
                    let pitch_usize = usize::try_from(rt.width)
                        .map_err(|_| GpuExecError::InvalidSurface("maxwell3d_rt_size_overflow"))?;
                    let row_usize = usize::try_from(row_bytes)
                        .map_err(|_| GpuExecError::InvalidSurface("maxwell3d_rt_size_overflow"))?;
                    if pitch_usize == row_usize {
                        Ok(Cow::Borrowed(rb.color_or_depth_bytes.as_slice()))
                    } else {
                        let total = pitch_usize
                            .checked_mul(usize::try_from(rt.height).unwrap_or(0))
                            .ok_or(GpuExecError::InvalidSurface("maxwell3d_rt_size_overflow"))?;
                        let mut out = vec![0u8; total];
                        for y in 0..usize::try_from(rt.height).unwrap_or(0) {
                            let src_off = y.saturating_mul(row_usize);
                            let dst_off = y.saturating_mul(pitch_usize);
                            if let (Some(src_end), Some(dst_end)) = (
                                src_off.checked_add(row_usize),
                                dst_off.checked_add(row_usize),
                            ) && let (Some(src), Some(dst)) = (
                                rb.color_or_depth_bytes.get(src_off..src_end),
                                out.get_mut(dst_off..dst_end),
                            ) {
                                dst.copy_from_slice(src);
                            }
                        }
                        Ok(Cow::Owned(out))
                    }
                }
                Maxwell3dSurfaceLayout::BlockLinear {
                    block_height_log2,
                    block_depth_log2: _,
                } => {
                    let footprint = block_linear_footprint_bytes(
                        row_bytes,
                        rt.height,
                        1,
                        block_height_log2,
                        PACKED_BLOCK_DEPTH_LOG2,
                    )?;
                    let foot_usize = usize::try_from(footprint.get())
                        .map_err(|_| GpuExecError::InvalidSurface("maxwell3d_rt_size_overflow"))?;
                    let mut swizzled = vec![0u8; foot_usize];
                    let rect = BlockLinearSubrect {
                        surface: BlockLinearSurfaceDesc {
                            width_bytes: row_bytes,
                            height: rt.height,
                            depth: 1,
                            block_height_log2,
                            block_depth_log2: PACKED_BLOCK_DEPTH_LOG2,
                        },
                        origin_x_bytes: 0,
                        origin_y: 0,
                        origin_z: 0,
                        extent_x_bytes: row_bytes,
                        num_lines: rt.height,
                        pitch_linear: row_bytes,
                        reverse_linear_rows: false,
                    };
                    swizzle_subrect_with_gob_swap(
                        &mut swizzled,
                        &rb.color_or_depth_bytes,
                        rect,
                        turing_gob_swap,
                    )?;
                    Ok(Cow::Owned(swizzled))
                }
            }
        }
        ResidentSurfacePackingMeta::DepthStencil { zeta, .. } => {
            let (zeta_fmt, row_bytes, total_usize) = validate_zeta_surface(zeta)?;
            let mut raw_zeta = vec![0u8; total_usize];
            pack_zeta_depth_stencil(
                zeta_fmt,
                &mut raw_zeta,
                Some(rb.color_or_depth_bytes.as_slice()),
                rb.stencil_bytes.as_deref(),
            )?;
            match zeta.layout {
                Maxwell3dSurfaceLayout::Linear => Ok(Cow::Owned(raw_zeta)),
                Maxwell3dSurfaceLayout::BlockLinear {
                    block_height_log2,
                    block_depth_log2: _,
                } => {
                    let footprint = block_linear_footprint_bytes(
                        row_bytes,
                        zeta.height,
                        1,
                        block_height_log2,
                        PACKED_BLOCK_DEPTH_LOG2,
                    )?;
                    let foot_usize = usize::try_from(footprint.get()).map_err(|_| {
                        GpuExecError::InvalidSurface("maxwell3d_zeta_size_overflow")
                    })?;
                    let mut swizzled = vec![0u8; foot_usize];
                    let rect = BlockLinearSubrect {
                        surface: BlockLinearSurfaceDesc {
                            width_bytes: row_bytes,
                            height: zeta.height,
                            depth: 1,
                            block_height_log2,
                            block_depth_log2: PACKED_BLOCK_DEPTH_LOG2,
                        },
                        origin_x_bytes: 0,
                        origin_y: 0,
                        origin_z: 0,
                        extent_x_bytes: row_bytes,
                        num_lines: zeta.height,
                        pitch_linear: row_bytes,
                        reverse_linear_rows: false,
                    };
                    swizzle_subrect_with_gob_swap(&mut swizzled, &raw_zeta, rect, turing_gob_swap)?;
                    Ok(Cow::Owned(swizzled))
                }
            }
        }
        ResidentSurfacePackingMeta::Fermi2d { surface, bpp_bytes } => {
            let row_bytes = surface
                .width
                .checked_mul(*bpp_bytes)
                .ok_or(GpuExecError::InvalidSurface("fermi2d_size_overflow"))?;
            let row_usize = usize::try_from(row_bytes)
                .map_err(|_| GpuExecError::InvalidSurface("fermi2d_size_overflow"))?;
            let h_usize = usize::try_from(surface.height)
                .map_err(|_| GpuExecError::InvalidSurface("fermi2d_size_overflow"))?;
            match surface.layout {
                Fermi2dSurfaceLayout::Linear { pitch } => {
                    let pitch_usize = usize::try_from(pitch)
                        .map_err(|_| GpuExecError::InvalidSurface("fermi2d_size_overflow"))?;
                    if pitch_usize == row_usize {
                        Ok(Cow::Borrowed(rb.color_or_depth_bytes.as_slice()))
                    } else {
                        let total = pitch_usize
                            .checked_mul(h_usize)
                            .ok_or(GpuExecError::InvalidSurface("fermi2d_size_overflow"))?;
                        let mut out = vec![0u8; total];
                        for y in 0..h_usize {
                            let src_start = y.saturating_mul(row_usize);
                            let dst_start = y.saturating_mul(pitch_usize);
                            let copy_len = row_usize
                                .min(rb.color_or_depth_bytes.len().saturating_sub(src_start))
                                .min(out.len().saturating_sub(dst_start));
                            if let (Some(src), Some(dst)) = (
                                rb.color_or_depth_bytes
                                    .get(src_start..src_start.saturating_add(copy_len)),
                                out.get_mut(dst_start..dst_start.saturating_add(copy_len)),
                            ) {
                                dst.copy_from_slice(src);
                            }
                        }
                        Ok(Cow::Owned(out))
                    }
                }
                Fermi2dSurfaceLayout::BlockLinear {
                    block_height_log2,
                    block_depth_log2: _,
                } => {
                    let footprint = block_linear_footprint_bytes(
                        row_bytes,
                        surface.height,
                        1,
                        block_height_log2,
                        PACKED_BLOCK_DEPTH_LOG2,
                    )?;
                    let foot_usize = usize::try_from(footprint.get())
                        .map_err(|_| GpuExecError::InvalidSurface("fermi2d_size_overflow"))?;
                    let mut swizzled = vec![0u8; foot_usize];
                    let rect = BlockLinearSubrect {
                        surface: BlockLinearSurfaceDesc {
                            width_bytes: row_bytes,
                            height: surface.height,
                            depth: 1,
                            block_height_log2,
                            block_depth_log2: PACKED_BLOCK_DEPTH_LOG2,
                        },
                        origin_x_bytes: 0,
                        origin_y: 0,
                        origin_z: 0,
                        extent_x_bytes: row_bytes,
                        num_lines: surface.height,
                        pitch_linear: row_bytes,
                        reverse_linear_rows: false,
                    };
                    swizzle_subrect_with_gob_swap(
                        &mut swizzled,
                        &rb.color_or_depth_bytes,
                        rect,
                        turing_gob_swap,
                    )?;
                    Ok(Cow::Owned(swizzled))
                }
            }
        }
        ResidentSurfacePackingMeta::Layers { .. } => Err(GpuExecError::InvalidSurface(
            "storage_image_uses_layer_packer",
        )),
    }
}

pub(super) fn pack_dirty_storage_image_layers(
    rb: &DirtySurfaceReadback,
    turing_gob_swap: bool,
) -> Result<Vec<Vec<u8>>, GpuExecError> {
    let ResidentSurfacePackingMeta::Layers {
        width,
        height,
        depth,
        array_layers,
        bpp_bytes,
        is_pitch,
        pitch_bytes,
        block_height_log2,
        block_depth_log2,
        ..
    } = &rb.packing_meta
    else {
        return Err(GpuExecError::InvalidSurface("storage_image_meta_mismatch"));
    };
    let row_bytes = width
        .checked_mul(*bpp_bytes)
        .ok_or(GpuExecError::InvalidSurface(
            "maxwell3d_storage_image_overflow",
        ))?;
    let row_usize = usize::try_from(row_bytes)
        .map_err(|_| GpuExecError::InvalidSurface("maxwell3d_storage_image_overflow"))?;
    let h_usize = usize::try_from(*height)
        .map_err(|_| GpuExecError::InvalidSurface("maxwell3d_storage_image_overflow"))?;
    let d_u32 = (*depth).max(1);
    let d_usize = usize::try_from(d_u32)
        .map_err(|_| GpuExecError::InvalidSurface("maxwell3d_storage_image_overflow"))?;
    let slice_linear_bytes = row_usize
        .checked_mul(h_usize)
        .ok_or(GpuExecError::InvalidSurface(
            "maxwell3d_storage_image_overflow",
        ))?;
    let layer_linear_bytes =
        slice_linear_bytes
            .checked_mul(d_usize)
            .ok_or(GpuExecError::InvalidSurface(
                "maxwell3d_storage_image_overflow",
            ))?;
    let layers = usize::try_from((*array_layers).max(1))
        .map_err(|_| GpuExecError::InvalidSurface("maxwell3d_storage_image_overflow"))?;
    let mut out_layers = Vec::with_capacity(layers);
    for layer in 0..layers {
        let start = layer.saturating_mul(layer_linear_bytes);
        let end = start.saturating_add(layer_linear_bytes);
        let linear =
            rb.color_or_depth_bytes
                .get(start..end)
                .ok_or(GpuExecError::InvalidSurface(
                    "maxwell3d_storage_image_overflow",
                ))?;
        if *is_pitch {
            let pitch_usize = usize::try_from(*pitch_bytes).unwrap_or(row_usize);
            if pitch_usize <= row_usize {
                out_layers.push(linear.to_vec());
            } else {
                let total = pitch_usize
                    .checked_mul(h_usize)
                    .and_then(|v| v.checked_mul(d_usize))
                    .ok_or(GpuExecError::InvalidSurface(
                        "maxwell3d_storage_image_overflow",
                    ))?;
                let mut pitched = vec![0u8; total];
                for y in 0..h_usize.saturating_mul(d_usize) {
                    let s0 = y.saturating_mul(row_usize);
                    let d0 = y.saturating_mul(pitch_usize);
                    if let (Some(src), Some(dst)) = (
                        linear.get(s0..s0.saturating_add(row_usize)),
                        pitched.get_mut(d0..d0.saturating_add(row_usize)),
                    ) {
                        dst.copy_from_slice(src);
                    }
                }
                out_layers.push(pitched);
            }
        } else {
            let footprint = block_linear_footprint_bytes(
                row_bytes,
                *height,
                d_u32,
                *block_height_log2,
                *block_depth_log2,
            )?;
            let foot_usize = usize::try_from(footprint.get())
                .map_err(|_| GpuExecError::InvalidSurface("maxwell3d_storage_image_overflow"))?;
            let mut swizzled = vec![0u8; foot_usize];
            for z in 0..d_u32 {
                let z_usize = usize::try_from(z).unwrap_or(0);
                let s0 = z_usize.saturating_mul(slice_linear_bytes);
                let s1 = s0.saturating_add(slice_linear_bytes);
                let slice_bytes = linear.get(s0..s1).ok_or(GpuExecError::InvalidSurface(
                    "maxwell3d_storage_image_overflow",
                ))?;
                let rect = BlockLinearSubrect {
                    surface: BlockLinearSurfaceDesc {
                        width_bytes: row_bytes,
                        height: *height,
                        depth: d_u32,
                        block_height_log2: *block_height_log2,
                        block_depth_log2: *block_depth_log2,
                    },
                    origin_x_bytes: 0,
                    origin_y: 0,
                    origin_z: z,
                    extent_x_bytes: row_bytes,
                    num_lines: *height,
                    pitch_linear: row_bytes,
                    reverse_linear_rows: false,
                };
                swizzle_subrect_with_gob_swap(&mut swizzled, slice_bytes, rect, turing_gob_swap)?;
            }
            out_layers.push(swizzled);
        }
    }
    Ok(out_layers)
}

pub(super) fn resolve_clear_rect(
    scissor: Option<viberden_gpu_core::Maxwell3dScissor>,
    window_origin: Maxwell3dWindowOrigin,
    surface_clip: Maxwell3dSurfaceClip,
    target_w: u32,
    target_h: u32,
) -> Option<Maxwell3dScissor> {
    if target_w == 0 || target_h == 0 {
        return None;
    }
    let Some(sc) = scissor else {
        return Some(Maxwell3dScissor::full_target(target_w, target_h));
    };
    let x0 = u32::from(sc.min_x).min(target_w);
    let x1 = u32::from(sc.max_x).min(target_w);
    let (raw_y0, raw_y1) = match window_origin.mode {
        Maxwell3dWindowOriginMode::UpperLeft => (i32::from(sc.min_y), i32::from(sc.max_y)),
        Maxwell3dWindowOriginMode::LowerLeft => {
            let clip_h = i32::from(surface_clip.height);
            (
                clip_h.saturating_sub(i32::from(sc.max_y)),
                clip_h.saturating_sub(i32::from(sc.min_y)),
            )
        }
    };
    let y0 = u32::try_from(raw_y0.max(0)).ok()?.min(target_h);
    let y1 = u32::try_from(raw_y1.max(0)).ok()?.min(target_h);
    if x1 <= x0 || y1 <= y0 {
        return None;
    }
    Some(Maxwell3dScissor {
        x: i32::try_from(x0).ok()?,
        y: i32::try_from(y0).ok()?,
        width: x1.wrapping_sub(x0),
        height: y1.wrapping_sub(y0),
    })
}

pub(super) const fn is_full_target_rect(rect: Maxwell3dScissor, width: u32, height: u32) -> bool {
    rect.x == 0 && rect.y == 0 && rect.width == width && rect.height == height
}

pub(super) const fn supports_partial_clear_format(format: MaxwellRtFormat) -> bool {
    matches!(
        format,
        MaxwellRtFormat::A8B8G8R8Unorm | MaxwellRtFormat::A8R8G8B8Unorm
    ) || format.has_ignored_alpha()
}

enum PartialClearLayout {
    Lanes {
        lane_bytes: usize,
        native_mask: [bool; 4],
    },
    PackedX1R5G5B5 {
        bit_mask: u16,
    },
}

fn partial_clear_layout(
    format: MaxwellRtFormat,
    mask: [bool; 4],
) -> Result<PartialClearLayout, GpuExecError> {
    match format {
        MaxwellRtFormat::A8B8G8R8Unorm
        | MaxwellRtFormat::X8B8G8R8Unorm
        | MaxwellRtFormat::X8B8G8R8Srgb => Ok(PartialClearLayout::Lanes {
            lane_bytes: 1,
            native_mask: mask,
        }),
        MaxwellRtFormat::A8R8G8B8Unorm
        | MaxwellRtFormat::X8R8G8B8Unorm
        | MaxwellRtFormat::X8R8G8B8Srgb => Ok(PartialClearLayout::Lanes {
            lane_bytes: 1,
            native_mask: [mask[2], mask[1], mask[0], mask[3]],
        }),
        MaxwellRtFormat::X1R5G5B5Unorm => {
            let mut bit_mask = 0u16;
            if mask[0] {
                bit_mask |= 0x7C00;
            }
            if mask[1] {
                bit_mask |= 0x03E0;
            }
            if mask[2] {
                bit_mask |= 0x001F;
            }
            if mask[3] {
                bit_mask |= 0x8000;
            }
            Ok(PartialClearLayout::PackedX1R5G5B5 { bit_mask })
        }
        MaxwellRtFormat::R16G16B16X16Float => Ok(PartialClearLayout::Lanes {
            lane_bytes: 2,
            native_mask: mask,
        }),
        MaxwellRtFormat::R32G32B32X32Float
        | MaxwellRtFormat::R32G32B32X32Sint
        | MaxwellRtFormat::R32G32B32X32Uint => Ok(PartialClearLayout::Lanes {
            lane_bytes: 4,
            native_mask: mask,
        }),
        _ => Err(GpuExecError::UnsupportedOp {
            op: "maxwell3d_partial_clear_format",
        }),
    }
}

pub(super) fn merge_masked_color_rect(
    existing_native: &[u8],
    format: MaxwellRtFormat,
    clear_pixel_native: &[u8],
    width: u32,
    rect: Maxwell3dScissor,
    mask: [bool; 4],
) -> Result<Vec<u8>, GpuExecError> {
    let layout = partial_clear_layout(format, mask)?;
    let bpp = usize::try_from(format.bytes_per_pixel())
        .map_err(|_| GpuExecError::InvalidSurface("maxwell3d_invalid_clear_rect"))?;
    if clear_pixel_native.len() != bpp {
        return Err(GpuExecError::InvalidSurface("maxwell3d_invalid_clear_rect"));
    }
    let mut out = existing_native.to_vec();
    let x0 = u32::try_from(rect.x)
        .map_err(|_| GpuExecError::InvalidSurface("maxwell3d_invalid_clear_rect"))?;
    let y0 = u32::try_from(rect.y)
        .map_err(|_| GpuExecError::InvalidSurface("maxwell3d_invalid_clear_rect"))?;
    let x1 = x0
        .checked_add(rect.width)
        .ok_or(GpuExecError::InvalidSurface("maxwell3d_invalid_clear_rect"))?;
    let y1 = y0
        .checked_add(rect.height)
        .ok_or(GpuExecError::InvalidSurface("maxwell3d_invalid_clear_rect"))?;
    if x1 > width {
        return Err(GpuExecError::InvalidSurface("maxwell3d_invalid_clear_rect"));
    }
    for y in y0..y1 {
        let row_px = usize::try_from(y)
            .ok()
            .and_then(|yu| {
                usize::try_from(width)
                    .ok()
                    .and_then(|wu| yu.checked_mul(wu))
            })
            .ok_or(GpuExecError::InvalidSurface("maxwell3d_invalid_clear_rect"))?;
        for x in x0..x1 {
            let px_off = usize::try_from(x)
                .ok()
                .and_then(|xu| row_px.checked_add(xu))
                .and_then(|p| p.checked_mul(bpp))
                .ok_or(GpuExecError::InvalidSurface("maxwell3d_invalid_clear_rect"))?;
            let dst = out
                .get_mut(px_off..px_off.saturating_add(bpp))
                .ok_or(GpuExecError::InvalidSurface("maxwell3d_invalid_clear_rect"))?;
            match layout {
                PartialClearLayout::Lanes {
                    lane_bytes,
                    native_mask,
                } => {
                    for (lane_idx, &enabled) in native_mask.iter().enumerate() {
                        if enabled {
                            let start = lane_idx.saturating_mul(lane_bytes);
                            let end = start.saturating_add(lane_bytes);
                            if let (Some(dst_lane), Some(src_lane)) =
                                (dst.get_mut(start..end), clear_pixel_native.get(start..end))
                            {
                                dst_lane.copy_from_slice(src_lane);
                            }
                        }
                    }
                }
                PartialClearLayout::PackedX1R5G5B5 { bit_mask } => {
                    if let (Some(&[o0, o1]), Some(&[n0, n1])) = (
                        dst.first_chunk::<2>(),
                        clear_pixel_native.first_chunk::<2>(),
                    ) {
                        let old_word = u16::from_le_bytes([o0, o1]);
                        let new_word = u16::from_le_bytes([n0, n1]);
                        let merged = old_word ^ ((old_word ^ new_word) & bit_mask);
                        dst.copy_from_slice(&merged.to_le_bytes());
                    }
                }
            }
        }
    }
    Ok(out)
}

pub(super) fn apply_zeta_clear_rect_ds(
    fmt: MaxwellZetaFormat,
    existing_raw: &mut [u8],
    width: u32,
    rect: Maxwell3dScissor,
    clear_depth: Option<f32>,
    clear_stencil: Option<u8>,
) -> Result<(), GpuExecError> {
    if let Some(d) = clear_depth
        && !(0.0..=1.0).contains(&d)
    {
        return Err(GpuExecError::InvalidSurface(
            "maxwell3d_invalid_clear_depth",
        ));
    }
    let bpp = usize::try_from(fmt.bytes_per_pixel())
        .map_err(|_| GpuExecError::InvalidSurface("maxwell3d_invalid_clear_rect"))?;
    let x0 = u32::try_from(rect.x)
        .map_err(|_| GpuExecError::InvalidSurface("maxwell3d_invalid_clear_rect"))?;
    let y0 = u32::try_from(rect.y)
        .map_err(|_| GpuExecError::InvalidSurface("maxwell3d_invalid_clear_rect"))?;
    let x1 = x0
        .checked_add(rect.width)
        .ok_or(GpuExecError::InvalidSurface("maxwell3d_invalid_clear_rect"))?;
    let y1 = y0
        .checked_add(rect.height)
        .ok_or(GpuExecError::InvalidSurface("maxwell3d_invalid_clear_rect"))?;
    if x1 > width {
        return Err(GpuExecError::InvalidSurface("maxwell3d_invalid_clear_rect"));
    }
    let depth_word = clear_depth.map(|d| match fmt {
        MaxwellZetaFormat::Z24UnormS8Uint
        | MaxwellZetaFormat::S8Z24Unorm
        | MaxwellZetaFormat::X8Z24Unorm
        | MaxwellZetaFormat::V8Z24Unorm => f32_to_z24(d).to_le_bytes(),
        MaxwellZetaFormat::Z32Float
        | MaxwellZetaFormat::Z16Unorm
        | MaxwellZetaFormat::S8Uint
        | MaxwellZetaFormat::Z32FloatX24S8Uint => d.to_le_bytes(),
    });
    for y in y0..y1 {
        let row_px = usize::try_from(y)
            .ok()
            .and_then(|yu| {
                usize::try_from(width)
                    .ok()
                    .and_then(|wu| yu.checked_mul(wu))
            })
            .ok_or(GpuExecError::InvalidSurface("maxwell3d_invalid_clear_rect"))?;
        for x in x0..x1 {
            let px_off = usize::try_from(x)
                .ok()
                .and_then(|xu| row_px.checked_add(xu))
                .and_then(|p| p.checked_mul(bpp))
                .ok_or(GpuExecError::InvalidSurface("maxwell3d_invalid_clear_rect"))?;
            let dst = existing_raw
                .get_mut(px_off..px_off.saturating_add(bpp))
                .ok_or(GpuExecError::InvalidSurface("maxwell3d_invalid_clear_rect"))?;
            write_zeta_pixel_ds(fmt, dst, depth_word, clear_stencil)?;
        }
    }
    Ok(())
}

pub(super) fn prepare_zeta_clear_raw_slice(
    zeta: &viberden_gpu_core::Maxwell3dZetaTarget,
    origin_z: u32,
    rect: Maxwell3dScissor,
    clear_depth: Option<f32>,
    clear_stencil: Option<u8>,
    turing_gob_swap: bool,
    bus: &mut dyn GpuMemoryBus,
) -> Result<Vec<u8>, GpuExecError> {
    let (fmt, mut raw, _) =
        read_zeta_raw_with_swizzled_slice(zeta, origin_z, bus, None, turing_gob_swap)?;
    apply_zeta_clear_rect_ds(fmt, &mut raw, zeta.width, rect, clear_depth, clear_stencil)?;
    Ok(raw)
}

type InitialZetaState = (
    Option<(
        viberden_gpu_core::maxwell::Maxwell3dZetaTarget,
        MaxwellZetaFormat,
        Vec<u8>,
        Option<Vec<u8>>,
    )>,
    Option<Vec<u8>>,
    Option<Vec<u8>>,
    MaxwellDepthFormat,
);

fn crop_linear_rect(
    bytes: &[u8],
    src_w: u32,
    dst_w: u32,
    dst_h: u32,
    elem_bytes: usize,
) -> Vec<u8> {
    if src_w == dst_w {
        let len = (dst_w as usize)
            .saturating_mul(dst_h as usize)
            .saturating_mul(elem_bytes);
        return bytes.get(..len).unwrap_or(bytes).to_vec();
    }
    let row_src = (src_w as usize).saturating_mul(elem_bytes);
    let row_dst = (dst_w as usize).saturating_mul(elem_bytes);
    let mut out = vec![0u8; row_dst.saturating_mul(dst_h as usize)];
    for y in 0..dst_h as usize {
        let s_off = y.saturating_mul(row_src);
        let d_off = y.saturating_mul(row_dst);
        if let (Some(src_row), Some(dst_row)) = (
            bytes.get(s_off..s_off.saturating_add(row_dst)),
            out.get_mut(d_off..d_off.saturating_add(row_dst)),
        ) {
            dst_row.copy_from_slice(src_row);
        }
    }
    out
}

fn merge_linear_rect(
    dst: &mut [u8],
    dst_w: u32,
    src: &[u8],
    src_w: u32,
    src_h: u32,
    elem_bytes: usize,
) {
    if dst_w == src_w && dst.len() == src.len() {
        dst.copy_from_slice(src);
        return;
    }
    let row_dst = (dst_w as usize).saturating_mul(elem_bytes);
    let row_src = (src_w as usize).saturating_mul(elem_bytes);
    for y in 0..src_h as usize {
        let d_off = y.saturating_mul(row_dst);
        let s_off = y.saturating_mul(row_src);
        if let (Some(dst_row), Some(src_row)) = (
            dst.get_mut(d_off..d_off.saturating_add(row_src)),
            src.get(s_off..s_off.saturating_add(row_src)),
        ) {
            dst_row.copy_from_slice(src_row);
        }
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "reads optional ZETA attachment with cropping and Switch 2 GOB swap"
)]
pub(super) fn fetch_initial_zeta_for_draw(
    cmd: &Maxwell3dDrawSnapshot,
    depth_state: DepthState,
    stencil_enable: bool,
    fb_w: u32,
    fb_h: u32,
    turing_gob_swap: bool,
    bus: &mut dyn GpuMemoryBus,
    scratch: &mut DrawScratchBuffers,
) -> Result<InitialZetaState, GpuExecError> {
    let need_depth =
        depth_state.test_enable || depth_state.write_enable || depth_state.bounds_test_enable;
    let (zeta_state, initial_depth_d32, initial_stencil_u8) = if need_depth || stencil_enable {
        let zeta = cmd
            .zeta
            .ok_or(GpuExecError::InvalidSurface("maxwell3d_missing_zeta"))?;
        let (zeta_fmt, raw_zeta, swizzled_zeta) =
            read_zeta_raw_with_swizzled_gob_swap(&zeta, bus, Some(scratch), turing_gob_swap)?;
        let (d32, s8) = unpack_zeta_depth_stencil(zeta_fmt, &raw_zeta, need_depth, stencil_enable)?;
        let cropped_d32 = d32.map(|v| {
            if zeta.width == fb_w && zeta.height == fb_h {
                v
            } else {
                crop_linear_rect(&v, zeta.width, fb_w, fb_h, 4)
            }
        });
        let cropped_s8 = s8.map(|v| {
            if zeta.width == fb_w && zeta.height == fb_h {
                v
            } else {
                crop_linear_rect(&v, zeta.width, fb_w, fb_h, 1)
            }
        });
        (
            Some((zeta, zeta_fmt, raw_zeta, swizzled_zeta)),
            cropped_d32,
            cropped_s8,
        )
    } else {
        (None, None, None)
    };
    let depth_format = zeta_state
        .as_ref()
        .map_or(Ok(MaxwellDepthFormat::D32SfloatS8Uint), |(_, fmt, _, _)| {
            map_zeta_host_depth(*fmt)
        })?;
    Ok((
        zeta_state,
        initial_depth_d32,
        initial_stencil_u8,
        depth_format,
    ))
}

type RtPixelReadback = (Vec<Option<Vec<u8>>>, Vec<Vec<u8>>, Vec<Option<Vec<u8>>>);

pub(super) fn read_all_rt_pixels(
    rts: &[Option<Maxwell3dRenderTarget>],
    formats: &[MaxwellRtFormat],
    fb_w: u32,
    fb_h: u32,
    turing_gob_swap: bool,
    bus: &mut dyn GpuMemoryBus,
    scratch: &mut DrawScratchBuffers,
) -> Result<RtPixelReadback, GpuExecError> {
    let mut full_rt_pixels = Vec::with_capacity(rts.len());
    let mut cropped_rt_pixels = Vec::with_capacity(rts.len());
    let mut swizzled_rt_pixels = Vec::with_capacity(rts.len());
    for (slot, opt_rt) in rts.iter().enumerate() {
        let Some(rt) = opt_rt else {
            let bpp = formats.get(slot).map_or(4usize, |f| {
                usize::try_from(f.bytes_per_pixel()).unwrap_or(4)
            });
            let dummy_len = usize::try_from(fb_w)
                .ok()
                .and_then(|w| w.checked_mul(usize::try_from(fb_h).ok()?))
                .and_then(|px| px.checked_mul(bpp))
                .ok_or(GpuExecError::InvalidSurface("maxwell3d_rt_size_overflow"))?;
            full_rt_pixels.push(None);
            swizzled_rt_pixels.push(None);
            cropped_rt_pixels.push(vec![0u8; dummy_len]);
            continue;
        };
        let (full, swizzled) =
            read_rt_pixels_with_swizzled_inner(rt, bus, Some(scratch), turing_gob_swap)?;
        swizzled_rt_pixels.push(swizzled);
        let (rt_w, fmt) = rt_pixel_width_and_format(rt)?;
        if rt_w == fb_w && rt.height == fb_h {
            full_rt_pixels.push(None);
            cropped_rt_pixels.push(full);
        } else {
            let bpp = usize::try_from(fmt.bytes_per_pixel()).unwrap_or(4);
            let cropped = crop_linear_rect(&full, rt_w, fb_w, fb_h, bpp);
            full_rt_pixels.push(Some(full));
            cropped_rt_pixels.push(cropped);
        }
    }
    Ok((full_rt_pixels, cropped_rt_pixels, swizzled_rt_pixels))
}

type DrawReplyPayload = (
    Vec<Vec<u8>>,
    Option<Vec<u8>>,
    Option<Vec<u8>>,
    Vec<(u32, Vec<u8>)>,
);

type ZetaWritebackState = (
    viberden_gpu_core::maxwell::Maxwell3dZetaTarget,
    MaxwellZetaFormat,
    Vec<u8>,
    Option<Vec<u8>>,
);

#[cfg(test)]
#[expect(
    clippy::too_many_arguments,
    reason = "writes back color, depth/stencil, and SSBO readbacks with min-extent subrect merging"
)]
pub(super) fn write_draw_readbacks_to_bus(
    rts: &[Option<Maxwell3dRenderTarget>],
    full_rt_pixels: &mut [Option<Vec<u8>>],
    swizzled_rt_pixels: &mut [Option<Vec<u8>>],
    fb_w: u32,
    fb_h: u32,
    zeta_state: Option<ZetaWritebackState>,
    ssbo_writebacks: &[SsboWritebackEntry],
    payload: DrawReplyPayload,
    bus: &mut dyn GpuMemoryBus,
    scratch: &mut DrawScratchBuffers,
) -> Result<(), GpuExecError> {
    write_draw_readbacks_to_bus_gob_swap(
        rts,
        full_rt_pixels,
        swizzled_rt_pixels,
        fb_w,
        fb_h,
        zeta_state,
        ssbo_writebacks,
        payload,
        false,
        bus,
        scratch,
    )
}

#[expect(
    clippy::too_many_arguments,
    reason = "writes back color, depth/stencil, and SSBO readbacks with min-extent subrect merging"
)]
pub(super) fn write_draw_readbacks_to_bus_gob_swap(
    rts: &[Option<Maxwell3dRenderTarget>],
    full_rt_pixels: &mut [Option<Vec<u8>>],
    swizzled_rt_pixels: &mut [Option<Vec<u8>>],
    fb_w: u32,
    fb_h: u32,
    zeta_state: Option<ZetaWritebackState>,
    ssbo_writebacks: &[SsboWritebackEntry],
    (rt_pixels_out, depth_out, stencil_out, ssbo_readbacks): DrawReplyPayload,
    turing_gob_swap: bool,
    bus: &mut dyn GpuMemoryBus,
    scratch: &mut DrawScratchBuffers,
) -> Result<(), GpuExecError> {
    for (binding, bytes) in ssbo_readbacks {
        if let Some(entry) = ssbo_writebacks.iter().find(|e| e.binding == binding) {
            // Publish ONLY changed spans inside [sub_offset..] relative to the upload snapshot:
            // never overwrites prefix [aligned_base..guest_va) (#249 [B1]), preserves concurrent
            // Guest CPU writes to untouched bytes (#257 [B1]), and streams directly without
            // allocating a `Vec<Range<usize>>` (#261 [D]).
            let logical = bytes
                .get(entry.sub_offset..)
                .ok_or(GpuExecError::InvalidSurface("maxwell3d_ssbo_writeback_oob"))?;
            for_each_changed_byte_span(&entry.upload_logical, logical, |span| {
                let range = span_to_gpu_range(entry.guest_va, &span)?;
                let slice = logical
                    .get(span)
                    .ok_or(GpuExecError::InvalidSurface("maxwell3d_ssbo_writeback_oob"))?;
                bus.write_gpu(range.gpu_va(), slice)
            })?;
        }
    }
    for (idx, ((opt_rt, raw), full)) in rts
        .iter()
        .zip(rt_pixels_out)
        .zip(full_rt_pixels.iter_mut())
        .enumerate()
    {
        let mut pre_swizzled = swizzled_rt_pixels.get_mut(idx).and_then(Option::take);
        let Some(rt) = opt_rt else {
            scratch.return_rt_linear(raw);
            if let Some(full_buf) = full.take() {
                scratch.return_rt_linear(full_buf);
            }
            if let Some(swiz) = pre_swizzled {
                scratch.return_rt_swizzled(swiz);
            }
            continue;
        };
        let (rt_w, fmt) = rt_pixel_width_and_format(rt)?;
        if rt_w == fb_w && rt.height == fb_h {
            write_rt_readback_with_swizzled_mut_gob_swap(
                rt,
                &raw,
                pre_swizzled.as_mut(),
                turing_gob_swap,
                bus,
            )?;
        } else if let Some(full_buf) = full.as_mut() {
            let bpp = usize::try_from(fmt.bytes_per_pixel()).unwrap_or(4);
            merge_linear_rect(full_buf, rt_w, &raw, fb_w, fb_h, bpp);
            write_rt_readback_with_swizzled_mut_gob_swap(
                rt,
                full_buf,
                pre_swizzled.as_mut(),
                turing_gob_swap,
                bus,
            )?;
        } else {
            write_rt_readback_with_swizzled_mut_gob_swap(
                rt,
                &raw,
                pre_swizzled.as_mut(),
                turing_gob_swap,
                bus,
            )?;
        }
        scratch.return_rt_linear(raw);
        if let Some(full_buf) = full.take() {
            scratch.return_rt_linear(full_buf);
        }
        if let Some(swiz) = pre_swizzled {
            scratch.return_rt_swizzled(swiz);
        }
    }
    if let Some((zeta, zeta_fmt, mut raw_zeta, mut swizzled_zeta)) = zeta_state {
        if depth_out.is_some() || stencil_out.is_some() {
            if zeta.width == fb_w && zeta.height == fb_h {
                pack_zeta_depth_stencil(
                    zeta_fmt,
                    &mut raw_zeta,
                    depth_out.as_deref(),
                    stencil_out.as_deref(),
                )?;
            } else {
                let (mut full_d, mut full_s) = unpack_zeta_depth_stencil(
                    zeta_fmt,
                    &raw_zeta,
                    depth_out.is_some(),
                    stencil_out.is_some(),
                )?;
                if let (Some(dst_d), Some(src_d)) = (full_d.as_mut(), depth_out.as_deref()) {
                    merge_linear_rect(dst_d, zeta.width, src_d, fb_w, fb_h, 4);
                }
                if let (Some(dst_s), Some(src_s)) = (full_s.as_mut(), stencil_out.as_deref()) {
                    merge_linear_rect(dst_s, zeta.width, src_s, fb_w, fb_h, 1);
                }
                pack_zeta_depth_stencil(
                    zeta_fmt,
                    &mut raw_zeta,
                    full_d.as_deref(),
                    full_s.as_deref(),
                )?;
            }
            write_zeta_raw_with_swizzled_gob_swap(
                &zeta,
                &raw_zeta,
                swizzled_zeta.as_mut(),
                turing_gob_swap,
                bus,
            )?;
        }
        scratch.return_zeta_linear(raw_zeta);
        if let Some(swiz) = swizzled_zeta {
            scratch.return_zeta_swizzled(swiz);
        }
    }
    if let Some(depth_buf) = depth_out {
        scratch.return_depth_readback(depth_buf);
    }
    if let Some(stencil_buf) = stencil_out {
        scratch.return_stencil_readback(stencil_buf);
    }
    Ok(())
}
