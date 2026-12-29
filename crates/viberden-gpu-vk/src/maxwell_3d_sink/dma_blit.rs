//! DMA copies over memory that images of the GPU owe, done by the GPU as 2D blits.
//!
//! The engine writes bytes, so on the CPU a copy over a drawn image first waits for the GPU to give
//! the whole image back. A copy whose rows are the texels of a surface is a blit of one texel to one
//! texel, and the images under it hand their other bytes over as they do for any blit.

use ash::vk;
use viberden_gpu_core::maxwell::{
    DmaCopyOp, DmaOperandLayout, Fermi2dFilter, Fermi2dSurface, Fermi2dSurfaceLayout, GpuExecError,
    GpuMemoryBus,
};
use viberden_hw_spec::maxwell::{DmaRemapSwizzle, MaxwellRtFormat};
use viberden_types::GpuVAddr;

use super::blit::SurfaceBlit;
use super::data_image_split::{SplitDataStage, SplitImageStage};
use super::data_stage::ImageWorkSeqBudget;
use super::residency::{build_fermi2d_resident_key, is_scattered_fermi2d};
use super::worker::ActiveSessionKey;
use crate::fermi_2d_sink::map_fermi2d_format_to_vk;
use crate::maxwell_3d_state::Maxwell3dSampleCount;

/// Longest side of a surface that any device has images for.
const MAX_SIDE: u32 = 16 << 10;

/// Rows of texels, with the corner where they start on a surface.
type Operand = (Fermi2dSurface, (u32, u32));

/// A copy of the DMA engine as a blit between two surfaces.
#[derive(Debug, Clone, Copy)]
pub struct DmaBlit {
    src: Operand,
    dst: Operand,
    texels: (u32, u32),
    work_seqs: ImageWorkSeqBudget,
}

/// Bytes of one element when the copy moves elements as they are, without swizzles or constants.
fn element_bytes(copy: &DmaCopyOp) -> Option<u32> {
    let Some(remap) = copy.remap else {
        return Some(1);
    };
    let control = remap.control;
    let as_they_are = [
        DmaRemapSwizzle::SrcX,
        DmaRemapSwizzle::SrcY,
        DmaRemapSwizzle::SrcZ,
        DmaRemapSwizzle::SrcW,
    ];
    let count = usize::from(control.dst_component_count);
    let is_plain = control.src_component_count == control.dst_component_count
        && control.dst_components.get(..count)? == as_they_are.get(..count)?;
    is_plain.then_some(
        u32::from(control.component_size_bytes)
            .checked_mul(u32::from(control.dst_component_count))?,
    )
}

const fn format_of(element_bytes: u32) -> Option<MaxwellRtFormat> {
    Some(match element_bytes {
        1 => MaxwellRtFormat::R8Unorm,
        2 => MaxwellRtFormat::R8G8Unorm,
        4 => MaxwellRtFormat::A8B8G8R8Unorm,
        8 => MaxwellRtFormat::R16G16B16A16Unorm,
        16 => MaxwellRtFormat::R32G32B32A32Uint,
        _ => return None,
    })
}

/// The surface that `layout` has at `address`, `None` when a blit cannot say it.
fn operand(
    address: GpuVAddr,
    layout: DmaOperandLayout,
    element_bytes: u32,
    (columns, rows): (u32, u32),
) -> Option<Operand> {
    let (width, height, layout, corner) = match layout {
        DmaOperandLayout::Linear1D => return None,
        DmaOperandLayout::Pitch2D { pitch } => {
            let pitch = u32::try_from(pitch).ok()?;
            if pitch < columns.checked_mul(element_bytes)? {
                return None;
            }
            (
                columns,
                rows,
                Fermi2dSurfaceLayout::Linear { pitch },
                (0, 0),
            )
        }
        DmaOperandLayout::BlockLinear {
            block_size,
            width,
            height,
            depth: 1,
            layer: 0,
            origin_x,
            origin_y,
        } if block_size.width_log2 == 0 => {
            let layout = Fermi2dSurfaceLayout::BlockLinear {
                block_height_log2: block_size.height_log2,
                block_depth_log2: block_size.depth_log2,
            };
            let corner = (u32::from(origin_x), u32::from(origin_y));
            (width, height, layout, corner)
        }
        DmaOperandLayout::BlockLinear { .. } => return None,
    };
    let fits = corner.0.checked_add(columns)? <= width && corner.1.checked_add(rows)? <= height;
    if !fits || width > MAX_SIDE || height > MAX_SIDE {
        return None;
    }
    let surface = Fermi2dSurface {
        address,
        format: format_of(element_bytes)? as u32,
        width,
        height,
        depth: 1,
        layer: 0,
        layout,
    };
    (!is_scattered_fermi2d(&surface)).then_some((surface, corner))
}

fn offsets((x, y): (u32, u32), (columns, rows): (u32, u32)) -> Option<[vk::Offset3D; 2]> {
    let at = |x: u32, y: u32, z| {
        Some(vk::Offset3D {
            x: i32::try_from(x).ok()?,
            y: i32::try_from(y).ok()?,
            z,
        })
    };
    Some([
        at(x, y, 0)?,
        at(x.checked_add(columns)?, y.checked_add(rows)?, 1)?,
    ])
}

impl SplitDataStage {
    /// The blit that does what `copy` does, `None` when only the CPU can do it.
    pub fn prepare_dma_blit(&mut self, copy: &DmaCopyOp) -> Option<Box<DmaBlit>> {
        let bytes = element_bytes(copy)?;
        let texels = (copy.line_length_in, copy.line_count);
        if !copy.multi_line || texels.0 == 0 || texels.1 == 0 {
            return None;
        }
        let src = operand(copy.src_va, copy.src_layout, bytes, texels)?;
        let dst = operand(copy.dst_va, copy.dst_layout, bytes, texels)?;
        Some(Box::new(DmaBlit {
            src,
            dst,
            texels,
            work_seqs: self.data.alloc_image_work_seqs(),
        }))
    }
}

impl SplitImageStage {
    /// Does the copy on the GPU when an image that guest memory waits for is where it writes.
    /// `Ok(false)` leaves it to the CPU, which finds guest memory as it was.
    pub fn try_dma_blit(
        &mut self,
        blit: &DmaBlit,
        turing_gob_swap: bool,
        bus: &mut dyn GpuMemoryBus,
    ) -> Result<bool, GpuExecError> {
        if !self.image.image_alias_on_gpu || turing_gob_swap != self.image.config.turing_gob_swap {
            return Ok(false);
        }
        let started = self.image.perf.start_timer();
        let ((src, src_corner), (dst, dst_corner)) = (blit.src, blit.dst);
        let (Some(src_offsets), Some(dst_offsets)) = (
            offsets(src_corner, blit.texels),
            offsets(dst_corner, blit.texels),
        ) else {
            return Ok(false);
        };
        let (format, bytes) = map_fermi2d_format_to_vk(dst.format)?;
        let ranges = &mut self.image.phys_range_cache;
        // Memory that is not mapped is for the CPU to report.
        let Ok((dst_key, dst_footprint)) =
            build_fermi2d_resident_key(&dst, format, bytes, ranges, bus)
        else {
            return Ok(false);
        };
        let Ok((src_key, src_footprint)) =
            build_fermi2d_resident_key(&src, format, bytes, ranges, bus)
        else {
            return Ok(false);
        };
        let target = ActiveSessionKey::single(
            dst_key.width.max(1),
            dst_key.height.max(1),
            MaxwellRtFormat::A8B8G8R8Unorm,
            None,
            Maxwell3dSampleCount::S1,
        );
        let snapshots = self.image.query_resident_surfaces(&target)?;
        let surfaces = self.image.mirror.surfaces(&snapshots);
        if surfaces.drawn_on(&dst_key.rows()).next().is_none() {
            return Ok(false);
        }
        self.image.step_rdc_capture();
        self.image.try_resident_blit_2d_surfaces(
            &SurfaceBlit {
                src,
                dst,
                filter: Fermi2dFilter::Point,
                exact: None,
            },
            src_offsets,
            dst_offsets,
            format,
            bytes,
            src_key,
            src_footprint,
            format,
            bytes,
            dst_key,
            dst_footprint,
            target,
            snapshots,
            blit.work_seqs,
            started,
            bus,
        )
    }
}
