//! Tegra X1 VIC (`/dev/nvhost-vic`, class `0x5D` / `0xB0B6`) compositor, color-matrix converter,
//! and Pitch / `Generic_16Bx2` block-linear surface writer (`#![forbid(unsafe_code)]`).

use viberden_gpu_core::maxwell::exec::{
    BlockLinearSubrect, BlockLinearSurfaceDesc, swizzle_subrect,
};

use crate::backend::Picture;

use super::nvdec::{read_u32_le, read_u64_le};
use super::vic_pixels::{
    Matrix3x4, OutputPlanes, PictureRow, Slot, SlotColors, SlotScan, encode_row,
};
use super::{Host1xFrameQueue, Host1xMemory, Host1xVideoError, MAX_VIC_SURFACE_DIM};

/// Total 32-bit register slots in the Tegra X1 VIC register file (`0x446` words = `0x1118` bytes).
pub const VIC_NUM_REGS: usize = 0x446;

/// VIC indirect register word offsets (`byte_offset / 4`, matching `Vibeden/host1x/vic.h`).
pub mod reg {
    pub const EXECUTE: u32 = 0x0C0;
    pub const SURFACES_BASE: u32 = 0x100; // 0x400 / 4; 8 slots * 8 indices * 3 planes = 192 words
    pub const CONTROL_PARAMS: u32 = 0x1C1;
    pub const CONFIG_STRUCT_OFFSET: u32 = 0x1C2;
    pub const OUTPUT_SURFACE_LUMA: u32 = 0x1C8;
    pub const OUTPUT_SURFACE_CHROMA_U: u32 = 0x1C9;
    pub const OUTPUT_SURFACE_CHROMA_V: u32 = 0x1CA;
}

const CONFIG_STRUCT_BYTES: usize = 0x610;
const SLOT_STRUCT_OFFSET: usize = 0x90;
const SLOT_STRUCT_BYTES: usize = 0xB0;
const NUM_SLOTS: usize = 8;

/// Tegra VIC `VideoPixelFormat` wire IDs (`Vibeden/host1x/vic.h:31-107`).
mod pixel_format {
    pub(super) const A8B8G8R8: u32 = 31;
    pub(super) const A8R8G8B8: u32 = 32;
    pub(super) const B8G8R8A8: u32 = 33;
    pub(super) const R8G8B8A8: u32 = 34;
    pub(super) const X8B8G8R8: u32 = 35;
    pub(super) const X8R8G8B8: u32 = 36;
    pub(super) const Y8_U8V8_N420: u32 = 67;
    pub(super) const Y8_V8U8_N420: u32 = 68;
    pub(super) const Y8_U8_V8_N420: u32 = 72;
}

mod blk_kind {
    pub(super) const PITCH: u32 = 0;
    pub(super) const GENERIC_16BX2: u32 = 1;
}

mod frame_format {
    pub(super) const TOP_FIELD: u32 = 3;
    pub(super) const BOTTOM_FIELD: u32 = 4;
}

#[derive(Debug, Clone, Copy)]
#[expect(
    clippy::struct_field_names,
    reason = "names follow the hardware target rectangle"
)]
struct OutputConfig {
    target_left: u32,
    target_right: u32,
    target_top: u32,
    target_bottom: u32,
}

#[derive(Debug, Clone, Copy)]
struct OutputSurfaceConfig {
    pixel_format: u32,
    block_kind: u32,
    block_height: u32,
    surface_width: u32,
    surface_height: u32,
    luma_width: u32,
    luma_height: u32,
    chroma_width: u32,
    chroma_height: u32,
}

#[derive(Debug, Clone, Copy)]
struct SlotInfo {
    enabled: bool,
    frame_format: u32,
    colors: SlotColors,
    source_left: u32,
    source_right: u32,
    source_top: u32,
    source_bottom: u32,
    dest_left: u32,
    dest_right: u32,
    dest_top: u32,
    dest_bottom: u32,
    surface_width: u32,
    surface_height: u32,
}

/// Per-FD VIC channel state: full register file, bound NVDEC channel hint, and scratch surfaces.
pub struct VicChannel {
    regs: [u32; VIC_NUM_REGS],
    bound_nvdec_fd: Option<i32>,
    has_decoded_frame: bool,
    picture_row: PictureRow,
    output: OutputPlanes,
    luma_scratch: Vec<u8>,
    chroma_scratch: Vec<u8>,
    chroma_v_scratch: Vec<u8>,
    swizzle_scratch: Vec<u8>,
}

impl Default for VicChannel {
    fn default() -> Self {
        Self::new()
    }
}

impl std::fmt::Debug for VicChannel {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("VicChannel")
            .field("bound_nvdec_fd", &self.bound_nvdec_fd)
            .field("has_decoded_frame", &self.has_decoded_frame)
            .finish_non_exhaustive()
    }
}

impl VicChannel {
    /// Creates a fresh VIC channel.
    #[must_use]
    pub fn new() -> Self {
        Self {
            regs: [0u32; VIC_NUM_REGS],
            bound_nvdec_fd: None,
            has_decoded_frame: false,
            picture_row: PictureRow::default(),
            output: OutputPlanes::default(),
            luma_scratch: Vec::new(),
            chroma_scratch: Vec::new(),
            chroma_v_scratch: Vec::new(),
            swizzle_scratch: Vec::new(),
        }
    }

    /// Processes a single VIC indirect register write. Returns `Ok(true)` if `EXECUTE` ran.
    pub fn process_method(
        &mut self,
        method: u32,
        arg: u32,
        mem: &mut dyn Host1xMemory,
        frame_queue: &mut Host1xFrameQueue,
    ) -> Result<bool, Host1xVideoError> {
        let Some(slot) = usize::try_from(method)
            .ok()
            .and_then(|idx| self.regs.get_mut(idx))
        else {
            return Err(Host1xVideoError::DecodeFailed(format!(
                "VIC register offset {method:#x} out of range"
            )));
        };
        *slot = arg;
        if method == reg::EXECUTE {
            self.execute(mem, frame_queue)?;
            return Ok(true);
        }
        Ok(false)
    }

    fn reg_addr(&self, offset: u32) -> u64 {
        usize::try_from(offset)
            .ok()
            .and_then(|idx| self.regs.get(idx))
            .map_or(0, |&raw| u64::from(raw) << 8)
    }

    fn slot_current_luma_addr(&self, slot_idx: usize) -> u64 {
        // surfaces[8][8] where each PlaneOffsets is 3 u32 words -> 24 words per slot.
        let word_idx = usize::try_from(reg::SURFACES_BASE)
            .unwrap_or(0)
            .saturating_add(slot_idx.saturating_mul(24));
        self.regs
            .get(word_idx)
            .map_or(0, |&raw| u64::from(raw) << 8)
    }

    fn execute(
        &mut self,
        mem: &mut dyn Host1xMemory,
        frame_queue: &mut Host1xFrameQueue,
    ) -> Result<(), Host1xVideoError> {
        let config_addr = self.reg_addr(reg::CONFIG_STRUCT_OFFSET);
        let mut cfg_raw = [0u8; CONFIG_STRUCT_BYTES];
        mem.read_bytes(config_addr, &mut cfg_raw)?;

        let out_cfg = parse_output_config(&cfg_raw);
        let out_surf = parse_output_surface_config(&cfg_raw);
        validate_dim(out_surf.surface_width, out_surf.surface_height)?;
        validate_dim(out_surf.luma_width, out_surf.luma_height)?;

        let out_pixels = usize::try_from(out_surf.surface_width)
            .ok()
            .and_then(|w| {
                usize::try_from(out_surf.surface_height)
                    .ok()?
                    .checked_mul(w)
            })
            .ok_or(Host1xVideoError::InvalidDimensions {
                width: out_surf.surface_width,
                height: out_surf.surface_height,
            })?;
        self.output.resize(out_pixels);

        let mut decoded_any = false;
        for slot_idx in 0..NUM_SLOTS {
            let slot_off =
                SLOT_STRUCT_OFFSET.saturating_add(slot_idx.saturating_mul(SLOT_STRUCT_BYTES));
            let slot = parse_slot_info(&cfg_raw, slot_off);
            if !slot.enabled {
                continue;
            }
            let luma_iova = self.slot_current_luma_addr(slot_idx);
            if let Some(frame) = frame_queue.lookup_for_vic(&mut self.bound_nvdec_fd, luma_iova) {
                self.blend_slot(&out_cfg, &out_surf, &slot, &frame)?;
                decoded_any = true;
            }
        }

        if decoded_any {
            self.has_decoded_frame = true;
        } else if !self.has_decoded_frame {
            return Ok(());
        }

        match out_surf.pixel_format {
            pixel_format::A8B8G8R8
            | pixel_format::X8B8G8R8
            | pixel_format::A8R8G8B8
            | pixel_format::X8R8G8B8
            | pixel_format::R8G8B8A8
            | pixel_format::B8G8R8A8 => self.write_rgba(&out_surf, mem),
            pixel_format::Y8_V8U8_N420 | pixel_format::Y8_U8V8_N420 => self.write_nv12(
                &out_surf,
                out_surf.pixel_format == pixel_format::Y8_U8V8_N420,
                mem,
            ),
            pixel_format::Y8_U8_V8_N420 => self.write_i420(&out_surf, mem),
            other => Err(Host1xVideoError::UnsupportedPixelFormat(other)),
        }
    }

    fn blend_slot(
        &mut self,
        out_cfg: &OutputConfig,
        out_surf: &OutputSurfaceConfig,
        slot: &SlotInfo,
        picture: &Picture,
    ) -> Result<(), Host1xVideoError> {
        let (scan, rows) = match slot.frame_format {
            frame_format::TOP_FIELD => (SlotScan::TopField, slot.surface_height.saturating_mul(2)),
            frame_format::BOTTOM_FIELD => {
                (SlotScan::BottomField, slot.surface_height.saturating_mul(2))
            }
            _ => (SlotScan::Progressive, slot.surface_height),
        };
        validate_dim(slot.surface_width, rows)?;
        let add_one = |v: u32| v.saturating_add(u32::from(v > 0));
        let mut src_l = add_one(slot.source_left);
        let mut src_r = add_one(slot.source_right);
        let mut src_t = add_one(slot.source_top);
        let mut src_b = add_one(slot.source_bottom);

        let dst_l = add_one(slot.dest_left);
        let dst_r = add_one(slot.dest_right);
        let dst_t = add_one(slot.dest_top);
        let dst_b = add_one(slot.dest_bottom);

        let rect_l = add_one(out_cfg.target_left).max(dst_l);
        let rect_r = add_one(out_cfg.target_right).min(dst_r);
        let rect_t = add_one(out_cfg.target_top).max(dst_t);
        let rect_b = add_one(out_cfg.target_bottom).min(dst_b);

        src_l = src_l.max(rect_l);
        src_r = src_r
            .min(rect_r)
            .min(out_surf.surface_width)
            .min(slot.surface_width);
        src_t = src_t.max(rect_t);
        src_b = src_b.min(rect_b).min(out_surf.surface_height);

        if src_r <= src_l || src_b <= src_t {
            return Ok(());
        }

        let out_w = usize::try_from(out_surf.surface_width).unwrap_or(0);
        let src_l_us = usize::try_from(src_l).unwrap_or(0);
        let src_right = usize::try_from(src_r).unwrap_or(0);
        let src_top = usize::try_from(src_t).unwrap_or(0);
        let src_bottom = usize::try_from(src_b).unwrap_or(0);
        let rect_l_us = usize::try_from(rect_l).unwrap_or(0);
        let width_us = src_right.saturating_sub(src_l_us);

        let width = if slot.colors.matrix.enable {
            width_us
        } else {
            width_us.min(usize::try_from(rect_r.saturating_sub(rect_l)).unwrap_or(0))
        };
        let shown = Slot {
            picture,
            scan,
            width: usize::try_from(slot.surface_width).unwrap_or(0),
            rows: usize::try_from(rows).unwrap_or(0),
            colors: slot.colors,
        };
        for y in src_top..src_bottom {
            let to = y.saturating_mul(out_w).saturating_add(rect_l_us);
            shown.write_row(
                (src_l_us, y),
                to..to.saturating_add(width),
                &mut self.picture_row,
                &mut self.output,
            );
        }
        Ok(())
    }

    fn write_rgba(
        &mut self,
        cfg: &OutputSurfaceConfig,
        mem: &mut dyn Host1xMemory,
    ) -> Result<(), Host1xVideoError> {
        let bpp = 4u32;
        let surf_w = usize::try_from(cfg.surface_width.min(cfg.luma_width)).unwrap_or(0);
        let surf_h = usize::try_from(cfg.surface_height.min(cfg.luma_height)).unwrap_or(0);
        let surf_stride = usize::try_from(cfg.surface_width).unwrap_or(0);
        let out_w = cfg.luma_width;
        let out_h = cfg.luma_height;
        let out_stride = align_up_u32(out_w.saturating_mul(bpp), 16);
        let out_stride_us = usize::try_from(out_stride).unwrap_or(0);
        let out_size = usize::try_from(out_h)
            .ok()
            .and_then(|h| h.checked_mul(out_stride_us))
            .ok_or(Host1xVideoError::InvalidDimensions {
                width: out_w,
                height: out_h,
            })?;

        self.luma_scratch.resize(out_size, 0);
        let fmt = cfg.pixel_format;
        for y in 0..surf_h {
            let start = y.saturating_mul(out_stride_us);
            let bytes = start..start.saturating_add(surf_w.saturating_mul(4));
            let (Some(row), Some(out)) = (
                self.output.row(y, surf_stride, surf_w),
                self.luma_scratch.get_mut(bytes),
            ) else {
                continue;
            };
            match fmt {
                pixel_format::A8R8G8B8 => encode_row(row, out, |[r, g, b, a]| [b, g, r, a]),
                pixel_format::X8R8G8B8 => encode_row(row, out, |[r, g, b, _]| [b, g, r, 0xFF]),
                pixel_format::R8G8B8A8 => encode_row(row, out, |[r, g, b, a]| [a, b, g, r]),
                pixel_format::B8G8R8A8 => encode_row(row, out, |[r, g, b, a]| [a, r, g, b]),
                pixel_format::X8B8G8R8 => encode_row(row, out, |[r, g, b, _]| [r, g, b, 0xFF]),
                // A8B8G8R8, which is plain RGBA8 in memory.
                _ => encode_row(row, out, |rgba| rgba),
            }
        }

        let dst_iova = self.reg_addr(reg::OUTPUT_SURFACE_LUMA);
        write_plane(
            mem,
            dst_iova,
            &self.luma_scratch,
            &mut self.swizzle_scratch,
            out_w.saturating_mul(bpp),
            out_h,
            out_stride,
            cfg.block_kind,
            cfg.block_height,
        )
    }

    fn write_nv12(
        &mut self,
        cfg: &OutputSurfaceConfig,
        swap_uv: bool,
        mem: &mut dyn Host1xMemory,
    ) -> Result<(), Host1xVideoError> {
        validate_dim(cfg.chroma_width, cfg.chroma_height)?;
        let surf_w = usize::try_from(cfg.surface_width.min(cfg.luma_width)).unwrap_or(0);
        let surf_h = usize::try_from(cfg.surface_height.min(cfg.luma_height)).unwrap_or(0);
        let surf_stride = usize::try_from(cfg.surface_width).unwrap_or(0);

        let luma_stride = align_up_u32(cfg.luma_width, 16);
        let luma_stride_us = usize::try_from(luma_stride).unwrap_or(0);
        let luma_size = usize::try_from(cfg.luma_height)
            .ok()
            .and_then(|h| h.checked_mul(luma_stride_us))
            .ok_or(Host1xVideoError::InvalidDimensions {
                width: cfg.luma_width,
                height: cfg.luma_height,
            })?;

        let chroma_width_bytes = cfg.chroma_width.saturating_mul(2);
        let chroma_stride = align_up_u32(chroma_width_bytes, 16);
        let chroma_stride_us = usize::try_from(chroma_stride).unwrap_or(0);
        let chroma_size = usize::try_from(cfg.chroma_height)
            .ok()
            .and_then(|h| h.checked_mul(chroma_stride_us))
            .ok_or(Host1xVideoError::InvalidDimensions {
                width: cfg.chroma_width,
                height: cfg.chroma_height,
            })?;

        self.luma_scratch.resize(luma_size, 0);
        self.chroma_scratch.resize(chroma_size, 0);

        // Only whole pairs of pixels are written.
        let surf_w = surf_w & !1;
        for y in 0..surf_h {
            let Some([luma, cb, cr, _]) = self.output.row(y, surf_stride, surf_w) else {
                continue;
            };
            write_row(&mut self.luma_scratch, y, luma_stride_us, luma);
            if (y & 1) == 0 {
                let out = row_mut(&mut self.chroma_scratch, y >> 1, chroma_stride_us);
                let (cb, cr) = (cb.as_chunks::<2>().0, cr.as_chunks::<2>().0);
                for ((out, &[cb, _]), &[cr, _]) in
                    out.as_chunks_mut::<2>().0.iter_mut().zip(cb).zip(cr)
                {
                    *out = if swap_uv { [cr, cb] } else { [cb, cr] };
                }
            }
        }

        // Write luma first, then chroma, matching hardware/driver overlap quirk (`Vibeden/vic.cpp:909`).
        let luma_iova = self.reg_addr(reg::OUTPUT_SURFACE_LUMA);
        let chroma_iova = self.reg_addr(reg::OUTPUT_SURFACE_CHROMA_U);
        write_plane(
            mem,
            luma_iova,
            &self.luma_scratch,
            &mut self.swizzle_scratch,
            cfg.luma_width,
            cfg.luma_height,
            luma_stride,
            cfg.block_kind,
            cfg.block_height,
        )?;
        write_plane(
            mem,
            chroma_iova,
            &self.chroma_scratch,
            &mut self.swizzle_scratch,
            chroma_width_bytes,
            cfg.chroma_height,
            chroma_stride,
            cfg.block_kind,
            cfg.block_height,
        )
    }

    fn write_i420(
        &mut self,
        cfg: &OutputSurfaceConfig,
        mem: &mut dyn Host1xMemory,
    ) -> Result<(), Host1xVideoError> {
        validate_dim(cfg.chroma_width, cfg.chroma_height)?;
        let surf_w = usize::try_from(cfg.surface_width.min(cfg.luma_width)).unwrap_or(0);
        let surf_h = usize::try_from(cfg.surface_height.min(cfg.luma_height)).unwrap_or(0);
        let surf_stride = usize::try_from(cfg.surface_width).unwrap_or(0);

        let luma_stride = align_up_u32(cfg.luma_width, 16);
        let luma_stride_us = usize::try_from(luma_stride).unwrap_or(0);
        let luma_size = usize::try_from(cfg.luma_height)
            .ok()
            .and_then(|h| h.checked_mul(luma_stride_us))
            .ok_or(Host1xVideoError::InvalidDimensions {
                width: cfg.luma_width,
                height: cfg.luma_height,
            })?;

        let chroma_stride = align_up_u32(cfg.chroma_width, 16);
        let chroma_stride_us = usize::try_from(chroma_stride).unwrap_or(0);
        let chroma_size = usize::try_from(cfg.chroma_height)
            .ok()
            .and_then(|h| h.checked_mul(chroma_stride_us))
            .ok_or(Host1xVideoError::InvalidDimensions {
                width: cfg.chroma_width,
                height: cfg.chroma_height,
            })?;

        self.luma_scratch.resize(luma_size, 0);
        self.chroma_scratch.resize(chroma_size, 0);
        self.chroma_v_scratch.resize(chroma_size, 0);

        for y in 0..surf_h {
            let Some([luma, cb, cr, _]) = self.output.row(y, surf_stride, surf_w) else {
                continue;
            };
            write_row(&mut self.luma_scratch, y, luma_stride_us, luma);
            if (y & 1) == 0 {
                for (plane, samples) in [
                    (&mut self.chroma_scratch, cb),
                    (&mut self.chroma_v_scratch, cr),
                ] {
                    let out = row_mut(plane, y >> 1, chroma_stride_us);
                    for (out, &sample) in out.iter_mut().zip(samples.iter().step_by(2)) {
                        *out = sample;
                    }
                }
            }
        }

        let luma_iova = self.reg_addr(reg::OUTPUT_SURFACE_LUMA);
        let chroma_u_iova = self.reg_addr(reg::OUTPUT_SURFACE_CHROMA_U);
        let second_chroma_iova = self.reg_addr(reg::OUTPUT_SURFACE_CHROMA_V);
        write_plane(
            mem,
            luma_iova,
            &self.luma_scratch,
            &mut self.swizzle_scratch,
            cfg.luma_width,
            cfg.luma_height,
            luma_stride,
            cfg.block_kind,
            cfg.block_height,
        )?;
        write_plane(
            mem,
            chroma_u_iova,
            &self.chroma_scratch,
            &mut self.swizzle_scratch,
            cfg.chroma_width,
            cfg.chroma_height,
            chroma_stride,
            cfg.block_kind,
            cfg.block_height,
        )?;
        write_plane(
            mem,
            second_chroma_iova,
            &self.chroma_v_scratch,
            &mut self.swizzle_scratch,
            cfg.chroma_width,
            cfg.chroma_height,
            chroma_stride,
            cfg.block_kind,
            cfg.block_height,
        )
    }
}

/// The bytes of row `y` of a plane, none if it has no such row. The planes of an output may be
/// narrower than its surface, which then ends with them.
fn row_mut(plane: &mut [u8], y: usize, stride: usize) -> &mut [u8] {
    let start = y.saturating_mul(stride);
    plane
        .get_mut(start..start.saturating_add(stride))
        .unwrap_or(&mut [])
}

fn write_row(plane: &mut [u8], y: usize, stride: usize, samples: &[u8]) {
    for (out, &sample) in row_mut(plane, y, stride).iter_mut().zip(samples) {
        *out = sample;
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "writes one linear or Tegra X1 block-linear plane into Host1x memory"
)]
fn write_plane(
    mem: &mut dyn Host1xMemory,
    dst_iova: u64,
    linear: &[u8],
    swizzle_scratch: &mut Vec<u8>,
    width_bytes: u32,
    height: u32,
    pitch_linear: u32,
    block_kind: u32,
    block_height: u32,
) -> Result<(), Host1xVideoError> {
    if dst_iova == 0 || linear.is_empty() {
        return Ok(());
    }
    match block_kind {
        blk_kind::PITCH => mem.write_bytes(dst_iova, linear),
        blk_kind::GENERIC_16BX2 => {
            let bh_log2 = u8::try_from(block_height.min(5)).unwrap_or(0);
            let swizzled_len = block_linear_2d_size(width_bytes, height, bh_log2)?;
            swizzle_scratch.resize(swizzled_len, 0);
            let rect = BlockLinearSubrect {
                surface: BlockLinearSurfaceDesc {
                    width_bytes,
                    height,
                    depth: 1,
                    block_height_log2: bh_log2,
                    block_depth_log2: 0,
                },
                origin_x_bytes: 0,
                origin_y: 0,
                origin_z: 0,
                extent_x_bytes: width_bytes,
                num_lines: height,
                pitch_linear,
                reverse_linear_rows: false,
            };
            swizzle_subrect(swizzle_scratch, linear, rect)
                .map_err(|_| Host1xVideoError::SwizzleFailed)?;
            mem.write_bytes(dst_iova, swizzle_scratch)
        }
        other => Err(Host1xVideoError::UnsupportedBlockKind(other)),
    }
}

fn block_linear_2d_size(
    width_bytes: u32,
    height: u32,
    block_height_log2: u8,
) -> Result<usize, Host1xVideoError> {
    let gobs_x = u64::from(width_bytes).div_ceil(64);
    let block_lines = 8u64 << u32::from(block_height_log2);
    let blocks_y = u64::from(height).div_ceil(block_lines);
    let gob_block_bytes = 512u64 << u32::from(block_height_log2);
    let total = gobs_x
        .checked_mul(blocks_y)
        .and_then(|v| v.checked_mul(gob_block_bytes))
        .ok_or(Host1xVideoError::SwizzleFailed)?;
    usize::try_from(total).map_err(|_| Host1xVideoError::SwizzleFailed)
}

#[inline]
const fn align_up_u32(val: u32, align: u32) -> u32 {
    val.div_ceil(align).saturating_mul(align)
}

fn validate_dim(width: u32, height: u32) -> Result<(), Host1xVideoError> {
    if width == 0 || height == 0 || width > MAX_VIC_SURFACE_DIM || height > MAX_VIC_SURFACE_DIM {
        return Err(Host1xVideoError::InvalidDimensions { width, height });
    }
    Ok(())
}

#[inline]
const fn sign_extend_20(raw: u64) -> i32 {
    let masked = raw & 0xF_FFFF;
    (((masked << 44).cast_signed()) >> 44) as i32
}

fn parse_output_config(raw: &[u8]) -> OutputConfig {
    let w2 = read_u32_le(raw, 0x18);
    let w3 = read_u32_le(raw, 0x1C);
    OutputConfig {
        target_left: w2 & 0x3FFF,
        target_right: (w2 >> 16) & 0x3FFF,
        target_top: w3 & 0x3FFF,
        target_bottom: (w3 >> 16) & 0x3FFF,
    }
}

fn parse_output_surface_config(raw: &[u8]) -> OutputSurfaceConfig {
    let w0 = read_u32_le(raw, 0x20);
    let w1 = read_u32_le(raw, 0x24);
    let w2 = read_u32_le(raw, 0x28);
    let w3 = read_u32_le(raw, 0x2C);
    OutputSurfaceConfig {
        pixel_format: w0 & 0x7F,
        block_kind: (w0 >> 11) & 0xF,
        block_height: (w0 >> 15) & 0xF,
        surface_width: (w1 & 0x3FFF).saturating_add(1),
        surface_height: ((w1 >> 14) & 0x3FFF).saturating_add(1),
        luma_width: (w2 & 0x3FFF).saturating_add(1),
        luma_height: ((w2 >> 14) & 0x3FFF).saturating_add(1),
        chroma_width: (w3 & 0x3FFF).saturating_add(1),
        chroma_height: ((w3 >> 14) & 0x3FFF).saturating_add(1),
    }
}

fn parse_matrix(raw: &[u8], off: usize) -> Matrix3x4 {
    let q0 = read_u64_le(raw, off);
    let q1 = read_u64_le(raw, off.saturating_add(8));
    let q2 = read_u64_le(raw, off.saturating_add(16));
    let q3 = read_u64_le(raw, off.saturating_add(24));
    Matrix3x4 {
        c: [
            [
                sign_extend_20(q0),
                sign_extend_20(q1),
                sign_extend_20(q2),
                sign_extend_20(q3),
            ],
            [
                sign_extend_20(q0 >> 20),
                sign_extend_20(q1 >> 20),
                sign_extend_20(q2 >> 20),
                sign_extend_20(q3 >> 20),
            ],
            [
                sign_extend_20(q0 >> 40),
                sign_extend_20(q1 >> 40),
                sign_extend_20(q2 >> 40),
                sign_extend_20(q3 >> 40),
            ],
        ],
        r_shift: ((q0 >> 60) & 0xF) as u32,
        enable: ((q1 >> 63) & 1) != 0,
    }
}

fn parse_slot_info(raw: &[u8], off: usize) -> SlotInfo {
    let q0 = read_u64_le(raw, off);
    let q2 = read_u64_le(raw, off.saturating_add(0x10));
    let q4 = read_u64_le(raw, off.saturating_add(0x20));
    let q5 = read_u64_le(raw, off.saturating_add(0x28));
    let q6 = read_u64_le(raw, off.saturating_add(0x30));

    // SlotSurfaceConfig starts at slot + 0x40.
    let sc_w1 = read_u32_le(raw, off.saturating_add(0x44));
    // MatrixStruct color_matrix starts at slot + 0x60.

    SlotInfo {
        enabled: (q0 & 1) != 0,
        frame_format: ((q0 >> 16) & 0xF) as u32,
        colors: SlotColors {
            matrix: parse_matrix(raw, off.saturating_add(0x60)),
            soft_clamp_low: (q2 & 0x3FF) as u16,
            soft_clamp_high: ((q2 >> 10) & 0x3FF) as u16,
            planar_alpha: ((q2 >> 32) & 0x3FF) as u16,
        },
        source_left: (q4 & 0x3FFF_FFFF) as u32,
        source_right: ((q4 >> 32) & 0x3FFF_FFFF) as u32,
        source_top: (q5 & 0x3FFF_FFFF) as u32,
        source_bottom: ((q5 >> 32) & 0x3FFF_FFFF) as u32,
        dest_left: (q6 & 0x3FFF) as u32,
        dest_right: ((q6 >> 16) & 0x3FFF) as u32,
        dest_top: ((q6 >> 32) & 0x3FFF) as u32,
        dest_bottom: ((q6 >> 48) & 0x3FFF) as u32,
        surface_width: (sc_w1 & 0x3FFF).saturating_add(1),
        surface_height: ((sc_w1 >> 14) & 0x3FFF).saturating_add(1),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The addresses of the planes are zero in these tests, so nothing gets here.
    struct NoMemory;

    impl Host1xMemory for NoMemory {
        fn read_bytes(&self, _: u64, _: &mut [u8]) -> Result<(), Host1xVideoError> {
            Err(Host1xVideoError::MemoryAccess)
        }

        fn write_bytes(&mut self, _: u64, _: &[u8]) -> Result<(), Host1xVideoError> {
            Err(Host1xVideoError::MemoryAccess)
        }
    }

    #[test]
    fn a_row_ends_where_a_narrower_plane_does() {
        let narrow = OutputSurfaceConfig {
            pixel_format: pixel_format::Y8_V8U8_N420,
            block_kind: blk_kind::PITCH,
            block_height: 0,
            surface_width: 48,
            surface_height: 4,
            luma_width: 48,
            luma_height: 4,
            chroma_width: 8,
            chroma_height: 3,
        };
        let mut vic = VicChannel::new();
        vic.output.resize(48 * 4);
        let rows: Vec<u8> = (0..4u8).flat_map(|y| [10 + y; 48]).collect();
        vic.output.set_channels([&rows[..], &rows, &rows, &rows]);
        let expected = [[10; 16], [12; 16], [0; 16]].concat();
        vic.write_nv12(&narrow, false, &mut NoMemory).unwrap();
        assert_eq!(vic.chroma_scratch, expected);
        assert_eq!(vic.luma_scratch, rows);

        vic.chroma_scratch.clear();
        vic.write_i420(&narrow, &mut NoMemory).unwrap();
        assert_eq!(vic.chroma_scratch, expected);
        assert_eq!(vic.chroma_v_scratch, expected);
    }
}
