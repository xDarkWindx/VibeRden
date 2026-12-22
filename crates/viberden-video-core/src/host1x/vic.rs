//! Tegra X1 VIC (`/dev/nvhost-vic`, class `0x5D` / `0xB0B6`) compositor, color-matrix converter,
//! and Pitch / `Generic_16Bx2` block-linear surface writer (`#![forbid(unsafe_code)]`).

use viberden_gpu_core::maxwell::exec::{
    BlockLinearSubrect, BlockLinearSurfaceDesc, swizzle_subrect,
};

use crate::backend::{Picture, PicturePlanes};

use super::nvdec::{read_u32_le, read_u64_le};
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

#[inline]
fn to_u8_10bit(channel: u16) -> u8 {
    u8::try_from((channel >> 2).min(255)).unwrap_or(255)
}

#[derive(Debug, Clone, Copy, Default)]
struct Pixel10 {
    r: u16,
    g: u16,
    b: u16,
    a: u16,
}

#[derive(Debug, Clone, Copy)]
struct Matrix3x4 {
    c: [[i32; 4]; 3],
    r_shift: u32,
    enable: bool,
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
    soft_clamp_low: u16,
    soft_clamp_high: u16,
    planar_alpha: u16,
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
    color_matrix: Matrix3x4,
}

/// Per-FD VIC channel state: full register file, bound NVDEC channel hint, and scratch surfaces.
pub struct VicChannel {
    regs: [u32; VIC_NUM_REGS],
    bound_nvdec_fd: Option<i32>,
    has_decoded_frame: bool,
    slot_surface: Vec<Pixel10>,
    output_surface: Vec<Pixel10>,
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
            slot_surface: Vec::new(),
            output_surface: Vec::new(),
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
        self.output_surface.resize(out_pixels, Pixel10::default());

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
                self.read_slot_from_picture(&slot, &frame)?;
                self.blend_slot(&out_cfg, &out_surf, &slot);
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

    fn read_slot_from_picture(
        &mut self,
        slot: &SlotInfo,
        frame: &Picture,
    ) -> Result<(), Host1xVideoError> {
        let interlaced = matches!(
            slot.frame_format,
            frame_format::TOP_FIELD | frame_format::BOTTOM_FIELD
        );
        let out_w = slot.surface_width;
        let out_h = if interlaced {
            slot.surface_height.saturating_mul(2)
        } else {
            slot.surface_height
        };
        validate_dim(out_w, out_h)?;

        let out_w_us = usize::try_from(out_w).unwrap_or(0);
        let out_rows = usize::try_from(out_h).unwrap_or(0);
        let total = out_w_us
            .checked_mul(out_rows)
            .ok_or(Host1xVideoError::InvalidDimensions {
                width: out_w,
                height: out_h,
            })?;
        self.slot_surface.resize(total, Pixel10::default());

        let in_w = usize::try_from(frame.width.min(out_w)).unwrap_or(0);
        let in_h = usize::try_from(frame.height.min(out_h)).unwrap_or(0);
        let frame_w = usize::try_from(frame.width).unwrap_or(0);
        let chroma_stride = usize::try_from(frame.chroma_width()).unwrap_or(0);
        let alpha = slot.planar_alpha;

        match slot.frame_format {
            frame_format::TOP_FIELD | frame_format::BOTTOM_FIELD => {
                let top_field = slot.frame_format == frame_format::TOP_FIELD;
                let start_y = usize::from(!top_field);
                let max_y = usize::try_from(frame.chroma_height())
                    .unwrap_or(0)
                    .saturating_mul(2)
                    .min(out_rows);
                let mut y = start_y;
                while y < max_y {
                    let dst_row = y.saturating_mul(out_w_us);
                    fill_slot_row(
                        &mut self.slot_surface,
                        dst_row,
                        in_w,
                        y,
                        frame_w,
                        chroma_stride,
                        alpha,
                        &frame.planes,
                    );
                    let other_y = if top_field {
                        y.saturating_add(1)
                    } else {
                        y.saturating_sub(1)
                    };
                    if other_y < out_rows {
                        let other_row = other_y.saturating_mul(out_w_us);
                        for x in 0..in_w {
                            if let Some(px) =
                                self.slot_surface.get(dst_row.saturating_add(x)).copied()
                                && let Some(dst) =
                                    self.slot_surface.get_mut(other_row.saturating_add(x))
                            {
                                *dst = px;
                            }
                        }
                    }
                    y = y.saturating_add(2);
                }
            }
            _ => {
                for y in 0..in_h {
                    let dst_row = y.saturating_mul(out_w_us);
                    fill_slot_row(
                        &mut self.slot_surface,
                        dst_row,
                        in_w,
                        y,
                        frame_w,
                        chroma_stride,
                        alpha,
                        &frame.planes,
                    );
                }
            }
        }
        Ok(())
    }

    fn blend_slot(
        &mut self,
        out_cfg: &OutputConfig,
        out_surf: &OutputSurfaceConfig,
        slot: &SlotInfo,
    ) {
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
            return;
        }

        let in_w = usize::try_from(slot.surface_width).unwrap_or(0);
        let out_w = usize::try_from(out_surf.surface_width).unwrap_or(0);
        let src_l_us = usize::try_from(src_l).unwrap_or(0);
        let src_right = usize::try_from(src_r).unwrap_or(0);
        let src_top = usize::try_from(src_t).unwrap_or(0);
        let src_bottom = usize::try_from(src_b).unwrap_or(0);
        let rect_l_us = usize::try_from(rect_l).unwrap_or(0);
        let width_us = src_right.saturating_sub(src_l_us);

        if slot.color_matrix.enable {
            let matrix = slot.color_matrix;
            let clamp_lo = i32::from(slot.soft_clamp_low);
            let clamp_hi = i32::from(slot.soft_clamp_high);
            let r_shift = matrix.r_shift.min(31);
            for y in src_top..src_bottom {
                let src_base = y.saturating_mul(in_w).saturating_add(src_l_us);
                let dst_base = y.saturating_mul(out_w).saturating_add(rect_l_us);
                let Some(src_slice) = self
                    .slot_surface
                    .get(src_base..src_base.saturating_add(width_us))
                else {
                    continue;
                };
                let Some(dst_slice) = self
                    .output_surface
                    .get_mut(dst_base..dst_base.saturating_add(width_us))
                else {
                    continue;
                };
                for (dst_px, src_px) in dst_slice.iter_mut().zip(src_slice.iter()) {
                    let r_in = i32::from(src_px.r);
                    let g_in = i32::from(src_px.g);
                    let b_in = i32::from(src_px.b);
                    let mut r = r_in
                        .wrapping_mul(matrix.c[0][0])
                        .wrapping_add(g_in.wrapping_mul(matrix.c[0][1]))
                        .wrapping_add(b_in.wrapping_mul(matrix.c[0][2]));
                    let mut g = r_in
                        .wrapping_mul(matrix.c[1][0])
                        .wrapping_add(g_in.wrapping_mul(matrix.c[1][1]))
                        .wrapping_add(b_in.wrapping_mul(matrix.c[1][2]));
                    let mut b = r_in
                        .wrapping_mul(matrix.c[2][0])
                        .wrapping_add(g_in.wrapping_mul(matrix.c[2][1]))
                        .wrapping_add(b_in.wrapping_mul(matrix.c[2][2]));
                    r = (r >> r_shift).wrapping_add(matrix.c[0][3]) >> 8;
                    g = (g >> r_shift).wrapping_add(matrix.c[1][3]) >> 8;
                    b = (b >> r_shift).wrapping_add(matrix.c[2][3]) >> 8;
                    let a = i32::from(src_px.a).clamp(clamp_lo, clamp_hi);
                    *dst_px = Pixel10 {
                        r: u16::try_from(r.clamp(clamp_lo, clamp_hi)).unwrap_or(0),
                        g: u16::try_from(g.clamp(clamp_lo, clamp_hi)).unwrap_or(0),
                        b: u16::try_from(b.clamp(clamp_lo, clamp_hi)).unwrap_or(0),
                        a: u16::try_from(a).unwrap_or(0),
                    };
                }
            }
        } else {
            let copy_w = width_us.min(usize::try_from(rect_r.saturating_sub(rect_l)).unwrap_or(0));
            for y in src_top..src_bottom {
                let src_base = y.saturating_mul(in_w).saturating_add(src_l_us);
                let dst_base = y.saturating_mul(out_w).saturating_add(rect_l_us);
                if let (Some(src_slice), Some(dst_slice)) = (
                    self.slot_surface
                        .get(src_base..src_base.saturating_add(copy_w)),
                    self.output_surface
                        .get_mut(dst_base..dst_base.saturating_add(copy_w)),
                ) {
                    dst_slice.copy_from_slice(src_slice);
                }
            }
        }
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
            let src_row = y.saturating_mul(surf_stride);
            let dst_row = y.saturating_mul(out_stride_us);
            for x in 0..surf_w {
                let Some(px) = self.output_surface.get(src_row.saturating_add(x)).copied() else {
                    continue;
                };
                let red = to_u8_10bit(px.r);
                let green = to_u8_10bit(px.g);
                let blue = to_u8_10bit(px.b);
                let alpha = if matches!(fmt, pixel_format::X8B8G8R8 | pixel_format::X8R8G8B8) {
                    0xFF
                } else {
                    to_u8_10bit(px.a)
                };
                let encoded = match fmt {
                    pixel_format::A8R8G8B8 | pixel_format::X8R8G8B8 => [blue, green, red, alpha],
                    pixel_format::R8G8B8A8 => [alpha, blue, green, red],
                    pixel_format::B8G8R8A8 => [alpha, red, green, blue],
                    _ => [red, green, blue, alpha], // A8B8G8R8 / X8B8G8R8 (standard RGBA8 in little-endian)
                };
                let dst_off = dst_row.saturating_add(x.saturating_mul(4));
                if let Some(dst) = self
                    .luma_scratch
                    .get_mut(dst_off..dst_off.saturating_add(4))
                {
                    dst.copy_from_slice(&encoded);
                }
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

        for y in 0..surf_h {
            let src_row = y.saturating_mul(surf_stride);
            let dst_luma = y.saturating_mul(luma_stride_us);
            let dst_chroma = (y >> 1).saturating_mul(chroma_stride_us);
            let mut x = 0usize;
            while x.saturating_add(1) < surf_w {
                let p0 = self
                    .output_surface
                    .get(src_row.saturating_add(x))
                    .copied()
                    .unwrap_or_default();
                let p1 = self
                    .output_surface
                    .get(src_row.saturating_add(x).saturating_add(1))
                    .copied()
                    .unwrap_or_default();
                if let Some(slot) = self.luma_scratch.get_mut(dst_luma.saturating_add(x)) {
                    *slot = to_u8_10bit(p0.r);
                }
                if let Some(slot) = self
                    .luma_scratch
                    .get_mut(dst_luma.saturating_add(x).saturating_add(1))
                {
                    *slot = to_u8_10bit(p1.r);
                }
                if (y & 1) == 0 {
                    let cb = to_u8_10bit(p0.g);
                    let cr = to_u8_10bit(p0.b);
                    let pair = if swap_uv { [cr, cb] } else { [cb, cr] };
                    let c_off = dst_chroma.saturating_add(x);
                    if let Some(dst) = self.chroma_scratch.get_mut(c_off..c_off.saturating_add(2)) {
                        dst.copy_from_slice(&pair);
                    }
                }
                x = x.saturating_add(2);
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
            let src_row = y.saturating_mul(surf_stride);
            let dst_luma = y.saturating_mul(luma_stride_us);
            let dst_chroma = (y >> 1).saturating_mul(chroma_stride_us);
            for x in 0..surf_w {
                let p = self
                    .output_surface
                    .get(src_row.saturating_add(x))
                    .copied()
                    .unwrap_or_default();
                if let Some(slot) = self.luma_scratch.get_mut(dst_luma.saturating_add(x)) {
                    *slot = to_u8_10bit(p.r);
                }
                if (y & 1) == 0 && (x & 1) == 0 {
                    let c_off = dst_chroma.saturating_add(x >> 1);
                    if let Some(u_slot) = self.chroma_scratch.get_mut(c_off) {
                        *u_slot = to_u8_10bit(p.g);
                    }
                    if let Some(v_slot) = self.chroma_v_scratch.get_mut(c_off) {
                        *v_slot = to_u8_10bit(p.b);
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

#[expect(
    clippy::too_many_arguments,
    reason = "reads one YUV420/NV12 scanline into VIC's 10-bit slot surface"
)]
fn fill_slot_row(
    slot_surface: &mut [Pixel10],
    dst_row: usize,
    in_w: usize,
    y: usize,
    frame_w: usize,
    chroma_stride: usize,
    alpha: u16,
    planes: &PicturePlanes,
) {
    let src_luma_row = y.saturating_mul(frame_w);
    match planes {
        PicturePlanes::Yuv420 {
            y: yp,
            u: up,
            v: vp,
        } => {
            let src_c_row = (y >> 1).saturating_mul(chroma_stride);
            for x in 0..in_w {
                let luma = yp
                    .get(src_luma_row.saturating_add(x))
                    .copied()
                    .unwrap_or(16);
                let cx = x >> 1;
                let cb = up.get(src_c_row.saturating_add(cx)).copied().unwrap_or(128);
                let cr = vp.get(src_c_row.saturating_add(cx)).copied().unwrap_or(128);
                if let Some(dst) = slot_surface.get_mut(dst_row.saturating_add(x)) {
                    *dst = Pixel10 {
                        r: u16::from(luma) << 2,
                        g: u16::from(cb) << 2,
                        b: u16::from(cr) << 2,
                        a: alpha,
                    };
                }
            }
        }
        PicturePlanes::Nv12 { y: yp, uv } => {
            let src_c_row = (y >> 1).saturating_mul(chroma_stride.saturating_mul(2));
            for x in 0..in_w {
                let luma = yp
                    .get(src_luma_row.saturating_add(x))
                    .copied()
                    .unwrap_or(16);
                let pair = src_c_row.saturating_add(x & !1);
                let cb = uv.get(pair).copied().unwrap_or(128);
                let cr = uv.get(pair.saturating_add(1)).copied().unwrap_or(128);
                if let Some(dst) = slot_surface.get_mut(dst_row.saturating_add(x)) {
                    *dst = Pixel10 {
                        r: u16::from(luma) << 2,
                        g: u16::from(cb) << 2,
                        b: u16::from(cr) << 2,
                        a: alpha,
                    };
                }
            }
        }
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
    let color_matrix = parse_matrix(raw, off.saturating_add(0x60));

    SlotInfo {
        enabled: (q0 & 1) != 0,
        frame_format: ((q0 >> 16) & 0xF) as u32,
        soft_clamp_low: (q2 & 0x3FF) as u16,
        soft_clamp_high: ((q2 >> 10) & 0x3FF) as u16,
        planar_alpha: ((q2 >> 32) & 0x3FF) as u16,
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
        color_matrix,
    }
}
