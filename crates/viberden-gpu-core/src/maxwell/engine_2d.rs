//! Pure Fermi 2D (`0x902D`) blitter engine register decoder.
//!
//! Register word offsets verified against `Vibeden/src/video_core/engines/fermi_2d.h` and
//! `fermi_2d.cpp` (`PIXELS_FROM_MEMORY` trigger at `src_y0 + 1` = `0x8DC / 4 = 0x0237`).

use viberden_hw_spec::maxwell::{MaxwellEngineClass, MaxwellSpecError};
use viberden_memory_model::{VirtualAddress, WritePos};
use viberden_types::{ByteLen, ChannelHandle, GpuVAddr};

use crate::pipeline::GpuVAddrRange;

use super::{
    EngineMethodDispatch, MaxwellFrontError, RegisterBank, block_linear_footprint_bytes,
    combine_gpu_va_40, make_gpu_range, render_target_format_bpp,
};

/// Number of 32-bit registers in the Fermi 2D (`0x902D`) register bank (`0x258 = 600`).
pub const FERMI_2D_REG_COUNT: usize = 0x0258;
/// Number of 64-bit words in the Fermi 2D dirty bitmask (`10 * 64 = 640 >= 0x258`).
pub const FERMI_2D_DIRTY_WORDS: usize = 10;

/// Fermi 2D (`0x902D`) register word offsets (`byte_offset / 4`, verified in `fermi_2d.h`).
pub mod fermi2d_reg {
    /// Destination surface block base (`0x200 / 4`, 10 words `0x080..=0x089`).
    pub const DST_BASE: u16 = 0x0080;
    /// Source surface block base (`0x230 / 4`, 10 words `0x08C..=0x095`).
    pub const SRC_BASE: u16 = 0x008C;
    /// Clip rectangle left X coordinate (`0x280 / 4`).
    pub const CLIP_X0: u16 = 0x00A0;
    /// Clip rectangle top Y coordinate (`0x284 / 4`).
    pub const CLIP_Y0: u16 = 0x00A1;
    /// Clip rectangle width in pixels (`0x288 / 4`).
    pub const CLIP_WIDTH: u16 = 0x00A2;
    /// Clip rectangle height in pixels (`0x28C / 4`).
    pub const CLIP_HEIGHT: u16 = 0x00A3;
    /// Clip rectangle enable (`0x290 / 4`, bit 0).
    pub const CLIP_ENABLE: u16 = 0x00A4;
    /// Color key format (`0x294 / 4`).
    pub const COLOR_KEY_FORMAT: u16 = 0x00A5;
    /// Color key value (`0x298 / 4`).
    pub const COLOR_KEY: u16 = 0x00A6;
    /// Color key enable (`0x29C / 4`, bit 0).
    pub const COLOR_KEY_ENABLE: u16 = 0x00A7;
    /// Raster operation code (`0x2A0 / 4`, bits `[7:0]`; `0xCC` = `SRCCOPY`).
    pub const ROP: u16 = 0x00A8;
    /// Beta1 blend factor (`0x2A4 / 4`).
    pub const BETA1: u16 = 0x00A9;
    /// Beta4 blend factor (`0x2A8 / 4`).
    pub const BETA4: u16 = 0x00AA;
    /// Blit operation mode (`0x2AC / 4`).
    pub const OPERATION: u16 = 0x00AB;
    /// `PIXELS_FROM_MEMORY_SAMPLE_MODE` (`0x88C / 4`).
    pub const PIXELS_FROM_MEMORY_SAMPLE_MODE: u16 = 0x0223;
    /// `PIXELS_FROM_MEMORY_DST_X0` (`0x8B0 / 4`).
    pub const PIXELS_FROM_MEMORY_DST_X0: u16 = 0x022C;
    /// `PIXELS_FROM_MEMORY_DST_Y0` (`0x8B4 / 4`).
    pub const PIXELS_FROM_MEMORY_DST_Y0: u16 = 0x022D;
    /// `PIXELS_FROM_MEMORY_DST_WIDTH` (`0x8B8 / 4`).
    pub const PIXELS_FROM_MEMORY_DST_WIDTH: u16 = 0x022E;
    /// `PIXELS_FROM_MEMORY_DST_HEIGHT` (`0x8BC / 4`).
    pub const PIXELS_FROM_MEMORY_DST_HEIGHT: u16 = 0x022F;
    /// `PIXELS_FROM_MEMORY_DU_DX_FRAC` (`0x8C0 / 4`).
    pub const PIXELS_FROM_MEMORY_DU_DX_FRAC: u16 = 0x0230;
    /// `PIXELS_FROM_MEMORY_DU_DX_INT` (`0x8C4 / 4`).
    pub const PIXELS_FROM_MEMORY_DU_DX_INT: u16 = 0x0231;
    /// `PIXELS_FROM_MEMORY_DV_DY_FRAC` (`0x8C8 / 4`).
    pub const PIXELS_FROM_MEMORY_DV_DY_FRAC: u16 = 0x0232;
    /// `PIXELS_FROM_MEMORY_DV_DY_INT` (`0x8CC / 4`).
    pub const PIXELS_FROM_MEMORY_DV_DY_INT: u16 = 0x0233;
    /// `PIXELS_FROM_MEMORY_SRC_X0_FRAC` (`0x8D0 / 4`).
    pub const PIXELS_FROM_MEMORY_SRC_X0_FRAC: u16 = 0x0234;
    /// `PIXELS_FROM_MEMORY_SRC_X0_INT` (`0x8D4 / 4`).
    pub const PIXELS_FROM_MEMORY_SRC_X0_INT: u16 = 0x0235;
    /// `PIXELS_FROM_MEMORY_SRC_Y0_FRAC` (`0x8D8 / 4`).
    pub const PIXELS_FROM_MEMORY_SRC_Y0_FRAC: u16 = 0x0236;
    /// `PIXELS_FROM_MEMORY_SRC_Y0_INT` trigger (`0x8DC / 4`, `fermi_2d.cpp:45`).
    pub const PIXELS_FROM_MEMORY_SRC_Y0_INT: u16 = 0x0237;
}

/// Sample origin convention for Fermi 2D `PIXELS_FROM_MEMORY` blits (`sample_mode` bit 0).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Fermi2dOrigin {
    /// Texel-center sampling (`0`): destination pixel `d` samples at `src_0 + d * step + 0.5`.
    ///
    /// The half is of a source texel, not of a step: Mesa's `nvc0_blit_eng2d` starts a mirrored
    /// blit at `x - 1`, and drivers start one that halves a surface at `0.5` to average its texels.
    Center,
    /// Pixel-corner sampling (`1`): destination pixel `d` samples at `src_0 + d * step`.
    Corner,
}

/// Supported Fermi 2D blit operations (`OPERATION`, `0x2AC / 4`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Fermi2dOperation {
    /// `SrcCopyAnd` (`0`, power-on default).
    SrcCopyAnd,
    /// `SrcCopy` (`3`).
    SrcCopy,
}

/// Filtering mode for Fermi 2D `PIXELS_FROM_MEMORY` blits (`sample_mode` bit 4).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Fermi2dFilter {
    /// Nearest-neighbor point sampling (`0`).
    Point,
    /// Bilinear filtered sampling (`1`).
    Bilinear,
}

/// Computes the exact doubled 32.32 fixed-point sample coordinate (`value * 2^33`) for
/// destination pixel index `dst_index` along one axis.
///
/// Using `i128` avoids any overflow across the full `i64` 32.32 fixed-point and `u32` index range.
#[must_use]
pub fn sample_coord_fixed_2x(src_0: i64, step: i64, dst_index: u32, origin: Fermi2dOrigin) -> i128 {
    let half_texel_2x: i128 = match origin {
        Fermi2dOrigin::Center => 1 << 32,
        Fermi2dOrigin::Corner => 0,
    };
    i128::from(dst_index)
        .wrapping_mul(i128::from(step))
        .wrapping_add(i128::from(src_0))
        .wrapping_mul(2)
        .wrapping_add(half_texel_2x)
}

/// Memory layout of a Fermi 2D source or destination surface.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Fermi2dSurfaceLayout {
    /// Pitch-linear surface (`linear == 1`).
    Linear {
        /// Row stride in bytes.
        pitch: u32,
    },
    /// Tegra block-linear tiled surface (`linear == 0`).
    BlockLinear {
        /// Log2 block height in GOBs (`0..=5`).
        block_height_log2: u8,
        /// Log2 block depth in slices (`0..=5`).
        block_depth_log2: u8,
    },
}

/// Decoded Fermi 2D source or destination surface descriptor.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Fermi2dSurface {
    /// 40-bit GPU virtual address.
    pub address: GpuVAddr,
    /// Raw Maxwell `RenderTargetFormat` code.
    pub format: u32,
    /// Width in pixels.
    pub width: u32,
    /// Height in pixels.
    pub height: u32,
    /// Depth in slices (`>= 1`).
    pub depth: u32,
    /// Active layer index (`< depth`).
    pub layer: u32,
    /// Linear pitch or block-linear layout.
    pub layout: Fermi2dSurfaceLayout,
}

/// Validated non-empty integer blit rectangle `[x0, x1) x [y0, y1)`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Fermi2dRect {
    /// Inclusive left X coordinate.
    pub x0: u32,
    /// Inclusive top Y coordinate.
    pub y0: u32,
    /// Exclusive right X coordinate (`> x0`).
    pub x1: u32,
    /// Exclusive bottom Y coordinate (`> y0`).
    pub y1: u32,
}

/// Value-boundary 2D blit operation emitted by [`Fermi2dEngine`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Maxwell2dBlitOp {
    /// Fixed lexicographical write position `(WorkSeq, op_ordinal)`.
    pub pos: WritePos,
    /// Originating GPU channel.
    pub channel: ChannelHandle,
    /// GPU virtual address ranges read (source surface footprint).
    pub reads: Vec<GpuVAddrRange>,
    /// GPU virtual address ranges written (destination surface footprint).
    pub guest_memory_writes: Vec<GpuVAddrRange>,
    /// Decoded source surface.
    pub src: Fermi2dSurface,
    /// Decoded destination surface.
    pub dst: Fermi2dSurface,
    /// Conservative integer source bounding box `[min_x, max_x) x [min_y, max_y)` covering all
    /// sampled source pixels (including fractional steps and flipped blits).
    pub src_rect: Fermi2dRect,
    /// Validated destination blit rectangle.
    pub dst_rect: Fermi2dRect,
    /// Exact 32.32 signed fixed-point source X origin (`PIXELS_FROM_MEMORY_SRC_X0`).
    pub src_x0: i64,
    /// Exact 32.32 signed fixed-point source Y origin (`PIXELS_FROM_MEMORY_SRC_Y0`).
    pub src_y0: i64,
    /// Exact 32.32 signed fixed-point horizontal source step per destination pixel (`DU_DX`).
    pub du_dx: i64,
    /// Exact 32.32 signed fixed-point vertical source step per destination pixel (`DV_DY`).
    pub dv_dy: i64,
    /// Sample origin convention (`Center` or `Corner`).
    pub origin: Fermi2dOrigin,
    /// Blit filter (`Point` or `Bilinear`).
    pub filter: Fermi2dFilter,
    /// Decoded blit operation (`SrcCopyAnd` or `SrcCopy`).
    pub operation: Fermi2dOperation,
    /// Optional destination clip rectangle when `CLIP_ENABLE` bit 0 is set.
    pub clip_rect: Option<Fermi2dRect>,
}

/// Pure Fermi 2D (`0x902D`) blitter engine owning its `0x258`-word [`RegisterBank`].
#[derive(Debug, Clone, viberden_state::SaveState)]
#[state(in_place)]
pub struct Fermi2dEngine {
    regs: RegisterBank<FERMI_2D_REG_COUNT, FERMI_2D_DIRTY_WORDS>,
}

impl Default for Fermi2dEngine {
    fn default() -> Self {
        Self::new()
    }
}

impl Fermi2dEngine {
    /// Creates a clean Fermi 2D engine with default `src.depth = 1` and `dst.depth = 1`.
    #[must_use]
    pub fn new() -> Self {
        let mut regs = RegisterBank::new();
        let _ = regs.write_direct(fermi2d_reg::DST_BASE.wrapping_add(3), 1);
        let _ = regs.write_direct(fermi2d_reg::SRC_BASE.wrapping_add(3), 1);
        let _ = regs.take_dirty_indices();
        Self { regs }
    }

    /// Returns a shared reference to the Fermi 2D register bank.
    #[must_use]
    pub const fn regs(&self) -> &RegisterBank<FERMI_2D_REG_COUNT, FERMI_2D_DIRTY_WORDS> {
        &self.regs
    }

    /// Returns `true` when `method` triggers a Fermi 2D blit (the only 2D method that writes
    /// guest memory; all other methods only update engine registers).
    #[inline]
    #[must_use]
    pub const fn method_triggers_blit(method: u16) -> bool {
        method == fermi2d_reg::PIXELS_FROM_MEMORY_SRC_Y0_INT
    }

    /// Records a single Fermi 2D register write (for destination range tracking on `GPUFront`)
    /// and returns the destination VA range when `method` triggers a blit.
    pub fn track_method_dst_range(&mut self, method: u16, argument: u32) -> Option<GpuVAddrRange> {
        let _ = self.regs.write(method, argument).ok()?;
        if Self::method_triggers_blit(method) {
            self.decode_surface(fermi2d_reg::DST_BASE, "fermi2d_dst", false)
                .ok()
                .map(|(_, range)| range)
        } else {
            None
        }
    }

    /// Processes a single forwarded [`EngineMethodDispatch`] for class `0x902D`, returning
    /// `Ok(Some(Maxwell2dBlitOp))` when `PIXELS_FROM_MEMORY_SRC_Y0_INT` (`0x0237`) triggers a blit.
    pub fn call_method(
        &mut self,
        pos: WritePos,
        channel: ChannelHandle,
        dispatch: EngineMethodDispatch,
    ) -> Result<Option<Maxwell2dBlitOp>, MaxwellFrontError> {
        if dispatch.class != MaxwellEngineClass::Fermi2d {
            return Err(MaxwellFrontError::InvalidEngineConfig(
                "dispatch class is not Fermi2d",
            ));
        }
        let _ = self.regs.write(dispatch.method, dispatch.argument)?;
        if dispatch.method == fermi2d_reg::PIXELS_FROM_MEMORY_SRC_Y0_INT {
            return self.decode_blit(pos, channel).map(Some);
        }
        Ok(None)
    }

    fn decode_blit(
        &self,
        pos: WritePos,
        channel: ChannelHandle,
    ) -> Result<Maxwell2dBlitOp, MaxwellFrontError> {
        let (dst, dst_range) = self.decode_surface(fermi2d_reg::DST_BASE, "fermi2d_dst", false)?;
        let (mut src, mut src_range) =
            self.decode_surface(fermi2d_reg::SRC_BASE, "fermi2d_src", true)?;
        let operation = self.decode_operation()?;
        let clip_rect = self.decode_clip_rect()?;

        let sample_mode = self.regs.read(fermi2d_reg::PIXELS_FROM_MEMORY_SAMPLE_MODE);
        let origin = if (sample_mode & 1) != 0 {
            Fermi2dOrigin::Corner
        } else {
            Fermi2dOrigin::Center
        };
        let filter = if (sample_mode.wrapping_shr(4) & 1) != 0 {
            Fermi2dFilter::Bilinear
        } else {
            Fermi2dFilter::Point
        };

        let (dst_rect, dst_width, dst_height) = self.decode_dst_rect(dst)?;
        let (src_rect, horiz_start, vert_start, du_dx, dv_dy) =
            self.decode_src_params(&mut src, &mut src_range, origin, dst_width, dst_height)?;

        Ok(Maxwell2dBlitOp {
            pos,
            channel,
            reads: vec![src_range],
            guest_memory_writes: vec![dst_range],
            src,
            dst,
            src_rect,
            dst_rect,
            src_x0: horiz_start,
            src_y0: vert_start,
            du_dx,
            dv_dy,
            origin,
            filter,
            operation,
            clip_rect,
        })
    }

    fn decode_operation(&self) -> Result<Fermi2dOperation, MaxwellFrontError> {
        match self.regs.read(fermi2d_reg::OPERATION) {
            0 => {
                if (self.regs.read(fermi2d_reg::COLOR_KEY_ENABLE) & 1) != 0 {
                    return Err(MaxwellFrontError::InvalidEngineConfig(
                        "2D blit SrcCopyAnd color key is unsupported",
                    ));
                }
                let rop = self.regs.read(fermi2d_reg::ROP) & 0xFF;
                if rop != 0 && rop != 0xCC {
                    return Err(MaxwellFrontError::InvalidEngineConfig(
                        "2D blit SrcCopyAnd non-copy ROP is unsupported",
                    ));
                }
                if self.regs.read(fermi2d_reg::BETA1) != 0
                    || self.regs.read(fermi2d_reg::BETA4) != 0
                {
                    return Err(MaxwellFrontError::InvalidEngineConfig(
                        "2D blit SrcCopyAnd beta blending is unsupported",
                    ));
                }
                Ok(Fermi2dOperation::SrcCopyAnd)
            }
            3 => Ok(Fermi2dOperation::SrcCopy),
            _ => Err(MaxwellFrontError::InvalidEngineConfig(
                "unsupported 2D blit operation",
            )),
        }
    }

    fn decode_clip_rect(&self) -> Result<Option<Fermi2dRect>, MaxwellFrontError> {
        if (self.regs.read(fermi2d_reg::CLIP_ENABLE) & 1) == 0 {
            return Ok(None);
        }
        let x0 = self.regs.read(fermi2d_reg::CLIP_X0);
        let y0 = self.regs.read(fermi2d_reg::CLIP_Y0);
        let width = self.regs.read(fermi2d_reg::CLIP_WIDTH);
        let height = self.regs.read(fermi2d_reg::CLIP_HEIGHT);
        if width == 0 || height == 0 {
            return Err(MaxwellFrontError::InvalidEngineConfig(
                "2D blit clip rect must be non-empty",
            ));
        }
        let x1 = x0
            .checked_add(width)
            .ok_or(MaxwellFrontError::InvalidEngineConfig(
                "2D blit clip X overflow",
            ))?;
        let y1 = y0
            .checked_add(height)
            .ok_or(MaxwellFrontError::InvalidEngineConfig(
                "2D blit clip Y overflow",
            ))?;
        Ok(Some(Fermi2dRect { x0, y0, x1, y1 }))
    }

    fn decode_dst_rect(
        &self,
        dst: Fermi2dSurface,
    ) -> Result<(Fermi2dRect, u32, u32), MaxwellFrontError> {
        let left_i = i32::from_ne_bytes(
            self.regs
                .read(fermi2d_reg::PIXELS_FROM_MEMORY_DST_X0)
                .to_ne_bytes(),
        );
        let top_i = i32::from_ne_bytes(
            self.regs
                .read(fermi2d_reg::PIXELS_FROM_MEMORY_DST_Y0)
                .to_ne_bytes(),
        );
        let width_i = i32::from_ne_bytes(
            self.regs
                .read(fermi2d_reg::PIXELS_FROM_MEMORY_DST_WIDTH)
                .to_ne_bytes(),
        );
        let height_i = i32::from_ne_bytes(
            self.regs
                .read(fermi2d_reg::PIXELS_FROM_MEMORY_DST_HEIGHT)
                .to_ne_bytes(),
        );
        if left_i < 0 || top_i < 0 || width_i <= 0 || height_i <= 0 {
            return Err(MaxwellFrontError::InvalidEngineConfig(
                "2D blit destination rect must be non-negative and non-empty",
            ));
        }
        let left = u32::try_from(left_i).unwrap_or(0);
        let top = u32::try_from(top_i).unwrap_or(0);
        let width = u32::try_from(width_i).unwrap_or(0);
        let height = u32::try_from(height_i).unwrap_or(0);
        let right = left
            .checked_add(width)
            .ok_or(MaxwellFrontError::InvalidEngineConfig(
                "2D blit destination X overflow",
            ))?;
        let bottom = top
            .checked_add(height)
            .ok_or(MaxwellFrontError::InvalidEngineConfig(
                "2D blit destination Y overflow",
            ))?;
        if right > dst.width || bottom > dst.height {
            return Err(MaxwellFrontError::InvalidEngineConfig(
                "2D blit destination rect exceeds surface bounds",
            ));
        }
        Ok((
            Fermi2dRect {
                x0: left,
                y0: top,
                x1: right,
                y1: bottom,
            },
            width,
            height,
        ))
    }

    fn decode_src_params(
        &self,
        src: &mut Fermi2dSurface,
        src_range: &mut GpuVAddrRange,
        origin: Fermi2dOrigin,
        dst_width: u32,
        dst_height: u32,
    ) -> Result<(Fermi2dRect, i64, i64, i64, i64), MaxwellFrontError> {
        let du_dx = self.read_fixed_32_32(
            fermi2d_reg::PIXELS_FROM_MEMORY_DU_DX_FRAC,
            fermi2d_reg::PIXELS_FROM_MEMORY_DU_DX_INT,
        );
        let dv_dy = self.read_fixed_32_32(
            fermi2d_reg::PIXELS_FROM_MEMORY_DV_DY_FRAC,
            fermi2d_reg::PIXELS_FROM_MEMORY_DV_DY_INT,
        );
        let mut horiz_start = self.read_fixed_32_32(
            fermi2d_reg::PIXELS_FROM_MEMORY_SRC_X0_FRAC,
            fermi2d_reg::PIXELS_FROM_MEMORY_SRC_X0_INT,
        );
        let vert_start = self.read_fixed_32_32(
            fermi2d_reg::PIXELS_FROM_MEMORY_SRC_Y0_FRAC,
            fermi2d_reg::PIXELS_FROM_MEMORY_SRC_Y0_INT,
        );

        // Align linear source surfaces whose sub-rect starts at src_x0 > 0 and reaches
        // src.width > pitch / bpp by advancing the base address before the pitch check
        // (Vibeden `fermi_2d.cpp:101-112`).
        if let Fermi2dSurfaceLayout::Linear { pitch } = src.layout {
            let bpp = render_target_format_bpp(src.format).ok_or(MaxwellFrontError::Spec(
                MaxwellSpecError::InvalidEnumField {
                    field: "render_target_format",
                    raw: src.format,
                },
            ))?;
            let raw_src_x0 = horiz_start >> 32;
            let end_x_fixed = i128::from(horiz_start)
                .wrapping_add(i128::from(du_dx).wrapping_mul(i128::from(dst_width)));
            let raw_src_x1 = end_x_fixed >> 32;
            let need_align_to_pitch = i128::from(src.width) == raw_src_x1
                && raw_src_x1 > i128::from(pitch.checked_div(bpp).unwrap_or(0))
                && raw_src_x0 > 0;
            if need_align_to_pitch {
                let shift_px = u32::try_from(raw_src_x0).map_err(|_| {
                    MaxwellFrontError::InvalidEngineConfig("2D blit source X0 shift overflow")
                })?;
                let new_width = src.width.checked_sub(shift_px).ok_or(
                    MaxwellFrontError::InvalidEngineConfig("2D blit source width underflow"),
                )?;
                let addr_offset = u64::from(shift_px).checked_mul(u64::from(bpp)).ok_or(
                    MaxwellFrontError::InvalidEngineConfig(
                        "2D blit source address offset overflow",
                    ),
                )?;
                let new_addr_raw = src.address.raw().checked_add(addr_offset).ok_or(
                    MaxwellFrontError::InvalidEngineConfig("2D blit source address overflow"),
                )?;
                if new_addr_raw >= (1_u64 << 40) {
                    return Err(MaxwellFrontError::InvalidEngineConfig(
                        "2D blit source address exceeds 40-bit GPU VA",
                    ));
                }
                let new_addr = GpuVAddr::new(new_addr_raw);
                let row_bytes =
                    new_width
                        .checked_mul(bpp)
                        .ok_or(MaxwellFrontError::InvalidEngineConfig(
                            "2D surface row byte width overflow",
                        ))?;
                let total = u64::from(pitch)
                    .checked_mul(u64::from(src.height.saturating_sub(1)))
                    .and_then(|v| v.checked_add(u64::from(row_bytes)))
                    .ok_or(MaxwellFrontError::InvalidEngineConfig(
                        "2D linear surface footprint overflow",
                    ))?;
                *src_range = make_gpu_range("fermi2d_src", new_addr, ByteLen::new(total))?;
                src.address = new_addr;
                src.width = new_width;
                horiz_start = horiz_start.wrapping_sub(i64::from(shift_px) << 32);
            }
            let row_bytes =
                src.width
                    .checked_mul(bpp)
                    .ok_or(MaxwellFrontError::InvalidEngineConfig(
                        "2D surface row byte width overflow",
                    ))?;
            if pitch < row_bytes {
                return Err(MaxwellFrontError::InvalidEngineConfig(
                    "2D linear surface pitch smaller than row bytes",
                ));
            }
        }

        let (x0, x1) = decode_src_axis(horiz_start, du_dx, dst_width, src.width, origin)?;
        let (y0, y1) = decode_src_axis(vert_start, dv_dy, dst_height, src.height, origin)?;
        Ok((
            Fermi2dRect { x0, y0, x1, y1 },
            horiz_start,
            vert_start,
            du_dx,
            dv_dy,
        ))
    }

    fn decode_surface(
        &self,
        base: u16,
        context: &'static str,
        allow_pitch_align: bool,
    ) -> Result<(Fermi2dSurface, GpuVAddrRange), MaxwellFrontError> {
        let format = self.regs.read(base);
        let linear_raw = self.regs.read(base.wrapping_add(1));
        let block_size = self.regs.read(base.wrapping_add(2));
        let depth = self.regs.read(base.wrapping_add(3));
        let layer = self.regs.read(base.wrapping_add(4));
        let pitch = self.regs.read(base.wrapping_add(5));
        let width = self.regs.read(base.wrapping_add(6));
        let height = self.regs.read(base.wrapping_add(7));
        let addr_hi = self.regs.read(base.wrapping_add(8));
        let addr_lo = self.regs.read(base.wrapping_add(9));

        if width == 0 || height == 0 || depth == 0 {
            return Err(MaxwellFrontError::InvalidEngineConfig(
                "2D surface format or dimension is zero",
            ));
        }
        let bpp = render_target_format_bpp(format).ok_or(MaxwellFrontError::Spec(
            MaxwellSpecError::InvalidEnumField {
                field: "render_target_format",
                raw: format,
            },
        ))?;
        if layer >= depth {
            return Err(MaxwellFrontError::InvalidEngineConfig(
                "2D surface layer out of bounds",
            ));
        }

        let address = combine_gpu_va_40(addr_hi, addr_lo, context)?;
        let row_bytes = width
            .checked_mul(bpp)
            .ok_or(MaxwellFrontError::InvalidEngineConfig(
                "2D surface row byte width overflow",
            ))?;

        let (layout, footprint) = match linear_raw {
            0 => {
                if (block_size & 0xF) != 0 {
                    return Err(MaxwellFrontError::InvalidEngineConfig(
                        "2D block-linear block_width_log2 must be zero",
                    ));
                }
                let [block_height_log2, _, _, _] = (block_size.wrapping_shr(4) & 0xF).to_le_bytes();
                let [block_depth_log2, _, _, _] = (block_size.wrapping_shr(8) & 0xF).to_le_bytes();
                let bytes = block_linear_footprint_bytes(
                    row_bytes,
                    height,
                    depth,
                    block_height_log2,
                    block_depth_log2,
                )?;
                (
                    Fermi2dSurfaceLayout::BlockLinear {
                        block_height_log2,
                        block_depth_log2,
                    },
                    bytes,
                )
            }
            1 => {
                if !allow_pitch_align && pitch < row_bytes {
                    return Err(MaxwellFrontError::InvalidEngineConfig(
                        "2D linear surface pitch smaller than row bytes",
                    ));
                }
                let total = u64::from(pitch).checked_mul(u64::from(height)).ok_or(
                    MaxwellFrontError::InvalidEngineConfig("2D linear surface footprint overflow"),
                )?;
                (Fermi2dSurfaceLayout::Linear { pitch }, ByteLen::new(total))
            }
            _ => {
                return Err(MaxwellFrontError::InvalidEngineConfig(
                    "invalid 2D surface memory layout",
                ));
            }
        };

        let range = make_gpu_range(context, address, footprint)?;
        Ok((
            Fermi2dSurface {
                address,
                format,
                width,
                height,
                depth,
                layer,
                layout,
            },
            range,
        ))
    }

    fn read_fixed_32_32(&self, frac_reg: u16, int_reg: u16) -> i64 {
        let lo = u64::from(self.regs.read(frac_reg));
        let hi = u64::from(self.regs.read(int_reg));
        i64::from_ne_bytes(hi.wrapping_shl(32).wrapping_add(lo).to_ne_bytes())
    }
}

fn decode_src_axis(
    src_0: i64,
    step: i64,
    dst_len: u32,
    src_limit: u32,
    origin: Fermi2dOrigin,
) -> Result<(u32, u32), MaxwellFrontError> {
    if step == 0 {
        return Err(MaxwellFrontError::InvalidEngineConfig(
            "2D blit source step must be non-zero",
        ));
    }
    let first_2x = sample_coord_fixed_2x(src_0, step, 0, origin);
    let last_2x = sample_coord_fixed_2x(src_0, step, dst_len.wrapping_sub(1), origin);
    let min_px = first_2x.min(last_2x).wrapping_shr(33);
    let max_px = first_2x.max(last_2x).wrapping_shr(33);
    if min_px < 0 || max_px >= i128::from(src_limit) {
        return Err(MaxwellFrontError::InvalidEngineConfig(
            "2D blit source rect empty or exceeds surface bounds",
        ));
    }
    let start = u32::try_from(min_px)
        .map_err(|_| MaxwellFrontError::InvalidEngineConfig("2D blit source start out of range"))?;
    let end = u32::try_from(max_px.wrapping_add(1))
        .map_err(|_| MaxwellFrontError::InvalidEngineConfig("2D blit source end out of range"))?;
    Ok((start, end))
}

#[cfg(test)]
mod tests {
    use viberden_hw_spec::maxwell::{MaxwellEngineClass, MaxwellSpecError};
    use viberden_memory_model::{VirtualAddress, WritePos};
    use viberden_types::{ByteLen, ChannelHandle, GpuVAddr, WorkSeq};

    use super::{
        FERMI_2D_DIRTY_WORDS, FERMI_2D_REG_COUNT, Fermi2dEngine, Fermi2dFilter, Fermi2dOperation,
        Fermi2dOrigin, Fermi2dRect, Fermi2dSurfaceLayout, Maxwell2dBlitOp, fermi2d_reg,
        sample_coord_fixed_2x,
    };
    use crate::maxwell::{EngineMethodDispatch, MaxwellFrontError, block_linear_footprint_bytes};

    #[derive(Clone, Copy)]
    struct SurfaceSpec {
        format: u32,
        linear: u32,
        block_size: u32,
        depth: u32,
        layer: u32,
        pitch: u32,
        width: u32,
        height: u32,
        va: u64,
    }

    fn ch() -> Result<ChannelHandle, MaxwellFrontError> {
        ChannelHandle::from_raw_parts(1, 1)
            .ok_or(MaxwellFrontError::InvalidEngineConfig("bad test channel"))
    }

    fn pos(ord: u32) -> WritePos {
        WritePos::new(WorkSeq::new(2), ord)
    }

    fn call(
        eng: &mut Fermi2dEngine,
        method: u16,
        argument: u32,
    ) -> Result<Option<Maxwell2dBlitOp>, MaxwellFrontError> {
        eng.call_method(
            pos(0),
            ch()?,
            EngineMethodDispatch {
                subchannel: 1,
                class: MaxwellEngineClass::Fermi2d,
                method,
                argument,
                is_last_call: true,
            },
        )
    }

    fn write_surface(
        eng: &mut Fermi2dEngine,
        base: u16,
        spec: SurfaceSpec,
    ) -> Result<(), MaxwellFrontError> {
        let hi = u32::try_from(spec.va >> 32).unwrap_or(0);
        let lo = u32::try_from(spec.va & 0xFFFF_FFFF).unwrap_or(0);
        let words = [
            spec.format,
            spec.linear,
            spec.block_size,
            spec.depth,
            spec.layer,
            spec.pitch,
            spec.width,
            spec.height,
            hi,
            lo,
        ];
        for (i, word) in words.into_iter().enumerate() {
            let offset = u16::try_from(i).unwrap_or(0);
            call(eng, base.wrapping_add(offset), word)?;
        }
        Ok(())
    }

    #[test]
    fn linear_and_block_linear_blits_decode_exact_ranges_and_filters()
    -> Result<(), MaxwellFrontError> {
        let mut eng = Fermi2dEngine::default();
        write_surface(
            &mut eng,
            fermi2d_reg::SRC_BASE,
            SurfaceSpec {
                format: 0xD5,
                linear: 1,
                block_size: 0,
                depth: 1,
                layer: 0,
                pitch: 256,
                width: 64,
                height: 32,
                va: 0x0010_0000,
            },
        )?;
        write_surface(
            &mut eng,
            fermi2d_reg::DST_BASE,
            SurfaceSpec {
                format: 0xD5,
                linear: 0,
                block_size: 0x0020,
                depth: 1,
                layer: 0,
                pitch: 0,
                width: 64,
                height: 32,
                va: 0x0020_0000,
            },
        )?;
        // Bilinear filter (bit 4) + Center origin (bit 0 = 0).
        call(
            &mut eng,
            fermi2d_reg::PIXELS_FROM_MEMORY_SAMPLE_MODE,
            1 << 4,
        )?;
        call(&mut eng, fermi2d_reg::PIXELS_FROM_MEMORY_DST_X0, 4)?;
        call(&mut eng, fermi2d_reg::PIXELS_FROM_MEMORY_DST_Y0, 2)?;
        call(&mut eng, fermi2d_reg::PIXELS_FROM_MEMORY_DST_WIDTH, 32)?;
        call(&mut eng, fermi2d_reg::PIXELS_FROM_MEMORY_DST_HEIGHT, 16)?;
        call(&mut eng, fermi2d_reg::PIXELS_FROM_MEMORY_DU_DX_FRAC, 0)?;
        call(&mut eng, fermi2d_reg::PIXELS_FROM_MEMORY_DU_DX_INT, 1)?;
        call(&mut eng, fermi2d_reg::PIXELS_FROM_MEMORY_DV_DY_FRAC, 0)?;
        call(&mut eng, fermi2d_reg::PIXELS_FROM_MEMORY_DV_DY_INT, 1)?;
        call(&mut eng, fermi2d_reg::PIXELS_FROM_MEMORY_SRC_X0_FRAC, 0)?;
        call(&mut eng, fermi2d_reg::PIXELS_FROM_MEMORY_SRC_X0_INT, 8)?;
        call(&mut eng, fermi2d_reg::PIXELS_FROM_MEMORY_SRC_Y0_FRAC, 0)?;

        let op = call(&mut eng, fermi2d_reg::PIXELS_FROM_MEMORY_SRC_Y0_INT, 4)?
            .ok_or(MaxwellFrontError::InvalidEngineConfig("missing blit op"))?;
        assert_eq!(op.filter, Fermi2dFilter::Bilinear);
        assert_eq!(op.src.layout, Fermi2dSurfaceLayout::Linear { pitch: 256 });
        assert_eq!(
            op.dst.layout,
            Fermi2dSurfaceLayout::BlockLinear {
                block_height_log2: 2,
                block_depth_log2: 0,
            }
        );
        assert_eq!(op.reads.len(), 1);
        assert_eq!(op.reads[0].gpu_va(), GpuVAddr::new(0x0010_0000));
        assert_eq!(op.reads[0].len(), ByteLen::new(8192));
        let expected_dst_bytes = block_linear_footprint_bytes(64 * 4, 32, 1, 2, 0)?;
        assert_eq!(op.guest_memory_writes.len(), 1);
        assert_eq!(op.guest_memory_writes[0].len(), expected_dst_bytes);
        assert_eq!(
            op.src_rect,
            Fermi2dRect {
                x0: 8,
                y0: 4,
                x1: 40,
                y1: 20,
            }
        );
        assert_eq!(
            op.dst_rect,
            Fermi2dRect {
                x0: 4,
                y0: 2,
                x1: 36,
                y1: 18,
            }
        );
        Ok(())
    }

    #[test]
    fn corner_vs_center_origin_and_full_boundary_blits() -> Result<(), MaxwellFrontError> {
        let mut eng = Fermi2dEngine::default();
        let spec = SurfaceSpec {
            format: 0xD5,
            linear: 1,
            block_size: 0,
            depth: 1,
            layer: 0,
            pitch: 256,
            width: 64,
            height: 32,
            va: 0x0010_0000,
        };
        write_surface(&mut eng, fermi2d_reg::SRC_BASE, spec)?;
        write_surface(
            &mut eng,
            fermi2d_reg::DST_BASE,
            SurfaceSpec {
                va: 0x0020_0000,
                ..spec
            },
        )?;

        // Point filter + Corner origin (bit 0 = 1, bit 4 = 0) with 2x scale:
        // Corner origin samples at src_0 + d * step (pixels 10..=40 and 6..=20).
        call(&mut eng, fermi2d_reg::PIXELS_FROM_MEMORY_SAMPLE_MODE, 1)?;
        call(&mut eng, fermi2d_reg::PIXELS_FROM_MEMORY_DST_WIDTH, 16)?;
        call(&mut eng, fermi2d_reg::PIXELS_FROM_MEMORY_DST_HEIGHT, 8)?;
        call(&mut eng, fermi2d_reg::PIXELS_FROM_MEMORY_DU_DX_FRAC, 0x8000)?;
        call(&mut eng, fermi2d_reg::PIXELS_FROM_MEMORY_DU_DX_INT, 2)?;
        call(&mut eng, fermi2d_reg::PIXELS_FROM_MEMORY_DV_DY_FRAC, 0x4000)?;
        call(&mut eng, fermi2d_reg::PIXELS_FROM_MEMORY_DV_DY_INT, 2)?;
        call(&mut eng, fermi2d_reg::PIXELS_FROM_MEMORY_SRC_X0_INT, 10)?;
        let op2 = call(&mut eng, fermi2d_reg::PIXELS_FROM_MEMORY_SRC_Y0_INT, 6)?
            .ok_or(MaxwellFrontError::InvalidEngineConfig("missing blit op"))?;
        assert_eq!(op2.filter, Fermi2dFilter::Point);
        assert_eq!(op2.origin, Fermi2dOrigin::Corner);
        assert_eq!(op2.src_x0, 10_i64 << 32);
        assert_eq!(op2.src_y0, 6_i64 << 32);
        assert_eq!(op2.du_dx, (2_i64 << 32) | 0x8000);
        assert_eq!(op2.dv_dy, (2_i64 << 32) | 0x4000);
        assert_eq!(
            op2.src_rect,
            Fermi2dRect {
                x0: 10,
                y0: 6,
                x1: 41,
                y1: 21,
            }
        );

        // Same 2x scale with Center origin (bit 0 = 0, bit 4 = 1), from 10.5 and 6: half a texel more
        // is 11..=41 and 6.5..=20.5.
        call(
            &mut eng,
            fermi2d_reg::PIXELS_FROM_MEMORY_SAMPLE_MODE,
            1 << 4,
        )?;
        call(
            &mut eng,
            fermi2d_reg::PIXELS_FROM_MEMORY_SRC_X0_FRAC,
            0x8000_0000,
        )?;
        let op3 = call(&mut eng, fermi2d_reg::PIXELS_FROM_MEMORY_SRC_Y0_INT, 6)?
            .ok_or(MaxwellFrontError::InvalidEngineConfig("missing blit op"))?;
        assert_eq!(op3.origin, Fermi2dOrigin::Center);
        assert_eq!(
            op3.src_rect,
            Fermi2dRect {
                x0: 11,
                y0: 6,
                x1: 42,
                y1: 21,
            }
        );
        call(&mut eng, fermi2d_reg::PIXELS_FROM_MEMORY_SRC_X0_FRAC, 0)?;

        // Exact boundary blit covering [0..64) x [0..32) must succeed.
        call(&mut eng, fermi2d_reg::PIXELS_FROM_MEMORY_DST_X0, 0)?;
        call(&mut eng, fermi2d_reg::PIXELS_FROM_MEMORY_DST_Y0, 0)?;
        call(&mut eng, fermi2d_reg::PIXELS_FROM_MEMORY_DST_WIDTH, 64)?;
        call(&mut eng, fermi2d_reg::PIXELS_FROM_MEMORY_DST_HEIGHT, 32)?;
        call(&mut eng, fermi2d_reg::PIXELS_FROM_MEMORY_DU_DX_FRAC, 0)?;
        call(&mut eng, fermi2d_reg::PIXELS_FROM_MEMORY_DU_DX_INT, 1)?;
        call(&mut eng, fermi2d_reg::PIXELS_FROM_MEMORY_DV_DY_FRAC, 0)?;
        call(&mut eng, fermi2d_reg::PIXELS_FROM_MEMORY_DV_DY_INT, 1)?;
        call(&mut eng, fermi2d_reg::PIXELS_FROM_MEMORY_SRC_X0_INT, 0)?;
        let full = call(&mut eng, fermi2d_reg::PIXELS_FROM_MEMORY_SRC_Y0_INT, 0)?
            .ok_or(MaxwellFrontError::InvalidEngineConfig("missing blit op"))?;
        assert_eq!(full.dst_rect.x1, 64);
        assert_eq!(full.dst_rect.y1, 32);
        assert_eq!(full.src_rect.x1, 64);
        assert_eq!(full.src_rect.y1, 32);
        Ok(())
    }

    #[test]
    fn fail_closed_on_rect_edges_zero_surface_fields_and_surface_bpp()
    -> Result<(), MaxwellFrontError> {
        let mut eng = Fermi2dEngine::new();
        let valid_src = SurfaceSpec {
            format: 0xD5,
            linear: 1,
            block_size: 0,
            depth: 1,
            layer: 0,
            pitch: 256,
            width: 64,
            height: 32,
            va: 0x0010_0000,
        };
        let valid_dst = SurfaceSpec {
            va: 0x0020_0000,
            ..valid_src
        };
        write_surface(&mut eng, fermi2d_reg::SRC_BASE, valid_src)?;
        write_surface(&mut eng, fermi2d_reg::DST_BASE, valid_dst)?;
        call(&mut eng, fermi2d_reg::PIXELS_FROM_MEMORY_DST_WIDTH, 16)?;
        call(&mut eng, fermi2d_reg::PIXELS_FROM_MEMORY_DST_HEIGHT, 16)?;
        call(&mut eng, fermi2d_reg::PIXELS_FROM_MEMORY_DU_DX_INT, 1)?;
        call(&mut eng, fermi2d_reg::PIXELS_FROM_MEMORY_DV_DY_INT, 1)?;

        // Negative dst_x0, negative dst_y0, zero dst_width, zero dst_height, dst bottom > height.
        call(&mut eng, fermi2d_reg::PIXELS_FROM_MEMORY_DST_X0, u32::MAX)?;
        assert!(call(&mut eng, fermi2d_reg::PIXELS_FROM_MEMORY_SRC_Y0_INT, 0).is_err());
        call(&mut eng, fermi2d_reg::PIXELS_FROM_MEMORY_DST_X0, 0)?;
        call(&mut eng, fermi2d_reg::PIXELS_FROM_MEMORY_DST_Y0, u32::MAX)?;
        assert!(call(&mut eng, fermi2d_reg::PIXELS_FROM_MEMORY_SRC_Y0_INT, 0).is_err());
        call(&mut eng, fermi2d_reg::PIXELS_FROM_MEMORY_DST_Y0, 0)?;
        call(&mut eng, fermi2d_reg::PIXELS_FROM_MEMORY_DST_WIDTH, 0)?;
        assert!(call(&mut eng, fermi2d_reg::PIXELS_FROM_MEMORY_SRC_Y0_INT, 0).is_err());
        call(&mut eng, fermi2d_reg::PIXELS_FROM_MEMORY_DST_WIDTH, 16)?;
        call(&mut eng, fermi2d_reg::PIXELS_FROM_MEMORY_DST_HEIGHT, 0)?;
        assert!(call(&mut eng, fermi2d_reg::PIXELS_FROM_MEMORY_SRC_Y0_INT, 0).is_err());
        call(&mut eng, fermi2d_reg::PIXELS_FROM_MEMORY_DST_HEIGHT, 33)?;
        assert!(call(&mut eng, fermi2d_reg::PIXELS_FROM_MEMORY_SRC_Y0_INT, 0).is_err());
        call(&mut eng, fermi2d_reg::PIXELS_FROM_MEMORY_DST_HEIGHT, 16)?;

        // Empty src X (du_dx=0), empty src Y (dv_dy=0), src right > width, src bottom > height.
        call(&mut eng, fermi2d_reg::PIXELS_FROM_MEMORY_DU_DX_INT, 0)?;
        assert!(call(&mut eng, fermi2d_reg::PIXELS_FROM_MEMORY_SRC_Y0_INT, 0).is_err());
        call(&mut eng, fermi2d_reg::PIXELS_FROM_MEMORY_DU_DX_INT, 1)?;
        call(&mut eng, fermi2d_reg::PIXELS_FROM_MEMORY_DV_DY_INT, 0)?;
        assert!(call(&mut eng, fermi2d_reg::PIXELS_FROM_MEMORY_SRC_Y0_INT, 0).is_err());
        call(&mut eng, fermi2d_reg::PIXELS_FROM_MEMORY_DV_DY_INT, 1)?;
        call(&mut eng, fermi2d_reg::PIXELS_FROM_MEMORY_SRC_X0_INT, 50)?;
        assert!(call(&mut eng, fermi2d_reg::PIXELS_FROM_MEMORY_SRC_Y0_INT, 0).is_err());
        call(&mut eng, fermi2d_reg::PIXELS_FROM_MEMORY_SRC_X0_INT, 0)?;
        assert!(call(&mut eng, fermi2d_reg::PIXELS_FROM_MEMORY_SRC_Y0_INT, 20).is_err());

        // Zero format, width, height, depth individually.
        for bad in [
            SurfaceSpec {
                format: 0,
                ..valid_src
            },
            SurfaceSpec {
                width: 0,
                ..valid_src
            },
            SurfaceSpec {
                height: 0,
                ..valid_src
            },
            SurfaceSpec {
                depth: 0,
                ..valid_src
            },
        ] {
            write_surface(&mut eng, fermi2d_reg::SRC_BASE, bad)?;
            assert!(call(&mut eng, fermi2d_reg::PIXELS_FROM_MEMORY_SRC_Y0_INT, 0).is_err());
        }
        Ok(())
    }

    #[test]
    fn linear_pitch_validation_uses_authoritative_format_bpp_and_fails_closed()
    -> Result<(), MaxwellFrontError> {
        let mut eng = Fermi2dEngine::new();
        let dst_spec = SurfaceSpec {
            format: 0xD5,
            linear: 1,
            block_size: 0,
            depth: 1,
            layer: 0,
            pitch: 256,
            width: 64,
            height: 8,
            va: 0x0020_0000,
        };
        write_surface(&mut eng, fermi2d_reg::DST_BASE, dst_spec)?;
        call(&mut eng, fermi2d_reg::PIXELS_FROM_MEMORY_DST_WIDTH, 16)?;
        call(&mut eng, fermi2d_reg::PIXELS_FROM_MEMORY_DST_HEIGHT, 8)?;
        call(&mut eng, fermi2d_reg::PIXELS_FROM_MEMORY_DU_DX_INT, 1)?;
        call(&mut eng, fermi2d_reg::PIXELS_FROM_MEMORY_DV_DY_INT, 1)?;

        // Linear width 64: exact row-byte boundary accepted, pitch - 4 rejected.
        for (format, min_pitch) in [(0xCF, 256_u32), (0xF2, 128), (0xC6, 512), (0xC3, 1024)] {
            let base_src = SurfaceSpec {
                format,
                linear: 1,
                block_size: 0,
                depth: 1,
                layer: 0,
                pitch: min_pitch,
                width: 64,
                height: 8,
                va: 0x0010_0000,
            };
            write_surface(&mut eng, fermi2d_reg::SRC_BASE, base_src)?;
            let op = call(&mut eng, fermi2d_reg::PIXELS_FROM_MEMORY_SRC_Y0_INT, 0)?
                .ok_or(MaxwellFrontError::InvalidEngineConfig("missing blit op"))?;
            assert_eq!(
                op.reads[0].len(),
                ByteLen::new(u64::from(min_pitch).wrapping_mul(8))
            );

            write_surface(
                &mut eng,
                fermi2d_reg::SRC_BASE,
                SurfaceSpec {
                    pitch: min_pitch.wrapping_sub(4),
                    ..base_src
                },
            )?;
            assert_eq!(
                call(&mut eng, fermi2d_reg::PIXELS_FROM_MEMORY_SRC_Y0_INT, 0),
                Err(MaxwellFrontError::InvalidEngineConfig(
                    "2D linear surface pitch smaller than row bytes"
                ))
            );
        }

        // Unsupported formats (including 0x0) fail closed with InvalidEnumField.
        for bad_format in [0x0, 0xD3, 0xE1, 0xF7, 0xFF] {
            write_surface(
                &mut eng,
                fermi2d_reg::SRC_BASE,
                SurfaceSpec {
                    format: bad_format,
                    pitch: 1024,
                    ..dst_spec
                },
            )?;
            assert_eq!(
                call(&mut eng, fermi2d_reg::PIXELS_FROM_MEMORY_SRC_Y0_INT, 0),
                Err(MaxwellFrontError::Spec(
                    MaxwellSpecError::InvalidEnumField {
                        field: "render_target_format",
                        raw: bad_format,
                    }
                ))
            );
        }
        Ok(())
    }

    #[test]
    fn fail_closed_on_invalid_pitch_bounds_layout_and_class() -> Result<(), MaxwellFrontError> {
        let mut eng = Fermi2dEngine::new();
        // Wrong class.
        assert_eq!(
            eng.call_method(
                pos(0),
                ch()?,
                EngineMethodDispatch {
                    subchannel: 0,
                    class: MaxwellEngineClass::Maxwell3d,
                    method: fermi2d_reg::OPERATION,
                    argument: 3,
                    is_last_call: true,
                },
            ),
            Err(MaxwellFrontError::InvalidEngineConfig(
                "dispatch class is not Fermi2d"
            ))
        );

        // Under-sized linear pitch (< width * bpp).
        write_surface(
            &mut eng,
            fermi2d_reg::SRC_BASE,
            SurfaceSpec {
                format: 0xD5,
                linear: 1,
                block_size: 0,
                depth: 1,
                layer: 0,
                pitch: 128,
                width: 64,
                height: 32,
                va: 0x0010_0000,
            },
        )?;
        write_surface(
            &mut eng,
            fermi2d_reg::DST_BASE,
            SurfaceSpec {
                format: 0xD5,
                linear: 1,
                block_size: 0,
                depth: 1,
                layer: 0,
                pitch: 256,
                width: 64,
                height: 32,
                va: 0x0020_0000,
            },
        )?;
        call(&mut eng, fermi2d_reg::PIXELS_FROM_MEMORY_DST_WIDTH, 16)?;
        call(&mut eng, fermi2d_reg::PIXELS_FROM_MEMORY_DST_HEIGHT, 16)?;
        call(&mut eng, fermi2d_reg::PIXELS_FROM_MEMORY_DU_DX_INT, 1)?;
        call(&mut eng, fermi2d_reg::PIXELS_FROM_MEMORY_DV_DY_INT, 1)?;
        assert_eq!(
            call(&mut eng, fermi2d_reg::PIXELS_FROM_MEMORY_SRC_Y0_INT, 0),
            Err(MaxwellFrontError::InvalidEngineConfig(
                "2D linear surface pitch smaller than row bytes"
            ))
        );

        // Fix pitch, break layout enum (= 2).
        call(&mut eng, fermi2d_reg::SRC_BASE.wrapping_add(5), 256)?;
        call(&mut eng, fermi2d_reg::SRC_BASE.wrapping_add(1), 2)?;
        assert_eq!(
            call(&mut eng, fermi2d_reg::PIXELS_FROM_MEMORY_SRC_Y0_INT, 0),
            Err(MaxwellFrontError::InvalidEngineConfig(
                "invalid 2D surface memory layout"
            ))
        );

        // Fix layout, exceed dst bounds.
        call(&mut eng, fermi2d_reg::SRC_BASE.wrapping_add(1), 1)?;
        call(&mut eng, fermi2d_reg::PIXELS_FROM_MEMORY_DST_X0, 60)?;
        assert_eq!(
            call(&mut eng, fermi2d_reg::PIXELS_FROM_MEMORY_SRC_Y0_INT, 0),
            Err(MaxwellFrontError::InvalidEngineConfig(
                "2D blit destination rect exceeds surface bounds"
            ))
        );

        // Fix dst_x0, test layer >= depth.
        call(&mut eng, fermi2d_reg::PIXELS_FROM_MEMORY_DST_X0, 0)?;
        call(&mut eng, fermi2d_reg::SRC_BASE.wrapping_add(4), 1)?; // layer 1 >= depth 1
        assert_eq!(
            call(&mut eng, fermi2d_reg::PIXELS_FROM_MEMORY_SRC_Y0_INT, 0),
            Err(MaxwellFrontError::InvalidEngineConfig(
                "2D surface layer out of bounds"
            ))
        );

        // Register bank covers full hardware 0x0258 words (0x0257 accepted, 0x0258 rejected).
        assert_eq!(FERMI_2D_REG_COUNT, 0x0258);
        assert_eq!(FERMI_2D_DIRTY_WORDS, 10);
        assert_eq!(call(&mut eng, 0x0257, 0x1234)?, None);
        assert_eq!(eng.regs().read(0x0257), 0x1234);
        assert_eq!(
            call(&mut eng, 0x0258, 0),
            Err(MaxwellFrontError::InvalidEngineConfig(
                "register method out of bounds"
            ))
        );
        Ok(())
    }

    #[test]
    fn fail_closed_on_zero_dst_height_and_surface_dims() -> Result<(), MaxwellFrontError> {
        let mut eng = Fermi2dEngine::new();
        let valid_surface = SurfaceSpec {
            format: 0xD5,
            linear: 1,
            block_size: 0,
            depth: 1,
            layer: 0,
            pitch: 256,
            width: 64,
            height: 32,
            va: 0x0010_0000,
        };
        write_surface(&mut eng, fermi2d_reg::SRC_BASE, valid_surface)?;
        write_surface(
            &mut eng,
            fermi2d_reg::DST_BASE,
            SurfaceSpec {
                va: 0x0020_0000,
                ..valid_surface
            },
        )?;
        call(&mut eng, fermi2d_reg::PIXELS_FROM_MEMORY_DST_WIDTH, 16)?;
        call(&mut eng, fermi2d_reg::PIXELS_FROM_MEMORY_DST_HEIGHT, 0)?;
        call(&mut eng, fermi2d_reg::PIXELS_FROM_MEMORY_DU_DX_INT, 1)?;
        call(&mut eng, fermi2d_reg::PIXELS_FROM_MEMORY_DV_DY_INT, 1)?;
        assert_eq!(
            call(&mut eng, fermi2d_reg::PIXELS_FROM_MEMORY_SRC_Y0_INT, 0),
            Err(MaxwellFrontError::InvalidEngineConfig(
                "2D blit destination rect must be non-negative and non-empty"
            ))
        );

        call(&mut eng, fermi2d_reg::PIXELS_FROM_MEMORY_DST_HEIGHT, 16)?;
        call(&mut eng, fermi2d_reg::SRC_BASE.wrapping_add(7), 0)?;
        assert_eq!(
            call(&mut eng, fermi2d_reg::PIXELS_FROM_MEMORY_SRC_Y0_INT, 0),
            Err(MaxwellFrontError::InvalidEngineConfig(
                "2D surface format or dimension is zero"
            ))
        );
        call(&mut eng, fermi2d_reg::SRC_BASE.wrapping_add(7), 32)?;
        call(&mut eng, fermi2d_reg::SRC_BASE.wrapping_add(3), 0)?;
        assert_eq!(
            call(&mut eng, fermi2d_reg::PIXELS_FROM_MEMORY_SRC_Y0_INT, 0),
            Err(MaxwellFrontError::InvalidEngineConfig(
                "2D surface format or dimension is zero"
            ))
        );
        Ok(())
    }

    #[test]
    fn fixed_32_32_fractional_and_flipped_rects_decode_and_validate_bounds()
    -> Result<(), MaxwellFrontError> {
        let mut eng = Fermi2dEngine::new();
        let src_spec = SurfaceSpec {
            format: 0xD5,
            linear: 1,
            block_size: 0,
            depth: 1,
            layer: 0,
            pitch: 64,
            width: 3,
            height: 2,
            va: 0x0010_0000,
        };
        let dst_spec = SurfaceSpec {
            width: 5,
            height: 2,
            va: 0x0020_0000,
            ..src_spec
        };
        write_surface(&mut eng, fermi2d_reg::SRC_BASE, src_spec)?;
        write_surface(&mut eng, fermi2d_reg::DST_BASE, dst_spec)?;
        call(&mut eng, fermi2d_reg::PIXELS_FROM_MEMORY_SAMPLE_MODE, 0)?;
        call(&mut eng, fermi2d_reg::PIXELS_FROM_MEMORY_DST_WIDTH, 5)?;
        call(&mut eng, fermi2d_reg::PIXELS_FROM_MEMORY_DST_HEIGHT, 1)?;
        call(&mut eng, fermi2d_reg::PIXELS_FROM_MEMORY_DV_DY_FRAC, 0)?;
        call(&mut eng, fermi2d_reg::PIXELS_FROM_MEMORY_DV_DY_INT, 1)?;
        call(&mut eng, fermi2d_reg::PIXELS_FROM_MEMORY_SRC_X0_FRAC, 0)?;
        call(&mut eng, fermi2d_reg::PIXELS_FROM_MEMORY_SRC_X0_INT, 0)?;
        call(&mut eng, fermi2d_reg::PIXELS_FROM_MEMORY_SRC_Y0_FRAC, 0)?;

        // Both DU_DX = 0x0_99999999 and 0x0_9999999A cover all 3 source pixels [0, 3).
        for du_dx_frac in [0x9999_9999_u32, 0x9999_999A_u32] {
            call(
                &mut eng,
                fermi2d_reg::PIXELS_FROM_MEMORY_DU_DX_FRAC,
                du_dx_frac,
            )?;
            call(&mut eng, fermi2d_reg::PIXELS_FROM_MEMORY_DU_DX_INT, 0)?;
            let op = call(&mut eng, fermi2d_reg::PIXELS_FROM_MEMORY_SRC_Y0_INT, 0)?
                .ok_or(MaxwellFrontError::InvalidEngineConfig("missing blit op"))?;
            assert_eq!(op.du_dx, i64::from(du_dx_frac));
            assert_eq!(
                op.src_rect,
                Fermi2dRect {
                    x0: 0,
                    y0: 0,
                    x1: 3,
                    y1: 1,
                }
            );
        }

        // Flipped X & Y (du_dx = -1.0, dv_dy = -1.0) from (2.0, 1.0) across 3x2 must succeed.
        call(&mut eng, fermi2d_reg::PIXELS_FROM_MEMORY_DST_WIDTH, 3)?;
        call(&mut eng, fermi2d_reg::PIXELS_FROM_MEMORY_DST_HEIGHT, 2)?;
        call(&mut eng, fermi2d_reg::PIXELS_FROM_MEMORY_DU_DX_FRAC, 0)?;
        call(
            &mut eng,
            fermi2d_reg::PIXELS_FROM_MEMORY_DU_DX_INT,
            u32::MAX,
        )?;
        call(&mut eng, fermi2d_reg::PIXELS_FROM_MEMORY_DV_DY_FRAC, 0)?;
        call(
            &mut eng,
            fermi2d_reg::PIXELS_FROM_MEMORY_DV_DY_INT,
            u32::MAX,
        )?;
        call(&mut eng, fermi2d_reg::PIXELS_FROM_MEMORY_SRC_X0_INT, 2)?;
        let flipped = call(&mut eng, fermi2d_reg::PIXELS_FROM_MEMORY_SRC_Y0_INT, 1)?
            .ok_or(MaxwellFrontError::InvalidEngineConfig("missing blit op"))?;
        assert_eq!(flipped.du_dx, -(1_i64 << 32));
        assert_eq!(flipped.dv_dy, -(1_i64 << 32));
        assert_eq!(
            flipped.src_rect,
            Fermi2dRect {
                x0: 0,
                y0: 0,
                x1: 3,
                y1: 2,
            }
        );

        // Exact out-of-bounds boundaries: flipped past 0 (src_x0 = 1, width = 3 -> last = -0.5)
        // and exact max_px == src_limit (src_x0 = 3 -> first = 3.5 >= 3).
        call(&mut eng, fermi2d_reg::PIXELS_FROM_MEMORY_SRC_X0_INT, 1)?;
        assert!(call(&mut eng, fermi2d_reg::PIXELS_FROM_MEMORY_SRC_Y0_INT, 1).is_err());
        call(&mut eng, fermi2d_reg::PIXELS_FROM_MEMORY_SRC_X0_INT, 3)?;
        assert!(call(&mut eng, fermi2d_reg::PIXELS_FROM_MEMORY_SRC_Y0_INT, 1).is_err());

        // Direct check of sample_coord_fixed_2x for both origins.
        assert_eq!(
            sample_coord_fixed_2x(0, 1_i64 << 32, 2, Fermi2dOrigin::Center),
            5_i128 << 32
        );
        assert_eq!(
            sample_coord_fixed_2x(0, 1_i64 << 32, 2, Fermi2dOrigin::Corner),
            4_i128 << 32
        );
        // Halving a surface from 0.5: pixel 2 falls between texels 4 and 5.
        assert_eq!(
            sample_coord_fixed_2x(1 << 31, 2_i64 << 32, 2, Fermi2dOrigin::Center),
            10_i128 << 32
        );
        Ok(())
    }

    #[test]
    fn operation_clip_rect_and_block_width_validation() -> Result<(), MaxwellFrontError> {
        let mut eng = Fermi2dEngine::new();
        let surf = SurfaceSpec {
            format: 0xD5,
            linear: 1,
            block_size: 0,
            depth: 1,
            layer: 0,
            pitch: 64,
            width: 16,
            height: 16,
            va: 0x10_0000,
        };
        write_surface(&mut eng, fermi2d_reg::SRC_BASE, surf)?;
        write_surface(
            &mut eng,
            fermi2d_reg::DST_BASE,
            SurfaceSpec {
                va: 0x20_0000,
                ..surf
            },
        )?;
        call(&mut eng, fermi2d_reg::PIXELS_FROM_MEMORY_DST_X0, 0)?;
        call(&mut eng, fermi2d_reg::PIXELS_FROM_MEMORY_DST_Y0, 0)?;
        call(&mut eng, fermi2d_reg::PIXELS_FROM_MEMORY_DST_WIDTH, 8)?;
        call(&mut eng, fermi2d_reg::PIXELS_FROM_MEMORY_DST_HEIGHT, 8)?;
        call(&mut eng, fermi2d_reg::PIXELS_FROM_MEMORY_DU_DX_INT, 1)?;
        call(&mut eng, fermi2d_reg::PIXELS_FROM_MEMORY_DV_DY_INT, 1)?;
        call(&mut eng, fermi2d_reg::PIXELS_FROM_MEMORY_SRC_X0_INT, 0)?;

        // Default operation is SrcCopyAnd (0), clip disabled -> None.
        let op_default = call(&mut eng, fermi2d_reg::PIXELS_FROM_MEMORY_SRC_Y0_INT, 0)?
            .ok_or(MaxwellFrontError::InvalidEngineConfig("missing blit"))?;
        assert_eq!(op_default.operation, Fermi2dOperation::SrcCopyAnd);
        assert_eq!(op_default.clip_rect, None);

        // SrcCopy (3) + enabled clip rect decodes cleanly.
        call(&mut eng, fermi2d_reg::OPERATION, 3)?;
        call(&mut eng, fermi2d_reg::CLIP_X0, 2)?;
        call(&mut eng, fermi2d_reg::CLIP_Y0, 3)?;
        call(&mut eng, fermi2d_reg::CLIP_WIDTH, 4)?;
        call(&mut eng, fermi2d_reg::CLIP_HEIGHT, 5)?;
        call(&mut eng, fermi2d_reg::CLIP_ENABLE, 1)?;
        let op_copy = call(&mut eng, fermi2d_reg::PIXELS_FROM_MEMORY_SRC_Y0_INT, 0)?
            .ok_or(MaxwellFrontError::InvalidEngineConfig("missing blit"))?;
        assert_eq!(op_copy.operation, Fermi2dOperation::SrcCopy);
        assert_eq!(
            op_copy.clip_rect,
            Some(Fermi2dRect {
                x0: 2,
                y0: 3,
                x1: 6,
                y1: 8,
            })
        );

        // Unsupported operation (e.g. Blend = 2) fails closed.
        call(&mut eng, fermi2d_reg::OPERATION, 2)?;
        assert!(call(&mut eng, fermi2d_reg::PIXELS_FROM_MEMORY_SRC_Y0_INT, 0).is_err());

        // SrcCopyAnd (0) rejects color key, non-copy ROP, and non-zero BETA1/BETA4,
        // while accepting ROP == 0xCC (SRCCOPY) and ignoring them under SrcCopy (3).
        call(&mut eng, fermi2d_reg::OPERATION, 0)?;
        call(&mut eng, fermi2d_reg::ROP, 0xCC)?;
        assert!(call(&mut eng, fermi2d_reg::PIXELS_FROM_MEMORY_SRC_Y0_INT, 0).is_ok());
        call(&mut eng, fermi2d_reg::ROP, 0x33)?;
        assert!(call(&mut eng, fermi2d_reg::PIXELS_FROM_MEMORY_SRC_Y0_INT, 0).is_err());
        call(&mut eng, fermi2d_reg::ROP, 0)?;
        call(&mut eng, fermi2d_reg::COLOR_KEY_ENABLE, 1)?;
        assert!(call(&mut eng, fermi2d_reg::PIXELS_FROM_MEMORY_SRC_Y0_INT, 0).is_err());
        call(&mut eng, fermi2d_reg::COLOR_KEY_ENABLE, 0)?;
        call(&mut eng, fermi2d_reg::BETA1, 0x8000_0000)?;
        assert!(call(&mut eng, fermi2d_reg::PIXELS_FROM_MEMORY_SRC_Y0_INT, 0).is_err());
        call(&mut eng, fermi2d_reg::BETA1, 0)?;
        call(&mut eng, fermi2d_reg::BETA4, 0xFF00_0000)?;
        assert!(call(&mut eng, fermi2d_reg::PIXELS_FROM_MEMORY_SRC_Y0_INT, 0).is_err());
        call(&mut eng, fermi2d_reg::OPERATION, 3)?;
        assert!(call(&mut eng, fermi2d_reg::PIXELS_FROM_MEMORY_SRC_Y0_INT, 0).is_ok());
        call(&mut eng, fermi2d_reg::BETA4, 0)?;

        // Empty clip width/height and X/Y overflow fail closed.
        call(&mut eng, fermi2d_reg::CLIP_WIDTH, 0)?;
        assert!(call(&mut eng, fermi2d_reg::PIXELS_FROM_MEMORY_SRC_Y0_INT, 0).is_err());
        call(&mut eng, fermi2d_reg::CLIP_WIDTH, 4)?;
        call(&mut eng, fermi2d_reg::CLIP_HEIGHT, 0)?;
        assert!(call(&mut eng, fermi2d_reg::PIXELS_FROM_MEMORY_SRC_Y0_INT, 0).is_err());
        call(&mut eng, fermi2d_reg::CLIP_HEIGHT, 5)?;
        call(&mut eng, fermi2d_reg::CLIP_X0, u32::MAX)?;
        assert!(call(&mut eng, fermi2d_reg::PIXELS_FROM_MEMORY_SRC_Y0_INT, 0).is_err());
        call(&mut eng, fermi2d_reg::CLIP_X0, 2)?;
        call(&mut eng, fermi2d_reg::CLIP_Y0, u32::MAX)?;
        assert!(call(&mut eng, fermi2d_reg::PIXELS_FROM_MEMORY_SRC_Y0_INT, 0).is_err());
        call(&mut eng, fermi2d_reg::CLIP_ENABLE, 0)?;

        // Non-zero block_width_log2 in block-linear surface fails closed.
        write_surface(
            &mut eng,
            fermi2d_reg::SRC_BASE,
            SurfaceSpec {
                linear: 0,
                block_size: 0x0001,
                ..surf
            },
        )?;
        assert!(call(&mut eng, fermi2d_reg::PIXELS_FROM_MEMORY_SRC_Y0_INT, 0).is_err());
        Ok(())
    }

    #[test]
    fn linear_src_need_align_to_pitch_shifts_address_and_width() -> Result<(), MaxwellFrontError> {
        let mut eng = Fermi2dEngine::new();
        // pitch = 256 bytes = 64 px at 4 bpp, but src.width = 128 and src_x0 = 64, dst_width = 64
        // so raw src_x1 = 128 == src.width > pitch / bpp (64).
        write_surface(
            &mut eng,
            fermi2d_reg::SRC_BASE,
            SurfaceSpec {
                format: 0xD5,
                linear: 1,
                block_size: 0,
                depth: 1,
                layer: 0,
                pitch: 256,
                width: 128,
                height: 32,
                va: 0x0010_0000,
            },
        )?;
        write_surface(
            &mut eng,
            fermi2d_reg::DST_BASE,
            SurfaceSpec {
                format: 0xD5,
                linear: 1,
                block_size: 0,
                depth: 1,
                layer: 0,
                pitch: 256,
                width: 64,
                height: 32,
                va: 0x0020_0000,
            },
        )?;
        call(&mut eng, fermi2d_reg::PIXELS_FROM_MEMORY_DST_X0, 0)?;
        call(&mut eng, fermi2d_reg::PIXELS_FROM_MEMORY_DST_Y0, 0)?;
        call(&mut eng, fermi2d_reg::PIXELS_FROM_MEMORY_DST_WIDTH, 64)?;
        call(&mut eng, fermi2d_reg::PIXELS_FROM_MEMORY_DST_HEIGHT, 32)?;
        call(&mut eng, fermi2d_reg::PIXELS_FROM_MEMORY_DU_DX_INT, 1)?;
        call(&mut eng, fermi2d_reg::PIXELS_FROM_MEMORY_DV_DY_INT, 1)?;
        call(&mut eng, fermi2d_reg::PIXELS_FROM_MEMORY_SRC_X0_INT, 64)?;
        let op = call(&mut eng, fermi2d_reg::PIXELS_FROM_MEMORY_SRC_Y0_INT, 0)?
            .ok_or(MaxwellFrontError::InvalidEngineConfig("missing blit op"))?;
        assert_eq!(op.src.address.raw(), 0x0010_0000 + 64 * 4);
        assert_eq!(op.src.width, 64);
        assert_eq!(op.reads[0].len().get(), 256 * 31 + 64 * 4);
        assert_eq!(op.src_x0, 0);
        assert_eq!(
            op.src_rect,
            Fermi2dRect {
                x0: 0,
                y0: 0,
                x1: 64,
                y1: 32,
            }
        );
        assert_eq!(op.reads[0].gpu_va().raw(), 0x0010_0000 + 64 * 4);

        // When src.width != src_x1 (e.g. src.width = 129), alignment does not apply and pitch < row_bytes still fails.
        write_surface(
            &mut eng,
            fermi2d_reg::SRC_BASE,
            SurfaceSpec {
                format: 0xD5,
                linear: 1,
                block_size: 0,
                depth: 1,
                layer: 0,
                pitch: 256,
                width: 129,
                height: 32,
                va: 0x0010_0000,
            },
        )?;
        assert!(call(&mut eng, fermi2d_reg::PIXELS_FROM_MEMORY_SRC_Y0_INT, 0).is_err());
        Ok(())
    }

    #[test]
    fn send_sync_static_assert() {
        fn assert_send_sync<T: Send + Sync + 'static>() {}
        assert_send_sync::<Maxwell2dBlitOp>();
        assert_send_sync::<Fermi2dEngine>();
    }
}
