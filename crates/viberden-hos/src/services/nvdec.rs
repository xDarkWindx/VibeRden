//! Horizon OS NVDEC (`/dev/nvhost-nvdec`, `/dev/nvhost-nvdec1`) and VIC (`/dev/nvhost-vic`)
//! video decoder contract and pure Layer 1 VIC surface converter (`#![forbid(unsafe_code)]`).
//!
//! Defines the Layer 1/Layer 2 boundary trait [`NvdecVideoSink`] (defaulting to
//! [`FailClosedNvdecSink`] so unimplemented codecs never succeed silently) and the deterministic
//! integer BT.601 / BT.709 NV12 & YUV420 -> RGBA8 / BGRA8 conversion engine
//! ([`execute_vic_compose`]).

use std::fmt;

/// Maximum supported VIC surface width or height in pixels (explicit anti-OOM cap).
pub const MAX_VIC_SURFACE_DIM: u32 = 16_384;

/// NVDEC Host1x THI method word offsets (Tegra X1 `0xB0B0` / `0xB6B0`).
pub mod nvdec_method {
    /// Selects the active video codec (`NvdecCommon::VideoCodec`).
    pub const SET_APPLICATION_ID: u32 = 0x080;
    /// Triggers hardware frame decode execution.
    pub const EXECUTE: u32 = 0x0C0;
    /// Sets codec-specific control parameters.
    pub const SET_CONTROL_PARAMS: u32 = 0x100;
    /// Sets the 256-byte-aligned picture info buffer offset (`val << 8`).
    pub const SET_PICTURE_INFO_OFFSET: u32 = 0x101;
    /// Sets the 256-byte-aligned input bitstream buffer offset (`val << 8`).
    pub const SET_IN_BUF_BASE_OFFSET: u32 = 0x102;
    /// Sets the 256-byte-aligned primary output luma surface offset (`val << 8`).
    pub const SET_OUTPUT_SURFACE_LUMA_OFFSET: u32 = 0x10C;
    /// Sets the 256-byte-aligned primary output chroma surface offset (`val << 8`).
    pub const SET_OUTPUT_SURFACE_CHROMA_OFFSET: u32 = 0x11D;
}

/// VIC Host1x THI method word offsets (Tegra X1 `0xB0B6`, word offset = byte offset / 4).
pub mod vic_method {
    /// Triggers VIC compose / color-conversion execution (`0x300 / 4`).
    pub const EXECUTE: u32 = 0x0C0;
    /// Sets VIC control parameters (`0x704 / 4`).
    pub const SET_CONTROL_PARAMS: u32 = 0x1C1;
    /// Sets the 256-byte-aligned VIC `ConfigStruct` offset (`0x708 / 4`).
    pub const SET_CONFIG_STRUCT_OFFSET: u32 = 0x1C2;
    /// Sets the 256-byte-aligned output luma/RGBA surface offset (`0x720 / 4`).
    pub const SET_OUTPUT_SURFACE_LUMA_OFFSET: u32 = 0x1C8;
    /// Sets the 256-byte-aligned output chroma-U/UV surface offset (`0x724 / 4`).
    pub const SET_OUTPUT_SURFACE_CHROMA_U_OFFSET: u32 = 0x1C9;
    /// Sets the 256-byte-aligned output chroma-V surface offset (`0x728 / 4`).
    pub const SET_OUTPUT_SURFACE_CHROMA_V_OFFSET: u32 = 0x1CA;
}

/// Supported Tegra X1 NVDEC video codec identifiers.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, viberden_state::SaveState)]
pub enum NvdecCodecId {
    /// MPEG-4 Part 2 (`application_id = 0x1`).
    Mpeg4,
    /// H.264 / AVC (`application_id = 0x3`).
    H264,
    /// VP8 (`application_id = 0x5`).
    Vp8,
    /// H.265 / HEVC (`application_id = 0x7`).
    H265,
    /// VP9 (`application_id = 0x9`).
    Vp9,
}

impl NvdecCodecId {
    /// Decodes a Tegra NVDEC `SET_APPLICATION_ID` wire value into a [`NvdecCodecId`].
    #[must_use]
    pub const fn from_application_id(id: u32) -> Option<Self> {
        match id {
            0x1 => Some(Self::Mpeg4),
            0x3 => Some(Self::H264),
            0x5 => Some(Self::Vp8),
            0x7 => Some(Self::H265),
            0x9 => Some(Self::Vp9),
            _ => None,
        }
    }

    /// Returns the Tegra NVDEC wire `application_id` value.
    #[must_use]
    pub const fn as_application_id(self) -> u32 {
        match self {
            Self::Mpeg4 => 0x1,
            Self::H264 => 0x3,
            Self::Vp8 => 0x5,
            Self::H265 => 0x7,
            Self::Vp9 => 0x9,
        }
    }
}

/// Snapshot of NVDEC register state captured when `EXECUTE` is submitted.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, viberden_state::SaveState)]
pub struct NvdecDecodeRequest {
    /// Raw `SET_APPLICATION_ID` value supplied by the guest.
    pub application_id: u32,
    /// Decoded codec enum when `application_id` is recognized.
    pub codec: Option<NvdecCodecId>,
    /// Raw `SET_CONTROL_PARAMS` register value.
    pub control_params: u32,
    /// Byte address of the input bitstream (`raw << 8`).
    pub in_buf_offset: u64,
    /// Byte address of the codec picture-info struct (`raw << 8`).
    pub pic_info_offset: u64,
    /// Byte address of the output luma plane (`raw << 8`).
    pub luma_out_offset: u64,
    /// Byte address of the output chroma plane (`raw << 8`).
    pub chroma_out_offset: u64,
}

/// Decoded NV12/YUV420 frame returned by an [`NvdecVideoSink`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NvdecDecodedFrame {
    /// Frame width in pixels.
    pub width: u32,
    /// Frame height in pixels.
    pub height: u32,
    /// Decoded luma (Y) plane bytes.
    pub luma: Vec<u8>,
    /// Decoded chroma (UV interleaved or U+V planar) bytes.
    pub chroma: Vec<u8>,
}

/// Surface pixel layout supported by the pure Layer 1 VIC converter.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum VicSurfaceFormat {
    /// Semi-planar 4:2:0 (Y plane + interleaved UV plane).
    Nv12,
    /// Planar 4:2:0 (Y plane + U plane followed by V plane).
    Yuv420,
    /// Packed 32-bit `R8G8B8A8` (alpha = `0xFF`).
    Rgba8,
    /// Packed 32-bit `B8G8R8A8` (alpha = `0xFF`).
    Bgra8,
}

/// YUV-to-RGB color matrix standard for VIC composition.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum VicColorSpace {
    /// ITU-R BT.601 studio-swing matrix.
    Bt601,
    /// ITU-R BT.709 studio-swing matrix.
    Bt709,
}

/// Optional source crop rectangle in pixels for [`VicComposeOp`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct VicCropRect {
    /// Left X coordinate in pixels.
    pub x: u32,
    /// Top Y coordinate in pixels.
    pub y: u32,
    /// Cropped width in pixels (must be non-zero).
    pub width: u32,
    /// Cropped height in pixels (must be non-zero).
    pub height: u32,
}

/// Parameters for pure Layer 1 VIC surface color conversion ([`execute_vic_compose`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct VicComposeOp {
    /// Source YUV surface format (`Nv12` or `Yuv420`).
    pub src_format: VicSurfaceFormat,
    /// Destination RGB surface format (`Rgba8` or `Bgra8`).
    pub dst_format: VicSurfaceFormat,
    /// YUV color matrix (`Bt601` or `Bt709`).
    pub color_space: VicColorSpace,
    /// Full source surface width in pixels (non-zero, even, `<= MAX_VIC_SURFACE_DIM`).
    pub width: u32,
    /// Full source surface height in pixels (non-zero, even, `<= MAX_VIC_SURFACE_DIM`).
    pub height: u32,
    /// Source luma row stride in bytes (`>= width`).
    pub luma_stride: u32,
    /// Source chroma row stride in bytes (`>= width` for `Nv12`, `>= width / 2` for `Yuv420`).
    pub chroma_stride: u32,
    /// Optional source crop rectangle (output has `crop.width x crop.height` pixels).
    pub crop: Option<VicCropRect>,
}

/// Closed error enum for NVDEC decoding and VIC surface conversion.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NvdecError {
    /// Codec or `application_id` is not supported by the active sink.
    UnsupportedCodec(u32),
    /// Surface dimensions are zero or not even (required for 4:2:0 chroma subsampling).
    InvalidDimensions {
        /// Requested width in pixels.
        width: u32,
        /// Requested height in pixels.
        height: u32,
    },
    /// Surface dimensions exceed [`MAX_VIC_SURFACE_DIM`].
    DimensionLimitExceeded {
        /// Requested width in pixels.
        width: u32,
        /// Requested height in pixels.
        height: u32,
        /// Maximum allowed dimension.
        max: u32,
    },
    /// Source crop rectangle is empty or extends outside the source surface.
    InvalidCrop {
        /// Crop X origin.
        x: u32,
        /// Crop Y origin.
        y: u32,
        /// Crop width.
        width: u32,
        /// Crop height.
        height: u32,
    },
    /// Plane stride is smaller than the minimum row width.
    InvalidStride {
        /// Provided stride in bytes.
        stride: u32,
        /// Minimum valid stride in bytes.
        min_required: u32,
    },
    /// Input plane slice is shorter than required by dimensions and stride.
    BufferTooSmall {
        /// Required byte length.
        expected: usize,
        /// Provided byte length.
        actual: usize,
    },
    /// Source/destination surface format combination is not supported.
    UnsupportedSurfaceFormat {
        /// Requested source format.
        src: VicSurfaceFormat,
        /// Requested destination format.
        dst: VicSurfaceFormat,
    },
    /// Memory access or decoder execution failed.
    DecodeFailed,
}

impl fmt::Display for NvdecError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match *self {
            Self::UnsupportedCodec(id) => {
                write!(f, "unsupported NVDEC codec application_id {id:#x}")
            }
            Self::InvalidDimensions { width, height } => {
                write!(f, "invalid VIC 4:2:0 dimensions {width}x{height}")
            }
            Self::DimensionLimitExceeded { width, height, max } => {
                write!(f, "VIC dimensions {width}x{height} exceed limit {max}")
            }
            Self::InvalidCrop {
                x,
                y,
                width,
                height,
            } => write!(f, "invalid VIC crop rect ({x}, {y}, {width}x{height})"),
            Self::InvalidStride {
                stride,
                min_required,
            } => write!(f, "invalid VIC stride {stride} (minimum {min_required})"),
            Self::BufferTooSmall { expected, actual } => {
                write!(
                    f,
                    "VIC plane buffer too small: need {expected} bytes, got {actual}"
                )
            }
            Self::UnsupportedSurfaceFormat { src, dst } => {
                write!(f, "unsupported VIC format conversion {src:?} -> {dst:?}")
            }
            Self::DecodeFailed => write!(f, "NVDEC frame decode failed"),
        }
    }
}

impl std::error::Error for NvdecError {}

/// Pure Layer 1 memory access interface passed to [`NvdecVideoSink::decode_frame`].
pub trait NvdecMemoryAccess {
    /// Reads `dst.len()` bytes from device IOVA `iova`.
    ///
    /// # Errors
    /// Returns [`NvdecError::DecodeFailed`] if the address is unmapped or unreadable.
    fn read_bytes(&self, iova: u64, dst: &mut [u8]) -> Result<(), NvdecError>;

    /// Writes `src` to device IOVA `iova`.
    ///
    /// # Errors
    /// Returns [`NvdecError::DecodeFailed`] if the address is unmapped or unwritable.
    fn write_bytes(&mut self, iova: u64, src: &[u8]) -> Result<(), NvdecError>;
}

/// Fail-closed [`NvdecMemoryAccess`] implementation used when no backing memory is attached.
#[derive(Debug, Clone, Copy, Default)]
pub struct NullNvdecMemory;

impl NvdecMemoryAccess for NullNvdecMemory {
    fn read_bytes(&self, _iova: u64, _dst: &mut [u8]) -> Result<(), NvdecError> {
        Err(NvdecError::DecodeFailed)
    }

    fn write_bytes(&mut self, _iova: u64, _src: &[u8]) -> Result<(), NvdecError> {
        Err(NvdecError::DecodeFailed)
    }
}

/// Layer 1 contract for NVDEC video decoding backends.
///
/// Implementations in Layer 2/3 can attach hardware or software video decoders; the default
/// [`FailClosedNvdecSink`] always returns [`NvdecError::UnsupportedCodec`].
pub trait NvdecVideoSink: Send {
    /// Decodes a single frame described by `req`, reading bitstream/headers via `mem`.
    ///
    /// # Errors
    /// Returns an [`NvdecError`] if the codec is unsupported or decoding fails.
    fn decode_frame(
        &mut self,
        req: &NvdecDecodeRequest,
        mem: &mut dyn NvdecMemoryAccess,
    ) -> Result<NvdecDecodedFrame, NvdecError>;
}

/// Default fail-closed [`NvdecVideoSink`] that rejects every decode request explicitly.
#[derive(Debug, Clone, Copy, Default)]
pub struct FailClosedNvdecSink;

impl NvdecVideoSink for FailClosedNvdecSink {
    fn decode_frame(
        &mut self,
        req: &NvdecDecodeRequest,
        _mem: &mut dyn NvdecMemoryAccess,
    ) -> Result<NvdecDecodedFrame, NvdecError> {
        Err(NvdecError::UnsupportedCodec(req.application_id))
    }
}

/// Snapshot of VIC register state captured when `EXECUTE` is submitted.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct VicExecuteRequest {
    /// Raw `SET_CONTROL_PARAMS` register value.
    pub control_params: u32,
    /// Byte address of the VIC `ConfigStruct` (`raw << 8`).
    pub config_struct_offset: u64,
    /// Byte address of the output luma/RGBA surface (`raw << 8`).
    pub output_luma_offset: u64,
    /// Byte address of the output chroma-U/UV surface (`raw << 8`).
    pub output_chroma_u_offset: u64,
    /// Byte address of the output chroma-V surface (`raw << 8`).
    pub output_chroma_v_offset: u64,
}

/// Layer 1 contract for VIC surface composition backends.
///
/// Implementations in Layer 2/3 can attach a live VIC composer; the default
/// [`FailClosedVicSink`] always returns [`NvdecError::DecodeFailed`] so VIC `EXECUTE`
/// never silently succeeds without performing composition.
pub trait VicVideoSink: Send {
    /// Executes a VIC composition request described by `req` using `mem`.
    ///
    /// # Errors
    /// Returns an [`NvdecError`] if composition is unsupported or fails.
    fn execute_compose(
        &mut self,
        req: &VicExecuteRequest,
        mem: &mut dyn NvdecMemoryAccess,
    ) -> Result<(), NvdecError>;
}

/// Default fail-closed [`VicVideoSink`] that rejects every VIC `EXECUTE` request explicitly.
#[derive(Debug, Clone, Copy, Default)]
pub struct FailClosedVicSink;

impl VicVideoSink for FailClosedVicSink {
    fn execute_compose(
        &mut self,
        _req: &VicExecuteRequest,
        _mem: &mut dyn NvdecMemoryAccess,
    ) -> Result<(), NvdecError> {
        Err(NvdecError::DecodeFailed)
    }
}

/// Executes deterministic pure-integer VIC YUV-to-RGB conversion (`NV12` or `YUV420` -> `RGBA8`
/// or `BGRA8`, BT.601 or BT.709, with optional source crop).
///
/// # Errors
/// Fails closed with [`NvdecError`] on unsupported format pairs, zero/odd dimensions, dimensions
/// exceeding [`MAX_VIC_SURFACE_DIM`], out-of-bounds crop rectangles, insufficient strides, or
/// truncated input buffers.
pub fn execute_vic_compose(
    op: &VicComposeOp,
    luma: &[u8],
    chroma: &[u8],
) -> Result<Vec<u8>, NvdecError> {
    let is_nv12 = match op.src_format {
        VicSurfaceFormat::Nv12 => true,
        VicSurfaceFormat::Yuv420 => false,
        VicSurfaceFormat::Rgba8 | VicSurfaceFormat::Bgra8 => {
            return Err(NvdecError::UnsupportedSurfaceFormat {
                src: op.src_format,
                dst: op.dst_format,
            });
        }
    };
    let is_bgra = match op.dst_format {
        VicSurfaceFormat::Rgba8 => false,
        VicSurfaceFormat::Bgra8 => true,
        VicSurfaceFormat::Nv12 | VicSurfaceFormat::Yuv420 => {
            return Err(NvdecError::UnsupportedSurfaceFormat {
                src: op.src_format,
                dst: op.dst_format,
            });
        }
    };

    validate_vic_geometry(op, is_nv12)?;
    let (crop_x, crop_y, out_w, out_h) = validate_vic_crop(op)?;

    let height_us = usize::try_from(op.height).map_err(|_| NvdecError::DecodeFailed)?;
    let luma_stride_us = usize::try_from(op.luma_stride).map_err(|_| NvdecError::DecodeFailed)?;
    let chroma_stride_us =
        usize::try_from(op.chroma_stride).map_err(|_| NvdecError::DecodeFailed)?;

    let expected_luma =
        height_us
            .checked_mul(luma_stride_us)
            .ok_or(NvdecError::BufferTooSmall {
                expected: usize::MAX,
                actual: luma.len(),
            })?;
    if luma.len() < expected_luma {
        return Err(NvdecError::BufferTooSmall {
            expected: expected_luma,
            actual: luma.len(),
        });
    }

    let chroma_rows = height_us >> 1;
    let chroma_plane_bytes =
        chroma_rows
            .checked_mul(chroma_stride_us)
            .ok_or(NvdecError::BufferTooSmall {
                expected: usize::MAX,
                actual: chroma.len(),
            })?;
    let expected_chroma = if is_nv12 {
        chroma_plane_bytes
    } else {
        chroma_plane_bytes
            .checked_mul(2)
            .ok_or(NvdecError::BufferTooSmall {
                expected: usize::MAX,
                actual: chroma.len(),
            })?
    };
    if chroma.len() < expected_chroma {
        return Err(NvdecError::BufferTooSmall {
            expected: expected_chroma,
            actual: chroma.len(),
        });
    }

    let out_len = out_w
        .checked_mul(out_h)
        .and_then(|px| px.checked_mul(4))
        .ok_or(NvdecError::DimensionLimitExceeded {
            width: op.width,
            height: op.height,
            max: MAX_VIC_SURFACE_DIM,
        })?;
    let mut out = vec![0u8; out_len];

    for dy in 0..out_h {
        let sy = crop_y.saturating_add(dy);
        let luma_row = sy.saturating_mul(luma_stride_us);
        let chroma_row = (sy >> 1).saturating_mul(chroma_stride_us);
        let out_row = dy.saturating_mul(out_w).saturating_mul(4);
        for dx in 0..out_w {
            let sx = crop_x.saturating_add(dx);
            let y_val = luma.get(luma_row.saturating_add(sx)).copied().unwrap_or(16);
            let (u_val, v_val) = if is_nv12 {
                let pair = chroma_row.saturating_add(sx & !1);
                (
                    chroma.get(pair).copied().unwrap_or(128),
                    chroma.get(pair.saturating_add(1)).copied().unwrap_or(128),
                )
            } else {
                let c_idx = chroma_row.saturating_add(sx >> 1);
                (
                    chroma.get(c_idx).copied().unwrap_or(128),
                    chroma
                        .get(chroma_plane_bytes.saturating_add(c_idx))
                        .copied()
                        .unwrap_or(128),
                )
            };
            let [red, green, blue] = yuv_to_rgb(y_val, u_val, v_val, op.color_space);
            let dst_off = out_row.saturating_add(dx.saturating_mul(4));
            if let Some(px) = out.get_mut(dst_off..dst_off.saturating_add(4)) {
                if is_bgra {
                    px.copy_from_slice(&[blue, green, red, 0xFF]);
                } else {
                    px.copy_from_slice(&[red, green, blue, 0xFF]);
                }
            }
        }
    }

    Ok(out)
}

fn validate_vic_geometry(op: &VicComposeOp, is_nv12: bool) -> Result<(), NvdecError> {
    if op.width == 0 || op.height == 0 || (op.width & 1) != 0 || (op.height & 1) != 0 {
        return Err(NvdecError::InvalidDimensions {
            width: op.width,
            height: op.height,
        });
    }
    if op.width > MAX_VIC_SURFACE_DIM || op.height > MAX_VIC_SURFACE_DIM {
        return Err(NvdecError::DimensionLimitExceeded {
            width: op.width,
            height: op.height,
            max: MAX_VIC_SURFACE_DIM,
        });
    }
    if op.luma_stride < op.width {
        return Err(NvdecError::InvalidStride {
            stride: op.luma_stride,
            min_required: op.width,
        });
    }
    let min_chroma_stride = if is_nv12 { op.width } else { op.width >> 1 };
    if op.chroma_stride < min_chroma_stride {
        return Err(NvdecError::InvalidStride {
            stride: op.chroma_stride,
            min_required: min_chroma_stride,
        });
    }
    Ok(())
}

fn validate_vic_crop(op: &VicComposeOp) -> Result<(usize, usize, usize, usize), NvdecError> {
    let (x, y, w, h) = match op.crop {
        Some(c) => {
            if c.width == 0
                || c.height == 0
                || c.x.checked_add(c.width).is_none_or(|end| end > op.width)
                || c.y.checked_add(c.height).is_none_or(|end| end > op.height)
            {
                return Err(NvdecError::InvalidCrop {
                    x: c.x,
                    y: c.y,
                    width: c.width,
                    height: c.height,
                });
            }
            (c.x, c.y, c.width, c.height)
        }
        None => (0, 0, op.width, op.height),
    };
    let x_us = usize::try_from(x).map_err(|_| NvdecError::InvalidCrop {
        x,
        y,
        width: w,
        height: h,
    })?;
    let y_us = usize::try_from(y).map_err(|_| NvdecError::InvalidCrop {
        x,
        y,
        width: w,
        height: h,
    })?;
    let w_us = usize::try_from(w).map_err(|_| NvdecError::InvalidCrop {
        x,
        y,
        width: w,
        height: h,
    })?;
    let h_us = usize::try_from(h).map_err(|_| NvdecError::InvalidCrop {
        x,
        y,
        width: w,
        height: h,
    })?;
    Ok((x_us, y_us, w_us, h_us))
}

#[inline]
fn yuv_to_rgb(luma_y: u8, chroma_u: u8, chroma_v: u8, color_space: VicColorSpace) -> [u8; 3] {
    let c_val = i32::from(luma_y).saturating_sub(16);
    let d_val = i32::from(chroma_u).saturating_sub(128);
    let e_val = i32::from(chroma_v).saturating_sub(128);
    let (rv, gu, gv, bu) = match color_space {
        VicColorSpace::Bt601 => (409i32, 100i32, 208i32, 516i32),
        VicColorSpace::Bt709 => (459i32, 55i32, 136i32, 541i32),
    };
    let y_term = 298i32.saturating_mul(c_val).saturating_add(128);
    let red = clamp_u8(y_term.saturating_add(rv.saturating_mul(e_val)) >> 8);
    let green = clamp_u8(
        y_term
            .saturating_sub(gu.saturating_mul(d_val))
            .saturating_sub(gv.saturating_mul(e_val))
            >> 8,
    );
    let blue = clamp_u8(y_term.saturating_add(bu.saturating_mul(d_val)) >> 8);
    [red, green, blue]
}

#[inline]
fn clamp_u8(val: i32) -> u8 {
    u8::try_from(val.clamp(0, 255)).unwrap_or(0)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make_solid_nv12(
        width: u32,
        height: u32,
        luma_y: u8,
        chroma_u: u8,
        chroma_v: u8,
    ) -> (Vec<u8>, Vec<u8>) {
        let pixels = width.saturating_mul(height) as usize;
        let luma = vec![luma_y; pixels];
        let mut chroma = Vec::with_capacity(pixels >> 1);
        for _ in 0..(pixels >> 2) {
            chroma.push(chroma_u);
            chroma.push(chroma_v);
        }
        (luma, chroma)
    }

    fn make_solid_yuv420(
        width: u32,
        height: u32,
        luma_y: u8,
        chroma_u: u8,
        chroma_v: u8,
    ) -> (Vec<u8>, Vec<u8>) {
        let pixels = width.saturating_mul(height) as usize;
        let luma = vec![luma_y; pixels];
        let plane = (width >> 1).saturating_mul(height >> 1) as usize;
        let mut chroma = vec![chroma_u; plane];
        chroma.extend(std::iter::repeat_n(chroma_v, plane));
        (luma, chroma)
    }

    #[test]
    fn codec_id_roundtrip_and_unknown() {
        assert_eq!(
            NvdecCodecId::from_application_id(0x1),
            Some(NvdecCodecId::Mpeg4)
        );
        assert_eq!(
            NvdecCodecId::from_application_id(0x3),
            Some(NvdecCodecId::H264)
        );
        assert_eq!(
            NvdecCodecId::from_application_id(0x5),
            Some(NvdecCodecId::Vp8)
        );
        assert_eq!(
            NvdecCodecId::from_application_id(0x7),
            Some(NvdecCodecId::H265)
        );
        assert_eq!(
            NvdecCodecId::from_application_id(0x9),
            Some(NvdecCodecId::Vp9)
        );
        assert_eq!(NvdecCodecId::from_application_id(0x0), None);
        assert_eq!(NvdecCodecId::from_application_id(0xFF), None);

        assert_eq!(NvdecCodecId::Mpeg4.as_application_id(), 0x1);
        assert_eq!(NvdecCodecId::H264.as_application_id(), 0x3);
        assert_eq!(NvdecCodecId::Vp8.as_application_id(), 0x5);
        assert_eq!(NvdecCodecId::H265.as_application_id(), 0x7);
        assert_eq!(NvdecCodecId::Vp9.as_application_id(), 0x9);
    }

    #[test]
    fn fail_closed_sink_and_null_memory_reject_explicitly() {
        let mut sink = FailClosedNvdecSink;
        let mut mem = NullNvdecMemory;
        let mut scratch = [0u8; 4];
        assert_eq!(
            mem.read_bytes(0x1000, &mut scratch),
            Err(NvdecError::DecodeFailed)
        );
        assert_eq!(
            mem.write_bytes(0x1000, &scratch),
            Err(NvdecError::DecodeFailed)
        );

        let req = NvdecDecodeRequest {
            application_id: 0x3,
            codec: Some(NvdecCodecId::H264),
            ..NvdecDecodeRequest::default()
        };
        assert_eq!(
            sink.decode_frame(&req, &mut mem),
            Err(NvdecError::UnsupportedCodec(0x3))
        );

        let mut vic_sink = FailClosedVicSink;
        let vic_req = VicExecuteRequest::default();
        assert_eq!(
            vic_sink.execute_compose(&vic_req, &mut mem),
            Err(NvdecError::DecodeFailed)
        );
    }

    #[test]
    fn vic_nv12_to_rgba8_and_bgra8_bt601_primaries() {
        let cases = [
            // (Y, U, V, expected_rgba)
            (16u8, 128u8, 128u8, [0u8, 0, 0, 255]), // black
            (235, 128, 128, [255, 255, 255, 255]),  // white
            (81, 90, 240, [255, 0, 0, 255]),        // red
            (145, 54, 34, [0, 255, 1, 255]),        // green
            (41, 240, 110, [0, 0, 255, 255]),       // blue
        ];
        for (y, u, v, expected_rgba) in cases {
            let (luma, chroma) = make_solid_nv12(2, 2, y, u, v);
            let op_rgba = VicComposeOp {
                src_format: VicSurfaceFormat::Nv12,
                dst_format: VicSurfaceFormat::Rgba8,
                color_space: VicColorSpace::Bt601,
                width: 2,
                height: 2,
                luma_stride: 2,
                chroma_stride: 2,
                crop: None,
            };
            let rgba = execute_vic_compose(&op_rgba, &luma, &chroma).expect("bt601 nv12->rgba8");
            assert_eq!(rgba.len(), 16);
            assert_eq!(&rgba[0..4], &expected_rgba);
            assert_eq!(&rgba[12..16], &expected_rgba);

            let op_bgra = VicComposeOp {
                dst_format: VicSurfaceFormat::Bgra8,
                ..op_rgba
            };
            let bgra = execute_vic_compose(&op_bgra, &luma, &chroma).expect("bt601 nv12->bgra8");
            let expected_bgra = [
                expected_rgba[2],
                expected_rgba[1],
                expected_rgba[0],
                expected_rgba[3],
            ];
            assert_eq!(&bgra[0..4], &expected_bgra);
        }
    }

    #[test]
    fn vic_yuv420_to_rgba8_bt709_primaries_and_distinction_from_bt601() {
        // BT.709 red (Y=63, U=102, V=240)
        let (luma, chroma) = make_solid_yuv420(2, 2, 63, 102, 240);
        let op_709 = VicComposeOp {
            src_format: VicSurfaceFormat::Yuv420,
            dst_format: VicSurfaceFormat::Rgba8,
            color_space: VicColorSpace::Bt709,
            width: 2,
            height: 2,
            luma_stride: 2,
            chroma_stride: 1,
            crop: None,
        };
        let out_709 = execute_vic_compose(&op_709, &luma, &chroma).expect("bt709 yuv420->rgba8");
        assert_eq!(&out_709[0..4], &[255, 1, 0, 255]);

        // Same input under BT.601 produces a visibly different red channel (234 vs 255).
        let op_601 = VicComposeOp {
            color_space: VicColorSpace::Bt601,
            ..op_709
        };
        let out_601 = execute_vic_compose(&op_601, &luma, &chroma).expect("bt601 yuv420->rgba8");
        assert_ne!(&out_709[0..4], &out_601[0..4]);

        // BT.709 green (Y=173, U=42, V=26) and blue (Y=32, U=240, V=118)
        let (luma_g, chroma_g) = make_solid_yuv420(2, 2, 173, 42, 26);
        let out_g = execute_vic_compose(&op_709, &luma_g, &chroma_g).expect("bt709 green");
        assert_eq!(&out_g[0..4], &[0, 255, 1, 255]);

        let (luma_b, chroma_b) = make_solid_yuv420(2, 2, 32, 240, 118);
        let out_b = execute_vic_compose(&op_709, &luma_b, &chroma_b).expect("bt709 blue");
        assert_eq!(&out_b[0..4], &[1, 0, 255, 255]);
    }

    #[test]
    fn vic_compose_respects_stride_and_crop_quadrants() {
        // 4x4 surface with luma_stride = 6, chroma_stride = 6 (NV12)
        // Top-left 2x2 = black, top-right 2x2 = white, bottom-left 2x2 = red, bottom-right 2x2 = blue
        let mut luma = vec![0u8; 4 * 6];
        let mut chroma = vec![0u8; 2 * 6];
        for y in 0..4usize {
            for x in 0..4usize {
                luma[y * 6 + x] = match (y >= 2, x >= 2) {
                    (false, false) => 16,
                    (false, true) => 235,
                    (true, false) => 81,
                    (true, true) => 41,
                };
            }
        }
        // Row 0 of chroma (y=0..2): left=(128,128), right=(128,128)
        chroma[0] = 128;
        chroma[1] = 128;
        chroma[2] = 128;
        chroma[3] = 128;
        // Row 1 of chroma (y=2..4): left=(90,240 red), right=(240,110 blue)
        chroma[6] = 90;
        chroma[7] = 240;
        chroma[8] = 240;
        chroma[9] = 110;

        let op = VicComposeOp {
            src_format: VicSurfaceFormat::Nv12,
            dst_format: VicSurfaceFormat::Rgba8,
            color_space: VicColorSpace::Bt601,
            width: 4,
            height: 4,
            luma_stride: 6,
            chroma_stride: 6,
            crop: Some(VicCropRect {
                x: 1,
                y: 1,
                width: 2,
                height: 2,
            }),
        };
        let out = execute_vic_compose(&op, &luma, &chroma).expect("cropped compose");
        assert_eq!(out.len(), 16);
        assert_eq!(&out[0..4], &[0, 0, 0, 255]); // (1,1) black
        assert_eq!(&out[4..8], &[255, 255, 255, 255]); // (2,1) white
        assert_eq!(&out[8..12], &[255, 0, 0, 255]); // (1,2) red
        assert_eq!(&out[12..16], &[0, 0, 255, 255]); // (2,2) blue

        // Exact edge crop (x + width == op.width, y + height == op.height) must succeed
        let edge_crop = VicComposeOp {
            crop: Some(VicCropRect {
                x: 2,
                y: 2,
                width: 2,
                height: 2,
            }),
            ..op
        };
        let edge_out = execute_vic_compose(&edge_crop, &luma, &chroma).expect("edge crop");
        assert_eq!(edge_out.len(), 16);
        assert_eq!(&edge_out[0..4], &[0, 0, 255, 255]);

        // YUV420 4x2 with distinct left (red) and right (blue) chroma columns
        let yuv_luma = [81u8, 81, 41, 41, 81, 81, 41, 41];
        let yuv_chroma = [90u8, 240, 240, 110]; // U plane [90, 240], V plane [240, 110]
        let yuv_op = VicComposeOp {
            src_format: VicSurfaceFormat::Yuv420,
            dst_format: VicSurfaceFormat::Rgba8,
            color_space: VicColorSpace::Bt601,
            width: 4,
            height: 2,
            luma_stride: 4,
            chroma_stride: 2,
            crop: None,
        };
        let yuv_out = execute_vic_compose(&yuv_op, &yuv_luma, &yuv_chroma).expect("yuv420 4x2");
        assert_eq!(&yuv_out[0..4], &[255, 0, 0, 255]);
        assert_eq!(&yuv_out[8..12], &[0, 0, 255, 255]);

        // Exact MAX_VIC_SURFACE_DIM boundary on width and height must succeed
        let max_w_luma = vec![16u8; (MAX_VIC_SURFACE_DIM as usize).saturating_mul(2)];
        let max_w_chroma = vec![128u8; MAX_VIC_SURFACE_DIM as usize];
        let max_w_op = VicComposeOp {
            src_format: VicSurfaceFormat::Nv12,
            dst_format: VicSurfaceFormat::Rgba8,
            color_space: VicColorSpace::Bt601,
            width: MAX_VIC_SURFACE_DIM,
            height: 2,
            luma_stride: MAX_VIC_SURFACE_DIM,
            chroma_stride: MAX_VIC_SURFACE_DIM,
            crop: Some(VicCropRect {
                x: 0,
                y: 0,
                width: 2,
                height: 2,
            }),
        };
        assert!(execute_vic_compose(&max_w_op, &max_w_luma, &max_w_chroma).is_ok());
        let tall_max_op = VicComposeOp {
            width: 2,
            height: MAX_VIC_SURFACE_DIM,
            luma_stride: 2,
            chroma_stride: 2,
            ..max_w_op
        };
        assert!(execute_vic_compose(&tall_max_op, &max_w_luma, &max_w_chroma).is_ok());
    }

    #[test]
    fn vic_compose_rejects_invalid_geometry_and_formats() {
        let base = VicComposeOp {
            src_format: VicSurfaceFormat::Nv12,
            dst_format: VicSurfaceFormat::Rgba8,
            color_space: VicColorSpace::Bt601,
            width: 4,
            height: 4,
            luma_stride: 4,
            chroma_stride: 4,
            crop: None,
        };
        let luma = vec![16u8; 16];
        let chroma = vec![128u8; 8];

        // Unsupported format pairs
        assert_eq!(
            execute_vic_compose(
                &VicComposeOp {
                    src_format: VicSurfaceFormat::Rgba8,
                    ..base
                },
                &luma,
                &chroma,
            ),
            Err(NvdecError::UnsupportedSurfaceFormat {
                src: VicSurfaceFormat::Rgba8,
                dst: VicSurfaceFormat::Rgba8,
            })
        );
        assert_eq!(
            execute_vic_compose(
                &VicComposeOp {
                    dst_format: VicSurfaceFormat::Nv12,
                    ..base
                },
                &luma,
                &chroma,
            ),
            Err(NvdecError::UnsupportedSurfaceFormat {
                src: VicSurfaceFormat::Nv12,
                dst: VicSurfaceFormat::Nv12,
            })
        );

        // Zero and odd dimensions
        for (w, h) in [(0, 4), (4, 0), (3, 4), (4, 3)] {
            assert_eq!(
                execute_vic_compose(
                    &VicComposeOp {
                        width: w,
                        height: h,
                        ..base
                    },
                    &luma,
                    &chroma,
                ),
                Err(NvdecError::InvalidDimensions {
                    width: w,
                    height: h,
                })
            );
        }

        // Dimension cap (> MAX_VIC_SURFACE_DIM)
        assert_eq!(
            execute_vic_compose(
                &VicComposeOp {
                    width: MAX_VIC_SURFACE_DIM + 2,
                    height: 2,
                    luma_stride: MAX_VIC_SURFACE_DIM + 2,
                    chroma_stride: MAX_VIC_SURFACE_DIM + 2,
                    ..base
                },
                &luma,
                &chroma,
            ),
            Err(NvdecError::DimensionLimitExceeded {
                width: MAX_VIC_SURFACE_DIM + 2,
                height: 2,
                max: MAX_VIC_SURFACE_DIM,
            })
        );
        assert_eq!(
            execute_vic_compose(
                &VicComposeOp {
                    width: 2,
                    height: MAX_VIC_SURFACE_DIM + 2,
                    luma_stride: 2,
                    chroma_stride: 2,
                    ..base
                },
                &luma,
                &chroma,
            ),
            Err(NvdecError::DimensionLimitExceeded {
                width: 2,
                height: MAX_VIC_SURFACE_DIM + 2,
                max: MAX_VIC_SURFACE_DIM,
            })
        );

        // Strides too small (NV12 and YUV420)
        assert_eq!(
            execute_vic_compose(
                &VicComposeOp {
                    luma_stride: 3,
                    ..base
                },
                &luma,
                &chroma,
            ),
            Err(NvdecError::InvalidStride {
                stride: 3,
                min_required: 4,
            })
        );
        assert_eq!(
            execute_vic_compose(
                &VicComposeOp {
                    chroma_stride: 3,
                    ..base
                },
                &luma,
                &chroma,
            ),
            Err(NvdecError::InvalidStride {
                stride: 3,
                min_required: 4,
            })
        );
        assert_eq!(
            execute_vic_compose(
                &VicComposeOp {
                    src_format: VicSurfaceFormat::Yuv420,
                    chroma_stride: 1,
                    ..base
                },
                &luma,
                &chroma,
            ),
            Err(NvdecError::InvalidStride {
                stride: 1,
                min_required: 2,
            })
        );
    }

    #[test]
    fn vic_compose_rejects_invalid_crops_and_buffers() {
        let base = VicComposeOp {
            src_format: VicSurfaceFormat::Nv12,
            dst_format: VicSurfaceFormat::Rgba8,
            color_space: VicColorSpace::Bt601,
            width: 4,
            height: 4,
            luma_stride: 4,
            chroma_stride: 4,
            crop: None,
        };
        let luma = vec![16u8; 16];
        let chroma = vec![128u8; 8];

        // Invalid crops (zero, out of bounds, u32 overflow)
        for crop in [
            VicCropRect {
                x: 0,
                y: 0,
                width: 0,
                height: 2,
            },
            VicCropRect {
                x: 0,
                y: 0,
                width: 2,
                height: 0,
            },
            VicCropRect {
                x: 3,
                y: 0,
                width: 2,
                height: 2,
            },
            VicCropRect {
                x: 0,
                y: 3,
                width: 2,
                height: 2,
            },
            VicCropRect {
                x: u32::MAX,
                y: 0,
                width: 1,
                height: 1,
            },
        ] {
            assert_eq!(
                execute_vic_compose(
                    &VicComposeOp {
                        crop: Some(crop),
                        ..base
                    },
                    &luma,
                    &chroma,
                ),
                Err(NvdecError::InvalidCrop {
                    x: crop.x,
                    y: crop.y,
                    width: crop.width,
                    height: crop.height,
                })
            );
        }

        // Truncated buffers
        assert_eq!(
            execute_vic_compose(&base, &luma[..15], &chroma),
            Err(NvdecError::BufferTooSmall {
                expected: 16,
                actual: 15,
            })
        );
        assert_eq!(
            execute_vic_compose(&base, &luma, &chroma[..7]),
            Err(NvdecError::BufferTooSmall {
                expected: 8,
                actual: 7,
            })
        );
        assert_eq!(
            execute_vic_compose(
                &VicComposeOp {
                    src_format: VicSurfaceFormat::Yuv420,
                    chroma_stride: 2,
                    ..base
                },
                &luma,
                &chroma[..7],
            ),
            Err(NvdecError::BufferTooSmall {
                expected: 8,
                actual: 7,
            })
        );
    }

    #[test]
    fn error_display_is_non_empty() {
        let errs = [
            NvdecError::UnsupportedCodec(0x7),
            NvdecError::InvalidDimensions {
                width: 3,
                height: 2,
            },
            NvdecError::DimensionLimitExceeded {
                width: 8192,
                height: 2,
                max: MAX_VIC_SURFACE_DIM,
            },
            NvdecError::InvalidCrop {
                x: 1,
                y: 1,
                width: 4,
                height: 4,
            },
            NvdecError::InvalidStride {
                stride: 1,
                min_required: 2,
            },
            NvdecError::BufferTooSmall {
                expected: 16,
                actual: 4,
            },
            NvdecError::UnsupportedSurfaceFormat {
                src: VicSurfaceFormat::Rgba8,
                dst: VicSurfaceFormat::Nv12,
            },
            NvdecError::DecodeFailed,
        ];
        for err in errs {
            assert_ne!(err.to_string(), "");
        }
    }
}
