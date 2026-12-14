//! Maxwell 3D (`0xB197`) render-target format table (`RenderTargetFormat`).
//!
//! Sources:
//! - Primary: `Vibeden/src/video_core/gpu.h:38-95` (`RenderTargetFormat`).
//! - Independent hardware references: `NVIDIA/open-gpu-doc/classes/3d/clb197.h`, `deko3d`.

/// Format aspect classification shared across Maxwell RT, Zeta, and TIC formats.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum MaxwellFormatAspect {
    /// Color channels (R/G/B/A).
    Color,
    /// Depth-only channel.
    Depth,
    /// Stencil-only channel.
    Stencil,
    /// Combined depth and stencil channels.
    DepthStencil,
}

impl MaxwellFormatAspect {
    /// Returns `true` when this aspect carries a depth channel.
    #[must_use]
    pub const fn has_depth(self) -> bool {
        matches!(self, Self::Depth | Self::DepthStencil)
    }

    /// Returns `true` when this aspect carries a stencil channel.
    #[must_use]
    pub const fn has_stencil(self) -> bool {
        matches!(self, Self::Stencil | Self::DepthStencil)
    }
}

/// Canonical Layer 1 guest hardware format metadata shared across Maxwell RT, Zeta, and TIC formats.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct MaxwellFormatInfo {
    /// Compression block width in texels (`1` for uncompressed, `4` for BC/ASTC 4x4).
    pub block_w: u8,
    /// Compression block height in texels (`1` for uncompressed, `4` for BC/ASTC 4x4).
    pub block_h: u8,
    /// Memory footprint of a single block (or single pixel when uncompressed) in bytes.
    pub bytes_per_block: u32,
    /// Format aspect classification (color, depth, stencil, depth+stencil).
    pub aspect: MaxwellFormatAspect,
    /// Whether the format uses sRGB transfer encoding.
    pub is_srgb: bool,
    /// Whether the format is block-compressed (`block_w > 1 || block_h > 1`).
    pub is_compressed: bool,
    /// Active channel count (`1..=4`).
    pub channel_count: u8,
}

/// Numeric interpretation class of a Maxwell 3D color render-target format.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum RenderTargetNumericClass {
    /// IEEE-754 floating-point components (`*_FLOAT`).
    Float,
    /// Unsigned normalized integer components (`*_UNORM`).
    Unorm,
    /// Signed normalized integer components (`*_SNORM`).
    Snorm,
    /// sRGB nonlinear unsigned normalized components (`*_SRGB`).
    Srgb,
    /// Unnormalized unsigned integer components (`*_UINT`).
    Uint,
    /// Unnormalized signed integer components (`*_SINT`).
    Sint,
}

impl RenderTargetNumericClass {
    /// Returns `true` for unnormalized integer render targets (`Uint` or `Sint`).
    #[must_use]
    pub const fn is_integer(self) -> bool {
        matches!(self, Self::Uint | Self::Sint)
    }

    /// Returns `true` for signed unnormalized integer render targets (`Sint`).
    #[must_use]
    pub const fn is_signed_integer(self) -> bool {
        matches!(self, Self::Sint)
    }
}

/// Decoded hardware metadata for a [`MaxwellRtFormat`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct MaxwellRtFormatInfo {
    /// Raw Maxwell 3D `RenderTargetFormat` code (`0xC0..=0xFA`).
    pub raw: u32,
    /// Pixel footprint in bytes (`1`, `2`, `4`, `8`, or `16`).
    pub bytes_per_pixel: u32,
    /// Numeric interpretation class.
    pub numeric: RenderTargetNumericClass,
    /// Active RGBA channel bitmask (`bit 0 = R`, `1 = G`, `2 = B`, `3 = A`).
    pub channel_mask: u8,
    /// Whether the format carries an ignored `X` alpha channel (`X8*`, `X1*`, `*X16*`, `*X32*`).
    pub has_ignored_alpha: bool,
}

/// Complete table of valid Maxwell 3D `RenderTargetFormat` codes (`0xC0..=0xFA`).
#[repr(u32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum MaxwellRtFormat {
    /// `0xC0`: 16-byte `R32G32B32A32_FLOAT`.
    R32G32B32A32Float = 0xC0,
    /// `0xC1`: 16-byte `R32G32B32A32_SINT`.
    R32G32B32A32Sint = 0xC1,
    /// `0xC2`: 16-byte `R32G32B32A32_UINT`.
    R32G32B32A32Uint = 0xC2,
    /// `0xC3`: 16-byte `R32G32B32X32_FLOAT`.
    R32G32B32X32Float = 0xC3,
    /// `0xC4`: 16-byte `R32G32B32X32_SINT`.
    R32G32B32X32Sint = 0xC4,
    /// `0xC5`: 16-byte `R32G32B32X32_UINT`.
    R32G32B32X32Uint = 0xC5,
    /// `0xC6`: 8-byte `R16G16B16A16_UNORM`.
    R16G16B16A16Unorm = 0xC6,
    /// `0xC7`: 8-byte `R16G16B16A16_SNORM`.
    R16G16B16A16Snorm = 0xC7,
    /// `0xC8`: 8-byte `R16G16B16A16_SINT`.
    R16G16B16A16Sint = 0xC8,
    /// `0xC9`: 8-byte `R16G16B16A16_UINT`.
    R16G16B16A16Uint = 0xC9,
    /// `0xCA`: 8-byte `R16G16B16A16_FLOAT`.
    R16G16B16A16Float = 0xCA,
    /// `0xCB`: 8-byte `R32G32_FLOAT`.
    R32G32Float = 0xCB,
    /// `0xCC`: 8-byte `R32G32_SINT`.
    R32G32Sint = 0xCC,
    /// `0xCD`: 8-byte `R32G32_UINT`.
    R32G32Uint = 0xCD,
    /// `0xCE`: 8-byte `R16G16B16X16_FLOAT`.
    R16G16B16X16Float = 0xCE,
    /// `0xCF`: 4-byte `A8R8G8B8_UNORM` (`B8G8R8A8_UNORM`).
    A8R8G8B8Unorm = 0xCF,
    /// `0xD0`: 4-byte `A8R8G8B8_SRGB` (`B8G8R8A8_SRGB`).
    A8R8G8B8Srgb = 0xD0,
    /// `0xD1`: 4-byte `A2B10G10R10_UNORM`.
    A2B10G10R10Unorm = 0xD1,
    /// `0xD2`: 4-byte `A2B10G10R10_UINT`.
    A2B10G10R10Uint = 0xD2,
    /// `0xD5`: 4-byte `A8B8G8R8_UNORM` (`R8G8B8A8_UNORM`).
    A8B8G8R8Unorm = 0xD5,
    /// `0xD6`: 4-byte `A8B8G8R8_SRGB` (`R8G8B8A8_SRGB`).
    A8B8G8R8Srgb = 0xD6,
    /// `0xD7`: 4-byte `A8B8G8R8_SNORM` (`R8G8B8A8_SNORM`).
    A8B8G8R8Snorm = 0xD7,
    /// `0xD8`: 4-byte `A8B8G8R8_SINT` (`R8G8B8A8_SINT`).
    A8B8G8R8Sint = 0xD8,
    /// `0xD9`: 4-byte `A8B8G8R8_UINT` (`R8G8B8A8_UINT`).
    A8B8G8R8Uint = 0xD9,
    /// `0xDA`: 4-byte `R16G16_UNORM`.
    R16G16Unorm = 0xDA,
    /// `0xDB`: 4-byte `R16G16_SNORM`.
    R16G16Snorm = 0xDB,
    /// `0xDC`: 4-byte `R16G16_SINT`.
    R16G16Sint = 0xDC,
    /// `0xDD`: 4-byte `R16G16_UINT`.
    R16G16Uint = 0xDD,
    /// `0xDE`: 4-byte `R16G16_FLOAT`.
    R16G16Float = 0xDE,
    /// `0xDF`: 4-byte `A2R10G10B10_UNORM`.
    A2R10G10B10Unorm = 0xDF,
    /// `0xE0`: 4-byte `B10G11R11_FLOAT`.
    B10G11R11Float = 0xE0,
    /// `0xE3`: 4-byte `R32_SINT`.
    R32Sint = 0xE3,
    /// `0xE4`: 4-byte `R32_UINT`.
    R32Uint = 0xE4,
    /// `0xE5`: 4-byte `R32_FLOAT`.
    R32Float = 0xE5,
    /// `0xE6`: 4-byte `X8R8G8B8_UNORM`.
    X8R8G8B8Unorm = 0xE6,
    /// `0xE7`: 4-byte `X8R8G8B8_SRGB`.
    X8R8G8B8Srgb = 0xE7,
    /// `0xE8`: 2-byte `R5G6B5_UNORM`.
    R5G6B5Unorm = 0xE8,
    /// `0xE9`: 2-byte `A1R5G5B5_UNORM`.
    A1R5G5B5Unorm = 0xE9,
    /// `0xEA`: 2-byte `R8G8_UNORM`.
    R8G8Unorm = 0xEA,
    /// `0xEB`: 2-byte `R8G8_SNORM`.
    R8G8Snorm = 0xEB,
    /// `0xEC`: 2-byte `R8G8_SINT`.
    R8G8Sint = 0xEC,
    /// `0xED`: 2-byte `R8G8_UINT`.
    R8G8Uint = 0xED,
    /// `0xEE`: 2-byte `R16_UNORM`.
    R16Unorm = 0xEE,
    /// `0xEF`: 2-byte `R16_SNORM`.
    R16Snorm = 0xEF,
    /// `0xF0`: 2-byte `R16_SINT`.
    R16Sint = 0xF0,
    /// `0xF1`: 2-byte `R16_UINT`.
    R16Uint = 0xF1,
    /// `0xF2`: 2-byte `R16_FLOAT`.
    R16Float = 0xF2,
    /// `0xF3`: 1-byte `R8_UNORM`.
    R8Unorm = 0xF3,
    /// `0xF4`: 1-byte `R8_SNORM`.
    R8Snorm = 0xF4,
    /// `0xF5`: 1-byte `R8_SINT`.
    R8Sint = 0xF5,
    /// `0xF6`: 1-byte `R8_UINT`.
    R8Uint = 0xF6,
    /// `0xF8`: 2-byte `X1R5G5B5_UNORM`.
    X1R5G5B5Unorm = 0xF8,
    /// `0xF9`: 4-byte `X8B8G8R8_UNORM`.
    X8B8G8R8Unorm = 0xF9,
    /// `0xFA`: 4-byte `X8B8G8R8_SRGB`.
    X8B8G8R8Srgb = 0xFA,
}

/// All 54 valid [`MaxwellRtFormat`] variants in ascending raw code order.
pub const ALL_MAXWELL_RT_FORMATS: [MaxwellRtFormat; 54] = [
    MaxwellRtFormat::R32G32B32A32Float,
    MaxwellRtFormat::R32G32B32A32Sint,
    MaxwellRtFormat::R32G32B32A32Uint,
    MaxwellRtFormat::R32G32B32X32Float,
    MaxwellRtFormat::R32G32B32X32Sint,
    MaxwellRtFormat::R32G32B32X32Uint,
    MaxwellRtFormat::R16G16B16A16Unorm,
    MaxwellRtFormat::R16G16B16A16Snorm,
    MaxwellRtFormat::R16G16B16A16Sint,
    MaxwellRtFormat::R16G16B16A16Uint,
    MaxwellRtFormat::R16G16B16A16Float,
    MaxwellRtFormat::R32G32Float,
    MaxwellRtFormat::R32G32Sint,
    MaxwellRtFormat::R32G32Uint,
    MaxwellRtFormat::R16G16B16X16Float,
    MaxwellRtFormat::A8R8G8B8Unorm,
    MaxwellRtFormat::A8R8G8B8Srgb,
    MaxwellRtFormat::A2B10G10R10Unorm,
    MaxwellRtFormat::A2B10G10R10Uint,
    MaxwellRtFormat::A8B8G8R8Unorm,
    MaxwellRtFormat::A8B8G8R8Srgb,
    MaxwellRtFormat::A8B8G8R8Snorm,
    MaxwellRtFormat::A8B8G8R8Sint,
    MaxwellRtFormat::A8B8G8R8Uint,
    MaxwellRtFormat::R16G16Unorm,
    MaxwellRtFormat::R16G16Snorm,
    MaxwellRtFormat::R16G16Sint,
    MaxwellRtFormat::R16G16Uint,
    MaxwellRtFormat::R16G16Float,
    MaxwellRtFormat::A2R10G10B10Unorm,
    MaxwellRtFormat::B10G11R11Float,
    MaxwellRtFormat::R32Sint,
    MaxwellRtFormat::R32Uint,
    MaxwellRtFormat::R32Float,
    MaxwellRtFormat::X8R8G8B8Unorm,
    MaxwellRtFormat::X8R8G8B8Srgb,
    MaxwellRtFormat::R5G6B5Unorm,
    MaxwellRtFormat::A1R5G5B5Unorm,
    MaxwellRtFormat::R8G8Unorm,
    MaxwellRtFormat::R8G8Snorm,
    MaxwellRtFormat::R8G8Sint,
    MaxwellRtFormat::R8G8Uint,
    MaxwellRtFormat::R16Unorm,
    MaxwellRtFormat::R16Snorm,
    MaxwellRtFormat::R16Sint,
    MaxwellRtFormat::R16Uint,
    MaxwellRtFormat::R16Float,
    MaxwellRtFormat::R8Unorm,
    MaxwellRtFormat::R8Snorm,
    MaxwellRtFormat::R8Sint,
    MaxwellRtFormat::R8Uint,
    MaxwellRtFormat::X1R5G5B5Unorm,
    MaxwellRtFormat::X8B8G8R8Unorm,
    MaxwellRtFormat::X8B8G8R8Srgb,
];

impl MaxwellRtFormat {
    /// Decodes a raw Maxwell 3D `RenderTargetFormat` code, returning `None` on unsupported gaps.
    #[must_use]
    pub const fn from_raw(raw: u32) -> Option<Self> {
        match raw {
            0xC0 => Some(Self::R32G32B32A32Float),
            0xC1 => Some(Self::R32G32B32A32Sint),
            0xC2 => Some(Self::R32G32B32A32Uint),
            0xC3 => Some(Self::R32G32B32X32Float),
            0xC4 => Some(Self::R32G32B32X32Sint),
            0xC5 => Some(Self::R32G32B32X32Uint),
            0xC6 => Some(Self::R16G16B16A16Unorm),
            0xC7 => Some(Self::R16G16B16A16Snorm),
            0xC8 => Some(Self::R16G16B16A16Sint),
            0xC9 => Some(Self::R16G16B16A16Uint),
            0xCA => Some(Self::R16G16B16A16Float),
            0xCB => Some(Self::R32G32Float),
            0xCC => Some(Self::R32G32Sint),
            0xCD => Some(Self::R32G32Uint),
            0xCE => Some(Self::R16G16B16X16Float),
            0xCF => Some(Self::A8R8G8B8Unorm),
            0xD0 => Some(Self::A8R8G8B8Srgb),
            0xD1 => Some(Self::A2B10G10R10Unorm),
            0xD2 => Some(Self::A2B10G10R10Uint),
            0xD5 => Some(Self::A8B8G8R8Unorm),
            0xD6 => Some(Self::A8B8G8R8Srgb),
            0xD7 => Some(Self::A8B8G8R8Snorm),
            0xD8 => Some(Self::A8B8G8R8Sint),
            0xD9 => Some(Self::A8B8G8R8Uint),
            0xDA => Some(Self::R16G16Unorm),
            0xDB => Some(Self::R16G16Snorm),
            0xDC => Some(Self::R16G16Sint),
            0xDD => Some(Self::R16G16Uint),
            0xDE => Some(Self::R16G16Float),
            0xDF => Some(Self::A2R10G10B10Unorm),
            0xE0 => Some(Self::B10G11R11Float),
            0xE3 => Some(Self::R32Sint),
            0xE4 => Some(Self::R32Uint),
            0xE5 => Some(Self::R32Float),
            0xE6 => Some(Self::X8R8G8B8Unorm),
            0xE7 => Some(Self::X8R8G8B8Srgb),
            0xE8 => Some(Self::R5G6B5Unorm),
            0xE9 => Some(Self::A1R5G5B5Unorm),
            0xEA => Some(Self::R8G8Unorm),
            0xEB => Some(Self::R8G8Snorm),
            0xEC => Some(Self::R8G8Sint),
            0xED => Some(Self::R8G8Uint),
            0xEE => Some(Self::R16Unorm),
            0xEF => Some(Self::R16Snorm),
            0xF0 => Some(Self::R16Sint),
            0xF1 => Some(Self::R16Uint),
            0xF2 => Some(Self::R16Float),
            0xF3 => Some(Self::R8Unorm),
            0xF4 => Some(Self::R8Snorm),
            0xF5 => Some(Self::R8Sint),
            0xF6 => Some(Self::R8Uint),
            0xF8 => Some(Self::X1R5G5B5Unorm),
            0xF9 => Some(Self::X8B8G8R8Unorm),
            0xFA => Some(Self::X8B8G8R8Srgb),
            _ => None,
        }
    }

    /// Returns the raw Maxwell 3D `RenderTargetFormat` code.
    #[must_use]
    pub const fn raw(self) -> u32 {
        self as u32
    }

    /// Returns the bytes-per-pixel footprint (`1`, `2`, `4`, `8`, or `16`).
    #[must_use]
    pub const fn bytes_per_pixel(self) -> u32 {
        match self {
            Self::R32G32B32A32Float
            | Self::R32G32B32A32Sint
            | Self::R32G32B32A32Uint
            | Self::R32G32B32X32Float
            | Self::R32G32B32X32Sint
            | Self::R32G32B32X32Uint => 16,
            Self::R16G16B16A16Unorm
            | Self::R16G16B16A16Snorm
            | Self::R16G16B16A16Sint
            | Self::R16G16B16A16Uint
            | Self::R16G16B16A16Float
            | Self::R32G32Float
            | Self::R32G32Sint
            | Self::R32G32Uint
            | Self::R16G16B16X16Float => 8,
            Self::A8R8G8B8Unorm
            | Self::A8R8G8B8Srgb
            | Self::A2B10G10R10Unorm
            | Self::A2B10G10R10Uint
            | Self::A8B8G8R8Unorm
            | Self::A8B8G8R8Srgb
            | Self::A8B8G8R8Snorm
            | Self::A8B8G8R8Sint
            | Self::A8B8G8R8Uint
            | Self::R16G16Unorm
            | Self::R16G16Snorm
            | Self::R16G16Sint
            | Self::R16G16Uint
            | Self::R16G16Float
            | Self::A2R10G10B10Unorm
            | Self::B10G11R11Float
            | Self::R32Sint
            | Self::R32Uint
            | Self::R32Float
            | Self::X8R8G8B8Unorm
            | Self::X8R8G8B8Srgb
            | Self::X8B8G8R8Unorm
            | Self::X8B8G8R8Srgb => 4,
            Self::R5G6B5Unorm
            | Self::A1R5G5B5Unorm
            | Self::R8G8Unorm
            | Self::R8G8Snorm
            | Self::R8G8Sint
            | Self::R8G8Uint
            | Self::R16Unorm
            | Self::R16Snorm
            | Self::R16Sint
            | Self::R16Uint
            | Self::R16Float
            | Self::X1R5G5B5Unorm => 2,
            Self::R8Unorm | Self::R8Snorm | Self::R8Sint | Self::R8Uint => 1,
        }
    }

    /// Returns the numeric interpretation class.
    #[must_use]
    pub const fn numeric(self) -> RenderTargetNumericClass {
        match self {
            Self::R32G32B32A32Float
            | Self::R32G32B32X32Float
            | Self::R16G16B16A16Float
            | Self::R32G32Float
            | Self::R16G16B16X16Float
            | Self::R16G16Float
            | Self::B10G11R11Float
            | Self::R32Float
            | Self::R16Float => RenderTargetNumericClass::Float,
            Self::R16G16B16A16Unorm
            | Self::A8R8G8B8Unorm
            | Self::A2B10G10R10Unorm
            | Self::A8B8G8R8Unorm
            | Self::R16G16Unorm
            | Self::A2R10G10B10Unorm
            | Self::X8R8G8B8Unorm
            | Self::R5G6B5Unorm
            | Self::A1R5G5B5Unorm
            | Self::R8G8Unorm
            | Self::R16Unorm
            | Self::R8Unorm
            | Self::X1R5G5B5Unorm
            | Self::X8B8G8R8Unorm => RenderTargetNumericClass::Unorm,
            Self::R16G16B16A16Snorm
            | Self::A8B8G8R8Snorm
            | Self::R16G16Snorm
            | Self::R8G8Snorm
            | Self::R16Snorm
            | Self::R8Snorm => RenderTargetNumericClass::Snorm,
            Self::A8R8G8B8Srgb | Self::A8B8G8R8Srgb | Self::X8R8G8B8Srgb | Self::X8B8G8R8Srgb => {
                RenderTargetNumericClass::Srgb
            }
            Self::R32G32B32A32Uint
            | Self::R32G32B32X32Uint
            | Self::R16G16B16A16Uint
            | Self::R32G32Uint
            | Self::A2B10G10R10Uint
            | Self::A8B8G8R8Uint
            | Self::R16G16Uint
            | Self::R32Uint
            | Self::R8G8Uint
            | Self::R16Uint
            | Self::R8Uint => RenderTargetNumericClass::Uint,
            Self::R32G32B32A32Sint
            | Self::R32G32B32X32Sint
            | Self::R16G16B16A16Sint
            | Self::R32G32Sint
            | Self::A8B8G8R8Sint
            | Self::R16G16Sint
            | Self::R32Sint
            | Self::R8G8Sint
            | Self::R16Sint
            | Self::R8Sint => RenderTargetNumericClass::Sint,
        }
    }

    /// Returns the active RGBA channel bitmask (`0b0001`, `0b0011`, `0b0111`, or `0b1111`).
    #[must_use]
    pub const fn channel_mask(self) -> u8 {
        match self {
            Self::R32Sint
            | Self::R32Uint
            | Self::R32Float
            | Self::R16Unorm
            | Self::R16Snorm
            | Self::R16Sint
            | Self::R16Uint
            | Self::R16Float
            | Self::R8Unorm
            | Self::R8Snorm
            | Self::R8Sint
            | Self::R8Uint => 0b0001,
            Self::R32G32Float
            | Self::R32G32Sint
            | Self::R32G32Uint
            | Self::R16G16Unorm
            | Self::R16G16Snorm
            | Self::R16G16Sint
            | Self::R16G16Uint
            | Self::R16G16Float
            | Self::R8G8Unorm
            | Self::R8G8Snorm
            | Self::R8G8Sint
            | Self::R8G8Uint => 0b0011,
            Self::R32G32B32X32Float
            | Self::R32G32B32X32Sint
            | Self::R32G32B32X32Uint
            | Self::R16G16B16X16Float
            | Self::B10G11R11Float
            | Self::X8R8G8B8Unorm
            | Self::X8R8G8B8Srgb
            | Self::R5G6B5Unorm
            | Self::X1R5G5B5Unorm
            | Self::X8B8G8R8Unorm
            | Self::X8B8G8R8Srgb => 0b0111,
            Self::R32G32B32A32Float
            | Self::R32G32B32A32Sint
            | Self::R32G32B32A32Uint
            | Self::R16G16B16A16Unorm
            | Self::R16G16B16A16Snorm
            | Self::R16G16B16A16Sint
            | Self::R16G16B16A16Uint
            | Self::R16G16B16A16Float
            | Self::A8R8G8B8Unorm
            | Self::A8R8G8B8Srgb
            | Self::A2B10G10R10Unorm
            | Self::A2B10G10R10Uint
            | Self::A8B8G8R8Unorm
            | Self::A8B8G8R8Srgb
            | Self::A8B8G8R8Snorm
            | Self::A8B8G8R8Sint
            | Self::A8B8G8R8Uint
            | Self::A2R10G10B10Unorm
            | Self::A1R5G5B5Unorm => 0b1111,
        }
    }

    /// Returns `true` if this format carries an ignored `X` alpha channel.
    #[must_use]
    pub const fn has_ignored_alpha(self) -> bool {
        matches!(
            self,
            Self::R32G32B32X32Float
                | Self::R32G32B32X32Sint
                | Self::R32G32B32X32Uint
                | Self::R16G16B16X16Float
                | Self::X8R8G8B8Unorm
                | Self::X8R8G8B8Srgb
                | Self::X1R5G5B5Unorm
                | Self::X8B8G8R8Unorm
                | Self::X8B8G8R8Srgb
        )
    }

    /// Returns the bitmask of physically stored channels (`bit 0 = R, 1 = G, 2 = B, 3 = A/X`).
    ///
    /// Formats with an ignored `X` alpha channel still store the 4th channel bits in memory, so
    /// an RGB-only clear (`clear_a = false`) must preserve those unmasked bits.
    #[must_use]
    pub const fn physical_channel_mask(self) -> u8 {
        if self.has_ignored_alpha() {
            0b1111
        } else {
            self.channel_mask()
        }
    }

    /// Returns the linear (non-sRGB) counterpart of this format when `FRAMEBUFFER_SRGB` is `0`.
    #[must_use]
    pub const fn without_srgb(self) -> Self {
        match self {
            Self::A8R8G8B8Srgb => Self::A8R8G8B8Unorm,
            Self::A8B8G8R8Srgb => Self::A8B8G8R8Unorm,
            Self::X8R8G8B8Srgb => Self::X8R8G8B8Unorm,
            Self::X8B8G8R8Srgb => Self::X8B8G8R8Unorm,
            other => other,
        }
    }

    /// Resolves the effective render-target format given `FRAMEBUFFER_SRGB` (`0x056E`).
    #[must_use]
    pub const fn effective_with_framebuffer_srgb(self, framebuffer_srgb: bool) -> Self {
        if framebuffer_srgb {
            self
        } else {
            self.without_srgb()
        }
    }

    /// Returns the complete [`MaxwellRtFormatInfo`] record for this format.
    #[must_use]
    pub const fn info(self) -> MaxwellRtFormatInfo {
        MaxwellRtFormatInfo {
            raw: self.raw(),
            bytes_per_pixel: self.bytes_per_pixel(),
            numeric: self.numeric(),
            channel_mask: self.channel_mask(),
            has_ignored_alpha: self.has_ignored_alpha(),
        }
    }

    /// Returns the unified [`MaxwellFormatInfo`] hardware metadata for this render-target format.
    #[must_use]
    pub const fn format_info(self) -> MaxwellFormatInfo {
        let channel_count = match self.channel_mask() {
            0b0001 => 1,
            0b0011 => 2,
            0b0111 => 3,
            _ => 4,
        };
        MaxwellFormatInfo {
            block_w: 1,
            block_h: 1,
            bytes_per_block: self.bytes_per_pixel(),
            aspect: MaxwellFormatAspect::Color,
            is_srgb: matches!(self.numeric(), RenderTargetNumericClass::Srgb),
            is_compressed: false,
            channel_count,
        }
    }
}

/// Complete table of canonical Maxwell 3D `DepthFormat` (`ZETA`) codes (`0x0A`, `0x13..=0x19`).
///
/// Sources:
/// - Primary: `Vibeden/src/video_core/gpu.h:113-121` (`DepthFormat`).
/// - Independent hardware references: `NVIDIA/open-gpu-doc/classes/3d/clb197.h`, `deko3d`.
#[repr(u32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum MaxwellZetaFormat {
    /// `0x0A`: 4-byte `Z32_FLOAT` (depth only).
    Z32Float = 0x0A,
    /// `0x13`: 2-byte `Z16_UNORM` (depth only).
    Z16Unorm = 0x13,
    /// `0x14`: 4-byte `Z24_UNORM_S8_UINT` (NVIDIA MSB->LSB: byte `0` stencil, bytes `[1..4]` depth).
    Z24UnormS8Uint = 0x14,
    /// `0x15`: 4-byte `X8Z24_UNORM` (depth only, ignored high byte).
    X8Z24Unorm = 0x15,
    /// `0x16`: 4-byte `S8Z24_UNORM` (NVIDIA MSB->LSB: bytes `[0..3]` depth, byte `3` stencil).
    S8Z24Unorm = 0x16,
    /// `0x17`: 1-byte `S8_UINT` (stencil only).
    S8Uint = 0x17,
    /// `0x18`: 4-byte `V8Z24_UNORM` (depth only).
    V8Z24Unorm = 0x18,
    /// `0x19`: 8-byte `Z32_FLOAT_X24S8_UINT` (bytes `[0..4]` f32 depth, `[4]` u8 stencil).
    Z32FloatX24S8Uint = 0x19,
}

/// All 8 canonical [`MaxwellZetaFormat`] variants in ascending raw code order.
pub const ALL_MAXWELL_ZETA_FORMATS: [MaxwellZetaFormat; 8] = [
    MaxwellZetaFormat::Z32Float,
    MaxwellZetaFormat::Z16Unorm,
    MaxwellZetaFormat::Z24UnormS8Uint,
    MaxwellZetaFormat::X8Z24Unorm,
    MaxwellZetaFormat::S8Z24Unorm,
    MaxwellZetaFormat::S8Uint,
    MaxwellZetaFormat::V8Z24Unorm,
    MaxwellZetaFormat::Z32FloatX24S8Uint,
];

impl MaxwellZetaFormat {
    /// Decodes a raw Maxwell 3D `DepthFormat` (`ZETA`) code, returning `None` on unsupported gaps.
    #[must_use]
    pub const fn from_raw(raw: u32) -> Option<Self> {
        match raw {
            0x0A => Some(Self::Z32Float),
            0x13 => Some(Self::Z16Unorm),
            0x14 => Some(Self::Z24UnormS8Uint),
            0x15 => Some(Self::X8Z24Unorm),
            0x16 => Some(Self::S8Z24Unorm),
            0x17 => Some(Self::S8Uint),
            0x18 => Some(Self::V8Z24Unorm),
            0x19 => Some(Self::Z32FloatX24S8Uint),
            _ => None,
        }
    }

    /// Returns the raw Maxwell 3D `DepthFormat` code.
    #[must_use]
    pub const fn raw(self) -> u32 {
        self as u32
    }

    /// Returns the bytes-per-pixel footprint (`1`, `2`, `4`, or `8`).
    #[must_use]
    pub const fn bytes_per_pixel(self) -> u32 {
        match self {
            Self::S8Uint => 1,
            Self::Z16Unorm => 2,
            Self::Z32Float
            | Self::Z24UnormS8Uint
            | Self::X8Z24Unorm
            | Self::S8Z24Unorm
            | Self::V8Z24Unorm => 4,
            Self::Z32FloatX24S8Uint => 8,
        }
    }

    /// Returns the depth/stencil aspect of this Zeta format.
    #[must_use]
    pub const fn aspect(self) -> MaxwellFormatAspect {
        match self {
            Self::Z32Float | Self::Z16Unorm | Self::X8Z24Unorm | Self::V8Z24Unorm => {
                MaxwellFormatAspect::Depth
            }
            Self::S8Uint => MaxwellFormatAspect::Stencil,
            Self::Z24UnormS8Uint | Self::S8Z24Unorm | Self::Z32FloatX24S8Uint => {
                MaxwellFormatAspect::DepthStencil
            }
        }
    }

    /// Returns `true` when this Zeta format carries a depth channel.
    #[must_use]
    pub const fn has_depth(self) -> bool {
        self.aspect().has_depth()
    }

    /// Returns `true` when this Zeta format carries a stencil channel.
    #[must_use]
    pub const fn has_stencil(self) -> bool {
        self.aspect().has_stencil()
    }

    /// Returns the unified [`MaxwellFormatInfo`] hardware metadata for this Zeta format.
    #[must_use]
    pub const fn format_info(self) -> MaxwellFormatInfo {
        let aspect = self.aspect();
        let channel_count = match aspect {
            MaxwellFormatAspect::DepthStencil => 2,
            MaxwellFormatAspect::Depth | MaxwellFormatAspect::Stencil => 1,
            MaxwellFormatAspect::Color => 4,
        };
        MaxwellFormatInfo {
            block_w: 1,
            block_h: 1,
            bytes_per_block: self.bytes_per_pixel(),
            aspect,
            is_srgb: false,
            is_compressed: false,
            channel_count,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{
        ALL_MAXWELL_RT_FORMATS, MaxwellRtFormat, MaxwellRtFormatInfo, RenderTargetNumericClass,
    };

    #[test]
    fn numeric_class_predicates_cover_all_variants() {
        use RenderTargetNumericClass as N;
        for (cls, is_int, is_sint) in [
            (N::Float, false, false),
            (N::Unorm, false, false),
            (N::Snorm, false, false),
            (N::Srgb, false, false),
            (N::Uint, true, false),
            (N::Sint, true, true),
        ] {
            assert_eq!(cls.is_integer(), is_int, "{cls:?}");
            assert_eq!(cls.is_signed_integer(), is_sint, "{cls:?}");
        }
    }

    #[test]
    fn all_54_maxwell_rt_formats_round_trip_and_match_hardware_table() {
        use MaxwellRtFormat as F;
        use RenderTargetNumericClass as N;

        let expected: [(F, u32, u32, N, u8, bool); 54] = [
            (F::R32G32B32A32Float, 0xC0, 16, N::Float, 0b1111, false),
            (F::R32G32B32A32Sint, 0xC1, 16, N::Sint, 0b1111, false),
            (F::R32G32B32A32Uint, 0xC2, 16, N::Uint, 0b1111, false),
            (F::R32G32B32X32Float, 0xC3, 16, N::Float, 0b0111, true),
            (F::R32G32B32X32Sint, 0xC4, 16, N::Sint, 0b0111, true),
            (F::R32G32B32X32Uint, 0xC5, 16, N::Uint, 0b0111, true),
            (F::R16G16B16A16Unorm, 0xC6, 8, N::Unorm, 0b1111, false),
            (F::R16G16B16A16Snorm, 0xC7, 8, N::Snorm, 0b1111, false),
            (F::R16G16B16A16Sint, 0xC8, 8, N::Sint, 0b1111, false),
            (F::R16G16B16A16Uint, 0xC9, 8, N::Uint, 0b1111, false),
            (F::R16G16B16A16Float, 0xCA, 8, N::Float, 0b1111, false),
            (F::R32G32Float, 0xCB, 8, N::Float, 0b0011, false),
            (F::R32G32Sint, 0xCC, 8, N::Sint, 0b0011, false),
            (F::R32G32Uint, 0xCD, 8, N::Uint, 0b0011, false),
            (F::R16G16B16X16Float, 0xCE, 8, N::Float, 0b0111, true),
            (F::A8R8G8B8Unorm, 0xCF, 4, N::Unorm, 0b1111, false),
            (F::A8R8G8B8Srgb, 0xD0, 4, N::Srgb, 0b1111, false),
            (F::A2B10G10R10Unorm, 0xD1, 4, N::Unorm, 0b1111, false),
            (F::A2B10G10R10Uint, 0xD2, 4, N::Uint, 0b1111, false),
            (F::A8B8G8R8Unorm, 0xD5, 4, N::Unorm, 0b1111, false),
            (F::A8B8G8R8Srgb, 0xD6, 4, N::Srgb, 0b1111, false),
            (F::A8B8G8R8Snorm, 0xD7, 4, N::Snorm, 0b1111, false),
            (F::A8B8G8R8Sint, 0xD8, 4, N::Sint, 0b1111, false),
            (F::A8B8G8R8Uint, 0xD9, 4, N::Uint, 0b1111, false),
            (F::R16G16Unorm, 0xDA, 4, N::Unorm, 0b0011, false),
            (F::R16G16Snorm, 0xDB, 4, N::Snorm, 0b0011, false),
            (F::R16G16Sint, 0xDC, 4, N::Sint, 0b0011, false),
            (F::R16G16Uint, 0xDD, 4, N::Uint, 0b0011, false),
            (F::R16G16Float, 0xDE, 4, N::Float, 0b0011, false),
            (F::A2R10G10B10Unorm, 0xDF, 4, N::Unorm, 0b1111, false),
            (F::B10G11R11Float, 0xE0, 4, N::Float, 0b0111, false),
            (F::R32Sint, 0xE3, 4, N::Sint, 0b0001, false),
            (F::R32Uint, 0xE4, 4, N::Uint, 0b0001, false),
            (F::R32Float, 0xE5, 4, N::Float, 0b0001, false),
            (F::X8R8G8B8Unorm, 0xE6, 4, N::Unorm, 0b0111, true),
            (F::X8R8G8B8Srgb, 0xE7, 4, N::Srgb, 0b0111, true),
            (F::R5G6B5Unorm, 0xE8, 2, N::Unorm, 0b0111, false),
            (F::A1R5G5B5Unorm, 0xE9, 2, N::Unorm, 0b1111, false),
            (F::R8G8Unorm, 0xEA, 2, N::Unorm, 0b0011, false),
            (F::R8G8Snorm, 0xEB, 2, N::Snorm, 0b0011, false),
            (F::R8G8Sint, 0xEC, 2, N::Sint, 0b0011, false),
            (F::R8G8Uint, 0xED, 2, N::Uint, 0b0011, false),
            (F::R16Unorm, 0xEE, 2, N::Unorm, 0b0001, false),
            (F::R16Snorm, 0xEF, 2, N::Snorm, 0b0001, false),
            (F::R16Sint, 0xF0, 2, N::Sint, 0b0001, false),
            (F::R16Uint, 0xF1, 2, N::Uint, 0b0001, false),
            (F::R16Float, 0xF2, 2, N::Float, 0b0001, false),
            (F::R8Unorm, 0xF3, 1, N::Unorm, 0b0001, false),
            (F::R8Snorm, 0xF4, 1, N::Snorm, 0b0001, false),
            (F::R8Sint, 0xF5, 1, N::Sint, 0b0001, false),
            (F::R8Uint, 0xF6, 1, N::Uint, 0b0001, false),
            (F::X1R5G5B5Unorm, 0xF8, 2, N::Unorm, 0b0111, true),
            (F::X8B8G8R8Unorm, 0xF9, 4, N::Unorm, 0b0111, true),
            (F::X8B8G8R8Srgb, 0xFA, 4, N::Srgb, 0b0111, true),
        ];

        assert_eq!(ALL_MAXWELL_RT_FORMATS.len(), expected.len());
        for (i, &(fmt, raw, bpp, numeric, channel_mask, has_ignored_alpha)) in
            expected.iter().enumerate()
        {
            assert_eq!(ALL_MAXWELL_RT_FORMATS[i], fmt);
            assert_eq!(fmt.raw(), raw);
            assert_eq!(F::from_raw(raw), Some(fmt));
            assert_eq!(fmt.bytes_per_pixel(), bpp);
            assert_eq!(fmt.numeric(), numeric);
            assert_eq!(fmt.channel_mask(), channel_mask);
            assert_eq!(fmt.has_ignored_alpha(), has_ignored_alpha);
            let expected_physical_mask = if has_ignored_alpha {
                0b1111
            } else {
                channel_mask
            };
            assert_eq!(fmt.physical_channel_mask(), expected_physical_mask);
            let expected_without_srgb = match fmt {
                F::A8R8G8B8Srgb => F::A8R8G8B8Unorm,
                F::A8B8G8R8Srgb => F::A8B8G8R8Unorm,
                F::X8R8G8B8Srgb => F::X8R8G8B8Unorm,
                F::X8B8G8R8Srgb => F::X8B8G8R8Unorm,
                other => other,
            };
            assert_eq!(fmt.without_srgb(), expected_without_srgb);
            assert_eq!(fmt.effective_with_framebuffer_srgb(true), fmt);
            assert_eq!(
                fmt.effective_with_framebuffer_srgb(false),
                expected_without_srgb
            );
            assert_eq!(
                fmt.info(),
                MaxwellRtFormatInfo {
                    raw,
                    bytes_per_pixel: bpp,
                    numeric,
                    channel_mask,
                    has_ignored_alpha,
                }
            );
        }

        for gap in [
            0x00, 0xBF, 0xD3, 0xD4, 0xE1, 0xE2, 0xF7, 0xFB, 0xFC, 0xFD, 0xFE, 0xFF, 0x100,
        ] {
            assert_eq!(F::from_raw(gap), None, "gap=0x{gap:02x}");
        }
    }

    #[test]
    fn rt_and_zeta_unified_format_info_and_aspect_cover_all_variants() {
        use super::{
            ALL_MAXWELL_ZETA_FORMATS, MaxwellFormatAspect as A, MaxwellFormatInfo,
            MaxwellZetaFormat as Z,
        };

        assert!(!A::Color.has_depth() && !A::Color.has_stencil());
        assert!(A::Depth.has_depth() && !A::Depth.has_stencil());
        assert!(!A::Stencil.has_depth() && A::Stencil.has_stencil());
        assert!(A::DepthStencil.has_depth() && A::DepthStencil.has_stencil());

        for fmt in ALL_MAXWELL_RT_FORMATS {
            let fi = fmt.format_info();
            assert_eq!(fi.block_w, 1);
            assert_eq!(fi.block_h, 1);
            assert_eq!(fi.bytes_per_block, fmt.bytes_per_pixel());
            assert_eq!(fi.aspect, A::Color);
            assert_eq!(
                fi.is_srgb,
                matches!(fmt.numeric(), RenderTargetNumericClass::Srgb)
            );
            assert!(!fi.is_compressed);
            assert_eq!(
                u32::from(fi.channel_count),
                fmt.channel_mask().count_ones(),
                "{fmt:?}"
            );
        }

        let expected_zeta: &[(u32, Z, u32, A, u8)] = &[
            (0x0A, Z::Z32Float, 4, A::Depth, 1),
            (0x13, Z::Z16Unorm, 2, A::Depth, 1),
            (0x14, Z::Z24UnormS8Uint, 4, A::DepthStencil, 2),
            (0x15, Z::X8Z24Unorm, 4, A::Depth, 1),
            (0x16, Z::S8Z24Unorm, 4, A::DepthStencil, 2),
            (0x17, Z::S8Uint, 1, A::Stencil, 1),
            (0x18, Z::V8Z24Unorm, 4, A::Depth, 1),
            (0x19, Z::Z32FloatX24S8Uint, 8, A::DepthStencil, 2),
        ];
        assert_eq!(ALL_MAXWELL_ZETA_FORMATS.len(), expected_zeta.len());
        for (i, &(raw, fmt, bpp, aspect, channels)) in expected_zeta.iter().enumerate() {
            assert_eq!(ALL_MAXWELL_ZETA_FORMATS[i], fmt);
            assert_eq!(Z::from_raw(raw), Some(fmt));
            assert_eq!(fmt.raw(), raw);
            assert_eq!(fmt.bytes_per_pixel(), bpp);
            assert_eq!(fmt.aspect(), aspect);
            assert_eq!(fmt.has_depth(), aspect.has_depth());
            assert_eq!(fmt.has_stencil(), aspect.has_stencil());
            assert_eq!(
                fmt.format_info(),
                MaxwellFormatInfo {
                    block_w: 1,
                    block_h: 1,
                    bytes_per_block: bpp,
                    aspect,
                    is_srgb: false,
                    is_compressed: false,
                    channel_count: channels,
                }
            );
        }
        for gap in [0x00, 0x09, 0x0B, 0x12, 0x1A, 0x1D, 0xFF] {
            assert_eq!(Z::from_raw(gap), None, "gap=0x{gap:02x}");
        }
    }
}
