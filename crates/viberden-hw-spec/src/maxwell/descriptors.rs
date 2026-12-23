//! Canonical single decoder for Maxwell TIC (Texture Image Control) and TSC (Texture Sampler
//! Control) descriptors (`docs/architecture.md` §8.2.1).
//!
//! Sources:
//! - Primary: `Vibeden/src/video_core/textures/texture.h:16-402`.
//! - Independent hardware references: `envytools/rnndb/graph/gm107_texture.xml`,
//!   `deko3d/source/maxwell/tic.h`, `deko3d/source/maxwell/tsc.h`.

use viberden_types::GpuVAddr;

use super::{
    MaxwellFormatAspect, MaxwellFormatInfo, MaxwellSpecError, bits_u32, sign_extend_13,
    u32_to_u8_masked, u32_to_u16_masked,
};

/// Packed 32-bit bindless texture handle (`tic_id` `[0..20)`, `tsc_id` `[20..32)`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct TextureHandle {
    /// 20-bit TIC table index (`0..=0xF_FFFF`).
    pub tic_id: u32,
    /// 12-bit TSC table index (`0..=0xFFF`).
    pub tsc_id: u32,
}

impl TextureHandle {
    /// Decodes a packed 32-bit texture handle word.
    #[must_use]
    pub const fn decode(raw: u32) -> Self {
        Self {
            tic_id: bits_u32::<0, 20>(raw),
            tsc_id: bits_u32::<20, 12>(raw),
        }
    }

    /// Resolves `(tic_id, tsc_id)` from `raw`, duplicating `raw` when `via_header_index` is set.
    #[must_use]
    pub const fn decode_pair(raw: u32, via_header_index: bool) -> (u32, u32) {
        if via_header_index {
            (raw, raw)
        } else {
            let handle = Self::decode(raw);
            (handle.tic_id, handle.tsc_id)
        }
    }
}

/// 7-bit Maxwell TIC texture format code (`gm107_texture.xml`, `texture.h:16-93`).
#[repr(transparent)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct TextureFormat(u8);

impl TextureFormat {
    /// `R32G32B32A32` (`0x01`).
    pub const R32G32B32A32: Self = Self(0x01);
    /// `R16G16B16A16` (`0x03`).
    pub const R16G16B16A16: Self = Self(0x03);
    /// `R32G32` (`0x04`).
    pub const R32G32: Self = Self(0x04);
    /// `A8B8G8R8` (`0x08`).
    pub const A8B8G8R8: Self = Self(0x08);
    /// `A2B10G10R10` (`0x09`).
    pub const A2B10G10R10: Self = Self(0x09);
    /// `R16G16` (`0x0C`).
    pub const R16G16: Self = Self(0x0C);
    /// `R32` (`0x0F`).
    pub const R32: Self = Self(0x0F);
    /// `BC6H_SF16` / `BC6H_S16` (`0x10`).
    pub const BC6H_SF16: Self = Self(0x10);
    /// `BC6H_UF16` / `BC6H_U16` (`0x11`).
    pub const BC6H_UF16: Self = Self(0x11);
    /// `A4B4G4R4` (`0x12`).
    pub const A4B4G4R4: Self = Self(0x12);
    /// `A1B5G5R5` (`0x14`).
    pub const A1B5G5R5: Self = Self(0x14);
    /// `B5G6R5` (`0x15`).
    pub const B5G6R5: Self = Self(0x15);
    /// `BC7U` (`0x17`).
    pub const BC7U: Self = Self(0x17);
    /// `G8R8` (`0x18`).
    pub const G8R8: Self = Self(0x18);
    /// `R16` (`0x1B`).
    pub const R16: Self = Self(0x1B);
    /// `R8` (`0x1D`).
    pub const R8: Self = Self(0x1D);
    /// `E5B9G9R9` (`0x20`).
    pub const E5B9G9R9: Self = Self(0x20);
    /// `B10G11R11` / `BF10GF11RF11` (`0x21`).
    pub const B10G11R11: Self = Self(0x21);
    /// `DXT1` / BC1 (`0x24`).
    pub const DXT1: Self = Self(0x24);
    /// `DXT23` / BC2 (`0x25`).
    pub const DXT23: Self = Self(0x25);
    /// `DXT45` / BC3 (`0x26`).
    pub const DXT45: Self = Self(0x26);
    /// `DXN1` / BC4 (`0x27`).
    pub const DXN1: Self = Self(0x27);
    /// `DXN2` / BC5 (`0x28`).
    pub const DXN2: Self = Self(0x28);
    /// `Z24S8` (`0x29`).
    pub const Z24S8: Self = Self(0x29);
    /// `S8Z24` (`0x2B`).
    pub const S8Z24: Self = Self(0x2B);
    /// `Z32` (`0x2F`).
    pub const Z32: Self = Self(0x2F);
    /// `ZF32_X24S8` / `Z32_X24S8` (`0x30`).
    pub const ZF32_X24S8: Self = Self(0x30);
    /// `Z16` (`0x3A`).
    pub const Z16: Self = Self(0x3A);
    /// `ASTC_2D_4X4` (`0x40`).
    pub const ASTC_2D_4X4: Self = Self(0x40);
    /// `ASTC_2D_5X5` (`0x41`).
    pub const ASTC_2D_5X5: Self = Self(0x41);
    /// `ASTC_2D_6X6` (`0x42`).
    pub const ASTC_2D_6X6: Self = Self(0x42);
    /// `ASTC_2D_8X8` (`0x44`).
    pub const ASTC_2D_8X8: Self = Self(0x44);
    /// `ASTC_2D_10X10` (`0x45`).
    pub const ASTC_2D_10X10: Self = Self(0x45);
    /// `ASTC_2D_12X12` (`0x46`).
    pub const ASTC_2D_12X12: Self = Self(0x46);
    /// `ASTC_2D_5X4` (`0x50`).
    pub const ASTC_2D_5X4: Self = Self(0x50);
    /// `ASTC_2D_6X5` (`0x51`).
    pub const ASTC_2D_6X5: Self = Self(0x51);
    /// `ASTC_2D_8X6` (`0x52`).
    pub const ASTC_2D_8X6: Self = Self(0x52);
    /// `ASTC_2D_10X8` (`0x53`).
    pub const ASTC_2D_10X8: Self = Self(0x53);
    /// `ASTC_2D_12X10` (`0x54`).
    pub const ASTC_2D_12X10: Self = Self(0x54);
    /// `ASTC_2D_8X5` (`0x55`).
    pub const ASTC_2D_8X5: Self = Self(0x55);
    /// `ASTC_2D_10X5` (`0x56`).
    pub const ASTC_2D_10X5: Self = Self(0x56);
    /// `ASTC_2D_10X6` (`0x57`).
    pub const ASTC_2D_10X6: Self = Self(0x57);

    /// Validates a 7-bit hardware format code (`1..=0x7F`; `0` and `>= 0x80` fail closed).
    pub const fn from_raw(raw: u32) -> Result<Self, MaxwellSpecError> {
        if raw == 0 || raw > 0x7F {
            return Err(MaxwellSpecError::InvalidEnumField {
                field: "tic_format",
                raw,
            });
        }
        Ok(Self(u32_to_u8_masked(raw)))
    }

    /// Returns the raw 7-bit hardware format code.
    #[must_use]
    pub const fn raw(self) -> u8 {
        self.0
    }

    /// Returns canonical hardware format metadata (`block_w`, `block_h`, `bytes_per_block`,
    /// aspect, compression, channel count) for catalogued Maxwell TIC formats, or `None` for
    /// uncatalogued 7-bit codes.
    ///
    /// Note: TIC sRGB conversion is controlled separately by [`TicDescriptor::srgb`], so
    /// `is_srgb` is always `false` on the base format code.
    #[must_use]
    pub const fn format_info(self) -> Option<MaxwellFormatInfo> {
        const fn color(bytes_per_block: u32, channel_count: u8) -> MaxwellFormatInfo {
            MaxwellFormatInfo {
                block_w: 1,
                block_h: 1,
                bytes_per_block,
                aspect: MaxwellFormatAspect::Color,
                is_srgb: false,
                is_compressed: false,
                channel_count,
            }
        }
        const fn compressed(
            block_w: u8,
            block_h: u8,
            bytes_per_block: u32,
            channel_count: u8,
        ) -> MaxwellFormatInfo {
            MaxwellFormatInfo {
                block_w,
                block_h,
                bytes_per_block,
                aspect: MaxwellFormatAspect::Color,
                is_srgb: false,
                is_compressed: true,
                channel_count,
            }
        }
        const fn depth_stencil(
            bytes_per_block: u32,
            aspect: MaxwellFormatAspect,
            channel_count: u8,
        ) -> MaxwellFormatInfo {
            MaxwellFormatInfo {
                block_w: 1,
                block_h: 1,
                bytes_per_block,
                aspect,
                is_srgb: false,
                is_compressed: false,
                channel_count,
            }
        }

        let info = match self.0 {
            0x01 => color(16, 4),
            0x03 => color(8, 4),
            0x04 => color(8, 2),
            0x08 | 0x09 => color(4, 4),
            0x0C => color(4, 2),
            0x0F => color(4, 1),
            0x10 | 0x11 => compressed(4, 4, 16, 3),
            0x12 | 0x14 => color(2, 4),
            0x15 => color(2, 3),
            0x17 | 0x25 | 0x26 | 0x40 => compressed(4, 4, 16, 4),
            0x18 => color(2, 2),
            0x1B => color(2, 1),
            0x1D => color(1, 1),
            0x20 | 0x21 => color(4, 3),
            0x24 => compressed(4, 4, 8, 4),
            0x27 => compressed(4, 4, 8, 1),
            0x28 => compressed(4, 4, 16, 2),
            0x29 | 0x2B => depth_stencil(4, MaxwellFormatAspect::DepthStencil, 2),
            0x2F => depth_stencil(4, MaxwellFormatAspect::Depth, 1),
            0x30 => depth_stencil(8, MaxwellFormatAspect::DepthStencil, 2),
            0x3A => depth_stencil(2, MaxwellFormatAspect::Depth, 1),
            0x41 => compressed(5, 5, 16, 4),
            0x42 => compressed(6, 6, 16, 4),
            0x44 => compressed(8, 8, 16, 4),
            0x45 => compressed(10, 10, 16, 4),
            0x46 => compressed(12, 12, 16, 4),
            0x50 => compressed(5, 4, 16, 4),
            0x51 => compressed(6, 5, 16, 4),
            0x52 => compressed(8, 6, 16, 4),
            0x53 => compressed(10, 8, 16, 4),
            0x54 => compressed(12, 10, 16, 4),
            0x55 => compressed(8, 5, 16, 4),
            0x56 => compressed(10, 5, 16, 4),
            0x57 => compressed(10, 6, 16, 4),
            _ => return None,
        };
        Some(info)
    }
}

/// All 42 catalogued [`TextureFormat`] constants in strictly ascending raw code order.
pub const ALL_KNOWN_TEXTURE_FORMATS: [TextureFormat; 42] = [
    TextureFormat::R32G32B32A32,
    TextureFormat::R16G16B16A16,
    TextureFormat::R32G32,
    TextureFormat::A8B8G8R8,
    TextureFormat::A2B10G10R10,
    TextureFormat::R16G16,
    TextureFormat::R32,
    TextureFormat::BC6H_SF16,
    TextureFormat::BC6H_UF16,
    TextureFormat::A4B4G4R4,
    TextureFormat::A1B5G5R5,
    TextureFormat::B5G6R5,
    TextureFormat::BC7U,
    TextureFormat::G8R8,
    TextureFormat::R16,
    TextureFormat::R8,
    TextureFormat::E5B9G9R9,
    TextureFormat::B10G11R11,
    TextureFormat::DXT1,
    TextureFormat::DXT23,
    TextureFormat::DXT45,
    TextureFormat::DXN1,
    TextureFormat::DXN2,
    TextureFormat::Z24S8,
    TextureFormat::S8Z24,
    TextureFormat::Z32,
    TextureFormat::ZF32_X24S8,
    TextureFormat::Z16,
    TextureFormat::ASTC_2D_4X4,
    TextureFormat::ASTC_2D_5X5,
    TextureFormat::ASTC_2D_6X6,
    TextureFormat::ASTC_2D_8X8,
    TextureFormat::ASTC_2D_10X10,
    TextureFormat::ASTC_2D_12X12,
    TextureFormat::ASTC_2D_5X4,
    TextureFormat::ASTC_2D_6X5,
    TextureFormat::ASTC_2D_8X6,
    TextureFormat::ASTC_2D_10X8,
    TextureFormat::ASTC_2D_12X10,
    TextureFormat::ASTC_2D_8X5,
    TextureFormat::ASTC_2D_10X5,
    TextureFormat::ASTC_2D_10X6,
];

/// TIC header layout version (`w2[21..24)`, `gm107_texture.xml`, `texture.h:107-113`).
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum TicHeaderVersion {
    /// 1D buffer texture (`0`).
    OneDBuffer = 0,
    /// Pitch-linear with color key (`1`).
    PitchColorKey = 1,
    /// Pitch-linear texture (`2`).
    Pitch = 2,
    /// Tegra block-linear texture (`3`).
    BlockLinear = 3,
    /// Tegra block-linear with color key (`4`).
    BlockLinearColorKey = 4,
}

impl TicHeaderVersion {
    const fn try_from_u32(raw: u32) -> Result<Self, MaxwellSpecError> {
        match raw {
            0 => Ok(Self::OneDBuffer),
            1 => Ok(Self::PitchColorKey),
            2 => Ok(Self::Pitch),
            3 => Ok(Self::BlockLinear),
            4 => Ok(Self::BlockLinearColorKey),
            _ => Err(MaxwellSpecError::InvalidEnumField {
                field: "tic_header_version",
                raw,
            }),
        }
    }
}

/// TIC texture dimension/type (`w4[23..27)`, `gm107_texture.xml`, `texture.h:95-105`).
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum TextureType {
    /// 1D texture (`0`).
    Texture1D = 0,
    /// 2D texture (`1`).
    Texture2D = 1,
    /// 3D volume texture (`2`).
    Texture3D = 2,
    /// Cubemap (`3`).
    TextureCubemap = 3,
    /// 1D array (`4`).
    Texture1DArray = 4,
    /// 2D array (`5`).
    Texture2DArray = 5,
    /// 1D buffer (`6`).
    Texture1DBuffer = 6,
    /// 2D non-mipmapped texture (`7`).
    Texture2DNoMipmap = 7,
    /// Cubemap array (`8`).
    TextureCubeArray = 8,
}

impl TextureType {
    const fn try_from_u32(raw: u32) -> Result<Self, MaxwellSpecError> {
        match raw {
            0 => Ok(Self::Texture1D),
            1 => Ok(Self::Texture2D),
            2 => Ok(Self::Texture3D),
            3 => Ok(Self::TextureCubemap),
            4 => Ok(Self::Texture1DArray),
            5 => Ok(Self::Texture2DArray),
            6 => Ok(Self::Texture1DBuffer),
            7 => Ok(Self::Texture2DNoMipmap),
            8 => Ok(Self::TextureCubeArray),
            _ => Err(MaxwellSpecError::InvalidEnumField {
                field: "tic_texture_type",
                raw,
            }),
        }
    }
}

/// TIC per-channel numeric interpretation (`w0[7..19)`, `texture.h:115-123`).
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ComponentType {
    /// Signed normalized (`1`).
    Snorm = 1,
    /// Unsigned normalized (`2`).
    Unorm = 2,
    /// Signed integer (`3`).
    Sint = 3,
    /// Unsigned integer (`4`).
    Uint = 4,
    /// Signed normalized forced to FP16 (`5`).
    SnormForceFp16 = 5,
    /// Unsigned normalized forced to FP16 (`6`).
    UnormForceFp16 = 6,
    /// IEEE floating point (`7`).
    Float = 7,
}

impl ComponentType {
    const fn try_from_u32(raw: u32) -> Result<Self, MaxwellSpecError> {
        match raw {
            1 => Ok(Self::Snorm),
            2 => Ok(Self::Unorm),
            3 => Ok(Self::Sint),
            4 => Ok(Self::Uint),
            5 => Ok(Self::SnormForceFp16),
            6 => Ok(Self::UnormForceFp16),
            7 => Ok(Self::Float),
            _ => Err(MaxwellSpecError::InvalidEnumField {
                field: "tic_component_type",
                raw,
            }),
        }
    }
}

/// TIC output channel swizzle (`w0[19..31)`, `texture.h:125-134`).
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum SwizzleSource {
    /// Constant `0` (`0`).
    Zero = 0,
    /// Red channel (`2`).
    R = 2,
    /// Green channel (`3`).
    G = 3,
    /// Blue channel (`4`).
    B = 4,
    /// Alpha channel (`5`).
    A = 5,
    /// Constant integer `1` (`6`).
    OneInt = 6,
    /// Constant float `1.0` (`7`).
    OneFloat = 7,
}

impl SwizzleSource {
    const fn try_from_u32(raw: u32) -> Result<Self, MaxwellSpecError> {
        match raw {
            0 => Ok(Self::Zero),
            2 => Ok(Self::R),
            3 => Ok(Self::G),
            4 => Ok(Self::B),
            5 => Ok(Self::A),
            6 => Ok(Self::OneInt),
            7 => Ok(Self::OneFloat),
            _ => Err(MaxwellSpecError::InvalidEnumField {
                field: "tic_swizzle_source",
                raw,
            }),
        }
    }
}

/// TIC multisample mode (`w7[8..12)`, `gm107_texture.xml`, `texture.h:136-148`).
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum MsaaMode {
    /// 1x1 single sample (`0`).
    Msaa1x1 = 0,
    /// 2x1 MSAA (`1`).
    Msaa2x1 = 1,
    /// 2x2 MSAA (`2`).
    Msaa2x2 = 2,
    /// 4x2 MSAA (`3`).
    Msaa4x2 = 3,
    /// 4x2 D3D MSAA (`4`).
    Msaa4x2D3d = 4,
    /// 2x1 D3D MSAA (`5`).
    Msaa2x1D3d = 5,
    /// 4x4 MSAA (`6`).
    Msaa4x4 = 6,
    /// 2x2 VC4 (`8`).
    Msaa2x2Vc4 = 8,
    /// 2x2 VC12 (`9`).
    Msaa2x2Vc12 = 9,
    /// 4x2 VC8 (`10`).
    Msaa4x2Vc8 = 10,
    /// 4x2 VC24 (`11`).
    Msaa4x2Vc24 = 11,
}

impl MsaaMode {
    /// Samples of a pixel across and down, which is also how they lie in memory.
    #[must_use]
    pub const fn sample_grid(self) -> [u8; 2] {
        match self {
            Self::Msaa1x1 => [1, 1],
            Self::Msaa2x1 | Self::Msaa2x1D3d => [2, 1],
            Self::Msaa2x2 | Self::Msaa2x2Vc4 | Self::Msaa2x2Vc12 => [2, 2],
            Self::Msaa4x2 | Self::Msaa4x2D3d | Self::Msaa4x2Vc8 | Self::Msaa4x2Vc24 => [4, 2],
            Self::Msaa4x4 => [4, 4],
        }
    }

    const fn try_from_u32(raw: u32) -> Result<Self, MaxwellSpecError> {
        match raw {
            0 => Ok(Self::Msaa1x1),
            1 => Ok(Self::Msaa2x1),
            2 => Ok(Self::Msaa2x2),
            3 => Ok(Self::Msaa4x2),
            4 => Ok(Self::Msaa4x2D3d),
            5 => Ok(Self::Msaa2x1D3d),
            6 => Ok(Self::Msaa4x4),
            8 => Ok(Self::Msaa2x2Vc4),
            9 => Ok(Self::Msaa2x2Vc12),
            10 => Ok(Self::Msaa4x2Vc8),
            11 => Ok(Self::Msaa4x2Vc24),
            _ => Err(MaxwellSpecError::InvalidEnumField {
                field: "tic_msaa_mode",
                raw,
            }),
        }
    }
}

/// Decoded 32-byte Maxwell TIC descriptor (`gm107_texture.xml`, `deko3d/tic.h`, `texture.h:168-287`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct TicDescriptor {
    /// 7-bit texture format code.
    pub format: TextureFormat,
    /// Per-channel `[R, G, B, A]` numeric types.
    pub component_types: [ComponentType; 4],
    /// Output `[X, Y, Z, W]` swizzle sources.
    pub swizzle: [SwizzleSource; 4],
    /// 48-bit GPU virtual base address.
    pub address: GpuVAddr,
    /// Layout header version.
    pub header_version: TicHeaderVersion,
    /// Texture dimensionality / type.
    pub texture_type: TextureType,
    /// Width in texels (`1..=u32::MAX` for `OneDBuffer`, `1..=262144` otherwise). Every sample of
    /// a multisampled texture is a texel of its own (`MsaaMode::sample_grid`), as in memory.
    pub width: u32,
    /// Height in texels (`1..=262144`), counted as `width` is.
    pub height: u32,
    /// Depth or array layer count (`1..=16384`).
    pub depth: u32,
    /// 11-bit base array layer (`w4[16..19] | w2[16..21] << 3 | w2[29..32] << 8`).
    pub base_layer: u16,
    /// Maximum mip level (`w3[28..32)`).
    pub max_mip_level: u8,
    /// Resource minimum mip level (`w7[0..4)`).
    pub res_min_mip_level: u8,
    /// Resource maximum mip level (`w7[4..8)`).
    pub res_max_mip_level: u8,
    /// Pitch in bytes (`w3[0..16] << 5`) for pitch layouts; `0` otherwise.
    pub pitch_bytes: u32,
    /// Block-linear `[width, height, depth]` log2 sizes (`w3[0..9)`) for block-linear layouts;
    /// `[0, 0, 0]` otherwise.
    pub block_size_log2: [u8; 3],
    /// Block-linear `tile_width_in_gobs` (`w3[10..13)`) for block-linear layouts; `0` otherwise.
    pub tile_width_in_gobs: u8,
    /// sRGB conversion enabled (`w4[22]`).
    pub srgb: bool,
    /// Normalized coordinates (`w5[31]`).
    pub normalized_coords: bool,
    /// Sparse residency flag (`w5[30]`).
    pub is_sparse: bool,
    /// Multisample mode (`w7[8..12)`).
    pub msaa_mode: MsaaMode,
    /// Minimum LOD clamp in Q4.8 fixed point (`w7[12..24)`).
    pub min_lod_clamp_q4_8: u16,
}

impl TicDescriptor {
    /// True for a null texture header: format field `0` names no texture format, which is what
    /// NVN writes into unused pool slots (address `0`, only swizzle/layout bits set). The GPU
    /// reads zero from such a view and drops writes, so it binds as a null view, not an error.
    #[must_use]
    pub const fn is_null_header(words: &[u32; 8]) -> bool {
        bits_u32::<0, 7>(words[0]) == 0
    }

    /// Extracts the raw 48-bit GPU virtual base address (`w2[0..16) << 32 | w1`) from an 8-word
    /// TIC entry without validating enum bitfields.
    #[must_use]
    pub const fn raw_address(words: &[u32; 8]) -> GpuVAddr {
        GpuVAddr::new(((bits_u32::<0, 16>(words[2]) as u64) << 32).wrapping_add(words[1] as u64))
    }

    /// Decodes an 8-word (32-byte) Maxwell TIC entry, failing closed on any reserved enum or
    /// 32-bit buffer width overflow.
    pub fn decode(words: [u32; 8]) -> Result<Self, MaxwellSpecError> {
        let [w0, _w1, w2, w3, w4, w5, _w6, w7] = words;
        let format = TextureFormat::from_raw(bits_u32::<0, 7>(w0))?;
        let component_types = [
            ComponentType::try_from_u32(bits_u32::<7, 3>(w0))?,
            ComponentType::try_from_u32(bits_u32::<10, 3>(w0))?,
            ComponentType::try_from_u32(bits_u32::<13, 3>(w0))?,
            ComponentType::try_from_u32(bits_u32::<16, 3>(w0))?,
        ];
        let swizzle = [
            SwizzleSource::try_from_u32(bits_u32::<19, 3>(w0))?,
            SwizzleSource::try_from_u32(bits_u32::<22, 3>(w0))?,
            SwizzleSource::try_from_u32(bits_u32::<25, 3>(w0))?,
            SwizzleSource::try_from_u32(bits_u32::<28, 3>(w0))?,
        ];
        let address = Self::raw_address(&words);
        let header_version = TicHeaderVersion::try_from_u32(bits_u32::<21, 3>(w2))?;
        let texture_type = TextureType::try_from_u32(bits_u32::<23, 4>(w4))?;

        let width = if matches!(header_version, TicHeaderVersion::OneDBuffer) {
            let width_m1 = (bits_u32::<0, 16>(w3) << 16).wrapping_add(bits_u32::<0, 16>(w4));
            width_m1
                .checked_add(1)
                .ok_or(MaxwellSpecError::InvalidEnumField {
                    field: "tic_buffer_width",
                    raw: width_m1,
                })?
        } else {
            bits_u32::<0, 16>(w4).wrapping_add(1)
        };
        let pitch_bytes = if matches!(
            header_version,
            TicHeaderVersion::Pitch | TicHeaderVersion::PitchColorKey
        ) {
            bits_u32::<0, 16>(w3) << 5
        } else {
            0
        };
        let (block_size_log2, tile_width_in_gobs) = if matches!(
            header_version,
            TicHeaderVersion::BlockLinear | TicHeaderVersion::BlockLinearColorKey
        ) {
            (
                [
                    u32_to_u8_masked(bits_u32::<0, 3>(w3)),
                    u32_to_u8_masked(bits_u32::<3, 3>(w3)),
                    u32_to_u8_masked(bits_u32::<6, 3>(w3)),
                ],
                u32_to_u8_masked(bits_u32::<10, 3>(w3)),
            )
        } else {
            ([0, 0, 0], 0)
        };
        let base_layer = u32_to_u16_masked(
            bits_u32::<16, 3>(w4)
                .wrapping_add(bits_u32::<16, 5>(w2) << 3)
                .wrapping_add(bits_u32::<29, 3>(w2) << 8),
        );

        // The header counts pixels.
        let msaa_mode = MsaaMode::try_from_u32(bits_u32::<8, 4>(w7))?;
        let [across, down] = msaa_mode.sample_grid();

        Ok(Self {
            format,
            component_types,
            swizzle,
            address,
            header_version,
            texture_type,
            width: width.saturating_mul(u32::from(across)),
            height: bits_u32::<0, 16>(w5)
                .wrapping_add(1)
                .saturating_mul(u32::from(down)),
            depth: bits_u32::<16, 14>(w5).wrapping_add(1),
            base_layer,
            max_mip_level: u32_to_u8_masked(bits_u32::<28, 4>(w3)),
            res_min_mip_level: u32_to_u8_masked(bits_u32::<0, 4>(w7)),
            res_max_mip_level: u32_to_u8_masked(bits_u32::<4, 4>(w7)),
            pitch_bytes,
            block_size_log2,
            tile_width_in_gobs,
            srgb: bits_u32::<22, 1>(w4) != 0,
            normalized_coords: bits_u32::<31, 1>(w5) != 0,
            is_sparse: bits_u32::<30, 1>(w5) != 0,
            msaa_mode,
            min_lod_clamp_q4_8: u32_to_u16_masked(bits_u32::<12, 12>(w7)),
        })
    }
}

/// TSC texture coordinate wrap mode (`w0[0..9)`, `texture.h:290-299`).
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum WrapMode {
    /// Repeat (`0`).
    Wrap = 0,
    /// Mirrored repeat (`1`).
    Mirror = 1,
    /// Clamp to edge (`2`).
    ClampToEdge = 2,
    /// Clamp to border (`3`).
    Border = 3,
    /// Clamp (`4`).
    Clamp = 4,
    /// Mirror once clamp to edge (`5`).
    MirrorOnceClampToEdge = 5,
    /// Mirror once clamp to border (`6`).
    MirrorOnceBorder = 6,
    /// Mirror once clamp OpenGL (`7`).
    MirrorOnceClampOgl = 7,
}

impl WrapMode {
    const fn from_3bit(raw: u32) -> Self {
        match raw & 7 {
            0 => Self::Wrap,
            1 => Self::Mirror,
            2 => Self::ClampToEdge,
            3 => Self::Border,
            4 => Self::Clamp,
            5 => Self::MirrorOnceClampToEdge,
            6 => Self::MirrorOnceBorder,
            _ => Self::MirrorOnceClampOgl,
        }
    }
}

/// TSC depth comparison function (`w0[10..13)`, `texture.h:301-310`).
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum DepthCompareFunc {
    /// Never pass (`0`).
    Never = 0,
    /// Pass if less (`1`).
    Less = 1,
    /// Pass if equal (`2`).
    Equal = 2,
    /// Pass if less or equal (`3`).
    LessEqual = 3,
    /// Pass if greater (`4`).
    Greater = 4,
    /// Pass if not equal (`5`).
    NotEqual = 5,
    /// Pass if greater or equal (`6`).
    GreaterEqual = 6,
    /// Always pass (`7`).
    Always = 7,
}

impl DepthCompareFunc {
    const fn from_3bit(raw: u32) -> Self {
        match raw & 7 {
            0 => Self::Never,
            1 => Self::Less,
            2 => Self::Equal,
            3 => Self::LessEqual,
            4 => Self::Greater,
            5 => Self::NotEqual,
            6 => Self::GreaterEqual,
            _ => Self::Always,
        }
    }
}

/// TSC magnification / minification filter (`w1[0..2)` / `w1[4..6)`, `texture.h:312-315`).
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum TextureFilter {
    /// Nearest-neighbor (`1`).
    Nearest = 1,
    /// Bilinear (`2`).
    Linear = 2,
}

impl TextureFilter {
    const fn try_from_u32(raw: u32) -> Result<Self, MaxwellSpecError> {
        match raw {
            1 => Ok(Self::Nearest),
            2 => Ok(Self::Linear),
            _ => Err(MaxwellSpecError::InvalidEnumField {
                field: "tsc_texture_filter",
                raw,
            }),
        }
    }
}

/// TSC mipmap filter (`w1[6..8)`, `texture.h:317-321`).
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum TextureMipmapFilter {
    /// No mipmapping (`1`).
    None = 1,
    /// Nearest mip level (`2`).
    Nearest = 2,
    /// Linear mip interpolation (`3`).
    Linear = 3,
}

impl TextureMipmapFilter {
    const fn try_from_u32(raw: u32) -> Result<Self, MaxwellSpecError> {
        match raw {
            1 => Ok(Self::None),
            2 => Ok(Self::Nearest),
            3 => Ok(Self::Linear),
            _ => Err(MaxwellSpecError::InvalidEnumField {
                field: "tsc_mipmap_filter",
                raw,
            }),
        }
    }
}

/// TSC sampler reduction mode (`w1[10..12)`, `texture.h:323-327`).
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum SamplerReduction {
    /// Weighted average (`0`).
    WeightedAverage = 0,
    /// Component-wise minimum (`1`).
    Min = 1,
    /// Component-wise maximum (`2`).
    Max = 2,
}

impl SamplerReduction {
    const fn try_from_u32(raw: u32) -> Result<Self, MaxwellSpecError> {
        match raw {
            0 => Ok(Self::WeightedAverage),
            1 => Ok(Self::Min),
            2 => Ok(Self::Max),
            _ => Err(MaxwellSpecError::InvalidEnumField {
                field: "tsc_sampler_reduction",
                raw,
            }),
        }
    }
}

/// Decoded 32-byte Maxwell TSC sampler descriptor (`gm107_texture.xml`, `deko3d/tsc.h`,
/// `texture.h:337-402`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct TscDescriptor {
    /// `[U, V, P]` wrap modes.
    pub wrap: [WrapMode; 3],
    /// Depth compare enable (`w0[9]`).
    pub depth_compare_enabled: bool,
    /// Depth compare operator (`w0[10..13)`).
    pub depth_compare_func: DepthCompareFunc,
    /// sRGB border/conversion flag (`w0[13]`).
    pub srgb_conversion: bool,
    /// Raw 3-bit max anisotropy encoding (`w0[20..23)`).
    pub max_anisotropy_raw: u8,
    /// Magnification filter (`w1[0..2)`).
    pub mag_filter: TextureFilter,
    /// Minification filter (`w1[4..6)`).
    pub min_filter: TextureFilter,
    /// Mipmap filter (`w1[6..8)`).
    pub mipmap_filter: TextureMipmapFilter,
    /// Sampler reduction mode (`w1[10..12)`).
    pub reduction: SamplerReduction,
    /// Signed 13-bit Q5.8 mip LOD bias (`-4096..=+4095`, `w1[12..25)`).
    pub mip_lod_bias_q5_8: i16,
    /// Minimum LOD clamp in Q4.8 fixed point (`w2[0..12)`).
    pub min_lod_clamp_q4_8: u16,
    /// Maximum LOD clamp in Q4.8 fixed point (`w2[12..24)`).
    pub max_lod_clamp_q4_8: u16,
    /// Float coordinate normalization override (`w1[25]`).
    pub float_coord_normalization: bool,
    /// Raw IEEE-754 bit patterns of `[R, G, B, A]` border color for exact `Eq + Hash`.
    pub border_color_bits: [u32; 4],
    /// 8-bit sRGB border `[R, G, B]` (`w2[24..32)`, `w3[12..20)`, `w3[20..28)`).
    pub srgb_border_rgb: [u8; 3],
}

impl TscDescriptor {
    /// Decodes an 8-word (32-byte) Maxwell TSC entry, failing closed on reserved filter/reduction
    /// encodings.
    pub fn decode(words: [u32; 8]) -> Result<Self, MaxwellSpecError> {
        let [w0, w1, w2, w3, w4, w5, w6, w7] = words;
        Ok(Self {
            wrap: [
                WrapMode::from_3bit(bits_u32::<0, 3>(w0)),
                WrapMode::from_3bit(bits_u32::<3, 3>(w0)),
                WrapMode::from_3bit(bits_u32::<6, 3>(w0)),
            ],
            depth_compare_enabled: bits_u32::<9, 1>(w0) != 0,
            depth_compare_func: DepthCompareFunc::from_3bit(bits_u32::<10, 3>(w0)),
            srgb_conversion: bits_u32::<13, 1>(w0) != 0,
            max_anisotropy_raw: u32_to_u8_masked(bits_u32::<20, 3>(w0)),
            mag_filter: TextureFilter::try_from_u32(bits_u32::<0, 2>(w1))?,
            min_filter: TextureFilter::try_from_u32(bits_u32::<4, 2>(w1))?,
            mipmap_filter: TextureMipmapFilter::try_from_u32(bits_u32::<6, 2>(w1))?,
            reduction: SamplerReduction::try_from_u32(bits_u32::<10, 2>(w1))?,
            mip_lod_bias_q5_8: sign_extend_13(bits_u32::<12, 13>(w1)),
            min_lod_clamp_q4_8: u32_to_u16_masked(bits_u32::<0, 12>(w2)),
            max_lod_clamp_q4_8: u32_to_u16_masked(bits_u32::<12, 12>(w2)),
            float_coord_normalization: bits_u32::<25, 1>(w1) != 0,
            border_color_bits: [w4, w5, w6, w7],
            srgb_border_rgb: [
                u32_to_u8_masked(bits_u32::<24, 8>(w2)),
                u32_to_u8_masked(bits_u32::<12, 8>(w3)),
                u32_to_u8_masked(bits_u32::<20, 8>(w3)),
            ],
        })
    }
}

#[cfg(test)]
mod tests {
    use viberden_types::GpuVAddr;

    use super::{
        ComponentType, DepthCompareFunc, MsaaMode, SamplerReduction, SwizzleSource, TextureFilter,
        TextureFormat, TextureHandle, TextureMipmapFilter, TextureType, TicDescriptor,
        TicHeaderVersion, TscDescriptor, WrapMode,
    };
    use crate::maxwell::MaxwellSpecError;

    fn valid_tic_w0() -> u32 {
        // format=A8B8G8R8 (0x08), comp=[Unorm(2), Snorm(1), Uint(4), Float(7)], swizzle=[R(2), G(3), B(4), A(5)]
        0x08 | (2 << 7)
            | (1 << 10)
            | (4 << 13)
            | (7 << 16)
            | (2 << 19)
            | (3 << 22)
            | (4 << 25)
            | (5 << 28)
    }

    #[test]
    fn texture_handle_decode_and_pair() {
        let raw = 0x000A_BCDE | (0x345 << 20);
        let h = TextureHandle::decode(raw);
        assert_eq!(h.tic_id, 0x000A_BCDE);
        assert_eq!(h.tsc_id, 0x345);
        assert_eq!(TextureHandle::decode_pair(raw, false), (0x000A_BCDE, 0x345));
        assert_eq!(TextureHandle::decode_pair(raw, true), (raw, raw));
    }

    #[test]
    fn null_header_is_format_zero() {
        // NVN null slot: format 0, address 0, only swizzle and BlockLinear layout bits set.
        assert!(TicDescriptor::is_null_header(&[
            0x0002_4900,
            0,
            0x0060_0000,
            0,
            0,
            0,
            0,
            0
        ]));
        assert!(TicDescriptor::is_null_header(&[0; 8]));
        assert!(!TicDescriptor::is_null_header(&[
            0x0002_4908,
            0,
            0x0060_0000,
            0,
            0,
            0,
            0,
            0
        ]));
        // Poison-filled descriptor slot (e.g. 0x7fbfffff) fails decode but raw_address extracts 48-bit VA.
        let poison = [0x7FBF_FFFFu32; 8];
        assert!(TicDescriptor::decode(poison).is_err());
        assert_eq!(
            TicDescriptor::raw_address(&poison),
            GpuVAddr::new(0x0000_FFFF_7FBF_FFFF)
        );
    }

    #[test]
    fn tic_block_linear_pitch_and_one_d_buffer_vectors() {
        // 1. BlockLinear with 11-bit base_layer spanning w4[16..19], w2[16..21], w2[29..32].
        // base_layer = 0b101_10101_011 = 0x5AB (1451)
        let w2_bl = 0x0000_00AB | (0b10101 << 16) | (3 << 21) | (0b101 << 29);
        let w3_bl = 1 | (4 << 3) | (2 << 6) | (9 << 28);
        let w4_bl = 0x077F | (0b011 << 16) | (1 << 22) | (5 << 23);
        let w5_bl = 0x0437 | (7 << 16) | (1 << 30) | (1 << 31);
        let w7_bl = 1 | (8 << 4) | (3 << 8) | (0x321 << 12);
        let bl = TicDescriptor::decode([
            valid_tic_w0(),
            0x8000_1200,
            w2_bl,
            w3_bl,
            w4_bl,
            w5_bl,
            0,
            w7_bl,
        ]);
        let expected_bl = TicDescriptor {
            format: TextureFormat::A8B8G8R8,
            component_types: [
                ComponentType::Unorm,
                ComponentType::Snorm,
                ComponentType::Uint,
                ComponentType::Float,
            ],
            swizzle: [
                SwizzleSource::R,
                SwizzleSource::G,
                SwizzleSource::B,
                SwizzleSource::A,
            ],
            address: GpuVAddr::new(0x0000_00AB_8000_1200),
            header_version: TicHeaderVersion::BlockLinear,
            texture_type: TextureType::Texture2DArray,
            // 1920x1080 pixels of 4x2 samples.
            width: 7680,
            height: 2160,
            depth: 8,
            base_layer: 0x5AB,
            max_mip_level: 9,
            res_min_mip_level: 1,
            res_max_mip_level: 8,
            pitch_bytes: 0,
            block_size_log2: [1, 4, 2],
            tile_width_in_gobs: 0,
            srgb: true,
            normalized_coords: true,
            is_sparse: true,
            msaa_mode: MsaaMode::Msaa4x2,
            min_lod_clamp_q4_8: 0x321,
        };
        assert_eq!(bl, Ok(expected_bl));
        assert_eq!(expected_bl.format.raw(), 0x08);

        // BlockLinearColorKey also decodes block_size_log2 and zeroes pitch_bytes.
        let blck = TicDescriptor::decode([valid_tic_w0(), 0, 4 << 21, w3_bl, 0, 0, 0, 0]);
        assert_eq!(
            blck.map(|d| (d.pitch_bytes, d.block_size_log2)),
            Ok((0, [1, 4, 2]))
        );

        // 2. Pitch layout: pitch_bytes = w3[0..16] << 5 (32-byte aligned); block_size_log2 is zeroed.
        let w2_pitch = 2 << 21;
        let w3_pitch = 0x0080 | 0x0015;
        let w4_pitch = 255 | (1 << 23);
        let pitch =
            TicDescriptor::decode([valid_tic_w0(), 0, w2_pitch, w3_pitch, w4_pitch, 63, 0, 0]);
        assert!(pitch.is_ok());
        if let Ok(desc) = pitch {
            assert_eq!(desc.header_version, TicHeaderVersion::Pitch);
            assert_eq!(desc.pitch_bytes, w3_pitch << 5);
            assert_eq!(desc.block_size_log2, [0, 0, 0]);
            assert_eq!(desc.width, 256);
            assert_eq!(desc.height, 64);
            assert!(!desc.srgb);
            assert!(!desc.is_sparse);
            assert!(!desc.normalized_coords);
        }

        // PitchColorKey also decodes pitch_bytes and zeroes block_size_log2 / tile_width_in_gobs.
        let pck =
            TicDescriptor::decode([valid_tic_w0(), 0, 1 << 21, 0x001F | (5 << 10), 0, 0, 0, 0]);
        assert_eq!(
            pck.map(|d| (d.pitch_bytes, d.block_size_log2, d.tile_width_in_gobs)),
            Ok(((0x001F | (5 << 10)) << 5, [0, 0, 0], 0))
        );
        // BlockLinear decodes tile_width_in_gobs from w3[10..13).
        let bl_tw = TicDescriptor::decode([valid_tic_w0(), 0, 3 << 21, 5 << 10, 0, 0, 0, 0]);
        assert_eq!(bl_tw.map(|d| d.tile_width_in_gobs), Ok(5));

        // 3. OneDBuffer 32-bit width, zeroed pitch_bytes & block_size_log2, and u32::MAX overflow rejection.
        let buf_ok =
            TicDescriptor::decode([valid_tic_w0(), 0, 0, 0x0002, 0x0003 | (6 << 23), 0, 0, 0]);
        assert_eq!(
            buf_ok.map(|d| (d.width, d.pitch_bytes, d.block_size_log2)),
            Ok((0x0002_0004, 0, [0, 0, 0]))
        );

        let buf_overflow =
            TicDescriptor::decode([valid_tic_w0(), 0, 0, 0xFFFF, 0xFFFF | (6 << 23), 0, 0, 0]);
        assert_eq!(
            buf_overflow,
            Err(MaxwellSpecError::InvalidEnumField {
                field: "tic_buffer_width",
                raw: u32::MAX,
            })
        );
    }

    #[test]
    fn tic_all_enums_and_invalid_values_rejected() {
        // Format 0 and > 0x7F fail closed.
        assert_eq!(
            TextureFormat::from_raw(0),
            Err(MaxwellSpecError::InvalidEnumField {
                field: "tic_format",
                raw: 0,
            })
        );
        assert_eq!(
            TextureFormat::from_raw(0x80),
            Err(MaxwellSpecError::InvalidEnumField {
                field: "tic_format",
                raw: 0x80,
            })
        );
        assert_eq!(
            TextureFormat::from_raw(0x7F).map(TextureFormat::raw),
            Ok(0x7F)
        );

        // Exercise remaining ComponentType & SwizzleSource variants + invalid 0 / 1.
        let w0_rest =
            0x01 | (3 << 7) | (5 << 10) | (6 << 13) | (2 << 16) | (6 << 22) | (7 << 25) | (2 << 28);
        let desc = TicDescriptor::decode([w0_rest, 0, 4 << 21, 0, 0, 0, 0, 0]);
        assert!(desc.is_ok());
        if let Ok(d) = desc {
            assert_eq!(
                d.component_types,
                [
                    ComponentType::Sint,
                    ComponentType::SnormForceFp16,
                    ComponentType::UnormForceFp16,
                    ComponentType::Unorm,
                ]
            );
            assert_eq!(
                d.swizzle,
                [
                    SwizzleSource::Zero,
                    SwizzleSource::OneInt,
                    SwizzleSource::OneFloat,
                    SwizzleSource::R,
                ]
            );
            assert_eq!(d.header_version, TicHeaderVersion::BlockLinearColorKey);
        }

        // Invalid component_type = 0 in each slot.
        for shift in [7_u32, 10, 13, 16] {
            let bad = valid_tic_w0() & !(7 << shift);
            assert_eq!(
                TicDescriptor::decode([bad, 0, 0, 0, 0, 0, 0, 0]),
                Err(MaxwellSpecError::InvalidEnumField {
                    field: "tic_component_type",
                    raw: 0,
                })
            );
        }

        // Invalid swizzle_source = 1 in each slot.
        for shift in [19_u32, 22, 25, 28] {
            let bad = (valid_tic_w0() & !(7 << shift)) | (1 << shift);
            assert_eq!(
                TicDescriptor::decode([bad, 0, 0, 0, 0, 0, 0, 0]),
                Err(MaxwellSpecError::InvalidEnumField {
                    field: "tic_swizzle_source",
                    raw: 1,
                })
            );
        }

        // Invalid header_version 5..=7.
        for hv in 5_u32..=7 {
            assert_eq!(
                TicDescriptor::decode([valid_tic_w0(), 0, hv << 21, 0, 0, 0, 0, 0]),
                Err(MaxwellSpecError::InvalidEnumField {
                    field: "tic_header_version",
                    raw: hv,
                })
            );
        }
    }

    #[test]
    fn tic_texture_type_and_msaa_modes() {
        // All TextureType 0..=8 valid; 9..=15 rejected.
        let expected_types = [
            TextureType::Texture1D,
            TextureType::Texture2D,
            TextureType::Texture3D,
            TextureType::TextureCubemap,
            TextureType::Texture1DArray,
            TextureType::Texture2DArray,
            TextureType::Texture1DBuffer,
            TextureType::Texture2DNoMipmap,
            TextureType::TextureCubeArray,
        ];
        for (idx, expected) in expected_types.into_iter().enumerate() {
            let raw = u32::try_from(idx).unwrap_or(0);
            assert_eq!(
                TicDescriptor::decode([valid_tic_w0(), 0, 3 << 21, 0, raw << 23, 0, 0, 0])
                    .map(|d| d.texture_type),
                Ok(expected)
            );
        }
        assert_eq!(
            TicDescriptor::decode([valid_tic_w0(), 0, 3 << 21, 0, 9 << 23, 0, 0, 0]),
            Err(MaxwellSpecError::InvalidEnumField {
                field: "tic_texture_type",
                raw: 9,
            })
        );

        // All MsaaMode valid values + reserved 7 and 12.
        let msaa_cases = [
            (0_u32, MsaaMode::Msaa1x1),
            (1, MsaaMode::Msaa2x1),
            (2, MsaaMode::Msaa2x2),
            (3, MsaaMode::Msaa4x2),
            (4, MsaaMode::Msaa4x2D3d),
            (5, MsaaMode::Msaa2x1D3d),
            (6, MsaaMode::Msaa4x4),
            (8, MsaaMode::Msaa2x2Vc4),
            (9, MsaaMode::Msaa2x2Vc12),
            (10, MsaaMode::Msaa4x2Vc8),
            (11, MsaaMode::Msaa4x2Vc24),
        ];
        for (raw, expected) in msaa_cases {
            assert_eq!(
                TicDescriptor::decode([valid_tic_w0(), 0, 3 << 21, 0, 0, 0, 0, raw << 8])
                    .map(|d| d.msaa_mode),
                Ok(expected)
            );
        }
        for bad_msaa in [7_u32, 12] {
            assert_eq!(
                TicDescriptor::decode([valid_tic_w0(), 0, 3 << 21, 0, 0, 0, 0, bad_msaa << 8]),
                Err(MaxwellSpecError::InvalidEnumField {
                    field: "tic_msaa_mode",
                    raw: bad_msaa,
                })
            );
        }
    }

    #[test]
    fn tsc_canonical_decode_and_invalid_filters_rejected() {
        // Positive and negative 13-bit mip_lod_bias, border color bits, sRGB border, wrap/compare.
        let w0 = 2_u32 | (5 << 3) | (7 << 6) | (1 << 9) | (3 << 10) | (1 << 13) | (4 << 20);
        // mag=Linear(2), min=Nearest(1), mip=Linear(3), reduction=Max(2), bias=-256 (0x1F00), norm=1
        let w1 = 2_u32 | (1 << 4) | (3 << 6) | (2 << 10) | (0x1F00 << 12) | (1 << 25);
        let w2 = 0x0100 | (0x0C00 << 12) | (0xAA << 24);
        let w3 = (0xBB << 12) | (0xCC << 20);
        let tsc = TscDescriptor::decode([
            w0,
            w1,
            w2,
            w3,
            0x3F80_0000,
            0x0000_0000,
            0x8000_0000,
            0x7FC0_0000,
        ]);
        assert_eq!(
            tsc,
            Ok(TscDescriptor {
                wrap: [
                    WrapMode::ClampToEdge,
                    WrapMode::MirrorOnceClampToEdge,
                    WrapMode::MirrorOnceClampOgl,
                ],
                depth_compare_enabled: true,
                depth_compare_func: DepthCompareFunc::LessEqual,
                srgb_conversion: true,
                max_anisotropy_raw: 4,
                mag_filter: TextureFilter::Linear,
                min_filter: TextureFilter::Nearest,
                mipmap_filter: TextureMipmapFilter::Linear,
                reduction: SamplerReduction::Max,
                mip_lod_bias_q5_8: -256,
                min_lod_clamp_q4_8: 0x0100,
                max_lod_clamp_q4_8: 0x0C00,
                float_coord_normalization: true,
                border_color_bits: [0x3F80_0000, 0x0000_0000, 0x8000_0000, 0x7FC0_0000],
                srgb_border_rgb: [0xAA, 0xBB, 0xCC],
            })
        );
    }

    #[test]
    fn tsc_all_wrap_compare_and_invalid_filters_rejected() {
        // Exercise all WrapMode and DepthCompareFunc 3-bit values + remaining filter/reduction variants.
        let wraps = [
            WrapMode::Wrap,
            WrapMode::Mirror,
            WrapMode::ClampToEdge,
            WrapMode::Border,
            WrapMode::Clamp,
            WrapMode::MirrorOnceClampToEdge,
            WrapMode::MirrorOnceBorder,
            WrapMode::MirrorOnceClampOgl,
        ];
        let funcs = [
            DepthCompareFunc::Never,
            DepthCompareFunc::Less,
            DepthCompareFunc::Equal,
            DepthCompareFunc::LessEqual,
            DepthCompareFunc::Greater,
            DepthCompareFunc::NotEqual,
            DepthCompareFunc::GreaterEqual,
            DepthCompareFunc::Always,
        ];
        let base_w1 = 1_u32 | (2 << 4) | (1 << 6); // Nearest, Linear, None, WeightedAverage
        for idx in 0_u32..8 {
            let d = TscDescriptor::decode([idx | (idx << 10), base_w1, 0, 0, 0, 0, 0, 0]);
            assert_eq!(
                d.map(|t| (
                    t.wrap[0],
                    t.depth_compare_func,
                    t.depth_compare_enabled,
                    t.srgb_conversion,
                    t.float_coord_normalization,
                )),
                Ok((
                    wraps[usize::try_from(idx).unwrap_or(0)],
                    funcs[usize::try_from(idx).unwrap_or(0)],
                    false,
                    false,
                    false,
                ))
            );
        }

        // Remaining mipmap=Nearest(2) and reduction=Min(1), positive bias +4095.
        let w1_pos = 1_u32 | (1 << 4) | (2 << 6) | (1 << 10) | (0x0FFF << 12);
        assert_eq!(
            TscDescriptor::decode([0, w1_pos, 0, 0, 0, 0, 0, 0]).map(|t| (
                t.mipmap_filter,
                t.reduction,
                t.mip_lod_bias_q5_8
            )),
            Ok((TextureMipmapFilter::Nearest, SamplerReduction::Min, 4095))
        );

        // Invalid mag_filter (0, 3), min_filter (0, 3), mipmap_filter (0), reduction (3).
        for bad in [0_u32, 3] {
            assert_eq!(
                TscDescriptor::decode([0, bad | (1 << 4) | (1 << 6), 0, 0, 0, 0, 0, 0]),
                Err(MaxwellSpecError::InvalidEnumField {
                    field: "tsc_texture_filter",
                    raw: bad,
                })
            );
            assert_eq!(
                TscDescriptor::decode([0, 1 | (bad << 4) | (1 << 6), 0, 0, 0, 0, 0, 0]),
                Err(MaxwellSpecError::InvalidEnumField {
                    field: "tsc_texture_filter",
                    raw: bad,
                })
            );
        }
        assert_eq!(
            TscDescriptor::decode([0, 1 | (1 << 4), 0, 0, 0, 0, 0, 0]),
            Err(MaxwellSpecError::InvalidEnumField {
                field: "tsc_mipmap_filter",
                raw: 0,
            })
        );
        assert_eq!(
            TscDescriptor::decode([0, 1 | (1 << 4) | (1 << 6) | (3 << 10), 0, 0, 0, 0, 0, 0]),
            Err(MaxwellSpecError::InvalidEnumField {
                field: "tsc_sampler_reduction",
                raw: 3,
            })
        );
    }

    struct ExpectedTicFormat {
        fmt: TextureFormat,
        raw: u8,
        block_w: u8,
        block_h: u8,
        bytes_per_block: u32,
        aspect: super::MaxwellFormatAspect,
        is_compressed: bool,
        channel_count: u8,
    }

    const EXPECTED_TIC_FORMATS: &[ExpectedTicFormat] = {
        use super::MaxwellFormatAspect as A;
        const fn e(
            fmt: TextureFormat,
            raw: u8,
            block: (u8, u8),
            bytes_per_block: u32,
            aspect: A,
            is_compressed: bool,
            channel_count: u8,
        ) -> ExpectedTicFormat {
            ExpectedTicFormat {
                fmt,
                raw,
                block_w: block.0,
                block_h: block.1,
                bytes_per_block,
                aspect,
                is_compressed,
                channel_count,
            }
        }
        &[
            e(
                TextureFormat::R32G32B32A32,
                0x01,
                (1, 1),
                16,
                A::Color,
                false,
                4,
            ),
            e(
                TextureFormat::R16G16B16A16,
                0x03,
                (1, 1),
                8,
                A::Color,
                false,
                4,
            ),
            e(TextureFormat::R32G32, 0x04, (1, 1), 8, A::Color, false, 2),
            e(TextureFormat::A8B8G8R8, 0x08, (1, 1), 4, A::Color, false, 4),
            e(
                TextureFormat::A2B10G10R10,
                0x09,
                (1, 1),
                4,
                A::Color,
                false,
                4,
            ),
            e(TextureFormat::R16G16, 0x0C, (1, 1), 4, A::Color, false, 2),
            e(TextureFormat::R32, 0x0F, (1, 1), 4, A::Color, false, 1),
            e(
                TextureFormat::BC6H_SF16,
                0x10,
                (4, 4),
                16,
                A::Color,
                true,
                3,
            ),
            e(
                TextureFormat::BC6H_UF16,
                0x11,
                (4, 4),
                16,
                A::Color,
                true,
                3,
            ),
            e(TextureFormat::A4B4G4R4, 0x12, (1, 1), 2, A::Color, false, 4),
            e(TextureFormat::A1B5G5R5, 0x14, (1, 1), 2, A::Color, false, 4),
            e(TextureFormat::B5G6R5, 0x15, (1, 1), 2, A::Color, false, 3),
            e(TextureFormat::BC7U, 0x17, (4, 4), 16, A::Color, true, 4),
            e(TextureFormat::G8R8, 0x18, (1, 1), 2, A::Color, false, 2),
            e(TextureFormat::R16, 0x1B, (1, 1), 2, A::Color, false, 1),
            e(TextureFormat::R8, 0x1D, (1, 1), 1, A::Color, false, 1),
            e(TextureFormat::E5B9G9R9, 0x20, (1, 1), 4, A::Color, false, 3),
            e(
                TextureFormat::B10G11R11,
                0x21,
                (1, 1),
                4,
                A::Color,
                false,
                3,
            ),
            e(TextureFormat::DXT1, 0x24, (4, 4), 8, A::Color, true, 4),
            e(TextureFormat::DXT23, 0x25, (4, 4), 16, A::Color, true, 4),
            e(TextureFormat::DXT45, 0x26, (4, 4), 16, A::Color, true, 4),
            e(TextureFormat::DXN1, 0x27, (4, 4), 8, A::Color, true, 1),
            e(TextureFormat::DXN2, 0x28, (4, 4), 16, A::Color, true, 2),
            e(
                TextureFormat::Z24S8,
                0x29,
                (1, 1),
                4,
                A::DepthStencil,
                false,
                2,
            ),
            e(
                TextureFormat::S8Z24,
                0x2B,
                (1, 1),
                4,
                A::DepthStencil,
                false,
                2,
            ),
            e(TextureFormat::Z32, 0x2F, (1, 1), 4, A::Depth, false, 1),
            e(
                TextureFormat::ZF32_X24S8,
                0x30,
                (1, 1),
                8,
                A::DepthStencil,
                false,
                2,
            ),
            e(TextureFormat::Z16, 0x3A, (1, 1), 2, A::Depth, false, 1),
            e(
                TextureFormat::ASTC_2D_4X4,
                0x40,
                (4, 4),
                16,
                A::Color,
                true,
                4,
            ),
            e(
                TextureFormat::ASTC_2D_5X5,
                0x41,
                (5, 5),
                16,
                A::Color,
                true,
                4,
            ),
            e(
                TextureFormat::ASTC_2D_6X6,
                0x42,
                (6, 6),
                16,
                A::Color,
                true,
                4,
            ),
            e(
                TextureFormat::ASTC_2D_8X8,
                0x44,
                (8, 8),
                16,
                A::Color,
                true,
                4,
            ),
            e(
                TextureFormat::ASTC_2D_10X10,
                0x45,
                (10, 10),
                16,
                A::Color,
                true,
                4,
            ),
            e(
                TextureFormat::ASTC_2D_12X12,
                0x46,
                (12, 12),
                16,
                A::Color,
                true,
                4,
            ),
            e(
                TextureFormat::ASTC_2D_5X4,
                0x50,
                (5, 4),
                16,
                A::Color,
                true,
                4,
            ),
            e(
                TextureFormat::ASTC_2D_6X5,
                0x51,
                (6, 5),
                16,
                A::Color,
                true,
                4,
            ),
            e(
                TextureFormat::ASTC_2D_8X6,
                0x52,
                (8, 6),
                16,
                A::Color,
                true,
                4,
            ),
            e(
                TextureFormat::ASTC_2D_10X8,
                0x53,
                (10, 8),
                16,
                A::Color,
                true,
                4,
            ),
            e(
                TextureFormat::ASTC_2D_12X10,
                0x54,
                (12, 10),
                16,
                A::Color,
                true,
                4,
            ),
            e(
                TextureFormat::ASTC_2D_8X5,
                0x55,
                (8, 5),
                16,
                A::Color,
                true,
                4,
            ),
            e(
                TextureFormat::ASTC_2D_10X5,
                0x56,
                (10, 5),
                16,
                A::Color,
                true,
                4,
            ),
            e(
                TextureFormat::ASTC_2D_10X6,
                0x57,
                (10, 6),
                16,
                A::Color,
                true,
                4,
            ),
        ]
    };

    #[test]
    fn texture_format_info_covers_all_known_formats_and_rejects_uncatalogued() {
        use super::{ALL_KNOWN_TEXTURE_FORMATS, MaxwellFormatInfo};

        assert_eq!(ALL_KNOWN_TEXTURE_FORMATS.len(), EXPECTED_TIC_FORMATS.len());
        let mut prev_raw = 0u8;
        for (i, exp) in EXPECTED_TIC_FORMATS.iter().enumerate() {
            assert_eq!(ALL_KNOWN_TEXTURE_FORMATS[i], exp.fmt);
            assert_eq!(exp.fmt.raw(), exp.raw);
            assert!(
                exp.raw > prev_raw,
                "ALL_KNOWN_TEXTURE_FORMATS must be strictly ascending"
            );
            prev_raw = exp.raw;
            assert_eq!(
                exp.fmt.format_info(),
                Some(MaxwellFormatInfo {
                    block_w: exp.block_w,
                    block_h: exp.block_h,
                    bytes_per_block: exp.bytes_per_block,
                    aspect: exp.aspect,
                    is_srgb: false,
                    is_compressed: exp.is_compressed,
                    channel_count: exp.channel_count,
                })
            );
        }
        for code in 1u32..=0x7F {
            let tf = TextureFormat::from_raw(code).unwrap();
            let in_catalog = ALL_KNOWN_TEXTURE_FORMATS.contains(&tf);
            assert_eq!(tf.format_info().is_some(), in_catalog, "code=0x{code:02x}");
        }
    }
}
