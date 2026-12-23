//! Maxwell formats mapped to Vulkan.

use ash::vk;
use viberden_gpu_core::PixelFormat;
use viberden_hw_spec::maxwell::{
    ComponentType, MaxwellRtFormat, MaxwellZetaFormat, RenderTargetNumericClass, TextureFormat,
};
use viberden_shader::ColorOutputType;

use super::Res;
use crate::VkBackendError as E;
use crate::maxwell_3d_state::MaxwellDepthFormat;

/// Typed clear color matching the numeric class of a [`MaxwellRtFormat`] target.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Maxwell3dClearColor {
    /// Floating-point, UNORM, SNORM, or sRGB clear color.
    Float([f32; 4]),
    /// Unsigned integer clear color (`*_UINT`).
    Uint([u32; 4]),
    /// Signed integer clear color (`*_SINT`).
    Sint([i32; 4]),
}

/// Maps all 54 [`MaxwellRtFormat`] hardware variants to their exact Vulkan 1.3 [`vk::Format`].
#[must_use]
pub const fn map_rt_format_to_vk(format: MaxwellRtFormat) -> vk::Format {
    match format {
        MaxwellRtFormat::R32G32B32A32Float | MaxwellRtFormat::R32G32B32X32Float => {
            vk::Format::R32G32B32A32_SFLOAT
        }
        MaxwellRtFormat::R32G32B32A32Sint | MaxwellRtFormat::R32G32B32X32Sint => {
            vk::Format::R32G32B32A32_SINT
        }
        MaxwellRtFormat::R32G32B32A32Uint | MaxwellRtFormat::R32G32B32X32Uint => {
            vk::Format::R32G32B32A32_UINT
        }
        MaxwellRtFormat::R16G16B16A16Unorm => vk::Format::R16G16B16A16_UNORM,
        MaxwellRtFormat::R16G16B16A16Snorm => vk::Format::R16G16B16A16_SNORM,
        MaxwellRtFormat::R16G16B16A16Sint => vk::Format::R16G16B16A16_SINT,
        MaxwellRtFormat::R16G16B16A16Uint => vk::Format::R16G16B16A16_UINT,
        MaxwellRtFormat::R16G16B16A16Float | MaxwellRtFormat::R16G16B16X16Float => {
            vk::Format::R16G16B16A16_SFLOAT
        }
        MaxwellRtFormat::R32G32Float => vk::Format::R32G32_SFLOAT,
        MaxwellRtFormat::R32G32Sint => vk::Format::R32G32_SINT,
        MaxwellRtFormat::R32G32Uint => vk::Format::R32G32_UINT,
        MaxwellRtFormat::A8R8G8B8Unorm | MaxwellRtFormat::X8R8G8B8Unorm => {
            vk::Format::B8G8R8A8_UNORM
        }
        MaxwellRtFormat::A8R8G8B8Srgb | MaxwellRtFormat::X8R8G8B8Srgb => vk::Format::B8G8R8A8_SRGB,
        MaxwellRtFormat::A8B8G8R8Unorm | MaxwellRtFormat::X8B8G8R8Unorm => {
            vk::Format::R8G8B8A8_UNORM
        }
        MaxwellRtFormat::A8B8G8R8Srgb | MaxwellRtFormat::X8B8G8R8Srgb => vk::Format::R8G8B8A8_SRGB,
        MaxwellRtFormat::A8B8G8R8Snorm => vk::Format::R8G8B8A8_SNORM,
        MaxwellRtFormat::A8B8G8R8Sint => vk::Format::R8G8B8A8_SINT,
        MaxwellRtFormat::A8B8G8R8Uint => vk::Format::R8G8B8A8_UINT,
        MaxwellRtFormat::A2B10G10R10Unorm => vk::Format::A2B10G10R10_UNORM_PACK32,
        MaxwellRtFormat::A2B10G10R10Uint => vk::Format::A2B10G10R10_UINT_PACK32,
        MaxwellRtFormat::A2R10G10B10Unorm => vk::Format::A2R10G10B10_UNORM_PACK32,
        MaxwellRtFormat::B10G11R11Float => vk::Format::B10G11R11_UFLOAT_PACK32,
        MaxwellRtFormat::R16G16Unorm => vk::Format::R16G16_UNORM,
        MaxwellRtFormat::R16G16Snorm => vk::Format::R16G16_SNORM,
        MaxwellRtFormat::R16G16Sint => vk::Format::R16G16_SINT,
        MaxwellRtFormat::R16G16Uint => vk::Format::R16G16_UINT,
        MaxwellRtFormat::R16G16Float => vk::Format::R16G16_SFLOAT,
        MaxwellRtFormat::R32Sint => vk::Format::R32_SINT,
        MaxwellRtFormat::R32Uint => vk::Format::R32_UINT,
        MaxwellRtFormat::R32Float => vk::Format::R32_SFLOAT,
        MaxwellRtFormat::R5G6B5Unorm => vk::Format::R5G6B5_UNORM_PACK16,
        MaxwellRtFormat::A1R5G5B5Unorm | MaxwellRtFormat::X1R5G5B5Unorm => {
            vk::Format::A1R5G5B5_UNORM_PACK16
        }
        MaxwellRtFormat::R8G8Unorm => vk::Format::R8G8_UNORM,
        MaxwellRtFormat::R8G8Snorm => vk::Format::R8G8_SNORM,
        MaxwellRtFormat::R8G8Sint => vk::Format::R8G8_SINT,
        MaxwellRtFormat::R8G8Uint => vk::Format::R8G8_UINT,
        MaxwellRtFormat::R16Unorm => vk::Format::R16_UNORM,
        MaxwellRtFormat::R16Snorm => vk::Format::R16_SNORM,
        MaxwellRtFormat::R16Sint => vk::Format::R16_SINT,
        MaxwellRtFormat::R16Uint => vk::Format::R16_UINT,
        MaxwellRtFormat::R16Float => vk::Format::R16_SFLOAT,
        MaxwellRtFormat::R8Unorm => vk::Format::R8_UNORM,
        MaxwellRtFormat::R8Snorm => vk::Format::R8_SNORM,
        MaxwellRtFormat::R8Sint => vk::Format::R8_SINT,
        MaxwellRtFormat::R8Uint => vk::Format::R8_UINT,
    }
}

/// Standard color render-target / `Fermi2D` Vulkan formats pre-queried for `STORAGE_IMAGE` feature
/// support once when the Vulkan session opens, so optimistic async clear/blit snapshots record
/// exact `supports_storage` without forcing a `QueryResidentSurfaces` roundtrip before compute.
pub(crate) const STANDARD_COLOR_RT_VK_FORMATS: &[vk::Format] = &[
    vk::Format::R32G32B32A32_SFLOAT,
    vk::Format::R32G32B32A32_SINT,
    vk::Format::R32G32B32A32_UINT,
    vk::Format::R16G16B16A16_UNORM,
    vk::Format::R16G16B16A16_SNORM,
    vk::Format::R16G16B16A16_SINT,
    vk::Format::R16G16B16A16_UINT,
    vk::Format::R16G16B16A16_SFLOAT,
    vk::Format::R32G32_SFLOAT,
    vk::Format::R32G32_SINT,
    vk::Format::R32G32_UINT,
    vk::Format::B8G8R8A8_UNORM,
    vk::Format::B8G8R8A8_SRGB,
    vk::Format::R8G8B8A8_UNORM,
    vk::Format::R8G8B8A8_SRGB,
    vk::Format::R8G8B8A8_SNORM,
    vk::Format::R8G8B8A8_SINT,
    vk::Format::R8G8B8A8_UINT,
    vk::Format::A2B10G10R10_UNORM_PACK32,
    vk::Format::A2B10G10R10_UINT_PACK32,
    vk::Format::A2R10G10B10_UNORM_PACK32,
    vk::Format::B10G11R11_UFLOAT_PACK32,
    vk::Format::R16G16_UNORM,
    vk::Format::R16G16_SNORM,
    vk::Format::R16G16_SINT,
    vk::Format::R16G16_UINT,
    vk::Format::R16G16_SFLOAT,
    vk::Format::R32_SINT,
    vk::Format::R32_UINT,
    vk::Format::R32_SFLOAT,
    vk::Format::R5G6B5_UNORM_PACK16,
    vk::Format::A1R5G5B5_UNORM_PACK16,
    vk::Format::R8G8_UNORM,
    vk::Format::R8G8_SNORM,
    vk::Format::R8G8_SINT,
    vk::Format::R8G8_UINT,
    vk::Format::R16_UNORM,
    vk::Format::R16_SNORM,
    vk::Format::R16_SINT,
    vk::Format::R16_UINT,
    vk::Format::R16_SFLOAT,
    vk::Format::R8_UNORM,
    vk::Format::R8_SNORM,
    vk::Format::R8_SINT,
    vk::Format::R8_UINT,
];

/// Explicit reason why a guest Maxwell format from `viberden-hw-spec` has no host Vulkan mapping yet.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum UnsupportedHostFormatReason {
    /// Guest Zeta format (`Z16Unorm`, `X8Z24Unorm`, `V8Z24Unorm`) lacks host pack/unpack support.
    ZetaFormatNotImplemented,
    /// Guest TIC texture format, component type, or sRGB mode is not yet supported by the 2D uploader.
    TicFormatNotImplemented,
}

/// Maps a guest [`MaxwellZetaFormat`] from `viberden-hw-spec` to its host [`MaxwellDepthFormat`],
/// or returns an explicit [`UnsupportedHostFormatReason`].
pub const fn map_zeta_format_to_host_depth(
    format: MaxwellZetaFormat,
) -> Result<MaxwellDepthFormat, UnsupportedHostFormatReason> {
    match format {
        MaxwellZetaFormat::Z24UnormS8Uint
        | MaxwellZetaFormat::S8Z24Unorm
        | MaxwellZetaFormat::X8Z24Unorm
        | MaxwellZetaFormat::V8Z24Unorm => Ok(MaxwellDepthFormat::D24UnormS8Uint),
        // `f32` holds every 16-bit depth value, so one host format serves both.
        MaxwellZetaFormat::Z32Float
        | MaxwellZetaFormat::Z16Unorm
        | MaxwellZetaFormat::S8Uint
        | MaxwellZetaFormat::Z32FloatX24S8Uint => Ok(MaxwellDepthFormat::D32SfloatS8Uint),
    }
}

/// Maps a guest Maxwell TIC [`TextureFormat`] + component types + sRGB flag to its host
/// [`vk::Format`], or returns an explicit [`UnsupportedHostFormatReason`].
#[expect(
    clippy::too_many_lines,
    reason = "single exhaustive const format lookup table covering Tegra Maxwell/Ampere TIC formats"
)]
pub const fn map_tic_format_to_vk(
    format: TextureFormat,
    component_types: [ComponentType; 4],
    srgb: bool,
) -> Result<vk::Format, UnsupportedHostFormatReason> {
    let [c0, c1, c2, c3] = component_types;
    let uniform_ct = matches!(
        (c0, c1, c2, c3),
        (
            ComponentType::Unorm,
            ComponentType::Unorm,
            ComponentType::Unorm,
            ComponentType::Unorm,
        ) | (
            ComponentType::Snorm,
            ComponentType::Snorm,
            ComponentType::Snorm,
            ComponentType::Snorm,
        ) | (
            ComponentType::Uint,
            ComponentType::Uint,
            ComponentType::Uint,
            ComponentType::Uint,
        ) | (
            ComponentType::Sint,
            ComponentType::Sint,
            ComponentType::Sint,
            ComponentType::Sint,
        ) | (
            ComponentType::Float,
            ComponentType::Float,
            ComponentType::Float,
            ComponentType::Float,
        )
    );
    // Standard Tegra Maxwell/Ampere TIC formats mapped to Vulkan 1.3 baseline-guaranteed formats.
    // Integer TIC formats (`UINT`/`SINT`) propagate via `uint_tex_mask`/`sint_tex_mask` so SPIR-V
    // `OpTypeImage` matches the host image view type. Packed depth-stencil formats convert their
    // depth channel to `D32_SFLOAT` on CPU upload for NVIDIA+AMD parity.
    match format.raw() {
        0x07 | 0x08 if uniform_ct => match (c0, srgb) {
            // X8B8G8R8 / A8B8G8R8
            (ComponentType::Unorm, true) => Ok(vk::Format::R8G8B8A8_SRGB),
            (ComponentType::Unorm, false) => Ok(vk::Format::R8G8B8A8_UNORM),
            (ComponentType::Snorm, false) => Ok(vk::Format::R8G8B8A8_SNORM),
            (ComponentType::Uint, false) => Ok(vk::Format::R8G8B8A8_UINT),
            (ComponentType::Sint, false) => Ok(vk::Format::R8G8B8A8_SINT),
            _ => Err(UnsupportedHostFormatReason::TicFormatNotImplemented),
        },
        0x1D if uniform_ct && !srgb => match c0 {
            // R8
            ComponentType::Unorm => Ok(vk::Format::R8_UNORM),
            ComponentType::Snorm => Ok(vk::Format::R8_SNORM),
            ComponentType::Uint => Ok(vk::Format::R8_UINT),
            ComponentType::Sint => Ok(vk::Format::R8_SINT),
            _ => Err(UnsupportedHostFormatReason::TicFormatNotImplemented),
        },
        0x18 if uniform_ct && !srgb => match c0 {
            // G8R8
            ComponentType::Unorm => Ok(vk::Format::R8G8_UNORM),
            ComponentType::Snorm => Ok(vk::Format::R8G8_SNORM),
            ComponentType::Uint => Ok(vk::Format::R8G8_UINT),
            ComponentType::Sint => Ok(vk::Format::R8G8_SINT),
            _ => Err(UnsupportedHostFormatReason::TicFormatNotImplemented),
        },
        // B5G6R5 (Maxwell LSB=R[4:0], G[10:5], MSB=B[15:11] == VK_FORMAT_B5G6R5_UNORM_PACK16).
        0x15 if uniform_ct && matches!(c0, ComponentType::Unorm) && !srgb => {
            Ok(vk::Format::B5G6R5_UNORM_PACK16)
        }
        // A4B4G4R4 and A1B5G5R5 use the packed formats every Vulkan device samples; their channels
        // sit in other places there, which `tic_host_swizzle` undoes.
        0x12 if uniform_ct && matches!(c0, ComponentType::Unorm) && !srgb => {
            Ok(vk::Format::B4G4R4A4_UNORM_PACK16)
        }
        0x14 if uniform_ct && matches!(c0, ComponentType::Unorm) && !srgb => {
            Ok(vk::Format::A1R5G5B5_UNORM_PACK16)
        }
        0x1B if uniform_ct && !srgb => match c0 {
            // R16
            ComponentType::Unorm => Ok(vk::Format::R16_UNORM),
            ComponentType::Snorm => Ok(vk::Format::R16_SNORM),
            ComponentType::Uint => Ok(vk::Format::R16_UINT),
            ComponentType::Sint => Ok(vk::Format::R16_SINT),
            ComponentType::Float => Ok(vk::Format::R16_SFLOAT),
            _ => Err(UnsupportedHostFormatReason::TicFormatNotImplemented),
        },
        0x0C if uniform_ct && !srgb => match c0 {
            // R16G16
            ComponentType::Unorm => Ok(vk::Format::R16G16_UNORM),
            ComponentType::Snorm => Ok(vk::Format::R16G16_SNORM),
            ComponentType::Uint => Ok(vk::Format::R16G16_UINT),
            ComponentType::Sint => Ok(vk::Format::R16G16_SINT),
            ComponentType::Float => Ok(vk::Format::R16G16_SFLOAT),
            _ => Err(UnsupportedHostFormatReason::TicFormatNotImplemented),
        },
        0x03 if uniform_ct && !srgb => match c0 {
            // R16G16B16A16
            ComponentType::Unorm => Ok(vk::Format::R16G16B16A16_UNORM),
            ComponentType::Snorm => Ok(vk::Format::R16G16B16A16_SNORM),
            ComponentType::Uint => Ok(vk::Format::R16G16B16A16_UINT),
            ComponentType::Sint => Ok(vk::Format::R16G16B16A16_SINT),
            ComponentType::Float => Ok(vk::Format::R16G16B16A16_SFLOAT),
            _ => Err(UnsupportedHostFormatReason::TicFormatNotImplemented),
        },
        0x0F if uniform_ct && !srgb => match c0 {
            // R32
            ComponentType::Float => Ok(vk::Format::R32_SFLOAT),
            ComponentType::Uint => Ok(vk::Format::R32_UINT),
            ComponentType::Sint => Ok(vk::Format::R32_SINT),
            _ => Err(UnsupportedHostFormatReason::TicFormatNotImplemented),
        },
        0x04 if uniform_ct && !srgb => match c0 {
            // R32G32
            ComponentType::Float => Ok(vk::Format::R32G32_SFLOAT),
            ComponentType::Uint => Ok(vk::Format::R32G32_UINT),
            ComponentType::Sint => Ok(vk::Format::R32G32_SINT),
            _ => Err(UnsupportedHostFormatReason::TicFormatNotImplemented),
        },
        0x01 if uniform_ct && !srgb => match c0 {
            // R32G32B32A32
            ComponentType::Float => Ok(vk::Format::R32G32B32A32_SFLOAT),
            ComponentType::Uint => Ok(vk::Format::R32G32B32A32_UINT),
            ComponentType::Sint => Ok(vk::Format::R32G32B32A32_SINT),
            _ => Err(UnsupportedHostFormatReason::TicFormatNotImplemented),
        },
        0x09 if uniform_ct && !srgb => match c0 {
            // A2B10G10R10
            ComponentType::Unorm => Ok(vk::Format::A2B10G10R10_UNORM_PACK32),
            ComponentType::Uint => Ok(vk::Format::A2B10G10R10_UINT_PACK32),
            _ => Err(UnsupportedHostFormatReason::TicFormatNotImplemented),
        },
        0x21 if uniform_ct && matches!(c0, ComponentType::Float) && !srgb => {
            Ok(vk::Format::B10G11R11_UFLOAT_PACK32)
        }
        0x20 if uniform_ct && matches!(c0, ComponentType::Float) && !srgb => {
            Ok(vk::Format::E5B9G9R9_UFLOAT_PACK32)
        }
        // Native depth formats (Vibeden format_lookup_table.cpp:154-182):
        0x2F if !srgb
            && matches!(
                (c0, c1, c2, c3),
                (
                    ComponentType::Float,
                    ComponentType::Float,
                    ComponentType::Float,
                    ComponentType::Float,
                ) | (
                    ComponentType::Float,
                    ComponentType::Uint,
                    ComponentType::Uint,
                    ComponentType::Uint,
                )
            ) =>
        {
            Ok(vk::Format::D32_SFLOAT)
        }
        // Depth with stencil (`Z24S8` 0x29 / `G24R8` 0x0E): depth in bits [31:8], converted to f32.
        0x0E | 0x29
            if !srgb
                && matches!(
                    (c0, c1),
                    (
                        ComponentType::Uint | ComponentType::Unorm,
                        ComponentType::Unorm
                    )
                ) =>
        {
            Ok(vk::Format::D32_SFLOAT)
        }
        // Switch 2 shadow depth X8Z24 (TIC format 42 / 0x2A, Vibeden commit 040a1788):
        // bits [23:0] hold UNORM24 depth (same bit layout as S8Z24), converted to D32_SFLOAT on
        // CPU upload so both NVIDIA and AMD remain valid without native D24 support.
        0x2A if !srgb
            && matches!(
                (c0, c1, c2, c3),
                (
                    ComponentType::Unorm,
                    ComponentType::Unorm | ComponentType::Uint,
                    ComponentType::Unorm,
                    ComponentType::Unorm,
                ) | (
                    ComponentType::Unorm,
                    ComponentType::Uint,
                    ComponentType::Uint,
                    ComponentType::Uint,
                )
            ) =>
        {
            Ok(vk::Format::D32_SFLOAT)
        }
        // Depth with stencil (`S8Z24` 0x2B / `G8R24` 0x0D): depth in bits [23:0], converted to f32.
        0x0D | 0x2B
            if !srgb
                && matches!(
                    (c0, c1),
                    (
                        ComponentType::Unorm,
                        ComponentType::Uint | ComponentType::Unorm
                    )
                ) =>
        {
            Ok(vk::Format::D32_SFLOAT)
        }
        // 64-bit depth+stencil (`Z32_X24S8` 0x30 / `R32B24G8` 0x05): f32 depth in bytes [0..4].
        0x05 | 0x30
            if !srgb
                && matches!(
                    (c0, c1),
                    (
                        ComponentType::Float,
                        ComponentType::Uint | ComponentType::Unorm | ComponentType::Float,
                    )
                ) =>
        {
            Ok(vk::Format::D32_SFLOAT)
        }
        0x3A if !srgb
            && matches!(
                (c0, c1, c2, c3),
                (
                    ComponentType::Unorm,
                    ComponentType::Unorm,
                    ComponentType::Unorm,
                    ComponentType::Unorm,
                ) | (
                    ComponentType::Unorm,
                    ComponentType::Uint,
                    ComponentType::Uint,
                    ComponentType::Uint,
                )
            ) =>
        {
            Ok(vk::Format::D16_UNORM)
        }
        // BC1-BC7 block-compressed and ASTC 2D LDR formats.
        0x10 | 0x11 | 0x17 | 0x24..=0x28 | 0x40..=0x42 | 0x44..=0x46 | 0x50..=0x57 => {
            map_tic_compressed_format_to_vk(format.raw(), c0, uniform_ct, srgb)
        }
        _ => Err(UnsupportedHostFormatReason::TicFormatNotImplemented),
    }
}

const fn map_tic_compressed_format_to_vk(
    raw: u8,
    c0: ComponentType,
    uniform_ct: bool,
    srgb: bool,
) -> Result<vk::Format, UnsupportedHostFormatReason> {
    if !uniform_ct {
        return Err(UnsupportedHostFormatReason::TicFormatNotImplemented);
    }
    match raw {
        0x24 if matches!(c0, ComponentType::Unorm) => Ok(if srgb {
            vk::Format::BC1_RGBA_SRGB_BLOCK
        } else {
            vk::Format::BC1_RGBA_UNORM_BLOCK
        }),
        0x25 if matches!(c0, ComponentType::Unorm) => Ok(if srgb {
            vk::Format::BC2_SRGB_BLOCK
        } else {
            vk::Format::BC2_UNORM_BLOCK
        }),
        0x26 if matches!(c0, ComponentType::Unorm) => Ok(if srgb {
            vk::Format::BC3_SRGB_BLOCK
        } else {
            vk::Format::BC3_UNORM_BLOCK
        }),
        0x27 if !srgb => match c0 {
            ComponentType::Unorm => Ok(vk::Format::BC4_UNORM_BLOCK),
            ComponentType::Snorm => Ok(vk::Format::BC4_SNORM_BLOCK),
            _ => Err(UnsupportedHostFormatReason::TicFormatNotImplemented),
        },
        0x28 if !srgb => match c0 {
            ComponentType::Unorm => Ok(vk::Format::BC5_UNORM_BLOCK),
            ComponentType::Snorm => Ok(vk::Format::BC5_SNORM_BLOCK),
            _ => Err(UnsupportedHostFormatReason::TicFormatNotImplemented),
        },
        0x10 if matches!(c0, ComponentType::Float) && !srgb => Ok(vk::Format::BC6H_SFLOAT_BLOCK),
        0x11 if matches!(c0, ComponentType::Float) && !srgb => Ok(vk::Format::BC6H_UFLOAT_BLOCK),
        0x17 if matches!(c0, ComponentType::Unorm) => Ok(if srgb {
            vk::Format::BC7_SRGB_BLOCK
        } else {
            vk::Format::BC7_UNORM_BLOCK
        }),
        0x40..=0x42 | 0x44..=0x46 | 0x50..=0x57 if matches!(c0, ComponentType::Unorm) => {
            Ok(if srgb {
                vk::Format::R8G8B8A8_SRGB
            } else {
                vk::Format::R8G8B8A8_UNORM
            })
        }
        _ => Err(UnsupportedHostFormatReason::TicFormatNotImplemented),
    }
}

/// Returns `true` for the 14 standard Maxwell ASTC 2D TIC formats (`0x40..0x46`, `0x50..0x57`).
#[must_use]
pub const fn is_astc_2d_tic_format(format: TextureFormat) -> bool {
    matches!(format.raw(), 0x40..=0x42 | 0x44..=0x46 | 0x50..=0x57)
}

/// Returns `true` for BC1–BC7 block-compressed [`vk::Format`]s (gated by `textureCompressionBC`).
#[must_use]
pub const fn is_bc_vk_format(format: vk::Format) -> bool {
    matches!(
        format,
        vk::Format::BC1_RGBA_UNORM_BLOCK
            | vk::Format::BC1_RGBA_SRGB_BLOCK
            | vk::Format::BC2_UNORM_BLOCK
            | vk::Format::BC2_SRGB_BLOCK
            | vk::Format::BC3_UNORM_BLOCK
            | vk::Format::BC3_SRGB_BLOCK
            | vk::Format::BC4_UNORM_BLOCK
            | vk::Format::BC4_SNORM_BLOCK
            | vk::Format::BC5_UNORM_BLOCK
            | vk::Format::BC5_SNORM_BLOCK
            | vk::Format::BC6H_UFLOAT_BLOCK
            | vk::Format::BC6H_SFLOAT_BLOCK
            | vk::Format::BC7_UNORM_BLOCK
            | vk::Format::BC7_SRGB_BLOCK
    )
}

/// Returns the Vulkan image aspect mask for sampling a Maxwell TIC [`TextureFormat`].
#[must_use]
pub const fn tic_format_aspect(format: TextureFormat) -> vk::ImageAspectFlags {
    match format.raw() {
        0x05 | 0x0D | 0x0E | 0x29 | 0x2A | 0x2B | 0x2F | 0x30 | 0x3A => vk::ImageAspectFlags::DEPTH,
        _ => vk::ImageAspectFlags::COLOR,
    }
}

/// Returns the SPIR-V fragment color output type matching `format`.
#[must_use]
pub const fn color_output_type_for_rt(format: MaxwellRtFormat) -> ColorOutputType {
    match format.numeric() {
        RenderTargetNumericClass::Uint => ColorOutputType::Uint,
        RenderTargetNumericClass::Sint => ColorOutputType::Sint,
        RenderTargetNumericClass::Float
        | RenderTargetNumericClass::Unorm
        | RenderTargetNumericClass::Snorm
        | RenderTargetNumericClass::Srgb => ColorOutputType::Float,
    }
}

/// Converts a legacy [`PixelFormat`] (`Rgba8Unorm`/`Bgra8Unorm`) into [`MaxwellRtFormat`].
pub const fn pixel_format_to_maxwell_rt(format: PixelFormat) -> Res<MaxwellRtFormat> {
    match format {
        PixelFormat::Rgba8Unorm => Ok(MaxwellRtFormat::A8B8G8R8Unorm),
        PixelFormat::Bgra8Unorm => Ok(MaxwellRtFormat::A8R8G8B8Unorm),
        _ => Err(E::UnsupportedSwapchainFormat(format)),
    }
}

pub(crate) const fn map_target_format(format: PixelFormat) -> Res<vk::Format> {
    match format {
        PixelFormat::Rgba8Unorm => Ok(vk::Format::R8G8B8A8_UNORM),
        PixelFormat::Bgra8Unorm => Ok(vk::Format::B8G8R8A8_UNORM),
        _ => Err(E::UnsupportedSwapchainFormat(format)),
    }
}

pub(super) fn clear_color_to_vk(
    clear_color: Maxwell3dClearColor,
    format: MaxwellRtFormat,
) -> Res<vk::ClearColorValue> {
    match (clear_color, format.numeric()) {
        (Maxwell3dClearColor::Uint(uint32), RenderTargetNumericClass::Uint) => {
            Ok(vk::ClearColorValue { uint32 })
        }
        (Maxwell3dClearColor::Sint(int32), RenderTargetNumericClass::Sint) => {
            Ok(vk::ClearColorValue { int32 })
        }
        (
            Maxwell3dClearColor::Float(float32),
            RenderTargetNumericClass::Float
            | RenderTargetNumericClass::Unorm
            | RenderTargetNumericClass::Snorm
            | RenderTargetNumericClass::Srgb,
        ) => Ok(vk::ClearColorValue { float32 }),
        _ => Err(E::RecorderStateViolation("clear_color_type_mismatch")),
    }
}
