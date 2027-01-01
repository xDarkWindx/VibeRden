//! Texture and sampler descriptors, and the texel data they describe.

use crate::maxwell_3d::TexelWindow;
use std::sync::Arc;

use ash::vk;
use viberden_gpu_core::PixelFormat;
use viberden_gpu_core::maxwell::{
    BlockLinearSubrect, BlockLinearSurfaceDesc, DEFAULT_MAX_SURFACE_BYTES, GpuExecError,
    GpuMemoryBus, Maxwell3dDescriptorPool, block_linear_footprint_bytes,
    unswizzle_subrect_with_gob_swap,
};
use viberden_hw_spec::maxwell::{
    DepthCompareFunc, MaxwellFormatAspect, MaxwellFormatInfo, SamplerReduction, SwizzleSource,
    TextureFilter, TextureFormat, TextureMipmapFilter, TextureType, TicDescriptor,
    TicHeaderVersion, TscDescriptor, WrapMode,
};
use viberden_shader::{ShaderStage, TexTarget};
use viberden_types::{ByteLen, GpuVAddr};

use super::spare_buffers::{SpareBuffers, Texels};
use crate::maxwell_3d::{
    is_astc_2d_tic_format, is_bc_vk_format, map_tic_format_to_vk, tic_format_aspect,
    validate_texture_view_geometry,
};
use crate::maxwell_3d_state::{
    CompareOp, Maxwell3dAddressMode, Maxwell3dBorderColor, Maxwell3dFilter, Maxwell3dMipCopyRegion,
    Maxwell3dMipmapMode, Maxwell3dSamplerConfig, SampleGrid,
};

/// Maximum RGBA8 pre-decoded ASTC 2D surface budget (`128 MiB`, accommodating 4K RGBA8 = `64 MiB`
/// with mip chain while bounding host RAM against OOM, `#292 [D1]`).
pub const MAX_ASTC_DECODED_SURFACE_BYTES: usize = 128 * 1024 * 1024;

/// Largest single texture the decode cache keeps; the cache total follows [`CacheBudget`]. Every
/// surface the backend accepts fits: one that did not would be read from guest RAM and uploaded
/// again on every draw.
pub(super) const MAX_CACHEABLE_TEXTURE_BYTES: usize = DEFAULT_MAX_SURFACE_BYTES;

/// Size of one Maxwell TIC or TSC descriptor in bytes (8 `u32` words).
pub(super) const DESCRIPTOR_BYTES: u64 = 32;

/// Decoded guest texture ready for upload into [`Maxwell3dVkSession`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DecodedTexture2d {
    pub stage: ShaderStage,
    pub slot: u32,
    pub width: u32,
    pub height: u32,
    pub depth: u32,
    /// Layers of the image, all of which are in `pixels`.
    pub array_layers: u32,
    /// How many of them the program reads, from the first on.
    pub view_layers: u32,
    pub mip_levels: u32,
    pub target: TexTarget,
    pub format: PixelFormat,
    pub vk_format: vk::Format,
    pub is_bc: bool,
    pub is_texel_buffer: bool,
    /// Where the texels of a buffer texture are when the GPU wrote them. `pixels` is empty then.
    pub(crate) texel_window: Option<TexelWindow>,
    pub aspect: vk::ImageAspectFlags,
    pub swizzle: [vk::ComponentSwizzle; 4],
    pub mip_regions: Arc<[Maxwell3dMipCopyRegion]>,
    pub normalized_coords: bool,
    /// Samples of a pixel across and down, when the shader names the sample it reads.
    pub sample_grid: Option<SampleGrid>,
    pub guest_range: Option<viberden_gpu_core::GpuVAddrRange>,
    pub guest_ranges: Arc<[viberden_gpu_core::GpuVAddrRange]>,
    pub content_id: u64,
    pub pixels: Texels,
    pub astc_gpu_block_dims: Option<(u32, u32)>,
    pub sampler: Maxwell3dSamplerConfig,
}

fn map_tsc_filter(filter: TextureFilter) -> Maxwell3dFilter {
    match filter {
        TextureFilter::Nearest => Maxwell3dFilter::Nearest,
        TextureFilter::Linear => Maxwell3dFilter::Linear,
    }
}

fn map_tsc_mipmap_mode(filter: TextureMipmapFilter) -> Maxwell3dMipmapMode {
    match filter {
        TextureMipmapFilter::None | TextureMipmapFilter::Nearest => Maxwell3dMipmapMode::Nearest,
        TextureMipmapFilter::Linear => Maxwell3dMipmapMode::Linear,
    }
}

fn map_tsc_wrap(mode: WrapMode, is_linear: bool) -> Result<Maxwell3dAddressMode, GpuExecError> {
    match mode {
        WrapMode::Wrap => Ok(Maxwell3dAddressMode::Repeat),
        WrapMode::Mirror => Ok(Maxwell3dAddressMode::MirroredRepeat),
        WrapMode::ClampToEdge => Ok(Maxwell3dAddressMode::ClampToEdge),
        // Per Vibeden `maxwell_to_vk.cpp:65-71` (GL_CLAMP): Linear -> ClampToBorder, Nearest -> ClampToEdge.
        WrapMode::Clamp => {
            if is_linear {
                Ok(Maxwell3dAddressMode::ClampToBorder)
            } else {
                Ok(Maxwell3dAddressMode::ClampToEdge)
            }
        }
        WrapMode::Border => Ok(Maxwell3dAddressMode::ClampToBorder),
        WrapMode::MirrorOnceClampToEdge | WrapMode::MirrorOnceClampOgl => {
            Ok(Maxwell3dAddressMode::MirrorClampToEdge)
        }
        WrapMode::MirrorOnceBorder => Err(GpuExecError::UnsupportedOp {
            op: "maxwell3d_tsc_mirror_once_border_unsupported",
        }),
    }
}

pub(super) fn map_tsc_compare_op(func: DepthCompareFunc) -> CompareOp {
    match func {
        DepthCompareFunc::Never => CompareOp::Never,
        DepthCompareFunc::Less => CompareOp::Less,
        DepthCompareFunc::Equal => CompareOp::Equal,
        DepthCompareFunc::LessEqual => CompareOp::LessOrEqual,
        DepthCompareFunc::Greater => CompareOp::Greater,
        DepthCompareFunc::NotEqual => CompareOp::NotEqual,
        DepthCompareFunc::GreaterEqual => CompareOp::GreaterOrEqual,
        DepthCompareFunc::Always => CompareOp::Always,
    }
}

fn map_tsc_border_color(
    bits: [u32; 4],
    srgb_conversion: bool,
    srgb_border_rgb: [u8; 3],
    uses_border: bool,
) -> Result<Maxwell3dBorderColor, GpuExecError> {
    if !uses_border {
        return Ok(Maxwell3dBorderColor::FloatTransparentBlack);
    }
    let zero = 0.0_f32.to_bits();
    let one = 1.0_f32.to_bits();
    let color = if bits == [zero, zero, zero, zero] {
        Maxwell3dBorderColor::FloatTransparentBlack
    } else if bits == [zero, zero, zero, one] {
        Maxwell3dBorderColor::FloatOpaqueBlack
    } else if bits == [one, one, one, one] {
        Maxwell3dBorderColor::FloatOpaqueWhite
    } else if bits == [0, 0, 0, 1] {
        Maxwell3dBorderColor::IntOpaqueBlack
    } else if bits == [1, 1, 1, 1] {
        Maxwell3dBorderColor::IntOpaqueWhite
    } else {
        return Err(GpuExecError::UnsupportedOp {
            op: "maxwell3d_tsc_custom_border_color",
        });
    };
    if srgb_conversion {
        let srgb_ok = match color {
            Maxwell3dBorderColor::FloatTransparentBlack
            | Maxwell3dBorderColor::FloatOpaqueBlack => srgb_border_rgb == [0, 0, 0],
            Maxwell3dBorderColor::FloatOpaqueWhite => srgb_border_rgb == [255, 255, 255],
            Maxwell3dBorderColor::IntTransparentBlack
            | Maxwell3dBorderColor::IntOpaqueBlack
            | Maxwell3dBorderColor::IntOpaqueWhite => false,
        };
        if !srgb_ok {
            return Err(GpuExecError::UnsupportedOp {
                op: "maxwell3d_tsc_custom_border_color",
            });
        }
    }
    Ok(color)
}

/// Matches NVIDIA `g80_max_anisotropy` (`rnndb g80_defs.xml`, Mesa `nv50_state.c`).
pub(super) fn map_tsc_max_anisotropy(raw: u8) -> f32 {
    match raw {
        0 => 1.0,
        1 => 2.0,
        2 => 4.0,
        3 => 6.0,
        4 => 8.0,
        5 => 10.0,
        6 => 12.0,
        _ => 16.0,
    }
}

pub(crate) fn build_sampler_from_tsc(
    tsc: &TscDescriptor,
) -> Result<Maxwell3dSamplerConfig, GpuExecError> {
    let reduction = match tsc.reduction {
        SamplerReduction::WeightedAverage => crate::Maxwell3dSamplerReduction::WeightedAverage,
        SamplerReduction::Min => crate::Maxwell3dSamplerReduction::Min,
        SamplerReduction::Max => crate::Maxwell3dSamplerReduction::Max,
    };
    // Per Vibeden `vk_texture_cache.cpp:4211-4219` (#280 [D4]), `WrapMode::Clamp` uses mag_filter.
    let is_linear = tsc.mag_filter == TextureFilter::Linear;
    let address_u = map_tsc_wrap(tsc.wrap[0], is_linear)?;
    let address_v = map_tsc_wrap(tsc.wrap[1], is_linear)?;
    let address_w = map_tsc_wrap(tsc.wrap[2], is_linear)?;
    let uses_border = matches!(address_u, Maxwell3dAddressMode::ClampToBorder)
        || matches!(address_v, Maxwell3dAddressMode::ClampToBorder)
        || matches!(address_w, Maxwell3dAddressMode::ClampToBorder);
    let border_color = map_tsc_border_color(
        tsc.border_color_bits,
        tsc.srgb_conversion,
        tsc.srgb_border_rgb,
        uses_border,
    )?;
    let (min_lod, max_lod) = if tsc.mipmap_filter == TextureMipmapFilter::None {
        // Vulkan requires maxLod >= minLod; Tegra disables mipmapping by clamping
        // to [0.0, 0.25] regardless of min_lod_clamp (matches Vibeden vk_texture_cache.cpp).
        (0.0f32, 0.25f32)
    } else {
        let min = f32::from(tsc.min_lod_clamp_q4_8) / 256.0;
        let max = (f32::from(tsc.max_lod_clamp_q4_8) / 256.0).max(min);
        (min, max)
    };
    let mip_lod_bias = f32::from(tsc.mip_lod_bias_q5_8) / 256.0;
    let compare_op = tsc
        .depth_compare_enabled
        .then(|| map_tsc_compare_op(tsc.depth_compare_func));
    Ok(Maxwell3dSamplerConfig {
        min_filter: map_tsc_filter(tsc.min_filter),
        mag_filter: map_tsc_filter(tsc.mag_filter),
        mipmap_mode: map_tsc_mipmap_mode(tsc.mipmap_filter),
        address_u,
        address_v,
        address_w,
        mip_lod_bias_bits: mip_lod_bias.to_bits(),
        min_lod_bits: min_lod.to_bits(),
        max_lod_bits: max_lod.to_bits(),
        compare_op,
        max_anisotropy_bits: map_tsc_max_anisotropy(tsc.max_anisotropy_raw).to_bits(),
        border_color,
        reduction,
    })
}

fn map_tic_swizzle(src: SwizzleSource) -> vk::ComponentSwizzle {
    match src {
        SwizzleSource::Zero => vk::ComponentSwizzle::ZERO,
        SwizzleSource::R => vk::ComponentSwizzle::R,
        SwizzleSource::G => vk::ComponentSwizzle::G,
        SwizzleSource::B => vk::ComponentSwizzle::B,
        SwizzleSource::A => vk::ComponentSwizzle::A,
        SwizzleSource::OneInt | SwizzleSource::OneFloat => vk::ComponentSwizzle::ONE,
    }
}

pub(super) const fn map_tic_texture_type(tt: TextureType) -> TexTarget {
    match tt {
        TextureType::Texture1D | TextureType::Texture1DBuffer => TexTarget::Color1D,
        TextureType::Texture1DArray => TexTarget::ColorArray1D,
        TextureType::Texture2D | TextureType::Texture2DNoMipmap => TexTarget::Color2D,
        TextureType::Texture2DArray => TexTarget::ColorArray2D,
        TextureType::Texture3D => TexTarget::Color3D,
        TextureType::TextureCubemap => TexTarget::ColorCube,
        TextureType::TextureCubeArray => TexTarget::ColorArrayCube,
    }
}

pub(super) const fn ceil_div_u32(n: u32, d: u32) -> u32 {
    if d <= 1 {
        return n;
    }
    match n.saturating_add(d.saturating_sub(1)).checked_div(d) {
        Some(q) => q,
        None => n,
    }
}

/// Matches Tegra X1 `AdjustTileSize` (`Vibeden util.cpp:80-94`): shrinks `shift` while
/// `unit_factor << (shift - 1) >= dimension` (`unit_factor = 8` for GOB height, `1` for depth).
pub(super) fn adjust_tile_size(shift: u8, unit_factor: u32, dimension: u32) -> u8 {
    let mut s = shift.min(5);
    for _ in 0..5 {
        if s == 0 || (unit_factor << s.saturating_sub(1)) < dimension {
            break;
        }
        s = s.saturating_sub(1);
    }
    s
}

/// Matches Tegra X1 `AlignLayerSize` (`Vibeden util.cpp:299-318`, `tegra_swizzle`):
/// uses **pixel height** (`base_height`), not block rows. When `tile_width_in_gobs > 0`, aligns to
/// `512 << (tile_width_in_gobs + base_height_log2 + base_depth_log2)` per Ryujinx `SizeCalculator`.
fn align_layer_size_with_tile_width(
    size_bytes: u64,
    base_height: u32,
    base_depth: u32,
    base_height_log2: u8,
    base_depth_log2: u8,
    tile_width_in_gobs: u8,
) -> Result<u64, GpuExecError> {
    let block_shift = if tile_width_in_gobs > 0 {
        9u32.saturating_add(u32::from(tile_width_in_gobs))
            .saturating_add(u32::from(base_height_log2))
            .saturating_add(u32::from(base_depth_log2))
    } else {
        let bh = adjust_tile_size(base_height_log2, 8, base_height);
        let bd = adjust_tile_size(base_depth_log2, 1, base_depth);
        9u32.saturating_add(u32::from(bh))
            .saturating_add(u32::from(bd))
    };
    let align = 1u64
        .checked_shl(block_shift)
        .ok_or(GpuExecError::InvalidSurface("maxwell3d_tic_size_overflow"))?;
    let rem = size_bytes.checked_rem(align).unwrap_or(0);
    if rem == 0 {
        Ok(size_bytes)
    } else {
        size_bytes
            .checked_add(align.saturating_sub(rem))
            .ok_or(GpuExecError::InvalidSurface("maxwell3d_tic_size_overflow"))
    }
}

/// Computes the block-linear horizontal stride in bytes for a mip level with `tile_width_in_gobs`
/// (`Vibeden util.cpp:191-232` / `decoders.cpp:188`). Small mip levels drop tile-width alignment
/// back to 1 GOB (64 B).
#[expect(
    clippy::too_many_arguments,
    reason = "matches Tegra X1 GobSize/IsSmallerThanGobSize/StrideAlignment parameters directly"
)]
#[expect(clippy::similar_names, reason = "gob_w and gob_h are hardware terms")]
fn align_row_bytes_for_tile_width(
    bx: u32,
    by: u32,
    depth: u32,
    bytes_per_block: u32,
    row_bytes: u32,
    base_height_log2: u8,
    base_depth_log2: u8,
    is_3d: bool,
    tile_width_in_gobs: u8,
) -> Result<u32, GpuExecError> {
    if tile_width_in_gobs == 0 {
        return Ok(row_bytes);
    }
    let tws = u32::from(tile_width_in_gobs);
    let bpp_log2 = bytes_per_block.trailing_zeros();
    let gob_w_shift = 6u32.saturating_sub(bpp_log2).saturating_add(tws);
    let gob_h_shift = 3u32.saturating_add(u32::from(base_height_log2));
    let base_d_shift = if is_3d { u32::from(base_depth_log2) } else { 0 };
    let is_small = 1u32.checked_shl(gob_w_shift).is_some_and(|w| bx <= w)
        || 1u32.checked_shl(gob_h_shift).is_some_and(|h| by <= h)
        || 1u32.checked_shl(base_d_shift).is_some_and(|d| depth < d);
    if is_small {
        return Ok(row_bytes);
    }
    let align_gobs = 1u32
        .checked_shl(tws)
        .ok_or(GpuExecError::InvalidSurface("maxwell3d_tic_size_overflow"))?;
    let gobs_x = ceil_div_u32(row_bytes, 64);
    let aligned_gobs_x = ceil_div_u32(gobs_x, align_gobs)
        .checked_mul(align_gobs)
        .ok_or(GpuExecError::InvalidSurface("maxwell3d_tic_size_overflow"))?;
    aligned_gobs_x
        .checked_mul(64)
        .ok_or(GpuExecError::InvalidSurface("maxwell3d_tic_size_overflow"))
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct BlockLinearMipLayout {
    pub(crate) offset: u64,
    pub(crate) width: u32,
    pub(crate) height: u32,
    pub(crate) depth: u32,
    pub(crate) row_bytes: u32,
    /// Horizontal byte stride of the block-linear GOB array (equals `row_bytes` when
    /// `tile_width_in_gobs == 0` or on small mip levels; aligned to `64 << tile_width_in_gobs`
    /// otherwise).
    pub(crate) tiled_row_bytes: u32,
    pub(crate) blocks_y: u32,
    pub(crate) height_log2: u8,
    pub(crate) depth_log2: u8,
    pub(crate) footprint: u64,
}

#[expect(
    clippy::too_many_arguments,
    reason = "computes pure Tegra X1 block-linear mipmap chain offsets on the stack with zero heap allocation"
)]
pub(super) fn compute_block_linear_mip_layout_stack(
    width: u32,
    height: u32,
    depth: u32,
    block_w: u32,
    block_h: u32,
    bytes_per_block: u32,
    base_height_log2: u8,
    base_depth_log2: u8,
    tile_width_in_gobs: u8,
    is_1d: bool,
    is_3d: bool,
    total_mips: u32,
) -> Result<([BlockLinearMipLayout; 16], usize, u64), GpuExecError> {
    let mut mips = [BlockLinearMipLayout::default(); 16];
    let count = usize::try_from(total_mips)
        .map_err(|_| GpuExecError::InvalidSurface("maxwell3d_tic_size_overflow"))?;
    if count > mips.len() {
        return Err(GpuExecError::InvalidSurface("maxwell3d_tic_size_overflow"));
    }
    let mut layer_stride: u64 = 0;
    for (m_usize, slot) in mips.iter_mut().take(count).enumerate() {
        let m = u32::try_from(m_usize).unwrap_or(0);
        let mw = (width >> m).max(1);
        let mh = if is_1d { 1 } else { (height >> m).max(1) };
        let md = if is_3d { (depth >> m).max(1) } else { 1 };
        let bx = ceil_div_u32(mw, block_w);
        let by = ceil_div_u32(mh, block_h);
        let row_bytes = bx
            .checked_mul(bytes_per_block)
            .ok_or(GpuExecError::InvalidSurface("maxwell3d_tic_size_overflow"))?;
        let tiled_row_bytes = align_row_bytes_for_tile_width(
            bx,
            by,
            md,
            bytes_per_block,
            row_bytes,
            base_height_log2,
            base_depth_log2,
            is_3d,
            tile_width_in_gobs,
        )?;
        let (mip_height_log2, mip_depth_log2) = if total_mips == 1 {
            (base_height_log2, if is_3d { base_depth_log2 } else { 0 })
        } else {
            (
                adjust_tile_size(base_height_log2, 8, by),
                if is_3d {
                    adjust_tile_size(base_depth_log2, 1, md)
                } else {
                    0
                },
            )
        };
        let foot =
            block_linear_footprint_bytes(tiled_row_bytes, by, md, mip_height_log2, mip_depth_log2)?
                .get();
        *slot = BlockLinearMipLayout {
            offset: layer_stride,
            width: mw,
            height: mh,
            depth: md,
            row_bytes,
            tiled_row_bytes,
            blocks_y: by,
            height_log2: mip_height_log2,
            depth_log2: mip_depth_log2,
            footprint: foot,
        };
        layer_stride = layer_stride
            .checked_add(foot)
            .ok_or(GpuExecError::InvalidSurface("maxwell3d_tic_size_overflow"))?;
    }
    let base_h = if is_1d {
        1
    } else {
        ceil_div_u32(height.max(1), block_h).saturating_mul(block_h)
    };
    let base_d = if is_3d { depth.max(1) } else { 1 };
    let aligned_stride = align_layer_size_with_tile_width(
        layer_stride,
        base_h,
        base_d,
        base_height_log2,
        if is_3d { base_depth_log2 } else { 0 },
        tile_width_in_gobs,
    )?;
    Ok((mips, count, aligned_stride))
}

#[cfg(test)]
#[expect(
    clippy::too_many_arguments,
    reason = "computes pure Tegra X1 block-linear mipmap chain offsets and aligned layer stride"
)]
pub(crate) fn compute_block_linear_mip_layout(
    width: u32,
    height: u32,
    depth: u32,
    block_w: u32,
    block_h: u32,
    bytes_per_block: u32,
    base_height_log2: u8,
    base_depth_log2: u8,
    is_1d: bool,
    is_3d: bool,
    total_mips: u32,
) -> Result<(Vec<BlockLinearMipLayout>, u64), GpuExecError> {
    compute_block_linear_mip_layout_with_tile_width(
        width,
        height,
        depth,
        block_w,
        block_h,
        bytes_per_block,
        base_height_log2,
        base_depth_log2,
        0,
        is_1d,
        is_3d,
        total_mips,
    )
}

#[expect(
    clippy::too_many_arguments,
    reason = "computes pure Tegra X1 block-linear mipmap chain offsets and aligned layer stride with tile_width_in_gobs"
)]
pub(crate) fn compute_block_linear_mip_layout_with_tile_width(
    width: u32,
    height: u32,
    depth: u32,
    block_w: u32,
    block_h: u32,
    bytes_per_block: u32,
    base_height_log2: u8,
    base_depth_log2: u8,
    tile_width_in_gobs: u8,
    is_1d: bool,
    is_3d: bool,
    total_mips: u32,
) -> Result<(Vec<BlockLinearMipLayout>, u64), GpuExecError> {
    let mut mips = Vec::with_capacity(usize::try_from(total_mips).unwrap_or(16));
    let mut layer_stride: u64 = 0;
    for m in 0..total_mips {
        let mw = (width >> m).max(1);
        let mh = if is_1d { 1 } else { (height >> m).max(1) };
        let md = if is_3d { (depth >> m).max(1) } else { 1 };
        let bx = ceil_div_u32(mw, block_w);
        let by = ceil_div_u32(mh, block_h);
        let row_bytes = bx
            .checked_mul(bytes_per_block)
            .ok_or(GpuExecError::InvalidSurface("maxwell3d_tic_size_overflow"))?;
        let tiled_row_bytes = align_row_bytes_for_tile_width(
            bx,
            by,
            md,
            bytes_per_block,
            row_bytes,
            base_height_log2,
            base_depth_log2,
            is_3d,
            tile_width_in_gobs,
        )?;
        // Single-mip surfaces preserve the descriptor's block_height/block_depth unshrunk
        // (matches Vibeden util.cpp:176-182).
        let (mip_height_log2, mip_depth_log2) = if total_mips == 1 {
            (base_height_log2, if is_3d { base_depth_log2 } else { 0 })
        } else {
            (
                adjust_tile_size(base_height_log2, 8, by),
                if is_3d {
                    adjust_tile_size(base_depth_log2, 1, md)
                } else {
                    0
                },
            )
        };
        let foot =
            block_linear_footprint_bytes(tiled_row_bytes, by, md, mip_height_log2, mip_depth_log2)?
                .get();
        mips.push(BlockLinearMipLayout {
            offset: layer_stride,
            width: mw,
            height: mh,
            depth: md,
            row_bytes,
            tiled_row_bytes,
            blocks_y: by,
            height_log2: mip_height_log2,
            depth_log2: mip_depth_log2,
            footprint: foot,
        });
        layer_stride = layer_stride
            .checked_add(foot)
            .ok_or(GpuExecError::InvalidSurface("maxwell3d_tic_size_overflow"))?;
    }
    let base_h = if is_1d {
        1
    } else {
        ceil_div_u32(height.max(1), block_h).saturating_mul(block_h)
    };
    let base_d = if is_3d { depth.max(1) } else { 1 };
    let aligned_stride = align_layer_size_with_tile_width(
        layer_stride,
        base_h,
        base_d,
        base_height_log2,
        if is_3d { base_depth_log2 } else { 0 },
        tile_width_in_gobs,
    )?;
    Ok((mips, aligned_stride))
}

pub(super) fn read_descriptor_words(
    pool: Maxwell3dDescriptorPool,
    index: u32,
    bus: &mut dyn GpuMemoryBus,
) -> Result<[u32; 8], GpuExecError> {
    if pool.address.get() == 0 || index > pool.limit {
        return Err(GpuExecError::InvalidSurface("maxwell3d_descriptor_oob"));
    }
    let byte_off = u64::from(index)
        .checked_mul(DESCRIPTOR_BYTES)
        .ok_or(GpuExecError::InvalidSurface("maxwell3d_descriptor_oob"))?;
    let desc_va = pool
        .address
        .get()
        .checked_add(byte_off)
        .ok_or(GpuExecError::UnmappedGpuVa {
            gpu_va: pool.address,
            len: ByteLen::new(DESCRIPTOR_BYTES),
        })?;
    let mut raw = [0u8; 32];
    bus.read_gpu(GpuVAddr::new(desc_va), &mut raw)?;
    let mut words = [0u32; 8];
    for (dst, chunk) in words.iter_mut().zip(raw.as_chunks::<4>().0) {
        *dst = u32::from_le_bytes(*chunk);
    }
    Ok(words)
}

pub(crate) fn check_surface_limit(actual: usize) -> Result<(), GpuExecError> {
    if actual > DEFAULT_MAX_SURFACE_BYTES {
        return Err(GpuExecError::LimitExceeded {
            field: "max_surface_bytes",
            actual,
            limit: DEFAULT_MAX_SURFACE_BYTES,
        });
    }
    Ok(())
}

pub(crate) fn check_astc_decoded_limit(actual: usize) -> Result<(), GpuExecError> {
    if actual > MAX_ASTC_DECODED_SURFACE_BYTES {
        return Err(GpuExecError::LimitExceeded {
            field: "max_astc_decoded_bytes",
            actual,
            limit: MAX_ASTC_DECODED_SURFACE_BYTES,
        });
    }
    Ok(())
}

#[derive(Clone)]
pub(crate) struct TicDecodedData {
    pub(crate) vk_format: vk::Format,
    pub(crate) is_bc: bool,
    pub(crate) is_texel_buffer: bool,
    pub(crate) aspect: vk::ImageAspectFlags,
    pub(crate) target: TexTarget,
    pub(crate) width: u32,
    pub(crate) height: u32,
    pub(crate) depth: u32,
    /// Layers of the image, all of which are in `pixels`.
    pub(crate) array_layers: u32,
    /// How many of them the program reads, from the first on.
    pub(crate) view_layers: u32,
    pub(crate) mip_levels: u32,
    pub(crate) swizzle: [vk::ComponentSwizzle; 4],
    pub(crate) mip_regions: Arc<[Maxwell3dMipCopyRegion]>,
    pub(crate) guest_footprint: u64,
    pub(crate) guest_ranges: Arc<[viberden_gpu_core::GpuVAddrRange]>,
    pub(crate) content_id: u64,
    pub(crate) pixels: Texels,
    pub(crate) astc_gpu_block_dims: Option<(u32, u32)>,
}

impl TicDecodedData {
    #[cfg(test)]
    pub(super) fn solid_rgba_for_test(width: u32, height: u32) -> Self {
        let len = (width as usize)
            .saturating_mul(height as usize)
            .saturating_mul(4);
        Self {
            vk_format: vk::Format::R8G8B8A8_UNORM,
            is_bc: false,
            is_texel_buffer: false,
            aspect: vk::ImageAspectFlags::COLOR,
            target: TexTarget::Color2D,
            width,
            height,
            depth: 1,
            array_layers: 1,
            view_layers: 1,
            mip_levels: 1,
            swizzle: [vk::ComponentSwizzle::IDENTITY; 4],
            mip_regions: super::worker::empty_mip_regions(),
            guest_footprint: len as u64,
            guest_ranges: empty_gpu_va_ranges(),
            content_id: 0,
            pixels: Texels::from(vec![0u8; len]),
            astc_gpu_block_dims: None,
        }
    }

    /// Estimates the GPU-resident image byte footprint so `TextureDecodeCache` budgets match
    /// actual `DEVICE_LOCAL` VRAM consumption (notably when `astc_decode=gpu` stores compact ASTC
    /// blocks in `pixels` while the GPU allocates 1 B/px `BC3` images).
    pub(super) fn resident_vram_bytes(&self) -> usize {
        if self.astc_gpu_block_dims.is_none() {
            return self.pixels.len();
        }
        let layers = usize::try_from(self.array_layers.max(1)).unwrap_or(1);
        let mut total = 0usize;
        for m in 0..self.mip_levels.max(1) {
            let w = (self.width >> m.min(31)).max(1);
            let h = (self.height >> m.min(31)).max(1);
            let d = (self.depth >> m.min(31)).max(1);
            let bx = usize::try_from(w.div_ceil(4)).unwrap_or(1);
            let by = usize::try_from(h.div_ceil(4)).unwrap_or(1);
            let dz = usize::try_from(d).unwrap_or(1);
            let mip_bytes = bx
                .saturating_mul(by)
                .saturating_mul(16)
                .saturating_mul(dz)
                .saturating_mul(layers);
            total = total.saturating_add(mip_bytes);
        }
        total.max(self.pixels.len())
    }
}

type PitchChainDecoded = (
    Vec<u8>,
    Vec<Maxwell3dMipCopyRegion>,
    u64,
    Vec<viberden_gpu_core::GpuVAddrRange>,
);

fn read_tic_pitch_chain(
    tic: &TicDescriptor,
    block_w: u32,
    block_h: u32,
    bytes_per_block: u32,
    view_h: u32,
    source: &mut impl TexelSource,
) -> Result<PitchChainDecoded, GpuExecError> {
    let bx = ceil_div_u32(tic.width, block_w);
    let by = ceil_div_u32(view_h, block_h);
    let row_bytes = bx
        .checked_mul(bytes_per_block)
        .ok_or(GpuExecError::InvalidSurface("maxwell3d_tic_size_overflow"))?;
    let data = read_tic_pitch_data(tic, row_bytes, by, source)?;
    let pitch_foot = u64::from(tic.pitch_bytes)
        .checked_mul(u64::from(by))
        .ok_or(GpuExecError::InvalidSurface("maxwell3d_tic_size_overflow"))?;
    let regions = vec![Maxwell3dMipCopyRegion {
        mip_level: 0,
        width: tic.width,
        height: view_h,
        depth: 1,
        buffer_offset: 0,
        buffer_row_length: 0,
        buffer_image_height: 0,
    }];
    let range = viberden_gpu_core::GpuVAddrRange::new(tic.address, ByteLen::new(pitch_foot.max(1)))
        .map_err(|_| GpuExecError::InvalidSurface("maxwell3d_tic_size_overflow"))?;
    Ok((data, regions, pitch_foot, vec![range]))
}

fn read_tic_pitch_data(
    tic: &TicDescriptor,
    row_bytes: u32,
    blocks_y: u32,
    source: &mut impl TexelSource,
) -> Result<Vec<u8>, GpuExecError> {
    if tic.pitch_bytes < row_bytes {
        return Err(GpuExecError::InvalidSurface(
            "maxwell3d_tic_pitch_too_small",
        ));
    }
    let total_u64 = u64::from(row_bytes)
        .checked_mul(u64::from(blocks_y))
        .ok_or(GpuExecError::InvalidSurface("maxwell3d_tic_size_overflow"))?;
    let total_usize = usize::try_from(total_u64)
        .map_err(|_| GpuExecError::InvalidSurface("maxwell3d_tic_size_overflow"))?;
    check_surface_limit(total_usize)?;
    let row_usize = usize::try_from(row_bytes)
        .map_err(|_| GpuExecError::InvalidSurface("maxwell3d_tic_size_overflow"))?;
    let mut linear = vec![0u8; total_usize];
    for y in 0..blocks_y {
        let src_off = u64::from(y)
            .checked_mul(u64::from(tic.pitch_bytes))
            .and_then(|o| tic.address.get().checked_add(o))
            .ok_or(GpuExecError::UnmappedGpuVa {
                gpu_va: tic.address,
                len: ByteLen::new(u64::from(row_bytes)),
            })?;
        let dst_start = usize::try_from(y)
            .ok()
            .and_then(|yi| yi.checked_mul(row_usize))
            .ok_or(GpuExecError::InvalidSurface("maxwell3d_tic_size_overflow"))?;
        let dst_end = dst_start
            .checked_add(row_usize)
            .ok_or(GpuExecError::InvalidSurface("maxwell3d_tic_size_overflow"))?;
        let dst_row = linear
            .get_mut(dst_start..dst_end)
            .ok_or(GpuExecError::InvalidSurface("maxwell3d_tic_size_overflow"))?;
        source.read(GpuVAddr::new(src_off), dst_row)?;
    }
    Ok(linear)
}

/// Where the bytes of a texture come from.
pub(super) trait TexelSource {
    fn read(&mut self, va: GpuVAddr, dst: &mut [u8]) -> Result<(), GpuExecError>;

    /// `len` bytes, in `buffer` where they have to be copied.
    fn bytes<'a>(
        &'a mut self,
        va: GpuVAddr,
        len: usize,
        buffer: &'a mut Vec<u8>,
    ) -> Result<&'a [u8], GpuExecError> {
        buffer.resize(len, 0);
        self.read(va, buffer)?;
        Ok(buffer)
    }

    /// The buffer for `len` bytes of texels.
    fn zeros(&self, len: usize) -> Vec<u8> {
        vec![0; len]
    }

    /// The texels that are in such a buffer now.
    fn texels(&self, bytes: Vec<u8>) -> Texels {
        Texels::from(bytes)
    }
}

impl<F: FnMut(GpuVAddr, &mut [u8]) -> Result<(), GpuExecError>> TexelSource for F {
    fn read(&mut self, va: GpuVAddr, dst: &mut [u8]) -> Result<(), GpuExecError> {
        self(va, dst)
    }
}

type BlockLinearChainDecoded = (
    Vec<u8>,
    Vec<Maxwell3dMipCopyRegion>,
    u64,
    Vec<viberden_gpu_core::GpuVAddrRange>,
);

#[expect(
    clippy::too_many_arguments,
    reason = "decodes Tegra X1 block-linear mipmap chain across layers and 3D slices"
)]
fn read_tic_block_linear_chain(
    tic: &TicDescriptor,
    block_w: u32,
    block_h: u32,
    bytes_per_block: u32,
    is_1d: bool,
    is_3d: bool,
    array_layers: u32,
    min_mip: u32,
    max_mip: u32,
    total_mips: u32,
    turing_gob_swap: bool,
    source: &mut impl TexelSource,
) -> Result<BlockLinearChainDecoded, GpuExecError> {
    let (mip_offsets, layer_stride) = compute_block_linear_mip_layout_with_tile_width(
        tic.width,
        tic.height,
        tic.depth,
        block_w,
        block_h,
        bytes_per_block,
        tic.block_size_log2[1],
        tic.block_size_log2[2],
        tic.tile_width_in_gobs,
        is_1d,
        is_3d,
        total_mips,
    )?;

    let offset_align = usize::try_from(bytes_per_block.max(4))
        .map_err(|_| GpuExecError::InvalidSurface("maxwell3d_tic_size_overflow"))?;
    // Memory comes from the host page by page, which costs more than to fill it. So the levels go
    // straight to their places.
    let mut total = 0_u64;
    for mip in mip_offsets
        .iter()
        .take(usize::try_from(max_mip).unwrap_or(0).saturating_add(1))
        .skip(usize::try_from(min_mip).unwrap_or(0))
    {
        total = u64::from(mip.row_bytes)
            .checked_mul(u64::from(mip.blocks_y))
            .and_then(|slice| slice.checked_mul(u64::from(mip.depth)))
            .and_then(|layer| layer.checked_mul(u64::from(array_layers)))
            .and_then(|level| {
                total
                    .checked_next_multiple_of(u64::from(bytes_per_block.max(4)))?
                    .checked_add(level)
            })
            .ok_or(GpuExecError::InvalidSurface("maxwell3d_tic_size_overflow"))?;
    }
    let total = usize::try_from(total)
        .map_err(|_| GpuExecError::InvalidSurface("maxwell3d_tic_size_overflow"))?;
    check_surface_limit(total)?;
    let mut out_bytes = source.zeros(total);
    let mut out_len = 0_usize;
    let mut buffer = Vec::new();
    let mut regions = Vec::new();
    let mut max_guest_end = 0u64;
    for m in min_mip..=max_mip {
        let m_idx = usize::try_from(m).unwrap_or(0);
        let mip = *mip_offsets
            .get(m_idx)
            .ok_or(GpuExecError::InvalidSurface("maxwell3d_tic_size_overflow"))?;
        out_len = out_len
            .checked_next_multiple_of(offset_align)
            .ok_or(GpuExecError::InvalidSurface("maxwell3d_tic_size_overflow"))?;
        let buf_offset = u64::try_from(out_len)
            .map_err(|_| GpuExecError::InvalidSurface("maxwell3d_tic_size_overflow"))?;
        let slice_bytes_u64 = u64::from(mip.row_bytes)
            .checked_mul(u64::from(mip.blocks_y))
            .ok_or(GpuExecError::InvalidSurface("maxwell3d_tic_size_overflow"))?;
        let slice_usize = usize::try_from(slice_bytes_u64)
            .map_err(|_| GpuExecError::InvalidSurface("maxwell3d_tic_size_overflow"))?;
        let foot_usize = usize::try_from(mip.footprint)
            .map_err(|_| GpuExecError::InvalidSurface("maxwell3d_tic_size_overflow"))?;
        check_surface_limit(foot_usize)?;
        for layer in 0..array_layers {
            // TIC address names the view's first layer; base_layer is no extra prefix.
            let abs_layer = u64::from(layer);
            let rel_off = abs_layer
                .checked_mul(layer_stride)
                .and_then(|lo| lo.checked_add(mip.offset))
                .ok_or(GpuExecError::UnmappedGpuVa {
                    gpu_va: tic.address,
                    len: ByteLen::new(mip.footprint),
                })?;
            let rel_end = rel_off
                .checked_add(mip.footprint)
                .ok_or(GpuExecError::InvalidSurface("maxwell3d_tic_size_overflow"))?;
            max_guest_end = max_guest_end.max(rel_end);
            let src_va =
                tic.address
                    .get()
                    .checked_add(rel_off)
                    .ok_or(GpuExecError::UnmappedGpuVa {
                        gpu_va: tic.address,
                        len: ByteLen::new(mip.footprint),
                    })?;
            let tiled = source.bytes(GpuVAddr::new(src_va), foot_usize, &mut buffer)?;
            for z in 0..mip.depth {
                let rect = BlockLinearSubrect {
                    surface: BlockLinearSurfaceDesc {
                        width_bytes: mip.tiled_row_bytes,
                        height: mip.blocks_y,
                        depth: mip.depth,
                        block_height_log2: mip.height_log2,
                        block_depth_log2: mip.depth_log2,
                    },
                    origin_x_bytes: 0,
                    origin_y: 0,
                    origin_z: z,
                    extent_x_bytes: mip.row_bytes,
                    num_lines: mip.blocks_y,
                    pitch_linear: mip.row_bytes,
                    reverse_linear_rows: false,
                };
                let end = out_len.saturating_add(slice_usize);
                let slice = out_bytes
                    .get_mut(out_len..end)
                    .ok_or(GpuExecError::InvalidSurface("maxwell3d_tic_size_overflow"))?;
                unswizzle_subrect_with_gob_swap(slice, tiled, rect, turing_gob_swap)?;
                out_len = end;
            }
        }
        regions.push(Maxwell3dMipCopyRegion {
            mip_level: m.saturating_sub(min_mip),
            width: mip.width,
            height: mip.height,
            depth: mip.depth,
            buffer_offset: buf_offset,
            buffer_row_length: 0,
            buffer_image_height: 0,
        });
    }
    // Emit one exact contiguous byte sub-range per layer covering only `[min_mip..=max_mip]` so
    // alias checks distinguish disjoint mip levels / array layers inside the same allocation.
    let min_mip_layout = *mip_offsets
        .get(usize::try_from(min_mip).unwrap_or(0))
        .ok_or(GpuExecError::InvalidSurface("maxwell3d_tic_size_overflow"))?;
    let max_mip_layout = *mip_offsets
        .get(usize::try_from(max_mip).unwrap_or(0))
        .ok_or(GpuExecError::InvalidSurface("maxwell3d_tic_size_overflow"))?;
    let mut guest_ranges = Vec::with_capacity(usize::try_from(array_layers).unwrap_or(1));
    for layer in 0..array_layers {
        // TIC address names the view's first layer; base_layer is no extra prefix.
        let abs_layer = u64::from(layer);
        let layer_base = abs_layer
            .checked_mul(layer_stride)
            .ok_or(GpuExecError::InvalidSurface("maxwell3d_tic_size_overflow"))?;
        let start_rel = layer_base
            .checked_add(min_mip_layout.offset)
            .ok_or(GpuExecError::InvalidSurface("maxwell3d_tic_size_overflow"))?;
        let end_rel = layer_base
            .checked_add(max_mip_layout.offset)
            .and_then(|o| o.checked_add(max_mip_layout.footprint))
            .ok_or(GpuExecError::InvalidSurface("maxwell3d_tic_size_overflow"))?;
        let span_len = end_rel.saturating_sub(start_rel).max(1);
        let range_va = tic
            .address
            .get()
            .checked_add(start_rel)
            .ok_or(GpuExecError::InvalidSurface("maxwell3d_tic_size_overflow"))?;
        let range =
            viberden_gpu_core::GpuVAddrRange::new(GpuVAddr::new(range_va), ByteLen::new(span_len))
                .map_err(|_| GpuExecError::InvalidSurface("maxwell3d_tic_size_overflow"))?;
        guest_ranges.push(range);
    }
    Ok((out_bytes, regions, max_guest_end, guest_ranges))
}

#[expect(
    clippy::too_many_arguments,
    reason = "ASTC mip-chain decoder carries footprint, sRGB, BC3 recompression, and thread-pool control"
)]
pub(super) fn decode_astc_2d_mip_chain(
    raw_bytes: &[u8],
    raw_regions: &[Maxwell3dMipCopyRegion],
    array_layers: u32,
    block_w: u32,
    block_h: u32,
    is_srgb: bool,
    recompress_bc3: bool,
    allow_astc_pool: bool,
) -> Result<(Vec<u8>, Vec<Maxwell3dMipCopyRegion>), GpuExecError> {
    let mut total_decoded_bytes = 0usize;
    for reg in raw_regions {
        let slice_out_bytes = if recompress_bc3 {
            usize::try_from(reg.width.div_ceil(4))
                .ok()
                .and_then(|bx| bx.checked_mul(usize::try_from(reg.height.div_ceil(4)).ok()?))
                .and_then(|n| n.checked_mul(16))
                .ok_or(GpuExecError::InvalidSurface("maxwell3d_tic_size_overflow"))?
        } else {
            usize::try_from(reg.width)
                .ok()
                .and_then(|w| w.checked_mul(usize::try_from(reg.height).ok()?))
                .and_then(|px| px.checked_mul(4))
                .ok_or(GpuExecError::InvalidSurface("maxwell3d_tic_size_overflow"))?
        };
        let num_slices = usize::try_from(
            array_layers
                .checked_mul(reg.depth)
                .ok_or(GpuExecError::InvalidSurface("maxwell3d_tic_size_overflow"))?,
        )
        .map_err(|_| GpuExecError::InvalidSurface("maxwell3d_tic_size_overflow"))?;
        let mip_out_bytes = slice_out_bytes
            .checked_mul(num_slices)
            .ok_or(GpuExecError::InvalidSurface("maxwell3d_tic_size_overflow"))?;
        total_decoded_bytes = total_decoded_bytes
            .checked_add(mip_out_bytes)
            .ok_or(GpuExecError::InvalidSurface("maxwell3d_tic_size_overflow"))?;
    }
    check_astc_decoded_limit(total_decoded_bytes)?;

    let mut decoded_bytes = Vec::with_capacity(total_decoded_bytes);
    let mut decoded_regions = Vec::with_capacity(raw_regions.len());
    for reg in raw_regions {
        let bx = ceil_div_u32(reg.width, block_w);
        let by = ceil_div_u32(reg.height, block_h);
        let slice_src_bytes = usize::try_from(bx)
            .ok()
            .and_then(|x| x.checked_mul(usize::try_from(by).ok()?))
            .and_then(|n| n.checked_mul(16))
            .ok_or(GpuExecError::InvalidSurface("maxwell3d_tic_size_overflow"))?;
        let base_off = usize::try_from(reg.buffer_offset)
            .map_err(|_| GpuExecError::InvalidSurface("maxwell3d_tic_size_overflow"))?;
        let dst_buf_off = u64::try_from(decoded_bytes.len())
            .map_err(|_| GpuExecError::InvalidSurface("maxwell3d_tic_size_overflow"))?;
        let num_slices = array_layers
            .checked_mul(reg.depth)
            .ok_or(GpuExecError::InvalidSurface("maxwell3d_tic_size_overflow"))?;
        for s in 0..num_slices {
            let s_u = usize::try_from(s)
                .map_err(|_| GpuExecError::InvalidSurface("maxwell3d_tic_size_overflow"))?;
            let src_start = s_u
                .checked_mul(slice_src_bytes)
                .and_then(|o| base_off.checked_add(o))
                .ok_or(GpuExecError::InvalidSurface("maxwell3d_tic_size_overflow"))?;
            let src_end = src_start
                .checked_add(slice_src_bytes)
                .ok_or(GpuExecError::InvalidSurface("maxwell3d_tic_size_overflow"))?;
            let slice_src = raw_bytes
                .get(src_start..src_end)
                .ok_or(GpuExecError::InvalidSurface("maxwell3d_tic_size_overflow"))?;
            let out_slice = if recompress_bc3 {
                if allow_astc_pool {
                    crate::astc::decode_astc_2d_surface_to_bc3(
                        slice_src, reg.width, reg.height, block_w, block_h, is_srgb,
                    )
                } else {
                    crate::astc::decode_astc_2d_surface_to_bc3_single_thread(
                        slice_src, reg.width, reg.height, block_w, block_h, is_srgb,
                    )
                }
            } else if allow_astc_pool {
                crate::astc::decode_astc_2d_surface(
                    slice_src, reg.width, reg.height, block_w, block_h, is_srgb,
                )
            } else {
                crate::astc::decode_astc_2d_surface_single_thread(
                    slice_src, reg.width, reg.height, block_w, block_h, is_srgb,
                )
            }
            .map_err(GpuExecError::InvalidSurface)?;
            decoded_bytes.extend_from_slice(&out_slice);
        }
        decoded_regions.push(Maxwell3dMipCopyRegion {
            buffer_offset: dst_buf_off,
            ..*reg
        });
    }
    Ok((decoded_bytes, decoded_regions))
}

/// Returns [`MaxwellFormatInfo`] for `format`, including Tegra/Switch 2 TIC formats not yet in
/// `viberden-hw-spec`'s base table (`0x05` `R32B24G8`, `0x07` `X8B8G8R8`, `0x0D` `G8R24`,
/// `0x0E` `G24R8`, `0x2A` `X8Z24`).
pub(crate) const fn tic_format_info(format: TextureFormat) -> Option<MaxwellFormatInfo> {
    if let Some(info) = format.format_info() {
        return Some(info);
    }
    match format.raw() {
        0x05 => Some(MaxwellFormatInfo {
            block_w: 1,
            block_h: 1,
            bytes_per_block: 8,
            aspect: MaxwellFormatAspect::DepthStencil,
            is_srgb: false,
            is_compressed: false,
            channel_count: 2,
        }),
        0x07 => Some(MaxwellFormatInfo {
            block_w: 1,
            block_h: 1,
            bytes_per_block: 4,
            aspect: MaxwellFormatAspect::Color,
            is_srgb: false,
            is_compressed: false,
            channel_count: 4,
        }),
        0x0D | 0x0E => Some(MaxwellFormatInfo {
            block_w: 1,
            block_h: 1,
            bytes_per_block: 4,
            aspect: MaxwellFormatAspect::DepthStencil,
            is_srgb: false,
            is_compressed: false,
            channel_count: 2,
        }),
        0x2A => Some(MaxwellFormatInfo {
            block_w: 1,
            block_h: 1,
            bytes_per_block: 4,
            aspect: MaxwellFormatAspect::Depth,
            is_srgb: false,
            is_compressed: false,
            channel_count: 1,
        }),
        _ => None,
    }
}

/// Formats full raw TIC descriptor metadata for `last_vk_error` diagnostics on format rejection.
pub(crate) fn format_tic_diagnostic(tic: &TicDescriptor) -> String {
    format!(
        "maxwell3d_tic_format: raw=0x{:02x} components={:?} srgb={} header={:?} type={:?} dims={}x{}x{} mips={}..={} base_layer={} normalized={}",
        tic.format.raw(),
        tic.component_types,
        tic.srgb,
        tic.header_version,
        tic.texture_type,
        tic.width,
        tic.height,
        tic.depth,
        tic.res_min_mip_level,
        tic.max_mip_level,
        tic.base_layer,
        tic.normalized_coords,
    )
}

/// Formats full TIC descriptor + failing VA metadata for `last_vk_error` diagnostics when a TIC
/// texture or storage image read hits `UnmappedGpuVa`.
pub(crate) fn format_tic_unmapped_diagnostic(
    kind: &str,
    binding: u32,
    tic: &TicDescriptor,
    gpu_va: GpuVAddr,
    len: ByteLen,
) -> String {
    format!(
        "tic_unmapped_gpu_va ({kind} binding={binding}): fail_va=0x{:x}+0x{:x} ({} B) tic_va=0x{:x} dims={}x{}x{} res_mips={}..={} max_mip={} base_layer={} block_log2={:?} header={:?} type={:?} format=0x{:02x}",
        gpu_va.get(),
        len.get(),
        len.get(),
        tic.address.get(),
        tic.width,
        tic.height,
        tic.depth,
        tic.res_min_mip_level,
        tic.res_max_mip_level,
        tic.max_mip_level,
        tic.base_layer,
        tic.block_size_log2,
        tic.header_version,
        tic.texture_type,
        tic.format.raw(),
    )
}

#[cfg(test)]
pub(crate) fn read_tic_texture_data(
    tic: &TicDescriptor,
    bus: &mut dyn GpuMemoryBus,
) -> Result<TicDecodedData, GpuExecError> {
    read_tic_texture_data_with_gob_swap(tic, false, bus)
}

pub(crate) fn read_tic_texture_data_with_gob_swap(
    tic: &TicDescriptor,
    turing_gob_swap: bool,
    bus: &mut dyn GpuMemoryBus,
) -> Result<TicDecodedData, GpuExecError> {
    read_tic_texture_data_with_gob_swap_diag(tic, turing_gob_swap, bus, None)
}

pub(crate) fn read_tic_texture_data_with_gob_swap_diag(
    tic: &TicDescriptor,
    turing_gob_swap: bool,
    bus: &mut dyn GpuMemoryBus,
    last_err: Option<&mut Option<String>>,
) -> Result<TicDecodedData, GpuExecError> {
    let res = read_tic_texture_data_with_reader(
        tic,
        turing_gob_swap,
        false,
        false,
        &mut |va: GpuVAddr, dst: &mut [u8]| {
            if tic.is_sparse {
                bus.read_gpu_zero_unmapped(va, dst).map(|_| ())
            } else {
                bus.read_gpu(va, dst)
            }
        },
    );
    if matches!(
        res,
        Err(GpuExecError::UnsupportedOp {
            op: "maxwell3d_tic_format"
        })
    ) && let Some(slot) = last_err
    {
        *slot = Some(format_tic_diagnostic(tic));
    }
    res
}

/// First and last level that a sampler reads.
///
/// A header may name more levels than the size has. The hardware picks the level from the size, so
/// it stops at the one of a single texel, and an image of the host cannot have the others.
pub(super) fn sampled_levels(tic: &TicDescriptor) -> (u32, u32) {
    if tic.texture_type == TextureType::Texture2DNoMipmap {
        return (0, 0);
    }
    let first = tic.res_min_mip_level.min(tic.max_mip_level);
    let named = if tic.res_max_mip_level >= tic.res_min_mip_level {
        tic.res_max_mip_level.min(tic.max_mip_level)
    } else {
        tic.max_mip_level
    };
    let (height, depth) = match tic.texture_type {
        TextureType::Texture1D | TextureType::Texture1DArray => (1, 1),
        TextureType::Texture3D => (tic.height, tic.depth),
        _ => (tic.height, 1),
    };
    let of_one_texel = tic.width.max(height).max(depth).max(1).ilog2();
    let first = u32::from(first);
    (first, u32::from(named).min(of_one_texel).max(first))
}

/// Builds a metadata-only [`TicDecodedData`] directly from the 32-byte TIC header without reading
/// or unswizzling any guest texel memory. Used for `Texture2dBinding::query_only` (`TXQ` size/level
/// queries) so they never trigger guest RAM reads or false writable-alias conflicts.
pub(crate) fn decode_tic_metadata_only(
    tic: &TicDescriptor,
) -> Result<TicDecodedData, GpuExecError> {
    let target = map_tic_texture_type(tic.texture_type);
    let is_texel_buffer = tic.texture_type == TextureType::Texture1DBuffer
        || tic.header_version == TicHeaderVersion::OneDBuffer;
    let (depth, array_layers) = match target {
        TexTarget::Color1D | TexTarget::Color2D | TexTarget::Color2DMs => (1, 1),
        TexTarget::ColorArray1D | TexTarget::ColorArray2D | TexTarget::ColorArray2DMs => {
            (1, tic.depth.max(1))
        }
        TexTarget::Color3D => (tic.depth.max(1), 1),
        TexTarget::ColorCube => (1, 6),
        TexTarget::ColorArrayCube => (1, tic.depth.max(1).saturating_mul(6)),
    };
    let is_1d = matches!(target, TexTarget::Color1D | TexTarget::ColorArray1D);
    let is_3d = target == TexTarget::Color3D;
    let (min_mip, max_mip) =
        if is_texel_buffer || tic.texture_type == TextureType::Texture2DNoMipmap {
            (0u32, 0u32)
        } else {
            sampled_levels(tic)
        };
    let mip_levels = max_mip.saturating_sub(min_mip).saturating_add(1);
    let view_w = (tic.width >> min_mip).max(1);
    let view_h = if is_1d {
        1
    } else {
        (tic.height >> min_mip).max(1)
    };
    let view_d = if is_3d { (depth >> min_mip).max(1) } else { 1 };
    if is_texel_buffer {
        if view_w == 0 {
            return Err(GpuExecError::InvalidSurface("maxwell3d_tic_invalid_dims"));
        }
    } else {
        validate_texture_view_geometry(
            target,
            false,
            view_w,
            view_h,
            view_d,
            array_layers,
            mip_levels,
            None,
        )
        .map_err(GpuExecError::InvalidSurface)?;
    }
    Ok(TicDecodedData {
        vk_format: vk::Format::R8G8B8A8_UNORM,
        is_bc: false,
        is_texel_buffer,
        aspect: vk::ImageAspectFlags::COLOR,
        target,
        width: view_w,
        height: view_h,
        depth: view_d,
        array_layers,
        view_layers: array_layers,
        mip_levels,
        swizzle: [vk::ComponentSwizzle::IDENTITY; 4],
        mip_regions: {
            static EMPTY_MIPS: std::sync::OnceLock<Arc<[Maxwell3dMipCopyRegion]>> =
                std::sync::OnceLock::new();
            Arc::clone(EMPTY_MIPS.get_or_init(|| Arc::from([])))
        },
        guest_footprint: 0,
        guest_ranges: empty_gpu_va_ranges(),
        content_id: 0,
        pixels: Texels::none(),
        astc_gpu_block_dims: None,
    })
}

/// Decodes TIC geometry and real Vulkan pixel format without reading guest texel memory.
///
/// Used by resident storage-image matching so non-RGBA8 surfaces (e.g. `R16G16B16A16_SFLOAT` HDR
/// render targets) match live VRAM surfaces directly without triggering a CPU readback + unswizzle.
pub(crate) fn decode_tic_metadata_with_format(
    tic: &TicDescriptor,
) -> Result<TicDecodedData, GpuExecError> {
    let vk_format =
        map_tic_format_to_vk(tic.format, tic.component_types, tic.srgb).map_err(|_| {
            GpuExecError::UnsupportedOp {
                op: "maxwell3d_tic_format",
            }
        })?;
    let fmt_info = tic_format_info(tic.format).ok_or(GpuExecError::UnsupportedOp {
        op: "maxwell3d_tic_format",
    })?;
    let mut meta = decode_tic_metadata_only(tic)?;
    meta.vk_format = vk_format;
    meta.is_bc = fmt_info.is_compressed;
    meta.aspect = match vk_format {
        vk::Format::D32_SFLOAT | vk::Format::D16_UNORM => vk::ImageAspectFlags::DEPTH,
        vk::Format::D24_UNORM_S8_UINT | vk::Format::D32_SFLOAT_S8_UINT => {
            vk::ImageAspectFlags::DEPTH | vk::ImageAspectFlags::STENCIL
        }
        _ => vk::ImageAspectFlags::COLOR,
    };
    Ok(meta)
}

pub(super) fn read_tic_texture_data_with_reader(
    tic: &TicDescriptor,
    turing_gob_swap: bool,
    recompress_astc_bc3: bool,
    gpu_astc_decode: bool,
    source: &mut impl TexelSource,
) -> Result<TicDecodedData, GpuExecError> {
    read_tic_texture_data_with_reader_ex(
        tic,
        turing_gob_swap,
        recompress_astc_bc3,
        gpu_astc_decode,
        true,
        source,
    )
}

#[expect(
    clippy::fn_params_excessive_bools,
    clippy::too_many_lines,
    reason = "each flag is an independent layout property; one arm per surface layout"
)]
pub(super) fn read_tic_texture_data_with_reader_ex(
    tic: &TicDescriptor,
    turing_gob_swap: bool,
    recompress_astc_bc3: bool,
    gpu_astc_decode: bool,
    allow_astc_pool: bool,
    source: &mut impl TexelSource,
) -> Result<TicDecodedData, GpuExecError> {
    let vk_format =
        map_tic_format_to_vk(tic.format, tic.component_types, tic.srgb).map_err(|_| {
            GpuExecError::UnsupportedOp {
                op: "maxwell3d_tic_format",
            }
        })?;
    let fmt_info = tic_format_info(tic.format).ok_or(GpuExecError::UnsupportedOp {
        op: "maxwell3d_tic_format",
    })?;
    let target = map_tic_texture_type(tic.texture_type);
    let is_texel_buffer = tic.texture_type == TextureType::Texture1DBuffer
        || tic.header_version == TicHeaderVersion::OneDBuffer;
    if tic.address.get() == 0 {
        return Err(GpuExecError::InvalidSurface("maxwell3d_tic_invalid_dims"));
    }
    let stencil_sampling = tic_is_stencil_sampling(tic);
    let swizzle = tic_host_swizzle(tic);
    let (depth, array_layers) = match target {
        TexTarget::Color1D | TexTarget::Color2D | TexTarget::Color2DMs => (1, 1),
        TexTarget::ColorArray1D | TexTarget::ColorArray2D | TexTarget::ColorArray2DMs => {
            (1, tic.depth.max(1))
        }
        TexTarget::Color3D => (tic.depth.max(1), 1),
        TexTarget::ColorCube => (1, 6),
        TexTarget::ColorArrayCube => (1, tic.depth.max(1).saturating_mul(6)),
    };
    let is_1d = matches!(target, TexTarget::Color1D | TexTarget::ColorArray1D);
    let is_3d = target == TexTarget::Color3D;
    let (min_mip, max_mip, total_mips) =
        if is_texel_buffer || tic.texture_type == TextureType::Texture2DNoMipmap {
            (0u32, 0u32, 1u32)
        } else {
            let (min_m, max_m) = sampled_levels(tic);
            let total = u32::from(tic.max_mip_level).saturating_add(1);
            (min_m, max_m, total)
        };
    let mip_levels = max_mip.saturating_sub(min_mip).saturating_add(1);
    let view_w = (tic.width >> min_mip).max(1);
    let view_h = if is_1d {
        1
    } else {
        (tic.height >> min_mip).max(1)
    };
    let is_bc = is_bc_vk_format(vk_format);
    let is_astc = is_astc_2d_tic_format(tic.format);
    let view_d = if is_3d { (depth >> min_mip).max(1) } else { 1 };
    if is_texel_buffer {
        if is_bc || is_astc || fmt_info.block_w != 1 || fmt_info.block_h != 1 {
            return Err(GpuExecError::UnsupportedOp {
                op: "maxwell3d_tic_1d_buffer_compressed",
            });
        }
        if view_w == 0 {
            return Err(GpuExecError::InvalidSurface("maxwell3d_tic_invalid_dims"));
        }
    } else {
        validate_texture_view_geometry(
            target,
            is_bc || is_astc,
            view_w,
            view_h,
            view_d,
            array_layers,
            mip_levels,
            None,
        )
        .map_err(GpuExecError::InvalidSurface)?;
    }

    let (raw_pixels, raw_regions, guest_footprint, guest_ranges) = match tic.header_version {
        TicHeaderVersion::OneDBuffer => {
            let byte_len_u64 = u64::from(view_w)
                .checked_mul(u64::from(fmt_info.bytes_per_block))
                .ok_or(GpuExecError::InvalidSurface("maxwell3d_tic_size_overflow"))?;
            let byte_len = usize::try_from(byte_len_u64)
                .map_err(|_| GpuExecError::InvalidSurface("maxwell3d_tic_size_overflow"))?;
            check_surface_limit(byte_len)?;
            let mut out_bytes = vec![0u8; byte_len];
            if byte_len > 0 {
                source.read(tic.address, &mut out_bytes)?;
            }
            let regions = vec![Maxwell3dMipCopyRegion {
                mip_level: 0,
                width: view_w,
                height: 1,
                depth: 1,
                buffer_offset: 0,
                buffer_row_length: 0,
                buffer_image_height: 0,
            }];
            let range = viberden_gpu_core::GpuVAddrRange::new(
                tic.address,
                ByteLen::new(byte_len_u64.max(1)),
            )
            .map_err(|_| GpuExecError::InvalidSurface("maxwell3d_tic_size_overflow"))?;
            (out_bytes, regions, byte_len_u64, vec![range])
        }
        TicHeaderVersion::Pitch => {
            if mip_levels > 1 || array_layers > 1 || is_3d {
                return Err(GpuExecError::UnsupportedOp {
                    op: "maxwell3d_tic_layout",
                });
            }
            read_tic_pitch_chain(
                tic,
                u32::from(fmt_info.block_w),
                u32::from(fmt_info.block_h),
                fmt_info.bytes_per_block,
                view_h,
                source,
            )?
        }
        TicHeaderVersion::BlockLinear => read_tic_block_linear_chain(
            tic,
            u32::from(fmt_info.block_w),
            u32::from(fmt_info.block_h),
            fmt_info.bytes_per_block,
            is_1d,
            is_3d,
            array_layers,
            min_mip,
            max_mip,
            total_mips,
            turing_gob_swap,
            source,
        )?,
        _ => {
            return Err(GpuExecError::UnsupportedOp {
                op: "maxwell3d_tic_layout",
            });
        }
    };
    let mut raw_pixels = raw_pixels;
    let mut raw_regions = raw_regions;
    let (mut vk_format, mut aspect) = (vk_format, tic_format_aspect(tic.format));
    if stencil_sampling {
        match tic.format.raw() {
            0x0E | 0x29 => {
                compact_depth_stencil_texels_to_s8(&mut raw_pixels, &mut raw_regions, 4, 0);
            }
            0x0D | 0x2A | 0x2B => {
                compact_depth_stencil_texels_to_s8(&mut raw_pixels, &mut raw_regions, 4, 3);
            }
            0x05 | 0x30 => {
                compact_depth_stencil_texels_to_s8(&mut raw_pixels, &mut raw_regions, 8, 4);
            }
            _ => {}
        }
        vk_format = vk::Format::R8_UINT;
        aspect = vk::ImageAspectFlags::COLOR;
    } else {
        match tic.format.raw() {
            0x0E | 0x29 => convert_d24_texels_to_f32(&mut raw_pixels, 8),
            0x0D | 0x2A | 0x2B => convert_d24_texels_to_f32(&mut raw_pixels, 0),
            0x05 | 0x30 => compact_z32_x24s8_texels_to_f32(&mut raw_pixels, &mut raw_regions),
            _ => {}
        }
    }
    let use_astc_bc3 = is_astc && recompress_astc_bc3 && !is_3d;
    let use_gpu_astc_bc3 = use_astc_bc3
        && gpu_astc_decode
        && raw_pixels.len().is_multiple_of(16)
        && raw_regions
            .iter()
            .all(|r| r.buffer_offset.is_multiple_of(16));
    let (pixels, mip_regions, astc_gpu_block_dims) = if use_gpu_astc_bc3 {
        (
            raw_pixels,
            raw_regions,
            Some((u32::from(fmt_info.block_w), u32::from(fmt_info.block_h))),
        )
    } else if is_astc {
        let (p, r) = decode_astc_2d_mip_chain(
            &raw_pixels,
            &raw_regions,
            array_layers,
            u32::from(fmt_info.block_w),
            u32::from(fmt_info.block_h),
            tic.srgb,
            use_astc_bc3,
            allow_astc_pool,
        )?;
        (p, r, None)
    } else {
        (raw_pixels, raw_regions, None)
    };
    let (final_vk_format, final_is_bc) = if use_astc_bc3 {
        let fmt = if tic.srgb {
            vk::Format::BC3_SRGB_BLOCK
        } else {
            vk::Format::BC3_UNORM_BLOCK
        };
        (fmt, true)
    } else {
        (vk_format, is_bc)
    };
    Ok(TicDecodedData {
        vk_format: final_vk_format,
        is_bc: final_is_bc,
        is_texel_buffer,
        aspect,
        target,
        width: view_w,
        height: view_h,
        depth: view_d,
        array_layers,
        view_layers: array_layers,
        mip_levels,
        swizzle,
        mip_regions: Arc::from(mip_regions),
        guest_footprint,
        guest_ranges: Arc::from(guest_ranges),
        content_id: 0,
        pixels: source.texels(pixels),
        astc_gpu_block_dims,
    })
}

/// The bytes of a texture, read from guest memory at once.
pub(super) struct TextureSnapshot<'s> {
    pub(super) base: GpuVAddr,
    pub(super) bytes: &'s [u8],
    /// Where the buffer for the texels comes from.
    pub(super) spare: Option<&'s Arc<SpareBuffers>>,
}

impl TextureSnapshot<'_> {
    fn slice(&self, gpu_va: GpuVAddr, len: usize) -> Result<&[u8], GpuExecError> {
        gpu_va
            .get()
            .checked_sub(self.base.get())
            .and_then(|start| usize::try_from(start).ok())
            .and_then(|start| self.bytes.get(start..start.checked_add(len)?))
            .ok_or_else(|| GpuExecError::UnmappedGpuVa {
                gpu_va,
                len: ByteLen::new(u64::try_from(len).unwrap_or(u64::MAX)),
            })
    }
}

impl TexelSource for TextureSnapshot<'_> {
    fn read(&mut self, va: GpuVAddr, dst: &mut [u8]) -> Result<(), GpuExecError> {
        dst.copy_from_slice(self.slice(va, dst.len())?);
        Ok(())
    }

    fn bytes<'a>(
        &'a mut self,
        va: GpuVAddr,
        len: usize,
        _: &'a mut Vec<u8>,
    ) -> Result<&'a [u8], GpuExecError> {
        self.slice(va, len)
    }

    fn zeros(&self, len: usize) -> Vec<u8> {
        (self.spare).map_or_else(|| vec![0; len], |spare| spare.take_zeroed(len))
    }

    fn texels(&self, bytes: Vec<u8>) -> Texels {
        match self.spare {
            Some(spare) => Texels::with_home(bytes, spare),
            None => Texels::from(bytes),
        }
    }
}

pub(super) fn compute_tic_cache_footprint(tic: &TicDescriptor) -> Option<u64> {
    let fmt_info = tic_format_info(tic.format)?;
    let target = map_tic_texture_type(tic.texture_type);
    let (depth, array_layers) = match target {
        TexTarget::Color1D | TexTarget::Color2D | TexTarget::Color2DMs => (1, 1),
        TexTarget::ColorArray1D | TexTarget::ColorArray2D | TexTarget::ColorArray2DMs => {
            (1, tic.depth.max(1))
        }
        TexTarget::Color3D => (tic.depth.max(1), 1),
        TexTarget::ColorCube => (1, 6),
        TexTarget::ColorArrayCube => (1, tic.depth.max(1).saturating_mul(6)),
    };
    let is_1d = matches!(target, TexTarget::Color1D | TexTarget::ColorArray1D);
    let is_3d = target == TexTarget::Color3D;
    let (min_mip, max_mip, total_mips) = if tic.texture_type == TextureType::Texture2DNoMipmap {
        (0u32, 0u32, 1u32)
    } else {
        if tic.res_min_mip_level > tic.max_mip_level {
            return None;
        }
        let (min_m, max_m) = sampled_levels(tic);
        let total = u32::from(tic.max_mip_level).saturating_add(1);
        (min_m, max_m, total)
    };
    let view_h = if is_1d {
        1
    } else {
        (tic.height >> min_mip).max(1)
    };
    match tic.header_version {
        TicHeaderVersion::OneDBuffer => {
            u64::from(tic.width).checked_mul(u64::from(fmt_info.bytes_per_block))
        }
        TicHeaderVersion::Pitch => {
            let by = ceil_div_u32(view_h, u32::from(fmt_info.block_h));
            u64::from(tic.pitch_bytes).checked_mul(u64::from(by))
        }
        TicHeaderVersion::BlockLinear => {
            let (mip_offsets_arr, mip_count, layer_stride) = compute_block_linear_mip_layout_stack(
                tic.width,
                tic.height,
                depth,
                u32::from(fmt_info.block_w),
                u32::from(fmt_info.block_h),
                fmt_info.bytes_per_block,
                tic.block_size_log2[1],
                tic.block_size_log2[2],
                tic.tile_width_in_gobs,
                is_1d,
                is_3d,
                total_mips,
            )
            .ok()?;
            let mip_offsets = mip_offsets_arr.get(..mip_count)?;
            let mut max_end = 0u64;
            for m in min_mip..=max_mip {
                let mip = *mip_offsets.get(usize::try_from(m).ok()?)?;
                for layer in 0..array_layers {
                    // TIC address names the view's first layer; base_layer is no extra prefix.
                    let abs_layer = u64::from(layer);
                    let rel_end = abs_layer
                        .checked_mul(layer_stride)?
                        .checked_add(mip.offset)?
                        .checked_add(mip.footprint)?;
                    max_end = max_end.max(rel_end);
                }
            }
            Some(max_end)
        }
        _ => None,
    }
}

#[inline]
pub(crate) fn empty_gpu_va_ranges() -> Arc<[viberden_gpu_core::GpuVAddrRange]> {
    static EMPTY_GUEST_RANGES: std::sync::OnceLock<Arc<[viberden_gpu_core::GpuVAddrRange]>> =
        std::sync::OnceLock::new();
    Arc::clone(EMPTY_GUEST_RANGES.get_or_init(|| Arc::from([])))
}

pub(super) fn make_null_decoded_texture_2d(
    stage: ShaderStage,
    slot: u32,
    target: TexTarget,
    sampler: Maxwell3dSamplerConfig,
) -> DecodedTexture2d {
    static NULL_PIXELS_1: std::sync::OnceLock<Texels> = std::sync::OnceLock::new();
    static NULL_PIXELS_6: std::sync::OnceLock<Texels> = std::sync::OnceLock::new();
    static NULL_MIP_REGIONS: std::sync::OnceLock<Arc<[Maxwell3dMipCopyRegion]>> =
        std::sync::OnceLock::new();
    let target = target.on_sample_grid();
    let (array_layers, pixels) = match target {
        TexTarget::ColorCube | TexTarget::ColorArrayCube => (
            6u32,
            (NULL_PIXELS_6.get_or_init(|| Texels::from(vec![0; 24]))).clone(),
        ),
        _ => (
            1u32,
            (NULL_PIXELS_1.get_or_init(|| Texels::from(vec![0; 4]))).clone(),
        ),
    };
    let mip_regions = Arc::clone(NULL_MIP_REGIONS.get_or_init(|| {
        Arc::from([Maxwell3dMipCopyRegion {
            mip_level: 0,
            width: 1,
            height: 1,
            depth: 1,
            buffer_offset: 0,
            buffer_row_length: 0,
            buffer_image_height: 0,
        }])
    }));
    let guest_ranges = empty_gpu_va_ranges();
    DecodedTexture2d {
        stage,
        slot,
        width: 1,
        height: 1,
        depth: 1,
        array_layers,
        view_layers: array_layers,
        mip_levels: 1,
        target,
        format: PixelFormat::Rgba8Unorm,
        vk_format: vk::Format::R8G8B8A8_UNORM,
        is_bc: false,
        is_texel_buffer: false,
        texel_window: None,
        aspect: vk::ImageAspectFlags::COLOR,
        swizzle: [vk::ComponentSwizzle::IDENTITY; 4],
        mip_regions,
        normalized_coords: true,
        sample_grid: None,
        guest_range: None,
        guest_ranges,
        content_id: 0,
        pixels,
        astc_gpu_block_dims: None,
        sampler,
    }
}

/// Views `decoded` as the texture kind the shader declares. A plain texture is also an array of one
/// and an array is also its first element; any other pair has no common view.
pub(crate) fn retarget_decoded_texture(
    mut decoded: TicDecodedData,
    target: TexTarget,
) -> Option<TicDecodedData> {
    use TexTarget::{Color1D, Color2D, ColorArray1D, ColorArray2D, ColorArrayCube, ColorCube};
    if decoded.is_texel_buffer {
        return (target == Color1D).then_some(decoded);
    }
    if decoded.target == target {
        return Some(decoded);
    }
    let kept_layers = match (decoded.target, target) {
        (Color1D, ColorArray1D) | (Color2D, ColorArray2D) | (ColorCube, ColorArrayCube) => {
            decoded.array_layers
        }
        (ColorArray1D, Color1D) | (ColorArray2D, Color2D) => 1,
        (ColorArrayCube, ColorCube) => 6,
        _ => return None,
    };
    let read = usize::try_from(kept_layers).ok()?;
    decoded.guest_ranges = first_guest_ranges(&decoded.guest_ranges, read);
    decoded.view_layers = kept_layers;
    decoded.target = target;
    Some(decoded)
}

fn first_guest_ranges(
    ranges: &Arc<[viberden_gpu_core::GpuVAddrRange]>,
    count: usize,
) -> Arc<[viberden_gpu_core::GpuVAddrRange]> {
    match ranges.get(..count) {
        Some(kept) if kept.len() < ranges.len() => Arc::from(kept),
        _ => Arc::clone(ranges),
    }
}

/// Returns `true` when `tic` is a depth-stencil TIC format whose swizzle selects only the stencil
/// channel (`Vibeden` `vk_texture_cache.cpp:550`).
pub(crate) fn tic_is_stencil_sampling(tic: &TicDescriptor) -> bool {
    let swizzle = tic.swizzle.map(map_tic_swizzle);
    let (depth, stencil) = match tic.format.raw() {
        0x0E | 0x29 => (vk::ComponentSwizzle::G, vk::ComponentSwizzle::R),
        0x05 | 0x0D | 0x2A | 0x2B | 0x30 => (vk::ComponentSwizzle::R, vk::ComponentSwizzle::G),
        _ => return false,
    };
    swizzle.contains(&stencil) && !swizzle.contains(&depth)
}

/// Host channel that holds the guest channel `source` of a packed 16-bit format whose host format
/// has the same bits under other channel names.
fn packed_host_channel(
    format: TextureFormat,
    source: vk::ComponentSwizzle,
) -> vk::ComponentSwizzle {
    use vk::ComponentSwizzle as S;
    match format.raw() {
        // A4B4G4R4 (alpha in the top bits) read as B4G4R4A4.
        0x12 => match source {
            S::R => S::A,
            S::G => S::R,
            S::B => S::G,
            S::A => S::B,
            constant => constant,
        },
        // A1B5G5R5 read as A1R5G5B5.
        0x14 => match source {
            S::R => S::B,
            S::B => S::R,
            same => same,
        },
        _ => source,
    }
}

/// Component swizzle of `tic` on its host format. Depth-stencil formats bind either their depth or
/// stencil aspect (both returned in `R` by Vulkan), remapping the selected channel to `R`.
pub(super) fn tic_host_swizzle(tic: &TicDescriptor) -> [vk::ComponentSwizzle; 4] {
    let swizzle = tic
        .swizzle
        .map(|source| packed_host_channel(tic.format, map_tic_swizzle(source)));
    let (depth, stencil) = match tic.format.raw() {
        0x0E | 0x29 => (vk::ComponentSwizzle::G, vk::ComponentSwizzle::R),
        0x05 | 0x0D | 0x2A | 0x2B | 0x30 => (vk::ComponentSwizzle::R, vk::ComponentSwizzle::G),
        _ => return swizzle,
    };
    let active = if swizzle.contains(&stencil) && !swizzle.contains(&depth) {
        stencil
    } else {
        depth
    };
    swizzle.map(|source| match source {
        s if s == active => vk::ComponentSwizzle::R,
        vk::ComponentSwizzle::ONE => vk::ComponentSwizzle::ONE,
        _ => vk::ComponentSwizzle::ZERO,
    })
}

/// Extracts the 8-bit stencil byte at `stencil_byte_off` from each `texel_stride`-byte depth-stencil
/// texel into tightly packed `R8_UINT` texels and scales mip region `buffer_offset`s accordingly.
fn compact_depth_stencil_texels_to_s8(
    pixels: &mut Vec<u8>,
    regions: &mut [Maxwell3dMipCopyRegion],
    texel_stride: usize,
    stencil_byte_off: usize,
) {
    let mut dst = 0usize;
    let mut src = 0usize;
    while src.saturating_add(texel_stride) <= pixels.len() {
        if let Some(&byte) = pixels.get(src.saturating_add(stencil_byte_off))
            && let Some(out) = pixels.get_mut(dst)
        {
            *out = byte;
        }
        src = src.saturating_add(texel_stride);
        dst = dst.saturating_add(1);
    }
    pixels.truncate(dst);
    let div = u64::try_from(texel_stride).unwrap_or(1).max(1);
    for reg in regions {
        reg.buffer_offset = reg.buffer_offset.checked_div(div).unwrap_or(0);
    }
}

/// Replaces 24-bit depth texels by their `f32` value, the texel layout of `D32_SFLOAT`.
fn convert_d24_texels_to_f32(pixels: &mut [u8], depth_shift: u32) {
    for texel in pixels.as_chunks_mut::<4>().0 {
        let depth = (u32::from_le_bytes(*texel) >> depth_shift) & 0x00FF_FFFF;
        // 24 bits are exact in `f32`.
        #[expect(clippy::cast_precision_loss, reason = "24-bit values are exact in f32")]
        let value = depth as f32 / 16_777_215.0;
        *texel = value.to_le_bytes();
    }
}

/// Compacts 8-byte `Z32_X24S8` / `R32B24G8` texels to 4-byte `D32_SFLOAT` by keeping the first
/// 4 bytes of each 8-byte texel and halving each mip region's `buffer_offset`.
fn compact_z32_x24s8_texels_to_f32(pixels: &mut Vec<u8>, regions: &mut [Maxwell3dMipCopyRegion]) {
    let mut dst = 0usize;
    let mut src = 0usize;
    while src.saturating_add(8) <= pixels.len() {
        let src_end = src.saturating_add(4);
        let dst_end = dst.saturating_add(4);
        if let Some(bytes) = pixels
            .get(src..src_end)
            .and_then(|s| <[u8; 4]>::try_from(s).ok())
            && let Some(out) = pixels.get_mut(dst..dst_end)
        {
            out.copy_from_slice(&bytes);
        }
        src = src.saturating_add(8);
        dst = dst.saturating_add(4);
    }
    pixels.truncate(dst);
    for reg in regions {
        reg.buffer_offset /= 2;
    }
}

#[cfg(test)]
pub(super) fn vk_formats_alias_compatible(a: vk::Format, b: vk::Format) -> bool {
    if a == b {
        return true;
    }
    let compat = crate::resources::compatible_formats_for(a);
    !compat.is_empty() && compat.contains(&b)
}

pub(super) fn vk_formats_mutable_view_compatible(
    base: vk::Format,
    view: vk::Format,
    allow_cross_class: bool,
) -> bool {
    if base == view {
        return true;
    }
    let compat = if allow_cross_class {
        crate::resources::mutable_view_formats_for(base)
    } else {
        crate::resources::compatible_formats_for(base)
    };
    !compat.is_empty() && compat.contains(&view)
}
