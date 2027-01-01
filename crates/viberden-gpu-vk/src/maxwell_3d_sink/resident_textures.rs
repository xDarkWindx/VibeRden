//! Textures that the GPU drew: which surfaces stand for their levels, without guest memory.

use std::sync::Arc;
use std::sync::atomic::Ordering;

use ash::vk;
use viberden_gpu_core::GpuVAddrRange;
use viberden_gpu_core::maxwell::{GpuExecError, GpuMemoryBus};
use viberden_hw_spec::maxwell::{
    MaxwellZetaFormat, MsaaMode, TextureFormat, TextureType, TicDescriptor, TicHeaderVersion,
};
use viberden_shader::{ShaderStage, TexTarget};
use viberden_types::{ByteLen, GpuVAddr};

use super::ranges::PhysRangeList;
use super::texture_cache::{DrawScratchBuffers, TextureDecodeCache};
use super::texture_watch::is_unwritten;
use super::textures::{ResidentTexLookupCtx, tex_sample_grid};
use super::tic::{
    BlockLinearMipLayout, compute_block_linear_mip_layout_stack, compute_tic_cache_footprint,
    sampled_levels, tic_format_info, tic_host_swizzle, tic_is_stencil_sampling,
    vk_formats_mutable_view_compatible,
};
use crate::maxwell_3d::{
    ConvertedLevel, GuestLevel, LevelTexels, MipChainSlice, ResidentSurfaceSnapshot,
    ResidentTexBinding, ResidentTexSource, TexelsBeside, map_tic_format_to_vk, tic_format_aspect,
};
use crate::maxwell_3d_state::{Maxwell3dSampleCount, Maxwell3dSamplerConfig, SampleGrid};
use crate::resident_surfaces::{
    ResidentSurfaceKey, ResidentSurfaceLayout, canonical_resident_color_format, ranges_cover,
    ranges_overlap,
};
use crate::surface_bytes::HandOver;

/// Bytes of a row of texels in one GOB, the unit in which block-linear memory counts widths.
const GOB_ROW_BYTES: u64 = 64;
/// Levels of the largest texture (4096 texels wide) that is put together from surfaces.
const MAX_CHAIN_LEVEL: u8 = 12;
/// Layers of the largest array that is put together from surfaces.
const MAX_CHAIN_LAYERS: u32 = 256;

/// One level of a texture, as its header lays it out.
#[derive(Debug, Clone, Copy)]
pub(super) struct TextureLevel {
    pub(super) width: u32,
    pub(super) height: u32,
    pub(super) depth: u32,
    pub(super) layers: u32,
    pub(super) is_3d: bool,
    pub(super) layout: ResidentSurfaceLayout,
    pub(super) format: TextureFormat,
    pub(super) vk_format: vk::Format,
    /// The shader reads the stencil of a depth format.
    pub(super) reads_stencil: bool,
    /// The sampler compares depths.
    pub(super) compares: bool,
}

/// How the image of a surface stands for a [`TextureLevel`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct LevelView {
    pub(super) vk_format: vk::Format,
    pub(super) aspect: vk::ImageAspectFlags,
    /// Only a copy will do: the level is a part of the surface, or reads its bits as another
    /// format.
    pub(super) copied: bool,
}

impl TextureLevel {
    /// The layout of the only level of `tic`.
    pub(super) fn layout_of(tic: &TicDescriptor) -> Option<ResidentSurfaceLayout> {
        match tic.header_version {
            TicHeaderVersion::Pitch => Some(ResidentSurfaceLayout::Linear {
                pitch_bytes: tic.pitch_bytes,
            }),
            TicHeaderVersion::BlockLinear => Some(ResidentSurfaceLayout::BlockLinear {
                block_height_log2: tic.block_size_log2[1],
                block_depth_log2: tic.block_size_log2[2],
            }),
            _ => None,
        }
    }

    /// The first level of `tic`, a flat texture that is read as float.
    pub(super) fn whole(tic: &TicDescriptor, vk_format: vk::Format) -> Option<Self> {
        Some(Self {
            width: tic.width,
            height: tic.height,
            depth: 1,
            layers: 1,
            is_3d: false,
            layout: Self::layout_of(tic)?,
            format: tic.format,
            vk_format,
            reads_stencil: false,
            compares: false,
        })
    }

    /// The view that shows this level on a surface that starts at the same address, `None` when
    /// their texels are not the same ones.
    pub(super) fn view_of(&self, key: &ResidentSurfaceKey, base: vk::Format) -> Option<LevelView> {
        let texel_bytes = tic_format_info(self.format)
            .filter(|info| info.block_w == 1 && info.block_h == 1)?
            .bytes_per_block;
        if key.layout != self.layout
            || key.bpp_bytes != texel_bytes
            || key.is_3d != self.is_3d
            || key.depth != self.depth
            || key.array_layers != self.layers
        {
            return None;
        }
        let whole = key.width == self.width && key.height == self.height;
        if !whole && !self.is_corner_of(key) {
            return None;
        }
        // Copies are flat images.
        self.view_of_texels(key, base, whole)
            .filter(|view| !(view.copied && self.is_3d))
    }

    fn view_of_texels(
        &self,
        key: &ResidentSurfaceKey,
        base: vk::Format,
        whole: bool,
    ) -> Option<LevelView> {
        if key.is_depth_stencil {
            return self.view_of_depth(base, !whole);
        }
        let view = |vk_format, aspect, copied| LevelView {
            vk_format,
            aspect,
            copied,
        };
        // A shader that reads a depth texture without comparing gets the same number from R32F. The
        // other depth formats have the same format on the host, but not the bits of a float.
        let is_float_depth = matches!(
            depth_surface_format(self.format),
            Some(MaxwellZetaFormat::Z32Float)
        );
        if base == vk::Format::R32_SFLOAT && is_float_depth && !self.compares {
            return Some(view(base, vk::ImageAspectFlags::COLOR, !whole));
        }
        let aspect = tic_format_aspect(self.format);
        if vk_formats_mutable_view_compatible(
            base,
            self.vk_format,
            !key.is_3d && !key.sample_count.is_multisampled(),
        ) {
            return Some(view(self.vk_format, aspect, !whole));
        }
        (aspect == vk::ImageAspectFlags::COLOR).then(|| view(self.vk_format, aspect, true))
    }

    fn view_of_depth(&self, base: vk::Format, copied: bool) -> Option<LevelView> {
        let has_stencil = matches!(
            base,
            vk::Format::D24_UNORM_S8_UINT | vk::Format::D32_SFLOAT_S8_UINT
        );
        if self.reads_stencil && !has_stencil {
            return None;
        }
        let reads_depth = tic_format_aspect(self.format) == vk::ImageAspectFlags::DEPTH
            || matches!(
                self.vk_format,
                vk::Format::D32_SFLOAT
                    | vk::Format::D24_UNORM_S8_UINT
                    | vk::Format::D32_SFLOAT_S8_UINT
                    | vk::Format::R32_SFLOAT
                    | vk::Format::R32_UINT
                    | vk::Format::X8_D24_UNORM_PACK32
            );
        reads_depth.then_some(LevelView {
            vk_format: base,
            aspect: if self.reads_stencil {
                vk::ImageAspectFlags::STENCIL
            } else {
                vk::ImageAspectFlags::DEPTH
            },
            copied,
        })
    }

    /// Whether the texels of this level are the first ones of `key`, a larger surface. Games draw
    /// on surfaces rounded up to whole blocks and sample the part that they need.
    fn is_corner_of(&self, key: &ResidentSurfaceKey) -> bool {
        if self.is_3d || self.layers != 1 || self.width > key.width || self.height > key.height {
            return false;
        }
        let gobs = |width: u32| {
            u64::from(width)
                .saturating_mul(u64::from(key.bpp_bytes))
                .div_ceil(GOB_ROW_BYTES)
        };
        match self.layout {
            ResidentSurfaceLayout::Linear { .. } => true,
            ResidentSurfaceLayout::BlockLinear { .. } => gobs(self.width) == gobs(key.width),
        }
    }
}

/// Whether `(w1, h1)` and `(w2, h2)` share bit-identical BlockLinear GOB row width and vertical
/// block count on a single-layer 2D surface.
#[inline]
pub(super) fn same_block_linear_grid(
    layout: ResidentSurfaceLayout,
    bpp_bytes: u32,
    w1: u32,
    h1: u32,
    w2: u32,
    h2: u32,
) -> bool {
    let ResidentSurfaceLayout::BlockLinear {
        block_height_log2, ..
    } = layout
    else {
        return false;
    };
    let bpp = u64::from(bpp_bytes);
    if bpp == 0 || w1 == 0 || h1 == 0 || w2 == 0 || h2 == 0 {
        return false;
    }
    let bh_rows = 8_u32
        .checked_shl(u32::from(block_height_log2))
        .unwrap_or(u32::MAX);
    let gobs1 = u64::from(w1).saturating_mul(bpp).div_ceil(GOB_ROW_BYTES);
    let gobs2 = u64::from(w2).saturating_mul(bpp).div_ceil(GOB_ROW_BYTES);
    gobs1 == gobs2 && h1.div_ceil(bh_rows) == h2.div_ceil(bh_rows)
}

/// Whether `(logical_w, logical_h)` is a strictly smaller corner of a single-layer 2D `BlockLinear`
/// surface `key` with bit-identical GOB row width and vertical block count (identical physical
/// memory footprint).
#[inline]
pub(super) fn is_same_block_linear_footprint(
    key: &ResidentSurfaceKey,
    logical_w: u32,
    logical_h: u32,
) -> bool {
    if key.is_3d
        || key.array_layers != 1
        || logical_w > key.width
        || logical_h > key.height
        || (logical_w == key.width && logical_h == key.height)
    {
        return false;
    }
    same_block_linear_grid(
        key.layout,
        key.bpp_bytes,
        logical_w,
        logical_h,
        key.width,
        key.height,
    )
}

/// Whether the memory of `key` starts with that of a texture level.
pub(super) fn starts_with(key: &ResidentSurfaceKey, level: &[(u64, u64)]) -> bool {
    let first = |ranges: &[(u64, u64)]| ranges.first().map(|&(start, _)| start);
    key.phys_ranges.as_ref() == level
        || (first(&key.phys_ranges) == first(level) && ranges_cover(&key.phys_ranges, level))
}

/// Whether the surface holds what the memory at `address` holds, or something newer.
fn is_current(
    surface: &ResidentSurfaceSnapshot,
    address: GpuVAddr,
    len: ByteLen,
    bus: &dyn GpuMemoryBus,
) -> bool {
    surface.dirty_on_gpu
        || is_unwritten(
            address,
            len,
            surface.region_write_epoch,
            &surface.page_stamps,
            bus,
        )
}

/// A texture of the kinds that surfaces can stand for.
struct SampledTexture<'a> {
    tic: &'a TicDescriptor,
    stage: ShaderStage,
    slot: u32,
    sampler: Maxwell3dSamplerConfig,
    view_type: vk::ImageViewType,
    sample_grid: Option<SampleGrid>,
    vk_format: vk::Format,
    layers: u32,
    first_level: u8,
    last_level: u8,
}

/// A surface found for a level, and where the level is in guest memory.
struct FoundLevel {
    surface: ResidentSurfaceSnapshot,
    view: LevelView,
    range: GpuVAddrRange,
}

/// Where the levels of one layer are.
struct ChainLayout {
    levels: [BlockLinearMipLayout; 16],
    count: usize,
    layer_stride: u64,
    texel_bytes: u32,
}

impl ChainLayout {
    fn level(&self, level: u8) -> Option<BlockLinearMipLayout> {
        self.levels
            .get(..self.count)?
            .get(usize::from(level))
            .copied()
    }
}

/// What surfaces and guest memory give of a texture that is put together level by level.
#[derive(Default)]
struct Chain {
    slices: Vec<MipChainSlice>,
    /// Come after `slices` in the image: the first one there is a drawn surface.
    converted: Vec<MipChainSlice>,
    guest: Vec<GuestLevel>,
    ranges: Vec<GpuVAddrRange>,
    base: Option<vk::Format>,
    view: Option<LevelView>,
    any_drawn: bool,
}

impl<'a> SampledTexture<'a> {
    fn new(
        tic: &'a TicDescriptor,
        stage: ShaderStage,
        slot: u32,
        target: TexTarget,
        sampler: Maxwell3dSamplerConfig,
    ) -> Option<Self> {
        use TextureType as T;
        let sample_grid = tex_sample_grid(tic, target);
        let (view_type, layers) = match (target.on_sample_grid(), tic.texture_type) {
            (
                TexTarget::Color2D,
                T::Texture2D | T::Texture2DNoMipmap | T::Texture2DArray | T::TextureCubemap,
            ) => (vk::ImageViewType::TYPE_2D, 1),
            (TexTarget::ColorArray2D, T::Texture2DArray) => {
                (vk::ImageViewType::TYPE_2D_ARRAY, tic.depth.max(1))
            }
            (TexTarget::ColorArray2D, T::Texture2D | T::Texture2DNoMipmap | T::TextureCubemap) => {
                (vk::ImageViewType::TYPE_2D_ARRAY, 1)
            }
            (TexTarget::ColorCube, T::TextureCubemap) => (vk::ImageViewType::CUBE, 6),
            (TexTarget::ColorArrayCube, T::TextureCubeArray) => (
                vk::ImageViewType::CUBE_ARRAY,
                tic.depth.max(1).saturating_mul(6),
            ),
            (TexTarget::Color3D, T::Texture3D) => (vk::ImageViewType::TYPE_3D, 1),
            (TexTarget::Color1D, T::Texture1D) => (vk::ImageViewType::TYPE_1D, 1),
            _ => return None,
        };
        let is_cube = matches!(
            view_type,
            vk::ImageViewType::CUBE | vk::ImageViewType::CUBE_ARRAY
        );
        if is_cube && tic.width != tic.height {
            return None;
        }
        let last_level = u8::try_from(sampled_levels(tic).1).ok()?;
        Some(Self {
            tic,
            stage,
            slot,
            sampler,
            view_type,
            sample_grid,
            vk_format: map_tic_format_to_vk(tic.format, tic.component_types, tic.srgb).ok()?,
            layers,
            first_level: tic.res_min_mip_level,
            last_level,
        })
    }

    fn is_3d(&self) -> bool {
        self.view_type == vk::ImageViewType::TYPE_3D
    }

    /// Whether no image of a surface can be seen as the texture, only a copy of its bytes.
    fn is_1d(&self) -> bool {
        self.view_type == vk::ImageViewType::TYPE_1D
    }

    /// Rows of the first level. The header of a texture of one dimension may hold any height.
    fn height(&self) -> u32 {
        if self.is_1d() { 1 } else { self.tic.height }
    }

    fn is_cube(&self) -> bool {
        matches!(
            self.view_type,
            vk::ImageViewType::CUBE | vk::ImageViewType::CUBE_ARRAY
        )
    }

    fn has_one_level(&self) -> bool {
        self.first_level == 0 && self.last_level == 0
    }

    /// Whether the texture has several levels, faces or layers, each of which may be a surface of
    /// its own.
    fn is_chain(&self) -> bool {
        !self.has_one_level() || self.is_cube() || self.layers > 1
    }

    /// Whether [`Self::chain_layout`] applies.
    fn can_be_put_together(&self) -> bool {
        self.tic.header_version == TicHeaderVersion::BlockLinear
            && !self.is_3d()
            && !self.is_1d()
            && self.layers <= MAX_CHAIN_LAYERS
            && self.first_level <= self.last_level
            && self.last_level <= self.tic.max_mip_level
            && self.last_level <= MAX_CHAIN_LEVEL
    }

    fn chain_layout(&self) -> Option<ChainLayout> {
        let info = tic_format_info(self.tic.format)
            .filter(|info| info.block_w == 1 && info.block_h == 1)?;
        let (levels, count, layer_stride) = compute_block_linear_mip_layout_stack(
            self.tic.width,
            self.tic.height,
            1,
            1,
            1,
            info.bytes_per_block,
            self.tic.block_size_log2[1],
            self.tic.block_size_log2[2],
            self.tic.tile_width_in_gobs,
            false,
            false,
            u32::from(self.tic.max_mip_level).saturating_add(1),
        )
        .ok()?;
        Some(ChainLayout {
            levels,
            count,
            layer_stride,
            texel_bytes: info.bytes_per_block,
        })
    }

    fn level(&self, width: u32, height: u32, layout: ResidentSurfaceLayout) -> TextureLevel {
        TextureLevel {
            width,
            height,
            depth: 1,
            layers: 1,
            is_3d: false,
            layout,
            format: self.tic.format,
            vk_format: self.vk_format,
            reads_stencil: tic_is_stencil_sampling(self.tic),
            compares: self.sampler.compare_op.is_some(),
        }
    }

    /// The surface that shows `level`, at `range`.
    fn find(
        level: &TextureLevel,
        range: GpuVAddrRange,
        phys_ranges: &[(u64, u64)],
        ctx: &mut ResidentTexLookupCtx<'_>,
        bus: &dyn GpuMemoryBus,
    ) -> Option<FoundLevel> {
        let &(first_phys, _) = phys_ranges.first()?;
        for surface in ctx.surfaces.starting_at(first_phys) {
            if !starts_with(&surface.key, phys_ranges) {
                continue;
            }
            let Some(view) = level.view_of(&surface.key, surface.base_format) else {
                if !surface.key.is_3d
                    && surface.key.array_layers == 1
                    && (level.width > surface.key.width || level.height > surface.key.height)
                    && level.width >= surface.key.width
                    && level.height >= surface.key.height
                    && same_block_linear_grid(
                        surface.key.layout,
                        surface.key.bpp_bytes,
                        surface.key.width,
                        surface.key.height,
                        level.width,
                        level.height,
                    )
                {
                    ctx.out_unsafe_extents
                        .push((first_phys, level.width, level.height));
                }
                continue;
            };
            if !is_current(surface, range.gpu_va(), range.len(), bus) {
                ctx.skipped_stale_resident = true;
                continue;
            }
            return Some(FoundLevel {
                surface: surface.clone(),
                view,
                range,
            });
        }
        None
    }

    fn bind(
        &self,
        source: ResidentTexSource,
        ranges: impl IntoIterator<Item = GpuVAddrRange>,
        ctx: &mut ResidentTexLookupCtx<'_>,
    ) {
        let counter = match source {
            ResidentTexSource::FeedbackCopy { .. } => ctx.feedback_copies,
            _ => ctx.as_tex_hits,
        };
        counter.fetch_add(1, Ordering::Relaxed);
        ctx.out_guest_ranges.extend(ranges);
        ctx.push_binding(
            ResidentTexBinding {
                stage: self.stage,
                slot: self.slot,
                sampler: self.sampler,
                source,
                view_type: self.view_type,
                sample_grid: self.sample_grid,
            },
            self.tic.normalized_coords,
        );
    }

    /// Binds the image of one surface, or a copy of the `extent` of it that the texture shows.
    fn bind_surface(
        &self,
        found: FoundLevel,
        extent: (u32, u32),
        ctx: &mut ResidentTexLookupCtx<'_>,
    ) -> bool {
        let FoundLevel {
            surface,
            view,
            range,
        } = found;
        let swizzle = tic_host_swizzle(self.tic);
        // A draw cannot sample an image that it also writes.
        let is_written = ranges_overlap(&surface.key.phys_ranges, ctx.active_write_ranges);
        if is_written && self.is_3d() {
            return false;
        }
        let source = if view.copied || is_written {
            if view.copied
                && is_same_block_linear_footprint(&surface.key, extent.0, extent.1)
                && let Some(&(first_phys, _)) = surface.key.phys_ranges.first()
            {
                ctx.out_learned_extents.push((
                    first_phys,
                    surface.key.width,
                    surface.key.height,
                    extent.0,
                    extent.1,
                ));
            }
            ResidentTexSource::FeedbackCopy {
                handle: surface.handle,
                image_id: Some(surface.image_id),
                surface_key: surface.key,
                vk_format: view.vk_format,
                aspect: view.aspect,
                swizzle,
                copy_extent: view.copied.then_some(extent),
            }
        } else {
            ResidentTexSource::Direct {
                handle: surface.handle,
                image_id: Some(surface.image_id),
                surface_key: surface.key,
                vk_format: view.vk_format,
                aspect: view.aspect,
                swizzle,
            }
        };
        self.bind(source, [range], ctx);
        true
    }

    /// Binds a texture whose levels are all surfaces.
    fn bind_drawn_chain(
        &self,
        ctx: &mut ResidentTexLookupCtx<'_>,
        bus: &mut dyn GpuMemoryBus,
    ) -> Result<bool, GpuExecError> {
        if !self.can_be_put_together() {
            return Ok(ctx.goes_through_memory("levels_or_layers"));
        }
        // Cheap way out for the many textures that no surface has to do with.
        if self.first_level == 0
            && let Ok(ranges) =
                ctx.phys_range_cache
                    .resolve(self.tic.address, ByteLen::new(4096), bus)
            && let Some(&(first_phys, _)) = ranges.first()
            && ctx.surfaces.starting_at(first_phys).next().is_none()
        {
            return Ok(ctx.goes_through_memory("no_level_drawn"));
        }
        let Some(layout) = self.chain_layout() else {
            return Ok(ctx.goes_through_memory("chain_layout"));
        };
        let mut chain = Chain::default();
        for (layer, index) in self.slices() {
            let Some((level, range)) = self.slice(&layout, layer, index) else {
                return Ok(ctx.goes_through_memory("chain_layout"));
            };
            chain.ranges.push(range);
            let Some(found) = self.find_slice(&level, range, ctx, bus)? else {
                return Ok(ctx.goes_through_memory("level_not_found"));
            };
            if !found.surface.dirty_on_gpu {
                ctx.any_clean_resident_hit = true;
            }
            if self.layers == 1 && self.first_level == self.last_level {
                return Ok(self.bind_surface(found, (level.width, level.height), ctx));
            }
            if !chain.add(found, layer, self.level_in_view(index), &level) {
                return Ok(ctx.goes_through_memory("levels_differ"));
            }
        }
        Ok(self.bind_chain(chain, ctx))
    }

    /// Binds a texture that the GPU drew only in part. What no surface holds as such comes from one
    /// that has its bytes in another way, or from memory.
    fn bind_partly_drawn_chain(
        &self,
        header: [u32; 8],
        ctx: &mut ResidentTexLookupCtx<'_>,
        cache: &mut TextureDecodeCache,
        scratch: &mut DrawScratchBuffers,
        bus: &mut dyn GpuMemoryBus,
    ) -> Result<bool, GpuExecError> {
        if !self.is_chain() {
            return Ok(false);
        }
        if !self.can_be_put_together() || self.tic.msaa_mode != MsaaMode::Msaa1x1 {
            return Ok(ctx.goes_through_memory("levels_or_layers"));
        }
        let Some(layout) = self.chain_layout() else {
            return Ok(ctx.goes_through_memory("chain_layout"));
        };
        let mut chain = Chain::default();
        let mut missing = Vec::new();
        for (layer, index) in self.slices() {
            let Some((level, range)) = self.slice(&layout, layer, index) else {
                return Ok(ctx.goes_through_memory("chain_layout"));
            };
            chain.ranges.push(range);
            if let Some(found) = self.find_slice(&level, range, ctx, bus)? {
                chain.any_drawn |= found.surface.dirty_on_gpu;
                if !chain.add(found, layer, self.level_in_view(index), &level) {
                    return Ok(ctx.goes_through_memory("levels_differ"));
                }
            } else {
                missing.push((layer, index, range));
            }
        }
        // Without a level that only the GPU has, the texture is one like any other.
        let Some(base) = chain.base.filter(|_| chain.any_drawn) else {
            return Ok(ctx.goes_through_memory("no_level_drawn"));
        };
        let reads_stencil = tic_is_stencil_sampling(self.tic);
        let shows_stencil = |view: LevelView| view.aspect == vk::ImageAspectFlags::STENCIL;
        if reads_stencil && !chain.view.is_some_and(shows_stencil) {
            return Ok(ctx.goes_through_memory("stencil"));
        }
        let texel_format = if reads_stencil {
            vk::Format::R8_UINT
        } else {
            self.vk_format
        };
        for (layer, index, range) in missing {
            let Some(level) = layout.level(index) else {
                return Ok(ctx.goes_through_memory("chain_layout"));
            };
            let tic = level_header(self.tic, &level, range.gpu_va());
            let phys_ranges = ctx
                .phys_range_cache
                .resolve_texture(&tic, range.len(), bus)?;
            let under_surface = ctx.land_handle.overlaps_dirty_phys_ranges(&phys_ranges);
            if under_surface {
                let mip = self.level_in_view(index);
                match self.converted_slice(&tic, &phys_ranges, (layer, mip), &chain, ctx, bus) {
                    Ok(slice) => {
                        chain.converted.push(slice);
                        continue;
                    }
                    Err(why) => ctx.through_memory = why,
                }
            }
            if under_surface
                && ctx
                    .land_handle
                    .land_overlapping_phys_ranges(&phys_ranges, bus)?
                    > 0
            {
                ctx.land_handle
                    .count_texture_landing(&tic, ctx, &phys_ranges);
            }
            if compute_tic_cache_footprint(&tic) != Some(level.footprint) {
                return Ok(ctx.goes_through_memory("level_header"));
            }
            // No header has these last words, so the key is that of no texture.
            let [w0, w1, w2, w3, ..] = header;
            let place = (layer << 8) | u32::from(index);
            let key = [w0, w1, w2, w3, u32::MAX, level.width, level.height, place];
            let decoded =
                cache.get_or_decode_with_fast_path(&tic, key, bus, scratch, under_surface)?;
            let texels = u64::from(level.width).saturating_mul(u64::from(level.height));
            let texel_bytes = match decoded.vk_format {
                vk::Format::D32_SFLOAT => 4,
                vk::Format::D16_UNORM => 2,
                vk::Format::R8_UINT if reads_stencil => 1,
                _ => layout.texel_bytes,
            };
            if decoded.vk_format != texel_format
                || decoded.content_id == 0
                || u64::try_from(decoded.pixels.len()).ok()
                    != texels.checked_mul(u64::from(texel_bytes))
            {
                return Ok(ctx.goes_through_memory("level_texels"));
            }
            let Some(beside) = TexelsBeside::new(base, decoded.vk_format) else {
                return Ok(ctx.goes_through_memory("level_format"));
            };
            chain.guest.push(GuestLevel {
                layer,
                mip: self.level_in_view(index),
                width: level.width,
                height: level.height,
                content_id: decoded.content_id,
                pixels: decoded.pixels,
                beside,
            });
        }
        Ok(self.bind_chain(chain, ctx) || ctx.goes_through_memory("level_views"))
    }

    /// The level of the header `tic`, which no surface holds as such, for the image that `chain` is
    /// copied to. `Err` says why its bytes have to go through memory.
    fn converted_slice(
        &self,
        tic: &TicDescriptor,
        phys_ranges: &PhysRangeList,
        (layer, mip): (u32, u32),
        chain: &Chain,
        ctx: &ResidentTexLookupCtx<'_>,
        bus: &dyn GpuMemoryBus,
    ) -> Result<MipChainSlice, &'static str> {
        let level = SampledTexture {
            tic,
            stage: self.stage,
            slot: self.slot,
            sampler: self.sampler,
            view_type: vk::ImageViewType::TYPE_2D,
            sample_grid: None,
            vk_format: self.vk_format,
            layers: 1,
            first_level: 0,
            last_level: 0,
        };
        let mut slice = level.converted(phys_ranges, LevelTexels::All, ctx, bus)?;
        let beside = chain.slices.first().ok_or("no_level_drawn")?;
        let target = slice.converted.as_ref().map(|level| &level.plan.target);
        let target = target.ok_or("shape")?;
        // Depth of 16 bits is the only one whose texels in the image are not a float or 24 bits, and
        // the bits of a float are not a number of 24 bits.
        let is_float = target.key.zeta_guest_format == Some(MaxwellZetaFormat::Z32Float.raw());
        let has_same_texels = target.key.is_depth_stencil == beside.surface.is_depth_stencil
            && chain.base != Some(vk::Format::D16_UNORM)
            && !(is_float && chain.base == Some(vk::Format::D24_UNORM_S8_UINT));
        if !has_same_texels {
            return Err("level_format");
        }
        if tic_is_stencil_sampling(tic) && !target.bytes.has_stencil() {
            return Err("stencil");
        }
        (slice.layer, slice.mip) = (layer, mip);
        Ok(slice)
    }

    /// The texture, which has one level, as a copy of the bytes of the drawn surfaces that have them.
    fn converted(
        &self,
        phys_ranges: &PhysRangeList,
        texels: LevelTexels,
        ctx: &ResidentTexLookupCtx<'_>,
        bus: &dyn GpuMemoryBus,
    ) -> Result<MipChainSlice, &'static str> {
        let turing_gob_swap = ctx.converts_with_gob_swap.ok_or("policy")?;
        let level = self.as_surface(phys_ranges).ok_or("texture_shape")?;
        // What is after the last row of the texture is not read, whoever has it.
        let drawn: Vec<_> = ctx.surfaces.drawn_on(&level.rows()).collect();
        let surface = drawn.first().ok_or("nothing_drawn")?;
        let owned: Vec<Arc<[(u64, u64)]>> = drawn.iter().map(|s| s.owned_rows()).collect();
        let sources: Vec<(&ResidentSurfaceKey, &[(u64, u64)])> = drawn
            .iter()
            .zip(owned.iter())
            .map(|(surface, rows)| (&surface.key, rows.as_ref()))
            .collect();
        let source_image_ids: Vec<u64> = drawn.iter().map(|s| s.image_id).collect();
        let plan = HandOver::plan_owned(&level, &sources)?.only_reading();
        if !plan.from_memory.is_empty() && !ctx.completes_from_memory {
            return Err("partly_in_memory");
        }
        let from_memory = read_pieces(&plan.from_memory, bus)?;
        Ok(MipChainSlice {
            surface: surface.key.clone(),
            handle: surface.handle,
            image_id: None,
            layer: 0,
            mip: 0,
            width: self.tic.width,
            height: self.height(),
            converted: Some(Arc::new(ConvertedLevel {
                plan,
                source_image_ids,
                from_memory,
                texels,
                turing_gob_swap,
            })),
        })
    }

    fn slices(&self) -> impl Iterator<Item = (u32, u8)> + use<> {
        let levels = self.first_level..=self.last_level;
        (0..self.layers).flat_map(move |layer| levels.clone().map(move |level| (layer, level)))
    }

    fn level_in_view(&self, level: u8) -> u32 {
        u32::from(level.saturating_sub(self.first_level))
    }

    fn slice(
        &self,
        layout: &ChainLayout,
        layer: u32,
        index: u8,
    ) -> Option<(TextureLevel, GpuVAddrRange)> {
        let mip = layout.level(index)?;
        let offset = u64::from(layer)
            .checked_mul(layout.layer_stride)?
            .checked_add(mip.offset)?;
        let address = self.tic.address.checked_add(ByteLen::new(offset))?;
        let level = self.level(
            mip.width,
            mip.height,
            ResidentSurfaceLayout::BlockLinear {
                block_height_log2: mip.height_log2,
                block_depth_log2: mip.depth_log2,
            },
        );
        Some((
            level,
            GpuVAddrRange::new(address, ByteLen::new(mip.footprint)).ok()?,
        ))
    }

    /// The memory of a level. A sparse texture may lack some of it, and then no surface has it.
    fn resolve_surface(
        &self,
        address: GpuVAddr,
        len: ByteLen,
        ctx: &mut ResidentTexLookupCtx<'_>,
        bus: &dyn GpuMemoryBus,
    ) -> Result<Option<PhysRangeList>, GpuExecError> {
        match ctx.phys_range_cache.resolve(address, len, bus) {
            Err(GpuExecError::UnmappedGpuVa { .. }) if self.tic.is_sparse => Ok(None),
            ranges => ranges.map(Some),
        }
    }

    fn find_slice(
        &self,
        level: &TextureLevel,
        range: GpuVAddrRange,
        ctx: &mut ResidentTexLookupCtx<'_>,
        bus: &mut dyn GpuMemoryBus,
    ) -> Result<Option<FoundLevel>, GpuExecError> {
        let Some(phys_ranges) = self.resolve_surface(range.gpu_va(), range.len(), ctx, bus)? else {
            return Ok(None);
        };
        // The image that the levels are copied to has one sample per texel.
        Ok(Self::find(level, range, &phys_ranges, ctx, bus)
            .filter(|found| found.surface.key.sample_count == Maxwell3dSampleCount::S1))
    }

    fn bind_chain(&self, chain: Chain, ctx: &mut ResidentTexLookupCtx<'_>) -> bool {
        let Some(view) = chain.view else {
            return false;
        };
        let source = ResidentTexSource::MipChainAssemble {
            mips: chain.slices.into_iter().chain(chain.converted).collect(),
            guest_levels: Arc::from(chain.guest),
            mip_levels: self.level_in_view(self.last_level).saturating_add(1),
            array_layers: self.layers,
            cube_compatible: self.is_cube(),
            vk_format: view.vk_format,
            aspect: view.aspect,
            swizzle: tic_host_swizzle(self.tic),
        };
        self.bind(source, chain.ranges, ctx);
        true
    }

    /// Whether the header names nothing but the level that [`Self::bind_whole`] looks up.
    const fn is_all_of_the_header(&self) -> bool {
        self.layers > 1 || (self.tic.max_mip_level == 0 && self.tic.res_max_mip_level == 0)
    }

    /// Binds a texture of one level that a surface holds, with every layer of it. Gives the memory
    /// of the level when there is none.
    fn bind_whole(
        &self,
        ctx: &mut ResidentTexLookupCtx<'_>,
        bus: &mut dyn GpuMemoryBus,
    ) -> Result<(bool, Option<PhysRangeList>), GpuExecError> {
        let mut first_level = *self.tic;
        if self.layers == 1 {
            first_level.max_mip_level = 0;
            first_level.res_max_mip_level = 0;
        }
        let (Some(footprint), Some(layout)) = (
            compute_tic_cache_footprint(&first_level),
            TextureLevel::layout_of(self.tic),
        ) else {
            return Ok((false, None));
        };
        let len = ByteLen::new(footprint);
        let Some(phys_ranges) = self.resolve_surface(self.tic.address, len, ctx, bus)? else {
            return Ok((false, None));
        };
        let level = TextureLevel {
            depth: if self.is_3d() {
                self.tic.depth.max(1)
            } else {
                1
            },
            layers: self.layers,
            is_3d: self.is_3d(),
            ..self.level(self.tic.width, self.tic.height, layout)
        };
        if !self.is_1d()
            && let Ok(range) = GpuVAddrRange::new(self.tic.address, ByteLen::new(footprint))
            && let Some(found) = Self::find(&level, range, &phys_ranges, ctx, bus)
            && (!self.is_cube() || found.surface.key.may_be_cubes())
        {
            let is_clean = !found.surface.dirty_on_gpu;
            if self.bind_surface(found, (level.width, level.height), ctx) {
                ctx.any_clean_resident_hit |= is_clean;
                return Ok((true, None));
            }
        }
        Ok((false, Some(phys_ranges)))
    }

    /// The surface that the bytes of the texture, at `phys_ranges`, would be. `None` when a texel
    /// in guest memory is not one of an image.
    fn as_surface(&self, phys_ranges: &PhysRangeList) -> Option<ResidentSurfaceKey> {
        let tic = self.tic;
        let texel = tic_format_info(tic.format)
            .filter(|info| info.block_w == 1 && info.block_h == 1 && info.bytes_per_block > 0)?;
        let is_depth = tic_format_aspect(tic.format) == vk::ImageAspectFlags::DEPTH;
        let zeta_guest_format = if is_depth {
            Some(depth_surface_format(tic.format)?.raw())
        } else {
            None
        };
        let one_level = !self.is_3d() && !self.is_chain() && self.has_one_level();
        let flat = tic.msaa_mode == MsaaMode::Msaa1x1 && self.sample_grid.is_none();
        if !one_level || !flat || tic.tile_width_in_gobs != 0 {
            return None;
        }
        Some(ResidentSurfaceKey {
            phys_ranges: Arc::clone(phys_ranges),
            width: tic.width,
            height: self.height(),
            depth: 1,
            is_3d: false,
            array_layers: 1,
            bpp_bytes: texel.bytes_per_block,
            layout: TextureLevel::layout_of(tic)?,
            sample_count: Maxwell3dSampleCount::S1,
            is_depth_stencil: is_depth,
            canonical_format: canonical_resident_color_format(self.vk_format),
            zeta_guest_format,
        })
    }

    /// Binds a texture whose bytes are in surfaces that lay them out in another way or take them
    /// for something else, as a copy that the GPU converts. `Err` says why there is none.
    fn bind_converted(
        &self,
        phys_ranges: &PhysRangeList,
        ctx: &mut ResidentTexLookupCtx<'_>,
        bus: &dyn GpuMemoryBus,
    ) -> Result<(), &'static str> {
        let reads_stencil = tic_is_stencil_sampling(self.tic);
        let texels = LevelTexels::Read {
            stencil: reads_stencil,
        };
        let slice = self.converted(phys_ranges, texels, ctx, bus)?;
        let target = slice.converted.as_ref().map(|level| &level.plan.target);
        let target = target.ok_or("shape")?;
        // Not every device has images of one dimension with depths.
        if self.is_1d() && target.key.is_depth_stencil {
            return Err("depth_1d");
        }
        let range = GpuVAddrRange::new(self.tic.address, ByteLen::new(target.bytes.len))
            .map_err(|_| "address")?;
        // What the texture is when guest memory has it.
        let (vk_format, aspect) = match (reads_stencil, target.key.is_depth_stencil) {
            (true, _) => (vk::Format::R8_UINT, vk::ImageAspectFlags::COLOR),
            (false, true) => (vk::Format::D32_SFLOAT, vk::ImageAspectFlags::DEPTH),
            (false, false) => (self.vk_format, vk::ImageAspectFlags::COLOR),
        };
        let source = ResidentTexSource::MipChainAssemble {
            mips: Arc::from([slice]),
            guest_levels: Arc::default(),
            mip_levels: 1,
            array_layers: 1,
            cube_compatible: false,
            vk_format,
            aspect,
            swizzle: tic_host_swizzle(self.tic),
        };
        self.bind(source, [range], ctx);
        Ok(())
    }
}

/// The bytes of guest memory in `ranges`, one after the other.
fn read_pieces(ranges: &[(u64, u64)], bus: &dyn GpuMemoryBus) -> Result<Arc<[u8]>, &'static str> {
    // They are read and sent each time. A cache keeps the texels of what is mostly in memory.
    const MOST: u64 = 1 << 20;
    let len = ranges
        .iter()
        .fold(0_u64, |sum, &(_, len)| sum.saturating_add(len));
    if len > MOST {
        return Err("mostly_in_memory");
    }
    let mut bytes = vec![0; usize::try_from(len).map_err(|_| "mostly_in_memory")?];
    let mut left = bytes.as_mut_slice();
    for &(start, len) in ranges {
        let (piece, others) = usize::try_from(len)
            .ok()
            .and_then(|len| left.split_at_mut_checked(len))
            .ok_or("mostly_in_memory")?;
        if !bus.read_physical_bytes(start, piece) {
            return Err("memory_is_owed");
        }
        left = others;
    }
    Ok(Arc::from(bytes))
}

/// The depth surface whose texels have the bits of the texture format `format`.
const fn depth_surface_format(format: TextureFormat) -> Option<MaxwellZetaFormat> {
    Some(match format.raw() {
        0x2F => MaxwellZetaFormat::Z32Float,
        0x3A => MaxwellZetaFormat::Z16Unorm,
        0x0E | 0x29 => MaxwellZetaFormat::Z24UnormS8Uint,
        // The last one names no stencil, but a texture may still read that byte.
        0x0D | 0x2B | 0x2A => MaxwellZetaFormat::S8Z24Unorm,
        0x05 | 0x30 => MaxwellZetaFormat::Z32FloatX24S8Uint,
        _ => return None,
    })
}

impl Chain {
    /// Adds the level `mip` of `layer`. `false` when its image cannot be copied to the others'.
    fn add(&mut self, found: FoundLevel, layer: u32, mip: u32, level: &TextureLevel) -> bool {
        let base = found.surface.base_format;
        let first = *self.base.get_or_insert(base);
        // Depth and color, or two kinds of depth, are not copied to one another.
        let is_depth = found.surface.key.is_depth_stencil;
        let others_are_depth = self
            .slices
            .first()
            .map_or(is_depth, |slice| slice.surface.is_depth_stencil);
        if others_are_depth != is_depth || (first != base && is_depth) {
            return false;
        }
        self.view.get_or_insert(found.view);
        self.slices.push(MipChainSlice {
            surface: found.surface.key,
            handle: found.surface.handle,
            image_id: Some(found.surface.image_id),
            layer,
            mip,
            width: level.width,
            height: level.height,
            converted: None,
        });
        true
    }
}

/// The header of one `level` of `tic` as a texture of its own.
fn level_header(tic: &TicDescriptor, level: &BlockLinearMipLayout, at: GpuVAddr) -> TicDescriptor {
    TicDescriptor {
        address: at,
        texture_type: TextureType::Texture2DNoMipmap,
        width: level.width,
        height: level.height,
        depth: 1,
        base_layer: 0,
        max_mip_level: 0,
        res_min_mip_level: 0,
        res_max_mip_level: 0,
        block_size_log2: [tic.block_size_log2[0], level.height_log2, level.depth_log2],
        tile_width_in_gobs: if level.tiled_row_bytes == level.row_bytes {
            0
        } else {
            tic.tile_width_in_gobs
        },
        ..*tic
    }
}

/// Binds the texture of `tic` from the surfaces that hold all of it. When there are none, gives
/// the memory of the texture if it was looked up in full.
#[expect(
    clippy::too_many_arguments,
    reason = "names the slot and the texture of one lookup"
)]
pub(super) fn try_resolve_resident_tex_binding(
    tic: &TicDescriptor,
    stage: ShaderStage,
    slot: u32,
    target: TexTarget,
    sampler: Maxwell3dSamplerConfig,
    speculative_heap: bool,
    ctx: &mut ResidentTexLookupCtx<'_>,
    bus: &mut dyn GpuMemoryBus,
) -> Result<(bool, Option<PhysRangeList>), GpuExecError> {
    ctx.through_memory = "no_surfaces";
    if ctx.surfaces.list().is_empty() {
        return Ok((false, None));
    }
    // The heap declares every texture as float, and a stencil reads as an integer.
    ctx.through_memory = "heap";
    if speculative_heap && tic_is_stencil_sampling(tic) {
        return Ok((false, None));
    }
    ctx.through_memory = "target";
    let Some(texture) = SampledTexture::new(tic, stage, slot, target, sampler) else {
        return Ok((false, None));
    };
    ctx.through_memory = "levels_or_layers";
    // If not, an array or a cube may be one surface with all of its layers.
    if texture.is_chain() && !texture.is_3d() && texture.bind_drawn_chain(ctx, bus)? {
        return Ok((true, None));
    }
    if !texture.has_one_level() {
        return Ok((false, None));
    }
    ctx.through_memory = "unmapped";
    let (bound, phys_ranges) = texture.bind_whole(ctx, bus)?;
    ctx.through_memory = match &phys_ranges {
        _ if bound => return Ok((true, phys_ranges)),
        None => "footprint",
        // Most slots over a part of a surface are left from another use of the memory, and a copy
        // for each of them after every draw is work for nothing.
        Some(phys_ranges)
            if speculative_heap
                && (ctx.surfaces.drawn_on(phys_ranges)).any(|surface| {
                    surface.is_partial() || surface.key.phys_ranges != *phys_ranges
                }) =>
        {
            "heap"
        }
        Some(phys_ranges) => match texture.bind_converted(phys_ranges, ctx, bus) {
            Ok(()) => return Ok((true, None)),
            Err(why) => why,
        },
    };
    Ok((
        false,
        phys_ranges.filter(|_| texture.is_all_of_the_header()),
    ))
}

/// Binds the texture of `tic` from the surfaces that hold some of its levels, and the rest of it
/// from guest memory. `header` are the words of `tic`.
#[expect(
    clippy::too_many_arguments,
    reason = "names the slot and the texture of one lookup"
)]
pub(super) fn try_bind_partly_drawn_texture(
    tic: &TicDescriptor,
    header: [u32; 8],
    stage: ShaderStage,
    slot: u32,
    target: TexTarget,
    sampler: Maxwell3dSamplerConfig,
    ctx: &mut ResidentTexLookupCtx<'_>,
    cache: &mut TextureDecodeCache,
    scratch: &mut DrawScratchBuffers,
    bus: &mut dyn GpuMemoryBus,
) -> Result<bool, GpuExecError> {
    let Some(texture) = SampledTexture::new(tic, stage, slot, target, sampler) else {
        return Ok(false);
    };
    texture.bind_partly_drawn_chain(header, ctx, cache, scratch, bus)
}
