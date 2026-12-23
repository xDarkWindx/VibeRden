//! Textures bound to a draw, from the cache, resident surfaces or guest memory.

use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use ash::vk;
use viberden_gpu_core::PixelFormat;
use viberden_gpu_core::maxwell::{
    GpuExecError, GpuMemoryBus, Maxwell3dConstBufferBinding, Maxwell3dDescriptorPool,
    Maxwell3dDrawSnapshot, NativeRootTables,
};
use viberden_hw_spec::maxwell::{
    MsaaMode, TextureHandle, TextureType, TicDescriptor, TicHeaderVersion, TscDescriptor,
};
use viberden_shader::{ShaderStage, TexTarget, Texture2dBinding, texture_2d_descriptor_binding};
use viberden_types::{ByteLen, ContentEpoch, GpuVAddr, PageIndex};

use super::bindless_heap::{CachedHeapCandidateSlot, CachedHeapMipChainCandidate};
use super::cbufs::{read_cbuf_word, read_native_root_table_word, stage_const_buffers};
use super::descriptor_cache::{
    CachedResidentTexFast, CachedResidentTexFastSource, CachedStaticTexFast, CachedTicSlot,
    DescriptorPoolCache, tic_raw_address_is_unmapped,
};
use super::handles::VkMaxwell3dLandHandle;
use super::ranges::{PhysRangeCache, PhysRangeList};
use super::state::first_stage;
use super::texture_cache::{DrawScratchBuffers, RegionEpochs, TextureDecodeCache};
use super::tic::{
    BlockLinearMipLayout, DecodedTexture2d, build_sampler_from_tsc,
    compute_block_linear_mip_layout_stack, compute_tic_cache_footprint, decode_tic_metadata_only,
    format_tic_diagnostic, format_tic_unmapped_diagnostic, make_null_decoded_texture_2d,
    read_descriptor_words, read_tic_texture_data_with_gob_swap, retarget_decoded_texture,
    tic_format_info, tic_host_swizzle, tic_is_stencil_sampling, vk_formats_alias_compatible,
};
use super::worker::{CbufData, OptionalDrawStages, empty_bytes_arc};
use super::{BIND_GROUP_STAGE_FRAGMENT, BIND_GROUP_STAGE_VERTEX};
use crate::maxwell_3d::{
    MipChainSlice, ResidentSurfaceSnapshot, ResidentTexBinding, ResidentTexSource,
    map_tic_format_to_vk, tic_format_aspect,
};
use crate::maxwell_3d_state::{MAX_TEXTURE_2D_SLOTS, Maxwell3dSamplerConfig, SampleGrid};
use crate::resident_surfaces::{FxHashMap, ResidentSurfaceLayout, ranges_overlap};

/// The resident surface behind a mip level and how to view it.
type ResidentMipSource = (
    ResidentSurfaceSnapshot,
    GpuVAddr,
    u64,
    bool,
    vk::ImageAspectFlags,
    vk::Format,
);

/// Fetches and decodes all referenced 2D textures for `stage` from guest TIC/TSC descriptor pools
/// and GPU memory.
#[expect(
    clippy::too_many_arguments,
    reason = "resolves guest bindless TIC/TSC descriptors with selector mode from GPU RAM"
)]
pub fn fetch_maxwell_textures_2d(
    stage: ShaderStage,
    bindings: &[Texture2dBinding],
    stage_cbufs: &[Option<Maxwell3dConstBufferBinding>],
    tex_cb_index: u32,
    via_header_index: bool,
    header_pool: Maxwell3dDescriptorPool,
    sampler_pool: Maxwell3dDescriptorPool,
    bus: &mut dyn GpuMemoryBus,
) -> Result<Vec<DecodedTexture2d>, GpuExecError> {
    fetch_maxwell_textures_2d_with_cache(
        stage,
        bindings,
        stage_cbufs,
        tex_cb_index,
        via_header_index,
        header_pool,
        sampler_pool,
        bus,
        None,
        None,
        None,
    )
}

pub(super) struct ResidentTexLookupCtx<'a> {
    pub(super) snapshots: &'a [ResidentSurfaceSnapshot],
    /// Pre-indexed set of `snap.key.phys_ranges[0].0` across `snapshots` for O(1) miss rejection.
    pub(super) snapshot_first_phys: Option<&'a FxHashMap<u64, Vec<usize>>>,
    pub(super) topology_epoch: u64,
    pub(super) land_epoch: u64,
    pub(super) active_write_ranges: &'a [(u64, u64)],
    pub(super) land_handle: &'a VkMaxwell3dLandHandle,
    pub(super) phys_range_cache: &'a mut PhysRangeCache,
    pub(super) out_bindings: Vec<(ResidentTexBinding, bool)>,
    pub(super) out_guest_ranges: Vec<viberden_gpu_core::GpuVAddrRange>,
    pub(super) as_tex_hits: &'a AtomicU64,
    pub(super) feedback_copies: &'a AtomicU64,
    pub(super) skipped_stale_resident: bool,
    pub(super) any_clean_resident_hit: bool,
    pub(super) out_heap_candidates: Vec<CachedHeapCandidateSlot>,
    pub(super) out_heap_mip_candidates: Vec<CachedHeapMipChainCandidate>,
}

/// Snapshots listed by `indices`, or every snapshot when no index applies.
pub(super) fn candidate_snapshots<'a>(
    snapshots: &'a [ResidentSurfaceSnapshot],
    indices: Option<&'a [usize]>,
) -> impl Iterator<Item = &'a ResidentSurfaceSnapshot> {
    let count = indices.map_or(snapshots.len(), <[usize]>::len);
    (0..count).filter_map(move |pos| match indices {
        Some(indices) => snapshots.get(*indices.get(pos)?),
        None => snapshots.get(pos),
    })
}

#[expect(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    reason = "matches a texture against each resident surface kind in priority order"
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
    if ctx.snapshots.is_empty() {
        return Ok((false, None));
    }
    let sample_grid = tex_sample_grid(tic, target);
    let target = target.on_sample_grid();
    let view_type = match target {
        TexTarget::Color2D => vk::ImageViewType::TYPE_2D,
        TexTarget::ColorArray2D => vk::ImageViewType::TYPE_2D_ARRAY,
        TexTarget::ColorCube => vk::ImageViewType::CUBE,
        TexTarget::Color3D => vk::ImageViewType::TYPE_3D,
        _ => return Ok((false, None)),
    };
    let is_3d = target == TexTarget::Color3D;
    let expected_layers = if target == TexTarget::ColorCube
        && tic.texture_type == TextureType::TextureCubemap
    {
        6
    } else if target == TexTarget::ColorArray2D && tic.texture_type == TextureType::Texture2DArray {
        tic.depth.max(1)
    } else {
        1
    };
    let eff_max_mip = if tic.texture_type == TextureType::Texture2DNoMipmap {
        0
    } else if tic.res_max_mip_level >= tic.res_min_mip_level {
        tic.res_max_mip_level.min(tic.max_mip_level)
    } else {
        tic.max_mip_level
    };
    if !matches!(
        tic.texture_type,
        TextureType::Texture2D
            | TextureType::Texture2DNoMipmap
            | TextureType::Texture2DArray
            | TextureType::TextureCubemap
            | TextureType::Texture3D
    ) || (target == TexTarget::ColorCube && tic.texture_type != TextureType::TextureCubemap)
        || (is_3d != (tic.texture_type == TextureType::Texture3D))
    {
        return Ok((false, None));
    }
    let stencil_sampling = tic_is_stencil_sampling(tic);
    // Bindless texture heap is float-only; stencil views sample as unsigned integer (`S8_UINT`).
    if speculative_heap && stencil_sampling {
        return Ok((false, None));
    }
    let Ok(vk_format) = map_tic_format_to_vk(tic.format, tic.component_types, tic.srgb) else {
        return Ok((false, None));
    };

    // Multi-mip 2D, non-zero single-mip 2D, 2DArray, or 6-face Cubemap BlockLinear view (e.g.
    // bloom/HZB downsample chains or IBL reflection cubemaps where each face/mip is rendered or
    // computed as a separate resident surface at its exact block-linear offset).
    let is_cube = target == TexTarget::ColorCube;
    let is_array_assemble = target == TexTarget::ColorArray2D
        && tic.texture_type == TextureType::Texture2DArray
        && expected_layers > 1
        && expected_layers <= 64
        && tic.header_version == TicHeaderVersion::BlockLinear;
    if is_cube || is_array_assemble || tic.res_min_mip_level != 0 || eff_max_mip != 0 {
        let fallback_to_single =
            is_array_assemble && tic.res_min_mip_level == 0 && eff_max_mip == 0;
        let assembled = (|| -> Result<bool, GpuExecError> {
            if tic.header_version != TicHeaderVersion::BlockLinear
                || (!is_cube
                    && !is_array_assemble
                    && (expected_layers != 1
                        || tic.depth != 1
                        || view_type != vk::ImageViewType::TYPE_2D))
                || (is_cube && expected_layers != 6)
                || tic.res_min_mip_level > eff_max_mip
                || eff_max_mip > tic.max_mip_level
                || eff_max_mip > 12
            {
                return Ok(false);
            }
            // Fast O(1) rejection before allocating `mip_layouts`: when mip 0 starts at `tic.address`,
            // a multi-mip, array, or cubemap resident assembly can only succeed if mip 0's first
            // physical address matches at least one live resident surface snapshot.
            if tic.res_min_mip_level == 0
                && (speculative_heap
                    || tic.res_min_mip_level != eff_max_mip
                    || is_cube
                    || is_array_assemble)
                && let Some(first_map) = ctx.snapshot_first_phys
                && let Ok(pr0) = ctx
                    .phys_range_cache
                    .resolve(tic.address, ByteLen::new(4096), bus)
                && let Some(&(first_phys, _)) = pr0.first()
                && !first_map.contains_key(&first_phys)
            {
                return Ok(false);
            }
            let Some(fmt_info) = tic_format_info(tic.format) else {
                return Ok(false);
            };
            if fmt_info.block_w != 1 || fmt_info.block_h != 1 {
                return Ok(false);
            }
            let total_mips = u32::from(tic.max_mip_level).saturating_add(1);
            let Ok((mip_layouts_arr, mip_count, layer_stride)) =
                compute_block_linear_mip_layout_stack(
                    tic.width,
                    tic.height,
                    1,
                    u32::from(fmt_info.block_w),
                    u32::from(fmt_info.block_h),
                    fmt_info.bytes_per_block,
                    tic.block_size_log2[1],
                    tic.block_size_log2[2],
                    tic.tile_width_in_gobs,
                    false,
                    false,
                    total_mips,
                )
            else {
                return Ok(false);
            };
            let mip_layouts = mip_layouts_arr.get(..mip_count).unwrap_or(&[]);
            let find_mip_snap = |base_va: GpuVAddr,
                                 mip: BlockLinearMipLayout,
                                 ctx: &mut ResidentTexLookupCtx<'_>,
                                 bus: &mut dyn GpuMemoryBus|
             -> Result<Option<ResidentMipSource>, GpuExecError> {
                let Some(mip_va_u64) = base_va.get().checked_add(mip.offset) else {
                    return Ok(None);
                };
                let mip_va = GpuVAddr::new(mip_va_u64);
                let phys_ranges =
                    ctx.phys_range_cache
                        .resolve(mip_va, ByteLen::new(mip.footprint), bus)?;
                let Some(&(first_phys, _)) = phys_ranges.first() else {
                    return Ok(None);
                };
                let cand_indices: Option<&[usize]> =
                    if let Some(first_map) = ctx.snapshot_first_phys {
                        let Some(indices) = first_map.get(&first_phys) else {
                            return Ok(None);
                        };
                        Some(indices.as_slice())
                    } else {
                        None
                    };
                for snap in candidate_snapshots(ctx.snapshots, cand_indices) {
                    if snap.key.is_3d || snap.key.array_layers != 1 || snap.key.height != mip.height
                    {
                        continue;
                    }
                    let phys_ok = snap.key.phys_ranges.as_ref() == phys_ranges.as_ref()
                        || (snap.key.phys_ranges.first().map(|&(s, _)| s)
                            == phys_ranges.first().map(|&(s, _)| s)
                            && crate::resident_surfaces::ranges_cover(
                                &snap.key.phys_ranges,
                                &phys_ranges,
                            ));
                    if !phys_ok {
                        continue;
                    }
                    let width_matches = if snap.key.width == mip.width {
                        true
                    } else if mip.width < snap.key.width
                        && matches!(snap.key.layout, ResidentSurfaceLayout::BlockLinear { .. })
                    {
                        let tic_row =
                            u64::from(mip.width).saturating_mul(u64::from(snap.key.bpp_bytes));
                        let snap_row =
                            u64::from(snap.key.width).saturating_mul(u64::from(snap.key.bpp_bytes));
                        tic_row.div_ceil(64) == snap_row.div_ceil(64)
                    } else {
                        false
                    };
                    if !width_matches {
                        continue;
                    }
                    let layout_matches = matches!(
                        snap.key.layout,
                        ResidentSurfaceLayout::BlockLinear {
                            block_height_log2,
                            block_depth_log2,
                        } if block_height_log2 == mip.height_log2
                            && block_depth_log2 == mip.depth_log2
                    );
                    if !layout_matches {
                        continue;
                    }
                    let r32_as_d32_alias = !snap.key.is_depth_stencil
                        && snap.base_format == vk::Format::R32_SFLOAT
                        && vk_format == vk::Format::D32_SFLOAT
                        && sampler.compare_op.is_none();
                    if snap.key.is_depth_stencil {
                        if stencil_sampling
                            && !matches!(
                                snap.base_format,
                                vk::Format::D24_UNORM_S8_UINT | vk::Format::D32_SFLOAT_S8_UINT
                            )
                        {
                            continue;
                        }
                        let depth_compatible = tic_format_aspect(tic.format)
                            == vk::ImageAspectFlags::DEPTH
                            || matches!(
                                vk_format,
                                vk::Format::D32_SFLOAT
                                    | vk::Format::D24_UNORM_S8_UINT
                                    | vk::Format::D32_SFLOAT_S8_UINT
                                    | vk::Format::R32_SFLOAT
                                    | vk::Format::R32_UINT
                                    | vk::Format::X8_D24_UNORM_PACK32
                            );
                        if !depth_compatible {
                            continue;
                        }
                    } else if !r32_as_d32_alias
                        && !vk_formats_alias_compatible(snap.base_format, vk_format)
                    {
                        continue;
                    }
                    if !snap.dirty_on_gpu {
                        let clean_valid = !snap.page_stamps.is_empty()
                            && ((snap.region_write_epoch.is_some()
                                && bus.region_write_epoch_for_gpu_range(
                                    mip_va,
                                    ByteLen::new(mip.footprint),
                                ) == snap.region_write_epoch)
                                || bus.validate_gpu_page_epochs_for_range(
                                    mip_va,
                                    ByteLen::new(mip.footprint),
                                    &snap.page_stamps,
                                ));
                        if !clean_valid {
                            ctx.skipped_stale_resident = true;
                            continue;
                        }
                    }
                    let aspect = if snap.key.is_depth_stencil {
                        if stencil_sampling {
                            vk::ImageAspectFlags::STENCIL
                        } else {
                            vk::ImageAspectFlags::DEPTH
                        }
                    } else if r32_as_d32_alias {
                        vk::ImageAspectFlags::COLOR
                    } else {
                        tic_format_aspect(tic.format)
                    };
                    let eff_vk_format = if snap.key.is_depth_stencil || r32_as_d32_alias {
                        snap.base_format
                    } else {
                        vk_format
                    };
                    return Ok(Some((
                        snap.clone(),
                        mip_va,
                        mip.footprint,
                        mip.width < snap.key.width,
                        aspect,
                        eff_vk_format,
                    )));
                }
                Ok(None)
            };

            if !is_cube && !is_array_assemble && tic.res_min_mip_level == eff_max_mip {
                let Some(&mip) = mip_layouts.get(usize::from(tic.res_min_mip_level)) else {
                    return Ok(false);
                };
                let Some((snap, mip_va, mip_footprint, needs_crop_copy, aspect, eff_vk_format)) =
                    find_mip_snap(tic.address, mip, ctx, bus)?
                else {
                    return Ok(false);
                };
                if let Ok(r) =
                    viberden_gpu_core::GpuVAddrRange::new(mip_va, ByteLen::new(mip_footprint))
                {
                    ctx.out_guest_ranges.push(r);
                }
                let swizzle = tic_host_swizzle(tic);
                let is_feedback = ranges_overlap(&snap.key.phys_ranges, ctx.active_write_ranges);
                let source = if is_feedback || needs_crop_copy {
                    ctx.feedback_copies.fetch_add(1, Ordering::Relaxed);
                    ResidentTexSource::FeedbackCopy {
                        handle: snap.handle,
                        surface_key: snap.key.clone(),
                        vk_format: eff_vk_format,
                        aspect,
                        swizzle,
                        copy_extent: needs_crop_copy.then_some((mip.width, mip.height)),
                    }
                } else {
                    ctx.as_tex_hits.fetch_add(1, Ordering::Relaxed);
                    ResidentTexSource::Direct {
                        handle: snap.handle,
                        surface_key: snap.key.clone(),
                        vk_format: eff_vk_format,
                        aspect,
                        swizzle,
                    }
                };
                ctx.out_bindings.push((
                    ResidentTexBinding {
                        stage,
                        slot,
                        sampler,
                        source,
                        view_type,
                        sample_grid,
                    },
                    tic.normalized_coords,
                ));
                return Ok(true);
            }

            // Multi-mip 2D, 2DArray, or 6-face Cubemap view (any `res_min_mip_level..=eff_max_mip`):
            // assemble GPU-to-GPU when every face/mip slice is backed by a compatible resident surface.
            let mip_count_u32 =
                u32::from(eff_max_mip.saturating_sub(tic.res_min_mip_level)).saturating_add(1);
            let total_slices = usize::try_from(expected_layers)
                .unwrap_or(1)
                .saturating_mul(usize::try_from(mip_count_u32).unwrap_or(1));
            let mut assembled_slices: Vec<MipChainSlice> = Vec::new();
            let mut guest_ranges: Vec<viberden_gpu_core::GpuVAddrRange> = Vec::new();
            let mut common_base_fmt: Option<vk::Format> = None;
            let mut common_aspect = vk::ImageAspectFlags::COLOR;
            let mut common_eff_fmt = vk_format;
            for layer in 0..expected_layers {
                let Some(layer_va_u64) = tic
                    .address
                    .get()
                    .checked_add(u64::from(layer).saturating_mul(layer_stride))
                else {
                    return Ok(false);
                };
                let layer_va = GpuVAddr::new(layer_va_u64);
                for m in tic.res_min_mip_level..=eff_max_mip {
                    let Some(&mip) = mip_layouts.get(usize::from(m)) else {
                        return Ok(false);
                    };
                    let Some((snap, mip_va, mip_footprint, _, aspect, eff_vk_format)) =
                        find_mip_snap(layer_va, mip, ctx, bus)?
                    else {
                        return Ok(false);
                    };
                    if snap.key.is_depth_stencil {
                        return Ok(false);
                    }
                    if !snap.dirty_on_gpu {
                        ctx.any_clean_resident_hit = true;
                    }
                    if assembled_slices.is_empty() {
                        assembled_slices.reserve(total_slices);
                        guest_ranges.reserve(total_slices);
                    }
                    if let Some(prev_base) = common_base_fmt {
                        if prev_base != snap.base_format {
                            return Ok(false);
                        }
                    } else {
                        common_base_fmt = Some(snap.base_format);
                        common_aspect = aspect;
                        common_eff_fmt = eff_vk_format;
                    }
                    if let Ok(r) =
                        viberden_gpu_core::GpuVAddrRange::new(mip_va, ByteLen::new(mip_footprint))
                    {
                        guest_ranges.push(r);
                    }
                    let dst_mip = u32::from(m.saturating_sub(tic.res_min_mip_level));
                    assembled_slices.push((snap.key, layer, dst_mip, mip.width, mip.height));
                }
            }
            let swizzle = tic_host_swizzle(tic);
            ctx.out_guest_ranges.extend(guest_ranges);
            ctx.as_tex_hits.fetch_add(1, Ordering::Relaxed);
            ctx.out_bindings.push((
                ResidentTexBinding {
                    stage,
                    slot,
                    sampler,
                    source: ResidentTexSource::MipChainAssemble {
                        mips: Arc::from(assembled_slices),
                        mip_levels: mip_count_u32,
                        array_layers: expected_layers,
                        cube_compatible: is_cube,
                        vk_format: common_eff_fmt,
                        aspect: common_aspect,
                        swizzle,
                    },
                    view_type,
                    sample_grid,
                },
                tic.normalized_coords,
            ));
            Ok(true)
        })()?;
        if assembled {
            return Ok((true, None));
        }
        if !fallback_to_single {
            return Ok((false, None));
        }
    }

    let mut mip0_tic = *tic;
    let exact_full_footprint =
        expected_layers > 1 || (tic.max_mip_level == 0 && tic.res_max_mip_level == 0);
    if expected_layers == 1 {
        mip0_tic.max_mip_level = 0;
        mip0_tic.res_max_mip_level = 0;
    }
    let Some(footprint) = compute_tic_cache_footprint(&mip0_tic) else {
        return Ok((false, None));
    };
    let phys_ranges = ctx
        .phys_range_cache
        .resolve(tic.address, ByteLen::new(footprint), bus)?;
    let Some(&(first_phys, _)) = phys_ranges.first() else {
        return Ok((false, None));
    };
    let cand_indices: Option<&[usize]> = if let Some(first_map) = ctx.snapshot_first_phys {
        let Some(indices) = first_map.get(&first_phys) else {
            return Ok((false, exact_full_footprint.then_some(phys_ranges)));
        };
        Some(indices.as_slice())
    } else {
        None
    };
    let expected_depth = if is_3d { tic.depth.max(1) } else { 1 };
    for snap in candidate_snapshots(ctx.snapshots, cand_indices) {
        if snap.key.is_3d != is_3d
            || snap.key.depth != expected_depth
            || snap.key.array_layers != expected_layers
        {
            continue;
        }
        let phys_ok = snap.key.phys_ranges.as_ref() == phys_ranges.as_ref()
            || (snap.key.phys_ranges.first().map(|&(s, _)| s)
                == phys_ranges.first().map(|&(s, _)| s)
                && crate::resident_surfaces::ranges_cover(&snap.key.phys_ranges, &phys_ranges));
        if !phys_ok {
            continue;
        }
        if snap.key.height != tic.height {
            continue;
        }
        let width_matches = if snap.key.width == tic.width {
            true
        } else if tic.width < snap.key.width
            && tic.header_version == TicHeaderVersion::BlockLinear
            && matches!(snap.key.layout, ResidentSurfaceLayout::BlockLinear { .. })
        {
            // Block-linear render targets on Tegra pad their width to a 64-byte GOB multiple
            // while TIC descriptors carry the logical unpadded width (`tic.width < snap.key.width`).
            let tic_row = u64::from(tic.width).saturating_mul(u64::from(snap.key.bpp_bytes));
            let snap_row = u64::from(snap.key.width).saturating_mul(u64::from(snap.key.bpp_bytes));
            tic_row.div_ceil(64) == snap_row.div_ceil(64)
        } else {
            false
        };
        if !width_matches {
            continue;
        }
        let layout_matches = match (tic.header_version, snap.key.layout) {
            (TicHeaderVersion::Pitch, ResidentSurfaceLayout::Linear { pitch_bytes }) => {
                tic.pitch_bytes == pitch_bytes
            }
            (
                TicHeaderVersion::BlockLinear,
                ResidentSurfaceLayout::BlockLinear {
                    block_height_log2,
                    block_depth_log2,
                },
            ) => {
                tic.block_size_log2[1] == block_height_log2
                    && tic.block_size_log2[2] == block_depth_log2
            }
            _ => false,
        };
        if !layout_matches {
            continue;
        }
        let r32_as_d32_alias = !snap.key.is_depth_stencil
            && snap.base_format == vk::Format::R32_SFLOAT
            && vk_format == vk::Format::D32_SFLOAT
            && sampler.compare_op.is_none();
        if snap.key.is_depth_stencil {
            if stencil_sampling
                && !matches!(
                    snap.base_format,
                    vk::Format::D24_UNORM_S8_UINT | vk::Format::D32_SFLOAT_S8_UINT
                )
            {
                continue;
            }
            let depth_compatible = tic_format_aspect(tic.format) == vk::ImageAspectFlags::DEPTH
                || matches!(
                    vk_format,
                    vk::Format::D32_SFLOAT
                        | vk::Format::D24_UNORM_S8_UINT
                        | vk::Format::D32_SFLOAT_S8_UINT
                        | vk::Format::R32_SFLOAT
                        | vk::Format::R32_UINT
                        | vk::Format::X8_D24_UNORM_PACK32
                );
            if !depth_compatible {
                continue;
            }
        } else if !r32_as_d32_alias && !vk_formats_alias_compatible(snap.base_format, vk_format) {
            continue;
        }
        if !snap.dirty_on_gpu {
            let clean_valid = !snap.page_stamps.is_empty()
                && ((snap.region_write_epoch.is_some()
                    && bus.region_write_epoch_for_gpu_range(tic.address, ByteLen::new(footprint))
                        == snap.region_write_epoch)
                    || bus.validate_gpu_page_epochs_for_range(
                        tic.address,
                        ByteLen::new(footprint),
                        &snap.page_stamps,
                    ));
            if !clean_valid {
                ctx.skipped_stale_resident = true;
                continue;
            }
        }
        if let Ok(r) = viberden_gpu_core::GpuVAddrRange::new(tic.address, ByteLen::new(footprint)) {
            ctx.out_guest_ranges.push(r);
        }
        let aspect = if snap.key.is_depth_stencil {
            if stencil_sampling {
                vk::ImageAspectFlags::STENCIL
            } else {
                vk::ImageAspectFlags::DEPTH
            }
        } else if r32_as_d32_alias {
            vk::ImageAspectFlags::COLOR
        } else {
            tic_format_aspect(tic.format)
        };
        let eff_vk_format = if snap.key.is_depth_stencil || r32_as_d32_alias {
            snap.base_format
        } else {
            vk_format
        };
        let swizzle = tic_host_swizzle(tic);
        let needs_crop_copy = tic.width < snap.key.width;
        let is_feedback = ranges_overlap(&snap.key.phys_ranges, ctx.active_write_ranges);
        let source = if is_feedback || needs_crop_copy {
            ctx.feedback_copies.fetch_add(1, Ordering::Relaxed);
            ResidentTexSource::FeedbackCopy {
                handle: snap.handle,
                surface_key: snap.key.clone(),
                vk_format: eff_vk_format,
                aspect,
                swizzle,
                copy_extent: needs_crop_copy.then_some((tic.width, tic.height)),
            }
        } else {
            ctx.as_tex_hits.fetch_add(1, Ordering::Relaxed);
            ResidentTexSource::Direct {
                handle: snap.handle,
                surface_key: snap.key.clone(),
                vk_format: eff_vk_format,
                aspect,
                swizzle,
            }
        };
        if !snap.dirty_on_gpu {
            ctx.any_clean_resident_hit = true;
        }
        ctx.out_bindings.push((
            ResidentTexBinding {
                stage,
                slot,
                sampler,
                source,
                view_type,
                sample_grid,
            },
            tic.normalized_coords,
        ));
        return Ok((true, None));
    }
    Ok((false, exact_full_footprint.then_some(phys_ranges)))
}

#[expect(
    clippy::too_many_arguments,
    reason = "resolves guest bindless TIC/TSC descriptors with optional content-validated LRU cache"
)]
pub(super) fn fetch_maxwell_textures_2d_with_cache(
    stage: ShaderStage,
    bindings: &[Texture2dBinding],
    stage_cbufs: &[Option<Maxwell3dConstBufferBinding>],
    tex_cb_index: u32,
    via_header_index: bool,
    header_pool: Maxwell3dDescriptorPool,
    sampler_pool: Maxwell3dDescriptorPool,
    bus: &mut dyn GpuMemoryBus,
    cache: Option<&mut TextureDecodeCache>,
    null_tex_counter: Option<&AtomicU64>,
    scratch: Option<&mut DrawScratchBuffers>,
) -> Result<Vec<DecodedTexture2d>, GpuExecError> {
    fetch_maxwell_textures_2d_inner(
        stage,
        bindings,
        stage_cbufs,
        None,
        tex_cb_index,
        via_header_index,
        header_pool,
        sampler_pool,
        false,
        bus,
        cache,
        null_tex_counter,
        scratch,
        None,
    )
}

/// Returns `Some(tic_phys_ranges)` if `tic`'s guest physical footprint overlaps any
/// `dirty_on_gpu` resident surface (`[B1]`), so fallback decode lands dirty surfaces and bypasses
/// `TextureDecodeCache`'s epoch fast-path.
pub(super) fn tic_dirty_overlap_phys_ranges(
    tic: &TicDescriptor,
    pre_resolved_phys: Option<&[(u64, u64)]>,
    resident_ctx: Option<&mut ResidentTexLookupCtx<'_>>,
    bus: &dyn GpuMemoryBus,
) -> Option<Vec<(u64, u64)>> {
    let res_ctx = resident_ctx?;
    if res_ctx.land_handle.dirty_surface_count() == 0 {
        return None;
    }
    if let Some(tic_phys) = pre_resolved_phys {
        return res_ctx
            .land_handle
            .overlaps_dirty_phys_ranges(tic_phys)
            .then(|| tic_phys.to_vec());
    }
    let footprint = compute_tic_cache_footprint(tic)?;
    let Ok(tic_phys) = res_ctx
        .phys_range_cache
        .resolve(tic.address, ByteLen::new(footprint), bus)
    else {
        return Some(Vec::new());
    };
    res_ctx
        .land_handle
        .overlaps_dirty_phys_ranges(&tic_phys)
        .then(|| tic_phys.to_vec())
}

#[expect(
    clippy::too_many_arguments,
    reason = "reads stage texture handles from NativeRootTables or already-fetched cbuf slices"
)]
#[expect(
    clippy::too_many_lines,
    reason = "one arm per way a texture handle can reach the shader"
)]
pub(super) fn read_stage_tex_handles(
    stage: ShaderStage,
    bindings: &[Texture2dBinding],
    stage_cbufs: &[Option<Maxwell3dConstBufferBinding>],
    already_fetched_cbufs: &[(ShaderStage, u32, CbufData)],
    native_root_tables: Option<&NativeRootTables>,
    tex_cb_index: u32,
    via_header_index: bool,
    bus: &mut dyn GpuMemoryBus,
    out_handles: &mut Vec<(u32, u32)>,
) -> Result<(), GpuExecError> {
    const STACK_BATCH_CAP: usize = 256;
    #[expect(
        clippy::large_enum_variant,
        reason = "the stack buffer avoids an allocation per draw"
    )]
    enum CachedTexCbSlice<'a> {
        Borrowed(&'a [u8]),
        Stack {
            base_off: u32,
            len: u16,
            buf: [u8; STACK_BATCH_CAP],
        },
        None,
    }
    out_handles.clear();
    out_handles.reserve(bindings.len());
    let mut cached_slot: Option<(u32, Maxwell3dConstBufferBinding, CachedTexCbSlice<'_>)> = None;
    for tex in bindings {
        let cb_slot = tex.cbuf_binding.unwrap_or(tex_cb_index);
        let handle = if NativeRootTables::is_bank(cb_slot) {
            viberden_shader::ir::read_handle(tex.cbuf_byte_offset, |offset| {
                read_native_root_table_word(
                    native_root_tables,
                    cb_slot,
                    offset,
                    "maxwell3d_tex_handle_oob",
                )
            })?
        } else {
            let need_refresh = !matches!(cached_slot, Some((s, _, _)) if s == cb_slot);
            if need_refresh {
                let cb_idx = usize::try_from(cb_slot)
                    .ok()
                    .filter(|&i| i < stage_cbufs.len())
                    .ok_or(GpuExecError::InvalidSurface(
                        "maxwell3d_tex_cb_out_of_range",
                    ))?;
                let tex_cb = stage_cbufs
                    .get(cb_idx)
                    .and_then(|c| *c)
                    .ok_or(GpuExecError::InvalidSurface("maxwell3d_missing_tex_cbuf"))?;
                let borrowed = already_fetched_cbufs
                    .iter()
                    .find(|(st, s, _)| *st == stage && *s == cb_slot)
                    .map(|(_, _, data)| data.as_ref());
                let mut min_off = u32::MAX;
                let mut max_end = 0u32;
                let mut word_reads = 0usize;
                if bindings.len() == 1 {
                    let (w0, w1_opt) =
                        viberden_shader::ir::handle_word_offsets(tex.cbuf_byte_offset);
                    min_off = w0;
                    max_end = w0.saturating_add(4);
                    word_reads = 1;
                    if let Some(w1) = w1_opt {
                        min_off = min_off.min(w1);
                        max_end = max_end.max(w1.saturating_add(4));
                        word_reads = 2;
                    }
                } else {
                    for b in bindings {
                        if b.cbuf_binding.unwrap_or(tex_cb_index) == cb_slot {
                            let (w0, w1_opt) =
                                viberden_shader::ir::handle_word_offsets(b.cbuf_byte_offset);
                            min_off = min_off.min(w0);
                            max_end = max_end.max(w0.saturating_add(4));
                            word_reads = word_reads.saturating_add(1);
                            if let Some(w1) = w1_opt {
                                min_off = min_off.min(w1);
                                max_end = max_end.max(w1.saturating_add(4));
                                word_reads = word_reads.saturating_add(1);
                            }
                        }
                    }
                }
                let slice_kind = if let Some(sl) = borrowed
                    && max_end <= tex_cb.size
                    && usize::try_from(max_end).is_ok_and(|end| end <= sl.len())
                {
                    CachedTexCbSlice::Borrowed(sl)
                } else if word_reads >= 2
                    && min_off < max_end
                    && max_end <= tex_cb.size
                    && tex_cb.address.get() != 0
                {
                    let span = max_end.saturating_sub(min_off);
                    if let Ok(span_usize) = usize::try_from(span)
                        && span_usize <= STACK_BATCH_CAP
                        && let Ok(len_u16) = u16::try_from(span_usize)
                        && let Some(addr) =
                            tex_cb.address.checked_add(ByteLen::new(u64::from(min_off)))
                    {
                        let mut buf = [0u8; STACK_BATCH_CAP];
                        if let Some(dst) = buf.get_mut(..span_usize)
                            && bus.read_gpu(addr, dst).is_ok()
                        {
                            CachedTexCbSlice::Stack {
                                base_off: min_off,
                                len: len_u16,
                                buf,
                            }
                        } else if let Some(sl) = borrowed {
                            CachedTexCbSlice::Borrowed(sl)
                        } else {
                            CachedTexCbSlice::None
                        }
                    } else if let Some(sl) = borrowed {
                        CachedTexCbSlice::Borrowed(sl)
                    } else {
                        CachedTexCbSlice::None
                    }
                } else if let Some(sl) = borrowed {
                    CachedTexCbSlice::Borrowed(sl)
                } else {
                    CachedTexCbSlice::None
                };
                cached_slot = Some((cb_slot, tex_cb, slice_kind));
            }
            let Some((_, tex_cb, ref slice_kind)) = cached_slot else {
                return Err(GpuExecError::InvalidSurface("maxwell3d_missing_tex_cbuf"));
            };
            viberden_shader::ir::read_handle(tex.cbuf_byte_offset, |offset| {
                let end_u64 = u64::from(offset)
                    .checked_add(4)
                    .ok_or(GpuExecError::InvalidSurface("maxwell3d_tex_handle_oob"))?;
                if end_u64 <= u64::from(tex_cb.size) {
                    match slice_kind {
                        CachedTexCbSlice::Borrowed(data) => {
                            if let (Ok(start), Ok(end)) =
                                (usize::try_from(offset), usize::try_from(end_u64))
                                && let Some(chunk) = data.get(start..end)
                            {
                                let mut raw = [0u8; 4];
                                raw.copy_from_slice(chunk);
                                return Ok(u32::from_le_bytes(raw));
                            }
                        }
                        CachedTexCbSlice::Stack { base_off, len, buf } => {
                            if offset >= *base_off
                                && let (Ok(start), Ok(end)) = (
                                    usize::try_from(offset.saturating_sub(*base_off)),
                                    usize::try_from(
                                        offset.saturating_sub(*base_off).saturating_add(4),
                                    ),
                                )
                                && end <= usize::from(*len)
                                && let Some(chunk) = buf.get(start..end)
                            {
                                let mut raw = [0u8; 4];
                                raw.copy_from_slice(chunk);
                                return Ok(u32::from_le_bytes(raw));
                            }
                        }
                        CachedTexCbSlice::None => {}
                    }
                }
                read_cbuf_word(&tex_cb, offset, "maxwell3d_tex_handle_oob", bus)
            })?
        };
        out_handles.push(TextureHandle::decode_pair(handle, via_header_index));
    }
    Ok(())
}

#[expect(
    clippy::too_many_arguments,
    reason = "shared TIC/TSC descriptor resolver supporting both Exact and Resident RT-as-texture paths"
)]
pub(super) fn fetch_maxwell_textures_2d_inner(
    stage: ShaderStage,
    bindings: &[Texture2dBinding],
    stage_cbufs: &[Option<Maxwell3dConstBufferBinding>],
    native_root_tables: Option<&NativeRootTables>,
    tex_cb_index: u32,
    via_header_index: bool,
    header_pool: Maxwell3dDescriptorPool,
    sampler_pool: Maxwell3dDescriptorPool,
    turing_gob_swap: bool,
    bus: &mut dyn GpuMemoryBus,
    cache: Option<&mut TextureDecodeCache>,
    null_tex_counter: Option<&AtomicU64>,
    scratch: Option<&mut DrawScratchBuffers>,
    resident_ctx: Option<&mut ResidentTexLookupCtx<'_>>,
) -> Result<Vec<DecodedTexture2d>, GpuExecError> {
    fetch_maxwell_textures_2d_inner_diag(
        stage,
        bindings,
        stage_cbufs,
        native_root_tables,
        tex_cb_index,
        via_header_index,
        header_pool,
        sampler_pool,
        turing_gob_swap,
        bus,
        cache,
        null_tex_counter,
        scratch,
        resident_ctx,
        None,
        None,
        None,
        None,
        None,
        true,
    )
}

const MAX_MEMO_WATCHED_PAGES: usize = 64;
const MAX_MEMO_DESC_WORDS: usize = 32;

#[expect(
    clippy::struct_excessive_bools,
    reason = "each flag says whether one kind of dependency is complete"
)]
pub(super) struct StageWatchedEpochs<'a> {
    pub(super) regions: &'a mut Vec<(usize, u64)>,
    pub(super) all_regions_ok: bool,
    pub(super) pages: &'a mut Vec<(PageIndex, ContentEpoch)>,
    pub(super) pages_bloom: [u64; 4],
    pub(super) all_pages_ok: bool,
    pub(super) tex_pages: &'a mut Vec<(PageIndex, ContentEpoch)>,
    pub(super) tex_pages_bloom: [u64; 4],
    pub(super) all_tex_pages_ok: bool,
    /// Remains `true` as long as every watched TIC/TSC descriptor page and every static texture
    /// pixel range is strictly RO-`Armed` (independent of the 64-page memo cap), allowing lock-free
    /// `armed_invalidation_epoch` validation even for large 2K/4K textures.
    pub(super) all_pages_armed: bool,
    pub(super) desc_words: &'a mut Vec<(GpuVAddr, [u32; 8])>,
    pub(super) all_desc_words_ok: bool,
}

impl StageWatchedEpochs<'_> {
    #[inline]
    fn bloom_slot(page: PageIndex) -> (usize, u64) {
        let h = page.get().wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 56;
        let word = ((h >> 6) & 3) as usize;
        let bit = 1_u64.wrapping_shl((h & 63) as u32);
        (word, bit)
    }

    fn bloom_contains(bloom: &[u64; 4], page: PageIndex) -> bool {
        let (word, bit) = Self::bloom_slot(page);
        bloom.get(word).is_some_and(|w| w & bit != 0)
    }

    fn bloom_insert(bloom: &mut [u64; 4], page: PageIndex) {
        let (word, bit) = Self::bloom_slot(page);
        if let Some(w) = bloom.get_mut(word) {
            *w |= bit;
        }
    }

    fn push_region(&mut self, pair: (usize, u64)) {
        if self.all_regions_ok && !self.regions.iter().any(|&(r, _)| r == pair.0) {
            if self.regions.len() >= RegionEpochs::MAX_TRACKED_REGIONS {
                self.all_regions_ok = false;
            } else {
                self.regions.push(pair);
            }
        }
    }

    #[inline]
    fn push_page(&mut self, stamp: (PageIndex, ContentEpoch)) {
        if !self.all_pages_ok {
            return;
        }
        if Self::bloom_contains(&self.pages_bloom, stamp.0)
            && self.pages.iter().any(|&(p, _)| p == stamp.0)
        {
            return;
        }
        if self.pages.len() >= MAX_MEMO_WATCHED_PAGES {
            self.all_pages_ok = false;
        } else {
            Self::bloom_insert(&mut self.pages_bloom, stamp.0);
            self.pages.push(stamp);
        }
    }

    pub(super) fn push_tex_pages(&mut self, stamps: &[(PageIndex, ContentEpoch)]) {
        if stamps.is_empty() {
            self.all_pages_ok = false;
            self.all_tex_pages_ok = false;
            self.all_pages_armed = false;
            return;
        }
        if !self.all_pages_ok && !self.all_tex_pages_ok {
            return;
        }
        if stamps.len() > MAX_MEMO_WATCHED_PAGES {
            self.all_pages_ok = false;
            self.all_tex_pages_ok = false;
            return;
        }
        if self.all_tex_pages_ok && self.tex_pages.is_empty() {
            self.tex_pages.extend_from_slice(stamps);
            for &(p, _) in stamps {
                Self::bloom_insert(&mut self.tex_pages_bloom, p);
            }
            if self.all_pages_ok {
                if self.pages.is_empty() {
                    self.pages.extend_from_slice(stamps);
                    self.pages_bloom = self.tex_pages_bloom;
                } else {
                    for &stamp in stamps {
                        if !self.all_pages_ok {
                            break;
                        }
                        self.push_page(stamp);
                    }
                }
            }
            return;
        }
        for &stamp in stamps {
            if !self.all_pages_ok && !self.all_tex_pages_ok {
                break;
            }
            self.push_page(stamp);
            if self.all_tex_pages_ok
                && (!Self::bloom_contains(&self.tex_pages_bloom, stamp.0)
                    || !self.tex_pages.iter().any(|&(p, _)| p == stamp.0))
            {
                if self.tex_pages.len() >= MAX_MEMO_WATCHED_PAGES {
                    self.all_tex_pages_ok = false;
                } else {
                    Self::bloom_insert(&mut self.tex_pages_bloom, stamp.0);
                    self.tex_pages.push(stamp);
                }
            }
        }
    }

    fn push_desc_words(&mut self, entry: (GpuVAddr, [u32; 8])) {
        if self.all_desc_words_ok && !self.desc_words.iter().any(|&(va, _)| va == entry.0) {
            if self.desc_words.len() >= MAX_MEMO_DESC_WORDS {
                self.all_desc_words_ok = false;
            } else {
                self.desc_words.push(entry);
            }
        }
    }

    fn mark_uncovered(&mut self) {
        self.all_regions_ok = false;
        self.all_pages_ok = false;
        self.all_tex_pages_ok = false;
        self.all_pages_armed = false;
        self.all_desc_words_ok = false;
    }
}

/// Watched 32-byte TIC/TSC descriptor word with optional pre-resolved physical address.
pub(super) type WatchedDescWord = (GpuVAddr, Option<u64>, [u8; 32]);

pub(super) fn validate_desc_words(
    desc_words: &[WatchedDescWord],
    bus: &mut dyn GpuMemoryBus,
) -> bool {
    let mut raw = [0u8; 32];
    for &(va, phys_opt, expected_bytes) in desc_words {
        if let Some(pa) = phys_opt
            && let Some(eq) = bus.bytes_equal_physical(pa, &expected_bytes)
        {
            if !eq {
                return false;
            }
            continue;
        }
        if bus.read_gpu(va, &mut raw).is_err() {
            return false;
        }
        if raw != expected_bytes {
            return false;
        }
    }
    true
}

#[expect(
    clippy::too_many_arguments,
    reason = "shared TIC/TSC descriptor resolver supporting Exact, Resident RT-as-texture, DescriptorPoolCache, and StageTexBankMemo"
)]
#[expect(
    clippy::too_many_lines,
    reason = "decodes, validates and fetches the textures of a stage in order"
)]
pub(super) fn fetch_maxwell_textures_2d_inner_diag(
    stage: ShaderStage,
    bindings: &[Texture2dBinding],
    stage_cbufs: &[Option<Maxwell3dConstBufferBinding>],
    native_root_tables: Option<&NativeRootTables>,
    tex_cb_index: u32,
    via_header_index: bool,
    header_pool: Maxwell3dDescriptorPool,
    sampler_pool: Maxwell3dDescriptorPool,
    turing_gob_swap: bool,
    bus: &mut dyn GpuMemoryBus,
    mut cache: Option<&mut TextureDecodeCache>,
    null_tex_counter: Option<&AtomicU64>,
    mut scratch: Option<&mut DrawScratchBuffers>,
    mut resident_ctx: Option<&mut ResidentTexLookupCtx<'_>>,
    mut last_vk_error: Option<&mut Option<String>>,
    mut out_watched_ranges: Option<&mut Vec<(GpuVAddr, ByteLen)>>,
    mut out_watched_epochs: Option<&mut StageWatchedEpochs<'_>>,
    pre_read_handles: Option<&[(u32, u32)]>,
    mut desc_pool_cache: Option<&mut DescriptorPoolCache>,
    is_verify_mode: bool,
) -> Result<Vec<DecodedTexture2d>, GpuExecError> {
    if bindings.is_empty() {
        return Ok(Vec::new());
    }
    let base_binding = texture_2d_descriptor_binding(stage, 0);
    let mut out = Vec::with_capacity(bindings.len());
    let pool_cache_global = desc_pool_cache
        .as_deref_mut()
        .and_then(|pc| pc.sync_mapping(bus));
    let dirty_ssbos_arc = cache.as_deref().map(|c| Arc::clone(&c.dirty_ssbos));

    for (bind_idx, tex) in bindings.iter().enumerate() {
        let cb_slot = tex.cbuf_binding.unwrap_or(tex_cb_index);
        let slot = tex
            .binding
            .checked_sub(base_binding)
            .ok_or(GpuExecError::InvalidSurface("maxwell3d_tex_slot_invalid"))?;
        if slot >= MAX_TEXTURE_2D_SLOTS {
            return Err(GpuExecError::InvalidSurface("maxwell3d_tex_slot_invalid"));
        }
        let (header_id, sampler_id) = if let Some(handles) = pre_read_handles
            && let Some(&pair) = handles.get(bind_idx)
        {
            pair
        } else {
            let handle = if NativeRootTables::is_bank(cb_slot) {
                viberden_shader::ir::read_handle(tex.cbuf_byte_offset, |offset| {
                    read_native_root_table_word(
                        native_root_tables,
                        cb_slot,
                        offset,
                        "maxwell3d_tex_handle_oob",
                    )
                })?
            } else {
                let cb_idx = usize::try_from(cb_slot)
                    .ok()
                    .filter(|&i| i < stage_cbufs.len())
                    .ok_or(GpuExecError::InvalidSurface(
                        "maxwell3d_tex_cb_out_of_range",
                    ))?;
                let tex_cb = stage_cbufs
                    .get(cb_idx)
                    .and_then(|c| *c)
                    .ok_or(GpuExecError::InvalidSurface("maxwell3d_missing_tex_cbuf"))?;
                if let Some(wr) = out_watched_ranges.as_deref_mut()
                    && let Some(va) = tex_cb
                        .address
                        .checked_add(ByteLen::new(u64::from(tex.cbuf_byte_offset)))
                {
                    wr.push((va, ByteLen::new(8)));
                }
                viberden_shader::ir::read_handle(tex.cbuf_byte_offset, |offset| {
                    read_cbuf_word(&tex_cb, offset, "maxwell3d_tex_handle_oob", bus)
                })?
            };
            TextureHandle::decode_pair(handle, via_header_index)
        };

        let effective_sampler_limit = if via_header_index {
            header_pool.limit
        } else {
            sampler_pool.limit
        };
        let sampler = if sampler_pool.address.get() == 0 || sampler_id > effective_sampler_limit {
            if let Some(c) = null_tex_counter {
                c.fetch_add(1, Ordering::Relaxed);
            }
            Maxwell3dSamplerConfig::default()
        } else {
            if let Some(wr) = out_watched_ranges.as_deref_mut()
                && let Some(va) = sampler_pool
                    .address
                    .checked_add(ByteLen::new(u64::from(sampler_id).saturating_mul(32)))
            {
                wr.push((va, ByteLen::new(32)));
            }
            let mut effective_sampler_pool = sampler_pool;
            effective_sampler_pool.limit = effective_sampler_limit;
            let cached_sampler = if let (Some(pc), Some(cur_g), Some(c)) = (
                desc_pool_cache.as_deref_mut(),
                pool_cache_global,
                cache.as_deref(),
            ) {
                pc.get_sampler(
                    effective_sampler_pool,
                    sampler_id,
                    cur_g,
                    &c.dirty_ssbos,
                    bus,
                )?
            } else {
                None
            };
            if let Some((cfg, reg_info, page_stamp, desc_entry)) = cached_sampler {
                if let Some(we) = out_watched_epochs.as_deref_mut() {
                    we.push_region(reg_info);
                    we.push_page(page_stamp);
                    we.push_desc_words(desc_entry);
                }
                cfg
            } else {
                if let Some(we) = out_watched_epochs.as_deref_mut() {
                    we.mark_uncovered();
                }
                let sampler_words = read_descriptor_words(effective_sampler_pool, sampler_id, bus)?;
                if sampler_words == [0u32; 8] {
                    Maxwell3dSamplerConfig::default()
                } else {
                    let tsc = TscDescriptor::decode(sampler_words)
                        .map_err(|_| GpuExecError::InvalidSurface("maxwell3d_invalid_tsc"))?;
                    build_sampler_from_tsc(&tsc)?
                }
            }
        };
        if header_pool.address.get() != 0
            && header_id <= header_pool.limit
            && let Some(wr) = out_watched_ranges.as_deref_mut()
            && let Some(va) = header_pool
                .address
                .checked_add(ByteLen::new(u64::from(header_id).saturating_mul(32)))
        {
            wr.push((va, ByteLen::new(32)));
        }

        if header_pool.address.get() != 0
            && header_id <= header_pool.limit
            && let (Some(pc), Some(cur_g), Some(dirty_ssbos_ref)) = (
                desc_pool_cache.as_deref_mut(),
                pool_cache_global,
                dirty_ssbos_arc.as_deref(),
            )
            && let Some((tic_slot, tic_reg_info, tic_page_stamp, tic_desc_entry)) = pc
                .get_tic_slot_mut(
                    header_pool,
                    header_id,
                    cur_g,
                    dirty_ssbos_ref,
                    bus,
                    last_vk_error.as_deref_mut(),
                )?
        {
            if let Some(we) = out_watched_epochs.as_deref_mut() {
                we.push_region(tic_reg_info);
                we.push_page(tic_page_stamp);
                we.push_desc_words(tic_desc_entry);
            }
            match tic_slot {
                CachedTicSlot::Null => {
                    if let Some(c) = null_tex_counter {
                        c.fetch_add(1, Ordering::Relaxed);
                    }
                    out.push(make_null_decoded_texture_2d(
                        stage, slot, tex.target, sampler,
                    ));
                    continue;
                }
                CachedTicSlot::Decoded {
                    header_words,
                    tic,
                    footprint,
                    phys_ranges,
                    first_phys,
                    fast_static,
                    fast_resident,
                } => {
                    if !tex.query_only && tic.address.get() == 0 {
                        if let Some(c) = null_tex_counter {
                            c.fetch_add(1, Ordering::Relaxed);
                        }
                        out.push(make_null_decoded_texture_2d(
                            stage, slot, tex.target, sampler,
                        ));
                        continue;
                    }
                    if !is_verify_mode
                        && !tex.query_only
                        && let Some(rctx) = resident_ctx.as_deref_mut()
                        && rctx.topology_epoch != 0
                        && let Some(fr) = fast_resident.as_ref()
                    {
                        let epochs_valid = fr.topology_epoch == rctx.topology_epoch
                            && if fr.dirty_on_gpu {
                                fr.land_epoch == rctx.land_epoch
                            } else {
                                fr.region_epochs.is_valid(bus)
                            };
                        if epochs_valid && fr.target == tex.target {
                            if !fr.dirty_on_gpu {
                                rctx.any_clean_resident_hit = true;
                            }
                            let source = match &fr.source {
                                CachedResidentTexFastSource::Single {
                                    handle,
                                    surface_key,
                                    copy_extent,
                                } => {
                                    let is_feedback = ranges_overlap(
                                        &surface_key.phys_ranges,
                                        rctx.active_write_ranges,
                                    );
                                    if is_feedback || copy_extent.is_some() {
                                        rctx.feedback_copies.fetch_add(1, Ordering::Relaxed);
                                        ResidentTexSource::FeedbackCopy {
                                            handle: *handle,
                                            surface_key: surface_key.clone(),
                                            vk_format: fr.vk_format,
                                            aspect: fr.aspect,
                                            swizzle: fr.swizzle,
                                            copy_extent: *copy_extent,
                                        }
                                    } else {
                                        rctx.as_tex_hits.fetch_add(1, Ordering::Relaxed);
                                        ResidentTexSource::Direct {
                                            handle: *handle,
                                            surface_key: surface_key.clone(),
                                            vk_format: fr.vk_format,
                                            aspect: fr.aspect,
                                            swizzle: fr.swizzle,
                                        }
                                    }
                                }
                                CachedResidentTexFastSource::MipChain {
                                    mips,
                                    mip_levels,
                                    array_layers,
                                    cube_compatible,
                                } => {
                                    rctx.as_tex_hits.fetch_add(1, Ordering::Relaxed);
                                    ResidentTexSource::MipChainAssemble {
                                        mips: Arc::clone(mips),
                                        mip_levels: *mip_levels,
                                        array_layers: *array_layers,
                                        cube_compatible: *cube_compatible,
                                        vk_format: fr.vk_format,
                                        aspect: fr.aspect,
                                        swizzle: fr.swizzle,
                                    }
                                }
                            };
                            rctx.out_bindings.push((
                                ResidentTexBinding {
                                    stage,
                                    slot,
                                    sampler,
                                    source,
                                    view_type: fr.view_type,
                                    sample_grid: fr.sample_grid,
                                },
                                fr.normalized_coords,
                            ));
                            rctx.out_guest_ranges.extend_from_slice(&fr.guest_ranges);
                            continue;
                        }
                        if !epochs_valid {
                            *fast_resident = None;
                        }
                    }
                    if !is_verify_mode
                        && !tex.query_only
                        && tic.res_min_mip_level == 0
                        && let Some(cur_evict_gen) = cache.as_deref().map(|c| c.eviction_gen)
                        && let Some(fs) = fast_static.as_mut()
                    {
                        let cur_armed_fs = bus.armed_invalidation_epoch();
                        let epochs_ok = fs.eviction_gen == cur_evict_gen
                            && ((fs.armed_invalidation_epoch.is_some()
                                && cur_armed_fs == fs.armed_invalidation_epoch)
                                || fs.region_epochs.is_valid(bus)
                                || (!fs.page_stamps.is_empty()
                                    && bus.validate_gpu_page_epochs(&fs.page_stamps)
                                    && {
                                        let _ = fs.region_epochs.refresh_in_place(bus);
                                        fs.armed_invalidation_epoch = cur_armed_fs;
                                        true
                                    }));
                        if !epochs_ok {
                            *fast_static = None;
                        } else if fs.target == tex.target
                            && !dirty_ssbos_ref
                                .overlaps_va(tic.address.get(), footprint.unwrap_or(0))
                        {
                            let fp_ok = match resident_ctx.as_deref() {
                                Some(rctx) if !rctx.snapshots.is_empty() => {
                                    first_phys.is_some_and(|fp| {
                                        rctx.snapshot_first_phys
                                            .is_some_and(|map| !map.contains_key(&fp))
                                    })
                                }
                                _ => true,
                            };
                            let dirty_ok = if fp_ok {
                                if let Some(rctx) = resident_ctx.as_deref() {
                                    let cur_dirty_gen = rctx.land_handle.dirty_surface_generation();
                                    if fs.verified_no_dirty_gen == cur_dirty_gen {
                                        true
                                    } else if rctx.land_handle.dirty_surface_count() == 0 {
                                        fs.verified_no_dirty_gen = cur_dirty_gen;
                                        true
                                    } else if let Some(ref pr) = *phys_ranges
                                        && !rctx.land_handle.overlaps_dirty_phys_ranges(pr)
                                    {
                                        fs.verified_no_dirty_gen = cur_dirty_gen;
                                        true
                                    } else {
                                        false
                                    }
                                } else {
                                    true
                                }
                            } else {
                                false
                            };
                            if fp_ok && dirty_ok {
                                if let Some(we) = out_watched_epochs.as_deref_mut() {
                                    if we.all_regions_ok
                                        && !fs.region_epochs.append_unique_regions(we.regions)
                                    {
                                        we.all_regions_ok = false;
                                    }
                                    we.push_tex_pages(&fs.page_stamps);
                                }
                                let mut d = fs.template.clone();
                                d.stage = stage;
                                d.slot = slot;
                                d.sampler = sampler;
                                out.push(d);
                                continue;
                            }
                        }
                    }
                    let pre_words = *header_words;
                    let pre_decode_armed = bus.armed_invalidation_epoch();
                    let pre_res_bind_len =
                        resident_ctx.as_deref().map_or(0, |r| r.out_bindings.len());
                    let pre_res_range_len = resident_ctx
                        .as_deref()
                        .map_or(0, |r| r.out_guest_ranges.len());
                    if let Some(decoded) = resolve_tic_texture(
                        stage,
                        slot,
                        tex.target,
                        tex.query_only,
                        tex.binding,
                        header_pool,
                        header_id,
                        Some(pre_words),
                        sampler,
                        turing_gob_swap,
                        false,
                        bus,
                        cache.as_deref_mut(),
                        null_tex_counter,
                        scratch.as_deref_mut(),
                        resident_ctx.as_deref_mut(),
                        last_vk_error.as_deref_mut(),
                    )? {
                        if !is_verify_mode
                            && !tex.query_only
                            && tic.res_min_mip_level == 0
                            && decoded.content_id != 0
                            && let Some(c) = cache.as_deref()
                            && c.is_uploaded(decoded.content_id, decoded.target)
                        {
                            if phys_ranges.is_none()
                                && let Some(fp) = *footprint
                                && let Some(rctx) = resident_ctx.as_deref_mut()
                                && let Ok(pr) = rctx.phys_range_cache.resolve(
                                    tic.address,
                                    ByteLen::new(fp),
                                    bus,
                                )
                                && !pr.is_empty()
                            {
                                *first_phys = pr.first().map(|&(s, _)| s);
                                *phys_ranges = Some(pr);
                            }
                            let region_epochs = c.region_epochs_for_content_id(decoded.content_id);
                            let page_stamps = c.page_stamps_for_content_id(decoded.content_id);
                            if !region_epochs.is_empty() && first_phys.is_some() {
                                let verified_no_dirty_gen = resident_ctx
                                    .as_deref()
                                    .filter(|rctx| rctx.land_handle.dirty_surface_count() == 0)
                                    .map_or(u64::MAX, |rctx| {
                                        rctx.land_handle.dirty_surface_generation()
                                    });
                                let mut template = decoded.clone();
                                template.pixels = empty_bytes_arc();
                                *fast_static = Some(Box::new(CachedStaticTexFast {
                                    target: tex.target,
                                    eviction_gen: c.eviction_gen,
                                    verified_no_dirty_gen,
                                    armed_invalidation_epoch: (!page_stamps.is_empty())
                                        .then_some(pre_decode_armed)
                                        .flatten(),
                                    region_epochs,
                                    page_stamps,
                                    template,
                                }));
                            }
                        }
                        out.push(decoded);
                    } else if !is_verify_mode
                        && !tex.query_only
                        && let Some(rctx) = resident_ctx.as_deref()
                        && rctx.topology_epoch != 0
                        && rctx.out_bindings.len() == pre_res_bind_len.saturating_add(1)
                        && let Some((binding, normalized_coords)) = rctx.out_bindings.last()
                    {
                        match &binding.source {
                            ResidentTexSource::Direct {
                                handle,
                                surface_key,
                                vk_format,
                                aspect,
                                swizzle,
                            } => {
                                if let Some(snap) =
                                    rctx.snapshots.iter().find(|s| s.key == *surface_key)
                                {
                                    let region_epochs = if snap.dirty_on_gpu {
                                        RegionEpochs::None
                                    } else {
                                        RegionEpochs::capture(bus, &snap.page_stamps)
                                    };
                                    if snap.dirty_on_gpu || !region_epochs.is_empty() {
                                        *fast_resident = Some(Box::new(CachedResidentTexFast {
                                            target: tex.target,
                                            topology_epoch: rctx.topology_epoch,
                                            land_epoch: rctx.land_epoch,
                                            dirty_on_gpu: snap.dirty_on_gpu,
                                            region_epochs,
                                            source: CachedResidentTexFastSource::Single {
                                                handle: *handle,
                                                surface_key: surface_key.clone(),
                                                copy_extent: None,
                                            },
                                            vk_format: *vk_format,
                                            aspect: *aspect,
                                            swizzle: *swizzle,
                                            view_type: binding.view_type,
                                            sample_grid: binding.sample_grid,
                                            normalized_coords: *normalized_coords,
                                            guest_ranges: Arc::from(
                                                rctx.out_guest_ranges
                                                    .get(pre_res_range_len..)
                                                    .unwrap_or_default(),
                                            ),
                                        }));
                                    }
                                }
                            }
                            ResidentTexSource::FeedbackCopy {
                                handle,
                                surface_key,
                                vk_format,
                                aspect,
                                swizzle,
                                copy_extent,
                            } => {
                                if let Some(snap) =
                                    rctx.snapshots.iter().find(|s| s.key == *surface_key)
                                {
                                    let region_epochs = if snap.dirty_on_gpu {
                                        RegionEpochs::None
                                    } else {
                                        RegionEpochs::capture(bus, &snap.page_stamps)
                                    };
                                    if snap.dirty_on_gpu || !region_epochs.is_empty() {
                                        *fast_resident = Some(Box::new(CachedResidentTexFast {
                                            target: tex.target,
                                            topology_epoch: rctx.topology_epoch,
                                            land_epoch: rctx.land_epoch,
                                            dirty_on_gpu: snap.dirty_on_gpu,
                                            region_epochs,
                                            source: CachedResidentTexFastSource::Single {
                                                handle: *handle,
                                                surface_key: surface_key.clone(),
                                                copy_extent: *copy_extent,
                                            },
                                            vk_format: *vk_format,
                                            aspect: *aspect,
                                            swizzle: *swizzle,
                                            view_type: binding.view_type,
                                            sample_grid: binding.sample_grid,
                                            normalized_coords: *normalized_coords,
                                            guest_ranges: Arc::from(
                                                rctx.out_guest_ranges
                                                    .get(pre_res_range_len..)
                                                    .unwrap_or_default(),
                                            ),
                                        }));
                                    }
                                }
                            }
                            ResidentTexSource::MipChainAssemble {
                                mips,
                                mip_levels,
                                array_layers,
                                cube_compatible,
                                vk_format,
                                aspect,
                                swizzle,
                            } => {
                                // Cache dirty-on-GPU mip chains / cubemaps directly on the TIC slot
                                // so IBL/bloom draws bypass per-draw mip layout + snapshot scans.
                                if !rctx.any_clean_resident_hit {
                                    *fast_resident = Some(Box::new(CachedResidentTexFast {
                                        target: tex.target,
                                        topology_epoch: rctx.topology_epoch,
                                        land_epoch: rctx.land_epoch,
                                        dirty_on_gpu: true,
                                        region_epochs: RegionEpochs::None,
                                        source: CachedResidentTexFastSource::MipChain {
                                            mips: Arc::clone(mips),
                                            mip_levels: *mip_levels,
                                            array_layers: *array_layers,
                                            cube_compatible: *cube_compatible,
                                        },
                                        vk_format: *vk_format,
                                        aspect: *aspect,
                                        swizzle: *swizzle,
                                        view_type: binding.view_type,
                                        sample_grid: binding.sample_grid,
                                        normalized_coords: *normalized_coords,
                                        guest_ranges: Arc::from(
                                            rctx.out_guest_ranges
                                                .get(pre_res_range_len..)
                                                .unwrap_or_default(),
                                        ),
                                    }));
                                }
                            }
                        }
                    }
                    continue;
                }
            }
        } else if header_pool.address.get() != 0
            && header_id <= header_pool.limit
            && let Some(we) = out_watched_epochs.as_deref_mut()
        {
            we.mark_uncovered();
        }

        if let Some(decoded) = resolve_tic_texture(
            stage,
            slot,
            tex.target,
            tex.query_only,
            tex.binding,
            header_pool,
            header_id,
            None,
            sampler,
            turing_gob_swap,
            false,
            bus,
            cache.as_deref_mut(),
            null_tex_counter,
            scratch.as_deref_mut(),
            resident_ctx.as_deref_mut(),
            last_vk_error.as_deref_mut(),
        )? {
            out.push(decoded);
        }
    }
    Ok(out)
}

/// Resolves one texture header/sampler pair to a decoded texture, or `None` when it was bound as
/// a resident render target (`resident_ctx.out_bindings`). Shared by constant-buffer handles and
/// the bindless texture heap.
#[expect(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    reason = "shared TIC resolver supporting both Exact and Resident RT-as-texture paths"
)]
pub(super) fn resolve_tic_texture(
    stage: ShaderStage,
    slot: u32,
    target: TexTarget,
    query_only: bool,
    diag_binding: u32,
    header_pool: Maxwell3dDescriptorPool,
    header_id: u32,
    pre_read_header: Option<[u32; 8]>,
    sampler: Maxwell3dSamplerConfig,
    turing_gob_swap: bool,
    speculative_heap: bool,
    bus: &mut dyn GpuMemoryBus,
    cache: Option<&mut TextureDecodeCache>,
    null_tex_counter: Option<&AtomicU64>,
    scratch: Option<&mut DrawScratchBuffers>,
    resident_ctx: Option<&mut ResidentTexLookupCtx<'_>>,
    last_vk_error: Option<&mut Option<String>>,
) -> Result<Option<DecodedTexture2d>, GpuExecError> {
    let mut resident_ctx = resident_ctx;
    let mut last_vk_error = last_vk_error;
    let shader_target = target;
    let target = target.on_sample_grid();
    if header_pool.address.get() == 0 || header_id > header_pool.limit {
        if let Some(c) = null_tex_counter {
            c.fetch_add(1, Ordering::Relaxed);
        }
        return Ok(Some(make_null_decoded_texture_2d(
            stage, slot, target, sampler,
        )));
    }
    let header_words = match pre_read_header {
        Some(words) => words,
        None => read_descriptor_words(header_pool, header_id, bus)?,
    };
    if TicDescriptor::is_null_header(&header_words) {
        if let Some(c) = null_tex_counter {
            c.fetch_add(1, Ordering::Relaxed);
        }
        return Ok(Some(make_null_decoded_texture_2d(
            stage, slot, target, sampler,
        )));
    }
    let tic = match TicDescriptor::decode(header_words) {
        Ok(t) => t,
        Err(_) if tic_raw_address_is_unmapped(&header_words, bus) => {
            if let Some(c) = null_tex_counter {
                c.fetch_add(1, Ordering::Relaxed);
            }
            return Ok(Some(make_null_decoded_texture_2d(
                stage, slot, target, sampler,
            )));
        }
        Err(e) => {
            if let Some(slot) = last_vk_error {
                *slot = Some(format!(
                    "id={header_id} pool=0x{:x} err={e} words=[0x{:08x},0x{:08x},0x{:08x},0x{:08x},0x{:08x},0x{:08x},0x{:08x},0x{:08x}]",
                    header_pool.address.get(),
                    header_words[0],
                    header_words[1],
                    header_words[2],
                    header_words[3],
                    header_words[4],
                    header_words[5],
                    header_words[6],
                    header_words[7],
                ));
            }
            return Err(GpuExecError::InvalidSurface("maxwell3d_invalid_tic"));
        }
    };
    if (!query_only && tic.address.get() == 0)
        || tic.width == 0
        || tic.height == 0
        || (tic.texture_type == TextureType::Texture3D && tic.depth == 0)
    {
        if let Some(c) = null_tex_counter {
            c.fetch_add(1, Ordering::Relaxed);
        }
        return Ok(Some(make_null_decoded_texture_2d(
            stage, slot, target, sampler,
        )));
    }
    let sample_grid = tex_sample_grid(&tic, shader_target);
    if sample_grid.is_none() && !tic.normalized_coords && tic.msaa_mode != MsaaMode::Msaa1x1 {
        // Such coordinates count pixels, and the bound image has a texel per sample.
        return Err(GpuExecError::UnsupportedOp {
            op: "maxwell3d_tic_msaa_unnormalized",
        });
    }
    if query_only {
        let decoded = decode_tic_metadata_only(&tic)?;
        let Some(decoded) = retarget_decoded_texture(decoded, target) else {
            if let Some(c) = null_tex_counter {
                c.fetch_add(1, Ordering::Relaxed);
            }
            return Ok(Some(make_null_decoded_texture_2d(
                stage, slot, target, sampler,
            )));
        };
        return Ok(Some(DecodedTexture2d {
            stage,
            slot,
            width: decoded.width,
            height: decoded.height,
            depth: decoded.depth,
            array_layers: decoded.array_layers,
            mip_levels: decoded.mip_levels,
            target: decoded.target,
            format: PixelFormat::Rgba8Unorm,
            vk_format: decoded.vk_format,
            is_bc: false,
            is_texel_buffer: decoded.is_texel_buffer,
            aspect: decoded.aspect,
            swizzle: decoded.swizzle,
            mip_regions: Arc::from([]),
            normalized_coords: tic.normalized_coords,
            sample_grid,
            guest_range: None,
            guest_ranges: Arc::from([]),
            content_id: 0,
            pixels: Arc::from([]),
            astc_gpu_block_dims: None,
            sampler,
        }));
    }
    let pre_resolved_phys = if let Some(res_ctx) = resident_ctx.as_deref_mut() {
        let (bound, phys) = try_resolve_resident_tex_binding(
            &tic,
            stage,
            slot,
            shader_target,
            sampler,
            speculative_heap,
            res_ctx,
            bus,
        )?;
        if bound {
            return Ok(None);
        }
        phys
    } else {
        None
    };

    // `[B1]`: if fallback is taken for a TIC overlapping any dirty resident surface,
    // land those dirty physical ranges first and bypass the `TextureDecodeCache` epoch
    // fast-path so `bus.read_gpu` sees fresh pixels on both CLI and standalone buses.
    let overlaps_dirty_resident = if let Some(overlap_phys) = tic_dirty_overlap_phys_ranges(
        &tic,
        pre_resolved_phys.as_deref(),
        resident_ctx.as_deref_mut(),
        bus,
    ) {
        if !overlap_phys.is_empty()
            && let Some(res_ctx) = resident_ctx.as_deref()
        {
            // During speculative bindless heap walks, a stale TIC pointing into a transient
            // render-graph pool currently occupied by active dirty RTs with different physical
            // extents (e.g. a sub-allocation or multi-RT overlap) is a dead alias; skip it
            // instead of landing live render targets to CPU RAM.
            if speculative_heap {
                let is_mismatched_transient_alias = res_ctx.snapshots.iter().any(|s| {
                    s.dirty_on_gpu
                        && ranges_overlap(&s.key.phys_ranges, &overlap_phys)
                        && s.key.phys_ranges.as_ref() != overlap_phys.as_slice()
                });
                if is_mismatched_transient_alias {
                    return Err(GpuExecError::InvalidSurface(
                        "bindless_heap_transient_alias",
                    ));
                }
            }
            let landed = res_ctx
                .land_handle
                .land_overlapping_phys_ranges(&overlap_phys, bus)?;
            if landed > 0 {
                res_ctx
                    .land_handle
                    .perf
                    .land_tic_calls
                    .fetch_add(1, Ordering::Relaxed);
            }
        }
        true
    } else {
        false
    };

    let decoded_res = if let Some(c) = cache {
        if let Some(sc) = scratch {
            c.get_or_decode_with_fast_path(&tic, header_words, bus, sc, overlaps_dirty_resident)
        } else {
            let mut local_scratch = DrawScratchBuffers::default();
            c.get_or_decode_with_fast_path(
                &tic,
                header_words,
                bus,
                &mut local_scratch,
                overlaps_dirty_resident,
            )
        }
    } else {
        read_tic_texture_data_with_gob_swap(&tic, turing_gob_swap, bus)
    };
    let decoded = match decoded_res {
        Ok(d) => d,
        Err(err) => {
            if matches!(
                err,
                GpuExecError::UnsupportedOp {
                    op: "maxwell3d_tic_format"
                }
            ) && let Some(slot) = last_vk_error.as_deref_mut()
            {
                *slot = Some(format_tic_diagnostic(&tic));
            }
            if let GpuExecError::UnmappedGpuVa { gpu_va, len } = err
                && let Some(slot) = last_vk_error
            {
                *slot = Some(format_tic_unmapped_diagnostic(
                    "graphics_sampled_texture",
                    diag_binding,
                    &tic,
                    gpu_va,
                    len,
                ));
            }
            return Err(err);
        }
    };
    // If the cache already dropped host pixels for the resident native target and this shader
    // retargets the TIC to a different target/layer count, re-decode unkeyed pixels from guest.
    let decoded =
        if decoded.content_id != 0 && decoded.pixels.is_empty() && decoded.target != target {
            let mut fresh = read_tic_texture_data_with_gob_swap(&tic, turing_gob_swap, bus)?;
            fresh.content_id = 0;
            fresh
        } else {
            decoded
        };
    let Some(decoded) = retarget_decoded_texture(decoded, target) else {
        // The guest bound another kind of texture: the shader reads zero, as `Vibeden` does.
        if let Some(c) = null_tex_counter {
            c.fetch_add(1, Ordering::Relaxed);
        }
        return Ok(Some(make_null_decoded_texture_2d(
            stage, slot, target, sampler,
        )));
    };
    let guest_range = decoded.guest_ranges.first().copied().or_else(|| {
        viberden_gpu_core::GpuVAddrRange::new(tic.address, ByteLen::new(decoded.guest_footprint))
            .ok()
    });
    Ok(Some(DecodedTexture2d {
        stage,
        slot,
        width: decoded.width,
        height: decoded.height,
        depth: decoded.depth,
        array_layers: decoded.array_layers,
        mip_levels: decoded.mip_levels,
        target: decoded.target,
        format: PixelFormat::Rgba8Unorm,
        vk_format: decoded.vk_format,
        is_bc: decoded.is_bc,
        is_texel_buffer: decoded.is_texel_buffer,
        aspect: decoded.aspect,
        swizzle: decoded.swizzle,
        mip_regions: decoded.mip_regions,
        normalized_coords: tic.normalized_coords,
        sample_grid,
        guest_range,
        guest_ranges: decoded.guest_ranges,
        content_id: decoded.content_id,
        pixels: decoded.pixels,
        astc_gpu_block_dims: decoded.astc_gpu_block_dims,
        sampler,
    }))
}

#[expect(
    clippy::too_many_arguments,
    reason = "fetches VS and FS 2D textures using shared cache, scratch buffer, and error diagnostic"
)]
pub(super) fn fetch_all_draw_textures_2d(
    vs_tex: &[viberden_shader::Texture2dBinding],
    fs_tex: &[viberden_shader::Texture2dBinding],
    opt_stages: Option<&OptionalDrawStages>,
    cmd: &Maxwell3dDrawSnapshot,
    via_header_index: bool,
    turing_gob_swap: bool,
    bus: &mut dyn GpuMemoryBus,
    cache: &mut TextureDecodeCache,
    null_tex_counter: &AtomicU64,
    scratch: &mut DrawScratchBuffers,
    mut last_vk_error: Option<&mut Option<String>>,
) -> Result<Vec<DecodedTexture2d>, GpuExecError> {
    let root_tables = cmd.native_root_tables.as_deref();
    let mut textures_2d = fetch_maxwell_textures_2d_inner_diag(
        first_stage(cmd),
        vs_tex,
        &cmd.const_buffers[BIND_GROUP_STAGE_VERTEX],
        root_tables,
        cmd.bindless_texture_cb_slot,
        via_header_index,
        cmd.tic_pool,
        cmd.tsc_pool,
        turing_gob_swap,
        bus,
        Some(cache),
        Some(null_tex_counter),
        Some(scratch),
        None,
        last_vk_error.as_deref_mut(),
        None,
        None,
        None,
        None,
        true,
    )?;
    if let Some(opt) = opt_stages {
        opt.try_for_each_stage(|stage, bg_stage, tr| {
            let mut stage_tex = fetch_maxwell_textures_2d_inner_diag(
                stage,
                &tr.resources.textures_2d,
                stage_const_buffers(cmd, bg_stage),
                root_tables,
                cmd.bindless_texture_cb_slot,
                via_header_index,
                cmd.tic_pool,
                cmd.tsc_pool,
                turing_gob_swap,
                bus,
                Some(cache),
                Some(null_tex_counter),
                Some(scratch),
                None,
                last_vk_error.as_deref_mut(),
                None,
                None,
                None,
                None,
                true,
            )?;
            textures_2d.append(&mut stage_tex);
            Ok(())
        })?;
    }
    let mut fs_textures = fetch_maxwell_textures_2d_inner_diag(
        ShaderStage::Fragment,
        fs_tex,
        &cmd.const_buffers[BIND_GROUP_STAGE_FRAGMENT],
        root_tables,
        cmd.bindless_texture_cb_slot,
        via_header_index,
        cmd.tic_pool,
        cmd.tsc_pool,
        turing_gob_swap,
        bus,
        Some(cache),
        Some(null_tex_counter),
        Some(scratch),
        None,
        last_vk_error,
        None,
        None,
        None,
        None,
        true,
    )?;
    textures_2d.append(&mut fs_textures);
    Ok(textures_2d)
}

pub(crate) const fn is_uint_vk_format(fmt: vk::Format) -> bool {
    matches!(
        fmt,
        vk::Format::R8_UINT
            | vk::Format::R8G8_UINT
            | vk::Format::R8G8B8A8_UINT
            | vk::Format::R16_UINT
            | vk::Format::R16G16_UINT
            | vk::Format::R16G16B16A16_UINT
            | vk::Format::R32_UINT
            | vk::Format::R32G32_UINT
            | vk::Format::R32G32B32_UINT
            | vk::Format::R32G32B32A32_UINT
            | vk::Format::A2B10G10R10_UINT_PACK32
            | vk::Format::A2R10G10B10_UINT_PACK32
    )
}

pub(crate) const fn is_sint_vk_format(fmt: vk::Format) -> bool {
    matches!(
        fmt,
        vk::Format::R8_SINT
            | vk::Format::R8G8_SINT
            | vk::Format::R8G8B8A8_SINT
            | vk::Format::R16_SINT
            | vk::Format::R16G16_SINT
            | vk::Format::R16G16B16A16_SINT
            | vk::Format::R32_SINT
            | vk::Format::R32G32_SINT
            | vk::Format::R32G32B32_SINT
            | vk::Format::R32G32B32A32_SINT
            | vk::Format::A2B10G10R10_SINT_PACK32
            | vk::Format::A2R10G10B10_SINT_PACK32
    )
}

pub(super) fn compute_integer_tex_masks(
    textures: &[DecodedTexture2d],
    first_stage: ShaderStage,
) -> (u128, u128, u128, u128) {
    let (mut vs_unsigned_tex, mut vs_signed_tex, mut fs_unsigned_tex, mut fs_signed_tex) =
        (0u128, 0u128, 0u128, 0u128);
    for tex in textures {
        if tex.slot < 128 {
            let bit = 1u128 << tex.slot;
            if is_uint_vk_format(tex.vk_format) {
                match tex.stage {
                    s if s == first_stage => vs_unsigned_tex |= bit,
                    ShaderStage::Fragment => fs_unsigned_tex |= bit,
                    _ => {}
                }
            } else if is_sint_vk_format(tex.vk_format) {
                match tex.stage {
                    s if s == first_stage => vs_signed_tex |= bit,
                    ShaderStage::Fragment => fs_signed_tex |= bit,
                    _ => {}
                }
            }
        }
    }
    (
        vs_unsigned_tex,
        vs_signed_tex,
        fs_unsigned_tex,
        fs_signed_tex,
    )
}

/// The grid of `tic` when the shader names the sample it reads (`shader_target`).
pub(crate) fn tex_sample_grid(tic: &TicDescriptor, shader_target: TexTarget) -> Option<SampleGrid> {
    shader_target
        .is_ms()
        .then(|| SampleGrid(tic.msaa_mode.sample_grid()))
}

/// The one grid the shaders of a draw or dispatch are translated for, `None` when no shader names
/// a sample.
pub(crate) fn common_sample_grid(
    grids: impl IntoIterator<Item = Option<SampleGrid>>,
) -> Result<Option<SampleGrid>, GpuExecError> {
    let mut common = None;
    for grid in grids.into_iter().flatten() {
        if *common.get_or_insert(grid) != grid {
            return Err(GpuExecError::UnsupportedOp {
                op: "tex_sample_grids_differ",
            });
        }
    }
    Ok(common)
}

pub(super) fn compute_unnormalized_tex_masks(
    textures: &[DecodedTexture2d],
    first_stage: ShaderStage,
) -> (u128, u128) {
    let mut vs_mask = 0u128;
    let mut fs_mask = 0u128;
    for tex in textures {
        if !tex.normalized_coords && tex.slot < 128 {
            let bit = 1u128 << tex.slot;
            if tex.stage == first_stage {
                vs_mask |= bit;
            } else if tex.stage == ShaderStage::Fragment {
                fs_mask |= bit;
            }
        }
    }
    (vs_mask, fs_mask)
}

pub(super) fn compute_sampled_buffer_tex_masks(
    textures: &[DecodedTexture2d],
    first_stage: ShaderStage,
) -> (u128, u128, u128, u128, u128) {
    let (mut vs, mut tcs, mut tes, mut gs, mut fs) = (0u128, 0u128, 0u128, 0u128, 0u128);
    for tex in textures {
        if tex.is_texel_buffer && tex.target == TexTarget::Color1D && tex.slot < 128 {
            let bit = 1u128 << tex.slot;
            match tex.stage {
                s if s == first_stage => vs |= bit,
                ShaderStage::TessControl => tcs |= bit,
                ShaderStage::TessEval => tes |= bit,
                // A mesh program after a task program takes the geometry slot of the pipeline.
                ShaderStage::Geometry | ShaderStage::Mesh => gs |= bit,
                ShaderStage::Fragment => fs |= bit,
                ShaderStage::Vertex | ShaderStage::Task | ShaderStage::Compute => {}
            }
        }
    }
    (vs, tcs, tes, gs, fs)
}
