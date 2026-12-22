#![forbid(unsafe_code)]

//! Safe `Send` [`Maxwell3dDrawSink`] bridging pure Layer 1 [`viberden_gpu_core::MaxwellChannelExecutor`]
//! to a lazily spawned single-owner Vulkan 1.3 [`Maxwell3dVkSession`] thread
//! (`docs/architecture.md` §3, §8.1, §8.3).
//!
//! This module contains zero `unsafe` code; all Vulkan FFI stays isolated on the dedicated owner
//! thread inside [`Maxwell3dVkSession`].

mod bindless_heap;
mod descriptor_cache;
mod shader_code;
mod state;
mod texture_cache;
mod textures;
mod tic;

use std::collections::{BTreeMap, VecDeque};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::mpsc::SyncSender;
use std::sync::{Arc, Mutex, PoisonError, mpsc};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};
use std::{fmt, thread};

use ash::vk;
use viberden_gpu_core::PixelFormat;
use viberden_gpu_core::maxwell::{
    BlockLinearSubrect, BlockLinearSurfaceDesc, DEFAULT_MAX_SURFACE_BYTES, Fermi2dBlitSink,
    Fermi2dFilter, Fermi2dSurface, Fermi2dSurfaceLayout, GpuExecError, GpuMemoryBus,
    Maxwell2dBlitOp, Maxwell3dClearSnapshot, Maxwell3dConstBufferBinding, Maxwell3dDescriptorPool,
    Maxwell3dDrawSink, Maxwell3dDrawSnapshot, Maxwell3dRenderTarget, Maxwell3dSurfaceClip,
    Maxwell3dSurfaceLayout, Maxwell3dVertexAttrib, Maxwell3dWindowOrigin,
    Maxwell3dWindowOriginMode, NativeRootTables, block_linear_footprint_bytes,
    swizzle_subrect_with_gob_swap, unswizzle_subrect_with_gob_swap,
};
use viberden_hw_spec::maxwell::{
    MaxwellRtFormat, MaxwellZetaFormat, MsaaMode, RenderTargetNumericClass, TextureType,
    TicDescriptor, TicHeaderVersion, TscDescriptor,
};
use viberden_policy::{
    AstcDecodeMode, FeedbackBarrierMode, GpuProfileConfig, GpuResidencyMode, PageRewatchMode,
    PolicySet,
};
use viberden_session::{DisplayConfig, ResolutionScale, VSyncMode};
use viberden_shader::{
    CbufBinding, DeviceCaps as ShaderDeviceCaps, MAX_SSBO_BIND_RANGE, MAXWELL_HEADER_BYTES,
    MaxwellHeader, ShaderBytecodeDigest, ShaderCacheKey, ShaderIsa, ShaderStage, SsboBinding,
    TexTarget, TranslateConfig, TranslateResult, XfbConfig, XfbVarying, translate_to_spirv,
};
use viberden_types::{
    ByteLen, ContentEpoch, GpuVAddr, ImageHandle, PageIndex, REGION_WRITE_EPOCH_PAGE_SHIFT, WorkSeq,
};

use crate::cache_budget::{CacheBudget, collect_lru};
use crate::fermi_2d_sink::{
    compute_fermi2d_blit_regions, map_fermi2d_format_to_vk, read_fermi2d_surface_layer,
    read_fermi2d_surface_layer_with_gob_swap, validate_fermi2d_format_class_pair,
    write_fermi2d_surface_layer,
};
use crate::kepler_compute_sink::{
    StorageImageWriteback, resolve_storage_image_slice_layout, storage_image_linear_vk_format,
    validate_storage_image_format_compat_with_caps, validate_storage_image_tic_view,
    write_storage_image_readback_to_bus_with_gob_swap,
};
use crate::maxwell_3d::{
    DirtySurfaceRanges, DirtySurfaceReadback, DrawKind, FusedDrawRequest, HeapDrawInput,
    MAX_COLOR_ATTACHMENTS, MaxIndexScan, Maxwell3dClearColor, Maxwell3dDrawDesc,
    Maxwell3dIndexType, Maxwell3dScissor, Maxwell3dSessionConfig, Maxwell3dSharedSsboGroup,
    Maxwell3dStorageImageInput, Maxwell3dTessellationStages, Maxwell3dTopology,
    Maxwell3dVertexInputRate, Maxwell3dVertexLayout, Maxwell3dViewport, Maxwell3dVkSession,
    PipelineCacheIdentity, ResidentBlit2dReq, ResidentBlit2dResult, ResidentClearColorReq,
    ResidentClearResult, ResidentClearZetaReq, ResidentComputeOutput, ResidentComputeReq,
    ResidentComputeSsboSlice, ResidentComputeUbo, ResidentDrawOutput, ResidentDrawRequest,
    ResidentGraphicsStorageImageReq, ResidentRtAttachmentReq, ResidentSsboUpdate,
    ResidentSurfaceReadbackBytes, ResidentSurfaceSnapshot, ResidentTexBinding, ResidentTexSource,
    ResidentZetaAttachmentReq, SsboReadback, Vk3dPerfAtomics, Vk3dPerfSnapshot, XfbBufferTarget,
    is_bc_vk_format, load_pipeline_cache_from_disk, map_rt_format_to_vk, map_tic_format_to_vk,
    map_zeta_format_to_host_depth, save_pipeline_cache_to_disk, stream_max_attr_end,
    translate_config_for_rts,
};
use crate::maxwell_3d_pool::{ShaderBuildCounters, ShaderBuildSnapshot};
use crate::maxwell_3d_state::{
    BlendState, DepthBiasParams, DepthState, Maxwell3dMipCopyRegion, Maxwell3dSampleCount,
    Maxwell3dSamplerConfig, Maxwell3dTextureUpload, MaxwellDepthFormat, RasterizerState,
    StencilState, f32_to_z24,
};
use crate::rdc_capture::{RdcCapture, RdcCaptureStep};
use crate::renderdoc_api::RenderDocApi;
use crate::resident_surfaces::{
    DirtySurfaceIndex, FxHashMap, FxHashSet, ResidentSurfaceKey, ResidentSurfaceLayout,
    ResidentSurfacePackingMeta, canonical_resident_color_format, normalize_phys_ranges,
    ranges_overlap,
};
use crate::window_presenter::{PresentedScreenshot, SwapchainPresentStats};
use crate::{ValidationReport, VkBackendError, VkHeadlessConfig, VkHeadlessContext};

use bindless_heap::{
    BatchTexPrepare, BindlessHeapFetch, CachedBindlessHeapState, CachedHeapCandidateSlot,
    CachedHeapMipChainCandidate, CachedHeapMipChainSlot, CachedHeapResidentSlot,
    HEAP_SLOT_BITSET_WORDS, HeapCacheOutcome, HeapMissReason, PendingHeapTexItem,
    fetch_bindless_heap, finalize_heap_decoded_tex, flush_heap_decode_batch, heap_texture_uploads,
    heap_tic_target, try_build_heap_mip_chain_candidate,
};
use descriptor_cache::DescriptorPoolCache;
pub(crate) use descriptor_cache::tic_raw_address_is_unmapped;
pub(crate) use shader_code::ShaderBytecodeCache;
#[cfg(test)]
pub(crate) use shader_code::fetch_maxwell_sass_bundles;
pub use shader_code::{
    MAX_SHADER_CODE_BYTES, fetch_ampere_shader_bytecode, fetch_maxwell_shader_bytecode,
};
use shader_code::{empty_ampere_fragment_shader, empty_fragment_shader};
#[cfg(test)]
pub(crate) use state::classify_zeta_msaa_scale;
use state::{
    DEPTH_ONLY_COLOR_FORMAT, is_emulated_topology, map_draw_alpha_test, map_draw_blend_states_into,
    map_draw_depth_state, map_draw_rasterizer_state, map_draw_scissor, map_draw_stencil_state,
    map_maxwell_vertex_layout_for_inputs_into, resolve_draw_rasterizer_and_bias,
    resolve_draw_viewport, resolve_fixed_point_size_bits,
    resolve_lower_left_frag_coord_height_bits, validate_zeta_capabilities, validate_zeta_matches,
};
pub use state::{
    map_maxwell_blend_factor, map_maxwell_blend_op, map_maxwell_compare_op, map_maxwell_cull_face,
    map_maxwell_front_face, map_maxwell_rt_format, map_maxwell_stencil_op, map_maxwell_topology,
    map_maxwell_vertex_format, map_maxwell_vertex_layout, map_maxwell_vertex_layout_for_inputs,
    map_maxwell_viewport, resolve_msaa_sample_count,
};
use texture_cache::{DrawScratchBuffers, RegionEpochs, TextureDecodeCache};
pub use textures::fetch_maxwell_textures_2d;
use textures::{
    ResidentTexLookupCtx, StageWatchedEpochs, candidate_snapshots, compute_integer_tex_masks,
    compute_sampled_buffer_tex_masks, compute_unnormalized_tex_masks, fetch_all_draw_textures_2d,
    fetch_maxwell_textures_2d_inner_diag, read_stage_tex_handles, resolve_tic_texture,
    tic_dirty_overlap_phys_ranges, try_resolve_resident_tex_binding, validate_desc_words,
};
pub(crate) use textures::{is_sint_vk_format, is_uint_vk_format};
use tic::{
    DESCRIPTOR_BYTES, compute_tic_cache_footprint, tic_host_swizzle, tic_is_stencil_sampling,
    vk_formats_alias_compatible,
};
pub use tic::{DecodedTexture2d, MAX_ASTC_DECODED_SURFACE_BYTES};
pub(crate) use tic::{
    TicDecodedData, build_sampler_from_tsc, check_surface_limit,
    compute_block_linear_mip_layout_with_tile_width, decode_tic_metadata_only,
    decode_tic_metadata_with_format, format_tic_unmapped_diagnostic,
    read_tic_texture_data_with_gob_swap_diag, retarget_decoded_texture, tic_format_info,
};

/// Transform feedback layout and its `(buffer, address, size)` targets.
type TransformFeedback = (Option<Arc<XfbConfig>>, Vec<(u8, GpuVAddr, u32)>);

/// Key, footprint, target, format and handle of a render target the GPU already owns.
type DirtyRt = (
    ResidentSurfaceKey,
    u64,
    Maxwell3dRenderTarget,
    MaxwellRtFormat,
    ImageHandle,
);

/// Pages just armed, with the armed and global epochs read before arming.
type ArmedPages = (Arc<[(PageIndex, ContentEpoch)]>, Option<u64>, Option<u64>);

/// Bytecode of a stage and its translation.
type TranslatedStage = (Arc<[u8]>, Arc<TranslateResult>);

/// Cache entry and physical segments an SSBO is landed into.
type EarlyLandTarget = (u64, Arc<[(u64, u64, u64)]>);

/// Width, height and RGBA8 pixels read back for a present.
type PresentPixels = (u32, u32, Vec<u8>);

/// Bytecode of the TCS, TES and GS stages in use.
type OptionalStageBytecodes = (Option<Arc<[u8]>>, Option<Arc<[u8]>>, Option<Arc<[u8]>>);

/// Resident constant buffer cache, the surfaces that may alias it, and the bindings found in it.
type ResidentUboCtx<'a> = (
    &'a mut SsboContentCache,
    &'a DirtySurfaceIndex,
    &'a mut Vec<(ShaderStage, u32, u64, u64, usize)>,
);

/// Bytecode, digests, vertex layout and blend state of a draw, owned or cached.
type DrawPreambleRefs<'a> = (
    &'a [u8],
    &'a [u8],
    Option<ShaderBytecodeDigest>,
    Option<ShaderBytecodeDigest>,
    &'a Maxwell3dVertexLayout,
    &'a [BlendState],
);

/// Shader keys, translations and vertex layout of a draw, owned or cached.
type DrawStageRefs<'a> = (
    Option<&'a ShaderCacheKey>,
    &'a TranslateResult,
    Option<&'a ShaderCacheKey>,
    &'a TranslateResult,
    Option<&'a OptionalDrawStages>,
    &'a Maxwell3dVertexLayout,
    Option<&'a [u64; 32]>,
);

/// Draw kind, resident index buffer, maximum index and end of the vertex range.
type ResolvedDrawKind = (WorkerDrawKind, Option<(u64, u64, u64)>, MaxIndexScan, u64);

/// Maxwell 3D `BIND_GROUPS` index for the Vertex stage.
const BIND_GROUP_STAGE_VERTEX: usize = 0;
/// Maxwell 3D `BIND_GROUPS` index for the Tessellation Control stage.
const BIND_GROUP_STAGE_TESS_CONTROL: usize = 1;
/// Maxwell 3D `BIND_GROUPS` index for the Tessellation Evaluation stage.
const BIND_GROUP_STAGE_TESS_EVAL: usize = 2;
/// Maxwell 3D `BIND_GROUPS` index for the Geometry stage.
const BIND_GROUP_STAGE_GEOMETRY: usize = 3;
/// Maxwell 3D `BIND_GROUPS` index for the Fragment stage.
const BIND_GROUP_STAGE_FRAGMENT: usize = 4;

/// Configuration for hosting a direct WSI swapchain presenter inside [`VkMaxwell3dSink`].
#[derive(Debug, Clone)]
pub struct VkMaxwell3dWindowPresentConfig {
    /// Raw Win32 `HWND` owned by the caller (must outlive [`VkMaxwell3dSink`]).
    pub hwnd: isize,
    /// Declarative display presentation config (filter, post-AA, aspect ratio, letterbox color, `VSync`).
    pub display: DisplayConfig,
}

/// Configuration for [`VkMaxwell3dSink`].
#[derive(Debug, Clone)]
pub struct VkMaxwell3dSinkConfig {
    /// Immutable policy snapshot used for shader translation and pipeline compilation.
    pub policies: PolicySet,
    /// Require `VK_LAYER_KHRONOS_validation` on the dedicated Vulkan owner thread.
    pub validation: bool,
    /// Optional ASCII case-insensitive substring filter for Vulkan adapter selection (`--gpu`).
    pub device_name_filter: Option<String>,
    /// Internal rendering resolution scale (`--resolution-scale`, default `1x`).
    pub resolution_scale: ResolutionScale,
    /// Optional on-disk path for persisting the validated `VkPipelineCache` blob (`#312 [D6]`).
    pub pipeline_cache_path: Option<std::path::PathBuf>,
    /// GPU residency validation mode for texture decode caching (`#375 [D5]`).
    pub residency_mode: GpuResidencyMode,
    /// Optional direct WSI swapchain hosted on the sink's single Vulkan context for zero-copy
    /// VRAM-to-swapchain presentation.
    pub window_present: Option<VkMaxwell3dWindowPresentConfig>,
    /// Counts shader pipeline builds of every session this sink opens.
    pub shader_builds: Arc<ShaderBuildCounters>,
    /// Enable Turing/Ampere block-linear GOB bit-5/6 swap for Switch 2 (`T239`) surfaces.
    pub turing_gob_swap: bool,
    /// GPU timestamp profiling request.
    pub gpu_profile: GpuProfileConfig,
}

impl Default for VkMaxwell3dSinkConfig {
    fn default() -> Self {
        Self {
            policies: PolicySet::resolve(&[], None).effective,
            validation: false,
            device_name_filter: None,
            resolution_scale: ResolutionScale::Native,
            pipeline_cache_path: None,
            residency_mode: GpuResidencyMode::Exact,
            window_present: None,
            shader_builds: Arc::default(),
            turing_gob_swap: false,
            gpu_profile: GpuProfileConfig::default(),
        }
    }
}

fn rt_pixel_width_and_format(
    rt: &Maxwell3dRenderTarget,
) -> Result<(u32, MaxwellRtFormat), GpuExecError> {
    let format = map_maxwell_rt_format(rt.format)?;
    let bpp = format.bytes_per_pixel();
    if rt.height == 0 || rt.address.get() == 0 {
        return Err(GpuExecError::InvalidSurface("maxwell3d_rt_invalid_dims"));
    }
    let pixel_width = match rt.layout {
        Maxwell3dSurfaceLayout::Linear => {
            if rt.width < bpp || !rt.width.is_multiple_of(bpp) {
                return Err(GpuExecError::InvalidSurface("maxwell3d_rt_linear_pitch"));
            }
            rt.width
                .checked_div(bpp)
                .ok_or(GpuExecError::InvalidSurface("maxwell3d_rt_linear_pitch"))?
        }
        Maxwell3dSurfaceLayout::BlockLinear { .. } => {
            if rt.width == 0 {
                return Err(GpuExecError::InvalidSurface("maxwell3d_rt_invalid_dims"));
            }
            rt.width
        }
    };
    Ok((pixel_width, format))
}

/// Writes native target-format readback bytes from Vulkan back into guest GPU RAM for `rt`,
/// swizzling into Tegra X1 block-linear layout when tiled.
pub fn write_rt_readback_to_bus(
    rt: &Maxwell3dRenderTarget,
    native_pixels: &[u8],
    bus: &mut dyn GpuMemoryBus,
) -> Result<(), GpuExecError> {
    write_rt_readback_with_swizzled(rt, native_pixels, None, bus)
}

/// Writes native target-format readback bytes from Vulkan back into guest GPU RAM for `rt`,
/// reusing `pre_read_swizzled` when its length matches the block-linear footprint to avoid
/// re-reading guest RAM.
pub fn write_rt_readback_with_swizzled(
    rt: &Maxwell3dRenderTarget,
    native_pixels: &[u8],
    mut pre_read_swizzled: Option<Vec<u8>>,
    bus: &mut dyn GpuMemoryBus,
) -> Result<(), GpuExecError> {
    write_rt_readback_with_swizzled_mut(rt, native_pixels, pre_read_swizzled.as_mut(), bus)
}

fn write_rt_readback_with_swizzled_mut(
    rt: &Maxwell3dRenderTarget,
    native_pixels: &[u8],
    pre_read_swizzled: Option<&mut Vec<u8>>,
    bus: &mut dyn GpuMemoryBus,
) -> Result<(), GpuExecError> {
    write_rt_readback_with_swizzled_mut_gob_swap(rt, native_pixels, pre_read_swizzled, false, bus)
}

fn write_rt_readback_with_swizzled_mut_gob_swap(
    rt: &Maxwell3dRenderTarget,
    native_pixels: &[u8],
    pre_read_swizzled: Option<&mut Vec<u8>>,
    turing_gob_swap: bool,
    bus: &mut dyn GpuMemoryBus,
) -> Result<(), GpuExecError> {
    write_rt_readback_slice_gob_swap(
        rt,
        0,
        native_pixels,
        pre_read_swizzled,
        turing_gob_swap,
        bus,
    )
}

fn write_rt_readback_slice_gob_swap(
    rt: &Maxwell3dRenderTarget,
    origin_z: u32,
    native_pixels: &[u8],
    pre_read_swizzled: Option<&mut Vec<u8>>,
    turing_gob_swap: bool,
    bus: &mut dyn GpuMemoryBus,
) -> Result<(), GpuExecError> {
    let (pixel_width, format) = rt_pixel_width_and_format(rt)?;
    let row_bytes = pixel_width
        .checked_mul(format.bytes_per_pixel())
        .ok_or(GpuExecError::InvalidSurface("maxwell3d_rt_size_overflow"))?;
    let expected_u64 = u64::from(row_bytes)
        .checked_mul(u64::from(rt.height))
        .ok_or(GpuExecError::InvalidSurface("maxwell3d_rt_size_overflow"))?;
    let expected_usize = usize::try_from(expected_u64)
        .map_err(|_| GpuExecError::InvalidSurface("maxwell3d_rt_size_overflow"))?;
    if native_pixels.len() != expected_usize {
        return Err(GpuExecError::InvalidSurface(
            "maxwell3d_readback_size_mismatch",
        ));
    }

    match rt.layout {
        Maxwell3dSurfaceLayout::Linear => {
            let row_usize = usize::try_from(row_bytes)
                .map_err(|_| GpuExecError::InvalidSurface("maxwell3d_rt_size_overflow"))?;
            for y in 0..rt.height {
                let dst_va = u64::from(y)
                    .checked_mul(u64::from(rt.width))
                    .and_then(|o| rt.address.get().checked_add(o))
                    .ok_or(GpuExecError::UnmappedGpuVa {
                        gpu_va: rt.address,
                        len: ByteLen::new(u64::from(row_bytes)),
                    })?;
                let src_start = usize::try_from(y)
                    .ok()
                    .and_then(|yi| yi.checked_mul(row_usize))
                    .ok_or(GpuExecError::InvalidSurface("maxwell3d_rt_size_overflow"))?;
                let src_end = src_start
                    .checked_add(row_usize)
                    .ok_or(GpuExecError::InvalidSurface("maxwell3d_rt_size_overflow"))?;
                let row_slice = native_pixels
                    .get(src_start..src_end)
                    .ok_or(GpuExecError::InvalidSurface("maxwell3d_rt_size_overflow"))?;
                bus.write_gpu(GpuVAddr::new(dst_va), row_slice)?;
            }
            Ok(())
        }
        Maxwell3dSurfaceLayout::BlockLinear {
            block_height_log2,
            block_depth_log2,
        } => {
            let bl_depth = if rt.is_volume || origin_z > 0 {
                u32::from(rt.depth.max(1))
            } else {
                1
            };
            let footprint = block_linear_footprint_bytes(
                row_bytes,
                rt.height,
                bl_depth,
                block_height_log2,
                block_depth_log2,
            )?;
            let foot_usize = usize::try_from(footprint.get())
                .map_err(|_| GpuExecError::InvalidSurface("maxwell3d_rt_size_overflow"))?;
            check_surface_limit(foot_usize)?;
            let mut fallback_swizzled = Vec::new();
            let swizzled: &mut [u8] = match pre_read_swizzled {
                Some(buf) if buf.len() == foot_usize => buf,
                _ => {
                    fallback_swizzled.resize(foot_usize, 0);
                    bus.read_gpu(rt.address, &mut fallback_swizzled)?;
                    &mut fallback_swizzled
                }
            };
            let rect = BlockLinearSubrect {
                surface: BlockLinearSurfaceDesc {
                    width_bytes: row_bytes,
                    height: rt.height,
                    depth: bl_depth,
                    block_height_log2,
                    block_depth_log2,
                },
                origin_x_bytes: 0,
                origin_y: 0,
                origin_z,
                extent_x_bytes: row_bytes,
                num_lines: rt.height,
                pitch_linear: row_bytes,
                reverse_linear_rows: false,
            };
            swizzle_subrect_with_gob_swap(swizzled, native_pixels, rect, turing_gob_swap)?;
            bus.write_gpu(rt.address, swizzled)
        }
    }
}

/// Reads tightly-packed native target-format pixels (`width * height * bpp` bytes in native
/// Vulkan/Maxwell byte order) from guest GPU RAM for `rt`, unswizzling Tegra X1 block-linear
/// layouts when tiled.
pub fn read_rt_pixels_from_bus(
    rt: &Maxwell3dRenderTarget,
    bus: &mut dyn GpuMemoryBus,
) -> Result<Vec<u8>, GpuExecError> {
    read_rt_pixels_with_swizzled(rt, bus).map(|(linear, _)| linear)
}

fn read_rt_pixels_from_bus_gob_swap(
    rt: &Maxwell3dRenderTarget,
    turing_gob_swap: bool,
    bus: &mut dyn GpuMemoryBus,
) -> Result<Vec<u8>, GpuExecError> {
    read_rt_pixels_with_swizzled_inner(rt, bus, None, turing_gob_swap).map(|(linear, _)| linear)
}

fn read_rt_pixels_slice_from_bus_gob_swap(
    rt: &Maxwell3dRenderTarget,
    origin_z: u32,
    turing_gob_swap: bool,
    bus: &mut dyn GpuMemoryBus,
) -> Result<Vec<u8>, GpuExecError> {
    read_rt_pixels_with_swizzled_slice(rt, origin_z, bus, None, turing_gob_swap)
        .map(|(linear, _)| linear)
}

/// Reads tightly-packed native target-format pixels from guest GPU RAM for `rt`, also returning
/// the raw block-linear buffer when `rt.layout` is `BlockLinear` so writeback can avoid re-reading.
pub fn read_rt_pixels_with_swizzled(
    rt: &Maxwell3dRenderTarget,
    bus: &mut dyn GpuMemoryBus,
) -> Result<(Vec<u8>, Option<Vec<u8>>), GpuExecError> {
    read_rt_pixels_with_swizzled_inner(rt, bus, None, false)
}

fn read_rt_pixels_with_swizzled_inner(
    rt: &Maxwell3dRenderTarget,
    bus: &mut dyn GpuMemoryBus,
    scratch: Option<&mut DrawScratchBuffers>,
    turing_gob_swap: bool,
) -> Result<(Vec<u8>, Option<Vec<u8>>), GpuExecError> {
    read_rt_pixels_with_swizzled_slice(rt, 0, bus, scratch, turing_gob_swap)
}

fn read_rt_pixels_with_swizzled_slice(
    rt: &Maxwell3dRenderTarget,
    origin_z: u32,
    bus: &mut dyn GpuMemoryBus,
    mut scratch: Option<&mut DrawScratchBuffers>,
    turing_gob_swap: bool,
) -> Result<(Vec<u8>, Option<Vec<u8>>), GpuExecError> {
    let (pixel_width, format) = rt_pixel_width_and_format(rt)?;
    let row_bytes = pixel_width
        .checked_mul(format.bytes_per_pixel())
        .ok_or(GpuExecError::InvalidSurface("maxwell3d_rt_size_overflow"))?;
    let total_u64 = u64::from(row_bytes)
        .checked_mul(u64::from(rt.height))
        .ok_or(GpuExecError::InvalidSurface("maxwell3d_rt_size_overflow"))?;
    let total_usize = usize::try_from(total_u64)
        .map_err(|_| GpuExecError::InvalidSurface("maxwell3d_rt_size_overflow"))?;
    check_surface_limit(total_usize)?;

    match rt.layout {
        Maxwell3dSurfaceLayout::Linear => {
            let row_usize = usize::try_from(row_bytes)
                .map_err(|_| GpuExecError::InvalidSurface("maxwell3d_rt_size_overflow"))?;
            let mut linear = match scratch {
                Some(sc) => sc.take_rt_linear(total_usize),
                None => vec![0u8; total_usize],
            };
            for y in 0..rt.height {
                let src_va = u64::from(y)
                    .checked_mul(u64::from(rt.width))
                    .and_then(|o| rt.address.get().checked_add(o))
                    .ok_or(GpuExecError::UnmappedGpuVa {
                        gpu_va: rt.address,
                        len: ByteLen::new(u64::from(row_bytes)),
                    })?;
                let dst_start = usize::try_from(y)
                    .ok()
                    .and_then(|yi| yi.checked_mul(row_usize))
                    .ok_or(GpuExecError::InvalidSurface("maxwell3d_rt_size_overflow"))?;
                let dst_end = dst_start
                    .checked_add(row_usize)
                    .ok_or(GpuExecError::InvalidSurface("maxwell3d_rt_size_overflow"))?;
                let dst_row = linear
                    .get_mut(dst_start..dst_end)
                    .ok_or(GpuExecError::InvalidSurface("maxwell3d_rt_size_overflow"))?;
                bus.read_gpu(GpuVAddr::new(src_va), dst_row)?;
            }
            Ok((linear, None))
        }
        Maxwell3dSurfaceLayout::BlockLinear {
            block_height_log2,
            block_depth_log2,
        } => {
            let bl_depth = if rt.is_volume || origin_z > 0 {
                u32::from(rt.depth.max(1))
            } else {
                1
            };
            let footprint = block_linear_footprint_bytes(
                row_bytes,
                rt.height,
                bl_depth,
                block_height_log2,
                block_depth_log2,
            )?;
            let foot_usize = usize::try_from(footprint.get())
                .map_err(|_| GpuExecError::InvalidSurface("maxwell3d_rt_size_overflow"))?;
            check_surface_limit(foot_usize)?;
            let mut tiled = match scratch.as_deref_mut() {
                Some(sc) => sc.take_rt_swizzled(foot_usize),
                None => vec![0u8; foot_usize],
            };
            bus.read_gpu(rt.address, &mut tiled)?;
            let mut linear = match scratch {
                Some(sc) => sc.take_rt_linear(total_usize),
                None => vec![0u8; total_usize],
            };
            let rect = BlockLinearSubrect {
                surface: BlockLinearSurfaceDesc {
                    width_bytes: row_bytes,
                    height: rt.height,
                    depth: bl_depth,
                    block_height_log2,
                    block_depth_log2,
                },
                origin_x_bytes: 0,
                origin_y: 0,
                origin_z,
                extent_x_bytes: row_bytes,
                num_lines: rt.height,
                pitch_linear: row_bytes,
                reverse_linear_rows: false,
            };
            unswizzle_subrect_with_gob_swap(&mut linear, &tiled, rect, turing_gob_swap)?;
            Ok((linear, Some(tiled)))
        }
    }
}

fn decode_supported_zeta_format(raw: u32) -> Result<MaxwellZetaFormat, GpuExecError> {
    let fmt = MaxwellZetaFormat::from_raw(raw).ok_or(GpuExecError::UnsupportedOp {
        op: "maxwell3d_zeta_format",
    })?;
    let _ = map_zeta_host_depth(fmt)?;
    Ok(fmt)
}

fn map_zeta_host_depth(fmt: MaxwellZetaFormat) -> Result<MaxwellDepthFormat, GpuExecError> {
    map_zeta_format_to_host_depth(fmt).map_err(|_| GpuExecError::UnsupportedOp {
        op: "maxwell3d_zeta_format",
    })
}

fn validate_zeta_surface(
    zeta: &viberden_gpu_core::Maxwell3dZetaTarget,
) -> Result<(MaxwellZetaFormat, u32, usize), GpuExecError> {
    let fmt = decode_supported_zeta_format(zeta.format)?;
    if zeta.width == 0 || zeta.height == 0 || zeta.address.get() == 0 {
        return Err(GpuExecError::InvalidSurface("maxwell3d_zeta_invalid_dims"));
    }
    let row_bytes = zeta
        .width
        .checked_mul(fmt.bytes_per_pixel())
        .ok_or(GpuExecError::InvalidSurface("maxwell3d_zeta_size_overflow"))?;
    let total_u64 = u64::from(row_bytes)
        .checked_mul(u64::from(zeta.height))
        .ok_or(GpuExecError::InvalidSurface("maxwell3d_zeta_size_overflow"))?;
    let total_usize = usize::try_from(total_u64)
        .map_err(|_| GpuExecError::InvalidSurface("maxwell3d_zeta_size_overflow"))?;
    check_surface_limit(total_usize)?;
    Ok((fmt, row_bytes, total_usize))
}

fn read_zeta_raw_from_bus(
    zeta: &viberden_gpu_core::Maxwell3dZetaTarget,
    bus: &mut dyn GpuMemoryBus,
) -> Result<(MaxwellZetaFormat, Vec<u8>), GpuExecError> {
    read_zeta_raw_with_swizzled_gob_swap(zeta, bus, None, false).map(|(fmt, raw, _)| (fmt, raw))
}

type ZetaRawWithSwizzled = (MaxwellZetaFormat, Vec<u8>, Option<Vec<u8>>);

fn read_zeta_raw_with_swizzled_gob_swap(
    zeta: &viberden_gpu_core::Maxwell3dZetaTarget,
    bus: &mut dyn GpuMemoryBus,
    scratch: Option<&mut DrawScratchBuffers>,
    turing_gob_swap: bool,
) -> Result<ZetaRawWithSwizzled, GpuExecError> {
    read_zeta_raw_with_swizzled_slice(zeta, 0, bus, scratch, turing_gob_swap)
}

fn read_zeta_raw_with_swizzled_slice(
    zeta: &viberden_gpu_core::Maxwell3dZetaTarget,
    origin_z: u32,
    bus: &mut dyn GpuMemoryBus,
    mut scratch: Option<&mut DrawScratchBuffers>,
    turing_gob_swap: bool,
) -> Result<ZetaRawWithSwizzled, GpuExecError> {
    let (fmt, row_bytes, total_usize) = validate_zeta_surface(zeta)?;
    match zeta.layout {
        Maxwell3dSurfaceLayout::Linear => {
            let mut buf = match scratch {
                Some(sc) => sc.take_zeta_linear(total_usize),
                None => vec![0u8; total_usize],
            };
            bus.read_gpu(zeta.address, &mut buf)?;
            Ok((fmt, buf, None))
        }
        Maxwell3dSurfaceLayout::BlockLinear {
            block_height_log2,
            block_depth_log2,
        } => {
            let bl_depth = if zeta.is_volume || origin_z > 0 {
                u32::from(zeta.depth.max(1))
            } else {
                1
            };
            let footprint = block_linear_footprint_bytes(
                row_bytes,
                zeta.height,
                bl_depth,
                block_height_log2,
                block_depth_log2,
            )?;
            let foot_usize = usize::try_from(footprint.get())
                .map_err(|_| GpuExecError::InvalidSurface("maxwell3d_zeta_size_overflow"))?;
            check_surface_limit(foot_usize)?;
            let mut tiled = match scratch.as_deref_mut() {
                Some(sc) => sc.take_zeta_swizzled(foot_usize),
                None => vec![0u8; foot_usize],
            };
            bus.read_gpu(zeta.address, &mut tiled)?;
            let mut linear = match scratch {
                Some(sc) => sc.take_zeta_linear(total_usize),
                None => vec![0u8; total_usize],
            };
            let rect = BlockLinearSubrect {
                surface: BlockLinearSurfaceDesc {
                    width_bytes: row_bytes,
                    height: zeta.height,
                    depth: bl_depth,
                    block_height_log2,
                    block_depth_log2,
                },
                origin_x_bytes: 0,
                origin_y: 0,
                origin_z,
                extent_x_bytes: row_bytes,
                num_lines: zeta.height,
                pitch_linear: row_bytes,
                reverse_linear_rows: false,
            };
            unswizzle_subrect_with_gob_swap(&mut linear, &tiled, rect, turing_gob_swap)?;
            Ok((fmt, linear, Some(tiled)))
        }
    }
}

fn write_zeta_raw_to_bus(
    zeta: &viberden_gpu_core::Maxwell3dZetaTarget,
    bytes: &[u8],
    bus: &mut dyn GpuMemoryBus,
) -> Result<(), GpuExecError> {
    write_zeta_raw_with_swizzled_gob_swap(zeta, bytes, None, false, bus)
}

fn write_zeta_raw_with_swizzled_gob_swap(
    zeta: &viberden_gpu_core::Maxwell3dZetaTarget,
    bytes: &[u8],
    pre_read_swizzled: Option<&mut Vec<u8>>,
    turing_gob_swap: bool,
    bus: &mut dyn GpuMemoryBus,
) -> Result<(), GpuExecError> {
    write_zeta_raw_slice_gob_swap(zeta, 0, bytes, pre_read_swizzled, turing_gob_swap, bus)
}

fn write_zeta_raw_slice_gob_swap(
    zeta: &viberden_gpu_core::Maxwell3dZetaTarget,
    origin_z: u32,
    bytes: &[u8],
    pre_read_swizzled: Option<&mut Vec<u8>>,
    turing_gob_swap: bool,
    bus: &mut dyn GpuMemoryBus,
) -> Result<(), GpuExecError> {
    let (_fmt, row_bytes, total_usize) = validate_zeta_surface(zeta)?;
    if bytes.len() != total_usize {
        return Err(GpuExecError::InvalidSurface("maxwell3d_zeta_size_mismatch"));
    }
    match zeta.layout {
        Maxwell3dSurfaceLayout::Linear => bus.write_gpu(zeta.address, bytes),
        Maxwell3dSurfaceLayout::BlockLinear {
            block_height_log2,
            block_depth_log2,
        } => {
            let bl_depth = if zeta.is_volume || origin_z > 0 {
                u32::from(zeta.depth.max(1))
            } else {
                1
            };
            let footprint = block_linear_footprint_bytes(
                row_bytes,
                zeta.height,
                bl_depth,
                block_height_log2,
                block_depth_log2,
            )?;
            let foot_usize = usize::try_from(footprint.get())
                .map_err(|_| GpuExecError::InvalidSurface("maxwell3d_zeta_size_overflow"))?;
            check_surface_limit(foot_usize)?;
            let mut fallback_swizzled = Vec::new();
            let swizzled: &mut [u8] = match pre_read_swizzled {
                Some(buf) if buf.len() == foot_usize => buf,
                _ => {
                    fallback_swizzled.resize(foot_usize, 0);
                    bus.read_gpu(zeta.address, &mut fallback_swizzled)?;
                    &mut fallback_swizzled
                }
            };
            let rect = BlockLinearSubrect {
                surface: BlockLinearSurfaceDesc {
                    width_bytes: row_bytes,
                    height: zeta.height,
                    depth: bl_depth,
                    block_height_log2,
                    block_depth_log2,
                },
                origin_x_bytes: 0,
                origin_y: 0,
                origin_z,
                extent_x_bytes: row_bytes,
                num_lines: zeta.height,
                pitch_linear: row_bytes,
                reverse_linear_rows: false,
            };
            swizzle_subrect_with_gob_swap(swizzled, bytes, rect, turing_gob_swap)?;
            bus.write_gpu(zeta.address, swizzled)
        }
    }
}

/// Reads tightly-packed `D32_SFLOAT` depth bytes (`width * height * 4`) from guest GPU RAM for
/// `zeta`, unswizzling Tegra X1 block-linear layout when tiled.
pub fn read_zeta_d32_from_bus(
    zeta: &viberden_gpu_core::Maxwell3dZetaTarget,
    bus: &mut dyn GpuMemoryBus,
) -> Result<Vec<u8>, GpuExecError> {
    let (fmt, raw) = read_zeta_raw_from_bus(zeta, bus)?;
    if fmt != MaxwellZetaFormat::Z32Float {
        return Err(GpuExecError::UnsupportedOp {
            op: "maxwell3d_zeta_format",
        });
    }
    Ok(raw)
}

/// Writes tightly-packed `D32_SFLOAT` depth bytes (`width * height * 4`) back into guest GPU RAM
/// for `zeta`, swizzling into Tegra X1 block-linear layout when tiled.
pub fn write_zeta_d32_to_bus(
    zeta: &viberden_gpu_core::Maxwell3dZetaTarget,
    d32_bytes: &[u8],
    bus: &mut dyn GpuMemoryBus,
) -> Result<(), GpuExecError> {
    if decode_supported_zeta_format(zeta.format)? != MaxwellZetaFormat::Z32Float {
        return Err(GpuExecError::UnsupportedOp {
            op: "maxwell3d_zeta_format",
        });
    }
    write_zeta_raw_to_bus(zeta, d32_bytes, bus)
}

type UnpackedZetaDs = (Option<Vec<u8>>, Option<Vec<u8>>);

fn unpack_z24_s8(raw: &[u8], depth_out: Option<&mut [u8]>, stencil_out: Option<&mut [u8]>) {
    let (src_chunks, _) = raw.as_chunks::<4>();
    match (depth_out, stencil_out) {
        (Some(d), Some(st)) => {
            let (d_chunks, _) = d.as_chunks_mut::<4>();
            for ((dst_d, dst_s), &[s0, s1, s2, s3]) in
                d_chunks.iter_mut().zip(st.iter_mut()).zip(src_chunks)
            {
                *dst_d = [s1, s2, s3, 0];
                *dst_s = s0;
            }
        }
        (Some(d), None) => {
            let (d_chunks, _) = d.as_chunks_mut::<4>();
            for (dst_d, &[_, s1, s2, s3]) in d_chunks.iter_mut().zip(src_chunks) {
                *dst_d = [s1, s2, s3, 0];
            }
        }
        (None, Some(st)) => {
            for (dst_s, &[s0, _, _, _]) in st.iter_mut().zip(src_chunks) {
                *dst_s = s0;
            }
        }
        (None, None) => {}
    }
}

fn z16_to_f32(raw: [u8; 2]) -> f32 {
    f32::from(u16::from_le_bytes(raw)) / f32::from(u16::MAX)
}

fn f32_to_z16(depth: f32) -> [u8; 2] {
    let scaled = (depth.clamp(0.0, 1.0) * f32::from(u16::MAX)).round();
    #[expect(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        reason = "clamped to the u16 range; NaN becomes zero"
    )]
    let word = scaled as u16;
    word.to_le_bytes()
}

fn unpack_s8_z24(raw: &[u8], depth_out: Option<&mut [u8]>, stencil_out: Option<&mut [u8]>) {
    let (src_chunks, _) = raw.as_chunks::<4>();
    match (depth_out, stencil_out) {
        (Some(d), Some(st)) => {
            let (d_chunks, _) = d.as_chunks_mut::<4>();
            for ((dst_d, dst_s), &[s0, s1, s2, s3]) in
                d_chunks.iter_mut().zip(st.iter_mut()).zip(src_chunks)
            {
                *dst_d = [s0, s1, s2, 0];
                *dst_s = s3;
            }
        }
        (Some(d), None) => {
            let (d_chunks, _) = d.as_chunks_mut::<4>();
            for (dst_d, &[s0, s1, s2, _]) in d_chunks.iter_mut().zip(src_chunks) {
                *dst_d = [s0, s1, s2, 0];
            }
        }
        (None, Some(st)) => {
            for (dst_s, &[_, _, _, s3]) in st.iter_mut().zip(src_chunks) {
                *dst_s = s3;
            }
        }
        (None, None) => {}
    }
}

fn unpack_z32_x24_s8(raw: &[u8], depth_out: Option<&mut [u8]>, stencil_out: Option<&mut [u8]>) {
    let (src_chunks, _) = raw.as_chunks::<8>();
    match (depth_out, stencil_out) {
        (Some(d), Some(st)) => {
            let (d_chunks, _) = d.as_chunks_mut::<4>();
            for ((dst_d, dst_s), &[d0, d1, d2, d3, s, _, _, _]) in
                d_chunks.iter_mut().zip(st.iter_mut()).zip(src_chunks)
            {
                *dst_d = [d0, d1, d2, d3];
                *dst_s = s;
            }
        }
        (Some(d), None) => {
            let (d_chunks, _) = d.as_chunks_mut::<4>();
            for (dst_d, &[d0, d1, d2, d3, _, _, _, _]) in d_chunks.iter_mut().zip(src_chunks) {
                *dst_d = [d0, d1, d2, d3];
            }
        }
        (None, Some(st)) => {
            for (dst_s, &[_, _, _, _, s, _, _, _]) in st.iter_mut().zip(src_chunks) {
                *dst_s = s;
            }
        }
        (None, None) => {}
    }
}

fn unpack_zeta_depth_stencil(
    fmt: MaxwellZetaFormat,
    raw: &[u8],
    want_depth: bool,
    want_stencil: bool,
) -> Result<UnpackedZetaDs, GpuExecError> {
    let bpp = usize::try_from(fmt.bytes_per_pixel())
        .map_err(|_| GpuExecError::InvalidSurface("maxwell3d_zeta_size_overflow"))?;
    if !raw.len().is_multiple_of(bpp) {
        return Err(GpuExecError::InvalidSurface("maxwell3d_zeta_size_mismatch"));
    }
    let px_count = raw
        .len()
        .checked_div(bpp)
        .ok_or(GpuExecError::InvalidSurface("maxwell3d_zeta_size_overflow"))?;
    let depth_bytes = px_count
        .checked_mul(4)
        .ok_or(GpuExecError::InvalidSurface("maxwell3d_zeta_size_overflow"))?;
    let mut depth_out = want_depth.then(|| vec![0u8; depth_bytes]);
    let mut stencil_out = want_stencil.then(|| vec![0u8; px_count]);
    match fmt {
        MaxwellZetaFormat::Z32Float => {
            if let Some(d) = depth_out.as_deref_mut() {
                d.copy_from_slice(raw);
            }
        }
        MaxwellZetaFormat::Z24UnormS8Uint => {
            unpack_z24_s8(raw, depth_out.as_deref_mut(), stencil_out.as_deref_mut());
        }
        MaxwellZetaFormat::S8Z24Unorm => {
            unpack_s8_z24(raw, depth_out.as_deref_mut(), stencil_out.as_deref_mut());
        }
        MaxwellZetaFormat::S8Uint => {
            if let Some(s) = stencil_out.as_deref_mut() {
                s.copy_from_slice(raw);
            }
        }
        MaxwellZetaFormat::Z32FloatX24S8Uint => {
            unpack_z32_x24_s8(raw, depth_out.as_deref_mut(), stencil_out.as_deref_mut());
        }
        MaxwellZetaFormat::X8Z24Unorm | MaxwellZetaFormat::V8Z24Unorm => {
            unpack_s8_z24(raw, depth_out.as_deref_mut(), None);
        }
        MaxwellZetaFormat::Z16Unorm => {
            if let Some(d) = depth_out.as_deref_mut() {
                let texels = raw.as_chunks::<2>().0;
                for (dst, &src) in d.as_chunks_mut::<4>().0.iter_mut().zip(texels) {
                    *dst = z16_to_f32(src).to_le_bytes();
                }
            }
        }
    }
    Ok((depth_out, stencil_out))
}

fn write_zeta_pixel_ds(
    fmt: MaxwellZetaFormat,
    dst: &mut [u8],
    depth_raw_4b: Option<[u8; 4]>,
    stencil_u8: Option<u8>,
) -> Result<(), GpuExecError> {
    match fmt {
        MaxwellZetaFormat::Z32Float => {
            if let Some(d) = depth_raw_4b {
                dst.copy_from_slice(&d);
            }
        }
        MaxwellZetaFormat::Z24UnormS8Uint => {
            if let Some(s) = stencil_u8 {
                let dst_s = dst
                    .first_mut()
                    .ok_or(GpuExecError::InvalidSurface("maxwell3d_zeta_size_mismatch"))?;
                *dst_s = s;
            }
            if let Some([z0, z1, z2, _]) = depth_raw_4b {
                let dst_z = dst
                    .get_mut(1..4)
                    .ok_or(GpuExecError::InvalidSurface("maxwell3d_zeta_size_mismatch"))?;
                dst_z.copy_from_slice(&[z0, z1, z2]);
            }
        }
        MaxwellZetaFormat::S8Z24Unorm => {
            if let Some([z0, z1, z2, _]) = depth_raw_4b {
                let dst_z = dst
                    .get_mut(0..3)
                    .ok_or(GpuExecError::InvalidSurface("maxwell3d_zeta_size_mismatch"))?;
                dst_z.copy_from_slice(&[z0, z1, z2]);
            }
            if let Some(s) = stencil_u8 {
                let dst_s = dst
                    .get_mut(3)
                    .ok_or(GpuExecError::InvalidSurface("maxwell3d_zeta_size_mismatch"))?;
                *dst_s = s;
            }
        }
        MaxwellZetaFormat::S8Uint => {
            if let (Some(s), Some(byte)) = (stencil_u8, dst.first_mut()) {
                *byte = s;
            }
        }
        MaxwellZetaFormat::Z32FloatX24S8Uint => {
            if let (Some(d), Some(d_dst)) = (depth_raw_4b, dst.get_mut(0..4)) {
                d_dst.copy_from_slice(&d);
            }
            if let (Some(s), Some(s_dst)) = (stencil_u8, dst.get_mut(4)) {
                *s_dst = s;
            }
        }
        MaxwellZetaFormat::X8Z24Unorm | MaxwellZetaFormat::V8Z24Unorm => {
            if let (Some([z0, z1, z2, _]), Some(d_dst)) = (depth_raw_4b, dst.get_mut(0..3)) {
                d_dst.copy_from_slice(&[z0, z1, z2]);
            }
        }
        MaxwellZetaFormat::Z16Unorm => {
            if let (Some(d), Some(d_dst)) = (depth_raw_4b, dst.get_mut(0..2)) {
                d_dst.copy_from_slice(&f32_to_z16(f32::from_le_bytes(d)));
            }
        }
    }
    Ok(())
}

fn pack_z24_s8(existing_raw: &mut [u8], depth_d32: Option<&[u8]>, stencil_u8: Option<&[u8]>) {
    let (dst_chunks, _) = existing_raw.as_chunks_mut::<4>();
    match (depth_d32, stencil_u8) {
        (Some(d), Some(st)) => {
            let (d_chunks, _) = d.as_chunks::<4>();
            for ((dst, &[z0, z1, z2, _]), &s) in dst_chunks.iter_mut().zip(d_chunks).zip(st) {
                *dst = [s, z0, z1, z2];
            }
        }
        (Some(d), None) => {
            let (d_chunks, _) = d.as_chunks::<4>();
            for ([_, d1, d2, d3], &[z0, z1, z2, _]) in dst_chunks.iter_mut().zip(d_chunks) {
                *d1 = z0;
                *d2 = z1;
                *d3 = z2;
            }
        }
        (None, Some(st)) => {
            for ([d0, _, _, _], &s) in dst_chunks.iter_mut().zip(st) {
                *d0 = s;
            }
        }
        (None, None) => {}
    }
}

fn pack_s8_z24(existing_raw: &mut [u8], depth_d32: Option<&[u8]>, stencil_u8: Option<&[u8]>) {
    let (dst_chunks, _) = existing_raw.as_chunks_mut::<4>();
    match (depth_d32, stencil_u8) {
        (Some(d), Some(st)) => {
            let (d_chunks, _) = d.as_chunks::<4>();
            for ((dst, &[z0, z1, z2, _]), &s) in dst_chunks.iter_mut().zip(d_chunks).zip(st) {
                *dst = [z0, z1, z2, s];
            }
        }
        (Some(d), None) => {
            let (d_chunks, _) = d.as_chunks::<4>();
            for ([d0, d1, d2, _], &[z0, z1, z2, _]) in dst_chunks.iter_mut().zip(d_chunks) {
                *d0 = z0;
                *d1 = z1;
                *d2 = z2;
            }
        }
        (None, Some(st)) => {
            for ([_, _, _, d3], &s) in dst_chunks.iter_mut().zip(st) {
                *d3 = s;
            }
        }
        (None, None) => {}
    }
}

fn pack_z32_x24_s8(existing_raw: &mut [u8], depth_d32: Option<&[u8]>, stencil_u8: Option<&[u8]>) {
    let (dst_chunks, _) = existing_raw.as_chunks_mut::<8>();
    match (depth_d32, stencil_u8) {
        (Some(d), Some(st)) => {
            let (d_chunks, _) = d.as_chunks::<4>();
            for (([d0, d1, d2, d3, ds, _, _, _], &[z0, z1, z2, z3]), &s) in
                dst_chunks.iter_mut().zip(d_chunks).zip(st)
            {
                *d0 = z0;
                *d1 = z1;
                *d2 = z2;
                *d3 = z3;
                *ds = s;
            }
        }
        (Some(d), None) => {
            let (d_chunks, _) = d.as_chunks::<4>();
            for ([d0, d1, d2, d3, _, _, _, _], &[z0, z1, z2, z3]) in
                dst_chunks.iter_mut().zip(d_chunks)
            {
                *d0 = z0;
                *d1 = z1;
                *d2 = z2;
                *d3 = z3;
            }
        }
        (None, Some(st)) => {
            for ([_, _, _, _, ds, _, _, _], &s) in dst_chunks.iter_mut().zip(st) {
                *ds = s;
            }
        }
        (None, None) => {}
    }
}

fn pack_zeta_depth_stencil(
    fmt: MaxwellZetaFormat,
    existing_raw: &mut [u8],
    depth_d32: Option<&[u8]>,
    stencil_u8: Option<&[u8]>,
) -> Result<(), GpuExecError> {
    let bpp = usize::try_from(fmt.bytes_per_pixel())
        .map_err(|_| GpuExecError::InvalidSurface("maxwell3d_zeta_size_overflow"))?;
    if !existing_raw.len().is_multiple_of(bpp) {
        return Err(GpuExecError::InvalidSurface("maxwell3d_zeta_size_mismatch"));
    }
    let px_count = existing_raw
        .len()
        .checked_div(bpp)
        .ok_or(GpuExecError::InvalidSurface("maxwell3d_zeta_size_overflow"))?;
    let expected_depth = px_count
        .checked_mul(4)
        .ok_or(GpuExecError::InvalidSurface("maxwell3d_zeta_size_overflow"))?;
    if let Some(d) = depth_d32
        && d.len() != expected_depth
    {
        return Err(GpuExecError::InvalidSurface("maxwell3d_zeta_size_mismatch"));
    }
    if let Some(s) = stencil_u8
        && s.len() != px_count
    {
        return Err(GpuExecError::InvalidSurface("maxwell3d_zeta_size_mismatch"));
    }
    match fmt {
        MaxwellZetaFormat::Z32Float => {
            if let Some(d) = depth_d32 {
                existing_raw.copy_from_slice(d);
            }
        }
        MaxwellZetaFormat::Z24UnormS8Uint => {
            pack_z24_s8(existing_raw, depth_d32, stencil_u8);
        }
        MaxwellZetaFormat::S8Z24Unorm => {
            pack_s8_z24(existing_raw, depth_d32, stencil_u8);
        }
        MaxwellZetaFormat::S8Uint => {
            if let Some(s) = stencil_u8 {
                existing_raw.copy_from_slice(s);
            }
        }
        MaxwellZetaFormat::Z32FloatX24S8Uint => {
            pack_z32_x24_s8(existing_raw, depth_d32, stencil_u8);
        }
        MaxwellZetaFormat::X8Z24Unorm | MaxwellZetaFormat::V8Z24Unorm => {
            pack_s8_z24(existing_raw, depth_d32, None);
        }
        MaxwellZetaFormat::Z16Unorm => {
            if let Some(d) = depth_d32 {
                let texels = existing_raw.as_chunks_mut::<2>().0;
                for (dst, &src) in texels.iter_mut().zip(d.as_chunks::<4>().0) {
                    *dst = f32_to_z16(f32::from_le_bytes(src));
                }
            }
        }
    }
    Ok(())
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct ActiveSessionKey {
    width: u32,
    height: u32,
    formats: [MaxwellRtFormat; MAX_COLOR_ATTACHMENTS],
    format_len: u8,
    /// `None` preserves the active session's current depth format (defaulting to `D32SfloatS8Uint`
    /// when creating the initial session) so color-only clears never recreate a live D24 target.
    depth_format: Option<MaxwellDepthFormat>,
    sample_count: Maxwell3dSampleCount,
}

impl ActiveSessionKey {
    #[inline]
    fn single(
        width: u32,
        height: u32,
        format: MaxwellRtFormat,
        depth_format: Option<MaxwellDepthFormat>,
        sample_count: Maxwell3dSampleCount,
    ) -> Self {
        let mut formats = [MaxwellRtFormat::A8B8G8R8Unorm; MAX_COLOR_ATTACHMENTS];
        if let Some(first) = formats.first_mut() {
            *first = format;
        }
        Self {
            width,
            height,
            formats,
            format_len: 1,
            depth_format,
            sample_count,
        }
    }

    #[inline]
    fn from_slice(
        width: u32,
        height: u32,
        src: &[MaxwellRtFormat],
        depth_format: Option<MaxwellDepthFormat>,
        sample_count: Maxwell3dSampleCount,
    ) -> Self {
        let mut formats = [MaxwellRtFormat::A8B8G8R8Unorm; MAX_COLOR_ATTACHMENTS];
        let len = src.len().min(MAX_COLOR_ATTACHMENTS);
        if let (Some(dst), Some(s)) = (formats.get_mut(..len), src.get(..len)) {
            dst.copy_from_slice(s);
        }
        Self {
            width,
            height,
            formats,
            format_len: u8::try_from(len).unwrap_or(0),
            depth_format,
            sample_count,
        }
    }

    #[inline]
    fn formats_slice(&self) -> &[MaxwellRtFormat] {
        self.formats
            .get(..usize::from(self.format_len))
            .unwrap_or(&[])
    }
}

#[derive(Clone)]
enum WorkerDrawKind {
    Arrays {
        vertex_count: u32,
        first_vertex: u32,
    },
    Indexed {
        indices: Vec<u8>,
        index_type: Maxwell3dIndexType,
        index_count: u32,
        first_index: u32,
        vertex_offset: i32,
    },
}

#[derive(Debug, Clone)]
struct WorkerStorageImage {
    stage: ShaderStage,
    binding: u32,
    target: TexTarget,
    vk_format: vk::Format,
    width: u32,
    height: u32,
    depth: u32,
    array_layers: u32,
    writable: bool,
    pixels: Vec<u8>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct OwnedSharedSsboGroup {
    readback_binding: u32,
    writable: bool,
    bytes: Vec<u8>,
    members: Vec<(ShaderStage, u32, u64, u64)>,
}

fn map_worker_shared_ssbos(groups: &[OwnedSharedSsboGroup]) -> Vec<Maxwell3dSharedSsboGroup<'_>> {
    groups
        .iter()
        .map(|g| Maxwell3dSharedSsboGroup {
            readback_binding: g.readback_binding,
            writable: g.writable,
            bytes: g.bytes.as_slice(),
            members: g.members.as_slice(),
        })
        .collect()
}

fn worker_tess_stages<'a>(
    ctrl_bytecode: Option<&'a [u8]>,
    eval_bytecode: Option<&'a [u8]>,
) -> Option<Maxwell3dTessellationStages<'a>> {
    match (ctrl_bytecode, eval_bytecode) {
        (Some(ctrl), Some(eval)) => Some(Maxwell3dTessellationStages {
            tcs_bytecode: ctrl,
            tes_bytecode: eval,
        }),
        _ => None,
    }
}

fn make_draw_kind(
    kind: &WorkerDrawKind,
    instance_count: u32,
    first_instance: u32,
    instance_id_offset: u32,
) -> DrawKind<'_> {
    match kind {
        WorkerDrawKind::Arrays {
            vertex_count,
            first_vertex,
        } => DrawKind::Arrays {
            vertex_count: *vertex_count,
            instance_count,
            first_vertex: *first_vertex,
            first_instance,
            instance_id_offset,
        },
        WorkerDrawKind::Indexed {
            indices,
            index_type,
            index_count,
            first_index,
            vertex_offset,
        } => DrawKind::Indexed {
            indices,
            index_type: *index_type,
            index_count: *index_count,
            instance_count,
            first_index: *first_index,
            vertex_offset: *vertex_offset,
            first_instance,
            instance_id_offset,
        },
    }
}

fn worker_draw_kind_to_draw_kind(req: &WorkerDrawReq) -> DrawKind<'_> {
    make_draw_kind(
        &req.kind,
        req.instance_count,
        req.first_instance,
        req.instance_id_offset,
    )
}

struct WorkerDrawReq {
    target: ActiveSessionKey,
    /// Bindless heap content when a stage reads the heap.
    heap: Option<BindlessHeapFetch>,
    initial_rt_pixels: Vec<Vec<u8>>,
    initial_depth_d32: Option<Vec<u8>>,
    initial_stencil_u8: Option<Vec<u8>>,
    readback_depth: bool,
    readback_stencil: bool,
    readback_rt_bufs: Vec<Vec<u8>>,
    readback_depth_buf: Option<Vec<u8>>,
    readback_stencil_buf: Option<Vec<u8>>,
    vs_bytecode: Arc<[u8]>,
    tcs_bytecode: Option<Arc<[u8]>>,
    tes_bytecode: Option<Arc<[u8]>>,
    gs_bytecode: Option<Arc<[u8]>>,
    fs_bytecode: Arc<[u8]>,
    vs_pretranslated: Option<(ShaderCacheKey, Arc<TranslateResult>)>,
    fs_pretranslated: Option<(ShaderCacheKey, Arc<TranslateResult>)>,
    topology: Maxwell3dTopology,
    vertex_layout: Maxwell3dVertexLayout,
    vertex_buffers: Vec<(u32, Vec<u8>)>,
    cbufs: Vec<(ShaderStage, u32, Vec<u8>)>,
    ssbos: Vec<(ShaderStage, u32, SsboBytes)>,
    shared_ssbo_groups: Vec<OwnedSharedSsboGroup>,
    storage_images: Vec<WorkerStorageImage>,
    textures_2d: Vec<DecodedTexture2d>,
    viewport: Maxwell3dViewport,
    scissor: Maxwell3dScissor,
    depth_state: DepthState,
    stencil_state: StencilState,
    blend_states: Vec<BlendState>,
    blend_constants: [f32; 4],
    depth_bias: DepthBiasParams,
    rasterizer_state: RasterizerState,
    instance_count: u32,
    first_instance: u32,
    instance_id_offset: u32,
    xfb_config: Option<Arc<XfbConfig>>,
    xfb_buffers: Vec<XfbBufferTarget>,
    kind: WorkerDrawKind,
}

struct WorkerResidentClearColorReq {
    key: ResidentSurfaceKey,
    vk_format: vk::Format,
    rt_format: MaxwellRtFormat,
    clear_color: Maxwell3dClearColor,
    initial_pixels: Option<Vec<u8>>,
    clear_rect: Option<Maxwell3dScissor>,
    packing_meta: ResidentSurfacePackingMeta,
    region_write_epoch: Option<u64>,
    page_stamps: Arc<[(PageIndex, ContentEpoch)]>,
}

struct WorkerResidentClearZetaReq {
    key: ResidentSurfaceKey,
    depth_format: MaxwellDepthFormat,
    clear_depth: Option<f32>,
    clear_stencil: Option<u8>,
    initial_depth: Option<Vec<u8>>,
    initial_stencil: Option<Vec<u8>>,
    clear_rect: Option<Maxwell3dScissor>,
    packing_meta: ResidentSurfacePackingMeta,
    region_write_epoch: Option<u64>,
    page_stamps: Arc<[(PageIndex, ContentEpoch)]>,
}

struct WorkerResidentBlit2dReq {
    target: ActiveSessionKey,
    src_key: ResidentSurfaceKey,
    src_vk_format: vk::Format,
    initial_src: Option<Vec<u8>>,
    src_packing_meta: ResidentSurfacePackingMeta,
    src_region_write_epoch: Option<u64>,
    src_page_stamps: Arc<[(PageIndex, ContentEpoch)]>,
    dst_key: ResidentSurfaceKey,
    dst_vk_format: vk::Format,
    initial_dst: Option<Vec<u8>>,
    dst_packing_meta: ResidentSurfacePackingMeta,
    dst_region_write_epoch: Option<u64>,
    dst_page_stamps: Arc<[(PageIndex, ContentEpoch)]>,
    src_offsets: [vk::Offset3D; 2],
    dst_offsets: [vk::Offset3D; 2],
    filter: vk::Filter,
    force_flush: bool,
}

enum WorkerSsboSlice {
    Resident {
        content_id: u64,
        offset: u64,
        len: usize,
    },
    Inline(SsboBytes),
}

fn empty_page_stamps() -> Arc<[(PageIndex, ContentEpoch)]> {
    static EMPTY: std::sync::OnceLock<Arc<[(PageIndex, ContentEpoch)]>> =
        std::sync::OnceLock::new();
    Arc::clone(EMPTY.get_or_init(|| Arc::from([])))
}

fn empty_bytes_arc() -> Arc<[u8]> {
    static EMPTY: std::sync::OnceLock<Arc<[u8]>> = std::sync::OnceLock::new();
    Arc::clone(EMPTY.get_or_init(|| Arc::from([])))
}

const INLINE_CBUF_CAP: usize = 128;

/// Constant-buffer payload stored inline on the stack up to 256 bytes to avoid cross-thread heap
/// allocations and frees on per-draw dynamic UBOs, falling back to `Arc<[u8]>` for larger buffers.
#[derive(Clone)]
pub(crate) enum CbufData {
    Inline {
        len: u16,
        data: [u8; INLINE_CBUF_CAP],
    },
    Shared(Arc<[u8]>),
}

impl CbufData {
    #[inline]
    fn from_slice(slice: &[u8]) -> Self {
        if slice.len() <= INLINE_CBUF_CAP
            && let Ok(len) = u16::try_from(slice.len())
        {
            let mut data = [0u8; INLINE_CBUF_CAP];
            if let Some(dst) = data.get_mut(..slice.len()) {
                dst.copy_from_slice(slice);
            }
            return Self::Inline { len, data };
        }
        Self::Shared(Arc::from(slice))
    }

    #[inline]
    fn as_slice(&self) -> &[u8] {
        match self {
            Self::Inline { len, data } => data.get(..usize::from(*len)).unwrap_or(&[]),
            Self::Shared(arc) => arc.as_ref(),
        }
    }
}

impl AsRef<[u8]> for CbufData {
    #[inline]
    fn as_ref(&self) -> &[u8] {
        self.as_slice()
    }
}

impl std::ops::Deref for CbufData {
    type Target = [u8];

    #[inline]
    fn deref(&self) -> &[u8] {
        self.as_slice()
    }
}

/// Immutable shaders + vertex layout + blend states shared across consecutive draws hitting
/// [`LastDrawPreambleCache`], collapsing per-draw shader/layout/blend clones & swaps into one `Arc`.
struct CachedDrawPreamblePayload {
    vs_key: Option<ShaderCacheKey>,
    vs_tr: Arc<TranslateResult>,
    vs_bytecode: Arc<[u8]>,
    vs_digest: Option<ShaderBytecodeDigest>,
    fs_key: Option<ShaderCacheKey>,
    fs_tr: Arc<TranslateResult>,
    fs_bytecode: Arc<[u8]>,
    fs_digest: Option<ShaderBytecodeDigest>,
    vertex_layout: Maxwell3dVertexLayout,
    stream_attr_ends: [u64; 32],
    blend_states: Vec<BlendState>,
}

fn compute_stream_attr_ends(
    vertex_layout: &Maxwell3dVertexLayout,
) -> Result<[u64; 32], GpuExecError> {
    let mut ends = [0u64; 32];
    for attr in &vertex_layout.attributes {
        let attr_end = u64::from(attr.offset)
            .checked_add(u64::from(attr.format.byte_size()))
            .ok_or(GpuExecError::InvalidSurface(
                "maxwell3d_vertex_attribute_overflow",
            ))?;
        if let Ok(idx) = usize::try_from(attr.binding)
            && let Some(slot) = ends.get_mut(idx)
        {
            *slot = (*slot).max(attr_end);
        }
    }
    Ok(ends)
}

struct OptionalDrawStages {
    tcs: Option<TranslatedStage>,
    tes: Option<TranslatedStage>,
    gs: Option<TranslatedStage>,
}

impl OptionalDrawStages {
    fn for_each_stage(&self, mut f: impl FnMut(ShaderStage, usize, &TranslateResult)) {
        if let Some((_, ref tr)) = self.tcs {
            f(ShaderStage::TessControl, BIND_GROUP_STAGE_TESS_CONTROL, tr);
        }
        if let Some((_, ref tr)) = self.tes {
            f(ShaderStage::TessEval, BIND_GROUP_STAGE_TESS_EVAL, tr);
        }
        if let Some((_, ref tr)) = self.gs {
            f(ShaderStage::Geometry, BIND_GROUP_STAGE_GEOMETRY, tr);
        }
    }

    fn try_for_each_stage(
        &self,
        mut f: impl FnMut(ShaderStage, usize, &TranslateResult) -> Result<(), GpuExecError>,
    ) -> Result<(), GpuExecError> {
        if let Some((_, ref tr)) = self.tcs {
            f(ShaderStage::TessControl, BIND_GROUP_STAGE_TESS_CONTROL, tr)?;
        }
        if let Some((_, ref tr)) = self.tes {
            f(ShaderStage::TessEval, BIND_GROUP_STAGE_TESS_EVAL, tr)?;
        }
        if let Some((_, ref tr)) = self.gs {
            f(ShaderStage::Geometry, BIND_GROUP_STAGE_GEOMETRY, tr)?;
        }
        Ok(())
    }

    fn bindless_heap_bindings(&self) -> u8 {
        let mut mask = 0u8;
        self.for_each_stage(|_, _, tr| mask |= tr.resources.bindless_heap_bindings);
        mask
    }

    fn has_ssbos(&self) -> bool {
        let mut any = false;
        self.for_each_stage(|_, _, tr| any |= !tr.resources.ssbos.is_empty());
        any
    }

    fn has_storage_images(&self) -> bool {
        let mut any = false;
        self.for_each_stage(|_, _, tr| any |= !tr.resources.storage_images.is_empty());
        any
    }

    fn bytecodes(&self) -> OptionalStageBytecodes {
        (
            self.tcs.as_ref().map(|(bc, _)| Arc::clone(bc)),
            self.tes.as_ref().map(|(bc, _)| Arc::clone(bc)),
            self.gs.as_ref().map(|(bc, _)| Arc::clone(bc)),
        )
    }
}

enum ResidentDrawInputs {
    Owned {
        blend_states: Vec<BlendState>,
        vs: CachedStageTranslation,
        fs: CachedStageTranslation,
        opt_stages: Option<OptionalDrawStages>,
        vertex_layout: Maxwell3dVertexLayout,
    },
    Cached {
        payload: Arc<CachedDrawPreamblePayload>,
        base_rasterizer_state: RasterizerState,
        depth_bias: DepthBiasParams,
    },
}

#[expect(
    clippy::struct_excessive_bools,
    reason = "each flag is a separate part of the cache key"
)]
struct LastDrawPreambleCache {
    state_epoch: u64,
    is_ampere: bool,
    gmmu_gen: u64,
    host_epoch: Option<u64>,
    global_write_epoch: Option<u64>,
    armed_invalidation_epoch: Option<u64>,
    vs_va: u64,
    vs_len: u64,
    vs_region_epoch: u64,
    vs_region_epochs: RegionEpochs,
    fs_enabled: bool,
    fs_va: u64,
    fs_len: u64,
    fs_region_epoch: u64,
    fs_region_epochs: RegionEpochs,
    device_caps_synced: bool,
    demote: bool,
    dual_src_supported: bool,
    ctx: ValidatedDrawContext,
    viewport: Maxwell3dViewport,
    scissor: Maxwell3dScissor,
    depth_state: DepthState,
    invert_point_coord_y: bool,
    alpha_test: Option<viberden_shader::AlphaTestConfig>,
    lower_left_frag_coord_height_bits: Option<u32>,
    last_topology: Maxwell3dTopology,
    fixed_point_size_bits: Option<u32>,
    base_rasterizer_state: RasterizerState,
    depth_bias: DepthBiasParams,
    payload: Option<Arc<CachedDrawPreamblePayload>>,
}

/// Immutable resident RT + ZETA attachment requirements shared across consecutive draws hitting
/// [`RtZetaMemo`], avoiding per-draw `ResidentSurfaceKey` and `empty_page_stamps()` `Arc` clones.
struct CachedRtZetaReqs {
    rts: Vec<Option<ResidentRtAttachmentReq>>,
    zeta: Option<ResidentZetaAttachmentReq>,
}

struct WorkerResidentDrawReq {
    target: ActiveSessionKey,
    /// Bindless heap content when a stage reads the heap.
    heap: Option<BindlessHeapFetch>,
    cached_preamble: Option<Arc<CachedDrawPreamblePayload>>,
    cached_rt_zeta: Option<Arc<CachedRtZetaReqs>>,
    rts: Vec<Option<ResidentRtAttachmentReq>>,
    zeta: Option<ResidentZetaAttachmentReq>,
    resident_textures: Vec<ResidentTexBinding>,
    normal_tex_banks: [Option<Arc<[DecodedTexture2d]>>; 2],
    normal_textures: Vec<DecodedTexture2d>,
    evict_texture_content_ids: Vec<u64>,
    vs_bytecode: Arc<[u8]>,
    tcs_bytecode: Option<Arc<[u8]>>,
    tes_bytecode: Option<Arc<[u8]>>,
    gs_bytecode: Option<Arc<[u8]>>,
    fs_bytecode: Arc<[u8]>,
    vs_digest: Option<ShaderBytecodeDigest>,
    fs_digest: Option<ShaderBytecodeDigest>,
    vs_pretranslated: Option<(ShaderCacheKey, Arc<TranslateResult>)>,
    fs_pretranslated: Option<(ShaderCacheKey, Arc<TranslateResult>)>,
    topology: Maxwell3dTopology,
    vertex_layout: Maxwell3dVertexLayout,
    vertex_buffers: Vec<(u32, Vec<u8>)>,
    resident_vbs: Vec<(u32, u64, u64, u64)>,
    resident_ib: Option<(u64, u64, u64)>,
    cached_max_index: MaxIndexScan,
    cbufs: Vec<(ShaderStage, u32, CbufData)>,
    cbuf_ids: Vec<u64>,
    resident_ubos: Vec<(ShaderStage, u32, u64, u64, usize)>,
    ssbos: Vec<(ShaderStage, u32, WorkerSsboSlice)>,
    ssbo_updates: Vec<ResidentSsboUpdate>,
    shared_ssbo_groups: Vec<OwnedSharedSsboGroup>,
    storage_images: Vec<WorkerStorageImage>,
    resident_storage_images: Vec<ResidentGraphicsStorageImageReq>,
    viewport: Maxwell3dViewport,
    scissor: Maxwell3dScissor,
    depth_state: DepthState,
    stencil_state: StencilState,
    blend_states: Vec<BlendState>,
    blend_constants: [f32; 4],
    depth_bias: DepthBiasParams,
    rasterizer_state: RasterizerState,
    instance_count: u32,
    first_instance: u32,
    instance_id_offset: u32,
    xfb_config: Option<Arc<XfbConfig>>,
    xfb_buffers: Vec<XfbBufferTarget>,
    kind: WorkerDrawKind,
}

type WorkerDrawReply = Result<
    (
        Vec<Vec<u8>>,
        Option<Vec<u8>>,
        Option<Vec<u8>>,
        Vec<(u32, Vec<u8>)>,
        Vec<(u32, Vec<u8>)>,
        Vec<(u8, Vec<u8>)>,
    ),
    VkBackendError,
>;

enum WorkerMsg {
    QueryDeviceCaps {
        target: ActiveSessionKey,
        reply: SyncSender<Result<ShaderDeviceCaps, VkBackendError>>,
    },
    Clear {
        target: ActiveSessionKey,
        clear_color: Maxwell3dClearColor,
        initial_rt_pixels: Option<Vec<u8>>,
        clear_rect: Option<Maxwell3dScissor>,
        reply: SyncSender<Result<Vec<u8>, VkBackendError>>,
    },
    Draw {
        req: Box<WorkerDrawReq>,
        reply: SyncSender<WorkerDrawReply>,
    },
    RdcCapture(Arc<RdcCapture>, RdcCaptureStep),
    QueryResidentSurfaces {
        reply: SyncSender<Result<Arc<[ResidentSurfaceSnapshot]>, VkBackendError>>,
    },
    ResidentClear {
        target: ActiveSessionKey,
        color: Option<Box<WorkerResidentClearColorReq>>,
        zeta: Option<Box<WorkerResidentClearZetaReq>>,
        force_flush: bool,
        reply: SyncSender<Result<ResidentClearResult, VkBackendError>>,
    },
    ResidentDraw {
        req: Box<WorkerResidentDrawReq>,
        force_flush: bool,
        reply: SyncSender<Result<ResidentDrawOutput, VkBackendError>>,
    },
    ResidentBlit2d {
        req: Box<WorkerResidentBlit2dReq>,
        reply: SyncSender<Result<Option<ResidentBlit2dResult>, VkBackendError>>,
    },
    ResidentClearAsync {
        target: ActiveSessionKey,
        color: Option<Box<WorkerResidentClearColorReq>>,
        zeta: Option<Box<WorkerResidentClearZetaReq>>,
    },
    ResidentDrawAsync {
        req: Box<WorkerResidentDrawReq>,
    },
    ResidentBlit2dAsync {
        req: Box<WorkerResidentBlit2dReq>,
    },
    ResidentCompute {
        target: ActiveSessionKey,
        req: Box<ResidentComputeReq>,
        reply: SyncSender<Result<ResidentComputeOutput, VkBackendError>>,
    },
    ResidentComputeAsync {
        target: ActiveSessionKey,
        req: Box<ResidentComputeReq>,
    },
    PreloadTexturesAsync {
        target: ActiveSessionKey,
        textures: Vec<DecodedTexture2d>,
        evict_content_ids: Vec<u64>,
        clear_heap_bindings: bool,
    },
    /// Guest 3D engine synchronization barrier (`WAIT_FOR_IDLE` / `FRAGMENT_BARRIER` /
    /// `TILED_CACHE_BARRIER`) — closes any active render pass so subsequent draws see writes.
    GraphicsBarrier,
    FlushPendingBatch {
        reply: SyncSender<Result<(), VkBackendError>>,
    },
    ReadbackDirtySurfaces {
        phys_ranges: Option<Vec<(u64, u64)>>,
        reply: SyncSender<Result<Vec<DirtySurfaceReadback>, VkBackendError>>,
    },
    ReadbackDirtySsbos {
        content_ids: Option<Vec<u64>>,
        reply: SyncSender<Result<Vec<SsboReadback>, VkBackendError>>,
    },
    CheckProducerGen {
        image_id: u64,
        reply: SyncSender<Option<u64>>,
    },
    MarkSurfaceClean {
        image_id: u64,
        expected_producer_gen: u64,
        fresh_page_stamps: Arc<[(PageIndex, ContentEpoch)]>,
        fresh_region_write_epoch: Option<u64>,
        reply: SyncSender<u64>,
    },
    ReadbackResidentSurface {
        key: ResidentSurfaceKey,
        reply: SyncSender<Result<Option<ResidentSurfaceReadbackBytes>, VkBackendError>>,
    },
    ReadbackResidentRgba8 {
        phys_ranges: Vec<(u64, u64)>,
        width: u32,
        height: u32,
        crop: Option<[u32; 4]>,
        flip_v: bool,
        force_opaque_alpha: bool,
        reply: SyncSender<Result<Option<PresentPixels>, VkBackendError>>,
    },
    EvictResidentSurfaces {
        keys: Vec<ResidentSurfaceKey>,
        reply: SyncSender<u64>,
    },
    TryPresentResident {
        phys_ranges: Vec<(u64, u64)>,
        width: u32,
        height: u32,
        crop: Option<[u32; 4]>,
        flip_v: bool,
        reply: SyncSender<Result<bool, VkBackendError>>,
    },
    PresentRgba8Fallback {
        src_rgba: Vec<u8>,
        src_w: u32,
        src_h: u32,
        flip_v: bool,
        reply: SyncSender<Result<(), VkBackendError>>,
    },
    SetWindowDisplay {
        display: DisplayConfig,
        reply: SyncSender<Result<(), VkBackendError>>,
    },
    CaptureWindowScreenshot {
        reply: SyncSender<Result<PresentedScreenshot, VkBackendError>>,
    },
    /// Signals end of a GPFIFO submit that wrote a history-predicted SSBO so the worker submits
    /// one eager DMA copy and arms asynchronous early landing on fence retirement.
    EndSubmitEagerLand,
    Batch(Vec<WorkerMsg>),
    Shutdown {
        reply: SyncSender<Result<ValidationReport, VkBackendError>>,
    },
}

fn map_worker_storage_images(
    storage_images: &[WorkerStorageImage],
) -> Vec<Maxwell3dStorageImageInput<'_>> {
    storage_images
        .iter()
        .map(|si| Maxwell3dStorageImageInput {
            stage: si.stage,
            descriptor_binding: si.binding,
            target: si.target,
            vk_format: si.vk_format,
            width: si.width,
            height: si.height,
            depth: si.depth,
            array_layers: si.array_layers,
            writable: si.writable,
            pixels: si.pixels.as_slice(),
        })
        .collect()
}

const MAX_RECYCLED_DRAW_REQS: usize = 256;
const DRAW_REQ_BATCH_XFER: usize = 32;
const MAX_RECYCLED_COMPUTE_REQS: usize = 128;
const COMPUTE_REQ_BATCH_XFER: usize = 16;
const MAX_RECYCLED_CBUF_ARCS: usize = 512;
const MAX_RECYCLED_CBUF_LEN: usize = 65_536;
const MAX_LOCAL_CBUF_ARCS_PER_LEN: usize = 64;
const MAX_LOCAL_CBUF_ARCS_TOTAL: usize = 512;
const MAX_RECYCLED_PREAMBLE_ARCS: usize = 64;

type DrawReqPool = Arc<Mutex<Vec<Box<WorkerResidentDrawReq>>>>;
type ComputeReqPool = Arc<Mutex<Vec<Box<ResidentComputeReq>>>>;
type CbufArcPool = Arc<Mutex<Vec<Arc<[u8]>>>>;
type PreambleArcPool = Arc<Mutex<Vec<Arc<CachedDrawPreamblePayload>>>>;

fn reset_compute_req_for_pool(req: &mut ResidentComputeReq, local_cbuf_arcs: &mut Vec<Arc<[u8]>>) {
    for (_, ubo) in req.ubos.drain(..) {
        if let ResidentComputeUbo::Inline(CbufData::Shared(mut arc)) = ubo
            && arc.len() <= MAX_RECYCLED_CBUF_LEN
            && local_cbuf_arcs.len() < MAX_RECYCLED_CBUF_ARCS
            && Arc::get_mut(&mut arc).is_some()
        {
            local_cbuf_arcs.push(arc);
        }
    }
    req.ssbos.clear();
    req.ssbo_updates.clear();
    req.shared_ssbos.clear();
    req.storage_images.clear();
    req.sampled_textures.clear();
    req.evict_texture_content_ids.clear();
    req.eager_readback_ids.clear();
}

fn flush_recycled_cbuf_arcs(pool: &CbufArcPool, local: &mut Vec<Arc<[u8]>>) {
    if local.is_empty() {
        return;
    }
    if let Ok(mut guard) = pool.lock() {
        let avail = MAX_RECYCLED_CBUF_ARCS.saturating_sub(guard.len());
        let take = local.len().min(avail);
        guard.extend(local.drain(..take));
    }
    local.clear();
}

fn flush_recycled_preambles(
    pool: &PreambleArcPool,
    local: &mut Vec<Arc<CachedDrawPreamblePayload>>,
) {
    if local.is_empty() {
        return;
    }
    if let Ok(mut guard) = pool.lock() {
        let avail = MAX_RECYCLED_PREAMBLE_ARCS.saturating_sub(guard.len());
        let take = local.len().min(avail);
        guard.extend(local.drain(..take));
    }
    local.clear();
}

#[expect(clippy::vec_box, reason = "the boxes themselves are recycled")]
fn flush_recycled_compute_reqs(pool: &ComputeReqPool, local: &mut Vec<Box<ResidentComputeReq>>) {
    if local.is_empty() {
        return;
    }
    if let Ok(mut guard) = pool.lock() {
        let avail = MAX_RECYCLED_COMPUTE_REQS.saturating_sub(guard.len());
        let take = local.len().min(avail);
        guard.extend(local.drain(..take));
    }
    local.clear();
}

fn reset_draw_req_for_pool(
    req: &mut WorkerResidentDrawReq,
    local_cbuf_arcs: &mut Vec<Arc<[u8]>>,
    local_preambles: &mut Vec<Arc<CachedDrawPreamblePayload>>,
) {
    req.target.format_len = 0;
    req.heap = None;
    if let Some(mut arc) = req.cached_preamble.take()
        && local_preambles.len() < MAX_RECYCLED_PREAMBLE_ARCS
        && let Some(p) = Arc::get_mut(&mut arc)
    {
        p.vs_key = None;
        p.fs_key = None;
        p.vs_bytecode = empty_bytes_arc();
        p.fs_bytecode = empty_bytes_arc();
        p.vertex_layout.streams.clear();
        p.vertex_layout.attributes.clear();
        p.blend_states.clear();
        local_preambles.push(arc);
    }
    req.cached_rt_zeta = None;
    req.rts.clear();
    req.zeta = None;
    req.resident_textures.clear();
    req.normal_tex_banks = [None, None];
    req.normal_textures.clear();
    req.evict_texture_content_ids.clear();
    req.tcs_bytecode = None;
    req.tes_bytecode = None;
    req.gs_bytecode = None;
    req.vs_pretranslated = None;
    req.fs_pretranslated = None;
    req.vertex_layout.streams.clear();
    req.vertex_layout.attributes.clear();
    req.vertex_buffers.clear();
    req.resident_vbs.clear();
    req.resident_ib = None;
    req.cached_max_index = None;
    for (_, _, data) in req.cbufs.drain(..) {
        if let CbufData::Shared(mut arc) = data
            && arc.len() <= MAX_RECYCLED_CBUF_LEN
            && local_cbuf_arcs.len() < MAX_RECYCLED_CBUF_ARCS
            && Arc::get_mut(&mut arc).is_some()
        {
            local_cbuf_arcs.push(arc);
        }
    }
    req.cbuf_ids.clear();
    req.resident_ubos.clear();
    req.ssbos.clear();
    req.ssbo_updates.clear();
    req.shared_ssbo_groups.clear();
    req.storage_images.clear();
    req.xfb_config = None;
    req.xfb_buffers.clear();
    req.resident_storage_images.clear();
    req.blend_states.clear();
}

#[expect(clippy::vec_box, reason = "the boxes themselves are recycled")]
fn flush_recycled_draw_reqs(pool: &DrawReqPool, local: &mut Vec<Box<WorkerResidentDrawReq>>) {
    if local.is_empty() {
        return;
    }
    if let Ok(mut guard) = pool.lock() {
        let avail = MAX_RECYCLED_DRAW_REQS.saturating_sub(guard.len());
        let take = local.len().min(avail);
        guard.extend(local.drain(..take));
    }
    local.clear();
}

struct WorkerState {
    /// The capture `RenderDoc` is recording, so the end of the session still closes it.
    recording: Option<Arc<RdcCapture>>,
    config: VkMaxwell3dSinkConfig,
    #[cfg(test)]
    allow_d24_unorm_s8: bool,
    session: Option<Maxwell3dVkSession>,
    depth_reconfigures: Arc<AtomicU64>,
    d24_emulated_via_d32_count: Arc<AtomicU64>,
    d24_emulated_via_d32: Arc<AtomicBool>,
    dual_src_blend_supported: Arc<AtomicBool>,
    demote_supported: Arc<AtomicBool>,
    storage_image_extended_formats_supported: Arc<AtomicBool>,
    /// `DEVICE_LOCAL` heap bytes of the live device (`0` until the worker opens it); sizes the
    /// decoded-texture cache the same way the worker sizes its resident textures.
    device_local_bytes: Arc<AtomicU64>,
    depth_fallback_logs: Arc<Mutex<Vec<String>>>,
    pipelines_evicted: Arc<AtomicU64>,
    pipeline_cache_loaded: Arc<AtomicU64>,
    pipeline_cache_rebuilt: Arc<AtomicU64>,
    pipeline_cache_saved: Arc<AtomicU64>,
    pipeline_cache_save_errors: Arc<AtomicU64>,
    last_pipeline_cache_save_error: Arc<Mutex<Option<String>>>,
    ssbo_conservative_dirty_bytes: Arc<AtomicU64>,
    oob_vertex_index_draws: Arc<AtomicU64>,
    synced_device_caps: Arc<Mutex<Option<ShaderDeviceCaps>>>,
    synced_compute_limits: Arc<Mutex<Option<crate::kepler_compute_sink::ComputeDeviceLimits>>>,
    resident_batch_flushes: Arc<AtomicU64>,
    mirror_epoch: Arc<AtomicU64>,
    topology_epoch: Arc<AtomicU64>,
    land_epoch: Arc<AtomicU64>,
    dirty_surfaces: Arc<DirtySurfaceIndex>,
    dirty_ssbos: Arc<DirtySsboIndex>,
    early_ssbo_lander: Arc<Mutex<Option<Arc<EarlySsboLandCallback>>>>,
    has_early_ssbo_lander: Arc<AtomicBool>,
    swapchain_stats: Arc<Mutex<SwapchainPresentStats>>,
    perf: Arc<Vk3dPerfAtomics>,
    async_error: Arc<Mutex<Option<String>>>,
    draw_req_pool: DrawReqPool,
    #[expect(clippy::vec_box, reason = "the boxes themselves are recycled")]
    local_recycled_reqs: Vec<Box<WorkerResidentDrawReq>>,
    compute_req_pool: ComputeReqPool,
    #[expect(clippy::vec_box, reason = "the boxes themselves are recycled")]
    local_recycled_compute_reqs: Vec<Box<ResidentComputeReq>>,
    cbuf_arc_pool: CbufArcPool,
    local_recycled_cbuf_arcs: Vec<Arc<[u8]>>,
    preamble_arc_pool: PreambleArcPool,
    local_recycled_preambles: Vec<Arc<CachedDrawPreamblePayload>>,
    pending_async: Arc<PendingAsyncMsgs>,
    /// Fast local flag set when a compute dispatch records a history-predicted dirty SSBO so we
    /// flush the eager DMA copy at compute->graphics phase boundaries or before blocking on `rx`.
    has_eager_ssbo_pending: bool,
    /// Armed at `EndSubmitEagerLand` so completed eager SSBO copies early-land at submit end
    /// rather than ping-ponging `HostMemory` protections mid-submit.
    eager_land_armed: bool,
}

fn session_needs_recreate_for_samples(
    current: Maxwell3dSampleCount,
    target: Maxwell3dSampleCount,
) -> bool {
    current != target
}

fn should_publish_resident_snapshot(
    is_err: bool,
    session_recreated: bool,
    before_rev: Option<u64>,
    after_rev: Option<u64>,
) -> bool {
    is_err || session_recreated || after_rev != before_rev
}

fn make_tex(tex: &DecodedTexture2d) -> (ShaderStage, u32, Maxwell3dTextureUpload<'_>, u64) {
    (
        tex.stage,
        tex.slot,
        Maxwell3dTextureUpload {
            vk_format: tex.vk_format,
            is_bc: tex.is_bc,
            aspect: tex.aspect,
            target: tex.target,
            width: tex.width,
            height: tex.height,
            depth: tex.depth,
            array_layers: tex.array_layers,
            mip_levels: tex.mip_levels,
            swizzle: tex.swizzle,
            mip_regions: tex.mip_regions.clone(),
            data: &tex.pixels,
            astc_gpu_block_dims: tex.astc_gpu_block_dims,
            sampler: tex.sampler,
            is_texel_buffer: tex.is_texel_buffer,
        },
        tex.content_id,
    )
}

impl WorkerState {
    fn save_pipeline_cache_if_configured(&self) {
        let (Some(path), Some(session)) = (
            self.config.pipeline_cache_path.as_deref(),
            self.session.as_ref(),
        ) else {
            return;
        };
        let res = session.pipeline_cache_identity().and_then(|identity| {
            let bytes = session.export_pipeline_cache_bytes()?;
            if bytes.is_empty() {
                return Ok(false);
            }
            save_pipeline_cache_to_disk(path, &identity, &bytes)?;
            Ok(true)
        });
        match res {
            Ok(true) => {
                self.pipeline_cache_saved.fetch_add(1, Ordering::Relaxed);
            }
            Ok(false) => {}
            Err(err) => {
                self.pipeline_cache_save_errors
                    .fetch_add(1, Ordering::Relaxed);
                *self
                    .last_pipeline_cache_save_error
                    .lock()
                    .unwrap_or_else(PoisonError::into_inner) = Some(err.to_string());
            }
        }
    }

    fn sync_depth_diagnostics(&self, emulated_d24_override: Option<bool>) {
        let Some(session) = self.session.as_ref() else {
            return;
        };
        self.depth_reconfigures
            .store(session.depth_reconfigure_count(), Ordering::Relaxed);
        self.d24_emulated_via_d32_count
            .store(session.d24_emulated_via_d32_count(), Ordering::Relaxed);
        if let Some(is_emu) = emulated_d24_override {
            self.d24_emulated_via_d32.store(is_emu, Ordering::Relaxed);
        }
        let session_logs = session.depth_fallback_logs();
        if !session_logs.is_empty() {
            let mut logs = self
                .depth_fallback_logs
                .lock()
                .unwrap_or_else(PoisonError::into_inner);
            merge_depth_fallback_logs(&mut logs, session_logs);
        }
    }

    fn ensure_session(
        &mut self,
        target: &ActiveSessionKey,
    ) -> Result<&mut Maxwell3dVkSession, VkBackendError> {
        self.ensure_session_inner(target, true)
    }

    fn ensure_session_resident(
        &mut self,
        target: &ActiveSessionKey,
    ) -> Result<&mut Maxwell3dVkSession, VkBackendError> {
        self.ensure_session_inner(target, false)
    }

    fn ensure_session_inner(
        &mut self,
        target: &ActiveSessionKey,
        reconfigure: bool,
    ) -> Result<&mut Maxwell3dVkSession, VkBackendError> {
        let first_fmt = *target
            .formats_slice()
            .first()
            .ok_or(VkBackendError::RecorderStateViolation("invalid_mrt_count"))?;
        if self.session.as_ref().is_some_and(|s| {
            session_needs_recreate_for_samples(s.sample_count(), target.sample_count)
        }) {
            self.save_pipeline_cache_if_configured();
            if let Some(old) = self.session.take() {
                let _ = old.finish()?;
            }
            self.mirror_epoch.fetch_add(1, Ordering::Release);
            self.topology_epoch.fetch_add(1, Ordering::Release);
            self.land_epoch.fetch_add(1, Ordering::Release);
            self.publish_dirty_surfaces();
        }
        if self.config.resolution_scale != ResolutionScale::Native {
            return Err(VkBackendError::UnsupportedPacket(
                "maxwell3d_sink_scaled_raw_transfer_unsupported",
            ));
        }
        if self.session.is_none() {
            let vk_cfg = VkHeadlessConfig {
                require_validation: self.config.validation,
                extra_instance_extensions: Vec::new(),
                extra_device_extensions: Vec::new(),
                device_name_filter: self.config.device_name_filter.clone(),
            };
            let ctx = if let Some(wp) = self.config.window_present.as_ref() {
                VkHeadlessContext::new_for_external_win32_hwnd(&vk_cfg, wp.hwnd)?
            } else {
                #[cfg(test)]
                {
                    VkHeadlessContext::new_with_d24_unorm_s8(&vk_cfg, self.allow_d24_unorm_s8)?
                }
                #[cfg(not(test))]
                {
                    VkHeadlessContext::new(&vk_cfg)?
                }
            };
            let mut session_cfg = Maxwell3dSessionConfig::from_policy_set_rt(
                target.width,
                target.height,
                first_fmt,
                &self.config.policies,
            )
            .with_resolution_scale(self.config.resolution_scale);
            if let Some(path) = self.config.pipeline_cache_path.as_deref() {
                let identity = PipelineCacheIdentity::from_context(&ctx)?;
                let (blob, diag) = load_pipeline_cache_from_disk(path, &identity);
                if blob.is_some() {
                    self.pipeline_cache_loaded.fetch_add(1, Ordering::Relaxed);
                } else if diag.is_some() {
                    self.pipeline_cache_rebuilt.fetch_add(1, Ordering::Relaxed);
                }
                session_cfg.initial_pipeline_cache = blob;
            }
            // Resident mode uses `depth_target` only as an unused dummy attachment when ZETA is
            // unbound, so keep it on native D32S8 rather than triggering D24 emulation on dummy creation.
            session_cfg.depth_format = if reconfigure {
                target
                    .depth_format
                    .unwrap_or(MaxwellDepthFormat::D32SfloatS8Uint)
            } else {
                MaxwellDepthFormat::D32SfloatS8Uint
            };
            session_cfg.sample_count = target.sample_count;
            session_cfg.residency_mode = self.config.residency_mode;
            session_cfg.use_general_resident_layout = self.config.residency_mode
                == GpuResidencyMode::Resident
                && self.config.policies.feedback_barrier_mode() == FeedbackBarrierMode::General;
            session_cfg.shader_builds = Arc::clone(&self.config.shader_builds);
            session_cfg.gpu_profile = self.config.gpu_profile.clone();
            let mut session = Maxwell3dVkSession::new(ctx, &session_cfg)?;
            session.set_perf_atomics(Arc::clone(&self.perf));
            if let Some(wp) = self.config.window_present.as_ref() {
                session.attach_window_swapchain(wp.hwnd, wp.display)?;
            }
            *self
                .synced_device_caps
                .lock()
                .unwrap_or_else(PoisonError::into_inner) =
                Some(session.device_limits().to_shader_device_caps());
            *self
                .synced_compute_limits
                .lock()
                .unwrap_or_else(PoisonError::into_inner) = Some(session.compute_device_limits());
            self.dual_src_blend_supported
                .store(session.device_limits().dual_src_blend, Ordering::Release);
            self.demote_supported.store(
                session.device_limits().shader_demote_to_helper_invocation,
                Ordering::Release,
            );
            self.storage_image_extended_formats_supported.store(
                session.device_limits().storage_image_extended_formats,
                Ordering::Release,
            );
            self.device_local_bytes
                .store(session.device_local_bytes(), Ordering::Release);
            self.session = Some(session);
            self.sync_swapchain_stats();
        }
        if reconfigure {
            let emulated_d24 = {
                let session =
                    self.session
                        .as_mut()
                        .ok_or(VkBackendError::RecorderStateViolation(
                            "missing_active_vk_session",
                        ))?;
                session.reconfigure_targets(
                    target.width,
                    target.height,
                    target.formats_slice(),
                    target.depth_format,
                )?;
                session.is_d24_emulated_via_d32()
            };
            self.sync_depth_diagnostics(Some(emulated_d24));
        }
        self.session
            .as_mut()
            .ok_or(VkBackendError::RecorderStateViolation(
                "missing_active_vk_session",
            ))
    }

    fn handle_clear(
        &mut self,
        target: &ActiveSessionKey,
        clear_color: Maxwell3dClearColor,
        initial_rt_pixels: Option<&[u8]>,
        clear_rect: Option<Maxwell3dScissor>,
    ) -> Result<Vec<u8>, VkBackendError> {
        let session = self.ensure_session(target)?;
        if let (Some(pixels), Some(rect)) = (initial_rt_pixels, clear_rect) {
            session.upload_color_target_raw(pixels)?;
            session.clear_color_rect_typed(clear_color, rect)?;
        } else {
            session.clear_target_typed(Some(clear_color), None)?;
        }
        session.readback_color_raw()
    }

    fn handle_draw(&mut self, req: &mut WorkerDrawReq) -> WorkerDrawReply {
        let readback_rt_bufs = std::mem::take(&mut req.readback_rt_bufs);
        let readback_depth_buf = req.readback_depth_buf.take();
        let readback_stencil_buf = req.readback_stencil_buf.take();
        let session = self.ensure_session(&req.target)?;
        let draw_depth_format = req
            .target
            .depth_format
            .unwrap_or(MaxwellDepthFormat::D32SfloatS8Uint);
        let textures: Vec<(ShaderStage, u32, Maxwell3dTextureUpload<'_>, u64)> = req
            .textures_2d
            .iter()
            .map(|tex| {
                (
                    tex.stage,
                    tex.slot,
                    Maxwell3dTextureUpload {
                        vk_format: tex.vk_format,
                        is_bc: tex.is_bc,
                        aspect: tex.aspect,
                        target: tex.target,
                        width: tex.width,
                        height: tex.height,
                        depth: tex.depth,
                        array_layers: tex.array_layers,
                        mip_levels: tex.mip_levels,
                        swizzle: tex.swizzle,
                        mip_regions: tex.mip_regions.clone(),
                        data: &tex.pixels,
                        astc_gpu_block_dims: tex.astc_gpu_block_dims,
                        sampler: tex.sampler,
                        is_texel_buffer: tex.is_texel_buffer,
                    },
                    tex.content_id,
                )
            })
            .collect();
        let cbuf_refs: Vec<(ShaderStage, u32, &[u8])> = req
            .cbufs
            .iter()
            .map(|(st, slot, bytes)| (*st, *slot, bytes.as_ref()))
            .collect();
        let vb_refs: Vec<(u32, &[u8])> = req
            .vertex_buffers
            .iter()
            .map(|(binding, bytes)| (*binding, bytes.as_slice()))
            .collect();
        let blend0 = req.blend_states.first().copied().unwrap_or_default();
        let extra_blends = req.blend_states.get(1..).unwrap_or(&[]);
        let desc = Maxwell3dDrawDesc {
            vs_bytecode: &req.vs_bytecode,
            gs_bytecode: req.gs_bytecode.as_deref(),
            fs_bytecode: &req.fs_bytecode,
            topology: req.topology,
            vertex_layout: &req.vertex_layout,
            vertex_buffers: &vb_refs,
            cbufs: &cbuf_refs,
            viewport: req.viewport,
            scissor: req.scissor,
            depth_state: req.depth_state,
            stencil_state: req.stencil_state,
            blend_state: blend0,
            rasterizer_state: req.rasterizer_state,
        };
        let ssbo_refs: Vec<(ShaderStage, u32, &[u8])> = req
            .ssbos
            .iter()
            .map(|(stage, binding, bytes)| (*stage, *binding, &bytes[..]))
            .collect();
        session.resident_ssbos.note_draw_contents(
            req.ssbos
                .iter()
                .filter(|(_, _, bytes)| bytes.content_id != 0)
                .map(|(_, _, bytes)| (bytes.as_ptr() as usize, bytes.len(), bytes.content_id)),
        );
        let shared_ssbo_refs = map_worker_shared_ssbos(&req.shared_ssbo_groups);
        let si_refs = map_worker_storage_images(&req.storage_images);
        let tess = worker_tess_stages(req.tcs_bytecode.as_deref(), req.tes_bytecode.as_deref());
        let heap_resident = req
            .heap
            .as_mut()
            .map_or_else(Vec::new, |h| std::mem::take(&mut h.resident));
        let kind = worker_draw_kind_to_draw_kind(req);
        let heap_textures = heap_texture_uploads(req.heap.as_ref());
        let heap = req.heap.as_ref().map(|h| HeapDrawInput {
            textures: &heap_textures,
            resident_bindings: heap_resident,
            cleared_tics: &h.cleared_tics,
            samplers: &h.samplers,
            resident_only: h.resident_only,
        });
        session.set_blend_constants(req.blend_constants);
        session.set_depth_bias(req.depth_bias);
        let out = crate::maxwell_3d::with_pretranslated_draw_stages(
            req.vs_pretranslated.clone(),
            req.fs_pretranslated.clone(),
            || {
                session.execute_draw_fused(FusedDrawRequest {
                    initial_rt_pixels: &req.initial_rt_pixels,
                    depth_format: draw_depth_format,
                    initial_depth: req.initial_depth_d32.as_deref(),
                    depth_u24_high_byte_zeroed: true,
                    initial_stencil: req.initial_stencil_u8.as_deref(),
                    textures: &textures,
                    heap,
                    desc: &desc,
                    tessellation: tess,
                    extra_blend_states: extra_blends,
                    ssbos: &ssbo_refs,
                    shared_ssbos: &shared_ssbo_refs,
                    storage_images: &si_refs,
                    kind,
                    readback_color_count: usize::from(req.target.format_len),
                    readback_depth: req.readback_depth,
                    readback_stencil: req.readback_stencil,
                    readback_rt_bufs,
                    readback_depth_buf,
                    readback_stencil_buf,
                    xfb_config: req.xfb_config.clone(),
                    xfb_buffers: &req.xfb_buffers,
                })
            },
        )?;
        let evicted = session.pipelines_evicted();
        let ssbo_dirty = session.ssbo_conservative_dirty_bytes();
        let oob_draws = session.oob_vertex_index_draws();
        // Wave 22B [D1]: sync any post-draw depth fallback logs (e.g. mandated_early_z x D24).
        let session_logs = session.depth_fallback_logs().to_vec();
        self.pipelines_evicted.store(evicted, Ordering::Relaxed);
        self.ssbo_conservative_dirty_bytes
            .store(ssbo_dirty, Ordering::Relaxed);
        self.oob_vertex_index_draws
            .store(oob_draws, Ordering::Relaxed);
        if !session_logs.is_empty() {
            let mut logs = self
                .depth_fallback_logs
                .lock()
                .unwrap_or_else(PoisonError::into_inner);
            merge_depth_fallback_logs(&mut logs, &session_logs);
        }
        Ok((
            out.color_raw,
            out.depth,
            out.stencil,
            out.ssbo_readbacks,
            out.storage_image_readbacks,
            out.xfb_readbacks,
        ))
    }

    fn handle_rdc_capture(&mut self, capture: &Arc<RdcCapture>, step: RdcCaptureStep) {
        if let Some(session) = self.session.as_mut() {
            let _ = session.flush_pending_batch();
        }
        // Without a session there is no device to capture yet: the step stays due.
        let Some(instance) = self
            .session
            .as_ref()
            .and_then(Maxwell3dVkSession::vk_instance)
        else {
            return;
        };
        let api = RenderDocApi::find();
        match step {
            RdcCaptureStep::Start => match api.and_then(|api| api.start(instance)) {
                Ok(()) => {
                    capture.started();
                    self.recording = Some(Arc::clone(capture));
                }
                Err(reason) => capture.finished(Err(reason)),
            },
            RdcCaptureStep::End => {
                capture.finished(api.and_then(|api| api.end(instance)));
                self.recording = None;
            }
        }
    }

    fn close_rdc_capture(&mut self) {
        if let Some(capture) = self.recording.take()
            && capture.is_recording()
        {
            self.handle_rdc_capture(&capture, RdcCaptureStep::End);
        }
    }

    fn handle_resident_clear(
        &mut self,
        target: &ActiveSessionKey,
        color: Option<&WorkerResidentClearColorReq>,
        zeta: Option<&WorkerResidentClearZetaReq>,
        force_flush: bool,
    ) -> Result<ResidentClearResult, VkBackendError> {
        let session = self.ensure_session_resident(target)?;
        let c_arg = color.map(|c| ResidentClearColorReq {
            key: c.key.clone(),
            vk_format: c.vk_format,
            rt_format: c.rt_format,
            clear_color: c.clear_color,
            initial_pixels: c.initial_pixels.as_deref(),
            clear_rect: c.clear_rect,
            packing_meta: c.packing_meta.clone(),
            region_write_epoch: c.region_write_epoch,
            page_stamps: c.page_stamps.clone(),
        });
        let z_arg = zeta.map(|z| ResidentClearZetaReq {
            key: z.key.clone(),
            depth_format: z.depth_format,
            clear_depth: z.clear_depth,
            clear_stencil: z.clear_stencil,
            initial_depth: z.initial_depth.as_deref(),
            initial_stencil: z.initial_stencil.as_deref(),
            clear_rect: z.clear_rect,
            packing_meta: z.packing_meta.clone(),
            region_write_epoch: z.region_write_epoch,
            page_stamps: z.page_stamps.clone(),
        });
        let (cid, zid, dirty_count) =
            session.resident_clear_surface(c_arg.as_ref(), z_arg.as_ref(), force_flush)?;
        let emulated_d24 = zeta.map(|z| {
            z.depth_format == MaxwellDepthFormat::D24UnormS8Uint
                && !session.device_limits().d24_unorm_s8_supported
        });
        self.sync_depth_diagnostics(emulated_d24);
        Ok((cid, zid, dirty_count))
    }

    fn recycle_draw_req_local(&mut self, mut req: Box<WorkerResidentDrawReq>, flush_now: bool) {
        reset_draw_req_for_pool(
            &mut req,
            &mut self.local_recycled_cbuf_arcs,
            &mut self.local_recycled_preambles,
        );
        self.local_recycled_reqs.push(req);
        if flush_now || self.local_recycled_reqs.len() >= DRAW_REQ_BATCH_XFER {
            flush_recycled_draw_reqs(&self.draw_req_pool, &mut self.local_recycled_reqs);
            flush_recycled_cbuf_arcs(&self.cbuf_arc_pool, &mut self.local_recycled_cbuf_arcs);
            flush_recycled_preambles(&self.preamble_arc_pool, &mut self.local_recycled_preambles);
        }
    }

    fn recycle_compute_req_local(&mut self, mut req: Box<ResidentComputeReq>, flush_now: bool) {
        reset_compute_req_for_pool(&mut req, &mut self.local_recycled_cbuf_arcs);
        self.local_recycled_compute_reqs.push(req);
        if flush_now || self.local_recycled_compute_reqs.len() >= COMPUTE_REQ_BATCH_XFER {
            flush_recycled_compute_reqs(
                &self.compute_req_pool,
                &mut self.local_recycled_compute_reqs,
            );
            flush_recycled_cbuf_arcs(&self.cbuf_arc_pool, &mut self.local_recycled_cbuf_arcs);
        }
    }

    #[expect(
        clippy::too_many_lines,
        reason = "builds the session request from one draw message"
    )]
    fn handle_resident_draw(
        &mut self,
        req: &mut WorkerResidentDrawReq,
        force_flush: bool,
    ) -> Result<ResidentDrawOutput, VkBackendError> {
        let session = self.ensure_session_resident(&req.target)?;
        let total_norm_tex = req
            .normal_tex_banks
            .iter()
            .flatten()
            .map(|b| b.len())
            .sum::<usize>()
            .saturating_add(req.normal_textures.len());
        let mut tex_iter = req
            .normal_tex_banks
            .iter()
            .flatten()
            .flat_map(|b| b.iter())
            .chain(req.normal_textures.iter());
        let tex_1: [(ShaderStage, u32, Maxwell3dTextureUpload<'_>, u64); 1];
        let tex_2: [(ShaderStage, u32, Maxwell3dTextureUpload<'_>, u64); 2];
        let tex_3: [(ShaderStage, u32, Maxwell3dTextureUpload<'_>, u64); 3];
        let tex_4: [(ShaderStage, u32, Maxwell3dTextureUpload<'_>, u64); 4];
        let tex_heap: Vec<(ShaderStage, u32, Maxwell3dTextureUpload<'_>, u64)>;
        let textures: &[(ShaderStage, u32, Maxwell3dTextureUpload<'_>, u64)] = match total_norm_tex
        {
            0 => &[],
            1 => {
                if let Some(t0) = tex_iter.next() {
                    tex_1 = [make_tex(t0)];
                    &tex_1
                } else {
                    &[]
                }
            }
            2 => {
                if let (Some(t0), Some(t1)) = (tex_iter.next(), tex_iter.next()) {
                    tex_2 = [make_tex(t0), make_tex(t1)];
                    &tex_2
                } else {
                    &[]
                }
            }
            3 => {
                if let (Some(t0), Some(t1), Some(t2)) =
                    (tex_iter.next(), tex_iter.next(), tex_iter.next())
                {
                    tex_3 = [make_tex(t0), make_tex(t1), make_tex(t2)];
                    &tex_3
                } else {
                    &[]
                }
            }
            4 => {
                if let (Some(t0), Some(t1), Some(t2), Some(t3)) = (
                    tex_iter.next(),
                    tex_iter.next(),
                    tex_iter.next(),
                    tex_iter.next(),
                ) {
                    tex_4 = [make_tex(t0), make_tex(t1), make_tex(t2), make_tex(t3)];
                    &tex_4
                } else {
                    &[]
                }
            }
            _ => {
                tex_heap = tex_iter.map(make_tex).collect();
                &tex_heap
            }
        };
        let mut cbuf_stack: [(ShaderStage, u32, &[u8]); 8] = [(ShaderStage::Vertex, 0, &[]); 8];
        let cbuf_heap: Vec<(ShaderStage, u32, &[u8])>;
        let cbuf_refs: &[(ShaderStage, u32, &[u8])] = if req.cbufs.len() <= 8 {
            let mut n = 0usize;
            for (st, slot, bytes) in &req.cbufs {
                if let Some(dst) = cbuf_stack.get_mut(n) {
                    *dst = (*st, *slot, bytes.as_slice());
                    n = n.saturating_add(1);
                }
            }
            cbuf_stack.get(..n).unwrap_or(&[])
        } else {
            cbuf_heap = req
                .cbufs
                .iter()
                .map(|(st, slot, bytes)| (*st, *slot, bytes.as_slice()))
                .collect();
            &cbuf_heap
        };
        let mut vb_stack: [(u32, &[u8]); 8] = [(0, &[]); 8];
        let vb_heap: Vec<(u32, &[u8])>;
        let vb_refs: &[(u32, &[u8])] = if req.vertex_buffers.is_empty() {
            &[]
        } else if req.vertex_buffers.len() <= 8 {
            let mut n = 0usize;
            for (binding, bytes) in &req.vertex_buffers {
                if let Some(dst) = vb_stack.get_mut(n) {
                    *dst = (*binding, bytes.as_slice());
                    n = n.saturating_add(1);
                }
            }
            vb_stack.get(..n).unwrap_or(&[])
        } else {
            vb_heap = req
                .vertex_buffers
                .iter()
                .map(|(binding, bytes)| (*binding, bytes.as_slice()))
                .collect();
            &vb_heap
        };
        let (
            vs_bytecode_ref,
            fs_bytecode_ref,
            vs_digest_val,
            fs_digest_val,
            vertex_layout_ref,
            blend_slice,
        ): DrawPreambleRefs<'_> = if let Some(ref p) = req.cached_preamble {
            (
                &p.vs_bytecode,
                &p.fs_bytecode,
                p.vs_digest,
                p.fs_digest,
                &p.vertex_layout,
                &p.blend_states,
            )
        } else {
            (
                &req.vs_bytecode,
                &req.fs_bytecode,
                req.vs_digest,
                req.fs_digest,
                &req.vertex_layout,
                &req.blend_states,
            )
        };
        let blend0 = blend_slice.first().copied().unwrap_or_default();
        let extra_blends = blend_slice.get(1..).unwrap_or(&[]);
        let desc = Maxwell3dDrawDesc {
            vs_bytecode: vs_bytecode_ref,
            gs_bytecode: req.gs_bytecode.as_deref(),
            fs_bytecode: fs_bytecode_ref,
            topology: req.topology,
            vertex_layout: vertex_layout_ref,
            vertex_buffers: vb_refs,
            cbufs: cbuf_refs,
            viewport: req.viewport,
            scissor: req.scissor,
            depth_state: req.depth_state,
            stencil_state: req.stencil_state,
            blend_state: blend0,
            rasterizer_state: req.rasterizer_state,
        };
        if req.resident_ubos.is_empty() {
            session.resident_ssbos.clear_resident_ubos();
        } else {
            session
                .resident_ssbos
                .note_resident_ubos(req.resident_ubos.iter().copied());
        }
        let ssbo_refs: Vec<(ShaderStage, u32, &[u8])> = if req.ssbos.is_empty() {
            Vec::new()
        } else {
            session
                .resident_ssbos
                .note_draw_contents(req.ssbos.iter().filter_map(|(_, _, slice)| match slice {
                    WorkerSsboSlice::Inline(bytes) if bytes.content_id != 0 => {
                        Some((bytes.as_ptr() as usize, bytes.len(), bytes.content_id))
                    }
                    _ => None,
                }));
            session
                .resident_ssbos
                .note_resident_bindings(req.ssbos.iter().filter_map(|(stage, binding, slice)| {
                    match slice {
                        WorkerSsboSlice::Resident {
                            content_id,
                            offset,
                            len,
                        } => Some((*stage, *binding, *content_id, *offset, *len)),
                        WorkerSsboSlice::Inline(_) => None,
                    }
                }));
            req.ssbos
                .iter()
                .filter_map(|(stage, binding, slice)| match slice {
                    WorkerSsboSlice::Inline(bytes) => Some((*stage, *binding, &bytes[..])),
                    WorkerSsboSlice::Resident { .. } => None,
                })
                .collect()
        };
        let shared_ssbo_refs = if req.shared_ssbo_groups.is_empty() {
            Vec::new()
        } else {
            map_worker_shared_ssbos(&req.shared_ssbo_groups)
        };
        let si_refs = if req.storage_images.is_empty() {
            Vec::new()
        } else {
            map_worker_storage_images(&req.storage_images)
        };
        let kind = make_draw_kind(
            &req.kind,
            req.instance_count,
            req.first_instance,
            req.instance_id_offset,
        );
        let req_rts: &[Option<ResidentRtAttachmentReq>] = req
            .cached_rt_zeta
            .as_deref()
            .map_or(req.rts.as_slice(), |c| c.rts.as_slice());
        let req_zeta: Option<&ResidentZetaAttachmentReq> = req
            .cached_rt_zeta
            .as_deref()
            .map_or(req.zeta.as_ref(), |c| c.zeta.as_ref());
        let zeta_depth_fmt = req_zeta.map(|z| z.depth_format);
        let heap_resident = req
            .heap
            .as_mut()
            .map_or_else(Vec::new, |h| std::mem::take(&mut h.resident));
        let heap_textures = heap_texture_uploads(req.heap.as_ref());
        let heap = req.heap.as_ref().map(|h| HeapDrawInput {
            textures: &heap_textures,
            resident_bindings: heap_resident,
            cleared_tics: &h.cleared_tics,
            samplers: &h.samplers,
            resident_only: h.resident_only,
        });
        session.set_blend_constants(req.blend_constants);
        session.set_depth_bias(req.depth_bias);
        let (vs_pre, fs_pre) = if let Some(ref p) = req.cached_preamble {
            (
                p.vs_key.as_ref().map(|k| (*k, Arc::clone(&p.vs_tr))),
                p.fs_key.as_ref().map(|k| (*k, Arc::clone(&p.fs_tr))),
            )
        } else {
            (req.vs_pretranslated.take(), req.fs_pretranslated.take())
        };
        let tess = worker_tess_stages(req.tcs_bytecode.as_deref(), req.tes_bytecode.as_deref());
        let out = crate::maxwell_3d::with_pretranslated_draw_stages(vs_pre, fs_pre, || {
            session.execute_resident_draw(
                &ResidentDrawRequest {
                    rts: req_rts,
                    zeta: req_zeta,
                    fallback_render_extent: (req.target.width.max(1), req.target.height.max(1)),
                    resident_textures: &req.resident_textures,
                    normal_textures: textures,
                    evict_texture_content_ids: &req.evict_texture_content_ids,
                    heap,
                    desc: &desc,
                    cbuf_ids: &req.cbuf_ids,
                    vs_digest: vs_digest_val,
                    fs_digest: fs_digest_val,
                    tessellation: tess,
                    extra_blend_states: extra_blends,
                    ssbos: &ssbo_refs,
                    ssbo_updates: &req.ssbo_updates,
                    shared_ssbos: &shared_ssbo_refs,
                    storage_images: &si_refs,
                    resident_storage_images: &req.resident_storage_images,
                    resident_vbs: &req.resident_vbs,
                    resident_ib: req.resident_ib,
                    cached_max_index: req.cached_max_index,
                    xfb_config: req.xfb_config.clone(),
                    xfb_buffers: &req.xfb_buffers,
                    kind,
                },
                force_flush,
            )
        })?;
        let pipelines_evicted = session.pipelines_evicted();
        let ssbo_dirty = session.ssbo_conservative_dirty_bytes();
        let oob_draws = session.oob_vertex_index_draws();
        let emulated_d24 = zeta_depth_fmt.is_some_and(|df| {
            df == MaxwellDepthFormat::D24UnormS8Uint
                && !session.device_limits().d24_unorm_s8_supported
        });
        self.pipelines_evicted
            .store(pipelines_evicted, Ordering::Relaxed);
        self.ssbo_conservative_dirty_bytes
            .store(ssbo_dirty, Ordering::Relaxed);
        self.oob_vertex_index_draws
            .store(oob_draws, Ordering::Relaxed);
        self.sync_depth_diagnostics(Some(emulated_d24));
        Ok(out)
    }

    fn handle_resident_blit_2d(
        &mut self,
        req: WorkerResidentBlit2dReq,
    ) -> Result<Option<ResidentBlit2dResult>, VkBackendError> {
        let session = self.ensure_session_resident(&req.target)?;
        session.resident_blit_2d(
            &ResidentBlit2dReq {
                src_key: req.src_key,
                src_vk_format: req.src_vk_format,
                initial_src: req.initial_src.as_deref(),
                src_packing_meta: req.src_packing_meta,
                src_region_write_epoch: req.src_region_write_epoch,
                src_page_stamps: req.src_page_stamps,
                dst_key: req.dst_key,
                dst_vk_format: req.dst_vk_format,
                initial_dst: req.initial_dst.as_deref(),
                dst_packing_meta: req.dst_packing_meta,
                dst_region_write_epoch: req.dst_region_write_epoch,
                dst_page_stamps: req.dst_page_stamps,
                src_offsets: req.src_offsets,
                dst_offsets: req.dst_offsets,
                filter: req.filter,
            },
            req.force_flush,
        )
    }

    fn current_snapshot_rev(&self) -> Option<u64> {
        self.session
            .as_ref()
            .map(|s| s.resident_surfaces().snapshot_revision())
    }

    fn current_topology_rev(&self) -> Option<u64> {
        self.session
            .as_ref()
            .map(|s| s.resident_surfaces().topology_revision())
    }

    fn finish_resident_op(
        &self,
        before_rev: Option<u64>,
        before_topo_rev: Option<u64>,
        before_epoch: u64,
        is_err: bool,
    ) {
        self.sync_resident_batch_flushes();
        let after_rev = self.current_snapshot_rev();
        let after_topo_rev = self.current_topology_rev();
        let session_recreated = self.mirror_epoch.load(Ordering::Relaxed) != before_epoch;
        if should_publish_resident_snapshot(
            is_err,
            session_recreated,
            before_topo_rev,
            after_topo_rev,
        ) {
            self.topology_epoch.fetch_add(1, Ordering::Release);
        }
        if should_publish_resident_snapshot(is_err, session_recreated, before_rev, after_rev) {
            self.mirror_epoch.fetch_add(1, Ordering::Release);
            self.publish_dirty_surfaces();
        }
    }

    fn sync_resident_batch_flushes(&self) {
        if let Some(ref s) = self.session {
            self.resident_batch_flushes
                .store(s.resident_batch_flushes(), Ordering::Relaxed);
        }
    }

    fn handle_mark_surface_clean(
        &mut self,
        image_id: u64,
        expected_producer_gen: u64,
        fresh_page_stamps: Arc<[(PageIndex, ContentEpoch)]>,
        fresh_region_write_epoch: Option<u64>,
    ) -> u64 {
        let dirty_count = if let Some(s) = self.session.as_mut() {
            // Single-thread submit/guest invariant: on StillDirtyMismatch the surface
            // stays `dirty_on_gpu` so subsequent reads/lands observe the newer gen.
            let _ = s.mark_resident_surface_clean(
                image_id,
                expected_producer_gen,
                fresh_page_stamps,
                fresh_region_write_epoch,
            );
            s.resident_dirty_surface_count()
        } else {
            0
        };
        self.mirror_epoch.fetch_add(1, Ordering::Release);
        self.land_epoch.fetch_add(1, Ordering::Release);
        self.publish_dirty_surfaces();
        dirty_count
    }

    fn sync_swapchain_stats(&self) {
        if let Some(stats) = self
            .session
            .as_ref()
            .and_then(Maxwell3dVkSession::swapchain_stats)
        {
            *self
                .swapchain_stats
                .lock()
                .unwrap_or_else(PoisonError::into_inner) = stats;
        }
    }

    fn handle_try_present_resident(
        &mut self,
        phys_ranges: &[(u64, u64)],
        width: u32,
        height: u32,
        crop: Option<[u32; 4]>,
        flip_v: bool,
    ) -> Result<bool, VkBackendError> {
        let Some(session) = self.session.as_mut() else {
            return Ok(false);
        };
        let res = session.try_present_resident(phys_ranges, width, height, crop, flip_v);
        self.sync_resident_batch_flushes();
        self.sync_swapchain_stats();
        res
    }

    fn handle_present_rgba8_fallback(
        &mut self,
        src_rgba: &[u8],
        src_w: u32,
        src_h: u32,
        flip_v: bool,
    ) -> Result<(), VkBackendError> {
        if self.session.is_none() {
            let init_target = ActiveSessionKey::single(
                src_w.max(1),
                src_h.max(1),
                MaxwellRtFormat::A8B8G8R8Unorm,
                None,
                Maxwell3dSampleCount::S1,
            );
            let _ = self.ensure_session(&init_target)?;
        }
        let session = self
            .session
            .as_mut()
            .ok_or(VkBackendError::RecorderStateViolation(
                "missing_active_vk_session",
            ))?;
        let res = session.present_rgba8_fallback(src_rgba, src_w, src_h, flip_v);
        self.sync_swapchain_stats();
        res
    }

    fn handle_capture_window_screenshot(&mut self) -> Result<PresentedScreenshot, VkBackendError> {
        let Some(session) = self.session.as_mut() else {
            return Err(VkBackendError::SwapchainStateViolation(
                "no_presented_frame_for_screenshot",
            ));
        };
        let res = session.capture_window_screenshot();
        self.sync_resident_batch_flushes();
        self.sync_swapchain_stats();
        res
    }

    fn poll_idle_window_repaint(&mut self) {
        if let Some(session) = self.session.as_mut() {
            let _ = session.poll_window_repaint();
            self.sync_swapchain_stats();
        }
    }

    fn publish_dirty_surfaces(&self) {
        self.dirty_surfaces.publish(
            self.session
                .as_ref()
                .map(Maxwell3dVkSession::resident_surfaces),
        );
    }

    fn handle_shutdown(&mut self) -> Result<ValidationReport, VkBackendError> {
        self.close_rdc_capture();
        self.save_pipeline_cache_if_configured();
        self.sync_swapchain_stats();
        let res = match self.session.take() {
            Some(session) => session.finish(),
            None => Ok(ValidationReport::default()),
        };
        self.mirror_epoch.fetch_add(1, Ordering::Release);
        self.topology_epoch.fetch_add(1, Ordering::Release);
        self.land_epoch.fetch_add(1, Ordering::Release);
        res
    }

    fn handle_flush_pending_batch(&mut self) -> Result<(), VkBackendError> {
        let before_rev = self.current_snapshot_rev();
        let before_topo_rev = self.current_topology_rev();
        let before_epoch = self.mirror_epoch.load(Ordering::Relaxed);
        let res = match self.session.as_mut() {
            Some(s) => s.flush_pending_batch(),
            None => Ok(()),
        };
        self.finish_resident_op(before_rev, before_topo_rev, before_epoch, res.is_err());
        res
    }

    fn handle_readback_dirty_surfaces(
        &mut self,
        phys_ranges: Option<&[(u64, u64)]>,
    ) -> Result<Vec<DirtySurfaceReadback>, VkBackendError> {
        let res = match self.session.as_mut() {
            Some(s) => s
                .flush_pending_batch()
                .and_then(|()| s.readback_dirty_resident_surfaces(phys_ranges)),
            None => Ok(Vec::new()),
        };
        self.sync_resident_batch_flushes();
        res
    }

    fn handle_readback_dirty_ssbos(
        &mut self,
        content_ids: Option<&[u64]>,
    ) -> Result<Vec<SsboReadback>, VkBackendError> {
        let res = match self.session.as_mut() {
            Some(s) => s.readback_dirty_resident_ssbos(content_ids),
            None => Ok(Vec::new()),
        };
        self.sync_resident_batch_flushes();
        res
    }

    fn handle_evict_resident_surfaces(&mut self, keys: &[ResidentSurfaceKey]) -> u64 {
        let dirty_count = if let Some(s) = self.session.as_mut() {
            s.evict_resident_surfaces(keys)
        } else {
            0
        };
        self.mirror_epoch.fetch_add(1, Ordering::Release);
        self.topology_epoch.fetch_add(1, Ordering::Release);
        self.land_epoch.fetch_add(1, Ordering::Release);
        self.publish_dirty_surfaces();
        dirty_count
    }

    fn flush_eager_ssbo_on_phase_boundary(&mut self) {
        if !self.has_eager_ssbo_pending {
            return;
        }
        // When async early landing is attached, defer the eager DMA copy until `EndSubmitEagerLand`
        // so multiple compute passes in the same submit coalesce into one DMA copy and one landing.
        if self.has_early_ssbo_lander.load(Ordering::Relaxed) {
            return;
        }
        self.has_eager_ssbo_pending = false;
        if let Some(session) = self.session.as_mut() {
            if let Err(err) = session.submit_if_eager_ssbo_pending() {
                let mut slot = self
                    .async_error
                    .lock()
                    .unwrap_or_else(PoisonError::into_inner);
                if slot.is_none() {
                    *slot = Some(err.to_string());
                }
            }
            self.sync_resident_batch_flushes();
        }
    }

    fn has_unlanded_eager_ssbos(&self) -> bool {
        self.eager_land_armed
            && self.has_early_ssbo_lander.load(Ordering::Relaxed)
            && self
                .session
                .as_ref()
                .is_some_and(Maxwell3dVkSession::has_pending_eager_readbacks)
    }

    fn drain_completed_eager_ssbos(&mut self) {
        if !self.has_unlanded_eager_ssbos() {
            return;
        }
        let cb = self
            .early_ssbo_lander
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .clone();
        let Some(cb) = cb else {
            return;
        };
        let dirty_ssbos = Arc::clone(&self.dirty_ssbos);
        if let Some(session) = self.session.as_mut() {
            let _ = session.drain_completed_eager_ssbo_readbacks(|cid, puller_ws, spans| {
                let Some((_entry_base, phys_segments)) =
                    dirty_ssbos.begin_early_land(cid, puller_ws)
                else {
                    return false;
                };
                let ok =
                    cb(ssbo_producer_id(cid), &phys_segments, spans, puller_ws).unwrap_or(false);
                dirty_ssbos.finish_early_land(cid, puller_ws, ok);
                ok
            });
            if !session.has_pending_eager_readbacks() {
                self.eager_land_armed = false;
            }
        }
    }

    fn flush_idle_before_sleep(&mut self) {
        flush_recycled_draw_reqs(&self.draw_req_pool, &mut self.local_recycled_reqs);
        flush_recycled_compute_reqs(
            &self.compute_req_pool,
            &mut self.local_recycled_compute_reqs,
        );
        flush_recycled_cbuf_arcs(&self.cbuf_arc_pool, &mut self.local_recycled_cbuf_arcs);
        flush_recycled_preambles(&self.preamble_arc_pool, &mut self.local_recycled_preambles);
        self.has_eager_ssbo_pending = false;
        if let Some(session) = self.session.as_mut() {
            if let Err(err) = session.maybe_submit_idle_batch() {
                let mut slot = self
                    .async_error
                    .lock()
                    .unwrap_or_else(PoisonError::into_inner);
                if slot.is_none() {
                    *slot = Some(err.to_string());
                }
            }
            self.sync_resident_batch_flushes();
        }
        self.drain_completed_eager_ssbos();
    }

    #[expect(clippy::too_many_lines, reason = "one arm per worker message")]
    fn handle_msg(&mut self, msg: WorkerMsg) -> bool {
        match msg {
            WorkerMsg::QueryDeviceCaps { target, reply } => {
                let res = if self.config.residency_mode == GpuResidencyMode::Exact {
                    self.ensure_session(&target)
                } else {
                    self.ensure_session_resident(&target)
                }
                .map(|s| s.device_limits().to_shader_device_caps());
                let _ = reply.send(res);
            }
            WorkerMsg::Clear {
                target,
                clear_color,
                initial_rt_pixels,
                clear_rect,
                reply,
            } => {
                let res = self.handle_clear(
                    &target,
                    clear_color,
                    initial_rt_pixels.as_deref(),
                    clear_rect,
                );
                let _ = reply.send(res);
            }
            WorkerMsg::Draw { mut req, reply } => {
                let _ = reply.send(self.handle_draw(&mut req));
            }
            WorkerMsg::RdcCapture(capture, step) => self.handle_rdc_capture(&capture, step),
            WorkerMsg::QueryResidentSurfaces { reply } => {
                let res = Ok(self.session.as_ref().map_or_else(
                    || Arc::from([]),
                    Maxwell3dVkSession::resident_surface_snapshots,
                ));
                let _ = reply.send(res);
            }
            WorkerMsg::ResidentClear {
                target,
                color,
                zeta,
                force_flush,
                reply,
            } => {
                self.flush_eager_ssbo_on_phase_boundary();
                let before_rev = self.current_snapshot_rev();
                let before_topo_rev = self.current_topology_rev();
                let before_epoch = self.mirror_epoch.load(Ordering::Relaxed);
                let res = self.handle_resident_clear(
                    &target,
                    color.as_deref(),
                    zeta.as_deref(),
                    force_flush,
                );
                self.finish_resident_op(before_rev, before_topo_rev, before_epoch, res.is_err());
                let _ = reply.send(res);
            }
            WorkerMsg::ResidentDraw {
                mut req,
                force_flush,
                reply,
            } => {
                self.flush_eager_ssbo_on_phase_boundary();
                let before_rev = self.current_snapshot_rev();
                let before_topo_rev = self.current_topology_rev();
                let before_epoch = self.mirror_epoch.load(Ordering::Relaxed);
                let res = self.handle_resident_draw(&mut req, force_flush);
                self.finish_resident_op(before_rev, before_topo_rev, before_epoch, res.is_err());
                self.recycle_draw_req_local(req, true);
                let _ = reply.send(res);
            }
            WorkerMsg::ResidentBlit2d { req, reply } => {
                self.flush_eager_ssbo_on_phase_boundary();
                let before_rev = self.current_snapshot_rev();
                let before_topo_rev = self.current_topology_rev();
                let before_epoch = self.mirror_epoch.load(Ordering::Relaxed);
                let res = self.handle_resident_blit_2d(*req);
                self.finish_resident_op(before_rev, before_topo_rev, before_epoch, res.is_err());
                let _ = reply.send(res);
            }
            WorkerMsg::ResidentClearAsync {
                target,
                color,
                zeta,
            } => {
                self.flush_eager_ssbo_on_phase_boundary();
                let before_rev = self.current_snapshot_rev();
                let before_topo_rev = self.current_topology_rev();
                let before_epoch = self.mirror_epoch.load(Ordering::Relaxed);
                let res =
                    self.handle_resident_clear(&target, color.as_deref(), zeta.as_deref(), false);
                let is_err = res.is_err();
                if let Err(err) = res {
                    let mut slot = self
                        .async_error
                        .lock()
                        .unwrap_or_else(PoisonError::into_inner);
                    if slot.is_none() {
                        *slot = Some(err.to_string());
                    }
                }
                self.finish_resident_op(before_rev, before_topo_rev, before_epoch, is_err);
            }
            WorkerMsg::ResidentDrawAsync { mut req } => {
                self.flush_eager_ssbo_on_phase_boundary();
                let before_rev = self.current_snapshot_rev();
                let before_topo_rev = self.current_topology_rev();
                let before_epoch = self.mirror_epoch.load(Ordering::Relaxed);
                let res = self.handle_resident_draw(&mut req, false);
                let is_err = res.is_err();
                if let Err(err) = res {
                    let mut slot = self
                        .async_error
                        .lock()
                        .unwrap_or_else(PoisonError::into_inner);
                    if slot.is_none() {
                        *slot = Some(err.to_string());
                    }
                }
                self.finish_resident_op(before_rev, before_topo_rev, before_epoch, is_err);
                self.recycle_draw_req_local(req, false);
            }
            WorkerMsg::ResidentBlit2dAsync { req } => {
                self.flush_eager_ssbo_on_phase_boundary();
                let before_rev = self.current_snapshot_rev();
                let before_topo_rev = self.current_topology_rev();
                let before_epoch = self.mirror_epoch.load(Ordering::Relaxed);
                let res = self.handle_resident_blit_2d(*req);
                let is_err = res.is_err();
                if let Err(err) = res {
                    let mut slot = self
                        .async_error
                        .lock()
                        .unwrap_or_else(PoisonError::into_inner);
                    if slot.is_none() {
                        *slot = Some(err.to_string());
                    }
                }
                self.finish_resident_op(before_rev, before_topo_rev, before_epoch, is_err);
            }
            WorkerMsg::ResidentCompute { target, req, reply } => {
                let mark_eager = !req.eager_readback_ids.is_empty();
                let before_rev = self.current_snapshot_rev();
                let before_topo_rev = self.current_topology_rev();
                let before_epoch = self.mirror_epoch.load(Ordering::Relaxed);
                let res = self
                    .ensure_session_resident(&target)
                    .and_then(|session| session.execute_resident_compute_dispatch(&req));
                if res.is_ok() && mark_eager {
                    self.has_eager_ssbo_pending = true;
                }
                self.finish_resident_op(before_rev, before_topo_rev, before_epoch, res.is_err());
                self.recycle_compute_req_local(req, true);
                let _ = reply.send(res);
            }
            WorkerMsg::ResidentComputeAsync { target, req } => {
                let mark_eager = !req.eager_readback_ids.is_empty();
                let before_rev = self.current_snapshot_rev();
                let before_topo_rev = self.current_topology_rev();
                let before_epoch = self.mirror_epoch.load(Ordering::Relaxed);
                let res = self
                    .ensure_session_resident(&target)
                    .and_then(|session| session.execute_resident_compute_dispatch(&req));
                let is_err = res.is_err();
                if !is_err && mark_eager {
                    self.has_eager_ssbo_pending = true;
                } else if let Err(err) = res {
                    let mut slot = self
                        .async_error
                        .lock()
                        .unwrap_or_else(PoisonError::into_inner);
                    if slot.is_none() {
                        *slot = Some(err.to_string());
                    }
                }
                self.finish_resident_op(before_rev, before_topo_rev, before_epoch, is_err);
                self.recycle_compute_req_local(req, false);
            }
            WorkerMsg::PreloadTexturesAsync {
                target,
                textures,
                evict_content_ids,
                clear_heap_bindings,
            } => {
                let uploads: Vec<(Maxwell3dTextureUpload<'_>, u64)> = textures
                    .iter()
                    .map(|tex| {
                        (
                            Maxwell3dTextureUpload {
                                vk_format: tex.vk_format,
                                is_bc: tex.is_bc,
                                aspect: tex.aspect,
                                target: tex.target,
                                width: tex.width,
                                height: tex.height,
                                depth: tex.depth,
                                array_layers: tex.array_layers,
                                mip_levels: tex.mip_levels,
                                swizzle: tex.swizzle,
                                mip_regions: tex.mip_regions.clone(),
                                data: &tex.pixels,
                                astc_gpu_block_dims: tex.astc_gpu_block_dims,
                                sampler: tex.sampler,
                                is_texel_buffer: false,
                            },
                            tex.content_id,
                        )
                    })
                    .collect();
                let res = self.ensure_session_resident(&target).and_then(|session| {
                    session.preload_resident_textures(
                        &uploads,
                        &evict_content_ids,
                        clear_heap_bindings,
                    )
                });
                if let Err(err) = res {
                    let mut slot = self
                        .async_error
                        .lock()
                        .unwrap_or_else(PoisonError::into_inner);
                    if slot.is_none() {
                        *slot = Some(err.to_string());
                    }
                }
            }
            WorkerMsg::GraphicsBarrier => {
                if let Some(session) = self.session.as_mut()
                    && let Err(err) = session.record_graphics_barrier()
                {
                    let mut slot = self
                        .async_error
                        .lock()
                        .unwrap_or_else(PoisonError::into_inner);
                    if slot.is_none() {
                        *slot = Some(err.to_string());
                    }
                }
            }
            WorkerMsg::FlushPendingBatch { reply } => {
                let _ = reply.send(self.handle_flush_pending_batch());
            }
            WorkerMsg::ReadbackDirtySurfaces { phys_ranges, reply } => {
                let _ = reply.send(self.handle_readback_dirty_surfaces(phys_ranges.as_deref()));
            }
            WorkerMsg::ReadbackDirtySsbos { content_ids, reply } => {
                let _ = reply.send(self.handle_readback_dirty_ssbos(content_ids.as_deref()));
            }
            WorkerMsg::CheckProducerGen { image_id, reply } => {
                let _ = reply.send(
                    self.session
                        .as_ref()
                        .and_then(|s| s.resident_producer_gen(image_id)),
                );
            }
            WorkerMsg::MarkSurfaceClean {
                image_id,
                expected_producer_gen,
                fresh_page_stamps,
                fresh_region_write_epoch,
                reply,
            } => {
                let _ = reply.send(self.handle_mark_surface_clean(
                    image_id,
                    expected_producer_gen,
                    fresh_page_stamps,
                    fresh_region_write_epoch,
                ));
            }
            WorkerMsg::ReadbackResidentSurface { key, reply } => {
                let res = match self.session.as_mut() {
                    Some(s) => s
                        .flush_pending_batch()
                        .and_then(|()| s.readback_resident_surface_by_key(&key)),
                    None => Ok(None),
                };
                let _ = reply.send(res);
            }
            WorkerMsg::ReadbackResidentRgba8 {
                phys_ranges,
                width,
                height,
                crop,
                flip_v,
                force_opaque_alpha,
                reply,
            } => {
                let res = match self.session.as_mut() {
                    Some(s) => {
                        let out = s.try_readback_resident_rgba8(
                            &phys_ranges,
                            width,
                            height,
                            crop,
                            flip_v,
                            force_opaque_alpha,
                        );
                        self.sync_resident_batch_flushes();
                        out
                    }
                    None => Ok(None),
                };
                let _ = reply.send(res);
            }
            WorkerMsg::EvictResidentSurfaces { keys, reply } => {
                let _ = reply.send(self.handle_evict_resident_surfaces(&keys));
            }
            WorkerMsg::TryPresentResident {
                phys_ranges,
                width,
                height,
                crop,
                flip_v,
                reply,
            } => {
                let _ = reply.send(self.handle_try_present_resident(
                    &phys_ranges,
                    width,
                    height,
                    crop,
                    flip_v,
                ));
            }
            WorkerMsg::PresentRgba8Fallback {
                src_rgba,
                src_w,
                src_h,
                flip_v,
                reply,
            } => {
                let _ =
                    reply.send(self.handle_present_rgba8_fallback(&src_rgba, src_w, src_h, flip_v));
            }
            WorkerMsg::SetWindowDisplay { display, reply } => {
                let _ = reply.send(self.handle_set_window_display(display));
            }
            WorkerMsg::CaptureWindowScreenshot { reply } => {
                let _ = reply.send(self.handle_capture_window_screenshot());
            }
            WorkerMsg::EndSubmitEagerLand => {
                self.has_eager_ssbo_pending = false;
                if let Some(session) = self.session.as_mut() {
                    if let Err(err) = session.submit_if_eager_ssbo_pending() {
                        let mut slot = self
                            .async_error
                            .lock()
                            .unwrap_or_else(PoisonError::into_inner);
                        if slot.is_none() {
                            *slot = Some(err.to_string());
                        }
                    }
                    self.sync_resident_batch_flushes();
                }
                self.eager_land_armed = true;
                self.drain_completed_eager_ssbos();
            }
            WorkerMsg::Batch(mut msgs) => {
                let mut keep_running = true;
                for m in msgs.drain(..) {
                    if !self.handle_msg(m) {
                        keep_running = false;
                        break;
                    }
                }
                if self.eager_land_armed {
                    self.drain_completed_eager_ssbos();
                }
                flush_recycled_draw_reqs(&self.draw_req_pool, &mut self.local_recycled_reqs);
                flush_recycled_compute_reqs(
                    &self.compute_req_pool,
                    &mut self.local_recycled_compute_reqs,
                );
                flush_recycled_cbuf_arcs(&self.cbuf_arc_pool, &mut self.local_recycled_cbuf_arcs);
                flush_recycled_preambles(
                    &self.preamble_arc_pool,
                    &mut self.local_recycled_preambles,
                );
                self.pending_async.recycle_batch(msgs);
                if !keep_running {
                    return false;
                }
            }
            WorkerMsg::Shutdown { reply } => {
                let _ = reply.send(self.handle_shutdown());
                return false;
            }
        }
        true
    }

    /// Kept in the config too, so a session opened after this call starts with it.
    fn handle_set_window_display(&mut self, display: DisplayConfig) -> Result<(), VkBackendError> {
        let Some(window) = self.config.window_present.as_mut() else {
            return Err(VkBackendError::SwapchainStateViolation(
                "window_swapchain_not_attached",
            ));
        };
        window.display = display;
        if let Some(session) = self.session.as_mut() {
            let _ = session.set_window_display(display)?;
        }
        Ok(())
    }

    fn run(mut self, rx: &mpsc::Receiver<WorkerMsg>) {
        const EAGER_RETIRE_POLL: Duration = Duration::from_micros(250);
        if self.config.window_present.is_some() {
            const IDLE_REPAINT_POLL: Duration = Duration::from_millis(50);
            'win_loop: loop {
                let eager_waiting = self.has_unlanded_eager_ssbos();
                let wait = if eager_waiting {
                    EAGER_RETIRE_POLL
                } else {
                    IDLE_REPAINT_POLL
                };
                match rx.recv_timeout(wait) {
                    Ok(mut msg) => loop {
                        if !self.handle_msg(msg) {
                            break 'win_loop;
                        }
                        match rx.try_recv() {
                            Ok(next) => msg = next,
                            Err(mpsc::TryRecvError::Empty) => {
                                self.flush_idle_before_sleep();
                                break;
                            }
                            Err(mpsc::TryRecvError::Disconnected) => break 'win_loop,
                        }
                    },
                    Err(mpsc::RecvTimeoutError::Timeout) => {
                        if eager_waiting {
                            self.drain_completed_eager_ssbos();
                        } else {
                            self.poll_idle_window_repaint();
                        }
                    }
                    Err(mpsc::RecvTimeoutError::Disconnected) => break,
                }
            }
        } else {
            'hl_loop: loop {
                let mut msg = if self.has_unlanded_eager_ssbos() {
                    match rx.recv_timeout(EAGER_RETIRE_POLL) {
                        Ok(m) => m,
                        Err(mpsc::RecvTimeoutError::Timeout) => {
                            self.drain_completed_eager_ssbos();
                            continue 'hl_loop;
                        }
                        Err(mpsc::RecvTimeoutError::Disconnected) => break 'hl_loop,
                    }
                } else {
                    let Ok(m) = rx.recv() else {
                        break 'hl_loop;
                    };
                    m
                };
                loop {
                    if !self.handle_msg(msg) {
                        break 'hl_loop;
                    }
                    match rx.try_recv() {
                        Ok(next) => msg = next,
                        Err(mpsc::TryRecvError::Empty) => {
                            self.flush_idle_before_sleep();
                            break;
                        }
                        Err(mpsc::TryRecvError::Disconnected) => break 'hl_loop,
                    }
                }
            }
        }
        self.close_rdc_capture();
        self.save_pipeline_cache_if_configured();
        self.sync_swapchain_stats();
        if let Some(session) = self.session.take() {
            let _ = session.finish();
        }
    }
}

struct WorkerHandle {
    tx: SyncSender<WorkerMsg>,
    alive: Arc<AtomicBool>,
    depth_reconfigures: Arc<AtomicU64>,
    join: Option<JoinHandle<()>>,
}

struct CachedShaderTranslation {
    bytecode: Arc<[u8]>,
    result: Arc<TranslateResult>,
}

type CachedStageTranslation = (
    Option<ShaderCacheKey>,
    Arc<TranslateResult>,
    Arc<[u8]>,
    Option<ShaderBytecodeDigest>,
);

const ASYNC_MSG_BATCH_CAP: usize = 64;

#[derive(Default)]
struct PendingAsyncInner {
    msgs: Vec<WorkerMsg>,
    free_batches: Vec<Vec<WorkerMsg>>,
}

#[derive(Default)]
struct PendingAsyncMsgs {
    count: std::sync::atomic::AtomicUsize,
    inner: Mutex<PendingAsyncInner>,
}

impl PendingAsyncMsgs {
    fn recycle_batch(&self, mut batch: Vec<WorkerMsg>) {
        batch.clear();
        if batch.capacity() > ASYNC_MSG_BATCH_CAP.saturating_mul(2) {
            return;
        }
        let mut guard = self.inner.lock().unwrap_or_else(PoisonError::into_inner);
        if guard.free_batches.len() < 8 {
            guard.free_batches.push(batch);
        }
    }

    fn take_batch_locked(guard: &mut PendingAsyncInner) -> Vec<WorkerMsg> {
        let replacement = guard
            .free_batches
            .pop()
            .unwrap_or_else(|| Vec::with_capacity(ASYNC_MSG_BATCH_CAP));
        std::mem::replace(&mut guard.msgs, replacement)
    }

    fn push(&self, msg: WorkerMsg, tx: &SyncSender<WorkerMsg>) -> Result<(), GpuExecError> {
        let send_batch = {
            let mut guard = self.inner.lock().unwrap_or_else(PoisonError::into_inner);
            if guard.msgs.capacity() == 0 {
                guard.msgs = guard
                    .free_batches
                    .pop()
                    .unwrap_or_else(|| Vec::with_capacity(ASYNC_MSG_BATCH_CAP));
            }
            guard.msgs.push(msg);
            if guard.msgs.len() >= ASYNC_MSG_BATCH_CAP {
                let batch = Self::take_batch_locked(&mut guard);
                self.count.store(0, Ordering::Release);
                Some(batch)
            } else {
                self.count.store(guard.msgs.len(), Ordering::Release);
                None
            }
        };
        if let Some(batch) = send_batch {
            let res = if batch.len() == 1 {
                if let Some(single) = batch.into_iter().next() {
                    tx.send(single)
                } else {
                    Ok(())
                }
            } else {
                tx.send(WorkerMsg::Batch(batch))
            };
            if res.is_err() {
                return Err(GpuExecError::InvalidSurface("vk_worker_disconnected"));
            }
        }
        Ok(())
    }

    fn flush_with_tx(&self, tx: &SyncSender<WorkerMsg>) -> Result<(), GpuExecError> {
        if self.count.load(Ordering::Acquire) == 0 {
            return Ok(());
        }
        let batch = {
            let mut guard = self.inner.lock().unwrap_or_else(PoisonError::into_inner);
            if guard.msgs.is_empty() {
                self.count.store(0, Ordering::Release);
                return Ok(());
            }
            let batch = Self::take_batch_locked(&mut guard);
            self.count.store(0, Ordering::Release);
            batch
        };
        let res = if batch.len() == 1 {
            if let Some(single) = batch.into_iter().next() {
                tx.send(single)
            } else {
                Ok(())
            }
        } else {
            tx.send(WorkerMsg::Batch(batch))
        };
        if res.is_err() {
            return Err(GpuExecError::InvalidSurface("vk_worker_disconnected"));
        }
        Ok(())
    }

    fn flush_with_shared_tx(
        &self,
        worker_tx: &Mutex<Option<SyncSender<WorkerMsg>>>,
    ) -> Result<(), GpuExecError> {
        if self.count.load(Ordering::Acquire) == 0 {
            return Ok(());
        }
        let tx = {
            let guard = worker_tx.lock().unwrap_or_else(PoisonError::into_inner);
            guard.clone()
        };
        if let Some(tx) = tx {
            self.flush_with_tx(&tx)?;
        }
        Ok(())
    }
}

/// Safe `Send` [`Maxwell3dDrawSink`] delegating Maxwell 3D clears and draws to a lazily spawned
/// single-owner Vulkan 1.3 [`Maxwell3dVkSession`] thread.
#[cfg_attr(
    test,
    expect(
        clippy::struct_excessive_bools,
        reason = "the test-only flag is the fourth; each is an independent option"
    )
)]
pub struct VkMaxwell3dSink {
    rdc_capture: Option<Arc<RdcCapture>>,
    config: VkMaxwell3dSinkConfig,
    #[cfg(test)]
    allow_d24_unorm_s8: bool,
    translate_config: TranslateConfig,
    device_caps_synced: bool,
    synced_device_caps: Arc<Mutex<Option<ShaderDeviceCaps>>>,
    synced_compute_limits: Arc<Mutex<Option<crate::kepler_compute_sink::ComputeDeviceLimits>>>,
    cached_compute_limits: Option<crate::kepler_compute_sink::ComputeDeviceLimits>,
    worker: Option<WorkerHandle>,
    pipelines_evicted: Arc<AtomicU64>,
    pipeline_cache_loaded: Arc<AtomicU64>,
    pipeline_cache_rebuilt: Arc<AtomicU64>,
    pipeline_cache_saved: Arc<AtomicU64>,
    pipeline_cache_save_errors: Arc<AtomicU64>,
    last_pipeline_cache_save_error: Arc<Mutex<Option<String>>>,
    ssbo_conservative_dirty_bytes: Arc<AtomicU64>,
    oob_vertex_index_draws: Arc<AtomicU64>,
    ssbo_probed_bytes: u64,
    ssbo_alias_rejects: u64,
    ssbo_bind_range_cap_hits: u64,
    ssbo_cap_logs: Vec<String>,
    texture_cache: TextureDecodeCache,
    ssbo_content_cache: SsboContentCache,
    geom_buffer_cache: GeomBufferCache,
    cbuf_read_cache: CbufReadCache,
    scratch_buffers: DrawScratchBuffers,
    shader_bytecode_cache: ShaderBytecodeCache,
    shader_translation_cache: FxHashMap<ShaderCacheKey, CachedShaderTranslation>,
    shader_translation_fifo: VecDeque<ShaderCacheKey>,
    null_texture_bindings: Arc<AtomicU64>,
    /// Populated TICs the bindless heap left null (unsupported, integer, undecodable).
    bindless_heap_null_slots: Arc<AtomicU64>,
    /// Draws that read the bindless heap and the populated slots they fetched.
    bindless_heap_draws: Arc<AtomicU64>,
    bindless_heap_textures: Arc<AtomicU64>,
    zero_cbuf_bindings: Arc<AtomicU64>,
    d24_emulated_via_d32_count: Arc<AtomicU64>,
    d24_emulated_via_d32: Arc<AtomicBool>,
    dual_src_blend_supported: Arc<AtomicBool>,
    demote_supported: Arc<AtomicBool>,
    storage_image_extended_formats_supported: Arc<AtomicBool>,
    /// `DEVICE_LOCAL` heap bytes of the live device (`0` until the worker opens it); sizes the
    /// decoded-texture cache the same way the worker sizes its resident textures.
    device_local_bytes: Arc<AtomicU64>,
    last_device_local_bytes: u64,
    depth_fallback_logs: Arc<Mutex<Vec<String>>>,
    last_vk_error: Option<String>,
    shader_watchdog_reports: u64,
    last_shader_watchdog: Option<String>,
    shader_dump: Option<ShaderDumpTarget>,
    failed_shader_dump_errors: u64,
    last_failed_shader_dump_error: Option<String>,
    work_seq: WorkSeq,
    worker_tx_shared: Arc<Mutex<Option<SyncSender<WorkerMsg>>>>,
    pending_async: Arc<PendingAsyncMsgs>,
    dirty_surfaces: Arc<DirtySurfaceIndex>,
    dirty_ssbos: Arc<DirtySsboIndex>,
    early_ssbo_lander: Arc<Mutex<Option<Arc<EarlySsboLandCallback>>>>,
    has_early_ssbo_lander: Arc<AtomicBool>,
    eager_ssbo_written_in_submit: bool,
    resident_rt_hits: Arc<AtomicU64>,
    resident_rt_misses: Arc<AtomicU64>,
    resident_rt_landings: Arc<AtomicU64>,
    resident_rt_as_tex_hits: Arc<AtomicU64>,
    resident_rt_feedback_copies: Arc<AtomicU64>,
    rt_verify_mismatches: Arc<AtomicU64>,
    rt_verify_skipped: Arc<AtomicU64>,
    resident_2d_blits: Arc<AtomicU64>,
    resident_batch_flushes: Arc<AtomicU64>,
    verify_blit_sink: Option<Box<crate::fermi_2d_sink::VkFermi2dSink>>,
    phys_range_cache: PhysRangeCache,
    rt_alias_valid_cache: Vec<RtAliasValidKey>,
    mirror_epoch: Arc<AtomicU64>,
    topology_epoch: Arc<AtomicU64>,
    land_epoch: Arc<AtomicU64>,
    cached_snapshots: Arc<[ResidentSurfaceSnapshot]>,
    cached_snap_by_key: FxHashMap<ResidentSurfaceKey, usize>,
    cached_snapshot_first_phys: FxHashMap<u64, Vec<usize>>,
    /// Sorted, merged physical ranges across all surfaces in `cached_snapshots` for O(log N)
    /// overlap checks in `StageTexBankMemo` topology revalidation.
    cached_snapshot_phys_ranges: Vec<(u64, u64)>,
    cached_snapshot_phys_min: u64,
    cached_snapshot_phys_max: u64,
    cached_dirty_snap_indices: Vec<usize>,
    cached_snapshot_total_bytes: u64,
    cached_mirror_epoch: u64,
    last_pre_land_mirror_epoch: u64,
    pre_land_under_budget: bool,
    pre_land_clean_keys: FxHashSet<ResidentSurfaceKey>,
    swapchain_stats: Arc<Mutex<SwapchainPresentStats>>,
    perf: Arc<Vk3dPerfAtomics>,
    async_error: Arc<Mutex<Option<String>>>,
    draw_req_pool: DrawReqPool,
    #[expect(clippy::vec_box, reason = "the boxes themselves are recycled")]
    local_draw_req_pool: Vec<Box<WorkerResidentDrawReq>>,
    compute_req_pool: ComputeReqPool,
    #[expect(clippy::vec_box, reason = "the boxes themselves are recycled")]
    local_compute_req_pool: Vec<Box<ResidentComputeReq>>,
    cbuf_arc_pool: CbufArcPool,
    preamble_arc_pool: PreambleArcPool,
    local_preamble_arc_pool: Vec<Arc<CachedDrawPreamblePayload>>,
    recycled_preamble_box: Option<Box<LastDrawPreambleCache>>,
    compute_dummy_target: ActiveSessionKey,
    scratch_cbufs: Vec<(ShaderStage, u32, CbufData)>,
    scratch_compute_cbufs: Vec<(ShaderStage, u32, CbufData)>,
    scratch_compute_ssbo_acc: StageSsboAcc,
    scratch_alias_resolved_ends: Vec<(u64, u64)>,
    scratch_alias_spans: Vec<Option<(usize, usize)>>,
    scratch_alias_raw: Vec<(u64, u64)>,
    scratch_alias_non_ssbo: Vec<(viberden_gpu_core::GpuVAddrRange, bool)>,
    scratch_alias_all: Vec<(viberden_gpu_core::GpuVAddrRange, bool)>,
    scratch_cbuf_ids: Vec<u64>,
    scratch_resident_ubos: Vec<(ShaderStage, u32, u64, u64, usize)>,
    scratch_blend_states: Vec<BlendState>,
    scratch_resident_rts: Vec<Option<ResidentRtAttachmentReq>>,
    scratch_resident_textures: Vec<ResidentTexBinding>,
    scratch_normal_textures: Vec<DecodedTexture2d>,
    scratch_vertex_layout: Maxwell3dVertexLayout,
    scratch_vertex_buffers: Vec<(u32, Vec<u8>)>,
    scratch_resident_vbs: Vec<(u32, u64, u64, u64)>,
    scratch_non_ssbo_ranges: Vec<viberden_gpu_core::GpuVAddrRange>,
    scratch_raw_watched: Vec<(GpuVAddr, ByteLen)>,
    scratch_raw_watched_regions: Vec<(usize, u64)>,
    scratch_raw_watched_pages: Vec<(PageIndex, ContentEpoch)>,
    scratch_raw_watched_tex_pages: Vec<(PageIndex, ContentEpoch)>,
    scratch_raw_watched_desc_words: Vec<(GpuVAddr, [u32; 8])>,
    scratch_compute_tex_phys: Vec<(u64, u64)>,
    scratch_compute_static_pr: Vec<(u64, u64)>,
    scratch_compute_rw_meta: Vec<(u32, u64, u64, usize, usize)>,
    scratch_compute_dirty_rw_targets: Vec<(u64, u64, u64, u64)>,
    scratch_compute_newly_dirty_ssbos: Vec<DirtySurfaceRanges>,
    scratch_worker_ssbos: Vec<(ShaderStage, u32, WorkerSsboSlice)>,
    scratch_ctx_rts: Vec<Option<Maxwell3dRenderTarget>>,
    scratch_ctx_formats: Vec<MaxwellRtFormat>,
    scratch_rt_keys: Vec<
        Option<(
            ResidentSurfaceKey,
            u64,
            Maxwell3dRenderTarget,
            MaxwellRtFormat,
        )>,
    >,
    scratch_active_write_ranges: Vec<(u64, u64)>,
    scratch_res_tex_bindings: Vec<(ResidentTexBinding, bool)>,
    scratch_res_tex_ranges: Vec<viberden_gpu_core::GpuVAddrRange>,
    scratch_ssbo_acc: StageSsboAcc,
    scratch_ssbo_owners: Vec<SsboRangeOwner>,
    rt_zeta_memo: Vec<RtZetaMemo>,
    stage_tex_bank_memo: [FxHashMap<u64, StageTexBankMemo>; 2],
    draw_shaders_cache: FxHashMap<(u64, u64, u64), LastDrawShadersCache>,
    last_draw_preamble: Option<Box<LastDrawPreambleCache>>,
    local_dirty_ssbo_spans: FxHashMap<u64, Vec<(u64, u64)>>,
    local_dirty_ssbo_gen: u64,
    descriptor_pool_cache: DescriptorPoolCache,
    submit_seq: u64,
    scratch_tex_handles: Vec<(u32, u32)>,
    resident_write_seq: u64,
    cached_bindless_heap: Option<CachedBindlessHeapState>,
    cached_land_handle: VkMaxwell3dLandHandle,
}

struct RtZetaMemo {
    rts: [Option<Maxwell3dRenderTarget>; MAX_COLOR_ATTACHMENTS],
    rt_len: usize,
    formats: [MaxwellRtFormat; MAX_COLOR_ATTACHMENTS],
    fmt_len: usize,
    zeta: Option<viberden_gpu_core::Maxwell3dZetaTarget>,
    depth_format: Option<MaxwellDepthFormat>,
    zeta_writes: bool,
    gmmu_gen: u64,
    host_epoch: Option<u64>,
    topology_epoch: u64,
    land_epoch: u64,
    cached_reqs: Arc<CachedRtZetaReqs>,
    hit_count: u64,
    active_write_ranges: Vec<(u64, u64)>,
}

#[expect(
    clippy::struct_excessive_bools,
    reason = "each flag is a separate part of the cache key"
)]
struct LastDrawShadersCache {
    vs_va: u64,
    vs_len: u64,
    vs_region_epoch: u64,
    vs_region_epochs: RegionEpochs,
    fs_enabled: bool,
    fs_va: u64,
    fs_len: u64,
    fs_region_epoch: u64,
    fs_region_epochs: RegionEpochs,
    armed_invalidation_epoch: Option<u64>,
    is_ampere: bool,
    gmmu_gen: u64,
    host_epoch: Option<u64>,
    global_write_epoch: Option<u64>,
    formats: [MaxwellRtFormat; MAX_COLOR_ATTACHMENTS],
    fmt_len: u8,
    viewport_swizzle_raw: u32,
    depth_mode_minus_one_to_one: bool,
    y_negate: bool,
    invert_point_coord_y: bool,
    alpha_test: Option<viberden_shader::AlphaTestConfig>,
    mandated_early_z: bool,
    user_clip_enable: u8,
    wants_dual_src: bool,
    linked_tsc: bool,
    demote: bool,
    dual_src_supported: bool,
    device_caps_synced: bool,
    vertex_input_types: [viberden_shader::VertexInputType; 32],
    xfb_config: Option<Arc<XfbConfig>>,
    vs: CachedStageTranslation,
    fs: CachedStageTranslation,
}

/// Textures of one shader stage reused from a previous draw, with their masks.
#[derive(Default)]
struct StageTexBank {
    textures: Option<Arc<[DecodedTexture2d]>>,
    unnorm_mask: u128,
    uint_mask: u128,
    sint_mask: u128,
    sampled_buffer_mask: u128,
}

#[expect(
    clippy::struct_excessive_bools,
    reason = "each flag is a separate validity condition"
)]
struct StageTexBankMemo {
    shader_key: ShaderCacheKey,
    tic_pool: Maxwell3dDescriptorPool,
    tsc_pool: Maxwell3dDescriptorPool,
    via_header_index: bool,
    gmmu_gen: u64,
    host_epoch: Option<u64>,
    mirror_epoch: u64,
    topology_epoch: u64,
    land_epoch: u64,
    all_resident_dirty: bool,
    tex_cache_eviction_gen: u64,
    all_uploaded: bool,
    active_write_ranges: Vec<(u64, u64)>,
    /// Exact decoded `(header_id, sampler_id)` handle pairs in shader binding order.
    handles: Box<[(u32, u32)]>,
    /// Snapshot of `GpuMemoryBus::armed_invalidation_epoch` when every watched TIC/TSC and
    /// static texture page was RO-armed (`None` if any page was volatile or unarmable).
    armed_invalidation_epoch: Option<u64>,
    /// Snapshot of `GpuMemoryBus::armed_invalidation_epoch` covering ONLY static texture pixel
    /// pages, allowing `desc_pages_volatile` entries to validate large textures in O(1) without
    /// scanning 2 MiB region epochs or page stamps.
    tex_armed_invalidation_epoch: Option<u64>,
    /// True when every static texture in `normal_textures` has exact RO-armed page stamps in
    /// `TextureDecodeCache::content_stamps` (and no uncached `content_id == 0` guest ranges exist),
    /// enabling exact per-page revalidation even for >64-page textures sharing a noisy 2 MiB slab.
    all_static_tex_armed: bool,
    /// Combined 2 MiB physical region epochs covering all TIC/TSC pages and static textures.
    watched_region_epochs: RegionEpochs,
    /// Exact 4 KiB RO-armed page stamps covering TIC/TSC pages and static textures (used when an
    /// unrelated write inside the same 2 MiB region bumps `watched_region_epochs`).
    watched_page_stamps: Box<[(PageIndex, ContentEpoch)]>,
    /// Exact 4 KiB RO-armed page stamps covering ONLY static texture pixels (excludes TIC/TSC pages
    /// that may share a 4 KiB page with dynamic UBOs).
    tex_page_stamps: Box<[(PageIndex, ContentEpoch)]>,
    /// Lock-free 2 MiB physical region epochs covering ONLY static texture pixels (`tex_page_stamps`).
    tex_region_epochs: RegionEpochs,
    /// Lock-free 2 MiB physical region epochs covering ONLY TIC/TSC descriptor pages, so
    /// `desc_pages_volatile` entries skip `validate_desc_words` when unrelated 2 MiB regions write.
    desc_region_epochs: RegionEpochs,
    /// Exact 32-byte TIC/TSC descriptor bytes validated directly when descriptor pages share a
    /// 4 KiB page with hot UBO writes.
    desc_words: Box<[(GpuVAddr, [u8; 32])]>,
    /// True when `tex_page_stamps` + `desc_words` cover all descriptors and textures in this stage.
    desc_words_valid: bool,
    /// Latched true once a TIC/TSC descriptor page proves to share a 4 KiB page with hot writes,
    /// skipping the guaranteed-to-fail `watched_page_stamps` check on subsequent draws.
    desc_pages_volatile: bool,
    /// `(gpu_va, len)` spans for dirty-SSBO overlap checks.
    watched_ranges: Vec<(GpuVAddr, ByteLen)>,
    /// Inclusive bounding box `[watched_va_min, watched_va_max)` across `watched_ranges`.
    watched_va_min: u64,
    watched_va_max: u64,
    /// Last `DirtySsboIndex::mutation_gen()` at which `watched_ranges` was proven disjoint from
    /// all live dirty SSBO spans (`u64::MAX` = unverified).
    clean_dirty_ssbo_gen: u64,
    /// Normalized physical address ranges of all static textures in `normal_textures`, used to
    /// revalidate `topology_epoch` bumps without evicting the memo when no resident surface
    /// overlaps any static texture.
    normal_tex_phys_ranges: Box<[(u64, u64)]>,
    normal_tex_phys_min: u64,
    normal_tex_phys_max: u64,
    /// True when `normal_tex_phys_ranges` covers every non-null texture in `normal_textures`.
    normal_tex_phys_valid: bool,
    global_write_epoch: u64,
    submit_seq: u64,
    normal_textures: Arc<[DecodedTexture2d]>,
    unnorm_mask: u128,
    uint_mask: u128,
    sint_mask: u128,
    sampled_buffer_mask: u128,
    resident_bindings: Vec<(ResidentTexBinding, bool)>,
    resident_guest_ranges: Vec<viberden_gpu_core::GpuVAddrRange>,
    as_tex_hits: u64,
    fb_copies: u64,
}

#[inline]
fn effective_mapping_epochs(bus: &dyn GpuMemoryBus) -> (Option<u64>, Option<u64>) {
    if let Some((gmmu_inval, host_inval)) = bus.mapping_invalidation_epoch() {
        (Some(gmmu_inval), Some(host_inval))
    } else {
        (bus.gmmu_mapping_generation(), bus.host_mapping_epoch())
    }
}

#[inline]
fn va_range_overlaps_any(va: u64, len: u64, ranges: &[(u64, u64)]) -> bool {
    if ranges.is_empty() || len == 0 {
        return false;
    }
    let end = va.saturating_add(len);
    ranges.iter().any(|&(s, e)| va < e && s < end)
}

#[inline]
fn page_stamps_overlap_phys(
    stamps: &[(PageIndex, ContentEpoch)],
    phys_start_end: &[(u64, u64)],
) -> bool {
    if phys_start_end.is_empty() || stamps.is_empty() {
        return false;
    }
    stamps.iter().any(|&(pg, _)| {
        let s = pg.get().saturating_mul(4096);
        let e = s.saturating_add(4096);
        phys_start_end.iter().any(|&(ps, pe)| s < pe && ps < e)
    })
}

#[inline]
fn region_idx_overlaps_phys(region_idx: usize, phys_start_end: &[(u64, u64)]) -> bool {
    if phys_start_end.is_empty() {
        return false;
    }
    let Ok(r_u64) = u64::try_from(region_idx) else {
        return true;
    };
    let s = r_u64.saturating_mul(1u64 << 21);
    let e = s.saturating_add(1u64 << 21);
    phys_start_end.iter().any(|&(ps, pe)| s < pe && ps < e)
}

#[inline]
fn phys_len_ranges_overlap_end_ranges(
    phys_start_len: &[(u64, u64)],
    inval_start_end: &[(u64, u64)],
) -> bool {
    if phys_start_len.is_empty() || inval_start_end.is_empty() {
        return false;
    }
    phys_start_len.iter().any(|&(s, len)| {
        len > 0 && {
            let e = s.saturating_add(len);
            inval_start_end.iter().any(|&(is, ie)| s < ie && is < e)
        }
    })
}

const MAX_PHYS_RANGE_CACHE_ENTRIES: usize = 16_384;

type PhysRangeList = Arc<[(u64, u64)]>;

#[derive(Default)]
struct PhysRangeCache {
    gmmu_gen: Option<u64>,
    host_epoch: Option<u64>,
    entries: FxHashMap<(u64, u64), PhysRangeList>,
    perf: Option<Arc<Vk3dPerfAtomics>>,
}

impl PhysRangeCache {
    fn with_perf(perf: Arc<Vk3dPerfAtomics>) -> Self {
        Self {
            gmmu_gen: None,
            host_epoch: None,
            entries: FxHashMap::default(),
            perf: Some(perf),
        }
    }

    fn resolve(
        &mut self,
        gpu_va: GpuVAddr,
        len: ByteLen,
        bus: &dyn GpuMemoryBus,
    ) -> Result<Arc<[(u64, u64)]>, GpuExecError> {
        let (cur_gmmu, cur_host) = effective_mapping_epochs(bus);
        if self.gmmu_gen != cur_gmmu || self.host_epoch != cur_host {
            let mut incrementally_retained = false;
            if let Some(prev_gmmu) = self.gmmu_gen
                && !self.entries.is_empty()
            {
                let mut inval_vas = Vec::new();
                let mut inval_phys = Vec::new();
                if bus.invalidated_ranges_since(
                    prev_gmmu,
                    self.host_epoch.unwrap_or(0),
                    &mut inval_vas,
                    &mut inval_phys,
                ) {
                    self.entries.retain(|&(va, entry_len), phys| {
                        !va_range_overlaps_any(va, entry_len, &inval_vas)
                            && !phys_len_ranges_overlap_end_ranges(phys, &inval_phys)
                    });
                    incrementally_retained = true;
                }
            }
            if !incrementally_retained {
                if !self.entries.is_empty()
                    && let Some(perf) = &self.perf
                {
                    perf.phys_range_clears.fetch_add(1, Ordering::Relaxed);
                }
                self.entries.clear();
            }
            self.gmmu_gen = cur_gmmu;
            self.host_epoch = cur_host;
        }
        let key = (gpu_va.get(), len.get());
        if let Some(cached) = self.entries.get(&key) {
            if let Some(perf) = &self.perf {
                perf.phys_range_hits.fetch_add(1, Ordering::Relaxed);
            }
            return Ok(Arc::clone(cached));
        }
        let t0 = self.perf.as_ref().and_then(|p| p.start_timer());
        let mut phys_ranges = Vec::new();
        bus.resolve_gpu_physical_ranges(gpu_va, len, &mut phys_ranges)?;
        normalize_phys_ranges(&mut phys_ranges);
        let arc: Arc<[(u64, u64)]> = Arc::from(phys_ranges);
        if cur_gmmu.is_some() || cur_host.is_some() {
            if self.entries.len() >= MAX_PHYS_RANGE_CACHE_ENTRIES {
                if let Some(perf) = &self.perf {
                    perf.phys_range_clears.fetch_add(1, Ordering::Relaxed);
                }
                self.entries.clear();
            }
            self.entries.insert(key, Arc::clone(&arc));
        }
        if let Some(perf) = &self.perf {
            perf.phys_range_misses.fetch_add(1, Ordering::Relaxed);
            Vk3dPerfAtomics::add_ns_opt(&perf.phys_range_ns, t0);
        }
        Ok(arc)
    }
}

/// Thread-safe handle for zero-copy VRAM-to-swapchain presentation hosted on [`VkMaxwell3dSink`]'s
/// single Vulkan owner thread.
#[derive(Clone)]
pub struct VkMaxwell3dPresentHandle {
    worker_tx: Arc<Mutex<Option<SyncSender<WorkerMsg>>>>,
    shader_builds: Arc<ShaderBuildCounters>,
    swapchain_stats: Arc<Mutex<SwapchainPresentStats>>,
}

impl fmt::Debug for VkMaxwell3dPresentHandle {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("VkMaxwell3dPresentHandle")
            .field("stats", &self.stats())
            .finish_non_exhaustive()
    }
}

impl VkMaxwell3dPresentHandle {
    fn current_worker_tx(&self) -> Option<SyncSender<WorkerMsg>> {
        self.worker_tx
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .clone()
    }

    /// Attempts to present a live resident Color RT covering `phys_ranges` (`width x height`)
    /// directly from VRAM onto the hosted swapchain without CPU readback or swizzle.
    ///
    /// Returns `Ok(true)` if presented from VRAM (or cleanly skipped on `0x0` minimized window),
    /// or `Ok(false)` when no matching live resident Color RT exists so the caller can fall back
    /// to CPU upload via [`Self::present_rgba8_fallback`].
    pub fn try_present_resident(
        &self,
        phys_ranges: Vec<(u64, u64)>,
        width: u32,
        height: u32,
        flip_v: bool,
    ) -> Result<bool, VkBackendError> {
        self.try_present_resident_cropped(phys_ranges, width, height, None, flip_v)
    }

    /// Attempts to present a live resident Color RT covering `phys_ranges` (`width x height`),
    /// optionally cropped to `[x, y, crop_w, crop_h]` in GPU VRAM before present passes.
    pub fn try_present_resident_cropped(
        &self,
        mut phys_ranges: Vec<(u64, u64)>,
        width: u32,
        height: u32,
        crop: Option<[u32; 4]>,
        flip_v: bool,
    ) -> Result<bool, VkBackendError> {
        normalize_phys_ranges(&mut phys_ranges);
        if phys_ranges.is_empty() || width == 0 || height == 0 {
            return Ok(false);
        }
        let Some(tx) = self.current_worker_tx() else {
            return Ok(false);
        };
        let (reply_tx, reply_rx) = mpsc::sync_channel(1);
        tx.send(WorkerMsg::TryPresentResident {
            phys_ranges,
            width,
            height,
            crop,
            flip_v,
            reply: reply_tx,
        })
        .map_err(|_| VkBackendError::SwapchainStateViolation("vk_worker_disconnected"))?;
        reply_rx
            .recv()
            .map_err(|_| VkBackendError::SwapchainStateViolation("vk_worker_disconnected"))?
    }

    /// Uploads canonical `RGBA8` pixels from CPU RAM onto the hosted swapchain (fallback path when
    /// the presented surface is not resident in VRAM).
    pub fn present_rgba8_fallback(
        &self,
        src_rgba: Vec<u8>,
        src_w: u32,
        src_h: u32,
        flip_v: bool,
    ) -> Result<(), VkBackendError> {
        let tx = self
            .current_worker_tx()
            .ok_or(VkBackendError::SwapchainStateViolation(
                "vk_worker_disconnected",
            ))?;
        let (reply_tx, reply_rx) = mpsc::sync_channel(1);
        tx.send(WorkerMsg::PresentRgba8Fallback {
            src_rgba,
            src_w,
            src_h,
            flip_v,
            reply: reply_tx,
        })
        .map_err(|_| VkBackendError::SwapchainStateViolation("vk_worker_disconnected"))?;
        reply_rx
            .recv()
            .map_err(|_| VkBackendError::SwapchainStateViolation("vk_worker_disconnected"))?
    }

    /// Changes filter, anti-aliasing, sharpness and aspect ratio of the hosted window while the
    /// game runs, and repaints the last frame with them.
    pub fn set_display(&self, display: DisplayConfig) -> Result<(), VkBackendError> {
        let tx = self
            .current_worker_tx()
            .ok_or(VkBackendError::SwapchainStateViolation(
                "vk_worker_disconnected",
            ))?;
        let (reply_tx, reply_rx) = mpsc::sync_channel(1);
        tx.send(WorkerMsg::SetWindowDisplay {
            display,
            reply: reply_tx,
        })
        .map_err(|_| VkBackendError::SwapchainStateViolation("vk_worker_disconnected"))?;
        reply_rx
            .recv()
            .map_err(|_| VkBackendError::SwapchainStateViolation("vk_worker_disconnected"))?
    }

    /// Returns how many shader pipelines are building and were built in this session.
    #[must_use]
    pub fn shader_builds(&self) -> ShaderBuildSnapshot {
        self.shader_builds.snapshot()
    }

    /// Captures a canonical `RGBA8` screenshot of the most recently presented swapchain frame.
    pub fn capture_screenshot(&self) -> Result<PresentedScreenshot, VkBackendError> {
        let tx = self
            .current_worker_tx()
            .ok_or(VkBackendError::SwapchainStateViolation(
                "vk_worker_disconnected",
            ))?;
        let (reply_tx, reply_rx) = mpsc::sync_channel(1);
        tx.send(WorkerMsg::CaptureWindowScreenshot { reply: reply_tx })
            .map_err(|_| VkBackendError::SwapchainStateViolation("vk_worker_disconnected"))?;
        reply_rx
            .recv()
            .map_err(|_| VkBackendError::SwapchainStateViolation("vk_worker_disconnected"))?
    }

    /// Returns a snapshot of cumulative presentation telemetry for the hosted swapchain.
    #[must_use]
    pub fn stats(&self) -> SwapchainPresentStats {
        self.swapchain_stats
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .clone()
    }
}

#[derive(Debug, Clone)]
struct DirtySsboRecord {
    entry_base: u64,
    /// Sorted, disjoint, non-adjacent page-aligned `[off_pg, end_pg)` spans within `entry_base`.
    dirty_spans: Vec<(u64, u64)>,
    content_id: u64,
    /// Exact Puller `WorkSeq` of the latest GPU write covering this SSBO (used to guard async
    /// early landing against races with newer Puller dispatches).
    write_seq: u64,
    /// Temporarily blocks CPU write overlays while `VulkanWorker` commits an early landing.
    block_overlays: bool,
    /// Exact `(va_offset_in_entry, seg_paddr, seg_len)` segments covering ONLY `dirty_spans`.
    phys_segments: Arc<[(u64, u64, u64)]>,
    /// Flat `(seg_paddr, seg_len)` projection of `phys_segments` for fast overlap checks.
    phys_ranges: Arc<[(u64, u64)]>,
    pending_overlays: Vec<(u64, Vec<u8>)>,
}

/// Returns the sub-intervals of `[off_pg, end_pg)` not already covered by sorted disjoint `existing`.
fn subtract_dirty_spans(off_pg: u64, end_pg: u64, existing: &[(u64, u64)]) -> Vec<(u64, u64)> {
    if off_pg >= end_pg {
        return Vec::new();
    }
    let mut cur = off_pg;
    let mut missing = Vec::new();
    for &(s, e) in existing {
        if e <= cur {
            continue;
        }
        if s >= end_pg {
            break;
        }
        if s > cur {
            missing.push((cur, s));
        }
        cur = cur.max(e);
        if cur >= end_pg {
            break;
        }
    }
    if cur < end_pg {
        missing.push((cur, end_pg));
    }
    missing
}

/// Inserts sorted/unsorted `[s, e)` spans into sorted disjoint `dst`, merging only touching or
/// overlapping intervals (never bridging clean gaps).
fn merge_disjoint_dirty_spans(dst: &mut Vec<(u64, u64)>, add: &[(u64, u64)]) {
    dst.extend(add.iter().copied().filter(|&(s, e)| s < e));
    if dst.len() <= 1 {
        return;
    }
    dst.sort_unstable();
    let mut w = 0usize;
    for r in 1..dst.len() {
        if let (Some(&(s, e)), Some(&(_, cur_end))) = (dst.get(r), dst.get(w)) {
            if s <= cur_end {
                if let Some(slot) = dst.get_mut(w) {
                    slot.1 = cur_end.max(e);
                }
            } else {
                w = w.saturating_add(1);
                if let Some(slot) = dst.get_mut(w) {
                    *slot = (s, e);
                }
            }
        }
    }
    dst.truncate(w.saturating_add(1));
}

const MAX_PENDING_SSBO_OVERLAYS: usize = 16_384;
const MAX_COALESCED_SSBO_OVERLAY_BYTES: usize = 65_536;

fn merge_pending_overlays(
    mut spans: Vec<(usize, Vec<u8>)>,
    overlays: &[(u64, Vec<u8>)],
) -> Vec<(usize, Vec<u8>)> {
    if overlays.is_empty() {
        return spans;
    }
    spans.reserve(overlays.len());
    for (off, bytes) in overlays {
        if !bytes.is_empty()
            && let Ok(off_usize) = usize::try_from(*off)
        {
            spans.push((off_usize, bytes.clone()));
        }
    }
    spans
}

/// Shared lock-free-checked index of GPU-dirty writable resident SSBOs whose latest bytes live on
/// the Vulkan worker and must be landed before overlapping bus reads/writes or CPU resume.
/// Producer `image_id` namespace for GPU-dirty resident SSBOs (high generation bit keeps it
/// strictly disjoint from [`ResidentSurfaceTable`] image IDs).
#[must_use]
const fn ssbo_producer_id(content_id: u64) -> u64 {
    (0x8000_0000u64 << 32) | (content_id & 0xFFFF_FFFF)
}

struct DirtySsboIndex {
    count: AtomicU64,
    mutation_gen: AtomicU64,
    phys_bbox_min: AtomicU64,
    phys_bbox_max: AtomicU64,
    va_bbox_min: AtomicU64,
    va_bbox_max: AtomicU64,
    bus_lands: AtomicU64,
    host_lands: AtomicU64,
    has_pending_syncs: AtomicBool,
    has_pending_overlays: AtomicBool,
    has_read_history: AtomicBool,
    overlay_hits: AtomicU64,
    overlay_fallbacks: AtomicU64,
    records: Mutex<Vec<DirtySsboRecord>>,
    pending_host_syncs: Mutex<Vec<SsboReadback>>,
    read_history_bases: Mutex<FxHashSet<u64>>,
}

impl Default for DirtySsboIndex {
    fn default() -> Self {
        Self {
            count: AtomicU64::new(0),
            mutation_gen: AtomicU64::new(1),
            phys_bbox_min: AtomicU64::new(u64::MAX),
            phys_bbox_max: AtomicU64::new(0),
            va_bbox_min: AtomicU64::new(u64::MAX),
            va_bbox_max: AtomicU64::new(0),
            bus_lands: AtomicU64::new(0),
            host_lands: AtomicU64::new(0),
            has_pending_syncs: AtomicBool::new(false),
            has_pending_overlays: AtomicBool::new(false),
            has_read_history: AtomicBool::new(false),
            overlay_hits: AtomicU64::new(0),
            overlay_fallbacks: AtomicU64::new(0),
            records: Mutex::new(Vec::new()),
            pending_host_syncs: Mutex::new(Vec::new()),
            read_history_bases: Mutex::new(FxHashSet::default()),
        }
    }
}

impl DirtySsboIndex {
    fn recompute_bboxes(&self, records: &[DirtySsboRecord]) {
        self.mutation_gen.fetch_add(1, Ordering::Release);
        let mut p_lo = u64::MAX;
        let mut p_hi = 0u64;
        let mut v_lo = u64::MAX;
        let mut v_hi = 0u64;
        for rec in records {
            for &(s, e) in &rec.dirty_spans {
                if e > s {
                    let va = rec.entry_base.saturating_add(s);
                    v_lo = v_lo.min(va);
                    v_hi = v_hi.max(rec.entry_base.saturating_add(e));
                }
            }
            for &(pa, len) in rec.phys_ranges.iter() {
                if len > 0 {
                    p_lo = p_lo.min(pa);
                    p_hi = p_hi.max(pa.saturating_add(len));
                }
            }
        }
        self.phys_bbox_min.store(p_lo, Ordering::Release);
        self.phys_bbox_max.store(p_hi, Ordering::Release);
        self.va_bbox_min.store(v_lo, Ordering::Release);
        self.va_bbox_max.store(v_hi, Ordering::Release);
    }

    fn widen_va_bbox(&self, va: u64, len: u64) {
        if len > 0 {
            self.va_bbox_min.fetch_min(va, Ordering::AcqRel);
            self.va_bbox_max
                .fetch_max(va.saturating_add(len), Ordering::AcqRel);
        }
    }

    fn count(&self) -> u64 {
        self.count.load(Ordering::Acquire)
    }

    fn bus_lands(&self) -> u64 {
        self.bus_lands.load(Ordering::Relaxed)
    }

    fn host_lands(&self) -> u64 {
        self.host_lands.load(Ordering::Relaxed)
    }

    fn has_pending_syncs(&self) -> bool {
        self.has_pending_syncs.load(Ordering::Acquire)
    }

    fn has_pending_overlays(&self) -> bool {
        self.has_pending_overlays.load(Ordering::Acquire)
    }

    fn record_read_history(&self, entry_base: u64) {
        let mut guard = self
            .read_history_bases
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        if guard.insert(entry_base) {
            self.has_read_history.store(true, Ordering::Release);
        }
    }

    fn is_in_read_history(&self, entry_base: u64) -> bool {
        if !self.has_read_history.load(Ordering::Acquire) {
            return false;
        }
        let guard = self
            .read_history_bases
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        guard.contains(&entry_base)
    }

    fn try_record_overlays(&self, writes: &[(u64, &[u8])]) -> bool {
        if writes.is_empty() || self.count.load(Ordering::Acquire) == 0 {
            self.overlay_fallbacks.fetch_add(1, Ordering::Relaxed);
            return false;
        }
        let mut guard = self.records.lock().unwrap_or_else(PoisonError::into_inner);
        let mut total_existing: usize = guard.iter().map(|r| r.pending_overlays.len()).sum();
        let mut staged: Vec<(usize, u64, &[u8])> = Vec::with_capacity(writes.len());
        let mut tail_span: Vec<Option<(u64, usize)>> = guard
            .iter()
            .map(|r| r.pending_overlays.last().map(|(o, b)| (*o, b.len())))
            .collect();

        for &(pa, bytes) in writes {
            if bytes.is_empty() {
                continue;
            }
            let mut cur_pa = pa;
            let mut rem = bytes;
            while !rem.is_empty() {
                let mut hit: Option<(usize, u64, usize)> = None;
                let mut ambiguous = false;
                for (idx, rec) in guard.iter().enumerate() {
                    for &(seg_off, seg_pa, seg_len) in rec.phys_segments.iter() {
                        let seg_end = seg_pa.saturating_add(seg_len);
                        if cur_pa >= seg_pa && cur_pa < seg_end {
                            if rec.block_overlays {
                                self.overlay_fallbacks.fetch_add(1, Ordering::Relaxed);
                                return false;
                            }
                            if hit.is_some() {
                                ambiguous = true;
                                break;
                            }
                            let in_seg = cur_pa.saturating_sub(seg_pa);
                            let avail = usize::try_from(seg_len.saturating_sub(in_seg))
                                .unwrap_or(usize::MAX)
                                .min(rem.len());
                            hit = Some((idx, seg_off.saturating_add(in_seg), avail));
                            break;
                        }
                    }
                    if ambiguous {
                        break;
                    }
                }
                let Some((idx, rel_off, take)) = hit else {
                    self.overlay_fallbacks.fetch_add(1, Ordering::Relaxed);
                    return false;
                };
                if ambiguous || take == 0 {
                    self.overlay_fallbacks.fetch_add(1, Ordering::Relaxed);
                    return false;
                }
                let (Some((chunk, rest)), Some(tail)) =
                    (rem.split_at_checked(take), tail_span.get_mut(idx))
                else {
                    self.overlay_fallbacks.fetch_add(1, Ordering::Relaxed);
                    return false;
                };
                if let Some((last_off, last_len)) = *tail
                    && last_off.saturating_add(last_len as u64) == rel_off
                    && last_len.saturating_add(take) <= MAX_COALESCED_SSBO_OVERLAY_BYTES
                {
                    *tail = Some((last_off, last_len.saturating_add(take)));
                } else {
                    total_existing = total_existing.saturating_add(1);
                    if total_existing > MAX_PENDING_SSBO_OVERLAYS {
                        self.overlay_fallbacks.fetch_add(1, Ordering::Relaxed);
                        return false;
                    }
                    *tail = Some((rel_off, take));
                }
                staged.push((idx, rel_off, chunk));
                cur_pa = cur_pa.saturating_add(take as u64);
                rem = rest;
            }
        }
        if staged.is_empty() {
            return true;
        }
        for (idx, rel_off, chunk) in staged {
            let Some(record) = guard.get_mut(idx) else {
                continue;
            };
            let overlays = &mut record.pending_overlays;
            // Coalesce sequential appends or exact-range overwrites against the last 4 entries
            // so interleaved struct writes do not blow the pending overlay cap.
            let mut merged = false;
            for (prev_off, prev_bytes) in overlays.iter_mut().rev().take(4) {
                if *prev_off == rel_off && prev_bytes.len() == chunk.len() {
                    prev_bytes.copy_from_slice(chunk);
                    merged = true;
                    break;
                }
                if prev_off.saturating_add(prev_bytes.len() as u64) == rel_off
                    && prev_bytes.len().saturating_add(chunk.len())
                        <= MAX_COALESCED_SSBO_OVERLAY_BYTES
                {
                    prev_bytes.extend_from_slice(chunk);
                    merged = true;
                    break;
                }
            }
            if !merged {
                overlays.push((rel_off, chunk.to_vec()));
            }
        }
        self.has_pending_overlays.store(true, Ordering::Release);
        self.overlay_hits.fetch_add(1, Ordering::Relaxed);
        true
    }

    fn take_overlays_for(&self, content_id: u64) -> Vec<(u64, Vec<u8>)> {
        if !self.has_pending_overlays.load(Ordering::Acquire) {
            return Vec::new();
        }
        let mut guard = self.records.lock().unwrap_or_else(PoisonError::into_inner);
        let mut taken = Vec::new();
        if let Some(rec) = guard.iter_mut().find(|r| r.content_id == content_id) {
            taken = std::mem::take(&mut rec.pending_overlays);
        }
        let any_left = guard.iter().any(|r| !r.pending_overlays.is_empty());
        self.has_pending_overlays.store(any_left, Ordering::Release);
        taken
    }

    fn mutation_gen(&self) -> u64 {
        self.mutation_gen.load(Ordering::Acquire)
    }

    fn clone_dirty_spans(&self, content_id: u64) -> Vec<(u64, u64)> {
        if self.count.load(Ordering::Acquire) == 0 {
            return Vec::new();
        }
        let guard = self.records.lock().unwrap_or_else(PoisonError::into_inner);
        guard
            .iter()
            .find(|r| r.content_id == content_id)
            .map_or_else(Vec::new, |r| r.dirty_spans.clone())
    }

    fn set_write_seq_and_clone_phys(
        &self,
        content_id: u64,
        write_seq: u64,
    ) -> Option<Arc<[(u64, u64)]>> {
        let mut guard = self.records.lock().unwrap_or_else(PoisonError::into_inner);
        let rec = guard.iter_mut().find(|r| r.content_id == content_id)?;
        rec.write_seq = rec.write_seq.max(write_seq);
        Some(Arc::clone(&rec.phys_ranges))
    }

    fn begin_early_land(
        &self,
        content_id: u64,
        expected_write_seq: u64,
    ) -> Option<EarlyLandTarget> {
        let mut guard = self.records.lock().unwrap_or_else(PoisonError::into_inner);
        let rec = guard.iter_mut().find(|r| r.content_id == content_id)?;
        if rec.write_seq != expected_write_seq || !rec.pending_overlays.is_empty() {
            return None;
        }
        rec.block_overlays = true;
        Some((rec.entry_base, Arc::clone(&rec.phys_segments)))
    }

    fn finish_early_land(&self, content_id: u64, expected_write_seq: u64, landed: bool) {
        let mut landed_base: Option<u64> = None;
        {
            let mut guard = self.records.lock().unwrap_or_else(PoisonError::into_inner);
            if let Some(pos) = guard.iter().position(|r| r.content_id == content_id) {
                let matches_seq = guard
                    .get(pos)
                    .is_some_and(|r| r.write_seq == expected_write_seq);
                if landed && matches_seq {
                    let removed = guard.swap_remove(pos);
                    landed_base = Some(removed.entry_base);
                    self.recompute_bboxes(&guard);
                    self.count.store(guard.len() as u64, Ordering::Release);
                    let any_left = guard.iter().any(|r| !r.pending_overlays.is_empty());
                    self.has_pending_overlays.store(any_left, Ordering::Release);
                } else if let Some(slot) = guard.get_mut(pos) {
                    slot.block_overlays = false;
                }
            }
        }
        if let Some(entry_base) = landed_base {
            self.push_host_sync(entry_base, Vec::new());
        }
    }

    fn insert_dirty_spans(
        &self,
        entry_base: u64,
        content_id: u64,
        write_seq: u64,
        add_spans: &[(u64, u64)],
        add_segments: &[(u64, u64, u64)],
    ) -> (Vec<(u64, u64)>, u64) {
        let mut guard = self.records.lock().unwrap_or_else(PoisonError::into_inner);
        for &(s, e) in add_spans {
            if e > s {
                self.widen_va_bbox(entry_base.saturating_add(s), e.saturating_sub(s));
            }
        }
        for &(_, pa, len) in add_segments {
            if len > 0 {
                self.phys_bbox_min.fetch_min(pa, Ordering::AcqRel);
                self.phys_bbox_max
                    .fetch_max(pa.saturating_add(len), Ordering::AcqRel);
            }
        }
        if let Some(rec) = guard.iter_mut().find(|r| r.content_id == content_id) {
            rec.write_seq = rec.write_seq.max(write_seq);
            merge_disjoint_dirty_spans(&mut rec.dirty_spans, add_spans);
            let mut segs: Vec<(u64, u64, u64)> =
                Vec::with_capacity(rec.phys_segments.len().saturating_add(add_segments.len()));
            segs.extend_from_slice(&rec.phys_segments);
            segs.extend_from_slice(add_segments);
            segs.sort_unstable_by_key(|&(va_off, _, _)| va_off);
            let mut ranges: Vec<(u64, u64)> = segs.iter().map(|&(_, pa, len)| (pa, len)).collect();
            normalize_phys_ranges(&mut ranges);
            rec.phys_segments = Arc::from(segs);
            rec.phys_ranges = Arc::from(ranges);
            let spans_clone = rec.dirty_spans.clone();
            let next_gen = self
                .mutation_gen
                .fetch_add(1, Ordering::Release)
                .wrapping_add(1);
            return (spans_clone, next_gen);
        }
        let mut dirty_spans = Vec::with_capacity(add_spans.len());
        merge_disjoint_dirty_spans(&mut dirty_spans, add_spans);
        let mut segs: Vec<(u64, u64, u64)> = add_segments.to_vec();
        segs.sort_unstable_by_key(|&(va_off, _, _)| va_off);
        let mut ranges: Vec<(u64, u64)> = segs.iter().map(|&(_, pa, len)| (pa, len)).collect();
        normalize_phys_ranges(&mut ranges);
        let spans_clone = dirty_spans.clone();
        guard.push(DirtySsboRecord {
            entry_base,
            dirty_spans,
            content_id,
            write_seq,
            block_overlays: false,
            phys_segments: Arc::from(segs),
            phys_ranges: Arc::from(ranges),
            pending_overlays: Vec::new(),
        });
        self.count.store(guard.len() as u64, Ordering::Release);
        let next_gen = self
            .mutation_gen
            .fetch_add(1, Ordering::Release)
            .wrapping_add(1);
        (spans_clone, next_gen)
    }

    fn snapshot_va_spans(&self, out: &mut Vec<(u64, u64)>) -> u64 {
        let guard = self.records.lock().unwrap_or_else(PoisonError::into_inner);
        out.clear();
        for r in guard.iter() {
            for &(s, e) in &r.dirty_spans {
                if e > s {
                    out.push((
                        r.entry_base.saturating_add(s),
                        r.entry_base.saturating_add(e),
                    ));
                }
            }
        }
        let cur_gen = self.mutation_gen.load(Ordering::Acquire);
        drop(guard);
        if out.len() > 1 {
            out.sort_unstable();
            let mut w = 0usize;
            for r in 1..out.len() {
                if let (Some(&(s, e)), Some(&(_, cur_end))) = (out.get(r), out.get(w)) {
                    if s <= cur_end {
                        if let Some(slot) = out.get_mut(w) {
                            slot.1 = cur_end.max(e);
                        }
                    } else {
                        w = w.saturating_add(1);
                        if let Some(slot) = out.get_mut(w) {
                            *slot = (s, e);
                        }
                    }
                }
            }
            out.truncate(w.saturating_add(1));
        }
        cur_gen
    }

    fn overlaps_va(&self, va: u64, len: u64) -> bool {
        if len == 0 || self.count.load(Ordering::Acquire) == 0 {
            return false;
        }
        let end = va.saturating_add(len);
        let lo = self.va_bbox_min.load(Ordering::Acquire);
        let hi = self.va_bbox_max.load(Ordering::Acquire);
        if lo >= hi || end <= lo || va >= hi {
            return false;
        }
        let guard = self.records.lock().unwrap_or_else(PoisonError::into_inner);
        guard.iter().any(|r| {
            r.dirty_spans.iter().any(|&(s, e)| {
                let r_start = r.entry_base.saturating_add(s);
                let r_end = r.entry_base.saturating_add(e);
                va < r_end && r_start < end
            })
        })
    }

    fn sole_overlapping_record(&self, va: u64, len: u64) -> Option<(u64, u64, bool)> {
        if len == 0 || self.count.load(Ordering::Acquire) == 0 {
            return None;
        }
        let end = va.saturating_add(len);
        let lo = self.va_bbox_min.load(Ordering::Acquire);
        let hi = self.va_bbox_max.load(Ordering::Acquire);
        if lo >= hi || end <= lo || va >= hi {
            return None;
        }
        let guard = self.records.lock().unwrap_or_else(PoisonError::into_inner);
        let mut found: Option<(u64, u64, bool)> = None;
        for r in guard.iter() {
            let mut overlaps = false;
            let mut fully_covered = false;
            for &(s, e) in &r.dirty_spans {
                let r_start = r.entry_base.saturating_add(s);
                let r_end = r.entry_base.saturating_add(e);
                if va < r_end && r_start < end {
                    overlaps = true;
                    if va >= r_start && end <= r_end {
                        fully_covered = true;
                    }
                }
            }
            if overlaps {
                if found.is_some() {
                    return None;
                }
                found = Some((r.entry_base, r.content_id, fully_covered));
            }
        }
        found
    }

    fn overlaps_phys(&self, phys_ranges: &[(u64, u64)]) -> bool {
        if phys_ranges.is_empty() || self.count.load(Ordering::Acquire) == 0 {
            return false;
        }
        let lo = self.phys_bbox_min.load(Ordering::Acquire);
        let hi = self.phys_bbox_max.load(Ordering::Acquire);
        if lo >= hi
            || !phys_ranges
                .iter()
                .any(|&(s, l)| l > 0 && s < hi && s.saturating_add(l) > lo)
        {
            return false;
        }
        let guard = self.records.lock().unwrap_or_else(PoisonError::into_inner);
        guard.iter().any(|r| {
            phys_ranges
                .iter()
                .filter(|&&(_, len)| len > 0)
                .any(|&(start, len)| {
                    let end = start.saturating_add(len);
                    let idx = r
                        .phys_ranges
                        .partition_point(|&(rs, rl)| rs.saturating_add(rl) <= start);
                    r.phys_ranges.get(idx).is_some_and(|&(rs, _)| rs < end)
                })
        })
    }

    fn retain_non_overlapping_pages(&self, pages: &mut Vec<PageIndex>) {
        if pages.is_empty() || self.count.load(Ordering::Acquire) == 0 {
            return;
        }
        let lo = self.phys_bbox_min.load(Ordering::Acquire);
        let hi = self.phys_bbox_max.load(Ordering::Acquire);
        if lo >= hi
            || !pages.iter().any(|&pg| {
                let s = pg.get().wrapping_shl(12);
                s < hi && s.saturating_add(0x1000) > lo
            })
        {
            return;
        }
        let guard = self.records.lock().unwrap_or_else(PoisonError::into_inner);
        pages.retain(|&pg| {
            let s = pg.get().wrapping_shl(12);
            let e = s.saturating_add(0x1000);
            if s >= hi || e <= lo {
                return true;
            }
            !guard.iter().any(|r| {
                let idx = r
                    .phys_ranges
                    .partition_point(|&(rs, rl)| rs.saturating_add(rl) <= s);
                r.phys_ranges.get(idx).is_some_and(|&(rs, _)| rs < e)
            })
        });
    }

    fn take_overlapping_phys(&self, phys_ranges: &[(u64, u64)]) -> Vec<DirtySsboRecord> {
        if phys_ranges.is_empty() || self.count.load(Ordering::Acquire) == 0 {
            return Vec::new();
        }
        let mut guard = self.records.lock().unwrap_or_else(PoisonError::into_inner);
        let mut matched = Vec::new();
        let mut i = 0;
        while let Some(record) = guard.get(i) {
            if ranges_overlap(&record.phys_ranges, phys_ranges) {
                matched.push(guard.swap_remove(i));
            } else {
                i = i.saturating_add(1);
            }
        }
        if !matched.is_empty() {
            self.recompute_bboxes(&guard);
        }
        self.count.store(guard.len() as u64, Ordering::Release);
        let any_left = guard.iter().any(|r| !r.pending_overlays.is_empty());
        self.has_pending_overlays.store(any_left, Ordering::Release);
        matched
    }

    fn take_all(&self) -> Vec<DirtySsboRecord> {
        if self.count.load(Ordering::Acquire) == 0 {
            return Vec::new();
        }
        let mut guard = self.records.lock().unwrap_or_else(PoisonError::into_inner);
        let taken = std::mem::take(&mut *guard);
        if !taken.is_empty() {
            self.mutation_gen.fetch_add(1, Ordering::Release);
        }
        self.phys_bbox_min.store(u64::MAX, Ordering::Release);
        self.phys_bbox_max.store(0, Ordering::Release);
        self.va_bbox_min.store(u64::MAX, Ordering::Release);
        self.va_bbox_max.store(0, Ordering::Release);
        self.count.store(0, Ordering::Release);
        self.has_pending_overlays.store(false, Ordering::Release);
        taken
    }

    /// Restores dirty SSBO records taken by `take_overlapping_phys` or `take_all` when the
    /// synchronous worker readback fails before completing, preventing silent loss of GPU writes.
    fn restore_records(&self, records: Vec<DirtySsboRecord>) {
        if records.is_empty() {
            return;
        }
        let mut guard = self.records.lock().unwrap_or_else(PoisonError::into_inner);
        for rec in records {
            if let Some(existing) = guard.iter_mut().find(|r| r.content_id == rec.content_id) {
                merge_disjoint_dirty_spans(&mut existing.dirty_spans, &rec.dirty_spans);
                let mut segs: Vec<(u64, u64, u64)> = Vec::with_capacity(
                    existing
                        .phys_segments
                        .len()
                        .saturating_add(rec.phys_segments.len()),
                );
                segs.extend_from_slice(&existing.phys_segments);
                segs.extend_from_slice(&rec.phys_segments);
                segs.sort_unstable_by_key(|&(va_off, _, _)| va_off);
                segs.dedup();
                let mut ranges: Vec<(u64, u64)> =
                    segs.iter().map(|&(_, pa, len)| (pa, len)).collect();
                normalize_phys_ranges(&mut ranges);
                existing.phys_segments = Arc::from(segs);
                existing.phys_ranges = Arc::from(ranges);
                if !rec.pending_overlays.is_empty() {
                    let mut combined = rec.pending_overlays;
                    combined.append(&mut existing.pending_overlays);
                    existing.pending_overlays = combined;
                }
            } else {
                guard.push(rec);
            }
        }
        self.recompute_bboxes(&guard);
        self.count.store(guard.len() as u64, Ordering::Release);
        let any_overlays = guard.iter().any(|r| !r.pending_overlays.is_empty());
        self.has_pending_overlays
            .store(any_overlays, Ordering::Release);
    }

    fn push_host_sync(&self, entry_base: u64, spans: Vec<(usize, Vec<u8>)>) {
        let mut guard = self
            .pending_host_syncs
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        guard.push((entry_base, spans));
        self.has_pending_syncs.store(true, Ordering::Release);
    }

    fn take_host_syncs(&self) -> Vec<SsboReadback> {
        if !self.has_pending_syncs.load(Ordering::Acquire) {
            return Vec::new();
        }
        let mut guard = self
            .pending_host_syncs
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        self.has_pending_syncs.store(false, Ordering::Release);
        std::mem::take(&mut *guard)
    }
}

/// Thread-safe handle for on-demand landing of dirty resident GPU surfaces (`Lote 3C-1`).
/// Callback invoked by `VulkanWorker` on timeline fence retirement to asynchronously land
/// completed history-predicted eager SSBO readbacks into `HostMemory` iff `work_seq <= max_work_seq`.
pub type EarlySsboLandCallback = dyn Fn(u64, &[(u64, u64, u64)], &[(usize, Vec<u8>)], u64) -> Result<bool, GpuExecError>
    + Send
    + Sync;

#[derive(Clone)]
pub struct VkMaxwell3dLandHandle {
    worker_tx: Arc<Mutex<Option<SyncSender<WorkerMsg>>>>,
    pending_async: Arc<PendingAsyncMsgs>,
    dirty_surfaces: Arc<DirtySurfaceIndex>,
    dirty_ssbos: Arc<DirtySsboIndex>,
    early_ssbo_lander: Arc<Mutex<Option<Arc<EarlySsboLandCallback>>>>,
    has_early_ssbo_lander: Arc<AtomicBool>,
    resident_rt_landings: Arc<AtomicU64>,
    turing_gob_swap: bool,
    perf: Arc<Vk3dPerfAtomics>,
}

impl fmt::Debug for VkMaxwell3dLandHandle {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("VkMaxwell3dLandHandle")
            .field("dirty_surface_count", &self.dirty_surface_count())
            .finish_non_exhaustive()
    }
}

/// Callback type for committing landed dirty surface bytes `(image_id, phys_writes, still_current)`.
pub type ResidentLandCommitFn<'a> =
    dyn FnMut(u64, &[(u64, &[u8])], bool) -> Result<bool, GpuExecError> + 'a;

/// Callback type for re-arming host RO tracking on landed physical ranges, returning
/// `(fresh_page_stamps, fresh_region_write_epoch)` (`#381 [O2]`).
pub type ResidentRearmFn<'a> =
    dyn FnMut(&[(u64, u64)]) -> (Vec<(PageIndex, ContentEpoch)>, Option<u64>) + 'a;

impl VkMaxwell3dLandHandle {
    /// Attaches an asynchronous early-landing callback invoked by `VulkanWorker` when a
    /// history-predicted eager SSBO readback fence retires.
    pub fn attach_early_ssbo_lander(&self, cb: Arc<EarlySsboLandCallback>) {
        *self
            .early_ssbo_lander
            .lock()
            .unwrap_or_else(PoisonError::into_inner) = Some(cb);
        self.has_early_ssbo_lander.store(true, Ordering::Release);
    }

    /// Detaches the asynchronous early-landing callback (called on session teardown).
    pub fn detach_early_ssbo_lander(&self) {
        self.has_early_ssbo_lander.store(false, Ordering::Release);
        *self
            .early_ssbo_lander
            .lock()
            .unwrap_or_else(PoisonError::into_inner) = None;
    }

    /// Returns the current dirty-surface publication generation (lock-free atomic).
    #[must_use]
    pub fn dirty_surface_generation(&self) -> u64 {
        self.dirty_surfaces.generation()
    }

    /// Returns the current number of dirty resident surfaces on the GPU (lock-free atomic).
    #[must_use]
    pub fn dirty_surface_count(&self) -> u64 {
        self.dirty_surfaces.count()
    }

    /// Returns the current number of GPU-dirty resident compute SSBOs (lock-free atomic).
    #[must_use]
    pub fn dirty_ssbo_count(&self) -> u64 {
        self.dirty_ssbos.count()
    }

    /// Returns `true` if any GPU-dirty resident SSBO overlaps `phys_ranges`.
    #[must_use]
    pub fn overlaps_dirty_ssbo_phys_ranges(&self, phys_ranges: &[(u64, u64)]) -> bool {
        self.dirty_ssbos.overlaps_phys(phys_ranges)
    }

    /// Records CPU writes targeting live GPU-dirty SSBO bytes as pending overlays so the next
    /// GPU bind patches them in place instead of forcing a synchronous readback stall.
    /// Returns `false` if any write touches a dirty resident surface, misses tracked dirty SSBO
    /// ranges, aliases multiple dirty SSBOs, or exceeds the overlay cap.
    #[must_use]
    pub fn try_overlay_cpu_writes(&self, writes: &[(u64, &[u8])]) -> bool {
        if writes.is_empty() || self.dirty_ssbos.count() == 0 {
            return false;
        }
        let mut phys_ranges: Vec<(u64, u64)> = Vec::with_capacity(writes.len());
        for &(pa, bytes) in writes {
            if !bytes.is_empty() {
                phys_ranges.push((pa, bytes.len() as u64));
            }
        }
        if phys_ranges.is_empty() {
            return false;
        }
        if self.dirty_surfaces.overlaps(&phys_ranges) {
            self.dirty_ssbos
                .overlay_fallbacks
                .fetch_add(1, Ordering::Relaxed);
            return false;
        }
        self.dirty_ssbos.try_record_overlays(writes)
    }

    /// Lands all GPU-dirty resident SSBOs whose physical backing overlaps `phys_ranges`,
    /// returning `(producer_id, entry_base, phys_ranges, spans)` so the caller commits changed
    /// spans to guest RAM, disarms the producer ownership on `phys_ranges`, and calls
    /// [`Self::record_landed_ssbo_sync`].
    #[expect(
        clippy::type_complexity,
        reason = "returns producer_id, entry_base, backing phys_ranges, and sparse byte diff spans"
    )]
    pub fn readback_overlapping_dirty_ssbos(
        &self,
        phys_ranges: &[(u64, u64)],
        from_host: bool,
    ) -> Result<Vec<(u64, u64, Arc<[(u64, u64, u64)]>, Vec<(usize, Vec<u8>)>)>, GpuExecError> {
        let matched = self.dirty_ssbos.take_overlapping_phys(phys_ranges);
        if matched.is_empty() {
            return Ok(Vec::new());
        }
        if from_host {
            self.dirty_ssbos.host_lands.fetch_add(1, Ordering::Relaxed);
        } else {
            self.dirty_ssbos.bus_lands.fetch_add(1, Ordering::Relaxed);
        }
        let ids: Vec<u64> = matched.iter().map(|r| r.content_id).collect();
        if let Err(err) = self.pending_async.flush_with_shared_tx(&self.worker_tx) {
            self.dirty_ssbos.restore_records(matched);
            return Err(err);
        }
        let tx = {
            let guard = self
                .worker_tx
                .lock()
                .unwrap_or_else(PoisonError::into_inner);
            guard.clone()
        };
        let Some(tx) = tx else {
            self.dirty_ssbos.restore_records(matched);
            return Err(GpuExecError::InvalidSurface("vk_worker_disconnected"));
        };
        let (reply_tx, reply_rx) = mpsc::sync_channel(1);
        if tx
            .send(WorkerMsg::ReadbackDirtySsbos {
                content_ids: Some(ids),
                reply: reply_tx,
            })
            .is_err()
        {
            self.dirty_ssbos.restore_records(matched);
            return Err(GpuExecError::InvalidSurface("vk_worker_disconnected"));
        }
        let diffs = match reply_rx.recv() {
            Ok(Ok(diffs)) => diffs,
            Ok(Err(err)) => {
                self.dirty_ssbos.restore_records(matched);
                return Err(vk_err_to_exec_err(&err));
            }
            Err(_) => {
                self.dirty_ssbos.restore_records(matched);
                return Err(GpuExecError::InvalidSurface("vk_worker_disconnected"));
            }
        };
        let mut out = Vec::with_capacity(matched.len());
        for rec in &matched {
            // Record read history for both CPU host reads (`hl`) and GPU bus reads (`bl`) so
            // `readback_eager=history` prefetches DMA copies ahead of recurring per-frame lands.
            self.dirty_ssbos.record_read_history(rec.entry_base);
            let gpu_spans = diffs
                .iter()
                .find(|(cid, _)| *cid == rec.content_id)
                .map_or_else(Vec::new, |(_, s)| s.clone());
            let spans = merge_pending_overlays(gpu_spans, &rec.pending_overlays);
            out.push((
                ssbo_producer_id(rec.content_id),
                rec.entry_base,
                Arc::clone(&rec.phys_segments),
                spans,
            ));
        }
        Ok(out)
    }

    /// Records a bus-landed dirty SSBO so `SsboContentCache` mirrors its host copy & RO stamps.
    pub fn record_landed_ssbo_sync(&self, entry_base: u64, spans: Vec<(usize, Vec<u8>)>) {
        self.dirty_ssbos.push_host_sync(entry_base, spans);
    }

    /// Returns `true` if any dirty resident surface overlaps `phys_ranges` (fast bbox pre-check).
    #[must_use]
    pub fn overlaps_dirty_phys_ranges(&self, phys_ranges: &[(u64, u64)]) -> bool {
        self.dirty_surfaces.overlaps(phys_ranges)
    }

    /// Non-destructively reads back a live resident Color RT matching `phys_ranges` directly
    /// into linear `RGBA8888` pixels without clearing `dirty_on_gpu` or landing to guest RAM.
    pub fn try_readback_resident_rgba8(
        &self,
        mut phys_ranges: Vec<(u64, u64)>,
        width: u32,
        height: u32,
        crop: Option<[u32; 4]>,
        flip_v: bool,
        force_opaque_alpha: bool,
    ) -> Result<Option<PresentPixels>, VkBackendError> {
        normalize_phys_ranges(&mut phys_ranges);
        if phys_ranges.is_empty() || width == 0 || height == 0 {
            return Ok(None);
        }
        let _ = self.pending_async.flush_with_shared_tx(&self.worker_tx);
        let tx = {
            let guard = self
                .worker_tx
                .lock()
                .unwrap_or_else(PoisonError::into_inner);
            guard.clone()
        };
        let Some(tx) = tx else {
            return Ok(None);
        };
        let (reply_tx, reply_rx) = mpsc::sync_channel(1);
        tx.send(WorkerMsg::ReadbackResidentRgba8 {
            phys_ranges,
            width,
            height,
            crop,
            flip_v,
            force_opaque_alpha,
            reply: reply_tx,
        })
        .map_err(|_| VkBackendError::RecorderStateViolation("vk_worker_disconnected"))?;
        reply_rx
            .recv()
            .map_err(|_| VkBackendError::RecorderStateViolation("vk_worker_disconnected"))?
    }

    /// Records a bus-initiated dirty-surface landing for perf diagnostics.
    pub fn record_bus_land_call(&self) {
        self.perf.land_bus_calls.fetch_add(1, Ordering::Relaxed);
    }

    pub fn record_host_land_call(&self) {
        self.perf.land_host_calls.fetch_add(1, Ordering::Relaxed);
    }

    /// Lands all dirty resident surfaces whose physical backing overlaps `phys_ranges`,
    /// committing guest writes via `commit(image_id, writes, still_current)`.
    pub fn land_overlapping_phys_ranges_with(
        &self,
        phys_ranges: &[(u64, u64)],
        commit: &mut ResidentLandCommitFn<'_>,
    ) -> Result<u64, GpuExecError> {
        if !self.dirty_surfaces.overlaps(phys_ranges) {
            return Ok(0);
        }
        self.land_filtered_with(Some(phys_ranges.to_vec()), commit, None)
    }

    /// Lands all dirty resident surfaces whose physical backing overlaps `phys_ranges`,
    /// committing guest writes via `commit` and renewing RO tracking via `rearm` (`#381 [O2]`).
    pub fn land_overlapping_phys_ranges_with_rearm(
        &self,
        phys_ranges: &[(u64, u64)],
        commit: &mut ResidentLandCommitFn<'_>,
        rearm: &mut ResidentRearmFn<'_>,
    ) -> Result<u64, GpuExecError> {
        if phys_ranges.is_empty() || !self.dirty_surfaces.overlaps(phys_ranges) {
            return Ok(0);
        }
        self.land_filtered_with(Some(phys_ranges.to_vec()), commit, Some(rearm))
    }

    /// Lands all dirty resident surfaces to guest RAM via `commit(image_id, writes, still_current)`.
    pub fn land_all_dirty_surfaces_with(
        &self,
        commit: &mut ResidentLandCommitFn<'_>,
    ) -> Result<u64, GpuExecError> {
        if self.dirty_surface_count() == 0 {
            return Ok(0);
        }
        self.land_filtered_with(None, commit, None)
    }

    /// Lands all dirty resident surfaces to guest RAM via `commit` and renews RO tracking via
    /// `rearm` (`#381 [O2]`).
    pub fn land_all_dirty_surfaces_with_rearm(
        &self,
        commit: &mut ResidentLandCommitFn<'_>,
        rearm: &mut ResidentRearmFn<'_>,
    ) -> Result<u64, GpuExecError> {
        if self.dirty_surface_count() == 0 {
            return Ok(0);
        }
        self.land_filtered_with(None, commit, Some(rearm))
    }

    /// Lands all dirty resident surfaces whose physical backing overlaps `ranges`.
    pub fn land_overlapping_phys_ranges(
        &self,
        ranges: &[(u64, u64)],
        bus: &mut dyn GpuMemoryBus,
    ) -> Result<u64, GpuExecError> {
        self.land_overlapping_phys_ranges_with(ranges, &mut |id, writes, still_current| {
            bus.land_gpu_image_producer_ranges(id, writes, still_current)
        })
    }

    /// Lands all dirty resident surfaces to guest RAM.
    pub fn land_all_dirty_surfaces(&self, bus: &mut dyn GpuMemoryBus) -> Result<u64, GpuExecError> {
        self.land_all_dirty_surfaces_with(&mut |id, writes, still_current| {
            bus.land_gpu_image_producer_ranges(id, writes, still_current)
        })
    }

    fn land_filtered_with(
        &self,
        phys_ranges: Option<Vec<(u64, u64)>>,
        commit: &mut ResidentLandCommitFn<'_>,
        rearm: Option<&mut ResidentRearmFn<'_>>,
    ) -> Result<u64, GpuExecError> {
        let t_land = Instant::now();
        self.perf.vk_land_calls.fetch_add(1, Ordering::Relaxed);
        let res = self.land_filtered_with_inner(phys_ranges, commit, rearm);
        Vk3dPerfAtomics::add_ns(&self.perf.vk_land_ns, t_land);
        res
    }

    fn land_filtered_with_inner(
        &self,
        phys_ranges: Option<Vec<(u64, u64)>>,
        commit: &mut ResidentLandCommitFn<'_>,
        mut rearm: Option<&mut ResidentRearmFn<'_>>,
    ) -> Result<u64, GpuExecError> {
        self.pending_async.flush_with_shared_tx(&self.worker_tx)?;
        let tx = {
            let guard = self
                .worker_tx
                .lock()
                .unwrap_or_else(PoisonError::into_inner);
            guard.clone()
        };
        let Some(tx) = tx else {
            return Ok(0);
        };
        let (reply_tx, reply_rx) = mpsc::sync_channel(1);
        if tx
            .send(WorkerMsg::ReadbackDirtySurfaces {
                phys_ranges,
                reply: reply_tx,
            })
            .is_err()
        {
            return Ok(0);
        }
        let readbacks = reply_rx
            .recv()
            .map_err(|_| GpuExecError::InvalidSurface("vk_worker_disconnected"))?
            .map_err(|e| vk_err_to_exec_err(&e))?;

        let mut landed = 0u64;
        for rb in readbacks {
            let mut single_buf = Vec::new();
            let mut multi_bufs: Vec<Vec<u8>> = Vec::new();
            let mut writes: Vec<(u64, &[u8])> = Vec::new();
            if let ResidentSurfacePackingMeta::StorageImage {
                layer_phys_ranges, ..
            } = &rb.packing_meta
            {
                multi_bufs = pack_dirty_storage_image_layers(&rb, self.turing_gob_swap)?;
                for (layer_bytes, phys_list) in multi_bufs.iter().zip(layer_phys_ranges.iter()) {
                    let mut offset = 0usize;
                    for &(phys_start, range_len) in phys_list {
                        if offset >= layer_bytes.len() {
                            break;
                        }
                        let take = usize::try_from(range_len)
                            .unwrap_or(usize::MAX)
                            .min(layer_bytes.len().saturating_sub(offset));
                        if take > 0
                            && let Some(end) = offset.checked_add(take)
                            && let Some(slice) = layer_bytes.get(offset..end)
                        {
                            writes.push((phys_start, slice));
                            offset = end;
                        }
                    }
                }
            } else {
                single_buf = pack_dirty_surface_for_guest(&rb, self.turing_gob_swap)?;
                writes.reserve(rb.key.phys_ranges.len());
                let mut offset = 0usize;
                for &(phys_start, range_len) in rb.key.phys_ranges.iter() {
                    if offset >= single_buf.len() {
                        break;
                    }
                    let take = usize::try_from(range_len)
                        .unwrap_or(usize::MAX)
                        .min(single_buf.len().saturating_sub(offset));
                    if take > 0
                        && let Some(end) = offset.checked_add(take)
                        && let Some(slice) = single_buf.get(offset..end)
                    {
                        writes.push((phys_start, slice));
                        offset = end;
                    }
                }
            }
            let _ = (&single_buf, &multi_bufs);
            let (gen_tx, gen_rx) = mpsc::sync_channel(1);
            let still_current = if tx
                .send(WorkerMsg::CheckProducerGen {
                    image_id: rb.image_id,
                    reply: gen_tx,
                })
                .is_ok()
            {
                gen_rx.recv().ok().flatten() == Some(rb.producer_gen)
            } else {
                false
            };
            let committed = commit(rb.image_id, &writes, still_current)?;
            if committed && still_current {
                let (fresh_page_stamps, fresh_region_write_epoch) =
                    if let Some(rearm_fn) = rearm.as_deref_mut() {
                        let (stamps, epoch) = rearm_fn(&rb.key.phys_ranges);
                        (Arc::from(stamps), epoch)
                    } else {
                        (Arc::from([]), None)
                    };
                let (clean_tx, clean_rx) = mpsc::sync_channel(1);
                if tx
                    .send(WorkerMsg::MarkSurfaceClean {
                        image_id: rb.image_id,
                        expected_producer_gen: rb.producer_gen,
                        fresh_page_stamps,
                        fresh_region_write_epoch,
                        reply: clean_tx,
                    })
                    .is_ok()
                {
                    let _ = clean_rx.recv();
                }
                // Single-thread submit/guest invariant: guest memory writes happen on the same
                // emulation thread that submits GPU work, so `producer_gen` cannot advance between
                // `CheckProducerGen` above and `MarkSurfaceClean` here.
                self.resident_rt_landings.fetch_add(1, Ordering::Relaxed);
                landed = landed.saturating_add(1);
            }
        }
        Ok(landed)
    }
}

#[expect(
    clippy::too_many_lines,
    reason = "packs Color RT, Depth/Stencil ZETA, and Fermi2d surfaces back to guest layout"
)]
fn pack_dirty_surface_for_guest(
    rb: &DirtySurfaceReadback,
    turing_gob_swap: bool,
) -> Result<Vec<u8>, GpuExecError> {
    match &rb.packing_meta {
        ResidentSurfacePackingMeta::Color { rt, .. } => {
            let (pixel_width, format) = rt_pixel_width_and_format(rt)?;
            let row_bytes = pixel_width
                .checked_mul(format.bytes_per_pixel())
                .ok_or(GpuExecError::InvalidSurface("maxwell3d_rt_size_overflow"))?;
            match rt.layout {
                Maxwell3dSurfaceLayout::Linear => {
                    let pitch_usize = usize::try_from(rt.width)
                        .map_err(|_| GpuExecError::InvalidSurface("maxwell3d_rt_size_overflow"))?;
                    let row_usize = usize::try_from(row_bytes)
                        .map_err(|_| GpuExecError::InvalidSurface("maxwell3d_rt_size_overflow"))?;
                    if pitch_usize == row_usize {
                        Ok(rb.color_or_depth_bytes.clone())
                    } else {
                        let total = pitch_usize
                            .checked_mul(usize::try_from(rt.height).unwrap_or(0))
                            .ok_or(GpuExecError::InvalidSurface("maxwell3d_rt_size_overflow"))?;
                        let mut out = vec![0u8; total];
                        for y in 0..usize::try_from(rt.height).unwrap_or(0) {
                            let src_off = y.saturating_mul(row_usize);
                            let dst_off = y.saturating_mul(pitch_usize);
                            if let (Some(src_end), Some(dst_end)) = (
                                src_off.checked_add(row_usize),
                                dst_off.checked_add(row_usize),
                            ) && let (Some(src), Some(dst)) = (
                                rb.color_or_depth_bytes.get(src_off..src_end),
                                out.get_mut(dst_off..dst_end),
                            ) {
                                dst.copy_from_slice(src);
                            }
                        }
                        Ok(out)
                    }
                }
                Maxwell3dSurfaceLayout::BlockLinear {
                    block_height_log2,
                    block_depth_log2,
                } => {
                    let footprint = block_linear_footprint_bytes(
                        row_bytes,
                        rt.height,
                        1,
                        block_height_log2,
                        block_depth_log2,
                    )?;
                    let foot_usize = usize::try_from(footprint.get())
                        .map_err(|_| GpuExecError::InvalidSurface("maxwell3d_rt_size_overflow"))?;
                    let mut swizzled = vec![0u8; foot_usize];
                    let rect = BlockLinearSubrect {
                        surface: BlockLinearSurfaceDesc {
                            width_bytes: row_bytes,
                            height: rt.height,
                            depth: 1,
                            block_height_log2,
                            block_depth_log2,
                        },
                        origin_x_bytes: 0,
                        origin_y: 0,
                        origin_z: 0,
                        extent_x_bytes: row_bytes,
                        num_lines: rt.height,
                        pitch_linear: row_bytes,
                        reverse_linear_rows: false,
                    };
                    swizzle_subrect_with_gob_swap(
                        &mut swizzled,
                        &rb.color_or_depth_bytes,
                        rect,
                        turing_gob_swap,
                    )?;
                    Ok(swizzled)
                }
            }
        }
        ResidentSurfacePackingMeta::DepthStencil { zeta } => {
            let (zeta_fmt, row_bytes, total_usize) = validate_zeta_surface(zeta)?;
            let mut raw_zeta = vec![0u8; total_usize];
            pack_zeta_depth_stencil(
                zeta_fmt,
                &mut raw_zeta,
                Some(rb.color_or_depth_bytes.as_slice()),
                rb.stencil_bytes.as_deref(),
            )?;
            match zeta.layout {
                Maxwell3dSurfaceLayout::Linear => Ok(raw_zeta),
                Maxwell3dSurfaceLayout::BlockLinear {
                    block_height_log2,
                    block_depth_log2,
                } => {
                    let footprint = block_linear_footprint_bytes(
                        row_bytes,
                        zeta.height,
                        1,
                        block_height_log2,
                        block_depth_log2,
                    )?;
                    let foot_usize = usize::try_from(footprint.get()).map_err(|_| {
                        GpuExecError::InvalidSurface("maxwell3d_zeta_size_overflow")
                    })?;
                    let mut swizzled = vec![0u8; foot_usize];
                    let rect = BlockLinearSubrect {
                        surface: BlockLinearSurfaceDesc {
                            width_bytes: row_bytes,
                            height: zeta.height,
                            depth: 1,
                            block_height_log2,
                            block_depth_log2,
                        },
                        origin_x_bytes: 0,
                        origin_y: 0,
                        origin_z: 0,
                        extent_x_bytes: row_bytes,
                        num_lines: zeta.height,
                        pitch_linear: row_bytes,
                        reverse_linear_rows: false,
                    };
                    swizzle_subrect_with_gob_swap(&mut swizzled, &raw_zeta, rect, turing_gob_swap)?;
                    Ok(swizzled)
                }
            }
        }
        ResidentSurfacePackingMeta::Fermi2d { surface, bpp_bytes } => {
            let row_bytes = surface
                .width
                .checked_mul(*bpp_bytes)
                .ok_or(GpuExecError::InvalidSurface("fermi2d_size_overflow"))?;
            let row_usize = usize::try_from(row_bytes)
                .map_err(|_| GpuExecError::InvalidSurface("fermi2d_size_overflow"))?;
            let h_usize = usize::try_from(surface.height)
                .map_err(|_| GpuExecError::InvalidSurface("fermi2d_size_overflow"))?;
            match surface.layout {
                Fermi2dSurfaceLayout::Linear { pitch } => {
                    let pitch_usize = usize::try_from(pitch)
                        .map_err(|_| GpuExecError::InvalidSurface("fermi2d_size_overflow"))?;
                    if pitch_usize == row_usize {
                        Ok(rb.color_or_depth_bytes.clone())
                    } else {
                        let total = pitch_usize
                            .checked_mul(h_usize)
                            .ok_or(GpuExecError::InvalidSurface("fermi2d_size_overflow"))?;
                        let mut out = vec![0u8; total];
                        for y in 0..h_usize {
                            let src_start = y.saturating_mul(row_usize);
                            let dst_start = y.saturating_mul(pitch_usize);
                            let copy_len = row_usize
                                .min(rb.color_or_depth_bytes.len().saturating_sub(src_start))
                                .min(out.len().saturating_sub(dst_start));
                            if let (Some(src), Some(dst)) = (
                                rb.color_or_depth_bytes
                                    .get(src_start..src_start.saturating_add(copy_len)),
                                out.get_mut(dst_start..dst_start.saturating_add(copy_len)),
                            ) {
                                dst.copy_from_slice(src);
                            }
                        }
                        Ok(out)
                    }
                }
                Fermi2dSurfaceLayout::BlockLinear {
                    block_height_log2,
                    block_depth_log2,
                } => {
                    let footprint = block_linear_footprint_bytes(
                        row_bytes,
                        surface.height,
                        1,
                        block_height_log2,
                        block_depth_log2,
                    )?;
                    let foot_usize = usize::try_from(footprint.get())
                        .map_err(|_| GpuExecError::InvalidSurface("fermi2d_size_overflow"))?;
                    let mut swizzled = vec![0u8; foot_usize];
                    let rect = BlockLinearSubrect {
                        surface: BlockLinearSurfaceDesc {
                            width_bytes: row_bytes,
                            height: surface.height,
                            depth: 1,
                            block_height_log2,
                            block_depth_log2,
                        },
                        origin_x_bytes: 0,
                        origin_y: 0,
                        origin_z: 0,
                        extent_x_bytes: row_bytes,
                        num_lines: surface.height,
                        pitch_linear: row_bytes,
                        reverse_linear_rows: false,
                    };
                    swizzle_subrect_with_gob_swap(
                        &mut swizzled,
                        &rb.color_or_depth_bytes,
                        rect,
                        turing_gob_swap,
                    )?;
                    Ok(swizzled)
                }
            }
        }
        ResidentSurfacePackingMeta::StorageImage { .. } => Err(GpuExecError::InvalidSurface(
            "storage_image_uses_layer_packer",
        )),
    }
}

fn pack_dirty_storage_image_layers(
    rb: &DirtySurfaceReadback,
    turing_gob_swap: bool,
) -> Result<Vec<Vec<u8>>, GpuExecError> {
    let ResidentSurfacePackingMeta::StorageImage {
        width,
        height,
        depth,
        array_layers,
        bpp_bytes,
        is_pitch,
        pitch_bytes,
        block_height_log2,
        block_depth_log2,
        ..
    } = &rb.packing_meta
    else {
        return Err(GpuExecError::InvalidSurface("storage_image_meta_mismatch"));
    };
    let row_bytes = width
        .checked_mul(*bpp_bytes)
        .ok_or(GpuExecError::InvalidSurface(
            "maxwell3d_storage_image_overflow",
        ))?;
    let row_usize = usize::try_from(row_bytes)
        .map_err(|_| GpuExecError::InvalidSurface("maxwell3d_storage_image_overflow"))?;
    let h_usize = usize::try_from(*height)
        .map_err(|_| GpuExecError::InvalidSurface("maxwell3d_storage_image_overflow"))?;
    let d_u32 = (*depth).max(1);
    let d_usize = usize::try_from(d_u32)
        .map_err(|_| GpuExecError::InvalidSurface("maxwell3d_storage_image_overflow"))?;
    let slice_linear_bytes = row_usize
        .checked_mul(h_usize)
        .ok_or(GpuExecError::InvalidSurface(
            "maxwell3d_storage_image_overflow",
        ))?;
    let layer_linear_bytes =
        slice_linear_bytes
            .checked_mul(d_usize)
            .ok_or(GpuExecError::InvalidSurface(
                "maxwell3d_storage_image_overflow",
            ))?;
    let layers = usize::try_from((*array_layers).max(1))
        .map_err(|_| GpuExecError::InvalidSurface("maxwell3d_storage_image_overflow"))?;
    let mut out_layers = Vec::with_capacity(layers);
    for layer in 0..layers {
        let start = layer.saturating_mul(layer_linear_bytes);
        let end = start.saturating_add(layer_linear_bytes);
        let linear =
            rb.color_or_depth_bytes
                .get(start..end)
                .ok_or(GpuExecError::InvalidSurface(
                    "maxwell3d_storage_image_overflow",
                ))?;
        if *is_pitch {
            let pitch_usize = usize::try_from(*pitch_bytes).unwrap_or(row_usize);
            if pitch_usize <= row_usize {
                out_layers.push(linear.to_vec());
            } else {
                let total = pitch_usize
                    .checked_mul(h_usize)
                    .and_then(|v| v.checked_mul(d_usize))
                    .ok_or(GpuExecError::InvalidSurface(
                        "maxwell3d_storage_image_overflow",
                    ))?;
                let mut pitched = vec![0u8; total];
                for y in 0..h_usize.saturating_mul(d_usize) {
                    let s0 = y.saturating_mul(row_usize);
                    let d0 = y.saturating_mul(pitch_usize);
                    if let (Some(src), Some(dst)) = (
                        linear.get(s0..s0.saturating_add(row_usize)),
                        pitched.get_mut(d0..d0.saturating_add(row_usize)),
                    ) {
                        dst.copy_from_slice(src);
                    }
                }
                out_layers.push(pitched);
            }
        } else {
            let footprint = block_linear_footprint_bytes(
                row_bytes,
                *height,
                d_u32,
                *block_height_log2,
                *block_depth_log2,
            )?;
            let foot_usize = usize::try_from(footprint.get())
                .map_err(|_| GpuExecError::InvalidSurface("maxwell3d_storage_image_overflow"))?;
            let mut swizzled = vec![0u8; foot_usize];
            for z in 0..d_u32 {
                let z_usize = usize::try_from(z).unwrap_or(0);
                let s0 = z_usize.saturating_mul(slice_linear_bytes);
                let s1 = s0.saturating_add(slice_linear_bytes);
                let slice_bytes = linear.get(s0..s1).ok_or(GpuExecError::InvalidSurface(
                    "maxwell3d_storage_image_overflow",
                ))?;
                let rect = BlockLinearSubrect {
                    surface: BlockLinearSurfaceDesc {
                        width_bytes: row_bytes,
                        height: *height,
                        depth: d_u32,
                        block_height_log2: *block_height_log2,
                        block_depth_log2: *block_depth_log2,
                    },
                    origin_x_bytes: 0,
                    origin_y: 0,
                    origin_z: z,
                    extent_x_bytes: row_bytes,
                    num_lines: *height,
                    pitch_linear: row_bytes,
                    reverse_linear_rows: false,
                };
                swizzle_subrect_with_gob_swap(&mut swizzled, slice_bytes, rect, turing_gob_swap)?;
            }
            out_layers.push(swizzled);
        }
    }
    Ok(out_layers)
}

impl fmt::Debug for VkMaxwell3dSink {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("VkMaxwell3dSink")
            .field("validation", &self.config.validation)
            .field("worker_spawned", &self.worker.is_some())
            .field(
                "worker_alive",
                &self
                    .worker
                    .as_ref()
                    .is_some_and(|w| w.alive.load(Ordering::Acquire)),
            )
            .field("d24_emulated_via_d32", &self.is_d24_emulated_via_d32())
            .field(
                "d24_emulated_via_d32_count",
                &self.d24_emulated_via_d32_count(),
            )
            .finish_non_exhaustive()
    }
}

const _: fn() = || {
    fn assert_send<T: Send>() {}
    assert_send::<VkMaxwell3dSink>();
};

impl VkMaxwell3dSink {
    /// Constructs a new [`VkMaxwell3dSink`] without opening Vulkan or spawning any OS thread.
    #[must_use]
    #[expect(clippy::too_many_lines, reason = "initializes every cache of the sink")]
    pub fn new(config: VkMaxwell3dSinkConfig) -> Self {
        let translate_config =
            TranslateConfig::from_policy_set(&config.policies, ShaderDeviceCaps::default());
        let residency_mode = config.residency_mode;
        let turing_gob_swap = config.turing_gob_swap;
        let has_window_present = config.window_present.is_some();
        let initial_vsync = config
            .window_present
            .as_ref()
            .map_or(VSyncMode::Fifo, |wp| wp.display.vsync);
        let perf = Arc::new(Vk3dPerfAtomics::default());
        perf.set_timing_enabled(true);
        let dirty_ssbos = Arc::new(DirtySsboIndex::default());
        let ssbo_content_cache = SsboContentCache {
            dirty_ssbos: Arc::clone(&dirty_ssbos),
            retain_host_bytes: residency_mode != GpuResidencyMode::Resident,
            hot_page_cooldown_enabled: config.policies.page_rewatch_mode()
                == PageRewatchMode::Learned,
            ..SsboContentCache::default()
        };
        let geom_buffer_cache = GeomBufferCache {
            dirty_ssbos: Arc::clone(&dirty_ssbos),
            ..GeomBufferCache::default()
        };
        let cbuf_arc_pool: CbufArcPool =
            Arc::new(Mutex::new(Vec::with_capacity(MAX_RECYCLED_CBUF_ARCS)));
        let cbuf_read_cache = CbufReadCache {
            dirty_ssbos: Arc::clone(&dirty_ssbos),
            shared_arc_pool: Some(Arc::clone(&cbuf_arc_pool)),
            ..CbufReadCache::default()
        };
        let mut texture_cache =
            TextureDecodeCache::with_residency_and_gob_swap(residency_mode, turing_gob_swap);
        texture_cache.gpu_astc_decode = config.policies.astc_decode_mode() == AstcDecodeMode::Gpu;
        texture_cache.dirty_ssbos = Arc::clone(&dirty_ssbos);
        let worker_tx_shared = Arc::new(Mutex::new(None));
        let pending_async = Arc::new(PendingAsyncMsgs::default());
        let dirty_surfaces = Arc::new(DirtySurfaceIndex::default());
        let early_ssbo_lander: Arc<Mutex<Option<Arc<EarlySsboLandCallback>>>> =
            Arc::new(Mutex::new(None));
        let has_early_ssbo_lander = Arc::new(AtomicBool::new(false));
        let resident_rt_landings = Arc::new(AtomicU64::new(0));
        let cached_land_handle = VkMaxwell3dLandHandle {
            worker_tx: Arc::clone(&worker_tx_shared),
            pending_async: Arc::clone(&pending_async),
            dirty_surfaces: Arc::clone(&dirty_surfaces),
            dirty_ssbos: Arc::clone(&dirty_ssbos),
            early_ssbo_lander: Arc::clone(&early_ssbo_lander),
            has_early_ssbo_lander: Arc::clone(&has_early_ssbo_lander),
            resident_rt_landings: Arc::clone(&resident_rt_landings),
            turing_gob_swap,
            perf: Arc::clone(&perf),
        };
        let mut sink = Self {
            rdc_capture: None,
            config,
            #[cfg(test)]
            allow_d24_unorm_s8: true,
            translate_config,
            device_caps_synced: false,
            synced_device_caps: Arc::new(Mutex::new(None)),
            synced_compute_limits: Arc::new(Mutex::new(None)),
            cached_compute_limits: None,
            worker: None,
            pipelines_evicted: Arc::new(AtomicU64::new(0)),
            pipeline_cache_loaded: Arc::new(AtomicU64::new(0)),
            pipeline_cache_rebuilt: Arc::new(AtomicU64::new(0)),
            pipeline_cache_saved: Arc::new(AtomicU64::new(0)),
            pipeline_cache_save_errors: Arc::new(AtomicU64::new(0)),
            last_pipeline_cache_save_error: Arc::new(Mutex::new(None)),
            ssbo_conservative_dirty_bytes: Arc::new(AtomicU64::new(0)),
            oob_vertex_index_draws: Arc::new(AtomicU64::new(0)),
            ssbo_probed_bytes: 0,
            ssbo_alias_rejects: 0,
            ssbo_bind_range_cap_hits: 0,
            ssbo_cap_logs: Vec::new(),
            ssbo_content_cache,
            geom_buffer_cache,
            cbuf_read_cache,
            texture_cache,
            scratch_buffers: DrawScratchBuffers::default(),
            shader_bytecode_cache: ShaderBytecodeCache::default(),
            shader_translation_cache: FxHashMap::default(),
            shader_translation_fifo: VecDeque::new(),
            null_texture_bindings: Arc::new(AtomicU64::new(0)),
            bindless_heap_null_slots: Arc::new(AtomicU64::new(0)),
            bindless_heap_draws: Arc::new(AtomicU64::new(0)),
            bindless_heap_textures: Arc::new(AtomicU64::new(0)),
            zero_cbuf_bindings: Arc::new(AtomicU64::new(0)),
            d24_emulated_via_d32_count: Arc::new(AtomicU64::new(0)),
            d24_emulated_via_d32: Arc::new(AtomicBool::new(false)),
            dual_src_blend_supported: Arc::new(AtomicBool::new(false)),
            demote_supported: Arc::new(AtomicBool::new(false)),
            storage_image_extended_formats_supported: Arc::new(AtomicBool::new(true)),
            device_local_bytes: Arc::new(AtomicU64::new(0)),
            last_device_local_bytes: u64::MAX,
            depth_fallback_logs: Arc::new(Mutex::new(Vec::new())),
            last_vk_error: None,
            shader_watchdog_reports: 0,
            last_shader_watchdog: None,
            shader_dump: None,
            failed_shader_dump_errors: 0,
            last_failed_shader_dump_error: None,
            work_seq: WorkSeq::new(0),
            worker_tx_shared,
            pending_async,
            dirty_surfaces,
            dirty_ssbos,
            early_ssbo_lander,
            has_early_ssbo_lander,
            eager_ssbo_written_in_submit: false,
            resident_rt_hits: Arc::new(AtomicU64::new(0)),
            resident_rt_misses: Arc::new(AtomicU64::new(0)),
            resident_rt_landings,
            resident_rt_as_tex_hits: Arc::new(AtomicU64::new(0)),
            resident_rt_feedback_copies: Arc::new(AtomicU64::new(0)),
            rt_verify_mismatches: Arc::new(AtomicU64::new(0)),
            rt_verify_skipped: Arc::new(AtomicU64::new(0)),
            resident_2d_blits: Arc::new(AtomicU64::new(0)),
            resident_batch_flushes: Arc::new(AtomicU64::new(0)),
            verify_blit_sink: None,
            phys_range_cache: PhysRangeCache::with_perf(Arc::clone(&perf)),
            rt_alias_valid_cache: Vec::with_capacity(8),
            mirror_epoch: Arc::new(AtomicU64::new(1)),
            topology_epoch: Arc::new(AtomicU64::new(1)),
            land_epoch: Arc::new(AtomicU64::new(1)),
            cached_snapshots: Arc::from([]),
            cached_snap_by_key: FxHashMap::default(),
            cached_snapshot_first_phys: FxHashMap::default(),
            cached_snapshot_phys_ranges: Vec::new(),
            cached_snapshot_phys_min: u64::MAX,
            cached_snapshot_phys_max: 0,
            cached_dirty_snap_indices: Vec::new(),
            cached_snapshot_total_bytes: 0,
            cached_mirror_epoch: 0,
            last_pre_land_mirror_epoch: 0,
            pre_land_under_budget: false,
            pre_land_clean_keys: FxHashSet::default(),
            swapchain_stats: Arc::new(Mutex::new(SwapchainPresentStats::initial(initial_vsync))),
            perf,
            async_error: Arc::new(Mutex::new(None)),
            draw_req_pool: Arc::new(Mutex::new(Vec::with_capacity(MAX_RECYCLED_DRAW_REQS))),
            local_draw_req_pool: Vec::with_capacity(DRAW_REQ_BATCH_XFER),
            compute_req_pool: Arc::new(Mutex::new(Vec::with_capacity(MAX_RECYCLED_COMPUTE_REQS))),
            local_compute_req_pool: Vec::with_capacity(COMPUTE_REQ_BATCH_XFER),
            cbuf_arc_pool,
            preamble_arc_pool: Arc::new(Mutex::new(Vec::with_capacity(MAX_RECYCLED_PREAMBLE_ARCS))),
            local_preamble_arc_pool: Vec::with_capacity(MAX_RECYCLED_PREAMBLE_ARCS),
            recycled_preamble_box: None,
            compute_dummy_target: ActiveSessionKey::single(
                1,
                1,
                MaxwellRtFormat::A8B8G8R8Unorm,
                None,
                Maxwell3dSampleCount::S1,
            ),
            scratch_cbufs: Vec::new(),
            scratch_compute_cbufs: Vec::new(),
            scratch_compute_ssbo_acc: StageSsboAcc::default(),
            scratch_alias_resolved_ends: Vec::new(),
            scratch_alias_spans: Vec::new(),
            scratch_alias_raw: Vec::new(),
            scratch_alias_non_ssbo: Vec::new(),
            scratch_alias_all: Vec::new(),
            scratch_cbuf_ids: Vec::new(),
            scratch_resident_ubos: Vec::new(),
            scratch_blend_states: Vec::new(),
            scratch_resident_rts: Vec::new(),
            scratch_resident_textures: Vec::new(),
            scratch_normal_textures: Vec::new(),
            scratch_vertex_layout: Maxwell3dVertexLayout::default(),
            scratch_vertex_buffers: Vec::new(),
            scratch_resident_vbs: Vec::new(),
            scratch_non_ssbo_ranges: Vec::new(),
            scratch_raw_watched: Vec::new(),
            scratch_raw_watched_regions: Vec::new(),
            scratch_raw_watched_pages: Vec::new(),
            scratch_raw_watched_tex_pages: Vec::new(),
            scratch_raw_watched_desc_words: Vec::new(),
            scratch_compute_tex_phys: Vec::new(),
            scratch_compute_static_pr: Vec::new(),
            scratch_compute_rw_meta: Vec::new(),
            scratch_compute_dirty_rw_targets: Vec::new(),
            scratch_compute_newly_dirty_ssbos: Vec::new(),
            scratch_worker_ssbos: Vec::new(),
            scratch_ctx_rts: Vec::new(),
            scratch_ctx_formats: Vec::new(),
            scratch_rt_keys: Vec::new(),
            scratch_active_write_ranges: Vec::new(),
            scratch_res_tex_bindings: Vec::new(),
            scratch_res_tex_ranges: Vec::new(),
            scratch_ssbo_acc: StageSsboAcc::default(),
            scratch_ssbo_owners: Vec::new(),
            rt_zeta_memo: Vec::new(),
            stage_tex_bank_memo: [FxHashMap::default(), FxHashMap::default()],
            draw_shaders_cache: FxHashMap::default(),
            last_draw_preamble: None,
            local_dirty_ssbo_spans: FxHashMap::default(),
            local_dirty_ssbo_gen: 0,
            descriptor_pool_cache: DescriptorPoolCache::default(),
            submit_seq: 0,
            scratch_tex_handles: Vec::new(),
            resident_write_seq: 0,
            cached_bindless_heap: None,
            cached_land_handle,
        };
        if has_window_present {
            // Spawn the worker immediately so CPU-fallback presents and screenshots work even
            // before the first Maxwell 3D draw/clear arrives.
            let _ = sink.ensure_worker();
        }
        sink
    }

    /// Returns cumulative resident GPU-to-GPU 2D blits executed via [`Self::try_resident_blit_2d`].
    #[must_use]
    pub fn resident_2d_blits(&self) -> u64 {
        self.resident_2d_blits.load(Ordering::Relaxed)
    }

    /// Returns cumulative resident command-buffer batch flushes submitted by the GPU worker.
    #[must_use]
    pub fn resident_batch_flushes(&self) -> u64 {
        self.resident_batch_flushes.load(Ordering::Relaxed)
    }

    /// Flushes any queued asynchronous GPU messages to the Vulkan worker thread.
    pub fn flush_pending_async_msgs(&mut self) -> Result<(), GpuExecError> {
        self.submit_seq = self.submit_seq.wrapping_add(1).max(1);
        self.ssbo_content_cache.on_submit_boundary();
        self.cbuf_read_cache.on_submit_boundary();
        self.descriptor_pool_cache.on_submit_boundary();
        if self.eager_ssbo_written_in_submit {
            self.eager_ssbo_written_in_submit = false;
            self.send_async_worker_msg(WorkerMsg::EndSubmitEagerLand)?;
        }
        if self.pending_async.count.load(Ordering::Acquire) == 0 {
            return Ok(());
        }
        let tx = self.ensure_worker()?.clone();
        self.pending_async.flush_with_tx(&tx).inspect_err(|_| {
            self.last_vk_error = Some(String::from("vk_worker_disconnected"));
        })
    }

    fn send_async_worker_msg(&mut self, msg: WorkerMsg) -> Result<(), GpuExecError> {
        let tx = self.ensure_worker()?.clone();
        self.pending_async.push(msg, &tx).inspect_err(|_| {
            self.last_vk_error = Some(String::from("vk_worker_disconnected"));
        })
    }

    #[inline]
    fn use_general_resident_layout(&self) -> bool {
        self.config.residency_mode == GpuResidencyMode::Resident
            && self.config.policies.feedback_barrier_mode() == FeedbackBarrierMode::General
    }

    fn ensure_worker_flushed(&mut self) -> Result<&SyncSender<WorkerMsg>, GpuExecError> {
        self.flush_pending_async_msgs()?;
        self.ensure_worker()
    }

    /// Flushes any deferred resident command-buffer batch on the Vulkan worker thread.
    pub fn flush_pending_batch(&mut self) -> Result<(), GpuExecError> {
        if self.worker.is_none() {
            return Ok(());
        }
        let (reply_tx, reply_rx) = mpsc::sync_channel(1);
        let send_res = self
            .ensure_worker_flushed()?
            .send(WorkerMsg::FlushPendingBatch { reply: reply_tx });
        if send_res.is_err() {
            self.last_vk_error = Some(String::from("vk_worker_disconnected"));
            return Err(GpuExecError::InvalidSurface("vk_worker_disconnected"));
        }
        self.finish_worker_reply(reply_rx.recv())
    }

    /// Returns `true` if `op` is eligible for resident GPU-to-GPU 2D blit execution.
    #[must_use]
    pub fn can_execute_resident_2d_blit(&self, op: &Maxwell2dBlitOp) -> bool {
        if self.config.residency_mode == GpuResidencyMode::Exact {
            return false;
        }
        if op.src.depth != 1 || op.dst.depth != 1 || op.src.layer != 0 || op.dst.layer != 0 {
            return false;
        }
        let (Ok((src_fmt, _)), Ok((dst_fmt, _))) = (
            map_fermi2d_format_to_vk(op.src.format),
            map_fermi2d_format_to_vk(op.dst.format),
        ) else {
            return false;
        };
        validate_fermi2d_format_class_pair(src_fmt, dst_fmt).is_ok()
            && compute_fermi2d_blit_regions(op).is_ok()
    }

    /// Executes a compute dispatch directly on the 3D Vulkan device and queue so resident Color
    /// RTs (read/written as storage images) and cached SSBOs stay in VRAM with sparse diff readbacks.
    #[expect(
        clippy::too_many_lines,
        reason = "orchestrates resident compute resource binding, alias validation, and sparse GPU writeback"
    )]
    #[expect(
        clippy::similar_names,
        reason = "t_ prefixes name the timer of each phase"
    )]
    pub fn try_resident_compute_dispatch(
        &mut self,
        snapshot: &viberden_gpu_core::KeplerComputeDispatchSnapshot,
        compute_sink: &mut crate::kepler_compute_sink::VkKeplerComputeSink,
        bus: &mut dyn GpuMemoryBus,
    ) -> Result<bool, GpuExecError> {
        use crate::kepler_compute_sink::{
            coalesce_overlapping_compute_ssbos_resident, compute_sampled_tex_type_masks,
            fetch_compute_storage_images_with_resident,
            trim_greedy_compute_ssbos_against_non_ssbos, write_compute_readbacks_to_bus,
        };
        if matches!(
            self.config.residency_mode,
            GpuResidencyMode::Exact | GpuResidencyMode::Verify
        ) {
            return Ok(false);
        }
        if !self.device_caps_synced {
            let sync_target = self.compute_dummy_target;
            self.sync_device_caps(&sync_target)?;
        }
        let synced_cl = if let Some(cl) = self.cached_compute_limits {
            cl
        } else {
            let cl_opt = *self
                .synced_compute_limits
                .lock()
                .unwrap_or_else(PoisonError::into_inner);
            if let Some(cl) = cl_opt {
                self.cached_compute_limits = Some(cl);
                cl
            } else {
                crate::kepler_compute_sink::ComputeDeviceLimits::default()
            }
        };
        compute_sink.sync_caps_from_3d(self.translate_config.device_caps, synced_cl);
        let target = self.compute_dummy_target;

        let timers_enabled = self.perf.timing_enabled();
        let (code, code_hash, isa, tr) =
            compute_sink.prepare_shader_for_resident(snapshot, bus, timers_enabled)?;
        self.ssbo_content_cache.sync_landed_ssbos(bus);
        let t_cb = timers_enabled.then(Instant::now);
        let mut cbufs = std::mem::take(&mut self.scratch_compute_cbufs);
        cbufs.clear();
        let mut cpu_read_cbuf_mask = 0u32;
        for ssbo in &tr.resources.ssbos {
            if let Some(bit) = 1u32.checked_shl(ssbo.cbuf_binding) {
                cpu_read_cbuf_mask |= bit;
            }
        }
        for tex in &tr.resources.textures_2d {
            let slot = tex.cbuf_binding.unwrap_or(snapshot.bindless_cb_slot);
            if let Some(bit) = 1u32.checked_shl(slot) {
                cpu_read_cbuf_mask |= bit;
            }
        }
        for img in &tr.resources.storage_images {
            let slot = img.handle.cbuf_binding.unwrap_or(snapshot.bindless_cb_slot);
            if let Some(bit) = 1u32.checked_shl(slot) {
                cpu_read_cbuf_mask |= bit;
            }
        }
        let mut resident_ubos: Vec<(u32, u64, u64, usize, u64)> = Vec::new();
        let mut cp_cb_read_bytes = 0u64;
        let mut cp_cb_hits = 0u64;
        let mut cp_cb_misses = 0u64;
        let mut cp_cb_dirty = 0u64;
        let cb_res = fetch_compute_cbufs_cached_into(
            &tr.resources,
            snapshot.bindless_cb_slot,
            &snapshot.qmd.constant_buffers,
            cpu_read_cbuf_mask,
            &mut self.ssbo_content_cache,
            Some(&self.dirty_surfaces),
            bus,
            &mut self.cbuf_read_cache,
            Some(compute_sink.zero_cbuf_counter_mut()),
            &mut cbufs,
            &mut resident_ubos,
            &mut cp_cb_read_bytes,
            &mut cp_cb_hits,
            &mut cp_cb_misses,
            &mut cp_cb_dirty,
        );
        if let Err(err) = cb_res {
            cbufs.clear();
            self.scratch_compute_cbufs = cbufs;
            return Err(err);
        }
        {
            let cp = compute_sink.perf_mut();
            cp.cbuf_read_bytes = cp.cbuf_read_bytes.saturating_add(cp_cb_read_bytes);
            cp.cbuf_hits = cp.cbuf_hits.saturating_add(cp_cb_hits);
            cp.cbuf_misses = cp.cbuf_misses.saturating_add(cp_cb_misses);
            cp.cbuf_dirty_bypasses = cp.cbuf_dirty_bypasses.saturating_add(cp_cb_dirty);
            if let Some(t) = t_cb {
                cp.cbuf_ns = cp
                    .cbuf_ns
                    .saturating_add(u64::try_from(t.elapsed().as_nanos()).unwrap_or(u64::MAX));
            }
        }

        // 1. Fetch SSBOs via the 3D sink's unified SsboContentCache (caching both RO and RW SSBOs!).
        let t_ssbo = timers_enabled.then(Instant::now);
        let mut ssbo_acc = std::mem::take(&mut self.scratch_compute_ssbo_acc);
        ssbo_acc.clear();
        let align = self
            .translate_config
            .device_caps
            .effective_ssbo_offset_align();
        let align_mask = u64::from(align).saturating_sub(1);
        let mut resident_rw_meta = std::mem::take(&mut self.scratch_compute_rw_meta);
        resident_rw_meta.clear();
        for ssbo in &tr.resources.ssbos {
            let cbuf_bytes = cbufs
                .iter()
                .find(|(st, slot, _)| *st == ShaderStage::Compute && *slot == ssbo.cbuf_binding)
                .map(|(_, _, data)| data.as_ref())
                .ok_or(GpuExecError::InvalidSurface("maxwell3d_missing_ssbo_cbuf"))?;
            let off = usize::try_from(ssbo.cbuf_byte_offset)
                .map_err(|_| GpuExecError::InvalidSurface("maxwell3d_ssbo_cbuf_oob"))?;
            let end = off
                .checked_add(8)
                .ok_or(GpuExecError::InvalidSurface("maxwell3d_ssbo_cbuf_oob"))?;
            let addr_slice = cbuf_bytes
                .get(off..end)
                .ok_or(GpuExecError::InvalidSurface("maxwell3d_ssbo_cbuf_oob"))?;
            let mut addr_le = [0u8; 8];
            addr_le.copy_from_slice(addr_slice);
            let guest_va = u64::from_le_bytes(addr_le);
            if guest_va == 0 {
                static ZERO_CS_SSBO_4K: std::sync::OnceLock<Arc<Vec<u8>>> =
                    std::sync::OnceLock::new();
                let dummy_len =
                    usize::try_from(u64::from(ssbo.min_byte_range).clamp(4, 4096)).unwrap_or(64);
                let dummy_len = (dummy_len.saturating_add(3)) & !3;
                let zero_buf = ZERO_CS_SSBO_4K.get_or_init(|| Arc::new(vec![0u8; 4096]));
                let mut sb = SsboBytes::shared(
                    Arc::clone(zero_buf),
                    crate::maxwell_3d::NULL_SSBO_CONTENT_ID,
                );
                sb.truncate(dummy_len);
                ssbo_acc
                    .null_slices
                    .push((ShaderStage::Compute, ssbo.binding, sb));
                continue;
            }
            let aligned_base = guest_va & !align_mask;
            let sub_offset = guest_va & align_mask;
            let min_bytes = u64::from(ssbo.min_byte_range)
                .checked_add(sub_offset)
                .ok_or(GpuExecError::InvalidSurface("maxwell3d_ssbo_size_overflow"))?
                .max(4);
            let min_aligned = (min_bytes.saturating_add(3)) & !3;
            let (bytes, cap_hit) = self.ssbo_content_cache.get_or_probe_for_access(
                aligned_base,
                min_bytes,
                u64::from(align),
                ssbo.writable,
                Some(&self.dirty_surfaces),
                Some(&self.perf),
                bus,
            )?;
            ssbo_acc.any_cap_hit |= cap_hit;
            let phys_len = u64::try_from(bytes.len())
                .map_err(|_| GpuExecError::InvalidSurface("maxwell3d_ssbo_size_overflow"))?;
            ssbo_acc.probed_bytes = ssbo_acc.probed_bytes.saturating_add(phys_len);
            let phys_range = viberden_gpu_core::GpuVAddrRange::new(
                GpuVAddr::new(aligned_base),
                ByteLen::new(phys_len),
            )
            .map_err(|_| GpuExecError::InvalidSurface("maxwell3d_ssbo_size_overflow"))?;
            ssbo_acc.ranges.push((phys_range, ssbo.writable));
            ssbo_acc
                .min_ends
                .push(aligned_base.saturating_add(min_aligned.min(phys_len)));
            if ssbo.writable {
                let sub_usize = usize::try_from(sub_offset)
                    .map_err(|_| GpuExecError::InvalidSurface("maxwell3d_ssbo_size_overflow"))?;
                let logical_avail = phys_len.saturating_sub(sub_offset);
                let cta_dim = [
                    u32::from(snapshot.qmd.cta_thread_dim[0]),
                    u32::from(snapshot.qmd.cta_thread_dim[1]),
                    u32::from(snapshot.qmd.cta_thread_dim[2]),
                ];
                let proven_len = ssbo
                    .write_extent
                    .resolve_bytes(cta_dim, Some(snapshot.qmd.cta_raster_dim))
                    .map_or(logical_avail, |reach| reach.min(logical_avail));
                let dirty_len_usize = usize::try_from(proven_len)
                    .map_err(|_| GpuExecError::InvalidSurface("maxwell3d_ssbo_size_overflow"))?;
                ssbo_acc
                    .dirty_spans
                    .push((guest_va, guest_va.saturating_add(proven_len)));
                if bytes.content_id != 0 {
                    let entry_base = aligned_base.saturating_sub(bytes.offset as u64);
                    if let Some(slot) = resident_rw_meta.iter_mut().find(|m| m.0 == ssbo.binding) {
                        *slot = (
                            ssbo.binding,
                            entry_base,
                            bytes.content_id,
                            sub_usize,
                            dirty_len_usize,
                        );
                    } else {
                        resident_rw_meta.push((
                            ssbo.binding,
                            entry_base,
                            bytes.content_id,
                            sub_usize,
                            dirty_len_usize,
                        ));
                    }
                    ssbo_acc.writebacks.push(SsboWritebackEntry {
                        binding: ssbo.binding,
                        guest_va: GpuVAddr::new(guest_va),
                        sub_offset: sub_usize,
                        upload_logical: Vec::new(),
                    });
                } else {
                    let upload_logical = bytes
                        .get(sub_usize..)
                        .ok_or(GpuExecError::InvalidSurface("maxwell3d_ssbo_size_overflow"))?
                        .to_vec();
                    ssbo_acc.writebacks.push(SsboWritebackEntry {
                        binding: ssbo.binding,
                        guest_va: GpuVAddr::new(guest_va),
                        sub_offset: sub_usize,
                        upload_logical,
                    });
                }
            } else {
                ssbo_acc.dirty_spans.push((0, 0));
            }
            ssbo_acc
                .slices
                .push((ShaderStage::Compute, ssbo.binding, bytes));
        }
        let probed_bytes = ssbo_acc.probed_bytes;
        let mut fetched_ssbos = match coalesce_overlapping_compute_ssbos_resident(
            ssbo_acc,
            bus,
            Some(&mut self.ssbo_content_cache),
            u64::from(align),
            Some(&self.dirty_surfaces),
            Some(&self.perf),
            Some(compute_sink.last_vk_error_mut()),
        ) {
            Ok(v) => v,
            Err(err) => {
                if matches!(
                    err,
                    GpuExecError::UnsupportedOp {
                        op: "maxwell3d_ssbo_overlapping_writable_alias"
                    }
                ) {
                    compute_sink.note_resident_alias_reject(
                        compute_sink
                            .last_vk_error()
                            .unwrap_or("maxwell3d_ssbo_overlapping_writable_alias")
                            .to_owned(),
                    );
                }
                return Err(err);
            }
        };
        {
            let cp = compute_sink.perf_mut();
            for (_, b, wr) in &fetched_ssbos.ssbos {
                if *wr {
                    cp.ssbo_rw_bytes = cp.ssbo_rw_bytes.saturating_add(b.len() as u64);
                } else {
                    cp.ssbo_ro_bytes = cp.ssbo_ro_bytes.saturating_add(b.len() as u64);
                }
            }
            for g in &fetched_ssbos.shared_groups {
                if let Some(meta) = g.resident {
                    let g_dirty_len = meta.span_len.saturating_sub(meta.sub_offset);
                    if let Some(slot) = resident_rw_meta
                        .iter_mut()
                        .find(|m| m.0 == g.readback_binding)
                    {
                        *slot = (
                            g.readback_binding,
                            meta.entry_base,
                            meta.content_id,
                            meta.sub_offset,
                            g_dirty_len,
                        );
                    } else {
                        resident_rw_meta.push((
                            g.readback_binding,
                            meta.entry_base,
                            meta.content_id,
                            meta.sub_offset,
                            g_dirty_len,
                        ));
                    }
                }
                let g_len = g.resident.map_or(g.bytes.len(), |m| m.span_len) as u64;
                if g.writable {
                    cp.ssbo_rw_bytes = cp.ssbo_rw_bytes.saturating_add(g_len);
                } else {
                    cp.ssbo_ro_bytes = cp.ssbo_ro_bytes.saturating_add(g_len);
                }
            }
            if let Some(t) = t_ssbo {
                cp.ssbo_ns = cp
                    .ssbo_ns
                    .saturating_add(u64::try_from(t.elapsed().as_nanos()).unwrap_or(u64::MAX));
            }
        }

        // 2. Fetch storage images, binding live resident VRAM surfaces directly or promoting
        //    eligible 2D / 2DArray compute storage images into `ResidentSurfaceTable` (zero landing!).
        let need_simg = !tr.resources.storage_images.is_empty();
        let need_tex = !tr.resources.textures_2d.is_empty();
        let snapshots: Arc<[ResidentSurfaceSnapshot]> = if need_simg || need_tex {
            self.query_resident_surfaces(&target)?
        } else {
            Arc::from([])
        };
        let (storage_images, image_writebacks, storage_img_ranges) = if need_simg {
            let t_simg = timers_enabled.then(Instant::now);
            let ext_formats = compute_sink.compute_limits().storage_image_extended_formats;
            let mut phys_cache = std::mem::take(&mut self.phys_range_cache);
            let snap_first_phys_simg = (self.cached_mirror_epoch != 0
                && Arc::ptr_eq(&snapshots, &self.cached_snapshots))
            .then_some(&self.cached_snapshot_first_phys);
            let mut promoted_phys: Vec<Arc<[(u64, u64)]>> = Vec::new();
            let mut matcher = |tic: &TicDescriptor,
                               layout: &crate::kepler_compute_sink::ResolvedStorageImageSlice,
                               bpp: u32,
                               storage_vk_format: vk::Format,
                               writable: bool,
                               bus: &mut dyn GpuMemoryBus|
             -> Result<
                Option<crate::kepler_compute_sink::ResidentStorageMatch>,
                GpuExecError,
            > {
                let mut layer_phys_ranges: Vec<Vec<(u64, u64)>> =
                    Vec::with_capacity(layout.slice_ranges.len());
                let mut all_phys: Vec<(u64, u64)> = Vec::new();
                if layout.slice_ranges.is_empty() {
                    return Ok(None);
                }
                for &sr in &layout.slice_ranges {
                    match phys_cache.resolve(sr.gpu_va(), sr.len(), bus) {
                        Ok(pr) if !pr.is_empty() => {
                            all_phys.extend_from_slice(&pr);
                            layer_phys_ranges.push(pr.to_vec());
                        }
                        _ => return Ok(None),
                    }
                }
                if all_phys.is_empty() {
                    return Ok(None);
                }
                normalize_phys_ranges(&mut all_phys);
                let is_snap_fresh =
                    |snap: &ResidentSurfaceSnapshot, bus: &mut dyn GpuMemoryBus| -> bool {
                        snap.dirty_on_gpu
                            || (!snap.page_stamps.is_empty()
                                && (matches!(layout.slice_ranges.as_slice(), [slice]
                                    if snap.region_write_epoch.is_some()
                                        && bus.region_write_epoch_for_gpu_range(
                                            slice.gpu_va(),
                                            slice.len(),
                                        ) == snap.region_write_epoch)
                                    || layout.slice_ranges.iter().all(|sr| {
                                        bus.validate_gpu_page_epochs_for_range(
                                            sr.gpu_va(),
                                            sr.len(),
                                            &snap.page_stamps,
                                        )
                                    })))
                    };
                let is_3d = layout.target == viberden_shader::TexTarget::Color3D;
                let simg_cand_indices: Option<&[usize]> = if let Some(first_map) =
                    snap_first_phys_simg
                    && let Some(&(fp, _)) = all_phys.first()
                {
                    Some(first_map.get(&fp).map_or(&[][..], Vec::as_slice))
                } else {
                    None
                };
                for snap in candidate_snapshots(&snapshots, simg_cand_indices) {
                    if !snap.supports_storage
                        || snap.key.is_depth_stencil
                        || snap.key.is_3d != is_3d
                        || snap.key.depth != layout.depth.max(1)
                        || snap.key.array_layers != layout.array_layers
                        || snap.key.height != layout.height
                    {
                        continue;
                    }
                    let width_ok = if snap.key.width == layout.width {
                        true
                    } else if layout.array_layers == 1
                        && layout.width < snap.key.width
                        && tic.header_version == TicHeaderVersion::BlockLinear
                        && matches!(snap.key.layout, ResidentSurfaceLayout::BlockLinear { .. })
                    {
                        // Block-linear render targets on Tegra pad width to a 64-byte GOB multiple
                        // while TIC descriptors carry the logical unpadded width (`width < snap.key.width`).
                        let tic_row =
                            u64::from(layout.width).saturating_mul(u64::from(snap.key.bpp_bytes));
                        let snap_row =
                            u64::from(snap.key.width).saturating_mul(u64::from(snap.key.bpp_bytes));
                        tic_row.div_ceil(64) == snap_row.div_ceil(64)
                    } else {
                        false
                    };
                    if !width_ok {
                        continue;
                    }
                    let fmt_ok = snap.base_format == storage_vk_format
                        || crate::resources::compatible_formats_for(snap.base_format)
                            .contains(&storage_vk_format);
                    if !fmt_ok {
                        continue;
                    }
                    let phys_ok = snap.key.phys_ranges.as_ref() == all_phys.as_slice()
                        || (snap.key.phys_ranges.first().map(|&(s, _)| s)
                            == all_phys.first().map(|&(s, _)| s)
                            && crate::resident_surfaces::ranges_cover(
                                &snap.key.phys_ranges,
                                &all_phys,
                            ));
                    if !phys_ok {
                        continue;
                    }
                    if is_snap_fresh(snap, bus) {
                        return Ok(Some(
                            crate::kepler_compute_sink::ResidentStorageMatch::Existing(
                                snap.key.clone(),
                            ),
                        ));
                    }
                }

                // No existing fresh resident match: promote this 2D / 2DArray storage image into
                // `ResidentSurfaceTable` unless it overlaps another promoted storage image or a
                // different dirty resident surface.
                let surf_layout = if tic.header_version == TicHeaderVersion::Pitch {
                    ResidentSurfaceLayout::Linear {
                        pitch_bytes: tic.pitch_bytes,
                    }
                } else {
                    ResidentSurfaceLayout::BlockLinear {
                        block_height_log2: layout.block_height_log2,
                        block_depth_log2: layout.block_depth_log2,
                    }
                };
                let key = ResidentSurfaceKey {
                    phys_ranges: Arc::from(all_phys),
                    width: layout.width,
                    height: layout.height,
                    depth: layout.depth.max(1),
                    is_3d,
                    array_layers: layout.array_layers,
                    bpp_bytes: bpp,
                    layout: surf_layout,
                    sample_count: Maxwell3dSampleCount::S1,
                    is_depth_stencil: false,
                    canonical_format: canonical_resident_color_format(storage_vk_format),
                    zeta_guest_format: None,
                };
                let overlaps_promoted = promoted_phys
                    .iter()
                    .any(|other| ranges_overlap(&key.phys_ranges, other));
                let overlaps_other_dirty = snapshots.iter().any(|s| {
                    s.dirty_on_gpu
                        && s.key != key
                        && ranges_overlap(&key.phys_ranges, &s.key.phys_ranges)
                });
                if overlaps_promoted || overlaps_other_dirty {
                    return Ok(None);
                }
                let exact_fresh = snapshots
                    .iter()
                    .find(|s| s.key == key)
                    .is_some_and(|s| is_snap_fresh(s, bus));
                let mut page_stamps_vec = Vec::new();
                let (need_initial_pixels, region_write_epoch) = if exact_fresh {
                    (false, None)
                } else if writable {
                    // Writable storage images immediately become GPU producers (`dirty_on_gpu = true`)
                    // on this dispatch; skip `arm_ro_gpu_range` so sibling sub-page dirty surfaces
                    // sharing a 4 KiB page (e.g. cubemap mip 2 & mip 3) are not falsely landed!
                    (true, None)
                } else {
                    for &sr in &layout.slice_ranges {
                        if let Ok(Some(stamps)) = bus.arm_ro_gpu_range(sr.gpu_va(), sr.len()) {
                            page_stamps_vec.extend_from_slice(&stamps);
                        }
                    }
                    let rwe = if let [slice] = layout.slice_ranges.as_slice() {
                        bus.region_write_epoch_for_gpu_range(slice.gpu_va(), slice.len())
                    } else {
                        None
                    };
                    (true, rwe)
                };
                let packing_meta = ResidentSurfacePackingMeta::StorageImage {
                    width: layout.width,
                    height: layout.height,
                    depth: layout.depth.max(1),
                    array_layers: layout.array_layers,
                    bpp_bytes: bpp,
                    is_pitch: tic.header_version == TicHeaderVersion::Pitch,
                    pitch_bytes: tic.pitch_bytes,
                    block_height_log2: layout.block_height_log2,
                    block_depth_log2: layout.block_depth_log2,
                    layer_phys_ranges,
                };
                promoted_phys.push(Arc::clone(&key.phys_ranges));
                Ok(Some(
                    crate::kepler_compute_sink::ResidentStorageMatch::Promote {
                        key,
                        packing_meta,
                        need_initial_pixels,
                        region_write_epoch,
                        page_stamps: Arc::from(page_stamps_vec),
                    },
                ))
            };
            let simg_res = fetch_compute_storage_images_with_resident(
                &tr.resources.storage_images,
                &cbufs,
                snapshot,
                ext_formats,
                bus,
                Some(compute_sink.last_vk_error_mut()),
                None,
                Some(&mut matcher),
            );
            self.phys_range_cache = phys_cache;
            let (storage_images, image_writebacks, storage_img_ranges) = simg_res?;
            {
                let cp = compute_sink.perf_mut();
                for si in &storage_images {
                    cp.simg_bytes = cp.simg_bytes.saturating_add(si.pixels.len() as u64);
                }
                if let Some(t) = t_simg {
                    cp.simg_ns = cp
                        .simg_ns
                        .saturating_add(u64::try_from(t.elapsed().as_nanos()).unwrap_or(u64::MAX));
                }
            }
            (storage_images, image_writebacks, storage_img_ranges)
        } else {
            (Vec::new(), Vec::new(), Vec::new())
        };

        // 3. Fetch sampled textures (matching live resident VRAM surfaces directly when possible)
        //    and retranslate if integer texture masks are non-zero.
        let (sampled_textures, sampled_tex_ranges) = if need_tex {
            let t_tex = timers_enabled.then(Instant::now);
            let compute_limits = *compute_sink.compute_limits();
            let mut null_tex_inc = 0u64;
            let mut phys_cache_tex = std::mem::take(&mut self.phys_range_cache);
            let snap_first_phys_tex = (self.cached_mirror_epoch != 0
                && Arc::ptr_eq(&snapshots, &self.cached_snapshots))
            .then_some(&self.cached_snapshot_first_phys);
            let mut tex_phys_scratch = std::mem::take(&mut self.scratch_compute_tex_phys);
            tex_phys_scratch.clear();
            let mut tex_matcher = |tic: &TicDescriptor,
                                   slice_ranges: &[viberden_gpu_core::GpuVAddrRange],
                                   width: u32,
                                   height: u32,
                                   depth: u32,
                                   is_3d: bool,
                                   array_layers: u32,
                                   eff_block_height_log2: u8,
                                   eff_block_depth_log2: u8,
                                   vk_format: vk::Format,
                                   aspect: vk::ImageAspectFlags,
                                   has_compare_op: bool,
                                   bus: &mut dyn GpuMemoryBus|
             -> Result<
                Option<(ResidentSurfaceKey, vk::Format, vk::ImageAspectFlags)>,
                GpuExecError,
            > {
                if slice_ranges.is_empty() {
                    return Ok(None);
                }
                tex_phys_scratch.clear();
                for &sr in slice_ranges {
                    match phys_cache_tex.resolve(sr.gpu_va(), sr.len(), bus) {
                        Ok(pr) if !pr.is_empty() => tex_phys_scratch.extend_from_slice(&pr),
                        _ => return Ok(None),
                    }
                }
                if tex_phys_scratch.is_empty() {
                    return Ok(None);
                }
                normalize_phys_ranges(&mut tex_phys_scratch);
                let phys_ranges = &tex_phys_scratch;
                let tex_cand_indices: Option<&[usize]> = if let Some(first_map) =
                    snap_first_phys_tex
                    && let Some(&(fp, _)) = phys_ranges.first()
                {
                    let Some(indices) = first_map.get(&fp) else {
                        return Ok(None);
                    };
                    Some(indices.as_slice())
                } else {
                    None
                };
                for snap in candidate_snapshots(&snapshots, tex_cand_indices) {
                    if snap.key.is_3d != is_3d
                        || snap.key.depth != depth.max(1)
                        || snap.key.array_layers != array_layers
                        || snap.key.height != height
                    {
                        continue;
                    }
                    let width_ok = if snap.key.width == width {
                        true
                    } else if array_layers == 1
                        && width < snap.key.width
                        && tic.header_version == TicHeaderVersion::BlockLinear
                        && matches!(snap.key.layout, ResidentSurfaceLayout::BlockLinear { .. })
                    {
                        let tic_row =
                            u64::from(width).saturating_mul(u64::from(snap.key.bpp_bytes));
                        let snap_row =
                            u64::from(snap.key.width).saturating_mul(u64::from(snap.key.bpp_bytes));
                        tic_row.div_ceil(64) == snap_row.div_ceil(64)
                    } else {
                        false
                    };
                    if !width_ok {
                        continue;
                    }
                    let layout_matches = match (tic.header_version, snap.key.layout) {
                        (
                            TicHeaderVersion::Pitch,
                            ResidentSurfaceLayout::Linear { pitch_bytes },
                        ) => tic.pitch_bytes == pitch_bytes,
                        (
                            TicHeaderVersion::BlockLinear,
                            ResidentSurfaceLayout::BlockLinear {
                                block_height_log2,
                                block_depth_log2,
                            },
                        ) => {
                            eff_block_height_log2 == block_height_log2
                                && eff_block_depth_log2 == block_depth_log2
                        }
                        _ => false,
                    };
                    if !layout_matches {
                        continue;
                    }
                    let phys_ok = snap.key.phys_ranges.as_ref() == phys_ranges.as_slice()
                        || (snap.key.phys_ranges.first().map(|&(s, _)| s)
                            == phys_ranges.first().map(|&(s, _)| s)
                            && crate::resident_surfaces::ranges_cover(
                                &snap.key.phys_ranges,
                                phys_ranges,
                            ));
                    if !phys_ok {
                        continue;
                    }
                    let r32_as_d32_alias = !snap.key.is_depth_stencil
                        && snap.base_format == vk::Format::R32_SFLOAT
                        && vk_format == vk::Format::D32_SFLOAT
                        && !has_compare_op;
                    let stencil_sampling = tic_is_stencil_sampling(tic);
                    if snap.key.is_depth_stencil {
                        if stencil_sampling
                            && !matches!(
                                snap.base_format,
                                vk::Format::D24_UNORM_S8_UINT | vk::Format::D32_SFLOAT_S8_UINT
                            )
                        {
                            continue;
                        }
                        let depth_compatible = aspect == vk::ImageAspectFlags::DEPTH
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
                    let fresh = snap.dirty_on_gpu
                        || (!snap.page_stamps.is_empty()
                            && (matches!(slice_ranges, [slice]
                                if snap.region_write_epoch.is_some()
                                    && bus.region_write_epoch_for_gpu_range(
                                        slice.gpu_va(),
                                        slice.len(),
                                    ) == snap.region_write_epoch)
                                || slice_ranges.iter().all(|sr| {
                                    bus.validate_gpu_page_epochs_for_range(
                                        sr.gpu_va(),
                                        sr.len(),
                                        &snap.page_stamps,
                                    )
                                })));
                    if !fresh {
                        continue;
                    }
                    let eff_aspect = if snap.key.is_depth_stencil {
                        if stencil_sampling {
                            vk::ImageAspectFlags::STENCIL
                        } else {
                            vk::ImageAspectFlags::DEPTH
                        }
                    } else if r32_as_d32_alias {
                        vk::ImageAspectFlags::COLOR
                    } else {
                        aspect
                    };
                    let eff_vk_format = if snap.key.is_depth_stencil || r32_as_d32_alias {
                        snap.base_format
                    } else {
                        vk_format
                    };
                    return Ok(Some((snap.key.clone(), eff_vk_format, eff_aspect)));
                }
                Ok(None)
            };
            let land_handle_tex = &self.cached_land_handle;
            let tex_cache_for_cp = &mut self.texture_cache;
            let mut scratch_for_cp = std::mem::take(&mut self.scratch_buffers);
            let mut static_pr_scratch = std::mem::take(&mut self.scratch_compute_static_pr);
            static_pr_scratch.clear();
            let mut static_tex_lookup = |tic: &TicDescriptor,
                                         tic_words: [u32; 8],
                                         bus: &mut dyn GpuMemoryBus|
             -> Result<TicDecodedData, GpuExecError> {
                let mut overlaps_dirty = false;
                if land_handle_tex.dirty_surface_count() > 0
                    && let Some(foot) = compute_tic_cache_footprint(tic)
                {
                    static_pr_scratch.clear();
                    if bus
                        .resolve_gpu_physical_ranges(
                            tic.address,
                            ByteLen::new(foot),
                            &mut static_pr_scratch,
                        )
                        .is_ok()
                        && land_handle_tex.overlaps_dirty_phys_ranges(&static_pr_scratch)
                    {
                        overlaps_dirty = true;
                        let landed = land_handle_tex
                            .land_overlapping_phys_ranges(&static_pr_scratch, bus)?;
                        if landed > 0 {
                            land_handle_tex
                                .perf
                                .land_tic_calls
                                .fetch_add(1, Ordering::Relaxed);
                        }
                    }
                }
                tex_cache_for_cp.get_or_decode_with_fast_path(
                    tic,
                    tic_words,
                    bus,
                    &mut scratch_for_cp,
                    overlaps_dirty,
                )
            };
            let tex_res = crate::kepler_compute_sink::fetch_compute_textures_2d_with_resident(
                &tr.resources.textures_2d,
                &cbufs,
                snapshot,
                &compute_limits,
                bus,
                Some(&mut null_tex_inc),
                Some(compute_sink.last_vk_error_mut()),
                None,
                Some(&mut tex_matcher),
                Some(&mut static_tex_lookup),
            );
            drop(tex_matcher);
            drop(static_tex_lookup);
            self.scratch_compute_tex_phys = tex_phys_scratch;
            self.scratch_compute_static_pr = static_pr_scratch;
            self.scratch_buffers = scratch_for_cp;
            self.phys_range_cache = phys_cache_tex;
            let (sampled_textures, sampled_tex_ranges) = tex_res?;
            *compute_sink.null_tex_counter_mut() = compute_sink
                .null_tex_counter_mut()
                .saturating_add(null_tex_inc);
            {
                let cp = compute_sink.perf_mut();
                for st in &sampled_textures {
                    if st.resident_surface.is_none()
                        && st.resident_assemble.is_none()
                        && st.content_id == 0
                    {
                        cp.tex_bytes = cp.tex_bytes.saturating_add(st.pixels.len() as u64);
                    }
                }
                if let Some(t) = t_tex {
                    cp.tex_ns = cp
                        .tex_ns
                        .saturating_add(u64::try_from(t.elapsed().as_nanos()).unwrap_or(u64::MAX));
                }
            }
            (sampled_textures, sampled_tex_ranges)
        } else {
            (Vec::new(), Vec::new())
        };
        let t_alias = timers_enabled.then(Instant::now);
        let (uint_tex_mask, sint_tex_mask, unnormalized_tex_mask, sampled_buffer_tex_mask) =
            if sampled_textures.is_empty() {
                (0, 0, 0, 0)
            } else {
                compute_sampled_tex_type_masks(&sampled_textures)
            };
        let tr = if uint_tex_mask != 0
            || sint_tex_mask != 0
            || unnormalized_tex_mask != 0
            || sampled_buffer_tex_mask != 0
        {
            compute_sink.retranslate_for_resident(
                &snapshot.qmd,
                &code,
                code_hash,
                isa,
                uint_tex_mask,
                sint_tex_mask,
                unnormalized_tex_mask,
                sampled_buffer_tex_mask,
            )?
        } else {
            tr
        };
        let alias_pair = if storage_img_ranges.is_empty() && sampled_tex_ranges.is_empty() {
            find_overlapping_writable_alias_pair_with_scratch(
                &fetched_ssbos.ranges,
                bus,
                &mut self.scratch_alias_resolved_ends,
                &mut self.scratch_alias_spans,
                &mut self.scratch_alias_raw,
            )?
            .map(|(i, j)| {
                (
                    fetched_ssbos.ranges.get(i).copied(),
                    fetched_ssbos.ranges.get(j).copied(),
                )
            })
        } else {
            if !fetched_ssbos.ranges.is_empty() {
                let non_ssbo_ranges = &mut self.scratch_alias_non_ssbo;
                non_ssbo_ranges.clear();
                non_ssbo_ranges.extend_from_slice(&storage_img_ranges);
                non_ssbo_ranges.extend_from_slice(&sampled_tex_ranges);
                trim_greedy_compute_ssbos_against_non_ssbos(&mut fetched_ssbos, non_ssbo_ranges);
            }
            let all_ranges = &mut self.scratch_alias_all;
            all_ranges.clear();
            all_ranges.extend_from_slice(&fetched_ssbos.ranges);
            all_ranges.extend_from_slice(&storage_img_ranges);
            all_ranges.extend_from_slice(&sampled_tex_ranges);
            find_overlapping_writable_alias_pair_with_scratch(
                all_ranges,
                bus,
                &mut self.scratch_alias_resolved_ends,
                &mut self.scratch_alias_spans,
                &mut self.scratch_alias_raw,
            )?
            .map(|(i, j)| (all_ranges.get(i).copied(), all_ranges.get(j).copied()))
        };
        if let Some((a, b)) = alias_pair {
            let detail = if let (Some((range_i, writable_i)), Some((range_j, writable_j))) = (a, b)
            {
                format!(
                    "maxwell3d_ssbo_overlapping_writable_alias: range_a=0x{:x}+0x{:x} (writable={writable_i}) aliases range_b=0x{:x}+0x{:x} (writable={writable_j})",
                    range_i.gpu_va().get(),
                    range_i.len().get(),
                    range_j.gpu_va().get(),
                    range_j.len().get(),
                )
            } else {
                String::from("maxwell3d_ssbo_overlapping_writable_alias")
            };
            compute_sink.note_resident_alias_reject(detail);
            return Err(GpuExecError::UnsupportedOp {
                op: "maxwell3d_ssbo_overlapping_writable_alias",
            });
        }
        let mut req = if let Some(req) = self.local_compute_req_pool.pop() {
            req
        } else if let Ok(mut g) = self.compute_req_pool.lock() {
            let take = g.len().min(COMPUTE_REQ_BATCH_XFER);
            if take > 0 {
                let start = g.len().saturating_sub(take);
                self.local_compute_req_pool.extend(g.drain(start..));
            }
            self.local_compute_req_pool.pop().unwrap_or_else(|| {
                Box::new(ResidentComputeReq {
                    spirv: Arc::clone(&tr.spirv),
                    spirv_hash: tr.spirv_hash,
                    grid: snapshot.qmd.cta_raster_dim,
                    uses_bindless_heap: false,
                    ubos: Vec::new(),
                    ssbos: Vec::new(),
                    ssbo_updates: Vec::new(),
                    shared_ssbos: Vec::new(),
                    storage_images: Vec::new(),
                    sampled_textures: Vec::new(),
                    evict_texture_content_ids: Vec::new(),
                    eager_readback_ids: Vec::new(),
                })
            })
        } else {
            Box::new(ResidentComputeReq {
                spirv: Arc::clone(&tr.spirv),
                spirv_hash: tr.spirv_hash,
                grid: snapshot.qmd.cta_raster_dim,
                uses_bindless_heap: false,
                ubos: Vec::new(),
                ssbos: Vec::new(),
                ssbo_updates: Vec::new(),
                shared_ssbos: Vec::new(),
                storage_images: Vec::new(),
                sampled_textures: Vec::new(),
                evict_texture_content_ids: Vec::new(),
                eager_readback_ids: Vec::new(),
            })
        };
        req.ubos.clear();
        for cb in &tr.resources.cbufs {
            let desc_binding =
                viberden_shader::cbuf_descriptor_binding(ShaderStage::Compute, cb.binding);
            if let Some(&(_, content_id, buf_offset, len, gpu_va)) =
                resident_ubos.iter().find(|r| r.0 == cb.binding)
            {
                let ubo_end = gpu_va.saturating_add(len as u64);
                let snapshot_copy = fetched_ssbos.ranges.iter().any(|&(r, w)| {
                    w && gpu_va < r.gpu_va().get().saturating_add(r.len().get())
                        && r.gpu_va().get() < ubo_end
                });
                req.ubos.push((
                    desc_binding,
                    ResidentComputeUbo::ResidentSsbo {
                        content_id,
                        buf_offset,
                        len,
                        snapshot_copy,
                    },
                ));
                continue;
            }
            if let Some((_, _, data)) = cbufs.iter().find(|(_, slot, _)| *slot == cb.binding) {
                req.ubos
                    .push((desc_binding, ResidentComputeUbo::Inline(data.clone())));
            }
        }
        req.ssbos.clear();
        for (binding, sb, writable) in fetched_ssbos.ssbos {
            let slice = if sb.content_id != 0 {
                let (sub_offset, dirty_len) = resident_rw_meta
                    .iter()
                    .find(|m| m.0 == binding)
                    .map_or((0, sb.len()), |m| {
                        (m.3, m.4.min(sb.len().saturating_sub(m.3)))
                    });
                ResidentComputeSsboSlice::Resident {
                    content_id: sb.content_id,
                    buf_offset: sb.offset as u64,
                    len: sb.len(),
                    sub_offset,
                    dirty_len,
                }
            } else {
                ResidentComputeSsboSlice::Inline(sb.to_vec())
            };
            req.ssbos.push((binding, slice, writable));
        }
        {
            let cp = compute_sink.perf_mut();
            if let Some(t) = t_alias {
                cp.alias_ns = cp
                    .alias_ns
                    .saturating_add(u64::try_from(t.elapsed().as_nanos()).unwrap_or(u64::MAX));
            }
        }

        // Collect exact writable subranges `(entry_base, content_id, dirty_off, dirty_end)` so
        // fastmem only arms `PAGE_NOACCESS` on the actually writable bytes (bounded by proven
        // shader write extents when available) and never bridges clean gaps between disjoint writes.
        let mut dirty_rw_targets = std::mem::take(&mut self.scratch_compute_dirty_rw_targets);
        dirty_rw_targets.clear();
        let mut record_rw_target =
            |entry_base: u64, content_id: u64, buf_offset: u64, span_len: u64| {
                if span_len == 0 {
                    return;
                }
                let end = buf_offset.saturating_add(span_len.max(4));
                if let Some(existing) = dirty_rw_targets
                    .iter_mut()
                    .find(|t| t.1 == content_id && buf_offset <= t.3 && end >= t.2)
                {
                    existing.2 = existing.2.min(buf_offset);
                    existing.3 = existing.3.max(end);
                } else {
                    dirty_rw_targets.push((entry_base, content_id, buf_offset, end));
                }
            };
        for &(binding, ref slice, writable) in &req.ssbos {
            if writable
                && let ResidentComputeSsboSlice::Resident {
                    content_id,
                    buf_offset,
                    sub_offset,
                    dirty_len,
                    ..
                } = *slice
                && let Some(&(_, entry_base, _, _, _)) =
                    resident_rw_meta.iter().find(|m| m.0 == binding)
            {
                record_rw_target(
                    entry_base,
                    content_id,
                    buf_offset.saturating_add(sub_offset as u64),
                    dirty_len as u64,
                );
            }
        }
        for g in &fetched_ssbos.shared_groups {
            if g.writable
                && let Some(meta) = g.resident
            {
                if g.dirty_spans.is_empty() {
                    let sub = u64::try_from(meta.sub_offset).unwrap_or(0);
                    let wr_off = meta.buf_offset.saturating_add(sub);
                    let wr_len = (meta.span_len as u64).saturating_sub(sub);
                    record_rw_target(meta.entry_base, meta.content_id, wr_off, wr_len);
                } else {
                    for &(rel_off, span_len) in &g.dirty_spans {
                        let wr_off = meta.buf_offset.saturating_add(rel_off as u64);
                        record_rw_target(meta.entry_base, meta.content_id, wr_off, span_len as u64);
                    }
                }
            }
        }
        let ssbo_updates = self.ssbo_content_cache.take_pending_updates();
        let any_resident_write = storage_images
            .iter()
            .any(|img| img.writable && img.resident_surface.is_some());
        let has_inline_wr_ssbo = req
            .ssbos
            .iter()
            .any(|(_, s, w)| *w && matches!(s, ResidentComputeSsboSlice::Inline(_)))
            || fetched_ssbos
                .shared_groups
                .iter()
                .any(|g| g.writable && g.resident.is_none());
        let all_simgs_already_dirty = storage_images.iter().all(|img| {
            !img.writable
                || (img.promote.is_none()
                    && img
                        .resident_surface
                        .as_ref()
                        .is_some_and(|k| snapshots.iter().any(|s| s.key == *k && s.dirty_on_gpu)))
        });
        let can_async =
            image_writebacks.is_empty() && !has_inline_wr_ssbo && all_simgs_already_dirty;
        let mut uploaded_cp_textures: Vec<(u64, TexTarget)> = Vec::new();
        for t in &sampled_textures {
            if t.content_id != 0 && !t.is_texel_buffer && !t.pixels.is_empty() {
                uploaded_cp_textures.push((t.content_id, t.target));
            }
        }
        let evict_texture_content_ids = self.texture_cache.take_pending_evictions();
        req.eager_readback_ids.clear();
        let eager_history_enabled = self.config.policies.readback_eager_mode()
            == viberden_policy::ReadbackEagerMode::History;
        let t_wb_pre = (can_async && timers_enabled).then(Instant::now);
        let mut newly_dirty_ssbos = std::mem::take(&mut self.scratch_compute_newly_dirty_ssbos);
        newly_dirty_ssbos.clear();
        let mut pre_registered_dirty_ssbos = false;
        if can_async && !dirty_rw_targets.is_empty() {
            pre_registered_dirty_ssbos = true;
            // Register writable resident compute SSBOs in `DirtySsboIndex` and `HostMemory` BEFORE
            // queueing `ResidentComputeAsync` so `VulkanWorker` early-landing on fence retirement
            // always sees the exact `puller_write_seq` stamped in both structures.
            for (entry_base, content_id, raw_off, raw_end) in dirty_rw_targets.drain(..) {
                if let Some(entry_len) = self
                    .ssbo_content_cache
                    .mark_entry_gpu_dirty(entry_base, content_id)
                {
                    let va_start = entry_base.saturating_add(raw_off);
                    let va_end = entry_base.saturating_add(raw_end);
                    let va_pg_start = (va_start & !0xFFF).max(entry_base);
                    let va_pg_end = (va_end.saturating_add(0xFFF) & !0xFFF)
                        .min(entry_base.saturating_add(entry_len));
                    let off_pg = va_pg_start.saturating_sub(entry_base);
                    let end_pg = va_pg_end.saturating_sub(entry_base);
                    if off_pg >= end_pg {
                        continue;
                    }
                    let is_eager =
                        eager_history_enabled && self.dirty_ssbos.is_in_read_history(entry_base);
                    let producer_id = ssbo_producer_id(content_id);
                    let cur_ssbo_gen = self.dirty_ssbos.mutation_gen();
                    if self.local_dirty_ssbo_gen != cur_ssbo_gen {
                        self.local_dirty_ssbo_spans.clear();
                        self.local_dirty_ssbo_gen = cur_ssbo_gen;
                    }
                    let already_covered =
                        self.local_dirty_ssbo_spans
                            .get(&content_id)
                            .is_some_and(|spans| {
                                spans.iter().any(|&(s, e)| off_pg >= s && end_pg <= e)
                            });
                    if already_covered {
                        if is_eager {
                            let ws = self.next_work_seq();
                            if let Some(existing_phys) = self
                                .dirty_ssbos
                                .set_write_seq_and_clone_phys(content_id, ws.get())
                            {
                                bus.advance_gpu_image_producer_work_seq(
                                    producer_id,
                                    &existing_phys,
                                    ws,
                                )?;
                                if let Some(slot) = req
                                    .eager_readback_ids
                                    .iter_mut()
                                    .find(|(cid, _)| *cid == content_id)
                                {
                                    slot.1 = slot.1.max(ws.get());
                                } else {
                                    req.eager_readback_ids.push((content_id, ws.get()));
                                }
                                continue;
                            }
                        } else {
                            continue;
                        }
                    }
                    let live_spans = self.dirty_ssbos.clone_dirty_spans(content_id);
                    let missing = subtract_dirty_spans(off_pg, end_pg, &live_spans);
                    if missing.is_empty() {
                        self.local_dirty_ssbo_spans.insert(content_id, live_spans);
                        if is_eager {
                            let ws = self.next_work_seq();
                            if let Some(existing_phys) = self
                                .dirty_ssbos
                                .set_write_seq_and_clone_phys(content_id, ws.get())
                            {
                                bus.advance_gpu_image_producer_work_seq(
                                    producer_id,
                                    &existing_phys,
                                    ws,
                                )?;
                                if let Some(slot) = req
                                    .eager_readback_ids
                                    .iter_mut()
                                    .find(|(cid, _)| *cid == content_id)
                                {
                                    slot.1 = slot.1.max(ws.get());
                                } else {
                                    req.eager_readback_ids.push((content_id, ws.get()));
                                }
                            }
                        }
                        continue;
                    }
                    let ws = self.next_work_seq();
                    let mut add_segments: Vec<(u64, u64, u64)> = Vec::new();
                    for &(ms, me) in &missing {
                        let span_len = me.saturating_sub(ms);
                        if span_len == 0 {
                            continue;
                        }
                        if let Ok(pr) = self.phys_range_cache.resolve(
                            GpuVAddr::new(entry_base.saturating_add(ms)),
                            ByteLen::new(span_len),
                            bus,
                        ) && !pr.is_empty()
                        {
                            let mut seg_va_off = ms;
                            for &(pa, seg_len) in pr.iter() {
                                add_segments.push((seg_va_off, pa, seg_len));
                                seg_va_off = seg_va_off.saturating_add(seg_len);
                            }
                            bus.mark_gpu_image_producer_ranges(producer_id, &pr, ws)?;
                        }
                    }
                    if !add_segments.is_empty() {
                        let (updated_spans, new_gen) = self.dirty_ssbos.insert_dirty_spans(
                            entry_base,
                            content_id,
                            ws.get(),
                            &missing,
                            &add_segments,
                        );
                        if self.local_dirty_ssbo_gen.wrapping_add(1) == new_gen {
                            self.local_dirty_ssbo_gen = new_gen;
                            self.local_dirty_ssbo_spans
                                .insert(content_id, updated_spans);
                        } else {
                            self.local_dirty_ssbo_spans.clear();
                            self.local_dirty_ssbo_gen = new_gen;
                            self.local_dirty_ssbo_spans
                                .insert(content_id, updated_spans);
                        }
                        if is_eager {
                            if let Some(slot) = req
                                .eager_readback_ids
                                .iter_mut()
                                .find(|(cid, _)| *cid == content_id)
                            {
                                slot.1 = slot.1.max(ws.get());
                            } else {
                                req.eager_readback_ids.push((content_id, ws.get()));
                            }
                        }
                    }
                }
            }
        } else if eager_history_enabled {
            for &(entry_base, content_id, _, _) in &dirty_rw_targets {
                if self.dirty_ssbos.is_in_read_history(entry_base)
                    && !req.eager_readback_ids.iter().any(|&(c, _)| c == content_id)
                {
                    req.eager_readback_ids.push((content_id, 0));
                }
            }
        }
        if !req.eager_readback_ids.is_empty() && can_async {
            self.eager_ssbo_written_in_submit = true;
        }
        if let Some(t) = t_wb_pre {
            let cp = compute_sink.perf_mut();
            cp.wb_ns = cp
                .wb_ns
                .saturating_add(u64::try_from(t.elapsed().as_nanos()).unwrap_or(u64::MAX));
        }
        req.spirv = tr.spirv;
        req.spirv_hash = tr.spirv_hash;
        req.grid = snapshot.qmd.cta_raster_dim;
        req.uses_bindless_heap = tr.resources.bindless_heap_bindings != 0;
        req.ssbo_updates = ssbo_updates;
        req.shared_ssbos = fetched_ssbos.shared_groups;
        req.storage_images = storage_images;
        req.sampled_textures = sampled_textures;
        req.evict_texture_content_ids = evict_texture_content_ids;

        let t_wk = timers_enabled.then(Instant::now);
        let out_opt = if can_async {
            // Send the prepared message (carrying drained SSBO updates and texture evictions)
            // before surfacing any prior async worker error so Puller/Worker caches stay in sync.
            self.send_async_worker_msg(WorkerMsg::ResidentComputeAsync { target, req })?;
            for (cid, tgt) in uploaded_cp_textures {
                self.texture_cache.mark_uploaded(cid, tgt);
            }
            self.check_async_error()?;
            None
        } else {
            let (reply_tx, reply_rx) = mpsc::sync_channel(1);
            let send_res = self
                .ensure_worker_flushed()?
                .send(WorkerMsg::ResidentCompute {
                    target,
                    req,
                    reply: reply_tx,
                });
            if send_res.is_err() {
                self.last_vk_error = Some(String::from("vk_worker_disconnected"));
                return Err(GpuExecError::InvalidSurface("vk_worker_disconnected"));
            }
            let out = self.finish_worker_reply(reply_rx.recv())?;
            for (cid, tgt) in uploaded_cp_textures {
                self.texture_cache.mark_uploaded(cid, tgt);
            }
            Some(out)
        };
        if let Some(t) = t_wk {
            let cp = compute_sink.perf_mut();
            cp.wk_ns = cp
                .wk_ns
                .saturating_add(u64::try_from(t.elapsed().as_nanos()).unwrap_or(u64::MAX));
        }
        if any_resident_write {
            self.resident_write_seq = self.resident_write_seq.wrapping_add(1);
            if let Some(ref mut heap) = self.cached_bindless_heap {
                heap.mark_all_crop_dirty();
            }
        }
        if let Some(ref out) = out_opt
            && !out.newly_dirty_surfaces.is_empty()
        {
            for (img_id, phys) in &out.newly_dirty_surfaces {
                let work_seq = self.next_work_seq();
                bus.mark_gpu_image_producer_ranges(*img_id, phys, work_seq)?;
            }
        }

        let t_wb = timers_enabled.then(Instant::now);
        let mut wb_ssbo_bytes = 0u64;
        // Mark writable resident compute SSBOs GPU-dirty and arm fastmem producer ownership ONLY
        // on the page-aligned writable subrange `[off_pg..end_pg)` so pure-GPU SSBOs stay in VRAM
        // without false-sharing faults on unrelated buffers in the read-only `[0..off_pg)` prefix.
        if !pre_registered_dirty_ssbos {
            for (entry_base, content_id, raw_off, raw_end) in dirty_rw_targets.drain(..) {
                if let Some(entry_len) = self
                    .ssbo_content_cache
                    .mark_entry_gpu_dirty(entry_base, content_id)
                {
                    let va_start = entry_base.saturating_add(raw_off);
                    let va_end = entry_base.saturating_add(raw_end);
                    let va_pg_start = (va_start & !0xFFF).max(entry_base);
                    let va_pg_end = (va_end.saturating_add(0xFFF) & !0xFFF)
                        .min(entry_base.saturating_add(entry_len));
                    let off_pg = va_pg_start.saturating_sub(entry_base);
                    let end_pg = va_pg_end.saturating_sub(entry_base);
                    if off_pg >= end_pg {
                        continue;
                    }
                    let producer_id = ssbo_producer_id(content_id);
                    let cur_ssbo_gen = self.dirty_ssbos.mutation_gen();
                    if self.local_dirty_ssbo_gen != cur_ssbo_gen {
                        self.local_dirty_ssbo_spans.clear();
                        self.local_dirty_ssbo_gen = cur_ssbo_gen;
                    }
                    let already_covered =
                        self.local_dirty_ssbo_spans
                            .get(&content_id)
                            .is_some_and(|spans| {
                                spans.iter().any(|&(s, e)| off_pg >= s && end_pg <= e)
                            });
                    if already_covered {
                        continue;
                    }
                    let live_spans = self.dirty_ssbos.clone_dirty_spans(content_id);
                    let missing = subtract_dirty_spans(off_pg, end_pg, &live_spans);
                    if missing.is_empty() {
                        self.local_dirty_ssbo_spans.insert(content_id, live_spans);
                        continue;
                    }
                    let mut add_segments: Vec<(u64, u64, u64)> = Vec::new();
                    for &(ms, me) in &missing {
                        let span_len = me.saturating_sub(ms);
                        if span_len == 0 {
                            continue;
                        }
                        if let Ok(pr) = self.phys_range_cache.resolve(
                            GpuVAddr::new(entry_base.saturating_add(ms)),
                            ByteLen::new(span_len),
                            bus,
                        ) && !pr.is_empty()
                        {
                            let mut seg_va_off = ms;
                            for &(pa, seg_len) in pr.iter() {
                                add_segments.push((seg_va_off, pa, seg_len));
                                seg_va_off = seg_va_off.saturating_add(seg_len);
                            }
                            newly_dirty_ssbos.push((producer_id, pr));
                        }
                    }
                    if !add_segments.is_empty() {
                        let ws = self.next_work_seq();
                        let (updated_spans, new_gen) = self.dirty_ssbos.insert_dirty_spans(
                            entry_base,
                            content_id,
                            ws.get(),
                            &missing,
                            &add_segments,
                        );
                        if self.local_dirty_ssbo_gen.wrapping_add(1) == new_gen {
                            self.local_dirty_ssbo_gen = new_gen;
                            self.local_dirty_ssbo_spans
                                .insert(content_id, updated_spans);
                        } else {
                            self.local_dirty_ssbo_spans.clear();
                            self.local_dirty_ssbo_gen = new_gen;
                            self.local_dirty_ssbo_spans
                                .insert(content_id, updated_spans);
                        }
                    }
                }
            }
            if !newly_dirty_ssbos.is_empty() {
                for (producer_id, phys) in &newly_dirty_ssbos {
                    let work_seq = self.next_work_seq();
                    bus.mark_gpu_image_producer_ranges(*producer_id, phys, work_seq)?;
                }
            }
        }
        let mut wb_img_bytes = 0u64;
        let defer_status = if let Some(out) = out_opt {
            for diff in &out.resident_ssbo_diffs {
                for (_, bytes) in &diff.spans {
                    wb_ssbo_bytes = wb_ssbo_bytes.saturating_add(bytes.len() as u64);
                }
                if let Some(&(_, aligned_base, _, _, _)) =
                    resident_rw_meta.iter().find(|m| m.0 == diff.binding)
                {
                    self.ssbo_content_cache.apply_gpu_writeback_spans(
                        aligned_base,
                        &diff.spans,
                        bus,
                    )?;
                }
            }
            for (_, b) in &out.inline_ssbo_readbacks {
                wb_ssbo_bytes = wb_ssbo_bytes.saturating_add(b.len() as u64);
            }
            for (_, b) in &out.image_readbacks {
                wb_img_bytes = wb_img_bytes.saturating_add(b.len() as u64);
            }
            if !out.inline_ssbo_readbacks.is_empty() || !out.image_readbacks.is_empty() {
                write_compute_readbacks_to_bus(
                    &fetched_ssbos.writebacks,
                    &out.inline_ssbo_readbacks,
                    &image_writebacks,
                    &out.image_readbacks,
                    snapshot.is_ampere_shader,
                    bus,
                )?;
            }
            out.defer_status
        } else {
            0
        };
        {
            let cp = compute_sink.perf_mut();
            cp.wb_ssbo_bytes = cp.wb_ssbo_bytes.saturating_add(wb_ssbo_bytes);
            cp.wb_img_bytes = cp.wb_img_bytes.saturating_add(wb_img_bytes);
            if let Some(t) = t_wb {
                cp.wb_ns = cp
                    .wb_ns
                    .saturating_add(u64::try_from(t.elapsed().as_nanos()).unwrap_or(u64::MAX));
            }
            match defer_status {
                0 => cp.deferred_dispatches = cp.deferred_dispatches.saturating_add(1),
                1 => cp.sync_wr_ssbo_dispatches = cp.sync_wr_ssbo_dispatches.saturating_add(1),
                2 => cp.sync_wr_simg_dispatches = cp.sync_wr_simg_dispatches.saturating_add(1),
                _ => cp.sync_other_dispatches = cp.sync_other_dispatches.saturating_add(1),
            }
            cp.bus_ssbo_lands = self.dirty_ssbos.bus_lands();
            cp.host_ssbo_lands = self.dirty_ssbos.host_lands();
        }
        newly_dirty_ssbos.clear();
        resident_rw_meta.clear();
        cbufs.clear();
        self.scratch_compute_cbufs = cbufs;
        self.scratch_compute_ssbo_acc.ranges = fetched_ssbos.ranges;
        self.scratch_compute_ssbo_acc.min_ends = fetched_ssbos.range_min_ends;
        self.scratch_compute_ssbo_acc.writebacks = fetched_ssbos.writebacks;
        self.scratch_compute_ssbo_acc.clear();
        self.scratch_compute_newly_dirty_ssbos = newly_dirty_ssbos;
        self.scratch_compute_dirty_rw_targets = dirty_rw_targets;
        self.scratch_compute_rw_meta = resident_rw_meta;
        compute_sink.record_resident_dispatch_ok(probed_bytes);
        Ok(true)
    }

    /// Executes `op` GPU-to-GPU over [`ResidentSurfaceTable`] when eligible, returning `Ok(true)`,
    /// or `Ok(false)` to fall back to the standalone 2D path.
    #[expect(
        clippy::too_many_lines,
        reason = "orchestrates resident 2D blit with alias pre-landing, RO arming, and Verify oracle"
    )]
    pub fn try_resident_blit_2d(
        &mut self,
        op: &Maxwell2dBlitOp,
        bus: &mut dyn GpuMemoryBus,
    ) -> Result<bool, GpuExecError> {
        let t_rblit = Instant::now();
        self.step_rdc_capture();
        if !self.can_execute_resident_2d_blit(op) {
            return Ok(false);
        }
        let Some((src_offsets, dst_offsets)) = compute_fermi2d_blit_regions(op)? else {
            return Ok(true);
        };
        let (mut src_vk_format, src_bpp) = map_fermi2d_format_to_vk(op.src.format)?;
        let (mut dst_vk_format, dst_bpp) = map_fermi2d_format_to_vk(op.dst.format)?;
        let (mut src_key, src_footprint) = build_fermi2d_resident_key(
            &op.src,
            src_vk_format,
            src_bpp,
            &mut self.phys_range_cache,
            bus,
        )?;
        let (mut dst_key, dst_footprint) = build_fermi2d_resident_key(
            &op.dst,
            dst_vk_format,
            dst_bpp,
            &mut self.phys_range_cache,
            bus,
        )?;

        let target = ActiveSessionKey::single(
            dst_key.width.max(1),
            dst_key.height.max(1),
            MaxwellRtFormat::A8B8G8R8Unorm,
            None,
            Maxwell3dSampleCount::S1,
        );
        let mut snapshots = self.query_resident_surfaces(&target)?;
        let is_verify_blit = self.config.residency_mode == GpuResidencyMode::Verify;
        let dst_full_overwrite = dst_offsets[0].x == 0
            && dst_offsets[0].y == 0
            && dst_offsets[1].x == i32::try_from(op.dst.width).unwrap_or(-1)
            && dst_offsets[1].y == i32::try_from(op.dst.height).unwrap_or(-1);
        let forward_1to1 = src_offsets[1].x > src_offsets[0].x
            && src_offsets[1].y > src_offsets[0].y
            && dst_offsets[1].x > dst_offsets[0].x
            && dst_offsets[1].y > dst_offsets[0].y
            && src_offsets[1].x.abs_diff(src_offsets[0].x)
                == dst_offsets[1].x.abs_diff(dst_offsets[0].x)
            && src_offsets[1].y.abs_diff(src_offsets[0].y)
                == dst_offsets[1].y.abs_diff(dst_offsets[0].y);
        // Keep Fermi 2D copies/blits of resident `Z32_FLOAT` (`0x0A`, 4 bpp) depth buffers read
        // as `R32_SFLOAT` entirely on GPU:
        // - For 1:1 full-overwrite `R32_SFLOAT -> R32_SFLOAT` where `dst` is not already color,
        //   keep `dst` as `D32_SFLOAT_S8_UINT` via `vkCmdCopyImage` on `DEPTH`.
        // - For 1:1 copies into color `R32_SFLOAT`, copy `DEPTH -> scratch buffer -> COLOR`.
        // - For scaled/partial/format-converting blits, copy `DEPTH -> scratch buffer -> pooled
        //   R32_SFLOAT image` and `vkCmdBlitImage` into `dst`.
        let mut src_is_depth_copy = false;
        let mut dst_is_depth_copy = false;
        if !is_verify_blit
            && src_vk_format == vk::Format::R32_SFLOAT
            && !ranges_overlap(&src_key.phys_ranges, &dst_key.phys_ranges)
            && let Some(depth_snap) = snapshots.iter().find(|s| {
                s.dirty_on_gpu
                    && s.key.is_depth_stencil
                    && s.key.bpp_bytes == 4
                    && s.key.zeta_guest_format == Some(0x0A)
                    && s.key.width == src_key.width
                    && s.key.height == src_key.height
                    && s.key.layout == src_key.layout
                    && s.key.phys_ranges == src_key.phys_ranges
            })
        {
            let can_keep_dst_depth = dst_full_overwrite
                && forward_1to1
                && dst_vk_format == vk::Format::R32_SFLOAT
                && !snapshots
                    .iter()
                    .any(|s| s.key == dst_key && !s.key.is_depth_stencil);
            src_key = depth_snap.key.clone();
            src_vk_format = depth_snap.base_format;
            src_is_depth_copy = true;
            if can_keep_dst_depth {
                dst_vk_format = depth_snap.base_format;
                dst_key.is_depth_stencil = true;
                dst_key.canonical_format = depth_snap.key.canonical_format;
                dst_key.zeta_guest_format = Some(0x0A);
                dst_is_depth_copy = true;
            }
        }
        // Keep 1:1 Fermi 2D raw color copies of same-bpp resident surfaces (e.g. `A2B10G10R10`
        // copied via Fermi2D `A8B8G8R8`) entirely on GPU without landing to RAM.
        if !is_verify_blit
            && forward_1to1
            && src_vk_format == dst_vk_format
            && !src_is_depth_copy
            && !ranges_overlap(&src_key.phys_ranges, &dst_key.phys_ranges)
            && !snapshots.iter().any(|s| s.key == src_key)
            && let Some(src_alias) = snapshots.iter().find(|s| {
                s.dirty_on_gpu
                    && !s.key.is_depth_stencil
                    && s.key.bpp_bytes == src_key.bpp_bytes
                    && s.key.width == src_key.width
                    && s.key.height == src_key.height
                    && s.key.layout == src_key.layout
                    && s.key.phys_ranges == src_key.phys_ranges
            })
        {
            src_key = src_alias.key.clone();
            src_vk_format = src_alias.base_format;
            if dst_full_overwrite {
                let dst_other_fmt = snapshots
                    .iter()
                    .any(|s| s.key == dst_key && s.base_format != src_alias.base_format);
                if !dst_other_fmt {
                    dst_key.canonical_format = src_alias.key.canonical_format;
                    dst_vk_format = src_alias.base_format;
                }
            }
        }
        let distinct_overlap =
            src_key != dst_key && ranges_overlap(&src_key.phys_ranges, &dst_key.phys_ranges);
        let resident_format = |key: &ResidentSurfaceKey| {
            snapshots
                .iter()
                .find(|s| &s.key == key)
                .map(|s| s.base_format)
        };
        let (src_resident, dst_resident) = (resident_format(&src_key), resident_format(&dst_key));
        // A 1:1 copy between sRGB/UNORM aliases stays resident as a raw image copy.
        let format_mismatch = (src_resident.is_some_and(|f| f != src_vk_format)
            || dst_resident.is_some_and(|f| f != dst_vk_format))
            && !crate::maxwell_3d::resident_blit_is_raw_alias_copy(
                &src_offsets,
                &dst_offsets,
                [(src_vk_format, src_resident), (dst_vk_format, dst_resident)],
            );
        if distinct_overlap || format_mismatch {
            let mut overlap_phys = Vec::with_capacity(
                src_key
                    .phys_ranges
                    .len()
                    .saturating_add(dst_key.phys_ranges.len()),
            );
            overlap_phys.extend_from_slice(&src_key.phys_ranges);
            overlap_phys.extend_from_slice(&dst_key.phys_ranges);
            normalize_phys_ranges(&mut overlap_phys);
            let landed = self
                .land_handle()
                .land_overlapping_phys_ranges(&overlap_phys, bus)?;
            if landed > 0 {
                self.perf.land_rblit_calls.fetch_add(1, Ordering::Relaxed);
            }
            return Ok(false);
        }
        let target_keys = [
            (&src_key, false),
            (&dst_key, dst_full_overwrite && !is_verify_blit),
        ];
        let superseded_image_ids =
            self.pre_land_for_resident_keys(&target_keys, &mut snapshots, &target, bus)?;

        let src_snap = snapshots.iter().find(|s| s.key == src_key);
        let src_hit = src_snap.is_some_and(|s| {
            s.dirty_on_gpu
                || (!s.page_stamps.is_empty()
                    && ((s.region_write_epoch.is_some()
                        && bus.region_write_epoch_for_gpu_range(
                            op.src.address,
                            ByteLen::new(src_footprint),
                        ) == s.region_write_epoch)
                        || bus.validate_gpu_page_epochs_for_range(
                            op.src.address,
                            ByteLen::new(src_footprint),
                            &s.page_stamps,
                        )))
        });
        let mut src_page_stamps: Arc<[(PageIndex, ContentEpoch)]> = Arc::from([]);
        let initial_src = if src_hit {
            self.resident_rt_hits.fetch_add(1, Ordering::Relaxed);
            None
        } else {
            self.resident_rt_misses.fetch_add(1, Ordering::Relaxed);
            if let Ok(Some(stamps)) =
                bus.arm_ro_gpu_range(op.src.address, ByteLen::new(src_footprint))
            {
                src_page_stamps = Arc::from(stamps);
            }
            Some(read_fermi2d_surface_layer_with_gob_swap(
                &op.src,
                src_bpp,
                self.config.turing_gob_swap,
                bus,
            )?)
        };
        let src_region_write_epoch = if src_hit {
            None
        } else {
            bus.region_write_epoch_for_gpu_range(op.src.address, ByteLen::new(src_footprint))
        };

        let dst_snap = snapshots.iter().find(|s| s.key == dst_key);
        let dst_hit = dst_snap.is_some_and(|s| {
            s.dirty_on_gpu
                || (!s.page_stamps.is_empty()
                    && ((s.region_write_epoch.is_some()
                        && bus.region_write_epoch_for_gpu_range(
                            op.dst.address,
                            ByteLen::new(dst_footprint),
                        ) == s.region_write_epoch)
                        || bus.validate_gpu_page_epochs_for_range(
                            op.dst.address,
                            ByteLen::new(dst_footprint),
                            &s.page_stamps,
                        )))
        });
        let mut dst_page_stamps: Arc<[(PageIndex, ContentEpoch)]> = Arc::from([]);
        let initial_dst = if dst_hit {
            self.resident_rt_hits.fetch_add(1, Ordering::Relaxed);
            None
        } else {
            self.resident_rt_misses.fetch_add(1, Ordering::Relaxed);
            if dst_full_overwrite && !is_verify_blit {
                // Full overwrite discards any previous content and immediately marks `dst` as a
                // GPU producer on the worker; skip `arm_ro_gpu_range` so overlapping dirty
                // surfaces covered by this blit are not needlessly landed to RAM.
                None
            } else {
                if let Ok(Some(stamps)) =
                    bus.arm_ro_gpu_range(op.dst.address, ByteLen::new(dst_footprint))
                {
                    dst_page_stamps = Arc::from(stamps);
                }
                Some(read_fermi2d_surface_layer_with_gob_swap(
                    &op.dst,
                    dst_bpp,
                    self.config.turing_gob_swap,
                    bus,
                )?)
            }
        };
        let dst_region_write_epoch = if dst_hit {
            None
        } else {
            bus.region_write_epoch_for_gpu_range(op.dst.address, ByteLen::new(dst_footprint))
        };

        let filter = match op.filter {
            Fermi2dFilter::Point => vk::Filter::NEAREST,
            Fermi2dFilter::Bilinear => vk::Filter::LINEAR,
        };
        let is_verify = self.config.residency_mode == GpuResidencyMode::Verify;
        let verify_pre = if is_verify {
            let s_px = match initial_src {
                Some(ref px) => px.clone(),
                None => self
                    .readback_resident_surface_for_verify(&src_key)?
                    .map_or_else(Vec::new, |(c, _)| c),
            };
            let d_px = match initial_dst {
                Some(ref px) => px.clone(),
                None => self
                    .readback_resident_surface_for_verify(&dst_key)?
                    .map_or_else(Vec::new, |(c, _)| c),
            };
            Some((s_px, d_px))
        } else {
            None
        };

        let src_phys = Arc::clone(&src_key.phys_ranges);
        let dst_phys = Arc::clone(&dst_key.phys_ranges);
        let dst_key_verify = dst_key.clone();
        let fermi2d_to_z32_meta = |surf: &Fermi2dSurface,
                                   footprint: u64|
         -> Result<ResidentSurfacePackingMeta, GpuExecError> {
            let layout = match surf.layout {
                Fermi2dSurfaceLayout::Linear { .. } => Maxwell3dSurfaceLayout::Linear,
                Fermi2dSurfaceLayout::BlockLinear {
                    block_height_log2,
                    block_depth_log2,
                } => Maxwell3dSurfaceLayout::BlockLinear {
                    block_height_log2,
                    block_depth_log2,
                },
            };
            let range =
                viberden_gpu_core::GpuVAddrRange::new(surf.address, ByteLen::new(footprint.max(1)))
                    .map_err(|_| GpuExecError::InvalidSurface("fermi2d_surface_range_overflow"))?;
            Ok(ResidentSurfacePackingMeta::DepthStencil {
                zeta: viberden_gpu_core::Maxwell3dZetaTarget {
                    address: surf.address,
                    width: surf.width,
                    height: surf.height,
                    depth: 1,
                    layer_stride: 0,
                    is_volume: false,
                    format: 0x0A,
                    layout,
                    enabled: true,
                    range,
                },
            })
        };
        let src_packing_meta = if src_is_depth_copy {
            fermi2d_to_z32_meta(&op.src, src_footprint)?
        } else {
            ResidentSurfacePackingMeta::Fermi2d {
                surface: op.src,
                bpp_bytes: src_bpp,
            }
        };
        let dst_packing_meta = if dst_is_depth_copy {
            fermi2d_to_z32_meta(&op.dst, dst_footprint)?
        } else {
            ResidentSurfacePackingMeta::Fermi2d {
                surface: op.dst,
                bpp_bytes: dst_bpp,
            }
        };
        let req = Box::new(WorkerResidentBlit2dReq {
            target,
            src_key,
            src_vk_format,
            initial_src,
            src_packing_meta,
            src_region_write_epoch,
            src_page_stamps,
            dst_key,
            dst_vk_format,
            initial_dst,
            dst_packing_meta,
            dst_region_write_epoch,
            dst_page_stamps,
            src_offsets,
            dst_offsets,
            filter,
            force_flush: is_verify,
        });
        let dst_already_dirty = dst_snap.is_some_and(|s| s.dirty_on_gpu);
        if !is_verify && dst_already_dirty {
            self.check_async_error()?;
            self.send_async_worker_msg(WorkerMsg::ResidentBlit2dAsync { req })?;
            self.resident_2d_blits.fetch_add(1, Ordering::Relaxed);
            self.resident_write_seq = self.resident_write_seq.wrapping_add(1);
            if let Some(ref mut heap) = self.cached_bindless_heap {
                heap.mark_crop_dirty_for_ranges(&dst_phys);
            }
            Vk3dPerfAtomics::add_ns(&self.perf.rblit_ns, t_rblit);
            return Ok(true);
        }
        let (reply_tx, reply_rx) = mpsc::sync_channel(1);
        let send_res = self
            .ensure_worker_flushed()?
            .send(WorkerMsg::ResidentBlit2d {
                req,
                reply: reply_tx,
            });
        if send_res.is_err() {
            self.last_vk_error = Some(String::from("vk_worker_disconnected"));
            return Err(GpuExecError::InvalidSurface("vk_worker_disconnected"));
        }
        let t_rblit_w = Instant::now();
        let Some((dst_img_id, _dst_gen, newly_dirty, _dirty_count)) =
            self.finish_worker_reply(reply_rx.recv())?
        else {
            Vk3dPerfAtomics::add_ns(&self.perf.worker_wait_ns, t_rblit_w);
            let mut overlap_phys =
                Vec::with_capacity(src_phys.len().saturating_add(dst_phys.len()));
            overlap_phys.extend_from_slice(&src_phys);
            overlap_phys.extend_from_slice(&dst_phys);
            normalize_phys_ranges(&mut overlap_phys);
            let landed = self
                .land_handle()
                .land_overlapping_phys_ranges(&overlap_phys, bus)?;
            if landed > 0 {
                self.perf.land_rblit_calls.fetch_add(1, Ordering::Relaxed);
            }
            return Ok(false);
        };
        self.resident_2d_blits.fetch_add(1, Ordering::Relaxed);
        self.resident_write_seq = self.resident_write_seq.wrapping_add(1);
        if let Some(ref mut heap) = self.cached_bindless_heap {
            heap.mark_crop_dirty_for_ranges(&dst_phys);
        }
        Vk3dPerfAtomics::add_ns(&self.perf.worker_wait_ns, t_rblit_w);
        Vk3dPerfAtomics::add_ns(&self.perf.rblit_ns, t_rblit);
        if newly_dirty {
            let work_seq = self.next_work_seq();
            bus.mark_gpu_image_producer_ranges(dst_img_id, &dst_phys, work_seq)?;
        }
        for old_id in superseded_image_ids {
            if old_id != dst_img_id {
                bus.discard_gpu_image_producer(old_id)?;
            }
        }

        if let Some((pre_src, pre_dst)) = verify_pre {
            // Compare resident GPU blit result against exact standalone Fermi 2D GPU blit.
            struct VerifyBlitBus {
                spans: Vec<(u64, Vec<u8>)>,
            }
            impl GpuMemoryBus for VerifyBlitBus {
                fn read_gpu(
                    &mut self,
                    gpu_va: GpuVAddr,
                    dst: &mut [u8],
                ) -> Result<(), GpuExecError> {
                    let dst_start = gpu_va.get();
                    dst.fill(0);
                    for (span_start, span_bytes) in &self.spans {
                        let span_end = span_start
                            .saturating_add(u64::try_from(span_bytes.len()).unwrap_or(u64::MAX));
                        let dst_end =
                            dst_start.saturating_add(u64::try_from(dst.len()).unwrap_or(u64::MAX));
                        let ov_start = dst_start.max(*span_start);
                        let ov_end = dst_end.min(span_end);
                        if ov_start < ov_end {
                            let src_off =
                                usize::try_from(ov_start.saturating_sub(*span_start)).unwrap_or(0);
                            let dst_off =
                                usize::try_from(ov_start.saturating_sub(dst_start)).unwrap_or(0);
                            let len = usize::try_from(ov_end.saturating_sub(ov_start)).unwrap_or(0);
                            if let (Some(dst_slice), Some(src_slice)) = (
                                dst.get_mut(dst_off..dst_off.saturating_add(len)),
                                span_bytes.get(src_off..src_off.saturating_add(len)),
                            ) {
                                dst_slice.copy_from_slice(src_slice);
                            }
                        }
                    }
                    Ok(())
                }
                fn write_gpu(&mut self, gpu_va: GpuVAddr, src: &[u8]) -> Result<(), GpuExecError> {
                    let start = gpu_va.get();
                    if let Some((_, existing)) = self
                        .spans
                        .iter_mut()
                        .find(|(s, b)| *s == start && b.len() == src.len())
                    {
                        existing.copy_from_slice(src);
                    } else {
                        self.spans.push((start, src.to_vec()));
                    }
                    Ok(())
                }
                fn increment_syncpoint(&mut self, _id: u32) -> Result<(), GpuExecError> {
                    Ok(())
                }
                fn timestamp_ns(&self) -> u64 {
                    0
                }
            }
            let mut vbus = VerifyBlitBus { spans: Vec::new() };
            write_fermi2d_surface_layer(&op.src, src_bpp, &pre_src, &mut vbus)?;
            write_fermi2d_surface_layer(&op.dst, dst_bpp, &pre_dst, &mut vbus)?;
            let validation = self.config.validation;
            let exact_sink = self.verify_blit_sink.get_or_insert_with(|| {
                Box::new(crate::fermi_2d_sink::VkFermi2dSink::new(
                    crate::fermi_2d_sink::VkFermi2dSinkConfig {
                        validation,
                        ..crate::fermi_2d_sink::VkFermi2dSinkConfig::default()
                    },
                ))
            });
            if exact_sink.blit_2d(op, &mut vbus).is_ok() {
                let exact_dst = read_fermi2d_surface_layer(&op.dst, dst_bpp, &mut vbus)?;
                if let Some((res_dst, _)) =
                    self.readback_resident_surface_for_verify(&dst_key_verify)?
                    && exact_dst != res_dst
                {
                    self.rt_verify_mismatches.fetch_add(1, Ordering::Relaxed);
                }
            } else {
                self.rt_verify_skipped.fetch_add(1, Ordering::Relaxed);
            }
        }
        Ok(true)
    }

    /// Returns a snapshot of cumulative timing and cache breakdown counters.
    #[must_use]
    pub fn perf_snapshot(&self) -> Vk3dPerfSnapshot {
        self.perf.snapshot()
    }

    /// Returns a cloneable [`VkMaxwell3dLandHandle`] for on-demand landing of dirty resident surfaces.
    #[must_use]
    pub fn land_handle(&self) -> VkMaxwell3dLandHandle {
        VkMaxwell3dLandHandle {
            worker_tx: Arc::clone(&self.worker_tx_shared),
            pending_async: Arc::clone(&self.pending_async),
            dirty_surfaces: Arc::clone(&self.dirty_surfaces),
            dirty_ssbos: Arc::clone(&self.dirty_ssbos),
            early_ssbo_lander: Arc::clone(&self.early_ssbo_lander),
            has_early_ssbo_lander: Arc::clone(&self.has_early_ssbo_lander),
            resident_rt_landings: Arc::clone(&self.resident_rt_landings),
            turing_gob_swap: self.config.turing_gob_swap,
            perf: Arc::clone(&self.perf),
        }
    }

    /// Flushes all deferred GPU-dirty writable resident SSBOs back to guest RAM (called at the end
    /// of each `submit_gpfifo` before returning control to guest CPU threads).
    /// Returns `(wb_ssbo_bytes, wb_ns)` for compute perf accounting.
    pub fn flush_dirty_ssbos(
        &mut self,
        bus: &mut dyn GpuMemoryBus,
    ) -> Result<(u64, u64), GpuExecError> {
        self.ssbo_content_cache.sync_landed_ssbos(bus);
        let dirty = self.dirty_ssbos.take_all();
        if dirty.is_empty() {
            return Ok((0, 0));
        }
        let t0 = Instant::now();
        if let Err(err) = self.flush_pending_async_msgs() {
            self.dirty_ssbos.restore_records(dirty);
            return Err(err);
        }
        let tx = {
            let guard = self
                .worker_tx_shared
                .lock()
                .unwrap_or_else(PoisonError::into_inner);
            guard.clone()
        };
        let Some(tx) = tx else {
            self.dirty_ssbos.restore_records(dirty);
            return Err(GpuExecError::InvalidSurface("vk_worker_disconnected"));
        };
        let (reply_tx, reply_rx) = mpsc::sync_channel(1);
        if tx
            .send(WorkerMsg::ReadbackDirtySsbos {
                content_ids: None,
                reply: reply_tx,
            })
            .is_err()
        {
            self.dirty_ssbos.restore_records(dirty);
            return Err(GpuExecError::InvalidSurface("vk_worker_disconnected"));
        }
        let diffs = match self.finish_worker_reply(reply_rx.recv()) {
            Ok(diffs) => diffs,
            Err(err) => {
                self.dirty_ssbos.restore_records(dirty);
                return Err(err);
            }
        };
        let mut wb_bytes = 0u64;
        for rec in &dirty {
            let gpu_spans = diffs
                .iter()
                .find(|(cid, _)| *cid == rec.content_id)
                .map_or_else(Vec::new, |(_, s)| s.clone());
            if !gpu_spans.is_empty() || !rec.pending_overlays.is_empty() {
                for (_, data) in &gpu_spans {
                    wb_bytes = wb_bytes.saturating_add(data.len() as u64);
                }
                let spans = merge_pending_overlays(gpu_spans, &rec.pending_overlays);
                self.ssbo_content_cache
                    .apply_gpu_writeback_spans(rec.entry_base, &spans, bus)?;
            } else {
                self.ssbo_content_cache
                    .clear_entry_gpu_dirty(rec.entry_base);
            }
        }
        let wb_ns = u64::try_from(t0.elapsed().as_nanos()).unwrap_or(u64::MAX);
        Ok((wb_bytes, wb_ns))
    }

    /// Returns a cloneable [`VkMaxwell3dPresentHandle`] when direct WSI window presentation is
    /// configured via [`VkMaxwell3dSinkConfig::window_present`], or `None` in headless mode.
    #[must_use]
    pub fn present_handle(&self) -> Option<VkMaxwell3dPresentHandle> {
        self.config.window_present.as_ref()?;
        Some(VkMaxwell3dPresentHandle {
            worker_tx: Arc::clone(&self.worker_tx_shared),
            shader_builds: Arc::clone(&self.config.shader_builds),
            swapchain_stats: Arc::clone(&self.swapchain_stats),
        })
    }

    /// Returns cumulative resident RT/ZETA hits.
    #[must_use]
    pub fn resident_rt_hits(&self) -> u64 {
        self.resident_rt_hits.load(Ordering::Relaxed)
    }

    /// Returns cumulative resident RT/ZETA misses.
    #[must_use]
    pub fn resident_rt_misses(&self) -> u64 {
        self.resident_rt_misses.load(Ordering::Relaxed)
    }

    /// Returns cumulative resident RT/ZETA landings to guest RAM.
    #[must_use]
    pub fn resident_rt_landings(&self) -> u64 {
        self.resident_rt_landings.load(Ordering::Relaxed)
    }

    /// Returns cumulative resident RT-as-texture direct binding hits.
    #[must_use]
    pub fn resident_rt_as_tex_hits(&self) -> u64 {
        self.resident_rt_as_tex_hits.load(Ordering::Relaxed)
    }

    /// Returns cumulative resident RT feedback-loop GPU-to-GPU copies.
    #[must_use]
    pub fn resident_rt_feedback_copies(&self) -> u64 {
        self.resident_rt_feedback_copies.load(Ordering::Relaxed)
    }

    /// Returns cumulative `GpuResidencyMode::Verify` RT/ZETA mismatches.
    #[must_use]
    pub fn rt_verify_mismatches(&self) -> u64 {
        self.rt_verify_mismatches.load(Ordering::Relaxed)
    }

    /// Returns cumulative `GpuResidencyMode::Verify` draws skipped due to resident texture bindings (`[D4]`).
    #[must_use]
    pub fn rt_verify_skipped(&self) -> u64 {
        self.rt_verify_skipped.load(Ordering::Relaxed)
    }

    #[cfg(test)]
    pub(crate) fn new_with_d24_unorm_s8(config: VkMaxwell3dSinkConfig, allow_d24: bool) -> Self {
        let mut sink = Self::new(config);
        sink.allow_d24_unorm_s8 = allow_d24;
        sink
    }

    /// Returns `true` if the dedicated Vulkan owner thread has been lazily spawned.
    #[must_use]
    pub const fn has_spawned_worker(&self) -> bool {
        self.worker.is_some()
    }

    /// Returns the last [`VkBackendError`] message captured from the Vulkan owner thread, if any.
    #[must_use]
    pub fn last_vk_error(&self) -> Option<&str> {
        self.last_vk_error.as_deref()
    }

    /// Returns the cumulative count of shader translation watchdog alerts observed by this sink.
    #[must_use]
    pub const fn shader_watchdog_reports(&self) -> u64 {
        self.shader_watchdog_reports
    }

    /// Returns the most recent formatted shader translation watchdog alert, if any.
    #[must_use]
    pub fn last_shader_watchdog(&self) -> Option<&str> {
        self.last_shader_watchdog.as_deref()
    }

    /// Returns the cumulative count of compiled Vulkan graphics pipelines evicted by the session pool.
    #[must_use]
    pub fn pipelines_evicted(&self) -> u64 {
        self.pipelines_evicted.load(Ordering::Relaxed)
    }

    /// Returns the count of validated disk `VkPipelineCache` blobs loaded when opening sessions.
    #[must_use]
    pub fn pipeline_cache_loaded(&self) -> u64 {
        self.pipeline_cache_loaded.load(Ordering::Relaxed)
    }

    /// Returns the count of corrupted/mismatched disk `VkPipelineCache` files rejected and rebuilt clean.
    #[must_use]
    pub fn pipeline_cache_rebuilt(&self) -> u64 {
        self.pipeline_cache_rebuilt.load(Ordering::Relaxed)
    }

    /// Returns the count of `VkPipelineCache` blobs atomically saved to disk on teardown.
    #[must_use]
    pub fn pipeline_cache_saved(&self) -> u64 {
        self.pipeline_cache_saved.load(Ordering::Relaxed)
    }

    /// Returns the count of `VkPipelineCache` export/I/O errors encountered during teardown save.
    #[must_use]
    pub fn pipeline_cache_save_errors(&self) -> u64 {
        self.pipeline_cache_save_errors.load(Ordering::Relaxed)
    }

    /// Returns the most recent `VkPipelineCache` export/I/O save error, if any.
    #[must_use]
    pub fn last_pipeline_cache_save_error(&self) -> Option<String> {
        self.last_pipeline_cache_save_error
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .clone()
    }

    /// Shuts down the dedicated Vulkan worker thread cleanly, flushing any persisted
    /// `VkPipelineCache` to disk so teardown counters are immediately observable.
    pub fn shutdown_worker(&mut self) {
        *self
            .worker_tx_shared
            .lock()
            .unwrap_or_else(PoisonError::into_inner) = None;
        self.cached_mirror_epoch = 0;
        self.cached_snapshots = Arc::from([]);
        self.cached_bindless_heap = None;
        self.rt_zeta_memo.clear();
        self.stage_tex_bank_memo[0].clear();
        self.stage_tex_bank_memo[1].clear();
        self.draw_shaders_cache.clear();
        self.last_draw_preamble = None;
        if let Some(mut verify_sink) = self.verify_blit_sink.take() {
            let _ = verify_sink.finish();
        }
        self.dirty_surfaces.publish(None);
        if let Some(mut worker) = self.worker.take() {
            let _ = self.pending_async.flush_with_tx(&worker.tx);
            let (reply_tx, reply_rx) = mpsc::sync_channel(1);
            if worker
                .tx
                .send(WorkerMsg::Shutdown { reply: reply_tx })
                .is_ok()
            {
                let _ = reply_rx.recv();
            }
            if let Some(handle) = worker.join.take() {
                let _ = handle.join();
            }
        }
    }

    /// Returns cumulative bytes conservatively marked dirty by `ReadWrite` SSBO readbacks (`#241`).
    #[must_use]
    pub fn ssbo_conservative_dirty_bytes(&self) -> u64 {
        self.ssbo_conservative_dirty_bytes.load(Ordering::Relaxed)
    }

    /// Cumulative draws with OOB vertex/index buffers tolerated via zero-padding / `robustBufferAccess`.
    #[must_use]
    pub fn oob_vertex_index_draws(&self) -> u64 {
        self.oob_vertex_index_draws.load(Ordering::Relaxed)
    }

    /// Cumulative null texture bindings recorded for OOB or zeroed TIC descriptors.
    #[must_use]
    pub fn null_texture_bindings(&self) -> u64 {
        self.null_texture_bindings.load(Ordering::Relaxed)
    }

    /// Cumulative bindless heap `(draws, populated slots fetched, populated TICs left null)`.
    #[must_use]
    pub fn bindless_heap_stats(&self) -> (u64, u64, u64) {
        (
            self.bindless_heap_draws.load(Ordering::Relaxed),
            self.bindless_heap_textures.load(Ordering::Relaxed),
            self.bindless_heap_null_slots.load(Ordering::Relaxed),
        )
    }

    /// Cumulative zero-filled fallback constant buffer bindings in 3D draws.
    #[must_use]
    pub fn zero_cbuf_bindings(&self) -> u64 {
        self.zero_cbuf_bindings.load(Ordering::Relaxed)
    }

    /// Cumulative bytes probed from guest memory across raw-pointer SSBO fetches (`D-W22P1-1`).
    #[must_use]
    pub const fn ssbo_probed_bytes(&self) -> u64 {
        self.ssbo_probed_bytes
    }

    /// Cumulative GPU texture decode cache hits (`#280 [D6]`).
    #[must_use]
    pub const fn texture_cache_hits(&self) -> u64 {
        self.texture_cache.hits
    }

    /// Cumulative GPU texture decode cache misses (`#280 [D6]`).
    #[must_use]
    pub const fn texture_cache_misses(&self) -> u64 {
        self.texture_cache.misses
    }

    /// Cumulative count of resident RO textures promoted to `Volatile` after repeated CPU writes (`Lote 3B`).
    #[must_use]
    pub const fn volatile_promotions(&self) -> u64 {
        self.texture_cache.volatile_promotions
    }

    /// Cumulative O(1) epoch fast-path hits in the texture decode cache (`#375`).
    #[must_use]
    pub const fn epoch_fast_hits(&self) -> u64 {
        self.texture_cache.epoch_fast_hits
    }

    /// Cumulative page-epoch fallback hits in the texture decode cache (`#375`).
    #[must_use]
    pub const fn epoch_fallback_hits(&self) -> u64 {
        self.texture_cache.epoch_fallback_hits
    }

    /// Cumulative texture decode cache mismatches caught in `GpuResidencyMode::Verify` (`#375`).
    #[must_use]
    pub const fn texture_verify_mismatches(&self) -> u64 {
        self.texture_cache.verify_mismatches
    }

    /// Cumulative count of draw calls rejected due to overlapping writable SSBO aliases (`D-W22P1-6`).
    #[must_use]
    pub const fn ssbo_alias_rejects(&self) -> u64 {
        self.ssbo_alias_rejects
    }

    fn fetch_draw_ssbos_recorded<C: AsRef<[u8]>>(
        &mut self,
        vs_ssbos: &[SsboBinding],
        fs_ssbos: &[SsboBinding],
        opt_stages: Option<&OptionalDrawStages>,
        cbufs: &[(ShaderStage, u32, C)],
        native_root_tables: Option<&NativeRootTables>,
        bus: &mut dyn GpuMemoryBus,
    ) -> Result<FetchedDrawSsbos, GpuExecError> {
        if vs_ssbos.is_empty()
            && fs_ssbos.is_empty()
            && !opt_stages.is_some_and(OptionalDrawStages::has_ssbos)
        {
            return Ok(FetchedDrawSsbos::default());
        }
        let align = self
            .translate_config
            .device_caps
            .effective_ssbo_offset_align();
        let t_ssbo = self.perf.start_timer();
        let mut acc = std::mem::take(&mut self.scratch_ssbo_acc);
        acc.clear();
        let mut owners = std::mem::take(&mut self.scratch_ssbo_owners);
        owners.clear();
        let res = fetch_all_draw_ssbos_recorded_into(
            vs_ssbos,
            fs_ssbos,
            opt_stages,
            cbufs,
            native_root_tables,
            align,
            bus,
            &mut self.ssbo_probed_bytes,
            &mut self.ssbo_alias_rejects,
            Some(&mut self.last_vk_error),
            Some(&mut self.ssbo_content_cache),
            Some(&self.dirty_surfaces),
            Some(&self.perf),
            acc,
            owners,
        );
        Vk3dPerfAtomics::add_ns_opt(&self.perf.ssbo_fetch_ns, t_ssbo);
        res
    }

    #[inline]
    fn recycle_fetched_ssbos(&mut self, mut fetched: FetchedDrawSsbos) {
        fetched.slices.clear();
        fetched.ranges.clear();
        fetched.range_min_ends.clear();
        fetched.writebacks.clear();
        fetched.range_owners.clear();
        self.scratch_ssbo_acc.slices = fetched.slices;
        self.scratch_ssbo_acc.ranges = fetched.ranges;
        self.scratch_ssbo_acc.min_ends = fetched.range_min_ends;
        self.scratch_ssbo_acc.writebacks = fetched.writebacks;
        self.scratch_ssbo_owners = fetched.range_owners;
    }

    /// Number of times raw-pointer SSBO probing hit the 16 MiB [`MAX_SSBO_BIND_RANGE`] cap (`#249 [B1]`).
    #[must_use]
    pub const fn ssbo_bind_range_cap_hits(&self) -> u64 {
        self.ssbo_bind_range_cap_hits
    }

    /// Deduplicated diagnostic logs recorded when raw-pointer SSBO probing hits the 16 MiB cap.
    #[must_use]
    pub fn ssbo_cap_logs(&self) -> &[String] {
        &self.ssbo_cap_logs
    }

    /// Returns `true` if `VK_LAYER_KHRONOS_validation` is enabled for this sink.
    #[must_use]
    pub const fn validation_enabled(&self) -> bool {
        self.config.validation
    }

    /// Configures (or clears) the host directory where failed shader binaries are dumped.
    pub fn set_failed_shader_dump_dir(&mut self, dir: Option<std::path::PathBuf>) {
        self.shader_dump = dir.map(|dir| ShaderDumpTarget { dir, all: false });
    }

    /// Enables or disables `Instant::now()` instrumentation inside `Vk3dPerfAtomics`.
    pub fn set_perf_timing_enabled(&self, enabled: bool) {
        self.perf.set_timing_enabled(enabled);
    }

    /// Configures (or clears) where guest shaders are dumped: failed translations always, every
    /// freshly translated shader too when [`ShaderDumpTarget::all`] is set.
    pub fn set_shader_dump(&mut self, target: Option<ShaderDumpTarget>) {
        self.shader_dump = target;
    }

    /// Returns the cumulative count of host I/O errors while dumping failed shaders.
    #[must_use]
    pub const fn failed_shader_dump_errors(&self) -> u64 {
        self.failed_shader_dump_errors
    }

    /// Returns the most recent host I/O error encountered while dumping a failed shader, if any.
    #[must_use]
    pub fn last_failed_shader_dump_error(&self) -> Option<&str> {
        self.last_failed_shader_dump_error.as_deref()
    }

    fn dump_failed_shader(
        &self,
        bytecode: &[u8],
        config: &TranslateConfig,
        err_tag: &'static str,
        err_msg: &str,
    ) -> Result<(), String> {
        let Some(dir) = self.shader_dump.as_ref().map(|t| &t.dir) else {
            return Ok(());
        };
        let stage = if err_tag.contains("vs") { "vs" } else { "fs" };
        let stem = format!("{stage}_{:016x}", fnv1a64(bytecode));
        std::fs::create_dir_all(dir).map_err(|err| {
            format!(
                "failed to create failed-shader dump dir `{}`: {err}",
                dir.display()
            )
        })?;
        let bin_path = dir.join(format!("{stem}.bin"));
        std::fs::write(&bin_path, bytecode).map_err(|err| {
            format!(
                "failed to write failed shader binary `{}`: {err}",
                bin_path.display()
            )
        })?;
        let err_path = dir.join(format!("{stem}.err.txt"));
        std::fs::write(
            &err_path,
            // The config is part of the translation input: without it the failure may not
            // reproduce offline.
            format!("stage={stage}\ntag={err_tag}\nerror={err_msg}\nconfig={config:?}\n"),
        )
        .map_err(|err| {
            format!(
                "failed to write failed shader error report `{}`: {err}",
                err_path.display()
            )
        })?;
        Ok(())
    }

    /// Writes the guest bytecode (`.bin`) and its SPIR-V (`.spv`) once per distinct shader.
    fn dump_translated_shader(&self, bytecode: &[u8], res: &TranslateResult) -> Result<(), String> {
        let Some(target) = self.shader_dump.as_ref().filter(|t| t.all) else {
            return Ok(());
        };
        let stage = match res.stage {
            ShaderStage::Vertex => "vs",
            ShaderStage::TessControl => "tcs",
            ShaderStage::TessEval => "tes",
            ShaderStage::Geometry => "gs",
            ShaderStage::Fragment => "fs",
            ShaderStage::Compute => "cs",
            ShaderStage::Task => "ts",
            ShaderStage::Mesh => "ms",
        };
        let stem = format!("{stage}_{:016x}", fnv1a64(bytecode));
        let spv_path = target.dir.join(format!("{stem}.spv"));
        if spv_path.exists() {
            return Ok(());
        }
        std::fs::create_dir_all(&target.dir).map_err(|err| {
            format!(
                "failed to create shader dump dir `{}`: {err}",
                target.dir.display()
            )
        })?;
        let bin_path = target.dir.join(format!("{stem}.bin"));
        std::fs::write(&bin_path, bytecode)
            .map_err(|err| format!("failed to write `{}`: {err}", bin_path.display()))?;
        let spv: Vec<u8> = res.spirv.iter().flat_map(|w| w.to_le_bytes()).collect();
        std::fs::write(&spv_path, spv)
            .map_err(|err| format!("failed to write `{}`: {err}", spv_path.display()))
    }

    #[cfg(test)]
    fn translate_stage_shader(
        &mut self,
        bytecode: &[u8],
        config: &TranslateConfig,
        err_tag: &'static str,
    ) -> Result<CachedStageTranslation, GpuExecError> {
        self.translate_stage_shader_with_digest(bytecode, None, None, config, err_tag)
    }

    fn translate_stage_shader_with_digest(
        &mut self,
        bytecode: &[u8],
        bytecode_arc: Option<&Arc<[u8]>>,
        pre_digest: Option<ShaderBytecodeDigest>,
        config: &TranslateConfig,
        err_tag: &'static str,
    ) -> Result<CachedStageTranslation, GpuExecError> {
        let digest = pre_digest.or_else(|| {
            MaxwellHeader::parse(bytecode).ok().and_then(|header| {
                bytecode
                    .get(MAXWELL_HEADER_BYTES..)
                    .map(|code| ShaderBytecodeDigest::compute(code, header.stage, &header.raw))
            })
        });
        let cache_key = digest.map(|d| ShaderCacheKey::compute_from_digest(d, config));
        if let Some(key) = cache_key
            && let Some(cached) = self.shader_translation_cache.get(&key)
            && (bytecode_arc.is_some_and(|arc| Arc::ptr_eq(&cached.bytecode, arc))
                || cached.bytecode.as_ref() == bytecode)
        {
            self.perf.shader_tr_hits.fetch_add(1, Ordering::Relaxed);
            return Ok((
                Some(key),
                Arc::clone(&cached.result),
                Arc::clone(&cached.bytecode),
                digest,
            ));
        }
        let t_tr = self.perf.start_timer();
        self.perf.shader_tr_misses.fetch_add(1, Ordering::Relaxed);
        let res = translate_to_spirv(bytecode, config).map_err(|err| {
            let err_msg = err.to_string();
            match self.dump_failed_shader(bytecode, config, err_tag, &err_msg) {
                Ok(()) => {
                    self.last_vk_error = Some(err_msg);
                }
                Err(dump_err) => {
                    self.failed_shader_dump_errors =
                        self.failed_shader_dump_errors.saturating_add(1);
                    self.last_vk_error = Some(format!(
                        "{err_msg} (failed shader dump I/O error: {dump_err})"
                    ));
                    self.last_failed_shader_dump_error = Some(dump_err);
                }
            }
            GpuExecError::InvalidSurface(err_tag)
        })?;
        for alert in &res.stats.watchdog_alerts {
            self.shader_watchdog_reports = self.shader_watchdog_reports.saturating_add(1);
            let h = alert.shader_hash.0;
            self.last_shader_watchdog = Some(format!(
                "pass={} elapsed_ms={} ir_nodes={} hash={:02x}{:02x}{:02x}{:02x}{:02x}{:02x}{:02x}{:02x}",
                alert.pass_name,
                alert.elapsed_ms,
                alert.ir_nodes,
                h[0],
                h[1],
                h[2],
                h[3],
                h[4],
                h[5],
                h[6],
                h[7],
            ));
        }
        if let Err(dump_err) = self.dump_translated_shader(bytecode, &res) {
            self.failed_shader_dump_errors = self.failed_shader_dump_errors.saturating_add(1);
            self.last_failed_shader_dump_error = Some(dump_err);
        }
        let arc_res = Arc::new(res);
        Vk3dPerfAtomics::add_ns_opt(&self.perf.shader_tr_ns, t_tr);
        let arc_bytecode: Arc<[u8]> = bytecode_arc.map_or_else(|| Arc::from(bytecode), Arc::clone);
        if let Some(key) = cache_key {
            if !self.shader_translation_cache.contains_key(&key) {
                while self.shader_translation_cache.len() >= 16_384 {
                    let Some(oldest) = self.shader_translation_fifo.pop_front() else {
                        break;
                    };
                    self.shader_translation_cache.remove(&oldest);
                    self.perf.shader_tr_evicts.fetch_add(1, Ordering::Relaxed);
                }
                self.shader_translation_fifo.push_back(key);
            }
            self.shader_translation_cache.insert(
                key,
                CachedShaderTranslation {
                    bytecode: Arc::clone(&arc_bytecode),
                    result: Arc::clone(&arc_res),
                },
            );
        }
        Ok((cache_key, arc_res, arc_bytecode, digest))
    }

    fn on_worker_error(&mut self, msg: String) {
        self.last_vk_error = Some(msg);
        self.cached_bindless_heap = None;
        self.rt_zeta_memo.clear();
        self.stage_tex_bank_memo[0].clear();
        self.stage_tex_bank_memo[1].clear();
        self.texture_cache.on_worker_reset();
    }

    fn finish_worker_reply<T>(
        &mut self,
        reply: Result<Result<T, VkBackendError>, mpsc::RecvError>,
    ) -> Result<T, GpuExecError> {
        match reply {
            Ok(Ok(val)) => {
                self.last_vk_error = None;
                Ok(val)
            }
            Ok(Err(err)) => {
                self.on_worker_error(err.to_string());
                Err(vk_err_to_exec_err(&err))
            }
            Err(_) => {
                self.on_worker_error(String::from("vk_worker_disconnected"));
                Err(GpuExecError::InvalidSurface("vk_worker_disconnected"))
            }
        }
    }

    #[cfg(test)]
    fn worker_alive_flag(&self) -> Option<Arc<AtomicBool>> {
        self.worker.as_ref().map(|w| Arc::clone(&w.alive))
    }

    /// Number of times the active session recreated its depth-stencil attachment.
    #[must_use]
    pub fn depth_reconfigure_count(&self) -> u64 {
        self.worker
            .as_ref()
            .map_or(0, |w| w.depth_reconfigures.load(Ordering::Relaxed))
    }

    /// Number of times the active session created a `D24UnormS8Uint` depth attachment emulated
    /// via `VK_FORMAT_D32_SFLOAT_S8_UINT`.
    #[must_use]
    pub fn d24_emulated_via_d32_count(&self) -> u64 {
        self.d24_emulated_via_d32_count.load(Ordering::Relaxed)
    }

    /// Returns `true` when the active session's depth target currently emulates `D24UnormS8Uint`
    /// via `VK_FORMAT_D32_SFLOAT_S8_UINT`.
    #[must_use]
    pub fn is_d24_emulated_via_d32(&self) -> bool {
        self.d24_emulated_via_d32.load(Ordering::Relaxed)
    }

    /// Canonical single-line depth format fallback logs recorded by the session (deduplicated).
    #[must_use]
    pub fn depth_fallback_logs(&self) -> Vec<String> {
        self.depth_fallback_logs
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .clone()
    }

    /// Attaches the session's `RenderDoc` capture request (`capture_rdc`).
    pub fn set_rdc_capture(&mut self, capture: Option<Arc<RdcCapture>>) {
        self.rdc_capture = capture;
    }

    /// Opens or closes a requested capture before the next operation is sent to the owner thread.
    fn step_rdc_capture(&mut self) {
        if let Some(capture) = self.rdc_capture.as_ref()
            && let Some(step) = capture.step_due()
        {
            let msg = WorkerMsg::RdcCapture(Arc::clone(capture), step);
            // A dead worker is reported by the operation that follows.
            if let Ok(worker) = self.ensure_worker_flushed() {
                let _ = worker.send(msg);
            }
        }
    }

    fn check_async_error(&mut self) -> Result<(), GpuExecError> {
        let err = self
            .async_error
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .take();
        if let Some(msg) = err {
            self.on_worker_error(msg);
            return Err(GpuExecError::InvalidSurface("vk_worker_async_error"));
        }
        Ok(())
    }

    fn ensure_worker(&mut self) -> Result<&SyncSender<WorkerMsg>, GpuExecError> {
        if self.worker.is_none() {
            self.texture_cache.on_worker_reset();
            let (tx, rx) = mpsc::sync_channel::<WorkerMsg>(4096);
            let cfg = self.config.clone();
            #[cfg(test)]
            let allow_d24_unorm_s8 = self.allow_d24_unorm_s8;
            let alive = Arc::new(AtomicBool::new(true));
            let worker_alive = Arc::clone(&alive);
            let depth_reconfigures = Arc::new(AtomicU64::new(0));
            let worker_depth_reconfigures = Arc::clone(&depth_reconfigures);
            let worker_d24_emulated_count = Arc::clone(&self.d24_emulated_via_d32_count);
            let worker_d24_emulated = Arc::clone(&self.d24_emulated_via_d32);
            let worker_dual_src_blend = Arc::clone(&self.dual_src_blend_supported);
            let worker_demote = Arc::clone(&self.demote_supported);
            let worker_si_ext_fmts = Arc::clone(&self.storage_image_extended_formats_supported);
            let worker_device_local_bytes = Arc::clone(&self.device_local_bytes);
            let worker_depth_fallback_logs = Arc::clone(&self.depth_fallback_logs);
            let worker_pipelines_evicted = Arc::clone(&self.pipelines_evicted);
            let worker_pcache_loaded = Arc::clone(&self.pipeline_cache_loaded);
            let worker_pcache_rebuilt = Arc::clone(&self.pipeline_cache_rebuilt);
            let worker_pcache_saved = Arc::clone(&self.pipeline_cache_saved);
            let worker_pcache_save_errors = Arc::clone(&self.pipeline_cache_save_errors);
            let worker_last_pcache_save_error = Arc::clone(&self.last_pipeline_cache_save_error);
            let worker_ssbo_dirty_bytes = Arc::clone(&self.ssbo_conservative_dirty_bytes);
            let worker_oob_draws = Arc::clone(&self.oob_vertex_index_draws);
            let worker_synced_caps = Arc::clone(&self.synced_device_caps);
            let worker_compute_limits = Arc::clone(&self.synced_compute_limits);
            let worker_resident_batch_flushes = Arc::clone(&self.resident_batch_flushes);
            let worker_mirror_epoch = Arc::clone(&self.mirror_epoch);
            let worker_topology_epoch = Arc::clone(&self.topology_epoch);
            let worker_land_epoch = Arc::clone(&self.land_epoch);
            let worker_dirty_surfaces = Arc::clone(&self.dirty_surfaces);
            let worker_dirty_ssbos = Arc::clone(&self.dirty_ssbos);
            let worker_early_ssbo_lander = Arc::clone(&self.early_ssbo_lander);
            let worker_has_early_ssbo_lander = Arc::clone(&self.has_early_ssbo_lander);
            let worker_swapchain_stats = Arc::clone(&self.swapchain_stats);
            let worker_perf = Arc::clone(&self.perf);
            let worker_async_error = Arc::clone(&self.async_error);
            let worker_draw_req_pool = Arc::clone(&self.draw_req_pool);
            let worker_compute_req_pool = Arc::clone(&self.compute_req_pool);
            let worker_cbuf_arc_pool = Arc::clone(&self.cbuf_arc_pool);
            let worker_preamble_arc_pool = Arc::clone(&self.preamble_arc_pool);
            let worker_pending_async = Arc::clone(&self.pending_async);
            let join = thread::Builder::new()
                .name(String::from("viberden-vk-maxwell3d"))
                .spawn(move || {
                    let state = WorkerState {
                        recording: None,
                        config: cfg,
                        #[cfg(test)]
                        allow_d24_unorm_s8,
                        session: None,
                        depth_reconfigures: worker_depth_reconfigures,
                        d24_emulated_via_d32_count: worker_d24_emulated_count,
                        d24_emulated_via_d32: worker_d24_emulated,
                        dual_src_blend_supported: worker_dual_src_blend,
                        demote_supported: worker_demote,
                        storage_image_extended_formats_supported: worker_si_ext_fmts,
                        device_local_bytes: worker_device_local_bytes,
                        depth_fallback_logs: worker_depth_fallback_logs,
                        pipelines_evicted: worker_pipelines_evicted,
                        pipeline_cache_loaded: worker_pcache_loaded,
                        pipeline_cache_rebuilt: worker_pcache_rebuilt,
                        pipeline_cache_saved: worker_pcache_saved,
                        pipeline_cache_save_errors: worker_pcache_save_errors,
                        last_pipeline_cache_save_error: worker_last_pcache_save_error,
                        ssbo_conservative_dirty_bytes: worker_ssbo_dirty_bytes,
                        oob_vertex_index_draws: worker_oob_draws,
                        synced_device_caps: worker_synced_caps,
                        synced_compute_limits: worker_compute_limits,
                        resident_batch_flushes: worker_resident_batch_flushes,
                        mirror_epoch: worker_mirror_epoch,
                        topology_epoch: worker_topology_epoch,
                        land_epoch: worker_land_epoch,
                        dirty_surfaces: worker_dirty_surfaces,
                        dirty_ssbos: worker_dirty_ssbos,
                        early_ssbo_lander: worker_early_ssbo_lander,
                        has_early_ssbo_lander: worker_has_early_ssbo_lander,
                        swapchain_stats: worker_swapchain_stats,
                        perf: worker_perf,
                        async_error: worker_async_error,
                        draw_req_pool: worker_draw_req_pool,
                        local_recycled_reqs: Vec::with_capacity(DRAW_REQ_BATCH_XFER),
                        compute_req_pool: worker_compute_req_pool,
                        local_recycled_compute_reqs: Vec::with_capacity(COMPUTE_REQ_BATCH_XFER),
                        cbuf_arc_pool: worker_cbuf_arc_pool,
                        local_recycled_cbuf_arcs: Vec::with_capacity(64),
                        preamble_arc_pool: worker_preamble_arc_pool,
                        local_recycled_preambles: Vec::with_capacity(16),
                        pending_async: worker_pending_async,
                        has_eager_ssbo_pending: false,
                        eager_land_armed: false,
                    };
                    state.run(&rx);
                    worker_alive.store(false, Ordering::Release);
                })
                .map_err(|_| GpuExecError::InvalidSurface("vk_worker_spawn_failed"))?;
            *self
                .worker_tx_shared
                .lock()
                .unwrap_or_else(PoisonError::into_inner) = Some(tx.clone());
            self.worker = Some(WorkerHandle {
                tx,
                alive,
                depth_reconfigures,
                join: Some(join),
            });
        }
        self.worker
            .as_ref()
            .map(|w| &w.tx)
            .ok_or(GpuExecError::InvalidSurface("vk_worker_unavailable"))
    }

    fn apply_device_caps(&mut self, caps: ShaderDeviceCaps) {
        self.translate_config.device_caps = caps;
        self.device_caps_synced = true;
        self.draw_shaders_cache.clear();
        self.last_draw_preamble = None;
    }

    fn try_pull_cached_device_caps(&mut self) {
        if self.device_caps_synced {
            return;
        }
        let cached = *self
            .synced_device_caps
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        if let Some(caps) = cached {
            self.apply_device_caps(caps);
        }
    }

    fn sync_device_caps(&mut self, target: &ActiveSessionKey) -> Result<(), GpuExecError> {
        self.try_pull_cached_device_caps();
        if self.device_caps_synced {
            return Ok(());
        }
        let (reply_tx, reply_rx) = mpsc::sync_channel(1);
        let send_res = self
            .ensure_worker_flushed()?
            .send(WorkerMsg::QueryDeviceCaps {
                target: *target,
                reply: reply_tx,
            });
        if send_res.is_err() {
            self.last_vk_error = Some(String::from("vk_worker_disconnected"));
            return Err(GpuExecError::InvalidSurface("vk_worker_disconnected"));
        }
        let caps = self.finish_worker_reply(reply_rx.recv())?;
        self.apply_device_caps(caps);
        Ok(())
    }

    fn translate_stage_with_device_caps_sync<F>(
        &mut self,
        bytecode: &Arc<[u8]>,
        digest: Option<ShaderBytecodeDigest>,
        ctx: &ValidatedDrawContext,
        err_tag: &'static str,
        build_cfg: F,
    ) -> Result<CachedStageTranslation, GpuExecError>
    where
        F: Fn(&TranslateConfig) -> TranslateConfig,
    {
        match self.translate_stage_shader_with_digest(
            bytecode,
            Some(bytecode),
            digest,
            &build_cfg(&self.translate_config),
            err_tag,
        ) {
            Ok(tr) => Ok(tr),
            Err(_)
                if !self.device_caps_synced
                    && self.last_vk_error.as_deref().is_some_and(|m| {
                        m.contains("shaderBufferFloat32AtomicAdd")
                            || m.contains("unsupported shader feature")
                            || m.contains("DeviceCaps::")
                    }) =>
            {
                let target_key = ActiveSessionKey::from_slice(
                    ctx.pixel_width,
                    ctx.height,
                    &ctx.formats,
                    None,
                    Maxwell3dSampleCount::S1,
                );
                self.sync_device_caps(&target_key)?;
                self.translate_stage_shader_with_digest(
                    bytecode,
                    Some(bytecode),
                    digest,
                    &build_cfg(&self.translate_config),
                    err_tag,
                )
            }
            Err(err) => Err(err),
        }
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "translates VS and FS stages with cached bytecode arcs, precomputed digests, and draw config"
    )]
    fn translate_draw_shaders(
        &mut self,
        cmd: &Maxwell3dDrawSnapshot,
        ctx: &ValidatedDrawContext,
        vs_bytecode: &Arc<[u8]>,
        vs_digest: Option<ShaderBytecodeDigest>,
        fs_bytecode: &Arc<[u8]>,
        fs_digest: Option<ShaderBytecodeDigest>,
        alpha_test: Option<viberden_shader::AlphaTestConfig>,
        dual_source_blend: bool,
        xfb_config: Option<&Arc<XfbConfig>>,
    ) -> Result<(CachedStageTranslation, CachedStageTranslation), GpuExecError> {
        let invert_point_coord_y = !cmd.point_sprite_origin_top;
        let y_negate = cmd.window_origin.mode == Maxwell3dWindowOriginMode::LowerLeft;
        let shader_isa = if cmd.is_ampere_shader {
            ShaderIsa::Ampere
        } else {
            ShaderIsa::Maxwell
        };
        if !self.device_caps_synced {
            self.try_pull_cached_device_caps();
        }
        let vertex_input_types = build_vertex_input_types_from_attribs(&cmd.vertex_attribs);
        let demote = self.demote_supported.load(Ordering::Acquire);
        // Heap samplers are indexed by the TIC index when the sampler pool is linked.
        let linked_tsc = ctx.via_header_index;
        let dual_src = dual_source_blend && self.dual_src_blend_supported.load(Ordering::Acquire);
        let vs_is_last_geo = !cmd.tes_program.enabled && !cmd.gs_program.enabled;
        let vs_tr = self.translate_stage_with_device_caps_sync(
            vs_bytecode,
            vs_digest,
            ctx,
            "maxwell3d_vs_translate_failed",
            |base| {
                let mut c = base.clone();
                c.isa = shader_isa;
                if vs_is_last_geo {
                    c.viewport_swizzle = viberden_shader::ViewportSwizzle::from_maxwell_raw(
                        cmd.viewport_swizzle_raw,
                    );
                    c.convert_depth_mode_minus_one_to_one = cmd.depth_mode_minus_one_to_one;
                    c.y_negate = y_negate;
                    c.user_clip_enable = cmd.user_clip_enable;
                    c.xfb = xfb_config.cloned();
                } else {
                    c.xfb = None;
                }
                c.vertex_input_types = vertex_input_types;
                c.linked_tsc = linked_tsc;
                c
            },
        )?;
        let fs_tr = self.translate_stage_with_device_caps_sync(
            fs_bytecode,
            fs_digest,
            ctx,
            "maxwell3d_fs_translate_failed",
            |base| {
                let mut c = translate_config_for_rts(base, &ctx.formats);
                c.isa = shader_isa;
                c.invert_point_coord_y = invert_point_coord_y;
                c.y_negate = y_negate;
                c.alpha_test = alpha_test;
                c.mandated_early_z = cmd.mandated_early_z;
                c.user_clip_enable = cmd.user_clip_enable;
                c.dual_source_blend = dual_src;
                c.demote_to_helper_invocation = demote;
                c.linked_tsc = linked_tsc;
                c
            },
        )?;
        if (!vs_tr.1.resources.ssbos.is_empty() || !fs_tr.1.resources.ssbos.is_empty())
            && !self.device_caps_synced
        {
            let target_key = ActiveSessionKey::from_slice(
                ctx.pixel_width,
                ctx.height,
                &ctx.formats,
                None,
                Maxwell3dSampleCount::S1,
            );
            self.sync_device_caps(&target_key)?;
        }
        Ok((vs_tr, fs_tr))
    }

    fn fetch_and_translate_optional_draw_stages(
        &mut self,
        cmd: &Maxwell3dDrawSnapshot,
        ctx: &ValidatedDrawContext,
        topology: Maxwell3dTopology,
        xfb_config: Option<&Arc<XfbConfig>>,
        bus: &mut dyn GpuMemoryBus,
    ) -> Result<OptionalDrawStages, GpuExecError> {
        let y_negate = cmd.window_origin.mode == Maxwell3dWindowOriginMode::LowerLeft;
        let shader_isa = if cmd.is_ampere_shader {
            ShaderIsa::Ampere
        } else {
            ShaderIsa::Maxwell
        };
        let linked_tsc = ctx.via_header_index;
        let last_geo = if cmd.gs_program.enabled {
            ShaderStage::Geometry
        } else if cmd.tes_program.enabled {
            ShaderStage::TessEval
        } else {
            ShaderStage::Vertex
        };
        let mut fetch_one = |prog: viberden_gpu_core::Maxwell3dShaderProgramSnapshot,
                             stage: ShaderStage,
                             bg_stage: usize,
                             err_op: &'static str|
         -> Result<Option<TranslatedStage>, GpuExecError> {
            if !prog.enabled {
                return Ok(None);
            }
            let (bc, dig) = self.shader_bytecode_cache.fetch_graphics_with_jump_tables(
                prog.gpu_va,
                stage,
                cmd.is_ampere_shader,
                stage_const_buffers(cmd, bg_stage),
                cmd.native_root_tables.as_deref(),
                &self.dirty_ssbos,
                bus,
            )?;
            let is_last_geo = stage == last_geo;
            let (_, tr, bc_out, _) =
                self.translate_stage_with_device_caps_sync(&bc, dig, ctx, err_op, |base| {
                    let mut c = base.clone();
                    c.isa = shader_isa;
                    c.linked_tsc = linked_tsc;
                    if stage == ShaderStage::Geometry {
                        c.geometry_input_topology = topology.to_geometry_input_topology();
                    }
                    if is_last_geo {
                        c.viewport_swizzle = viberden_shader::ViewportSwizzle::from_maxwell_raw(
                            cmd.viewport_swizzle_raw,
                        );
                        c.convert_depth_mode_minus_one_to_one = cmd.depth_mode_minus_one_to_one;
                        c.y_negate = y_negate;
                        c.user_clip_enable = cmd.user_clip_enable;
                        c.xfb = xfb_config.cloned();
                    } else {
                        c.xfb = None;
                    }
                    c
                })?;
            Ok(Some((bc_out, tr)))
        };
        let tcs = fetch_one(
            cmd.tcs_program,
            ShaderStage::TessControl,
            BIND_GROUP_STAGE_TESS_CONTROL,
            "maxwell3d_tcs_translate_failed",
        )?;
        let tes = fetch_one(
            cmd.tes_program,
            ShaderStage::TessEval,
            BIND_GROUP_STAGE_TESS_EVAL,
            "maxwell3d_tes_translate_failed",
        )?;
        let gs = fetch_one(
            cmd.gs_program,
            ShaderStage::Geometry,
            BIND_GROUP_STAGE_GEOMETRY,
            "maxwell3d_gs_translate_failed",
        )?;
        let out = OptionalDrawStages { tcs, tes, gs };
        if out.has_ssbos() && !self.device_caps_synced {
            let target_key = ActiveSessionKey::from_slice(
                ctx.pixel_width,
                ctx.height,
                &ctx.formats,
                None,
                Maxwell3dSampleCount::S1,
            );
            self.sync_device_caps(&target_key)?;
        }
        Ok(out)
    }

    fn send_clear(
        &mut self,
        target: ActiveSessionKey,
        clear_color: Maxwell3dClearColor,
        initial_rt_pixels: Option<Vec<u8>>,
        clear_rect: Option<Maxwell3dScissor>,
    ) -> Result<Vec<u8>, GpuExecError> {
        let (reply_tx, reply_rx) = mpsc::sync_channel(1);
        let send_res = self.ensure_worker_flushed()?.send(WorkerMsg::Clear {
            target,
            clear_color,
            initial_rt_pixels,
            clear_rect,
            reply: reply_tx,
        });
        if send_res.is_err() {
            self.last_vk_error = Some(String::from("vk_worker_disconnected"));
            return Err(GpuExecError::InvalidSurface("vk_worker_disconnected"));
        }
        self.finish_worker_reply(reply_rx.recv())
    }

    /// Explicitly shuts down the dedicated Vulkan owner thread (if spawned) and returns its final
    /// [`ValidationReport`].
    pub fn finish(mut self) -> Result<ValidationReport, VkBackendError> {
        *self
            .worker_tx_shared
            .lock()
            .unwrap_or_else(PoisonError::into_inner) = None;
        self.cached_mirror_epoch = 0;
        self.cached_snapshots = Arc::from([]);
        self.cached_bindless_heap = None;
        self.rt_zeta_memo.clear();
        self.stage_tex_bank_memo[0].clear();
        self.stage_tex_bank_memo[1].clear();
        self.draw_shaders_cache.clear();
        self.last_draw_preamble = None;
        if let Some(mut verify_sink) = self.verify_blit_sink.take() {
            let _ = verify_sink.finish();
        }
        self.dirty_surfaces.publish(None);
        let Some(mut worker) = self.worker.take() else {
            return Ok(ValidationReport::default());
        };
        let _ = self.pending_async.flush_with_tx(&worker.tx);
        let (reply_tx, reply_rx) = mpsc::sync_channel(1);
        let send_res = worker.tx.send(WorkerMsg::Shutdown { reply: reply_tx });
        let report = if send_res.is_ok() {
            reply_rx.recv().unwrap_or_else(|_| {
                Err(VkBackendError::ReadbackError(String::from(
                    "vk_worker_disconnected",
                )))
            })
        } else {
            Err(VkBackendError::ReadbackError(String::from(
                "vk_worker_disconnected",
            )))
        };
        if let Some(handle) = worker.join.take() {
            let _ = handle.join();
        }
        report
    }
}

impl Drop for VkMaxwell3dSink {
    fn drop(&mut self) {
        self.shutdown_worker();
    }
}

fn vk_err_to_exec_err(err: &VkBackendError) -> GpuExecError {
    match err {
        VkBackendError::UnsupportedPacket(_) | VkBackendError::UnsupportedSwapchainFormat(_) => {
            GpuExecError::UnsupportedOp {
                op: "maxwell3d_vk_unsupported",
            }
        }
        VkBackendError::UnsupportedDeviceFeature("maxwell3d_depth_d32_format_unsupported") => {
            GpuExecError::UnsupportedOp {
                op: "maxwell3d_zeta_d32_unsupported_on_device",
            }
        }
        VkBackendError::UnsupportedDeviceFeature("maxwell3d_depth_d24_format_unsupported") => {
            GpuExecError::UnsupportedOp {
                op: "maxwell3d_zeta_d24_unsupported_on_device",
            }
        }
        VkBackendError::UnsupportedDeviceFeature(
            "maxwell3d_depth_bias_unsupported_on_emulated_d24",
        ) => GpuExecError::UnsupportedOp {
            op: "maxwell3d_depth_bias_unsupported_on_emulated_d24",
        },
        VkBackendError::UnsupportedDeviceFeature(_) => GpuExecError::UnsupportedOp {
            op: "maxwell3d_vk_unsupported",
        },
        _ => GpuExecError::InvalidSurface("maxwell3d_vk_backend_error"),
    }
}

#[cfg(test)]
fn read_native_root_table_bytes(
    native_root_tables: Option<&NativeRootTables>,
    bank: u32,
    min_bytes: usize,
) -> Result<Vec<u8>, GpuExecError> {
    let len = min_bytes.max(NativeRootTables::SIZE_BYTES);
    check_surface_limit(len)?;
    let mut data = vec![0u8; len];
    if let Some(words) = native_root_tables.and_then(|rt| rt.data(bank)) {
        for (dst, &w) in data.as_chunks_mut::<4>().0.iter_mut().zip(words.iter()) {
            *dst = w.to_le_bytes();
        }
    }
    Ok(data)
}

fn read_native_root_table_word(
    native_root_tables: Option<&NativeRootTables>,
    bank: u32,
    byte_offset: u32,
    oob: &'static str,
) -> Result<u32, GpuExecError> {
    let size = u32::try_from(NativeRootTables::SIZE_BYTES).unwrap_or(256);
    if byte_offset.checked_add(4).is_none_or(|end| end > size) || !byte_offset.is_multiple_of(4) {
        return Err(GpuExecError::InvalidSurface(oob));
    }
    Ok(native_root_tables.map_or(0, |rt| rt.read(bank, byte_offset)))
}

fn stage_const_buffers(
    cmd: &Maxwell3dDrawSnapshot,
    stage: usize,
) -> &[Option<Maxwell3dConstBufferBinding>] {
    cmd.const_buffers.get(stage).map_or(&[], |slots| slots)
}

/// Reads `read` guest bytes into `scratch` and zero-fills it up to `len`. Returns those `len` bytes
/// and whether any of the pages read was unmapped.
fn read_into_scratch<'a>(
    scratch: &'a mut Vec<u8>,
    bus: &mut dyn GpuMemoryBus,
    address: GpuVAddr,
    read: usize,
    len: usize,
) -> Result<(&'a [u8], bool), GpuExecError> {
    if scratch.len() < len {
        scratch.resize(len, 0);
    }
    let bytes = scratch.get_mut(..len).unwrap_or_default();
    let (data, tail) = bytes.split_at_mut(read.min(len));
    tail.fill(0);
    let unmapped = !data.is_empty() && bus.read_gpu_zero_unmapped(address, data)? > 0;
    Ok((bytes, unmapped))
}

#[inline(never)]
fn alloc_shared_cbuf_arc_cold(
    shared_arc_pool: Option<&CbufArcPool>,
    local_arc_pool: &mut FxHashMap<usize, Vec<Arc<[u8]>>>,
    local_arc_count: &mut usize,
    slice: &[u8],
) -> CbufData {
    let len = slice.len();
    if len <= MAX_RECYCLED_CBUF_LEN {
        let popped = local_arc_pool.get_mut(&len).and_then(Vec::pop).or_else(|| {
            if let Some(pool) = shared_arc_pool
                && let Ok(mut guard) = pool.try_lock()
            {
                for mut arc in guard.drain(..) {
                    let alen = arc.len();
                    if alen <= INLINE_CBUF_CAP
                        || alen > MAX_RECYCLED_CBUF_LEN
                        || *local_arc_count >= MAX_LOCAL_CBUF_ARCS_TOTAL
                        || Arc::get_mut(&mut arc).is_none()
                    {
                        continue;
                    }
                    if !local_arc_pool.contains_key(&alen) && local_arc_pool.len() >= 64 {
                        continue;
                    }
                    let bucket = local_arc_pool.entry(alen).or_default();
                    if bucket.len() < MAX_LOCAL_CBUF_ARCS_PER_LEN {
                        bucket.push(arc);
                        *local_arc_count = local_arc_count.saturating_add(1);
                    }
                }
            }
            local_arc_pool.get_mut(&len).and_then(Vec::pop)
        });
        if let Some(mut arc) = popped {
            *local_arc_count = local_arc_count.saturating_sub(1);
            if let Some(dst) = Arc::get_mut(&mut arc)
                && dst.len() == len
            {
                dst.copy_from_slice(slice);
                return CbufData::Shared(arc);
            }
        }
    }
    CbufData::Shared(Arc::from(slice))
}

#[derive(Default)]
pub(crate) struct CbufReadCache {
    entries: FxHashMap<(u64, usize, usize), CbufCacheEntry>,
    zero_cbufs: FxHashMap<usize, (Arc<[u8]>, u64)>,
    native_root_cache: Vec<(
        u32,
        usize,
        [u32; NativeRootTables::WORDS_PER_TABLE],
        CbufData,
        u64,
    )>,
    read_scratch: Vec<u8>,
    next_cbuf_id: u64,
    zero_cbuf_16_id: u64,
    submit_seq: u64,
    dirty_ssbos: Arc<DirtySsboIndex>,
    local_dirty_va_spans: Vec<(u64, u64)>,
    local_dirty_va_gen: u64,
    shared_arc_pool: Option<CbufArcPool>,
    local_arc_pool: FxHashMap<usize, Vec<Arc<[u8]>>>,
    local_arc_count: usize,
}

struct CbufCacheEntry {
    bytes: CbufData,
    cbuf_id: u64,
    zeroed_any: bool,
    global_write_epoch: u64,
    region_write_epoch: Option<u64>,
    armed_invalidation_epoch: Option<u64>,
    page_stamps: Option<Arc<[(PageIndex, ContentEpoch)]>>,
    gmmu_mapping_gen: u64,
    host_mapping_epoch: Option<u64>,
    submit_seq: u64,
    consecutive_misses: u8,
    clean_submits: u8,
    arm_blocked: bool,
}

#[derive(Clone, Copy)]
struct CbufEpochSnapshot {
    gmmu: Option<u64>,
    host: Option<u64>,
    global: Option<u64>,
    armed: Option<u64>,
}

impl CbufEpochSnapshot {
    #[inline]
    fn capture(bus: &dyn GpuMemoryBus) -> Self {
        let (gmmu, host) = effective_mapping_epochs(bus);
        let global = bus.global_write_epoch();
        let armed = bus.armed_invalidation_epoch();
        Self {
            gmmu,
            host,
            global,
            armed,
        }
    }
}

impl CbufReadCache {
    pub(crate) fn on_submit_boundary(&mut self) {
        self.submit_seq = self.submit_seq.wrapping_add(1).max(1);
    }
    #[inline]
    fn alloc_id(&mut self) -> u64 {
        self.next_cbuf_id = self.next_cbuf_id.wrapping_add(1);
        if self.next_cbuf_id == 0 {
            self.next_cbuf_id = 1;
        }
        self.next_cbuf_id
    }

    #[inline]
    fn zero_16_id(&mut self) -> u64 {
        if self.zero_cbuf_16_id == 0 {
            self.zero_cbuf_16_id = self.alloc_id();
        }
        self.zero_cbuf_16_id
    }

    fn recycle_local_arc(&mut self, mut arc: Arc<[u8]>) {
        let len = arc.len();
        if len <= INLINE_CBUF_CAP
            || len > MAX_RECYCLED_CBUF_LEN
            || self.local_arc_count >= MAX_LOCAL_CBUF_ARCS_TOTAL
            || Arc::get_mut(&mut arc).is_none()
        {
            return;
        }
        if !self.local_arc_pool.contains_key(&len) && self.local_arc_pool.len() >= 64 {
            return;
        }
        let bucket = self.local_arc_pool.entry(len).or_default();
        if bucket.len() < MAX_LOCAL_CBUF_ARCS_PER_LEN {
            bucket.push(arc);
            self.local_arc_count = self.local_arc_count.saturating_add(1);
        }
    }

    #[inline(never)]
    fn alloc_shared_scratch_from_pool(&mut self, len: usize) -> CbufData {
        alloc_shared_cbuf_arc_cold(
            self.shared_arc_pool.as_ref(),
            &mut self.local_arc_pool,
            &mut self.local_arc_count,
            self.read_scratch.get(..len).unwrap_or(&[]),
        )
    }

    #[inline]
    fn overlaps_dirty_va(&mut self, va: u64, len: u64) -> bool {
        if len == 0 || self.dirty_ssbos.count.load(Ordering::Acquire) == 0 {
            return false;
        }
        let end = va.saturating_add(len);
        let lo = self.dirty_ssbos.va_bbox_min.load(Ordering::Acquire);
        let hi = self.dirty_ssbos.va_bbox_max.load(Ordering::Acquire);
        if lo >= hi || end <= lo || va >= hi {
            return false;
        }
        let cur_gen = self.dirty_ssbos.mutation_gen();
        if self.local_dirty_va_gen != cur_gen {
            self.local_dirty_va_gen = self
                .dirty_ssbos
                .snapshot_va_spans(&mut self.local_dirty_va_spans);
        }
        let idx = self
            .local_dirty_va_spans
            .partition_point(|&(_, r_end)| r_end <= va);
        self.local_dirty_va_spans
            .get(idx)
            .is_some_and(|&(r_start, _)| r_start < end)
    }

    #[inline]
    fn read_cached_with_epochs(
        &mut self,
        address: GpuVAddr,
        read_usize: usize,
        len_usize: usize,
        epochs: CbufEpochSnapshot,
        known_overlaps_dirty: Option<bool>,
        bus: &mut dyn GpuMemoryBus,
    ) -> Result<(CbufData, u64, bool), GpuExecError> {
        let (data, cid, zeroed_any, _, _) = self.read_cached_tracked_with_epochs(
            address,
            read_usize,
            len_usize,
            epochs,
            known_overlaps_dirty,
            bus,
        )?;
        Ok((data, cid, zeroed_any))
    }

    #[inline(always)]
    #[expect(
        clippy::inline_always,
        clippy::too_many_lines,
        reason = "called once per constant buffer per draw, and the hit path is a few compares"
    )]
    fn read_cached_tracked_with_epochs(
        &mut self,
        address: GpuVAddr,
        read_usize: usize,
        len_usize: usize,
        epochs: CbufEpochSnapshot,
        known_overlaps_dirty: Option<bool>,
        bus: &mut dyn GpuMemoryBus,
    ) -> Result<(CbufData, u64, bool, bool, bool), GpuExecError> {
        let cur_gmmu = epochs.gmmu;
        let cur_host = epochs.host;
        let cur_global = epochs.global;
        let cur_armed = epochs.armed;
        let cur_submit_seq = self.submit_seq;
        let key = (address.get(), read_usize, len_usize);
        let overlaps_dirty_ssbo = known_overlaps_dirty
            .unwrap_or_else(|| self.overlaps_dirty_va(address.get(), read_usize as u64));
        let mut checked_reg_ep: Option<Option<u64>> = None;

        // Single-probe fast path when this `(va, read, len)` already exists in `self.entries`.
        if !overlaps_dirty_ssbo
            && let (Some(inval_gmmu), Some(global_ep)) = (cur_gmmu, cur_global)
            && let Some(entry) = self.entries.get_mut(&key)
        {
            let map_ok = if entry.zeroed_any {
                bus.gmmu_mapping_generation() == Some(entry.gmmu_mapping_gen)
                    && bus.host_mapping_epoch() == entry.host_mapping_epoch
            } else {
                entry.gmmu_mapping_gen == inval_gmmu && entry.host_mapping_epoch == cur_host
            };
            let is_armed = entry.page_stamps.is_some();
            let same_submit = entry.submit_seq == cur_submit_seq;
            // Under fastmem (`cur_armed.is_some()`), CPU writes to unarmed (`ReadWrite`) pages
            // bypass `global_write_epoch` and `region_write_epochs`. Only trust write-epoch
            // validation across GPFIFO submits when the backing pages are actually RO-armed;
            // unarmed entries remain O(1) within the same submit and re-read once per submit.
            let can_trust_epochs = cur_armed.is_none() || is_armed || same_submit;
            if map_ok && can_trust_epochs {
                if is_armed
                    && entry.armed_invalidation_epoch.is_some()
                    && entry.armed_invalidation_epoch == cur_armed
                {
                    entry.global_write_epoch = global_ep;
                    entry.submit_seq = cur_submit_seq;
                    entry.consecutive_misses = 0;
                    return Ok((
                        entry.bytes.clone(),
                        entry.cbuf_id,
                        entry.zeroed_any,
                        true,
                        false,
                    ));
                }
                if entry.global_write_epoch == global_ep {
                    entry.submit_seq = cur_submit_seq;
                    entry.consecutive_misses = 0;
                    return Ok((
                        entry.bytes.clone(),
                        entry.cbuf_id,
                        entry.zeroed_any,
                        true,
                        false,
                    ));
                }
                if entry.consecutive_misses < 4
                    && read_usize > 0
                    && let Some(reg_ep) = entry.region_write_epoch
                {
                    let cur_reg = if entry.zeroed_any {
                        bus.region_write_epoch_for_gpu_range_mapped(
                            address,
                            ByteLen::new(read_usize as u64),
                        )
                    } else {
                        bus.region_write_epoch_for_gpu_range(
                            address,
                            ByteLen::new(read_usize as u64),
                        )
                    };
                    checked_reg_ep = Some(cur_reg);
                    if cur_reg == Some(reg_ep) {
                        entry.global_write_epoch = global_ep;
                        entry.submit_seq = cur_submit_seq;
                        if is_armed {
                            entry.armed_invalidation_epoch = cur_armed;
                        }
                        entry.consecutive_misses = 0;
                        return Ok((
                            entry.bytes.clone(),
                            entry.cbuf_id,
                            entry.zeroed_any,
                            true,
                            false,
                        ));
                    }
                }
                if let Some(stamps) = entry.page_stamps.as_deref()
                    && bus.validate_gpu_page_epochs(stamps)
                {
                    entry.global_write_epoch = global_ep;
                    entry.armed_invalidation_epoch = cur_armed;
                    entry.submit_seq = cur_submit_seq;
                    if read_usize > 0 {
                        entry.region_write_epoch = checked_reg_ep.unwrap_or_else(|| {
                            bus.region_write_epoch_for_gpu_range(
                                address,
                                ByteLen::new(read_usize as u64),
                            )
                        });
                    }
                    entry.consecutive_misses = 0;
                    return Ok((
                        entry.bytes.clone(),
                        entry.cbuf_id,
                        entry.zeroed_any,
                        true,
                        false,
                    ));
                }
            }
            // Promote truly static >= 1-page constant buffers (unchanged across >= 120 submits,
            // i.e. ~20+ frames) to RO-armed tracking BEFORE reading RAM. Never arm dynamic or
            // per-frame CBs (which can stay clean for 5+ submits within a single multi-submit
            // frame), and permanently block re-arming once a CB's page is written by the CPU so
            // `armed_invalidation_epoch` never thrashes under fastmem.
            let mut newly_armed: Option<ArmedPages> = None;
            if !is_armed
                && !entry.arm_blocked
                && !entry.zeroed_any
                && cur_armed.is_some()
                && !same_submit
                && read_usize >= 4096
                && entry.clean_submits >= 120
                && entry.consecutive_misses == 0
            {
                let pre_arm_armed = bus.armed_invalidation_epoch();
                let pre_arm_global = bus.global_write_epoch();
                match bus.arm_ro_gpu_range(address, ByteLen::new(read_usize as u64)) {
                    Ok(Some(stamps)) if !stamps.is_empty() => {
                        newly_armed = Some((Arc::from(stamps), pre_arm_armed, pre_arm_global));
                    }
                    Ok(_) => {
                        entry.arm_blocked = true;
                    }
                    Err(_) => {}
                }
            }
            // Existing entry missed epoch/submit validation: read directly into `read_scratch` and
            // update the entry in place with zero extra HashMap probes.
            let (fresh_slice, zeroed_any) =
                read_into_scratch(&mut self.read_scratch, bus, address, read_usize, len_usize)?;
            let (store_gmmu, store_host) = if zeroed_any {
                (bus.gmmu_mapping_generation(), bus.host_mapping_epoch())
            } else {
                (cur_gmmu, cur_host)
            };
            let post_global = if newly_armed.is_some() {
                bus.global_write_epoch().unwrap_or(global_ep)
            } else {
                global_ep
            };
            if let Some(gmmu) = store_gmmu {
                if entry.gmmu_mapping_gen == gmmu
                    && entry.host_mapping_epoch == store_host
                    && entry.zeroed_any == zeroed_any
                    && entry.bytes.as_slice() == fresh_slice
                {
                    if !same_submit {
                        entry.clean_submits = entry.clean_submits.saturating_add(1);
                    }
                    if let Some((stamps, pre_arm_armed, pre_arm_global)) = newly_armed
                        && !zeroed_any
                    {
                        entry.page_stamps = Some(stamps);
                        entry.armed_invalidation_epoch = (pre_arm_global == Some(post_global))
                            .then_some(pre_arm_armed)
                            .flatten();
                    } else if is_armed {
                        // Armed pages were invalidated/disarmed even though bytes ended up equal:
                        // this page shares writes with CPU data, so stop re-arming it.
                        entry.page_stamps = None;
                        entry.armed_invalidation_epoch = None;
                        entry.clean_submits = 0;
                        entry.arm_blocked = true;
                    }
                    entry.global_write_epoch = post_global;
                    entry.submit_seq = cur_submit_seq;
                    entry.consecutive_misses = 0;
                    entry.region_write_epoch = if read_usize > 0 {
                        checked_reg_ep.unwrap_or_else(|| {
                            if zeroed_any {
                                bus.region_write_epoch_for_gpu_range_mapped(
                                    address,
                                    ByteLen::new(read_usize as u64),
                                )
                            } else {
                                bus.region_write_epoch_for_gpu_range(
                                    address,
                                    ByteLen::new(read_usize as u64),
                                )
                            }
                        })
                    } else {
                        Some(0)
                    };
                    return Ok((
                        entry.bytes.clone(),
                        entry.cbuf_id,
                        entry.zeroed_any,
                        false,
                        false,
                    ));
                }
                let next_miss = entry.consecutive_misses.saturating_add(1);
                // Reuse the existing `Arc<[u8]>` backing in place when the worker has already
                // dropped the previous ref, or pull a recycled exact-size `Arc<[u8]>` returned by
                // the worker to eliminate Windows backend-heap alloc/free churn.
                let mut reused: Option<CbufData> = None;
                if let CbufData::Shared(arc) = &mut entry.bytes
                    && arc.len() == fresh_slice.len()
                    && let Some(dst) = Arc::get_mut(arc)
                {
                    dst.copy_from_slice(fresh_slice);
                    reused = Some(entry.bytes.clone());
                }
                let data = if let Some(r) = reused {
                    r
                } else {
                    let fresh = if len_usize <= INLINE_CBUF_CAP {
                        CbufData::from_slice(fresh_slice)
                    } else {
                        alloc_shared_cbuf_arc_cold(
                            self.shared_arc_pool.as_ref(),
                            &mut self.local_arc_pool,
                            &mut self.local_arc_count,
                            fresh_slice,
                        )
                    };
                    entry.bytes = fresh.clone();
                    fresh
                };
                self.next_cbuf_id = self.next_cbuf_id.wrapping_add(1);
                if self.next_cbuf_id == 0 {
                    self.next_cbuf_id = 1;
                }
                let cid = self.next_cbuf_id;
                let region_write_epoch = if next_miss >= 4 {
                    None
                } else if read_usize > 0 {
                    checked_reg_ep.unwrap_or_else(|| {
                        if zeroed_any {
                            bus.region_write_epoch_for_gpu_range_mapped(
                                address,
                                ByteLen::new(read_usize as u64),
                            )
                        } else {
                            bus.region_write_epoch_for_gpu_range(
                                address,
                                ByteLen::new(read_usize as u64),
                            )
                        }
                    })
                } else {
                    Some(0)
                };
                entry.cbuf_id = cid;
                entry.zeroed_any = zeroed_any;
                entry.global_write_epoch = post_global;
                entry.region_write_epoch = region_write_epoch;
                entry.armed_invalidation_epoch = None;
                entry.page_stamps = None;
                entry.gmmu_mapping_gen = gmmu;
                entry.host_mapping_epoch = store_host;
                entry.submit_seq = cur_submit_seq;
                entry.consecutive_misses = next_miss;
                entry.clean_submits = 0;
                entry.arm_blocked = true;
                return Ok((data, cid, zeroed_any, false, false));
            }
            return Ok((
                CbufData::from_slice(fresh_slice),
                0,
                zeroed_any,
                false,
                false,
            ));
        }

        let (fresh_slice, zeroed_any) =
            read_into_scratch(&mut self.read_scratch, bus, address, read_usize, len_usize)?;
        let inline_data = (len_usize <= INLINE_CBUF_CAP).then(|| CbufData::from_slice(fresh_slice));
        let (store_gmmu, store_host) = if zeroed_any {
            (bus.gmmu_mapping_generation(), bus.host_mapping_epoch())
        } else {
            (cur_gmmu, cur_host)
        };
        let post_global = if overlaps_dirty_ssbo {
            bus.global_write_epoch()
        } else {
            cur_global
        };
        let data = if let Some(inline_data) = inline_data {
            inline_data
        } else {
            self.alloc_shared_scratch_from_pool(len_usize)
        };
        let cbuf_id = if let (Some(gmmu), Some(global_ep)) = (store_gmmu, post_global) {
            let cid = self.alloc_id();
            // Capture `region_write_epoch` immediately for large cbufs (>= 512 B) so 4 KiB-64 KiB
            // dynamic UBOs validate in O(1) on their second access instead of re-reading RAM;
            // keep deferring small one-shot ring-buffer cbufs until reuse.
            let region_write_epoch = if read_usize == 0 {
                Some(0)
            } else if read_usize >= 512 {
                if zeroed_any {
                    bus.region_write_epoch_for_gpu_range_mapped(
                        address,
                        ByteLen::new(read_usize as u64),
                    )
                } else {
                    bus.region_write_epoch_for_gpu_range(address, ByteLen::new(read_usize as u64))
                }
            } else {
                None
            };
            if self.entries.len() >= 16_384 && !self.entries.contains_key(&key) {
                let drained: Vec<CbufCacheEntry> =
                    self.entries.drain().map(|(_, entry)| entry).collect();
                for entry in drained {
                    if let CbufData::Shared(arc) = entry.bytes {
                        self.recycle_local_arc(arc);
                    }
                }
            }
            self.entries.insert(
                key,
                CbufCacheEntry {
                    bytes: data.clone(),
                    cbuf_id: cid,
                    zeroed_any,
                    global_write_epoch: global_ep,
                    region_write_epoch,
                    armed_invalidation_epoch: None,
                    page_stamps: None,
                    gmmu_mapping_gen: gmmu,
                    host_mapping_epoch: store_host,
                    submit_seq: cur_submit_seq,
                    consecutive_misses: 0,
                    clean_submits: 0,
                    arm_blocked: false,
                },
            );
            cid
        } else {
            0
        };
        Ok((data, cbuf_id, zeroed_any, false, overlaps_dirty_ssbo))
    }

    fn zero_slice(&mut self, len_usize: usize) -> (Arc<[u8]>, u64) {
        static ZERO_CBUF_16: std::sync::OnceLock<Arc<[u8]>> = std::sync::OnceLock::new();
        if len_usize == 16 {
            let arc = Arc::clone(ZERO_CBUF_16.get_or_init(|| Arc::from(vec![0u8; 16])));
            return (arc, self.zero_16_id());
        }
        if let Some((cached, id)) = self.zero_cbufs.get(&len_usize) {
            return (Arc::clone(cached), *id);
        }
        let arc: Arc<[u8]> = Arc::from(vec![0u8; len_usize]);
        let id = if self.zero_cbufs.len() < 16 {
            let id = self.alloc_id();
            self.zero_cbufs.insert(len_usize, (Arc::clone(&arc), id));
            id
        } else {
            0
        };
        (arc, id)
    }
    fn zero_cbuf_data(&mut self, len_usize: usize) -> (CbufData, u64) {
        if len_usize <= INLINE_CBUF_CAP
            && let Ok(len) = u16::try_from(len_usize)
        {
            let id = if len_usize == 16 {
                self.zero_16_id()
            } else {
                0
            };
            return (
                CbufData::Inline {
                    len,
                    data: [0u8; INLINE_CBUF_CAP],
                },
                id,
            );
        }
        let (arc, id) = self.zero_slice(len_usize);
        (CbufData::Shared(arc), id)
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "fetches compute constant buffers into reusable scratch Vecs, binding GPU-dirty pure UBOs directly from resident SSBOs"
)]
fn fetch_compute_cbufs_cached_into(
    resources: &viberden_shader::ResourceInfo,
    bindless_cb_slot: u32,
    qmd_cbufs: &[viberden_gpu_core::maxwell::QmdConstBuffer; 8],
    cpu_read_cbuf_mask: u32,
    ssbo_cache: &mut SsboContentCache,
    dirty_surfaces: Option<&DirtySurfaceIndex>,
    bus: &mut dyn GpuMemoryBus,
    cbuf_cache: &mut CbufReadCache,
    mut zero_cbuf_counter: Option<&mut u64>,
    out: &mut Vec<(ShaderStage, u32, CbufData)>,
    out_resident_ubos: &mut Vec<(u32, u64, u64, usize, u64)>,
    out_read_bytes: &mut u64,
    out_hits: &mut u64,
    out_misses: &mut u64,
    out_dirty_bypasses: &mut u64,
) -> Result<(), GpuExecError> {
    let (slots8, extra) = crate::kepler_compute_sink::collect_required_compute_cbuf_slots_inline(
        &resources.cbufs,
        &resources.ssbos,
        &resources.textures_2d,
        &resources.storage_images,
        bindless_cb_slot,
    );
    let dynamic_mask = resources.dynamic_cbuf_mask;
    let max_cb = crate::kepler_compute_sink::MAX_COMPUTE_CBUF_BYTES;
    let epochs = CbufEpochSnapshot::capture(bus);
    let mut fetch_one = |slot: u32, min_bytes: u32| -> Result<(), GpuExecError> {
        let min_aligned = min_bytes.max(16).div_ceil(16).saturating_mul(16);
        let bound = usize::try_from(slot)
            .ok()
            .and_then(|idx| qmd_cbufs.get(idx))
            .filter(|cb| cb.valid && cb.address.get() != 0 && cb.size > 0);
        let Some(cb) = bound else {
            if let Some(c) = zero_cbuf_counter.as_deref_mut() {
                *c = c.saturating_add(1);
            }
            let clamped_len = usize::try_from(min_aligned)
                .unwrap_or(max_cb)
                .clamp(16, max_cb);
            let (data, _) = cbuf_cache.zero_cbuf_data(clamped_len);
            out.push((ShaderStage::Compute, slot, data));
            return Ok(());
        };
        let is_dynamic = 1u32
            .checked_shl(slot)
            .is_some_and(|bit| (dynamic_mask & bit) != 0);
        let requested = if is_dynamic {
            u64::from(cb.size).min(65536)
        } else {
            u64::from(min_aligned).min(u64::from(cb.size))
        };
        let buf_len = if is_dynamic {
            requested.max(u64::from(min_aligned))
        } else {
            u64::from(min_aligned)
        };
        let clamped_len = usize::try_from(buf_len).unwrap_or(max_cb).clamp(16, max_cb);
        let read_len = usize::try_from(requested)
            .unwrap_or(clamped_len)
            .min(clamped_len);
        // Pure-UBO fast path: when a compute cbuf is only read by the shader (not parsed on CPU
        // for SSBO pointers or TIC/TSC handles) and overlaps a live GPU-dirty resident SSBO, bind
        // that resident `vk::Buffer` directly instead of forcing a synchronous GPU->CPU landing.
        let is_cpu_read = 1u32
            .checked_shl(slot)
            .is_none_or(|bit| (cpu_read_cbuf_mask & bit) != 0);
        let mut known_overlaps_dirty: Option<bool> = None;
        if !is_cpu_read && read_len == clamped_len && clamped_len >= 16 {
            let overlaps = cbuf_cache.overlaps_dirty_va(cb.address.get(), read_len as u64);
            known_overlaps_dirty = Some(overlaps);
            if overlaps
                && let Some((content_id, buf_offset)) = ssbo_cache.try_get_dirty_resident_ubo_slice(
                    cb.address.get(),
                    clamped_len as u64,
                    dirty_surfaces,
                    bus,
                )
            {
                *out_hits = out_hits.saturating_add(1);
                out_resident_ubos.push((
                    slot,
                    content_id,
                    buf_offset,
                    clamped_len,
                    cb.address.get(),
                ));
                return Ok(());
            }
        }
        let (data, _, zeroed_any, hit, dirty_bypass) = cbuf_cache.read_cached_tracked_with_epochs(
            cb.address,
            read_len,
            clamped_len,
            epochs,
            known_overlaps_dirty,
            bus,
        )?;
        if hit {
            *out_hits = out_hits.saturating_add(1);
        } else {
            *out_misses = out_misses.saturating_add(1);
            *out_read_bytes = out_read_bytes.saturating_add(read_len as u64);
            if dirty_bypass {
                *out_dirty_bypasses = out_dirty_bypasses.saturating_add(1);
            }
        }
        if zeroed_any && let Some(c) = zero_cbuf_counter.as_deref_mut() {
            *c = c.saturating_add(1);
        }
        out.push((ShaderStage::Compute, slot, data));
        Ok(())
    };
    for (idx, &min_bytes) in slots8.iter().enumerate() {
        if min_bytes != 0
            && let Ok(slot) = u32::try_from(idx)
        {
            fetch_one(slot, min_bytes)?;
        }
    }
    for (slot, min_bytes) in extra {
        fetch_one(slot, min_bytes)?;
    }
    Ok(())
}

#[expect(
    clippy::too_many_arguments,
    reason = "fetches stage constant buffers from guest RAM, NativeRootTables, or GPU-dirty resident SSBOs"
)]
#[expect(
    clippy::too_many_lines,
    reason = "resolves inline, resident and copied constant buffers in priority order"
)]
fn fetch_stage_cbufs_cached(
    stage: ShaderStage,
    bindings: &[CbufBinding],
    dynamic_cbuf_mask: u32,
    cpu_read_cbuf_mask: u32,
    stage_cbufs: &[Option<Maxwell3dConstBufferBinding>],
    native_root_tables: Option<&NativeRootTables>,
    epochs: CbufEpochSnapshot,
    bus: &mut dyn GpuMemoryBus,
    cbuf_cache: &mut CbufReadCache,
    mut resident_ubo_ctx: Option<ResidentUboCtx<'_>>,
    out: &mut Vec<(ShaderStage, u32, CbufData)>,
    out_ids: &mut Vec<u64>,
    zero_cbuf_counter: Option<&AtomicU64>,
) -> Result<(), GpuExecError> {
    static ZERO_CBUF_CACHE: std::sync::OnceLock<Arc<[u8]>> = std::sync::OnceLock::new();
    for cbuf in bindings {
        let min_bytes = u64::from(cbuf.max_byte_offset / 16)
            .saturating_add(1)
            .saturating_mul(16)
            .max(16);
        if NativeRootTables::is_bank(cbuf.binding) {
            let min_usize =
                usize::try_from(min_bytes).map_err(|_| GpuExecError::LimitExceeded {
                    field: "max_surface_bytes",
                    actual: usize::MAX,
                    limit: DEFAULT_MAX_SURFACE_BYTES,
                })?;
            let len = min_usize.max(NativeRootTables::SIZE_BYTES);
            let words_opt = native_root_tables.and_then(|rt| rt.data(cbuf.binding));
            if let Some(words) = words_opt
                && let Some((_, _, _, cached, cid)) = cbuf_cache
                    .native_root_cache
                    .iter()
                    .find(|(b, l, w, _, _)| *b == cbuf.binding && *l == len && w == words)
            {
                out.push((stage, cbuf.binding, cached.clone()));
                out_ids.push(*cid);
                continue;
            }
            check_surface_limit(len)?;
            if cbuf_cache.read_scratch.len() < len {
                cbuf_cache.read_scratch.resize(len, 0);
            }
            let scratch_slice = cbuf_cache.read_scratch.get_mut(..len).unwrap_or_default();
            scratch_slice.fill(0);
            if let Some(words) = words_opt {
                for (dst, &w) in scratch_slice
                    .as_chunks_mut::<4>()
                    .0
                    .iter_mut()
                    .zip(words.iter())
                {
                    *dst = w.to_le_bytes();
                }
            }
            let data = if len <= INLINE_CBUF_CAP {
                CbufData::from_slice(cbuf_cache.read_scratch.get(..len).unwrap_or_default())
            } else {
                cbuf_cache.alloc_shared_scratch_from_pool(len)
            };
            let cid = if let Some(words) = words_opt {
                let id = cbuf_cache.alloc_id();
                if let Some(slot) = cbuf_cache
                    .native_root_cache
                    .iter_mut()
                    .find(|(b, _, _, _, _)| *b == cbuf.binding)
                {
                    slot.1 = len;
                    slot.2 = *words;
                    slot.3 = data.clone();
                    slot.4 = id;
                    id
                } else if cbuf_cache.native_root_cache.len() < NativeRootTables::COUNT {
                    cbuf_cache.native_root_cache.push((
                        cbuf.binding,
                        len,
                        *words,
                        data.clone(),
                        id,
                    ));
                    id
                } else {
                    0
                }
            } else {
                0
            };
            out.push((stage, cbuf.binding, data));
            out_ids.push(cid);
            continue;
        }
        let bound = usize::try_from(cbuf.binding)
            .ok()
            .and_then(|idx| stage_cbufs.get(idx).copied().flatten())
            .filter(|b| b.address.get() != 0 && b.size > 0);
        let Some(bound) = bound else {
            if let Some(c) = zero_cbuf_counter {
                c.fetch_add(1, Ordering::Relaxed);
            }
            let len_usize =
                usize::try_from(min_bytes).map_err(|_| GpuExecError::LimitExceeded {
                    field: "max_surface_bytes",
                    actual: usize::MAX,
                    limit: DEFAULT_MAX_SURFACE_BYTES,
                })?;
            check_surface_limit(len_usize)?;
            let (data, cid) = if len_usize == 16 {
                let arc = Arc::clone(ZERO_CBUF_CACHE.get_or_init(|| Arc::from(vec![0u8; 16])));
                let id = cbuf_cache.zero_16_id();
                (arc, id)
            } else if let Some((cached, id)) = cbuf_cache.zero_cbufs.get(&len_usize) {
                (Arc::clone(cached), *id)
            } else {
                let arc: Arc<[u8]> = Arc::from(vec![0u8; len_usize]);
                let id = if cbuf_cache.zero_cbufs.len() < 16 {
                    let id = cbuf_cache.alloc_id();
                    cbuf_cache
                        .zero_cbufs
                        .insert(len_usize, (Arc::clone(&arc), id));
                    id
                } else {
                    0
                };
                (arc, id)
            };
            out.push((stage, cbuf.binding, CbufData::Shared(data)));
            out_ids.push(cid);
            continue;
        };
        let is_dynamic = 1u32
            .checked_shl(cbuf.binding)
            .is_some_and(|bit| (dynamic_cbuf_mask & bit) != 0);
        let (read_bytes, buf_bytes) = if is_dynamic {
            let read_len = u64::from(bound.size).min(65536);
            (read_len, read_len.max(min_bytes))
        } else {
            (min_bytes.min(u64::from(bound.size)), min_bytes)
        };
        let len_usize = usize::try_from(buf_bytes).map_err(|_| GpuExecError::LimitExceeded {
            field: "max_surface_bytes",
            actual: usize::MAX,
            limit: DEFAULT_MAX_SURFACE_BYTES,
        })?;
        let read_usize = usize::try_from(read_bytes).map_err(|_| GpuExecError::LimitExceeded {
            field: "max_surface_bytes",
            actual: usize::MAX,
            limit: DEFAULT_MAX_SURFACE_BYTES,
        })?;
        check_surface_limit(len_usize)?;
        let is_cpu_read = 1u32
            .checked_shl(cbuf.binding)
            .is_none_or(|bit| (cpu_read_cbuf_mask & bit) != 0);
        let mut known_overlaps_dirty: Option<bool> = None;
        if !is_cpu_read
            && read_usize == len_usize
            && len_usize >= 16
            && let Some((ssbo_cache, dirty_surfaces, out_res_ubos)) = resident_ubo_ctx.as_mut()
        {
            let overlaps = cbuf_cache.overlaps_dirty_va(bound.address.get(), read_usize as u64);
            known_overlaps_dirty = Some(overlaps);
            if overlaps
                && let Some((content_id, buf_offset)) = ssbo_cache.try_get_dirty_resident_ubo_slice(
                    bound.address.get(),
                    len_usize as u64,
                    Some(dirty_surfaces),
                    bus,
                )
            {
                out_res_ubos.push((stage, cbuf.binding, content_id, buf_offset, len_usize));
                continue;
            }
        }
        let (data, cid, zeroed_any) = cbuf_cache.read_cached_with_epochs(
            bound.address,
            read_usize,
            len_usize,
            epochs,
            known_overlaps_dirty,
            bus,
        )?;
        if zeroed_any && let Some(c) = zero_cbuf_counter {
            c.fetch_add(1, Ordering::Relaxed);
        }
        out.push((stage, cbuf.binding, data));
        out_ids.push(cid);
    }
    Ok(())
}

#[cfg(test)]
fn fetch_stage_cbufs(
    stage: ShaderStage,
    bindings: &[CbufBinding],
    dynamic_cbuf_mask: u32,
    stage_cbufs: &[Option<Maxwell3dConstBufferBinding>],
    bus: &mut dyn GpuMemoryBus,
    out: &mut Vec<(ShaderStage, u32, Vec<u8>)>,
) -> Result<(), GpuExecError> {
    fetch_stage_cbufs_with_counter(
        stage,
        bindings,
        dynamic_cbuf_mask,
        stage_cbufs,
        None,
        bus,
        out,
        None,
    )
}

#[cfg(test)]
#[expect(
    clippy::too_many_arguments,
    reason = "fetches stage constant buffers from guest RAM or Ampere inline NativeRootTables"
)]
fn fetch_stage_cbufs_with_counter(
    stage: ShaderStage,
    bindings: &[CbufBinding],
    dynamic_cbuf_mask: u32,
    stage_cbufs: &[Option<Maxwell3dConstBufferBinding>],
    native_root_tables: Option<&NativeRootTables>,
    bus: &mut dyn GpuMemoryBus,
    out: &mut Vec<(ShaderStage, u32, Vec<u8>)>,
    zero_cbuf_counter: Option<&AtomicU64>,
) -> Result<(), GpuExecError> {
    for cbuf in bindings {
        let min_bytes = u64::from(cbuf.max_byte_offset / 16)
            .saturating_add(1)
            .saturating_mul(16)
            .max(16);
        if NativeRootTables::is_bank(cbuf.binding) {
            let min_usize =
                usize::try_from(min_bytes).map_err(|_| GpuExecError::LimitExceeded {
                    field: "max_surface_bytes",
                    actual: usize::MAX,
                    limit: DEFAULT_MAX_SURFACE_BYTES,
                })?;
            let data = read_native_root_table_bytes(native_root_tables, cbuf.binding, min_usize)?;
            out.push((stage, cbuf.binding, data));
            continue;
        }
        let bound = usize::try_from(cbuf.binding)
            .ok()
            .and_then(|idx| stage_cbufs.get(idx).copied().flatten())
            .filter(|b| b.address.get() != 0 && b.size > 0);
        let Some(bound) = bound else {
            if let Some(c) = zero_cbuf_counter {
                c.fetch_add(1, Ordering::Relaxed);
            }
            let len_usize =
                usize::try_from(min_bytes).map_err(|_| GpuExecError::LimitExceeded {
                    field: "max_surface_bytes",
                    actual: usize::MAX,
                    limit: DEFAULT_MAX_SURFACE_BYTES,
                })?;
            check_surface_limit(len_usize)?;
            out.push((stage, cbuf.binding, vec![0u8; len_usize]));
            continue;
        };
        let is_dynamic = 1u32
            .checked_shl(cbuf.binding)
            .is_some_and(|bit| (dynamic_cbuf_mask & bit) != 0);
        let (read_bytes, buf_bytes) = if is_dynamic {
            let read_len = u64::from(bound.size).min(65536);
            (read_len, read_len.max(min_bytes))
        } else {
            (min_bytes.min(u64::from(bound.size)), min_bytes)
        };
        let len_usize = usize::try_from(buf_bytes).map_err(|_| GpuExecError::LimitExceeded {
            field: "max_surface_bytes",
            actual: usize::MAX,
            limit: DEFAULT_MAX_SURFACE_BYTES,
        })?;
        let read_usize = usize::try_from(read_bytes).map_err(|_| GpuExecError::LimitExceeded {
            field: "max_surface_bytes",
            actual: usize::MAX,
            limit: DEFAULT_MAX_SURFACE_BYTES,
        })?;
        check_surface_limit(len_usize)?;
        let mut data = vec![0u8; len_usize];
        if read_usize > 0
            && let Some(dst) = data.get_mut(..read_usize)
        {
            // The bound size may run past the guest's mapping; those bytes read as zero.
            let zeroed = bus.read_gpu_zero_unmapped(bound.address, dst)?;
            if zeroed > 0
                && let Some(c) = zero_cbuf_counter
            {
                c.fetch_add(1, Ordering::Relaxed);
            }
        }
        out.push((stage, cbuf.binding, data));
    }
    Ok(())
}

/// Updates the epoch of `page` if the sorted `stamps` track it.
fn set_page_stamp(stamps: &mut [(PageIndex, ContentEpoch)], page: PageIndex, epoch: ContentEpoch) {
    if let Ok(idx) = stamps.binary_search_by_key(&page, |&(p, _)| p)
        && let Some(stamp) = stamps.get_mut(idx)
    {
        stamp.1 = epoch;
    }
}

/// Appends the changed pages of `stamps` that lie in `regions`; `false` if the bus cannot tell.
fn find_dirty_pages_in_regions(
    bus: &dyn GpuMemoryBus,
    stamps: &[(PageIndex, ContentEpoch)],
    regions: &[usize],
    dirty_pages: &mut Vec<PageIndex>,
) -> bool {
    regions.iter().all(|&region| {
        let first_page = (region as u64) << REGION_WRITE_EPOCH_PAGE_SHIFT;
        let end_page = (region as u64).saturating_add(1) << REGION_WRITE_EPOCH_PAGE_SHIFT;
        let lo = stamps.partition_point(|&(p, _)| p.get() < first_page);
        let hi = stamps.partition_point(|&(p, _)| p.get() < end_page);
        match stamps.get(lo..hi) {
            Some(tracked) if !tracked.is_empty() => bus.find_dirty_gpu_pages(tracked, dirty_pages),
            _ => true,
        }
    })
}

const GEOM_CONTENT_ID_BIT: u64 = 1u64 << 62;
const GEOM_CACHE_MAX_ENTRIES: usize = 8192;
const GEOM_CACHE_MAX_SINGLE_BYTES: u64 = 64 * 1024 * 1024;
const GEOM_VOLATILE_MAX_BYTES: usize = 16 * 1024;
const GEOM_VOLATILE_STRIKE_LIMIT: u8 = 8;
const GEOM_VOLATILE_EXPIRE_CALLS: u64 = 200_000;

/// Fast FNV-1a sample hash over length + start/middle/end windows (<=192 bytes inspected) used
/// to distinguish static geometry buffers from dynamic per-frame streaming buffers before
/// allocating a persistent `VkBuffer` or arming host RO page protection.
fn fast_geom_sample_hash(bytes: &[u8]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325 ^ (bytes.len() as u64);
    let mix = |h: &mut u64, slice: &[u8]| {
        for &b in slice {
            *h ^= u64::from(b);
            *h = h.wrapping_mul(0x0100_0000_01b3);
        }
    };
    if bytes.len() <= 192 {
        mix(&mut h, bytes);
    } else {
        let mid = (bytes.len() / 2).saturating_sub(32);
        for start in [0, mid, bytes.len().saturating_sub(64)] {
            let window = bytes.get(start..start.saturating_add(64));
            mix(&mut h, window.unwrap_or_default());
        }
    }
    h
}

fn fast_geom_prefix_hash(bytes: &[u8]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for &b in bytes.iter().take(64) {
        h ^= u64::from(b);
        h = h.wrapping_mul(0x0100_0000_01b3);
    }
    h
}

fn scan_max_index_slice(
    bytes: &[u8],
    start_byte: u64,
    byte_len: u64,
    index_type: Maxwell3dIndexType,
    restart: bool,
) -> Option<u32> {
    let end_byte = start_byte.saturating_add(byte_len);
    let start = usize::try_from(start_byte).ok()?;
    let end = usize::try_from(end_byte).ok()?.min(bytes.len());
    let used = bytes.get(start..end)?;
    match index_type {
        Maxwell3dIndexType::U16 => used
            .as_chunks::<2>()
            .0
            .iter()
            .map(|c| u16::from_le_bytes(*c))
            .filter(|&i| !restart || i != u16::MAX)
            .max()
            .map(u32::from),
        Maxwell3dIndexType::U32 => used
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| u32::from_le_bytes(*c))
            .filter(|&i| !restart || i != u32::MAX)
            .max(),
    }
}

#[derive(Clone, Copy)]
struct GeomEpochSnapshot {
    gmmu: Option<u64>,
    host: Option<u64>,
    global: Option<u64>,
    armed: Option<u64>,
}

impl GeomEpochSnapshot {
    #[inline]
    fn capture(bus: &dyn GpuMemoryBus) -> Self {
        let (gmmu, host) = effective_mapping_epochs(bus);
        Self {
            gmmu,
            host,
            global: bus.global_write_epoch(),
            armed: bus.armed_invalidation_epoch(),
        }
    }
}

struct VbBindMemo {
    gpu_va: u64,
    entry_len: u64,
    content_id: u64,
    rel_off: u64,
    geom_cache_gen: u64,
    gmmu_gen: u64,
    host_epoch: Option<u64>,
    global_write_epoch: u64,
    armed_invalidation_epoch: Option<u64>,
    region_epochs: RegionEpochs,
}

struct IbBindMemo {
    gpu_va: u64,
    entry_len: u64,
    content_id: u64,
    rel_off: u64,
    start_byte: u64,
    slice_bytes: u64,
    format_bytes: u8,
    restart: bool,
    max_idx: Option<u32>,
    geom_cache_gen: u64,
    gmmu_gen: u64,
    host_epoch: Option<u64>,
    global_write_epoch: u64,
    armed_invalidation_epoch: Option<u64>,
    region_epochs: RegionEpochs,
}

struct GeomBufferEntry {
    byte_len: usize,
    content_id: u64,
    global_write_epoch: u64,
    armed_invalidation_epoch: Option<u64>,
    region_write_epoch: u64,
    region_epochs: RegionEpochs,
    gmmu_mapping_gen: u64,
    host_mapping_epoch: Option<u64>,
    page_stamps: Vec<(PageIndex, ContentEpoch)>,
    last_used: u64,
    volatile_strikes: u8,
    max_index_cache: FxHashMap<(u64, u64, u8, bool), Option<u32>>,
}

struct GeomBufferCache {
    entries: BTreeMap<u64, GeomBufferEntry>,
    dirty_ssbos: Arc<DirtySsboIndex>,
    /// Maps `gpu_va -> (max_seen_len, sample_hash, prefix_hash, region_write_epoch)` for
    /// content-verified 2-hit admission so dynamic streaming ring buffers never allocate
    /// persistent `VkBuffer`s, while shared static mesh VBs/IBs drawn with varying sub-mesh
    /// lengths promote cleanly instead of getting blacklisted as volatile.
    seen_vas: FxHashMap<u64, (u64, u64, u64, u64)>,
    /// Short-lived streaming-inline bypass (`gpu_va -> expire_seq`) for tiny (`<= 16 KiB`)
    /// immediate-mode buffers overwritten before every single draw with zero clean hits in
    /// between. Expires automatically so reused memory pools re-promote to resident GPU buffers.
    volatile_vas: FxHashMap<u64, u64>,
    total_bytes: u64,
    budget: CacheBudget,
    seq: u64,
    next_id: u64,
    mutation_gen: u64,
    vb_memo: Box<[Option<VbBindMemo>; 32]>,
    ib_memo: Option<IbBindMemo>,
    pending_updates: Vec<ResidentSsboUpdate>,
    pinned_draw_cids: Vec<u64>,
    deferred_evictions: Vec<u64>,
}

impl Default for GeomBufferCache {
    fn default() -> Self {
        Self {
            entries: BTreeMap::new(),
            dirty_ssbos: Arc::new(DirtySsboIndex::default()),
            seen_vas: FxHashMap::default(),
            volatile_vas: FxHashMap::default(),
            total_bytes: 0,
            budget: CacheBudget::buffers_from_device_local(0),
            seq: 0,
            next_id: 0,
            mutation_gen: 0,
            vb_memo: Box::new(std::array::from_fn(|_| None)),
            ib_memo: None,
            pending_updates: Vec::new(),
            pinned_draw_cids: Vec::new(),
            deferred_evictions: Vec::new(),
        }
    }
}

impl GeomBufferCache {
    /// Starts a new draw's geometry pin scope, flushing any deferred evictions from the prior draw.
    fn begin_draw(&mut self) {
        self.pinned_draw_cids.clear();
        for cid in self.deferred_evictions.drain(..) {
            self.pending_updates
                .push(ResidentSsboUpdate::Evict { content_id: cid });
        }
    }

    #[inline]
    fn pin_draw_cid(&mut self, cid: u64) {
        if !self.pinned_draw_cids.contains(&cid) {
            self.pinned_draw_cids.push(cid);
        }
    }

    #[inline]
    fn queue_evict(&mut self, cid: u64) {
        if self.pinned_draw_cids.contains(&cid) {
            self.deferred_evictions.push(cid);
        } else {
            self.pending_updates
                .push(ResidentSsboUpdate::Evict { content_id: cid });
        }
    }

    fn take_pending_updates(&mut self) -> Vec<ResidentSsboUpdate> {
        std::mem::take(&mut self.pending_updates)
    }

    fn is_volatile(&self, gpu_va: u64) -> bool {
        self.volatile_vas
            .get(&gpu_va)
            .is_some_and(|&expire_seq| self.seq < expire_seq)
    }

    fn alloc_content_id(&mut self) -> u64 {
        self.next_id = self.next_id.wrapping_add(1).max(1);
        GEOM_CONTENT_ID_BIT | (self.next_id & ((1u64 << 62) - 1))
    }

    fn find_covering_entry_base(&self, gpu_va: u64, len: u64) -> Option<u64> {
        for (&entry_base, entry) in self.entries.range(..=gpu_va).rev().take(8) {
            let rel_off = gpu_va.saturating_sub(entry_base);
            if rel_off % 4 != 0 {
                continue;
            }
            let entry_len = u64::try_from(entry.byte_len).unwrap_or(0);
            if let Some(avail) = entry_len.checked_sub(rel_off)
                && avail >= len
            {
                return Some(entry_base);
            }
        }
        None
    }

    fn evict_if_needed(&mut self, keep_base: u64) {
        while self.entries.len() > GEOM_CACHE_MAX_ENTRIES || self.total_bytes > self.budget.expected
        {
            let Some((&victim_base, _)) = self
                .entries
                .iter()
                .filter(|&(&k, v)| k != keep_base && !self.pinned_draw_cids.contains(&v.content_id))
                .min_by_key(|(_, v)| v.last_used)
            else {
                break;
            };
            if let Some(removed) = self.entries.remove(&victim_base) {
                self.mutation_gen = self.mutation_gen.wrapping_add(1);
                self.total_bytes = self
                    .total_bytes
                    .saturating_sub(u64::try_from(removed.byte_len).unwrap_or(0));
                self.queue_evict(removed.content_id);
            }
        }
    }

    #[inline]
    fn try_get_vb_memo(
        &mut self,
        binding: usize,
        gpu_va: u64,
        len: u64,
        epochs: GeomEpochSnapshot,
        bus: &dyn GpuMemoryBus,
    ) -> Option<(u64, u64)> {
        let (Some(cur_gmmu), Some(cur_global)) = (epochs.gmmu, epochs.global) else {
            return None;
        };
        let memo = self.vb_memo.get_mut(binding)?.as_mut()?;
        if memo.gpu_va != gpu_va
            || memo.geom_cache_gen != self.mutation_gen
            || memo.rel_off.saturating_add(len) > memo.entry_len
            || memo.gmmu_gen != cur_gmmu
            || memo.host_epoch != epochs.host
        {
            return None;
        }
        let coherent = memo.global_write_epoch == cur_global
            || (memo.armed_invalidation_epoch.is_some()
                && memo.armed_invalidation_epoch == epochs.armed)
            || (!memo.region_epochs.is_empty() && memo.region_epochs.is_valid(bus));
        if !coherent {
            return None;
        }
        memo.global_write_epoch = cur_global;
        if memo.armed_invalidation_epoch.is_some() {
            memo.armed_invalidation_epoch = epochs.armed;
        }
        let cid = memo.content_id;
        let rel_off = memo.rel_off;
        self.pin_draw_cid(cid);
        Some((cid, rel_off))
    }

    #[inline]
    #[expect(
        clippy::too_many_arguments,
        reason = "validates cached index buffer binding memo against current draw and epoch snapshot"
    )]
    fn try_get_ib_memo(
        &mut self,
        gpu_va: u64,
        clamped_len: u64,
        start_byte: u64,
        slice_bytes: u64,
        format_bytes: u8,
        restart: bool,
        epochs: GeomEpochSnapshot,
        has_dirty_ssbos: bool,
        bus: &dyn GpuMemoryBus,
    ) -> Option<(u64, u64, Option<u32>)> {
        let (Some(cur_gmmu), Some(cur_global)) = (epochs.gmmu, epochs.global) else {
            return None;
        };
        if has_dirty_ssbos && self.dirty_ssbos.overlaps_va(gpu_va, clamped_len) {
            return None;
        }
        let memo = self.ib_memo.as_mut()?;
        if memo.gpu_va != gpu_va
            || memo.start_byte != start_byte
            || memo.slice_bytes != slice_bytes
            || memo.format_bytes != format_bytes
            || memo.restart != restart
            || memo.geom_cache_gen != self.mutation_gen
            || memo.rel_off.saturating_add(clamped_len) > memo.entry_len
            || memo.gmmu_gen != cur_gmmu
            || memo.host_epoch != epochs.host
        {
            return None;
        }
        let coherent = memo.global_write_epoch == cur_global
            || (memo.armed_invalidation_epoch.is_some()
                && memo.armed_invalidation_epoch == epochs.armed)
            || (!memo.region_epochs.is_empty() && memo.region_epochs.is_valid(bus));
        if !coherent {
            return None;
        }
        memo.global_write_epoch = cur_global;
        if memo.armed_invalidation_epoch.is_some() {
            memo.armed_invalidation_epoch = epochs.armed;
        }
        let cid = memo.content_id;
        let rel_off = memo.rel_off;
        let max_idx = memo.max_idx;
        self.pin_draw_cid(cid);
        Some((cid, rel_off, max_idx))
    }

    /// Looks up `(gpu_va, len)` in already-resident GPU geometry buffers. Returns `Ok(None)` if not
    /// resident (caller reads inline and calls [`Self::observe_inline`]).
    #[expect(
        clippy::too_many_arguments,
        reason = "hoisted epoch snapshot, dirty-ssbo hint, and optional memo slot avoid repeated lookups per draw"
    )]
    #[expect(
        clippy::too_many_lines,
        reason = "revalidates a resident buffer from cheapest to dearest check"
    )]
    #[expect(
        clippy::similar_names,
        reason = "patches is the list of spans and patched is the flag"
    )]
    fn try_get_resident(
        &mut self,
        gpu_va: u64,
        len: u64,
        index_scan: Option<(u64, u64, Maxwell3dIndexType, bool)>,
        epochs: GeomEpochSnapshot,
        has_dirty_ssbos: bool,
        vb_memo_slot: Option<usize>,
        ib_memo_fmt: Option<u8>,
        bus: &mut dyn GpuMemoryBus,
    ) -> Result<Option<(u64, u64, MaxIndexScan)>, GpuExecError> {
        if gpu_va == 0
            || len == 0
            || len > GEOM_CACHE_MAX_SINGLE_BYTES
            || (has_dirty_ssbos && self.dirty_ssbos.overlaps_va(gpu_va, len))
        {
            return Ok(None);
        }
        let (Some(cur_gmmu), Some(cur_global)) = (epochs.gmmu, epochs.global) else {
            return Ok(None);
        };
        let cur_host = epochs.host;
        let cur_armed = epochs.armed;
        self.seq = self.seq.saturating_add(1);
        let seq = self.seq;

        let Some(entry_base) = self.find_covering_entry_base(gpu_va, len) else {
            return Ok(None);
        };
        let rel_off = gpu_va.saturating_sub(entry_base);
        let mut evict_volatile = false;
        let mut evict_unmapped = false;
        let mut mutated_entry = false;
        let mut hit_res: Option<(u64, u64, Option<Option<u32>>)> = None;
        let mut memo_meta: Option<(u64, u64, Option<u64>, RegionEpochs)> = None;
        if let Some(entry) = self.entries.get_mut(&entry_base) {
            let entry_len_u64 = u64::try_from(entry.byte_len).unwrap_or(0);
            let mut same_map =
                entry.gmmu_mapping_gen == cur_gmmu && entry.host_mapping_epoch == cur_host;
            if !same_map
                && !entry.page_stamps.is_empty()
                && bus.validate_gpu_page_mapping(
                    GpuVAddr::new(entry_base),
                    ByteLen::new(entry_len_u64),
                    &entry.page_stamps,
                )
            {
                entry.gmmu_mapping_gen = cur_gmmu;
                entry.host_mapping_epoch = cur_host;
                same_map = true;
            }
            let mut valid = same_map
                && (entry.global_write_epoch == cur_global
                    || (entry.armed_invalidation_epoch.is_some()
                        && entry.armed_invalidation_epoch == cur_armed)
                    || (!entry.region_epochs.is_empty() && entry.region_epochs.is_valid(bus)));
            if valid {
                entry.global_write_epoch = cur_global;
                if entry.armed_invalidation_epoch.is_some() {
                    entry.armed_invalidation_epoch = cur_armed;
                }
                entry.volatile_strikes = 0;
            }
            if !valid && same_map {
                let cur_reg = bus
                    .region_write_epoch_for_gpu_range(
                        GpuVAddr::new(entry_base),
                        ByteLen::new(entry_len_u64),
                    )
                    .unwrap_or(cur_global);
                if cur_reg == entry.region_write_epoch {
                    entry.global_write_epoch = cur_global;
                    if entry.armed_invalidation_epoch.is_some() {
                        entry.armed_invalidation_epoch = cur_armed;
                    }
                    let _ = entry.region_epochs.refresh_in_place(bus);
                    entry.volatile_strikes = 0;
                    valid = true;
                } else if !entry.page_stamps.is_empty() {
                    let mut dirty_pages = Vec::new();
                    if bus.find_dirty_gpu_pages(&entry.page_stamps, &mut dirty_pages) {
                        if dirty_pages.is_empty() {
                            entry.global_write_epoch = cur_global;
                            entry.region_write_epoch = cur_reg;
                            if entry.armed_invalidation_epoch.is_some() {
                                entry.armed_invalidation_epoch = cur_armed;
                            }
                            if !entry.region_epochs.refresh_in_place(bus) {
                                entry.region_epochs =
                                    RegionEpochs::capture(bus, &entry.page_stamps);
                            }
                            entry.volatile_strikes = 0;
                            valid = true;
                        } else {
                            entry.volatile_strikes = entry.volatile_strikes.saturating_add(1);
                            if entry.byte_len <= GEOM_VOLATILE_MAX_BYTES
                                && entry.volatile_strikes >= GEOM_VOLATILE_STRIKE_LIMIT
                            {
                                evict_volatile = true;
                            } else {
                                // Incremental dirty-page patch (matching `SsboContentCache`):
                                // only re-read and re-arm the modified 4 KiB pages when <=50%
                                // of pages changed, keeping large or shared-page VBs resident.
                                let base = GpuVAddr::new(entry_base);
                                let full_len_bl = ByteLen::new(entry_len_u64);
                                let mut patched = false;
                                if dirty_pages.len().saturating_mul(2) <= entry.page_stamps.len() {
                                    let mut phys_runs = Vec::new();
                                    if bus
                                        .resolve_gpu_physical_ranges(
                                            base,
                                            full_len_bl,
                                            &mut phys_runs,
                                        )
                                        .is_ok()
                                        && !phys_runs.is_empty()
                                    {
                                        dirty_pages.sort_unstable();
                                        let mut spans: Vec<(usize, usize)> = Vec::new();
                                        let mut va_off: u64 = 0;
                                        for (paddr, run_len) in phys_runs {
                                            let mut rem = run_len;
                                            let mut cur_pa = paddr;
                                            while rem > 0 {
                                                let page_end_rem =
                                                    0x1000u64.wrapping_sub(cur_pa & 0xFFF);
                                                let step = rem.min(page_end_rem);
                                                let page = PageIndex::new(cur_pa >> 12);
                                                if dirty_pages.binary_search(&page).is_ok()
                                                    && let (Ok(s), Ok(e)) = (
                                                        usize::try_from(va_off),
                                                        usize::try_from(
                                                            va_off.saturating_add(step),
                                                        ),
                                                    )
                                                {
                                                    if let Some(last) = spans.last_mut()
                                                        && last.1 == s
                                                    {
                                                        last.1 = e;
                                                    } else {
                                                        spans.push((s, e));
                                                    }
                                                }
                                                va_off = va_off.saturating_add(step);
                                                cur_pa = cur_pa.saturating_add(step);
                                                rem = rem.saturating_sub(step);
                                            }
                                        }
                                        if !spans.is_empty() {
                                            let mut ok = true;
                                            let pre_arm_armed = bus.armed_invalidation_epoch();
                                            let mut new_stamps: Vec<(PageIndex, ContentEpoch)> =
                                                Vec::new();
                                            for &(s, e) in &spans {
                                                let span_va = GpuVAddr::new(
                                                    entry_base.saturating_add(s as u64),
                                                );
                                                let span_len =
                                                    ByteLen::new(e.saturating_sub(s) as u64);
                                                if let Ok(Some(st)) =
                                                    bus.arm_ro_gpu_range(span_va, span_len)
                                                {
                                                    new_stamps.extend_from_slice(&st);
                                                } else {
                                                    ok = false;
                                                    break;
                                                }
                                            }
                                            let pre_patch_regions = if ok {
                                                RegionEpochs::capture(bus, &entry.page_stamps)
                                            } else {
                                                RegionEpochs::None
                                            };
                                            let mut patches: Vec<(u64, Vec<u8>)> =
                                                Vec::with_capacity(spans.len());
                                            if ok {
                                                for &(s, e) in &spans {
                                                    let span_va = GpuVAddr::new(
                                                        entry_base.saturating_add(s as u64),
                                                    );
                                                    let mut patch_buf =
                                                        vec![0u8; e.saturating_sub(s)];
                                                    if bus
                                                        .read_gpu(span_va, &mut patch_buf)
                                                        .is_err()
                                                    {
                                                        ok = false;
                                                        break;
                                                    }
                                                    patches.push((s as u64, patch_buf));
                                                }
                                            }
                                            if ok {
                                                for (pg, ep) in new_stamps {
                                                    set_page_stamp(&mut entry.page_stamps, pg, ep);
                                                }
                                                let new_global =
                                                    bus.global_write_epoch().unwrap_or(cur_global);
                                                let new_reg = bus
                                                    .region_write_epoch_for_gpu_range(
                                                        base,
                                                        full_len_bl,
                                                    )
                                                    .unwrap_or(new_global);
                                                if !patches.is_empty() {
                                                    self.pending_updates.push(
                                                        ResidentSsboUpdate::Patch {
                                                            content_id: entry.content_id,
                                                            patches,
                                                        },
                                                    );
                                                }
                                                entry.global_write_epoch = new_global;
                                                entry.armed_invalidation_epoch = pre_arm_armed;
                                                entry.region_write_epoch = new_reg;
                                                entry.region_epochs = pre_patch_regions;
                                                entry.max_index_cache.clear();
                                                mutated_entry = true;
                                                patched = true;
                                                valid = true;
                                            }
                                        }
                                    }
                                }
                                if !patched {
                                    let pre_arm_armed = bus.armed_invalidation_epoch();
                                    let new_stamps = bus
                                        .arm_ro_gpu_range(base, full_len_bl)
                                        .ok()
                                        .flatten()
                                        .unwrap_or_default();
                                    if pre_arm_armed.is_some() && new_stamps.is_empty() {
                                        // Backing page became Volatile (`ReadWrite` in fastmem):
                                        // evict so geometry streams inline with fresh bytes.
                                        evict_volatile = true;
                                    } else {
                                        let pre_read_regions =
                                            RegionEpochs::capture(bus, &new_stamps);
                                        let refreshed =
                                            read_bounded_gpu_buffer(base, entry_len_u64, bus)?;
                                        let new_global =
                                            bus.global_write_epoch().unwrap_or(cur_global);
                                        let new_reg = bus
                                            .region_write_epoch_for_gpu_range(base, full_len_bl)
                                            .unwrap_or(new_global);
                                        self.pending_updates.push(ResidentSsboUpdate::Patch {
                                            content_id: entry.content_id,
                                            patches: vec![(0, refreshed)],
                                        });
                                        entry.armed_invalidation_epoch = (!new_stamps.is_empty())
                                            .then_some(pre_arm_armed)
                                            .flatten();
                                        entry.page_stamps = new_stamps;
                                        entry.global_write_epoch = new_global;
                                        entry.region_write_epoch = new_reg;
                                        entry.region_epochs = pre_read_regions;
                                        entry.max_index_cache.clear();
                                        mutated_entry = true;
                                        valid = true;
                                    }
                                }
                            }
                        }
                    } else {
                        evict_unmapped = true;
                    }
                } else {
                    evict_unmapped = true;
                }
            } else if !same_map {
                evict_unmapped = true;
            }
            if valid {
                entry.last_used = seq;
                let max_idx_opt = index_scan.map(|(start_byte, slice_bytes, idx_type, restart)| {
                    let abs_start = rel_off.saturating_add(start_byte);
                    let fmt_b = match idx_type {
                        Maxwell3dIndexType::U16 => 2u8,
                        Maxwell3dIndexType::U32 => 4u8,
                    };
                    let cache_key = (abs_start, slice_bytes, fmt_b, restart);
                    if let Some(&cached) = entry.max_index_cache.get(&cache_key) {
                        cached
                    } else {
                        let avail = entry_len_u64.saturating_sub(abs_start);
                        let read_len = slice_bytes.min(avail);
                        let val = if let Ok(slice_buf) = read_bounded_gpu_buffer(
                            GpuVAddr::new(entry_base.saturating_add(abs_start)),
                            read_len,
                            bus,
                        ) {
                            scan_max_index_slice(&slice_buf, 0, read_len, idx_type, restart)
                        } else {
                            None
                        };
                        if entry.max_index_cache.len() < 16_384 {
                            entry.max_index_cache.insert(cache_key, val);
                        }
                        val
                    }
                });
                hit_res = Some((entry.content_id, rel_off, max_idx_opt));
                if vb_memo_slot.is_some() || ib_memo_fmt.is_some() {
                    memo_meta = Some((
                        entry_len_u64,
                        entry.global_write_epoch,
                        entry.armed_invalidation_epoch,
                        entry.region_epochs.clone(),
                    ));
                }
            }
        }
        if mutated_entry {
            self.mutation_gen = self.mutation_gen.wrapping_add(1);
        }
        if let Some(res) = hit_res {
            if let Some((entry_len, entry_global, entry_armed, entry_regions)) = memo_meta {
                if let Some(slot_idx) = vb_memo_slot
                    && let Some(slot) = self.vb_memo.get_mut(slot_idx)
                {
                    *slot = Some(VbBindMemo {
                        gpu_va,
                        entry_len,
                        content_id: res.0,
                        rel_off: res.1,
                        geom_cache_gen: self.mutation_gen,
                        gmmu_gen: cur_gmmu,
                        host_epoch: cur_host,
                        global_write_epoch: entry_global,
                        armed_invalidation_epoch: entry_armed,
                        region_epochs: entry_regions,
                    });
                } else if let Some(format_bytes) = ib_memo_fmt
                    && let (Some((start_byte, slice_bytes, _, restart)), Some(max_idx)) =
                        (index_scan, res.2)
                {
                    self.ib_memo = Some(IbBindMemo {
                        gpu_va,
                        entry_len,
                        content_id: res.0,
                        rel_off: res.1,
                        start_byte,
                        slice_bytes,
                        format_bytes,
                        restart,
                        max_idx,
                        geom_cache_gen: self.mutation_gen,
                        gmmu_gen: cur_gmmu,
                        host_epoch: cur_host,
                        global_write_epoch: entry_global,
                        armed_invalidation_epoch: entry_armed,
                        region_epochs: entry_regions,
                    });
                }
            }
            self.pin_draw_cid(res.0);
            return Ok(Some(res));
        }
        if evict_volatile || evict_unmapped {
            if let Some(removed) = self.entries.remove(&entry_base) {
                self.mutation_gen = self.mutation_gen.wrapping_add(1);
                self.total_bytes = self
                    .total_bytes
                    .saturating_sub(u64::try_from(removed.byte_len).unwrap_or(0));
                self.queue_evict(removed.content_id);
            }
            if evict_volatile {
                if self.volatile_vas.len() >= 65_536 {
                    self.volatile_vas.clear();
                }
                let expire = seq.saturating_add(GEOM_VOLATILE_EXPIRE_CALLS);
                self.volatile_vas.insert(entry_base, expire);
                self.volatile_vas.insert(gpu_va, expire);
            }
        }
        Ok(None)
    }

    /// Observes an inline geometry read at `gpu_va`. Promotes `buf` to a persistent GPU buffer
    /// (returning `Ok(Some(content_id))` so even this draw binds it directly) ONLY when `gpu_va`
    /// has been observed twice with identical size and unchanged content hash (or unchanged region
    /// epoch). Dynamic streaming buffers are immediately marked volatile with zero `VkBuffer`
    /// allocation or host RO arming.
    fn observe_inline(
        &mut self,
        gpu_va: u64,
        buf: Vec<u8>,
        index_scan: Option<(u64, u64, Maxwell3dIndexType, bool, Option<u32>)>,
        bus: &mut dyn GpuMemoryBus,
    ) -> Result<u64, Vec<u8>> {
        let len = u64::try_from(buf.len()).unwrap_or(0);
        if gpu_va == 0 || len == 0 || len > GEOM_CACHE_MAX_SINGLE_BYTES || self.is_volatile(gpu_va)
        {
            return Err(buf);
        }
        let (cur_gmmu_opt, cur_host) = effective_mapping_epochs(bus);
        let (Some(cur_gmmu), Some(cur_global)) = (cur_gmmu_opt, bus.global_write_epoch()) else {
            return Err(buf);
        };
        let cur_reg = bus
            .region_write_epoch_for_gpu_range(GpuVAddr::new(gpu_va), ByteLen::new(len))
            .unwrap_or(cur_global);
        let hash = fast_geom_sample_hash(&buf);
        let prefix_hash = fast_geom_prefix_hash(&buf);

        // If an existing resident entry lives at exact `gpu_va` with a smaller `byte_len`, grow
        // it directly to `len` so multi-submesh VBs/IBs promote once and hit forever.
        let mut promote_buf = buf;
        let can_grow_existing = self.entries.get(&gpu_va).is_some_and(|old| {
            u64::try_from(old.byte_len).unwrap_or(0) < len
                && old.gmmu_mapping_gen == cur_gmmu
                && old.host_mapping_epoch == cur_host
        });
        if can_grow_existing {
            self.seen_vas.remove(&gpu_va);
        } else if let Some(&(prev_len, _prev_hash, _prev_prefix, prev_reg)) =
            self.seen_vas.get(&gpu_va)
        {
            // Observed twice at `gpu_va`: promote to a resident GPU buffer (even if content
            // changed once, e.g. per-frame CPU-skinned meshes or arena reuse after loading).
            // Only tiny immediate-mode streaming buffers overwritten on every draw with zero
            // clean hits between writes will later graduate to short-lived `volatile_vas`.
            self.seen_vas.remove(&gpu_va);
            if cur_reg == prev_reg
                && prev_len > len
                && let Ok(wider) = read_bounded_gpu_buffer(GpuVAddr::new(gpu_va), prev_len, bus)
                && u64::try_from(wider.len()).unwrap_or(0) >= len
            {
                promote_buf = wider;
            }
        } else {
            if self.seen_vas.len() >= 32_768 {
                self.seen_vas.clear();
            }
            self.seen_vas
                .insert(gpu_va, (len, hash, prefix_hash, cur_reg));
            return Err(promote_buf);
        }

        let promote_len = u64::try_from(promote_buf.len()).unwrap_or(len);
        let promote_reg = if promote_len == len {
            cur_reg
        } else {
            bus.region_write_epoch_for_gpu_range(GpuVAddr::new(gpu_va), ByteLen::new(promote_len))
                .unwrap_or(cur_reg)
        };
        if let Some(old) = self.entries.remove(&gpu_va) {
            self.mutation_gen = self.mutation_gen.wrapping_add(1);
            self.total_bytes = self
                .total_bytes
                .saturating_sub(u64::try_from(old.byte_len).unwrap_or(0));
            self.queue_evict(old.content_id);
        }
        let pre_arm_armed = bus.armed_invalidation_epoch();
        let page_stamps = bus
            .arm_ro_gpu_range(GpuVAddr::new(gpu_va), ByteLen::new(promote_len))
            .ok()
            .flatten()
            .unwrap_or_default();
        // Under fastmem, never promote a Volatile/unarmable buffer to resident geometry cache;
        // silent CPU fastmem writes would bypass `global_write_epoch` and `region_write_epochs`.
        if pre_arm_armed.is_some() && page_stamps.is_empty() {
            return Err(promote_buf);
        }
        let region_epochs = RegionEpochs::capture(bus, &page_stamps);
        let armed_invalidation_epoch = (!page_stamps.is_empty()
            && bus.global_write_epoch() == Some(cur_global))
        .then_some(pre_arm_armed)
        .flatten();
        let mut max_index_cache = FxHashMap::default();
        if let Some((start_byte, slice_bytes, idx_type, restart, val)) = index_scan {
            let fmt_b = match idx_type {
                Maxwell3dIndexType::U16 => 2u8,
                Maxwell3dIndexType::U32 => 4u8,
            };
            max_index_cache.insert((start_byte, slice_bytes, fmt_b, restart), val);
        }
        let content_id = self.alloc_content_id();
        let byte_len = promote_buf.len();
        self.pending_updates.push(ResidentSsboUpdate::Upload {
            content_id,
            bytes: Arc::new(promote_buf),
            host_cached: false,
        });
        self.total_bytes = self.total_bytes.saturating_add(promote_len);
        self.mutation_gen = self.mutation_gen.wrapping_add(1);
        self.entries.insert(
            gpu_va,
            GeomBufferEntry {
                byte_len,
                content_id,
                global_write_epoch: cur_global,
                armed_invalidation_epoch,
                region_write_epoch: promote_reg,
                region_epochs,
                gmmu_mapping_gen: cur_gmmu,
                host_mapping_epoch: cur_host,
                page_stamps,
                last_used: self.seq,
                volatile_strikes: 0,
                max_index_cache,
            },
        );
        self.pin_draw_cid(content_id);
        self.evict_if_needed(gpu_va);
        Ok(content_id)
    }
}

pub(crate) const SSBO_BIND_RANGE_CAP_LOG: &str =
    "[VkSsboCap] range_clamped_to=16777216 reason=max_ssbo_bind_range_exceeded";

fn record_ssbo_bind_range_cap_hit(cap_hit: bool, count: &mut u64, logs: &mut Vec<String>) {
    if cap_hit {
        *count = count.saturating_add(1);
        if !logs.iter().any(|l| l == SSBO_BIND_RANGE_CAP_LOG) {
            logs.push(String::from(SSBO_BIND_RANGE_CAP_LOG));
        }
    }
}

/// Probes the contiguous mapped guest VA region starting at `aligned_base` (at least `min_bytes`,
/// clamped to [`MAX_SSBO_BIND_RANGE`]), failing closed if `aligned_base` is null/unmapped or if
/// `min_bytes` exceeds [`MAX_SSBO_BIND_RANGE`]. Returns `(bytes, cap_hit)` where `cap_hit` is true
/// when mapped guest memory continues past the 16 MiB cap (`#249 [B1]`).
/// Read-only SSBO ranges kept across draws. Ampere storage pointers carry no size, so every bind
/// probes up to [`MAX_SSBO_BIND_RANGE`] of guest memory; a game rebinding the same few pointers
/// read that much per draw. An entry is reused while the guest wrote nothing in the range and the
/// GMMU mapping is unchanged (the same epoch checks as [`TextureDecodeCache`]).
const SSBO_HOT_PAGE_STRIKE_THRESHOLD: u8 = 4;
const SSBO_MAX_HOT_PAGES_PER_ENTRY: usize = 256;
const SSBO_HOT_PAGE_DEMOTE_CLEAN_SUBMITS: u16 = 64;

struct SsboHotPage {
    page: PageIndex,
    va_off: usize,
    len: usize,
    shadow: Box<[u8]>,
    clean_submits: u16,
}

fn diff_hot_page_and_update_shadow(shadow: &mut [u8], live: &[u8]) -> Option<(usize, Vec<u8>)> {
    let len = shadow.len().min(live.len());
    let (Some(sh), Some(lv)) = (shadow.get_mut(..len), live.get(..len)) else {
        return None;
    };
    // Scan 8-byte words forward and backward to tighten `[first..last)` without byte-wise loops.
    let mut first = 0usize;
    let word_bytes = len & !7usize;
    while first < word_bytes {
        let next = first.saturating_add(8);
        if sh.get(first..next) != lv.get(first..next) {
            break;
        }
        first = next;
    }
    while first < len && sh.get(first) == lv.get(first) {
        first = first.saturating_add(1);
    }
    if first >= len {
        return None;
    }
    let mut last = len;
    while last > first
        && (last & 7) != 0
        && sh.get(last.saturating_sub(1)) == lv.get(last.saturating_sub(1))
    {
        last = last.saturating_sub(1);
    }
    while last >= first.saturating_add(8) {
        let prev = last.saturating_sub(8);
        if sh.get(prev..last) != lv.get(prev..last) {
            break;
        }
        last = prev;
    }
    while last > first && sh.get(last.saturating_sub(1)) == lv.get(last.saturating_sub(1)) {
        last = last.saturating_sub(1);
    }
    if first >= last {
        return None;
    }
    let (Some(sh_slice), Some(lv_slice)) = (sh.get_mut(first..last), lv.get(first..last)) else {
        return None;
    };
    sh_slice.copy_from_slice(lv_slice);
    Some((first, lv_slice.to_vec()))
}

fn capture_hot_page_region_epochs(
    hot_pages: &[SsboHotPage],
    bus: &dyn GpuMemoryBus,
    out: &mut Vec<(usize, u64)>,
) -> bool {
    out.clear();
    if hot_pages.is_empty() {
        return true;
    }
    for hot in hot_pages {
        let reg = usize::try_from(hot.page.get() >> 9).unwrap_or(usize::MAX);
        if out.iter().any(|&(r, _)| r == reg) {
            continue;
        }
        let Some(ep) = bus.physical_region_write_epoch(reg) else {
            out.clear();
            return false;
        };
        out.push((reg, ep));
    }
    true
}

pub(crate) struct SsboContentCache {
    entries: BTreeMap<u64, SsboContentEntry>,
    dirty_ssbos: Arc<DirtySsboIndex>,
    /// When `false` (`GpuResidencyMode::Resident`), host RAM copies are dropped immediately after
    /// queuing `ResidentSsboUpdate::Upload` to the Vulkan worker, cutting commit charge by ~2 GiB.
    retain_host_bytes: bool,
    /// When `true` (`page_rewatch=learned`), 4 KiB pages dirtied >= 4 times inside an SSBO window
    /// enter per-page hot cooldown (left `ReadWrite`, checked once per GPFIFO submit via `memcmp`
    /// shadow diff instead of thrashing `NtProtectVirtualMemory` and CPU fastmem faults).
    hot_page_cooldown_enabled: bool,
    submit_seq: u64,
    total_bytes: u64,
    pub(crate) budget: CacheBudget,
    seq: u64,
    next_content_id: u64,
    hits: u64,
    misses: u64,
    pending_updates: Vec<ResidentSsboUpdate>,
    scratch_dirty_pages: Vec<PageIndex>,
    scratch_spans: Vec<(usize, usize)>,
    scratch_new_stamps: Vec<(PageIndex, ContentEpoch)>,
    scratch_phys_runs: Vec<(u64, u64)>,
    scratch_hot_dirty: Vec<usize>,
    scratch_hot_sub_dirty: Vec<usize>,
}

struct SsboContentEntry {
    byte_len: usize,
    bytes: Option<Arc<Vec<u8>>>,
    cap_hit: bool,
    content_id: u64,
    host_cached: bool,
    gpu_dirty: bool,
    write_epoch: u64,
    gmmu_mapping_gen: u64,
    host_mapping_epoch: Option<u64>,
    region_epochs: RegionEpochs,
    armed_invalidation_epoch: Option<u64>,
    page_stamps: Vec<(PageIndex, ContentEpoch)>,
    /// Lazily populated `(paddr_start, run_len, va_off)` sorted by `paddr_start` for O(K log R)
    /// dirty-page-to-VA span conversion without walking all 4 KiB pages on every refresh.
    phys_runs_by_pa: Vec<(u64, u64, u64)>,
    /// Per-page re-arm strike counters for `page_rewatch=learned` hot-page promotion.
    rearm_strikes: FxHashMap<PageIndex, u8>,
    /// Hot 4 KiB pages left `ReadWrite` and synchronized once per GPFIFO submit via shadow diff,
    /// kept sorted by `page` for O(log H) membership checks.
    hot_pages: Vec<SsboHotPage>,
    /// Exact `(PageIndex, ContentEpoch)` parallel to `hot_pages` so mid-submit GPU inline writes
    /// to unrelated pages in the same 2 MiB region never trigger full `read_physical` scans.
    hot_page_stamps: Vec<(PageIndex, ContentEpoch)>,
    /// Unbounded 2 MiB region epochs covering `hot_pages` (never overflows 8-region cap).
    hot_region_epochs: Vec<(usize, u64)>,
    /// Global write epoch at last mid-submit hot-page check (1 atomic load fast path).
    hot_global_write_epoch: u64,
    /// `SsboContentCache::submit_seq` when `hot_pages` was last synchronized.
    hot_checked_submit_seq: u64,
    last_used: u64,
}

impl SsboContentEntry {
    fn to_ssbo_bytes(&self, rel_off: usize, avail_len: usize) -> SsboBytes {
        if let Some(ref arc) = self.bytes {
            SsboBytes::shared_subrange(Arc::clone(arc), rel_off, avail_len, self.content_id)
        } else {
            SsboBytes::resident_only(rel_off, avail_len, self.content_id)
        }
    }

    #[inline]
    fn is_hot_page(&self, page: PageIndex) -> bool {
        !self.hot_pages.is_empty()
            && self
                .hot_pages
                .binary_search_by_key(&page, |h| h.page)
                .is_ok()
    }

    fn insert_hot_page_sorted(
        hot_pages: &mut Vec<SsboHotPage>,
        hot_page_stamps: &mut Vec<(PageIndex, ContentEpoch)>,
        hot: SsboHotPage,
    ) {
        let page = hot.page;
        match hot_pages.binary_search_by_key(&page, |h| h.page) {
            Ok(idx) => {
                if let Some(slot) = hot_pages.get_mut(idx) {
                    *slot = hot;
                }
                if let Some(st) = hot_page_stamps.get_mut(idx) {
                    *st = (page, ContentEpoch::ZERO);
                }
            }
            Err(idx) => {
                hot_pages.insert(idx, hot);
                hot_page_stamps.insert(idx, (page, ContentEpoch::ZERO));
            }
        }
    }

    fn clear_hot_pages(&mut self) {
        self.rearm_strikes.clear();
        self.hot_pages.clear();
        self.hot_page_stamps.clear();
        self.hot_region_epochs.clear();
        self.hot_global_write_epoch = 0;
        self.hot_checked_submit_seq = 0;
    }
}

impl Default for SsboContentCache {
    fn default() -> Self {
        Self {
            entries: BTreeMap::new(),
            dirty_ssbos: Arc::new(DirtySsboIndex::default()),
            retain_host_bytes: true,
            hot_page_cooldown_enabled: false,
            submit_seq: 1,
            total_bytes: 0,
            budget: CacheBudget::buffers_from_device_local(0),
            seq: 0,
            next_content_id: 0,
            hits: 0,
            misses: 0,
            pending_updates: Vec::new(),
            scratch_dirty_pages: Vec::new(),
            scratch_spans: Vec::new(),
            scratch_new_stamps: Vec::new(),
            scratch_phys_runs: Vec::new(),
            scratch_hot_dirty: Vec::new(),
            scratch_hot_sub_dirty: Vec::new(),
        }
    }
}

impl SsboContentCache {
    pub(crate) fn on_submit_boundary(&mut self) {
        self.submit_seq = self.submit_seq.wrapping_add(1).max(1);
    }

    /// Synchronizes `hot_pages` (left `ReadWrite` under `page_rewatch=learned`) once per GPFIFO
    /// submit, and mid-submit ONLY for the exact hot 4 KiB pages whose `ContentEpoch` changed due
    /// to a GPU inline write (`CONST_BUFFER_DATA`/I2M/DMA).
    #[expect(
        clippy::too_many_lines,
        reason = "tracks, rearms and refreshes hot pages in one walk"
    )]
    fn refresh_hot_pages_if_needed(
        &mut self,
        entry_base: u64,
        dirty_surfaces: Option<&DirtySurfaceIndex>,
        bus: &mut dyn GpuMemoryBus,
    ) {
        let cur_submit_seq = self.submit_seq;
        let cur_global = bus.global_write_epoch();
        let (is_new_submit, content_id, dirty_hot_only) = {
            let Some(entry) = self.entries.get_mut(&entry_base) else {
                return;
            };
            if entry.hot_pages.is_empty() {
                return;
            }
            let same_submit = entry.hot_checked_submit_seq == cur_submit_seq;
            if same_submit {
                if cur_global.is_some_and(|g| g == entry.hot_global_write_epoch) {
                    return;
                }
                if !entry.hot_region_epochs.is_empty()
                    && entry
                        .hot_region_epochs
                        .iter()
                        .all(|&(r, ep)| bus.physical_region_write_epoch(r) == Some(ep))
                {
                    if let Some(g) = cur_global {
                        entry.hot_global_write_epoch = g;
                    }
                    return;
                }
                // One or more 2 MiB regions containing hot pages changed mid-submit (typically an
                // unrelated inline CB write in the same 2 MiB region): check exact 4 KiB epochs
                // ONLY for hot pages inside the changed region(s).
                let mut dirty_indices = std::mem::take(&mut self.scratch_hot_dirty);
                dirty_indices.clear();
                let mut refreshed_ok = true;
                if entry.hot_region_epochs.is_empty() {
                    refreshed_ok = bus.refresh_dirty_gpu_page_epochs(
                        &mut entry.hot_page_stamps,
                        &mut dirty_indices,
                    );
                } else {
                    let mut sub_dirty = std::mem::take(&mut self.scratch_hot_sub_dirty);
                    for (reg, ep) in &mut entry.hot_region_epochs {
                        let Some(cur_ep) = bus.physical_region_write_epoch(*reg) else {
                            refreshed_ok = false;
                            break;
                        };
                        if cur_ep == *ep {
                            continue;
                        }
                        *ep = cur_ep;
                        let lo_pg = (*reg as u64) << 9;
                        let hi_pg = ((*reg as u64).saturating_add(1)) << 9;
                        let lo = entry
                            .hot_page_stamps
                            .partition_point(|&(p, _)| p.get() < lo_pg);
                        let hi = entry
                            .hot_page_stamps
                            .partition_point(|&(p, _)| p.get() < hi_pg);
                        if lo < hi
                            && let Some(slice) = entry.hot_page_stamps.get_mut(lo..hi)
                        {
                            sub_dirty.clear();
                            if bus.refresh_dirty_gpu_page_epochs(slice, &mut sub_dirty) {
                                for sub_i in &sub_dirty {
                                    dirty_indices.push(lo.saturating_add(*sub_i));
                                }
                            } else {
                                refreshed_ok = false;
                                break;
                            }
                        }
                    }
                    self.scratch_hot_sub_dirty = sub_dirty;
                }
                if refreshed_ok {
                    if let Some(g) = cur_global {
                        entry.hot_global_write_epoch = g;
                    }
                    if dirty_indices.is_empty() {
                        self.scratch_hot_dirty = dirty_indices;
                        return;
                    }
                    (false, entry.content_id, Some(dirty_indices))
                } else {
                    self.scratch_hot_dirty = dirty_indices;
                    (false, entry.content_id, None)
                }
            } else {
                // New GPFIFO submit: snapshot epochs BEFORE reading guest memory (`[D3]`).
                let _ = capture_hot_page_region_epochs(
                    &entry.hot_pages,
                    bus,
                    &mut entry.hot_region_epochs,
                );
                let mut ignored = std::mem::take(&mut self.scratch_hot_sub_dirty);
                ignored.clear();
                let _ = bus.refresh_dirty_gpu_page_epochs(&mut entry.hot_page_stamps, &mut ignored);
                self.scratch_hot_sub_dirty = ignored;
                if let Some(g) = cur_global {
                    entry.hot_global_write_epoch = g;
                }
                (true, entry.content_id, None)
            }
        };
        let mut patches: Vec<(u64, Vec<u8>)> = Vec::new();
        let mut demote_indices: Vec<usize> = Vec::new();
        let mut tmp = [0u8; 4096];
        let mut need_rebuild_regions = false;
        if let Some(entry) = self.entries.get_mut(&entry_base) {
            let mut host_buf = entry
                .bytes
                .as_mut()
                .filter(|arc| Arc::strong_count(arc) == 1)
                .map(Arc::make_mut);
            if let Some(only_indices) = dirty_hot_only {
                for &idx in &only_indices {
                    let Some(hot) = entry.hot_pages.get_mut(idx) else {
                        continue;
                    };
                    if hot.len == 0 || hot.len > tmp.len() {
                        continue;
                    }
                    let va = entry_base.saturating_add(hot.va_off as u64);
                    if self.dirty_ssbos.overlaps_va(va, hot.len as u64) {
                        continue;
                    }
                    if let Some(ds) = dirty_surfaces
                        && ds.overlaps(&[(hot.page.get().wrapping_shl(12), 0x1000)])
                    {
                        continue;
                    }
                    let Some(tmp_slice) = tmp.get_mut(..hot.len) else {
                        continue;
                    };
                    if bus.read_gpu(GpuVAddr::new(va), tmp_slice).is_err() {
                        continue;
                    }
                    if tmp_slice != &*hot.shadow {
                        hot.clean_submits = 0;
                        if let Some((rel, bytes)) =
                            diff_hot_page_and_update_shadow(&mut hot.shadow, tmp_slice)
                        {
                            let abs_off = hot.va_off.saturating_add(rel);
                            if let Some(ref mut buf) = host_buf
                                && let Some(dst) =
                                    buf.get_mut(abs_off..abs_off.saturating_add(bytes.len()))
                            {
                                dst.copy_from_slice(&bytes);
                            }
                            patches.push((abs_off as u64, bytes));
                        }
                    }
                }
                self.scratch_hot_dirty = only_indices;
            } else {
                for (idx, hot) in entry.hot_pages.iter_mut().enumerate() {
                    if hot.len == 0 || hot.len > tmp.len() {
                        continue;
                    }
                    let va = entry_base.saturating_add(hot.va_off as u64);
                    if self.dirty_ssbos.overlaps_va(va, hot.len as u64) {
                        continue;
                    }
                    if let Some(ds) = dirty_surfaces
                        && ds.overlaps(&[(hot.page.get().wrapping_shl(12), 0x1000)])
                    {
                        continue;
                    }
                    let Some(tmp_slice) = tmp.get_mut(..hot.len) else {
                        continue;
                    };
                    if bus.read_gpu(GpuVAddr::new(va), tmp_slice).is_err() {
                        continue;
                    }
                    if tmp_slice != &*hot.shadow {
                        hot.clean_submits = 0;
                        if let Some((rel, bytes)) =
                            diff_hot_page_and_update_shadow(&mut hot.shadow, tmp_slice)
                        {
                            let abs_off = hot.va_off.saturating_add(rel);
                            if let Some(ref mut buf) = host_buf
                                && let Some(dst) =
                                    buf.get_mut(abs_off..abs_off.saturating_add(bytes.len()))
                            {
                                dst.copy_from_slice(&bytes);
                            }
                            patches.push((abs_off as u64, bytes));
                        }
                    } else if is_new_submit {
                        hot.clean_submits = hot.clean_submits.saturating_add(1);
                        if hot.clean_submits >= SSBO_HOT_PAGE_DEMOTE_CLEAN_SUBMITS {
                            demote_indices.push(idx);
                        }
                    }
                }
            }
            if !demote_indices.is_empty() {
                need_rebuild_regions = true;
                for idx in demote_indices.into_iter().rev() {
                    let hot = entry.hot_pages.remove(idx);
                    if idx < entry.hot_page_stamps.len() {
                        let _ = entry.hot_page_stamps.remove(idx);
                    }
                    entry.rearm_strikes.remove(&hot.page);
                    let va = entry_base.saturating_add(hot.va_off as u64);
                    if let Ok(Some(st)) =
                        bus.arm_ro_gpu_range(GpuVAddr::new(va), ByteLen::new(hot.len as u64))
                    {
                        for (pg, ep) in st {
                            if let Ok(pidx) =
                                entry.page_stamps.binary_search_by_key(&pg, |&(p, _)| p)
                                && let Some(slot) = entry.page_stamps.get_mut(pidx)
                            {
                                *slot = (pg, ep);
                            }
                        }
                        if let Some(tmp_slice) = tmp.get_mut(..hot.len)
                            && bus.read_gpu(GpuVAddr::new(va), tmp_slice).is_ok()
                            && tmp_slice != &*hot.shadow
                        {
                            let mut sh = hot.shadow;
                            let diffs =
                                crate::maxwell_3d::diff_and_update_shadow(&mut sh, tmp_slice);
                            for (rel, bytes) in diffs {
                                let abs_off = hot.va_off.saturating_add(rel);
                                if let Some(ref mut buf) = host_buf
                                    && let Some(dst) =
                                        buf.get_mut(abs_off..abs_off.saturating_add(bytes.len()))
                                {
                                    dst.copy_from_slice(&bytes);
                                }
                                patches.push((abs_off as u64, bytes));
                            }
                        }
                        entry.armed_invalidation_epoch = None;
                        entry.region_epochs = RegionEpochs::None;
                    }
                }
            }
            entry.hot_checked_submit_seq = cur_submit_seq;
            if need_rebuild_regions {
                let _ = capture_hot_page_region_epochs(
                    &entry.hot_pages,
                    bus,
                    &mut entry.hot_region_epochs,
                );
            }
        }
        if !patches.is_empty() {
            self.pending_updates.push(ResidentSsboUpdate::Patch {
                content_id,
                patches,
            });
        }
    }
    pub(crate) fn flush_pending_cpu_overlays_for(&mut self, content_id: u64) {
        if !self.dirty_ssbos.has_pending_overlays() {
            return;
        }
        let patches = self.dirty_ssbos.take_overlays_for(content_id);
        if !patches.is_empty() {
            self.pending_updates.push(ResidentSsboUpdate::Patch {
                content_id,
                patches,
            });
        }
    }

    pub(crate) fn take_pending_updates(&mut self) -> Vec<ResidentSsboUpdate> {
        std::mem::take(&mut self.pending_updates)
    }

    pub(crate) fn mark_entry_gpu_dirty(&mut self, entry_base: u64, content_id: u64) -> Option<u64> {
        let entry = self.entries.get_mut(&entry_base)?;
        if entry.content_id != content_id {
            return None;
        }
        entry.gpu_dirty = true;
        u64::try_from(entry.byte_len).ok()
    }

    pub(crate) fn clear_entry_gpu_dirty(&mut self, entry_base: u64) {
        if let Some(entry) = self.entries.get_mut(&entry_base) {
            entry.gpu_dirty = false;
            entry.armed_invalidation_epoch = None;
        }
    }

    /// Incrementally synchronizes any CPU-modified non-GPU-dirty pages of a partially GPU-dirty
    /// resident SSBO entry into the live `VkBuffer` via `ResidentSsboUpdate::Patch` (zero landing!).
    /// Returns `true` when all non-dirty pages in `entry_base` are up to date on the GPU.
    #[expect(
        clippy::too_many_lines,
        reason = "splits the pages of an entry by who wrote them last"
    )]
    fn refresh_gpu_dirty_clean_pages(
        &mut self,
        entry_base: u64,
        dirty_surfaces: Option<&DirtySurfaceIndex>,
        bus: &mut dyn GpuMemoryBus,
    ) -> bool {
        let cur_armed = bus.armed_invalidation_epoch();
        let (cid, entry_len_u64, pre_regions) = {
            let Some(entry) = self.entries.get_mut(&entry_base) else {
                return false;
            };
            if entry.armed_invalidation_epoch.is_some()
                && cur_armed == entry.armed_invalidation_epoch
            {
                self.refresh_hot_pages_if_needed(entry_base, dirty_surfaces, bus);
                return true;
            }
            if !entry.region_epochs.is_empty() && entry.region_epochs.is_valid(bus) {
                if cur_armed.is_some() && !entry.page_stamps.is_empty() {
                    entry.armed_invalidation_epoch = cur_armed;
                }
                self.refresh_hot_pages_if_needed(entry_base, dirty_surfaces, bus);
                return true;
            }
            if entry.page_stamps.is_empty() {
                return false;
            }
            let pre_reg = if entry.region_epochs.is_empty() {
                RegionEpochs::capture(bus, &entry.page_stamps)
            } else {
                let mut r = entry.region_epochs.clone();
                if r.refresh_in_place(bus) {
                    r
                } else {
                    RegionEpochs::None
                }
            };
            (
                entry.content_id,
                u64::try_from(entry.byte_len).unwrap_or(0),
                pre_reg,
            )
        };
        let mut dirty_pages = std::mem::take(&mut self.scratch_dirty_pages);
        dirty_pages.clear();
        let found_ok = {
            let Some(entry) = self.entries.get(&entry_base) else {
                self.scratch_dirty_pages = dirty_pages;
                return false;
            };
            let mut dirty_regs = [0usize; RegionEpochs::MAX_TRACKED_REGIONS];
            if let Some(n_dirty) = entry
                .region_epochs
                .collect_dirty_regions(bus, &mut dirty_regs)
            {
                find_dirty_pages_in_regions(
                    &*bus,
                    &entry.page_stamps,
                    dirty_regs.get(..n_dirty).unwrap_or(&dirty_regs),
                    &mut dirty_pages,
                )
            } else {
                bus.find_dirty_gpu_pages(&entry.page_stamps, &mut dirty_pages)
            }
        };
        if !found_ok {
            self.scratch_dirty_pages = dirty_pages;
            return false;
        }
        // Filter out ANY physical page owned by a live GPU-dirty SSBO or resident surface BEFORE
        // touching `arm_ro_gpu_range` or `bus.read_gpu` so we NEVER trigger a synchronous landing!
        if !dirty_pages.is_empty() {
            if let Some(entry) = self.entries.get(&entry_base)
                && !entry.hot_pages.is_empty()
            {
                dirty_pages.retain(|p| !entry.is_hot_page(*p));
            }
            self.dirty_ssbos
                .retain_non_overlapping_pages(&mut dirty_pages);
            if !dirty_pages.is_empty()
                && let Some(ds) = dirty_surfaces
            {
                ds.retain_non_overlapping_pages(&mut dirty_pages);
            }
        }
        if dirty_pages.is_empty() {
            if let Some(entry) = self.entries.get_mut(&entry_base) {
                entry.region_epochs = pre_regions;
                if cur_armed.is_some() {
                    entry.armed_invalidation_epoch = cur_armed;
                }
            }
            self.scratch_dirty_pages = dirty_pages;
            self.refresh_hot_pages_if_needed(entry_base, dirty_surfaces, bus);
            return true;
        }

        let base = GpuVAddr::new(entry_base);
        let full_len = ByteLen::new(entry_len_u64);
        let mut spans = std::mem::take(&mut self.scratch_spans);
        spans.clear();
        let mut promote_pages: Vec<(PageIndex, usize, usize)> = Vec::new();
        {
            let Some(entry) = self.entries.get_mut(&entry_base) else {
                self.scratch_dirty_pages = dirty_pages;
                self.scratch_spans = spans;
                return false;
            };
            if entry.phys_runs_by_pa.is_empty() {
                let mut phys_runs = std::mem::take(&mut self.scratch_phys_runs);
                phys_runs.clear();
                if bus
                    .resolve_gpu_physical_ranges(base, full_len, &mut phys_runs)
                    .is_ok()
                    && !phys_runs.is_empty()
                {
                    let mut va_off: u64 = 0;
                    entry.phys_runs_by_pa.reserve(phys_runs.len());
                    for &(paddr, run_len) in &phys_runs {
                        entry.phys_runs_by_pa.push((paddr, run_len, va_off));
                        va_off = va_off.saturating_add(run_len);
                    }
                    entry.phys_runs_by_pa.sort_unstable_by_key(|&(pa, _, _)| pa);
                }
                self.scratch_phys_runs = phys_runs;
            }
            if entry.phys_runs_by_pa.is_empty() {
                self.scratch_dirty_pages = dirty_pages;
                self.scratch_spans = spans;
                return false;
            }
            let allow_hot = self.hot_page_cooldown_enabled;
            let mut hot_count = entry.hot_pages.len();
            for &page in &dirty_pages {
                let pg_start = page.get().wrapping_shl(12);
                let pg_end = pg_start.saturating_add(0x1000);
                let mut ri = entry
                    .phys_runs_by_pa
                    .partition_point(|&(pa, rlen, _)| pa.saturating_add(rlen) <= pg_start);
                let first_span_idx = spans.len();
                while let Some(&(pa, rlen, va_base)) = entry.phys_runs_by_pa.get(ri) {
                    if pa >= pg_end {
                        break;
                    }
                    let ov_start = pa.max(pg_start);
                    let ov_end = pa.saturating_add(rlen).min(pg_end);
                    if ov_start < ov_end
                        && let (Ok(s), Ok(e)) = (
                            usize::try_from(va_base.saturating_add(ov_start.saturating_sub(pa))),
                            usize::try_from(va_base.saturating_add(ov_end.saturating_sub(pa))),
                        )
                    {
                        spans.push((s, e));
                    }
                    ri = ri.saturating_add(1);
                }
                if allow_hot {
                    let strike = entry.rearm_strikes.entry(page).or_insert(0);
                    *strike = strike.saturating_add(1);
                    if *strike >= SSBO_HOT_PAGE_STRIKE_THRESHOLD
                        && hot_count < SSBO_MAX_HOT_PAGES_PER_ENTRY
                        && spans.len() == first_span_idx.saturating_add(1)
                        && let Some(&(s, e)) = spans.get(first_span_idx)
                        && e > s
                        && e.saturating_sub(s) <= 4096
                    {
                        spans.pop();
                        promote_pages.push((page, s, e));
                        hot_count = hot_count.saturating_add(1);
                    }
                }
            }
        }
        self.scratch_dirty_pages = dirty_pages;
        if spans.len() > 1 {
            spans.sort_unstable();
            let mut w = 0usize;
            for r in 1..spans.len() {
                if let (Some(&(s, e)), Some(&(_, cur_end))) = (spans.get(r), spans.get(w)) {
                    if s <= cur_end {
                        if let Some(slot) = spans.get_mut(w) {
                            slot.1 = cur_end.max(e);
                        }
                    } else {
                        w = w.saturating_add(1);
                        if let Some(slot) = spans.get_mut(w) {
                            *slot = (s, e);
                        }
                    }
                }
            }
            spans.truncate(w.saturating_add(1));
        }
        if spans.is_empty() && promote_pages.is_empty() {
            if let Some(entry) = self.entries.get_mut(&entry_base) {
                entry.region_epochs = pre_regions;
                if cur_armed.is_some() {
                    entry.armed_invalidation_epoch = cur_armed;
                }
            }
            self.scratch_spans = spans;
            self.refresh_hot_pages_if_needed(entry_base, dirty_surfaces, bus);
            return true;
        }
        let mut new_stamps = std::mem::take(&mut self.scratch_new_stamps);
        new_stamps.clear();
        let pre_arm_armed = bus.armed_invalidation_epoch();
        let mut ok = true;
        for &(cs, ce) in &spans {
            let span_va = GpuVAddr::new(entry_base.saturating_add(cs as u64));
            let span_len = ByteLen::new(ce.saturating_sub(cs) as u64);
            if let Ok(Some(st)) = bus.arm_ro_gpu_range(span_va, span_len) {
                new_stamps.extend_from_slice(&st);
            } else {
                ok = false;
                break;
            }
        }
        let post_arm_regions = if ok {
            if !pre_regions.is_empty() {
                let mut r = pre_regions.clone();
                if r.refresh_in_place(bus) {
                    r
                } else {
                    RegionEpochs::None
                }
            } else if let Some(entry) = self.entries.get(&entry_base) {
                RegionEpochs::capture(bus, &entry.page_stamps)
            } else {
                RegionEpochs::None
            }
        } else {
            RegionEpochs::None
        };
        let mut patches: Vec<(u64, Vec<u8>)> =
            Vec::with_capacity(spans.len().saturating_add(promote_pages.len()));
        if ok && let Some(entry) = self.entries.get_mut(&entry_base) {
            if let Some(ref mut arc) = entry.bytes
                && Arc::strong_count(arc) == 1
            {
                let buf = Arc::make_mut(arc);
                for &(cs, ce) in &spans {
                    let span_va = GpuVAddr::new(entry_base.saturating_add(cs as u64));
                    if let Some(slice) = buf.get_mut(cs..ce) {
                        if bus.read_gpu(span_va, slice).is_err() {
                            ok = false;
                            break;
                        }
                        patches.push((cs as u64, slice.to_vec()));
                    }
                }
            } else {
                for &(cs, ce) in &spans {
                    let span_va = GpuVAddr::new(entry_base.saturating_add(cs as u64));
                    let mut patch_buf = vec![0u8; ce.saturating_sub(cs)];
                    if bus.read_gpu(span_va, &mut patch_buf).is_err() {
                        ok = false;
                        break;
                    }
                    patches.push((cs as u64, patch_buf));
                }
            }
            if ok && !promote_pages.is_empty() {
                let mut host_buf = entry
                    .bytes
                    .as_mut()
                    .filter(|arc| Arc::strong_count(arc) == 1)
                    .map(Arc::make_mut);
                for (pg, s, e) in promote_pages {
                    let span_va = GpuVAddr::new(entry_base.saturating_add(s as u64));
                    let len_u = e.saturating_sub(s);
                    let mut buf = vec![0u8; len_u];
                    if bus.read_gpu(span_va, &mut buf).is_err() {
                        ok = false;
                        break;
                    }
                    if let Some(ref mut hb) = host_buf
                        && let Some(dst) = hb.get_mut(s..e)
                    {
                        dst.copy_from_slice(&buf);
                    }
                    patches.push((s as u64, buf.clone()));
                    SsboContentEntry::insert_hot_page_sorted(
                        &mut entry.hot_pages,
                        &mut entry.hot_page_stamps,
                        SsboHotPage {
                            page: pg,
                            va_off: s,
                            len: len_u,
                            shadow: buf.into_boxed_slice(),
                            clean_submits: 0,
                        },
                    );
                }
                if ok {
                    let _ = capture_hot_page_region_epochs(
                        &entry.hot_pages,
                        bus,
                        &mut entry.hot_region_epochs,
                    );
                    let mut ignored = Vec::new();
                    let _ =
                        bus.refresh_dirty_gpu_page_epochs(&mut entry.hot_page_stamps, &mut ignored);
                    if let Some(g) = bus.global_write_epoch() {
                        entry.hot_global_write_epoch = g;
                    }
                    entry.hot_checked_submit_seq = self.submit_seq;
                }
            }
        }
        if ok && let Some(entry) = self.entries.get_mut(&entry_base) {
            for &(pg, ep) in &new_stamps {
                if let Ok(idx) = entry.page_stamps.binary_search_by_key(&pg, |&(p, _)| p)
                    && let Some(slot) = entry.page_stamps.get_mut(idx)
                {
                    *slot = (pg, ep);
                }
            }
            entry.region_epochs = post_arm_regions;
            entry.armed_invalidation_epoch = pre_arm_armed;
            if !patches.is_empty() {
                self.pending_updates.push(ResidentSsboUpdate::Patch {
                    content_id: cid,
                    patches,
                });
            }
        }
        self.scratch_spans = spans;
        self.scratch_new_stamps = new_stamps;
        if ok {
            self.refresh_hot_pages_if_needed(entry_base, dirty_surfaces, bus);
        }
        ok
    }

    /// Binds a compute-written GPU-dirty resident SSBO directly as a `DEVICE_LOCAL` vertex buffer
    /// (avoiding a synchronous `vkWaitSemaphores` readback to CPU RAM and re-upload) whenever the
    /// resident SSBO buffer covers `[gpu_va .. gpu_va + len)` and any non-dirty portion is clean
    /// or incrementally patchable.
    pub(crate) fn try_bind_dirty_ssbo_as_vb(
        &mut self,
        gpu_va: u64,
        len: u64,
        dirty_surfaces: Option<&DirtySurfaceIndex>,
        bus: &mut dyn GpuMemoryBus,
    ) -> Option<(u64, u64)> {
        if gpu_va == 0 || len == 0 {
            return None;
        }
        let (entry_base, content_id, fully_covered_by_dirty) =
            self.dirty_ssbos.sole_overlapping_record(gpu_va, len)?;
        let rel_off = gpu_va.checked_sub(entry_base)?;
        let rel_end = rel_off.checked_add(len)?;
        self.seq = self.seq.saturating_add(1);
        let seq = self.seq;
        {
            let entry = self.entries.get_mut(&entry_base)?;
            let entry_len_u64 = u64::try_from(entry.byte_len).unwrap_or(0);
            if entry.content_id != content_id || rel_end > entry_len_u64 {
                return None;
            }
            let (cur_gmmu_opt, cur_host) = if entry.cap_hit {
                effective_mapping_epochs(bus)
            } else {
                (bus.gmmu_mapping_generation(), bus.host_mapping_epoch())
            };
            let cur_gmmu = cur_gmmu_opt?;
            if entry.gmmu_mapping_gen != cur_gmmu || entry.host_mapping_epoch != cur_host {
                if entry.page_stamps.is_empty()
                    || !bus.validate_gpu_page_mapping(
                        GpuVAddr::new(entry_base),
                        ByteLen::new(entry_len_u64),
                        &entry.page_stamps,
                    )
                    || (!entry.cap_hit
                        && ssbo_tail_extended(entry_base.saturating_add(entry_len_u64), None, bus))
                {
                    return None;
                }
                entry.gmmu_mapping_gen = cur_gmmu;
                entry.host_mapping_epoch = cur_host;
                entry.phys_runs_by_pa.clear();
            }
            if fully_covered_by_dirty {
                entry.last_used = seq;
                let cid = entry.content_id;
                self.flush_pending_cpu_overlays_for(cid);
                return Some((cid, rel_off));
            }
        }
        if !self.refresh_gpu_dirty_clean_pages(entry_base, dirty_surfaces, bus) {
            return None;
        }
        let cid = {
            let entry = self.entries.get_mut(&entry_base)?;
            entry.last_used = seq;
            entry.content_id
        };
        self.flush_pending_cpu_overlays_for(cid);
        Some((cid, rel_off))
    }

    /// Mirrors any bus-landed dirty SSBOs by clearing `gpu_dirty` so the next lookup refreshes
    /// any modified pages (both landed GPU writes and any subsequent bus/DMA writes) from guest RAM.
    pub(crate) fn sync_landed_ssbos(&mut self, _bus: &mut dyn GpuMemoryBus) {
        if !self.dirty_ssbos.has_pending_syncs() {
            return;
        }
        for (entry_base, _spans) in self.dirty_ssbos.take_host_syncs() {
            if let Some(entry) = self.entries.get_mut(&entry_base) {
                entry.gpu_dirty = false;
                entry.region_epochs = RegionEpochs::None;
                entry.armed_invalidation_epoch = None;
                entry.hot_checked_submit_seq = 0;
            }
        }
    }

    /// Writes sparse GPU-modified spans of a cached writable SSBO back to guest RAM, keeps the
    /// cache's host bytes in sync, and re-arms RO protection only on the modified 4 KiB pages.
    pub(crate) fn apply_gpu_writeback_spans(
        &mut self,
        aligned_base: u64,
        spans: &[(usize, Vec<u8>)],
        bus: &mut dyn GpuMemoryBus,
    ) -> Result<(), GpuExecError> {
        let Some(entry) = self.entries.get_mut(&aligned_base) else {
            return Ok(());
        };
        entry.gpu_dirty = false;
        entry.region_epochs = RegionEpochs::None;
        entry.armed_invalidation_epoch = None;
        entry.hot_checked_submit_seq = 0;
        if spans.is_empty() {
            return Ok(());
        }
        let mut buf_opt = entry.bytes.as_mut().map(Arc::make_mut);
        let mut dirty_page_runs: Vec<(u64, u64)> = Vec::new();
        for (off, data) in spans {
            if data.is_empty() {
                continue;
            }
            let va = GpuVAddr::new(aligned_base.saturating_add(*off as u64));
            bus.write_gpu(va, data)?;
            if let Some(ref mut buf) = buf_opt
                && let Some(dst) = buf.get_mut(*off..off.saturating_add(data.len()))
            {
                dst.copy_from_slice(data);
            }
            let page_va = va.get() & !0xFFF;
            let page_end = (va
                .get()
                .saturating_add(data.len() as u64)
                .saturating_add(0xFFF))
                & !0xFFF;
            let page_end = page_end.max(page_va.saturating_add(0x1000));
            if let Some(last) = dirty_page_runs.last_mut()
                && page_va <= last.1
            {
                last.1 = last.1.max(page_end);
            } else {
                dirty_page_runs.push((page_va, page_end));
            }
        }
        // Re-arm each merged contiguous 4 KiB page run once instead of per-span.
        for (run_start, run_end) in dirty_page_runs {
            let run_len = run_end.saturating_sub(run_start);
            if run_len == 0 {
                continue;
            }
            if let Ok(Some(new_stamps)) =
                bus.arm_ro_gpu_range(GpuVAddr::new(run_start), ByteLen::new(run_len))
            {
                for (pg, ep) in new_stamps {
                    set_page_stamp(&mut entry.page_stamps, pg, ep);
                }
            }
        }
        let entry_len_u64 = u64::try_from(entry.byte_len).unwrap_or(u64::MAX);
        if let Some(ep) = bus
            .region_write_epoch_for_gpu_range(
                GpuVAddr::new(aligned_base),
                ByteLen::new(entry_len_u64),
            )
            .or_else(|| bus.global_write_epoch())
        {
            entry.write_epoch = ep;
        }
        Ok(())
    }

    /// Finds an existing cached window `[entry_base .. entry_base + entry_len)` that covers
    /// `[aligned_base .. aligned_base + min_aligned)` with a valid `min_offset_align` sub-offset.
    fn find_covering_entry_base(
        &self,
        aligned_base: u64,
        min_aligned: u64,
        min_offset_align: u64,
    ) -> Option<u64> {
        let align = min_offset_align.max(16);
        for (&entry_base, entry) in self.entries.range(..=aligned_base).rev().take(16) {
            let rel_off = aligned_base.saturating_sub(entry_base);
            if !rel_off.is_multiple_of(align) {
                continue;
            }
            let entry_len = u64::try_from(entry.byte_len).unwrap_or(0);
            let Some(avail) = entry_len.checked_sub(rel_off) else {
                continue;
            };
            if avail < min_aligned {
                continue;
            }
            // When the cached window hit the 16 MiB cap (mapping continues past the window),
            // require at least half the cap to remain after `aligned_base` so dynamic indexing
            // near the tail is never truncated.
            if entry.cap_hit
                && entry_len >= MAX_SSBO_BIND_RANGE
                && avail < min_aligned.max(MAX_SSBO_BIND_RANGE / 2)
            {
                continue;
            }
            return Some(entry_base);
        }
        None
    }

    /// Bytes bound at `aligned_base` for a binding that needs `min_bytes`, and whether the probe
    /// hit the bind-range cap.
    fn get_or_probe(
        &mut self,
        aligned_base: u64,
        min_bytes: u64,
        min_offset_align: u64,
        dirty_surfaces: Option<&DirtySurfaceIndex>,
        perf: Option<&Vk3dPerfAtomics>,
        bus: &mut dyn GpuMemoryBus,
    ) -> Result<(SsboBytes, bool), GpuExecError> {
        self.get_or_probe_for_access(
            aligned_base,
            min_bytes,
            min_offset_align,
            false,
            dirty_surfaces,
            perf,
            bus,
        )
    }

    /// Looks up a live GPU-dirty resident SSBO covering `[gpu_va, gpu_va + len)` so a pure-UBO
    /// constant buffer can bind the resident `vk::Buffer` directly without forcing a synchronous
    /// GPU-to-CPU landing. Flushes any pending CPU overlay patches for that SSBO into `pending_updates`.
    pub(crate) fn try_get_dirty_resident_ubo_slice(
        &mut self,
        gpu_va: u64,
        len: u64,
        dirty_surfaces: Option<&DirtySurfaceIndex>,
        bus: &mut dyn GpuMemoryBus,
    ) -> Option<(u64, u64)> {
        if len == 0 {
            return None;
        }
        let min_aligned = (len.saturating_add(3)) & !3;
        let entry_base = self.find_covering_entry_base(gpu_va, min_aligned, 4)?;
        let entry = self.entries.get_mut(&entry_base)?;
        if !entry.gpu_dirty {
            return None;
        }
        let rel_off = gpu_va.saturating_sub(entry_base);
        let entry_len_u64 = u64::try_from(entry.byte_len).unwrap_or(0);
        if rel_off.saturating_add(len) > entry_len_u64 {
            return None;
        }
        let base = GpuVAddr::new(entry_base);
        let full_len = ByteLen::new(entry_len_u64);
        let (cur_gmmu_opt, cur_host) = if entry.cap_hit {
            effective_mapping_epochs(bus)
        } else {
            (bus.gmmu_mapping_generation(), bus.host_mapping_epoch())
        };
        let mut same_gmmu = cur_gmmu_opt == Some(entry.gmmu_mapping_gen);
        let mut same_host = cur_host == entry.host_mapping_epoch;
        if (!same_gmmu || !same_host)
            && let Some(cur_gmmu) = cur_gmmu_opt
            && !entry.page_stamps.is_empty()
            && bus.validate_gpu_page_mapping(base, full_len, &entry.page_stamps)
            && (entry.cap_hit
                || !ssbo_tail_extended(
                    entry_base.saturating_add(entry_len_u64),
                    dirty_surfaces,
                    bus,
                ))
        {
            entry.gmmu_mapping_gen = cur_gmmu;
            entry.host_mapping_epoch = cur_host;
            entry.phys_runs_by_pa.clear();
            same_gmmu = true;
            same_host = true;
        }
        if !same_gmmu || !same_host {
            return None;
        }
        if !self.refresh_gpu_dirty_clean_pages(entry_base, dirty_surfaces, bus) {
            return None;
        }
        let cid = {
            let entry = self.entries.get_mut(&entry_base)?;
            self.seq = self.seq.saturating_add(1);
            entry.last_used = self.seq;
            entry.content_id
        };
        self.hits = self.hits.saturating_add(1);
        self.flush_pending_cpu_overlays_for(cid);
        Some((cid, rel_off))
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "range-shared SSBO cache lookup needs alignment, access mode, dirty-surface guard, perf atomics, and memory bus"
    )]
    #[expect(
        clippy::too_many_lines,
        reason = "lookup, revalidation and refill share the borrowed entry"
    )]
    pub(crate) fn get_or_probe_for_access(
        &mut self,
        aligned_base: u64,
        min_bytes: u64,
        min_offset_align: u64,
        need_host_cached: bool,
        dirty_surfaces: Option<&DirtySurfaceIndex>,
        perf: Option<&Vk3dPerfAtomics>,
        bus: &mut dyn GpuMemoryBus,
    ) -> Result<(SsboBytes, bool), GpuExecError> {
        self.sync_landed_ssbos(bus);
        self.seq = self.seq.saturating_add(1);
        let seq = self.seq;
        let retain_host_bytes = self.retain_host_bytes;
        let min_aligned = (min_bytes.saturating_add(3)) & !3;
        if let Some(entry_base) =
            self.find_covering_entry_base(aligned_base, min_aligned, min_offset_align)
            && let Some(entry) = self.entries.get_mut(&entry_base)
        {
            let rel_off = usize::try_from(aligned_base.saturating_sub(entry_base)).unwrap_or(0);
            let avail_len = entry.byte_len.saturating_sub(rel_off);
            let base = GpuVAddr::new(entry_base);
            let entry_len_u64 = u64::try_from(entry.byte_len).unwrap_or(u64::MAX);
            let len = ByteLen::new(entry_len_u64);
            let (cur_gmmu_opt, cur_host) = if entry.cap_hit {
                effective_mapping_epochs(bus)
            } else {
                (bus.gmmu_mapping_generation(), bus.host_mapping_epoch())
            };
            let mut same_gmmu = cur_gmmu_opt == Some(entry.gmmu_mapping_gen);
            let mut same_host = cur_host == entry.host_mapping_epoch;
            if (!same_gmmu || !same_host)
                && let Some(cur_gmmu) = cur_gmmu_opt
                && !entry.page_stamps.is_empty()
                && bus.validate_gpu_page_mapping(base, len, &entry.page_stamps)
                && (entry.cap_hit
                    || !ssbo_tail_extended(
                        entry_base.saturating_add(entry_len_u64),
                        dirty_surfaces,
                        bus,
                    ))
            {
                // Unrelated global GMMU/host mapping change did not affect this SSBO's backing
                // physical pages or tail boundary: keep the resident VkBuffer and epochs alive.
                entry.gmmu_mapping_gen = cur_gmmu;
                entry.host_mapping_epoch = cur_host;
                entry.phys_runs_by_pa.clear();
                same_gmmu = true;
                same_host = true;
            }
            if entry.gpu_dirty && same_gmmu && same_host {
                // Latest GPU-written bytes live on the GPU from a deferred compute write:
                // incrementally patch any CPU-modified non-dirty pages in this shared window
                // (O(1) fast path when clean) and flush pending CPU overlays before binding.
                let cid = entry.content_id;
                let ssbo_bytes = entry.to_ssbo_bytes(rel_off, avail_len);
                let cap_hit = entry.cap_hit;
                entry.last_used = seq;
                let _ = self.refresh_gpu_dirty_clean_pages(entry_base, dirty_surfaces, bus);
                self.hits = self.hits.saturating_add(1);
                if let Some(p) = perf {
                    p.ssbo_ro_hits.fetch_add(1, Ordering::Relaxed);
                }
                self.flush_pending_cpu_overlays_for(cid);
                return Ok((ssbo_bytes, cap_hit));
            }
            let cur_armed = bus.armed_invalidation_epoch();
            let armed_fast_hit = same_gmmu
                && same_host
                && entry.armed_invalidation_epoch.is_some()
                && cur_armed == entry.armed_invalidation_epoch;
            if armed_fast_hit || (same_gmmu && same_host && entry.region_epochs.is_valid(bus)) {
                if !armed_fast_hit && entry.armed_invalidation_epoch.is_some() {
                    entry.armed_invalidation_epoch = cur_armed;
                }
                if need_host_cached && !entry.host_cached {
                    let upload_bytes = if let Some(ref arc) = entry.bytes {
                        Arc::clone(arc)
                    } else {
                        let mut b = vec![0u8; entry.byte_len];
                        bus.read_gpu(base, &mut b)?;
                        Arc::new(b)
                    };
                    entry.host_cached = true;
                    self.pending_updates.push(ResidentSsboUpdate::Upload {
                        content_id: entry.content_id,
                        bytes: upload_bytes,
                        host_cached: true,
                    });
                }
                entry.last_used = seq;
                self.hits = self.hits.saturating_add(1);
                if let Some(p) = perf {
                    p.ssbo_ro_hits.fetch_add(1, Ordering::Relaxed);
                }
                let need_hot = !entry.hot_pages.is_empty();
                let mut out_sb = entry.to_ssbo_bytes(rel_off, avail_len);
                let out_cap = entry.cap_hit;
                if need_hot {
                    drop(out_sb);
                    self.refresh_hot_pages_if_needed(entry_base, dirty_surfaces, bus);
                    if let Some(e) = self.entries.get(&entry_base) {
                        out_sb = e.to_ssbo_bytes(rel_off, avail_len);
                    } else {
                        return Err(GpuExecError::InvalidSurface("ssbo_hot_refresh_missing"));
                    }
                }
                return Ok((out_sb, out_cap));
            }
            let cur_epoch = if same_gmmu && same_host && !entry.region_epochs.is_empty() {
                None
            } else {
                bus.region_write_epoch_for_gpu_range(base, len)
                    .or_else(|| bus.global_write_epoch())
            };
            if same_gmmu && cur_epoch == Some(entry.write_epoch) {
                if need_host_cached && !entry.host_cached {
                    let upload_bytes = if let Some(ref arc) = entry.bytes {
                        Arc::clone(arc)
                    } else {
                        let mut b = vec![0u8; entry.byte_len];
                        bus.read_gpu(base, &mut b)?;
                        Arc::new(b)
                    };
                    entry.host_cached = true;
                    self.pending_updates.push(ResidentSsboUpdate::Upload {
                        content_id: entry.content_id,
                        bytes: upload_bytes,
                        host_cached: true,
                    });
                }
                if same_host && entry.region_epochs.is_empty() && !entry.page_stamps.is_empty() {
                    entry.region_epochs = RegionEpochs::capture(bus, &entry.page_stamps);
                }
                entry.last_used = seq;
                self.hits = self.hits.saturating_add(1);
                if let Some(p) = perf {
                    p.ssbo_ro_hits.fetch_add(1, Ordering::Relaxed);
                }
                let need_hot = !entry.hot_pages.is_empty();
                let mut out_sb = entry.to_ssbo_bytes(rel_off, avail_len);
                let out_cap = entry.cap_hit;
                if need_hot {
                    drop(out_sb);
                    self.refresh_hot_pages_if_needed(entry_base, dirty_surfaces, bus);
                    if let Some(e) = self.entries.get(&entry_base) {
                        out_sb = e.to_ssbo_bytes(rel_off, avail_len);
                    } else {
                        return Err(GpuExecError::InvalidSurface("ssbo_hot_refresh_missing"));
                    }
                }
                return Ok((out_sb, out_cap));
            }
            if same_gmmu && same_host && !entry.page_stamps.is_empty() {
                let mut dirty_regs = [0usize; RegionEpochs::MAX_TRACKED_REGIONS];
                let dirty_reg_count = entry
                    .region_epochs
                    .collect_dirty_regions(bus, &mut dirty_regs);
                let pre_regions = if entry.region_epochs.is_empty() {
                    RegionEpochs::capture(bus, &entry.page_stamps)
                } else {
                    let mut r = entry.region_epochs.clone();
                    if r.refresh_in_place(bus) {
                        r
                    } else {
                        RegionEpochs::None
                    }
                };
                let mut dirty_pages = std::mem::take(&mut self.scratch_dirty_pages);
                dirty_pages.clear();
                let found_ok = if let Some(n_dirty) = dirty_reg_count {
                    find_dirty_pages_in_regions(
                        &*bus,
                        &entry.page_stamps,
                        dirty_regs.get(..n_dirty).unwrap_or(&dirty_regs),
                        &mut dirty_pages,
                    )
                } else {
                    bus.find_dirty_gpu_pages(&entry.page_stamps, &mut dirty_pages)
                };
                if found_ok {
                    if !dirty_pages.is_empty() && !entry.hot_pages.is_empty() {
                        dirty_pages.retain(|p| !entry.is_hot_page(*p));
                    }
                    if dirty_pages.is_empty() {
                        if need_host_cached && !entry.host_cached {
                            let upload_bytes = if let Some(ref arc) = entry.bytes {
                                Arc::clone(arc)
                            } else {
                                let mut b = vec![0u8; entry.byte_len];
                                bus.read_gpu(base, &mut b)?;
                                Arc::new(b)
                            };
                            entry.host_cached = true;
                            self.pending_updates.push(ResidentSsboUpdate::Upload {
                                content_id: entry.content_id,
                                bytes: upload_bytes,
                                host_cached: true,
                            });
                        }
                        if let Some(epoch) = cur_epoch {
                            entry.write_epoch = epoch;
                        }
                        entry.region_epochs = pre_regions;
                        if entry.armed_invalidation_epoch.is_some() {
                            entry.armed_invalidation_epoch = cur_armed;
                        }
                        entry.last_used = seq;
                        self.hits = self.hits.saturating_add(1);
                        if let Some(p) = perf {
                            p.ssbo_ro_hits.fetch_add(1, Ordering::Relaxed);
                        }
                        let need_hot = !entry.hot_pages.is_empty();
                        let mut out_sb = entry.to_ssbo_bytes(rel_off, avail_len);
                        let out_cap = entry.cap_hit;
                        self.scratch_dirty_pages = dirty_pages;
                        if need_hot {
                            drop(out_sb);
                            self.refresh_hot_pages_if_needed(entry_base, dirty_surfaces, bus);
                            if let Some(e) = self.entries.get(&entry_base) {
                                out_sb = e.to_ssbo_bytes(rel_off, avail_len);
                            } else {
                                return Err(GpuExecError::InvalidSurface(
                                    "ssbo_hot_refresh_missing",
                                ));
                            }
                        }
                        return Ok((out_sb, out_cap));
                    }
                    // Incremental dirty-page refresh: when up to half the pages in a large
                    // SSBO window changed, re-arm and re-read ONLY those 4 KiB pages instead of
                    // copying, write-protecting, and reallocating the full 16 MiB range.
                    if dirty_pages.len().saturating_mul(2) <= entry.page_stamps.len() {
                        if entry.phys_runs_by_pa.is_empty() {
                            let mut phys_runs = std::mem::take(&mut self.scratch_phys_runs);
                            phys_runs.clear();
                            if bus
                                .resolve_gpu_physical_ranges(base, len, &mut phys_runs)
                                .is_ok()
                                && !phys_runs.is_empty()
                            {
                                let mut va_off: u64 = 0;
                                entry.phys_runs_by_pa.reserve(phys_runs.len());
                                for &(paddr, run_len) in &phys_runs {
                                    entry.phys_runs_by_pa.push((paddr, run_len, va_off));
                                    va_off = va_off.saturating_add(run_len);
                                }
                                entry.phys_runs_by_pa.sort_unstable_by_key(|&(pa, _, _)| pa);
                            }
                            self.scratch_phys_runs = phys_runs;
                        }
                        if !entry.phys_runs_by_pa.is_empty() {
                            let mut spans = std::mem::take(&mut self.scratch_spans);
                            spans.clear();
                            let mut promote_pages: Vec<(PageIndex, usize, usize)> = Vec::new();
                            let allow_hot = self.hot_page_cooldown_enabled;
                            let mut hot_count = entry.hot_pages.len();
                            for &page in &dirty_pages {
                                let pg_start = page.get().wrapping_shl(12);
                                let pg_end = pg_start.saturating_add(0x1000);
                                let mut ri =
                                    entry.phys_runs_by_pa.partition_point(|&(pa, rlen, _)| {
                                        pa.saturating_add(rlen) <= pg_start
                                    });
                                let first_span_idx = spans.len();
                                while let Some(&(pa, rlen, va_base)) = entry.phys_runs_by_pa.get(ri)
                                {
                                    if pa >= pg_end {
                                        break;
                                    }
                                    let ov_start = pa.max(pg_start);
                                    let ov_end = pa.saturating_add(rlen).min(pg_end);
                                    if ov_start < ov_end
                                        && let (Ok(s), Ok(e)) = (
                                            usize::try_from(
                                                va_base.saturating_add(ov_start.saturating_sub(pa)),
                                            ),
                                            usize::try_from(
                                                va_base.saturating_add(ov_end.saturating_sub(pa)),
                                            ),
                                        )
                                    {
                                        spans.push((s, e));
                                    }
                                    ri = ri.saturating_add(1);
                                }
                                if allow_hot {
                                    let strike = entry.rearm_strikes.entry(page).or_insert(0);
                                    *strike = strike.saturating_add(1);
                                    if *strike >= SSBO_HOT_PAGE_STRIKE_THRESHOLD
                                        && hot_count < SSBO_MAX_HOT_PAGES_PER_ENTRY
                                        && spans.len() == first_span_idx.saturating_add(1)
                                        && let Some(&(s, e)) = spans.get(first_span_idx)
                                        && e > s
                                        && e.saturating_sub(s) <= 4096
                                    {
                                        spans.pop();
                                        promote_pages.push((page, s, e));
                                        hot_count = hot_count.saturating_add(1);
                                    }
                                }
                            }
                            if spans.len() > 1 {
                                spans.sort_unstable();
                                let mut write_idx = 0usize;
                                for read_idx in 1..spans.len() {
                                    if let (Some(&(s, e)), Some(&(_, cur_end))) =
                                        (spans.get(read_idx), spans.get(write_idx))
                                    {
                                        if s <= cur_end {
                                            if let Some(slot) = spans.get_mut(write_idx) {
                                                slot.1 = cur_end.max(e);
                                            }
                                        } else {
                                            write_idx = write_idx.saturating_add(1);
                                            if let Some(slot) = spans.get_mut(write_idx) {
                                                *slot = (s, e);
                                            }
                                        }
                                    }
                                }
                                spans.truncate(write_idx.saturating_add(1));
                            }
                            if !spans.is_empty() || !promote_pages.is_empty() {
                                let mut ok = true;
                                let pre_arm_armed = bus.armed_invalidation_epoch();
                                let mut new_stamps = std::mem::take(&mut self.scratch_new_stamps);
                                new_stamps.clear();
                                for &(s, e) in &spans {
                                    let span_va =
                                        GpuVAddr::new(entry_base.saturating_add(s as u64));
                                    let span_len = ByteLen::new(e.saturating_sub(s) as u64);
                                    if let Ok(Some(st)) = bus.arm_ro_gpu_range(span_va, span_len) {
                                        new_stamps.extend_from_slice(&st);
                                    } else {
                                        ok = false;
                                        break;
                                    }
                                }
                                // Snapshot region epochs AFTER arming RO and BEFORE reading guest
                                // bytes (`[D3]`) so any concurrent write invalidates the cache.
                                let pre_patch_regions = if ok {
                                    if pre_regions.is_empty() {
                                        RegionEpochs::capture(bus, &entry.page_stamps)
                                    } else {
                                        let mut r = pre_regions.clone();
                                        if r.refresh_in_place(bus) {
                                            r
                                        } else {
                                            RegionEpochs::None
                                        }
                                    }
                                } else {
                                    RegionEpochs::None
                                };
                                let mut patches: Vec<(u64, Vec<u8>)> = Vec::with_capacity(
                                    spans.len().saturating_add(promote_pages.len()),
                                );
                                if ok {
                                    let need_host_buf = !entry.host_cached && need_host_cached;
                                    if let Some(ref mut arc) = entry.bytes
                                        && (need_host_buf || Arc::strong_count(arc) == 1)
                                    {
                                        let buf = Arc::make_mut(arc);
                                        for &(s, e) in &spans {
                                            let span_va =
                                                GpuVAddr::new(entry_base.saturating_add(s as u64));
                                            if let Some(slice) = buf.get_mut(s..e) {
                                                if bus.read_gpu(span_va, slice).is_err() {
                                                    ok = false;
                                                    break;
                                                }
                                                patches.push((s as u64, slice.to_vec()));
                                            }
                                        }
                                    } else {
                                        for &(s, e) in &spans {
                                            let span_va =
                                                GpuVAddr::new(entry_base.saturating_add(s as u64));
                                            let mut patch_buf = vec![0u8; e.saturating_sub(s)];
                                            if bus.read_gpu(span_va, &mut patch_buf).is_err() {
                                                ok = false;
                                                break;
                                            }
                                            patches.push((s as u64, patch_buf));
                                        }
                                    }
                                    if ok && !promote_pages.is_empty() {
                                        let mut host_buf = entry
                                            .bytes
                                            .as_mut()
                                            .filter(|arc| {
                                                need_host_buf || Arc::strong_count(arc) == 1
                                            })
                                            .map(Arc::make_mut);
                                        for (pg, s, e) in promote_pages {
                                            let span_va =
                                                GpuVAddr::new(entry_base.saturating_add(s as u64));
                                            let len_u = e.saturating_sub(s);
                                            let mut buf = vec![0u8; len_u];
                                            if bus.read_gpu(span_va, &mut buf).is_err() {
                                                ok = false;
                                                break;
                                            }
                                            if let Some(ref mut hb) = host_buf
                                                && let Some(dst) = hb.get_mut(s..e)
                                            {
                                                dst.copy_from_slice(&buf);
                                            }
                                            patches.push((s as u64, buf.clone()));
                                            SsboContentEntry::insert_hot_page_sorted(
                                                &mut entry.hot_pages,
                                                &mut entry.hot_page_stamps,
                                                SsboHotPage {
                                                    page: pg,
                                                    va_off: s,
                                                    len: len_u,
                                                    shadow: buf.into_boxed_slice(),
                                                    clean_submits: 0,
                                                },
                                            );
                                        }
                                        if ok {
                                            let _ = capture_hot_page_region_epochs(
                                                &entry.hot_pages,
                                                bus,
                                                &mut entry.hot_region_epochs,
                                            );
                                            let mut ignored = Vec::new();
                                            let _ = bus.refresh_dirty_gpu_page_epochs(
                                                &mut entry.hot_page_stamps,
                                                &mut ignored,
                                            );
                                            if let Some(g) = bus.global_write_epoch() {
                                                entry.hot_global_write_epoch = g;
                                            }
                                            entry.hot_checked_submit_seq = self.submit_seq;
                                        }
                                    }
                                }
                                if ok {
                                    for &(pg, ep) in &new_stamps {
                                        if let Ok(idx) =
                                            entry.page_stamps.binary_search_by_key(&pg, |&(p, _)| p)
                                            && let Some(slot) = entry.page_stamps.get_mut(idx)
                                        {
                                            *slot = (pg, ep);
                                        }
                                    }
                                    entry.region_epochs = pre_patch_regions;
                                    if entry.armed_invalidation_epoch.is_some() {
                                        entry.armed_invalidation_epoch = pre_arm_armed;
                                    }
                                    if entry.region_epochs.is_empty()
                                        && let Some(ep) = bus
                                            .region_write_epoch_for_gpu_range(base, len)
                                            .or_else(|| bus.global_write_epoch())
                                    {
                                        entry.write_epoch = ep;
                                    }
                                    if need_host_cached && !entry.host_cached {
                                        let upload_bytes = if let Some(ref arc) = entry.bytes {
                                            Arc::clone(arc)
                                        } else {
                                            let mut b = vec![0u8; entry.byte_len];
                                            bus.read_gpu(base, &mut b)?;
                                            Arc::new(b)
                                        };
                                        entry.host_cached = true;
                                        self.pending_updates.push(ResidentSsboUpdate::Upload {
                                            content_id: entry.content_id,
                                            bytes: upload_bytes,
                                            host_cached: true,
                                        });
                                    } else if !patches.is_empty() {
                                        self.pending_updates.push(ResidentSsboUpdate::Patch {
                                            content_id: entry.content_id,
                                            patches,
                                        });
                                    }
                                    entry.last_used = seq;
                                    self.hits = self.hits.saturating_add(1);
                                    if let Some(p) = perf {
                                        p.ssbo_ro_hits.fetch_add(1, Ordering::Relaxed);
                                    }
                                    let need_hot = !entry.hot_pages.is_empty();
                                    let mut out_sb = entry.to_ssbo_bytes(rel_off, avail_len);
                                    let out_cap = entry.cap_hit;
                                    self.scratch_new_stamps = new_stamps;
                                    self.scratch_spans = spans;
                                    self.scratch_dirty_pages = dirty_pages;
                                    if need_hot {
                                        drop(out_sb);
                                        self.refresh_hot_pages_if_needed(
                                            entry_base,
                                            dirty_surfaces,
                                            bus,
                                        );
                                        if let Some(e) = self.entries.get(&entry_base) {
                                            out_sb = e.to_ssbo_bytes(rel_off, avail_len);
                                        } else {
                                            return Err(GpuExecError::InvalidSurface(
                                                "ssbo_hot_refresh_missing",
                                            ));
                                        }
                                    }
                                    return Ok((out_sb, out_cap));
                                }
                                self.scratch_new_stamps = new_stamps;
                            }
                            self.scratch_spans = spans;
                        }
                    } else if let Some(pre_bulk_armed) = Some(bus.armed_invalidation_epoch())
                        && let Ok(Some(new_stamps)) = bus.arm_ro_gpu_range(base, len)
                    {
                        // Bulk dirty (>50% of pages modified): refresh in-place into the existing
                        // `content_id` (`VkBuffer`) via `Patch` instead of evicting and reallocating
                        // a new `DEVICE_LOCAL` buffer (`vkAllocateMemory` + `vkFreeMemory` stall).
                        // Read region epochs after arming and BEFORE `bus.read_gpu` (`[D3]`).
                        let pre_bulk_regions = RegionEpochs::capture(bus, &new_stamps);
                        let full_len = entry.byte_len;
                        let mut full_buf = vec![0u8; full_len];
                        if bus.read_gpu(base, &mut full_buf).is_ok() {
                            entry.clear_hot_pages();
                            entry.page_stamps = new_stamps;
                            entry.region_epochs = pre_bulk_regions;
                            entry.armed_invalidation_epoch = pre_bulk_armed;
                            if entry.region_epochs.is_empty()
                                && let Some(ep) = bus
                                    .region_write_epoch_for_gpu_range(base, len)
                                    .or_else(|| bus.global_write_epoch())
                            {
                                entry.write_epoch = ep;
                            }
                            let need_upgrade = need_host_cached && !entry.host_cached;
                            if need_upgrade {
                                entry.host_cached = true;
                                let arc = Arc::new(full_buf);
                                if retain_host_bytes {
                                    entry.bytes = Some(Arc::clone(&arc));
                                }
                                self.pending_updates.push(ResidentSsboUpdate::Upload {
                                    content_id: entry.content_id,
                                    bytes: arc,
                                    host_cached: true,
                                });
                            } else {
                                if retain_host_bytes && !entry.host_cached {
                                    entry.bytes = Some(Arc::new(full_buf.clone()));
                                }
                                self.pending_updates.push(ResidentSsboUpdate::Patch {
                                    content_id: entry.content_id,
                                    patches: vec![(0, full_buf)],
                                });
                            }
                            entry.last_used = seq;
                            self.hits = self.hits.saturating_add(1);
                            if let Some(p) = perf {
                                p.ssbo_ro_hits.fetch_add(1, Ordering::Relaxed);
                            }
                            let out_sb = entry.to_ssbo_bytes(rel_off, avail_len);
                            let out_cap = entry.cap_hit;
                            self.scratch_dirty_pages = dirty_pages;
                            return Ok((out_sb, out_cap));
                        }
                    }
                } else if bus.validate_gpu_page_epochs_for_range(base, len, &entry.page_stamps) {
                    if need_host_cached && !entry.host_cached {
                        let upload_bytes = if let Some(ref arc) = entry.bytes {
                            Arc::clone(arc)
                        } else {
                            let mut b = vec![0u8; entry.byte_len];
                            bus.read_gpu(base, &mut b)?;
                            Arc::new(b)
                        };
                        entry.host_cached = true;
                        self.pending_updates.push(ResidentSsboUpdate::Upload {
                            content_id: entry.content_id,
                            bytes: upload_bytes,
                            host_cached: true,
                        });
                    }
                    if let Some(epoch) = cur_epoch {
                        entry.write_epoch = epoch;
                    }
                    entry.region_epochs = pre_regions;
                    if entry.armed_invalidation_epoch.is_some() {
                        entry.armed_invalidation_epoch = cur_armed;
                    }
                    entry.last_used = seq;
                    self.hits = self.hits.saturating_add(1);
                    if let Some(p) = perf {
                        p.ssbo_ro_hits.fetch_add(1, Ordering::Relaxed);
                    }
                    let out_sb = entry.to_ssbo_bytes(rel_off, avail_len);
                    let out_cap = entry.cap_hit;
                    self.scratch_dirty_pages = dirty_pages;
                    return Ok((out_sb, out_cap));
                }
                self.scratch_dirty_pages = dirty_pages;
            }
        }
        self.misses = self.misses.saturating_add(1);
        if let Some(p) = perf {
            p.ssbo_ro_misses.fetch_add(1, Ordering::Relaxed);
        }
        // Align the cached window base downward (up to 4 MiB, bounded so at least half the 16 MiB
        // window remains past `aligned_base`) so dynamic ring/pool offsets in any order share one
        // backing `VkBuffer` and incremental 4 KiB page tracker instead of cloning 16 MiB windows.
        let probe_base = probe_ssbo_aligned_start(
            aligned_base,
            min_aligned,
            min_offset_align,
            dirty_surfaces,
            bus,
        );
        let prefix_u64 = aligned_base.saturating_sub(probe_base);
        let probe_min_bytes = min_bytes.saturating_add(prefix_u64);
        let base = GpuVAddr::new(probe_base);
        // Discover the mapped extent without copying guest bytes when the bus exposes GMMU ranges,
        // then snapshot epochs/stamps before the single `bus.read_gpu` (`[D3]`).
        let (len_u64, cap_hit, fallback_bytes) = if let Some((len_u64, cap_hit)) =
            probe_contiguous_mapped_len(probe_base, probe_min_bytes, dirty_surfaces, bus)?
        {
            (len_u64, cap_hit, None)
        } else {
            let (probed, cap_hit) =
                probe_contiguous_mapped_ssbo_fallback(probe_base, probe_min_bytes, bus)?;
            let len_u64 = u64::try_from(probed.len())
                .map_err(|_| GpuExecError::InvalidSurface("maxwell3d_ssbo_size_overflow"))?;
            (len_u64, cap_hit, Some(probed))
        };
        let len = ByteLen::new(len_u64);
        let pre_epoch = bus
            .region_write_epoch_for_gpu_range(base, len)
            .or_else(|| bus.global_write_epoch());
        let (pre_gen, pre_host_epoch) = if cap_hit {
            effective_mapping_epochs(bus)
        } else {
            (bus.gmmu_mapping_generation(), bus.host_mapping_epoch())
        };
        let pre_armed = bus.armed_invalidation_epoch();
        let stamps = match bus.arm_ro_gpu_range(base, len) {
            Ok(stamps) => stamps,
            Err(GpuExecError::UnmappedGpuVa { .. }) => None,
            Err(err) => return Err(err),
        };
        let pre_region_epochs = stamps
            .as_deref()
            .map_or(RegionEpochs::None, |st| RegionEpochs::capture(bus, st));
        let total_usize = usize::try_from(len_u64)
            .map_err(|_| GpuExecError::InvalidSurface("maxwell3d_ssbo_size_overflow"))?;
        let rel_off = usize::try_from(prefix_u64)
            .map_err(|_| GpuExecError::InvalidSurface("maxwell3d_ssbo_size_overflow"))?;
        let avail_len = total_usize.saturating_sub(rel_off);
        let (Some(write_epoch), Some(gmmu_mapping_gen), Some(page_stamps)) =
            (pre_epoch, pre_gen, stamps)
        else {
            if let Some(prev) = self.entries.remove(&probe_base) {
                self.total_bytes = self
                    .total_bytes
                    .saturating_sub(u64::try_from(prev.byte_len).unwrap_or(u64::MAX));
                self.pending_updates.push(ResidentSsboUpdate::Evict {
                    content_id: prev.content_id,
                });
            }
            let buf = if let Some(b) = fallback_bytes {
                b
            } else {
                let mut b = vec![0u8; total_usize];
                bus.read_gpu(base, &mut b)?;
                b
            };
            return Ok((
                SsboBytes::shared_subrange(Arc::new(buf), rel_off, avail_len, 0),
                cap_hit,
            ));
        };
        let mut kept = match fallback_bytes {
            Some(b) => b,
            None => vec![0u8; total_usize],
        };
        bus.read_gpu(base, &mut kept)?;
        self.sync_landed_ssbos(bus);
        let byte_len = kept.len();
        let bytes: Arc<Vec<u8>> = Arc::new(kept);
        if let Some(prev) = self.entries.remove(&probe_base) {
            self.total_bytes = self
                .total_bytes
                .saturating_sub(u64::try_from(prev.byte_len).unwrap_or(u64::MAX));
            self.pending_updates.push(ResidentSsboUpdate::Evict {
                content_id: prev.content_id,
            });
        }
        for victim in collect_lru(
            self.budget,
            self.total_bytes,
            len_u64,
            self.entries
                .iter()
                .filter(|(_, e)| !e.gpu_dirty)
                .map(|(k, e)| {
                    (
                        *k,
                        e.last_used,
                        u64::try_from(e.byte_len).unwrap_or(u64::MAX),
                    )
                }),
        ) {
            if let Some(removed) = self.entries.remove(&victim) {
                self.total_bytes = self
                    .total_bytes
                    .saturating_sub(u64::try_from(removed.byte_len).unwrap_or(u64::MAX));
                self.pending_updates.push(ResidentSsboUpdate::Evict {
                    content_id: removed.content_id,
                });
            }
        }
        self.next_content_id = self.next_content_id.wrapping_add(1).max(1);
        if self.next_content_id == crate::maxwell_3d::NULL_SSBO_CONTENT_ID {
            self.next_content_id = 1;
        }
        let content_id = self.next_content_id;
        self.total_bytes = self.total_bytes.saturating_add(len_u64);
        let out_sb = if retain_host_bytes {
            SsboBytes::shared_subrange(Arc::clone(&bytes), rel_off, avail_len, content_id)
        } else {
            SsboBytes::resident_only(rel_off, avail_len, content_id)
        };
        let entry_bytes = retain_host_bytes.then(|| Arc::clone(&bytes));
        self.pending_updates.push(ResidentSsboUpdate::Upload {
            content_id,
            bytes,
            host_cached: need_host_cached,
        });
        self.entries.insert(
            probe_base,
            SsboContentEntry {
                byte_len,
                bytes: entry_bytes,
                cap_hit,
                content_id,
                host_cached: need_host_cached,
                gpu_dirty: false,
                write_epoch,
                gmmu_mapping_gen,
                host_mapping_epoch: pre_host_epoch,
                region_epochs: pre_region_epochs,
                armed_invalidation_epoch: pre_armed,
                page_stamps,
                phys_runs_by_pa: Vec::new(),
                rearm_strikes: FxHashMap::default(),
                hot_pages: Vec::new(),
                hot_page_stamps: Vec::new(),
                hot_region_epochs: Vec::new(),
                hot_global_write_epoch: 0,
                hot_checked_submit_seq: 0,
                last_used: seq,
            },
        );
        Ok((out_sb, cap_hit))
    }
}

/// Returns `true` if `tail_va` (immediately after a non-cap-hit SSBO window) is now mapped and
/// clean (not overlapping a dirty resident surface), meaning a newly mapped buffer extended the
/// contiguous mapped span past the previously cached end.
fn ssbo_tail_extended(
    tail_va: u64,
    dirty_surfaces: Option<&DirtySurfaceIndex>,
    bus: &dyn GpuMemoryBus,
) -> bool {
    if tail_va == 0 {
        return false;
    }
    let mut tmp = Vec::new();
    match bus.resolve_gpu_physical_ranges(GpuVAddr::new(tail_va), ByteLen::new(4), &mut tmp) {
        Ok(()) if !tmp.is_empty() => {
            !dirty_surfaces.is_some_and(|d| d.count() > 0 && d.overlaps(&tmp))
        }
        _ => false,
    }
}

/// Finds a coarse-aligned mapped start VA `<= aligned_base` (up to 4 MiB below, bounded so at
/// least half of `MAX_SSBO_BIND_RANGE` remains past `aligned_base`) whose prefix
/// `[probe_base..aligned_base)` is contiguously mapped and free of dirty resident surfaces.
fn probe_ssbo_aligned_start(
    aligned_base: u64,
    min_aligned: u64,
    min_offset_align: u64,
    dirty_surfaces: Option<&DirtySurfaceIndex>,
    bus: &dyn GpuMemoryBus,
) -> u64 {
    const SSBO_CACHE_ALIGN_DOWN: u64 = 4 * 1024 * 1024;
    let align = min_offset_align.max(16);
    if aligned_base == 0 || min_aligned >= MAX_SSBO_BIND_RANGE / 2 {
        return aligned_base;
    }
    let max_prefix = (MAX_SSBO_BIND_RANGE / 2).min(MAX_SSBO_BIND_RANGE.saturating_sub(min_aligned));
    let min_floor = aligned_base.saturating_sub(max_prefix);
    let floor_base = (aligned_base & !(SSBO_CACHE_ALIGN_DOWN - 1)).max(min_floor);
    // Keep `aligned_base - floor_base` aligned to `align`.
    let floor_base = aligned_base.saturating_sub(
        aligned_base
            .saturating_sub(floor_base)
            .checked_div(align)
            .unwrap_or(0)
            .saturating_mul(align),
    );
    if floor_base >= aligned_base {
        return aligned_base;
    }
    let mut tmp = Vec::new();
    let is_clean_mapped = |start: u64, tmp: &mut Vec<(u64, u64)>| -> Option<bool> {
        let span = aligned_base.saturating_sub(start);
        if span == 0 {
            return Some(true);
        }
        tmp.clear();
        match bus.resolve_gpu_physical_ranges(GpuVAddr::new(start), ByteLen::new(span), tmp) {
            Ok(()) if tmp.is_empty() => None, // Bus does not expose GMMU physical ranges.
            Ok(()) => {
                let dirty = dirty_surfaces.is_some_and(|d| d.count() > 0 && d.overlaps(tmp));
                Some(!dirty)
            }
            Err(_) => Some(false),
        }
    };
    match is_clean_mapped(floor_base, &mut tmp) {
        None => return aligned_base,
        Some(true) => return floor_base,
        Some(false) => {}
    }
    let step_align = align.max(0x1000);
    let mut bad = floor_base;
    let mut good = aligned_base;
    while good.saturating_sub(bad) > step_align {
        let mid_raw = bad.saturating_add(good.saturating_sub(bad) >> 1);
        let delta = aligned_base.saturating_sub(mid_raw);
        let delta_aligned = delta
            .checked_div(step_align)
            .unwrap_or(0)
            .saturating_mul(step_align);
        let mid = aligned_base.saturating_sub(delta_aligned);
        if mid <= bad || mid >= good {
            break;
        }
        match is_clean_mapped(mid, &mut tmp) {
            Some(true) => good = mid,
            _ => bad = mid,
        }
    }
    good
}

/// Discovers the contiguous mapped SSBO span `[aligned_base, aligned_base + lo)` using only GMMU
/// physical-range lookups (zero RAM reads, zero dirty-surface landings). Returns `Ok(None)` when
/// `bus` does not implement `resolve_gpu_physical_ranges` (standalone/unit-test buses).
fn probe_contiguous_mapped_len(
    aligned_base: u64,
    min_bytes: u64,
    dirty_surfaces: Option<&DirtySurfaceIndex>,
    bus: &dyn GpuMemoryBus,
) -> Result<Option<(u64, bool)>, GpuExecError> {
    if min_bytes > MAX_SSBO_BIND_RANGE {
        return Err(GpuExecError::UnsupportedOp {
            op: "maxwell3d_ssbo_exceeds_16mib_cap",
        });
    }
    if aligned_base == 0 || min_bytes == 0 {
        return Err(GpuExecError::UnmappedGpuVa {
            gpu_va: GpuVAddr::new(aligned_base),
            len: ByteLen::new(min_bytes.max(4)),
        });
    }
    let min_aligned = (min_bytes.saturating_add(3)) & !3;
    let mut tmp = Vec::new();
    bus.resolve_gpu_physical_ranges(
        GpuVAddr::new(aligned_base),
        ByteLen::new(min_aligned),
        &mut tmp,
    )?;
    if tmp.is_empty() {
        return Ok(None);
    }

    let mut lo = min_aligned;
    let mut step = 4096u64.max(min_aligned);
    let mut hi_unmapped: Option<u64> = None;
    while lo < MAX_SSBO_BIND_RANGE {
        let candidate = lo.saturating_add(step).min(MAX_SSBO_BIND_RANGE) & !3;
        if candidate <= lo {
            break;
        }
        tmp.clear();
        let mapped = aligned_base.checked_add(lo).is_some_and(|va| {
            bus.resolve_gpu_physical_ranges(
                GpuVAddr::new(va),
                ByteLen::new(candidate.saturating_sub(lo)),
                &mut tmp,
            )
            .is_ok()
                && !tmp.is_empty()
        });
        if mapped {
            lo = candidate;
            step = step.saturating_mul(2);
            continue;
        }
        hi_unmapped = Some(candidate);
        break;
    }

    if let Some(mut hi) = hi_unmapped {
        while hi.saturating_sub(lo) > 4 {
            let mid = lo.saturating_add(hi.saturating_sub(lo) >> 1) & !3;
            if mid <= lo {
                break;
            }
            tmp.clear();
            let mapped = aligned_base.checked_add(lo).is_some_and(|va| {
                bus.resolve_gpu_physical_ranges(
                    GpuVAddr::new(va),
                    ByteLen::new(mid.saturating_sub(lo)),
                    &mut tmp,
                )
                .is_ok()
                    && !tmp.is_empty()
            });
            if mapped {
                lo = mid;
            } else {
                hi = mid;
            }
        }
    }

    let mut cap_hit = lo == MAX_SSBO_BIND_RANGE
        && aligned_base
            .checked_add(MAX_SSBO_BIND_RANGE)
            .is_some_and(|beyond| {
                tmp.clear();
                bus.resolve_gpu_physical_ranges(GpuVAddr::new(beyond), ByteLen::new(4), &mut tmp)
                    .is_ok()
                    && !tmp.is_empty()
            });

    // Stop the speculative greedy tail `[min_aligned..lo)` before any dirty resident surface so
    // probing a buffer inside a shared GPU heap never forces unrelated dirty RTs to land to RAM.
    if lo > min_aligned
        && let Some(dirty) = dirty_surfaces
        && dirty.count() > 0
        && let Some(tail_va) = aligned_base.checked_add(min_aligned)
    {
        tmp.clear();
        if bus
            .resolve_gpu_physical_ranges(
                GpuVAddr::new(tail_va),
                ByteLen::new(lo.saturating_sub(min_aligned)),
                &mut tmp,
            )
            .is_ok()
            && dirty.overlaps(&tmp)
        {
            let mut safe_lo = min_aligned;
            let mut dirty_hi = lo;
            while dirty_hi.saturating_sub(safe_lo) > 4096 {
                let mid = safe_lo.saturating_add(dirty_hi.saturating_sub(safe_lo) >> 1) & !0xFFF;
                if mid <= safe_lo {
                    break;
                }
                tmp.clear();
                let tail_overlaps = bus
                    .resolve_gpu_physical_ranges(
                        GpuVAddr::new(tail_va),
                        ByteLen::new(mid.saturating_sub(min_aligned)),
                        &mut tmp,
                    )
                    .is_ok()
                    && dirty.overlaps(&tmp);
                if tail_overlaps {
                    dirty_hi = mid;
                } else {
                    safe_lo = mid;
                }
            }
            lo = safe_lo;
            // Stopped at a dirty resident surface boundary rather than the 16 MiB cap.
            cap_hit = false;
        }
    }

    Ok(Some((lo, cap_hit)))
}

#[cfg(test)]
fn probe_contiguous_mapped_ssbo(
    aligned_base: u64,
    min_bytes: u64,
    bus: &mut dyn GpuMemoryBus,
) -> Result<(Vec<u8>, bool), GpuExecError> {
    probe_contiguous_mapped_ssbo_with_dirty(aligned_base, min_bytes, None, bus)
}

fn probe_contiguous_mapped_ssbo_with_dirty(
    aligned_base: u64,
    min_bytes: u64,
    dirty_surfaces: Option<&DirtySurfaceIndex>,
    bus: &mut dyn GpuMemoryBus,
) -> Result<(Vec<u8>, bool), GpuExecError> {
    if let Some((lo, cap_hit)) =
        probe_contiguous_mapped_len(aligned_base, min_bytes, dirty_surfaces, bus)?
    {
        let total_usize = usize::try_from(lo)
            .map_err(|_| GpuExecError::InvalidSurface("maxwell3d_ssbo_size_overflow"))?;
        let mut full = vec![0u8; total_usize];
        bus.read_gpu(GpuVAddr::new(aligned_base), &mut full)?;
        return Ok((full, cap_hit));
    }
    probe_contiguous_mapped_ssbo_fallback(aligned_base, min_bytes, bus)
}

fn probe_contiguous_mapped_ssbo_fallback(
    aligned_base: u64,
    min_bytes: u64,
    bus: &mut dyn GpuMemoryBus,
) -> Result<(Vec<u8>, bool), GpuExecError> {
    if min_bytes > MAX_SSBO_BIND_RANGE {
        return Err(GpuExecError::UnsupportedOp {
            op: "maxwell3d_ssbo_exceeds_16mib_cap",
        });
    }
    if aligned_base == 0 || min_bytes == 0 {
        return Err(GpuExecError::UnmappedGpuVa {
            gpu_va: GpuVAddr::new(aligned_base),
            len: ByteLen::new(min_bytes.max(4)),
        });
    }
    let min_aligned = (min_bytes.saturating_add(3)) & !3;
    let min_usize = usize::try_from(min_aligned)
        .map_err(|_| GpuExecError::InvalidSurface("maxwell3d_ssbo_size_overflow"))?;
    let mut initial = vec![0u8; min_usize];
    bus.read_gpu(GpuVAddr::new(aligned_base), &mut initial)?;

    // Expand exponentially to discover the contiguous mapped region (4-byte granularity).
    let mut lo = min_aligned;
    let mut step = 4096u64.max(min_aligned);
    let mut hi_unmapped: Option<u64> = None;
    let mut probe = [0u8; 4];
    while lo < MAX_SSBO_BIND_RANGE {
        let candidate = lo.saturating_add(step).min(MAX_SSBO_BIND_RANGE) & !3;
        if candidate <= lo {
            break;
        }
        let Some(check_va) = aligned_base.checked_add(candidate.saturating_sub(4)) else {
            hi_unmapped = Some(candidate);
            break;
        };
        if bus.read_gpu(GpuVAddr::new(check_va), &mut probe).is_ok() {
            // Confirm full contiguous span before advancing `lo`.
            let span_len = usize::try_from(candidate.saturating_sub(lo)).unwrap_or(0);
            let mut span = vec![0u8; span_len];
            if aligned_base
                .checked_add(lo)
                .is_some_and(|va| bus.read_gpu(GpuVAddr::new(va), &mut span).is_ok())
            {
                lo = candidate;
                step = step.saturating_mul(2);
                continue;
            }
        }
        hi_unmapped = Some(candidate);
        break;
    }

    if let Some(mut hi) = hi_unmapped {
        while hi.saturating_sub(lo) > 4 {
            let mid = lo.saturating_add(hi.saturating_sub(lo) >> 1) & !3;
            if mid <= lo {
                break;
            }
            let span_len = usize::try_from(mid.saturating_sub(lo)).unwrap_or(0);
            let mut span = vec![0u8; span_len];
            if aligned_base
                .checked_add(lo)
                .is_some_and(|va| bus.read_gpu(GpuVAddr::new(va), &mut span).is_ok())
            {
                lo = mid;
            } else {
                hi = mid;
            }
        }
    }

    let cap_hit = lo == MAX_SSBO_BIND_RANGE
        && aligned_base
            .checked_add(MAX_SSBO_BIND_RANGE)
            .is_some_and(|beyond| bus.read_gpu(GpuVAddr::new(beyond), &mut probe).is_ok());

    if lo == min_aligned {
        return Ok((initial, cap_hit));
    }
    let total_usize = usize::try_from(lo)
        .map_err(|_| GpuExecError::InvalidSurface("maxwell3d_ssbo_size_overflow"))?;
    let mut full = vec![0u8; total_usize];
    bus.read_gpu(GpuVAddr::new(aligned_base), &mut full)?;
    Ok((full, cap_hit))
}

/// Guest bytes bound to one SSBO. Shared, so a cached read-only range reaches the worker without a
/// copy per draw; `content_id` (non-zero only for [`SsboContentCache`] entries) names that content
/// for the worker's resident buffers. Trimming lowers `len` and never touches the shared bytes.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct SsboBytes {
    data: Arc<Vec<u8>>,
    pub(crate) offset: usize,
    len: usize,
    pub(crate) content_id: u64,
}

impl SsboBytes {
    pub(crate) fn shared(data: Arc<Vec<u8>>, content_id: u64) -> Self {
        Self {
            len: data.len(),
            offset: 0,
            data,
            content_id,
        }
    }

    pub(crate) fn shared_subrange(
        data: Arc<Vec<u8>>,
        offset: usize,
        len: usize,
        content_id: u64,
    ) -> Self {
        let clamped_off = offset.min(data.len());
        let clamped_len = len.min(data.len().saturating_sub(clamped_off));
        Self {
            data,
            offset: clamped_off,
            len: clamped_len,
            content_id,
        }
    }

    pub(crate) fn resident_only(offset: usize, len: usize, content_id: u64) -> Self {
        static EMPTY_VEC: std::sync::OnceLock<Arc<Vec<u8>>> = std::sync::OnceLock::new();
        Self {
            data: Arc::clone(EMPTY_VEC.get_or_init(|| Arc::new(Vec::new()))),
            offset,
            len,
            content_id,
        }
    }

    pub(crate) fn len(&self) -> usize {
        self.len
    }

    pub(crate) fn truncate(&mut self, len: usize) {
        self.len = self.len.min(len);
    }
}

impl From<Vec<u8>> for SsboBytes {
    fn from(bytes: Vec<u8>) -> Self {
        Self::shared(Arc::new(bytes), 0)
    }
}

impl std::ops::Deref for SsboBytes {
    type Target = [u8];
    fn deref(&self) -> &[u8] {
        self.data
            .get(self.offset..self.offset.saturating_add(self.len))
            .unwrap_or(&[])
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct SsboWritebackEntry {
    pub(crate) binding: u32,
    pub(crate) guest_va: GpuVAddr,
    pub(crate) sub_offset: usize,
    pub(crate) upload_logical: Vec<u8>,
}

#[derive(Default)]
pub(crate) struct StageSsboAcc {
    pub(crate) slices: Vec<(ShaderStage, u32, SsboBytes)>,
    pub(crate) writebacks: Vec<SsboWritebackEntry>,
    pub(crate) ranges: Vec<(viberden_gpu_core::GpuVAddrRange, bool)>,
    /// Minimum required guest end VA (`aligned_base + min_aligned`) per slice for safe greedy-tail
    /// trimming on large contiguous NVN buffer heaps.
    pub(crate) min_ends: Vec<u64>,
    /// Optional per-slice proven writable GPU VA interval `(guest_va, end_va)` (parallel to `ranges`).
    pub(crate) dirty_spans: Vec<(u64, u64)>,
    /// Zero-filled stand-ins for NULL (`guest_va == 0`) SSBO pointers. They name no guest memory,
    /// so they stay out of `slices`/`ranges`/`min_ends` (which are index-parallel), never cluster
    /// or write back, and are still bound so the pipeline layout covers every shader SSBO.
    pub(crate) null_slices: Vec<(ShaderStage, u32, SsboBytes)>,
    pub(crate) any_cap_hit: bool,
    pub(crate) probed_bytes: u64,
}

impl StageSsboAcc {
    #[inline]
    pub(crate) fn clear(&mut self) {
        self.slices.clear();
        self.writebacks.clear();
        self.ranges.clear();
        self.min_ends.clear();
        self.dirty_spans.clear();
        self.null_slices.clear();
        self.any_cap_hit = false;
        self.probed_bytes = 0;
    }
}

#[cfg(test)]
pub(crate) fn fetch_stage_ssbos(
    stage: ShaderStage,
    ssbos: &[SsboBinding],
    cbufs: &[(ShaderStage, u32, Vec<u8>)],
    effective_align: u32,
    bus: &mut dyn GpuMemoryBus,
    acc: &mut StageSsboAcc,
) -> Result<(), GpuExecError> {
    fetch_stage_ssbos_with_root_tables(
        stage,
        ssbos,
        cbufs,
        None,
        effective_align,
        bus,
        acc,
        None,
        None,
        None,
    )
}

pub(crate) fn fetch_stage_ssbos_with_cache(
    stage: ShaderStage,
    ssbos: &[SsboBinding],
    cbufs: &[(ShaderStage, u32, Vec<u8>)],
    effective_align: u32,
    bus: &mut dyn GpuMemoryBus,
    acc: &mut StageSsboAcc,
    content_cache: &mut SsboContentCache,
) -> Result<(), GpuExecError> {
    fetch_stage_ssbos_with_root_tables(
        stage,
        ssbos,
        cbufs,
        None,
        effective_align,
        bus,
        acc,
        Some(content_cache),
        None,
        None,
    )
}

#[expect(
    clippy::too_many_arguments,
    reason = "fetches per-stage SSBOs with optional root tables, RO content cache, dirty-surface guard, and perf atomics"
)]
fn fetch_stage_ssbos_with_root_tables<C: AsRef<[u8]>>(
    stage: ShaderStage,
    ssbos: &[SsboBinding],
    cbufs: &[(ShaderStage, u32, C)],
    native_root_tables: Option<&NativeRootTables>,
    effective_align: u32,
    bus: &mut dyn GpuMemoryBus,
    acc: &mut StageSsboAcc,
    mut content_cache: Option<&mut SsboContentCache>,
    dirty_surfaces: Option<&DirtySurfaceIndex>,
    perf: Option<&Vk3dPerfAtomics>,
) -> Result<(), GpuExecError> {
    let align_u64 = u64::from(effective_align.max(16));
    let align_mask = align_u64.saturating_sub(1);
    for ssbo in ssbos {
        let guest_va = if NativeRootTables::is_bank(ssbo.cbuf_binding) {
            if let Some(words) = native_root_tables.and_then(|rt| rt.data(ssbo.cbuf_binding)) {
                let mut rt_bytes = [0u8; NativeRootTables::SIZE_BYTES];
                for (dst, &w) in rt_bytes.as_chunks_mut::<4>().0.iter_mut().zip(words.iter()) {
                    *dst = w.to_le_bytes();
                }
                let off = usize::try_from(ssbo.cbuf_byte_offset)
                    .map_err(|_| GpuExecError::InvalidSurface("maxwell3d_ssbo_cbuf_oob"))?;
                let end = off
                    .checked_add(8)
                    .ok_or(GpuExecError::InvalidSurface("maxwell3d_ssbo_cbuf_oob"))?;
                let addr_slice = rt_bytes
                    .get(off..end)
                    .ok_or(GpuExecError::InvalidSurface("maxwell3d_ssbo_cbuf_oob"))?;
                let mut addr_le = [0u8; 8];
                addr_le.copy_from_slice(addr_slice);
                u64::from_le_bytes(addr_le)
            } else if let Some(cbuf_bytes) = cbufs
                .iter()
                .find(|(st, slot, _)| *st == stage && *slot == ssbo.cbuf_binding)
                .map(|(_, _, data)| data.as_ref())
            {
                let off = usize::try_from(ssbo.cbuf_byte_offset)
                    .map_err(|_| GpuExecError::InvalidSurface("maxwell3d_ssbo_cbuf_oob"))?;
                let end = off
                    .checked_add(8)
                    .ok_or(GpuExecError::InvalidSurface("maxwell3d_ssbo_cbuf_oob"))?;
                let addr_slice = cbuf_bytes
                    .get(off..end)
                    .ok_or(GpuExecError::InvalidSurface("maxwell3d_ssbo_cbuf_oob"))?;
                let mut addr_le = [0u8; 8];
                addr_le.copy_from_slice(addr_slice);
                u64::from_le_bytes(addr_le)
            } else {
                0
            }
        } else {
            let cbuf_bytes = cbufs
                .iter()
                .find(|(st, slot, _)| *st == stage && *slot == ssbo.cbuf_binding)
                .map(|(_, _, data)| data.as_ref())
                .ok_or(GpuExecError::InvalidSurface("maxwell3d_missing_ssbo_cbuf"))?;
            let off = usize::try_from(ssbo.cbuf_byte_offset)
                .map_err(|_| GpuExecError::InvalidSurface("maxwell3d_ssbo_cbuf_oob"))?;
            let end = off
                .checked_add(8)
                .ok_or(GpuExecError::InvalidSurface("maxwell3d_ssbo_cbuf_oob"))?;
            let addr_slice = cbuf_bytes
                .get(off..end)
                .ok_or(GpuExecError::InvalidSurface("maxwell3d_ssbo_cbuf_oob"))?;
            let mut addr_le = [0u8; 8];
            addr_le.copy_from_slice(addr_slice);
            u64::from_le_bytes(addr_le)
        };
        if guest_va == 0 {
            // Tegra/Ampere shaders commonly leave optional/disabled SSBO pointers as 0 (NULL);
            // hardware returns 0 on reads and ignores writes rather than faulting the draw/dispatch.
            static ZERO_SSBO_4K: std::sync::OnceLock<Arc<Vec<u8>>> = std::sync::OnceLock::new();
            let dummy_len =
                usize::try_from(u64::from(ssbo.min_byte_range).clamp(4, 4096)).unwrap_or(64);
            let dummy_len = (dummy_len.saturating_add(3)) & !3;
            let zero_buf = ZERO_SSBO_4K.get_or_init(|| Arc::new(vec![0u8; 4096]));
            let mut sb = SsboBytes::shared(
                Arc::clone(zero_buf),
                crate::maxwell_3d::NULL_SSBO_CONTENT_ID,
            );
            sb.truncate(dummy_len);
            acc.null_slices.push((stage, ssbo.binding, sb));
            continue;
        }
        let aligned_base = guest_va & !align_mask;
        let sub_offset = guest_va & align_mask;
        let min_bytes = u64::from(ssbo.min_byte_range)
            .checked_add(sub_offset)
            .ok_or(GpuExecError::InvalidSurface("maxwell3d_ssbo_size_overflow"))?
            .max(4);
        let min_aligned = (min_bytes.saturating_add(3)) & !3;
        let (bytes, cap_hit) = match content_cache.as_deref_mut() {
            Some(cache) if !ssbo.writable => cache.get_or_probe(
                aligned_base,
                min_bytes,
                align_u64,
                dirty_surfaces,
                perf,
                bus,
            )?,
            _ => {
                if ssbo.writable
                    && let Some(p) = perf
                {
                    p.ssbo_rw_count.fetch_add(1, Ordering::Relaxed);
                }
                let (bytes, cap_hit) = probe_contiguous_mapped_ssbo_with_dirty(
                    aligned_base,
                    min_bytes,
                    dirty_surfaces,
                    bus,
                )?;
                (SsboBytes::from(bytes), cap_hit)
            }
        };
        acc.any_cap_hit |= cap_hit;
        let phys_len = u64::try_from(bytes.len())
            .map_err(|_| GpuExecError::InvalidSurface("maxwell3d_ssbo_size_overflow"))?;
        acc.probed_bytes = acc.probed_bytes.saturating_add(phys_len);
        let phys_range = viberden_gpu_core::GpuVAddrRange::new(
            GpuVAddr::new(aligned_base),
            ByteLen::new(phys_len),
        )
        .map_err(|_| GpuExecError::InvalidSurface("maxwell3d_ssbo_size_overflow"))?;
        acc.ranges.push((phys_range, ssbo.writable));
        acc.min_ends
            .push(aligned_base.saturating_add(min_aligned.min(phys_len)));
        if ssbo.writable {
            let sub_usize = usize::try_from(sub_offset)
                .map_err(|_| GpuExecError::InvalidSurface("maxwell3d_ssbo_size_overflow"))?;
            let upload_logical = bytes
                .get(sub_usize..)
                .ok_or(GpuExecError::InvalidSurface("maxwell3d_ssbo_size_overflow"))?
                .to_vec();
            acc.writebacks.push(SsboWritebackEntry {
                binding: ssbo.binding,
                guest_va: GpuVAddr::new(guest_va),
                sub_offset: sub_usize,
                upload_logical,
            });
        }
        acc.slices.push((stage, ssbo.binding, bytes));
    }
    Ok(())
}

/// Conservative pre-draw SSBO alias check (`docs/architecture.md:1322-1324`, `#285 [B1]`):
/// rejects any physically overlapping pair where at least one binding is writable (`RW+RW` or
/// `RW+RO`, whether same GPU VA or distinct GPU VAs aliasing the same physical backing) fail-closed
/// before the draw so independent per-binding snapshots can never tear atomic/writeback state.
pub(crate) fn find_overlapping_writable_alias_pair(
    ranges: &[(viberden_gpu_core::GpuVAddrRange, bool)],
    bus: &dyn GpuMemoryBus,
) -> Result<Option<(usize, usize)>, GpuExecError> {
    let mut resolved_ends = Vec::new();
    let mut spans = Vec::new();
    let mut raw_scratch = Vec::new();
    find_overlapping_writable_alias_pair_with_scratch(
        ranges,
        bus,
        &mut resolved_ends,
        &mut spans,
        &mut raw_scratch,
    )
}

fn find_overlapping_writable_alias_pair_with_scratch(
    ranges: &[(viberden_gpu_core::GpuVAddrRange, bool)],
    bus: &dyn GpuMemoryBus,
    resolved_ends: &mut Vec<(u64, u64)>,
    spans: &mut Vec<Option<(usize, usize)>>,
    raw_scratch: &mut Vec<(u64, u64)>,
) -> Result<Option<(usize, usize)>, GpuExecError> {
    if ranges.len() < 2 || !ranges.iter().any(|&(_, writable)| writable) {
        return Ok(None);
    }
    if let &[(first, _), (second, _)] = ranges {
        return Ok(gpu_ranges_alias(first, second, bus)?.then_some((0, 1)));
    }
    resolved_ends.clear();
    spans.clear();
    spans.resize(ranges.len(), None);
    let ensure_resolved = |idx: usize,
                           range: viberden_gpu_core::GpuVAddrRange,
                           bus: &dyn GpuMemoryBus,
                           resolved_ends: &mut Vec<(u64, u64)>,
                           spans: &mut [Option<(usize, usize)>],
                           raw_scratch: &mut Vec<(u64, u64)>|
     -> Result<(usize, usize), GpuExecError> {
        if let Some(span) = spans.get(idx).copied().flatten() {
            return Ok(span);
        }
        raw_scratch.clear();
        bus.resolve_backing_ranges(range.gpu_va(), range.len().get(), raw_scratch)?;
        let start_pos = resolved_ends.len();
        for &(start, len) in raw_scratch.iter() {
            if len == 0 {
                return Err(GpuExecError::InvalidSurface(
                    "maxwell3d_invalid_backing_range",
                ));
            }
            let end = start.checked_add(len).ok_or(GpuExecError::InvalidSurface(
                "maxwell3d_invalid_backing_range",
            ))?;
            resolved_ends.push((start, end));
        }
        let end_pos = resolved_ends.len();
        if let Some(resolved) = resolved_ends.get_mut(start_pos..) {
            resolved.sort_unstable();
        }
        if let Some(span) = spans.get_mut(idx) {
            *span = Some((start_pos, end_pos));
        }
        Ok((start_pos, end_pos))
    };
    for (i, &(range_i, writable_i)) in ranges.iter().enumerate() {
        for (j, &(range_j, writable_j)) in ranges.iter().enumerate().skip(i.saturating_add(1)) {
            if !(writable_i || writable_j) {
                continue;
            }
            let (ai0, ai1) = ensure_resolved(i, range_i, bus, resolved_ends, spans, raw_scratch)?;
            let (bi0, bi1) = ensure_resolved(j, range_j, bus, resolved_ends, spans, raw_scratch)?;
            let ends_i = resolved_ends.get(ai0..ai1).unwrap_or_default();
            let ends_j = resolved_ends.get(bi0..bi1).unwrap_or_default();
            if sorted_end_ranges_overlap(ends_i, ends_j) {
                return Ok(Some((i, j)));
            }
        }
    }
    Ok(None)
}

#[cfg(test)]
pub(crate) fn reject_overlapping_writable_ssbos(
    ranges: &[(viberden_gpu_core::GpuVAddrRange, bool)],
    bus: &dyn GpuMemoryBus,
) -> Result<(), GpuExecError> {
    reject_overlapping_writable_ssbos_diag(ranges, bus, None)
}

pub(crate) fn reject_overlapping_writable_ssbos_diag(
    ranges: &[(viberden_gpu_core::GpuVAddrRange, bool)],
    bus: &dyn GpuMemoryBus,
    last_err: Option<&mut Option<String>>,
) -> Result<(), GpuExecError> {
    if let Some((i, j)) = find_overlapping_writable_alias_pair(ranges, bus)? {
        if let (Some(&(range_i, writable_i)), Some(&(range_j, writable_j))) =
            (ranges.get(i), ranges.get(j))
            && let Some(slot) = last_err
        {
            *slot = Some(format!(
                "maxwell3d_ssbo_overlapping_writable_alias: range_a=0x{:x}+0x{:x} (writable={}) aliases range_b=0x{:x}+0x{:x} (writable={})",
                range_i.gpu_va().get(),
                range_i.len().get(),
                writable_i,
                range_j.gpu_va().get(),
                range_j.len().get(),
                writable_j,
            ));
        }
        return Err(GpuExecError::UnsupportedOp {
            op: "maxwell3d_ssbo_overlapping_writable_alias",
        });
    }
    Ok(())
}

/// Trims greedy 16 MiB SSBO probe tails inside an over-cap (`> MAX_SSBO_BIND_RANGE`) cluster at
/// the next sorted member's start VA whenever that boundary lies at or past the member's minimum
/// required range (`min_ends[idx]`). Preserves every genuine overlap and never truncates below
/// shader-declared `min_byte_range`.
pub(crate) fn trim_overcap_ssbo_cluster_tails(
    acc: &mut StageSsboAcc,
    members_idx: &[usize],
) -> bool {
    let mut trimmed = false;
    for (pos, &idx) in members_idx.iter().enumerate() {
        let Some(&(range, _)) = acc.ranges.get(idx) else {
            continue;
        };
        let start = range.gpu_va().get();
        let end = start.saturating_add(range.len().get());
        let min_end = acc.min_ends.get(idx).copied().unwrap_or(end).min(end);
        let mut cut: Option<u64> = None;
        for &other_idx in members_idx.get(pos.saturating_add(1)..).unwrap_or(&[]) {
            if let Some(&(other_range, _)) = acc.ranges.get(other_idx) {
                let other_start = other_range.gpu_va().get();
                if other_start >= min_end && other_start < end {
                    cut = Some(cut.map_or(other_start, |c| c.min(other_start)));
                }
            }
        }
        let Some(cut_va) = cut else { continue };
        let new_end = cut_va & !3;
        if new_end < min_end || new_end >= end {
            continue;
        }
        let new_len = new_end.saturating_sub(start);
        if let Ok(new_len_usize) = usize::try_from(new_len)
            && let Ok(new_range) =
                viberden_gpu_core::GpuVAddrRange::new(range.gpu_va(), ByteLen::new(new_len))
        {
            if let Some(entry) = acc.ranges.get_mut(idx) {
                entry.0 = new_range;
            }
            if let Some((_, binding, bytes)) = acc.slices.get_mut(idx) {
                bytes.truncate(new_len_usize);
                let b = *binding;
                if let Some(wb) = acc.writebacks.iter_mut().find(|w| w.binding == b) {
                    wb.upload_logical
                        .truncate(new_len_usize.saturating_sub(wb.sub_offset));
                }
            }
            trimmed = true;
        }
    }
    trimmed
}

/// Streams contiguous changed byte spans `[start..end)` between `before` and `after` without
/// allocating an intermediate `Vec<Range<usize>>` (`#261 [D]`).
pub(crate) fn for_each_changed_byte_span(
    before: &[u8],
    after: &[u8],
    mut f: impl FnMut(std::ops::Range<usize>) -> Result<(), GpuExecError>,
) -> Result<(), GpuExecError> {
    const CHUNK: usize = 4096;
    if before.len() != after.len() {
        return Err(GpuExecError::InvalidSurface("maxwell3d_ssbo_writeback_oob"));
    }
    let mut cur_start: Option<usize> = None;
    let mut base = 0usize;
    let total = before.len();
    for (bc, ac) in before.chunks(CHUNK).zip(after.chunks(CHUNK)) {
        if bc == ac {
            if let Some(start) = cur_start.take() {
                f(start..base)?;
            }
        } else {
            for (rel, (&b, &a)) in bc.iter().zip(ac.iter()).enumerate() {
                let idx = base.saturating_add(rel);
                if b != a {
                    if cur_start.is_none() {
                        cur_start = Some(idx);
                    }
                } else if let Some(start) = cur_start.take() {
                    f(start..idx)?;
                }
            }
        }
        base = base.saturating_add(bc.len());
    }
    if let Some(start) = cur_start {
        f(start..total)?;
    }
    Ok(())
}

#[cfg(test)]
fn diff_changed_byte_spans(
    before: &[u8],
    after: &[u8],
) -> Result<Vec<std::ops::Range<usize>>, GpuExecError> {
    let mut spans = Vec::new();
    for_each_changed_byte_span(before, after, |span| {
        spans.push(span);
        Ok(())
    })?;
    Ok(spans)
}

fn merge_depth_fallback_logs(dst: &mut Vec<String>, src: &[String]) {
    for log in src {
        if !dst.iter().any(|existing| existing == log) {
            dst.push(log.clone());
        }
    }
}

pub(crate) fn record_ssbo_alias_reject<T>(
    res: Result<T, GpuExecError>,
    rejects: &mut u64,
) -> Result<T, GpuExecError> {
    if matches!(
        res,
        Err(GpuExecError::UnsupportedOp {
            op: "maxwell3d_ssbo_overlapping_writable_alias"
        })
    ) {
        *rejects = rejects.saturating_add(1);
    }
    res
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum SsboRangeOwner {
    Slice(usize),
    SharedGroup(usize),
}

#[derive(Debug, Default, PartialEq)]
struct FetchedDrawSsbos {
    slices: Vec<(ShaderStage, u32, SsboBytes)>,
    shared_groups: Vec<OwnedSharedSsboGroup>,
    writebacks: Vec<SsboWritebackEntry>,
    ranges: Vec<(viberden_gpu_core::GpuVAddrRange, bool)>,
    range_min_ends: Vec<u64>,
    range_owners: Vec<SsboRangeOwner>,
    any_cap_hit: bool,
    #[cfg(test)]
    probed_bytes: u64,
}

fn validate_coalesced_ssbo_span(span_len: u64) -> Result<usize, GpuExecError> {
    if span_len > MAX_SSBO_BIND_RANGE {
        return Err(GpuExecError::UnsupportedOp {
            op: "maxwell3d_ssbo_overlapping_writable_alias",
        });
    }
    usize::try_from(span_len)
        .map_err(|_| GpuExecError::InvalidSurface("maxwell3d_ssbo_size_overflow"))
}

fn build_ssbo_clusters(acc: &StageSsboAcc) -> Vec<(u64, u64, bool, Vec<usize>)> {
    let n = acc.slices.len();
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by_key(|&i| acc.ranges.get(i).map_or(0, |(r, _)| r.gpu_va().get()));
    let mut clusters: Vec<(u64, u64, bool, Vec<usize>)> = Vec::new();
    for idx in order {
        let Some(&(range, writable)) = acc.ranges.get(idx) else {
            continue;
        };
        let start = range.gpu_va().get();
        let end = start.saturating_add(range.len().get());
        if let Some(last) = clusters.last_mut()
            && start < last.1
        {
            last.1 = last.1.max(end);
            last.2 |= writable;
            last.3.push(idx);
        } else {
            clusters.push((start, end, writable, vec![idx]));
        }
    }
    clusters
}

/// Coalesces intra-class VA-overlapping SSBO intervals (where at least one member is writable)
/// into shared-backing groups backed by a single `vk::Buffer` (`#286(a)`). Distinct GPU VAs that
/// alias the same physical page are NOT merged here and remain rejected fail-closed by
/// `reject_overlapping_writable_ssbos`.
#[cfg(test)]
fn coalesce_overlapping_va_ssbos(
    acc: StageSsboAcc,
    bus: &mut dyn GpuMemoryBus,
    last_err: Option<&mut Option<String>>,
) -> Result<FetchedDrawSsbos, GpuExecError> {
    coalesce_overlapping_va_ssbos_into(acc, Vec::new(), bus, last_err)
}

fn coalesce_overlapping_va_ssbos_into(
    mut acc: StageSsboAcc,
    mut out_owners: Vec<SsboRangeOwner>,
    bus: &mut dyn GpuMemoryBus,
    mut last_err: Option<&mut Option<String>>,
) -> Result<FetchedDrawSsbos, GpuExecError> {
    // Fast path for read-only SSBO binds (all 3D draws in practice): no cluster can have
    // `any_writable == true`, so skip cluster building, BTreeMap, and intermediate Vec clones.
    if acc.writebacks.is_empty() && !acc.ranges.iter().any(|&(_, w)| w) {
        let n = acc.slices.len();
        out_owners.clear();
        out_owners.reserve(n);
        for i in 0..n {
            out_owners.push(SsboRangeOwner::Slice(i));
            if let (Some((range, _)), Some(min_end)) = (acc.ranges.get(i), acc.min_ends.get_mut(i))
            {
                let end_va = range.gpu_va().get().saturating_add(range.len().get());
                *min_end = (*min_end).min(end_va);
            }
        }
        acc.slices.extend(acc.null_slices);
        return Ok(FetchedDrawSsbos {
            slices: acc.slices,
            shared_groups: Vec::new(),
            writebacks: acc.writebacks,
            ranges: acc.ranges,
            range_min_ends: acc.min_ends,
            range_owners: out_owners,
            any_cap_hit: acc.any_cap_hit,
            #[cfg(test)]
            probed_bytes: acc.probed_bytes,
        });
    }
    let mut clusters = build_ssbo_clusters(&acc);
    let mut trimmed_any = false;
    for (start, end, any_writable, members_idx) in &clusters {
        if members_idx.len() >= 2
            && *any_writable
            && end.saturating_sub(*start) > MAX_SSBO_BIND_RANGE
        {
            trimmed_any |= trim_overcap_ssbo_cluster_tails(&mut acc, members_idx);
        }
    }
    if trimmed_any {
        clusters = build_ssbo_clusters(&acc);
    }
    let mut wb_by_binding: BTreeMap<u32, SsboWritebackEntry> = acc
        .writebacks
        .into_iter()
        .map(|wb| (wb.binding, wb))
        .collect();
    let mut slices_opt: Vec<Option<(ShaderStage, u32, SsboBytes)>> =
        acc.slices.into_iter().map(Some).collect();
    let mut out_slices = Vec::new();
    let mut shared_groups = Vec::new();
    let mut out_writebacks = Vec::new();
    let mut out_ranges = Vec::new();
    let mut out_min_ends = Vec::new();
    let mut out_owners = Vec::new();

    for (start, end, any_writable, members_idx) in clusters {
        if members_idx.len() >= 2 && any_writable {
            let span_len = end.saturating_sub(start);
            let span_usize = match validate_coalesced_ssbo_span(span_len) {
                Ok(v) => v,
                Err(err) => {
                    if let Some(slot) = last_err.as_deref_mut() {
                        *slot = Some(format!(
                            "maxwell3d_ssbo_overlapping_writable_alias: coalesced SSBO cluster 0x{start:x}..0x{end:x} span=0x{span_len:x} exceeds MAX_SSBO_BIND_RANGE=0x{MAX_SSBO_BIND_RANGE:x} (members={})",
                            members_idx.len()
                        ));
                    }
                    return Err(err);
                }
            };
            let mut group_bytes = vec![0u8; span_usize];
            bus.read_gpu(GpuVAddr::new(start), &mut group_bytes)?;
            let mut group_members = Vec::with_capacity(members_idx.len());
            let mut readback_binding = None;
            let mut min_logical_va: Option<u64> = None;
            let mut group_min_end = start;
            for idx in members_idx {
                let Some(&(range, writable)) = acc.ranges.get(idx) else {
                    continue;
                };
                let member_end = range.gpu_va().get().saturating_add(range.len().get());
                let member_min_end = acc.min_ends.get(idx).copied().unwrap_or(member_end);
                group_min_end = group_min_end.max(member_min_end);
                if let Some((stage, binding, _)) = slices_opt.get_mut(idx).and_then(Option::take) {
                    let offset = range.gpu_va().get().saturating_sub(start);
                    group_members.push((stage, binding, offset, range.len().get()));
                    if writable && readback_binding.is_none() {
                        readback_binding = Some(binding);
                    }
                    if let Some(wb) = wb_by_binding.remove(&binding) {
                        let va = wb.guest_va.get();
                        min_logical_va = Some(min_logical_va.map_or(va, |m| m.min(va)));
                    }
                }
            }
            let rb_binding = readback_binding
                .ok_or(GpuExecError::InvalidSurface("maxwell3d_ssbo_size_overflow"))?;
            let wb_va = min_logical_va.unwrap_or(start).max(start);
            let wb_sub_offset = usize::try_from(wb_va.saturating_sub(start))
                .map_err(|_| GpuExecError::InvalidSurface("maxwell3d_ssbo_size_overflow"))?;
            let upload_logical = group_bytes
                .get(wb_sub_offset..)
                .ok_or(GpuExecError::InvalidSurface("maxwell3d_ssbo_size_overflow"))?
                .to_vec();
            let group_range =
                viberden_gpu_core::GpuVAddrRange::new(GpuVAddr::new(start), ByteLen::new(span_len))
                    .map_err(|_| GpuExecError::InvalidSurface("maxwell3d_ssbo_size_overflow"))?;
            let group_idx = shared_groups.len();
            out_ranges.push((group_range, true));
            out_min_ends.push(group_min_end.min(end));
            out_owners.push(SsboRangeOwner::SharedGroup(group_idx));
            out_writebacks.push(SsboWritebackEntry {
                binding: rb_binding,
                guest_va: GpuVAddr::new(wb_va),
                sub_offset: wb_sub_offset,
                upload_logical,
            });
            shared_groups.push(OwnedSharedSsboGroup {
                readback_binding: rb_binding,
                writable: true,
                bytes: group_bytes,
                members: group_members,
            });
        } else {
            for idx in members_idx {
                if let Some(&(range, writable)) = acc.ranges.get(idx) {
                    let end_va = range.gpu_va().get().saturating_add(range.len().get());
                    let min_end = acc.min_ends.get(idx).copied().unwrap_or(end_va).min(end_va);
                    if let Some(slice) = slices_opt.get_mut(idx).and_then(Option::take) {
                        let slice_idx = out_slices.len();
                        out_ranges.push((range, writable));
                        out_min_ends.push(min_end);
                        out_owners.push(SsboRangeOwner::Slice(slice_idx));
                        if writable && let Some(wb) = wb_by_binding.remove(&slice.1) {
                            out_writebacks.push(wb);
                        }
                        out_slices.push(slice);
                    }
                }
            }
        }
    }
    out_slices.extend(acc.null_slices);
    Ok(FetchedDrawSsbos {
        slices: out_slices,
        shared_groups,
        writebacks: out_writebacks,
        ranges: out_ranges,
        range_min_ends: out_min_ends,
        range_owners: out_owners,
        any_cap_hit: acc.any_cap_hit,
        #[cfg(test)]
        probed_bytes: acc.probed_bytes,
    })
}

/// Trims greedy SSBO probe tails that extend past the start of a non-SSBO resource (texture,
/// storage image, RT, or ZETA) whenever that resource starts at or past the SSBO's required
/// `min_end`. Genuine overlaps (`other_start < min_end`) are untouched and fail closed.
fn trim_greedy_draw_ssbos_against_non_ssbos(
    ssbos: &mut FetchedDrawSsbos,
    non_ssbo_ranges: &[viberden_gpu_core::GpuVAddrRange],
) {
    if non_ssbo_ranges.is_empty() {
        return;
    }
    for (slot_idx, (range, _writable)) in ssbos.ranges.iter_mut().enumerate() {
        let start = range.gpu_va().get();
        let end = start.saturating_add(range.len().get());
        let min_end = ssbos
            .range_min_ends
            .get(slot_idx)
            .copied()
            .unwrap_or(end)
            .min(end);
        let mut cut: Option<u64> = None;
        for other in non_ssbo_ranges {
            let other_start = other.gpu_va().get();
            if other_start >= min_end && other_start < end {
                cut = Some(cut.map_or(other_start, |c| c.min(other_start)));
            }
        }
        let Some(cut_va) = cut else { continue };
        let new_end = cut_va & !3;
        if new_end < min_end || new_end >= end {
            continue;
        }
        let new_len = new_end.saturating_sub(start);
        let Ok(new_len_usize) = usize::try_from(new_len) else {
            continue;
        };
        let Ok(new_range) =
            viberden_gpu_core::GpuVAddrRange::new(range.gpu_va(), ByteLen::new(new_len))
        else {
            continue;
        };
        *range = new_range;
        match ssbos.range_owners.get(slot_idx).copied() {
            Some(SsboRangeOwner::Slice(s_idx)) => {
                if let Some((_, binding, bytes)) = ssbos.slices.get_mut(s_idx) {
                    bytes.truncate(new_len_usize);
                    let b = *binding;
                    if let Some(wb) = ssbos.writebacks.iter_mut().find(|w| w.binding == b) {
                        wb.upload_logical
                            .truncate(new_len_usize.saturating_sub(wb.sub_offset));
                    }
                }
            }
            Some(SsboRangeOwner::SharedGroup(g_idx)) => {
                if let Some(group) = ssbos.shared_groups.get_mut(g_idx) {
                    group.bytes.truncate(new_len_usize);
                    for &mut (_, _, offset, ref mut member_len) in &mut group.members {
                        let max_member = new_len.saturating_sub(offset);
                        if *member_len > max_member {
                            *member_len = max_member;
                        }
                    }
                    let rb = group.readback_binding;
                    if let Some(wb) = ssbos.writebacks.iter_mut().find(|w| w.binding == rb) {
                        wb.upload_logical
                            .truncate(new_len_usize.saturating_sub(wb.sub_offset));
                    }
                }
            }
            None => {}
        }
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "fetches VS and FS SSBOs with optional Ampere inline root tables and alias tracking"
)]
fn fetch_all_draw_ssbos_recorded_into<C: AsRef<[u8]>>(
    vs_ssbos: &[SsboBinding],
    fs_ssbos: &[SsboBinding],
    opt_stages: Option<&OptionalDrawStages>,
    cbufs: &[(ShaderStage, u32, C)],
    native_root_tables: Option<&NativeRootTables>,
    effective_align: u32,
    bus: &mut dyn GpuMemoryBus,
    probed_bytes: &mut u64,
    alias_rejects: &mut u64,
    mut last_err: Option<&mut Option<String>>,
    mut content_cache: Option<&mut SsboContentCache>,
    dirty_surfaces: Option<&DirtySurfaceIndex>,
    perf: Option<&Vk3dPerfAtomics>,
    mut acc: StageSsboAcc,
    out_owners: Vec<SsboRangeOwner>,
) -> Result<FetchedDrawSsbos, GpuExecError> {
    let mut fetch_res = fetch_stage_ssbos_with_root_tables(
        ShaderStage::Vertex,
        vs_ssbos,
        cbufs,
        native_root_tables,
        effective_align,
        bus,
        &mut acc,
        content_cache.as_deref_mut(),
        dirty_surfaces,
        perf,
    );
    if fetch_res.is_ok()
        && let Some(opt) = opt_stages
    {
        fetch_res = opt.try_for_each_stage(|stage, _, tr| {
            fetch_stage_ssbos_with_root_tables(
                stage,
                &tr.resources.ssbos,
                cbufs,
                native_root_tables,
                effective_align,
                bus,
                &mut acc,
                content_cache.as_deref_mut(),
                dirty_surfaces,
                perf,
            )
        });
    }
    let fetch_res = fetch_res.and_then(|()| {
        fetch_stage_ssbos_with_root_tables(
            ShaderStage::Fragment,
            fs_ssbos,
            cbufs,
            native_root_tables,
            effective_align,
            bus,
            &mut acc,
            content_cache,
            dirty_surfaces,
            perf,
        )
    });
    // #286 [D2]: Always account for bytes already probed from guest memory, even if a later
    // binding fails or the draw is subsequently rejected for overlapping writable SSBO aliases.
    *probed_bytes = probed_bytes.saturating_add(acc.probed_bytes);
    fetch_res?;
    let coalesced = record_ssbo_alias_reject(
        coalesce_overlapping_va_ssbos_into(acc, out_owners, bus, last_err.as_deref_mut()),
        alias_rejects,
    )?;
    record_ssbo_alias_reject(
        reject_overlapping_writable_ssbos_diag(&coalesced.ranges, bus, last_err),
        alias_rejects,
    )?;
    Ok(coalesced)
}

#[cfg(test)]
#[expect(
    clippy::too_many_arguments,
    reason = "test entry point that passes each production input through"
)]
fn fetch_all_draw_ssbos_recorded<C: AsRef<[u8]>>(
    vs_ssbos: &[SsboBinding],
    fs_ssbos: &[SsboBinding],
    cbufs: &[(ShaderStage, u32, C)],
    native_root_tables: Option<&NativeRootTables>,
    effective_align: u32,
    bus: &mut dyn GpuMemoryBus,
    probed_bytes: &mut u64,
    alias_rejects: &mut u64,
    last_err: Option<&mut Option<String>>,
    content_cache: Option<&mut SsboContentCache>,
    dirty_surfaces: Option<&DirtySurfaceIndex>,
    perf: Option<&Vk3dPerfAtomics>,
) -> Result<FetchedDrawSsbos, GpuExecError> {
    fetch_all_draw_ssbos_recorded_into(
        vs_ssbos,
        fs_ssbos,
        None,
        cbufs,
        native_root_tables,
        effective_align,
        bus,
        probed_bytes,
        alias_rejects,
        last_err,
        content_cache,
        dirty_surfaces,
        perf,
        StageSsboAcc::default(),
        Vec::new(),
    )
}

#[cfg(test)]
type LegacyFetchedDrawSsbos = (
    Vec<(ShaderStage, u32, Vec<u8>)>,
    Vec<SsboWritebackEntry>,
    bool,
    u64,
);

#[cfg(test)]
fn fetch_all_draw_ssbos(
    vs_ssbos: &[SsboBinding],
    fs_ssbos: &[SsboBinding],
    cbufs: &[(ShaderStage, u32, Vec<u8>)],
    effective_align: u32,
    bus: &mut dyn GpuMemoryBus,
) -> Result<LegacyFetchedDrawSsbos, GpuExecError> {
    let mut probed = 0u64;
    let mut rejects = 0u64;
    let res = fetch_all_draw_ssbos_recorded(
        vs_ssbos,
        fs_ssbos,
        cbufs,
        None,
        effective_align,
        bus,
        &mut probed,
        &mut rejects,
        None,
        None,
        None,
        None,
    )?;
    Ok((
        res.slices
            .into_iter()
            .map(|(st, b, bytes)| (st, b, bytes.to_vec()))
            .collect(),
        res.writebacks,
        res.any_cap_hit,
        res.probed_bytes,
    ))
}

fn read_bounded_gpu_buffer(
    gpu_va: GpuVAddr,
    len_bytes: u64,
    bus: &mut dyn GpuMemoryBus,
) -> Result<Vec<u8>, GpuExecError> {
    let len_usize = usize::try_from(len_bytes)
        .map_err(|_| GpuExecError::InvalidSurface("maxwell3d_buffer_size_overflow"))?;
    check_surface_limit(len_usize)?;
    let mut buf = vec![0u8; len_usize];
    bus.read_gpu(gpu_va, &mut buf)?;
    Ok(buf)
}

#[inline]
fn sorted_end_ranges_overlap(left: &[(u64, u64)], right: &[(u64, u64)]) -> bool {
    if let (&[(a_start, a_end)], &[(b_start, b_end)]) = (left, right) {
        return a_start < b_end && b_start < a_end;
    }
    let mut i = 0usize;
    let mut j = 0usize;
    while let (Some(&(a_start, a_end)), Some(&(b_start, b_end))) = (left.get(i), right.get(j)) {
        if a_start < b_end && b_start < a_end {
            return true;
        }
        if a_end <= b_start {
            i = i.saturating_add(1);
        } else {
            j = j.saturating_add(1);
        }
    }
    false
}

fn backing_ranges_overlap(a: &[(u64, u64)], b: &[(u64, u64)]) -> Result<bool, GpuExecError> {
    if let (&[(a_start, a_len)], &[(b_start, b_len)]) = (a, b) {
        if a_len == 0 || b_len == 0 {
            return Err(GpuExecError::InvalidSurface(
                "maxwell3d_invalid_backing_range",
            ));
        }
        let a_end = a_start
            .checked_add(a_len)
            .ok_or(GpuExecError::InvalidSurface(
                "maxwell3d_invalid_backing_range",
            ))?;
        let b_end = b_start
            .checked_add(b_len)
            .ok_or(GpuExecError::InvalidSurface(
                "maxwell3d_invalid_backing_range",
            ))?;
        return Ok(a_start < b_end && b_start < a_end);
    }
    if a.len() <= 8 && b.len() <= 8 {
        let mut left = [(0u64, 0u64); 8];
        for (dst, &(start, len)) in left.iter_mut().zip(a.iter()) {
            if len == 0 {
                return Err(GpuExecError::InvalidSurface(
                    "maxwell3d_invalid_backing_range",
                ));
            }
            let end = start.checked_add(len).ok_or(GpuExecError::InvalidSurface(
                "maxwell3d_invalid_backing_range",
            ))?;
            *dst = (start, end);
        }
        let mut right = [(0u64, 0u64); 8];
        for (dst, &(start, len)) in right.iter_mut().zip(b.iter()) {
            if len == 0 {
                return Err(GpuExecError::InvalidSurface(
                    "maxwell3d_invalid_backing_range",
                ));
            }
            let end = start.checked_add(len).ok_or(GpuExecError::InvalidSurface(
                "maxwell3d_invalid_backing_range",
            ))?;
            *dst = (start, end);
        }
        let left_slice = left.get_mut(..a.len()).unwrap_or_default();
        let right_slice = right.get_mut(..b.len()).unwrap_or_default();
        if left_slice.len() > 1 {
            left_slice.sort_unstable();
        }
        if right_slice.len() > 1 {
            right_slice.sort_unstable();
        }
        return Ok(sorted_end_ranges_overlap(left_slice, right_slice));
    }
    let mut left: Vec<(u64, u64)> = Vec::with_capacity(a.len());
    for &(start, len) in a {
        if len == 0 {
            return Err(GpuExecError::InvalidSurface(
                "maxwell3d_invalid_backing_range",
            ));
        }
        let end = start.checked_add(len).ok_or(GpuExecError::InvalidSurface(
            "maxwell3d_invalid_backing_range",
        ))?;
        left.push((start, end));
    }
    let mut right: Vec<(u64, u64)> = Vec::with_capacity(b.len());
    for &(start, len) in b {
        if len == 0 {
            return Err(GpuExecError::InvalidSurface(
                "maxwell3d_invalid_backing_range",
            ));
        }
        let end = start.checked_add(len).ok_or(GpuExecError::InvalidSurface(
            "maxwell3d_invalid_backing_range",
        ))?;
        right.push((start, end));
    }
    left.sort_unstable();
    right.sort_unstable();
    Ok(sorted_end_ranges_overlap(&left, &right))
}

pub(crate) fn gpu_ranges_alias(
    a: viberden_gpu_core::GpuVAddrRange,
    b: viberden_gpu_core::GpuVAddrRange,
    bus: &dyn GpuMemoryBus,
) -> Result<bool, GpuExecError> {
    let mut a_ranges = Vec::new();
    let mut b_ranges = Vec::new();
    bus.resolve_backing_ranges(a.gpu_va(), a.len().get(), &mut a_ranges)?;
    bus.resolve_backing_ranges(b.gpu_va(), b.len().get(), &mut b_ranges)?;
    backing_ranges_overlap(&a_ranges, &b_ranges)
}

fn resolve_clear_rect(
    scissor: Option<viberden_gpu_core::Maxwell3dScissor>,
    window_origin: Maxwell3dWindowOrigin,
    surface_clip: Maxwell3dSurfaceClip,
    target_w: u32,
    target_h: u32,
) -> Option<Maxwell3dScissor> {
    if target_w == 0 || target_h == 0 {
        return None;
    }
    let Some(sc) = scissor else {
        return Some(Maxwell3dScissor::full_target(target_w, target_h));
    };
    let x0 = u32::from(sc.min_x).min(target_w);
    let x1 = u32::from(sc.max_x).min(target_w);
    let (raw_y0, raw_y1) = match window_origin.mode {
        Maxwell3dWindowOriginMode::UpperLeft => (i32::from(sc.min_y), i32::from(sc.max_y)),
        Maxwell3dWindowOriginMode::LowerLeft => {
            let clip_h = i32::from(surface_clip.height);
            (
                clip_h.saturating_sub(i32::from(sc.max_y)),
                clip_h.saturating_sub(i32::from(sc.min_y)),
            )
        }
    };
    let y0 = u32::try_from(raw_y0.max(0)).ok()?.min(target_h);
    let y1 = u32::try_from(raw_y1.max(0)).ok()?.min(target_h);
    if x1 <= x0 || y1 <= y0 {
        return None;
    }
    Some(Maxwell3dScissor {
        x: i32::try_from(x0).ok()?,
        y: i32::try_from(y0).ok()?,
        width: x1.wrapping_sub(x0),
        height: y1.wrapping_sub(y0),
    })
}

const fn is_full_target_rect(rect: Maxwell3dScissor, width: u32, height: u32) -> bool {
    rect.x == 0 && rect.y == 0 && rect.width == width && rect.height == height
}

const fn supports_partial_clear_format(format: MaxwellRtFormat) -> bool {
    matches!(
        format,
        MaxwellRtFormat::A8B8G8R8Unorm | MaxwellRtFormat::A8R8G8B8Unorm
    ) || format.has_ignored_alpha()
}

enum PartialClearLayout {
    Lanes {
        lane_bytes: usize,
        native_mask: [bool; 4],
    },
    PackedX1R5G5B5 {
        bit_mask: u16,
    },
}

fn partial_clear_layout(
    format: MaxwellRtFormat,
    mask: [bool; 4],
) -> Result<PartialClearLayout, GpuExecError> {
    match format {
        MaxwellRtFormat::A8B8G8R8Unorm
        | MaxwellRtFormat::X8B8G8R8Unorm
        | MaxwellRtFormat::X8B8G8R8Srgb => Ok(PartialClearLayout::Lanes {
            lane_bytes: 1,
            native_mask: mask,
        }),
        MaxwellRtFormat::A8R8G8B8Unorm
        | MaxwellRtFormat::X8R8G8B8Unorm
        | MaxwellRtFormat::X8R8G8B8Srgb => Ok(PartialClearLayout::Lanes {
            lane_bytes: 1,
            native_mask: [mask[2], mask[1], mask[0], mask[3]],
        }),
        MaxwellRtFormat::X1R5G5B5Unorm => {
            let mut bit_mask = 0u16;
            if mask[0] {
                bit_mask |= 0x7C00;
            }
            if mask[1] {
                bit_mask |= 0x03E0;
            }
            if mask[2] {
                bit_mask |= 0x001F;
            }
            if mask[3] {
                bit_mask |= 0x8000;
            }
            Ok(PartialClearLayout::PackedX1R5G5B5 { bit_mask })
        }
        MaxwellRtFormat::R16G16B16X16Float => Ok(PartialClearLayout::Lanes {
            lane_bytes: 2,
            native_mask: mask,
        }),
        MaxwellRtFormat::R32G32B32X32Float
        | MaxwellRtFormat::R32G32B32X32Sint
        | MaxwellRtFormat::R32G32B32X32Uint => Ok(PartialClearLayout::Lanes {
            lane_bytes: 4,
            native_mask: mask,
        }),
        _ => Err(GpuExecError::UnsupportedOp {
            op: "maxwell3d_partial_clear_format",
        }),
    }
}

fn merge_masked_color_rect(
    existing_native: &[u8],
    format: MaxwellRtFormat,
    clear_pixel_native: &[u8],
    width: u32,
    rect: Maxwell3dScissor,
    mask: [bool; 4],
) -> Result<Vec<u8>, GpuExecError> {
    let layout = partial_clear_layout(format, mask)?;
    let bpp = usize::try_from(format.bytes_per_pixel())
        .map_err(|_| GpuExecError::InvalidSurface("maxwell3d_invalid_clear_rect"))?;
    if clear_pixel_native.len() != bpp {
        return Err(GpuExecError::InvalidSurface("maxwell3d_invalid_clear_rect"));
    }
    let mut out = existing_native.to_vec();
    let x0 = u32::try_from(rect.x)
        .map_err(|_| GpuExecError::InvalidSurface("maxwell3d_invalid_clear_rect"))?;
    let y0 = u32::try_from(rect.y)
        .map_err(|_| GpuExecError::InvalidSurface("maxwell3d_invalid_clear_rect"))?;
    let x1 = x0
        .checked_add(rect.width)
        .ok_or(GpuExecError::InvalidSurface("maxwell3d_invalid_clear_rect"))?;
    let y1 = y0
        .checked_add(rect.height)
        .ok_or(GpuExecError::InvalidSurface("maxwell3d_invalid_clear_rect"))?;
    if x1 > width {
        return Err(GpuExecError::InvalidSurface("maxwell3d_invalid_clear_rect"));
    }
    for y in y0..y1 {
        let row_px = usize::try_from(y)
            .ok()
            .and_then(|yu| {
                usize::try_from(width)
                    .ok()
                    .and_then(|wu| yu.checked_mul(wu))
            })
            .ok_or(GpuExecError::InvalidSurface("maxwell3d_invalid_clear_rect"))?;
        for x in x0..x1 {
            let px_off = usize::try_from(x)
                .ok()
                .and_then(|xu| row_px.checked_add(xu))
                .and_then(|p| p.checked_mul(bpp))
                .ok_or(GpuExecError::InvalidSurface("maxwell3d_invalid_clear_rect"))?;
            let dst = out
                .get_mut(px_off..px_off.saturating_add(bpp))
                .ok_or(GpuExecError::InvalidSurface("maxwell3d_invalid_clear_rect"))?;
            match layout {
                PartialClearLayout::Lanes {
                    lane_bytes,
                    native_mask,
                } => {
                    for (lane_idx, &enabled) in native_mask.iter().enumerate() {
                        if enabled {
                            let start = lane_idx.saturating_mul(lane_bytes);
                            let end = start.saturating_add(lane_bytes);
                            if let (Some(dst_lane), Some(src_lane)) =
                                (dst.get_mut(start..end), clear_pixel_native.get(start..end))
                            {
                                dst_lane.copy_from_slice(src_lane);
                            }
                        }
                    }
                }
                PartialClearLayout::PackedX1R5G5B5 { bit_mask } => {
                    if let (Some(&[o0, o1]), Some(&[n0, n1])) = (
                        dst.first_chunk::<2>(),
                        clear_pixel_native.first_chunk::<2>(),
                    ) {
                        let old_word = u16::from_le_bytes([o0, o1]);
                        let new_word = u16::from_le_bytes([n0, n1]);
                        let merged = old_word ^ ((old_word ^ new_word) & bit_mask);
                        dst.copy_from_slice(&merged.to_le_bytes());
                    }
                }
            }
        }
    }
    Ok(out)
}

fn apply_zeta_clear_rect_ds(
    fmt: MaxwellZetaFormat,
    existing_raw: &mut [u8],
    width: u32,
    rect: Maxwell3dScissor,
    clear_depth: Option<f32>,
    clear_stencil: Option<u8>,
) -> Result<(), GpuExecError> {
    if let Some(d) = clear_depth
        && !(0.0..=1.0).contains(&d)
    {
        return Err(GpuExecError::InvalidSurface(
            "maxwell3d_invalid_clear_depth",
        ));
    }
    let bpp = usize::try_from(fmt.bytes_per_pixel())
        .map_err(|_| GpuExecError::InvalidSurface("maxwell3d_invalid_clear_rect"))?;
    let x0 = u32::try_from(rect.x)
        .map_err(|_| GpuExecError::InvalidSurface("maxwell3d_invalid_clear_rect"))?;
    let y0 = u32::try_from(rect.y)
        .map_err(|_| GpuExecError::InvalidSurface("maxwell3d_invalid_clear_rect"))?;
    let x1 = x0
        .checked_add(rect.width)
        .ok_or(GpuExecError::InvalidSurface("maxwell3d_invalid_clear_rect"))?;
    let y1 = y0
        .checked_add(rect.height)
        .ok_or(GpuExecError::InvalidSurface("maxwell3d_invalid_clear_rect"))?;
    if x1 > width {
        return Err(GpuExecError::InvalidSurface("maxwell3d_invalid_clear_rect"));
    }
    let depth_word = clear_depth.map(|d| match fmt {
        MaxwellZetaFormat::Z24UnormS8Uint
        | MaxwellZetaFormat::S8Z24Unorm
        | MaxwellZetaFormat::X8Z24Unorm
        | MaxwellZetaFormat::V8Z24Unorm => f32_to_z24(d).to_le_bytes(),
        MaxwellZetaFormat::Z32Float
        | MaxwellZetaFormat::Z16Unorm
        | MaxwellZetaFormat::S8Uint
        | MaxwellZetaFormat::Z32FloatX24S8Uint => d.to_le_bytes(),
    });
    for y in y0..y1 {
        let row_px = usize::try_from(y)
            .ok()
            .and_then(|yu| {
                usize::try_from(width)
                    .ok()
                    .and_then(|wu| yu.checked_mul(wu))
            })
            .ok_or(GpuExecError::InvalidSurface("maxwell3d_invalid_clear_rect"))?;
        for x in x0..x1 {
            let px_off = usize::try_from(x)
                .ok()
                .and_then(|xu| row_px.checked_add(xu))
                .and_then(|p| p.checked_mul(bpp))
                .ok_or(GpuExecError::InvalidSurface("maxwell3d_invalid_clear_rect"))?;
            let dst = existing_raw
                .get_mut(px_off..px_off.saturating_add(bpp))
                .ok_or(GpuExecError::InvalidSurface("maxwell3d_invalid_clear_rect"))?;
            write_zeta_pixel_ds(fmt, dst, depth_word, clear_stencil)?;
        }
    }
    Ok(())
}

fn prepare_zeta_clear_raw_slice(
    zeta: &viberden_gpu_core::Maxwell3dZetaTarget,
    origin_z: u32,
    rect: Maxwell3dScissor,
    clear_depth: Option<f32>,
    clear_stencil: Option<u8>,
    turing_gob_swap: bool,
    bus: &mut dyn GpuMemoryBus,
) -> Result<Vec<u8>, GpuExecError> {
    let (fmt, mut raw, _) =
        read_zeta_raw_with_swizzled_slice(zeta, origin_z, bus, None, turing_gob_swap)?;
    apply_zeta_clear_rect_ds(fmt, &mut raw, zeta.width, rect, clear_depth, clear_stencil)?;
    Ok(raw)
}

type FetchedDrawStorageImages = (
    Vec<WorkerStorageImage>,
    Vec<StorageImageWriteback>,
    Vec<(viberden_gpu_core::GpuVAddrRange, bool)>,
);

#[derive(Default)]
struct StageStorageImageAcc {
    images: Vec<WorkerStorageImage>,
    writebacks: Vec<StorageImageWriteback>,
    ranges: Vec<(viberden_gpu_core::GpuVAddrRange, bool)>,
}

fn read_cbuf_word(
    cb: &viberden_gpu_core::Maxwell3dConstBufferBinding,
    byte_offset: u32,
    oob: &'static str,
    bus: &mut dyn GpuMemoryBus,
) -> Result<u32, GpuExecError> {
    if byte_offset.checked_add(4).is_none_or(|end| end > cb.size) {
        return Err(GpuExecError::InvalidSurface(oob));
    }
    let va = cb
        .address
        .checked_add(ByteLen::new(u64::from(byte_offset)))
        .ok_or(GpuExecError::InvalidSurface(oob))?;
    let mut word = [0u8; 4];
    bus.read_gpu(va, &mut word)?;
    Ok(u32::from_le_bytes(word))
}

#[cfg(test)]
#[expect(
    clippy::too_many_arguments,
    reason = "fetches graphics storage images with optional Ampere NativeRootTables and GOB swap"
)]
fn fetch_stage_graphics_storage_images(
    stage: ShaderStage,
    bindings: &[viberden_shader::ir::StorageImageBinding],
    stage_cbufs: &[Option<viberden_gpu_core::Maxwell3dConstBufferBinding>],
    native_root_tables: Option<&NativeRootTables>,
    bindless_cb_slot: u32,
    tic_pool: viberden_gpu_core::Maxwell3dDescriptorPool,
    turing_gob_swap: bool,
    bus: &mut dyn GpuMemoryBus,
    acc: &mut StageStorageImageAcc,
) -> Result<(), GpuExecError> {
    fetch_stage_graphics_storage_images_diag(
        stage,
        bindings,
        stage_cbufs,
        native_root_tables,
        bindless_cb_slot,
        tic_pool,
        turing_gob_swap,
        true,
        bus,
        acc,
        None,
    )
}

#[expect(
    clippy::too_many_arguments,
    reason = "fetches graphics storage images with optional Ampere NativeRootTables, GOB swap, and diagnostics"
)]
fn fetch_stage_graphics_storage_images_diag(
    stage: ShaderStage,
    bindings: &[viberden_shader::ir::StorageImageBinding],
    stage_cbufs: &[Option<viberden_gpu_core::Maxwell3dConstBufferBinding>],
    native_root_tables: Option<&NativeRootTables>,
    bindless_cb_slot: u32,
    tic_pool: viberden_gpu_core::Maxwell3dDescriptorPool,
    turing_gob_swap: bool,
    extended_formats_supported: bool,
    bus: &mut dyn GpuMemoryBus,
    acc: &mut StageStorageImageAcc,
    mut last_err: Option<&mut Option<String>>,
) -> Result<(), GpuExecError> {
    for img in bindings {
        if img.dim == viberden_shader::ir::StorageImageDim::Buffer1D {
            if let Some(slot) = last_err.as_deref_mut() {
                *slot = Some(format!(
                    "maxwell3d_storage_image_dim: unsupported Buffer1D storage image stage={stage:?} binding={}",
                    img.binding
                ));
            }
            return Err(GpuExecError::UnsupportedOp {
                op: "maxwell3d_storage_image_dim",
            });
        }
        let cb_slot = img.handle.cbuf_binding.unwrap_or(bindless_cb_slot);
        let handle = if NativeRootTables::is_bank(cb_slot) {
            viberden_shader::ir::read_handle(img.handle.cbuf_byte_offset, |offset| {
                read_native_root_table_word(
                    native_root_tables,
                    cb_slot,
                    offset,
                    "maxwell3d_storage_image_cbuf_oob",
                )
            })?
        } else {
            let cb_slot_idx = usize::try_from(cb_slot)
                .map_err(|_| GpuExecError::InvalidSurface("maxwell3d_storage_image_cbuf_oob"))?;
            let cb = stage_cbufs.get(cb_slot_idx).and_then(|opt| *opt).ok_or(
                GpuExecError::InvalidSurface("maxwell3d_storage_image_unbound_cbuf"),
            )?;
            viberden_shader::ir::read_handle(img.handle.cbuf_byte_offset, |offset| {
                read_cbuf_word(&cb, offset, "maxwell3d_storage_image_cbuf_oob", bus)
            })?
        };
        let tic_index = handle & 0x000F_FFFF;
        if tic_index > tic_pool.limit {
            return Err(GpuExecError::InvalidSurface("maxwell3d_tic_pool_oob"));
        }
        let tic_va = tic_pool
            .address
            .checked_add(ByteLen::new(
                u64::from(tic_index).saturating_mul(DESCRIPTOR_BYTES),
            ))
            .ok_or(GpuExecError::InvalidSurface("maxwell3d_tic_pool_oob"))?;
        let mut tic_raw = [0u8; 32];
        bus.read_gpu(tic_va, &mut tic_raw)?;
        let mut tic_words = [0u32; 8];
        for (dst, &chunk) in tic_words.iter_mut().zip(tic_raw.as_chunks::<4>().0) {
            *dst = u32::from_le_bytes(chunk);
        }
        let tic = TicDescriptor::decode(tic_words)
            .map_err(|_| GpuExecError::InvalidSurface("maxwell3d_invalid_tic_descriptor"))?;
        if tic_format_info(tic.format).is_none_or(|i| i.is_compressed) {
            return Err(GpuExecError::UnsupportedOp {
                op: "maxwell3d_storage_image_compressed_unsupported",
            });
        }
        // Storage images only address the single bound mip level `res_min_mip_level`; clamp
        // `res_max_mip_level` when decoding so unused higher mip levels are neither read nor
        // faulted on while preserving `max_mip_level` for `layer_stride` and tile-height math.
        let mut slice_tic = tic;
        slice_tic.res_max_mip_level = slice_tic.res_min_mip_level.min(slice_tic.max_mip_level);
        let decoded = match read_tic_texture_data_with_gob_swap_diag(
            &slice_tic,
            turing_gob_swap,
            bus,
            last_err.as_deref_mut(),
        ) {
            Ok(d) => d,
            Err(err) => {
                if let GpuExecError::UnmappedGpuVa { gpu_va, len } = err
                    && let Some(slot) = last_err.as_deref_mut()
                {
                    *slot = Some(format_tic_unmapped_diagnostic(
                        "graphics_storage_image",
                        img.binding,
                        &tic,
                        gpu_va,
                        len,
                    ));
                }
                return Err(err);
            }
        };
        validate_storage_image_tic_view(img.dim, &tic, &decoded)?;
        let storage_vk_format = storage_image_linear_vk_format(decoded.vk_format);
        let bpp = match validate_storage_image_format_compat_with_caps(
            img.format,
            storage_vk_format,
            extended_formats_supported,
        ) {
            Ok(b) => b,
            Err(err) => {
                if let Some(slot) = last_err.as_deref_mut() {
                    *slot = Some(format!(
                        "{err:?}: stage={stage:?} shader_fmt={:?} vk_format={:?} (linear={:?}) tic_format=0x{:02x} binding={} extended_formats_supported={}",
                        img.format,
                        decoded.vk_format,
                        storage_vk_format,
                        tic.format.raw(),
                        img.binding,
                        extended_formats_supported,
                    ));
                }
                return Err(err);
            }
        };
        let layout = resolve_storage_image_slice_layout(img.dim, &tic, &decoded, bpp)?;
        let slice_pixels = decoded
            .pixels
            .get(..layout.slice_byte_len)
            .ok_or(GpuExecError::InvalidSurface(
                "maxwell3d_storage_image_overflow",
            ))?
            .to_vec();
        acc.ranges.extend(
            layout
                .slice_ranges
                .iter()
                .copied()
                .map(|r| (r, img.writable)),
        );
        if img.writable {
            acc.writebacks.push(StorageImageWriteback {
                binding: img.binding,
                tic,
                guest_va: layout.guest_va,
                layer_stride: layout.layer_stride,
                slice_footprint: layout.slice_footprint,
                width: layout.width,
                height: layout.height,
                depth: layout.depth,
                array_layers: layout.array_layers,
                bpp,
                block_height_log2: layout.block_height_log2,
                block_depth_log2: layout.block_depth_log2,
            });
        }
        acc.images.push(WorkerStorageImage {
            stage,
            binding: img.binding,
            target: layout.target,
            vk_format: storage_vk_format,
            width: layout.width,
            height: layout.height,
            depth: layout.depth,
            array_layers: layout.array_layers,
            writable: img.writable,
            pixels: slice_pixels,
        });
    }
    Ok(())
}

#[cfg(test)]
fn fetch_all_draw_storage_images(
    vs_imgs: &[viberden_shader::ir::StorageImageBinding],
    fs_imgs: &[viberden_shader::ir::StorageImageBinding],
    cmd: &Maxwell3dDrawSnapshot,
    bus: &mut dyn GpuMemoryBus,
) -> Result<FetchedDrawStorageImages, GpuExecError> {
    fetch_all_draw_storage_images_with_gob_swap(vs_imgs, fs_imgs, None, cmd, false, true, bus, None)
}

#[expect(
    clippy::too_many_arguments,
    reason = "each argument has a different owner"
)]
fn fetch_all_draw_storage_images_with_gob_swap(
    vs_imgs: &[viberden_shader::ir::StorageImageBinding],
    fs_imgs: &[viberden_shader::ir::StorageImageBinding],
    opt_stages: Option<&OptionalDrawStages>,
    cmd: &Maxwell3dDrawSnapshot,
    turing_gob_swap: bool,
    extended_formats_supported: bool,
    bus: &mut dyn GpuMemoryBus,
    mut last_err: Option<&mut Option<String>>,
) -> Result<FetchedDrawStorageImages, GpuExecError> {
    let mut acc = StageStorageImageAcc::default();
    let root_tables = cmd.native_root_tables.as_deref();
    fetch_stage_graphics_storage_images_diag(
        ShaderStage::Vertex,
        vs_imgs,
        &cmd.const_buffers[BIND_GROUP_STAGE_VERTEX],
        root_tables,
        cmd.bindless_texture_cb_slot,
        cmd.tic_pool,
        turing_gob_swap,
        extended_formats_supported,
        bus,
        &mut acc,
        last_err.as_deref_mut(),
    )?;
    if let Some(opt) = opt_stages {
        opt.try_for_each_stage(|stage, bg_stage, tr| {
            fetch_stage_graphics_storage_images_diag(
                stage,
                &tr.resources.storage_images,
                stage_const_buffers(cmd, bg_stage),
                root_tables,
                cmd.bindless_texture_cb_slot,
                cmd.tic_pool,
                turing_gob_swap,
                extended_formats_supported,
                bus,
                &mut acc,
                last_err.as_deref_mut(),
            )
        })?;
    }
    fetch_stage_graphics_storage_images_diag(
        ShaderStage::Fragment,
        fs_imgs,
        &cmd.const_buffers[BIND_GROUP_STAGE_FRAGMENT],
        root_tables,
        cmd.bindless_texture_cb_slot,
        cmd.tic_pool,
        turing_gob_swap,
        extended_formats_supported,
        bus,
        &mut acc,
        last_err,
    )?;
    Ok((acc.images, acc.writebacks, acc.ranges))
}

#[derive(Default)]
struct ResidentStorageImageAcc {
    images: Vec<WorkerStorageImage>,
    resident: Vec<ResidentGraphicsStorageImageReq>,
    writebacks: Vec<StorageImageWriteback>,
    ranges: Vec<(viberden_gpu_core::GpuVAddrRange, bool)>,
}

#[expect(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    reason = "resolves graphics storage images, keeping 2D/Array2D mip-0 images resident in VRAM"
)]
fn fetch_stage_graphics_storage_images_resident(
    stage: ShaderStage,
    bindings: &[viberden_shader::ir::StorageImageBinding],
    stage_cbufs: &[Option<viberden_gpu_core::Maxwell3dConstBufferBinding>],
    native_root_tables: Option<&NativeRootTables>,
    bindless_cb_slot: u32,
    tic_pool: viberden_gpu_core::Maxwell3dDescriptorPool,
    turing_gob_swap: bool,
    extended_formats_supported: bool,
    allow_resident: bool,
    snapshots: &[ResidentSurfaceSnapshot],
    active_write_ranges: &[(u64, u64)],
    phys_range_cache: &mut PhysRangeCache,
    bus: &mut dyn GpuMemoryBus,
    acc: &mut ResidentStorageImageAcc,
    mut last_err: Option<&mut Option<String>>,
) -> Result<(), GpuExecError> {
    use viberden_shader::ir::StorageImageDim;
    for img in bindings {
        if img.dim == StorageImageDim::Buffer1D {
            if let Some(slot) = last_err.as_deref_mut() {
                *slot = Some(format!(
                    "maxwell3d_storage_image_dim: unsupported Buffer1D storage image stage={stage:?} binding={}",
                    img.binding
                ));
            }
            return Err(GpuExecError::UnsupportedOp {
                op: "maxwell3d_storage_image_dim",
            });
        }
        let cb_slot = img.handle.cbuf_binding.unwrap_or(bindless_cb_slot);
        let handle = if NativeRootTables::is_bank(cb_slot) {
            viberden_shader::ir::read_handle(img.handle.cbuf_byte_offset, |offset| {
                read_native_root_table_word(
                    native_root_tables,
                    cb_slot,
                    offset,
                    "maxwell3d_storage_image_cbuf_oob",
                )
            })?
        } else {
            let cb_slot_idx = usize::try_from(cb_slot)
                .map_err(|_| GpuExecError::InvalidSurface("maxwell3d_storage_image_cbuf_oob"))?;
            let cb = stage_cbufs.get(cb_slot_idx).and_then(|opt| *opt).ok_or(
                GpuExecError::InvalidSurface("maxwell3d_storage_image_unbound_cbuf"),
            )?;
            viberden_shader::ir::read_handle(img.handle.cbuf_byte_offset, |offset| {
                read_cbuf_word(&cb, offset, "maxwell3d_storage_image_cbuf_oob", bus)
            })?
        };
        let tic_index = handle & 0x000F_FFFF;
        if tic_index > tic_pool.limit {
            return Err(GpuExecError::InvalidSurface("maxwell3d_tic_pool_oob"));
        }
        let tic_va = tic_pool
            .address
            .checked_add(ByteLen::new(
                u64::from(tic_index).saturating_mul(DESCRIPTOR_BYTES),
            ))
            .ok_or(GpuExecError::InvalidSurface("maxwell3d_tic_pool_oob"))?;
        let mut tic_raw = [0u8; 32];
        bus.read_gpu(tic_va, &mut tic_raw)?;
        let mut tic_words = [0u32; 8];
        for (dst, &chunk) in tic_words.iter_mut().zip(tic_raw.as_chunks::<4>().0) {
            *dst = u32::from_le_bytes(chunk);
        }
        let tic = TicDescriptor::decode(tic_words)
            .map_err(|_| GpuExecError::InvalidSurface("maxwell3d_invalid_tic_descriptor"))?;
        if tic_format_info(tic.format).is_none_or(|i| i.is_compressed) {
            return Err(GpuExecError::UnsupportedOp {
                op: "maxwell3d_storage_image_compressed_unsupported",
            });
        }
        let mut slice_tic = tic;
        slice_tic.res_max_mip_level = slice_tic.res_min_mip_level.min(slice_tic.max_mip_level);

        if allow_resident
            && matches!(img.dim, StorageImageDim::Dim2D | StorageImageDim::Array2D)
            && tic.res_min_mip_level == 0
            && let Ok(meta) = decode_tic_metadata_with_format(&slice_tic)
            && validate_storage_image_tic_view(img.dim, &tic, &meta).is_ok()
            && let storage_vk_format = storage_image_linear_vk_format(meta.vk_format)
            && let Ok(bpp) = validate_storage_image_format_compat_with_caps(
                img.format,
                storage_vk_format,
                extended_formats_supported,
            )
            && let Ok(layout) = resolve_storage_image_slice_layout(img.dim, &tic, &meta, bpp)
            && layout.depth == 1
            && layout.array_layers >= 1
        {
            let mut layer_phys_ranges: Vec<Vec<(u64, u64)>> =
                Vec::with_capacity(layout.slice_ranges.len());
            let mut all_phys: Vec<(u64, u64)> = Vec::new();
            let mut phys_ok = !layout.slice_ranges.is_empty();
            for &sr in &layout.slice_ranges {
                match phys_range_cache.resolve(sr.gpu_va(), sr.len(), bus) {
                    Ok(pr) if !pr.is_empty() => {
                        all_phys.extend_from_slice(&pr);
                        layer_phys_ranges.push(pr.to_vec());
                    }
                    _ => {
                        phys_ok = false;
                        break;
                    }
                }
            }
            if phys_ok && !all_phys.is_empty() {
                normalize_phys_ranges(&mut all_phys);
                let overlaps_active = ranges_overlap(&all_phys, active_write_ranges)
                    || acc
                        .resident
                        .iter()
                        .any(|other| ranges_overlap(&all_phys, &other.key.phys_ranges));
                if !overlaps_active {
                    let surf_layout = if tic.header_version == TicHeaderVersion::Pitch {
                        ResidentSurfaceLayout::Linear {
                            pitch_bytes: tic.pitch_bytes,
                        }
                    } else {
                        ResidentSurfaceLayout::BlockLinear {
                            block_height_log2: layout.block_height_log2,
                            block_depth_log2: layout.block_depth_log2,
                        }
                    };
                    let key = ResidentSurfaceKey {
                        phys_ranges: Arc::from(all_phys),
                        width: layout.width,
                        height: layout.height,
                        depth: 1,
                        is_3d: false,
                        array_layers: layout.array_layers,
                        bpp_bytes: bpp,
                        layout: surf_layout,
                        sample_count: Maxwell3dSampleCount::S1,
                        is_depth_stencil: false,
                        canonical_format: canonical_resident_color_format(storage_vk_format),
                        zeta_guest_format: None,
                    };
                    let snap = snapshots.iter().find(|s| s.key == key);
                    let is_hit = snap.is_some_and(|s| {
                        s.dirty_on_gpu
                            || (!s.page_stamps.is_empty()
                                && (matches!(layout.slice_ranges.as_slice(), [slice]
                                    if s.region_write_epoch.is_some()
                                        && bus.region_write_epoch_for_gpu_range(
                                            slice.gpu_va(),
                                            slice.len(),
                                        ) == s.region_write_epoch)
                                    || layout.slice_ranges.iter().all(|sr| {
                                        bus.validate_gpu_page_epochs_for_range(
                                            sr.gpu_va(),
                                            sr.len(),
                                            &s.page_stamps,
                                        )
                                    })))
                    });
                    let mut page_stamps_vec = Vec::new();
                    let (initial_pixels, region_write_epoch) = if is_hit {
                        (None, None)
                    } else {
                        let rwe = if img.writable {
                            None
                        } else {
                            for &sr in &layout.slice_ranges {
                                if let Ok(Some(stamps)) =
                                    bus.arm_ro_gpu_range(sr.gpu_va(), sr.len())
                                {
                                    page_stamps_vec.extend_from_slice(&stamps);
                                }
                            }
                            if let [slice] = layout.slice_ranges.as_slice() {
                                bus.region_write_epoch_for_gpu_range(slice.gpu_va(), slice.len())
                            } else {
                                None
                            }
                        };
                        let decoded = read_tic_texture_data_with_gob_swap_diag(
                            &slice_tic,
                            turing_gob_swap,
                            bus,
                            last_err.as_deref_mut(),
                        )?;
                        let slice_pixels = decoded
                            .pixels
                            .get(..layout.slice_byte_len)
                            .ok_or(GpuExecError::InvalidSurface(
                                "maxwell3d_storage_image_overflow",
                            ))?
                            .to_vec();
                        (Some(slice_pixels), rwe)
                    };
                    let packing_meta = ResidentSurfacePackingMeta::StorageImage {
                        width: layout.width,
                        height: layout.height,
                        depth: 1,
                        array_layers: layout.array_layers,
                        bpp_bytes: bpp,
                        is_pitch: tic.header_version == TicHeaderVersion::Pitch,
                        pitch_bytes: tic.pitch_bytes,
                        block_height_log2: layout.block_height_log2,
                        block_depth_log2: layout.block_depth_log2,
                        layer_phys_ranges,
                    };
                    acc.ranges.extend(
                        layout
                            .slice_ranges
                            .iter()
                            .copied()
                            .map(|r| (r, img.writable)),
                    );
                    acc.resident.push(ResidentGraphicsStorageImageReq {
                        stage,
                        descriptor_binding: img.binding,
                        target: layout.target,
                        handle: snap.and_then(|s| s.handle),
                        key,
                        vk_format: storage_vk_format,
                        writable: img.writable,
                        initial_pixels,
                        packing_meta,
                        region_write_epoch,
                        page_stamps: Arc::from(page_stamps_vec),
                    });
                    continue;
                }
            }
        }

        // Fallback to transient upload/readback path for non-resident bindings (3D, mip > 0, Verify, etc.).
        let mut tmp_acc = StageStorageImageAcc::default();
        fetch_stage_graphics_storage_images_diag(
            stage,
            std::slice::from_ref(img),
            stage_cbufs,
            native_root_tables,
            bindless_cb_slot,
            tic_pool,
            turing_gob_swap,
            extended_formats_supported,
            bus,
            &mut tmp_acc,
            last_err.as_deref_mut(),
        )?;
        acc.images.extend(tmp_acc.images);
        acc.writebacks.extend(tmp_acc.writebacks);
        acc.ranges.extend(tmp_acc.ranges);
    }
    Ok(())
}

#[cfg(test)]
#[cfg(test)]
fn check_cross_class_storage_image_aliases(
    storage_img_ranges: &[(viberden_gpu_core::GpuVAddrRange, bool)],
    ssbo_ranges: &[(viberden_gpu_core::GpuVAddrRange, bool)],
    textures_2d: &[DecodedTexture2d],
    rts: &[Option<Maxwell3dRenderTarget>],
    active_zeta: Option<viberden_gpu_core::Maxwell3dZetaTarget>,
    bus: &dyn GpuMemoryBus,
    alias_rejects: &mut u64,
) -> Result<(), GpuExecError> {
    check_cross_class_storage_image_aliases_with_extra_tex(
        storage_img_ranges,
        ssbo_ranges,
        textures_2d,
        &[],
        rts,
        active_zeta,
        bus,
        alias_rejects,
        None,
    )
}

#[expect(
    clippy::too_many_arguments,
    reason = "checks cross-class storage image aliases against SSBOs, normal+resident textures, RTs, and ZETA"
)]
fn check_cross_class_storage_image_aliases_with_extra_tex(
    storage_img_ranges: &[(viberden_gpu_core::GpuVAddrRange, bool)],
    ssbo_ranges: &[(viberden_gpu_core::GpuVAddrRange, bool)],
    textures_2d: &[DecodedTexture2d],
    extra_tex_ranges: &[viberden_gpu_core::GpuVAddrRange],
    rts: &[Option<Maxwell3dRenderTarget>],
    active_zeta: Option<viberden_gpu_core::Maxwell3dZetaTarget>,
    bus: &dyn GpuMemoryBus,
    alias_rejects: &mut u64,
    mut last_err: Option<&mut Option<String>>,
) -> Result<(), GpuExecError> {
    if storage_img_ranges.is_empty() {
        return Ok(());
    }
    record_ssbo_alias_reject(
        reject_overlapping_writable_ssbos_diag(storage_img_ranges, bus, last_err.as_deref_mut()),
        alias_rejects,
    )?;
    let mut other_ranges: Vec<(viberden_gpu_core::GpuVAddrRange, bool, String)> = ssbo_ranges
        .iter()
        .map(|&(r, w)| (r, w, "ssbo".to_string()))
        .collect();
    for tex in textures_2d {
        if !tex.guest_ranges.is_empty() {
            other_ranges.extend(
                tex.guest_ranges
                    .iter()
                    .copied()
                    .map(|r| (r, false, "tex".to_string())),
            );
        } else if let Some(r) = tex.guest_range {
            other_ranges.push((r, false, "tex".to_string()));
        }
    }
    for &r in extra_tex_ranges {
        other_ranges.push((r, false, "resident_tex".to_string()));
    }
    for (slot, opt_rt) in rts.iter().enumerate() {
        if let Some(rt) = opt_rt {
            other_ranges.push((
                rt.range,
                true,
                format!(
                    "rt[{slot}]({}x{}x{} fmt=0x{:x} vol={})",
                    rt.width, rt.height, rt.depth, rt.format, rt.is_volume
                ),
            ));
        }
    }
    if let Some(z) = active_zeta {
        other_ranges.push((
            z.range,
            true,
            format!(
                "zeta({}x{}x{} fmt=0x{:x})",
                z.width, z.height, z.depth, z.format
            ),
        ));
    }
    for &(img_r, img_w) in storage_img_ranges {
        for (other_r, other_w, other_kind) in &other_ranges {
            if (img_w || *other_w) && gpu_ranges_alias(img_r, *other_r, bus)? {
                if let Some(slot) = last_err.as_deref_mut() {
                    *slot = Some(format!(
                        "maxwell3d_ssbo_overlapping_writable_alias: storage_image=0x{:x}+0x{:x} (writable={}) aliases {}=0x{:x}+0x{:x} (writable={})",
                        img_r.gpu_va().get(),
                        img_r.len().get(),
                        img_w,
                        other_kind,
                        other_r.gpu_va().get(),
                        other_r.len().get(),
                        other_w,
                    ));
                }
                return record_ssbo_alias_reject(
                    Err(GpuExecError::UnsupportedOp {
                        op: "maxwell3d_ssbo_overlapping_writable_alias",
                    }),
                    alias_rejects,
                );
            }
        }
    }
    Ok(())
}

type InitialZetaState = (
    Option<(
        viberden_gpu_core::maxwell::Maxwell3dZetaTarget,
        MaxwellZetaFormat,
        Vec<u8>,
        Option<Vec<u8>>,
    )>,
    Option<Vec<u8>>,
    Option<Vec<u8>>,
    MaxwellDepthFormat,
);

fn crop_linear_rect(
    bytes: &[u8],
    src_w: u32,
    dst_w: u32,
    dst_h: u32,
    elem_bytes: usize,
) -> Vec<u8> {
    if src_w == dst_w {
        let len = (dst_w as usize)
            .saturating_mul(dst_h as usize)
            .saturating_mul(elem_bytes);
        return bytes.get(..len).unwrap_or(bytes).to_vec();
    }
    let row_src = (src_w as usize).saturating_mul(elem_bytes);
    let row_dst = (dst_w as usize).saturating_mul(elem_bytes);
    let mut out = vec![0u8; row_dst.saturating_mul(dst_h as usize)];
    for y in 0..dst_h as usize {
        let s_off = y.saturating_mul(row_src);
        let d_off = y.saturating_mul(row_dst);
        if let (Some(src_row), Some(dst_row)) = (
            bytes.get(s_off..s_off.saturating_add(row_dst)),
            out.get_mut(d_off..d_off.saturating_add(row_dst)),
        ) {
            dst_row.copy_from_slice(src_row);
        }
    }
    out
}

fn merge_linear_rect(
    dst: &mut [u8],
    dst_w: u32,
    src: &[u8],
    src_w: u32,
    src_h: u32,
    elem_bytes: usize,
) {
    if dst_w == src_w && dst.len() == src.len() {
        dst.copy_from_slice(src);
        return;
    }
    let row_dst = (dst_w as usize).saturating_mul(elem_bytes);
    let row_src = (src_w as usize).saturating_mul(elem_bytes);
    for y in 0..src_h as usize {
        let d_off = y.saturating_mul(row_dst);
        let s_off = y.saturating_mul(row_src);
        if let (Some(dst_row), Some(src_row)) = (
            dst.get_mut(d_off..d_off.saturating_add(row_src)),
            src.get(s_off..s_off.saturating_add(row_src)),
        ) {
            dst_row.copy_from_slice(src_row);
        }
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "reads optional ZETA attachment with cropping and Switch 2 GOB swap"
)]
fn fetch_initial_zeta_for_draw(
    cmd: &Maxwell3dDrawSnapshot,
    depth_state: DepthState,
    stencil_enable: bool,
    fb_w: u32,
    fb_h: u32,
    turing_gob_swap: bool,
    bus: &mut dyn GpuMemoryBus,
    scratch: &mut DrawScratchBuffers,
) -> Result<InitialZetaState, GpuExecError> {
    let need_depth =
        depth_state.test_enable || depth_state.write_enable || depth_state.bounds_test_enable;
    let (zeta_state, initial_depth_d32, initial_stencil_u8) = if need_depth || stencil_enable {
        let zeta = cmd
            .zeta
            .ok_or(GpuExecError::InvalidSurface("maxwell3d_missing_zeta"))?;
        let (zeta_fmt, raw_zeta, swizzled_zeta) =
            read_zeta_raw_with_swizzled_gob_swap(&zeta, bus, Some(scratch), turing_gob_swap)?;
        let (d32, s8) = unpack_zeta_depth_stencil(zeta_fmt, &raw_zeta, need_depth, stencil_enable)?;
        let cropped_d32 = d32.map(|v| {
            if zeta.width == fb_w && zeta.height == fb_h {
                v
            } else {
                crop_linear_rect(&v, zeta.width, fb_w, fb_h, 4)
            }
        });
        let cropped_s8 = s8.map(|v| {
            if zeta.width == fb_w && zeta.height == fb_h {
                v
            } else {
                crop_linear_rect(&v, zeta.width, fb_w, fb_h, 1)
            }
        });
        (
            Some((zeta, zeta_fmt, raw_zeta, swizzled_zeta)),
            cropped_d32,
            cropped_s8,
        )
    } else {
        (None, None, None)
    };
    let depth_format = zeta_state
        .as_ref()
        .map_or(Ok(MaxwellDepthFormat::D32SfloatS8Uint), |(_, fmt, _, _)| {
            map_zeta_host_depth(*fmt)
        })?;
    Ok((
        zeta_state,
        initial_depth_d32,
        initial_stencil_u8,
        depth_format,
    ))
}

#[cfg(test)]
fn write_storage_image_readbacks_to_bus(
    writebacks: &[StorageImageWriteback],
    readbacks: &[(u32, Vec<u8>)],
    bus: &mut dyn GpuMemoryBus,
) -> Result<(), GpuExecError> {
    write_storage_image_readbacks_to_bus_gob_swap(writebacks, readbacks, false, bus)
}

fn write_storage_image_readbacks_to_bus_gob_swap(
    writebacks: &[StorageImageWriteback],
    readbacks: &[(u32, Vec<u8>)],
    turing_gob_swap: bool,
    bus: &mut dyn GpuMemoryBus,
) -> Result<(), GpuExecError> {
    for (binding, pixels) in readbacks {
        if let Some(wb) = writebacks.iter().find(|e| e.binding == *binding) {
            write_storage_image_readback_to_bus_with_gob_swap(wb, pixels, turing_gob_swap, bus)?;
        }
    }
    Ok(())
}

#[expect(
    clippy::too_many_arguments,
    reason = "fetches VS and FS constant buffers with optional zero-readback resident SSBO UBO binding"
)]
fn fetch_all_draw_cbufs_cached(
    vs_tr: &viberden_shader::TranslateResult,
    fs_tr: &viberden_shader::TranslateResult,
    opt_stages: Option<&OptionalDrawStages>,
    cmd: &Maxwell3dDrawSnapshot,
    bus: &mut dyn GpuMemoryBus,
    cbuf_cache: &mut CbufReadCache,
    mut resident_ubo_ctx: Option<ResidentUboCtx<'_>>,
    zero_cbuf_counter: &AtomicU64,
    cbufs: &mut Vec<(ShaderStage, u32, CbufData)>,
    cbuf_ids: &mut Vec<u64>,
) -> Result<(), GpuExecError> {
    cbufs.clear();
    cbuf_ids.clear();
    if let Some((_, _, out_res_ubos)) = resident_ubo_ctx.as_mut() {
        out_res_ubos.clear();
    }
    let mut vs_cpu_read_mask = 0u32;
    for ssbo in &vs_tr.resources.ssbos {
        if let Some(bit) = 1u32.checked_shl(ssbo.cbuf_binding) {
            vs_cpu_read_mask |= bit;
        }
    }
    let mut fs_cpu_read_mask = 0u32;
    for ssbo in &fs_tr.resources.ssbos {
        if let Some(bit) = 1u32.checked_shl(ssbo.cbuf_binding) {
            fs_cpu_read_mask |= bit;
        }
    }
    let root_tables = cmd.native_root_tables.as_deref();
    let epochs = CbufEpochSnapshot::capture(bus);
    fetch_stage_cbufs_cached(
        ShaderStage::Vertex,
        &vs_tr.resources.cbufs,
        vs_tr.resources.dynamic_cbuf_mask,
        vs_cpu_read_mask,
        &cmd.const_buffers[BIND_GROUP_STAGE_VERTEX],
        root_tables,
        epochs,
        bus,
        cbuf_cache,
        resident_ubo_ctx
            .as_mut()
            .map(|(sc, ds, out_r)| (&mut **sc, *ds, &mut **out_r)),
        cbufs,
        cbuf_ids,
        Some(zero_cbuf_counter),
    )?;
    if let Some(opt) = opt_stages {
        opt.try_for_each_stage(|stage, bg_stage, tr| {
            let mut stage_cpu_mask = 0u32;
            for ssbo in &tr.resources.ssbos {
                if let Some(bit) = 1u32.checked_shl(ssbo.cbuf_binding) {
                    stage_cpu_mask |= bit;
                }
            }
            fetch_stage_cbufs_cached(
                stage,
                &tr.resources.cbufs,
                tr.resources.dynamic_cbuf_mask,
                stage_cpu_mask,
                stage_const_buffers(cmd, bg_stage),
                root_tables,
                epochs,
                bus,
                cbuf_cache,
                resident_ubo_ctx
                    .as_mut()
                    .map(|(sc, ds, out_r)| (&mut **sc, *ds, &mut **out_r)),
                cbufs,
                cbuf_ids,
                Some(zero_cbuf_counter),
            )
        })?;
    }
    fetch_stage_cbufs_cached(
        ShaderStage::Fragment,
        &fs_tr.resources.cbufs,
        fs_tr.resources.dynamic_cbuf_mask,
        fs_cpu_read_mask,
        &cmd.const_buffers[BIND_GROUP_STAGE_FRAGMENT],
        root_tables,
        epochs,
        bus,
        cbuf_cache,
        resident_ubo_ctx,
        cbufs,
        cbuf_ids,
        Some(zero_cbuf_counter),
    )?;
    Ok(())
}

/// Returns one past the highest vertex index fetched by `kind`, or `0` when nothing is fetched.
fn draw_vertex_end(kind: &WorkerDrawKind, restart: bool) -> u64 {
    match kind {
        WorkerDrawKind::Arrays {
            vertex_count,
            first_vertex,
        } => u64::from(*first_vertex).saturating_add(u64::from(*vertex_count)),
        WorkerDrawKind::Indexed {
            indices,
            index_type,
            index_count,
            first_index,
            vertex_offset,
        } => {
            let size = index_type.byte_size();
            let start = u64::from(*first_index).saturating_mul(size);
            let end = start.saturating_add(u64::from(*index_count).saturating_mul(size));
            let used = usize::try_from(start)
                .ok()
                .zip(usize::try_from(end).ok())
                .and_then(|(start, end)| indices.get(start..end.min(indices.len())))
                .unwrap_or(&[]);
            let max = match index_type {
                Maxwell3dIndexType::U16 => used
                    .as_chunks::<2>()
                    .0
                    .iter()
                    .map(|c| u16::from_le_bytes(*c))
                    .filter(|&i| !restart || i != u16::MAX)
                    .max()
                    .map(u32::from),
                Maxwell3dIndexType::U32 => used
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .map(|c| u32::from_le_bytes(*c))
                    .filter(|&i| !restart || i != u32::MAX)
                    .max(),
            };
            max.map_or(0, |max| {
                u64::try_from(
                    i64::from(max)
                        .saturating_add(i64::from(*vertex_offset))
                        .saturating_add(1),
                )
                .unwrap_or(0)
            })
        }
    }
}

/// Copies the part of each vertex stream the draw reads.
///
/// The stream limit register is only an upper bound: engines leave it at the end of the address
/// space, and copying a whole shared vertex arena per draw would dominate the frame.
fn fetch_draw_vertex_buffers(
    vertex_layout: &Maxwell3dVertexLayout,
    cmd: &Maxwell3dDrawSnapshot,
    kind: &WorkerDrawKind,
    bus: &mut dyn GpuMemoryBus,
) -> Result<Vec<(u32, Vec<u8>)>, GpuExecError> {
    let vertex_end = draw_vertex_end(kind, cmd.primitive_restart.enable);
    let instance_end = u64::from(cmd.base_instance).saturating_add(u64::from(cmd.instance_count));
    let mut vertex_buffers = Vec::with_capacity(vertex_layout.streams.len());
    for stream_layout in &vertex_layout.streams {
        let stream = cmd
            .vertex_streams
            .iter()
            .find(|s| u32::from(s.index) == stream_layout.binding)
            .ok_or(GpuExecError::UnsupportedOp {
                op: "maxwell3d_vertex_stream",
            })?;
        let attr_end = stream_max_attr_end(vertex_layout, stream_layout.binding).ok_or(
            GpuExecError::InvalidSurface("maxwell3d_vertex_attribute_overflow"),
        )?;
        let elements = match stream_layout.input_rate {
            Maxwell3dVertexInputRate::Vertex => vertex_end,
            Maxwell3dVertexInputRate::Instance => instance_end,
        };
        let needed = elements
            .saturating_sub(1)
            .saturating_mul(u64::from(stream_layout.stride))
            .saturating_add(attr_end)
            // Vulkan rejects empty vertex buffers.
            .max(1);
        let len = needed.min(stream.range.len().get());
        let data = read_bounded_gpu_buffer(stream.gpu_va, len, bus)?;
        vertex_buffers.push((stream_layout.binding, data));
    }
    Ok(vertex_buffers)
}

#[expect(
    clippy::too_many_arguments,
    reason = "populates recycled vertex buffer scratch vectors using precomputed attr ends and per-slot bind memo"
)]
fn fetch_draw_vertex_buffers_cached_into(
    vertex_layout: &Maxwell3dVertexLayout,
    precomputed_attr_ends: Option<&[u64; 32]>,
    cmd: &Maxwell3dDrawSnapshot,
    vertex_end: u64,
    epochs: GeomEpochSnapshot,
    has_dirty_ssbos: bool,
    geom_cache: &mut GeomBufferCache,
    ssbo_cache: &mut SsboContentCache,
    dirty_surfaces: Option<&DirtySurfaceIndex>,
    allow_resident: bool,
    bus: &mut dyn GpuMemoryBus,
    vertex_buffers: &mut Vec<(u32, Vec<u8>)>,
    resident_vbs: &mut Vec<(u32, u64, u64, u64)>,
) -> Result<(), GpuExecError> {
    let instance_end = u64::from(cmd.base_instance).saturating_add(u64::from(cmd.instance_count));
    vertex_buffers.clear();
    resident_vbs.clear();
    if vertex_layout.streams.is_empty() {
        return Ok(());
    }
    let fallback_ends;
    let attr_ends: &[u64; 32] = if let Some(ends) = precomputed_attr_ends {
        ends
    } else {
        fallback_ends = compute_stream_attr_ends(vertex_layout)?;
        &fallback_ends
    };
    // Build an O(1) binding -> stream index table on the stack to eliminate O(S^2) `.iter().find()`.
    let mut stream_idx_by_binding = [u8::MAX; 32];
    for (i, s) in cmd.vertex_streams.iter().enumerate() {
        if let Ok(i_u8) = u8::try_from(i)
            && let Some(slot) = stream_idx_by_binding.get_mut(usize::from(s.index))
        {
            *slot = i_u8;
        }
    }
    for stream_layout in &vertex_layout.streams {
        let binding_usize = usize::try_from(stream_layout.binding).ok();
        let stream = binding_usize
            .and_then(|b| stream_idx_by_binding.get(b).copied())
            .filter(|&i| i != u8::MAX)
            .and_then(|i| cmd.vertex_streams.get(usize::from(i)))
            .or_else(|| {
                cmd.vertex_streams
                    .iter()
                    .find(|s| u32::from(s.index) == stream_layout.binding)
            })
            .ok_or(GpuExecError::UnsupportedOp {
                op: "maxwell3d_vertex_stream",
            })?;
        let attr_end = if let Some(b) = binding_usize
            && let Some(&end) = attr_ends.get(b)
        {
            end
        } else {
            stream_max_attr_end(vertex_layout, stream_layout.binding).ok_or(
                GpuExecError::InvalidSurface("maxwell3d_vertex_attribute_overflow"),
            )?
        };
        let elements = match stream_layout.input_rate {
            Maxwell3dVertexInputRate::Vertex => vertex_end,
            Maxwell3dVertexInputRate::Instance => instance_end,
        };
        let needed = elements
            .saturating_sub(1)
            .saturating_mul(u64::from(stream_layout.stride))
            .saturating_add(attr_end)
            // Vulkan rejects empty vertex buffers.
            .max(1);
        let len = needed.min(stream.range.len().get());
        if allow_resident {
            let stream_va = stream.gpu_va.get();
            let may_overlap_dirty =
                has_dirty_ssbos && geom_cache.dirty_ssbos.overlaps_va(stream_va, len);
            if may_overlap_dirty
                && let Some((cid, rel_off)) =
                    ssbo_cache.try_bind_dirty_ssbo_as_vb(stream_va, len, dirty_surfaces, bus)
            {
                resident_vbs.push((stream_layout.binding, cid, rel_off, len));
                continue;
            }
            if !may_overlap_dirty
                && let Some(b) = binding_usize
                && let Some((cid, rel_off)) =
                    geom_cache.try_get_vb_memo(b, stream_va, len, epochs, bus)
            {
                resident_vbs.push((stream_layout.binding, cid, rel_off, len));
                continue;
            }
            if let Some((cid, rel_off, _)) = geom_cache.try_get_resident(
                stream_va,
                len,
                None,
                epochs,
                may_overlap_dirty,
                binding_usize,
                None,
                bus,
            )? {
                resident_vbs.push((stream_layout.binding, cid, rel_off, len));
                continue;
            }
        }
        let data = read_bounded_gpu_buffer(stream.gpu_va, len, bus)?;
        if allow_resident {
            match geom_cache.observe_inline(stream.gpu_va.get(), data, None, bus) {
                Ok(cid) => {
                    resident_vbs.push((stream_layout.binding, cid, 0, len));
                }
                Err(inline_data) => {
                    vertex_buffers.push((stream_layout.binding, inline_data));
                }
            }
        } else {
            vertex_buffers.push((stream_layout.binding, data));
        }
    }
    Ok(())
}

/// Expands Maxwell `LineLoop` (`2`), `Quads` (`7`), and `QuadStrip` (`8`) draws into standard
/// Vulkan `LineStrip` / `TriangleList` `U32` indexed draws, matching Tegra quad triangulation
/// (`Vibeden/src/video_core/host_shaders/vulkan_quad_indexed.comp:32-35`).
#[expect(clippy::too_many_lines, reason = "one arm per emulated topology")]
fn expand_emulated_topology_draw_kind(
    cmd: &Maxwell3dDrawSnapshot,
    bus: &mut dyn GpuMemoryBus,
) -> Result<(WorkerDrawKind, MaxIndexScan, u64), GpuExecError> {
    let mut src_indices: Vec<u32> = Vec::new();
    let restart_marker: Option<u32>;
    let vertex_offset: i32;
    let cached_max_idx: Option<Option<u32>>;
    let vertex_end: u64;

    if let Some(ib) = cmd.index_buffer {
        let elem_bytes = match ib.format_bytes {
            1 | 2 | 4 => u64::from(ib.format_bytes),
            _ => {
                return Err(GpuExecError::UnsupportedOp {
                    op: "maxwell3d_index_format",
                });
            }
        };
        let start_byte = u64::from(ib.first).saturating_mul(elem_bytes);
        let slice_bytes = u64::from(ib.count).saturating_mul(elem_bytes);
        let needed = start_byte.saturating_add(slice_bytes);
        let clamped_len = needed.min(ib.range.len().get());
        let actual_slice_len = clamped_len.saturating_sub(start_byte);
        let raw = if actual_slice_len > 0 {
            let slice_va = GpuVAddr::new(ib.gpu_va.get().saturating_add(start_byte));
            read_bounded_gpu_buffer(slice_va, actual_slice_len, bus)?
        } else {
            Vec::new()
        };
        let marker = if cmd.primitive_restart.enable {
            Some(match ib.format_bytes {
                1 => u32::from(u8::MAX),
                2 => u32::from(u16::MAX),
                _ => u32::MAX,
            })
        } else {
            None
        };
        restart_marker = marker;
        let mut max_idx: Option<u32> = None;
        match ib.format_bytes {
            1 => {
                src_indices.reserve(raw.len());
                for &b in &raw {
                    let v = u32::from(b);
                    if marker != Some(v) {
                        max_idx = Some(max_idx.map_or(v, |m| m.max(v)));
                    }
                    src_indices.push(v);
                }
            }
            2 => {
                src_indices.reserve(raw.len() / 2);
                for chunk in raw.as_chunks::<2>().0 {
                    if let (Some(&b0), Some(&b1)) = (chunk.first(), chunk.get(1)) {
                        let v = u32::from(u16::from_le_bytes([b0, b1]));
                        if marker != Some(v) {
                            max_idx = Some(max_idx.map_or(v, |m| m.max(v)));
                        }
                        src_indices.push(v);
                    }
                }
            }
            _ => {
                src_indices.reserve(raw.len() / 4);
                for chunk in raw.as_chunks::<4>().0 {
                    if let (Some(&b0), Some(&b1), Some(&b2), Some(&b3)) =
                        (chunk.first(), chunk.get(1), chunk.get(2), chunk.get(3))
                    {
                        let v = u32::from_le_bytes([b0, b1, b2, b3]);
                        if marker != Some(v) {
                            max_idx = Some(max_idx.map_or(v, |m| m.max(v)));
                        }
                        src_indices.push(v);
                    }
                }
            }
        }
        vertex_offset = cmd.base_vertex;
        cached_max_idx = Some(max_idx);
        vertex_end = max_idx.map_or(0, |m| {
            u64::try_from(
                i64::from(m)
                    .saturating_add(i64::from(cmd.base_vertex))
                    .saturating_add(1),
            )
            .unwrap_or(0)
        });
    } else {
        restart_marker = None;
        vertex_offset = 0;
        cached_max_idx = None;
        vertex_end = u64::from(cmd.vertex_first).saturating_add(u64::from(cmd.vertex_count));
        let count_usize = usize::try_from(cmd.vertex_count)
            .map_err(|_| GpuExecError::InvalidSurface("maxwell3d_topology_overflow"))?;
        check_surface_limit(count_usize.saturating_mul(6).saturating_mul(4))?;
        src_indices.reserve(count_usize);
        for i in 0..cmd.vertex_count {
            src_indices.push(cmd.vertex_first.wrapping_add(i));
        }
    }

    let mut out_indices: Vec<u32> = Vec::new();
    let emit_run = |run: &[u32], out: &mut Vec<u32>| {
        match cmd.topology {
            7 => {
                // Quads: 4 verts -> 2 triangles (0, 1, 2, 0, 2, 3).
                for q in run.as_chunks::<4>().0 {
                    if let (Some(&i0), Some(&i1), Some(&i2), Some(&i3)) =
                        (q.first(), q.get(1), q.get(2), q.get(3))
                    {
                        out.extend_from_slice(&[i0, i1, i2, i0, i2, i3]);
                    }
                }
            }
            8 => {
                // QuadStrip: pairs of verts -> 2 triangles per quad (0, 3, 1, 0, 2, 3).
                let quads = run.len().saturating_sub(2) / 2;
                for p in 0..quads {
                    let base = p.saturating_mul(2);
                    if let (Some(&i0), Some(&i1), Some(&i2), Some(&i3)) = (
                        run.get(base),
                        run.get(base.saturating_add(1)),
                        run.get(base.saturating_add(2)),
                        run.get(base.saturating_add(3)),
                    ) {
                        out.extend_from_slice(&[i0, i3, i1, i0, i2, i3]);
                    }
                }
            }
            2 => {
                // LineLoop: close run of >= 2 vertices back to its first vertex.
                if let Some(&first) = run.first()
                    && run.len() >= 2
                {
                    if !out.is_empty() {
                        out.push(u32::MAX);
                    }
                    out.extend_from_slice(run);
                    out.push(first);
                }
            }
            _ => {}
        }
    };

    let estimated_out = match cmd.topology {
        7 => (src_indices.len() / 4).saturating_mul(6),
        8 => (src_indices.len().saturating_sub(2) / 2).saturating_mul(6),
        2 => src_indices.len().saturating_add(1),
        _ => 0,
    };
    check_surface_limit(estimated_out.saturating_mul(4))?;
    out_indices.reserve(estimated_out);

    if let Some(marker) = restart_marker {
        for run in src_indices.split(|&v| v == marker) {
            emit_run(run, &mut out_indices);
        }
    } else {
        emit_run(&src_indices, &mut out_indices);
    }

    let out_count = u32::try_from(out_indices.len())
        .map_err(|_| GpuExecError::InvalidSurface("maxwell3d_topology_overflow"))?;
    if out_count == 0 {
        return Ok((
            WorkerDrawKind::Arrays {
                vertex_count: 0,
                first_vertex: 0,
            },
            None,
            vertex_end,
        ));
    }
    let mut out_bytes = Vec::with_capacity(out_indices.len().saturating_mul(4));
    for idx in out_indices {
        out_bytes.extend_from_slice(&idx.to_le_bytes());
    }
    Ok((
        WorkerDrawKind::Indexed {
            indices: out_bytes,
            index_type: Maxwell3dIndexType::U32,
            index_count: out_count,
            first_index: 0,
            vertex_offset,
        },
        cached_max_idx,
        vertex_end,
    ))
}

#[expect(
    clippy::too_many_lines,
    reason = "covers indexed and direct draws with and without a resident buffer"
)]
fn resolve_worker_draw_kind_cached(
    cmd: &Maxwell3dDrawSnapshot,
    epochs: GeomEpochSnapshot,
    has_dirty_ssbos: bool,
    geom_cache: &mut GeomBufferCache,
    allow_resident: bool,
    bus: &mut dyn GpuMemoryBus,
) -> Result<ResolvedDrawKind, GpuExecError> {
    if is_emulated_topology(cmd.topology) {
        let (kind, max_idx, vertex_end) = expand_emulated_topology_draw_kind(cmd, bus)?;
        return Ok((kind, None, max_idx, vertex_end));
    }
    let Some(ib) = cmd.index_buffer else {
        let vertex_end = u64::from(cmd.vertex_first).saturating_add(u64::from(cmd.vertex_count));
        return Ok((
            WorkerDrawKind::Arrays {
                vertex_count: cmd.vertex_count,
                first_vertex: cmd.vertex_first,
            },
            None,
            None,
            vertex_end,
        ));
    };
    let index_type = match ib.format_bytes {
        1 | 2 => Maxwell3dIndexType::U16,
        4 => Maxwell3dIndexType::U32,
        _ => {
            return Err(GpuExecError::UnsupportedOp {
                op: "maxwell3d_index_format",
            });
        }
    };
    let elem_bytes = u64::from(ib.format_bytes);
    let start_byte = u64::from(ib.first).saturating_mul(elem_bytes);
    let slice_bytes = u64::from(ib.count).saturating_mul(elem_bytes);
    let needed = start_byte.saturating_add(slice_bytes);
    let clamped_len = needed.min(ib.range.len().get());
    let restart = cmd.primitive_restart.enable;
    let vertex_end_from_max = |max_idx: Option<u32>| -> u64 {
        max_idx.map_or(0, |m| {
            u64::try_from(
                i64::from(m)
                    .saturating_add(i64::from(cmd.base_vertex))
                    .saturating_add(1),
            )
            .unwrap_or(0)
        })
    };
    if allow_resident
        && (ib.format_bytes == 2 || ib.format_bytes == 4)
        && ib.count > 0
        && needed <= clamped_len
    {
        if let Some((cid, rel_off, max_idx)) = geom_cache.try_get_ib_memo(
            ib.gpu_va.get(),
            clamped_len,
            start_byte,
            slice_bytes,
            ib.format_bytes,
            restart,
            epochs,
            has_dirty_ssbos,
            bus,
        ) {
            let vertex_end = vertex_end_from_max(max_idx);
            return Ok((
                WorkerDrawKind::Indexed {
                    indices: Vec::new(),
                    index_type,
                    index_count: ib.count,
                    first_index: ib.first,
                    vertex_offset: cmd.base_vertex,
                },
                Some((cid, rel_off.saturating_add(start_byte), slice_bytes)),
                Some(max_idx),
                vertex_end,
            ));
        }
        if let Some((cid, rel_off, Some(max_idx))) = geom_cache.try_get_resident(
            ib.gpu_va.get(),
            clamped_len,
            Some((start_byte, slice_bytes, index_type, restart)),
            epochs,
            has_dirty_ssbos,
            None,
            Some(ib.format_bytes),
            bus,
        )? {
            let vertex_end = vertex_end_from_max(max_idx);
            return Ok((
                WorkerDrawKind::Indexed {
                    indices: Vec::new(),
                    index_type,
                    index_count: ib.count,
                    first_index: ib.first,
                    vertex_offset: cmd.base_vertex,
                },
                Some((cid, rel_off.saturating_add(start_byte), slice_bytes)),
                Some(max_idx),
                vertex_end,
            ));
        }
    }
    // For volatile streaming index rings (or uncacheable formats), read ONLY the drawn
    // `[start_byte .. clamped_len]` slice and emit `first_index = 0` so draws deep into a
    // per-frame streaming ring never copy dead prefix bytes before `ib.first`.
    let can_cache_ib = allow_resident
        && (ib.format_bytes == 2 || ib.format_bytes == 4)
        && ib.count > 0
        && needed <= clamped_len
        && clamped_len <= GEOM_CACHE_MAX_SINGLE_BYTES
        && !geom_cache.is_volatile(ib.gpu_va.get());
    if !can_cache_ib {
        let actual_slice_len = clamped_len.saturating_sub(start_byte);
        let mut indices = if actual_slice_len > 0 {
            let slice_va = GpuVAddr::new(ib.gpu_va.get().saturating_add(start_byte));
            read_bounded_gpu_buffer(slice_va, actual_slice_len, bus)?
        } else {
            Vec::new()
        };
        if ib.format_bytes == 1 {
            indices = indices
                .iter()
                .flat_map(|&i| {
                    if restart && i == u8::MAX {
                        u16::MAX
                    } else {
                        u16::from(i)
                    }
                    .to_le_bytes()
                })
                .collect();
        }
        let scan_len = u64::try_from(indices.len()).unwrap_or(0);
        let max_idx = scan_max_index_slice(&indices, 0, scan_len, index_type, restart);
        let vertex_end = vertex_end_from_max(max_idx);
        return Ok((
            WorkerDrawKind::Indexed {
                indices,
                index_type,
                index_count: ib.count,
                first_index: 0,
                vertex_offset: cmd.base_vertex,
            },
            None,
            Some(max_idx),
            vertex_end,
        ));
    }
    let mut indices = read_bounded_gpu_buffer(ib.gpu_va, clamped_len, bus)?;
    let idx_size = index_type.byte_size();
    let scan_start = u64::from(ib.first).saturating_mul(idx_size);
    let scan_len = u64::from(ib.count).saturating_mul(idx_size);
    let max_idx = scan_max_index_slice(&indices, scan_start, scan_len, index_type, restart);
    let vertex_end = vertex_end_from_max(max_idx);
    match geom_cache.observe_inline(
        ib.gpu_va.get(),
        indices,
        Some((start_byte, slice_bytes, index_type, restart, max_idx)),
        bus,
    ) {
        Ok(cid) => {
            return Ok((
                WorkerDrawKind::Indexed {
                    indices: Vec::new(),
                    index_type,
                    index_count: ib.count,
                    first_index: ib.first,
                    vertex_offset: cmd.base_vertex,
                },
                Some((cid, start_byte, slice_bytes)),
                Some(max_idx),
                vertex_end,
            ));
        }
        Err(inline_indices) => {
            indices = inline_indices;
        }
    }
    Ok((
        WorkerDrawKind::Indexed {
            indices,
            index_type,
            index_count: ib.count,
            first_index: ib.first,
            vertex_offset: cmd.base_vertex,
        },
        None,
        Some(max_idx),
        vertex_end,
    ))
}

fn resolve_worker_draw_kind(
    cmd: &Maxwell3dDrawSnapshot,
    bus: &mut dyn GpuMemoryBus,
) -> Result<WorkerDrawKind, GpuExecError> {
    if is_emulated_topology(cmd.topology) {
        let (kind, _, _) = expand_emulated_topology_draw_kind(cmd, bus)?;
        return Ok(kind);
    }
    if let Some(ib) = cmd.index_buffer {
        let index_type = match ib.format_bytes {
            1 | 2 => Maxwell3dIndexType::U16,
            4 => Maxwell3dIndexType::U32,
            _ => {
                return Err(GpuExecError::UnsupportedOp {
                    op: "maxwell3d_index_format",
                });
            }
        };
        let needed = u64::from(ib.first)
            .saturating_add(u64::from(ib.count))
            .saturating_mul(u64::from(ib.format_bytes));
        let mut indices =
            read_bounded_gpu_buffer(ib.gpu_va, needed.min(ib.range.len().get()), bus)?;
        if ib.format_bytes == 1 {
            // 8-bit indices need an optional Vulkan feature: widen, keeping the restart marker.
            let restart = cmd.primitive_restart.enable;
            indices = indices
                .iter()
                .flat_map(|&i| {
                    if restart && i == u8::MAX {
                        u16::MAX
                    } else {
                        u16::from(i)
                    }
                    .to_le_bytes()
                })
                .collect();
        }
        Ok(WorkerDrawKind::Indexed {
            indices,
            index_type,
            index_count: ib.count,
            first_index: ib.first,
            vertex_offset: cmd.base_vertex,
        })
    } else {
        // Maxwell 3D `GLOBAL_BASE_VERTEX_INDEX` (`0x050D`) applies only to indexed draws;
        // non-indexed `DrawArrays` uses `VERTEX_BUFFER_FIRST` directly
        // (`Vibeden draw_manager.cpp:248-255`, `vk_rasterizer.cpp:1054`).
        Ok(WorkerDrawKind::Arrays {
            vertex_count: cmd.vertex_count,
            first_vertex: cmd.vertex_first,
        })
    }
}

#[derive(Debug, PartialEq, Eq)]
struct ValidatedDrawContext {
    rts: Vec<Option<Maxwell3dRenderTarget>>,
    formats: Vec<MaxwellRtFormat>,
    pixel_width: u32,
    height: u32,
    via_header_index: bool,
    rasterizer_state: RasterizerState,
    stencil_state: StencilState,
}

#[derive(Clone, Copy, PartialEq, Eq)]
struct RtAliasValidKey {
    gmmu_gen: u64,
    host_epoch: Option<u64>,
    rt_count: usize,
    rt_ranges: [Option<viberden_gpu_core::GpuVAddrRange>; MAX_COLOR_ATTACHMENTS],
    zeta_range: Option<viberden_gpu_core::GpuVAddrRange>,
}

#[cfg(test)]
fn validate_draw_preconditions(
    cmd: &Maxwell3dDrawSnapshot,
    bus: &dyn GpuMemoryBus,
) -> Result<ValidatedDrawContext, GpuExecError> {
    validate_draw_preconditions_into(cmd, bus, Vec::new(), Vec::new(), None)
}

/// Rejects RTs and ZETA that share physical memory. Returns `false` without a verdict when `bus`
/// does not resolve physical ranges.
fn rt_zeta_alias_checked_by_phys(
    rts: &[Option<Maxwell3dRenderTarget>],
    zeta: Option<viberden_gpu_core::Maxwell3dZetaTarget>,
    phys_cache: &mut PhysRangeCache,
    bus: &dyn GpuMemoryBus,
) -> Result<bool, GpuExecError> {
    let mut rt_phys: Vec<Arc<[(u64, u64)]>> = Vec::with_capacity(rts.len());
    for rt in rts.iter().flatten() {
        let phys = phys_cache.resolve(rt.range.gpu_va(), rt.range.len(), bus)?;
        if phys.is_empty() {
            return Ok(false);
        }
        if rt_phys.iter().any(|prev| ranges_overlap(prev, &phys)) {
            return Err(GpuExecError::InvalidSurface("maxwell3d_mrt_rt_overlap"));
        }
        rt_phys.push(phys);
    }
    if let Some(z) = zeta {
        let z_phys = phys_cache.resolve(z.range.gpu_va(), z.range.len(), bus)?;
        if z_phys.is_empty() {
            return Ok(false);
        }
        if rt_phys.iter().any(|rt| ranges_overlap(rt, &z_phys)) {
            return Err(GpuExecError::InvalidSurface("maxwell3d_rt_zeta_overlap"));
        }
    }
    Ok(true)
}

fn check_rt_zeta_backing_alias(
    rts: &[Option<Maxwell3dRenderTarget>],
    zeta: Option<viberden_gpu_core::Maxwell3dZetaTarget>,
    bus: &dyn GpuMemoryBus,
) -> Result<(), GpuExecError> {
    for (i, rt) in rts.iter().enumerate() {
        let Some(rt) = rt else {
            continue;
        };
        for prev in rts.get(..i).unwrap_or(&[]).iter().flatten() {
            if gpu_ranges_alias(prev.range, rt.range, bus)? {
                return Err(GpuExecError::InvalidSurface("maxwell3d_mrt_rt_overlap"));
            }
        }
    }
    if let Some(z) = zeta {
        for rt in rts.iter().flatten() {
            if gpu_ranges_alias(rt.range, z.range, bus)? {
                return Err(GpuExecError::InvalidSurface("maxwell3d_rt_zeta_overlap"));
            }
        }
    }
    Ok(())
}

#[expect(clippy::too_many_lines, reason = "one check per draw precondition")]
fn validate_draw_preconditions_into(
    cmd: &Maxwell3dDrawSnapshot,
    bus: &dyn GpuMemoryBus,
    mut rts: Vec<Option<Maxwell3dRenderTarget>>,
    mut formats: Vec<MaxwellRtFormat>,
    mut alias_cache: Option<(&mut Vec<RtAliasValidKey>, &mut PhysRangeCache)>,
) -> Result<ValidatedDrawContext, GpuExecError> {
    rts.clear();
    formats.clear();
    let rasterizer_state = map_draw_rasterizer_state(
        cmd.cull_test_enable,
        cmd.cull_face,
        cmd.front_face,
        cmd.window_origin,
        cmd.viewport.clip.clip_control,
    )?;
    let mut stencil_state = map_draw_stencil_state(cmd.stencil_enable, cmd.stencil_state)?;
    if stencil_state.enable
        && let Some(zeta) = cmd.zeta
        && !decode_supported_zeta_format(zeta.format)?.has_stencil()
    {
        // The test always passes when the bound depth buffer has no stencil half.
        stencil_state.enable = false;
    }
    let via_header_index = match cmd.sampler_binding {
        0 => false,
        1 => true,
        _ => {
            return Err(GpuExecError::UnsupportedOp {
                op: "maxwell3d_sampler_binding",
            });
        }
    };
    if cmd.instance_count == 0 {
        return Err(GpuExecError::InvalidSurface("maxwell3d_zero_instances"));
    }
    // Hardware skips fragment execution (and writes no color outputs) when the pixel stage is
    // disabled, even if prior color targets remain configured in `RT_CONTROL` (e.g. Z-prepass or
    // shadow passes). Treat those draws as depth/targetless so stale RTs stay untouched.
    let has_color = cmd.fragment_program.enabled && cmd.render_targets.iter().any(Option::is_some);
    if cmd.render_targets.len() > MAX_COLOR_ATTACHMENTS || !cmd.vertex_program.enabled {
        return Err(GpuExecError::UnsupportedOp {
            op: "maxwell3d_draw_unsupported_mode",
        });
    }
    let mut target_dims: Option<(u32, u32)> = None;
    let color_slots = if has_color {
        cmd.render_targets.as_slice()
    } else {
        &[]
    };
    for opt_rt in color_slots {
        if let Some(rt) = *opt_rt {
            let (w, raw_format) = rt_pixel_width_and_format(&rt)?;
            let format = raw_format.effective_with_framebuffer_srgb(cmd.framebuffer_srgb);
            target_dims = Some(match target_dims {
                None => (w, rt.height),
                Some((w0, h0)) => (w0.min(w), h0.min(rt.height)),
            });
            rts.push(Some(rt));
            formats.push(format);
        } else {
            // Hardware ignores disabled/null RT slots inside RT_CONTROL; Vulkan dynamic rendering
            // binds VK_NULL_HANDLE with an empty color write mask at the same slot index.
            rts.push(None);
            formats.push(map_maxwell_rt_format(DEPTH_ONLY_COLOR_FORMAT)?);
        }
    }
    if !has_color {
        let dims = if let Some(zeta) = cmd.zeta {
            Some((zeta.width, zeta.height))
        } else {
            resolve_targetless_draw_dims(cmd).or_else(|| {
                let mut rt_dims: Option<(u32, u32)> = None;
                for rt in cmd.render_targets.iter().flatten() {
                    if let Ok((w, _)) = rt_pixel_width_and_format(rt) {
                        rt_dims = Some(match rt_dims {
                            None => (w, rt.height),
                            Some((w0, h0)) => (w0.min(w), h0.min(rt.height)),
                        });
                    }
                }
                rt_dims
            })
        };
        let Some((w, h)) = dims.or_else(|| {
            (!cmd.rasterize_enable && cmd.transform_feedback.is_some()).then_some((1, 1))
        }) else {
            return Err(GpuExecError::InvalidSurface(
                "maxwell3d_draw_without_targets",
            ));
        };
        target_dims = Some((w, h));
        // The pipeline keeps one color target, masked out by the blend state.
        formats.push(map_maxwell_rt_format(DEPTH_ONLY_COLOR_FORMAT)?);
    }
    let (mut pixel_width, mut height) =
        target_dims.ok_or(GpuExecError::InvalidSurface("maxwell3d_draw_missing_rt"))?;
    let need_depth = cmd.depth_state.test_enable
        || cmd.depth_state.write_enable
        || cmd.depth_state.bounds_test_enable;
    let need_stencil = stencil_state.enable;
    let zeta_checked = if need_depth || need_stencil {
        let z = cmd
            .zeta
            .ok_or(GpuExecError::InvalidSurface("maxwell3d_missing_zeta"))?;
        let _ = validate_zeta_capabilities(z.format, need_depth, need_stencil)?;
        if z.width == 0 || z.height == 0 {
            return Err(GpuExecError::InvalidSurface("maxwell3d_zeta_dims_mismatch"));
        }
        pixel_width = pixel_width.min(z.width);
        height = height.min(z.height);
        Some(z)
    } else {
        None
    };

    // Check pairwise physical aliasing among active RTs and ZETA. When mapping epochs are
    // available, memoize validated `(rt_ranges, zeta_range)` tuples (8-entry LRU) and resolve
    // each unique range at most once through `PhysRangeCache` on a miss.
    let active_rt_count = rts.iter().flatten().count();
    let need_alias_check = active_rt_count > 1 || (active_rt_count > 0 && zeta_checked.is_some());
    if need_alias_check {
        let mut cache_hit = false;
        let cache_key = if let Some((ref mut cache, _)) = alias_cache
            && rts.len() <= MAX_COLOR_ATTACHMENTS
            && let (Some(gmmu_gen), host_epoch) = effective_mapping_epochs(bus)
        {
            let mut rt_ranges = [None; MAX_COLOR_ATTACHMENTS];
            for (dst, opt_rt) in rt_ranges.iter_mut().zip(rts.iter()) {
                *dst = opt_rt.map(|rt| rt.range);
            }
            let key = RtAliasValidKey {
                gmmu_gen,
                host_epoch,
                rt_count: rts.len(),
                rt_ranges,
                zeta_range: zeta_checked.map(|z| z.range),
            };
            if let Some(pos) = cache.iter().position(|k| *k == key) {
                if pos > 0 {
                    let entry = cache.remove(pos);
                    cache.insert(0, entry);
                }
                cache_hit = true;
            }
            Some(key)
        } else {
            None
        };
        if !cache_hit {
            let mut checked = false;
            if let Some((_, ref mut phys_cache)) = alias_cache {
                checked = rt_zeta_alias_checked_by_phys(&rts, zeta_checked, phys_cache, bus)?;
            }
            // A bus without physical ranges (e.g. trace replay) resolves to nothing, and nothing
            // never overlaps: compare its backing ranges instead of passing by default.
            if !checked {
                check_rt_zeta_backing_alias(&rts, zeta_checked, bus)?;
            }
            if let (Some((ref mut cache, _)), Some(key)) = (alias_cache, cache_key) {
                cache.insert(0, key);
                cache.truncate(8);
            }
        }
    }
    Ok(ValidatedDrawContext {
        rts,
        formats,
        pixel_width,
        height,
        via_header_index,
        rasterizer_state,
        stencil_state,
    })
}

/// Derives offscreen render dimensions for a legal targetless 3D draw (no color RTs and no ZETA,
/// e.g. rasterizer discard or SSBO/storage-image-only VS/FS draws on Tegra/Switch hardware).
/// Returns `None` only when rasterization is enabled and all clip/viewport/scissor rects are empty.
fn resolve_targetless_draw_dims(cmd: &Maxwell3dDrawSnapshot) -> Option<(u32, u32)> {
    const MAX_TARGETLESS_DIM: u32 = 16_384;
    if cmd.surface_clip.width > 0 && cmd.surface_clip.height > 0 {
        let w = u32::from(cmd.surface_clip.x)
            .saturating_add(u32::from(cmd.surface_clip.width))
            .clamp(1, MAX_TARGETLESS_DIM);
        let h = u32::from(cmd.surface_clip.y)
            .saturating_add(u32::from(cmd.surface_clip.height))
            .clamp(1, MAX_TARGETLESS_DIM);
        return Some((w, h));
    }
    if cmd.viewport.clip.width > 0 && cmd.viewport.clip.height > 0 {
        let w = u32::from(cmd.viewport.clip.x)
            .saturating_add(u32::from(cmd.viewport.clip.width))
            .clamp(1, MAX_TARGETLESS_DIM);
        let h = u32::from(cmd.viewport.clip.y)
            .saturating_add(u32::from(cmd.viewport.clip.height))
            .clamp(1, MAX_TARGETLESS_DIM);
        return Some((w, h));
    }
    if cmd.scissor.enabled
        && cmd.scissor.max_x > cmd.scissor.min_x
        && cmd.scissor.max_y > cmd.scissor.min_y
    {
        let w = u32::from(cmd.scissor.max_x).clamp(1, MAX_TARGETLESS_DIM);
        let h = u32::from(cmd.scissor.max_y).clamp(1, MAX_TARGETLESS_DIM);
        return Some((w, h));
    }
    if !cmd.rasterize_enable {
        return Some((1, 1));
    }
    None
}

type RtPixelReadback = (Vec<Option<Vec<u8>>>, Vec<Vec<u8>>, Vec<Option<Vec<u8>>>);

fn read_all_rt_pixels(
    rts: &[Option<Maxwell3dRenderTarget>],
    formats: &[MaxwellRtFormat],
    fb_w: u32,
    fb_h: u32,
    turing_gob_swap: bool,
    bus: &mut dyn GpuMemoryBus,
    scratch: &mut DrawScratchBuffers,
) -> Result<RtPixelReadback, GpuExecError> {
    let mut full_rt_pixels = Vec::with_capacity(rts.len());
    let mut cropped_rt_pixels = Vec::with_capacity(rts.len());
    let mut swizzled_rt_pixels = Vec::with_capacity(rts.len());
    for (slot, opt_rt) in rts.iter().enumerate() {
        let Some(rt) = opt_rt else {
            let bpp = formats.get(slot).map_or(4usize, |f| {
                usize::try_from(f.bytes_per_pixel()).unwrap_or(4)
            });
            let dummy_len = usize::try_from(fb_w)
                .ok()
                .and_then(|w| w.checked_mul(usize::try_from(fb_h).ok()?))
                .and_then(|px| px.checked_mul(bpp))
                .ok_or(GpuExecError::InvalidSurface("maxwell3d_rt_size_overflow"))?;
            full_rt_pixels.push(None);
            swizzled_rt_pixels.push(None);
            cropped_rt_pixels.push(vec![0u8; dummy_len]);
            continue;
        };
        let (full, swizzled) =
            read_rt_pixels_with_swizzled_inner(rt, bus, Some(scratch), turing_gob_swap)?;
        swizzled_rt_pixels.push(swizzled);
        let (rt_w, fmt) = rt_pixel_width_and_format(rt)?;
        if rt_w == fb_w && rt.height == fb_h {
            full_rt_pixels.push(None);
            cropped_rt_pixels.push(full);
        } else {
            let bpp = usize::try_from(fmt.bytes_per_pixel()).unwrap_or(4);
            let cropped = crop_linear_rect(&full, rt_w, fb_w, fb_h, bpp);
            full_rt_pixels.push(Some(full));
            cropped_rt_pixels.push(cropped);
        }
    }
    Ok((full_rt_pixels, cropped_rt_pixels, swizzled_rt_pixels))
}

/// A clear only touches the aspects the bound depth buffer has (`Vibeden`
/// `vk_rasterizer.cpp` `RasterizerVulkan::Clear`).
fn clear_without_missing_aspects(
    cmd: &Maxwell3dClearSnapshot,
) -> Result<Maxwell3dClearSnapshot, GpuExecError> {
    let mut cmd = cmd.clone();
    if (cmd.clear_z || cmd.clear_s)
        && let Some(zeta) = cmd.zeta
    {
        let format = decode_supported_zeta_format(zeta.format)?;
        cmd.clear_z &= format.has_depth();
        cmd.clear_s &= format.has_stencil();
    }
    Ok(cmd)
}

const fn clear_color_mask(cmd: &Maxwell3dClearSnapshot) -> u8 {
    let mut mask = 0u8;
    if cmd.clear_r {
        mask = mask.wrapping_add(1);
    }
    if cmd.clear_g {
        mask = mask.wrapping_add(2);
    }
    if cmd.clear_b {
        mask = mask.wrapping_add(4);
    }
    if cmd.clear_a {
        mask = mask.wrapping_add(8);
    }
    mask
}

impl VkMaxwell3dSink {
    fn next_work_seq(&mut self) -> WorkSeq {
        let next = self.work_seq.get().wrapping_add(1).max(1);
        self.work_seq = WorkSeq::new(next);
        self.work_seq
    }

    #[expect(
        clippy::too_many_lines,
        reason = "selects, orders and lands the surfaces under one budget"
    )]
    fn pre_land_for_resident_keys(
        &mut self,
        target_keys: &[(&ResidentSurfaceKey, bool)],
        snapshots: &mut Arc<[ResidentSurfaceSnapshot]>,
        target: &ActiveSessionKey,
        bus: &mut dyn GpuMemoryBus,
    ) -> Result<Vec<u64>, GpuExecError> {
        let is_verify = self.config.residency_mode == GpuResidencyMode::Verify;
        let cur_mirror_epoch = self.mirror_epoch.load(Ordering::Acquire);
        if !is_verify
            && cur_mirror_epoch != 0
            && cur_mirror_epoch == self.last_pre_land_mirror_epoch
            && self.pre_land_under_budget
            && target_keys
                .iter()
                .all(|&(k, _)| self.pre_land_clean_keys.contains(k))
        {
            return Ok(Vec::new());
        }
        let t_pre_land = self.perf.start_timer();
        let mut landed_any = false;
        let mut superseded_image_ids: Vec<u64> = Vec::new();
        let mut clean_now: Vec<usize> = Vec::new();
        let land_handle = &self.cached_land_handle;
        let use_dirty_index =
            self.cached_mirror_epoch != 0 && Arc::ptr_eq(snapshots, &self.cached_snapshots);
        for (tk_idx, &(key, full_overwrite)) in target_keys.iter().enumerate() {
            if !is_verify
                && cur_mirror_epoch != 0
                && cur_mirror_epoch == self.last_pre_land_mirror_epoch
                && self.pre_land_clean_keys.contains(key)
            {
                continue;
            }
            let mut needs_land = false;
            let mut has_alias = false;
            let mut skipped_covered = false;
            let mut check_snap = |snap: &ResidentSurfaceSnapshot| {
                if !snap.dirty_on_gpu
                    || snap.key == *key
                    || !ranges_overlap(&snap.key.phys_ranges, &key.phys_ranges)
                {
                    return;
                }
                if full_overwrite
                    && !is_verify
                    && crate::resident_surfaces::ranges_cover(
                        &key.phys_ranges,
                        &snap.key.phys_ranges,
                    )
                {
                    // The upcoming GPU op unconditionally overwrites 100% of `snap`'s physical
                    // pages; the worker discards `snap` without a CPU readback + swizzle.
                    skipped_covered = true;
                    if !superseded_image_ids.contains(&snap.image_id) {
                        superseded_image_ids.push(snap.image_id);
                    }
                    return;
                }
                needs_land = true;
                has_alias = true;
            };
            if use_dirty_index {
                for &idx in &self.cached_dirty_snap_indices {
                    if let Some(snap) = snapshots.get(idx) {
                        check_snap(snap);
                    }
                }
            } else {
                for snap in snapshots.iter() {
                    check_snap(snap);
                }
            }
            if skipped_covered && !needs_land {
                self.cached_mirror_epoch = 0;
            }
            if has_alias {
                self.perf.land_pre_calls.fetch_add(1, Ordering::Relaxed);
                if land_handle.land_overlapping_phys_ranges(&key.phys_ranges, bus)? > 0 {
                    landed_any = true;
                }
            } else if !skipped_covered {
                clean_now.push(tk_idx);
            }
        }
        let mut rem_count = snapshots.len();
        let mut rem_bytes: u64 = if use_dirty_index {
            self.cached_snapshot_total_bytes
        } else {
            snapshots
                .iter()
                .map(|s| u64::try_from(s.footprint_bytes).unwrap_or(u64::MAX))
                .sum()
        };
        let budget = CacheBudget::surfaces_from_device_local(
            self.device_local_bytes.load(Ordering::Acquire),
        );
        let high_count = crate::resident_surfaces::RESIDENT_SURFACE_MAX_ENTRIES.saturating_sub(64);
        let low_count = (high_count / 4).saturating_mul(3);
        if rem_count >= high_count || rem_bytes >= budget.expected {
            let mut candidates: Vec<&ResidentSurfaceSnapshot> = snapshots
                .iter()
                .filter(|s| !target_keys.iter().any(|&(k, _)| k == &s.key))
                .collect();
            candidates.sort_by_key(|s| s.last_used_seq);
            let mut victim_keys = Vec::new();
            let mut dirty_victim_phys = Vec::new();
            for s in candidates {
                if rem_count <= low_count && rem_bytes <= budget.minimum {
                    break;
                }
                victim_keys.push(s.key.clone());
                if s.dirty_on_gpu {
                    dirty_victim_phys.extend_from_slice(&s.key.phys_ranges);
                }
                rem_count = rem_count.saturating_sub(1);
                rem_bytes =
                    rem_bytes.saturating_sub(u64::try_from(s.footprint_bytes).unwrap_or(u64::MAX));
            }
            if !dirty_victim_phys.is_empty() {
                normalize_phys_ranges(&mut dirty_victim_phys);
                if land_handle.land_overlapping_phys_ranges(&dirty_victim_phys, bus)? > 0 {
                    landed_any = true;
                }
            }
            if !victim_keys.is_empty() {
                self.perf.pre_land_evicts.fetch_add(
                    u64::try_from(victim_keys.len()).unwrap_or(u64::MAX),
                    Ordering::Relaxed,
                );
                let (evict_tx, evict_rx) = mpsc::sync_channel(1);
                let send_res =
                    self.ensure_worker_flushed()?
                        .send(WorkerMsg::EvictResidentSurfaces {
                            keys: victim_keys,
                            reply: evict_tx,
                        });
                if send_res.is_err() {
                    self.last_vk_error = Some(String::from("vk_worker_disconnected"));
                    return Err(GpuExecError::InvalidSurface("vk_worker_disconnected"));
                }
                let _ = evict_rx.recv();
                landed_any = true;
            }
        }
        if landed_any {
            self.last_pre_land_mirror_epoch = 0;
            self.pre_land_under_budget = false;
            self.pre_land_clean_keys.clear();
            *snapshots = self.query_resident_surfaces(target)?;
        } else if !is_verify
            && cur_mirror_epoch != 0
            && cur_mirror_epoch == self.mirror_epoch.load(Ordering::Acquire)
        {
            if self.last_pre_land_mirror_epoch != cur_mirror_epoch {
                self.last_pre_land_mirror_epoch = cur_mirror_epoch;
                self.pre_land_clean_keys.clear();
            }
            self.pre_land_under_budget = rem_count < high_count && rem_bytes < budget.expected;
            if self.pre_land_clean_keys.len() >= 512 {
                self.pre_land_clean_keys.clear();
            }
            for tk_idx in clean_now {
                if let Some(&(k, _)) = target_keys.get(tk_idx) {
                    self.pre_land_clean_keys.insert(k.clone());
                }
            }
        } else {
            self.last_pre_land_mirror_epoch = 0;
            self.pre_land_under_budget = false;
            self.pre_land_clean_keys.clear();
        }
        Vk3dPerfAtomics::add_ns_opt(&self.perf.pre_land_ns, t_pre_land);
        Ok(superseded_image_ids)
    }

    fn query_resident_surfaces(
        &mut self,
        target: &ActiveSessionKey,
    ) -> Result<Arc<[ResidentSurfaceSnapshot]>, GpuExecError> {
        let cur_epoch = self.mirror_epoch.load(Ordering::Acquire);
        if self.cached_mirror_epoch == cur_epoch
            && self.cached_snapshots.len()
                < crate::resident_surfaces::RESIDENT_SURFACE_MAX_ENTRIES.saturating_sub(64)
        {
            return Ok(Arc::clone(&self.cached_snapshots));
        }
        let t_q = self.perf.start_timer();
        self.perf
            .res_query_roundtrips
            .fetch_add(1, Ordering::Relaxed);
        // Ensure worker is alive before querying.
        let _ = self.sync_device_caps(target);
        let (reply_tx, reply_rx) = mpsc::sync_channel(1);
        let send_res = self
            .ensure_worker_flushed()?
            .send(WorkerMsg::QueryResidentSurfaces { reply: reply_tx });
        if send_res.is_err() {
            self.last_vk_error = Some(String::from("vk_worker_disconnected"));
            return Err(GpuExecError::InvalidSurface("vk_worker_disconnected"));
        }
        let snaps = self.finish_worker_reply(reply_rx.recv())?;
        if self.mirror_epoch.load(Ordering::Acquire) == cur_epoch {
            self.cached_snapshots = Arc::clone(&snaps);
            self.cached_snap_by_key.clear();
            self.cached_snapshot_first_phys.clear();
            self.cached_snapshot_phys_ranges.clear();
            self.cached_dirty_snap_indices.clear();
            let mut total_bytes = 0u64;
            for (idx, s) in snaps.iter().enumerate() {
                total_bytes = total_bytes
                    .saturating_add(u64::try_from(s.footprint_bytes).unwrap_or(u64::MAX));
                if s.dirty_on_gpu {
                    self.cached_dirty_snap_indices.push(idx);
                }
                self.cached_snap_by_key.insert(s.key.clone(), idx);
                self.cached_snapshot_phys_ranges
                    .extend_from_slice(&s.key.phys_ranges);
                if let Some(&(first_phys, _)) = s.key.phys_ranges.first() {
                    self.cached_snapshot_first_phys
                        .entry(first_phys)
                        .or_default()
                        .push(idx);
                }
            }
            normalize_phys_ranges(&mut self.cached_snapshot_phys_ranges);
            let (smin, smax) = match (
                self.cached_snapshot_phys_ranges.first(),
                self.cached_snapshot_phys_ranges.last(),
            ) {
                (Some(&(s, _)), Some(&(ls, ll))) => (s, ls.saturating_add(ll)),
                _ => (u64::MAX, 0),
            };
            self.cached_snapshot_phys_min = smin;
            self.cached_snapshot_phys_max = smax;
            self.cached_snapshot_total_bytes = total_bytes;
            self.cached_mirror_epoch = cur_epoch;
        }
        Vk3dPerfAtomics::add_ns_opt(&self.perf.res_query_ns, t_q);
        Ok(snaps)
    }

    fn readback_resident_surface_for_verify(
        &mut self,
        key: &ResidentSurfaceKey,
    ) -> Result<Option<ResidentSurfaceReadbackBytes>, GpuExecError> {
        let (reply_tx, reply_rx) = mpsc::sync_channel(1);
        let send_res = self
            .ensure_worker_flushed()?
            .send(WorkerMsg::ReadbackResidentSurface {
                key: key.clone(),
                reply: reply_tx,
            });
        if send_res.is_err() {
            self.last_vk_error = Some(String::from("vk_worker_disconnected"));
            return Err(GpuExecError::InvalidSurface("vk_worker_disconnected"));
        }
        self.finish_worker_reply(reply_rx.recv())
    }

    #[expect(
        clippy::too_many_lines,
        reason = "resident clear path handles color RT and/or ZETA with optional Verify oracle check"
    )]
    fn resident_clear(
        &mut self,
        cmd: &Maxwell3dClearSnapshot,
        bus: &mut dyn GpuMemoryBus,
    ) -> Result<(), GpuExecError> {
        let t_rclear = self.perf.start_timer();
        let req_mask = clear_color_mask(cmd);
        let any_color = req_mask != 0;
        let any_ds = cmd.clear_z || cmd.clear_s;
        if !any_color && !any_ds {
            return Ok(());
        }
        let clear_depth = cmd.clear_z.then_some(cmd.clear_depth);
        let clear_stencil = cmd.clear_s.then_some(cmd.clear_stencil.to_le_bytes()[0]);

        let (rt_opt, pixel_width, height, format_opt) = if any_color {
            let rt = cmd
                .rt
                .ok_or(GpuExecError::InvalidSurface("maxwell3d_clear_missing_rt"))?;
            let (pw, raw_fmt) = rt_pixel_width_and_format(&rt)?;
            let fmt = raw_fmt.effective_with_framebuffer_srgb(cmd.framebuffer_srgb);
            if any_ds {
                validate_zeta_matches(
                    cmd.zeta,
                    pw,
                    rt.height,
                    Some(rt.range),
                    cmd.clear_z,
                    cmd.clear_s,
                    bus,
                )?;
            }
            (Some(rt), pw, rt.height, Some(fmt))
        } else {
            let zeta = cmd
                .zeta
                .ok_or(GpuExecError::InvalidSurface("maxwell3d_missing_zeta"))?;
            validate_zeta_capabilities(zeta.format, cmd.clear_z, cmd.clear_s)?;
            (None, zeta.width, zeta.height, None)
        };
        if cmd.clear_z && !(0.0..=1.0).contains(&cmd.clear_depth) {
            return Err(GpuExecError::InvalidSurface(
                "maxwell3d_invalid_clear_depth",
            ));
        }
        let Some(rect) = resolve_clear_rect(
            cmd.scissor,
            cmd.window_origin,
            cmd.surface_clip,
            pixel_width,
            height,
        ) else {
            return Ok(());
        };
        let is_full_rect = is_full_target_rect(rect, pixel_width, height);

        let session_fmt = format_opt.unwrap_or(MaxwellRtFormat::A8B8G8R8Unorm);
        let depth_fmt = cmd
            .zeta
            .map(|z| decode_supported_zeta_format(z.format).and_then(map_zeta_host_depth))
            .transpose()?;
        let target = ActiveSessionKey::single(
            pixel_width,
            height,
            session_fmt,
            depth_fmt,
            Maxwell3dSampleCount::S1,
        );
        let mut snapshots = self.query_resident_surfaces(&target)?;

        let pre_color_key = if let (Some(rt), Some(fmt)) = (rt_opt, format_opt) {
            let physical_mask = fmt.physical_channel_mask();
            let effective_mask = req_mask & physical_mask;
            if effective_mask != 0 {
                if effective_mask != physical_mask {
                    return self.exact_clear(cmd, bus);
                }
                Some(build_rt_resident_key(
                    &rt,
                    fmt,
                    &mut self.phys_range_cache,
                    bus,
                )?)
            } else {
                None
            }
        } else {
            None
        };
        let pre_zeta_key = if any_ds {
            let zeta = cmd
                .zeta
                .ok_or(GpuExecError::InvalidSurface("maxwell3d_missing_zeta"))?;
            let zfmt = decode_supported_zeta_format(zeta.format)?;
            let host_depth_fmt = map_zeta_host_depth(zfmt)?;
            Some(build_zeta_resident_key(
                &zeta,
                host_depth_fmt.to_vk(),
                &mut self.phys_range_cache,
                bus,
            )?)
        } else {
            None
        };
        let superseded_image_ids = {
            let mut target_keys = Vec::new();
            if let Some((ref k, _)) = pre_color_key {
                target_keys.push((k, is_full_rect));
            }
            if let Some((ref k, _)) = pre_zeta_key {
                let full_zeta_clear = is_full_rect
                    && clear_depth.is_some()
                    && (k.zeta_guest_format == Some(0x0A) || clear_stencil.is_some());
                target_keys.push((k, full_zeta_clear));
            }
            self.pre_land_for_resident_keys(&target_keys, &mut snapshots, &target, bus)?
        };

        let mut color_req: Option<Box<WorkerResidentClearColorReq>> = None;
        let mut color_key_for_verify: Option<(ResidentSurfaceKey, Maxwell3dClearColor)> = None;

        if let (Some(rt), Some(fmt), Some((key, footprint))) = (rt_opt, format_opt, pre_color_key) {
            {
                let clear_color = match fmt.numeric() {
                    RenderTargetNumericClass::Uint => {
                        Maxwell3dClearColor::Uint(cmd.clear_color_bits)
                    }
                    RenderTargetNumericClass::Sint => {
                        Maxwell3dClearColor::Sint(cmd.clear_color_bits.map(u32::cast_signed))
                    }
                    RenderTargetNumericClass::Float
                    | RenderTargetNumericClass::Unorm
                    | RenderTargetNumericClass::Snorm
                    | RenderTargetNumericClass::Srgb => Maxwell3dClearColor::Float(cmd.clear_color),
                };
                let snap = snapshots.iter().find(|s| s.key == key);
                let is_hit = snap.is_some_and(|s| {
                    s.dirty_on_gpu
                        || (!s.page_stamps.is_empty()
                            && ((s.region_write_epoch.is_some()
                                && bus.region_write_epoch_for_gpu_range(
                                    rt.address,
                                    ByteLen::new(footprint),
                                ) == s.region_write_epoch)
                                || bus.validate_gpu_page_epochs_for_range(
                                    rt.address,
                                    ByteLen::new(footprint),
                                    &s.page_stamps,
                                )))
                });
                let mut page_stamps = Vec::new();
                let initial_pixels = if is_hit {
                    self.resident_rt_hits.fetch_add(1, Ordering::Relaxed);
                    None
                } else {
                    self.resident_rt_misses.fetch_add(1, Ordering::Relaxed);
                    if is_full_rect {
                        // Full-rect clear overwrites 100% of the surface and marks it dirty on
                        // GPU; skip `arm_ro_gpu_range` so covered dirty aliases are not landed.
                        None
                    } else {
                        if let Ok(Some(stamps)) =
                            bus.arm_ro_gpu_range(rt.address, ByteLen::new(footprint))
                        {
                            page_stamps = stamps;
                        }
                        Some(read_rt_pixels_from_bus_gob_swap(
                            &rt,
                            self.config.turing_gob_swap,
                            bus,
                        )?)
                    }
                };
                let vk_format = map_rt_format_to_vk(fmt);
                let region_write_epoch = if is_hit {
                    None
                } else {
                    bus.region_write_epoch_for_gpu_range(rt.address, ByteLen::new(footprint))
                };
                if self.config.residency_mode == GpuResidencyMode::Verify && is_full_rect {
                    color_key_for_verify = Some((key.clone(), clear_color));
                }
                color_req = Some(Box::new(WorkerResidentClearColorReq {
                    key,
                    vk_format,
                    rt_format: fmt,
                    clear_color,
                    initial_pixels,
                    clear_rect: (!is_full_rect).then_some(rect),
                    packing_meta: ResidentSurfacePackingMeta::Color {
                        rt,
                        effective_format: fmt,
                    },
                    region_write_epoch,
                    page_stamps: Arc::from(page_stamps),
                }));
            }
        }

        let mut zeta_req: Option<Box<WorkerResidentClearZetaReq>> = None;
        if let Some((key, footprint)) = pre_zeta_key {
            let zeta = cmd
                .zeta
                .ok_or(GpuExecError::InvalidSurface("maxwell3d_missing_zeta"))?;
            let zfmt = decode_supported_zeta_format(zeta.format)?;
            let host_depth_fmt = map_zeta_host_depth(zfmt)?;
            let snap = snapshots.iter().find(|s| s.key == key);
            let is_hit = snap.is_some_and(|s| {
                s.dirty_on_gpu
                    || (!s.page_stamps.is_empty()
                        && ((s.region_write_epoch.is_some()
                            && bus.region_write_epoch_for_gpu_range(
                                zeta.address,
                                ByteLen::new(footprint),
                            ) == s.region_write_epoch)
                            || bus.validate_gpu_page_epochs_for_range(
                                zeta.address,
                                ByteLen::new(footprint),
                                &s.page_stamps,
                            )))
            });
            let mut page_stamps = Vec::new();
            let (initial_depth, initial_stencil) = if is_hit {
                self.resident_rt_hits.fetch_add(1, Ordering::Relaxed);
                (None, None)
            } else {
                self.resident_rt_misses.fetch_add(1, Ordering::Relaxed);
                if is_full_rect && cmd.clear_z && (cmd.clear_s || !zfmt.has_stencil()) {
                    // Full-rect depth(+stencil) clear overwrites 100% of the surface and marks it
                    // dirty on GPU; skip `arm_ro_gpu_range` so covered dirty aliases are not landed.
                    (None, None)
                } else {
                    if let Ok(Some(stamps)) =
                        bus.arm_ro_gpu_range(zeta.address, ByteLen::new(footprint))
                    {
                        page_stamps = stamps;
                    }
                    let (zeta_fmt, raw_zeta, _) = read_zeta_raw_with_swizzled_gob_swap(
                        &zeta,
                        bus,
                        Some(&mut self.scratch_buffers),
                        self.config.turing_gob_swap,
                    )?;
                    let (d, s) =
                        unpack_zeta_depth_stencil(zeta_fmt, &raw_zeta, true, zfmt.has_stencil())?;
                    self.scratch_buffers.return_zeta_linear(raw_zeta);
                    (d, s)
                }
            };
            let region_write_epoch = if is_hit {
                None
            } else {
                bus.region_write_epoch_for_gpu_range(zeta.address, ByteLen::new(footprint))
            };
            zeta_req = Some(Box::new(WorkerResidentClearZetaReq {
                key,
                depth_format: host_depth_fmt,
                clear_depth,
                clear_stencil,
                initial_depth,
                initial_stencil,
                clear_rect: (!is_full_rect).then_some(rect),
                packing_meta: ResidentSurfacePackingMeta::DepthStencil { zeta },
                region_write_epoch,
                page_stamps: Arc::from(page_stamps),
            }));
        }

        let color_phys = color_req.as_ref().map(|c| c.key.phys_ranges.clone());
        let zeta_phys = zeta_req.as_ref().map(|z| z.key.phys_ranges.clone());

        let force_flush = self.config.residency_mode == GpuResidencyMode::Verify;
        let color_already_dirty = color_req
            .as_ref()
            .is_none_or(|c| snapshots.iter().any(|s| s.key == c.key && s.dirty_on_gpu));
        let zeta_already_dirty = zeta_req
            .as_ref()
            .is_none_or(|z| snapshots.iter().any(|s| s.key == z.key && s.dirty_on_gpu));
        if !force_flush && color_already_dirty && zeta_already_dirty {
            self.check_async_error()?;
            self.send_async_worker_msg(WorkerMsg::ResidentClearAsync {
                target,
                color: color_req,
                zeta: zeta_req,
            })?;
            self.resident_write_seq = self.resident_write_seq.wrapping_add(1);
            if let Some(ref mut heap) = self.cached_bindless_heap {
                if let Some(ref phys) = color_phys {
                    heap.mark_crop_dirty_for_ranges(phys);
                }
                if let Some(ref phys) = zeta_phys {
                    heap.mark_crop_dirty_for_ranges(phys);
                }
            }
            Vk3dPerfAtomics::add_ns_opt(&self.perf.clear_ns, t_rclear);
            return Ok(());
        }
        let (reply_tx, reply_rx) = mpsc::sync_channel(1);
        let send_res = self
            .ensure_worker_flushed()?
            .send(WorkerMsg::ResidentClear {
                target,
                color: color_req,
                zeta: zeta_req,
                force_flush,
                reply: reply_tx,
            });
        if send_res.is_err() {
            self.last_vk_error = Some(String::from("vk_worker_disconnected"));
            return Err(GpuExecError::InvalidSurface("vk_worker_disconnected"));
        }
        let t_rclear_w = self.perf.start_timer();
        let (color_id, zeta_id, _) = self.finish_worker_reply(reply_rx.recv())?;
        self.resident_write_seq = self.resident_write_seq.wrapping_add(1);
        if let Some(ref mut heap) = self.cached_bindless_heap {
            if let Some(ref phys) = color_phys {
                heap.mark_crop_dirty_for_ranges(phys);
            }
            if let Some(ref phys) = zeta_phys {
                heap.mark_crop_dirty_for_ranges(phys);
            }
        }
        Vk3dPerfAtomics::add_ns_opt(&self.perf.worker_wait_ns, t_rclear_w);
        Vk3dPerfAtomics::add_ns_opt(&self.perf.clear_ns, t_rclear);

        let work_seq = self.next_work_seq();
        if let (Some((img_id, _, true)), Some(phys)) = (color_id, color_phys) {
            bus.mark_gpu_image_producer_ranges(img_id, &phys, work_seq)?;
        }
        if let (Some((img_id, _, true)), Some(phys)) = (zeta_id, zeta_phys) {
            bus.mark_gpu_image_producer_ranges(img_id, &phys, work_seq)?;
        }
        for old_id in superseded_image_ids {
            if color_id.map(|(id, _, _)| id) != Some(old_id)
                && zeta_id.map(|(id, _, _)| id) != Some(old_id)
            {
                bus.discard_gpu_image_producer(old_id)?;
            }
        }

        if let Some((verify_key, verify_cc)) = color_key_for_verify {
            let exact_pixels = self.send_clear(target, verify_cc, None, None)?;
            if let Some((res_pixels, _)) = self.readback_resident_surface_for_verify(&verify_key)?
                && exact_pixels != res_pixels
            {
                self.rt_verify_mismatches.fetch_add(1, Ordering::Relaxed);
            }
        }
        Ok(())
    }

    fn exact_clear(
        &mut self,
        cmd: &Maxwell3dClearSnapshot,
        bus: &mut dyn GpuMemoryBus,
    ) -> Result<(), GpuExecError> {
        self.exact_clear_slice(cmd, 0, bus)
    }

    #[expect(
        clippy::too_many_lines,
        reason = "exact clear handles depth-only, masked color, volume slice, and combined RT+ZETA clear paths"
    )]
    fn exact_clear_slice(
        &mut self,
        cmd: &Maxwell3dClearSnapshot,
        origin_z: u32,
        bus: &mut dyn GpuMemoryBus,
    ) -> Result<(), GpuExecError> {
        let req_mask = clear_color_mask(cmd);
        let any_color = req_mask != 0;
        let any_ds = cmd.clear_z || cmd.clear_s;
        if !any_color && !any_ds {
            return Ok(());
        }
        let clear_depth = cmd.clear_z.then_some(cmd.clear_depth);
        let clear_stencil = cmd.clear_s.then_some(cmd.clear_stencil.to_le_bytes()[0]);
        if !any_color {
            let zeta = cmd
                .zeta
                .ok_or(GpuExecError::InvalidSurface("maxwell3d_missing_zeta"))?;
            validate_zeta_capabilities(zeta.format, cmd.clear_z, cmd.clear_s)?;
            if cmd.clear_z && !(0.0..=1.0).contains(&cmd.clear_depth) {
                return Err(GpuExecError::InvalidSurface(
                    "maxwell3d_invalid_clear_depth",
                ));
            }
            let Some(rect) = resolve_clear_rect(
                cmd.scissor,
                cmd.window_origin,
                cmd.surface_clip,
                zeta.width,
                zeta.height,
            ) else {
                return Ok(());
            };
            let raw = prepare_zeta_clear_raw_slice(
                &zeta,
                origin_z,
                rect,
                clear_depth,
                clear_stencil,
                self.config.turing_gob_swap,
                bus,
            )?;
            return write_zeta_raw_slice_gob_swap(
                &zeta,
                origin_z,
                &raw,
                None,
                self.config.turing_gob_swap,
                bus,
            );
        }
        let rt = cmd
            .rt
            .ok_or(GpuExecError::InvalidSurface("maxwell3d_clear_missing_rt"))?;
        let (pixel_width, raw_format) = rt_pixel_width_and_format(&rt)?;
        let format = raw_format.effective_with_framebuffer_srgb(cmd.framebuffer_srgb);
        if any_ds {
            validate_zeta_matches(
                cmd.zeta,
                pixel_width,
                rt.height,
                Some(rt.range),
                cmd.clear_z,
                cmd.clear_s,
                bus,
            )?;
            if cmd.clear_z && !(0.0..=1.0).contains(&cmd.clear_depth) {
                return Err(GpuExecError::InvalidSurface(
                    "maxwell3d_invalid_clear_depth",
                ));
            }
        }
        let Some(rect) = resolve_clear_rect(
            cmd.scissor,
            cmd.window_origin,
            cmd.surface_clip,
            pixel_width,
            rt.height,
        ) else {
            return Ok(());
        };
        let ds_clear = if any_ds {
            let zeta = cmd
                .zeta
                .ok_or(GpuExecError::InvalidSurface("maxwell3d_missing_zeta"))?;
            let raw = prepare_zeta_clear_raw_slice(
                &zeta,
                origin_z,
                rect,
                clear_depth,
                clear_stencil,
                self.config.turing_gob_swap,
                bus,
            )?;
            Some((zeta, raw))
        } else {
            None
        };
        let physical_mask = format.physical_channel_mask();
        let effective_mask = req_mask & physical_mask;
        if effective_mask != 0 {
            let clear_color = match format.numeric() {
                RenderTargetNumericClass::Uint => Maxwell3dClearColor::Uint(cmd.clear_color_bits),
                RenderTargetNumericClass::Sint => {
                    Maxwell3dClearColor::Sint(cmd.clear_color_bits.map(u32::cast_signed))
                }
                RenderTargetNumericClass::Float
                | RenderTargetNumericClass::Unorm
                | RenderTargetNumericClass::Snorm
                | RenderTargetNumericClass::Srgb => Maxwell3dClearColor::Float(cmd.clear_color),
            };
            let target = ActiveSessionKey::single(
                pixel_width,
                rt.height,
                format,
                None,
                Maxwell3dSampleCount::S1,
            );
            let all_channels = effective_mask == physical_mask;
            let native_pixels = if all_channels && is_full_target_rect(rect, pixel_width, rt.height)
            {
                self.send_clear(target, clear_color, None, None)?
            } else if all_channels {
                let initial = read_rt_pixels_slice_from_bus_gob_swap(
                    &rt,
                    origin_z,
                    self.config.turing_gob_swap,
                    bus,
                )?;
                self.send_clear(target, clear_color, Some(initial), Some(rect))?
            } else {
                if !supports_partial_clear_format(format) {
                    return Err(GpuExecError::UnsupportedOp {
                        op: "maxwell3d_partial_clear_format",
                    });
                }
                let bpp = usize::try_from(format.bytes_per_pixel())
                    .map_err(|_| GpuExecError::InvalidSurface("maxwell3d_invalid_clear_rect"))?;
                let existing = read_rt_pixels_slice_from_bus_gob_swap(
                    &rt,
                    origin_z,
                    self.config.turing_gob_swap,
                    bus,
                )?;
                let cleared = self.send_clear(target, clear_color, None, None)?;
                let clear_px = cleared
                    .get(..bpp)
                    .ok_or(GpuExecError::InvalidSurface("maxwell3d_vk_backend_error"))?;
                let mask = [cmd.clear_r, cmd.clear_g, cmd.clear_b, cmd.clear_a];
                merge_masked_color_rect(&existing, format, clear_px, pixel_width, rect, mask)?
            };
            write_rt_readback_slice_gob_swap(
                &rt,
                origin_z,
                &native_pixels,
                None,
                self.config.turing_gob_swap,
                bus,
            )?;
        }
        if let Some((zeta, raw)) = ds_clear {
            write_zeta_raw_slice_gob_swap(
                &zeta,
                origin_z,
                &raw,
                None,
                self.config.turing_gob_swap,
                bus,
            )?;
        }
        Ok(())
    }

    #[expect(
        clippy::too_many_arguments,
        clippy::too_many_lines,
        reason = "resident draw path orchestrates RT/ZETA residency, RT-as-texture, feedback copy, and Verify oracle"
    )]
    #[expect(
        clippy::similar_names,
        reason = "stage prefixes vs, tcs, tes, gs and fs are the names used across the backend; tic and tsc are the hardware names of the two descriptor pools"
    )]
    fn resident_draw(
        &mut self,
        cmd: &Maxwell3dDrawSnapshot,
        ctx: &ValidatedDrawContext,
        topology: Maxwell3dTopology,
        viewport: Maxwell3dViewport,
        scissor: Maxwell3dScissor,
        depth_state: DepthState,
        inputs: ResidentDrawInputs,
        lower_left_frag_coord_height_bits: Option<u32>,
        fixed_point_size_bits: Option<u32>,
        invert_point_coord_y: bool,
        alpha_test: Option<viberden_shader::AlphaTestConfig>,
        mut cbufs: Vec<(ShaderStage, u32, CbufData)>,
        mut fetched_ssbos: FetchedDrawSsbos,
        ext_si_formats: bool,
        xfb_config: Option<Arc<XfbConfig>>,
        xfb_targets: &[(u8, GpuVAddr, u32)],
        bus: &mut dyn GpuMemoryBus,
    ) -> Result<(), GpuExecError> {
        let t_rdraw = self.perf.start_timer();
        let (
            vs_key_ref,
            vs_tr_ref,
            fs_key_ref,
            fs_tr_ref,
            opt_stages_ref,
            vertex_layout_ref,
            precomputed_attr_ends,
        ): DrawStageRefs<'_> = match &inputs {
            ResidentDrawInputs::Owned {
                vs: (vk, vt, _, _),
                fs: (fk, ft, _, _),
                opt_stages,
                vertex_layout,
                ..
            } => (
                vk.as_ref(),
                vt.as_ref(),
                fk.as_ref(),
                ft.as_ref(),
                opt_stages.as_ref(),
                vertex_layout,
                None,
            ),
            ResidentDrawInputs::Cached { payload, .. } => (
                payload.vs_key.as_ref(),
                payload.vs_tr.as_ref(),
                payload.fs_key.as_ref(),
                payload.fs_tr.as_ref(),
                None,
                &payload.vertex_layout,
                Some(&payload.stream_attr_ends),
            ),
        };
        let need_depth =
            depth_state.test_enable || depth_state.write_enable || depth_state.bounds_test_enable;
        let need_ds = need_depth || ctx.stencil_state.enable;
        let depth_format = if need_ds {
            let z = cmd
                .zeta
                .ok_or(GpuExecError::InvalidSurface("maxwell3d_missing_zeta"))?;
            let zfmt = decode_supported_zeta_format(z.format)?;
            map_zeta_host_depth(zfmt)?
        } else {
            MaxwellDepthFormat::D32SfloatS8Uint
        };

        let target = ActiveSessionKey::from_slice(
            ctx.pixel_width,
            ctx.height,
            &ctx.formats,
            Some(depth_format),
            Maxwell3dSampleCount::S1,
        );
        let mut snapshots = self.query_resident_surfaces(&target)?;
        let is_verify_mode = self.config.residency_mode == GpuResidencyMode::Verify;
        let zeta_writes = need_ds
            && (depth_state.write_enable
                || (ctx.stencil_state.enable
                    && ((ctx.stencil_state.front.write_mask & 0xFF) != 0
                        || (ctx.stencil_state.back.write_mask & 0xFF) != 0)));
        let (cur_gmmu_for_memo, cur_host_for_memo) = effective_mapping_epochs(bus);
        let cur_mirror_for_memo = self.cached_mirror_epoch;
        let cur_topology_for_memo = self.topology_epoch.load(Ordering::Acquire);
        let cur_land_for_memo = self.land_epoch.load(Ordering::Acquire);

        let mut rt_keys = std::mem::take(&mut self.scratch_rt_keys);
        rt_keys.clear();
        let mut active_write_ranges = std::mem::take(&mut self.scratch_active_write_ranges);
        active_write_ranges.clear();
        let mut cached_rt_zeta_hit: Option<(
            Arc<CachedRtZetaReqs>,
            u64,
            Option<viberden_gpu_core::Maxwell3dZetaTarget>,
        )> = None;
        let mut zeta_key_info: Option<(
            ResidentSurfaceKey,
            u64,
            viberden_gpu_core::Maxwell3dZetaTarget,
        )> = None;

        if !is_verify_mode
            && let Some(gmmu_gen) = cur_gmmu_for_memo
            && cur_mirror_for_memo != 0
            && ctx.rts.len() <= MAX_COLOR_ATTACHMENTS
            && ctx.formats.len() <= MAX_COLOR_ATTACHMENTS
            && let Some(pos) = self.rt_zeta_memo.iter().position(|m| {
                m.gmmu_gen == gmmu_gen
                    && m.host_epoch == cur_host_for_memo
                    && m.topology_epoch == cur_topology_for_memo
                    && m.land_epoch == cur_land_for_memo
                    && m.rt_len == ctx.rts.len()
                    && m.fmt_len == ctx.formats.len()
                    && m.zeta == (if need_ds { cmd.zeta } else { None })
                    && m.depth_format == (if need_ds { Some(depth_format) } else { None })
                    && m.zeta_writes == zeta_writes
                    && m.formats.get(..m.fmt_len) == Some(&ctx.formats[..])
                    && m.rts.get(..m.rt_len) == Some(&ctx.rts[..])
            })
        {
            if pos > 0 {
                let entry = self.rt_zeta_memo.remove(pos);
                self.rt_zeta_memo.insert(0, entry);
            }
            if let Some(m) = self.rt_zeta_memo.first() {
                active_write_ranges.extend_from_slice(&m.active_write_ranges);
                cached_rt_zeta_hit = Some((Arc::clone(&m.cached_reqs), m.hit_count, m.zeta));
            }
        } else {
            for (opt_rt, fmt) in ctx.rts.iter().zip(ctx.formats.iter().copied()) {
                if let Some(rt) = opt_rt {
                    let (key, footprint) =
                        build_rt_resident_key(rt, fmt, &mut self.phys_range_cache, bus)?;
                    active_write_ranges.extend_from_slice(&key.phys_ranges);
                    rt_keys.push(Some((key, footprint, *rt, fmt)));
                } else {
                    rt_keys.push(None);
                }
            }
            zeta_key_info = if need_ds {
                let zeta = cmd
                    .zeta
                    .ok_or(GpuExecError::InvalidSurface("maxwell3d_missing_zeta"))?;
                let (key, footprint) = build_zeta_resident_key(
                    &zeta,
                    depth_format.to_vk(),
                    &mut self.phys_range_cache,
                    bus,
                )?;
                // Only writable ZETA requires FeedbackCopy when sampled; read-only ZETA is bound in
                // `DEPTH_STENCIL_READ_ONLY_OPTIMAL` and can be depth-tested and sampled directly.
                if zeta_writes {
                    active_write_ranges.extend_from_slice(&key.phys_ranges);
                }
                Some((key, footprint, zeta))
            } else {
                None
            };
            let mut target_keys: Vec<(&ResidentSurfaceKey, bool)> = rt_keys
                .iter()
                .flatten()
                .map(|(k, _, _, _)| (k, false))
                .collect();
            if let Some((ref zk, _, _)) = zeta_key_info {
                target_keys.push((zk, false));
            }
            let _ = self.pre_land_for_resident_keys(&target_keys, &mut snapshots, &target, bus)?;
        }

        let t_simg = self.perf.start_timer();
        let mut simg_acc = ResidentStorageImageAcc::default();
        if !vs_tr_ref.resources.storage_images.is_empty()
            || !fs_tr_ref.resources.storage_images.is_empty()
            || opt_stages_ref.is_some_and(OptionalDrawStages::has_storage_images)
        {
            let root_tables = cmd.native_root_tables.as_deref();
            fetch_stage_graphics_storage_images_resident(
                ShaderStage::Vertex,
                &vs_tr_ref.resources.storage_images,
                &cmd.const_buffers[BIND_GROUP_STAGE_VERTEX],
                root_tables,
                cmd.bindless_texture_cb_slot,
                cmd.tic_pool,
                self.config.turing_gob_swap,
                ext_si_formats,
                !is_verify_mode,
                &snapshots,
                &active_write_ranges,
                &mut self.phys_range_cache,
                bus,
                &mut simg_acc,
                Some(&mut self.last_vk_error),
            )?;
            if let Some(opt) = opt_stages_ref {
                opt.try_for_each_stage(|stage, bg_stage, tr| {
                    fetch_stage_graphics_storage_images_resident(
                        stage,
                        &tr.resources.storage_images,
                        stage_const_buffers(cmd, bg_stage),
                        root_tables,
                        cmd.bindless_texture_cb_slot,
                        cmd.tic_pool,
                        self.config.turing_gob_swap,
                        ext_si_formats,
                        !is_verify_mode,
                        &snapshots,
                        &active_write_ranges,
                        &mut self.phys_range_cache,
                        bus,
                        &mut simg_acc,
                        Some(&mut self.last_vk_error),
                    )
                })?;
            }
            fetch_stage_graphics_storage_images_resident(
                ShaderStage::Fragment,
                &fs_tr_ref.resources.storage_images,
                &cmd.const_buffers[BIND_GROUP_STAGE_FRAGMENT],
                root_tables,
                cmd.bindless_texture_cb_slot,
                cmd.tic_pool,
                self.config.turing_gob_swap,
                ext_si_formats,
                !is_verify_mode,
                &snapshots,
                &active_write_ranges,
                &mut self.phys_range_cache,
                bus,
                &mut simg_acc,
                Some(&mut self.last_vk_error),
            )?;
        }
        Vk3dPerfAtomics::add_ns_opt(&self.perf.draw_simg_ns, t_simg);
        let storage_images = simg_acc.images;
        let resident_storage_images = simg_acc.resident;
        let storage_img_writebacks = simg_acc.writebacks;
        let storage_img_ranges = simg_acc.ranges;
        if !resident_storage_images.is_empty() {
            let rsi_targets: Vec<(&ResidentSurfaceKey, bool)> = resident_storage_images
                .iter()
                .map(|r| (&r.key, false))
                .collect();
            let _ = self.pre_land_for_resident_keys(&rsi_targets, &mut snapshots, &target, bus)?;
            for rsi in &resident_storage_images {
                if rsi.writable {
                    active_write_ranges.extend_from_slice(&rsi.key.phys_ranges);
                }
            }
        }

        let opt_heap_bindings =
            opt_stages_ref.map_or(0, OptionalDrawStages::bindless_heap_bindings);
        let heap_preload_tx = (self.config.residency_mode == GpuResidencyMode::Resident
            && (vs_tr_ref.resources.bindless_heap_bindings
                | fs_tr_ref.resources.bindless_heap_bindings
                | opt_heap_bindings)
                != 0)
            .then(|| self.ensure_worker().ok().cloned())
            .flatten();
        let land_handle = &self.cached_land_handle;
        let snapshot_first_phys =
            if self.cached_mirror_epoch != 0 && Arc::ptr_eq(&snapshots, &self.cached_snapshots) {
                Some(&self.cached_snapshot_first_phys)
            } else {
                None
            };
        let mut res_tex_ctx = ResidentTexLookupCtx {
            snapshots: &snapshots,
            snapshot_first_phys,
            topology_epoch: cur_topology_for_memo,
            land_epoch: cur_land_for_memo,
            active_write_ranges: &active_write_ranges,
            land_handle,
            phys_range_cache: &mut self.phys_range_cache,
            out_bindings: {
                let mut v = std::mem::take(&mut self.scratch_res_tex_bindings);
                v.clear();
                v
            },
            out_guest_ranges: {
                let mut v = std::mem::take(&mut self.scratch_res_tex_ranges);
                v.clear();
                v
            },
            as_tex_hits: &self.resident_rt_as_tex_hits,
            feedback_copies: &self.resident_rt_feedback_copies,
            skipped_stale_resident: false,
            any_clean_resident_hit: false,
            out_heap_candidates: Vec::new(),
            out_heap_mip_candidates: Vec::new(),
        };
        let t_tex = self.perf.start_timer();
        let root_tables = cmd.native_root_tables.as_deref();
        let cur_global_tex = bus.global_write_epoch();
        let cur_armed_tex = bus.armed_invalidation_epoch();
        let cur_evict_gen = self.texture_cache.eviction_gen;
        let mut normal_textures = std::mem::take(&mut self.scratch_normal_textures);
        normal_textures.clear();
        let [mut vs_bank, mut fs_bank] = [StageTexBank::default(), StageTexBank::default()];
        let [vs_bank_memo, fs_bank_memo] = &mut self.stage_tex_bank_memo;
        let allow_bank_arc = !is_verify_mode && storage_img_ranges.is_empty();
        let mut stage_handles = std::mem::take(&mut self.scratch_tex_handles);
        let mut raw_watched = std::mem::take(&mut self.scratch_raw_watched);
        let mut raw_watched_regs = std::mem::take(&mut self.scratch_raw_watched_regions);
        let mut raw_watched_pages = std::mem::take(&mut self.scratch_raw_watched_pages);
        let mut raw_watched_tex_pages = std::mem::take(&mut self.scratch_raw_watched_tex_pages);
        let mut raw_watched_desc_words = std::mem::take(&mut self.scratch_raw_watched_desc_words);
        let has_dirty_ssbos = self.dirty_ssbos.count() > 0;
        let cur_dirty_ssbo_gen = if has_dirty_ssbos {
            self.dirty_ssbos.mutation_gen()
        } else {
            0
        };
        let use_snap_map_tex =
            self.cached_mirror_epoch != 0 && Arc::ptr_eq(&snapshots, &self.cached_snapshots);
        let snap_phys_ranges = self.cached_snapshot_phys_ranges.as_slice();
        let snap_phys_min = self.cached_snapshot_phys_min;
        let snap_phys_max = self.cached_snapshot_phys_max;
        let overlaps_cached_snaps = |ranges: &[(u64, u64)], rmin: u64, rmax: u64| -> bool {
            if ranges.is_empty() || rmin >= snap_phys_max || rmax <= snap_phys_min {
                return false;
            }
            ranges.iter().any(|&(s, l)| {
                if l == 0 {
                    return false;
                }
                let e = s.saturating_add(l);
                if s >= snap_phys_max || e <= snap_phys_min {
                    return false;
                }
                let idx = snap_phys_ranges.partition_point(|&(rs, rl)| rs.saturating_add(rl) <= s);
                snap_phys_ranges.get(idx).is_some_and(|&(rs, _)| rs < e)
            })
        };
        for (bank, bank_memo, stage, bindings, shader_key_opt, stage_cbufs) in [
            (
                &mut vs_bank,
                vs_bank_memo,
                ShaderStage::Vertex,
                &vs_tr_ref.resources.textures_2d,
                vs_key_ref,
                &cmd.const_buffers[BIND_GROUP_STAGE_VERTEX],
            ),
            (
                &mut fs_bank,
                fs_bank_memo,
                ShaderStage::Fragment,
                &fs_tr_ref.resources.textures_2d,
                fs_key_ref,
                &cmd.const_buffers[BIND_GROUP_STAGE_FRAGMENT],
            ),
        ] {
            if bindings.is_empty() {
                continue;
            }
            read_stage_tex_handles(
                stage,
                bindings,
                stage_cbufs,
                &cbufs,
                root_tables,
                cmd.bindless_texture_cb_slot,
                ctx.via_header_index,
                bus,
                &mut stage_handles,
            )?;
            let stage_memo_hash = if !is_verify_mode && let Some(sk) = shader_key_opt {
                use std::hash::{Hash, Hasher};
                let mut h = crate::resident_surfaces::FxHasher::default();
                sk.hash(&mut h);
                stage_handles.hash(&mut h);
                Some(h.finish())
            } else {
                None
            };
            let memo_hit = if !is_verify_mode
                && let (Some(sk), Some(mh), Some(gmmu_gen), Some(cg)) = (
                    shader_key_opt,
                    stage_memo_hash,
                    cur_gmmu_for_memo,
                    cur_global_tex,
                )
                && let Some(m) = bank_memo.get_mut(&mh)
            {
                let base_key_ok = m.shader_key == *sk
                    && m.handles.as_ref() == stage_handles.as_slice()
                    && m.tic_pool == cmd.tic_pool
                    && m.tsc_pool == cmd.tsc_pool
                    && m.via_header_index == ctx.via_header_index
                    && m.gmmu_gen == gmmu_gen
                    && m.host_epoch == cur_host_for_memo
                    && m.tex_cache_eviction_gen == cur_evict_gen;
                let res_epochs_ok = if !base_key_ok {
                    false
                } else if m.resident_bindings.is_empty() {
                    if m.topology_epoch == cur_topology_for_memo {
                        true
                    } else if use_snap_map_tex
                        && m.normal_tex_phys_valid
                        && !overlaps_cached_snaps(
                            &m.normal_tex_phys_ranges,
                            m.normal_tex_phys_min,
                            m.normal_tex_phys_max,
                        )
                    {
                        m.topology_epoch = cur_topology_for_memo;
                        true
                    } else {
                        false
                    }
                } else {
                    let feedback_ok = if m.fb_copies == 0 {
                        active_write_ranges.is_empty()
                            || m.resident_bindings.iter().all(|(rb, _)| match &rb.source {
                                ResidentTexSource::Direct { surface_key, .. } => {
                                    !ranges_overlap(&surface_key.phys_ranges, &active_write_ranges)
                                }
                                ResidentTexSource::MipChainAssemble { mips, .. } => {
                                    mips.iter().all(|(k, ..)| {
                                        !ranges_overlap(&k.phys_ranges, &active_write_ranges)
                                    })
                                }
                                ResidentTexSource::FeedbackCopy { .. } => false,
                            })
                    } else {
                        m.active_write_ranges == active_write_ranges
                    };
                    if !feedback_ok {
                        false
                    } else if (m.all_resident_dirty
                        && m.topology_epoch == cur_topology_for_memo
                        && m.land_epoch == cur_land_for_memo)
                        || (!m.all_resident_dirty && m.mirror_epoch == cur_mirror_for_memo)
                    {
                        true
                    } else if use_snap_map_tex && m.normal_tex_phys_valid {
                        let mut all_dirty_now = true;
                        let rbs_still_valid =
                            m.resident_bindings
                                .iter_mut()
                                .all(|(rb, _)| match &mut rb.source {
                                    ResidentTexSource::Direct {
                                        handle,
                                        surface_key,
                                        ..
                                    }
                                    | ResidentTexSource::FeedbackCopy {
                                        handle,
                                        surface_key,
                                        ..
                                    } => self
                                        .cached_snap_by_key
                                        .get(surface_key)
                                        .and_then(|&idx| snapshots.get(idx))
                                        .is_some_and(|s| {
                                            if s.dirty_on_gpu {
                                                *handle = s.handle;
                                                return true;
                                            }
                                            all_dirty_now = false;
                                            if !s.page_stamps.is_empty()
                                                && bus.validate_gpu_page_epochs(&s.page_stamps)
                                            {
                                                *handle = s.handle;
                                                true
                                            } else {
                                                false
                                            }
                                        }),
                                    ResidentTexSource::MipChainAssemble { mips, .. } => {
                                        mips.iter().all(|(mip_key, _, _, _, _)| {
                                            self.cached_snap_by_key
                                                .get(mip_key)
                                                .and_then(|&idx| snapshots.get(idx))
                                                .is_some_and(|s| {
                                                    if s.dirty_on_gpu {
                                                        true
                                                    } else {
                                                        all_dirty_now = false;
                                                        !s.page_stamps.is_empty()
                                                            && bus.validate_gpu_page_epochs(
                                                                &s.page_stamps,
                                                            )
                                                    }
                                                })
                                        })
                                    }
                                });
                        let normal_disjoint = m.topology_epoch == cur_topology_for_memo
                            || !overlaps_cached_snaps(
                                &m.normal_tex_phys_ranges,
                                m.normal_tex_phys_min,
                                m.normal_tex_phys_max,
                            );
                        if rbs_still_valid && normal_disjoint {
                            m.topology_epoch = cur_topology_for_memo;
                            m.land_epoch = cur_land_for_memo;
                            m.mirror_epoch = cur_mirror_for_memo;
                            m.all_resident_dirty = all_dirty_now;
                            true
                        } else {
                            false
                        }
                    } else {
                        false
                    }
                };
                let key_ok = base_key_ok && res_epochs_ok;
                let uploaded_ok = if key_ok {
                    if m.all_uploaded {
                        true
                    } else if m.normal_textures.iter().all(|t| {
                        t.content_id == 0 || self.texture_cache.is_uploaded(t.content_id, t.target)
                    }) {
                        m.all_uploaded = true;
                        true
                    } else {
                        false
                    }
                } else {
                    false
                };
                let ssbo_clean = uploaded_ok
                    && (!has_dirty_ssbos
                        || m.clean_dirty_ssbo_gen == cur_dirty_ssbo_gen
                        || (m.watched_va_min < m.watched_va_max
                            && !self.cbuf_read_cache.overlaps_dirty_va(
                                m.watched_va_min,
                                m.watched_va_max.saturating_sub(m.watched_va_min),
                            ))
                        || !m.watched_ranges.iter().any(|(va, len)| {
                            self.cbuf_read_cache.overlaps_dirty_va(va.get(), len.get())
                        }));
                if ssbo_clean && has_dirty_ssbos {
                    m.clean_dirty_ssbo_gen = cur_dirty_ssbo_gen;
                }
                let coherent = if ssbo_clean {
                    let validate_tex_ok = |m: &mut StageTexBankMemo,
                                           texture_cache: &TextureDecodeCache,
                                           bus: &dyn GpuMemoryBus|
                     -> bool {
                        if (m.tex_region_epochs.is_empty() && m.tex_page_stamps.is_empty())
                            || (m.tex_armed_invalidation_epoch.is_some()
                                && cur_armed_tex == m.tex_armed_invalidation_epoch)
                        {
                            return true;
                        }
                        if !m.tex_region_epochs.is_empty() && m.tex_region_epochs.is_valid(bus) {
                            if m.tex_armed_invalidation_epoch.is_some() {
                                m.tex_armed_invalidation_epoch = cur_armed_tex;
                            }
                            return true;
                        }
                        if !m.tex_page_stamps.is_empty()
                            && bus.validate_gpu_page_epochs(&m.tex_page_stamps)
                        {
                            let _ = m.tex_region_epochs.refresh_in_place(bus);
                            if m.tex_armed_invalidation_epoch.is_some() {
                                m.tex_armed_invalidation_epoch = cur_armed_tex;
                            }
                            return true;
                        }
                        if m.all_static_tex_armed
                            && m.normal_textures.iter().all(|t| {
                                t.content_id == 0
                                    || texture_cache.validate_content_id_pages(t.content_id, bus)
                            })
                        {
                            let _ = m.tex_region_epochs.refresh_in_place(bus);
                            if m.tex_armed_invalidation_epoch.is_some() {
                                m.tex_armed_invalidation_epoch = cur_armed_tex;
                            }
                            return true;
                        }
                        false
                    };
                    let all_armed = m.armed_invalidation_epoch.is_some() || cur_armed_tex.is_none();
                    let same_submit = m.submit_seq == self.submit_seq;
                    let can_trust_epochs = all_armed || same_submit;
                    if m.watched_ranges.is_empty()
                        || (m.armed_invalidation_epoch.is_some()
                            && cur_armed_tex == m.armed_invalidation_epoch)
                        || (can_trust_epochs && cg == m.global_write_epoch)
                    {
                        m.submit_seq = self.submit_seq;
                        true
                    } else if m.desc_pages_volatile {
                        let tex_ok = validate_tex_ok(m, &self.texture_cache, bus);
                        let desc_ok = m.desc_words_valid
                            && (((same_submit || cur_armed_tex.is_none())
                                && !m.desc_region_epochs.is_empty()
                                && m.desc_region_epochs.is_valid(bus))
                                || (validate_desc_words(&m.desc_words, bus) && {
                                    let _ = m.desc_region_epochs.refresh_in_place(bus);
                                    true
                                }));
                        if tex_ok && desc_ok {
                            m.global_write_epoch = cg;
                            m.submit_seq = self.submit_seq;
                            true
                        } else {
                            false
                        }
                    } else if can_trust_epochs && m.watched_region_epochs.is_valid(bus) {
                        m.global_write_epoch = cg;
                        m.submit_seq = self.submit_seq;
                        if m.armed_invalidation_epoch.is_some() {
                            m.armed_invalidation_epoch = cur_armed_tex;
                        }
                        if m.tex_armed_invalidation_epoch.is_some() {
                            m.tex_armed_invalidation_epoch = cur_armed_tex;
                        }
                        true
                    } else if !m.watched_page_stamps.is_empty()
                        && all_armed
                        && bus.validate_gpu_page_epochs(&m.watched_page_stamps)
                    {
                        let _ = m.watched_region_epochs.refresh_in_place(bus);
                        m.global_write_epoch = cg;
                        m.submit_seq = self.submit_seq;
                        if m.armed_invalidation_epoch.is_some() {
                            m.armed_invalidation_epoch = cur_armed_tex;
                        }
                        if m.tex_armed_invalidation_epoch.is_some() {
                            m.tex_armed_invalidation_epoch = cur_armed_tex;
                        }
                        true
                    } else if m.desc_words_valid && validate_tex_ok(m, &self.texture_cache, bus) {
                        if can_trust_epochs
                            && !m.desc_region_epochs.is_empty()
                            && m.desc_region_epochs.is_valid(bus)
                        {
                            // Only a large (>64 page) static texture's 2 MiB region saw an
                            // unrelated write; descriptor pages were untouched. Refresh epochs
                            // without latching `desc_pages_volatile`.
                            let _ = m.watched_region_epochs.refresh_in_place(bus);
                            m.global_write_epoch = cg;
                            m.submit_seq = self.submit_seq;
                            if m.armed_invalidation_epoch.is_some() {
                                m.armed_invalidation_epoch = cur_armed_tex;
                            }
                            true
                        } else if validate_desc_words(&m.desc_words, bus) {
                            let _ = m.desc_region_epochs.refresh_in_place(bus);
                            m.desc_pages_volatile = true;
                            m.global_write_epoch = cg;
                            m.submit_seq = self.submit_seq;
                            true
                        } else {
                            false
                        }
                    } else {
                        false
                    }
                } else {
                    false
                };
                if coherent {
                    if allow_bank_arc && m.all_uploaded {
                        if !m.normal_textures.is_empty() {
                            *bank = StageTexBank {
                                textures: Some(Arc::clone(&m.normal_textures)),
                                unnorm_mask: m.unnorm_mask,
                                uint_mask: m.uint_mask,
                                sint_mask: m.sint_mask,
                                sampled_buffer_mask: m.sampled_buffer_mask,
                            };
                        }
                    } else {
                        normal_textures.extend(m.normal_textures.iter().cloned());
                    }
                    res_tex_ctx
                        .out_bindings
                        .extend(m.resident_bindings.iter().cloned());
                    res_tex_ctx
                        .out_guest_ranges
                        .extend(m.resident_guest_ranges.iter().copied());
                    if m.as_tex_hits > 0 {
                        self.resident_rt_as_tex_hits
                            .fetch_add(m.as_tex_hits, Ordering::Relaxed);
                    }
                    if m.fb_copies > 0 {
                        self.resident_rt_feedback_copies
                            .fetch_add(m.fb_copies, Ordering::Relaxed);
                    }
                    true
                } else {
                    false
                }
            } else {
                false
            };
            if memo_hit {
                continue;
            }
            let res_bind_base = res_tex_ctx.out_bindings.len();
            let res_range_base = res_tex_ctx.out_guest_ranges.len();
            let hits_before = self.resident_rt_as_tex_hits.load(Ordering::Relaxed);
            let fbs_before = self.resident_rt_feedback_copies.load(Ordering::Relaxed);
            let pre_skipped = res_tex_ctx.skipped_stale_resident;
            res_tex_ctx.skipped_stale_resident = false;
            res_tex_ctx.any_clean_resident_hit = false;
            raw_watched.clear();
            raw_watched_regs.clear();
            raw_watched_pages.clear();
            raw_watched_tex_pages.clear();
            raw_watched_desc_words.clear();
            let mut watched_epochs = StageWatchedEpochs {
                regions: &mut raw_watched_regs,
                all_regions_ok: true,
                pages: &mut raw_watched_pages,
                pages_bloom: [0; 4],
                all_pages_ok: true,
                tex_pages: &mut raw_watched_tex_pages,
                tex_pages_bloom: [0; 4],
                all_tex_pages_ok: true,
                all_pages_armed: true,
                desc_words: &mut raw_watched_desc_words,
                all_desc_words_ok: true,
            };
            let capture_memo = !is_verify_mode && shader_key_opt.is_some();
            let pre_stage_armed = bus.armed_invalidation_epoch();
            let fetched_stage = fetch_maxwell_textures_2d_inner_diag(
                stage,
                bindings,
                stage_cbufs,
                root_tables,
                cmd.bindless_texture_cb_slot,
                ctx.via_header_index,
                cmd.tic_pool,
                cmd.tsc_pool,
                self.config.turing_gob_swap,
                bus,
                Some(&mut self.texture_cache),
                Some(&self.null_texture_bindings),
                Some(&mut self.scratch_buffers),
                Some(&mut res_tex_ctx),
                Some(&mut self.last_vk_error),
                capture_memo.then_some(&mut raw_watched),
                capture_memo.then_some(&mut watched_epochs),
                Some(&stage_handles),
                (!is_verify_mode).then_some(&mut self.descriptor_pool_cache),
                is_verify_mode,
            )?;
            let skipped_now = res_tex_ctx.skipped_stale_resident;
            res_tex_ctx.skipped_stale_resident = pre_skipped || skipped_now;
            let all_resident_dirty = !res_tex_ctx.any_clean_resident_hit;
            let mut all_regions_covered = watched_epochs.all_regions_ok;
            // Static texture & TIC/TSC descriptor coherence is independent of resident RT
            // cleanliness (`res_epochs_ok` validates clean RTs via `mirror_epoch`/`page_stamps`).
            let mut all_pages_covered = watched_epochs.all_pages_ok;
            let mut all_tex_pages_covered = watched_epochs.all_tex_pages_ok;
            let all_desc_words_covered = watched_epochs.all_desc_words_ok;
            if !is_verify_mode
                && !skipped_now
                && all_regions_covered
                && let (Some(sk), Some(gmmu_gen), Some(cg)) =
                    (shader_key_opt, cur_gmmu_for_memo, cur_global_tex)
                && fetched_stage
                    .iter()
                    .all(|t| t.content_id != 0 || t.pixels.len() <= 24)
            {
                let desc_region_epochs = RegionEpochs::from_pairs(watched_epochs.regions);
                let mut tex_only_regions: Vec<(usize, u64)> = Vec::new();
                let mut all_tex_regions_ok = true;
                let mut has_any_static_tex = false;
                let mut all_static_tex_armed = true;
                let mut watched_ranges: Vec<(GpuVAddr, ByteLen)> =
                    Vec::with_capacity(raw_watched.len().saturating_add(fetched_stage.len()));
                for &(va, len) in &raw_watched {
                    if !watched_ranges.iter().any(|&(v, l)| v == va && l == len) {
                        watched_ranges.push((va, len));
                    }
                }
                for t in &fetched_stage {
                    if t.content_id == 0 {
                        if !t.guest_ranges.is_empty() || t.guest_range.is_some() {
                            watched_epochs.all_pages_armed = false;
                            all_static_tex_armed = false;
                        }
                        continue;
                    }
                    has_any_static_tex = true;
                    let tex_regs = self
                        .texture_cache
                        .region_epochs_for_content_id(t.content_id);
                    if !tex_regs.append_unique_regions(watched_epochs.regions) {
                        all_regions_covered = false;
                        break;
                    }
                    if all_tex_regions_ok && !tex_regs.append_unique_regions(&mut tex_only_regions)
                    {
                        all_tex_regions_ok = false;
                    }
                    if all_pages_covered || all_tex_pages_covered {
                        let tex_pages = self.texture_cache.page_stamps_for_content_id(t.content_id);
                        if tex_pages.is_empty() {
                            all_static_tex_armed = false;
                        }
                        watched_epochs.push_tex_pages(&tex_pages);
                        all_pages_covered &= watched_epochs.all_pages_ok;
                        all_tex_pages_covered &= watched_epochs.all_tex_pages_ok;
                    } else if !self.texture_cache.has_content_stamps(t.content_id) {
                        watched_epochs.all_pages_armed = false;
                        all_static_tex_armed = false;
                    }
                    let gr_iter = if !t.guest_ranges.is_empty() {
                        t.guest_ranges.as_ref()
                    } else if let Some(ref gr) = t.guest_range {
                        std::slice::from_ref(gr)
                    } else {
                        &[]
                    };
                    for gr in gr_iter {
                        let va = gr.gpu_va();
                        let len = gr.len();
                        if !watched_ranges.iter().any(|&(v, l)| v == va && l == len) {
                            watched_ranges.push((va, len));
                        }
                    }
                }
                let watched_region_epochs = if all_regions_covered {
                    RegionEpochs::from_pairs(watched_epochs.regions)
                } else {
                    RegionEpochs::None
                };
                let watched_page_stamps: Box<[(PageIndex, ContentEpoch)]> =
                    if all_pages_covered && !watched_epochs.pages.is_empty() {
                        Box::from(watched_epochs.pages.as_slice())
                    } else {
                        Box::from([])
                    };
                // Large static textures (>256 KiB / 64 pages) still have exact 2 MiB region-epoch
                // coverage via `tex_only_regions`, so volatile TIC/TSC pages can validate via
                // `desc_words` + `tex_region_epochs` instead of falling back to full texture fetch.
                let tex_region_epochs = if all_tex_regions_ok && !tex_only_regions.is_empty() {
                    RegionEpochs::from_pairs(&tex_only_regions)
                } else {
                    RegionEpochs::None
                };
                let tex_covered_for_desc = !has_any_static_tex
                    || all_tex_pages_covered
                    || all_static_tex_armed
                    || (all_tex_regions_ok && !tex_region_epochs.is_empty());
                let desc_words_valid = all_desc_words_covered && tex_covered_for_desc;
                let tex_page_stamps: Box<[(PageIndex, ContentEpoch)]> =
                    if desc_words_valid && all_tex_pages_covered {
                        Box::from(watched_epochs.tex_pages.as_slice())
                    } else {
                        Box::from([])
                    };
                let desc_words: Box<[(GpuVAddr, [u8; 32])]> = if desc_words_valid {
                    watched_epochs
                        .desc_words
                        .iter()
                        .map(|&(va, words)| {
                            let mut bytes = [0u8; 32];
                            for (dst, &w) in
                                bytes.as_chunks_mut::<4>().0.iter_mut().zip(words.iter())
                            {
                                *dst = w.to_le_bytes();
                            }
                            (va, bytes)
                        })
                        .collect()
                } else {
                    Box::from([])
                };
                if all_regions_covered
                    && (watched_ranges.is_empty() || !watched_region_epochs.is_empty())
                    && (!has_dirty_ssbos
                        || !watched_ranges.iter().any(|(va, len)| {
                            self.cbuf_read_cache.overlaps_dirty_va(va.get(), len.get())
                        }))
                {
                    let all_uploaded = fetched_stage.iter().all(|t| {
                        t.content_id == 0
                            || t.is_texel_buffer
                            || self.texture_cache.is_uploaded(t.content_id, t.target)
                    });
                    let stripped_norm: Arc<[DecodedTexture2d]> = fetched_stage
                        .iter()
                        .map(|t| {
                            let mut c = t.clone();
                            if c.content_id != 0 && !c.is_texel_buffer {
                                c.pixels = empty_bytes_arc();
                            }
                            c
                        })
                        .collect();
                    let (vs_u, fs_u) = compute_unnormalized_tex_masks(&stripped_norm);
                    let (vs_ui, vs_si, fs_ui, fs_si) = compute_integer_tex_masks(&stripped_norm);
                    let (vs_sb, _, _, _, fs_sb) = compute_sampled_buffer_tex_masks(&stripped_norm);
                    let (unnorm_mask, uint_mask, sint_mask, sampled_buffer_mask) =
                        if stage == ShaderStage::Vertex {
                            (vs_u, vs_ui, vs_si, vs_sb)
                        } else {
                            (fs_u, fs_ui, fs_si, fs_sb)
                        };
                    let as_tex_hits = self
                        .resident_rt_as_tex_hits
                        .load(Ordering::Relaxed)
                        .saturating_sub(hits_before);
                    let fb_copies = self
                        .resident_rt_feedback_copies
                        .load(Ordering::Relaxed)
                        .saturating_sub(fbs_before);
                    let resident_bindings = res_tex_ctx
                        .out_bindings
                        .get(res_bind_base..)
                        .unwrap_or_default()
                        .to_vec();
                    let saved_write_ranges = if resident_bindings.is_empty() {
                        Vec::new()
                    } else {
                        active_write_ranges.clone()
                    };
                    let armed_invalidation_epoch = if watched_epochs.all_pages_armed {
                        pre_stage_armed
                    } else {
                        None
                    };
                    let tex_armed_invalidation_epoch = if has_any_static_tex && all_static_tex_armed
                    {
                        pre_stage_armed
                    } else {
                        None
                    };
                    let (mut watched_va_min, mut watched_va_max) = (u64::MAX, 0u64);
                    for &(va, len) in &watched_ranges {
                        if len.get() > 0 {
                            let s = va.get();
                            watched_va_min = watched_va_min.min(s);
                            watched_va_max = watched_va_max.max(s.saturating_add(len.get()));
                        }
                    }
                    let clean_dirty_ssbo_gen = if has_dirty_ssbos {
                        cur_dirty_ssbo_gen
                    } else {
                        u64::MAX
                    };
                    let mut normal_tex_phys_vec: Vec<(u64, u64)> = Vec::new();
                    let mut normal_tex_phys_valid = true;
                    for t in &fetched_stage {
                        let gr_iter = if !t.guest_ranges.is_empty() {
                            t.guest_ranges.as_ref()
                        } else if let Some(ref gr) = t.guest_range {
                            std::slice::from_ref(gr)
                        } else {
                            &[]
                        };
                        if t.content_id != 0 && gr_iter.is_empty() {
                            normal_tex_phys_valid = false;
                            break;
                        }
                        for gr in gr_iter {
                            if let Ok(pr) =
                                res_tex_ctx
                                    .phys_range_cache
                                    .resolve(gr.gpu_va(), gr.len(), bus)
                            {
                                normal_tex_phys_vec.extend_from_slice(&pr);
                            } else {
                                normal_tex_phys_valid = false;
                                break;
                            }
                        }
                        if !normal_tex_phys_valid {
                            break;
                        }
                    }
                    if normal_tex_phys_valid {
                        normalize_phys_ranges(&mut normal_tex_phys_vec);
                    } else {
                        normal_tex_phys_vec.clear();
                    }
                    let (normal_tex_phys_min, normal_tex_phys_max) =
                        match (normal_tex_phys_vec.first(), normal_tex_phys_vec.last()) {
                            (Some(&(s, _)), Some(&(ls, ll))) => (s, ls.saturating_add(ll)),
                            _ => (u64::MAX, 0),
                        };
                    let normal_tex_phys_ranges = Box::from(normal_tex_phys_vec.as_slice());
                    let memo_entry = StageTexBankMemo {
                        shader_key: *sk,
                        tic_pool: cmd.tic_pool,
                        tsc_pool: cmd.tsc_pool,
                        via_header_index: ctx.via_header_index,
                        gmmu_gen,
                        host_epoch: cur_host_for_memo,
                        mirror_epoch: cur_mirror_for_memo,
                        topology_epoch: cur_topology_for_memo,
                        land_epoch: cur_land_for_memo,
                        all_resident_dirty,
                        tex_cache_eviction_gen: self.texture_cache.eviction_gen,
                        all_uploaded,
                        active_write_ranges: saved_write_ranges,
                        handles: Box::from(stage_handles.as_slice()),
                        armed_invalidation_epoch,
                        tex_armed_invalidation_epoch,
                        all_static_tex_armed,
                        watched_region_epochs,
                        watched_page_stamps,
                        tex_page_stamps,
                        tex_region_epochs,
                        desc_region_epochs,
                        desc_words,
                        desc_words_valid,
                        desc_pages_volatile: false,
                        watched_ranges,
                        watched_va_min,
                        watched_va_max,
                        clean_dirty_ssbo_gen,
                        normal_tex_phys_ranges,
                        normal_tex_phys_min,
                        normal_tex_phys_max,
                        normal_tex_phys_valid,
                        global_write_epoch: cg,
                        submit_seq: self.submit_seq,
                        normal_textures: stripped_norm,
                        unnorm_mask,
                        uint_mask,
                        sint_mask,
                        sampled_buffer_mask,
                        resident_bindings,
                        resident_guest_ranges: res_tex_ctx
                            .out_guest_ranges
                            .get(res_range_base..)
                            .unwrap_or_default()
                            .to_vec(),
                        as_tex_hits,
                        fb_copies,
                    };
                    if let Some(mh) = stage_memo_hash {
                        if bank_memo.len() >= 16_384 && !bank_memo.contains_key(&mh) {
                            bank_memo.clear();
                        }
                        bank_memo.insert(mh, memo_entry);
                    }
                }
            }
            normal_textures.extend(fetched_stage);
        }
        if let Some(opt) = opt_stages_ref {
            opt.try_for_each_stage(|stage, bg_stage, tr| {
                if tr.resources.textures_2d.is_empty() {
                    return Ok(());
                }
                let fetched_opt = fetch_maxwell_textures_2d_inner_diag(
                    stage,
                    &tr.resources.textures_2d,
                    stage_const_buffers(cmd, bg_stage),
                    root_tables,
                    cmd.bindless_texture_cb_slot,
                    ctx.via_header_index,
                    cmd.tic_pool,
                    cmd.tsc_pool,
                    self.config.turing_gob_swap,
                    bus,
                    Some(&mut self.texture_cache),
                    Some(&self.null_texture_bindings),
                    Some(&mut self.scratch_buffers),
                    Some(&mut res_tex_ctx),
                    Some(&mut self.last_vk_error),
                    None,
                    None,
                    None,
                    None,
                    true,
                )?;
                normal_textures.extend(fetched_opt);
                Ok(())
            })?;
        }
        self.scratch_tex_handles = stage_handles;
        self.scratch_raw_watched = raw_watched;
        self.scratch_raw_watched_regions = raw_watched_regs;
        self.scratch_raw_watched_pages = raw_watched_pages;
        self.scratch_raw_watched_tex_pages = raw_watched_tex_pages;
        self.scratch_raw_watched_desc_words = raw_watched_desc_words;
        Vk3dPerfAtomics::add_ns_opt(&self.perf.tex_fetch_ns, t_tex);
        let cur_mirror_epoch = self.mirror_epoch.load(Ordering::Acquire);
        let cur_topology_epoch = self.topology_epoch.load(Ordering::Acquire);
        let cur_land_epoch = self.land_epoch.load(Ordering::Acquire);
        let general_feedback = self.config.residency_mode == GpuResidencyMode::Resident
            && self.config.policies.feedback_barrier_mode() == FeedbackBarrierMode::General;
        let heap_fetch = if (vs_tr_ref.resources.bindless_heap_bindings
            | fs_tr_ref.resources.bindless_heap_bindings
            | opt_heap_bindings)
            != 0
        {
            let t_heap = self.perf.start_timer();
            let outcome = match self.cached_bindless_heap.as_mut() {
                Some(cached) => cached.check_cache(
                    cmd.tic_pool,
                    cmd.tsc_pool,
                    ctx.via_header_index,
                    cur_mirror_epoch,
                    cur_topology_epoch,
                    cur_land_epoch,
                    &snapshots,
                    &active_write_ranges,
                    general_feedback,
                    bus,
                ),
                None => HeapCacheOutcome::Miss(HeapMissReason::Other),
            };
            if general_feedback {
                // Direct (non-bindless) textures already resolved with the real `active_write_ranges`;
                // bindless heap slots keep `VK_IMAGE_LAYOUT_GENERAL` and only use `FeedbackCopy`
                // for cropped extents (`needs_crop_copy`), never for overlapping active RTs.
                res_tex_ctx.active_write_ranges = &[];
            }
            match outcome {
                HeapCacheOutcome::HitNone => {
                    self.perf.heap_hits.fetch_add(1, Ordering::Relaxed);
                    if let Some(ref cached) = self.cached_bindless_heap {
                        self.bindless_heap_null_slots
                            .fetch_add(cached.skipped, Ordering::Relaxed);
                        self.bindless_heap_draws.fetch_add(1, Ordering::Relaxed);
                        self.bindless_heap_textures
                            .fetch_add(cached.texture_count, Ordering::Relaxed);
                    }
                    Vk3dPerfAtomics::add_ns_opt(&self.perf.bindless_heap_ns, t_heap);
                    None
                }
                HeapCacheOutcome::HitResidentOnly(resident) => {
                    self.perf.heap_res_hits.fetch_add(1, Ordering::Relaxed);
                    if let Some(ref cached) = self.cached_bindless_heap {
                        self.bindless_heap_null_slots
                            .fetch_add(cached.skipped, Ordering::Relaxed);
                        self.bindless_heap_draws.fetch_add(1, Ordering::Relaxed);
                        self.bindless_heap_textures
                            .fetch_add(cached.texture_count, Ordering::Relaxed);
                    }
                    Vk3dPerfAtomics::add_ns_opt(&self.perf.bindless_heap_ns, t_heap);
                    Some(BindlessHeapFetch {
                        textures: Vec::new(),
                        resident,
                        samplers: Vec::new(),
                        skipped: 0,
                        tic_words: Vec::new(),
                        tsc_words: Vec::new(),
                        cleared_tics: Vec::new(),
                        resident_only: true,
                        has_unmapped_tic: false,
                    })
                }
                HeapCacheOutcome::IncrementalPatch(patch) => {
                    let mut patch_textures = Vec::with_capacity(patch.changed_tics.len());
                    let mut patch_resident = patch.resident;
                    let mut patch_samplers = Vec::with_capacity(patch.changed_tscs.len());
                    let mut cleared_tics: Vec<u32> = Vec::new();
                    let mut patch_ok = true;
                    let mut patch_saw_unmapped_tic = false;
                    let tic_pool_changed = patch.new_tic_words.is_some();
                    let res_base = res_tex_ctx.out_bindings.len();
                    res_tex_ctx.any_clean_resident_hit = false;
                    let mut new_candidates: Vec<CachedHeapCandidateSlot> = Vec::new();
                    let mut new_mip_candidates: Vec<CachedHeapMipChainCandidate> = Vec::new();
                    let mut patch_decode_batch: Vec<PendingHeapTexItem> = Vec::new();
                    let mut patch_decode_raw_bytes: usize = 0;
                    let use_patch_batch = patch.changed_tics.len() >= 2;
                    let handle_patch_tex_result =
                        |slot: u32,
                         resolved: Result<Option<DecodedTexture2d>, GpuExecError>,
                         patch_textures: &mut Vec<DecodedTexture2d>,
                         cleared_tics: &mut Vec<u32>,
                         patch_saw_unmapped_tic: &mut bool| match resolved {
                            Ok(Some(tex))
                                if tex.content_id != 0
                                    && !is_uint_vk_format(tex.vk_format)
                                    && !is_sint_vk_format(tex.vk_format) =>
                            {
                                patch_textures.push(tex);
                            }
                            Ok(None) => {}
                            Err(GpuExecError::UnmappedGpuVa { .. }) => {
                                *patch_saw_unmapped_tic = true;
                                cleared_tics.push(slot);
                            }
                            Ok(Some(_)) | Err(_) => {
                                cleared_tics.push(slot);
                            }
                        };
                    for &(slot, words) in &patch.changed_tics {
                        if TicDescriptor::is_null_header(&words) {
                            cleared_tics.push(slot);
                            continue;
                        }
                        let Ok(decoded_tic) = TicDescriptor::decode(words) else {
                            cleared_tics.push(slot);
                            continue;
                        };
                        let Some(target) = heap_tic_target(&decoded_tic) else {
                            cleared_tics.push(slot);
                            continue;
                        };
                        if tic_pool_changed
                            && matches!(target, TexTarget::Color2D | TexTarget::ColorArray2D)
                            && matches!(
                                decoded_tic.texture_type,
                                TextureType::Texture2D
                                    | TextureType::Texture2DNoMipmap
                                    | TextureType::Texture2DArray
                            )
                            && decoded_tic.msaa_mode == MsaaMode::Msaa1x1
                            && decoded_tic.res_min_mip_level == 0
                            && decoded_tic.max_mip_level == 0
                            && decoded_tic.depth == 1
                            && let Some(footprint) = compute_tic_cache_footprint(&decoded_tic)
                            && let Ok(vk_format) = map_tic_format_to_vk(
                                decoded_tic.format,
                                decoded_tic.component_types,
                                decoded_tic.srgb,
                            )
                            && !tic_is_stencil_sampling(&decoded_tic)
                            && let Ok(phys_ranges) = res_tex_ctx.phys_range_cache.resolve(
                                decoded_tic.address,
                                ByteLen::new(footprint),
                                bus,
                            )
                            && !phys_ranges.is_empty()
                        {
                            let swizzle = tic_host_swizzle(&decoded_tic);
                            let view_type = match target {
                                TexTarget::Color2D => vk::ImageViewType::TYPE_2D,
                                _ => vk::ImageViewType::TYPE_2D_ARRAY,
                            };
                            new_candidates.push(CachedHeapCandidateSlot {
                                slot,
                                tic: decoded_tic,
                                footprint,
                                vk_format,
                                swizzle,
                                view_type,
                                phys_ranges,
                            });
                        }
                        if tic_pool_changed
                            && let Some(mc_cand) = try_build_heap_mip_chain_candidate(
                                slot,
                                target,
                                &decoded_tic,
                                res_tex_ctx.phys_range_cache,
                                bus,
                            )
                        {
                            new_mip_candidates.push(mc_cand);
                        }
                        if use_patch_batch {
                            let pre_resolved_phys = match try_resolve_resident_tex_binding(
                                &decoded_tic,
                                ShaderStage::Fragment,
                                slot,
                                target,
                                Maxwell3dSamplerConfig::default(),
                                true,
                                &mut res_tex_ctx,
                                bus,
                            ) {
                                Ok((true, _)) => continue,
                                Ok((false, phys)) => phys,
                                Err(GpuExecError::UnmappedGpuVa { .. }) => {
                                    patch_saw_unmapped_tic = true;
                                    cleared_tics.push(slot);
                                    continue;
                                }
                                Err(_) => {
                                    cleared_tics.push(slot);
                                    continue;
                                }
                            };
                            let overlaps_dirty_resident = if let Some(overlap_phys) =
                                tic_dirty_overlap_phys_ranges(
                                    &decoded_tic,
                                    pre_resolved_phys.as_deref(),
                                    Some(&mut res_tex_ctx),
                                    bus,
                                ) {
                                if !overlap_phys.is_empty() {
                                    let is_mismatched_transient_alias =
                                        res_tex_ctx.snapshots.iter().any(|s| {
                                            s.dirty_on_gpu
                                                && ranges_overlap(&s.key.phys_ranges, &overlap_phys)
                                                && s.key.phys_ranges.as_ref()
                                                    != overlap_phys.as_slice()
                                        });
                                    if is_mismatched_transient_alias {
                                        cleared_tics.push(slot);
                                        continue;
                                    }
                                    if let Ok(landed) = res_tex_ctx
                                        .land_handle
                                        .land_overlapping_phys_ranges(&overlap_phys, bus)
                                    {
                                        if landed > 0 {
                                            res_tex_ctx
                                                .land_handle
                                                .perf
                                                .land_tic_calls
                                                .fetch_add(1, Ordering::Relaxed);
                                        }
                                    } else {
                                        cleared_tics.push(slot);
                                        continue;
                                    }
                                }
                                true
                            } else {
                                false
                            };
                            match self.texture_cache.prepare_batch_decode(
                                &decoded_tic,
                                words,
                                bus,
                                overlaps_dirty_resident,
                            ) {
                                Ok(BatchTexPrepare::Hit(decoded)) => {
                                    let res = finalize_heap_decoded_tex(
                                        slot,
                                        target,
                                        &decoded_tic,
                                        decoded,
                                        self.config.turing_gob_swap,
                                        bus,
                                    );
                                    handle_patch_tex_result(
                                        slot,
                                        res,
                                        &mut patch_textures,
                                        &mut cleared_tics,
                                        &mut patch_saw_unmapped_tic,
                                    );
                                }
                                Ok(BatchTexPrepare::Pending(pending)) => {
                                    patch_decode_raw_bytes = patch_decode_raw_bytes
                                        .saturating_add(pending.raw_guest.len());
                                    patch_decode_batch.push(PendingHeapTexItem {
                                        slot,
                                        target,
                                        pending,
                                    });
                                    if patch_decode_batch.len() >= 64
                                        || patch_decode_raw_bytes >= 32 * 1024 * 1024
                                    {
                                        flush_heap_decode_batch(
                                            &mut patch_decode_batch,
                                            &mut patch_decode_raw_bytes,
                                            self.config.turing_gob_swap,
                                            &mut self.texture_cache,
                                            bus,
                                            |s, res| {
                                                handle_patch_tex_result(
                                                    s,
                                                    res,
                                                    &mut patch_textures,
                                                    &mut cleared_tics,
                                                    &mut patch_saw_unmapped_tic,
                                                );
                                            },
                                        );
                                    }
                                }
                                Ok(BatchTexPrepare::Uncacheable) => {
                                    let resolved = resolve_tic_texture(
                                        ShaderStage::Fragment,
                                        slot,
                                        target,
                                        false,
                                        slot,
                                        cmd.tic_pool,
                                        slot,
                                        Some(words),
                                        Maxwell3dSamplerConfig::default(),
                                        self.config.turing_gob_swap,
                                        true,
                                        bus,
                                        Some(&mut self.texture_cache),
                                        None,
                                        Some(&mut self.scratch_buffers),
                                        Some(&mut res_tex_ctx),
                                        None,
                                    );
                                    handle_patch_tex_result(
                                        slot,
                                        resolved,
                                        &mut patch_textures,
                                        &mut cleared_tics,
                                        &mut patch_saw_unmapped_tic,
                                    );
                                }
                                Err(err) => {
                                    handle_patch_tex_result(
                                        slot,
                                        Err(err),
                                        &mut patch_textures,
                                        &mut cleared_tics,
                                        &mut patch_saw_unmapped_tic,
                                    );
                                }
                            }
                            continue;
                        }
                        let resolved = resolve_tic_texture(
                            ShaderStage::Fragment,
                            slot,
                            target,
                            false,
                            slot,
                            cmd.tic_pool,
                            slot,
                            Some(words),
                            Maxwell3dSamplerConfig::default(),
                            self.config.turing_gob_swap,
                            true,
                            bus,
                            Some(&mut self.texture_cache),
                            None,
                            Some(&mut self.scratch_buffers),
                            Some(&mut res_tex_ctx),
                            None,
                        );
                        handle_patch_tex_result(
                            slot,
                            resolved,
                            &mut patch_textures,
                            &mut cleared_tics,
                            &mut patch_saw_unmapped_tic,
                        );
                    }
                    if !patch_decode_batch.is_empty() {
                        flush_heap_decode_batch(
                            &mut patch_decode_batch,
                            &mut patch_decode_raw_bytes,
                            self.config.turing_gob_swap,
                            &mut self.texture_cache,
                            bus,
                            |s, res| {
                                handle_patch_tex_result(
                                    s,
                                    res,
                                    &mut patch_textures,
                                    &mut cleared_tics,
                                    &mut patch_saw_unmapped_tic,
                                );
                            },
                        );
                    }
                    for &(slot, words) in &patch.changed_tscs {
                        if words == [0u32; 8] {
                            continue;
                        }
                        if let Some(cfg) = TscDescriptor::decode(words)
                            .ok()
                            .and_then(|tsc| build_sampler_from_tsc(&tsc).ok())
                        {
                            patch_samplers.push((slot, cfg));
                        } else {
                            patch_ok = false;
                            break;
                        }
                    }
                    let newly_bound_res: Vec<ResidentTexBinding> = res_tex_ctx
                        .out_bindings
                        .split_off(res_base)
                        .into_iter()
                        .map(|(b, _)| b)
                        .collect();
                    if patch_ok && let Some(ref mut cached) = self.cached_bindless_heap {
                        const HEAP_SLOT_BITSET_WORDS: usize =
                            (viberden_shader::BINDLESS_HEAP_TEXTURE_COUNT as usize).div_ceil(64);
                        let mut changed_slot_bits = [0u64; HEAP_SLOT_BITSET_WORDS];
                        for &(s, _) in &patch.changed_tics {
                            if let Some(w) = changed_slot_bits.get_mut((s >> 6) as usize) {
                                *w |= 1u64 << (s & 63);
                            }
                        }
                        let slot_was_changed = |s: u32| -> bool {
                            changed_slot_bits
                                .get((s >> 6) as usize)
                                .is_some_and(|w| (*w & (1u64 << (s & 63))) != 0)
                        };
                        // Remove stale resident entries for slots that were overwritten.
                        patch_resident.retain(|r| !slot_was_changed(r.slot));
                        cached.resident_slots.retain(|r| !slot_was_changed(r.slot));
                        cached.mip_chain_slots.retain(|r| !slot_was_changed(r.slot));
                        for r in &newly_bound_res {
                            let (handle, surface_key, vk_format, aspect, swizzle, copy_extent) =
                                match &r.source {
                                    ResidentTexSource::Direct {
                                        handle,
                                        surface_key,
                                        vk_format,
                                        aspect,
                                        swizzle,
                                    } => (
                                        *handle,
                                        surface_key.clone(),
                                        *vk_format,
                                        *aspect,
                                        *swizzle,
                                        None,
                                    ),
                                    ResidentTexSource::FeedbackCopy {
                                        handle,
                                        surface_key,
                                        vk_format,
                                        aspect,
                                        swizzle,
                                        copy_extent,
                                    } => (
                                        *handle,
                                        surface_key.clone(),
                                        *vk_format,
                                        *aspect,
                                        *swizzle,
                                        *copy_extent,
                                    ),
                                    ResidentTexSource::MipChainAssemble {
                                        mips,
                                        mip_levels,
                                        array_layers,
                                        cube_compatible,
                                        vk_format,
                                        aspect,
                                        swizzle,
                                    } => {
                                        cached.mip_chain_slots.push(CachedHeapMipChainSlot {
                                            slot: r.slot,
                                            mips: mips.clone(),
                                            mip_levels: *mip_levels,
                                            array_layers: *array_layers,
                                            cube_compatible: *cube_compatible,
                                            vk_format: *vk_format,
                                            aspect: *aspect,
                                            swizzle: *swizzle,
                                            view_type: r.view_type,
                                            sampler: r.sampler,
                                            dirty: false,
                                        });
                                        continue;
                                    }
                                };
                            cached.resident_slots.push(CachedHeapResidentSlot {
                                slot: r.slot,
                                handle,
                                surface_key,
                                vk_format,
                                aspect,
                                swizzle,
                                view_type: r.view_type,
                                sampler: r.sampler,
                                copy_extent,
                                crop_dirty: copy_extent.is_some(),
                            });
                        }
                        cached.refresh_has_crop_slots();
                        patch_resident.extend(newly_bound_res);
                        if tic_pool_changed {
                            for &cleared_slot in &cleared_tics {
                                for existing in &mut cached.resident_candidates {
                                    if existing.slot == cleared_slot {
                                        existing.phys_ranges = Arc::from([]);
                                    }
                                }
                                for existing in &mut cached.mip_chain_candidates {
                                    if existing.slot == cleared_slot {
                                        existing.first_slice_phys = None;
                                    }
                                }
                            }
                        }
                        for cand in new_candidates {
                            if let Some((idx, existing)) = cached
                                .resident_candidates
                                .iter_mut()
                                .enumerate()
                                .find(|(_, c)| c.slot == cand.slot)
                            {
                                *existing = cand;
                                if let Some(&(first_phys, _)) = existing.phys_ranges.first() {
                                    let list = cached
                                        .candidates_by_first_phys
                                        .entry(first_phys)
                                        .or_default();
                                    if !list.contains(&idx) {
                                        list.push(idx);
                                    }
                                }
                            } else {
                                let idx = cached.resident_candidates.len();
                                if let Some(&(first_phys, _)) = cand.phys_ranges.first() {
                                    cached
                                        .candidates_by_first_phys
                                        .entry(first_phys)
                                        .or_default()
                                        .push(idx);
                                }
                                cached.resident_candidates.push(cand);
                            }
                        }
                        for cand in new_mip_candidates {
                            if let Some((idx, existing)) = cached
                                .mip_chain_candidates
                                .iter_mut()
                                .enumerate()
                                .find(|(_, c)| c.slot == cand.slot)
                            {
                                *existing = cand;
                                if let Some(first_phys) = existing.first_slice_phys {
                                    let list = cached
                                        .mip_candidates_by_first_phys
                                        .entry(first_phys)
                                        .or_default();
                                    if !list.contains(&idx) {
                                        list.push(idx);
                                    }
                                }
                            } else {
                                let idx = cached.mip_chain_candidates.len();
                                if let Some(first_phys) = cand.first_slice_phys {
                                    cached
                                        .mip_candidates_by_first_phys
                                        .entry(first_phys)
                                        .or_default()
                                        .push(idx);
                                }
                                cached.mip_chain_candidates.push(cand);
                            }
                        }
                        for entry in &mut cached.watched_ranges {
                            if slot_was_changed(entry.0) {
                                entry.0 = u32::MAX;
                            }
                        }
                        for tex in &patch_textures {
                            if let Some(r) = tex.guest_range
                                && let Some(ep) =
                                    bus.region_write_epoch_for_gpu_range(r.gpu_va(), r.len())
                            {
                                let stamps = self
                                    .texture_cache
                                    .page_stamps_for_content_id(tex.content_id);
                                let w_idx = cached.watched_ranges.len();
                                let mut prev_reg = usize::MAX;
                                for &(page, _) in stamps.iter() {
                                    let reg_idx = usize::try_from(
                                        page.get() >> REGION_WRITE_EPOCH_PAGE_SHIFT,
                                    )
                                    .unwrap_or(usize::MAX);
                                    if reg_idx == usize::MAX || reg_idx == prev_reg {
                                        continue;
                                    }
                                    prev_reg = reg_idx;
                                    if let Some(reg_ep) = bus.physical_region_write_epoch(reg_idx) {
                                        if let Some(&pos) = cached.watched_region_map.get(&reg_idx)
                                        {
                                            if let Some(slot_entry) =
                                                cached.watched_regions.get_mut(pos)
                                            {
                                                if !slot_entry.2.contains(&w_idx) {
                                                    slot_entry.2.push(w_idx);
                                                }
                                                slot_entry.1 = reg_ep;
                                            }
                                        } else {
                                            let pos = cached.watched_regions.len();
                                            cached.watched_region_map.insert(reg_idx, pos);
                                            cached.watched_regions.push((
                                                reg_idx,
                                                reg_ep,
                                                vec![w_idx],
                                            ));
                                        }
                                    }
                                }
                                if stamps.is_empty() {
                                    cached.armed_invalidation_epoch = None;
                                }
                                cached.watched_ranges.push((
                                    tex.slot,
                                    r.gpu_va(),
                                    r.len(),
                                    ep,
                                    stamps,
                                ));
                            }
                        }
                        if let Some(tw) = patch.new_tic_words {
                            cached.tic_words = tw;
                            let tic_bytes = u64::from(
                                cmd.tic_pool
                                    .limit
                                    .saturating_add(1)
                                    .min(viberden_shader::BINDLESS_HEAP_TEXTURE_COUNT),
                            )
                            .saturating_mul(32);
                            if let Some(ep) = patch.new_tic_epoch {
                                cached.tic_epoch = ep;
                            }
                            cached.tic_page_stamps = bus
                                .arm_ro_gpu_range(cmd.tic_pool.address, ByteLen::new(tic_bytes))
                                .ok()
                                .flatten()
                                .map_or_else(|| Arc::from([]), Arc::from);
                            cached.tic_region_epochs =
                                RegionEpochs::capture(bus, &cached.tic_page_stamps);
                        }
                        if let Some(sw) = patch.new_tsc_words {
                            cached.tsc_words = sw;
                            let sampler_limit = if ctx.via_header_index {
                                cmd.tic_pool.limit
                            } else {
                                cmd.tsc_pool.limit
                            };
                            let tsc_bytes = u64::from(
                                sampler_limit
                                    .saturating_add(1)
                                    .min(viberden_shader::BINDLESS_HEAP_SAMPLER_COUNT),
                            )
                            .saturating_mul(32);
                            if let Some(ep) = patch.new_tsc_epoch {
                                cached.tsc_epoch = ep;
                            }
                            cached.tsc_page_stamps = bus
                                .arm_ro_gpu_range(cmd.tsc_pool.address, ByteLen::new(tsc_bytes))
                                .ok()
                                .flatten()
                                .map_or_else(|| Arc::from([]), Arc::from);
                            cached.tsc_region_epochs =
                                RegionEpochs::capture(bus, &cached.tsc_page_stamps);
                        }
                        cached.global_write_epoch = patch.new_global_epoch;
                        if cached.armed_invalidation_epoch.is_some()
                            && (cmd.tic_pool.address.get() == 0
                                || !cached.tic_page_stamps.is_empty())
                            && (cmd.tsc_pool.address.get() == 0
                                || !cached.tsc_page_stamps.is_empty())
                        {
                            cached.armed_invalidation_epoch = patch.new_armed_epoch;
                        } else {
                            cached.armed_invalidation_epoch = None;
                        }
                        if res_tex_ctx.any_clean_resident_hit {
                            cached.all_resident_dirty = false;
                        }
                        if patch_saw_unmapped_tic && !cached.has_unmapped_tic {
                            cached.has_unmapped_tic = true;
                            if let Some(raw_gmmu) = bus.gmmu_mapping_generation() {
                                cached.gmmu_gen = raw_gmmu;
                            }
                            cached.host_epoch = bus.host_mapping_epoch();
                        }
                        self.perf.heap_res_hits.fetch_add(1, Ordering::Relaxed);
                        self.bindless_heap_null_slots
                            .fetch_add(cached.skipped, Ordering::Relaxed);
                        self.bindless_heap_draws.fetch_add(1, Ordering::Relaxed);
                        self.bindless_heap_textures
                            .fetch_add(cached.texture_count, Ordering::Relaxed);
                        Vk3dPerfAtomics::add_ns_opt(&self.perf.bindless_heap_ns, t_heap);
                        Some(BindlessHeapFetch {
                            textures: patch_textures,
                            resident: patch_resident,
                            samplers: patch_samplers,
                            skipped: 0,
                            tic_words: Vec::new(),
                            tsc_words: Vec::new(),
                            cleared_tics,
                            resident_only: true,
                            has_unmapped_tic: patch_saw_unmapped_tic,
                        })
                    } else {
                        // Fall back to full bindless heap rebuild.
                        self.cached_bindless_heap = None;
                        self.perf.heap_misses_tic.fetch_add(1, Ordering::Relaxed);
                        if let Some(ref tx) = heap_preload_tx {
                            self.pending_async.flush_with_tx(tx)?;
                        }
                        let fetch = fetch_bindless_heap(
                            cmd.tic_pool,
                            cmd.tsc_pool,
                            ctx.via_header_index,
                            self.config.turing_gob_swap,
                            bus,
                            Some(&mut self.texture_cache),
                            Some(&mut self.scratch_buffers),
                            Some(&mut res_tex_ctx),
                            heap_preload_tx.as_ref().map(|tx| (tx, &target)),
                        )?;
                        let tex_count = u64::try_from(
                            fetch.textures.len().saturating_add(fetch.resident.len()),
                        )
                        .unwrap_or(u64::MAX);
                        self.bindless_heap_null_slots
                            .fetch_add(fetch.skipped, Ordering::Relaxed);
                        self.bindless_heap_draws.fetch_add(1, Ordering::Relaxed);
                        self.bindless_heap_textures
                            .fetch_add(tex_count, Ordering::Relaxed);
                        Vk3dPerfAtomics::add_ns_opt(&self.perf.bindless_heap_ns, t_heap);
                        Some(fetch)
                    }
                }
                HeapCacheOutcome::Miss(reason) => {
                    res_tex_ctx.any_clean_resident_hit = false;
                    match reason {
                        HeapMissReason::MirrorTopo => {
                            self.perf.heap_misses_mirror.fetch_add(1, Ordering::Relaxed);
                            self.perf.heap_mir_topo.fetch_add(1, Ordering::Relaxed);
                        }
                        HeapMissReason::MirrorClean => {
                            self.perf.heap_misses_mirror.fetch_add(1, Ordering::Relaxed);
                            self.perf.heap_mir_clean.fetch_add(1, Ordering::Relaxed);
                        }
                        HeapMissReason::TicTsc => {
                            self.perf.heap_misses_tic.fetch_add(1, Ordering::Relaxed);
                        }
                        HeapMissReason::Watch => {
                            self.perf.heap_misses_watch.fetch_add(1, Ordering::Relaxed);
                        }
                        HeapMissReason::Other => {
                            self.perf.heap_misses_other.fetch_add(1, Ordering::Relaxed);
                        }
                    }
                    let tic_bytes = u64::from(
                        cmd.tic_pool
                            .limit
                            .saturating_add(1)
                            .min(viberden_shader::BINDLESS_HEAP_TEXTURE_COUNT),
                    )
                    .saturating_mul(32);
                    let sampler_limit = if ctx.via_header_index {
                        cmd.tic_pool.limit
                    } else {
                        cmd.tsc_pool.limit
                    };
                    let tsc_bytes = u64::from(
                        sampler_limit
                            .saturating_add(1)
                            .min(viberden_shader::BINDLESS_HEAP_SAMPLER_COUNT),
                    )
                    .saturating_mul(32);
                    let (pre_inval_gmmu, pre_inval_host) = effective_mapping_epochs(bus);
                    let pre_raw_gmmu = bus.gmmu_mapping_generation();
                    let pre_raw_host = bus.host_mapping_epoch();
                    let pre_global = bus.global_write_epoch();
                    let pre_armed = bus.armed_invalidation_epoch();
                    let (pre_tic_ep, tic_page_stamps) = if cmd.tic_pool.address.get() != 0 {
                        let ep = bus.region_write_epoch_for_gpu_range(
                            cmd.tic_pool.address,
                            ByteLen::new(tic_bytes),
                        );
                        let stamps: Arc<[(PageIndex, ContentEpoch)]> = bus
                            .arm_ro_gpu_range(cmd.tic_pool.address, ByteLen::new(tic_bytes))
                            .ok()
                            .flatten()
                            .map_or_else(|| Arc::from([]), Arc::from);
                        (ep, stamps)
                    } else {
                        (Some(0), Arc::from([]))
                    };
                    let (pre_tsc_ep, tsc_page_stamps) = if cmd.tsc_pool.address.get() != 0 {
                        let ep = bus.region_write_epoch_for_gpu_range(
                            cmd.tsc_pool.address,
                            ByteLen::new(tsc_bytes),
                        );
                        let stamps: Arc<[(PageIndex, ContentEpoch)]> = bus
                            .arm_ro_gpu_range(cmd.tsc_pool.address, ByteLen::new(tsc_bytes))
                            .ok()
                            .flatten()
                            .map_or_else(|| Arc::from([]), Arc::from);
                        (ep, stamps)
                    } else {
                        (Some(0), Arc::from([]))
                    };
                    if let Some(ref tx) = heap_preload_tx {
                        self.pending_async.flush_with_tx(tx)?;
                    }
                    let fetch = fetch_bindless_heap(
                        cmd.tic_pool,
                        cmd.tsc_pool,
                        ctx.via_header_index,
                        self.config.turing_gob_swap,
                        bus,
                        Some(&mut self.texture_cache),
                        Some(&mut self.scratch_buffers),
                        Some(&mut res_tex_ctx),
                        heap_preload_tx.as_ref().map(|tx| (tx, &target)),
                    )?;
                    let tex_count =
                        u64::try_from(fetch.textures.len().saturating_add(fetch.resident.len()))
                            .unwrap_or(u64::MAX);
                    self.bindless_heap_null_slots
                        .fetch_add(fetch.skipped, Ordering::Relaxed);
                    self.bindless_heap_draws.fetch_add(1, Ordering::Relaxed);
                    self.bindless_heap_textures
                        .fetch_add(tex_count, Ordering::Relaxed);
                    let (pre_gmmu, pre_host) = if fetch.has_unmapped_tic {
                        (pre_raw_gmmu, pre_raw_host)
                    } else {
                        (pre_inval_gmmu, pre_inval_host)
                    };
                    if let (Some(gmmu_gen), Some(tic_epoch), Some(tsc_epoch)) =
                        (pre_gmmu, pre_tic_ep, pre_tsc_ep)
                    {
                        let mut seen = std::collections::HashSet::new();
                        let mut watched_ranges = Vec::new();
                        let mut all_trackable = true;
                        for tex in &fetch.textures {
                            if let Some(r) = tex.guest_range {
                                if !seen.insert((tex.slot, r.gpu_va(), r.len())) {
                                    continue;
                                }
                                if let Some(ep) =
                                    bus.region_write_epoch_for_gpu_range(r.gpu_va(), r.len())
                                {
                                    let stamps = self
                                        .texture_cache
                                        .page_stamps_for_content_id(tex.content_id);
                                    watched_ranges.push((
                                        tex.slot,
                                        r.gpu_va(),
                                        r.len(),
                                        ep,
                                        stamps,
                                    ));
                                } else {
                                    all_trackable = false;
                                    break;
                                }
                            }
                        }
                        if all_trackable {
                            let mut resident_slots: Vec<CachedHeapResidentSlot> = Vec::new();
                            let mut mip_chain_slots: Vec<CachedHeapMipChainSlot> = Vec::new();
                            for r in &fetch.resident {
                                match &r.source {
                                    ResidentTexSource::Direct {
                                        handle,
                                        surface_key,
                                        vk_format,
                                        aspect,
                                        swizzle,
                                    } => {
                                        resident_slots.push(CachedHeapResidentSlot {
                                            slot: r.slot,
                                            handle: *handle,
                                            surface_key: surface_key.clone(),
                                            vk_format: *vk_format,
                                            aspect: *aspect,
                                            swizzle: *swizzle,
                                            view_type: r.view_type,
                                            sampler: r.sampler,
                                            copy_extent: None,
                                            crop_dirty: false,
                                        });
                                    }
                                    ResidentTexSource::FeedbackCopy {
                                        handle,
                                        surface_key,
                                        vk_format,
                                        aspect,
                                        swizzle,
                                        copy_extent,
                                    } => {
                                        resident_slots.push(CachedHeapResidentSlot {
                                            slot: r.slot,
                                            handle: *handle,
                                            surface_key: surface_key.clone(),
                                            vk_format: *vk_format,
                                            aspect: *aspect,
                                            swizzle: *swizzle,
                                            view_type: r.view_type,
                                            sampler: r.sampler,
                                            copy_extent: *copy_extent,
                                            crop_dirty: copy_extent.is_some(),
                                        });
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
                                        mip_chain_slots.push(CachedHeapMipChainSlot {
                                            slot: r.slot,
                                            mips: mips.clone(),
                                            mip_levels: *mip_levels,
                                            array_layers: *array_layers,
                                            cube_compatible: *cube_compatible,
                                            vk_format: *vk_format,
                                            aspect: *aspect,
                                            swizzle: *swizzle,
                                            view_type: r.view_type,
                                            sampler: r.sampler,
                                            dirty: false,
                                        });
                                    }
                                }
                            }
                            let resident_candidates =
                                std::mem::take(&mut res_tex_ctx.out_heap_candidates);
                            let mut candidates_by_first_phys: FxHashMap<u64, Vec<usize>> =
                                FxHashMap::default();
                            for (idx, c) in resident_candidates.iter().enumerate() {
                                if let Some(&(first_phys, _)) = c.phys_ranges.first() {
                                    candidates_by_first_phys
                                        .entry(first_phys)
                                        .or_default()
                                        .push(idx);
                                }
                            }
                            let mip_chain_candidates =
                                std::mem::take(&mut res_tex_ctx.out_heap_mip_candidates);
                            let mut mip_candidates_by_first_phys: FxHashMap<u64, Vec<usize>> =
                                FxHashMap::default();
                            for (idx, c) in mip_chain_candidates.iter().enumerate() {
                                if let Some(first_phys) = c.first_slice_phys {
                                    mip_candidates_by_first_phys
                                        .entry(first_phys)
                                        .or_default()
                                        .push(idx);
                                }
                            }
                            let mut watched_regions: Vec<(usize, u64, Vec<usize>)> = Vec::new();
                            let mut watched_region_map: FxHashMap<usize, usize> =
                                FxHashMap::default();
                            let mut all_regions_trackable =
                                bus.physical_region_write_epoch(0).is_some();
                            if all_regions_trackable {
                                for (w_idx, (_, _, _, _, stamps)) in
                                    watched_ranges.iter().enumerate()
                                {
                                    if stamps.is_empty() {
                                        all_regions_trackable = false;
                                        break;
                                    }
                                    let mut prev_reg = usize::MAX;
                                    for &(page, _) in stamps.iter() {
                                        let reg_idx = usize::try_from(
                                            page.get() >> REGION_WRITE_EPOCH_PAGE_SHIFT,
                                        )
                                        .unwrap_or(usize::MAX);
                                        if reg_idx == prev_reg {
                                            continue;
                                        }
                                        prev_reg = reg_idx;
                                        let Some(reg_ep) = bus.physical_region_write_epoch(reg_idx)
                                        else {
                                            all_regions_trackable = false;
                                            break;
                                        };
                                        if let Some(&pos) = watched_region_map.get(&reg_idx) {
                                            if let Some(entry) = watched_regions.get_mut(pos)
                                                && entry.2.last().copied() != Some(w_idx)
                                                && !entry.2.contains(&w_idx)
                                            {
                                                entry.2.push(w_idx);
                                            }
                                        } else {
                                            let pos = watched_regions.len();
                                            watched_region_map.insert(reg_idx, pos);
                                            watched_regions.push((reg_idx, reg_ep, vec![w_idx]));
                                        }
                                    }
                                    if !all_regions_trackable {
                                        break;
                                    }
                                }
                            }
                            if !all_regions_trackable {
                                watched_regions.clear();
                                watched_region_map.clear();
                            }
                            let tic_region_epochs = RegionEpochs::capture(bus, &tic_page_stamps);
                            let tsc_region_epochs = RegionEpochs::capture(bus, &tsc_page_stamps);
                            let post_mirror_epoch = self.mirror_epoch.load(Ordering::Acquire);
                            let post_topology_epoch = self.topology_epoch.load(Ordering::Acquire);
                            let post_land_epoch = self.land_epoch.load(Ordering::Acquire);
                            let crop_slot_indices: Vec<usize> = resident_slots
                                .iter()
                                .enumerate()
                                .filter_map(|(idx, r): (usize, &CachedHeapResidentSlot)| {
                                    r.copy_extent.is_some().then_some(idx)
                                })
                                .collect();
                            let all_armed = (cmd.tic_pool.address.get() == 0
                                || !tic_page_stamps.is_empty())
                                && (cmd.tsc_pool.address.get() == 0 || !tsc_page_stamps.is_empty())
                                && watched_ranges
                                    .iter()
                                    .all(|(_, _, _, _, stamps)| !stamps.is_empty());
                            let armed_invalidation_epoch = all_armed.then_some(pre_armed).flatten();
                            self.cached_bindless_heap = Some(CachedBindlessHeapState {
                                header_pool: cmd.tic_pool,
                                sampler_pool: cmd.tsc_pool,
                                via_header_index: ctx.via_header_index,
                                has_unmapped_tic: fetch.has_unmapped_tic,
                                gmmu_gen,
                                host_epoch: pre_host,
                                mirror_epoch: post_mirror_epoch,
                                topology_epoch: post_topology_epoch,
                                land_epoch: post_land_epoch,
                                all_resident_dirty: !res_tex_ctx.any_clean_resident_hit,
                                skipped_stale_resident: res_tex_ctx.skipped_stale_resident,
                                tic_epoch,
                                tic_region_epochs,
                                tic_page_stamps,
                                tsc_epoch,
                                tsc_region_epochs,
                                tsc_page_stamps,
                                global_write_epoch: pre_global,
                                armed_invalidation_epoch,
                                watched_ranges,
                                watched_regions,
                                watched_region_map,
                                resident_slots,
                                mip_chain_slots,
                                crop_slot_indices,
                                resident_candidates,
                                candidates_by_first_phys,
                                mip_chain_candidates,
                                mip_candidates_by_first_phys,
                                tic_words: fetch.tic_words.clone(),
                                tsc_words: fetch.tsc_words.clone(),
                                texture_count: tex_count,
                                skipped: fetch.skipped,
                                scratch_changed_tic_bits: Box::new([0u64; HEAP_SLOT_BITSET_WORDS]),
                                scratch_resolved_slot_bits: Box::new(
                                    [0u64; HEAP_SLOT_BITSET_WORDS],
                                ),
                            });
                        } else {
                            self.cached_bindless_heap = None;
                        }
                    } else {
                        self.cached_bindless_heap = None;
                    }
                    Vk3dPerfAtomics::add_ns_opt(&self.perf.bindless_heap_ns, t_heap);
                    Some(fetch)
                }
            }
        } else {
            None
        };
        let mut resident_tex_with_norm = res_tex_ctx.out_bindings;
        let resident_tex_ranges = res_tex_ctx.out_guest_ranges;

        let active_zeta_target = cached_rt_zeta_hit
            .as_ref()
            .and_then(|(_, _, z)| *z)
            .or_else(|| zeta_key_info.as_ref().map(|(_, _, z)| *z));
        if !fetched_ssbos.ranges.is_empty() {
            let non_ssbo_ranges = &mut self.scratch_non_ssbo_ranges;
            non_ssbo_ranges.clear();
            non_ssbo_ranges.extend(storage_img_ranges.iter().map(|&(r, _)| r));
            for tex in [&vs_bank.textures, &fs_bank.textures]
                .into_iter()
                .flatten()
                .flat_map(|b| b.iter())
                .chain(normal_textures.iter())
            {
                if !tex.guest_ranges.is_empty() {
                    non_ssbo_ranges.extend(tex.guest_ranges.iter().copied());
                } else if let Some(r) = tex.guest_range {
                    non_ssbo_ranges.push(r);
                }
            }
            non_ssbo_ranges.extend(resident_tex_ranges.iter().copied());
            non_ssbo_ranges.extend(ctx.rts.iter().flatten().map(|rt| rt.range));
            if let Some(z) = active_zeta_target {
                non_ssbo_ranges.push(z.range);
            }
            trim_greedy_draw_ssbos_against_non_ssbos(&mut fetched_ssbos, non_ssbo_ranges);
        }

        if !storage_img_ranges.is_empty() {
            check_cross_class_storage_image_aliases_with_extra_tex(
                &storage_img_ranges,
                &fetched_ssbos.ranges,
                &normal_textures,
                &resident_tex_ranges,
                &ctx.rts,
                active_zeta_target,
                bus,
                &mut self.ssbo_alias_rejects,
                Some(&mut self.last_vk_error),
            )?;
        }

        let t_geom = self.perf.start_timer();
        let allow_resident_geom = self.config.residency_mode != GpuResidencyMode::Verify;
        self.geom_buffer_cache.begin_draw();
        let geom_epochs = GeomEpochSnapshot::capture(bus);
        let has_dirty_ssbos_geom = self.dirty_ssbos.count() > 0;
        let (kind, resident_ib, cached_max_index, vertex_end) = resolve_worker_draw_kind_cached(
            cmd,
            geom_epochs,
            has_dirty_ssbos_geom,
            &mut self.geom_buffer_cache,
            allow_resident_geom,
            bus,
        )?;
        let mut vertex_buffers = std::mem::take(&mut self.scratch_vertex_buffers);
        let mut resident_vbs = std::mem::take(&mut self.scratch_resident_vbs);
        fetch_draw_vertex_buffers_cached_into(
            vertex_layout_ref,
            precomputed_attr_ends,
            cmd,
            vertex_end,
            geom_epochs,
            has_dirty_ssbos_geom,
            &mut self.geom_buffer_cache,
            &mut self.ssbo_content_cache,
            Some(&self.dirty_surfaces),
            allow_resident_geom,
            bus,
            &mut vertex_buffers,
            &mut resident_vbs,
        )?;
        Vk3dPerfAtomics::add_ns_opt(&self.perf.draw_geom_ns, t_geom);

        let (mut rasterizer_state, depth_bias) = match &inputs {
            ResidentDrawInputs::Cached {
                base_rasterizer_state,
                depth_bias,
                ..
            } => (*base_rasterizer_state, *depth_bias),
            ResidentDrawInputs::Owned { .. } => resolve_draw_rasterizer_and_bias(
                cmd,
                topology,
                &ctx.rasterizer_state,
                fixed_point_size_bits,
                invert_point_coord_y,
                alpha_test,
                lower_left_frag_coord_height_bits,
            )?,
        };
        let (mut vs_unnorm, mut fs_unnorm) = if normal_textures.is_empty() {
            (vs_bank.unnorm_mask, fs_bank.unnorm_mask)
        } else {
            let (vu, fu) = compute_unnormalized_tex_masks(&normal_textures);
            (vu | vs_bank.unnorm_mask, fu | fs_bank.unnorm_mask)
        };
        let (mut vs_unsigned_tex, mut vs_signed_tex, mut fs_unsigned_tex, mut fs_signed_tex) =
            if normal_textures.is_empty() {
                (
                    vs_bank.uint_mask,
                    vs_bank.sint_mask,
                    fs_bank.uint_mask,
                    fs_bank.sint_mask,
                )
            } else {
                let (vui, vsi, fui, fsi) = compute_integer_tex_masks(&normal_textures);
                (
                    vui | vs_bank.uint_mask,
                    vsi | vs_bank.sint_mask,
                    fui | fs_bank.uint_mask,
                    fsi | fs_bank.sint_mask,
                )
            };
        for (binding, normalized_coords) in &resident_tex_with_norm {
            if binding.slot < 128 {
                let bit = 1u128 << binding.slot;
                if !*normalized_coords {
                    match binding.stage {
                        ShaderStage::Vertex => vs_unnorm |= bit,
                        ShaderStage::Fragment => fs_unnorm |= bit,
                        _ => {}
                    }
                }
                let (vk_fmt, aspect) = match &binding.source {
                    ResidentTexSource::Direct {
                        vk_format, aspect, ..
                    }
                    | ResidentTexSource::FeedbackCopy {
                        vk_format, aspect, ..
                    }
                    | ResidentTexSource::MipChainAssemble {
                        vk_format, aspect, ..
                    } => (*vk_format, *aspect),
                };
                if is_uint_vk_format(vk_fmt) || aspect == vk::ImageAspectFlags::STENCIL {
                    match binding.stage {
                        ShaderStage::Vertex => vs_unsigned_tex |= bit,
                        ShaderStage::Fragment => fs_unsigned_tex |= bit,
                        _ => {}
                    }
                } else if is_sint_vk_format(vk_fmt) {
                    match binding.stage {
                        ShaderStage::Vertex => vs_signed_tex |= bit,
                        ShaderStage::Fragment => fs_signed_tex |= bit,
                        _ => {}
                    }
                }
            }
        }
        let (vs_sb, tcs_sb, tes_sb, gs_sb, fs_sb) = if normal_textures.is_empty() {
            (
                vs_bank.sampled_buffer_mask,
                0,
                0,
                0,
                fs_bank.sampled_buffer_mask,
            )
        } else {
            let (vs, tcs, tes, gs, fs) = compute_sampled_buffer_tex_masks(&normal_textures);
            (
                vs | vs_bank.sampled_buffer_mask,
                tcs,
                tes,
                gs,
                fs | fs_bank.sampled_buffer_mask,
            )
        };
        rasterizer_state.vs_unnormalized_tex_mask = vs_unnorm;
        rasterizer_state.fs_unnormalized_tex_mask = fs_unnorm;
        rasterizer_state.vs_uint_tex_mask = vs_unsigned_tex;
        rasterizer_state.vs_sint_tex_mask = vs_signed_tex;
        rasterizer_state.fs_uint_tex_mask = fs_unsigned_tex;
        rasterizer_state.fs_sint_tex_mask = fs_signed_tex;
        rasterizer_state.vs_sampled_buffer_tex_mask = vs_sb;
        rasterizer_state.tcs_sampled_buffer_tex_mask = tcs_sb;
        rasterizer_state.tes_sampled_buffer_tex_mask = tes_sb;
        rasterizer_state.gs_sampled_buffer_tex_mask = gs_sb;
        rasterizer_state.fs_sampled_buffer_tex_mask = fs_sb;

        let t_rt_prep = self.perf.start_timer();
        let is_verify = self.config.residency_mode == GpuResidencyMode::Verify;
        let mut verify_pre_rt_pixels: Vec<Vec<u8>> = Vec::new();
        if is_verify && rt_keys.is_empty() {
            let dummy_len = usize::try_from(ctx.pixel_width)
                .ok()
                .and_then(|w| w.checked_mul(usize::try_from(ctx.height).ok()?))
                .and_then(|px| px.checked_mul(4))
                .ok_or(GpuExecError::InvalidSurface(
                    "maxwell3d_draw_without_targets",
                ))?;
            verify_pre_rt_pixels.push(vec![0u8; dummy_len]);
        }
        let use_snap_map =
            self.cached_mirror_epoch != 0 && Arc::ptr_eq(&snapshots, &self.cached_snapshots);
        let lookup_snap = |map: &FxHashMap<ResidentSurfaceKey, usize>,
                           k: &ResidentSurfaceKey|
         -> Option<&ResidentSurfaceSnapshot> {
            if use_snap_map {
                map.get(k).and_then(|&idx| snapshots.get(idx))
            } else {
                snapshots.iter().find(|s| s.key == *k)
            }
        };
        let mut resident_rts = std::mem::take(&mut self.scratch_resident_rts);
        resident_rts.clear();
        let mut all_rt_dirty_handles: Option<Vec<Option<DirtyRt>>> = (!is_verify
            && cached_rt_zeta_hit.is_none()
            && cur_gmmu_for_memo.is_some()
            && cur_mirror_for_memo != 0)
            .then(|| Vec::with_capacity(rt_keys.len()));
        let mut memo_zeta_entry: Option<(
            ResidentSurfaceKey,
            u64,
            viberden_gpu_core::Maxwell3dZetaTarget,
            ImageHandle,
        )> = None;
        let mut verify_pre_depth: Option<Vec<u8>> = None;
        let mut verify_pre_stencil: Option<Vec<u8>> = None;
        let (cached_rt_zeta, resident_zeta, memo_hit_all_dirty) =
            if let Some((cached_reqs, hit_count, _)) = cached_rt_zeta_hit {
                self.resident_rt_hits
                    .fetch_add(hit_count, Ordering::Relaxed);
                (Some(cached_reqs), None, true)
            } else {
                for opt_rt_key in &rt_keys {
                    let Some((key, footprint, rt, fmt)) = opt_rt_key else {
                        if let Some(ref mut v) = all_rt_dirty_handles {
                            v.push(None);
                        }
                        if is_verify {
                            let dummy_len = usize::try_from(ctx.pixel_width)
                                .ok()
                                .and_then(|w| w.checked_mul(usize::try_from(ctx.height).ok()?))
                                .and_then(|px| px.checked_mul(4))
                                .ok_or(GpuExecError::InvalidSurface(
                                    "maxwell3d_rt_size_overflow",
                                ))?;
                            verify_pre_rt_pixels.push(vec![0u8; dummy_len]);
                        }
                        resident_rts.push(None);
                        continue;
                    };
                    let (is_hit, is_dirty, snap_handle) = {
                        let snap = lookup_snap(&self.cached_snap_by_key, key);
                        let dirty = snap.is_some_and(|s| s.dirty_on_gpu);
                        let hit = snap.is_some_and(|s| {
                            s.dirty_on_gpu
                                || (!s.page_stamps.is_empty()
                                    && ((s.region_write_epoch.is_some()
                                        && bus.region_write_epoch_for_gpu_range(
                                            rt.address,
                                            ByteLen::new(*footprint),
                                        ) == s.region_write_epoch)
                                        || bus.validate_gpu_page_epochs_for_range(
                                            rt.address,
                                            ByteLen::new(*footprint),
                                            &s.page_stamps,
                                        )))
                        });
                        (hit, dirty, snap.and_then(|s| s.handle))
                    };
                    if is_dirty && let Some(h) = snap_handle {
                        if let Some(ref mut v) = all_rt_dirty_handles {
                            v.push(Some((key.clone(), *footprint, *rt, *fmt, h)));
                        }
                    } else {
                        all_rt_dirty_handles = None;
                    }
                    let mut page_stamps = Vec::new();
                    let initial_pixels = if is_hit {
                        self.resident_rt_hits.fetch_add(1, Ordering::Relaxed);
                        if is_verify {
                            let rb = self
                                .readback_resident_surface_for_verify(key)?
                                .map_or_else(Vec::new, |(c, _)| c);
                            verify_pre_rt_pixels.push(rb);
                        }
                        None
                    } else {
                        self.resident_rt_misses.fetch_add(1, Ordering::Relaxed);
                        if let Ok(Some(stamps)) =
                            bus.arm_ro_gpu_range(rt.address, ByteLen::new(*footprint))
                        {
                            page_stamps = stamps;
                        }
                        let px =
                            read_rt_pixels_from_bus_gob_swap(rt, self.config.turing_gob_swap, bus)?;
                        if is_verify {
                            verify_pre_rt_pixels.push(px.clone());
                        }
                        Some(px)
                    };
                    let vk_format = map_rt_format_to_vk(*fmt);
                    let region_write_epoch = if is_hit {
                        None
                    } else {
                        bus.region_write_epoch_for_gpu_range(rt.address, ByteLen::new(*footprint))
                    };
                    resident_rts.push(Some(ResidentRtAttachmentReq {
                        handle: snap_handle,
                        key: key.clone(),
                        rt_format: *fmt,
                        vk_format,
                        initial_pixels,
                        packing_meta: ResidentSurfacePackingMeta::Color {
                            rt: *rt,
                            effective_format: *fmt,
                        },
                        region_write_epoch,
                        page_stamps: Arc::from(page_stamps),
                    }));
                }

                let z_req = if let Some((ref key, footprint, zeta)) = zeta_key_info {
                    let (is_hit, is_dirty, snap_handle) = {
                        let snap = lookup_snap(&self.cached_snap_by_key, key);
                        let dirty = snap.is_some_and(|s| s.dirty_on_gpu);
                        let hit = snap.is_some_and(|s| {
                            s.dirty_on_gpu
                                || (!s.page_stamps.is_empty()
                                    && ((s.region_write_epoch.is_some()
                                        && bus.region_write_epoch_for_gpu_range(
                                            zeta.address,
                                            ByteLen::new(footprint),
                                        ) == s.region_write_epoch)
                                        || bus.validate_gpu_page_epochs_for_range(
                                            zeta.address,
                                            ByteLen::new(footprint),
                                            &s.page_stamps,
                                        )))
                        });
                        (hit, dirty, snap.and_then(|s| s.handle))
                    };
                    if is_dirty && let Some(h) = snap_handle {
                        memo_zeta_entry = Some((key.clone(), footprint, zeta, h));
                    } else {
                        all_rt_dirty_handles = None;
                    }
                    let mut page_stamps = Vec::new();
                    let (initial_depth, initial_stencil) = if is_hit {
                        self.resident_rt_hits.fetch_add(1, Ordering::Relaxed);
                        if is_verify
                            && let Some((d, s)) = self.readback_resident_surface_for_verify(key)?
                        {
                            verify_pre_depth = Some(d);
                            verify_pre_stencil = s;
                        }
                        (None, None)
                    } else {
                        self.resident_rt_misses.fetch_add(1, Ordering::Relaxed);
                        if let Ok(Some(stamps)) =
                            bus.arm_ro_gpu_range(zeta.address, ByteLen::new(footprint))
                        {
                            page_stamps = stamps;
                        }
                        let (zeta_fmt, raw_zeta, _) = read_zeta_raw_with_swizzled_gob_swap(
                            &zeta,
                            bus,
                            Some(&mut self.scratch_buffers),
                            self.config.turing_gob_swap,
                        )?;
                        let (d, s) = unpack_zeta_depth_stencil(
                            zeta_fmt,
                            &raw_zeta,
                            true,
                            zeta_fmt.has_stencil(),
                        )?;
                        self.scratch_buffers.return_zeta_linear(raw_zeta);
                        if is_verify {
                            verify_pre_depth.clone_from(&d);
                            verify_pre_stencil.clone_from(&s);
                        }
                        (d, s)
                    };
                    let region_write_epoch = if is_hit {
                        None
                    } else {
                        bus.region_write_epoch_for_gpu_range(zeta.address, ByteLen::new(footprint))
                    };
                    Some(ResidentZetaAttachmentReq {
                        handle: snap_handle,
                        key: key.clone(),
                        depth_format,
                        initial_depth,
                        initial_stencil,
                        packing_meta: ResidentSurfacePackingMeta::DepthStencil { zeta },
                        region_write_epoch,
                        page_stamps: Arc::from(page_stamps),
                    })
                } else {
                    None
                };
                if let Some(rt_entries) = all_rt_dirty_handles
                    && let Some(gmmu_gen) = cur_gmmu_for_memo
                    && cur_mirror_for_memo == self.cached_mirror_epoch
                    && ctx.rts.len() <= MAX_COLOR_ATTACHMENTS
                    && ctx.formats.len() <= MAX_COLOR_ATTACHMENTS
                    && (!need_ds || memo_zeta_entry.is_some())
                {
                    let mut rts_arr = [None; MAX_COLOR_ATTACHMENTS];
                    for (slot, &opt_rt) in rts_arr.iter_mut().zip(ctx.rts.iter()) {
                        *slot = opt_rt;
                    }
                    let mut fmts_arr = [MaxwellRtFormat::A8B8G8R8Unorm; MAX_COLOR_ATTACHMENTS];
                    for (slot, &format) in fmts_arr.iter_mut().zip(ctx.formats.iter()) {
                        *slot = format;
                    }
                    let mut memo_rts = Vec::with_capacity(rt_entries.len());
                    let mut rt_hit_count = 0u64;
                    for opt_entry in &rt_entries {
                        if let Some((key, _fp, rt, fmt, h)) = opt_entry {
                            rt_hit_count = rt_hit_count.saturating_add(1);
                            memo_rts.push(Some(ResidentRtAttachmentReq {
                                handle: Some(*h),
                                key: key.clone(),
                                rt_format: *fmt,
                                vk_format: map_rt_format_to_vk(*fmt),
                                initial_pixels: None,
                                packing_meta: ResidentSurfacePackingMeta::Color {
                                    rt: *rt,
                                    effective_format: *fmt,
                                },
                                region_write_epoch: None,
                                page_stamps: empty_page_stamps(),
                            }));
                        } else {
                            memo_rts.push(None);
                        }
                    }
                    let memo_zeta = memo_zeta_entry.as_ref().map(|(key, _fp, zeta, h)| {
                        ResidentZetaAttachmentReq {
                            handle: Some(*h),
                            key: key.clone(),
                            depth_format,
                            initial_depth: None,
                            initial_stencil: None,
                            packing_meta: ResidentSurfacePackingMeta::DepthStencil { zeta: *zeta },
                            region_write_epoch: None,
                            page_stamps: empty_page_stamps(),
                        }
                    });
                    let hit_count = rt_hit_count.saturating_add(u64::from(memo_zeta.is_some()));
                    let cached_reqs = Arc::new(CachedRtZetaReqs {
                        rts: memo_rts,
                        zeta: memo_zeta,
                    });
                    self.rt_zeta_memo.insert(
                        0,
                        RtZetaMemo {
                            rts: rts_arr,
                            rt_len: ctx.rts.len(),
                            formats: fmts_arr,
                            fmt_len: ctx.formats.len(),
                            zeta: if need_ds { cmd.zeta } else { None },
                            depth_format: if need_ds { Some(depth_format) } else { None },
                            zeta_writes,
                            gmmu_gen,
                            host_epoch: cur_host_for_memo,
                            topology_epoch: cur_topology_for_memo,
                            land_epoch: cur_land_for_memo,
                            cached_reqs,
                            hit_count,
                            active_write_ranges: if zeta_writes
                                || rt_keys.iter().any(Option::is_some)
                            {
                                let mut r = Vec::new();
                                for (k, ..) in rt_keys.iter().flatten() {
                                    r.extend_from_slice(&k.phys_ranges);
                                }
                                if zeta_writes && let Some((ref zk, ..)) = zeta_key_info {
                                    r.extend_from_slice(&zk.phys_ranges);
                                }
                                r
                            } else {
                                Vec::new()
                            },
                        },
                    );
                    if self.rt_zeta_memo.len() > 16 {
                        self.rt_zeta_memo.truncate(16);
                    }
                }
                (None, z_req, false)
            };

        let xfb_buffers: Vec<XfbBufferTarget> = xfb_targets
            .iter()
            .map(|&(slot, _, size_bytes)| XfbBufferTarget { slot, size_bytes })
            .collect();
        let verify_req = if is_verify {
            let ResidentDrawInputs::Owned {
                blend_states: ref v_blends,
                vs: (ref v_vs_key, ref v_vs_tr, ref v_vs_bc, _),
                fs: (ref v_fs_key, ref v_fs_tr, ref v_fs_bc, _),
                opt_stages: ref v_opt_stages,
                vertex_layout: ref v_vlayout,
            } = inputs
            else {
                return Err(GpuExecError::InvalidSurface(
                    "maxwell3d_verify_cached_preamble",
                ));
            };
            let (v_tcs_bc, v_tes_bc, v_gs_bc) = v_opt_stages
                .as_ref()
                .map_or((None, None, None), OptionalDrawStages::bytecodes);
            let synth_res_textures =
                self.synthesize_verify_resident_textures(&resident_tex_with_norm)?;
            if let Some(mut extra_tex) = synth_res_textures {
                let mut verify_textures = normal_textures.clone();
                verify_textures.append(&mut extra_tex);
                Some(Box::new(WorkerDrawReq {
                    heap: None,
                    target,
                    initial_rt_pixels: verify_pre_rt_pixels,
                    initial_depth_d32: verify_pre_depth,
                    initial_stencil_u8: verify_pre_stencil,
                    readback_depth: resident_zeta.is_some() && depth_state.write_enable,
                    readback_stencil: resident_zeta.is_some() && ctx.stencil_state.enable,
                    readback_rt_bufs: (0..usize::from(target.format_len))
                        .map(|_| Vec::new())
                        .collect(),
                    readback_depth_buf: None,
                    readback_stencil_buf: None,
                    vs_bytecode: Arc::clone(v_vs_bc),
                    vs_pretranslated: v_vs_key.as_ref().map(|k| (*k, Arc::clone(v_vs_tr))),
                    tcs_bytecode: v_tcs_bc,
                    tes_bytecode: v_tes_bc,
                    gs_bytecode: v_gs_bc,
                    fs_bytecode: Arc::clone(v_fs_bc),
                    fs_pretranslated: v_fs_key.as_ref().map(|k| (*k, Arc::clone(v_fs_tr))),
                    topology,
                    vertex_layout: v_vlayout.clone(),
                    vertex_buffers: vertex_buffers.clone(),
                    cbufs: cbufs.iter().map(|(s, b, d)| (*s, *b, d.to_vec())).collect(),
                    ssbos: fetched_ssbos.slices.clone(),
                    shared_ssbo_groups: fetched_ssbos.shared_groups.clone(),
                    storage_images: storage_images.clone(),
                    textures_2d: verify_textures,
                    viewport,
                    scissor,
                    depth_state,
                    stencil_state: ctx.stencil_state,
                    blend_states: v_blends.clone(),
                    blend_constants: cmd.blend_color_bits.map(f32::from_bits),
                    depth_bias,
                    rasterizer_state,
                    instance_count: cmd.instance_count,
                    first_instance: cmd.base_instance,
                    instance_id_offset: cmd.draw_instance_offset,
                    xfb_config: xfb_config.clone(),
                    xfb_buffers: xfb_buffers.clone(),
                    kind: kind.clone(),
                }))
            } else {
                self.rt_verify_skipped.fetch_add(1, Ordering::Relaxed);
                None
            }
        } else {
            None
        };

        let mut resident_textures = std::mem::take(&mut self.scratch_resident_textures);
        resident_textures.clear();
        resident_textures.extend(resident_tex_with_norm.drain(..).map(|(b, _)| b));
        self.scratch_res_tex_bindings = resident_tex_with_norm;
        self.scratch_res_tex_ranges = resident_tex_ranges;

        let mut worker_ssbos = std::mem::take(&mut self.scratch_worker_ssbos);
        worker_ssbos.clear();
        worker_ssbos.extend(fetched_ssbos.slices.drain(..).map(|(stage, binding, sb)| {
            let slice = if sb.content_id != 0 {
                WorkerSsboSlice::Resident {
                    content_id: sb.content_id,
                    offset: sb.offset as u64,
                    len: sb.len(),
                }
            } else {
                WorkerSsboSlice::Inline(sb)
            };
            (stage, binding, slice)
        }));
        let mut ssbo_updates = self.ssbo_content_cache.take_pending_updates();
        ssbo_updates.extend(self.geom_buffer_cache.take_pending_updates());
        let writable_rsi_phys: Vec<Arc<[(u64, u64)]>> = if resident_storage_images.is_empty() {
            Vec::new()
        } else {
            resident_storage_images
                .iter()
                .filter(|r| r.writable)
                .map(|r| Arc::clone(&r.key.phys_ranges))
                .collect()
        };
        let all_simgs_already_dirty = resident_storage_images.is_empty()
            || resident_storage_images
                .iter()
                .filter(|r| r.writable)
                .all(|r| {
                    lookup_snap(&self.cached_snap_by_key, &r.key).is_some_and(|s| s.dirty_on_gpu)
                });
        let mut uploaded_draw_textures: Vec<(u64, TexTarget, bool)> = Vec::new();
        for t in &normal_textures {
            if t.content_id != 0 && !t.is_texel_buffer && !t.pixels.is_empty() {
                uploaded_draw_textures.push((t.content_id, t.target, false));
            }
        }
        if let Some(ref h) = heap_fetch {
            for t in &h.textures {
                if t.content_id != 0 && !t.pixels.is_empty() {
                    uploaded_draw_textures.push((t.content_id, t.target, true));
                }
            }
        }
        let evict_texture_content_ids = self.texture_cache.take_pending_evictions();
        let recycled_req = if let Some(req) = self.local_draw_req_pool.pop() {
            Some(req)
        } else if let Ok(mut g) = self.draw_req_pool.lock() {
            let take = g.len().min(DRAW_REQ_BATCH_XFER);
            if take > 0 {
                let start = g.len().saturating_sub(take);
                self.local_draw_req_pool.extend(g.drain(start..));
            }
            self.local_draw_req_pool.pop()
        } else {
            None
        };
        let has_any_resident_write = cached_rt_zeta
            .as_ref()
            .is_some_and(|c| c.rts.iter().any(Option::is_some) || c.zeta.is_some())
            || rt_keys.iter().any(Option::is_some)
            || zeta_key_info.is_some()
            || !writable_rsi_phys.is_empty();
        let req = if let Some(mut req) = recycled_req {
            req.target = target;
            req.heap = heap_fetch;
            req.cached_rt_zeta = cached_rt_zeta;
            std::mem::swap(&mut req.rts, &mut resident_rts);
            self.scratch_resident_rts = resident_rts;
            req.zeta = resident_zeta;
            std::mem::swap(&mut req.resident_textures, &mut resident_textures);
            self.scratch_resident_textures = resident_textures;
            req.normal_tex_banks = [vs_bank.textures, fs_bank.textures];
            std::mem::swap(&mut req.normal_textures, &mut normal_textures);
            self.scratch_normal_textures = normal_textures;
            req.evict_texture_content_ids = evict_texture_content_ids;
            match inputs {
                ResidentDrawInputs::Cached { payload, .. } => {
                    req.cached_preamble = Some(payload);
                    req.tcs_bytecode = None;
                    req.tes_bytecode = None;
                    req.gs_bytecode = None;
                }
                ResidentDrawInputs::Owned {
                    mut blend_states,
                    vs: (vs_key, vs_tr, vs_bytecode, vs_digest),
                    fs: (fs_key, fs_tr, fs_bytecode, fs_digest),
                    opt_stages,
                    mut vertex_layout,
                } => {
                    let (tcs_bc, tes_bc, gs_bc) = opt_stages
                        .as_ref()
                        .map_or((None, None, None), OptionalDrawStages::bytecodes);
                    req.cached_preamble = None;
                    req.vs_bytecode = vs_bytecode;
                    req.tcs_bytecode = tcs_bc;
                    req.tes_bytecode = tes_bc;
                    req.gs_bytecode = gs_bc;
                    req.fs_bytecode = fs_bytecode;
                    req.vs_digest = vs_digest;
                    req.fs_digest = fs_digest;
                    req.vs_pretranslated = vs_key.map(|k| (k, vs_tr));
                    req.fs_pretranslated = fs_key.map(|k| (k, fs_tr));
                    std::mem::swap(&mut req.vertex_layout, &mut vertex_layout);
                    self.scratch_vertex_layout = vertex_layout;
                    std::mem::swap(&mut req.blend_states, &mut blend_states);
                    self.scratch_blend_states = blend_states;
                }
            }
            req.topology = topology;
            std::mem::swap(&mut req.vertex_buffers, &mut vertex_buffers);
            self.scratch_vertex_buffers = vertex_buffers;
            std::mem::swap(&mut req.resident_vbs, &mut resident_vbs);
            self.scratch_resident_vbs = resident_vbs;
            req.resident_ib = resident_ib;
            req.cached_max_index = cached_max_index;
            std::mem::swap(&mut req.cbufs, &mut cbufs);
            self.scratch_cbufs = cbufs;
            let mut cbuf_ids = std::mem::take(&mut self.scratch_cbuf_ids);
            std::mem::swap(&mut req.cbuf_ids, &mut cbuf_ids);
            self.scratch_cbuf_ids = cbuf_ids;
            let mut resident_ubos = std::mem::take(&mut self.scratch_resident_ubos);
            std::mem::swap(&mut req.resident_ubos, &mut resident_ubos);
            self.scratch_resident_ubos = resident_ubos;
            std::mem::swap(&mut req.ssbos, &mut worker_ssbos);
            self.scratch_worker_ssbos = worker_ssbos;
            req.ssbo_updates = ssbo_updates;
            req.shared_ssbo_groups = std::mem::take(&mut fetched_ssbos.shared_groups);
            req.storage_images = storage_images;
            req.resident_storage_images = resident_storage_images;
            req.viewport = viewport;
            req.scissor = scissor;
            req.depth_state = depth_state;
            req.stencil_state = ctx.stencil_state;
            req.blend_constants = cmd.blend_color_bits.map(f32::from_bits);
            req.depth_bias = depth_bias;
            req.rasterizer_state = rasterizer_state;
            req.instance_count = cmd.instance_count;
            req.first_instance = cmd.base_instance;
            req.instance_id_offset = cmd.draw_instance_offset;
            req.xfb_config = xfb_config;
            req.xfb_buffers = xfb_buffers;
            req.kind = kind;
            req
        } else {
            let (
                cached_preamble,
                vs_bytecode,
                tcs_bytecode,
                tes_bytecode,
                gs_bytecode,
                fs_bytecode,
                vs_digest,
                fs_digest,
                vs_pretranslated,
                fs_pretranslated,
                vertex_layout,
                blend_states,
            ) = match inputs {
                ResidentDrawInputs::Cached { payload, .. } => (
                    Some(payload),
                    empty_bytes_arc(),
                    None,
                    None,
                    None,
                    empty_bytes_arc(),
                    None,
                    None,
                    None,
                    None,
                    Maxwell3dVertexLayout::default(),
                    Vec::new(),
                ),
                ResidentDrawInputs::Owned {
                    blend_states,
                    vs: (vs_key, vs_tr, vs_bytecode, vs_digest),
                    fs: (fs_key, fs_tr, fs_bytecode, fs_digest),
                    opt_stages,
                    vertex_layout,
                } => {
                    let (tcs_bc, tes_bc, gs_bc) = opt_stages
                        .as_ref()
                        .map_or((None, None, None), OptionalDrawStages::bytecodes);
                    (
                        None,
                        vs_bytecode,
                        tcs_bc,
                        tes_bc,
                        gs_bc,
                        fs_bytecode,
                        vs_digest,
                        fs_digest,
                        vs_key.map(|k| (k, vs_tr)),
                        fs_key.map(|k| (k, fs_tr)),
                        vertex_layout,
                        blend_states,
                    )
                }
            };
            Box::new(WorkerResidentDrawReq {
                heap: heap_fetch,
                target,
                cached_preamble,
                cached_rt_zeta,
                rts: resident_rts,
                zeta: resident_zeta,
                resident_textures,
                normal_tex_banks: [vs_bank.textures, fs_bank.textures],
                normal_textures,
                evict_texture_content_ids,
                vs_bytecode,
                tcs_bytecode,
                tes_bytecode,
                gs_bytecode,
                fs_bytecode,
                vs_digest,
                fs_digest,
                vs_pretranslated,
                fs_pretranslated,
                topology,
                vertex_layout,
                vertex_buffers,
                resident_vbs,
                resident_ib,
                cached_max_index,
                cbufs,
                cbuf_ids: std::mem::take(&mut self.scratch_cbuf_ids),
                resident_ubos: std::mem::take(&mut self.scratch_resident_ubos),
                ssbos: worker_ssbos,
                ssbo_updates,
                shared_ssbo_groups: std::mem::take(&mut fetched_ssbos.shared_groups),
                storage_images,
                resident_storage_images,
                viewport,
                scissor,
                depth_state,
                stencil_state: ctx.stencil_state,
                blend_states,
                blend_constants: cmd.blend_color_bits.map(f32::from_bits),
                depth_bias,
                rasterizer_state,
                instance_count: cmd.instance_count,
                first_instance: cmd.base_instance,
                instance_id_offset: cmd.draw_instance_offset,
                xfb_config,
                xfb_buffers,
                kind,
            })
        };

        let all_rts_already_dirty = memo_hit_all_dirty
            || rt_keys.iter().flatten().all(|(k, ..)| {
                lookup_snap(&self.cached_snap_by_key, k).is_some_and(|s| s.dirty_on_gpu)
            });
        let zeta_already_dirty = memo_hit_all_dirty
            || zeta_key_info.as_ref().is_none_or(|(zk, ..)| {
                lookup_snap(&self.cached_snap_by_key, zk).is_some_and(|s| s.dirty_on_gpu)
            });
        self.scratch_active_write_ranges = active_write_ranges;
        if has_any_resident_write && let Some(ref mut heap) = self.cached_bindless_heap {
            heap.mark_crop_dirty_for_ranges(&self.scratch_active_write_ranges);
            for phys in &writable_rsi_phys {
                heap.mark_crop_dirty_for_ranges(phys);
            }
        }
        Vk3dPerfAtomics::add_ns_opt(&self.perf.draw_rt_ns, t_rt_prep);
        if !is_verify
            && fetched_ssbos.writebacks.is_empty()
            && storage_img_writebacks.is_empty()
            && xfb_targets.is_empty()
            && all_rts_already_dirty
            && zeta_already_dirty
            && all_simgs_already_dirty
        {
            self.scratch_rt_keys = rt_keys;
            self.recycle_fetched_ssbos(fetched_ssbos);
            let t_send = self.perf.start_timer();
            // Send `req` (carrying drained SSBO/geom updates and texture evictions) before
            // surfacing any prior async worker error so Puller/Worker resident caches never desync.
            self.send_async_worker_msg(WorkerMsg::ResidentDrawAsync { req })?;
            Vk3dPerfAtomics::add_ns_opt(&self.perf.draw_send_ns, t_send);
            for (cid, tgt, is_heap) in uploaded_draw_textures {
                self.texture_cache.mark_uploaded(cid, tgt);
                if is_heap {
                    self.texture_cache.pin_content_id(cid);
                }
            }
            if has_any_resident_write {
                self.resident_write_seq = self.resident_write_seq.wrapping_add(1);
            }
            Vk3dPerfAtomics::add_ns_opt(&self.perf.draw_ns, t_rdraw);
            self.check_async_error()?;
            return Ok(());
        }
        let (reply_tx, reply_rx) = mpsc::sync_channel(1);
        let send_res = self.ensure_worker_flushed()?.send(WorkerMsg::ResidentDraw {
            req,
            force_flush: is_verify,
            reply: reply_tx,
        });
        if send_res.is_err() {
            self.last_vk_error = Some(String::from("vk_worker_disconnected"));
            return Err(GpuExecError::InvalidSurface("vk_worker_disconnected"));
        }
        let t_rdraw_w = self.perf.start_timer();
        let out = self.finish_worker_reply(reply_rx.recv());
        let out = match out {
            Ok(v) => v,
            Err(err) => {
                self.cached_bindless_heap = None;
                return Err(err);
            }
        };
        for (cid, tgt, is_heap) in uploaded_draw_textures {
            self.texture_cache.mark_uploaded(cid, tgt);
            if is_heap {
                self.texture_cache.pin_content_id(cid);
            }
        }
        if has_any_resident_write {
            self.resident_write_seq = self.resident_write_seq.wrapping_add(1);
        }
        Vk3dPerfAtomics::add_ns_opt(&self.perf.worker_wait_ns, t_rdraw_w);
        Vk3dPerfAtomics::add_ns_opt(&self.perf.draw_ns, t_rdraw);
        let t_post = self.perf.start_timer();

        let work_seq = self.next_work_seq();
        for ((img_id, _, newly_dirty), (key, _, _, _)) in
            out.rt_ids().iter().zip(rt_keys.iter().flatten())
        {
            if *newly_dirty {
                bus.mark_gpu_image_producer_ranges(*img_id, &key.phys_ranges, work_seq)?;
            }
        }
        if let (Some((img_id, _, true)), Some((z_key, _, _))) =
            (out.zeta_id, zeta_key_info.as_ref())
        {
            bus.mark_gpu_image_producer_ranges(img_id, &z_key.phys_ranges, work_seq)?;
        }
        for ((img_id, _, newly_dirty), phys) in
            out.storage_img_ids.iter().zip(writable_rsi_phys.iter())
        {
            if *newly_dirty {
                bus.mark_gpu_image_producer_ranges(*img_id, phys, work_seq)?;
            }
        }

        for (binding, bytes) in out.ssbo_readbacks {
            if let Some(entry) = fetched_ssbos
                .writebacks
                .iter()
                .find(|e| e.binding == binding)
            {
                let logical = bytes
                    .get(entry.sub_offset..)
                    .ok_or(GpuExecError::InvalidSurface("maxwell3d_ssbo_writeback_oob"))?;
                for_each_changed_byte_span(&entry.upload_logical, logical, |span| {
                    let range = span_to_gpu_range(entry.guest_va, &span)?;
                    let slice = logical
                        .get(span)
                        .ok_or(GpuExecError::InvalidSurface("maxwell3d_ssbo_writeback_oob"))?;
                    bus.write_gpu(range.gpu_va(), slice)
                })?;
            }
        }
        write_storage_image_readbacks_to_bus_gob_swap(
            &storage_img_writebacks,
            &out.storage_image_readbacks,
            self.config.turing_gob_swap,
            bus,
        )?;
        for (slot, bytes) in out.xfb_readbacks {
            if let Some(&(_, dst_va, _)) = xfb_targets.iter().find(|&&(s, ..)| s == slot)
                && !bytes.is_empty()
            {
                bus.write_gpu(dst_va, &bytes)?;
            }
        }
        Vk3dPerfAtomics::add_ns_opt(&self.perf.draw_post_ns, t_post);

        if let Some(v_req) = verify_req {
            let (v_tx, v_rx) = mpsc::sync_channel(1);
            if self
                .ensure_worker_flushed()?
                .send(WorkerMsg::Draw {
                    req: v_req,
                    reply: v_tx,
                })
                .is_ok()
            {
                let (exact_rts, exact_depth_opt, exact_stencil_opt, _, _, _) =
                    self.finish_worker_reply(v_rx.recv())?;
                for (opt_key, exact_px) in rt_keys.iter().zip(exact_rts.iter()) {
                    if let Some((key, _, _, _)) = opt_key
                        && let Some((res_px, _)) = self.readback_resident_surface_for_verify(key)?
                        && res_px != *exact_px
                    {
                        self.rt_verify_mismatches.fetch_add(1, Ordering::Relaxed);
                    }
                }
                if let Some((ref z_key, _, _)) = zeta_key_info
                    && zeta_writes
                    && let Some((res_depth, res_stencil)) =
                        self.readback_resident_surface_for_verify(z_key)?
                {
                    if let Some(exact_d) = exact_depth_opt
                        && res_depth != exact_d
                    {
                        self.rt_verify_mismatches.fetch_add(1, Ordering::Relaxed);
                    }
                    if let Some(exact_s) = exact_stencil_opt
                        && res_stencil.as_ref() != Some(&exact_s)
                    {
                        self.rt_verify_mismatches.fetch_add(1, Ordering::Relaxed);
                    }
                }
            }
        }

        self.scratch_rt_keys = rt_keys;
        self.recycle_fetched_ssbos(fetched_ssbos);
        Ok(())
    }

    fn synthesize_verify_resident_textures(
        &mut self,
        resident_tex_with_norm: &[(ResidentTexBinding, bool)],
    ) -> Result<Option<Vec<DecodedTexture2d>>, GpuExecError> {
        let mut out = Vec::with_capacity(resident_tex_with_norm.len());
        for (rtex, normalized_coords) in resident_tex_with_norm {
            let (surface_key, vk_format, aspect, swizzle) = match &rtex.source {
                ResidentTexSource::Direct {
                    surface_key,
                    vk_format,
                    aspect,
                    swizzle,
                    ..
                }
                | ResidentTexSource::FeedbackCopy {
                    surface_key,
                    vk_format,
                    aspect,
                    swizzle,
                    ..
                } => (surface_key, *vk_format, *aspect, *swizzle),
                ResidentTexSource::MipChainAssemble { .. } => return Ok(None),
            };
            let (eff_vk_fmt, eff_aspect) = if surface_key.is_depth_stencil {
                if aspect == vk::ImageAspectFlags::DEPTH
                    && matches!(
                        vk_format,
                        vk::Format::D32_SFLOAT | vk::Format::D32_SFLOAT_S8_UINT
                    )
                {
                    (vk::Format::D32_SFLOAT, vk::ImageAspectFlags::DEPTH)
                } else {
                    return Ok(None);
                }
            } else if !is_bc_vk_format(vk_format) && aspect == vk::ImageAspectFlags::COLOR {
                (vk_format, aspect)
            } else {
                return Ok(None);
            };
            let Some((primary_bytes, _)) =
                self.readback_resident_surface_for_verify(surface_key)?
            else {
                return Ok(None);
            };
            out.push(DecodedTexture2d {
                stage: rtex.stage,
                slot: rtex.slot,
                width: surface_key.width,
                height: surface_key.height,
                depth: 1,
                array_layers: 1,
                mip_levels: 1,
                target: TexTarget::Color2D,
                format: PixelFormat::Rgba8Unorm,
                vk_format: eff_vk_fmt,
                is_bc: false,
                is_texel_buffer: false,
                aspect: eff_aspect,
                swizzle,
                mip_regions: Arc::from([Maxwell3dMipCopyRegion {
                    mip_level: 0,
                    buffer_offset: 0,
                    buffer_row_length: 0,
                    buffer_image_height: 0,
                    width: surface_key.width,
                    height: surface_key.height,
                    depth: 1,
                }]),
                normalized_coords: *normalized_coords,
                guest_range: None,
                guest_ranges: Arc::from([]),
                content_id: 0,
                pixels: Arc::from(primary_bytes),
                astc_gpu_block_dims: None,
                sampler: rtex.sampler,
            });
        }
        Ok(Some(out))
    }
}

fn build_rt_resident_key(
    rt: &Maxwell3dRenderTarget,
    format: MaxwellRtFormat,
    phys_cache: &mut PhysRangeCache,
    bus: &dyn GpuMemoryBus,
) -> Result<(ResidentSurfaceKey, u64), GpuExecError> {
    let (pixel_width, _) = rt_pixel_width_and_format(rt)?;
    let bpp = format.bytes_per_pixel();
    let row_bytes = pixel_width
        .checked_mul(bpp)
        .ok_or(GpuExecError::InvalidSurface("maxwell3d_rt_size_overflow"))?;
    let footprint = match rt.layout {
        Maxwell3dSurfaceLayout::Linear => u64::from(rt.width)
            .checked_mul(u64::from(rt.height))
            .ok_or(GpuExecError::InvalidSurface("maxwell3d_rt_size_overflow"))?,
        Maxwell3dSurfaceLayout::BlockLinear {
            block_height_log2,
            block_depth_log2,
        } => block_linear_footprint_bytes(
            row_bytes,
            rt.height,
            1,
            block_height_log2,
            block_depth_log2,
        )?
        .get(),
    };
    let phys_ranges = phys_cache.resolve(rt.address, ByteLen::new(footprint), bus)?;
    let vk_format = map_rt_format_to_vk(format);
    Ok((
        ResidentSurfaceKey {
            phys_ranges,
            width: pixel_width,
            height: rt.height,
            depth: 1,
            is_3d: false,
            array_layers: 1,
            bpp_bytes: bpp,
            layout: ResidentSurfaceLayout::from_guest(rt.layout, rt.width),
            sample_count: Maxwell3dSampleCount::S1,
            is_depth_stencil: false,
            canonical_format: canonical_resident_color_format(vk_format),
            zeta_guest_format: None,
        },
        footprint,
    ))
}

fn build_zeta_resident_key(
    zeta: &viberden_gpu_core::Maxwell3dZetaTarget,
    depth_vk_format: vk::Format,
    phys_cache: &mut PhysRangeCache,
    bus: &dyn GpuMemoryBus,
) -> Result<(ResidentSurfaceKey, u64), GpuExecError> {
    let (zfmt, row_bytes, total_usize) = validate_zeta_surface(zeta)?;
    let bpp = zfmt.bytes_per_pixel();
    let footprint = match zeta.layout {
        Maxwell3dSurfaceLayout::Linear => u64::try_from(total_usize)
            .map_err(|_| GpuExecError::InvalidSurface("maxwell3d_zeta_size_overflow"))?,
        Maxwell3dSurfaceLayout::BlockLinear {
            block_height_log2,
            block_depth_log2,
        } => block_linear_footprint_bytes(
            row_bytes,
            zeta.height,
            1,
            block_height_log2,
            block_depth_log2,
        )?
        .get(),
    };
    let phys_ranges = phys_cache.resolve(zeta.address, ByteLen::new(footprint), bus)?;
    Ok((
        ResidentSurfaceKey {
            phys_ranges,
            width: zeta.width,
            height: zeta.height,
            depth: 1,
            is_3d: false,
            array_layers: 1,
            bpp_bytes: bpp,
            layout: ResidentSurfaceLayout::from_guest(zeta.layout, row_bytes),
            sample_count: Maxwell3dSampleCount::S1,
            is_depth_stencil: true,
            canonical_format: depth_vk_format,
            zeta_guest_format: Some(zeta.format),
        },
        footprint,
    ))
}

fn build_fermi2d_resident_key(
    surf: &Fermi2dSurface,
    vk_format: vk::Format,
    bpp: u32,
    phys_cache: &mut PhysRangeCache,
    bus: &dyn GpuMemoryBus,
) -> Result<(ResidentSurfaceKey, u64), GpuExecError> {
    let row_bytes = surf
        .width
        .checked_mul(bpp)
        .ok_or(GpuExecError::InvalidSurface("fermi2d_size_overflow"))?;
    let footprint = match surf.layout {
        Fermi2dSurfaceLayout::Linear { pitch } => u64::from(pitch)
            .checked_mul(u64::from(surf.height))
            .ok_or(GpuExecError::InvalidSurface("fermi2d_size_overflow"))?,
        Fermi2dSurfaceLayout::BlockLinear {
            block_height_log2,
            block_depth_log2,
        } => block_linear_footprint_bytes(
            row_bytes,
            surf.height,
            1,
            block_height_log2,
            block_depth_log2,
        )?
        .get(),
    };
    let phys_ranges = phys_cache.resolve(surf.address, ByteLen::new(footprint), bus)?;
    Ok((
        ResidentSurfaceKey {
            phys_ranges,
            width: surf.width,
            height: surf.height,
            depth: 1,
            is_3d: false,
            array_layers: 1,
            bpp_bytes: bpp,
            layout: ResidentSurfaceLayout::from_fermi2d_layout(surf.layout),
            sample_count: Maxwell3dSampleCount::S1,
            is_depth_stencil: false,
            canonical_format: canonical_resident_color_format(vk_format),
            zeta_guest_format: None,
        },
        footprint,
    ))
}

impl VkMaxwell3dSink {
    fn recycle_missed_preamble(&mut self, mut cached: Box<LastDrawPreambleCache>) {
        cached.ctx.rts.clear();
        if cached.ctx.rts.capacity() > self.scratch_ctx_rts.capacity() {
            std::mem::swap(&mut self.scratch_ctx_rts, &mut cached.ctx.rts);
        }
        cached.ctx.formats.clear();
        if cached.ctx.formats.capacity() > self.scratch_ctx_formats.capacity() {
            std::mem::swap(&mut self.scratch_ctx_formats, &mut cached.ctx.formats);
        }
        if let Some(mut arc) = cached.payload.take()
            && self.local_preamble_arc_pool.len() < MAX_RECYCLED_PREAMBLE_ARCS
            && let Some(p) = Arc::get_mut(&mut arc)
        {
            p.vs_key = None;
            p.fs_key = None;
            p.vs_bytecode = empty_bytes_arc();
            p.fs_bytecode = empty_bytes_arc();
            p.vertex_layout.streams.clear();
            p.vertex_layout.attributes.clear();
            p.blend_states.clear();
            self.local_preamble_arc_pool.push(arc);
        }
        if self.recycled_preamble_box.is_none() {
            self.recycled_preamble_box = Some(cached);
        }
    }

    fn take_recycled_preamble_arc(&mut self) -> Option<Arc<CachedDrawPreamblePayload>> {
        if let Some(arc) = self.local_preamble_arc_pool.pop() {
            return Some(arc);
        }
        if let Ok(mut guard) = self.preamble_arc_pool.try_lock()
            && !guard.is_empty()
        {
            self.local_preamble_arc_pool.extend(guard.drain(..));
        }
        self.local_preamble_arc_pool.pop()
    }
}

fn slice_rt_for_clear_layer(
    rt: &Maxwell3dRenderTarget,
    layer: u16,
) -> Result<Option<Maxwell3dRenderTarget>, GpuExecError> {
    if layer >= rt.depth.max(1) {
        return Ok(None);
    }
    let (pixel_width, format) = rt_pixel_width_and_format(rt)?;
    let row_bytes = pixel_width
        .checked_mul(format.bytes_per_pixel())
        .ok_or(GpuExecError::InvalidSurface("maxwell3d_rt_size_overflow"))?;
    let slice_footprint = match rt.layout {
        Maxwell3dSurfaceLayout::Linear => u64::from(rt.width)
            .checked_mul(u64::from(rt.height))
            .ok_or(GpuExecError::InvalidSurface("maxwell3d_rt_size_overflow"))?,
        Maxwell3dSurfaceLayout::BlockLinear {
            block_height_log2,
            block_depth_log2,
        } => block_linear_footprint_bytes(
            row_bytes,
            rt.height,
            1,
            block_height_log2,
            block_depth_log2,
        )?
        .get(),
    };
    let stride = if rt.layer_stride > 0 {
        u64::from(rt.layer_stride)
    } else {
        slice_footprint
    };
    let slice_va = u64::from(layer)
        .checked_mul(stride)
        .and_then(|off| rt.address.get().checked_add(off))
        .ok_or(GpuExecError::InvalidSurface("maxwell3d_rt_size_overflow"))?;
    let slice_addr = GpuVAddr::new(slice_va);
    let range =
        viberden_gpu_core::GpuVAddrRange::new(slice_addr, ByteLen::new(slice_footprint.max(1)))
            .map_err(|_| GpuExecError::InvalidSurface("maxwell3d_rt_size_overflow"))?;
    Ok(Some(Maxwell3dRenderTarget {
        address: slice_addr,
        depth: 1,
        layer_stride: 0,
        is_volume: false,
        range,
        ..*rt
    }))
}

fn slice_zeta_for_clear_layer(
    zeta: &viberden_gpu_core::Maxwell3dZetaTarget,
    layer: u16,
) -> Result<Option<viberden_gpu_core::Maxwell3dZetaTarget>, GpuExecError> {
    if layer >= zeta.depth.max(1) {
        return Ok(None);
    }
    let (_zfmt, row_bytes, total_usize) = validate_zeta_surface(zeta)?;
    let slice_footprint = match zeta.layout {
        Maxwell3dSurfaceLayout::Linear => u64::try_from(total_usize)
            .map_err(|_| GpuExecError::InvalidSurface("maxwell3d_zeta_size_overflow"))?,
        Maxwell3dSurfaceLayout::BlockLinear {
            block_height_log2,
            block_depth_log2,
        } => block_linear_footprint_bytes(
            row_bytes,
            zeta.height,
            1,
            block_height_log2,
            block_depth_log2,
        )?
        .get(),
    };
    let stride = if zeta.layer_stride > 0 {
        u64::from(zeta.layer_stride)
    } else {
        slice_footprint
    };
    let slice_va = u64::from(layer)
        .checked_mul(stride)
        .and_then(|off| zeta.address.get().checked_add(off))
        .ok_or(GpuExecError::InvalidSurface("maxwell3d_zeta_size_overflow"))?;
    let slice_addr = GpuVAddr::new(slice_va);
    let range =
        viberden_gpu_core::GpuVAddrRange::new(slice_addr, ByteLen::new(slice_footprint.max(1)))
            .map_err(|_| GpuExecError::InvalidSurface("maxwell3d_zeta_size_overflow"))?;
    Ok(Some(viberden_gpu_core::Maxwell3dZetaTarget {
        address: slice_addr,
        depth: 1,
        layer_stride: 0,
        is_volume: false,
        range,
        ..*zeta
    }))
}

impl Maxwell3dDrawSink for VkMaxwell3dSink {
    fn clear(
        &mut self,
        cmd: &Maxwell3dClearSnapshot,
        bus: &mut dyn GpuMemoryBus,
    ) -> Result<(), GpuExecError> {
        self.step_rdc_capture();
        if usize::from(cmd.rt_index) >= MAX_COLOR_ATTACHMENTS {
            return Err(GpuExecError::UnsupportedOp {
                op: "maxwell3d_clear_unsupported_mode",
            });
        }
        let mut cmd = clear_without_missing_aspects(cmd)?;
        let req_mask = clear_color_mask(&cmd);
        let any_color = req_mask != 0;
        let any_ds = cmd.clear_z || cmd.clear_s;
        if !any_color && !any_ds {
            return Ok(());
        }
        let color_is_volume = any_color
            && cmd.rt.is_some_and(|rt| {
                rt.is_volume
                    && rt.depth > 1
                    && matches!(
                        rt.layout,
                        Maxwell3dSurfaceLayout::BlockLinear {
                            block_depth_log2, ..
                        } if block_depth_log2 > 0
                    )
            });
        let ds_is_volume = any_ds
            && cmd.zeta.is_some_and(|z| {
                z.is_volume
                    && z.depth > 1
                    && matches!(
                        z.layout,
                        Maxwell3dSurfaceLayout::BlockLinear {
                            block_depth_log2, ..
                        } if block_depth_log2 > 0
                    )
            });
        if color_is_volume || ds_is_volume {
            if any_color && cmd.rt.is_some_and(|rt| cmd.layer >= rt.depth.max(1)) {
                cmd.clear_r = false;
                cmd.clear_g = false;
                cmd.clear_b = false;
                cmd.clear_a = false;
            }
            if any_ds && cmd.zeta.is_some_and(|z| cmd.layer >= z.depth.max(1)) {
                cmd.clear_z = false;
                cmd.clear_s = false;
            }
            if clear_color_mask(&cmd) == 0 && !cmd.clear_z && !cmd.clear_s {
                return Ok(());
            }
            if self.config.residency_mode != GpuResidencyMode::Exact {
                let mut phys = Vec::new();
                if clear_color_mask(&cmd) != 0
                    && let Some(rt) = cmd.rt
                {
                    let r =
                        self.phys_range_cache
                            .resolve(rt.range.gpu_va(), rt.range.len(), bus)?;
                    phys.extend_from_slice(&r);
                }
                if (cmd.clear_z || cmd.clear_s)
                    && let Some(z) = cmd.zeta
                {
                    let r = self
                        .phys_range_cache
                        .resolve(z.range.gpu_va(), z.range.len(), bus)?;
                    phys.extend_from_slice(&r);
                }
                if !phys.is_empty() {
                    let _ = self
                        .land_handle()
                        .land_overlapping_phys_ranges(&phys, bus)?;
                }
            }
            return self.exact_clear_slice(&cmd, u32::from(cmd.layer), bus);
        }
        if cmd.layer != 0 {
            if any_color {
                let rt = cmd
                    .rt
                    .ok_or(GpuExecError::InvalidSurface("maxwell3d_clear_missing_rt"))?;
                if let Some(sliced_rt) = slice_rt_for_clear_layer(&rt, cmd.layer)? {
                    cmd.rt = Some(sliced_rt);
                } else {
                    cmd.clear_r = false;
                    cmd.clear_g = false;
                    cmd.clear_b = false;
                    cmd.clear_a = false;
                }
            }
            if any_ds {
                let zeta = cmd
                    .zeta
                    .ok_or(GpuExecError::InvalidSurface("maxwell3d_missing_zeta"))?;
                if let Some(sliced_zeta) = slice_zeta_for_clear_layer(&zeta, cmd.layer)? {
                    cmd.zeta = Some(sliced_zeta);
                } else {
                    cmd.clear_z = false;
                    cmd.clear_s = false;
                }
            }
            cmd.layer = 0;
            if clear_color_mask(&cmd) == 0 && !cmd.clear_z && !cmd.clear_s {
                return Ok(());
            }
        }
        if self.config.residency_mode != GpuResidencyMode::Exact {
            return self.resident_clear(&cmd, bus);
        }
        self.exact_clear(&cmd, bus)
    }

    fn barrier(&mut self, _method: u16) -> Result<(), GpuExecError> {
        if self.use_general_resident_layout() && self.worker.is_some() {
            self.send_async_worker_msg(WorkerMsg::GraphicsBarrier)?;
        }
        Ok(())
    }

    fn draw(
        &mut self,
        cmd: &Maxwell3dDrawSnapshot,
        bus: &mut dyn GpuMemoryBus,
    ) -> Result<(), GpuExecError> {
        self.draw_with_state_epoch(cmd, 0, bus)
    }

    #[expect(
        clippy::too_many_lines,
        reason = "orchestrates full Maxwell 3D draw validation, shader cache, resource fetch, and worker submit"
    )]
    #[expect(
        clippy::similar_names,
        reason = "stage prefixes vs, tcs, tes, gs and fs are the names used across the backend"
    )]
    fn draw_with_state_epoch(
        &mut self,
        cmd: &Maxwell3dDrawSnapshot,
        state_epoch: u64,
        bus: &mut dyn GpuMemoryBus,
    ) -> Result<(), GpuExecError> {
        let t_draw_entry = self.perf.start_timer();
        self.step_rdc_capture();
        let device_local_bytes = self.device_local_bytes.load(Ordering::Acquire);
        if device_local_bytes != self.last_device_local_bytes {
            self.last_device_local_bytes = device_local_bytes;
            self.texture_cache
                .set_device_local_bytes(device_local_bytes);
            self.ssbo_content_cache.budget =
                CacheBudget::ssbos_from_device_local(device_local_bytes);
            self.geom_buffer_cache.budget = CacheBudget::geom_from_device_local(device_local_bytes);
        }
        if !self.device_caps_synced {
            self.try_pull_cached_device_caps();
        }
        let has_opt_stages = cmd.has_optional_shader_stages();
        let has_xfb = cmd.transform_feedback.is_some();
        if !has_opt_stages
            && !has_xfb
            && state_epoch != 0
            && self.config.residency_mode == GpuResidencyMode::Resident
            && let Some(mut cached) = self.last_draw_preamble.take()
        {
            let cur_demote = self.demote_supported.load(Ordering::Acquire);
            let cur_dual_src_sup = self.dual_src_blend_supported.load(Ordering::Acquire);
            let (cur_gmmu, cur_host) = effective_mapping_epochs(bus);
            let hit = cur_gmmu == Some(cached.gmmu_gen)
                && cur_host == cached.host_epoch
                && cached.state_epoch == state_epoch
                && cached.is_ampere == cmd.is_ampere_shader
                && cached.device_caps_synced == self.device_caps_synced
                && cached.demote == cur_demote
                && cached.dual_src_supported == cur_dual_src_sup;
            let mem_ok = if hit {
                let cur_global = bus.global_write_epoch();
                let cur_armed = bus.armed_invalidation_epoch();
                let shaders_armed =
                    cached.armed_invalidation_epoch.is_some() || cur_armed.is_none();
                if !shaders_armed {
                    false
                } else if (cached.global_write_epoch.is_some()
                    && cached.global_write_epoch == cur_global)
                    || (cached.armed_invalidation_epoch.is_some()
                        && cur_armed == cached.armed_invalidation_epoch)
                    || (!cached.vs_region_epochs.is_empty()
                        && cached.vs_region_epochs.is_valid(bus)
                        && (!cached.fs_enabled
                            || (!cached.fs_region_epochs.is_empty()
                                && cached.fs_region_epochs.is_valid(bus))))
                {
                    true
                } else {
                    let vs_ok = bus.region_write_epoch_for_gpu_range(
                        GpuVAddr::new(cached.vs_va),
                        ByteLen::new(cached.vs_len),
                    ) == Some(cached.vs_region_epoch);
                    let fs_ok = !cached.fs_enabled
                        || bus.region_write_epoch_for_gpu_range(
                            GpuVAddr::new(cached.fs_va),
                            ByteLen::new(cached.fs_len),
                        ) == Some(cached.fs_region_epoch);
                    if vs_ok && fs_ok {
                        cached.global_write_epoch = cur_global;
                        true
                    } else {
                        false
                    }
                }
            } else {
                false
            };
            if mem_ok && let Some(payload_arc) = cached.payload.as_ref().map(Arc::clone) {
                if cmd.instance_count == 0 {
                    self.last_draw_preamble = Some(cached);
                    return Err(GpuExecError::InvalidSurface("maxwell3d_zero_instances"));
                }
                let topology = match map_maxwell_topology(cmd.topology) {
                    Ok(t) => t,
                    Err(e) => {
                        self.last_draw_preamble = Some(cached);
                        return Err(e);
                    }
                };
                if topology != cached.last_topology
                    || (cmd.primitive_restart.enable && is_emulated_topology(cmd.topology))
                {
                    let fp = resolve_fixed_point_size_bits(
                        topology,
                        cmd,
                        &payload_arc.vs_tr.resources.output_attrs,
                    );
                    match resolve_draw_rasterizer_and_bias(
                        cmd,
                        topology,
                        &cached.ctx.rasterizer_state,
                        fp,
                        cached.invert_point_coord_y,
                        cached.alpha_test,
                        cached.lower_left_frag_coord_height_bits,
                    ) {
                        Ok((rs, db)) => {
                            cached.last_topology = topology;
                            cached.fixed_point_size_bits = fp;
                            cached.base_rasterizer_state = rs;
                            cached.depth_bias = db;
                        }
                        Err(e) => {
                            self.last_draw_preamble = Some(cached);
                            return Err(e);
                        }
                    }
                }
                self.perf.shader_tr_hits.fetch_add(2, Ordering::Relaxed);
                let t_cbuf = self.perf.start_timer();
                self.ssbo_content_cache.sync_landed_ssbos(bus);
                let mut cbufs = std::mem::take(&mut self.scratch_cbufs);
                let mut cbuf_ids = std::mem::take(&mut self.scratch_cbuf_ids);
                let mut resident_ubos = std::mem::take(&mut self.scratch_resident_ubos);
                let cbuf_res = fetch_all_draw_cbufs_cached(
                    &payload_arc.vs_tr,
                    &payload_arc.fs_tr,
                    None,
                    cmd,
                    bus,
                    &mut self.cbuf_read_cache,
                    Some((
                        &mut self.ssbo_content_cache,
                        &self.dirty_surfaces,
                        &mut resident_ubos,
                    )),
                    &self.zero_cbuf_bindings,
                    &mut cbufs,
                    &mut cbuf_ids,
                );
                self.scratch_cbuf_ids = cbuf_ids;
                self.scratch_resident_ubos = resident_ubos;
                Vk3dPerfAtomics::add_ns_opt(&self.perf.draw_cbuf_ns, t_cbuf);
                if let Err(e) = cbuf_res {
                    self.scratch_cbufs = cbufs;
                    self.last_draw_preamble = Some(cached);
                    return Err(e);
                }
                let fetched_ssbos = match self.fetch_draw_ssbos_recorded(
                    &payload_arc.vs_tr.resources.ssbos,
                    &payload_arc.fs_tr.resources.ssbos,
                    None,
                    &cbufs,
                    cmd.native_root_tables.as_deref(),
                    bus,
                ) {
                    Ok(s) => s,
                    Err(e) => {
                        self.scratch_cbufs = cbufs;
                        self.last_draw_preamble = Some(cached);
                        return Err(e);
                    }
                };
                record_ssbo_bind_range_cap_hit(
                    fetched_ssbos.any_cap_hit,
                    &mut self.ssbo_bind_range_cap_hits,
                    &mut self.ssbo_cap_logs,
                );
                let ext_si_formats = self
                    .storage_image_extended_formats_supported
                    .load(Ordering::Acquire);
                Vk3dPerfAtomics::add_ns_opt(&self.perf.draw_pre_ns, t_draw_entry);
                let res = self.resident_draw(
                    cmd,
                    &cached.ctx,
                    topology,
                    cached.viewport,
                    cached.scissor,
                    cached.depth_state,
                    ResidentDrawInputs::Cached {
                        payload: payload_arc,
                        base_rasterizer_state: cached.base_rasterizer_state,
                        depth_bias: cached.depth_bias,
                    },
                    cached.lower_left_frag_coord_height_bits,
                    cached.fixed_point_size_bits,
                    cached.invert_point_coord_y,
                    cached.alpha_test,
                    cbufs,
                    fetched_ssbos,
                    ext_si_formats,
                    None,
                    &[],
                    bus,
                );
                self.last_draw_preamble = Some(cached);
                return res;
            }
            self.recycle_missed_preamble(cached);
        }
        let mut ctx = validate_draw_preconditions_into(
            cmd,
            bus,
            std::mem::take(&mut self.scratch_ctx_rts),
            std::mem::take(&mut self.scratch_ctx_formats),
            Some((&mut self.rt_alias_valid_cache, &mut self.phys_range_cache)),
        )?;

        let topology = map_maxwell_topology(cmd.topology)?;
        let (xfb_config, xfb_targets) = decode_maxwell_transform_feedback(cmd, topology)?;
        let viewport = resolve_draw_viewport(cmd, ctx.pixel_width, ctx.height)?;
        let scissor = map_draw_scissor(
            cmd.scissor,
            cmd.window_origin,
            cmd.surface_clip,
            ctx.pixel_width,
            ctx.height,
        )?;
        let depth_state = map_draw_depth_state(cmd.depth_state)?;
        let mut blend_states = std::mem::take(&mut self.scratch_blend_states);
        blend_states.clear();
        if ctx.rts.is_empty() {
            blend_states.push(BlendState {
                color_write_mask: 0,
                ..BlendState::default()
            });
        } else {
            map_draw_blend_states_into(cmd, ctx.rts.len(), &mut blend_states)?;
            for (opt_rt, blend) in ctx.rts.iter().zip(blend_states.iter_mut()) {
                if opt_rt.is_none() {
                    *blend = BlendState {
                        color_write_mask: 0,
                        ..BlendState::default()
                    };
                }
            }
        }

        let t_sh = self.perf.start_timer();
        let invert_point_coord_y = !cmd.point_sprite_origin_top;
        let alpha_test = map_draw_alpha_test(cmd.alpha_test)?;
        let wants_dual_src = blend_states
            .iter()
            .copied()
            .any(crate::maxwell_3d::blend_state_uses_dual_source);
        if !self.device_caps_synced {
            self.try_pull_cached_device_caps();
        }
        if xfb_config.is_some() && !self.device_caps_synced {
            let target_key = ActiveSessionKey::from_slice(
                ctx.pixel_width,
                ctx.height,
                &ctx.formats,
                None,
                Maxwell3dSampleCount::S1,
            );
            self.sync_device_caps(&target_key)?;
        }
        let y_negate = cmd.window_origin.mode == Maxwell3dWindowOriginMode::LowerLeft;
        let cur_demote = self.demote_supported.load(Ordering::Acquire);
        let cur_dual_src_sup = self.dual_src_blend_supported.load(Ordering::Acquire);
        let (cur_sh_gmmu, cur_sh_host) = effective_mapping_epochs(bus);
        let cur_sh_global = bus.global_write_epoch();
        let cur_sh_armed = bus.armed_invalidation_epoch();
        let vertex_input_types = build_vertex_input_types_from_attribs(&cmd.vertex_attribs);
        let sh_pair_key = {
            use std::hash::{Hash, Hasher};
            let mut h = crate::resident_surfaces::FxHasher::default();
            ctx.formats.hash(&mut h);
            vertex_input_types.hash(&mut h);
            cmd.viewport_swizzle_raw.hash(&mut h);
            cmd.depth_mode_minus_one_to_one.hash(&mut h);
            y_negate.hash(&mut h);
            invert_point_coord_y.hash(&mut h);
            alpha_test.hash(&mut h);
            cmd.mandated_early_z.hash(&mut h);
            cmd.user_clip_enable.hash(&mut h);
            wants_dual_src.hash(&mut h);
            ctx.via_header_index.hash(&mut h);
            cmd.is_ampere_shader.hash(&mut h);
            xfb_config.hash(&mut h);
            (
                cmd.vertex_program.gpu_va.get(),
                if cmd.fragment_program.enabled {
                    cmd.fragment_program.gpu_va.get()
                } else {
                    0
                },
                h.finish(),
            )
        };
        let sh_mru_hit = if !has_opt_stages
            && let Some(gmmu_gen) = cur_sh_gmmu
            && let Some(m) = self.draw_shaders_cache.get_mut(&sh_pair_key)
            && m.vs_va == cmd.vertex_program.gpu_va.get()
            && m.fs_enabled == cmd.fragment_program.enabled
            && (!m.fs_enabled || m.fs_va == cmd.fragment_program.gpu_va.get())
            && m.is_ampere == cmd.is_ampere_shader
            && m.gmmu_gen == gmmu_gen
            && m.host_epoch == cur_sh_host
            && usize::from(m.fmt_len) == ctx.formats.len()
            && m.formats.get(..usize::from(m.fmt_len)) == Some(ctx.formats.as_slice())
            && m.viewport_swizzle_raw == cmd.viewport_swizzle_raw
            && m.depth_mode_minus_one_to_one == cmd.depth_mode_minus_one_to_one
            && m.y_negate == y_negate
            && m.invert_point_coord_y == invert_point_coord_y
            && m.alpha_test == alpha_test
            && m.mandated_early_z == cmd.mandated_early_z
            && m.user_clip_enable == cmd.user_clip_enable
            && m.wants_dual_src == wants_dual_src
            && m.linked_tsc == ctx.via_header_index
            && m.demote == cur_demote
            && m.dual_src_supported == cur_dual_src_sup
            && m.device_caps_synced == self.device_caps_synced
            && m.vertex_input_types == vertex_input_types
            && m.xfb_config == xfb_config
        {
            let shaders_armed = m.armed_invalidation_epoch.is_some() || cur_sh_armed.is_none();
            let mem_ok = if !shaders_armed {
                false
            } else if (m.global_write_epoch.is_some() && m.global_write_epoch == cur_sh_global)
                || (m.armed_invalidation_epoch.is_some()
                    && cur_sh_armed == m.armed_invalidation_epoch)
            {
                true
            } else if !m.vs_region_epochs.is_empty()
                && m.vs_region_epochs.is_valid(bus)
                && (!m.fs_enabled
                    || (!m.fs_region_epochs.is_empty() && m.fs_region_epochs.is_valid(bus)))
            {
                m.global_write_epoch = cur_sh_global;
                if m.armed_invalidation_epoch.is_some() {
                    m.armed_invalidation_epoch = cur_sh_armed;
                }
                true
            } else {
                let vs_ok = bus.region_write_epoch_for_gpu_range(
                    GpuVAddr::new(m.vs_va),
                    ByteLen::new(m.vs_len),
                ) == Some(m.vs_region_epoch);
                let fs_ok = !m.fs_enabled
                    || bus.region_write_epoch_for_gpu_range(
                        GpuVAddr::new(m.fs_va),
                        ByteLen::new(m.fs_len),
                    ) == Some(m.fs_region_epoch);
                if vs_ok && fs_ok {
                    m.global_write_epoch = cur_sh_global;
                    if m.armed_invalidation_epoch.is_some() {
                        m.armed_invalidation_epoch = cur_sh_armed;
                    }
                    true
                } else {
                    false
                }
            };
            if mem_ok {
                self.perf.shader_tr_hits.fetch_add(2, Ordering::Relaxed);
                Some((m.vs.clone(), m.fs.clone()))
            } else {
                None
            }
        } else {
            None
        };
        let ((vs_key, vs_tr, vs_bytecode, vs_digest), (fs_key, fs_tr, fs_bytecode, fs_digest)) =
            if let Some(hit) = sh_mru_hit {
                hit
            } else {
                let (vs_bc, vs_d, fs_bc, fs_d) = {
                    let (vs, vs_d) = self.shader_bytecode_cache.fetch_graphics_with_jump_tables(
                        cmd.vertex_program.gpu_va,
                        ShaderStage::Vertex,
                        cmd.is_ampere_shader,
                        &cmd.const_buffers[0],
                        cmd.native_root_tables.as_deref(),
                        &self.dirty_ssbos,
                        bus,
                    )?;
                    let (fs, fs_d) = if cmd.fragment_program.enabled {
                        self.shader_bytecode_cache.fetch_graphics_with_jump_tables(
                            cmd.fragment_program.gpu_va,
                            ShaderStage::Fragment,
                            cmd.is_ampere_shader,
                            &cmd.const_buffers[4],
                            cmd.native_root_tables.as_deref(),
                            &self.dirty_ssbos,
                            bus,
                        )?
                    } else if cmd.is_ampere_shader {
                        static EMPTY_AMPERE_FS: std::sync::OnceLock<(
                            Arc<[u8]>,
                            Option<ShaderBytecodeDigest>,
                        )> = std::sync::OnceLock::new();
                        let (arc, dig) = EMPTY_AMPERE_FS.get_or_init(|| {
                            let raw = empty_ampere_fragment_shader();
                            let d = MaxwellHeader::parse(&raw).ok().and_then(|h| {
                                raw.get(MAXWELL_HEADER_BYTES..)
                                    .map(|c| ShaderBytecodeDigest::compute(c, h.stage, &h.raw))
                            });
                            (Arc::from(raw), d)
                        });
                        (Arc::clone(arc), *dig)
                    } else {
                        static EMPTY_MAXWELL_FS: std::sync::OnceLock<(
                            Arc<[u8]>,
                            Option<ShaderBytecodeDigest>,
                        )> = std::sync::OnceLock::new();
                        let (arc, dig) = EMPTY_MAXWELL_FS.get_or_init(|| {
                            let raw = empty_fragment_shader();
                            let d = MaxwellHeader::parse(&raw).ok().and_then(|h| {
                                raw.get(MAXWELL_HEADER_BYTES..)
                                    .map(|c| ShaderBytecodeDigest::compute(c, h.stage, &h.raw))
                            });
                            (Arc::from(raw), d)
                        });
                        (Arc::clone(arc), *dig)
                    };
                    (vs, vs_d, fs, fs_d)
                };
                let translated = self.translate_draw_shaders(
                    cmd,
                    &ctx,
                    &vs_bc,
                    vs_d,
                    &fs_bc,
                    fs_d,
                    alpha_test,
                    wants_dual_src,
                    xfb_config.as_ref(),
                )?;
                if !has_opt_stages
                    && let Some(gmmu_gen) = cur_sh_gmmu
                    && ctx.formats.len() <= MAX_COLOR_ATTACHMENTS
                    && let Ok(fmt_len) = u8::try_from(ctx.formats.len())
                    && let Some((vs_len, vs_reg_ep, false)) =
                        self.shader_bytecode_cache.cached_meta(
                            cmd.vertex_program.gpu_va,
                            ShaderStage::Vertex,
                            cmd.is_ampere_shader,
                        )
                {
                    let fs_meta_ok = if cmd.fragment_program.enabled {
                        match self.shader_bytecode_cache.cached_meta(
                            cmd.fragment_program.gpu_va,
                            ShaderStage::Fragment,
                            cmd.is_ampere_shader,
                        ) {
                            Some((fl, fep, false)) => Some((fl, fep)),
                            _ => None,
                        }
                    } else {
                        Some((0, 0))
                    };
                    if let Some((fs_len, fs_reg_ep)) = fs_meta_ok {
                        let vs_stamps = bus
                            .arm_ro_gpu_range(cmd.vertex_program.gpu_va, ByteLen::new(vs_len))
                            .ok()
                            .flatten()
                            .unwrap_or_default();
                        let fs_stamps = if cmd.fragment_program.enabled && fs_len > 0 {
                            bus.arm_ro_gpu_range(cmd.fragment_program.gpu_va, ByteLen::new(fs_len))
                                .ok()
                                .flatten()
                                .unwrap_or_default()
                        } else {
                            Vec::new()
                        };
                        let vs_region_epochs = RegionEpochs::capture(bus, &vs_stamps);
                        let fs_region_epochs = RegionEpochs::capture(bus, &fs_stamps);
                        let all_sh_armed = !vs_stamps.is_empty()
                            && (!cmd.fragment_program.enabled
                                || fs_len == 0
                                || !fs_stamps.is_empty());
                        let armed_invalidation_epoch =
                            all_sh_armed.then_some(cur_sh_armed).flatten();
                        let mut formats = [MaxwellRtFormat::A8B8G8R8Unorm; MAX_COLOR_ATTACHMENTS];
                        for (dst, &src) in formats.iter_mut().zip(ctx.formats.iter()) {
                            *dst = src;
                        }
                        if self.draw_shaders_cache.len() >= 512
                            && !self.draw_shaders_cache.contains_key(&sh_pair_key)
                        {
                            self.draw_shaders_cache.clear();
                        }
                        self.draw_shaders_cache.insert(
                            sh_pair_key,
                            LastDrawShadersCache {
                                vs_va: cmd.vertex_program.gpu_va.get(),
                                vs_len,
                                vs_region_epoch: vs_reg_ep,
                                vs_region_epochs,
                                fs_enabled: cmd.fragment_program.enabled,
                                fs_va: cmd.fragment_program.gpu_va.get(),
                                fs_len,
                                fs_region_epoch: fs_reg_ep,
                                fs_region_epochs,
                                armed_invalidation_epoch,
                                is_ampere: cmd.is_ampere_shader,
                                gmmu_gen,
                                host_epoch: cur_sh_host,
                                global_write_epoch: cur_sh_global,
                                formats,
                                fmt_len,
                                viewport_swizzle_raw: cmd.viewport_swizzle_raw,
                                depth_mode_minus_one_to_one: cmd.depth_mode_minus_one_to_one,
                                y_negate,
                                invert_point_coord_y,
                                alpha_test,
                                mandated_early_z: cmd.mandated_early_z,
                                user_clip_enable: cmd.user_clip_enable,
                                wants_dual_src,
                                linked_tsc: ctx.via_header_index,
                                demote: self.demote_supported.load(Ordering::Acquire),
                                dual_src_supported: self
                                    .dual_src_blend_supported
                                    .load(Ordering::Acquire),
                                device_caps_synced: self.device_caps_synced,
                                vertex_input_types,
                                xfb_config: xfb_config.clone(),
                                vs: translated.0.clone(),
                                fs: translated.1.clone(),
                            },
                        );
                    }
                }
                translated
            };
        let opt_stages = if has_opt_stages {
            Some(self.fetch_and_translate_optional_draw_stages(
                cmd,
                &ctx,
                topology,
                xfb_config.as_ref(),
                bus,
            )?)
        } else {
            None
        };
        Vk3dPerfAtomics::add_ns_opt(&self.perf.draw_sh_ns, t_sh);
        // On Maxwell hardware, an RT slot whose fragment shader emits no color output
        // (`SPH.omap.target[slot] == 0`) or whose `color_write_mask == 0` (or when rasterizer
        // discard is active) is never modified by the ROP (matching Vibeden's
        // `fragment_store_mask`). Zero its Vulkan blend mask (avoiding undefined writes) and
        // unbind it as `VK_NULL_HANDLE` whenever safe for pipeline output-type matching so
        // untouched RTs neither dirty resident VRAM nor falsely alias storage images/textures.
        if !ctx.rts.is_empty() {
            let mut fs_color_mask = 0u8;
            for attr in &fs_tr.resources.output_attrs {
                if let viberden_shader::ir::AttrId::ColorTarget(slot, _) = *attr
                    && slot < 8
                {
                    fs_color_mask |= 1u8 << slot;
                }
            }
            for (slot, opt_rt) in ctx.rts.iter_mut().enumerate() {
                if opt_rt.is_none() {
                    continue;
                }
                let fs_writes = slot < 8 && (fs_color_mask & (1u8 << slot)) != 0;
                let blend_writes = blend_states
                    .get(slot)
                    .is_some_and(|b| (b.color_write_mask & 0x0F) != 0);
                if !fs_writes || !cmd.rasterize_enable {
                    *opt_rt = None;
                    if let Some(blend) = blend_states.get_mut(slot) {
                        *blend = BlendState {
                            color_write_mask: 0,
                            ..BlendState::default()
                        };
                    }
                } else if !blend_writes {
                    let is_float_output = ctx.formats.get(slot).is_some_and(|&f| {
                        crate::maxwell_3d::color_output_type_for_rt(f)
                            == viberden_shader::ColorOutputType::Float
                    });
                    if is_float_output {
                        *opt_rt = None;
                    }
                }
            }
        }
        let mut vertex_layout = std::mem::take(&mut self.scratch_vertex_layout);
        map_maxwell_vertex_layout_for_inputs_into(
            &cmd.vertex_streams,
            &cmd.vertex_attribs,
            Some(&vs_tr.resources.input_attrs),
            &mut vertex_layout,
        )?;
        let lower_left_frag_coord_height_bits = resolve_lower_left_frag_coord_height_bits(
            cmd,
            ctx.height,
            &fs_tr.resources.input_attrs,
        )?;
        let last_geo_outputs = opt_stages
            .as_ref()
            .and_then(|o| o.gs.as_ref().or(o.tes.as_ref()))
            .map_or(vs_tr.resources.output_attrs.as_slice(), |(_, tr)| {
                tr.resources.output_attrs.as_slice()
            });
        let fixed_point_size_bits = resolve_fixed_point_size_bits(topology, cmd, last_geo_outputs);

        let t_cbuf = self.perf.start_timer();
        let allow_res_ubos = self.config.residency_mode == GpuResidencyMode::Resident;
        if allow_res_ubos {
            self.ssbo_content_cache.sync_landed_ssbos(bus);
        }
        let mut cbufs = std::mem::take(&mut self.scratch_cbufs);
        let mut cbuf_ids = std::mem::take(&mut self.scratch_cbuf_ids);
        let mut resident_ubos = std::mem::take(&mut self.scratch_resident_ubos);
        resident_ubos.clear();
        let cbuf_res = fetch_all_draw_cbufs_cached(
            &vs_tr,
            &fs_tr,
            opt_stages.as_ref(),
            cmd,
            bus,
            &mut self.cbuf_read_cache,
            allow_res_ubos.then_some((
                &mut self.ssbo_content_cache,
                &self.dirty_surfaces,
                &mut resident_ubos,
            )),
            &self.zero_cbuf_bindings,
            &mut cbufs,
            &mut cbuf_ids,
        );
        self.scratch_cbuf_ids = cbuf_ids;
        self.scratch_resident_ubos = resident_ubos;
        Vk3dPerfAtomics::add_ns_opt(&self.perf.draw_cbuf_ns, t_cbuf);
        cbuf_res?;
        let mut fetched_ssbos = self.fetch_draw_ssbos_recorded(
            &vs_tr.resources.ssbos,
            &fs_tr.resources.ssbos,
            opt_stages.as_ref(),
            &cbufs,
            cmd.native_root_tables.as_deref(),
            bus,
        )?;
        record_ssbo_bind_range_cap_hit(
            fetched_ssbos.any_cap_hit,
            &mut self.ssbo_bind_range_cap_hits,
            &mut self.ssbo_cap_logs,
        );
        let ext_si_formats = self
            .storage_image_extended_formats_supported
            .load(Ordering::Acquire);
        if cmd.msaa_mode != viberden_gpu_core::Maxwell3dMsaaMode::Ms1x1 {
            return Err(GpuExecError::UnsupportedOp {
                op: "maxwell3d_sink_msaa_draw",
            });
        }
        if self.config.residency_mode != GpuResidencyMode::Exact {
            if !has_opt_stages
                && !has_xfb
                && state_epoch != 0
                && self.config.residency_mode == GpuResidencyMode::Resident
                && let Some(sh_mru) = self.draw_shaders_cache.get(&sh_pair_key)
                && sh_mru.vs_va == cmd.vertex_program.gpu_va.get()
                && sh_mru.fs_enabled == cmd.fragment_program.enabled
                && (!sh_mru.fs_enabled || sh_mru.fs_va == cmd.fragment_program.gpu_va.get())
                && sh_mru.is_ampere == cmd.is_ampere_shader
                && let Ok((base_rasterizer_state, depth_bias)) = resolve_draw_rasterizer_and_bias(
                    cmd,
                    topology,
                    &ctx.rasterizer_state,
                    fixed_point_size_bits,
                    invert_point_coord_y,
                    alpha_test,
                    lower_left_frag_coord_height_bits,
                )
            {
                let sh_gmmu_gen = sh_mru.gmmu_gen;
                let sh_host_epoch = sh_mru.host_epoch;
                let sh_global_write_epoch = sh_mru.global_write_epoch;
                let sh_armed_invalidation_epoch = sh_mru.armed_invalidation_epoch;
                let sh_vs_va = sh_mru.vs_va;
                let sh_vs_len = sh_mru.vs_len;
                let sh_vs_region_epoch = sh_mru.vs_region_epoch;
                let sh_vs_region_epochs = sh_mru.vs_region_epochs.clone();
                let sh_fs_enabled = sh_mru.fs_enabled;
                let sh_fs_va = sh_mru.fs_va;
                let sh_fs_len = sh_mru.fs_len;
                let sh_fs_region_epoch = sh_mru.fs_region_epoch;
                let sh_fs_region_epochs = sh_mru.fs_region_epochs.clone();
                let sh_device_caps_synced = sh_mru.device_caps_synced;
                let sh_demote = sh_mru.demote;
                let sh_dual_src_supported = sh_mru.dual_src_supported;
                let stream_attr_ends = compute_stream_attr_ends(&vertex_layout)?;
                let payload = if let Some(mut arc) = self.take_recycled_preamble_arc()
                    && let Some(p) = Arc::get_mut(&mut arc)
                {
                    p.vs_key = vs_key;
                    p.vs_tr = vs_tr;
                    p.vs_bytecode = vs_bytecode;
                    p.vs_digest = vs_digest;
                    p.fs_key = fs_key;
                    p.fs_tr = fs_tr;
                    p.fs_bytecode = fs_bytecode;
                    p.fs_digest = fs_digest;
                    p.stream_attr_ends = stream_attr_ends;
                    std::mem::swap(&mut p.vertex_layout, &mut vertex_layout);
                    self.scratch_vertex_layout = vertex_layout;
                    std::mem::swap(&mut p.blend_states, &mut blend_states);
                    self.scratch_blend_states = blend_states;
                    arc
                } else {
                    Arc::new(CachedDrawPreamblePayload {
                        vs_key,
                        vs_tr,
                        vs_bytecode,
                        vs_digest,
                        fs_key,
                        fs_tr,
                        fs_bytecode,
                        fs_digest,
                        vertex_layout,
                        stream_attr_ends,
                        blend_states,
                    })
                };
                let payload_for_draw = Arc::clone(&payload);
                let new_cache = LastDrawPreambleCache {
                    state_epoch,
                    is_ampere: cmd.is_ampere_shader,
                    gmmu_gen: sh_gmmu_gen,
                    host_epoch: sh_host_epoch,
                    global_write_epoch: sh_global_write_epoch,
                    armed_invalidation_epoch: sh_armed_invalidation_epoch,
                    vs_va: sh_vs_va,
                    vs_len: sh_vs_len,
                    vs_region_epoch: sh_vs_region_epoch,
                    vs_region_epochs: sh_vs_region_epochs,
                    fs_enabled: sh_fs_enabled,
                    fs_va: sh_fs_va,
                    fs_len: sh_fs_len,
                    fs_region_epoch: sh_fs_region_epoch,
                    fs_region_epochs: sh_fs_region_epochs,
                    device_caps_synced: sh_device_caps_synced,
                    demote: sh_demote,
                    dual_src_supported: sh_dual_src_supported,
                    ctx,
                    viewport,
                    scissor,
                    depth_state,
                    invert_point_coord_y,
                    alpha_test,
                    lower_left_frag_coord_height_bits,
                    last_topology: topology,
                    fixed_point_size_bits,
                    base_rasterizer_state,
                    depth_bias,
                    payload: Some(payload),
                };
                let cached = if let Some(mut slot) = self.recycled_preamble_box.take() {
                    *slot = new_cache;
                    slot
                } else {
                    Box::new(new_cache)
                };
                Vk3dPerfAtomics::add_ns_opt(&self.perf.draw_pre_ns, t_draw_entry);
                let res = self.resident_draw(
                    cmd,
                    &cached.ctx,
                    topology,
                    cached.viewport,
                    cached.scissor,
                    cached.depth_state,
                    ResidentDrawInputs::Cached {
                        payload: payload_for_draw,
                        base_rasterizer_state: cached.base_rasterizer_state,
                        depth_bias: cached.depth_bias,
                    },
                    cached.lower_left_frag_coord_height_bits,
                    cached.fixed_point_size_bits,
                    cached.invert_point_coord_y,
                    cached.alpha_test,
                    cbufs,
                    fetched_ssbos,
                    ext_si_formats,
                    None,
                    &[],
                    bus,
                );
                self.last_draw_preamble = Some(cached);
                return res;
            }
            Vk3dPerfAtomics::add_ns_opt(&self.perf.draw_pre_ns, t_draw_entry);
            let res = self.resident_draw(
                cmd,
                &ctx,
                topology,
                viewport,
                scissor,
                depth_state,
                ResidentDrawInputs::Owned {
                    blend_states,
                    vs: (vs_key, vs_tr, vs_bytecode, vs_digest),
                    fs: (fs_key, fs_tr, fs_bytecode, fs_digest),
                    opt_stages,
                    vertex_layout,
                },
                lower_left_frag_coord_height_bits,
                fixed_point_size_bits,
                invert_point_coord_y,
                alpha_test,
                cbufs,
                fetched_ssbos,
                ext_si_formats,
                xfb_config,
                &xfb_targets,
                bus,
            );
            self.scratch_ctx_rts = ctx.rts;
            self.scratch_ctx_formats = ctx.formats;
            return res;
        }
        let t_simg = self.perf.start_timer();
        let (storage_images, storage_img_writebacks, storage_img_ranges) =
            fetch_all_draw_storage_images_with_gob_swap(
                &vs_tr.resources.storage_images,
                &fs_tr.resources.storage_images,
                opt_stages.as_ref(),
                cmd,
                self.config.turing_gob_swap,
                ext_si_formats,
                bus,
                Some(&mut self.last_vk_error),
            )?;
        Vk3dPerfAtomics::add_ns_opt(&self.perf.draw_simg_ns, t_simg);
        Vk3dPerfAtomics::add_ns_opt(&self.perf.draw_pre_ns, t_draw_entry);
        let textures_2d = fetch_all_draw_textures_2d(
            &vs_tr.resources.textures_2d,
            &fs_tr.resources.textures_2d,
            opt_stages.as_ref(),
            cmd,
            ctx.via_header_index,
            self.config.turing_gob_swap,
            bus,
            &mut self.texture_cache,
            &self.null_texture_bindings,
            &mut self.scratch_buffers,
            Some(&mut self.last_vk_error),
        )?;
        let opt_heap_bindings = opt_stages
            .as_ref()
            .map_or(0, OptionalDrawStages::bindless_heap_bindings);
        let heap_fetch = if (vs_tr.resources.bindless_heap_bindings
            | fs_tr.resources.bindless_heap_bindings
            | opt_heap_bindings)
            != 0
        {
            let fetch = fetch_bindless_heap(
                cmd.tic_pool,
                cmd.tsc_pool,
                ctx.via_header_index,
                self.config.turing_gob_swap,
                bus,
                Some(&mut self.texture_cache),
                Some(&mut self.scratch_buffers),
                None,
                None,
            )?;
            self.bindless_heap_null_slots
                .fetch_add(fetch.skipped, Ordering::Relaxed);
            self.bindless_heap_draws.fetch_add(1, Ordering::Relaxed);
            self.bindless_heap_textures.fetch_add(
                u64::try_from(fetch.textures.len().saturating_add(fetch.resident.len()))
                    .unwrap_or(u64::MAX),
                Ordering::Relaxed,
            );
            Some(fetch)
        } else {
            None
        };
        let (mut zeta_state, initial_depth_d32, initial_stencil_u8, depth_format) =
            fetch_initial_zeta_for_draw(
                cmd,
                depth_state,
                ctx.stencil_state.enable,
                ctx.pixel_width,
                ctx.height,
                self.config.turing_gob_swap,
                bus,
                &mut self.scratch_buffers,
            )?;
        if !fetched_ssbos.ranges.is_empty() {
            let mut non_ssbo_ranges = Vec::new();
            non_ssbo_ranges.extend(storage_img_ranges.iter().map(|&(r, _)| r));
            for tex in &textures_2d {
                if !tex.guest_ranges.is_empty() {
                    non_ssbo_ranges.extend(tex.guest_ranges.iter().copied());
                } else if let Some(r) = tex.guest_range {
                    non_ssbo_ranges.push(r);
                }
            }
            non_ssbo_ranges.extend(ctx.rts.iter().flatten().map(|rt| rt.range));
            if let Some((z, _, _, _)) = zeta_state.as_ref() {
                non_ssbo_ranges.push(z.range);
            }
            trim_greedy_draw_ssbos_against_non_ssbos(&mut fetched_ssbos, &non_ssbo_ranges);
        }
        check_cross_class_storage_image_aliases_with_extra_tex(
            &storage_img_ranges,
            &fetched_ssbos.ranges,
            &textures_2d,
            &[],
            &ctx.rts,
            zeta_state.as_ref().map(|(z, _, _, _)| *z),
            bus,
            &mut self.ssbo_alias_rejects,
            Some(&mut self.last_vk_error),
        )?;
        let (ssbos, shared_ssbo_groups, ssbo_writebacks) = (
            fetched_ssbos.slices,
            fetched_ssbos.shared_groups,
            fetched_ssbos.writebacks,
        );

        let kind = resolve_worker_draw_kind(cmd, bus)?;
        let vertex_buffers = fetch_draw_vertex_buffers(&vertex_layout, cmd, &kind, bus)?;
        let (mut full_rt_pixels, mut initial_rt_pixels, mut swizzled_rt_pixels) =
            read_all_rt_pixels(
                &ctx.rts,
                &ctx.formats,
                ctx.pixel_width,
                ctx.height,
                self.config.turing_gob_swap,
                bus,
                &mut self.scratch_buffers,
            )?;
        if initial_rt_pixels.is_empty() {
            let dummy_len = usize::try_from(ctx.pixel_width)
                .ok()
                .and_then(|w| w.checked_mul(usize::try_from(ctx.height).ok()?))
                .and_then(|px| px.checked_mul(4))
                .ok_or(GpuExecError::InvalidSurface(
                    "maxwell3d_draw_without_targets",
                ))?;
            initial_rt_pixels.push(vec![0u8; dummy_len]);
        }
        let target = ActiveSessionKey::from_slice(
            ctx.pixel_width,
            ctx.height,
            &ctx.formats,
            Some(depth_format),
            Maxwell3dSampleCount::S1,
        );
        let (mut rasterizer_state, depth_bias) = resolve_draw_rasterizer_and_bias(
            cmd,
            topology,
            &ctx.rasterizer_state,
            fixed_point_size_bits,
            invert_point_coord_y,
            alpha_test,
            lower_left_frag_coord_height_bits,
        )?;
        let (vs_unnorm, fs_unnorm) = compute_unnormalized_tex_masks(&textures_2d);
        let (vs_unsigned_tex, vs_signed_tex, fs_unsigned_tex, fs_signed_tex) =
            compute_integer_tex_masks(&textures_2d);
        let (vs_sb, tcs_sb, tes_sb, gs_sb, fs_sb) = compute_sampled_buffer_tex_masks(&textures_2d);
        rasterizer_state.vs_unnormalized_tex_mask = vs_unnorm;
        rasterizer_state.fs_unnormalized_tex_mask = fs_unnorm;
        rasterizer_state.vs_uint_tex_mask = vs_unsigned_tex;
        rasterizer_state.vs_sint_tex_mask = vs_signed_tex;
        rasterizer_state.fs_uint_tex_mask = fs_unsigned_tex;
        rasterizer_state.fs_sint_tex_mask = fs_signed_tex;
        rasterizer_state.vs_sampled_buffer_tex_mask = vs_sb;
        rasterizer_state.tcs_sampled_buffer_tex_mask = tcs_sb;
        rasterizer_state.tes_sampled_buffer_tex_mask = tes_sb;
        rasterizer_state.gs_sampled_buffer_tex_mask = gs_sb;
        rasterizer_state.fs_sampled_buffer_tex_mask = fs_sb;
        let readback_rt_bufs = (0..usize::from(target.format_len))
            .map(|_| self.scratch_buffers.take_rt_linear_uninit())
            .collect();
        let readback_depth_buf = if depth_state.write_enable {
            Some(self.scratch_buffers.take_depth_readback())
        } else {
            None
        };
        let readback_stencil_buf = if ctx.stencil_state.enable {
            Some(self.scratch_buffers.take_stencil_readback())
        } else {
            None
        };
        let (opt_tcs_bc, opt_tes_bc, opt_gs_bc) = opt_stages
            .as_ref()
            .map_or((None, None, None), OptionalDrawStages::bytecodes);
        let req = Box::new(WorkerDrawReq {
            heap: heap_fetch,
            target,
            initial_rt_pixels,
            initial_depth_d32,
            initial_stencil_u8,
            readback_depth: depth_state.write_enable,
            readback_stencil: ctx.stencil_state.enable,
            readback_rt_bufs,
            readback_depth_buf,
            readback_stencil_buf,
            vs_bytecode,
            vs_pretranslated: vs_key.map(|k| (k, vs_tr)),
            tcs_bytecode: opt_tcs_bc,
            tes_bytecode: opt_tes_bc,
            gs_bytecode: opt_gs_bc,
            fs_bytecode,
            fs_pretranslated: fs_key.map(|k| (k, fs_tr)),
            topology,
            vertex_layout,
            vertex_buffers,
            cbufs: cbufs
                .into_iter()
                .map(|(s, b, d)| (s, b, d.to_vec()))
                .collect(),
            ssbos,
            shared_ssbo_groups,
            storage_images,
            textures_2d,
            viewport,
            scissor,
            depth_state,
            stencil_state: ctx.stencil_state,
            blend_states,
            blend_constants: cmd.blend_color_bits.map(f32::from_bits),
            depth_bias,
            rasterizer_state,
            instance_count: cmd.instance_count,
            first_instance: cmd.base_instance,
            instance_id_offset: cmd.draw_instance_offset,
            xfb_config,
            xfb_buffers: xfb_targets
                .iter()
                .map(|&(slot, _, size_bytes)| XfbBufferTarget { slot, size_bytes })
                .collect(),
            kind,
        });

        let (reply_tx, reply_rx) = mpsc::sync_channel(1);
        let send_res = self.ensure_worker_flushed()?.send(WorkerMsg::Draw {
            req,
            reply: reply_tx,
        });
        if send_res.is_err() {
            self.last_vk_error = Some(String::from("vk_worker_disconnected"));
            return Err(GpuExecError::InvalidSurface("vk_worker_disconnected"));
        }
        let (
            rt_pixels_out,
            depth_out,
            stencil_out,
            ssbo_readbacks,
            storage_img_readbacks,
            xfb_readbacks,
        ) = self.finish_worker_reply(reply_rx.recv())?;
        let has_target_overlap = {
            let mut spans: Vec<(u64, u64)> = Vec::with_capacity(ctx.rts.len().saturating_add(1));
            for (opt_rt, swiz_opt) in ctx.rts.iter().zip(swizzled_rt_pixels.iter()) {
                if let (Some(rt), Some(swiz)) = (opt_rt, swiz_opt.as_ref()) {
                    let s = rt.address.get();
                    spans.push((s, s.saturating_add(u64::try_from(swiz.len()).unwrap_or(0))));
                }
            }
            if let Some((zeta, _, _, Some(swiz))) = zeta_state.as_ref() {
                let s = zeta.address.get();
                spans.push((s, s.saturating_add(u64::try_from(swiz.len()).unwrap_or(0))));
            }
            let mut overlap = false;
            for (i, &(a0, a1)) in spans.iter().enumerate() {
                for &(b0, b1) in spans.get(i.saturating_add(1)..).unwrap_or(&[]) {
                    if a0 < b1 && b0 < a1 {
                        overlap = true;
                        break;
                    }
                }
                if overlap {
                    break;
                }
            }
            overlap
        };
        if !ssbo_writebacks.is_empty() || !storage_img_writebacks.is_empty() || has_target_overlap {
            for slot in &mut swizzled_rt_pixels {
                if let Some(swiz) = slot.take() {
                    self.scratch_buffers.return_rt_swizzled(swiz);
                }
            }
            if let Some((_, _, _, swizzled_zeta)) = zeta_state.as_mut()
                && let Some(swiz) = swizzled_zeta.take()
            {
                self.scratch_buffers.return_zeta_swizzled(swiz);
            }
        }
        write_draw_readbacks_to_bus_gob_swap(
            &ctx.rts,
            &mut full_rt_pixels,
            &mut swizzled_rt_pixels,
            ctx.pixel_width,
            ctx.height,
            zeta_state,
            &ssbo_writebacks,
            (rt_pixels_out, depth_out, stencil_out, ssbo_readbacks),
            self.config.turing_gob_swap,
            bus,
            &mut self.scratch_buffers,
        )?;
        write_storage_image_readbacks_to_bus_gob_swap(
            &storage_img_writebacks,
            &storage_img_readbacks,
            self.config.turing_gob_swap,
            bus,
        )?;
        for (slot, bytes) in xfb_readbacks {
            if let Some(&(_, dst_va, _)) = xfb_targets.iter().find(|&&(s, ..)| s == slot)
                && !bytes.is_empty()
            {
                bus.write_gpu(dst_va, &bytes)?;
            }
        }
        Ok(())
    }
}

/// Decodes Maxwell 3D `TRANSFORM_FEEDBACK` + `STREAM_OUT_LAYOUT` registers into a SPIR-V
/// [`XfbConfig`] and bounded per-slot capture targets `(slot, effective_va, alloc_bytes)`.
fn decode_maxwell_transform_feedback(
    cmd: &Maxwell3dDrawSnapshot,
    topology: Maxwell3dTopology,
) -> Result<TransformFeedback, GpuExecError> {
    const MAX_XFB_BUFFER_BYTES: u64 = 64 * 1024 * 1024;
    let Some(tfb) = cmd.transform_feedback.as_deref() else {
        return Ok((None, Vec::new()));
    };
    let draw_vert_count = cmd
        .index_buffer
        .map_or(u64::from(cmd.vertex_count), |ib| u64::from(ib.count));
    let max_vert_mult: u64 = if is_emulated_topology(cmd.topology) {
        3
    } else {
        match topology {
            Maxwell3dTopology::PointList
            | Maxwell3dTopology::LineList
            | Maxwell3dTopology::TriangleList => 1,
            Maxwell3dTopology::LineStrip => 2,
            Maxwell3dTopology::TriangleStrip
            | Maxwell3dTopology::TriangleFan
            | Maxwell3dTopology::Patches => 3,
        }
    };
    let bounded_by_vs = !cmd.gs_program.enabled && !cmd.tes_program.enabled;
    let inst_count = u64::from(cmd.instance_count.max(1));
    let mut varyings = Vec::new();
    let mut targets = Vec::new();
    for buf_idx in 0..4usize {
        let Some(buf) = tfb.buffers.get(buf_idx) else {
            continue;
        };
        let Some(ctrl) = tfb.controls.get(buf_idx) else {
            continue;
        };
        let Some((dst_va, raw_size)) = buf.effective_va_and_size() else {
            continue;
        };
        let vc = usize::try_from(ctrl.varying_count).unwrap_or(0).min(128);
        if vc == 0 || ctrl.stride == 0 {
            continue;
        }
        let stride_u16 = u16::try_from(ctrl.stride)
            .map_err(|_| GpuExecError::InvalidSurface("maxwell3d_xfb_stride_overflow"))?;
        let stream_u8 = u8::try_from(ctrl.stream)
            .map_err(|_| GpuExecError::InvalidSurface("maxwell3d_xfb_stream_overflow"))?;
        let buf_u8 = u8::try_from(buf_idx).unwrap_or(0);
        let mut slot = 0usize;
        let mut slot_has_varying = false;
        while slot < vc {
            let Some(attr) = tfb.layout_attr(buf_idx, slot) else {
                break;
            };
            // Maxwell STREAM_OUT_LAYOUT padding/skip sentinels (`0x00`, `0xFC..=0xFF`).
            if attr == 0 || attr >= 0xFC {
                slot = slot.saturating_add(1);
                continue;
            }
            let offset_u16 = u16::try_from(slot)
                .ok()
                .and_then(|s| s.checked_mul(4))
                .ok_or(GpuExecError::InvalidSurface(
                    "maxwell3d_xfb_offset_overflow",
                ))?;
            let comps = match attr {
                28 => {
                    let mut c = 1usize;
                    while c < 4
                        && slot.saturating_add(c) < vc
                        && tfb.layout_attr(buf_idx, slot.saturating_add(c))
                            == Some(28u8.saturating_add(u8::try_from(c).unwrap_or(0)))
                    {
                        c = c.saturating_add(1);
                    }
                    c
                }
                32..=159 => {
                    let first_comp = usize::from(attr.saturating_sub(32) & 3);
                    let mut c = 1usize;
                    while first_comp.saturating_add(c) < 4
                        && slot.saturating_add(c) < vc
                        && tfb.layout_attr(buf_idx, slot.saturating_add(c))
                            == Some(attr.saturating_add(u8::try_from(c).unwrap_or(0)))
                    {
                        c = c.saturating_add(1);
                    }
                    c
                }
                _ => 1,
            };
            let comps_u8 = u8::try_from(comps).unwrap_or(1);
            varyings.push((
                attr,
                XfbVarying {
                    buffer: buf_u8,
                    stream: stream_u8,
                    components: comps_u8,
                    offset: offset_u16,
                    stride: stride_u16,
                },
            ));
            slot_has_varying = true;
            slot = slot.saturating_add(comps);
        }
        if !slot_has_varying {
            continue;
        }
        let alloc_u64 = if bounded_by_vs {
            let est = draw_vert_count
                .saturating_mul(max_vert_mult)
                .saturating_mul(inst_count)
                .saturating_mul(u64::from(ctrl.stride));
            u64::from(raw_size).min(est).clamp(4, MAX_XFB_BUFFER_BYTES)
        } else {
            u64::from(raw_size).clamp(4, MAX_XFB_BUFFER_BYTES)
        };
        let alloc_u32 = u32::try_from(alloc_u64).unwrap_or(u32::MAX);
        targets.push((buf_u8, dst_va, alloc_u32));
    }
    if varyings.is_empty() || targets.is_empty() {
        return Ok((None, Vec::new()));
    }
    Ok((Some(Arc::new(XfbConfig { varyings })), targets))
}

pub(crate) fn span_to_gpu_range(
    guest_va: GpuVAddr,
    span: &std::ops::Range<usize>,
) -> Result<viberden_gpu_core::GpuVAddrRange, GpuExecError> {
    let span_off = u64::try_from(span.start)
        .map_err(|_| GpuExecError::InvalidSurface("maxwell3d_ssbo_size_overflow"))?;
    let span_len = u64::try_from(span.len())
        .map_err(|_| GpuExecError::InvalidSurface("maxwell3d_ssbo_size_overflow"))?;
    let dst_va = guest_va
        .get()
        .checked_add(span_off)
        .ok_or(GpuExecError::InvalidSurface("maxwell3d_ssbo_size_overflow"))?;
    viberden_gpu_core::GpuVAddrRange::new(GpuVAddr::new(dst_va), ByteLen::new(span_len))
        .map_err(|_| GpuExecError::InvalidSurface("maxwell3d_ssbo_size_overflow"))
}

type DrawReplyPayload = (
    Vec<Vec<u8>>,
    Option<Vec<u8>>,
    Option<Vec<u8>>,
    Vec<(u32, Vec<u8>)>,
);

type ZetaWritebackState = (
    viberden_gpu_core::maxwell::Maxwell3dZetaTarget,
    MaxwellZetaFormat,
    Vec<u8>,
    Option<Vec<u8>>,
);

#[cfg(test)]
#[expect(
    clippy::too_many_arguments,
    reason = "writes back color, depth/stencil, and SSBO readbacks with min-extent subrect merging"
)]
fn write_draw_readbacks_to_bus(
    rts: &[Option<Maxwell3dRenderTarget>],
    full_rt_pixels: &mut [Option<Vec<u8>>],
    swizzled_rt_pixels: &mut [Option<Vec<u8>>],
    fb_w: u32,
    fb_h: u32,
    zeta_state: Option<ZetaWritebackState>,
    ssbo_writebacks: &[SsboWritebackEntry],
    payload: DrawReplyPayload,
    bus: &mut dyn GpuMemoryBus,
    scratch: &mut DrawScratchBuffers,
) -> Result<(), GpuExecError> {
    write_draw_readbacks_to_bus_gob_swap(
        rts,
        full_rt_pixels,
        swizzled_rt_pixels,
        fb_w,
        fb_h,
        zeta_state,
        ssbo_writebacks,
        payload,
        false,
        bus,
        scratch,
    )
}

#[expect(
    clippy::too_many_arguments,
    reason = "writes back color, depth/stencil, and SSBO readbacks with min-extent subrect merging"
)]
fn write_draw_readbacks_to_bus_gob_swap(
    rts: &[Option<Maxwell3dRenderTarget>],
    full_rt_pixels: &mut [Option<Vec<u8>>],
    swizzled_rt_pixels: &mut [Option<Vec<u8>>],
    fb_w: u32,
    fb_h: u32,
    zeta_state: Option<ZetaWritebackState>,
    ssbo_writebacks: &[SsboWritebackEntry],
    (rt_pixels_out, depth_out, stencil_out, ssbo_readbacks): DrawReplyPayload,
    turing_gob_swap: bool,
    bus: &mut dyn GpuMemoryBus,
    scratch: &mut DrawScratchBuffers,
) -> Result<(), GpuExecError> {
    for (binding, bytes) in ssbo_readbacks {
        if let Some(entry) = ssbo_writebacks.iter().find(|e| e.binding == binding) {
            // Publish ONLY changed spans inside [sub_offset..] relative to the upload snapshot:
            // never overwrites prefix [aligned_base..guest_va) (#249 [B1]), preserves concurrent
            // Guest CPU writes to untouched bytes (#257 [B1]), and streams directly without
            // allocating a `Vec<Range<usize>>` (#261 [D]).
            let logical = bytes
                .get(entry.sub_offset..)
                .ok_or(GpuExecError::InvalidSurface("maxwell3d_ssbo_writeback_oob"))?;
            for_each_changed_byte_span(&entry.upload_logical, logical, |span| {
                let range = span_to_gpu_range(entry.guest_va, &span)?;
                let slice = logical
                    .get(span)
                    .ok_or(GpuExecError::InvalidSurface("maxwell3d_ssbo_writeback_oob"))?;
                bus.write_gpu(range.gpu_va(), slice)
            })?;
        }
    }
    for (idx, ((opt_rt, raw), full)) in rts
        .iter()
        .zip(rt_pixels_out)
        .zip(full_rt_pixels.iter_mut())
        .enumerate()
    {
        let mut pre_swizzled = swizzled_rt_pixels.get_mut(idx).and_then(Option::take);
        let Some(rt) = opt_rt else {
            scratch.return_rt_linear(raw);
            if let Some(full_buf) = full.take() {
                scratch.return_rt_linear(full_buf);
            }
            if let Some(swiz) = pre_swizzled {
                scratch.return_rt_swizzled(swiz);
            }
            continue;
        };
        let (rt_w, fmt) = rt_pixel_width_and_format(rt)?;
        if rt_w == fb_w && rt.height == fb_h {
            write_rt_readback_with_swizzled_mut_gob_swap(
                rt,
                &raw,
                pre_swizzled.as_mut(),
                turing_gob_swap,
                bus,
            )?;
        } else if let Some(full_buf) = full.as_mut() {
            let bpp = usize::try_from(fmt.bytes_per_pixel()).unwrap_or(4);
            merge_linear_rect(full_buf, rt_w, &raw, fb_w, fb_h, bpp);
            write_rt_readback_with_swizzled_mut_gob_swap(
                rt,
                full_buf,
                pre_swizzled.as_mut(),
                turing_gob_swap,
                bus,
            )?;
        } else {
            write_rt_readback_with_swizzled_mut_gob_swap(
                rt,
                &raw,
                pre_swizzled.as_mut(),
                turing_gob_swap,
                bus,
            )?;
        }
        scratch.return_rt_linear(raw);
        if let Some(full_buf) = full.take() {
            scratch.return_rt_linear(full_buf);
        }
        if let Some(swiz) = pre_swizzled {
            scratch.return_rt_swizzled(swiz);
        }
    }
    if let Some((zeta, zeta_fmt, mut raw_zeta, mut swizzled_zeta)) = zeta_state {
        if depth_out.is_some() || stencil_out.is_some() {
            if zeta.width == fb_w && zeta.height == fb_h {
                pack_zeta_depth_stencil(
                    zeta_fmt,
                    &mut raw_zeta,
                    depth_out.as_deref(),
                    stencil_out.as_deref(),
                )?;
            } else {
                let (mut full_d, mut full_s) = unpack_zeta_depth_stencil(
                    zeta_fmt,
                    &raw_zeta,
                    depth_out.is_some(),
                    stencil_out.is_some(),
                )?;
                if let (Some(dst_d), Some(src_d)) = (full_d.as_mut(), depth_out.as_deref()) {
                    merge_linear_rect(dst_d, zeta.width, src_d, fb_w, fb_h, 4);
                }
                if let (Some(dst_s), Some(src_s)) = (full_s.as_mut(), stencil_out.as_deref()) {
                    merge_linear_rect(dst_s, zeta.width, src_s, fb_w, fb_h, 1);
                }
                pack_zeta_depth_stencil(
                    zeta_fmt,
                    &mut raw_zeta,
                    full_d.as_deref(),
                    full_s.as_deref(),
                )?;
            }
            write_zeta_raw_with_swizzled_gob_swap(
                &zeta,
                &raw_zeta,
                swizzled_zeta.as_mut(),
                turing_gob_swap,
                bus,
            )?;
        }
        scratch.return_zeta_linear(raw_zeta);
        if let Some(swiz) = swizzled_zeta {
            scratch.return_zeta_swizzled(swiz);
        }
    }
    if let Some(depth_buf) = depth_out {
        scratch.return_depth_readback(depth_buf);
    }
    if let Some(stencil_buf) = stencil_out {
        scratch.return_stencil_readback(stencil_buf);
    }
    Ok(())
}

fn build_vertex_input_types_from_attribs(
    vertex_attribs: &[Maxwell3dVertexAttrib],
) -> [viberden_shader::VertexInputType; 32] {
    let mut out = [viberden_shader::VertexInputType::Constant; 32];
    for attr in vertex_attribs {
        if attr.constant {
            continue;
        }
        let loc = usize::from(attr.location);
        if let Some(slot) = out.get_mut(loc)
            && let Ok(fmt) = map_maxwell_vertex_format(attr.format, attr.size, attr.bgra)
        {
            *slot = fmt.to_shader_input_type();
        }
    }
    out
}

/// Host destination for guest shader dumps (`--dump-failed-shaders` / `--dump-shaders`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ShaderDumpTarget {
    /// Directory receiving `<stage>_<fnv64>.{bin,spv,err.txt}` files.
    pub dir: std::path::PathBuf,
    /// Dump every freshly translated shader, not only failed translations.
    pub all: bool,
}

/// FNV-1a 64 of the guest bytecode: stable file names across runs.
pub(crate) fn fnv1a64(bytes: &[u8]) -> u64 {
    let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
    for &b in bytes {
        hash ^= u64::from(b);
        hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
    }
    hash
}

#[cfg(test)]
mod tests;
