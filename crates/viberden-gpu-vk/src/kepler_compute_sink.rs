//! Dedicated Vulkan 1.3+ compute execution sink (`VkKeplerComputeSink`) for Maxwell Compute (`0xB1C0`).
//!
//! Translates raw Maxwell `SM_53` compute shaders from QMD dispatches via `viberden-shader`
//! (`ShaderStage::Compute`), executes them on a single-owner Vulkan compute worker thread with
//! cached `VkPipeline`s, and writes back modified SSBO byte spans and writable 2D storage images
//! to guest GPU memory with fail-closed validation.

use crate::maxwell_3d::TexelWindow;
use crate::maxwell_3d_sink::{SsboBytes, Texels};
use crate::resident_surfaces::FxHashMap;
use std::collections::BTreeMap;
use std::fmt;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, PoisonError, mpsc};
use std::thread::{self, JoinHandle};

use ash::vk;
use viberden_gpu_core::GpuVAddrRange;
use viberden_gpu_core::maxwell::{
    BlockLinearSubrect, BlockLinearSurfaceDesc, GpuExecError, GpuMemoryBus,
    KeplerComputeDispatchSnapshot, KeplerComputeSink, QmdConstBuffer, QmdDescriptor,
    QmdSamplerIndex, block_linear_footprint_bytes, swizzle_subrect_with_gob_swap,
};
use viberden_hw_spec::maxwell::{TextureType, TicDescriptor, TicHeaderVersion, TscDescriptor};
use viberden_policy::PolicySet;
use viberden_shader::ir::{StorageImageBinding, StorageImageDim, StorageImageFormat};
use viberden_shader::ir::{handle_word_offsets, read_handle};
use viberden_shader::{
    CbufBinding, DeviceCaps as ShaderDeviceCaps, MAX_SSBO_BIND_RANGE, MAXWELL_HEADER_BYTES,
    MaxwellHeader, MaxwellSphType, ResourceInfo, ShaderCacheKey, ShaderError, ShaderIsa,
    ShaderStage, TRANSLATOR_REVISION, TexTarget, Texture2dBinding, TranslateConfig,
    TranslateResult, cbuf_descriptor_binding, hash_spirv_words, split_table_entry,
    translate_ampere_compute_to_spirv, translate_maxwell_parts,
};
use viberden_types::{ByteLen, GpuFenceSeq, GpuVAddr};

use crate::VkBackendError as E;
use crate::cmd_ops::wait_timeline_semaphore_raw;
use crate::context::{ValidationReport, VkHeadlessConfig, VkHeadlessContext};
use crate::maxwell_3d::{
    DriverWork, GuestLevel, Maxwell3dDeviceLimits, MipChainSlice, came_from_cache,
    note_driver_time, validate_shared_ssbo_group_bounds, validate_spirv_subgroup_caps,
};
#[cfg(test)]
use crate::maxwell_3d_sink::fetch_maxwell_sass_bundles;
#[cfg(test)]
use crate::maxwell_3d_sink::fetch_stage_ssbos;
#[cfg(test)]
use crate::maxwell_3d_sink::reject_overlapping_writable_ssbos;
#[cfg(test)]
use crate::maxwell_3d_sink::reject_overlapping_writable_ssbos_diag;
use crate::maxwell_3d_sink::{
    BindingReach, ShaderBytecodeCache, ShaderDumpTarget, SsboContentCache, SsboRangeOwner,
    SsboWritebackEntry, StageSsboAcc, TicDecodedData, build_sampler_from_tsc, check_surface_limit,
    common_sample_grid, compute_block_linear_mip_layout_with_tile_width, decode_tic_metadata_only,
    decode_tic_metadata_with_format, fetch_stage_ssbos_with_cache,
    find_overlapping_writable_alias_pair, fnv1a64, for_each_changed_byte_span,
    format_tic_unmapped_diagnostic, read_tic_texture_data_with_gob_swap_diag,
    record_ssbo_alias_reject, retarget_decoded_texture, span_to_gpu_range, tex_sample_grid,
    tic_format_info, trim_overcap_ssbo_cluster_tails,
};
use crate::maxwell_3d_state::{
    Maxwell3dAddressMode, Maxwell3dMipCopyRegion, Maxwell3dSamplerConfig, SampleGrid,
    tex_target_to_vk_types,
};
use crate::resources::{VkBufferEntry, alloc_mem_preferred, dev_handles};
use crate::shader_disk_cache::ShaderDiskCache;
use crate::shaders::validate_spirv_words;

/// Bytecode, its hash, the instruction set and the translation of a compute shader.
pub(crate) type ResidentComputeShader = (Arc<[u8]>, u64, ShaderIsa, CachedComputeTranslation);

pub(crate) const MAX_COMPUTE_CBUF_BYTES: usize = 65_536;
const MAX_CACHED_COMPUTE_PIPELINES: usize = 4096;

// Combined Vulkan bitmask constants (raw spec bits to avoid equivalent `|` vs `^` mutants):
// HOST_VISIBLE (0x2) | HOST_COHERENT (0x4) = 0x6
pub(crate) const HOST_VISIBLE_COHERENT: vk::MemoryPropertyFlags =
    vk::MemoryPropertyFlags::from_raw(0x0000_0006);
// TRANSFER_SRC (0x1) | TRANSFER_DST (0x2) = 0x3
const STAGING_BUF_USAGE: vk::BufferUsageFlags = vk::BufferUsageFlags::from_raw(0x0000_0003);
// TRANSFER_SRC (0x1) | TRANSFER_DST (0x2) | STORAGE (0x8) = 0xB
pub(crate) const STORAGE_IMG_USAGE: vk::ImageUsageFlags =
    vk::ImageUsageFlags::from_raw(0x0000_000B);
// TRANSFER_DST (0x2) | SAMPLED (0x4) = 0x6
pub(crate) const SAMPLED_IMG_USAGE: vk::ImageUsageFlags =
    vk::ImageUsageFlags::from_raw(0x0000_0006);
// TRANSFER_READ (0x800) | HOST_READ (0x2000) = 0x2800
pub(crate) const POST_COMPUTE_DST_ACCESS: vk::AccessFlags = vk::AccessFlags::from_raw(0x0000_2800);
// TRANSFER (0x1000) | HOST (0x4000) = 0x5000
pub(crate) const POST_COMPUTE_DST_STAGE: vk::PipelineStageFlags =
    vk::PipelineStageFlags::from_raw(0x0000_5000);
// SHADER_READ (0x20) | SHADER_WRITE (0x40) = 0x60
pub(crate) const SHADER_READ_WRITE_ACCESS: vk::AccessFlags = vk::AccessFlags::from_raw(0x0000_0060);

fn vk_err(op: &'static str, code: vk::Result) -> E {
    E::VulkanApi {
        op,
        code: code.as_raw(),
    }
}

/// Configuration for [`VkKeplerComputeSink`].
#[derive(Debug, Clone)]
pub struct VkKeplerComputeSinkConfig {
    /// Immutable session policy snapshot passed into shader translation.
    pub policies: PolicySet,
    /// When `true`, requires `VK_LAYER_KHRONOS_validation` on the worker's Vulkan context.
    pub validation: bool,
    /// Optional ASCII case-insensitive substring filter for Vulkan adapter selection (`--gpu`).
    pub device_name_filter: Option<String>,
}

impl Default for VkKeplerComputeSinkConfig {
    fn default() -> Self {
        Self {
            policies: PolicySet::resolve(&[], None).effective,
            validation: cfg!(debug_assertions),
            device_name_filter: None,
        }
    }
}

/// Physical-device compute limits queried from `VkPhysicalDeviceLimits`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct ComputeDeviceLimits {
    pub(crate) work_group_count: [u32; 3],
    pub(crate) work_group_size: [u32; 3],
    pub(crate) work_group_invocations: u32,
    pub(crate) shared_memory_size: u32,
    pub(crate) sampler_mirror_clamp_to_edge: bool,
    pub(crate) sampler_filter_minmax: bool,
    pub(crate) storage_image_extended_formats: bool,
    /// What the offset of a view of a buffer's texels is a multiple of.
    pub(crate) texel_buffer_offset_align: u64,
    pub(crate) min_subgroup_size: u32,
    pub(crate) subgroup_size: u32,
    pub(crate) subgroup_supported_operations: vk::SubgroupFeatureFlags,
    pub(crate) subgroup_supported_stages: vk::ShaderStageFlags,
}

impl Default for ComputeDeviceLimits {
    fn default() -> Self {
        // Conservative Vulkan 1.3 spec guaranteed minimums before worker sync.
        Self {
            work_group_count: [65_535, 65_535, 65_535],
            work_group_size: [128, 128, 64],
            work_group_invocations: 128,
            shared_memory_size: 16_384,
            sampler_mirror_clamp_to_edge: false,
            sampler_filter_minmax: false,
            storage_image_extended_formats: false,
            texel_buffer_offset_align: 256,
            min_subgroup_size: 32,
            subgroup_size: 32,
            subgroup_supported_operations: vk::SubgroupFeatureFlags::BASIC
                | vk::SubgroupFeatureFlags::VOTE
                | vk::SubgroupFeatureFlags::BALLOT
                | vk::SubgroupFeatureFlags::SHUFFLE
                | vk::SubgroupFeatureFlags::SHUFFLE_RELATIVE,
            subgroup_supported_stages: vk::ShaderStageFlags::COMPUTE,
        }
    }
}

impl ComputeDeviceLimits {
    #[expect(
        clippy::too_many_arguments,
        reason = "each argument is one VkPhysicalDeviceLimits field"
    )]
    pub(crate) fn from_vk_limits(
        limits: &vk::PhysicalDeviceLimits,
        sampler_mirror_clamp_to_edge: bool,
        sampler_filter_minmax: bool,
        storage_image_extended_formats: bool,
        min_subgroup_size: u32,
        subgroup_size: u32,
        subgroup_supported_operations: vk::SubgroupFeatureFlags,
        subgroup_supported_stages: vk::ShaderStageFlags,
    ) -> Self {
        Self {
            work_group_count: limits.max_compute_work_group_count,
            work_group_size: limits.max_compute_work_group_size,
            work_group_invocations: limits.max_compute_work_group_invocations,
            shared_memory_size: limits.max_compute_shared_memory_size,
            sampler_mirror_clamp_to_edge,
            sampler_filter_minmax,
            storage_image_extended_formats,
            texel_buffer_offset_align: limits.min_texel_buffer_offset_alignment,
            min_subgroup_size,
            subgroup_size,
            subgroup_supported_operations,
            subgroup_supported_stages,
        }
    }
}

#[cfg(test)]
pub(crate) fn validate_compute_dispatch_limits(
    qmd: &QmdDescriptor,
    limits: &ComputeDeviceLimits,
) -> Result<(), GpuExecError> {
    validate_compute_dispatch_limits_with_indirect(qmd, limits, false)
}

pub(crate) fn validate_compute_dispatch_limits_with_indirect(
    qmd: &QmdDescriptor,
    limits: &ComputeDeviceLimits,
    is_indirect: bool,
) -> Result<(), GpuExecError> {
    let grid = qmd.cta_raster_dim;
    let block = qmd.cta_thread_dim;
    if (!is_indirect && grid.contains(&0)) || block.contains(&0) {
        return Err(GpuExecError::InvalidSurface(
            "kepler_compute_zero_dispatch_dim",
        ));
    }
    if !is_indirect {
        for (&g, &max_g) in grid.iter().zip(limits.work_group_count.iter()) {
            if g > max_g {
                return Err(GpuExecError::UnsupportedOp {
                    op: "kepler_compute_grid_exceeds_device_limit",
                });
            }
        }
    }
    let mut invocations = 1u32;
    for (&b, &max_b) in block.iter().zip(limits.work_group_size.iter()) {
        let b_u32 = u32::from(b);
        if b_u32 > max_b {
            return Err(GpuExecError::UnsupportedOp {
                op: "kepler_compute_block_exceeds_device_limit",
            });
        }
        invocations = invocations
            .checked_mul(b_u32)
            .ok_or(GpuExecError::UnsupportedOp {
                op: "kepler_compute_block_exceeds_device_limit",
            })?;
    }
    if invocations > limits.work_group_invocations {
        return Err(GpuExecError::UnsupportedOp {
            op: "kepler_compute_block_exceeds_device_limit",
        });
    }
    if qmd.shared_memory_size > limits.shared_memory_size {
        return Err(GpuExecError::UnsupportedOp {
            op: "kepler_compute_shared_mem_exceeds_device_limit",
        });
    }
    Ok(())
}

pub(crate) fn synthesize_compute_header(qmd: &QmdDescriptor) -> MaxwellHeader {
    let mut raw = [0u8; MAXWELL_HEADER_BYTES];
    raw[0..2].copy_from_slice(&qmd.cta_thread_dim[0].to_le_bytes());
    raw[2..4].copy_from_slice(&qmd.cta_thread_dim[1].to_le_bytes());
    raw[4..6].copy_from_slice(&qmd.cta_thread_dim[2].to_le_bytes());
    raw[8..12].copy_from_slice(&qmd.shared_memory_size.to_le_bytes());
    let local_mem = u64::from(qmd.shader_local_memory_low_size)
        .saturating_add(u64::from(qmd.shader_local_memory_high_size));
    MaxwellHeader {
        sph_type: MaxwellSphType::Vtg,
        version: 3,
        stage: ShaderStage::Compute,
        mrt_enable: false,
        kills_pixels: false,
        does_global_store: true,
        sass_version: 1,
        does_load_or_store: true,
        does_fp64: false,
        local_memory_size: local_mem,
        local_memory_crs_size: qmd.shader_local_memory_crs_size,
        imap_position_mask: 0,
        omap_position_mask: 0,
        vtg_imap_generic: [0; 32],
        vtg_omap_generic: [0; 32],
        ps_imap_generic: [0; 32],
        ps_omap_target: 0,
        ps_omap_sample_mask: false,
        ps_omap_depth: false,
        gs_output_topology_raw: 0,
        gs_max_output_vertices: 0,
        gs_threads_per_input_primitive: 0,
        raw,
    }
}

/// What names the translation of `code` for `qmd`: all that it is made of.
fn compute_disk_key(
    code: &[u8],
    header: &MaxwellHeader,
    config: &TranslateConfig,
) -> ShaderCacheKey {
    // The translator takes these from the launch, and the key of a graphics shader knows nothing
    // of them.
    let mut launch = Vec::with_capacity(MAXWELL_HEADER_BYTES + 12);
    launch.extend_from_slice(&header.raw);
    launch.extend_from_slice(&header.local_memory_size.to_le_bytes());
    launch.extend_from_slice(&header.local_memory_crs_size.to_le_bytes());
    ShaderCacheKey::compute_for_config(code, ShaderStage::Compute, &launch, config)
}

/// Translates `code`, unless `disk` has it from a run before this one.
fn translate_compute(
    disk: Option<&ShaderDiskCache>,
    code: &[u8],
    qmd: &QmdDescriptor,
    config: &TranslateConfig,
) -> Result<TranslateResult, ShaderError> {
    let header = synthesize_compute_header(qmd);
    let disk = disk.map(|disk| (disk, compute_disk_key(code, &header, config)));
    if let Some((disk, key)) = &disk
        && let Some(kept) = disk.load(key, code)
    {
        return Ok(kept);
    }
    let made = match config.isa {
        ShaderIsa::Maxwell => translate_maxwell_parts(&header, code, config),
        ShaderIsa::Ampere => {
            translate_ampere_compute_to_spirv(code, header.local_memory_size, config)
        }
    }?;
    if let Some((disk, key)) = disk {
        disk.add(key, code, &made);
    }
    Ok(made)
}

pub(crate) fn validate_compute_shader_resources(
    resources: &ResourceInfo,
    caps: &ShaderDeviceCaps,
    limits: &ComputeDeviceLimits,
) -> Result<(), GpuExecError> {
    if !resources.ssbos.is_empty() && !caps.supports_robust_buffer_access2 {
        return Err(GpuExecError::UnsupportedOp {
            op: "kepler_compute_ssbo_requires_robust_buffer_access2",
        });
    }
    let shader_shared_bytes = u64::from(resources.shared_mem_words).saturating_mul(4);
    if shader_shared_bytes > u64::from(limits.shared_memory_size) {
        return Err(GpuExecError::UnsupportedOp {
            op: "kepler_compute_shared_mem_exceeds_device_limit",
        });
    }
    Ok(())
}

pub(crate) fn format_compute_tic_view_diagnostic(
    kind: &str,
    tic: &TicDescriptor,
    decoded: &TicDecodedData,
) -> String {
    format!(
        "kepler_compute_unsupported_tic_view ({kind}): target={:?} aspect={:?} mip_levels={} res_min_mip_level={} max_mip_level={} base_layer={} array_layers={} dims={}x{}x{} format=0x{:02x} vk_format={:?} header={:?}",
        decoded.target,
        decoded.aspect,
        decoded.mip_levels,
        tic.res_min_mip_level,
        tic.max_mip_level,
        tic.base_layer,
        decoded.array_layers,
        decoded.width,
        decoded.height,
        decoded.depth,
        tic.format.raw(),
        decoded.vk_format,
        tic.header_version,
    )
}

/// Validates a decoded TIC view for read-only compute sampling (supports 1D/1DArray/2D/2DArray/
/// 3D/Cube/CubeArray, multi-mip, `res_min_mip_level > 0`, `base_layer > 0`, and `COLOR`/`DEPTH`
/// aspects; rejects MSAA targets and unsupported aspects).
pub(crate) fn validate_compute_tic_view(
    _tic: &TicDescriptor,
    decoded: &TicDecodedData,
) -> Result<(), GpuExecError> {
    let supported_target = matches!(
        decoded.target,
        TexTarget::Color1D
            | TexTarget::ColorArray1D
            | TexTarget::Color2D
            | TexTarget::ColorArray2D
            | TexTarget::Color3D
            | TexTarget::ColorCube
            | TexTarget::ColorArrayCube
    );
    let supported_aspect = decoded.aspect == vk::ImageAspectFlags::COLOR
        || decoded.aspect == vk::ImageAspectFlags::DEPTH;
    if !supported_target
        || !supported_aspect
        || decoded.mip_levels == 0
        || decoded.array_layers == 0
    {
        return Err(GpuExecError::UnsupportedOp {
            op: "kepler_compute_unsupported_tic_view",
        });
    }
    Ok(())
}

/// Validates a decoded TIC view for storage image read/write access (requires `COLOR` aspect,
/// compatible dimensionality for `dim`, non-MSAA target, and mip 0 / layer 0 for Pitch layout).
pub(crate) fn validate_storage_image_tic_view(
    dim: StorageImageDim,
    tic: &TicDescriptor,
    decoded: &TicDecodedData,
) -> Result<(), GpuExecError> {
    if decoded.aspect != vk::ImageAspectFlags::COLOR || decoded.mip_levels == 0 {
        return Err(GpuExecError::UnsupportedOp {
            op: "kepler_compute_unsupported_tic_view",
        });
    }
    if tic.header_version == TicHeaderVersion::Pitch
        && (tic.res_min_mip_level != 0 || tic.base_layer != 0)
    {
        return Err(GpuExecError::UnsupportedOp {
            op: "kepler_compute_unsupported_tic_view",
        });
    }
    let dim_ok = match dim {
        StorageImageDim::Dim1D => {
            matches!(decoded.target, TexTarget::Color1D | TexTarget::ColorArray1D)
        }
        StorageImageDim::Array1D => {
            matches!(decoded.target, TexTarget::Color1D | TexTarget::ColorArray1D)
        }
        StorageImageDim::Dim2D | StorageImageDim::Array2D => matches!(
            decoded.target,
            TexTarget::Color2D
                | TexTarget::ColorArray2D
                | TexTarget::ColorCube
                | TexTarget::ColorArrayCube
        ),
        StorageImageDim::Dim3D => decoded.target == TexTarget::Color3D,
        StorageImageDim::Buffer1D => false,
    };
    if !dim_ok {
        return Err(GpuExecError::UnsupportedOp {
            op: "kepler_compute_unsupported_tic_view",
        });
    }
    Ok(())
}

/// Maps an sRGB Vulkan format to its linear storage-compatible twin because Vulkan forbids
/// `VK_IMAGE_USAGE_STORAGE_BIT` on sRGB formats while Tegra `SULD`/`SUST` accesses raw bytes.
#[must_use]
pub(crate) const fn storage_image_linear_vk_format(vk_format: vk::Format) -> vk::Format {
    match vk_format {
        vk::Format::R8G8B8A8_SRGB => vk::Format::R8G8B8A8_UNORM,
        vk::Format::B8G8R8A8_SRGB => vk::Format::B8G8R8A8_UNORM,
        other => other,
    }
}

/// Returns bytes-per-texel for all standard Vulkan storage-image-compatible linear formats
/// (1/2/4/8/16 BPP), or `None` for formats that cannot be bound as a `STORAGE_IMAGE`.
#[must_use]
pub(crate) const fn storage_image_format_bpp(vk_format: vk::Format) -> Option<u32> {
    match vk_format {
        vk::Format::R8_UNORM | vk::Format::R8_SNORM | vk::Format::R8_UINT | vk::Format::R8_SINT => {
            Some(1)
        }
        vk::Format::R8G8_UNORM
        | vk::Format::R8G8_SNORM
        | vk::Format::R8G8_UINT
        | vk::Format::R8G8_SINT
        | vk::Format::R16_SFLOAT
        | vk::Format::R16_UNORM
        | vk::Format::R16_SNORM
        | vk::Format::R16_UINT
        | vk::Format::R16_SINT => Some(2),
        vk::Format::R8G8B8A8_UNORM
        | vk::Format::R8G8B8A8_SNORM
        | vk::Format::R8G8B8A8_UINT
        | vk::Format::R8G8B8A8_SINT
        | vk::Format::B8G8R8A8_UNORM
        | vk::Format::R16G16_SFLOAT
        | vk::Format::R16G16_UNORM
        | vk::Format::R16G16_SNORM
        | vk::Format::R16G16_UINT
        | vk::Format::R16G16_SINT
        | vk::Format::R32_SFLOAT
        | vk::Format::R32_UINT
        | vk::Format::R32_SINT
        | vk::Format::B10G11R11_UFLOAT_PACK32
        | vk::Format::A2B10G10R10_UNORM_PACK32
        | vk::Format::A2B10G10R10_UINT_PACK32 => Some(4),
        vk::Format::R16G16B16A16_SFLOAT
        | vk::Format::R16G16B16A16_UNORM
        | vk::Format::R16G16B16A16_SNORM
        | vk::Format::R16G16B16A16_UINT
        | vk::Format::R16G16B16A16_SINT
        | vk::Format::R32G32_SFLOAT
        | vk::Format::R32G32_UINT
        | vk::Format::R32G32_SINT => Some(8),
        vk::Format::R32G32B32A32_SFLOAT
        | vk::Format::R32G32B32A32_UINT
        | vk::Format::R32G32B32A32_SINT => Some(16),
        _ => None,
    }
}

pub(crate) fn validate_storage_image_format_compat_with_caps(
    shader_fmt: StorageImageFormat,
    vk_format: vk::Format,
    extended_formats_supported: bool,
) -> Result<u32, GpuExecError> {
    let vk_format = storage_image_linear_vk_format(vk_format);
    if shader_fmt.needs_extended_formats() && !extended_formats_supported {
        return Err(GpuExecError::UnsupportedOp {
            op: "kepler_compute_storage_image_extended_format",
        });
    }
    match (shader_fmt, vk_format) {
        (StorageImageFormat::Unknown, fmt) => {
            storage_image_format_bpp(fmt).ok_or(GpuExecError::UnsupportedOp {
                op: "kepler_compute_storage_image_format",
            })
        }
        (StorageImageFormat::R8ui, vk::Format::R8_UINT)
        | (StorageImageFormat::R8i, vk::Format::R8_SINT) => Ok(1),
        (StorageImageFormat::R16ui, vk::Format::R16_UINT)
        | (StorageImageFormat::R16i, vk::Format::R16_SINT) => Ok(2),
        (StorageImageFormat::Rgba8, vk::Format::R8G8B8A8_UNORM | vk::Format::B8G8R8A8_UNORM)
        | (StorageImageFormat::R32f, vk::Format::R32_SFLOAT)
        | (StorageImageFormat::R32ui, vk::Format::R32_UINT)
        | (StorageImageFormat::R32i, vk::Format::R32_SINT) => Ok(4),
        (StorageImageFormat::Rgba16f, vk::Format::R16G16B16A16_SFLOAT)
        | (StorageImageFormat::Rg32ui, vk::Format::R32G32_UINT) => Ok(8),
        (StorageImageFormat::Rgba32f, vk::Format::R32G32B32A32_SFLOAT)
        | (StorageImageFormat::Rgba32ui, vk::Format::R32G32B32A32_UINT) => Ok(16),
        _ => Err(GpuExecError::UnsupportedOp {
            op: "kepler_compute_storage_image_format",
        }),
    }
}

/// The format in which a shader sees a storage image that holds `vk_format`, and the bytes of a
/// texel.
///
/// Raw accesses (`SULD.D`, `SUST.D` and atomics) move the bits of a texel, whatever they stand for,
/// so they work on every format of their size.
pub(crate) fn storage_image_view_format(
    shader_fmt: StorageImageFormat,
    vk_format: vk::Format,
    extended_formats_supported: bool,
) -> Result<(vk::Format, u32), GpuExecError> {
    let linear = storage_image_linear_vk_format(vk_format);
    let raw = match shader_fmt {
        StorageImageFormat::R8ui => Some(vk::Format::R8_UINT),
        StorageImageFormat::R8i => Some(vk::Format::R8_SINT),
        StorageImageFormat::R16ui => Some(vk::Format::R16_UINT),
        StorageImageFormat::R16i => Some(vk::Format::R16_SINT),
        StorageImageFormat::R32ui => Some(vk::Format::R32_UINT),
        StorageImageFormat::R32i => Some(vk::Format::R32_SINT),
        StorageImageFormat::Rg32ui => Some(vk::Format::R32G32_UINT),
        StorageImageFormat::Rgba32ui => Some(vk::Format::R32G32B32A32_UINT),
        StorageImageFormat::Unknown
        | StorageImageFormat::R32f
        | StorageImageFormat::Rgba16f
        | StorageImageFormat::Rgba32f
        | StorageImageFormat::Rgba8 => None,
    };
    let view = raw
        .filter(|&raw| storage_image_format_bpp(raw) == storage_image_format_bpp(linear))
        .unwrap_or(linear);
    let bpp = validate_storage_image_format_compat_with_caps(
        shader_fmt,
        view,
        extended_formats_supported,
    )?;
    Ok((view, bpp))
}

#[cfg(test)]
pub(crate) fn validate_storage_image_format_compat(
    shader_fmt: StorageImageFormat,
    vk_format: vk::Format,
) -> Result<u32, GpuExecError> {
    validate_storage_image_format_compat_with_caps(shader_fmt, vk_format, true)
}

pub(crate) struct ResolvedStorageImageSlice {
    pub(crate) target: TexTarget,
    pub(crate) width: u32,
    pub(crate) height: u32,
    pub(crate) depth: u32,
    pub(crate) array_layers: u32,
    pub(crate) guest_va: GpuVAddr,
    pub(crate) layer_stride: u64,
    pub(crate) slice_footprint: u64,
    pub(crate) slice_ranges: Vec<GpuVAddrRange>,
    pub(crate) block_height_log2: u8,
    pub(crate) block_depth_log2: u8,
    pub(crate) slice_byte_len: usize,
}

/// Computes exact mip-level / array-layer guest VA layout and linear byte length for a storage
/// image bound at `(res_min_mip_level, base_layer)` across 1D/1DArray/2D/2DArray/3D targets.
pub(crate) fn resolve_storage_image_slice_layout(
    dim: StorageImageDim,
    tic: &TicDescriptor,
    decoded: &TicDecodedData,
    bpp: u32,
) -> Result<ResolvedStorageImageSlice, GpuExecError> {
    let (target, is_1d, is_3d, array_layers, depth) = match dim {
        StorageImageDim::Dim1D => (TexTarget::Color1D, true, false, 1u32, 1u32),
        StorageImageDim::Array1D => (
            TexTarget::ColorArray1D,
            true,
            false,
            decoded.array_layers.max(1),
            1u32,
        ),
        StorageImageDim::Dim2D => (TexTarget::Color2D, false, false, 1u32, 1u32),
        StorageImageDim::Array2D => (
            TexTarget::ColorArray2D,
            false,
            false,
            decoded.array_layers.max(1),
            1u32,
        ),
        StorageImageDim::Dim3D => (TexTarget::Color3D, false, true, 1u32, decoded.depth.max(1)),
        StorageImageDim::Buffer1D => {
            return Err(GpuExecError::UnsupportedOp {
                op: "kepler_compute_storage_image_dim",
            });
        }
    };
    let width = decoded.width.max(1);
    let height = if is_1d { 1 } else { decoded.height.max(1) };
    let row_bytes = width.checked_mul(bpp).ok_or(GpuExecError::InvalidSurface(
        "kepler_compute_storage_image_overflow",
    ))?;
    let slice_byte_len = usize::try_from(row_bytes)
        .ok()
        .and_then(|r| r.checked_mul(usize::try_from(height).ok()?))
        .and_then(|s| s.checked_mul(usize::try_from(depth).ok()?))
        .and_then(|s| s.checked_mul(usize::try_from(array_layers).ok()?))
        .ok_or(GpuExecError::InvalidSurface(
            "kepler_compute_storage_image_overflow",
        ))?;
    check_surface_limit(slice_byte_len)?;

    if tic.header_version == TicHeaderVersion::Pitch {
        let footprint = compute_tic_guest_footprint(tic, row_bytes, height)?;
        let footprint_usize = usize::try_from(footprint)
            .map_err(|_| GpuExecError::InvalidSurface("kepler_compute_storage_image_overflow"))?;
        check_surface_limit(footprint_usize)?;
        let slice_range = GpuVAddrRange::new(tic.address, ByteLen::new(footprint.max(1)))
            .map_err(|_| GpuExecError::InvalidSurface("kepler_compute_storage_image_overflow"))?;
        return Ok(ResolvedStorageImageSlice {
            target,
            width,
            height,
            depth,
            array_layers,
            guest_va: tic.address,
            layer_stride: footprint,
            slice_footprint: footprint,
            slice_ranges: vec![slice_range],
            block_height_log2: 0,
            block_depth_log2: 0,
            slice_byte_len,
        });
    }

    let (min_mip, total_mips) = if tic.texture_type == TextureType::Texture2DNoMipmap {
        (0u32, 1u32)
    } else {
        (
            u32::from(tic.res_min_mip_level.min(tic.max_mip_level)),
            u32::from(tic.max_mip_level).saturating_add(1),
        )
    };
    let (mips, layer_stride) = compute_block_linear_mip_layout_with_tile_width(
        tic.width,
        tic.height,
        tic.depth,
        1,
        1,
        bpp,
        tic.block_size_log2[1],
        tic.block_size_log2[2],
        tic.tile_width_in_gobs,
        is_1d,
        is_3d,
        total_mips,
    )?;
    let mip =
        *mips
            .get(usize::try_from(min_mip).unwrap_or(0))
            .ok_or(GpuExecError::InvalidSurface(
                "kepler_compute_storage_image_overflow",
            ))?;
    // `tic.address` already names the view's first layer; `base_layer` locates that layer inside
    // the parent image and must not be added again (Vibeden `image_info.h` TextureImageAddress).
    let base_rel = mip.offset;
    let guest_va =
        tic.address
            .checked_add(ByteLen::new(base_rel))
            .ok_or(GpuExecError::InvalidSurface(
                "kepler_compute_storage_image_overflow",
            ))?;
    let foot_usize = usize::try_from(mip.footprint)
        .map_err(|_| GpuExecError::InvalidSurface("kepler_compute_storage_image_overflow"))?;
    check_surface_limit(foot_usize)?;
    // Emit one exact range per array layer at mip `min_mip` so sibling mip levels in other layers
    // of a cubemap / 2D-array allocation do not falsely overlap this storage image slice.
    let mut slice_ranges = Vec::with_capacity(usize::try_from(array_layers).unwrap_or(1));
    for layer in 0..array_layers {
        let layer_off =
            u64::from(layer)
                .checked_mul(layer_stride)
                .ok_or(GpuExecError::InvalidSurface(
                    "kepler_compute_storage_image_overflow",
                ))?;
        let layer_va =
            guest_va
                .checked_add(ByteLen::new(layer_off))
                .ok_or(GpuExecError::InvalidSurface(
                    "kepler_compute_storage_image_overflow",
                ))?;
        let range = GpuVAddrRange::new(layer_va, ByteLen::new(mip.footprint.max(1)))
            .map_err(|_| GpuExecError::InvalidSurface("kepler_compute_storage_image_overflow"))?;
        slice_ranges.push(range);
    }
    Ok(ResolvedStorageImageSlice {
        target,
        width,
        height,
        depth,
        array_layers,
        guest_va,
        layer_stride,
        slice_footprint: mip.footprint,
        slice_ranges,
        block_height_log2: mip.height_log2,
        block_depth_log2: mip.depth_log2,
        slice_byte_len,
    })
}

pub(crate) fn compute_tic_guest_footprint(
    tic: &TicDescriptor,
    row_bytes: u32,
    height: u32,
) -> Result<u64, GpuExecError> {
    if tic.header_version == TicHeaderVersion::Pitch {
        if tic.pitch_bytes < row_bytes {
            return Err(GpuExecError::InvalidSurface(
                "kepler_compute_storage_image_pitch",
            ));
        }
        u64::from(tic.pitch_bytes)
            .checked_mul(u64::from(height))
            .ok_or(GpuExecError::InvalidSurface(
                "kepler_compute_storage_image_overflow",
            ))
    } else {
        block_linear_footprint_bytes(row_bytes, height, 1, tic.block_size_log2[1], 0)
            .map(ByteLen::get)
            .map_err(|_| GpuExecError::InvalidSurface("kepler_compute_storage_image_swizzle"))
    }
}

fn sampler_uses_mirror_clamp(sampler: &Maxwell3dSamplerConfig) -> bool {
    sampler.address_u == Maxwell3dAddressMode::MirrorClampToEdge
        || sampler.address_v == Maxwell3dAddressMode::MirrorClampToEdge
        || sampler.address_w == Maxwell3dAddressMode::MirrorClampToEdge
}

/// Bytes of constant buffer needed to read the texture handle at `cbuf_byte_offset`.
fn handle_end(cbuf_byte_offset: u32) -> u32 {
    let (first, second) = handle_word_offsets(cbuf_byte_offset);
    first.max(second.unwrap_or(0)).saturating_add(4)
}

pub(crate) fn collect_required_compute_cbuf_slots_inline(
    cbufs: &[CbufBinding],
    ssbos: &[viberden_shader::SsboBinding],
    textures: &[Texture2dBinding],
    storage_images: &[StorageImageBinding],
    bindless_cb_slot: u32,
) -> ([u32; 8], Vec<(u32, u32)>) {
    let mut slots8 = [0u32; 8];
    let mut extra: Vec<(u32, u32)> = Vec::new();
    let mut add_slot = |slot: u32, min_bytes: u32| {
        let min_bytes = min_bytes.max(1);
        if let Ok(idx) = usize::try_from(slot)
            && let Some(entry) = slots8.get_mut(idx)
        {
            *entry = (*entry).max(min_bytes);
        } else if let Some((_, existing)) = extra.iter_mut().find(|(s, _)| *s == slot) {
            *existing = (*existing).max(min_bytes);
        } else {
            extra.push((slot, min_bytes));
        }
    };
    for cb in cbufs {
        add_slot(cb.binding, cb.max_byte_offset.saturating_add(4).max(16));
    }
    for ssbo in ssbos {
        let (pointer_offset, _) = split_table_entry(ssbo.cbuf_byte_offset);
        add_slot(ssbo.cbuf_binding, pointer_offset.saturating_add(8));
    }
    for tex in textures {
        add_slot(
            tex.cbuf_binding.unwrap_or(bindless_cb_slot),
            handle_end(tex.cbuf_byte_offset),
        );
    }
    for img in storage_images {
        add_slot(
            img.handle.cbuf_binding.unwrap_or(bindless_cb_slot),
            handle_end(img.handle.cbuf_byte_offset),
        );
    }
    (slots8, extra)
}

pub(crate) fn collect_required_compute_cbuf_slots(
    cbufs: &[CbufBinding],
    ssbos: &[viberden_shader::SsboBinding],
    textures: &[Texture2dBinding],
    storage_images: &[StorageImageBinding],
    bindless_cb_slot: u32,
) -> Vec<(u32, u32)> {
    let mut slots: Vec<(u32, u32)> = Vec::new();
    let mut add_slot = |slot: u32, min_bytes: u32| {
        if let Some((_, existing)) = slots.iter_mut().find(|(s, _)| *s == slot) {
            *existing = (*existing).max(min_bytes);
        } else {
            slots.push((slot, min_bytes));
        }
    };
    for cb in cbufs {
        add_slot(cb.binding, cb.max_byte_offset.saturating_add(4).max(16));
    }
    for ssbo in ssbos {
        let (pointer_offset, _) = split_table_entry(ssbo.cbuf_byte_offset);
        add_slot(ssbo.cbuf_binding, pointer_offset.saturating_add(8));
    }
    for tex in textures {
        add_slot(
            tex.cbuf_binding.unwrap_or(bindless_cb_slot),
            handle_end(tex.cbuf_byte_offset),
        );
    }
    for img in storage_images {
        add_slot(
            img.handle.cbuf_binding.unwrap_or(bindless_cb_slot),
            handle_end(img.handle.cbuf_byte_offset),
        );
    }
    slots
}

#[cfg(test)]
fn fetch_compute_cbufs(
    resources: &viberden_shader::ResourceInfo,
    bindless_cb_slot: u32,
    qmd_cbufs: &[QmdConstBuffer; 8],
    bus: &mut dyn GpuMemoryBus,
) -> Result<Vec<(ShaderStage, u32, Vec<u8>)>, GpuExecError> {
    fetch_compute_cbufs_with_counter(resources, bindless_cb_slot, qmd_cbufs, bus, None)
}

pub(crate) fn fetch_compute_cbufs_with_counter(
    resources: &viberden_shader::ResourceInfo,
    bindless_cb_slot: u32,
    qmd_cbufs: &[QmdConstBuffer; 8],
    bus: &mut dyn GpuMemoryBus,
    mut zero_cbuf_counter: Option<&mut u64>,
) -> Result<Vec<(ShaderStage, u32, Vec<u8>)>, GpuExecError> {
    let needed = collect_required_compute_cbuf_slots(
        &resources.cbufs,
        &resources.ssbos,
        &resources.textures_2d,
        &resources.storage_images,
        bindless_cb_slot,
    );
    let dynamic_mask = resources.dynamic_cbuf_mask;
    let mut out = Vec::with_capacity(needed.len());
    for (slot, min_bytes) in needed {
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
                .unwrap_or(MAX_COMPUTE_CBUF_BYTES)
                .clamp(16, MAX_COMPUTE_CBUF_BYTES);
            out.push((ShaderStage::Compute, slot, vec![0u8; clamped_len]));
            continue;
        };
        let is_dynamic = ((dynamic_mask >> slot) & 1) != 0;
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
        let clamped_len = usize::try_from(buf_len)
            .unwrap_or(MAX_COMPUTE_CBUF_BYTES)
            .clamp(16, MAX_COMPUTE_CBUF_BYTES);
        let read_len = usize::try_from(requested)
            .unwrap_or(clamped_len)
            .min(clamped_len);
        let mut data = vec![0u8; clamped_len];
        if read_len > 0
            && let Some(dst) = data.get_mut(..read_len)
        {
            // The bound size may run past the guest's mapping; those bytes read as zero.
            let zeroed = bus.read_gpu_zero_unmapped(cb.address, dst)?;
            if zeroed > 0
                && let Some(c) = zero_cbuf_counter.as_deref_mut()
            {
                *c = c.saturating_add(1);
            }
        }
        out.push((ShaderStage::Compute, slot, data));
    }
    Ok(out)
}

pub(crate) fn read_u32_from_cbufs<B: AsRef<[u8]>>(
    cbufs: &[(ShaderStage, u32, B)],
    slot: u32,
    byte_offset: u32,
) -> Result<u32, GpuExecError> {
    let data = cbufs
        .iter()
        .find(|(_, s, _)| *s == slot)
        .map(|(_, _, b)| b.as_ref())
        .ok_or(GpuExecError::InvalidSurface("kepler_compute_missing_cbuf"))?;
    let off = usize::try_from(byte_offset)
        .map_err(|_| GpuExecError::InvalidSurface("kepler_compute_cbuf_oob"))?;
    let end = off
        .checked_add(4)
        .ok_or(GpuExecError::InvalidSurface("kepler_compute_cbuf_oob"))?;
    let slice = data
        .get(off..end)
        .ok_or(GpuExecError::InvalidSurface("kepler_compute_cbuf_oob"))?;
    let arr: [u8; 4] = slice
        .try_into()
        .map_err(|_| GpuExecError::InvalidSurface("kepler_compute_cbuf_oob"))?;
    Ok(u32::from_le_bytes(arr))
}

pub(crate) fn read_pool_descriptor_words(
    pool_base: GpuVAddr,
    pool_limit: u32,
    index: u32,
    bus: &mut dyn GpuMemoryBus,
) -> Result<[u32; 8], GpuExecError> {
    if pool_base.get() == 0 || index > pool_limit {
        return Err(GpuExecError::InvalidSurface(
            "kepler_compute_descriptor_pool_oob",
        ));
    }
    let byte_off = u64::from(index).saturating_mul(32);
    let va = pool_base
        .get()
        .checked_add(byte_off)
        .ok_or(GpuExecError::InvalidSurface(
            "kepler_compute_descriptor_pool_oob",
        ))?;
    let mut raw = [0u8; 32];
    bus.read_gpu(GpuVAddr::new(va), &mut raw)?;
    let mut words = [0u32; 8];
    for (i, dst) in words.iter_mut().enumerate() {
        let start = i.saturating_mul(4);
        let end = start.saturating_add(4);
        let chunk = raw.get(start..end).ok_or(GpuExecError::InvalidSurface(
            "kepler_compute_descriptor_oob",
        ))?;
        let arr: [u8; 4] = chunk
            .try_into()
            .map_err(|_| GpuExecError::InvalidSurface("kepler_compute_descriptor_oob"))?;
        *dst = u32::from_le_bytes(arr);
    }
    Ok(words)
}

#[derive(Debug, Clone)]
pub(crate) struct ResidentStorageImagePromote {
    pub(crate) key: crate::resident_surfaces::ResidentSurfaceKey,
    /// Of the image that is made for it, if the sender knows that there is none.
    pub(crate) image_id: Option<u64>,
    pub(crate) vk_format: vk::Format,
    pub(crate) packing_meta: crate::resident_surfaces::ResidentSurfacePackingMeta,
    pub(crate) initial_pixels: Option<Vec<u8>>,
    pub(crate) region_write_epoch: Option<u64>,
    pub(crate) page_stamps: Arc<[(viberden_types::PageIndex, viberden_types::ContentEpoch)]>,
}

#[derive(Debug, Clone)]
pub(crate) struct ComputeStorageImageReq {
    pub(crate) binding: u32,
    pub(crate) target: TexTarget,
    /// True for `StorageImageDim::Buffer1D` (`OpTypeImage ... Dim=Buffer`, bound as
    /// `VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER` via `VkBufferView`).
    pub(crate) is_texel_buffer: bool,
    pub(crate) vk_format: vk::Format,
    pub(crate) width: u32,
    pub(crate) height: u32,
    pub(crate) depth: u32,
    pub(crate) array_layers: u32,
    pub(crate) writable: bool,
    pub(crate) pixels: Vec<u8>,
    pub(crate) resident_surface: Option<crate::resident_surfaces::ResidentSurfaceKey>,
    pub(crate) resident_handle: Option<viberden_types::ImageHandle>,
    pub(crate) resident_image_id: Option<u64>,
    pub(crate) promote: Option<ResidentStorageImagePromote>,
}

#[derive(Debug, Clone)]
pub(crate) struct StorageImageWriteback {
    pub(crate) binding: u32,
    pub(crate) tic: TicDescriptor,
    pub(crate) guest_va: GpuVAddr,
    pub(crate) layer_stride: u64,
    pub(crate) slice_footprint: u64,
    pub(crate) width: u32,
    pub(crate) height: u32,
    pub(crate) depth: u32,
    pub(crate) array_layers: u32,
    pub(crate) bpp: u32,
    pub(crate) block_height_log2: u8,
    pub(crate) block_depth_log2: u8,
}

/// A texture that is put together from surfaces and guest memory.
#[derive(Debug, Clone)]
pub(crate) struct ComputeMipAssembleReq {
    pub(crate) slices: Arc<[MipChainSlice]>,
    pub(crate) guest_levels: Arc<[GuestLevel]>,
    pub(crate) mip_levels: u32,
    pub(crate) array_layers: u32,
    pub(crate) cube_compatible: bool,
    pub(crate) view_type: vk::ImageViewType,
}

#[derive(Debug, Clone)]
pub(crate) struct ComputeSampledTextureReq {
    pub(crate) binding: u32,
    pub(crate) target: TexTarget,
    /// True for `TextureType::Texture1DBuffer` (`TicHeaderVersion::OneDBuffer`), bound as
    /// `VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER` via `VkBufferView`.
    pub(crate) is_texel_buffer: bool,
    pub(crate) vk_format: vk::Format,
    pub(crate) aspect: vk::ImageAspectFlags,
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
    pub(crate) pixels: Texels,
    pub(crate) metadata_only: bool,
    pub(crate) normalized_coords: bool,
    /// `DecodedTexture2d::sample_grid`.
    pub(crate) sample_grid: Option<SampleGrid>,
    pub(crate) sampler: Maxwell3dSamplerConfig,
    /// When set, binds an existing resident VRAM surface directly instead of uploading `pixels`.
    pub(crate) resident_surface: Option<crate::resident_surfaces::ResidentSurfaceKey>,
    pub(crate) resident_handle: Option<viberden_types::ImageHandle>,
    pub(crate) resident_image_id: Option<u64>,
    /// When set, puts the texture together on the GPU instead of uploading `pixels`.
    pub(crate) resident_assemble: Option<ComputeMipAssembleReq>,
    /// Non-zero content ID from `TextureCache` so static read-only textures stay VRAM-resident.
    pub(crate) content_id: u64,
    /// Where the texels of a buffer texture are when the GPU wrote them.
    pub(crate) texel_window: Option<TexelWindow>,
}

#[derive(Debug, Clone, Copy)]
pub(crate) enum ComputeRangeOrigin {
    Ssbo {
        idx: usize,
    },
    StorageImage {
        binding: u32,
        tic_va: u64,
        res_min_mip: u8,
        res_max_mip: u8,
        max_mip: u8,
        base_layer: u16,
        layer: usize,
        cbuf_slot: u32,
        cbuf_off: u32,
    },
    SampledTex {
        binding: u32,
        tic_va: u64,
        res_min_mip: u8,
        res_max_mip: u8,
        max_mip: u8,
        base_layer: u16,
        layer: usize,
        cbuf_slot: u32,
        cbuf_off: u32,
    },
}

impl fmt::Display for ComputeRangeOrigin {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match *self {
            Self::Ssbo { idx } => write!(f, "ssbo[{idx}]"),
            Self::StorageImage {
                binding,
                tic_va,
                res_min_mip,
                res_max_mip,
                max_mip,
                base_layer,
                layer,
                cbuf_slot,
                cbuf_off,
            } => write!(
                f,
                "storage_img(b={binding} tic=0x{tic_va:x} res_mips={res_min_mip}..={res_max_mip} max_mip={max_mip} base_layer={base_layer} layer={layer} cb={cbuf_slot}:0x{cbuf_off:x})"
            ),
            Self::SampledTex {
                binding,
                tic_va,
                res_min_mip,
                res_max_mip,
                max_mip,
                base_layer,
                layer,
                cbuf_slot,
                cbuf_off,
            } => write!(
                f,
                "sampled_tex(b={binding} tic=0x{tic_va:x} res_mips={res_min_mip}..={res_max_mip} max_mip={max_mip} base_layer={base_layer} layer={layer} cb={cbuf_slot}:0x{cbuf_off:x})"
            ),
        }
    }
}

pub(crate) type ComputeStorageImageFetchResult = (
    Vec<ComputeStorageImageReq>,
    Vec<StorageImageWriteback>,
    Vec<(GpuVAddrRange, bool)>,
);

#[cfg(test)]
fn fetch_compute_storage_images(
    bindings: &[StorageImageBinding],
    cbufs: &[(ShaderStage, u32, Vec<u8>)],
    snapshot: &KeplerComputeDispatchSnapshot,
    bus: &mut dyn GpuMemoryBus,
) -> Result<ComputeStorageImageFetchResult, GpuExecError> {
    fetch_compute_storage_images_diag(bindings, cbufs, snapshot, true, bus, None)
}

#[cfg(test)]
fn fetch_compute_storage_images_diag(
    bindings: &[StorageImageBinding],
    cbufs: &[(ShaderStage, u32, Vec<u8>)],
    snapshot: &KeplerComputeDispatchSnapshot,
    extended_formats_supported: bool,
    bus: &mut dyn GpuMemoryBus,
    last_err: Option<&mut Option<String>>,
) -> Result<ComputeStorageImageFetchResult, GpuExecError> {
    fetch_compute_storage_images_inner(
        bindings,
        cbufs,
        snapshot,
        extended_formats_supported,
        bus,
        last_err,
        None,
    )
}

pub(crate) enum ResidentStorageMatch {
    Existing {
        key: crate::resident_surfaces::ResidentSurfaceKey,
        handle: Option<viberden_types::ImageHandle>,
        image_id: Option<u64>,
    },
    Promote {
        key: crate::resident_surfaces::ResidentSurfaceKey,
        packing_meta: crate::resident_surfaces::ResidentSurfacePackingMeta,
        need_initial_pixels: bool,
        region_write_epoch: Option<u64>,
        page_stamps: Arc<[(viberden_types::PageIndex, viberden_types::ContentEpoch)]>,
    },
    /// Other images have its bytes, and the caller gives them to it before it asks again.
    AfterHandOver,
}

pub(crate) type ResidentStorageMatcher<'a> = dyn FnMut(
        &TicDescriptor,
        &ResolvedStorageImageSlice,
        u32,
        vk::Format,
        bool,
        &mut dyn GpuMemoryBus,
    ) -> Result<Option<ResidentStorageMatch>, GpuExecError>
    + 'a;

fn fetch_compute_storage_images_inner(
    bindings: &[StorageImageBinding],
    cbufs: &[(ShaderStage, u32, Vec<u8>)],
    snapshot: &KeplerComputeDispatchSnapshot,
    extended_formats_supported: bool,
    bus: &mut dyn GpuMemoryBus,
    last_err: Option<&mut Option<String>>,
    origins: Option<&mut Vec<ComputeRangeOrigin>>,
) -> Result<ComputeStorageImageFetchResult, GpuExecError> {
    fetch_compute_storage_images_with_resident(
        bindings,
        cbufs,
        snapshot,
        extended_formats_supported,
        bus,
        last_err,
        origins,
        None,
        &[],
        None,
    )
    .map(Option::unwrap_or_default)
}

#[expect(
    clippy::too_many_arguments,
    reason = "fetches compute storage images with optional resident VRAM surface matcher"
)]
#[expect(
    clippy::too_many_lines,
    reason = "one pass per storage image from TIC to resident surface or upload"
)]
/// `None` when `resident_matcher` wants to be asked again.
pub(crate) fn fetch_compute_storage_images_with_resident<B: AsRef<[u8]>>(
    bindings: &[StorageImageBinding],
    cbufs: &[(ShaderStage, u32, B)],
    snapshot: &KeplerComputeDispatchSnapshot,
    extended_formats_supported: bool,
    bus: &mut dyn GpuMemoryBus,
    mut last_err: Option<&mut Option<String>>,
    mut origins: Option<&mut Vec<ComputeRangeOrigin>>,
    mut resident_matcher: Option<&mut ResidentStorageMatcher<'_>>,
    in_buffers: &[u32],
    mut desc_cache: Option<&mut crate::maxwell_3d_sink::descriptor_cache::ComputeDescCache<'_>>,
) -> Result<Option<ComputeStorageImageFetchResult>, GpuExecError> {
    let mut reqs = Vec::with_capacity(bindings.len());
    let mut writebacks = Vec::new();
    let mut ranges: Vec<(GpuVAddrRange, bool)> = Vec::with_capacity(bindings.len());

    for img in bindings {
        let cb_slot = img.handle.cbuf_binding.unwrap_or(snapshot.bindless_cb_slot);
        let handle_word = read_handle(img.handle.cbuf_byte_offset, |offset| {
            read_u32_from_cbufs(cbufs, cb_slot, offset)
        })?;
        let tic_index = handle_word & 0x000F_FFFF;
        let cached_tic = if let Some(dc) = desc_cache.as_deref_mut()
            && snapshot.tex_header_pool.address.get() != 0
            && tic_index <= snapshot.tex_header_pool.limit
        {
            dc.get_tic(
                viberden_gpu_core::maxwell::Maxwell3dDescriptorPool {
                    address: snapshot.tex_header_pool.address,
                    limit: snapshot.tex_header_pool.limit,
                },
                tic_index,
                bus,
                last_err.as_deref_mut(),
            )?
        } else {
            None
        };
        let tic = match cached_tic {
            Some(Some((t, _))) => t,
            Some(None) => {
                reqs.push(make_null_compute_storage_image(img));
                continue;
            }
            None => {
                let tic_words = read_pool_descriptor_words(
                    snapshot.tex_header_pool.address,
                    snapshot.tex_header_pool.limit,
                    tic_index,
                    bus,
                )?;
                if TicDescriptor::is_null_header(&tic_words) {
                    reqs.push(make_null_compute_storage_image(img));
                    continue;
                }
                match TicDescriptor::decode(tic_words) {
                    Ok(t) => t,
                    Err(_) if crate::maxwell_3d_sink::tic_raw_address_is_unmapped(&tic_words, bus) => {
                        reqs.push(make_null_compute_storage_image(img));
                        continue;
                    }
                    Err(spec_err) => {
                        if let Some(slot) = last_err.as_deref_mut() {
                            *slot = Some(format!(
                                "kepler_compute_invalid_tic_descriptor (storage_image): {spec_err:?} tic_index={tic_index} words={tic_words:08x?}"
                            ));
                        }
                        return Err(GpuExecError::InvalidSurface(
                            "kepler_compute_invalid_tic_descriptor",
                        ));
                    }
                }
            }
        };
        if tic_format_info(tic.format).is_none_or(|i| i.is_compressed) {
            if let Some(slot) = last_err.as_deref_mut() {
                *slot = Some(format!(
                    "kepler_compute_storage_image_format: compressed/unknown TIC format=0x{:02x} binding={}",
                    tic.format.raw(),
                    img.binding
                ));
            }
            return Err(GpuExecError::UnsupportedOp {
                op: "kepler_compute_storage_image_format",
            });
        }
        if img.dim == StorageImageDim::Buffer1D {
            if tic.header_version != TicHeaderVersion::OneDBuffer {
                if let Some(slot) = last_err.as_deref_mut() {
                    *slot = Some(format!(
                        "kepler_compute_unsupported_tic_view (Buffer1D): header_version={:?} texture_type={:?} binding={}",
                        tic.header_version, tic.texture_type, img.binding
                    ));
                }
                return Err(GpuExecError::UnsupportedOp {
                    op: "kepler_compute_unsupported_tic_view",
                });
            }
            if tic.address.get() == 0 {
                reqs.push(make_null_compute_storage_image(img));
                continue;
            }
            let vk_format =
                crate::maxwell_3d::map_tic_format_to_vk(tic.format, tic.component_types, tic.srgb)
                    .map_err(|reason| {
                        if let Some(slot) = last_err.as_deref_mut() {
                            *slot = Some(format!(
                                "{reason:?}: Buffer1D shader_fmt={:?} tic_format=0x{:02x} components={:?} srgb={} binding={}",
                                img.format,
                                tic.format.raw(),
                                tic.component_types,
                                tic.srgb,
                                img.binding,
                            ));
                        }
                        GpuExecError::UnsupportedOp {
                            op: "kepler_compute_storage_image_format",
                        }
                    })?;
            let (storage_vk_format, bpp) = match storage_image_view_format(
                img.format,
                vk_format,
                extended_formats_supported,
            ) {
                Ok(b) => b,
                Err(err) => {
                    if let Some(slot) = last_err.as_deref_mut() {
                        *slot = Some(format!(
                            "{err:?}: Buffer1D shader_fmt={:?} vk_format={:?} tic_format=0x{:02x} binding={} extended_formats_supported={}",
                            img.format,
                            vk_format,
                            tic.format.raw(),
                            img.binding,
                            extended_formats_supported,
                        ));
                    }
                    return Err(err);
                }
            };
            let width = tic.width.max(1);
            let byte_len = usize::try_from(width)
                .ok()
                .and_then(|w| w.checked_mul(usize::try_from(bpp).ok()?))
                .ok_or(GpuExecError::InvalidSurface(
                    "kepler_compute_storage_image_overflow",
                ))?;
            check_surface_limit(byte_len)?;
            if in_buffers.contains(&img.binding) {
                reqs.push(ComputeStorageImageReq {
                    binding: img.binding,
                    target: TexTarget::Color1D,
                    is_texel_buffer: true,
                    vk_format: storage_vk_format,
                    width,
                    height: 1,
                    depth: 1,
                    array_layers: 1,
                    writable: img.writable,
                    pixels: Vec::new(),
                    resident_surface: None,
                    resident_handle: None,
                    resident_image_id: None,
                    promote: None,
                });
                continue;
            }
            let mut pixels = vec![0u8; byte_len];
            let read_res = if tic.is_sparse {
                bus.read_gpu_zero_unmapped(tic.address, &mut pixels)
                    .map(|_| ())
            } else {
                bus.read_gpu(tic.address, &mut pixels)
            };
            if let Err(err) = read_res {
                if let GpuExecError::UnmappedGpuVa { gpu_va, len } = err
                    && let Some(slot) = last_err.as_deref_mut()
                {
                    *slot = Some(format_tic_unmapped_diagnostic(
                        "storage_texel_buffer",
                        img.binding,
                        &tic,
                        gpu_va,
                        len,
                    ));
                }
                return Err(err);
            }
            let byte_len_u64 = u64::try_from(byte_len).map_err(|_| {
                GpuExecError::InvalidSurface("kepler_compute_storage_image_overflow")
            })?;
            let slice_range = GpuVAddrRange::new(tic.address, ByteLen::new(byte_len_u64.max(1)))
                .map_err(|_| {
                    GpuExecError::InvalidSurface("kepler_compute_storage_image_overflow")
                })?;
            ranges.push((slice_range, img.writable));
            if let Some(orig) = origins.as_deref_mut() {
                orig.push(ComputeRangeOrigin::StorageImage {
                    binding: img.binding,
                    tic_va: tic.address.get(),
                    res_min_mip: 0,
                    res_max_mip: 0,
                    max_mip: 0,
                    base_layer: 0,
                    layer: 0,
                    cbuf_slot: cb_slot,
                    cbuf_off: img.handle.cbuf_byte_offset,
                });
            }
            if img.writable {
                writebacks.push(StorageImageWriteback {
                    binding: img.binding,
                    tic,
                    guest_va: tic.address,
                    layer_stride: byte_len_u64,
                    slice_footprint: byte_len_u64,
                    width,
                    height: 1,
                    depth: 1,
                    array_layers: 1,
                    bpp,
                    block_height_log2: 0,
                    block_depth_log2: 0,
                });
            }
            reqs.push(ComputeStorageImageReq {
                binding: img.binding,
                target: TexTarget::Color1D,
                is_texel_buffer: true,
                vk_format: storage_vk_format,
                width,
                height: 1,
                depth: 1,
                array_layers: 1,
                writable: img.writable,
                pixels,
                resident_surface: None,
                resident_handle: None,
                resident_image_id: None,
                promote: None,
            });
            continue;
        }
        // Storage images only address the single bound mip level `res_min_mip_level`; clamp
        // `res_max_mip_level` when decoding so unused higher mip levels are neither read nor
        // faulted on while preserving `max_mip_level` for `layer_stride` and tile-height math.
        let mut slice_tic = tic;
        slice_tic.res_max_mip_level = slice_tic.res_min_mip_level.min(slice_tic.max_mip_level);
        // Note: `tic.address` already points to the view's first layer (`base_layer` locates that
        // layer inside the parent resource and does not offset `tic.address`), so do not reject
        // non-zero `tic.base_layer` here.
        if matches!(
            img.dim,
            StorageImageDim::Dim2D | StorageImageDim::Array2D | StorageImageDim::Dim3D
        ) && let Some(matcher) = resident_matcher.as_deref_mut()
            && let Ok(meta) = decode_tic_metadata_with_format(&slice_tic)
            && validate_storage_image_tic_view(img.dim, &tic, &meta).is_ok()
            && let Ok((storage_vk_format, bpp)) =
                storage_image_view_format(img.format, meta.vk_format, extended_formats_supported)
            && let Ok(layout) = resolve_storage_image_slice_layout(img.dim, &tic, &meta, bpp)
            && layout.depth >= 1
            && layout.array_layers >= 1
            && let Some(matched) =
                matcher(&tic, &layout, bpp, storage_vk_format, img.writable, bus)?
        {
            let (surface_key, surface_handle, surface_image_id, promote) = match matched {
                ResidentStorageMatch::AfterHandOver => return Ok(None),
                ResidentStorageMatch::Existing {
                    key,
                    handle,
                    image_id,
                } => (key, handle, image_id, None),
                ResidentStorageMatch::Promote {
                    key,
                    packing_meta,
                    need_initial_pixels,
                    region_write_epoch,
                    page_stamps,
                } => {
                    let initial_pixels = if need_initial_pixels {
                        let decoded = match read_tic_texture_data_with_gob_swap_diag(
                            &slice_tic,
                            snapshot.is_ampere_shader,
                            bus,
                            last_err.as_deref_mut(),
                        ) {
                            Ok(d) => d,
                            Err(err) => {
                                if let GpuExecError::UnmappedGpuVa { gpu_va, len } = err
                                    && let Some(slot) = last_err.as_deref_mut()
                                {
                                    *slot = Some(format_tic_unmapped_diagnostic(
                                        "storage_image",
                                        img.binding,
                                        &tic,
                                        gpu_va,
                                        len,
                                    ));
                                }
                                return Err(err);
                            }
                        };
                        let slice_pixels = decoded
                            .pixels
                            .get(..layout.slice_byte_len)
                            .ok_or(GpuExecError::InvalidSurface(
                                "kepler_compute_storage_image_overflow",
                            ))?
                            .to_vec();
                        Some(slice_pixels)
                    } else {
                        None
                    };
                    let promo = ResidentStorageImagePromote {
                        key: key.clone(),
                        image_id: None,
                        vk_format: storage_vk_format,
                        packing_meta,
                        initial_pixels,
                        region_write_epoch,
                        page_stamps,
                    };
                    (key, None, None, Some(promo))
                }
            };
            for (layer_idx, &slice_range) in layout.slice_ranges.iter().enumerate() {
                ranges.push((slice_range, img.writable));
                if let Some(orig) = origins.as_deref_mut() {
                    orig.push(ComputeRangeOrigin::StorageImage {
                        binding: img.binding,
                        tic_va: tic.address.get(),
                        res_min_mip: tic.res_min_mip_level,
                        res_max_mip: tic.res_max_mip_level,
                        max_mip: tic.max_mip_level,
                        base_layer: tic.base_layer,
                        layer: layer_idx,
                        cbuf_slot: cb_slot,
                        cbuf_off: img.handle.cbuf_byte_offset,
                    });
                }
            }
            reqs.push(ComputeStorageImageReq {
                binding: img.binding,
                target: layout.target,
                is_texel_buffer: false,
                vk_format: storage_vk_format,
                width: layout.width,
                height: layout.height,
                depth: layout.depth,
                array_layers: layout.array_layers,
                writable: img.writable,
                pixels: Vec::new(),
                resident_surface: Some(surface_key),
                resident_handle: surface_handle,
                resident_image_id: surface_image_id,
                promote,
            });
            continue;
        }
        let decoded = match read_tic_texture_data_with_gob_swap_diag(
            &slice_tic,
            snapshot.is_ampere_shader,
            bus,
            last_err.as_deref_mut(),
        ) {
            Ok(d) => d,
            Err(err) => {
                if let GpuExecError::UnmappedGpuVa { gpu_va, len } = err
                    && let Some(slot) = last_err.as_deref_mut()
                {
                    *slot = Some(format_tic_unmapped_diagnostic(
                        "storage_image",
                        img.binding,
                        &tic,
                        gpu_va,
                        len,
                    ));
                }
                return Err(err);
            }
        };
        if let Err(err) = validate_storage_image_tic_view(img.dim, &tic, &decoded) {
            if let Some(slot) = last_err.as_deref_mut() {
                *slot = Some(format_compute_tic_view_diagnostic(
                    "storage_image",
                    &tic,
                    &decoded,
                ));
            }
            return Err(err);
        }
        let (storage_vk_format, bpp) = match storage_image_view_format(
            img.format,
            decoded.vk_format,
            extended_formats_supported,
        ) {
            Ok(b) => b,
            Err(err) => {
                if let Some(slot) = last_err.as_deref_mut() {
                    *slot = Some(format!(
                        "{err:?}: shader_fmt={:?} vk_format={:?} tic_format=0x{:02x} binding={} extended_formats_supported={}",
                        img.format,
                        decoded.vk_format,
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
                "kepler_compute_storage_image_overflow",
            ))?
            .to_vec();
        for (layer_idx, &slice_range) in layout.slice_ranges.iter().enumerate() {
            ranges.push((slice_range, img.writable));
            if let Some(orig) = origins.as_deref_mut() {
                orig.push(ComputeRangeOrigin::StorageImage {
                    binding: img.binding,
                    tic_va: tic.address.get(),
                    res_min_mip: tic.res_min_mip_level,
                    res_max_mip: tic.res_max_mip_level,
                    max_mip: tic.max_mip_level,
                    base_layer: tic.base_layer,
                    layer: layer_idx,
                    cbuf_slot: cb_slot,
                    cbuf_off: img.handle.cbuf_byte_offset,
                });
            }
        }
        if img.writable {
            writebacks.push(StorageImageWriteback {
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
        reqs.push(ComputeStorageImageReq {
            binding: img.binding,
            target: layout.target,
            is_texel_buffer: false,
            vk_format: storage_vk_format,
            width: layout.width,
            height: layout.height,
            depth: layout.depth,
            array_layers: layout.array_layers,
            writable: img.writable,
            pixels: slice_pixels,
            resident_surface: None,
            resident_handle: None,
            resident_image_id: None,
            promote: None,
        });
    }
    Ok(Some((reqs, writebacks, ranges)))
}

type ComputeSampledTextureFetchResult = (Vec<ComputeSampledTextureReq>, Vec<(GpuVAddrRange, bool)>);

/// A 1x1 zero storage image for a null TIC: reads return zero and writes are discarded (no
/// writeback entry), matching the GPU for an unbound / null image descriptor.
fn make_null_compute_storage_image(img: &StorageImageBinding) -> ComputeStorageImageReq {
    let (target, is_texel_buffer) = match img.dim {
        StorageImageDim::Dim1D => (TexTarget::Color1D, false),
        StorageImageDim::Array1D => (TexTarget::ColorArray1D, false),
        StorageImageDim::Dim2D => (TexTarget::Color2D, false),
        StorageImageDim::Array2D => (TexTarget::ColorArray2D, false),
        StorageImageDim::Dim3D => (TexTarget::Color3D, false),
        StorageImageDim::Buffer1D => (TexTarget::Color1D, true),
    };
    let (vk_format, bpp) = match img.format {
        StorageImageFormat::Unknown | StorageImageFormat::Rgba8 => (vk::Format::R8G8B8A8_UNORM, 4),
        StorageImageFormat::R8ui => (vk::Format::R8_UINT, 1),
        StorageImageFormat::R8i => (vk::Format::R8_SINT, 1),
        StorageImageFormat::R16ui => (vk::Format::R16_UINT, 2),
        StorageImageFormat::R16i => (vk::Format::R16_SINT, 2),
        StorageImageFormat::R32ui => (vk::Format::R32_UINT, 4),
        StorageImageFormat::R32i => (vk::Format::R32_SINT, 4),
        StorageImageFormat::R32f => (vk::Format::R32_SFLOAT, 4),
        StorageImageFormat::Rg32ui => (vk::Format::R32G32_UINT, 8),
        StorageImageFormat::Rgba16f => (vk::Format::R16G16B16A16_SFLOAT, 8),
        StorageImageFormat::Rgba32f => (vk::Format::R32G32B32A32_SFLOAT, 16),
        StorageImageFormat::Rgba32ui => (vk::Format::R32G32B32A32_UINT, 16),
    };
    ComputeStorageImageReq {
        binding: img.binding,
        target,
        is_texel_buffer,
        vk_format,
        width: 1,
        height: 1,
        depth: 1,
        array_layers: 1,
        // Null TIC has no backing guest memory and no writeback entry; keep read-only so
        // compute dispatches binding a null storage slot don't trigger synchronous readback waits.
        writable: false,
        pixels: vec![0u8; bpp],
        resident_surface: None,
        resident_handle: None,
        resident_image_id: None,
        promote: None,
    }
}

fn make_null_compute_texture(
    binding: u32,
    target: TexTarget,
    sampler: Maxwell3dSamplerConfig,
) -> ComputeSampledTextureReq {
    let array_layers = match target {
        TexTarget::ColorCube | TexTarget::ColorArrayCube => 6,
        _ => 1,
    };
    let pixels = Texels::from(vec![
        0u8;
        usize::try_from(array_layers)
            .unwrap_or(1)
            .saturating_mul(4)
    ]);
    ComputeSampledTextureReq {
        binding,
        target,
        is_texel_buffer: false,
        vk_format: vk::Format::R8G8B8A8_UNORM,
        aspect: vk::ImageAspectFlags::COLOR,
        width: 1,
        height: 1,
        depth: 1,
        array_layers,
        view_layers: array_layers,
        mip_levels: 1,
        swizzle: [vk::ComponentSwizzle::IDENTITY; 4],
        mip_regions: Arc::from([Maxwell3dMipCopyRegion {
            mip_level: 0,
            width: 1,
            height: 1,
            depth: 1,
            buffer_offset: 0,
            buffer_row_length: 0,
            buffer_image_height: 0,
        }]),
        pixels,
        metadata_only: false,
        normalized_coords: true,
        sample_grid: None,
        sampler,
        resident_surface: None,
        resident_handle: None,
        resident_image_id: None,
        resident_assemble: None,
        content_id: fnv1a64(b"viberden_null_compute_tex") | 1,
        texel_window: None,
    }
}

/// What the sampled textures of a dispatch change in the translation of its shader.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) struct ComputeTexTraits {
    uint_mask: u128,
    sint_mask: u128,
    unnormalized_mask: u128,
    sampled_buffer_mask: u128,
    sample_grid: SampleGrid,
}

pub(crate) fn compute_tex_traits(
    textures: &[ComputeSampledTextureReq],
) -> Result<ComputeTexTraits, GpuExecError> {
    let base_binding = viberden_shader::texture_2d_descriptor_binding(ShaderStage::Compute, 0);
    let mut traits = ComputeTexTraits {
        sample_grid: common_sample_grid(textures.iter().map(|tex| tex.sample_grid))?
            .unwrap_or_default(),
        ..ComputeTexTraits::default()
    };
    for tex in textures {
        let slot = tex.binding.saturating_sub(base_binding);
        if slot < 128 {
            let bit = 1u128 << slot;
            if crate::maxwell_3d_sink::is_uint_vk_format(tex.vk_format)
                || tex.aspect == vk::ImageAspectFlags::STENCIL
            {
                traits.uint_mask |= bit;
            } else if crate::maxwell_3d_sink::is_sint_vk_format(tex.vk_format) {
                traits.sint_mask |= bit;
            }
            if !tex.normalized_coords {
                traits.unnormalized_mask |= bit;
            }
            if tex.is_texel_buffer && tex.target == TexTarget::Color1D {
                traits.sampled_buffer_mask |= bit;
            }
        }
    }
    Ok(traits)
}

#[cfg(test)]
fn fetch_compute_textures_2d(
    bindings: &[Texture2dBinding],
    cbufs: &[(ShaderStage, u32, Vec<u8>)],
    snapshot: &KeplerComputeDispatchSnapshot,
    limits: &ComputeDeviceLimits,
    bus: &mut dyn GpuMemoryBus,
) -> Result<ComputeSampledTextureFetchResult, GpuExecError> {
    fetch_compute_textures_2d_with_counter(bindings, cbufs, snapshot, limits, bus, None, None)
}

#[cfg(test)]
fn fetch_compute_textures_2d_with_counter(
    bindings: &[Texture2dBinding],
    cbufs: &[(ShaderStage, u32, Vec<u8>)],
    snapshot: &KeplerComputeDispatchSnapshot,
    limits: &ComputeDeviceLimits,
    bus: &mut dyn GpuMemoryBus,
    null_tex_counter: Option<&mut u64>,
    last_err: Option<&mut Option<String>>,
) -> Result<ComputeSampledTextureFetchResult, GpuExecError> {
    fetch_compute_textures_2d_inner(
        bindings,
        cbufs,
        snapshot,
        limits,
        bus,
        null_tex_counter,
        last_err,
        None,
    )
}

/// A texture of a dispatch that the GPU drew.
pub(crate) struct DrawnTexture {
    pub(crate) image: DrawnTextureImage,
    pub(crate) vk_format: vk::Format,
    pub(crate) aspect: vk::ImageAspectFlags,
    pub(crate) swizzle: [vk::ComponentSwizzle; 4],
    /// Guest memory of the texture, layer by layer.
    pub(crate) ranges: Vec<GpuVAddrRange>,
}

pub(crate) enum DrawnTextureImage {
    Surface {
        key: crate::resident_surfaces::ResidentSurfaceKey,
        handle: Option<viberden_types::ImageHandle>,
        image_id: Option<u64>,
    },
    Assembled(ComputeMipAssembleReq),
}

/// Where the textures of a dispatch come from when surfaces stay on the GPU.
pub(crate) trait ComputeTextureSource {
    /// The texture of `tic` from surfaces, `None` when it has to be read from guest memory.
    fn drawn(
        &mut self,
        tic: &TicDescriptor,
        tic_words: [u32; 8],
        target: TexTarget,
        sampler: Maxwell3dSamplerConfig,
        bus: &mut dyn GpuMemoryBus,
    ) -> Result<Option<DrawnTexture>, GpuExecError>;

    /// The buffer texture of `tic` as the GPU wrote it, `None` when guest memory has it.
    fn written_texels(
        &mut self,
        tic: &TicDescriptor,
        bus: &mut dyn GpuMemoryBus,
    ) -> Option<TexelWindow>;

    /// The texture of `tic` from guest memory.
    fn decode(
        &mut self,
        tic: &TicDescriptor,
        tic_words: [u32; 8],
        bus: &mut dyn GpuMemoryBus,
    ) -> Result<TicDecodedData, GpuExecError>;
}

#[expect(
    clippy::too_many_arguments,
    reason = "cbufs, snapshot, bus and the diagnostics sinks have different owners"
)]
pub(crate) fn fetch_compute_textures_2d_inner(
    bindings: &[Texture2dBinding],
    cbufs: &[(ShaderStage, u32, Vec<u8>)],
    snapshot: &KeplerComputeDispatchSnapshot,
    limits: &ComputeDeviceLimits,
    bus: &mut dyn GpuMemoryBus,
    null_tex_counter: Option<&mut u64>,
    last_err: Option<&mut Option<String>>,
    origins: Option<&mut Vec<ComputeRangeOrigin>>,
) -> Result<ComputeSampledTextureFetchResult, GpuExecError> {
    fetch_compute_textures_2d_with_resident(
        bindings,
        cbufs,
        snapshot,
        limits,
        bus,
        null_tex_counter,
        last_err,
        origins,
        None,
        None,
    )
}

#[expect(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    reason = "fetches compute sampled textures with TIC/TSC decoding, diagnostics, resident VRAM matching, and per-layer alias ranges"
)]
pub(crate) fn fetch_compute_textures_2d_with_resident<B: AsRef<[u8]>>(
    bindings: &[Texture2dBinding],
    cbufs: &[(ShaderStage, u32, B)],
    snapshot: &KeplerComputeDispatchSnapshot,
    limits: &ComputeDeviceLimits,
    bus: &mut dyn GpuMemoryBus,
    mut null_tex_counter: Option<&mut u64>,
    mut last_err: Option<&mut Option<String>>,
    mut origins: Option<&mut Vec<ComputeRangeOrigin>>,
    mut source: Option<&mut dyn ComputeTextureSource>,
    mut desc_cache: Option<&mut crate::maxwell_3d_sink::descriptor_cache::ComputeDescCache<'_>>,
) -> Result<ComputeSampledTextureFetchResult, GpuExecError> {
    let mut reqs = Vec::with_capacity(bindings.len());
    let mut ranges = Vec::with_capacity(bindings.len());
    let via_header = snapshot.qmd.sampler_index == QmdSamplerIndex::ViaHeaderIndex;
    let effective_sampler_limit = if via_header {
        snapshot.tex_header_pool.limit
    } else {
        snapshot.tex_sampler_pool.limit
    };
    let effective_sampler_pool = viberden_gpu_core::Maxwell3dDescriptorPool {
        address: snapshot.tex_sampler_pool.address,
        limit: effective_sampler_limit,
    };
    for tex in bindings {
        let shader_target = tex.target;
        let tex = &Texture2dBinding {
            target: shader_target.on_sample_grid(),
            ..*tex
        };
        let cb_slot = tex.cbuf_binding.unwrap_or(snapshot.bindless_cb_slot);
        let handle_word = read_handle(tex.cbuf_byte_offset, |offset| {
            read_u32_from_cbufs(cbufs, cb_slot, offset)
        })?;
        let tic_index = handle_word & 0x000F_FFFF;
        let sampler_index = if via_header {
            tic_index
        } else {
            (handle_word >> 20) & 0x0FFF
        };
        let sampler = if snapshot.tex_sampler_pool.address.get() == 0
            || sampler_index > effective_sampler_limit
        {
            if let Some(c) = null_tex_counter.as_deref_mut() {
                *c = c.saturating_add(1);
            }
            Maxwell3dSamplerConfig::default()
        } else if let Some(dc) = desc_cache.as_deref_mut()
            && let Some(cfg) = dc.get_sampler(effective_sampler_pool, sampler_index, bus)?
        {
            cfg
        } else {
            let sampler_words = read_pool_descriptor_words(
                snapshot.tex_sampler_pool.address,
                effective_sampler_limit,
                sampler_index,
                bus,
            )?;
            if sampler_words == [0u32; 8] {
                Maxwell3dSamplerConfig::default()
            } else {
                let tsc = TscDescriptor::decode(sampler_words).map_err(|_| {
                    GpuExecError::InvalidSurface("kepler_compute_invalid_tsc_descriptor")
                })?;
                build_sampler_from_tsc(&tsc)?
            }
        };
        if snapshot.tex_header_pool.address.get() == 0 || tic_index > snapshot.tex_header_pool.limit
        {
            if let Some(c) = null_tex_counter.as_deref_mut() {
                *c = c.saturating_add(1);
            }
            reqs.push(make_null_compute_texture(tex.binding, tex.target, sampler));
            continue;
        }
        let cached_tic = if let Some(dc) = desc_cache.as_deref_mut() {
            dc.get_tic(
                viberden_gpu_core::maxwell::Maxwell3dDescriptorPool {
                    address: snapshot.tex_header_pool.address,
                    limit: snapshot.tex_header_pool.limit,
                },
                tic_index,
                bus,
                last_err.as_deref_mut(),
            )?
        } else {
            None
        };
        let (tic, tic_words) = match cached_tic {
            Some(Some(tw)) => tw,
            Some(None) => {
                if let Some(c) = null_tex_counter.as_deref_mut() {
                    *c = c.saturating_add(1);
                }
                reqs.push(make_null_compute_texture(tex.binding, tex.target, sampler));
                continue;
            }
            None => {
                let tic_words = read_pool_descriptor_words(
                    snapshot.tex_header_pool.address,
                    snapshot.tex_header_pool.limit,
                    tic_index,
                    bus,
                )?;
                if TicDescriptor::is_null_header(&tic_words) {
                    if let Some(c) = null_tex_counter.as_deref_mut() {
                        *c = c.saturating_add(1);
                    }
                    reqs.push(make_null_compute_texture(tex.binding, tex.target, sampler));
                    continue;
                }
                match TicDescriptor::decode(tic_words) {
                    Ok(t) => (t, tic_words),
                    Err(_) if crate::maxwell_3d_sink::tic_raw_address_is_unmapped(&tic_words, bus) => {
                        if let Some(c) = null_tex_counter.as_deref_mut() {
                            *c = c.saturating_add(1);
                        }
                        reqs.push(make_null_compute_texture(tex.binding, tex.target, sampler));
                        continue;
                    }
                    Err(spec_err) => {
                        if let Some(slot) = last_err.as_deref_mut() {
                            *slot = Some(format!(
                                "kepler_compute_invalid_tic_descriptor (sampled_texture): {spec_err:?} tic_index={tic_index} words={tic_words:08x?}"
                            ));
                        }
                        return Err(GpuExecError::InvalidSurface(
                            "kepler_compute_invalid_tic_descriptor",
                        ));
                    }
                }
            }
        };
        if (!tex.query_only && tic.address.get() == 0)
            || tic.width == 0
            || tic.height == 0
            || (tic.texture_type == TextureType::Texture3D && tic.depth == 0)
        {
            if let Some(c) = null_tex_counter.as_deref_mut() {
                *c = c.saturating_add(1);
            }
            reqs.push(make_null_compute_texture(tex.binding, tex.target, sampler));
            continue;
        }
        let sample_grid = tex_sample_grid(&tic, shader_target);
        if sample_grid.is_none()
            && !tic.normalized_coords
            && tic.msaa_mode != viberden_hw_spec::maxwell::MsaaMode::Msaa1x1
        {
            // Such coordinates count pixels, and the bound image has a texel per sample.
            return Err(GpuExecError::UnsupportedOp {
                op: "kepler_compute_tic_msaa_unnormalized",
            });
        }
        if tex.query_only {
            // `TXQ` (`OpImageQuerySizeLod` / `OpImageQueryLevels`) only inspects image metadata:
            // skip guest texel reads and omit from writable-alias checks so `imageSize(dst)` on a
            // writable storage image never causes a false alias rejection.
            let decoded = decode_tic_metadata_only(&tic)?;
            if let Err(err) = validate_compute_tic_view(&tic, &decoded) {
                if let Some(slot) = last_err.as_deref_mut() {
                    *slot = Some(format_compute_tic_view_diagnostic(
                        "sampled_texture_query_only",
                        &tic,
                        &decoded,
                    ));
                }
                return Err(err);
            }
            let Some(decoded) = retarget_decoded_texture(decoded, tex.target) else {
                if let Some(c) = null_tex_counter.as_deref_mut() {
                    *c = c.saturating_add(1);
                }
                reqs.push(make_null_compute_texture(tex.binding, tex.target, sampler));
                continue;
            };
            reqs.push(ComputeSampledTextureReq {
                binding: tex.binding,
                target: decoded.target,
                is_texel_buffer: decoded.is_texel_buffer,
                vk_format: decoded.vk_format,
                aspect: decoded.aspect,
                width: decoded.width,
                height: decoded.height,
                depth: decoded.depth,
                array_layers: decoded.array_layers,
                view_layers: decoded.view_layers,
                mip_levels: decoded.mip_levels,
                swizzle: decoded.swizzle,
                mip_regions: Arc::from([]),
                pixels: Texels::none(),
                metadata_only: true,
                normalized_coords: true,
                sample_grid,
                sampler,
                resident_surface: None,
                resident_handle: None,
                resident_image_id: None,
                resident_assemble: None,
                content_id: 0,
                texel_window: None,
            });
            continue;
        }
        if sampler_uses_mirror_clamp(&sampler) && !limits.sampler_mirror_clamp_to_edge {
            return Err(GpuExecError::UnsupportedOp {
                op: "kepler_compute_sampler_mirror_clamp_unsupported",
            });
        }
        if sampler.reduction_mode_create_info().is_some() && !limits.sampler_filter_minmax {
            return Err(GpuExecError::UnsupportedOp {
                op: "kepler_compute_sampler_filter_minmax_unsupported",
            });
        }
        if let Some(source) = source.as_deref_mut()
            && tex.target == TexTarget::Color1D
            && let Some(window) = source.written_texels(&tic, bus)
        {
            let decoded = decode_tic_metadata_with_format(&tic)?;
            let range = GpuVAddrRange::new(tic.address, ByteLen::new(window.len));
            ranges.push((
                range.map_err(|_| {
                    GpuExecError::InvalidSurface("kepler_compute_storage_image_overflow")
                })?,
                false,
            ));
            reqs.push(ComputeSampledTextureReq {
                binding: tex.binding,
                target: tex.target,
                is_texel_buffer: true,
                vk_format: decoded.vk_format,
                aspect: decoded.aspect,
                width: decoded.width,
                height: 1,
                depth: 1,
                array_layers: 1,
                view_layers: 1,
                mip_levels: 1,
                swizzle: decoded.swizzle,
                mip_regions: Arc::from([]),
                pixels: Texels::none(),
                metadata_only: false,
                normalized_coords: tic.normalized_coords,
                sample_grid,
                sampler,
                resident_surface: None,
                resident_handle: None,
                resident_image_id: None,
                resident_assemble: None,
                content_id: 0,
                texel_window: Some(window),
            });
            continue;
        }
        if let Some(source) = source.as_deref_mut()
            && let Some(drawn) = source.drawn(&tic, tic_words, shader_target, sampler, bus)?
        {
            let (resident_surface, resident_handle, resident_image_id, resident_assemble) =
                match drawn.image {
                    DrawnTextureImage::Surface {
                        key,
                        handle,
                        image_id,
                    } => (Some(key), handle, image_id, None),
                    DrawnTextureImage::Assembled(req) => (None, None, None, Some(req)),
                };
            let (array_layers, mip_levels) = resident_assemble
                .as_ref()
                .map(|req| (req.array_layers, req.mip_levels))
                .or_else(|| Some((resident_surface.as_ref()?.array_layers, 1)))
                .unwrap_or((1, 1));
            for (index, range) in (0u32..).zip(drawn.ranges) {
                ranges.push((range, false));
                if let Some(orig) = origins.as_deref_mut() {
                    let layer = index.checked_div(mip_levels).unwrap_or(0);
                    orig.push(ComputeRangeOrigin::SampledTex {
                        binding: tex.binding,
                        tic_va: tic.address.get(),
                        res_min_mip: tic.res_min_mip_level,
                        res_max_mip: tic.res_max_mip_level,
                        max_mip: tic.max_mip_level,
                        base_layer: tic.base_layer,
                        layer: usize::try_from(layer).unwrap_or(0),
                        cbuf_slot: cb_slot,
                        cbuf_off: tex.cbuf_byte_offset,
                    });
                }
            }
            reqs.push(ComputeSampledTextureReq {
                binding: tex.binding,
                target: tex.target,
                is_texel_buffer: false,
                vk_format: drawn.vk_format,
                aspect: drawn.aspect,
                width: tic.width,
                height: tic.height,
                depth: if tex.target == TexTarget::Color3D {
                    tic.depth
                } else {
                    1
                },
                array_layers,
                view_layers: array_layers,
                mip_levels,
                swizzle: drawn.swizzle,
                mip_regions: Arc::from([]),
                pixels: Texels::none(),
                metadata_only: false,
                normalized_coords: tic.normalized_coords,
                sample_grid,
                sampler,
                resident_surface,
                resident_handle,
                resident_image_id,
                resident_assemble,
                content_id: 0,
                texel_window: None,
            });
            continue;
        }
        let decoded = {
            let dec_res = if let Some(source) = source.as_deref_mut() {
                source.decode(&tic, tic_words, bus)
            } else {
                read_tic_texture_data_with_gob_swap_diag(
                    &tic,
                    snapshot.is_ampere_shader,
                    bus,
                    last_err.as_deref_mut(),
                )
            };
            match dec_res {
                Ok(d) => d,
                Err(err) => {
                    if let GpuExecError::UnmappedGpuVa { gpu_va, len } = err
                        && let Some(slot) = last_err.as_deref_mut()
                    {
                        *slot = Some(format_tic_unmapped_diagnostic(
                            "sampled_texture",
                            tex.binding,
                            &tic,
                            gpu_va,
                            len,
                        ));
                    }
                    return Err(err);
                }
            }
        };
        if let Err(err) = validate_compute_tic_view(&tic, &decoded) {
            if let Some(slot) = last_err.as_deref_mut() {
                *slot = Some(format_compute_tic_view_diagnostic(
                    "sampled_texture",
                    &tic,
                    &decoded,
                ));
            }
            return Err(err);
        }
        let Some(decoded) = retarget_decoded_texture(decoded, tex.target) else {
            // Incompatible TIC vs shader target: return null texture matching Vibeden & 3D sink.
            if let Some(c) = null_tex_counter.as_deref_mut() {
                *c = c.saturating_add(1);
            }
            reqs.push(make_null_compute_texture(tex.binding, tex.target, sampler));
            continue;
        };
        if decoded.guest_ranges.is_empty() {
            let footprint = decoded.guest_footprint.max(1);
            let range = GpuVAddrRange::new(tic.address, ByteLen::new(footprint)).map_err(|_| {
                GpuExecError::InvalidSurface("kepler_compute_storage_image_overflow")
            })?;
            ranges.push((range, false));
            if let Some(orig) = origins.as_deref_mut() {
                orig.push(ComputeRangeOrigin::SampledTex {
                    binding: tex.binding,
                    tic_va: tic.address.get(),
                    res_min_mip: tic.res_min_mip_level,
                    res_max_mip: tic.res_max_mip_level,
                    max_mip: tic.max_mip_level,
                    base_layer: tic.base_layer,
                    layer: 0,
                    cbuf_slot: cb_slot,
                    cbuf_off: tex.cbuf_byte_offset,
                });
            }
        } else {
            for (layer_idx, &range) in decoded.guest_ranges.iter().enumerate() {
                ranges.push((range, false));
                if let Some(orig) = origins.as_deref_mut() {
                    orig.push(ComputeRangeOrigin::SampledTex {
                        binding: tex.binding,
                        tic_va: tic.address.get(),
                        res_min_mip: tic.res_min_mip_level,
                        res_max_mip: tic.res_max_mip_level,
                        max_mip: tic.max_mip_level,
                        base_layer: tic.base_layer,
                        layer: layer_idx,
                        cbuf_slot: cb_slot,
                        cbuf_off: tex.cbuf_byte_offset,
                    });
                }
            }
        }
        reqs.push(ComputeSampledTextureReq {
            binding: tex.binding,
            target: decoded.target,
            is_texel_buffer: decoded.is_texel_buffer,
            vk_format: decoded.vk_format,
            aspect: decoded.aspect,
            width: decoded.width,
            height: decoded.height,
            depth: decoded.depth,
            array_layers: decoded.array_layers,
            view_layers: decoded.view_layers,
            mip_levels: decoded.mip_levels,
            swizzle: decoded.swizzle,
            mip_regions: decoded.mip_regions,
            pixels: decoded.pixels,
            metadata_only: false,
            normalized_coords: tic.normalized_coords,
            sample_grid,
            sampler,
            resident_surface: None,
            resident_handle: None,
            resident_image_id: None,
            resident_assemble: None,
            content_id: decoded.content_id,
            texel_window: None,
        });
    }
    Ok((reqs, ranges))
}

#[cfg(test)]
pub(crate) fn write_storage_image_readback_to_bus(
    wb: &StorageImageWriteback,
    pixels: &[u8],
    bus: &mut dyn GpuMemoryBus,
) -> Result<(), GpuExecError> {
    write_storage_image_readback_to_bus_with_gob_swap(wb, pixels, false, bus)
}

pub(crate) fn write_storage_image_readback_to_bus_with_gob_swap(
    wb: &StorageImageWriteback,
    pixels: &[u8],
    turing_gob_swap: bool,
    bus: &mut dyn GpuMemoryBus,
) -> Result<(), GpuExecError> {
    let row_bytes = usize::try_from(wb.width)
        .ok()
        .and_then(|w| w.checked_mul(usize::try_from(wb.bpp).ok()?))
        .ok_or(GpuExecError::InvalidSurface(
            "kepler_compute_storage_image_overflow",
        ))?;
    if wb.tic.header_version == TicHeaderVersion::OneDBuffer {
        let slice = pixels.get(..row_bytes).ok_or(GpuExecError::InvalidSurface(
            "kepler_compute_storage_image_oob",
        ))?;
        return bus.write_gpu(wb.guest_va, slice);
    }
    if wb.tic.header_version == TicHeaderVersion::Pitch {
        let pitch = usize::try_from(wb.tic.pitch_bytes).unwrap_or(row_bytes);
        if pitch < row_bytes {
            return Err(GpuExecError::InvalidSurface(
                "kepler_compute_storage_image_pitch",
            ));
        }
        for row in 0..usize::try_from(wb.height).unwrap_or(0) {
            let src_start = row.saturating_mul(row_bytes);
            let src_end = src_start.saturating_add(row_bytes);
            let row_slice = pixels
                .get(src_start..src_end)
                .ok_or(GpuExecError::InvalidSurface(
                    "kepler_compute_storage_image_oob",
                ))?;
            let dst_off = u64::try_from(row.saturating_mul(pitch)).map_err(|_| {
                GpuExecError::InvalidSurface("kepler_compute_storage_image_overflow")
            })?;
            let dst_va = wb.guest_va.checked_add(ByteLen::new(dst_off)).ok_or(
                GpuExecError::InvalidSurface("kepler_compute_storage_image_overflow"),
            )?;
            bus.write_gpu(dst_va, row_slice)?;
        }
        Ok(())
    } else {
        let row_bytes_u32 = u32::try_from(row_bytes)
            .map_err(|_| GpuExecError::InvalidSurface("kepler_compute_storage_image_overflow"))?;
        let depth = wb.depth.max(1);
        let array_layers = wb.array_layers.max(1);
        let slice_bytes = row_bytes
            .checked_mul(usize::try_from(wb.height).unwrap_or(0))
            .ok_or(GpuExecError::InvalidSurface(
                "kepler_compute_storage_image_overflow",
            ))?;
        let surface = BlockLinearSurfaceDesc {
            width_bytes: row_bytes_u32,
            height: wb.height,
            depth,
            block_height_log2: wb.block_height_log2,
            block_depth_log2: wb.block_depth_log2,
        };
        let foot_u64 = if wb.slice_footprint > 0 {
            wb.slice_footprint
        } else {
            block_linear_footprint_bytes(
                row_bytes_u32,
                wb.height,
                depth,
                wb.block_height_log2,
                wb.block_depth_log2,
            )
            .map_err(|_| GpuExecError::InvalidSurface("kepler_compute_storage_image_swizzle"))?
            .get()
        };
        let foot = usize::try_from(foot_u64)
            .map_err(|_| GpuExecError::InvalidSurface("kepler_compute_storage_image_overflow"))?;
        check_surface_limit(foot)?;
        let mut swizzled = vec![0u8; foot];
        let mut src_cursor = 0usize;
        for layer in 0..array_layers {
            let layer_off = u64::from(layer).checked_mul(wb.layer_stride).ok_or(
                GpuExecError::InvalidSurface("kepler_compute_storage_image_overflow"),
            )?;
            let dst_va = wb.guest_va.checked_add(ByteLen::new(layer_off)).ok_or(
                GpuExecError::InvalidSurface("kepler_compute_storage_image_overflow"),
            )?;
            bus.read_gpu(dst_va, &mut swizzled)?;
            for z in 0..depth {
                let src_end =
                    src_cursor
                        .checked_add(slice_bytes)
                        .ok_or(GpuExecError::InvalidSurface(
                            "kepler_compute_storage_image_oob",
                        ))?;
                let src_slice =
                    pixels
                        .get(src_cursor..src_end)
                        .ok_or(GpuExecError::InvalidSurface(
                            "kepler_compute_storage_image_oob",
                        ))?;
                let rect = BlockLinearSubrect {
                    surface,
                    origin_x_bytes: 0,
                    origin_y: 0,
                    origin_z: z,
                    extent_x_bytes: row_bytes_u32,
                    num_lines: wb.height,
                    pitch_linear: row_bytes_u32,
                    reverse_linear_rows: false,
                };
                swizzle_subrect_with_gob_swap(&mut swizzled, src_slice, rect, turing_gob_swap)
                    .map_err(|_| {
                        GpuExecError::InvalidSurface("kepler_compute_storage_image_swizzle")
                    })?;
                src_cursor = src_end;
            }
            bus.write_gpu(dst_va, &swizzled)?;
        }
        Ok(())
    }
}

pub(crate) fn write_compute_readbacks_to_bus(
    ssbo_writebacks: &[SsboWritebackEntry],
    ssbo_readbacks: &[(u32, Vec<u8>)],
    image_writebacks: &[StorageImageWriteback],
    image_readbacks: &[(u32, Vec<u8>)],
    turing_gob_swap: bool,
    bus: &mut dyn GpuMemoryBus,
) -> Result<(), GpuExecError> {
    for (binding, bytes) in ssbo_readbacks {
        if let Some(entry) = ssbo_writebacks.iter().find(|e| e.binding == *binding) {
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
    for (binding, pixels) in image_readbacks {
        if let Some(wb) = image_writebacks.iter().find(|e| e.binding == *binding) {
            write_storage_image_readback_to_bus_with_gob_swap(wb, pixels, turing_gob_swap, bus)?;
        }
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Vulkan Compute Worker (single-owner !Send VkHeadlessContext thread)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub(crate) struct ComputePipelineKey {
    pub(crate) spirv_hash: [u8; 32],
    pub(crate) bindings: Vec<(u32, i32)>,
    pub(crate) uses_bindless_heap: bool,
    pub(crate) use_push_descriptors: bool,
}

pub(crate) struct CachedComputePipeline {
    pub(crate) set_layout: vk::DescriptorSetLayout,
    pub(crate) heap_set_layout: Option<vk::DescriptorSetLayout>,
    pub(crate) pipeline_layout: vk::PipelineLayout,
    pub(crate) pipeline: vk::Pipeline,
    /// The driver had it in its cache and built nothing.
    pub(crate) from_cache: bool,
}

impl CachedComputePipeline {
    pub(crate) fn destroy(self, dev: &ash::Device) {
        // SAFETY: Worker drained before teardown; handles belong to `dev`.
        unsafe { dev.destroy_pipeline(self.pipeline, None) };
        // SAFETY: Pipeline using `pipeline_layout` was just destroyed.
        unsafe { dev.destroy_pipeline_layout(self.pipeline_layout, None) };
        if let Some(heap_layout) = self.heap_set_layout {
            // SAFETY: Pipeline layout using `heap_layout` was just destroyed.
            unsafe { dev.destroy_descriptor_set_layout(heap_layout, None) };
        }
        // SAFETY: Pipeline layout using `set_layout` was just destroyed.
        unsafe { dev.destroy_descriptor_set_layout(self.set_layout, None) };
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct ResidentSharedSsboMeta {
    pub(crate) content_id: u64,
    pub(crate) entry_base: u64,
    pub(crate) buf_offset: u64,
    pub(crate) span_len: usize,
    pub(crate) sub_offset: usize,
}

#[derive(Debug, PartialEq)]
pub(crate) struct ComputeSharedSsboGroup {
    pub(crate) readback_binding: u32,
    pub(crate) writable: bool,
    pub(crate) bytes: Vec<u8>,
    pub(crate) resident: Option<ResidentSharedSsboMeta>,
    /// Exact `(rel_offset_in_group, len)` writable subranges derived from proven shader write
    /// extents (empty falls back to `(sub_offset, span_len - sub_offset)`).
    pub(crate) dirty_spans: Vec<(usize, usize)>,
    pub(crate) members: Vec<(ShaderStage, u32, u64, u64)>,
}

#[derive(Debug, PartialEq)]
#[derive(Default)]
pub(crate) struct FetchedComputeSsbos {
    pub(crate) ssbos: Vec<(u32, SsboBytes, bool)>,
    pub(crate) shared_groups: Vec<ComputeSharedSsboGroup>,
    pub(crate) writebacks: Vec<SsboWritebackEntry>,
    pub(crate) ranges: Vec<(GpuVAddrRange, bool)>,
    pub(crate) range_min_ends: Vec<u64>,
    pub(crate) range_owners: Vec<SsboRangeOwner>,
}

impl FetchedComputeSsbos {
    /// Names a buffer range for the log: where it is, the end the shader is known to need, and the
    /// bindings it was merged from.
    pub(crate) fn describe_range(&self, idx: usize) -> Option<String> {
        let &(range, writable) = self.ranges.get(idx)?;
        let start = range.gpu_va().get();
        let members = match self.range_owners.get(idx) {
            Some(&SsboRangeOwner::SharedGroup(group)) => self.shared_groups.get(group),
            _ => None,
        }
        .map_or_else(String::new, |group| {
            let parts = group
                .members
                .iter()
                .map(|&(_, binding, offset, len)| format!(" {binding}@+0x{offset:x}+0x{len:x}"));
            format!(" members:{}", parts.collect::<String>())
        });
        Some(format!(
            "buffer 0x{start:x}+0x{:x} (writable={writable} needed=0x{:x}{members})",
            range.len().get(),
            self.range_min_ends.get(idx)?.saturating_sub(start),
        ))
    }
}

fn validate_coalesced_compute_ssbo_span(span_len: u64) -> Result<usize, GpuExecError> {
    if span_len > MAX_SSBO_BIND_RANGE {
        return Err(GpuExecError::UnsupportedOp {
            op: "maxwell3d_ssbo_overlapping_writable_alias",
        });
    }
    usize::try_from(span_len)
        .map_err(|_| GpuExecError::InvalidSurface("maxwell3d_ssbo_size_overflow"))
}

fn build_compute_ssbo_clusters(acc: &StageSsboAcc) -> Vec<(u64, u64, bool, Vec<usize>)> {
    let mut order: Vec<usize> = (0..acc.slices.len()).collect();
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

#[cfg(test)]
fn coalesce_overlapping_compute_ssbos(
    acc: StageSsboAcc,
    bus: &mut dyn GpuMemoryBus,
) -> Result<FetchedComputeSsbos, GpuExecError> {
    coalesce_overlapping_compute_ssbos_diag(acc, bus, None)
}

/// Coalesces intra-class VA-overlapping compute SSBO intervals (where at least one member is
/// writable) into shared-backing groups backed by a single `vk::Buffer` (`#312 [D5]`). Distinct
/// GPU VAs aliasing the same physical page are NOT merged and remain rejected fail-closed by
/// `reject_overlapping_writable_ssbos`.
pub(crate) fn coalesce_overlapping_compute_ssbos_diag(
    mut acc: StageSsboAcc,
    bus: &mut dyn GpuMemoryBus,
    last_err: Option<&mut Option<String>>,
) -> Result<FetchedComputeSsbos, GpuExecError> {
    coalesce_overlapping_compute_ssbos_resident(
        &mut acc,
        Vec::new(),
        Vec::new(),
        bus,
        None,
        16,
        None,
        None,
        None,
        last_err,
    )
}

#[expect(
    clippy::too_many_lines,
    reason = "coalesces overlapping compute SSBO clusters using optional resident host-cached SSBO backing"
)]
#[expect(
    clippy::similar_names,
    reason = "ds and de are the start and end of a dirty span"
)]
#[expect(
    clippy::too_many_arguments,
    reason = "coalesces overlapping compute SSBO clusters using optional resident backing and captured epoch snapshot"
)]
pub(crate) fn coalesce_overlapping_compute_ssbos_resident(
    acc: &mut StageSsboAcc,
    mut out_ssbos: Vec<(u32, SsboBytes, bool)>,
    mut out_owners: Vec<SsboRangeOwner>,
    bus: &mut dyn GpuMemoryBus,
    mut content_cache: Option<&mut SsboContentCache>,
    min_offset_align: u64,
    epochs: Option<crate::maxwell_3d_sink::SsboEpochSnapshot>,
    dirty_surfaces: Option<&crate::resident_surfaces::DirtySurfaceIndex>,
    perf: Option<&crate::maxwell_3d::Vk3dPerfAtomics>,
    mut last_err: Option<&mut Option<String>>,
) -> Result<FetchedComputeSsbos, GpuExecError> {
    // Fast path for non-overlapping SSBO intervals (99%+ of compute dispatches): no cluster can
    // have `members_idx.len() >= 2 && any_writable`, so skip cluster building, `BTreeMap`, and
    // intermediate Vec allocations entirely.
    let has_writable_va_overlap = acc.ranges.len() >= 2 && {
        let mut found = false;
        for (i, &(ri, wi)) in acc.ranges.iter().enumerate() {
            let si = ri.gpu_va().get();
            let ei = si.saturating_add(ri.len().get());
            for &(rj, wj) in acc.ranges.get(i.saturating_add(1)..).unwrap_or(&[]) {
                if wi || wj {
                    let sj = rj.gpu_va().get();
                    let ej = sj.saturating_add(rj.len().get());
                    if si < ej && sj < ei {
                        found = true;
                        break;
                    }
                }
            }
            if found {
                break;
            }
        }
        found
    };
    if !has_writable_va_overlap {
        let n = acc.ranges.len();
        out_ssbos.clear();
        out_ssbos.reserve(n.saturating_add(acc.null_slices.len()));
        out_owners.clear();
        out_owners.reserve(n);
        for (idx, ((range, writable), (_, binding, bytes))) in acc
            .ranges
            .iter()
            .copied()
            .zip(acc.slices.drain(..))
            .enumerate()
        {
            let end_va = range.gpu_va().get().saturating_add(range.len().get());
            if let Some(min_end) = acc.min_ends.get_mut(idx) {
                *min_end = (*min_end).min(end_va);
            }
            out_owners.push(SsboRangeOwner::slice(out_ssbos.len()));
            out_ssbos.push((binding, bytes, writable));
        }
        out_ssbos.extend(
            acc.null_slices
                .drain(..)
                .map(|(_, binding, bytes)| (binding, bytes, false)),
        );
        acc.dirty_spans.clear();
        return Ok(FetchedComputeSsbos {
            ssbos: out_ssbos,
            shared_groups: Vec::new(),
            writebacks: std::mem::take(&mut acc.writebacks),
            ranges: std::mem::take(&mut acc.ranges),
            range_min_ends: std::mem::take(&mut acc.min_ends),
            range_owners: out_owners,
        });
    }
    let mut clusters = build_compute_ssbo_clusters(acc);
    let mut trimmed_any = false;
    for (start, end, any_writable, members_idx) in &clusters {
        if members_idx.len() >= 2
            && *any_writable
            && end.saturating_sub(*start) > MAX_SSBO_BIND_RANGE
        {
            trimmed_any |= trim_overcap_ssbo_cluster_tails(acc, members_idx);
        }
    }
    if trimmed_any {
        clusters = build_compute_ssbo_clusters(acc);
    }
    let mut wb_by_binding: BTreeMap<u32, SsboWritebackEntry> = acc
        .writebacks
        .drain(..)
        .map(|wb| (wb.binding, wb))
        .collect();
    let mut slices_opt: Vec<Option<(ShaderStage, u32, SsboBytes)>> =
        acc.slices.drain(..).map(Some).collect();
    out_ssbos.clear();
    out_owners.clear();
    let mut shared_groups = Vec::new();
    let mut out_writebacks = Vec::new();
    let mut out_ranges = Vec::new();
    let mut out_min_ends = Vec::new();

    for (start, end, any_writable, members_idx) in clusters {
        if members_idx.len() >= 2 && any_writable {
            let span_len = end.saturating_sub(start);
            let span_usize = match validate_coalesced_compute_ssbo_span(span_len) {
                Ok(v) => v,
                Err(err) => {
                    if let Some(slot) = last_err.as_deref_mut() {
                        *slot = Some(format!(
                            "maxwell3d_ssbo_overlapping_writable_alias: coalesced compute SSBO cluster 0x{start:x}..0x{end:x} span=0x{span_len:x} exceeds MAX_SSBO_BIND_RANGE=0x{MAX_SSBO_BIND_RANGE:x} (members={})",
                            members_idx.len()
                        ));
                    }
                    return Err(err);
                }
            };
            let mut group_members = Vec::with_capacity(members_idx.len());
            let mut readback_binding = None;
            let mut min_logical_va: Option<u64> = None;
            let mut group_min_end = start;
            let mut group_dirty_spans: Vec<(usize, usize)> = Vec::new();
            for idx in members_idx {
                let Some(&(range, writable)) = acc.ranges.get(idx) else {
                    continue;
                };
                let member_end = range.gpu_va().get().saturating_add(range.len().get());
                let member_min_end = acc.min_ends.get(idx).copied().unwrap_or(member_end);
                group_min_end = group_min_end.max(member_min_end);
                if writable {
                    let (ds, de) = acc
                        .dirty_spans
                        .get(idx)
                        .copied()
                        .filter(|&(s, e)| e > s)
                        .unwrap_or((range.gpu_va().get(), member_end));
                    let ds_clamped = ds.max(start).min(end);
                    let de_clamped = de.max(ds_clamped).min(end);
                    if let (Ok(off_u), Ok(len_u)) = (
                        usize::try_from(ds_clamped.saturating_sub(start)),
                        usize::try_from(de_clamped.saturating_sub(ds_clamped)),
                    ) && len_u > 0
                    {
                        group_dirty_spans.push((off_u, len_u));
                    }
                }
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
            if group_dirty_spans.len() > 1 {
                group_dirty_spans.sort_unstable();
                let mut merged: Vec<(usize, usize)> = Vec::with_capacity(group_dirty_spans.len());
                for (off, len) in group_dirty_spans {
                    let span_end = off.saturating_add(len);
                    if let Some(last) = merged.last_mut() {
                        let last_end = last.0.saturating_add(last.1);
                        if off <= last_end {
                            last.1 = last_end.max(span_end).saturating_sub(last.0);
                            continue;
                        }
                    }
                    merged.push((off, len));
                }
                group_dirty_spans = merged;
            }
            let rb_binding = readback_binding
                .ok_or(GpuExecError::InvalidSurface("maxwell3d_ssbo_size_overflow"))?;
            let wb_va = min_logical_va.unwrap_or(start).max(start);
            let wb_sub_offset = usize::try_from(wb_va.saturating_sub(start))
                .map_err(|_| GpuExecError::InvalidSurface("maxwell3d_ssbo_size_overflow"))?;
            let resident_sb = if let Some(cache) = content_cache.as_deref_mut() {
                let (sb, _) = cache.get_or_probe_for_access_with_epochs(
                    start,
                    BindingReach::exactly(span_len),
                    min_offset_align,
                    true,
                    epochs,
                    dirty_surfaces,
                    perf,
                    bus,
                )?;
                if sb.content_id != 0 && sb.len() >= span_usize {
                    Some(sb)
                } else {
                    None
                }
            } else {
                None
            };
            let (group_bytes, resident_meta, upload_logical) = if let Some(sb) = resident_sb {
                let entry_base = start.saturating_sub(sb.offset as u64);
                (
                    Vec::new(),
                    Some(ResidentSharedSsboMeta {
                        content_id: sb.content_id,
                        entry_base,
                        buf_offset: sb.offset as u64,
                        span_len: span_usize,
                        sub_offset: wb_sub_offset,
                    }),
                    Vec::new(),
                )
            } else {
                let mut bytes = vec![0u8; span_usize];
                bus.read_gpu(GpuVAddr::new(start), &mut bytes)?;
                let upload_logical = bytes
                    .get(wb_sub_offset..)
                    .ok_or(GpuExecError::InvalidSurface("maxwell3d_ssbo_size_overflow"))?
                    .to_vec();
                (bytes, None, upload_logical)
            };
            let group_range = GpuVAddrRange::new(GpuVAddr::new(start), ByteLen::new(span_len))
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
            shared_groups.push(ComputeSharedSsboGroup {
                readback_binding: rb_binding,
                writable: true,
                bytes: group_bytes,
                resident: resident_meta,
                dirty_spans: group_dirty_spans,
                members: group_members,
            });
        } else {
            for idx in members_idx {
                if let Some(&(range, writable)) = acc.ranges.get(idx) {
                    let end_va = range.gpu_va().get().saturating_add(range.len().get());
                    let min_end = acc.min_ends.get(idx).copied().unwrap_or(end_va).min(end_va);
                    if let Some((_, binding, bytes)) =
                        slices_opt.get_mut(idx).and_then(Option::take)
                    {
                        let slice_idx = out_ssbos.len();
                        out_ranges.push((range, writable));
                        out_min_ends.push(min_end);
                        out_owners.push(SsboRangeOwner::slice(slice_idx));
                        if writable && let Some(wb) = wb_by_binding.remove(&binding) {
                            out_writebacks.push(wb);
                        }
                        out_ssbos.push((binding, bytes, writable));
                    }
                }
            }
        }
    }
    out_ssbos.extend(
        acc.null_slices
            .drain(..)
            .map(|(_, binding, bytes)| (binding, bytes, false)),
    );
    Ok(FetchedComputeSsbos {
        ssbos: out_ssbos,
        shared_groups,
        writebacks: out_writebacks,
        ranges: out_ranges,
        range_min_ends: out_min_ends,
        range_owners: out_owners,
    })
}

pub(crate) fn trim_greedy_compute_ssbos_against_non_ssbos(
    ssbos: &mut FetchedComputeSsbos,
    non_ssbo_ranges: &[(GpuVAddrRange, bool)],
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
        for &(other, _) in non_ssbo_ranges {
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
        let Ok(new_range) = GpuVAddrRange::new(range.gpu_va(), ByteLen::new(new_len)) else {
            continue;
        };
        *range = new_range;
        match ssbos.range_owners.get(slot_idx).copied() {
            Some(SsboRangeOwner::Slices { first, count }) => {
                for (binding, bytes, _) in ssbos.ssbos.iter_mut().skip(first).take(count) {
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
                    if let Some(ref mut meta) = group.resident {
                        meta.span_len = meta.span_len.min(new_len_usize);
                    }
                    group.dirty_spans.retain_mut(|(off, len)| {
                        if *off >= new_len_usize {
                            return false;
                        }
                        let max_l = new_len_usize.saturating_sub(*off);
                        *len = (*len).min(max_l);
                        *len > 0
                    });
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

struct WorkerDispatchReq {
    spirv: Vec<u32>,
    grid: [u32; 3],
    ubos: Vec<(u32, Vec<u8>)>,
    ssbos: Vec<(u32, SsboBytes, bool)>,
    shared_ssbos: Vec<ComputeSharedSsboGroup>,
    storage_images: Vec<ComputeStorageImageReq>,
    sampled_textures: Vec<ComputeSampledTextureReq>,
}

type WorkerDispatchOk = (Vec<(u32, Vec<u8>)>, Vec<(u32, Vec<u8>)>);

/// A failed worker dispatch. `rejected_spirv` is the module handed back when pipeline creation
/// failed, so the owning sink can dump exactly what the driver rejected.
struct WorkerDispatchFailure {
    err: E,
    rejected_spirv: Option<Vec<u32>>,
}

type WorkerDispatchReply = Result<WorkerDispatchOk, WorkerDispatchFailure>;

enum ComputeWorkerMsg {
    Dispatch {
        req: Box<WorkerDispatchReq>,
        reply: mpsc::SyncSender<WorkerDispatchReply>,
    },
    Finish {
        reply: mpsc::SyncSender<Result<ValidationReport, E>>,
    },
}

struct ComputeWorkerHandle {
    tx: mpsc::Sender<ComputeWorkerMsg>,
    join: Option<JoinHandle<()>>,
    alive: Arc<AtomicBool>,
}

struct ComputeWorker {
    ctx: VkHeadlessContext,
    min_ssbo_offset_align: u64,
    timeline_value: u64,
    pipelines: FxHashMap<ComputePipelineKey, CachedComputePipeline>,
    pipelines_cached: Arc<AtomicU64>,
    ubo_pool: Vec<VkBufferEntry>,
    ssbo_upload_pool: Vec<VkBufferEntry>,
    ssbo_readback_pool: Vec<VkBufferEntry>,
    image_pool: Vec<(PooledComputeImageKey, PooledComputeImage)>,
    img_upload_staging_pool: Vec<VkBufferEntry>,
    img_readback_staging_pool: Vec<VkBufferEntry>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) struct PooledComputeImageKey {
    pub(crate) target: TexTarget,
    pub(crate) vk_format: i32,
    pub(crate) aspect: u32,
    pub(crate) width: u32,
    pub(crate) height: u32,
    pub(crate) depth: u32,
    pub(crate) array_layers: u32,
    pub(crate) view_layers: u32,
    pub(crate) mip_levels: u32,
    pub(crate) usage: u32,
    pub(crate) swizzle: [i32; 4],
    pub(crate) sampler_cfg: Option<Maxwell3dSamplerConfig>,
}

pub(crate) struct PooledComputeImage {
    pub(crate) image: vk::Image,
    pub(crate) memory: vk::DeviceMemory,
    pub(crate) view: vk::ImageView,
    pub(crate) sampler: Option<vk::Sampler>,
}

impl PooledComputeImage {
    pub(crate) fn destroy(self, ctx: &VkHeadlessContext) {
        if let Ok((_, dev)) = dev_handles(ctx) {
            if let Some(s) = self.sampler {
                // SAFETY: GPU work completed before teardown; sampler belongs to `dev`.
                unsafe { dev.destroy_sampler(s, None) };
            }
            // SAFETY: GPU work completed; `view` belongs to `dev`.
            unsafe { dev.destroy_image_view(self.view, None) };
            // SAFETY: `view` destroyed; `image` belongs to `dev`.
            unsafe { dev.destroy_image(self.image, None) };
            // SAFETY: `image` destroyed; `memory` belongs to `dev`.
            unsafe { dev.free_memory(self.memory, None) };
        }
    }
}

/// Returns `true` when `spirv` declares any `GroupNonUniform*` subgroup capability and its
/// `LocalSize` workgroup invocation count fits within `max_compute_workgroup_subgroups * 32`
/// (satisfying `VUID-VkComputePipelineCreateInfo-stage-04998` for `requiredSubgroupSize = 32`).
fn spirv_compute_uses_subgroup_and_fits_wave32(
    spirv: &[u32],
    max_compute_workgroup_subgroups: u32,
) -> bool {
    const OP_EXECUTION_MODE: u32 = 16;
    const OP_CAPABILITY: u32 = 17;
    const OP_FUNCTION: u32 = 54;
    const EXEC_MODE_LOCAL_SIZE: u32 = 17;
    const CAP_GROUP_NON_UNIFORM_FIRST: u32 = 61;
    const CAP_GROUP_NON_UNIFORM_LAST: u32 = 68;

    let mut uses_subgroup = false;
    let mut local_size_invocations: u64 = 1;
    let mut pos = 5usize;
    while let Some(&header) = spirv.get(pos) {
        let wc = usize::try_from(header >> 16).unwrap_or(0);
        if wc == 0 {
            break;
        }
        let op = header & 0xFFFF;
        if op == OP_FUNCTION {
            break;
        }
        if op == OP_CAPABILITY
            && wc >= 2
            && let Some(&cap) = spirv.get(pos.saturating_add(1))
            && (CAP_GROUP_NON_UNIFORM_FIRST..=CAP_GROUP_NON_UNIFORM_LAST).contains(&cap)
        {
            uses_subgroup = true;
        } else if op == OP_EXECUTION_MODE
            && wc >= 6
            && spirv.get(pos.saturating_add(2)).copied() == Some(EXEC_MODE_LOCAL_SIZE)
            && let (Some(&lx), Some(&ly), Some(&lz)) = (
                spirv.get(pos.saturating_add(3)),
                spirv.get(pos.saturating_add(4)),
                spirv.get(pos.saturating_add(5)),
            )
        {
            local_size_invocations = u64::from(lx)
                .saturating_mul(u64::from(ly))
                .saturating_mul(u64::from(lz));
        }
        pos = pos.saturating_add(wc);
    }
    let max_invocations = u64::from(max_compute_workgroup_subgroups).saturating_mul(32);
    uses_subgroup && local_size_invocations <= max_invocations
}

pub(crate) fn create_compute_pipeline(
    ctx: &VkHeadlessContext,
    spirv: &[u32],
    bindings: &[(u32, vk::DescriptorType)],
    uses_bindless_heap: bool,
    pipeline_cache: vk::PipelineCache,
) -> Result<CachedComputePipeline, E> {
    create_compute_pipeline_with_push(ctx, spirv, bindings, uses_bindless_heap, false, pipeline_cache)
}

pub(crate) fn create_compute_pipeline_with_push(
    ctx: &VkHeadlessContext,
    spirv: &[u32],
    bindings: &[(u32, vk::DescriptorType)],
    uses_bindless_heap: bool,
    use_push_descriptors: bool,
    pipeline_cache: vk::PipelineCache,
) -> Result<CachedComputePipeline, E> {
    validate_spirv_words(spirv)?;
    let (_, dev) = dev_handles(ctx)?;
    // The elements of an array of descriptors share a binding.
    let mut counts: BTreeMap<u32, (vk::DescriptorType, u32)> = BTreeMap::new();
    for &(binding, ty) in bindings {
        let (binding, _) = viberden_shader::split_array_binding(binding);
        let (_, count) = counts.entry(binding).or_insert((ty, 0));
        *count = count.saturating_add(1);
    }
    let layout_bindings: Vec<vk::DescriptorSetLayoutBinding<'_>> = counts
        .iter()
        .map(|(&binding, &(ty, count))| {
            vk::DescriptorSetLayoutBinding::default()
                .binding(binding)
                .descriptor_type(ty)
                .descriptor_count(count)
                .stage_flags(vk::ShaderStageFlags::COMPUTE)
        })
        .collect();
    let mut dsl_info = vk::DescriptorSetLayoutCreateInfo::default().bindings(&layout_bindings);
    if use_push_descriptors {
        dsl_info = dsl_info.flags(vk::DescriptorSetLayoutCreateFlags::PUSH_DESCRIPTOR_KHR);
    }
    // SAFETY: `dev` is live and `layout_bindings` lives across the call.
    let set_layout = unsafe { dev.create_descriptor_set_layout(&dsl_info, None) }
        .map_err(|e| vk_err("vkCreateDescriptorSetLayout", e))?;
    let heap_set_layout = if uses_bindless_heap {
        match crate::bindless_heap::create_heap_set_layout(dev) {
            Ok(layout) => Some(layout),
            Err(e) => {
                // SAFETY: Roll back `set_layout` on error.
                unsafe { dev.destroy_descriptor_set_layout(set_layout, None) };
                return Err(e);
            }
        }
    } else {
        None
    };
    let rollback_layouts = |dev: &ash::Device| {
        if let Some(hl) = heap_set_layout {
            // SAFETY: Rolling back `heap_set_layout` before pipeline creation succeeded.
            unsafe { dev.destroy_descriptor_set_layout(hl, None) };
        }
        // SAFETY: Rolling back `set_layout` before pipeline creation succeeded.
        unsafe { dev.destroy_descriptor_set_layout(set_layout, None) };
    };
    let layouts_two = [
        set_layout,
        heap_set_layout.unwrap_or(vk::DescriptorSetLayout::null()),
    ];
    let set_layouts: &[vk::DescriptorSetLayout] = if heap_set_layout.is_some() {
        &layouts_two
    } else {
        std::slice::from_ref(&set_layout)
    };
    let pl_info = vk::PipelineLayoutCreateInfo::default().set_layouts(set_layouts);
    // SAFETY: `dev` and every layout in `set_layouts` are valid handles.
    let pipeline_layout = match unsafe { dev.create_pipeline_layout(&pl_info, None) } {
        Ok(pl) => pl,
        Err(e) => {
            rollback_layouts(dev);
            return Err(vk_err("vkCreatePipelineLayout", e));
        }
    };
    let sm_info = vk::ShaderModuleCreateInfo::default().code(spirv);
    let since = std::time::Instant::now();
    // SAFETY: `spirv` passed `validate_spirv_words` and `dev` is live.
    let made = unsafe { dev.create_shader_module(&sm_info, None) };
    note_driver_time(DriverWork::Module, since);
    let module = match made {
        Ok(m) => m,
        Err(e) => {
            // SAFETY: Roll back `pipeline_layout` and descriptor set layouts on error.
            unsafe { dev.destroy_pipeline_layout(pipeline_layout, None) };
            rollback_layouts(dev);
            return Err(vk_err("vkCreateShaderModule", e));
        }
    };
    let mut req_sg_info =
        vk::PipelineShaderStageRequiredSubgroupSizeCreateInfo::default().required_subgroup_size(32);
    let force_wave32 = ctx.compute_required_subgroup_size_32_enabled()
        && spirv_compute_uses_subgroup_and_fits_wave32(
            spirv,
            ctx.max_compute_workgroup_subgroups(),
        );
    let mut stage = vk::PipelineShaderStageCreateInfo::default()
        .stage(vk::ShaderStageFlags::COMPUTE)
        .module(module)
        .name(c"main");
    if force_wave32 {
        stage = stage.push_next(&mut req_sg_info);
    }
    let mut feedback = vk::PipelineCreationFeedback::default();
    let mut told =
        vk::PipelineCreationFeedbackCreateInfo::default().pipeline_creation_feedback(&mut feedback);
    let cp_info = vk::ComputePipelineCreateInfo::default()
        .stage(stage)
        .layout(pipeline_layout)
        .push_next(&mut told);
    let since = std::time::Instant::now();
    // SAFETY: `dev`, `module`, `pipeline_layout`, `told`, and `req_sg_info` (when chained) live
    // across the call.
    let create_res = unsafe { dev.create_compute_pipelines(pipeline_cache, &[cp_info], None) };
    note_driver_time(DriverWork::ComputePipeline, since);
    // SAFETY: Shader module is no longer needed after `vkCreateComputePipelines` returns.
    unsafe { dev.destroy_shader_module(module, None) };
    match create_res {
        Ok(list) => {
            let Some(pipeline) = list.into_iter().next() else {
                // SAFETY: Roll back `pipeline_layout` and descriptor set layouts on empty result.
                unsafe { dev.destroy_pipeline_layout(pipeline_layout, None) };
                rollback_layouts(dev);
                return Err(vk_err(
                    "vkCreateComputePipelines",
                    vk::Result::ERROR_INITIALIZATION_FAILED,
                ));
            };
            Ok(CachedComputePipeline {
                set_layout,
                heap_set_layout,
                pipeline_layout,
                pipeline,
                from_cache: came_from_cache(feedback),
            })
        }
        Err((_, e)) => {
            // SAFETY: Roll back `pipeline_layout` and descriptor set layouts on error.
            unsafe { dev.destroy_pipeline_layout(pipeline_layout, None) };
            rollback_layouts(dev);
            Err(vk_err("vkCreateComputePipelines", e))
        }
    }
}

pub(crate) struct TransientImage {
    pub(crate) pool_key: Option<PooledComputeImageKey>,
    pub(crate) image: vk::Image,
    pub(crate) memory: vk::DeviceMemory,
    pub(crate) view: vk::ImageView,
    pub(crate) sampler: Option<vk::Sampler>,
    pub(crate) staging: Option<VkBufferEntry>,
    pub(crate) aspect: vk::ImageAspectFlags,
    pub(crate) width: u32,
    pub(crate) height: u32,
    pub(crate) depth: u32,
    pub(crate) array_layers: u32,
    pub(crate) mip_levels: u32,
    pub(crate) mip_regions: Arc<[Maxwell3dMipCopyRegion]>,
    pub(crate) binding: u32,
    pub(crate) writable: bool,
    pub(crate) metadata_only: bool,
    pub(crate) byte_len: usize,
}

impl TransientImage {
    pub(crate) fn destroy(self, ctx: &VkHeadlessContext) {
        if let Ok((_, dev)) = dev_handles(ctx) {
            if let Some(s) = self.sampler {
                // SAFETY: GPU work completed before teardown; sampler belongs to `dev`.
                unsafe { dev.destroy_sampler(s, None) };
            }
            // SAFETY: GPU work completed; `view` belongs to `dev`.
            unsafe { dev.destroy_image_view(self.view, None) };
            // SAFETY: `view` destroyed; `image` belongs to `dev`.
            unsafe { dev.destroy_image(self.image, None) };
            // SAFETY: `image` destroyed; `memory` belongs to `dev`.
            unsafe { dev.free_memory(self.memory, None) };
        }
        if let Some(staging) = self.staging {
            staging.destroy(ctx);
        }
    }
}

pub(crate) struct TransientImageDesc<'a> {
    pub(crate) target: TexTarget,
    pub(crate) vk_format: vk::Format,
    pub(crate) aspect: vk::ImageAspectFlags,
    pub(crate) width: u32,
    pub(crate) height: u32,
    pub(crate) depth: u32,
    pub(crate) array_layers: u32,
    /// How many of them the view has, from the first on.
    pub(crate) view_layers: u32,
    pub(crate) mip_levels: u32,
    pub(crate) usage: vk::ImageUsageFlags,
    pub(crate) swizzle: [vk::ComponentSwizzle; 4],
    pub(crate) sampler_cfg: Option<Maxwell3dSamplerConfig>,
    pub(crate) mip_regions: &'a [Maxwell3dMipCopyRegion],
    pub(crate) pixels: &'a [u8],
    pub(crate) binding: u32,
    pub(crate) writable: bool,
    pub(crate) metadata_only: bool,
}

fn create_general_image_and_mem(
    ctx: &VkHeadlessContext,
    desc: &TransientImageDesc<'_>,
) -> Result<(vk::Image, vk::DeviceMemory, vk::ImageViewType), E> {
    let (image_type, view_type, flags) = tex_target_to_vk_types(desc.target);
    let (h, dev) = dev_handles(ctx)?;
    let img_info = vk::ImageCreateInfo::default()
        .flags(flags)
        .image_type(image_type)
        .format(desc.vk_format)
        .extent(vk::Extent3D {
            width: desc.width.max(1),
            height: desc.height.max(1),
            depth: desc.depth.max(1),
        })
        .mip_levels(desc.mip_levels.max(1))
        .array_layers(desc.array_layers.max(1))
        .samples(vk::SampleCountFlags::TYPE_1)
        .tiling(vk::ImageTiling::OPTIMAL)
        .usage(desc.usage)
        .sharing_mode(vk::SharingMode::EXCLUSIVE)
        .initial_layout(vk::ImageLayout::UNDEFINED);
    // SAFETY: `dev` is live and `img_info` uses validated dimensions/format.
    let image =
        unsafe { dev.create_image(&img_info, None) }.map_err(|e| vk_err("vkCreateImage", e))?;
    // SAFETY: `image` belongs to `dev`.
    let reqs = unsafe { dev.get_image_memory_requirements(image) };
    let on_card = vk::MemoryPropertyFlags::DEVICE_LOCAL;
    let memory = match alloc_mem_preferred(h, dev, reqs, on_card, on_card, true) {
        Ok((memory, _)) => memory,
        Err(e) => {
            // SAFETY: Allocation failed; `image` is unreferenced.
            unsafe { dev.destroy_image(image, None) };
            return Err(e);
        }
    };
    // SAFETY: `image` and `memory` belong to `dev` with matching requirements.
    if let Err(e) = unsafe { dev.bind_image_memory(image, memory, 0) } {
        // SAFETY: Bind failed; destroy `image` before freeing `memory`.
        unsafe { dev.destroy_image(image, None) };
        // SAFETY: `image` was just destroyed.
        unsafe { dev.free_memory(memory, None) };
        return Err(vk_err("vkBindImageMemory", e));
    }
    Ok((image, memory, view_type))
}

#[cfg(test)]
fn create_transient_image(
    ctx: &VkHeadlessContext,
    desc: &TransientImageDesc<'_>,
) -> Result<TransientImage, E> {
    create_transient_image_pooled(ctx, desc, None, None, None)
}

pub(crate) fn create_transient_image_pooled(
    ctx: &VkHeadlessContext,
    desc: &TransientImageDesc<'_>,
    image_pool: Option<&mut Vec<(PooledComputeImageKey, PooledComputeImage)>>,
    upload_staging_pool: Option<&mut Vec<VkBufferEntry>>,
    readback_staging_pool: Option<&mut Vec<VkBufferEntry>>,
) -> Result<TransientImage, E> {
    let (_, dev) = dev_handles(ctx)?;
    let width = desc.width.max(1);
    let height = desc.height.max(1);
    let depth = desc.depth.max(1);
    let mip_levels = desc.mip_levels.max(1);
    let array_layers = desc.array_layers.max(1);
    let pool_key = PooledComputeImageKey {
        target: desc.target,
        vk_format: desc.vk_format.as_raw(),
        aspect: desc.aspect.as_raw(),
        width,
        height,
        depth,
        array_layers,
        view_layers: desc.view_layers,
        mip_levels,
        usage: desc.usage.as_raw(),
        swizzle: desc.swizzle.map(vk::ComponentSwizzle::as_raw),
        sampler_cfg: desc.sampler_cfg,
    };
    let (image, memory, view, sampler) = if let Some(pool) = image_pool
        && let Some(pos) = pool.iter().position(|(k, _)| *k == pool_key)
    {
        let (_, handles) = pool.swap_remove(pos);
        (handles.image, handles.memory, handles.view, handles.sampler)
    } else {
        let (image, memory, view_type) = create_general_image_and_mem(ctx, desc)?;
        let view_info = vk::ImageViewCreateInfo::default()
            .image(image)
            .view_type(view_type)
            .format(desc.vk_format)
            .components(vk::ComponentMapping {
                r: desc.swizzle[0],
                g: desc.swizzle[1],
                b: desc.swizzle[2],
                a: desc.swizzle[3],
            })
            .subresource_range(vk::ImageSubresourceRange {
                aspect_mask: desc.aspect,
                base_mip_level: 0,
                level_count: mip_levels,
                base_array_layer: 0,
                layer_count: desc.view_layers,
            });
        // SAFETY: `dev` and `image` are valid handles.
        let view = match unsafe { dev.create_image_view(&view_info, None) } {
            Ok(v) => v,
            Err(e) => {
                // SAFETY: Roll back image and memory on error.
                unsafe { dev.destroy_image(image, None) };
                // SAFETY: Image was just destroyed.
                unsafe { dev.free_memory(memory, None) };
                return Err(vk_err("vkCreateImageView", e));
            }
        };
        let sampler = if let Some(sc) = desc.sampler_cfg {
            let eff_sc = sc.for_view_format_and_aspect(desc.vk_format, desc.aspect);
            let mut reduction_info = eff_sc.reduction_mode_create_info();
            if reduction_info.is_some() && !ctx.sampler_filter_minmax_enabled() {
                // SAFETY: Roll back view, image, memory on error.
                unsafe { dev.destroy_image_view(view, None) };
                // SAFETY: View was just destroyed.
                unsafe { dev.destroy_image(image, None) };
                // SAFETY: Image was just destroyed.
                unsafe { dev.free_memory(memory, None) };
                return Err(E::UnsupportedDeviceFeature("sampler_filter_minmax"));
            }
            let mut info = eff_sc.to_vk_create_info(false, 1.0, 0.0);
            if let Some(ref mut ri) = reduction_info {
                info = info.push_next(ri);
            }
            // SAFETY: `dev` is live and `info` (plus optional `reduction_info`) stay alive across the call.
            match unsafe { dev.create_sampler(&info, None) } {
                Ok(s) => Some(s),
                Err(e) => {
                    // SAFETY: Roll back view, image, memory on error.
                    unsafe { dev.destroy_image_view(view, None) };
                    // SAFETY: View was just destroyed.
                    unsafe { dev.destroy_image(image, None) };
                    // SAFETY: Image was just destroyed.
                    unsafe { dev.free_memory(memory, None) };
                    return Err(vk_err("vkCreateSampler", e));
                }
            }
        } else {
            None
        };
        (image, memory, view, sampler)
    };
    let staging = if desc.metadata_only {
        None
    } else {
        let staging_len = u64::try_from(desc.pixels.len().max(4)).unwrap_or(4);
        let pooled = if desc.writable {
            readback_staging_pool.and_then(|p| take_pooled_buffer(p, staging_len))
        } else {
            upload_staging_pool.and_then(|p| take_pooled_buffer(p, staging_len))
        };
        match if let Some(b) = pooled {
            Ok(b)
        } else if desc.writable {
            VkBufferEntry::create_readback(ctx, staging_len, STAGING_BUF_USAGE)
        } else {
            VkBufferEntry::create(
                ctx,
                staging_len,
                STAGING_BUF_USAGE,
                HOST_VISIBLE_COHERENT,
                true,
            )
        } {
            Ok(b) => Some(b),
            Err(e) => {
                if let Some(s) = sampler {
                    // SAFETY: Roll back sampler on error.
                    unsafe { dev.destroy_sampler(s, None) };
                }
                // SAFETY: Roll back view, image, memory on error.
                unsafe { dev.destroy_image_view(view, None) };
                // SAFETY: View was just destroyed.
                unsafe { dev.destroy_image(image, None) };
                // SAFETY: Image was just destroyed.
                unsafe { dev.free_memory(memory, None) };
                return Err(e);
            }
        }
    };
    let ti = TransientImage {
        pool_key: Some(pool_key),
        image,
        memory,
        view,
        sampler,
        staging,
        aspect: desc.aspect,
        width,
        height,
        depth,
        array_layers,
        mip_levels,
        mip_regions: Arc::from(desc.mip_regions),
        binding: desc.binding,
        writable: desc.writable,
        metadata_only: desc.metadata_only,
        byte_len: desc.pixels.len(),
    };
    if let Some(staging) = ti.staging.as_ref()
        && let Err(e) = staging.write_host(ctx, desc.pixels)
    {
        ti.destroy(ctx);
        return Err(e);
    }
    Ok(ti)
}

#[derive(Clone, Copy)]
pub(crate) struct ImageBarrierSpec {
    pub(crate) old_layout: vk::ImageLayout,
    pub(crate) new_layout: vk::ImageLayout,
    pub(crate) src_stage: vk::PipelineStageFlags,
    pub(crate) src_access: vk::AccessFlags,
    pub(crate) dst_stage: vk::PipelineStageFlags,
    pub(crate) dst_access: vk::AccessFlags,
    pub(crate) aspect: vk::ImageAspectFlags,
    pub(crate) mip_levels: u32,
    pub(crate) array_layers: u32,
}

pub(crate) fn cmd_image_layout_barrier(
    dev: &ash::Device,
    cmd: vk::CommandBuffer,
    image: vk::Image,
    spec: ImageBarrierSpec,
) {
    let barrier = vk::ImageMemoryBarrier::default()
        .old_layout(spec.old_layout)
        .new_layout(spec.new_layout)
        .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
        .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
        .image(image)
        .subresource_range(vk::ImageSubresourceRange {
            aspect_mask: spec.aspect,
            base_mip_level: 0,
            level_count: spec.mip_levels.max(1),
            base_array_layer: 0,
            layer_count: spec.array_layers.max(1),
        })
        .src_access_mask(spec.src_access)
        .dst_access_mask(spec.dst_access);
    // SAFETY: `cmd` is recording and `image` is a valid handle belonging to `dev`.
    unsafe {
        dev.cmd_pipeline_barrier(
            cmd,
            spec.src_stage,
            spec.dst_stage,
            vk::DependencyFlags::empty(),
            &[],
            &[],
            std::slice::from_ref(&barrier),
        );
    }
}

pub(crate) struct TransientTexelBuffer {
    pub(crate) binding: u32,
    pub(crate) buffer: VkBufferEntry,
    pub(crate) view: vk::BufferView,
    pub(crate) byte_len: usize,
    pub(crate) writable: bool,
}

impl TransientTexelBuffer {
    pub(crate) fn create(
        ctx: &VkHeadlessContext,
        binding: u32,
        vk_format: vk::Format,
        pixels: &[u8],
        writable: bool,
    ) -> Result<Self, E> {
        Self::create_with_usage(
            ctx,
            binding,
            vk_format,
            pixels,
            None,
            vk::BufferUsageFlags::STORAGE_TEXEL_BUFFER,
            writable,
        )
    }

    pub(crate) fn create_uniform(
        ctx: &VkHeadlessContext,
        binding: u32,
        vk_format: vk::Format,
        pixels: &[u8],
        metadata_only_width: Option<u32>,
    ) -> Result<Self, E> {
        Self::create_with_usage(
            ctx,
            binding,
            vk_format,
            pixels,
            metadata_only_width,
            vk::BufferUsageFlags::UNIFORM_TEXEL_BUFFER,
            false,
        )
    }

    fn create_with_usage(
        ctx: &VkHeadlessContext,
        binding: u32,
        vk_format: vk::Format,
        pixels: &[u8],
        metadata_only_width: Option<u32>,
        usage: vk::BufferUsageFlags,
        writable: bool,
    ) -> Result<Self, E> {
        let byte_len = pixels.len();
        let (alloc_size, view_range) = if byte_len == 0
            && let Some(width) = metadata_only_width
            && width > 0
        {
            // Metadata-only (`TXQ`) query on `OpTypeImage Dim=Buffer`: size the buffer view to
            // `width * 4` bytes (matching `R8G8B8A8_UNORM` metadata format) so `OpImageQuerySize`
            // reports the exact texel count.
            let max_bytes = u64::try_from(viberden_gpu_core::maxwell::DEFAULT_MAX_SURFACE_BYTES)
                .unwrap_or(64 * 1024 * 1024);
            let meta_bytes = u64::from(width).saturating_mul(4).clamp(16, max_bytes);
            (meta_bytes, meta_bytes)
        } else {
            let alloc = u64::try_from(byte_len.max(16)).unwrap_or(16);
            let range = if byte_len == 0 {
                vk::WHOLE_SIZE
            } else {
                u64::try_from(byte_len).unwrap_or(vk::WHOLE_SIZE)
            };
            (alloc, range)
        };
        let buffer = if writable {
            VkBufferEntry::create_readback(ctx, alloc_size, usage)?
        } else {
            VkBufferEntry::create(ctx, alloc_size, usage, HOST_VISIBLE_COHERENT, true)?
        };
        if !pixels.is_empty()
            && let Err(err) = buffer.write_host(ctx, pixels)
        {
            buffer.destroy(ctx);
            return Err(err);
        }
        let (_, dev) = dev_handles(ctx)?;
        let view_info = vk::BufferViewCreateInfo::default()
            .buffer(buffer.buffer)
            .format(vk_format)
            .offset(0)
            .range(view_range);
        // SAFETY: `dev` and `buffer.buffer` are live; `offset = 0` is aligned and `view_range`
        // spans the exact initialized texel array.
        let view = match unsafe { dev.create_buffer_view(&view_info, None) } {
            Ok(v) => v,
            Err(e) => {
                buffer.destroy(ctx);
                return Err(vk_err("vkCreateBufferView", e));
            }
        };
        Ok(Self {
            binding,
            buffer,
            view,
            byte_len,
            writable,
        })
    }

    pub(crate) fn destroy(self, ctx: &VkHeadlessContext) {
        if let Ok((_, dev)) = dev_handles(ctx)
            && self.view != vk::BufferView::null()
        {
            // SAFETY: GPU work referencing `self.view` has completed; `view` belongs to `dev`.
            unsafe { dev.destroy_buffer_view(self.view, None) };
        }
        self.buffer.destroy(ctx);
    }
}

struct TransientDispatchState {
    pool: vk::DescriptorPool,
    ubo_bufs: Vec<(u32, VkBufferEntry)>,
    ssbo_bufs: Vec<(u32, VkBufferEntry, usize, bool)>,
    ssbo_descs: Vec<(u32, vk::Buffer, u64, u64)>,
    storage_imgs: Vec<TransientImage>,
    storage_texel_bufs: Vec<TransientTexelBuffer>,
    sampled_imgs: Vec<TransientImage>,
    sampled_texel_bufs: Vec<TransientTexelBuffer>,
}

impl TransientDispatchState {
    fn destroy(self, ctx: &VkHeadlessContext) {
        if let Ok((_, dev)) = dev_handles(ctx)
            && self.pool != vk::DescriptorPool::null()
        {
            // SAFETY: GPU work completed before teardown; `pool` belongs to `dev`.
            unsafe { dev.destroy_descriptor_pool(self.pool, None) };
        }
        for (_, b) in self.ubo_bufs {
            b.destroy(ctx);
        }
        for (_, b, _, _) in self.ssbo_bufs {
            b.destroy(ctx);
        }
        for img in self.storage_imgs {
            img.destroy(ctx);
        }
        for tb in self.storage_texel_bufs {
            tb.destroy(ctx);
        }
        for img in self.sampled_imgs {
            img.destroy(ctx);
        }
        for tb in self.sampled_texel_bufs {
            tb.destroy(ctx);
        }
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "each argument is a separate pool to return buffers to"
    )]
    fn recycle_into(
        mut self,
        ctx: &VkHeadlessContext,
        ubo_pool: &mut Vec<VkBufferEntry>,
        ssbo_upload_pool: &mut Vec<VkBufferEntry>,
        ssbo_readback_pool: &mut Vec<VkBufferEntry>,
        image_pool: &mut Vec<(PooledComputeImageKey, PooledComputeImage)>,
        img_upload_staging_pool: &mut Vec<VkBufferEntry>,
        img_readback_staging_pool: &mut Vec<VkBufferEntry>,
    ) {
        const MAX_POOL: usize = 128;
        const MAX_IMG_POOL: usize = 256;
        if let Ok((_, dev)) = dev_handles(ctx)
            && self.pool != vk::DescriptorPool::null()
        {
            // SAFETY: GPU work completed before teardown; `pool` belongs to `dev`.
            unsafe { dev.destroy_descriptor_pool(self.pool, None) };
            self.pool = vk::DescriptorPool::null();
        }
        for (_, b) in self.ubo_bufs.drain(..) {
            if ubo_pool.len() < MAX_POOL {
                ubo_pool.push(b);
            } else {
                b.destroy(ctx);
            }
        }
        for (_, b, _, writable) in self.ssbo_bufs.drain(..) {
            let pool = if writable {
                &mut *ssbo_readback_pool
            } else {
                &mut *ssbo_upload_pool
            };
            if pool.len() < MAX_POOL {
                pool.push(b);
            } else {
                b.destroy(ctx);
            }
        }
        for tb in self
            .storage_texel_bufs
            .drain(..)
            .chain(self.sampled_texel_bufs.drain(..))
        {
            tb.destroy(ctx);
        }
        for mut img in self
            .storage_imgs
            .drain(..)
            .chain(self.sampled_imgs.drain(..))
        {
            if let Some(staging) = img.staging.take() {
                let pool = if img.writable {
                    &mut *img_readback_staging_pool
                } else {
                    &mut *img_upload_staging_pool
                };
                if pool.len() < MAX_POOL {
                    pool.push(staging);
                } else {
                    staging.destroy(ctx);
                }
            }
            if let Some(key) = img.pool_key.take()
                && image_pool.len() < MAX_IMG_POOL
            {
                image_pool.push((
                    key,
                    PooledComputeImage {
                        image: img.image,
                        memory: img.memory,
                        view: img.view,
                        sampler: img.sampler,
                    },
                ));
            } else {
                img.destroy(ctx);
            }
        }
    }
}

pub(crate) fn take_pooled_buffer(
    pool: &mut Vec<VkBufferEntry>,
    min_size: u64,
) -> Option<VkBufferEntry> {
    let max_size = min_size.saturating_mul(4).max(65_536);
    let best_idx = pool
        .iter()
        .enumerate()
        .filter(|(_, b)| b.size_bytes >= min_size && b.size_bytes <= max_size)
        .min_by_key(|(_, b)| b.size_bytes)
        .map(|(i, _)| i)?;
    Some(pool.swap_remove(best_idx))
}

impl ComputeWorker {
    fn get_or_create_pipeline(
        &mut self,
        spirv: &[u32],
        bindings: &[(u32, vk::DescriptorType)],
    ) -> Result<(vk::DescriptorSetLayout, vk::PipelineLayout, vk::Pipeline), E> {
        let key = ComputePipelineKey {
            spirv_hash: hash_spirv_words(spirv, TRANSLATOR_REVISION),
            bindings: bindings.iter().map(|&(b, ty)| (b, ty.as_raw())).collect(),
            uses_bindless_heap: false,
            use_push_descriptors: false,
        };
        if let Some(entry) = self.pipelines.get(&key) {
            return Ok((entry.set_layout, entry.pipeline_layout, entry.pipeline));
        }
        if self.pipelines.len() >= MAX_CACHED_COMPUTE_PIPELINES
            && let Some(evict_key) = self.pipelines.keys().next().cloned()
            && let Some(entry) = self.pipelines.remove(&evict_key)
        {
            let (_, dev) = dev_handles(&self.ctx)?;
            entry.destroy(dev);
        }
        let created =
            create_compute_pipeline(&self.ctx, spirv, bindings, false, vk::PipelineCache::null())?;
        let out = (
            created.set_layout,
            created.pipeline_layout,
            created.pipeline,
        );
        self.pipelines.insert(key, created);
        self.pipelines_cached.store(
            u64::try_from(self.pipelines.len()).unwrap_or(u64::MAX),
            Ordering::Relaxed,
        );
        Ok(out)
    }

    fn record_image_uploads(
        dev: &ash::Device,
        cmd: vk::CommandBuffer,
        state: &TransientDispatchState,
    ) {
        for (img, final_layout, final_access) in state
            .storage_imgs
            .iter()
            .map(|i| (i, vk::ImageLayout::GENERAL, SHADER_READ_WRITE_ACCESS))
            .chain(state.sampled_imgs.iter().map(|i| {
                (
                    i,
                    vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                    vk::AccessFlags::SHADER_READ,
                )
            }))
        {
            if img.metadata_only {
                // Query-only (`TXQ`) image: transition directly to `SHADER_READ_ONLY_OPTIMAL`
                // without staging buffer allocation or texel copy.
                cmd_image_layout_barrier(
                    dev,
                    cmd,
                    img.image,
                    ImageBarrierSpec {
                        old_layout: vk::ImageLayout::UNDEFINED,
                        new_layout: final_layout,
                        src_stage: vk::PipelineStageFlags::TOP_OF_PIPE,
                        src_access: vk::AccessFlags::empty(),
                        dst_stage: vk::PipelineStageFlags::COMPUTE_SHADER,
                        dst_access: final_access,
                        aspect: img.aspect,
                        mip_levels: img.mip_levels,
                        array_layers: img.array_layers,
                    },
                );
                continue;
            }
            let Some(staging) = img.staging.as_ref() else {
                continue;
            };
            cmd_image_layout_barrier(
                dev,
                cmd,
                img.image,
                ImageBarrierSpec {
                    old_layout: vk::ImageLayout::UNDEFINED,
                    new_layout: vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                    src_stage: vk::PipelineStageFlags::TOP_OF_PIPE,
                    src_access: vk::AccessFlags::empty(),
                    dst_stage: vk::PipelineStageFlags::TRANSFER,
                    dst_access: vk::AccessFlags::TRANSFER_WRITE,
                    aspect: img.aspect,
                    mip_levels: img.mip_levels,
                    array_layers: img.array_layers,
                },
            );
            let copies: Vec<vk::BufferImageCopy> = if img.mip_regions.is_empty() {
                vec![
                    vk::BufferImageCopy::default()
                        .image_subresource(vk::ImageSubresourceLayers {
                            aspect_mask: img.aspect,
                            mip_level: 0,
                            base_array_layer: 0,
                            layer_count: img.array_layers.max(1),
                        })
                        .image_extent(vk::Extent3D {
                            width: img.width,
                            height: img.height,
                            depth: img.depth,
                        }),
                ]
            } else {
                img.mip_regions
                    .iter()
                    .map(|reg| {
                        vk::BufferImageCopy::default()
                            .buffer_offset(reg.buffer_offset)
                            .buffer_row_length(reg.buffer_row_length)
                            .buffer_image_height(reg.buffer_image_height)
                            .image_subresource(vk::ImageSubresourceLayers {
                                aspect_mask: img.aspect,
                                mip_level: reg.mip_level,
                                base_array_layer: 0,
                                layer_count: img.array_layers.max(1),
                            })
                            .image_extent(vk::Extent3D {
                                width: reg.width.max(1),
                                height: reg.height.max(1),
                                depth: reg.depth.max(1),
                            })
                    })
                    .collect()
            };
            // SAFETY: `cmd` is recording; `staging.buffer` and `img.image` are valid.
            unsafe {
                dev.cmd_copy_buffer_to_image(
                    cmd,
                    staging.buffer,
                    img.image,
                    vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                    &copies,
                );
            }
            cmd_image_layout_barrier(
                dev,
                cmd,
                img.image,
                ImageBarrierSpec {
                    old_layout: vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                    new_layout: final_layout,
                    src_stage: vk::PipelineStageFlags::TRANSFER,
                    src_access: vk::AccessFlags::TRANSFER_WRITE,
                    dst_stage: vk::PipelineStageFlags::COMPUTE_SHADER,
                    dst_access: final_access,
                    aspect: img.aspect,
                    mip_levels: img.mip_levels,
                    array_layers: img.array_layers,
                },
            );
        }
    }

    fn record_image_readbacks(
        dev: &ash::Device,
        cmd: vk::CommandBuffer,
        state: &TransientDispatchState,
    ) {
        for img in state.storage_imgs.iter().filter(|i| i.writable) {
            let Some(staging) = img.staging.as_ref() else {
                continue;
            };
            cmd_image_layout_barrier(
                dev,
                cmd,
                img.image,
                ImageBarrierSpec {
                    old_layout: vk::ImageLayout::GENERAL,
                    new_layout: vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                    src_stage: vk::PipelineStageFlags::COMPUTE_SHADER,
                    src_access: vk::AccessFlags::SHADER_WRITE,
                    dst_stage: vk::PipelineStageFlags::TRANSFER,
                    dst_access: vk::AccessFlags::TRANSFER_READ,
                    aspect: img.aspect,
                    mip_levels: img.mip_levels,
                    array_layers: img.array_layers,
                },
            );
            let region = vk::BufferImageCopy::default()
                .image_subresource(vk::ImageSubresourceLayers {
                    aspect_mask: img.aspect,
                    mip_level: 0,
                    base_array_layer: 0,
                    layer_count: img.array_layers.max(1),
                })
                .image_extent(vk::Extent3D {
                    width: img.width,
                    height: img.height,
                    depth: img.depth,
                });
            // SAFETY: `cmd` is recording; `img.image` and `staging.buffer` are valid.
            unsafe {
                dev.cmd_copy_image_to_buffer(
                    cmd,
                    img.image,
                    vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                    staging.buffer,
                    std::slice::from_ref(&region),
                );
            }
            let xfer_barrier = vk::MemoryBarrier::default()
                .src_access_mask(vk::AccessFlags::TRANSFER_WRITE)
                .dst_access_mask(vk::AccessFlags::HOST_READ);
            // SAFETY: `cmd` is recording; makes transfer write visible to host readback.
            unsafe {
                dev.cmd_pipeline_barrier(
                    cmd,
                    vk::PipelineStageFlags::TRANSFER,
                    vk::PipelineStageFlags::HOST,
                    vk::DependencyFlags::empty(),
                    std::slice::from_ref(&xfer_barrier),
                    &[],
                    &[],
                );
            }
        }
    }

    fn record_and_submit_compute(
        &mut self,
        pipeline: vk::Pipeline,
        pipeline_layout: vk::PipelineLayout,
        desc_set: vk::DescriptorSet,
        grid: [u32; 3],
        state: &TransientDispatchState,
    ) -> Result<(), E> {
        let (h, dev) = dev_handles(&self.ctx)?;
        let cmd = h.command_buffer;
        // SAFETY: Previous timeline wait completed; command buffer is resettable.
        unsafe { dev.reset_command_buffer(cmd, vk::CommandBufferResetFlags::empty()) }
            .map_err(|e| vk_err("vkResetCommandBuffer", e))?;
        let begin = vk::CommandBufferBeginInfo::default()
            .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT);
        // SAFETY: `cmd` is in initial state after reset.
        unsafe { dev.begin_command_buffer(cmd, &begin) }
            .map_err(|e| vk_err("vkBeginCommandBuffer", e))?;

        Self::record_image_uploads(dev, cmd, state);

        // SAFETY: `cmd` is recording and `pipeline` is a valid compute pipeline.
        unsafe { dev.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, pipeline) };
        if desc_set != vk::DescriptorSet::null() {
            // SAFETY: `desc_set` matches `pipeline_layout` set 0.
            unsafe {
                dev.cmd_bind_descriptor_sets(
                    cmd,
                    vk::PipelineBindPoint::COMPUTE,
                    pipeline_layout,
                    0,
                    std::slice::from_ref(&desc_set),
                    &[],
                );
            }
        }
        // SAFETY: Validated non-zero compute grid within device limits.
        unsafe { dev.cmd_dispatch(cmd, grid[0], grid[1], grid[2]) };

        let mem_barrier = vk::MemoryBarrier::default()
            .src_access_mask(vk::AccessFlags::SHADER_WRITE)
            .dst_access_mask(POST_COMPUTE_DST_ACCESS);
        // SAFETY: `cmd` is recording; synchronizes compute shader writes for host/transfer reads.
        unsafe {
            dev.cmd_pipeline_barrier(
                cmd,
                vk::PipelineStageFlags::COMPUTE_SHADER,
                POST_COMPUTE_DST_STAGE,
                vk::DependencyFlags::empty(),
                std::slice::from_ref(&mem_barrier),
                &[],
                &[],
            );
        }

        Self::record_image_readbacks(dev, cmd, state);

        // SAFETY: `cmd` was begun above.
        unsafe { dev.end_command_buffer(cmd) }.map_err(|e| vk_err("vkEndCommandBuffer", e))?;

        let next_val = self
            .timeline_value
            .checked_add(1)
            .ok_or(E::FenceExhausted)?;
        let mut tl_info = vk::TimelineSemaphoreSubmitInfo::default()
            .signal_semaphore_values(std::slice::from_ref(&next_val));
        let submit = vk::SubmitInfo::default()
            .command_buffers(std::slice::from_ref(&cmd))
            .signal_semaphores(std::slice::from_ref(&h.timeline_semaphore))
            .push_next(&mut tl_info);
        // SAFETY: Queue and semaphore belong to `dev`; `submit` and `tl_info` live across call.
        unsafe { dev.queue_submit(h.queue, std::slice::from_ref(&submit), vk::Fence::null()) }
            .map_err(|e| vk_err("vkQueueSubmit", e))?;
        self.timeline_value = next_val;
        wait_timeline_semaphore_raw(dev, h.timeline_semaphore, GpuFenceSeq::new(next_val))
            .map_err(|e| vk_err("vkWaitSemaphores", e))
    }

    fn dispatch_bindings(req: &WorkerDispatchReq) -> Vec<(u32, vk::DescriptorType)> {
        let mut bindings: Vec<(u32, vk::DescriptorType)> = Vec::new();
        for (b, _) in &req.ubos {
            bindings.push((*b, vk::DescriptorType::UNIFORM_BUFFER));
        }
        for (b, _, _) in &req.ssbos {
            bindings.push((*b, vk::DescriptorType::STORAGE_BUFFER));
        }
        for group in &req.shared_ssbos {
            for &(_, b, _, _) in &group.members {
                bindings.push((b, vk::DescriptorType::STORAGE_BUFFER));
            }
        }
        for img in &req.storage_images {
            let desc_ty = if img.is_texel_buffer {
                vk::DescriptorType::STORAGE_TEXEL_BUFFER
            } else {
                vk::DescriptorType::STORAGE_IMAGE
            };
            bindings.push((img.binding, desc_ty));
        }
        for tex in &req.sampled_textures {
            let desc_ty = if tex.is_texel_buffer {
                vk::DescriptorType::UNIFORM_TEXEL_BUFFER
            } else {
                vk::DescriptorType::COMBINED_IMAGE_SAMPLER
            };
            bindings.push((tex.binding, desc_ty));
        }
        bindings.sort_by_key(|&(b, _)| b);
        bindings
    }

    fn execute_dispatch(
        &mut self,
        req: &WorkerDispatchReq,
        (set_layout, pipeline_layout, pipeline): (
            vk::DescriptorSetLayout,
            vk::PipelineLayout,
            vk::Pipeline,
        ),
    ) -> Result<WorkerDispatchOk, E> {
        let mut state = TransientDispatchState {
            pool: vk::DescriptorPool::null(),
            ubo_bufs: Vec::with_capacity(req.ubos.len()),
            ssbo_bufs: Vec::with_capacity(req.ssbos.len().saturating_add(req.shared_ssbos.len())),
            ssbo_descs: Vec::with_capacity(
                req.ssbos.len().saturating_add(
                    req.shared_ssbos
                        .iter()
                        .map(|g| g.members.len())
                        .sum::<usize>(),
                ),
            ),
            storage_imgs: Vec::with_capacity(req.storage_images.len()),
            storage_texel_bufs: Vec::new(),
            sampled_imgs: Vec::with_capacity(req.sampled_textures.len()),
            sampled_texel_bufs: Vec::new(),
        };

        let setup_res = self.populate_dispatch_resources(req, set_layout, &mut state);
        let desc_set = match setup_res {
            Ok(ds) => ds,
            Err(e) => {
                state.destroy(&self.ctx);
                return Err(e);
            }
        };

        let run_res =
            self.record_and_submit_compute(pipeline, pipeline_layout, desc_set, req.grid, &state);
        if let Err(e) = run_res {
            state.destroy(&self.ctx);
            return Err(e);
        }

        let mut ssbo_out = Vec::new();
        for &(binding, ref buf, len, writable) in &state.ssbo_bufs {
            if writable {
                match buf.read_host(&self.ctx, len) {
                    Ok(bytes) => ssbo_out.push((binding, bytes)),
                    Err(e) => {
                        state.destroy(&self.ctx);
                        return Err(e);
                    }
                }
            }
        }
        let mut img_out = Vec::new();
        for img in &state.storage_imgs {
            if img.writable
                && let Some(staging) = img.staging.as_ref()
            {
                match staging.read_host(&self.ctx, img.byte_len) {
                    Ok(bytes) => img_out.push((img.binding, bytes)),
                    Err(e) => {
                        state.destroy(&self.ctx);
                        return Err(e);
                    }
                }
            }
        }
        for tb in &state.storage_texel_bufs {
            if tb.writable {
                match tb.buffer.read_host(&self.ctx, tb.byte_len) {
                    Ok(bytes) => img_out.push((tb.binding, bytes)),
                    Err(e) => {
                        state.destroy(&self.ctx);
                        return Err(e);
                    }
                }
            }
        }
        state.recycle_into(
            &self.ctx,
            &mut self.ubo_pool,
            &mut self.ssbo_upload_pool,
            &mut self.ssbo_readback_pool,
            &mut self.image_pool,
            &mut self.img_upload_staging_pool,
            &mut self.img_readback_staging_pool,
        );
        Ok((ssbo_out, img_out))
    }

    #[expect(
        clippy::too_many_lines,
        reason = "fills one resource list per binding kind"
    )]
    fn populate_dispatch_resources(
        &mut self,
        req: &WorkerDispatchReq,
        set_layout: vk::DescriptorSetLayout,
        state: &mut TransientDispatchState,
    ) -> Result<vk::DescriptorSet, E> {
        for (binding, data) in &req.ubos {
            let size = u64::try_from(data.len().max(16)).unwrap_or(16);
            let buf = match take_pooled_buffer(&mut self.ubo_pool, size) {
                Some(b) => b,
                None => VkBufferEntry::create(
                    &self.ctx,
                    size,
                    vk::BufferUsageFlags::UNIFORM_BUFFER,
                    HOST_VISIBLE_COHERENT,
                    true,
                )?,
            };
            let idx = state.ubo_bufs.len();
            state.ubo_bufs.push((*binding, buf));
            if let Some((_, entry)) = state.ubo_bufs.get(idx) {
                entry.write_host(&self.ctx, data)?;
            }
        }
        for (binding, data, writable) in &req.ssbos {
            let size = u64::try_from(data.len().max(4)).unwrap_or(4);
            let buf = if *writable {
                match take_pooled_buffer(&mut self.ssbo_readback_pool, size) {
                    Some(b) => b,
                    None => VkBufferEntry::create_readback(
                        &self.ctx,
                        size,
                        vk::BufferUsageFlags::STORAGE_BUFFER,
                    )?,
                }
            } else {
                match take_pooled_buffer(&mut self.ssbo_upload_pool, size) {
                    Some(b) => b,
                    None => VkBufferEntry::create(
                        &self.ctx,
                        size,
                        vk::BufferUsageFlags::STORAGE_BUFFER,
                        HOST_VISIBLE_COHERENT,
                        true,
                    )?,
                }
            };
            let vk_buf = buf.buffer;
            let idx = state.ssbo_bufs.len();
            state.ssbo_bufs.push((*binding, buf, data.len(), *writable));
            if let Some((_, entry, _, _)) = state.ssbo_bufs.get(idx) {
                entry.write_host(&self.ctx, data)?;
            }
            state.ssbo_descs.push((*binding, vk_buf, 0, size));
        }
        for group in &req.shared_ssbos {
            let group_len = u64::try_from(group.bytes.len())
                .map_err(|_| E::RecorderStateViolation("ssbo_range_overflow"))?;
            validate_shared_ssbo_group_bounds(
                group_len,
                &group.members,
                self.min_ssbo_offset_align,
            )?;
            let buf = if group.writable {
                match take_pooled_buffer(&mut self.ssbo_readback_pool, group_len) {
                    Some(b) => b,
                    None => VkBufferEntry::create_readback(
                        &self.ctx,
                        group_len,
                        vk::BufferUsageFlags::STORAGE_BUFFER,
                    )?,
                }
            } else {
                match take_pooled_buffer(&mut self.ssbo_upload_pool, group_len) {
                    Some(b) => b,
                    None => VkBufferEntry::create(
                        &self.ctx,
                        group_len,
                        vk::BufferUsageFlags::STORAGE_BUFFER,
                        HOST_VISIBLE_COHERENT,
                        true,
                    )?,
                }
            };
            let vk_buf = buf.buffer;
            let idx = state.ssbo_bufs.len();
            state.ssbo_bufs.push((
                group.readback_binding,
                buf,
                group.bytes.len(),
                group.writable,
            ));
            if let Some((_, entry, _, _)) = state.ssbo_bufs.get(idx) {
                entry.write_host(&self.ctx, &group.bytes)?;
            }
            for &(_, binding, offset, range) in &group.members {
                if state.ssbo_descs.iter().any(|&(b, _, _, _)| b == binding) {
                    return Err(E::RecorderStateViolation("duplicate_shared_ssbo_member"));
                }
                state.ssbo_descs.push((binding, vk_buf, offset, range));
            }
        }
        let id_swiz = [
            vk::ComponentSwizzle::IDENTITY,
            vk::ComponentSwizzle::IDENTITY,
            vk::ComponentSwizzle::IDENTITY,
            vk::ComponentSwizzle::IDENTITY,
        ];
        for img in &req.storage_images {
            if img.is_texel_buffer {
                let tb = TransientTexelBuffer::create(
                    &self.ctx,
                    img.binding,
                    img.vk_format,
                    &img.pixels,
                    img.writable,
                )?;
                state.storage_texel_bufs.push(tb);
                continue;
            }
            let ti = create_transient_image_pooled(
                &self.ctx,
                &TransientImageDesc {
                    target: img.target,
                    vk_format: img.vk_format,
                    aspect: vk::ImageAspectFlags::COLOR,
                    width: img.width,
                    height: img.height,
                    depth: img.depth,
                    array_layers: img.array_layers,
                    view_layers: img.array_layers,
                    mip_levels: 1,
                    usage: STORAGE_IMG_USAGE,
                    swizzle: id_swiz,
                    sampler_cfg: None,
                    mip_regions: &[],
                    pixels: &img.pixels,
                    binding: img.binding,
                    writable: img.writable,
                    metadata_only: false,
                },
                Some(&mut self.image_pool),
                Some(&mut self.img_upload_staging_pool),
                Some(&mut self.img_readback_staging_pool),
            )?;
            state.storage_imgs.push(ti);
        }
        for tex in &req.sampled_textures {
            if tex.is_texel_buffer {
                let tb = TransientTexelBuffer::create_uniform(
                    &self.ctx,
                    tex.binding,
                    tex.vk_format,
                    &tex.pixels,
                    tex.metadata_only.then_some(tex.width),
                )?;
                state.sampled_texel_bufs.push(tb);
                continue;
            }
            let ti = create_transient_image_pooled(
                &self.ctx,
                &TransientImageDesc {
                    target: tex.target,
                    vk_format: tex.vk_format,
                    aspect: tex.aspect,
                    width: tex.width,
                    height: tex.height,
                    depth: tex.depth,
                    array_layers: tex.array_layers,
                    view_layers: tex.view_layers,
                    mip_levels: tex.mip_levels,
                    usage: SAMPLED_IMG_USAGE,
                    swizzle: tex.swizzle,
                    sampler_cfg: Some(tex.sampler),
                    mip_regions: &tex.mip_regions,
                    pixels: &tex.pixels,
                    binding: tex.binding,
                    writable: false,
                    metadata_only: tex.metadata_only,
                },
                Some(&mut self.image_pool),
                Some(&mut self.img_upload_staging_pool),
                Some(&mut self.img_readback_staging_pool),
            )?;
            state.sampled_imgs.push(ti);
        }
        self.allocate_and_write_descriptor_set(set_layout, state)
    }

    #[expect(
        clippy::too_many_lines,
        reason = "writes one descriptor per binding kind of the set"
    )]
    fn allocate_and_write_descriptor_set(
        &self,
        set_layout: vk::DescriptorSetLayout,
        state: &mut TransientDispatchState,
    ) -> Result<vk::DescriptorSet, E> {
        let mut pool_sizes = Vec::new();
        for (ty, count) in [
            (vk::DescriptorType::UNIFORM_BUFFER, state.ubo_bufs.len()),
            (vk::DescriptorType::STORAGE_BUFFER, state.ssbo_descs.len()),
            (vk::DescriptorType::STORAGE_IMAGE, state.storage_imgs.len()),
            (
                vk::DescriptorType::STORAGE_TEXEL_BUFFER,
                state.storage_texel_bufs.len(),
            ),
            (
                vk::DescriptorType::COMBINED_IMAGE_SAMPLER,
                state.sampled_imgs.len(),
            ),
            (
                vk::DescriptorType::UNIFORM_TEXEL_BUFFER,
                state.sampled_texel_bufs.len(),
            ),
        ] {
            if count > 0 {
                pool_sizes.push(vk::DescriptorPoolSize {
                    ty,
                    descriptor_count: u32::try_from(count).unwrap_or(1),
                });
            }
        }
        if pool_sizes.is_empty() {
            return Ok(vk::DescriptorSet::null());
        }

        let (_, dev) = dev_handles(&self.ctx)?;
        let pool_info = vk::DescriptorPoolCreateInfo::default()
            .max_sets(1)
            .pool_sizes(&pool_sizes);
        // SAFETY: `dev` is live and `pool_sizes` is non-empty.
        state.pool = unsafe { dev.create_descriptor_pool(&pool_info, None) }
            .map_err(|e| vk_err("vkCreateDescriptorPool", e))?;
        let alloc_info = vk::DescriptorSetAllocateInfo::default()
            .descriptor_pool(state.pool)
            .set_layouts(std::slice::from_ref(&set_layout));
        // SAFETY: `state.pool` and `set_layout` are valid handles on `dev`.
        let sets = unsafe { dev.allocate_descriptor_sets(&alloc_info) }
            .map_err(|e| vk_err("vkAllocateDescriptorSets", e))?;
        let desc_set = sets.first().copied().ok_or_else(|| {
            vk_err(
                "vkAllocateDescriptorSets",
                vk::Result::ERROR_INITIALIZATION_FAILED,
            )
        })?;

        let mut buf_infos =
            Vec::with_capacity(state.ubo_bufs.len().saturating_add(state.ssbo_descs.len()));
        for (_, b) in &state.ubo_bufs {
            buf_infos.push(
                vk::DescriptorBufferInfo::default()
                    .buffer(b.buffer)
                    .range(vk::WHOLE_SIZE),
            );
        }
        for &(_, buffer, offset, range) in &state.ssbo_descs {
            buf_infos.push(
                vk::DescriptorBufferInfo::default()
                    .buffer(buffer)
                    .offset(offset)
                    .range(range),
            );
        }
        let mut img_infos = Vec::with_capacity(
            state
                .storage_imgs
                .len()
                .saturating_add(state.sampled_imgs.len()),
        );
        for img in &state.storage_imgs {
            img_infos.push(
                vk::DescriptorImageInfo::default()
                    .image_view(img.view)
                    .image_layout(vk::ImageLayout::GENERAL),
            );
        }
        for img in &state.sampled_imgs {
            img_infos.push(
                vk::DescriptorImageInfo::default()
                    .sampler(img.sampler.unwrap_or(vk::Sampler::null()))
                    .image_view(img.view)
                    .image_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL),
            );
        }

        let mut writes = Vec::new();
        let mut bi = 0usize;
        for &(binding, _) in &state.ubo_bufs {
            if let Some(info) = buf_infos.get(bi) {
                writes.push(
                    vk::WriteDescriptorSet::default()
                        .dst_set(desc_set)
                        .dst_binding(binding)
                        .descriptor_type(vk::DescriptorType::UNIFORM_BUFFER)
                        .buffer_info(std::slice::from_ref(info)),
                );
            }
            bi = bi.saturating_add(1);
        }
        for &(binding, _, _, _) in &state.ssbo_descs {
            let (binding, element) = viberden_shader::split_array_binding(binding);
            if let Some(info) = buf_infos.get(bi) {
                writes.push(
                    vk::WriteDescriptorSet::default()
                        .dst_set(desc_set)
                        .dst_binding(binding)
                        .dst_array_element(element)
                        .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                        .buffer_info(std::slice::from_ref(info)),
                );
            }
            bi = bi.saturating_add(1);
        }
        let mut ii = 0usize;
        for img in &state.storage_imgs {
            if let Some(info) = img_infos.get(ii) {
                writes.push(
                    vk::WriteDescriptorSet::default()
                        .dst_set(desc_set)
                        .dst_binding(img.binding)
                        .descriptor_type(vk::DescriptorType::STORAGE_IMAGE)
                        .image_info(std::slice::from_ref(info)),
                );
            }
            ii = ii.saturating_add(1);
        }
        for tb in &state.storage_texel_bufs {
            writes.push(
                vk::WriteDescriptorSet::default()
                    .dst_set(desc_set)
                    .dst_binding(tb.binding)
                    .descriptor_type(vk::DescriptorType::STORAGE_TEXEL_BUFFER)
                    .texel_buffer_view(std::slice::from_ref(&tb.view)),
            );
        }
        for img in &state.sampled_imgs {
            if let Some(info) = img_infos.get(ii) {
                writes.push(
                    vk::WriteDescriptorSet::default()
                        .dst_set(desc_set)
                        .dst_binding(img.binding)
                        .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                        .image_info(std::slice::from_ref(info)),
                );
            }
            ii = ii.saturating_add(1);
        }
        for tb in &state.sampled_texel_bufs {
            writes.push(
                vk::WriteDescriptorSet::default()
                    .dst_set(desc_set)
                    .dst_binding(tb.binding)
                    .descriptor_type(vk::DescriptorType::UNIFORM_TEXEL_BUFFER)
                    .texel_buffer_view(std::slice::from_ref(&tb.view)),
            );
        }
        // SAFETY: `desc_set` and all descriptor info structs live across `vkUpdateDescriptorSets`.
        unsafe { dev.update_descriptor_sets(&writes, &[]) };
        Ok(desc_set)
    }

    fn run(mut self, rx: &mpsc::Receiver<ComputeWorkerMsg>) {
        while let Ok(msg) = rx.recv() {
            match msg {
                ComputeWorkerMsg::Dispatch { mut req, reply } => {
                    let bindings = Self::dispatch_bindings(&req);
                    let res = match self.get_or_create_pipeline(&req.spirv, &bindings) {
                        Ok(p) => {
                            self.execute_dispatch(&req, p)
                                .map_err(|err| WorkerDispatchFailure {
                                    err,
                                    rejected_spirv: None,
                                })
                        }
                        Err(err) => Err(WorkerDispatchFailure {
                            err,
                            rejected_spirv: Some(std::mem::take(&mut req.spirv)),
                        }),
                    };
                    let _ = reply.send(res);
                }
                ComputeWorkerMsg::Finish { reply } => {
                    for b in self
                        .ubo_pool
                        .drain(..)
                        .chain(self.ssbo_upload_pool.drain(..))
                        .chain(self.ssbo_readback_pool.drain(..))
                        .chain(self.img_upload_staging_pool.drain(..))
                        .chain(self.img_readback_staging_pool.drain(..))
                    {
                        b.destroy(&self.ctx);
                    }
                    for (_, img) in self.image_pool.drain(..) {
                        img.destroy(&self.ctx);
                    }
                    if let Ok((_, dev)) = dev_handles(&self.ctx) {
                        for (_, entry) in self.pipelines.drain() {
                            entry.destroy(dev);
                        }
                    }
                    let _ = reply.send(self.ctx.finish());
                    return;
                }
            }
        }
        for b in self
            .ubo_pool
            .drain(..)
            .chain(self.ssbo_upload_pool.drain(..))
            .chain(self.ssbo_readback_pool.drain(..))
            .chain(self.img_upload_staging_pool.drain(..))
            .chain(self.img_readback_staging_pool.drain(..))
        {
            b.destroy(&self.ctx);
        }
        for (_, img) in self.image_pool.drain(..) {
            img.destroy(&self.ctx);
        }
        if let Ok((_, dev)) = dev_handles(&self.ctx) {
            for (_, entry) in self.pipelines.drain() {
                entry.destroy(dev);
            }
        }
        let _ = self.ctx.finish();
    }
}

const MAX_COMPUTE_TRANSLATE_CACHE_ENTRIES: usize = 4096;
const MAX_COMPUTE_FAILED_TRANSLATE_CACHE_ENTRIES: usize = 256;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
struct ComputeTranslateCacheKey {
    isa: ShaderIsa,
    code_hash: u64,
    code_len: usize,
    caps_bits: u64,
    local_size: [u16; 3],
    shared_mem_bytes: u32,
    local_memory_size: u64,
    tex: ComputeTexTraits,
}

fn pack_compute_caps_bits(caps: &ShaderDeviceCaps) -> u64 {
    let mut bits = 0u64;
    if caps.supports_robust_buffer_access2 {
        bits |= 1;
    }
    if caps.supports_buffer_f32_atomic_add {
        bits |= 1 << 1;
    }
    if caps.supports_buffer_i64_atomics {
        bits |= 1 << 2;
    }
    if caps.supports_storage_image_read_without_format {
        bits |= 1 << 3;
    }
    if caps.supports_storage_image_write_without_format {
        bits |= 1 << 4;
    }
    if caps.supports_float16 {
        bits |= 1 << 5;
    }
    if caps.supports_fp32_denorm_flush {
        bits |= 1 << 6;
    }
    bits |= u64::from(caps.min_storage_buffer_offset_align) << 16;
    bits |= u64::from(caps.subgroup_size) << 40;
    bits
}

/// Dedicated Vulkan 1.3+ compute sink implementing [`KeplerComputeSink`].
/// Cumulative timing and byte-volume breakdown for [`VkKeplerComputeSink`] dispatches.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct ComputePerfSnapshot {
    pub dispatches: u64,
    pub shader_ns: u64,
    pub cbuf_ns: u64,
    pub cbuf_read_bytes: u64,
    pub cbuf_hits: u64,
    pub cbuf_misses: u64,
    pub cbuf_dirty_bypasses: u64,
    pub ssbo_ns: u64,
    pub ssbo_ro_bytes: u64,
    pub ssbo_rw_bytes: u64,
    pub simg_ns: u64,
    pub simg_bytes: u64,
    pub tex_ns: u64,
    pub tex_bytes: u64,
    pub alias_ns: u64,
    pub wk_ns: u64,
    pub wb_ns: u64,
    pub wb_ssbo_bytes: u64,
    pub wb_img_bytes: u64,
    pub deferred_dispatches: u64,
    pub sync_wr_ssbo_dispatches: u64,
    pub sync_wr_simg_dispatches: u64,
    pub sync_other_dispatches: u64,
    pub bus_ssbo_lands: u64,
    pub host_ssbo_lands: u64,
}

#[derive(Debug, Clone)]
pub(crate) struct CachedComputeTranslation {
    pub(crate) spirv: Arc<[u32]>,
    pub(crate) spirv_hash: [u8; 32],
    pub(crate) resources: Arc<viberden_shader::ResourceInfo>,
    /// Precomputed fixed constant-buffer bitmask read on CPU (`ssbos`, fixed `textures_2d`, fixed
    /// `storage_images`).
    pub(crate) cpu_read_cbuf_fixed: u32,
    /// `true` if any texture or storage image uses the dynamic QMD `bindless_cb_slot`.
    pub(crate) cpu_read_cbuf_uses_bindless: bool,
}

fn compute_cpu_read_cbuf_mask(resources: &viberden_shader::ResourceInfo) -> (u32, bool) {
    let mut fixed = 0u32;
    let mut uses_bindless = false;
    for ssbo in &resources.ssbos {
        if let Some(bit) = 1u32.checked_shl(ssbo.cbuf_binding) {
            fixed |= bit;
        }
    }
    for tex in &resources.textures_2d {
        if let Some(slot) = tex.cbuf_binding {
            if let Some(bit) = 1u32.checked_shl(slot) {
                fixed |= bit;
            }
        } else {
            uses_bindless = true;
        }
    }
    for img in &resources.storage_images {
        if let Some(slot) = img.handle.cbuf_binding {
            if let Some(bit) = 1u32.checked_shl(slot) {
                fixed |= bit;
            }
        } else {
            uses_bindless = true;
        }
    }
    (fixed, uses_bindless)
}

/// Shared trait allowing `ImageStage::finish_resident_compute_images` to run against either
/// `VkKeplerComputeSink` (sequential mode) or `ComputeImageContext` (split mode).
pub(crate) trait ComputeImageHost {
    fn compute_limits(&self) -> &ComputeDeviceLimits;
    fn perf_mut(&mut self) -> &mut ComputePerfSnapshot;
    fn null_tex_counter_mut(&mut self) -> &mut u64;
    fn last_vk_error_mut(&mut self) -> &mut Option<String>;
    fn note_resident_alias_reject(&mut self, detail: String);
    fn retranslate_for_resident(
        &mut self,
        qmd: &viberden_gpu_core::QmdDescriptor,
        code: &Arc<[u8]>,
        code_hash: u64,
        isa: ShaderIsa,
        tex: ComputeTexTraits,
    ) -> Result<CachedComputeTranslation, GpuExecError>;
    fn record_resident_dispatch_ok(&mut self, probed_bytes: u64);
}

/// Snapshot of counters accumulated on a split [`ComputeImageContext`].
#[derive(Debug, Default, Clone)]
pub struct ComputeImageContextPerf {
    pub perf: ComputePerfSnapshot,
    pub ssbo_alias_rejects: u64,
    pub null_texture_bindings: u64,
    pub dispatches_executed: u64,
    pub last_vk_error: Option<String>,
}

/// Self-contained compute image-phase context owned by `ImageStage` when running `DataStage || ImageStage`
/// (`docs/architecture.md` §5.4).
#[derive(Debug)]
pub struct ComputeImageContext {
    translate_config: TranslateConfig,
    compute_limits: ComputeDeviceLimits,
    caps_synced: bool,
    translation_cache:
        FxHashMap<ComputeTranslateCacheKey, (u64, Arc<[u8]>, CachedComputeTranslation)>,
    failed_translation_cache: FxHashMap<ComputeTranslateCacheKey, (u64, Arc<[u8]>, String)>,
    translation_cache_seq: u64,
    translation_cache_hits: u64,
    translation_cache_misses: u64,
    failed_translation_cache_hits: u64,
    dispatches_executed: u64,
    ssbo_alias_rejects: u64,
    ssbo_probed_bytes: u64,
    null_texture_bindings: u64,
    shader_disk_cache: Option<Arc<ShaderDiskCache>>,
    last_vk_error: Option<String>,
    perf: ComputePerfSnapshot,
}

impl ComputeImageContext {
    pub(crate) const fn knows_caps(&self) -> bool {
        self.caps_synced
    }

    /// Updates cached device capabilities once `VulkanWorker` reports them.
    pub(crate) fn sync_caps(&mut self, caps: ShaderDeviceCaps, limits: ComputeDeviceLimits) {
        if !self.caps_synced {
            self.translate_config.device_caps = caps;
            self.compute_limits = limits;
            self.caps_synced = true;
        }
    }

    /// Returns a cloneable snapshot of accumulated counters and last error.
    #[must_use]
    pub fn perf_snapshot_with_errors(&self) -> ComputeImageContextPerf {
        ComputeImageContextPerf {
            perf: self.perf,
            ssbo_alias_rejects: self.ssbo_alias_rejects,
            null_texture_bindings: self.null_texture_bindings,
            dispatches_executed: self.dispatches_executed,
            last_vk_error: self.last_vk_error.clone(),
        }
    }
}

impl ComputeImageHost for ComputeImageContext {
    fn compute_limits(&self) -> &ComputeDeviceLimits {
        &self.compute_limits
    }

    fn perf_mut(&mut self) -> &mut ComputePerfSnapshot {
        &mut self.perf
    }

    fn null_tex_counter_mut(&mut self) -> &mut u64 {
        &mut self.null_texture_bindings
    }

    fn last_vk_error_mut(&mut self) -> &mut Option<String> {
        &mut self.last_vk_error
    }

    fn note_resident_alias_reject(&mut self, detail: String) {
        self.last_vk_error = Some(detail);
        self.ssbo_alias_rejects = self.ssbo_alias_rejects.saturating_add(1);
    }

    fn retranslate_for_resident(
        &mut self,
        qmd: &viberden_gpu_core::QmdDescriptor,
        code: &Arc<[u8]>,
        code_hash: u64,
        isa: ShaderIsa,
        tex: ComputeTexTraits,
    ) -> Result<CachedComputeTranslation, GpuExecError> {
        let local_memory_size = u64::from(qmd.shader_local_memory_low_size)
            .saturating_add(u64::from(qmd.shader_local_memory_high_size));
        let key = ComputeTranslateCacheKey {
            isa,
            code_hash,
            code_len: code.len(),
            caps_bits: pack_compute_caps_bits(&self.translate_config.device_caps),
            local_size: qmd.cta_thread_dim,
            shared_mem_bytes: qmd.shared_memory_size,
            local_memory_size,
            tex,
        };
        self.translation_cache_seq = self.translation_cache_seq.wrapping_add(1).max(1);
        let seq = self.translation_cache_seq;
        if let Some((last_used, cached_code, cached)) = self.translation_cache.get_mut(&key)
            && (Arc::ptr_eq(code, cached_code) || cached_code.as_ref() == code.as_ref())
        {
            *last_used = seq;
            self.translation_cache_hits = self.translation_cache_hits.saturating_add(1);
            return Ok(cached.clone());
        }
        if let Some((last_used, cached_code, err_msg)) = self.failed_translation_cache.get_mut(&key)
            && (Arc::ptr_eq(code, cached_code) || cached_code.as_ref() == code.as_ref())
        {
            *last_used = seq;
            self.failed_translation_cache_hits =
                self.failed_translation_cache_hits.saturating_add(1);
            self.last_vk_error = Some(err_msg.clone());
            return Err(GpuExecError::InvalidSurface(
                "kepler_compute_shader_translate_failed",
            ));
        }
        let mut translate_config = build_compute_translate_config(&self.translate_config, qmd);
        translate_config.isa = isa;
        translate_config.uint_tex_mask = tex.uint_mask;
        translate_config.sint_tex_mask = tex.sint_mask;
        translate_config.unnormalized_tex_mask = tex.unnormalized_mask;
        translate_config.sampled_buffer_tex_mask = tex.sampled_buffer_mask;
        translate_config.tex_sample_grid = tex.sample_grid.0;
        let disk = self.shader_disk_cache.as_deref();
        let translated = translate_compute(disk, code, qmd, &translate_config);
        let tr = match translated {
            Ok(tr) => tr,
            Err(e) => {
                let err_msg = e.to_string();
                if self.failed_translation_cache.len() >= MAX_COMPUTE_FAILED_TRANSLATE_CACHE_ENTRIES
                    && let Some(evict_key) = self
                        .failed_translation_cache
                        .iter()
                        .min_by_key(|(_, (used, _, _))| *used)
                        .map(|(k, _)| *k)
                {
                    self.failed_translation_cache.remove(&evict_key);
                }
                self.failed_translation_cache
                    .insert(key, (seq, Arc::clone(code), err_msg.clone()));
                self.last_vk_error = Some(err_msg);
                return Err(GpuExecError::InvalidSurface(
                    "kepler_compute_shader_translate_failed",
                ));
            }
        };
        if let Err(e) = validate_spirv_subgroup_caps(
            &tr.spirv,
            ShaderStage::Compute,
            self.compute_limits.min_subgroup_size,
            self.compute_limits.subgroup_size,
            self.compute_limits.subgroup_supported_operations,
            self.compute_limits.subgroup_supported_stages,
        ) {
            self.last_vk_error = Some(e.to_string());
            return Err(GpuExecError::UnsupportedOp {
                op: "kepler_compute_subgroup_unsupported",
            });
        }
        validate_compute_shader_resources(
            &tr.resources,
            &self.translate_config.device_caps,
            &self.compute_limits,
        )?;
        self.translation_cache_misses = self.translation_cache_misses.saturating_add(1);
        if self.translation_cache.len() >= MAX_COMPUTE_TRANSLATE_CACHE_ENTRIES
            && let Some(evict_key) = self
                .translation_cache
                .iter()
                .min_by_key(|(_, (used, _, _))| *used)
                .map(|(k, _)| *k)
        {
            self.translation_cache.remove(&evict_key);
        }
        let spirv_hash =
            viberden_shader::hash_spirv_words(&tr.spirv, viberden_shader::TRANSLATOR_REVISION);
        let (cpu_read_cbuf_fixed, cpu_read_cbuf_uses_bindless) =
            compute_cpu_read_cbuf_mask(&tr.resources);
        let cached = CachedComputeTranslation {
            spirv: Arc::from(tr.spirv),
            spirv_hash,
            resources: Arc::new(tr.resources),
            cpu_read_cbuf_fixed,
            cpu_read_cbuf_uses_bindless,
        };
        self.translation_cache
            .insert(key, (seq, Arc::clone(code), cached.clone()));
        Ok(cached)
    }

    fn record_resident_dispatch_ok(&mut self, probed_bytes: u64) {
        self.ssbo_probed_bytes = self.ssbo_probed_bytes.saturating_add(probed_bytes);
        self.perf.dispatches = self.perf.dispatches.saturating_add(1);
        self.dispatches_executed = self.dispatches_executed.saturating_add(1);
    }
}

impl ComputeImageHost for VkKeplerComputeSink {
    fn compute_limits(&self) -> &ComputeDeviceLimits {
        self.compute_limits()
    }
    fn perf_mut(&mut self) -> &mut ComputePerfSnapshot {
        self.perf_mut()
    }
    fn null_tex_counter_mut(&mut self) -> &mut u64 {
        self.null_tex_counter_mut()
    }
    fn last_vk_error_mut(&mut self) -> &mut Option<String> {
        self.last_vk_error_mut()
    }
    fn note_resident_alias_reject(&mut self, detail: String) {
        self.note_resident_alias_reject(detail);
    }
    fn retranslate_for_resident(
        &mut self,
        qmd: &viberden_gpu_core::QmdDescriptor,
        code: &Arc<[u8]>,
        code_hash: u64,
        isa: ShaderIsa,
        tex: ComputeTexTraits,
    ) -> Result<CachedComputeTranslation, GpuExecError> {
        self.retranslate_for_resident(qmd, code, code_hash, isa, tex)
    }
    fn record_resident_dispatch_ok(&mut self, probed_bytes: u64) {
        self.record_resident_dispatch_ok(probed_bytes);
    }
}

pub struct VkKeplerComputeSink {
    config: VkKeplerComputeSinkConfig,
    translate_config: TranslateConfig,
    compute_limits: ComputeDeviceLimits,
    caps_synced: bool,
    synced_caps: Arc<Mutex<Option<(ShaderDeviceCaps, ComputeDeviceLimits)>>>,
    worker: Option<ComputeWorkerHandle>,
    pipelines_cached: Arc<AtomicU64>,
    dispatches_executed: u64,
    ssbo_alias_rejects: u64,
    ssbo_probed_bytes: u64,
    /// Does not receive `on_inline_cbuf_writes`; stays sound because `KeplerComputeSink` queries
    /// it with `epochs = None` and keeps no hot pages.
    ssbo_content_cache: SsboContentCache,
    shader_bytecode_cache: ShaderBytecodeCache,
    null_texture_bindings: u64,
    zero_cbuf_bindings: u64,
    translation_cache:
        FxHashMap<ComputeTranslateCacheKey, (u64, Arc<[u8]>, CachedComputeTranslation)>,
    failed_translation_cache: FxHashMap<ComputeTranslateCacheKey, (u64, Arc<[u8]>, String)>,
    translation_cache_seq: u64,
    translation_cache_hits: u64,
    translation_cache_misses: u64,
    failed_translation_cache_hits: u64,
    shader_dump: Option<ShaderDumpTarget>,
    shader_disk_cache: Option<Arc<ShaderDiskCache>>,
    failed_shader_dump_errors: u64,
    last_failed_shader_dump_error: Option<String>,
    last_vk_error: Option<String>,
    perf: ComputePerfSnapshot,
}

impl fmt::Debug for VkKeplerComputeSink {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("VkKeplerComputeSink")
            .field("validation", &self.config.validation)
            .field("worker_spawned", &self.worker.is_some())
            .field("dispatches_executed", &self.dispatches_executed)
            .field("ssbo_alias_rejects", &self.ssbo_alias_rejects)
            .field("ssbo_probed_bytes", &self.ssbo_probed_bytes)
            .finish_non_exhaustive()
    }
}

const _: fn() = || {
    fn assert_send<T: Send>() {}
    assert_send::<VkKeplerComputeSink>();
};

fn build_compute_translate_config(
    base: &TranslateConfig,
    qmd: &viberden_gpu_core::QmdDescriptor,
) -> TranslateConfig {
    let [cta_x, cta_y, cta_z] = qmd.cta_thread_dim;
    let mut cfg = base.clone();
    cfg.compute_local_size = [
        u32::from(cta_x).max(1),
        u32::from(cta_y).max(1),
        u32::from(cta_z).max(1),
    ];
    cfg.compute_shared_memory_bytes = qmd.shared_memory_size;
    cfg
}

impl VkKeplerComputeSink {
    /// Constructs a new [`VkKeplerComputeSink`] without opening Vulkan or spawning any OS thread.
    #[must_use]
    pub fn new(config: VkKeplerComputeSinkConfig) -> Self {
        let translate_config =
            TranslateConfig::from_policy_set(&config.policies, ShaderDeviceCaps::default());
        Self {
            config,
            translate_config,
            compute_limits: ComputeDeviceLimits::default(),
            caps_synced: false,
            synced_caps: Arc::new(Mutex::new(None)),
            worker: None,
            pipelines_cached: Arc::new(AtomicU64::new(0)),
            dispatches_executed: 0,
            ssbo_alias_rejects: 0,
            ssbo_probed_bytes: 0,
            ssbo_content_cache: SsboContentCache::default(),
            shader_bytecode_cache: ShaderBytecodeCache::default(),
            null_texture_bindings: 0,
            zero_cbuf_bindings: 0,
            translation_cache: FxHashMap::default(),
            failed_translation_cache: FxHashMap::default(),
            translation_cache_seq: 0,
            translation_cache_hits: 0,
            translation_cache_misses: 0,
            failed_translation_cache_hits: 0,
            shader_dump: None,
            shader_disk_cache: None,
            failed_shader_dump_errors: 0,
            last_failed_shader_dump_error: None,
            last_vk_error: None,
            perf: ComputePerfSnapshot::default(),
        }
    }

    /// Configures an optional host directory where guest compute shaders that fail translation
    /// are dumped (`cs_<hash>.bin` + `cs_<hash>.err.txt`).
    pub fn set_failed_shader_dump_dir(&mut self, dir: Option<std::path::PathBuf>) {
        self.shader_dump = dir.map(|dir| ShaderDumpTarget { dir, all: false });
    }

    /// Configures a shader dump destination; with `all: true`, every freshly translated compute
    /// shader is also written alongside its SPIR-V (`.spv`).
    pub fn set_shader_dump(&mut self, target: Option<ShaderDumpTarget>) {
        self.shader_dump = target;
    }

    /// Sets where translated shaders are kept from one run to the next.
    pub fn set_shader_disk_cache(&mut self, cache: Option<Arc<ShaderDiskCache>>) {
        self.shader_disk_cache = cache;
    }

    /// Cumulative host I/O errors encountered while dumping failed/translated compute shaders.
    #[must_use]
    pub const fn failed_shader_dump_errors(&self) -> u64 {
        self.failed_shader_dump_errors
    }

    /// Most recent host I/O error encountered while dumping a compute shader, if any.
    #[must_use]
    pub fn last_failed_shader_dump_error(&self) -> Option<&str> {
        self.last_failed_shader_dump_error.as_deref()
    }

    fn dump_failed_compute_shader(
        &self,
        code: &[u8],
        isa: ShaderIsa,
        qmd: &QmdDescriptor,
        local_memory_size: u64,
        err_msg: &str,
    ) -> Result<(), String> {
        let Some(dir) = self.shader_dump.as_ref().map(|t| &t.dir) else {
            return Ok(());
        };
        let stem = format!("cs_{:016x}", fnv1a64(code));
        std::fs::create_dir_all(dir).map_err(|err| {
            format!(
                "failed to create failed-shader dump dir `{}`: {err}",
                dir.display()
            )
        })?;
        let bin_path = dir.join(format!("{stem}.bin"));
        std::fs::write(&bin_path, code).map_err(|err| {
            format!(
                "failed to write failed compute shader binary `{}`: {err}",
                bin_path.display()
            )
        })?;
        let err_path = dir.join(format!("{stem}.err.txt"));
        std::fs::write(
            &err_path,
            format!(
                "stage=cs\nisa={isa:?}\ncta_thread_dim={:?}\nshared_memory_size={}\nlocal_memory_size={local_memory_size}\nerror={err_msg}\n",
                qmd.cta_thread_dim, qmd.shared_memory_size,
            ),
        )
        .map_err(|err| {
            format!(
                "failed to write failed compute shader error report `{}`: {err}",
                err_path.display()
            )
        })?;
        Ok(())
    }

    /// Writes the guest code (`.bin`), the SPIR-V the driver rejected (`.spv`), and the error
    /// (`.err.txt`) when `vkCreateComputePipelines` fails, so the module can be inspected offline.
    fn dump_rejected_compute_pipeline(
        &self,
        code: &[u8],
        spirv: &[u32],
        err_msg: &str,
    ) -> Result<(), String> {
        let Some(dir) = self.shader_dump.as_ref().map(|t| &t.dir) else {
            return Ok(());
        };
        let stem = format!("cs_{:016x}", fnv1a64(code));
        std::fs::create_dir_all(dir).map_err(|err| {
            format!(
                "failed to create failed-shader dump dir `{}`: {err}",
                dir.display()
            )
        })?;
        let bin_path = dir.join(format!("{stem}.bin"));
        std::fs::write(&bin_path, code)
            .map_err(|err| format!("failed to write `{}`: {err}", bin_path.display()))?;
        let spv_path = dir.join(format!("{stem}.spv"));
        let spv: Vec<u8> = spirv.iter().flat_map(|w| w.to_le_bytes()).collect();
        std::fs::write(&spv_path, spv)
            .map_err(|err| format!("failed to write `{}`: {err}", spv_path.display()))?;
        let err_path = dir.join(format!("{stem}.err.txt"));
        std::fs::write(
            &err_path,
            format!(
                "stage=cs
tag=vkCreateComputePipelines
error={err_msg}
"
            ),
        )
        .map_err(|err| format!("failed to write `{}`: {err}", err_path.display()))
    }

    fn dump_translated_compute_shader(
        &self,
        code: &[u8],
        res: &TranslateResult,
    ) -> Result<(), String> {
        let Some(target) = self.shader_dump.as_ref().filter(|t| t.all) else {
            return Ok(());
        };
        let stem = format!("cs_{:016x}", fnv1a64(code));
        let spv_path = target.dir.join(format!("{stem}.spv"));
        if spv_path.exists() {
            return Ok(());
        }
        std::fs::create_dir_all(&target.dir).map_err(|err| {
            format!(
                "failed to create compute shader dump dir `{}`: {err}",
                target.dir.display()
            )
        })?;
        let bin_path = target.dir.join(format!("{stem}.bin"));
        std::fs::write(&bin_path, code)
            .map_err(|err| format!("failed to write `{}`: {err}", bin_path.display()))?;
        let spv: Vec<u8> = res.spirv.iter().flat_map(|w| w.to_le_bytes()).collect();
        std::fs::write(&spv_path, spv)
            .map_err(|err| format!("failed to write `{}`: {err}", spv_path.display()))
    }

    /// Returns `true` if the dedicated Vulkan compute worker thread has been lazily spawned.
    #[must_use]
    pub const fn has_spawned_worker(&self) -> bool {
        self.worker.is_some()
    }

    /// Cumulative number of compute dispatches executed by this sink.
    #[must_use]
    pub const fn dispatches_executed(&self) -> u64 {
        self.dispatches_executed
    }

    pub(crate) fn perf_mut(&mut self) -> &mut ComputePerfSnapshot {
        &mut self.perf
    }

    /// Adds deferred GPU-dirty SSBO flush bytes and wall time into the compute writeback metrics.
    pub fn record_deferred_ssbo_writeback(&mut self, wb_bytes: u64, wb_ns: u64) {
        self.perf.wb_ssbo_bytes = self.perf.wb_ssbo_bytes.saturating_add(wb_bytes);
        self.perf.wb_ns = self.perf.wb_ns.saturating_add(wb_ns);
    }

    pub(crate) fn compute_limits(&self) -> &ComputeDeviceLimits {
        &self.compute_limits
    }

    pub(crate) fn sync_caps_from_3d(
        &mut self,
        caps: ShaderDeviceCaps,
        limits: ComputeDeviceLimits,
    ) {
        if !self.caps_synced {
            self.translate_config.device_caps = caps;
            self.compute_limits = limits;
            self.caps_synced = true;
        }
    }

    pub(crate) fn prepare_shader_for_resident(
        &mut self,
        snapshot: &KeplerComputeDispatchSnapshot,
        dirty_ssbos: &crate::maxwell_3d_sink::dirty_ssbo::DirtySsboIndex,
        bus: &mut dyn GpuMemoryBus,
        timers_enabled: bool,
    ) -> Result<ResidentComputeShader, GpuExecError> {
        validate_compute_dispatch_limits_with_indirect(
            &snapshot.qmd,
            &self.compute_limits,
            snapshot.indirect_list_slot.is_some(),
        )?;
        let isa = if snapshot.is_ampere_shader {
            ShaderIsa::Ampere
        } else {
            ShaderIsa::Maxwell
        };
        let t_sh = timers_enabled.then(std::time::Instant::now);
        let (final_arc, code_hash) = self.shader_bytecode_cache.fetch_compute_with_jump_tables(
            snapshot.program_address,
            snapshot.is_ampere_shader,
            &snapshot.qmd.constant_buffers,
            dirty_ssbos,
            bus,
        )?;
        let tr = self.translate_compute_cached_with_arc_and_hash(
            &snapshot.qmd,
            &final_arc,
            Some(&final_arc),
            Some(code_hash),
            isa,
            ComputeTexTraits::default(),
        )?;
        if let Some(t) = t_sh {
            self.perf.shader_ns = self
                .perf
                .shader_ns
                .saturating_add(u64::try_from(t.elapsed().as_nanos()).unwrap_or(u64::MAX));
        }
        Ok((final_arc, code_hash, isa, tr))
    }

    pub(crate) fn retranslate_for_resident(
        &mut self,
        qmd: &viberden_gpu_core::QmdDescriptor,
        code: &Arc<[u8]>,
        code_hash: u64,
        isa: ShaderIsa,
        tex: ComputeTexTraits,
    ) -> Result<CachedComputeTranslation, GpuExecError> {
        self.translate_compute_cached_with_arc_and_hash(
            qmd,
            code,
            Some(code),
            Some(code_hash),
            isa,
            tex,
        )
    }

    pub(crate) fn record_resident_dispatch_ok(&mut self, probed_bytes: u64) {
        self.ssbo_probed_bytes = self.ssbo_probed_bytes.saturating_add(probed_bytes);
        self.perf.dispatches = self.perf.dispatches.saturating_add(1);
        self.dispatches_executed = self.dispatches_executed.saturating_add(1);
    }

    pub(crate) fn note_resident_alias_reject(&mut self, detail: String) {
        self.last_vk_error = Some(detail);
        self.ssbo_alias_rejects = self.ssbo_alias_rejects.saturating_add(1);
    }

    pub(crate) fn null_tex_counter_mut(&mut self) -> &mut u64 {
        &mut self.null_texture_bindings
    }

    pub(crate) fn zero_cbuf_counter_mut(&mut self) -> &mut u64 {
        &mut self.zero_cbuf_bindings
    }

    pub(crate) fn last_vk_error_mut(&mut self) -> &mut Option<String> {
        &mut self.last_vk_error
    }

    #[must_use]
    pub const fn perf_snapshot(&self) -> ComputePerfSnapshot {
        self.perf
    }

    /// Current number of cached Vulkan compute pipelines on the worker thread.
    #[must_use]
    pub fn pipelines_cached(&self) -> u64 {
        self.pipelines_cached.load(Ordering::Relaxed)
    }

    /// Cumulative count of compute dispatches rejected due to overlapping writable SSBO aliases.
    #[must_use]
    pub const fn ssbo_alias_rejects(&self) -> u64 {
        self.ssbo_alias_rejects
    }

    /// Cumulative bytes probed from guest memory across compute SSBO fetches.
    #[must_use]
    pub const fn ssbo_probed_bytes(&self) -> u64 {
        self.ssbo_probed_bytes
    }

    /// Cumulative null texture bindings recorded for OOB or zeroed compute TIC/TSC descriptors.
    #[must_use]
    pub const fn null_texture_bindings(&self) -> u64 {
        self.null_texture_bindings
    }

    /// Cumulative zero-filled fallback constant buffer bindings in compute dispatches.
    #[must_use]
    pub const fn zero_cbuf_bindings(&self) -> u64 {
        self.zero_cbuf_bindings
    }

    /// Cumulative compute shader translation cache hits (`#298 [D5]`).
    #[must_use]
    pub const fn translation_cache_hits(&self) -> u64 {
        self.translation_cache_hits
    }

    /// Cumulative compute shader translation cache misses (`#298 [D5]`).
    #[must_use]
    pub const fn translation_cache_misses(&self) -> u64 {
        self.translation_cache_misses
    }

    /// Most recent Vulkan backend error message recorded by this sink, if any.
    #[must_use]
    pub fn last_vk_error(&self) -> Option<&str> {
        self.last_vk_error.as_deref()
    }

    /// Creates a self-contained [`ComputeImageContext`] for `ImageStage` when running the
    /// `DataStage || ImageStage` split pipeline (`docs/architecture.md` §5.4).
    #[must_use]
    pub fn create_image_context(&self) -> ComputeImageContext {
        ComputeImageContext {
            translate_config: self.translate_config.clone(),
            compute_limits: self.compute_limits,
            caps_synced: self.caps_synced,
            translation_cache: FxHashMap::default(),
            failed_translation_cache: FxHashMap::default(),
            translation_cache_seq: 0,
            translation_cache_hits: 0,
            translation_cache_misses: 0,
            failed_translation_cache_hits: 0,
            dispatches_executed: 0,
            ssbo_alias_rejects: 0,
            ssbo_probed_bytes: 0,
            null_texture_bindings: 0,
            shader_disk_cache: self.shader_disk_cache.clone(),
            last_vk_error: None,
            perf: ComputePerfSnapshot::default(),
        }
    }

    /// Merges counters accumulated on a split [`ComputeImageContext`] back into `self`
    /// (called on teardown or periodic diagnostics sync).
    pub fn merge_image_context_perf(&mut self, other: &ComputeImageContextPerf) {
        self.perf.dispatches = other.perf.dispatches;
        self.perf.simg_ns = other.perf.simg_ns;
        self.perf.simg_bytes = other.perf.simg_bytes;
        self.perf.tex_ns = other.perf.tex_ns;
        self.perf.tex_bytes = other.perf.tex_bytes;
        self.perf.alias_ns = other.perf.alias_ns;
        self.perf.wk_ns = other.perf.wk_ns;
        self.perf.wb_ns = other.perf.wb_ns;
        self.perf.wb_ssbo_bytes = other.perf.wb_ssbo_bytes;
        self.perf.wb_img_bytes = other.perf.wb_img_bytes;
        self.perf.deferred_dispatches = other.perf.deferred_dispatches;
        self.perf.sync_wr_ssbo_dispatches = other.perf.sync_wr_ssbo_dispatches;
        self.perf.sync_wr_simg_dispatches = other.perf.sync_wr_simg_dispatches;
        self.perf.sync_other_dispatches = other.perf.sync_other_dispatches;
        self.perf.bus_ssbo_lands = other.perf.bus_ssbo_lands;
        self.perf.host_ssbo_lands = other.perf.host_ssbo_lands;
        self.ssbo_alias_rejects = self.ssbo_alias_rejects.max(other.ssbo_alias_rejects);
        self.null_texture_bindings = other.null_texture_bindings;
        self.dispatches_executed = other.dispatches_executed;
        if let Some(ref err) = other.last_vk_error {
            self.last_vk_error = Some(err.clone());
        }
    }

    #[cfg(test)]
    fn translate_compute_cached(
        &mut self,
        qmd: &viberden_gpu_core::QmdDescriptor,
        code: &[u8],
        isa: ShaderIsa,
    ) -> Result<CachedComputeTranslation, GpuExecError> {
        self.translate_compute_cached_with_tex_traits(qmd, code, isa, ComputeTexTraits::default())
    }

    fn translate_compute_cached_with_tex_traits(
        &mut self,
        qmd: &viberden_gpu_core::QmdDescriptor,
        code: &[u8],
        isa: ShaderIsa,
        tex: ComputeTexTraits,
    ) -> Result<CachedComputeTranslation, GpuExecError> {
        self.translate_compute_cached_with_arc_and_hash(qmd, code, None, None, isa, tex)
    }

    fn translate_compute_cached_with_arc_and_hash(
        &mut self,
        qmd: &viberden_gpu_core::QmdDescriptor,
        code: &[u8],
        code_arc: Option<&Arc<[u8]>>,
        precomputed_hash: Option<u64>,
        isa: ShaderIsa,
        tex: ComputeTexTraits,
    ) -> Result<CachedComputeTranslation, GpuExecError> {
        let local_memory_size = u64::from(qmd.shader_local_memory_low_size)
            .saturating_add(u64::from(qmd.shader_local_memory_high_size));
        let key = ComputeTranslateCacheKey {
            isa,
            code_hash: precomputed_hash.unwrap_or_else(|| crate::maxwell_3d::fnv1a_64(code)),
            code_len: code.len(),
            caps_bits: pack_compute_caps_bits(&self.translate_config.device_caps),
            local_size: qmd.cta_thread_dim,
            shared_mem_bytes: qmd.shared_memory_size,
            local_memory_size,
            tex,
        };
        self.translation_cache_seq = self.translation_cache_seq.saturating_add(1);
        let seq = self.translation_cache_seq;
        if let Some((last_used, cached_code, cached)) = self.translation_cache.get_mut(&key)
            && (code_arc.is_some_and(|a| Arc::ptr_eq(a, cached_code))
                || cached_code.as_ref() == code)
        {
            *last_used = seq;
            self.translation_cache_hits = self.translation_cache_hits.saturating_add(1);
            return Ok(cached.clone());
        }
        if let Some((last_used, cached_code, err_msg)) = self.failed_translation_cache.get_mut(&key)
            && (code_arc.is_some_and(|a| Arc::ptr_eq(a, cached_code))
                || cached_code.as_ref() == code)
        {
            *last_used = seq;
            self.failed_translation_cache_hits =
                self.failed_translation_cache_hits.saturating_add(1);
            self.last_vk_error = Some(err_msg.clone());
            return Err(GpuExecError::InvalidSurface(
                "kepler_compute_shader_translate_failed",
            ));
        }
        let mut translate_config = build_compute_translate_config(&self.translate_config, qmd);
        translate_config.isa = isa;
        translate_config.uint_tex_mask = tex.uint_mask;
        translate_config.sint_tex_mask = tex.sint_mask;
        translate_config.unnormalized_tex_mask = tex.unnormalized_mask;
        translate_config.sampled_buffer_tex_mask = tex.sampled_buffer_mask;
        translate_config.tex_sample_grid = tex.sample_grid.0;
        let disk = self.shader_disk_cache.as_deref();
        let translated = translate_compute(disk, code, qmd, &translate_config);
        let tr = match translated {
            Ok(tr) => {
                if let Err(io_err) = self.dump_translated_compute_shader(code, &tr) {
                    self.failed_shader_dump_errors =
                        self.failed_shader_dump_errors.saturating_add(1);
                    self.last_failed_shader_dump_error = Some(io_err);
                }
                tr
            }
            Err(e) => {
                let err_msg = e.to_string();
                if let Err(io_err) =
                    self.dump_failed_compute_shader(code, isa, qmd, local_memory_size, &err_msg)
                {
                    self.failed_shader_dump_errors =
                        self.failed_shader_dump_errors.saturating_add(1);
                    self.last_failed_shader_dump_error = Some(io_err);
                }
                if self.failed_translation_cache.len() >= MAX_COMPUTE_FAILED_TRANSLATE_CACHE_ENTRIES
                    && let Some(evict_key) = self
                        .failed_translation_cache
                        .iter()
                        .min_by_key(|(_, (used, _, _))| *used)
                        .map(|(k, _)| *k)
                {
                    self.failed_translation_cache.remove(&evict_key);
                }
                self.failed_translation_cache.insert(
                    key,
                    (
                        seq,
                        code_arc.cloned().unwrap_or_else(|| Arc::from(code)),
                        err_msg.clone(),
                    ),
                );
                self.last_vk_error = Some(err_msg);
                return Err(GpuExecError::InvalidSurface(
                    "kepler_compute_shader_translate_failed",
                ));
            }
        };
        if let Err(e) = validate_spirv_subgroup_caps(
            &tr.spirv,
            ShaderStage::Compute,
            self.compute_limits.min_subgroup_size,
            self.compute_limits.subgroup_size,
            self.compute_limits.subgroup_supported_operations,
            self.compute_limits.subgroup_supported_stages,
        ) {
            self.last_vk_error = Some(e.to_string());
            return Err(GpuExecError::UnsupportedOp {
                op: "kepler_compute_subgroup_unsupported",
            });
        }
        validate_compute_shader_resources(
            &tr.resources,
            &self.translate_config.device_caps,
            &self.compute_limits,
        )?;
        self.translation_cache_misses = self.translation_cache_misses.saturating_add(1);
        if self.translation_cache.len() >= MAX_COMPUTE_TRANSLATE_CACHE_ENTRIES
            && let Some(evict_key) = self
                .translation_cache
                .iter()
                .min_by_key(|(_, (used, _, _))| *used)
                .map(|(k, _)| *k)
        {
            self.translation_cache.remove(&evict_key);
        }
        let spirv_hash =
            viberden_shader::hash_spirv_words(&tr.spirv, viberden_shader::TRANSLATOR_REVISION);
        let (cpu_read_cbuf_fixed, cpu_read_cbuf_uses_bindless) =
            compute_cpu_read_cbuf_mask(&tr.resources);
        let cached = CachedComputeTranslation {
            spirv: Arc::from(tr.spirv),
            spirv_hash,
            resources: Arc::new(tr.resources),
            cpu_read_cbuf_fixed,
            cpu_read_cbuf_uses_bindless,
        };
        let stored_code = code_arc.map_or_else(|| Arc::from(code), Arc::clone);
        self.translation_cache
            .insert(key, (seq, stored_code, cached.clone()));
        Ok(cached)
    }

    fn ensure_worker(&mut self) -> Result<&mpsc::Sender<ComputeWorkerMsg>, GpuExecError> {
        if self.worker.is_none() {
            let (tx, rx) = mpsc::channel::<ComputeWorkerMsg>();
            let (init_tx, init_rx) = mpsc::sync_channel::<Result<(), E>>(1);
            let validation = self.config.validation;
            let device_name_filter = self.config.device_name_filter.clone();
            let synced_caps = Arc::clone(&self.synced_caps);
            let pipelines_cached = Arc::clone(&self.pipelines_cached);
            let alive = Arc::new(AtomicBool::new(true));
            let alive_worker = Arc::clone(&alive);
            let join = thread::Builder::new()
                .name(String::from("viberden-vk-compute"))
                .spawn(move || {
                    let cfg = VkHeadlessConfig {
                        require_validation: validation,
                        extra_instance_extensions: Vec::new(),
                        extra_device_extensions: Vec::new(),
                        device_name_filter,
                    };
                    let ctx = match VkHeadlessContext::new(&cfg) {
                        Ok(c) => c,
                        Err(e) => {
                            alive_worker.store(false, Ordering::Release);
                            let _ = init_tx.send(Err(e));
                            return;
                        }
                    };
                    let caps_and_limits =
                        Maxwell3dDeviceLimits::from_context(&ctx).and_then(|lim| {
                            let (h, _) = dev_handles(&ctx)?;
                            // SAFETY: `h.instance` and `h.physical_device` are valid live handles.
                            let props = unsafe {
                                h.instance.get_physical_device_properties(h.physical_device)
                            };
                            Ok((
                                lim.to_shader_device_caps(),
                                ComputeDeviceLimits::from_vk_limits(
                                    &props.limits,
                                    lim.sampler_mirror_clamp_to_edge,
                                    lim.sampler_filter_minmax,
                                    lim.storage_image_extended_formats,
                                    lim.min_subgroup_size,
                                    lim.subgroup_size,
                                    lim.subgroup_supported_operations,
                                    lim.subgroup_supported_stages,
                                ),
                                props.limits.min_storage_buffer_offset_alignment.max(1),
                            ))
                        });
                    let min_ssbo_offset_align = match caps_and_limits {
                        Ok((caps, limits, align)) => {
                            *synced_caps.lock().unwrap_or_else(PoisonError::into_inner) =
                                Some((caps, limits));
                            align
                        }
                        Err(e) => {
                            let _ = ctx.finish();
                            alive_worker.store(false, Ordering::Release);
                            let _ = init_tx.send(Err(e));
                            return;
                        }
                    };
                    let _ = init_tx.send(Ok(()));
                    let worker = ComputeWorker {
                        ctx,
                        min_ssbo_offset_align,
                        timeline_value: 0,
                        pipelines: FxHashMap::default(),
                        pipelines_cached,
                        ubo_pool: Vec::new(),
                        ssbo_upload_pool: Vec::new(),
                        ssbo_readback_pool: Vec::new(),
                        image_pool: Vec::new(),
                        img_upload_staging_pool: Vec::new(),
                        img_readback_staging_pool: Vec::new(),
                    };
                    worker.run(&rx);
                    alive_worker.store(false, Ordering::Release);
                })
                .map_err(|_| GpuExecError::InvalidSurface("vk_compute_worker_spawn_failed"))?;
            match init_rx.recv() {
                Ok(Ok(())) => {
                    self.worker = Some(ComputeWorkerHandle {
                        tx,
                        join: Some(join),
                        alive,
                    });
                }
                Ok(Err(e)) => {
                    let _ = join.join();
                    self.last_vk_error = Some(e.to_string());
                    return Err(GpuExecError::InvalidSurface("vk_compute_init_failed"));
                }
                Err(_) => {
                    let _ = join.join();
                    self.last_vk_error = Some(String::from("vk_compute_init_channel_closed"));
                    return Err(GpuExecError::InvalidSurface("vk_compute_init_failed"));
                }
            }
        }
        if !self.caps_synced
            && let Some((caps, limits)) = *self
                .synced_caps
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
        {
            self.translate_config.device_caps = caps;
            self.compute_limits = limits;
            self.caps_synced = true;
        }
        self.worker
            .as_ref()
            .filter(|w| w.alive.load(Ordering::Acquire))
            .map(|w| &w.tx)
            .ok_or(GpuExecError::InvalidSurface("vk_compute_worker_dead"))
    }

    /// Cleanly drains the compute worker thread and returns its Vulkan [`ValidationReport`].
    pub fn finish(mut self) -> Result<ValidationReport, E> {
        let Some(mut worker) = self.worker.take() else {
            return Ok(ValidationReport::default());
        };
        let (reply_tx, reply_rx) = mpsc::sync_channel(1);
        let send_res = worker.tx.send(ComputeWorkerMsg::Finish { reply: reply_tx });
        let report_res = if send_res.is_ok() {
            reply_rx.recv().unwrap_or_else(|_| {
                Err(E::ReadbackError(String::from(
                    "vk compute worker disconnected during finish",
                )))
            })
        } else {
            Err(E::ReadbackError(String::from(
                "vk compute worker channel closed before finish",
            )))
        };
        if let Some(j) = worker.join.take() {
            let _ = j.join();
        }
        report_res
    }
}

impl Drop for VkKeplerComputeSink {
    fn drop(&mut self) {
        if let Some(mut worker) = self.worker.take() {
            drop(worker.tx);
            if let Some(j) = worker.join.take() {
                let _ = j.join();
            }
        }
    }
}

/// `code` followed by the jump tables its indirect branches read from the constant buffers.
fn with_jump_tables(
    code: &[u8],
    snapshot: &KeplerComputeDispatchSnapshot,
    bus: &mut dyn GpuMemoryBus,
) -> Result<Arc<[u8]>, GpuExecError> {
    let out_of_bounds = GpuExecError::InvalidSurface("kepler_compute_jump_table_oob");
    let read_word = |bank: u32, offset: u32| {
        let cb = usize::try_from(bank)
            .ok()
            .and_then(|b| snapshot.qmd.constant_buffers.get(b).copied())
            .filter(|cb| cb.valid && cb.address.get() != 0)
            .ok_or(GpuExecError::InvalidSurface(
                "kepler_compute_missing_jump_table_cbuf",
            ))?;
        if u64::from(offset).saturating_add(4) > u64::from(cb.size) {
            return Err(out_of_bounds);
        }
        let addr = cb.address.get().checked_add(u64::from(offset));
        let mut word = [0u8; 4];
        bus.read_gpu(GpuVAddr::new(addr.ok_or(out_of_bounds)?), &mut word)?;
        Ok(u32::from_le_bytes(word))
    };
    let mut buf = code.to_vec();
    if snapshot.is_ampere_shader {
        viberden_shader::attach_ampere_jump_tables(&mut buf, 0, read_word)?;
    } else {
        viberden_shader::frontend::maxwell::attach_jump_tables(&mut buf, 0, read_word)?;
    }
    Ok(Arc::from(buf))
}

impl KeplerComputeSink for VkKeplerComputeSink {
    #[expect(
        clippy::too_many_lines,
        reason = "orchestrates full compute shader fetch, resource binding, greedy-tail alias checks, and readback"
    )]
    #[expect(
        clippy::similar_names,
        reason = "t_ prefixes name the timer of each phase"
    )]
    fn dispatch(
        &mut self,
        snapshot: &KeplerComputeDispatchSnapshot,
        bus: &mut dyn GpuMemoryBus,
    ) -> Result<(), GpuExecError> {
        let _ = self.ensure_worker()?;
        validate_compute_dispatch_limits_with_indirect(
            &snapshot.qmd,
            &self.compute_limits,
            snapshot.indirect_list_slot.is_some(),
        )?;
        let isa = if snapshot.is_ampere_shader {
            ShaderIsa::Ampere
        } else {
            ShaderIsa::Maxwell
        };
        let t_sh = std::time::Instant::now();
        let (code_arc, has_brx, cached_hash) = self.shader_bytecode_cache.fetch_compute(
            snapshot.program_address,
            snapshot.is_ampere_shader,
            bus,
        )?;
        let (final_arc, code_hash) = if has_brx {
            let code = with_jump_tables(&code_arc, snapshot, bus)?;
            let hash = crate::maxwell_3d::fnv1a_64(&code);
            (code, hash)
        } else {
            (code_arc, cached_hash)
        };
        let code: &[u8] = &final_arc;
        let tr = self.translate_compute_cached_with_arc_and_hash(
            &snapshot.qmd,
            code,
            Some(&final_arc),
            Some(code_hash),
            isa,
            ComputeTexTraits::default(),
        )?;
        self.perf.shader_ns = self
            .perf
            .shader_ns
            .saturating_add(u64::try_from(t_sh.elapsed().as_nanos()).unwrap_or(u64::MAX));

        let t_cb = std::time::Instant::now();
        let cbufs = fetch_compute_cbufs_with_counter(
            &tr.resources,
            snapshot.bindless_cb_slot,
            &snapshot.qmd.constant_buffers,
            bus,
            Some(&mut self.zero_cbuf_bindings),
        )?;
        self.perf.cbuf_ns = self
            .perf
            .cbuf_ns
            .saturating_add(u64::try_from(t_cb.elapsed().as_nanos()).unwrap_or(u64::MAX));

        let t_ssbo = std::time::Instant::now();
        let mut ssbo_acc = StageSsboAcc::default();
        let align = self
            .translate_config
            .device_caps
            .effective_ssbo_offset_align();
        let ssbo_fetch_res = fetch_stage_ssbos_with_cache(
            ShaderStage::Compute,
            &tr.resources.ssbos,
            &cbufs,
            align,
            bus,
            &mut ssbo_acc,
            &mut self.ssbo_content_cache,
        );
        self.ssbo_probed_bytes = self.ssbo_probed_bytes.saturating_add(ssbo_acc.probed_bytes);
        // This path uploads the bytes with every dispatch and keeps no buffer to update.
        drop(self.ssbo_content_cache.take_pending_updates());
        ssbo_fetch_res?;

        let mut fetched_ssbos = record_ssbo_alias_reject(
            coalesce_overlapping_compute_ssbos_diag(ssbo_acc, bus, Some(&mut self.last_vk_error)),
            &mut self.ssbo_alias_rejects,
        )?;
        for (_, b, wr) in &fetched_ssbos.ssbos {
            if *wr {
                self.perf.ssbo_rw_bytes = self.perf.ssbo_rw_bytes.saturating_add(b.len() as u64);
            } else {
                self.perf.ssbo_ro_bytes = self.perf.ssbo_ro_bytes.saturating_add(b.len() as u64);
            }
        }
        for g in &fetched_ssbos.shared_groups {
            if g.writable {
                self.perf.ssbo_rw_bytes =
                    self.perf.ssbo_rw_bytes.saturating_add(g.bytes.len() as u64);
            } else {
                self.perf.ssbo_ro_bytes =
                    self.perf.ssbo_ro_bytes.saturating_add(g.bytes.len() as u64);
            }
        }
        self.perf.ssbo_ns = self
            .perf
            .ssbo_ns
            .saturating_add(u64::try_from(t_ssbo.elapsed().as_nanos()).unwrap_or(u64::MAX));
        let t_simg = std::time::Instant::now();
        let mut storage_img_origins = Vec::new();
        let (storage_images, image_writebacks, storage_img_ranges) =
            fetch_compute_storage_images_inner(
                &tr.resources.storage_images,
                &cbufs,
                snapshot,
                self.compute_limits.storage_image_extended_formats,
                bus,
                Some(&mut self.last_vk_error),
                Some(&mut storage_img_origins),
            )?;
        for si in &storage_images {
            self.perf.simg_bytes = self.perf.simg_bytes.saturating_add(si.pixels.len() as u64);
        }
        self.perf.simg_ns = self
            .perf
            .simg_ns
            .saturating_add(u64::try_from(t_simg.elapsed().as_nanos()).unwrap_or(u64::MAX));
        let t_tex = std::time::Instant::now();
        let mut sampled_tex_origins = Vec::new();
        let (sampled_textures, sampled_tex_ranges) = fetch_compute_textures_2d_inner(
            &tr.resources.textures_2d,
            &cbufs,
            snapshot,
            &self.compute_limits,
            bus,
            Some(&mut self.null_texture_bindings),
            Some(&mut self.last_vk_error),
            Some(&mut sampled_tex_origins),
        )?;
        for st in &sampled_textures {
            self.perf.tex_bytes = self.perf.tex_bytes.saturating_add(st.pixels.len() as u64);
        }
        self.perf.tex_ns = self
            .perf
            .tex_ns
            .saturating_add(u64::try_from(t_tex.elapsed().as_nanos()).unwrap_or(u64::MAX));
        let t_alias = std::time::Instant::now();
        let tex = compute_tex_traits(&sampled_textures)?;
        let tr = if tex == ComputeTexTraits::default() {
            tr
        } else {
            self.translate_compute_cached_with_tex_traits(&snapshot.qmd, code, isa, tex)?
        };
        if !fetched_ssbos.ranges.is_empty()
            && (!storage_img_ranges.is_empty() || !sampled_tex_ranges.is_empty())
        {
            let mut non_ssbo_ranges = Vec::with_capacity(
                storage_img_ranges
                    .len()
                    .saturating_add(sampled_tex_ranges.len()),
            );
            non_ssbo_ranges.extend_from_slice(&storage_img_ranges);
            non_ssbo_ranges.extend_from_slice(&sampled_tex_ranges);
            trim_greedy_compute_ssbos_against_non_ssbos(&mut fetched_ssbos, &non_ssbo_ranges);
        }
        let total_ranges = fetched_ssbos
            .ranges
            .len()
            .saturating_add(storage_img_ranges.len())
            .saturating_add(sampled_tex_ranges.len());
        let mut all_ranges = Vec::with_capacity(total_ranges);
        let mut all_origins = Vec::with_capacity(total_ranges);
        for (idx, &entry) in fetched_ssbos.ranges.iter().enumerate() {
            all_ranges.push(entry);
            all_origins.push(ComputeRangeOrigin::Ssbo { idx });
        }
        all_ranges.extend_from_slice(&storage_img_ranges);
        all_origins.extend_from_slice(&storage_img_origins);
        all_ranges.extend_from_slice(&sampled_tex_ranges);
        all_origins.extend_from_slice(&sampled_tex_origins);
        if let Some((i, j)) = find_overlapping_writable_alias_pair(&all_ranges, bus)? {
            if let (Some(&(range_i, writable_i)), Some(&(range_j, writable_j))) =
                (all_ranges.get(i), all_ranges.get(j))
            {
                let orig_i = all_origins
                    .get(i)
                    .map_or_else(|| String::from("unknown"), ToString::to_string);
                let orig_j = all_origins
                    .get(j)
                    .map_or_else(|| String::from("unknown"), ToString::to_string);
                self.last_vk_error = Some(format!(
                    "maxwell3d_ssbo_overlapping_writable_alias: range_a=0x{:x}+0x{:x} (writable={writable_i}, {orig_i}) aliases range_b=0x{:x}+0x{:x} (writable={writable_j}, {orig_j})",
                    range_i.gpu_va().get(),
                    range_i.len().get(),
                    range_j.gpu_va().get(),
                    range_j.len().get(),
                ));
            }
            self.ssbo_alias_rejects = self.ssbo_alias_rejects.saturating_add(1);
            return Err(GpuExecError::UnsupportedOp {
                op: "maxwell3d_ssbo_overlapping_writable_alias",
            });
        }

        let ubos: Vec<(u32, Vec<u8>)> = tr
            .resources
            .cbufs
            .iter()
            .filter_map(|cb| {
                cbufs
                    .iter()
                    .find(|(_, slot, _)| *slot == cb.binding)
                    .map(|(_, _, data)| {
                        (
                            cbuf_descriptor_binding(ShaderStage::Compute, cb.binding),
                            data.clone(),
                        )
                    })
            })
            .collect();

        let req = Box::new(WorkerDispatchReq {
            spirv: tr.spirv.to_vec(),
            grid: snapshot.qmd.cta_raster_dim,
            ubos,
            ssbos: fetched_ssbos.ssbos,
            shared_ssbos: fetched_ssbos.shared_groups,
            storage_images,
            sampled_textures,
        });
        self.perf.alias_ns = self
            .perf
            .alias_ns
            .saturating_add(u64::try_from(t_alias.elapsed().as_nanos()).unwrap_or(u64::MAX));
        let t_wk = std::time::Instant::now();
        let (reply_tx, reply_rx) = mpsc::sync_channel(1);
        let tx = self.ensure_worker()?;
        if tx
            .send(ComputeWorkerMsg::Dispatch {
                req,
                reply: reply_tx,
            })
            .is_err()
        {
            self.last_vk_error = Some(String::from("vk_compute_worker_disconnected"));
            return Err(GpuExecError::InvalidSurface(
                "vk_compute_worker_disconnected",
            ));
        }
        let (ssbo_readbacks, image_readbacks) = match reply_rx.recv() {
            Ok(Ok(pair)) => pair,
            Ok(Err(failure)) => {
                let err_msg = failure.err.to_string();
                let dumped = failure.rejected_spirv.as_deref().map_or(Ok(()), |spirv| {
                    self.dump_rejected_compute_pipeline(code, spirv, &err_msg)
                });
                if let Err(io_err) = dumped {
                    self.failed_shader_dump_errors =
                        self.failed_shader_dump_errors.saturating_add(1);
                    self.last_failed_shader_dump_error = Some(io_err);
                }
                self.last_vk_error = Some(err_msg);
                return Err(GpuExecError::InvalidSurface("vk_compute_dispatch_failed"));
            }
            Err(_) => {
                self.last_vk_error = Some(String::from("vk_compute_worker_disconnected"));
                return Err(GpuExecError::InvalidSurface(
                    "vk_compute_worker_disconnected",
                ));
            }
        };
        self.perf.wk_ns = self
            .perf
            .wk_ns
            .saturating_add(u64::try_from(t_wk.elapsed().as_nanos()).unwrap_or(u64::MAX));
        let t_wb = std::time::Instant::now();
        for (_, b) in &ssbo_readbacks {
            self.perf.wb_ssbo_bytes = self.perf.wb_ssbo_bytes.saturating_add(b.len() as u64);
        }
        for (_, b) in &image_readbacks {
            self.perf.wb_img_bytes = self.perf.wb_img_bytes.saturating_add(b.len() as u64);
        }
        write_compute_readbacks_to_bus(
            &fetched_ssbos.writebacks,
            &ssbo_readbacks,
            &image_writebacks,
            &image_readbacks,
            snapshot.is_ampere_shader,
            bus,
        )?;
        self.perf.wb_ns = self
            .perf
            .wb_ns
            .saturating_add(u64::try_from(t_wb.elapsed().as_nanos()).unwrap_or(u64::MAX));
        self.perf.dispatches = self.perf.dispatches.saturating_add(1);
        self.dispatches_executed = self.dispatches_executed.saturating_add(1);
        Ok(())
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use std::collections::BTreeMap;

    use super::*;
    use viberden_gpu_core::maxwell::{
        ComputeDescriptorPool, GpuMemoryReader, QmdProgramLocation, QmdVersion,
    };
    use viberden_shader::frontend::maxwell::pack_bundles;

    const PRED_PT: u64 = 7u64 << 16;

    #[derive(Default)]
    struct SparseBus {
        bytes: BTreeMap<u64, u8>,
        backing_aliases: BTreeMap<u64, u64>,
    }

    impl SparseBus {
        fn map_zero(&mut self, va: u64, len: usize) {
            for i in 0..len {
                self.bytes.insert(va.wrapping_add(i as u64), 0);
            }
        }
        fn write_bytes(&mut self, va: u64, data: &[u8]) {
            for (i, &b) in data.iter().enumerate() {
                self.bytes.insert(va.wrapping_add(i as u64), b);
            }
        }
        fn read_bytes(&self, va: u64, len: usize) -> Vec<u8> {
            (0..len)
                .map(|i| {
                    self.bytes
                        .get(&va.wrapping_add(i as u64))
                        .copied()
                        .unwrap_or(0)
                })
                .collect()
        }
    }

    impl GpuMemoryReader for SparseBus {
        fn read_gpu(&mut self, gpu_va: GpuVAddr, dst: &mut [u8]) -> Result<(), GpuExecError> {
            for (i, out) in dst.iter_mut().enumerate() {
                let a = gpu_va.get().wrapping_add(i as u64);
                *out = *self.bytes.get(&a).ok_or(GpuExecError::UnmappedGpuVa {
                    gpu_va: GpuVAddr::new(a),
                    len: ByteLen::new(1),
                })?;
            }
            Ok(())
        }
    }

    impl GpuMemoryBus for SparseBus {
        fn write_gpu(&mut self, gpu_va: GpuVAddr, src: &[u8]) -> Result<(), GpuExecError> {
            for (i, &b) in src.iter().enumerate() {
                let a = gpu_va.get().wrapping_add(i as u64);
                if !self.bytes.contains_key(&a) {
                    return Err(GpuExecError::UnmappedGpuVa {
                        gpu_va: GpuVAddr::new(a),
                        len: ByteLen::new(1),
                    });
                }
                self.bytes.insert(a, b);
            }
            Ok(())
        }
        fn resolve_backing_ranges(
            &self,
            gpu_va: GpuVAddr,
            len: u64,
            out: &mut Vec<(u64, u64)>,
        ) -> Result<(), GpuExecError> {
            let base = self
                .backing_aliases
                .get(&gpu_va.get())
                .copied()
                .unwrap_or_else(|| gpu_va.get());
            out.push((base, len));
            Ok(())
        }
        fn increment_syncpoint(&mut self, _id: u32) -> Result<(), GpuExecError> {
            Ok(())
        }
        fn gpu_ticks(&self) -> u64 {
            0
        }
    }

    fn enc_exit() -> u64 {
        (0xE300u64 << 48) | PRED_PT | 0x0F
    }

    fn enc_mov32i(dest: u8, imm32: u32) -> u64 {
        (0x0100u64 << 48) | (u64::from(imm32) << 20) | PRED_PT | (0x0Fu64 << 12) | u64::from(dest)
    }

    fn enc_ldc64(dest: u8, bank: u8, byte_off: u16) -> u64 {
        (0xEF90u64 << 48)
            | (5u64 << 48)
            | (u64::from(bank & 0x1F) << 36)
            | (u64::from(byte_off) << 20)
            | PRED_PT
            | (255u64 << 8)
            | u64::from(dest)
    }

    fn enc_iadd32i(dest: u8, src_a: u8, imm32: u32) -> u64 {
        (0x1C00u64 << 48)
            | (u64::from(imm32) << 20)
            | PRED_PT
            | (u64::from(src_a) << 8)
            | u64::from(dest)
    }

    fn enc_ldg_e_u32(dest: u8, addr_reg: u8, imm_off: i32) -> u64 {
        let imm24 = u64::from(imm_off.cast_unsigned() & 0x00FF_FFFF);
        (0xEED4u64 << 48)
            | (1u64 << 45)
            | (imm24 << 20)
            | PRED_PT
            | (u64::from(addr_reg) << 8)
            | u64::from(dest)
    }

    fn enc_stg_e_u32(src_val: u8, addr_reg: u8, imm_off: i32) -> u64 {
        let imm24 = u64::from(imm_off.cast_unsigned() & 0x00FF_FFFF);
        (0xEEDCu64 << 48)
            | (1u64 << 45)
            | (imm24 << 20)
            | PRED_PT
            | (u64::from(addr_reg) << 8)
            | u64::from(src_val)
    }

    fn enc_sust_p_2d_bound(data_reg: u8, coord_reg: u8, bound_off: u32) -> u64 {
        (0xEB20u64 << 48)
            | (1u64 << 51)
            | (u64::from(bound_off & 0x1FFF) << 36)
            | (3u64 << 33)
            | (0xFu64 << 20)
            | PRED_PT
            | (u64::from(coord_reg) << 8)
            | u64::from(data_reg)
    }

    pub(crate) fn sample_qmd(grid: [u32; 3], block: [u16; 3], shared_mem: u32) -> QmdDescriptor {
        QmdDescriptor {
            version: QmdVersion::V0_6,
            qmd_major_version: 0,
            qmd_version: 6,
            program: QmdProgramLocation::Offset(0),
            cta_thread_dim: block,
            cta_raster_dim: grid,
            shared_memory_size: shared_mem,
            shader_local_memory_low_size: 0,
            shader_local_memory_high_size: 0,
            shader_local_memory_crs_size: 0,
            constant_buffers: [QmdConstBuffer::default(); 8],
            sampler_index: QmdSamplerIndex::ViaHeaderIndex,
            barrier_count: 0,
            register_count: 16,
        }
    }

    fn make_pitch_rgba8_tic(address: u64, width: u32, height: u32, pitch: u32) -> [u32; 8] {
        // TIC format = A8B8G8R8 (0x08), R/G/B/A = Unorm (2), header_version = Pitch (1),
        // texture_type = TwoD (2), x/y/z/w swizzle = R/G/B/A (2/3/4/5).
        let fmt_word = 0x08u32
            | (2 << 7)
            | (2 << 10)
            | (2 << 13)
            | (2 << 16)
            | (2 << 19)
            | (3 << 22)
            | (4 << 25)
            | (5 << 28);
        let addr_lo = (address & 0xFFFF_FFFF) as u32;
        let addr_hi = ((address >> 32) & 0xFFFF) as u32;
        let w2 = addr_hi | (2 << 21); // header_version = 2 (Pitch)
        let w3 = (pitch >> 5) & 0xFFFF; // pitch in 32-byte units
        let w4 = (width.saturating_sub(1) & 0xFFFF) | (1 << 23); // texture_type = Texture2D (1)
        let w5 = (height.saturating_sub(1) & 0xFFFF) | (1 << 31); // normalized_coords = true
        [fmt_word, addr_lo, w2, w3, w4, w5, 0, 0]
    }

    #[test]
    fn w24a_compute_limits_spirv_patch_and_fail_closed_guards() {
        let lim = ComputeDeviceLimits::default();
        assert!(
            validate_compute_dispatch_limits(&sample_qmd([1, 1, 1], [1, 1, 1], 0), &lim).is_ok()
        );
        assert_eq!(
            validate_compute_dispatch_limits(&sample_qmd([0, 1, 1], [1, 1, 1], 0), &lim),
            Err(GpuExecError::InvalidSurface(
                "kepler_compute_zero_dispatch_dim"
            ))
        );
        assert_eq!(
            validate_compute_dispatch_limits(&sample_qmd([1, 1, 1], [1, 0, 1], 0), &lim),
            Err(GpuExecError::InvalidSurface(
                "kepler_compute_zero_dispatch_dim"
            ))
        );
        assert_eq!(
            validate_compute_dispatch_limits(&sample_qmd([70_000, 1, 1], [1, 1, 1], 0), &lim),
            Err(GpuExecError::UnsupportedOp {
                op: "kepler_compute_grid_exceeds_device_limit"
            })
        );
        assert_eq!(
            validate_compute_dispatch_limits(&sample_qmd([1, 1, 1], [256, 1, 1], 0), &lim),
            Err(GpuExecError::UnsupportedOp {
                op: "kepler_compute_block_exceeds_device_limit"
            })
        );
        assert_eq!(
            validate_compute_dispatch_limits(&sample_qmd([1, 1, 1], [16, 16, 1], 0), &lim),
            Err(GpuExecError::UnsupportedOp {
                op: "kepler_compute_block_exceeds_device_limit"
            })
        );
        assert_eq!(
            validate_compute_dispatch_limits(&sample_qmd([1, 1, 1], [1, 1, 1], 32_768), &lim),
            Err(GpuExecError::UnsupportedOp {
                op: "kepler_compute_shared_mem_exceeds_device_limit"
            })
        );

        // Storage image format checks.
        assert_eq!(
            validate_storage_image_format_compat(
                StorageImageFormat::Rgba8,
                vk::Format::R8G8B8A8_UNORM
            ),
            Ok(4)
        );
        assert_eq!(
            validate_storage_image_format_compat(
                StorageImageFormat::Rgba32f,
                vk::Format::R32G32B32A32_SFLOAT
            ),
            Ok(16)
        );
        assert_eq!(
            validate_storage_image_format_compat(
                StorageImageFormat::Rgba8,
                vk::Format::BC1_RGBA_UNORM_BLOCK
            ),
            Err(GpuExecError::UnsupportedOp {
                op: "kepler_compute_storage_image_format"
            })
        );

        // fetch_maxwell_sass_bundles enforces strict `< MAX_SHADER_CODE_BYTES` cap:
        // an EXIT placed exactly at offset MAX_SHADER_CODE_BYTES must NOT be reached.
        let mut cap_bus = SparseBus::default();
        let cap_va = 0x10_0000u64;
        let cap_len = usize::try_from(crate::MAX_SHADER_CODE_BYTES).unwrap();
        cap_bus.map_zero(cap_va, cap_len + 32);
        cap_bus.write_bytes(
            cap_va + u64::from(crate::MAX_SHADER_CODE_BYTES),
            &pack_bundles(&[enc_exit()]),
        );
        assert_eq!(
            fetch_maxwell_sass_bundles(GpuVAddr::new(cap_va), &mut cap_bus),
            Err(GpuExecError::InvalidSurface(
                "maxwell3d_shader_missing_exit"
            ))
        );
    }

    /// `BRX` reads its targets from a constant buffer; the words follow the code of either chip.
    #[test]
    fn a_compute_shader_carries_the_jump_table_of_its_constant_buffer() {
        let code = pack_bundles(&[
            (0x3820u64 << 48) | (3u64 << 20) | PRED_PT | (9u64 << 8) | 8, // IMNMX R8, R9, 3
            (0x3848u64 << 48) | (2u64 << 20) | PRED_PT | (8u64 << 8) | 8, // SHL R8, R8, 2
            // LDC R8, c[2][R8 + 0x10]
            (0xEF94u64 << 48) | (2u64 << 36) | (0x10u64 << 20) | PRED_PT | (8u64 << 8) | 8,
            (0xE250u64 << 48) | PRED_PT | (8u64 << 8) | 0xF, // BRX R8
            enc_exit(),
        ]);
        let table = [0u32, 8, 16, 24];
        let mut bus = SparseBus::default();
        bus.map_zero(0x4_0000, 0x10);
        for (offset, entry) in (0x4_0010u64..).step_by(4).zip(table) {
            bus.write_bytes(offset, &entry.to_le_bytes());
        }
        let mut snapshot = KeplerComputeDispatchSnapshot {
            indirect_list_slot: None,
            launch_desc_address: GpuVAddr::new(0x1000),
            program_address: GpuVAddr::new(0x3_0000),
            qmd: sample_qmd([1, 1, 1], [1, 1, 1], 0),
            tex_header_pool: ComputeDescriptorPool::default(),
            tex_sampler_pool: ComputeDescriptorPool::default(),
            local_memory_base: GpuVAddr::new(0),
            local_memory_window: 0,
            bindless_cb_slot: 0,
            is_ampere_shader: false,
        };
        let refused =
            |snapshot: &KeplerComputeDispatchSnapshot, bus: &mut SparseBus| match with_jump_tables(
                &code, snapshot, bus,
            ) {
                Err(GpuExecError::InvalidSurface(why)) => why,
                other => panic!("expected a refusal, got {other:?}"),
            };
        assert_eq!(
            refused(&snapshot, &mut bus),
            "kepler_compute_missing_jump_table_cbuf"
        );
        snapshot.qmd.constant_buffers[2] = QmdConstBuffer {
            address: GpuVAddr::new(0x4_0000),
            size: 0x1F,
            valid: true,
        };
        assert_eq!(
            refused(&snapshot, &mut bus),
            "kepler_compute_jump_table_oob"
        );
        snapshot.qmd.constant_buffers[2].size = 0x20;
        let whole = with_jump_tables(&code, &snapshot, &mut bus).unwrap();
        let (body, tail) = whole.split_at(code.len());
        assert_eq!(body, code);
        let words: Vec<u32> = tail
            .as_chunks::<4>()
            .0
            .iter()
            .map(|w| u32::from_le_bytes(*w))
            .collect();
        assert_eq!(words[..4], table);
    }

    #[test]
    fn w24a_compute_unmapped_program_and_ssbo_alias_fail_closed() {
        let mut sink = VkKeplerComputeSink::new(VkKeplerComputeSinkConfig {
            validation: true,
            ..VkKeplerComputeSinkConfig::default()
        });
        assert!(!sink.has_spawned_worker());
        assert_eq!(sink.dispatches_executed(), 0);
        assert_eq!(sink.ssbo_alias_rejects(), 0);
        assert_eq!(sink.ssbo_probed_bytes(), 0);

        let mut bus = SparseBus::default();
        let snap_unmapped = KeplerComputeDispatchSnapshot {
            indirect_list_slot: None,
            launch_desc_address: GpuVAddr::new(0x1000),
            program_address: GpuVAddr::new(0x2000),
            qmd: sample_qmd([1, 1, 1], [1, 1, 1], 0),
            tex_header_pool: ComputeDescriptorPool::default(),
            tex_sampler_pool: ComputeDescriptorPool::default(),
            local_memory_base: GpuVAddr::new(0),
            local_memory_window: 0,
            bindless_cb_slot: 0,
            is_ampere_shader: false,
        };
        assert!(matches!(
            sink.dispatch(&snap_unmapped, &mut bus),
            Err(GpuExecError::UnmappedGpuVa { .. })
        ));
        assert!(sink.has_spawned_worker());
        assert_eq!(sink.dispatches_executed(), 0);

        // Two writable SSBOs at distinct GPU VAs aliasing the same physical backing -> rejected pre-dispatch!
        let prog_va = 0x3_0000u64;
        let cb_va = 0x4_0000u64;
        let ssbo_va = 0x5_0000u64;
        let alias_va = 0x6_0000u64;
        let code = pack_bundles(&[
            enc_ldc64(2, 0, 0),
            enc_ldc64(4, 0, 8),
            enc_mov32i(6, 0x1111),
            enc_stg_e_u32(6, 2, 0),
            enc_stg_e_u32(6, 4, 0),
            enc_exit(),
        ]);
        bus.write_bytes(prog_va, &code);
        bus.map_zero(ssbo_va, 64);
        bus.map_zero(alias_va, 64);
        bus.backing_aliases.insert(alias_va, ssbo_va);
        let mut cb_bytes = [0u8; 32];
        cb_bytes[0..8].copy_from_slice(&ssbo_va.to_le_bytes());
        cb_bytes[8..16].copy_from_slice(&alias_va.to_le_bytes());
        bus.write_bytes(cb_va, &cb_bytes);

        let mut qmd = sample_qmd([1, 1, 1], [1, 1, 1], 0);
        qmd.constant_buffers[0] = QmdConstBuffer {
            address: GpuVAddr::new(cb_va),
            size: 32,
            valid: true,
        };
        let snap_alias = KeplerComputeDispatchSnapshot {
            indirect_list_slot: None,
            launch_desc_address: GpuVAddr::new(0x1000),
            program_address: GpuVAddr::new(prog_va),
            qmd,
            tex_header_pool: ComputeDescriptorPool::default(),
            tex_sampler_pool: ComputeDescriptorPool::default(),
            local_memory_base: GpuVAddr::new(0),
            local_memory_window: 0,
            bindless_cb_slot: 0,
            is_ampere_shader: false,
        };
        assert_eq!(
            sink.dispatch(&snap_alias, &mut bus),
            Err(GpuExecError::UnsupportedOp {
                op: "maxwell3d_ssbo_overlapping_writable_alias"
            })
        );
        assert_eq!(sink.ssbo_alias_rejects(), 1);
        assert_eq!(sink.ssbo_probed_bytes(), 128);
        assert_eq!(bus.read_bytes(ssbo_va, 4), [0, 0, 0, 0]);
        assert_eq!(sink.finish().unwrap().error_count, 0);
    }

    #[test]
    fn rtx_w24a_kepler_compute_ssbo_and_storage_image() {
        // Live RX 9070 XT compute dispatch:
        // - Reads cbuf[0] word 4 (= 100) + SSBO[0] word 0 (= 23) -> writes 123 to SSBO[0] word 1.
        // - Writes RGBA8 (1.0, 0.0, 1.0, 1.0) = [255, 0, 255, 255] to 2x2 storage image at (0,0).
        let mut bus = SparseBus::default();
        let (prog_va, cb_va, ssbo_va, tic_pool_va, img_va) = (
            0x0010_0000u64,
            0x0020_0000u64,
            0x0030_0000u64,
            0x0040_0000u64,
            0x0050_0000u64,
        );

        let code = pack_bundles(&[
            // R2..R3 = SSBO[0] 64-bit base VA from cbuf[0][0..8]
            enc_ldc64(2, 0, 0),
            // R6 = LDG.E.U32 [R2 + 0] (reads 23)
            enc_ldg_e_u32(6, 2, 0),
            // R6 = R6 + 100 -> 123; STG.E.U32 [R2 + 4], R6
            enc_iadd32i(6, 6, 100),
            enc_stg_e_u32(6, 2, 4),
            // R8..R11 = (1.0, 0.0, 1.0, 1.0) RGBA float; R12..R13 = (0, 0) texel coord
            enc_mov32i(8, 1.0_f32.to_bits()),
            enc_mov32i(9, 0.0_f32.to_bits()),
            enc_mov32i(10, 1.0_f32.to_bits()),
            enc_mov32i(11, 1.0_f32.to_bits()),
            enc_mov32i(12, 0),
            enc_mov32i(13, 0),
            // SUST.P.2D bound_off=2 (cbuf[0] byte offset 8 -> TIC index 0)
            enc_sust_p_2d_bound(8, 12, 2),
            enc_exit(),
        ]);
        bus.write_bytes(prog_va, &code);

        // SSBO: 64 bytes, word 0 = 23, word 1 = 0.
        bus.map_zero(ssbo_va, 64);
        bus.write_bytes(ssbo_va, &23u32.to_le_bytes());

        // Cbuf[0]: bytes 0..8 = ssbo_va, bytes 8..12 = TIC handle 0.
        let mut cb_bytes = [0u8; 32];
        cb_bytes[0..8].copy_from_slice(&ssbo_va.to_le_bytes());
        cb_bytes[8..12].copy_from_slice(&0u32.to_le_bytes());
        bus.write_bytes(cb_va, &cb_bytes);

        // Storage image: 2x2 RGBA8 pitch-linear (pitch = 32 B, 2 rows = 64 B).
        bus.map_zero(img_va, 64);
        let tic_words = make_pitch_rgba8_tic(img_va, 2, 2, 32);
        let mut tic_bytes = [0u8; 32];
        for (i, w) in tic_words.iter().enumerate() {
            tic_bytes[i * 4..(i + 1) * 4].copy_from_slice(&w.to_le_bytes());
        }
        bus.write_bytes(tic_pool_va, &tic_bytes);

        let mut qmd = sample_qmd([1, 1, 1], [1, 1, 1], 0);
        qmd.constant_buffers[0] = QmdConstBuffer {
            address: GpuVAddr::new(cb_va),
            size: 32,
            valid: true,
        };
        let snap = KeplerComputeDispatchSnapshot {
            indirect_list_slot: None,
            launch_desc_address: GpuVAddr::new(0x1000),
            program_address: GpuVAddr::new(prog_va),
            qmd,
            tex_header_pool: ComputeDescriptorPool {
                address: GpuVAddr::new(tic_pool_va),
                limit: 1,
            },
            tex_sampler_pool: ComputeDescriptorPool::default(),
            local_memory_base: GpuVAddr::new(0),
            local_memory_window: 0,
            bindless_cb_slot: 0,
            is_ampere_shader: false,
        };

        let mut sink = VkKeplerComputeSink::new(VkKeplerComputeSinkConfig {
            validation: true,
            ..VkKeplerComputeSinkConfig::default()
        });
        sink.dispatch(&snap, &mut bus).unwrap_or_else(|e| {
            panic!("dispatch failed: {e:?}, vk_err={:?}", sink.last_vk_error())
        });
        assert_eq!(sink.dispatches_executed(), 1);
        assert_eq!(sink.pipelines_cached(), 1);
        assert_eq!(sink.ssbo_probed_bytes(), 64);
        assert_eq!(sink.ssbo_alias_rejects(), 0);
        assert!(sink.last_vk_error().is_none());

        // Verify SSBO word 0 untouched (23) and word 1 written (123).
        assert_eq!(bus.read_bytes(ssbo_va, 4), 23u32.to_le_bytes());
        assert_eq!(bus.read_bytes(ssbo_va + 4, 4), 123u32.to_le_bytes());
        // Verify storage image texel (0,0) = magenta [255, 0, 255, 255], texel (1,0) untouched [0,0,0,0].
        assert_eq!(bus.read_bytes(img_va, 4), [255, 0, 255, 255]);
        assert_eq!(bus.read_bytes(img_va + 4, 4), [0, 0, 0, 0]);

        // Second dispatch hits the cached compute pipeline!
        sink.dispatch(&snap, &mut bus).unwrap_or_else(|e| {
            panic!("dispatch failed: {e:?}, vk_err={:?}", sink.last_vk_error())
        });
        assert_eq!(sink.dispatches_executed(), 2);
        assert_eq!(sink.pipelines_cached(), 1);

        let report = sink.finish().unwrap();
        assert_eq!(report.error_count, 0);
        assert_eq!(report.warning_count, 0);
    }

    #[test]
    fn w24a_compute_format_header_and_cbuf_helpers() {
        // 1) All valid validate_storage_image_format_compat arms.
        for (shader_fmt, vk_fmt, expected) in [
            (
                StorageImageFormat::Unknown,
                vk::Format::R8G8B8A8_UNORM,
                4u32,
            ),
            (StorageImageFormat::Unknown, vk::Format::R32_SFLOAT, 4),
            (
                StorageImageFormat::Unknown,
                vk::Format::R16G16B16A16_SFLOAT,
                8,
            ),
            (
                StorageImageFormat::Unknown,
                vk::Format::R32G32B32A32_SFLOAT,
                16,
            ),
            (StorageImageFormat::Rgba8, vk::Format::R8G8B8A8_UNORM, 4),
            (StorageImageFormat::R32f, vk::Format::R32_SFLOAT, 4),
            (
                StorageImageFormat::Rgba16f,
                vk::Format::R16G16B16A16_SFLOAT,
                8,
            ),
            (
                StorageImageFormat::Rgba32f,
                vk::Format::R32G32B32A32_SFLOAT,
                16,
            ),
            (StorageImageFormat::R32ui, vk::Format::R32_UINT, 4),
            (StorageImageFormat::R32i, vk::Format::R32_SINT, 4),
            (
                StorageImageFormat::Rgba32ui,
                vk::Format::R32G32B32A32_UINT,
                16,
            ),
        ] {
            assert_eq!(
                validate_storage_image_format_compat(shader_fmt, vk_fmt),
                Ok(expected)
            );
        }

        // 2) synthesize_compute_header encodes workgroup dims, shared mem, local mem.
        let mut qmd = sample_qmd([2, 1, 1], [4, 2, 1], 1024);
        qmd.shader_local_memory_low_size = 64;
        qmd.shader_local_memory_high_size = 32;
        qmd.shader_local_memory_crs_size = 16;
        let hdr = synthesize_compute_header(&qmd);
        assert_eq!(hdr.stage, ShaderStage::Compute);
        assert_eq!(hdr.local_memory_size, 96);
        assert_eq!(hdr.local_memory_crs_size, 16);
        assert_eq!(&hdr.raw[0..6], &[4, 0, 2, 0, 1, 0]);
        assert_eq!(&hdr.raw[8..12], &1024u32.to_le_bytes());

        // 3) Debug + unused sink finish().
        let unused = VkKeplerComputeSink::new(VkKeplerComputeSinkConfig::default());
        assert!(format!("{unused:?}").contains("VkKeplerComputeSink"));
        assert_eq!(unused.finish().unwrap().error_count, 0);

        // 4) fetch_compute_cbufs rejects unbound cbuf; reads dynamic & static cbufs cleanly.
        let mut bus = SparseBus::default();
        let mut res = viberden_shader::ResourceInfo::default();
        res.cbufs.push(CbufBinding {
            binding: 0,
            descriptor_binding: cbuf_descriptor_binding(ShaderStage::Compute, 0),
            max_byte_offset: 12,
        });
        assert_eq!(
            fetch_compute_cbufs(&res, 0, &qmd.constant_buffers, &mut bus).unwrap()[0].2,
            vec![0u8; 16]
        );
        bus.write_bytes(0x1_0000, &[0xAB; 64]);
        qmd.constant_buffers[0] = QmdConstBuffer {
            address: GpuVAddr::new(0x1_0000),
            size: 64,
            valid: true,
        };
        let static_cb = fetch_compute_cbufs(&res, 0, &qmd.constant_buffers, &mut bus).unwrap();
        assert_eq!(static_cb[0].2.len(), 16);
        res.dynamic_cbuf_mask = 1;
        let dyn_cb = fetch_compute_cbufs(&res, 0, &qmd.constant_buffers, &mut bus).unwrap();
        assert_eq!(dyn_cb[0].2.len(), 64);
    }

    #[test]
    fn null_tic_header_binds_zero_storage_image_without_writeback() {
        use viberden_shader::ir::{StorageImageFormat, StorageImageHandle};

        // FE: TIC slot 0 holds NVN's null header (format 0, address 0, swizzle bits only). The GPU
        // reads zero and drops writes; the dispatch must not abort.
        let mut bus = SparseBus::default();
        let header_va = 0x2_0000u64;
        bus.map_zero(header_va, 64);
        let null_words = [0x0002_4900u32, 0, 0x0060_0000, 0, 0, 0, 0, 0];
        for (i, w) in null_words.iter().enumerate() {
            bus.write_bytes(header_va + 4 * i as u64, &w.to_le_bytes());
        }
        let snap = KeplerComputeDispatchSnapshot {
            indirect_list_slot: None,
            launch_desc_address: GpuVAddr::new(0x1000),
            program_address: GpuVAddr::new(0x2000),
            qmd: sample_qmd([1, 1, 1], [1, 1, 1], 0),
            tex_header_pool: ComputeDescriptorPool {
                address: GpuVAddr::new(header_va),
                limit: 1,
            },
            tex_sampler_pool: ComputeDescriptorPool {
                address: GpuVAddr::new(0x2_1000),
                limit: 1,
            },
            local_memory_base: GpuVAddr::new(0),
            local_memory_window: 0,
            bindless_cb_slot: 0,
            is_ampere_shader: true,
        };
        let img = StorageImageBinding {
            binding: 1504,
            handle: StorageImageHandle {
                cbuf_binding: None,
                cbuf_byte_offset: 0,
            },
            dim: StorageImageDim::Dim2D,
            format: StorageImageFormat::R32ui,
            readable: true,
            writable: true,
        };
        let cbufs = vec![(ShaderStage::Compute, 0u32, vec![0u8; 16])];
        let (reqs, writebacks, ranges) =
            fetch_compute_storage_images(&[img], &cbufs, &snap, &mut bus).unwrap();
        assert_eq!(reqs.len(), 1);
        assert_eq!(reqs[0].vk_format, vk::Format::R32_UINT);
        assert_eq!((reqs[0].width, reqs[0].height), (1, 1));
        assert_eq!(reqs[0].pixels, vec![0u8; 4]);
        assert!(writebacks.is_empty() && ranges.is_empty());
    }

    #[test]
    fn w24a_compute_storage_image_tex_and_block_linear_writeback() {
        use viberden_shader::ir::{StorageImageFormat, StorageImageHandle};

        let mut bus = SparseBus::default();
        let qmd = sample_qmd([1, 1, 1], [1, 1, 1], 0);
        let cb_handle0 = vec![(ShaderStage::Compute, 0u32, vec![0u8; 16])];
        let mut snap = KeplerComputeDispatchSnapshot {
            indirect_list_slot: None,
            launch_desc_address: GpuVAddr::new(0x1000),
            program_address: GpuVAddr::new(0x2000),
            qmd,
            tex_header_pool: ComputeDescriptorPool {
                address: GpuVAddr::new(0x2_0000),
                limit: 2,
            },
            tex_sampler_pool: ComputeDescriptorPool {
                address: GpuVAddr::new(0x2_1000),
                limit: 2,
            },
            local_memory_base: GpuVAddr::new(0),
            local_memory_window: 0,
            bindless_cb_slot: 0,
            is_ampere_shader: false,
        };
        let bad_dim_img = StorageImageBinding {
            binding: 224,
            handle: StorageImageHandle {
                cbuf_binding: None,
                cbuf_byte_offset: 0,
            },
            dim: StorageImageDim::Buffer1D,
            format: StorageImageFormat::Rgba8,
            readable: false,
            writable: true,
        };

        let img_va = 0x3_0000u64;
        bus.map_zero(img_va, 64);
        let tic_words = make_pitch_rgba8_tic(img_va, 2, 2, 32);
        let mut tic_bytes = [0u8; 32];
        for (i, w) in tic_words.iter().enumerate() {
            tic_bytes[i * 4..(i + 1) * 4].copy_from_slice(&w.to_le_bytes());
        }
        bus.write_bytes(0x2_0000, &tic_bytes);
        // A buffer image needs a buffer TIC; a pitch one is refused.
        assert_eq!(
            fetch_compute_storage_images(&[bad_dim_img], &cb_handle0, &snap, &mut bus).unwrap_err(),
            GpuExecError::UnsupportedOp {
                op: "kepler_compute_unsupported_tic_view"
            }
        );
        // Overlapping writable storage images on same TIC fail closed via unified alias check.
        let img2d_a = StorageImageBinding {
            dim: StorageImageDim::Dim2D,
            ..bad_dim_img
        };
        let img2d_b = StorageImageBinding {
            binding: 225,
            ..img2d_a
        };
        let (_, _, img_ranges) =
            fetch_compute_storage_images(&[img2d_a, img2d_b], &cb_handle0, &snap, &mut bus)
                .unwrap();
        assert_eq!(
            reject_overlapping_writable_ssbos(&img_ranges, &bus).unwrap_err(),
            GpuExecError::UnsupportedOp {
                op: "maxwell3d_ssbo_overlapping_writable_alias"
            }
        );

        // 6) fetch_compute_textures_2d with ViaHeaderIndex & Independently + OOB pool.
        let mut tsc_w = [0u32; 8];
        tsc_w[1] = 1 | (1 << 4) | (1 << 6); // Nearest, Nearest, None
        let mut sampler_bytes = [0u8; 32];
        for (i, w) in tsc_w.iter().enumerate() {
            sampler_bytes[i * 4..(i + 1) * 4].copy_from_slice(&w.to_le_bytes());
        }
        bus.write_bytes(0x2_1000, &sampler_bytes);
        let tex_b = Texture2dBinding {
            binding: 96,
            cbuf_binding: None,
            cbuf_byte_offset: 0,
            target: TexTarget::Color2D,
            query_only: false,
        };
        let limits = ComputeDeviceLimits::default();
        let (fetched_via, tex_ranges) =
            fetch_compute_textures_2d(&[tex_b], &cb_handle0, &snap, &limits, &mut bus).unwrap();
        assert_eq!(fetched_via.len(), 1);
        assert_eq!(fetched_via[0].width, 2);
        assert_eq!(tex_ranges.len(), 1);
        assert!(!tex_ranges[0].1);
        snap.qmd.sampler_index = QmdSamplerIndex::Independently;
        let (fetched_ind, _) =
            fetch_compute_textures_2d(&[tex_b], &cb_handle0, &snap, &limits, &mut bus).unwrap();
        assert_eq!(fetched_ind.len(), 1);

        // 7) Block-linear storage image writeback round-trip + pitch < row_bytes fail-closed.
        let mut bad_tic = TicDescriptor::decode(tic_words).unwrap();
        bad_tic.pitch_bytes = 4; // < row_bytes (2 * 4 = 8)
        let bad_wb = StorageImageWriteback {
            binding: 224,
            tic: bad_tic,
            guest_va: bad_tic.address,
            layer_stride: 0,
            slice_footprint: 0,
            width: 2,
            height: 2,
            depth: 1,
            array_layers: 1,
            bpp: 4,
            block_height_log2: 0,
            block_depth_log2: 0,
        };
        assert_eq!(
            write_storage_image_readback_to_bus(&bad_wb, &[0u8; 16], &mut bus),
            Err(GpuExecError::InvalidSurface(
                "kepler_compute_storage_image_pitch"
            ))
        );
        let bl_va = 0x4_0000u64;
        bus.map_zero(bl_va, 512);
        let mut bl_tic = TicDescriptor::decode(tic_words).unwrap();
        bl_tic.header_version = TicHeaderVersion::BlockLinear;
        bl_tic.address = GpuVAddr::new(bl_va);
        bl_tic.block_size_log2 = [0, 0, 0];
        let bl_wb = StorageImageWriteback {
            binding: 224,
            tic: bl_tic,
            guest_va: bl_tic.address,
            layer_stride: 512,
            slice_footprint: 512,
            width: 2,
            height: 2,
            depth: 1,
            array_layers: 1,
            bpp: 4,
            block_height_log2: 0,
            block_depth_log2: 0,
        };
        let px = [1u8, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16];
        write_storage_image_readback_to_bus(&bl_wb, &px, &mut bus).unwrap();
        assert_eq!(bus.read_bytes(bl_va, 8), px[0..8]);
    }

    #[test]
    fn w24a_compute_boundary_and_pool_mutant_guards() {
        // 1) ComputeDeviceLimits::from_vk_limits copies actual Vulkan limits.
        let vk_lim = vk::PhysicalDeviceLimits {
            max_compute_work_group_count: [100, 200, 300],
            max_compute_work_group_size: [64, 32, 16],
            max_compute_work_group_invocations: 512,
            max_compute_shared_memory_size: 49_152,
            ..vk::PhysicalDeviceLimits::default()
        };
        let lim = ComputeDeviceLimits::from_vk_limits(
            &vk_lim,
            true,
            true,
            true,
            32,
            64,
            vk::SubgroupFeatureFlags::BASIC,
            vk::ShaderStageFlags::COMPUTE,
        );
        assert_eq!(
            (
                lim.work_group_count,
                lim.work_group_size,
                lim.work_group_invocations,
                lim.shared_memory_size,
                lim.sampler_mirror_clamp_to_edge
            ),
            ([100, 200, 300], [64, 32, 16], 512, 49_152, true)
        );

        // 2) Exact-boundary equality passes; +2 over max fails (kills >= and == mutants).
        assert!(
            validate_compute_dispatch_limits(
                &sample_qmd([100, 200, 300], [64, 8, 1], 49_152),
                &lim
            )
            .is_ok()
        );
        assert!(
            validate_compute_dispatch_limits(&sample_qmd([102, 1, 1], [1, 1, 1], 0), &lim).is_err()
        );
        assert!(
            validate_compute_dispatch_limits(&sample_qmd([1, 1, 1], [66, 1, 1], 0), &lim).is_err()
        );
    }

    #[test]
    fn w24a_compute_pool_and_patch_mutant_guards() {
        // 4) collect_required_compute_cbuf_slots merges duplicate slots and keeps distinct slots.
        let cbs = [
            CbufBinding {
                binding: 0,
                descriptor_binding: 0,
                max_byte_offset: 12,
            },
            CbufBinding {
                binding: 2,
                descriptor_binding: 2,
                max_byte_offset: 28,
            },
            CbufBinding {
                binding: 0,
                descriptor_binding: 0,
                max_byte_offset: 44,
            },
        ];
        let slots = collect_required_compute_cbuf_slots(&cbs, &[], &[], &[], 0);
        assert_eq!(slots, vec![(0, 48), (2, 32)]);

        // 5) fetch_compute_cbufs: invalid-with-valid-addr/size, valid+addr=0, valid+size=0 fail;
        //    slot 1 dynamic reads full size.
        let mut bus = SparseBus::default();
        bus.write_bytes(0x1_0000, &[0xCC; 64]);
        let mut qmd = sample_qmd([1, 1, 1], [1, 1, 1], 0);
        let mut res = viberden_shader::ResourceInfo::default();
        res.cbufs.push(cbs[0]);
        qmd.constant_buffers[0] = QmdConstBuffer {
            address: GpuVAddr::new(0x1_0000),
            size: 64,
            valid: false,
        };
        assert_eq!(
            fetch_compute_cbufs(&res, 0, &qmd.constant_buffers, &mut bus).unwrap()[0].2,
            vec![0u8; 16]
        );
        qmd.constant_buffers[0] = QmdConstBuffer {
            address: GpuVAddr::new(0),
            size: 64,
            valid: true,
        };
        assert_eq!(
            fetch_compute_cbufs(&res, 0, &qmd.constant_buffers, &mut bus).unwrap()[0].2,
            vec![0u8; 16]
        );
        qmd.constant_buffers[0].address = GpuVAddr::new(0x1_0000);
        qmd.constant_buffers[0].size = 0;
        assert_eq!(
            fetch_compute_cbufs(&res, 0, &qmd.constant_buffers, &mut bus).unwrap()[0].2,
            vec![0u8; 16]
        );
        qmd.constant_buffers[1] = QmdConstBuffer {
            address: GpuVAddr::new(0x1_0000),
            size: 64,
            valid: true,
        };
        let mut res1 = viberden_shader::ResourceInfo::default();
        res1.cbufs.push(CbufBinding {
            binding: 1,
            descriptor_binding: 1,
            max_byte_offset: 12,
        });
        res1.dynamic_cbuf_mask = 1 << 1;
        let dyn1 = fetch_compute_cbufs(&res1, 0, &qmd.constant_buffers, &mut bus).unwrap();
        assert_eq!(dyn1[0].2.len(), 64);

        // 6) read_u32_from_cbufs non-zero + read_pool_descriptor_words boundaries.
        let cb_nz = vec![(
            ShaderStage::Compute,
            0u32,
            0x1234_5678u32.to_le_bytes().to_vec(),
        )];
        assert_eq!(read_u32_from_cbufs(&cb_nz, 0, 0), Ok(0x1234_5678));
        assert_eq!(
            read_pool_descriptor_words(GpuVAddr::new(0), 2, 0, &mut bus),
            Err(GpuExecError::InvalidSurface(
                "kepler_compute_descriptor_pool_oob"
            ))
        );
        bus.write_bytes(0x2_0000, &[0u8; 96]);
        assert!(read_pool_descriptor_words(GpuVAddr::new(0x2_0000), 2, 2, &mut bus).is_ok());
        assert_eq!(
            read_pool_descriptor_words(GpuVAddr::new(0x2_0000), 2, 4, &mut bus),
            Err(GpuExecError::InvalidSurface(
                "kepler_compute_descriptor_pool_oob"
            ))
        );
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "integration unit test covers pitch, RO SSBO, BC1, indep sampler, OOB, and zeroed TIC/TSC"
    )]
    fn w24a_compute_pitch_ro_bc1_and_indep_sampler_guards() {
        use viberden_shader::ir::{StorageImageFormat, StorageImageHandle};

        let mut bus = SparseBus::default();
        let qmd = sample_qmd([1, 1, 1], [1, 1, 1], 0);
        // Pitch == row_bytes succeeds; RO+RO overlapping storage images succeed; BC1 rejected;
        // Independently sampler uses shifted tsc_index.
        let img_va = 0x3_0000u64;
        bus.map_zero(img_va, 64);
        let tic_w = make_pitch_rgba8_tic(img_va, 2, 2, 32);
        let mut exact_pitch_tic = TicDescriptor::decode(tic_w).unwrap();
        exact_pitch_tic.pitch_bytes = 8; // == row_bytes (2 * 4)
        let exact_wb = StorageImageWriteback {
            binding: 224,
            tic: exact_pitch_tic,
            guest_va: exact_pitch_tic.address,
            layer_stride: 0,
            slice_footprint: 0,
            width: 2,
            height: 2,
            depth: 1,
            array_layers: 1,
            bpp: 4,
            block_height_log2: 0,
            block_depth_log2: 0,
        };
        assert!(write_storage_image_readback_to_bus(&exact_wb, &[0x55; 16], &mut bus).is_ok());

        let mut tic_bytes = [0u8; 32];
        for (i, w) in tic_w.iter().enumerate() {
            tic_bytes[i * 4..(i + 1) * 4].copy_from_slice(&w.to_le_bytes());
        }
        bus.write_bytes(0x2_0000, &tic_bytes);
        // Slot 1 in TIC pool = BC1 (DXT1 = 0x24) -> rejected for both storage image & compute tex.
        let mut bc1_w = tic_w;
        bc1_w[0] = (bc1_w[0] & !0x7F) | 0x24;
        let mut bc1_bytes = [0u8; 32];
        for (i, w) in bc1_w.iter().enumerate() {
            bc1_bytes[i * 4..(i + 1) * 4].copy_from_slice(&w.to_le_bytes());
        }
        bus.write_bytes(0x2_0020, &bc1_bytes);
        let mut tsc_w0 = [0u32; 8];
        tsc_w0[1] = 1 | (1 << 4) | (1 << 6); // Nearest
        let mut tsc_w1 = [0u32; 8];
        tsc_w1[1] = 2 | (2 << 4) | (1 << 6); // Linear
        for (idx, tw) in [tsc_w0, tsc_w1].iter().enumerate() {
            let mut buf = [0u8; 32];
            for (i, w) in tw.iter().enumerate() {
                buf[i * 4..(i + 1) * 4].copy_from_slice(&w.to_le_bytes());
            }
            bus.write_bytes(0x2_1000 + (idx as u64) * 32, &buf);
        }
        let mut snap = KeplerComputeDispatchSnapshot {
            indirect_list_slot: None,
            launch_desc_address: GpuVAddr::new(0x1000),
            program_address: GpuVAddr::new(0x2000),
            qmd,
            tex_header_pool: ComputeDescriptorPool {
                address: GpuVAddr::new(0x2_0000),
                limit: 2,
            },
            tex_sampler_pool: ComputeDescriptorPool {
                address: GpuVAddr::new(0x2_1000),
                limit: 2,
            },
            local_memory_base: GpuVAddr::new(0),
            local_memory_window: 0,
            bindless_cb_slot: 0,
            is_ampere_shader: false,
        };
        let ro_img = StorageImageBinding {
            binding: 224,
            handle: StorageImageHandle {
                cbuf_binding: None,
                cbuf_byte_offset: 0,
            },
            dim: StorageImageDim::Dim2D,
            format: StorageImageFormat::Rgba8,
            readable: true,
            writable: false,
        };
        let ro_img2 = StorageImageBinding {
            binding: 225,
            ..ro_img
        };
        let cb0 = vec![(ShaderStage::Compute, 0u32, vec![0u8; 16])];
        let (_, _, ro_ranges) =
            fetch_compute_storage_images(&[ro_img, ro_img2], &cb0, &snap, &mut bus).unwrap();
        assert!(reject_overlapping_writable_ssbos(&ro_ranges, &bus).is_ok());
        // RW+RO and RO+RW overlapping storage images both fail closed via unified alias check.
        let writable_img = StorageImageBinding {
            binding: 226,
            writable: true,
            ..ro_img
        };
        for pair in [[ro_img, writable_img], [writable_img, ro_img]] {
            let (_, _, ranges) =
                fetch_compute_storage_images(&pair, &cb0, &snap, &mut bus).unwrap();
            assert_eq!(
                reject_overlapping_writable_ssbos(&ranges, &bus).unwrap_err(),
                GpuExecError::UnsupportedOp {
                    op: "maxwell3d_ssbo_overlapping_writable_alias"
                }
            );
        }
        let cb1 = vec![(ShaderStage::Compute, 0u32, 1u32.to_le_bytes().to_vec())];
        assert_eq!(
            fetch_compute_storage_images(&[ro_img], &cb1, &snap, &mut bus).unwrap_err(),
            GpuExecError::UnsupportedOp {
                op: "kepler_compute_storage_image_format"
            }
        );
        // Combined Vulkan bitmask constants match their named flags.
        assert_eq!(
            HOST_VISIBLE_COHERENT,
            vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT
        );
        assert_eq!(
            STAGING_BUF_USAGE,
            vk::BufferUsageFlags::TRANSFER_SRC | vk::BufferUsageFlags::TRANSFER_DST
        );
        assert_eq!(
            STORAGE_IMG_USAGE,
            vk::ImageUsageFlags::STORAGE
                | vk::ImageUsageFlags::TRANSFER_DST
                | vk::ImageUsageFlags::TRANSFER_SRC
        );
        assert_eq!(
            SAMPLED_IMG_USAGE,
            vk::ImageUsageFlags::SAMPLED | vk::ImageUsageFlags::TRANSFER_DST
        );
        assert_eq!(
            POST_COMPUTE_DST_ACCESS,
            vk::AccessFlags::HOST_READ | vk::AccessFlags::TRANSFER_READ
        );
        assert_eq!(
            POST_COMPUTE_DST_STAGE,
            vk::PipelineStageFlags::HOST | vk::PipelineStageFlags::TRANSFER
        );
        assert_eq!(
            SHADER_READ_WRITE_ACCESS,
            vk::AccessFlags::SHADER_READ | vk::AccessFlags::SHADER_WRITE
        );

        // Independently sampler index 1 selects Linear filter (vs Nearest at index 0).
        snap.qmd.sampler_index = QmdSamplerIndex::Independently;
        let tex_b = Texture2dBinding {
            binding: 96,
            cbuf_binding: None,
            cbuf_byte_offset: 0,
            target: TexTarget::Color2D,
            query_only: false,
        };
        let handle_tic0_tsc1: u32 = 1 << 20;
        let cb_ind = vec![(
            ShaderStage::Compute,
            0u32,
            handle_tic0_tsc1.to_le_bytes().to_vec(),
        )];
        let limits = ComputeDeviceLimits::default();
        let (fetched, _) =
            fetch_compute_textures_2d(&[tex_b], &cb_ind, &snap, &limits, &mut bus).unwrap();
        assert_eq!(
            fetched[0].sampler.mag_filter,
            crate::maxwell_3d_state::Maxwell3dFilter::Linear
        );
        // Slot 1 is BC1 (0x24): storage images reject it (tested above), while compute sampled
        // textures now decode compressed BC1/ASTC formats cleanly.
        let (bc1_fetched, _) =
            fetch_compute_textures_2d(&[tex_b], &cb1, &snap, &limits, &mut bus).unwrap();
        assert_eq!(bc1_fetched[0].vk_format, vk::Format::BC1_RGBA_UNORM_BLOCK);
        let mut oob_snap = snap;
        oob_snap.tex_header_pool.limit = 0;
        let (oob_fetched, oob_ranges) =
            fetch_compute_textures_2d(&[tex_b], &cb1, &oob_snap, &limits, &mut bus).unwrap();
        assert_eq!(oob_fetched.len(), 1);
        assert_eq!((oob_fetched[0].width, oob_fetched[0].height), (1, 1));
        assert_eq!(&*oob_fetched[0].pixels, &[0, 0, 0, 0]);
        assert_eq!(oob_ranges, []);

        // [B4] Zeroed TIC/TSC ([0u32; 8]) checked before decode -> null texture + default sampler.
        let zero_tic_va = 0x0040_0000u64;
        let null_sampler_va = 0x0041_0000u64;
        bus.map_zero(zero_tic_va, 32);
        bus.map_zero(null_sampler_va, 32);
        bus.write_gpu(GpuVAddr::new(zero_tic_va), &[0u8; 32])
            .unwrap();
        bus.write_gpu(GpuVAddr::new(null_sampler_va), &[0u8; 32])
            .unwrap();
        let mut zero_snap = snap;
        zero_snap.tex_header_pool = ComputeDescriptorPool {
            address: GpuVAddr::new(zero_tic_va),
            limit: 1,
        };
        zero_snap.tex_sampler_pool = ComputeDescriptorPool {
            address: GpuVAddr::new(null_sampler_va),
            limit: 1,
        };
        let cb_zero = vec![(ShaderStage::Compute, 0u32, 0u32.to_le_bytes().to_vec())];
        let mut null_count = 0u64;
        let (zero_fetched, zero_ranges) = fetch_compute_textures_2d_with_counter(
            &[tex_b],
            &cb_zero,
            &zero_snap,
            &limits,
            &mut bus,
            Some(&mut null_count),
            None,
        )
        .unwrap();
        assert_eq!(null_count, 1);
        assert_eq!(zero_fetched.len(), 1);
        assert_eq!(&*zero_fetched[0].pixels, &[0, 0, 0, 0]);
        assert_eq!(zero_fetched[0].sampler, Maxwell3dSamplerConfig::default());
        assert_eq!(zero_ranges, []);
    }

    #[test]
    fn w24a_compute_sink_lifecycle_cache_and_ro_ssbo() {
        // 1) pipelines_cached() == 0 initially, 1 after shader A, 2 after shader B;
        //    shader A uses a read-only SSBO + writable SSBO so `binding && writable` is tested.
        let mut bus = SparseBus::default();
        let (prog_a, prog_b, cb_va, src_ssbo, dst_ssbo) = (
            0x0010_0000u64,
            0x0011_0000u64,
            0x0020_0000u64,
            0x0030_0000u64,
            0x0031_0000u64,
        );
        let code_a = pack_bundles(&[
            enc_ldc64(2, 0, 0),
            enc_ldc64(4, 0, 8),
            enc_ldg_e_u32(6, 2, 0),
            enc_stg_e_u32(6, 4, 0),
            enc_exit(),
        ]);
        let code_b = pack_bundles(&[
            enc_ldc64(4, 0, 8),
            enc_mov32i(6, 0x9999),
            enc_stg_e_u32(6, 4, 0),
            enc_exit(),
        ]);
        bus.write_bytes(prog_a, &code_a);
        bus.write_bytes(prog_b, &code_b);
        bus.map_zero(src_ssbo, 64);
        bus.map_zero(dst_ssbo, 64);
        bus.write_bytes(src_ssbo, &0x4242_4242u32.to_le_bytes());
        let mut cb_bytes = [0u8; 32];
        cb_bytes[0..8].copy_from_slice(&src_ssbo.to_le_bytes());
        cb_bytes[8..16].copy_from_slice(&dst_ssbo.to_le_bytes());
        bus.write_bytes(cb_va, &cb_bytes);

        let mut qmd = sample_qmd([1, 1, 1], [1, 1, 1], 0);
        qmd.constant_buffers[0] = QmdConstBuffer {
            address: GpuVAddr::new(cb_va),
            size: 32,
            valid: true,
        };
        let mut snap = KeplerComputeDispatchSnapshot {
            indirect_list_slot: None,
            launch_desc_address: GpuVAddr::new(0x1000),
            program_address: GpuVAddr::new(prog_a),
            qmd,
            tex_header_pool: ComputeDescriptorPool::default(),
            tex_sampler_pool: ComputeDescriptorPool::default(),
            local_memory_base: GpuVAddr::new(0),
            local_memory_window: 0,
            bindless_cb_slot: 0,
            is_ampere_shader: false,
        };

        let mut sink = VkKeplerComputeSink::new(VkKeplerComputeSinkConfig {
            validation: true,
            ..VkKeplerComputeSinkConfig::default()
        });
        assert_eq!(sink.pipelines_cached(), 0);
        sink.dispatch(&snap, &mut bus).unwrap();
        assert_eq!(sink.pipelines_cached(), 1);
        assert_eq!(bus.read_bytes(dst_ssbo, 4), 0x4242_4242u32.to_le_bytes());

        snap.program_address = GpuVAddr::new(prog_b);
        sink.dispatch(&snap, &mut bus).unwrap();
        assert_eq!(sink.pipelines_cached(), 2);
        assert_eq!(bus.read_bytes(dst_ssbo, 4), 0x9999u32.to_le_bytes());

        // Trigger a translate error (empty/invalid opcode) to verify last_vk_error() is Some.
        let bad_prog = 0x0012_0000u64;
        bus.write_bytes(
            bad_prog,
            &pack_bundles(&[0xDEAD_BEEF_0000_0000, enc_exit()]),
        );
        snap.program_address = GpuVAddr::new(bad_prog);
        assert!(sink.dispatch(&snap, &mut bus).is_err());
        assert!(sink.last_vk_error().is_some());

        // Drop shuts down the worker cleanly (kills `Drop::drop -> ()` mutant).
        let alive_flag = Arc::clone(&sink.worker.as_ref().unwrap().alive);
        assert!(alive_flag.load(Ordering::Acquire));
        drop(sink);
        assert!(!alive_flag.load(Ordering::Acquire));

        // Disconnected worker causes finish() to return Err (kills `finish -> Ok(Default)` mutant).
        let (tx, rx) = mpsc::channel();
        drop(rx);
        let mut dead_sink = VkKeplerComputeSink::new(VkKeplerComputeSinkConfig::default());
        dead_sink.worker = Some(ComputeWorkerHandle {
            tx,
            join: None,
            alive: Arc::new(AtomicBool::new(false)),
        });
        assert!(dead_sink.finish().is_err());
    }

    #[test]
    fn a_raw_access_sees_any_image_of_its_size() {
        use StorageImageFormat::{R32f, R32ui, Rg32ui, Rgba8, Unknown};
        use vk::Format;
        for (shader, image, view) in [
            (
                Rg32ui,
                Format::R16G16B16A16_SINT,
                Ok((Format::R32G32_UINT, 8)),
            ),
            (R32ui, Format::R8G8B8A8_SRGB, Ok((Format::R32_UINT, 4))),
            (
                Unknown,
                Format::R8G8B8A8_SRGB,
                Ok((Format::R8G8B8A8_UNORM, 4)),
            ),
            (
                Rgba8,
                Format::B8G8R8A8_UNORM,
                Ok((Format::B8G8R8A8_UNORM, 4)),
            ),
            // Another size, a format the shader converts to, and depth stay out.
            (Rg32ui, Format::R32_UINT, Err(())),
            (R32f, Format::R32_UINT, Err(())),
            (R32ui, Format::D32_SFLOAT, Err(())),
        ] {
            let got = storage_image_view_format(shader, image, true).map_err(|_| ());
            assert_eq!(got, view, "{shader:?} on {image:?}");
        }
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "exhaustive storage image format compatibility matrix across all 36 Vulkan formats and extended caps"
    )]
    fn w24a_compute_b2_tic_view_and_storage_image_format_compat() {
        let tic_w = make_pitch_rgba8_tic(0x3_0000, 2, 2, 32);
        let base_tic = TicDescriptor::decode(tic_w).unwrap();
        let make_decoded = || TicDecodedData {
            vk_format: vk::Format::R8G8B8A8_UNORM,
            is_bc: false,
            is_texel_buffer: false,
            aspect: vk::ImageAspectFlags::COLOR,
            target: TexTarget::Color2D,
            width: 2,
            height: 2,
            depth: 1,
            array_layers: 1,
            view_layers: 1,
            mip_levels: 1,
            swizzle: [vk::ComponentSwizzle::IDENTITY; 4],
            mip_regions: Arc::from([]),
            guest_footprint: 16,
            guest_ranges: Arc::from([]),
            pixels: Arc::from(vec![0u8; 16]),
            content_id: 0,
            astc_gpu_block_dims: None,
        };
        let base_decoded = make_decoded();
        assert!(validate_compute_tic_view(&base_tic, &base_decoded).is_ok());

        // Sampled compute TIC views now support 3D/Array/Cube, DEPTH aspect, multi-mip,
        // res_min_mip_level > 0, and base_layer > 0; reject MSAA and STENCIL-only views.
        let mut ok_3d = make_decoded();
        ok_3d.target = TexTarget::Color3D;
        assert!(validate_compute_tic_view(&base_tic, &ok_3d).is_ok());
        let mut ok_depth = make_decoded();
        ok_depth.aspect = vk::ImageAspectFlags::DEPTH;
        assert!(validate_compute_tic_view(&base_tic, &ok_depth).is_ok());
        let mut ok_mips = make_decoded();
        ok_mips.mip_levels = 2;
        assert!(validate_compute_tic_view(&base_tic, &ok_mips).is_ok());
        let mut ok_min_mip = base_tic;
        ok_min_mip.res_min_mip_level = 1;
        assert!(validate_compute_tic_view(&ok_min_mip, &base_decoded).is_ok());
        let mut ok_layer = base_tic;
        ok_layer.base_layer = 1;
        assert!(validate_compute_tic_view(&ok_layer, &base_decoded).is_ok());

        // MSAA sampled textures and STENCIL-only aspects still fail closed.
        let mut bad_msaa = make_decoded();
        bad_msaa.target = TexTarget::Color2DMs;
        assert_eq!(
            validate_compute_tic_view(&base_tic, &bad_msaa).unwrap_err(),
            GpuExecError::UnsupportedOp {
                op: "kepler_compute_unsupported_tic_view"
            }
        );
        let mut bad_stencil = make_decoded();
        bad_stencil.aspect = vk::ImageAspectFlags::STENCIL;
        assert_eq!(
            validate_compute_tic_view(&base_tic, &bad_stencil).unwrap_err(),
            GpuExecError::UnsupportedOp {
                op: "kepler_compute_unsupported_tic_view"
            }
        );
        // Storage images still reject DEPTH aspect and mismatched target dimensionality.
        assert_eq!(
            validate_storage_image_tic_view(StorageImageDim::Dim2D, &base_tic, &ok_depth)
                .unwrap_err(),
            GpuExecError::UnsupportedOp {
                op: "kepler_compute_unsupported_tic_view"
            }
        );
        assert_eq!(
            validate_storage_image_tic_view(StorageImageDim::Dim2D, &base_tic, &ok_3d).unwrap_err(),
            GpuExecError::UnsupportedOp {
                op: "kepler_compute_unsupported_tic_view"
            }
        );

        // Extended storage image formats fail closed when the device lacks
        // `shaderStorageImageExtendedFormats`, and succeed for matching formats when supported.
        for (ext_fmt, matching_vk, expected_bpp) in [
            (StorageImageFormat::R8ui, vk::Format::R8_UINT, 1u32),
            (StorageImageFormat::R8i, vk::Format::R8_SINT, 1),
            (StorageImageFormat::R16ui, vk::Format::R16_UINT, 2),
            (StorageImageFormat::R16i, vk::Format::R16_SINT, 2),
            (StorageImageFormat::Rg32ui, vk::Format::R32G32_UINT, 8),
        ] {
            assert_eq!(
                validate_storage_image_format_compat_with_caps(ext_fmt, matching_vk, false),
                Err(GpuExecError::UnsupportedOp {
                    op: "kepler_compute_storage_image_extended_format"
                })
            );
            assert_eq!(
                validate_storage_image_format_compat_with_caps(ext_fmt, matching_vk, true),
                Ok(expected_bpp)
            );
            assert_eq!(
                validate_storage_image_format_compat_with_caps(ext_fmt, vk::Format::R32_UINT, true),
                Err(GpuExecError::UnsupportedOp {
                    op: "kepler_compute_storage_image_format"
                })
            );
        }

        // Unknown accepts all 36 standard storage-compatible linear formats + sRGB linear twins;
        // explicit formats reject mismatched VkFormats; non-storage formats reject under Unknown.
        for (vk_fmt, expected_bpp) in [
            (vk::Format::R8_UNORM, 1u32),
            (vk::Format::R8_SNORM, 1),
            (vk::Format::R8_UINT, 1),
            (vk::Format::R8_SINT, 1),
            (vk::Format::R8G8_UNORM, 2),
            (vk::Format::R8G8_SNORM, 2),
            (vk::Format::R8G8_UINT, 2),
            (vk::Format::R8G8_SINT, 2),
            (vk::Format::R16_SFLOAT, 2),
            (vk::Format::R16_UNORM, 2),
            (vk::Format::R16_SNORM, 2),
            (vk::Format::R16_UINT, 2),
            (vk::Format::R16_SINT, 2),
            (vk::Format::R8G8B8A8_UNORM, 4),
            (vk::Format::R8G8B8A8_SRGB, 4),
            (vk::Format::R8G8B8A8_SNORM, 4),
            (vk::Format::R8G8B8A8_UINT, 4),
            (vk::Format::R8G8B8A8_SINT, 4),
            (vk::Format::B8G8R8A8_UNORM, 4),
            (vk::Format::B8G8R8A8_SRGB, 4),
            (vk::Format::R16G16_SFLOAT, 4),
            (vk::Format::R16G16_UNORM, 4),
            (vk::Format::R16G16_SNORM, 4),
            (vk::Format::R16G16_UINT, 4),
            (vk::Format::R16G16_SINT, 4),
            (vk::Format::R32_SFLOAT, 4),
            (vk::Format::R32_UINT, 4),
            (vk::Format::R32_SINT, 4),
            (vk::Format::B10G11R11_UFLOAT_PACK32, 4),
            (vk::Format::A2B10G10R10_UNORM_PACK32, 4),
            (vk::Format::A2B10G10R10_UINT_PACK32, 4),
            (vk::Format::R16G16B16A16_SFLOAT, 8),
            (vk::Format::R16G16B16A16_UNORM, 8),
            (vk::Format::R16G16B16A16_SNORM, 8),
            (vk::Format::R16G16B16A16_UINT, 8),
            (vk::Format::R16G16B16A16_SINT, 8),
            (vk::Format::R32G32_SFLOAT, 8),
            (vk::Format::R32G32_UINT, 8),
            (vk::Format::R32G32_SINT, 8),
            (vk::Format::R32G32B32A32_SFLOAT, 16),
            (vk::Format::R32G32B32A32_UINT, 16),
            (vk::Format::R32G32B32A32_SINT, 16),
        ] {
            assert_eq!(
                validate_storage_image_format_compat(StorageImageFormat::Unknown, vk_fmt),
                Ok(expected_bpp),
                "Unknown + {vk_fmt:?}"
            );
        }
        assert_eq!(
            validate_storage_image_format_compat(
                StorageImageFormat::Rgba8,
                vk::Format::R8G8B8A8_SRGB
            ),
            Ok(4)
        );
        for (shader_fmt, vk_fmt) in [
            (StorageImageFormat::Unknown, vk::Format::D32_SFLOAT),
            (
                StorageImageFormat::Unknown,
                vk::Format::BC1_RGBA_UNORM_BLOCK,
            ),
            (StorageImageFormat::Unknown, vk::Format::B5G6R5_UNORM_PACK16),
            (StorageImageFormat::Rgba8, vk::Format::R32_SFLOAT),
            (StorageImageFormat::R32f, vk::Format::R8G8B8A8_UNORM),
            (StorageImageFormat::Rgba16f, vk::Format::R32G32B32A32_SFLOAT),
            (StorageImageFormat::Rgba32f, vk::Format::R16G16B16A16_SFLOAT),
            (StorageImageFormat::R32ui, vk::Format::R32_SINT),
            (StorageImageFormat::R32i, vk::Format::R32_UINT),
            (
                StorageImageFormat::Rgba32ui,
                vk::Format::R32G32B32A32_SFLOAT,
            ),
        ] {
            assert_eq!(
                validate_storage_image_format_compat(shader_fmt, vk_fmt),
                Err(GpuExecError::UnsupportedOp {
                    op: "kepler_compute_storage_image_format"
                })
            );
        }
    }

    #[test]
    fn w24a_compute_b3_block_linear_gob_padding_and_alias_footprint() {
        let mut bus = SparseBus::default();
        let bl_va = 0x4_0000u64;
        // Pre-fill full 512 B GOB with sentinel pattern 0xDE / 0xAD.
        let sentinel: Vec<u8> = (0..512)
            .map(|i| if i % 2 == 0 { 0xDE } else { 0xAD })
            .collect();
        bus.write_bytes(bl_va, &sentinel);

        let tic_w = make_pitch_rgba8_tic(bl_va, 2, 2, 32);
        let mut bl_tic = TicDescriptor::decode(tic_w).unwrap();
        bl_tic.header_version = TicHeaderVersion::BlockLinear;
        bl_tic.block_size_log2 = [0, 0, 0];

        // Footprint for 2x2 RGBA8 BlockLinear is full 512 B GOB (not 16 B).
        assert_eq!(compute_tic_guest_footprint(&bl_tic, 8, 2), Ok(512));

        // Pitch footprint uses pitch_bytes * height and rejects pitch_bytes < row_bytes.
        let mut pitch_tic = TicDescriptor::decode(tic_w).unwrap();
        pitch_tic.pitch_bytes = 64;
        assert_eq!(compute_tic_guest_footprint(&pitch_tic, 8, 2), Ok(128));
        pitch_tic.pitch_bytes = 8;
        assert_eq!(compute_tic_guest_footprint(&pitch_tic, 8, 2), Ok(16));
        pitch_tic.pitch_bytes = 4;
        assert_eq!(
            compute_tic_guest_footprint(&pitch_tic, 8, 2),
            Err(GpuExecError::InvalidSurface(
                "kepler_compute_storage_image_pitch"
            ))
        );

        // Block-linear writeback preserves sentinel bytes outside the 2x2 rect.
        let bl_wb = StorageImageWriteback {
            binding: 224,
            tic: bl_tic,
            guest_va: bl_tic.address,
            layer_stride: 512,
            slice_footprint: 512,
            width: 2,
            height: 2,
            depth: 1,
            array_layers: 1,
            bpp: 4,
            block_height_log2: 0,
            block_depth_log2: 0,
        };
        let px = [1u8, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16];
        write_storage_image_readback_to_bus(&bl_wb, &px, &mut bus).unwrap();
        let after = bus.read_bytes(bl_va, 512);
        assert_eq!(&after[0..8], &px[0..8]);
        // GOB padding byte at offset 500 is untouched by the 2x2 rect.
        assert_eq!(after[500], 0xDE);
        assert_eq!(after[501], 0xAD);

        // Alias inside the same 512 B GOB (offset +256) is caught because footprint is 512 B.
        let img_range = GpuVAddrRange::new(
            GpuVAddr::new(bl_va),
            ByteLen::new(compute_tic_guest_footprint(&bl_tic, 8, 2).unwrap()),
        )
        .unwrap();
        let ssbo_in_gob = GpuVAddrRange::new(GpuVAddr::new(bl_va + 256), ByteLen::new(16)).unwrap();
        assert!(
            reject_overlapping_writable_ssbos(&[(img_range, true), (ssbo_in_gob, false)], &bus)
                .is_err()
        );
    }

    #[test]
    fn w24a_compute_b4_cross_class_aliasing_and_feature_gates() {
        use viberden_shader::SsboBinding;

        // 1) validate_compute_shader_resources: robustBufferAccess2 & shared_mem_words gates.
        let mut resources = ResourceInfo::default();
        let mut caps = ShaderDeviceCaps {
            supports_robust_buffer_access2: false,
            ..ShaderDeviceCaps::default()
        };
        let limits = ComputeDeviceLimits {
            shared_memory_size: 1024,
            ..ComputeDeviceLimits::default()
        };
        // No SSBOs -> passes even without robustBufferAccess2.
        assert!(validate_compute_shader_resources(&resources, &caps, &limits).is_ok());

        resources.ssbos.push(SsboBinding {
            binding: 64,
            cbuf_binding: 0,
            cbuf_byte_offset: 0,
            writable: true,
            min_byte_range: 16,
            write_extent: viberden_shader::SsboWriteExtent::default(),
            array: None,
            size_follows: false,
        });
        assert_eq!(
            validate_compute_shader_resources(&resources, &caps, &limits),
            Err(GpuExecError::UnsupportedOp {
                op: "kepler_compute_ssbo_requires_robust_buffer_access2"
            })
        );
        caps.supports_robust_buffer_access2 = true;
        assert!(validate_compute_shader_resources(&resources, &caps, &limits).is_ok());

        // Exact boundary shared_mem_words * 4 == 1024 passes; 257 * 4 == 1028 fails.
        resources.shared_mem_words = 256;
        assert!(validate_compute_shader_resources(&resources, &caps, &limits).is_ok());
        resources.shared_mem_words = 257;
        assert_eq!(
            validate_compute_shader_resources(&resources, &caps, &limits),
            Err(GpuExecError::UnsupportedOp {
                op: "kepler_compute_shared_mem_exceeds_device_limit"
            })
        );
    }

    #[test]
    fn w24a_compute_b4_tex_gates_and_cross_class_aliasing() {
        let limits = ComputeDeviceLimits {
            shared_memory_size: 1024,
            ..ComputeDeviceLimits::default()
        };
        // Unnormalized texture coords & MirrorClampToEdge gate in fetch_compute_textures_2d.
        let mut bus = SparseBus::default();
        let img_va = 0x5_0000u64;
        bus.map_zero(img_va, 64);
        let mut unnorm_tic = make_pitch_rgba8_tic(img_va, 2, 2, 32);
        unnorm_tic[5] &= !(1 << 31); // normalized_coords = false
        let norm_tic = make_pitch_rgba8_tic(img_va, 2, 2, 32);
        for (slot, words) in [unnorm_tic, norm_tic].iter().enumerate() {
            let mut bytes = [0u8; 32];
            for (i, w) in words.iter().enumerate() {
                bytes[i * 4..(i + 1) * 4].copy_from_slice(&w.to_le_bytes());
            }
            bus.write_bytes(0x2_0000 + (slot as u64) * 32, &bytes);
        }
        // TSC with WrapMode::MirrorOnceClampToEdge (5) on U, V, and W respectively.
        for (slot, shift) in [(0u64, 0u32), (1, 3), (2, 6)] {
            let mut tsc = [0u32; 8];
            tsc[0] = 5 << shift;
            tsc[1] = 1 | (1 << 4) | (1 << 6); // Nearest
            let mut bytes = [0u8; 32];
            for (i, w) in tsc.iter().enumerate() {
                bytes[i * 4..(i + 1) * 4].copy_from_slice(&w.to_le_bytes());
            }
            bus.write_bytes(0x2_1000 + slot * 32, &bytes);
        }
        let mut qmd = sample_qmd([1, 1, 1], [1, 1, 1], 0);
        qmd.sampler_index = QmdSamplerIndex::Independently;
        let snap = KeplerComputeDispatchSnapshot {
            indirect_list_slot: None,
            launch_desc_address: GpuVAddr::new(0x1000),
            program_address: GpuVAddr::new(0x2000),
            qmd,
            tex_header_pool: ComputeDescriptorPool {
                address: GpuVAddr::new(0x2_0000),
                limit: 4,
            },
            tex_sampler_pool: ComputeDescriptorPool {
                address: GpuVAddr::new(0x2_1000),
                limit: 4,
            },
            local_memory_base: GpuVAddr::new(0),
            local_memory_window: 0,
            bindless_cb_slot: 0,
            is_ampere_shader: false,
        };
        let tex_b = Texture2dBinding {
            binding: 96,
            cbuf_binding: None,
            cbuf_byte_offset: 0,
            target: TexTarget::Color2D,
            query_only: false,
        };
        let cb_unnorm = vec![(ShaderStage::Compute, 0u32, 0u32.to_le_bytes().to_vec())];
        assert_eq!(
            fetch_compute_textures_2d(&[tex_b], &cb_unnorm, &snap, &limits, &mut bus).unwrap_err(),
            GpuExecError::UnsupportedOp {
                op: "kepler_compute_sampler_mirror_clamp_unsupported"
            },
            "unnormalized coordinates are supported, so only the sampler gate is left"
        );

        // MirrorClampToEdge on U, V, W all fail when sampler_mirror_clamp_to_edge == false,
        // and succeed when sampler_mirror_clamp_to_edge == true.
        let limits_with_mirror = ComputeDeviceLimits {
            sampler_mirror_clamp_to_edge: true,
            ..limits
        };
        for tsc_idx in 0u32..3 {
            let handle = 1u32 | (tsc_idx << 20); // TIC 1 (norm) + TSC tsc_idx (MirrorClampToEdge)
            let cb = vec![(ShaderStage::Compute, 0u32, handle.to_le_bytes().to_vec())];
            assert_eq!(
                fetch_compute_textures_2d(&[tex_b], &cb, &snap, &limits, &mut bus).unwrap_err(),
                GpuExecError::UnsupportedOp {
                    op: "kepler_compute_sampler_mirror_clamp_unsupported"
                }
            );
            assert!(
                fetch_compute_textures_2d(&[tex_b], &cb, &snap, &limits_with_mirror, &mut bus)
                    .is_ok()
            );
        }

        // 3) Cross-class aliasing: SampledTexture (RO) vs StorageImage (RW) and SSBO vs StorageImage.
        let (_, tex_ranges) = fetch_compute_textures_2d(
            &[tex_b],
            &[(ShaderStage::Compute, 0u32, 1u32.to_le_bytes().to_vec())],
            &snap,
            &limits_with_mirror,
            &mut bus,
        )
        .unwrap();
        let img_rw = StorageImageBinding {
            binding: 224,
            handle: viberden_shader::ir::StorageImageHandle {
                cbuf_binding: None,
                cbuf_byte_offset: 0,
            },
            dim: StorageImageDim::Dim2D,
            format: StorageImageFormat::Rgba8,
            readable: false,
            writable: true,
        };
        let (_, _, img_ranges) = fetch_compute_storage_images(
            &[img_rw],
            &[(ShaderStage::Compute, 0u32, 1u32.to_le_bytes().to_vec())],
            &snap,
            &mut bus,
        )
        .unwrap();
        let mut combined = tex_ranges.clone();
        combined.extend_from_slice(&img_ranges);
        assert!(reject_overlapping_writable_ssbos(&combined, &bus).is_err());

        // RO StorageImage + RO SampledTexture on the same memory is allowed.
        let readonly_img = StorageImageBinding {
            writable: false,
            readable: true,
            ..img_rw
        };
        let (_, _, img_ro_ranges) = fetch_compute_storage_images(
            &[readonly_img],
            &[(ShaderStage::Compute, 0u32, 1u32.to_le_bytes().to_vec())],
            &snap,
            &mut bus,
        )
        .unwrap();
        let mut ro_combined = tex_ranges;
        ro_combined.extend_from_slice(&img_ro_ranges);
        assert!(reject_overlapping_writable_ssbos(&ro_combined, &bus).is_ok());
    }

    #[test]
    fn w24a_compute_b1_r2_rejects_astc_compressed_tic() {
        let mut bus = SparseBus::default();
        let img_va = 0x6_0000u64;
        bus.map_zero(img_va, 512);
        // ASTC_2D_8X8 (0x44) BlockLinear (header_version=3) TIC with normalized_coords = true.
        let mut astc_w = make_pitch_rgba8_tic(img_va, 8, 8, 64);
        astc_w[0] = (astc_w[0] & !0x7F) | 0x44;
        astc_w[2] = (astc_w[2] & !(0x7 << 21)) | (3 << 21); // BlockLinear (3)
        astc_w[3] = 0; // block_size_log2 = [0, 0, 0]
        astc_w[4] = 7 | (1 << 23); // width - 1 = 7, Texture2D (1)
        astc_w[5] = 7 | (1 << 31); // height - 1 = 7, normalized_coords = true
        let mut tic_bytes = [0u8; 32];
        for (i, w) in astc_w.iter().enumerate() {
            tic_bytes[i * 4..(i + 1) * 4].copy_from_slice(&w.to_le_bytes());
        }
        bus.write_bytes(0x2_0000, &tic_bytes);
        let mut tsc_w = [0u32; 8];
        tsc_w[1] = 1 | (1 << 4) | (1 << 6); // Nearest
        let mut sampler_bytes = [0u8; 32];
        for (i, w) in tsc_w.iter().enumerate() {
            sampler_bytes[i * 4..(i + 1) * 4].copy_from_slice(&w.to_le_bytes());
        }
        bus.write_bytes(0x2_1000, &sampler_bytes);

        let snap = KeplerComputeDispatchSnapshot {
            indirect_list_slot: None,
            launch_desc_address: GpuVAddr::new(0x1000),
            program_address: GpuVAddr::new(0x2000),
            qmd: sample_qmd([1, 1, 1], [1, 1, 1], 0),
            tex_header_pool: ComputeDescriptorPool {
                address: GpuVAddr::new(0x2_0000),
                limit: 2,
            },
            tex_sampler_pool: ComputeDescriptorPool {
                address: GpuVAddr::new(0x2_1000),
                limit: 2,
            },
            local_memory_base: GpuVAddr::new(0),
            local_memory_window: 0,
            bindless_cb_slot: 0,
            is_ampere_shader: false,
        };
        let cb0 = vec![(ShaderStage::Compute, 0u32, vec![0u8; 16])];
        let img = StorageImageBinding {
            binding: 224,
            handle: viberden_shader::ir::StorageImageHandle {
                cbuf_binding: None,
                cbuf_byte_offset: 0,
            },
            dim: StorageImageDim::Dim2D,
            format: StorageImageFormat::Rgba8,
            readable: true,
            writable: true,
        };
        assert_eq!(
            fetch_compute_storage_images(&[img], &cb0, &snap, &mut bus).unwrap_err(),
            GpuExecError::UnsupportedOp {
                op: "kepler_compute_storage_image_format"
            }
        );
        let tex = Texture2dBinding {
            binding: 96,
            cbuf_binding: None,
            cbuf_byte_offset: 0,
            target: TexTarget::Color2D,
            query_only: false,
        };
        let limits = ComputeDeviceLimits::default();
        // Compressed sampled textures (ASTC -> RGBA8 decode) are now supported in compute;
        // storage images remain rejected above.
        let (reqs, _) = fetch_compute_textures_2d(&[tex], &cb0, &snap, &limits, &mut bus).unwrap();
        assert_eq!(reqs.len(), 1);
        assert_eq!(reqs[0].vk_format, vk::Format::R8G8B8A8_UNORM);
    }

    #[test]
    fn w24_delta1_b2_fetch_compute_textures_retargets_and_reads_samples() {
        let mut bus = SparseBus::default();
        let (header_va, sampler_va, tex_va) = (0x1_0000u64, 0x2_0000u64, 0x3_0000u64);
        bus.map_zero(tex_va, 64);
        let header_words = make_pitch_rgba8_tic(tex_va, 2, 2, 32);
        let mut header_bytes = [0u8; 32];
        for (i, w) in header_words.iter().enumerate() {
            header_bytes[i * 4..(i + 1) * 4].copy_from_slice(&w.to_le_bytes());
        }
        bus.write_bytes(header_va, &header_bytes);
        let mut sampler_words = [0u32; 8];
        sampler_words[1] = 1 | (1 << 4) | (1 << 6); // Nearest, mip=None
        let mut sampler_bytes = [0u8; 32];
        for (i, w) in sampler_words.iter().enumerate() {
            sampler_bytes[i * 4..(i + 1) * 4].copy_from_slice(&w.to_le_bytes());
        }
        bus.write_bytes(sampler_va, &sampler_bytes);
        let snap = KeplerComputeDispatchSnapshot {
            indirect_list_slot: None,
            launch_desc_address: GpuVAddr::new(0x1000),
            program_address: GpuVAddr::new(0x2000),
            qmd: sample_qmd([1, 1, 1], [1, 1, 1], 0),
            tex_header_pool: ComputeDescriptorPool {
                address: GpuVAddr::new(header_va),
                limit: 1,
            },
            tex_sampler_pool: ComputeDescriptorPool {
                address: GpuVAddr::new(sampler_va),
                limit: 1,
            },
            local_memory_base: GpuVAddr::new(0),
            local_memory_window: 0,
            bindless_cb_slot: 0,
            is_ampere_shader: false,
        };
        let cb0 = vec![(ShaderStage::Compute, 0u32, vec![0u8; 16])];
        let limits = ComputeDeviceLimits::default();

        // A shader that names the sample it reads gets the grid of the samples.
        let mut msaa_words = make_pitch_rgba8_tic(tex_va, 2, 1, 32);
        msaa_words[7] |= 2 << 8; // Msaa2x2
        let msaa_bytes: Vec<u8> = msaa_words.iter().flat_map(|w| w.to_le_bytes()).collect();
        bus.write_bytes(header_va, &msaa_bytes);
        for (shader, bound) in [
            (TexTarget::Color2DMs, TexTarget::Color2D),
            (TexTarget::ColorArray2DMs, TexTarget::ColorArray2D),
        ] {
            let tex = Texture2dBinding {
                binding: 96,
                cbuf_binding: None,
                cbuf_byte_offset: 0,
                target: shader,
                query_only: false,
            };
            let (reqs, _) =
                fetch_compute_textures_2d(&[tex], &cb0, &snap, &limits, &mut bus).unwrap();
            assert_eq!(
                (reqs[0].target, reqs[0].width, reqs[0].height),
                (bound, 4, 2)
            );
            assert_eq!(
                compute_tex_traits(&reqs).unwrap().sample_grid,
                SampleGrid([2, 2])
            );
        }
        bus.write_bytes(header_va, &header_bytes);

        // Color2D TIC viewed as ColorArray2D retargets cleanly to 1-layer ColorArray2D.
        let arr_tex = Texture2dBinding {
            binding: 96,
            cbuf_binding: None,
            cbuf_byte_offset: 0,
            target: TexTarget::ColorArray2D,
            query_only: false,
        };
        let (arr_reqs, _) = fetch_compute_textures_2d(&[arr_tex], &cb0, &snap, &limits, &mut bus)
            .expect("Color2D TIC -> ColorArray2D retarget must succeed");
        assert_eq!(arr_reqs[0].target, TexTarget::ColorArray2D);
        assert_eq!(arr_reqs[0].array_layers, 1);

        // Color2D TIC viewed as incompatible Color3D binds a null 3D texture (matching 3D sink).
        let tex_3d = Texture2dBinding {
            binding: 96,
            cbuf_binding: None,
            cbuf_byte_offset: 0,
            target: TexTarget::Color3D,
            query_only: false,
        };
        let (reqs_3d, _) = fetch_compute_textures_2d(&[tex_3d], &cb0, &snap, &limits, &mut bus)
            .expect("incompatible Color2D TIC -> Color3D falls back to null 3D texture");
        assert_eq!(reqs_3d[0].target, TexTarget::Color3D);
        assert_eq!(
            (reqs_3d[0].width, reqs_3d[0].height, reqs_3d[0].depth),
            (1, 1, 1)
        );

        // Control: shader declaring Color2D with a 2D TIC succeeds.
        let ok_tex = Texture2dBinding {
            binding: 96,
            cbuf_binding: None,
            cbuf_byte_offset: 0,
            target: TexTarget::Color2D,
            query_only: false,
        };
        let (reqs, _) = fetch_compute_textures_2d(&[ok_tex], &cb0, &snap, &limits, &mut bus)
            .expect("Color2D shader + 2D TIC control must succeed");
        assert_eq!(reqs.len(), 1);
    }

    #[test]
    fn rtx_w24_delta1_subgroup_vote_and_shfl() {
        // Live RX 9070 XT Wave64 compute dispatch (cta_thread_dim = [64, 1, 1]):
        // - Warp 0 (lanes 0..31): all P0 = (tid < 48) are true -> VOTE.ALL = true, ballot = 0xFFFF_FFFF,
        //   SHFL.IDX(tid, idx=5, mask=0x1F) = 5.
        // - Warp 1 (lanes 32..63): mixed P0 (32..47 true, 48..63 false) -> VOTE.ALL = false,
        //   ballot = 0x0000_FFFF, SHFL.IDX(tid, idx=5, mask=0x1F) = 37 (32 + 5).
        // Fails if subgroup_size is hardcoded to 32 on AMD Wave64 hardware!
        let mut bus = SparseBus::default();
        let (prog_va, cb_va, ssbo_va) = (0x0010_0000u64, 0x0020_0000u64, 0x0030_0000u64);
        let pred_pt: u64 = 7u64 << 16;
        let enc_s2r = |dst: u64, sr: u64| (0xF0C8u64 << 48) | (sr << 20) | pred_pt | dst;
        let enc_isetp_imm = |pt: u64, pf: u64, src_a: u64, cmp_op: u64, imm19: u64| {
            (0x3660u64 << 48)
                | ((cmp_op & 7) << 49)
                | (7u64 << 39)
                | ((imm19 & 0x7_FFFF) << 20)
                | pred_pt
                | (src_a << 8)
                | ((pt & 7) << 3)
                | (pf & 7)
        };
        let enc_vote_all = |dst: u64, pb: u64, pa: u64| {
            (0x50D8u64 << 48) | (pb << 45) | (pa << 39) | pred_pt | dst
        };
        let enc_shfl_idx = |dst: u64, src: u64, idx: u64, mask: u64| {
            (0xEF10u64 << 48)
                | (7u64 << 48)
                | (1u64 << 29)
                | ((mask & 0x1FFF) << 34)
                | (1u64 << 28)
                | ((idx & 0x1F) << 20)
                | pred_pt
                | (src << 8)
                | dst
        };
        let enc_sel = |dst: u64, a: u64, b: u64, p: u64| {
            (0x5CA0u64 << 48) | ((p & 7) << 39) | (b << 20) | pred_pt | (a << 8) | dst
        };
        let enc_stg_pred = |pred: u64, src: u8, addr: u8, off: i32| {
            (enc_stg_e_u32(src, addr, off) & !(0xFu64 << 16)) | ((pred & 7) << 16)
        };

        let code = pack_bundles(&[
            enc_s2r(0, 33),                // R0 = SR_TID.X (0..63)
            enc_isetp_imm(0, 7, 0, 1, 48), // P0 = (R0 < 48)
            enc_vote_all(4, 1, 0),         // P1 = VOTE.ALL(P0), R4 = ballot(P0)
            enc_shfl_idx(5, 0, 5, 0x1F),   // R5 = SHFL.IDX(R0, 5, 0x1F)
            enc_mov32i(6, 1),              // R6 = 1
            enc_mov32i(7, 0),              // R7 = 0
            enc_sel(8, 6, 7, 1),           // R8 = P1 ? 1 : 0
            enc_ldc64(2, 0, 0),            // R2..R3 = ssbo_va
            enc_isetp_imm(2, 7, 0, 2, 0),  // P2 = (R0 == 0)
            enc_stg_pred(2, 8, 2, 0),      // @P2 SSBO[0] = warp0_all (1)
            enc_stg_pred(2, 4, 2, 4),      // @P2 SSBO[1] = warp0_ballot (0xFFFF_FFFF)
            enc_stg_pred(2, 5, 2, 8),      // @P2 SSBO[2] = warp0_shfl (5)
            enc_isetp_imm(3, 7, 0, 2, 32), // P3 = (R0 == 32)
            enc_stg_pred(3, 8, 2, 12),     // @P3 SSBO[3] = warp1_all (0)
            enc_stg_pred(3, 4, 2, 16),     // @P3 SSBO[4] = warp1_ballot (0x0000_FFFF)
            enc_stg_pred(3, 5, 2, 20),     // @P3 SSBO[5] = warp1_shfl (37)
            enc_exit(),
        ]);
        bus.write_bytes(prog_va, &code);
        bus.map_zero(ssbo_va, 64);
        let mut cb_bytes = [0u8; 32];
        cb_bytes[0..8].copy_from_slice(&ssbo_va.to_le_bytes());
        bus.write_bytes(cb_va, &cb_bytes);

        let mut qmd = sample_qmd([1, 1, 1], [64, 1, 1], 0);
        qmd.constant_buffers[0] = QmdConstBuffer {
            address: GpuVAddr::new(cb_va),
            size: 32,
            valid: true,
        };
        let snap = KeplerComputeDispatchSnapshot {
            indirect_list_slot: None,
            launch_desc_address: GpuVAddr::new(0x1000),
            program_address: GpuVAddr::new(prog_va),
            qmd,
            tex_header_pool: ComputeDescriptorPool::default(),
            tex_sampler_pool: ComputeDescriptorPool::default(),
            local_memory_base: GpuVAddr::new(0),
            local_memory_window: 0,
            bindless_cb_slot: 0,
            is_ampere_shader: false,
        };
        let mut sink = VkKeplerComputeSink::new(VkKeplerComputeSinkConfig {
            validation: true,
            ..VkKeplerComputeSinkConfig::default()
        });
        let res = sink.dispatch(&snap, &mut bus);
        // A guest warp needs 32 invocations: a narrower host must refuse, not split the warp.
        let lim = &sink.compute_limits;
        if lim.min_subgroup_size < 32 {
            assert_eq!(
                res,
                Err(GpuExecError::UnsupportedOp {
                    op: "kepler_compute_subgroup_unsupported"
                })
            );
            assert_eq!(bus.read_bytes(ssbo_va, 24), vec![0u8; 24]);
            assert_eq!(sink.finish().unwrap().error_count, 0);
            return;
        }
        res.unwrap();
        let mut out_bytes = [0u8; 24];
        bus.read_gpu(GpuVAddr::new(ssbo_va), &mut out_bytes)
            .unwrap();
        let words: Vec<u32> = out_bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| u32::from_le_bytes(*c))
            .collect();
        assert_eq!(
            words,
            vec![1, 0xFFFF_FFFF, 5, 0, 0x0000_FFFF, 37],
            "warp 0 (0..31) and warp 1 (32..63) VOTE.ALL/ballot/SHFL.IDX must stay isolated"
        );
        let report = sink.finish().unwrap();
        assert_eq!(report.error_count, 0);
    }

    #[test]
    fn w26a1_compute_translation_cache_hits_and_key_isolation() {
        let mut sink = VkKeplerComputeSink::new(VkKeplerComputeSinkConfig::default());
        assert_eq!(sink.translation_cache_hits(), 0);
        assert_eq!(sink.translation_cache_misses(), 0);

        let code_a = pack_bundles(&[enc_mov32i(0, 1), enc_exit()]);
        let code_b = pack_bundles(&[enc_mov32i(0, 2), enc_exit()]);
        let qmd_1 = sample_qmd([1, 1, 1], [1, 1, 1], 0);
        let qmd_2 = sample_qmd([1, 1, 1], [2, 1, 1], 0);

        let t1 = sink
            .translate_compute_cached(&qmd_1, &code_a, ShaderIsa::Maxwell)
            .unwrap();
        assert_eq!(sink.translation_cache_misses(), 1);
        assert_eq!(sink.translation_cache_hits(), 0);

        // Identical code + QMD local_size hits cache.
        let t2 = sink
            .translate_compute_cached(&qmd_1, &code_a, ShaderIsa::Maxwell)
            .unwrap();
        assert_eq!(sink.translation_cache_misses(), 1);
        assert_eq!(sink.translation_cache_hits(), 1);
        assert_eq!(t1.spirv, t2.spirv);

        // Different local_size misses cache and patches new LocalSize.
        let t3 = sink
            .translate_compute_cached(&qmd_2, &code_a, ShaderIsa::Maxwell)
            .unwrap();
        assert_eq!(sink.translation_cache_misses(), 2);
        assert_eq!(sink.translation_cache_hits(), 1);
        assert_ne!(t1.spirv, t3.spirv);

        // Different code bytes miss cache.
        let _t4 = sink
            .translate_compute_cached(&qmd_1, &code_b, ShaderIsa::Maxwell)
            .unwrap();
        assert_eq!(sink.translation_cache_misses(), 3);
        assert_eq!(sink.translation_cache_hits(), 1);

        // [B5] Identical SASS with distinct shader_local_memory_low_size (16 vs 64) must miss
        // cache and produce distinct local_mem_words (4 vs 16).
        let mut qmd_lm16 = sample_qmd([1, 1, 1], [1, 1, 1], 0);
        qmd_lm16.shader_local_memory_low_size = 16;
        let mut qmd_lm64 = sample_qmd([1, 1, 1], [1, 1, 1], 0);
        qmd_lm64.shader_local_memory_low_size = 64;
        let ldl_u32 = (0xEF40u64 << 48) | (4u64 << 48) | PRED_PT | (255u64 << 8);
        let code_ldl = pack_bundles(&[ldl_u32, enc_exit()]);
        let lm16 = sink
            .translate_compute_cached(&qmd_lm16, &code_ldl, ShaderIsa::Maxwell)
            .unwrap();
        let lm64 = sink
            .translate_compute_cached(&qmd_lm64, &code_ldl, ShaderIsa::Maxwell)
            .unwrap();
        assert_eq!(sink.translation_cache_misses(), 5);
        assert_eq!(lm16.resources.local_mem_words, 4);
        assert_eq!(lm64.resources.local_mem_words, 16);

        // pack_compute_caps_bits encodes every capability flag and alignment/subgroup field distinctly.
        let base_caps = ShaderDeviceCaps {
            supports_robust_buffer_access2: false,
            supports_buffer_f32_atomic_add: false,
            supports_buffer_i64_atomics: false,
            supports_storage_image_read_without_format: false,
            supports_storage_image_write_without_format: false,
            min_storage_buffer_offset_align: 0,
            subgroup_size: 0,
            ..ShaderDeviceCaps::default()
        };
        assert_eq!(pack_compute_caps_bits(&base_caps), 0);
        let mut c0 = base_caps;
        c0.supports_robust_buffer_access2 = true;
        assert_eq!(pack_compute_caps_bits(&c0), 1 << 0);
        let mut c1 = base_caps;
        c1.supports_buffer_f32_atomic_add = true;
        assert_eq!(pack_compute_caps_bits(&c1), 1 << 1);
        let mut c2 = base_caps;
        c2.supports_buffer_i64_atomics = true;
        assert_eq!(pack_compute_caps_bits(&c2), 1 << 2);
        let mut c3 = base_caps;
        c3.supports_storage_image_read_without_format = true;
        assert_eq!(pack_compute_caps_bits(&c3), 1 << 3);
        let mut c4 = base_caps;
        c4.supports_storage_image_write_without_format = true;
        assert_eq!(pack_compute_caps_bits(&c4), 1 << 4);
        let mut c5 = base_caps;
        c5.min_storage_buffer_offset_align = 64;
        assert_eq!(pack_compute_caps_bits(&c5), 64u64 << 16);
        let mut c6 = base_caps;
        c6.subgroup_size = 32;
        assert_eq!(pack_compute_caps_bits(&c6), 32u64 << 40);

        // Cache bounds: filling past MAX_COMPUTE_TRANSLATE_CACHE_ENTRIES evicts LRU and stays bounded.
        for i in 0..=MAX_COMPUTE_TRANSLATE_CACHE_ENTRIES {
            let dim = u16::try_from(i + 1).unwrap();
            let qmd_i = sample_qmd([1, 1, 1], [dim, 1, 1], 0);
            let _ = sink
                .translate_compute_cached(&qmd_i, &code_a, ShaderIsa::Maxwell)
                .unwrap();
        }
        assert_eq!(
            sink.translation_cache.len(),
            MAX_COMPUTE_TRANSLATE_CACHE_ENTRIES
        );
    }

    #[test]
    fn w27e_compute_coalesce_overlapping_ssbos_and_span_bounds() {
        // Exact MAX_SSBO_BIND_RANGE boundary passes; +1 fails closed.
        assert_eq!(
            validate_coalesced_compute_ssbo_span(MAX_SSBO_BIND_RANGE).unwrap(),
            usize::try_from(MAX_SSBO_BIND_RANGE).unwrap()
        );
        assert_eq!(
            validate_coalesced_compute_ssbo_span(MAX_SSBO_BIND_RANGE + 1),
            Err(GpuExecError::UnsupportedOp {
                op: "maxwell3d_ssbo_overlapping_writable_alias",
            })
        );

        // VUID 00340 alignment guard rejects unaligned shared member offset.
        assert_eq!(
            validate_shared_ssbo_group_bounds(256, &[(ShaderStage::Compute, 0, 4, 64)], 16),
            Err(E::RecorderStateViolation("shared_ssbo_offset_unaligned"))
        );

        let mut bus = SparseBus::default();
        let base_va = 0x0040_0000u64;
        bus.map_zero(base_va, 512);
        bus.write_bytes(base_va, &[0xAA; 512]);
        let ro_va = 0x0050_0000u64;
        bus.map_zero(ro_va, 512);
        let adj_va = 0x0060_0000u64;
        bus.map_zero(adj_va, 512);

        // 1) Overlapping RW (binding 11 at +256) + RO (binding 10 at +0) + RW (binding 14 at +320)
        //    -> coalesced into 1 shared group, `readback_binding = 11` (first writable, NOT 14!).
        let mut acc = StageSsboAcc::default();
        acc.slices
            .push((ShaderStage::Compute, 11, vec![0xAA; 256].into()));
        acc.ranges.push((
            GpuVAddrRange::new(GpuVAddr::new(base_va + 256), ByteLen::new(256)).unwrap(),
            true,
        ));
        acc.writebacks.push(SsboWritebackEntry {
            binding: 11,
            guest_va: GpuVAddr::new(base_va + 260),
            sub_offset: 4,
            upload_logical: vec![0xAA; 252],
        });
        acc.slices
            .push((ShaderStage::Compute, 10, vec![0xAA; 320].into()));
        acc.ranges.push((
            GpuVAddrRange::new(GpuVAddr::new(base_va), ByteLen::new(320)).unwrap(),
            false,
        ));
        acc.slices
            .push((ShaderStage::Compute, 14, vec![0xAA; 192].into()));
        acc.ranges.push((
            GpuVAddrRange::new(GpuVAddr::new(base_va + 320), ByteLen::new(192)).unwrap(),
            true,
        ));
        acc.writebacks.push(SsboWritebackEntry {
            binding: 14,
            guest_va: GpuVAddr::new(base_va + 320),
            sub_offset: 0,
            upload_logical: vec![0xAA; 192],
        });
        // 2) Two overlapping RO-only SSBOs at `ro_va` -> NOT coalesced (stay individual).
        acc.slices
            .push((ShaderStage::Compute, 12, vec![0; 256].into()));
        acc.ranges.push((
            GpuVAddrRange::new(GpuVAddr::new(ro_va), ByteLen::new(256)).unwrap(),
            false,
        ));
        acc.slices
            .push((ShaderStage::Compute, 13, vec![0; 128].into()));
        acc.ranges.push((
            GpuVAddrRange::new(GpuVAddr::new(ro_va + 64), ByteLen::new(128)).unwrap(),
            false,
        ));
        // 3) Two adjacent non-overlapping writable SSBOs (`start == last.end`) -> NOT coalesced!
        acc.slices
            .push((ShaderStage::Compute, 15, vec![0; 256].into()));
        acc.ranges.push((
            GpuVAddrRange::new(GpuVAddr::new(adj_va), ByteLen::new(256)).unwrap(),
            true,
        ));
        acc.writebacks.push(SsboWritebackEntry {
            binding: 15,
            guest_va: GpuVAddr::new(adj_va),
            sub_offset: 0,
            upload_logical: vec![0; 256],
        });
        acc.slices
            .push((ShaderStage::Compute, 16, vec![0; 256].into()));
        acc.ranges.push((
            GpuVAddrRange::new(GpuVAddr::new(adj_va + 256), ByteLen::new(256)).unwrap(),
            true,
        ));
        acc.writebacks.push(SsboWritebackEntry {
            binding: 16,
            guest_va: GpuVAddr::new(adj_va + 256),
            sub_offset: 0,
            upload_logical: vec![0; 256],
        });

        let fetched = coalesce_overlapping_compute_ssbos(acc, &mut bus).unwrap();
        assert_eq!(fetched.shared_groups.len(), 1);
        let grp = &fetched.shared_groups[0];
        assert_eq!(grp.readback_binding, 11);
        assert!(grp.writable);
        assert_eq!(grp.bytes.len(), 512);
        assert_eq!(
            grp.members,
            vec![
                (ShaderStage::Compute, 10, 0, 320),
                (ShaderStage::Compute, 11, 256, 256),
                (ShaderStage::Compute, 14, 320, 192),
            ]
        );
        assert_eq!(fetched.writebacks.len(), 3);
        assert_eq!(fetched.writebacks[0].binding, 11);
        assert_eq!(fetched.writebacks[0].guest_va.get(), base_va + 260);
        assert_eq!(fetched.writebacks[0].sub_offset, 260);
        assert_eq!(fetched.writebacks[0].upload_logical.len(), 252);
        assert_eq!(fetched.ssbos.len(), 4);
        assert_eq!(fetched.ranges.len(), 5);
        assert!(reject_overlapping_writable_ssbos(&fetched.ranges, &bus).is_ok());
    }

    #[test]
    fn rtx_w27e_compute_ssbo_shared_backing_aliasing() {
        // Two overlapping writable SSBO bindings (A at base_va, B at base_va + 0x100) share a
        // single Vulkan backing buffer: writes through B are visible through A in the same
        // dispatch, both writebacks survive without clobbering, and 0 VL errors are reported.
        let mut bus = SparseBus::default();
        let (prog_va, cb_va, base_va) = (0x0010_0000u64, 0x0020_0000u64, 0x0030_0000u64);
        let code = pack_bundles(&[
            enc_ldc64(2, 0, 0),         // R2:R3 = base_va (SSBO A)
            enc_ldc64(4, 0, 8),         // R4:R5 = base_va + 0x100 (SSBO B)
            enc_mov32i(6, 0x1122_3344), // R6 = 0x1122_3344
            enc_stg_e_u32(6, 2, 0),     // A[0] = 0x1122_3344
            enc_mov32i(7, 0x5566_7788), // R7 = 0x5566_7788
            enc_stg_e_u32(7, 4, 0),     // B[0] = 0x5566_7788 (base_va + 0x100)
            enc_ldg_e_u32(8, 2, 0x100), // R8 = A[0x100] (reads B's write via shared backing!)
            enc_stg_e_u32(8, 2, 4),     // A[1] = R8 (0x5566_7788)
            enc_exit(),
        ]);
        bus.write_bytes(prog_va, &code);
        bus.map_zero(base_va, 4096);
        bus.write_bytes(base_va + 0x200, &0xCAFE_BABEu32.to_le_bytes());

        let mut cb_bytes = [0u8; 32];
        cb_bytes[0..8].copy_from_slice(&base_va.to_le_bytes());
        cb_bytes[8..16].copy_from_slice(&(base_va + 0x100).to_le_bytes());
        bus.write_bytes(cb_va, &cb_bytes);

        let mut qmd = sample_qmd([1, 1, 1], [1, 1, 1], 0);
        qmd.constant_buffers[0] = QmdConstBuffer {
            address: GpuVAddr::new(cb_va),
            size: 32,
            valid: true,
        };
        let snap = KeplerComputeDispatchSnapshot {
            indirect_list_slot: None,
            launch_desc_address: GpuVAddr::new(0x1000),
            program_address: GpuVAddr::new(prog_va),
            qmd,
            tex_header_pool: ComputeDescriptorPool::default(),
            tex_sampler_pool: ComputeDescriptorPool::default(),
            local_memory_base: GpuVAddr::new(0),
            local_memory_window: 0,
            bindless_cb_slot: 0,
            is_ampere_shader: false,
        };

        let mut sink = VkKeplerComputeSink::new(VkKeplerComputeSinkConfig {
            validation: true,
            ..VkKeplerComputeSinkConfig::default()
        });
        sink.dispatch(&snap, &mut bus).unwrap();
        assert_eq!(sink.ssbo_alias_rejects(), 0);
        assert_eq!(sink.pipelines_cached(), 1);
        assert_eq!(bus.read_bytes(base_va, 4), 0x1122_3344u32.to_le_bytes());
        assert_eq!(bus.read_bytes(base_va + 4, 4), 0x5566_7788u32.to_le_bytes());
        assert_eq!(
            bus.read_bytes(base_va + 0x100, 4),
            0x5566_7788u32.to_le_bytes()
        );
        // Untouched sentinel outside shader writes survived diff-based writeback.
        assert_eq!(
            bus.read_bytes(base_va + 0x200, 4),
            0xCAFE_BABEu32.to_le_bytes()
        );

        // Re-dispatching with swapped VA order must reuse the cached VkPipeline (sorted binding key).
        let mut swapped_cb = [0u8; 32];
        swapped_cb[0..8].copy_from_slice(&(base_va + 0x100).to_le_bytes());
        swapped_cb[8..16].copy_from_slice(&base_va.to_le_bytes());
        bus.write_bytes(cb_va, &swapped_cb);
        sink.dispatch(&snap, &mut bus).unwrap();
        assert_eq!(sink.pipelines_cached(), 1);
        assert_eq!(sink.finish().unwrap().error_count, 0);
    }

    #[test]
    fn a_compute_shader_on_disk_is_that_of_its_launch() {
        let folder = std::env::temp_dir().join(format!("viberden-compute-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&folder);
        let path = folder.join("shaders.cache");
        let code = pack_bundles(&[enc_exit()]);
        let first = sample_qmd([1, 1, 1], [8, 8, 1], 0);
        let mut more_local = first;
        more_local.shader_local_memory_low_size += 64;
        let mut more_crs = first;
        more_crs.shader_local_memory_crs_size += 64;
        let more_shared = sample_qmd([1, 1, 1], [8, 8, 1], 256);
        let other_groups = sample_qmd([1, 1, 1], [4, 8, 1], 0);
        let config = |qmd| build_compute_translate_config(&TranslateConfig::default(), qmd);
        let run = |disk: &ShaderDiskCache, qmd| {
            translate_compute(Some(disk), &code, qmd, &config(qmd)).unwrap()
        };
        let made = {
            let disk = ShaderDiskCache::open(&path).unwrap();
            run(&disk, &first)
        };
        let disk = ShaderDiskCache::open(&path).unwrap();
        assert_eq!(run(&disk, &first), made);
        assert_eq!(disk.stats().loaded, 1);
        for other in [&more_local, &more_crs, &more_shared, &other_groups] {
            run(&disk, other);
            assert_eq!(disk.stats().loaded, 1, "{other:?}");
        }
        // The number of groups is not part of the shader.
        run(&disk, &sample_qmd([9, 9, 9], [8, 8, 1], 0));
        assert_eq!(disk.stats().loaded, 2);
    }

    #[test]
    fn compute_translate_config_sets_local_size_from_qmd() {
        const OP_EXECUTION_MODE: u32 = 16;
        const EXEC_MODE_LOCAL_SIZE: u32 = 17;
        let base = TranslateConfig::default();
        let qmd = sample_qmd([1, 1, 1], [8, 4, 2], 0);
        let cfg = build_compute_translate_config(&base, &qmd);
        assert_eq!(cfg.compute_local_size, [8, 4, 2]);

        let qmd_zero = sample_qmd([1, 1, 1], [0, 3, 0], 0);
        let cfg_clamped = build_compute_translate_config(&base, &qmd_zero);
        assert_eq!(cfg_clamped.compute_local_size, [1, 3, 1]);

        let code = pack_bundles(&[enc_mov32i(0, 1), enc_exit()]);
        let mut sink = VkKeplerComputeSink::new(VkKeplerComputeSinkConfig::default());
        let tr = sink
            .translate_compute_cached(&qmd, &code, ShaderIsa::Maxwell)
            .unwrap();
        let mut found_local_size = None;
        let mut idx = 5usize;
        while let Some(&head) = tr.spirv.get(idx) {
            let wc = usize::try_from(head >> 16).unwrap();
            let op = head & 0xFFFF;
            assert!(wc > 0);
            if op == OP_EXECUTION_MODE
                && wc == 6
                && tr.spirv.get(idx.saturating_add(2)).copied() == Some(EXEC_MODE_LOCAL_SIZE)
            {
                found_local_size = Some([
                    tr.spirv[idx.saturating_add(3)],
                    tr.spirv[idx.saturating_add(4)],
                    tr.spirv[idx.saturating_add(5)],
                ]);
                break;
            }
            idx = idx.saturating_add(wc);
        }
        assert_eq!(found_local_size, Some([8, 4, 2]));
    }

    #[test]
    fn compute_translate_config_sizes_shared_memory_from_qmd() {
        let base = TranslateConfig::default();
        let qmd = sample_qmd([1, 1, 1], [64, 1, 1], 0x2A00);
        assert_eq!(
            build_compute_translate_config(&base, &qmd).compute_shared_memory_bytes,
            0x2A00
        );

        // STS [R0], R2: the register-indexed offset is invisible to the static scan, so only the
        // QMD size can make the array span the bytes the launch allocated.
        let sts_r0 = (0xEF58u64 << 48) | (4u64 << 48) | (7u64 << 16) | 2;
        let code = pack_bundles(&[enc_mov32i(2, 1), sts_r0, enc_exit()]);
        let mut sink = VkKeplerComputeSink::new(VkKeplerComputeSinkConfig::default());
        let tr = sink
            .translate_compute_cached(&qmd, &code, ShaderIsa::Maxwell)
            .unwrap();
        assert_eq!(tr.resources.shared_mem_words, 0x2A00 / 4);
    }

    #[test]
    fn switch2_ampere_compute_dispatch_ssbo_writeback() {
        use viberden_shader::frontend::ampere::pack_instructions;

        const fn pt_w0(op12: u32, dst: u8, src0: u8) -> u32 {
            (op12 & 0xFFF) | (7 << 12) | ((dst as u32) << 16) | ((src0 as u32) << 24)
        }
        const fn enc_uldc64(udst: u8, bank: u8, byte_off: u16) -> [u32; 4] {
            let w1 = ((byte_off as u32) << 6) | ((bank as u32 & 0x1F) << 22);
            let w2 = 5u32 << 9; // width = B64
            [pt_w0(0xAB9, udst & 0x3F, 63), w1, w2, 0]
        }
        const fn enc_ampere_mov32i(dst: u8, imm: u32) -> [u32; 4] {
            [pt_w0(0x802, dst, 0), imm, 0xF << 8, 0]
        }
        const fn enc_stg_uniform_b32(
            idx_reg: u8,
            data_reg: u8,
            base_ur: u8,
            off24: i32,
        ) -> [u32; 4] {
            let off = off24.cast_unsigned() & 0xFF_FFFF;
            let w1 = (data_reg as u32) | (off << 8);
            let w2 = (base_ur as u32 & 0x3F) | (1 << 8) | (4 << 9) | (1 << 27);
            [pt_w0(0x986, 0, idx_reg), w1, w2, 0]
        }
        const fn enc_ampere_exit() -> [u32; 4] {
            [pt_w0(0x94D, 0, 0), 0, 7 << 23, 0]
        }

        // Ampere SM86 compute shader:
        //   ULDC.64 UR0:UR1, c[0][0x00]  (64-bit SSBO pointer)
        //   MOV32I  R4, 0xCAFE_BABE
        //   STG.E   [UR0 + RZ + 0], R4
        //   EXIT
        let code = pack_instructions(&[
            enc_uldc64(0, 0, 0x00),
            enc_ampere_mov32i(4, 0xCAFE_BABE),
            enc_stg_uniform_b32(255, 4, 0, 0),
            enc_ampere_exit(),
        ]);

        let prog_va = 0x10_0000u64;
        let cb0_va = 0x20_0000u64;
        let ssbo_va = 0x30_0000u64;

        let mut bus = SparseBus::default();
        bus.write_bytes(prog_va, &code);
        bus.map_zero(cb0_va, 64);
        bus.write_bytes(cb0_va, &ssbo_va.to_le_bytes());
        bus.map_zero(ssbo_va, 64);

        let mut qmd = sample_qmd([1, 1, 1], [1, 1, 1], 0);
        qmd.version = QmdVersion::V3_0;
        qmd.qmd_major_version = 3;
        qmd.qmd_version = 0;
        qmd.constant_buffers[0] = QmdConstBuffer {
            valid: true,
            address: GpuVAddr::new(cb0_va),
            size: 64,
        };

        let snap = KeplerComputeDispatchSnapshot {
            indirect_list_slot: None,
            launch_desc_address: GpuVAddr::new(0x05_0000),
            qmd,
            program_address: GpuVAddr::new(prog_va),
            tex_header_pool: ComputeDescriptorPool::default(),
            tex_sampler_pool: ComputeDescriptorPool::default(),
            local_memory_base: GpuVAddr::ZERO,
            local_memory_window: 0,
            bindless_cb_slot: 0,
            is_ampere_shader: true,
        };

        let mut sink = VkKeplerComputeSink::new(VkKeplerComputeSinkConfig {
            validation: true,
            ..VkKeplerComputeSinkConfig::default()
        });
        sink.dispatch(&snap, &mut bus).unwrap();

        assert_eq!(bus.read_bytes(ssbo_va, 4), 0xCAFE_BABEu32.to_le_bytes());
        assert_eq!(bus.read_bytes(ssbo_va + 4, 4), 0u32.to_le_bytes());

        let report = sink.finish().unwrap();
        assert_eq!(report.error_count, 0, "{:?}", report.messages);
        assert_eq!(report.warning_count, 0, "{:?}", report.messages);
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "exercises multi-mip, layered, 3D, depth compute TIC views, storage mip writeback, and diagnostics"
    )]
    fn probe25_compute_tic_views_mips_layers_depth_and_storage_mip_writeback() {
        let mut bus = SparseBus::default();
        let header_va = 0x2_0000u64;
        let sampler_va = 0x2_1000u64;
        let tex_va = 0x10_0000u64;
        bus.map_zero(tex_va, 0x1_0000);

        let write_tic = |bus: &mut SparseBus, slot: u32, words: [u32; 8]| {
            let mut raw = [0u8; 32];
            for (i, w) in words.iter().enumerate() {
                raw[i * 4..(i + 1) * 4].copy_from_slice(&w.to_le_bytes());
            }
            bus.write_bytes(header_va + u64::from(slot) * 32, &raw);
        };
        let mut tsc_w = [0u32; 8];
        tsc_w[1] = 1 | (1 << 4) | (1 << 6); // Nearest, mip=None
        let mut tsc_bytes = [0u8; 32];
        for (i, w) in tsc_w.iter().enumerate() {
            tsc_bytes[i * 4..(i + 1) * 4].copy_from_slice(&w.to_le_bytes());
        }
        for slot in 0u64..4 {
            bus.write_bytes(sampler_va + slot * 32, &tsc_bytes);
        }

        let make_bl_tic = |va: u64,
                           fmt_raw: u32,
                           comp: u32,
                           w: u32,
                           h: u32,
                           d: u32,
                           tex_type: u32,
                           max_mip: u32,
                           min_mip: u32,
                           base_layer: u32|
         -> [u32; 8] {
            let mut words = [0u32; 8];
            words[0] = (fmt_raw & 0x7F)
                | (comp << 7)
                | (comp << 10)
                | (comp << 13)
                | (comp << 16)
                | (2 << 19)
                | (3 << 22)
                | (4 << 25)
                | (5 << 28);
            words[1] = u32::try_from(va & 0xFFFF_FFFF).unwrap();
            words[2] = ((va >> 32) as u32 & 0xFFFF)
                | (((base_layer >> 3) & 0x1F) << 16)
                | (3 << 21) // BlockLinear (3)
                | (((base_layer >> 8) & 0x7) << 29);
            words[3] = (max_mip & 0xF) << 28;
            words[4] = (w - 1) | ((base_layer & 0x7) << 16) | ((tex_type & 0xF) << 23);
            words[5] = (h - 1) | ((d - 1) << 16) | (1 << 31); // normalized_coords = true
            words[7] = (min_mip & 0xF) | ((max_mip & 0xF) << 4);
            words
        };

        // Slot 0: 4x4 RGBA8 BlockLinear 2D (tex_type=1) with 3 mips (0..=2), view res_min_mip=1..=2.
        let tic0 = make_bl_tic(tex_va, 0x08, 2, 4, 4, 1, 1, 2, 1, 0);
        write_tic(&mut bus, 0, tic0);

        // Slot 1: 4x4x2 RGBA8 BlockLinear 2DArray (tex_type=5), 2 mips, res_min_mip=1, base_layer=1.
        let tic1 = make_bl_tic(tex_va, 0x08, 2, 4, 4, 2, 5, 1, 1, 1);
        write_tic(&mut bus, 1, tic1);

        // Slot 2: 4x4x2 RGBA8 BlockLinear 3D (tex_type=2), 1 mip.
        let tic2 = make_bl_tic(tex_va, 0x08, 2, 4, 4, 2, 2, 0, 0, 0);
        write_tic(&mut bus, 2, tic2);

        // Slot 3: 4x4 Z32 (0x2F, Float=7) BlockLinear Depth 2D (tex_type=1).
        let tic3 = make_bl_tic(tex_va, 0x2F, 7, 4, 4, 1, 1, 0, 0, 0);
        write_tic(&mut bus, 3, tic3);

        let snap = KeplerComputeDispatchSnapshot {
            indirect_list_slot: None,
            launch_desc_address: GpuVAddr::new(0x1000),
            program_address: GpuVAddr::new(0x2000),
            qmd: sample_qmd([1, 1, 1], [1, 1, 1], 0),
            tex_header_pool: ComputeDescriptorPool {
                address: GpuVAddr::new(header_va),
                limit: 8,
            },
            tex_sampler_pool: ComputeDescriptorPool {
                address: GpuVAddr::new(sampler_va),
                limit: 8,
            },
            local_memory_base: GpuVAddr::ZERO,
            local_memory_window: 0,
            bindless_cb_slot: 0,
            is_ampere_shader: false,
        };
        let limits = ComputeDeviceLimits::default();
        let mut cb_bytes = Vec::new();
        for slot in 0u32..4 {
            cb_bytes.extend_from_slice(&slot.to_le_bytes());
        }
        let cbufs = vec![(ShaderStage::Compute, 0u32, cb_bytes)];
        let bindings = [
            Texture2dBinding {
                binding: 96,
                cbuf_binding: None,
                cbuf_byte_offset: 0,
                target: TexTarget::Color2D,
                query_only: false,
            },
            Texture2dBinding {
                binding: 97,
                cbuf_binding: None,
                cbuf_byte_offset: 4,
                target: TexTarget::ColorArray2D,
                query_only: false,
            },
            Texture2dBinding {
                binding: 98,
                cbuf_binding: None,
                cbuf_byte_offset: 8,
                target: TexTarget::Color3D,
                query_only: false,
            },
            Texture2dBinding {
                binding: 99,
                cbuf_binding: None,
                cbuf_byte_offset: 12,
                target: TexTarget::Color2D,
                query_only: false,
            },
        ];
        let mut diag: Option<String> = None;
        let (reqs, ranges) = fetch_compute_textures_2d_with_counter(
            &bindings,
            &cbufs,
            &snap,
            &limits,
            &mut bus,
            None,
            Some(&mut diag),
        )
        .unwrap();
        assert!(diag.is_none());
        assert_eq!(reqs.len(), 4);
        // Slot 0 (1 layer) + slot 1 (2 array layers, 1 exact range per layer) + slot 2 (3D) + slot 3 (2D).
        assert_eq!(ranges.len(), 5);
        // Slot 0: mip 1..=2 of 4x4 => view 2x2 with 2 mips.
        assert_eq!(
            (reqs[0].width, reqs[0].height, reqs[0].mip_levels),
            (2, 2, 2)
        );
        // Slot 1: mip 1 of 4x4x2 array => view 2x2, 2 array layers.
        assert_eq!(
            (
                reqs[1].target,
                reqs[1].width,
                reqs[1].height,
                reqs[1].array_layers
            ),
            (TexTarget::ColorArray2D, 2, 2, 2)
        );
        // Slot 2: 4x4x2 3D texture.
        assert_eq!(
            (reqs[2].target, reqs[2].width, reqs[2].height, reqs[2].depth),
            (TexTarget::Color3D, 4, 4, 2)
        );
        // Slot 3: Z32 depth texture with DEPTH aspect.
        assert_eq!(reqs[3].vk_format, vk::Format::D32_SFLOAT);
        assert_eq!(reqs[3].aspect, vk::ImageAspectFlags::DEPTH);

        // Storage image at res_min_mip=1 (slot 0) reads and writes back ONLY mip 1 (not mip 0!).
        bus.write_bytes(tex_va, &[0xAAu8; 512]); // sentinel in mip 0
        let img_mip1 = StorageImageBinding {
            binding: 224,
            handle: viberden_shader::ir::StorageImageHandle {
                cbuf_binding: None,
                cbuf_byte_offset: 0,
            },
            dim: StorageImageDim::Dim2D,
            format: StorageImageFormat::Rgba8,
            readable: true,
            writable: true,
        };
        let (img_reqs, img_wbs, _) = fetch_compute_storage_images_diag(
            &[img_mip1],
            &cbufs,
            &snap,
            true,
            &mut bus,
            Some(&mut diag),
        )
        .unwrap();
        assert_eq!((img_reqs[0].width, img_reqs[0].height), (2, 2));
        assert_eq!(img_reqs[0].pixels.len(), 16);
        assert!(
            img_wbs[0].guest_va.get() > tex_va,
            "mip 1 VA must be past mip 0"
        );
        let new_mip1_px = [
            0x11u8, 0x22, 0x33, 0x44, 0x55, 0x66, 0x77, 0x88, 1, 2, 3, 4, 5, 6, 7, 8,
        ];
        write_storage_image_readback_to_bus_with_gob_swap(
            &img_wbs[0],
            &new_mip1_px,
            false,
            &mut bus,
        )
        .unwrap();
        // Mip 0 sentinel untouched!
        assert_eq!(bus.read_bytes(tex_va, 8), [0xAAu8; 8]);
        // Re-fetching slot 0 storage image reads back the exact written mip 1 pixels!
        let (re_reqs, _, _) =
            fetch_compute_storage_images_diag(&[img_mip1], &cbufs, &snap, true, &mut bus, None)
                .unwrap();
        assert_eq!(re_reqs[0].pixels, new_mip1_px);

        // DEPTH TIC bound as a storage image (slot 3) fails closed with diagnostic detail in `diag`.
        let bad_depth_img = StorageImageBinding {
            binding: 225,
            handle: viberden_shader::ir::StorageImageHandle {
                cbuf_binding: None,
                cbuf_byte_offset: 12,
            },
            dim: StorageImageDim::Dim2D,
            format: StorageImageFormat::R32f,
            readable: true,
            writable: false,
        };
        let err = fetch_compute_storage_images_diag(
            &[bad_depth_img],
            &cbufs,
            &snap,
            true,
            &mut bus,
            Some(&mut diag),
        )
        .unwrap_err();
        assert_eq!(
            err,
            GpuExecError::UnsupportedOp {
                op: "kepler_compute_unsupported_tic_view"
            }
        );
        let msg = diag.expect("diagnostic must be populated on TIC view rejection");
        assert!(msg.contains("aspect=DEPTH"), "unexpected diag: {msg}");
        assert!(msg.contains("format=0x2f"), "unexpected diag: {msg}");
    }

    #[test]
    fn null_ssbo_pointer_stays_bound_and_keeps_following_ssbos_aligned() {
        // FE: a NULL SSBO pointer ahead of a real one used to drop out of the coalesced set (its
        // dummy slice had no range), so the pipeline layout missed its binding (NVIDIA crashed in
        // vkCreateComputePipelines) and later slices were paired with the wrong ranges.
        let mut bus = SparseBus::default();
        let real_va = 0x0070_0000u64;
        bus.map_zero(real_va, 64);
        bus.write_bytes(real_va, &[0x5A; 64]);
        let mut cbuf = vec![0u8; 16];
        cbuf[8..16].copy_from_slice(&real_va.to_le_bytes()); // slot 0 = NULL, slot 1 = real
        let cbufs = vec![(ShaderStage::Compute, 0u32, cbuf)];
        let ssbos = [
            viberden_shader::SsboBinding {
                binding: 1312,
                cbuf_binding: 0,
                cbuf_byte_offset: 0,
                writable: false,
                min_byte_range: 16,
                write_extent: viberden_shader::SsboWriteExtent::default(),
                array: None,
                size_follows: false,
            },
            viberden_shader::SsboBinding {
                binding: 1313,
                cbuf_binding: 0,
                cbuf_byte_offset: 8,
                writable: true,
                min_byte_range: 16,
                write_extent: viberden_shader::SsboWriteExtent::default(),
                array: None,
                size_follows: false,
            },
        ];
        let mut acc = StageSsboAcc::default();
        fetch_stage_ssbos(ShaderStage::Compute, &ssbos, &cbufs, 16, &mut bus, &mut acc).unwrap();
        assert_eq!(acc.slices.len(), acc.ranges.len());
        let fetched = coalesce_overlapping_compute_ssbos(acc, &mut bus).unwrap();
        let null = fetched.ssbos.iter().find(|(b, _, _)| *b == 1312).unwrap();
        assert!(!null.2 && null.1.iter().all(|&x| x == 0));
        let real = fetched.ssbos.iter().find(|(b, _, _)| *b == 1313).unwrap();
        assert_eq!(real.1.get(..16), Some(&[0x5A; 16][..]));
        assert!(fetched.writebacks.iter().all(|wb| wb.binding == 1313));
    }

    #[test]
    fn probe25_compute_greedy_ssbo_tail_trim_and_failed_shader_dump() {
        let mut bus = SparseBus::default();
        let mk_range =
            |va: u64, len: u64| GpuVAddrRange::new(GpuVAddr::new(va), ByteLen::new(len)).unwrap();
        // Two SSBOs 12 MiB apart, each greedily probed to 16 MiB (combined span 28 MiB > 16 MiB),
        // with min_byte_range = 64 bytes each.
        let va0 = 0x1000_0000u64;
        let va1 = va0 + 12 * 1024 * 1024;
        let acc = StageSsboAcc {
            keep_writes_on_gpu: false,
            dirty_spans: Vec::new(),
            null_slices: Vec::new(),
            slices: vec![
                (ShaderStage::Compute, 32, vec![0u8; 16 * 1024 * 1024].into()),
                (ShaderStage::Compute, 33, vec![0u8; 16 * 1024 * 1024].into()),
            ],
            writebacks: vec![
                SsboWritebackEntry {
                    binding: 32,
                    guest_va: GpuVAddr::new(va0),
                    sub_offset: 0,
                    upload_logical: vec![0u8; 16 * 1024 * 1024],
                },
                SsboWritebackEntry {
                    binding: 33,
                    guest_va: GpuVAddr::new(va1),
                    sub_offset: 0,
                    upload_logical: vec![0u8; 16 * 1024 * 1024],
                },
            ],
            ranges: vec![
                (mk_range(va0, 16 * 1024 * 1024), true),
                (mk_range(va1, 16 * 1024 * 1024), true),
            ],
            min_ends: vec![va0 + 64, va1 + 64],
            any_cap_hit: true,
            probed_bytes: 32 * 1024 * 1024,
        };
        let mut diag = None;
        let mut fetched =
            coalesce_overlapping_compute_ssbos_diag(acc, &mut bus, Some(&mut diag)).unwrap();
        assert!(diag.is_none());
        assert_eq!(fetched.shared_groups.len(), 0);
        assert_eq!(fetched.ssbos.len(), 2);
        // SSBO 0 trimmed to 12 MiB (stopping cleanly at va1); SSBO 1 stays 16 MiB.
        assert_eq!(fetched.ranges[0].0.len().get(), 12 * 1024 * 1024);
        assert_eq!(fetched.ssbos[0].1.len(), 12 * 1024 * 1024);
        assert_eq!(fetched.ranges[1].0.len().get(), 16 * 1024 * 1024);

        // Trim greedy SSBO 1 tail against an adjacent storage image at va1 + 0x1000 (>= min_end).
        let img_range = (mk_range(va1 + 0x1000, 0x200), true);
        trim_greedy_compute_ssbos_against_non_ssbos(&mut fetched, &[img_range]);
        assert_eq!(fetched.ranges[1].0.len().get(), 0x1000);
        assert_eq!(fetched.ssbos[1].1.len(), 0x1000);
        let mut all = fetched.ranges.clone();
        all.push(img_range);
        assert!(reject_overlapping_writable_ssbos_diag(&all, &bus, Some(&mut diag)).is_ok());

        // Genuine overlap inside min_end (va1 + 16 < va1 + 64) is NOT trimmed and still fails closed.
        let bad_img_range = (mk_range(va1 + 16, 0x200), false);
        trim_greedy_compute_ssbos_against_non_ssbos(&mut fetched, &[bad_img_range]);
        let mut bad_all = fetched.ranges.clone();
        bad_all.push(bad_img_range);
        assert_eq!(
            reject_overlapping_writable_ssbos_diag(&bad_all, &bus, Some(&mut diag)),
            Err(GpuExecError::UnsupportedOp {
                op: "maxwell3d_ssbo_overlapping_writable_alias"
            })
        );
        assert!(
            diag.as_deref()
                .is_some_and(|m| m.contains("maxwell3d_ssbo_overlapping_writable_alias"))
        );

        // Failed compute shader dump writes `cs_<hash>.bin` and `cs_<hash>.err.txt`.
        let dump_dir =
            std::env::temp_dir().join(format!("viberden_probe25_cs_dump_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dump_dir);
        let mut sink = VkKeplerComputeSink::new(VkKeplerComputeSinkConfig {
            validation: false,
            ..VkKeplerComputeSinkConfig::default()
        });
        sink.set_failed_shader_dump_dir(Some(dump_dir.clone()));
        let bad_code = [0xAAu8; 7]; // truncated non-16-byte-aligned Ampere shader stream -> guaranteed error
        let qmd = sample_qmd([1, 1, 1], [1, 1, 1], 0);
        let res = sink.translate_compute_cached(&qmd, &bad_code, ShaderIsa::Ampere);
        assert_eq!(
            res.unwrap_err(),
            GpuExecError::InvalidSurface("kepler_compute_shader_translate_failed")
        );
        assert_eq!(sink.failed_shader_dump_errors(), 0);
        let stem = format!("cs_{:016x}", fnv1a64(&bad_code));
        assert_eq!(
            std::fs::read(dump_dir.join(format!("{stem}.bin"))).unwrap(),
            bad_code
        );
        let err_txt = std::fs::read_to_string(dump_dir.join(format!("{stem}.err.txt"))).unwrap();
        assert!(err_txt.contains("stage=cs"), "err_txt={err_txt}");
        assert!(err_txt.contains("isa=Ampere"), "err_txt={err_txt}");
        let _ = std::fs::remove_dir_all(&dump_dir);
    }

    #[test]
    fn compute_pipeline_create_failure_returns_and_dumps_rejected_spirv() {
        // A module that reaches pipeline creation but is rejected there must come back from the
        // worker with its SPIR-V, and the sink dumps `.bin` + `.spv` + `.err.txt` for it.
        let dump_dir = std::env::temp_dir().join(format!(
            "viberden_cs_pipeline_reject_dump_{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dump_dir);
        let mut sink = VkKeplerComputeSink::new(VkKeplerComputeSinkConfig {
            validation: false,
            ..VkKeplerComputeSinkConfig::default()
        });
        sink.set_failed_shader_dump_dir(Some(dump_dir.clone()));
        let bad_spirv = vec![0xDEAD_BEEFu32, 1, 2, 3, 4]; // invalid magic -> pipeline creation fails
        let req = Box::new(WorkerDispatchReq {
            spirv: bad_spirv.clone(),
            grid: [1, 1, 1],
            ubos: Vec::new(),
            ssbos: Vec::new(),
            shared_ssbos: Vec::new(),
            storage_images: Vec::new(),
            sampled_textures: Vec::new(),
        });
        let (reply_tx, reply_rx) = mpsc::sync_channel(1);
        sink.ensure_worker()
            .unwrap()
            .send(ComputeWorkerMsg::Dispatch {
                req,
                reply: reply_tx,
            })
            .unwrap();
        let Err(failure) = reply_rx.recv().unwrap() else {
            panic!("invalid SPIR-V must fail pipeline creation");
        };
        assert_eq!(
            failure.rejected_spirv.as_deref(),
            Some(bad_spirv.as_slice())
        );

        let code = [0x11u8; 16];
        sink.dump_rejected_compute_pipeline(&code, &bad_spirv, &failure.err.to_string())
            .unwrap();
        let stem = format!("cs_{:016x}", fnv1a64(&code));
        assert_eq!(
            std::fs::read(dump_dir.join(format!("{stem}.bin"))).unwrap(),
            code
        );
        let spv = std::fs::read(dump_dir.join(format!("{stem}.spv"))).unwrap();
        assert_eq!(spv.len(), 20);
        assert_eq!(&spv[..4], &0xDEAD_BEEFu32.to_le_bytes());
        let err_txt = std::fs::read_to_string(dump_dir.join(format!("{stem}.err.txt"))).unwrap();
        assert!(
            err_txt.contains("tag=vkCreateComputePipelines"),
            "err_txt={err_txt}"
        );
        assert!(err_txt.contains("invalid magic"), "err_txt={err_txt}");
        let _ = std::fs::remove_dir_all(&dump_dir);
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "end-to-end compute storage image format fetch, sRGB-to-UNORM mapping, diagnostics, and live VL image creation"
    )]
    fn probe26_compute_storage_image_formats_srgb_and_live_vl_views() {
        let mut bus = SparseBus::default();
        let header_va = 0x2_0000u64;
        let tex_va = 0x10_0000u64;
        bus.map_zero(tex_va, 0x4000);

        let write_pitch_tic = |bus: &mut SparseBus,
                               slot: u32,
                               fmt_raw: u32,
                               comp: u32,
                               srgb: bool,
                               w: u32,
                               h: u32,
                               pitch: u32| {
            let mut words = [0u32; 8];
            words[0] = (fmt_raw & 0x7F)
                | (comp << 7)
                | (comp << 10)
                | (comp << 13)
                | (comp << 16)
                | (2 << 19)
                | (3 << 22)
                | (4 << 25)
                | (5 << 28);
            words[1] = u32::try_from(tex_va & 0xFFFF_FFFF).unwrap();
            words[2] = 2 << 21; // Pitch (2)
            words[3] = (pitch >> 5) & 0xFFFF;
            words[4] = (w - 1) | (u32::from(srgb) << 22) | (1 << 23); // srgb = w4[22], Texture2D (1)
            words[5] = (h - 1) | (1 << 31); // normalized_coords = true
            let mut raw = [0u8; 32];
            for (i, word) in words.iter().enumerate() {
                raw[i * 4..(i + 1) * 4].copy_from_slice(&word.to_le_bytes());
            }
            bus.write_bytes(header_va + u64::from(slot) * 32, &raw);
        };

        // 0: B10G11R11 Float (0x21, comp=7)
        write_pitch_tic(&mut bus, 0, 0x21, 7, false, 2, 2, 32);
        // 1: A2B10G10R10 Unorm (0x09, comp=2)
        write_pitch_tic(&mut bus, 1, 0x09, 2, false, 2, 2, 32);
        // 2: R16 Float (0x1B, comp=7)
        write_pitch_tic(&mut bus, 2, 0x1B, 7, false, 2, 2, 32);
        // 3: G8R8 Unorm (0x18, comp=2)
        write_pitch_tic(&mut bus, 3, 0x18, 2, false, 2, 2, 32);
        // 4: R8 Unorm (0x1D, comp=2)
        write_pitch_tic(&mut bus, 4, 0x1D, 2, false, 2, 2, 32);
        // 5: A8B8G8R8 sRGB (0x08, comp=2, srgb=true) -> must map to linear R8G8B8A8_UNORM!
        write_pitch_tic(&mut bus, 5, 0x08, 2, true, 2, 2, 32);
        // 6: R16 Uint (0x1B, comp=4) -> extended format R16ui
        write_pitch_tic(&mut bus, 6, 0x1B, 4, false, 2, 2, 32);

        let snap = KeplerComputeDispatchSnapshot {
            indirect_list_slot: None,
            launch_desc_address: GpuVAddr::new(0x1000),
            program_address: GpuVAddr::new(0x2000),
            qmd: sample_qmd([1, 1, 1], [1, 1, 1], 0),
            tex_header_pool: ComputeDescriptorPool {
                address: GpuVAddr::new(header_va),
                limit: 8,
            },
            tex_sampler_pool: ComputeDescriptorPool::default(),
            local_memory_base: GpuVAddr::ZERO,
            local_memory_window: 0,
            bindless_cb_slot: 0,
            is_ampere_shader: false,
        };
        let mut cb_bytes = Vec::new();
        for slot in 0u32..7 {
            cb_bytes.extend_from_slice(&slot.to_le_bytes());
        }
        let cbufs = vec![(ShaderStage::Compute, 0u32, cb_bytes)];

        let expected: [(u32, StorageImageFormat, vk::Format, usize); 7] = [
            (
                0,
                StorageImageFormat::Unknown,
                vk::Format::B10G11R11_UFLOAT_PACK32,
                16,
            ),
            (
                1,
                StorageImageFormat::Unknown,
                vk::Format::A2B10G10R10_UNORM_PACK32,
                16,
            ),
            (2, StorageImageFormat::Unknown, vk::Format::R16_SFLOAT, 8),
            (3, StorageImageFormat::Unknown, vk::Format::R8G8_UNORM, 8),
            (4, StorageImageFormat::Unknown, vk::Format::R8_UNORM, 4),
            (
                5,
                StorageImageFormat::Unknown,
                vk::Format::R8G8B8A8_UNORM,
                16,
            ),
            (6, StorageImageFormat::R16ui, vk::Format::R16_UINT, 8),
        ];
        let mut bindings = Vec::new();
        for &(slot, fmt, _, _) in &expected {
            bindings.push(StorageImageBinding {
                binding: 224 + slot,
                handle: viberden_shader::ir::StorageImageHandle {
                    cbuf_binding: None,
                    cbuf_byte_offset: slot * 4,
                },
                dim: StorageImageDim::Dim2D,
                format: fmt,
                readable: true,
                writable: true,
            });
        }
        let mut diag = None;
        let (reqs, wbs, _) = fetch_compute_storage_images_diag(
            &bindings,
            &cbufs,
            &snap,
            true,
            &mut bus,
            Some(&mut diag),
        )
        .unwrap();
        assert!(diag.is_none());
        assert_eq!(reqs.len(), expected.len());
        assert_eq!(wbs.len(), expected.len());
        for (req, &(_, _, exp_vk, exp_len)) in reqs.iter().zip(&expected) {
            assert_eq!(req.vk_format, exp_vk);
            assert_eq!(req.pixels.len(), exp_len);
        }

        // Extended format rejected with rich diagnostic when device lacks extended formats.
        let err = fetch_compute_storage_images_diag(
            &[bindings[6]],
            &cbufs,
            &snap,
            false,
            &mut bus,
            Some(&mut diag),
        )
        .unwrap_err();
        assert_eq!(
            err,
            GpuExecError::UnsupportedOp {
                op: "kepler_compute_storage_image_extended_format"
            }
        );
        let msg = diag.expect("diagnostic must record rejected storage image format");
        assert!(msg.contains("shader_fmt=R16ui"), "msg={msg}");
        assert!(msg.contains("tic_format=0x1b"), "msg={msg}");
        assert!(msg.contains("binding=230"), "msg={msg}");

        // Live Vulkan 1.3 Validation Layer verification: create STORAGE_IMAGE + ImageView for
        // every fetched format (including B10G11R11, A2B10G10R10, R16F, R8G8, R8, sRGB->UNORM, R16UI).
        let ctx = VkHeadlessContext::new(&VkHeadlessConfig {
            require_validation: true,
            extra_instance_extensions: Vec::new(),
            extra_device_extensions: Vec::new(),
            device_name_filter: None,
        })
        .unwrap();
        assert!(ctx.shader_storage_image_extended_formats_enabled());
        let id_swiz = [vk::ComponentSwizzle::IDENTITY; 4];
        for req in &reqs {
            let ti = create_transient_image(
                &ctx,
                &TransientImageDesc {
                    target: req.target,
                    vk_format: req.vk_format,
                    aspect: vk::ImageAspectFlags::COLOR,
                    width: req.width,
                    height: req.height,
                    depth: req.depth,
                    array_layers: req.array_layers,
                    view_layers: req.array_layers,
                    mip_levels: 1,
                    usage: STORAGE_IMG_USAGE,
                    swizzle: id_swiz,
                    sampler_cfg: None,
                    mip_regions: &[],
                    pixels: &req.pixels,
                    binding: req.binding,
                    writable: req.writable,
                    metadata_only: false,
                },
            )
            .unwrap();
            ti.destroy(&ctx);
        }
        let report = ctx.finish().unwrap();
        assert_eq!(report.error_count, 0, "{:?}", report.messages);
        assert_eq!(report.warning_count, 0, "{:?}", report.messages);
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "verifies 2D and 6-face cubemap mipmap-chain disjoint sub-ranges and same-mip fail-closed alias rejection"
    )]
    fn probe28_compute_mipmap_chain_and_cubemap_disjoint_subranges() {
        let mut bus = SparseBus::default();
        let header_va = 0x1_0000u64;
        let sampler_va = 0x2_0000u64;
        let tex_va = 0x4_0000u64;
        // Allocate a generous block-linear buffer for a 6-face cubemap with 4 mip levels (32x32 RGBA8).
        bus.map_zero(tex_va, 0x8_0000);
        bus.map_zero(header_va, 0x1000);
        bus.map_zero(sampler_va, 0x1000);

        let write_tic = |bus: &mut SparseBus, slot: u32, words: [u32; 8]| {
            let mut raw = [0u8; 32];
            for (i, w) in words.iter().enumerate() {
                raw[i * 4..(i + 1) * 4].copy_from_slice(&w.to_le_bytes());
            }
            bus.write_bytes(header_va + u64::from(slot) * 32, &raw);
        };
        // Helper to build a BlockLinear RGBA8 TIC with explicit (res_min_mip, res_max_mip, max_mip, base_layer).
        let make_mip_tic = |w: u32,
                            h: u32,
                            d: u32,
                            tex_type: u32,
                            max_mip: u32,
                            res_min_mip: u32,
                            res_max_mip: u32,
                            base_layer: u32|
         -> [u32; 8] {
            let mut words = [0u32; 8];
            words[0] = 0x08
                | (2 << 7)
                | (2 << 10)
                | (2 << 13)
                | (2 << 16)
                | (2 << 19)
                | (3 << 22)
                | (4 << 25)
                | (5 << 28);
            words[1] = u32::try_from(tex_va & 0xFFFF_FFFF).unwrap();
            words[2] = ((tex_va >> 32) as u32 & 0xFFFF)
                | (((base_layer >> 3) & 0x1F) << 16)
                | (3 << 21) // BlockLinear
                | (((base_layer >> 8) & 0x7) << 29);
            words[3] = (max_mip & 0xF) << 28;
            words[4] = (w - 1) | ((base_layer & 0x7) << 16) | ((tex_type & 0xF) << 23);
            words[5] = (h - 1) | ((d - 1) << 16) | (1 << 31);
            words[7] = (res_min_mip & 0xF) | ((res_max_mip & 0xF) << 4);
            words
        };

        // 1) 2D texture mipmap generation: 32x32 RGBA8 (max_mip=3):
        //    - slot 0: sampled mip 1 (res_min=1, res_max=1)
        //    - slot 1: writable storage image mip 2 (res_min=2, res_max=2)
        //    - slot 2: sampled mip 2 (res_min=2, res_max=2) -> overlaps slot 1!
        //    - slot 3: sampled mip 1..=2 (res_min=1, res_max=2) -> overlaps slot 1!
        write_tic(&mut bus, 0, make_mip_tic(32, 32, 1, 1, 3, 1, 1, 0));
        write_tic(&mut bus, 1, make_mip_tic(32, 32, 1, 1, 3, 2, 2, 0));
        write_tic(&mut bus, 2, make_mip_tic(32, 32, 1, 1, 3, 2, 2, 0));
        write_tic(&mut bus, 3, make_mip_tic(32, 32, 1, 1, 3, 1, 2, 0));

        // 2) Cubemap (tex_type=3, 6 faces) mipmap generation: 32x32 RGBA8 (max_mip=3):
        //    - slot 4: sampled cubemap mip 1 (all 6 faces, res_min=1, res_max=1)
        //    - slot 5: writable Array2D storage image mip 2 (all 6 faces, tex_type=5, d=6, res_min=2, res_max=2)
        //    - slot 6: writable single-face Dim2D storage image mip 2 face 4 (tex_type=1, d=1, res_min=2, res_max=2, base_layer=4)
        //    - slot 7: sampled cubemap mip 2 (all 6 faces, res_min=2, res_max=2) -> overlaps slot 5 & slot 6!
        write_tic(&mut bus, 4, make_mip_tic(32, 32, 1, 3, 3, 1, 1, 0));
        write_tic(&mut bus, 5, make_mip_tic(32, 32, 6, 5, 3, 2, 2, 0));
        write_tic(&mut bus, 6, make_mip_tic(32, 32, 1, 1, 3, 2, 2, 4));
        write_tic(&mut bus, 7, make_mip_tic(32, 32, 1, 3, 3, 2, 2, 0));

        let snap = KeplerComputeDispatchSnapshot {
            indirect_list_slot: None,
            launch_desc_address: GpuVAddr::new(0x1000),
            program_address: GpuVAddr::new(0x2000),
            qmd: sample_qmd([1, 1, 1], [1, 1, 1], 0),
            tex_header_pool: ComputeDescriptorPool {
                address: GpuVAddr::new(header_va),
                limit: 16,
            },
            tex_sampler_pool: ComputeDescriptorPool {
                address: GpuVAddr::new(sampler_va),
                limit: 16,
            },
            local_memory_base: GpuVAddr::ZERO,
            local_memory_window: 0,
            bindless_cb_slot: 0,
            is_ampere_shader: false,
        };
        let limits = ComputeDeviceLimits::default();
        let mut cb_bytes = Vec::new();
        for slot in 0u32..8 {
            cb_bytes.extend_from_slice(&slot.to_le_bytes());
        }
        let cbufs = vec![(ShaderStage::Compute, 0u32, cb_bytes)];

        let fetch_tex = |slot: u32, target: TexTarget, bus: &mut SparseBus| {
            let b = Texture2dBinding {
                binding: 96 + slot,
                cbuf_binding: None,
                cbuf_byte_offset: slot * 4,
                target,
                query_only: false,
            };
            fetch_compute_textures_2d(&[b], &cbufs, &snap, &limits, bus)
                .unwrap()
                .1
        };
        let fetch_img = |slot: u32, dim: StorageImageDim, bus: &mut SparseBus| {
            let b = StorageImageBinding {
                binding: 224 + slot,
                handle: viberden_shader::ir::StorageImageHandle {
                    cbuf_binding: None,
                    cbuf_byte_offset: slot * 4,
                },
                dim,
                format: StorageImageFormat::Rgba8,
                readable: false,
                writable: true,
            };
            fetch_compute_storage_images(&[b], &cbufs, &snap, bus)
                .unwrap()
                .2
        };

        // 2D mip 1 (sampled) vs 2D mip 2 (writable storage image): MUST be disjoint and pass!
        let tex_2d_mip1 = fetch_tex(0, TexTarget::Color2D, &mut bus);
        let img_2d_mip2 = fetch_img(1, StorageImageDim::Dim2D, &mut bus);
        assert_eq!(tex_2d_mip1.len(), 1);
        assert_eq!(img_2d_mip2.len(), 1);
        // Sampled mip 1 range must NOT start at mip 0 (`tex_va`)!
        assert!(tex_2d_mip1[0].0.gpu_va().get() > tex_va);
        let mut ok_2d = img_2d_mip2.clone();
        ok_2d.extend_from_slice(&tex_2d_mip1);
        assert!(reject_overlapping_writable_ssbos(&ok_2d, &bus).is_ok());

        // 2D mip 2 (sampled) vs 2D mip 2 (writable storage image): MUST fail closed!
        let tex_2d_mip2 = fetch_tex(2, TexTarget::Color2D, &mut bus);
        let mut bad_2d_same = img_2d_mip2.clone();
        bad_2d_same.extend_from_slice(&tex_2d_mip2);
        assert_eq!(
            reject_overlapping_writable_ssbos(&bad_2d_same, &bus).unwrap_err(),
            GpuExecError::UnsupportedOp {
                op: "maxwell3d_ssbo_overlapping_writable_alias"
            }
        );

        // 2D mip 1..=2 (sampled) vs 2D mip 2 (writable storage image): MUST fail closed!
        let tex_2d_span = fetch_tex(3, TexTarget::Color2D, &mut bus);
        let mut bad_2d_span = img_2d_mip2;
        bad_2d_span.extend_from_slice(&tex_2d_span);
        assert_eq!(
            reject_overlapping_writable_ssbos(&bad_2d_span, &bus).unwrap_err(),
            GpuExecError::UnsupportedOp {
                op: "maxwell3d_ssbo_overlapping_writable_alias"
            }
        );

        // Cubemap 6-face mip 1 (sampled) vs 6-face Array2D mip 2 (writable): MUST pass!
        let tex_cube_mip1 = fetch_tex(4, TexTarget::ColorCube, &mut bus);
        let img_cube_mip2 = fetch_img(5, StorageImageDim::Array2D, &mut bus);
        assert_eq!(tex_cube_mip1.len(), 6);
        assert_eq!(img_cube_mip2.len(), 6);
        let mut ok_cube_all = img_cube_mip2.clone();
        ok_cube_all.extend_from_slice(&tex_cube_mip1);
        assert!(reject_overlapping_writable_ssbos(&ok_cube_all, &bus).is_ok());

        // Cubemap 6-face mip 1 (sampled) vs single-face mip 2 face 4 (writable): MUST pass!
        let img_face4_mip2 = fetch_img(6, StorageImageDim::Dim2D, &mut bus);
        assert_eq!(img_face4_mip2.len(), 1);
        let mut ok_cube_face4 = img_face4_mip2.clone();
        ok_cube_face4.extend_from_slice(&tex_cube_mip1);
        assert!(reject_overlapping_writable_ssbos(&ok_cube_face4, &bus).is_ok());

        // Cubemap 6-face mip 2 (sampled) vs 6-face Array2D mip 2 OR face 4 mip 2 (writable): MUST fail closed!
        let tex_cube_mip2 = fetch_tex(7, TexTarget::ColorCube, &mut bus);
        let mut bad_cube_all = img_cube_mip2;
        bad_cube_all.extend_from_slice(&tex_cube_mip2);
        assert_eq!(
            reject_overlapping_writable_ssbos(&bad_cube_all, &bus).unwrap_err(),
            GpuExecError::UnsupportedOp {
                op: "maxwell3d_ssbo_overlapping_writable_alias"
            }
        );
        let mut bad_cube_face4 = img_face4_mip2;
        bad_cube_face4.extend_from_slice(&tex_cube_mip2);
        assert_eq!(
            reject_overlapping_writable_ssbos(&bad_cube_face4, &bus).unwrap_err(),
            GpuExecError::UnsupportedOp {
                op: "maxwell3d_ssbo_overlapping_writable_alias"
            }
        );
    }

    #[test]
    fn probe28_compute_tic_unmapped_gpu_va_records_diagnostic() {
        let mut bus = SparseBus::default();
        let header_va = 0x1_0000u64;
        let sampler_va = 0x2_0000u64;
        let unmapped_tex_va = 0x9_0000u64;
        bus.map_zero(header_va, 0x1000);
        bus.map_zero(sampler_va, 0x1000);
        // Intentionally do NOT map `unmapped_tex_va`.

        let mut words = [0u32; 8];
        words[0] = 0x08
            | (2 << 7)
            | (2 << 10)
            | (2 << 13)
            | (2 << 16)
            | (2 << 19)
            | (3 << 22)
            | (4 << 25)
            | (5 << 28);
        words[1] = u32::try_from(unmapped_tex_va & 0xFFFF_FFFF).unwrap();
        words[2] = ((unmapped_tex_va >> 32) as u32 & 0xFFFF) | (3 << 21); // BlockLinear
        words[3] = (4 << 3) | (3 << 28); // block_height_log2=4, max_mip=3
        words[4] = (64 - 1) | (2 << 16) | (1 << 23); // width=64, base_layer=2, Texture2D
        words[5] = (32 - 1) | (1 << 31); // height=32, normalized=true
        words[7] = 1 | (2 << 4); // res_min_mip=1, res_max_mip=2
        let mut raw = [0u8; 32];
        for (i, w) in words.iter().enumerate() {
            raw[i * 4..(i + 1) * 4].copy_from_slice(&w.to_le_bytes());
        }
        bus.write_bytes(header_va, &raw);

        let snap = KeplerComputeDispatchSnapshot {
            indirect_list_slot: None,
            launch_desc_address: GpuVAddr::new(0x1000),
            program_address: GpuVAddr::new(0x2000),
            qmd: sample_qmd([1, 1, 1], [1, 1, 1], 0),
            tex_header_pool: ComputeDescriptorPool {
                address: GpuVAddr::new(header_va),
                limit: 8,
            },
            tex_sampler_pool: ComputeDescriptorPool {
                address: GpuVAddr::new(sampler_va),
                limit: 8,
            },
            local_memory_base: GpuVAddr::ZERO,
            local_memory_window: 0,
            bindless_cb_slot: 0,
            is_ampere_shader: false,
        };
        let limits = ComputeDeviceLimits::default();
        let cbufs = vec![(ShaderStage::Compute, 0u32, 0u32.to_le_bytes().to_vec())];

        // 1) Sampled texture UnmappedGpuVa diagnostic.
        let mut diag = None;
        let tex_b = Texture2dBinding {
            binding: 96,
            cbuf_binding: None,
            cbuf_byte_offset: 0,
            target: TexTarget::Color2D,
            query_only: false,
        };
        let err = fetch_compute_textures_2d_with_counter(
            &[tex_b],
            &cbufs,
            &snap,
            &limits,
            &mut bus,
            None,
            Some(&mut diag),
        )
        .unwrap_err();
        assert!(matches!(err, GpuExecError::UnmappedGpuVa { .. }));
        let msg = diag.expect("sampled texture UnmappedGpuVa must populate diagnostic");
        assert!(msg.contains("sampled_texture binding=96"), "msg={msg}");
        assert!(msg.contains("tic_va=0x90000"), "msg={msg}");
        assert!(msg.contains("dims=64x32x1"), "msg={msg}");
        assert!(msg.contains("res_mips=1..=2"), "msg={msg}");
        assert!(msg.contains("base_layer=2"), "msg={msg}");
        assert!(msg.contains("block_log2=[0, 4, 0]"), "msg={msg}");
        assert!(msg.contains("header=BlockLinear"), "msg={msg}");

        // 2) Storage image UnmappedGpuVa diagnostic.
        let mut img_diag = None;
        let img_b = StorageImageBinding {
            binding: 224,
            handle: viberden_shader::ir::StorageImageHandle {
                cbuf_binding: None,
                cbuf_byte_offset: 0,
            },
            dim: StorageImageDim::Dim2D,
            format: StorageImageFormat::Rgba8,
            readable: true,
            writable: true,
        };
        let err = fetch_compute_storage_images_diag(
            &[img_b],
            &cbufs,
            &snap,
            true,
            &mut bus,
            Some(&mut img_diag),
        )
        .unwrap_err();
        assert!(matches!(err, GpuExecError::UnmappedGpuVa { .. }));
        let msg = img_diag.expect("storage image UnmappedGpuVa must populate diagnostic");
        assert!(msg.contains("storage_image binding=224"), "msg={msg}");
        assert!(msg.contains("tic_va=0x90000"), "msg={msg}");
        assert!(msg.contains("dims=64x32x1"), "msg={msg}");
        assert!(msg.contains("res_mips=1..=2"), "msg={msg}");
        assert!(msg.contains("base_layer=2"), "msg={msg}");
    }

    #[test]
    fn probe29_compute_txq_query_only_same_tic_as_writable_sust_vk() {
        let mut bus = SparseBus::default();
        let prog_va = 0x0010_0000u64;
        let cb_va = 0x0020_0000u64;
        let ssbo_va = 0x0030_0000u64;
        let header_va = 0x0040_0000u64;
        let sampler_va = 0x0050_0000u64;
        let img_va = 0x0060_0000u64;

        // 1) Verify `query_only: true` reads ZERO guest texel bytes (unmapped texel VA succeeds!)
        //    and produces ZERO alias ranges.
        let unmapped_va = 0x0090_0000u64;
        bus.map_zero(header_va, 0x1000);
        bus.map_zero(sampler_va, 0x1000);
        let tic_unmapped = make_pitch_rgba8_tic(unmapped_va, 128, 64, 512);
        let mut tic_raw = [0u8; 32];
        for (i, w) in tic_unmapped.iter().enumerate() {
            tic_raw[i * 4..(i + 1) * 4].copy_from_slice(&w.to_le_bytes());
        }
        bus.write_bytes(header_va + 32, &tic_raw); // TIC slot 1

        // 2) Live Vulkan 1.3 VL compute dispatch executing BOTH:
        //    - `TXQ.B` (bindless on `c[0][0xe8]` -> `query_only: true`) reading `(width, height)`
        //      and storing them to SSBO (`STG.E`), AND
        //    - `SUST.P.2D` (bound at `0xe8 / 4 = 0x3a` -> `cb=0:0xe8`, EXACT SAME TIC slot 0!)
        //      writing RGBA pixel `(1.0, 0.5, 0.25, 1.0)` to `(0, 0)` of the 12x8 Pitch RGBA8 image!
        let enc_ldc32 = |dest: u8, bank: u8, byte_off: u16| -> u64 {
            (0xEF90u64 << 48)
                | (4u64 << 48) // U32
                | (u64::from(bank & 0x1F) << 36)
                | (u64::from(byte_off) << 20)
                | PRED_PT
                | (255u64 << 8)
                | u64::from(dest)
        };
        let enc_txq_b_dims = |dest: u8, handle_reg: u8, mask: u8| -> u64 {
            (0xDF50u64 << 48)
                | (u64::from(mask & 0xF) << 31)
                | (1u64 << 22) // Dimension mode
                | PRED_PT
                | (u64::from(handle_reg) << 8)
                | u64::from(dest)
        };

        let code = pack_bundles(&[
            // R0:R1 = 64-bit SSBO pointer from c[0][0x00]
            enc_ldc64(0, 0, 0x00),
            // R2 = bindless texture handle from c[0][0xe8], R3 = lod 0
            enc_ldc32(2, 0, 0xE8),
            enc_mov32i(3, 0),
            // R4, R5 = TXQ.B(handle=R2, lod=R3, mask=0x3 -> width, height)
            enc_txq_b_dims(4, 2, 0x3),
            // Write queried width & height into SSBO[0] and SSBO[4]
            enc_stg_e_u32(4, 0, 0),
            enc_stg_e_u32(5, 0, 4),
            // R6 = 0, R7 = 0 (coord 0, 0); R8..R11 = (1.0, 0.5, 0.25, 1.0)
            enc_mov32i(6, 0),
            enc_mov32i(7, 0),
            enc_mov32i(8, 1.0f32.to_bits()),
            enc_mov32i(9, 0.5f32.to_bits()),
            enc_mov32i(10, 0.25f32.to_bits()),
            enc_mov32i(11, 1.0f32.to_bits()),
            // SUST.P.2D at bound offset 0x3a (0x3a * 4 = 0xe8, exact same handle as TXQ.B!)
            enc_sust_p_2d_bound(8, 6, 0xE8 / 4),
            enc_exit(),
        ]);

        let img_w = 12u32;
        let img_h = 8u32;
        let pitch = 64u32; // >= 12 * 4 = 48, 32-byte aligned
        let tic0 = make_pitch_rgba8_tic(img_va, img_w, img_h, pitch);
        let mut slot0_raw = [0u8; 32];
        for (i, w) in tic0.iter().enumerate() {
            slot0_raw[i * 4..(i + 1) * 4].copy_from_slice(&w.to_le_bytes());
        }
        bus.write_bytes(header_va, &slot0_raw); // TIC slot 0
        bus.map_zero(img_va, usize::try_from(pitch * img_h).unwrap());
        bus.map_zero(ssbo_va, 64);
        bus.write_bytes(prog_va, &code);

        // Constant buffer 0: [0x00..0x08] = ssbo_va, [0xe8..0xec] = TIC index 0.
        let mut cb0 = vec![0u8; 0x100];
        cb0[0x00..0x08].copy_from_slice(&ssbo_va.to_le_bytes());
        cb0[0xE8..0xEC].copy_from_slice(&0u32.to_le_bytes());
        bus.write_bytes(cb_va, &cb0);

        let mut qmd = sample_qmd([1, 1, 1], [1, 1, 1], 0);
        qmd.constant_buffers[0] = QmdConstBuffer {
            valid: true,
            address: GpuVAddr::new(cb_va),
            size: 0x100,
        };
        let snap = KeplerComputeDispatchSnapshot {
            indirect_list_slot: None,
            launch_desc_address: GpuVAddr::new(0x1000),
            program_address: GpuVAddr::new(prog_va),
            qmd,
            tex_header_pool: ComputeDescriptorPool {
                address: GpuVAddr::new(header_va),
                limit: 8,
            },
            tex_sampler_pool: ComputeDescriptorPool {
                address: GpuVAddr::new(sampler_va),
                limit: 8,
            },
            local_memory_base: GpuVAddr::ZERO,
            local_memory_window: 0,
            bindless_cb_slot: 0,
            is_ampere_shader: false,
        };

        // Also check direct fetch of unmapped query_only TIC slot 1 returns exact metadata & 0 ranges.
        let qo_cb = vec![(ShaderStage::Compute, 0u32, 1u32.to_le_bytes().to_vec())];
        let qo_binding = Texture2dBinding {
            binding: 96,
            cbuf_binding: None,
            cbuf_byte_offset: 0,
            target: TexTarget::Color2D,
            query_only: true,
        };
        let (qo_reqs, qo_ranges) = fetch_compute_textures_2d(
            &[qo_binding],
            &qo_cb,
            &snap,
            &ComputeDeviceLimits::default(),
            &mut bus,
        )
        .expect("query_only TIC must succeed without reading unmapped texel memory");
        assert_eq!(qo_ranges.len(), 0);
        assert_eq!(qo_reqs.len(), 1);
        assert!(qo_reqs[0].metadata_only);
        assert_eq!((qo_reqs[0].width, qo_reqs[0].height), (128, 64));
        assert_eq!(qo_reqs[0].pixels.len(), 0);

        // Now run the full live Vulkan VL dispatch with TXQ.B + writable SUST on the SAME handle!
        let mut sink = VkKeplerComputeSink::new(VkKeplerComputeSinkConfig {
            validation: true,
            ..VkKeplerComputeSinkConfig::default()
        });
        sink.dispatch(&snap, &mut bus).unwrap();
        assert_eq!(sink.dispatches_executed(), 1);
        assert_eq!(sink.ssbo_alias_rejects(), 0);
        assert_eq!(sink.last_vk_error(), None);

        // Verify TXQ.B wrote exact (width=12, height=8) to SSBO.
        let out_w = u32::from_le_bytes(bus.read_bytes(ssbo_va, 4).try_into().unwrap());
        let out_h = u32::from_le_bytes(bus.read_bytes(ssbo_va + 4, 4).try_into().unwrap());
        assert_eq!((out_w, out_h), (img_w, img_h));

        // Verify SUST wrote expected RGBA8 pixel to (0, 0) in guest memory.
        let px = bus.read_bytes(img_va, 4);
        assert_eq!(px[0], 255);
        assert!((127..=128).contains(&px[1]), "g={}", px[1]);
        assert!((63..=64).contains(&px[2]), "b={}", px[2]);
        assert_eq!(px[3], 255);

        let report = sink.finish().unwrap();
        assert_eq!(report.error_count, 0, "{:?}", report.messages);
        assert_eq!(report.warning_count, 0, "{:?}", report.messages);
    }
}
