//! Real Maxwell 3D Vulkan 1.3+ graphics pipeline, `viberden-shader` SPIR-V consumer,
//! descriptor set 0 std140 cbuf binding, and offscreen clear/draw/readback session
//! (`unsafe-island`, `docs/architecture.md` §8.3, §8.4, §8.6.1).
//!
//! All `ash::vk::*` handles remain private or `pub(crate)`; every `unsafe` block holds at most
//! one Vulkan operation with an explicit `// SAFETY:` invariant.

mod barriers;
mod batch;
mod blit;
mod compute;
mod copy_cache;
mod copy_images;
mod cpu_copies;
mod descriptors;
mod formats;
mod fused_draw;
pub(crate) use fused_draw::DeferredVkDestroyBatch;
mod hand_over;
mod heap_images;
mod limits;
mod list_slots;
mod pending_reads;
mod perf;
mod pipeline;
mod pipeline_cache_saver;
mod pipeline_disk_cache;
mod present;
mod present_copies;
mod recent_pool;
mod requests;
mod resident_draw;
mod side_queue;
mod ssbos;
mod surface_images;
mod surface_pool;
mod surfaces;
mod target_io;
mod targets;
mod texel_buffers;
mod textures;
mod vertex;
mod viewport;
mod xfb;
mod zpass_counter;

use std::fmt;
use std::marker::PhantomData;
use std::sync::atomic::AtomicU64;
use std::sync::{Arc, PoisonError};

use ash::vk;
use viberden_gpu_core::PixelFormat;
use viberden_hw_spec::maxwell::MaxwellRtFormat;
use viberden_policy::{DepthD24EarlyZMode, GpuProfileConfig, GpuResidencyMode, PolicySet};
use viberden_session::ResolutionScale;
use viberden_shader::{
    DeviceCaps as ShaderDeviceCaps, ShaderBytecodeDigest, ShaderStage, TranslateConfig,
};
use viberden_types::{ContentEpoch, GpuFenceSeq, ImageHandle, PageIndex};

use crate::bindless_heap::BindlessHeap;
use crate::cmd_ops::{WaitOutcome, classify_wait_result};
use crate::context::VkContextHandles;
use crate::context_probe::vk_err;
use crate::crash_trail::{Begun, CrashTrail};
use crate::gpu_profiler::GpuProfiler;
use crate::maxwell_3d_pool::{
    DEFAULT_MAX_COMPILED_PIPELINES, MAX_PREFETCH_QUEUE_DEPTH, PipelineCompilePool,
    ShaderBuildCounters,
};
use crate::maxwell_3d_state::{
    BlendState, DepthBiasParams, DepthState, Maxwell3dSampleCount, Maxwell3dSamplerConfig,
    MaxwellDepthFormat, MaxwellDepthTarget, RasterizerState, ResidentTextureImage,
    ResidentTextureKey, StencilState,
};
use crate::resident_surfaces::{
    FxHashMap, FxHashSet, ResidentSurfaceKey, ResidentSurfaceLayout, ResidentSurfaceTable,
};
use crate::resources::{VkBufferEntry, dev_handles};
use crate::shaders_ahead::ShadersAhead;
use crate::upload_arena::{UboRingBuffer, UploadArena};
use crate::window_presenter::WindowSwapchainCore;
use crate::{ValidationReport, VkBackendError as E, VkHeadlessContext};

use batch::InFlightBatch;
pub(crate) use blit::resident_blit_is_raw_alias_copy;
use compute::{ResidentComputeScratch, ResidentComputeState};
use copy_cache::CopyCache;
use copy_images::CopyImageKind;
pub(crate) use copy_images::TexelsBeside;
pub use descriptors::{
    Maxwell3dStorageImageInput, global_desc_diag, global_desc_pm_diag, global_desc_ubo_np_split,
};
pub use resident_draw::{
    global_fb_top_shapes, global_outside_break_diag, global_render_pass_diag,
};
pub use surfaces::global_deferred_clear_diag;
pub use zpass_counter::{
    global_gpu_cond_diag, record_gpu_cond_cpu_fallback, record_gpu_cond_cpu_fast,
    record_gpu_cond_cpu_fast_n,
};
pub(crate) use zpass_counter::record_gpu_cond_deferred;
use descriptors::{
    DescSetCache, UniformKeepCache, create_persistent_descriptor_pool,
    create_reusable_descriptor_pool,
};
pub(crate) use descriptors::{
    PipelineLayoutCache, validate_shared_ssbo_group_bounds, validate_spirv_subgroup_caps,
};
pub(crate) use formats::map_target_format;
pub use formats::{
    Maxwell3dClearColor, UnsupportedHostFormatReason, color_output_type_for_rt,
    is_astc_2d_tic_format, is_bc_vk_format, map_rt_format_to_vk, map_tic_format_to_vk,
    map_zeta_format_to_host_depth, pixel_format_to_maxwell_rt, tic_format_aspect,
};
use fused_draw::DrawTransient;
use hand_over::SurfaceBytesPass;
pub(crate) use hand_over::{
    ConvertedLevel, HandOverReq, LevelTexels, TargetFormat, TrimAndCreateSurfaceReq,
};
use heap_images::HeapImages;
pub use limits::Maxwell3dDeviceLimits;
use list_slots::ListSlotBuffer;
pub(crate) use list_slots::ListSnapshotSrc;
use pending_reads::PendingReads;
pub use perf::Vk3dPerfSnapshot;
pub(crate) use perf::{SubmitCause, Vk3dPerfAtomics};
pub use present_copies::PresentCopy;
use pipeline::create_vk_pipeline_cache;
pub use pipeline::{
    AsyncPipelineCompileMode, Maxwell3dPipelineKey, Maxwell3dTessellationStages,
    Maxwell3dVkPipeline, PipelineCompileRequest, global_driver_times,
};
pub(crate) use pipeline::{
    CompilePipelineInputs, DriverWork, blend_state_uses_dual_source, came_from_cache,
    compile_maxwell_pipeline_unlocked, compute_pipeline_key_with_depth_policy,
    compute_pipeline_key_with_depth_policy_and_digests, note_driver_time, translate_config_for_rts,
    with_pretranslated_draw_stages,
};
use pipeline_cache_saver::PipelineCacheSaver;
pub use pipeline_disk_cache::{
    MAX_PIPELINE_CACHE_BYTES, PipelineCacheIdentity, decode_pipeline_cache_blob,
    encode_pipeline_cache_blob, load_pipeline_cache_from_disk, save_pipeline_cache_to_disk,
};
pub(crate) use pipeline_disk_cache::{fnv1a_64, fnv1a_128_fast};
use present::LastPresentedSource;
use recent_pool::RecentPool;
pub(crate) use requests::{
    DirtySurfaceReadback, DrawKind, FusedDrawRequest, GuestLevel, HeapDrawInput, ResidentBlit2dReq,
    ResidentBlit2dResult, ResidentClearColorReq, ResidentClearResult, ResidentClearZetaReq,
    ResidentComputeOutput, ResidentComputeReq, ResidentComputeSsboSlice, ResidentComputeUbo,
    ResidentDrawOutput, ResidentDrawRequest, ResidentGraphicsStorageImageReq,
    ResidentRtAttachmentReq, ResidentSsboUpdate, ResidentSurfaceReadbackBytes,
    ResidentSurfaceSnapshot, ResidentTexBinding, ResidentTexSource, ResidentZetaAttachmentReq,
    SurfaceList,
};
use resident_draw::{ActivePassFastKey, ActiveRenderPassKey, ResidentDrawScratch};
use ssbos::ResidentSsboBuffers;
pub(crate) use ssbos::{
    EarlyCopy, NULL_SSBO_BYTES, NULL_SSBO_CONTENT_ID, SCRATCH_SSBO_CONTENT_ID, SsboPart,
    UrgentLandWait,
};
pub(crate) use surface_images::surface_bytes;
use surface_pool::SurfaceImagePool;
pub use surfaces::ForgottenLeftovers;
use target_io::record_depth_fallback_if_emulated;
#[cfg(test)]
pub(crate) use target_io::{
    DEPTH_FALLBACK_D24_EARLY_Z_UNQUANTIZED_LOG, DEPTH_FALLBACK_D24_VIA_D32_LOG,
};
use targets::{
    CachedFeedbackImage, CachedMipChainImage, MaxwellColorTarget, PooledFeedbackImage,
    validate_rt_blend_support, verify_color_target_format_supported,
};
use texel_buffers::ResidentTexelBuffers;
pub(crate) use texel_buffers::TexelWindow;
pub(crate) use textures::validate_texture_view_geometry;
use textures::{ResidentTextureEntry, SamplerCacheEntry};
pub(crate) use vertex::stream_max_attr_end;
pub use vertex::{
    Maxwell3dIndexType, Maxwell3dTopology, Maxwell3dVertexAttribute, Maxwell3dVertexFormat,
    Maxwell3dVertexInputRate, Maxwell3dVertexLayout, Maxwell3dVertexStreamLayout,
};
use viewport::scale_session_extent;
pub use viewport::{Maxwell3dScissor, Maxwell3dViewport};
pub(crate) use xfb::XfbBufferTarget;
use zpass_counter::ZPassCounters;
pub(crate) use zpass_counter::{
    CondSlot, CondSlots, ZPassLedger, ZPassReportTarget, is_report_page_id, report_page_id,
};

/// Content id of an SSBO and the `(offset, bytes)` spans the GPU changed.
pub(crate) type SsboReadback = (u64, Vec<(usize, Vec<u8>)>);

/// A surface that just became dirty on the GPU and the physical `(start, len)` ranges behind it.
pub(crate) type DirtySurfaceRanges = (u64, Arc<[(u64, u64)]>);

/// One level of one layer of a texture, held by a surface.
#[derive(Debug, Clone)]
pub(crate) struct MipChainSlice {
    pub(crate) surface: ResidentSurfaceKey,
    /// Where the surface was when it was looked up: spares the search for `surface`.
    pub(crate) handle: Option<ImageHandle>,
    /// Globally unique `image_id` when looked up from a whole, key-matched snapshot.
    pub(crate) image_id: Option<u64>,
    pub(crate) layer: u32,
    pub(crate) mip: u32,
    pub(crate) width: u32,
    pub(crate) height: u32,
    /// How the level gets its texels when they are not those of `surface`. The first slice has it
    /// only when the level is the whole texture.
    pub(crate) converted: Option<Arc<ConvertedLevel>>,
}

impl MipChainSlice {
    /// The surfaces that it is read from: `surface`, and the others that have bytes of the level.
    pub(crate) fn surfaces(&self) -> impl Iterator<Item = &ResidentSurfaceKey> {
        let sources = (self.converted.as_deref()).map_or(&[][..], |level| &level.plan.sources);
        let alone = self.converted.is_none().then_some(&self.surface);
        alone
            .into_iter()
            .chain(sources.iter().map(|part| &part.key))
    }

    /// The images of [`Self::surfaces`] that `table` still has.
    fn images_in(&self, table: &ResidentSurfaceTable) -> Vec<ImageHandle> {
        if let Some(level) = &self.converted {
            return level
                .source_image_ids
                .iter()
                .filter_map(|&id| table.find_by_image_id(id).and_then(|entry| entry.handle))
                .collect();
        }
        table
            .find_with_id(&self.surface, self.handle, self.image_id)
            .into_iter()
            .collect()
    }
}

/// Highest non-restart index of a draw: outer `None` is not scanned, inner `None` is no such index.
pub(crate) type MaxIndexScan = Option<Option<u32>>;

type Res<T> = Result<T, E>;

/// `(ssbo_readbacks, storage_image_readbacks)` returned by graphics draws with writable resources.
pub type Maxwell3dResourceReadbacks = (Vec<(u32, Vec<u8>)>, Vec<(u32, Vec<u8>)>);

/// Maximum simultaneous color attachments supported in Maxwell 3D MRT (`RT0..RT7`).
pub const MAX_COLOR_ATTACHMENTS: usize = 8;

/// Copies of surfaces to keep, of each kind: several times what a frame of the heaviest scene takes.
const MAX_COPIES: usize = 1024;
const MAX_COPY_BYTES: usize = 512 << 20;

/// Free images of copies to keep: more than a frame takes, with those that the card still reads.
const MAX_FREE_COPY_IMAGES: usize = 256;

const COLOR_RANGE: vk::ImageSubresourceRange = vk::ImageSubresourceRange {
    aspect_mask: vk::ImageAspectFlags::COLOR,
    base_mip_level: 0,
    level_count: 1,
    base_array_layer: 0,
    layer_count: 1,
};

const COLOR_LAYERS: vk::ImageSubresourceLayers = vk::ImageSubresourceLayers {
    aspect_mask: vk::ImageAspectFlags::COLOR,
    mip_level: 0,
    base_array_layer: 0,
    layer_count: 1,
};

/// Shared-backing SSBO group coalescing overlapping intra-class GPU VA bindings into a single
/// `vk::Buffer` so coherent reads/writes/atomics share identical device memory (`#286(a)`).
#[derive(Debug, Clone, Copy)]
pub struct Maxwell3dSharedSsboGroup<'a> {
    /// Representative descriptor binding used as the key in returned `ssbo_readbacks`.
    pub readback_binding: u32,
    /// Whether any member binding in this coalesced group is writable.
    pub writable: bool,
    /// Initial coalesced byte contents of the shared `vk::Buffer`.
    pub bytes: &'a [u8],
    /// Member bindings `(stage, descriptor_binding, byte_offset, byte_range)` mapped into `bytes`.
    pub members: &'a [(ShaderStage, u32, u64, u64)],
}

/// Borrowed draw descriptor for `draw_arrays` and `draw_indexed`.
#[derive(Debug, Clone, Copy)]
pub struct Maxwell3dDrawDesc<'a> {
    pub vs_bytecode: &'a [u8],
    pub gs_bytecode: Option<&'a [u8]>,
    pub fs_bytecode: &'a [u8],
    pub topology: Maxwell3dTopology,
    pub vertex_layout: &'a Maxwell3dVertexLayout,
    pub vertex_buffers: &'a [(u32, &'a [u8])],
    pub cbufs: &'a [(ShaderStage, u32, &'a [u8])],
    pub viewport: Maxwell3dViewport,
    pub scissor: Maxwell3dScissor,
    pub depth_state: DepthState,
    pub stencil_state: StencilState,
    pub blend_state: BlendState,
    pub rasterizer_state: RasterizerState,
}

const RESIDENT_TEX_L1_SLOTS: usize = 4096;
const RESIDENT_TEX_L1_MASK: usize = RESIDENT_TEX_L1_SLOTS - 1;

#[derive(Clone, Copy)]
pub(super) struct ResidentTexL1Entry {
    pub(super) res_key: ResidentTextureKey,
    pub(super) view_key: crate::maxwell_3d_state::ResidentImageViewKey,
    pub(super) evict_gen: u64,
    pub(super) image: vk::Image,
    pub(super) view: vk::ImageView,
}

#[inline]
#[expect(
    clippy::cast_possible_truncation,
    reason = "only the low bits select a direct-mapped L1 slot"
)]
pub(super) fn resident_tex_l1_idx(
    res_key: &ResidentTextureKey,
    view_key: &crate::maxwell_3d_state::ResidentImageViewKey,
) -> usize {
    let h = res_key
        .content_id
        .wrapping_mul(0x9E37_79B9_7F4A_7C15)
        ^ u64::from(view_key.vk_format.as_raw().cast_unsigned())
            .wrapping_mul(0x517C_C1B7_2722_0A95)
        ^ u64::from(view_key.view_type.as_raw().cast_unsigned());
    ((h >> 52) as usize) & RESIDENT_TEX_L1_MASK
}

/// Configuration for creating a [`Maxwell3dVkSession`].
#[derive(Debug, Clone)]
pub struct Maxwell3dSessionConfig {
    pub width: u32,
    pub height: u32,
    pub format: PixelFormat,
    pub rt_format: Option<MaxwellRtFormat>,
    pub depth_format: MaxwellDepthFormat,
    pub depth_d24_early_z: DepthD24EarlyZMode,
    pub sample_count: Maxwell3dSampleCount,
    /// Internal rendering resolution scale (`0.5x`..`4x`; default [`ResolutionScale::Native`]).
    pub resolution_scale: ResolutionScale,
    pub translate_config: TranslateConfig,
    pub async_compile: AsyncPipelineCompileMode,
    pub worker_threads: usize,
    pub max_prefetch_queue_depth: usize,
    pub max_compiled_pipelines: usize,
    /// Counts graphics and compute pipeline builds for the frontend's status bar.
    pub shader_builds: Arc<ShaderBuildCounters>,
    /// Shaders translated in earlier runs, and where those of this one are kept.
    pub kept_shaders: Option<Arc<crate::ShaderDiskCache>>,
    pub initial_pipeline_cache: Option<Vec<u8>>,
    pub residency_mode: GpuResidencyMode,
    /// Keep all resident GPU surfaces in `VK_IMAGE_LAYOUT_GENERAL` and emit post-pass / guest
    /// barriers (`feedback_barrier=general`), eliminating bindless `FeedbackCopy` thrashing.
    pub use_general_resident_layout: bool,
    /// GPU timestamp profiling request.
    pub gpu_profile: GpuProfileConfig,
    /// Keep the clock of the card up while submissions arrive (`gpu_clock=held`).
    pub hold_clock: bool,
}

impl Maxwell3dSessionConfig {
    /// Builds a session config from an immutable [`PolicySet`] snapshot.
    #[must_use]
    pub fn from_policy_set(
        width: u32,
        height: u32,
        format: PixelFormat,
        policies: &PolicySet,
    ) -> Self {
        Self {
            width,
            height,
            format,
            rt_format: None,
            depth_format: MaxwellDepthFormat::D32SfloatS8Uint,
            depth_d24_early_z: policies.depth_d24_early_z_mode(),
            sample_count: Maxwell3dSampleCount::S1,
            resolution_scale: ResolutionScale::Native,
            translate_config: TranslateConfig::from_policy_set(
                policies,
                ShaderDeviceCaps::default(),
            ),
            async_compile: AsyncPipelineCompileMode::from_policy_set(policies),
            worker_threads: 2,
            max_prefetch_queue_depth: MAX_PREFETCH_QUEUE_DEPTH,
            max_compiled_pipelines: DEFAULT_MAX_COMPILED_PIPELINES,
            shader_builds: Arc::default(),
            kept_shaders: None,
            initial_pipeline_cache: None,
            residency_mode: GpuResidencyMode::Exact,
            use_general_resident_layout: false,
            gpu_profile: GpuProfileConfig::default(),
            hold_clock: policies.mode_name(viberden_policy::PolicyId::GpuClock) == "held",
        }
    }

    /// Builds a session config targeting an explicit [`MaxwellRtFormat`].
    #[must_use]
    pub fn from_policy_set_rt(
        width: u32,
        height: u32,
        rt_format: MaxwellRtFormat,
        policies: &PolicySet,
    ) -> Self {
        let mut cfg = Self::from_policy_set(width, height, PixelFormat::Rgba8Unorm, policies);
        cfg.rt_format = Some(rt_format);
        cfg
    }

    /// Overrides the MSAA sample count for all session color and depth/stencil attachments.
    #[must_use]
    pub const fn with_sample_count(mut self, sample_count: Maxwell3dSampleCount) -> Self {
        self.sample_count = sample_count;
        self
    }

    /// Overrides the internal 3D rendering resolution scale (`0.5x`..`4x`).
    #[must_use]
    pub const fn with_resolution_scale(mut self, resolution_scale: ResolutionScale) -> Self {
        self.resolution_scale = resolution_scale;
        self
    }
}

const fn finished_err() -> E {
    vk_err("maxwell_session_finished", vk::Result::ERROR_DEVICE_LOST)
}

const LOCAL_PIPE_FAST_SLOTS: usize = 1024;
const LOCAL_PIPE_FAST_MASK: usize = LOCAL_PIPE_FAST_SLOTS - 1;
const SAMPLER_L1_SLOTS: usize = 256;
const MIP_CHAIN_L1_SLOTS: usize = 32;
const VALIDATED_PREAMBLE_SLOTS: usize = 64;

pub(super) const RESOLVED_NORM_TEX_BANK_SLOTS: usize = 8192;

/// Cached immutable normal-texture bank (`VS` or `FS`) whose slots are still intact in
/// `bound_textures` with no resident texture evictions since binding.
///
/// Stores the raw bank pointer and `resolved_norm_tex_banks` index (no per-draw `Arc::clone`/drop)
/// and verifies live ownership via `Arc::ptr_eq` against the entry held in `resolved_norm_tex_banks`.
#[derive(Clone, Copy)]
pub(super) struct NormTexBankCacheEntry {
    pub(super) bank_ptr: usize,
    pub(super) resolved_idx: usize,
    pub(super) slot_mask: u128,
    pub(super) evict_gen: u64,
}

/// Pre-resolved Vulkan `(stage, slot, image, view, sampler)` tuples for one immutable
/// `Arc<[DecodedTexture2d]>` bank, avoiding `ResidentTextureKey`, `resident_tex_l1`, and
/// `get_or_create_sampler` hashing when draws alternate between materials.
pub(super) struct ResolvedNormTexBankEntry {
    pub(super) bank: Arc<[crate::maxwell_3d_sink::DecodedTexture2d]>,
    pub(super) stage: u8,
    pub(super) slot_mask: u128,
    pub(super) evict_gen: u64,
    pub(super) slots: Box<[(u8, u32, vk::Image, vk::ImageView, vk::Sampler)]>,
}

/// Kind of guest 3D engine synchronization barrier forwarded to the Vulkan session.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum GraphicsBarrierKind {
    /// Full 3D wait-for-idle (`WAIT_FOR_IDLE`): ends any open pass and publishes shader writes.
    WaitForIdle,
    /// Fragment barrier (`FRAGMENT_BARRIER`): deferred until a subsequent draw in the same pass
    /// actually depends on prior stores or samples an active attachment.
    Fragment,
}

/// O(1) L1 cache entry for steady-state [`Maxwell3dVkSession::prepare_mip_chain_assemble`] hits.
pub(super) struct MipChainL1Hit {
    pub(super) slices: Arc<[MipChainSlice]>,
    pub(super) bounds: (u64, u64),
    pub(super) seen: u64,
    pub(super) deferred_gen: u64,
    pub(super) mip_levels: u32,
    pub(super) array_layers: u32,
    pub(super) cube_compatible: bool,
    pub(super) view_key: (
        vk::Format,
        vk::ImageAspectFlags,
        [vk::ComponentSwizzle; 4],
        vk::ImageViewType,
    ),
    pub(super) image: vk::Image,
    pub(super) view: vk::ImageView,
}

/// Compact per-`content_id` list of resident texture keys so content-ID evictions are O(1)
/// instead of scanning every entry in `resident_textures`.
pub(super) enum ResidentTexKeyList {
    One(ResidentTextureKey),
    Many(Vec<ResidentTextureKey>),
}

impl ResidentTexKeyList {
    #[inline]
    pub(super) fn push(&mut self, key: ResidentTextureKey) {
        match self {
            Self::One(existing) => {
                if *existing != key {
                    let prev = *existing;
                    *self = Self::Many(vec![prev, key]);
                }
            }
            Self::Many(v) => {
                if !v.contains(&key) {
                    v.push(key);
                }
            }
        }
    }

    /// Removes `key`, returning `true` when the list becomes empty.
    #[inline]
    pub(super) fn remove(&mut self, key: &ResidentTextureKey) -> bool {
        match self {
            Self::One(existing) => existing == key,
            Self::Many(v) => {
                if let Some(pos) = v.iter().position(|k| k == key) {
                    v.swap_remove(pos);
                }
                v.is_empty()
            }
        }
    }
}

#[inline]
pub(super) fn hash_sampler_config(cfg: &Maxwell3dSamplerConfig) -> u64 {
    use std::hash::{Hash, Hasher};
    let mut h = crate::resident_surfaces::FxHasher::default();
    cfg.hash(&mut h);
    h.finish()
}

#[derive(Clone, Copy)]
struct LocalPipeFastSlot {
    preamble_id: u64,
    formats_packed: u64,
    misc_packed: u64,
    slab_idx: u32,
}

impl LocalPipeFastSlot {
    const EMPTY: Self = Self {
        preamble_id: 0,
        formats_packed: 0,
        misc_packed: 0,
        slab_idx: u32::MAX,
    };
}

/// 128-slot direct-mapped L0 raw-state draw pipeline cache checked before target blend validation,
/// depth/stencil normalization, and `local_pipe_fast` packing. Kept within L1D (~14 KiB) and
/// cleared whenever `local_pipeline_slab` clears.
pub(super) const DRAW_PIPE_L0_SLOTS: usize = 128;

#[derive(Clone, Copy)]
pub(super) struct LastDrawPipeL0 {
    pub(super) preamble_id: u64,
    pub(super) rt_len: u8,
    pub(super) rt_formats: [Option<MaxwellRtFormat>; MAX_COLOR_ATTACHMENTS],
    pub(super) zeta_format: Option<MaxwellDepthFormat>,
    pub(super) emulated_d24: bool,
    pub(super) topology: Maxwell3dTopology,
    pub(super) depth_state: DepthState,
    pub(super) stencil_state: StencilState,
    pub(super) rasterizer_state: RasterizerState,
    pub(super) slab_idx: usize,
}

/// Pipeline reference returned by `get_or_compile_pipeline_for_formats`: avoids atomic
/// `Arc::clone` / `Arc::drop` on every draw by borrowing straight from `local_pipeline_slab`.
pub(super) enum ResolvedPipeline {
    Slab(usize),
    Owned(Arc<Maxwell3dVkPipeline>),
}

impl ResolvedPipeline {
    #[inline(always)]
    pub(super) fn as_ref<'a>(
        &'a self,
        slab: &'a [LocalPipelineCacheEntry],
    ) -> Option<&'a Maxwell3dVkPipeline> {
        match self {
            Self::Slab(idx) => slab.get(*idx).map(|e| e.pipe.as_ref()),
            Self::Owned(arc) => Some(arc.as_ref()),
        }
    }

    #[inline(always)]
    pub(super) fn clone_arc(
        &self,
        slab: &[LocalPipelineCacheEntry],
    ) -> Option<Arc<Maxwell3dVkPipeline>> {
        match self {
            Self::Slab(idx) => slab.get(*idx).map(|e| Arc::clone(&e.pipe)),
            Self::Owned(arc) => Some(Arc::clone(arc)),
        }
    }

    #[inline(always)]
    pub(super) fn into_arc(
        self,
        slab: &[LocalPipelineCacheEntry],
    ) -> Option<Arc<Maxwell3dVkPipeline>> {
        match self {
            Self::Slab(idx) => slab.get(idx).map(|e| Arc::clone(&e.pipe)),
            Self::Owned(arc) => Some(arc),
        }
    }
}

pub(super) struct LocalPipelineCacheEntry {
    vs_digest: ShaderBytecodeDigest,
    tcs_digest: Option<ShaderBytecodeDigest>,
    tes_digest: Option<ShaderBytecodeDigest>,
    gs_digest: Option<ShaderBytecodeDigest>,
    fs_digest: ShaderBytecodeDigest,
    target_formats: [Option<MaxwellRtFormat>; MAX_COLOR_ATTACHMENTS],
    target_format_len: u8,
    depth_format: Option<MaxwellDepthFormat>,
    emulated_d24: bool,
    topology: Maxwell3dTopology,
    vertex_layout: Maxwell3dVertexLayout,
    depth_state: DepthState,
    stencil_state: StencilState,
    blend_states: [BlendState; MAX_COLOR_ATTACHMENTS],
    blend_state_len: u8,
    rasterizer_state: RasterizerState,
    rast_masks_zero: bool,
    xfb: Option<Arc<viberden_shader::XfbConfig>>,
    pipe: Arc<Maxwell3dVkPipeline>,
}

/// Source physical backing span `(start, len)`, width, height and format of a copy.
/// Keyed by physical span rather than ephemeral `ImageHandle` (matching `MipChainCacheKey`) so
/// surface hand-overs at the same physical address reuse the existing `vk::Image`/`vk::ImageView`
/// instead of churning `feedback_image_pool` and invalidating descriptor caches.
type FeedbackCopyKey = ((u64, u64), u32, u32, vk::Format);
/// Keyed by the first slice's physical backing span `(start, len)` rather than ephemeral `image_id`
/// so hand-overs at the same physical texture address reuse the existing `vk::Image`/`vk::ImageView`
/// (avoiding redundant copies and `BindlessHeap` churn); per-slice `(image_id, producer_gen)` checks
/// inside `CachedMipChainImage::holds` still guarantee exact invalidation of changed levels.
type MipChainCacheKey = (
    (u64, u64),
    u32,
    u32,
    u32,
    u32,
    CopyImageKind,
    vk::Format,
    Option<LevelBytesKey>,
);
/// Physical memory, layout and depth format of a converted level.
type LevelBytesKey = (Arc<[(u64, u64)]>, ResidentSurfaceLayout, Option<u32>);

/// Full-surface clear deferred until the next render pass binds the target surface (fusing into
/// `vk::AttachmentLoadOp::CLEAR`) or until any read/copy/blit/submit/hand-over forces flush.
#[derive(Clone, Copy)]
pub(super) enum PendingSurfaceClearKind {
    Color {
        vk_format: vk::Format,
        clear_color: vk::ClearColorValue,
    },
    Zeta {
        clear_depth: Option<f32>,
        clear_stencil: Option<u8>,
    },
}

#[derive(Clone, Copy)]
pub(super) struct PendingSurfaceClear {
    pub(super) handle: ImageHandle,
    pub(super) kind: PendingSurfaceClearKind,
}

/// Hook allowing `Maxwell3dVkSession::recycle_transient` to offload retired Vulkan object
/// destruction to `viberden-vk-drop` while guaranteeing a strict flush barrier before teardown.
pub(crate) struct DeferredVkDestroyHook {
    pub(crate) try_send: Box<
        dyn Fn(
            Box<fused_draw::DeferredVkDestroyBatch>,
        ) -> Result<(), Box<fused_draw::DeferredVkDestroyBatch>>,
    >,
    pub(crate) flush: Box<dyn Fn()>,
}

pub struct Maxwell3dVkSession {
    context: Option<VkHeadlessContext>,
    swapchain: Option<WindowSwapchainCore>,
    last_presented: LastPresentedSource,
    targets: Vec<MaxwellColorTarget>,
    depth_target: Option<MaxwellDepthTarget>,
    native_width: u32,
    native_height: u32,
    resolution_scale: ResolutionScale,
    sample_count: Maxwell3dSampleCount,
    #[expect(dead_code, reason = "retained for sink session inspection parity")]
    residency_mode: GpuResidencyMode,
    use_general_resident_layout: bool,
    vk_pipeline_cache: vk::PipelineCache,
    device_limits: Maxwell3dDeviceLimits,
    bound_textures: textures::BoundTextureMap,
    /// Bindless texture heap (set 1), created on the first draw whose pipeline reads it.
    bindless_heap: Option<BindlessHeap>,
    /// Lazily-created Vulkan compute ASTC -> BC3 transcoder (`astc_decode=gpu`).
    astc_gpu: Option<crate::astc_gpu::AstcGpuTranscoder>,
    /// Made by the first hand-over between surfaces.
    surface_bytes: Option<SurfaceBytesPass>,
    /// Zero 1x1 textures behind the heap's empty slots (one per heap target) and its sampler.
    heap_null_textures: Vec<ResidentTextureImage>,
    heap_null_sampler: vk::Sampler,
    /// Samplers the heap holds or is about to hold; sampler-cache eviction spares them.
    heap_sampler_pins: FxHashSet<vk::Sampler>,
    /// Heap descriptor writes and the batch flushes they forced (diagnostic counters).
    bindless_heap_writes: u64,
    bindless_heap_flushes: u64,
    resident_textures: FxHashMap<ResidentTextureKey, ResidentTextureEntry>,
    resident_keys_by_content_id: FxHashMap<u64, ResidentTexKeyList>,
    pub(crate) resident_ssbos: ResidentSsboBuffers,
    cpu_copies: cpu_copies::CpuCopiesInFlight,
    present_copies: present_copies::PresentCopies,
    ready_rest_copies: FxHashMap<u64, hand_over::ReadyRestCopy>,
    ready_rest_staging_pool: Vec<VkBufferEntry>,
    hand_over_rest_history: FxHashMap<u64, u64>,
    hand_over_seq: u64,
    hand_over_created_batch: FxHashMap<u64, u64>,
    resident_texture_bytes: usize,
    resident_texture_seq: u64,
    resident_texture_evict_gen: u64,
    resident_tex_l1: Box<[Option<ResidentTexL1Entry>]>,
    last_norm_tex_banks: [Option<NormTexBankCacheEntry>; 2],
    resolved_norm_tex_banks: Box<[Option<ResolvedNormTexBankEntry>]>,
    texel_buffers: ResidentTexelBuffers,
    resident_surfaces: ResidentSurfaceTable,
    /// Direct lookup table indexed by `(rt_format as u32) - 0xC0`: `0=unknown, 1=false, 2=true`.
    rt_format_blend_support: [u8; 64],
    format_features: FxHashMap<vk::Format, vk::FormatFeatureFlags>,
    compute_state: ResidentComputeState,
    unkeyed_texture_seq: u64,
    sampler_cache: FxHashMap<Maxwell3dSamplerConfig, SamplerCacheEntry>,
    sampler_l1: Box<[Option<(u64, Maxwell3dSamplerConfig, vk::Sampler)>; SAMPLER_L1_SLOTS]>,
    sampler_seq: u64,
    rt_upload_staging: Vec<Option<VkBufferEntry>>,
    rt_readback_staging: Vec<Option<VkBufferEntry>>,
    depth_upload_staging: Option<VkBufferEntry>,
    depth_readback_staging: Option<VkBufferEntry>,
    stencil_upload_staging: Option<VkBufferEntry>,
    stencil_readback_staging: Option<VkBufferEntry>,
    surface_readback_staging: Option<VkBufferEntry>,
    upload_arena: UploadArena,
    ubo_ring: UboRingBuffer,
    reusable_desc_pool: vk::DescriptorPool,
    reusable_desc_pool_allocs: u32,
    persistent_desc_pool: vk::DescriptorPool,
    persistent_desc_pool_allocs: u32,
    uniform_keep_cache: UniformKeepCache,
    desc_prep_scratch: descriptors::DescPrepScratch,
    desc_set_cache: DescSetCache,
    persistent_desc_cache: DescSetCache,
    active_batch_cb: Option<vk::CommandBuffer>,
    pending_cb: Option<vk::CommandBuffer>,
    pending_upload_cb: Option<vk::CommandBuffer>,
    active_render_pass: Option<ActiveRenderPassKey>,
    active_pass_fast: Option<ActivePassFastKey>,
    /// O(1) render-pass reuse fast-key `(rt_zeta_memo_id, layers, rasterizer_discard, zeta_writes)`
    /// populated when the active pass opened with a valid `rt_zeta_memo_id`.
    active_pass_memo: Option<(u64, u32, bool, bool)>,
    active_pass_wrote_zeta: bool,
    active_pass_wrote_color: bool,
    /// `(pending_reads.draw_read_gen(), resident_ssbos.draw_ssbo_gen())` already recorded into
    /// `pending_reads` on a non-RW draw, avoiding repeated `bound_ssbo_contents()` iteration.
    last_recorded_ssbo_reads: (u64, u64),
    pending_surface_clears: Vec<PendingSurfaceClear>,
    bound_graphics_pipeline: vk::Pipeline,
    bound_set0: Option<(vk::PipelineLayout, vk::DescriptorSet, u8)>,
    bound_set0_dyn_offsets: [u32; descriptors::MAX_DYNAMIC_UBOS],
    bound_heap_set: (vk::PipelineLayout, vk::DescriptorSet),
    bound_compute_pipeline: vk::Pipeline,
    bound_compute_set0: Option<(vk::PipelineLayout, vk::DescriptorSet, u8)>,
    bound_compute_set0_dyn_offsets: [u32; descriptors::MAX_DYNAMIC_UBOS],
    bound_compute_heap_set: (vk::PipelineLayout, vk::DescriptorSet),
    bound_viewport: Option<[u32; 6]>,
    bound_scissor: Option<vk::Rect2D>,
    blend_constants_dirty: bool,
    bound_depth_bias: Option<([u32; 3], bool)>,
    bound_depth_bias_zero: bool,
    bound_depth_bounds: Option<[u32; 2]>,
    bound_vbs: [Option<(vk::Buffer, u64, u64)>; 16],
    bound_ib: Option<(vk::Buffer, u64, vk::IndexType)>,
    bound_instance_id_offset: Option<(vk::PipelineLayout, u32)>,
    pending_transient: DrawTransient,
    draw_transient_scratch: Option<Box<DrawTransient>>,
    batch_retained_pipelines: FxHashSet<vk::Pipeline>,
    pending_ops: u32,
    last_submit_at: Option<std::time::Instant>,
    clock_hold: Option<crate::clock_hold::ClockHold>,
    /// Uses the device, so it ends before that goes.
    shaders_ahead: Option<ShadersAhead>,
    in_flight_batches: std::collections::VecDeque<InFlightBatch>,
    /// Cached `in_flight_batches.iter().filter_map(|b| b.ubo_ring_min_ref_abs).min()` so
    /// `ensure_ubo_ring_headroom` stays O(1) across 5M+ draws/dispatches instead of striding
    /// across `InFlightBatch` structs on every draw.
    oldest_in_flight_ubo_ref_abs: Option<u64>,
    oldest_in_flight_ubo_static_ref_abs: Option<u64>,
    oldest_in_flight_ubo_back_ref_abs: Option<u64>,
    oldest_in_flight_ubo_front_ref_abs: Option<u64>,
    free_cbs: Vec<vk::CommandBuffer>,
    free_desc_pools: Vec<vk::DescriptorPool>,
    free_persistent_desc_pools: Vec<vk::DescriptorPool>,
    pending_retired_persistent_pools: Vec<vk::DescriptorPool>,
    free_arenas: Vec<UploadArena>,
    free_transients: Vec<DrawTransient>,
    /// Images of copies that nobody uses.
    feedback_image_pool: RecentPool<PooledFeedbackImage>,
    surface_image_pool: SurfaceImagePool,
    deferred_origins: FxHashMap<u64, hand_over::DeferredOriginSlot>,
    deferred_origin_order: std::collections::VecDeque<u64>,
    deferred_origin_bytes: usize,
    deferred_rests: FxHashMap<u64, Vec<(u64, Vec<(u64, u64)>)>>,
    deferred_rests_gen: u64,
    heap_images: HeapImages,
    feedback_copy_cache: CopyCache<FeedbackCopyKey, CachedFeedbackImage>,
    mip_chain_cache: CopyCache<MipChainCacheKey, CachedMipChainImage>,
    mip_chain_l1: [Option<MipChainL1Hit>; MIP_CHAIN_L1_SLOTS],
    mip_chain_l1_next: usize,
    /// Last resolved `CachedRtZetaReqs` memo `(memo_id, topology_revision, rt_handles, rt_len, zeta_handle)`.
    last_rt_zeta_memo: Option<(
        u64,
        u64,
        [Option<ImageHandle>; MAX_COLOR_ATTACHMENTS],
        u8,
        Option<ImageHandle>,
    )>,
    depth_to_r32_pool: Vec<VkBufferEntry>,
    resident_batch_flushes: u64,
    cached_surface_snapshots: Option<(u64, SurfaceList)>,
    pending_coherence_epochs: Vec<(ImageHandle, Option<u64>)>,
    pending_coherence_stamps: Vec<(ImageHandle, Arc<[(PageIndex, ContentEpoch)]>)>,
    gpu_profiler: GpuProfiler,
    crash_trail: CrashTrail,
    pass_step: Option<Begun>,
    gpu_prof_pass_begins: u32,
    gpu_prof_pass_reuses: u32,
    cp_dirty_surfaces: FxHashSet<ImageHandle>,
    cp_dirty_ssbos: FxHashSet<u64>,
    cp_dirty_any_inline: bool,
    gfx_wrote_general_surface: bool,
    /// Resident SSBO content IDs written by graphics draws in the current pass/batch whose writes
    /// have not yet been published by a barrier (allows consecutive RW-SSBO draws to share a pass).
    gfx_dirty_ssbos: FxHashSet<u64>,
    /// Deferred `FRAGMENT_BARRIER`: only closes the active pass when a later draw in the same pass
    /// samples a bound attachment or follows shader stores.
    deferred_fragment_barrier: bool,
    /// Writes that only dispatches have waited for.
    writes_unseen_by_draws: (vk::PipelineStageFlags, vk::AccessFlags),
    pending_reads: PendingReads,
    pool: PipelineCompilePool,
    shader_builds: Arc<ShaderBuildCounters>,
    pipeline_cache_saver: PipelineCacheSaver,
    /// Single-owner zero-alloc pipeline lookup cache mirroring `pool` for standard VS+FS draws
    /// with precomputed digests (cleared before `pool.destroy_cached_pipelines` and on eviction).
    local_pipeline_slab: Vec<LocalPipelineCacheEntry>,
    local_pipeline_cache: FxHashMap<u64, Vec<usize>>,
    local_pipe_fast: Box<[LocalPipeFastSlot; LOCAL_PIPE_FAST_SLOTS]>,
    last_draw_pipe_l0: Box<[Option<LastDrawPipeL0>; DRAW_PIPE_L0_SLOTS]>,
    validated_preamble_ids: [u64; VALIDATED_PREAMBLE_SLOTS],
    last_local_pipelines: [usize; 8],
    local_pipe_count: usize,
    local_pipe_hits: u64,
    local_pipe_evicted_seen: u64,
    fence_seq: GpuFenceSeq,
    last_completed_timeline: u64,
    side_queue: Option<side_queue::SideCopyQueue>,
    zpass: ZPassCounters,
    depth_reconfigure_count: u64,
    d24_emulated_via_d32_count: u64,
    d24_early_z_unquantized_fallback_count: u64,
    oob_vertex_index_draws: u64,
    ssbo_conservative_dirty_bytes: u64,
    depth_fallback_logs: Vec<String>,
    resident_draw_scratch: Option<Box<ResidentDrawScratch>>,
    resident_compute_scratch: ResidentComputeScratch,
    list_slots: ListSlotBuffer,
    blend_constants: [f32; 4],
    depth_bias: DepthBiasParams,
    perf: Arc<Vk3dPerfAtomics>,
    deferred_vk_destroy: Option<DeferredVkDestroyHook>,
    _not_send_or_sync: PhantomData<*const ()>,
}

impl Maxwell3dVkSession {
    /// Creates a new Maxwell 3D Vulkan session owning `context` and offscreen color + D32 depth targets.
    #[expect(
        clippy::too_many_lines,
        reason = "initializes every pool and cache of the session"
    )]
    pub fn new(context: VkHeadlessContext, config: &Maxwell3dSessionConfig) -> Res<Self> {
        if config.max_compiled_pipelines == 0 {
            return Err(E::RecorderStateViolation("zero_max_compiled_pipelines"));
        }
        let device_limits = Maxwell3dDeviceLimits::from_context(&context)?;
        device_limits.require_guest_cbufs()?;
        let (render_w, render_h) = scale_session_extent(
            config.width,
            config.height,
            config.resolution_scale,
            &device_limits,
        )?;
        if !device_limits.supports_sample_count(config.sample_count, true) {
            return Err(E::UnsupportedPacket(
                "unsupported_maxwell_msaa_sample_count",
            ));
        }
        let rt_format = match config.rt_format {
            Some(rt) => rt,
            None => pixel_format_to_maxwell_rt(config.format)?,
        };
        let target = MaxwellColorTarget::create(
            &context,
            render_w,
            render_h,
            rt_format,
            config.sample_count,
        )?;
        let (_, dev) = dev_handles(&context)?;
        let depth_target = match MaxwellDepthTarget::create(
            &context,
            render_w,
            render_h,
            config.depth_format,
            config.sample_count,
        ) {
            Ok(d) => d,
            Err(e) => {
                target.destroy(dev);
                return Err(e);
            }
        };
        let vk_pipeline_cache =
            match create_vk_pipeline_cache(dev, config.initial_pipeline_cache.as_deref()) {
                Ok(c) => c,
                Err(e) => {
                    depth_target.destroy(dev);
                    target.destroy(dev);
                    return Err(e);
                }
            };
        let side_queue = {
            let (h, dev) = dev_handles(&context)?;
            h.side_queue
                .and_then(|q| side_queue::SideCopyQueue::create(dev, h.queue_family_index, q).ok())
        };
        let mut translate_config = config.translate_config.clone();
        translate_config.device_caps = device_limits.to_shader_device_caps();
        let pool = match PipelineCompilePool::new(
            (**dev).clone(),
            vk_pipeline_cache,
            device_limits,
            translate_config,
            config.depth_d24_early_z,
            config.sample_count,
            config.async_compile,
            config.worker_threads,
            config.max_prefetch_queue_depth,
            config.max_compiled_pipelines,
            Arc::clone(&config.shader_builds),
            config.kept_shaders.clone(),
        ) {
            Ok(p) => p,
            Err(e) => {
                // SAFETY: Pool initialization failed; no pipelines or workers reference `vk_pipeline_cache`.
                unsafe { dev.destroy_pipeline_cache(vk_pipeline_cache, None) };
                depth_target.destroy(dev);
                target.destroy(dev);
                return Err(e);
            }
        };
        let reusable_desc_pool = match create_reusable_descriptor_pool(dev) {
            Ok(p) => p,
            Err(e) => {
                let mut pool = pool;
                pool.shutdown_workers();
                pool.destroy_cached_pipelines(dev);
                // SAFETY: Descriptor pool initialization failed; no pipelines or workers remain.
                unsafe { dev.destroy_pipeline_cache(vk_pipeline_cache, None) };
                depth_target.destroy(dev);
                target.destroy(dev);
                return Err(e);
            }
        };
        let persistent_desc_pool = match create_persistent_descriptor_pool(dev) {
            Ok(p) => p,
            Err(e) => {
                // SAFETY: Initialization failed; no sets are in flight.
                unsafe { dev.destroy_descriptor_pool(reusable_desc_pool, None) };
                let mut pool = pool;
                pool.shutdown_workers();
                pool.destroy_cached_pipelines(dev);
                // SAFETY: Descriptor pool initialization failed; no pipelines or workers remain.
                unsafe { dev.destroy_pipeline_cache(vk_pipeline_cache, None) };
                depth_target.destroy(dev);
                target.destroy(dev);
                return Err(e);
            }
        };
        let mut d24_emulated_via_d32_count = 0u64;
        let mut depth_fallback_logs = Vec::new();
        record_depth_fallback_if_emulated(
            depth_target.emulated_d24_via_d32,
            &mut d24_emulated_via_d32_count,
            &mut depth_fallback_logs,
        );
        let mut rt_format_blend_support = [0_u8; 64];
        let rt_idx = (target.rt_format as u32).wrapping_sub(0xC0) as usize;
        if let Some(slot) = rt_format_blend_support.get_mut(rt_idx) {
            *slot = if target.supports_blend { 2 } else { 1 };
        }
        let device_local_bytes = context
            .handles()
            .map_or(0, VkContextHandles::device_local_bytes);
        let image_bytes = recent_pool::image_bytes_to_keep(device_local_bytes);
        let clock_hold = if config.hold_clock {
            let h = context.handles()?;
            // SAFETY: `physical_device` belongs to the live `instance`.
            let card = unsafe { h.instance.get_physical_device_properties(h.physical_device) };
            crate::clock_hold::ClockHold::start(card)
        } else {
            None
        };
        let crash_trail = CrashTrail::new(&context);
        Ok(Self {
            context: Some(context),
            swapchain: None,
            last_presented: LastPresentedSource::None,
            targets: vec![target],
            depth_target: Some(depth_target),
            native_width: config.width,
            native_height: config.height,
            resolution_scale: config.resolution_scale,
            sample_count: config.sample_count,
            residency_mode: config.residency_mode,
            use_general_resident_layout: config.use_general_resident_layout,
            vk_pipeline_cache,
            device_limits,
            bound_textures: textures::BoundTextureMap::new(),
            bindless_heap: None,
            astc_gpu: None,
            surface_bytes: None,
            heap_null_textures: Vec::new(),
            heap_null_sampler: vk::Sampler::null(),
            heap_sampler_pins: FxHashSet::default(),
            bindless_heap_writes: 0,
            bindless_heap_flushes: 0,
            resident_textures: FxHashMap::default(),
            resident_keys_by_content_id: FxHashMap::default(),
            resident_ssbos: ResidentSsboBuffers::default(),
            cpu_copies: cpu_copies::CpuCopiesInFlight::default(),
            present_copies: present_copies::PresentCopies::default(),
            ready_rest_copies: FxHashMap::default(),
            ready_rest_staging_pool: Vec::new(),
            hand_over_rest_history: FxHashMap::default(),
            hand_over_seq: 0,
            hand_over_created_batch: FxHashMap::default(),
            resident_texture_bytes: 0,
            resident_texture_seq: 0,
            resident_texture_evict_gen: 0,
            resident_tex_l1: vec![None; RESIDENT_TEX_L1_SLOTS].into_boxed_slice(),
            last_norm_tex_banks: [None, None],
            resolved_norm_tex_banks: (0..RESOLVED_NORM_TEX_BANK_SLOTS)
                .map(|_| None)
                .collect::<Vec<_>>()
                .into_boxed_slice(),
            texel_buffers: ResidentTexelBuffers::default(),
            resident_surfaces: ResidentSurfaceTable::from_device_local(device_local_bytes),
            rt_format_blend_support,
            format_features: FxHashMap::default(),
            compute_state: ResidentComputeState::default(),
            unkeyed_texture_seq: 0,
            sampler_cache: FxHashMap::default(),
            sampler_l1: Box::new([None; SAMPLER_L1_SLOTS]),
            sampler_seq: 0,
            rt_upload_staging: Vec::new(),
            rt_readback_staging: Vec::new(),
            depth_upload_staging: None,
            depth_readback_staging: None,
            stencil_upload_staging: None,
            stencil_readback_staging: None,
            surface_readback_staging: None,
            upload_arena: UploadArena::default(),
            ubo_ring: UboRingBuffer::new(),
            reusable_desc_pool,
            reusable_desc_pool_allocs: 0,
            persistent_desc_pool,
            persistent_desc_pool_allocs: 0,
            uniform_keep_cache: UniformKeepCache::new(),
            desc_prep_scratch: descriptors::DescPrepScratch::default(),
            desc_set_cache: DescSetCache::default(),
            persistent_desc_cache: DescSetCache::default(),
            active_batch_cb: None,
            pending_cb: None,
            pending_upload_cb: None,
            active_render_pass: None,
            active_pass_fast: None,
            active_pass_memo: None,
            active_pass_wrote_zeta: false,
            active_pass_wrote_color: false,
            last_recorded_ssbo_reads: (0, 0),
            pending_surface_clears: Vec::new(),
            bound_graphics_pipeline: vk::Pipeline::null(),
            bound_set0: None,
            bound_set0_dyn_offsets: [0; descriptors::MAX_DYNAMIC_UBOS],
            bound_heap_set: (vk::PipelineLayout::null(), vk::DescriptorSet::null()),
            bound_compute_pipeline: vk::Pipeline::null(),
            bound_compute_set0: None,
            bound_compute_set0_dyn_offsets: [0; descriptors::MAX_DYNAMIC_UBOS],
            bound_compute_heap_set: (vk::PipelineLayout::null(), vk::DescriptorSet::null()),
            bound_viewport: None,
            bound_scissor: None,
            blend_constants_dirty: true,
            bound_depth_bias: None,
            bound_depth_bias_zero: false,
            bound_depth_bounds: None,
            bound_vbs: [None; 16],
            bound_ib: None,
            bound_instance_id_offset: None,
            pending_transient: DrawTransient::empty(),
            draw_transient_scratch: Some(Box::new(DrawTransient::empty())),
            batch_retained_pipelines: FxHashSet::default(),
            pending_ops: 0,
            last_submit_at: None,
            clock_hold,
            shaders_ahead: None,
            in_flight_batches: std::collections::VecDeque::new(),
            oldest_in_flight_ubo_ref_abs: None,
            oldest_in_flight_ubo_static_ref_abs: None,
            oldest_in_flight_ubo_back_ref_abs: None,
            oldest_in_flight_ubo_front_ref_abs: None,
            free_cbs: Vec::new(),
            free_desc_pools: Vec::new(),
            free_persistent_desc_pools: Vec::new(),
            pending_retired_persistent_pools: Vec::new(),
            free_arenas: Vec::new(),
            free_transients: Vec::new(),
            feedback_image_pool: RecentPool::new(MAX_FREE_COPY_IMAGES, image_bytes),
            surface_image_pool: SurfaceImagePool::new(image_bytes),
            deferred_origins: FxHashMap::default(),
            deferred_origin_order: std::collections::VecDeque::new(),
            deferred_origin_bytes: 0,
            deferred_rests: FxHashMap::default(),
            deferred_rests_gen: 0,
            heap_images: HeapImages::default(),
            feedback_copy_cache: CopyCache::new(MAX_COPIES, MAX_COPY_BYTES),
            mip_chain_cache: CopyCache::new(MAX_COPIES, MAX_COPY_BYTES),
            mip_chain_l1: std::array::from_fn(|_| None),
            mip_chain_l1_next: 0,
            last_rt_zeta_memo: None,
            depth_to_r32_pool: Vec::new(),
            resident_batch_flushes: 0,
            cached_surface_snapshots: None,
            pending_coherence_epochs: Vec::new(),
            pending_coherence_stamps: Vec::new(),
            gpu_profiler: GpuProfiler::new(config.gpu_profile.clone()),
            crash_trail,
            pass_step: None,
            gpu_prof_pass_begins: 0,
            gpu_prof_pass_reuses: 0,
            cp_dirty_surfaces: FxHashSet::default(),
            cp_dirty_ssbos: FxHashSet::default(),
            cp_dirty_any_inline: false,
            gfx_wrote_general_surface: false,
            gfx_dirty_ssbos: FxHashSet::default(),
            deferred_fragment_barrier: false,
            writes_unseen_by_draws: Default::default(),
            pending_reads: PendingReads::default(),
            pool,
            pipeline_cache_saver: PipelineCacheSaver::new(config.shader_builds.snapshot().built),
            shader_builds: Arc::clone(&config.shader_builds),
            local_pipeline_slab: Vec::new(),
            local_pipeline_cache: FxHashMap::default(),
            local_pipe_fast: Box::new([LocalPipeFastSlot::EMPTY; LOCAL_PIPE_FAST_SLOTS]),
            last_draw_pipe_l0: Box::new([None; DRAW_PIPE_L0_SLOTS]),
            validated_preamble_ids: [0; VALIDATED_PREAMBLE_SLOTS],
            last_local_pipelines: [usize::MAX; 8],
            local_pipe_count: 0,
            local_pipe_hits: 0,
            local_pipe_evicted_seen: 0,
            fence_seq: GpuFenceSeq::ZERO,
            last_completed_timeline: 0,
            side_queue,
            zpass: ZPassCounters::default(),
            depth_reconfigure_count: 0,
            d24_emulated_via_d32_count,
            d24_early_z_unquantized_fallback_count: 0,
            oob_vertex_index_draws: 0,
            ssbo_conservative_dirty_bytes: 0,
            depth_fallback_logs,
            resident_draw_scratch: Some(Box::new(ResidentDrawScratch::default())),
            resident_compute_scratch: ResidentComputeScratch::default(),
            list_slots: ListSlotBuffer::default(),
            blend_constants: [0.0; 4],
            depth_bias: DepthBiasParams::default(),
            perf: Arc::new(Vk3dPerfAtomics::default()),
            deferred_vk_destroy: None,
            _not_send_or_sync: PhantomData,
        })
    }

    pub(crate) fn set_perf_atomics(&mut self, perf: Arc<Vk3dPerfAtomics>) {
        self.perf = perf;
    }

    pub(crate) fn set_deferred_vk_destroy(&mut self, hook: Option<DeferredVkDestroyHook>) {
        self.deferred_vk_destroy = hook;
    }

    pub(crate) fn set_shared_image_id(&mut self, shared: Arc<AtomicU64>) {
        self.resident_surfaces.set_shared_image_id(shared);
    }

    /// Publishes disjoint slices of the persistent `UboRingBuffer` to `shared_back` (`gpu-back`)
    /// and `shared_front` (`gpu-front`) so streaming UBOs write directly into GPU-visible memory
    /// without `Arc` staging or worker-side `memcpy`.
    pub(crate) fn attach_direct_ubo_rings(
        &mut self,
        shared_back: Arc<crate::upload_arena::SharedDirectUboRing>,
        shared_front: Arc<crate::upload_arena::SharedDirectUboRing>,
    ) {
        if let Some(ctx) = self.context.as_ref() {
            let align = self
                .device_limits
                .effective_ubo_offset_align()
                .max(u64::from(self.device_limits.effective_ssbo_offset_align()));
            let max_range = self.device_limits.max_uniform_buffer_range;
            self.ubo_ring
                .init_and_publish_direct(ctx, align, max_range, shared_back, shared_front);
        }
    }

    #[must_use]
    pub const fn sample_count(&self) -> Maxwell3dSampleCount {
        self.sample_count
    }

    /// Cumulative resident command-buffer batch flushes submitted by this session.
    #[must_use]
    pub(crate) const fn resident_batch_flushes(&self) -> u64 {
        self.resident_batch_flushes
    }

    /// Native guest target dimensions `(width, height)` configured on this session.
    #[must_use]
    pub const fn native_extent(&self) -> (u32, u32) {
        (self.native_width, self.native_height)
    }

    /// Internal scaled render target dimensions `(width, height)` allocated in Vulkan.
    #[must_use]
    pub fn render_extent(&self) -> (u32, u32) {
        self.targets
            .first()
            .map_or((self.native_width, self.native_height), |t| {
                (t.width, t.height)
            })
    }

    /// Active internal rendering [`ResolutionScale`].
    #[must_use]
    pub const fn resolution_scale(&self) -> ResolutionScale {
        self.resolution_scale
    }

    #[must_use]
    pub const fn async_compile_mode(&self) -> AsyncPipelineCompileMode {
        self.pool.mode()
    }

    #[must_use]
    pub fn pipeline_cache_hits(&self) -> u64 {
        self.pool.cache_hits().saturating_add(self.local_pipe_hits)
    }

    #[must_use]
    pub fn pipelines_evicted(&self) -> u64 {
        self.pool.pipelines_evicted()
    }

    /// Number of times the offscreen depth-stencil attachment was recreated via reconfiguration.
    #[must_use]
    pub const fn depth_reconfigure_count(&self) -> u64 {
        self.depth_reconfigure_count
    }

    /// Returns `true` when the active offscreen depth target emulates `D24UnormS8Uint` via
    /// `VK_FORMAT_D32_SFLOAT_S8_UINT`.
    #[must_use]
    pub fn is_d24_emulated_via_d32(&self) -> bool {
        self.depth_target
            .as_ref()
            .is_some_and(|d| d.emulated_d24_via_d32)
    }

    /// Number of times this session created an offscreen `D24UnormS8Uint` target emulated via
    /// `VK_FORMAT_D32_SFLOAT_S8_UINT` (initial creation plus reconfigurations).
    #[must_use]
    pub const fn d24_emulated_via_d32_count(&self) -> u64 {
        self.d24_emulated_via_d32_count
    }

    /// Number of times `mandated_early_z` omitted synthetic UNORM24 `FragDepth` quantization
    /// on an emulated `D24UnormS8Uint` -> `D32_SFLOAT_S8_UINT` target.
    #[must_use]
    pub const fn d24_early_z_unquantized_fallback_count(&self) -> u64 {
        self.d24_early_z_unquantized_fallback_count
    }

    /// Cumulative bytes conservatively marked dirty by `ReadWrite` SSBO draw readbacks (`#241`).
    #[must_use]
    pub const fn ssbo_conservative_dirty_bytes(&self) -> u64 {
        self.ssbo_conservative_dirty_bytes
    }

    /// Cumulative draws with OOB vertex or index buffers tolerated via zero-padding / `robustBufferAccess`.
    #[must_use]
    pub const fn oob_vertex_index_draws(&self) -> u64 {
        self.oob_vertex_index_draws
    }
    /// Bytes of the device's `DEVICE_LOCAL` heaps (`0` before the context exists).
    pub(crate) fn device_local_bytes(&self) -> u64 {
        self.context
            .as_ref()
            .and_then(|ctx| ctx.handles().ok())
            .map_or(0, VkContextHandles::device_local_bytes)
    }

    /// Returns a shared handle to the active Vulkan device so the worker can borrow `&ash::Device`
    /// across draws and compute dispatches without per-draw `Arc::clone` atomic traffic.
    #[must_use]
    pub(crate) fn device_arc(&self) -> Option<Arc<ash::Device>> {
        self.context
            .as_ref()
            .and_then(|ctx| dev_handles(ctx).ok())
            .map(|(_, dev)| Arc::clone(dev))
    }

    /// Returns the physical-device limits snapshot captured at session creation.
    #[must_use]
    pub const fn device_limits(&self) -> Maxwell3dDeviceLimits {
        self.device_limits
    }

    pub(crate) fn compute_device_limits(&self) -> crate::kepler_compute_sink::ComputeDeviceLimits {
        if let Some(ctx) = self.context.as_ref()
            && let Ok(h) = ctx.handles()
        {
            // SAFETY: `h.instance` and `h.physical_device` are live Vulkan handles.
            let props = unsafe { h.instance.get_physical_device_properties(h.physical_device) };
            crate::kepler_compute_sink::ComputeDeviceLimits::from_vk_limits(
                &props.limits,
                ctx.sampler_mirror_clamp_to_edge_enabled(),
                ctx.sampler_filter_minmax_enabled(),
                self.device_limits.storage_image_extended_formats,
                self.device_limits.min_subgroup_size,
                self.device_limits.subgroup_size,
                self.device_limits.subgroup_supported_operations,
                self.device_limits.subgroup_supported_stages,
            )
        } else {
            crate::kepler_compute_sink::ComputeDeviceLimits::default()
        }
    }

    /// Canonical single-line diagnostic logs recorded when depth format emulation activated
    /// (deduplicated to bound session memory).
    #[must_use]
    pub fn depth_fallback_logs(&self) -> &[String] {
        &self.depth_fallback_logs
    }

    /// Sets the dynamic Vulkan blend constant color (`vkCmdSetBlendConstants`) for subsequent draws.
    pub fn set_blend_constants(&mut self, rgba: [f32; 4]) {
        if self.blend_constants[0].to_bits() != rgba[0].to_bits()
            || self.blend_constants[1].to_bits() != rgba[1].to_bits()
            || self.blend_constants[2].to_bits() != rgba[2].to_bits()
            || self.blend_constants[3].to_bits() != rgba[3].to_bits()
        {
            self.blend_constants = rgba;
            self.blend_constants_dirty = true;
        }
    }

    /// Sets the dynamic Vulkan depth bias parameters (`vkCmdSetDepthBias`) for subsequent draws.
    pub const fn set_depth_bias(&mut self, bias: DepthBiasParams) {
        self.depth_bias = bias;
    }

    #[must_use]
    pub fn pipeline_cache_misses(&self) -> u64 {
        self.pool.cache_misses()
    }

    #[must_use]
    pub fn async_prefetches_completed(&self) -> u64 {
        self.pool.async_prefetches_completed()
    }

    #[must_use]
    pub fn async_waits_on_inflight(&self) -> u64 {
        self.pool.async_waits_on_inflight()
    }

    #[must_use]
    pub fn prefetch_queue_full_drops(&self) -> u64 {
        self.pool.prefetch_queue_full_drops()
    }

    #[must_use]
    pub fn pipeline_cache_len(&self) -> usize {
        self.pool.ready_pipeline_count()
    }

    /// Enqueues a non-blocking background pipeline compilation when `async_pipeline_compile=graphics`.
    pub fn prefetch_pipeline(&self, req: PipelineCompileRequest) -> Res<()> {
        let ctx = self.context.as_ref().ok_or_else(finished_err)?;
        let supports_blend =
            verify_color_target_format_supported(ctx, map_rt_format_to_vk(req.target_format))?;
        validate_rt_blend_support(req.blend_state.enable, req.target_format, supports_blend)?;
        self.pool.prefetch(req)
    }

    /// Keeps what the card was doing, for the closing lines of the log.
    pub(crate) fn report_lost_device(&mut self) {
        if let Some(ctx) = self.context.as_ref() {
            self.crash_trail.report_loss(ctx);
        }
    }

    /// Shows the driver the shaders of earlier runs on a thread of their own.
    pub(crate) fn show_shaders_ahead(&mut self, known: Arc<crate::ShaderDiskCache>) -> Res<()> {
        let ctx = self.context.as_ref().ok_or_else(finished_err)?;
        let dev = Arc::clone(dev_handles(ctx)?.1);
        self.shaders_ahead = ShadersAhead::start(dev, known);
        Ok(())
    }

    /// Returns the physical-device identity (`vendor_id`, `device_id`, `pipeline_cache_uuid`)
    /// used to validate persisted disk `VkPipelineCache` blobs.
    pub fn pipeline_cache_identity(&self) -> Res<PipelineCacheIdentity> {
        let ctx = self.context.as_ref().ok_or_else(finished_err)?;
        PipelineCacheIdentity::from_context(ctx)
    }

    /// Exports the driver `VkPipelineCache` binary blob for future disk-cache persistence.
    pub fn export_pipeline_cache_bytes(&self) -> Res<Vec<u8>> {
        let ctx = self.context.as_ref().ok_or_else(finished_err)?;
        let (_, dev) = dev_handles(ctx)?;
        // SAFETY: `dev` and `self.vk_pipeline_cache` are live handles.
        unsafe { dev.get_pipeline_cache_data(self.vk_pipeline_cache) }
            .map_err(|e| vk_err("vkGetPipelineCacheData", e))
    }

    /// Returns a snapshot of Vulkan Validation Layer counts and messages.
    pub fn validation_report(&self) -> Res<ValidationReport> {
        let ctx = self.context.as_ref().ok_or_else(finished_err)?;
        Ok(ctx.validation_report())
    }

    /// Vulkan instance of this session, while its context is alive.
    pub(crate) fn vk_instance(&self) -> Option<&ash::Instance> {
        self.context
            .as_ref()
            .and_then(crate::VkHeadlessContext::raw_instance)
    }

    fn destroy_child_handles(&mut self) -> WaitOutcome {
        self.ubo_ring.revoke_direct();
        let deferred_vk_destroy = self.deferred_vk_destroy.take();
        self.shaders_ahead = None;
        let _ = self.flush_pending_batch();
        // Drain all deferred Vulkan handle destructions BEFORE touching `VkMemoryPool` or
        // `VkDevice`, so `viberden-vk-drop` holds zero references to device handles on teardown.
        if let Some(hook) = deferred_vk_destroy {
            (hook.flush)();
        }
        // Strictly join all background compile workers BEFORE touching any Vulkan handles.
        self.pool.shutdown_workers();
        self.pipeline_cache_saver.wait();
        let Some(ctx) = self.context.as_ref() else {
            return WaitOutcome::Completed;
        };
        let leftover_transient =
            std::mem::replace(&mut self.pending_transient, DrawTransient::empty());
        leftover_transient.destroy(ctx);
        self.batch_retained_pipelines.clear();
        if let Some(ref mut scratch) = self.draw_transient_scratch {
            scratch.destroy_contents(ctx);
        }
        let Ok((_, dev)) = dev_handles(ctx) else {
            return WaitOutcome::Completed;
        };
        // SAFETY: Single-owner shutdown drain before destroying cached pipelines, cache, and target.
        let outcome = classify_wait_result("vkDeviceWaitIdle", unsafe { dev.device_wait_idle() });
        if matches!(outcome, WaitOutcome::StillInFlight(_)) {
            return outcome;
        }
        if let Some(mut sc) = self.swapchain.take()
            && let Err(err) = sc.teardown_handles_after_device_idle(ctx)
        {
            return WaitOutcome::StillInFlight(err);
        }
        self.local_pipeline_cache.clear();
        self.local_pipeline_slab.clear();
        self.local_pipe_fast.fill(LocalPipeFastSlot::EMPTY);
        self.last_draw_pipe_l0.fill(None);
        self.last_local_pipelines = [usize::MAX; 8];
        self.local_pipe_count = 0;
        self.pool.destroy_cached_pipelines(dev);
        self.zpass.destroy(ctx, dev);
        if let Some(sq) = self.side_queue.take() {
            sq.destroy(dev);
        }
        self.uniform_keep_cache.clear();
        self.desc_set_cache.clear();
        self.persistent_desc_cache.clear();
        if self.reusable_desc_pool != vk::DescriptorPool::null() {
            let desc_pool =
                std::mem::replace(&mut self.reusable_desc_pool, vk::DescriptorPool::null());
            // SAFETY: Device is idle and all command buffers referencing `desc_pool` have completed.
            unsafe { dev.destroy_descriptor_pool(desc_pool, None) };
        }
        if self.persistent_desc_pool != vk::DescriptorPool::null() {
            let desc_pool =
                std::mem::replace(&mut self.persistent_desc_pool, vk::DescriptorPool::null());
            // SAFETY: Device is idle and all command buffers referencing `desc_pool` have completed.
            unsafe { dev.destroy_descriptor_pool(desc_pool, None) };
        }
        for pool in self.pending_retired_persistent_pools.drain(..) {
            if pool != vk::DescriptorPool::null() {
                // SAFETY: Device is idle.
                unsafe { dev.destroy_descriptor_pool(pool, None) };
            }
        }
        for pool in self.free_persistent_desc_pools.drain(..) {
            if pool != vk::DescriptorPool::null() {
                // SAFETY: Device is idle.
                unsafe { dev.destroy_descriptor_pool(pool, None) };
            }
        }
        std::mem::take(&mut self.upload_arena).destroy(ctx);
        std::mem::take(&mut self.ubo_ring).destroy(ctx);
        self.oldest_in_flight_ubo_ref_abs = None;
        self.oldest_in_flight_ubo_static_ref_abs = None;
        for batch in self.in_flight_batches.drain(..) {
            batch.transient.destroy(ctx);
            if let Some(pool) = batch.desc_pool
                && pool != vk::DescriptorPool::null()
            {
                // SAFETY: Device is idle.
                unsafe { dev.destroy_descriptor_pool(pool, None) };
            }
            for pool in batch.retired_persistent_pools {
                if pool != vk::DescriptorPool::null() {
                    // SAFETY: Device is idle.
                    unsafe { dev.destroy_descriptor_pool(pool, None) };
                }
            }
            if let Some(arena) = batch.upload_arena {
                arena.destroy(ctx);
            }
        }
        self.free_cbs.clear();
        for pool in self.free_desc_pools.drain(..) {
            if pool != vk::DescriptorPool::null() {
                // SAFETY: Device is idle.
                unsafe { dev.destroy_descriptor_pool(pool, None) };
            }
        }
        for arena in self.free_arenas.drain(..) {
            arena.destroy(ctx);
        }
        for transient in self.free_transients.drain(..) {
            transient.destroy(ctx);
        }
        if self.vk_pipeline_cache != vk::PipelineCache::null() {
            let cache = std::mem::replace(&mut self.vk_pipeline_cache, vk::PipelineCache::null());
            // SAFETY: Device is idle, all workers are joined, and all pipelines are destroyed.
            unsafe { dev.destroy_pipeline_cache(cache, None) };
        }
        self.bound_textures.clear();
        self.last_norm_tex_banks = [None, None];
        for slot in self.resolved_norm_tex_banks.iter_mut() {
            *slot = None;
        }
        if let Some(mut heap) = self.bindless_heap.take() {
            heap.destroy(ctx);
        }
        if let Some(astc_gpu) = self.astc_gpu.take() {
            astc_gpu.destroy(ctx);
        }
        if let Some(pass) = self.surface_bytes.take() {
            pass.destroy(ctx, dev);
        }
        for tex in std::mem::take(&mut self.heap_null_textures) {
            tex.destroy(ctx);
        }
        if self.heap_null_sampler != vk::Sampler::null() {
            // SAFETY: Device is idle and the heap that referenced the sampler is destroyed.
            unsafe { dev.destroy_sampler(self.heap_null_sampler, None) };
            self.heap_null_sampler = vk::Sampler::null();
        }
        self.heap_sampler_pins.clear();
        for (_, entry) in std::mem::take(&mut self.resident_textures) {
            entry.image.destroy(ctx);
        }
        self.gpu_profiler.destroy(dev);
        self.crash_trail.destroy(ctx);
        self.resident_ssbos.destroy(ctx);
        self.list_slots.destroy(ctx);
        self.cpu_copies.destroy(ctx);
        self.present_copies.destroy(ctx);
        for (_, ready) in std::mem::take(&mut self.ready_rest_copies) {
            ready.staging.destroy(ctx);
        }
        for buf in std::mem::take(&mut self.ready_rest_staging_pool) {
            buf.destroy(ctx);
        }
        self.hand_over_rest_history.clear();
        self.hand_over_created_batch.clear();
        self.texel_buffers.destroy(ctx);
        self.compute_state.destroy(ctx, dev);
        for cached in self.feedback_copy_cache.remove_all(|_| true) {
            cached.fb.destroy(ctx);
        }
        for slot in &mut self.mip_chain_l1 {
            *slot = None;
        }
        for cached in self.mip_chain_cache.remove_all(|_| true) {
            cached.fb.destroy(ctx);
        }
        for fb in self.feedback_image_pool.take_all() {
            fb.destroy(ctx);
        }
        self.surface_image_pool.destroy(ctx);
        self.heap_images.destroy(ctx);
        for buf in std::mem::take(&mut self.depth_to_r32_pool) {
            buf.destroy(ctx);
        }
        self.resident_texture_bytes = 0;
        self.resident_keys_by_content_id.clear();
        self.deferred_rests.clear();
        self.deferred_rests_gen = self.deferred_rests_gen.wrapping_add(1);
        self.deferred_origin_order.clear();
        self.deferred_origin_bytes = 0;
        for (_, slot) in std::mem::take(&mut self.deferred_origins) {
            slot.entry.destroy(ctx);
        }
        self.resident_surfaces.destroy(ctx);
        self.sampler_l1.fill(None);
        for (_, entry) in std::mem::take(&mut self.sampler_cache) {
            // SAFETY: Device is idle and all command buffers referencing `sampler` have completed.
            unsafe { dev.destroy_sampler(entry.sampler, None) };
        }
        for slot in self
            .rt_upload_staging
            .drain(..)
            .chain(self.rt_readback_staging.drain(..))
            .flatten()
        {
            slot.destroy(ctx);
        }
        if let Some(buf) = self.depth_upload_staging.take() {
            buf.destroy(ctx);
        }
        if let Some(buf) = self.depth_readback_staging.take() {
            buf.destroy(ctx);
        }
        if let Some(buf) = self.stencil_upload_staging.take() {
            buf.destroy(ctx);
        }
        if let Some(buf) = self.stencil_readback_staging.take() {
            buf.destroy(ctx);
        }
        if let Some(buf) = self.surface_readback_staging.take() {
            buf.destroy(ctx);
        }
        if let Some(depth) = self.depth_target.take() {
            depth.destroy(dev);
        }
        for target in std::mem::take(&mut self.targets) {
            target.destroy(dev);
        }
        outcome
    }

    /// Destroys all Maxwell 3D handles, closes `VkHeadlessContext`, and fails closed on validation errors/leaks.
    pub fn finish(mut self) -> Res<ValidationReport> {
        let outcome = self.destroy_child_handles();
        let mut ctx = self.context.take().ok_or_else(finished_err)?;
        match outcome {
            WaitOutcome::Completed => {
                ctx.destroy_handles_after_idle();
                ctx.finish()
            }
            WaitOutcome::DeviceLost => {
                ctx.destroy_handles_after_idle();
                Err(vk_err("vkDeviceWaitIdle", vk::Result::ERROR_DEVICE_LOST))
            }
            WaitOutcome::StillInFlight(err) => {
                ctx.abandon_in_flight();
                Err(err)
            }
        }
    }
    /// Queries live per-process `DEVICE_LOCAL` VRAM usage via `VK_EXT_memory_budget`.
    pub(crate) fn query_vram_usage(&self) -> Option<crate::VramUsageSnapshot> {
        self.context
            .as_ref()
            .and_then(VkHeadlessContext::query_vram_usage)
    }

    pub(crate) fn vram_holders(&self) -> crate::VramHolders {
        let bytes = |parts: &[usize]| parts.iter().map(|&part| part as u64).sum::<u64>();
        crate::VramHolders {
            textures: bytes(&[self.resident_texture_bytes]),
            surfaces: bytes(&[self.resident_surfaces.total_bytes()]),
            buffers: self
                .resident_ssbos
                .bytes()
                .saturating_add(self.texel_buffers.bytes()),
            copies: bytes(&[
                self.feedback_copy_cache.bytes(),
                self.mip_chain_cache.bytes(),
            ]),
            spare_images: bytes(&[
                self.feedback_image_pool.bytes(),
                self.surface_image_pool.bytes(),
            ]),
            unused_parts: self
                .context
                .as_ref()
                .and_then(|ctx| ctx.handles().ok())
                .map_or(0, |handles| {
                    let pool = handles.memory_pool.lock();
                    pool.unwrap_or_else(PoisonError::into_inner)
                        .unused_on_card()
                }),
        }
    }
}

impl fmt::Debug for Maxwell3dVkSession {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Maxwell3dVkSession")
            .field("active", &self.context.is_some())
            .field("cache_hits", &self.pipeline_cache_hits())
            .field("cache_misses", &self.pipeline_cache_misses())
            .field("cache_len", &self.pipeline_cache_len())
            .field(
                "depth_vk_format",
                &self.depth_target.as_ref().map(|d| d.vk_format),
            )
            .field("d24_emulated_via_d32", &self.is_d24_emulated_via_d32())
            .finish_non_exhaustive()
    }
}

impl Drop for Maxwell3dVkSession {
    fn drop(&mut self) {
        let outcome = self.destroy_child_handles();
        if let Some(ctx) = self.context.as_mut() {
            match outcome {
                WaitOutcome::Completed | WaitOutcome::DeviceLost => {
                    ctx.destroy_handles_after_idle();
                }
                WaitOutcome::StillInFlight(_) => ctx.abandon_in_flight(),
            }
        }
    }
}

#[cfg(test)]
mod tests;
