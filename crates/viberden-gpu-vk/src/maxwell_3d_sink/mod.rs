#![forbid(unsafe_code)]

//! Safe `Send` [`Maxwell3dDrawSink`] bridging pure Layer 1 [`viberden_gpu_core::MaxwellChannelExecutor`]
//! to a lazily spawned single-owner Vulkan 1.3 [`Maxwell3dVkSession`] thread
//! (`docs/architecture.md` §3, §8.1, §8.3).
//!
//! This module contains zero `unsafe` code; all Vulkan FFI stays isolated on the dedicated owner
//! thread inside [`Maxwell3dVkSession`].

mod bindless_heap;
mod blit;
mod cbufs;
mod clear;
mod compute;
mod descriptor_cache;
mod dirty_ssbo;
mod draw;
mod geometry;
mod handles;
mod ranges;
mod residency;
mod shader_code;
mod ssbo_cache;
mod ssbos;
mod state;
mod storage_images;
mod surface_io;
mod texture_cache;
mod textures;
mod tic;
mod translate;
mod worker;

use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::mpsc::SyncSender;
use std::sync::{Arc, Mutex, PoisonError, mpsc};
use std::time::Instant;
use std::{fmt, thread};

use viberden_gpu_core::maxwell::{
    GpuExecError, GpuMemoryBus, Maxwell2dBlitOp, Maxwell3dClearSnapshot, Maxwell3dDrawSink,
    Maxwell3dDrawSnapshot, Maxwell3dRenderTarget, Maxwell3dSurfaceLayout, Maxwell3dVertexAttrib,
    Maxwell3dWindowOriginMode, NativeRootTables,
};
use viberden_hw_spec::maxwell::MaxwellRtFormat;
use viberden_policy::{
    AstcDecodeMode, FeedbackBarrierMode, GpuProfileConfig, GpuResidencyMode, PageRewatchMode,
    PolicySet,
};
use viberden_session::{DisplayConfig, ResolutionScale, VSyncMode};
use viberden_shader::{
    DeviceCaps as ShaderDeviceCaps, MAXWELL_HEADER_BYTES, MaxwellHeader, ShaderBytecodeDigest,
    ShaderCacheKey, ShaderStage, SsboBinding, TranslateConfig, TranslateResult, XfbConfig,
    XfbVarying,
};
use viberden_types::{ByteLen, ContentEpoch, GpuVAddr, PageIndex, WorkSeq};

use crate::cache_budget::CacheBudget;
use crate::fermi_2d_sink::{
    compute_fermi2d_blit_regions, map_fermi2d_format_to_vk, validate_fermi2d_format_class_pair,
};
use crate::maxwell_3d::{
    DirtySurfaceRanges, MAX_COLOR_ATTACHMENTS, Maxwell3dClearColor, Maxwell3dScissor,
    Maxwell3dTopology, Maxwell3dVertexLayout, ResidentComputeReq, ResidentRtAttachmentReq,
    ResidentSurfaceSnapshot, ResidentTexBinding, Vk3dPerfAtomics, Vk3dPerfSnapshot,
    XfbBufferTarget,
};
use crate::maxwell_3d_pool::ShaderBuildCounters;
use crate::maxwell_3d_state::{BlendState, Maxwell3dSampleCount, RasterizerState, StencilState};
use crate::rdc_capture::RdcCapture;
use crate::resident_surfaces::{
    DirtySurfaceIndex, FxHashMap, FxHashSet, ResidentSurfaceKey, ranges_overlap,
};
use crate::window_presenter::SwapchainPresentStats;
use crate::{ValidationReport, VkBackendError};

use bindless_heap::{CachedBindlessHeapState, fetch_bindless_heap};
use cbufs::{CbufReadCache, fetch_all_draw_cbufs_cached};
use clear::{
    clear_color_mask, clear_without_missing_aspects, slice_rt_for_clear_layer,
    slice_zeta_for_clear_layer,
};
use descriptor_cache::DescriptorPoolCache;
pub(crate) use descriptor_cache::tic_raw_address_is_unmapped;
use dirty_ssbo::{DirtySsboIndex, merge_pending_overlays};
use draw::{LastDrawShadersCache, RtZetaMemo, StageTexBankMemo};
use geometry::{GeomBufferCache, fetch_draw_vertex_buffers, resolve_worker_draw_kind};
pub use handles::{
    EarlySsboLandCallback, ResidentLandCommitFn, ResidentRearmFn, VkMaxwell3dLandHandle,
    VkMaxwell3dPresentHandle,
};
use ranges::{PhysRangeCache, effective_mapping_epochs, gpu_ranges_alias};
pub(crate) use shader_code::ShaderBytecodeCache;
#[cfg(test)]
pub(crate) use shader_code::fetch_maxwell_sass_bundles;
pub use shader_code::{
    MAX_SHADER_CODE_BYTES, fetch_ampere_shader_bytecode, fetch_maxwell_shader_bytecode,
};
use shader_code::{empty_ampere_fragment_shader, empty_fragment_shader};
pub(crate) use ssbo_cache::SsboContentCache;
use ssbo_cache::record_ssbo_bind_range_cap_hit;
use ssbos::{
    FetchedDrawSsbos, fetch_all_draw_ssbos_recorded_into, trim_greedy_draw_ssbos_against_non_ssbos,
};
pub(crate) use ssbos::{
    SsboBytes, SsboRangeOwner, SsboWritebackEntry, StageSsboAcc, fetch_stage_ssbos_with_cache,
    find_overlapping_writable_alias_pair, for_each_changed_byte_span, record_ssbo_alias_reject,
    trim_overcap_ssbo_cluster_tails,
};
#[cfg(test)]
pub(crate) use ssbos::{
    fetch_stage_ssbos, reject_overlapping_writable_ssbos, reject_overlapping_writable_ssbos_diag,
};
#[cfg(test)]
pub(crate) use state::classify_zeta_msaa_scale;
use state::{
    DEPTH_ONLY_COLOR_FORMAT, is_emulated_topology, map_draw_alpha_test, map_draw_blend_states_into,
    map_draw_depth_state, map_draw_rasterizer_state, map_draw_scissor, map_draw_stencil_state,
    map_maxwell_vertex_layout_for_inputs_into, resolve_draw_rasterizer_and_bias,
    resolve_draw_viewport, resolve_fixed_point_size_bits,
    resolve_lower_left_frag_coord_height_bits, validate_zeta_capabilities,
};
pub use state::{
    map_maxwell_blend_factor, map_maxwell_blend_op, map_maxwell_compare_op, map_maxwell_cull_face,
    map_maxwell_front_face, map_maxwell_rt_format, map_maxwell_stencil_op, map_maxwell_topology,
    map_maxwell_vertex_format, map_maxwell_vertex_layout, map_maxwell_vertex_layout_for_inputs,
    map_maxwell_viewport, resolve_msaa_sample_count,
};
use storage_images::{
    check_cross_class_storage_image_aliases_with_extra_tex,
    fetch_all_draw_storage_images_with_gob_swap, write_storage_image_readbacks_to_bus_gob_swap,
};
use surface_io::{
    decode_supported_zeta_format, fetch_initial_zeta_for_draw, read_all_rt_pixels,
    rt_pixel_width_and_format, write_draw_readbacks_to_bus_gob_swap,
};
pub use surface_io::{
    read_rt_pixels_from_bus, read_rt_pixels_with_swizzled, read_zeta_d32_from_bus,
    write_rt_readback_to_bus, write_rt_readback_with_swizzled, write_zeta_d32_to_bus,
};
use texture_cache::{DrawScratchBuffers, RegionEpochs, TextureDecodeCache};
pub use textures::fetch_maxwell_textures_2d;
use textures::{
    compute_integer_tex_masks, compute_sampled_buffer_tex_masks, compute_unnormalized_tex_masks,
    fetch_all_draw_textures_2d,
};
pub(crate) use textures::{is_sint_vk_format, is_uint_vk_format};
pub use tic::{DecodedTexture2d, MAX_ASTC_DECODED_SURFACE_BYTES};
pub(crate) use tic::{
    TicDecodedData, build_sampler_from_tsc, check_surface_limit,
    compute_block_linear_mip_layout_with_tile_width, decode_tic_metadata_only,
    decode_tic_metadata_with_format, format_tic_unmapped_diagnostic,
    read_tic_texture_data_with_gob_swap_diag, retarget_decoded_texture, tic_format_info,
};
pub use translate::ShaderDumpTarget;
pub(crate) use translate::fnv1a64;
pub(crate) use worker::CbufData;
use worker::{
    ActiveSessionKey, COMPUTE_REQ_BATCH_XFER, CachedDrawPreamblePayload, CachedShaderTranslation,
    CbufArcPool, ComputeReqPool, DRAW_REQ_BATCH_XFER, DrawReqPool, LastDrawPreambleCache,
    MAX_RECYCLED_CBUF_ARCS, MAX_RECYCLED_COMPUTE_REQS, MAX_RECYCLED_DRAW_REQS,
    MAX_RECYCLED_PREAMBLE_ARCS, OptionalDrawStages, PendingAsyncMsgs, PreambleArcPool,
    ResidentDrawInputs, WorkerDrawReq, WorkerHandle, WorkerMsg, WorkerResidentDrawReq,
    WorkerSsboSlice, WorkerState, compute_stream_attr_ends,
};

/// Transform feedback layout and its `(buffer, address, size)` targets.
type TransformFeedback = (Option<Arc<XfbConfig>>, Vec<(u8, GpuVAddr, u32)>);

/// Bytecode of a stage and its translation.
type TranslatedStage = (Arc<[u8]>, Arc<TranslateResult>);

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

impl VkMaxwell3dSink {
    fn next_work_seq(&mut self) -> WorkSeq {
        let next = self.work_seq.get().wrapping_add(1).max(1);
        self.work_seq = WorkSeq::new(next);
        self.work_seq
    }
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

#[cfg(test)]
mod tests;
