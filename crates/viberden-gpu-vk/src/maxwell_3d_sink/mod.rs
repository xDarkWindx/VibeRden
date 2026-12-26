#![forbid(unsafe_code)]

//! Safe `Send` [`Maxwell3dDrawSink`] bridging pure Layer 1 [`viberden_gpu_core::MaxwellChannelExecutor`]
//! to a lazily spawned single-owner Vulkan 1.3 [`Maxwell3dVkSession`] thread
//! (`docs/architecture.md` §3, §8.1, §8.3).
//!
//! This module contains zero `unsafe` code; all Vulkan FFI stays isolated on the dedicated owner
//! thread inside [`Maxwell3dVkSession`].

mod bindless_heap;
mod blit;
mod by_draw_state;
mod captures;
mod cbufs;
mod clear;
mod compute;
mod compute_ssbos;
mod cpu_copies;
mod data_stage;
mod descriptor_cache;
mod dirty_records;
mod dirty_ssbo;
mod draw;
mod exact_draw;
mod geometry;
mod hand_over;
mod handles;
mod heap_candidates;
mod heap_places;
mod heap_surfaces;
mod landings;
mod lands_in_flight;
mod left_out;
mod mesh_programs;
mod pointer_tables;
#[cfg(test)]
mod racing_bus;
mod ranges;
mod residency;
mod resident_textures;
mod shader_code;
mod ssbo_cache;
mod ssbos;
mod stage_memory;
mod state;
mod storage_images;
mod surface_io;
mod surface_mirror;
mod target_layers;
mod texel_windows;
mod texture_cache;
mod texture_watch;
mod textures;
mod tic;
mod translate;
mod worker;
mod written_ssbos;
mod zpass_reports;

use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU64, Ordering};
use std::sync::mpsc::SyncSender;
use std::sync::{Arc, Mutex, PoisonError, mpsc};
use std::time::{Duration, Instant};
use std::{fmt, thread};

use viberden_gpu_core::maxwell::list_indirect::{
    ListDrawWords, ListSlotTable, SLOT_WORDS, is_placeholder, placeholder_slot, placeholder_word,
};
use viberden_gpu_core::maxwell::{
    GpuExecError, GpuMemoryBus, Maxwell2dBlitOp, Maxwell3dDrawSnapshot, Maxwell3dRenderTarget,
    NativeRootTables,
};
use viberden_hw_spec::maxwell::MaxwellRtFormat;
use viberden_policy::{
    AstcDecodeMode, FeedbackBarrierMode, GpuProfileConfig, GpuResidencyMode, ImageAliasMode,
    LinearClearFillMode, PageRewatchMode, PolicySet, ReadbackEagerMode,
};
use viberden_session::{DisplayConfig, ResolutionScale, VSyncMode};
use viberden_shader::{
    DeviceCaps as ShaderDeviceCaps, ShaderCacheKey, ShaderStage, SsboBinding, TranslateConfig,
    TranslateResult,
};
use viberden_types::{ByteLen, ContentEpoch, GpuVAddr, PageIndex, WorkSeq};

use crate::fermi_2d_sink::{
    compute_fermi2d_blit_regions, map_fermi2d_format_to_vk, validate_fermi2d_format_class_pair,
};
use crate::maxwell_3d::{
    ListSnapshotSrc, Maxwell3dClearColor, Maxwell3dScissor, Maxwell3dVertexLayout,
    ResidentComputeReq, ResidentRtAttachmentReq, ResidentTexBinding, Vk3dPerfAtomics,
    Vk3dPerfSnapshot, ZPassLedger, is_report_page_id,
};
use crate::maxwell_3d_pool::ShaderBuildCounters;
use crate::maxwell_3d_state::{BlendState, ListRestart, Maxwell3dSampleCount, MaxwellDepthFormat};
use crate::rdc_capture::RdcCapture;
use crate::resident_surfaces::{DirtySurfaceIndex, FxHashMap, FxHashSet, ResidentSurfaceKey};
use crate::window_presenter::SwapchainPresentStats;
use crate::{ValidationReport, VkBackendError};

use bindless_heap::CachedBindlessHeapState;
use by_draw_state::ByDrawState;
use cbufs::CbufReadCache;
use cpu_copies::{CpuCopies, DrawnForCpu};
use descriptor_cache::DescriptorPoolCache;
pub(crate) use descriptor_cache::tic_raw_address_is_unmapped;
use dirty_ssbo::{DirtySsboIndex, TakenSsbos, merge_record_overlays};
use draw::{LastDrawShadersCache, RtZetaMemo, StageTexBankMemo};
use exact_draw::RtAliasValidKey;
pub(crate) use exact_draw::span_to_gpu_range;
use geometry::GeomBufferCache;
use handles::QueuedFrames;
pub use cbufs::CbufCacheDiag;
pub use dirty_ssbo::ZPassNarrowReason;
pub use handles::{
    CPU_READ, EarlySsboBatchLandCallback, EarlySsboLandCallback, EarlySsboLandItem,
    EarlySsboLandSpans, LandedSsbo, LandedSsbos, QueuedFrame, ResidentLandCommitFn,
    ResidentRearmFn, VkMaxwell3dLandHandle, VkMaxwell3dPresentHandle,
};
pub(crate) use landings::{BufferLandings, ImageLandings};
use mesh_programs::MeshProgramCache;
use ranges::PhysRangeCache;
pub(crate) use shader_code::ShaderBytecodeCache;
#[cfg(test)]
pub(crate) use shader_code::fetch_maxwell_sass_bundles;
pub use shader_code::{
    MAX_SHADER_CODE_BYTES, fetch_ampere_shader_bytecode, fetch_maxwell_shader_bytecode,
};
pub(crate) use ssbo_cache::{BindingReach, SsboContentCache, SsboEpochSnapshot};
use ssbos::{FetchedDrawSsbos, fetch_all_draw_ssbos_recorded_into};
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
pub use state::{
    map_maxwell_blend_factor, map_maxwell_blend_op, map_maxwell_compare_op, map_maxwell_cull_face,
    map_maxwell_front_face, map_maxwell_rt_format, map_maxwell_stencil_op, map_maxwell_topology,
    map_maxwell_vertex_format, map_maxwell_vertex_layout, map_maxwell_vertex_layout_for_inputs,
    map_maxwell_viewport, resolve_msaa_sample_count,
};
pub use surface_io::{
    read_rt_pixels_from_bus, read_rt_pixels_with_swizzled, read_zeta_d32_from_bus,
    write_rt_readback_to_bus, write_rt_readback_with_swizzled, write_zeta_d32_to_bus,
};
use surface_mirror::SurfaceMirror;
use texture_cache::{DrawScratchBuffers, TextureDecodeCache};
pub use textures::fetch_maxwell_textures_2d;
pub(crate) use textures::{
    common_sample_grid, is_sint_vk_format, is_uint_vk_format, tex_sample_grid,
};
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
    WorkerHandle, WorkerMsg, WorkerResidentDrawReq, WorkerSsboSlice, WorkerState,
};
use zpass_reports::ZPassReports;

/// Bytecode of a stage, its translation, and its precomputed bytecode digest.
type TranslatedStage = (
    Arc<[u8]>,
    Arc<TranslateResult>,
    Option<viberden_shader::ShaderBytecodeDigest>,
);

/// The pages are held so that no others can get their address, by which they are told apart.
type ValidatedSurface = (
    Arc<[(PageIndex, ContentEpoch)]>,
    u64,
    texture_cache::ArmedRegionEpochs,
);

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
    /// Time between saves of the pipeline cache while the game runs. The end of the session always
    /// saves it.
    pub pipeline_cache_save_interval: Duration,
    /// GPU residency validation mode for texture decode caching (`#375 [D5]`).
    pub residency_mode: GpuResidencyMode,
    /// Optional direct WSI swapchain hosted on the sink's single Vulkan context for zero-copy
    /// VRAM-to-swapchain presentation.
    pub window_present: Option<VkMaxwell3dWindowPresentConfig>,
    /// Counts shader pipeline builds of every session this sink opens.
    pub shader_builds: Arc<ShaderBuildCounters>,
    /// Live per-process `DEVICE_LOCAL` VRAM usage published by the Vulkan worker.
    pub vram_usage: Arc<crate::VramUsageCounters>,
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
            pipeline_cache_save_interval: Duration::from_secs(30),
            residency_mode: GpuResidencyMode::Exact,
            window_present: None,
            shader_builds: Arc::default(),
            vram_usage: Arc::default(),
            turing_gob_swap: false,
            gpu_profile: GpuProfileConfig::default(),
        }
    }
}

/// Safe `Send` [`Maxwell3dDrawSink`] delegating Maxwell 3D clears and draws to a lazily spawned
/// single-owner Vulkan 1.3 [`Maxwell3dVkSession`] thread.
#[expect(
    clippy::struct_excessive_bools,
    reason = "each bool is an independent sink state flag"
)]
pub struct VkMaxwell3dSink {
    rdc_capture: Option<Arc<RdcCapture>>,
    worker_thread_init: Option<Arc<dyn Fn() + Send + Sync>>,
    config: VkMaxwell3dSinkConfig,
    #[cfg(test)]
    allow_d24_unorm_s8: bool,
    translate_config: TranslateConfig,
    device_caps_synced: bool,
    /// Images take what others hold of the same guest memory without going through it.
    image_alias_on_gpu: bool,
    /// Route exact full-rect 4-bpp linear clears overlapping cached SSBOs to `vkCmdFillBuffer`.
    linear_clear_fill_enabled: bool,
    /// Resident color surface IDs created solely by clears and never drawn/blitted/compute-written.
    clear_only_surface_ids: FxHashSet<u64>,
    /// Bounded recent physical ranges filled via `vkCmdFillBuffer` (for bounce-back diagnostics).
    ssbo_filled_ranges: Vec<(u64, u64)>,
    synced_device_caps: Arc<Mutex<Option<ShaderDeviceCaps>>>,
    synced_compute_limits: Arc<Mutex<Option<crate::kepler_compute_sink::ComputeDeviceLimits>>>,
    cached_compute_limits: Option<crate::kepler_compute_sink::ComputeDeviceLimits>,
    worker: Option<WorkerHandle>,
    /// Set by `shutdown_worker`, which no work may follow.
    shut_down: bool,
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
    /// Image-phase mirror of inline cbuf page epochs so `ImageStage` validates texture/descriptor
    /// memoization without touching `cbuf_read_cache` (M15 Stage 2).
    image_inline_page_epochs: cbufs::InlinePageEpochTable,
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
    d24_unorm_s8_supported: Arc<AtomicBool>,
    format_storage_support: Arc<Mutex<FxHashMap<ash::vk::Format, bool>>>,
    local_format_storage_cache: FxHashMap<ash::vk::Format, bool>,
    dual_src_blend_supported: Arc<AtomicBool>,
    /// [`ListRestart`] of the host as bits; nothing until the worker opens its session.
    list_restart: Arc<AtomicU8>,
    demote_supported: Arc<AtomicBool>,
    storage_image_extended_formats_supported: Arc<AtomicBool>,
    /// `DEVICE_LOCAL` heap bytes of the live device (`0` until the worker opens it); sizes the
    /// decoded-texture cache the same way the worker sizes its resident textures.
    device_local_bytes: Arc<AtomicU64>,
    last_device_local_bytes: u64,
    depth_fallback_logs: Arc<Mutex<Vec<String>>>,
    last_vk_error: Option<String>,
    shader_watchdog_reports: u64,
    shaders_ignoring_shading_rate: u64,
    last_shader_watchdog: Option<String>,
    shader_dump: Option<ShaderDumpTarget>,
    failed_shader_dump_errors: u64,
    last_failed_shader_dump_error: Option<String>,
    op_seq: u64,
    work_seq: WorkSeq,
    worker_tx_shared: Arc<Mutex<Option<SyncSender<WorkerMsg>>>>,
    pending_async: Arc<PendingAsyncMsgs>,
    dirty_surfaces: Arc<DirtySurfaceIndex>,
    dirty_ssbos: Arc<DirtySsboIndex>,
    early_ssbo_lander: Arc<Mutex<Option<Arc<EarlySsboBatchLandCallback>>>>,
    has_early_ssbo_lander: Arc<AtomicBool>,
    eager_ssbo_written_in_submit: bool,
    /// Bumped whenever a surface `mark_written` overlaps an active dirty SSBO/report page.
    dirty_ssbo_surface_overlap_gen: u64,
    /// Per-page re-arm strike state shared across all `StageTexBankMemo` entries (`u8::MAX` = blocked).
    desc_page_strikes: FxHashMap<u64, draw::DescPageStrikeState>,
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
    /// Those of the last list of surfaces.
    listed: residency::SurfaceEpochs,
    shared_next_image_id: Arc<AtomicU64>,
    next_pre_mark_seq: u64,
    local_mirror_bumps: u64,
    has_optimistic_snapshots: bool,
    mirror: SurfaceMirror,
    cached_mirror_epoch: u64,
    last_pre_land_mirror_epoch: u64,
    last_pre_land_topology_epoch: u64,
    last_pre_land_land_epoch: u64,
    pre_land_under_budget: bool,
    pre_land_clean_keys: FxHashMap<ResidentSurfaceKey, (u64, (u64, u64))>,
    /// By image: its pages, which are as the surface left them, and how far the writes to watched
    /// pages were when that was found. Many draws of a frame sample the same few surfaces.
    validated_clean_surfaces: FxHashMap<u64, ValidatedSurface>,
    swapchain_stats: Arc<Mutex<SwapchainPresentStats>>,
    queued_frames: Arc<QueuedFrames>,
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
    mesh_programs: MeshProgramCache,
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
    scratch_raw_memory: Vec<(GpuVAddr, ByteLen)>,
    scratch_compute_rw_meta: Vec<compute_ssbos::WrittenWindow>,
    scratch_written_ranges: Vec<written_ssbos::WrittenRange>,
    scratch_early_copies: Vec<crate::maxwell_3d::EarlyCopy>,
    scratch_uploaded_draw_textures: Vec<(u64, bool)>,
    scratch_worker_ssbos: Vec<(ShaderStage, u32, WorkerSsboSlice)>,
    scratch_ctx_rts: Vec<Option<Maxwell3dRenderTarget>>,
    scratch_ctx_formats: Vec<MaxwellRtFormat>,
    scratch_rt_keys: Vec<Option<draw::DrawnTarget>>,
    scratch_active_write_ranges: Vec<(u64, u64)>,
    scratch_res_tex_bindings: Vec<(ResidentTexBinding, bool)>,
    scratch_res_tex_ranges: Vec<viberden_gpu_core::GpuVAddrRange>,
    scratch_ssbo_acc: StageSsboAcc,
    scratch_ssbo_owners: Vec<SsboRangeOwner>,
    last_rt_zeta: Option<(u64, RtZetaMemo)>,
    rt_zeta_memo: FxHashMap<u64, RtZetaMemo>,
    draw_seq: u64,
    stage_tex_bank_memo: [FxHashMap<u64, StageTexBankMemo>; 2],
    changed_mappings: stage_memory::ChangedMappings,
    stage_tex_bank_seen: [Box<[u64]>; 2],
    draw_shaders_cache: FxHashMap<(u64, u64, u64), LastDrawShadersCache>,
    draw_preambles: ByDrawState<Box<LastDrawPreambleCache>>,
    local_dirty_ssbo_spans: FxHashMap<u64, dirty_ssbo::DirtySsboSpanPair>,
    local_dirty_ssbo_gen: u64,
    /// Sorted.
    local_read_pieces: Vec<u64>,
    cpu_copies: Arc<CpuCopies>,
    drawn_for_cpu: DrawnForCpu,
    local_read_history_gen: u64,
    descriptor_pool_cache: DescriptorPoolCache,
    submit_seq: u64,
    /// True when any submit-dependent cache was read or updated since the last submit/sync boundary.
    caches_used_since_sync: bool,
    scratch_tex_handles_vs: Vec<(u32, u32)>,
    scratch_tex_handles_fs: Vec<(u32, u32)>,
    resident_write_seq: u64,
    cached_bindless_heap: Option<CachedBindlessHeapState>,
    /// What `cached_bindless_heap` says of the card's heap is on the way to it. Still set when the
    /// next draw comes, that draw never left.
    heap_unsent: bool,
    cached_land_handle: VkMaxwell3dLandHandle,
    zpass_reports: ZPassReports,
    list_slots: Arc<ListSlotTable>,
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
        let image_alias_on_gpu = residency_mode == GpuResidencyMode::Resident
            && config.policies.image_alias_mode() == ImageAliasMode::Gpu;
        let linear_clear_fill_enabled = residency_mode == GpuResidencyMode::Resident
            && config.policies.linear_clear_fill_mode() == LinearClearFillMode::Auto;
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
            hot_page_cooldown_enabled: config.policies.page_rewatch_mode()
                == PageRewatchMode::Learned,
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
        texture_cache.perf = Some(Arc::clone(&perf));
        let mut descriptor_pool_cache = DescriptorPoolCache::default();
        descriptor_pool_cache.perf = Some(Arc::clone(&perf));
        let worker_tx_shared = Arc::new(Mutex::new(None));
        let pending_async = Arc::new(PendingAsyncMsgs::default());
        let dirty_surfaces = Arc::new(DirtySurfaceIndex::default());
        let early_ssbo_lander: Arc<Mutex<Option<Arc<EarlySsboBatchLandCallback>>>> =
            Arc::new(Mutex::new(None));
        let has_early_ssbo_lander = Arc::new(AtomicBool::new(false));
        let resident_rt_landings = Arc::new(AtomicU64::new(0));
        let copies_early = config.policies.readback_eager_mode() == ReadbackEagerMode::History;
        let cpu_copies = Arc::new(CpuCopies::new(copies_early));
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
            cpu_copies: Arc::clone(&cpu_copies),
        };
        let mut sink = Self {
            rdc_capture: None,
            worker_thread_init: None,
            config,
            #[cfg(test)]
            allow_d24_unorm_s8: true,
            translate_config,
            device_caps_synced: false,
            image_alias_on_gpu,
            linear_clear_fill_enabled,
            clear_only_surface_ids: FxHashSet::default(),
            ssbo_filled_ranges: Vec::new(),
            synced_device_caps: Arc::new(Mutex::new(None)),
            synced_compute_limits: Arc::new(Mutex::new(None)),
            cached_compute_limits: None,
            worker: None,
            shut_down: false,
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
            image_inline_page_epochs: cbufs::InlinePageEpochTable::default(),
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
            d24_unorm_s8_supported: Arc::new(AtomicBool::new(false)),
            format_storage_support: Arc::new(Mutex::new(FxHashMap::default())),
            local_format_storage_cache: FxHashMap::default(),
            dual_src_blend_supported: Arc::new(AtomicBool::new(false)),
            list_restart: Arc::new(AtomicU8::new(0)),
            demote_supported: Arc::new(AtomicBool::new(false)),
            storage_image_extended_formats_supported: Arc::new(AtomicBool::new(true)),
            device_local_bytes: Arc::new(AtomicU64::new(0)),
            last_device_local_bytes: u64::MAX,
            depth_fallback_logs: Arc::new(Mutex::new(Vec::new())),
            last_vk_error: None,
            shader_watchdog_reports: 0,
            shaders_ignoring_shading_rate: 0,
            last_shader_watchdog: None,
            shader_dump: None,
            failed_shader_dump_errors: 0,
            last_failed_shader_dump_error: None,
            op_seq: 0,
            work_seq: WorkSeq::new(0),
            worker_tx_shared,
            pending_async,
            dirty_surfaces,
            dirty_ssbos,
            early_ssbo_lander,
            has_early_ssbo_lander,
            eager_ssbo_written_in_submit: false,
            dirty_ssbo_surface_overlap_gen: 0,
            desc_page_strikes: FxHashMap::default(),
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
            listed: residency::SurfaceEpochs::default(),
            shared_next_image_id: Arc::new(AtomicU64::new(1)),
            next_pre_mark_seq: 0,
            local_mirror_bumps: 0,
            has_optimistic_snapshots: false,
            mirror: SurfaceMirror::default(),
            cached_mirror_epoch: 0,
            last_pre_land_mirror_epoch: 0,
            last_pre_land_topology_epoch: 0,
            last_pre_land_land_epoch: 0,
            pre_land_under_budget: false,
            pre_land_clean_keys: FxHashMap::default(),
            validated_clean_surfaces: FxHashMap::default(),
            swapchain_stats: Arc::new(Mutex::new(SwapchainPresentStats::initial(initial_vsync))),
            queued_frames: Arc::default(),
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
            mesh_programs: MeshProgramCache::default(),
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
            scratch_raw_memory: Vec::new(),
            scratch_compute_rw_meta: Vec::new(),
            scratch_written_ranges: Vec::new(),
            scratch_early_copies: Vec::new(),
            scratch_uploaded_draw_textures: Vec::new(),
            scratch_worker_ssbos: Vec::new(),
            scratch_ctx_rts: Vec::new(),
            scratch_ctx_formats: Vec::new(),
            scratch_rt_keys: Vec::new(),
            scratch_active_write_ranges: Vec::new(),
            scratch_res_tex_bindings: Vec::new(),
            scratch_res_tex_ranges: Vec::new(),
            scratch_ssbo_acc: StageSsboAcc::default(),
            scratch_ssbo_owners: Vec::new(),
            last_rt_zeta: None,
            rt_zeta_memo: FxHashMap::default(),
            draw_seq: 0,
            stage_tex_bank_memo: [FxHashMap::default(), FxHashMap::default()],
            changed_mappings: stage_memory::ChangedMappings::default(),
            stage_tex_bank_seen: [
                vec![0u64; 16_384].into_boxed_slice(),
                vec![0u64; 16_384].into_boxed_slice(),
            ],
            draw_shaders_cache: FxHashMap::default(),
            draw_preambles: ByDrawState::default(),
            local_dirty_ssbo_spans: FxHashMap::default(),
            local_dirty_ssbo_gen: 0,
            local_read_pieces: Vec::new(),
            cpu_copies,
            drawn_for_cpu: DrawnForCpu::default(),
            local_read_history_gen: 0,
            descriptor_pool_cache,
            submit_seq: 0,
            caches_used_since_sync: false,
            scratch_tex_handles_vs: Vec::new(),
            scratch_tex_handles_fs: Vec::new(),
            resident_write_seq: 0,
            cached_bindless_heap: None,
            heap_unsent: false,
            cached_land_handle,
            zpass_reports: ZPassReports::default(),
            list_slots: Arc::new(ListSlotTable::new()),
        };
        if has_window_present {
            // Spawn the worker immediately so CPU-fallback presents and screenshots work even
            // before the first Maxwell 3D draw/clear arrives.
            let _ = sink.ensure_worker();
        }
        sink
    }

    /// Attaches a one-shot initialization hook executed on the `viberden-vk-maxwell3d` owner
    /// thread (immediately via `WorkerMsg::RunInitHook` if already running, or on thread startup).
    pub fn set_worker_thread_init(&mut self, hook: Arc<dyn Fn() + Send + Sync>) {
        if let Some(ref worker) = self.worker {
            let _ = worker.tx.send(WorkerMsg::RunInitHook(Arc::clone(&hook)));
        }
        self.worker_thread_init = Some(hook);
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

    /// Flushes queued asynchronous GPU messages to the Vulkan worker without triggering
    /// submit-boundary cache invalidation or eager SSBO landing (used mid-submit before sync RPCs).
    pub(super) fn flush_pending_async_msgs_only(&mut self) -> Result<(), GpuExecError> {
        if self.pending_async.count.load(Ordering::Acquire) == 0 {
            return Ok(());
        }
        if self.worker.is_none() {
            let _ = self.ensure_worker()?;
        }
        let Some(ref w) = self.worker else {
            return Err(GpuExecError::InvalidSurface("vk_worker_unavailable"));
        };
        self.pending_async.flush_with_tx(&w.tx).inspect_err(|_| {
            self.last_vk_error = Some(String::from("vk_worker_disconnected"));
        })
    }

    /// Flushes any queued asynchronous GPU messages to the Vulkan worker thread at a real GPFIFO
    /// submit boundary.
    pub fn flush_pending_async_msgs(&mut self) -> Result<(), GpuExecError> {
        self.caches_used_since_sync = false;
        self.submit_seq = self.submit_seq.wrapping_add(1).max(1);
        self.dirty_ssbos.on_submit_boundary(self.submit_seq);
        self.ssbo_content_cache.on_submit_boundary();
        self.cbuf_read_cache.on_submit_boundary();
        self.geom_buffer_cache.on_submit_boundary();
        self.descriptor_pool_cache.on_submit_boundary();
        if self.eager_ssbo_written_in_submit {
            self.eager_ssbo_written_in_submit = false;
            self.send_async_worker_msg(WorkerMsg::EndSubmitEagerLand)?;
        }
        self.ask_for_cpu_copies()?;
        self.flush_pending_async_msgs_only()
    }

    pub(super) fn alloc_image_id(&self) -> u64 {
        self.shared_next_image_id.fetch_add(1, Ordering::Relaxed)
    }

    /// Returns whether `vk_format`'s linear storage-image alias supports `STORAGE_IMAGE` on the
    /// live Vulkan device (`None` if the format wasn't pre-queried at session open).
    pub(super) fn lookup_color_supports_storage(
        &mut self,
        vk_format: ash::vk::Format,
    ) -> Option<bool> {
        let alias = crate::kepler_compute_sink::storage_image_linear_vk_format(vk_format);
        if let Some(&v) = self.local_format_storage_cache.get(&alias) {
            return Some(v);
        }
        let shared = self
            .format_storage_support
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        if !shared.is_empty() {
            for (&fmt, &sup) in shared.iter() {
                self.local_format_storage_cache.insert(fmt, sup);
            }
        }
        self.local_format_storage_cache.get(&alias).copied()
    }

    pub(super) fn next_pre_mark_seq(&mut self) -> u64 {
        self.next_pre_mark_seq = self.next_pre_mark_seq.wrapping_add(1).max(1);
        self.next_pre_mark_seq
    }

    #[inline]
    pub(super) fn effective_mirror_epoch(&self) -> u64 {
        self.mirror_epoch
            .load(Ordering::Acquire)
            .wrapping_add(self.local_mirror_bumps)
    }

    fn send_async_worker_msg(&mut self, msg: WorkerMsg) -> Result<(), GpuExecError> {
        if self.worker.is_none() {
            let _ = self.ensure_worker()?;
        }
        let Some(ref w) = self.worker else {
            return Err(GpuExecError::InvalidSurface("vk_worker_unavailable"));
        };
        self.pending_async.push(msg, &w.tx).inspect_err(|_| {
            self.last_vk_error = Some(String::from("vk_worker_disconnected"));
        })
    }

    /// The format that the device keeps depth in.
    pub(super) fn host_depth_format(&self, format: MaxwellDepthFormat) -> ash::vk::Format {
        match format {
            MaxwellDepthFormat::D24UnormS8Uint
                if self.d24_unorm_s8_supported.load(Ordering::Acquire) =>
            {
                ash::vk::Format::D24_UNORM_S8_UINT
            }
            MaxwellDepthFormat::D24UnormS8Uint | MaxwellDepthFormat::D32SfloatS8Uint => {
                ash::vk::Format::D32_SFLOAT_S8_UINT
            }
        }
    }

    #[inline]
    fn use_general_resident_layout(&self) -> bool {
        self.config.residency_mode == GpuResidencyMode::Resident
            && self.config.policies.feedback_barrier_mode() == FeedbackBarrierMode::General
    }

    fn ensure_worker_flushed(&mut self) -> Result<&SyncSender<WorkerMsg>, GpuExecError> {
        self.flush_pending_async_msgs_only()?;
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
        !residency::is_scattered_fermi2d(&op.src)
            && !residency::is_scattered_fermi2d(&op.dst)
            && validate_fermi2d_format_class_pair(src_fmt, dst_fmt).is_ok()
            && compute_fermi2d_blit_regions(op).is_ok()
    }

    /// Returns a snapshot of cumulative timing and cache breakdown counters.
    #[must_use]
    pub fn perf_snapshot(&self) -> Vk3dPerfSnapshot {
        self.perf.snapshot()
    }

    /// The most frequent 2D resident blit shapes observed via `try_resident_blit_2d`.
    #[must_use]
    pub fn rblit_shapes(&self, count: usize) -> Vec<(String, u64)> {
        self.perf.top_rblit_shapes(count)
    }

    /// Top `(rel_off, dirty_len, bounded)` overlaps for `gpu read(ssbo_ptr)` buffer landings.
    #[must_use]
    pub fn ssbo_ptr_overlaps(&self, count: usize) -> Vec<((u64, u64, bool), u64)> {
        self.perf.top_ssbo_ptr_overlaps(count)
    }

    /// Top `(written_bytes, write_bounded)` SSBO shapes receiving CPU write overlays.
    #[must_use]
    pub fn overlay_targets(&self, count: usize) -> Vec<((u64, bool), u64)> {
        self.dirty_ssbos.top_overlay_targets(count)
    }

    /// Number of early SSBO landings blocked because a taken overlay `Patch` had not yet been
    /// applied by `VulkanWorker`.
    #[must_use]
    pub fn early_land_blocked_in_flight_overlay(&self) -> u64 {
        self.dirty_ssbos.early_land_blocked_in_flight_overlay()
    }

    /// The most frequent reasons to send drawn images through guest memory: what asked for it, the
    /// surfaces that were there and how often it happened.
    #[must_use]
    pub fn image_landings(&self, count: usize) -> Vec<(String, u64)> {
        self.perf.image_landings.most_frequent(count)
    }

    /// Number of times a whole-page ZPass report was narrowed to exact-byte tracking.
    #[must_use]
    pub fn zpass_narrowed(&self) -> u64 {
        self.dirty_ssbos.zpass_narrowed()
    }

    /// Breakdown of whole-page ZPass report narrowings by reason `(write, watch, producer)`.
    #[must_use]
    pub fn zpass_narrow_counts(&self) -> (u64, u64, u64) {
        self.dirty_ssbos.zpass_narrow_counts()
    }

    /// Snapshot of `CbufReadCache` slow-path, arming, and eviction counters.
    #[must_use]
    pub fn cbuf_diag(&self) -> cbufs::CbufCacheDiag {
        self.cbuf_read_cache.diag()
    }

    /// The waits for buffers that programs wrote which took longest together: who read them, how
    /// often, and the time.
    #[must_use]
    pub fn buffer_landings(&self, count: usize) -> Vec<(String, u64, Duration)> {
        self.perf.buffer_landings.longest(count)
    }

    /// Copies of images made for the CPU, and its reads that they answered.
    #[must_use]
    pub fn cpu_copy_counts(&self) -> (u64, u64) {
        self.cpu_copies.counts()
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
            cpu_copies: Arc::clone(&self.cpu_copies),
        }
    }

    /// Returns the shared SL-5 indirect command-list slot table owned by this sink.
    #[must_use]
    pub fn list_slots(&self) -> Arc<ListSlotTable> {
        Arc::clone(&self.list_slots)
    }

    /// Snapshots `count` 32-bit indirect-list words from `gpu_va` into device-local slot `slot`.
    pub(super) fn snapshot_list_words_inner(
        &mut self,
        slot: u32,
        gpu_va: GpuVAddr,
        count: u8,
        draw_words: Option<ListDrawWords>,
        bus: &mut dyn GpuMemoryBus,
    ) -> Result<(), GpuExecError> {
        if count == 0 || u32::from(count) > SLOT_WORDS {
            return Err(GpuExecError::InvalidSurface("invalid_list_slot_word_count"));
        }
        let byte_len = u64::from(count).saturating_mul(4);
        if self.config.residency_mode != GpuResidencyMode::Exact {
            self.ssbo_content_cache.sync_landed_ssbos(bus);
            if let Some((content_id, offset)) = self.ssbo_content_cache.try_bind_dirty_ssbo_as_vb(
                gpu_va.get(),
                byte_len,
                Some(&self.dirty_surfaces),
                bus,
            ) {
                let ssbo_updates = self.ssbo_content_cache.take_pending_updates();
                self.send_async_worker_msg(WorkerMsg::SnapshotListWordsAsync {
                    target: self.compute_dummy_target,
                    slot,
                    src: ListSnapshotSrc::ResidentSsbo { content_id, offset },
                    count,
                    draw_words,
                    ssbo_updates,
                })?;
                self.list_slots
                    .snapshots_gpu
                    .fetch_add(1, Ordering::Relaxed);
                return Ok(());
            }
        }
        let mut raw_bytes = [0_u8; (SLOT_WORDS as usize) * 4];
        let there = raw_bytes.get_mut(..usize::from(count).saturating_mul(4));
        bus.read_gpu(
            gpu_va,
            there.ok_or(GpuExecError::InvalidSurface("list_slot_words"))?,
        )?;
        let mut words = [0_u32; SLOT_WORDS as usize];
        for (word, bytes) in words.iter_mut().zip(raw_bytes.as_chunks::<4>().0) {
            *word = u32::from_le_bytes(*bytes);
        }
        self.send_async_worker_msg(WorkerMsg::SnapshotListWordsAsync {
            target: self.compute_dummy_target,
            slot,
            src: ListSnapshotSrc::InlineWords(words),
            count,
            draw_words,
            ssbo_updates: Vec::new(),
        })?;
        self.list_slots
            .snapshots_cpu
            .fetch_add(1, Ordering::Relaxed);
        Ok(())
    }

    /// Copies `count` contiguous carried 32-bit words from `slot[first_word..first_word+count]`
    /// into guest memory at `dst_va` on GPU (staying resident inside an SSBO window whenever
    /// possible; synchronous fallback otherwise).
    pub(super) fn land_list_words_inner(
        &mut self,
        dst_va: GpuVAddr,
        slot: u32,
        first_word: u8,
        count: u8,
        bus: &mut dyn GpuMemoryBus,
    ) -> Result<(), GpuExecError> {
        self.caches_used_since_sync = true;
        if count == 0 || u32::from(first_word).saturating_add(u32::from(count)) > SLOT_WORDS {
            return Err(GpuExecError::InvalidSurface("invalid_list_slot_word_index"));
        }
        let byte_len = u64::from(count).saturating_mul(4);
        if self.config.residency_mode != GpuResidencyMode::Exact {
            let align = u64::from(
                self.translate_config
                    .device_caps
                    .effective_ssbo_offset_align(),
            )
            .max(16);
            let aligned_base = dst_va.get() & !(align.saturating_sub(1));
            let req_len = dst_va
                .get()
                .saturating_sub(aligned_base)
                .saturating_add(byte_len);
            if let Ok((bytes, _)) = self.ssbo_content_cache.get_or_probe_for_access(
                aligned_base,
                BindingReach::exactly(req_len),
                align,
                true,
                Some(&self.dirty_surfaces),
                Some(&self.perf),
                bus,
            ) && bytes.content_id != 0
            {
                let entry_base = aligned_base.saturating_sub(bytes.offset as u64);
                let dst_offset = dst_va.get().saturating_sub(entry_base);
                let mut early_copies = Vec::new();
                let op_seq = self.next_op_seq();
                self.register_written_ssbos(
                    &[written_ssbos::WrittenRange {
                        entry_base,
                        content_id: bytes.content_id,
                        start: dst_offset,
                        end: dst_offset.saturating_add(byte_len),
                        write_bounded: true,
                    }],
                    &mut early_copies,
                    op_seq,
                    bus,
                )?;
                self.eager_ssbo_written_in_submit |= early_copies
                    .iter()
                    .any(crate::maxwell_3d::EarlyCopy::has_bytes);
                let ssbo_updates = self.ssbo_content_cache.take_pending_updates();
                self.send_async_worker_msg(WorkerMsg::LandListWordsAsync {
                    target: self.compute_dummy_target,
                    slot,
                    first_word,
                    count,
                    dst_content_id: bytes.content_id,
                    dst_offset,
                    ssbo_updates,
                    early_copies,
                })?;
                self.list_slots
                    .owed_words_landed
                    .fetch_add(u64::from(count), Ordering::Relaxed);
                return Ok(());
            }
        }
        let mut raw = [0_u32; SLOT_WORDS as usize];
        self.read_list_slots_inner(&[slot], &mut raw)?;
        self.list_slots
            .readbacks_back
            .fetch_add(1, Ordering::Relaxed);
        let mut packed = [0_u8; (SLOT_WORDS as usize) * 4];
        let start = usize::from(first_word);
        let len_u = usize::from(count);
        let src_words = raw
            .get(start..start.saturating_add(len_u))
            .ok_or(GpuExecError::InvalidSurface("list_slot_word"))?;
        for (i, &w) in src_words.iter().enumerate() {
            let off = i.saturating_mul(4);
            if let Some(dst) = packed.get_mut(off..off.saturating_add(4)) {
                dst.copy_from_slice(&w.to_le_bytes());
            }
        }
        let write_slice = packed
            .get(..len_u.saturating_mul(4))
            .ok_or(GpuExecError::InvalidSurface("list_slot_word"))?;
        bus.write_gpu(dst_va, write_slice)?;
        self.list_slots
            .owed_words_landed
            .fetch_add(u64::from(count), Ordering::Relaxed);
        Ok(())
    }

    /// The draw with the words that the GPU wrote to the slots of its parameters.
    fn draw_with_list_words(
        &mut self,
        draw: &Maxwell3dDrawSnapshot,
    ) -> Result<Maxwell3dDrawSnapshot, GpuExecError> {
        let mut draw = draw.clone();
        for parameter in [&mut draw.vertex_count, &mut draw.vertex_first] {
            if is_placeholder(*parameter) {
                let mut words = [0_u32; SLOT_WORDS as usize];
                self.read_list_slots_inner(&[placeholder_slot(*parameter)], &mut words)?;
                let word = words.get(placeholder_word(*parameter) as usize);
                *parameter = *word.ok_or(GpuExecError::InvalidSurface("list_slot_word"))?;
            }
        }
        self.list_slots
            .readbacks_back
            .fetch_add(1, Ordering::Relaxed);
        Ok(draw)
    }

    /// Synchronously downloads the raw 3-word payloads for `slots` into `out_words`.
    pub fn read_list_slots_inner(
        &mut self,
        slots: &[u32],
        out_words: &mut [u32],
    ) -> Result<(), GpuExecError> {
        let need = slots.len().saturating_mul(SLOT_WORDS as usize);
        if out_words.len() < need {
            return Err(GpuExecError::InvalidSurface(
                "list_slot_readback_buffer_too_small",
            ));
        }
        if slots.is_empty() {
            return Ok(());
        }
        let (reply_tx, reply_rx) = mpsc::sync_channel(1);
        let send_res = self
            .ensure_worker_flushed()?
            .send(WorkerMsg::ReadListSlots {
                slots: slots.to_vec(),
                reply: reply_tx,
            });
        if send_res.is_err() {
            self.last_vk_error = Some(String::from("vk_worker_disconnected"));
            return Err(GpuExecError::InvalidSurface("vk_worker_disconnected"));
        }
        let words = self.finish_worker_reply(reply_rx.recv())?;
        let (Some(out), Some(words)) = (out_words.get_mut(..need), words.get(..need)) else {
            return Err(GpuExecError::InvalidSurface("list_slot_readback_short"));
        };
        out.copy_from_slice(words);
        Ok(())
    }

    /// Flushes all deferred GPU-dirty writable resident SSBOs back to guest RAM (called at the end
    /// of each `submit_gpfifo` before returning control to guest CPU threads).
    /// Returns `(wb_ssbo_bytes, wb_ns)` for compute perf accounting.
    pub fn flush_dirty_ssbos(
        &mut self,
        bus: &mut dyn GpuMemoryBus,
    ) -> Result<(u64, u64), GpuExecError> {
        self.ssbo_content_cache.sync_landed_ssbos(bus);
        let TakenSsbos {
            records: dirty,
            in_flight,
            ..
        } = self.dirty_ssbos.take_all();
        if dirty.is_empty() {
            return Ok((0, 0));
        }
        let t0 = Instant::now();
        if let Err(err) = self.flush_pending_async_msgs_only() {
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
                parts: None,
                reply: reply_tx,
            })
            .is_err()
        {
            self.dirty_ssbos.restore_records(dirty);
            return Err(GpuExecError::InvalidSurface("vk_worker_disconnected"));
        }
        let worker::DirtySsbosReadback {
            readbacks: diffs,
            applied_overlay_patch_seq,
        } = match self.finish_worker_reply(reply_rx.recv()) {
            Ok(reply) => reply,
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
            for (_, data) in &gpu_spans {
                wb_bytes = wb_bytes.saturating_add(data.len() as u64);
            }
            let spans = merge_record_overlays(gpu_spans, rec, applied_overlay_patch_seq);
            if !spans.is_empty() {
                if is_report_page_id(rec.content_id) {
                    for (offset, bytes) in &spans {
                        let va = rec.entry_base.saturating_add(*offset as u64);
                        bus.write_gpu(GpuVAddr::new(va), bytes)?;
                    }
                    continue;
                }
                self.ssbo_content_cache.apply_gpu_writeback_spans(
                    (rec.entry_base, rec.content_id),
                    &spans,
                    bus,
                )?;
            } else if !is_report_page_id(rec.content_id) {
                self.ssbo_content_cache
                    .clear_entry_gpu_dirty(rec.entry_base, rec.content_id);
            }
        }
        drop(in_flight);
        for rec in &dirty {
            self.ssbo_content_cache.release_landed(rec.content_id);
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
            vram_usage: Arc::clone(&self.config.vram_usage),
            swapchain_stats: Arc::clone(&self.swapchain_stats),
            queued_frames: Arc::clone(&self.queued_frames),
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

    /// List topologies the host restarts by itself.
    fn host_list_restart(&self) -> ListRestart {
        ListRestart::from_bits(self.list_restart.load(Ordering::Acquire))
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

    /// Shaders that pick a coarse shading rate, which this backend draws at one sample per pixel.
    #[must_use]
    pub const fn shaders_ignoring_shading_rate(&self) -> u64 {
        self.shaders_ignoring_shading_rate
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
    ///
    /// The worker takes everything the GPU wrote and did not land yet with it, sample counters
    /// included, so the sink refuses work from here on instead of starting another one.
    pub fn shutdown_worker(&mut self) {
        self.shut_down = true;
        *self
            .worker_tx_shared
            .lock()
            .unwrap_or_else(PoisonError::into_inner) = None;
        self.cached_mirror_epoch = 0;
        self.last_pre_land_mirror_epoch = 0;
        self.last_pre_land_topology_epoch = 0;
        self.last_pre_land_land_epoch = 0;
        self.pre_land_under_budget = false;
        self.pre_land_clean_keys.clear();
        self.has_optimistic_snapshots = false;
        self.mirror = SurfaceMirror::default();
        self.cached_bindless_heap = None;
        self.last_rt_zeta = None;
        self.rt_zeta_memo.clear();
        self.stage_tex_bank_memo[0].clear();
        self.stage_tex_bank_memo[1].clear();
        self.draw_shaders_cache.clear();
        self.draw_preambles = ByDrawState::default();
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

    /// Storage buffers bound as zeros because nothing is mapped at the address the guest gave.
    #[must_use]
    pub fn unmapped_ssbo_bindings(&self) -> u64 {
        self.perf.unmapped_ssbos.load(Ordering::Relaxed)
    }

    /// Buffer textures of draws and dispatches: `(bindings served by a kept buffer, uploads, bytes
    /// uploaded)`.
    #[must_use]
    pub fn texel_buffer_counts(&self) -> (u64, u64, u64) {
        self.perf.texel_buffers.get()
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

    #[expect(
        clippy::too_many_arguments,
        reason = "each argument is a separate input of the draw"
    )]
    fn fetch_draw_ssbos_recorded<C: AsRef<[u8]>>(
        &mut self,
        first_stage: ShaderStage,
        vs_ssbos: &[SsboBinding],
        fs_ssbos: &[SsboBinding],
        opt_stages: Option<&OptionalDrawStages>,
        cbufs: &[(ShaderStage, u32, C)],
        native_root_tables: Option<&NativeRootTables>,
        use_cache: bool,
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
        acc.keep_writes_on_gpu =
            use_cache && self.config.residency_mode == GpuResidencyMode::Resident;
        let mut owners = std::mem::take(&mut self.scratch_ssbo_owners);
        owners.clear();
        let res = fetch_all_draw_ssbos_recorded_into(
            first_stage,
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
            use_cache.then_some(&mut self.ssbo_content_cache),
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
        fetched.written.clear();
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
        self.last_rt_zeta = None;
        self.rt_zeta_memo.clear();
        self.stage_tex_bank_memo[0].clear();
        self.stage_tex_bank_memo[1].clear();
        self.texture_cache.on_worker_error();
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
            if self.shut_down {
                self.last_vk_error = Some(String::from("vk_worker_shut_down"));
                return Err(GpuExecError::InvalidSurface("vk_worker_shut_down"));
            }
            self.texture_cache.on_worker_reset();
            self.zpass_reports.on_worker_reset();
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
            let worker_d24_unorm_s8_supported = Arc::clone(&self.d24_unorm_s8_supported);
            let worker_format_storage_support = Arc::clone(&self.format_storage_support);
            let worker_dual_src_blend = Arc::clone(&self.dual_src_blend_supported);
            let worker_list_restart = Arc::clone(&self.list_restart);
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
            let worker_shared_next_image_id = Arc::clone(&self.shared_next_image_id);
            let worker_dirty_surfaces = Arc::clone(&self.dirty_surfaces);
            let worker_dirty_ssbos = Arc::clone(&self.dirty_ssbos);
            let worker_early_ssbo_lander = Arc::clone(&self.early_ssbo_lander);
            let worker_cpu_copies = Arc::clone(&self.cpu_copies);
            let worker_has_early_ssbo_lander = Arc::clone(&self.has_early_ssbo_lander);
            let worker_swapchain_stats = Arc::clone(&self.swapchain_stats);
            let worker_queued_frames = Arc::clone(&self.queued_frames);
            let worker_perf = Arc::clone(&self.perf);
            let worker_async_error = Arc::clone(&self.async_error);
            let worker_draw_req_pool = Arc::clone(&self.draw_req_pool);
            let worker_compute_req_pool = Arc::clone(&self.compute_req_pool);
            let worker_cbuf_arc_pool = Arc::clone(&self.cbuf_arc_pool);
            let worker_preamble_arc_pool = Arc::clone(&self.preamble_arc_pool);
            let worker_pending_async = Arc::clone(&self.pending_async);
            let worker_init_hook = self.worker_thread_init.clone();
            let join = thread::Builder::new()
                .name(String::from("viberden-vk-maxwell3d"))
                .spawn(move || {
                    if let Some(hook) = worker_init_hook {
                        hook();
                    }
                    let state = WorkerState {
                        recording: None,
                        config: cfg,
                        #[cfg(test)]
                        allow_d24_unorm_s8,
                        session: None,
                        zpass_without_session: ZPassLedger::default(),
                        depth_reconfigures: worker_depth_reconfigures,
                        d24_emulated_via_d32_count: worker_d24_emulated_count,
                        d24_emulated_via_d32: worker_d24_emulated,
                        d24_unorm_s8_supported: worker_d24_unorm_s8_supported,
                        format_storage_support: worker_format_storage_support,
                        dual_src_blend_supported: worker_dual_src_blend,
                        list_restart: worker_list_restart,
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
                        shared_next_image_id: worker_shared_next_image_id,
                        dirty_surfaces: worker_dirty_surfaces,
                        dirty_ssbos: worker_dirty_ssbos,
                        early_ssbo_lander: worker_early_ssbo_lander,
                        cpu_copies: worker_cpu_copies,
                        has_early_ssbo_lander: worker_has_early_ssbo_lander,
                        swapchain_stats: worker_swapchain_stats,
                        queued_frames: worker_queued_frames,
                        waiting_captures: VecDeque::new(),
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
                        eager_land_armed: false,
                        last_vram_sample: None,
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
        self.last_pre_land_mirror_epoch = 0;
        self.last_pre_land_topology_epoch = 0;
        self.last_pre_land_land_epoch = 0;
        self.pre_land_under_budget = false;
        self.pre_land_clean_keys.clear();
        self.has_optimistic_snapshots = false;
        self.mirror = SurfaceMirror::default();
        self.cached_bindless_heap = None;
        self.last_rt_zeta = None;
        self.rt_zeta_memo.clear();
        self.stage_tex_bank_memo[0].clear();
        self.stage_tex_bank_memo[1].clear();
        self.draw_shaders_cache.clear();
        self.draw_preambles = ByDrawState::default();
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

impl VkMaxwell3dSink {
    fn next_op_seq(&mut self) -> u64 {
        self.op_seq = self.op_seq.wrapping_add(1).max(1);
        self.op_seq
    }

    fn next_work_seq(&mut self) -> WorkSeq {
        let next = self.work_seq.get().wrapping_add(1).max(1);
        self.work_seq = WorkSeq::new(next);
        self.work_seq
    }

    /// Flushes Data-phase SSBO/geometry updates and early-copy plans in stream order when
    /// `ImageStage` rejects a command before submitting its draw or compute message (Rule 7).
    fn flush_buffer_updates(
        &mut self,
        target: worker::ActiveSessionKey,
        ssbo_updates: Vec<crate::maxwell_3d::ResidentSsboUpdate>,
        early_copies: Vec<crate::maxwell_3d::EarlyCopy>,
    ) -> Result<(), GpuExecError> {
        if ssbo_updates.is_empty() && early_copies.is_empty() {
            return Ok(());
        }
        self.send_async_worker_msg(WorkerMsg::ApplyBufferUpdates {
            target,
            ssbo_updates,
            early_copies,
        })
    }
}

#[cfg(test)]
mod tests;
