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
mod constants_ahead;
mod cpu_copies;
mod data_image_split;
mod data_stage;
pub(crate) mod descriptor_cache;
mod dirty_records;
pub(crate) mod dirty_ssbo;
mod dma_blit;
mod draw;
mod exact_draw;
mod geometry;
mod hand_over;
mod handles;
mod heap_candidates;
mod heap_decoders;
mod heap_places;
mod heap_surfaces;
mod image_stage;
mod image_writes;
mod known_pointers;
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
mod spare_buffers;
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
mod undo_journal;
mod worker;
mod written_ssbos;
mod zpass_reports;

use std::collections::VecDeque;
use std::fmt;
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, PoisonError, mpsc};
use std::time::{Duration, Instant};

use viberden_gpu_core::maxwell::list_indirect::{ListDrawWords, ListSlotTable, SLOT_WORDS};
use viberden_gpu_core::maxwell::{GpuExecError, GpuMemoryBus, Maxwell2dBlitOp};
use viberden_hw_spec::maxwell::MaxwellRtFormat;
use viberden_policy::{
    AstcDecodeMode, GpuPointerReadMode, GpuProfileConfig, GpuResidencyMode, HeapTextureReadMode,
    ImageAliasMode, ImageToBufferMode, LinearClearFillMode, PageRewatchMode, PolicySet,
    ReadbackEagerMode,
};
use viberden_session::{DisplayConfig, ResolutionScale, VSyncMode};
use viberden_shader::{DeviceCaps as ShaderDeviceCaps, TranslateConfig, TranslateResult};
use viberden_types::{ContentEpoch, GpuVAddr, PageIndex, WorkSeq};

use crate::fermi_2d_sink::{
    compute_fermi2d_blit_regions, map_fermi2d_format_to_vk, validate_fermi2d_format_class_pair,
};
use crate::maxwell_3d::{
    ListSnapshotSrc, Maxwell3dVertexLayout, Vk3dPerfAtomics, Vk3dPerfSnapshot, is_report_page_id,
};
use crate::maxwell_3d_pool::ShaderBuildCounters;
use crate::maxwell_3d_state::{ListRestart, Maxwell3dSampleCount};
use crate::rdc_capture::RdcCapture;
use crate::resident_surfaces::{DirtySurfaceIndex, FxHashMap, FxHashSet};
use crate::shader_disk_cache::ShaderDiskCache;
use crate::window_presenter::SwapchainPresentStats;
use crate::{ValidationReport, VkBackendError};

use by_draw_state::ByDrawState;
pub use cbufs::CbufCacheDiag;
use cbufs::CbufReadCache;
use cpu_copies::{CpuCopies, DrawnForCpu};
pub use data_image_split::{ActiveDescPools, ImageOp, SplitDataStage, SplitImageStage};
use data_stage::DataStage;
use descriptor_cache::DescriptorPoolCache;
pub(crate) use descriptor_cache::tic_raw_address_is_unmapped;
pub use dirty_ssbo::{
    DataOpSeqGuard, ImageOpSeqGuard, ReportPhysOverlap, ZPassNarrowReason, enter_data_op_seq,
    enter_image_op_seq,
};
use dirty_ssbo::{DirtySsboIndex, TakenSsbos, merge_record_overlays};
pub use dma_blit::DmaBlit;
pub(crate) use exact_draw::span_to_gpu_range;
use geometry::GeomBufferCache;
pub use handles::{
    CPU_READ, EarlyLandOutcome, EarlySsboBatchLandCallback, EarlySsboLandCallback,
    EarlySsboLandItem,
    EarlySsboLandSpans, LandedSsbo, LandedSsbos, QueuedFrame, ResidentLandCommitFn,
    ResidentRearmFn, VkMaxwell3dLandHandle, VkMaxwell3dPresentHandle,
};
use image_stage::ImageStage;
pub use bindless_heap::{global_heap_diag, global_heap_ns_diag, global_heap_slow_why_diag};
pub use clear::global_clear_diag;
pub use compute_ssbos::global_cp_ssbo_diag;
pub use draw::{global_rt_miss_diag, global_tex_memo_abs_diag};
pub use geometry::global_geom_inline_diag;
pub use ssbo_cache::{
    current_ssbo_arm_site, global_draw_ssbo_hot_diag, global_draw_ssbo_miss_diag,
    global_ssbo_no_stamps_samples,
    global_ssbo_patch_diag, global_ssbo_probe_diag,
};
pub use image_writes::{
    ImageWritesInFlight, ImageWritesQuickSnapshot, SharedImageWrites, UnknownWriteSrc,
    WordInFlight, global_image_write_wait_causes, global_unknown_write_src_counts,
};
use known_pointers::KnownPointers;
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
pub use spare_buffers::Texels;
pub use tic::{DecodedTexture2d, MAX_ASTC_DECODED_SURFACE_BYTES};
pub(crate) use tic::{
    TicDecodedData, build_sampler_from_tsc, check_surface_limit,
    compute_block_linear_mip_layout_with_tile_width, decode_tic_metadata_only,
    decode_tic_metadata_with_format, format_tic_unmapped_diagnostic,
    read_tic_texture_data_with_gob_swap_diag, retarget_decoded_texture, tic_format_info,
};
pub use translate::ShaderDumpTarget;
pub(crate) use translate::fnv1a64;
pub use undo_journal::{UndoJournal, UndoJournalDiag, UndoWriteScratch};
pub(crate) use worker::CbufData;
use worker::{
    ActiveSessionKey, COMPUTE_REQ_BATCH_XFER, CbufArcPool, DRAW_REQ_BATCH_XFER,
    MAX_RECYCLED_CBUF_ARCS, MAX_RECYCLED_COMPUTE_REQS, MAX_RECYCLED_DRAW_REQS,
    MAX_RECYCLED_PREAMBLE_ARCS, PendingAsyncMsgs, WorkerMsg,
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
    /// Shaders of earlier runs, which the driver is shown before a draw needs them. Part of the
    /// configuration because a sink that presents to a window opens its device at once.
    pub known_shaders: Option<Arc<ShaderDiskCache>>,
    /// Live per-process `DEVICE_LOCAL` VRAM usage published by the Vulkan worker.
    pub vram_usage: Arc<crate::VramUsageCounters>,
    /// What the data stage and the front tell each other about constants.
    pub constants: Arc<viberden_gpu_core::maxwell::ConstantsShared>,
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
            known_shaders: None,
            vram_usage: Arc::default(),
            constants: Arc::default(),
            turing_gob_swap: false,
            gpu_profile: GpuProfileConfig::default(),
        }
    }
}

/// Safe `Send` [`Maxwell3dDrawSink`] delegating Maxwell 3D clears and draws to a lazily spawned
/// single-owner Vulkan 1.3 [`Maxwell3dVkSession`] thread.
pub struct VkMaxwell3dSink {
    data: DataStage,
    image: ImageStage,
}

impl fmt::Debug for VkMaxwell3dSink {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("VkMaxwell3dSink")
            .field("validation", &self.image.config.validation)
            .field("worker_spawned", &self.image.worker.is_some())
            .field(
                "worker_alive",
                &self
                    .image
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
    pub fn new(mut config: VkMaxwell3dSinkConfig) -> Self {
        config.constants = Arc::new(viberden_gpu_core::maxwell::ConstantsShared::new(
            config.policies.constants_ahead_mode(),
        ));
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
        let uses_known_pointers =
            config.policies.gpu_pointer_read_mode() == GpuPointerReadMode::Known;
        let ssbo_content_cache = SsboContentCache {
            known_pointers: uses_known_pointers
                .then(|| KnownPointers::new(Arc::clone(&dirty_ssbos), Arc::clone(&perf))),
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
        let back_ubo_ring = Arc::new(crate::upload_arena::SharedDirectUboRing::new_back());
        let front_ubo_ring = Arc::new(crate::upload_arena::SharedDirectUboRing::new_front());
        let cbuf_arc_pool: CbufArcPool =
            Arc::new(Mutex::new(Vec::with_capacity(MAX_RECYCLED_CBUF_ARCS)));
        let cbuf_read_cache = CbufReadCache {
            dirty_ssbos: Arc::clone(&dirty_ssbos),
            shared_arc_pool: Some(Arc::clone(&cbuf_arc_pool)),
            back_ubo_ring: (residency_mode == GpuResidencyMode::Resident)
                .then(|| Arc::clone(&back_ubo_ring)),
            ..CbufReadCache::default()
        };
        let mut texture_cache =
            TextureDecodeCache::with_residency_and_gob_swap(residency_mode, turing_gob_swap);
        texture_cache.gpu_astc_decode = config.policies.astc_decode_mode() == AstcDecodeMode::Gpu;
        texture_cache.keeps_heap_textures =
            config.policies.heap_texture_read_mode() == HeapTextureReadMode::Known;
        texture_cache.dirty_ssbos = Arc::clone(&dirty_ssbos);
        texture_cache.perf = Some(Arc::clone(&perf));
        let mut descriptor_pool_cache = DescriptorPoolCache::default();
        descriptor_pool_cache.perf = Some(Arc::clone(&perf));
        let worker_tx_shared = Arc::new(Mutex::new(None));
        let pending_async = Arc::new(PendingAsyncMsgs::default());
        let urgent_early_land = Arc::new(worker::UrgentEarlyLandQueue::default());
        let dirty_surfaces = Arc::new(DirtySurfaceIndex::default());
        let early_ssbo_lander: Arc<Mutex<Option<Arc<EarlySsboBatchLandCallback>>>> =
            Arc::new(Mutex::new(None));
        let has_early_ssbo_lander = Arc::new(AtomicBool::new(false));
        let undo_journal = Arc::new(Mutex::new(None));
        let images_op_progress = Arc::new(Mutex::new(None));
        let last_sent_image_op = Arc::new(Mutex::new(None));
        let resident_rt_landings = Arc::new(AtomicU64::new(0));
        let copies_early = config.policies.readback_eager_mode() == ReadbackEagerMode::History;
        let cpu_copies = Arc::new(CpuCopies::new(copies_early));
        let cached_land_handle = VkMaxwell3dLandHandle {
            worker_tx: Arc::clone(&worker_tx_shared),
            pending_async: Arc::clone(&pending_async),
            urgent_early_land,
            dirty_surfaces: Arc::clone(&dirty_surfaces),
            dirty_ssbos: Arc::clone(&dirty_ssbos),
            early_ssbo_lander: Arc::clone(&early_ssbo_lander),
            has_early_ssbo_lander: Arc::clone(&has_early_ssbo_lander),
            resident_rt_landings: Arc::clone(&resident_rt_landings),
            turing_gob_swap,
            perf: Arc::clone(&perf),
            cpu_copies: Arc::clone(&cpu_copies),
            undo_journal: Arc::clone(&undo_journal),
            images_op_progress: Arc::clone(&images_op_progress),
            last_sent_image_op,
            forgets_leftovers: config.policies.image_to_buffer_mode() == ImageToBufferMode::Forget,
            front_ubo_ring: (residency_mode == GpuResidencyMode::Resident)
                .then(|| Arc::clone(&front_ubo_ring)),
        };
        let preamble_arc_pool =
            Arc::new(Mutex::new(Vec::with_capacity(MAX_RECYCLED_PREAMBLE_ARCS)));
        let list_slots = Arc::new(ListSlotTable::new());
        let eager_ssbo_written_in_submit = Arc::new(AtomicBool::new(false));
        let dirty_ssbo_surface_overlap_gen = Arc::new(AtomicU64::new(0));
        let ssbo_alias_rejects = Arc::new(AtomicU64::new(0));
        let compute_dummy_target = ActiveSessionKey::single(
            1,
            1,
            MaxwellRtFormat::A8B8G8R8Unorm,
            None,
            Maxwell3dSampleCount::S1,
        );
        let data = DataStage {
            config: config.clone(),
            translate_config,
            device_caps_synced: false,
            last_device_local_bytes: u64::MAX,
            rt_alias_valid_cache: Vec::with_capacity(8),
            linear_clear_fill_enabled,
            ssbo_probed_bytes: 0,
            ssbo_alias_rejects: Arc::clone(&ssbo_alias_rejects),
            ssbo_bind_range_cap_hits: 0,
            ssbo_cap_logs: Vec::new(),
            ssbo_content_cache,
            geom_buffer_cache,
            cbuf_read_cache,
            constants: None,
            shader_bytecode_cache: ShaderBytecodeCache::default(),
            shader_translation_cache: FxHashMap::default(),
            shader_translation_fifo: VecDeque::new(),
            zero_cbuf_bindings: Arc::new(AtomicU64::new(0)),
            last_vk_error: None,
            shader_watchdog_reports: 0,
            shaders_ignoring_shading_rate: 0,
            last_shader_watchdog: None,
            shader_dump: None,
            shader_disk_cache: None,
            failed_shader_dump_errors: 0,
            last_failed_shader_dump_error: None,
            op_seq: 0,
            work_seq: WorkSeq::new(0),
            dirty_surfaces: Arc::clone(&dirty_surfaces),
            dirty_ssbos: Arc::clone(&dirty_ssbos),
            eager_ssbo_written_in_submit: Arc::clone(&eager_ssbo_written_in_submit),
            phys_range_cache: PhysRangeCache::with_perf(Arc::clone(&perf)),
            perf: Arc::clone(&perf),
            preamble_arc_pool: Arc::clone(&preamble_arc_pool),
            local_preamble_arc_pool: Vec::with_capacity(MAX_RECYCLED_PREAMBLE_ARCS),
            recycled_preamble_boxes: Vec::with_capacity(16),
            scratch_evicted_preambles: Vec::new(),
            scratch_mesh_cmd: None,
            compute_dummy_target,
            scratch_cbufs: Vec::new(),
            scratch_compute_cbufs: Vec::new(),
            scratch_compute_cbuf_ids: Vec::new(),
            scratch_compute_resident_ubos: Vec::new(),
            scratch_compute_ssbo_acc: StageSsboAcc::default(),
            scratch_compute_out_ssbos: Vec::new(),
            scratch_compute_out_owners: Vec::new(),
            mesh_programs: MeshProgramCache::default(),
            scratch_cbuf_ids: Vec::new(),
            scratch_resident_ubos: Vec::new(),
            scratch_blend_states: Vec::new(),
            scratch_vertex_layout: Maxwell3dVertexLayout::default(),
            scratch_vertex_buffers: Vec::new(),
            scratch_resident_vbs: Vec::new(),
            scratch_non_ssbo_ranges: Vec::new(),
            scratch_compute_rw_meta: Vec::new(),
            scratch_written_ranges: Vec::new(),
            scratch_written_segments: Vec::new(),
            scratch_restamped_beside: Vec::new(),
            scratch_reg_transitions: Vec::new(),
            scratch_subreg_transitions: Vec::new(),
            scratch_early_copies: Vec::new(),
            scratch_ctx_rts: Vec::new(),
            scratch_ctx_formats: Vec::new(),
            scratch_ssbo_acc: StageSsboAcc::default(),
            scratch_ssbo_owners: Vec::new(),
            draw_shaders_cache: FxHashMap::default(),
            draw_preambles: ByDrawState::default(),
            ro_ssbo_windows: [ssbo_cache::RoSsboWindowHint::default();
                ssbo_cache::RO_SSBO_WINDOW_SLOTS],
            ro_ssbo_windows_len: 0,
            local_dirty_ssbo_spans: FxHashMap::default(),
            local_dirty_ssbo_gen: 0,
            local_read_pieces: Vec::new(),
            local_read_history_gen: 0,
            submit_seq: 0,
            caches_used_since_sync: false,
            scratch_tex_handles_vs: Vec::new(),
            scratch_tex_handles_fs: Vec::new(),
            draw_scratch_pool: Vec::with_capacity(512),
            compute_scratch_pool: Vec::with_capacity(256),
            local_shader_tr_hits: 0,
            local_draw_ssbo_memo_hits: 0,
            list_slots: Arc::clone(&list_slots),
        };
        let image = ImageStage {
            zpass_reports: ZPassReports::default(),
            rdc_capture: None,
            worker_thread_init: None,
            drop_worker_thread_init: None,
            config,
            #[cfg(test)]
            allow_d24_unorm_s8: true,
            device_caps_synced: false,
            image_alias_on_gpu,
            clear_only_surface_ids: FxHashSet::default(),
            clear_exact_pending: FxHashMap::default(),
            clear_exact_unsafe: FxHashSet::default(),
            learned_rt_extents: FxHashMap::default(),
            learned_rt_unsafe: FxHashSet::default(),
            learned_rt_epoch: 0,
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
            ssbo_alias_rejects,
            texture_cache,
            image_inline_page_epochs: cbufs::InlinePageEpochTable::page_only(),
            scratch_buffers: DrawScratchBuffers::default(),
            null_texture_bindings: Arc::new(AtomicU64::new(0)),
            bindless_heap_null_slots: Arc::new(AtomicU64::new(0)),
            bindless_heap_draws: Arc::new(AtomicU64::new(0)),
            bindless_heap_textures: Arc::new(AtomicU64::new(0)),
            d24_emulated_via_d32_count: Arc::new(AtomicU64::new(0)),
            d24_emulated_via_d32: Arc::new(AtomicBool::new(false)),
            d24_unorm_s8_supported: Arc::new(AtomicBool::new(false)),
            format_storage_support: Arc::new(Mutex::new(FxHashMap::default())),
            local_format_storage_cache: FxHashMap::default(),
            dual_src_blend_supported: Arc::new(AtomicBool::new(false)),
            list_restart: Arc::new(AtomicU8::new(0)),
            conditional_rendering_supported: Arc::new(AtomicBool::new(false)),
            demote_supported: Arc::new(AtomicBool::new(false)),
            storage_image_extended_formats_supported: Arc::new(AtomicBool::new(true)),
            device_local_bytes: Arc::new(AtomicU64::new(0)),
            last_device_local_bytes: u64::MAX,
            back_ubo_ring,
            front_ubo_ring,
            depth_fallback_logs: Arc::new(Mutex::new(Vec::new())),
            last_vk_error: None,
            worker_tx_shared,
            pending_async,
            dirty_surfaces,
            dirty_ssbos,
            early_ssbo_lander,
            has_early_ssbo_lander,
            eager_ssbo_written_in_submit,
            dirty_ssbo_surface_overlap_gen,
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
            applied_mirror_forget_seq: 0,
            last_pre_land_mirror_epoch: 0,
            last_pre_land_topology_epoch: 0,
            last_pre_land_land_epoch: 0,
            pre_land_under_budget: false,
            pre_land_clean_keys: FxHashMap::default(),
            validated_clean_surfaces: FxHashMap::default(),
            swapchain_stats: Arc::new(Mutex::new(SwapchainPresentStats::initial(initial_vsync))),
            queued_frames: Arc::default(),
            perf,
            async_error: Arc::new(image_stage::AsyncErrorSlot::new()),
            draw_req_pool: Arc::new(Mutex::new(Vec::with_capacity(MAX_RECYCLED_DRAW_REQS))),
            local_draw_req_pool: Vec::with_capacity(DRAW_REQ_BATCH_XFER),
            compute_req_pool: Arc::new(Mutex::new(Vec::with_capacity(MAX_RECYCLED_COMPUTE_REQS))),
            local_compute_req_pool: Vec::with_capacity(COMPUTE_REQ_BATCH_XFER),
            cbuf_arc_pool,
            preamble_arc_pool,
            compute_dummy_target,
            scratch_alias_resolved_ends: Vec::new(),
            scratch_alias_spans: Vec::new(),
            scratch_alias_raw: Vec::new(),
            scratch_alias_non_ssbo: Vec::new(),
            scratch_alias_all: Vec::new(),
            scratch_resident_rts: Vec::new(),
            scratch_resident_textures: Vec::new(),
            scratch_normal_textures: Vec::new(),
            scratch_non_ssbo_ranges: Vec::new(),
            scratch_raw_watched: Vec::new(),
            scratch_raw_watched_regions: Vec::new(),
            scratch_raw_watched_pages: Vec::new(),
            scratch_raw_watched_tex_pages: Vec::new(),
            scratch_raw_watched_desc_words: Vec::new(),
            scratch_raw_memory: Vec::new(),
            scratch_written_ranges: Vec::new(),
            scratch_uploaded_draw_textures: Vec::new(),
            scratch_rt_keys: Vec::new(),
            scratch_active_write_ranges: Vec::new(),
            scratch_res_tex_normalized: Vec::new(),
            scratch_res_tex_ranges: Vec::new(),
            last_rt_zeta: None,
            rt_zeta_memo: FxHashMap::default(),
            partial_clean_watches: FxHashMap::default(),
            draw_seq: 0,
            local_tex_memo_hits: 0,
            local_resident_rt_hits: 0,
            local_img_dep_draws: 0,
            local_img_dep_crossings: 0,
            stage_tex_bank_memo: [FxHashMap::default(), FxHashMap::default()],
            last_stage_tex_memo: [FxHashMap::default(), FxHashMap::default()],
            last_stage_tex_hit_mh: [0, 0],
            validated_desc_words: vec![image_stage::ValidatedDescWordSlot::EMPTY; 4096]
                .into_boxed_slice(),
            changed_mappings: stage_memory::ChangedMappings::default(),
            stage_tex_bank_seen: [
                vec![0u64; 65_536].into_boxed_slice(),
                vec![0u64; 65_536].into_boxed_slice(),
            ],
            cpu_copies,
            drawn_for_cpu: DrawnForCpu::default(),
            descriptor_pool_cache,
            submit_seq: 0,
            resident_write_seq: 0,
            cached_bindless_heap: None,
            heap_unsent: false,
            cached_land_handle,
            list_slots,
            selected_zpass_counter: None,
            defer_clear_trims_active: false,
            deferred_clear_trims: Vec::new(),
        };
        let mut sink = Self { data, image };
        if has_window_present {
            // Spawn the worker immediately so CPU-fallback presents and screenshots work even
            // before the first Maxwell 3D draw/clear arrives.
            let _ = sink.image.ensure_worker();
        }
        sink
    }

    /// Attaches a one-shot initialization hook executed on the `viberden-vk-maxwell3d` owner
    /// thread (immediately via `WorkerMsg::RunInitHook` if already running, or on thread startup).
    pub fn set_worker_thread_init(&mut self, hook: Arc<dyn Fn() + Send + Sync>) {
        if let Some(ref worker) = self.image.worker {
            let _ = worker.tx.send(WorkerMsg::RunInitHook(Arc::clone(&hook)));
        }
        self.image.worker_thread_init = Some(hook);
    }

    /// Attaches a one-shot initialization hook executed on the `viberden-vk-drop` background
    /// teardown thread so WDDM handle destruction stays off dedicated GPU pipeline cores.
    pub fn set_drop_worker_thread_init(&mut self, hook: Arc<dyn Fn() + Send + Sync>) {
        if let Some(ref worker) = self.image.worker {
            let _ = worker
                .tx
                .send(WorkerMsg::RunDropInitHook(Arc::clone(&hook)));
        }
        self.image.drop_worker_thread_init = Some(hook);
    }

    /// Returns cumulative resident GPU-to-GPU 2D blits executed via [`Self::try_resident_blit_2d`].
    #[must_use]
    pub fn resident_2d_blits(&self) -> u64 {
        self.image.resident_2d_blits.load(Ordering::Relaxed)
    }

    /// Returns cumulative resident command-buffer batch flushes submitted by the GPU worker.
    #[must_use]
    pub fn resident_batch_flushes(&self) -> u64 {
        self.image.resident_batch_flushes.load(Ordering::Relaxed)
    }

    /// Flushes any queued asynchronous GPU messages to the Vulkan worker thread at a real GPFIFO
    /// submit boundary.
    pub fn flush_pending_async_msgs(&mut self) -> Result<(), GpuExecError> {
        self.data.caches_used_since_sync = false;
        let next_seq = self.data.submit_seq.wrapping_add(1).max(1);
        self.data.submit_seq = next_seq;
        self.image.submit_seq = next_seq;
        self.data.dirty_ssbos.on_submit_boundary(next_seq);
        self.data.ssbo_content_cache.on_submit_boundary();
        self.data.cbuf_read_cache.on_submit_boundary();
        self.data.geom_buffer_cache.on_submit_boundary();
        self.image.descriptor_pool_cache.on_submit_boundary();
        if self
            .data
            .eager_ssbo_written_in_submit
            .swap(false, Ordering::AcqRel)
        {
            self.image
                .send_async_worker_msg(WorkerMsg::EndSubmitEagerLand)?;
        }
        self.image.ask_for_cpu_copies()?;
        self.image.flush_pending_async_msgs_only()
    }

    /// Flushes any deferred resident command-buffer batch on the Vulkan worker thread.
    pub fn flush_pending_batch(&mut self) -> Result<(), GpuExecError> {
        self.image.flush_pending_batch()
    }

    /// Returns `true` if `op` is eligible for resident GPU-to-GPU 2D blit execution.
    #[must_use]
    pub fn can_execute_resident_2d_blit(&self, op: &Maxwell2dBlitOp) -> bool {
        if self.image.config.residency_mode == GpuResidencyMode::Exact {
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
        self.image.perf.snapshot()
    }

    /// The most frequent 2D resident blit shapes observed via `try_resident_blit_2d`.
    #[must_use]
    pub fn rblit_shapes(&self, count: usize) -> Vec<(String, u64)> {
        self.image.perf.top_rblit_shapes(count)
    }

    /// Top `(rel_off, dirty_len, bounded)` overlaps for `gpu read(ssbo_ptr)` buffer landings.
    #[must_use]
    pub fn ssbo_ptr_overlaps(&self, count: usize) -> Vec<((u64, u64, bool), u64)> {
        self.image.perf.top_ssbo_ptr_overlaps(count)
    }

    /// Top `(written_bytes, write_bounded)` SSBO shapes receiving CPU write overlays.
    #[must_use]
    pub fn overlay_targets(&self, count: usize) -> Vec<((u64, bool), u64)> {
        self.data.dirty_ssbos.top_overlay_targets(count)
    }

    /// Number of early SSBO landings blocked because a taken overlay `Patch` had not yet been
    /// applied by `VulkanWorker`.
    #[must_use]
    pub fn early_land_blocked_in_flight_overlay(&self) -> u64 {
        self.data.dirty_ssbos.early_land_blocked_in_flight_overlay()
    }

    /// The most frequent reasons to send drawn images through guest memory: what asked for it, the
    /// surfaces that were there and how often it happened.
    #[must_use]
    pub fn image_landings(&self, count: usize) -> Vec<(String, u64)> {
        self.image.perf.image_landings.most_frequent(count)
    }

    /// Number of times a whole-page `ZPass` report was narrowed to exact-byte tracking.
    #[must_use]
    pub fn zpass_narrowed(&self) -> u64 {
        self.data.dirty_ssbos.zpass_narrowed()
    }

    /// Breakdown of whole-page `ZPass` report narrowings by reason `(write, watch, producer)`.
    #[must_use]
    pub fn zpass_narrow_counts(&self) -> (u64, u64, u64) {
        self.data.dirty_ssbos.zpass_narrow_counts()
    }

    /// Snapshot of `CbufReadCache` slow-path, arming, and eviction counters.
    #[must_use]
    pub fn cbuf_diag(&self) -> cbufs::CbufCacheDiag {
        self.data.cbuf_read_cache.diag()
    }

    /// The waits for buffers that programs wrote which took longest together: who read them, how
    /// often, and the time.
    #[must_use]
    pub fn buffer_landings(&self, count: usize) -> Vec<(String, u64, Duration)> {
        self.image.perf.buffer_landings.longest(count)
    }

    /// Copies of images made for the CPU, and its reads that they answered.
    #[must_use]
    pub fn cpu_copy_counts(&self) -> (u64, u64) {
        self.image.cpu_copies.counts()
    }

    /// Returns a cloneable [`VkMaxwell3dLandHandle`] for on-demand landing of dirty resident surfaces.
    #[must_use]
    pub fn land_handle(&self) -> VkMaxwell3dLandHandle {
        self.image.cached_land_handle.clone()
    }

    /// What the data stage of this sink and a front that looks up constants tell each other.
    #[must_use]
    pub fn constants(&self) -> Arc<viberden_gpu_core::maxwell::ConstantsShared> {
        Arc::clone(&self.data.config.constants)
    }

    /// Returns the shared SL-5 indirect command-list slot table owned by this sink.
    #[must_use]
    pub fn list_slots(&self) -> Arc<ListSlotTable> {
        Arc::clone(&self.data.list_slots)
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
        if self.data.config.residency_mode != GpuResidencyMode::Exact {
            self.data.ssbo_content_cache.sync_landed_ssbos(bus);
            if let Some((content_id, offset)) =
                self.data.ssbo_content_cache.try_bind_dirty_ssbo_as_vb(
                    gpu_va.get(),
                    byte_len,
                    None,
                    Some(&self.data.dirty_surfaces),
                    bus,
                )
            {
                let ssbo_updates = self.data.ssbo_content_cache.take_pending_updates();
                self.image
                    .send_async_worker_msg(WorkerMsg::SnapshotListWordsAsync(Box::new(
                        worker::SnapshotListWordsAsyncMsg {
                            target: self.image.compute_dummy_target,
                            slot,
                            src: ListSnapshotSrc::ResidentSsbo { content_id, offset },
                            count,
                            draw_words,
                            ssbo_updates,
                        },
                    )))?;
                self.data
                    .list_slots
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
        self.image
            .send_async_worker_msg(WorkerMsg::SnapshotListWordsAsync(Box::new(
                worker::SnapshotListWordsAsyncMsg {
                    target: self.image.compute_dummy_target,
                    slot,
                    src: ListSnapshotSrc::InlineWords(words),
                    count,
                    draw_words,
                    ssbo_updates: Vec::new(),
                },
            )))?;
        self.data
            .list_slots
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
        self.data.caches_used_since_sync = true;
        if count == 0 || u32::from(first_word).saturating_add(u32::from(count)) > SLOT_WORDS {
            return Err(GpuExecError::InvalidSurface("invalid_list_slot_word_index"));
        }
        let byte_len = u64::from(count).saturating_mul(4);
        if self.data.config.residency_mode != GpuResidencyMode::Exact {
            let align = u64::from(
                self.data
                    .translate_config
                    .device_caps
                    .effective_ssbo_offset_align(),
            )
            .max(16);
            let aligned_base = dst_va.get() & !(align.saturating_sub(1));
            let req_len = dst_va
                .get()
                .saturating_sub(aligned_base)
                .saturating_add(byte_len);
            if let Ok((bytes, _)) = self.data.ssbo_content_cache.get_or_probe_for_access(
                aligned_base,
                BindingReach::exactly(req_len),
                align,
                true,
                Some(&self.data.dirty_surfaces),
                Some(&self.data.perf),
                bus,
            ) && bytes.content_id != 0
            {
                let entry_base = aligned_base.saturating_sub(bytes.offset as u64);
                let dst_offset = dst_va.get().saturating_sub(entry_base);
                let mut early_copies = Vec::new();
                let op_seq = self.data.next_op_seq();
                self.data.register_written_ssbos(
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
                if early_copies
                    .iter()
                    .any(crate::maxwell_3d::EarlyCopy::has_bytes)
                {
                    self.data
                        .eager_ssbo_written_in_submit
                        .store(true, Ordering::Release);
                }
                let ssbo_updates = self.data.ssbo_content_cache.take_pending_updates();
                self.image
                    .send_async_worker_msg(WorkerMsg::LandListWordsAsync(Box::new(
                        worker::LandListWordsAsyncMsg {
                            target: self.image.compute_dummy_target,
                            slot,
                            first_word,
                            count,
                            dst_content_id: bytes.content_id,
                            dst_offset,
                            ssbo_updates,
                            early_copies,
                        },
                    )))?;
                self.data
                    .list_slots
                    .owed_words_landed
                    .fetch_add(u64::from(count), Ordering::Relaxed);
                return Ok(());
            }
        }
        let mut raw = [0_u32; SLOT_WORDS as usize];
        self.read_list_slots_inner(&[slot], &mut raw)?;
        self.data
            .list_slots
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
        self.data
            .list_slots
            .owed_words_landed
            .fetch_add(u64::from(count), Ordering::Relaxed);
        Ok(())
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
            .image
            .ensure_worker_flushed()?
            .send(WorkerMsg::ReadListSlots(Box::new(
                worker::ReadListSlotsMsg {
                    slots: slots.to_vec(),
                    reply: reply_tx,
                },
            )));
        if send_res.is_err() {
            self.image.last_vk_error = Some(String::from("vk_worker_disconnected"));
            return Err(GpuExecError::InvalidSurface("vk_worker_disconnected"));
        }
        let words = self.image.finish_worker_reply(reply_rx.recv())?;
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
        self.data.ssbo_content_cache.sync_landed_ssbos(bus);
        let TakenSsbos {
            records: dirty,
            in_flight,
            ..
        } = self.data.dirty_ssbos.take_all();
        if dirty.is_empty() {
            return Ok((0, 0));
        }
        let t0 = Instant::now();
        if let Err(err) = self.image.flush_pending_async_msgs_only() {
            self.data.dirty_ssbos.restore_records(dirty);
            return Err(err);
        }
        let tx = {
            let guard = self
                .image
                .worker_tx_shared
                .lock()
                .unwrap_or_else(PoisonError::into_inner);
            guard.clone()
        };
        let Some(tx) = tx else {
            self.data.dirty_ssbos.restore_records(dirty);
            return Err(GpuExecError::InvalidSurface("vk_worker_disconnected"));
        };
        let (reply_tx, reply_rx) = mpsc::sync_channel(1);
        if tx
            .send(WorkerMsg::ReadbackDirtySsbos(Box::new(
                worker::ReadbackDirtySsbosMsg {
                    parts: None,
                    reply: reply_tx,
                },
            )))
            .is_err()
        {
            self.data.dirty_ssbos.restore_records(dirty);
            return Err(GpuExecError::InvalidSurface("vk_worker_disconnected"));
        }
        let worker::DirtySsbosReadback {
            readbacks: diffs,
            applied_overlay_patch_seq,
        } = match self.image.finish_worker_reply(reply_rx.recv()) {
            Ok(reply) => reply,
            Err(err) => {
                self.data.dirty_ssbos.restore_records(dirty);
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
                self.data.ssbo_content_cache.apply_gpu_writeback_spans(
                    (rec.entry_base, rec.content_id),
                    &spans,
                    bus,
                )?;
            } else if !is_report_page_id(rec.content_id) {
                self.data
                    .ssbo_content_cache
                    .clear_entry_gpu_dirty(rec.entry_base, rec.content_id);
            }
        }
        drop(in_flight);
        for rec in &dirty {
            self.data.ssbo_content_cache.release_landed(rec.content_id);
        }
        let wb_ns = u64::try_from(t0.elapsed().as_nanos()).unwrap_or(u64::MAX);
        Ok((wb_bytes, wb_ns))
    }

    /// Returns a cloneable [`VkMaxwell3dPresentHandle`] when direct WSI window presentation is
    /// configured via [`VkMaxwell3dSinkConfig::window_present`], or `None` in headless mode.
    #[must_use]
    pub fn present_handle(&self) -> Option<VkMaxwell3dPresentHandle> {
        self.image.config.window_present.as_ref()?;
        Some(VkMaxwell3dPresentHandle {
            worker_tx: Arc::clone(&self.image.worker_tx_shared),
            shader_builds: Arc::clone(&self.image.config.shader_builds),
            vram_usage: Arc::clone(&self.image.config.vram_usage),
            constants: Arc::clone(&self.image.config.constants),
            swapchain_stats: Arc::clone(&self.image.swapchain_stats),
            queued_frames: Arc::clone(&self.image.queued_frames),
        })
    }

    /// Returns cumulative resident RT/ZETA hits.
    #[must_use]
    pub fn resident_rt_hits(&self) -> u64 {
        self.image.resident_rt_hits.load(Ordering::Relaxed)
    }

    /// Returns cumulative resident RT/ZETA misses.
    #[must_use]
    pub fn resident_rt_misses(&self) -> u64 {
        self.image.resident_rt_misses.load(Ordering::Relaxed)
    }

    /// Returns cumulative resident RT/ZETA landings to guest RAM.
    #[must_use]
    pub fn resident_rt_landings(&self) -> u64 {
        self.image.resident_rt_landings.load(Ordering::Relaxed)
    }

    /// Returns cumulative resident RT-as-texture direct binding hits.
    #[must_use]
    pub fn resident_rt_as_tex_hits(&self) -> u64 {
        self.image.resident_rt_as_tex_hits.load(Ordering::Relaxed)
    }

    /// Returns cumulative resident RT feedback-loop GPU-to-GPU copies.
    #[must_use]
    pub fn resident_rt_feedback_copies(&self) -> u64 {
        self.image
            .resident_rt_feedback_copies
            .load(Ordering::Relaxed)
    }

    /// Returns cumulative `GpuResidencyMode::Verify` RT/ZETA mismatches.
    #[must_use]
    pub fn rt_verify_mismatches(&self) -> u64 {
        self.image.rt_verify_mismatches.load(Ordering::Relaxed)
    }

    /// Returns cumulative `GpuResidencyMode::Verify` draws skipped due to resident texture bindings (`[D4]`).
    #[must_use]
    pub fn rt_verify_skipped(&self) -> u64 {
        self.image.rt_verify_skipped.load(Ordering::Relaxed)
    }

    #[cfg(test)]
    pub(crate) fn new_with_d24_unorm_s8(config: VkMaxwell3dSinkConfig, allow_d24: bool) -> Self {
        let mut sink = Self::new(config);
        sink.image.allow_d24_unorm_s8 = allow_d24;
        sink
    }

    /// List topologies the host restarts by itself.
    fn host_list_restart(&self) -> ListRestart {
        ListRestart::from_bits(self.image.list_restart.load(Ordering::Acquire))
    }

    /// Returns `true` if the dedicated Vulkan owner thread has been lazily spawned.
    #[must_use]
    pub const fn has_spawned_worker(&self) -> bool {
        self.image.worker.is_some()
    }

    /// Returns the last [`VkBackendError`] message captured from the Vulkan owner thread, if any.
    #[must_use]
    pub fn last_vk_error(&self) -> Option<&str> {
        self.image
            .last_vk_error
            .as_deref()
            .or(self.data.last_vk_error.as_deref())
    }

    /// Shaders that pick a coarse shading rate, which this backend draws at one sample per pixel.
    #[must_use]
    pub const fn shaders_ignoring_shading_rate(&self) -> u64 {
        self.data.shaders_ignoring_shading_rate
    }

    /// Returns the cumulative count of shader translation watchdog alerts observed by this sink.
    #[must_use]
    pub const fn shader_watchdog_reports(&self) -> u64 {
        self.data.shader_watchdog_reports
    }

    /// Returns the most recent formatted shader translation watchdog alert, if any.
    #[must_use]
    pub fn last_shader_watchdog(&self) -> Option<&str> {
        self.data.last_shader_watchdog.as_deref()
    }

    /// Returns the cumulative count of compiled Vulkan graphics pipelines evicted by the session pool.
    #[must_use]
    pub fn pipelines_evicted(&self) -> u64 {
        self.image.pipelines_evicted.load(Ordering::Relaxed)
    }

    /// Returns the count of validated disk `VkPipelineCache` blobs loaded when opening sessions.
    #[must_use]
    pub fn pipeline_cache_loaded(&self) -> u64 {
        self.image.pipeline_cache_loaded.load(Ordering::Relaxed)
    }

    /// Returns the count of corrupted/mismatched disk `VkPipelineCache` files rejected and rebuilt clean.
    #[must_use]
    pub fn pipeline_cache_rebuilt(&self) -> u64 {
        self.image.pipeline_cache_rebuilt.load(Ordering::Relaxed)
    }

    /// Returns the count of `VkPipelineCache` blobs atomically saved to disk on teardown.
    #[must_use]
    pub fn pipeline_cache_saved(&self) -> u64 {
        self.image.pipeline_cache_saved.load(Ordering::Relaxed)
    }

    /// Returns the count of `VkPipelineCache` export/I/O errors encountered during teardown save.
    #[must_use]
    pub fn pipeline_cache_save_errors(&self) -> u64 {
        self.image
            .pipeline_cache_save_errors
            .load(Ordering::Relaxed)
    }

    /// Returns the most recent `VkPipelineCache` export/I/O save error, if any.
    #[must_use]
    pub fn last_pipeline_cache_save_error(&self) -> Option<String> {
        self.image
            .last_pipeline_cache_save_error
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
        self.data.draw_shaders_cache.clear();
        self.data.draw_preambles = ByDrawState::default();
        self.image.zpass_reports.on_worker_reset();
        self.image.shutdown_worker();
    }

    /// Returns cumulative bytes conservatively marked dirty by `ReadWrite` SSBO readbacks (`#241`).
    #[must_use]
    pub fn ssbo_conservative_dirty_bytes(&self) -> u64 {
        self.image
            .ssbo_conservative_dirty_bytes
            .load(Ordering::Relaxed)
    }

    /// Cumulative draws with OOB vertex/index buffers tolerated via zero-padding / `robustBufferAccess`.
    #[must_use]
    pub fn oob_vertex_index_draws(&self) -> u64 {
        self.image.oob_vertex_index_draws.load(Ordering::Relaxed)
    }

    /// Cumulative null texture bindings recorded for OOB or zeroed TIC descriptors.
    #[must_use]
    pub fn null_texture_bindings(&self) -> u64 {
        self.image.null_texture_bindings.load(Ordering::Relaxed)
    }

    /// Cumulative bindless heap `(draws, populated slots fetched, populated TICs left null)`.
    #[must_use]
    pub fn bindless_heap_stats(&self) -> (u64, u64, u64) {
        (
            self.image.bindless_heap_draws.load(Ordering::Relaxed),
            self.image.bindless_heap_textures.load(Ordering::Relaxed),
            self.image.bindless_heap_null_slots.load(Ordering::Relaxed),
        )
    }

    /// Storage buffers bound as zeros because nothing is mapped at the address the guest gave.
    #[must_use]
    pub fn unmapped_ssbo_bindings(&self) -> u64 {
        self.image.perf.unmapped_ssbos.load(Ordering::Relaxed)
    }

    /// Buffer textures of draws and dispatches: `(bindings served by a kept buffer, uploads, bytes
    /// uploaded)`.
    #[must_use]
    pub fn texel_buffer_counts(&self) -> (u64, u64, u64) {
        self.image.perf.texel_buffers.get()
    }

    /// Cumulative zero-filled fallback constant buffer bindings in 3D draws.
    #[must_use]
    pub fn zero_cbuf_bindings(&self) -> u64 {
        self.data.zero_cbuf_bindings.load(Ordering::Relaxed)
    }

    /// Cumulative bytes probed from guest memory across raw-pointer SSBO fetches (`D-W22P1-1`).
    #[must_use]
    pub const fn ssbo_probed_bytes(&self) -> u64 {
        self.data.ssbo_probed_bytes
    }

    /// Cumulative GPU texture decode cache hits (`#280 [D6]`).
    #[must_use]
    pub const fn texture_cache_hits(&self) -> u64 {
        self.image.texture_cache.hits
    }

    /// Cumulative GPU texture decode cache misses (`#280 [D6]`).
    #[must_use]
    pub const fn texture_cache_misses(&self) -> u64 {
        self.image.texture_cache.misses
    }

    /// Cumulative count of resident RO textures promoted to `Volatile` after repeated CPU writes (`Lote 3B`).
    #[must_use]
    pub const fn volatile_promotions(&self) -> u64 {
        self.image.texture_cache.volatile_promotions
    }

    /// Cumulative O(1) epoch fast-path hits in the texture decode cache (`#375`).
    #[must_use]
    pub const fn epoch_fast_hits(&self) -> u64 {
        self.image.texture_cache.epoch_fast_hits
    }

    /// Cumulative page-epoch fallback hits in the texture decode cache (`#375`).
    #[must_use]
    pub const fn epoch_fallback_hits(&self) -> u64 {
        self.image.texture_cache.epoch_fallback_hits
    }

    /// Cumulative texture decode cache mismatches caught in `GpuResidencyMode::Verify` (`#375`).
    #[must_use]
    pub const fn texture_verify_mismatches(&self) -> u64 {
        self.image.texture_cache.verify_mismatches
    }

    /// Cumulative count of draw calls rejected due to overlapping writable SSBO aliases (`D-W22P1-6`).
    #[must_use]
    pub fn ssbo_alias_rejects(&self) -> u64 {
        self.data.ssbo_alias_rejects.load(Ordering::Relaxed)
    }

    /// Number of times raw-pointer SSBO probing hit the 16 MiB [`MAX_SSBO_BIND_RANGE`] cap (`#249 [B1]`).
    #[must_use]
    pub const fn ssbo_bind_range_cap_hits(&self) -> u64 {
        self.data.ssbo_bind_range_cap_hits
    }

    /// Deduplicated diagnostic logs recorded when raw-pointer SSBO probing hits the 16 MiB cap.
    #[must_use]
    pub fn ssbo_cap_logs(&self) -> &[String] {
        &self.data.ssbo_cap_logs
    }

    /// Returns `true` if `VK_LAYER_KHRONOS_validation` is enabled for this sink.
    #[must_use]
    pub const fn validation_enabled(&self) -> bool {
        self.image.config.validation
    }

    /// Configures (or clears) the host directory where failed shader binaries are dumped.
    pub fn set_failed_shader_dump_dir(&mut self, dir: Option<std::path::PathBuf>) {
        self.data.shader_dump = dir.map(|dir| ShaderDumpTarget { dir, all: false });
    }

    /// Enables or disables `Instant::now()` instrumentation inside `Vk3dPerfAtomics`.
    pub fn set_perf_timing_enabled(&self, enabled: bool) {
        self.image.perf.set_timing_enabled(enabled);
    }

    /// Configures (or clears) where guest shaders are dumped: failed translations always, every
    /// freshly translated shader too when [`ShaderDumpTarget::all`] is set.
    pub fn set_shader_dump(&mut self, target: Option<ShaderDumpTarget>) {
        self.data.shader_dump = target;
    }

    /// Sets where translated shaders are kept from one run to the next.
    pub fn set_shader_disk_cache(&mut self, cache: Option<Arc<ShaderDiskCache>>) {
        self.data.shader_disk_cache = cache;
    }

    /// Returns the cumulative count of host I/O errors while dumping failed shaders.
    #[must_use]
    pub const fn failed_shader_dump_errors(&self) -> u64 {
        self.data.failed_shader_dump_errors
    }

    /// Returns the most recent host I/O error encountered while dumping a failed shader, if any.
    #[must_use]
    pub fn last_failed_shader_dump_error(&self) -> Option<&str> {
        self.data.last_failed_shader_dump_error.as_deref()
    }

    #[cfg(test)]
    fn worker_alive_flag(&self) -> Option<Arc<AtomicBool>> {
        self.image.worker.as_ref().map(|w| Arc::clone(&w.alive))
    }

    /// Number of times the active session recreated its depth-stencil attachment.
    #[must_use]
    pub fn depth_reconfigure_count(&self) -> u64 {
        self.image
            .worker
            .as_ref()
            .map_or(0, |w| w.depth_reconfigures.load(Ordering::Relaxed))
    }

    /// Number of times the active session created a `D24UnormS8Uint` depth attachment emulated
    /// via `VK_FORMAT_D32_SFLOAT_S8_UINT`.
    #[must_use]
    pub fn d24_emulated_via_d32_count(&self) -> u64 {
        self.image
            .d24_emulated_via_d32_count
            .load(Ordering::Relaxed)
    }

    /// Returns `true` when the active session's depth target currently emulates `D24UnormS8Uint`
    /// via `VK_FORMAT_D32_SFLOAT_S8_UINT`.
    #[must_use]
    pub fn is_d24_emulated_via_d32(&self) -> bool {
        self.image.d24_emulated_via_d32.load(Ordering::Relaxed)
    }

    /// Canonical single-line depth format fallback logs recorded by the session (deduplicated).
    #[must_use]
    pub fn depth_fallback_logs(&self) -> Vec<String> {
        self.image
            .depth_fallback_logs
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .clone()
    }

    /// Attaches the session's `RenderDoc` capture request (`capture_rdc`).
    pub fn set_rdc_capture(&mut self, capture: Option<Arc<RdcCapture>>) {
        self.image.rdc_capture = capture;
    }

    /// Explicitly shuts down the dedicated Vulkan owner thread (if spawned) and returns its final
    /// [`ValidationReport`].
    pub fn finish(mut self) -> Result<ValidationReport, VkBackendError> {
        *self
            .image
            .worker_tx_shared
            .lock()
            .unwrap_or_else(PoisonError::into_inner) = None;
        self.image.cached_mirror_epoch = 0;
        self.image.last_pre_land_mirror_epoch = 0;
        self.image.last_pre_land_topology_epoch = 0;
        self.image.last_pre_land_land_epoch = 0;
        self.image.pre_land_under_budget = false;
        self.image.pre_land_clean_keys.clear();
        self.image.has_optimistic_snapshots = false;
        self.image.mirror = SurfaceMirror::default();
        self.image.cached_bindless_heap = None;
        self.image.last_rt_zeta = None;
        self.image.rt_zeta_memo.clear();
        self.image.stage_tex_bank_memo[0].clear();
        self.image.stage_tex_bank_memo[1].clear();
        self.data.draw_shaders_cache.clear();
        self.data.draw_preambles = ByDrawState::default();
        self.image.zpass_reports.on_worker_reset();
        self.image.selected_zpass_counter = None;
        if let Some(mut verify_sink) = self.image.verify_blit_sink.take() {
            let _ = verify_sink.finish();
        }
        self.image.dirty_surfaces.publish(None);
        let Some(mut worker) = self.image.worker.take() else {
            return Ok(ValidationReport::default());
        };
        let _ = self.image.pending_async.flush_with_tx(&worker.tx);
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
mod tests;
