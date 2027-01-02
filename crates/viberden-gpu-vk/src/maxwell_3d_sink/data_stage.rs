//! Data-phase preparation for resident draws, compute dispatches, and `ZPass` query reports
//! (`docs/architecture.md` §5.4, M15 Stage 2).
//!
//! Separates guest-buffer validation and `DirtySsboIndex` registration (`CbufReadCache`,
//! `SsboContentCache`, `GeomBufferCache`, `ZPassReports` data half) from the image-residency and
//! `VulkanWorker` submission phase (`TextureDecodeCache`, `SurfaceMirror`, `DirtySurfaceIndex`)
//! while still running sequentially on the same thread.

use std::collections::VecDeque;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::time::Instant;

use viberden_gpu_core::KeplerComputeDispatchSnapshot;
use viberden_gpu_core::maxwell::list_indirect::ListSlotTable;
use viberden_gpu_core::maxwell::{
    ConstantsAhead, GpuExecError, GpuMemoryBus, Maxwell3dDrawSnapshot, Maxwell3dRenderTarget,
    NativeRootTables,
};
use viberden_hw_spec::maxwell::MaxwellRtFormat;
use viberden_policy::GpuResidencyMode;
use viberden_shader::{
    ShaderCacheKey, ShaderStage, SsboBinding, Texture2dBinding, TranslateConfig,
};
use viberden_types::WorkSeq;

use super::by_draw_state::ByDrawState;
use super::captures::CaptureTarget;
use super::cbufs::{CbufReadCache, fetch_compute_cbufs_cached_into};
use super::compute_ssbos::{DispatchSsbos, SsboLookup, WrittenWindow};
use super::dirty_ssbo::{DirtySsboIndex, DirtySsboSpanPair};
use super::draw::LastDrawShadersCache;
use super::exact_draw::ValidatedDrawContext;
use super::geometry::{
    GeomBufferCache, GeomEpochSnapshot, fetch_draw_vertex_buffers_cached_into,
    resolve_worker_draw_kind_cached,
};
use super::image_stage::{RecycledComputeScratch, RecycledDrawScratch};
use super::mesh_programs::MeshProgramCache;
use super::ranges::PhysRangeCache;
use super::shader_code::ShaderBytecodeCache;
use super::ssbo_cache::SsboContentCache;
use super::ssbos::{
    FetchedDrawSsbos, SsboRangeOwner, StageSsboAcc, fetch_all_draw_ssbos_recorded_into,
    trim_greedy_draw_ssbos_against_non_ssbos,
};
use super::state::first_stage;
use super::texel_windows::{buffer_images, kept_bindings};
use super::textures::read_stage_tex_handles;
use super::translate::ShaderDumpTarget;
use super::worker::{
    ActiveSessionKey, CachedDrawPreamblePayload, CachedShaderTranslation, CbufData,
    LastDrawPreambleCache, OptionalDrawStages, PreambleArcPool, WorkerDrawKind,
};
use super::written_ssbos::{WrittenRange, add_written_range_bounded};
use super::{BIND_GROUP_STAGE_FRAGMENT, BIND_GROUP_STAGE_VERTEX, VkMaxwell3dSinkConfig};
use crate::kepler_compute_sink::{FetchedComputeSsbos, ResidentComputeShader, VkKeplerComputeSink};
use crate::maxwell_3d::{
    EarlyCopy, MaxIndexScan, Maxwell3dVertexLayout, ResidentSsboUpdate, SCRATCH_SSBO_CONTENT_ID,
    Vk3dPerfAtomics,
};
use crate::maxwell_3d_state::{BlendState, DepthState, ListRestart};
use crate::resident_surfaces::{DirtySurfaceIndex, FxHashMap};
use crate::shader_disk_cache::ShaderDiskCache;

/// Data-phase local mirror for a registered GPU-dirty SSBO entry so repeated writes advance
/// `last_op_seq` and `write_seq` lock-free and survive unrelated early landings.
pub(super) struct LocalDirtySsboState {
    pub(super) held: DirtySsboSpanPair,
    pub(super) last_op_seq: Arc<AtomicU64>,
    pub(super) record_gen: Arc<AtomicU64>,
    pub(super) expected_record_gen: u64,
    pub(super) write_seq: Arc<AtomicU64>,
    pub(super) written_frame: Arc<AtomicU64>,
    pub(super) last_written_frame: u64,
    pub(super) published_meta_rev: u64,
}

/// Data-phase state of [`super::VkMaxwell3dSink`], isolated from `ImageStage` (`TextureDecodeCache`,
/// `SurfaceMirror`, `DescriptorPoolCache`, `WorkerHandle`) at compile time.
pub(super) struct DataStage {
    pub(super) config: VkMaxwell3dSinkConfig,
    pub(super) translate_config: TranslateConfig,
    pub(super) device_caps_synced: bool,
    pub(super) last_device_local_bytes: u64,
    pub(super) rt_alias_valid_cache: Vec<super::exact_draw::RtAliasValidKey>,
    /// Route exact full-rect 4-bpp linear clears overlapping cached SSBOs to `vkCmdFillBuffer`.
    pub(super) linear_clear_fill_enabled: bool,
    pub(super) ssbo_probed_bytes: u64,
    pub(super) ssbo_alias_rejects: Arc<AtomicU64>,
    pub(super) ssbo_bind_range_cap_hits: u64,
    pub(super) ssbo_cap_logs: Vec<String>,
    pub(super) ssbo_content_cache: SsboContentCache,
    pub(super) geom_buffer_cache: GeomBufferCache,
    pub(super) cbuf_read_cache: CbufReadCache,
    /// What the front looked up for the draw that comes.
    pub(super) constants: Option<Box<ConstantsAhead>>,
    pub(super) shader_bytecode_cache: ShaderBytecodeCache,
    pub(super) shader_translation_cache: FxHashMap<ShaderCacheKey, CachedShaderTranslation>,
    pub(super) shader_translation_fifo: VecDeque<ShaderCacheKey>,
    pub(super) zero_cbuf_bindings: Arc<AtomicU64>,
    pub(super) last_vk_error: Option<String>,
    pub(super) shader_watchdog_reports: u64,
    pub(super) shaders_ignoring_shading_rate: u64,
    pub(super) last_shader_watchdog: Option<String>,
    pub(super) shader_dump: Option<ShaderDumpTarget>,
    pub(super) shader_disk_cache: Option<Arc<ShaderDiskCache>>,
    pub(super) failed_shader_dump_errors: u64,
    pub(super) last_failed_shader_dump_error: Option<String>,
    pub(super) op_seq: u64,
    pub(super) work_seq: WorkSeq,
    pub(super) dirty_surfaces: Arc<DirtySurfaceIndex>,
    pub(super) dirty_ssbos: Arc<DirtySsboIndex>,
    pub(super) eager_ssbo_written_in_submit: Arc<AtomicBool>,
    pub(super) phys_range_cache: PhysRangeCache,
    pub(super) perf: Arc<Vk3dPerfAtomics>,
    pub(super) preamble_arc_pool: PreambleArcPool,
    pub(super) local_preamble_arc_pool: Vec<Arc<CachedDrawPreamblePayload>>,
    #[expect(
        clippy::vec_box,
        reason = "the boxes themselves are recycled into ByDrawState"
    )]
    pub(super) recycled_preamble_boxes: Vec<Box<LastDrawPreambleCache>>,
    #[expect(
        clippy::vec_box,
        reason = "reused scratch buffer for ByDrawState evictions"
    )]
    pub(super) scratch_evicted_preambles: Vec<Box<LastDrawPreambleCache>>,
    pub(super) scratch_mesh_cmd: Option<Box<Maxwell3dDrawSnapshot>>,
    pub(super) compute_dummy_target: ActiveSessionKey,
    pub(super) scratch_cbufs: Vec<(ShaderStage, u32, CbufData)>,
    pub(super) scratch_compute_cbufs: Vec<(ShaderStage, u32, CbufData)>,
    pub(super) scratch_compute_cbuf_ids: Vec<u64>,
    pub(super) scratch_compute_resident_ubos: Vec<(u32, u64, u64, usize, u64)>,
    pub(super) scratch_compute_ssbo_acc: StageSsboAcc,
    pub(super) scratch_compute_out_ssbos: Vec<(u32, super::ssbos::SsboBytes, bool)>,
    pub(super) scratch_compute_out_owners: Vec<super::SsboRangeOwner>,
    pub(super) mesh_programs: MeshProgramCache,
    pub(super) scratch_cbuf_ids: Vec<u64>,
    pub(super) scratch_resident_ubos: Vec<(ShaderStage, u32, u64, u64, usize)>,
    pub(super) scratch_blend_states: Vec<BlendState>,
    pub(super) scratch_vertex_layout: Maxwell3dVertexLayout,
    pub(super) scratch_vertex_buffers: Vec<(u32, Vec<u8>)>,
    pub(super) scratch_resident_vbs: Vec<(u32, u64, u64, u64, u32)>,
    pub(super) scratch_non_ssbo_ranges: Vec<viberden_gpu_core::GpuVAddrRange>,
    pub(super) scratch_compute_rw_meta: Vec<WrittenWindow>,
    pub(super) scratch_written_ranges: Vec<WrittenRange>,
    pub(super) scratch_written_segments: Vec<(u64, u64, u64)>,
    pub(super) scratch_restamped_beside: Vec<(
        viberden_types::PageIndex,
        viberden_types::ContentEpoch,
        viberden_types::ContentEpoch,
    )>,
    pub(super) scratch_reg_transitions: Vec<(usize, u64, u64)>,
    pub(super) scratch_subreg_transitions: Vec<(usize, u32, u32)>,
    pub(super) scratch_early_copies: Vec<EarlyCopy>,
    pub(super) scratch_ctx_rts: Vec<Option<Maxwell3dRenderTarget>>,
    pub(super) scratch_ctx_formats: Vec<MaxwellRtFormat>,
    pub(super) scratch_ssbo_acc: StageSsboAcc,
    pub(super) scratch_ssbo_owners: Vec<SsboRangeOwner>,
    pub(super) draw_shaders_cache: FxHashMap<(u64, u64, u64), LastDrawShadersCache>,
    pub(super) draw_preambles: ByDrawState<Box<LastDrawPreambleCache>>,
    pub(super) ro_ssbo_windows: [super::ssbo_cache::RoSsboWindowHint; super::ssbo_cache::RO_SSBO_WINDOW_SLOTS],
    pub(super) ro_ssbo_windows_len: usize,
    pub(super) local_dirty_ssbo_spans: FxHashMap<u64, LocalDirtySsboState>,
    #[cfg_attr(
        not(test),
        expect(dead_code, reason = "used by dirty_ssbo gen tests")
    )]
    pub(super) local_dirty_ssbo_gen: u64,
    /// Sorted.
    pub(super) local_read_pieces: Vec<u64>,
    pub(super) local_read_history_gen: u64,
    pub(super) submit_seq: u64,
    /// True when any submit-dependent cache was read or updated since the last submit/sync boundary.
    pub(super) caches_used_since_sync: bool,
    pub(super) scratch_tex_handles_vs: Vec<(u32, u32)>,
    pub(super) scratch_tex_handles_fs: Vec<(u32, u32)>,
    pub(super) draw_scratch_pool: Vec<RecycledDrawScratch>,
    pub(super) compute_scratch_pool: Vec<RecycledComputeScratch>,
    pub(super) local_shader_tr_hits: u64,
    pub(super) local_draw_ssbo_memo_hits: u64,
    pub(super) list_slots: Arc<ListSlotTable>,
}

impl Drop for DataStage {
    fn drop(&mut self) {
        let rem = self.local_shader_tr_hits & 255;
        if rem != 0 {
            self.perf.shader_tr_hits.fetch_add(rem, Ordering::Relaxed);
        }
        let ssbo_rem = self.local_draw_ssbo_memo_hits & 63;
        if ssbo_rem != 0 {
            self.perf
                .draw_ssbo_memo_hits
                .fetch_add(ssbo_rem, Ordering::Relaxed);
        }
    }
}

/// Reserved contiguous slice of `WorkSeq` values allocated in the Data phase for one Image-phase
/// operation (`[next, end)`). Every `try_hand_over`, `mark_written`, and `mark_written_again`
/// call draws a fresh strictly increasing `WorkSeq` via [`Self::next`], preserving stream order
/// `op_N.data < op_N.image[0] < op_N.image[1] < ... < op_{N+1}.data` without cross-stage
/// atomics or multi-writer `WorkSeq` collisions.
pub(super) const IMAGE_WORK_SEQ_BUDGET: u64 = 256;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub(super) struct ImageWorkSeqBudget {
    next: u64,
    end: u64,
}

impl ImageWorkSeqBudget {
    /// Draws the next strictly increasing `WorkSeq` from this op's reserved range.
    /// Fails closed if the reserved range is exhausted (never reuses a `WorkSeq`).
    pub(super) fn next(&mut self) -> Result<WorkSeq, GpuExecError> {
        if self.next == 0 || self.next >= self.end {
            return Err(GpuExecError::InvalidSurface(
                "image_work_seq_budget_exhausted",
            ));
        }
        let seq = WorkSeq::new(self.next);
        self.next = self.next.saturating_add(1);
        Ok(seq)
    }
}

/// Optional descriptor/root-table bindings retained on [`PreparedDrawImageCmd`] only when a draw
/// has optional shader stages (`TCS`/`TES`/`GS`/`Mesh`) or graphics storage images.
pub(super) struct DrawImageExtraBindings {
    pub(super) const_buffers: [[Option<viberden_gpu_core::maxwell::Maxwell3dConstBufferBinding>;
        viberden_gpu_core::maxwell::MAX_CONST_BUFFER_SLOTS];
        viberden_gpu_core::maxwell::NUM_BIND_GROUP_STAGES],
    pub(super) native_root_tables: Option<Box<NativeRootTables>>,
}

/// Minimal draw command subset needed by [`super::image_stage::ImageStage::resident_draw`].
/// Avoids cloning full `Maxwell3dDrawSnapshot`s across `DataStage || ImageStage`.
pub(super) struct PreparedDrawImageCmd {
    pub(super) first_stage: ShaderStage,
    pub(super) base_instance: u32,
    pub(super) bindless_texture_cb_slot: u32,
    pub(super) blend_color_bits: [u32; 4],
    pub(super) draw_instance_offset: u32,
    pub(super) instance_count: u32,
    pub(super) tic_pool: viberden_gpu_core::maxwell::Maxwell3dDescriptorPool,
    pub(super) tsc_pool: viberden_gpu_core::maxwell::Maxwell3dDescriptorPool,
    pub(super) zeta: Option<viberden_gpu_core::Maxwell3dZetaTarget>,
    pub(super) has_extra_bindings: bool,
    pub(super) extra_bindings: Option<Box<DrawImageExtraBindings>>,
}

impl Default for PreparedDrawImageCmd {
    #[inline]
    fn default() -> Self {
        let empty_pool = viberden_gpu_core::maxwell::Maxwell3dDescriptorPool {
            address: viberden_types::GpuVAddr::new(0),
            limit: 0,
        };
        Self {
            first_stage: ShaderStage::Vertex,
            base_instance: 0,
            bindless_texture_cb_slot: 0,
            blend_color_bits: [0; 4],
            draw_instance_offset: 0,
            instance_count: 0,
            tic_pool: empty_pool,
            tsc_pool: empty_pool,
            zeta: None,
            has_extra_bindings: false,
            extra_bindings: None,
        }
    }
}

impl PreparedDrawImageCmd {
    /// Overwrites this slot in place from `cmd`, reusing any existing `extra_bindings` allocation
    /// and avoiding return-by-value stack copies on `viberden-gpu-back`.
    /// `need_extra` must be `true` whenever `opt_stages.is_some()` or any stage binds storage
    /// images (the only Image-phase paths that inspect `const_buffers` or `native_root_tables`).
    #[inline]
    pub(super) fn fill_from_snapshot(&mut self, cmd: &Maxwell3dDrawSnapshot, need_extra: bool) {
        self.first_stage = first_stage(cmd);
        self.base_instance = cmd.base_instance;
        self.bindless_texture_cb_slot = cmd.bindless_texture_cb_slot;
        self.blend_color_bits = cmd.blend_color_bits;
        self.draw_instance_offset = cmd.draw_instance_offset;
        self.instance_count = cmd.instance_count;
        self.tic_pool = cmd.tic_pool;
        self.tsc_pool = cmd.tsc_pool;
        self.zeta = cmd.zeta;
        self.has_extra_bindings = need_extra;
        if need_extra {
            if let Some(extra) = self.extra_bindings.as_deref_mut() {
                extra.const_buffers = *cmd.const_buffers;
                match (
                    &mut extra.native_root_tables,
                    cmd.native_root_tables.as_deref(),
                ) {
                    (Some(dst), Some(src)) => **dst = src.clone(),
                    (dst, Some(src)) => *dst = Some(Box::new(src.clone())),
                    (dst, None) => *dst = None,
                }
            } else {
                self.extra_bindings = Some(Box::new(DrawImageExtraBindings {
                    const_buffers: *cmd.const_buffers,
                    native_root_tables: cmd.native_root_tables.clone(),
                }));
            }
        }
    }

    #[inline]
    pub(super) fn stage_const_buffers(
        &self,
        stage: usize,
    ) -> &[Option<viberden_gpu_core::maxwell::Maxwell3dConstBufferBinding>] {
        if !self.has_extra_bindings {
            return &[];
        }
        self.extra_bindings
            .as_deref()
            .and_then(|e| e.const_buffers.get(stage))
            .map_or(&[], |slots| slots.as_slice())
    }

    #[inline]
    pub(super) fn native_root_tables(&self) -> Option<&NativeRootTables> {
        if !self.has_extra_bindings {
            return None;
        }
        self.extra_bindings
            .as_deref()
            .and_then(|e| e.native_root_tables.as_deref())
    }
}

/// Pre-resolved stage texture handles (`(tic_index, tsc_index)`) read in the Data phase using
/// `CbufReadCache` so `ImageStage` never touches `cbuf_read_cache`.
#[derive(Default)]
pub(super) struct PreparedDrawTexHandles {
    pub(super) vs: Vec<(u32, u32)>,
    pub(super) fs: Vec<(u32, u32)>,
}

/// Pre-resolved vertex and index geometry (plus stage texture handles, `op_seq`, and pending
/// buffer updates) handed from the Data phase to the Image phase for a resident 3D draw.
pub(super) struct PreparedDrawGeometry {
    pub(super) kind: WorkerDrawKind,
    pub(super) resident_ib: Option<(u64, u64, u64)>,
    pub(super) cached_max_index: MaxIndexScan,
    pub(super) vertex_buffers: Vec<(u32, Vec<u8>)>,
    pub(super) resident_vbs: Vec<(u32, u64, u64, u64, u32)>,
    pub(super) tex_handles: PreparedDrawTexHandles,
    pub(super) op_seq: u64,
    pub(super) work_seqs: ImageWorkSeqBudget,
    pub(super) zero_draw: bool,
    pub(super) ssbo_updates: Vec<ResidentSsboUpdate>,
    pub(super) early_copies: Vec<EarlyCopy>,
    pub(super) cbuf_ids: Vec<u64>,
    pub(super) indirect_ubo_patches: Vec<(ShaderStage, u32, u64)>,
    pub(super) resident_ubos: Vec<(ShaderStage, u32, u64, u64, usize)>,
}

impl Default for PreparedDrawGeometry {
    #[inline]
    fn default() -> Self {
        Self {
            kind: WorkerDrawKind::Arrays {
                first_vertex: 0,
                vertex_count: 0,
                indirect_slot: None,
            },
            resident_ib: None,
            cached_max_index: None,
            vertex_buffers: Vec::new(),
            resident_vbs: Vec::new(),
            tex_handles: PreparedDrawTexHandles::default(),
            op_seq: 0,
            work_seqs: ImageWorkSeqBudget::default(),
            zero_draw: false,
            ssbo_updates: Vec::new(),
            early_copies: Vec::new(),
            cbuf_ids: Vec::new(),
            indirect_ubo_patches: Vec::new(),
            resident_ubos: Vec::new(),
        }
    }
}

/// Pre-resolved shader, constant-buffer, and SSBO state handed from the Data phase to the Image
/// phase for a resident compute dispatch.
pub(super) struct PreparedComputeData {
    pub(super) target: ActiveSessionKey,
    pub(super) op_seq: u64,
    pub(super) work_seqs: ImageWorkSeqBudget,
    pub(super) shader: Option<ResidentComputeShader>,
    pub(super) cbufs: Vec<(ShaderStage, u32, CbufData)>,
    pub(super) cbuf_ids: Vec<u64>,
    pub(super) resident_ubos: Vec<(u32, u64, u64, usize, u64)>,
    pub(super) fetched_ssbos: FetchedComputeSsbos,
    pub(super) resident_rw_meta: Vec<WrittenWindow>,
    pub(super) in_buffers: Vec<u32>,
    pub(super) ssbo_updates: Vec<ResidentSsboUpdate>,
    pub(super) early_copies: Vec<EarlyCopy>,
    pub(super) probed_bytes: u64,
    pub(super) timers_enabled: bool,
}

/// Per-preamble L0 memo of up to 8 RO SSBO bindings resolved from immutable `cbuf_id`s.
#[derive(Clone, Copy)]
pub(super) struct DrawRoSsboL0Entry {
    stage: ShaderStage,
    binding: u32,
    src_stage: ShaderStage,
    src_slot: u32,
    src_cbuf_idx: u8,
    src_cbuf_id: u64,
    is_null: bool,
    slab_slot: usize,
    content_id: u64,
    aligned_base: u64,
    rel_off: usize,
    byte_len: usize,
    min_aligned: u64,
}

impl DrawRoSsboL0Entry {
    const EMPTY: Self = Self {
        stage: ShaderStage::Vertex,
        binding: 0,
        src_stage: ShaderStage::Vertex,
        src_slot: 0,
        src_cbuf_idx: 0,
        src_cbuf_id: 0,
        is_null: false,
        slab_slot: 0,
        content_id: 0,
        aligned_base: 0,
        rel_off: 0,
        byte_len: 0,
        min_aligned: 0,
    };
}

pub(super) const DRAW_RO_SSBO_L0_MAX: usize = 8;

#[derive(Clone, Copy)]
pub(super) struct DrawRoSsboL0 {
    len: u8,
    gmmu_raw: u64,
    host_raw: Option<u64>,
    armed: u64,
    probed_bytes: u64,
    any_cap_hit: bool,
    entries: [DrawRoSsboL0Entry; DRAW_RO_SSBO_L0_MAX],
}

impl DataStage {
    /// Resolves all direct read-only draw SSBO bindings in `plan` directly against the per-preamble
    /// L0 memo or the small MRU `self.ro_ssbo_windows` table (handling dynamic per-draw pointer
    /// offsets inside the same cached SSBO windows and validating each unique `slab_slot` at most
    /// once per draw). Returns `None` on any cold/hot/overlay/unmapped binding so the caller falls
    /// back cleanly to [`Self::fetch_draw_ssbos_recorded`].
    #[expect(
        clippy::too_many_arguments,
        clippy::too_many_lines,
        reason = "hot-path RO SSBO draw memo avoids intermediate allocations"
    )]
    pub(super) fn try_fetch_draw_ro_ssbos_by_windows<C: AsRef<[u8]>>(
        &mut self,
        plan: &[super::worker::PrecomputedRoSsboBinding],
        cbufs: &[(ShaderStage, u32, C)],
        cbuf_ids: &[u64],
        native_root_tables: Option<&NativeRootTables>,
        shared_ep: Option<viberden_gpu_core::maxwell::BusEpochSnapshot>,
        ro_ssbo_l0: &mut Option<DrawRoSsboL0>,
        bus: &mut dyn GpuMemoryBus,
    ) -> Option<FetchedDrawSsbos> {
        if plan.is_empty() {
            return None;
        }
        let t_ssbo = self.perf.start_timer();
        let ep = shared_ep.unwrap_or_else(|| bus.bus_epoch_snapshot(false));
        let Some(cur_gmmu_raw) = ep.gmmu_raw else {
            super::ssbo_cache::bump_draw_ssbo_miss_ep();
            return None;
        };
        let cur_host_raw = ep.host_raw;
        let Some(cur_armed) = ep.armed else {
            super::ssbo_cache::bump_draw_ssbo_miss_ep();
            return None;
        };
        let has_pending_syncs = self.ssbo_content_cache.dirty_ssbos.has_pending_syncs();
        let maybe_overlays = self
            .ssbo_content_cache
            .dirty_ssbos
            .has_pending_overlays
            .load(Ordering::Acquire);

        // Per-preamble L0 shortcut: when all RO SSBO source `cbuf_id`s and `(gmmu, host, armed)`
        // match the previous draw on this preamble with no pending syncs/overlays/hot-overlaps,
        // emit `FetchedDrawSsbos` directly by slab slot without parsing cbuf bytes or scanning
        // `ro_ssbo_windows`.
        if !has_pending_syncs
            && !maybe_overlays
            && cbuf_ids.len() == cbufs.len()
            && let Some(l0) = ro_ssbo_l0.as_ref()
            && usize::from(l0.len) == plan.len()
            && l0.gmmu_raw == cur_gmmu_raw
            && l0.host_raw == cur_host_raw
            && l0.armed == cur_armed
        {
            let l0_len = usize::from(l0.len);
            let mut cbufs_match = true;
            for e in &l0.entries[..l0_len] {
                let ci = usize::from(e.src_cbuf_idx);
                if cbuf_ids.get(ci) != Some(&e.src_cbuf_id)
                    || !cbufs
                        .get(ci)
                        .is_some_and(|(st, sl, _)| *st == e.src_stage && *sl == e.src_slot)
                {
                    cbufs_match = false;
                    break;
                }
            }
            if cbufs_match {
                let mut slices = std::mem::take(&mut self.scratch_ssbo_acc.slices);
                slices.clear();
                let mut null_slices = std::mem::take(&mut self.scratch_ssbo_acc.null_slices);
                null_slices.clear();
                let mut ranges = std::mem::take(&mut self.scratch_ssbo_acc.ranges);
                ranges.clear();
                let mut range_min_ends = std::mem::take(&mut self.scratch_ssbo_acc.min_ends);
                range_min_ends.clear();
                let mut range_owners = std::mem::take(&mut self.scratch_ssbo_owners);
                range_owners.clear();
                let mut hit_slots = [0usize; DRAW_RO_SSBO_L0_MAX];
                let mut hit_slots_len = 0usize;
                let mut l0_ok = true;
                for e in &l0.entries[..l0_len] {
                    if e.is_null {
                        static ZEROS: std::sync::OnceLock<Arc<Vec<u8>>> =
                            std::sync::OnceLock::new();
                        let zeros = ZEROS.get_or_init(|| {
                            Arc::new(crate::maxwell_3d::NULL_SSBO_BYTES.to_vec())
                        });
                        let mut bytes = super::ssbos::SsboBytes::shared(
                            Arc::clone(zeros),
                            crate::maxwell_3d::NULL_SSBO_CONTENT_ID,
                        );
                        bytes.truncate(e.byte_len);
                        null_slices.push((e.stage, e.binding, bytes));
                        continue;
                    }
                    let Some(bytes) = self.ssbo_content_cache.validate_ro_l0_slot(
                        e.slab_slot,
                        e.content_id,
                        cur_gmmu_raw,
                        cur_host_raw,
                        cur_armed,
                        e.rel_off,
                        e.byte_len,
                    ) else {
                        l0_ok = false;
                        break;
                    };
                    let Ok(phys_range) = viberden_gpu_core::GpuVAddrRange::new(
                        viberden_types::GpuVAddr::new(e.aligned_base),
                        viberden_types::ByteLen::new(e.byte_len as u64),
                    ) else {
                        l0_ok = false;
                        break;
                    };
                    let slice_idx = slices.len();
                    ranges.push((phys_range, false));
                    range_min_ends
                        .push(e.aligned_base.saturating_add(e.min_aligned.min(e.byte_len as u64)));
                    range_owners.push(SsboRangeOwner::slice(slice_idx));
                    slices.push((e.stage, e.binding, bytes));
                    hit_slots[hit_slots_len] = e.slab_slot;
                    hit_slots_len += 1;
                }
                if l0_ok {
                    slices.extend(null_slices.drain(..));
                    self.scratch_ssbo_acc.null_slices = null_slices;
                    self.ssbo_probed_bytes =
                        self.ssbo_probed_bytes.saturating_add(l0.probed_bytes);
                    if hit_slots_len > 0 {
                        self.ssbo_content_cache.note_ro_l0_draw_hit(
                            &hit_slots[..hit_slots_len],
                            hit_slots_len as u64,
                            Some(&self.perf),
                        );
                    }
                    Vk3dPerfAtomics::add_ns_opt(&self.perf.ssbo_fetch_ns, t_ssbo);
                    return Some(FetchedDrawSsbos {
                        slices,
                        shared_groups: Vec::new(),
                        writebacks: Vec::new(),
                        ranges,
                        range_min_ends,
                        range_owners,
                        written: Vec::new(),
                        any_cap_hit: l0.any_cap_hit,
                        #[cfg(test)]
                        probed_bytes: l0.probed_bytes,
                    });
                }
                slices.clear();
                null_slices.clear();
                ranges.clear();
                range_min_ends.clear();
                range_owners.clear();
                self.scratch_ssbo_acc.slices = slices;
                self.scratch_ssbo_acc.null_slices = null_slices;
                self.scratch_ssbo_acc.ranges = ranges;
                self.scratch_ssbo_acc.min_ends = range_min_ends;
                self.scratch_ssbo_owners = range_owners;
            }
        }

        let cur_global = ep.global;
        let cur_non_inline = ep.non_inline;
        let cur_dirty_ssbo_land_gen = self.ssbo_content_cache.dirty_ssbos.land_gen();
        let align_u64 = u64::from(
            self.translate_config
                .device_caps
                .effective_ssbo_offset_align()
                .max(16),
        );
        let align_mask = align_u64.saturating_sub(1);
        let mut eff_epochs: Option<(Option<u64>, Option<u64>)> = None;
        let mut validated_mask: u16 = 0;

        let mut slices = std::mem::take(&mut self.scratch_ssbo_acc.slices);
        slices.clear();
        let mut null_slices = std::mem::take(&mut self.scratch_ssbo_acc.null_slices);
        null_slices.clear();
        let mut ranges = std::mem::take(&mut self.scratch_ssbo_acc.ranges);
        ranges.clear();
        let mut range_min_ends = std::mem::take(&mut self.scratch_ssbo_acc.min_ends);
        range_min_ends.clear();
        let mut range_owners = std::mem::take(&mut self.scratch_ssbo_owners);
        range_owners.clear();
        let mut any_cap_hit = false;
        let mut hit_count: u64 = 0;
        let mut probed_bytes: u64 = 0;
        let mut ok = true;
        let mut can_build_l0 = plan.len() <= DRAW_RO_SSBO_L0_MAX && cbuf_ids.len() == cbufs.len();
        let mut l0_entries = [DrawRoSsboL0Entry::EMPTY; DRAW_RO_SSBO_L0_MAX];
        let mut l0_n = 0usize;

        for &b in plan {
            let mut src_cbuf_meta: Option<(ShaderStage, u32, u8, u64)> = None;
            let (ptr_u64, size_opt) = match b.source {
                super::worker::PrecomputedRoSsboSource::CbufWord {
                    slot,
                    hint_idx,
                    byte_offset,
                } => {
                    let hi = usize::from(hint_idx);
                    let Some(idx) = (if cbufs
                        .get(hi)
                        .is_some_and(|(st, sl, _)| *st == b.stage && *sl == slot)
                    {
                        Some(hi)
                    } else {
                        cbufs
                            .iter()
                            .position(|(st, sl, _)| *st == b.stage && *sl == slot)
                    }) else {
                        super::ssbo_cache::bump_draw_ssbo_miss_src();
                        ok = false;
                        break;
                    };
                    if can_build_l0 {
                        if let (Ok(ci_u8), Some(&cid)) = (u8::try_from(idx), cbuf_ids.get(idx))
                            && cid != 0
                        {
                            src_cbuf_meta = Some((b.stage, slot, ci_u8, cid));
                        } else {
                            can_build_l0 = false;
                        }
                    }
                    let bytes = cbufs[idx].2.as_ref();
                    let bo = usize::from(byte_offset);
                    if let Some(ptr_slice) = bytes.get(bo..bo.saturating_add(8)) {
                        let ptr_u64 = u64::from_le_bytes([
                            ptr_slice[0],
                            ptr_slice[1],
                            ptr_slice[2],
                            ptr_slice[3],
                            ptr_slice[4],
                            ptr_slice[5],
                            ptr_slice[6],
                            ptr_slice[7],
                        ]);
                        let sz_opt = if b.size_follows {
                            bytes
                                .get(bo.saturating_add(8)..bo.saturating_add(16))
                                .map(|s| {
                                    u64::from_le_bytes([
                                        s[0], s[1], s[2], s[3], s[4], s[5], s[6], s[7],
                                    ])
                                })
                                .filter(|&sz| sz != 0 && u32::try_from(sz).is_ok())
                        } else {
                            None
                        };
                        (ptr_u64, sz_opt)
                    } else if b.is_array {
                        (0_u64, None)
                    } else {
                        super::ssbo_cache::bump_draw_ssbo_miss_src();
                        ok = false;
                        break;
                    }
                }
                super::worker::PrecomputedRoSsboSource::RootWord { bank, word_idx } => {
                    can_build_l0 = false;
                    if let Some(rt_words) = native_root_tables.and_then(|rt| rt.data(bank)) {
                        let wi = usize::from(word_idx);
                        if let Some(ptr_pair) = rt_words.get(wi..wi.saturating_add(2)) {
                            let ptr_u64 = u64::from(ptr_pair[0]) | (u64::from(ptr_pair[1]) << 32);
                            let sz_opt = if b.size_follows {
                                rt_words
                                    .get(wi.saturating_add(2)..wi.saturating_add(4))
                                    .map(|s| u64::from(s[0]) | (u64::from(s[1]) << 32))
                                    .filter(|&sz| sz != 0 && u32::try_from(sz).is_ok())
                            } else {
                                None
                            };
                            (ptr_u64, sz_opt)
                        } else if b.is_array {
                            (0_u64, None)
                        } else {
                            super::ssbo_cache::bump_draw_ssbo_miss_src();
                            ok = false;
                            break;
                        }
                    } else if let Some(bytes) = cbufs
                        .iter()
                        .find(|(st, sl, _)| *st == b.stage && *sl == bank)
                        .map(|(_, _, data)| data.as_ref())
                    {
                        let bo = usize::from(word_idx).saturating_mul(4);
                        if let Some(ptr_slice) = bytes.get(bo..bo.saturating_add(8)) {
                            let ptr_u64 = u64::from_le_bytes([
                                ptr_slice[0],
                                ptr_slice[1],
                                ptr_slice[2],
                                ptr_slice[3],
                                ptr_slice[4],
                                ptr_slice[5],
                                ptr_slice[6],
                                ptr_slice[7],
                            ]);
                            let sz_opt = if b.size_follows {
                                bytes
                                    .get(bo.saturating_add(8)..bo.saturating_add(16))
                                    .map(|s| {
                                        u64::from_le_bytes([
                                            s[0], s[1], s[2], s[3], s[4], s[5], s[6], s[7],
                                        ])
                                    })
                                    .filter(|&sz| sz != 0 && u32::try_from(sz).is_ok())
                            } else {
                                None
                            };
                            (ptr_u64, sz_opt)
                        } else if b.is_array {
                            (0_u64, None)
                        } else {
                            super::ssbo_cache::bump_draw_ssbo_miss_src();
                            ok = false;
                            break;
                        }
                    } else {
                        (0_u64, None)
                    }
                }
            };
            if ptr_u64 == 0 {
                static ZEROS: std::sync::OnceLock<Arc<Vec<u8>>> = std::sync::OnceLock::new();
                let len = (usize::try_from(b.min_byte_range.clamp(4, 4096)).unwrap_or(64)
                    .saturating_add(3))
                    & !3;
                let zeros =
                    ZEROS.get_or_init(|| Arc::new(crate::maxwell_3d::NULL_SSBO_BYTES.to_vec()));
                let mut bytes = super::ssbos::SsboBytes::shared(
                    Arc::clone(zeros),
                    crate::maxwell_3d::NULL_SSBO_CONTENT_ID,
                );
                bytes.truncate(len);
                if can_build_l0 && let Some((ss, ssl, sci, scid)) = src_cbuf_meta {
                    l0_entries[l0_n] = DrawRoSsboL0Entry {
                        stage: b.stage,
                        binding: b.binding,
                        src_stage: ss,
                        src_slot: ssl,
                        src_cbuf_idx: sci,
                        src_cbuf_id: scid,
                        is_null: true,
                        slab_slot: 0,
                        content_id: crate::maxwell_3d::NULL_SSBO_CONTENT_ID,
                        aligned_base: 0,
                        rel_off: 0,
                        byte_len: len,
                        min_aligned: 0,
                    };
                    l0_n += 1;
                } else {
                    can_build_l0 = false;
                }
                null_slices.push((b.stage, b.binding, bytes));
                continue;
            }
            let aligned_base = ptr_u64 & !align_mask;
            let sub_offset = ptr_u64 & align_mask;
            let Some(min_bytes) = u64::from(b.min_byte_range)
                .checked_add(sub_offset)
                .map(|v| v.max(4))
            else {
                ok = false;
                break;
            };
            let min_aligned = (min_bytes.saturating_add(3)) & !3;
            let declared_reach = size_opt.and_then(|sz| {
                let end = (sub_offset.saturating_add(sz).saturating_add(3)) & !3;
                let clamped = end.max(min_bytes);
                usize::try_from(clamped).ok().map(|v| v as u64)
            });
            let reach = super::ssbo_cache::BindingReach::declared(min_bytes, declared_reach);
            let Some((mut bytes, cap_hit)) = self.ssbo_content_cache.resolve_ro_window_binding(
                &mut self.ro_ssbo_windows,
                &mut self.ro_ssbo_windows_len,
                &mut validated_mask,
                aligned_base,
                min_aligned,
                reach,
                align_u64,
                cur_gmmu_raw,
                cur_host_raw,
                cur_armed,
                cur_global,
                cur_non_inline,
                has_pending_syncs,
                maybe_overlays,
                cur_dirty_ssbo_land_gen,
                Some(&self.dirty_surfaces),
                &mut eff_epochs,
                bus,
            ) else {
                ok = false;
                break;
            };
            let cut = if let Some(sz) = size_opt {
                let end = ((sub_offset.saturating_add(sz).saturating_add(3)) & !3).max(min_aligned);
                if let Ok(dlen) = usize::try_from(end) {
                    let shorter = dlen < bytes.len();
                    bytes.truncate(dlen);
                    shorter
                } else {
                    false
                }
            } else {
                false
            };
            any_cap_hit |= cap_hit && !cut;
            let Ok(phys_len) = u64::try_from(bytes.len()) else {
                ok = false;
                break;
            };
            let Ok(phys_range) = viberden_gpu_core::GpuVAddrRange::new(
                viberden_types::GpuVAddr::new(aligned_base),
                viberden_types::ByteLen::new(phys_len),
            ) else {
                ok = false;
                break;
            };
            probed_bytes = probed_bytes.saturating_add(phys_len);
            if can_build_l0 && let Some((ss, ssl, sci, scid)) = src_cbuf_meta {
                if let Some(w) = self.ro_ssbo_windows[..self.ro_ssbo_windows_len]
                    .iter()
                    .find(|w| w.content_id == bytes.content_id)
                {
                    l0_entries[l0_n] = DrawRoSsboL0Entry {
                        stage: b.stage,
                        binding: b.binding,
                        src_stage: ss,
                        src_slot: ssl,
                        src_cbuf_idx: sci,
                        src_cbuf_id: scid,
                        is_null: false,
                        slab_slot: w.slab_slot,
                        content_id: bytes.content_id,
                        aligned_base,
                        rel_off: bytes.offset,
                        byte_len: bytes.len(),
                        min_aligned,
                    };
                    l0_n += 1;
                } else {
                    can_build_l0 = false;
                }
            } else {
                can_build_l0 = false;
            }
            let slice_idx = slices.len();
            ranges.push((phys_range, false));
            range_min_ends.push(aligned_base.saturating_add(min_aligned.min(phys_len)));
            range_owners.push(SsboRangeOwner::slice(slice_idx));
            slices.push((b.stage, b.binding, bytes));
            hit_count = hit_count.saturating_add(1);
        }
        if !ok {
            slices.clear();
            null_slices.clear();
            ranges.clear();
            range_min_ends.clear();
            range_owners.clear();
            self.scratch_ssbo_acc.slices = slices;
            self.scratch_ssbo_acc.null_slices = null_slices;
            self.scratch_ssbo_acc.ranges = ranges;
            self.scratch_ssbo_acc.min_ends = range_min_ends;
            self.scratch_ssbo_owners = range_owners;
            return None;
        }
        if can_build_l0 && l0_n == plan.len() {
            *ro_ssbo_l0 = Some(DrawRoSsboL0 {
                len: l0_n as u8,
                gmmu_raw: cur_gmmu_raw,
                host_raw: cur_host_raw,
                armed: cur_armed,
                probed_bytes,
                any_cap_hit,
                entries: l0_entries,
            });
        }
        slices.extend(null_slices.drain(..));
        self.scratch_ssbo_acc.null_slices = null_slices;
        self.ssbo_probed_bytes = self.ssbo_probed_bytes.saturating_add(probed_bytes);
        if hit_count > 0 {
            self.ssbo_content_cache.note_ro_window_draw_hit(
                &self.ro_ssbo_windows,
                validated_mask,
                hit_count,
                Some(&self.perf),
            );
        }
        Vk3dPerfAtomics::add_ns_opt(&self.perf.ssbo_fetch_ns, t_ssbo);
        Some(FetchedDrawSsbos {
            slices,
            shared_groups: Vec::new(),
            writebacks: Vec::new(),
            ranges,
            range_min_ends,
            range_owners,
            written: Vec::new(),
            any_cap_hit,
            #[cfg(test)]
            probed_bytes,
        })
    }

    /// Inserts or promotes the cached `SsboContentCache` windows observed in `fetched` into the
    /// 16-slot MRU `self.ro_ssbo_windows` table.
    pub(super) fn record_ro_ssbo_windows_from_fetched(&mut self, fetched: &FetchedDrawSsbos) {
        if !fetched.shared_groups.is_empty()
            || !fetched.writebacks.is_empty()
            || !fetched.written.is_empty()
        {
            return;
        }
        let non_null_len = fetched.ranges.len().min(fetched.slices.len());
        for i in 0..non_null_len {
            let (_, _, ref bytes) = fetched.slices[i];
            let cid = bytes.content_id;
            if cid == 0
                || cid == crate::maxwell_3d::NULL_SSBO_CONTENT_ID
                || cid == crate::maxwell_3d::SCRATCH_SSBO_CONTENT_ID
            {
                continue;
            }
            let aligned_base = fetched.ranges[i].0.gpu_va().get();
            let entry_base = aligned_base.saturating_sub(bytes.offset as u64);
            let Some(hint) = self
                .ssbo_content_cache
                .ro_window_hint_for_cid(entry_base, cid)
            else {
                continue;
            };
            if let Some(pos) = self.ro_ssbo_windows[..self.ro_ssbo_windows_len]
                .iter()
                .position(|w| w.content_id == cid || w.entry_base == entry_base)
            {
                self.ro_ssbo_windows[pos] = hint;
                if pos > 0 {
                    self.ro_ssbo_windows[..=pos].rotate_right(1);
                }
            } else {
                let cap = super::ssbo_cache::RO_SSBO_WINDOW_SLOTS;
                if self.ro_ssbo_windows_len < cap {
                    self.ro_ssbo_windows_len += 1;
                }
                let n = self.ro_ssbo_windows_len;
                self.ro_ssbo_windows[..n].rotate_right(1);
                self.ro_ssbo_windows[0] = hint;
            }
        }
    }

    pub(super) fn next_op_seq(&mut self) -> u64 {
        self.op_seq = self.op_seq.wrapping_add(1).max(1);
        self.op_seq
    }

    pub(super) fn next_work_seq(&mut self) -> WorkSeq {
        let next = self.work_seq.get().wrapping_add(1).max(1);
        self.work_seq = WorkSeq::new(next);
        self.work_seq
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "each argument is a separate input of the draw"
    )]
    pub(super) fn fetch_draw_ssbos_recorded<C: AsRef<[u8]>>(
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
        let mut alias_rejects = 0u64;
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
            &mut alias_rejects,
            Some(&mut self.last_vk_error),
            use_cache.then_some(&mut self.ssbo_content_cache),
            Some(&self.dirty_surfaces),
            Some(&self.perf),
            acc,
            owners,
        );
        if alias_rejects != 0 {
            self.ssbo_alias_rejects
                .fetch_add(alias_rejects, Ordering::Relaxed);
        }
        Vk3dPerfAtomics::add_ns_opt(&self.perf.ssbo_fetch_ns, t_ssbo);
        res
    }

    #[inline]
    pub(super) fn recycle_fetched_ssbos(&mut self, mut fetched: FetchedDrawSsbos) {
        macro_rules! keep_larger {
            ($dst:expr, $src:expr) => {
                $src.clear();
                if $src.capacity() > $dst.capacity() {
                    $dst = $src;
                }
            };
        }
        keep_larger!(self.scratch_ssbo_acc.slices, fetched.slices);
        keep_larger!(self.scratch_ssbo_acc.ranges, fetched.ranges);
        keep_larger!(self.scratch_ssbo_acc.min_ends, fetched.range_min_ends);
        keep_larger!(self.scratch_ssbo_acc.writebacks, fetched.writebacks);
        keep_larger!(self.scratch_ssbo_owners, fetched.range_owners);
    }

    #[inline(always)]
    #[expect(
        clippy::inline_always,
        reason = "on the path of every draw or dispatch"
    )]
    pub(super) fn recycle_draw_scratch(&mut self, recycled: &mut RecycledDrawScratch) {
        const MAX_DRAW_SCRATCH_POOL: usize = 512;
        if self.draw_scratch_pool.len() < MAX_DRAW_SCRATCH_POOL {
            self.draw_scratch_pool.push(std::mem::take(recycled));
        } else {
            *recycled = RecycledDrawScratch::default();
        }
    }

    #[inline(always)]
    #[expect(
        clippy::inline_always,
        reason = "on the path of every draw or dispatch"
    )]
    pub(super) fn prime_draw_scratch_from(&mut self, recycled: &mut RecycledDrawScratch) {
        macro_rules! swap_if_larger {
            ($dst:expr, $src:expr) => {
                if let Some(ref mut v) = $src
                    && v.capacity() > $dst.capacity()
                {
                    if $dst.capacity() == 0 {
                        if let Some(taken) = $src.take() {
                            $dst = taken;
                        }
                    } else {
                        std::mem::swap(&mut $dst, v);
                    }
                }
            };
        }
        swap_if_larger!(self.scratch_cbufs, recycled.cbufs);
        swap_if_larger!(self.scratch_cbuf_ids, recycled.cbuf_ids);
        swap_if_larger!(self.scratch_resident_ubos, recycled.resident_ubos);
        swap_if_larger!(self.scratch_vertex_buffers, recycled.vertex_buffers);
        swap_if_larger!(self.scratch_resident_vbs, recycled.resident_vbs);
        swap_if_larger!(self.scratch_tex_handles_vs, recycled.tex_handles_vs);
        swap_if_larger!(self.scratch_tex_handles_fs, recycled.tex_handles_fs);
        swap_if_larger!(self.scratch_blend_states, recycled.blend_states);
        if self.scratch_vertex_layout.streams.capacity() == 0
            && self.scratch_vertex_layout.attributes.capacity() == 0
            && let Some(v) = recycled.vertex_layout.take()
        {
            self.scratch_vertex_layout = v;
        }
        if let Some(ref mut v) = recycled.fetched_ssbos {
            macro_rules! swap_vec_if_larger {
                ($dst:expr, $src:expr) => {
                    if $src.capacity() > $dst.capacity() {
                        $src.clear();
                        if $dst.capacity() == 0 {
                            $dst = std::mem::take(&mut $src);
                        } else {
                            std::mem::swap(&mut $dst, &mut $src);
                        }
                    }
                };
            }
            swap_vec_if_larger!(self.scratch_ssbo_acc.slices, v.slices);
            swap_vec_if_larger!(self.scratch_ssbo_acc.ranges, v.ranges);
            swap_vec_if_larger!(self.scratch_ssbo_acc.min_ends, v.range_min_ends);
            swap_vec_if_larger!(self.scratch_ssbo_acc.writebacks, v.writebacks);
            swap_vec_if_larger!(self.scratch_ssbo_owners, v.range_owners);
        }
        swap_if_larger!(self.scratch_early_copies, recycled.early_copies);
    }

    #[inline(always)]
    #[expect(
        clippy::inline_always,
        reason = "on the path of every draw or dispatch"
    )]
    pub(super) fn prime_draw_scratch(&mut self) {
        let Some(mut recycled) = self.draw_scratch_pool.pop() else {
            return;
        };
        self.prime_draw_scratch_from(&mut recycled);
    }

    #[inline(always)]
    #[expect(
        clippy::inline_always,
        reason = "on the path of every draw or dispatch"
    )]
    pub(super) fn recycle_compute_scratch(&mut self, recycled: &mut RecycledComputeScratch) {
        const MAX_COMPUTE_SCRATCH_POOL: usize = 256;
        if self.compute_scratch_pool.len() < MAX_COMPUTE_SCRATCH_POOL {
            if let Some(v) = recycled.cbufs.as_mut() {
                v.clear();
            }
            if let Some(v) = recycled.cbuf_ids.as_mut() {
                v.clear();
            }
            if let Some(v) = recycled.resident_ubos.as_mut() {
                v.clear();
            }
            if let Some(v) = recycled.ssbo_ranges.as_mut() {
                v.clear();
            }
            if let Some(v) = recycled.ssbo_min_ends.as_mut() {
                v.clear();
            }
            if let Some(v) = recycled.ssbo_writebacks.as_mut() {
                v.clear();
            }
            if let Some(v) = recycled.ssbo_out_ssbos.as_mut() {
                v.clear();
            }
            if let Some(v) = recycled.ssbo_out_owners.as_mut() {
                v.clear();
            }
            if let Some(v) = recycled.rw_meta.as_mut() {
                v.clear();
            }
            if let Some(v) = recycled.early_copies.as_mut() {
                v.clear();
            }
            self.compute_scratch_pool.push(std::mem::take(recycled));
        } else {
            *recycled = RecycledComputeScratch::default();
        }
    }

    #[inline(always)]
    #[expect(
        clippy::inline_always,
        reason = "on the path of every draw or dispatch"
    )]
    pub(super) fn prime_compute_scratch(&mut self) {
        let Some(mut recycled) = self.compute_scratch_pool.pop() else {
            return;
        };
        if let Some(mut v) = recycled.cbufs.take()
            && v.capacity() > self.scratch_compute_cbufs.capacity()
        {
            v.clear();
            self.scratch_compute_cbufs = v;
        }
        if let Some(mut v) = recycled.cbuf_ids.take()
            && v.capacity() > self.scratch_compute_cbuf_ids.capacity()
        {
            v.clear();
            self.scratch_compute_cbuf_ids = v;
        }
        if let Some(mut v) = recycled.resident_ubos.take()
            && v.capacity() > self.scratch_compute_resident_ubos.capacity()
        {
            v.clear();
            self.scratch_compute_resident_ubos = v;
        }
        if let Some(v) = recycled.ssbo_ranges.take()
            && v.capacity() > self.scratch_compute_ssbo_acc.ranges.capacity()
        {
            self.scratch_compute_ssbo_acc.ranges = v;
        }
        if let Some(v) = recycled.ssbo_min_ends.take()
            && v.capacity() > self.scratch_compute_ssbo_acc.min_ends.capacity()
        {
            self.scratch_compute_ssbo_acc.min_ends = v;
        }
        if let Some(v) = recycled.ssbo_writebacks.take()
            && v.capacity() > self.scratch_compute_ssbo_acc.writebacks.capacity()
        {
            self.scratch_compute_ssbo_acc.writebacks = v;
        }
        self.scratch_compute_ssbo_acc.clear();
        if let Some(mut v) = recycled.ssbo_out_ssbos.take()
            && v.capacity() > self.scratch_compute_out_ssbos.capacity()
        {
            v.clear();
            self.scratch_compute_out_ssbos = v;
        }
        if let Some(mut v) = recycled.ssbo_out_owners.take()
            && v.capacity() > self.scratch_compute_out_owners.capacity()
        {
            v.clear();
            self.scratch_compute_out_owners = v;
        }
        if let Some(mut v) = recycled.rw_meta.take()
            && v.capacity() > self.scratch_compute_rw_meta.capacity()
        {
            v.clear();
            self.scratch_compute_rw_meta = v;
        }
        if let Some(mut v) = recycled.early_copies.take()
            && v.capacity() > self.scratch_early_copies.capacity()
        {
            v.clear();
            self.scratch_early_copies = v;
        }
    }

    /// Reserves a strictly increasing contiguous range of `WorkSeq` values in the Data phase for
    /// one Image-phase operation (`op_N.data < [start, end) < op_{N+1}.data`).
    pub(super) fn alloc_image_work_seqs(&mut self) -> ImageWorkSeqBudget {
        let cur = self.work_seq.get();
        // Avoid wrapping across 0; `u64::MAX / 256` is ~7e16 ops.
        let start = match cur.checked_add(1) {
            Some(s) if s.checked_add(IMAGE_WORK_SEQ_BUDGET).is_some() => s,
            _ => 1,
        };
        let end = start.saturating_add(IMAGE_WORK_SEQ_BUDGET);
        // `self.work_seq` records the last reserved sequence number (`end - 1`), so the next
        // `next_work_seq()` or `alloc_image_work_seqs()` starts at `end`.
        self.work_seq = WorkSeq::new(end.saturating_sub(1));
        ImageWorkSeqBudget { next: start, end }
    }

    /// Resolves draw kind, index buffer, and vertex buffers in place into `out` in the Data phase
    /// (`GeomBufferCache` + `SsboContentCache`), avoiding a 384-byte return-by-value copy per draw.
    #[expect(
        clippy::too_many_arguments,
        reason = "reuses precomputed attr ends and indirect slot lookups from prepare_draw_with_state_epoch"
    )]
    pub(super) fn prepare_resident_draw_geometry_into(
        &mut self,
        cmd: &Maxwell3dDrawSnapshot,
        vertex_layout_ref: &Maxwell3dVertexLayout,
        precomputed_attr_ends: Option<&[u64; 32]>,
        indirect_indexed_slot: Option<u32>,
        indirect_array_slot: Option<u32>,
        host_restart: ListRestart,
        shared_ep: Option<viberden_gpu_core::maxwell::BusEpochSnapshot>,
        bus: &mut dyn GpuMemoryBus,
        out: &mut PreparedDrawGeometry,
    ) -> Result<(), GpuExecError> {
        let t_geom = self.perf.start_timer();
        let allow_resident_geom = self.config.residency_mode != GpuResidencyMode::Verify;
        self.geom_buffer_cache.begin_draw();
        let geom_epochs = match shared_ep {
            Some(ep) => GeomEpochSnapshot::from_bus_snapshot(ep, &self.dirty_ssbos),
            None => GeomEpochSnapshot::capture(bus, &self.dirty_ssbos),
        };
        let has_dirty_ssbos_geom = geom_epochs.has_dirty_ssbos;
        let (mut kind, resident_ib, cached_max_index, mut vertex_end) =
            resolve_worker_draw_kind_cached(
                cmd,
                vertex_layout_ref,
                geom_epochs,
                has_dirty_ssbos_geom,
                Some(&self.dirty_surfaces),
                &mut self.geom_buffer_cache,
                &mut self.ssbo_content_cache,
                allow_resident_geom,
                host_restart,
                indirect_indexed_slot,
                bus,
            )?;
        // Only the GPU knows how many vertices a list that it wrote draws.
        if let WorkerDrawKind::Arrays {
            indirect_slot,
            ..
        } = &mut kind
            && let Some(slot) = indirect_array_slot
        {
            *indirect_slot = Some(slot);
            vertex_end = u64::MAX;
        }
        let instance_end = if indirect_indexed_slot.is_some() {
            u64::MAX
        } else {
            u64::from(cmd.base_instance).saturating_add(u64::from(cmd.instance_count))
        };
        let mut vertex_buffers = std::mem::take(&mut self.scratch_vertex_buffers);
        let mut resident_vbs = std::mem::take(&mut self.scratch_resident_vbs);
        let vb_res = fetch_draw_vertex_buffers_cached_into(
            vertex_layout_ref,
            precomputed_attr_ends,
            cmd,
            vertex_end,
            instance_end,
            geom_epochs,
            has_dirty_ssbos_geom,
            Some(&self.dirty_surfaces),
            &mut self.geom_buffer_cache,
            &mut self.ssbo_content_cache,
            allow_resident_geom,
            Some(&self.perf),
            bus,
            &mut vertex_buffers,
            &mut resident_vbs,
        );
        if let Err(err) = vb_res {
            self.scratch_vertex_buffers = vertex_buffers;
            self.scratch_resident_vbs = resident_vbs;
            Vk3dPerfAtomics::add_ns_opt(&self.perf.draw_geom_ns, t_geom);
            return Err(err);
        }
        Vk3dPerfAtomics::add_ns_opt(&self.perf.draw_geom_ns, t_geom);
        out.kind = kind;
        out.resident_ib = resident_ib;
        out.cached_max_index = cached_max_index;
        out.vertex_buffers = vertex_buffers;
        out.resident_vbs = resident_vbs;
        Ok(())
    }

    /// Completes Data-phase SSBO registration and drains pending SSBO/geometry buffer updates for
    /// a resident 3D draw before handing off to `resident_draw` (`ImageStage`).
    #[expect(
        clippy::too_many_arguments,
        reason = "pre-trims greedy SSBOs against known RT/ZETA targets, registers writes, and drains buffer updates"
    )]
    #[inline]
    pub(super) fn finalize_resident_draw_data(
        &mut self,
        cmd: &Maxwell3dDrawSnapshot,
        ctx: &ValidatedDrawContext,
        depth_state: DepthState,
        stencil_state: crate::StencilState,
        cbufs: &[(ShaderStage, u32, CbufData)],
        fetched_ssbos: &mut FetchedDrawSsbos,
        xfb_targets: &[CaptureTarget],
        geom: &mut PreparedDrawGeometry,
        bus: &mut dyn GpuMemoryBus,
    ) -> Result<(), GpuExecError> {
        let has_writes = !fetched_ssbos.written.is_empty() || !xfb_targets.is_empty();
        if has_writes {
            let any_greedy = fetched_ssbos.ranges.iter().enumerate().any(|(i, (r, _))| {
                fetched_ssbos
                    .range_min_ends
                    .get(i)
                    .copied()
                    .unwrap_or(u64::MAX)
                    < r.gpu_va().get().saturating_add(r.len().get())
            });
            if any_greedy {
                let need_ds = depth_state.test_enable
                    || depth_state.write_enable
                    || depth_state.bounds_test_enable
                    || stencil_state.enable;
                let non_ssbo_ranges = &mut self.scratch_non_ssbo_ranges;
                non_ssbo_ranges.clear();
                non_ssbo_ranges.extend(ctx.rts.iter().flatten().map(|rt| rt.range));
                if need_ds && let Some(z) = cmd.zeta {
                    non_ssbo_ranges.push(z.range);
                }
                trim_greedy_draw_ssbos_against_non_ssbos(fetched_ssbos, non_ssbo_ranges);
            }
        }

        let op_seq = self.next_op_seq();
        let is_indirect_indexed = matches!(
            &geom.kind,
            WorkerDrawKind::Indexed {
                indirect_slot: Some(_),
                ..
            }
        );
        let zero_draw = (!is_indirect_indexed && cmd.instance_count == 0)
            || match &geom.kind {
                WorkerDrawKind::Arrays {
                    vertex_count,
                    indirect_slot,
                    ..
                } => indirect_slot.is_none() && *vertex_count == 0,
                WorkerDrawKind::Indexed {
                    index_count,
                    indirect_slot,
                    ..
                } => indirect_slot.is_none() && *index_count == 0,
            };
        let early_copies = if zero_draw || !has_writes {
            Vec::new()
        } else {
            let mut early_copies = std::mem::take(&mut self.scratch_early_copies);
            early_copies.clear();
            let mut written = std::mem::take(&mut self.scratch_written_ranges);
            fetched_ssbos.written_ranges_into(&mut written);
            for target in xfb_targets {
                target.add_written(&mut written);
            }
            let reg_res = if written.is_empty() {
                Ok(())
            } else {
                self.register_written_ssbos(&written, &mut early_copies, op_seq, bus)
            };
            self.scratch_written_ranges = written;
            if let Err(err) = reg_res {
                self.scratch_early_copies = early_copies;
                return Err(err);
            }
            if early_copies.iter().any(EarlyCopy::has_bytes) {
                self.eager_ssbo_written_in_submit
                    .store(true, Ordering::Release);
            }
            early_copies
        };
        let mut ssbo_updates = self.ssbo_content_cache.take_pending_updates();
        let geom_updates = self.geom_buffer_cache.take_pending_updates();
        if !geom_updates.is_empty() {
            ssbo_updates.extend(geom_updates);
        }
        let work_seqs = self.alloc_image_work_seqs();
        geom.op_seq = op_seq;
        geom.work_seqs = work_seqs;
        geom.zero_draw = zero_draw;
        geom.ssbo_updates = ssbo_updates;
        geom.early_copies = early_copies;
        geom.cbuf_ids = std::mem::take(&mut self.scratch_cbuf_ids);
        geom.indirect_ubo_patches.clear();
        if let WorkerDrawKind::Indexed {
            indirect_slot: Some(slot),
            ..
        } = geom.kind
            && let Some(patch_va) = self.list_slots.indexed_cb_patch_va(slot)
        {
            for (idx, &(stage, cb_slot, ref data)) in cbufs.iter().enumerate() {
                let bg_idx = match stage {
                    ShaderStage::Vertex | ShaderStage::Mesh => BIND_GROUP_STAGE_VERTEX,
                    ShaderStage::TessControl => 1,
                    ShaderStage::TessEval => 2,
                    ShaderStage::Geometry => 3,
                    ShaderStage::Fragment => BIND_GROUP_STAGE_FRAGMENT,
                    _ => continue,
                };
                let Some(cb) = cmd
                    .const_buffers
                    .get(bg_idx)
                    .and_then(|s| s.get(cb_slot as usize))
                    .and_then(Option::as_ref)
                else {
                    continue;
                };
                let cb_start = cb.address.get();
                let cb_end = cb_start.saturating_add(data.len() as u64);
                if patch_va >= cb_start && patch_va.saturating_add(8) <= cb_end {
                    if let Some(id_slot) = geom.cbuf_ids.get_mut(idx) {
                        *id_slot = 0;
                    }
                    geom.indirect_ubo_patches
                        .push((stage, cb_slot, patch_va.wrapping_sub(cb_start)));
                }
            }
        }
        geom.resident_ubos = std::mem::take(&mut self.scratch_resident_ubos);
        Ok(())
    }

    /// Reads vertex/mesh and fragment stage texture handles in the Data phase via `cbuf_read_cache`
    /// so `resident_draw` (`ImageStage`) never touches `CbufReadCache`.
    #[expect(
        clippy::too_many_arguments,
        reason = "populates pre-allocated PreparedDrawTexHandles in place without extra moves"
    )]
    #[inline]
    pub(super) fn prepare_resident_draw_tex_handles(
        &mut self,
        cmd: &Maxwell3dDrawSnapshot,
        via_header_index: bool,
        vs_textures: &[Texture2dBinding],
        fs_textures: &[Texture2dBinding],
        cbufs: &[(ShaderStage, u32, CbufData)],
        out: &mut PreparedDrawTexHandles,
        bus: &mut dyn GpuMemoryBus,
    ) -> Result<(), GpuExecError> {
        let root_tables = cmd.native_root_tables.as_deref();
        if vs_textures.is_empty() {
            out.vs.clear();
        } else {
            let mut vs = std::mem::take(&mut self.scratch_tex_handles_vs);
            vs.clear();
            if let Err(err) = read_stage_tex_handles(
                first_stage(cmd),
                vs_textures,
                &cmd.const_buffers[BIND_GROUP_STAGE_VERTEX],
                cbufs,
                root_tables,
                cmd.bindless_texture_cb_slot,
                via_header_index,
                Some(&mut self.cbuf_read_cache),
                bus,
                &mut vs,
            ) {
                self.scratch_tex_handles_vs = vs;
                return Err(err);
            }
            out.vs = vs;
        }
        if fs_textures.is_empty() {
            out.fs.clear();
        } else {
            let mut fs = std::mem::take(&mut self.scratch_tex_handles_fs);
            fs.clear();
            if let Err(err) = read_stage_tex_handles(
                ShaderStage::Fragment,
                fs_textures,
                &cmd.const_buffers[BIND_GROUP_STAGE_FRAGMENT],
                cbufs,
                root_tables,
                cmd.bindless_texture_cb_slot,
                via_header_index,
                Some(&mut self.cbuf_read_cache),
                bus,
                &mut fs,
            ) {
                self.scratch_tex_handles_fs = fs;
                return Err(err);
            }
            out.fs = fs;
        }
        Ok(())
    }

    /// Runs the Data phase of a resident compute dispatch (shader prep, constant buffers, and
    /// SSBO/texel-buffer resolution) before handing off to the Image phase.
    #[expect(
        clippy::too_many_lines,
        reason = "prepares shader, cbufs, and SSBOs for a resident compute dispatch in one phase"
    )]
    pub(super) fn prepare_resident_compute_data(
        &mut self,
        snapshot: &KeplerComputeDispatchSnapshot,
        compute_sink: &mut VkKeplerComputeSink,
        bus: &mut dyn GpuMemoryBus,
    ) -> Result<PreparedComputeData, GpuExecError> {
        self.prime_compute_scratch();
        let target = self.compute_dummy_target;
        let timers_enabled = self.perf.timing_enabled();
        let shader = compute_sink.prepare_shader_for_resident(
            snapshot,
            &self.dirty_ssbos,
            bus,
            timers_enabled,
        )?;
        let tr = &shader.3;
        self.ssbo_content_cache.sync_landed_ssbos(bus);
        let t_cb = timers_enabled.then(Instant::now);
        let mut cbufs = std::mem::take(&mut self.scratch_compute_cbufs);
        cbufs.clear();
        let mut cbuf_ids = std::mem::take(&mut self.scratch_compute_cbuf_ids);
        cbuf_ids.clear();
        let mut cpu_read_cbuf_mask = tr.cpu_read_cbuf_fixed;
        if tr.cpu_read_cbuf_uses_bindless
            && let Some(bit) = 1u32.checked_shl(snapshot.bindless_cb_slot)
        {
            cpu_read_cbuf_mask |= bit;
        }
        let mut resident_ubos = std::mem::take(&mut self.scratch_compute_resident_ubos);
        resident_ubos.clear();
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
            Some(&mut cbuf_ids),
            &mut resident_ubos,
            &mut cp_cb_read_bytes,
            &mut cp_cb_hits,
            &mut cp_cb_misses,
            &mut cp_cb_dirty,
        );
        if let Err(err) = cb_res {
            cbufs.clear();
            self.scratch_compute_cbufs = cbufs;
            cbuf_ids.clear();
            self.scratch_compute_cbuf_ids = cbuf_ids;
            resident_ubos.clear();
            self.scratch_compute_resident_ubos = resident_ubos;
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

        // Fetch SSBOs via the 3D sink's unified SsboContentCache (caching both RO and RW SSBOs).
        let t_ssbo = timers_enabled.then(Instant::now);
        let mut ssbo_acc = std::mem::take(&mut self.scratch_compute_ssbo_acc);
        let out_ssbos = std::mem::take(&mut self.scratch_compute_out_ssbos);
        let out_owners = std::mem::take(&mut self.scratch_compute_out_owners);
        let mut resident_rw_meta = std::mem::take(&mut self.scratch_compute_rw_meta);
        let limits = *compute_sink.compute_limits();
        let texels = buffer_images(&tr.resources.storage_images, &cbufs, snapshot, &limits, bus);
        let mut dispatch = DispatchSsbos {
            bindings: &tr.resources.ssbos,
            texels: &texels,
            texel_align: limits.texel_buffer_offset_align,
            cbufs: &cbufs,
            cta_thread_dim: snapshot.qmd.cta_thread_dim.map(u32::from),
            cta_raster_dim: snapshot
                .indirect_list_slot
                .is_none()
                .then_some(snapshot.qmd.cta_raster_dim),
            align: self
                .translate_config
                .device_caps
                .effective_ssbo_offset_align(),
        };
        let mut lookup = SsboLookup {
            cache: &mut self.ssbo_content_cache,
            dirty_surfaces: &self.dirty_surfaces,
            perf: &self.perf,
            last_err: compute_sink.last_vk_error_mut(),
        };
        let mut resolved = dispatch.resolve(
            &mut lookup,
            bus,
            &mut ssbo_acc,
            out_ssbos,
            out_owners,
            &mut resident_rw_meta,
        );
        let mut in_buffers = match &resolved {
            Ok((fetched, _)) => kept_bindings(&texels, dispatch.texel_align, fetched),
            Err(_) if texels.is_empty() => Some(Vec::new()),
            Err(_) => None,
        };
        if in_buffers.is_none() {
            dispatch.texels = &[];
            resolved = dispatch.resolve(
                &mut lookup,
                bus,
                &mut ssbo_acc,
                Vec::new(),
                Vec::new(),
                &mut resident_rw_meta,
            );
        }
        ssbo_acc.clear();
        self.scratch_compute_ssbo_acc = ssbo_acc;
        let in_buffers = in_buffers.take().unwrap_or_default();
        let (fetched_ssbos, probed_bytes) = match resolved {
            Ok(v) => v,
            Err(err) => {
                cbufs.clear();
                self.scratch_compute_cbufs = cbufs;
                cbuf_ids.clear();
                self.scratch_compute_cbuf_ids = cbuf_ids;
                resident_ubos.clear();
                self.scratch_compute_resident_ubos = resident_ubos;
                resident_rw_meta.clear();
                self.scratch_compute_rw_meta = resident_rw_meta;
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
                            !g.dirty_spans.is_empty(),
                        );
                    } else {
                        resident_rw_meta.push((
                            g.readback_binding,
                            meta.entry_base,
                            meta.content_id,
                            meta.sub_offset,
                            g_dirty_len,
                            !g.dirty_spans.is_empty(),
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
        // Register exact writable SSBO subranges and drain pending SSBO updates in the Data phase.
        let op_seq = self.next_op_seq();
        let mut dirty_rw_targets = std::mem::take(&mut self.scratch_written_ranges);
        dirty_rw_targets.clear();
        for &(binding, ref sb, writable) in &fetched_ssbos.ssbos {
            if writable
                && sb.content_id != 0
                && sb.content_id != SCRATCH_SSBO_CONTENT_ID
                && let Some(&(_, entry_base, _, sub_offset, meta_dirty_len, write_bounded)) =
                    resident_rw_meta.iter().find(|m| m.0 == binding)
            {
                let dirty_len = meta_dirty_len.min(sb.len().saturating_sub(sub_offset));
                add_written_range_bounded(
                    &mut dirty_rw_targets,
                    entry_base,
                    sb.content_id,
                    (sb.offset as u64).saturating_add(sub_offset as u64),
                    dirty_len as u64,
                    write_bounded,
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
                    add_written_range_bounded(
                        &mut dirty_rw_targets,
                        meta.entry_base,
                        meta.content_id,
                        wr_off,
                        wr_len,
                        false,
                    );
                } else {
                    for &(rel_off, span_len) in &g.dirty_spans {
                        let wr_off = meta.buf_offset.saturating_add(rel_off as u64);
                        add_written_range_bounded(
                            &mut dirty_rw_targets,
                            meta.entry_base,
                            meta.content_id,
                            wr_off,
                            span_len as u64,
                            true,
                        );
                    }
                }
            }
        }
        let mut early_copies = std::mem::take(&mut self.scratch_early_copies);
        early_copies.clear();
        let reg_res = if dirty_rw_targets.is_empty() {
            Ok(())
        } else {
            self.register_written_ssbos(&dirty_rw_targets, &mut early_copies, op_seq, bus)
        };
        self.scratch_written_ranges = dirty_rw_targets;
        if let Err(err) = reg_res {
            cbufs.clear();
            self.scratch_compute_cbufs = cbufs;
            cbuf_ids.clear();
            self.scratch_compute_cbuf_ids = cbuf_ids;
            resident_ubos.clear();
            self.scratch_compute_resident_ubos = resident_ubos;
            resident_rw_meta.clear();
            self.scratch_compute_rw_meta = resident_rw_meta;
            early_copies.clear();
            self.scratch_early_copies = early_copies;
            return Err(err);
        }
        let ssbo_updates = self.ssbo_content_cache.take_pending_updates();
        let work_seqs = self.alloc_image_work_seqs();
        Ok(PreparedComputeData {
            target,
            op_seq,
            work_seqs,
            shader: Some(shader),
            cbufs,
            cbuf_ids,
            resident_ubos,
            fetched_ssbos,
            resident_rw_meta,
            in_buffers,
            ssbo_updates,
            early_copies,
            probed_bytes,
            timers_enabled,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::{IMAGE_WORK_SEQ_BUDGET, ImageWorkSeqBudget};
    use crate::maxwell_3d_sink::{VkMaxwell3dSink, VkMaxwell3dSinkConfig};
    use viberden_gpu_core::maxwell::GpuExecError;

    #[test]
    fn alloc_image_work_seqs_is_strictly_monotonic_across_ops_and_fails_closed_on_exhaustion() {
        let mut unallocated = ImageWorkSeqBudget::default();
        assert_eq!(
            unallocated.next(),
            Err(GpuExecError::InvalidSurface(
                "image_work_seq_budget_exhausted"
            ))
        );

        let mut sink = VkMaxwell3dSink::new(VkMaxwell3dSinkConfig::default());
        let op1_data = sink.data.next_work_seq();
        let mut op1_img = sink.data.alloc_image_work_seqs();
        let op2_data = sink.data.next_work_seq();
        let mut op2_img = sink.data.alloc_image_work_seqs();

        let mut prev = op1_data.get();
        for _ in 0..IMAGE_WORK_SEQ_BUDGET {
            let seq = op1_img.next().expect("within reserved budget").get();
            assert!(seq > prev, "seq {seq} must exceed prev {prev}");
            assert!(
                seq < op2_data.get(),
                "op1 image seq {seq} must precede op2 data seq {}",
                op2_data.get()
            );
            prev = seq;
        }
        assert_eq!(
            op1_img.next(),
            Err(GpuExecError::InvalidSurface(
                "image_work_seq_budget_exhausted"
            ))
        );
        let op2_first = op2_img.next().expect("op2 first seq").get();
        assert!(op2_first > op2_data.get());
    }
}
