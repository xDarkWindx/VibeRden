//! Image-residency, descriptor/texture caching, surface mirror, and `VulkanWorker` submission
//! state (`docs/architecture.md` §5.4, M15 Stage 2).
//!
//! Owns all image-phase state (`TextureDecodeCache`, `DescriptorPoolCache`, `SurfaceMirror`,
//! `CachedBindlessHeapState`, `StageTexBankMemo`, `WorkerHandle`) with compile-time isolation from
//! `DataStage` (`CbufReadCache`, `SsboContentCache`, `GeomBufferCache`, `op_seq`, `work_seq`,
//! `ZPassReports`).

use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU64, Ordering};
use std::sync::mpsc::{self, SyncSender};
use std::sync::{Arc, Mutex, PoisonError};
use std::thread;

use viberden_gpu_core::maxwell::GpuExecError;
use viberden_gpu_core::maxwell::list_indirect::ListSlotTable;
use viberden_hw_spec::maxwell::MaxwellRtFormat;
use viberden_shader::{DeviceCaps as ShaderDeviceCaps, ShaderCacheKey, ShaderStage};
use viberden_types::{ByteLen, ChannelHandle, ContentEpoch, GpuVAddr, PageIndex};

use super::bindless_heap::CachedBindlessHeapState;
use super::cbufs::InlinePageEpochTable;
use super::cpu_copies::{CpuCopies, DrawnForCpu};
use super::descriptor_cache::DescriptorPoolCache;
use super::dirty_ssbo::DirtySsboIndex;
use super::draw::{DescPageStrikeState, DrawnTarget, RtZetaMemo, StageTexBankMemo};
use super::handles::{EarlySsboBatchLandCallback, QueuedFrames, VkMaxwell3dLandHandle};
use super::ranges::PhysRangeCache;
use super::residency::SurfaceEpochs;
use super::ssbos::FetchedDrawSsbos;
use super::surface_mirror::SurfaceMirror;
use super::texture_cache::{DrawScratchBuffers, TextureDecodeCache};
use super::tic::DecodedTexture2d;
use super::worker::{
    ActiveSessionKey, COMPUTE_REQ_BATCH_XFER, CbufArcPool, CbufData, ComputeReqPool,
    DRAW_REQ_BATCH_XFER, DrawReqPool, PendingAsyncMsgs, PreambleArcPool, WorkerHandle, WorkerMsg,
    WorkerResidentDrawReq, WorkerState,
};
use super::zpass_reports::ZPassReports;
use super::{
    ValidatedSurface, VkMaxwell3dSinkConfig, stage_memory, vk_err_to_exec_err, written_ssbos,
};
use crate::VkBackendError;
use crate::kepler_compute_sink::ComputeDeviceLimits;
use crate::maxwell_3d::{
    EarlyCopy, Maxwell3dClearColor, Maxwell3dScissor, Maxwell3dVertexLayout, ResidentComputeReq,
    ResidentRtAttachmentReq, ResidentTexBinding, Vk3dPerfAtomics, ZPassLedger,
};
use crate::maxwell_3d_state::{BlendState, Maxwell3dSampleCount, MaxwellDepthFormat};
use crate::rdc_capture::RdcCapture;
use crate::resident_surfaces::{DirtySurfaceIndex, FxHashMap, FxHashSet, ResidentSurfaceKey};
use crate::window_presenter::SwapchainPresentStats;

/// Scratch allocations owned by `DataStage` that were handed to `ImageStage` for a draw and are
/// returned after `ImageStage` finishes so steady-state draws perform zero heap allocations.
#[derive(Default)]
pub(super) struct RecycledDrawScratch {
    pub(super) cbufs: Option<Vec<(ShaderStage, u32, CbufData)>>,
    pub(super) cbuf_ids: Option<Vec<u64>>,
    #[expect(
        clippy::type_complexity,
        reason = "spelled out where it is used, and nowhere else"
    )]
    pub(super) resident_ubos: Option<Vec<(ShaderStage, u32, u64, u64, usize)>>,
    pub(super) vertex_buffers: Option<Vec<(u32, Vec<u8>)>>,
    pub(super) resident_vbs: Option<Vec<(u32, u64, u64, u64, u32)>>,
    pub(super) tex_handles_vs: Option<Vec<(u32, u32)>>,
    pub(super) tex_handles_fs: Option<Vec<(u32, u32)>>,
    pub(super) blend_states: Option<Vec<BlendState>>,
    pub(super) vertex_layout: Option<Maxwell3dVertexLayout>,
    pub(super) fetched_ssbos: Option<FetchedDrawSsbos>,
    pub(super) early_copies: Option<Vec<EarlyCopy>>,
}

/// Scratch allocations owned by `DataStage` that were handed to `ImageStage` for a compute
/// dispatch and are returned afterward for zero-allocation steady-state dispatches.
#[derive(Default)]
pub(super) struct RecycledComputeScratch {
    pub(super) cbufs: Option<Vec<(ShaderStage, u32, CbufData)>>,
    pub(super) cbuf_ids: Option<Vec<u64>>,
    #[expect(
        clippy::type_complexity,
        reason = "spelled out where it is used, and nowhere else"
    )]
    pub(super) resident_ubos: Option<Vec<(u32, u64, u64, usize, u64)>>,
    pub(super) ssbo_ranges: Option<Vec<(viberden_gpu_core::GpuVAddrRange, bool)>>,
    pub(super) ssbo_min_ends: Option<Vec<u64>>,
    pub(super) ssbo_writebacks: Option<Vec<super::ssbos::SsboWritebackEntry>>,
    pub(super) ssbo_out_ssbos: Option<Vec<(u32, super::ssbos::SsboBytes, bool)>>,
    pub(super) ssbo_out_owners: Option<Vec<super::SsboRangeOwner>>,
    pub(super) rw_meta: Option<Vec<super::compute_ssbos::WrittenWindow>>,
    pub(super) early_copies: Option<Vec<EarlyCopy>>,
}

/// 32-byte validated TIC/TSC descriptor word slot used by `StageTexBankMemo`'s `slow_coh`
/// descriptor validation path (2-way set-associative across 2048 sets = 4096 slots, cross-submit).
#[derive(Clone, Copy)]
pub(super) struct ValidatedDescWordSlot {
    pub(super) phys: u64,
    pub(super) non_inline_epoch: u64,
    pub(super) region_ni_epoch: u64,
    pub(super) inline_seq: u64,
    pub(super) bytes: [u8; 32],
}

impl ValidatedDescWordSlot {
    pub(super) const EMPTY: Self = Self {
        phys: u64::MAX,
        non_inline_epoch: u64::MAX,
        region_ni_epoch: u64::MAX,
        inline_seq: u64::MAX,
        bytes: [0; 32],
    };
}

/// Lock-free-checked async worker error slot: avoids a `Mutex::lock()` on every draw on the
/// error-free fast path while preserving exact delivery of the first worker failure.
pub(super) struct AsyncErrorSlot {
    has_err: AtomicBool,
    msg: Mutex<Option<String>>,
}

impl AsyncErrorSlot {
    pub(super) fn new() -> Self {
        Self {
            has_err: AtomicBool::new(false),
            msg: Mutex::new(None),
        }
    }

    #[cold]
    #[inline(never)]
    pub(super) fn record(&self, make_msg: impl FnOnce() -> String) {
        let mut guard = self.msg.lock().unwrap_or_else(PoisonError::into_inner);
        if guard.is_none() {
            *guard = Some(make_msg());
            self.has_err.store(true, Ordering::Release);
        }
    }

    #[inline(always)]
    pub(super) fn take_fast(&self) -> Option<String> {
        if !self.has_err.load(Ordering::Acquire) {
            return None;
        }
        let mut guard = self.msg.lock().unwrap_or_else(PoisonError::into_inner);
        self.has_err.store(false, Ordering::Release);
        guard.take()
    }
}

/// In-place surface trim deferred from `try_trim_in_place` so `resident_clear_surfaces` can
/// fuse it into the immediately following `WorkerMsg::ResidentClearAsync` (one worker roundtrip,
/// one `finish_resident_op`, and one `DirtySurfaceIndex` retire instead of two).
pub(super) struct DeferredClearTrim {
    pub(super) target: ActiveSessionKey,
    pub(super) req: Box<crate::maxwell_3d::TrimAndCreateSurfaceReq>,
    pub(super) sync: super::worker::OptimisticSurfaceSync,
    pub(super) has_trimmed_pre_mark: bool,
    pub(super) image_id: u64,
}

/// Image-phase state of [`super::VkMaxwell3dSink`], isolated from `DataStage` caches and stream
/// sequence counters.
#[expect(
    clippy::struct_excessive_bools,
    reason = "each bool is an independent image-stage residency or capability flag"
)]
pub(super) struct ImageStage {
    pub(super) zpass_reports: ZPassReports,
    pub(super) rdc_capture: Option<Arc<RdcCapture>>,
    pub(super) worker_thread_init: Option<Arc<dyn Fn() + Send + Sync>>,
    pub(super) drop_worker_thread_init: Option<Arc<dyn Fn() + Send + Sync>>,
    pub(super) config: VkMaxwell3dSinkConfig,
    #[cfg(test)]
    pub(super) allow_d24_unorm_s8: bool,
    pub(super) device_caps_synced: bool,
    /// Images take what others hold of the same guest memory without going through it.
    pub(super) image_alias_on_gpu: bool,
    /// Resident color surface IDs created solely by clears and never drawn/blitted/compute-written.
    pub(super) clear_only_surface_ids: FxHashSet<u64>,
    /// Self-verifying `clear_exact` pending check: `gpu_va -> (shrunk_width, height)`.
    pub(super) clear_exact_pending: FxHashMap<u64, (u32, u32)>,
    /// Addresses where a draw/clear/blit used a different size after `clear_exact`, disabling it.
    pub(super) clear_exact_unsafe: FxHashSet<u64>,
    /// Learned logical `(w, h)` extents for GOB-padded BlockLinear RTs observed via `is_corner_of`:
    /// `(first_phys, orig_w, orig_h) -> (logical_w, logical_h)`.
    pub(super) learned_rt_extents: FxHashMap<(u64, u32, u32), (u32, u32)>,
    /// Per-shape keys `(first_phys, orig_w, orig_h)` blacklisted from learned logical RT shrinking.
    pub(super) learned_rt_unsafe: FxHashSet<(u64, u32, u32)>,
    /// Epoch bumped whenever `learned_rt_extents` changes so `RtZetaMemo` picks up new logical sizes.
    pub(super) learned_rt_epoch: u64,
    /// Bounded recent physical ranges filled via `vkCmdFillBuffer` (for bounce-back diagnostics).
    pub(super) ssbo_filled_ranges: Vec<(u64, u64)>,
    pub(super) synced_device_caps: Arc<Mutex<Option<ShaderDeviceCaps>>>,
    pub(super) synced_compute_limits: Arc<Mutex<Option<ComputeDeviceLimits>>>,
    pub(super) cached_compute_limits: Option<ComputeDeviceLimits>,
    pub(super) worker: Option<WorkerHandle>,
    /// Set by `shutdown_worker`, which no work may follow.
    pub(super) shut_down: bool,
    pub(super) pipelines_evicted: Arc<AtomicU64>,
    pub(super) pipeline_cache_loaded: Arc<AtomicU64>,
    pub(super) pipeline_cache_rebuilt: Arc<AtomicU64>,
    pub(super) pipeline_cache_saved: Arc<AtomicU64>,
    pub(super) pipeline_cache_save_errors: Arc<AtomicU64>,
    pub(super) last_pipeline_cache_save_error: Arc<Mutex<Option<String>>>,
    pub(super) ssbo_conservative_dirty_bytes: Arc<AtomicU64>,
    pub(super) oob_vertex_index_draws: Arc<AtomicU64>,
    pub(super) ssbo_alias_rejects: Arc<AtomicU64>,
    pub(super) texture_cache: TextureDecodeCache,
    /// Image-phase mirror of inline cbuf page epochs so `ImageStage` validates texture/descriptor
    /// memoization without touching `CbufReadCache` (M15 Stage 2).
    pub(super) image_inline_page_epochs: InlinePageEpochTable,
    pub(super) scratch_buffers: DrawScratchBuffers,
    pub(super) null_texture_bindings: Arc<AtomicU64>,
    /// Populated TICs the bindless heap left null (unsupported, integer, undecodable).
    pub(super) bindless_heap_null_slots: Arc<AtomicU64>,
    /// Draws that read the bindless heap and the populated slots they fetched.
    pub(super) bindless_heap_draws: Arc<AtomicU64>,
    pub(super) bindless_heap_textures: Arc<AtomicU64>,
    pub(super) d24_emulated_via_d32_count: Arc<AtomicU64>,
    pub(super) d24_emulated_via_d32: Arc<AtomicBool>,
    pub(super) d24_unorm_s8_supported: Arc<AtomicBool>,
    pub(super) format_storage_support: Arc<Mutex<FxHashMap<ash::vk::Format, bool>>>,
    pub(super) local_format_storage_cache: FxHashMap<ash::vk::Format, bool>,
    pub(super) dual_src_blend_supported: Arc<AtomicBool>,
    /// [`crate::maxwell_3d_state::ListRestart`] of the host as bits; nothing until the worker opens its session.
    pub(super) list_restart: Arc<AtomicU8>,
    pub(super) conditional_rendering_supported: Arc<AtomicBool>,
    pub(super) demote_supported: Arc<AtomicBool>,
    pub(super) storage_image_extended_formats_supported: Arc<AtomicBool>,
    /// `DEVICE_LOCAL` heap bytes of the live device (`0` until the worker opens it); sizes the
    /// decoded-texture cache the same way the worker sizes its resident textures.
    pub(super) device_local_bytes: Arc<AtomicU64>,
    pub(super) last_device_local_bytes: u64,
    pub(super) back_ubo_ring: Arc<crate::upload_arena::SharedDirectUboRing>,
    pub(super) front_ubo_ring: Arc<crate::upload_arena::SharedDirectUboRing>,
    pub(super) depth_fallback_logs: Arc<Mutex<Vec<String>>>,
    pub(super) last_vk_error: Option<String>,
    pub(super) worker_tx_shared: Arc<Mutex<Option<SyncSender<WorkerMsg>>>>,
    pub(super) pending_async: Arc<PendingAsyncMsgs>,
    pub(super) dirty_surfaces: Arc<DirtySurfaceIndex>,
    pub(super) dirty_ssbos: Arc<DirtySsboIndex>,
    pub(super) early_ssbo_lander: Arc<Mutex<Option<Arc<EarlySsboBatchLandCallback>>>>,
    pub(super) has_early_ssbo_lander: Arc<AtomicBool>,
    pub(super) eager_ssbo_written_in_submit: Arc<AtomicBool>,
    /// Bumped whenever a surface `mark_written` overlaps an active dirty SSBO/report page.
    pub(super) dirty_ssbo_surface_overlap_gen: Arc<AtomicU64>,
    /// Per-page re-arm strike state shared across all `StageTexBankMemo` entries (`u8::MAX` = blocked).
    pub(super) desc_page_strikes: FxHashMap<u64, DescPageStrikeState>,
    pub(super) resident_rt_hits: Arc<AtomicU64>,
    pub(super) resident_rt_misses: Arc<AtomicU64>,
    pub(super) resident_rt_landings: Arc<AtomicU64>,
    pub(super) resident_rt_as_tex_hits: Arc<AtomicU64>,
    pub(super) resident_rt_feedback_copies: Arc<AtomicU64>,
    pub(super) rt_verify_mismatches: Arc<AtomicU64>,
    pub(super) rt_verify_skipped: Arc<AtomicU64>,
    pub(super) resident_2d_blits: Arc<AtomicU64>,
    pub(super) resident_batch_flushes: Arc<AtomicU64>,
    pub(super) verify_blit_sink: Option<Box<crate::fermi_2d_sink::VkFermi2dSink>>,
    pub(super) phys_range_cache: PhysRangeCache,
    pub(super) mirror_epoch: Arc<AtomicU64>,
    pub(super) topology_epoch: Arc<AtomicU64>,
    pub(super) land_epoch: Arc<AtomicU64>,
    /// Those of the last list of surfaces.
    pub(super) listed: SurfaceEpochs,
    pub(super) shared_next_image_id: Arc<AtomicU64>,
    pub(super) next_pre_mark_seq: u64,
    pub(super) local_mirror_bumps: u64,
    pub(super) has_optimistic_snapshots: bool,
    pub(super) mirror: SurfaceMirror,
    pub(super) cached_mirror_epoch: u64,
    pub(super) applied_mirror_forget_seq: u64,
    pub(super) last_pre_land_mirror_epoch: u64,
    pub(super) last_pre_land_topology_epoch: u64,
    pub(super) last_pre_land_land_epoch: u64,
    pub(super) pre_land_under_budget: bool,
    pub(super) pre_land_clean_keys: FxHashMap<ResidentSurfaceKey, (u64, (u64, u64))>,
    /// By image: its pages, which are as the surface left them, and how far the writes to watched
    /// pages were when that was found. Many draws of a frame sample the same few surfaces.
    pub(super) validated_clean_surfaces: FxHashMap<u64, ValidatedSurface>,
    pub(super) swapchain_stats: Arc<Mutex<SwapchainPresentStats>>,
    pub(super) queued_frames: Arc<QueuedFrames>,
    pub(super) perf: Arc<Vk3dPerfAtomics>,
    pub(super) async_error: Arc<AsyncErrorSlot>,
    pub(super) draw_req_pool: DrawReqPool,
    #[expect(clippy::vec_box, reason = "the boxes themselves are recycled")]
    pub(super) local_draw_req_pool: Vec<Box<WorkerResidentDrawReq>>,
    pub(super) compute_req_pool: ComputeReqPool,
    #[expect(clippy::vec_box, reason = "the boxes themselves are recycled")]
    pub(super) local_compute_req_pool: Vec<Box<ResidentComputeReq>>,
    /// Shared pool handles passed through to `WorkerState` on worker spawn.
    pub(super) cbuf_arc_pool: CbufArcPool,
    pub(super) preamble_arc_pool: PreambleArcPool,
    pub(super) compute_dummy_target: ActiveSessionKey,
    pub(super) scratch_alias_resolved_ends: Vec<(u64, u64)>,
    pub(super) scratch_alias_spans: Vec<Option<(usize, usize)>>,
    pub(super) scratch_alias_raw: Vec<(u64, u64)>,
    pub(super) scratch_alias_non_ssbo: Vec<(viberden_gpu_core::GpuVAddrRange, bool)>,
    pub(super) scratch_alias_all: Vec<(viberden_gpu_core::GpuVAddrRange, bool)>,
    pub(super) scratch_resident_rts: Vec<Option<ResidentRtAttachmentReq>>,
    pub(super) scratch_resident_textures: Vec<ResidentTexBinding>,
    pub(super) scratch_normal_textures: Vec<DecodedTexture2d>,
    pub(super) scratch_non_ssbo_ranges: Vec<viberden_gpu_core::GpuVAddrRange>,
    pub(super) scratch_raw_watched: Vec<(GpuVAddr, ByteLen)>,
    pub(super) scratch_raw_watched_regions: Vec<(usize, u64)>,
    pub(super) scratch_raw_watched_pages: Vec<(PageIndex, ContentEpoch)>,
    pub(super) scratch_raw_watched_tex_pages: Vec<(PageIndex, ContentEpoch)>,
    pub(super) scratch_raw_watched_desc_words: Vec<(GpuVAddr, [u32; 8])>,
    pub(super) scratch_raw_memory: Vec<(GpuVAddr, ByteLen)>,
    pub(super) scratch_written_ranges: Vec<written_ssbos::WrittenRange>,
    pub(super) scratch_uploaded_draw_textures: Vec<(u64, Option<u32>)>,
    pub(super) scratch_rt_keys: Vec<Option<DrawnTarget>>,
    pub(super) scratch_active_write_ranges: Vec<(u64, u64)>,
    pub(super) scratch_res_tex_normalized: Vec<bool>,
    pub(super) scratch_res_tex_ranges: Vec<viberden_gpu_core::GpuVAddrRange>,
    pub(super) last_rt_zeta: Option<(u64, RtZetaMemo)>,
    pub(super) rt_zeta_memo: FxHashMap<u64, RtZetaMemo>,
    pub(super) partial_clean_watches:
        FxHashMap<ResidentSurfaceKey, super::draw::PartialCleanSurfaceWatch>,
    pub(super) draw_seq: u64,
    pub(super) local_tex_memo_hits: u64,
    pub(super) local_resident_rt_hits: u64,
    pub(super) local_img_dep_draws: u64,
    pub(super) local_img_dep_crossings: u64,
    pub(super) stage_tex_bank_memo: [FxHashMap<u64, StageTexBankMemo>; 2],
    /// Most recently valid `StageTexBankMemo` hashes per shader (4-slot MRU) for 1..=4-slot
    /// delta-patch reuse.
    pub(super) last_stage_tex_memo: [FxHashMap<ShaderCacheKey, [u64; 4]>; 2],
    /// Last hit/inserted `stage_memo_hash` per stage (`[VS, FS]`) skipping `last_stage_tex_memo`
    /// hash-map lookups on repeated consecutive hits for the same shader+handles.
    pub(super) last_stage_tex_hit_mh: [u64; 2],
    /// 1024-slot per-submit cache of validated 32-byte TIC/TSC descriptor words.
    pub(super) validated_desc_words: Box<[ValidatedDescWordSlot]>,
    pub(super) changed_mappings: stage_memory::ChangedMappings,
    pub(super) stage_tex_bank_seen: [Box<[u64]>; 2],
    pub(super) cpu_copies: Arc<CpuCopies>,
    pub(super) drawn_for_cpu: DrawnForCpu,
    pub(super) descriptor_pool_cache: DescriptorPoolCache,
    pub(super) submit_seq: u64,
    pub(super) resident_write_seq: u64,
    pub(super) cached_bindless_heap: Option<CachedBindlessHeapState>,
    /// What `cached_bindless_heap` says of the card's heap is on the way to it. Still set when the
    /// next draw comes, that draw never left.
    pub(super) heap_unsent: bool,
    pub(super) cached_land_handle: VkMaxwell3dLandHandle,
    pub(super) list_slots: Arc<ListSlotTable>,
    pub(super) selected_zpass_counter: Option<ChannelHandle>,
    pub(super) defer_clear_trims_active: bool,
    pub(super) deferred_clear_trims: Vec<DeferredClearTrim>,
}

impl ImageStage {
    /// Flushes queued asynchronous GPU messages to the Vulkan worker without triggering
    /// submit-boundary cache invalidation or eager SSBO landing (used mid-submit before sync RPCs).
    pub(super) fn flush_pending_async_msgs_only(&mut self) -> Result<(), GpuExecError> {
        if !self.pending_async.has_pending.load(Ordering::Acquire) {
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

    pub(super) fn alloc_image_id(&self) -> u64 {
        self.shared_next_image_id.fetch_add(1, Ordering::Relaxed)
    }

    #[inline]
    pub(super) fn mark_clear_exact_unsafe(&mut self, gpu_va: u64) {
        if self.clear_exact_unsafe.len() >= 4096 {
            self.clear_exact_unsafe.clear();
        }
        self.clear_exact_unsafe.insert(gpu_va);
    }

    #[inline]
    pub(super) fn verify_clear_exact_surface(&mut self, gpu_va: u64, width: u32, height: u32) {
        if let Some((exp_w, exp_h)) = self.clear_exact_pending.remove(&gpu_va)
            && (width != exp_w || height != exp_h)
        {
            self.mark_clear_exact_unsafe(gpu_va);
        }
    }

    /// Records a GOB-identical logical sample extent `(lw, lh)` for a padded BlockLinear RT at
    /// `first_phys` so subsequent draws/clears render directly into `(lw, lh)` without `FeedbackCopy`.
    /// Under dynamic resolution, updating `(lw, lh)` on shape changes keeps the target adaptive
    /// instead of permanently blacklisting it on the first resolution step.
    pub(super) fn record_learned_rt_extent(
        &mut self,
        first_phys: u64,
        orig_w: u32,
        orig_h: u32,
        lw: u32,
        lh: u32,
    ) {
        let key = (first_phys, orig_w, orig_h);
        if first_phys == 0 || self.learned_rt_unsafe.contains(&key) {
            return;
        }
        if let Some(prev) = self.learned_rt_extents.get_mut(&key) {
            if *prev != (lw, lh) {
                *prev = (lw, lh);
                self.learned_rt_epoch = self.learned_rt_epoch.wrapping_add(1);
            }
            return;
        }
        if self.learned_rt_extents.len() >= 2048 {
            return;
        }
        self.learned_rt_extents.insert(key, (lw, lh));
        self.learned_rt_epoch = self.learned_rt_epoch.wrapping_add(1);
    }

    /// Blacklists `(first_phys, orig_w, orig_h)` (or any learned key at `first_phys` whose shrunk
    /// dims are strictly smaller than `(orig_w, orig_h)`) from learned logical RT shrinking.
    pub(super) fn mark_learned_rt_unsafe(&mut self, first_phys: u64, orig_w: u32, orig_h: u32) {
        if first_phys == 0 {
            return;
        }
        if self.learned_rt_unsafe.len() >= 4096 {
            self.learned_rt_unsafe.clear();
        }
        let key = (first_phys, orig_w, orig_h);
        self.learned_rt_unsafe.insert(key);
        let mut removed = self.learned_rt_extents.remove(&key).is_some();
        let before = self.learned_rt_extents.len();
        self.learned_rt_extents
            .retain(|&(fp, ow, oh), &mut (lw, lh)| {
            if fp == first_phys
                && (orig_w > lw || orig_h > lh)
                && orig_w <= ow
                && orig_h <= oh
            {
                self.learned_rt_unsafe.insert((fp, ow, oh));
                false
            } else {
                true
            }
        });
        if self.learned_rt_extents.len() != before {
            removed = true;
        }
        if removed {
            self.learned_rt_epoch = self.learned_rt_epoch.wrapping_add(1);
        }
    }

    /// Applies a learned GOB-identical logical extent to a `TargetSurface` (and optional RT/ZETA
    /// register copy) when `residency_mode != Verify`. Returns `Some((lw, lh))` if shrunk.
    #[inline]
    pub(super) fn apply_learned_rt_extent(
        &self,
        surface: &mut super::residency::TargetSurface,
        rt_copy: Option<&mut viberden_gpu_core::Maxwell3dRenderTarget>,
        zeta_copy: Option<&mut viberden_gpu_core::Maxwell3dZetaTarget>,
    ) -> Option<(u32, u32)> {
        if self.config.residency_mode == viberden_policy::GpuResidencyMode::Verify
            || self.learned_rt_extents.is_empty()
        {
            return None;
        }
        let &(first_phys, _) = surface.key.phys_ranges.first()?;
        let &(lw, lh) = self
            .learned_rt_extents
            .get(&(first_phys, surface.key.width, surface.key.height))?;
        if !super::resident_textures::is_same_block_linear_footprint(&surface.key, lw, lh) {
            return None;
        }
        surface.key.width = lw;
        surface.key.height = lh;
        match &mut surface.packing {
            crate::resident_surfaces::ResidentSurfacePackingMeta::Color { rt, .. } => {
                rt.width = lw;
                rt.height = lh;
            }
            crate::resident_surfaces::ResidentSurfacePackingMeta::DepthStencil { zeta, .. } => {
                zeta.width = lw;
                zeta.height = lh;
            }
            _ => {}
        }
        if let Some(rt) = rt_copy {
            rt.width = lw;
            rt.height = lh;
        }
        if let Some(zeta) = zeta_copy {
            zeta.width = lw;
            zeta.height = lh;
        }
        Some((lw, lh))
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

    pub(super) fn send_async_worker_msg(&mut self, msg: WorkerMsg) -> Result<(), GpuExecError> {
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

    /// Coalesces a deferred `ZPass` operation (`Select` / `Clear` / `Report`) into the trailing
    /// `ZPassOpBatch` inside `PendingAsyncMsgs`.
    pub(super) fn send_async_zpass_op(
        &mut self,
        op: super::worker::ZPassBatchOp,
    ) -> Result<(), GpuExecError> {
        if self.worker.is_none() {
            let _ = self.ensure_worker()?;
        }
        let Some(ref w) = self.worker else {
            return Err(GpuExecError::InvalidSurface("vk_worker_unavailable"));
        };
        self.pending_async
            .push_zpass_op(op, &w.tx)
            .inspect_err(|_| {
                self.last_vk_error = Some(String::from("vk_worker_disconnected"));
            })
    }

    /// Coalesces a deferred `ZPass` report into the trailing `ZPassOpBatch` inside
    /// `PendingAsyncMsgs`, avoiding millions of per-report `Box::new` allocations.
    pub(super) fn send_async_zpass_report(
        &mut self,
        value: viberden_gpu_core::Maxwell3dReportValue,
        target: crate::maxwell_3d::ZPassReportTarget,
    ) -> Result<(), GpuExecError> {
        self.send_async_zpass_op(super::worker::ZPassBatchOp::Report(value, target))
    }

    /// Coalesces a `ZPass` counter clear into the trailing `ZPassOpBatch` inside
    /// `PendingAsyncMsgs`.
    pub(super) fn send_async_zpass_clear(
        &mut self,
        counter: ChannelHandle,
    ) -> Result<(), GpuExecError> {
        self.send_async_zpass_op(super::worker::ZPassBatchOp::Clear(counter))
    }

    /// Flushes Data-phase SSBO/geometry updates and early-copy plans in stream order when
    /// `ImageStage` rejects a command before submitting its draw or compute message (Rule 7).
    pub(super) fn flush_buffer_updates(
        &mut self,
        target: ActiveSessionKey,
        ssbo_updates: Vec<crate::maxwell_3d::ResidentSsboUpdate>,
        early_copies: Vec<EarlyCopy>,
    ) -> Result<(), GpuExecError> {
        if ssbo_updates.is_empty() && early_copies.is_empty() {
            return Ok(());
        }
        self.send_async_worker_msg(WorkerMsg::ApplyBufferUpdates(Box::new(
            super::worker::ApplyBufferUpdatesMsg {
                target,
                ssbo_updates,
                early_copies,
            },
        )))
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

    pub(super) fn ensure_worker_flushed(&mut self) -> Result<&SyncSender<WorkerMsg>, GpuExecError> {
        self.flush_pending_async_msgs_only()?;
        self.ensure_worker()
    }

    pub(super) fn flush_pending_batch(&mut self) -> Result<(), GpuExecError> {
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

    pub(super) fn on_worker_error(&mut self, msg: String) {
        self.last_vk_error = Some(msg);
        self.cached_bindless_heap = None;
        self.clear_exact_pending.clear();
        self.learned_rt_extents.clear();
        self.learned_rt_unsafe.clear();
        self.learned_rt_epoch = self.learned_rt_epoch.wrapping_add(1);
        self.last_rt_zeta = None;
        self.rt_zeta_memo.clear();
        self.stage_tex_bank_memo[0].clear();
        self.stage_tex_bank_memo[1].clear();
        self.texture_cache.on_worker_error();
    }

    pub(super) fn finish_worker_reply<T>(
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

    /// Opens or closes a requested capture before the next operation is sent to the owner thread.
    pub(super) fn step_rdc_capture(&mut self) {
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

    #[inline(always)]
    pub(super) fn check_async_error(&mut self) -> Result<(), GpuExecError> {
        if let Some(msg) = self.async_error.take_fast() {
            self.on_worker_error(msg);
            return Err(GpuExecError::InvalidSurface("vk_worker_async_error"));
        }
        Ok(())
    }

    /// Synchronizes `texture_cache`'s budget once the worker has reported `device_local_bytes`.
    pub(super) fn sync_device_local_bytes(&mut self) -> u64 {
        let device_local_bytes = self.device_local_bytes.load(Ordering::Acquire);
        if device_local_bytes != self.last_device_local_bytes {
            self.last_device_local_bytes = device_local_bytes;
            self.texture_cache
                .set_device_local_bytes(device_local_bytes);
        }
        device_local_bytes
    }

    /// Has the worker make its device now, before the first command waits a second for it. Only for a
    /// session with a window: others may end without any work for the GPU.
    ///
    /// Nobody reads the answer: a command that finds no device has the worker try again, and
    /// reports what went wrong.
    pub(super) fn make_device_ahead(&mut self) {
        if self.config.window_present.is_none() {
            return;
        }
        let target = ActiveSessionKey::single(
            1280,
            720,
            MaxwellRtFormat::A8B8G8R8Unorm,
            None,
            Maxwell3dSampleCount::default(),
        );
        if let Ok(worker) = self.ensure_worker() {
            let (reply, _) = mpsc::sync_channel(1);
            let _ = worker.send(WorkerMsg::QueryDeviceCaps(Box::new(
                super::worker::QueryDeviceCapsMsg { target, reply },
            )));
        }
    }

    /// Synchronizes `ImageStage`'s device capabilities and compute limits from the worker session.
    /// Returns the synced `(ShaderDeviceCaps, Option<ComputeDeviceLimits>)` when newly fetched.
    pub(super) fn sync_image_caps(
        &mut self,
        target: &ActiveSessionKey,
    ) -> Result<Option<(ShaderDeviceCaps, Option<ComputeDeviceLimits>)>, GpuExecError> {
        if self.device_caps_synced {
            self.sync_device_local_bytes();
            return Ok(None);
        }
        let maybe_caps = self
            .synced_device_caps
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .as_ref()
            .copied();
        let caps = if let Some(c) = maybe_caps {
            c
        } else {
            let (reply_tx, reply_rx) = mpsc::sync_channel(1);
            let send_res = self
                .ensure_worker_flushed()?
                .send(WorkerMsg::QueryDeviceCaps(Box::new(
                    super::worker::QueryDeviceCapsMsg {
                        target: *target,
                        reply: reply_tx,
                    },
                )));
            if send_res.is_err() {
                self.last_vk_error = Some(String::from("vk_worker_disconnected"));
                return Err(GpuExecError::InvalidSurface("vk_worker_disconnected"));
            }
            self.finish_worker_reply(reply_rx.recv())?
        };
        let compute_limits = self
            .synced_compute_limits
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .as_ref()
            .copied();
        if let Some(cl) = compute_limits {
            self.cached_compute_limits = Some(cl);
        }
        self.device_caps_synced = true;
        self.sync_device_local_bytes();
        Ok(Some((caps, compute_limits)))
    }

    pub(super) const fn selected_zpass_counter(&self) -> Option<ChannelHandle> {
        self.selected_zpass_counter
    }

    pub(super) fn send_zpass_selection(
        &mut self,
        counter: Option<ChannelHandle>,
    ) -> Result<(), GpuExecError> {
        if self.selected_zpass_counter != counter {
            self.send_async_zpass_op(super::worker::ZPassBatchOp::Select(counter))?;
            self.selected_zpass_counter = counter;
        }
        Ok(())
    }

    pub(super) fn ensure_worker(&mut self) -> Result<&SyncSender<WorkerMsg>, GpuExecError> {
        if self.worker.is_none() {
            if self.shut_down {
                self.last_vk_error = Some(String::from("vk_worker_shut_down"));
                return Err(GpuExecError::InvalidSurface("vk_worker_shut_down"));
            }
            self.texture_cache.on_worker_reset();
            self.selected_zpass_counter = None;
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
            let worker_cond_render = Arc::clone(&self.conditional_rendering_supported);
            let worker_demote = Arc::clone(&self.demote_supported);
            let worker_si_ext_fmts = Arc::clone(&self.storage_image_extended_formats_supported);
            let worker_device_local_bytes = Arc::clone(&self.device_local_bytes);
            let worker_back_ubo_ring = Arc::clone(&self.back_ubo_ring);
            let worker_front_ubo_ring = Arc::clone(&self.front_ubo_ring);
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
            let worker_undo_journal = Arc::clone(&self.cached_land_handle.undo_journal);
            let worker_images_op_progress = Arc::clone(&self.cached_land_handle.images_op_progress);
            let worker_swapchain_stats = Arc::clone(&self.swapchain_stats);
            let worker_queued_frames = Arc::clone(&self.queued_frames);
            let worker_perf = Arc::clone(&self.perf);
            let worker_async_error = Arc::clone(&self.async_error);
            let worker_draw_req_pool = Arc::clone(&self.draw_req_pool);
            let worker_compute_req_pool = Arc::clone(&self.compute_req_pool);
            let worker_cbuf_arc_pool = Arc::clone(&self.cbuf_arc_pool);
            let worker_preamble_arc_pool = Arc::clone(&self.preamble_arc_pool);
            let worker_pending_async = Arc::clone(&self.pending_async);
            let worker_urgent_early_land = Arc::clone(&self.cached_land_handle.urgent_early_land);
            let worker_init_hook = self.worker_thread_init.clone();
            let drop_init_hook = self.drop_worker_thread_init.clone();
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
                        session_dev: None,
                        zpass_without_session: ZPassLedger::default(),
                        depth_reconfigures: worker_depth_reconfigures,
                        d24_emulated_via_d32_count: worker_d24_emulated_count,
                        d24_emulated_via_d32: worker_d24_emulated,
                        d24_unorm_s8_supported: worker_d24_unorm_s8_supported,
                        format_storage_support: worker_format_storage_support,
                        dual_src_blend_supported: worker_dual_src_blend,
                        list_restart: worker_list_restart,
                        conditional_rendering_supported: worker_cond_render,
                        demote_supported: worker_demote,
                        storage_image_extended_formats_supported: worker_si_ext_fmts,
                        device_local_bytes: worker_device_local_bytes,
                        back_ubo_ring: worker_back_ubo_ring,
                        front_ubo_ring: worker_front_ubo_ring,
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
                        undo_journal: worker_undo_journal,
                        images_op_progress: worker_images_op_progress,
                        cached_undo_journal: None,
                        cached_images_op_progress: None,
                        early_land_scratch: super::worker::EarlyLandScratch::default(),
                        hoist_scratch: super::worker::HoistDrawSsboScratch::default(),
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
                        local_dropped_clears: Vec::with_capacity(16),
                        drop_worker: None,
                        drop_init_hook,
                        pending_async: worker_pending_async,
                        urgent_early_land: worker_urgent_early_land,
                        eager_land_armed: false,
                        last_vram_sample: None,
                        last_early_land_poll: None,
                        dirty_publish_pending: false,
                        dirty_publish_retire_seq: None,
                        dirty_publish_deferred_ops: 0,
                        draw_diag_tick: 0,
                        last_synced_batch_flushes: std::cell::Cell::new(0),
                        last_noted_timeline: std::cell::Cell::new(0),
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

    pub(super) fn send_clear(
        &mut self,
        target: ActiveSessionKey,
        clear_color: Maxwell3dClearColor,
        initial_rt_pixels: Option<Vec<u8>>,
        clear_rect: Option<Maxwell3dScissor>,
    ) -> Result<Vec<u8>, GpuExecError> {
        let (reply_tx, reply_rx) = mpsc::sync_channel(1);
        let send_res = self
            .ensure_worker_flushed()?
            .send(WorkerMsg::Clear(Box::new(super::worker::ClearMsg {
                target,
                clear_color,
                initial_rt_pixels,
                clear_rect,
                reply: reply_tx,
            })));
        if send_res.is_err() {
            self.last_vk_error = Some(String::from("vk_worker_disconnected"));
            return Err(GpuExecError::InvalidSurface("vk_worker_disconnected"));
        }
        self.finish_worker_reply(reply_rx.recv())
    }

    pub(super) fn shutdown_worker(&mut self) {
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
        self.partial_clean_watches.clear();
        self.cached_bindless_heap = None;
        self.clear_exact_pending.clear();
        self.learned_rt_extents.clear();
        self.learned_rt_unsafe.clear();
        self.learned_rt_epoch = self.learned_rt_epoch.wrapping_add(1);
        self.last_rt_zeta = None;
        self.rt_zeta_memo.clear();
        self.stage_tex_bank_memo[0].clear();
        self.stage_tex_bank_memo[1].clear();
        self.selected_zpass_counter = None;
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
}

impl Drop for ImageStage {
    fn drop(&mut self) {
        let tm_rem = self.local_tex_memo_hits & 255;
        if tm_rem != 0 {
            self.perf.tex_memo_hits.fetch_add(tm_rem, Ordering::Relaxed);
        }
        if self.local_resident_rt_hits != 0 {
            self.resident_rt_hits
                .fetch_add(self.local_resident_rt_hits, Ordering::Relaxed);
            self.local_resident_rt_hits = 0;
        }
        let draw_rem = self.local_img_dep_draws & 255;
        if draw_rem != 0 {
            self.perf
                .img_dep_draws
                .fetch_add(draw_rem, Ordering::Relaxed);
        }
        let cross_rem = self.local_img_dep_crossings & 255;
        if cross_rem != 0 {
            self.perf
                .img_dep_crossings
                .fetch_add(cross_rem, Ordering::Relaxed);
        }
        self.shutdown_worker();
    }
}
