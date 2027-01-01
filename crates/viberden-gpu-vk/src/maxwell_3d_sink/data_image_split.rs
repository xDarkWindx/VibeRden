//! Concurrent `DataStage || ImageStage` split pipeline (`docs/architecture.md` §5.4, M15 Stage 3).
//!
//! Splits a [`VkMaxwell3dSink`] (and its paired [`VkKeplerComputeSink`]) into two `Send` halves:
//! - [`SplitDataStage`] runs on `viberden-gpu-back`, owns `CbufReadCache`, `SsboContentCache`,
//!   `GeomBufferCache`, `ShaderBytecodeCache`, `ZPassReports`, `DirtySsboIndex` writes, and
//!   [`ImageWritesInFlight`] (Rule 2 invalidation).
//! - [`SplitImageStage`] runs on `viberden-gpu-image`, owns `TextureDecodeCache`,
//!   `DescriptorPoolCache`, `SurfaceMirror`, `CachedBindlessHeapState`, `ComputeImageContext`,
//!   and the `VulkanWorker` handle.
//!
//! Sequential mode (`VkMaxwell3dSink`) remains intact for `Exact`, `Verify`, and `--record-trace`.

use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU64, Ordering};
use std::sync::mpsc::{self, Receiver, SyncSender};
use std::sync::{Arc, Mutex, PoisonError};
use std::time::Duration;

use viberden_gpu_core::maxwell::list_indirect::{ListDrawWords, ListSlotTable, SLOT_WORDS};
use viberden_gpu_core::maxwell::pipeline_queue::BackStageProgress;
use viberden_gpu_core::maxwell::{
    GpuExecError, GpuMemoryBus, Maxwell2dBlitOp, Maxwell3dClearSnapshot, Maxwell3dDrawSnapshot,
    Maxwell3dSurfaceLayout, RENDER_REPORT_BYTES, RenderTest, maxwell3d_reg,
};
use viberden_gpu_core::{KeplerComputeDispatchSnapshot, Maxwell3dReportWrite};
use viberden_hw_spec::maxwell::MaxwellRtFormat;
use viberden_policy::GpuResidencyMode;
use viberden_shader::DeviceCaps as ShaderDeviceCaps;
use viberden_types::{ByteLen, ChannelHandle, GpuVAddr, WorkSeq};

use super::VkMaxwell3dSink;
use super::blit::SurfaceBlit;
use super::by_draw_state::ByDrawState;
use super::captures::CaptureTarget;
use super::clear::{
    clear_color_mask, clear_without_missing_aspects, slice_rt_for_clear_layer,
    slice_zeta_for_clear_layer,
};
use super::data_stage::{DataStage, ImageWorkSeqBudget, PreparedComputeData};
use super::exact_draw::{
    DataDrawEnv, PreparedDrawOutcome, PreparedExactDraw, PreparedResidentDraw,
};
use super::handles::VkMaxwell3dPresentHandle;
use super::image_stage::{ImageStage, RecycledComputeScratch, RecycledDrawScratch};
use super::image_writes::{SharedImageWrites, coalesce_pa_len_ranges, phys_mask_for_ranges};
use super::residency::{
    build_fermi2d_resident_key, build_rt_resident_key, is_scattered_rt, is_scattered_zeta,
};
use super::ssbos::SsboWritebackEntry;
use super::state::{validate_zeta_capabilities, validate_zeta_matches};
use super::surface_io::{
    decode_supported_zeta_format, is_full_target_rect, map_zeta_host_depth, resolve_clear_rect,
    rt_pixel_width_and_format,
};
use super::target_layers::DrawnLayers;
use super::texel_windows::written_images;
use super::undo_journal::UndoJournal;
use super::worker::{ActiveSessionKey, ResidentDrawInputs, WorkerMsg, ZPassMsg};
use super::written_ssbos::WrittenRange;
use crate::fermi_2d_sink::{
    compute_fermi2d_blit_regions, map_fermi2d_format_to_vk, validate_fermi2d_format_class_pair,
};
use crate::kepler_compute_sink::{
    ComputeDeviceLimits, ComputeImageContext, ComputeImageContextPerf, VkKeplerComputeSink,
};
use crate::maxwell_3d::{
    EarlyCopy, GraphicsBarrierKind, ListSnapshotSrc, Vk3dPerfAtomics, Vk3dPerfSnapshot,
};

/// Maps a Maxwell 3D barrier method word to a [`GraphicsBarrierKind`], returning `None` for
/// `TILED_CACHE_BARRIER` (a Tegra on-chip tile-cache flush that is a no-op in Vulkan).
#[inline]
pub(super) const fn classify_graphics_barrier(method: u16) -> Option<GraphicsBarrierKind> {
    match method {
        maxwell3d_reg::TILED_CACHE_BARRIER => None,
        maxwell3d_reg::FRAGMENT_BARRIER => Some(GraphicsBarrierKind::Fragment),
        _ => Some(GraphicsBarrierKind::WaitForIdle),
    }
}
use crate::maxwell_3d_state::{ListRestart, Maxwell3dSampleCount};
use crate::{ValidationReport, VkBackendError};

/// Shared read-only atomic capabilities written by `VulkanWorker` and polled by `SplitDataStage`.
#[derive(Clone)]
pub(super) struct DataImageCaps {
    pub(super) synced_device_caps: Arc<Mutex<Option<ShaderDeviceCaps>>>,
    pub(super) synced_compute_limits: Arc<Mutex<Option<ComputeDeviceLimits>>>,
    pub(super) device_local_bytes: Arc<AtomicU64>,
    pub(super) demote_supported: Arc<AtomicBool>,
    pub(super) dual_src_blend_supported: Arc<AtomicBool>,
    pub(super) storage_image_extended_formats_supported: Arc<AtomicBool>,
    pub(super) list_restart: Arc<AtomicU8>,
    pub(super) conditional_rendering_supported: Arc<AtomicBool>,
}

/// Prepared resident compute dispatch sent from [`SplitDataStage`] to [`SplitImageStage`].
pub(super) struct ImageComputeOp {
    pub(super) op_seq: u64,
    pub(super) prepared: PreparedComputeData,
    pub(super) snapshot: Option<Box<KeplerComputeDispatchSnapshot>>,
}

/// Reusable heap slot for [`ImageComputeOp`] + [`KeplerComputeDispatchSnapshot`] so resident
/// compute dispatches avoid allocating/freeing two `Box`es per dispatch.
#[derive(Default)]
pub(super) struct ImageComputeSlot {
    op: Option<ImageComputeOp>,
    recycled_snapshot: Option<Box<KeplerComputeDispatchSnapshot>>,
}

const MAX_RECYCLED_COMPUTE_SLOTS: usize = 256;
const MAX_RECYCLED_CLEAR_BOXES: usize = 256;

struct LinearSsboClearOp {
    op_seq: u64,
    target: ActiveSessionKey,
    content_id: u64,
    offset: u64,
    len: u64,
    data: u32,
    phys_ranges: Vec<(u64, u64)>,
    ssbo_updates: Vec<crate::maxwell_3d::ResidentSsboUpdate>,
    early_copies: Vec<EarlyCopy>,
}

struct SetGpuRenderConditionOp {
    op_seq: u64,
    cond_seq: u64,
    addr: GpuVAddr,
    pa: u64,
    test: RenderTest,
    ram_fallback: [u8; RENDER_REPORT_BYTES],
}

/// Opaque stream-ordered operation sent from [`SplitDataStage`] (`viberden-gpu-back`) to
/// [`SplitImageStage`] (`viberden-gpu-image`).
pub struct ImageOp(ImageOpInner);

impl std::fmt::Debug for ImageOp {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ImageOp")
            .field("op_seq", &self.op_seq())
            .field("kind", &self.kind_name())
            .finish()
    }
}

/// Reusable heap slot for [`PreparedResidentDraw`] and its returned [`RecycledDrawScratch`]
/// vectors so draws mutate in place without per-draw ~1 KiB stack copies or `RecycledDrawScratch`
/// moves across the return channel.
#[derive(Default)]
pub(super) struct ImageDrawSlot {
    pub(super) draw: PreparedResidentDraw,
    pub(super) scratch: RecycledDrawScratch,
}

const MAX_RECYCLED_DRAW_SLOTS: usize = 1024;

/// Small-buffer storage for inline constant-buffer page notifications so draws following
/// `<= 8` touched cbuf pages emit `InlineCbufWritten` with zero heap allocation.
enum InlineCbufPages {
    Inline { len: u8, pages: [u64; 8] },
    Spill(Vec<u64>),
}

impl InlineCbufPages {
    #[inline]
    fn as_slice(&self) -> &[u64] {
        match self {
            Self::Inline { len, pages } => pages.get(..usize::from(*len)).unwrap_or(&[]),
            Self::Spill(v) => v.as_slice(),
        }
    }
}

enum ImageOpInner {
    ResidentDraw(Box<ImageDrawSlot>),
    ExactDraw {
        op_seq: u64,
        cond_seq: u64,
        op: Box<PreparedExactDraw>,
    },
    ResidentClear {
        op_seq: u64,
        work_seqs: ImageWorkSeqBudget,
        cmd: Box<Maxwell3dClearSnapshot>,
    },
    LinearSsboClear(Box<LinearSsboClearOp>),
    ResidentCompute(Box<ImageComputeSlot>),
    Blit2d {
        op_seq: u64,
        work_seqs: ImageWorkSeqBudget,
        blit: Box<Maxwell2dBlitOp>,
        turing_gob_swap: bool,
    },
    Report {
        op_seq: u64,
        work_seq: WorkSeq,
        report: Maxwell3dReportWrite,
    },
    SelectZPass {
        op_seq: u64,
        counter: Option<ChannelHandle>,
    },
    ClearZPass {
        op_seq: u64,
        counter: ChannelHandle,
    },
    SetGpuRenderCondition(Box<SetGpuRenderConditionOp>),
    ResolveGpuCond {
        op_seq: u64,
        cond_seq: u64,
        reply: SyncSender<Option<bool>>,
    },
    Barrier {
        op_seq: u64,
        kind: GraphicsBarrierKind,
    },
    InlineCbufWritten {
        op_seq: u64,
        phys_pages: InlineCbufPages,
    },
    CpuMemorySync {
        op_seq: u64,
    },
    EndSubmit {
        op_seq: u64,
        eager_ssbo_written: bool,
    },
    WorkerPassThrough {
        op_seq: u64,
        msg: WorkerMsg,
    },
    ForgetLeftovers(Box<super::worker::ForgetLeftoversAsyncMsg>),
    SyncDeviceCaps {
        op_seq: u64,
        target: ActiveSessionKey,
        reply: SyncSender<Result<(ShaderDeviceCaps, Option<ComputeDeviceLimits>), GpuExecError>>,
    },
    ReadListSlots {
        op_seq: u64,
        slots: Vec<u32>,
        reply: SyncSender<Result<Vec<u32>, GpuExecError>>,
    },
}

impl ImageOp {
    /// Wraps an in-order `ForgetLeftoversAsync` message to be applied to `ImageStage::mirror`
    /// and forwarded to `VulkanWorker` after all earlier queued `ImageStage` operations.
    #[must_use]
    pub(super) fn forget_leftovers(msg: super::worker::ForgetLeftoversAsyncMsg) -> Self {
        Self(ImageOpInner::ForgetLeftovers(Box::new(msg)))
    }

    /// Returns the monotonic `DataStage` `op_seq` assigned to this operation.
    #[must_use]
    pub const fn op_seq(&self) -> u64 {
        match &self.0 {
            ImageOpInner::ResidentDraw(slot) => slot.draw.geom.op_seq,
            ImageOpInner::LinearSsboClear(b) => b.op_seq,
            ImageOpInner::SetGpuRenderCondition(b) => b.op_seq,
            ImageOpInner::ForgetLeftovers(_) => 0,
            ImageOpInner::ExactDraw { op_seq, .. }
            | ImageOpInner::ResidentClear { op_seq, .. }
            | ImageOpInner::Blit2d { op_seq, .. }
            | ImageOpInner::Report { op_seq, .. }
            | ImageOpInner::SelectZPass { op_seq, .. }
            | ImageOpInner::ClearZPass { op_seq, .. }
            | ImageOpInner::ResolveGpuCond { op_seq, .. }
            | ImageOpInner::Barrier { op_seq, .. }
            | ImageOpInner::InlineCbufWritten { op_seq, .. }
            | ImageOpInner::CpuMemorySync { op_seq }
            | ImageOpInner::EndSubmit { op_seq, .. }
            | ImageOpInner::WorkerPassThrough { op_seq, .. }
            | ImageOpInner::SyncDeviceCaps { op_seq, .. }
            | ImageOpInner::ReadListSlots { op_seq, .. } => *op_seq,
            ImageOpInner::ResidentCompute(slot) => match slot.op.as_ref() {
                Some(op) => op.op_seq,
                None => 0,
            },
        }
    }

    /// Returns `true` when executing this operation may read, write, or hand over a resident
    /// GPU surface on `ImageStage` (false for pure-SSBO compute dispatches, reports, ZPass,
    /// barriers, inline notifications, and metadata ops).
    #[must_use]
    pub fn may_touch_resident_surfaces(&self) -> bool {
        match &self.0 {
            ImageOpInner::ResidentDraw(_)
            | ImageOpInner::ExactDraw { .. }
            | ImageOpInner::ResidentClear { .. }
            | ImageOpInner::LinearSsboClear(_)
            | ImageOpInner::Blit2d { .. } => true,
            ImageOpInner::ResidentCompute(slot) => slot.op.as_ref().is_none_or(|op| {
                op.prepared.shader.as_ref().is_none_or(|(_, _, _, tr)| {
                    !tr.resources.storage_images.is_empty()
                        || !tr.resources.textures_2d.is_empty()
                        || tr.resources.bindless_heap_bindings != 0
                })
            }),
            ImageOpInner::Report { .. }
            | ImageOpInner::SelectZPass { .. }
            | ImageOpInner::ClearZPass { .. }
            | ImageOpInner::SetGpuRenderCondition(_)
            | ImageOpInner::ResolveGpuCond { .. }
            | ImageOpInner::Barrier { .. }
            | ImageOpInner::InlineCbufWritten { .. }
            | ImageOpInner::CpuMemorySync { .. }
            | ImageOpInner::EndSubmit { .. }
            | ImageOpInner::WorkerPassThrough { .. }
            | ImageOpInner::ForgetLeftovers(_)
            | ImageOpInner::SyncDeviceCaps { .. }
            | ImageOpInner::ReadListSlots { .. } => false,
        }
    }

    /// Returns `true` when executing this operation requires a [`GpuMemoryBus`] (and therefore
    /// `SubmitGate::run_image_commands()`). Lightweight metadata/pass-through ops return `false`.
    #[must_use]
    pub const fn needs_bus(&self) -> bool {
        matches!(
            &self.0,
            ImageOpInner::ResidentDraw(_)
                | ImageOpInner::ExactDraw { .. }
                | ImageOpInner::ResidentClear { .. }
                | ImageOpInner::ResidentCompute(_)
                | ImageOpInner::Blit2d { .. }
                | ImageOpInner::Report { .. }
                | ImageOpInner::SetGpuRenderCondition(_)
        )
    }

    const fn kind_name(&self) -> &'static str {
        match &self.0 {
            ImageOpInner::ResidentDraw(_) => "ResidentDraw",
            ImageOpInner::ExactDraw { .. } => "ExactDraw",
            ImageOpInner::ResidentClear { .. } => "ResidentClear",
            ImageOpInner::LinearSsboClear(_) => "LinearSsboClear",
            ImageOpInner::ResidentCompute(_) => "ResidentCompute",
            ImageOpInner::Blit2d { .. } => "Blit2d",
            ImageOpInner::Report { .. } => "Report",
            ImageOpInner::SelectZPass { .. } => "SelectZPass",
            ImageOpInner::ClearZPass { .. } => "ClearZPass",
            ImageOpInner::SetGpuRenderCondition(_) => "SetGpuRenderCondition",
            ImageOpInner::ResolveGpuCond { .. } => "ResolveGpuCond",
            ImageOpInner::Barrier { .. } => "Barrier",
            ImageOpInner::InlineCbufWritten { .. } => "InlineCbufWritten",
            ImageOpInner::CpuMemorySync { .. } => "CpuMemorySync",
            ImageOpInner::EndSubmit { .. } => "EndSubmit",
            ImageOpInner::WorkerPassThrough { .. } => "WorkerPassThrough",
            ImageOpInner::ForgetLeftovers(_) => "ForgetLeftovers",
            ImageOpInner::SyncDeviceCaps { .. } => "SyncDeviceCaps",
            ImageOpInner::ReadListSlots { .. } => "ReadListSlots",
        }
    }
}

/// Recycled scratch buffers returned non-blockingly from `ImageStage` back to `DataStage`.
#[expect(
    clippy::large_enum_variant,
    reason = "a box would allocate on the path of every draw"
)]
pub(super) enum ImageReturnItem {
    DrawSlot(Box<ImageDrawSlot>),
    ClearBox(Box<Maxwell3dClearSnapshot>),
    ComputeScratch {
        scratch: RecycledComputeScratch,
        compute_slot: Option<Box<ImageComputeSlot>>,
    },
}

/// Lock-free bbox + coalesced physical ranges of the active `TIC`/`TSC` descriptor pools
/// last bound on `DataStage`, so `DataGpuMemoryBus` drains `ImageStage` before overwriting
/// an active descriptor pool instead of poisoning `UndoJournal` and `CachedBindlessHeapState`.
#[derive(Debug)]
pub struct ActiveDescPools {
    min_pa: AtomicU64,
    max_pa: AtomicU64,
    ranges: Mutex<Vec<(u64, u64)>>,
}

impl Default for ActiveDescPools {
    fn default() -> Self {
        Self::new()
    }
}

impl ActiveDescPools {
    /// Creates an empty active descriptor-pool tracker.
    #[must_use]
    pub fn new() -> Self {
        Self {
            min_pa: AtomicU64::new(u64::MAX),
            max_pa: AtomicU64::new(0),
            ranges: Mutex::new(Vec::new()),
        }
    }

    /// Replaces the tracked sorted, disjoint `(pa, len)` physical ranges.
    pub fn update_ranges(&self, ranges: Vec<(u64, u64)>) {
        let mut min_pa = u64::MAX;
        let mut max_pa = 0_u64;
        for &(pa, len) in &ranges {
            if len > 0 {
                min_pa = min_pa.min(pa);
                max_pa = max_pa.max(pa.saturating_add(len));
            }
        }
        let mut g = self.ranges.lock().unwrap_or_else(PoisonError::into_inner);
        *g = ranges;
        self.min_pa.store(min_pa, Ordering::Release);
        self.max_pa.store(max_pa, Ordering::Release);
    }

    /// Returns `true` if any `(pa, len)` span overlaps the active descriptor pools.
    #[inline]
    #[must_use]
    pub fn overlaps_phys(&self, phys_ranges: &[(u64, u64)]) -> bool {
        let min_pa = self.min_pa.load(Ordering::Acquire);
        let max_pa = self.max_pa.load(Ordering::Acquire);
        if min_pa >= max_pa {
            return false;
        }
        let mut any_bbox = false;
        for &(pa, len) in phys_ranges {
            if len > 0 && pa < max_pa && pa.saturating_add(len) > min_pa {
                any_bbox = true;
                break;
            }
        }
        if !any_bbox {
            return false;
        }
        let g = self.ranges.lock().unwrap_or_else(PoisonError::into_inner);
        for &(pa, len) in phys_ranges {
            if len > 0
                && super::image_writes::sorted_ranges_overlap(&g, pa, pa.saturating_add(len))
            {
                return true;
            }
        }
        false
    }

    /// Returns `true` if any `(pa, len_usize)` span overlaps the active descriptor pools.
    #[inline]
    #[must_use]
    pub fn overlaps_phys_usize(&self, phys_ranges: &[(u64, usize)]) -> bool {
        let min_pa = self.min_pa.load(Ordering::Acquire);
        let max_pa = self.max_pa.load(Ordering::Acquire);
        if min_pa >= max_pa {
            return false;
        }
        let mut any_bbox = false;
        for &(pa, len) in phys_ranges {
            let l = len as u64;
            if l > 0 && pa < max_pa && pa.saturating_add(l) > min_pa {
                any_bbox = true;
                break;
            }
        }
        if !any_bbox {
            return false;
        }
        let g = self.ranges.lock().unwrap_or_else(PoisonError::into_inner);
        for &(pa, len) in phys_ranges {
            let l = len as u64;
            if l > 0 && super::image_writes::sorted_ranges_overlap(&g, pa, pa.saturating_add(l)) {
                return true;
            }
        }
        false
    }
}

/// Key memoizing the last draw's resolved target physical ranges (RTs + writable ZETA).
type DrawTargetPhysKey = (
    Option<u64>,
    Option<u64>,
    [(u64, u64); 8],
    Option<(u64, u64)>,
);

/// Key memoizing the last resolved active `TIC`/`TSC` descriptor pool pair on `DataStage`.
type ActiveDescPoolKey = (Option<u64>, Option<u64>, (u64, u32), (u64, u32));

/// Data-phase half of a split [`VkMaxwell3dSink`], executed on `viberden-gpu-back`.
pub struct SplitDataStage {
    pub(super) data: DataStage,
    compute_sink: VkKeplerComputeSink,
    caps: DataImageCaps,
    image_writes: Arc<SharedImageWrites>,
    active_desc_pools: Arc<ActiveDescPools>,
    last_desc_pool_key: Option<ActiveDescPoolKey>,
    undo_journal: Arc<UndoJournal>,
    images_op_progress: Arc<BackStageProgress>,
    ret_rx: Option<Receiver<Vec<ImageReturnItem>>>,
    #[expect(
        clippy::vec_box,
        reason = "the boxes go to the next stage and back as they are"
    )]
    draw_slot_pool: Vec<Box<ImageDrawSlot>>,
    #[expect(
        clippy::vec_box,
        reason = "the boxes go to the next stage and back as they are"
    )]
    compute_slot_pool: Vec<Box<ImageComputeSlot>>,
    #[expect(
        clippy::vec_box,
        reason = "the boxes go to the next stage and back as they are"
    )]
    clear_box_pool: Vec<Box<Maxwell3dClearSnapshot>>,
    scratch_img_write_ranges: Vec<(u64, u64)>,
    last_draw_ctx: Option<Arc<super::exact_draw::ValidatedDrawContext>>,
    last_draw_zeta_va_len: Option<(u64, u64)>,
    last_draw_map_epochs: (Option<u64>, Option<u64>),
    last_draw_target_key: Option<DrawTargetPhysKey>,
    last_draw_target_sig: u64,
    last_draw_target_phys: Vec<(u64, u64)>,
    last_draw_target_unknown: bool,
    last_inval_sig: u64,
    last_inval_cache_gen: (u64, u64, u64, u64),
    /// Cached device caps mirroring `self.caps` once `device_local_bytes` is published so every
    /// draw checks one `Relaxed` atomic load instead of 5 `Acquire` loads.
    cached_device_local_bytes: u64,
    cached_demote_supported: bool,
    cached_dual_src_blend_supported: bool,
    cached_ext_si_formats: bool,
    cached_host_list_restart: ListRestart,
    /// The page of the last report, with what the mappings were then, and where it is.
    last_report_page: Option<(u64, (Option<u64>, Option<u64>), u64)>,
    /// The page whose bytes were dropped last for a report, and what was kept by then.
    last_report_inval: (u64, (u64, u64, u64, u64)),
    pending_inline_pages: Vec<u64>,
    last_sent_op_seq: Arc<AtomicU64>,
    /// The counter that the image stage was last told to count samples in. It starts without one.
    selected_zpass: Option<ChannelHandle>,
    cached_compute_limits: Option<ComputeDeviceLimits>,
    turing_gob_swap: bool,
    residency_mode: GpuResidencyMode,
}

/// Image-phase half of a split [`VkMaxwell3dSink`], executed on `viberden-gpu-image`.
pub struct SplitImageStage {
    pub(super) image: ImageStage,
    compute_ctx: ComputeImageContext,
    /// Where the draws that follow count their samples.
    selected_zpass: Option<ChannelHandle>,
    undo_journal: Arc<UndoJournal>,
    images_op_progress: Arc<BackStageProgress>,
    ret_tx: Option<SyncSender<Vec<ImageReturnItem>>>,
    ret_batch: Vec<ImageReturnItem>,
}

impl std::fmt::Debug for SplitDataStage {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("SplitDataStage")
            .field("last_sent_op_seq", &self.last_sent_op_seq())
            .field("residency_mode", &self.residency_mode)
            .finish_non_exhaustive()
    }
}

impl std::fmt::Debug for SplitImageStage {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("SplitImageStage")
            .field("consumed_seq", &self.images_op_progress.consumed_seq())
            .finish_non_exhaustive()
    }
}

const _: fn() = || {
    fn assert_send<T: Send>() {}
    assert_send::<SplitDataStage>();
    assert_send::<SplitImageStage>();
    assert_send::<ImageOp>();
    assert_send::<ImageReturnItem>();
};

impl VkMaxwell3dSink {
    /// Splits this sink and its paired [`VkKeplerComputeSink`] into concurrent
    /// ([`SplitDataStage`], [`SplitImageStage`]) halves sharing `undo_journal` and
    /// `images_op_progress` (`docs/architecture.md` §5.4).
    ///
    /// Both halves inherit the sink's shared `DirtySurfaceIndex`, `DirtySsboIndex`,
    /// `Vk3dPerfAtomics`, `ListSlotTable`, and `VkMaxwell3dLandHandle`.
    #[must_use]
    pub fn split_into_data_image(
        self,
        compute_sink: VkKeplerComputeSink,
        undo_journal: Arc<UndoJournal>,
        images_op_progress: Arc<BackStageProgress>,
    ) -> (SplitDataStage, SplitImageStage) {
        let Self { data, image } = self;
        let caps = DataImageCaps {
            synced_device_caps: Arc::clone(&image.synced_device_caps),
            synced_compute_limits: Arc::clone(&image.synced_compute_limits),
            device_local_bytes: Arc::clone(&image.device_local_bytes),
            demote_supported: Arc::clone(&image.demote_supported),
            dual_src_blend_supported: Arc::clone(&image.dual_src_blend_supported),
            storage_image_extended_formats_supported: Arc::clone(
                &image.storage_image_extended_formats_supported,
            ),
            list_restart: Arc::clone(&image.list_restart),
            conditional_rendering_supported: Arc::clone(&image.conditional_rendering_supported),
        };
        let turing_gob_swap = image.config.turing_gob_swap;
        let residency_mode = image.config.residency_mode;
        let compute_ctx = compute_sink.create_image_context();
        let last_sent_op_seq = Arc::new(AtomicU64::new(0));
        let (ret_tx, ret_rx) = mpsc::sync_channel(128);
        image.cached_land_handle.attach_data_image_sync(
            Arc::clone(&undo_journal),
            Arc::clone(&images_op_progress),
            Arc::clone(&last_sent_op_seq),
        );
        let data_half = SplitDataStage {
            data,
            compute_sink,
            caps,
            image_writes: Arc::new(SharedImageWrites::new()),
            active_desc_pools: Arc::new(ActiveDescPools::new()),
            last_desc_pool_key: None,
            undo_journal: Arc::clone(&undo_journal),
            images_op_progress: Arc::clone(&images_op_progress),
            ret_rx: Some(ret_rx),
            draw_slot_pool: Vec::new(),
            compute_slot_pool: Vec::new(),
            clear_box_pool: Vec::new(),
            scratch_img_write_ranges: Vec::new(),
            last_draw_ctx: None,
            last_draw_zeta_va_len: None,
            last_draw_map_epochs: (None, None),
            last_draw_target_key: None,
            last_draw_target_sig: 0,
            last_draw_target_phys: Vec::new(),
            last_draw_target_unknown: false,
            last_inval_sig: 0,
            last_inval_cache_gen: (0, 0, 0, 0),
            cached_device_local_bytes: 0,
            cached_demote_supported: false,
            cached_dual_src_blend_supported: false,
            cached_ext_si_formats: false,
            cached_host_list_restart: ListRestart::from_bits(0),
            last_report_page: None,
            last_report_inval: (u64::MAX, (0, 0, 0, 0)),
            pending_inline_pages: Vec::new(),
            last_sent_op_seq,
            selected_zpass: None,
            cached_compute_limits: None,
            turing_gob_swap,
            residency_mode,
        };
        let image_half = SplitImageStage {
            image,
            compute_ctx,
            selected_zpass: None,
            undo_journal,
            images_op_progress,
            ret_tx: Some(ret_tx),
            ret_batch: Vec::with_capacity(32),
        };
        (data_half, image_half)
    }
}

impl SplitDataStage {
    /// Returns the shared [`UndoJournal`] used for Rule 3 pre-write recording.
    #[must_use]
    pub fn undo_journal(&self) -> &Arc<UndoJournal> {
        &self.undo_journal
    }

    /// Returns the shared [`ActiveDescPools`] tracker for draining `ImageStage` before
    /// overwriting active `TIC`/`TSC` descriptor pools.
    #[must_use]
    pub fn active_desc_pools(&self) -> &Arc<ActiveDescPools> {
        &self.active_desc_pools
    }

    fn note_active_desc_pools(
        &mut self,
        tic_pool: (u64, u32),
        tsc_pool: (u64, u32),
        bus: &dyn GpuMemoryBus,
    ) {
        let key: ActiveDescPoolKey = (
            bus.gmmu_mapping_generation(),
            bus.host_mapping_epoch(),
            tic_pool,
            tsc_pool,
        );
        if self.last_desc_pool_key == Some(key) {
            return;
        }
        let mut resolved = Vec::new();
        if tic_pool.0 != 0 {
            let tic_len = u64::from(
                tic_pool
                    .1
                    .saturating_add(1)
                    .min(viberden_shader::TEXTURE_POOL_SLOTS),
            )
            .saturating_mul(32);
            if let Ok(phys) = self.data.phys_range_cache.resolve_slice(
                GpuVAddr::new(tic_pool.0),
                ByteLen::new(tic_len),
                bus,
            ) {
                resolved.extend_from_slice(phys);
            }
        }
        if tsc_pool.0 != 0 {
            let tsc_len = u64::from(
                tsc_pool
                    .1
                    .saturating_add(1)
                    .min(viberden_shader::BINDLESS_HEAP_SAMPLER_COUNT),
            )
            .saturating_mul(32);
            if let Ok(phys) = self.data.phys_range_cache.resolve_slice(
                GpuVAddr::new(tsc_pool.0),
                ByteLen::new(tsc_len),
                bus,
            ) {
                resolved.extend_from_slice(phys);
            }
        }
        coalesce_pa_len_ranges(&mut resolved);
        self.active_desc_pools.update_ranges(resolved);
        self.last_desc_pool_key = Some(key);
    }

    /// Returns the shared `images_op_progress` tracker advanced by [`SplitImageStage`].
    #[must_use]
    pub fn images_op_progress(&self) -> &Arc<BackStageProgress> {
        &self.images_op_progress
    }

    /// Returns the shared [`SharedImageWrites`] tracker with lock-free bbox/bloom fast-reject.
    #[must_use]
    pub fn image_writes(&self) -> &Arc<SharedImageWrites> {
        &self.image_writes
    }

    /// Returns whether Turing/Ampere intra-GOB sector bit swap is active for CPU fallback ops.
    #[must_use]
    pub const fn turing_gob_swap(&self) -> bool {
        self.turing_gob_swap
    }

    /// Returns the highest `op_seq` actually queued to `ImageStage`.
    #[must_use]
    pub fn last_sent_op_seq(&self) -> u64 {
        self.last_sent_op_seq.load(Ordering::Acquire)
    }

    /// Returns the shared atomic tracking the highest `op_seq` actually queued to `ImageStage`.
    #[must_use]
    pub fn last_sent_op_seq_arc(&self) -> &Arc<AtomicU64> {
        &self.last_sent_op_seq
    }

    /// Records that `op_seq` has been sent (or is immediately about to be sent) to `ImageStage`.
    pub fn note_sent_op_seq(&self, op_seq: u64) {
        if op_seq != 0 {
            self.last_sent_op_seq.fetch_max(op_seq, Ordering::Release);
        }
    }

    /// Allocates the next strictly monotonic `op_seq` without advancing `last_sent_op_seq`.
    /// Callers must call [`Self::note_sent_op_seq`] when an `ImageStageMsg` carrying it is sent.
    pub fn allocate_op_seq(&mut self) -> u64 {
        self.data.next_op_seq()
    }

    /// Drains any recycled scratch buffers returned by [`SplitImageStage`] without blocking.
    pub fn drain_returned_scratch(&mut self) {
        let Some(rx) = self.ret_rx.as_ref() else {
            return;
        };
        while let Ok(batch) = rx.try_recv() {
            for item in batch {
                match item {
                    ImageReturnItem::DrawSlot(slot) => {
                        if self.draw_slot_pool.len() < MAX_RECYCLED_DRAW_SLOTS {
                            self.draw_slot_pool.push(slot);
                        }
                    }
                    ImageReturnItem::ClearBox(b) => {
                        if self.clear_box_pool.len() < MAX_RECYCLED_CLEAR_BOXES {
                            self.clear_box_pool.push(b);
                        }
                    }
                    ImageReturnItem::ComputeScratch {
                        mut scratch,
                        compute_slot,
                    } => {
                        self.data.recycle_compute_scratch(&mut scratch);
                        if let Some(slot) = compute_slot
                            && self.compute_slot_pool.len() < MAX_RECYCLED_COMPUTE_SLOTS
                        {
                            self.compute_slot_pool.push(slot);
                        }
                    }
                }
            }
        }
    }

    /// Rule 2: records physical ranges about to be written by `ImageStage` at `op_seq` and
    /// invalidates `DataStage` read caches on newly covered ranges.
    pub fn note_image_writes(&mut self, op_seq: u64, phys_ranges: &[(u64, u64)]) {
        self.note_image_writes_with_sig(op_seq, 0, phys_ranges, None);
    }

    /// Rule 2: like [`Self::note_image_writes`], supplying `bus` so overlapping SSBO windows can
    /// leave out only the touched 4 KiB pages instead of evicting the whole window.
    pub fn note_image_writes_with_bus(
        &mut self,
        op_seq: u64,
        phys_ranges: &[(u64, u64)],
        bus: &dyn GpuMemoryBus,
    ) {
        self.note_image_writes_with_sig(op_seq, 0, phys_ranges, Some(bus));
    }

    /// Rule 2 for what the Image stage brings back to guest memory by itself, because no window keeps
    /// it: these writes have no record among the dirty buffers and no target that tells of them.
    fn note_brought_back(
        &mut self,
        op_seq: u64,
        buffers: &[SsboWritebackEntry],
        captures: &[CaptureTarget],
        bus: &dyn GpuMemoryBus,
    ) {
        if buffers.is_empty() && captures.is_empty() {
            return;
        }
        let buffers = (buffers.iter())
            .map(|buffer| (buffer.guest_va, buffer.upload_logical.len() as u64))
            .filter(|&(_, len)| len > 0);
        let captures = (captures.iter())
            .filter(|target| !target.is_kept())
            .map(|target| (target.address, u64::from(target.size)));
        let mut phys_ranges = Vec::new();
        for (at, len) in buffers.chain(captures) {
            let len_b = ByteLen::new(len);
            if let Ok(phys) = self.data.phys_range_cache.resolve_slice(at, len_b, bus) {
                phys_ranges.extend_from_slice(phys);
            } else if let Ok(phys) = self
                .data
                .phys_range_cache
                .resolve_mapped_slice(at, len_b, bus)
            {
                phys_ranges.extend_from_slice(&phys);
            } else {
                self.image_writes.insert_unknown_tagged(
                    op_seq,
                    super::image_writes::UnknownWriteSrc::BroughtBack,
                );
            }
        }
        if !phys_ranges.is_empty() {
            self.note_image_writes_with_bus(op_seq, &phys_ranges, bus);
        }
    }

    #[inline]
    fn cache_insert_gens(&self) -> (u64, u64, u64, u64) {
        (
            self.data.cbuf_read_cache.phys_insert_gen(),
            self.data.ssbo_content_cache.phys_insert_gen(),
            self.data.geom_buffer_cache.phys_insert_gen(),
            self.data.shader_bytecode_cache.phys_insert_gen(),
        )
    }

    /// Like [`Self::note_image_writes`], using a non-zero target signature `sig` for O(1)
    /// coalescing of repeated consecutive draws to the exact same RT/ZETA.
    pub fn note_image_writes_with_sig(
        &mut self,
        op_seq: u64,
        sig: u64,
        phys_ranges: &[(u64, u64)],
        bus: Option<&dyn GpuMemoryBus>,
    ) {
        let consumed = self.images_op_progress.consumed_seq();
        let cur_gens = self.cache_insert_gens();
        let cache_unchanged =
            sig != 0 && self.last_inval_sig == sig && self.last_inval_cache_gen == cur_gens;
        let newly = self.image_writes.insert_with_sig_hint(
            op_seq,
            sig,
            phys_ranges,
            consumed,
            cache_unchanged,
        );
        if !newly.is_empty() {
            self.invalidate_caches_on(sig, &newly, bus);
            if sig != 0 {
                self.last_inval_sig = sig;
                self.last_inval_cache_gen = self.cache_insert_gens();
            }
        } else if sig != 0 {
            self.last_inval_sig = sig;
            self.last_inval_cache_gen = cur_gens;
        }
    }

    /// Drops what the Data stage keeps of `phys_ranges`.
    fn invalidate_caches_on(
        &mut self,
        sig: u64,
        phys_ranges: &[(u64, u64)],
        bus: Option<&dyn GpuMemoryBus>,
    ) {
        // Synthesize a non-zero signature for unkeyed callers (e.g. ZPass reports, compute storage
        // images, clears, blits) so repeated non-overlapping invalidations hit `inval_sig_cache`
        // in O(1) across `cbuf_read_cache`, `ssbo_content_cache`, and `geom_buffer_cache`.
        let eff_sig = if sig != 0 {
            sig
        } else if phys_ranges.len() <= 256 {
            let mut h: u64 = 0x517C_C1B7_2722_0A95;
            for &(pa, len) in phys_ranges {
                h = h
                    .rotate_left(5)
                    .wrapping_add(pa ^ len.rotate_left(23))
                    .wrapping_mul(0x9E37_79B9_7F4A_7C15);
            }
            h.max(1)
        } else {
            0
        };
        let meta = phys_mask_for_ranges(phys_ranges);
        let _ =
            (self.data.cbuf_read_cache).invalidate_phys_ranges_with_sig(eff_sig, phys_ranges, meta);
        let _ = (self.data.ssbo_content_cache).invalidate_phys_ranges_with_sig(
            eff_sig,
            phys_ranges,
            meta,
            bus,
        );
        let _ = (self.data.geom_buffer_cache).invalidate_phys_ranges_with_sig(
            eff_sig,
            phys_ranges,
            meta,
        );
        if (self.data.shader_bytecode_cache).invalidate_phys_ranges(phys_ranges, meta) {
            self.data.draw_shaders_cache.clear();
            self.data.draw_preambles = ByDrawState::default();
        }
    }

    /// Rule 2 fail-safe fallback when a writable destination physical range cannot be resolved
    /// ahead of time (e.g. an undecoded graphics/compute storage image TIC).
    pub fn note_unknown_image_write_tagged(
        &mut self,
        op_seq: u64,
        src: super::image_writes::UnknownWriteSrc,
    ) {
        self.image_writes.insert_unknown_tagged(op_seq, src);
    }

    /// Rule 2 fail-safe fallback when a writable destination physical range cannot be resolved
    /// ahead of time (e.g. an undecoded graphics/compute storage image TIC).
    pub fn note_unknown_image_write(&mut self, op_seq: u64) {
        self.image_writes
            .insert_unknown_tagged(op_seq, super::image_writes::UnknownWriteSrc::Other);
    }

    /// Returns a snapshot of cumulative 3D perf counters.
    #[must_use]
    pub fn perf_snapshot(&self) -> Vk3dPerfSnapshot {
        self.data.perf.snapshot()
    }

    /// Returns the shared SL-5 list slot table.
    #[must_use]
    pub fn list_slots(&self) -> Arc<ListSlotTable> {
        Arc::clone(&self.data.list_slots)
    }

    /// Returns `DataStage`'s mutable `VkKeplerComputeSink` (for front-half compute stats/QMD).
    pub fn compute_sink_mut(&mut self) -> &mut VkKeplerComputeSink {
        &mut self.compute_sink
    }

    /// Returns `DataStage`'s shared `VkKeplerComputeSink` ref.
    #[must_use]
    pub fn compute_sink(&self) -> &VkKeplerComputeSink {
        &self.compute_sink
    }

    #[must_use]
    pub fn cbuf_diag(&self) -> super::cbufs::CbufCacheDiag {
        self.data.cbuf_read_cache.diag()
    }

    #[must_use]
    pub fn overlay_targets(&self, count: usize) -> Vec<((u64, bool), u64)> {
        self.data.dirty_ssbos.top_overlay_targets(count)
    }

    #[must_use]
    pub fn early_land_blocked_in_flight_overlay(&self) -> u64 {
        self.data.dirty_ssbos.early_land_blocked_in_flight_overlay()
    }

    #[must_use]
    pub fn zpass_narrowed(&self) -> u64 {
        self.data.dirty_ssbos.zpass_narrowed()
    }

    #[must_use]
    pub fn zpass_narrow_counts(&self) -> (u64, u64, u64) {
        self.data.dirty_ssbos.zpass_narrow_counts()
    }

    #[must_use]
    pub fn last_vk_error(&self) -> Option<&str> {
        self.data.last_vk_error.as_deref()
    }

    #[must_use]
    pub fn ssbo_probed_bytes(&self) -> u64 {
        self.data.ssbo_probed_bytes
    }

    #[must_use]
    pub fn ssbo_alias_rejects(&self) -> u64 {
        self.data.ssbo_alias_rejects.load(Ordering::Relaxed)
    }

    #[must_use]
    pub fn zero_cbuf_bindings(&self) -> u64 {
        self.data.zero_cbuf_bindings.load(Ordering::Relaxed)
    }

    #[must_use]
    pub fn ssbo_bind_range_cap_hits(&self) -> u64 {
        self.data.ssbo_bind_range_cap_hits
    }

    #[must_use]
    pub fn ssbo_cap_logs(&self) -> &[String] {
        &self.data.ssbo_cap_logs
    }

    #[must_use]
    pub fn shader_watchdog_reports(&self) -> u64 {
        self.data.shader_watchdog_reports
    }

    #[must_use]
    pub fn shaders_ignoring_shading_rate(&self) -> u64 {
        self.data.shaders_ignoring_shading_rate
    }

    #[must_use]
    pub fn last_shader_watchdog(&self) -> Option<&str> {
        self.data.last_shader_watchdog.as_deref()
    }

    #[must_use]
    pub fn failed_shader_dump_errors(&self) -> u64 {
        self.data.failed_shader_dump_errors
    }

    #[must_use]
    pub fn last_failed_shader_dump_error(&self) -> Option<&str> {
        self.data.last_failed_shader_dump_error.as_deref()
    }

    #[cfg(test)]
    #[must_use]
    pub(super) fn dirty_ssbos(&self) -> &Arc<super::dirty_ssbo::DirtySsboIndex> {
        &self.data.dirty_ssbos
    }

    /// Pulls cached device caps into `DataStage` and `compute_sink` if `VulkanWorker` has
    /// published them (lock-free once synced).
    pub fn try_pull_cached_caps(&mut self) {
        if !self.data.device_caps_synced
            && let Some(caps) = *self
                .caps
                .synced_device_caps
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
        {
            self.data.apply_device_caps(caps);
        }
        if self.cached_compute_limits.is_none()
            && let Some(cl) = *self
                .caps
                .synced_compute_limits
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
        {
            self.cached_compute_limits = Some(cl);
        }
        if self.data.device_caps_synced {
            let cl = self.cached_compute_limits.unwrap_or_default();
            self.compute_sink
                .sync_caps_from_3d(self.data.translate_config.device_caps, cl);
        }
    }

    /// Applies device capabilities received from `ImageStage::SyncDeviceCaps`.
    pub(crate) fn apply_synced_caps(
        &mut self,
        caps: ShaderDeviceCaps,
        compute_limits: Option<ComputeDeviceLimits>,
    ) {
        self.data.apply_device_caps(caps);
        if let Some(cl) = compute_limits {
            self.cached_compute_limits = Some(cl);
        }
        self.compute_sink
            .sync_caps_from_3d(caps, self.cached_compute_limits.unwrap_or_default());
    }

    /// Records inline constant-buffer page writes in `DataStage` caches and accumulates unique
    /// touched physical pages to be flushed in a single coalesced [`ImageOp::InlineCbufWritten`]
    /// before the next draw, compute dispatch, clear, blit, or submit boundary.
    pub fn notify_inline_cbuf_writes(&mut self, writes: &[(u64, &[u8])]) -> Option<ImageOp> {
        if self.data.perf.timing_enabled() {
            self.data
                .perf
                .d2i_inline_writes
                .fetch_add(writes.len() as u64, Ordering::Relaxed);
        }
        self.data.cbuf_read_cache.on_inline_cbuf_writes(writes);
        self.data.ssbo_content_cache.on_inline_cbuf_writes(writes);
        self.data.geom_buffer_cache.on_inline_cbuf_writes(writes);
        let mut last_pg = u64::MAX;
        for &(pa, bytes) in writes {
            if bytes.is_empty() {
                continue;
            }
            let first = pa >> 12;
            let last = pa.saturating_add(bytes.len() as u64).saturating_sub(1) >> 12;
            for pg in first..=last {
                if pg != last_pg {
                    last_pg = pg;
                    if !self.pending_inline_pages.contains(&pg) {
                        self.pending_inline_pages.push(pg);
                    }
                }
            }
        }
        None
    }

    /// Drains any accumulated inline constant-buffer page writes into a single coalesced
    /// [`ImageOp::InlineCbufWritten`] to be emitted before the next `ImageStage` consumer op.
    pub fn take_pending_inline_cbuf_op(&mut self) -> Option<ImageOp> {
        if self.pending_inline_pages.is_empty() {
            return None;
        }
        let phys_pages = if self.pending_inline_pages.len() <= 8 {
            let mut pages = [0_u64; 8];
            let len = self.pending_inline_pages.len();
            if let Some(dst) = pages.get_mut(..len) {
                dst.copy_from_slice(&self.pending_inline_pages);
            }
            self.pending_inline_pages.clear();
            InlineCbufPages::Inline {
                len: len as u8,
                pages,
            }
        } else {
            InlineCbufPages::Spill(std::mem::take(&mut self.pending_inline_pages))
        };
        let op_seq = self.allocate_op_seq();
        Some(ImageOp(ImageOpInner::InlineCbufWritten {
            op_seq,
            phys_pages,
        }))
    }

    /// Prepares a `SelectZPass` op in stream order, or nothing while the counter stays the same:
    /// every draw names its counter, and one more op for each would double what crosses to the
    /// image stage.
    pub fn prepare_select_zpass(&mut self, counter: Option<ChannelHandle>) -> Option<ImageOp> {
        if std::mem::replace(&mut self.selected_zpass, counter) == counter {
            return None;
        }
        let op_seq = self.allocate_op_seq();
        Some(ImageOp(ImageOpInner::SelectZPass { op_seq, counter }))
    }

    /// Prepares a `ClearZPass` op in stream order.
    pub fn prepare_clear_zpass(&mut self, counter: ChannelHandle) -> ImageOp {
        let op_seq = self.allocate_op_seq();
        ImageOp(ImageOpInner::ClearZPass { op_seq, counter })
    }

    /// Prepares a `Barrier` op in stream order (`None` for no-op `TILED_CACHE_BARRIER`).
    pub fn prepare_barrier(&mut self, method: u16) -> Option<ImageOp> {
        let kind = classify_graphics_barrier(method)?;
        let op_seq = self.allocate_op_seq();
        Some(ImageOp(ImageOpInner::Barrier { op_seq, kind }))
    }

    /// Prepares a `ReadListSlots` op carrying a reply channel for synchronous SL-5 readback.
    pub fn prepare_read_list_slots(
        &mut self,
        slots: Vec<u32>,
        reply: SyncSender<Result<Vec<u32>, GpuExecError>>,
    ) -> ImageOp {
        let op_seq = self.allocate_op_seq();
        ImageOp(ImageOpInner::ReadListSlots {
            op_seq,
            slots,
            reply,
        })
    }

    /// Whether this split sink supports GPU-deferred `VK_EXT_conditional_rendering`.
    #[must_use]
    pub fn supports_gpu_render_condition(&self) -> bool {
        self.residency_mode == GpuResidencyMode::Resident
            && self
                .caps
                .conditional_rendering_supported
                .load(Ordering::Acquire)
    }

    /// Prepares a deferred GPU render condition op in stream order.
    pub fn prepare_set_gpu_render_condition(
        &mut self,
        cond_seq: u64,
        addr: GpuVAddr,
        pa: u64,
        test: RenderTest,
        ram_fallback: [u8; RENDER_REPORT_BYTES],
    ) -> ImageOp {
        let op_seq = self.allocate_op_seq();
        ImageOp(ImageOpInner::SetGpuRenderCondition(Box::new(
            SetGpuRenderConditionOp {
                op_seq,
                cond_seq,
                addr,
                pa,
                test,
                ram_fallback,
            },
        )))
    }

    /// Prepares a synchronous resolve op for a GPU-deferred render condition (used when a guest
    /// macro reads back `RENDER_ENABLE_MODE`).
    pub fn prepare_resolve_gpu_cond(
        &mut self,
        cond_seq: u64,
        reply: SyncSender<Option<bool>>,
    ) -> ImageOp {
        let op_seq = self.allocate_op_seq();
        ImageOp(ImageOpInner::ResolveGpuCond {
            op_seq,
            cond_seq,
            reply,
        })
    }

    /// Prepares a 3D draw on `DataStage` and registers its Rule 2 target physical ranges in
    /// [`ImageWritesInFlight`] before returning the [`ImageOp`] for `ImageStage`.
    #[expect(
        clippy::too_many_lines,
        reason = "one sequence of steps over the same state, in the order that they happen"
    )]
    pub fn prepare_draw(
        &mut self,
        cmd: &Maxwell3dDrawSnapshot,
        state_epoch: u64,
        cond_seq: u64,
        emit_op: &mut dyn FnMut(ImageOp) -> Result<(), GpuExecError>,
        drop_gate_around: &mut dyn FnMut(&mut dyn FnMut()),
        bus: &mut dyn GpuMemoryBus,
    ) -> Result<ImageOp, GpuExecError> {
        self.drain_returned_scratch();
        if let Some(inl) = self.take_pending_inline_cbuf_op() {
            emit_op(inl)?;
        }
        self.note_active_desc_pools(
            (cmd.tic_pool.address.get(), cmd.tic_pool.limit),
            (cmd.tsc_pool.address.get(), cmd.tsc_pool.limit),
            bus,
        );
        let t_data_ph = self.data.perf.start_timer();
        let cur_dev_local = self.caps.device_local_bytes.load(Ordering::Relaxed);
        if cur_dev_local != self.cached_device_local_bytes {
            let acquired_local = self.caps.device_local_bytes.load(Ordering::Acquire);
            self.cached_device_local_bytes = acquired_local;
            self.cached_demote_supported = self.caps.demote_supported.load(Ordering::Acquire);
            self.cached_dual_src_blend_supported =
                self.caps.dual_src_blend_supported.load(Ordering::Acquire);
            self.cached_ext_si_formats = self
                .caps
                .storage_image_extended_formats_supported
                .load(Ordering::Acquire);
            self.cached_host_list_restart =
                ListRestart::from_bits(self.caps.list_restart.load(Ordering::Acquire));
        }
        let synced_caps_ref = &self.caps.synced_device_caps;
        let synced_cl_ref = &self.caps.synced_compute_limits;
        let cached_cl = &mut self.cached_compute_limits;
        let device_local_bytes = self.cached_device_local_bytes;
        let demote_supported = self.cached_demote_supported;
        let dual_src_blend_supported = self.cached_dual_src_blend_supported;
        let ext_si_formats = self.cached_ext_si_formats;
        let host_list_restart = self.cached_host_list_restart;

        let emit_cell = std::cell::RefCell::new(emit_op);
        let gate_cell = std::cell::RefCell::new(drop_gate_around);
        let mut sync_caps_fn =
            |target: &ActiveSessionKey| -> Result<ShaderDeviceCaps, GpuExecError> {
                let (reply_tx, reply_rx) = mpsc::sync_channel(1);
                (emit_cell.borrow_mut())(ImageOp(ImageOpInner::SyncDeviceCaps {
                    op_seq: 0,
                    target: *target,
                    reply: reply_tx,
                }))?;
                let mut got = None;
                (gate_cell.borrow_mut())(&mut || {
                    got = Some(reply_rx.recv());
                });
                let (caps, cl) = got
                    .unwrap_or(Err(mpsc::RecvError))
                    .map_err(|_| GpuExecError::InvalidSurface("gpu_image_stage_disconnected"))??;
                if let Some(c) = cl {
                    *cached_cl = Some(c);
                }
                Ok(caps)
            };
        let mut read_list_slots_fn =
            |slots: &[u32], out_words: &mut [u32]| -> Result<(), GpuExecError> {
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
                (emit_cell.borrow_mut())(ImageOp(ImageOpInner::ReadListSlots {
                    op_seq: 0,
                    slots: slots.to_vec(),
                    reply: reply_tx,
                }))?;
                let mut got = None;
                (gate_cell.borrow_mut())(&mut || {
                    got = Some(reply_rx.recv());
                });
                let words = got
                    .unwrap_or(Err(mpsc::RecvError))
                    .map_err(|_| GpuExecError::InvalidSurface("gpu_image_stage_disconnected"))??;
                let (Some(out), Some(src)) = (out_words.get_mut(..need), words.get(..need)) else {
                    return Err(GpuExecError::InvalidSurface("list_slot_readback_short"));
                };
                out.copy_from_slice(src);
                Ok(())
            };
        let mut env = DataDrawEnv {
            device_local_bytes,
            demote_supported,
            dual_src_blend_supported,
            ext_si_formats,
            host_list_restart,
            synced_device_caps: synced_caps_ref,
            sync_caps: &mut sync_caps_fn,
            read_list_slots: &mut read_list_slots_fn,
        };
        let mut slot = self
            .draw_slot_pool
            .pop()
            .unwrap_or_else(|| Box::new(ImageDrawSlot::default()));
        self.data.prime_draw_scratch_from(&mut slot.scratch);
        let outcome = match self.data.prepare_draw_with_state_epoch(
            cmd,
            state_epoch,
            &mut env,
            &mut slot.draw,
            bus,
        ) {
            Ok(o) => o,
            Err(err) => {
                slot.draw.reset_after_image_draw();
                if self.draw_slot_pool.len() < MAX_RECYCLED_DRAW_SLOTS {
                    self.draw_slot_pool.push(slot);
                }
                return Err(err);
            }
        };
        if cached_cl.is_none()
            && self.cached_device_local_bytes != 0
            && let Some(cl) = *synced_cl_ref.lock().unwrap_or_else(PoisonError::into_inner)
        {
            *cached_cl = Some(cl);
        }

        match outcome {
            PreparedDrawOutcome::Resident => {
                slot.draw.cond_seq = cond_seq;
                let op = &slot.draw;
                let Some(ctx_arc) = op.ctx.as_ref() else {
                    slot.draw.reset_after_image_draw();
                    if self.draw_slot_pool.len() < MAX_RECYCLED_DRAW_SLOTS {
                        self.draw_slot_pool.push(slot);
                    }
                    return Err(GpuExecError::InvalidSurface("missing_prepared_resident_draw"));
                };
                let ctx = ctx_arc.as_ref();
                let op_seq = op.geom.op_seq;
                // Rule 2: O(1) `Arc::ptr_eq` fast path for consecutive draws targeting the same
                // `ValidatedDrawContext` and writable ZETA under unchanged mapping epochs.
                let need_ds_write = op.depth_state.write_enable || op.stencil_state.enable;
                let zeta_va_len = if need_ds_write {
                    op.cmd
                        .zeta
                        .map(|z| (z.range.gpu_va().get(), z.range.len().get()))
                } else {
                    None
                };
                let map_ep = bus.bus_epoch_snapshot(false);
                let (sig, unknown_target) = if map_ep.gmmu_raw.is_some()
                    && self.last_draw_map_epochs == (map_ep.gmmu_raw, map_ep.host_raw)
                    && self.last_draw_zeta_va_len == zeta_va_len
                    && self
                        .last_draw_ctx
                        .as_ref()
                        .is_some_and(|prev| Arc::ptr_eq(prev, ctx_arc))
                {
                    (self.last_draw_target_sig, self.last_draw_target_unknown)
                } else {
                    let mut rt_va_lens = [(0_u64, 0_u64); 8];
                    for (dst, rt_opt) in rt_va_lens.iter_mut().zip(ctx.rts.iter()) {
                        if let Some(rt) = rt_opt {
                            *dst = (rt.range.gpu_va().get(), rt.range.len().get());
                        }
                    }
                    let target_key: DrawTargetPhysKey = (
                        bus.gmmu_mapping_generation(),
                        bus.host_mapping_epoch(),
                        rt_va_lens,
                        zeta_va_len,
                    );
                    if self.last_draw_target_key == Some(target_key) {
                        self.last_draw_ctx = Some(Arc::clone(ctx_arc));
                        self.last_draw_zeta_va_len = zeta_va_len;
                        self.last_draw_map_epochs = (map_ep.gmmu_raw, map_ep.host_raw);
                        (self.last_draw_target_sig, self.last_draw_target_unknown)
                    } else {
                        let mut resolved = std::mem::take(&mut self.last_draw_target_phys);
                        resolved.clear();
                        let mut unknown = false;
                        for rt in ctx.rts.iter().flatten() {
                            if let Ok(phys) = self.data.phys_range_cache.resolve_slice(
                                rt.range.gpu_va(),
                                rt.range.len(),
                                bus,
                            ) {
                                resolved.extend_from_slice(phys);
                            } else {
                                unknown = true;
                            }
                        }
                        if let Some((z_va, z_len)) = zeta_va_len {
                            if let Ok(phys) = self.data.phys_range_cache.resolve_slice(
                                GpuVAddr::new(z_va),
                                ByteLen::new(z_len),
                                bus,
                            ) {
                                resolved.extend_from_slice(phys);
                            } else {
                                unknown = true;
                            }
                        }
                        coalesce_pa_len_ranges(&mut resolved);
                        self.last_draw_target_sig =
                            self.last_draw_target_sig.wrapping_add(1).max(1);
                        self.last_draw_target_key = Some(target_key);
                        self.last_draw_ctx = Some(Arc::clone(ctx_arc));
                        self.last_draw_zeta_va_len = zeta_va_len;
                        self.last_draw_map_epochs = (map_ep.gmmu_raw, map_ep.host_raw);
                        self.last_draw_target_phys = resolved;
                        self.last_draw_target_unknown = unknown;
                        (self.last_draw_target_sig, unknown)
                    }
                };
                if unknown_target {
                    self.image_writes.insert_unknown_tagged(
                        op_seq,
                        super::image_writes::UnknownWriteSrc::DrawTarget,
                    );
                }
                // Check if any graphics shader binds a writable storage image.
                let has_writable_si = match op.inputs.as_ref() {
                    Some(ResidentDrawInputs::Cached { payload, .. }) => payload.has_writable_si,
                    Some(ResidentDrawInputs::Owned(owned)) => {
                        let (_, vs_tr, _, _) = &owned.vs;
                        let (_, fs_tr, _, _) = &owned.fs;
                        let opt_stages = &owned.opt_stages;
                        vs_tr.resources.storage_images.iter().any(|si| si.writable)
                            || fs_tr.resources.storage_images.iter().any(|si| si.writable)
                            || opt_stages.as_ref().is_some_and(|o| {
                                o.tcs.as_ref().is_some_and(|(_, t, _)| {
                                    t.resources.storage_images.iter().any(|si| si.writable)
                                }) || o.tes.as_ref().is_some_and(|(_, t, _)| {
                                    t.resources.storage_images.iter().any(|si| si.writable)
                                }) || o.gs.as_ref().is_some_and(|(_, t, _)| {
                                    t.resources.storage_images.iter().any(|si| si.writable)
                                })
                            })
                    }
                    None => false,
                };
                if has_writable_si {
                    let mut si_phys = std::mem::take(&mut self.scratch_img_write_ranges);
                    si_phys.clear();
                    let resolved = match op.inputs.as_ref() {
                        Some(ResidentDrawInputs::Owned(owned)) => {
                            super::storage_images::resolve_graphics_written_storage_images_phys(
                                &owned.vs.1.resources.storage_images,
                                &owned.fs.1.resources.storage_images,
                                owned.opt_stages.as_ref(),
                                cmd,
                                ext_si_formats,
                                &mut self.data.phys_range_cache,
                                bus,
                                &mut si_phys,
                            )
                        }
                        Some(ResidentDrawInputs::Cached { payload, .. }) => {
                            super::storage_images::resolve_graphics_written_storage_images_phys(
                                &payload.vs_tr.resources.storage_images,
                                &payload.fs_tr.resources.storage_images,
                                None,
                                cmd,
                                ext_si_formats,
                                &mut self.data.phys_range_cache,
                                bus,
                                &mut si_phys,
                            )
                        }
                        None => true,
                    };
                    if resolved {
                        if !si_phys.is_empty() {
                            self.note_image_writes_with_bus(op_seq, &si_phys, bus);
                        }
                    } else {
                        self.image_writes.insert_unknown_tagged(
                            op_seq,
                            super::image_writes::UnknownWriteSrc::DrawStorageImg,
                        );
                    }
                    self.scratch_img_write_ranges = si_phys;
                }
                if !self.last_draw_target_phys.is_empty() {
                    let phys = std::mem::take(&mut self.last_draw_target_phys);
                    self.note_image_writes_with_sig(op_seq, sig, &phys, Some(bus));
                    self.last_draw_target_phys = phys;
                }
                let buffers = &op.fetched_ssbos.writebacks;
                self.note_brought_back(op_seq, buffers, &op.xfb_targets, bus);
                Vk3dPerfAtomics::add_ns_opt(&self.data.perf.data_phase_ns, t_data_ph);
                Ok(ImageOp(ImageOpInner::ResidentDraw(slot)))
            }
            PreparedDrawOutcome::Exact(op) => {
                slot.draw.reset_after_image_draw();
                if self.draw_slot_pool.len() < MAX_RECYCLED_DRAW_SLOTS {
                    self.draw_slot_pool.push(slot);
                }
                let op_seq = self.allocate_op_seq();
                self.image_writes.insert_unknown_tagged(
                    op_seq,
                    super::image_writes::UnknownWriteSrc::ExactDraw,
                );
                Vk3dPerfAtomics::add_ns_opt(&self.data.perf.data_phase_ns, t_data_ph);
                Ok(ImageOp(ImageOpInner::ExactDraw {
                    op_seq,
                    cond_seq,
                    op,
                }))
            }
        }
    }

    /// Prepares a Maxwell 3D `CLEAR_SURFACE` on `DataStage` and records target physical ranges
    /// in [`ImageWritesInFlight`] (Rule 2). Routes full-rect 4-bpp linear clears overlapping
    /// cached SSBO windows directly to `vkCmdFillBuffer` when no dirty surface or in-flight
    /// image write aliases the range.
    pub fn prepare_clear(
        &mut self,
        cmd: &Maxwell3dClearSnapshot,
        bus: &mut dyn GpuMemoryBus,
    ) -> Result<Option<ImageOp>, GpuExecError> {
        self.data.caches_used_since_sync = true;
        let t_data_ph = self.data.perf.start_timer();
        let req_mask = clear_color_mask(cmd);
        if req_mask == 0 && !cmd.clear_z && !cmd.clear_s {
            Vk3dPerfAtomics::add_ns_opt(&self.data.perf.data_phase_ns, t_data_ph);
            return Ok(None);
        }
        if let Some(op) = self.try_prepare_linear_ssbo_clear(cmd, req_mask, bus)? {
            Vk3dPerfAtomics::add_ns_opt(&self.data.perf.data_phase_ns, t_data_ph);
            return Ok(Some(op));
        }
        let op_seq = self.allocate_op_seq();
        let work_seqs = self.data.alloc_image_work_seqs();
        let mut ranges = std::mem::take(&mut self.scratch_img_write_ranges);
        ranges.clear();
        if req_mask != 0
            && let Some(rt) = cmd.rt
        {
            if let Ok(phys) =
                self.data
                    .phys_range_cache
                    .resolve_slice(rt.range.gpu_va(), rt.range.len(), bus)
            {
                ranges.extend_from_slice(phys);
            } else {
                self.image_writes
                    .insert_unknown_tagged(op_seq, super::image_writes::UnknownWriteSrc::Clear);
            }
        }
        if (cmd.clear_z || cmd.clear_s)
            && let Some(z) = cmd.zeta
        {
            if let Ok(phys) =
                self.data
                    .phys_range_cache
                    .resolve_slice(z.range.gpu_va(), z.range.len(), bus)
            {
                ranges.extend_from_slice(phys);
            } else {
                self.image_writes
                    .insert_unknown_tagged(op_seq, super::image_writes::UnknownWriteSrc::Clear);
            }
        }
        if !ranges.is_empty() {
            self.note_image_writes_with_bus(op_seq, &ranges, bus);
        }
        self.scratch_img_write_ranges = ranges;
        let cmd_box = match self.clear_box_pool.pop() {
            Some(mut b) => {
                *b = cmd.clone();
                b
            }
            None => Box::new(cmd.clone()),
        };
        Vk3dPerfAtomics::add_ns_opt(&self.data.perf.data_phase_ns, t_data_ph);
        Ok(Some(ImageOp(ImageOpInner::ResidentClear {
            op_seq,
            work_seqs,
            cmd: cmd_box,
        })))
    }

    /// Attempts to route a full-rect 4-bpp linear clear overlapping `SsboContentCache` directly
    /// to `vkCmdFillBuffer` on `DataStage`, avoiding fake resident-surface creation, SSBO
    /// invalidation, and Rule 2 stalls when no dirty surface or in-flight image write aliases it.
    fn try_prepare_linear_ssbo_clear(
        &mut self,
        cmd: &Maxwell3dClearSnapshot,
        req_mask: u8,
        bus: &mut dyn GpuMemoryBus,
    ) -> Result<Option<ImageOp>, GpuExecError> {
        if !self.data.linear_clear_fill_enabled
            || !self.data.device_caps_synced
            || req_mask == 0
            || cmd.clear_z
            || cmd.clear_s
        {
            return Ok(None);
        }
        let Some(rt) = cmd.rt else {
            return Ok(None);
        };
        if rt.layout != Maxwell3dSurfaceLayout::Linear {
            return Ok(None);
        }
        let Ok((pixel_width, raw_fmt)) = rt_pixel_width_and_format(&rt) else {
            return Ok(None);
        };
        let fmt = raw_fmt.effective_with_framebuffer_srgb(cmd.framebuffer_srgb);
        let physical_mask = fmt.physical_channel_mask();
        let effective_mask = req_mask & physical_mask;
        if effective_mask == 0 || effective_mask != physical_mask {
            return Ok(None);
        }
        let Some(rect) = resolve_clear_rect(
            cmd.scissor,
            cmd.window_origin,
            cmd.surface_clip,
            pixel_width,
            rt.height,
        ) else {
            return Ok(None);
        };
        if !is_full_target_rect(rect, pixel_width, rt.height) {
            return Ok(None);
        }
        let va = rt.address.get();
        let footprint = u64::from(rt.width).saturating_mul(u64::from(rt.height));
        if u64::from(rt.width) != u64::from(pixel_width).saturating_mul(4)
            || !(4..=viberden_shader::MAX_SSBO_BIND_RANGE).contains(&footprint)
            || (footprint & 3) != 0
            || (va & 3) != 0
        {
            return Ok(None);
        }
        let Ok(fill_word) = super::clear::pack_linear_4bpp_clear_word(fmt, cmd) else {
            return Ok(None);
        };
        if !self.data.ssbo_content_cache.overlaps_any_va(va, footprint) {
            return Ok(None);
        }
        let Ok(phys_ranges) =
            self.data
                .phys_range_cache
                .resolve(rt.address, ByteLen::new(footprint), bus)
        else {
            return Ok(None);
        };
        if phys_ranges.is_empty()
            || self.data.dirty_surfaces.overlaps(&phys_ranges)
            || self
                .image_writes
                .overlaps_after(&phys_ranges, self.images_op_progress.consumed_seq())
        {
            return Ok(None);
        }
        let align = u64::from(
            self.data
                .translate_config
                .device_caps
                .effective_ssbo_offset_align()
                .max(4),
        );
        let align_mask = align.saturating_sub(1);
        let aligned_base = va & !align_mask;
        let sub_off = va & align_mask;
        let needed = sub_off.saturating_add(footprint);
        if needed > viberden_shader::MAX_SSBO_BIND_RANGE {
            return Ok(None);
        }
        self.data.ssbo_content_cache.sync_landed_ssbos(bus);
        let probed = self.data.ssbo_content_cache.get_or_probe_for_access(
            aligned_base,
            super::ssbo_cache::BindingReach::exactly(needed),
            align,
            true,
            Some(&self.data.dirty_surfaces),
            Some(&self.data.perf),
            bus,
        );
        let (bytes, _) = match probed {
            Ok(v) => v,
            Err(GpuExecError::UnmappedGpuVa { .. }) => return Ok(None),
            Err(err) => return Err(err),
        };
        let needed_usize = usize::try_from(needed).unwrap_or(usize::MAX);
        if bytes.content_id == 0 || bytes.len() < needed_usize {
            return Ok(None);
        }
        let entry_base = aligned_base.saturating_sub(bytes.offset as u64);
        let rel_off = va.saturating_sub(entry_base);
        if (rel_off & 3) != 0 {
            return Ok(None);
        }
        let content_id = bytes.content_id;
        self.data
            .ssbo_content_cache
            .flush_pending_cpu_overlays_for(entry_base, content_id);
        let op_seq = self.allocate_op_seq();
        let mut early_copies = Vec::new();
        self.data.register_written_ssbos(
            &[WrittenRange {
                entry_base,
                content_id,
                start: rel_off,
                end: rel_off.saturating_add(footprint),
                write_bounded: true,
            }],
            &mut early_copies,
            op_seq,
            bus,
        )?;
        if early_copies.iter().any(EarlyCopy::has_bytes) {
            self.data
                .eager_ssbo_written_in_submit
                .store(true, Ordering::Release);
        }
        let ssbo_updates = self.data.ssbo_content_cache.take_pending_updates();
        self.data
            .perf
            .linear_clear_fill_ok
            .fetch_add(1, Ordering::Relaxed);
        let target =
            ActiveSessionKey::single(pixel_width, rt.height, fmt, None, Maxwell3dSampleCount::S1);
        Ok(Some(ImageOp(ImageOpInner::LinearSsboClear(Box::new(
            LinearSsboClearOp {
                op_seq,
                target,
                content_id,
                offset: rel_off,
                len: footprint,
                data: fill_word,
                phys_ranges: phys_ranges.to_vec(),
                ssbo_updates,
                early_copies,
            },
        )))))
    }

    /// Prepares a resident compute dispatch on `DataStage` and registers any writable storage
    /// image ranges in [`ImageWritesInFlight`] (Rule 2 fail-safe `insert_unknown` when TICs
    /// aren't pre-decoded).
    pub fn prepare_compute(
        &mut self,
        snapshot: &KeplerComputeDispatchSnapshot,
        emit_op: &mut dyn FnMut(ImageOp) -> Result<(), GpuExecError>,
        drop_gate_around: &mut dyn FnMut(&mut dyn FnMut()),
        bus: &mut dyn GpuMemoryBus,
    ) -> Result<ImageOp, GpuExecError> {
        self.drain_returned_scratch();
        if let Some(inl) = self.take_pending_inline_cbuf_op() {
            emit_op(inl)?;
        }
        self.note_active_desc_pools(
            (
                snapshot.tex_header_pool.address.get(),
                snapshot.tex_header_pool.limit,
            ),
            (
                snapshot.tex_sampler_pool.address.get(),
                snapshot.tex_sampler_pool.limit,
            ),
            bus,
        );
        let t_data_ph = self.data.perf.start_timer();
        self.data.caches_used_since_sync = true;
        self.try_pull_cached_caps();
        if !self.data.device_caps_synced {
            let target = self.data.compute_dummy_target;
            let (reply_tx, reply_rx) = mpsc::sync_channel(1);
            emit_op(ImageOp(ImageOpInner::SyncDeviceCaps {
                op_seq: 0,
                target,
                reply: reply_tx,
            }))?;
            let mut got = None;
            drop_gate_around(&mut || {
                got = Some(reply_rx.recv());
            });
            let (caps, cl) = got
                .unwrap_or(Err(mpsc::RecvError))
                .map_err(|_| GpuExecError::InvalidSurface("gpu_image_stage_disconnected"))??;
            self.apply_synced_caps(caps, cl);
        }
        let prepared =
            self.data
                .prepare_resident_compute_data(snapshot, &mut self.compute_sink, bus)?;
        let op_seq = prepared.op_seq;
        if prepared
            .shader
            .as_ref()
            .is_some_and(|sh| sh.3.resources.storage_images.iter().any(|si| si.writable))
        {
            self.note_written_images(&prepared, snapshot, bus);
        }
        self.note_brought_back(op_seq, &prepared.fetched_ssbos.writebacks, &[], bus);
        let mut slot = self
            .compute_slot_pool
            .pop()
            .unwrap_or_else(|| Box::new(ImageComputeSlot::default()));
        let snap_box = match slot.recycled_snapshot.take() {
            Some(mut b) => {
                *b = *snapshot;
                b
            }
            None => Box::new(*snapshot),
        };
        slot.op = Some(ImageComputeOp {
            op_seq,
            prepared,
            snapshot: Some(snap_box),
        });
        Vk3dPerfAtomics::add_ns_opt(&self.data.perf.data_phase_ns, t_data_ph);
        Ok(ImageOp(ImageOpInner::ResidentCompute(slot)))
    }

    /// Enters the images that a dispatch writes, for whoever reads that memory on this stage before
    /// `ImageStage` gets there. The ones in buffers are in the list of written buffers.
    fn note_written_images(
        &mut self,
        prepared: &PreparedComputeData,
        snapshot: &KeplerComputeDispatchSnapshot,
        bus: &mut dyn GpuMemoryBus,
    ) {
        let Some(ref shader) = prepared.shader else {
            return;
        };
        let op_seq = prepared.op_seq;
        let written = written_images(
            &shader.3.resources.storage_images,
            &prepared.in_buffers,
            &prepared.cbufs,
            snapshot,
            self.compute_sink.compute_limits(),
            bus,
        );
        let Some(written) = written else {
            self.image_writes
                .insert_unknown_tagged(op_seq, super::image_writes::UnknownWriteSrc::ComputeImg);
            return;
        };
        let mut ranges = std::mem::take(&mut self.scratch_img_write_ranges);
        ranges.clear();
        for image in written {
            let cache = &mut self.data.phys_range_cache;
            if let Ok(memory) = cache.resolve_slice(image.gpu_va(), image.len(), bus) {
                ranges.extend_from_slice(memory);
            } else {
                self.image_writes.insert_unknown_tagged(
                    op_seq,
                    super::image_writes::UnknownWriteSrc::ComputeImg,
                );
            }
        }
        if !ranges.is_empty() {
            self.note_image_writes_with_bus(op_seq, &ranges, bus);
        }
        self.scratch_img_write_ranges = ranges;
    }

    /// See [`viberden_gpu_core::maxwell::Maxwell3dDrawSink::offer_constants`].
    pub fn offer_constants(
        &mut self,
        ahead: &mut Option<Box<viberden_gpu_core::maxwell::ConstantsAhead>>,
    ) {
        std::mem::swap(&mut self.data.constants, ahead);
    }

    /// Prepares a Fermi 2D blit op and records destination physical ranges in
    /// [`ImageWritesInFlight`] (Rule 2).
    pub fn prepare_blit_2d(
        &mut self,
        blit: &Maxwell2dBlitOp,
        turing_gob_swap: bool,
        bus: &mut dyn GpuMemoryBus,
    ) -> Result<ImageOp, GpuExecError> {
        self.data.caches_used_since_sync = true;
        let t_data_ph = self.data.perf.start_timer();
        let op_seq = self.allocate_op_seq();
        let work_seqs = self.data.alloc_image_work_seqs();
        let mut ranges = std::mem::take(&mut self.scratch_img_write_ranges);
        ranges.clear();
        if let Ok((dst_vk_format, dst_bpp)) = map_fermi2d_format_to_vk(blit.dst.format) {
            if let Ok((dst_key, _)) = build_fermi2d_resident_key(
                &blit.dst,
                dst_vk_format,
                dst_bpp,
                &mut self.data.phys_range_cache,
                bus,
            ) {
                ranges.extend_from_slice(&dst_key.phys_ranges);
            } else {
                self.image_writes
                    .insert_unknown_tagged(op_seq, super::image_writes::UnknownWriteSrc::Blit2d);
            }
        } else {
            self.image_writes
                .insert_unknown_tagged(op_seq, super::image_writes::UnknownWriteSrc::Blit2d);
        }
        if !ranges.is_empty() {
            self.note_image_writes_with_bus(op_seq, &ranges, bus);
        }
        self.scratch_img_write_ranges = ranges;
        Vk3dPerfAtomics::add_ns_opt(&self.data.perf.data_phase_ns, t_data_ph);
        Ok(ImageOp(ImageOpInner::Blit2d {
            op_seq,
            work_seqs,
            blit: Box::new(blit.clone()),
            turing_gob_swap,
        }))
    }

    /// Sends a report to `ImageStage`, which registers it. It may stand on a page that nothing else
    /// tells of until then, so reads and writes of its bytes wait for it (Rule 2).
    pub fn prepare_zpass_report(
        &mut self,
        report: &Maxwell3dReportWrite,
        bus: &mut dyn GpuMemoryBus,
    ) -> ImageOp {
        self.data.caches_used_since_sync = true;
        let t_data_ph = self.data.perf.start_timer();
        let op_seq = self.allocate_op_seq();
        let work_seq = self.data.next_work_seq();
        let addr = report.addr.get();
        let len = u64::from(report.byte_len);
        let offset = addr & 0xFFF;
        if offset.saturating_add(len) <= 0x1000
            && let Some(frame) = self.report_page(addr & !0xFFF, bus)
        {
            let images_seq = self.images_op_progress.consumed_seq();
            let is_known_value = matches!(
                report.value,
                viberden_gpu_core::Maxwell3dReportValue::Known(_)
            );
            self.image_writes.insert_report_with_kind(
                op_seq,
                frame.saturating_add(offset),
                len,
                is_known_value,
                images_seq,
            );
            // Whatever is kept of the page is read again, once: what comes to be kept later waits.
            let kept = self.cache_insert_gens();
            if self.last_report_inval != (frame, kept) {
                self.last_report_inval = (frame, kept);
                self.invalidate_caches_on(0, &[(frame, 0x1000)], Some(bus));
            }
        } else if let Ok(phys) =
            (self.data.phys_range_cache).resolve(report.addr, ByteLen::new(len), bus)
        {
            self.note_image_writes_with_bus(op_seq, &phys, bus);
        } else {
            self.image_writes
                .insert_unknown_tagged(op_seq, super::image_writes::UnknownWriteSrc::Report);
        }
        Vk3dPerfAtomics::add_ns_opt(&self.data.perf.data_phase_ns, t_data_ph);
        ImageOp(ImageOpInner::Report {
            op_seq,
            work_seq,
            report: *report,
        })
    }

    /// Where the page `page_va` of reports is. Many of them follow one another on it.
    fn report_page(&mut self, page_va: u64, bus: &dyn GpuMemoryBus) -> Option<u64> {
        let epochs = bus.bus_epoch_snapshot(false);
        let mapped = (epochs.gmmu_raw, epochs.host_raw);
        if let Some((va, at, frame)) = self.last_report_page
            && va == page_va
            && at == mapped
            && mapped.0.is_some()
            && mapped.1.is_some()
        {
            return Some(frame);
        }
        let page = (self.data.phys_range_cache)
            .resolve_slice(GpuVAddr::new(page_va), ByteLen::new(0x1000), bus)
            .ok()?;
        let &[(frame, 0x1000)] = page else {
            return None;
        };
        self.last_report_page = Some((page_va, mapped, frame));
        Some(frame)
    }

    /// Prepares an indirect-list snapshot op (`SnapshotListWordsAsync` or inline words).
    pub fn prepare_snapshot_list_words(
        &mut self,
        slot: u32,
        gpu_va: GpuVAddr,
        count: u8,
        draw_words: Option<ListDrawWords>,
        bus: &mut dyn GpuMemoryBus,
    ) -> Result<ImageOp, GpuExecError> {
        self.data.caches_used_since_sync = true;
        if count == 0 || u32::from(count) > viberden_gpu_core::maxwell::list_indirect::SLOT_WORDS {
            return Err(GpuExecError::InvalidSurface("invalid_list_slot_word_count"));
        }
        let byte_len = u64::from(count).saturating_mul(4);
        if self.residency_mode != GpuResidencyMode::Exact {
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
                self.data
                    .list_slots
                    .snapshots_gpu
                    .fetch_add(1, Ordering::Relaxed);
                let op_seq = self.allocate_op_seq();
                return Ok(ImageOp(ImageOpInner::WorkerPassThrough {
                    op_seq,
                    msg: WorkerMsg::SnapshotListWordsAsync(Box::new(
                        super::worker::SnapshotListWordsAsyncMsg {
                            target: self.data.compute_dummy_target,
                            slot,
                            src: ListSnapshotSrc::ResidentSsbo { content_id, offset },
                            count,
                            draw_words,
                            ssbo_updates,
                        },
                    )),
                }));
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
        self.data
            .list_slots
            .snapshots_cpu
            .fetch_add(1, Ordering::Relaxed);
        let op_seq = self.allocate_op_seq();
        Ok(ImageOp(ImageOpInner::WorkerPassThrough {
            op_seq,
            msg: WorkerMsg::SnapshotListWordsAsync(Box::new(
                super::worker::SnapshotListWordsAsyncMsg {
                    target: self.data.compute_dummy_target,
                    slot,
                    src: ListSnapshotSrc::InlineWords(words),
                    count,
                    draw_words,
                    ssbo_updates: Vec::new(),
                },
            )),
        }))
    }

    /// Prepares an indirect-list landing op (`LandListWordsAsync` or synchronous fallback).
    #[expect(
        clippy::too_many_arguments,
        reason = "separate parts of the state that the caller has split already"
    )]
    pub fn prepare_land_list_words(
        &mut self,
        dst_va: GpuVAddr,
        slot: u32,
        first_word: u8,
        count: u8,
        emit_op: &mut dyn FnMut(ImageOp) -> Result<(), GpuExecError>,
        drop_gate_around: &mut dyn FnMut(&mut dyn FnMut()),
        bus: &mut dyn GpuMemoryBus,
    ) -> Result<Option<ImageOp>, GpuExecError> {
        self.data.caches_used_since_sync = true;
        if count == 0 || u32::from(first_word).saturating_add(u32::from(count)) > SLOT_WORDS {
            return Err(GpuExecError::InvalidSurface("invalid_list_slot_word_index"));
        }
        let byte_len = u64::from(count).saturating_mul(4);
        if self.residency_mode != GpuResidencyMode::Exact {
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
                super::ssbo_cache::BindingReach::exactly(req_len),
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
                let op_seq = self.allocate_op_seq();
                self.data.register_written_ssbos(
                    &[WrittenRange {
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
                if early_copies.iter().any(EarlyCopy::has_bytes) {
                    self.data
                        .eager_ssbo_written_in_submit
                        .store(true, Ordering::Release);
                }
                let ssbo_updates = self.data.ssbo_content_cache.take_pending_updates();
                self.data
                    .list_slots
                    .owed_words_landed
                    .fetch_add(u64::from(count), Ordering::Relaxed);
                return Ok(Some(ImageOp(ImageOpInner::WorkerPassThrough {
                    op_seq,
                    msg: WorkerMsg::LandListWordsAsync(Box::new(
                        super::worker::LandListWordsAsyncMsg {
                            target: self.data.compute_dummy_target,
                            slot,
                            first_word,
                            count,
                            dst_content_id: bytes.content_id,
                            dst_offset,
                            ssbo_updates,
                            early_copies,
                        },
                    )),
                })));
            }
        }
        let (reply_tx, reply_rx) = mpsc::sync_channel(1);
        emit_op(ImageOp(ImageOpInner::ReadListSlots {
            op_seq: 0,
            slots: vec![slot],
            reply: reply_tx,
        }))?;
        let mut got = None;
        drop_gate_around(&mut || {
            got = Some(reply_rx.recv());
        });
        let raw = got
            .unwrap_or(Err(mpsc::RecvError))
            .map_err(|_| GpuExecError::InvalidSurface("gpu_image_stage_disconnected"))??;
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
        Ok(None)
    }

    /// Handles a mid-submit `CpuMemorySync` on `DataStage` caches and returns the matching
    /// [`ImageOp`] so `ImageStage` advances its `descriptor_pool_cache` boundary in order.
    pub fn on_cpu_memory_sync(&mut self) -> Option<ImageOp> {
        if !self.data.caches_used_since_sync {
            return None;
        }
        self.data.caches_used_since_sync = false;
        let next_seq = self.data.submit_seq.wrapping_add(1).max(1);
        self.data.submit_seq = next_seq;
        self.data.ssbo_content_cache.on_submit_boundary();
        self.data.cbuf_read_cache.on_submit_boundary();
        self.data.geom_buffer_cache.on_submit_boundary();
        let op_seq = self.allocate_op_seq();
        Some(ImageOp(ImageOpInner::CpuMemorySync { op_seq }))
    }

    /// Handles a real GPFIFO submit boundary on `DataStage` and returns [`ImageOp::EndSubmit`]
    /// to be forwarded to `ImageStage` without blocking `DataStage`.
    pub fn on_end_submit(&mut self) -> ImageOp {
        self.data.caches_used_since_sync = false;
        let next_seq = self.data.submit_seq.wrapping_add(1).max(1);
        self.data.submit_seq = next_seq;
        self.data.dirty_ssbos.on_submit_boundary(next_seq);
        self.data.ssbo_content_cache.on_submit_boundary();
        self.data.cbuf_read_cache.on_submit_boundary();
        self.data.geom_buffer_cache.on_submit_boundary();
        let eager_ssbo_written = self
            .data
            .eager_ssbo_written_in_submit
            .swap(false, Ordering::AcqRel);
        let op_seq = self.allocate_op_seq();
        ImageOp(ImageOpInner::EndSubmit {
            op_seq,
            eager_ssbo_written,
        })
    }
}

impl SplitImageStage {
    /// Advances `images_op_progress` and lazily prunes `undo_journal` up to `op_seq` when non-zero.
    #[inline]
    pub fn commit_progress(&self, op_seq: u64) {
        if op_seq != 0 {
            self.images_op_progress.advance_to(op_seq);
            self.undo_journal.prune_up_to_lazy(op_seq);
        }
    }

    #[inline]
    fn push_return_item(&mut self, item: ImageReturnItem) {
        if self.ret_tx.is_none() {
            return;
        }
        self.ret_batch.push(item);
        if self.ret_batch.len() >= 16 {
            self.flush_return_batch();
        }
    }

    /// Has the Vulkan device made while the session starts, if it has a window.
    pub fn make_device_ahead(&mut self) {
        self.image.make_device_ahead();
    }

    /// Flushes any pending async CPU surface copies (`CopyForCpu`) to the Vulkan worker before
    /// waking guest CPU threads via syncpoints, semaphores, or reports.
    #[inline]
    pub fn flush_cpu_copies_if_pending(&mut self) -> Result<(), GpuExecError> {
        if !self.image.has_drawn_for_cpu() {
            return Ok(());
        }
        self.image.ask_for_cpu_copies()?;
        self.image.flush_pending_async_msgs_only()
    }

    /// Flushes any buffered recycled draw/compute scratch back to `SplitDataStage` in one batch.
    #[inline]
    pub fn flush_return_batch(&mut self) {
        if self.ret_batch.is_empty() {
            return;
        }
        if let Some(ref tx) = self.ret_tx {
            let batch = std::mem::replace(&mut self.ret_batch, Vec::with_capacity(32));
            let _ = tx.try_send(batch);
        } else {
            self.ret_batch.clear();
        }
    }

    /// Executes a metadata / pass-through [`ImageOp`] (`!op.needs_bus()`) on `viberden-gpu-image`
    /// without acquiring `SubmitGate::run_image_commands()` or opening a [`GpuMemoryBus`].
    pub fn execute_op_no_bus(&mut self, op: ImageOp) -> Result<(), GpuExecError> {
        let op_seq = op.op_seq();
        let res = self.execute_op_no_bus_deferred_progress(op);
        self.commit_progress(op_seq);
        res
    }

    /// Like [`Self::execute_op_no_bus`], deferring `images_op_progress` advancement and
    /// `undo_journal` pruning so the caller can commit once per batch.
    pub fn execute_op_no_bus_deferred_progress(&mut self, op: ImageOp) -> Result<(), GpuExecError> {
        let t_img_ph = self.image.perf.start_timer();
        let res = match op.0 {
            ImageOpInner::LinearSsboClear(b) => {
                let LinearSsboClearOp {
                    target,
                    content_id,
                    offset,
                    len,
                    data,
                    phys_ranges,
                    ssbo_updates,
                    early_copies,
                    ..
                } = *b;
                self.exec_linear_ssbo_clear(
                    target,
                    content_id,
                    offset,
                    len,
                    data,
                    phys_ranges,
                    ssbo_updates,
                    early_copies,
                )
            }
            ImageOpInner::SelectZPass { counter, .. } => {
                self.selected_zpass = counter;
                self.image.send_zpass_selection(counter)
            }
            ImageOpInner::ClearZPass { counter, .. } => self.image.send_async_zpass_clear(counter),
            ImageOpInner::ResolveGpuCond {
                cond_seq, reply, ..
            } => {
                let res = (|| {
                    let (rtx, rrx) = mpsc::sync_channel(1);
                    let send_res = self
                        .image
                        .ensure_worker_flushed()?
                        .send(WorkerMsg::ZPass(ZPassMsg::ResolveCond(Box::new((
                            cond_seq, rtx,
                        )))));
                    if send_res.is_err() {
                        self.image.last_vk_error = Some(String::from("vk_worker_disconnected"));
                        return Err(GpuExecError::InvalidSurface("vk_worker_disconnected"));
                    }
                    self.image.finish_worker_reply(rrx.recv())
                })();
                match res {
                    Ok(paints) => {
                        let _ = reply.send(Some(paints));
                        Ok(())
                    }
                    Err(err) => {
                        let _ = reply.send(None);
                        Err(err)
                    }
                }
            }
            ImageOpInner::Barrier { kind, .. } => {
                if self.image.config.residency_mode != GpuResidencyMode::Exact
                    && self.image.worker.is_some()
                {
                    self.image
                        .send_async_worker_msg(WorkerMsg::GraphicsBarrier(kind))
                } else {
                    Ok(())
                }
            }
            ImageOpInner::InlineCbufWritten { phys_pages, .. } => {
                for &pg in phys_pages.as_slice() {
                    let pa = pg << 12;
                    self.image
                        .image_inline_page_epochs
                        .record_writes(&[(pa, &[0u8; 1])]);
                }
                Ok(())
            }
            ImageOpInner::CpuMemorySync { .. } => {
                let next_seq = self.image.submit_seq.wrapping_add(1).max(1);
                self.image.submit_seq = next_seq;
                self.image.descriptor_pool_cache.on_submit_boundary();
                Ok(())
            }
            ImageOpInner::EndSubmit {
                op_seq,
                eager_ssbo_written,
            } => {
                self.flush_return_batch();
                self.undo_journal.prune_up_to(op_seq);
                let next_seq = self.image.submit_seq.wrapping_add(1).max(1);
                self.image.submit_seq = next_seq;
                self.image.descriptor_pool_cache.on_submit_boundary();
                if eager_ssbo_written {
                    self.image
                        .send_async_worker_msg(WorkerMsg::EndSubmitEagerLand)?;
                }
                self.image.ask_for_cpu_copies()?;
                self.image.flush_pending_async_msgs_only()
            }
            ImageOpInner::WorkerPassThrough { msg, .. } => self.image.send_async_worker_msg(msg),
            ImageOpInner::ForgetLeftovers(b) => {
                self.image.apply_in_order_mirror_forget(&b.expected);
                self.image
                    .send_async_worker_msg(WorkerMsg::ForgetLeftoversAsync(b))
            }
            ImageOpInner::SyncDeviceCaps { target, reply, .. } => {
                let res = self.image.sync_image_caps(&target).and_then(|_| {
                    let caps = self
                        .image
                        .synced_device_caps
                        .lock()
                        .unwrap_or_else(PoisonError::into_inner)
                        .ok_or(GpuExecError::InvalidSurface("device_caps_missing"))?;
                    let cl = *self
                        .image
                        .synced_compute_limits
                        .lock()
                        .unwrap_or_else(PoisonError::into_inner);
                    Ok((caps, cl))
                });
                let _ = reply.send(res);
                Ok(())
            }
            ImageOpInner::ReadListSlots { slots, reply, .. } => {
                let res = (|| {
                    let (reply_tx, reply_rx) = mpsc::sync_channel(1);
                    let send_res = self.image.ensure_worker_flushed()?.send(
                        WorkerMsg::ReadListSlots(Box::new(super::worker::ReadListSlotsMsg {
                            slots,
                            reply: reply_tx,
                        })),
                    );
                    if send_res.is_err() {
                        self.image.last_vk_error = Some(String::from("vk_worker_disconnected"));
                        return Err(GpuExecError::InvalidSurface("vk_worker_disconnected"));
                    }
                    self.image.finish_worker_reply(reply_rx.recv())
                })();
                let _ = reply.send(res);
                Ok(())
            }
            ImageOpInner::ResidentDraw(_)
            | ImageOpInner::ExactDraw { .. }
            | ImageOpInner::ResidentClear { .. }
            | ImageOpInner::ResidentCompute(_)
            | ImageOpInner::Blit2d { .. }
            | ImageOpInner::Report { .. }
            | ImageOpInner::SetGpuRenderCondition(_) => {
                Err(GpuExecError::InvalidSurface("image_op_requires_bus"))
            }
        };
        Vk3dPerfAtomics::add_ns_opt(&self.image.perf.image_phase_ns, t_img_ph);
        res
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "dispatches prepared split-mode linear SSBO clear to VulkanWorker"
    )]
    fn exec_linear_ssbo_clear(
        &mut self,
        target: ActiveSessionKey,
        content_id: u64,
        offset: u64,
        len: u64,
        data: u32,
        phys_ranges: Vec<(u64, u64)>,
        ssbo_updates: Vec<crate::maxwell_3d::ResidentSsboUpdate>,
        early_copies: Vec<EarlyCopy>,
    ) -> Result<(), GpuExecError> {
        self.image.sync_mirror_forgets();
        let mut discard_surfaces = Vec::new();
        for snap in self.image.mirror.list().iter() {
            if crate::resident_surfaces::ranges_overlap(&snap.key.phys_ranges, &phys_ranges) {
                self.image.clear_only_surface_ids.remove(&snap.image_id);
                self.image.validated_clean_surfaces.remove(&snap.image_id);
                if !discard_surfaces.contains(&snap.image_id) {
                    discard_surfaces.push(snap.image_id);
                }
            }
        }
        let optimistic_sync = if !discard_surfaces.is_empty()
            && self.image.cached_mirror_epoch != 0
            && self.image.mirror_epoch.load(Ordering::Acquire) == self.image.cached_mirror_epoch
        {
            let (expected_surface_count, expected_dirty_count) = self
                .image
                .apply_optimistic_surface_updates(Vec::new(), &discard_surfaces, false);
            let old_land = self.image.listed.land;
            self.image.land_epoch.fetch_add(1, Ordering::Release);
            self.image.listed.land = self.image.listed.land.wrapping_add(1);
            if self.image.last_pre_land_land_epoch == old_land && old_land != 0 {
                self.image.last_pre_land_land_epoch = self.image.listed.land;
            } else {
                self.image.last_pre_land_land_epoch = 0;
                self.image.pre_land_under_budget = false;
                self.image.pre_land_clean_keys.clear();
            }
            Some(super::worker::OptimisticSurfaceSync {
                pre_mark_seq: 0,
                expected_surface_count,
                expected_dirty_count,
            })
        } else {
            if !discard_surfaces.is_empty() {
                self.image.cached_mirror_epoch = 0;
            }
            None
        };
        self.image.check_async_error()?;
        self.image
            .send_async_worker_msg(WorkerMsg::FillResidentSsbo(Box::new(
                super::worker::FillResidentSsboMsg {
                    target,
                    content_id,
                    offset,
                    len,
                    data,
                    ssbo_updates,
                    early_copies,
                    discard_surfaces,
                    optimistic_sync,
                },
            )))?;
        self.image.resident_write_seq = self.image.resident_write_seq.wrapping_add(1);
        if self.image.ssbo_filled_ranges.len() >= 64 {
            self.image.ssbo_filled_ranges.clear();
        }
        self.image.ssbo_filled_ranges.extend_from_slice(&phys_ranges);
        if let Some(ref mut heap) = self.image.cached_bindless_heap {
            heap.mark_crop_dirty_for_ranges(&phys_ranges);
        }
        Ok(())
    }

    /// Tells the compute context what the device can do. The data stage finds that out by itself
    /// when draws came before the first dispatch, and then sends nothing that would say so here.
    fn learn_compute_caps(&mut self) {
        if self.compute_ctx.knows_caps() {
            return;
        }
        let caps = *(self.image.synced_device_caps.lock()).unwrap_or_else(PoisonError::into_inner);
        let limits =
            *(self.image.synced_compute_limits.lock()).unwrap_or_else(PoisonError::into_inner);
        if let (Some(caps), Some(limits)) = (caps, limits) {
            self.compute_ctx.sync_caps(caps, limits);
        }
    }

    /// Executes a single [`ImageOp`] on `viberden-gpu-image`, returning recycled scratch buffers
    /// non-blockingly and advancing `images_op_progress` + pruning `undo_journal`.
    pub fn execute_op(
        &mut self,
        op: ImageOp,
        bus: &mut dyn GpuMemoryBus,
    ) -> Result<(), GpuExecError> {
        let op_seq = op.op_seq();
        let res = self.execute_op_deferred_progress(op, bus);
        self.commit_progress(op_seq);
        res
    }

    /// Like [`Self::execute_op`], deferring `images_op_progress` advancement and `undo_journal`
    /// pruning so the caller can commit once per batch.
    #[expect(
        clippy::too_many_lines,
        reason = "dispatches every ImageOp variant on the ImageStage thread with uniform progress advancement"
    )]
    pub fn execute_op_deferred_progress(
        &mut self,
        op: ImageOp,
        bus: &mut dyn GpuMemoryBus,
    ) -> Result<(), GpuExecError> {
        let _traced =
            viberden_frame_trace::labelled(viberden_frame_trace::Kind::Op, op.kind_name());
        let op_seq = op.op_seq();
        let _img_op_guard =
            (op_seq != 0).then(|| super::dirty_ssbo::ImageOpSeqGuard::enter(op_seq));
        let t_img_ph = self.image.perf.start_timer();
        let res = match op.0 {
            ImageOpInner::ResidentDraw(mut slot) => {
                if slot.draw.ctx.is_none() {
                    Vk3dPerfAtomics::add_ns_opt(&self.image.perf.image_phase_ns, t_img_ph);
                    return Ok(());
                }
                self.image.step_rdc_capture();
                // It may have been taken back meanwhile, or the worker may be a new one.
                self.image.send_zpass_selection(self.selected_zpass)?;
                let res = self
                    .image
                    .resident_draw(&mut slot.draw, &mut slot.scratch, bus);
                slot.draw.reset_after_image_draw();
                self.push_return_item(ImageReturnItem::DrawSlot(slot));
                res
            }
            ImageOpInner::ExactDraw { cond_seq, op, .. } => {
                if cond_seq != 0 {
                    let (reply_tx, reply_rx) = mpsc::sync_channel(1);
                    let msg = WorkerMsg::ZPass(ZPassMsg::ResolveCond(Box::new((cond_seq, reply_tx))));
                    if self.image.ensure_worker_flushed()?.send(msg).is_err() {
                        self.image.last_vk_error = Some(String::from("vk_worker_disconnected"));
                        return Err(GpuExecError::InvalidSurface("vk_worker_disconnected"));
                    }
                    if !self.image.finish_worker_reply(reply_rx.recv())? {
                        return Ok(());
                    }
                }
                self.image.step_rdc_capture();
                // It may have been taken back meanwhile, or the worker may be a new one.
                self.image.send_zpass_selection(self.selected_zpass)?;
                if self.image.config.residency_mode != GpuResidencyMode::Exact {
                    self.image.cached_land_handle.land_all_dirty_surfaces(bus)?;
                }
                self.image.run_exact_draw(*op, bus)
            }
            ImageOpInner::ResidentClear { work_seqs, cmd, .. } => {
                let res = self.exec_resident_clear(&cmd, work_seqs, bus);
                self.push_return_item(ImageReturnItem::ClearBox(cmd));
                res
            }
            ImageOpInner::ResidentCompute(mut slot) => {
                self.learn_compute_caps();
                let Some(comp) = slot.op.as_mut() else {
                    return Ok(());
                };
                let Some(snap) = comp.snapshot.take() else {
                    slot.op = None;
                    return Ok(());
                };
                let mut recycled = RecycledComputeScratch::default();
                let res = self.image.finish_resident_compute_images(
                    &mut comp.prepared,
                    &snap,
                    &mut self.compute_ctx,
                    &mut recycled,
                    bus,
                );
                slot.recycled_snapshot = Some(snap);
                slot.op = None;
                self.push_return_item(ImageReturnItem::ComputeScratch {
                    scratch: recycled,
                    compute_slot: Some(slot),
                });
                res.map(|_| ())
            }
            ImageOpInner::Blit2d {
                work_seqs,
                blit,
                turing_gob_swap,
                ..
            } => self.exec_blit_2d(&blit, turing_gob_swap, work_seqs, bus),
            ImageOpInner::Report {
                op_seq,
                work_seq,
                report,
            } => {
                if self.image.has_drawn_for_cpu() {
                    self.image.ask_for_cpu_copies()?;
                    self.image.flush_pending_async_msgs_only()?;
                }
                self.image.write_report(&report, work_seq, op_seq, bus)
            }
            ImageOpInner::LinearSsboClear(b) => {
                let LinearSsboClearOp {
                    target,
                    content_id,
                    offset,
                    len,
                    data,
                    phys_ranges,
                    ssbo_updates,
                    early_copies,
                    ..
                } = *b;
                self.exec_linear_ssbo_clear(
                    target,
                    content_id,
                    offset,
                    len,
                    data,
                    phys_ranges,
                    ssbo_updates,
                    early_copies,
                )
            }
            ImageOpInner::SelectZPass { counter, .. } => {
                self.selected_zpass = counter;
                self.image.send_zpass_selection(counter)
            }
            ImageOpInner::ClearZPass { counter, .. } => self.image.send_async_zpass_clear(counter),
            ImageOpInner::SetGpuRenderCondition(b) => self.image.set_gpu_render_condition(
                b.cond_seq,
                b.addr,
                b.pa,
                b.test,
                b.ram_fallback,
                bus,
            ),
            ImageOpInner::ResolveGpuCond {
                cond_seq, reply, ..
            } => {
                let res = (|| {
                    let (rtx, rrx) = mpsc::sync_channel(1);
                    let send_res = self
                        .image
                        .ensure_worker_flushed()?
                        .send(WorkerMsg::ZPass(ZPassMsg::ResolveCond(Box::new((
                            cond_seq, rtx,
                        )))));
                    if send_res.is_err() {
                        self.image.last_vk_error = Some(String::from("vk_worker_disconnected"));
                        return Err(GpuExecError::InvalidSurface("vk_worker_disconnected"));
                    }
                    self.image.finish_worker_reply(rrx.recv())
                })();
                match res {
                    Ok(paints) => {
                        let _ = reply.send(Some(paints));
                        Ok(())
                    }
                    Err(err) => {
                        let _ = reply.send(None);
                        Err(err)
                    }
                }
            }
            ImageOpInner::Barrier { kind, .. } => {
                if self.image.config.residency_mode != GpuResidencyMode::Exact
                    && self.image.worker.is_some()
                {
                    self.image
                        .send_async_worker_msg(WorkerMsg::GraphicsBarrier(kind))
                } else {
                    Ok(())
                }
            }
            ImageOpInner::InlineCbufWritten { phys_pages, .. } => {
                for &pg in phys_pages.as_slice() {
                    let pa = pg << 12;
                    self.image
                        .image_inline_page_epochs
                        .record_writes(&[(pa, &[0u8; 1])]);
                }
                Ok(())
            }
            ImageOpInner::CpuMemorySync { .. } => {
                let next_seq = self.image.submit_seq.wrapping_add(1).max(1);
                self.image.submit_seq = next_seq;
                self.image.descriptor_pool_cache.on_submit_boundary();
                Ok(())
            }
            ImageOpInner::EndSubmit {
                op_seq,
                eager_ssbo_written,
            } => {
                self.flush_return_batch();
                self.undo_journal.prune_up_to(op_seq);
                let next_seq = self.image.submit_seq.wrapping_add(1).max(1);
                self.image.submit_seq = next_seq;
                self.image.descriptor_pool_cache.on_submit_boundary();
                if eager_ssbo_written {
                    self.image
                        .send_async_worker_msg(WorkerMsg::EndSubmitEagerLand)?;
                }
                self.image.ask_for_cpu_copies()?;
                self.image.flush_pending_async_msgs_only()
            }
            ImageOpInner::WorkerPassThrough { msg, .. } => self.image.send_async_worker_msg(msg),
            ImageOpInner::ForgetLeftovers(b) => {
                self.image.apply_in_order_mirror_forget(&b.expected);
                self.image
                    .send_async_worker_msg(WorkerMsg::ForgetLeftoversAsync(b))
            }
            ImageOpInner::SyncDeviceCaps { target, reply, .. } => {
                let res = self.image.sync_image_caps(&target).and_then(|_| {
                    let caps = self
                        .image
                        .synced_device_caps
                        .lock()
                        .unwrap_or_else(PoisonError::into_inner)
                        .ok_or(GpuExecError::InvalidSurface("device_caps_missing"))?;
                    let cl = *self
                        .image
                        .synced_compute_limits
                        .lock()
                        .unwrap_or_else(PoisonError::into_inner);
                    Ok((caps, cl))
                });
                let _ = reply.send(res);
                Ok(())
            }
            ImageOpInner::ReadListSlots { slots, reply, .. } => {
                let res = (|| {
                    let (reply_tx, reply_rx) = mpsc::sync_channel(1);
                    let send_res = self.image.ensure_worker_flushed()?.send(
                        WorkerMsg::ReadListSlots(Box::new(super::worker::ReadListSlotsMsg {
                            slots,
                            reply: reply_tx,
                        })),
                    );
                    if send_res.is_err() {
                        self.image.last_vk_error = Some(String::from("vk_worker_disconnected"));
                        return Err(GpuExecError::InvalidSurface("vk_worker_disconnected"));
                    }
                    self.image.finish_worker_reply(reply_rx.recv())
                })();
                let _ = reply.send(res);
                Ok(())
            }
        };
        Vk3dPerfAtomics::add_ns_opt(&self.image.perf.image_phase_ns, t_img_ph);
        res
    }

    #[expect(
        clippy::too_many_lines,
        reason = "one sequence of steps over the same state, in the order that they happen"
    )]
    fn exec_resident_clear(
        &mut self,
        raw_cmd: &Maxwell3dClearSnapshot,
        work_seqs: ImageWorkSeqBudget,
        bus: &mut dyn GpuMemoryBus,
    ) -> Result<(), GpuExecError> {
        let t_rclear = self.image.perf.start_timer();
        let mut cmd = clear_without_missing_aspects(raw_cmd)?;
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
                        viberden_gpu_core::maxwell::Maxwell3dSurfaceLayout::BlockLinear {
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
                        viberden_gpu_core::maxwell::Maxwell3dSurfaceLayout::BlockLinear {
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
            self.image.cached_land_handle.land_all_dirty_surfaces(bus)?;
            return self
                .image
                .exact_clear_slice(&cmd, u32::from(cmd.layer), bus);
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
        let scattered = (clear_color_mask(&cmd) != 0
            && cmd.rt.as_ref().is_some_and(is_scattered_rt))
            || ((cmd.clear_z || cmd.clear_s) && cmd.zeta.as_ref().is_some_and(is_scattered_zeta));
        if scattered {
            self.image.cached_land_handle.land_all_dirty_surfaces(bus)?;
            return self.image.exact_clear(&cmd, bus);
        }
        let req_mask = clear_color_mask(&cmd);
        let any_color = req_mask != 0;
        let any_ds = cmd.clear_z || cmd.clear_s;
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
        let snapshots = self.image.query_resident_surfaces(&target)?;
        let pre_color_key = if let (Some(rt), Some(fmt)) = (rt_opt, format_opt) {
            let physical_mask = fmt.physical_channel_mask();
            let effective_mask = req_mask & physical_mask;
            if effective_mask != 0 {
                if effective_mask != physical_mask {
                    return self.image.exact_clear(&cmd, bus);
                }
                Some(build_rt_resident_key(
                    &rt,
                    fmt,
                    DrawnLayers::First,
                    &mut self.image.phys_range_cache,
                    bus,
                )?)
            } else {
                None
            }
        } else {
            None
        };
        self.image.resident_clear_surfaces(
            &cmd,
            rt_opt,
            format_opt,
            pre_color_key,
            any_ds,
            rect,
            is_full_rect,
            target,
            snapshots,
            work_seqs,
            t_rclear,
            bus,
        )
    }

    fn exec_blit_2d(
        &mut self,
        op: &Maxwell2dBlitOp,
        turing_gob_swap: bool,
        work_seqs: ImageWorkSeqBudget,
        bus: &mut dyn GpuMemoryBus,
    ) -> Result<(), GpuExecError> {
        let t_rblit = self.image.perf.start_timer();
        self.image.step_rdc_capture();
        let eligible = op.src.depth == 1
            && op.dst.depth == 1
            && op.src.layer == 0
            && op.dst.layer == 0
            && !super::residency::is_scattered_fermi2d(&op.src)
            && !super::residency::is_scattered_fermi2d(&op.dst)
            && map_fermi2d_format_to_vk(op.src.format)
                .and_then(|(sf, _)| {
                    map_fermi2d_format_to_vk(op.dst.format)
                        .and_then(|(df, _)| validate_fermi2d_format_class_pair(sf, df))
                })
                .is_ok();
        if eligible && let Some((src_offsets, dst_offsets)) = compute_fermi2d_blit_regions(op)? {
            let (src_vk_format, src_bpp) = map_fermi2d_format_to_vk(op.src.format)?;
            let (dst_vk_format, dst_bpp) = map_fermi2d_format_to_vk(op.dst.format)?;
            let (src_key, src_footprint) = build_fermi2d_resident_key(
                &op.src,
                src_vk_format,
                src_bpp,
                &mut self.image.phys_range_cache,
                bus,
            )?;
            let (dst_key, dst_footprint) = build_fermi2d_resident_key(
                &op.dst,
                dst_vk_format,
                dst_bpp,
                &mut self.image.phys_range_cache,
                bus,
            )?;
            let target = ActiveSessionKey::single(
                dst_key.width.max(1),
                dst_key.height.max(1),
                MaxwellRtFormat::A8B8G8R8Unorm,
                None,
                Maxwell3dSampleCount::S1,
            );
            let snapshots = self.image.query_resident_surfaces(&target)?;
            if self.image.try_resident_blit_2d_surfaces(
                &SurfaceBlit::of(op),
                src_offsets,
                dst_offsets,
                src_vk_format,
                src_bpp,
                src_key,
                src_footprint,
                dst_vk_format,
                dst_bpp,
                dst_key,
                dst_footprint,
                target,
                snapshots,
                work_seqs,
                t_rblit,
                bus,
            )? {
                return Ok(());
            }
        }
        // Fallback: land overlapping dirty surfaces and run exact CPU 2D blit.
        let _ = self.image.cached_land_handle.land_all_dirty_surfaces(bus)?;
        let () = viberden_gpu_core::maxwell::execute_blit2d_on_bus(
            op,
            turing_gob_swap,
            viberden_gpu_core::maxwell::DEFAULT_MAX_SURFACE_BYTES,
            bus,
        )?;
        Ok(())
    }

    /// Flushes queued async worker messages at a submit/drain boundary.
    pub fn flush_pending_async_msgs(&mut self) -> Result<(), GpuExecError> {
        self.image.flush_pending_async_msgs_only()
    }

    /// Returns a snapshot of counters accumulated on the split [`ComputeImageContext`].
    #[must_use]
    pub fn compute_perf_snapshot(&self) -> ComputeImageContextPerf {
        self.compute_ctx.perf_snapshot_with_errors()
    }

    #[must_use]
    pub fn last_vk_error(&self) -> Option<&str> {
        self.image.last_vk_error.as_deref()
    }

    #[must_use]
    pub fn resident_rt_hits(&self) -> u64 {
        self.image.resident_rt_hits.load(Ordering::Relaxed)
    }

    #[must_use]
    pub fn resident_rt_misses(&self) -> u64 {
        self.image.resident_rt_misses.load(Ordering::Relaxed)
    }

    #[must_use]
    pub fn resident_rt_landings(&self) -> u64 {
        self.image.resident_rt_landings.load(Ordering::Relaxed)
    }

    #[must_use]
    pub fn resident_rt_as_tex_hits(&self) -> u64 {
        self.image.resident_rt_as_tex_hits.load(Ordering::Relaxed)
    }

    #[must_use]
    pub fn resident_rt_feedback_copies(&self) -> u64 {
        self.image
            .resident_rt_feedback_copies
            .load(Ordering::Relaxed)
    }

    #[must_use]
    pub fn resident_2d_blits(&self) -> u64 {
        self.image.resident_2d_blits.load(Ordering::Relaxed)
    }

    #[must_use]
    pub fn resident_batch_flushes(&self) -> u64 {
        self.image.resident_batch_flushes.load(Ordering::Relaxed)
    }

    #[must_use]
    pub fn null_texture_bindings(&self) -> u64 {
        self.image.null_texture_bindings.load(Ordering::Relaxed)
    }

    #[must_use]
    pub fn bindless_heap_stats(&self) -> (u64, u64, u64) {
        (
            self.image.bindless_heap_draws.load(Ordering::Relaxed),
            self.image.bindless_heap_textures.load(Ordering::Relaxed),
            self.image.bindless_heap_null_slots.load(Ordering::Relaxed),
        )
    }

    #[must_use]
    pub fn texture_cache_hits(&self) -> u64 {
        self.image.texture_cache.hits
    }

    #[must_use]
    pub fn texture_cache_misses(&self) -> u64 {
        self.image.texture_cache.misses
    }

    #[must_use]
    pub fn volatile_promotions(&self) -> u64 {
        self.image.texture_cache.volatile_promotions
    }

    #[must_use]
    pub fn epoch_fast_hits(&self) -> u64 {
        self.image.texture_cache.epoch_fast_hits
    }

    #[must_use]
    pub fn epoch_fallback_hits(&self) -> u64 {
        self.image.texture_cache.epoch_fallback_hits
    }

    #[must_use]
    pub fn image_landings(&self, count: usize) -> Vec<(String, u64)> {
        self.image.perf.image_landings.most_frequent(count)
    }

    #[must_use]
    pub fn buffer_landings(&self, count: usize) -> Vec<(String, u64, Duration)> {
        self.image.perf.buffer_landings.longest(count)
    }

    #[must_use]
    pub fn rblit_shapes(&self, count: usize) -> Vec<(String, u64)> {
        self.image.perf.top_rblit_shapes(count)
    }

    #[must_use]
    pub fn cpu_copy_counts(&self) -> (u64, u64) {
        self.image.cpu_copies.counts()
    }

    #[must_use]
    pub fn pipelines_evicted(&self) -> u64 {
        self.image.pipelines_evicted.load(Ordering::Relaxed)
    }

    #[must_use]
    pub fn pipeline_cache_loaded(&self) -> u64 {
        self.image.pipeline_cache_loaded.load(Ordering::Relaxed)
    }

    #[must_use]
    pub fn pipeline_cache_rebuilt(&self) -> u64 {
        self.image.pipeline_cache_rebuilt.load(Ordering::Relaxed)
    }

    #[must_use]
    pub fn pipeline_cache_saved(&self) -> u64 {
        self.image.pipeline_cache_saved.load(Ordering::Relaxed)
    }

    #[must_use]
    pub fn pipeline_cache_save_errors(&self) -> u64 {
        self.image
            .pipeline_cache_save_errors
            .load(Ordering::Relaxed)
    }

    #[must_use]
    pub fn last_pipeline_cache_save_error(&self) -> Option<String> {
        self.image
            .last_pipeline_cache_save_error
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .clone()
    }

    #[must_use]
    pub fn oob_vertex_index_draws(&self) -> u64 {
        self.image.oob_vertex_index_draws.load(Ordering::Relaxed)
    }

    #[must_use]
    pub fn d24_emulated_via_d32_count(&self) -> u64 {
        self.image
            .d24_emulated_via_d32_count
            .load(Ordering::Relaxed)
    }

    #[must_use]
    pub fn is_d24_emulated_via_d32(&self) -> bool {
        self.image.d24_emulated_via_d32.load(Ordering::Relaxed)
    }

    #[must_use]
    pub fn depth_fallback_logs(&self) -> Vec<String> {
        self.image
            .depth_fallback_logs
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .clone()
    }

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

    /// Shuts down the dedicated Vulkan worker thread cleanly and disconnects `undo_journal`.
    pub fn shutdown_worker(&mut self) {
        self.undo_journal.mark_disconnected();
        self.image.shutdown_worker();
    }

    /// Consumes this split image stage and returns the Vulkan worker's final [`ValidationReport`].
    pub fn finish(mut self) -> Result<ValidationReport, VkBackendError> {
        self.undo_journal.mark_disconnected();
        self.image.shut_down = true;
        *self
            .image
            .worker_tx_shared
            .lock()
            .unwrap_or_else(PoisonError::into_inner) = None;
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

impl Drop for SplitImageStage {
    fn drop(&mut self) {
        self.shutdown_worker();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kepler_compute_sink::{VkKeplerComputeSink, VkKeplerComputeSinkConfig};
    use crate::maxwell_3d_sink::VkMaxwell3dSinkConfig;
    use crate::maxwell_3d_sink::dirty_ssbo::{DataOpSeqGuard, merge_record_overlays_at};
    use crate::maxwell_3d_sink::image_writes::ImageWritesInFlight;

    #[test]
    fn rule2_image_writes_invalidate_cached_data_reads() {
        let sink = VkMaxwell3dSink::new(VkMaxwell3dSinkConfig {
            residency_mode: GpuResidencyMode::Resident,
            ..Default::default()
        });
        let compute = VkKeplerComputeSink::new(VkKeplerComputeSinkConfig::default());
        let undo = Arc::new(UndoJournal::new());
        let prog = Arc::new(BackStageProgress::new());
        let (mut data, _image) = sink.split_into_data_image(compute, undo, Arc::clone(&prog));

        // Recording a write at op 10 covers [0x4000..0x5000); querying at consumed=5 sees op 10.
        data.note_image_writes(10, &[(0x4000, 0x1000)]);
        assert_eq!(
            data.image_writes()
                .overlap_op_seq(&[(0x4200, 0x100)], prog.consumed_seq()),
            Some(10)
        );
        // Once ImageStage advances past 10, the overlap clears.
        prog.advance_to(10);
        assert_eq!(
            data.image_writes()
                .overlap_op_seq(&[(0x4200, 0x100)], prog.consumed_seq()),
            None
        );
    }

    #[test]
    fn rule3_and_rule5_cutoff_and_overlay_partitioning() {
        let sink = VkMaxwell3dSink::new(VkMaxwell3dSinkConfig {
            residency_mode: GpuResidencyMode::Resident,
            ..Default::default()
        });
        let compute = VkKeplerComputeSink::new(VkKeplerComputeSinkConfig::default());
        let undo = Arc::new(UndoJournal::new());
        let prog = Arc::new(BackStageProgress::new());
        let (data, _image) = sink.split_into_data_image(compute, Arc::clone(&undo), prog);

        // Register dirty SSBO at op 1 covering [0..0x1000) -> PA [0x20000..0x21000).
        data.dirty_ssbos().insert_dirty_spans_with_op(
            0x10_0000,
            10,
            1,
            &[(0, 0x1000)],
            &[(0, 0x100)],
            &[(0, 0x20000, 0x1000)],
            true,
            1,
            None,
        );
        // Record undo entry at op 3 for [0x20004..0x20008) (previous byte 0x11).
        let mut ram = [0x11_u8; 4];
        undo.record_batch_before_write(
            3,
            &[(0x20004, 4)],
            |_, dst| {
                dst.copy_from_slice(&ram);
                Ok(())
            },
            || {},
            || {},
        )
        .unwrap();
        ram.fill(0x33);

        // Overlay at op 2 (<= cutoff=2) and op 3 (> cutoff=2).
        {
            let _g = DataOpSeqGuard::enter(2);
            assert!(
                data.dirty_ssbos()
                    .try_record_overlays(&[(0x20000, &[0x22; 4])])
            );
        }
        {
            let _g = DataOpSeqGuard::enter(3);
            assert!(data.dirty_ssbos().try_record_overlays(&[(0x20004, &ram)]));
        }

        // Advance dirty SSBO op to 3 (so cutoff=2 keeps producer for op >= 3).
        let _ = data.dirty_ssbos().add_exact_dirty_span_with_op(
            10,
            (0, 0x1000),
            (0, 0x100),
            true,
            3,
            None,
        );
        let taken =
            data.dirty_ssbos()
                .take_overlapping_phys_at(&[(0x20000, 0x100)], false, Some(2));
        assert_eq!(taken.records.len(), 1);
        assert_eq!(taken.keep_producer, vec![true]);

        // GPU wrote 0xAA on [0..8). At cutoff=2:
        // - [0..4) covered by op 2 overlay (<= 2) -> discarded (RAM keeps 0x22).
        // - [4..8) covered by op 3 overlay (> 2) -> routed into UndoJournal at P=2!
        let merged = merge_record_overlays_at(
            vec![(0, vec![0xAA; 8])],
            &taken.records[0],
            0,
            Some(2),
            Some(&undo),
        );
        assert_eq!(merged.len(), 0);

        // Reading [0x20004..0x20008) at P=2 sees GPU byte 0xAA via undo replay!
        let mut view = ram;
        assert!(undo.apply_undo_after(2, 0x20004, &mut view));
        assert_eq!(view, [0xAA; 4]);
    }

    #[test]
    fn rule2_repeated_draw_skips_invalidation_and_overlaps_after_tracks_progress() {
        let mut iw = ImageWritesInFlight::new();
        let newly1 = iw.insert(5, &[(0x8000, 0x1000)], 0);
        assert_eq!(newly1, vec![(0x8000, 0x1000)]);
        // Repeated draw to same RT returns empty (avoids redundant cache invalidation).
        let newly2 = iw.insert(8, &[(0x8000, 0x1000)], 0);
        assert_eq!(newly2.len(), 0);
        assert!(iw.overlaps_after(&[(0x8200, 0x100)], 4));
        assert!(iw.overlaps_after(&[(0x8200, 0x100)], 7));
        assert!(!iw.overlaps_after(&[(0x8200, 0x100)], 8));
        assert!(!iw.overlaps_after(&[(0x9000, 0x100)], 0));
    }

    #[test]
    fn rule3_undo_replay_respects_op_seq_cutoff_and_overlaps_after() {
        let undo = UndoJournal::new();
        undo.record_batch_before_write(
            5,
            &[(0x1000, 4)],
            |_, dst| {
                dst.copy_from_slice(&[0x10, 0x20, 0x30, 0x40]);
                Ok(())
            },
            || {},
            || {},
        )
        .unwrap();
        undo.record_batch_before_write(
            9,
            &[(0x1000, 4)],
            |_, dst| {
                dst.copy_from_slice(&[0x50, 0x60, 0x70, 0x80]);
                Ok(())
            },
            || {},
            || {},
        )
        .unwrap();

        // Reading at P=3 must replay newest->oldest (9 then 5) and land on pre-5 bytes.
        let mut buf = [0xFF_u8; 4];
        assert!(undo.overlaps_after(3, &[(0x1000, 4)]));
        assert!(undo.apply_undo_after(3, 0x1000, &mut buf));
        assert_eq!(buf, [0x10, 0x20, 0x30, 0x40]);

        // Reading at P=6 replays only op 9 -> pre-9 bytes.
        let mut buf2 = [0xFF_u8; 4];
        assert!(undo.overlaps_after(6, &[(0x1000, 4)]));
        assert!(undo.apply_undo_after(6, 0x1000, &mut buf2));
        assert_eq!(buf2, [0x50, 0x60, 0x70, 0x80]);

        // Reading at P=9 sees no future entries -> no replay, safe to arm watch.
        let mut buf3 = [0xFF_u8; 4];
        assert!(!undo.overlaps_after(9, &[(0x1000, 4)]));
        assert!(!undo.apply_undo_after(9, 0x1000, &mut buf3));
        assert_eq!(buf3, [0xFF; 4]);
    }

    #[test]
    fn rule4_image_op_seq_guard_ignores_future_dirty_ssbo() {
        let sink = VkMaxwell3dSink::new(VkMaxwell3dSinkConfig {
            residency_mode: GpuResidencyMode::Resident,
            ..Default::default()
        });
        let compute = VkKeplerComputeSink::new(VkKeplerComputeSinkConfig::default());
        let undo = Arc::new(UndoJournal::new());
        let prog = Arc::new(BackStageProgress::new());
        let (data, _image) = sink.split_into_data_image(compute, undo, prog);

        // Register dirty SSBO written strictly at op 10.
        data.dirty_ssbos().insert_dirty_spans_with_op(
            0x30_0000,
            42,
            1,
            &[(0, 0x1000)],
            &[(0, 0x100)],
            &[(0, 0x50000, 0x1000)],
            true,
            10,
            None,
        );

        // At ImageStage op P=5 (< 10), future producer is skipped.
        {
            let _g = crate::maxwell_3d_sink::dirty_ssbo::enter_image_op_seq(5);
            let taken =
                data.dirty_ssbos()
                    .take_overlapping_phys_at(&[(0x50000, 0x100)], false, None);
            assert!(taken.records.is_empty());
        }
        // At ImageStage op P=10 (<= 10), producer created at op 10 is still skipped (strict `< P`).
        {
            let _g = crate::maxwell_3d_sink::dirty_ssbo::enter_image_op_seq(10);
            let taken =
                data.dirty_ssbos()
                    .take_overlapping_phys_at(&[(0x50000, 0x100)], false, None);
            assert!(taken.records.is_empty());
        }
        // At ImageStage op P=11 (> 10), producer is visible and taken.
        {
            let _g = crate::maxwell_3d_sink::dirty_ssbo::enter_image_op_seq(11);
            let taken =
                data.dirty_ssbos()
                    .take_overlapping_phys_at(&[(0x50000, 0x100)], false, None);
            assert_eq!(taken.records.len(), 1);
            assert_eq!(taken.keep_producer, vec![false]);
        }
    }

    #[test]
    fn draws_that_count_in_one_place_say_so_once() {
        let sink = VkMaxwell3dSink::new(VkMaxwell3dSinkConfig::default());
        let compute = VkKeplerComputeSink::new(VkKeplerComputeSinkConfig::default());
        let undo = Arc::new(UndoJournal::new());
        let prog = Arc::new(BackStageProgress::new());
        let (mut data, mut image) = sink.split_into_data_image(compute, undo, prog);
        let [first, second] = [1, 2].map(|index| ChannelHandle::from_raw_parts(index, 1).unwrap());
        assert_eq!(image.selected_zpass, None);
        assert!(data.prepare_select_zpass(None).is_none());
        for counter in [Some(first), Some(second), None, Some(first)] {
            let op = data.prepare_select_zpass(counter).unwrap();
            image.execute_op_no_bus(op).unwrap();
            assert_eq!(image.selected_zpass, counter);
            assert!(data.prepare_select_zpass(counter).is_none());
        }
        image.shutdown_worker();
    }

    #[test]
    fn a_report_is_in_flight_until_the_image_stage_registers_it() {
        struct StubBus {
            frame: u64,
        }
        impl viberden_gpu_core::maxwell::GpuMemoryReader for StubBus {
            fn read_gpu(&mut self, _: GpuVAddr, dst: &mut [u8]) -> Result<(), GpuExecError> {
                dst.fill(0);
                Ok(())
            }
        }
        impl GpuMemoryBus for StubBus {
            fn write_gpu(&mut self, _: GpuVAddr, _: &[u8]) -> Result<(), GpuExecError> {
                Ok(())
            }
            fn increment_syncpoint(&mut self, _: u32) -> Result<(), GpuExecError> {
                Ok(())
            }
            fn gpu_ticks(&self) -> u64 {
                0
            }
            fn resolve_gpu_physical_ranges(
                &self,
                _gpu_va: GpuVAddr,
                len: ByteLen,
                out: &mut Vec<(u64, u64)>,
            ) -> Result<(), GpuExecError> {
                out.push((self.frame, len.get()));
                Ok(())
            }
        }

        let sink = VkMaxwell3dSink::new(VkMaxwell3dSinkConfig {
            residency_mode: GpuResidencyMode::Resident,
            ..Default::default()
        });
        let compute = VkKeplerComputeSink::new(VkKeplerComputeSinkConfig::default());
        let undo = Arc::new(UndoJournal::new());
        let prog = Arc::new(BackStageProgress::new());
        let (mut data, mut image) = sink.split_into_data_image(compute, undo, prog);
        let frame = 0x70000_u64;
        let mut bus = StubBus { frame };
        let ch = ChannelHandle::from_raw_parts(1, 1).unwrap();
        let report = Maxwell3dReportWrite {
            value: Maxwell3dReportValue::ZPass(ch),
            addr: GpuVAddr::new(0x40_0000),
            byte_len: 16,
        };
        let op = data.prepare_zpass_report(&report, &mut bus);
        let op_seq = op.op_seq();
        assert!(op_seq > 0);
        let writes = Arc::clone(data.image_writes());
        assert_eq!(writes.overlap_op_seq(&[(frame, 4)], 0), Some(op_seq));
        assert_eq!(writes.overlap_op_seq(&[(frame + 0x800, 4)], 0), None);
        assert_eq!(writes.overlap_op_seq(&[(frame, 4)], op_seq), None);
        // Only the Image stage registers it.
        let on_page = [(frame, 4096)];
        let registered = |data: &SplitDataStage| {
            (data.dirty_ssbos()).max_op_seq_overlapping_phys(&on_page, false)
        };
        assert_eq!(registered(&data), 0);
        let _ = image.execute_op(op, &mut bus);
        assert_eq!(registered(&data), op_seq);
    }

    #[test]
    fn zpass_report_same_page_strided_addresses_avoid_phys_range_cache_thrash() {
        struct StubBus {
            frame: u64,
        }
        impl viberden_gpu_core::maxwell::GpuMemoryReader for StubBus {
            fn read_gpu(&mut self, _: GpuVAddr, dst: &mut [u8]) -> Result<(), GpuExecError> {
                dst.fill(0);
                Ok(())
            }
        }
        impl GpuMemoryBus for StubBus {
            fn write_gpu(&mut self, _: GpuVAddr, _: &[u8]) -> Result<(), GpuExecError> {
                Ok(())
            }
            fn increment_syncpoint(&mut self, _: u32) -> Result<(), GpuExecError> {
                Ok(())
            }
            fn gpu_ticks(&self) -> u64 {
                0
            }
            fn gmmu_mapping_generation(&self) -> Option<u64> {
                Some(1)
            }
            fn host_mapping_epoch(&self) -> Option<u64> {
                Some(1)
            }
            fn resolve_gpu_physical_ranges(
                &self,
                gpu_va: GpuVAddr,
                len: ByteLen,
                out: &mut Vec<(u64, u64)>,
            ) -> Result<(), GpuExecError> {
                let off = gpu_va.get() & 0xFFF;
                out.push((self.frame.saturating_add(off), len.get()));
                Ok(())
            }
        }

        let sink = VkMaxwell3dSink::new(VkMaxwell3dSinkConfig {
            residency_mode: GpuResidencyMode::Resident,
            ..Default::default()
        });
        let compute = VkKeplerComputeSink::new(VkKeplerComputeSinkConfig::default());
        let undo = Arc::new(UndoJournal::new());
        let prog = Arc::new(BackStageProgress::new());
        let (mut data, _image) = sink.split_into_data_image(compute, undo, prog);
        let mut bus = StubBus { frame: 0x90000 };
        let ch = ChannelHandle::from_raw_parts(1, 1).unwrap();
        let before = data.perf_snapshot().phys_range_misses;
        for i in 0_u64..256 {
            let report = Maxwell3dReportWrite {
                value: Maxwell3dReportValue::ZPass(ch),
                addr: GpuVAddr::new(0x50_0000 + i * 16),
                byte_len: 16,
            };
            let _ = data.prepare_zpass_report(&report, &mut bus);
        }
        let misses = data
            .perf_snapshot()
            .phys_range_misses
            .saturating_sub(before);
        assert!(
            misses <= 1,
            "expected <= 1 phys_range_cache miss for 256 same-page reports, got {misses}"
        );
    }

    #[test]
    fn split_image_stage_syncs_texture_cache_budget_from_device_local_bytes() {
        let sink = VkMaxwell3dSink::new(VkMaxwell3dSinkConfig {
            residency_mode: GpuResidencyMode::Resident,
            ..Default::default()
        });
        let compute = VkKeplerComputeSink::new(VkKeplerComputeSinkConfig::default());
        let undo = Arc::new(UndoJournal::new());
        let prog = Arc::new(BackStageProgress::new());
        let (_data, mut image) = sink.split_into_data_image(compute, undo, prog);
        image
            .image
            .device_local_bytes
            .store(16 << 30, Ordering::Release);
        image.image.sync_device_local_bytes();
        assert_eq!(
            image.image.texture_cache.budget(),
            crate::cache_budget::CacheBudget::textures_from_device_local(16 << 30)
        );
    }

    #[test]
    fn allocate_op_seq_does_not_advance_last_sent_op_seq_until_recorded() {
        let sink = VkMaxwell3dSink::new(VkMaxwell3dSinkConfig {
            residency_mode: GpuResidencyMode::Resident,
            ..Default::default()
        });
        let compute = VkKeplerComputeSink::new(VkKeplerComputeSinkConfig::default());
        let undo = Arc::new(UndoJournal::new());
        let prog = Arc::new(BackStageProgress::new());
        let (mut data, _image) = sink.split_into_data_image(compute, undo, prog);
        let s1 = data.allocate_op_seq();
        let s2 = data.allocate_op_seq();
        assert!(s2 > s1);
        assert_eq!(data.last_sent_op_seq(), 0);
        data.note_sent_op_seq(s1);
        assert_eq!(data.last_sent_op_seq(), s1);
        // Zero and out-of-order lower values never move the watermark backwards.
        data.note_sent_op_seq(0);
        assert_eq!(data.last_sent_op_seq(), s1);
        data.note_sent_op_seq(s2);
        assert_eq!(data.last_sent_op_seq(), s2);
        data.note_sent_op_seq(s1);
        assert_eq!(data.last_sent_op_seq(), s2);
    }
}
