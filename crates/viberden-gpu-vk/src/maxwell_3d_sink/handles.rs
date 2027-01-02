//! Handles other threads use to present and to land GPU writes.

use std::fmt;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::mpsc::SyncSender;
use std::sync::{Arc, Mutex, PoisonError, mpsc};
use std::time::Instant;

use viberden_gpu_core::maxwell::{GpuExecError, GpuMemoryBus};
use viberden_hw_spec::maxwell::TicDescriptor;
use viberden_session::DisplayConfig;
use viberden_types::{ContentEpoch, PageIndex, WorkSeq};

use super::cpu_copies::CpuCopies;
use super::dirty_ssbo::{
    DirtySsboIndex, TakenSsbos, merge_record_overlays, merge_record_overlays_at, ssbo_producer_id,
};
use super::landings::WrittenBytes;
use super::lands_in_flight::InFlightLand;
use super::surface_mirror::Surfaces;
use super::target_layers::PackedSurface;
use super::textures::ResidentTexLookupCtx;
use super::vk_err_to_exec_err;
use super::worker::{PendingAsyncMsgs, WorkerMsg};
use crate::maxwell_3d::PresentCopy;
use crate::VkBackendError;
use crate::maxwell_3d::{Vk3dPerfAtomics, is_report_page_id};
use crate::maxwell_3d_pool::{
    ShaderBuildCounters, ShaderBuildSnapshot, VramUsageCounters, VramUsageSnapshot,
};
use crate::resident_surfaces::{DirtySurfaceIndex, ResidentSurfaceKey, join_phys_ranges};
use crate::window_presenter::{PresentedScreenshot, SwapchainPresentStats};

/// Thread-safe handle for zero-copy VRAM-to-swapchain presentation hosted on [`VkMaxwell3dSink`]'s
/// single Vulkan owner thread.
#[derive(Clone)]
pub struct VkMaxwell3dPresentHandle {
    pub(super) worker_tx: Arc<Mutex<Option<SyncSender<WorkerMsg>>>>,
    pub(super) shader_builds: Arc<ShaderBuildCounters>,
    pub(super) vram_usage: Arc<VramUsageCounters>,
    pub(super) constants: Arc<viberden_gpu_core::maxwell::ConstantsShared>,
    pub(super) swapchain_stats: Arc<Mutex<SwapchainPresentStats>>,
    pub(super) queued_frames: Arc<QueuedFrames>,
}

/// Counts the frames the guest queued that are not on screen yet.
///
/// The guest gets the image on screen back as soon as it queues the next one, so while there are
/// any it may already be drawing over the last frame shown.
#[derive(Debug, Default)]
pub(super) struct QueuedFrames(AtomicU64);

impl QueuedFrames {
    pub(super) fn any(&self) -> bool {
        self.0.load(Ordering::Acquire) != 0
    }
}

/// One frame the guest queued. Drop it when the frame is on screen or was given up.
#[derive(Debug)]
#[must_use = "dropping it says the frame is on screen"]
pub struct QueuedFrame(Arc<QueuedFrames>);

impl Drop for QueuedFrame {
    fn drop(&mut self) {
        self.0.0.fetch_sub(1, Ordering::AcqRel);
    }
}

impl fmt::Debug for VkMaxwell3dPresentHandle {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("VkMaxwell3dPresentHandle")
            .field("stats", &self.stats())
            .finish_non_exhaustive()
    }
}

impl VkMaxwell3dPresentHandle {
    /// Announces a frame the guest queued. Call it before the guest can get another image to draw
    /// on.
    pub fn frame_queued(&self) -> QueuedFrame {
        self.queued_frames.0.fetch_add(1, Ordering::AcqRel);
        QueuedFrame(Arc::clone(&self.queued_frames))
    }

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
        join_phys_ranges(&mut phys_ranges);
        if phys_ranges.is_empty() || width == 0 || height == 0 {
            return Ok(false);
        }
        let Some(tx) = self.current_worker_tx() else {
            return Ok(false);
        };
        let (reply_tx, reply_rx) = mpsc::sync_channel(1);
        tx.send(WorkerMsg::TryPresentResident(Box::new(
            super::worker::TryPresentResidentMsg {
                phys_ranges,
                width,
                height,
                crop,
                flip_v,
                reply: reply_tx,
            },
        )))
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
        tx.send(WorkerMsg::PresentRgba8Fallback(Box::new(
            super::worker::PresentRgba8FallbackMsg {
                src_rgba,
                src_w,
                src_h,
                flip_v,
                reply: reply_tx,
            },
        )))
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
        tx.send(WorkerMsg::SetWindowDisplay(Box::new(
            super::worker::SetWindowDisplayMsg {
                display,
                reply: reply_tx,
            },
        )))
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

    /// Returns the latest per-process `DEVICE_LOCAL` VRAM usage reading, when available.
    #[must_use]
    pub fn vram_usage(&self) -> Option<VramUsageSnapshot> {
        self.vram_usage.snapshot()
    }

    /// How often the front had the constants of the draws, for the log.
    #[must_use]
    pub fn constants_summary(&self) -> String {
        self.constants.summary()
    }

    /// Who held the memory of the card at that reading.
    #[must_use]
    pub fn vram_holders(&self) -> crate::VramHolders {
        self.vram_usage.holders()
    }

    /// Captures a canonical `RGBA8` screenshot of the frame on screen, or of the next one shown when
    /// the guest already queued it.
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

/// Payload spans for an [`EarlySsboLandItem`], supporting either owned per-run vectors or a flat
/// contiguous byte buffer indexed by `(abs_off, data_off, len)`.
#[derive(Debug, Clone, Copy)]
pub enum EarlySsboLandSpans<'a> {
    Owned(&'a [(usize, Vec<u8>)]),
    Flat {
        data: &'a [u8],
        runs: &'a [(usize, usize, usize)],
    },
}

impl<'a> EarlySsboLandSpans<'a> {
    #[must_use]
    pub fn total_bytes(self) -> usize {
        match self {
            Self::Owned(spans) => spans
                .iter()
                .fold(0usize, |acc, (_, bytes)| acc.saturating_add(bytes.len())),
            Self::Flat { runs, .. } => runs
                .iter()
                .fold(0usize, |acc, &(_, _, len)| acc.saturating_add(len)),
        }
    }

    pub fn for_each(self, mut f: impl FnMut(usize, &'a [u8])) {
        match self {
            Self::Owned(spans) => {
                for (off, bytes) in spans {
                    f(*off, bytes.as_slice());
                }
            }
            Self::Flat { data, runs } => {
                for &(abs_off, data_off, len) in runs {
                    if let Some(slice) = data.get(data_off..data_off.saturating_add(len)) {
                        f(abs_off, slice);
                    }
                }
            }
        }
    }
}

/// Thread-safe handle for on-demand landing of dirty resident GPU surfaces (`Lote 3C-1`).
/// One early SSBO or `ZPass` report landing offered in a single batch to [`EarlySsboBatchLandCallback`].
#[derive(Debug)]
pub struct EarlySsboLandItem<'a> {
    pub producer_id: u64,
    pub phys_segments: &'a [(u64, u64, u64)],
    pub spans: EarlySsboLandSpans<'a>,
    pub max_work_seq: u64,
    pub keep_producer: bool,
    /// When `true` (non-report SSBO landing with no active overlays and `!keep_producer`), the
    /// host may atomically transition newly unowned landed pages to `Armed` (`PAGE_READONLY`)
    /// inside the same `VirtualProtect` batch and report `(page, pre_land_epoch, post_land_epoch)`.
    pub rearm_ro: bool,
}

/// Outcome of one [`EarlySsboLandItem`] returned by [`EarlySsboBatchLandCallback`].
#[derive(Debug, Default, PartialEq, Eq)]
pub struct EarlyLandOutcome {
    pub landed: bool,
    pub rearmed_stamps: Vec<(
        viberden_types::PageIndex,
        viberden_types::ContentEpoch,
        viberden_types::ContentEpoch,
    )>,
}

/// Callback invoked by `VulkanWorker` on timeline fence retirement to asynchronously land
/// completed history-predicted eager SSBO readbacks into `HostMemory` iff `work_seq <= max_work_seq`.
pub type EarlySsboLandCallback = dyn Fn(u64, &[(u64, u64, u64)], &[(usize, Vec<u8>)], u64) -> Result<bool, GpuExecError>
    + Send
    + Sync;

/// Batched callback invoked by `VulkanWorker` to commit multiple ready eager SSBO / report
/// landings under one coherence gate lock and one epoch bump.
pub type EarlySsboBatchLandCallback = dyn Fn(&[EarlySsboLandItem<'_>]) -> Result<Vec<EarlyLandOutcome>, GpuExecError>
    + Send
    + Sync;

/// Producer id, cache entry base, backing `(va_offset, paddr, len)` segments, changed spans, and
/// whether the host must keep the `HostMemory` producer extent armed (`docs/architecture.md` §5.4
/// Rule 4: landing `< P` bytes while command `P` or later still owns the buffer as a GPU writer).
#[derive(Debug)]
pub struct LandedSsbo {
    pub producer_id: u64,
    pub entry_base: u64,
    pub phys_segments: Arc<[(u64, u64, u64)]>,
    pub spans: Vec<(usize, Vec<u8>)>,
    pub keep_producer: bool,
}

/// GPU-written storage buffers read back, whose bytes [`Self::commit`] writes to guest RAM. Until
/// then other threads stay off these bytes.
#[must_use = "the bytes are lost unless the caller commits them"]
pub struct LandedSsbos {
    pub(super) entries: Vec<LandedSsbo>,
    in_flight: Option<InFlightLand>,
    dirty_ssbos: Arc<DirtySsboIndex>,
}

impl std::fmt::Debug for LandedSsbos {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("LandedSsbos")
            .field("entries", &self.entries.len())
            .finish_non_exhaustive()
    }
}

impl LandedSsbos {
    /// Writes every buffer to guest RAM with `write` and tells the cache of windows about it.
    pub fn commit<E>(self, write: impl FnMut(&LandedSsbo) -> Result<(), E>) -> Result<(), E> {
        self.entries.iter().try_for_each(write)?;
        // The cache keeps a buffer for as long as a landing has it, so this one ends first.
        drop(self.in_flight);
        for entry in &self.entries {
            if entry.keep_producer {
                continue;
            }
            let content_id = entry.producer_id & 0xFFFF_FFFF;
            // A page of reports has no storage buffer of its own, only maybe one at the same address.
            if !is_report_page_id(content_id) {
                self.dirty_ssbos
                    .push_host_sync(entry.entry_base, content_id);
            }
        }
        Ok(())
    }
}

/// Bytes and where they are in the window of a buffer.
type BytesAt = Vec<(usize, Vec<u8>)>;

#[derive(Clone)]
pub struct VkMaxwell3dLandHandle {
    pub(super) worker_tx: Arc<Mutex<Option<SyncSender<WorkerMsg>>>>,
    pub(super) pending_async: Arc<PendingAsyncMsgs>,
    pub(super) urgent_early_land: Arc<super::worker::UrgentEarlyLandQueue>,
    pub(super) dirty_surfaces: Arc<DirtySurfaceIndex>,
    pub(super) dirty_ssbos: Arc<DirtySsboIndex>,
    pub(super) early_ssbo_lander: Arc<Mutex<Option<Arc<EarlySsboBatchLandCallback>>>>,
    pub(super) has_early_ssbo_lander: Arc<AtomicBool>,
    pub(super) resident_rt_landings: Arc<AtomicU64>,
    pub(super) turing_gob_swap: bool,
    pub(super) perf: Arc<Vk3dPerfAtomics>,
    /// Copies of the images that the CPU reads, unless `readback_eager` is off.
    pub(super) cpu_copies: Arc<CpuCopies>,
    pub(super) undo_journal: Arc<Mutex<Option<Arc<super::undo_journal::UndoJournal>>>>,
    pub(super) images_op_progress:
        Arc<Mutex<Option<Arc<viberden_gpu_core::maxwell::pipeline_queue::BackStageProgress>>>>,
    pub(super) last_sent_image_op: Arc<Mutex<Option<Arc<AtomicU64>>>>,
    /// Whether a buffer makes what is left of old images go away instead of to guest memory
    /// (`image_to_buffer=forget`).
    pub(super) forgets_leftovers: bool,
    pub(super) front_ubo_ring: Option<Arc<crate::upload_arena::SharedDirectUboRing>>,
}

/// Names the CPU as the one that wants the memory of an image, to read it.
pub const CPU_READ: &str = "cpu read";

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
    /// Reserves an aligned `len_usize`-byte slot in the `gpu-front` direct-mapped Vulkan UBO ring
    /// and populates it via `writer`. Returns `Some((ring_id, aligned_abs, phys_off_u32))` on
    /// success, or `None` when no resident session is active, the ring lacks headroom, or `writer`
    /// fails.
    #[inline]
    pub fn try_prestage_front_ubo_with<F>(
        &self,
        len_usize: usize,
        local_ring_id: &mut u16,
        local_safe_end: &mut u64,
        writer: F,
    ) -> Option<(u16, u64, u32)>
    where
        F: FnOnce(&mut [u8]) -> bool,
    {
        self.front_ubo_ring.as_ref()?.try_write_with(
            len_usize,
            local_ring_id,
            local_safe_end,
            writer,
        )
    }

    /// O(1) lock-free check whether a `gpu-front` pre-staged UBO slot is still within the active
    /// session and safe reuse window.
    #[inline]
    #[must_use]
    pub fn front_ubo_is_live(&self, ring_id: u16, pos_abs: u64) -> bool {
        self.front_ubo_ring
            .as_ref()
            .is_some_and(|r| r.is_live_for_reuse(ring_id, pos_abs))
    }

    /// Attaches an asynchronous batched early-landing callback invoked by `VulkanWorker` when
    /// eager SSBO readbacks or `ZPass` reports retire.
    pub fn attach_early_ssbo_batch_lander(&self, cb: Arc<EarlySsboBatchLandCallback>) {
        *self
            .early_ssbo_lander
            .lock()
            .unwrap_or_else(PoisonError::into_inner) = Some(cb);
        self.has_early_ssbo_lander.store(true, Ordering::Release);
    }

    /// Attaches an asynchronous early-landing callback invoked by `VulkanWorker` when a
    /// history-predicted eager SSBO readback fence retires.
    pub fn attach_early_ssbo_lander(&self, cb: Arc<EarlySsboLandCallback>) {
        self.attach_early_ssbo_batch_lander(Arc::new(move |items| {
            let mut out = Vec::with_capacity(items.len());
            for item in items {
                let owned: Vec<(usize, Vec<u8>)>;
                let spans: &[(usize, Vec<u8>)] = match item.spans {
                    EarlySsboLandSpans::Owned(s) => s,
                    EarlySsboLandSpans::Flat { .. } => {
                        let mut tmp = Vec::new();
                        item.spans
                            .for_each(|off, bytes| tmp.push((off, bytes.to_vec())));
                        owned = tmp;
                        owned.as_slice()
                    }
                };
                let landed = cb(
                    item.producer_id,
                    item.phys_segments,
                    spans,
                    item.max_work_seq,
                )?;
                out.push(EarlyLandOutcome {
                    landed,
                    rearmed_stamps: Vec::new(),
                });
            }
            Ok(out)
        }));
    }

    /// Detaches the asynchronous early-landing callback (called on session teardown).
    pub fn detach_early_ssbo_lander(&self) {
        self.has_early_ssbo_lander.store(false, Ordering::Release);
        *self
            .early_ssbo_lander
            .lock()
            .unwrap_or_else(PoisonError::into_inner) = None;
    }

    /// Attaches the shared [`UndoJournal`], `images_op_progress`, and `last_sent_image_op` used by
    /// `DataStage || ImageStage` (`docs/architecture.md` §5.4 Rules 3–5).
    pub fn attach_data_image_sync(
        &self,
        undo_journal: Arc<super::undo_journal::UndoJournal>,
        images_op_progress: Arc<viberden_gpu_core::maxwell::pipeline_queue::BackStageProgress>,
        last_sent_image_op: Arc<AtomicU64>,
    ) {
        *self
            .undo_journal
            .lock()
            .unwrap_or_else(PoisonError::into_inner) = Some(Arc::clone(&undo_journal));
        *self
            .images_op_progress
            .lock()
            .unwrap_or_else(PoisonError::into_inner) = Some(Arc::clone(&images_op_progress));
        *self
            .last_sent_image_op
            .lock()
            .unwrap_or_else(PoisonError::into_inner) = Some(last_sent_image_op);
        if let Some(tx) = self
            .worker_tx
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .clone()
        {
            let _ = tx.send(WorkerMsg::AttachDataImageSync {
                undo_journal,
                images_op_progress,
            });
        }
    }

    /// Drains `ImageStage` up to the highest `op_seq` already sent to it (and any dirty SSBO
    /// overlapping `phys_ranges`). Used by guest CPU fault retries while `keep_commands_away()`
    /// holds `DataStage` paused so subsequent `access_results()` never waits on an unconsumed op.
    pub fn wait_images_drain_sent(
        &self,
        phys_ranges: &[(u64, u64)],
        from_host: bool,
    ) -> Result<Option<u64>, GpuExecError> {
        let progress = self
            .images_op_progress
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .clone();
        let Some(progress) = progress else {
            return Ok(None);
        };
        let sent = self
            .last_sent_image_op
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .as_ref()
            .map_or(0, |a| a.load(Ordering::Acquire));
        let ssbo_last = self
            .dirty_ssbos
            .max_op_seq_overlapping_phys(phys_ranges, false);
        let target = sent.max(ssbo_last);
        if target > 0 && progress.consumed_seq() < target {
            let t0 = from_host.then(Instant::now);
            progress.wait_for(target)?;
            if let Some(started) = t0 {
                self.perf
                    .d2i_cpu_fault_img_waits
                    .fetch_add(1, Ordering::Relaxed);
                Vk3dPerfAtomics::add_ns(&self.perf.d2i_cpu_fault_img_wait_ns, started);
            }
        }
        Ok(Some(progress.consumed_seq()))
    }

    /// Rule 5: waits for `ImageStage` to consume up to the current `last_op_seq` of any dirty
    /// SSBO overlapping `phys_ranges`, **before** acquiring `SubmitGate` or `InFlightLand`.
    /// Returns `Ok(Some(cutoff_op_seq))` when split mode is active (non-chasing snapshot of
    /// `images_op_progress.consumed_seq()`), or `Ok(None)` in sequential mode.
    pub fn wait_images_for_dirty_ssbos(
        &self,
        phys_ranges: &[(u64, u64)],
        exact: bool,
        from_host: bool,
        current_data_op_seq: Option<u64>,
    ) -> Result<Option<u64>, GpuExecError> {
        let progress = self
            .images_op_progress
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .clone();
        let Some(progress) = progress else {
            return Ok(None);
        };
        let last_op = self
            .dirty_ssbos
            .max_op_seq_overlapping_phys(phys_ranges, exact);
        if last_op == 0 {
            return Ok(Some(progress.consumed_seq()));
        }
        if progress.consumed_seq() < last_op {
            if let Some(cur_data) = current_data_op_seq {
                self.perf
                    .d2i_data_land_waits
                    .fetch_add(1, Ordering::Relaxed);
                self.perf
                    .d2i_data_land_dist_sum
                    .fetch_add(cur_data.saturating_sub(last_op), Ordering::Relaxed);
            }
            let t0 = from_host.then(Instant::now);
            progress.wait_for(last_op)?;
            if let Some(started) = t0 {
                self.perf
                    .d2i_cpu_fault_img_waits
                    .fetch_add(1, Ordering::Relaxed);
                Vk3dPerfAtomics::add_ns(&self.perf.d2i_cpu_fault_img_wait_ns, started);
            }
        }
        Ok(Some(progress.consumed_seq()))
    }

    /// Lands GPU-dirty SSBOs overlapping `phys_ranges` using a non-chasing `cutoff_op_seq`
    /// (`docs/architecture.md` §5.4 Rules 3–5).
    pub fn readback_overlapping_dirty_ssbos_at(
        &self,
        by: &'static str,
        phys_ranges: &[(u64, u64)],
        from_host: bool,
        exact: bool,
        cutoff_op_seq: Option<u64>,
    ) -> Result<LandedSsbos, GpuExecError> {
        let start = Instant::now();
        let taken = self
            .dirty_ssbos
            .take_overlapping_phys_at(phys_ranges, exact, cutoff_op_seq);
        let written = taken.written();
        let label = if by == "gpu write" && !taken.records.is_empty() {
            classify_gpu_write_overlap(&taken.records, phys_ranges)
        } else {
            by
        };
        let landed = self.readback_dirty_ssbo_records_at(taken, from_host, cutoff_op_seq);
        self.count_buffer_landing(label, phys_ranges, written, start);
        landed
    }

    /// Returns the current dirty-surface publication generation (lock-free atomic).
    #[must_use]
    pub fn dirty_surface_generation(&self) -> u64 {
        self.dirty_surfaces.generation()
    }

    /// Returns the current number of dirty resident surfaces on the GPU (lock-free atomic).
    #[inline]
    #[must_use]
    pub fn dirty_surface_count(&self) -> u64 {
        self.dirty_surfaces.count()
    }

    /// Returns the current number of GPU-dirty resident compute SSBOs (lock-free atomic).
    #[inline]
    #[must_use]
    pub fn dirty_ssbo_count(&self) -> u64 {
        self.dirty_ssbos.count()
    }

    /// Returns `Some(mutation_gen)` when no SSBO landing is currently in flight (lock-free).
    #[inline]
    #[must_use]
    pub fn dirty_ssbo_mutation_gen_if_no_in_flight(&self) -> Option<u64> {
        self.dirty_ssbos.mutation_gen_if_no_in_flight()
    }

    /// Returns `Some(dirty_pages_gen)` when no SSBO landing is currently in flight (lock-free).
    #[inline]
    #[must_use]
    pub fn dirty_ssbo_dirty_pages_gen_if_no_in_flight(&self) -> Option<u64> {
        self.dirty_ssbos.dirty_pages_gen_if_no_in_flight()
    }

    /// Returns `Some((non_report_dirty_pages_gen, report_phys_min, report_phys_max))` when no
    /// SSBO landing is currently in flight (lock-free).
    #[inline]
    #[must_use]
    pub fn dirty_ssbo_non_report_pages_gen_and_report_bbox_if_no_in_flight(
        &self,
    ) -> Option<(u64, u64, u64)> {
        self.dirty_ssbos
            .non_report_dirty_pages_gen_and_report_bbox_if_no_in_flight()
    }

    /// Lock-free conservative overlap check against active dirty SSBO/report records and in-flight
    /// landings for a single physical range `[start, start + len)`.
    #[inline]
    #[must_use]
    pub fn dirty_ssbo_may_overlap_phys_lockfree(&self, start: u64, len: u64) -> bool {
        self.dirty_ssbos
            .may_overlap_phys_single_lockfree(start, len)
    }

    /// Lock-free snapshot `(has_records, has_in_flight, min_pa, max_pa)` hoisted once per draw.
    #[inline]
    #[must_use]
    pub fn dirty_ssbo_phys_bbox_snapshot_lockfree(&self) -> (bool, bool, u64, u64) {
        self.dirty_ssbos.phys_bbox_snapshot_lockfree()
    }

    /// Lock-free physical bloom check for a range already inside `[min_pa, max_pa)`.
    #[inline]
    #[must_use]
    pub fn dirty_ssbo_pa_bloom_may_overlap_lockfree(&self, start: u64, len: u64) -> bool {
        self.dirty_ssbos.pa_bloom_may_overlap_lockfree(start, len)
    }

    /// Lock-free conservative physical overlap check against active in-flight SSBO landings only.
    #[inline]
    #[must_use]
    pub fn dirty_ssbo_in_flight_may_overlap_phys_lockfree(&self, start: u64, len: u64) -> bool {
        self.dirty_ssbos
            .in_flight_may_overlap_phys_lockfree(start, len)
    }

    /// Times a thread waited for another thread to finish landing the bytes it needed.
    #[must_use]
    pub fn ssbo_land_waits(&self) -> u64 {
        self.dirty_ssbos.land_waits()
    }

    /// See [`super::SharedImageWrites::known_value`]. A shader may have written the 8 bytes since,
    /// into a buffer that `writes` does not hold and memory does not have yet: `None` then.
    #[must_use]
    pub fn known_value(
        &self,
        writes: &super::SharedImageWrites,
        at: u64,
        images_seq: u64,
    ) -> Option<u64> {
        let (value, op_seq) = writes.known_value(at, images_seq)?;
        let by_shader = (self.dirty_ssbos).max_op_seq_overlapping_phys(&[(at, 8)], true);
        (by_shader < op_seq).then_some(value)
    }

    /// Returns `true` if any `ZPass` report page is currently registered whole-page in `HostMemory`.
    #[must_use]
    pub fn has_whole_page_reports(&self) -> bool {
        self.dirty_ssbos.has_whole_page_reports()
    }

    /// Lock-free bounding-box check against active whole-page `ZPass` report pages only.
    #[inline]
    #[must_use]
    pub fn may_overlap_whole_page_report_phys(&self, phys_ranges: &[(u64, u64)]) -> bool {
        self.dirty_ssbos
            .may_overlap_whole_page_report_phys(phys_ranges)
    }

    /// Transitions any whole-page `ZPass` report records overlapping `phys_ranges` to exact-byte
    /// tracking and returns `(producer_id, page_paddr, exact_phys_ranges)` to narrow in `HostMemory`.
    #[must_use]
    #[expect(
        clippy::type_complexity,
        reason = "spelled out where it is used, and nowhere else"
    )]
    pub fn take_whole_page_reports_to_narrow(
        &self,
        phys_ranges: &[(u64, u64)],
        only_for_sibling_bytes: bool,
        reason: super::dirty_ssbo::ZPassNarrowReason,
    ) -> Vec<(u64, u64, Arc<[(u64, u64)]>)> {
        self.dirty_ssbos.take_whole_page_reports_to_narrow(
            phys_ranges,
            only_for_sibling_bytes,
            reason,
        )
    }

    /// Returns `true` if any GPU-dirty resident SSBO overlaps `phys_ranges` at 4 KiB page
    /// granularity (used for writes and host fault handling).
    #[must_use]
    pub fn overlaps_dirty_ssbo_phys_ranges(&self, phys_ranges: &[(u64, u64)]) -> bool {
        self.dirty_ssbos.overlaps_phys(phys_ranges)
    }

    /// Classifies `phys_ranges` against dirty SSBOs/reports and in-flight landings under at most
    /// one mutex acquisition for non-blocking render condition reads.
    #[inline]
    #[must_use]
    pub fn classify_dirty_ssbo_report_overlap(
        &self,
        phys_ranges: &[(u64, u64)],
    ) -> super::dirty_ssbo::ReportPhysOverlap {
        self.dirty_ssbos.classify_report_phys_overlap(phys_ranges)
    }

    /// Returns `true` if `phys_ranges` overlaps an in-flight landing, any non-report GPU-dirty
    /// SSBO's exact written bytes, or a report record with pending CPU write overlays.
    #[must_use]
    pub fn overlaps_dirty_non_report_ssbo_or_in_flight(&self, phys_ranges: &[(u64, u64)]) -> bool {
        self.dirty_ssbos
            .overlaps_non_report_exact_phys_or_in_flight(phys_ranges)
    }

    /// Returns `true` if `phys_ranges` overlaps the exact written byte spans of any active GPU
    /// `ZPass` report page.
    #[must_use]
    pub fn overlaps_dirty_report_exact_phys(&self, phys_ranges: &[(u64, u64)]) -> bool {
        self.dirty_ssbos.overlaps_report_exact_phys(phys_ranges)
    }

    /// Whether another thread is bringing bytes of `phys_ranges` to memory. Ask this after the
    /// questions about what the GPU still has, and before memory is read.
    #[inline]
    #[must_use]
    pub fn another_thread_lands_ssbos(&self, phys_ranges: &[(u64, u64)]) -> bool {
        self.dirty_ssbos.another_thread_lands(phys_ranges)
    }

    /// Returns `true` if `phys_ranges` overlaps the exact compute-written byte spans of any
    /// GPU-dirty resident SSBO (used for read-only bus accesses to avoid sub-page false sharing).
    #[inline]
    #[must_use]
    pub fn overlaps_dirty_ssbo_exact_phys_ranges(&self, phys_ranges: &[(u64, u64)]) -> bool {
        self.dirty_ssbos.overlaps_exact_phys(phys_ranges)
    }

    /// Marks every `Pending` item in `items` overlapping a dirty resident surface or exact
    /// compute-written SSBO bytes as `Skipped`, locking each index at most once for the batch.
    pub fn mark_overlaps_dirty_hot_batch(
        &self,
        env_min: u64,
        env_max: u64,
        items: &mut [viberden_gpu_core::maxwell::HotPageDiffItem<'_>],
    ) {
        if items.is_empty() || env_min >= env_max {
            return;
        }
        if self.dirty_surfaces.count() > 0 {
            self.dirty_surfaces
                .mark_overlaps_hot_batch(env_min, env_max, items);
        }
        if self.dirty_ssbos.count() > 0 {
            self.dirty_ssbos
                .mark_overlaps_exact_phys_hot_batch(env_min, env_max, items);
        }
    }

    /// Returns `(allowed_future_producer_ids, earliest_future_op_seq)` for an `ImageStage`
    /// clean-surface watch at `cur_op`, or `None` if an in-flight landing or pre-`cur_op` SSBO
    /// write overlaps `phys_ranges`.
    #[must_use]
    pub fn future_ssbo_producers_for_image_read(
        &self,
        cur_op: u64,
        phys_ranges: &[(u64, u64)],
    ) -> Option<(Vec<u64>, Option<u64>)> {
        self.dirty_ssbos
            .future_ssbo_producers_for_image_read(cur_op, phys_ranges)
    }

    /// Returns `true` iff every range in `ranges` resides on an active dirty SSBO page (with no
    /// dirty resident surface sharing the page and no early landing active) and does not overlap
    /// any exact compute-written byte span, allowing a sub-page CPU read to bypass GPU landing.
    #[must_use]
    pub fn try_bypass_cpu_read(&self, ranges: &[(u64, u64)]) -> bool {
        if ranges.is_empty() || self.dirty_ssbos.count() == 0 {
            return false;
        }
        if self.dirty_surfaces.count() > 0 {
            let mut page_ranges = [(0u64, 0u64); 8];
            if let Some(slot_slice) = page_ranges.get_mut(..ranges.len()) {
                for (dst, &(pa, len)) in slot_slice.iter_mut().zip(ranges.iter()) {
                    let pg_start = pa & !0xFFF;
                    let pg_end = pa.saturating_add(len).saturating_add(0xFFF) & !0xFFF;
                    *dst = (pg_start, pg_end.saturating_sub(pg_start));
                }
                if self.dirty_surfaces.overlaps(slot_slice) {
                    return false;
                }
            } else {
                let heap_pages: Vec<(u64, u64)> = ranges
                    .iter()
                    .map(|&(pa, len)| {
                        let pg_start = pa & !0xFFF;
                        let pg_end = pa.saturating_add(len).saturating_add(0xFFF) & !0xFFF;
                        (pg_start, pg_end.saturating_sub(pg_start))
                    })
                    .collect();
                if self.dirty_surfaces.overlaps(&heap_pages) {
                    return false;
                }
            }
        }
        self.dirty_ssbos.can_bypass_exact_read(ranges)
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
        if let &[(pa, bytes)] = writes {
            if bytes.is_empty() {
                return false;
            }
            if self.dirty_surfaces.count() > 0
                && self.dirty_surfaces.overlaps(&[(pa, bytes.len() as u64)])
            {
                self.dirty_ssbos
                    .overlay_fallbacks
                    .fetch_add(1, Ordering::Relaxed);
                return false;
            }
            return self.dirty_ssbos.try_record_overlays(writes);
        }
        if self.dirty_surfaces.count() == 0 {
            if writes.iter().all(|&(_, bytes)| bytes.is_empty()) {
                return false;
            }
            return self.dirty_ssbos.try_record_overlays(writes);
        }
        let mut stack_ranges = [(0u64, 0u64); 8];
        if writes.len() <= stack_ranges.len() {
            let mut n = 0usize;
            for &(pa, bytes) in writes {
                if !bytes.is_empty()
                    && let Some(slot) = stack_ranges.get_mut(n)
                {
                    *slot = (pa, bytes.len() as u64);
                    n = n.saturating_add(1);
                }
            }
            let Some(ranges) = stack_ranges.get(..n) else {
                return false;
            };
            if ranges.is_empty() {
                return false;
            }
            if self.dirty_surfaces.overlaps(ranges) {
                self.dirty_ssbos
                    .overlay_fallbacks
                    .fetch_add(1, Ordering::Relaxed);
                return false;
            }
            return self.dirty_ssbos.try_record_overlays(writes);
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

    /// Lands all GPU-dirty resident SSBOs whose physical backing overlaps `phys_ranges`. The caller
    /// commits the changed spans to guest RAM and disarms the producer ownership on `phys_ranges`.
    pub fn readback_overlapping_dirty_ssbos(
        &self,
        by: &'static str,
        phys_ranges: &[(u64, u64)],
        from_host: bool,
    ) -> Result<LandedSsbos, GpuExecError> {
        let start = Instant::now();
        let taken = self.dirty_ssbos.take_overlapping_phys(phys_ranges);
        let written = taken.written();
        let label = if by == "gpu write" && !taken.records.is_empty() {
            classify_gpu_write_overlap(&taken.records, phys_ranges)
        } else {
            by
        };
        let landed = self.readback_dirty_ssbo_records(taken, from_host);
        self.count_buffer_landing(label, phys_ranges, written, start);
        landed
    }

    /// Waits until the GPU wrote the buffers on these pages, and has the worker bring them to memory
    /// as far as no command wrote to them again.
    ///
    /// For a guest access before its landing, which is still needed. The landing keeps commands from
    /// running, and would do so for the whole wait. Here nothing leaves the index, so commands may
    /// run meanwhile.
    pub fn wait_for_dirty_ssbos(&self, phys_ranges: &[(u64, u64)]) -> bool {
        let start = Instant::now();
        let there = self.dirty_ssbos.look_at_phys(phys_ranges);
        if there.records.is_empty() {
            return false;
        }
        // Flush any queued async compute dispatches / ZPass reports before sending `LandSsbosEarly`
        // so the synchronous wait cannot overtake the command that wrote `phys_ranges`.
        let _ = self.pending_async.flush_with_shared_tx(&self.worker_tx);
        let worker = self
            .worker_tx
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .clone();
        let copies = there.early_copies();
        let min_write_seq = there
            .records
            .iter()
            .map(super::dirty_records::DirtySsboRecord::write_seq)
            .max()
            .unwrap_or(0);
        let use_urgent =
            self.has_early_ssbo_lander.load(Ordering::Acquire) && min_write_seq > 0;
        if let Some(worker) = worker {
            if use_urgent {
                let mut cur_min_wseq = min_write_seq;
                let mut settled = false;
                for pass in 0..3_u8 {
                    let (reply_tx, reply_rx) = mpsc::sync_channel(1);
                    let req_id = self.urgent_early_land.push(
                        copies.clone(),
                        cur_min_wseq,
                        reply_tx,
                    );
                    if pass == 0 {
                        if worker.send(WorkerMsg::WakeUrgentEarlyLand(req_id)).is_err() {
                            settled = true;
                            break;
                        }
                    } else if matches!(
                        worker.try_send(WorkerMsg::WakeUrgentEarlyLand(req_id)),
                        Err(mpsc::TrySendError::Disconnected(_))
                    ) {
                        settled = true;
                        break;
                    }
                    match reply_rx.recv() {
                        Ok(super::worker::UrgentLandReply::Done) | Err(_) => {
                            settled = true;
                            break;
                        }
                        Ok(super::worker::UrgentLandReply::WaitFence {
                            dev,
                            semaphore,
                            fence,
                        }) => {
                            let alive = self
                                .urgent_early_land
                                .session_alive
                                .read()
                                .unwrap_or_else(PoisonError::into_inner);
                            if *alive {
                                let _ = crate::cmd_ops::wait_timeline_semaphore_raw(
                                    &dev,
                                    semaphore,
                                    viberden_types::GpuFenceSeq::new(fence),
                                );
                            }
                            drop(alive);
                            cur_min_wseq = 0;
                        }
                    }
                }
                if !settled {
                    let (reply, done) = mpsc::sync_channel(1);
                    if worker
                        .send(WorkerMsg::LandSsbosEarly(Box::new(
                            super::worker::LandSsbosEarlyMsg { copies, reply },
                        )))
                        .is_ok()
                    {
                        let _ = done.recv();
                    }
                }
            } else {
                let (reply, done) = mpsc::sync_channel(1);
                if worker
                    .send(WorkerMsg::LandSsbosEarly(Box::new(
                        super::worker::LandSsbosEarlyMsg { copies, reply },
                    )))
                    .is_ok()
                {
                    // Without a worker the landing fails, and says so.
                    let _ = done.recv();
                }
            }
        }
        self.note_reads(&there.asked);
        self.count_buffer_landing("guest wait", phys_ranges, there.written(), start);
        true
    }

    /// `readback_eager=history` copies these pieces back early from now on.
    fn note_reads(&self, pieces: &[u64]) {
        if super::dirty_ssbo::SpeculativeRead::is_active() {
            return;
        }
        for &piece in pieces {
            self.dirty_ssbos.record_read_history(piece);
        }
    }

    /// Records whether an 8-byte compute pointer read landed identical bytes from GPU.
    pub fn record_compute_ptr8_diff(&self, same: bool) {
        if same {
            self.perf.compute_ptr8_same.fetch_add(1, Ordering::Relaxed);
        } else {
            self.perf.compute_ptr8_diff.fetch_add(1, Ordering::Relaxed);
        }
    }

    fn count_buffer_landing(
        &self,
        by: &'static str,
        phys_ranges: &[(u64, u64)],
        written: Option<WrittenBytes>,
        start: Instant,
    ) {
        if let Some(written) = written {
            if by == "gpu read(draw)"
                && (0xfd000..=0xfe000).contains(&written.bytes)
                && let Some(&(pa, _)) = phys_ranges.first()
            {
                let _ = self.perf.first_pa_draw_fd200.compare_exchange(
                    0,
                    pa,
                    Ordering::Relaxed,
                    Ordering::Relaxed,
                );
            }
            let landings = &self.perf.buffer_landings;
            landings.record(by, phys_ranges, written, start.elapsed());
        }
    }

    /// Lands all GPU-dirty resident SSBOs whose exact compute-written byte spans overlap
    /// `phys_ranges` (read-only bus path).
    pub fn readback_overlapping_dirty_ssbos_exact(
        &self,
        by: &'static str,
        phys_ranges: &[(u64, u64)],
    ) -> Result<LandedSsbos, GpuExecError> {
        let start = Instant::now();
        let taken = self.dirty_ssbos.take_overlapping_exact_phys(phys_ranges);
        if by == "gpu read(ssbo_ptr)"
            && let Some(&(pa, len)) = phys_ranges.first()
        {
            let read_end = pa.saturating_add(len);
            for rec in &taken.records {
                for &(e_start, e_len) in rec.exact_phys_ranges().iter() {
                    let e_end = e_start.saturating_add(e_len);
                    if pa < e_end && e_start < read_end {
                        self.perf.record_ssbo_ptr_overlap(
                            pa.saturating_sub(e_start),
                            e_len,
                            rec.write_bounded,
                        );
                    }
                }
            }
        }
        let written = taken.written();
        let landed = self.readback_dirty_ssbo_records(taken, false);
        self.count_buffer_landing(by, phys_ranges, written, start);
        landed
    }

    fn readback_dirty_ssbo_records(
        &self,
        taken: TakenSsbos,
        from_host: bool,
    ) -> Result<LandedSsbos, GpuExecError> {
        self.readback_dirty_ssbo_records_at(taken, from_host, None)
    }

    fn readback_dirty_ssbo_records_at(
        &self,
        taken: TakenSsbos,
        from_host: bool,
        cutoff_op_seq: Option<u64>,
    ) -> Result<LandedSsbos, GpuExecError> {
        let _traced = viberden_frame_trace::span(viberden_frame_trace::Kind::SsboReadback, 0);
        let parts = taken.parts();
        // On every early return the landing ends after its records are back in the index.
        let TakenSsbos {
            records: matched,
            keep_producer,
            asked,
            in_flight,
        } = taken;
        if matched.is_empty() {
            return Ok(LandedSsbos {
                entries: Vec::new(),
                in_flight,
                dirty_ssbos: Arc::clone(&self.dirty_ssbos),
            });
        }
        if from_host {
            self.dirty_ssbos.host_lands.fetch_add(1, Ordering::Relaxed);
        } else {
            self.dirty_ssbos.bus_lands.fetch_add(1, Ordering::Relaxed);
        }
        if let Err(err) = self.pending_async.flush_with_shared_tx(&self.worker_tx) {
            self.dirty_ssbos
                .restore_taken_records(matched, &keep_producer);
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
            self.dirty_ssbos
                .restore_taken_records(matched, &keep_producer);
            return Err(GpuExecError::InvalidSurface("vk_worker_disconnected"));
        };
        let (reply_tx, reply_rx) = mpsc::sync_channel(1);
        if tx
            .send(WorkerMsg::ReadbackDirtySsbos(Box::new(
                super::worker::ReadbackDirtySsbosMsg {
                    parts: Some(parts),
                    reply: reply_tx,
                },
            )))
            .is_err()
        {
            self.dirty_ssbos
                .restore_taken_records(matched, &keep_producer);
            return Err(GpuExecError::InvalidSurface("vk_worker_disconnected"));
        }
        let super::worker::DirtySsbosReadback {
            readbacks: diffs,
            applied_overlay_patch_seq,
        } = match reply_rx.recv() {
            Ok(Ok(reply)) => reply,
            Ok(Err(err)) => {
                self.dirty_ssbos
                    .restore_taken_records(matched, &keep_producer);
                return Err(vk_err_to_exec_err(&err));
            }
            Err(_) => {
                self.dirty_ssbos
                    .restore_taken_records(matched, &keep_producer);
                return Err(GpuExecError::InvalidSurface("vk_worker_disconnected"));
            }
        };
        self.note_reads(&asked);
        let taken = TakenSsbos {
            records: matched,
            keep_producer,
            asked,
            in_flight,
        };
        Ok(self.with_overlays(taken, &diffs, applied_overlay_patch_seq, cutoff_op_seq))
    }

    /// Ends what buffers owe of `overwritten`, for a command that writes every byte there. Nobody
    /// waits for the GPU, and the caller commits the rest: what the CPU wrote over those buffers.
    pub(super) fn drop_overwritten_ssbos(&self, overwritten: &[(u64, u64)]) -> LandedSsbos {
        let taken = self.dirty_ssbos.take_overwritten(overwritten);
        self.perf.overwritten_buffers.fetch_add(
            u64::try_from(taken.records.len()).unwrap_or(u64::MAX),
            Ordering::Relaxed,
        );
        self.with_overlays(taken, &[], 0, None)
    }

    /// What goes to memory of the buffers `taken`: the bytes `from_gpu`, listed by content id, and
    /// what the CPU wrote over them that the GPU did not have yet.
    fn with_overlays(
        &self,
        taken: TakenSsbos,
        from_gpu: &[(u64, BytesAt)],
        applied_overlay_patch_seq: u64,
        cutoff_op_seq: Option<u64>,
    ) -> LandedSsbos {
        let TakenSsbos {
            records: matched,
            keep_producer,
            in_flight,
            ..
        } = taken;
        let effective_cutoff = cutoff_op_seq.or_else(super::dirty_ssbo::current_image_op_seq);
        let undo_journal = effective_cutoff.and_then(|_| {
            self.undo_journal
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .clone()
        });
        let mut out = Vec::with_capacity(matched.len());
        for (idx, rec) in matched.iter().enumerate() {
            let gpu_spans = from_gpu
                .iter()
                .find(|(cid, _)| *cid == rec.content_id)
                .map_or_else(Vec::new, |(_, s)| s.clone());
            let spans = if effective_cutoff.is_some() {
                merge_record_overlays_at(
                    gpu_spans,
                    rec,
                    applied_overlay_patch_seq,
                    effective_cutoff,
                    undo_journal.as_deref(),
                )
            } else {
                merge_record_overlays(gpu_spans, rec, applied_overlay_patch_seq)
            };
            out.push(LandedSsbo {
                producer_id: ssbo_producer_id(rec.content_id),
                entry_base: rec.entry_base,
                phys_segments: Arc::clone(rec.phys_segments()),
                spans,
                keep_producer: keep_producer.get(idx).copied().unwrap_or(false),
            });
        }
        LandedSsbos {
            entries: out,
            in_flight,
            dirty_ssbos: Arc::clone(&self.dirty_ssbos),
        }
    }

    /// Returns `true` if any dirty resident surface overlaps `phys_ranges` (fast bbox pre-check).
    #[inline]
    #[must_use]
    pub fn overlaps_dirty_phys_ranges(&self, phys_ranges: &[(u64, u64)]) -> bool {
        self.dirty_surfaces.overlaps(phys_ranges)
    }

    /// Puts a copy of the live resident Color RT matching `phys_ranges` in the queue of the GPU,
    /// without clearing `dirty_on_gpu` or landing to guest RAM. Whoever shows the picture waits for
    /// it; the guest may draw over its image right away.
    pub fn copy_resident_for_present(
        &self,
        mut phys_ranges: Vec<(u64, u64)>,
        width: u32,
        height: u32,
        crop: Option<[u32; 4]>,
        flip_v: bool,
        force_opaque_alpha: bool,
    ) -> Result<Option<PresentCopy>, VkBackendError> {
        join_phys_ranges(&mut phys_ranges);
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
        tx.send(WorkerMsg::CopyForPresent(Box::new(
            super::worker::CopyForPresentMsg {
                phys_ranges,
                width,
                height,
                crop,
                flip_v,
                force_opaque_alpha,
                reply: reply_tx,
            },
        )))
        .map_err(|_| VkBackendError::RecorderStateViolation("vk_worker_disconnected"))?;
        reply_rx
            .recv()
            .map_err(|_| VkBackendError::RecorderStateViolation("vk_worker_disconnected"))?
    }

    /// Whether the CPU may find any image that the GPU owns in a copy.
    #[must_use]
    pub fn has_cpu_copies(&self) -> bool {
        self.cpu_copies.any()
    }

    /// Reads bytes of an image that the GPU owns from a copy of what `written` left there. Neither
    /// waits nor brings the image back.
    #[must_use]
    pub fn read_cpu_copy(
        &self,
        image_id: u64,
        written: WorkSeq,
        paddr: u64,
        dst: &mut [u8],
    ) -> bool {
        self.cpu_copies.read(image_id, written, paddr, dst)
    }

    /// Waits for the copy of what `written` left in an image, if one is on its way, and tells
    /// whether it is there.
    #[must_use]
    pub fn wait_for_cpu_copy(&self, image_id: u64, written: WorkSeq) -> bool {
        self.cpu_copies.wait(image_id, written)
    }

    /// Records a bus-initiated dirty-surface landing for perf diagnostics.
    pub fn record_bus_land_call(&self) {
        self.perf.land_bus_calls.fetch_add(1, Ordering::Relaxed);
    }

    pub fn record_host_land_call(&self) {
        self.perf.land_host_calls.fetch_add(1, Ordering::Relaxed);
    }

    /// Records a `DataStage` wait on an in-flight `ImageStage` write (Rule 2).
    pub fn record_d2i_img_write_wait(&self, waited_ns: u64) {
        self.perf
            .d2i_img_write_waits
            .fetch_add(1, Ordering::Relaxed);
        self.perf
            .d2i_img_write_wait_ns
            .fetch_add(waited_ns, Ordering::Relaxed);
    }

    /// Records a GPU-bus read hitting a dirty resident surface (Stage 0 `Dados ∥ Imagens` gate).
    pub fn record_d2i_data_on_dirty_surf(&self, is_image_stage: bool) {
        if !self.perf.timing_enabled() {
            return;
        }
        self.perf
            .d2i_any_bus_on_dirty_surf
            .fetch_add(1, Ordering::Relaxed);
        if !is_image_stage {
            self.perf
                .d2i_data_on_dirty_surf
                .fetch_add(1, Ordering::Relaxed);
        }
    }

    /// Returns whether `image_to_buffer=forget` is enabled for this handle.
    #[must_use]
    pub const fn forgets_leftovers_enabled(&self) -> bool {
        self.forgets_leftovers
    }

    /// Lock-free check for whether any dirty `SurfaceOrigin::Leftover` overlaps `phys_ranges`.
    #[must_use]
    pub fn overlaps_dirty_leftovers(&self, phys_ranges: &[(u64, u64)]) -> bool {
        self.dirty_surfaces.overlaps_leftovers(phys_ranges)
    }

    /// Attempts to forget dirty leftover/partial surfaces overlapping `phys_ranges` without
    /// draining `ImageStage`: invokes `blocking_op(extent)` to check whether any queued
    /// `ImageStage` write overlaps the full owned extent of matched leftovers. Returns
    /// `Ok((forgotten, op_opt))` on success, `Err(Some(op_seq))` when blocked by a specific
    /// queued op `op_seq`, or `Err(None)` when an unsent leftover pre-mark overlaps `phys_ranges`.
    #[expect(
        clippy::type_complexity,
        reason = "returns prepared forget result or optional blocking op sequence"
    )]
    pub fn try_prepare_in_order_forget_leftovers_or_wait<F>(
        &self,
        phys_ranges: &[(u64, u64)],
        blocking_op: F,
    ) -> Result<
        (
            crate::maxwell_3d::ForgottenLeftovers,
            Option<super::data_image_split::ImageOp>,
        ),
        Option<u64>,
    >
    where
        F: FnOnce(&[(u64, u64)]) -> Option<u64>,
    {
        if !self.forgets_leftovers || !self.dirty_surfaces.overlaps_leftovers(phys_ranges) {
            return Ok((crate::maxwell_3d::ForgottenLeftovers::default(), None));
        }
        let (forget_seq, target_ids, forgotten) = self
            .dirty_surfaces
            .try_forget_leftovers_in_order_or_wait(phys_ranges, blocking_op)?;
        if forgotten.is_empty() || forget_seq == 0 {
            return Ok((forgotten, None));
        }
        self.perf
            .forgotten_leftovers
            .fetch_add(forgotten.total_count(), Ordering::Relaxed);
        let op = super::data_image_split::ImageOp::forget_leftovers(
            super::worker::ForgetLeftoversAsyncMsg {
                forget_seq,
                target_ids,
                phys_ranges: phys_ranges.to_vec(),
                expected: forgotten.clone(),
            },
        );
        Ok((forgotten, Some(op)))
    }

    /// Attempts to forget dirty leftover/partial surfaces overlapping `phys_ranges` without
    /// draining `ImageStage`: verifies via `extent_safe` that no queued `ImageStage` write
    /// overlaps the full owned extent of any matched leftover, updates `DirtySurfaceIndex`, and
    /// returns an in-order [`super::data_image_split::ImageOp`] for the caller to enqueue behind
    /// earlier `ImageStage` ops (so earlier GPU reads still see the leftover intact). Returns
    /// `None` when a pre-mark is unsent or `extent_safe` fails (caller drains `ImageStage`).
    pub fn try_prepare_in_order_forget_leftovers<F>(
        &self,
        phys_ranges: &[(u64, u64)],
        extent_safe: F,
    ) -> Option<(
        crate::maxwell_3d::ForgottenLeftovers,
        Option<super::data_image_split::ImageOp>,
    )>
    where
        F: FnOnce(&[(u64, u64)]) -> bool,
    {
        self.try_prepare_in_order_forget_leftovers_or_wait(phys_ranges, |extent| {
            if extent_safe(extent) { None } else { Some(0) }
        })
        .ok()
    }

    /// With `image_to_buffer=forget`, ends what the leftovers (and trimmed partial surfaces) on
    /// `phys_ranges` owe, without waiting for the GPU, and tells which images were discarded or
    /// trimmed. Guest memory keeps the bytes from before they were drawn, and the caller has to
    /// update the page ledger accordingly.
    pub fn forget_leftovers(
        &self,
        phys_ranges: &[(u64, u64)],
    ) -> Result<crate::maxwell_3d::ForgottenLeftovers, GpuExecError> {
        if !self.forgets_leftovers || !self.dirty_surfaces.overlaps_leftovers(phys_ranges) {
            return Ok(crate::maxwell_3d::ForgottenLeftovers::default());
        }
        // Fast path: when all overlapping leftovers are already published by `VulkanWorker` (no
        // overlapping in-flight pre-mark), compute the exact discard/trim locally on `gpu-back`,
        // update `DirtySurfaceIndex`, and notify `VulkanWorker` asynchronously without stalling.
        if let Some((forget_seq, target_ids, forgotten)) =
            self.dirty_surfaces.try_forget_leftovers_async(phys_ranges)
        {
            if !forgotten.is_empty() && forget_seq != 0 {
                let tx = self
                    .worker_tx
                    .lock()
                    .unwrap_or_else(PoisonError::into_inner)
                    .clone();
                if let Some(tx) = tx {
                    let expected = forgotten.clone();
                    let _ = self.pending_async.flush_and_send_with_hooks(
                        &tx,
                        || {},
                        WorkerMsg::ForgetLeftoversAsync(Box::new(
                            super::worker::ForgetLeftoversAsyncMsg {
                                forget_seq,
                                target_ids,
                                phys_ranges: phys_ranges.to_vec(),
                                expected,
                            },
                        )),
                        || {
                            self.dirty_surfaces
                                .publish_mirror_forget(forget_seq, forgotten.clone());
                        },
                    );
                }
                self.perf
                    .forgotten_leftovers
                    .fetch_add(forgotten.total_count(), Ordering::Relaxed);
            }
            return Ok(forgotten);
        }
        let tx = self
            .worker_tx
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .clone();
        let (reply, forgotten) = mpsc::sync_channel(1);
        let phys_ranges = phys_ranges.to_vec();
        if tx.is_none_or(|tx| {
            self.pending_async
                .flush_and_send_with_hooks(
                    &tx,
                    || {},
                    WorkerMsg::ForgetLeftovers(Box::new(super::worker::ForgetLeftoversMsg {
                        phys_ranges,
                        reply,
                    })),
                    || {},
                )
                .is_err()
        }) {
            return Ok(crate::maxwell_3d::ForgottenLeftovers::default());
        }
        let forgotten = forgotten
            .recv()
            .map_err(|_| GpuExecError::InvalidSurface("vk_worker_disconnected"))?;
        self.perf
            .forgotten_leftovers
            .fetch_add(forgotten.total_count(), Ordering::Relaxed);
        Ok(forgotten)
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
        self.land_filtered_with("", Some(phys_ranges.to_vec()), commit, None)
    }

    /// Lands all dirty resident surfaces whose physical backing overlaps `phys_ranges`,
    /// committing guest writes via `commit` and renewing RO tracking via `rearm` (`#381 [O2]`).
    /// `by` tells in the log who wanted the memory.
    pub fn land_overlapping_phys_ranges_with_rearm(
        &self,
        by: &'static str,
        phys_ranges: &[(u64, u64)],
        commit: &mut ResidentLandCommitFn<'_>,
        rearm: &mut ResidentRearmFn<'_>,
    ) -> Result<u64, GpuExecError> {
        if phys_ranges.is_empty() || !self.dirty_surfaces.overlaps(phys_ranges) {
            return Ok(0);
        }
        self.land_filtered_with(by, Some(phys_ranges.to_vec()), commit, Some(rearm))
    }

    /// Lands all dirty resident surfaces to guest RAM via `commit(image_id, writes, still_current)`.
    pub fn land_all_dirty_surfaces_with(
        &self,
        commit: &mut ResidentLandCommitFn<'_>,
    ) -> Result<u64, GpuExecError> {
        if self.dirty_surface_count() == 0 {
            return Ok(0);
        }
        self.land_filtered_with("", None, commit, None)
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
        self.land_filtered_with("", None, commit, Some(rearm))
    }

    pub(super) fn count_texture_landing(
        &self,
        tic: &TicDescriptor,
        lookup: &ResidentTexLookupCtx<'_>,
        phys_ranges: &[(u64, u64)],
    ) {
        self.perf.land_tic_calls.fetch_add(1, Ordering::Relaxed);
        self.perf.image_landings.record_texture(
            tic,
            lookup.surfaces,
            phys_ranges,
            lookup.through_memory,
        );
    }

    pub(super) fn count_target_landing(
        &self,
        target: &ResidentSurfaceKey,
        surfaces: Surfaces<'_, '_>,
        why: &'static str,
    ) {
        self.perf.land_pre_calls.fetch_add(1, Ordering::Relaxed);
        self.perf
            .image_landings
            .record_target(target, surfaces, why);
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
        by: &'static str,
        phys_ranges: Option<Vec<(u64, u64)>>,
        commit: &mut ResidentLandCommitFn<'_>,
        rearm: Option<&mut ResidentRearmFn<'_>>,
    ) -> Result<u64, GpuExecError> {
        let _traced = viberden_frame_trace::span(viberden_frame_trace::Kind::Landing, 0);
        let t_land = self.perf.start_timer();
        self.perf.vk_land_calls.fetch_add(1, Ordering::Relaxed);
        let res = self.land_filtered_with_inner(by, phys_ranges, commit, rearm);
        Vk3dPerfAtomics::add_ns_opt(&self.perf.vk_land_ns, t_land);
        res
    }

    fn land_filtered_with_inner(
        &self,
        by: &'static str,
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
        // Only the guest's own accesses renew the tracking of what they touched.
        let guest_access = phys_ranges.clone().filter(|_| rearm.is_some());
        let (reply_tx, reply_rx) = mpsc::sync_channel(1);
        if tx
            .send(WorkerMsg::ReadbackDirtySurfaces(Box::new(
                super::worker::ReadbackDirtySurfacesMsg {
                    phys_ranges,
                    reply: reply_tx,
                },
            )))
            .is_err()
        {
            return Ok(0);
        }
        let readbacks = reply_rx
            .recv()
            .map_err(|_| GpuExecError::InvalidSurface("vk_worker_disconnected"))?
            .map_err(|e| vk_err_to_exec_err(&e))?;
        if let Some(ranges) = guest_access.filter(|_| !readbacks.is_empty()) {
            for rb in &readbacks {
                if rb.origin == crate::resident_surfaces::SurfaceOrigin::Leftover
                    && rb.key.width == 4096
                    && rb.key.height == 113
                    && let Some(&(pa, _)) = rb.key.phys_ranges.first()
                {
                    let _ = self.perf.first_pa_4096x113.compare_exchange(
                        0,
                        pa,
                        Ordering::Relaxed,
                        Ordering::Relaxed,
                    );
                }
            }
            self.perf.image_landings.record_access(
                by,
                readbacks.iter().map(|rb| (&rb.key, rb.origin)),
                &ranges,
            );
            if by == CPU_READ {
                for rb in &readbacks {
                    self.cpu_copies.want(&rb.key);
                }
            }
        }

        let mut landed = 0u64;
        for rb in readbacks {
            let packed = PackedSurface::new(&rb, self.turing_gob_swap)?;
            let writes = packed.writes();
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
                let (fresh_page_stamps, fresh_region_write_epoch) = if rb.owned_rows.is_none()
                    && let Some(rearm_fn) = rearm.as_deref_mut()
                {
                    let (stamps, epoch) = rearm_fn(&rb.key.phys_ranges);
                    (Arc::from(stamps), epoch)
                } else {
                    (Arc::from([]), None)
                };
                let (clean_tx, clean_rx) = mpsc::sync_channel(1);
                if tx
                    .send(WorkerMsg::MarkSurfaceClean(Box::new(
                        super::worker::MarkSurfaceCleanMsg {
                            image_id: rb.image_id,
                            expected_producer_gen: rb.producer_gen,
                            fresh_page_stamps,
                            fresh_region_write_epoch,
                            reply: clean_tx,
                        },
                    )))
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

fn classify_gpu_write_overlap(
    records: &[super::dirty_records::DirtySsboRecord],
    phys_ranges: &[(u64, u64)],
) -> &'static str {
    let mut any_exact = false;
    let mut any_overlap = false;
    let mut all_covered = true;
    for rec in records {
        for &(e_start, e_len) in rec.exact_phys_ranges().iter() {
            if e_len == 0 {
                continue;
            }
            any_exact = true;
            let e_end = e_start.saturating_add(e_len);
            let mut covered_to = e_start;
            for &(w_start, w_len) in phys_ranges {
                if w_len == 0 {
                    continue;
                }
                let w_end = w_start.saturating_add(w_len);
                if w_start < e_end && e_start < w_end {
                    any_overlap = true;
                }
                if w_start <= covered_to && w_end > covered_to {
                    covered_to = w_end.min(e_end);
                }
            }
            if covered_to < e_end {
                all_covered = false;
            }
        }
    }
    if !any_exact || !any_overlap {
        "gpu write (same_page)"
    } else if all_covered {
        "gpu write (covers)"
    } else {
        "gpu write (partial)"
    }
}

#[cfg(test)]
mod overlap_tests {
    use super::super::dirty_ssbo::DirtySsboIndex;
    use super::classify_gpu_write_overlap;

    #[test]
    fn classify_gpu_write_overlap_distinguishes_same_page_covers_and_partial() {
        let index = DirtySsboIndex::default();
        // 4 KiB page at paddr 0x10000 with exact dirty bytes [0x10030..0x1003C) (12 bytes).
        index.insert_dirty_spans(
            0x1_0000,
            1,
            1,
            &[(0, 0x1000)],
            &[(0x30, 0x3C)],
            &[(0, 0x1_0000, 0x1000)],
        );
        let taken = index.look_at_phys(&[(0x1_0000, 0x1000)]);
        assert_eq!(
            classify_gpu_write_overlap(&taken.records, &[(0x1_0100, 0x100)]),
            "gpu write (same_page)"
        );
        assert_eq!(
            classify_gpu_write_overlap(&taken.records, &[(0x1_0000, 0x100)]),
            "gpu write (covers)"
        );
        assert_eq!(
            classify_gpu_write_overlap(&taken.records, &[(0x1_0034, 0x10)]),
            "gpu write (partial)"
        );
    }
}
