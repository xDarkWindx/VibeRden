//! Session performance counters.

use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Mutex, PoisonError};
use std::time::Instant;

use super::texel_buffers::TexelBufferCounts;
use crate::maxwell_3d_sink::{BufferLandings, ImageLandings};
use crate::resident_surfaces::FxHashMap;

/// Trigger reason for a Vulkan `vkQueueSubmit` on `Maxwell3dVkSession`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(usize)]
pub(crate) enum SubmitCause {
    #[cfg_attr(
        not(test),
        expect(
            dead_code,
            reason = "retained for submit-cause telemetry slot alignment"
        )
    )]
    EagerPhase = 0,
    EagerEnd = 1,
    IdleEager = 2,
    IdleOps = 3,
    QuietRep = 4,
    SsboRb = 5,
    ZpassSync = 6,
    SurfRb = 7,
    CpuCopy = 8,
    ListSlot = 9,
    Present = 10,
    BatchCap = 11,
    Other = 12,
}

impl SubmitCause {
    pub(crate) const COUNT: usize = 13;

    pub(crate) const LABELS: [&'static str; Self::COUNT] = [
        "eager_phase",
        "eager_end",
        "idle_eager",
        "idle_ops",
        "quiet_rep",
        "ssbo_rb",
        "zpass_sync",
        "surf_rb",
        "cpu_copy",
        "list_slot",
        "present",
        "batch_cap",
        "other",
    ];
}

#[derive(Debug, Default)]
#[repr(align(64))]
struct CacheLinePad;

/// Single-owner Vulkan 1.3 Maxwell 3D offscreen rendering session consuming `viberden-shader` SPIR-V.
/// Zero-allocation atomic performance counters shared across `VkMaxwell3dSink` and its worker.
///
/// Fields are grouped by writer thread and separated by 64-byte boundaries to prevent false sharing
/// between the read-mostly `timing_enabled` flag, `gpu-back`, and `vk-worker`.
#[derive(Debug, Default)]
#[repr(C)]
pub(crate) struct Vk3dPerfAtomics {
    // --- Read-mostly header ---
    pub(crate) timing_enabled: AtomicBool,
    _pad_header: CacheLinePad,
    // --- gpu-back-written counters & mutexes ---
    pub(crate) draw_ns: AtomicU64,
    pub(crate) clear_ns: AtomicU64,
    pub(crate) rblit_ns: AtomicU64,
    pub(crate) shader_tr_ns: AtomicU64,
    pub(crate) shader_tr_hits: AtomicU64,
    pub(crate) shader_tr_misses: AtomicU64,
    pub(crate) shader_tr_evicts: AtomicU64,
    pub(crate) tex_fetch_ns: AtomicU64,
    pub(crate) bindless_heap_ns: AtomicU64,
    pub(crate) ssbo_fetch_ns: AtomicU64,
    pub(crate) phys_range_ns: AtomicU64,
    pub(crate) phys_range_hits: AtomicU64,
    pub(crate) phys_range_misses: AtomicU64,
    pub(crate) phys_range_clears: AtomicU64,
    pub(crate) res_query_ns: AtomicU64,
    pub(crate) res_query_roundtrips: AtomicU64,
    pub(crate) pre_land_ns: AtomicU64,
    pub(crate) pre_land_evicts: AtomicU64,
    pub(crate) worker_wait_ns: AtomicU64,
    pub(crate) heap_hits: AtomicU64,
    pub(crate) heap_res_hits: AtomicU64,
    pub(crate) heap_misses_mirror: AtomicU64,
    pub(crate) heap_mir_topo: AtomicU64,
    pub(crate) heap_mir_stale: AtomicU64,
    pub(crate) heap_mir_clean: AtomicU64,
    pub(crate) heap_misses_tic: AtomicU64,
    pub(crate) heap_misses_watch: AtomicU64,
    pub(crate) heap_misses_other: AtomicU64,
    pub(crate) ssbo_ro_hits: AtomicU64,
    pub(crate) ssbo_ro_misses: AtomicU64,
    pub(crate) ssbo_ro_miss_no_cover: AtomicU64,
    pub(crate) ssbo_ro_miss_mapping: AtomicU64,
    pub(crate) ssbo_ro_miss_arm_fail: AtomicU64,
    pub(crate) ssbo_ro_miss_unarmed: AtomicU64,
    pub(crate) ssbo_ro_miss_set_aside: AtomicU64,
    pub(crate) ssbo_rw_count: AtomicU64,
    /// Storage buffers bound as zeros because nothing is mapped at their address. Always counted.
    pub(crate) unmapped_ssbos: AtomicU64,
    pub(crate) land_pre_calls: AtomicU64,
    /// Images that took their bytes from others on the GPU.
    pub(crate) hand_overs: AtomicU64,
    /// Subset of `hand_overs` completed via zero-copy in-place trim (no GPU copy or leftovers).
    pub(crate) in_place_trims: AtomicU64,
    /// Pages of reports that reached memory before somebody asked, and offers that came too late or
    /// had something in the way.
    pub(crate) report_pages_landed_early: AtomicU64,
    pub(crate) report_pages_left: AtomicU64,
    pub(crate) early_land_batches: AtomicU64,
    pub(crate) early_land_items: AtomicU64,
    pub(crate) tex_memo_hits: AtomicU64,
    pub(crate) tex_memo_miss_absent: AtomicU64,
    pub(crate) tex_memo_miss_base: AtomicU64,
    pub(crate) tex_memo_miss_surfaces: AtomicU64,
    pub(crate) tex_memo_miss_ssbo: AtomicU64,
    pub(crate) tex_memo_miss_coherent: AtomicU64,
    pub(crate) tex_memo_slow_res: AtomicU64,
    pub(crate) tex_memo_slow_coherent: AtomicU64,
    pub(crate) fast_res_hits: AtomicU64,
    pub(crate) fast_res_misses: AtomicU64,
    pub(crate) fast_stat_hits: AtomicU64,
    pub(crate) fast_stat_miss_epochs: AtomicU64,
    pub(crate) fast_stat_miss_ssbo: AtomicU64,
    pub(crate) fast_stat_miss_fp: AtomicU64,
    pub(crate) fast_stat_miss_dirty: AtomicU64,
    pub(crate) resolve_tic_calls: AtomicU64,
    pub(crate) cbuf_memo_hits: AtomicU64,
    pub(crate) cbuf_memo_misses: AtomicU64,
    pub(crate) geom_memo_hits: AtomicU64,
    pub(crate) geom_memo_misses: AtomicU64,
    pub(crate) draw_ssbo_memo_hits: AtomicU64,
    pub(crate) draw_ssbo_memo_misses: AtomicU64,
    pub(crate) land_tic_calls: AtomicU64,
    pub(crate) image_landings: ImageLandings,
    pub(crate) buffer_landings: BufferLandings,
    pub(crate) texel_buffers: TexelBufferCounts,
    pub(crate) land_rblit_calls: AtomicU64,
    pub(crate) land_bus_calls: AtomicU64,
    pub(crate) land_host_calls: AtomicU64,
    pub(crate) draw_pre_ns: AtomicU64,
    pub(crate) draw_sh_ns: AtomicU64,
    pub(crate) draw_cbuf_ns: AtomicU64,
    pub(crate) draw_simg_ns: AtomicU64,
    pub(crate) draw_geom_ns: AtomicU64,
    pub(crate) draw_rt_ns: AtomicU64,
    pub(crate) draw_send_ns: AtomicU64,
    pub(crate) draw_post_ns: AtomicU64,
    pub(crate) heap_mc_slots: AtomicU64,
    pub(crate) heap_mc_slices: AtomicU64,
    pub(crate) linear_clear_fill_ok: AtomicU64,
    pub(crate) linear_clear_reject_partial_ds: AtomicU64,
    pub(crate) linear_clear_reject_fmt: AtomicU64,
    pub(crate) linear_clear_reject_val: AtomicU64,
    pub(crate) linear_clear_reject_size: AtomicU64,
    pub(crate) linear_clear_reject_no_ssbo: AtomicU64,
    pub(crate) linear_clear_reject_exists_drawn: AtomicU64,
    pub(crate) linear_clear_reject_probe: AtomicU64,
    pub(crate) linear_clear_bounced_to_draw: AtomicU64,
    pub(crate) rblit_linear_ssbo_ok: AtomicU64,
    pub(crate) rblit_linear_ssbo_reject_surf: AtomicU64,
    pub(crate) rblit_linear_ssbo_reject_overlap: AtomicU64,
    pub(crate) rblit_linear_ssbo_reject_probe: AtomicU64,
    pub(crate) rblit_image_path: AtomicU64,
    pub(crate) rblit_shapes: Mutex<FxHashMap<String, u64>>,
    pub(crate) zpass_whole_reg: AtomicU64,
    pub(crate) zpass_exact_banned: AtomicU64,
    pub(crate) zpass_exact_watched: AtomicU64,
    pub(crate) zpass_sub_whole: AtomicU64,
    pub(crate) zpass_sub_exact: AtomicU64,
    pub(crate) rest_copy_staged: AtomicU64,
    pub(crate) rest_copy_hit_done: AtomicU64,
    pub(crate) rest_copy_hit_wait: AtomicU64,
    pub(crate) rest_copy_hit_pending: AtomicU64,
    pub(crate) rest_copy_miss: AtomicU64,
    pub(crate) rest_land_same_batch: AtomicU64,
    pub(crate) rest_land_diff_batch: AtomicU64,
    /// Leftovers of old images dropped because a buffer uses their memory
    /// (`image_to_buffer=forget`).
    pub(crate) forgotten_leftovers: AtomicU64,
    /// Buffers whose bytes a full clear wrote over, which nobody brought to memory for it.
    pub(crate) overwritten_buffers: AtomicU64,
    /// Addresses of tables used as they were read last (`gpu_pointer_read=known`), and how often the
    /// next look found another one.
    pub(crate) known_pointers: AtomicU64,
    pub(crate) known_pointers_outdated: AtomicU64,
    /// Slots of the bindless heap that kept their texture (`heap_texture_read=known`).
    pub(crate) known_heap_textures: AtomicU64,
    pub(crate) ssbo_rb_early_ready: AtomicU64,
    pub(crate) ssbo_rb_early_inflight: AtomicU64,
    pub(crate) ssbo_rb_early_absent: AtomicU64,
    pub(crate) ssbo_rb_early_absent_no_shadow: AtomicU64,
    pub(crate) ssbo_rb_early_absent_not_asked: AtomicU64,
    pub(crate) ssbo_rb_early_absent_unsubmitted: AtomicU64,
    pub(crate) ssbo_rb_early_absent_span_miss: AtomicU64,
    pub(crate) compute_ptr8_same: AtomicU64,
    pub(crate) compute_ptr8_diff: AtomicU64,
    pub(crate) first_pa_4096x113: AtomicU64,
    pub(crate) first_pa_draw_fd200: AtomicU64,
    pub(crate) ssbo_ptr_overlaps: Mutex<FxHashMap<(u64, u64, bool), u64>>,
    pub(crate) written_ssbo_empty_early_calls: AtomicU64,
    pub(crate) written_ssbo_empty_early_ns: AtomicU64,
    pub(crate) img_dep_draws: AtomicU64,
    pub(crate) img_dep_crossings: AtomicU64,
    pub(crate) d2i_data_on_dirty_surf: AtomicU64,
    pub(crate) d2i_any_bus_on_dirty_surf: AtomicU64,
    pub(crate) d2i_img_on_dirty_ssbo_tex: AtomicU64,
    pub(crate) d2i_img_on_dirty_ssbo_tex_ovl: AtomicU64,
    pub(crate) d2i_img_on_dirty_ssbo_desc: AtomicU64,
    pub(crate) d2i_img_on_dirty_ssbo_rt: AtomicU64,
    pub(crate) d2i_inline_writes: AtomicU64,
    pub(crate) d2i_inline_on_tex: AtomicU64,
    pub(crate) d2i_inline_on_tex_bytes: AtomicU64,
    pub(crate) d2i_inline_on_desc: AtomicU64,
    pub(crate) d2i_inline_on_desc_bytes: AtomicU64,
    pub(crate) d2i_i2m_writes: AtomicU64,
    pub(crate) d2i_i2m_on_tex: AtomicU64,
    pub(crate) d2i_i2m_on_tex_bytes: AtomicU64,
    pub(crate) d2i_i2m_on_desc: AtomicU64,
    pub(crate) d2i_i2m_on_desc_bytes: AtomicU64,
    pub(crate) data_phase_ns: AtomicU64,
    pub(crate) image_phase_ns: AtomicU64,
    pub(crate) d2i_data_land_waits: AtomicU64,
    pub(crate) d2i_data_land_dist_sum: AtomicU64,
    pub(crate) d2i_cpu_fault_img_waits: AtomicU64,
    pub(crate) d2i_cpu_fault_img_wait_ns: AtomicU64,
    pub(crate) d2i_img_write_waits: AtomicU64,
    pub(crate) d2i_img_write_wait_ns: AtomicU64,
    _pad_worker: CacheLinePad,
    // --- vk-worker-written counters ---
    pub(crate) vk_submit_wait_ns: AtomicU64,
    pub(crate) vk_submits: AtomicU64,
    pub(crate) vk_submits_by_cause: [AtomicU64; SubmitCause::COUNT],
    pub(crate) vk_batch_flushes: AtomicU64,
    pub(crate) vk_defer_reject_cap: AtomicU64,
    pub(crate) vk_defer_reject_ring: AtomicU64,
    pub(crate) vk_defer_reject_pool: AtomicU64,
    pub(crate) vk_defer_reject_writable: AtomicU64,
    pub(crate) vk_defer_reject_force: AtomicU64,
    pub(crate) vk_bindless_ns: AtomicU64,
    pub(crate) vk_bindless_flushes: AtomicU64,
    pub(crate) vk_land_ns: AtomicU64,
    pub(crate) vk_land_calls: AtomicU64,
    pub(crate) wk_draw_ns: AtomicU64,
    pub(crate) wk_tex_ns: AtomicU64,
    pub(crate) wk_surf_ns: AtomicU64,
    pub(crate) wk_overlap_evicts: AtomicU64,
    /// Images of targets that no free one served.
    pub(crate) wk_surface_images_made: AtomicU64,
    pub(crate) wk_fb_ns: AtomicU64,
    pub(crate) wk_fb_copies: AtomicU64,
    /// Images of copies that no free one served.
    pub(crate) wk_copy_images_made: AtomicU64,
    /// Copies that wait for the next draw that asks for them, and their memory, by now.
    pub(crate) wk_copies_kept: AtomicU64,
    pub(crate) wk_copy_bytes_kept: AtomicU64,
    pub(crate) wk_mc_copies: AtomicU64,
    pub(crate) wk_mc_misses: AtomicU64,
    pub(crate) wk_mc_evicts: AtomicU64,
    pub(crate) wk_pipe_ns: AtomicU64,
    pub(crate) wk_desc_ns: AtomicU64,
    pub(crate) wk_rec_ns: AtomicU64,
    pub(crate) wk_retain_ns: AtomicU64,
    pub(crate) wk_blit_ns: AtomicU64,
    pub(crate) wk_pres_ns: AtomicU64,
    pub(crate) wk_retire_ns: AtomicU64,
    pub(crate) wk_vb_ns: AtomicU64,
    pub(crate) wk_vb_bytes: AtomicU64,
    pub(crate) wk_cb_ns: AtomicU64,
    pub(crate) wk_ssbo_ns: AtomicU64,
    pub(crate) wk_simg_ns: AtomicU64,
    pub(crate) wk_dset_ns: AtomicU64,
    pub(crate) wk_clear_ns: AtomicU64,
    pub(crate) wk_cp_ns: AtomicU64,
    pub(crate) wk_ho_ns: AtomicU64,
    pub(crate) wk_zpass_ns: AtomicU64,
    pub(crate) wk_list_ns: AtomicU64,
    pub(crate) wk_sub_ns: AtomicU64,
}

impl Vk3dPerfAtomics {
    #[inline]
    pub(crate) fn timing_enabled(&self) -> bool {
        self.timing_enabled.load(Ordering::Relaxed)
    }

    #[inline]
    pub(crate) fn set_timing_enabled(&self, enabled: bool) {
        self.timing_enabled.store(enabled, Ordering::Relaxed);
    }

    #[inline]
    pub(crate) fn start_timer(&self) -> Option<Instant> {
        self.timing_enabled().then(Instant::now)
    }

    #[inline]
    pub(crate) fn add_ns_opt(counter: &AtomicU64, started: Option<Instant>) {
        if let Some(t) = started {
            let ns = u64::try_from(t.elapsed().as_nanos()).unwrap_or(u64::MAX);
            counter.fetch_add(ns, Ordering::Relaxed);
        }
    }

    pub(crate) fn add_ns(counter: &AtomicU64, started: Instant) {
        let ns = u64::try_from(started.elapsed().as_nanos()).unwrap_or(u64::MAX);
        counter.fetch_add(ns, Ordering::Relaxed);
    }

    pub(crate) fn record_rblit_shape(&self, label: impl FnOnce() -> String) {
        let mut map = self
            .rblit_shapes
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        let key = label();
        if let Some(count) = map.get_mut(&key) {
            *count = count.saturating_add(1);
        } else if map.len() < 32 {
            map.insert(key, 1);
        }
    }

    pub(crate) fn top_rblit_shapes(&self, max: usize) -> Vec<(String, u64)> {
        let mut items: Vec<(String, u64)> = self
            .rblit_shapes
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .iter()
            .map(|(k, &v)| (k.clone(), v))
            .collect();
        items.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        items.truncate(max);
        items
    }

    pub(crate) fn record_ssbo_ptr_overlap(&self, rel_off: u64, dirty_len: u64, bounded: bool) {
        let mut map = self
            .ssbo_ptr_overlaps
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        let key = (rel_off, dirty_len, bounded);
        if let Some(count) = map.get_mut(&key) {
            *count = count.saturating_add(1);
        } else if map.len() < 64 {
            map.insert(key, 1);
        }
    }

    pub(crate) fn top_ssbo_ptr_overlaps(&self, max: usize) -> Vec<((u64, u64, bool), u64)> {
        let mut items: Vec<((u64, u64, bool), u64)> = self
            .ssbo_ptr_overlaps
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .iter()
            .map(|(&k, &v)| (k, v))
            .collect();
        items.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        items.truncate(max);
        items
    }

    #[expect(
        clippy::too_many_lines,
        reason = "one sequence of steps over the same state, in the order that they happen"
    )]
    pub(crate) fn snapshot(&self) -> Vk3dPerfSnapshot {
        Vk3dPerfSnapshot {
            draw_ns: self.draw_ns.load(Ordering::Relaxed),
            clear_ns: self.clear_ns.load(Ordering::Relaxed),
            rblit_ns: self.rblit_ns.load(Ordering::Relaxed),
            shader_tr_ns: self.shader_tr_ns.load(Ordering::Relaxed),
            shader_tr_hits: self.shader_tr_hits.load(Ordering::Relaxed),
            shader_tr_misses: self.shader_tr_misses.load(Ordering::Relaxed),
            shader_tr_evicts: self.shader_tr_evicts.load(Ordering::Relaxed),
            tex_fetch_ns: self.tex_fetch_ns.load(Ordering::Relaxed),
            bindless_heap_ns: self.bindless_heap_ns.load(Ordering::Relaxed),
            ssbo_fetch_ns: self.ssbo_fetch_ns.load(Ordering::Relaxed),
            phys_range_ns: self.phys_range_ns.load(Ordering::Relaxed),
            phys_range_hits: self.phys_range_hits.load(Ordering::Relaxed),
            phys_range_misses: self.phys_range_misses.load(Ordering::Relaxed),
            phys_range_clears: self.phys_range_clears.load(Ordering::Relaxed),
            res_query_ns: self.res_query_ns.load(Ordering::Relaxed),
            res_query_roundtrips: self.res_query_roundtrips.load(Ordering::Relaxed),
            pre_land_ns: self.pre_land_ns.load(Ordering::Relaxed),
            pre_land_evicts: self.pre_land_evicts.load(Ordering::Relaxed),
            worker_wait_ns: self.worker_wait_ns.load(Ordering::Relaxed),
            vk_submit_wait_ns: self.vk_submit_wait_ns.load(Ordering::Relaxed),
            vk_submits: self.vk_submits.load(Ordering::Relaxed),
            vk_submits_by_cause: std::array::from_fn(|i| {
                self.vk_submits_by_cause
                    .get(i)
                    .map_or(0, |c| c.load(Ordering::Relaxed))
            }),
            vk_batch_flushes: self.vk_batch_flushes.load(Ordering::Relaxed),
            vk_defer_reject_cap: self.vk_defer_reject_cap.load(Ordering::Relaxed),
            vk_defer_reject_ring: self.vk_defer_reject_ring.load(Ordering::Relaxed),
            vk_defer_reject_pool: self.vk_defer_reject_pool.load(Ordering::Relaxed),
            vk_defer_reject_writable: self.vk_defer_reject_writable.load(Ordering::Relaxed),
            vk_defer_reject_force: self.vk_defer_reject_force.load(Ordering::Relaxed),
            vk_bindless_ns: self.vk_bindless_ns.load(Ordering::Relaxed),
            vk_bindless_flushes: self.vk_bindless_flushes.load(Ordering::Relaxed),
            vk_land_ns: self.vk_land_ns.load(Ordering::Relaxed),
            vk_land_calls: self.vk_land_calls.load(Ordering::Relaxed),
            heap_hits: self.heap_hits.load(Ordering::Relaxed),
            heap_res_hits: self.heap_res_hits.load(Ordering::Relaxed),
            heap_misses_mirror: self.heap_misses_mirror.load(Ordering::Relaxed),
            heap_mir_topo: self.heap_mir_topo.load(Ordering::Relaxed),
            heap_mir_stale: self.heap_mir_stale.load(Ordering::Relaxed),
            heap_mir_clean: self.heap_mir_clean.load(Ordering::Relaxed),
            heap_misses_tic: self.heap_misses_tic.load(Ordering::Relaxed),
            heap_misses_watch: self.heap_misses_watch.load(Ordering::Relaxed),
            heap_misses_other: self.heap_misses_other.load(Ordering::Relaxed),
            ssbo_ro_hits: self.ssbo_ro_hits.load(Ordering::Relaxed),
            ssbo_ro_misses: self.ssbo_ro_misses.load(Ordering::Relaxed),
            ssbo_rw_count: self.ssbo_rw_count.load(Ordering::Relaxed),
            land_pre_calls: self.land_pre_calls.load(Ordering::Relaxed),
            hand_overs: self.hand_overs.load(Ordering::Relaxed),
            in_place_trims: self.in_place_trims.load(Ordering::Relaxed),
            report_pages_landed_early: self.report_pages_landed_early.load(Ordering::Relaxed),
            report_pages_left: self.report_pages_left.load(Ordering::Relaxed),
            early_land_batches: self.early_land_batches.load(Ordering::Relaxed),
            early_land_items: self.early_land_items.load(Ordering::Relaxed),
            tex_memo_hits: self.tex_memo_hits.load(Ordering::Relaxed),
            tex_memo_miss_absent: self.tex_memo_miss_absent.load(Ordering::Relaxed),
            tex_memo_miss_base: self.tex_memo_miss_base.load(Ordering::Relaxed),
            tex_memo_miss_surfaces: self.tex_memo_miss_surfaces.load(Ordering::Relaxed),
            tex_memo_miss_ssbo: self.tex_memo_miss_ssbo.load(Ordering::Relaxed),
            tex_memo_miss_coherent: self.tex_memo_miss_coherent.load(Ordering::Relaxed),
            tex_memo_slow_res: self.tex_memo_slow_res.load(Ordering::Relaxed),
            tex_memo_slow_coherent: self.tex_memo_slow_coherent.load(Ordering::Relaxed),
            fast_res_hits: self.fast_res_hits.load(Ordering::Relaxed),
            fast_res_misses: self.fast_res_misses.load(Ordering::Relaxed),
            fast_stat_hits: self.fast_stat_hits.load(Ordering::Relaxed),
            fast_stat_miss_epochs: self.fast_stat_miss_epochs.load(Ordering::Relaxed),
            fast_stat_miss_ssbo: self.fast_stat_miss_ssbo.load(Ordering::Relaxed),
            fast_stat_miss_fp: self.fast_stat_miss_fp.load(Ordering::Relaxed),
            fast_stat_miss_dirty: self.fast_stat_miss_dirty.load(Ordering::Relaxed),
            resolve_tic_calls: self.resolve_tic_calls.load(Ordering::Relaxed),
            cbuf_memo_hits: self.cbuf_memo_hits.load(Ordering::Relaxed),
            cbuf_memo_misses: self.cbuf_memo_misses.load(Ordering::Relaxed),
            geom_memo_hits: self.geom_memo_hits.load(Ordering::Relaxed),
            geom_memo_misses: self.geom_memo_misses.load(Ordering::Relaxed),
            draw_ssbo_memo_hits: self.draw_ssbo_memo_hits.load(Ordering::Relaxed),
            draw_ssbo_memo_misses: self.draw_ssbo_memo_misses.load(Ordering::Relaxed),
            land_tic_calls: self.land_tic_calls.load(Ordering::Relaxed),
            land_rblit_calls: self.land_rblit_calls.load(Ordering::Relaxed),
            land_bus_calls: self.land_bus_calls.load(Ordering::Relaxed),
            land_host_calls: self.land_host_calls.load(Ordering::Relaxed),
            draw_pre_ns: self.draw_pre_ns.load(Ordering::Relaxed),
            draw_sh_ns: self.draw_sh_ns.load(Ordering::Relaxed),
            draw_cbuf_ns: self.draw_cbuf_ns.load(Ordering::Relaxed),
            draw_simg_ns: self.draw_simg_ns.load(Ordering::Relaxed),
            draw_geom_ns: self.draw_geom_ns.load(Ordering::Relaxed),
            draw_rt_ns: self.draw_rt_ns.load(Ordering::Relaxed),
            draw_send_ns: self.draw_send_ns.load(Ordering::Relaxed),
            draw_post_ns: self.draw_post_ns.load(Ordering::Relaxed),
            wk_draw_ns: self.wk_draw_ns.load(Ordering::Relaxed),
            wk_tex_ns: self.wk_tex_ns.load(Ordering::Relaxed),
            wk_surf_ns: self.wk_surf_ns.load(Ordering::Relaxed),
            wk_overlap_evicts: self.wk_overlap_evicts.load(Ordering::Relaxed),
            wk_surface_images_made: self.wk_surface_images_made.load(Ordering::Relaxed),
            wk_fb_ns: self.wk_fb_ns.load(Ordering::Relaxed),
            wk_fb_copies: self.wk_fb_copies.load(Ordering::Relaxed),
            wk_copy_images_made: self.wk_copy_images_made.load(Ordering::Relaxed),
            wk_copies_kept: self.wk_copies_kept.load(Ordering::Relaxed),
            wk_copy_bytes_kept: self.wk_copy_bytes_kept.load(Ordering::Relaxed),
            wk_mc_copies: self.wk_mc_copies.load(Ordering::Relaxed),
            wk_mc_misses: self.wk_mc_misses.load(Ordering::Relaxed),
            wk_mc_evicts: self.wk_mc_evicts.load(Ordering::Relaxed),
            heap_mc_slots: self.heap_mc_slots.load(Ordering::Relaxed),
            heap_mc_slices: self.heap_mc_slices.load(Ordering::Relaxed),
            wk_pipe_ns: self.wk_pipe_ns.load(Ordering::Relaxed),
            wk_desc_ns: self.wk_desc_ns.load(Ordering::Relaxed),
            wk_rec_ns: self.wk_rec_ns.load(Ordering::Relaxed),
            wk_retain_ns: self.wk_retain_ns.load(Ordering::Relaxed),
            wk_blit_ns: self.wk_blit_ns.load(Ordering::Relaxed),
            wk_pres_ns: self.wk_pres_ns.load(Ordering::Relaxed),
            wk_retire_ns: self.wk_retire_ns.load(Ordering::Relaxed),
            wk_vb_ns: self.wk_vb_ns.load(Ordering::Relaxed),
            wk_vb_bytes: self.wk_vb_bytes.load(Ordering::Relaxed),
            wk_cb_ns: self.wk_cb_ns.load(Ordering::Relaxed),
            wk_ssbo_ns: self.wk_ssbo_ns.load(Ordering::Relaxed),
            wk_simg_ns: self.wk_simg_ns.load(Ordering::Relaxed),
            wk_dset_ns: self.wk_dset_ns.load(Ordering::Relaxed),
            wk_clear_ns: self.wk_clear_ns.load(Ordering::Relaxed),
            wk_cp_ns: self.wk_cp_ns.load(Ordering::Relaxed),
            wk_ho_ns: self.wk_ho_ns.load(Ordering::Relaxed),
            wk_zpass_ns: self.wk_zpass_ns.load(Ordering::Relaxed),
            wk_list_ns: self.wk_list_ns.load(Ordering::Relaxed),
            wk_sub_ns: self.wk_sub_ns.load(Ordering::Relaxed),
            linear_clear_fill_ok: self.linear_clear_fill_ok.load(Ordering::Relaxed),
            linear_clear_reject_partial_ds: self
                .linear_clear_reject_partial_ds
                .load(Ordering::Relaxed),
            linear_clear_reject_fmt: self.linear_clear_reject_fmt.load(Ordering::Relaxed),
            linear_clear_reject_val: self.linear_clear_reject_val.load(Ordering::Relaxed),
            linear_clear_reject_size: self.linear_clear_reject_size.load(Ordering::Relaxed),
            linear_clear_reject_no_ssbo: self.linear_clear_reject_no_ssbo.load(Ordering::Relaxed),
            linear_clear_reject_exists_drawn: self
                .linear_clear_reject_exists_drawn
                .load(Ordering::Relaxed),
            linear_clear_reject_probe: self.linear_clear_reject_probe.load(Ordering::Relaxed),
            linear_clear_bounced_to_draw: self.linear_clear_bounced_to_draw.load(Ordering::Relaxed),
            rblit_linear_ssbo_ok: self.rblit_linear_ssbo_ok.load(Ordering::Relaxed),
            rblit_linear_ssbo_reject_surf: self
                .rblit_linear_ssbo_reject_surf
                .load(Ordering::Relaxed),
            rblit_linear_ssbo_reject_overlap: self
                .rblit_linear_ssbo_reject_overlap
                .load(Ordering::Relaxed),
            rblit_linear_ssbo_reject_probe: self
                .rblit_linear_ssbo_reject_probe
                .load(Ordering::Relaxed),
            rblit_image_path: self.rblit_image_path.load(Ordering::Relaxed),
            zpass_whole_reg: self.zpass_whole_reg.load(Ordering::Relaxed),
            zpass_exact_banned: self.zpass_exact_banned.load(Ordering::Relaxed),
            zpass_exact_watched: self.zpass_exact_watched.load(Ordering::Relaxed),
            zpass_sub_whole: self.zpass_sub_whole.load(Ordering::Relaxed),
            zpass_sub_exact: self.zpass_sub_exact.load(Ordering::Relaxed),
            ssbo_ro_miss_no_cover: self.ssbo_ro_miss_no_cover.load(Ordering::Relaxed),
            ssbo_ro_miss_mapping: self.ssbo_ro_miss_mapping.load(Ordering::Relaxed),
            ssbo_ro_miss_arm_fail: self.ssbo_ro_miss_arm_fail.load(Ordering::Relaxed),
            ssbo_ro_miss_unarmed: self.ssbo_ro_miss_unarmed.load(Ordering::Relaxed),
            ssbo_ro_miss_set_aside: self.ssbo_ro_miss_set_aside.load(Ordering::Relaxed),
            rest_copy_staged: self.rest_copy_staged.load(Ordering::Relaxed),
            rest_copy_hit_done: self.rest_copy_hit_done.load(Ordering::Relaxed),
            rest_copy_hit_wait: self.rest_copy_hit_wait.load(Ordering::Relaxed),
            rest_copy_hit_pending: self.rest_copy_hit_pending.load(Ordering::Relaxed),
            rest_copy_miss: self.rest_copy_miss.load(Ordering::Relaxed),
            rest_land_same_batch: self.rest_land_same_batch.load(Ordering::Relaxed),
            rest_land_diff_batch: self.rest_land_diff_batch.load(Ordering::Relaxed),
            forgotten_leftovers: self.forgotten_leftovers.load(Ordering::Relaxed),
            overwritten_buffers: self.overwritten_buffers.load(Ordering::Relaxed),
            known_pointers: self.known_pointers.load(Ordering::Relaxed),
            known_pointers_outdated: self.known_pointers_outdated.load(Ordering::Relaxed),
            known_heap_textures: self.known_heap_textures.load(Ordering::Relaxed),
            ssbo_rb_early_ready: self.ssbo_rb_early_ready.load(Ordering::Relaxed),
            ssbo_rb_early_inflight: self.ssbo_rb_early_inflight.load(Ordering::Relaxed),
            ssbo_rb_early_absent: self.ssbo_rb_early_absent.load(Ordering::Relaxed),
            ssbo_rb_early_absent_no_shadow: self
                .ssbo_rb_early_absent_no_shadow
                .load(Ordering::Relaxed),
            ssbo_rb_early_absent_not_asked: self
                .ssbo_rb_early_absent_not_asked
                .load(Ordering::Relaxed),
            ssbo_rb_early_absent_unsubmitted: self
                .ssbo_rb_early_absent_unsubmitted
                .load(Ordering::Relaxed),
            ssbo_rb_early_absent_span_miss: self
                .ssbo_rb_early_absent_span_miss
                .load(Ordering::Relaxed),
            compute_ptr8_same: self.compute_ptr8_same.load(Ordering::Relaxed),
            compute_ptr8_diff: self.compute_ptr8_diff.load(Ordering::Relaxed),
            first_pa_4096x113: self.first_pa_4096x113.load(Ordering::Relaxed),
            first_pa_draw_fd200: self.first_pa_draw_fd200.load(Ordering::Relaxed),
            written_ssbo_empty_early_calls: self
                .written_ssbo_empty_early_calls
                .load(Ordering::Relaxed),
            written_ssbo_empty_early_ns: self.written_ssbo_empty_early_ns.load(Ordering::Relaxed),
            img_dep_draws: self.img_dep_draws.load(Ordering::Relaxed),
            img_dep_crossings: self.img_dep_crossings.load(Ordering::Relaxed),
            d2i_data_on_dirty_surf: self.d2i_data_on_dirty_surf.load(Ordering::Relaxed),
            d2i_any_bus_on_dirty_surf: self.d2i_any_bus_on_dirty_surf.load(Ordering::Relaxed),
            d2i_img_on_dirty_ssbo_tex: self.d2i_img_on_dirty_ssbo_tex.load(Ordering::Relaxed),
            d2i_img_on_dirty_ssbo_tex_ovl: self
                .d2i_img_on_dirty_ssbo_tex_ovl
                .load(Ordering::Relaxed),
            d2i_img_on_dirty_ssbo_desc: self.d2i_img_on_dirty_ssbo_desc.load(Ordering::Relaxed),
            d2i_img_on_dirty_ssbo_rt: self.d2i_img_on_dirty_ssbo_rt.load(Ordering::Relaxed),
            d2i_inline_writes: self.d2i_inline_writes.load(Ordering::Relaxed),
            d2i_inline_on_tex: self.d2i_inline_on_tex.load(Ordering::Relaxed),
            d2i_inline_on_tex_bytes: self.d2i_inline_on_tex_bytes.load(Ordering::Relaxed),
            d2i_inline_on_desc: self.d2i_inline_on_desc.load(Ordering::Relaxed),
            d2i_inline_on_desc_bytes: self.d2i_inline_on_desc_bytes.load(Ordering::Relaxed),
            d2i_i2m_writes: self.d2i_i2m_writes.load(Ordering::Relaxed),
            d2i_i2m_on_tex: self.d2i_i2m_on_tex.load(Ordering::Relaxed),
            d2i_i2m_on_tex_bytes: self.d2i_i2m_on_tex_bytes.load(Ordering::Relaxed),
            d2i_i2m_on_desc: self.d2i_i2m_on_desc.load(Ordering::Relaxed),
            d2i_i2m_on_desc_bytes: self.d2i_i2m_on_desc_bytes.load(Ordering::Relaxed),
            data_phase_ns: self.data_phase_ns.load(Ordering::Relaxed),
            image_phase_ns: self.image_phase_ns.load(Ordering::Relaxed),
            d2i_data_land_waits: self.d2i_data_land_waits.load(Ordering::Relaxed),
            d2i_data_land_dist_sum: self.d2i_data_land_dist_sum.load(Ordering::Relaxed),
            d2i_cpu_fault_img_waits: self.d2i_cpu_fault_img_waits.load(Ordering::Relaxed),
            d2i_cpu_fault_img_wait_ns: self.d2i_cpu_fault_img_wait_ns.load(Ordering::Relaxed),
            d2i_img_write_waits: self.d2i_img_write_waits.load(Ordering::Relaxed),
            d2i_img_write_wait_ns: self.d2i_img_write_wait_ns.load(Ordering::Relaxed),
        }
    }
}

/// Cumulative timing and cache breakdown snapshot for `VkMaxwell3dSink`.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct Vk3dPerfSnapshot {
    pub draw_ns: u64,
    pub clear_ns: u64,
    pub rblit_ns: u64,
    pub shader_tr_ns: u64,
    pub shader_tr_hits: u64,
    pub shader_tr_misses: u64,
    pub shader_tr_evicts: u64,
    pub tex_fetch_ns: u64,
    pub bindless_heap_ns: u64,
    pub ssbo_fetch_ns: u64,
    pub phys_range_ns: u64,
    pub phys_range_hits: u64,
    pub phys_range_misses: u64,
    pub phys_range_clears: u64,
    pub res_query_ns: u64,
    pub res_query_roundtrips: u64,
    pub pre_land_ns: u64,
    pub pre_land_evicts: u64,
    pub worker_wait_ns: u64,
    pub vk_submit_wait_ns: u64,
    pub vk_submits: u64,
    pub vk_submits_by_cause: [u64; SubmitCause::COUNT],
    pub vk_batch_flushes: u64,
    pub vk_defer_reject_cap: u64,
    pub vk_defer_reject_ring: u64,
    pub vk_defer_reject_pool: u64,
    pub vk_defer_reject_writable: u64,
    pub vk_defer_reject_force: u64,
    pub vk_bindless_ns: u64,
    pub vk_bindless_flushes: u64,
    pub vk_land_ns: u64,
    pub vk_land_calls: u64,
    pub heap_hits: u64,
    pub heap_res_hits: u64,
    pub heap_misses_mirror: u64,
    pub heap_mir_topo: u64,
    pub heap_mir_stale: u64,
    pub heap_mir_clean: u64,
    pub heap_misses_tic: u64,
    pub heap_misses_watch: u64,
    pub heap_misses_other: u64,
    pub ssbo_ro_hits: u64,
    pub ssbo_ro_misses: u64,
    pub ssbo_ro_miss_no_cover: u64,
    pub ssbo_ro_miss_mapping: u64,
    pub ssbo_ro_miss_arm_fail: u64,
    pub ssbo_ro_miss_unarmed: u64,
    pub ssbo_ro_miss_set_aside: u64,
    pub ssbo_rw_count: u64,
    pub land_pre_calls: u64,
    pub hand_overs: u64,
    pub in_place_trims: u64,
    pub report_pages_landed_early: u64,
    pub report_pages_left: u64,
    pub early_land_batches: u64,
    pub early_land_items: u64,
    pub tex_memo_hits: u64,
    pub tex_memo_miss_absent: u64,
    pub tex_memo_miss_base: u64,
    pub tex_memo_miss_surfaces: u64,
    pub tex_memo_miss_ssbo: u64,
    pub tex_memo_miss_coherent: u64,
    pub tex_memo_slow_res: u64,
    pub tex_memo_slow_coherent: u64,
    pub fast_res_hits: u64,
    pub fast_res_misses: u64,
    pub fast_stat_hits: u64,
    pub fast_stat_miss_epochs: u64,
    pub fast_stat_miss_ssbo: u64,
    pub fast_stat_miss_fp: u64,
    pub fast_stat_miss_dirty: u64,
    pub resolve_tic_calls: u64,
    pub cbuf_memo_hits: u64,
    pub cbuf_memo_misses: u64,
    pub geom_memo_hits: u64,
    pub geom_memo_misses: u64,
    pub draw_ssbo_memo_hits: u64,
    pub draw_ssbo_memo_misses: u64,
    pub land_tic_calls: u64,
    pub land_rblit_calls: u64,
    pub land_bus_calls: u64,
    pub land_host_calls: u64,
    pub draw_pre_ns: u64,
    pub draw_sh_ns: u64,
    pub draw_cbuf_ns: u64,
    pub draw_simg_ns: u64,
    pub draw_geom_ns: u64,
    pub draw_rt_ns: u64,
    pub draw_send_ns: u64,
    pub draw_post_ns: u64,
    pub wk_draw_ns: u64,
    pub wk_tex_ns: u64,
    pub wk_surf_ns: u64,
    pub wk_overlap_evicts: u64,
    pub wk_surface_images_made: u64,
    pub wk_fb_ns: u64,
    pub wk_fb_copies: u64,
    pub wk_copy_images_made: u64,
    pub wk_copies_kept: u64,
    pub wk_copy_bytes_kept: u64,
    pub wk_mc_copies: u64,
    pub wk_mc_misses: u64,
    pub wk_mc_evicts: u64,
    pub heap_mc_slots: u64,
    pub heap_mc_slices: u64,
    pub wk_pipe_ns: u64,
    pub wk_desc_ns: u64,
    pub wk_rec_ns: u64,
    pub wk_retain_ns: u64,
    pub wk_blit_ns: u64,
    pub wk_pres_ns: u64,
    pub wk_retire_ns: u64,
    pub wk_vb_ns: u64,
    pub wk_vb_bytes: u64,
    pub wk_cb_ns: u64,
    pub wk_ssbo_ns: u64,
    pub wk_simg_ns: u64,
    pub wk_dset_ns: u64,
    pub wk_clear_ns: u64,
    pub wk_cp_ns: u64,
    pub wk_ho_ns: u64,
    pub wk_zpass_ns: u64,
    pub wk_list_ns: u64,
    pub wk_sub_ns: u64,
    pub linear_clear_fill_ok: u64,
    pub linear_clear_reject_partial_ds: u64,
    pub linear_clear_reject_fmt: u64,
    pub linear_clear_reject_val: u64,
    pub linear_clear_reject_size: u64,
    pub linear_clear_reject_no_ssbo: u64,
    pub linear_clear_reject_exists_drawn: u64,
    pub linear_clear_reject_probe: u64,
    pub linear_clear_bounced_to_draw: u64,
    pub rblit_linear_ssbo_ok: u64,
    pub rblit_linear_ssbo_reject_surf: u64,
    pub rblit_linear_ssbo_reject_overlap: u64,
    pub rblit_linear_ssbo_reject_probe: u64,
    pub rblit_image_path: u64,
    pub zpass_whole_reg: u64,
    pub zpass_exact_banned: u64,
    pub zpass_exact_watched: u64,
    pub zpass_sub_whole: u64,
    pub zpass_sub_exact: u64,
    pub rest_copy_staged: u64,
    pub rest_copy_hit_done: u64,
    pub rest_copy_hit_wait: u64,
    pub rest_copy_hit_pending: u64,
    pub rest_copy_miss: u64,
    pub rest_land_same_batch: u64,
    pub rest_land_diff_batch: u64,
    /// Leftovers of old images dropped because a buffer uses their memory.
    pub forgotten_leftovers: u64,
    pub overwritten_buffers: u64,
    pub known_pointers: u64,
    pub known_pointers_outdated: u64,
    pub known_heap_textures: u64,
    pub ssbo_rb_early_ready: u64,
    pub ssbo_rb_early_inflight: u64,
    pub ssbo_rb_early_absent: u64,
    pub ssbo_rb_early_absent_no_shadow: u64,
    pub ssbo_rb_early_absent_not_asked: u64,
    pub ssbo_rb_early_absent_unsubmitted: u64,
    pub ssbo_rb_early_absent_span_miss: u64,
    pub compute_ptr8_same: u64,
    pub compute_ptr8_diff: u64,
    pub first_pa_4096x113: u64,
    pub first_pa_draw_fd200: u64,
    pub written_ssbo_empty_early_calls: u64,
    pub written_ssbo_empty_early_ns: u64,
    pub img_dep_draws: u64,
    pub img_dep_crossings: u64,
    pub d2i_data_on_dirty_surf: u64,
    pub d2i_any_bus_on_dirty_surf: u64,
    pub d2i_img_on_dirty_ssbo_tex: u64,
    pub d2i_img_on_dirty_ssbo_tex_ovl: u64,
    pub d2i_img_on_dirty_ssbo_desc: u64,
    pub d2i_img_on_dirty_ssbo_rt: u64,
    pub d2i_inline_writes: u64,
    pub d2i_inline_on_tex: u64,
    pub d2i_inline_on_tex_bytes: u64,
    pub d2i_inline_on_desc: u64,
    pub d2i_inline_on_desc_bytes: u64,
    pub d2i_i2m_writes: u64,
    pub d2i_i2m_on_tex: u64,
    pub d2i_i2m_on_tex_bytes: u64,
    pub d2i_i2m_on_desc: u64,
    pub d2i_i2m_on_desc_bytes: u64,
    pub data_phase_ns: u64,
    pub image_phase_ns: u64,
    pub d2i_data_land_waits: u64,
    pub d2i_data_land_dist_sum: u64,
    pub d2i_cpu_fault_img_waits: u64,
    pub d2i_cpu_fault_img_wait_ns: u64,
    pub d2i_img_write_waits: u64,
    pub d2i_img_write_wait_ns: u64,
}

impl Vk3dPerfSnapshot {
    /// Formats the non-zero `vkQueueSubmit` cause breakdown as `cause=count` tokens.
    #[must_use]
    pub fn format_vk_submits_by_cause(&self) -> String {
        use std::fmt::Write as _;

        let mut out = String::new();
        for (idx, label) in SubmitCause::LABELS.iter().enumerate() {
            let n = self.vk_submits_by_cause.get(idx).copied().unwrap_or(0);
            if n != 0 {
                if !out.is_empty() {
                    out.push(' ');
                }
                let _ = write!(out, "{label}={n}");
            }
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn submit_cause_snapshot_and_format_match_labels() {
        let atomics = Vk3dPerfAtomics::default();
        atomics.vk_submits.fetch_add(7, Ordering::Relaxed);
        atomics.vk_submits_by_cause[SubmitCause::EagerPhase as usize]
            .fetch_add(3, Ordering::Relaxed);
        atomics.vk_submits_by_cause[SubmitCause::QuietRep as usize].fetch_add(2, Ordering::Relaxed);
        atomics.vk_submits_by_cause[SubmitCause::Present as usize].fetch_add(2, Ordering::Relaxed);
        let snap = atomics.snapshot();
        assert_eq!(
            snap.vk_submits_by_cause.iter().sum::<u64>(),
            snap.vk_submits
        );
        assert_eq!(
            snap.format_vk_submits_by_cause(),
            "eager_phase=3 quiet_rep=2 present=2"
        );
    }

    #[test]
    fn perf_atomics_isolate_header_back_and_worker_cache_lines() {
        let a = Vk3dPerfAtomics::default();
        let header = (&raw const a.timing_enabled) as usize;
        let back = (&raw const a.draw_ns) as usize;
        let worker = (&raw const a.wk_draw_ns) as usize;
        assert!(back.abs_diff(header) >= 64);
        assert!(worker.abs_diff(back) >= 64);
        let worker_first = (&raw const a.vk_submit_wait_ns) as usize;
        assert!(worker_first.abs_diff(back) >= 64);
    }
}
