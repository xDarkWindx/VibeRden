//! Resident surface keys, landing and readback.

use std::sync::atomic::Ordering;
use std::sync::{Arc, mpsc};

use ash::vk;
use viberden_gpu_core::maxwell::{
    BlockLinearRuns, Fermi2dSurface, Fermi2dSurfaceLayout, GpuExecError, GpuMemoryBus,
    Maxwell3dDrawSnapshot, Maxwell3dRenderTarget, Maxwell3dSurfaceLayout,
};
use viberden_hw_spec::maxwell::MaxwellRtFormat;
use viberden_policy::GpuResidencyMode;
use viberden_shader::ShaderStage;
use viberden_types::ByteLen;

use super::data_stage::DataStage;
use super::hand_over::{HandedOver, NextSurface};
use super::image_stage::ImageStage;
use super::ranges::PhysRangeCache;
use super::shader_code::ShadersWithTables;
use super::surface_io::{rt_pixel_width_and_format, validate_zeta_surface};
use super::target_layers::{DrawnLayers, array_ranges};
use super::worker::{
    ActiveSessionKey, CachedDrawPreamblePayload, LastDrawPreambleCache, MAX_RECYCLED_PREAMBLE_ARCS,
    WorkerMsg, empty_bytes_arc,
};
use super::{BIND_GROUP_STAGE_FRAGMENT, BIND_GROUP_STAGE_VERTEX};
use crate::by_address::bounds_of;
use crate::cache_budget::CacheBudget;
use crate::fermi_2d_sink::map_fermi2d_format_to_vk;
use crate::maxwell_3d::{
    ResidentSurfaceReadbackBytes, ResidentSurfaceSnapshot, SurfaceList, TargetFormat,
    Vk3dPerfAtomics, map_rt_format_to_vk, surface_bytes,
};
use crate::maxwell_3d_state::{Maxwell3dSampleCount, MaxwellDepthFormat};
use crate::resident_surfaces::{
    RESIDENT_SURFACE_MAX_ENTRIES, ResidentSurfaceKey, ResidentSurfaceLayout,
    ResidentSurfacePackingMeta, canonical_resident_color_format, normalize_phys_ranges,
};

/// What it took to have the surfaces of an operation ready.
#[derive(Debug, Default)]
pub(super) struct PreLanded {
    /// Images that the operation covers, which are not worth keeping.
    pub(super) superseded: Vec<u64>,
    /// Surfaces that got their bytes from others on the GPU. Each one changed the topology.
    pub(super) handed_over: u64,
}

/// The state of the surfaces that a list of them shows, or an earlier one. What is worked out from
/// the list is good for as long as the counters stay there. A surface may land at any time on
/// another thread, so counters read after the list may stand for a change that it does not have.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(super) struct SurfaceEpochs {
    pub(super) mirror: u64,
    pub(super) topology: u64,
    pub(super) land: u64,
}

impl ImageStage {
    #[expect(
        clippy::too_many_lines,
        reason = "selects, orders and lands the surfaces under one budget"
    )]
    pub(super) fn pre_land_for_resident_keys(
        &mut self,
        target_keys: &[NextSurface<'_>],
        snapshots: &mut SurfaceList,
        target: &ActiveSessionKey,
        work_seqs: &mut super::data_stage::ImageWorkSeqBudget,
        bus: &mut dyn GpuMemoryBus,
    ) -> Result<PreLanded, GpuExecError> {
        let is_verify = self.config.residency_mode == GpuResidencyMode::Verify;
        let mut cur_mirror_epoch = self.effective_mirror_epoch();
        let mut cache_base_valid = !is_verify
            && cur_mirror_epoch != 0
            && self.mirror.surfaces(snapshots).are_current()
            && self.listed.topology == self.last_pre_land_topology_epoch
            && self.listed.land == self.last_pre_land_land_epoch;
        let budget = CacheBudget::surfaces_from_device_local(
            self.device_local_bytes.load(Ordering::Acquire),
        );
        let high_count = RESIDENT_SURFACE_MAX_ENTRIES.saturating_sub(64);
        let live_under_budget = if self.mirror.surfaces(snapshots).are_current() {
            self.mirror.len() < high_count && self.mirror.total_bytes() < budget.expected
        } else {
            self.pre_land_under_budget
        };
        if cache_base_valid
            && live_under_budget
            && target_keys.iter().all(|next| {
                self.pre_land_clean_keys
                    .get(next.key)
                    .is_some_and(|&(seen, bounds)| !self.mirror.changes().any_since(seen, bounds))
            })
        {
            return Ok(PreLanded::default());
        }
        let t_pre_land = self.perf.start_timer();
        let mut landed_any = false;
        let mut handed_over = 0_u64;
        let mut superseded_image_ids: Vec<u64> = Vec::new();
        let mut clean_now: Vec<usize> = Vec::new();
        for (tk_idx, next) in target_keys.iter().enumerate() {
            if self.cached_mirror_epoch != 0
                && self.dirty_surfaces.mirror_forget_seq() != self.applied_mirror_forget_seq
            {
                self.sync_mirror_forgets();
                *snapshots = self.mirror.list();
                cur_mirror_epoch = self.effective_mirror_epoch();
                cache_base_valid = !is_verify
                    && cur_mirror_epoch != 0
                    && self.mirror.surfaces(snapshots).are_current()
                    && self.listed.topology == self.last_pre_land_topology_epoch
                    && self.listed.land == self.last_pre_land_land_epoch;
            }
            let &NextSurface {
                key,
                full_overwrite,
                ..
            } = next;
            let surfaces = self.mirror.surfaces(snapshots);
            if cache_base_valid
                && self
                    .pre_land_clean_keys
                    .get(key)
                    .is_some_and(|&(seen, bounds)| !self.mirror.changes().any_since(seen, bounds))
            {
                continue;
            }
            let mut has_alias = false;
            let mut skipped_covered = false;
            let superseded_by_others = superseded_image_ids.len();
            let rows = key.rows();
            for snap in surfaces.drawn_on(&rows) {
                if !snap.is_partial() && snap.key == *key {
                    continue;
                }
                if full_overwrite
                    && !is_verify
                    && crate::resident_surfaces::ranges_cover(&rows, &snap.owned_rows())
                {
                    // The upcoming GPU op unconditionally overwrites 100% of `snap`'s physical
                    // pages; the worker discards `snap` without a CPU readback + swizzle.
                    skipped_covered = true;
                    if !superseded_image_ids.contains(&snap.image_id) {
                        superseded_image_ids.push(snap.image_id);
                    }
                    continue;
                }
                has_alias = true;
            }
            if has_alias {
                let way = if self.cached_mirror_epoch != 0 && surfaces.are_current() {
                    // The new image takes the bytes of the covered ones too.
                    let by_others = superseded_image_ids
                        .get(..superseded_by_others)
                        .unwrap_or_default();
                    self.try_hand_over(
                        next,
                        target_keys,
                        by_others,
                        target,
                        snapshots,
                        work_seqs,
                        bus,
                    )?
                } else {
                    HandedOver::Refused("old_snapshots")
                };
                match way {
                    HandedOver::Done => {
                        superseded_image_ids.truncate(superseded_by_others);
                        handed_over = handed_over.saturating_add(1);
                        // Earlier keys in `clean_now` were checked before this hand-over.
                        clean_now.clear();
                        // `try_hand_over` refreshed `*snapshots` and recorded all touched physical
                        // ranges in `self.mirror.changes()`, so keep `pre_land_clean_keys` warm
                        // and force per-key `any_since` checks instead of wiping the whole table.
                        cur_mirror_epoch = self.effective_mirror_epoch();
                        cache_base_valid = !is_verify
                            && cur_mirror_epoch != 0
                            && self.mirror.surfaces(snapshots).are_current()
                            && self.listed.topology == self.last_pre_land_topology_epoch
                            && self.listed.land == self.last_pre_land_land_epoch;
                    }
                    HandedOver::Refused(why) => {
                        self.flush_deferred_clear_trims(bus)?;
                        let land_handle = &self.cached_land_handle;
                        land_handle.count_target_landing(key, self.mirror.surfaces(snapshots), why);
                        if land_handle.land_overlapping_phys_ranges(&key.phys_ranges, bus)? > 0 {
                            landed_any = true;
                        }
                    }
                }
            } else if !skipped_covered {
                clean_now.push(tk_idx);
            }
        }
        let mut rem_count = snapshots.len();
        let mut rem_bytes: u64 = if self.mirror.surfaces(snapshots).are_current() {
            self.mirror.total_bytes()
        } else {
            snapshots
                .iter()
                .map(|s| u64::try_from(s.footprint_bytes).unwrap_or(u64::MAX))
                .sum()
        };
        let low_count = (high_count / 4).saturating_mul(3);
        if rem_count >= high_count || rem_bytes >= budget.expected {
            self.flush_deferred_clear_trims(bus)?;
            let land_handle = &self.cached_land_handle;
            let mut candidates: Vec<&ResidentSurfaceSnapshot> = snapshots
                .iter()
                .filter(|s| s.is_partial() || !target_keys.iter().any(|next| next.key == &s.key))
                .collect();
            candidates.sort_by_key(|s| s.last_used_seq);
            let mut victim_ids = Vec::new();
            let mut dirty_victim_phys = Vec::new();
            for s in candidates {
                if rem_count <= low_count && rem_bytes <= budget.minimum {
                    break;
                }
                victim_ids.push(s.image_id);
                if s.dirty_on_gpu {
                    dirty_victim_phys.extend_from_slice(&s.owned_rows());
                }
                rem_count = rem_count.saturating_sub(1);
                rem_bytes =
                    rem_bytes.saturating_sub(u64::try_from(s.footprint_bytes).unwrap_or(u64::MAX));
            }
            if !dirty_victim_phys.is_empty() {
                normalize_phys_ranges(&mut dirty_victim_phys);
                if land_handle.land_overlapping_phys_ranges(&dirty_victim_phys, bus)? > 0 {
                    landed_any = true;
                }
            }
            if !victim_ids.is_empty() {
                self.perf.pre_land_evicts.fetch_add(
                    u64::try_from(victim_ids.len()).unwrap_or(u64::MAX),
                    Ordering::Relaxed,
                );
                let (evict_tx, evict_rx) = mpsc::sync_channel(1);
                let send_res = self.ensure_worker_flushed()?.send(
                    WorkerMsg::EvictResidentSurfaces(Box::new(
                        super::worker::EvictResidentSurfacesMsg {
                            image_ids: victim_ids,
                            reply: evict_tx,
                        },
                    )),
                );
                if send_res.is_err() {
                    self.last_vk_error = Some(String::from("vk_worker_disconnected"));
                    return Err(GpuExecError::InvalidSurface("vk_worker_disconnected"));
                }
                let _ = evict_rx.recv();
                landed_any = true;
            }
        }
        if landed_any {
            self.last_pre_land_mirror_epoch = 0;
            self.last_pre_land_topology_epoch = 0;
            self.last_pre_land_land_epoch = 0;
            self.pre_land_under_budget = false;
            self.pre_land_clean_keys.clear();
            *snapshots = self.query_resident_surfaces(target)?;
        } else if !is_verify
            && cur_mirror_epoch != 0
            && cur_mirror_epoch == self.effective_mirror_epoch()
            && self.mirror.surfaces(snapshots).are_current()
        {
            self.last_pre_land_mirror_epoch = cur_mirror_epoch;
            if self.last_pre_land_topology_epoch != self.listed.topology
                || self.last_pre_land_land_epoch != self.listed.land
            {
                self.last_pre_land_topology_epoch = self.listed.topology;
                self.last_pre_land_land_epoch = self.listed.land;
                self.pre_land_clean_keys.clear();
            }
            self.pre_land_under_budget = rem_count < high_count && rem_bytes < budget.expected;
            if self.pre_land_clean_keys.len() >= 2048 {
                self.pre_land_clean_keys.clear();
            }
            let now = self.mirror.changes().now();
            for tk_idx in clean_now {
                if let Some(next) = target_keys.get(tk_idx) {
                    self.pre_land_clean_keys
                        .insert(next.key.clone(), (now, bounds_of(&next.key.phys_ranges)));
                }
            }
        } else {
            self.last_pre_land_mirror_epoch = 0;
            self.last_pre_land_topology_epoch = 0;
            self.last_pre_land_land_epoch = 0;
            self.pre_land_under_budget = false;
            self.pre_land_clean_keys.clear();
        }
        Vk3dPerfAtomics::add_ns_opt(&self.perf.pre_land_ns, t_pre_land);
        Ok(PreLanded {
            superseded: superseded_image_ids,
            handed_over,
        })
    }

    /// Drains any published async leftover forgets (`ForgetLeftoversAsync`) and applies them
    /// directly to `self.mirror` so `query_resident_surfaces` does not stall on a synchronous
    /// `WorkerMsg::QueryResidentSurfaces` roundtrip.
    pub(super) fn sync_mirror_forgets(&mut self) {
        if self.cached_mirror_epoch == 0 {
            return;
        }
        let head = self.dirty_surfaces.mirror_forget_seq();
        if head == self.applied_mirror_forget_seq {
            return;
        }
        let Some((new_seq, deltas)) = self
            .dirty_surfaces
            .take_mirror_forgets_since(self.applied_mirror_forget_seq)
        else {
            // Bounded delta queue overflowed: force one full `QueryResidentSurfaces` resync.
            self.cached_mirror_epoch = 0;
            self.applied_mirror_forget_seq = head;
            return;
        };
        self.applied_mirror_forget_seq = new_seq;
        if deltas.is_empty() {
            return;
        }
        self.apply_mirror_forget_deltas(&deltas);
    }

    /// Applies one in-order `ImageOp::ForgetLeftovers` delta directly to `self.mirror` in strict
    /// stream order after all earlier queued `ImageStage` operations.
    pub(super) fn apply_in_order_mirror_forget(
        &mut self,
        delta: &crate::maxwell_3d::ForgottenLeftovers,
    ) {
        if self.cached_mirror_epoch == 0 || delta.is_empty() {
            return;
        }
        self.apply_mirror_forget_deltas(std::slice::from_ref(delta));
    }

    fn apply_mirror_forget_deltas(&mut self, deltas: &[crate::maxwell_3d::ForgottenLeftovers]) {
        let mut any_discarded = false;
        let mut any_trimmed = false;
        let mut touched: Vec<(u64, u64)> = Vec::new();
        for delta in deltas {
            for &id in &delta.discarded {
                self.validated_clean_surfaces.remove(&id);
                self.clear_only_surface_ids.remove(&id);
            }
            for &(id, _) in &delta.trimmed {
                self.validated_clean_surfaces.remove(&id);
                self.clear_only_surface_ids.remove(&id);
            }
            let (disc, trim) = self.mirror.apply_forgotten_leftovers(delta, &mut touched);
            any_discarded |= disc;
            any_trimmed |= trim;
        }
        if any_discarded || any_trimmed {
            self.local_mirror_bumps = self.local_mirror_bumps.wrapping_add(1);
            self.listed.mirror = self.listed.mirror.wrapping_add(1);
            self.last_pre_land_mirror_epoch = 0;
            if any_discarded {
                let old_land = self.listed.land;
                self.land_epoch.fetch_add(1, Ordering::Release);
                self.listed.land = self.listed.land.wrapping_add(1);
                if self.last_pre_land_land_epoch == old_land && old_land != 0 {
                    self.last_pre_land_land_epoch = self.listed.land;
                } else {
                    self.last_pre_land_land_epoch = 0;
                    self.pre_land_under_budget = false;
                    self.pre_land_clean_keys.clear();
                }
            }
            if any_trimmed {
                let old_topology = self.listed.topology;
                self.topology_epoch.fetch_add(1, Ordering::Release);
                self.listed.topology = self.listed.topology.wrapping_add(1);
                if self.last_pre_land_topology_epoch == old_topology && old_topology != 0 {
                    self.last_pre_land_topology_epoch = self.listed.topology;
                } else {
                    self.last_pre_land_topology_epoch = 0;
                    self.pre_land_under_budget = false;
                    self.pre_land_clean_keys.clear();
                }
            }
            if !touched.is_empty()
                && let Some(heap) = &mut self.cached_bindless_heap
            {
                normalize_phys_ranges(&mut touched);
                heap.mark_crop_dirty_for_ranges(&touched);
            }
        }
    }

    pub(super) fn query_resident_surfaces(
        &mut self,
        target: &ActiveSessionKey,
    ) -> Result<SurfaceList, GpuExecError> {
        self.sync_mirror_forgets();
        // The worker moves the mirror's counter before the others, so whoever sees one of those
        // moved finds the copy of the list out of date as well.
        let topology = self.topology_epoch.load(Ordering::Acquire);
        let land = self.land_epoch.load(Ordering::Acquire);
        let cur_epoch = self.mirror_epoch.load(Ordering::Acquire);
        self.listed = SurfaceEpochs {
            mirror: cur_epoch.wrapping_add(self.local_mirror_bumps),
            topology,
            land,
        };
        if self.cached_mirror_epoch == cur_epoch
            && self.mirror.len() < RESIDENT_SURFACE_MAX_ENTRIES.saturating_sub(64)
        {
            return Ok(self.mirror.list());
        }
        let t_q = self.perf.start_timer();
        self.perf
            .res_query_roundtrips
            .fetch_add(1, Ordering::Relaxed);
        // Ensure worker is alive before querying.
        let _ = self.sync_image_caps(target);
        // Atomically flush pending async ops, snapshot `mirror_forget_seq`, and send
        // `QueryResidentSurfaces` under `send_gate` so `ForgetLeftoversAsync +
        // publish_mirror_forget` is strictly serialized with this query.
        let (reply_tx, reply_rx) = mpsc::sync_channel(1);
        let tx = self.ensure_worker()?.clone();
        let snap_forget_seq = self
            .pending_async
            .flush_and_send_with_hooks(
                &tx,
                || self.dirty_surfaces.mirror_forget_seq(),
                WorkerMsg::QueryResidentSurfaces { reply: reply_tx },
                || {},
            )
            .inspect_err(|_| {
                self.last_vk_error = Some(String::from("vk_worker_disconnected"));
            })?;
        // Work that was on its way may have moved the counters since they were read above.
        let (surfaces, epochs) = self.finish_worker_reply(reply_rx.recv())?;
        self.listed = SurfaceEpochs {
            mirror: epochs.mirror.wrapping_add(self.local_mirror_bumps),
            ..epochs
        };
        self.mirror.replace(&surfaces);
        self.cached_mirror_epoch = epochs.mirror;
        self.applied_mirror_forget_seq = snap_forget_seq;
        self.has_optimistic_snapshots = false;
        Vk3dPerfAtomics::add_ns_opt(&self.perf.res_query_ns, t_q);
        Ok(self.mirror.list())
    }

    /// Whether the worker can make the images of `keys` without taking others away for them.
    pub(super) fn has_room_for<'k>(
        &self,
        keys: impl IntoIterator<Item = &'k ResidentSurfaceKey>,
    ) -> bool {
        let budget = CacheBudget::surfaces_from_device_local(
            self.device_local_bytes.load(Ordering::Acquire),
        );
        let bytes = keys.into_iter().map(|key| surface_bytes(key) as u64);
        self.mirror.len() < RESIDENT_SURFACE_MAX_ENTRIES.saturating_sub(64)
            && bytes.fold(self.mirror.total_bytes(), u64::saturating_add) < budget.expected
    }

    /// Applies an optimistic sink-side resident surface table update matching an in-flight async
    /// clear or draw, returning `(expected_surface_count, expected_dirty_count)` for worker
    /// verification.
    pub(super) fn apply_optimistic_surface_updates(
        &mut self,
        added: Vec<ResidentSurfaceSnapshot>,
        removed_ids: &[u64],
        added_new_color_surface: bool,
    ) -> (usize, u64) {
        self.apply_optimistic_surface_updates_with_trims(
            added,
            removed_ids,
            &[],
            added_new_color_surface,
        )
    }

    /// Applies an optimistic sink-side resident surface table update including in-place range
    /// trims on existing surfaces, returning `(expected_surface_count, expected_dirty_count)`.
    pub(super) fn apply_optimistic_surface_updates_with_trims(
        &mut self,
        added: Vec<ResidentSurfaceSnapshot>,
        removed_ids: &[u64],
        trimmed: &[crate::resident_surfaces::TrimmedSurface],
        added_new_color_surface: bool,
    ) -> (usize, u64) {
        self.apply_optimistic_surface_updates_with_trims_and_cuts(
            added,
            removed_ids,
            trimmed,
            &[],
            added_new_color_surface,
        )
    }

    /// Like [`Self::apply_optimistic_surface_updates_with_trims`], forwarding precomputed trim cut
    /// ranges so `SurfaceMirror` removes only the cut spans from `ByAddress`.
    pub(super) fn apply_optimistic_surface_updates_with_trims_and_cuts(
        &mut self,
        added: Vec<ResidentSurfaceSnapshot>,
        removed_ids: &[u64],
        trimmed: &[crate::resident_surfaces::TrimmedSurface],
        cut_refs: &[(u64, &[(u64, u64)])],
        added_new_color_surface: bool,
    ) -> (usize, u64) {
        let topology_changed = !removed_ids.is_empty()
            || !trimmed.is_empty()
            || added.iter().any(|s| self.mirror.get(&s.key).is_none());
        self.mirror
            .update_with_trims_and_cuts(added, removed_ids, trimmed, cut_refs);
        self.local_mirror_bumps = self.local_mirror_bumps.wrapping_add(1);
        self.listed.mirror = self.listed.mirror.wrapping_add(1);
        self.last_pre_land_mirror_epoch = 0;
        if topology_changed {
            let old_topology = self.listed.topology;
            self.topology_epoch.fetch_add(1, Ordering::Release);
            self.listed.topology = self.listed.topology.wrapping_add(1);
            // `self.mirror.update_with_trims` recorded every added, removed, and trimmed surface's
            // physical ranges in `self.mirror.changes()`, so preserve `pre_land_clean_keys` and
            // advance `last_pre_land_topology_epoch` when it was already current.
            if self.last_pre_land_topology_epoch == old_topology && old_topology != 0 {
                self.last_pre_land_topology_epoch = self.listed.topology;
            } else {
                self.last_pre_land_topology_epoch = 0;
                self.pre_land_under_budget = false;
                self.pre_land_clean_keys.clear();
            }
        }
        if added_new_color_surface {
            self.has_optimistic_snapshots = true;
        }
        (self.mirror.len(), self.mirror.drawn())
    }

    pub(super) fn readback_resident_surface_for_verify(
        &mut self,
        key: &ResidentSurfaceKey,
    ) -> Result<Option<ResidentSurfaceReadbackBytes>, GpuExecError> {
        let (reply_tx, reply_rx) = mpsc::sync_channel(1);
        let send_res = self.ensure_worker_flushed()?.send(
            WorkerMsg::ReadbackResidentSurface(Box::new(
                super::worker::ReadbackResidentSurfaceMsg {
                    key: key.clone(),
                    reply: reply_tx,
                },
            )),
        );
        if send_res.is_err() {
            self.last_vk_error = Some(String::from("vk_worker_disconnected"));
            return Err(GpuExecError::InvalidSurface("vk_worker_disconnected"));
        }
        self.finish_worker_reply(reply_rx.recv())
    }
}

/// Most pieces of guest memory that a surface kept on the GPU may be made of.
///
/// Every lookup compares the pieces of every surface, and one slice of a large volume has thousands
/// of them. Matches `surface_bytes::MAX_PIECES` (`256`) so 3D volume slices up to 256 pieces stay
/// resident instead of falling back to exact draws ([`is_scattered_slice`]).
const MAX_RESIDENT_RUNS: u64 = 256;

/// Whether a surface of one slice is in too many pieces to be kept on the GPU.
pub(super) fn is_scattered_slice(
    row_bytes: u32,
    height: u32,
    layout: Maxwell3dSurfaceLayout,
) -> bool {
    match layout {
        Maxwell3dSurfaceLayout::Linear => false,
        Maxwell3dSurfaceLayout::BlockLinear {
            block_height_log2,
            block_depth_log2,
        } => BlockLinearRuns::new(row_bytes, height, 1, block_height_log2, block_depth_log2)
            .is_ok_and(|runs| runs.count() > MAX_RESIDENT_RUNS),
    }
}

/// The callers send scattered slices another way, so this only keeps one from getting through.
fn check_resident_runs(runs: BlockLinearRuns) -> Result<(), GpuExecError> {
    if runs.count() > MAX_RESIDENT_RUNS {
        return Err(GpuExecError::UnsupportedOp {
            op: "resident_scattered_slice",
        });
    }
    Ok(())
}

pub(super) fn is_scattered_rt(rt: &Maxwell3dRenderTarget) -> bool {
    rt_pixel_width_and_format(rt).is_ok_and(|(width, format)| {
        let row_bytes = width.saturating_mul(format.bytes_per_pixel());
        is_scattered_slice(row_bytes, rt.height, rt.layout)
    })
}

pub(super) fn is_scattered_zeta(zeta: &viberden_gpu_core::Maxwell3dZetaTarget) -> bool {
    validate_zeta_surface(zeta)
        .is_ok_and(|(_, row_bytes, _)| is_scattered_slice(row_bytes, zeta.height, zeta.layout))
}

pub(super) fn is_scattered_fermi2d(surf: &Fermi2dSurface) -> bool {
    let Fermi2dSurfaceLayout::BlockLinear {
        block_height_log2,
        block_depth_log2,
    } = surf.layout
    else {
        return false;
    };
    let layout = Maxwell3dSurfaceLayout::BlockLinear {
        block_height_log2,
        block_depth_log2,
    };
    map_fermi2d_format_to_vk(surf.format).is_ok_and(|(_, bpp)| {
        is_scattered_slice(surf.width.saturating_mul(bpp), surf.height, layout)
    })
}

/// A surface that a draw or a clear writes.
pub(super) struct TargetSurface {
    pub(super) key: ResidentSurfaceKey,
    /// Bytes from the start of the surface to its end.
    pub(super) footprint: u64,
    pub(super) format: TargetFormat,
    pub(super) packing: ResidentSurfacePackingMeta,
}

pub(super) fn build_rt_resident_key(
    rt: &Maxwell3dRenderTarget,
    format: MaxwellRtFormat,
    drawn: DrawnLayers,
    phys_cache: &mut PhysRangeCache,
    bus: &dyn GpuMemoryBus,
) -> Result<TargetSurface, GpuExecError> {
    let (pixel_width, _) = rt_pixel_width_and_format(rt)?;
    let bpp = format.bytes_per_pixel();
    let row_bytes = pixel_width
        .checked_mul(bpp)
        .ok_or(GpuExecError::InvalidSurface("maxwell3d_rt_size_overflow"))?;
    let layers = drawn.in_rt(rt);
    let depth = if rt.is_volume { layers } else { 1 };
    let mut packing = ResidentSurfacePackingMeta::Color {
        rt: *rt,
        effective_format: format,
    };
    let (phys_ranges, footprint) = match rt.layout {
        Maxwell3dSurfaceLayout::Linear => {
            let footprint = u64::from(rt.width)
                .checked_mul(u64::from(rt.height))
                .ok_or(GpuExecError::InvalidSurface("maxwell3d_rt_size_overflow"))?;
            let phys_ranges = phys_cache.resolve(rt.address, ByteLen::new(footprint), bus)?;
            (phys_ranges, footprint)
        }
        Maxwell3dSurfaceLayout::BlockLinear {
            block_height_log2,
            block_depth_log2,
        } => {
            let runs = BlockLinearRuns::new(
                row_bytes,
                rt.height,
                depth,
                block_height_log2,
                block_depth_log2,
            )?;
            check_resident_runs(runs)?;
            let (phys_ranges, footprint, layer_phys_ranges) = if layers <= 1 {
                let phys_ranges = phys_cache.resolve_runs(rt.address, runs, bus)?;
                (phys_ranges, runs.extent().get(), Vec::new())
            } else if rt.is_volume {
                let phys_ranges = phys_cache.resolve_runs(rt.address, runs, bus)?;
                let slices = vec![phys_ranges.to_vec()];
                (phys_ranges, runs.extent().get(), slices)
            } else {
                let (by_layer, all) =
                    array_ranges(rt.address, rt.layer_stride, layers, runs, phys_cache, bus)?;
                (Arc::from(all), rt.range.len().get(), by_layer)
            };
            if !layer_phys_ranges.is_empty() {
                packing = ResidentSurfacePackingMeta::Layers {
                    width: pixel_width,
                    height: rt.height,
                    depth,
                    array_layers: if rt.is_volume { 1 } else { layers },
                    bpp_bytes: bpp,
                    is_pitch: false,
                    pitch_bytes: 0,
                    block_height_log2,
                    block_depth_log2,
                    layer_phys_ranges,
                };
            }
            (phys_ranges, footprint)
        }
    };
    let vk_format = map_rt_format_to_vk(format);
    Ok(TargetSurface {
        key: ResidentSurfaceKey {
            phys_ranges,
            width: pixel_width,
            height: rt.height,
            depth,
            is_3d: depth > 1,
            array_layers: if rt.is_volume { 1 } else { layers },
            bpp_bytes: bpp,
            layout: ResidentSurfaceLayout::from_guest(rt.layout, rt.width),
            sample_count: Maxwell3dSampleCount::S1,
            is_depth_stencil: false,
            canonical_format: canonical_resident_color_format(vk_format),
            zeta_guest_format: None,
        },
        footprint,
        format: TargetFormat::Color(vk_format),
        packing,
    })
}

pub(super) fn build_zeta_resident_key(
    zeta: &viberden_gpu_core::Maxwell3dZetaTarget,
    depth_format: MaxwellDepthFormat,
    drawn: DrawnLayers,
    phys_cache: &mut PhysRangeCache,
    bus: &dyn GpuMemoryBus,
) -> Result<TargetSurface, GpuExecError> {
    let (zfmt, row_bytes, total_usize) = validate_zeta_surface(zeta)?;
    let bpp = zfmt.bytes_per_pixel();
    let layers = drawn.in_zeta(zeta)?;
    let mut layer_phys_ranges = Vec::new();
    let (phys_ranges, footprint) = match zeta.layout {
        Maxwell3dSurfaceLayout::Linear => {
            let footprint = u64::try_from(total_usize)
                .map_err(|_| GpuExecError::InvalidSurface("maxwell3d_zeta_size_overflow"))?;
            let phys_ranges = phys_cache.resolve(zeta.address, ByteLen::new(footprint), bus)?;
            (phys_ranges, footprint)
        }
        Maxwell3dSurfaceLayout::BlockLinear {
            block_height_log2,
            block_depth_log2,
        } => {
            let runs = BlockLinearRuns::new(
                row_bytes,
                zeta.height,
                1,
                block_height_log2,
                block_depth_log2,
            )?;
            check_resident_runs(runs)?;
            if layers <= 1 {
                let phys_ranges = phys_cache.resolve_runs(zeta.address, runs, bus)?;
                (phys_ranges, runs.extent().get())
            } else {
                let (by_layer, all) = array_ranges(
                    zeta.address,
                    zeta.layer_stride,
                    layers,
                    runs,
                    phys_cache,
                    bus,
                )?;
                layer_phys_ranges = by_layer;
                (Arc::from(all), zeta.range.len().get())
            }
        }
    };
    Ok(TargetSurface {
        key: ResidentSurfaceKey {
            phys_ranges,
            width: zeta.width,
            height: zeta.height,
            depth: 1,
            is_3d: false,
            array_layers: layers,
            bpp_bytes: bpp,
            layout: ResidentSurfaceLayout::from_guest(zeta.layout, row_bytes),
            sample_count: Maxwell3dSampleCount::S1,
            is_depth_stencil: true,
            canonical_format: depth_format.to_vk(),
            zeta_guest_format: Some(zeta.format),
        },
        footprint,
        format: TargetFormat::Depth(depth_format),
        packing: ResidentSurfacePackingMeta::DepthStencil {
            zeta: *zeta,
            layer_phys_ranges,
        },
    })
}

pub(super) fn build_fermi2d_resident_key(
    surf: &Fermi2dSurface,
    vk_format: vk::Format,
    bpp: u32,
    phys_cache: &mut PhysRangeCache,
    bus: &dyn GpuMemoryBus,
) -> Result<(ResidentSurfaceKey, u64), GpuExecError> {
    let row_bytes = surf
        .width
        .checked_mul(bpp)
        .ok_or(GpuExecError::InvalidSurface("fermi2d_size_overflow"))?;
    let (phys_ranges, footprint) = match surf.layout {
        Fermi2dSurfaceLayout::Linear { pitch } => {
            let footprint = u64::from(pitch)
                .checked_mul(u64::from(surf.height))
                .ok_or(GpuExecError::InvalidSurface("fermi2d_size_overflow"))?;
            let phys_ranges = phys_cache.resolve(surf.address, ByteLen::new(footprint), bus)?;
            (phys_ranges, footprint)
        }
        Fermi2dSurfaceLayout::BlockLinear {
            block_height_log2,
            block_depth_log2,
        } => {
            let runs = BlockLinearRuns::new(
                row_bytes,
                surf.height,
                1,
                block_height_log2,
                block_depth_log2,
            )?;
            check_resident_runs(runs)?;
            let phys_ranges = phys_cache.resolve_runs(surf.address, runs, bus)?;
            (phys_ranges, runs.extent().get())
        }
    };
    Ok((
        ResidentSurfaceKey {
            phys_ranges,
            width: surf.width,
            height: surf.height,
            depth: 1,
            is_3d: false,
            array_layers: 1,
            bpp_bytes: bpp,
            layout: ResidentSurfaceLayout::from_fermi2d_layout(surf.layout),
            sample_count: Maxwell3dSampleCount::S1,
            is_depth_stencil: false,
            canonical_format: canonical_resident_color_format(vk_format),
            zeta_guest_format: None,
        },
        footprint,
    ))
}

impl DataStage {
    #[inline]
    pub(super) fn keep_draw_preamble(&mut self, cached: Box<LastDrawPreambleCache>) {
        let mut evicted = std::mem::take(&mut self.scratch_evicted_preambles);
        self.draw_preambles
            .keep(cached.state_epoch, cached, &mut evicted);
        for unused in evicted.drain(..) {
            self.recycle_missed_preamble(unused);
        }
        self.scratch_evicted_preambles = evicted;
    }

    /// Whether the shaders of `cmd` that branch through tables in constant buffers find the same
    /// ones there as when they were translated.
    pub(super) fn has_jump_tables(
        &mut self,
        cmd: &Maxwell3dDrawSnapshot,
        shaders: &ShadersWithTables,
        bus: &mut dyn GpuMemoryBus,
    ) -> bool {
        let programs = [
            (
                cmd.vertex_program.gpu_va,
                ShaderStage::Vertex,
                BIND_GROUP_STAGE_VERTEX,
            ),
            (
                cmd.fragment_program.gpu_va,
                ShaderStage::Fragment,
                BIND_GROUP_STAGE_FRAGMENT,
            ),
        ];
        let mut both = shaders.iter().zip(programs);
        both.all(|(shader, (gpu_va, stage, group))| {
            let Some(shader) = shader else {
                return true;
            };
            let Some(const_buffers) = cmd.const_buffers.get(group) else {
                return false;
            };
            let now = self.shader_bytecode_cache.fetch_graphics_with_jump_tables(
                gpu_va,
                stage,
                cmd.is_ampere_shader,
                const_buffers,
                cmd.native_root_tables.as_deref(),
                &self.dirty_ssbos,
                bus,
            );
            now.is_ok_and(|(now, _)| Arc::ptr_eq(&now, shader))
        })
    }

    pub(super) fn recycle_missed_preamble(&mut self, mut cached: Box<LastDrawPreambleCache>) {
        if let Some(ctx) = Arc::get_mut(&mut cached.ctx) {
            ctx.rts.clear();
            if ctx.rts.capacity() > self.scratch_ctx_rts.capacity() {
                std::mem::swap(&mut self.scratch_ctx_rts, &mut ctx.rts);
            }
            ctx.formats.clear();
            if ctx.formats.capacity() > self.scratch_ctx_formats.capacity() {
                std::mem::swap(&mut self.scratch_ctx_formats, &mut ctx.formats);
            }
        }
        cached.override_blends.clear();
        cached.matched_const_needs = None;
        if let Some(mut arc) = cached.payload.take()
            && self.local_preamble_arc_pool.len() < MAX_RECYCLED_PREAMBLE_ARCS
            && let Some(p) = Arc::get_mut(&mut arc)
        {
            p.vs_key = None;
            p.fs_key = None;
            p.vs_bytecode = empty_bytes_arc();
            p.fs_bytecode = empty_bytes_arc();
            p.vertex_layout.streams.clear();
            p.vertex_layout.attributes.clear();
            p.blend_states.clear();
            p.cbuf_plan.clear();
            p.ro_ssbo_plan.clear();
            self.local_preamble_arc_pool.push(arc);
        }
        if self.recycled_preamble_boxes.len() < 16 {
            self.recycled_preamble_boxes.push(cached);
        }
    }

    pub(super) fn take_recycled_preamble_arc(&mut self) -> Option<Arc<CachedDrawPreamblePayload>> {
        if let Some(arc) = self.local_preamble_arc_pool.pop() {
            return Some(arc);
        }
        if let Ok(mut guard) = self.preamble_arc_pool.try_lock()
            && !guard.is_empty()
        {
            self.local_preamble_arc_pool.extend(guard.drain(..));
        }
        self.local_preamble_arc_pool.pop()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::maxwell_3d_sink::surface_mirror::tests::surface;
    use crate::maxwell_3d_sink::{VkMaxwell3dSink, VkMaxwell3dSinkConfig};

    #[test]
    fn pre_land_clean_keys_survive_disjoint_dirty_and_invalidate_on_overlap_or_topology() {
        let mut sink = VkMaxwell3dSink::new(VkMaxwell3dSinkConfig::default());
        let surf_a = surface(1, &[(0x10_0000, 0x1000)], false);
        let surf_b = surface(2, &[(0x20_0000, 0x1000)], false);
        let surf_c = surface(3, &[(0x10_0800, 0x1000)], false);
        sink.image
            .mirror
            .update(vec![surf_a.clone(), surf_b.clone(), surf_c.clone()], &[]);
        sink.image.cached_mirror_epoch = 1;
        sink.image.listed = SurfaceEpochs {
            mirror: 1,
            topology: 1,
            land: 1,
        };
        sink.image.last_pre_land_topology_epoch = 1;
        sink.image.last_pre_land_land_epoch = 1;
        sink.image.pre_land_under_budget = true;

        let now = sink.image.mirror.changes().now();
        sink.image.pre_land_clean_keys.insert(
            surf_a.key.clone(),
            (now, bounds_of(&surf_a.key.phys_ranges)),
        );

        // Non-topology dirty update on disjoint surface B keeps A's cached entry valid.
        let mut dirty_b = surf_b.clone();
        dirty_b.dirty_on_gpu = true;
        sink.image
            .apply_optimistic_surface_updates(vec![dirty_b], &[], false);
        assert_eq!(sink.image.last_pre_land_topology_epoch, 1);
        let &(seen_a, bounds_a) = sink.image.pre_land_clean_keys.get(&surf_a.key).unwrap();
        assert!(!sink.image.mirror.changes().any_since(seen_a, bounds_a));

        // Non-topology dirty update on overlapping surface C invalidates A via change bounds.
        let mut dirty_c = surf_c.clone();
        dirty_c.dirty_on_gpu = true;
        sink.image
            .apply_optimistic_surface_updates(vec![dirty_c], &[], false);
        assert!(sink.image.mirror.changes().any_since(seen_a, bounds_a));

        // Topology change (new surface D) clears pre_land_clean_keys and resets topology epoch.
        let surf_d = surface(4, &[(0x30_0000, 0x1000)], true);
        sink.image
            .apply_optimistic_surface_updates(vec![surf_d], &[], false);
        assert_eq!(sink.image.last_pre_land_topology_epoch, 0);
        assert!(!sink.image.pre_land_under_budget);
        assert!(sink.image.pre_land_clean_keys.is_empty());
    }
}
