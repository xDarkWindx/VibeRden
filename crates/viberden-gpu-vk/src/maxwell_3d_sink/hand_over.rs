//! Gives an image what a game drew to others on the same guest memory, on the GPU.

use std::sync::Arc;
use std::sync::atomic::Ordering;

use viberden_gpu_core::maxwell::{
    Fermi2dSurface, Fermi2dSurfaceLayout, GpuExecError, GpuMemoryBus,
};
use viberden_types::{GpuVAddr, WorkSeq};

use super::image_stage::ImageStage;
use super::residency::TargetSurface;
use super::worker::{ActiveSessionKey, OptimisticSurfaceSync, WorkerMsg};
use crate::maxwell_3d::{
    HandOverReq, ResidentSurfaceSnapshot, SurfaceList, TargetFormat, TrimAndCreateSurfaceReq,
    surface_bytes,
};
use crate::resident_surfaces::{
    ResidentSurfaceKey, ResidentSurfaceLayout, ResidentSurfacePackingMeta,
};
use crate::surface_bytes::{HandOver, sorted_apart, subtract_ranges};

/// Guest format of the surfaces of plain bytes: `R32_UINT`.
const PLAIN_BYTES_FORMAT: u32 = 0xE4;

/// A surface that the next operation reads or writes.
#[derive(Clone, Copy)]
pub(super) struct NextSurface<'a> {
    pub(super) key: &'a ResidentSurfaceKey,
    /// The operation writes every byte of it.
    pub(super) full_overwrite: bool,
    /// What its image is made of and how its bytes go to guest memory. `None` for those that only
    /// guest memory can give the bytes to.
    pub(super) image: Option<(TargetFormat, &'a ResidentSurfacePackingMeta)>,
}

/// How the direct way went for one surface.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum HandedOver {
    Done,
    /// The bytes have to go through guest memory, and why.
    Refused(&'static str),
}

impl TargetSurface {
    pub(super) const fn next(&self, full_overwrite: bool) -> NextSurface<'_> {
        NextSurface {
            key: &self.key,
            full_overwrite,
            image: Some((self.format, &self.packing)),
        }
    }
}

/// How a surface of plain bytes goes to guest memory: as it is.
fn plain_packing(key: &ResidentSurfaceKey) -> ResidentSurfacePackingMeta {
    let pitch = match key.layout {
        ResidentSurfaceLayout::Linear { pitch_bytes } => pitch_bytes,
        ResidentSurfaceLayout::BlockLinear { .. } => 0,
    };
    ResidentSurfacePackingMeta::Fermi2d {
        surface: Fermi2dSurface {
            address: GpuVAddr::new(0),
            format: PLAIN_BYTES_FORMAT,
            width: key.width,
            height: key.height,
            depth: 1,
            layer: 0,
            layout: Fermi2dSurfaceLayout::Linear { pitch },
        },
        bpp_bytes: key.bpp_bytes,
    }
}

pub(super) fn drawn_snapshot(
    key: &ResidentSurfaceKey,
    image_id: u64,
    base_format: ash::vk::Format,
    supports_storage: bool,
) -> ResidentSurfaceSnapshot {
    ResidentSurfaceSnapshot {
        handle: None,
        key: key.clone(),
        owned_rows: None,
        image_id,
        base_format,
        supports_storage,
        dirty_on_gpu: true,
        region_write_epoch: None,
        page_stamps: Arc::from([]),
        footprint_bytes: surface_bytes(key),
        last_used_seq: 0,
    }
}

impl ImageStage {
    /// Makes the image of `next` with what the surfaces under it hold. The bytes that they had
    /// around it go to surfaces of plain bytes, so guest memory is as old as before and each byte
    /// still has one image that owes it.
    ///
    /// `kept` are surfaces that the same operation uses, which have to stay, and `superseded` those
    /// that another one of them takes the place of.
    #[expect(
        clippy::too_many_lines,
        reason = "one sequence of steps over the same state, in the order that they happen"
    )]
    #[expect(
        clippy::too_many_arguments,
        reason = "separate parts of the state that the caller has split already"
    )]
    pub(super) fn try_hand_over(
        &mut self,
        next: &NextSurface<'_>,
        kept: &[NextSurface<'_>],
        superseded: &[u64],
        target: &ActiveSessionKey,
        snapshots: &mut SurfaceList,
        work_seqs: &mut super::data_stage::ImageWorkSeqBudget,
        bus: &mut dyn GpuMemoryBus,
    ) -> Result<HandedOver, GpuExecError> {
        if !self.mirror.surfaces(snapshots).are_current() {
            return Ok(HandedOver::Refused("old_snapshots"));
        }
        let Some((format, packing)) = next.image else {
            return Ok(HandedOver::Refused("only_from_memory"));
        };
        if !self.image_alias_on_gpu {
            return Ok(HandedOver::Refused("policy"));
        }
        if !self.device_caps_synced || self.worker.is_none() || self.cached_mirror_epoch == 0 {
            return Ok(HandedOver::Refused("no_session"));
        }
        let clean_same_key_id = match self.mirror.get(next.key) {
            Some(existing) if existing.dirty_on_gpu => {
                return Ok(HandedOver::Refused("already_there"));
            }
            Some(existing) => Some(existing.image_id),
            None => None,
        };
        let (drawn, clean): (Vec<_>, Vec<_>) = self
            .mirror
            .surfaces(snapshots)
            .on(&next.key.rows())
            .into_iter()
            .map(|snap| {
                (
                    snap.image_id,
                    &snap.key,
                    snap.owned_rows(),
                    snap.is_partial(),
                    snap.dirty_on_gpu,
                )
            })
            .partition(|&(.., drawn)| drawn);
        if drawn
            .iter()
            .chain(&clean)
            .any(|&(image_id, key, _, is_partial, _)| {
                superseded.contains(&image_id)
                    || (Some(image_id) != clean_same_key_id
                        && !is_partial
                        && kept.iter().any(|other| other.key == key))
            })
        {
            return Ok(HandedOver::Refused("in_use"));
        }
        if next.full_overwrite {
            let clean_ids: Vec<u64> = clean.into_iter().map(|(id, ..)| id).collect();
            let watch_keys: Vec<ResidentSurfaceKey> = if self.partial_clean_watches.is_empty() {
                Vec::new()
            } else {
                drawn.iter().map(|(_, key, ..)| (*key).clone()).collect()
            };
            let drawn_owned: Vec<(u64, crate::resident_surfaces::OwnedRows)> = drawn
                .into_iter()
                .map(|(id, _, owned, ..)| (id, owned))
                .collect();
            return self.try_trim_in_place(
                next,
                format,
                packing,
                clean_same_key_id,
                &drawn_owned,
                &clean_ids,
                &watch_keys,
                target,
                snapshots,
                work_seqs,
                bus,
            );
        }
        let sources: Vec<(&ResidentSurfaceKey, &[(u64, u64)])> = drawn
            .iter()
            .map(|(_, key, owned, _, _)| (*key, owned.as_ref()))
            .collect();
        let source_image_ids: Vec<u64> = drawn.iter().map(|&(image_id, ..)| image_id).collect();
        let mut plan = match HandOver::plan_owned(next.key, &sources) {
            Ok(plan) => plan,
            Err(why) => return Ok(HandedOver::Refused(why)),
        };
        if !self.has_room_for(plan.rest.iter().chain([next.key])) {
            return Ok(HandedOver::Refused("too_many_surfaces"));
        }
        if plan.rest.iter().any(|key| self.mirror.get(key).is_some()) {
            return Ok(HandedOver::Refused("rest_is_there"));
        }
        let owed = |&(start, len): &(u64, u64)| bus.owes_physical_range(start, len);
        if plan.from_memory.iter().any(owed) {
            return Ok(HandedOver::Refused("memory_is_owed"));
        }
        let takes_from_memory = !plan.from_memory.is_empty();
        if next.full_overwrite {
            plan = plan.without_target_bytes();
        }

        self.check_async_error()?;
        let mut unknown_storage = false;
        let mut supports_storage = |sink: &mut Self, format| {
            sink.lookup_color_supports_storage(format)
                .unwrap_or_else(|| {
                    unknown_storage = true;
                    false
                })
        };
        let image_id = self.alloc_image_id();
        let mut added = Vec::with_capacity(plan.rest.len().saturating_add(1));
        added.push(match format {
            TargetFormat::Color(format) => {
                let storage = supports_storage(self, format);
                drawn_snapshot(next.key, image_id, format, storage)
            }
            TargetFormat::Depth(format) => {
                let format = self.host_depth_format(format);
                drawn_snapshot(next.key, image_id, format, false)
            }
        });
        let mut rest = Vec::with_capacity(plan.rest.len());
        for key in &plan.rest {
            let id = self.alloc_image_id();
            let storage = supports_storage(self, key.canonical_format);
            added.push(drawn_snapshot(key, id, key.canonical_format, storage));
            rest.push((plain_packing(key), id));
        }
        // Making an image takes the surfaces under it that guest memory has.
        let mut removed: Vec<u64> = drawn.iter().map(|&(image_id, ..)| image_id).collect();
        if let Some(clean_id) = clean_same_key_id {
            removed.push(clean_id);
        }
        removed.extend(clean.iter().map(|&(image_id, ..)| image_id));
        if added.len() > 1 {
            let surfaces = self.mirror.surfaces(snapshots);
            for new in added.iter().skip(1) {
                removed.extend(surfaces.replaced_by(&new.key));
            }
        }
        let rows: Vec<Arc<[(u64, u64)]>> = added.iter().map(|snap| snap.key.rows()).collect();
        let target_rows = rows.first().cloned().unwrap_or_else(|| Arc::from([]));

        let work_seq = work_seqs.next()?;
        let pre_mark_seq = self.next_pre_mark_seq();
        let leftover_entries = (added.len() > 1).then(|| {
            added
                .iter()
                .zip(&rows)
                .skip(1)
                .map(|(snap, r)| (snap.image_id, false, Arc::clone(r)))
                .collect()
        });
        let has_leftover_pre_mark = leftover_entries.is_some();
        // Put ONLY the non-leftover new target (`rows[0]`) in `pending_pre_marks`, and put
        // `rows[1..]` ONLY in `pending_leftover_pre_marks` so an async `forget_leftovers`
        // immediately clears those bytes from `merged` without triggering a spurious sync `vk_land`.
        self.dirty_surfaces
            .pre_mark_with_leftovers(pre_mark_seq, target_rows, leftover_entries);
        let mut stack_new_ids = [0_u64; 8];
        let mut heap_new_ids: Vec<u64> = Vec::new();
        let new_ids: &[u64] = if added.len() <= stack_new_ids.len() {
            for (slot, snap) in stack_new_ids.iter_mut().zip(added.iter()) {
                *slot = snap.image_id;
            }
            stack_new_ids.get(..added.len()).unwrap_or(&[])
        } else {
            heap_new_ids.extend(added.iter().map(|snap| snap.image_id));
            heap_new_ids.as_slice()
        };
        let mut stack_drawn_ids = [0_u64; 8];
        let mut heap_drawn_ids: Vec<u64> = Vec::new();
        let drawn_ids: &[u64] = if drawn.len() <= stack_drawn_ids.len() {
            for (slot, &(image_id, ..)) in stack_drawn_ids.iter_mut().zip(drawn.iter()) {
                *slot = image_id;
            }
            stack_drawn_ids.get(..drawn.len()).unwrap_or(&[])
        } else {
            heap_drawn_ids.extend(drawn.iter().map(|&(image_id, ..)| image_id));
            heap_drawn_ids.as_slice()
        };
        let taken = take_memory(
            &added,
            &rows,
            drawn_ids,
            takes_from_memory,
            &plan.from_memory,
            work_seq,
            bus,
        );
        let from_memory = match taken {
            Ok(bytes) => bytes,
            Err(err) => {
                self.give_up_hand_over(new_ids, pre_mark_seq, bus);
                return Err(err);
            }
        };
        for (snap, rows) in added.iter().zip(&rows) {
            self.note_written(snap.image_id, rows, work_seq);
        }
        if !self.partial_clean_watches.is_empty() {
            self.partial_clean_watches.remove(next.key);
            for &(_, src_key, ..) in &drawn {
                self.partial_clean_watches.remove(src_key);
            }
        }
        // Release the caller's `SurfaceList` handle before mutating `self.mirror` so `SharedList`
        // mutates chunks in-place (`Arc::strong_count == 1`) instead of CoW-cloning 32-item chunks.
        drop(drawn);
        drop(clean);
        *snapshots = SurfaceList::default();
        let (expected_surface_count, expected_dirty_count) =
            self.apply_optimistic_surface_updates(added, &removed, unknown_storage);
        *snapshots = self.mirror.list();
        let sent = self.send_async_worker_msg(WorkerMsg::HandOverAsync(Box::new(
            super::worker::HandOverAsyncMsg {
                target: *target,
                req: Box::new(HandOverReq {
                    plan,
                    source_image_ids,
                    format,
                    packing: packing.clone(),
                    image_id,
                    rest,
                    from_memory,
                    turing_gob_swap: self.config.turing_gob_swap,
                    skip_target_fill: next.full_overwrite,
                }),
                optimistic_sync: OptimisticSurfaceSync {
                    pre_mark_seq,
                    expected_surface_count,
                    expected_dirty_count,
                },
            },
        )));
        if let Err(err) = sent {
            self.give_up_hand_over(new_ids, pre_mark_seq, bus);
            return Err(err);
        }
        if has_leftover_pre_mark {
            self.dirty_surfaces.mark_leftover_pre_mark_sent(pre_mark_seq);
        }
        for &image_id in drawn_ids {
            self.clear_only_surface_ids.remove(&image_id);
        }
        for &id in new_ids {
            self.clear_only_surface_ids.remove(&id);
        }
        self.perf.hand_overs.fetch_add(1, Ordering::Relaxed);
        self.resident_write_seq = self.resident_write_seq.wrapping_add(1);
        if let Some(heap) = &mut self.cached_bindless_heap {
            for r in &rows {
                heap.mark_crop_dirty_for_ranges(r);
            }
        }
        Ok(HandedOver::Done)
    }

    /// Zero-copy ownership handoff when `next.full_overwrite` holds: shrinks overlapping dirty
    /// surfaces' `owned_rows` in place (or retires fully covered ones) and creates only `next`
    /// under one atomic coherence gate call, with zero GPU copy/compute work and zero leftovers.
    #[expect(
        clippy::too_many_arguments,
        reason = "separate parts of the state that try_hand_over has already validated and split"
    )]
    fn try_trim_in_place(
        &mut self,
        next: &NextSurface<'_>,
        format: TargetFormat,
        packing: &ResidentSurfacePackingMeta,
        clean_same_key_id: Option<u64>,
        drawn: &[(u64, crate::resident_surfaces::OwnedRows)],
        clean_ids: &[u64],
        watch_keys: &[ResidentSurfaceKey],
        target: &ActiveSessionKey,
        snapshots: &mut SurfaceList,
        work_seqs: &mut super::data_stage::ImageWorkSeqBudget,
        bus: &mut dyn GpuMemoryBus,
    ) -> Result<HandedOver, GpuExecError> {
        if drawn.is_empty() {
            return Ok(HandedOver::Refused("nothing_to_take"));
        }
        let next_rows_raw = next.key.rows();
        let next_rows_already_sorted_apart = !next_rows_raw.is_empty()
            && next_rows_raw.iter().all(|&(_, len)| len > 0)
            && next_rows_raw.windows(2).all(|w| {
                w[0].0
                    .checked_add(w[0].1)
                    .is_some_and(|end| end <= w[1].0)
            });
        let next_rows_arc: Arc<[(u64, u64)]> = if next_rows_already_sorted_apart {
            next_rows_raw
        } else {
            let Some(sorted) = sorted_apart(next_rows_raw.to_vec()) else {
                return Ok(HandedOver::Refused("a_byte_twice"));
            };
            Arc::from(sorted)
        };
        let next_rows: &[(u64, u64)] = &next_rows_arc;
        let single_drawn_owned = if let &[(_, ref owned)] = drawn {
            let ok = !owned.is_empty()
                && owned.iter().all(|&(_, len)| len > 0)
                && owned
                    .windows(2)
                    .all(|w| w[0].0.checked_add(w[0].1).is_some_and(|end| end <= w[1].0));
            ok.then_some(owned.as_ref())
        } else {
            None
        };
        let old_owned_vec;
        let old_owned: &[(u64, u64)] = if let Some(owned) = single_drawn_owned {
            owned
        } else {
            let Some(sorted) = sorted_apart(
                drawn
                    .iter()
                    .flat_map(|(_, owned)| owned.iter().copied())
                    .collect(),
            ) else {
                return Ok(HandedOver::Refused("a_byte_of_two"));
            };
            old_owned_vec = sorted;
            &old_owned_vec
        };
        if !self.has_room_for([next.key]) {
            return Ok(HandedOver::Refused("too_many_surfaces"));
        }
        let uncovered = subtract_ranges(next_rows, old_owned);
        let owed = |&(start, len): &(u64, u64)| bus.owes_physical_range(start, len);
        if uncovered.iter().any(owed) {
            return Ok(HandedOver::Refused("memory_is_owed"));
        }

        let mut removed_drawn: Vec<u64> = Vec::with_capacity(drawn.len());
        let mut trimmed_sources: Vec<crate::resident_surfaces::TrimmedSurface> = Vec::new();
        let mut trim_cuts: Vec<(u64, Option<Vec<(u64, u64)>>)> = Vec::new();
        let single_full_cover = uncovered.is_empty() && drawn.len() == 1;
        for (src_id, src_owned) in drawn {
            let rem = subtract_ranges(src_owned, next_rows);
            if rem.is_empty() {
                removed_drawn.push(*src_id);
            } else {
                // When a single source covers 100% of `next_rows`, `src_owned \ rem == next_rows`.
                let cut = if single_full_cover {
                    None
                } else {
                    Some(subtract_ranges(src_owned, &rem))
                };
                trimmed_sources.push((*src_id, Arc::from(rem)));
                trim_cuts.push((*src_id, cut));
            }
        }

        self.check_async_error()?;
        let mut unknown_storage = false;
        let (target_vk_format, target_supports_storage) = match format {
            TargetFormat::Color(vk_format) => {
                let storage = self
                    .lookup_color_supports_storage(vk_format)
                    .unwrap_or_else(|| {
                        unknown_storage = true;
                        false
                    });
                (vk_format, storage)
            }
            TargetFormat::Depth(depth_format) => (self.host_depth_format(depth_format), false),
        };
        let reuse_clean_id = clean_same_key_id.filter(|&cid| {
            clean_ids.iter().all(|&other| other == cid)
                && self.mirror.get(next.key).is_some_and(|s| {
                    s.image_id == cid
                        && !s.is_partial()
                        && !s.dirty_on_gpu
                        && s.base_format == target_vk_format
                        && s.supports_storage == target_supports_storage
                })
        });
        let image_id = reuse_clean_id.unwrap_or_else(|| self.alloc_image_id());
        let next_snap = drawn_snapshot(next.key, image_id, target_vk_format, target_supports_storage);

        let mut removed = Vec::with_capacity(
            removed_drawn
                .len()
                .saturating_add(clean_ids.len())
                .saturating_add(usize::from(clean_same_key_id.is_some())),
        );
        removed.extend_from_slice(&removed_drawn);
        if reuse_clean_id.is_none() {
            if let Some(clean_id) = clean_same_key_id {
                removed.push(clean_id);
            }
            removed.extend_from_slice(clean_ids);
        } else if let Some(cid) = reuse_clean_id {
            self.validated_clean_surfaces.remove(&cid);
        }

        let work_seq = work_seqs.next()?;
        let pre_mark_seq = self.next_pre_mark_seq();
        let trimmed_entries = (!trimmed_sources.is_empty()).then(|| {
            trimmed_sources
                .iter()
                .map(|(id, rows)| (*id, true, Arc::clone(rows)))
                .collect()
        });
        let has_trimmed_pre_mark = trimmed_entries.is_some();
        self.dirty_surfaces.pre_mark_with_leftovers(
            pre_mark_seq,
            Arc::clone(&next_rows_arc),
            trimmed_entries,
        );

        let marks = [(image_id, next_rows, !uncovered.is_empty())];
        let mut stack_trims: [(u64, &[(u64, u64)]); 8] = [(0, &[][..]); 8];
        let mut heap_trims: Vec<(u64, &[(u64, u64)])> = Vec::new();
        let trim_refs: &[(u64, &[(u64, u64)])] = if trim_cuts.len() <= stack_trims.len() {
            for (slot, (id, cut)) in stack_trims.iter_mut().zip(trim_cuts.iter()) {
                *slot = (*id, cut.as_deref().unwrap_or(next_rows));
            }
            stack_trims.get(..trim_cuts.len()).unwrap_or(&[])
        } else {
            heap_trims.extend(
                trim_cuts
                    .iter()
                    .map(|(id, cut)| (*id, cut.as_deref().unwrap_or(next_rows))),
            );
            heap_trims.as_slice()
        };
        if let Err(err) = bus.mark_and_trim_gpu_image_producers_batch(
            &marks,
            trim_refs,
            &removed_drawn,
            work_seq,
        ) {
            self.give_up_hand_over(&[image_id], pre_mark_seq, bus);
            return Err(err);
        }
        self.note_written(image_id, next_rows, work_seq);

        if !self.partial_clean_watches.is_empty() {
            self.partial_clean_watches.remove(next.key);
            for src_key in watch_keys {
                self.partial_clean_watches.remove(src_key);
            }
        }
        // Release the caller's `SurfaceList` handle before mutating `self.mirror` so `SharedList`
        // mutates chunks in-place (`Arc::strong_count == 1`) instead of CoW-cloning 32-item chunks.
        *snapshots = SurfaceList::default();
        let (expected_surface_count, expected_dirty_count) = self
            .apply_optimistic_surface_updates_with_trims_and_cuts(
                vec![next_snap],
                &removed,
                &trimmed_sources,
                trim_refs,
                unknown_storage,
            );
        *snapshots = self.mirror.list();
        let mut worker_removed_ids = removed_drawn;
        if reuse_clean_id.is_none()
            && let Some(clean_id) = clean_same_key_id
        {
            worker_removed_ids.push(clean_id);
        }
        let trim_req = Box::new(TrimAndCreateSurfaceReq {
            target_key: next.key.clone(),
            format,
            packing: packing.clone(),
            image_id,
            removed_source_ids: worker_removed_ids,
            trimmed_sources,
        });
        let optimistic_sync = OptimisticSurfaceSync {
            pre_mark_seq,
            expected_surface_count,
            expected_dirty_count,
        };
        if self.defer_clear_trims_active {
            self.deferred_clear_trims
                .push(super::image_stage::DeferredClearTrim {
                    target: *target,
                    req: trim_req,
                    sync: optimistic_sync,
                    has_trimmed_pre_mark,
                    image_id,
                });
        } else {
            let sent = self.send_async_worker_msg(WorkerMsg::TrimAndCreateSurfaceAsync(Box::new(
                super::worker::TrimAndCreateSurfaceAsyncMsg {
                    target: *target,
                    req: trim_req,
                    optimistic_sync,
                },
            )));
            if let Err(err) = sent {
                self.give_up_hand_over(&[image_id], pre_mark_seq, bus);
                return Err(err);
            }
            if has_trimmed_pre_mark {
                self.dirty_surfaces.mark_leftover_pre_mark_sent(pre_mark_seq);
            }
        }
        for &(src_id, ..) in drawn {
            self.clear_only_surface_ids.remove(&src_id);
        }
        self.clear_only_surface_ids.remove(&image_id);
        self.perf.hand_overs.fetch_add(1, Ordering::Relaxed);
        self.perf.in_place_trims.fetch_add(1, Ordering::Relaxed);
        self.resident_write_seq = self.resident_write_seq.wrapping_add(1);
        if let Some(heap) = &mut self.cached_bindless_heap {
            heap.mark_crop_dirty_for_ranges(next_rows);
        }
        Ok(HandedOver::Done)
    }

    /// Sends any deferred in-place surface trims as standalone `TrimAndCreateSurfaceAsync`
    /// messages before a fallback landing, eviction, or synchronous worker RPC.
    pub(super) fn flush_deferred_clear_trims(
        &mut self,
        bus: &mut dyn GpuMemoryBus,
    ) -> Result<(), GpuExecError> {
        if self.deferred_clear_trims.is_empty() {
            return Ok(());
        }
        let trims = std::mem::take(&mut self.deferred_clear_trims);
        for t in trims {
            let sent = self.send_async_worker_msg(WorkerMsg::TrimAndCreateSurfaceAsync(Box::new(
                super::worker::TrimAndCreateSurfaceAsyncMsg {
                    target: t.target,
                    req: t.req,
                    optimistic_sync: t.sync,
                },
            )));
            if let Err(err) = sent {
                self.give_up_hand_over(&[t.image_id], t.sync.pre_mark_seq, bus);
                return Err(err);
            }
            if t.has_trimmed_pre_mark {
                self.dirty_surfaces
                    .mark_leftover_pre_mark_sent(t.sync.pre_mark_seq);
            }
        }
        Ok(())
    }

    /// Discards the new image producer marks and cancels the pending pre-mark when a hand-over
    /// fails. On an in-place trim failure after the atomic ledger batch (dead worker), old
    /// producers were already trimmed in the ledger; the caller surfaces the worker error.
    pub(super) fn give_up_hand_over(
        &mut self,
        new_ids: &[u64],
        pre_mark_seq: u64,
        bus: &mut dyn GpuMemoryBus,
    ) {
        for &image_id in new_ids {
            self.discard_written(image_id, bus);
        }
        self.dirty_surfaces.cancel_pre_mark(pre_mark_seq);
        self.cached_mirror_epoch = 0;
    }
}

/// Makes the images of `added` the owners of their bytes, and gives what guest memory has of them
/// in `ranges`, one after the other. The mark comes first: a write of the guest is either in the
/// bytes that are read or waits for the new image.
///
/// `takes_from_memory` says whether they take bytes that guest memory had, also when nobody reads
/// them. Otherwise the pages stay with the GPU, and what others read from memory stays as it was.
fn take_memory(
    added: &[ResidentSurfaceSnapshot],
    rows: &[Arc<[(u64, u64)]>],
    discard_ids: &[u64],
    takes_from_memory: bool,
    ranges: &[(u64, u64)],
    work_seq: WorkSeq,
    bus: &mut dyn GpuMemoryBus,
) -> Result<Vec<u8>, GpuExecError> {
    #[expect(
        clippy::type_complexity,
        reason = "spelled out where it is used, and nowhere else"
    )]
    let mut stack_items: [(u64, &[(u64, u64)], bool); 8] = [(0, &[][..], false); 8];
    #[expect(
        clippy::type_complexity,
        reason = "spelled out where it is used, and nowhere else"
    )]
    let mut heap_items: Vec<(u64, &[(u64, u64)], bool)> = Vec::new();
    #[expect(
        clippy::type_complexity,
        reason = "spelled out where it is used, and nowhere else"
    )]
    let batch_items: &[(u64, &[(u64, u64)], bool)] = if added.len() <= stack_items.len() {
        for (idx, (slot, (snap, rows))) in stack_items
            .iter_mut()
            .zip(added.iter().zip(rows))
            .enumerate()
        {
            // Only `next` (index 0) bumps unchanged epochs when it takes bytes from guest memory;
            // `plan.rest` always moves already-GPU-owned pixels and must not bump unchanged epochs.
            let bump_if_unchanged = idx == 0 && takes_from_memory;
            *slot = (snap.image_id, rows, bump_if_unchanged);
        }
        stack_items.get(..added.len()).unwrap_or(&[])
    } else {
        heap_items.reserve(added.len());
        for (idx, (snap, rows)) in added.iter().zip(rows).enumerate() {
            let bump_if_unchanged = idx == 0 && takes_from_memory;
            heap_items.push((snap.image_id, rows, bump_if_unchanged));
        }
        heap_items.as_slice()
    };
    // Atomically mark new surfaces and retire superseded source surfaces under one coherence gate
    // lock (`One(old) -> One(new)` single-pass fast path, zero `Two`-owner intermediate churn).
    if discard_ids.is_empty() {
        bus.mark_gpu_image_producers_batch(batch_items, work_seq)?;
    } else {
        bus.mark_and_trim_gpu_image_producers_batch(batch_items, &[], discard_ids, work_seq)?;
    }
    let len = ranges
        .iter()
        .fold(0_u64, |sum, &(_, len)| sum.saturating_add(len));
    let unreadable = GpuExecError::InvalidSurface("hand_over_memory_is_not_readable");
    let mut bytes = vec![0; usize::try_from(len).map_err(|_| unreadable)?];
    let mut left = bytes.as_mut_slice();
    for &(start, len) in ranges {
        let (piece, others) = usize::try_from(len)
            .ok()
            .and_then(|len| left.split_at_mut_checked(len))
            .ok_or(unreadable)?;
        if !bus.read_marked_physical_bytes(start, piece) {
            return Err(unreadable);
        }
        left = others;
    }
    Ok(bytes)
}
