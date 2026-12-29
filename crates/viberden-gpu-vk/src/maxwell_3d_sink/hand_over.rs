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
    HandOverReq, ResidentSurfaceSnapshot, SurfaceList, TargetFormat, surface_bytes,
};
use crate::resident_surfaces::{
    ResidentSurfaceKey, ResidentSurfaceLayout, ResidentSurfacePackingMeta,
};
use crate::surface_bytes::HandOver;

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
        snapshots: &SurfaceList,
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
        if self.mirror.get(next.key).is_some() {
            return Ok(HandedOver::Refused("already_there"));
        }
        let (drawn, clean): (Vec<_>, Vec<_>) = self
            .mirror
            .surfaces(snapshots)
            .on(&next.key.rows())
            .into_iter()
            .map(|snap| (snap.image_id, &snap.key, snap.dirty_on_gpu))
            .partition(|&(.., drawn)| drawn);
        if drawn.iter().chain(&clean).any(|&(image_id, key, _)| {
            superseded.contains(&image_id) || kept.iter().any(|other| other.key == key)
        }) {
            return Ok(HandedOver::Refused("in_use"));
        }
        let sources: Vec<&ResidentSurfaceKey> = drawn.iter().map(|&(_, key, _)| key).collect();
        let mut plan = match HandOver::plan(next.key, &sources) {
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
        let surfaces = self.mirror.surfaces(snapshots);
        let mut removed: Vec<u64> = drawn.iter().map(|&(image_id, ..)| image_id).collect();
        for new in &added {
            removed.extend(surfaces.replaced_by(&new.key));
        }
        let rows: Vec<Arc<[(u64, u64)]>> = added.iter().map(|snap| snap.key.rows()).collect();
        let owed: Vec<(u64, u64)> = rows.iter().flat_map(|rows| rows.iter().copied()).collect();

        let work_seq = work_seqs.next()?;
        let pre_mark_seq = self.next_pre_mark_seq();
        self.dirty_surfaces
            .pre_mark(pre_mark_seq, Arc::from(owed.as_slice()));
        if rows.len() > 1 {
            let leftover_owed: Vec<(u64, u64)> = rows
                .get(1..)
                .unwrap_or(&[])
                .iter()
                .flat_map(|r| r.iter().copied())
                .collect();
            self.dirty_surfaces
                .pre_mark_leftovers(pre_mark_seq, Arc::from(leftover_owed.as_slice()));
        }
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
        let taken = take_memory(
            &added,
            &rows,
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
        let (expected_surface_count, expected_dirty_count) =
            self.apply_optimistic_surface_updates(added, &removed, unknown_storage);
        let sent = self.send_async_worker_msg(WorkerMsg::HandOverAsync {
            target: *target,
            req: Box::new(HandOverReq {
                plan,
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
        });
        if let Err(err) = sent {
            self.give_up_hand_over(new_ids, pre_mark_seq, bus);
            return Err(err);
        }
        // Only now do the old ones owe nothing: an access of the guest that lands in between finds
        // either them or the new ones at the worker.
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
        if let Err(err) = bus.discard_gpu_image_producers_batch(drawn_ids) {
            self.cached_mirror_epoch = 0;
            return Err(err);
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
            heap.mark_crop_dirty_for_ranges(&owed);
        }
        Ok(HandedOver::Done)
    }

    /// Leaves the old images owing what they did. The error that led here goes to the caller.
    fn give_up_hand_over(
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
    bus.mark_gpu_image_producers_batch(batch_items, work_seq)?;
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
