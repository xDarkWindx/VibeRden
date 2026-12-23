//! Gives an image what a game drew to others on the same guest memory, on the GPU.

use std::sync::Arc;
use std::sync::atomic::Ordering;

use viberden_gpu_core::maxwell::{
    Fermi2dSurface, Fermi2dSurfaceLayout, GpuExecError, GpuMemoryBus,
};
use viberden_types::GpuVAddr;

use super::VkMaxwell3dSink;
use super::residency::TargetSurface;
use super::worker::{ActiveSessionKey, OptimisticSurfaceSync, WorkerMsg};
use crate::maxwell_3d::{HandOverReq, ResidentSurfaceSnapshot, TargetFormat};
use crate::resident_surfaces::{
    RESIDENT_SURFACE_MAX_ENTRIES, ResidentSurfaceKey, ResidentSurfaceLayout,
    ResidentSurfacePackingMeta, ranges_overlap,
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

fn drawn_snapshot(
    key: &ResidentSurfaceKey,
    image_id: u64,
    base_format: ash::vk::Format,
    supports_storage: bool,
) -> ResidentSurfaceSnapshot {
    let bytes = u64::from(key.width)
        .saturating_mul(u64::from(key.height))
        .saturating_mul(u64::from(key.bpp_bytes));
    ResidentSurfaceSnapshot {
        handle: None,
        key: key.clone(),
        image_id,
        base_format,
        supports_storage,
        dirty_on_gpu: true,
        region_write_epoch: None,
        page_stamps: Arc::from([]),
        footprint_bytes: usize::try_from(bytes).unwrap_or(usize::MAX),
        last_used_seq: 0,
    }
}

impl VkMaxwell3dSink {
    /// Makes the image of `next` with what the surfaces under it hold. The bytes that they had
    /// around it go to surfaces of plain bytes, so guest memory is as old as before and each byte
    /// still has one image that owes it.
    ///
    /// `kept` are surfaces that the same operation uses, which have to stay, and `superseded` those
    /// that another one of them takes the place of.
    pub(super) fn try_hand_over(
        &mut self,
        next: &NextSurface<'_>,
        kept: &[NextSurface<'_>],
        superseded: &[u64],
        target: &ActiveSessionKey,
        bus: &mut dyn GpuMemoryBus,
    ) -> Result<HandedOver, GpuExecError> {
        let Some((format, packing)) = next.image else {
            return Ok(HandedOver::Refused("only_from_memory"));
        };
        if !self.image_alias_on_gpu {
            return Ok(HandedOver::Refused("policy"));
        }
        if !self.device_caps_synced || self.worker.is_none() || self.cached_mirror_epoch == 0 {
            return Ok(HandedOver::Refused("no_session"));
        }
        if self.mirror.snapshots.len() >= RESIDENT_SURFACE_MAX_ENTRIES.saturating_sub(64) {
            return Ok(HandedOver::Refused("too_many_surfaces"));
        }
        if self.mirror.by_key.contains_key(next.key) {
            return Ok(HandedOver::Refused("already_there"));
        }
        let snapshots = Arc::clone(&self.mirror.snapshots);
        let under = |snap: &&ResidentSurfaceSnapshot| {
            ranges_overlap(&snap.key.phys_ranges, &next.key.phys_ranges)
        };
        let (drawn, clean): (Vec<_>, Vec<_>) = snapshots
            .iter()
            .filter(under)
            .partition(|snap| snap.dirty_on_gpu);
        if drawn.iter().chain(&clean).any(|snap| {
            superseded.contains(&snap.image_id) || kept.iter().any(|other| *other.key == snap.key)
        }) {
            return Ok(HandedOver::Refused("in_use"));
        }
        let sources: Vec<&ResidentSurfaceKey> = drawn.iter().map(|snap| &snap.key).collect();
        let plan = match HandOver::plan(next.key, &sources) {
            Ok(plan) => plan,
            Err(why) => return Ok(HandedOver::Refused(why)),
        };
        let mut from_memory = Vec::new();
        for &(start, len) in &plan.from_memory {
            let at = from_memory.len();
            let Some(end) = usize::try_from(len)
                .ok()
                .and_then(|len| at.checked_add(len))
            else {
                return Ok(HandedOver::Refused("too_many_bytes"));
            };
            from_memory.resize(end, 0);
            let read = from_memory
                .get_mut(at..)
                .is_some_and(|bytes| bus.read_physical_bytes(start, bytes));
            if !read {
                return Ok(HandedOver::Refused("memory_is_owed"));
            }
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
        let removed: Vec<u64> = snapshots
            .iter()
            .filter(|snap| {
                drawn.iter().any(|old| old.image_id == snap.image_id)
                    || (!snap.dirty_on_gpu
                        && added
                            .iter()
                            .any(|new| ranges_overlap(&snap.key.phys_ranges, &new.key.phys_ranges)))
            })
            .map(|snap| snap.image_id)
            .collect();
        let owed: Vec<(u64, u64)> = added
            .iter()
            .flat_map(|snap| snap.key.phys_ranges.iter().copied())
            .collect();

        let pre_mark_seq = self.next_pre_mark_seq();
        self.dirty_surfaces
            .pre_mark(pre_mark_seq, Arc::from(owed.as_slice()));
        let work_seq = self.next_work_seq();
        for snap in &added {
            let marked =
                bus.mark_gpu_image_producer_ranges(snap.image_id, &snap.key.phys_ranges, work_seq);
            if let Err(err) = marked {
                self.dirty_surfaces.retire_pre_marks(pre_mark_seq);
                self.cached_mirror_epoch = 0;
                return Err(err);
            }
        }
        for old in &drawn {
            bus.discard_gpu_image_producer(old.image_id)?;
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
            }),
            optimistic_sync: OptimisticSurfaceSync {
                pre_mark_seq,
                expected_surface_count,
                expected_dirty_count,
            },
        });
        if let Err(err) = sent {
            self.dirty_surfaces.retire_pre_marks(pre_mark_seq);
            self.cached_mirror_epoch = 0;
            return Err(err);
        }
        self.perf.hand_overs.fetch_add(1, Ordering::Relaxed);
        self.resident_write_seq = self.resident_write_seq.wrapping_add(1);
        if let Some(heap) = &mut self.cached_bindless_heap {
            heap.mark_crop_dirty_for_ranges(&owed);
        }
        Ok(HandedOver::Done)
    }
}
