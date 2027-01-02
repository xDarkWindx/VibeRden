//! Which textures of the bindless heap are read from surfaces.
//!
//! A heap may name thousands of textures over as many surfaces, and a frame makes, drops or draws
//! a few of those. Only the textures over their memory are looked at again.

use std::sync::Arc;

use viberden_gpu_core::maxwell::GpuMemoryBus;

use super::bindless_heap::{
    CachedBindlessHeapState, HEAP_SLOT_BITSET_WORDS, MAX_INCREMENTAL_HEAP_PATCH,
    bump_heap_follow_page_val, mark_slot, match_candidate_against_surface,
};
use super::texture_cache::ArmedRegionEpochs;
use crate::maxwell_3d::{MipChainSlice, ResidentSurfaceSnapshot, ResidentTexBinding, SurfaceList};
use crate::resident_surfaces::{FxHashMap, ResidentSurfaceKey, ranges_overlap};

/// Stretches of memory, `(start, end)`, in ascending order that neither overlap nor touch.
#[derive(Debug, Default)]
struct Stretches(Vec<(u64, u64)>);

impl Stretches {
    /// From `(start, len)` ranges.
    fn new<'a>(ranges: impl Iterator<Item = &'a (u64, u64)>) -> Self {
        let mut all: Vec<(u64, u64)> = ranges
            .filter(|&&(_, len)| len > 0)
            .map(|&(start, len)| (start, start.saturating_add(len)))
            .collect();
        all.sort_unstable();
        let mut stretches: Vec<(u64, u64)> = Vec::with_capacity(all.len());
        for (start, end) in all {
            match stretches.last_mut() {
                Some(last) if start <= last.1 => last.1 = last.1.max(end),
                _ => stretches.push((start, end)),
            }
        }
        Self(stretches)
    }

    /// `ranges` are `(start, len)`.
    fn overlap(&self, ranges: &[(u64, u64)]) -> bool {
        !self.0.is_empty()
            && ranges.iter().any(|&(start, len)| {
                let next = self.0.partition_point(|&(_, end)| end <= start);
                self.0
                    .get(next)
                    .is_some_and(|&(other, _)| other < start.saturating_add(len))
            })
    }
}

struct Seen {
    ranges: Arc<[(u64, u64)]>,
    /// Owned subset when the surface has been trimmed in place (`None` = whole surface).
    owned_rows: Option<Arc<[(u64, u64)]>>,
    /// It holds bytes that guest memory lacks.
    drawn: bool,
    /// A texture may be read from it directly as a whole surface.
    usable: bool,
    /// Armed 2 MiB region epochs captured when a clean surface was validated, avoiding full
    /// 4 KiB page-stamp walks whenever an unrelated page elsewhere bumps `armed_invalidation_epoch`.
    region_epochs: ArmedRegionEpochs,
    round: u64,
}

/// The surfaces that the heap was last matched against, by image.
#[derive(Default)]
pub(super) struct SeenSurfaces {
    by_image: FxHashMap<u64, Seen>,
    round: u64,
    last_armed_epoch: Option<u64>,
    last_host_epoch: Option<u64>,
    clean_regions: ArmedRegionEpochs,
    has_untracked_clean: bool,
}

impl SeenSurfaces {
    pub(super) fn of(surfaces: &SurfaceList, bus: &dyn GpuMemoryBus) -> Self {
        let mut seen = Self::default();
        let _ = seen.follow(surfaces, bus);
        seen
    }

    /// Compares `surfaces` with those of the last time and keeps them for the next. Returns the
    /// memory of the ones that came, left or changed state, plus whether any clean surface was
    /// added, removed, or changed state. The first time that is all of them.
    fn follow(&mut self, surfaces: &SurfaceList, bus: &dyn GpuMemoryBus) -> (Stretches, bool) {
        self.round = self.round.wrapping_add(1);
        let round = self.round;
        // Capture epochs before validating so any concurrent invalidation is caught next call.
        let cur_armed = bus.armed_invalidation_epoch();
        let cur_host = bus.host_mapping_epoch();
        let armed_clean = cur_armed.is_some()
            && cur_armed == self.last_armed_epoch
            && cur_host == self.last_host_epoch;
        let mut changed: Vec<Arc<[(u64, u64)]>> = Vec::new();
        let mut any_clean_changed = false;
        let mut clean_slices_changed = false;
        let mut matched_existing = 0_usize;
        let mut inserted_new = 0_usize;
        for surface in surfaces.iter() {
            let ranges = &surface.key.phys_ranges;
            let drawn = surface.dirty_on_gpu;
            let partial = surface.is_partial();
            if let Some(seen) = self.by_image.get_mut(&surface.image_id) {
                matched_existing = matched_existing.saturating_add(1);
                if drawn
                    && !partial
                    && seen.drawn
                    && seen.usable
                    && seen.owned_rows.is_none()
                    && surface.owned_rows.is_none()
                {
                    // Fast path for the dominant unchanged full dirty surface: zero Arc clones.
                    seen.round = round;
                    continue;
                }
                let usable = if partial {
                    false
                } else if drawn {
                    true
                } else if surface.page_stamps.is_empty() {
                    false
                } else if !seen.drawn && !seen.usable {
                    // Monotonic page epochs never move backwards: once a clean surface's
                    // stamps are invalidated, it stays unusable until replaced or drawn again.
                    false
                } else if armed_clean && !seen.drawn && seen.usable {
                    // Already validated with RO stamps at the exact same armed/host epochs.
                    true
                } else if !seen.drawn
                    && seen.usable
                    && cur_host == self.last_host_epoch
                    && !seen.region_epochs.is_empty()
                    && seen.region_epochs.is_valid(bus)
                {
                    // None of this clean surface's 2 MiB regions suffered an armed disarm.
                    true
                } else {
                    bump_heap_follow_page_val();
                    let ok = bus.validate_gpu_page_epochs(&surface.page_stamps);
                    seen.region_epochs = if ok {
                        ArmedRegionEpochs::capture(bus, &surface.page_stamps)
                    } else {
                        ArmedRegionEpochs::NONE
                    };
                    clean_slices_changed = true;
                    ok
                };
                let owned_changed = seen.owned_rows != surface.owned_rows;
                if (seen.drawn, seen.usable) != (drawn, usable) || owned_changed {
                    changed.push(Arc::clone(ranges));
                    if !drawn || !seen.drawn {
                        any_clean_changed = true;
                        clean_slices_changed = true;
                    }
                    if owned_changed {
                        seen.owned_rows.clone_from(&surface.owned_rows);
                    }
                }
                if drawn && !seen.drawn {
                    seen.region_epochs = ArmedRegionEpochs::NONE;
                }
                (seen.drawn, seen.usable, seen.round) = (drawn, usable, round);
            } else {
                let (usable, region_epochs) = if partial {
                    (false, ArmedRegionEpochs::NONE)
                } else if drawn {
                    (true, ArmedRegionEpochs::NONE)
                } else if surface.page_stamps.is_empty() {
                    (false, ArmedRegionEpochs::NONE)
                } else {
                    bump_heap_follow_page_val();
                    let ok = bus.validate_gpu_page_epochs(&surface.page_stamps);
                    let regs = if ok {
                        ArmedRegionEpochs::capture(bus, &surface.page_stamps)
                    } else {
                        ArmedRegionEpochs::NONE
                    };
                    (ok, regs)
                };
                changed.push(Arc::clone(ranges));
                if !drawn {
                    any_clean_changed = true;
                    clean_slices_changed = true;
                }
                self.by_image.insert(
                    surface.image_id,
                    Seen {
                        ranges: Arc::clone(ranges),
                        owned_rows: surface.owned_rows.clone(),
                        drawn,
                        usable,
                        region_epochs,
                        round,
                    },
                );
                inserted_new = inserted_new.saturating_add(1);
            }
        }
        if matched_existing.saturating_add(inserted_new) != self.by_image.len() {
            self.by_image.retain(|_, seen| {
                if seen.round != round {
                    changed.push(Arc::clone(&seen.ranges));
                    if !seen.drawn {
                        any_clean_changed = true;
                        clean_slices_changed = true;
                    }
                }
                seen.round == round
            });
        }
        if clean_slices_changed || cur_host != self.last_host_epoch {
            let mut untracked = false;
            let mut any_clean_regions = false;
            for seen in self.by_image.values() {
                if !seen.drawn && seen.usable {
                    if seen.region_epochs.is_empty() {
                        untracked = true;
                    } else {
                        any_clean_regions = true;
                    }
                }
            }
            self.has_untracked_clean = untracked;
            self.clean_regions = if !any_clean_regions {
                ArmedRegionEpochs::NONE
            } else if let Some(merged) = ArmedRegionEpochs::merge_from(
                bus,
                self.by_image
                    .values()
                    .filter(|s| !s.drawn && s.usable && !s.region_epochs.is_empty())
                    .map(|s| &s.region_epochs),
            ) {
                merged
            } else {
                let mut slices: Vec<&[(viberden_types::PageIndex, viberden_types::ContentEpoch)]> =
                    Vec::new();
                for surface in surfaces.iter() {
                    if !surface.dirty_on_gpu
                        && !surface.page_stamps.is_empty()
                        && self
                            .by_image
                            .get(&surface.image_id)
                            .is_some_and(|s| !s.drawn && s.usable)
                    {
                        slices.push(&surface.page_stamps);
                    }
                }
                if slices.is_empty() {
                    ArmedRegionEpochs::NONE
                } else {
                    ArmedRegionEpochs::capture_from_slices(bus, &slices)
                }
            };
        }
        self.last_armed_epoch = cur_armed;
        self.last_host_epoch = cur_host;
        (
            Stretches::new(changed.iter().flat_map(|ranges| ranges.iter())),
            any_clean_changed,
        )
    }

    /// Whether armed/host invalidation epochs (or all tracked clean-surface 2 MiB armed regions)
    /// match the last `follow()` snapshot.
    #[inline]
    pub(super) fn armed_clean(&mut self, bus: &dyn GpuMemoryBus) -> bool {
        let cur_host = bus.host_mapping_epoch();
        if cur_host != self.last_host_epoch {
            return false;
        }
        let cur_armed = bus.armed_invalidation_epoch();
        if cur_armed.is_some() && cur_armed == self.last_armed_epoch {
            return true;
        }
        if !self.has_untracked_clean
            && !self.clean_regions.is_empty()
            && self.clean_regions.is_valid(bus)
        {
            self.last_armed_epoch = cur_armed;
            return true;
        }
        false
    }

    fn is_usable(&self, surface: &ResidentSurfaceSnapshot) -> bool {
        self.by_image
            .get(&surface.image_id)
            .is_some_and(|seen| seen.usable)
    }
}

/// The slots that `match_surfaces` found another surface for, or the same one changed.
#[derive(Debug, Default)]
pub(super) struct RematchedSlots {
    /// `resident_slots` from this place on.
    pub(super) first_surface: usize,
    /// Places in `mip_chain_slots`, in ascending order.
    pub(super) chains: Vec<usize>,
}

/// More descriptors have to be resolved again than a patch may hold.
#[derive(Debug)]
pub(super) struct TooManySlots;

impl CachedBindlessHeapState {
    /// Brings the slots that are read from surfaces to `surfaces`. `everything` looks at all of
    /// them and not only at those over memory that changed hands.
    ///
    /// Slots that have to be resolved from their descriptor go to `changed_tics`, whose slots are
    /// the bits of `scratch_changed_tic_bits`.
    pub(super) fn match_surfaces(
        &mut self,
        surfaces: &SurfaceList,
        everything: bool,
        changed_tics: &mut Vec<(u32, [u32; 8])>,
        bus: &dyn GpuMemoryBus,
    ) -> Result<RematchedSlots, TooManySlots> {
        let (changed, any_clean_changed) = self.seen_surfaces.follow(surfaces, bus);
        if !everything && changed.0.is_empty() {
            super::bindless_heap::bump_heap_slow_match_empty();
            return Ok(self.no_rematched_slots());
        }
        super::bindless_heap::bump_heap_slow_match_work();
        self.deferred_dirty_writes.clear();
        let touched = |ranges: &[(u64, u64)]| everything || changed.overlap(ranges);
        let there: Vec<&ResidentSurfaceSnapshot> = surfaces
            .iter()
            .filter(|surface| touched(&surface.key.phys_ranges))
            .collect();
        let found = &mut *self.scratch_resolved_slot_bits;
        found.fill(0);
        let mut again: Vec<u32> = Vec::new();

        // Textures that one surface holds.
        let mut left: Vec<u32> = Vec::new();
        self.resident_slots.retain(|slot| {
            let stays = !touched(&slot.surface_key.phys_ranges);
            if stays {
                mark_slot(found, slot.slot);
            } else {
                left.push(slot.slot);
            }
            stays
        });
        let first_surface = self.resident_slots.len();
        for surface in &there {
            let Some(&(first, _)) = surface.key.phys_ranges.first() else {
                continue;
            };
            if !self.seen_surfaces.is_usable(surface) {
                continue;
            }
            for texture in self.resident_candidates.starting_at(first) {
                if !has_slot(found, texture.slot)
                    && let Some(slot) = match_candidate_against_surface(texture, surface)
                {
                    mark_slot(found, slot.slot);
                    self.resident_slots.push(slot);
                }
            }
        }

        // Textures put together from several. One of those surfaces may be another image with the
        // same key by now.
        let mut chains = Vec::new();
        let mip_chains_before = self.mip_chain_slots.len();
        if !self.mip_chain_slots.is_empty() {
            let usable: FxHashMap<&ResidentSurfaceKey, bool> = there
                .iter()
                .filter(|surface| !surface.is_partial())
                .map(|surface| (&surface.key, self.seen_surfaces.is_usable(surface)))
                .collect();
            let mut place = 0_usize;
            self.mip_chain_slots.retain(|chain| {
                let mut changed = false;
                let whole = chain.mips.iter().all(|slice| {
                    if slice.converted.is_some() {
                        !slice.surfaces().any(|key| touched(&key.phys_ranges))
                    } else {
                        !touched(&slice.surface.phys_ranges) || {
                            changed = true;
                            usable.get(&slice.surface).copied().unwrap_or(false)
                        }
                    }
                });
                let stays = whole && !has_slot(found, chain.slot);
                if stays {
                    mark_slot(found, chain.slot);
                    if changed {
                        chains.push(place);
                    }
                    place = place.saturating_add(1);
                } else {
                    again.push(chain.slot);
                }
                stays
            });
        }
        let mip_chains_removed = self.mip_chain_slots.len() != mip_chains_before;

        // Textures that wait for the surfaces of all their levels.
        self.last_drawn.clear();
        if !self.mip_chain_candidates.is_empty() {
            // Pre-filter candidates overlapping `changed`: avoids scanning all surfaces on every
            // topology bump when zero mip-chain candidates overlap the touched physical range.
            let any_mc_candidate_touched = self.mip_chain_candidates.all().iter().any(|texture| {
                texture.first_slice_phys.is_some()
                    && !has_slot(found, texture.slot)
                    && texture.phys_ranges.as_deref().is_none_or(&touched)
            });
            if any_mc_candidate_touched {
                for surface in surfaces.iter() {
                    let Some(&(first, _)) = surface.key.phys_ranges.first() else {
                        continue;
                    };
                    for texture in self.mip_chain_candidates.starting_at(first) {
                        let over_change = texture.phys_ranges.as_deref().is_none_or(&touched);
                        if over_change && !has_slot(found, texture.slot) {
                            again.push(texture.slot);
                        }
                    }
                }
            }
        }
        // Textures that were left out for a surface over a part of them.
        for (&slot, texture) in &self.covered {
            if (texture.ranges.is_empty() || touched(&texture.ranges)) && !has_slot(found, slot) {
                again.push(slot);
            }
        }
        let resident_slots_changed = !left.is_empty() || self.resident_slots.len() != first_surface;
        // Without a surface they go back to guest memory or to nothing.
        again.extend(left.into_iter().filter(|&slot| !has_slot(found, slot)));

        for slot in again {
            if !mark_slot(&mut self.scratch_changed_tic_bits, slot) {
                continue;
            }
            changed_tics.push((slot, self.places.words(slot)));
            if changed_tics.len() > MAX_INCREMENTAL_HEAP_PATCH {
                return Err(TooManySlots);
            }
        }
        if resident_slots_changed || mip_chains_removed {
            self.refresh_has_crop_slots();
        }
        if everything || any_clean_changed {
            self.refresh_followed_clean_keys(surfaces);
        }
        Ok(RematchedSlots {
            first_surface,
            chains,
        })
    }

    pub(super) fn refresh_followed_clean_keys(&mut self, surfaces: &SurfaceList) {
        self.followed_clean_ids.clear();
        let has_res = !self.resident_candidates.is_empty();
        let has_mip_cand = !self.mip_chain_candidates.is_empty();
        let has_mip_slots = !self.mip_chain_slots.is_empty();
        if !has_res && !has_mip_cand && !has_mip_slots {
            self.follows_mirror = false;
            return;
        }
        let mut follows = false;
        let mut overflow_keys = false;
        for surface in surfaces
            .iter()
            .filter(|surface| !surface.dirty_on_gpu && !surface.is_partial())
        {
            let ranges = &surface.key.phys_ranges;
            let under = ranges.first().is_some_and(|&(first, _)| {
                (has_res && self.resident_candidates.has_first_phys(first))
                    || (has_mip_cand && self.mip_chain_candidates.has_first_phys(first))
            }) || (has_mip_slots && self.is_under_a_chain(ranges));
            if under {
                follows = true;
                if self.followed_clean_ids.len() < 512 {
                    self.followed_clean_ids.push(surface.image_id);
                } else {
                    overflow_keys = true;
                    break;
                }
            }
        }
        if overflow_keys {
            self.followed_clean_ids.clear();
        }
        self.follows_mirror = follows;
    }

    /// What the slots of `new` and the copies that draws left behind need now. A copy of a surface
    /// in `active_write_ranges` waits for the end of the pass that draws into it, unless it is new.
    pub(super) fn owed_bindings(
        &mut self,
        new: &RematchedSlots,
        active_write_ranges: &[(u64, u64)],
    ) -> Vec<ResidentTexBinding> {
        let mut bindings = Vec::new();
        self.last_drawn.clear();
        for at in std::mem::take(&mut self.dirty_crop_slots) {
            let Some(slot) = self.resident_slots.get_mut(at) else {
                continue;
            };
            let drawing = ranges_overlap(&slot.surface_key.phys_ranges, active_write_ranges);
            if !drawing || at >= new.first_surface {
                bindings.push(slot.to_binding(true));
            }
            slot.crop_dirty = drawing;
            if drawing {
                self.dirty_crop_slots.push(at);
            }
        }
        let new_surfaces = self.resident_slots.get(new.first_surface..);
        bindings.extend(
            new_surfaces
                .unwrap_or_default()
                .iter()
                .filter(|slot| slot.copy_extent.is_none())
                .map(|slot| slot.to_binding(false)),
        );
        for &at in &new.chains {
            if let Some(chain) = self.mip_chain_slots.get_mut(at)
                && !std::mem::replace(&mut chain.dirty, true)
            {
                self.dirty_mip_chain_slots.push(at);
            }
        }
        for at in std::mem::take(&mut self.dirty_mip_chain_slots) {
            let Some(chain) = self.mip_chain_slots.get_mut(at) else {
                continue;
            };
            let drawing = chain
                .mips
                .iter()
                .flat_map(MipChainSlice::surfaces)
                .any(|surface| ranges_overlap(&surface.phys_ranges, active_write_ranges));
            if !drawing || new.chains.binary_search(&at).is_ok() {
                bindings.push(chain.to_binding());
            }
            chain.dirty = drawing;
            if drawing {
                self.dirty_mip_chain_slots.push(at);
            }
        }
        bindings
    }

    /// Nothing but the copies that draws left behind.
    pub(super) const fn no_rematched_slots(&self) -> RematchedSlots {
        RematchedSlots {
            first_surface: self.resident_slots.len(),
            chains: Vec::new(),
        }
    }
}

fn has_slot(bits: &[u64; HEAP_SLOT_BITSET_WORDS], slot: u32) -> bool {
    bits.get((slot >> 6) as usize)
        .is_some_and(|word| (word >> (slot & 63)) & 1 != 0)
}

#[cfg(test)]
mod tests {
    use viberden_gpu_core::maxwell::{GpuExecError, GpuMemoryReader};
    use viberden_types::{ContentEpoch, GpuVAddr, PageIndex};

    use super::super::surface_mirror::tests::surface;
    use super::*;

    /// A guest that has written the pages in it.
    struct Written(Vec<u64>);

    impl GpuMemoryReader for Written {
        fn read_gpu(&mut self, _at: GpuVAddr, _to: &mut [u8]) -> Result<(), GpuExecError> {
            Ok(())
        }
    }

    impl GpuMemoryBus for Written {
        fn write_gpu(&mut self, _at: GpuVAddr, _from: &[u8]) -> Result<(), GpuExecError> {
            Ok(())
        }
        fn increment_syncpoint(&mut self, _id: u32) -> Result<(), GpuExecError> {
            Ok(())
        }
        fn gpu_ticks(&self) -> u64 {
            0
        }
        fn validate_gpu_page_epochs(&self, stamps: &[(PageIndex, ContentEpoch)]) -> bool {
            stamps.iter().all(|(page, _)| !self.0.contains(&page.get()))
        }
    }

    #[test]
    fn stretches_that_touch_are_one_and_hold_what_lies_across_them() {
        let ranges = [(0x50, 0x10), (0x10, 0x10), (0x90, 0), (0x20, 8), (0x12, 4)];
        let stretches = Stretches::new(ranges.iter());
        assert_eq!(stretches.0, [(0x10, 0x28), (0x50, 0x60)]);
        for (range, over) in [
            ((0x00, 0x10), false),
            ((0x00, 0x11), true),
            ((0x27, 1), true),
            ((0x28, 0x28), false),
            ((0x28, 0x29), true),
            ((0x00, 0x100), true),
            ((0x5F, 1), true),
            ((0x60, 9), false),
        ] {
            assert_eq!(stretches.overlap(&[range]), over, "{range:x?}");
            assert_eq!(stretches.overlap(&[(0x30, 1), range]), over, "{range:x?}");
        }
        assert!(!Stretches::default().overlap(&[(0, u64::MAX)]));
    }

    #[test]
    fn memory_changes_hands_where_a_surface_comes_leaves_or_changes_state() {
        let clean = |image, at, page| ResidentSurfaceSnapshot {
            page_stamps: Arc::from([(PageIndex::new(page), ContentEpoch::new(1))]),
            ..surface(image, &[(at, 0x100)], false)
        };
        let drawn = |image, at| surface(image, &[(at, 0x100)], true);
        let mut guest = Written(Vec::new());
        let list = |surfaces: &[ResidentSurfaceSnapshot]| surfaces.iter().cloned().collect();
        let first: SurfaceList =
            list(&[clean(1, 0x1000, 1), drawn(2, 0x2000), clean(3, 0x3000, 3)]);
        let mut seen = SeenSurfaces::of(&first, &guest);
        assert!(first.iter().all(|surface| seen.is_usable(surface)));
        assert_eq!(seen.follow(&first, &guest).0.0, []);

        // One leaves, one comes, and one is drawn into.
        let second: SurfaceList = list(&[clean(1, 0x1000, 1), drawn(3, 0x3000), drawn(4, 0x4000)]);
        let changed = seen.follow(&second, &guest).0;
        let of = |at: u64| (at, at + 0x100);
        assert_eq!(changed.0, [of(0x2000), of(0x3000), of(0x4000)]);
        assert_eq!(seen.follow(&second, &guest).0.0, []);

        // The guest writes over all of them. Only what is in its memory anyway is lost.
        guest.0 = vec![1, 3, 4];
        assert_eq!(seen.follow(&second, &guest).0.0, [of(0x1000)]);
        assert!(!seen.is_usable(second.get(0).unwrap()));
        assert!(seen.is_usable(second.get(1).unwrap()));
        assert_eq!(seen.follow(&second, &guest).0.0, []);
        // Nothing says what a surface without stamps holds.
        let unknown = surface(5, &[(0x5000, 0x100)], false);
        let _ = seen.follow(&list(std::slice::from_ref(&unknown)), &guest);
        assert!(!seen.is_usable(&unknown));
        assert!(!seen.is_usable(second.get(1).unwrap()));
    }

    #[test]
    fn seen_surfaces_detects_in_place_trim_and_marks_partial_unusable() {
        let guest = Written(Vec::new());
        let list = |surfaces: &[ResidentSurfaceSnapshot]| surfaces.iter().cloned().collect();
        let whole = surface(1, &[(0x2000, 0x200)], true);
        let first: SurfaceList = list(std::slice::from_ref(&whole));
        let mut seen = SeenSurfaces::of(&first, &guest);
        assert!(seen.is_usable(&whole));
        assert_eq!(seen.follow(&first, &guest).0, []);

        // Trimming in place keeps the same image_id and dirty_on_gpu, but detaches the surface
        // from whole-surface lookup and must emit a change stretch for its range.
        let trimmed = ResidentSurfaceSnapshot {
            owned_rows: Some(Arc::from([(0x2100, 0x100)])),
            ..whole.clone()
        };
        let second: SurfaceList = list(std::slice::from_ref(&trimmed));
        assert_eq!(seen.follow(&second, &guest).0, [(0x2000, 0x2200)]);
        assert!(!seen.is_usable(&trimmed));
        assert_eq!(seen.follow(&second, &guest).0, []);

        // A further trim on the already-partial surface must also emit a change stretch.
        let trimmed_again = ResidentSurfaceSnapshot {
            owned_rows: Some(Arc::from([(0x2180, 0x80)])),
            ..whole
        };
        let third: SurfaceList = list(std::slice::from_ref(&trimmed_again));
        assert_eq!(seen.follow(&third, &guest).0, [(0x2000, 0x2200)]);
        assert!(!seen.is_usable(&trimmed_again));
    }
}
