//! What the sink knows of the surfaces kept on the GPU, with the lookups that each draw does.
//!
//! The worker owns the surfaces. A draw changes one or two of a thousand, so a change here costs
//! what changed and not a new list with everything found and sorted again.

use crate::by_address::{ByAddress, RecentChanges};
use crate::maxwell_3d::{ResidentSurfaceSnapshot, SurfaceList};
use crate::resident_surfaces::{FxHashMap, ResidentSurfaceKey, ranges_overlap};

/// The surfaces, each at a place that it keeps while others come and go, and where to find them.
#[derive(Debug, Default)]
pub(super) struct SurfaceMirror {
    list: SurfaceList,
    by_key: FxHashMap<ResidentSurfaceKey, usize>,
    /// Surfaces by the address of their first byte.
    by_first_phys: FxHashMap<u64, Vec<usize>>,
    by_image: FxHashMap<u64, usize>,
    /// Keyed by immutable `image_id` so `swap_remove` in `change()` never deletes/re-inserts an
    /// unrelated surface's physical rows in `ByAddress`.
    on_memory: ByAddress<u64>,
    /// How many hold bytes that guest memory lacks.
    drawn: u64,
    total_bytes: u64,
    changes: RecentChanges,
}

/// Whether nothing but the time of the last use tells `old` from `new`, which have the same key.
fn is_same_surface(old: &ResidentSurfaceSnapshot, new: &ResidentSurfaceSnapshot) -> bool {
    old.image_id == new.image_id
        && old.handle == new.handle
        && old.owned_rows == new.owned_rows
        && old.base_format == new.base_format
        && old.supports_storage == new.supports_storage
        && old.dirty_on_gpu == new.dirty_on_gpu
        && old.region_write_epoch == new.region_write_epoch
        && old.page_stamps == new.page_stamps
}

impl SurfaceMirror {
    /// A copy of the list, which stays as it is now.
    pub(super) fn list(&self) -> SurfaceList {
        self.list.clone()
    }

    pub(super) const fn len(&self) -> usize {
        self.list.len()
    }

    pub(super) const fn drawn(&self) -> u64 {
        self.drawn
    }

    pub(super) const fn total_bytes(&self) -> u64 {
        self.total_bytes
    }

    /// Where the surfaces that came, left or changed were. What was derived from the others holds.
    pub(super) const fn changes(&self) -> &RecentChanges {
        &self.changes
    }

    /// `list` with the lookups, as long as nothing here changed since it was copied.
    pub(super) fn surfaces<'l>(&self, list: &'l SurfaceList) -> Surfaces<'l, '_> {
        Surfaces {
            list,
            mirror: self.list.is_same(list).then_some(self),
        }
    }

    pub(super) fn get(&self, key: &ResidentSurfaceKey) -> Option<&ResidentSurfaceSnapshot> {
        self.list.get(*self.by_key.get(key)?)
    }

    /// Whether `image_id` holds bytes that guest memory lacks.
    pub(super) fn is_drawn(&self, image_id: u64) -> bool {
        self.by_image
            .get(&image_id)
            .and_then(|&at| self.list.get(at))
            .is_some_and(|surface| surface.dirty_on_gpu)
    }

    /// Whether any surface is on `ranges`, which start at `min` and end at `max`.
    pub(super) fn covers_any(&self, ranges: &[(u64, u64)], min: u64, max: u64) -> bool {
        let (first, last) = self.on_memory.bounds();
        min < last && max > first && self.on_memory.any_on(ranges)
    }

    /// Takes the list of the worker, which comes in no particular order.
    pub(super) fn replace(&mut self, surfaces: &SurfaceList) {
        let mut kept: Vec<Option<&ResidentSurfaceSnapshot>> = vec![None; self.list.len()];
        let mut added = Vec::new();
        for surface in surfaces.iter() {
            let place = self
                .by_image
                .get(&surface.image_id)
                .and_then(|&at| Some((self.list.get(at)?, kept.get_mut(at)?)));
            match place {
                Some((old, place)) if old.key == surface.key && place.is_none() => {
                    *place = Some(surface);
                }
                _ => added.push(surface.clone()),
            }
        }
        let mut gone = Vec::new();
        for (at, surface) in kept.into_iter().enumerate() {
            match surface {
                Some(surface) => self.put(at, surface.clone()),
                None => gone.push(at),
            }
        }
        self.change(&gone, added);
    }

    /// Puts `added` in, over the surfaces with the same keys, and takes the images `removed` out.
    pub(super) fn update(&mut self, added: Vec<ResidentSurfaceSnapshot>, removed: &[u64]) {
        let mut gone: Vec<usize> = removed
            .iter()
            .filter_map(|image_id| self.by_image.get(image_id).copied())
            .collect();
        gone.sort_unstable();
        gone.dedup();
        self.change(&gone, added);
    }

    /// Trims existing surfaces in place by `image_id` (detaching them from `by_key` and
    /// `by_first_phys`), then applies `added` and `removed`.
    #[cfg(test)]
    pub(super) fn update_with_trims(
        &mut self,
        added: Vec<ResidentSurfaceSnapshot>,
        removed: &[u64],
        trimmed: &[crate::resident_surfaces::TrimmedSurface],
    ) {
        self.update_with_trims_and_cuts(added, removed, trimmed, &[]);
    }

    /// Like [`Self::update_with_trims`], accepting optional precomputed `cut_refs` (`(image_id,
    /// cut_ranges)`) aligned with `trimmed` so `on_memory` removes ONLY the cut spans instead of
    /// forgetting and re-inserting every unchanged row of a trimmed surface.
    pub(super) fn update_with_trims_and_cuts(
        &mut self,
        added: Vec<ResidentSurfaceSnapshot>,
        removed: &[u64],
        trimmed: &[crate::resident_surfaces::TrimmedSurface],
        cut_refs: &[(u64, &[(u64, u64)])],
    ) {
        for (idx, (image_id, new_owned)) in trimmed.iter().enumerate() {
            let Some(&at) = self.by_image.get(image_id) else {
                continue;
            };
            let Some(old) = self.list.get(at).cloned() else {
                continue;
            };
            if !old.is_partial() {
                self.detach_whole_indices(at, &old);
            }
            if let Some(&(_, cut)) = cut_refs.get(idx).filter(|&&(cid, _)| cid == *image_id) {
                self.on_memory.remove(*image_id, cut);
            } else {
                let old_owned = old.owned_rows();
                let cut = crate::surface_bytes::subtract_ranges(&old_owned, new_owned);
                self.on_memory.remove(*image_id, &cut);
            }
            self.changes.note(&old.key.phys_ranges);
            if let Some(slot) = self.list.get_mut(at) {
                slot.owned_rows = Some(std::sync::Arc::clone(new_owned));
            }
        }
        self.update(added, removed);
    }

    /// Applies an async `ForgetLeftoversAsync` delta locally to `SurfaceMirror`, matching
    /// `Maxwell3dVkSession::forget_leftovers_for_ids` (clears `dirty_on_gpu` on discarded IDs and
    /// subtracts cut physical ranges from trimmed partial surfaces). Returns
    /// `(any_discarded, any_trimmed, touched_phys_ranges)`.
    pub(super) fn apply_forgotten_leftovers(
        &mut self,
        forgotten: &crate::maxwell_3d::ForgottenLeftovers,
        touched_phys_out: &mut Vec<(u64, u64)>,
    ) -> (bool, bool) {
        let mut any_discarded = false;
        let mut any_trimmed = false;
        for &image_id in &forgotten.discarded {
            let Some(&at) = self.by_image.get(&image_id) else {
                continue;
            };
            let Some(slot) = self.list.get_mut(at) else {
                continue;
            };
            if slot.dirty_on_gpu {
                slot.dirty_on_gpu = false;
                slot.region_write_epoch = None;
                slot.page_stamps = std::sync::Arc::from([]);
                self.drawn = self.drawn.saturating_sub(1);
                self.changes.note(&slot.key.phys_ranges);
                touched_phys_out.extend_from_slice(&slot.key.phys_ranges);
                any_discarded = true;
            }
        }
        for (image_id, cut) in &forgotten.trimmed {
            let Some(&at) = self.by_image.get(image_id) else {
                continue;
            };
            let Some(old) = self.list.get(at).cloned() else {
                continue;
            };
            let old_owned = old.owned_rows();
            let remaining = crate::surface_bytes::subtract_ranges(&old_owned, cut);
            if remaining.is_empty() {
                if let Some(slot) = self.list.get_mut(at)
                    && slot.dirty_on_gpu
                {
                    slot.dirty_on_gpu = false;
                    slot.region_write_epoch = None;
                    slot.page_stamps = std::sync::Arc::from([]);
                    self.drawn = self.drawn.saturating_sub(1);
                    self.changes.note(&slot.key.phys_ranges);
                    touched_phys_out.extend_from_slice(&slot.key.phys_ranges);
                    any_discarded = true;
                }
            } else if remaining.as_slice() != old_owned.as_ref() {
                if !old.is_partial() {
                    self.detach_whole_indices(at, &old);
                }
                self.on_memory.remove(*image_id, cut);
                self.changes.note(&old.key.phys_ranges);
                touched_phys_out.extend_from_slice(&old.key.phys_ranges);
                if let Some(slot) = self.list.get_mut(at) {
                    slot.owned_rows = Some(std::sync::Arc::from(remaining));
                }
                any_trimmed = true;
            }
        }
        (any_discarded, any_trimmed)
    }

    /// `gone` in ascending order.
    fn change(&mut self, gone: &[usize], added: Vec<ResidentSurfaceSnapshot>) {
        for &at in gone.iter().rev() {
            let Some(old) = self.list.swap_remove(at) else {
                continue;
            };
            self.forget(at, &old);
            self.drawn = self.drawn.saturating_sub(u64::from(old.dirty_on_gpu));
            self.total_bytes = self.total_bytes.saturating_sub(bytes_of(&old));
            self.changes.note(&old.key.phys_ranges);
            // The last one took its place; `on_memory` stores immutable `image_id`, so only
            // slot-indexed maps need updating without touching `ByAddress`.
            if let Some(moved) = self.list.get(at) {
                let old_at = self.list.len();
                self.by_image.insert(moved.image_id, at);
                if !moved.is_partial() {
                    if let Some(slot) = self.by_key.get_mut(&moved.key)
                        && *slot == old_at
                    {
                        *slot = at;
                    }
                    if let Some(&(first, _)) = moved.key.phys_ranges.first()
                        && let Some(places) = self.by_first_phys.get_mut(&first)
                    {
                        for place in places.iter_mut() {
                            if *place == old_at {
                                *place = at;
                            }
                        }
                    }
                }
            }
        }
        for surface in added {
            if !surface.is_partial()
                && let Some(&at) = self.by_key.get(&surface.key)
            {
                self.put(at, surface);
                continue;
            }
            self.remember(self.list.len(), &surface);
            self.drawn = self.drawn.saturating_add(u64::from(surface.dirty_on_gpu));
            self.total_bytes = self.total_bytes.saturating_add(bytes_of(&surface));
            self.changes.note(&surface.key.phys_ranges);
            self.list.push(surface);
        }
    }

    /// Puts `new` over the surface at `at`, which has the same key.
    fn put(&mut self, at: usize, new: ResidentSurfaceSnapshot) {
        let Some(old) = self.list.get(at).cloned() else {
            return;
        };
        if !is_same_surface(&old, &new) {
            self.changes.note(&new.key.phys_ranges);
        }
        if old.owned_rows != new.owned_rows {
            self.forget(at, &old);
            self.remember(at, &new);
        } else if old.image_id != new.image_id {
            self.by_image.remove(&old.image_id);
            self.by_image.insert(new.image_id, at);
            let rows = old.owned_rows();
            self.on_memory.remove(old.image_id, &rows);
            self.on_memory.add(new.image_id, &rows);
        }
        let flags = [old.dirty_on_gpu, new.dirty_on_gpu].map(u64::from);
        self.drawn = self.drawn.saturating_sub(flags[0]).saturating_add(flags[1]);
        self.total_bytes = self
            .total_bytes
            .saturating_sub(bytes_of(&old))
            .saturating_add(bytes_of(&new));
        if let Some(place) = self.list.get_mut(at) {
            *place = new;
        }
    }

    fn remember(&mut self, at: usize, surface: &ResidentSurfaceSnapshot) {
        self.by_image.insert(surface.image_id, at);
        self.on_memory.add(surface.image_id, &surface.owned_rows());
        if !surface.is_partial() {
            self.by_key.insert(surface.key.clone(), at);
            if let Some(&(first, _)) = surface.key.phys_ranges.first() {
                self.by_first_phys.entry(first).or_default().push(at);
            }
        }
    }

    fn detach_whole_indices(&mut self, at: usize, surface: &ResidentSurfaceSnapshot) {
        if self.by_key.get(&surface.key) == Some(&at) {
            self.by_key.remove(&surface.key);
        }
        if let Some(&(first, _)) = surface.key.phys_ranges.first()
            && let Some(places) = self.by_first_phys.get_mut(&first)
        {
            places.retain(|&place| place != at);
            if places.is_empty() {
                self.by_first_phys.remove(&first);
            }
        }
    }

    fn forget(&mut self, at: usize, surface: &ResidentSurfaceSnapshot) {
        self.detach_whole_indices(at, surface);
        self.by_image.remove(&surface.image_id);
        self.on_memory
            .remove(surface.image_id, &surface.owned_rows());
    }
}

fn bytes_of(surface: &ResidentSurfaceSnapshot) -> u64 {
    u64::try_from(surface.footprint_bytes).unwrap_or(u64::MAX)
}

/// The surfaces that one operation of the game looks at. It gives the same answers with the lookups
/// of the mirror and without.
#[derive(Debug, Clone, Copy)]
pub(super) struct Surfaces<'l, 'm> {
    list: &'l SurfaceList,
    /// `None` when the list is not the one that the mirror has now.
    mirror: Option<&'m SurfaceMirror>,
}

impl<'l, 'm> Surfaces<'l, 'm> {
    pub(super) const fn list(self) -> &'l SurfaceList {
        self.list
    }

    /// Whether the lookups are those of the mirror, so its changes tell what is out of date.
    pub(super) const fn are_current(self) -> bool {
        self.mirror.is_some()
    }

    /// The mirror's recent change log when this view matches the live mirror.
    pub(super) fn changes(self) -> Option<&'m RecentChanges> {
        self.mirror.map(SurfaceMirror::changes)
    }

    pub(super) fn get(self, key: &ResidentSurfaceKey) -> Option<&'l ResidentSurfaceSnapshot> {
        match self.mirror {
            Some(mirror) => self.list.get(*mirror.by_key.get(key)?),
            None => self
                .list
                .iter()
                .find(|surface| !surface.is_partial() && surface.key == *key),
        }
    }

    #[inline]
    pub(super) fn get_by_id(self, image_id: u64) -> Option<&'l ResidentSurfaceSnapshot> {
        match self.mirror {
            Some(mirror) => self.list.get(*mirror.by_image.get(&image_id)?),
            None => self
                .list
                .iter()
                .find(|surface| !surface.is_partial() && surface.image_id == image_id),
        }
    }

    /// Those whose first byte is at `first`.
    pub(super) fn starting_at(
        self,
        first: u64,
    ) -> impl Iterator<Item = &'l ResidentSurfaceSnapshot> + use<'l, 'm> {
        let places = self.mirror.map(|mirror| {
            mirror
                .by_first_phys
                .get(&first)
                .map_or(&[][..], Vec::as_slice)
        });
        let list = self.list;
        let indexed = places.unwrap_or_default().iter();
        let searched = places.is_none().then(|| list.iter());
        indexed
            .filter_map(|&at| list.get(at))
            .chain(searched.into_iter().flatten().filter(move |surface| {
                !surface.is_partial()
                    && surface
                        .key
                        .phys_ranges
                        .first()
                        .is_some_and(|&(start, _)| start == first)
            }))
    }

    /// Those that have a byte of `ranges`, in the order of the list.
    pub(super) fn on(self, ranges: &[(u64, u64)]) -> Vec<&'l ResidentSurfaceSnapshot> {
        match self.mirror {
            Some(mirror) => {
                let ids = mirror.on_memory.on(ranges);
                if ids.len() <= 1 {
                    return ids
                        .into_iter()
                        .filter_map(|id| mirror.by_image.get(&id).and_then(|&at| self.list.get(at)))
                        .collect();
                }
                let mut places: Vec<usize> = ids
                    .into_iter()
                    .filter_map(|id| mirror.by_image.get(&id).copied())
                    .collect();
                places.sort_unstable();
                places
                    .into_iter()
                    .filter_map(|at| self.list.get(at))
                    .collect()
            }
            None => self
                .list
                .iter()
                .filter(|surface| ranges_overlap(&surface.owned_rows(), ranges))
                .collect(),
        }
    }

    /// Those of [`Self::on`] that hold bytes guest memory lacks.
    pub(super) fn drawn_on(
        self,
        ranges: &[(u64, u64)],
    ) -> impl Iterator<Item = &'l ResidentSurfaceSnapshot> + use<'l> {
        self.on(ranges)
            .into_iter()
            .filter(|surface| surface.dirty_on_gpu)
    }

    /// The images that go when one for `key` is made, because guest memory has their bytes.
    pub(super) fn replaced_by(self, key: &ResidentSurfaceKey) -> Vec<u64> {
        self.on(&key.rows())
            .into_iter()
            .filter(|surface| {
                !surface.dirty_on_gpu && (surface.is_partial() || surface.key != *key)
            })
            .map(|surface| surface.image_id)
            .collect()
    }
}

#[cfg(test)]
#[expect(
    clippy::arithmetic_side_effects,
    reason = "test offsets are small constants"
)]
pub(super) mod tests {
    use std::sync::Arc;

    use ash::vk;

    use super::*;
    use crate::by_address::tests::Dice;
    use crate::maxwell_3d_state::Maxwell3dSampleCount;
    use crate::resident_surfaces::ResidentSurfaceLayout;

    /// A surface of ten bytes in `ranges`.
    pub(in super::super) fn surface(
        image_id: u64,
        ranges: &[(u64, u64)],
        drawn: bool,
    ) -> ResidentSurfaceSnapshot {
        ResidentSurfaceSnapshot {
            handle: None,
            key: ResidentSurfaceKey {
                phys_ranges: Arc::from(ranges),
                width: u32::try_from(image_id).unwrap(),
                height: 1,
                depth: 1,
                is_3d: false,
                array_layers: 1,
                bpp_bytes: 4,
                layout: ResidentSurfaceLayout::Linear { pitch_bytes: 256 },
                sample_count: Maxwell3dSampleCount::S1,
                is_depth_stencil: false,
                canonical_format: vk::Format::R8G8B8A8_UNORM,
                zeta_guest_format: None,
            },
            owned_rows: None,
            image_id,
            base_format: vk::Format::R8G8B8A8_UNORM,
            supports_storage: true,
            dirty_on_gpu: drawn,
            region_write_epoch: None,
            page_stamps: super::worker::empty_page_stamps(),
            footprint_bytes: 10,
            last_used_seq: 0,
        }
    }

    /// The lookups say what a search through the whole list says.
    fn check(mirror: &SurfaceMirror, expected: &[ResidentSurfaceSnapshot]) {
        let list = mirror.list();
        let ids = |surfaces: Vec<&ResidentSurfaceSnapshot>| -> Vec<u64> {
            surfaces.iter().map(|surface| surface.image_id).collect()
        };
        let looked_up = mirror.surfaces(&list);
        // The same surfaces in a list that is not the one of the mirror.
        let copy: SurfaceList = list.iter().cloned().collect();
        let searched = mirror.surfaces(&copy);
        assert!(looked_up.are_current() && !searched.are_current());

        assert_eq!(mirror.len(), expected.len());
        assert_eq!(mirror.by_key.len(), expected.len());
        assert_eq!(mirror.by_image.len(), expected.len());
        for want in expected {
            for surfaces in [looked_up, searched] {
                let found = surfaces.get(&want.key).unwrap();
                assert_eq!(found.image_id, want.image_id);
                assert_eq!(found.dirty_on_gpu, want.dirty_on_gpu);
            }
            assert_eq!(mirror.is_drawn(want.image_id), want.dirty_on_gpu);
        }
        assert!(
            looked_up
                .get(&surface(1000, &[(0, 1)], false).key)
                .is_none()
        );
        let places: usize = mirror.by_first_phys.values().map(Vec::len).sum();
        assert_eq!(places, expected.len());
        assert_eq!(mirror.total_bytes(), expected.len() as u64 * 10);
        let drawn = expected.iter().filter(|surface| surface.dirty_on_gpu);
        assert_eq!(mirror.drawn(), drawn.count() as u64);
        for byte in 0..80 {
            let mut covering: Vec<u64> = expected
                .iter()
                .filter(|surface| ranges_overlap(&surface.key.phys_ranges, &[(byte, 1)]))
                .map(|surface| surface.image_id)
                .collect();
            let asked = mirror.covers_any(&[(byte, 1)], byte, byte + 1);
            assert_eq!(asked, !covering.is_empty(), "{byte}");
            let on = ids(looked_up.on(&[(byte, 1)]));
            assert_eq!(on, ids(searched.on(&[(byte, 1)])), "{byte}");
            let mut on = on;
            on.sort_unstable();
            covering.sort_unstable();
            assert_eq!(on, covering, "{byte}");
            // Another image there takes the place of those that guest memory has.
            let mut here = surface(1000, &[(byte, 1)], true).key;
            for surfaces in [looked_up, searched] {
                let mut replaced = surfaces.replaced_by(&here);
                replaced.sort_unstable();
                let mut wanted = on.clone();
                wanted.retain(|&image_id| !mirror.is_drawn(image_id));
                assert_eq!(replaced, wanted, "{byte}");
                if let Some(&other) = wanted.first() {
                    let own = expected.iter().find(|surface| surface.image_id == other);
                    here = own.unwrap().key.clone();
                    assert!(!surfaces.replaced_by(&here).contains(&other));
                    here = surface(1000, &[(byte, 1)], true).key;
                }
            }
            let mut starting = ids(looked_up.starting_at(byte).collect());
            let mut wanted = ids(searched.starting_at(byte).collect());
            starting.sort_unstable();
            wanted.sort_unstable();
            assert_eq!(starting, wanted, "{byte}");
        }
    }

    #[test]
    fn lookups_follow_every_change_of_the_list() {
        let mut dice = Dice(99);
        let mut mirror = SurfaceMirror::default();
        let mut expected: Vec<ResidentSurfaceSnapshot> = Vec::new();
        for image_id in 1..400 {
            let mut added = vec![surface(image_id, &dice.ranges(), dice.roll(2) == 0)];
            let mut removed = Vec::new();
            for _ in 0..2 {
                if expected.len() > 5 {
                    let at = usize::try_from(dice.roll(expected.len() as u64)).unwrap();
                    removed.push(expected.swap_remove(at).image_id);
                }
            }
            if let Some(changed) = expected.first_mut() {
                changed.dirty_on_gpu = !changed.dirty_on_gpu;
                added.push(changed.clone());
            }
            expected.push(added[0].clone());
            let before = mirror.list();
            if dice.roll(2) == 0 {
                mirror.update(added, &removed);
            } else {
                // The worker's own order, which says nothing about the places here.
                expected.rotate_left(1);
                mirror.replace(&expected.iter().cloned().collect());
            }
            assert!(!mirror.surfaces(&before).are_current());
            check(&mirror, &expected);
        }
        mirror.replace(&SurfaceList::default());
        check(&mirror, &[]);
    }

    #[test]
    fn a_new_image_takes_the_place_of_the_one_with_its_key() {
        let mut mirror = SurfaceMirror::default();
        let old = surface(3, &[(0, 8)], true);
        mirror.update(vec![old.clone(), surface(4, &[(4, 8)], false)], &[]);
        let mut new = old;
        new.image_id = 9;
        mirror.update(vec![new.clone()], &[]);
        check(&mirror, &[new.clone(), surface(4, &[(4, 8)], false)]);
        // The same from the worker, whose list says nothing about the image that left.
        let mut newer = new;
        newer.image_id = 12;
        let list = [newer.clone(), surface(4, &[(4, 8)], false)];
        mirror.replace(&list.iter().cloned().collect());
        check(&mirror, &list);
    }

    /// What `change` does to a mirror of three surfaces is told where it is and nowhere else.
    fn check_told(what: &str, touched: [bool; 3], change: impl FnOnce(&mut SurfaceMirror)) {
        let mut mirror = SurfaceMirror::default();
        let surfaces = [1, 2, 3].map(|id| surface(id, &[(id * 100, 10)], id == 2));
        mirror.update(surfaces.to_vec(), &[]);
        let before = mirror.changes().now();
        change(&mut mirror);
        let told = [100, 200, 300].map(|at| mirror.changes().any_since(before, (at, at + 10)));
        assert_eq!(told, touched, "{what}");
    }

    #[test]
    fn a_change_is_told_where_it_is() {
        let drawn = |id: u64| surface(id, &[(id * 100, 10)], true);
        check_told("drawn", [true, false, false], |mirror| {
            mirror.update(vec![drawn(1)], &[]);
        });
        check_told("drawn again", [false; 3], |mirror| {
            mirror.update(vec![drawn(2)], &[]);
        });
        check_told("gone", [true, false, false], |mirror| {
            // The last one moves to its place, which changes nothing about it.
            mirror.update(Vec::new(), &[1]);
        });
        check_told("new", [false, false, true], |mirror| {
            mirror.update(vec![surface(7, &[(305, 1)], false)], &[]);
        });
        check_told("the list of the worker", [true, false, true], |mirror| {
            let mut stamped = surface(3, &[(300, 10)], false);
            stamped.region_write_epoch = Some(4);
            let mut used = drawn(2);
            used.last_used_seq = 9;
            mirror.replace(&[stamped, used].into_iter().collect());
        });
        check_told("another image", [false, true, false], |mirror| {
            let mut other = drawn(2);
            other.image_id = 20;
            mirror.replace(
                &[
                    surface(1, &[(100, 10)], false),
                    other,
                    surface(3, &[(300, 10)], false),
                ]
                .into_iter()
                .collect(),
            );
        });
    }

    #[test]
    fn partial_surface_mirror_lookups_updates_and_unindexed_fallback() {
        let mut mirror = SurfaceMirror::default();
        let whole_a = surface(1, &[(0x10, 0x20)], true);
        mirror.update(vec![whole_a.clone()], &[]);

        // Trim A in place via `update_with_trims`: owned_rows shrinks to [0x20..0x30).
        mirror.update_with_trims(Vec::new(), &[], &[(1, Arc::from([(0x20, 0x10)]))]);

        let list = mirror.list();
        let copy: SurfaceList = list.iter().cloned().collect();
        for surfaces in [mirror.surfaces(&list), mirror.surfaces(&copy)] {
            assert!(surfaces.get(&whole_a.key).is_none());
            assert_eq!(surfaces.starting_at(0x10).count(), 0);
            assert!(surfaces.on(&[(0x10, 0x10)]).is_empty());
            let on_tail = surfaces.on(&[(0x20, 0x10)]);
            assert_eq!(on_tail.len(), 1);
            assert_eq!(on_tail[0].image_id, 1);
        }

        // Also verify `replace` -> `put` when `owned_rows` shrinks further on the same `image_id`.
        let partial_a_smaller = ResidentSurfaceSnapshot {
            owned_rows: Some(Arc::from([(0x28, 0x08)])),
            ..whole_a.clone()
        };
        mirror.replace(&[partial_a_smaller].into_iter().collect());
        assert!(
            mirror
                .surfaces(&mirror.list())
                .on(&[(0x20, 0x08)])
                .is_empty()
        );
        assert_eq!(mirror.surfaces(&mirror.list()).on(&[(0x28, 0x08)]).len(), 1);

        // Insert a new whole surface B with the exact same key as partial A.
        let whole_b = ResidentSurfaceSnapshot {
            image_id: 2,
            ..whole_a.clone()
        };
        mirror.update(vec![whole_b.clone()], &[]);
        let list = mirror.list();
        let copy: SurfaceList = list.iter().cloned().collect();
        for surfaces in [mirror.surfaces(&list), mirror.surfaces(&copy)] {
            assert_eq!(surfaces.get(&whole_a.key).unwrap().image_id, 2);
            let starts: Vec<u64> = surfaces.starting_at(0x10).map(|s| s.image_id).collect();
            assert_eq!(starts, vec![2]);
        }

        // Removing partial A must NOT remove whole B from `by_key`.
        mirror.update(Vec::new(), &[1]);
        assert_eq!(mirror.get(&whole_a.key).unwrap().image_id, 2);

        // A clean partial surface with the same key is still `replaced_by(&key)`.
        let clean_partial = ResidentSurfaceSnapshot {
            owned_rows: Some(Arc::from([(0x20, 0x10)])),
            ..surface(3, &[(0x10, 0x20)], false)
        };
        mirror.replace(&[clean_partial.clone()].into_iter().collect());
        let list = mirror.list();
        let copy: SurfaceList = list.iter().cloned().collect();
        for surfaces in [mirror.surfaces(&list), mirror.surfaces(&copy)] {
            assert_eq!(surfaces.replaced_by(&clean_partial.key), vec![3]);
        }
    }
}
