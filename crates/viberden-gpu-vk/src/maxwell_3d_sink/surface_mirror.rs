//! What the sink knows of the surfaces kept on the GPU, with the lookups that each draw does.
//!
//! The worker owns the surfaces. A draw changes one or two of hundreds, so a change here costs what
//! changed and not a new list with everything found and sorted again.

use std::collections::BTreeMap;
use std::sync::Arc;

use crate::maxwell_3d::ResidentSurfaceSnapshot;
use crate::resident_surfaces::{FxHashMap, ResidentSurfaceKey};

/// How many surfaces are on each stretch of memory: `start -> (end, surfaces)`, without gaps of
/// zero and without two stretches on one byte.
#[derive(Debug, Default)]
struct CoveredBytes(BTreeMap<u64, (u64, u32)>);

impl CoveredBytes {
    fn add(&mut self, ranges: &[(u64, u64)]) {
        for (start, end) in stretches(ranges) {
            self.split_at(start);
            self.split_at(end);
            let mut uncovered = Vec::new();
            let mut at = start;
            for (&from, (to, surfaces)) in self.0.range_mut(start..end) {
                if at < from {
                    uncovered.push((at, from));
                }
                *surfaces = surfaces.saturating_add(1);
                at = *to;
            }
            if at < end {
                uncovered.push((at, end));
            }
            self.0
                .extend(uncovered.into_iter().map(|(from, to)| (from, (to, 1))));
            self.join_at(start);
            self.join_at(end);
        }
    }

    fn remove(&mut self, ranges: &[(u64, u64)]) {
        for (start, end) in stretches(ranges) {
            self.split_at(start);
            self.split_at(end);
            let mut left = Vec::new();
            for (&from, (_, surfaces)) in self.0.range_mut(start..end) {
                *surfaces = surfaces.saturating_sub(1);
                if *surfaces == 0 {
                    left.push(from);
                }
            }
            for from in left {
                self.0.remove(&from);
            }
            self.join_at(start);
            self.join_at(end);
        }
    }

    fn overlaps(&self, ranges: &[(u64, u64)]) -> bool {
        stretches(ranges).any(|(start, end)| {
            self.0
                .range(..end)
                .next_back()
                .is_some_and(|(_, &(to, _))| to > start)
        })
    }

    /// The first covered byte and the one past the last.
    fn bounds(&self) -> (u64, u64) {
        match (self.0.first_key_value(), self.0.last_key_value()) {
            (Some((&start, _)), Some((_, &(end, _)))) => (start, end),
            _ => (u64::MAX, 0),
        }
    }

    fn split_at(&mut self, at: u64) {
        if let Some((_, stretch)) = self.0.range_mut(..at).next_back()
            && stretch.0 > at
        {
            let rest = *stretch;
            stretch.0 = at;
            self.0.insert(at, rest);
        }
    }

    /// Undoes a split that no longer tells two counts apart.
    fn join_at(&mut self, at: u64) {
        let Some(&(end, surfaces)) = self.0.get(&at) else {
            return;
        };
        if let Some((_, before)) = self.0.range_mut(..at).next_back()
            && *before == (at, surfaces)
        {
            before.0 = end;
            self.0.remove(&at);
        }
    }
}

fn stretches(ranges: &[(u64, u64)]) -> impl Iterator<Item = (u64, u64)> + '_ {
    ranges
        .iter()
        .filter(|&&(_, len)| len > 0)
        .map(|&(start, len)| (start, start.saturating_add(len)))
}

/// The surfaces, each at a place that it keeps while others come and go, and where to find them.
#[derive(Debug, Default)]
pub(super) struct SurfaceMirror {
    pub(super) snapshots: Arc<[ResidentSurfaceSnapshot]>,
    pub(super) by_key: FxHashMap<ResidentSurfaceKey, usize>,
    /// Surfaces by the address of their first byte.
    pub(super) by_first_phys: FxHashMap<u64, Vec<usize>>,
    /// Those that hold bytes guest memory lacks.
    pub(super) drawn: Vec<usize>,
    pub(super) total_bytes: u64,
    by_image: FxHashMap<u64, usize>,
    covered: CoveredBytes,
    bounds: (u64, u64),
}

impl SurfaceMirror {
    /// Takes the list of the worker, which comes in no particular order.
    pub(super) fn replace(&mut self, surfaces: Arc<[ResidentSurfaceSnapshot]>) {
        let same_places = self.snapshots.len() == surfaces.len()
            && self
                .snapshots
                .iter()
                .zip(surfaces.iter())
                .all(|(old, new)| old.image_id == new.image_id && old.key == new.key);
        if same_places {
            self.settle(surfaces);
            return;
        }
        let mut kept: Vec<Option<&ResidentSurfaceSnapshot>> = vec![None; self.snapshots.len()];
        let mut added = Vec::new();
        for surface in surfaces.iter() {
            let place = self
                .by_image
                .get(&surface.image_id)
                .and_then(|&at| Some((self.snapshots.get(at)?, kept.get_mut(at)?)));
            match place {
                Some((old, place)) if old.key == surface.key && place.is_none() => {
                    *place = Some(surface);
                }
                _ => added.push(surface.clone()),
            }
        }
        let gone: Vec<usize> = (0..kept.len())
            .filter(|&at| kept.get(at).is_some_and(Option::is_none))
            .collect();
        // The old value stands in for one that left until `change` takes it out.
        let list = self
            .snapshots
            .iter()
            .zip(kept)
            .map(|(old, new)| new.unwrap_or(old).clone())
            .collect();
        self.change(list, &gone, added);
    }

    /// Puts `added` in, over the surfaces with the same keys, and takes the images `removed` out.
    pub(super) fn update(&mut self, added: Vec<ResidentSurfaceSnapshot>, removed: &[u64]) {
        let mut gone: Vec<usize> = removed
            .iter()
            .filter_map(|image_id| self.by_image.get(image_id).copied())
            .collect();
        gone.sort_unstable();
        gone.dedup();
        self.change(self.snapshots.to_vec(), &gone, added);
    }

    /// `gone` in ascending order.
    fn change(
        &mut self,
        mut list: Vec<ResidentSurfaceSnapshot>,
        gone: &[usize],
        added: Vec<ResidentSurfaceSnapshot>,
    ) {
        for &at in gone.iter().rev() {
            if at >= list.len() {
                continue;
            }
            let last = list.len().saturating_sub(1);
            let old = list.swap_remove(at);
            self.forget(at, &old);
            if let Some(moved) = list.get(at) {
                self.forget(last, moved);
                self.remember(at, moved);
            }
        }
        for surface in added {
            if let Some(&at) = self.by_key.get(&surface.key)
                && let Some(place) = list.get_mut(at)
            {
                self.by_image.remove(&place.image_id);
                self.by_image.insert(surface.image_id, at);
                *place = surface;
            } else {
                self.remember(list.len(), &surface);
                list.push(surface);
            }
        }
        self.bounds = self.covered.bounds();
        self.settle(Arc::from(list));
    }

    fn settle(&mut self, surfaces: Arc<[ResidentSurfaceSnapshot]>) {
        self.snapshots = surfaces;
        self.drawn.clear();
        self.total_bytes = 0;
        for (at, surface) in self.snapshots.iter().enumerate() {
            self.total_bytes = self
                .total_bytes
                .saturating_add(u64::try_from(surface.footprint_bytes).unwrap_or(u64::MAX));
            if surface.dirty_on_gpu {
                self.drawn.push(at);
            }
        }
    }

    fn remember(&mut self, at: usize, surface: &ResidentSurfaceSnapshot) {
        self.by_key.insert(surface.key.clone(), at);
        self.by_image.insert(surface.image_id, at);
        self.covered.add(&surface.key.phys_ranges);
        if let Some(&(first, _)) = surface.key.phys_ranges.first() {
            self.by_first_phys.entry(first).or_default().push(at);
        }
    }

    fn forget(&mut self, at: usize, surface: &ResidentSurfaceSnapshot) {
        self.by_key.remove(&surface.key);
        self.by_image.remove(&surface.image_id);
        self.covered.remove(&surface.key.phys_ranges);
        if let Some(&(first, _)) = surface.key.phys_ranges.first()
            && let Some(places) = self.by_first_phys.get_mut(&first)
        {
            places.retain(|&place| place != at);
            if places.is_empty() {
                self.by_first_phys.remove(&first);
            }
        }
    }

    /// Whether `image_id` holds bytes that guest memory lacks.
    pub(super) fn is_drawn(&self, image_id: u64) -> bool {
        self.by_image
            .get(&image_id)
            .and_then(|&at| self.snapshots.get(at))
            .is_some_and(|surface| surface.dirty_on_gpu)
    }

    /// Whether any surface is on `ranges`, which start at `min` and end at `max`.
    pub(super) fn covers_any(&self, ranges: &[(u64, u64)], min: u64, max: u64) -> bool {
        min < self.bounds.1 && max > self.bounds.0 && self.covered.overlaps(ranges)
    }
}

#[cfg(test)]
pub(super) mod tests {
    use ash::vk;

    use super::*;
    use crate::maxwell_3d_state::Maxwell3dSampleCount;
    use crate::resident_surfaces::ResidentSurfaceLayout;

    /// Numbers that look random and are the same on every run.
    struct Dice(u64);

    impl Dice {
        fn roll(&mut self, sides: u64) -> u64 {
            self.0 = self
                .0
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            (self.0 >> 33) % sides
        }

        fn ranges(&mut self) -> Vec<(u64, u64)> {
            let first = self.roll(40);
            let gap = 1 + self.roll(6);
            let len = self.roll(12);
            vec![(first, len), (first + len + gap, 1 + self.roll(5))]
        }
    }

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
            image_id,
            base_format: vk::Format::R8G8B8A8_UNORM,
            supports_storage: true,
            dirty_on_gpu: drawn,
            region_write_epoch: None,
            page_stamps: Arc::from([]),
            footprint_bytes: 10,
            last_used_seq: 0,
        }
    }

    #[test]
    fn covered_bytes_are_those_of_the_surfaces_that_are_left() {
        let mut dice = Dice(7);
        let mut covered = CoveredBytes::default();
        let mut there: Vec<Vec<(u64, u64)>> = Vec::new();
        for _ in 0..600 {
            if there.len() < 6 || dice.roll(2) == 0 {
                let ranges = dice.ranges();
                covered.add(&ranges);
                there.push(ranges);
            } else {
                let at = usize::try_from(dice.roll(there.len() as u64)).unwrap();
                covered.remove(&there.swap_remove(at));
            }
            let count = |byte: u64| {
                let on = |&&(start, len): &&(u64, u64)| (start..start + len).contains(&byte);
                there.iter().flatten().filter(on).count()
            };
            for byte in 0..80 {
                assert_eq!(covered.overlaps(&[(byte, 1)]), count(byte) > 0, "{byte}");
            }
            // As few stretches as the counts allow.
            let counts: Vec<usize> = (0..80).map(count).collect();
            let runs = counts.chunk_by(|a, b| a == b).filter(|run| run[0] > 0);
            assert_eq!(covered.0.len(), runs.count());
        }
        for ranges in there {
            covered.remove(&ranges);
        }
        assert!(covered.0.is_empty());
        assert_eq!(covered.bounds(), (u64::MAX, 0));
    }

    /// The lookups say what a search through the whole list says.
    fn check(mirror: &SurfaceMirror, expected: &[ResidentSurfaceSnapshot]) {
        assert_eq!(mirror.snapshots.len(), expected.len());
        assert_eq!(mirror.by_key.len(), expected.len());
        assert_eq!(mirror.by_image.len(), expected.len());
        for want in expected {
            let at = mirror.by_key[&want.key];
            let found = &mirror.snapshots[at];
            assert_eq!(found.image_id, want.image_id);
            assert_eq!(found.dirty_on_gpu, want.dirty_on_gpu);
            assert_eq!(mirror.by_image[&want.image_id], at);
            assert_eq!(mirror.drawn.contains(&at), want.dirty_on_gpu);
            assert!(mirror.by_first_phys[&want.key.phys_ranges[0].0].contains(&at));
        }
        let places: usize = mirror.by_first_phys.values().map(Vec::len).sum();
        assert_eq!(places, expected.len());
        assert_eq!(mirror.total_bytes, expected.len() as u64 * 10);
        for byte in 0..80 {
            let covered = expected
                .iter()
                .flat_map(|s| s.key.phys_ranges.iter())
                .any(|&(start, len)| (start..start + len).contains(&byte));
            let asked = mirror.covers_any(&[(byte, 1)], byte, byte + 1);
            assert_eq!(asked, covered, "{byte}");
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
            if dice.roll(2) == 0 {
                mirror.update(added, &removed);
            } else {
                // The worker's own order, which says nothing about the places here.
                expected.rotate_left(1);
                mirror.replace(Arc::from(expected.clone()));
            }
            check(&mirror, &expected);
        }
        mirror.replace(Arc::from([]));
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
        mirror.replace(Arc::from([newer.clone(), surface(4, &[(4, 8)], false)]));
        check(&mirror, &[newer, surface(4, &[(4, 8)], false)]);
    }
}
