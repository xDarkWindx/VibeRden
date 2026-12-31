//! Surfaces that the textures of the bindless heap are read from, which making room must spare.

use viberden_types::ImageHandle;

use crate::resident_surfaces::FxHashMap;

/// Inline single-surface slot representation avoiding per-draw `Vec<ImageHandle>` allocations on
/// the dominant 1-surface-per-heap-slot path.
enum HeldSlot {
    One(ImageHandle),
    Many(Vec<ImageHandle>),
}

/// The surfaces of each heap slot, and how many slots hold each surface.
#[derive(Default)]
pub(crate) struct HeldSurfaces {
    by_slot: FxHashMap<u32, HeldSlot>,
    holders: FxHashMap<ImageHandle, u32>,
}

impl HeldSurfaces {
    /// Zero-allocation fast path when a heap slot reads from a single surface (or none).
    /// Returns immediately with zero hash-map mutations when `slot` already holds `surface`.
    #[inline]
    pub(crate) fn hold_one(&mut self, slot: u32, surface: Option<ImageHandle>) {
        let Some(surface) = surface else {
            self.release(slot);
            return;
        };
        if let Some(HeldSlot::One(prev)) = self.by_slot.get(&slot)
            && *prev == surface
        {
            return;
        }
        let holders = self.holders.entry(surface).or_default();
        *holders = holders.saturating_add(1);
        let before = self.by_slot.insert(slot, HeldSlot::One(surface));
        self.let_go(before);
    }

    /// `slot` is read from `surfaces` from now on, and from nothing else.
    pub(crate) fn hold(&mut self, slot: u32, surfaces: Vec<ImageHandle>) {
        if surfaces.is_empty() {
            self.release(slot);
            return;
        }
        if let &[only] = surfaces.as_slice() {
            self.hold_one(slot, Some(only));
            return;
        }
        for &surface in &surfaces {
            let holders = self.holders.entry(surface).or_default();
            *holders = holders.saturating_add(1);
        }
        let before = self.by_slot.insert(slot, HeldSlot::Many(surfaces));
        self.let_go(before);
    }

    pub(crate) fn release(&mut self, slot: u32) {
        let before = self.by_slot.remove(&slot);
        self.let_go(before);
    }

    pub(crate) fn release_all(&mut self) {
        self.by_slot.clear();
        self.holders.clear();
    }

    pub(crate) fn is_held(&self, surface: ImageHandle) -> bool {
        self.holders.contains_key(&surface)
    }

    #[inline]
    fn dec_holder(&mut self, surface: ImageHandle) {
        if let Some(holders) = self.holders.get_mut(&surface) {
            *holders = holders.saturating_sub(1);
            if *holders == 0 {
                self.holders.remove(&surface);
            }
        }
    }

    fn let_go(&mut self, before: Option<HeldSlot>) {
        match before {
            None => {}
            Some(HeldSlot::One(surface)) => self.dec_holder(surface),
            Some(HeldSlot::Many(surfaces)) => {
                for surface in surfaces {
                    self.dec_holder(surface);
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::num::NonZeroU32;
    use viberden_types::SlotMap;

    #[test]
    fn a_surface_is_held_while_any_slot_reads_from_it() {
        let mut slots = SlotMap::new(NonZeroU32::new(8).unwrap());
        let [a, b, c]: [ImageHandle; 3] = std::array::from_fn(|_| slots.insert(()).unwrap());
        let mut held = HeldSurfaces::default();
        held.hold(1, vec![a, a, b]);
        held.hold(2, vec![b]);
        assert_eq!([a, b, c].map(|s| held.is_held(s)), [true, true, false]);
        held.hold(1, vec![a, c]);
        assert_eq!([a, b, c].map(|s| held.is_held(s)), [true, true, true]);
        held.release(2);
        held.release(7);
        assert_eq!([a, b, c].map(|s| held.is_held(s)), [true, false, true]);
        held.release(1);
        assert_eq!([a, b, c].map(|s| held.is_held(s)), [false; 3]);
        held.hold(3, vec![a]);
        held.release_all();
        assert!(!held.is_held(a));
        held.release(3);
        assert!(!held.is_held(a));
    }
}
