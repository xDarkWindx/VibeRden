//! The textures of the bindless heap that a surface may stand in for, by slot and by memory.

use crate::resident_surfaces::FxHashMap;

/// A texture in a slot of the heap.
pub(super) trait HeapTexture {
    fn slot(&self) -> u32;
    /// Where the surface that stands in for it starts, if its memory is there.
    fn first_phys(&self) -> Option<u64>;
    fn forget_memory(&mut self);
}

/// One texture for each slot, at a place that it keeps.
pub(super) struct HeapCandidates<T> {
    list: Vec<T>,
    by_slot: FxHashMap<u32, usize>,
    by_first_phys: FxHashMap<u64, Vec<usize>>,
}

impl<T> Default for HeapCandidates<T> {
    fn default() -> Self {
        Self {
            list: Vec::new(),
            by_slot: FxHashMap::default(),
            by_first_phys: FxHashMap::default(),
        }
    }
}

impl<T: HeapTexture> HeapCandidates<T> {
    #[inline]
    pub(super) fn is_empty(&self) -> bool {
        self.by_first_phys.is_empty()
    }

    #[inline]
    pub(super) fn all(&self) -> &[T] {
        &self.list
    }

    #[inline]
    pub(super) fn has_first_phys(&self, first: u64) -> bool {
        self.by_first_phys.contains_key(&first)
    }

    pub(super) fn new(textures: Vec<T>) -> Self {
        let mut candidates = Self::default();
        for texture in textures {
            candidates.put(texture);
        }
        candidates
    }

    /// Takes the place of the one in the same slot.
    pub(super) fn put(&mut self, texture: T) {
        let slot = texture.slot();
        let first = texture.first_phys();
        let at = if let Some(&at) = self.by_slot.get(&slot) {
            self.leave_memory(at);
            if let Some(place) = self.list.get_mut(at) {
                *place = texture;
            }
            at
        } else {
            let at = self.list.len();
            self.by_slot.insert(slot, at);
            self.list.push(texture);
            at
        };
        if let Some(first) = first {
            self.by_first_phys.entry(first).or_default().push(at);
        }
    }

    /// No surface may stand in for the texture of `slot` from now on.
    pub(super) fn forget(&mut self, slot: u32) {
        if let Some(&at) = self.by_slot.get(&slot) {
            self.leave_memory(at);
            if let Some(texture) = self.list.get_mut(at) {
                texture.forget_memory();
            }
        }
    }

    /// Those for a surface whose memory starts at `first`.
    pub(super) fn starting_at(&self, first: u64) -> impl Iterator<Item = &T> {
        self.by_first_phys
            .get(&first)
            .into_iter()
            .flatten()
            .filter_map(|&at| self.list.get(at))
    }

    /// Lets `change` move the textures, and returns whether it says that it moved any.
    pub(super) fn update(&mut self, mut change: impl FnMut(&mut T) -> bool) -> bool {
        let mut any = false;
        for texture in &mut self.list {
            any |= change(texture);
        }
        if any {
            self.by_first_phys.clear();
            for (at, texture) in self.list.iter().enumerate() {
                if let Some(first) = texture.first_phys() {
                    self.by_first_phys.entry(first).or_default().push(at);
                }
            }
        }
        any
    }

    fn leave_memory(&mut self, at: usize) {
        if let Some(first) = self.list.get(at).and_then(T::first_phys)
            && let Some(places) = self.by_first_phys.get_mut(&first)
        {
            places.retain(|&place| place != at);
            if places.is_empty() {
                self.by_first_phys.remove(&first);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[derive(Debug, Clone, Copy, PartialEq)]
    struct Texture(u32, Option<u64>);

    impl HeapTexture for Texture {
        fn slot(&self) -> u32 {
            self.0
        }
        fn first_phys(&self) -> Option<u64> {
            self.1
        }
        fn forget_memory(&mut self) {
            self.1 = None;
        }
    }

    fn slots(of: &HeapCandidates<Texture>, first: u64) -> Vec<u32> {
        of.starting_at(first).map(HeapTexture::slot).collect()
    }

    #[test]
    fn a_slot_has_one_texture_which_is_found_where_it_starts() {
        let mut all = HeapCandidates::new(vec![
            Texture(5, Some(0x100)),
            Texture(9, Some(0x100)),
            Texture(2, None),
        ]);
        assert_eq!(slots(&all, 0x100), [5, 9]);
        all.put(Texture(5, Some(0x200)));
        assert_eq!((slots(&all, 0x100), slots(&all, 0x200)), (vec![9], vec![5]));
        all.put(Texture(2, Some(0x200)));
        assert_eq!(slots(&all, 0x200), [5, 2]);
        all.forget(5);
        all.forget(77);
        assert_eq!(slots(&all, 0x200), [2]);
        assert_eq!(all.list.len(), 3);

        assert!(!all.update(|_| false));
        let moved = all.update(|texture| {
            let moves = texture.0 == 9;
            if moves {
                texture.1 = Some(0x300);
            }
            moves
        });
        assert!(moved);
        assert_eq!((slots(&all, 0x100), slots(&all, 0x300)), (vec![], vec![9]));
        all.put(Texture(9, None));
        assert_eq!(slots(&all, 0x300), Vec::<u32>::new());
    }
}
