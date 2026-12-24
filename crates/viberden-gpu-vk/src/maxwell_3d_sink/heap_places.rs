//! Where the bindless heap keeps each descriptor of the guest's texture pool.
//!
//! A game may write its descriptors into a ring of thousands of slots. Most of those say the same
//! as others, or are left from frames long gone, and nothing tells which a shader may still read.
//! The heap has one place for each distinct descriptor, and shaders look up the place of a slot.

use viberden_hw_spec::maxwell::TicDescriptor;
use viberden_shader::BINDLESS_HEAP_TEXTURE_COUNT;

use crate::resident_surfaces::FxHashMap;

/// The place of a slot without a texture, which reads zero.
const NO_TEXTURE: u32 = 0;

#[derive(Debug, Clone, Copy, Default)]
struct Place {
    words: [u32; 8],
    /// How many slots of the pool have this descriptor.
    slots: u32,
}

#[derive(Debug)]
pub(crate) struct HeapPlaces {
    of_slot: Vec<u32>,
    places: Vec<Place>,
    by_words: FxHashMap<[u32; 8], u32>,
    free: Vec<u32>,
    /// Slots that read zero because every place was taken when their descriptor came.
    pub(crate) without_place: u64,
}

impl Default for HeapPlaces {
    fn default() -> Self {
        Self {
            of_slot: Vec::new(),
            places: vec![Place::default()],
            by_words: FxHashMap::default(),
            free: Vec::new(),
            without_place: 0,
        }
    }
}

impl HeapPlaces {
    pub(super) fn new(pool: &[[u32; 8]]) -> Self {
        let mut places = Self {
            of_slot: vec![NO_TEXTURE; pool.len()],
            ..Self::default()
        };
        for (slot, &words) in (0..).zip(pool) {
            places.put(slot, words, &mut Vec::new());
        }
        places
    }

    /// Puts a descriptor into a slot of the pool and returns its place. Places that got or lost
    /// their descriptor go to `changed`, some of them twice.
    pub(super) fn put(&mut self, slot: u32, words: [u32; 8], changed: &mut Vec<u32>) -> u32 {
        let place = self.take_place(words, changed);
        let before = usize::try_from(slot)
            .ok()
            .and_then(|slot| self.of_slot.get_mut(slot))
            .map(|of_slot| std::mem::replace(of_slot, place));
        // A slot past the pool holds nothing.
        self.leave_place(before.unwrap_or(place), changed);
        place
    }

    /// The descriptor of `place`, or an empty one.
    pub(super) fn words(&self, place: u32) -> [u32; 8] {
        self.get(place).map_or([0; 8], |place| place.words)
    }

    /// Every place that has a descriptor, with it.
    pub(super) fn taken(&self) -> impl Iterator<Item = (u32, [u32; 8])> {
        (0..)
            .zip(&self.places)
            .filter(|(_, place)| place.slots != 0)
            .map(|(at, place)| (at, place.words))
    }

    /// The place of each slot of the pool.
    pub(super) fn of_slots(&self) -> &[u32] {
        &self.of_slot
    }

    fn get(&self, place: u32) -> Option<&Place> {
        self.places.get(usize::try_from(place).ok()?)
    }

    fn take_place(&mut self, words: [u32; 8], changed: &mut Vec<u32>) -> u32 {
        if TicDescriptor::is_null_header(&words) {
            return NO_TEXTURE;
        }
        let place = if let Some(&place) = self.by_words.get(&words) {
            place
        } else {
            let place = match self.free.pop() {
                Some(place) => place,
                None => match u32::try_from(self.places.len()) {
                    Ok(place) if place < BINDLESS_HEAP_TEXTURE_COUNT => {
                        self.places.push(Place::default());
                        place
                    }
                    _ => {
                        self.without_place = self.without_place.saturating_add(1);
                        return NO_TEXTURE;
                    }
                },
            };
            self.by_words.insert(words, place);
            changed.push(place);
            place
        };
        if let Some(place) = self.places.get_mut(place as usize) {
            place.words = words;
            place.slots = place.slots.saturating_add(1);
        }
        place
    }

    fn leave_place(&mut self, at: u32, changed: &mut Vec<u32>) {
        if at == NO_TEXTURE {
            return;
        }
        if let Some(place) = self.places.get_mut(at as usize) {
            place.slots = place.slots.saturating_sub(1);
            if place.slots == 0 {
                self.by_words.remove(&place.words);
                place.words = [0; 8];
                self.free.push(at);
                changed.push(at);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn descriptor(number: u32) -> [u32; 8] {
        let mut words = [0; 8];
        words[0] = 0x08;
        words[1] = number;
        words
    }

    #[test]
    fn slots_with_the_same_descriptor_share_a_place() {
        let (a, b, c) = (descriptor(1), descriptor(2), descriptor(3));
        let mut heap = HeapPlaces::new(&[a, b, [0; 8], a, b, a]);
        assert_eq!(heap.of_slots(), [1, 2, 0, 1, 2, 1]);
        assert_eq!(heap.taken().collect::<Vec<_>>(), [(1, a), (2, b)]);

        // One more of the same changes no place.
        let mut changed = Vec::new();
        assert_eq!(heap.put(2, b, &mut changed), 2);
        assert_eq!(heap.put(1, a, &mut changed), 1);
        assert_eq!(heap.put(1, a, &mut changed), 1);
        assert_eq!(changed, Vec::<u32>::new());

        // The last slot that has a descriptor leaves the place to the next one.
        heap.put(2, [0; 8], &mut changed);
        heap.put(4, [0; 8], &mut changed);
        assert_eq!(changed, [2]);
        assert_eq!((heap.words(1), heap.words(2)), (a, [0; 8]));
        assert_eq!(heap.put(5, c, &mut changed), 2);
        assert_eq!(changed, [2, 2]);
        assert_eq!(heap.of_slots(), [1, 1, 0, 1, 0, 2]);
        assert_eq!(heap.taken().collect::<Vec<_>>(), [(1, a), (2, c)]);
        assert_eq!((heap.words(2), heap.words(77)), (c, [0; 8]));
        // What left is as new when it comes back.
        assert_eq!(heap.put(2, b, &mut changed), 3);
        assert_eq!(heap.words(3), b);
    }

    #[test]
    fn a_descriptor_takes_the_place_that_its_own_slot_leaves_only_later() {
        let mut heap = HeapPlaces::new(&[descriptor(1)]);
        let mut changed = Vec::new();
        assert_eq!(heap.put(0, descriptor(2), &mut changed), 2);
        assert_eq!(changed, [2, 1]);
        assert_eq!(heap.put(0, descriptor(3), &mut changed), 1);
        // Outside the pool there is nothing to read it from.
        changed.clear();
        heap.put(9, descriptor(4), &mut changed);
        assert_eq!(heap.taken().count(), 1);
    }

    #[test]
    fn a_descriptor_without_a_place_reads_zero_and_is_counted() {
        let pool: Vec<[u32; 8]> = (1..=BINDLESS_HEAP_TEXTURE_COUNT).map(descriptor).collect();
        let mut heap = HeapPlaces::new(&pool);
        assert_eq!(heap.of_slots().last(), Some(&NO_TEXTURE));
        assert_eq!(heap.without_place, 1);
        assert_eq!(
            heap.of_slots()[pool.len() - 2],
            BINDLESS_HEAP_TEXTURE_COUNT - 1
        );
        let last = u32::try_from(pool.len()).unwrap() - 1;
        heap.put(0, [0; 8], &mut Vec::new());
        assert_eq!(heap.put(last, descriptor(7777), &mut Vec::new()), 7777);
        assert_eq!(heap.put(last, pool[last as usize], &mut Vec::new()), 1);
    }
}
