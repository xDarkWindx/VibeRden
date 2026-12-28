//! Copies of surfaces, found by what they were made of.
//!
//! A frame asks for its copies in turn, always in the same order. With room for one less than it
//! takes, the oldest one is always the next to be asked for, and each of them is made again. So
//! there is room for more than a frame takes, and what bounds it is the memory of the card.

use std::hash::Hash;

use crate::resident_surfaces::FxHashMap;

/// Something that takes memory of the card.
pub(super) trait OnCard {
    fn bytes(&self) -> usize;
}

struct Entry<V> {
    value: V,
    last_used: u64,
}

pub(super) struct CopyCache<K, V> {
    kept: FxHashMap<K, Entry<V>>,
    bytes: usize,
    most: usize,
    most_bytes: usize,
    uses: u64,
}

impl<K: Clone + Eq + Hash, V: OnCard> CopyCache<K, V> {
    pub(super) fn new(most: usize, most_bytes: usize) -> Self {
        Self {
            kept: FxHashMap::default(),
            bytes: 0,
            most,
            most_bytes,
            uses: 0,
        }
    }

    pub(super) const fn bytes(&self) -> usize {
        self.bytes
    }

    /// The copy of `key`, which somebody uses now.
    pub(super) fn use_of(&mut self, key: &K) -> Option<&mut V> {
        let entry = self.kept.get_mut(key)?;
        self.uses = self.uses.saturating_add(1);
        entry.last_used = self.uses;
        Some(&mut entry.value)
    }

    /// Keeps `value` and returns those that go for it: what `key` had before, and the ones that
    /// nobody used the longest and that need not stay.
    pub(super) fn insert(&mut self, key: K, value: V, stays: impl Fn(&V) -> bool) -> Vec<V> {
        let mut gone: Vec<V> = self.remove(&key).into_iter().collect();
        self.uses = self.uses.saturating_add(1);
        self.bytes = self.bytes.saturating_add(value.bytes());
        let last_used = self.uses;
        self.kept.insert(key, Entry { value, last_used });
        while self.kept.len() > self.most || self.bytes > self.most_bytes {
            let oldest = (self.kept.iter())
                .filter(|(_, kept)| kept.last_used != last_used && !stays(&kept.value))
                .min_by_key(|(_, kept)| kept.last_used)
                .map(|(key, _)| key.clone());
            let Some(value) = oldest.and_then(|key| self.remove(&key)) else {
                break;
            };
            gone.push(value);
        }
        gone
    }

    pub(super) fn remove(&mut self, key: &K) -> Option<V> {
        let value = self.kept.remove(key)?.value;
        self.bytes = self.bytes.saturating_sub(value.bytes());
        Some(value)
    }

    /// Takes out the copies whose key is one that `is_gone` tells.
    pub(super) fn remove_all(&mut self, is_gone: impl Fn(&K) -> bool) -> Vec<V> {
        let gone: Vec<V> = (self.kept)
            .extract_if(|key, _| is_gone(key))
            .map(|(_, kept)| kept.value)
            .collect();
        let bytes = gone
            .iter()
            .map(OnCard::bytes)
            .fold(0, usize::saturating_add);
        self.bytes = self.bytes.saturating_sub(bytes);
        gone
    }

    /// How many there are, and the memory that they take.
    pub(super) fn size(&self) -> (usize, usize) {
        (self.kept.len(), self.bytes)
    }
}

#[cfg(test)]
mod tests {
    use super::{CopyCache, OnCard};

    /// Name and size.
    #[derive(Debug, PartialEq, Eq)]
    struct Copy(u32, usize);

    impl OnCard for Copy {
        fn bytes(&self) -> usize {
            self.1
        }
    }

    fn none(_: &Copy) -> bool {
        false
    }

    #[test]
    fn the_copy_that_nobody_used_the_longest_goes_first() {
        let mut cache = CopyCache::new(3, 100);
        for key in 1..=3 {
            assert_eq!(cache.insert(key, Copy(key, 10), none), []);
        }
        assert_eq!(cache.use_of(&1), Some(&mut Copy(1, 10)));
        assert_eq!(cache.use_of(&9), None);
        assert_eq!(cache.insert(4, Copy(4, 10), none), [Copy(2, 10)]);
        // One that something else still names stays, though it is the next.
        let stays = |copy: &Copy| copy.0 == 3;
        assert_eq!(cache.insert(5, Copy(5, 10), stays), [Copy(1, 10)]);
        assert_eq!(cache.size(), (3, 30));
        // A large one takes the room of several, and the last one is always kept.
        assert_eq!(
            cache.insert(6, Copy(6, 90), none),
            [Copy(3, 10), Copy(4, 10)]
        );
        assert_eq!(cache.size(), (2, 100));
        assert_eq!(
            cache.insert(7, Copy(7, 200), none),
            [Copy(5, 10), Copy(6, 90)]
        );
        assert_eq!(cache.size(), (1, 200));
        assert_eq!(cache.insert(8, Copy(8, 1), |_| true), []);
        assert_eq!(cache.size(), (2, 201));
    }

    #[test]
    fn the_next_copy_of_a_key_hands_the_one_before_back() {
        let mut cache = CopyCache::new(8, 30);
        assert_eq!(cache.insert(1, Copy(1, 10), none), []);
        assert_eq!(cache.insert(1, Copy(2, 20), none), [Copy(1, 10)]);
        assert_eq!(cache.size(), (1, 20));
        assert_eq!(cache.use_of(&1), Some(&mut Copy(2, 20)));
    }

    #[test]
    fn a_copy_that_is_taken_out_leaves_its_room() {
        let mut cache = CopyCache::new(8, 30);
        for key in 1..=3 {
            assert_eq!(cache.insert(key, Copy(key, 10), none), []);
        }
        assert_eq!(cache.remove(&2), Some(Copy(2, 10)));
        assert_eq!(cache.remove(&2), None);
        assert_eq!(cache.size(), (2, 20));
        assert_eq!(cache.insert(4, Copy(4, 10), none), []);
        let mut gone = cache.remove_all(|&key| key != 3);
        gone.sort_by_key(|copy| copy.0);
        assert_eq!(gone, [Copy(1, 10), Copy(4, 10)]);
        assert_eq!(cache.size(), (1, 10));
    }
}
