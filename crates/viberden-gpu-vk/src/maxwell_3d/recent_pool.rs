//! Images that nobody uses any more, kept for the next user of one alike.
//!
//! What came last stays. A pool that refuses newcomers once it is full keeps the images of a scene
//! that is over, and every frame of the next one makes and destroys its own.

use std::collections::VecDeque;

/// Something that costs more to make than to keep.
pub(super) trait Kept {
    /// What makes one fit for the user of another.
    type Shape: PartialEq;

    fn shape(&self) -> &Self::Shape;
    /// Device memory that it holds.
    fn bytes(&self) -> usize;
}

/// How much device memory a pool of images may keep on a card with `device_bytes`: enough for the
/// targets that a frame at a high resolution replaces, without taking much from a small card.
pub(super) fn image_bytes_to_keep(device_bytes: u64) -> usize {
    let share = usize::try_from(device_bytes / 16).unwrap_or(usize::MAX);
    share.clamp(256 << 20, 1 << 30)
}

/// The one that came first is in front.
pub(super) struct RecentPool<T> {
    kept: VecDeque<T>,
    bytes: usize,
    most: usize,
    most_bytes: usize,
}

impl<T: Kept> RecentPool<T> {
    pub(super) const fn new(most: usize, most_bytes: usize) -> Self {
        Self {
            kept: VecDeque::new(),
            bytes: 0,
            most,
            most_bytes,
        }
    }

    pub(super) const fn bytes(&self) -> usize {
        self.bytes
    }

    pub(super) const fn most_bytes(&self) -> usize {
        self.most_bytes
    }

    /// Takes out one of `shape`, preferring the newest matching `prefer` so pooled views stay
    /// paired with the guest surface that previously referenced them.
    pub(super) fn take_preferring(
        &mut self,
        shape: &T::Shape,
        prefer: impl Fn(&T) -> bool,
    ) -> Option<T> {
        let idx = self
            .kept
            .iter()
            .rposition(|kept| kept.shape() == shape && prefer(kept))
            .or_else(|| self.kept.iter().rposition(|kept| kept.shape() == shape))?;
        let kept = self.kept.remove(idx)?;
        self.bytes = self.bytes.saturating_sub(kept.bytes());
        Some(kept)
    }

    /// Takes out one of `shape`, the last that came.
    pub(super) fn take(&mut self, shape: &T::Shape) -> Option<T> {
        let newest = self.kept.iter().rposition(|kept| kept.shape() == shape)?;
        let kept = self.kept.remove(newest)?;
        self.bytes = self.bytes.saturating_sub(kept.bytes());
        Some(kept)
    }

    /// Keeps `new`, which no GPU work refers to any more, and adds those that have to go for it to
    /// `dropped`: itself, if it never fits.
    pub(super) fn put(&mut self, new: T, dropped: &mut Vec<T>) {
        if new.bytes() > self.most_bytes {
            dropped.push(new);
            return;
        }
        self.bytes = self.bytes.saturating_add(new.bytes());
        self.kept.push_back(new);
        while self.kept.len() > self.most || self.bytes > self.most_bytes {
            let Some(oldest) = self.kept.pop_front() else {
                break;
            };
            self.bytes = self.bytes.saturating_sub(oldest.bytes());
            dropped.push(oldest);
        }
    }

    pub(super) fn take_all(&mut self) -> impl Iterator<Item = T> {
        self.bytes = 0;
        std::mem::take(&mut self.kept).into_iter()
    }
}

#[cfg(test)]
mod tests {
    use super::{Kept, RecentPool, image_bytes_to_keep};

    /// Shape, size and name.
    #[derive(Debug, PartialEq, Eq)]
    struct Thing(u32, usize, u64);

    impl Kept for Thing {
        type Shape = u32;

        fn shape(&self) -> &u32 {
            &self.0
        }

        fn bytes(&self) -> usize {
            self.1
        }
    }

    #[test]
    fn a_pool_keeps_a_share_of_the_memory_of_the_card() {
        let keeps = |gib: u64| image_bytes_to_keep(gib << 30) >> 20;
        assert_eq!([0, 2, 8, 16, 24].map(keeps), [256, 256, 512, 1024, 1024]);
    }

    #[test]
    fn a_full_pool_lets_the_oldest_go() {
        let mut pool = RecentPool::new(4, 1_000);
        let mut dropped = Vec::new();
        // Things that nobody asks for again fill the pool.
        for name in 1..=4 {
            pool.put(Thing(16, 10, name), &mut dropped);
        }
        assert_eq!(dropped, []);
        pool.put(Thing(64, 10, 500), &mut dropped);
        assert_eq!(dropped.last().map(|thing| thing.2), Some(1));
        dropped.clear();
        assert_eq!(pool.take(&64), Some(Thing(64, 10, 500)));
        assert_eq!(pool.take(&64), None);
        // A large one takes the room of many.
        pool.put(Thing(64, 990, 501), &mut dropped);
        assert_eq!(dropped, [Thing(16, 10, 2), Thing(16, 10, 3)]);
        assert_eq!(pool.take(&16), Some(Thing(16, 10, 4)));
        // What was taken makes room.
        dropped.clear();
        pool.put(Thing(16, 10, 5), &mut dropped);
        assert_eq!(dropped, []);
        // What can never fit takes nobody's place.
        pool.put(Thing(64, 1_001, 502), &mut dropped);
        assert_eq!(dropped, [Thing(64, 1_001, 502)]);
        let left: Vec<u64> = pool.take_all().map(|thing| thing.2).collect();
        assert_eq!(left, [501, 5]);
        assert_eq!((pool.take(&64), pool.bytes), (None, 0));
    }

    #[test]
    fn the_last_of_a_shape_that_came_goes_first() {
        let mut pool = RecentPool::new(4, 1_000);
        for name in 1..=3 {
            pool.put(Thing(16, 10, name), &mut Vec::new());
        }
        let taken = [(); 3].map(|()| pool.take(&16).unwrap().2);
        assert_eq!(taken, [3, 2, 1]);
    }
}
