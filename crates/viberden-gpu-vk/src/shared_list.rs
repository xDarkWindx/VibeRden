//! A list that is cheap to copy, and cheap to change in a few places while copies are around.

use std::sync::Arc;

/// Items that are copied together when one of them changes.
const CHUNK: usize = 32;

#[derive(Debug)]
pub(crate) struct SharedList<T> {
    /// All of them are full but the last, which is not empty.
    chunks: Arc<Vec<Arc<Vec<T>>>>,
    len: usize,
}

impl<T> Clone for SharedList<T> {
    fn clone(&self) -> Self {
        Self {
            chunks: Arc::clone(&self.chunks),
            len: self.len,
        }
    }
}

impl<T> Default for SharedList<T> {
    fn default() -> Self {
        Self {
            chunks: Arc::default(),
            len: 0,
        }
    }
}

const fn place(at: usize) -> (usize, usize) {
    (at / CHUNK, at % CHUNK)
}

impl<T> SharedList<T> {
    pub(crate) const fn len(&self) -> usize {
        self.len
    }

    pub(crate) const fn is_empty(&self) -> bool {
        self.len == 0
    }

    pub(crate) fn get(&self, at: usize) -> Option<&T> {
        let (chunk, item) = place(at);
        self.chunks.get(chunk)?.get(item)
    }

    pub(crate) fn iter(&self) -> impl Iterator<Item = &T> + Clone {
        self.chunks.iter().flat_map(|chunk| chunk.iter())
    }

    /// Whether `other` is a copy of this list since when neither changed.
    pub(crate) fn is_same(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.chunks, &other.chunks)
    }
}

impl<T: Clone> SharedList<T> {
    pub(crate) fn get_mut(&mut self, at: usize) -> Option<&mut T> {
        let (chunk, item) = place(at);
        if at >= self.len {
            return None;
        }
        let chunk = Arc::make_mut(&mut self.chunks).get_mut(chunk)?;
        Arc::make_mut(chunk).get_mut(item)
    }

    pub(crate) fn push(&mut self, item: T) {
        let chunks = Arc::make_mut(&mut self.chunks);
        if let Some(chunk) = chunks.last_mut().filter(|chunk| chunk.len() < CHUNK) {
            Arc::make_mut(chunk).push(item);
        } else {
            let mut chunk = Vec::with_capacity(CHUNK);
            chunk.push(item);
            chunks.push(Arc::new(chunk));
        }
        self.len = self.len.saturating_add(1);
    }

    /// Takes the item at `at` out and puts the last one there.
    pub(crate) fn swap_remove(&mut self, at: usize) -> Option<T> {
        if at >= self.len {
            return None;
        }
        let chunks = Arc::make_mut(&mut self.chunks);
        let chunk = Arc::make_mut(chunks.last_mut()?);
        let last = chunk.pop()?;
        if chunk.is_empty() {
            chunks.pop();
        }
        self.len = self.len.saturating_sub(1);
        match self.get_mut(at) {
            Some(place) => Some(std::mem::replace(place, last)),
            None => Some(last),
        }
    }
}

impl<T> SharedList<T> {
    pub(crate) fn from_iter_with_capacity<I: IntoIterator<Item = T>>(
        expected_len: usize,
        items: I,
    ) -> Self {
        let mut chunks: Vec<Arc<Vec<T>>> = Vec::with_capacity(expected_len.div_ceil(CHUNK));
        let mut cur: Vec<T> = Vec::new();
        let mut len: usize = 0;
        for item in items {
            if cur.is_empty() {
                cur = Vec::with_capacity(CHUNK);
            }
            cur.push(item);
            len = len.saturating_add(1);
            if cur.len() == CHUNK {
                chunks.push(Arc::new(std::mem::take(&mut cur)));
            }
        }
        if !cur.is_empty() {
            chunks.push(Arc::new(cur));
        }
        Self {
            chunks: Arc::new(chunks),
            len,
        }
    }
}

impl<T: Clone> FromIterator<T> for SharedList<T> {
    fn from_iter<I: IntoIterator<Item = T>>(items: I) -> Self {
        let iter = items.into_iter();
        let (lo, hi) = iter.size_hint();
        Self::from_iter_with_capacity(hi.unwrap_or(lo), iter)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn items<T: Copy>(list: &SharedList<T>) -> Vec<T> {
        list.iter().copied().collect()
    }

    #[test]
    fn it_does_what_a_vector_does() {
        let mut list = SharedList::default();
        let mut expected = Vec::new();
        for step in 0..500_usize {
            if step % 3 == 2 && !expected.is_empty() || (300..400).contains(&step) {
                let at = step * 7 % (expected.len() + 1);
                let there = (at < expected.len()).then(|| expected.swap_remove(at));
                assert_eq!(list.swap_remove(at), there);
            } else {
                list.push(step);
                expected.push(step);
            }
            assert_eq!(items(&list), expected);
            assert_eq!(
                (list.len(), list.is_empty()),
                (expected.len(), expected.is_empty())
            );
            for at in [0, step, expected.len().saturating_sub(1), expected.len()] {
                assert_eq!(list.get(at), expected.get(at));
                assert_eq!(list.get_mut(at), expected.get_mut(at));
            }
        }
        assert!(list.len() > CHUNK);
        assert_eq!(
            items(&expected.iter().copied().collect::<SharedList<_>>()),
            expected
        );
    }

    #[test]
    fn a_change_copies_one_chunk_and_leaves_the_copies_alone() {
        let mut list: SharedList<usize> = (0..CHUNK * 3).collect();
        let copy = list.clone();
        assert!(list.is_same(&copy));
        *list.get_mut(CHUNK).unwrap() = 1000;
        assert!(!list.is_same(&copy));
        assert_eq!(
            (list.get(CHUNK), copy.get(CHUNK)),
            (Some(&1000), Some(&CHUNK))
        );
        let shared = |chunk: usize| Arc::ptr_eq(&list.chunks[chunk], &copy.chunks[chunk]);
        assert_eq!([shared(0), shared(1), shared(2)], [true, false, true]);
        assert_eq!(items(&copy), (0..CHUNK * 3).collect::<Vec<_>>());
    }
}
