//! Buffers that go around while a walk through the heap brings textures, and the texels in them.

use std::ops::Deref;
use std::sync::{Arc, Mutex, MutexGuard, OnceLock, PoisonError, Weak};

/// Buffers that wait for the next texture. New ones cost a page fault every 4 KiB, which takes
/// longer than to convert what goes there.
const MAX_SPARE_BYTES: usize = 256 << 20;

/// Buffers for the bytes of textures. The threads that convert these take them from here, and with
/// the last of [`Texels`] they come back.
#[derive(Debug, Default)]
pub(crate) struct SpareBuffers(Mutex<Spares>);

/// The buffers, the smallest first.
#[derive(Debug, Default)]
struct Spares {
    buffers: Vec<Vec<u8>>,
    /// What they take up, used or not.
    bytes: usize,
}

impl Spares {
    /// Where the buffers with room for `len` bytes begin.
    fn first_with(&self, len: usize) -> usize {
        self.buffers
            .partition_point(|buffer| buffer.capacity() < len)
    }
}

impl SpareBuffers {
    fn spares(&self) -> MutexGuard<'_, Spares> {
        self.0.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// A spare buffer with room for `len` bytes.
    fn find(&self, len: usize) -> Option<Vec<u8>> {
        let mut spares = self.spares();
        let fits = spares.first_with(len);
        // One that is far too large is left for a texture that needs it.
        let most = len.saturating_mul(4);
        if (spares.buffers.get(fits)?).capacity() > most {
            return None;
        }
        let buffer = spares.buffers.remove(fits);
        spares.bytes = spares.bytes.saturating_sub(buffer.capacity());
        Some(buffer)
    }

    /// A buffer with anything in it.
    pub(crate) fn take(&self, len: usize) -> Vec<u8> {
        self.find(len).map_or_else(
            || Self::fresh(len),
            |mut buffer| {
                buffer.resize(len, 0);
                buffer
            },
        )
    }

    /// A buffer of zeros.
    pub(crate) fn take_zeroed(&self, len: usize) -> Vec<u8> {
        self.find(len).map_or_else(
            || Self::fresh(len),
            |mut buffer| {
                buffer.clear();
                buffer.resize(len, 0);
                buffer
            },
        )
    }

    /// Zeros in a new buffer. Textures of about the same size fit into the buffers of each other.
    fn fresh(len: usize) -> Vec<u8> {
        let mut buffer = vec![0; len.checked_next_power_of_two().unwrap_or(len)];
        buffer.truncate(len);
        buffer
    }

    pub(crate) fn keep(&self, buffer: Vec<u8>) {
        let mut spares = self.spares();
        let bytes = spares.bytes.saturating_add(buffer.capacity());
        if buffer.capacity() != 0 && bytes <= MAX_SPARE_BYTES {
            spares.bytes = bytes;
            let at = spares.first_with(buffer.capacity());
            spares.buffers.insert(at, buffer);
        }
    }
}

/// The bytes of a texture as the host takes them, for whoever still has to upload it.
#[derive(Clone)]
pub struct Texels(Arc<Buffer>);

struct Buffer {
    bytes: Vec<u8>,
    /// Where the buffer goes with the last of its [`Texels`], if that is still there.
    home: Weak<SpareBuffers>,
}

impl Drop for Buffer {
    fn drop(&mut self) {
        if let Some(home) = self.home.upgrade() {
            home.keep(std::mem::take(&mut self.bytes));
        }
    }
}

impl Texels {
    pub(crate) fn with_home(bytes: Vec<u8>, home: &Arc<SpareBuffers>) -> Self {
        Self(Arc::new(Buffer {
            bytes,
            home: Arc::downgrade(home),
        }))
    }

    /// No bytes, for a texture that the device has already.
    pub(crate) fn none() -> Self {
        static NONE: OnceLock<Texels> = OnceLock::new();
        NONE.get_or_init(|| Self::from(Vec::new())).clone()
    }
}

impl From<Vec<u8>> for Texels {
    fn from(bytes: Vec<u8>) -> Self {
        Self(Arc::new(Buffer {
            bytes,
            home: Weak::new(),
        }))
    }
}

impl Deref for Texels {
    type Target = [u8];

    fn deref(&self) -> &[u8] {
        &self.0.bytes
    }
}

impl PartialEq for Texels {
    fn eq(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.0, &other.0) || self[..] == other[..]
    }
}

impl Eq for Texels {}

impl std::fmt::Debug for Texels {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "Texels({} bytes)", self.len())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_texture_gets_the_smallest_spare_buffer_that_fits_and_the_others_stay() {
        let spare = SpareBuffers::default();
        let (small, large) = (spare.take(5 << 10), spare.take(900 << 10));
        let (at_small, at_large) = (small.as_ptr(), large.as_ptr());
        spare.keep(large);
        spare.keep(small);

        // Too large for what is there, and that is not thrown away for it.
        assert_eq!(spare.take(3 << 20).len(), 3 << 20);
        let (large, small) = (spare.take(1 << 20), spare.take(6 << 10));
        assert_eq!((large.as_ptr(), large.len()), (at_large, 1 << 20));
        assert_eq!((small.as_ptr(), small.len()), (at_small, 6 << 10));
        assert_eq!(
            (spare.spares().buffers.len(), spare.spares().bytes),
            (0, 0)
        );

        // A small texture does not take a buffer that a large one needs.
        spare.keep(large);
        let (small, large) = (spare.take(4 << 10), spare.take(1 << 20));
        assert_ne!(small.as_ptr(), at_large);
        assert_eq!(large.as_ptr(), at_large);
    }

    #[test]
    fn the_buffer_of_texels_comes_back_with_the_last_of_them_and_holds_zeros_again() {
        let spare = Arc::new(SpareBuffers::default());
        let mut bytes = spare.take_zeroed(8 << 10);
        bytes.fill(7);
        let at = bytes.as_ptr();
        let texels = Texels::with_home(bytes, &spare);
        let shared = texels.clone();
        drop(texels);
        assert_eq!(spare.spares().buffers.len(), 0);
        assert_eq!(shared[..], [7; 8 << 10]);
        drop(shared);

        let again = spare.take_zeroed(8 << 10);
        assert_eq!(again.as_ptr(), at);
        assert_eq!(again, [0; 8 << 10]);

        // Nobody walks through the heap any more.
        let late = Texels::with_home(again, &spare);
        drop(spare);
        assert_eq!(late.len(), 8 << 10);
    }
}
