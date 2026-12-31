//! Buffers for the bytes of the textures that a walk through the heap reads.

/// Buffers that wait for the next texture. New ones cost a page fault every 4 KiB.
const MAX_SPARE_BYTES: usize = 64 << 20;

/// Buffers for the bytes of textures, the smallest first.
#[derive(Default)]
pub(super) struct SpareBuffers {
    buffers: Vec<Vec<u8>>,
    /// What they take up, used or not.
    bytes: usize,
}

impl SpareBuffers {
    /// A buffer with anything in it.
    pub(super) fn take(&mut self, len: usize) -> Vec<u8> {
        let fits = self.first_with(len);
        // One that is far too large is left for a texture that needs it.
        let most = len.saturating_mul(4);
        if (self.buffers.get(fits)).is_some_and(|buffer| buffer.capacity() <= most) {
            let mut buffer = self.buffers.remove(fits);
            self.bytes = self.bytes.saturating_sub(buffer.capacity());
            buffer.resize(len, 0);
            return buffer;
        }
        // Textures of about the same size then fit into the buffers of each other.
        let mut buffer = vec![0; len.checked_next_power_of_two().unwrap_or(len)];
        buffer.truncate(len);
        buffer
    }

    pub(super) fn keep(&mut self, buffer: Vec<u8>) {
        let bytes = self.bytes.saturating_add(buffer.capacity());
        if bytes <= MAX_SPARE_BYTES {
            self.bytes = bytes;
            let at = self.first_with(buffer.capacity());
            self.buffers.insert(at, buffer);
        }
    }

    /// Where the buffers with room for `len` bytes begin.
    fn first_with(&self, len: usize) -> usize {
        self.buffers
            .partition_point(|buffer| buffer.capacity() < len)
    }

    pub(super) fn clear(&mut self) {
        *self = Self::default();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_texture_gets_the_smallest_spare_buffer_that_fits_and_the_others_stay() {
        let mut spare = SpareBuffers::default();
        let (small, large) = (spare.take(5 << 10), spare.take(900 << 10));
        let (at_small, at_large) = (small.as_ptr(), large.as_ptr());
        spare.keep(large);
        spare.keep(small);

        // Too large for what is there, and that is not thrown away for it.
        assert_eq!(spare.take(3 << 20).len(), 3 << 20);
        let (large, small) = (spare.take(1 << 20), spare.take(6 << 10));
        assert_eq!((large.as_ptr(), large.len()), (at_large, 1 << 20));
        assert_eq!((small.as_ptr(), small.len()), (at_small, 6 << 10));
        assert_eq!((spare.buffers.len(), spare.bytes), (0, 0));

        // A small texture does not take a buffer that a large one needs.
        spare.keep(large);
        let (small, large) = (spare.take(4 << 10), spare.take(1 << 20));
        assert_ne!(small.as_ptr(), at_large);
        assert_eq!(large.as_ptr(), at_large);
    }
}
