//! Single cache-line padding wrapper (`docs/architecture.md` §15).
//!
//! Avoids scattering literal `#[repr(align(64))]` attributes across crates and accounts for
//! 128-byte spatial prefetch / cache-line sizes on modern `x86_64` and `aarch64` cores.

use std::ops::{Deref, DerefMut};

/// Pads and aligns `T` to isolate hot cross-thread fields from false sharing.
#[cfg_attr(any(target_arch = "x86_64", target_arch = "aarch64"), repr(align(128)))]
#[cfg_attr(
    not(any(target_arch = "x86_64", target_arch = "aarch64")),
    repr(align(64))
)]
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Hash)]
pub struct CachePadded<T> {
    value: T,
}

impl<T> CachePadded<T> {
    /// Wraps `value` in a cache-line-aligned container.
    #[must_use]
    pub const fn new(value: T) -> Self {
        Self { value }
    }

    /// Consumes the wrapper and returns the inner value.
    #[must_use]
    pub fn into_inner(self) -> T {
        self.value
    }
}

impl<T> Deref for CachePadded<T> {
    type Target = T;

    fn deref(&self) -> &Self::Target {
        &self.value
    }
}

impl<T> DerefMut for CachePadded<T> {
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut self.value
    }
}

#[cfg(test)]
mod tests {
    use std::mem::{align_of, size_of};

    use super::CachePadded;

    #[test]
    fn cache_padded_aligns_and_forwards_deref() {
        let expected_align = if cfg!(any(target_arch = "x86_64", target_arch = "aarch64")) {
            128
        } else {
            64
        };
        assert_eq!(align_of::<CachePadded<u64>>(), expected_align);
        assert!(size_of::<CachePadded<u64>>() >= expected_align);

        let mut padded = CachePadded::new(41_u64);
        assert_eq!(*padded, 41);
        *padded += 1;
        assert_eq!(*padded, 42);
        assert_eq!(padded.into_inner(), 42);
    }
}
