//! Page-aligned zeroed physical guest DRAM backing (Layer 2 `unsafe` island).
//!
//! All byte accesses operate uniformly over `&[AtomicU8]` with [`Ordering::Relaxed`] (no
//! `&mut [u8]` aliasing and no mixed-size overlapping atomics), keeping concurrent access under
//! future `FastmemArena` (`1.3.1c`) free of Rust/LLVM data-race UB and Miri-clean.

use std::alloc::{Layout, alloc_zeroed, dealloc};
use std::fmt;
use std::ptr::NonNull;
use std::slice;
use std::sync::Arc;
#[cfg(test)]
use std::sync::atomic::AtomicUsize;
use std::sync::atomic::{AtomicU8, Ordering};

#[cfg(test)]
static TEST_DROPPED_ALLOCATIONS: AtomicUsize = AtomicUsize::new(0);

use viberden_hw_spec::{DramLayout, PlatformFacts};
use viberden_types::{ByteLen, GUEST_PAGE_SHIFT, GUEST_PAGE_SIZE, GuestPAddr, HostPageSize};

use crate::error::HostMemoryError;
use crate::fastmem::FastmemArena;
use crate::os_vm::SharedMemorySection;

enum BackingKind {
    /// Zeroed page-aligned heap allocation (`1.3.1a` / pure tests / `InterpA64`).
    HeapZeroed { ptr: NonNull<u8>, layout: Layout },
    /// OS shared-memory section aliased by a [`FastmemArena`] (`Wave 5B`).
    SharedSection {
        _section: Arc<SharedMemorySection>,
        ptr: NonNull<u8>,
        len: usize,
    },
}

/// Session-owned physical guest DRAM backing.
pub struct DeviceMemory {
    backing: BackingKind,
    len: ByteLen,
    align: usize,
}

// SAFETY: `DeviceMemory` exclusively owns its allocation; concurrent reads/writes/zeros operate
// uniformly through `&[AtomicU8]` with `Ordering::Relaxed` and never construct `&mut [u8]`.
unsafe impl Send for DeviceMemory {}
// SAFETY: Shared references only access backing bytes via `&[AtomicU8]` atomic loads/stores and
// `Drop` runs only after all threads have exited (`SessionLifecycle::Stopped`).
unsafe impl Sync for DeviceMemory {}

impl DeviceMemory {
    /// Allocates zeroed guest DRAM sized to `layout.total_bytes()`.
    pub fn from_dram_layout(
        layout: DramLayout,
        align: HostPageSize,
    ) -> Result<Self, HostMemoryError> {
        Self::new_aligned(layout.total_bytes(), align)
    }

    /// Allocates zeroed guest DRAM sized to `facts.default_dram_bytes()`.
    pub fn from_platform_default(
        facts: PlatformFacts,
        align: HostPageSize,
    ) -> Result<Self, HostMemoryError> {
        Self::new_aligned(facts.default_dram_bytes(), align)
    }

    /// Allocates `len` zeroed bytes aligned to `align` (must be non-zero and 4 KiB-multiple).
    pub fn new_aligned(len: ByteLen, align: HostPageSize) -> Result<Self, HostMemoryError> {
        if len.is_zero() || !len.get().is_multiple_of(GUEST_PAGE_SIZE) {
            return Err(HostMemoryError::InvalidDramSize { bytes: len });
        }
        let Ok(size) = usize::try_from(len.get()) else {
            return Err(HostMemoryError::InvalidDramSize { bytes: len });
        };
        let Ok(align_usize) = usize::try_from(align.get()) else {
            return Err(HostMemoryError::InvalidAlignment { align });
        };
        let Ok(layout) = Layout::from_size_align(size, align_usize) else {
            return Err(HostMemoryError::InvalidAlignment { align });
        };
        // SAFETY: `layout.size()` is non-zero and `layout` passed `Layout::from_size_align`.
        let raw = unsafe { alloc_zeroed(layout) };
        let Some(ptr) = NonNull::new(raw) else {
            return Err(HostMemoryError::AllocationFailed { bytes: len });
        };
        Ok(Self {
            backing: BackingKind::HeapZeroed { ptr, layout },
            len,
            align: align_usize,
        })
    }

    /// Allocates `len` zeroed bytes backed by an OS shared-memory section and pairs it with a
    /// [`FastmemArena`] in [`crate::FastmemBackingMode::SharedPhysicalBacking`] mode.
    ///
    /// Both `DeviceMemory` and `FastmemArena` retain `Arc<SharedMemorySection>`, so they can drop
    /// in any order with zero use-after-free.
    pub fn new_shared_with_fastmem(
        len: ByteLen,
        align: HostPageSize,
        address_space_bits: u32,
    ) -> Result<(Self, Arc<FastmemArena>), HostMemoryError> {
        if len.is_zero() || !len.get().is_multiple_of(GUEST_PAGE_SIZE) {
            return Err(HostMemoryError::InvalidDramSize { bytes: len });
        }
        let Ok(size) = usize::try_from(len.get()) else {
            return Err(HostMemoryError::InvalidDramSize { bytes: len });
        };
        let Ok(align_usize) = usize::try_from(align.get()) else {
            return Err(HostMemoryError::InvalidAlignment { align });
        };
        let section = Arc::new(
            SharedMemorySection::new(size)
                .map_err(|_| HostMemoryError::AllocationFailed { bytes: len })?,
        );
        let arena = Arc::new(
            FastmemArena::new_shared(Arc::clone(&section), address_space_bits)
                .map_err(|_| HostMemoryError::AllocationFailed { bytes: len })?,
        );
        let ptr = section.linear_ptr();
        let section_len = section.len();
        let device_mem = Self {
            backing: BackingKind::SharedSection {
                _section: section,
                ptr,
                len: section_len,
            },
            len,
            align: align_usize,
        };
        Ok((device_mem, arena))
    }

    #[cfg(test)]
    pub(crate) fn dropped_allocations_for_test() -> usize {
        TEST_DROPPED_ALLOCATIONS.load(Ordering::Relaxed)
    }

    /// Returns total physical guest DRAM capacity in bytes.
    #[must_use]
    pub const fn len(&self) -> ByteLen {
        self.len
    }

    /// Returns total number of 4 KiB guest pages in this DRAM backing.
    #[must_use]
    pub const fn total_guest_pages(&self) -> u64 {
        self.len.get() >> GUEST_PAGE_SHIFT
    }

    /// Returns the alignment in bytes of this backing allocation.
    #[must_use]
    pub const fn align(&self) -> usize {
        self.align
    }

    /// Validates `[paddr, paddr + len)` against 64-bit overflow and `self.len`.
    pub(crate) fn validate_physical_range(
        &self,
        paddr: GuestPAddr,
        len: ByteLen,
    ) -> Result<(usize, usize), HostMemoryError> {
        let Some(end_paddr) = paddr.checked_add(len) else {
            return Err(HostMemoryError::PhysicalRangeOverflow { paddr, len });
        };
        if end_paddr.get() > self.len.get() {
            return Err(HostMemoryError::PhysicalRangeOutOfBounds {
                paddr,
                len,
                dram_bytes: self.len,
            });
        }
        let Ok(start) = usize::try_from(paddr.get()) else {
            return Err(HostMemoryError::PhysicalRangeOutOfBounds {
                paddr,
                len,
                dram_bytes: self.len,
            });
        };
        let Ok(end) = usize::try_from(end_paddr.get()) else {
            return Err(HostMemoryError::PhysicalRangeOutOfBounds {
                paddr,
                len,
                dram_bytes: self.len,
            });
        };
        Ok((start, end))
    }

    fn atomic_slice(&self) -> &[AtomicU8] {
        match &self.backing {
            BackingKind::HeapZeroed { ptr, layout } => {
                // SAFETY: `ptr` points to a live, zero-initialized allocation of `layout.size()`
                // bytes valid for the lifetime of `self`; `AtomicU8` has alignment 1 and identical
                // layout to `u8`, and all accesses use `AtomicU8` uniformly (zero `&mut [u8]`).
                unsafe { slice::from_raw_parts(ptr.as_ptr().cast::<AtomicU8>(), layout.size()) }
            }
            BackingKind::SharedSection { ptr, len, .. } => {
                // SAFETY: `ptr` points to the live linear RW view owned by `_section` of `*len`
                // bytes valid for the lifetime of `self`; all accesses use `&[AtomicU8]` with
                // `Ordering::Relaxed` so concurrent fastmem accesses remain free of Rust data-race UB.
                unsafe { slice::from_raw_parts(ptr.as_ptr().cast::<AtomicU8>(), *len) }
            }
        }
    }

    /// Reads `dst.len()` bytes from physical RAM using relaxed byte atomics.
    pub(crate) fn read_physical(
        &self,
        paddr: GuestPAddr,
        dst: &mut [u8],
    ) -> Result<(), HostMemoryError> {
        let len = ByteLen::new(u64::try_from(dst.len()).map_err(|_| {
            HostMemoryError::PhysicalRangeOverflow {
                paddr,
                len: ByteLen::new(u64::MAX),
            }
        })?);
        let (start, end) = self.validate_physical_range(paddr, len)?;
        if let Some(src) = self.atomic_slice().get(start..end) {
            for (d, s) in dst.iter_mut().zip(src.iter()) {
                *d = s.load(Ordering::Relaxed);
            }
        }
        Ok(())
    }

    /// Writes `src` into physical RAM using relaxed byte atomics.
    pub(crate) fn write_physical(
        &self,
        paddr: GuestPAddr,
        src: &[u8],
    ) -> Result<(), HostMemoryError> {
        let len = ByteLen::new(u64::try_from(src.len()).map_err(|_| {
            HostMemoryError::PhysicalRangeOverflow {
                paddr,
                len: ByteLen::new(u64::MAX),
            }
        })?);
        let (start, end) = self.validate_physical_range(paddr, len)?;
        if let Some(dst) = self.atomic_slice().get(start..end) {
            for (d, &s) in dst.iter().zip(src.iter()) {
                d.store(s, Ordering::Relaxed);
            }
        }
        Ok(())
    }

    /// Zero-fills `len` bytes of physical RAM using relaxed byte atomics.
    pub(crate) fn zero_physical(
        &self,
        paddr: GuestPAddr,
        len: ByteLen,
    ) -> Result<(), HostMemoryError> {
        let (start, end) = self.validate_physical_range(paddr, len)?;
        if let Some(dst) = self.atomic_slice().get(start..end) {
            for d in dst {
                d.store(0, Ordering::Relaxed);
            }
        }
        Ok(())
    }
}

impl Drop for DeviceMemory {
    fn drop(&mut self) {
        match &self.backing {
            BackingKind::HeapZeroed { ptr, layout } => {
                // SAFETY: `ptr` was allocated with `alloc_zeroed(layout)` in `new_aligned` and
                // `DeviceMemory` is dropped only once after all concurrent accesses have drained.
                unsafe {
                    dealloc(ptr.as_ptr(), *layout);
                }
                #[cfg(test)]
                TEST_DROPPED_ALLOCATIONS.fetch_add(1, Ordering::Relaxed);
            }
            BackingKind::SharedSection { .. } => {
                // `_section: Arc<SharedMemorySection>` drops automatically; linear view and OS
                // handle are released when the last `Arc` (DeviceMemory or FastmemArena) drops.
                #[cfg(test)]
                TEST_DROPPED_ALLOCATIONS.fetch_add(1, Ordering::Relaxed);
            }
        }
    }
}

impl fmt::Debug for DeviceMemory {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("DeviceMemory")
            .field("len", &self.len)
            .field("align", &self.align)
            .finish_non_exhaustive()
    }
}
