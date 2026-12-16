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
            // SAFETY: `src` is a validated `start..end` subslice of `self.atomic_slice()` with
            // length `dst.len()`, and `dst` is a disjoint `&mut [u8]` slice of the same length.
            // Both pointers are valid, non-null, and non-overlapping for `dst.len()` bytes.
            unsafe {
                atomic_copy_from_backing(src.as_ptr(), dst.as_mut_ptr(), dst.len());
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
            // SAFETY: `dst` is a validated `start..end` subslice of `self.atomic_slice()` with
            // length `src.len()`, and `src` is a disjoint `&[u8]` slice of the same length. Both
            // pointers are valid, non-null, and non-overlapping for `src.len()` bytes, and no
            // `&mut [u8]` reference is created over `DeviceMemory` backing.
            unsafe {
                atomic_copy_to_backing(src.as_ptr(), dst.as_ptr(), src.len());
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
            // SAFETY: `dst` is a validated `start..end` subslice of `self.atomic_slice()` of
            // length `dst.len()`, so `dst.as_ptr()` is valid and non-null for `dst.len()` bytes
            // and no `&mut [u8]` reference is created over `DeviceMemory` backing.
            unsafe {
                atomic_zero_backing(dst.as_ptr(), dst.len());
            }
        }
        Ok(())
    }
}

/// Copies `len` bytes from `DeviceMemory` atomic backing `src` into `dst`.
///
/// # Safety
///
/// - `src` must be valid for reading `len` bytes from `DeviceMemory` backing (`start..end`
///   validated by `validate_physical_range`).
/// - `dst` must be valid for writing `len` bytes and uniquely owned by the caller.
/// - `src` and `dst` must be non-null and must not overlap.
/// - No `&mut [u8]` reference may exist over `DeviceMemory` backing.
unsafe fn atomic_copy_from_backing(src: *const AtomicU8, dst: *mut u8, len: usize) {
    #[cfg(all(target_arch = "x86_64", not(miri)))]
    if len >= 64 {
        let src_ptr = src.cast::<u8>();
        let dst_ptr = dst;
        let count = len;
        // SAFETY: `src_ptr` and `dst_ptr` are valid and non-null for `count` bytes (`start..end`
        // validated by `validate_physical_range`), `src_ptr` and `dst_ptr` do not overlap (`dst`
        // caller slice is disjoint from `DeviceMemory` backing), no `&mut [u8]` reference is
        // created over `DeviceMemory` backing, and `rep movsb` performs byte-level loads/stores
        // matching `Ordering::Relaxed` `AtomicU8` semantics.
        unsafe {
            core::arch::asm!(
                "rep movsb",
                inout("rsi") src_ptr => _,
                inout("rdi") dst_ptr => _,
                inout("rcx") count => _,
                options(nostack, preserves_flags),
            );
        }
        return;
    }

    // SAFETY: Caller guarantees `src` is valid for `len` `AtomicU8` reads and all accesses to
    // the backing use `AtomicU8` uniformly.
    let src_slice = unsafe { slice::from_raw_parts(src, len) };
    // SAFETY: Caller guarantees `dst` is valid for `len` `u8` writes and is uniquely borrowed.
    let dst_slice = unsafe { slice::from_raw_parts_mut(dst, len) };
    for (d, s) in dst_slice.iter_mut().zip(src_slice.iter()) {
        *d = s.load(Ordering::Relaxed);
    }
}

/// Copies `len` bytes from `src` into `DeviceMemory` atomic backing `dst`.
///
/// # Safety
///
/// - `src` must be valid for reading `len` bytes.
/// - `dst` must be valid for writing `len` bytes into `DeviceMemory` backing (`start..end`
///   validated by `validate_physical_range`).
/// - `src` and `dst` must be non-null and must not overlap.
/// - No `&mut [u8]` reference may exist over `DeviceMemory` backing.
unsafe fn atomic_copy_to_backing(src: *const u8, dst: *const AtomicU8, len: usize) {
    #[cfg(all(target_arch = "x86_64", not(miri)))]
    if len >= 64 {
        let src_ptr = src;
        let dst_ptr = dst.cast::<u8>().cast_mut();
        let count = len;
        // SAFETY: `src_ptr` and `dst_ptr` are valid and non-null for `count` bytes (`start..end`
        // validated by `validate_physical_range`), `src_ptr` and `dst_ptr` do not overlap (`src`
        // caller slice is disjoint from `DeviceMemory` backing), no `&mut [u8]` reference is
        // created over `DeviceMemory` backing, and `rep movsb` performs byte-level reads/writes
        // matching `Ordering::Relaxed` `AtomicU8` semantics.
        unsafe {
            core::arch::asm!(
                "rep movsb",
                inout("rsi") src_ptr => _,
                inout("rdi") dst_ptr => _,
                inout("rcx") count => _,
                options(nostack, preserves_flags),
            );
        }
        return;
    }

    // SAFETY: Caller guarantees `src` is valid for `len` `u8` reads.
    let src_slice = unsafe { slice::from_raw_parts(src, len) };
    // SAFETY: Caller guarantees `dst` is valid for `len` `AtomicU8` writes and all accesses to
    // the backing use `AtomicU8` uniformly (zero `&mut [u8]`).
    let dst_slice = unsafe { slice::from_raw_parts(dst, len) };
    for (d, &s) in dst_slice.iter().zip(src_slice.iter()) {
        d.store(s, Ordering::Relaxed);
    }
}

/// Zero-fills `len` bytes of `DeviceMemory` atomic backing `dst`.
///
/// # Safety
///
/// - `dst` must be valid and non-null for writing `len` bytes into `DeviceMemory` backing
///   (`start..end` validated by `validate_physical_range`).
/// - No `&mut [u8]` reference may exist over `DeviceMemory` backing.
unsafe fn atomic_zero_backing(dst: *const AtomicU8, len: usize) {
    #[cfg(all(target_arch = "x86_64", not(miri)))]
    if len >= 64 {
        let dst_ptr = dst.cast::<u8>().cast_mut();
        let count = len;
        // SAFETY: `dst_ptr` is valid and non-null for `count` bytes (`start..end` validated by
        // `validate_physical_range`), no `&mut [u8]` reference is created over `DeviceMemory`
        // backing, and `rep stosb` performs byte-level zero writes matching `Ordering::Relaxed`
        // `AtomicU8` semantics.
        unsafe {
            core::arch::asm!(
                "rep stosb",
                inout("rdi") dst_ptr => _,
                inout("rcx") count => _,
                in("al") 0u8,
                options(nostack, preserves_flags),
            );
        }
        return;
    }

    // SAFETY: Caller guarantees `dst` is valid for `len` `AtomicU8` writes and all accesses to
    // the backing use `AtomicU8` uniformly (zero `&mut [u8]`).
    let dst_slice = unsafe { slice::from_raw_parts(dst, len) };
    for d in dst_slice {
        d.store(0, Ordering::Relaxed);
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

#[cfg(test)]
mod tests {
    use super::*;

    fn test_device_memory(pages: u64) -> Result<DeviceMemory, HostMemoryError> {
        let dram_bytes_u64 =
            pages
                .checked_mul(GUEST_PAGE_SIZE)
                .ok_or(HostMemoryError::InvalidDramSize {
                    bytes: ByteLen::new(u64::MAX),
                })?;
        let align =
            HostPageSize::new(GUEST_PAGE_SIZE).ok_or(HostMemoryError::InvalidDramSize {
                bytes: ByteLen::new(0),
            })?;
        DeviceMemory::new_aligned(ByteLen::new(dram_bytes_u64), align)
    }

    #[test]
    fn physical_write_read_zero_boundary_lengths_and_guards() -> Result<(), HostMemoryError> {
        const GUARD_LEN: usize = 32;
        const GUARD_LEN_U64: u64 = 32;

        let mem = test_device_memory(32)?;
        assert_eq!(mem.len().get(), 131_072);

        let sentinel: u8 = 0xA5;
        let scratch_fill: u8 = 0x5A;
        let lengths: [usize; 9] = [0, 1, 63, 64, 65, 127, 128, 4096, 65539];
        let offsets: [u64; 3] = [32, 95, 4113];

        for &offset in &offsets {
            let before_addr_u64 =
                offset
                    .checked_sub(GUARD_LEN_U64)
                    .ok_or(HostMemoryError::PhysicalRangeOverflow {
                        paddr: GuestPAddr::new(offset),
                        len: ByteLen::new(GUARD_LEN_U64),
                    })?;
            let before_addr = GuestPAddr::new(before_addr_u64);
            let target_addr = GuestPAddr::new(offset);

            for &len in &lengths {
                let len_u64 =
                    u64::try_from(len).map_err(|_| HostMemoryError::PhysicalRangeOverflow {
                        paddr: target_addr,
                        len: ByteLen::new(u64::MAX),
                    })?;
                let after_addr_u64 =
                    offset
                        .checked_add(len_u64)
                        .ok_or(HostMemoryError::PhysicalRangeOverflow {
                            paddr: target_addr,
                            len: ByteLen::new(len_u64),
                        })?;
                let after_addr = GuestPAddr::new(after_addr_u64);

                let guard_init = vec![sentinel; GUARD_LEN];
                mem.write_physical(before_addr, &guard_init)?;
                mem.write_physical(after_addr, &guard_init)?;

                let mut pattern = Vec::with_capacity(len);
                for idx in 0..len {
                    let byte = u8::try_from(idx % 251).unwrap_or(0);
                    pattern.push(byte ^ 0x3C);
                }

                mem.write_physical(target_addr, &pattern)?;

                let mut read_back = vec![scratch_fill; len];
                mem.read_physical(target_addr, &mut read_back)?;
                assert_eq!(read_back, pattern);

                let mut before_guard = vec![0u8; GUARD_LEN];
                let mut after_guard = vec![0u8; GUARD_LEN];
                mem.read_physical(before_addr, &mut before_guard)?;
                mem.read_physical(after_addr, &mut after_guard)?;
                assert!(before_guard.iter().all(|&b| b == sentinel));
                assert!(after_guard.iter().all(|&b| b == sentinel));

                mem.zero_physical(target_addr, ByteLen::new(len_u64))?;

                let mut zero_back = vec![scratch_fill; len];
                mem.read_physical(target_addr, &mut zero_back)?;
                assert!(zero_back.iter().all(|&b| b == 0));

                mem.read_physical(before_addr, &mut before_guard)?;
                mem.read_physical(after_addr, &mut after_guard)?;
                assert!(before_guard.iter().all(|&b| b == sentinel));
                assert!(after_guard.iter().all(|&b| b == sentinel));
            }
        }
        Ok(())
    }

    #[test]
    fn physical_ops_preserve_bounds_validation() -> Result<(), HostMemoryError> {
        let mem = test_device_memory(2)?;
        let oob_addr = GuestPAddr::new(mem.len().get());
        let mut buf = [0u8; 64];

        assert!(matches!(
            mem.read_physical(oob_addr, &mut buf),
            Err(HostMemoryError::PhysicalRangeOutOfBounds { .. })
        ));
        assert!(matches!(
            mem.write_physical(oob_addr, &buf),
            Err(HostMemoryError::PhysicalRangeOutOfBounds { .. })
        ));
        assert!(matches!(
            mem.zero_physical(oob_addr, ByteLen::new(64)),
            Err(HostMemoryError::PhysicalRangeOutOfBounds { .. })
        ));
        Ok(())
    }
}
