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
use std::sync::atomic::{AtomicU8, AtomicU16, AtomicU32, AtomicU64, Ordering};

#[cfg(test)]
static TEST_DROPPED_ALLOCATIONS: AtomicUsize = AtomicUsize::new(0);

use viberden_hw_spec::{DramLayout, PlatformFacts};
use viberden_types::{ByteLen, GUEST_PAGE_SHIFT, GUEST_PAGE_SIZE, GuestPAddr, HostPageSize};

use crate::error::HostMemoryError;
use crate::fastmem::FastmemArena;
use crate::os_vm::{OsVmError, SharedMemorySection};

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
    /// One bit per 4 KiB `GUEST_PAGE_SIZE` page; 0 = known-zero (clean), 1 = possibly non-zero.
    dirty_pages: Box<[AtomicU64]>,
}

fn allocate_dirty_bitmap(size: usize) -> Box<[AtomicU64]> {
    let guest_page_usize = usize::try_from(GUEST_PAGE_SIZE).unwrap_or(4096);
    let total_pages = size.div_ceil(guest_page_usize);
    let word_count = total_pages.div_ceil(64);
    (0..word_count).map(|_| AtomicU64::new(0)).collect()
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
            dirty_pages: allocate_dirty_bitmap(size),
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
        Self::new_shared(len, align, |section| {
            FastmemArena::new_shared(section, address_space_bits)
        })
    }

    /// Same, for a host that runs the code of the guest itself: the addresses of the arena are
    /// those of the guest, from [`crate::NATIVE_GUEST_START`] to [`crate::NATIVE_GUEST_END`].
    #[cfg(any(target_os = "linux", target_os = "android"))]
    pub fn new_shared_for_native_code(
        len: ByteLen,
        align: HostPageSize,
    ) -> Result<(Self, Arc<FastmemArena>), HostMemoryError> {
        Self::new_shared(len, align, FastmemArena::new_shared_for_native_code)
    }

    fn new_shared(
        len: ByteLen,
        align: HostPageSize,
        new_arena: impl FnOnce(Arc<SharedMemorySection>) -> Result<FastmemArena, OsVmError>,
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
            new_arena(Arc::clone(&section))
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
            dirty_pages: allocate_dirty_bitmap(size),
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

    /// Reads like [`Self::read_physical`], but takes the pages that were never written for zeros
    /// without a look at them: the host gives such a page memory of its own when it is read.
    /// Returns whether any page was written.
    pub(crate) fn read_physical_written(
        &self,
        paddr: GuestPAddr,
        dst: &mut [u8],
    ) -> Result<bool, HostMemoryError> {
        let page_size = usize::try_from(GUEST_PAGE_SIZE).unwrap_or(4096);
        let (mut at, mut left, mut any) = (paddr, dst, false);
        while !left.is_empty() {
            let page = usize::try_from(at.get().wrapping_shr(GUEST_PAGE_SHIFT)).unwrap_or(usize::MAX);
            let inside = usize::try_from(at.get()).unwrap_or(0) & page_size.saturating_sub(1);
            let written = self.is_page_dirty_usize(page);
            // As many pages of the same kind as there are.
            let mut len = page_size.saturating_sub(inside);
            while len < left.len()
                && self.is_page_dirty_usize(
                    page.saturating_add(inside.saturating_add(len).wrapping_shr(GUEST_PAGE_SHIFT)),
                ) == written
            {
                len = len.saturating_add(page_size);
            }
            let (piece, rest) = left.split_at_mut(len.min(left.len()));
            if written {
                self.read_physical(at, piece)?;
                any = true;
            } else {
                piece.fill(0);
            }
            at = GuestPAddr::new((at.get()).saturating_add(u64::try_from(piece.len()).unwrap_or(0)));
            left = rest;
        }
        // Checks the bounds of what was not read.
        let _ = self.validate_physical_range(at, ByteLen::ZERO)?;
        Ok(any)
    }

    /// Returns `true` iff `[paddr, paddr + expected.len())` currently matches `expected` byte-for-byte.
    pub(crate) fn bytes_equal_physical(
        &self,
        paddr: GuestPAddr,
        expected: &[u8],
    ) -> Result<bool, HostMemoryError> {
        if expected.is_empty() {
            return Ok(true);
        }
        let len = ByteLen::new(u64::try_from(expected.len()).map_err(|_| {
            HostMemoryError::PhysicalRangeOverflow {
                paddr,
                len: ByteLen::new(u64::MAX),
            }
        })?);
        let (start, end) = self.validate_physical_range(paddr, len)?;
        let Some(src) = self.atomic_slice().get(start..end) else {
            return Ok(false);
        };
        // SAFETY: `src` is a validated `start..end` subslice of `self.atomic_slice()` with
        // length `expected.len()`, and `expected` is a live `&[u8]` slice of the same length.
        let eq =
            unsafe { atomic_bytes_equal_backing(src.as_ptr(), expected.as_ptr(), expected.len()) };
        Ok(eq)
    }

    /// Compares `[paddr, paddr + expected.len())` against `expected`.
    /// Returns `Ok(false)` without writing `dst` when all bytes match.
    /// When a difference is found, copies the equal prefix from `expected` and reads the
    /// remaining suffix from backing memory into `dst`, returning `Ok(true)`.
    pub(crate) fn read_physical_if_changed(
        &self,
        paddr: GuestPAddr,
        expected: &[u8],
        dst: &mut [u8],
    ) -> Result<bool, HostMemoryError> {
        let byte_len = expected.len();
        if byte_len != dst.len() {
            return Err(HostMemoryError::PhysicalRangeOverflow {
                paddr,
                len: ByteLen::new(u64::try_from(byte_len).unwrap_or(u64::MAX)),
            });
        }
        if byte_len == 0 {
            return Ok(false);
        }
        let len = ByteLen::new(u64::try_from(byte_len).map_err(|_| {
            HostMemoryError::PhysicalRangeOverflow {
                paddr,
                len: ByteLen::new(u64::MAX),
            }
        })?);
        let (start, end) = self.validate_physical_range(paddr, len)?;
        let Some(src) = self.atomic_slice().get(start..end) else {
            return Err(HostMemoryError::PhysicalRangeOverflow { paddr, len });
        };
        // SAFETY: `src` is a validated `start..end` subslice of `self.atomic_slice()` with
        // length `byte_len`, and `expected` is a live `&[u8]` slice of the same length.
        let diff_at =
            unsafe { atomic_first_diff_chunk_backing(src.as_ptr(), expected.as_ptr(), byte_len) };
        if diff_at >= byte_len {
            return Ok(false);
        }
        if diff_at > 0
            && let (Some(dst_prefix), Some(exp_prefix)) =
                (dst.get_mut(..diff_at), expected.get(..diff_at))
        {
            dst_prefix.copy_from_slice(exp_prefix);
        }
        let tail_len = byte_len.saturating_sub(diff_at);
        // SAFETY: `diff_at < byte_len`, the length of `src`.
        let from = unsafe { src.as_ptr().add(diff_at) };
        // SAFETY: `diff_at < byte_len`, the length of `dst`.
        let to = unsafe { dst.as_mut_ptr().add(diff_at) };
        // SAFETY: `src` and `dst` are validated and apart from each other, and `tail_len` bytes are
        // left of each after `diff_at`.
        unsafe { atomic_copy_from_backing(from, to, tail_len) };
        Ok(true)
    }

    /// Compares `[paddr, paddr + buf.len())` against `buf` in a single pass and copies only the
    /// suffix starting at the first differing byte back into `buf`.
    /// Returns `Ok(false)` without writing `buf` when every byte matches.
    pub(crate) fn read_physical_if_changed_in_place(
        &self,
        paddr: GuestPAddr,
        buf: &mut [u8],
    ) -> Result<bool, HostMemoryError> {
        let byte_len = buf.len();
        if byte_len == 0 {
            return Ok(false);
        }
        let len = ByteLen::new(u64::try_from(byte_len).map_err(|_| {
            HostMemoryError::PhysicalRangeOverflow {
                paddr,
                len: ByteLen::new(u64::MAX),
            }
        })?);
        let (start, end) = self.validate_physical_range(paddr, len)?;
        let Some(src) = self.atomic_slice().get(start..end) else {
            return Err(HostMemoryError::PhysicalRangeOverflow { paddr, len });
        };
        // SAFETY: `src` is a validated `start..end` subslice of `self.atomic_slice()` with
        // length `byte_len`, and `buf` is a live disjoint `&mut [u8]` slice of the same length.
        let diff_at =
            unsafe { atomic_first_diff_chunk_backing(src.as_ptr(), buf.as_ptr(), byte_len) };
        if diff_at >= byte_len {
            return Ok(false);
        }
        let tail_len = byte_len.saturating_sub(diff_at);
        // SAFETY: `diff_at < byte_len`, the length of `src` and `buf`.
        let from = unsafe { src.as_ptr().add(diff_at) };
        // SAFETY: `diff_at < byte_len`, the length of `buf`, and `src`/`buf` do not overlap.
        let to = unsafe { buf.as_mut_ptr().add(diff_at) };
        // SAFETY: `src` and `buf` are validated and disjoint with `tail_len` bytes left.
        unsafe { atomic_copy_from_backing(from, to, tail_len) };
        Ok(true)
    }

    /// Single-pass physical page diff directly against `shadow`: returns `Ok(None)` without
    /// modifying `shadow` or touching `scratch_tail` when every byte matches; otherwise snapshots
    /// only the differing suffix into `scratch_tail`, refines the minimal changed subrange,
    /// updates `shadow` in place, and returns `Ok(Some((first_off, changed_bytes)))`.
    pub(crate) fn diff_physical_into_shadow(
        &self,
        paddr: GuestPAddr,
        shadow: &mut [u8],
        scratch_tail: &mut [u8; 4096],
    ) -> Result<Option<(usize, Vec<u8>)>, HostMemoryError> {
        let byte_len = shadow.len();
        if byte_len == 0 {
            return Ok(None);
        }
        if byte_len > scratch_tail.len() {
            return Err(HostMemoryError::PhysicalRangeOverflow {
                paddr,
                len: ByteLen::new(u64::try_from(byte_len).unwrap_or(u64::MAX)),
            });
        }
        let len = ByteLen::new(u64::try_from(byte_len).unwrap_or(u64::MAX));
        let (start, end) = self.validate_physical_range(paddr, len)?;
        let Some(src) = self.atomic_slice().get(start..end) else {
            return Err(HostMemoryError::PhysicalRangeOverflow { paddr, len });
        };
        // SAFETY: `src` is a validated `start..end` subslice of `self.atomic_slice()` with
        // length `byte_len`, and `shadow` is a live disjoint slice of the same length.
        let diff_at =
            unsafe { atomic_first_diff_chunk_backing(src.as_ptr(), shadow.as_ptr(), byte_len) };
        if diff_at >= byte_len {
            return Ok(None);
        }
        let tail_len = byte_len.saturating_sub(diff_at);
        let Some(live_tail) = scratch_tail.get_mut(..tail_len) else {
            return Ok(None);
        };
        // SAFETY: `diff_at < byte_len`, `src` and `live_tail` are disjoint with `tail_len` bytes.
        let from = unsafe { src.as_ptr().add(diff_at) };
        // SAFETY: `from` and `live_tail` are valid, disjoint, and cover `tail_len` bytes.
        unsafe { atomic_copy_from_backing(from, live_tail.as_mut_ptr(), tail_len) };
        let Some(shadow_tail) = shadow.get_mut(diff_at..byte_len) else {
            return Ok(None);
        };
        const BLOCK: usize = 32;
        let first_rel = {
            let (old, new) = (
                shadow_tail.as_chunks::<BLOCK>().0,
                live_tail.as_chunks::<BLOCK>().0,
            );
            let equal = old.iter().zip(new).take_while(|(o, n)| o == n);
            let start_off = equal.count().saturating_mul(BLOCK);
            let mut rest = shadow_tail.iter().zip(live_tail.iter()).skip(start_off);
            let Some(pos) = rest.position(|(o, n)| o != n) else {
                return Ok(None);
            };
            start_off.saturating_add(pos)
        };
        let last_rel = {
            let (old, new) = (
                shadow_tail.as_rchunks::<BLOCK>().1,
                live_tail.as_rchunks::<BLOCK>().1,
            );
            let behind = old
                .iter()
                .rev()
                .zip(new.iter().rev())
                .take_while(|(o, n)| o == n)
                .count();
            let end_off = tail_len.saturating_sub(behind.saturating_mul(BLOCK));
            let mut rest = shadow_tail.iter().zip(live_tail.iter()).take(end_off);
            let Some(pos) = rest.rposition(|(o, n)| o != n) else {
                return Ok(None);
            };
            pos.saturating_add(1)
        };
        let Some(changed) = live_tail.get(first_rel..last_rel) else {
            return Ok(None);
        };
        let Some(dst_shadow) = shadow_tail.get_mut(first_rel..last_rel) else {
            return Ok(None);
        };
        dst_shadow.copy_from_slice(changed);
        Ok(Some((diff_at.saturating_add(first_rel), changed.to_vec())))
    }

    /// Prefetches the leading cache lines of guest DRAM at `paddr` and `shadow` into L1/L2 to
    /// hide memory latency when scanning scattered 4 KiB hot pages in a batch.
    #[inline]
    pub(crate) fn prefetch_physical_and_shadow(&self, paddr: GuestPAddr, shadow: &[u8]) {
        #[cfg(all(target_arch = "x86_64", not(miri)))]
        {
            let Ok(start) = usize::try_from(paddr.get()) else {
                return;
            };
            let backing = self.atomic_slice();
            if start.saturating_add(shadow.len()) <= backing.len() && !shadow.is_empty() {
                // SAFETY: `_mm_prefetch` is a non-faulting hint; `start + off < backing.len()`
                // and `off < shadow.len()` are bounds-checked above.
                unsafe {
                    let src_ptr = backing.as_ptr().add(start).cast::<i8>();
                    let sh_ptr = shadow.as_ptr().cast::<i8>();
                    core::arch::x86_64::_mm_prefetch(src_ptr, core::arch::x86_64::_MM_HINT_T0);
                    core::arch::x86_64::_mm_prefetch(sh_ptr, core::arch::x86_64::_MM_HINT_T0);
                    if shadow.len() > 64 {
                        core::arch::x86_64::_mm_prefetch(
                            src_ptr.add(64),
                            core::arch::x86_64::_MM_HINT_T0,
                        );
                        core::arch::x86_64::_mm_prefetch(
                            sh_ptr.add(64),
                            core::arch::x86_64::_MM_HINT_T0,
                        );
                    }
                    if shadow.len() > 128 {
                        core::arch::x86_64::_mm_prefetch(
                            src_ptr.add(128),
                            core::arch::x86_64::_MM_HINT_T0,
                        );
                        core::arch::x86_64::_mm_prefetch(
                            sh_ptr.add(128),
                            core::arch::x86_64::_MM_HINT_T0,
                        );
                    }
                    if shadow.len() > 192 {
                        core::arch::x86_64::_mm_prefetch(
                            src_ptr.add(192),
                            core::arch::x86_64::_MM_HINT_T0,
                        );
                        core::arch::x86_64::_mm_prefetch(
                            sh_ptr.add(192),
                            core::arch::x86_64::_MM_HINT_T0,
                        );
                    }
                }
            }
        }
        #[cfg(not(all(target_arch = "x86_64", not(miri))))]
        {
            let _ = (paddr, shadow);
        }
    }

    /// Zero-allocation variant of [`Self::diff_physical_into_shadow`]: narrows both ends with
    /// forward/reverse SIMD scans before copying into `scratch_tail`, updates `shadow` in place,
    /// and appends the minimal changed bytes directly into `out_data`, returning
    /// `Ok(Some((first_off, data_off, data_len)))`.
    pub(crate) fn diff_physical_into_shadow_packed(
        &self,
        paddr: GuestPAddr,
        shadow: &mut [u8],
        scratch_tail: &mut [u8; 4096],
        out_data: &mut Vec<u8>,
    ) -> Result<Option<(usize, u32, u32)>, HostMemoryError> {
        let byte_len = shadow.len();
        if byte_len == 0 {
            return Ok(None);
        }
        if byte_len > scratch_tail.len() {
            return Err(HostMemoryError::PhysicalRangeOverflow {
                paddr,
                len: ByteLen::new(u64::try_from(byte_len).unwrap_or(u64::MAX)),
            });
        }
        let len = ByteLen::new(u64::try_from(byte_len).unwrap_or(u64::MAX));
        let (start, end) = self.validate_physical_range(paddr, len)?;
        let Some(src) = self.atomic_slice().get(start..end) else {
            return Err(HostMemoryError::PhysicalRangeOverflow { paddr, len });
        };
        // SAFETY: `src` is a validated `start..end` subslice of `self.atomic_slice()` with
        // length `byte_len`, and `shadow` is a live disjoint slice of the same length.
        let diff_at =
            unsafe { atomic_first_diff_chunk_backing(src.as_ptr(), shadow.as_ptr(), byte_len) };
        if diff_at >= byte_len {
            return Ok(None);
        }
        // SAFETY: `diff_at < byte_len`, `src` and `shadow` are valid for `byte_len` bytes.
        let last_chunk_end = unsafe {
            atomic_last_diff_chunk_backing(src.as_ptr(), shadow.as_ptr(), diff_at, byte_len)
        };
        if last_chunk_end <= diff_at {
            return Ok(None);
        }
        let window_len = last_chunk_end.saturating_sub(diff_at);
        let Some(live_win) = scratch_tail.get_mut(..window_len) else {
            return Ok(None);
        };
        // SAFETY: `diff_at + window_len == last_chunk_end <= byte_len`, and `src`/`live_win` are
        // disjoint and valid for `window_len` bytes.
        let from = unsafe { src.as_ptr().add(diff_at) };
        // SAFETY: `from` and `live_win` are valid, disjoint, and cover `window_len` bytes.
        unsafe { atomic_copy_from_backing(from, live_win.as_mut_ptr(), window_len) };
        let Some(shadow_win) = shadow.get_mut(diff_at..last_chunk_end) else {
            return Ok(None);
        };
        const BLOCK: usize = 32;
        let first_rel = {
            let (old, new) = (
                shadow_win.as_chunks::<BLOCK>().0,
                live_win.as_chunks::<BLOCK>().0,
            );
            let equal = old.iter().zip(new).take_while(|(o, n)| o == n);
            let start_off = equal.count().saturating_mul(BLOCK);
            let mut rest = shadow_win.iter().zip(live_win.iter()).skip(start_off);
            let Some(pos) = rest.position(|(o, n)| o != n) else {
                return Ok(None);
            };
            start_off.saturating_add(pos)
        };
        let last_rel = {
            let (old, new) = (
                shadow_win.as_rchunks::<BLOCK>().1,
                live_win.as_rchunks::<BLOCK>().1,
            );
            let behind = old
                .iter()
                .rev()
                .zip(new.iter().rev())
                .take_while(|(o, n)| o == n)
                .count();
            let end_off = window_len.saturating_sub(behind.saturating_mul(BLOCK));
            let mut rest = shadow_win.iter().zip(live_win.iter()).take(end_off);
            let Some(pos) = rest.rposition(|(o, n)| o != n) else {
                return Ok(None);
            };
            pos.saturating_add(1)
        };
        let Some(changed) = live_win.get(first_rel..last_rel) else {
            return Ok(None);
        };
        let Some(dst_shadow) = shadow_win.get_mut(first_rel..last_rel) else {
            return Ok(None);
        };
        dst_shadow.copy_from_slice(changed);
        let Ok(data_off) = u32::try_from(out_data.len()) else {
            return Err(HostMemoryError::PhysicalRangeOverflow { paddr, len });
        };
        let Ok(data_len) = u32::try_from(changed.len()) else {
            return Err(HostMemoryError::PhysicalRangeOverflow { paddr, len });
        };
        if out_data.capacity() == 0 {
            out_data.reserve(changed.len().max(4096));
        }
        out_data.extend_from_slice(changed);
        Ok(Some((diff_at.saturating_add(first_rel), data_off, data_len)))
    }

    /// Batched variant of [`Self::diff_physical_into_shadow_packed`]: hoists the `atomic_slice`
    /// lookup, AVX2 dispatch, and `vzeroupper` boundary out of the per-page loop while prefetching
    /// two pages ahead directly from guest DRAM backing.
    pub(crate) fn diff_physical_into_shadow_packed_batch<T, FPeek, FGet, FSet>(
        &self,
        items: &mut [T],
        scratch_tail: &mut [u8; 4096],
        out_data: &mut Vec<u8>,
        mut peek_prefetch: FPeek,
        mut get_pending: FGet,
        mut set_outcome: FSet,
    ) where
        FPeek: FnMut(&T) -> Option<(GuestPAddr, &[u8])>,
        FGet: FnMut(&mut T) -> Option<(GuestPAddr, &mut [u8])>,
        FSet: FnMut(&mut T, Result<Option<(usize, u32, u32)>, HostMemoryError>),
    {
        if items.is_empty() {
            return;
        }
        #[cfg(all(target_arch = "x86_64", not(miri)))]
        if has_avx2() {
            // SAFETY: `has_avx2()` confirms CPU supports AVX2.
            unsafe {
                self.diff_physical_into_shadow_packed_batch_avx2(
                    items,
                    scratch_tail,
                    out_data,
                    peek_prefetch,
                    get_pending,
                    set_outcome,
                );
            }
            return;
        }
        for i in 0..items.len() {
            if let Some(next) = items.get(i.saturating_add(2))
                && let Some((pa, sh)) = peek_prefetch(next)
                && !sh.is_empty()
            {
                self.prefetch_physical_and_shadow(pa, sh);
            }
            let Some(item) = items.get_mut(i) else {
                break;
            };
            let Some((paddr, shadow)) = get_pending(item) else {
                continue;
            };
            let res = if shadow.is_empty() {
                Ok(None)
            } else {
                self.diff_physical_into_shadow_packed(paddr, shadow, scratch_tail, out_data)
            };
            set_outcome(item, res);
        }
    }

    /// AVX2-specialized inner batch loop for [`Self::diff_physical_into_shadow_packed_batch`].
    ///
    /// # Safety
    /// - Caller must verify `has_avx2()` before calling.
    #[cfg(all(target_arch = "x86_64", not(miri)))]
    #[target_feature(enable = "avx2")]
    unsafe fn diff_physical_into_shadow_packed_batch_avx2<T, FPeek, FGet, FSet>(
        &self,
        items: &mut [T],
        scratch_tail: &mut [u8; 4096],
        out_data: &mut Vec<u8>,
        mut peek_prefetch: FPeek,
        mut get_pending: FGet,
        mut set_outcome: FSet,
    ) where
        FPeek: FnMut(&T) -> Option<(GuestPAddr, &[u8])>,
        FGet: FnMut(&mut T) -> Option<(GuestPAddr, &mut [u8])>,
        FSet: FnMut(&mut T, Result<Option<(usize, u32, u32)>, HostMemoryError>),
    {
        let backing = self.atomic_slice();
        let backing_len = backing.len();
        let backing_ptr = backing.as_ptr();
        for i in 0..items.len() {
            if let Some(next) = items.get(i.saturating_add(2))
                && let Some((pa, sh)) = peek_prefetch(next)
                && !sh.is_empty()
                && let Ok(p_start) = usize::try_from(pa.get())
                && p_start.saturating_add(sh.len()) <= backing_len
            {
                // SAFETY: `_mm_prefetch` is non-faulting and `p_start + off < backing_len` /
                // `off < sh.len()` are bounds-checked above.
                unsafe {
                    let src_ptr = backing_ptr.add(p_start).cast::<i8>();
                    let sh_ptr = sh.as_ptr().cast::<i8>();
                    core::arch::x86_64::_mm_prefetch(src_ptr, core::arch::x86_64::_MM_HINT_T0);
                    core::arch::x86_64::_mm_prefetch(sh_ptr, core::arch::x86_64::_MM_HINT_T0);
                    if sh.len() > 64 {
                        core::arch::x86_64::_mm_prefetch(
                            src_ptr.add(64),
                            core::arch::x86_64::_MM_HINT_T0,
                        );
                        core::arch::x86_64::_mm_prefetch(
                            sh_ptr.add(64),
                            core::arch::x86_64::_MM_HINT_T0,
                        );
                    }
                    if sh.len() > 128 {
                        core::arch::x86_64::_mm_prefetch(
                            src_ptr.add(128),
                            core::arch::x86_64::_MM_HINT_T0,
                        );
                        core::arch::x86_64::_mm_prefetch(
                            sh_ptr.add(128),
                            core::arch::x86_64::_MM_HINT_T0,
                        );
                    }
                    if sh.len() > 192 {
                        core::arch::x86_64::_mm_prefetch(
                            src_ptr.add(192),
                            core::arch::x86_64::_MM_HINT_T0,
                        );
                        core::arch::x86_64::_mm_prefetch(
                            sh_ptr.add(192),
                            core::arch::x86_64::_MM_HINT_T0,
                        );
                    }
                }
            }
            let Some(item) = items.get_mut(i) else {
                break;
            };
            let Some((paddr, shadow)) = get_pending(item) else {
                continue;
            };
            let byte_len = shadow.len();
            if byte_len == 0 {
                set_outcome(item, Ok(None));
                continue;
            }
            let len = ByteLen::new(u64::try_from(byte_len).unwrap_or(u64::MAX));
            if byte_len > scratch_tail.len() {
                set_outcome(item, Err(HostMemoryError::PhysicalRangeOverflow { paddr, len }));
                continue;
            }
            let Ok(start) = usize::try_from(paddr.get()) else {
                set_outcome(item, Err(HostMemoryError::PhysicalRangeOverflow { paddr, len }));
                continue;
            };
            let Some(end) = start.checked_add(byte_len) else {
                set_outcome(item, Err(HostMemoryError::PhysicalRangeOverflow { paddr, len }));
                continue;
            };
            if end > backing_len {
                set_outcome(item, Err(HostMemoryError::PhysicalRangeOverflow { paddr, len }));
                continue;
            }
            // SAFETY: `start + byte_len == end <= backing_len` and `shadow` is a disjoint live slice
            // of length `byte_len`; CPU supports AVX2.
            let src_ptr = unsafe { backing_ptr.add(start) };
            let diff_at = if byte_len >= 32 {
                // SAFETY: Validated above; AVX2 enabled on this function.
                unsafe { atomic_first_diff_chunk_backing_avx2(src_ptr, shadow.as_ptr(), byte_len) }
            } else {
                // SAFETY: Validated above.
                unsafe { atomic_first_diff_chunk_backing(src_ptr, shadow.as_ptr(), byte_len) }
            };
            if diff_at >= byte_len {
                set_outcome(item, Ok(None));
                continue;
            }
            let last_chunk_end = if byte_len.saturating_sub(diff_at) >= 32 {
                // SAFETY: `diff_at < byte_len` and both pointers cover `byte_len` bytes; AVX2 enabled.
                unsafe {
                    atomic_last_diff_chunk_backing_avx2(
                        src_ptr,
                        shadow.as_ptr(),
                        diff_at,
                        byte_len,
                    )
                }
            } else {
                byte_len
            };
            if last_chunk_end <= diff_at {
                set_outcome(item, Ok(None));
                continue;
            }
            let window_len = last_chunk_end.saturating_sub(diff_at);
            let Some(live_win) = scratch_tail.get_mut(..window_len) else {
                set_outcome(item, Ok(None));
                continue;
            };
            // SAFETY: `diff_at + window_len == last_chunk_end <= byte_len`, `src_ptr` and `live_win`
            // are valid and disjoint; AVX2 enabled.
            unsafe {
                let from = src_ptr.add(diff_at);
                atomic_copy_from_backing_avx2(from, live_win.as_mut_ptr(), window_len);
            }
            let Some(shadow_win) = shadow.get_mut(diff_at..last_chunk_end) else {
                set_outcome(item, Ok(None));
                continue;
            };
            const BLOCK: usize = 32;
            let first_rel = {
                let (old, new) = (
                    shadow_win.as_chunks::<BLOCK>().0,
                    live_win.as_chunks::<BLOCK>().0,
                );
                let equal = old.iter().zip(new).take_while(|(o, n)| o == n);
                let start_off = equal.count().saturating_mul(BLOCK);
                let mut rest = shadow_win.iter().zip(live_win.iter()).skip(start_off);
                let Some(pos) = rest.position(|(o, n)| o != n) else {
                    set_outcome(item, Ok(None));
                    continue;
                };
                start_off.saturating_add(pos)
            };
            let last_rel = {
                let (old, new) = (
                    shadow_win.as_rchunks::<BLOCK>().1,
                    live_win.as_rchunks::<BLOCK>().1,
                );
                let behind = old
                    .iter()
                    .rev()
                    .zip(new.iter().rev())
                    .take_while(|(o, n)| o == n)
                    .count();
                let end_off = window_len.saturating_sub(behind.saturating_mul(BLOCK));
                let mut rest = shadow_win.iter().zip(live_win.iter()).take(end_off);
                let Some(pos) = rest.rposition(|(o, n)| o != n) else {
                    set_outcome(item, Ok(None));
                    continue;
                };
                pos.saturating_add(1)
            };
            let Some(changed) = live_win.get(first_rel..last_rel) else {
                set_outcome(item, Ok(None));
                continue;
            };
            let Some(dst_shadow) = shadow_win.get_mut(first_rel..last_rel) else {
                set_outcome(item, Ok(None));
                continue;
            };
            dst_shadow.copy_from_slice(changed);
            let Ok(data_off) = u32::try_from(out_data.len()) else {
                set_outcome(item, Err(HostMemoryError::PhysicalRangeOverflow { paddr, len }));
                continue;
            };
            let Ok(data_len) = u32::try_from(changed.len()) else {
                set_outcome(item, Err(HostMemoryError::PhysicalRangeOverflow { paddr, len }));
                continue;
            };
            if out_data.capacity() == 0 {
                out_data.reserve(changed.len().max(4096));
            }
            out_data.extend_from_slice(changed);
            set_outcome(
                item,
                Ok(Some((diff_at.saturating_add(first_rel), data_off, data_len))),
            );
        }
    }

    /// Whether anything was written to these pages since the kernel cleared them last.
    pub(crate) fn was_written(&self, paddr: GuestPAddr, len: ByteLen) -> bool {
        let first = paddr.get().wrapping_shr(GUEST_PAGE_SHIFT);
        let end = paddr.get().saturating_add(len.get());
        (first..end.div_ceil(GUEST_PAGE_SIZE))
            .any(|page| usize::try_from(page).is_ok_and(|page| self.is_page_dirty_usize(page)))
    }

    fn is_page_dirty_usize(&self, page: usize) -> bool {
        let word_idx = page.wrapping_shr(6);
        let bit_idx = u32::try_from(page & 63).unwrap_or(0);
        let Some(word) = self.dirty_pages.get(word_idx) else {
            return false;
        };
        (word.load(Ordering::Acquire) & 1_u64.wrapping_shl(bit_idx)) != 0
    }

    #[cfg(test)]
    pub(crate) fn is_page_dirty_for_test(&self, page: u64) -> bool {
        let Ok(page_usize) = usize::try_from(page) else {
            return false;
        };
        self.is_page_dirty_usize(page_usize)
    }

    /// Marks every 4 KiB guest page overlapping byte range `[start, end)` as dirty.
    fn mark_dirty_range(&self, start: usize, end: usize) {
        if start >= end {
            return;
        }
        let first_page = start.wrapping_shr(GUEST_PAGE_SHIFT);
        let last_page = end.saturating_sub(1).wrapping_shr(GUEST_PAGE_SHIFT);
        let first_word = first_page.wrapping_shr(6);
        let last_word = last_page.wrapping_shr(6);
        let first_bit = first_page & 63;
        let last_bit = last_page & 63;

        for word_idx in first_word..=last_word {
            let low_mask = if word_idx == first_word {
                u64::MAX.wrapping_shl(u32::try_from(first_bit).unwrap_or(0))
            } else {
                u64::MAX
            };
            let high_mask = if word_idx == last_word {
                u64::MAX.wrapping_shr(u32::try_from(63_usize.saturating_sub(last_bit)).unwrap_or(0))
            } else {
                u64::MAX
            };
            let mask = low_mask & high_mask;
            if let Some(word) = self.dirty_pages.get(word_idx) {
                word.fetch_or(mask, Ordering::Release);
            }
        }
    }

    /// Marks every 4 KiB guest page overlapping `[paddr, paddr + len)` as dirty.
    pub(crate) fn mark_physical_dirty(&self, paddr: GuestPAddr, len: ByteLen) {
        if len.is_zero() {
            return;
        }
        if let Ok((start, end)) = self.validate_physical_range(paddr, len) {
            self.mark_dirty_range(start, end);
        }
    }

    fn zero_backing_range(&self, start: usize, end: usize) {
        if let Some(dst) = self.atomic_slice().get(start..end) {
            // SAFETY: `dst` is a validated `start..end` subslice of `self.atomic_slice()` of
            // length `dst.len()`, so `dst.as_ptr()` is valid and non-null for `dst.len()` bytes
            // and no `&mut [u8]` reference is created over `DeviceMemory` backing.
            unsafe {
                atomic_zero_backing(dst.as_ptr(), dst.len());
            }
        }
    }

    fn zero_page_run(&self, start_page: usize, end_page: usize) {
        let start = start_page.wrapping_shl(GUEST_PAGE_SHIFT);
        let end = end_page.wrapping_shl(GUEST_PAGE_SHIFT);
        self.zero_backing_range(start, end);
    }

    fn zero_full_dirty_pages(&self, first_page: usize, end_page: usize) {
        let last_page = end_page.saturating_sub(1);
        let first_word = first_page.wrapping_shr(6);
        let last_word = last_page.wrapping_shr(6);
        let first_bit = first_page & 63;
        let last_bit = last_page & 63;

        let mut run_start_page: Option<usize> = None;
        let mut run_end_page: usize = 0;

        for word_idx in first_word..=last_word {
            let low_mask = if word_idx == first_word {
                u64::MAX.wrapping_shl(u32::try_from(first_bit).unwrap_or(0))
            } else {
                u64::MAX
            };
            let high_mask = if word_idx == last_word {
                u64::MAX.wrapping_shr(u32::try_from(63_usize.saturating_sub(last_bit)).unwrap_or(0))
            } else {
                u64::MAX
            };
            let range_mask = low_mask & high_mask;

            let Some(word) = self.dirty_pages.get(word_idx) else {
                continue;
            };
            let observed = word.load(Ordering::Acquire);
            if (observed & range_mask) == 0 {
                if let Some(rs) = run_start_page.take() {
                    self.zero_page_run(rs, run_end_page);
                }
                continue;
            }

            let prev = word.fetch_and(!range_mask, Ordering::AcqRel);
            let mut dirty_bits = prev & range_mask;
            if dirty_bits == 0 {
                if let Some(rs) = run_start_page.take() {
                    self.zero_page_run(rs, run_end_page);
                }
                continue;
            }

            while dirty_bits != 0 {
                let bit_start = usize::try_from(dirty_bits.trailing_zeros()).unwrap_or(0);
                let shifted = dirty_bits.wrapping_shr(u32::try_from(bit_start).unwrap_or(0));
                let run_len = usize::try_from(shifted.trailing_ones()).unwrap_or(0);
                let next_bit = bit_start.saturating_add(run_len);
                if next_bit >= 64 {
                    dirty_bits = 0;
                } else {
                    dirty_bits &= u64::MAX.wrapping_shl(u32::try_from(next_bit).unwrap_or(0));
                }

                let seg_start = word_idx.saturating_mul(64).saturating_add(bit_start);
                let seg_end = seg_start.saturating_add(run_len);
                match run_start_page {
                    Some(_rs) if run_end_page == seg_start => {
                        run_end_page = seg_end;
                    }
                    Some(rs) => {
                        self.zero_page_run(rs, run_end_page);
                        run_start_page = Some(seg_start);
                        run_end_page = seg_end;
                    }
                    None => {
                        run_start_page = Some(seg_start);
                        run_end_page = seg_end;
                    }
                }
            }
        }

        if let Some(rs) = run_start_page {
            self.zero_page_run(rs, run_end_page);
        }
    }

    /// Atomically loads a 4-byte-aligned little-endian `u32` from physical RAM (`SeqCst`).
    pub(crate) fn atomic_load_u32(&self, paddr: GuestPAddr) -> Result<u32, HostMemoryError> {
        if (paddr.get() & 3) != 0 {
            return Err(HostMemoryError::PhysicalRangeOverflow {
                paddr,
                len: ByteLen::new(4),
            });
        }
        let (start, _end) = self.validate_physical_range(paddr, ByteLen::new(4))?;
        let base = self.atomic_slice().as_ptr();
        // SAFETY: `self` owns a page-aligned (`>= 4096` bytes) live backing allocation of at least
        // `start + 4` bytes; `start` is 4-byte aligned, so `base.add(start)` is valid, non-null,
        // 4-byte aligned, and within bounds. `DeviceMemory` never creates `&mut` references over
        // its backing, and concurrent fastmem/host accesses operate atomically on the same RAM.
        let cell_ptr = unsafe { base.add(start) };
        #[expect(
            clippy::cast_ptr_alignment,
            reason = "the caller validates the alignment of the physical address, and the backing is page aligned"
        )]
        let typed = cell_ptr.cast::<u32>().cast_mut();
        // SAFETY: as above, `typed` is valid, aligned and never aliased by a `&mut` reference.
        let atomic = unsafe { AtomicU32::from_ptr(typed) };
        Ok(u32::from_le(atomic.load(Ordering::SeqCst)))
    }

    /// Atomically loads an 8-byte-aligned little-endian `u64` from physical RAM (`SeqCst`).
    pub(crate) fn atomic_load_u64(&self, paddr: GuestPAddr) -> Result<u64, HostMemoryError> {
        if (paddr.get() & 7) != 0 {
            return Err(HostMemoryError::PhysicalRangeOverflow {
                paddr,
                len: ByteLen::new(8),
            });
        }
        let (start, _end) = self.validate_physical_range(paddr, ByteLen::new(8))?;
        let base = self.atomic_slice().as_ptr();
        // SAFETY: `self` owns a page-aligned (`>= 4096` bytes) live backing allocation of at least
        // `start + 8` bytes; `start` is 8-byte aligned, so `base.add(start)` is valid, non-null,
        // 8-byte aligned, and within bounds. `DeviceMemory` never creates `&mut` references over
        // its backing, and concurrent fastmem/host accesses operate atomically on the same RAM.
        let cell_ptr = unsafe { base.add(start) };
        #[expect(
            clippy::cast_ptr_alignment,
            reason = "the caller validates the alignment of the physical address, and the backing is page aligned"
        )]
        let typed = cell_ptr.cast::<u64>().cast_mut();
        // SAFETY: as above, `typed` is valid, aligned and never aliased by a `&mut` reference.
        let atomic = unsafe { AtomicU64::from_ptr(typed) };
        Ok(u64::from_le(atomic.load(Ordering::SeqCst)))
    }

    /// Atomically compares and exchanges a 4-byte-aligned little-endian `u32` in physical RAM
    /// (`SeqCst`), marking the containing guest page dirty on success.
    pub(crate) fn atomic_compare_exchange_u32(
        &self,
        paddr: GuestPAddr,
        expected: u32,
        desired: u32,
    ) -> Result<Result<u32, u32>, HostMemoryError> {
        if (paddr.get() & 3) != 0 {
            return Err(HostMemoryError::PhysicalRangeOverflow {
                paddr,
                len: ByteLen::new(4),
            });
        }
        let (start, end) = self.validate_physical_range(paddr, ByteLen::new(4))?;
        let base = self.atomic_slice().as_ptr();
        // SAFETY: `self` owns a page-aligned (`>= 4096` bytes) live backing allocation of at least
        // `start + 4` bytes; `start` is 4-byte aligned, so `base.add(start)` is valid, non-null,
        // 4-byte aligned, and within bounds. `DeviceMemory` never creates `&mut` references over
        // its backing, so a hardware `AtomicU32::compare_exchange` (`lock cmpxchg`) synchronizes
        // coherently with concurrent fastmem guest CPU cores.
        let cell_ptr = unsafe { base.add(start) };
        #[expect(
            clippy::cast_ptr_alignment,
            reason = "the caller validates the alignment of the physical address, and the backing is page aligned"
        )]
        let typed = cell_ptr.cast::<u32>().cast_mut();
        // SAFETY: as above, `typed` is valid, aligned and never aliased by a `&mut` reference.
        let atomic = unsafe { AtomicU32::from_ptr(typed) };
        match atomic.compare_exchange(
            expected.to_le(),
            desired.to_le(),
            Ordering::SeqCst,
            Ordering::SeqCst,
        ) {
            Ok(prev) => {
                self.mark_dirty_range(start, end);
                Ok(Ok(u32::from_le(prev)))
            }
            Err(obs) => Ok(Err(u32::from_le(obs))),
        }
    }

    /// Atomically compares and exchanges a `1`, `2`, `4`, `8`, or `16`-byte value within an aligned
    /// block of 16 in physical RAM (`SeqCst`), marking the containing guest page dirty on success.
    ///
    /// Synchronizes coherently with concurrent fastmem guest CPU cores executing hardware
    /// `lock cmpxchg` / `lock cmpxchg16b` over the shared backing section.
    pub(crate) fn atomic_compare_exchange_bytes(
        &self,
        paddr: GuestPAddr,
        expected: &[u8],
        desired: &[u8],
    ) -> Result<bool, HostMemoryError> {
        let len_usize = desired.len();
        let len = u64::try_from(len_usize).unwrap_or(u64::MAX);
        if expected.len() != len_usize
            || !matches!(len_usize, 1 | 2 | 4 | 8 | 16)
            || (paddr.get() & 15).saturating_add(len) > 16
        {
            return Err(HostMemoryError::PhysicalRangeOverflow {
                paddr,
                len: ByteLen::new(len),
            });
        }
        let (start, end) = self.validate_physical_range(paddr, ByteLen::new(len))?;
        let base = self.atomic_slice().as_ptr();
        // SAFETY: `self` owns a page-aligned (`>= 4096` B) live backing allocation covering
        // `[start, end)`.
        let cell_ptr = unsafe { base.add(start) };
        let ok = match len_usize {
            2 | 4 | 8 if !paddr.get().is_multiple_of(len) => {
                // SAFETY: `[start, end)` is live backing, and within an aligned block of 16.
                unsafe { compare_exchange_unaligned(cell_ptr, expected, desired) }
            }
            1 => {
                let Some((&exp, &des)) = expected.first().zip(desired.first()) else {
                    return Ok(false);
                };
                // SAFETY: `cell_ptr` points to a valid live `AtomicU8` in `self.atomic_slice()`.
                let atomic = unsafe { &*cell_ptr };
                atomic
                    .compare_exchange(exp, des, Ordering::SeqCst, Ordering::SeqCst)
                    .is_ok()
            }
            2 => {
                let (Ok(exp_b), Ok(des_b)) =
                    (<[u8; 2]>::try_from(expected), <[u8; 2]>::try_from(desired))
                else {
                    return Ok(false);
                };
                #[expect(
                    clippy::cast_ptr_alignment,
                    reason = "the first arm took the addresses that are not aligned, and the backing is page aligned"
                )]
                let typed = cell_ptr.cast::<u16>().cast_mut();
                debug_assert!(typed.is_aligned());
                // SAFETY: `cell_ptr` is 2-byte aligned, as the first arm took the others, and valid
                // for 2 bytes; `DeviceMemory` never creates `&mut` references over its backing.
                let atomic = unsafe { AtomicU16::from_ptr(typed) };
                atomic
                    .compare_exchange(
                        u16::from_ne_bytes(exp_b),
                        u16::from_ne_bytes(des_b),
                        Ordering::SeqCst,
                        Ordering::SeqCst,
                    )
                    .is_ok()
            }
            4 => {
                let (Ok(exp_b), Ok(des_b)) =
                    (<[u8; 4]>::try_from(expected), <[u8; 4]>::try_from(desired))
                else {
                    return Ok(false);
                };
                #[expect(
                    clippy::cast_ptr_alignment,
                    reason = "the first arm took the addresses that are not aligned, and the backing is page aligned"
                )]
                let typed = cell_ptr.cast::<u32>().cast_mut();
                debug_assert!(typed.is_aligned());
                // SAFETY: `cell_ptr` is 4-byte aligned, as the first arm took the others, and valid
                // for 4 bytes; `DeviceMemory` never creates `&mut` references over its backing.
                let atomic = unsafe { AtomicU32::from_ptr(typed) };
                atomic
                    .compare_exchange(
                        u32::from_ne_bytes(exp_b),
                        u32::from_ne_bytes(des_b),
                        Ordering::SeqCst,
                        Ordering::SeqCst,
                    )
                    .is_ok()
            }
            8 => {
                let (Ok(exp_b), Ok(des_b)) =
                    (<[u8; 8]>::try_from(expected), <[u8; 8]>::try_from(desired))
                else {
                    return Ok(false);
                };
                #[expect(
                    clippy::cast_ptr_alignment,
                    reason = "the first arm took the addresses that are not aligned, and the backing is page aligned"
                )]
                let typed = cell_ptr.cast::<u64>().cast_mut();
                debug_assert!(typed.is_aligned());
                // SAFETY: `cell_ptr` is 8-byte aligned, as the first arm took the others, and valid
                // for 8 bytes; `DeviceMemory` never creates `&mut` references over its backing.
                let atomic = unsafe { AtomicU64::from_ptr(typed) };
                atomic
                    .compare_exchange(
                        u64::from_ne_bytes(exp_b),
                        u64::from_ne_bytes(des_b),
                        Ordering::SeqCst,
                        Ordering::SeqCst,
                    )
                    .is_ok()
            }
            16 => {
                let (Ok(exp_b), Ok(des_b)) = (
                    <[u8; 16]>::try_from(expected),
                    <[u8; 16]>::try_from(desired),
                ) else {
                    return Ok(false);
                };
                #[cfg(all(target_arch = "x86_64", target_feature = "cmpxchg16b"))]
                {
                    let exp_val = u128::from_ne_bytes(exp_b);
                    let des_val = u128::from_ne_bytes(des_b);
                    #[expect(
                        clippy::cast_ptr_alignment,
                        reason = "the address was checked against the access size above, and the backing is page aligned"
                    )]
                    let typed = cell_ptr.cast::<u128>().cast_mut();
                    // SAFETY: `typed` is 16-byte aligned and valid for 16 bytes inside
                    // `DeviceMemory`, and `cmpxchg16b` is enabled by target_feature.
                    let prev = unsafe {
                        std::arch::x86_64::cmpxchg16b(
                            typed,
                            exp_val,
                            des_val,
                            Ordering::SeqCst,
                            Ordering::SeqCst,
                        )
                    };
                    prev == exp_val
                }
                #[cfg(all(target_arch = "aarch64", not(miri)))]
                // SAFETY: `cell_ptr` is aligned to 16 and valid for 16 bytes of the backing.
                unsafe {
                    crate::copy_aarch64::compare_exchange_16(cell_ptr, exp_b, des_b)
                }
                #[cfg(not(any(
                    all(target_arch = "x86_64", target_feature = "cmpxchg16b"),
                    all(target_arch = "aarch64", not(miri))
                )))]
                {
                    let mut cur = [0_u8; 16];
                    self.read_physical(paddr, &mut cur)?;
                    if cur == exp_b {
                        self.write_physical(paddr, &des_b)?;
                        true
                    } else {
                        false
                    }
                }
            }
            _ => false,
        };
        if ok {
            self.mark_dirty_range(start, end);
        }
        Ok(ok)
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
        if start < end {
            self.mark_dirty_range(start, end);
        }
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

    /// Zero-fills `len` bytes of physical RAM using relaxed byte atomics, skipping clean pages.
    pub(crate) fn zero_physical(
        &self,
        paddr: GuestPAddr,
        len: ByteLen,
    ) -> Result<(), HostMemoryError> {
        let (start, end) = self.validate_physical_range(paddr, len)?;
        if start >= end {
            return Ok(());
        }

        let page_size = usize::try_from(GUEST_PAGE_SIZE).unwrap_or(4096);
        let page_mask = page_size.saturating_sub(1);
        let first_full_page = if (start & page_mask) == 0 {
            start.wrapping_shr(GUEST_PAGE_SHIFT)
        } else {
            start.wrapping_shr(GUEST_PAGE_SHIFT).saturating_add(1)
        };
        let end_full_page = end.wrapping_shr(GUEST_PAGE_SHIFT);

        if first_full_page > end_full_page {
            let page = start.wrapping_shr(GUEST_PAGE_SHIFT);
            if self.is_page_dirty_usize(page) {
                self.zero_backing_range(start, end);
            }
            return Ok(());
        }

        let head_end = first_full_page.saturating_mul(page_size);
        if start < head_end {
            let head_page = start.wrapping_shr(GUEST_PAGE_SHIFT);
            if self.is_page_dirty_usize(head_page) {
                self.zero_backing_range(start, head_end);
            }
        }

        if first_full_page < end_full_page {
            self.zero_full_dirty_pages(first_full_page, end_full_page);
        }

        let tail_start = end_full_page.saturating_mul(page_size);
        if tail_start < end {
            let tail_page = end_full_page;
            if self.is_page_dirty_usize(tail_page) {
                self.zero_backing_range(tail_start, end);
            }
        }

        Ok(())
    }
}

#[cfg(all(target_arch = "x86_64", not(miri)))]
#[inline]
fn has_avx2() -> bool {
    #[cfg(target_feature = "avx2")]
    {
        true
    }
    #[cfg(not(target_feature = "avx2"))]
    {
        static CACHED: AtomicU8 = AtomicU8::new(0);
        match CACHED.load(Ordering::Relaxed) {
            1 => true,
            2 => false,
            _ => {
                let avail = std::arch::is_x86_feature_detected!("avx2");
                CACHED.store(if avail { 1 } else { 2 }, Ordering::Relaxed);
                avail
            }
        }
    }
}

#[cfg(all(target_arch = "x86_64", not(miri)))]
#[target_feature(enable = "avx2")]
unsafe fn atomic_bytes_equal_backing_avx2(
    src: *const AtomicU8,
    exp: *const u8,
    len: usize,
) -> bool {
    let src_ptr = src.cast::<u8>();
    let exp_ptr = exp;
    let count = len;
    let mut eq: u64 = 1;
    // SAFETY: Caller guarantees `src_ptr` and `exp_ptr` are valid, non-null for `count` bytes and
    // CPU supports AVX2; x86-64 AVX2/SSE2/GPR loads perform relaxed byte-atomic loads without
    // constructing `&[u8]` over `DeviceMemory` backing.
    unsafe {
        core::arch::asm!(
            "21:",
            "cmp {cnt}, 128",
            "jb 2f",
            "vmovdqu {y0}, ymmword ptr [{src}]",
            "vmovdqu {y1}, ymmword ptr [{exp}]",
            "vpcmpeqb {y0}, {y0}, {y1}",
            "vmovdqu {y1}, ymmword ptr [{src} + 32]",
            "vmovdqu {y2}, ymmword ptr [{exp} + 32]",
            "vpcmpeqb {y1}, {y1}, {y2}",
            "vpand {y0}, {y0}, {y1}",
            "vmovdqu {y1}, ymmword ptr [{src} + 64]",
            "vmovdqu {y2}, ymmword ptr [{exp} + 64]",
            "vpcmpeqb {y1}, {y1}, {y2}",
            "vpand {y0}, {y0}, {y1}",
            "vmovdqu {y1}, ymmword ptr [{src} + 96]",
            "vmovdqu {y2}, ymmword ptr [{exp} + 96]",
            "vpcmpeqb {y1}, {y1}, {y2}",
            "vpand {y0}, {y0}, {y1}",
            "vpmovmskb {a:e}, {y0}",
            "cmp {a:e}, -1",
            "jne 8f",
            "add {src}, 128",
            "add {exp}, 128",
            "sub {cnt}, 128",
            "jmp 21b",
            "2:",
            "cmp {cnt}, 32",
            "jb 3f",
            "vmovdqu {y0}, ymmword ptr [{src}]",
            "vmovdqu {y1}, ymmword ptr [{exp}]",
            "vpcmpeqb {y0}, {y0}, {y1}",
            "vpmovmskb {a:e}, {y0}",
            "cmp {a:e}, -1",
            "jne 8f",
            "add {src}, 32",
            "add {exp}, 32",
            "sub {cnt}, 32",
            "jmp 2b",
            "3:",
            "cmp {cnt}, 16",
            "jb 4f",
            "vmovdqu {y0:x}, xmmword ptr [{src}]",
            "vmovdqu {y1:x}, xmmword ptr [{exp}]",
            "vpcmpeqb {y0:x}, {y0:x}, {y1:x}",
            "vpmovmskb {a:e}, {y0:x}",
            "cmp {a:e}, 0xffff",
            "jne 8f",
            "add {src}, 16",
            "add {exp}, 16",
            "sub {cnt}, 16",
            "jmp 3b",
            "4:",
            "test {cnt}, 8",
            "jz 5f",
            "mov {a}, qword ptr [{src}]",
            "cmp {a}, qword ptr [{exp}]",
            "jne 8f",
            "add {src}, 8",
            "add {exp}, 8",
            "5:",
            "test {cnt}, 4",
            "jz 6f",
            "mov {a:e}, dword ptr [{src}]",
            "cmp {a:e}, dword ptr [{exp}]",
            "jne 8f",
            "add {src}, 4",
            "add {exp}, 4",
            "6:",
            "and {cnt}, 3",
            "jz 9f",
            "7:",
            "mov {a:l}, byte ptr [{src}]",
            "cmp {a:l}, byte ptr [{exp}]",
            "jne 8f",
            "inc {src}",
            "inc {exp}",
            "dec {cnt}",
            "jnz 7b",
            "jmp 9f",
            "8:",
            "xor {eq:e}, {eq:e}",
            "9:",
            src = inout(reg) src_ptr => _,
            exp = inout(reg) exp_ptr => _,
            cnt = inout(reg) count => _,
            eq = inout(reg) eq,
            a = out(reg) _,
            y0 = out(ymm_reg) _,
            y1 = out(ymm_reg) _,
            y2 = out(ymm_reg) _,
            options(nostack, readonly),
        );
    }
    eq != 0
}

/// Compares `len` bytes from relaxed-atomic `DeviceMemory` backing against `exp` without
/// copying into an intermediate buffer or creating `&[u8]`/`&mut [u8]` over the backing.
///
/// # Safety
///
/// - `src` must be valid for reading `len` `AtomicU8` bytes (`start..end` validated by
///   `validate_physical_range`).
/// - `exp` must be valid for reading `len` bytes.
unsafe fn atomic_bytes_equal_backing(src: *const AtomicU8, exp: *const u8, len: usize) -> bool {
    #[cfg(all(target_arch = "x86_64", not(miri)))]
    {
        if len >= 32 && has_avx2() {
            // SAFETY: Caller guarantees valid ranges; `has_avx2()` confirms AVX2 support.
            return unsafe { atomic_bytes_equal_backing_avx2(src, exp, len) };
        }
        let src_ptr = src.cast::<u8>();
        let exp_ptr = exp;
        let count = len;
        let mut eq: u64 = 1;
        // SAFETY: `src_ptr` and `exp_ptr` are valid, non-null for `count` bytes (`start..end`
        // validated by `validate_physical_range`); x86-64 SSE2/GPR loads perform relaxed
        // byte-atomic loads without constructing `&[u8]` over `DeviceMemory` backing.
        unsafe {
            core::arch::asm!(
                "2:",
                "cmp {cnt}, 64",
                "jb 3f",
                "movdqu {v0}, [{src}]",
                "movdqu {v1}, [{exp}]",
                "pcmpeqb {v0}, {v1}",
                "movdqu {v1}, [{src} + 16]",
                "movdqu {v2}, [{exp} + 16]",
                "pcmpeqb {v1}, {v2}",
                "pand {v0}, {v1}",
                "movdqu {v1}, [{src} + 32]",
                "movdqu {v2}, [{exp} + 32]",
                "pcmpeqb {v1}, {v2}",
                "pand {v0}, {v1}",
                "movdqu {v1}, [{src} + 48]",
                "movdqu {v2}, [{exp} + 48]",
                "pcmpeqb {v1}, {v2}",
                "pand {v0}, {v1}",
                "pmovmskb {a:e}, {v0}",
                "cmp {a:e}, 0xffff",
                "jne 8f",
                "add {src}, 64",
                "add {exp}, 64",
                "sub {cnt}, 64",
                "jmp 2b",
                "3:",
                "cmp {cnt}, 16",
                "jb 4f",
                "movdqu {v0}, [{src}]",
                "movdqu {v1}, [{exp}]",
                "pcmpeqb {v0}, {v1}",
                "pmovmskb {a:e}, {v0}",
                "cmp {a:e}, 0xffff",
                "jne 8f",
                "add {src}, 16",
                "add {exp}, 16",
                "sub {cnt}, 16",
                "jmp 3b",
                "4:",
                "test {cnt}, 8",
                "jz 5f",
                "mov {a}, qword ptr [{src}]",
                "cmp {a}, qword ptr [{exp}]",
                "jne 8f",
                "add {src}, 8",
                "add {exp}, 8",
                "5:",
                "test {cnt}, 4",
                "jz 6f",
                "mov {a:e}, dword ptr [{src}]",
                "cmp {a:e}, dword ptr [{exp}]",
                "jne 8f",
                "add {src}, 4",
                "add {exp}, 4",
                "6:",
                "and {cnt}, 3",
                "jz 9f",
                "7:",
                "mov {a:l}, byte ptr [{src}]",
                "cmp {a:l}, byte ptr [{exp}]",
                "jne 8f",
                "inc {src}",
                "inc {exp}",
                "dec {cnt}",
                "jnz 7b",
                "jmp 9f",
                "8:",
                "xor {eq:e}, {eq:e}",
                "9:",
                src = inout(reg) src_ptr => _,
                exp = inout(reg) exp_ptr => _,
                cnt = inout(reg) count => _,
                eq = inout(reg) eq,
                a = out(reg) _,
                v0 = out(xmm_reg) _,
                v1 = out(xmm_reg) _,
                v2 = out(xmm_reg) _,
                options(nostack, readonly),
            );
        }
        eq != 0
    }

    #[cfg(not(all(target_arch = "x86_64", not(miri))))]
    {
        // SAFETY: Caller guarantees `src` is valid for `len` `AtomicU8` reads.
        let src_slice = unsafe { slice::from_raw_parts(src, len) };
        // SAFETY: Caller guarantees `exp` is valid for `len` `u8` reads.
        let exp_slice = unsafe { slice::from_raw_parts(exp, len) };
        src_slice
            .iter()
            .zip(exp_slice.iter())
            .all(|(s, &e)| s.load(Ordering::Relaxed) == e)
    }
}

/// Returns the byte offset of the first differing 64B/16B/8B/4B/1B chunk between relaxed-atomic
/// `DeviceMemory` backing `src` and `exp`, or `len` when every byte matches.
///
/// # Safety
///
/// - `src` must be valid for reading `len` `AtomicU8` bytes (`start..end` validated by
///   `validate_physical_range`).
/// - `exp` must be valid for reading `len` bytes.
#[cfg(all(target_arch = "x86_64", not(miri)))]
#[target_feature(enable = "avx2")]
unsafe fn atomic_first_diff_chunk_backing_avx2(
    src: *const AtomicU8,
    exp: *const u8,
    len: usize,
) -> usize {
    let src_ptr = src.cast::<u8>();
    let exp_ptr = exp;
    let mut rem = len;
    // SAFETY: Caller guarantees `src_ptr` and `exp_ptr` are valid, non-null for `rem` bytes and
    // CPU supports AVX2; x86-64 AVX2/SSE2/GPR loads perform relaxed byte-atomic loads without
    // constructing `&[u8]` over `DeviceMemory` backing.
    unsafe {
        core::arch::asm!(
            "21:",
            "cmp {cnt}, 128",
            "jb 2f",
            "vmovdqu {y0}, ymmword ptr [{src}]",
            "vmovdqu {y1}, ymmword ptr [{exp}]",
            "vpcmpeqb {y0}, {y0}, {y1}",
            "vmovdqu {y1}, ymmword ptr [{src} + 32]",
            "vmovdqu {y2}, ymmword ptr [{exp} + 32]",
            "vpcmpeqb {y1}, {y1}, {y2}",
            "vpand {y0}, {y0}, {y1}",
            "vmovdqu {y1}, ymmword ptr [{src} + 64]",
            "vmovdqu {y2}, ymmword ptr [{exp} + 64]",
            "vpcmpeqb {y1}, {y1}, {y2}",
            "vpand {y0}, {y0}, {y1}",
            "vmovdqu {y1}, ymmword ptr [{src} + 96]",
            "vmovdqu {y2}, ymmword ptr [{exp} + 96]",
            "vpcmpeqb {y1}, {y1}, {y2}",
            "vpand {y0}, {y0}, {y1}",
            "vpmovmskb {a:e}, {y0}",
            "cmp {a:e}, -1",
            "jne 8f",
            "add {src}, 128",
            "add {exp}, 128",
            "sub {cnt}, 128",
            "jmp 21b",
            "2:",
            "cmp {cnt}, 32",
            "jb 3f",
            "vmovdqu {y0}, ymmword ptr [{src}]",
            "vmovdqu {y1}, ymmword ptr [{exp}]",
            "vpcmpeqb {y0}, {y0}, {y1}",
            "vpmovmskb {a:e}, {y0}",
            "cmp {a:e}, -1",
            "jne 8f",
            "add {src}, 32",
            "add {exp}, 32",
            "sub {cnt}, 32",
            "jmp 2b",
            "3:",
            "cmp {cnt}, 16",
            "jb 4f",
            "vmovdqu {y0:x}, xmmword ptr [{src}]",
            "vmovdqu {y1:x}, xmmword ptr [{exp}]",
            "vpcmpeqb {y0:x}, {y0:x}, {y1:x}",
            "vpmovmskb {a:e}, {y0:x}",
            "cmp {a:e}, 0xffff",
            "jne 8f",
            "add {src}, 16",
            "add {exp}, 16",
            "sub {cnt}, 16",
            "jmp 3b",
            "4:",
            "test {cnt}, 8",
            "jz 5f",
            "mov {a}, qword ptr [{src}]",
            "cmp {a}, qword ptr [{exp}]",
            "jne 8f",
            "add {src}, 8",
            "add {exp}, 8",
            "sub {cnt}, 8",
            "5:",
            "test {cnt}, 4",
            "jz 6f",
            "mov {a:e}, dword ptr [{src}]",
            "cmp {a:e}, dword ptr [{exp}]",
            "jne 8f",
            "add {src}, 4",
            "add {exp}, 4",
            "sub {cnt}, 4",
            "6:",
            "test {cnt}, {cnt}",
            "jz 8f",
            "7:",
            "mov {a:l}, byte ptr [{src}]",
            "cmp {a:l}, byte ptr [{exp}]",
            "jne 8f",
            "inc {src}",
            "inc {exp}",
            "dec {cnt}",
            "jnz 7b",
            "8:",
            src = inout(reg) src_ptr => _,
            exp = inout(reg) exp_ptr => _,
            cnt = inout(reg) rem,
            a = out(reg) _,
            y0 = out(ymm_reg) _,
            y1 = out(ymm_reg) _,
            y2 = out(ymm_reg) _,
            options(nostack, readonly),
        );
    }
    len.saturating_sub(rem)
}

unsafe fn atomic_first_diff_chunk_backing(
    src: *const AtomicU8,
    exp: *const u8,
    len: usize,
) -> usize {
    #[cfg(all(target_arch = "x86_64", not(miri)))]
    {
        if len >= 32 && has_avx2() {
            // SAFETY: Caller guarantees valid ranges; `has_avx2()` confirms AVX2 support.
            return unsafe { atomic_first_diff_chunk_backing_avx2(src, exp, len) };
        }
        let src_ptr = src.cast::<u8>();
        let exp_ptr = exp;
        let mut rem = len;
        // SAFETY: `src_ptr` and `exp_ptr` are valid, non-null for `rem` bytes (`start..end`
        // validated by `validate_physical_range`); x86-64 SSE2/GPR loads perform relaxed
        // byte-atomic loads without constructing `&[u8]` over `DeviceMemory` backing.
        unsafe {
            core::arch::asm!(
                "2:",
                "cmp {cnt}, 64",
                "jb 3f",
                "movdqu {v0}, [{src}]",
                "movdqu {v1}, [{exp}]",
                "pcmpeqb {v0}, {v1}",
                "movdqu {v1}, [{src} + 16]",
                "movdqu {v2}, [{exp} + 16]",
                "pcmpeqb {v1}, {v2}",
                "pand {v0}, {v1}",
                "movdqu {v1}, [{src} + 32]",
                "movdqu {v2}, [{exp} + 32]",
                "pcmpeqb {v1}, {v2}",
                "pand {v0}, {v1}",
                "movdqu {v1}, [{src} + 48]",
                "movdqu {v2}, [{exp} + 48]",
                "pcmpeqb {v1}, {v2}",
                "pand {v0}, {v1}",
                "pmovmskb {a:e}, {v0}",
                "cmp {a:e}, 0xffff",
                "jne 8f",
                "add {src}, 64",
                "add {exp}, 64",
                "sub {cnt}, 64",
                "jmp 2b",
                "3:",
                "cmp {cnt}, 16",
                "jb 4f",
                "movdqu {v0}, [{src}]",
                "movdqu {v1}, [{exp}]",
                "pcmpeqb {v0}, {v1}",
                "pmovmskb {a:e}, {v0}",
                "cmp {a:e}, 0xffff",
                "jne 8f",
                "add {src}, 16",
                "add {exp}, 16",
                "sub {cnt}, 16",
                "jmp 3b",
                "4:",
                "test {cnt}, 8",
                "jz 5f",
                "mov {a}, qword ptr [{src}]",
                "cmp {a}, qword ptr [{exp}]",
                "jne 8f",
                "add {src}, 8",
                "add {exp}, 8",
                "sub {cnt}, 8",
                "5:",
                "test {cnt}, 4",
                "jz 6f",
                "mov {a:e}, dword ptr [{src}]",
                "cmp {a:e}, dword ptr [{exp}]",
                "jne 8f",
                "add {src}, 4",
                "add {exp}, 4",
                "sub {cnt}, 4",
                "6:",
                "test {cnt}, {cnt}",
                "jz 8f",
                "7:",
                "mov {a:l}, byte ptr [{src}]",
                "cmp {a:l}, byte ptr [{exp}]",
                "jne 8f",
                "inc {src}",
                "inc {exp}",
                "dec {cnt}",
                "jnz 7b",
                "8:",
                src = inout(reg) src_ptr => _,
                exp = inout(reg) exp_ptr => _,
                cnt = inout(reg) rem,
                a = out(reg) _,
                v0 = out(xmm_reg) _,
                v1 = out(xmm_reg) _,
                v2 = out(xmm_reg) _,
                options(nostack, readonly),
            );
        }
        len.saturating_sub(rem)
    }

    #[cfg(not(all(target_arch = "x86_64", not(miri))))]
    {
        // SAFETY: Caller guarantees `src` is valid for `len` `AtomicU8` reads.
        let src_slice = unsafe { slice::from_raw_parts(src, len) };
        // SAFETY: Caller guarantees `exp` is valid for `len` `u8` reads.
        let exp_slice = unsafe { slice::from_raw_parts(exp, len) };
        src_slice
            .iter()
            .zip(exp_slice.iter())
            .position(|(s, &e)| s.load(Ordering::Relaxed) != e)
            .unwrap_or(len)
    }
}

/// Compares and exchanges 2, 4 or 8 bytes wherever they are, in one step for all cores and for the
/// generated code: the atomic types of Rust are for aligned addresses only.
///
/// # Safety
///
/// `cell` must be valid for as many bytes as `desired` has, all of them within an aligned block of
/// 16, and no `&mut` reference may exist over them. `expected` must have as many bytes.
unsafe fn compare_exchange_unaligned(
    cell: *const AtomicU8,
    expected: &[u8],
    desired: &[u8],
) -> bool {
    #[cfg(all(target_arch = "x86_64", not(miri)))]
    {
        let word = |bytes: &[u8]| {
            (bytes.iter().rev()).fold(0_u64, |word, &byte| word << 8 | u64::from(byte))
        };
        let (old, new) = (word(expected), word(desired));
        let equal: u8;
        macro_rules! lock_cmpxchg {
            ($pointer:literal, $form:literal) => {
                // SAFETY: the caller promises valid bytes; within an aligned block of 16 they are in
                // one cache line, where `lock` works without alignment.
                unsafe {
                    core::arch::asm!(
                        concat!("lock cmpxchg ", $pointer, " ptr [{cell}], {new", $form, "}"),
                        "sete {equal}",
                        cell = in(reg) cell,
                        new = in(reg) new,
                        equal = lateout(reg_byte) equal,
                        inout("rax") old => _,
                        options(nostack),
                    );
                }
            };
        }
        match desired.len() {
            2 => lock_cmpxchg!("word", ":x"),
            4 => lock_cmpxchg!("dword", ":e"),
            _ => lock_cmpxchg!("qword", ""),
        }
        equal != 0
    }
    #[cfg(not(all(target_arch = "x86_64", not(miri))))]
    {
        /// Without generated code only these exchanges have to be in step with each other.
        static ONE_AT_A_TIME: std::sync::Mutex<()> = std::sync::Mutex::new(());
        let _one = (ONE_AT_A_TIME.lock()).unwrap_or_else(std::sync::PoisonError::into_inner);
        // SAFETY: the caller promises valid bytes.
        let cells = unsafe { slice::from_raw_parts(cell, desired.len()) };
        let equal = (cells.iter().zip(expected)).all(|(c, &e)| c.load(Ordering::SeqCst) == e);
        if equal {
            for (cell, &byte) in cells.iter().zip(desired) {
                cell.store(byte, Ordering::SeqCst);
            }
        }
        equal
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
/// Scans backward from `len` down to `start` and returns a chunk-aligned upper bound `end` in
/// `start..=len` such that every byte in `end..len` matched between `src` and `exp`.
///
/// # Safety
///
/// - `start <= len`.
/// - `src` must be valid for reading `len` `AtomicU8` bytes (`start..end` validated by
///   `validate_physical_range`).
/// - `exp` must be valid for reading `len` bytes.
#[cfg(all(target_arch = "x86_64", not(miri)))]
#[target_feature(enable = "avx2")]
unsafe fn atomic_last_diff_chunk_backing_avx2(
    src: *const AtomicU8,
    exp: *const u8,
    start: usize,
    len: usize,
) -> usize {
    // SAFETY: `start <= len`; `src` and `exp` are valid for `len` bytes and CPU supports AVX2.
    // Every reverse load checks `cnt >= 128` or `cnt >= 32` before indexing `[ptr - 128..ptr]`.
    let mut rem = len.saturating_sub(start);
    unsafe {
        let src_end = src.cast::<u8>().add(len);
        let exp_end = exp.add(len);
        core::arch::asm!(
            "21:",
            "cmp {cnt}, 128",
            "jb 2f",
            "vmovdqu {y0}, ymmword ptr [{src} - 32]",
            "vmovdqu {y1}, ymmword ptr [{exp} - 32]",
            "vpcmpeqb {y0}, {y0}, {y1}",
            "vmovdqu {y1}, ymmword ptr [{src} - 64]",
            "vmovdqu {y2}, ymmword ptr [{exp} - 64]",
            "vpcmpeqb {y1}, {y1}, {y2}",
            "vpand {y0}, {y0}, {y1}",
            "vmovdqu {y1}, ymmword ptr [{src} - 96]",
            "vmovdqu {y2}, ymmword ptr [{exp} - 96]",
            "vpcmpeqb {y1}, {y1}, {y2}",
            "vpand {y0}, {y0}, {y1}",
            "vmovdqu {y1}, ymmword ptr [{src} - 128]",
            "vmovdqu {y2}, ymmword ptr [{exp} - 128]",
            "vpcmpeqb {y1}, {y1}, {y2}",
            "vpand {y0}, {y0}, {y1}",
            "vpmovmskb {a:e}, {y0}",
            "cmp {a:e}, -1",
            "jne 2f",
            "sub {src}, 128",
            "sub {exp}, 128",
            "sub {cnt}, 128",
            "jmp 21b",
            "2:",
            "cmp {cnt}, 32",
            "jb 8f",
            "vmovdqu {y0}, ymmword ptr [{src} - 32]",
            "vmovdqu {y1}, ymmword ptr [{exp} - 32]",
            "vpcmpeqb {y0}, {y0}, {y1}",
            "vpmovmskb {a:e}, {y0}",
            "cmp {a:e}, -1",
            "jne 8f",
            "sub {src}, 32",
            "sub {exp}, 32",
            "sub {cnt}, 32",
            "jmp 2b",
            "8:",
            src = inout(reg) src_end => _,
            exp = inout(reg) exp_end => _,
            cnt = inout(reg) rem,
            a = out(reg) _,
            y0 = out(ymm_reg) _,
            y1 = out(ymm_reg) _,
            y2 = out(ymm_reg) _,
            options(nostack, readonly),
        );
    }
    start.saturating_add(rem)
}

unsafe fn atomic_last_diff_chunk_backing(
    src: *const AtomicU8,
    exp: *const u8,
    start: usize,
    len: usize,
) -> usize {
    #[cfg(all(target_arch = "x86_64", not(miri)))]
    {
        if len.saturating_sub(start) >= 32 && has_avx2() {
            // SAFETY: Caller guarantees `start <= len` and valid ranges; `has_avx2()` confirms AVX2.
            return unsafe { atomic_last_diff_chunk_backing_avx2(src, exp, start, len) };
        }
        len
    }

    #[cfg(not(all(target_arch = "x86_64", not(miri))))]
    {
        let _ = (src, exp, start);
        len
    }
}

#[cfg(all(target_arch = "x86_64", not(miri)))]
#[target_feature(enable = "avx2")]
unsafe fn atomic_copy_from_backing_avx2(src: *const AtomicU8, dst: *mut u8, len: usize) {
    let src_ptr = src.cast::<u8>();
    let dst_ptr = dst;
    let count = len;
    // SAFETY: Caller guarantees `src_ptr` and `dst_ptr` are valid, non-null, and non-overlapping
    // for `count` bytes and CPU supports AVX2; each byte is copied once without `&mut [u8]`.
    unsafe {
        core::arch::asm!(
            "21:",
            "cmp {cnt}, 128",
            "jb 2f",
            "vmovdqu {v}, ymmword ptr [{src}]",
            "vmovdqu {v1}, ymmword ptr [{src} + 32]",
            "vmovdqu {v2}, ymmword ptr [{src} + 64]",
            "vmovdqu {v3}, ymmword ptr [{src} + 96]",
            "vmovdqu ymmword ptr [{dst}], {v}",
            "vmovdqu ymmword ptr [{dst} + 32], {v1}",
            "vmovdqu ymmword ptr [{dst} + 64], {v2}",
            "vmovdqu ymmword ptr [{dst} + 96], {v3}",
            "add {src}, 128",
            "add {dst}, 128",
            "sub {cnt}, 128",
            "jmp 21b",
            "2:",
            "cmp {cnt}, 32",
            "jb 3f",
            "vmovdqu {v}, ymmword ptr [{src}]",
            "vmovdqu ymmword ptr [{dst}], {v}",
            "add {src}, 32",
            "add {dst}, 32",
            "sub {cnt}, 32",
            "jmp 2b",
            "3:",
            "cmp {cnt}, 16",
            "jb 4f",
            "vmovdqu {v:x}, xmmword ptr [{src}]",
            "vmovdqu xmmword ptr [{dst}], {v:x}",
            "add {src}, 16",
            "add {dst}, 16",
            "sub {cnt}, 16",
            "jmp 3b",
            "4:",
            "test {cnt}, 8",
            "jz 5f",
            "mov {q}, qword ptr [{src}]",
            "mov qword ptr [{dst}], {q}",
            "add {src}, 8",
            "add {dst}, 8",
            "5:",
            "test {cnt}, 4",
            "jz 6f",
            "mov {q:e}, dword ptr [{src}]",
            "mov dword ptr [{dst}], {q:e}",
            "add {src}, 4",
            "add {dst}, 4",
            "6:",
            "and {cnt}, 3",
            "jz 8f",
            "7:",
            "mov {q:l}, byte ptr [{src}]",
            "mov byte ptr [{dst}], {q:l}",
            "inc {src}",
            "inc {dst}",
            "dec {cnt}",
            "jnz 7b",
            "8:",
            src = inout(reg) src_ptr => _,
            dst = inout(reg) dst_ptr => _,
            cnt = inout(reg) count => _,
            v = out(ymm_reg) _,
            v1 = out(ymm_reg) _,
            v2 = out(ymm_reg) _,
            v3 = out(ymm_reg) _,
            q = out(reg) _,
            options(nostack),
        );
    }
}

#[cfg(all(target_arch = "x86_64", not(miri)))]
#[target_feature(enable = "avx2")]
unsafe fn atomic_copy_to_backing_avx2(src: *const u8, dst: *const AtomicU8, len: usize) {
    let src_ptr = src;
    let dst_ptr = dst.cast::<u8>().cast_mut();
    let count = len;
    // SAFETY: Caller guarantees `src_ptr` and `dst_ptr` are valid, non-null, and non-overlapping
    // for `count` bytes and CPU supports AVX2; each byte is copied once without `&mut [u8]`.
    unsafe {
        core::arch::asm!(
            "21:",
            "cmp {cnt}, 128",
            "jb 2f",
            "vmovdqu {v}, ymmword ptr [{src}]",
            "vmovdqu {v1}, ymmword ptr [{src} + 32]",
            "vmovdqu {v2}, ymmword ptr [{src} + 64]",
            "vmovdqu {v3}, ymmword ptr [{src} + 96]",
            "vmovdqu ymmword ptr [{dst}], {v}",
            "vmovdqu ymmword ptr [{dst} + 32], {v1}",
            "vmovdqu ymmword ptr [{dst} + 64], {v2}",
            "vmovdqu ymmword ptr [{dst} + 96], {v3}",
            "add {src}, 128",
            "add {dst}, 128",
            "sub {cnt}, 128",
            "jmp 21b",
            "2:",
            "cmp {cnt}, 32",
            "jb 3f",
            "vmovdqu {v}, ymmword ptr [{src}]",
            "vmovdqu ymmword ptr [{dst}], {v}",
            "add {src}, 32",
            "add {dst}, 32",
            "sub {cnt}, 32",
            "jmp 2b",
            "3:",
            "cmp {cnt}, 16",
            "jb 4f",
            "vmovdqu {v:x}, xmmword ptr [{src}]",
            "vmovdqu xmmword ptr [{dst}], {v:x}",
            "add {src}, 16",
            "add {dst}, 16",
            "sub {cnt}, 16",
            "jmp 3b",
            "4:",
            "test {cnt}, 8",
            "jz 5f",
            "mov {q}, qword ptr [{src}]",
            "mov qword ptr [{dst}], {q}",
            "add {src}, 8",
            "add {dst}, 8",
            "5:",
            "test {cnt}, 4",
            "jz 6f",
            "mov {q:e}, dword ptr [{src}]",
            "mov dword ptr [{dst}], {q:e}",
            "add {src}, 4",
            "add {dst}, 4",
            "6:",
            "and {cnt}, 3",
            "jz 8f",
            "7:",
            "mov {q:l}, byte ptr [{src}]",
            "mov byte ptr [{dst}], {q:l}",
            "inc {src}",
            "inc {dst}",
            "dec {cnt}",
            "jnz 7b",
            "8:",
            src = inout(reg) src_ptr => _,
            dst = inout(reg) dst_ptr => _,
            cnt = inout(reg) count => _,
            v = out(ymm_reg) _,
            v1 = out(ymm_reg) _,
            v2 = out(ymm_reg) _,
            v3 = out(ymm_reg) _,
            q = out(reg) _,
            options(nostack),
        );
    }
}

unsafe fn atomic_copy_from_backing(src: *const AtomicU8, dst: *mut u8, len: usize) {
    #[cfg(all(target_arch = "x86_64", not(miri)))]
    if len == 2 {
        let src_ptr = src.cast::<u8>();
        let dst_ptr = dst;
        // SAFETY: `src_ptr` and `dst_ptr` are valid, non-null, non-overlapping for 2 bytes;
        // x86-64 `mov` performs relaxed byte-atomic load/store without creating `&mut [u8]`.
        unsafe {
            core::arch::asm!(
                "movzx {tmp:e}, word ptr [{src}]",
                "mov word ptr [{dst}], {tmp:x}",
                src = in(reg) src_ptr,
                dst = in(reg) dst_ptr,
                tmp = out(reg) _,
                options(nostack, preserves_flags),
            );
        }
        return;
    } else if len == 4 {
        let src_ptr = src.cast::<u8>();
        let dst_ptr = dst;
        // SAFETY: `src_ptr` and `dst_ptr` are valid, non-null, non-overlapping for 4 bytes;
        // x86-64 `mov` performs relaxed byte-atomic load/store without creating `&mut [u8]`.
        unsafe {
            core::arch::asm!(
                "mov {tmp:e}, dword ptr [{src}]",
                "mov dword ptr [{dst}], {tmp:e}",
                src = in(reg) src_ptr,
                dst = in(reg) dst_ptr,
                tmp = out(reg) _,
                options(nostack, preserves_flags),
            );
        }
        return;
    } else if len == 8 {
        let src_ptr = src.cast::<u8>();
        let dst_ptr = dst;
        // SAFETY: `src_ptr` and `dst_ptr` are valid, non-null, non-overlapping for 8 bytes;
        // x86-64 `mov` performs relaxed byte-atomic load/store without creating `&mut [u8]`.
        unsafe {
            core::arch::asm!(
                "mov {tmp}, qword ptr [{src}]",
                "mov qword ptr [{dst}], {tmp}",
                src = in(reg) src_ptr,
                dst = in(reg) dst_ptr,
                tmp = out(reg) _,
                options(nostack, preserves_flags),
            );
        }
        return;
    } else if len >= 16384 {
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
    } else if len >= 16 {
        if len >= 32 && has_avx2() {
            // SAFETY: Caller guarantees valid non-overlapping ranges; `has_avx2()` confirms AVX2.
            unsafe { atomic_copy_from_backing_avx2(src, dst, len) };
            return;
        }
        let src_ptr = src.cast::<u8>();
        let dst_ptr = dst;
        let count = len;
        // SAFETY: `src_ptr` and `dst_ptr` are valid, non-null, and non-overlapping for `count`
        // bytes (`start..end` validated by `validate_physical_range`); each byte is copied
        // exactly once via SSE2/GPR instructions without constructing `&mut [u8]` over backing.
        unsafe {
            core::arch::asm!(
                "2:",
                "cmp {cnt}, 64",
                "jb 3f",
                "movdqu {v}, [{src}]",
                "movdqu {v1}, [{src} + 16]",
                "movdqu {v2}, [{src} + 32]",
                "movdqu {v3}, [{src} + 48]",
                "movdqu [{dst}], {v}",
                "movdqu [{dst} + 16], {v1}",
                "movdqu [{dst} + 32], {v2}",
                "movdqu [{dst} + 48], {v3}",
                "add {src}, 64",
                "add {dst}, 64",
                "sub {cnt}, 64",
                "jmp 2b",
                "3:",
                "cmp {cnt}, 16",
                "jb 4f",
                "movdqu {v}, [{src}]",
                "movdqu [{dst}], {v}",
                "add {src}, 16",
                "add {dst}, 16",
                "sub {cnt}, 16",
                "jmp 3b",
                "4:",
                "test {cnt}, 8",
                "jz 5f",
                "mov {q}, qword ptr [{src}]",
                "mov qword ptr [{dst}], {q}",
                "add {src}, 8",
                "add {dst}, 8",
                "5:",
                "test {cnt}, 4",
                "jz 6f",
                "mov {q:e}, dword ptr [{src}]",
                "mov dword ptr [{dst}], {q:e}",
                "add {src}, 4",
                "add {dst}, 4",
                "6:",
                "and {cnt}, 3",
                "jz 8f",
                "7:",
                "mov {q:l}, byte ptr [{src}]",
                "mov byte ptr [{dst}], {q:l}",
                "inc {src}",
                "inc {dst}",
                "dec {cnt}",
                "jnz 7b",
                "8:",
                src = inout(reg) src_ptr => _,
                dst = inout(reg) dst_ptr => _,
                cnt = inout(reg) count => _,
                v = out(xmm_reg) _,
                v1 = out(xmm_reg) _,
                v2 = out(xmm_reg) _,
                v3 = out(xmm_reg) _,
                q = out(reg) _,
                options(nostack),
            );
        }
        return;
    }

    #[cfg(all(target_arch = "aarch64", not(miri)))]
    if len != 0 {
        // SAFETY: The caller promises the same.
        return unsafe { crate::copy_aarch64::read(src.cast(), dst, len) };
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
    if len == 2 {
        let src_ptr = src;
        let dst_ptr = dst.cast::<u8>().cast_mut();
        // SAFETY: `src_ptr` and `dst_ptr` are valid, non-null, non-overlapping for 2 bytes;
        // x86-64 `mov` performs relaxed byte-atomic load/store without creating `&mut [u8]`.
        unsafe {
            core::arch::asm!(
                "movzx {tmp:e}, word ptr [{src}]",
                "mov word ptr [{dst}], {tmp:x}",
                src = in(reg) src_ptr,
                dst = in(reg) dst_ptr,
                tmp = out(reg) _,
                options(nostack, preserves_flags),
            );
        }
        return;
    } else if len == 4 {
        let src_ptr = src;
        let dst_ptr = dst.cast::<u8>().cast_mut();
        // SAFETY: `src_ptr` and `dst_ptr` are valid, non-null, non-overlapping for 4 bytes;
        // x86-64 `mov` performs relaxed byte-atomic load/store without creating `&mut [u8]`.
        unsafe {
            core::arch::asm!(
                "mov {tmp:e}, dword ptr [{src}]",
                "mov dword ptr [{dst}], {tmp:e}",
                src = in(reg) src_ptr,
                dst = in(reg) dst_ptr,
                tmp = out(reg) _,
                options(nostack, preserves_flags),
            );
        }
        return;
    } else if len == 8 {
        let src_ptr = src;
        let dst_ptr = dst.cast::<u8>().cast_mut();
        // SAFETY: `src_ptr` and `dst_ptr` are valid, non-null, non-overlapping for 8 bytes;
        // x86-64 `mov` performs relaxed byte-atomic load/store without creating `&mut [u8]`.
        unsafe {
            core::arch::asm!(
                "mov {tmp}, qword ptr [{src}]",
                "mov qword ptr [{dst}], {tmp}",
                src = in(reg) src_ptr,
                dst = in(reg) dst_ptr,
                tmp = out(reg) _,
                options(nostack, preserves_flags),
            );
        }
        return;
    } else if len >= 16384 {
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
    } else if len >= 16 {
        if len >= 32 && has_avx2() {
            // SAFETY: Caller guarantees valid non-overlapping ranges; `has_avx2()` confirms AVX2.
            unsafe { atomic_copy_to_backing_avx2(src, dst, len) };
            return;
        }
        let src_ptr = src;
        let dst_ptr = dst.cast::<u8>().cast_mut();
        let count = len;
        // SAFETY: `src_ptr` and `dst_ptr` are valid, non-null, and non-overlapping for `count`
        // bytes (`start..end` validated by `validate_physical_range`); each byte is copied
        // exactly once via SSE2/GPR instructions without constructing `&mut [u8]` over backing.
        unsafe {
            core::arch::asm!(
                "2:",
                "cmp {cnt}, 64",
                "jb 3f",
                "movdqu {v}, [{src}]",
                "movdqu {v1}, [{src} + 16]",
                "movdqu {v2}, [{src} + 32]",
                "movdqu {v3}, [{src} + 48]",
                "movdqu [{dst}], {v}",
                "movdqu [{dst} + 16], {v1}",
                "movdqu [{dst} + 32], {v2}",
                "movdqu [{dst} + 48], {v3}",
                "add {src}, 64",
                "add {dst}, 64",
                "sub {cnt}, 64",
                "jmp 2b",
                "3:",
                "cmp {cnt}, 16",
                "jb 4f",
                "movdqu {v}, [{src}]",
                "movdqu [{dst}], {v}",
                "add {src}, 16",
                "add {dst}, 16",
                "sub {cnt}, 16",
                "jmp 3b",
                "4:",
                "test {cnt}, 8",
                "jz 5f",
                "mov {q}, qword ptr [{src}]",
                "mov qword ptr [{dst}], {q}",
                "add {src}, 8",
                "add {dst}, 8",
                "5:",
                "test {cnt}, 4",
                "jz 6f",
                "mov {q:e}, dword ptr [{src}]",
                "mov dword ptr [{dst}], {q:e}",
                "add {src}, 4",
                "add {dst}, 4",
                "6:",
                "and {cnt}, 3",
                "jz 8f",
                "7:",
                "mov {q:l}, byte ptr [{src}]",
                "mov byte ptr [{dst}], {q:l}",
                "inc {src}",
                "inc {dst}",
                "dec {cnt}",
                "jnz 7b",
                "8:",
                src = inout(reg) src_ptr => _,
                dst = inout(reg) dst_ptr => _,
                cnt = inout(reg) count => _,
                v = out(xmm_reg) _,
                v1 = out(xmm_reg) _,
                v2 = out(xmm_reg) _,
                v3 = out(xmm_reg) _,
                q = out(reg) _,
                options(nostack),
            );
        }
        return;
    }

    #[cfg(all(target_arch = "aarch64", not(miri)))]
    if len != 0 {
        // SAFETY: The caller promises the same. The bytes are cells, which may change.
        return unsafe { crate::copy_aarch64::write(src, dst.cast::<u8>().cast_mut(), len) };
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
        let align = HostPageSize::new(GUEST_PAGE_SIZE).ok_or(HostMemoryError::InvalidDramSize {
            bytes: ByteLen::new(0),
        })?;
        DeviceMemory::new_aligned(ByteLen::new(dram_bytes_u64), align)
    }

    /// Nothing but the exchange itself keeps the two in step, as with generated code.
    #[test]
    fn an_exchange_is_one_step_wherever_the_bytes_are() {
        const EACH: u32 = 30_000;
        let memory = test_device_memory(1).unwrap();
        for (offset, size) in [(1, 2), (4, 4), (5, 4), (8, 8), (7, 8)] {
            let at = GuestPAddr::new(64 + offset);
            memory.write_physical(at, &[0; 8]).unwrap();
            let count_up = || {
                for _ in 0..EACH {
                    loop {
                        let mut old = [0_u8; 8];
                        memory.read_physical(at, &mut old[..size]).unwrap();
                        let new = (u64::from_le_bytes(old) + 1).to_le_bytes();
                        let swapped =
                            memory.atomic_compare_exchange_bytes(at, &old[..size], &new[..size]);
                        if swapped.unwrap() {
                            break;
                        }
                    }
                }
            };
            std::thread::scope(|scope| {
                scope.spawn(count_up);
                scope.spawn(count_up);
            });
            let mut count = [0_u8; 8];
            memory.read_physical(at, &mut count).unwrap();
            let expected = u64::from(2 * EACH);
            assert_eq!(u64::from_le_bytes(count), expected, "{size} at {offset}");
        }
    }

    /// The guest expects it of every aligned access, whichever engine makes it.
    #[test]
    fn an_access_of_a_register_width_is_never_seen_in_halves() {
        const ROUNDS: u32 = 100_000;
        let memory = test_device_memory(1).unwrap();
        for size in [2, 4, 8] {
            let (zeros, ones) = ([0_u8; 8], [0xFF_u8; 8]);
            let at = GuestPAddr::new(64);
            let torn = std::thread::scope(|scope| {
                let writer = scope.spawn(|| {
                    for _ in 0..ROUNDS {
                        memory.write_physical(at, &ones[..size]).unwrap();
                        memory.write_physical(at, &zeros[..size]).unwrap();
                    }
                });
                let mut torn = 0_u32;
                while !writer.is_finished() {
                    let mut seen = [0_u8; 8];
                    memory.read_physical(at, &mut seen[..size]).unwrap();
                    torn +=
                        u32::from(seen[..size] != ones[..size] && seen[..size] != zeros[..size]);
                }
                torn
            });
            assert_eq!(torn, 0, "{size} bytes");
        }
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
            let before_addr_u64 = offset.checked_sub(GUARD_LEN_U64).ok_or(
                HostMemoryError::PhysicalRangeOverflow {
                    paddr: GuestPAddr::new(offset),
                    len: ByteLen::new(GUARD_LEN_U64),
                },
            )?;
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

    #[test]
    fn dirty_bitmap_fresh_zero_physical_leaves_pages_clean() -> Result<(), HostMemoryError> {
        let mem = test_device_memory(8)?;
        for page in 0..8 {
            assert!(!mem.is_page_dirty_for_test(page));
        }
        mem.zero_physical(GuestPAddr::new(0), mem.len())?;
        for page in 0..8 {
            assert!(!mem.is_page_dirty_for_test(page));
        }
        Ok(())
    }

    #[test]
    fn dirty_bitmap_write_physical_and_full_zero_physical_clears_bits()
    -> Result<(), HostMemoryError> {
        let mem = test_device_memory(6)?;
        let p2 = GuestPAddr::new(GUEST_PAGE_SIZE.saturating_mul(2));
        mem.write_physical(p2, &[0xAB; 64])?;
        assert!(!mem.is_page_dirty_for_test(0));
        assert!(!mem.is_page_dirty_for_test(1));
        assert!(mem.is_page_dirty_for_test(2));
        assert!(!mem.is_page_dirty_for_test(3));

        mem.zero_physical(GuestPAddr::new(0), mem.len())?;
        for page in 0..6 {
            assert!(!mem.is_page_dirty_for_test(page));
        }
        let mut read_back = vec![0xFF_u8; 64];
        mem.read_physical(p2, &mut read_back)?;
        assert!(read_back.iter().all(|&b| b == 0));
        Ok(())
    }

    #[test]
    fn dirty_bitmap_partial_subpage_zero_preserves_dirty_bit_until_full_zero()
    -> Result<(), HostMemoryError> {
        let mem = test_device_memory(2)?;
        let p0 = GuestPAddr::new(0);
        mem.write_physical(p0, &[0x11; 64])?;
        mem.write_physical(GuestPAddr::new(128), &[0x22; 64])?;
        assert!(mem.is_page_dirty_for_test(0));
        assert!(!mem.is_page_dirty_for_test(1));

        // Partial sub-page zero must zero [0..64) while preserving [128..192) and dirty bit.
        mem.zero_physical(p0, ByteLen::new(64))?;
        assert!(mem.is_page_dirty_for_test(0));

        let mut head = [0xFF_u8; 64];
        let mut tail = [0_u8; 64];
        mem.read_physical(p0, &mut head)?;
        mem.read_physical(GuestPAddr::new(128), &mut tail)?;
        assert!(head.iter().all(|&b| b == 0));
        assert!(tail.iter().all(|&b| b == 0x22));

        // Full-page zero must zero the rest and clear page 0's dirty bit.
        mem.zero_physical(p0, ByteLen::new(GUEST_PAGE_SIZE))?;
        assert!(!mem.is_page_dirty_for_test(0));
        mem.read_physical(GuestPAddr::new(128), &mut tail)?;
        assert!(tail.iter().all(|&b| b == 0));
        Ok(())
    }

    #[test]
    fn dirty_bitmap_multi_word_coalesced_zero_physical() -> Result<(), HostMemoryError> {
        let mem = test_device_memory(130)?;
        // Dirty pages across word 0 (62, 63), word 1 (64, 65, 100), and word 2 (128).
        for &page in &[62_u64, 63, 64, 65, 100, 128] {
            let addr = GuestPAddr::new(page.saturating_mul(GUEST_PAGE_SIZE));
            mem.write_physical(addr, &[0x7E; 16])?;
            assert!(mem.is_page_dirty_for_test(page));
        }

        // Zero pages 60..129 (spans words 0, 1, 2).
        let start = GuestPAddr::new(60_u64.saturating_mul(GUEST_PAGE_SIZE));
        let len = ByteLen::new(69_u64.saturating_mul(GUEST_PAGE_SIZE));
        mem.zero_physical(start, len)?;

        for &page in &[62_u64, 63, 64, 65, 100, 128] {
            assert!(!mem.is_page_dirty_for_test(page));
            let mut buf = [0xFF_u8; 16];
            mem.read_physical(
                GuestPAddr::new(page.saturating_mul(GUEST_PAGE_SIZE)),
                &mut buf,
            )?;
            assert!(buf.iter().all(|&b| b == 0));
        }
        Ok(())
    }

    #[test]
    fn bytes_equal_physical_detects_every_byte_position_and_length() -> Result<(), HostMemoryError>
    {
        let mem = test_device_memory(2)?;
        for &offset in &[0_u64, 1, 3, 7, 13, 64] {
            for &len in &[
                0_usize, 1, 2, 3, 4, 5, 7, 8, 9, 11, 12, 15, 16, 17, 31, 32, 63, 64, 65, 127, 128,
                300, 4096,
            ] {
                let mut data: Vec<u8> = (0..len)
                    .map(|i| {
                        u8::try_from((i.wrapping_mul(37).wrapping_add(11)) & 0xFF).unwrap_or(0)
                    })
                    .collect();
                let pa = GuestPAddr::new(offset);
                mem.write_physical(pa, &data)?;
                assert!(mem.bytes_equal_physical(pa, &data)?);
                if len > 0 {
                    // Exercise every 16-byte SIMD lane and tail boundary.
                    let probes = [
                        0,
                        15,
                        16,
                        31,
                        32,
                        47,
                        48,
                        63,
                        64,
                        len / 2,
                        len.saturating_sub(1),
                    ];
                    for &pos in &probes {
                        if pos >= len {
                            continue;
                        }
                        if let Some(b) = data.get_mut(pos) {
                            *b ^= 0x01;
                        }
                        assert!(!mem.bytes_equal_physical(pa, &data)?);
                        if let Some(b) = data.get_mut(pos) {
                            *b ^= 0x01;
                        }
                    }
                    assert!(mem.bytes_equal_physical(pa, &data)?);
                }
            }
        }
        Ok(())
    }

    #[test]
    fn read_physical_if_changed_copies_equal_prefix_and_tail_accurately()
    -> Result<(), HostMemoryError> {
        let mem = test_device_memory(2)?;
        for &offset in &[0_u64, 1, 7, 64] {
            for &len in &[0_usize, 1, 15, 16, 63, 64, 127, 128, 511, 512, 4096] {
                let expected: Vec<u8> = (0..len)
                    .map(|i| u8::try_from((i.wrapping_mul(31).wrapping_add(5)) & 0xFF).unwrap_or(0))
                    .collect();
                let pa = GuestPAddr::new(offset);
                mem.write_physical(pa, &expected)?;

                // Unchanged: must return false and leave `dst` untouched.
                let mut dst = vec![0xA5_u8; len];
                assert!(!mem.read_physical_if_changed(pa, &expected, &mut dst)?);
                assert!(dst.iter().all(|&b| b == 0xA5));

                if len > 0 {
                    for &pos in &[0, 15, 63, 64, len / 2, len.saturating_sub(1)] {
                        if pos >= len {
                            continue;
                        }
                        let mut live = expected.clone();
                        if let Some(b) = live.get_mut(pos) {
                            *b ^= 0x5A;
                        }
                        mem.write_physical(pa, &live)?;
                        dst.fill(0x55);
                        assert!(mem.read_physical_if_changed(pa, &expected, &mut dst)?);
                        assert_eq!(dst, live, "offset={offset} len={len} pos={pos}");
                    }
                }
            }
        }
        Ok(())
    }

    #[test]
    fn diff_physical_into_shadow_packed_batch_matches_single_page_behavior()
    -> Result<(), HostMemoryError> {
        let mem = test_device_memory(6)?;
        let mut live_pages: Vec<Vec<u8>> = (0..5_usize)
            .map(|p| {
                (0..4096_usize)
                    .map(|i| u8::try_from((i.wrapping_mul(17).wrapping_add(p * 13)) & 0xFF).unwrap_or(0))
                    .collect()
            })
            .collect();
        for (p, data) in live_pages.iter().enumerate() {
            mem.write_physical(GuestPAddr::new((p as u64) * 4096), data)?;
        }
        let mut shadows = live_pages.clone();
        // Page 0: unchanged.
        // Page 1: single byte mutated in the middle.
        live_pages[1][1337] ^= 0xFF;
        mem.write_physical(GuestPAddr::new(4096), &live_pages[1])?;
        // Page 2: marked non-pending (skipped before batch).
        live_pages[2][10] ^= 0xAA;
        mem.write_physical(GuestPAddr::new(2 * 4096), &live_pages[2])?;
        // Page 3: mutated at both first and last byte.
        live_pages[3][0] ^= 0x01;
        live_pages[3][4095] ^= 0x80;
        mem.write_physical(GuestPAddr::new(3 * 4096), &live_pages[3])?;
        // Page 4: small sub-32B slice changed.
        live_pages[4][5] ^= 0x3C;
        mem.write_physical(GuestPAddr::new(4 * 4096), &live_pages[4])?;

        struct Item<'a> {
            pa: GuestPAddr,
            shadow: &'a mut [u8],
            pending: bool,
            res: Option<Result<Option<(usize, u32, u32)>, HostMemoryError>>,
        }
        let (s0, rest) = shadows.split_first_mut().unwrap();
        let (s1, rest) = rest.split_first_mut().unwrap();
        let (s2, rest) = rest.split_first_mut().unwrap();
        let (s3, rest) = rest.split_first_mut().unwrap();
        let s4 = rest.first_mut().unwrap();
        let mut oob_shadow = [0u8; 64];
        let mut items = vec![
            Item { pa: GuestPAddr::new(0), shadow: s0.as_mut_slice(), pending: true, res: None },
            Item { pa: GuestPAddr::new(4096), shadow: s1.as_mut_slice(), pending: true, res: None },
            Item { pa: GuestPAddr::new(2 * 4096), shadow: s2.as_mut_slice(), pending: false, res: None },
            Item { pa: GuestPAddr::new(3 * 4096), shadow: s3.as_mut_slice(), pending: true, res: None },
            Item { pa: GuestPAddr::new(4 * 4096), shadow: &mut s4[..19], pending: true, res: None },
            Item { pa: GuestPAddr::new(6 * 4096), shadow: &mut oob_shadow, pending: true, res: None },
        ];
        let mut scratch = [0u8; 4096];
        let mut out_data = Vec::new();
        mem.diff_physical_into_shadow_packed_batch(
            &mut items,
            &mut scratch,
            &mut out_data,
            |it| it.pending.then_some((it.pa, &*it.shadow)),
            |it| it.pending.then_some((it.pa, &mut *it.shadow)),
            |it, r| it.res = Some(r),
        );

        assert!(matches!(items[0].res, Some(Ok(None))));
        match items[1].res {
            Some(Ok(Some((rel, off, len)))) => {
                assert_eq!(rel, 1337);
                assert_eq!(len, 1);
                assert_eq!(&out_data[off as usize..(off + len) as usize], &[live_pages[1][1337]]);
            }
            ref other => panic!("expected page 1 changed at 1337, got {other:?}"),
        }
        assert!(items[2].res.is_none());
        match items[3].res {
            Some(Ok(Some((rel, off, len)))) => {
                assert_eq!(rel, 0);
                assert_eq!(len, 4096);
                assert_eq!(&out_data[off as usize..(off + len) as usize], live_pages[3].as_slice());
            }
            ref other => panic!("expected page 3 full diff, got {other:?}"),
        }
        match items[4].res {
            Some(Ok(Some((rel, off, len)))) => {
                assert_eq!(rel, 5);
                assert_eq!(len, 1);
                assert_eq!(&out_data[off as usize..(off + len) as usize], &[live_pages[4][5]]);
            }
            ref other => panic!("expected sub-32B slice changed at 5, got {other:?}"),
        }
        assert!(matches!(items[5].res, Some(Err(HostMemoryError::PhysicalRangeOverflow { .. }))));
        assert_eq!(items[1].shadow, live_pages[1].as_slice());
        assert_eq!(items[3].shadow, live_pages[3].as_slice());
        assert_eq!(items[4].shadow, &live_pages[4][..19]);
        Ok(())
    }
}
