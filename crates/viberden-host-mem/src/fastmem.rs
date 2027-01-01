//! Pinned host virtual-memory [`FastmemArena`] and pure subpage [`HostPageProtectionTable`]
//! (`1.3.1c`, `docs/architecture.md` §15, `f48984e9`).
//!
//! Zero Windows VEH and zero Linux/Android `sigaction`.

#[cfg(any(target_os = "linux", target_os = "android"))]
#[path = "fastmem_native.rs"]
mod fastmem_native;
#[cfg(unix)]
#[path = "fastmem_unix.rs"]
mod fastmem_unix;

use std::collections::BTreeMap;
use std::ffi::c_void;
use std::fmt;
use std::ptr::NonNull;
use std::slice;
#[cfg(test)]
use std::sync::atomic::AtomicBool;
use std::sync::atomic::{AtomicPtr, AtomicU8, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

use viberden_types::{HostPageIndex, HostPageSize, PageIndex};

use crate::coherence::GuestPagePerms;
#[cfg(any(test, windows))]
use crate::os_vm::query_os_protect;
#[cfg(windows)]
use crate::os_vm::query_os_protect_run;
#[cfg(all(test, any(windows, target_os = "linux", target_os = "android")))]
use crate::os_vm::resident_pages;
use crate::os_vm::{
    OsVmError, PlaceholderOps, SharedMemorySection, VmProtect, alloc_committed_zero_range,
    commit_virtual_range, probe_allocation_granularity, probe_host_page_size,
    protect_virtual_range, release_virtual_range, reserve_virtual_range, to_usize, touch_pages,
    uncommit_virtual_range, validate_address_space_bits, validate_aligned_range,
    validate_byte_range,
};
use crate::run_map::{Replaced, RunMap, RunValue};
#[cfg(any(target_os = "linux", target_os = "android"))]
pub use fastmem_native::{NATIVE_GUEST_END, NATIVE_GUEST_START};

static ARENA_RELEASE_FAILURES: AtomicU64 = AtomicU64::new(0);
static LIVE_ARENA_COUNT: AtomicUsize = AtomicUsize::new(0);

/// Returns the total number of failed OS arena release calls (`VirtualFree` / `munmap`) observed
/// in this process during [`FastmemArena`] drop.
#[must_use]
pub fn arena_release_failures() -> u64 {
    ARENA_RELEASE_FAILURES.load(Ordering::Relaxed)
}

/// Returns the number of currently live [`FastmemArena`] virtual-memory reservations in this
/// process.
#[must_use]
pub fn live_arena_count() -> usize {
    LIVE_ARENA_COUNT.load(Ordering::Relaxed)
}

#[cfg(test)]
pub(crate) fn record_arena_release_failure_for_test() {
    ARENA_RELEASE_FAILURES.fetch_add(1, Ordering::Relaxed);
}

/// Physical backing relationship between a [`FastmemArena`] and guest DRAM (`[B6]`, `[D30]`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum FastmemBackingMode {
    /// Standalone anonymous virtual reservation mirroring OS page protections only; does **not**
    /// alias [`crate::DeviceMemory`] physical RAM and therefore cannot serve as an active JIT
    /// fastmem backing pointer.
    ProtectionMirrorOnly,
    /// Placeholder virtual reservation backed by an OS [`SharedMemorySection`] shared with
    /// [`crate::DeviceMemory`]; guest VA views alias physical DRAM directly.
    SharedPhysicalBacking,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct MappedView {
    pub(crate) len: u64,
    pub(crate) paddr_start: u64,
}

const GUEST_PAGE_SHIFT: u32 = 12;
const GUEST_PAGE_BYTES: u64 = 1_u64 << GUEST_PAGE_SHIFT;
const MAX_PAGE_TABLE_ADDRESS_SPACE_BITS: u32 = 39;

struct OwnedPageTable {
    ptr: NonNull<usize>,
    entries: usize,
    byte_len: usize,
    ro_ptr: NonNull<u64>,
    ro_words: usize,
    ro_byte_len: usize,
}

#[inline]
fn write_ro_bitmap_entries(
    ptr: *mut u64,
    words: usize,
    start_page: usize,
    end_page_excl: usize,
    is_ro: bool,
) {
    let total_bits = words.saturating_mul(64);
    let clamped_end = end_page_excl.min(total_bits);
    let clamped_start = start_page.min(clamped_end);
    if clamped_start >= clamped_end {
        return;
    }
    // SAFETY: `ptr` points to `words` committed, 8-byte-aligned `u64` words owned by
    // `OwnedPageTable` (live until `FastmemArena::Drop`), and `AtomicU64` has identical size and
    // alignment to `u64`.
    let bitmap = unsafe { slice::from_raw_parts(ptr.cast::<AtomicU64>(), words) };
    let mut w = clamped_start >> 6;
    let last_w = clamped_end.saturating_sub(1) >> 6;
    let first_bit = clamped_start & 63;
    let last_bit_excl = (clamped_end.saturating_sub(1) & 63).saturating_add(1);
    if w == last_w {
        let hi_mask = if last_bit_excl == 64 {
            u64::MAX
        } else {
            (1_u64 << last_bit_excl).wrapping_sub(1)
        };
        let mask = hi_mask & (u64::MAX << first_bit);
        if let Some(slot) = bitmap.get(w) {
            if is_ro {
                slot.fetch_or(mask, Ordering::Release);
            } else {
                slot.fetch_and(!mask, Ordering::Release);
            }
        }
        return;
    }
    let first_mask = u64::MAX << first_bit;
    if let Some(slot) = bitmap.get(w) {
        if is_ro {
            slot.fetch_or(first_mask, Ordering::Release);
        } else {
            slot.fetch_and(!first_mask, Ordering::Release);
        }
    }
    w = w.saturating_add(1);
    if let Some(interior) = bitmap.get(w..last_w) {
        for slot in interior {
            if is_ro {
                slot.fetch_or(u64::MAX, Ordering::Release);
            } else {
                slot.fetch_and(0, Ordering::Release);
            }
        }
    }
    let last_mask = if last_bit_excl == 64 {
        u64::MAX
    } else {
        (1_u64 << last_bit_excl).wrapping_sub(1)
    };
    if let Some(slot) = bitmap.get(last_w) {
        if is_ro {
            slot.fetch_or(last_mask, Ordering::Release);
        } else {
            slot.fetch_and(!last_mask, Ordering::Release);
        }
    }
}

// SAFETY: `OwnedPageTable` is exclusively owned inside `FastmemArena::state` and released once on
// `Drop`; concurrent readers only load individual `usize`/`u64` slots atomically from the pinned buffers.
unsafe impl Send for OwnedPageTable {}
// SAFETY: Slot mutations use atomic `Ordering::Release` operations on pinned virtual memory.
unsafe impl Sync for OwnedPageTable {}

impl OwnedPageTable {
    fn write_entries(&self, start_page: usize, end_page_excl: usize, value: usize) {
        let clamped_end = end_page_excl.min(self.entries);
        let clamped_start = start_page.min(clamped_end);
        if clamped_start >= clamped_end {
            return;
        }
        // SAFETY: `self.ptr` points to `self.entries` committed, aligned `usize` slots owned by
        // `self`, and `AtomicUsize` has identical size and alignment to `usize`.
        let table =
            unsafe { slice::from_raw_parts(self.ptr.as_ptr().cast::<AtomicUsize>(), self.entries) };
        if let Some(sub) = table.get(clamped_start..clamped_end) {
            for slot in sub {
                slot.store(value, Ordering::Release);
            }
        }
    }

    fn write_byte_range(&self, offset: u64, len: u64, value: usize) {
        if len == 0 {
            return;
        }
        let start_u64 = offset >> GUEST_PAGE_SHIFT;
        let end_u64 = offset.saturating_add(len).div_ceil(GUEST_PAGE_BYTES);
        let start = usize::try_from(start_u64).unwrap_or(self.entries);
        let end = usize::try_from(end_u64).unwrap_or(self.entries);
        self.write_entries(start, end, value);
    }

    fn write_ro_byte_range(&self, offset: u64, len: u64, is_ro: bool) {
        if len == 0 {
            return;
        }
        let start_u64 = offset >> GUEST_PAGE_SHIFT;
        let end_u64 = offset.saturating_add(len).div_ceil(GUEST_PAGE_BYTES);
        let start = usize::try_from(start_u64).unwrap_or(self.entries);
        let end = usize::try_from(end_u64).unwrap_or(self.entries);
        write_ro_bitmap_entries(self.ro_ptr.as_ptr(), self.ro_words, start, end, is_ro);
    }

    fn sync_host_protects(
        &self,
        va_start: u64,
        protects: &[VmProtect],
        base_addr: usize,
        host_page_size: u64,
    ) {
        let mut idx = 0_usize;
        while let Some(&prot) = protects.get(idx) {
            let mut run_end = idx.saturating_add(1);
            while let Some(&next) = protects.get(run_end)
                && next == prot
            {
                run_end = run_end.saturating_add(1);
            }
            let idx_u64 = u64::try_from(idx).unwrap_or(u64::MAX);
            let run_pages = u64::try_from(run_end.saturating_sub(idx)).unwrap_or(0);
            let run_off = va_start.saturating_add(idx_u64.saturating_mul(host_page_size));
            let run_len = run_pages.saturating_mul(host_page_size);
            if prot == VmProtect::ReadWrite {
                self.write_byte_range(run_off, run_len, base_addr);
                self.write_ro_byte_range(run_off, run_len, false);
            } else {
                self.write_ro_byte_range(run_off, run_len, prot == VmProtect::ReadOnly);
                self.write_byte_range(run_off, run_len, 0);
            }
            idx = run_end;
        }
    }
}

#[derive(Default)]
struct ArenaState {
    /// Absent entries are uncommitted / unmapped (`NoAccess`).
    committed_pages: RunMap<VmProtect>,
    /// Active shared-physical views keyed by `va_start` (disjoint, aligned to
    /// `view_granularity`). Only populated in [`FastmemBackingMode::SharedPhysicalBacking`].
    mapped_views: BTreeMap<u64, MappedView>,
    /// Optional demand-zero software page table mirroring `ReadWrite` guest pages (`base_addr`)
    /// and zeroing `ReadOnly`/`NoAccess`/unmapped pages (`0`).
    page_table: Option<OwnedPageTable>,
    /// Single-entry cache of the last looked-up `(run_start, run_len, prot)` in `committed_pages`.
    last_prot_run: Option<(u64, u64, VmProtect)>,
    /// Host pages where a copy of the code stands in front of the view, for the host to run.
    #[cfg(any(target_os = "linux", target_os = "android"))]
    shown_code: RunMap<fastmem_native::Shown>,
    #[cfg(any(target_os = "linux", target_os = "android"))]
    code_version: u64,
    /// Single-entry cache of the last looked-up `(view_va, view)` in `mapped_views`.
    last_mapped_view: Option<(u64, MappedView)>,
}

impl ArenaState {
    #[inline]
    fn get_prot_cached(&mut self, hp: u64) -> Option<VmProtect> {
        if let Some((start, len, prot)) = self.last_prot_run
            && hp >= start
            && hp < start.saturating_add(len)
        {
            return Some(prot);
        }
        let (start, len, &prot) = self.committed_pages.get_run(hp)?;
        self.last_prot_run = Some((start, len, prot));
        Some(prot)
    }

    #[inline]
    fn get_view_cached(&mut self, va: u64, gran: u64) -> Option<(u64, MappedView)> {
        if let Some((view_va, view)) = self.last_mapped_view
            && va >= view_va
            && va.saturating_add(gran) <= view_va.saturating_add(view.len)
        {
            return Some((view_va, view));
        }
        let (&view_va, &view) = self.mapped_views.range(..=va).next_back()?;
        if va.saturating_add(gran) <= view_va.saturating_add(view.len) {
            self.last_mapped_view = Some((view_va, view));
            Some((view_va, view))
        } else {
            None
        }
    }
}

/// Yields the views of `views` that overlap `[start, end)`, in VA order.
///
/// Views are disjoint, so only the last view starting before `start` can reach into the range
/// from the left; everything else is a `range(start..end)` scan. Walking every view instead made
/// each protection update cost O(views), which stalled games that map tens of thousands of views.
fn views_overlapping(
    views: &BTreeMap<u64, MappedView>,
    start: u64,
    end: u64,
) -> impl Iterator<Item = (u64, MappedView)> + '_ {
    // An empty or inverted range overlaps nothing (and `range(start..end)` would panic).
    let nonempty = start < end;
    let left = views
        .range(..start)
        .next_back()
        .filter(move |(va, view)| nonempty && va.saturating_add(view.len) > start);
    let inner = nonempty.then(|| views.range(start..end));
    left.into_iter()
        .chain(inner.into_iter().flatten())
        .map(|(&va, &view)| (va, view))
}

/// Classification of a CPU fallback access against an active [`FastmemArena`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum FastmemAccessCause {
    /// Target `view_granularity` granule has no mapped physical view.
    Unmapped,
    /// Target granule is mapped, but OS page protection restricts the access.
    Protected,
    /// Target granule is mapped and OS page protection allows the access.
    Marked,
}

/// Owned, pinned power-of-two host virtual-memory reservation backing fastmem (`[R3]`).
///
/// Standalone arenas reserve anonymous OS virtual memory in
/// [`FastmemBackingMode::ProtectionMirrorOnly`] mode and fail closed on
/// [`Self::active_fastmem_ptr`]. Arenas created via
/// [`crate::DeviceMemory::new_shared_with_fastmem`] operate in
/// [`FastmemBackingMode::SharedPhysicalBacking`] mode and alias guest physical DRAM directly.
/// RAII seqlock guard keeping `FastmemArena::view_seq` odd while shared views are being mapped,
/// split, or unmapped so lock-free `VirtualProtect` callers detect concurrent view mutations.
struct ViewSeqGuard<'a>(&'a AtomicU64);

impl<'a> ViewSeqGuard<'a> {
    #[inline]
    fn enter(seq: &'a AtomicU64) -> Self {
        seq.fetch_add(1, Ordering::SeqCst);
        Self(seq)
    }
}

impl Drop for ViewSeqGuard<'_> {
    #[inline]
    fn drop(&mut self) {
        self.0.fetch_add(1, Ordering::SeqCst);
    }
}

pub struct FastmemArena {
    base: NonNull<u8>,
    base_addr: usize,
    /// Guest address of `base`: zero, except where the addresses of the guest are those of the host.
    first_addr: u64,
    address_space_bits: u32,
    arena_size: u64,
    host_page_size: HostPageSize,
    allocation_granularity: u64,
    view_granularity: u64,
    backing_mode: FastmemBackingMode,
    placeholder_ops: Option<PlaceholderOps>,
    section: Option<Arc<SharedMemorySection>>,
    page_table_ptr: AtomicPtr<usize>,
    page_table_entries: AtomicUsize,
    ro_bitmap_ptr: AtomicPtr<u64>,
    ro_bitmap_words: AtomicUsize,
    /// Even/odd seqlock bumped before and after `map_physical_range*` / `unmap_physical_range`
    /// while `state` is held, enabling unlocked `VirtualProtect` on Windows shared arenas.
    view_seq: AtomicU64,
    split_count: AtomicU64,
    #[cfg(test)]
    inject_vm_failure: AtomicBool,
    /// Leaf lock (`3c`) serializing commit/uncommit/map/unmap/protect and checked host accesses.
    state: Mutex<ArenaState>,
}

// SAFETY: `FastmemArena` owns its pinned virtual-memory reservation exclusively until `Drop`,
// holds an `Arc<SharedMemorySection>` when shared-backed, and synchronizes all page-state
// mutations and checked accesses through `state`.
unsafe impl Send for FastmemArena {}

// SAFETY: Concurrent callers synchronize commit/uncommit/map/unmap/protect and checked atomic byte
// accesses through the leaf `state` mutex without creating aliasing `&mut` references.
unsafe impl Sync for FastmemArena {}

impl fmt::Debug for FastmemArena {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("FastmemArena")
            .field("base", &self.base)
            .field("address_space_bits", &self.address_space_bits)
            .field("arena_size", &self.arena_size)
            .field("host_page_size", &self.host_page_size)
            .field("allocation_granularity", &self.allocation_granularity)
            .field("view_granularity", &self.view_granularity)
            .field("backing_mode", &self.backing_mode)
            .finish_non_exhaustive()
    }
}

impl FastmemArena {
    /// Reserves an uncommitted power-of-two virtual-memory arena of `1 << address_space_bits`
    /// bytes (`address_space_bits` in `12..=48`) in [`FastmemBackingMode::ProtectionMirrorOnly`].
    pub fn new(address_space_bits: u32) -> Result<Self, OsVmError> {
        let arena_size = validate_address_space_bits(address_space_bits)?;
        let host_page_size = probe_host_page_size()?;
        let allocation_granularity = probe_allocation_granularity()?;
        if arena_size < host_page_size.get() {
            return Err(OsVmError::MisalignedRange {
                offset: 0,
                len: arena_size,
                align: host_page_size.get(),
            });
        }
        let size_usize = to_usize(arena_size)?;
        let base = reserve_virtual_range(size_usize)?;
        let base_addr = base.addr().get();
        LIVE_ARENA_COUNT.fetch_add(1, Ordering::Relaxed);
        Ok(Self {
            base,
            base_addr,
            first_addr: 0,
            address_space_bits,
            arena_size,
            host_page_size,
            allocation_granularity,
            view_granularity: host_page_size.get(),
            backing_mode: FastmemBackingMode::ProtectionMirrorOnly,
            placeholder_ops: None,
            section: None,
            page_table_ptr: AtomicPtr::new(std::ptr::null_mut()),
            page_table_entries: AtomicUsize::new(0),
            ro_bitmap_ptr: AtomicPtr::new(std::ptr::null_mut()),
            ro_bitmap_words: AtomicUsize::new(0),
            view_seq: AtomicU64::new(0),
            split_count: AtomicU64::new(0),
            #[cfg(test)]
            inject_vm_failure: AtomicBool::new(false),
            state: Mutex::new(ArenaState::default()),
        })
    }

    /// Reserves a placeholder virtual-memory arena of `1 << address_space_bits` bytes backed by
    /// `section` in [`FastmemBackingMode::SharedPhysicalBacking`].
    pub(crate) fn new_shared(
        section: Arc<SharedMemorySection>,
        address_space_bits: u32,
    ) -> Result<Self, OsVmError> {
        let size = to_usize(validate_address_space_bits(address_space_bits)?)?;
        Self::new_shared_at(section, address_space_bits, 0, |ops| {
            ops.reserve_placeholder_range(size)
        })
    }

    /// Shares the memory of `section` at what `reserve` returns, which is guest address `first_addr`.
    fn new_shared_at(
        section: Arc<SharedMemorySection>,
        address_space_bits: u32,
        first_addr: u64,
        reserve: impl FnOnce(PlaceholderOps) -> Result<NonNull<u8>, OsVmError>,
    ) -> Result<Self, OsVmError> {
        let arena_size = validate_address_space_bits(address_space_bits)?;
        let host_page_size = probe_host_page_size()?;
        let allocation_granularity = probe_allocation_granularity()?;
        if arena_size < allocation_granularity {
            return Err(OsVmError::MisalignedRange {
                offset: 0,
                len: arena_size,
                align: allocation_granularity,
            });
        }
        let ops = PlaceholderOps::resolve()?;
        let base = reserve(ops)?;
        let base_addr = base.addr().get();
        LIVE_ARENA_COUNT.fetch_add(1, Ordering::Relaxed);
        Ok(Self {
            base,
            base_addr,
            first_addr,
            address_space_bits,
            arena_size,
            host_page_size,
            allocation_granularity,
            view_granularity: host_page_size.get(),
            backing_mode: FastmemBackingMode::SharedPhysicalBacking,
            placeholder_ops: Some(ops),
            section: Some(section),
            page_table_ptr: AtomicPtr::new(std::ptr::null_mut()),
            page_table_entries: AtomicUsize::new(0),
            ro_bitmap_ptr: AtomicPtr::new(std::ptr::null_mut()),
            ro_bitmap_words: AtomicUsize::new(0),
            view_seq: AtomicU64::new(0),
            split_count: AtomicU64::new(0),
            #[cfg(test)]
            inject_vm_failure: AtomicBool::new(false),
            state: Mutex::new(ArenaState::default()),
        })
    }

    /// Returns the physical backing mode of this arena (`[B6]`, `[D30]`).
    #[must_use]
    pub const fn backing_mode(&self) -> FastmemBackingMode {
        self.backing_mode
    }

    /// Returns `true` only if this arena shares physical DRAM backing with guest RAM (`[B6]`).
    #[must_use]
    pub const fn shares_physical_backing(&self) -> bool {
        matches!(self.backing_mode, FastmemBackingMode::SharedPhysicalBacking)
    }

    /// Returns the pinned non-null base pointer for active JIT fastmem execution only if this
    /// arena shares physical DRAM backing with guest RAM (`[B6]`, `[R3]`).
    ///
    /// Fails closed with [`OsVmError::SharedPhysicalBackingRequired`] when
    /// `!self.shares_physical_backing()`.
    pub fn active_fastmem_ptr(&self) -> Result<*mut c_void, OsVmError> {
        if !self.shares_physical_backing() {
            return Err(OsVmError::SharedPhysicalBackingRequired);
        }
        let below = to_usize(self.first_addr)?;
        Ok(self.base.as_ptr().wrapping_sub(below).cast::<c_void>())
    }

    /// Returns the raw base address of the virtual reservation for alignment and diagnostic checks
    /// without handing out a dereferenceable RAM pointer (`[B6]`).
    #[must_use]
    pub const fn reservation_base_addr(&self) -> usize {
        self.base_addr
    }

    /// Allocates and attaches a demand-zero software page table mirroring every `ReadWrite` guest
    /// 4 KiB page (`base_addr`) while keeping `ReadOnly`, `NoAccess`, and unmapped pages at `0`.
    ///
    /// Requires [`FastmemBackingMode::SharedPhysicalBacking`] and `address_space_bits <= 39`.
    pub fn enable_page_table(&self) -> Result<*mut *mut c_void, OsVmError> {
        if !self.shares_physical_backing() {
            return Err(OsVmError::SharedPhysicalBackingRequired);
        }
        if self.address_space_bits > MAX_PAGE_TABLE_ADDRESS_SPACE_BITS || self.first_addr != 0 {
            return Err(OsVmError::InvalidAddressSpaceBits {
                bits: self.address_space_bits,
            });
        }
        let mut state = self.state.lock().map_err(|_| OsVmError::LockPoisoned)?;
        if let Some(pt) = state.page_table.as_ref() {
            return Ok(pt.ptr.as_ptr().cast::<*mut c_void>());
        }
        let entry_bits = self.address_space_bits.saturating_sub(GUEST_PAGE_SHIFT);
        let entries = 1_usize
            .checked_shl(entry_bits)
            .ok_or(OsVmError::SizeExceedsAddressSpace { size: u64::MAX })?;
        let byte_len = entries
            .checked_mul(std::mem::size_of::<usize>())
            .ok_or(OsVmError::SizeExceedsAddressSpace { size: u64::MAX })?;
        let ro_words = entries.div_ceil(64);
        let hp_usize = to_usize(self.host_page_size.get())?;
        let ro_byte_len = ro_words
            .checked_mul(std::mem::size_of::<u64>())
            .and_then(|n| n.checked_next_multiple_of(hp_usize))
            .ok_or(OsVmError::SizeExceedsAddressSpace { size: u64::MAX })?;
        let raw = alloc_committed_zero_range(byte_len)?;
        let ro_raw = match alloc_committed_zero_range(ro_byte_len) {
            Ok(p) => p,
            Err(err) => {
                // SAFETY: `raw` was just allocated by `alloc_committed_zero_range(byte_len)` and
                // has not been published yet.
                let _ = unsafe { release_virtual_range(raw, byte_len) };
                return Err(err);
            }
        };
        let ptr = raw.cast::<usize>();
        let ro_ptr = ro_raw.cast::<u64>();
        let pt = OwnedPageTable {
            ptr,
            entries,
            byte_len,
            ro_ptr,
            ro_words,
            ro_byte_len,
        };
        let hp = self.host_page_size.get();
        #[cfg(windows)]
        if self.shares_physical_backing() {
            for (&view_va, &view) in &state.mapped_views {
                let prots = self.snapshot_host_page_protects_os(view_va, view_va.saturating_add(view.len));
                pt.sync_host_protects(view_va, &prots, self.base_addr, hp);
            }
        } else {
            for (hp_start, hp_len, &prot) in state.committed_pages.iter() {
                let off = hp_start.saturating_mul(hp);
                let len = hp_len.saturating_mul(hp);
                if prot == VmProtect::ReadWrite {
                    pt.write_byte_range(off, len, self.base_addr);
                } else if prot == VmProtect::ReadOnly {
                    pt.write_ro_byte_range(off, len, true);
                }
            }
        }
        #[cfg(not(windows))]
        for (hp_start, hp_len, &prot) in state.committed_pages.iter() {
            let off = hp_start.saturating_mul(hp);
            let len = hp_len.saturating_mul(hp);
            if prot == VmProtect::ReadWrite {
                pt.write_byte_range(off, len, self.base_addr);
            } else if prot == VmProtect::ReadOnly {
                pt.write_ro_byte_range(off, len, true);
            }
        }
        self.page_table_entries.store(entries, Ordering::Relaxed);
        self.page_table_ptr.store(ptr.as_ptr(), Ordering::Release);
        self.ro_bitmap_words.store(ro_words, Ordering::Relaxed);
        self.ro_bitmap_ptr.store(ro_ptr.as_ptr(), Ordering::Release);
        state.page_table = Some(pt);
        Ok(ptr.as_ptr().cast::<*mut c_void>())
    }

    #[inline]
    fn write_ro_bitmap_range_lockfree(&self, offset: u64, len: u64, is_ro: bool) {
        if len == 0 {
            return;
        }
        let ptr = self.ro_bitmap_ptr.load(Ordering::Acquire);
        if ptr.is_null() {
            return;
        }
        let words = self.ro_bitmap_words.load(Ordering::Relaxed);
        let total_bits = words.saturating_mul(64);
        let start = usize::try_from(offset >> GUEST_PAGE_SHIFT)
            .unwrap_or(total_bits)
            .min(total_bits);
        let end = usize::try_from(offset.saturating_add(len).div_ceil(GUEST_PAGE_BYTES))
            .unwrap_or(total_bits)
            .min(total_bits);
        write_ro_bitmap_entries(ptr, words, start, end, is_ro);
    }

    /// Returns the lock-free `ReadOnly` page bitmap pointer (1 bit per 4 KiB guest page, set iff
    /// the page is currently `VmProtect::ReadOnly`) or null if [`Self::enable_page_table`] has not
    /// been called.
    #[must_use]
    pub fn ro_bitmap_ptr(&self) -> *mut u64 {
        self.ro_bitmap_ptr.load(Ordering::Acquire)
    }

    /// Returns the number of `u64` words in [`Self::ro_bitmap_ptr`], or `0` if not enabled.
    #[must_use]
    pub fn ro_bitmap_words(&self) -> usize {
        if self.ro_bitmap_ptr.load(Ordering::Acquire).is_null() {
            0
        } else {
            self.ro_bitmap_words.load(Ordering::Relaxed)
        }
    }

    #[inline]
    fn write_page_table_range_lockfree(&self, offset: u64, len: u64, value: usize) {
        if len == 0 {
            return;
        }
        let ptr = self.page_table_ptr.load(Ordering::Acquire);
        if ptr.is_null() {
            return;
        }
        let entries = self.page_table_entries.load(Ordering::Relaxed);
        let start = usize::try_from(offset >> GUEST_PAGE_SHIFT)
            .unwrap_or(entries)
            .min(entries);
        let end = usize::try_from(offset.saturating_add(len).div_ceil(GUEST_PAGE_BYTES))
            .unwrap_or(entries)
            .min(entries);
        if start >= end {
            return;
        }
        // SAFETY: Once published via `page_table_ptr` (`Release`), the page table backing remains
        // live and immutable in size until `FastmemArena::Drop`.
        let table = unsafe { slice::from_raw_parts(ptr.cast::<AtomicUsize>(), entries) };
        if let Some(window) = table.get(start..end) {
            for slot in window {
                slot.store(value, Ordering::Release);
            }
        }
    }

    /// Returns the attached software page-table pointer, or null if [`Self::enable_page_table`]
    /// has not been called.
    #[must_use]
    pub fn page_table_ptr(&self) -> *mut *mut c_void {
        self.page_table_ptr
            .load(Ordering::Acquire)
            .cast::<*mut c_void>()
    }

    /// Returns the virtual address-space width in bits (`12..=48`, `[R3]`).
    #[must_use]
    pub const fn address_space_bits(&self) -> u32 {
        self.address_space_bits
    }

    /// Returns the total reservation size in bytes (`1 << address_space_bits()`, `[R3]`).
    #[must_use]
    pub const fn arena_size(&self) -> u64 {
        self.arena_size
    }

    /// Returns the runtime-probed host OS page size governing commit/protect alignment.
    #[must_use]
    pub const fn host_page_size(&self) -> HostPageSize {
        self.host_page_size
    }

    /// Returns the runtime-probed OS allocation granularity governing initial placeholder
    /// reservation sizing (`64 KiB` on Windows, host page size on Unix).
    #[must_use]
    pub const fn allocation_granularity(&self) -> u64 {
        self.allocation_granularity
    }

    /// Returns the shared-physical view mapping/unmapping granularity (`host_page_size`, `4 KiB` on
    /// Windows and Linux x64).
    #[must_use]
    pub const fn view_granularity(&self) -> u64 {
        self.view_granularity
    }

    /// Returns the cumulative number of Windows placeholder splits performed during partial view
    /// unmaps (`split_left || split_right`).
    #[must_use]
    pub fn split_count(&self) -> u64 {
        self.split_count.load(Ordering::Relaxed)
    }

    #[cfg(test)]
    pub(crate) fn set_inject_vm_failure_for_test(&self, fail: bool) {
        self.inject_vm_failure.store(fail, Ordering::Release);
    }

    #[cfg(test)]
    pub(crate) fn query_os_protect_for_test(&self, offset: u64) -> Option<VmProtect> {
        let ptr = self.subrange_ptr(offset).ok()?;
        query_os_protect(ptr)
    }

    #[cfg(test)]
    fn check_injected_vm_failure(&self, op: &'static str) -> Result<(), OsVmError> {
        if self.inject_vm_failure.load(Ordering::Acquire) {
            return Err(OsVmError::OsCallFailed { op, code: 0xDEAD });
        }
        Ok(())
    }

    fn host_page_indices(&self, offset: u64, end: u64) -> (u64, u64) {
        let hp = self.host_page_size.get();
        let start_page = offset.checked_div(hp).unwrap_or(0);
        let end_page = end.saturating_sub(1).checked_div(hp).unwrap_or(0);
        (start_page, end_page)
    }

    pub(crate) fn subrange_ptr(&self, offset: u64) -> Result<NonNull<u8>, OsVmError> {
        let from_base = offset
            .checked_sub(self.first_addr)
            .ok_or(OsVmError::OutOfBounds {
                offset,
                len: 0,
                arena_size: self.arena_size,
            })?;
        let offset_usize = to_usize(from_base)?;
        // SAFETY: Callers validate `offset <= self.arena_size` before calling `subrange_ptr`, so
        // `self.base + offset_usize` remains within the same OS virtual reservation.
        let ptr = unsafe { self.base.as_ptr().add(offset_usize) };
        NonNull::new(ptr).ok_or(OsVmError::OutOfBounds {
            offset,
            len: 0,
            arena_size: self.arena_size,
        })
    }

    fn shared_backing(&self) -> Result<(PlaceholderOps, &SharedMemorySection), OsVmError> {
        let (Some(ops), Some(section)) = (self.placeholder_ops, self.section.as_deref()) else {
            return Err(OsVmError::SharedPhysicalBackingRequired);
        };
        Ok((ops, section))
    }

    pub(crate) fn apply_subpage_protections_in_view(
        &self,
        view_va: u64,
        protects: &[VmProtect],
    ) -> Result<(), OsVmError> {
        let hp = self.host_page_size.get();
        let mut idx = 0_usize;
        while let Some(&prot) = protects.get(idx) {
            let mut run_end = idx.saturating_add(1);
            while let Some(&next) = protects.get(run_end)
                && next == prot
            {
                run_end = run_end.saturating_add(1);
            }
            if prot != VmProtect::ReadWrite {
                let run_pages = u64::try_from(run_end.saturating_sub(idx))
                    .map_err(|_| OsVmError::SizeExceedsAddressSpace { size: u64::MAX })?;
                let idx_u64 = u64::try_from(idx)
                    .map_err(|_| OsVmError::SizeExceedsAddressSpace { size: u64::MAX })?;
                let run_off = view_va.checked_add(idx_u64.saturating_mul(hp)).ok_or(
                    OsVmError::RangeOverflow {
                        offset: view_va,
                        len: run_pages.saturating_mul(hp),
                    },
                )?;
                let run_len = run_pages.saturating_mul(hp);
                let run_ptr = self.subrange_ptr(run_off)?;
                let run_len_usize = to_usize(run_len)?;
                // SAFETY: `[run_ptr, run_ptr + run_len_usize)` lies strictly within a single
                // newly mapped view owned by `self` and is host-page aligned.
                unsafe { protect_virtual_range(run_ptr, run_len_usize, prot) }?;
            }
            idx = run_end;
        }
        Ok(())
    }

    #[cfg(windows)]
    fn snapshot_host_page_protects_os(&self, va_start: u64, va_end: u64) -> Vec<VmProtect> {
        let hp = self.host_page_size.get();
        let total_pages = usize::try_from(va_end.saturating_sub(va_start) / hp).unwrap_or(0);
        let mut out = Vec::with_capacity(total_pages);
        let mut cur = va_start;
        while cur < va_end {
            let rem = va_end.saturating_sub(cur);
            let (prot, step_bytes) = self
                .subrange_ptr(cur)
                .ok()
                .and_then(query_os_protect_run)
                .map_or((VmProtect::NoAccess, hp), |(p, sz)| {
                    let sz_u64 = u64::try_from(sz).unwrap_or(rem);
                    (p, sz_u64.max(hp).min(rem))
                });
            let step_pages = usize::try_from(step_bytes / hp).unwrap_or(1).max(1);
            let push_pages = step_pages.min(total_pages.saturating_sub(out.len()));
            if push_pages == 0 {
                break;
            }
            out.resize(out.len().saturating_add(push_pages), prot);
            cur = cur.saturating_add(u64::try_from(push_pages).unwrap_or(1).saturating_mul(hp));
        }
        out
    }

    #[cfg(windows)]
    fn snapshot_host_page_protects(
        &self,
        state: &ArenaState,
        va_start: u64,
        va_end: u64,
    ) -> Vec<VmProtect> {
        if self.shares_physical_backing() {
            return self.snapshot_host_page_protects_os(va_start, va_end);
        }
        let (start_page, end_page) = self.host_page_indices(va_start, va_end);
        let count =
            usize::try_from(end_page.saturating_sub(start_page).saturating_add(1)).unwrap_or(0);
        let mut out = Vec::with_capacity(count);
        for page in start_page..=end_page {
            let prot = state
                .committed_pages
                .get(page)
                .unwrap_or(VmProtect::NoAccess);
            out.push(prot);
        }
        out
    }

    /// Unmaps `[cut_start, cut_end)` out of an existing Windows mapped view `[view_va, view_end)`.
    ///
    /// # Single-CPU Precondition
    /// While the view is temporarily unmapped and split, any kept left/right sub-ranges are
    /// briefly absent from the process virtual address space. This is safe under single-CPU
    /// execution; multi-core execution will require quiescing other CPUs or retrying transient
    /// faults on kept sub-ranges.
    #[cfg(windows)]
    fn unmap_single_view_windows(
        &self,
        ops: PlaceholderOps,
        section: &SharedMemorySection,
        state: &mut ArenaState,
        view_va: u64,
        view: MappedView,
        cut: (u64, u64),
    ) -> Result<(), OsVmError> {
        let (cut_start, cut_end) = cut;
        let view_end = view_va.saturating_add(view.len);
        let split_left = cut_start > view_va;
        let split_right = cut_end < view_end;

        let left_prots = if split_left {
            self.snapshot_host_page_protects(state, view_va, cut_start)
        } else {
            Vec::new()
        };
        let right_prots = if split_right {
            self.snapshot_host_page_protects(state, cut_end, view_end)
        } else {
            Vec::new()
        };

        // Zero the entire view before unmapping so concurrent page-table readers take the fallback
        // path instead of faulting against transient placeholder holes during a split.
        if let Some(pt) = state.page_table.as_ref() {
            pt.write_byte_range(view_va, view.len, 0);
            pt.write_ro_byte_range(view_va, view.len, false);
        }

        let view_ptr = self.subrange_ptr(view_va)?;
        let view_len_usize = to_usize(view.len)?;
        // SAFETY: `view_ptr` is the exact base of a live view mapped via `map_section_view`.
        unsafe { ops.unmap_section_view(view_ptr, view_len_usize) }?;
        let _ = state.mapped_views.remove(&view_va);
        state.last_mapped_view = None;

        if split_left || split_right {
            self.split_count.fetch_add(1, Ordering::Relaxed);
            let cut_len = cut_end.saturating_sub(cut_start);
            let cut_ptr = self.subrange_ptr(cut_start)?;
            let cut_len_usize = to_usize(cut_len)?;
            // SAFETY: `[cut_ptr, cut_ptr + cut_len_usize)` is a strict `host_page_size`-aligned
            // subrange of the freshly preserved placeholder `[view_va, view_end)`.
            unsafe { PlaceholderOps::split_placeholder(cut_ptr, cut_len_usize) }?;
        }
        if split_left {
            let left_len = cut_start.saturating_sub(view_va);
            let left_len_usize = to_usize(left_len)?;
            // SAFETY: `[view_ptr, view_ptr + left_len_usize)` is an exact free placeholder.
            unsafe {
                ops.map_section_view(
                    section,
                    view_ptr,
                    view.paddr_start,
                    left_len_usize,
                    VmProtect::ReadWrite,
                )
            }?;
            // Track the live OS view immediately before applying subpage protections so
            // `state.mapped_views` always matches live views even if `VirtualProtect` fails.
            state.mapped_views.insert(
                view_va,
                MappedView {
                    len: left_len,
                    paddr_start: view.paddr_start,
                },
            );
            state.last_mapped_view = None;
            self.apply_subpage_protections_in_view(view_va, &left_prots)?;
            if let Some(pt) = state.page_table.as_ref() {
                pt.sync_host_protects(
                    view_va,
                    &left_prots,
                    self.base_addr,
                    self.host_page_size.get(),
                );
            }
        }
        if split_right {
            let right_len = view_end.saturating_sub(cut_end);
            let right_paddr = view
                .paddr_start
                .saturating_add(cut_end.saturating_sub(view_va));
            let right_ptr = self.subrange_ptr(cut_end)?;
            let right_len_usize = to_usize(right_len)?;
            // SAFETY: `[right_ptr, right_ptr + right_len_usize)` is an exact free placeholder.
            unsafe {
                ops.map_section_view(
                    section,
                    right_ptr,
                    right_paddr,
                    right_len_usize,
                    VmProtect::ReadWrite,
                )
            }?;
            // Track the live OS view immediately before applying subpage protections.
            state.mapped_views.insert(
                cut_end,
                MappedView {
                    len: right_len,
                    paddr_start: right_paddr,
                },
            );
            state.last_mapped_view = None;
            self.apply_subpage_protections_in_view(cut_end, &right_prots)?;
            if let Some(pt) = state.page_table.as_ref() {
                pt.sync_host_protects(
                    cut_end,
                    &right_prots,
                    self.base_addr,
                    self.host_page_size.get(),
                );
            }
        }

        let coalesce_start = if split_left {
            cut_start
        } else {
            state
                .mapped_views
                .range(..cut_start)
                .next_back()
                .map_or(0, |(&va, v)| va.saturating_add(v.len))
        };
        let coalesce_end = if split_right {
            cut_end
        } else {
            state
                .mapped_views
                .range(cut_end..)
                .next()
                .map_or(self.arena_size, |(&va, _)| va)
        };
        if coalesce_start < cut_start || coalesce_end > cut_end {
            let coalesce_len = coalesce_end.saturating_sub(coalesce_start);
            let coalesce_ptr = self.subrange_ptr(coalesce_start)?;
            let coalesce_len_usize = to_usize(coalesce_len)?;
            // SAFETY: `[coalesce_start, coalesce_end)` spans two or more adjacent free
            // placeholders with no live views between them.
            unsafe { PlaceholderOps::coalesce_placeholders(coalesce_ptr, coalesce_len_usize) }?;
        }
        Ok(())
    }

    fn unmap_views_locked(
        &self,
        ops: PlaceholderOps,
        section: &SharedMemorySection,
        state: &mut ArenaState,
        unmap_start: u64,
        unmap_end: u64,
    ) -> Result<(), OsVmError> {
        if unmap_start >= unmap_end {
            return Ok(());
        }
        let mut overlapping: Vec<(u64, MappedView)> = Vec::new();
        // Views never overlap, so only the last view starting at or before `unmap_start` can reach
        // into the range from the left. Scanning every view made teardown quadratic.
        let first_va = state
            .mapped_views
            .range(..=unmap_start)
            .next_back()
            .map_or(unmap_start, |(&va, _)| va);
        for (&view_va, &view) in state.mapped_views.range(first_va..unmap_end) {
            let view_end = view_va.saturating_add(view.len);
            if view_end > unmap_start {
                overlapping.push((view_va, view));
            }
        }
        for (view_va, view) in overlapping {
            let view_end = view_va.saturating_add(view.len);
            let cut_start = unmap_start.max(view_va);
            let cut_end = unmap_end.min(view_end);

            #[cfg(windows)]
            {
                let _ = view_end;
                self.unmap_single_view_windows(
                    ops,
                    section,
                    state,
                    view_va,
                    view,
                    (cut_start, cut_end),
                )?;
            }
            #[cfg(unix)]
            {
                let _ = (section, view_end);
                if let Some(pt) = state.page_table.as_ref() {
                    let cut_len = cut_end.saturating_sub(cut_start);
                    pt.write_byte_range(cut_start, cut_len, 0);
                    pt.write_ro_byte_range(cut_start, cut_len, false);
                }
                fastmem_unix::unmap_view_unix(
                    self,
                    ops,
                    &mut state.mapped_views,
                    view_va,
                    view,
                    (cut_start, cut_end),
                )?;
            }

            let (start_page, end_page) = self.host_page_indices(cut_start, cut_end);
            let count = end_page.saturating_sub(start_page).saturating_add(1);
            let _ = state.committed_pages.assign(start_page, count, None);
            state.last_prot_run = None;
            #[cfg(any(target_os = "linux", target_os = "android"))]
            {
                let _ = state.shown_code.assign(start_page, count, None);
                state.code_version = state.code_version.wrapping_add(1);
            }
        }
        Ok(())
    }

    fn map_view_locked(
        &self,
        ops: PlaceholderOps,
        section: &SharedMemorySection,
        state: &mut ArenaState,
        va_offset: u64,
        view: MappedView,
        page_protects: &[VmProtect],
    ) -> Result<(), OsVmError> {
        let len = view.len;
        let paddr_offset = view.paddr_start;
        let va_end = va_offset.saturating_add(len);
        let ptr = self.subrange_ptr(va_offset)?;
        let len_usize = to_usize(len)?;

        #[cfg(windows)]
        {
            let gap_start = state
                .mapped_views
                .range(..va_offset)
                .next_back()
                .map_or(0, |(&va, v)| va.saturating_add(v.len));
            let gap_end = state
                .mapped_views
                .range(va_offset..)
                .next()
                .map_or(self.arena_size, |(&va, _)| va);
            let needs_split = va_offset > gap_start || va_end < gap_end;
            if needs_split {
                // SAFETY: `[va_offset, va_end)` is a strict `host_page_size`-aligned subrange of
                // the single coalesced free placeholder `[gap_start, gap_end)`.
                unsafe { PlaceholderOps::split_placeholder(ptr, len_usize) }?;
            }
            // SAFETY: `[ptr, ptr + len_usize)` is now an exact free placeholder and
            // `[paddr_offset, paddr_offset + len)` is validated within `section`.
            if let Err(err) = unsafe {
                ops.map_section_view(section, ptr, paddr_offset, len_usize, VmProtect::ReadWrite)
            } {
                if needs_split
                    && let (Ok(gap_ptr), Ok(gap_len)) = (
                        self.subrange_ptr(gap_start),
                        to_usize(gap_end.saturating_sub(gap_start)),
                    )
                {
                    // SAFETY: `[gap_start, gap_end)` consists solely of free placeholders.
                    let _ = unsafe { PlaceholderOps::coalesce_placeholders(gap_ptr, gap_len) };
                }
                return Err(err);
            }
            if let Err(err) = self.apply_subpage_protections_in_view(va_offset, page_protects) {
                // SAFETY: Roll back the freshly mapped view and re-coalesce placeholders.
                let _ = unsafe { ops.unmap_section_view(ptr, len_usize) };
                if needs_split
                    && let (Ok(gap_ptr), Ok(gap_len)) = (
                        self.subrange_ptr(gap_start),
                        to_usize(gap_end.saturating_sub(gap_start)),
                    )
                {
                    // SAFETY: `[gap_start, gap_end)` consists solely of free placeholders.
                    let _ = unsafe { PlaceholderOps::coalesce_placeholders(gap_ptr, gap_len) };
                }
                return Err(err);
            }
        }
        #[cfg(unix)]
        {
            let _ = (paddr_offset, ptr, len_usize);
            fastmem_unix::map_view_unix(self, ops, section, va_offset, view, page_protects)?;
        }

        state.mapped_views.insert(va_offset, view);
        state.last_mapped_view = None;
        let (start_page, _end_page) = self.host_page_indices(va_offset, va_end);
        let mut run_start = 0_usize;
        while let Some(&prot) = page_protects.get(run_start) {
            let run_len = page_protects
                .get(run_start..)
                .map_or(1, |rest| rest.iter().take_while(|&&p| p == prot).count());
            let first = start_page.saturating_add(u64::try_from(run_start).unwrap_or(u64::MAX));
            let count = u64::try_from(run_len).unwrap_or(u64::MAX);
            let _ = state.committed_pages.assign(first, count, Some(prot));
            run_start = run_start.saturating_add(run_len.max(1));
        }
        state.last_prot_run = None;
        if let Some(pt) = state.page_table.as_ref() {
            pt.sync_host_protects(
                va_offset,
                page_protects,
                self.base_addr,
                self.host_page_size.get(),
            );
        }
        Ok(())
    }

    /// Maps a `view_granularity`-aligned physical DRAM subrange
    /// `[paddr_offset, paddr_offset + len)` at `[va_offset, va_offset + len)` with uniform
    /// protection `protect`.
    ///
    /// Requires [`FastmemBackingMode::SharedPhysicalBacking`].
    pub fn map_physical_range(
        &self,
        va_offset: u64,
        paddr_offset: u64,
        len: u64,
        protect: VmProtect,
    ) -> Result<(), OsVmError> {
        let (ops, section) = self.shared_backing()?;
        let va_end =
            validate_aligned_range(va_offset, len, self.view_granularity, self.arena_size)?;
        let section_len = u64::try_from(section.len())
            .map_err(|_| OsVmError::SizeExceedsAddressSpace { size: u64::MAX })?;
        let _ = validate_aligned_range(paddr_offset, len, self.view_granularity, section_len)?;
        let host_pages = usize::try_from(len.checked_div(self.host_page_size.get()).unwrap_or(0))
            .map_err(|_| OsVmError::SizeExceedsAddressSpace { size: len })?;
        let page_protects = vec![protect; host_pages];

        let mut state = self.state.lock().map_err(|_| OsVmError::LockPoisoned)?;
        let _seq_guard = ViewSeqGuard::enter(&self.view_seq);
        self.unmap_views_locked(ops, section, &mut state, va_offset, va_end)?;
        self.map_view_locked(
            ops,
            section,
            &mut state,
            va_offset,
            MappedView {
                len,
                paddr_start: paddr_offset,
            },
            &page_protects,
        )
    }

    /// Has the pages of `[va_offset, va_offset + len)` in place before the guest touches them.
    /// `false` when some of them were not readable. `scratch` holds at least `len` bytes.
    pub(crate) fn touch(&self, va_offset: u64, len: u64, scratch: &mut [u8]) -> bool {
        if validate_byte_range(va_offset, len, self.arena_size).is_err() {
            return false;
        }
        match (self.subrange_ptr(va_offset), to_usize(len)) {
            (Ok(ptr), Ok(len)) => touch_pages(ptr, len, scratch),
            _ => false,
        }
    }

    #[cfg(all(test, any(windows, target_os = "linux", target_os = "android")))]
    pub(crate) fn resident_pages(&self, va_offset: u64, len: u64) -> Option<usize> {
        resident_pages(self.subrange_ptr(va_offset).ok()?, to_usize(len).ok()?)
    }

    /// Maps a `view_granularity`-aligned physical DRAM subrange with explicit per-host-page
    /// protections (`page_protects.len() == len / host_page_size`).
    pub(crate) fn map_physical_range_with_protects(
        &self,
        va_offset: u64,
        paddr_offset: u64,
        len: u64,
        page_protects: &[VmProtect],
    ) -> Result<(), OsVmError> {
        #[cfg(test)]
        self.check_injected_vm_failure("map_physical_range_with_protects")?;
        let (ops, section) = self.shared_backing()?;
        let va_end =
            validate_aligned_range(va_offset, len, self.view_granularity, self.arena_size)?;
        let section_len = u64::try_from(section.len())
            .map_err(|_| OsVmError::SizeExceedsAddressSpace { size: u64::MAX })?;
        let _ = validate_aligned_range(paddr_offset, len, self.view_granularity, section_len)?;
        let expected_pages =
            usize::try_from(len.checked_div(self.host_page_size.get()).unwrap_or(0))
                .map_err(|_| OsVmError::SizeExceedsAddressSpace { size: len })?;
        if page_protects.len() != expected_pages {
            return Err(OsVmError::MisalignedRange {
                offset: va_offset,
                len,
                align: self.host_page_size.get(),
            });
        }
        let mut state = self.state.lock().map_err(|_| OsVmError::LockPoisoned)?;
        let _seq_guard = ViewSeqGuard::enter(&self.view_seq);
        self.unmap_views_locked(ops, section, &mut state, va_offset, va_end)?;
        self.map_view_locked(
            ops,
            section,
            &mut state,
            va_offset,
            MappedView {
                len,
                paddr_start: paddr_offset,
            },
            page_protects,
        )
    }

    /// Unmaps any shared-physical views overlapping `[va_offset, va_offset + len)` (aligned to
    /// `view_granularity`), returning that range to `NoAccess` free placeholder(s) while
    /// preserving exact per-host-page protections on any kept split sub-views.
    pub fn unmap_physical_range(&self, va_offset: u64, len: u64) -> Result<(), OsVmError> {
        #[cfg(test)]
        self.check_injected_vm_failure("unmap_physical_range")?;
        let (ops, section) = self.shared_backing()?;
        let va_end =
            validate_aligned_range(va_offset, len, self.view_granularity, self.arena_size)?;
        let mut state = self.state.lock().map_err(|_| OsVmError::LockPoisoned)?;
        let _seq_guard = ViewSeqGuard::enter(&self.view_seq);
        self.unmap_views_locked(ops, section, &mut state, va_offset, va_end)
    }

    /// Shared-physical views overlapping `[va_offset, va_offset + len)`, clipped to it, as
    /// ascending `(va, len, paddr)`.
    #[must_use]
    pub(crate) fn mapped_view_pieces(&self, va_offset: u64, len: u64) -> Vec<(u64, u64, u64)> {
        let end = va_offset.saturating_add(len);
        let Ok(state) = self.state.lock() else {
            return Vec::new();
        };
        views_overlapping(&state.mapped_views, va_offset, end)
            .map(|(view_va, view)| {
                let start = view_va.max(va_offset);
                let stop = view_va.saturating_add(view.len).min(end);
                (
                    start,
                    stop.saturating_sub(start),
                    view.paddr_start
                        .saturating_add(start.saturating_sub(view_va)),
                )
            })
            .collect()
    }

    /// Returns the mapped physical base address for a `view_granularity`-aligned `va_offset`
    /// if the entire `[va_offset, va_offset + view_granularity)` granule is currently backed
    /// by a shared view.
    #[cfg(test)]
    #[must_use]
    pub(crate) fn mapped_paddr_for_granule(&self, va_offset: u64) -> Option<u64> {
        let mut state = self.state.lock().ok()?;
        let (view_va, view) = state.get_view_cached(va_offset, self.view_granularity)?;
        Some(
            view.paddr_start
                .saturating_add(va_offset.saturating_sub(view_va)),
        )
    }

    /// Classifies a CPU fallback access at `va_offset` against the current shared-physical view
    /// mapping and host-page protection state.
    #[must_use]
    pub(crate) fn classify_access(
        &self,
        va_offset: u64,
        len: u64,
        is_write: bool,
    ) -> FastmemAccessCause {
        let span = len.max(1);
        let Some(end_excl) = va_offset.checked_add(span) else {
            return FastmemAccessCause::Unmapped;
        };
        if end_excl > self.arena_size {
            return FastmemAccessCause::Unmapped;
        }
        let end_incl = end_excl.saturating_sub(1);
        let first_gran = va_offset
            .checked_div(self.view_granularity)
            .unwrap_or(0)
            .saturating_mul(self.view_granularity);
        let last_gran = end_incl
            .checked_div(self.view_granularity)
            .unwrap_or(0)
            .saturating_mul(self.view_granularity);
        let Ok(mut state) = self.state.lock() else {
            return FastmemAccessCause::Unmapped;
        };
        let mut gran_va = first_gran;
        while gran_va <= last_gran {
            if state
                .get_view_cached(gran_va, self.view_granularity)
                .is_none()
            {
                return FastmemAccessCause::Unmapped;
            }
            gran_va = gran_va.saturating_add(self.view_granularity);
        }
        let hp_bytes = self.host_page_size.get();
        let first_hp = va_offset.checked_div(hp_bytes).unwrap_or(0);
        let last_hp = end_incl.checked_div(hp_bytes).unwrap_or(0);
        for hp in first_hp..=last_hp {
            #[cfg(windows)]
            let prot = if self.shares_physical_backing() {
                self.subrange_ptr(hp.saturating_mul(hp_bytes))
                    .ok()
                    .and_then(query_os_protect)
                    .unwrap_or(VmProtect::NoAccess)
            } else {
                state.get_prot_cached(hp).unwrap_or(VmProtect::NoAccess)
            };
            #[cfg(not(windows))]
            let prot = state.get_prot_cached(hp).unwrap_or(VmProtect::NoAccess);
            let allowed = if is_write {
                prot == VmProtect::ReadWrite
            } else {
                prot.is_readable()
            };
            if !allowed {
                return FastmemAccessCause::Protected;
            }
        }
        FastmemAccessCause::Marked
    }

    /// Commits a host-page-aligned subrange `[offset, offset + len)` with `protect`
    /// (`ProtectionMirrorOnly` mode).
    pub fn commit_range(&self, offset: u64, len: u64, protect: VmProtect) -> Result<(), OsVmError> {
        let end = validate_aligned_range(offset, len, self.host_page_size.get(), self.arena_size)?;
        let len_usize = to_usize(len)?;
        let ptr = self.subrange_ptr(offset)?;
        let mut state = self.state.lock().map_err(|_| OsVmError::LockPoisoned)?;
        // SAFETY: `[ptr, ptr + len_usize)` is host-page-aligned and strictly within `self.base`.
        unsafe { commit_virtual_range(ptr, len_usize, protect) }?;
        let (start_page, end_page) = self.host_page_indices(offset, end);
        let _ = state.committed_pages.assign(
            start_page,
            end_page.saturating_sub(start_page).saturating_add(1),
            Some(protect),
        );
        state.last_prot_run = None;
        if let Some(pt) = state.page_table.as_ref() {
            if protect == VmProtect::ReadWrite {
                pt.write_byte_range(offset, len, self.base_addr);
                pt.write_ro_byte_range(offset, len, false);
            } else {
                pt.write_ro_byte_range(offset, len, protect == VmProtect::ReadOnly);
                pt.write_byte_range(offset, len, 0);
            }
        }
        Ok(())
    }

    /// Decommits a host-page-aligned subrange `[offset, offset + len)`, returning it to
    /// uncommitted `NoAccess` state (`ProtectionMirrorOnly` mode).
    pub fn uncommit_range(&self, offset: u64, len: u64) -> Result<(), OsVmError> {
        let end = validate_aligned_range(offset, len, self.host_page_size.get(), self.arena_size)?;
        let len_usize = to_usize(len)?;
        let ptr = self.subrange_ptr(offset)?;
        let mut state = self.state.lock().map_err(|_| OsVmError::LockPoisoned)?;
        if let Some(pt) = state.page_table.as_ref() {
            pt.write_byte_range(offset, len, 0);
            pt.write_ro_byte_range(offset, len, false);
        }
        // SAFETY: `[ptr, ptr + len_usize)` is host-page-aligned, strictly within `self.base`, and
        // serialized under `state` with no live Rust references.
        unsafe { uncommit_virtual_range(ptr, len_usize) }?;
        let (start_page, end_page) = self.host_page_indices(offset, end);
        let _ = state.committed_pages.assign(
            start_page,
            end_page.saturating_sub(start_page).saturating_add(1),
            None,
        );
        state.last_prot_run = None;
        Ok(())
    }

    /// Applies OS page protection and software page-table updates to a committed,
    /// host-page-aligned subrange `[sub_offset, sub_offset + sub_len)`.
    fn apply_os_protect_committed(
        &self,
        state: &mut ArenaState,
        sub_offset: u64,
        sub_len: u64,
        protect: VmProtect,
    ) -> Result<(), OsVmError> {
        // Downgrade updates `ro_bitmap` and stores `0` Release BEFORE tightening OS protection so
        // concurrent page-table / ByCause readers observe the new cause immediately; upgrades
        // publish `base_addr` BEFORE clearing `ro_bitmap` AFTER relaxing OS protection so racing
        // faults on `RO -> RW` never see `(pt == 0 && ro == 0)`.
        if protect != VmProtect::ReadWrite
            && let Some(pt) = state.page_table.as_ref()
        {
            pt.write_ro_byte_range(sub_offset, sub_len, protect == VmProtect::ReadOnly);
            pt.write_byte_range(sub_offset, sub_len, 0);
        }
        #[cfg(windows)]
        if self.shares_physical_backing() {
            let sub_end = sub_offset.saturating_add(sub_len);
            // Windows `VirtualProtect` cannot cross separate `MapViewOfFile3` view boundaries.
            for (view_va, view) in views_overlapping(&state.mapped_views, sub_offset, sub_end) {
                let view_end = view_va.saturating_add(view.len);
                let piece_start = sub_offset.max(view_va);
                let piece_end = sub_end.min(view_end);
                let piece_ptr = self.subrange_ptr(piece_start)?;
                let piece_len = to_usize(piece_end.saturating_sub(piece_start))?;
                // SAFETY: `[piece_ptr, piece_ptr + piece_len)` lies within a single live mapped view.
                unsafe { protect_virtual_range(piece_ptr, piece_len, protect) }?;
            }
        } else {
            let len_usize = to_usize(sub_len)?;
            let ptr = self.subrange_ptr(sub_offset)?;
            // SAFETY: `[ptr, ptr + len_usize)` is committed, host-page-aligned, and owned by `self`.
            unsafe { protect_virtual_range(ptr, len_usize, protect) }?;
        }
        #[cfg(any(target_os = "linux", target_os = "android"))]
        {
            let (first, last) =
                self.host_page_indices(sub_offset, sub_offset.saturating_add(sub_len));
            let count = last.saturating_sub(first).saturating_add(1);
            self.hide_code_locked(state, first, count)?;
        }
        #[cfg(unix)]
        {
            let len_usize = to_usize(sub_len)?;
            let ptr = self.subrange_ptr(sub_offset)?;
            // SAFETY: `[ptr, ptr + len_usize)` is committed/mapped, host-page-aligned, and owned
            // by `self`.
            unsafe { protect_virtual_range(ptr, len_usize, protect) }?;
        }
        if protect == VmProtect::ReadWrite
            && let Some(pt) = state.page_table.as_ref()
        {
            pt.write_byte_range(sub_offset, sub_len, self.base_addr);
            pt.write_ro_byte_range(sub_offset, sub_len, false);
        }
        Ok(())
    }

    /// Fast-path OS page protection for shared-physical arenas where the caller
    /// (`HostPageProtectionTable`) already filtered redundant transitions.
    ///
    /// On Windows, executes `VirtualProtect` without acquiring `self.state` when the range lies
    /// inside a single live mapped view and no concurrent map/unmap split is active (`view_seq`
    /// seqlock). Falls back to `self.state` + view splitting on multi-view/placeholder boundaries
    /// or concurrent split. Returns `Ok(true)` if at least one mapped page was protected.
    pub(crate) fn protect_shared_unlocked(
        &self,
        offset: u64,
        len: u64,
        protect: VmProtect,
    ) -> Result<bool, OsVmError> {
        #[cfg(test)]
        self.check_injected_vm_failure("protect_range")?;
        let page_size = self.host_page_size.get();
        let end = validate_aligned_range(offset, len, page_size, self.arena_size)?;
        // Downgrade zeroes software page-table entries BEFORE tightening OS protection.
        if protect != VmProtect::ReadWrite {
            if protect == VmProtect::NoAccess {
                self.write_ro_bitmap_range_lockfree(offset, len, false);
            }
            self.write_page_table_range_lockfree(offset, len, 0);
        }
        #[cfg(windows)]
        {
            let seq = self.view_seq.load(Ordering::SeqCst);
            if (seq & 1) == 0 {
                if protect == VmProtect::ReadOnly {
                    self.write_ro_bitmap_range_lockfree(offset, len, true);
                }
                let ptr = self.subrange_ptr(offset)?;
                let len_usize = to_usize(len)?;
                // SAFETY: `offset..offset+len` is validated host-page-aligned within `self.base`.
                // Windows `VirtualProtect` succeeds iff the entire subrange lies within a single
                // committed mapped view (returning an error on placeholders or view boundaries).
                if unsafe { protect_virtual_range(ptr, len_usize, protect) }.is_ok() {
                    std::sync::atomic::fence(Ordering::SeqCst);
                    if self.view_seq.load(Ordering::SeqCst) == seq {
                        if protect == VmProtect::ReadWrite {
                            self.write_page_table_range_lockfree(offset, len, self.base_addr);
                            self.write_ro_bitmap_range_lockfree(offset, len, false);
                        }
                        return Ok(true);
                    }
                }
            }
            let state = self.state.lock().map_err(|_| OsVmError::LockPoisoned)?;
            if protect == VmProtect::ReadOnly {
                // Clear any speculative RO bits across unmapped gaps before marking live pieces.
                self.write_ro_bitmap_range_lockfree(offset, len, false);
            }
            let mut any = false;
            for (view_va, view) in views_overlapping(&state.mapped_views, offset, end) {
                let piece_start = offset.max(view_va);
                let piece_end = end.min(view_va.saturating_add(view.len));
                let piece_len = piece_end.saturating_sub(piece_start);
                if piece_len == 0 {
                    continue;
                }
                if protect == VmProtect::ReadOnly {
                    self.write_ro_bitmap_range_lockfree(piece_start, piece_len, true);
                }
                let piece_ptr = self.subrange_ptr(piece_start)?;
                let piece_len_usize = to_usize(piece_len)?;
                // SAFETY: `[piece_ptr, piece_ptr + piece_len_usize)` lies within one live mapped view.
                unsafe { protect_virtual_range(piece_ptr, piece_len_usize, protect) }?;
                if protect == VmProtect::ReadWrite {
                    self.write_page_table_range_lockfree(piece_start, piece_len, self.base_addr);
                    self.write_ro_bitmap_range_lockfree(piece_start, piece_len, false);
                }
                any = true;
            }
            Ok(any)
        }
        #[cfg(unix)]
        {
            let mut state = self.state.lock().map_err(|_| OsVmError::LockPoisoned)?;
            let mut any = false;
            let pieces: Vec<(u64, u64)> = views_overlapping(&state.mapped_views, offset, end)
                .filter_map(|(view_va, view)| {
                    let s = offset.max(view_va);
                    let e = end.min(view_va.saturating_add(view.len));
                    (e > s).then_some((s, e.saturating_sub(s)))
                })
                .collect();
            for (piece_start, piece_len) in pieces {
                if protect == VmProtect::ReadOnly {
                    self.write_ro_bitmap_range_lockfree(piece_start, piece_len, true);
                }
                let piece_ptr = self.subrange_ptr(piece_start)?;
                let piece_len_usize = to_usize(piece_len)?;
                // SAFETY: `[piece_ptr, piece_ptr + piece_len_usize)` is a live mapped view owned by `self`.
                unsafe { protect_virtual_range(piece_ptr, piece_len_usize, protect) }?;
                let (sp, ep) =
                    self.host_page_indices(piece_start, piece_start.saturating_add(piece_len));
                let cnt = ep.saturating_sub(sp).saturating_add(1);
                if cnt == 1 {
                    let _ = state.committed_pages.set_single(sp, Some(protect));
                } else {
                    let _ = state.committed_pages.assign(sp, cnt, Some(protect));
                }
                if protect == VmProtect::ReadWrite {
                    self.write_page_table_range_lockfree(piece_start, piece_len, self.base_addr);
                    self.write_ro_bitmap_range_lockfree(piece_start, piece_len, false);
                }
                any = true;
            }
            if any {
                state.last_prot_run = None;
            }
            Ok(any)
        }
    }

    /// Updates OS page protection on a committed or mapped host-page-aligned subrange
    /// `[offset, offset + len)`.
    pub fn protect_range(
        &self,
        offset: u64,
        len: u64,
        protect: VmProtect,
    ) -> Result<(), OsVmError> {
        #[cfg(test)]
        self.check_injected_vm_failure("protect_range")?;
        let page_size = self.host_page_size.get();
        let end = validate_aligned_range(offset, len, page_size, self.arena_size)?;
        let mut state = self.state.lock().map_err(|_| OsVmError::LockPoisoned)?;
        let (start_page, end_page) = self.host_page_indices(offset, end);
        let page_count = end_page.saturating_sub(start_page).saturating_add(1);
        let range_end_page = start_page.saturating_add(page_count);

        // Single-run fast path: checks `last_prot_run` then `committed_pages.get_run` to skip
        // `pieces()` allocation, redundant `VirtualProtect` syscalls, and B-tree mutations when
        // the range already holds `protect` (or update in O(1) alloc via `set_single`).
        let uniform_run = if let Some((run_start, run_len, run_prot)) = state.last_prot_run
            && start_page >= run_start
            && range_end_page <= run_start.saturating_add(run_len)
        {
            Some((run_start, run_len, run_prot))
        } else if let Some((run_start, run_len, &run_prot)) =
            state.committed_pages.get_run(start_page)
            && range_end_page <= run_start.saturating_add(run_len)
        {
            Some((run_start, run_len, run_prot))
        } else {
            None
        };
        if let Some((run_start, run_len, run_prot)) = uniform_run {
            if run_prot == protect {
                state.last_prot_run = Some((run_start, run_len, run_prot));
                return Ok(());
            }
            self.apply_os_protect_committed(&mut state, offset, len, protect)?;
            if page_count == 1 {
                let _ = state.committed_pages.set_single(start_page, Some(protect));
            } else {
                let _ = state
                    .committed_pages
                    .assign(start_page, page_count, Some(protect));
            }
            state.last_prot_run = Some((start_page, page_count, protect));
            return Ok(());
        }

        // Multi-run path: verify committedness and bound a single OS protect call to the minimal
        // `[first_diff_page, last_diff_end)` subrange that actually changes protection.
        let pieces = state.committed_pages.pieces(start_page, page_count);
        let mut diff_start = u64::MAX;
        let mut diff_end = 0_u64;
        for &(p_start, p_len, p_prot) in &pieces {
            let Some(cur_prot) = p_prot else {
                return Err(OsVmError::UncommittedRange { offset, len });
            };
            if cur_prot != protect {
                diff_start = diff_start.min(p_start);
                diff_end = diff_end.max(p_start.saturating_add(p_len));
            }
        }
        if diff_start >= diff_end {
            return Ok(());
        }
        let sub_offset = diff_start.saturating_mul(page_size);
        let sub_len = diff_end.saturating_sub(diff_start).saturating_mul(page_size);
        self.apply_os_protect_committed(&mut state, sub_offset, sub_len, protect)?;
        let diff_pages = diff_end.saturating_sub(diff_start);
        if diff_pages == 1 {
            let _ = state.committed_pages.set_single(diff_start, Some(protect));
        } else {
            let _ = state
                .committed_pages
                .assign(diff_start, diff_pages, Some(protect));
        }
        state.last_prot_run = Some((start_page, page_count, protect));
        Ok(())
    }

    /// Protection of a committed host page. Windows says it of a shared view: there
    /// [`Self::protect_shared_unlocked`] changes it without telling `state`.
    fn committed_protect(&self, state: &ArenaState, page: u64) -> Option<VmProtect> {
        let kept = state.committed_pages.get(page)?;
        #[cfg(windows)]
        if self.shares_physical_backing() {
            let at = page.checked_mul(self.host_page_size.get())?;
            return self.subrange_ptr(at).ok().and_then(query_os_protect);
        }
        Some(kept)
    }

    /// Reads bytes from a committed/mapped, readable subrange `[offset, offset + dst.len())`.
    ///
    /// Uses `AtomicU8` with `Ordering::Relaxed` to remain free of Rust data-race UB when fastmem
    /// pages are concurrently accessible to guest JIT code (`PRINCIPLES.md`).
    pub fn read_committed(&self, offset: u64, dst: &mut [u8]) -> Result<(), OsVmError> {
        let len = u64::try_from(dst.len())
            .map_err(|_| OsVmError::SizeExceedsAddressSpace { size: u64::MAX })?;
        let end = validate_byte_range(offset, len, self.arena_size)?;
        if dst.is_empty() {
            return Ok(());
        }
        let ptr = self.subrange_ptr(offset)?;
        let state = self.state.lock().map_err(|_| OsVmError::LockPoisoned)?;
        let (start_page, end_page) = self.host_page_indices(offset, end);
        for page in start_page..=end_page {
            let Some(prot) = self.committed_protect(&state, page) else {
                return Err(OsVmError::UncommittedRange { offset, len });
            };
            if !prot.is_readable() {
                return Err(OsVmError::ProtectionViolation { offset, len });
            }
        }
        // SAFETY: Every host page overlapping `[ptr, ptr + dst.len())` is verified committed and
        // readable under `state`, and `AtomicU8` has alignment 1.
        let src = unsafe { slice::from_raw_parts(ptr.as_ptr().cast::<AtomicU8>(), dst.len()) };
        for (out, byte) in dst.iter_mut().zip(src.iter()) {
            *out = byte.load(Ordering::Relaxed);
        }
        Ok(())
    }

    /// Writes bytes into a committed/mapped, writable subrange `[offset, offset + src.len())`.
    ///
    /// Uses `AtomicU8` with `Ordering::Relaxed` to remain free of Rust data-race UB when fastmem
    /// pages are concurrently accessible to guest JIT code (`PRINCIPLES.md`).
    pub fn write_committed(&self, offset: u64, src: &[u8]) -> Result<(), OsVmError> {
        let len = u64::try_from(src.len())
            .map_err(|_| OsVmError::SizeExceedsAddressSpace { size: u64::MAX })?;
        let end = validate_byte_range(offset, len, self.arena_size)?;
        if src.is_empty() {
            return Ok(());
        }
        let ptr = self.subrange_ptr(offset)?;
        let state = self.state.lock().map_err(|_| OsVmError::LockPoisoned)?;
        let (start_page, end_page) = self.host_page_indices(offset, end);
        for page in start_page..=end_page {
            let Some(prot) = self.committed_protect(&state, page) else {
                return Err(OsVmError::UncommittedRange { offset, len });
            };
            if !prot.is_writable() {
                return Err(OsVmError::ProtectionViolation { offset, len });
            }
        }
        // SAFETY: Every host page overlapping `[ptr, ptr + src.len())` is verified committed and
        // writable under `state`, and `AtomicU8` has alignment 1.
        let dst = unsafe { slice::from_raw_parts(ptr.as_ptr().cast::<AtomicU8>(), src.len()) };
        for (slot, &byte) in dst.iter().zip(src.iter()) {
            slot.store(byte, Ordering::Relaxed);
        }
        Ok(())
    }
}

impl Drop for FastmemArena {
    fn drop(&mut self) {
        LIVE_ARENA_COUNT.fetch_sub(1, Ordering::Relaxed);
        let Ok(size_usize) = to_usize(self.arena_size.saturating_sub(self.first_addr)) else {
            ARENA_RELEASE_FAILURES.fetch_add(1, Ordering::Relaxed);
            return;
        };
        if self.shares_physical_backing() {
            let Some(ops) = self.placeholder_ops else {
                ARENA_RELEASE_FAILURES.fetch_add(1, Ordering::Relaxed);
                return;
            };
            let base = self.base;
            let arena_size = self.arena_size;
            let state = match self.state.get_mut() {
                Ok(s) => s,
                Err(poisoned) => poisoned.into_inner(),
            };
            if let Some(pt) = state.page_table.take() {
                // SAFETY: `pt.ptr` and `pt.ro_ptr` were returned by `alloc_committed_zero_range`
                // and all cores owning this `Arc<FastmemArena>` have already been destroyed.
                if unsafe { release_virtual_range(pt.ptr.cast::<u8>(), pt.byte_len) }.is_err() {
                    ARENA_RELEASE_FAILURES.fetch_add(1, Ordering::Relaxed);
                }
                if unsafe { release_virtual_range(pt.ro_ptr.cast::<u8>(), pt.ro_byte_len) }.is_err()
                {
                    ARENA_RELEASE_FAILURES.fetch_add(1, Ordering::Relaxed);
                }
            }
            self.page_table_ptr
                .store(std::ptr::null_mut(), Ordering::Release);
            self.ro_bitmap_ptr
                .store(std::ptr::null_mut(), Ordering::Release);
            #[cfg(windows)]
            {
                let had_views = !state.mapped_views.is_empty();
                let single_full_view = state
                    .mapped_views
                    .get(&0)
                    .is_some_and(|v| v.len == arena_size);
                for (&view_va, &view) in &state.mapped_views {
                    if let (Ok(off_usize), Ok(len_usize)) = (to_usize(view_va), to_usize(view.len))
                        // SAFETY: `view_va < arena_size`, so `base + off_usize` lies within the
                        // live reservation owned by `self`.
                        && let Some(ptr) = NonNull::new(unsafe { base.as_ptr().add(off_usize) })
                    {
                        // SAFETY: `ptr` is the exact base of a live view owned by `self`.
                        if unsafe { ops.unmap_section_view(ptr, len_usize) }.is_err() {
                            ARENA_RELEASE_FAILURES.fetch_add(1, Ordering::Relaxed);
                        }
                    } else {
                        ARENA_RELEASE_FAILURES.fetch_add(1, Ordering::Relaxed);
                    }
                }
                if had_views && !single_full_view {
                    // SAFETY: All views have been unmapped into placeholders spanning `[0, arena_size)`.
                    if unsafe { PlaceholderOps::coalesce_placeholders(base, size_usize) }.is_err() {
                        ARENA_RELEASE_FAILURES.fetch_add(1, Ordering::Relaxed);
                    }
                }
            }
            #[cfg(unix)]
            let _ = (ops, arena_size, state);
            // SAFETY: `base` was returned by `reserve_placeholder_range` and all views have been
            // unmapped and coalesced above (on Windows) or are unmapped atomically by `munmap`
            // (on Unix).
            if unsafe { PlaceholderOps::release_placeholder_range(base, size_usize) }.is_err() {
                ARENA_RELEASE_FAILURES.fetch_add(1, Ordering::Relaxed);
            }
        } else {
            // SAFETY: `self.base` and `size_usize` were obtained from `reserve_virtual_range` in
            // `FastmemArena::new` and are released exactly once on drop.
            if unsafe { release_virtual_range(self.base, size_usize) }.is_err() {
                ARENA_RELEASE_FAILURES.fetch_add(1, Ordering::Relaxed);
            }
        }
    }
}

/// Host page protection transition emitted only when the effective protection of a host page
/// actually changes (`f48984e9`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct HostPageTransition {
    /// Host page whose effective OS protection changed.
    pub host_page_index: HostPageIndex,
    /// Previous effective protection of `host_page_index`.
    pub old_protect: VmProtect,
    /// New effective protection of `host_page_index`.
    pub new_protect: VmProtect,
}

/// A run of host pages whose effective protection changes uniformly from `old_protect` to
/// `new_protect`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct HostPageRangeTransition {
    /// First host page of the run.
    pub first: HostPageIndex,
    /// Number of host pages in the run.
    pub count: u64,
    /// Previous effective protection of every page of the run.
    pub old_protect: VmProtect,
    /// New effective protection of every page of the run.
    pub new_protect: VmProtect,
}

impl RunValue for VmProtect {
    fn advance(&self, _n: u64) -> Self {
        *self
    }
}

/// A run of guest subpages `(first, count, protection)`, `None` when unmapped.
pub type SubpageProtectionRun = (PageIndex, u64, Option<VmProtect>);

/// Appends `(first, count, protect)`, extending the last run when it continues with the same
/// protection.
fn push_protect_run(
    out: &mut Vec<(u64, u64, VmProtect)>,
    first: u64,
    count: u64,
    protect: VmProtect,
) {
    if count == 0 {
        return;
    }
    if let Some(last) = out.last_mut()
        && last.0.saturating_add(last.1) == first
        && last.2 == protect
    {
        last.1 = last.1.saturating_add(count);
    } else {
        out.push((first, count, protect));
    }
}

/// Pure subpage permission aggregator for host page sizes `>= GUEST_PAGE_SIZE` (`4 KiB`, `16 KiB`,
/// `64 KiB` — `f48984e9`, `D20`).
///
/// The effective protection of a host page is the most restrictive protection across all
/// `host_page_size / GUEST_PAGE_SIZE` guest 4 KiB subpages, where any unmapped subpage counts as
/// `NoAccess` (partial host pages on `> 4 KiB` hosts always remain `NoAccess`; when all subpages
/// are mapped, any `NoAccess` dominates `ReadOnly`, which dominates `ReadWrite`). Transitions are
/// emitted only when the effective protection changes. Subpage protections are kept as runs, so
/// a range update costs its number of runs, not its number of pages.
#[derive(Debug, Clone)]
pub struct HostPageProtectionTable {
    host_page_size: HostPageSize,
    subpages: RunMap<VmProtect>,
}

impl HostPageProtectionTable {
    /// Creates an empty protection table for the given runtime-probed [`HostPageSize`].
    #[must_use]
    pub fn new(host_page_size: HostPageSize) -> Self {
        Self {
            host_page_size,
            subpages: RunMap::new(),
        }
    }

    fn subpages_per_host_page(&self) -> u64 {
        self.host_page_size.guest_pages_per_host_page().max(1)
    }

    /// Returns the [`HostPageSize`] governing subpage-to-host-page grouping.
    #[must_use]
    pub const fn host_page_size(&self) -> HostPageSize {
        self.host_page_size
    }

    /// Returns the number of host pages currently containing at least one mapped guest subpage.
    #[must_use]
    pub fn tracked_host_pages(&self) -> usize {
        let per = self.subpages_per_host_page();
        let mut count = 0_u64;
        let mut covered_end = 0_u64;
        for (start, len, _) in self.subpages.iter() {
            let first = start.checked_div(per).unwrap_or(0).max(covered_end);
            let end = start.saturating_add(len).div_ceil(per);
            count = count.saturating_add(end.saturating_sub(first));
            covered_end = covered_end.max(end);
        }
        usize::try_from(count).unwrap_or(usize::MAX)
    }

    /// Returns the current effective protection of `host_page` (`NoAccess` if no subpages are
    /// mapped).
    #[must_use]
    pub fn effective_protection(&self, host_page: HostPageIndex) -> VmProtect {
        self.effective_runs(host_page.get(), 1)
            .first()
            .map_or(VmProtect::NoAccess, |r| r.2)
    }

    /// Effective protections of host pages `[first, first + count)` as maximal runs.
    #[must_use]
    pub fn effective_protection_runs(
        &self,
        first: HostPageIndex,
        count: u64,
    ) -> Vec<(HostPageIndex, u64, VmProtect)> {
        self.effective_runs(first.get(), count)
            .into_iter()
            .map(|(p, n, prot)| (HostPageIndex::new(p), n, prot))
            .collect()
    }

    fn effective_runs(&self, first: u64, count: u64) -> Vec<(u64, u64, VmProtect)> {
        let per = self.subpages_per_host_page();
        let mut out = Vec::new();
        let start = first.saturating_mul(per);
        let len = count.saturating_mul(per);
        // Host page being folded across pieces, with the most restrictive protection so far.
        let mut pending: Option<(u64, VmProtect)> = None;
        for (piece_start, piece_len, value) in self.subpages.pieces(start, len) {
            let protect = value.unwrap_or(VmProtect::NoAccess);
            let piece_end = piece_start.saturating_add(piece_len);
            let mut cursor = piece_start;
            while cursor < piece_end {
                let host_page = cursor.checked_div(per).unwrap_or(0);
                let host_end = host_page.saturating_add(1).saturating_mul(per);
                if cursor.is_multiple_of(per) && piece_end >= host_end {
                    let whole = piece_end
                        .saturating_sub(cursor)
                        .checked_div(per)
                        .unwrap_or(0);
                    push_protect_run(&mut out, host_page, whole, protect);
                    cursor = cursor.saturating_add(whole.saturating_mul(per));
                } else {
                    let folded = pending
                        .filter(|&(page, _)| page == host_page)
                        .map_or(protect, |(_, acc)| acc.most_restrictive(protect));
                    cursor = piece_end.min(host_end);
                    if cursor == host_end {
                        push_protect_run(&mut out, host_page, 1, folded);
                        pending = None;
                    } else {
                        pending = Some((host_page, folded));
                    }
                }
            }
        }
        out
    }

    /// Returns the currently tracked protection of `guest_page`, or `None` if unmapped.
    #[must_use]
    pub fn subpage_protection(&self, guest_page: PageIndex) -> Option<VmProtect> {
        self.subpages.get(guest_page.get())
    }

    /// Tracked protections of guest pages `[start, start + count)` as maximal pieces, `None`
    /// for unmapped pages.
    #[must_use]
    pub fn subpage_protection_runs(
        &self,
        start: PageIndex,
        count: u64,
    ) -> Vec<(PageIndex, u64, Option<VmProtect>)> {
        self.subpages
            .pieces(start.get(), count)
            .into_iter()
            .map(|(p, n, prot)| (PageIndex::new(p), n, prot))
            .collect()
    }

    /// Maps (`Some`) or unmaps (`None`) guest pages `[start, start + count)`, returning the host
    /// page runs whose effective protection changed and the pieces the range held before.
    pub fn set_range(
        &mut self,
        start: PageIndex,
        count: u64,
        protect: Option<VmProtect>,
    ) -> (Vec<HostPageRangeTransition>, Vec<SubpageProtectionRun>) {
        if count == 0 {
            return (Vec::new(), Vec::new());
        }
        let per = self.subpages_per_host_page();
        if per == 1 {
            if self
                .subpages
                .is_uniform(start.get(), count, protect.as_ref())
            {
                return (Vec::new(), vec![(start, count, protect)]);
            }
            let old_raw = self.subpages.assign(start.get(), count, protect);
            let new_prot = protect.unwrap_or(VmProtect::NoAccess);
            let mut transitions: Vec<HostPageRangeTransition> = Vec::new();
            let mut old: Vec<SubpageProtectionRun> = Vec::with_capacity(old_raw.len());
            for (p, n, old_opt) in old_raw {
                let old_prot = old_opt.unwrap_or(VmProtect::NoAccess);
                if old_prot != new_prot {
                    if let Some(last) = transitions.last_mut()
                        && last.first.get().saturating_add(last.count) == p
                        && last.old_protect == old_prot
                        && last.new_protect == new_prot
                    {
                        last.count = last.count.saturating_add(n);
                    } else {
                        transitions.push(HostPageRangeTransition {
                            first: HostPageIndex::new(p),
                            count: n,
                            old_protect: old_prot,
                            new_protect: new_prot,
                        });
                    }
                }
                old.push((PageIndex::new(p), n, old_opt));
            }
            return (transitions, old);
        }
        let first_host = start.get().checked_div(per).unwrap_or(0);
        let end_host = start.get().saturating_add(count).div_ceil(per);
        let host_count = end_host.saturating_sub(first_host);
        let before = self.effective_runs(first_host, host_count);
        let old = self.subpages.assign(start.get(), count, protect);
        let after = self.effective_runs(first_host, host_count);
        let old = old
            .into_iter()
            .map(|(p, n, prot)| (PageIndex::new(p), n, prot))
            .collect();
        (diff_protect_runs(&before, &after), old)
    }

    /// Updates `[start, start + count)` and appends only changed host-page protection transitions
    /// to `out` (avoiding `old` vector allocation on 4 KiB hosts).
    pub fn set_range_transitions_into(
        &mut self,
        start: PageIndex,
        count: u64,
        protect: Option<VmProtect>,
        out: &mut Vec<HostPageRangeTransition>,
    ) {
        if count == 0 {
            return;
        }
        let per = self.subpages_per_host_page();
        if per == 1 {
            if self
                .subpages
                .is_uniform(start.get(), count, protect.as_ref())
            {
                return;
            }
            let new_prot = protect.unwrap_or(VmProtect::NoAccess);
            let old_raw = self.subpages.assign(start.get(), count, protect);
            for (p, n, old_opt) in old_raw {
                let old_prot = old_opt.unwrap_or(VmProtect::NoAccess);
                if old_prot != new_prot {
                    if let Some(last) = out.last_mut()
                        && last.first.get().saturating_add(last.count) == p
                        && last.old_protect == old_prot
                        && last.new_protect == new_prot
                    {
                        last.count = last.count.saturating_add(n);
                    } else {
                        out.push(HostPageRangeTransition {
                            first: HostPageIndex::new(p),
                            count: n,
                            old_protect: old_prot,
                            new_protect: new_prot,
                        });
                    }
                }
            }
            return;
        }
        let (transitions, _) = self.set_range(start, count, protect);
        out.extend(transitions);
    }

    fn single_transition(
        &mut self,
        guest_page: PageIndex,
        protect: Option<VmProtect>,
    ) -> Option<HostPageTransition> {
        if self.subpages_per_host_page() == 1 {
            let Replaced(old_opt) = self.subpages.set_single(guest_page.get(), protect)?;
            let old_protect = old_opt.unwrap_or(VmProtect::NoAccess);
            let new_protect = protect.unwrap_or(VmProtect::NoAccess);
            return (old_protect != new_protect).then_some(HostPageTransition {
                host_page_index: HostPageIndex::new(guest_page.get()),
                old_protect,
                new_protect,
            });
        }
        let (transitions, _) = self.set_range(guest_page, 1, protect);
        transitions.first().map(|t| HostPageTransition {
            host_page_index: t.first,
            old_protect: t.old_protect,
            new_protect: t.new_protect,
        })
    }

    /// Maps or updates the protection of a 4 KiB `guest_page`, returning `Some(transition)` only
    /// if the containing host page's effective protection changed.
    pub fn set_subpage_protection(
        &mut self,
        guest_page: PageIndex,
        protect: VmProtect,
    ) -> Option<HostPageTransition> {
        self.single_transition(guest_page, Some(protect))
    }

    /// Maps or updates a 4 KiB `guest_page` from logical [`GuestPagePerms`].
    pub fn set_subpage_perms(
        &mut self,
        guest_page: PageIndex,
        perms: GuestPagePerms,
    ) -> Option<HostPageTransition> {
        self.set_subpage_protection(guest_page, VmProtect::from_guest_perms(perms))
    }

    /// Unmaps a 4 KiB `guest_page`, returning `Some(transition)` only if the containing host
    /// page's effective protection changed.
    pub fn unmap_subpage(&mut self, guest_page: PageIndex) -> Option<HostPageTransition> {
        self.subpage_protection(guest_page)?;
        self.single_transition(guest_page, None)
    }

    /// Clears all tracked subpage entries and returns the runs of host pages whose effective
    /// protection was readable or writable before clearing (`D21`).
    pub fn clear_and_drain_active_runs(&mut self) -> Vec<(HostPageIndex, u64)> {
        let per = self.subpages_per_host_page();
        let end = self
            .subpages
            .iter()
            .last()
            .map_or(0, |(start, len, _)| start.saturating_add(len).div_ceil(per));
        // Holes read `NoAccess`, so one pass from page 0 finds every active run.
        let mut active: Vec<(HostPageIndex, u64)> = Vec::new();
        for (page, count, protect) in self.effective_runs(0, end) {
            if protect == VmProtect::NoAccess {
                continue;
            }
            match active.last_mut() {
                Some(last) if last.0.get().saturating_add(last.1) == page => {
                    last.1 = last.1.saturating_add(count);
                }
                _ => active.push((HostPageIndex::new(page), count)),
            }
        }
        self.subpages.clear();
        active
    }

    /// Clears all tracked subpage entries and returns the host pages whose effective protection
    /// was readable or writable before clearing (`D21`).
    pub fn clear_and_drain_active_pages(&mut self) -> Vec<HostPageIndex> {
        self.clear_and_drain_active_runs()
            .into_iter()
            .flat_map(|(first, count)| {
                (first.get()..first.get().saturating_add(count)).map(HostPageIndex::new)
            })
            .collect()
    }
}

/// Runs where two effective-protection run lists over the same host pages differ.
///
/// Both lists are contiguous and coalesced, so every boundary of either list changes the
/// `(old, new)` pair and each differing span is already maximal.
fn diff_protect_runs(
    before: &[(u64, u64, VmProtect)],
    after: &[(u64, u64, VmProtect)],
) -> Vec<HostPageRangeTransition> {
    let mut out = Vec::new();
    let (mut i, mut j) = (0_usize, 0_usize);
    let mut cursor = before.first().map_or(0, |b| b.0);
    while let (Some(&(b_first, b_count, b_prot)), Some(&(a_first, a_count, a_prot))) =
        (before.get(i), after.get(j))
    {
        let b_end = b_first.saturating_add(b_count);
        let a_end = a_first.saturating_add(a_count);
        let end = b_end.min(a_end);
        if b_prot != a_prot {
            out.push(HostPageRangeTransition {
                first: HostPageIndex::new(cursor),
                count: end.saturating_sub(cursor),
                old_protect: b_prot,
                new_protect: a_prot,
            });
        }
        cursor = end;
        if b_end == end {
            i = i.saturating_add(1);
        }
        if a_end == end {
            j = j.saturating_add(1);
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::device_memory::DeviceMemory;
    use crate::os_vm::{probe_allocation_granularity, probe_host_page_size};
    use viberden_types::ByteLen;

    #[test]
    fn views_overlapping_yields_left_reach_inner_and_skips_touching_and_empty_ranges() {
        let view = |len, paddr_start| MappedView { len, paddr_start };
        // A = [0x00, 0x20) touches the range only at its start; B = [0x20, 0x40) reaches in from
        // the left; C = [0x50, 0x60) is inside; D = [0x80, 0x90) starts exactly at the end.
        let views: BTreeMap<u64, MappedView> = [
            (0x00, view(0x20, 0x100)),
            (0x20, view(0x20, 0x200)),
            (0x50, view(0x10, 0x300)),
            (0x80, view(0x10, 0x400)),
        ]
        .into_iter()
        .collect();
        let vas = |start, end| {
            views_overlapping(&views, start, end)
                .map(|(va, _)| va)
                .collect::<Vec<_>>()
        };
        assert_eq!(vas(0x30, 0x80), [0x20, 0x50]);
        assert_eq!(
            views_overlapping(&views, 0x30, 0x80).next(),
            Some((0x20, view(0x20, 0x200)))
        );
        // A range starting exactly at a view's end does not include that view.
        assert_eq!(vas(0x40, 0x81), [0x50, 0x80]);
        // A range starting on a view's first byte includes it once, not as a left neighbour.
        assert_eq!(vas(0x50, 0x51), [0x50]);
        assert_eq!(vas(0x00, u64::MAX), [0x00, 0x20, 0x50, 0x80]);
        assert_eq!(vas(0x60, 0x80), Vec::<u64>::new());
        assert_eq!(vas(0x30, 0x30), Vec::<u64>::new());
        assert_eq!(vas(0x58, 0x30), Vec::<u64>::new());
    }

    #[test]
    fn unmap_views_range_scan_handles_left_overlap_inner_exact_end_and_empty_range() {
        let hp = probe_host_page_size().unwrap();
        let gran = probe_allocation_granularity().unwrap().max(hp.get());
        let dram_bytes = ByteLen::new(gran.saturating_mul(6));
        let (_dev_mem, arena) = DeviceMemory::new_shared_with_fastmem(dram_bytes, hp, 24).unwrap();

        // Map three disjoint views:
        //   A = [0, 2*gran)       (overlaps [gran, 4*gran) from the left)
        //   B = [2*gran, 3*gran)  (strictly inside [gran, 4*gran))
        //   C = [4*gran, 5*gran)  (starts at exact unmap_end; must stay mapped)
        arena
            .map_physical_range(0, 0, gran.saturating_mul(2), VmProtect::ReadWrite)
            .unwrap();
        arena
            .map_physical_range(
                gran.saturating_mul(2),
                gran.saturating_mul(2),
                gran,
                VmProtect::ReadWrite,
            )
            .unwrap();
        arena
            .map_physical_range(
                gran.saturating_mul(4),
                gran.saturating_mul(4),
                gran,
                VmProtect::ReadWrite,
            )
            .unwrap();

        // Write distinct markers to A[0], A[gran], B, C.
        arena.write_committed(0, &[0xA0; 4]).unwrap();
        arena.write_committed(gran, &[0xA1; 4]).unwrap();
        arena
            .write_committed(gran.saturating_mul(2), &[0xB0; 4])
            .unwrap();
        arena
            .write_committed(gran.saturating_mul(4), &[0xC0; 4])
            .unwrap();

        // Unmap [gran, 4*gran): trims A to [0, gran), removes B, preserves C.
        arena
            .unmap_physical_range(gran, gran.saturating_mul(3))
            .unwrap();

        let mut buf = [0u8; 4];
        arena.read_committed(0, &mut buf).unwrap();
        assert_eq!(buf, [0xA0; 4]);
        arena
            .read_committed(gran.saturating_mul(4), &mut buf)
            .unwrap();
        assert_eq!(buf, [0xC0; 4]);
        assert!(arena.read_committed(gran, &mut buf).is_err());
        assert!(
            arena
                .read_committed(gran.saturating_mul(2), &mut buf)
                .is_err()
        );

        // Unmap [2*gran, 3*gran) when nearest left view A=[0, gran) ends strictly before unmap_start:
        // must NOT touch A or C.
        arena
            .unmap_physical_range(gran.saturating_mul(2), gran)
            .unwrap();
        arena.read_committed(0, &mut buf).unwrap();
        assert_eq!(buf, [0xA0; 4]);
        arena
            .read_committed(gran.saturating_mul(4), &mut buf)
            .unwrap();
        assert_eq!(buf, [0xC0; 4]);

        // Direct guard check: empty or inverted range in unmap_views_locked returns Ok(()) without panic.
        let ops = arena.placeholder_ops.unwrap();
        let section = arena.section.as_ref().unwrap();
        let mut state = arena.state.lock().unwrap();
        arena
            .unmap_views_locked(ops, section, &mut state, gran, gran)
            .unwrap();
        arena
            .unmap_views_locked(ops, section, &mut state, gran.saturating_mul(2), gran)
            .unwrap();
        assert_eq!(state.mapped_views.len(), 2);
        drop(state);
        // A view ending exactly where a query starts contributes nothing.
        assert_eq!(arena.mapped_view_pieces(gran, gran.saturating_mul(3)), []);
        assert_eq!(
            arena.mapped_view_pieces(gran / 2, gran.saturating_mul(4)),
            [
                (gran / 2, gran / 2, gran / 2),
                (gran.saturating_mul(4), gran / 2, gran.saturating_mul(4)),
            ]
        );
    }

    #[test]
    fn protection_table_range_updates_emit_runs_and_fold_partial_host_pages() {
        // 4 KiB host pages: a 2.5M-page range is one run and one transition.
        let mut tbl = HostPageProtectionTable::new(HostPageSize::new(4096).unwrap());
        let (tr, old) = tbl.set_range(PageIndex::new(16), 2_510_848, Some(VmProtect::ReadWrite));
        assert_eq!(old, [(PageIndex::new(16), 2_510_848, None)]);
        assert_eq!(
            tr,
            [HostPageRangeTransition {
                first: HostPageIndex::new(16),
                count: 2_510_848,
                old_protect: VmProtect::NoAccess,
                new_protect: VmProtect::ReadWrite,
            }]
        );
        assert_eq!(tbl.tracked_host_pages(), 2_510_848);
        // Arming a middle page reports just that page; re-setting the same value reports nothing.
        let (tr, _) = tbl.set_range(PageIndex::new(100), 1, Some(VmProtect::ReadOnly));
        assert_eq!(
            tr,
            [HostPageRangeTransition {
                first: HostPageIndex::new(100),
                count: 1,
                old_protect: VmProtect::ReadWrite,
                new_protect: VmProtect::ReadOnly,
            }]
        );
        assert_eq!(
            tbl.set_range(PageIndex::new(100), 1, Some(VmProtect::ReadOnly))
                .0,
            []
        );
        assert_eq!(
            tbl.effective_protection_runs(HostPageIndex::new(99), 3),
            [
                (HostPageIndex::new(99), 1, VmProtect::ReadWrite),
                (HostPageIndex::new(100), 1, VmProtect::ReadOnly),
                (HostPageIndex::new(101), 1, VmProtect::ReadWrite),
            ]
        );
        assert_eq!(
            tbl.clear_and_drain_active_runs(),
            [(HostPageIndex::new(16), 2_510_848)]
        );

        // 16 KiB host pages: a host page stays NoAccess until all 4 subpages are mapped, and
        // folds to the most restrictive subpage.
        let mut tbl = HostPageProtectionTable::new(HostPageSize::new(16384).unwrap());
        let (tr, _) = tbl.set_range(PageIndex::new(2), 8, Some(VmProtect::ReadWrite));
        assert_eq!(
            tr,
            [HostPageRangeTransition {
                first: HostPageIndex::new(1),
                count: 1,
                old_protect: VmProtect::NoAccess,
                new_protect: VmProtect::ReadWrite,
            }]
        );
        assert_eq!(
            tbl.effective_protection(HostPageIndex::new(0)),
            VmProtect::NoAccess
        );
        assert_eq!(
            tbl.effective_protection(HostPageIndex::new(2)),
            VmProtect::NoAccess
        );
        let (tr, _) = tbl.set_range(PageIndex::new(0), 2, Some(VmProtect::ReadOnly));
        assert_eq!(
            tr,
            [HostPageRangeTransition {
                first: HostPageIndex::new(0),
                count: 1,
                old_protect: VmProtect::NoAccess,
                new_protect: VmProtect::ReadOnly,
            }]
        );
        assert_eq!(tbl.tracked_host_pages(), 3);
        // Partial host page 0 folds to ReadOnly and joins the full ReadOnly host page 1.
        let mut folded = tbl.clone();
        let _ = folded.set_range(PageIndex::new(1), 7, Some(VmProtect::ReadOnly));
        let _ = folded.set_range(PageIndex::new(0), 1, Some(VmProtect::ReadWrite));
        assert_eq!(
            folded.effective_protection_runs(HostPageIndex::new(0), 3),
            [
                (HostPageIndex::new(0), 2, VmProtect::ReadOnly),
                (HostPageIndex::new(2), 1, VmProtect::NoAccess),
            ]
        );
        assert_eq!(
            folded.clear_and_drain_active_runs(),
            [(HostPageIndex::new(0), 2)]
        );
        let (tr, old) = tbl.set_range(PageIndex::new(1), 6, None);
        assert_eq!(
            old,
            [
                (PageIndex::new(1), 1, Some(VmProtect::ReadOnly)),
                (PageIndex::new(2), 5, Some(VmProtect::ReadWrite)),
            ]
        );
        assert_eq!(
            tr,
            [
                HostPageRangeTransition {
                    first: HostPageIndex::new(0),
                    count: 1,
                    old_protect: VmProtect::ReadOnly,
                    new_protect: VmProtect::NoAccess,
                },
                HostPageRangeTransition {
                    first: HostPageIndex::new(1),
                    count: 1,
                    old_protect: VmProtect::ReadWrite,
                    new_protect: VmProtect::NoAccess,
                },
            ]
        );
    }

    #[test]
    fn host_page_protection_table_transitions_4k_16k_64k() {
        // HostPageProtectionTable across 4 KiB, 16 KiB, and 64 KiB
        for host_bytes in [4096_u64, 16384_u64, 65536_u64] {
            let hp = HostPageSize::new(host_bytes).unwrap();
            let subpages = hp.guest_pages_per_host_page();
            let mut tbl = HostPageProtectionTable::new(hp);
            let hp0 = HostPageIndex::new(0);

            for idx in 0..subpages {
                let gp = PageIndex::new(idx);
                assert_eq!(tbl.subpage_protection(gp), None);
                let prot = if idx == 0 {
                    VmProtect::ReadOnly
                } else {
                    VmProtect::ReadWrite
                };
                let tr = tbl.set_subpage_protection(gp, prot);
                assert_eq!(tbl.subpage_protection(gp), Some(prot));
                if idx.saturating_add(1) < subpages {
                    assert_eq!(tr, None);
                    assert_eq!(tbl.effective_protection(hp0), VmProtect::NoAccess);
                } else {
                    assert_eq!(
                        tr,
                        Some(HostPageTransition {
                            host_page_index: hp0,
                            old_protect: VmProtect::NoAccess,
                            new_protect: VmProtect::ReadOnly,
                        })
                    );
                    assert_eq!(tbl.effective_protection(hp0), VmProtect::ReadOnly);
                }
            }

            // Unmap all subpages except the last one (Many -> One on >4 KiB).
            for idx in 0..subpages.saturating_sub(1) {
                let gp = PageIndex::new(idx);
                let tr = tbl.unmap_subpage(gp);
                assert_eq!(tbl.subpage_protection(gp), None);
                if idx == 0 {
                    assert_eq!(
                        tr,
                        Some(HostPageTransition {
                            host_page_index: hp0,
                            old_protect: VmProtect::ReadOnly,
                            new_protect: VmProtect::NoAccess,
                        })
                    );
                } else {
                    assert_eq!(tr, None);
                }
            }

            let last_gp = PageIndex::new(subpages.saturating_sub(1));
            let expected_last_prot = if subpages == 1 {
                VmProtect::ReadOnly
            } else {
                VmProtect::ReadWrite
            };
            assert_eq!(tbl.subpage_protection(last_gp), Some(expected_last_prot));
            assert_eq!(tbl.tracked_host_pages(), 1);

            // Unmap the sole remaining subpage (One -> Empty).
            let tr = tbl.unmap_subpage(last_gp);
            assert_eq!(tbl.subpage_protection(last_gp), None);
            assert_eq!(tbl.tracked_host_pages(), 0);
            if subpages == 1 {
                assert_eq!(
                    tr,
                    Some(HostPageTransition {
                        host_page_index: hp0,
                        old_protect: VmProtect::ReadOnly,
                        new_protect: VmProtect::NoAccess,
                    })
                );
            } else {
                assert_eq!(tr, None);
            }
        }
    }

    #[test]
    fn single_4kib_page_mapping_inside_64kib_region_and_misaligned_rejection() {
        let hp = probe_host_page_size().unwrap();
        let alloc_gran = probe_allocation_granularity().unwrap();
        // Linux allocates in host pages, so `2 * alloc_gran` alone would not reach page 5.
        let dram_bytes = ByteLen::new(alloc_gran.saturating_mul(2).max(hp.get().saturating_mul(6)));
        let (_dev_mem, arena) = DeviceMemory::new_shared_with_fastmem(dram_bytes, hp, 24).unwrap();
        assert_eq!(arena.view_granularity(), hp.get());

        // Map a single host-page (`view_granularity`) view inside the first 64 KiB region.
        let virt_off = hp.get().saturating_mul(3);
        let phys_off = hp.get().saturating_mul(5);
        arena
            .map_physical_range(virt_off, phys_off, hp.get(), VmProtect::ReadWrite)
            .unwrap();
        assert_eq!(arena.mapped_paddr_for_granule(virt_off), Some(phys_off));
        assert_eq!(arena.mapped_paddr_for_granule(0), None);

        arena.write_committed(virt_off, &[0x5A; 4]).unwrap();
        let mut buf = [0_u8; 4];
        arena.read_committed(virt_off, &mut buf).unwrap();
        assert_eq!(buf, [0x5A; 4]);

        // Misaligned byte offsets (`+1`) must still be rejected.
        assert!(matches!(
            arena.map_physical_range(
                virt_off.saturating_add(1),
                phys_off,
                hp.get(),
                VmProtect::ReadWrite
            ),
            Err(OsVmError::MisalignedRange { .. })
        ));
        assert!(matches!(
            arena.unmap_physical_range(virt_off.saturating_add(1), hp.get()),
            Err(OsVmError::MisalignedRange { .. })
        ));
    }

    #[test]
    fn arena_run_and_view_caches_invalidate_on_protect_and_unmap() {
        let hp = probe_host_page_size().unwrap();
        let alloc_gran = probe_allocation_granularity().unwrap();
        let dram_bytes = ByteLen::new(alloc_gran.saturating_mul(2).max(hp.get().saturating_mul(4)));
        let (_dev_mem, arena) = DeviceMemory::new_shared_with_fastmem(dram_bytes, hp, 24).unwrap();
        let page_sz = hp.get();
        let gran = arena.view_granularity();
        arena
            .map_physical_range(0, 0, gran.saturating_mul(2), VmProtect::ReadWrite)
            .unwrap();
        assert_eq!(
            arena.classify_access(0, 4, true),
            FastmemAccessCause::Marked
        );
        // Second call hits cached view + prot run.
        assert_eq!(
            arena.classify_access(gran, 4, true),
            FastmemAccessCause::Marked
        );
        // Changing protection invalidates cached prot run.
        arena
            .protect_range(gran, page_sz, VmProtect::ReadOnly)
            .unwrap();
        assert_eq!(
            arena.classify_access(gran, 4, true),
            FastmemAccessCause::Protected
        );
        // Unmapping invalidates cached view.
        arena.unmap_physical_range(0, gran).unwrap();
        assert_eq!(
            arena.classify_access(0, 4, false),
            FastmemAccessCause::Unmapped
        );
        assert_eq!(arena.mapped_paddr_for_granule(0), None);
        assert_eq!(arena.mapped_paddr_for_granule(gran), Some(gran));
    }
}
