//! Pinned host virtual-memory [`FastmemArena`] and pure subpage [`HostPageProtectionTable`]
//! (`1.3.1c`, `docs/architecture.md` §15, `f48984e9`).
//!
//! Zero Windows VEH and zero Linux/Android `sigaction`.

use std::collections::BTreeMap;
use std::ffi::c_void;
use std::fmt;
use std::ptr::NonNull;
use std::slice;
use std::sync::Mutex;
use std::sync::atomic::{AtomicU8, AtomicU64, AtomicUsize, Ordering};

use viberden_types::{HostPageIndex, HostPageSize, PageIndex};

use crate::coherence::GuestPagePerms;
use crate::os_vm::{
    OsVmError, VmProtect, commit_virtual_range, probe_host_page_size, protect_virtual_range,
    release_virtual_range, reserve_virtual_range, to_usize, uncommit_virtual_range,
    validate_address_space_bits, validate_aligned_range, validate_byte_range,
};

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
}

/// Owned, pinned power-of-two host virtual-memory reservation backing fastmem (`[R3]`).
///
/// Standalone arenas reserve anonymous OS virtual memory in
/// [`FastmemBackingMode::ProtectionMirrorOnly`] mode and fail closed on
/// [`Self::active_fastmem_ptr`] until shared physical DRAM backing is implemented (`[B6]`).
pub struct FastmemArena {
    base: NonNull<u8>,
    base_addr: usize,
    address_space_bits: u32,
    arena_size: u64,
    host_page_size: HostPageSize,
    backing_mode: FastmemBackingMode,
    /// Leaf lock (`3c`) serializing commit/uncommit/protect and checked host accesses.
    /// Absent entries are uncommitted (`NoAccess`).
    committed_pages: Mutex<BTreeMap<HostPageIndex, VmProtect>>,
}

// SAFETY: `FastmemArena` owns its pinned virtual-memory reservation exclusively until `Drop`,
// and all page-state mutations and checked accesses synchronize through `committed_pages`.
unsafe impl Send for FastmemArena {}

// SAFETY: Concurrent callers synchronize commit/uncommit/protect and checked atomic byte accesses
// through the leaf `committed_pages` mutex without creating aliasing `&mut` references.
unsafe impl Sync for FastmemArena {}

impl fmt::Debug for FastmemArena {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("FastmemArena")
            .field("base", &self.base)
            .field("address_space_bits", &self.address_space_bits)
            .field("arena_size", &self.arena_size)
            .field("host_page_size", &self.host_page_size)
            .field("backing_mode", &self.backing_mode)
            .finish_non_exhaustive()
    }
}

impl FastmemArena {
    /// Reserves an uncommitted power-of-two virtual-memory arena of `1 << address_space_bits`
    /// bytes (`address_space_bits` in `12..=48`).
    pub fn new(address_space_bits: u32) -> Result<Self, OsVmError> {
        let arena_size = validate_address_space_bits(address_space_bits)?;
        let host_page_size = probe_host_page_size()?;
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
            address_space_bits,
            arena_size,
            host_page_size,
            backing_mode: FastmemBackingMode::ProtectionMirrorOnly,
            committed_pages: Mutex::new(BTreeMap::new()),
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
        match self.backing_mode {
            FastmemBackingMode::ProtectionMirrorOnly => false,
        }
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
        Ok(self.base.as_ptr().cast::<c_void>())
    }

    /// Returns the raw base address of the virtual reservation for alignment and diagnostic checks
    /// without handing out a dereferenceable RAM pointer (`[B6]`).
    #[must_use]
    pub const fn reservation_base_addr(&self) -> usize {
        self.base_addr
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

    fn host_page_indices(&self, offset: u64, end: u64) -> (u64, u64) {
        let hp = self.host_page_size.get();
        let start_page = offset.checked_div(hp).unwrap_or(0);
        let end_page = end.saturating_sub(1).checked_div(hp).unwrap_or(0);
        (start_page, end_page)
    }

    fn subrange_ptr(&self, offset: u64) -> Result<NonNull<u8>, OsVmError> {
        let offset_usize = to_usize(offset)?;
        // SAFETY: Callers validate `offset <= self.arena_size` before calling `subrange_ptr`, so
        // `self.base + offset_usize` remains within the same OS virtual reservation.
        let ptr = unsafe { self.base.as_ptr().add(offset_usize) };
        NonNull::new(ptr).ok_or(OsVmError::OutOfBounds {
            offset,
            len: 0,
            arena_size: self.arena_size,
        })
    }

    /// Commits a host-page-aligned subrange `[offset, offset + len)` with `protect`.
    pub fn commit_range(&self, offset: u64, len: u64, protect: VmProtect) -> Result<(), OsVmError> {
        let end = validate_aligned_range(offset, len, self.host_page_size.get(), self.arena_size)?;
        let len_usize = to_usize(len)?;
        let ptr = self.subrange_ptr(offset)?;
        let mut committed = self
            .committed_pages
            .lock()
            .map_err(|_| OsVmError::LockPoisoned)?;
        // SAFETY: `[ptr, ptr + len_usize)` is host-page-aligned and strictly within `self.base`.
        unsafe { commit_virtual_range(ptr, len_usize, protect) }?;
        let (start_page, end_page) = self.host_page_indices(offset, end);
        for page in start_page..=end_page {
            committed.insert(HostPageIndex::new(page), protect);
        }
        Ok(())
    }

    /// Decommits a host-page-aligned subrange `[offset, offset + len)`, returning it to
    /// uncommitted `NoAccess` state.
    pub fn uncommit_range(&self, offset: u64, len: u64) -> Result<(), OsVmError> {
        let end = validate_aligned_range(offset, len, self.host_page_size.get(), self.arena_size)?;
        let len_usize = to_usize(len)?;
        let ptr = self.subrange_ptr(offset)?;
        let mut committed = self
            .committed_pages
            .lock()
            .map_err(|_| OsVmError::LockPoisoned)?;
        // SAFETY: `[ptr, ptr + len_usize)` is host-page-aligned, strictly within `self.base`, and
        // serialized under `committed_pages` with no live Rust references.
        unsafe { uncommit_virtual_range(ptr, len_usize) }?;
        let (start_page, end_page) = self.host_page_indices(offset, end);
        for page in start_page..=end_page {
            committed.remove(&HostPageIndex::new(page));
        }
        Ok(())
    }

    /// Updates OS page protection on a committed, host-page-aligned subrange `[offset, offset + len)`.
    pub fn protect_range(
        &self,
        offset: u64,
        len: u64,
        protect: VmProtect,
    ) -> Result<(), OsVmError> {
        let end = validate_aligned_range(offset, len, self.host_page_size.get(), self.arena_size)?;
        let len_usize = to_usize(len)?;
        let ptr = self.subrange_ptr(offset)?;
        let mut committed = self
            .committed_pages
            .lock()
            .map_err(|_| OsVmError::LockPoisoned)?;
        let (start_page, end_page) = self.host_page_indices(offset, end);
        for page in start_page..=end_page {
            if !committed.contains_key(&HostPageIndex::new(page)) {
                return Err(OsVmError::UncommittedRange { offset, len });
            }
        }
        // SAFETY: `[ptr, ptr + len_usize)` is committed, host-page-aligned, and owned by `self`.
        unsafe { protect_virtual_range(ptr, len_usize, protect) }?;
        for page in start_page..=end_page {
            committed.insert(HostPageIndex::new(page), protect);
        }
        Ok(())
    }

    /// Reads bytes from a committed, readable subrange `[offset, offset + dst.len())`.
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
        let committed = self
            .committed_pages
            .lock()
            .map_err(|_| OsVmError::LockPoisoned)?;
        let (start_page, end_page) = self.host_page_indices(offset, end);
        for page in start_page..=end_page {
            let Some(&prot) = committed.get(&HostPageIndex::new(page)) else {
                return Err(OsVmError::UncommittedRange { offset, len });
            };
            if !prot.is_readable() {
                return Err(OsVmError::ProtectionViolation { offset, len });
            }
        }
        // SAFETY: Every host page overlapping `[ptr, ptr + dst.len())` is verified committed and
        // readable under `committed_pages`, and `AtomicU8` has alignment 1.
        let src = unsafe { slice::from_raw_parts(ptr.as_ptr().cast::<AtomicU8>(), dst.len()) };
        for (out, byte) in dst.iter_mut().zip(src.iter()) {
            *out = byte.load(Ordering::Relaxed);
        }
        Ok(())
    }

    /// Writes bytes into a committed, writable subrange `[offset, offset + src.len())`.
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
        let committed = self
            .committed_pages
            .lock()
            .map_err(|_| OsVmError::LockPoisoned)?;
        let (start_page, end_page) = self.host_page_indices(offset, end);
        for page in start_page..=end_page {
            let Some(&prot) = committed.get(&HostPageIndex::new(page)) else {
                return Err(OsVmError::UncommittedRange { offset, len });
            };
            if !prot.is_writable() {
                return Err(OsVmError::ProtectionViolation { offset, len });
            }
        }
        // SAFETY: Every host page overlapping `[ptr, ptr + src.len())` is verified committed and
        // writable under `committed_pages`, and `AtomicU8` has alignment 1.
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
        if let Ok(size_usize) = to_usize(self.arena_size) {
            // SAFETY: `self.base` and `size_usize` were obtained from `reserve_virtual_range` in
            // `FastmemArena::new` and are released exactly once on drop.
            if unsafe { release_virtual_range(self.base, size_usize) }.is_err() {
                ARENA_RELEASE_FAILURES.fetch_add(1, Ordering::Relaxed);
            }
        } else {
            ARENA_RELEASE_FAILURES.fetch_add(1, Ordering::Relaxed);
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

#[derive(Debug, Clone, Default)]
struct HostPageEntry {
    subpages: BTreeMap<PageIndex, VmProtect>,
    effective: Option<VmProtect>,
}

impl HostPageEntry {
    fn effective_protect(&self) -> VmProtect {
        self.effective.unwrap_or(VmProtect::NoAccess)
    }

    fn recompute_effective(&mut self, subpages_per_host_page: usize) -> VmProtect {
        let next = if self.subpages.is_empty() || self.subpages.len() < subpages_per_host_page {
            VmProtect::NoAccess
        } else {
            self.subpages
                .values()
                .copied()
                .fold(VmProtect::ReadWrite, VmProtect::most_restrictive)
        };
        self.effective = Some(next);
        next
    }
}

/// Pure subpage permission aggregator for host page sizes `>= GUEST_PAGE_SIZE` (`4 KiB`, `16 KiB`,
/// `64 KiB` — `f48984e9`, `D20`).
///
/// The effective protection of a host page is the most restrictive protection across all
/// `host_page_size / GUEST_PAGE_SIZE` guest 4 KiB subpages, where any unmapped subpage counts as
/// `NoAccess` (partial host pages on `> 4 KiB` hosts always remain `NoAccess`; when all subpages
/// are mapped, any `NoAccess` dominates `ReadOnly`, which dominates `ReadWrite`). Transitions are
/// emitted only when the effective protection changes.
#[derive(Debug, Clone)]
pub struct HostPageProtectionTable {
    host_page_size: HostPageSize,
    pages: BTreeMap<HostPageIndex, HostPageEntry>,
}

impl HostPageProtectionTable {
    /// Creates an empty protection table for the given runtime-probed [`HostPageSize`].
    #[must_use]
    pub const fn new(host_page_size: HostPageSize) -> Self {
        Self {
            host_page_size,
            pages: BTreeMap::new(),
        }
    }

    fn subpages_per_host_page(&self) -> usize {
        usize::try_from(self.host_page_size.guest_pages_per_host_page()).unwrap_or(usize::MAX)
    }

    /// Returns the [`HostPageSize`] governing subpage-to-host-page grouping.
    #[must_use]
    pub const fn host_page_size(&self) -> HostPageSize {
        self.host_page_size
    }

    /// Returns the number of host pages currently containing at least one mapped guest subpage.
    #[must_use]
    pub fn tracked_host_pages(&self) -> usize {
        self.pages.len()
    }

    /// Returns the current effective protection of `host_page` (`NoAccess` if no subpages are
    /// mapped).
    #[must_use]
    pub fn effective_protection(&self, host_page: HostPageIndex) -> VmProtect {
        self.pages
            .get(&host_page)
            .map_or(VmProtect::NoAccess, HostPageEntry::effective_protect)
    }

    /// Maps or updates the protection of a 4 KiB `guest_page`, returning `Some(transition)` only
    /// if the containing host page's effective protection changed.
    pub fn set_subpage_protection(
        &mut self,
        guest_page: PageIndex,
        protect: VmProtect,
    ) -> Option<HostPageTransition> {
        let subpages_per_host = self.subpages_per_host_page();
        let host_page = self.host_page_size.host_page_of(guest_page);
        let entry = self.pages.entry(host_page).or_default();
        let old_protect = entry.effective_protect();
        entry.subpages.insert(guest_page, protect);
        let new_protect = entry.recompute_effective(subpages_per_host);
        if old_protect == new_protect {
            None
        } else {
            Some(HostPageTransition {
                host_page_index: host_page,
                old_protect,
                new_protect,
            })
        }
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
        let subpages_per_host = self.subpages_per_host_page();
        let host_page = self.host_page_size.host_page_of(guest_page);
        let entry = self.pages.get_mut(&host_page)?;
        entry.subpages.remove(&guest_page)?;
        let old_protect = entry.effective_protect();
        let new_protect = entry.recompute_effective(subpages_per_host);
        if entry.subpages.is_empty() {
            self.pages.remove(&host_page);
        }
        if old_protect == new_protect {
            None
        } else {
            Some(HostPageTransition {
                host_page_index: host_page,
                old_protect,
                new_protect,
            })
        }
    }

    /// Clears all tracked subpage entries and returns the host pages whose effective protection
    /// was readable or writable before clearing (`D21`).
    pub fn clear_and_drain_active_pages(&mut self) -> Vec<HostPageIndex> {
        let active = self
            .pages
            .iter()
            .filter_map(|(&host_page, entry)| {
                (entry.effective_protect() != VmProtect::NoAccess).then_some(host_page)
            })
            .collect();
        self.pages.clear();
        active
    }
}
