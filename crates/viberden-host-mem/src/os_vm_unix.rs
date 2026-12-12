//! Thin Unix FFI shell for virtual-memory reservation, commit, uncommit, protection, and
//! page-size probing (`mmap`, `munmap`, `mprotect`, `sysconf`).
//!
//! Zero signal handlers (`sigaction`) are declared or installed (`docs/architecture.md` §15).

use std::ffi::{c_int, c_long, c_void};
use std::io;
use std::ptr::{self, NonNull};

use crate::os_vm::{OsVmError, VmProtect};

const PROT_NONE: c_int = 0;
const PROT_READ: c_int = 1;
const PROT_WRITE: c_int = 2;

const MAP_PRIVATE: c_int = 0x02;
const MAP_FIXED: c_int = 0x10;

#[cfg(target_os = "macos")]
const MAP_ANONYMOUS: c_int = 0x1000;
#[cfg(not(target_os = "macos"))]
const MAP_ANONYMOUS: c_int = 0x20;

#[cfg(target_os = "macos")]
const SC_PAGESIZE: c_int = 29;
#[cfg(not(target_os = "macos"))]
const SC_PAGESIZE: c_int = 30;

unsafe extern "C" {
    fn sysconf(name: c_int) -> c_long;
    fn mmap(
        addr: *mut c_void,
        length: usize,
        prot: c_int,
        flags: c_int,
        fd: c_int,
        offset: isize,
    ) -> *mut c_void;
    fn munmap(addr: *mut c_void, length: usize) -> c_int;
    fn mprotect(addr: *mut c_void, len: usize, prot: c_int) -> c_int;
}

const fn unix_protect(protect: VmProtect) -> c_int {
    match protect {
        VmProtect::NoAccess => PROT_NONE,
        VmProtect::ReadOnly => PROT_READ,
        VmProtect::ReadWrite => PROT_READ | PROT_WRITE,
    }
}

fn last_errno() -> u32 {
    io::Error::last_os_error()
        .raw_os_error()
        .and_then(|code| u32::try_from(code).ok())
        .unwrap_or(0)
}

fn map_failed_ptr() -> *mut c_void {
    ptr::without_provenance_mut::<c_void>(usize::MAX)
}

pub(crate) fn raw_page_size() -> Result<u64, OsVmError> {
    // SAFETY: `sysconf(_SC_PAGESIZE)` is a read-only POSIX query with no pointer arguments.
    let raw = unsafe { sysconf(SC_PAGESIZE) };
    u64::try_from(raw).map_err(|_| OsVmError::OsCallFailed {
        op: "sysconf(_SC_PAGESIZE)",
        code: last_errno(),
    })
}

pub(crate) fn raw_allocation_granularity() -> Result<u64, OsVmError> {
    raw_page_size()
}

pub(crate) fn reserve_virtual_range(size: usize) -> Result<NonNull<u8>, OsVmError> {
    let flags = MAP_PRIVATE | MAP_ANONYMOUS;
    // SAFETY: `mmap` with a null hint, `PROT_NONE`, and `MAP_PRIVATE | MAP_ANONYMOUS` reserves a
    // fresh virtual address range without touching any existing Rust allocation.
    let raw = unsafe { mmap(ptr::null_mut(), size, PROT_NONE, flags, -1, 0) };
    if raw == map_failed_ptr() {
        return Err(OsVmError::OsCallFailed {
            op: "mmap(reserve)",
            code: last_errno(),
        });
    }
    NonNull::new(raw.cast::<u8>()).ok_or(OsVmError::OsCallFailed {
        op: "mmap(reserve)",
        code: 0,
    })
}

/// # Safety
/// `[ptr, ptr + len)` must lie within a live `mmap` reservation owned by the caller and be
/// aligned to the host OS page size.
pub(crate) unsafe fn commit_virtual_range(
    ptr: NonNull<u8>,
    len: usize,
    protect: VmProtect,
) -> Result<(), OsVmError> {
    // SAFETY: Caller guarantees `[ptr, ptr + len)` is a page-aligned subrange of its reservation.
    unsafe { protect_virtual_range(ptr, len, protect) }
}

/// # Safety
/// `[ptr, ptr + len)` must lie within a live `mmap` reservation owned by the caller, be aligned
/// to the host OS page size, and have no concurrent Rust references into it.
pub(crate) unsafe fn uncommit_virtual_range(ptr: NonNull<u8>, len: usize) -> Result<(), OsVmError> {
    let flags = MAP_PRIVATE | MAP_ANONYMOUS | MAP_FIXED;
    // SAFETY: Caller guarantees `[ptr, ptr + len)` is a page-aligned subrange of its own
    // reservation with no active references; remapping with `PROT_NONE | MAP_FIXED` releases
    // backing pages and restores `NoAccess` protection.
    let raw = unsafe { mmap(ptr.as_ptr().cast::<c_void>(), len, PROT_NONE, flags, -1, 0) };
    if raw == map_failed_ptr() {
        return Err(OsVmError::OsCallFailed {
            op: "mmap(uncommit)",
            code: last_errno(),
        });
    }
    Ok(())
}

/// # Safety
/// `[ptr, ptr + len)` must lie within a live `mmap` reservation owned by the caller and be
/// aligned to the host OS page size.
pub(crate) unsafe fn protect_virtual_range(
    ptr: NonNull<u8>,
    len: usize,
    protect: VmProtect,
) -> Result<(), OsVmError> {
    let prot = unix_protect(protect);
    // SAFETY: Caller guarantees `[ptr, ptr + len)` is a page-aligned subrange of its reservation.
    let rc = unsafe { mprotect(ptr.as_ptr().cast::<c_void>(), len, prot) };
    if rc != 0 {
        return Err(OsVmError::OsCallFailed {
            op: "mprotect",
            code: last_errno(),
        });
    }
    Ok(())
}

/// # Safety
/// `ptr` and `size` must be the exact base pointer and length returned by
/// [`reserve_virtual_range`], released at most once, with no live references into the region.
pub(crate) unsafe fn release_virtual_range(ptr: NonNull<u8>, size: usize) -> Result<(), OsVmError> {
    // SAFETY: Caller guarantees `[ptr, ptr + size)` was allocated by `reserve_virtual_range` and
    // has no live references.
    let rc = unsafe { munmap(ptr.as_ptr().cast::<c_void>(), size) };
    if rc != 0 {
        return Err(OsVmError::OsCallFailed {
            op: "munmap",
            code: last_errno(),
        });
    }
    Ok(())
}
