//! Thin Windows FFI shell for virtual-memory reservation, commit, uncommit, protection, and
//! page-size/granularity probing (`VirtualAlloc`, `VirtualFree`, `VirtualProtect`,
//! `GetSystemInfo`).
//!
//! Zero Vectored Exception Handlers (VEH) are declared or installed (`docs/architecture.md` §15).

use std::ffi::c_void;
use std::mem::MaybeUninit;
use std::ptr::{self, NonNull};

use crate::os_vm::{OsVmError, VmProtect};

const MEM_COMMIT: u32 = 0x0000_1000;
const MEM_RESERVE: u32 = 0x0000_2000;
const MEM_DECOMMIT: u32 = 0x0000_4000;
const MEM_RELEASE: u32 = 0x0000_8000;

const PAGE_NOACCESS: u32 = 0x01;
const PAGE_READONLY: u32 = 0x02;
const PAGE_READWRITE: u32 = 0x04;

#[repr(C)]
struct SystemInfo {
    dw_oem_id: u32,
    dw_page_size: u32,
    lp_minimum_application_address: *mut c_void,
    lp_maximum_application_address: *mut c_void,
    dw_active_processor_mask: usize,
    dw_number_of_processors: u32,
    dw_processor_type: u32,
    dw_allocation_granularity: u32,
    w_processor_level: u16,
    w_processor_revision: u16,
}

#[link(name = "kernel32")]
unsafe extern "system" {
    fn GetSystemInfo(lp_system_info: *mut SystemInfo);
    fn VirtualAlloc(
        lp_address: *mut c_void,
        dw_size: usize,
        fl_allocation_type: u32,
        fl_protect: u32,
    ) -> *mut c_void;
    fn VirtualFree(lp_address: *mut c_void, dw_size: usize, dw_free_type: u32) -> i32;
    fn VirtualProtect(
        lp_address: *mut c_void,
        dw_size: usize,
        fl_new_protect: u32,
        lpfl_old_protect: *mut u32,
    ) -> i32;
    fn GetLastError() -> u32;
}

const fn win_protect(protect: VmProtect) -> u32 {
    match protect {
        VmProtect::NoAccess => PAGE_NOACCESS,
        VmProtect::ReadOnly => PAGE_READONLY,
        VmProtect::ReadWrite => PAGE_READWRITE,
    }
}

fn last_error() -> u32 {
    // SAFETY: `GetLastError` reads the calling thread's Win32 last-error code.
    unsafe { GetLastError() }
}

fn query_system_info() -> SystemInfo {
    let mut info = MaybeUninit::<SystemInfo>::zeroed();
    // SAFETY: `info.as_mut_ptr()` points to writable, properly aligned `SystemInfo` storage.
    unsafe { GetSystemInfo(info.as_mut_ptr()) };
    // SAFETY: `GetSystemInfo` initializes all fields of `SystemInfo` unconditionally.
    unsafe { info.assume_init() }
}

#[expect(
    clippy::unnecessary_wraps,
    reason = "matches fallible Unix sysconf(_SC_PAGESIZE) platform signature"
)]
pub(crate) fn raw_page_size() -> Result<u64, OsVmError> {
    Ok(u64::from(query_system_info().dw_page_size))
}

#[expect(
    clippy::unnecessary_wraps,
    reason = "matches fallible Unix sysconf(_SC_PAGESIZE) platform signature"
)]
pub(crate) fn raw_allocation_granularity() -> Result<u64, OsVmError> {
    Ok(u64::from(query_system_info().dw_allocation_granularity))
}

pub(crate) fn reserve_virtual_range(size: usize) -> Result<NonNull<u8>, OsVmError> {
    // SAFETY: `VirtualAlloc` with a null base address and `MEM_RESERVE | PAGE_NOACCESS` reserves
    // a fresh virtual address range without touching any existing Rust allocation.
    let raw = unsafe { VirtualAlloc(ptr::null_mut(), size, MEM_RESERVE, PAGE_NOACCESS) };
    NonNull::new(raw.cast::<u8>()).ok_or_else(|| OsVmError::OsCallFailed {
        op: "VirtualAlloc(MEM_RESERVE)",
        code: last_error(),
    })
}

/// # Safety
/// `[ptr, ptr + len)` must lie within a live `MEM_RESERVE` region owned by the caller and be
/// aligned to the host OS page size.
pub(crate) unsafe fn commit_virtual_range(
    ptr: NonNull<u8>,
    len: usize,
    protect: VmProtect,
) -> Result<(), OsVmError> {
    let fl_protect = win_protect(protect);
    // SAFETY: Caller guarantees `[ptr, ptr + len)` is a page-aligned subrange of its reserved
    // virtual region.
    let raw = unsafe { VirtualAlloc(ptr.as_ptr().cast::<c_void>(), len, MEM_COMMIT, fl_protect) };
    if raw.is_null() {
        return Err(OsVmError::OsCallFailed {
            op: "VirtualAlloc(MEM_COMMIT)",
            code: last_error(),
        });
    }
    Ok(())
}

/// # Safety
/// `[ptr, ptr + len)` must lie within a live `MEM_RESERVE` region owned by the caller, be aligned
/// to the host OS page size, and have no concurrent Rust references into it.
pub(crate) unsafe fn uncommit_virtual_range(ptr: NonNull<u8>, len: usize) -> Result<(), OsVmError> {
    // SAFETY: Caller guarantees `[ptr, ptr + len)` is a page-aligned subrange of its reserved
    // virtual region with no active references.
    let ok = unsafe { VirtualFree(ptr.as_ptr().cast::<c_void>(), len, MEM_DECOMMIT) };
    if ok == 0 {
        return Err(OsVmError::OsCallFailed {
            op: "VirtualFree(MEM_DECOMMIT)",
            code: last_error(),
        });
    }
    Ok(())
}

/// # Safety
/// `[ptr, ptr + len)` must be a committed, page-aligned subrange owned by the caller.
pub(crate) unsafe fn protect_virtual_range(
    ptr: NonNull<u8>,
    len: usize,
    protect: VmProtect,
) -> Result<(), OsVmError> {
    let mut old_protect: u32 = 0;
    let fl_protect = win_protect(protect);
    // SAFETY: Caller guarantees `[ptr, ptr + len)` is a committed, page-aligned subrange owned
    // by the caller, and `&raw mut old_protect` points to valid stack storage.
    let ok = unsafe {
        VirtualProtect(
            ptr.as_ptr().cast::<c_void>(),
            len,
            fl_protect,
            &raw mut old_protect,
        )
    };
    if ok == 0 {
        return Err(OsVmError::OsCallFailed {
            op: "VirtualProtect",
            code: last_error(),
        });
    }
    Ok(())
}

/// # Safety
/// `ptr` must be the exact base pointer returned by [`reserve_virtual_range`], released at most
/// once, with no live references into the reservation.
pub(crate) unsafe fn release_virtual_range(
    ptr: NonNull<u8>,
    _size: usize,
) -> Result<(), OsVmError> {
    // SAFETY: Caller guarantees `ptr` is the exact base pointer returned by
    // `VirtualAlloc(MEM_RESERVE)` and `dwSize` is 0 as required by `MEM_RELEASE`.
    let ok = unsafe { VirtualFree(ptr.as_ptr().cast::<c_void>(), 0, MEM_RELEASE) };
    if ok == 0 {
        return Err(OsVmError::OsCallFailed {
            op: "VirtualFree(MEM_RELEASE)",
            code: last_error(),
        });
    }
    Ok(())
}
