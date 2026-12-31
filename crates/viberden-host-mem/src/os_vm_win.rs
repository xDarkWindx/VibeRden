//! Thin Windows FFI shell for virtual-memory reservation, commit, uncommit, protection, and
//! page-size/granularity probing (`VirtualAlloc`, `VirtualFree`, `VirtualProtect`,
//! `GetSystemInfo`).
//!
//! Zero Vectored Exception Handlers (VEH) are declared or installed (`docs/architecture.md` §15).

use std::ffi::{CStr, c_void};
use std::mem::{self, MaybeUninit};
use std::ptr::{self, NonNull};

use crate::os_vm::{OsVmError, VmProtect};

const MEM_COMMIT: u32 = 0x0000_1000;
const MEM_RESERVE: u32 = 0x0000_2000;
const MEM_DECOMMIT: u32 = 0x0000_4000;
const MEM_RELEASE: u32 = 0x0000_8000;
const MEM_RESERVE_PLACEHOLDER: u32 = 0x0004_0000;
const MEM_REPLACE_PLACEHOLDER: u32 = 0x0000_4000;
const MEM_COALESCE_PLACEHOLDERS: u32 = 0x0000_0001;
const MEM_PRESERVE_PLACEHOLDER: u32 = 0x0000_0002;

const FILE_MAP_ALL_ACCESS: u32 = 0x000F_001F;

const PAGE_NOACCESS: u32 = 0x01;
const PAGE_READONLY: u32 = 0x02;
const PAGE_READWRITE: u32 = 0x04;

// UTF-16 "kernelbase.dll\0"
const KERNELBASE_DLL_W: &[u16] = &[
    b'k' as u16,
    b'e' as u16,
    b'r' as u16,
    b'n' as u16,
    b'e' as u16,
    b'l' as u16,
    b'b' as u16,
    b'a' as u16,
    b's' as u16,
    b'e' as u16,
    b'.' as u16,
    b'd' as u16,
    b'l' as u16,
    b'l' as u16,
    0,
];

fn invalid_handle_value() -> *mut c_void {
    ptr::without_provenance_mut::<c_void>(usize::MAX)
}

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

#[repr(C)]
struct MemoryBasicInformation {
    base_address: *mut c_void,
    allocation_base: *mut c_void,
    allocation_protect: u32,
    partition_id: u16,
    region_size: usize,
    state: u32,
    protect: u32,
    type_: u32,
}

#[link(name = "kernel32")]
unsafe extern "system" {
    fn GetCurrentProcess() -> *mut c_void;
    fn GetSystemInfo(lp_system_info: *mut SystemInfo);
    fn VirtualQuery(
        lp_address: *const c_void,
        lp_buffer: *mut MemoryBasicInformation,
        dw_length: usize,
    ) -> usize;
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
    fn CreateFileMappingW(
        h_file: *mut c_void,
        lp_file_mapping_attributes: *mut c_void,
        fl_protect: u32,
        dw_maximum_size_high: u32,
        dw_maximum_size_low: u32,
        lp_name: *const u16,
    ) -> *mut c_void;
    fn MapViewOfFile(
        h_file_mapping_object: *mut c_void,
        dw_desired_access: u32,
        dw_file_offset_high: u32,
        dw_file_offset_low: u32,
        dw_number_of_bytes_to_map: usize,
    ) -> *mut c_void;
    fn UnmapViewOfFile(lp_base_address: *const c_void) -> i32;
    fn CloseHandle(h_object: *mut c_void) -> i32;
    fn GetModuleHandleW(lp_module_name: *const u16) -> *mut c_void;
    fn GetProcAddress(h_module: *mut c_void, lp_proc_name: *const i8) -> *const c_void;
    fn GetLastError() -> u32;
    fn ReadProcessMemory(
        h_process: *mut c_void,
        lp_base_address: *const c_void,
        lp_buffer: *mut c_void,
        n_size: usize,
        lp_number_of_bytes_read: *mut usize,
    ) -> i32;
    #[cfg(test)]
    fn K32QueryWorkingSetEx(h_process: *mut c_void, pv: *mut c_void, cb: u32) -> i32;
}

type VirtualAlloc2Fn = unsafe extern "system" fn(
    process: *mut c_void,
    base_address: *mut c_void,
    size: usize,
    allocation_type: u32,
    page_protection: u32,
    extended_parameters: *mut c_void,
    parameter_count: u32,
) -> *mut c_void;

type MapViewOfFile3Fn = unsafe extern "system" fn(
    file_mapping: *mut c_void,
    process: *mut c_void,
    base_address: *mut c_void,
    offset: u64,
    view_size: usize,
    allocation_type: u32,
    page_protection: u32,
    extended_parameters: *mut c_void,
    parameter_count: u32,
) -> *mut c_void;

type UnmapViewOfFile2Fn = unsafe extern "system" fn(
    process: *mut c_void,
    base_address: *mut c_void,
    unmap_flags: u32,
) -> i32;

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

pub(crate) fn alloc_committed_zero_range(size: usize) -> Result<NonNull<u8>, OsVmError> {
    // SAFETY: `VirtualAlloc` with a null base address and `MEM_RESERVE | MEM_COMMIT` allocates
    // fresh demand-zero read/write virtual memory without touching any existing Rust allocation.
    let raw = unsafe {
        VirtualAlloc(
            ptr::null_mut(),
            size,
            MEM_RESERVE | MEM_COMMIT,
            PAGE_READWRITE,
        )
    };
    NonNull::new(raw.cast::<u8>()).ok_or_else(|| OsVmError::OsCallFailed {
        op: "VirtualAlloc(MEM_RESERVE|MEM_COMMIT)",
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

/// Owned Windows pagefile-backed section (`CreateFileMappingW`) + linear RW service view
/// (`MapViewOfFile`) shared between [`crate::DeviceMemory`] and [`crate::FastmemArena`].
pub(crate) struct SharedMemorySection {
    handle: *mut c_void,
    linear_base: NonNull<u8>,
    len: usize,
}

// SAFETY: The Win32 section handle and mapped view are process-wide kernel objects; all byte
// accesses through `linear_base` use `&[AtomicU8]` with `Ordering::Relaxed`.
unsafe impl Send for SharedMemorySection {}
// SAFETY: Shared references only read/write backing bytes via `&[AtomicU8]` or map additional
// views of the immutable kernel handle.
unsafe impl Sync for SharedMemorySection {}

impl SharedMemorySection {
    pub(crate) fn new(len: usize) -> Result<Self, OsVmError> {
        if len == 0 {
            return Err(OsVmError::ZeroLength);
        }
        let len_u64 = u64::try_from(len)
            .map_err(|_| OsVmError::SizeExceedsAddressSpace { size: u64::MAX })?;
        let size_hi = u32::try_from(len_u64 >> 32).unwrap_or(0);
        let size_lo = u32::try_from(len_u64 & 0xFFFF_FFFF).unwrap_or(0);
        // SAFETY: `CreateFileMappingW` with `INVALID_HANDLE_VALUE` creates an anonymous
        // zero-initialized pagefile-backed section with no shared name.
        let handle = unsafe {
            CreateFileMappingW(
                invalid_handle_value(),
                ptr::null_mut(),
                PAGE_READWRITE,
                size_hi,
                size_lo,
                ptr::null(),
            )
        };
        if handle.is_null() {
            return Err(OsVmError::OsCallFailed {
                op: "CreateFileMappingW",
                code: last_error(),
            });
        }
        // SAFETY: `handle` is a valid section handle of `len` bytes just created above.
        let raw_view = unsafe { MapViewOfFile(handle, FILE_MAP_ALL_ACCESS, 0, 0, len) };
        let Some(linear_base) = NonNull::new(raw_view.cast::<u8>()) else {
            let code = last_error();
            // SAFETY: `handle` is a valid section handle owned exclusively by this constructor.
            let _ = unsafe { CloseHandle(handle) };
            return Err(OsVmError::OsCallFailed {
                op: "MapViewOfFile",
                code,
            });
        };
        Ok(Self {
            handle,
            linear_base,
            len,
        })
    }

    pub(crate) const fn linear_ptr(&self) -> NonNull<u8> {
        self.linear_base
    }

    pub(crate) const fn len(&self) -> usize {
        self.len
    }

    const fn raw_handle(&self) -> *mut c_void {
        self.handle
    }
}

impl Drop for SharedMemorySection {
    fn drop(&mut self) {
        // SAFETY: `linear_base` was returned by `MapViewOfFile` in `Self::new` and all
        // `DeviceMemory` / `FastmemArena` references have ended before the final `Arc` drop.
        let _ = unsafe { UnmapViewOfFile(self.linear_base.as_ptr().cast_const().cast::<c_void>()) };
        // SAFETY: `handle` was returned by `CreateFileMappingW` in `Self::new` and is closed once.
        let _ = unsafe { CloseHandle(self.handle) };
    }
}

/// Dynamically resolved Windows 10 1803+ placeholder virtual-memory entrypoints from
/// `kernelbase.dll`.
#[derive(Clone, Copy)]
pub(crate) struct PlaceholderOps {
    virtual_alloc2: VirtualAlloc2Fn,
    map_view_of_file3: MapViewOfFile3Fn,
    unmap_view_of_file2: UnmapViewOfFile2Fn,
}

fn resolve_kernelbase_proc(
    module: *mut c_void,
    name: &CStr,
    op: &'static str,
) -> Result<*const c_void, OsVmError> {
    // SAFETY: `module` is a live `HMODULE` returned by `GetModuleHandleW("kernelbase.dll")` and
    // `name` is a NUL-terminated ASCII symbol name.
    let proc_ptr = unsafe { GetProcAddress(module, name.as_ptr().cast::<i8>()) };
    if proc_ptr.is_null() {
        return Err(OsVmError::OsCallFailed {
            op,
            code: last_error(),
        });
    }
    Ok(proc_ptr)
}

fn current_process() -> *mut c_void {
    // SAFETY: `GetCurrentProcess` returns the pseudo-handle for the calling process.
    unsafe { GetCurrentProcess() }
}

impl PlaceholderOps {
    pub(crate) fn resolve() -> Result<Self, OsVmError> {
        // SAFETY: `KERNELBASE_DLL_W` is a valid NUL-terminated UTF-16 string literal.
        let module = unsafe { GetModuleHandleW(KERNELBASE_DLL_W.as_ptr()) };
        if module.is_null() {
            return Err(OsVmError::OsCallFailed {
                op: "GetModuleHandleW(kernelbase.dll)",
                code: last_error(),
            });
        }
        let alloc2_ptr =
            resolve_kernelbase_proc(module, c"VirtualAlloc2", "GetProcAddress(VirtualAlloc2)")?;
        let map3_ptr =
            resolve_kernelbase_proc(module, c"MapViewOfFile3", "GetProcAddress(MapViewOfFile3)")?;
        let unmap2_ptr = resolve_kernelbase_proc(
            module,
            c"UnmapViewOfFile2",
            "GetProcAddress(UnmapViewOfFile2)",
        )?;
        // SAFETY: Each symbol was resolved by exact name from `kernelbase.dll` and matches the
        // documented Win32 `system` ABI signature.
        let virtual_alloc2 =
            unsafe { mem::transmute::<*const c_void, VirtualAlloc2Fn>(alloc2_ptr) };
        // SAFETY: Same as above for `MapViewOfFile3`.
        let map_view_of_file3 =
            unsafe { mem::transmute::<*const c_void, MapViewOfFile3Fn>(map3_ptr) };
        // SAFETY: Same as above for `UnmapViewOfFile2`.
        let unmap_view_of_file2 =
            unsafe { mem::transmute::<*const c_void, UnmapViewOfFile2Fn>(unmap2_ptr) };
        Ok(Self {
            virtual_alloc2,
            map_view_of_file3,
            unmap_view_of_file2,
        })
    }

    pub(crate) fn reserve_placeholder_range(self, size: usize) -> Result<NonNull<u8>, OsVmError> {
        let process = current_process();
        // SAFETY: `VirtualAlloc2` with a null base reserves a fresh placeholder region without
        // touching any Rust allocation.
        let raw = unsafe {
            (self.virtual_alloc2)(
                process,
                ptr::null_mut(),
                size,
                MEM_RESERVE | MEM_RESERVE_PLACEHOLDER,
                PAGE_NOACCESS,
                ptr::null_mut(),
                0,
            )
        };
        NonNull::new(raw.cast::<u8>()).ok_or_else(|| OsVmError::OsCallFailed {
            op: "VirtualAlloc2(MEM_RESERVE_PLACEHOLDER)",
            code: last_error(),
        })
    }

    /// # Safety
    /// `[ptr, ptr + len)` must be a `host_page_size`-aligned strict subrange of a single live free
    /// placeholder owned by the caller.
    pub(crate) unsafe fn split_placeholder(ptr: NonNull<u8>, len: usize) -> Result<(), OsVmError> {
        // SAFETY: Caller guarantees `[ptr, ptr + len)` is a strict subrange of a single free
        // placeholder owned by the caller.
        let ok = unsafe {
            VirtualFree(
                ptr.as_ptr().cast::<c_void>(),
                len,
                MEM_RELEASE | MEM_PRESERVE_PLACEHOLDER,
            )
        };
        if ok == 0 {
            return Err(OsVmError::OsCallFailed {
                op: "VirtualFree(MEM_PRESERVE_PLACEHOLDER)",
                code: last_error(),
            });
        }
        Ok(())
    }

    /// # Safety
    /// `[ptr, ptr + len)` must span two or more contiguous free placeholders owned by the caller.
    pub(crate) unsafe fn coalesce_placeholders(
        ptr: NonNull<u8>,
        len: usize,
    ) -> Result<(), OsVmError> {
        // SAFETY: Caller guarantees `[ptr, ptr + len)` spans contiguous free placeholders owned
        // by the caller.
        let ok = unsafe {
            VirtualFree(
                ptr.as_ptr().cast::<c_void>(),
                len,
                MEM_RELEASE | MEM_COALESCE_PLACEHOLDERS,
            )
        };
        if ok == 0 {
            return Err(OsVmError::OsCallFailed {
                op: "VirtualFree(MEM_COALESCE_PLACEHOLDERS)",
                code: last_error(),
            });
        }
        Ok(())
    }

    /// # Safety
    /// `[target, target + len)` must be an exact free placeholder owned by the caller, aligned to
    /// `host_page_size`, and `[paddr_offset, paddr_offset + len)` must lie within `section`.
    pub(crate) unsafe fn map_section_view(
        self,
        section: &SharedMemorySection,
        target: NonNull<u8>,
        paddr_offset: u64,
        len: usize,
        protect: VmProtect,
    ) -> Result<(), OsVmError> {
        let process = current_process();
        // Always map with `PAGE_READWRITE` so subsequent `VirtualProtect` calls can transition
        // 4 KiB subpages freely between `NoAccess`, `ReadOnly`, and `ReadWrite`.
        // SAFETY: Caller guarantees `[target, target + len)` is an exact free placeholder and
        // `[paddr_offset, paddr_offset + len)` is in bounds of `section`.
        let raw = unsafe {
            (self.map_view_of_file3)(
                section.raw_handle(),
                process,
                target.as_ptr().cast::<c_void>(),
                paddr_offset,
                len,
                MEM_REPLACE_PLACEHOLDER,
                PAGE_READWRITE,
                ptr::null_mut(),
                0,
            )
        };
        if raw != target.as_ptr().cast::<c_void>() {
            return Err(OsVmError::OsCallFailed {
                op: "MapViewOfFile3",
                code: last_error(),
            });
        }
        if protect != VmProtect::ReadWrite {
            // SAFETY: `[target, target + len)` was just mapped as a valid view above.
            if let Err(err) = unsafe { protect_virtual_range(target, len, protect) } {
                // SAFETY: Roll back the view into a free placeholder on protection failure.
                let _ = unsafe { self.unmap_section_view(target, len) };
                return Err(err);
            }
        }
        Ok(())
    }

    /// # Safety
    /// `target` must be the exact base pointer of a live view mapped via [`Self::map_section_view`].
    pub(crate) unsafe fn unmap_section_view(
        self,
        target: NonNull<u8>,
        _len: usize,
    ) -> Result<(), OsVmError> {
        let process = current_process();
        // SAFETY: Caller guarantees `target` is the base of a live view mapped with
        // `MEM_REPLACE_PLACEHOLDER` and has no live Rust references.
        let ok = unsafe {
            (self.unmap_view_of_file2)(
                process,
                target.as_ptr().cast::<c_void>(),
                MEM_PRESERVE_PLACEHOLDER,
            )
        };
        if ok == 0 {
            return Err(OsVmError::OsCallFailed {
                op: "UnmapViewOfFile2(MEM_PRESERVE_PLACEHOLDER)",
                code: last_error(),
            });
        }
        Ok(())
    }

    /// # Safety
    /// `ptr` must be the exact base pointer returned by [`Self::reserve_placeholder_range`] after
    /// all views have been unmapped and placeholders coalesced back into one region.
    pub(crate) unsafe fn release_placeholder_range(
        ptr: NonNull<u8>,
        size: usize,
    ) -> Result<(), OsVmError> {
        // SAFETY: Caller guarantees `ptr` is the single coalesced placeholder base.
        unsafe { release_virtual_range(ptr, size) }
    }
}

/// Has the pages of `[ptr, ptr + len)` in place by reading them. `false` when some of them cannot be
/// read, now or because the mapping changes meanwhile: the system checks each page and reports it.
pub(crate) fn touch_pages(ptr: NonNull<u8>, len: usize, scratch: &mut [u8]) -> bool {
    if scratch.len() < len {
        return false;
    }
    // SAFETY: `scratch` holds `len` writable bytes. The source needs no guarantee: the call reads it
    // through the kernel, which fails on pages that are not readable instead of raising a fault.
    let ok = unsafe {
        ReadProcessMemory(
            current_process(),
            ptr.as_ptr().cast_const().cast::<c_void>(),
            scratch.as_mut_ptr().cast::<c_void>(),
            len,
            ptr::null_mut(),
        )
    };
    ok != 0
}

/// Pages of `[ptr, ptr + len)` that this process can touch without a page fault.
#[cfg(test)]
pub(crate) fn resident_pages(ptr: NonNull<u8>, len: usize) -> Option<usize> {
    let mut pages: Vec<[usize; 2]> = (0..len)
        .step_by(4096)
        .map(|offset| [ptr.addr().get().saturating_add(offset), 0])
        .collect();
    let bytes = u32::try_from(mem::size_of_val(pages.as_slice())).ok()?;
    // SAFETY: `pages` is an array of `PSAPI_WORKING_SET_EX_INFORMATION` (address, attributes) of
    // `bytes` bytes; the call looks the addresses up without reading them.
    let ok = unsafe {
        K32QueryWorkingSetEx(
            current_process(),
            pages.as_mut_ptr().cast::<c_void>(),
            bytes,
        )
    };
    (ok != 0).then(|| pages.iter().filter(|page| page[1] & 1 != 0).count())
}

pub(crate) fn query_os_protect_run(ptr: NonNull<u8>) -> Option<(VmProtect, usize)> {
    let mut info = MaybeUninit::<MemoryBasicInformation>::zeroed();
    // SAFETY: `VirtualQuery` reads OS VAD metadata for `ptr` into valid stack storage without
    // dereferencing `ptr`.
    let ret = unsafe {
        VirtualQuery(
            ptr.as_ptr().cast_const().cast::<c_void>(),
            info.as_mut_ptr(),
            mem::size_of::<MemoryBasicInformation>(),
        )
    };
    if ret == 0 {
        return None;
    }
    // SAFETY: `VirtualQuery` succeeded and initialized `info`.
    let info = unsafe { info.assume_init() };
    if info.state != MEM_COMMIT {
        return None;
    }
    let prot = match info.protect & 0xFF {
        PAGE_NOACCESS => VmProtect::NoAccess,
        PAGE_READONLY => VmProtect::ReadOnly,
        PAGE_READWRITE => VmProtect::ReadWrite,
        _ => return None,
    };
    Some((prot, info.region_size))
}

pub(crate) fn query_os_protect(ptr: NonNull<u8>) -> Option<VmProtect> {
    query_os_protect_run(ptr).map(|(prot, _)| prot)
}
