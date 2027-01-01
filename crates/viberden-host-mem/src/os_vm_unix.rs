//! Thin Unix FFI shell for virtual-memory reservation, commit, uncommit, protection, and
//! page-size probing (`mmap`, `munmap`, `mprotect`, `sysconf`).
//!
//! Zero signal handlers (`sigaction`) are declared or installed (`docs/architecture.md` §15).

#[cfg(any(target_os = "linux", target_os = "android"))]
use std::ffi::c_ulong;
use std::ffi::{c_char, c_int, c_long, c_void};
use std::io;
use std::ptr::{self, NonNull};
#[cfg(not(any(target_os = "linux", target_os = "android")))]
use std::sync::atomic::{AtomicU64, Ordering};

use crate::os_vm::{OsVmError, VmProtect};

const PROT_NONE: c_int = 0;
const PROT_READ: c_int = 1;
const PROT_WRITE: c_int = 2;
#[cfg(any(target_os = "linux", target_os = "android"))]
const PROT_EXEC: c_int = 4;

const MAP_SHARED: c_int = 0x01;
const MAP_PRIVATE: c_int = 0x02;
const MAP_FIXED: c_int = 0x10;

#[cfg(target_os = "macos")]
const MAP_ANONYMOUS: c_int = 0x1000;
#[cfg(not(target_os = "macos"))]
const MAP_ANONYMOUS: c_int = 0x20;

#[cfg(target_os = "macos")]
const MAP_NORESERVE: c_int = 0x0040;
#[cfg(not(target_os = "macos"))]
const MAP_NORESERVE: c_int = 0x4000;

#[cfg(target_os = "macos")]
const SC_PAGESIZE: c_int = 29;
// The C library of Android numbers these names in its own way: 30 asks it for something else.
#[cfg(target_os = "android")]
const SC_PAGESIZE: c_int = 39;
#[cfg(not(any(target_os = "macos", target_os = "android")))]
const SC_PAGESIZE: c_int = 30;

#[cfg(any(target_os = "linux", target_os = "android"))]
const MFD_CLOEXEC: u32 = 0x0001;

/// Of Linux 4.17. Older kernels ignore it and take the address for a mere wish.
#[cfg(any(target_os = "linux", target_os = "android"))]
const MAP_FIXED_NOREPLACE: c_int = 0x0010_0000;
#[cfg(any(target_os = "linux", target_os = "android"))]
const MREMAP_MAYMOVE: c_int = 1;
#[cfg(any(target_os = "linux", target_os = "android"))]
const MREMAP_FIXED: c_int = 2;

#[cfg(not(any(target_os = "linux", target_os = "android")))]
const O_RDWR: c_int = 0x0002;
#[cfg(target_os = "macos")]
const O_CREAT: c_int = 0x0200;
#[cfg(not(any(target_os = "linux", target_os = "android", target_os = "macos")))]
const O_CREAT: c_int = 0x0040;
#[cfg(target_os = "macos")]
const O_EXCL: c_int = 0x0800;
#[cfg(not(any(target_os = "linux", target_os = "android", target_os = "macos")))]
const O_EXCL: c_int = 0x0080;

#[cfg(not(any(target_os = "linux", target_os = "android")))]
static SHM_NAME_SEQ: AtomicU64 = AtomicU64::new(1);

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
    #[cfg(any(target_os = "linux", target_os = "android"))]
    fn madvise(addr: *mut c_void, length: usize, advice: c_int) -> c_int;
    #[cfg(any(target_os = "linux", target_os = "android"))]
    fn process_vm_readv(
        pid: c_int,
        local: *const IoVec,
        local_count: c_ulong,
        remote: *const IoVec,
        remote_count: c_ulong,
        flags: c_ulong,
    ) -> isize;
    #[cfg(any(target_os = "linux", target_os = "android"))]
    fn mremap(
        old_address: *mut c_void,
        old_size: usize,
        new_size: usize,
        flags: c_int,
        ...
    ) -> *mut c_void;
    fn ftruncate(fd: c_int, length: isize) -> c_int;
    fn close(fd: c_int) -> c_int;
    #[cfg(any(target_os = "linux", target_os = "android"))]
    fn memfd_create(name: *const c_char, flags: u32) -> c_int;
    #[cfg(not(any(target_os = "linux", target_os = "android")))]
    fn shm_open(name: *const c_char, oflag: c_int, mode: u32) -> c_int;
    #[cfg(not(any(target_os = "linux", target_os = "android")))]
    fn shm_unlink(name: *const c_char) -> c_int;
}

/// `MADV_POPULATE_READ` of Linux 5.14; older kernels refuse it.
#[cfg(any(target_os = "linux", target_os = "android"))]
const MADV_POPULATE_READ: c_int = 22;

#[cfg(any(target_os = "linux", target_os = "android"))]
const EINVAL: c_int = 22;

/// `struct iovec`.
#[cfg(any(target_os = "linux", target_os = "android"))]
#[repr(C)]
#[derive(Clone, Copy)]
struct IoVec {
    base: *mut c_void,
    len: usize,
}

/// Has the pages of `[ptr, ptr + len)` in place. `false` when some of them cannot be read.
#[cfg(any(target_os = "linux", target_os = "android"))]
pub(crate) fn touch_pages(ptr: NonNull<u8>, len: usize, _scratch: &mut [u8]) -> bool {
    // SAFETY: The advice changes no contents, and the kernel reports a range that is not mapped or
    // not readable as an error.
    if unsafe { madvise(ptr.as_ptr().cast::<c_void>(), len, MADV_POPULATE_READ) == 0 } {
        return true;
    }
    io::Error::last_os_error().raw_os_error() == Some(EINVAL) && read_every_page(ptr, len)
}

/// [`touch_pages`] for kernels without the advice, such as the 4.14 of a phone of 2019. The kernel
/// reads for us because it reports a page that is closed by now as an error, not as a fault.
#[cfg(any(target_os = "linux", target_os = "android"))]
fn read_every_page(ptr: NonNull<u8>, len: usize) -> bool {
    /// The smallest page there is.
    const PAGE: usize = 4096;
    /// Pages in one call. The kernel takes up to 1024.
    const PAGES: usize = 512;
    let Ok(own) = c_int::try_from(std::process::id()) else {
        return false;
    };
    let mut bytes = [0_u8; PAGES];
    let mut pages = [IoVec {
        base: ptr::null_mut(),
        len: 1,
    }; PAGES];
    let mut offsets = (0..len).step_by(PAGE);
    loop {
        let mut count = 0_usize;
        for (page, offset) in pages.iter_mut().zip(offsets.by_ref()) {
            page.base = ptr.as_ptr().wrapping_add(offset).cast::<c_void>();
            count = count.saturating_add(1);
        }
        if count == 0 {
            return true;
        }
        let into = IoVec {
            base: bytes.as_mut_ptr().cast::<c_void>(),
            len: count,
        };
        // SAFETY: The first `count` entries of `pages` are set, `count` is at most `PAGES`, and the
        // kernel writes only the `count` bytes of `into`, which are in `bytes`. It checks the
        // addresses that it reads from.
        let read = unsafe {
            process_vm_readv(own, &raw const into, 1, pages.as_ptr(), count as c_ulong, 0)
        };
        if usize::try_from(read) != Ok(count) {
            return false;
        }
    }
}

/// Pages of `[ptr, ptr + len)` that this process can touch without a page fault.
#[cfg(all(test, any(target_os = "linux", target_os = "android")))]
pub(crate) fn resident_pages(ptr: NonNull<u8>, len: usize) -> Option<usize> {
    use std::io::{Read, Seek, SeekFrom};
    const PAGE: usize = 4096;
    let mut table = std::fs::File::open("/proc/self/pagemap").ok()?;
    let first = u64::try_from(ptr.addr().get() / PAGE).ok()?;
    table.seek(SeekFrom::Start(first * 8)).ok()?;
    let mut entries = vec![0_u8; len / PAGE * 8];
    table.read_exact(&mut entries).ok()?;
    // Bit 63 of an entry: there is a page.
    let entries = entries.chunks_exact(8);
    Some(entries.filter(|entry| entry[7] & 0x80 != 0).count())
}

#[cfg(not(any(target_os = "linux", target_os = "android")))]
pub(crate) fn touch_pages(_ptr: NonNull<u8>, _len: usize, _scratch: &mut [u8]) -> bool {
    false
}

/// Has the instructions in `[start, start + len)` seen by every core that fetches them from now on.
#[cfg(any(target_os = "linux", target_os = "android"))]
fn flush_code(start: NonNull<u8>, len: usize) {
    #[cfg(target_arch = "aarch64")]
    {
        // The smallest line that the architecture allows is 16 bytes, and no core has less than 64
        // or loses anything by a second flush of the same line.
        const LINE: usize = 64;
        let first = start.addr().get();
        let lines = || (first..first.saturating_add(len)).step_by(LINE);
        for line in lines() {
            // SAFETY: Cache maintenance changes no contents, and the caller has the range mapped.
            unsafe { core::arch::asm!("dc cvau, {line}", line = in(reg) line, options(nostack)) };
        }
        // SAFETY: A barrier.
        unsafe { core::arch::asm!("dsb ish", options(nostack)) };
        for line in lines() {
            // SAFETY: As above.
            unsafe { core::arch::asm!("ic ivau, {line}", line = in(reg) line, options(nostack)) };
        }
        // SAFETY: Barriers.
        unsafe { core::arch::asm!("dsb ish", "isb", options(nostack)) };
    }
    #[cfg(not(target_arch = "aarch64"))]
    let _ = (start, len);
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

pub(crate) fn alloc_committed_zero_range(size: usize) -> Result<NonNull<u8>, OsVmError> {
    let flags = MAP_PRIVATE | MAP_ANONYMOUS;
    // SAFETY: `mmap` with a null hint and `MAP_PRIVATE | MAP_ANONYMOUS` allocates fresh
    // demand-zero read/write virtual memory without touching any existing Rust allocation.
    let raw = unsafe { mmap(ptr::null_mut(), size, PROT_READ | PROT_WRITE, flags, -1, 0) };
    if raw == map_failed_ptr() {
        return Err(OsVmError::OsCallFailed {
            op: "mmap(committed_zero)",
            code: last_errno(),
        });
    }
    NonNull::new(raw.cast::<u8>()).ok_or(OsVmError::OsCallFailed {
        op: "mmap(committed_zero)",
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

#[cfg(any(target_os = "linux", target_os = "android"))]
fn create_backing_fd() -> Result<c_int, OsVmError> {
    // SAFETY: `c"viberden-dram"` is a valid NUL-terminated static C string and `MFD_CLOEXEC` is
    // a valid `memfd_create` flag.
    let fd = unsafe { memfd_create(c"viberden-dram".as_ptr().cast::<c_char>(), MFD_CLOEXEC) };
    if fd < 0 {
        return Err(OsVmError::OsCallFailed {
            op: "memfd_create",
            code: last_errno(),
        });
    }
    Ok(fd)
}

#[cfg(not(any(target_os = "linux", target_os = "android")))]
fn create_backing_fd() -> Result<c_int, OsVmError> {
    let seq = SHM_NAME_SEQ.fetch_add(1, Ordering::Relaxed);
    let pid = std::process::id();
    let name = format!("/viberden-dram-{pid}-{seq}\0");
    let c_name = name.as_ptr().cast::<c_char>();
    // SAFETY: `c_name` is a valid NUL-terminated POSIX shared-memory name.
    let fd = unsafe { shm_open(c_name, O_RDWR | O_CREAT | O_EXCL, 0o600) };
    if fd < 0 {
        return Err(OsVmError::OsCallFailed {
            op: "shm_open",
            code: last_errno(),
        });
    }
    // Immediately unlink the name so the backing object is anonymous and reclaimed on `close`.
    // SAFETY: `c_name` is the exact name just created by `shm_open`.
    let _ = unsafe { shm_unlink(c_name) };
    Ok(fd)
}

/// Owned Unix shared-memory file descriptor (`memfd_create` / `shm_open`) + linear RW service
/// view (`mmap(..., MAP_SHARED)`) shared between [`crate::DeviceMemory`] and
/// [`crate::FastmemArena`].
pub(crate) struct SharedMemorySection {
    fd: c_int,
    linear_base: NonNull<u8>,
    len: usize,
}

// SAFETY: The file descriptor and `MAP_SHARED` mapping are process-wide kernel objects; all byte
// accesses through `linear_base` use `&[AtomicU8]` with `Ordering::Relaxed`.
unsafe impl Send for SharedMemorySection {}
// SAFETY: Shared references only access backing bytes via `&[AtomicU8]` or map additional views
// from the immutable file descriptor.
unsafe impl Sync for SharedMemorySection {}

impl SharedMemorySection {
    pub(crate) fn new(len: usize) -> Result<Self, OsVmError> {
        if len == 0 {
            return Err(OsVmError::ZeroLength);
        }
        let len_isize = isize::try_from(len).map_err(|_| OsVmError::SizeExceedsAddressSpace {
            size: u64::try_from(len).unwrap_or(u64::MAX),
        })?;
        let fd = create_backing_fd()?;
        // SAFETY: `fd` is an open, exclusively owned file descriptor and `len_isize > 0`.
        let trunc_rc = unsafe { ftruncate(fd, len_isize) };
        if trunc_rc != 0 {
            let code = last_errno();
            // SAFETY: `fd` is owned exclusively by this constructor.
            let _ = unsafe { close(fd) };
            return Err(OsVmError::OsCallFailed {
                op: "ftruncate",
                code,
            });
        }
        // SAFETY: `fd` is a valid shared-memory file descriptor sized to `len` bytes.
        let raw = unsafe {
            mmap(
                ptr::null_mut(),
                len,
                PROT_READ | PROT_WRITE,
                MAP_SHARED,
                fd,
                0,
            )
        };
        if raw == map_failed_ptr() {
            let code = last_errno();
            // SAFETY: `fd` is owned exclusively by this constructor.
            let _ = unsafe { close(fd) };
            return Err(OsVmError::OsCallFailed {
                op: "mmap(shared_linear)",
                code,
            });
        }
        let Some(linear_base) = NonNull::new(raw.cast::<u8>()) else {
            // SAFETY: `fd` is owned exclusively by this constructor.
            let _ = unsafe { close(fd) };
            return Err(OsVmError::OsCallFailed {
                op: "mmap(shared_linear)",
                code: 0,
            });
        };
        Ok(Self {
            fd,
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
}

impl Drop for SharedMemorySection {
    fn drop(&mut self) {
        // SAFETY: `[linear_base, linear_base + len)` was returned by `mmap` in `Self::new` and
        // all `DeviceMemory` / `FastmemArena` references have ended before final `Arc` drop.
        let _ = unsafe { munmap(self.linear_base.as_ptr().cast::<c_void>(), self.len) };
        // SAFETY: `fd` was opened in `Self::new` and is closed once.
        let _ = unsafe { close(self.fd) };
    }
}

/// Zero-sized POSIX placeholder operations (`mmap(MAP_FIXED)` replaces arbitrary page-aligned
/// subranges atomically without Windows-style placeholder splitting/coalescing).
#[derive(Clone, Copy)]
pub(crate) struct PlaceholderOps;

impl PlaceholderOps {
    #[expect(
        clippy::unnecessary_wraps,
        reason = "matches fallible Windows kernelbase.dll resolution signature"
    )]
    pub(crate) const fn resolve() -> Result<Self, OsVmError> {
        Ok(Self)
    }

    #[expect(
        clippy::unused_self,
        reason = "matches Windows PlaceholderOps method signature"
    )]
    pub(crate) fn reserve_placeholder_range(self, size: usize) -> Result<NonNull<u8>, OsVmError> {
        let flags = MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE;
        // SAFETY: `mmap` with a null hint and `PROT_NONE | MAP_NORESERVE` reserves a fresh
        // virtual address range without touching any existing Rust allocation.
        let raw = unsafe { mmap(ptr::null_mut(), size, PROT_NONE, flags, -1, 0) };
        if raw == map_failed_ptr() {
            return Err(OsVmError::OsCallFailed {
                op: "mmap(reserve_placeholder)",
                code: last_errno(),
            });
        }
        NonNull::new(raw.cast::<u8>()).ok_or(OsVmError::OsCallFailed {
            op: "mmap(reserve_placeholder)",
            code: 0,
        })
    }

    /// Reserves `[start, start + size)` itself, or fails when something is there already.
    #[cfg(any(target_os = "linux", target_os = "android"))]
    #[expect(
        clippy::unused_self,
        reason = "matches Windows PlaceholderOps method signature"
    )]
    pub(crate) fn reserve_placeholder_range_at(
        self,
        start: usize,
        size: usize,
    ) -> Result<NonNull<u8>, OsVmError> {
        let flags = MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE | MAP_FIXED_NOREPLACE;
        let wanted = ptr::without_provenance_mut::<c_void>(start);
        // SAFETY: Without `MAP_FIXED` the call never replaces an existing mapping, and `PROT_NONE`
        // memory is no Rust allocation.
        let raw = unsafe { mmap(wanted, size, PROT_NONE, flags, -1, 0) };
        if raw == map_failed_ptr() {
            return Err(OsVmError::OsCallFailed {
                op: "mmap(reserve_placeholder_at)",
                code: last_errno(),
            });
        }
        let base = NonNull::new(raw.cast::<u8>()).filter(|base| base.addr().get() == start);
        base.ok_or_else(|| {
            // SAFETY: The range is the one just reserved, at another place than asked for.
            let _ = unsafe { munmap(raw, size) };
            OsVmError::OsCallFailed {
                op: "mmap(reserve_placeholder_at): the addresses are taken",
                code: 0,
            }
        })
    }

    /// Puts a private copy of `code` at `target`, readable and executable, in one step: whoever
    /// uses these pages meanwhile sees either what was there or the copy.
    ///
    /// # Safety
    /// `[target, target + code.len())` must be a page-aligned subrange of a live reservation owned
    /// by the caller with no active Rust references.
    #[cfg(any(target_os = "linux", target_os = "android"))]
    #[expect(
        clippy::unused_self,
        reason = "matches Windows PlaceholderOps method signature"
    )]
    pub(crate) unsafe fn show_code(
        self,
        target: NonNull<u8>,
        code: &[u8],
    ) -> Result<(), OsVmError> {
        let len = code.len();
        let copy = alloc_committed_zero_range(len)?;
        // SAFETY: `copy` is a fresh private mapping of `len` writable bytes that nobody else knows.
        unsafe { ptr::copy_nonoverlapping(code.as_ptr(), copy.as_ptr(), len) };
        flush_code(copy, len);
        // SAFETY: Same mapping, still known only here.
        let rc = unsafe { mprotect(copy.as_ptr().cast(), len, PROT_READ | PROT_EXEC) };
        let moved = if rc == 0 {
            // SAFETY: The old range is the private copy, the new one is the caller's by contract.
            unsafe {
                mremap(
                    copy.as_ptr().cast(),
                    len,
                    len,
                    MREMAP_MAYMOVE | MREMAP_FIXED,
                    target.as_ptr().cast::<c_void>(),
                )
            }
        } else {
            map_failed_ptr()
        };
        if moved == map_failed_ptr() {
            let code = last_errno();
            // SAFETY: The copy did not move, and nobody else knows it.
            let _ = unsafe { munmap(copy.as_ptr().cast(), len) };
            return Err(OsVmError::OsCallFailed {
                op: if rc == 0 {
                    "mremap(show_code)"
                } else {
                    "mprotect(show_code)"
                },
                code,
            });
        }
        flush_code(target, len);
        Ok(())
    }

    /// # Safety
    /// `[target, target + len)` must be a page-aligned subrange of a live reservation owned by
    /// the caller, and `[paddr_offset, paddr_offset + len)` must lie within `section`.
    #[expect(
        clippy::unused_self,
        reason = "matches Windows PlaceholderOps method signature"
    )]
    pub(crate) unsafe fn map_section_view(
        self,
        section: &SharedMemorySection,
        target: NonNull<u8>,
        paddr_offset: u64,
        len: usize,
        protect: VmProtect,
    ) -> Result<(), OsVmError> {
        let offset_isize = isize::try_from(paddr_offset)
            .map_err(|_| OsVmError::SizeExceedsAddressSpace { size: paddr_offset })?;
        let prot = unix_protect(protect);
        let flags = MAP_SHARED | MAP_FIXED;
        // SAFETY: Caller guarantees `[target, target + len)` is a page-aligned subrange of its
        // own reservation and `[paddr_offset, paddr_offset + len)` is in bounds of `section`.
        let raw = unsafe {
            mmap(
                target.as_ptr().cast::<c_void>(),
                len,
                prot,
                flags,
                section.fd,
                offset_isize,
            )
        };
        if raw == map_failed_ptr() {
            return Err(OsVmError::OsCallFailed {
                op: "mmap(map_section_view)",
                code: last_errno(),
            });
        }
        Ok(())
    }

    /// # Safety
    /// `[target, target + len)` must be a page-aligned subrange of a live reservation owned by
    /// the caller with no active Rust references.
    #[expect(
        clippy::unused_self,
        reason = "matches Windows PlaceholderOps method signature"
    )]
    pub(crate) unsafe fn unmap_section_view(
        self,
        target: NonNull<u8>,
        len: usize,
    ) -> Result<(), OsVmError> {
        let flags = MAP_PRIVATE | MAP_ANONYMOUS | MAP_FIXED | MAP_NORESERVE;
        // SAFETY: Caller guarantees `[target, target + len)` is a page-aligned subrange of its
        // own reservation with no live references; replacing with `PROT_NONE` drops the shared
        // view while keeping the reservation intact.
        let raw = unsafe {
            mmap(
                target.as_ptr().cast::<c_void>(),
                len,
                PROT_NONE,
                flags,
                -1,
                0,
            )
        };
        if raw == map_failed_ptr() {
            return Err(OsVmError::OsCallFailed {
                op: "mmap(unmap_section_view)",
                code: last_errno(),
            });
        }
        Ok(())
    }

    /// # Safety
    /// `[ptr, ptr + size)` must be the exact base pointer and length returned by
    /// [`Self::reserve_placeholder_range`], released at most once.
    pub(crate) unsafe fn release_placeholder_range(
        ptr: NonNull<u8>,
        size: usize,
    ) -> Result<(), OsVmError> {
        // SAFETY: Caller guarantees `[ptr, ptr + size)` was allocated by
        // `reserve_placeholder_range` and has no live references.
        unsafe { release_virtual_range(ptr, size) }
    }
}

#[cfg(test)]
pub(crate) const fn query_os_protect(_ptr: NonNull<u8>) -> Option<VmProtect> {
    None
}
