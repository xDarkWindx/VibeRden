//! Thin Windows FFI shell for dynamic loading of Dynarmic shared libraries (`LoadLibraryExW`,
//! `GetProcAddress`, `FreeLibrary`).

use std::ffi::{CStr, c_char, c_void};
use std::fmt;
use std::os::windows::ffi::OsStrExt;
use std::path::Path;
use std::ptr::{self, NonNull};

use crate::library::DynarmicLoadError;
use crate::os_loader::SymbolResolver;

const LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR: u32 = 0x0000_0100;
const LOAD_LIBRARY_SEARCH_DEFAULT_DIRS: u32 = 0x0000_1000;

#[link(name = "kernel32")]
unsafe extern "system" {
    fn LoadLibraryExW(
        lp_lib_file_name: *const u16,
        h_file: *mut c_void,
        dw_flags: u32,
    ) -> *mut c_void;
    fn GetProcAddress(h_module: *mut c_void, lp_proc_name: *const c_char) -> *const c_void;
    fn FreeLibrary(h_lib_module: *mut c_void) -> i32;
    fn GetLastError() -> u32;
}

/// Owned Windows `HMODULE` handle unloaded via `FreeLibrary` on [`Drop`].
pub(crate) struct OsLibraryHandle {
    handle: NonNull<c_void>,
}

// SAFETY: Windows `HMODULE` handles are process-wide module references safe to transfer across
// threads; `FreeLibrary` runs exclusively on the final `Arc<OsLibraryHandle>` drop.
unsafe impl Send for OsLibraryHandle {}
// SAFETY: Concurrent `GetProcAddress` calls on a live `HMODULE` are thread-safe in Win32.
unsafe impl Sync for OsLibraryHandle {}

impl fmt::Debug for OsLibraryHandle {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("OsLibraryHandle")
            .field("handle", &self.handle)
            .finish()
    }
}

impl OsLibraryHandle {
    /// Opens an already-validated absolute DLL path using `LoadLibraryExW` with restricted
    /// DLL search flags (`LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR | LOAD_LIBRARY_SEARCH_DEFAULT_DIRS`).
    pub(crate) fn open(path: &Path) -> Result<Self, DynarmicLoadError> {
        let wide: Vec<u16> = path
            .as_os_str()
            .encode_wide()
            .chain(std::iter::once(0))
            .collect();
        let flags = LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR | LOAD_LIBRARY_SEARCH_DEFAULT_DIRS;
        // SAFETY: `wide` is NUL-terminated UTF-16 pointing to a validated absolute path, and
        // `h_file` is null as required by `LoadLibraryExW`.
        let raw = unsafe { LoadLibraryExW(wide.as_ptr(), ptr::null_mut(), flags) };
        if let Some(handle) = NonNull::new(raw) {
            Ok(Self { handle })
        } else {
            // SAFETY: `GetLastError` reads the calling thread's Win32 last-error code.
            let err = unsafe { GetLastError() };
            Err(DynarmicLoadError::LibraryOpenFailed {
                detail: format!("LoadLibraryExW failed (win32 error {err})"),
            })
        }
    }
}

impl SymbolResolver for OsLibraryHandle {
    fn resolve_raw(&self, symbol: &'static CStr) -> Result<NonNull<c_void>, DynarmicLoadError> {
        // SAFETY: `self.handle` is a live `HMODULE` owned by `&self`, and `symbol` is a static
        // NUL-terminated ASCII C string.
        let raw = unsafe { GetProcAddress(self.handle.as_ptr(), symbol.as_ptr()) };
        if let Some(ptr) = NonNull::new(raw.cast_mut()) {
            Ok(ptr)
        } else {
            // SAFETY: `GetLastError` reads the calling thread's Win32 last-error code.
            let err = unsafe { GetLastError() };
            Err(DynarmicLoadError::MissingSymbol {
                symbol: symbol.to_str().unwrap_or("<non-utf8>"),
                detail: format!("GetProcAddress failed (win32 error {err})"),
            })
        }
    }
}

impl Drop for OsLibraryHandle {
    fn drop(&mut self) {
        // SAFETY: `self.handle` was returned by `LoadLibraryExW` and is released exactly once
        // when the final strong reference to `OsLibraryHandle` drops.
        if unsafe { FreeLibrary(self.handle.as_ptr()) } == 0 {
            crate::os_loader::record_library_close_failure();
        }
    }
}
