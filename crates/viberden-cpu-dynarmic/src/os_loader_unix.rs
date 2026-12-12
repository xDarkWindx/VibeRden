//! Thin Unix FFI shell for dynamic loading of Dynarmic shared libraries (`dlopen`, `dlsym`,
//! `dlclose`, `dlerror` serialized under `DLERROR_LOCK`).

use std::ffi::{CStr, CString, c_char, c_int, c_void};
use std::fmt;
use std::os::unix::ffi::OsStrExt;
use std::path::Path;
use std::ptr::NonNull;
use std::sync::{Mutex, PoisonError};

use crate::library::DynarmicLoadError;
use crate::os_loader::SymbolResolver;

const RTLD_NOW: c_int = 0x0002;
#[cfg(target_os = "macos")]
const RTLD_LOCAL: c_int = 0x0004;
#[cfg(not(target_os = "macos"))]
const RTLD_LOCAL: c_int = 0x0000;

static DLERROR_LOCK: Mutex<()> = Mutex::new(());

unsafe extern "C" {
    fn dlopen(filename: *const c_char, flag: c_int) -> *mut c_void;
    fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
    fn dlclose(handle: *mut c_void) -> c_int;
    fn dlerror() -> *const c_char;
}

fn read_dlerror_locked(fallback: &str) -> String {
    // SAFETY: Caller holds `DLERROR_LOCK`; `dlerror` returns either null or a valid NUL-terminated
    // error string valid until the next `dl*` call.
    let err_ptr = unsafe { dlerror() };
    if err_ptr.is_null() {
        return fallback.to_owned();
    }
    // SAFETY: `err_ptr` is non-null and NUL-terminated per POSIX `dlerror`, read while holding
    // `DLERROR_LOCK` before any subsequent `dl*` call.
    let cstr = unsafe { CStr::from_ptr(err_ptr) };
    cstr.to_string_lossy().into_owned()
}

/// Owned POSIX `dlopen` handle unloaded via `dlclose` on [`Drop`].
pub(crate) struct OsLibraryHandle {
    handle: NonNull<c_void>,
}

// SAFETY: POSIX `dlopen` handles are opaque process-wide descriptors safe to transfer across
// threads; `dlclose` runs exclusively on the final `Arc<OsLibraryHandle>` drop.
unsafe impl Send for OsLibraryHandle {}
// SAFETY: `dlsym` + `dlerror` calls on `&self` are serialized under `DLERROR_LOCK`.
unsafe impl Sync for OsLibraryHandle {}

impl fmt::Debug for OsLibraryHandle {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("OsLibraryHandle")
            .field("handle", &self.handle)
            .finish()
    }
}

impl OsLibraryHandle {
    /// Opens an already-validated absolute shared library path with `RTLD_NOW | RTLD_LOCAL`.
    pub(crate) fn open(path: &Path) -> Result<Self, DynarmicLoadError> {
        let c_path = CString::new(path.as_os_str().as_bytes()).map_err(|_| {
            DynarmicLoadError::InvalidLibraryPath {
                reason: "library path contains interior NUL byte",
            }
        })?;
        let _guard = DLERROR_LOCK.lock().unwrap_or_else(PoisonError::into_inner);
        // SAFETY: `c_path` is a valid NUL-terminated byte string, and `DLERROR_LOCK` serializes
        // `dlopen` with the subsequent `dlerror` read.
        let raw = unsafe { dlopen(c_path.as_ptr(), RTLD_NOW | RTLD_LOCAL) };
        if let Some(handle) = NonNull::new(raw) {
            Ok(Self { handle })
        } else {
            let detail = read_dlerror_locked("dlopen failed with null error string");
            Err(DynarmicLoadError::LibraryOpenFailed { detail })
        }
    }
}

impl SymbolResolver for OsLibraryHandle {
    fn resolve_raw(&self, symbol: &'static CStr) -> Result<NonNull<c_void>, DynarmicLoadError> {
        let _guard = DLERROR_LOCK.lock().unwrap_or_else(PoisonError::into_inner);
        // SAFETY: Clearing stale `dlerror` state under `DLERROR_LOCK` prior to `dlsym` per POSIX.
        let _ = unsafe { dlerror() };
        // SAFETY: `self.handle` is a live `dlopen` handle owned by `&self`, and `symbol` is a
        // static NUL-terminated ASCII C string.
        let raw = unsafe { dlsym(self.handle.as_ptr(), symbol.as_ptr()) };
        // SAFETY: Reading `dlerror` under `DLERROR_LOCK` immediately after `dlsym`.
        let err_ptr = unsafe { dlerror() };
        if !err_ptr.is_null() {
            // SAFETY: `err_ptr` is non-null and NUL-terminated per POSIX `dlerror`.
            let detail = unsafe { CStr::from_ptr(err_ptr) }
                .to_string_lossy()
                .into_owned();
            return Err(DynarmicLoadError::MissingSymbol {
                symbol: symbol.to_str().unwrap_or("<non-utf8>"),
                detail,
            });
        }
        NonNull::new(raw).ok_or_else(|| DynarmicLoadError::MissingSymbol {
            symbol: symbol.to_str().unwrap_or("<non-utf8>"),
            detail: String::from("dlsym returned null pointer"),
        })
    }
}

impl Drop for OsLibraryHandle {
    fn drop(&mut self) {
        // SAFETY: `self.handle` was returned by `dlopen` and is closed exactly once when the final
        // strong reference to `OsLibraryHandle` drops.
        if unsafe { dlclose(self.handle.as_ptr()) } != 0 {
            crate::os_loader::record_library_close_failure();
        }
    }
}
