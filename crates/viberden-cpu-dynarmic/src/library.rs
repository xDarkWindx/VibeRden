//! Process-wide single-image registry (`PolicyBoundary::Process`) and RAII exclusive monitor.
//!
//! Enforces that at most one Dynarmic library variant (`dynarmic-base`, `dynarmic-fast`, or
//! `dynarmic-arm64`) is loaded per process, allows idempotent reuse across sequential sessions,
//! and enforces `core -> monitor` destruction order via `Arc<ExclusiveMonitorInner>`.

use std::error::Error;
use std::ffi::CStr;
use std::fmt;
use std::num::NonZeroU64;
use std::path::{Path, PathBuf};
use std::ptr;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use crate::abi::{
    AbiValidationError, DynarmicBackendArch, DynarmicImageKind, MAX_PROCESSOR_COUNT,
    MonitorDestroyFn, VIBERDEN_STATUS_OK, ViberdenDynarmicA32AbiInfo, ViberdenDynarmicA32Vtable,
    ViberdenDynarmicAbiInfo, ViberdenDynarmicVtable, ViberdenExclusiveMonitorHandle,
    validate_a32_abi_info, validate_abi_info,
};
use crate::os_loader::{
    OsLibraryHandle, open_and_resolve, resolve_a32_query_abi, resolve_a32_vtable,
    validate_library_path,
};

/// Fail-closed error returned when registering a Dynarmic image or creating an exclusive monitor.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub enum DynarmicLoadError {
    /// A different library variant is already registered in this process (`PolicyBoundary::Process`).
    AnotherImageAlreadyLoaded {
        /// Variant already loaded in this process.
        loaded: DynarmicImageKind,
        /// Conflicting variant requested.
        requested: DynarmicImageKind,
    },
    /// Same library variant was requested from a different normalized path than the loaded image (`[D7]`).
    ConflictingLibraryPath {
        /// Normalized path of the image already loaded in this registry.
        loaded: PathBuf,
        /// Conflicting normalized path requested.
        requested: PathBuf,
    },
    /// Supplied library path is empty, non-absolute, or contains an interior NUL byte.
    InvalidLibraryPath {
        /// Human-readable reason explaining why the path was rejected.
        reason: &'static str,
    },
    /// OS dynamic loader (`LoadLibraryExW` / `dlopen`) failed to open the shared library.
    LibraryOpenFailed {
        /// OS diagnostic detail.
        detail: String,
    },
    /// One of the 18 mandatory C ABI v1 symbols was missing or null in the shared library.
    MissingSymbol {
        /// Name of the missing C ABI symbol.
        symbol: &'static str,
        /// OS diagnostic detail.
        detail: String,
    },
    /// `viberden_dynarmic_abi_info` returned a non-zero status code.
    AbiInfoFailed {
        /// Non-zero C ABI status code.
        status: u32,
    },
    /// Handshake validation of `ViberdenDynarmicAbiInfo` failed.
    Validation(AbiValidationError),
    /// `processor_count` was `0` or exceeded [`MAX_PROCESSOR_COUNT`].
    InvalidProcessorCount {
        /// Requested virtual processor count.
        processor_count: u32,
    },
    /// `viberden_dynarmic_monitor_create` returned a non-zero status code.
    MonitorCreateFailed {
        /// Non-zero C ABI status code.
        status: u32,
    },
    /// `viberden_dynarmic_monitor_create` returned `OK` with a null handle.
    MonitorNullHandle,
    /// The internal registry mutex was poisoned.
    RegistryPoisoned,
}

impl fmt::Display for DynarmicLoadError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::AnotherImageAlreadyLoaded { loaded, requested } => {
                write!(
                    f,
                    "cannot load {requested}: {loaded} is already loaded in this process"
                )
            }
            Self::ConflictingLibraryPath { loaded, requested } => {
                write!(
                    f,
                    "cannot load Dynarmic library from `{}`: already loaded from `{}`",
                    requested.display(),
                    loaded.display()
                )
            }
            Self::InvalidLibraryPath { reason } => {
                write!(f, "invalid Dynarmic library path: {reason}")
            }
            Self::LibraryOpenFailed { detail } => {
                write!(f, "failed to open Dynarmic shared library: {detail}")
            }
            Self::MissingSymbol { symbol, detail } => {
                write!(
                    f,
                    "missing required Dynarmic C ABI symbol `{symbol}`: {detail}"
                )
            }
            Self::AbiInfoFailed { status } => {
                write!(f, "viberden_dynarmic_abi_info failed (status={status})")
            }
            Self::Validation(err) => write!(f, "Dynarmic ABI handshake failed: {err}"),
            Self::InvalidProcessorCount { processor_count } => {
                write!(
                    f,
                    "invalid monitor processor_count {processor_count} (expected 1..={MAX_PROCESSOR_COUNT})"
                )
            }
            Self::MonitorCreateFailed { status } => {
                write!(
                    f,
                    "viberden_dynarmic_monitor_create failed (status={status})"
                )
            }
            Self::MonitorNullHandle => {
                f.write_str("viberden_dynarmic_monitor_create returned null handle")
            }
            Self::RegistryPoisoned => f.write_str("Dynarmic image registry mutex poisoned"),
        }
    }
}

impl Error for DynarmicLoadError {
    fn source(&self) -> Option<&(dyn Error + 'static)> {
        match self {
            Self::Validation(err) => Some(err),
            _ => None,
        }
    }
}

static NEXT_IMAGE_ID: AtomicU64 = AtomicU64::new(1);

fn allocate_image_id() -> NonZeroU64 {
    let raw = NEXT_IMAGE_ID.fetch_add(1, Ordering::Relaxed);
    NonZeroU64::new(raw).unwrap_or(NonZeroU64::MIN)
}

/// Validated, immutable descriptor for the single Dynarmic image loaded in a process.
///
/// Retains an `Option<Arc<OsLibraryHandle>>` so any OS-loaded shared library stays mapped for at
/// least as long as any [`LoadedDynarmicImage`], [`ExclusiveMonitor`], or `DynarmicA64` core
/// references its function pointers.
#[derive(Debug, Clone)]
pub struct LoadedDynarmicImage {
    image_id: NonZeroU64,
    kind: DynarmicImageKind,
    arch: DynarmicBackendArch,
    abi_info: ViberdenDynarmicAbiInfo,
    vtable: ViberdenDynarmicVtable,
    backing: Option<Arc<OsLibraryHandle>>,
}

impl LoadedDynarmicImage {
    /// Returns the process-unique monotonic identifier assigned when this image was registered.
    #[must_use]
    pub const fn image_id(&self) -> NonZeroU64 {
        self.image_id
    }

    /// Returns the registered library image variant.
    #[must_use]
    pub const fn kind(&self) -> DynarmicImageKind {
        self.kind
    }

    /// Returns the host JIT backend architecture reported by the library.
    #[must_use]
    pub const fn arch(&self) -> DynarmicBackendArch {
        self.arch
    }

    /// Returns the validated `ViberdenDynarmicAbiInfo` returned by the handshake.
    #[must_use]
    pub const fn abi_info(&self) -> &ViberdenDynarmicAbiInfo {
        &self.abi_info
    }

    /// Returns the resolved 18-symbol C ABI v1 vtable (crate-internal only).
    #[must_use]
    pub(crate) const fn vtable(&self) -> &ViberdenDynarmicVtable {
        &self.vtable
    }

    /// Lazily probes the optional `viberden_dynarmic_a32_query_abi` symbol, validates the A32 ABI
    /// info, and resolves all 12 additive A32 symbols (`#250 [B1]`).
    ///
    /// A64 loading never calls this; absence or partial A32 export fails closed here without
    /// affecting A64 execution.
    pub(crate) fn resolve_a32_vtable(
        &self,
    ) -> Result<ViberdenDynarmicA32Vtable, DynarmicLoadError> {
        let Some(handle) = self.backing.as_deref() else {
            return Err(DynarmicLoadError::MissingSymbol {
                symbol: "viberden_dynarmic_a32_query_abi",
                detail: String::from("image has no OS library backing"),
            });
        };
        // SAFETY: Symbol matches `viberden_dynarmic_a32_query_abi` in `viberden_dynarmic_v1.h`.
        let Some(query_abi) = (unsafe { resolve_a32_query_abi(handle) }) else {
            return Err(DynarmicLoadError::MissingSymbol {
                symbol: "viberden_dynarmic_a32_query_abi",
                detail: String::from("A32 discovery symbol not exported by image"),
            });
        };
        let mut a32_info = ViberdenDynarmicA32AbiInfo::default();
        // SAFETY: `&raw mut a32_info` is a valid initialized out-pointer for the handshake call.
        let status = unsafe { query_abi(&raw mut a32_info) };
        if status != VIBERDEN_STATUS_OK {
            return Err(DynarmicLoadError::AbiInfoFailed { status });
        }
        validate_a32_abi_info(&a32_info).map_err(DynarmicLoadError::Validation)?;
        // SAFETY: A32 ABI handshake succeeded; resolve all 12 additive A32 symbols.
        unsafe { resolve_a32_vtable(handle) }
    }

    /// Returns `true` if this loaded library image exports and validates the optional A32 ABI.
    #[must_use]
    pub fn supports_a32(&self) -> bool {
        self.resolve_a32_vtable().is_ok()
    }

    /// Resolves a `cpu_jit_off` optimization name to its bit index (`0..=63`) via
    /// `viberden_dynarmic_opt_bit_by_name`, returning `None` for unknown names.
    #[must_use]
    pub fn opt_bit_by_name(&self, name: &CStr) -> Option<u32> {
        // SAFETY: `name.as_ptr()` is a valid NUL-terminated C string for the duration of the call,
        // and `opt_bit_by_name` is a validated symbol from the loaded image vtable.
        let raw = unsafe { (self.vtable.opt_bit_by_name)(name.as_ptr()) };
        if !(0..64).contains(&raw) {
            return None;
        }
        u32::try_from(raw).ok()
    }

    #[cfg(test)]
    pub(crate) fn backing_weak(&self) -> Option<std::sync::Weak<OsLibraryHandle>> {
        self.backing.as_ref().map(Arc::downgrade)
    }
}

#[derive(Debug)]
struct RegisteredImage {
    image: LoadedDynarmicImage,
    loaded_path: Option<PathBuf>,
}

fn normalize_library_path(path: &Path) -> PathBuf {
    std::fs::canonicalize(path).unwrap_or_else(|_| path.to_path_buf())
}

/// Instantiable registry enforcing at most one Dynarmic image variant per process.
///
/// Reuses the registered image across sequential sessions when the same variant and normalized
/// path are requested, and fails closed on any variant or path mismatch.
#[derive(Debug)]
pub struct ImageRegistry {
    slot: Mutex<Option<RegisteredImage>>,
}

impl ImageRegistry {
    /// Creates an empty image registry (crate-internal only; external callers must use
    /// [`process_image_registry`] so `PolicyBoundary::Process` cannot be bypassed).
    #[must_use]
    pub(crate) const fn new() -> Self {
        Self {
            slot: Mutex::new(None),
        }
    }

    /// Returns the currently registered image if any.
    pub fn loaded(&self) -> Result<Option<LoadedDynarmicImage>, DynarmicLoadError> {
        let guard = self
            .slot
            .lock()
            .map_err(|_| DynarmicLoadError::RegistryPoisoned)?;
        Ok(guard.as_ref().map(|entry| entry.image.clone()))
    }

    /// Loads and validates a shared library at `path` for `requested` under
    /// `PolicyBoundary::Process`, reusing the already-loaded image only if both `requested` and
    /// the normalized `path` match (`[D7]`).
    pub fn load_from_path(
        &self,
        requested: DynarmicImageKind,
        path: &Path,
    ) -> Result<LoadedDynarmicImage, DynarmicLoadError> {
        validate_library_path(path)?;
        let normalized = normalize_library_path(path);
        self.get_or_register_inner(requested, Some(normalized), |_| {
            open_and_resolve(path).map(|(handle, vtable)| (Some(Arc::new(handle)), vtable))
        })
    }

    /// Registers `requested` via `resolver` on first load, reuses it idempotently on subsequent
    /// calls for the same variant, and fails closed if another variant is already registered.
    #[cfg(test)]
    pub(crate) fn get_or_register<F>(
        &self,
        requested: DynarmicImageKind,
        resolver: F,
    ) -> Result<LoadedDynarmicImage, DynarmicLoadError>
    where
        F: FnOnce(DynarmicImageKind) -> Result<ViberdenDynarmicVtable, DynarmicLoadError>,
    {
        self.get_or_register_inner(requested, None, |kind| resolver(kind).map(|vt| (None, vt)))
    }

    fn get_or_register_inner<F>(
        &self,
        requested: DynarmicImageKind,
        requested_path: Option<PathBuf>,
        resolver: F,
    ) -> Result<LoadedDynarmicImage, DynarmicLoadError>
    where
        F: FnOnce(
            DynarmicImageKind,
        ) -> Result<
            (Option<Arc<OsLibraryHandle>>, ViberdenDynarmicVtable),
            DynarmicLoadError,
        >,
    {
        let mut guard = self
            .slot
            .lock()
            .map_err(|_| DynarmicLoadError::RegistryPoisoned)?;
        if let Some(existing) = guard.as_ref() {
            if existing.image.kind != requested {
                return Err(DynarmicLoadError::AnotherImageAlreadyLoaded {
                    loaded: existing.image.kind,
                    requested,
                });
            }
            if let Some(req_path) = requested_path
                && existing.loaded_path.as_ref() != Some(&req_path)
            {
                return Err(DynarmicLoadError::ConflictingLibraryPath {
                    loaded: existing.loaded_path.clone().unwrap_or_default(),
                    requested: req_path,
                });
            }
            return Ok(existing.image.clone());
        }

        let (backing, vtable) = resolver(requested)?;
        let mut abi_info = ViberdenDynarmicAbiInfo::default();
        // SAFETY: `&raw mut abi_info` points to a valid, initialized `ViberdenDynarmicAbiInfo`
        // for the duration of the C ABI handshake call.
        let status = unsafe { (vtable.abi_info)(&raw mut abi_info) };
        if status != VIBERDEN_STATUS_OK {
            return Err(DynarmicLoadError::AbiInfoFailed { status });
        }
        let arch =
            validate_abi_info(&abi_info, requested).map_err(DynarmicLoadError::Validation)?;
        let entry = LoadedDynarmicImage {
            image_id: allocate_image_id(),
            kind: requested,
            arch,
            abi_info,
            vtable,
            backing,
        };
        *guard = Some(RegisteredImage {
            image: entry.clone(),
            loaded_path: requested_path,
        });
        Ok(entry)
    }
}

static PROCESS_IMAGE_REGISTRY: ImageRegistry = ImageRegistry::new();

/// Returns the process-wide [`ImageRegistry`] singleton (`PolicyBoundary::Process`).
#[must_use]
pub fn process_image_registry() -> &'static ImageRegistry {
    &PROCESS_IMAGE_REGISTRY
}

/// Shared inner ownership of a `ViberdenExclusiveMonitorHandle`.
///
/// Held by both [`ExclusiveMonitor`] and every `DynarmicA64` core attached to it so
/// `viberden_dynarmic_monitor_destroy` can only run strictly *after* every core handle has been
/// destroyed (`[B1]`).
#[derive(Debug)]
pub(crate) struct ExclusiveMonitorInner {
    raw: *mut ViberdenExclusiveMonitorHandle,
    processor_count: u32,
    destroy_fn: MonitorDestroyFn,
    // Declared last so `Drop::drop` runs `monitor_destroy` strictly before `image` drops.
    image: LoadedDynarmicImage,
}

// SAFETY: Per C ABI v1 Section 4, `monitor_clear*` is thread-safe, and `monitor_destroy` runs
// exclusively inside `Drop` when the final `Arc<ExclusiveMonitorInner>` strong reference drops.
unsafe impl Send for ExclusiveMonitorInner {}
// SAFETY: Shared references only invoke thread-safe monitor clear functions or read immutable
// metadata (`processor_count`, raw pointer identity).
unsafe impl Sync for ExclusiveMonitorInner {}

impl ExclusiveMonitorInner {
    pub(crate) const fn raw_ptr(&self) -> *mut ViberdenExclusiveMonitorHandle {
        self.raw
    }

    pub(crate) const fn processor_count(&self) -> u32 {
        self.processor_count
    }

    pub(crate) const fn image_id(&self) -> NonZeroU64 {
        self.image.image_id()
    }

    pub(crate) const fn image_kind(&self) -> DynarmicImageKind {
        self.image.kind()
    }
}

impl Drop for ExclusiveMonitorInner {
    fn drop(&mut self) {
        // SAFETY: `self.raw` was created by `monitor_create` and is guaranteed live until this
        // final `Arc` strong reference drops (strictly after all `DynarmicA64` cores).
        unsafe {
            (self.destroy_fn)(self.raw);
        }
    }
}

/// RAII wrapper for a session-scoped `ViberdenExclusiveMonitorHandle`.
#[derive(Debug, Clone)]
pub struct ExclusiveMonitor {
    inner: Arc<ExclusiveMonitorInner>,
}

impl ExclusiveMonitor {
    /// Creates a new shared exclusive monitor for `processor_count` virtual cores (`1..=256`).
    pub fn new(
        image: LoadedDynarmicImage,
        processor_count: u32,
    ) -> Result<Self, DynarmicLoadError> {
        if processor_count == 0 || processor_count > MAX_PROCESSOR_COUNT {
            return Err(DynarmicLoadError::InvalidProcessorCount { processor_count });
        }
        let mut raw: *mut ViberdenExclusiveMonitorHandle = ptr::null_mut();
        // SAFETY: `&raw mut raw` is a valid aligned out-pointer for `monitor_create`.
        let status = unsafe { (image.vtable.monitor_create)(processor_count, &raw mut raw) };
        if status != VIBERDEN_STATUS_OK {
            return Err(DynarmicLoadError::MonitorCreateFailed { status });
        }
        if raw.is_null() {
            return Err(DynarmicLoadError::MonitorNullHandle);
        }
        let destroy_fn = image.vtable.monitor_destroy;
        Ok(Self {
            inner: Arc::new(ExclusiveMonitorInner {
                raw,
                processor_count,
                destroy_fn,
                image,
            }),
        })
    }

    /// Returns the number of virtual processors configured for this monitor.
    #[must_use]
    pub fn processor_count(&self) -> u32 {
        self.inner.processor_count()
    }

    /// Returns the process-unique identifier of the image that created this monitor (`R4`).
    #[must_use]
    pub fn image_id(&self) -> NonZeroU64 {
        self.inner.image_id()
    }

    /// Returns the image variant that created this monitor (`R4`).
    #[must_use]
    pub fn image_kind(&self) -> DynarmicImageKind {
        self.inner.image_kind()
    }

    /// Returns the raw C handle pointer for constructing `ViberdenCpuConfig`.
    #[must_use]
    pub fn raw_ptr(&self) -> *mut ViberdenExclusiveMonitorHandle {
        self.inner.raw_ptr()
    }

    /// Clears exclusive reservations for all processors in the monitor.
    pub fn clear(&self) -> Result<(), u32> {
        // SAFETY: `self.inner.raw` is valid while `self.inner` is alive.
        let status = unsafe { (self.inner.image.vtable().monitor_clear)(self.inner.raw) };
        if status == VIBERDEN_STATUS_OK {
            Ok(())
        } else {
            Err(status)
        }
    }

    /// Clears the exclusive reservation for a single `processor_id`.
    pub fn clear_processor(&self, processor_id: u32) -> Result<(), u32> {
        // SAFETY: `self.inner.raw` is valid while `self.inner` is alive.
        let status = unsafe {
            (self.inner.image.vtable().monitor_clear_processor)(self.inner.raw, processor_id)
        };
        if status == VIBERDEN_STATUS_OK {
            Ok(())
        } else {
            Err(status)
        }
    }

    pub(crate) fn inner(&self) -> Arc<ExclusiveMonitorInner> {
        Arc::clone(&self.inner)
    }
}

#[cfg(test)]
mod tests {
    use std::ffi::{c_char, c_void};
    use std::sync::atomic::{AtomicU32, AtomicUsize, Ordering};

    use super::*;
    use crate::abi::{
        VIBERDEN_DYNARMIC_ABI_VERSION, VIBERDEN_STATUS_INTERNAL_ERROR,
        VIBERDEN_STATUS_INVALID_ARGUMENT, ViberdenCpuConfig, ViberdenCpuContext,
        ViberdenDynarmicCallbacks, ViberdenDynarmicHandle, ViberdenHaltInfo,
    };

    static MONITOR_DESTROYS: AtomicUsize = AtomicUsize::new(0);
    static MONITOR_CLEARS: AtomicUsize = AtomicUsize::new(0);
    static LAST_CLEARED_PROC: AtomicU32 = AtomicU32::new(u32::MAX);

    unsafe extern "C" fn mock_abi_info_base(out: *mut ViberdenDynarmicAbiInfo) -> u32 {
        if out.is_null() {
            return VIBERDEN_STATUS_INVALID_ARGUMENT;
        }
        // SAFETY: Test caller passes a valid aligned pointer.
        unsafe {
            *out = ViberdenDynarmicAbiInfo {
                abi_version: VIBERDEN_DYNARMIC_ABI_VERSION,
                struct_size: 128,
                image_kind: DynarmicImageKind::Base as u32,
                backend_arch: DynarmicBackendArch::X86_64 as u32,
                config_struct_size: 80,
                callbacks_struct_size: 240,
                context_struct_size: 808,
                halt_info_struct_size: 48,
                memory_fault_out_struct_size: 32,
                flags: 0,
                supported_jit_off_mask: 0,
                supported_host_feature_mask: 0x07FF,
                build_id: [0; 64],
                supported_config_flags: crate::abi::CONFIG_FLAGS_ALL_KNOWN,
                reserved: 0,
            };
        }
        VIBERDEN_STATUS_OK
    }

    unsafe extern "C" fn mock_abi_info_fail(_: *mut ViberdenDynarmicAbiInfo) -> u32 {
        VIBERDEN_STATUS_INTERNAL_ERROR
    }

    unsafe extern "C" fn mock_opt_bit_by_name(name: *const c_char) -> i32 {
        if name.is_null() {
            return -1;
        }
        // SAFETY: Test passes a valid CStr pointer.
        let s = unsafe { CStr::from_ptr(name) };
        match s.to_bytes() {
            b"superblock" => 0,
            b"uzalias" => 18,
            _ => -1,
        }
    }

    unsafe extern "C" fn mock_monitor_create(
        count: u32,
        out: *mut *mut ViberdenExclusiveMonitorHandle,
    ) -> u32 {
        if count == 0 || out.is_null() {
            return VIBERDEN_STATUS_INVALID_ARGUMENT;
        }
        let boxed = Box::new(count);
        // SAFETY: Test caller passes valid out-pointer; freed in `mock_monitor_destroy`.
        unsafe {
            *out = Box::into_raw(boxed).cast::<ViberdenExclusiveMonitorHandle>();
        }
        VIBERDEN_STATUS_OK
    }

    unsafe extern "C" fn mock_monitor_create_null(
        _: u32,
        out: *mut *mut ViberdenExclusiveMonitorHandle,
    ) -> u32 {
        // SAFETY: Test caller passes valid out-pointer.
        unsafe {
            *out = ptr::null_mut();
        }
        VIBERDEN_STATUS_OK
    }

    unsafe extern "C" fn mock_monitor_create_fail(
        _: u32,
        _: *mut *mut ViberdenExclusiveMonitorHandle,
    ) -> u32 {
        VIBERDEN_STATUS_INTERNAL_ERROR
    }

    unsafe extern "C" fn mock_monitor_destroy(ptr: *mut ViberdenExclusiveMonitorHandle) {
        if !ptr.is_null() {
            MONITOR_DESTROYS.fetch_add(1, Ordering::SeqCst);
            // SAFETY: Allocated by `mock_monitor_create` via `Box::into_raw`.
            let _ = unsafe { Box::from_raw(ptr.cast::<u32>()) };
        }
    }

    unsafe extern "C" fn mock_monitor_clear(_: *mut ViberdenExclusiveMonitorHandle) -> u32 {
        MONITOR_CLEARS.fetch_add(1, Ordering::SeqCst);
        VIBERDEN_STATUS_OK
    }

    unsafe extern "C" fn mock_monitor_clear_proc(
        _: *mut ViberdenExclusiveMonitorHandle,
        id: u32,
    ) -> u32 {
        if id >= 4 {
            return VIBERDEN_STATUS_INVALID_ARGUMENT;
        }
        LAST_CLEARED_PROC.store(id, Ordering::SeqCst);
        VIBERDEN_STATUS_OK
    }

    unsafe extern "C" fn noop_create(
        _: *const ViberdenCpuConfig,
        _: *const ViberdenDynarmicCallbacks,
        _: *mut *mut ViberdenDynarmicHandle,
    ) -> u32 {
        VIBERDEN_STATUS_INTERNAL_ERROR
    }
    unsafe extern "C" fn noop_destroy(_: *mut ViberdenDynarmicHandle) {}
    unsafe extern "C" fn noop_run(
        _: *mut ViberdenDynarmicHandle,
        _: *mut c_void,
        _: *mut ViberdenHaltInfo,
    ) -> u32 {
        VIBERDEN_STATUS_INTERNAL_ERROR
    }
    unsafe extern "C" fn noop_handle(_: *mut ViberdenDynarmicHandle) -> u32 {
        VIBERDEN_STATUS_OK
    }
    unsafe extern "C" fn noop_get_ctx(
        _: *const ViberdenDynarmicHandle,
        _: *mut ViberdenCpuContext,
    ) -> u32 {
        VIBERDEN_STATUS_OK
    }
    unsafe extern "C" fn noop_set_ctx(
        _: *mut ViberdenDynarmicHandle,
        _: *const ViberdenCpuContext,
    ) -> u32 {
        VIBERDEN_STATUS_OK
    }
    unsafe extern "C" fn noop_set_tpidrro(_: *mut ViberdenDynarmicHandle, _: u64) -> u32 {
        VIBERDEN_STATUS_OK
    }
    unsafe extern "C" fn noop_inv_range(_: *mut ViberdenDynarmicHandle, _: u64, _: u64) -> u32 {
        VIBERDEN_STATUS_OK
    }

    fn mock_vtable(abi_info: crate::abi::AbiInfoFn) -> ViberdenDynarmicVtable {
        ViberdenDynarmicVtable {
            abi_info,
            opt_bit_by_name: mock_opt_bit_by_name,
            monitor_create: mock_monitor_create,
            monitor_destroy: mock_monitor_destroy,
            monitor_clear: mock_monitor_clear,
            monitor_clear_processor: mock_monitor_clear_proc,
            create: noop_create,
            create_with_page_table: None,
            create_with_fastmem_tables: None,
            dump_block_map: None,
            destroy: noop_destroy,
            run: noop_run,
            step: noop_run,
            halt_execution: noop_handle,
            clear_halt: noop_handle,
            get_context: noop_get_ctx,
            set_context: noop_set_ctx,
            set_tpidrro_el0: noop_set_tpidrro,
            invalidate_cache_range: noop_inv_range,
            clear_cache: noop_handle,
            clear_exclusive_state: noop_handle,
            cold_blocks: None,
        }
    }

    #[test]
    fn image_registry_enforces_single_variant_and_reuses_across_sessions() {
        let registry = ImageRegistry::new();
        assert!(registry.loaded().unwrap().is_none());

        let mut resolver_calls = 0_u32;
        let img1 = registry
            .get_or_register(DynarmicImageKind::Base, |_| {
                resolver_calls = resolver_calls.saturating_add(1);
                Ok(mock_vtable(mock_abi_info_base))
            })
            .unwrap();
        assert_eq!(resolver_calls, 1);
        assert_eq!(img1.kind(), DynarmicImageKind::Base);
        assert_eq!(img1.arch(), DynarmicBackendArch::X86_64);
        assert_eq!(img1.abi_info().struct_size, 128);
        assert_eq!(
            registry.loaded().unwrap().map(|i| i.kind()),
            Some(DynarmicImageKind::Base)
        );

        // Second session requesting the same variant reuses without invoking resolver.
        let img2 = registry
            .get_or_register(DynarmicImageKind::Base, |_| {
                resolver_calls = resolver_calls.saturating_add(1);
                Ok(mock_vtable(mock_abi_info_base))
            })
            .unwrap();
        assert_eq!(resolver_calls, 1);
        assert_eq!(img2.kind(), DynarmicImageKind::Base);
        assert_eq!(img1.image_id(), img2.image_id());

        // A separate registration receives a distinct monotonic image_id.
        let other_registry = ImageRegistry::new();
        let img3 = other_registry
            .get_or_register(DynarmicImageKind::Base, |_| {
                Ok(mock_vtable(mock_abi_info_base))
            })
            .unwrap();
        assert_ne!(img1.image_id(), img3.image_id());

        // Requesting a different variant fails closed without invoking resolver.
        let err = registry
            .get_or_register(DynarmicImageKind::Fast, |_| {
                resolver_calls = resolver_calls.saturating_add(1);
                Ok(mock_vtable(mock_abi_info_base))
            })
            .unwrap_err();
        assert_eq!(resolver_calls, 1);
        assert_eq!(
            err,
            DynarmicLoadError::AnotherImageAlreadyLoaded {
                loaded: DynarmicImageKind::Base,
                requested: DynarmicImageKind::Fast,
            }
        );

        // opt_bit_by_name lookup works for known and unknown names.
        assert_eq!(img1.opt_bit_by_name(c"superblock"), Some(0));
        assert_eq!(img1.opt_bit_by_name(c"uzalias"), Some(18));
        assert_eq!(img1.opt_bit_by_name(c"unknown_opt"), None);
    }

    #[test]
    fn image_registry_propagates_abi_info_and_validation_errors() {
        let reg_fail = ImageRegistry::new();
        assert_eq!(
            reg_fail
                .get_or_register(DynarmicImageKind::Base, |_| {
                    Ok(mock_vtable(mock_abi_info_fail))
                })
                .unwrap_err(),
            DynarmicLoadError::AbiInfoFailed {
                status: VIBERDEN_STATUS_INTERNAL_ERROR
            }
        );
        // Failed load leaves registry empty.
        assert!(reg_fail.loaded().unwrap().is_none());

        // Mismatched image_kind fails validation and leaves registry empty.
        let err = reg_fail
            .get_or_register(DynarmicImageKind::Fast, |_| {
                Ok(mock_vtable(mock_abi_info_base))
            })
            .unwrap_err();
        assert!(matches!(
            err,
            DynarmicLoadError::Validation(AbiValidationError::ImageKindMismatch { .. })
        ));
        assert!(reg_fail.loaded().unwrap().is_none());

        // Process singleton is accessible and returns the exact same static address.
        let p1 = process_image_registry();
        let p2 = process_image_registry();
        assert!(ptr::eq(p1, p2));
        assert!(p1.loaded().is_ok());
    }

    #[test]
    fn exclusive_monitor_raii_lifecycle_and_errors() {
        let registry = ImageRegistry::new();
        let img = registry
            .get_or_register(DynarmicImageKind::Base, |_| {
                Ok(mock_vtable(mock_abi_info_base))
            })
            .unwrap();

        // Invalid processor counts rejected.
        assert_eq!(
            ExclusiveMonitor::new(img.clone(), 0).unwrap_err(),
            DynarmicLoadError::InvalidProcessorCount { processor_count: 0 }
        );
        assert_eq!(
            ExclusiveMonitor::new(img.clone(), MAX_PROCESSOR_COUNT + 1).unwrap_err(),
            DynarmicLoadError::InvalidProcessorCount {
                processor_count: MAX_PROCESSOR_COUNT + 1
            }
        );

        // Null handle and create failure rejected.
        let mut img_null = img.clone();
        img_null.vtable.monitor_create = mock_monitor_create_null;
        assert_eq!(
            ExclusiveMonitor::new(img_null, 4).unwrap_err(),
            DynarmicLoadError::MonitorNullHandle
        );
        let mut img_fail = img.clone();
        img_fail.vtable.monitor_create = mock_monitor_create_fail;
        assert_eq!(
            ExclusiveMonitor::new(img_fail, 4).unwrap_err(),
            DynarmicLoadError::MonitorCreateFailed {
                status: VIBERDEN_STATUS_INTERNAL_ERROR
            }
        );

        // Valid lifecycle: clear / clear_processor / destroy only on final Arc drop.
        let before_destroys = MONITOR_DESTROYS.load(Ordering::SeqCst);
        let before_clears = MONITOR_CLEARS.load(Ordering::SeqCst);
        let mon = ExclusiveMonitor::new(img.clone(), 4).unwrap();
        assert_eq!(mon.processor_count(), 4);
        assert_eq!(mon.image_id(), img.image_id());
        assert_eq!(mon.image_kind(), DynarmicImageKind::Base);
        assert!(!mon.raw_ptr().is_null());
        assert_eq!(mon.clear(), Ok(()));
        assert_eq!(MONITOR_CLEARS.load(Ordering::SeqCst), before_clears + 1);
        assert_eq!(mon.clear_processor(2), Ok(()));
        assert_eq!(LAST_CLEARED_PROC.load(Ordering::SeqCst), 2);
        assert_eq!(
            mon.clear_processor(9),
            Err(VIBERDEN_STATUS_INVALID_ARGUMENT)
        );

        let held_by_core = mon.inner();
        drop(mon);
        // Monitor must NOT be destroyed while a core still holds `Arc<ExclusiveMonitorInner>`.
        assert_eq!(MONITOR_DESTROYS.load(Ordering::SeqCst), before_destroys);
        drop(held_by_core);
        assert_eq!(MONITOR_DESTROYS.load(Ordering::SeqCst), before_destroys + 1);
    }

    #[test]
    fn load_error_display_and_source() {
        let validation =
            DynarmicLoadError::Validation(AbiValidationError::UnknownBackendArch { actual: 9 });
        assert!(validation.source().is_some());
        assert_ne!(validation.to_string(), "");

        let others = [
            DynarmicLoadError::AnotherImageAlreadyLoaded {
                loaded: DynarmicImageKind::Base,
                requested: DynarmicImageKind::Fast,
            },
            DynarmicLoadError::ConflictingLibraryPath {
                loaded: PathBuf::from("/a/libbase.so"),
                requested: PathBuf::from("/b/libbase.so"),
            },
            DynarmicLoadError::InvalidLibraryPath {
                reason: "library path is empty",
            },
            DynarmicLoadError::LibraryOpenFailed {
                detail: String::from("not found"),
            },
            DynarmicLoadError::MissingSymbol {
                symbol: "viberden_dynarmic_clear_cache",
                detail: String::from("symbol missing"),
            },
            DynarmicLoadError::AbiInfoFailed { status: 8 },
            DynarmicLoadError::InvalidProcessorCount { processor_count: 0 },
            DynarmicLoadError::MonitorCreateFailed { status: 6 },
            DynarmicLoadError::MonitorNullHandle,
            DynarmicLoadError::RegistryPoisoned,
        ];
        for err in others {
            assert!(err.source().is_none());
            assert_ne!(err.to_string(), "");
        }
    }

    #[test]
    fn load_from_path_loads_real_smoke_library_reuses_and_rejects_mismatch() {
        let registry = ImageRegistry::new();
        let smoke_path = crate::smoke_library_path();

        let img1 = registry
            .load_from_path(DynarmicImageKind::Base, smoke_path)
            .unwrap();
        assert_eq!(img1.kind(), DynarmicImageKind::Base);
        assert_eq!(img1.abi_info().struct_size, 128);
        assert_eq!(img1.opt_bit_by_name(c"superblock"), Some(0));
        assert_eq!(img1.opt_bit_by_name(c"block_linking"), Some(1));
        assert_eq!(img1.opt_bit_by_name(c"does_not_exist"), None);

        // Second call with same variant and equivalent normalized path reuses idempotently.
        let equivalent_path = smoke_path
            .parent()
            .unwrap()
            .join(".")
            .join(smoke_path.file_name().unwrap());
        let img2 = registry
            .load_from_path(DynarmicImageKind::Base, &equivalent_path)
            .unwrap();
        assert_eq!(img1.image_id(), img2.image_id());

        // Same variant with a different path fails closed with ConflictingLibraryPath ([D7]).
        let other_path = crate::smoke_broken_library_path();
        let conflict_err = registry
            .load_from_path(DynarmicImageKind::Base, other_path)
            .unwrap_err();
        assert!(matches!(
            conflict_err,
            DynarmicLoadError::ConflictingLibraryPath { .. }
        ));

        // Different variant fails closed with AnotherImageAlreadyLoaded.
        let err = registry
            .load_from_path(DynarmicImageKind::Fast, smoke_path)
            .unwrap_err();
        assert_eq!(
            err,
            DynarmicLoadError::AnotherImageAlreadyLoaded {
                loaded: DynarmicImageKind::Base,
                requested: DynarmicImageKind::Fast,
            }
        );
    }

    #[test]
    fn load_from_path_rejects_invalid_paths_nonexistent_and_missing_symbol_library() {
        let registry = ImageRegistry::new();

        // Empty and relative paths fail with InvalidLibraryPath.
        assert_eq!(
            registry
                .load_from_path(DynarmicImageKind::Base, Path::new(""))
                .unwrap_err(),
            DynarmicLoadError::InvalidLibraryPath {
                reason: "library path is empty",
            }
        );
        assert_eq!(
            registry
                .load_from_path(DynarmicImageKind::Base, Path::new("relative/smoke.dll"))
                .unwrap_err(),
            DynarmicLoadError::InvalidLibraryPath {
                reason: "library path must be absolute",
            }
        );
        assert!(registry.loaded().unwrap().is_none());

        // Non-existent absolute path fails with LibraryOpenFailed and leaves registry empty.
        let nonexistent = crate::smoke_library_path().with_file_name("nonexistent_viberden_lib");
        assert!(matches!(
            registry
                .load_from_path(DynarmicImageKind::Base, &nonexistent)
                .unwrap_err(),
            DynarmicLoadError::LibraryOpenFailed { .. }
        ));
        assert!(registry.loaded().unwrap().is_none());

        // Broken smoke library missing `viberden_dynarmic_clear_cache` fails with MissingSymbol
        // and leaves registry empty.
        let broken_err = registry
            .load_from_path(DynarmicImageKind::Base, crate::smoke_broken_library_path())
            .unwrap_err();
        assert!(matches!(
            broken_err,
            DynarmicLoadError::MissingSymbol {
                symbol: "viberden_dynarmic_clear_cache",
                ..
            }
        ));
        assert!(registry.loaded().unwrap().is_none());

        // Requesting Fast against Base smoke library fails validation and rolls back.
        let mismatch_err = registry
            .load_from_path(DynarmicImageKind::Fast, crate::smoke_library_path())
            .unwrap_err();
        assert!(matches!(
            mismatch_err,
            DynarmicLoadError::Validation(AbiValidationError::ImageKindMismatch { .. })
        ));
        assert!(registry.loaded().unwrap().is_none());
    }

    #[test]
    fn cloned_image_keeps_os_library_alive_after_local_registry_drops() {
        let registry = ImageRegistry::new();
        let img = registry
            .load_from_path(DynarmicImageKind::Base, crate::smoke_library_path())
            .unwrap();
        let weak_backing = img
            .backing_weak()
            .expect("OS-loaded image must retain Arc<OsLibraryHandle>");
        assert!(weak_backing.upgrade().is_some());

        // Drop the local registry; the cloned `LoadedDynarmicImage` keeps the library alive.
        drop(registry);
        assert!(weak_backing.upgrade().is_some());
        assert_eq!(img.opt_bit_by_name(c"superblock"), Some(0));

        // ExclusiveMonitor also retains the backing library independently.
        let mon = ExclusiveMonitor::new(img.clone(), 2).unwrap();
        drop(img);
        assert!(weak_backing.upgrade().is_some());
        assert_eq!(mon.clear(), Ok(()));

        // Dropping the last owner releases the final Arc<OsLibraryHandle> and unloads the library.
        drop(mon);
        assert!(weak_backing.upgrade().is_none());
    }
}
