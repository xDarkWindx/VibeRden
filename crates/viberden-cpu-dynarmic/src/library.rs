//! Process-wide single-image registry (`PolicyBoundary::Process`) and RAII exclusive monitor.
//!
//! Enforces that at most one Dynarmic library variant (`dynarmic-base`, `dynarmic-fast`, or
//! `dynarmic-arm64`) is loaded per process, allows idempotent reuse across sequential sessions,
//! and enforces `core -> monitor` destruction order via `Arc<ExclusiveMonitorInner>`.

use std::error::Error;
use std::ffi::CStr;
use std::fmt;
use std::num::NonZeroU64;
use std::ptr;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use crate::abi::{
    AbiValidationError, DynarmicBackendArch, DynarmicImageKind, MAX_PROCESSOR_COUNT,
    MonitorDestroyFn, VIBERDEN_STATUS_OK, ViberdenDynarmicAbiInfo, ViberdenDynarmicVtable,
    ViberdenExclusiveMonitorHandle, validate_abi_info,
};

/// Fail-closed error returned when registering a Dynarmic image or creating an exclusive monitor.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum DynarmicLoadError {
    /// A different library variant is already registered in this process (`PolicyBoundary::Process`).
    AnotherImageAlreadyLoaded {
        /// Variant already loaded in this process.
        loaded: DynarmicImageKind,
        /// Conflicting variant requested.
        requested: DynarmicImageKind,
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
#[derive(Debug, Clone, Copy)]
pub struct LoadedDynarmicImage {
    image_id: NonZeroU64,
    kind: DynarmicImageKind,
    arch: DynarmicBackendArch,
    abi_info: ViberdenDynarmicAbiInfo,
    vtable: ViberdenDynarmicVtable,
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
}

/// Instantiable registry enforcing at most one Dynarmic image variant per process.
///
/// Reuses the registered image across sequential sessions when the same variant is requested,
/// and fails closed with [`DynarmicLoadError::AnotherImageAlreadyLoaded`] on any mismatch.
#[derive(Debug)]
pub struct ImageRegistry {
    slot: Mutex<Option<LoadedDynarmicImage>>,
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
        Ok(*guard)
    }

    /// Registers `requested` via `resolver` on first load, reuses it idempotently on subsequent
    /// calls for the same variant, and fails closed if another variant is already registered.
    #[cfg_attr(
        not(test),
        expect(
            dead_code,
            reason = "invoked by dynamic library loader once dynarmic-base/fast binaries are wired"
        )
    )]
    pub(crate) fn get_or_register<F>(
        &self,
        requested: DynarmicImageKind,
        resolver: F,
    ) -> Result<LoadedDynarmicImage, DynarmicLoadError>
    where
        F: FnOnce(DynarmicImageKind) -> Result<ViberdenDynarmicVtable, DynarmicLoadError>,
    {
        let mut guard = self
            .slot
            .lock()
            .map_err(|_| DynarmicLoadError::RegistryPoisoned)?;
        if let Some(existing) = *guard {
            if existing.kind == requested {
                return Ok(existing);
            }
            return Err(DynarmicLoadError::AnotherImageAlreadyLoaded {
                loaded: existing.kind,
                requested,
            });
        }

        let vtable = resolver(requested)?;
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
        };
        *guard = Some(entry);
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
    image_id: NonZeroU64,
    image_kind: DynarmicImageKind,
    vtable: ViberdenDynarmicVtable,
    destroy_fn: MonitorDestroyFn,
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
        self.image_id
    }

    pub(crate) const fn image_kind(&self) -> DynarmicImageKind {
        self.image_kind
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
        Ok(Self {
            inner: Arc::new(ExclusiveMonitorInner {
                raw,
                processor_count,
                image_id: image.image_id,
                image_kind: image.kind,
                vtable: image.vtable,
                destroy_fn: image.vtable.monitor_destroy,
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
        let status = unsafe { (self.inner.vtable.monitor_clear)(self.inner.raw) };
        if status == VIBERDEN_STATUS_OK {
            Ok(())
        } else {
            Err(status)
        }
    }

    /// Clears the exclusive reservation for a single `processor_id`.
    pub fn clear_processor(&self, processor_id: u32) -> Result<(), u32> {
        // SAFETY: `self.inner.raw` is valid while `self.inner` is alive.
        let status =
            unsafe { (self.inner.vtable.monitor_clear_processor)(self.inner.raw, processor_id) };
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
            ExclusiveMonitor::new(img, 0).unwrap_err(),
            DynarmicLoadError::InvalidProcessorCount { processor_count: 0 }
        );
        assert_eq!(
            ExclusiveMonitor::new(img, MAX_PROCESSOR_COUNT + 1).unwrap_err(),
            DynarmicLoadError::InvalidProcessorCount {
                processor_count: MAX_PROCESSOR_COUNT + 1
            }
        );

        // Null handle and create failure rejected.
        let mut img_null = img;
        img_null.vtable.monitor_create = mock_monitor_create_null;
        assert_eq!(
            ExclusiveMonitor::new(img_null, 4).unwrap_err(),
            DynarmicLoadError::MonitorNullHandle
        );
        let mut img_fail = img;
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
        let mon = ExclusiveMonitor::new(img, 4).unwrap();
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
}
