//! OS-agnostic dynamic library path validation, 18-symbol C ABI v1 vtable resolution, and
//! platform handle delegation (`os_loader_win` / `os_loader_unix`).

use std::ffi::{CStr, c_void};
use std::mem::{size_of, transmute_copy};
use std::path::Path;
use std::ptr::NonNull;
use std::sync::atomic::{AtomicU64, Ordering};

use crate::abi::{
    A32QueryAbiFn, AbiInfoFn, ColdBlockVtable, CoreA32ClearCacheFn, CoreA32ClearExclusiveStateFn,
    CoreA32ClearHaltFn, CoreA32CreateFn, CoreA32CreateWithFastmemTablesFn, CoreA32DestroyFn,
    CoreA32GetContextFn, CoreA32HaltExecutionFn, CoreA32InvalidateCacheRangeFn, CoreA32RunFn,
    CoreA32SetContextFn, CoreA32SetTpidruroFn, CoreA32StepFn, CoreClearCacheFn,
    CoreClearExclusiveStateFn, CoreClearHaltFn, CoreCreateFn, CoreCreateWithFastmemTablesFn,
    CoreCreateWithPageTableFn, CoreDestroyFn, CoreGetContextFn, CoreHaltExecutionFn,
    CoreInvalidateCacheRangeFn, CoreRunFn, CoreSetContextFn, CoreSetTpidrroEl0Fn, CoreStepFn,
    DumpBlockMapFn, MonitorClearFn, MonitorClearProcessorFn, MonitorCreateFn, MonitorDestroyFn,
    OptBitByNameFn, ViberdenDynarmicA32Vtable, ViberdenDynarmicVtable,
};
use crate::library::DynarmicLoadError;

#[cfg(unix)]
#[path = "os_loader_unix.rs"]
mod platform;
#[cfg(windows)]
#[path = "os_loader_win.rs"]
mod platform;

pub(crate) use platform::OsLibraryHandle;

static LIBRARY_CLOSE_FAILURES: AtomicU64 = AtomicU64::new(0);

/// Returns the total number of failed OS dynamic library unload calls (`FreeLibrary` / `dlclose`)
/// observed in this process (`[D7]`).
#[must_use]
pub fn library_close_failures() -> u64 {
    LIBRARY_CLOSE_FAILURES.load(Ordering::Relaxed)
}

pub(crate) fn record_library_close_failure() {
    LIBRARY_CLOSE_FAILURES.fetch_add(1, Ordering::Relaxed);
}

const SYM_ABI_INFO: &CStr = c"viberden_dynarmic_abi_info";
const SYM_OPT_BIT_BY_NAME: &CStr = c"viberden_dynarmic_opt_bit_by_name";
const SYM_MONITOR_CREATE: &CStr = c"viberden_dynarmic_monitor_create";
const SYM_MONITOR_DESTROY: &CStr = c"viberden_dynarmic_monitor_destroy";
const SYM_MONITOR_CLEAR: &CStr = c"viberden_dynarmic_monitor_clear";
const SYM_MONITOR_CLEAR_PROCESSOR: &CStr = c"viberden_dynarmic_monitor_clear_processor";
const SYM_CREATE: &CStr = c"viberden_dynarmic_create";
const SYM_CREATE_WITH_PAGE_TABLE: &CStr = c"viberden_dynarmic_create_with_page_table";
const SYM_CREATE_WITH_FASTMEM_TABLES: &CStr = c"viberden_dynarmic_create_with_fastmem_tables";
const SYM_DESTROY: &CStr = c"viberden_dynarmic_destroy";
const SYM_RUN: &CStr = c"viberden_dynarmic_run";
const SYM_STEP: &CStr = c"viberden_dynarmic_step";
const SYM_HALT_EXECUTION: &CStr = c"viberden_dynarmic_halt_execution";
const SYM_CLEAR_HALT: &CStr = c"viberden_dynarmic_clear_halt";
const SYM_GET_CONTEXT: &CStr = c"viberden_dynarmic_get_context";
const SYM_SET_CONTEXT: &CStr = c"viberden_dynarmic_set_context";
const SYM_SET_TPIDRRO_EL0: &CStr = c"viberden_dynarmic_set_tpidrro_el0";
const SYM_INVALIDATE_CACHE_RANGE: &CStr = c"viberden_dynarmic_invalidate_cache_range";
const SYM_CLEAR_CACHE: &CStr = c"viberden_dynarmic_clear_cache";
const SYM_CLEAR_EXCLUSIVE_STATE: &CStr = c"viberden_dynarmic_clear_exclusive_state";

const SYM_ENTER_COLD_BLOCK: &CStr = c"viberden_dynarmic_enter_cold_block";
const SYM_MARK_EXCLUSIVE: &CStr = c"viberden_dynarmic_mark_exclusive";
const SYM_KEEP_EXCLUSIVE: &CStr = c"viberden_dynarmic_keep_exclusive";
const SYM_STORE_EXCLUSIVE: &CStr = c"viberden_dynarmic_store_exclusive";
const SYM_CODE_STATS: &CStr = c"viberden_dynarmic_code_stats";
const SYM_TRANSLATE_AHEAD: &CStr = c"viberden_dynarmic_translate_ahead";
const SYM_TRANSLATED_BLOCKS: &CStr = c"viberden_dynarmic_translated_blocks";
const SYM_WATCH_RUNS: &CStr = c"viberden_dynarmic_watch_runs";
const SYM_RUN_BLOCKS: &CStr = c"viberden_dynarmic_run_blocks";
const SYM_DUMP_BLOCK_MAP: &CStr = c"viberden_dynarmic_dump_block_map";

const SYM_A32_QUERY_ABI: &CStr = c"viberden_dynarmic_a32_query_abi";
const SYM_A32_CREATE: &CStr = c"viberden_dynarmic_a32_create";
const SYM_A32_CREATE_WITH_FASTMEM_TABLES: &CStr =
    c"viberden_dynarmic_a32_create_with_fastmem_tables";
const SYM_A32_DESTROY: &CStr = c"viberden_dynarmic_a32_destroy";
const SYM_A32_RUN: &CStr = c"viberden_dynarmic_a32_run";
const SYM_A32_STEP: &CStr = c"viberden_dynarmic_a32_step";
const SYM_A32_HALT_EXECUTION: &CStr = c"viberden_dynarmic_a32_halt_execution";
const SYM_A32_CLEAR_HALT: &CStr = c"viberden_dynarmic_a32_clear_halt";
const SYM_A32_GET_CONTEXT: &CStr = c"viberden_dynarmic_a32_get_context";
const SYM_A32_SET_CONTEXT: &CStr = c"viberden_dynarmic_a32_set_context";
const SYM_A32_SET_TPIDRURO: &CStr = c"viberden_dynarmic_a32_set_tpidruro";
const SYM_A32_INVALIDATE_CACHE_RANGE: &CStr = c"viberden_dynarmic_a32_invalidate_cache_range";
const SYM_A32_CLEAR_CACHE: &CStr = c"viberden_dynarmic_a32_clear_cache";
const SYM_A32_CLEAR_EXCLUSIVE_STATE: &CStr = c"viberden_dynarmic_a32_clear_exclusive_state";

/// Normative list of the 18 mandatory C ABI v1 symbols exported by `dynarmic-base` /
/// `dynarmic-fast` (matching `include/viberden_dynarmic_v1.h:274-305`).
#[cfg(test)]
pub(crate) const REQUIRED_ABI_SYMBOLS: [&CStr; 18] = [
    SYM_ABI_INFO,
    SYM_OPT_BIT_BY_NAME,
    SYM_MONITOR_CREATE,
    SYM_MONITOR_DESTROY,
    SYM_MONITOR_CLEAR,
    SYM_MONITOR_CLEAR_PROCESSOR,
    SYM_CREATE,
    SYM_DESTROY,
    SYM_RUN,
    SYM_STEP,
    SYM_HALT_EXECUTION,
    SYM_CLEAR_HALT,
    SYM_GET_CONTEXT,
    SYM_SET_CONTEXT,
    SYM_SET_TPIDRRO_EL0,
    SYM_INVALIDATE_CACHE_RANGE,
    SYM_CLEAR_CACHE,
    SYM_CLEAR_EXCLUSIVE_STATE,
];

/// Abstract raw symbol lookup implemented by [`OsLibraryHandle`] and unit-test fakes.
pub(crate) trait SymbolResolver {
    fn resolve_raw(&self, symbol: &'static CStr) -> Result<NonNull<c_void>, DynarmicLoadError>;
}

/// Validates that `path` is non-empty, strictly absolute, and free of interior NUL bytes.
///
/// Enforces fail-closed rejection before invoking `LoadLibraryExW` (where relative paths are
/// undefined under `LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR`) or `dlopen`.
pub(crate) fn validate_library_path(path: &Path) -> Result<(), DynarmicLoadError> {
    let raw = path.as_os_str();
    if raw.is_empty() {
        return Err(DynarmicLoadError::InvalidLibraryPath {
            reason: "library path is empty",
        });
    }
    if !path.is_absolute() {
        return Err(DynarmicLoadError::InvalidLibraryPath {
            reason: "library path must be absolute",
        });
    }
    if raw.as_encoded_bytes().contains(&0) {
        return Err(DynarmicLoadError::InvalidLibraryPath {
            reason: "library path contains interior NUL byte",
        });
    }
    Ok(())
}

/// # Safety
/// `ptr` must be a valid exported `extern "C"` function pointer with the exact ABI signature `F`.
unsafe fn cast_symbol<F: Copy>(ptr: NonNull<c_void>) -> F {
    const {
        assert!(
            size_of::<F>() == size_of::<*const c_void>(),
            "C ABI function pointer size must equal host pointer width"
        );
    }
    let raw: *const c_void = ptr.as_ptr();
    // SAFETY: Caller guarantees `raw` points to a function with exact ABI signature `F`, and the
    // compile-time assertion above guarantees identical size.
    unsafe { transmute_copy(&raw) }
}

/// Resolves a single typed C ABI v1 function symbol from `resolver`.
///
/// # Safety
/// `resolver` must return a valid `extern "C"` function pointer matching signature `F` for `symbol`.
unsafe fn resolve_typed<R: SymbolResolver, F: Copy>(
    resolver: &R,
    symbol: &'static CStr,
) -> Result<F, DynarmicLoadError> {
    let ptr = resolver.resolve_raw(symbol)?;
    // SAFETY: Caller guarantees `resolver` returns a valid function pointer with signature `F`.
    Ok(unsafe { cast_symbol::<F>(ptr) })
}

/// Resolves the functions for cold blocks, which come all together or not at all.
///
/// # Safety
/// As [`resolve_vtable`].
unsafe fn resolve_cold_blocks<R: SymbolResolver>(
    resolver: &R,
) -> Result<Option<ColdBlockVtable>, DynarmicLoadError> {
    if resolver.resolve_raw(SYM_ENTER_COLD_BLOCK).is_err() {
        return Ok(None);
    }
    Ok(Some(ColdBlockVtable {
        // SAFETY: The symbol has the signature of the field in `include/viberden_dynarmic_v1.h`.
        enter: unsafe { resolve_typed(resolver, SYM_ENTER_COLD_BLOCK) }?,
        // SAFETY: Same invariant.
        mark_exclusive: unsafe { resolve_typed(resolver, SYM_MARK_EXCLUSIVE) }?,
        // SAFETY: Same invariant.
        keep_exclusive: unsafe { resolve_typed(resolver, SYM_KEEP_EXCLUSIVE) }?,
        // SAFETY: Same invariant.
        store_exclusive: unsafe { resolve_typed(resolver, SYM_STORE_EXCLUSIVE) }?,
        // SAFETY: Same invariant.
        code_stats: unsafe { resolve_typed(resolver, SYM_CODE_STATS) }?,
        // SAFETY: Same invariant.
        translate_ahead: unsafe { resolve_typed(resolver, SYM_TRANSLATE_AHEAD) }?,
        // SAFETY: Same invariant.
        translated_blocks: unsafe { resolve_typed(resolver, SYM_TRANSLATED_BLOCKS) }?,
        // SAFETY: Same invariant.
        watch_runs: unsafe { resolve_typed(resolver, SYM_WATCH_RUNS) }?,
        // SAFETY: Same invariant.
        run_blocks: unsafe { resolve_typed(resolver, SYM_RUN_BLOCKS) }?,
    }))
}

/// Resolves all 18 mandatory C ABI v1 symbols in deterministic order, failing closed on the first
/// missing or null symbol.
///
/// # Safety
/// Every symbol returned by `resolver` must match the corresponding `extern "C"` signature in
/// `include/viberden_dynarmic_v1.h`.
pub(crate) unsafe fn resolve_vtable<R: SymbolResolver>(
    resolver: &R,
) -> Result<ViberdenDynarmicVtable, DynarmicLoadError> {
    // SAFETY: Each symbol name matches the exact `extern "C"` function pointer typedef in `abi.rs`.
    let abi_info: AbiInfoFn = unsafe { resolve_typed(resolver, SYM_ABI_INFO) }?;
    // SAFETY: Same invariant for `viberden_dynarmic_opt_bit_by_name`.
    let opt_bit_by_name: OptBitByNameFn = unsafe { resolve_typed(resolver, SYM_OPT_BIT_BY_NAME) }?;
    // SAFETY: Same invariant for `viberden_dynarmic_monitor_create`.
    let monitor_create: MonitorCreateFn = unsafe { resolve_typed(resolver, SYM_MONITOR_CREATE) }?;
    // SAFETY: Same invariant for `viberden_dynarmic_monitor_destroy`.
    let monitor_destroy: MonitorDestroyFn =
        unsafe { resolve_typed(resolver, SYM_MONITOR_DESTROY) }?;
    // SAFETY: Same invariant for `viberden_dynarmic_monitor_clear`.
    let monitor_clear: MonitorClearFn = unsafe { resolve_typed(resolver, SYM_MONITOR_CLEAR) }?;
    // SAFETY: Same invariant for `viberden_dynarmic_monitor_clear_processor`.
    let monitor_clear_processor: MonitorClearProcessorFn =
        unsafe { resolve_typed(resolver, SYM_MONITOR_CLEAR_PROCESSOR) }?;
    // SAFETY: Same invariant for `viberden_dynarmic_create`.
    let create: CoreCreateFn = unsafe { resolve_typed(resolver, SYM_CREATE) }?;
    // SAFETY: Optional additive symbol matching `viberden_dynarmic_create_with_page_table`.
    let create_with_page_table: Option<CoreCreateWithPageTableFn> =
        unsafe { resolve_typed(resolver, SYM_CREATE_WITH_PAGE_TABLE) }.ok();
    // SAFETY: Optional additive symbol matching `viberden_dynarmic_create_with_fastmem_tables`.
    let create_with_fastmem_tables: Option<CoreCreateWithFastmemTablesFn> =
        unsafe { resolve_typed(resolver, SYM_CREATE_WITH_FASTMEM_TABLES) }.ok();
    // SAFETY: Optional diagnostic symbol matching `viberden_dynarmic_dump_block_map`.
    let dump_block_map: Option<DumpBlockMapFn> =
        unsafe { resolve_typed(resolver, SYM_DUMP_BLOCK_MAP) }.ok();
    // SAFETY: Same invariant for `viberden_dynarmic_destroy`.
    let destroy: CoreDestroyFn = unsafe { resolve_typed(resolver, SYM_DESTROY) }?;
    // SAFETY: Same invariant for `viberden_dynarmic_run`.
    let run: CoreRunFn = unsafe { resolve_typed(resolver, SYM_RUN) }?;
    // SAFETY: Same invariant for `viberden_dynarmic_step`.
    let step: CoreStepFn = unsafe { resolve_typed(resolver, SYM_STEP) }?;
    // SAFETY: Same invariant for `viberden_dynarmic_halt_execution`.
    let halt_execution: CoreHaltExecutionFn =
        unsafe { resolve_typed(resolver, SYM_HALT_EXECUTION) }?;
    // SAFETY: Same invariant for `viberden_dynarmic_clear_halt`.
    let clear_halt: CoreClearHaltFn = unsafe { resolve_typed(resolver, SYM_CLEAR_HALT) }?;
    // SAFETY: Same invariant for `viberden_dynarmic_get_context`.
    let get_context: CoreGetContextFn = unsafe { resolve_typed(resolver, SYM_GET_CONTEXT) }?;
    // SAFETY: Same invariant for `viberden_dynarmic_set_context`.
    let set_context: CoreSetContextFn = unsafe { resolve_typed(resolver, SYM_SET_CONTEXT) }?;
    // SAFETY: Same invariant for `viberden_dynarmic_set_tpidrro_el0`.
    let set_tpidrro_el0: CoreSetTpidrroEl0Fn =
        unsafe { resolve_typed(resolver, SYM_SET_TPIDRRO_EL0) }?;
    // SAFETY: Same invariant for `viberden_dynarmic_invalidate_cache_range`.
    let invalidate_cache_range: CoreInvalidateCacheRangeFn =
        unsafe { resolve_typed(resolver, SYM_INVALIDATE_CACHE_RANGE) }?;
    // SAFETY: Same invariant for `viberden_dynarmic_clear_cache`.
    let clear_cache: CoreClearCacheFn = unsafe { resolve_typed(resolver, SYM_CLEAR_CACHE) }?;
    // SAFETY: Same invariant for `viberden_dynarmic_clear_exclusive_state`.
    let clear_exclusive_state: CoreClearExclusiveStateFn =
        unsafe { resolve_typed(resolver, SYM_CLEAR_EXCLUSIVE_STATE) }?;
    // SAFETY: Same invariant for the functions of cold blocks.
    let cold_blocks = unsafe { resolve_cold_blocks(resolver) }?;

    Ok(ViberdenDynarmicVtable {
        abi_info,
        opt_bit_by_name,
        monitor_create,
        monitor_destroy,
        monitor_clear,
        monitor_clear_processor,
        create,
        create_with_page_table,
        create_with_fastmem_tables,
        dump_block_map,
        destroy,
        run,
        step,
        halt_execution,
        clear_halt,
        get_context,
        set_context,
        set_tpidrro_el0,
        invalidate_cache_range,
        clear_cache,
        clear_exclusive_state,
        cold_blocks,
    })
}

/// Probes the optional A32 discovery symbol `viberden_dynarmic_a32_query_abi` (`#250 [B1]`).
///
/// # Safety
/// If present, the exported symbol must match [`A32QueryAbiFn`].
pub(crate) unsafe fn resolve_a32_query_abi<R: SymbolResolver>(
    resolver: &R,
) -> Option<A32QueryAbiFn> {
    // SAFETY: Caller guarantees the symbol signature matches `A32QueryAbiFn`.
    unsafe { resolve_typed(resolver, SYM_A32_QUERY_ABI) }.ok()
}

/// Resolves all 12 additive A32 C ABI v1 symbols in deterministic order, failing closed on the
/// first missing or null symbol.
///
/// # Safety
/// Every symbol returned by `resolver` must match the corresponding `extern "C"` signature in
/// `include/viberden_dynarmic_v1.h`.
pub(crate) unsafe fn resolve_a32_vtable<R: SymbolResolver>(
    resolver: &R,
) -> Result<ViberdenDynarmicA32Vtable, DynarmicLoadError> {
    // SAFETY: Each symbol name matches the exact `extern "C"` function pointer typedef in `abi.rs`.
    let create: CoreA32CreateFn = unsafe { resolve_typed(resolver, SYM_A32_CREATE) }?;
    // SAFETY: Optional additive symbol, same invariant.
    let create_with_fastmem_tables: Option<CoreA32CreateWithFastmemTablesFn> =
        unsafe { resolve_typed(resolver, SYM_A32_CREATE_WITH_FASTMEM_TABLES) }.ok();
    // SAFETY: Same invariant for `viberden_dynarmic_a32_destroy`.
    let destroy: CoreA32DestroyFn = unsafe { resolve_typed(resolver, SYM_A32_DESTROY) }?;
    // SAFETY: Same invariant for `viberden_dynarmic_a32_run`.
    let run: CoreA32RunFn = unsafe { resolve_typed(resolver, SYM_A32_RUN) }?;
    // SAFETY: Same invariant for `viberden_dynarmic_a32_step`.
    let step: CoreA32StepFn = unsafe { resolve_typed(resolver, SYM_A32_STEP) }?;
    // SAFETY: Same invariant for `viberden_dynarmic_a32_halt_execution`.
    let halt_execution: CoreA32HaltExecutionFn =
        unsafe { resolve_typed(resolver, SYM_A32_HALT_EXECUTION) }?;
    // SAFETY: Same invariant for `viberden_dynarmic_a32_clear_halt`.
    let clear_halt: CoreA32ClearHaltFn = unsafe { resolve_typed(resolver, SYM_A32_CLEAR_HALT) }?;
    // SAFETY: Same invariant for `viberden_dynarmic_a32_get_context`.
    let get_context: CoreA32GetContextFn = unsafe { resolve_typed(resolver, SYM_A32_GET_CONTEXT) }?;
    // SAFETY: Same invariant for `viberden_dynarmic_a32_set_context`.
    let set_context: CoreA32SetContextFn = unsafe { resolve_typed(resolver, SYM_A32_SET_CONTEXT) }?;
    // SAFETY: Same invariant for `viberden_dynarmic_a32_set_tpidruro`.
    let set_tpidruro: CoreA32SetTpidruroFn =
        unsafe { resolve_typed(resolver, SYM_A32_SET_TPIDRURO) }?;
    // SAFETY: Same invariant for `viberden_dynarmic_a32_invalidate_cache_range`.
    let invalidate_cache_range: CoreA32InvalidateCacheRangeFn =
        unsafe { resolve_typed(resolver, SYM_A32_INVALIDATE_CACHE_RANGE) }?;
    // SAFETY: Same invariant for `viberden_dynarmic_a32_clear_cache`.
    let clear_cache: CoreA32ClearCacheFn = unsafe { resolve_typed(resolver, SYM_A32_CLEAR_CACHE) }?;
    // SAFETY: Same invariant for `viberden_dynarmic_a32_clear_exclusive_state`.
    let clear_exclusive_state: CoreA32ClearExclusiveStateFn =
        unsafe { resolve_typed(resolver, SYM_A32_CLEAR_EXCLUSIVE_STATE) }?;

    Ok(ViberdenDynarmicA32Vtable {
        create,
        create_with_fastmem_tables,
        destroy,
        run,
        step,
        halt_execution,
        clear_halt,
        get_context,
        set_context,
        set_tpidruro,
        invalidate_cache_range,
        clear_cache,
        clear_exclusive_state,
    })
}

/// Validates `path`, opens the shared library via the OS loader, and resolves all 18 C ABI v1
/// symbols. If symbol resolution fails, the handle drops immediately and unloads the library.
pub(crate) fn open_and_resolve(
    path: &Path,
) -> Result<(OsLibraryHandle, ViberdenDynarmicVtable), DynarmicLoadError> {
    validate_library_path(path)?;
    let handle = OsLibraryHandle::open(path)?;
    // SAFETY: The shared library implements the normative C ABI v1 header
    // `include/viberden_dynarmic_v1.h`, which is subsequently verified by `validate_abi_info`.
    let vtable = unsafe { resolve_vtable(&handle) }?;
    Ok((handle, vtable))
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;
    use std::ffi::OsString;
    use std::path::PathBuf;

    use super::*;

    struct FakeResolver {
        symbols: HashMap<&'static str, NonNull<c_void>>,
    }

    impl FakeResolver {
        fn complete() -> Self {
            let mut symbols = HashMap::new();
            for (idx, sym) in REQUIRED_ABI_SYMBOLS.iter().enumerate() {
                let addr = 0x1000_usize.saturating_add(idx.saturating_mul(0x10));
                let ptr = NonNull::new(std::ptr::without_provenance_mut(addr)).unwrap();
                symbols.insert(sym.to_str().unwrap(), ptr);
            }
            Self { symbols }
        }
    }

    impl SymbolResolver for FakeResolver {
        fn resolve_raw(&self, symbol: &'static CStr) -> Result<NonNull<c_void>, DynarmicLoadError> {
            let name = symbol.to_str().unwrap();
            self.symbols
                .get(name)
                .copied()
                .ok_or_else(|| DynarmicLoadError::MissingSymbol {
                    symbol: name,
                    detail: String::from("missing in fake resolver"),
                })
        }
    }

    fn absolute_sample_path() -> PathBuf {
        #[cfg(windows)]
        {
            PathBuf::from(r"C:\viberden\dynarmic_base.dll")
        }
        #[cfg(not(windows))]
        {
            PathBuf::from("/opt/viberden/libviberden_dynarmic_base.so")
        }
    }

    #[test]
    fn validate_library_path_rejects_empty_relative_and_interior_nul() {
        assert_eq!(
            validate_library_path(Path::new("")),
            Err(DynarmicLoadError::InvalidLibraryPath {
                reason: "library path is empty",
            })
        );
        assert_eq!(
            validate_library_path(Path::new("relative/libdynarmic.so")),
            Err(DynarmicLoadError::InvalidLibraryPath {
                reason: "library path must be absolute",
            })
        );

        let mut with_nul = OsString::from(absolute_sample_path().as_os_str());
        with_nul.push("\0tail");
        assert_eq!(
            validate_library_path(Path::new(&with_nul)),
            Err(DynarmicLoadError::InvalidLibraryPath {
                reason: "library path contains interior NUL byte",
            })
        );

        assert_eq!(validate_library_path(&absolute_sample_path()), Ok(()));
    }

    #[test]
    fn resolve_vtable_succeeds_for_complete_table_and_maps_each_symbol_uniquely() {
        let resolver = FakeResolver::complete();
        // SAFETY: Test only inspects resolved function pointer addresses without calling them.
        let vtable = unsafe { resolve_vtable(&resolver) }.unwrap();
        let addrs: [usize; 18] = [
            vtable.abi_info as usize,
            vtable.opt_bit_by_name as usize,
            vtable.monitor_create as usize,
            vtable.monitor_destroy as usize,
            vtable.monitor_clear as usize,
            vtable.monitor_clear_processor as usize,
            vtable.create as usize,
            vtable.destroy as usize,
            vtable.run as usize,
            vtable.step as usize,
            vtable.halt_execution as usize,
            vtable.clear_halt as usize,
            vtable.get_context as usize,
            vtable.set_context as usize,
            vtable.set_tpidrro_el0 as usize,
            vtable.invalidate_cache_range as usize,
            vtable.clear_cache as usize,
            vtable.clear_exclusive_state as usize,
        ];
        for (idx, addr) in addrs.iter().enumerate() {
            assert_eq!(*addr, 0x1000_usize.saturating_add(idx.saturating_mul(0x10)));
        }
    }

    #[test]
    fn resolve_vtable_fails_closed_when_any_required_symbol_is_missing() {
        for sym in REQUIRED_ABI_SYMBOLS {
            let name = sym.to_str().unwrap();
            let mut resolver = FakeResolver::complete();
            resolver.symbols.remove(name);
            // SAFETY: Test never calls resolved pointers.
            let err = unsafe { resolve_vtable(&resolver) }.unwrap_err();
            assert_eq!(
                err,
                DynarmicLoadError::MissingSymbol {
                    symbol: name,
                    detail: String::from("missing in fake resolver"),
                }
            );
        }
    }

    #[test]
    fn library_close_failures_counter_increments_on_record() {
        let before = library_close_failures();
        record_library_close_failure();
        assert_eq!(library_close_failures(), before.saturating_add(1));
    }

    const REQUIRED_A32_ABI_SYMBOLS: [&CStr; 12] = [
        SYM_A32_CREATE,
        SYM_A32_DESTROY,
        SYM_A32_RUN,
        SYM_A32_STEP,
        SYM_A32_HALT_EXECUTION,
        SYM_A32_CLEAR_HALT,
        SYM_A32_GET_CONTEXT,
        SYM_A32_SET_CONTEXT,
        SYM_A32_SET_TPIDRURO,
        SYM_A32_INVALIDATE_CACHE_RANGE,
        SYM_A32_CLEAR_CACHE,
        SYM_A32_CLEAR_EXCLUSIVE_STATE,
    ];

    #[test]
    fn resolve_a32_vtable_succeeds_and_fails_closed_when_any_symbol_missing() {
        let mut symbols = HashMap::new();
        for (idx, sym) in REQUIRED_A32_ABI_SYMBOLS.iter().enumerate() {
            let addr = 0x2000_usize.saturating_add(idx.saturating_mul(0x10));
            let ptr = NonNull::new(std::ptr::without_provenance_mut(addr)).unwrap();
            symbols.insert(sym.to_str().unwrap(), ptr);
        }
        let resolver = FakeResolver {
            symbols: symbols.clone(),
        };
        // SAFETY: Test only inspects resolved function pointer addresses without calling them.
        let vt = unsafe { resolve_a32_vtable(&resolver) }.unwrap();
        let addrs: [usize; 12] = [
            vt.create as usize,
            vt.destroy as usize,
            vt.run as usize,
            vt.step as usize,
            vt.halt_execution as usize,
            vt.clear_halt as usize,
            vt.get_context as usize,
            vt.set_context as usize,
            vt.set_tpidruro as usize,
            vt.invalidate_cache_range as usize,
            vt.clear_cache as usize,
            vt.clear_exclusive_state as usize,
        ];
        for (idx, addr) in addrs.iter().enumerate() {
            assert_eq!(*addr, 0x2000_usize.saturating_add(idx.saturating_mul(0x10)));
        }

        // An image may lack the optional one, but then it is not there to be called.
        assert!(vt.create_with_fastmem_tables.is_none());
        let mut with_tables = FakeResolver {
            symbols: symbols.clone(),
        };
        let name = SYM_A32_CREATE_WITH_FASTMEM_TABLES.to_str().unwrap();
        let ptr = NonNull::new(std::ptr::without_provenance_mut(0x3000)).unwrap();
        with_tables.symbols.insert(name, ptr);
        // SAFETY: Test only inspects resolved function pointer addresses without calling them.
        let vt = unsafe { resolve_a32_vtable(&with_tables) }.unwrap();
        assert_eq!(
            vt.create_with_fastmem_tables.map(|f| f as usize),
            Some(0x3000)
        );

        for sym in REQUIRED_A32_ABI_SYMBOLS {
            let name = sym.to_str().unwrap();
            let mut incomplete = FakeResolver {
                symbols: symbols.clone(),
            };
            incomplete.symbols.remove(name);
            // SAFETY: Test never calls resolved pointers.
            let err = unsafe { resolve_a32_vtable(&incomplete) }.unwrap_err();
            assert_eq!(
                err,
                DynarmicLoadError::MissingSymbol {
                    symbol: name,
                    detail: String::from("missing in fake resolver"),
                }
            );
        }
    }
}
