//! Layer 2 `unsafe` island for the VibeRden Dynarmic A64 C ABI v1 bridge.
//!
//! Isolates all raw FFI interactions with `dynarmic-base` / `dynarmic-fast` behind typed,
//! fail-closed Rust contracts from `viberden_types::cpu`.

pub mod a32;
pub mod abi;
pub mod convert;
pub mod library;
pub(crate) mod os_loader;
#[cfg(test)]
mod real_jit_tests;
pub mod trampoline;
pub(crate) mod wake;

use std::cell::Cell;
use std::error::Error;
use std::ffi::c_void;
use std::fmt;
use std::marker::PhantomData;
use std::path::{Path, PathBuf};
use std::ptr;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, OnceLock};
use std::time::Duration;

use viberden_cpu_interp::{BlockOwner, BlocksEnd, InterpA64};
use viberden_types::addr::{ByteLen, GuestVAddr};
use viberden_types::cpu::{
    CodeStats, CpuContext, CpuControlError, CpuCore, CpuEnv, CpuInterruptController,
    CpuInterruptHandle, CpuStateError, HaltReason, InternalFaultKind, InterruptControlError,
    InterruptMask, InterruptWake, JitBlockMapEntry, u128_to_le_u64_pair,
};

pub use a32::DynarmicA32;
pub use abi::{
    AbiValidationError, CoreExecutionMode, DynarmicBackendArch, DynarmicImageKind,
    FastmemFaultSiteMode, VIBERDEN_DYNARMIC_ABI_VERSION, ViberdenCpuConfig, ViberdenCpuContext,
    ViberdenCpuContextA32, ViberdenDynarmicA32AbiInfo, ViberdenDynarmicA32Handle,
    ViberdenDynarmicA32Vtable, ViberdenDynarmicAbiInfo, ViberdenDynarmicCallbacks,
    ViberdenDynarmicHandle, ViberdenDynarmicVtable, ViberdenExclusiveMonitorHandle,
    ViberdenHaltInfo, ViberdenMemoryFaultOut, validate_a32_abi_info, validate_abi_info,
    validate_callbacks, validate_cpu_config,
};
pub use convert::{
    AbiConversionError, RawHaltEvent, data_cache_op_from_raw, data_cache_op_to_raw, halt_priority,
    instruction_cache_op_from_raw, instruction_cache_op_to_raw, internal_fault_kind_from_raw,
    internal_fault_kind_to_raw, memory_access_from_raw, memory_access_to_raw,
    memory_fault_kind_from_raw, memory_fault_kind_to_raw, select_highest_priority_halt,
};
pub use library::{
    DynarmicLoadError, ExclusiveMonitor, ImageRegistry, LoadedDynarmicImage, process_image_registry,
};
pub use os_loader::library_close_failures;
pub use trampoline::build_callbacks;
use trampoline::with_store_callback;

use abi::{
    AHEAD_FAILED, CONFIG_FLAG_INTERPRET_COLD_BLOCKS, ColdBlockVtable, CoreClearExclusiveStateFn,
    VIBERDEN_STATUS_OK, ViberdenCodeStats, ViberdenJitBlockEntry,
};
use library::ExclusiveMonitorInner;
use wake::DynarmicWakeState;

/// Maximum number of A64 instructions translated into a single Dynarmic basic block (`[B3]`).
///
/// Matches `kMaxBlockInstructions` in `a64_translate.cpp` so deterministic tick budgets cannot
/// overrun unbounded straight-line guest instruction streams.
/// Maximum guest instructions per A64 block in `dynarmic-base` (`401a0ea`).
pub const DYNARMIC_MAX_BLOCK_INSTRUCTIONS: u64 = 64;

/// Maximum guest instructions per A64 superblock in `dynarmic-fast` (`max_superblock_insns`).
pub const DYNARMIC_FAST_MAX_BLOCK_INSTRUCTIONS: u64 = 72;

/// Returns the C++ compiler ID and version used to build the host/smoke C++20 bridge libraries
/// for build-time diagnostics (`[D4]`).
///
/// Runtime session logs MUST report [`LoadedDynarmicImage::abi_info`]'s `build_id` field instead,
/// because the dynamically loaded `dynarmic-base` / `dynarmic-fast` shared library may have been
/// compiled separately from the host Rust binary.
#[must_use]
pub const fn bridge_cxx_compiler() -> &'static str {
    env!("VIBERDEN_DYNARMIC_CXX_COMPILER")
}

/// Returns the path to the `viberden_dynarmic_base` shared library (`1.2.1b`).
#[must_use]
pub fn base_library_path() -> &'static Path {
    static PATH: OnceLock<PathBuf> = OnceLock::new();
    PATH.get_or_init(|| installed_or_built(Path::new(env!("VIBERDEN_DYNARMIC_BASE_LIB"))))
}

/// Returns the path to the `viberden_dynarmic_fast` shared library (`docs/architecture.md` §6.2).
#[must_use]
pub fn fast_library_path() -> &'static Path {
    static PATH: OnceLock<PathBuf> = OnceLock::new();
    PATH.get_or_init(|| installed_or_built(Path::new(env!("VIBERDEN_DYNARMIC_FAST_LIB"))))
}

fn installed_or_built(built: &Path) -> PathBuf {
    let exe = std::env::current_exe().ok();
    beside_or_built(exe.as_deref().and_then(Path::parent), built)
}

/// Prefers the copy beside the executable: a release folder may be moved, and it outlives the
/// build tree that `built` points into.
fn beside_or_built(exe_dir: Option<&Path>, built: &Path) -> PathBuf {
    exe_dir
        .zip(built.file_name())
        .map(|(dir, name)| dir.join(name))
        .filter(|beside| beside.is_file())
        .unwrap_or_else(|| built.to_path_buf())
}

#[cfg(test)]
pub(crate) fn smoke_library_path() -> &'static Path {
    Path::new(env!("VIBERDEN_DYNARMIC_SMOKE_LIB"))
}

#[cfg(test)]
pub(crate) fn smoke_broken_library_path() -> &'static Path {
    Path::new(env!("VIBERDEN_DYNARMIC_SMOKE_BROKEN_LIB"))
}

/// Owned, pinned host virtual-memory arena backing Dynarmic fastmem accesses (`R3`).
///
/// # Safety
/// Implementors must guarantee that for the entire lifetime of `self`:
/// - [`Self::arena_ptr`] returns a non-null, pinned, stable base pointer that is never reallocated
///   or unmapped while `self` is alive.
/// - [`Self::address_space_bits`] is in `12..=48`.
/// - [`Self::arena_size`] equals `1_u64 << self.address_space_bits()`, and the entire
///   `[arena_ptr, arena_ptr + arena_size)` virtual-address reservation remains mapped for the
///   entire lifetime of `self`.
pub unsafe trait FastmemArenaOwner: Send + Sync + fmt::Debug + 'static {
    /// Returns the non-null base pointer of the pinned fastmem virtual-memory arena.
    fn arena_ptr(&self) -> *mut c_void;

    /// Returns the fastmem virtual address space width in bits (`12..=48`).
    fn address_space_bits(&self) -> u32;

    /// Returns the fastmem arena reservation size in bytes (`1 << address_space_bits()`).
    fn arena_size(&self) -> u64;

    /// Returns the optional demand-zero software page table mirroring `ReadWrite` guest pages,
    /// or null when no software page table is enabled.
    fn page_table_ptr(&self) -> *mut *mut c_void {
        ptr::null_mut()
    }

    /// Returns the optional lock-free `ReadOnly` page bitmap `(ptr, word_count)` (1 bit per 4 KiB
    /// guest page), or `(null, 0)` when not enabled.
    fn ro_bitmap(&self) -> (*mut u64, usize) {
        (ptr::null_mut(), 0)
    }
}

#[derive(Debug)]
struct SharedFastmemArenaOwner {
    arena: Arc<viberden_host_mem::FastmemArena>,
    ptr: *mut c_void,
}

// SAFETY: `SharedFastmemArenaOwner` retains `Arc<FastmemArena>` (which is `Send + Sync`) so the
// pinned virtual-memory reservation behind `ptr` remains live for the entire lifetime of `self`.
unsafe impl Send for SharedFastmemArenaOwner {}

// SAFETY: `ptr` is an immutable pinned base address and `FastmemArena` synchronizes all OS VM
// mutations internally.
unsafe impl Sync for SharedFastmemArenaOwner {}

// SAFETY: `fastmem_arena_owner` requires `arena.active_fastmem_ptr()` to succeed (which only
// succeeds for `FastmemBackingMode::SharedPhysicalBacking` with a non-null pinned base),
// `address_space_bits` is validated in `12..=48`, and `arena_size == 1 << address_space_bits`.
unsafe impl FastmemArenaOwner for SharedFastmemArenaOwner {
    fn arena_ptr(&self) -> *mut c_void {
        self.ptr
    }

    fn address_space_bits(&self) -> u32 {
        self.arena.address_space_bits()
    }

    fn arena_size(&self) -> u64 {
        self.arena.arena_size()
    }

    fn page_table_ptr(&self) -> *mut *mut c_void {
        self.arena.page_table_ptr()
    }

    fn ro_bitmap(&self) -> (*mut u64, usize) {
        (self.arena.ro_bitmap_ptr(), self.arena.ro_bitmap_words())
    }
}

/// Safely wraps a shared-physical [`viberden_host_mem::FastmemArena`] as a lifetime-owning
/// [`FastmemArenaOwner`] for [`DynarmicA64::new_with_fastmem`] so Layer 3 callers remain
/// `#![forbid(unsafe_code)]`.
///
/// Fails closed with [`DynarmicCoreError::Validation`] if `arena` does not share physical DRAM
/// backing (`FastmemBackingMode::ProtectionMirrorOnly`).
pub fn fastmem_arena_owner(
    arena: Arc<viberden_host_mem::FastmemArena>,
) -> Result<Arc<dyn FastmemArenaOwner>, DynarmicCoreError> {
    let Ok(ptr) = arena.active_fastmem_ptr() else {
        return Err(DynarmicCoreError::Validation(
            AbiValidationError::InvalidConfig {
                reason: "FastmemArena does not share physical DRAM backing",
            },
        ));
    };
    Ok(Arc::new(SharedFastmemArenaOwner { arena, ptr }))
}

/// Error returned when creating a [`DynarmicA64`] core instance.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum DynarmicCoreError {
    /// Configuration or callback validation failed before calling into C++.
    Validation(AbiValidationError),
    /// `config.exclusive_monitor` did not match the supplied [`ExclusiveMonitor`].
    MonitorHandleMismatch,
    /// Supplied [`LoadedDynarmicImage`] and [`ExclusiveMonitor`] were registered from different
    /// library instances (`R4`).
    ImageMonitorMismatch {
        /// Variant of the image passed to core creation.
        core_image: DynarmicImageKind,
        /// Variant of the image that created the supplied monitor.
        monitor_image: DynarmicImageKind,
    },
    /// Safe [`DynarmicA64::new`] was given a non-null `config.fastmem_arena_ptr`; callers must
    /// use [`DynarmicA64::new_with_fastmem`] with a lifetime-owning [`FastmemArenaOwner`] (`R3`).
    FastmemRequiresOwner,
    /// `viberden_dynarmic_create` returned a non-zero C ABI status code.
    CreateFailed {
        /// Non-zero C ABI status code.
        status: u32,
    },
    /// `viberden_dynarmic_create` returned `OK` with a null core handle.
    NullHandle,
    /// Loaded Dynarmic image does not advertise `VIBERDEN_ABI_FLAG_SUPPORTS_A32`.
    A32NotSupported {
        /// Variant of the loaded image that lacks A32 support.
        image: DynarmicImageKind,
    },
}

impl fmt::Display for DynarmicCoreError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Validation(err) => write!(f, "Dynarmic core validation failed: {err}"),
            Self::MonitorHandleMismatch => {
                f.write_str("config.exclusive_monitor does not match supplied ExclusiveMonitor")
            }
            Self::ImageMonitorMismatch {
                core_image,
                monitor_image,
            } => write!(
                f,
                "Dynarmic image ({core_image}) does not match ExclusiveMonitor image ({monitor_image})"
            ),
            Self::FastmemRequiresOwner => f.write_str(
                "non-null fastmem_arena_ptr requires DynarmicA64::new_with_fastmem with a FastmemArenaOwner",
            ),
            Self::CreateFailed { status } => {
                write!(f, "viberden_dynarmic_create failed (status={status})")
            }
            Self::NullHandle => f.write_str("viberden_dynarmic_create returned null handle"),
            Self::A32NotSupported { image } => {
                write!(f, "Dynarmic image ({image}) does not support A32")
            }
        }
    }
}

impl Error for DynarmicCoreError {
    fn source(&self) -> Option<&(dyn Error + 'static)> {
        match self {
            Self::Validation(err) => Some(err),
            _ => None,
        }
    }
}

fn status_to_i32(status: u32) -> i32 {
    i32::try_from(status).unwrap_or(i32::MAX)
}

/// Dynarmic A64 CPU backend implementing [`CpuCore<E>`] over C ABI v1 with zero `dyn CpuEnv`
/// dispatch (`R1`, `[D-1.0.3c]`).
///
/// Exclusively owns its [`CpuInterruptController`] (`[B2]`), guards cross-thread wakes via
/// `DynarmicWakeState`, retains `Arc<ExclusiveMonitorInner>` and optional
/// `Arc<dyn FastmemArenaOwner>` so the core handle is always destroyed strictly before both the
/// shared [`ExclusiveMonitor`] (`[B1]`) and any fastmem arena (`R3`), and is intentionally
/// `Send + !Sync` so non-thread-safe handle queries such as `viberden_dynarmic_get_context` can
/// never be called concurrently across threads (`[B2]`).
pub struct DynarmicA64<E: CpuEnv> {
    vtable: ViberdenDynarmicVtable,
    wake_state: Arc<DynarmicWakeState>,
    interrupt_controller: CpuInterruptController,
    _monitor: Arc<ExclusiveMonitorInner>,
    _fastmem_arena: Option<Arc<dyn FastmemArenaOwner>>,
    // Declared after `_monitor` and `_fastmem_arena` so drop order is strictly
    // `core -> monitor -> fastmem_arena -> image (OsLibraryHandle)`.
    _image: LoadedDynarmicImage,
    configured_cntfrq_el0: u32,
    /// Runs the blocks that are not worth a translation, with the functions for that.
    cold: Option<(InterpA64, ColdBlockVtable)>,
    fatal_fault: Option<InternalFaultKind>,
    state_op_failures: AtomicU64,
    control_op_failures: AtomicU64,
    _env: PhantomData<fn(&mut E)>,
    _not_sync: PhantomData<Cell<()>>,
}

impl<E: CpuEnv> DynarmicA64<E> {
    /// Creates a new [`DynarmicA64`] core bound to `image`, `monitor`, and concrete environment
    /// type `E` without fastmem.
    ///
    /// Rejects any non-null `config.fastmem_arena_ptr` fail-closed with
    /// [`DynarmicCoreError::FastmemRequiresOwner`]; callers enabling fastmem must use
    /// [`Self::new_with_fastmem`] (`R3`).
    pub fn new(
        image: LoadedDynarmicImage,
        monitor: &ExclusiveMonitor,
        config: &ViberdenCpuConfig,
        mode: CoreExecutionMode,
    ) -> Result<Self, DynarmicCoreError> {
        if !config.fastmem_arena_ptr.is_null() {
            return Err(DynarmicCoreError::FastmemRequiresOwner);
        }
        Self::create_inner(image, monitor, config, mode, None)
    }

    /// Creates a new [`DynarmicA64`] core with fastmem backed by lifetime-owning `arena` (`R3`).
    ///
    /// Populates `fastmem_arena_ptr`, `fastmem_address_space_bits`, and `fastmem_arena_size`
    /// directly from `arena` and retains `Arc<dyn FastmemArenaOwner>` so the core handle is
    /// destroyed strictly before `arena` drops.
    pub fn new_with_fastmem(
        image: LoadedDynarmicImage,
        monitor: &ExclusiveMonitor,
        config: &ViberdenCpuConfig,
        mode: CoreExecutionMode,
        arena: Arc<dyn FastmemArenaOwner>,
    ) -> Result<Self, DynarmicCoreError> {
        let arena_ptr = arena.arena_ptr();
        if arena_ptr.is_null() {
            return Err(DynarmicCoreError::Validation(
                AbiValidationError::InvalidConfig {
                    reason: "FastmemArenaOwner returned null arena_ptr",
                },
            ));
        }
        let mut effective = *config;
        effective.fastmem_arena_ptr = arena_ptr;
        effective.fastmem_address_space_bits = arena.address_space_bits();
        effective.fastmem_arena_size = arena.arena_size();
        Self::create_inner(image, monitor, &effective, mode, Some(arena))
    }

    fn create_inner(
        image: LoadedDynarmicImage,
        monitor: &ExclusiveMonitor,
        config: &ViberdenCpuConfig,
        mode: CoreExecutionMode,
        fastmem_arena: Option<Arc<dyn FastmemArenaOwner>>,
    ) -> Result<Self, DynarmicCoreError> {
        if image.image_id() != monitor.image_id() {
            return Err(DynarmicCoreError::ImageMonitorMismatch {
                core_image: image.kind(),
                monitor_image: monitor.image_kind(),
            });
        }
        if config.exclusive_monitor != monitor.raw_ptr() {
            return Err(DynarmicCoreError::MonitorHandleMismatch);
        }
        validate_cpu_config(config, image.abi_info(), monitor.processor_count(), mode)
            .map_err(DynarmicCoreError::Validation)?;

        let callbacks = build_callbacks::<E>();
        validate_callbacks(&callbacks).map_err(DynarmicCoreError::Validation)?;

        let vtable = *image.vtable();
        let cold_blocks = if config.config_flags & CONFIG_FLAG_INTERPRET_COLD_BLOCKS == 0 {
            None
        } else {
            Some(vtable.cold_blocks.ok_or(DynarmicCoreError::Validation(
                AbiValidationError::InvalidConfig {
                    reason: "image has no functions for INTERPRET_COLD_BLOCKS",
                },
            ))?)
        };
        let mut raw_handle: *mut ViberdenDynarmicHandle = ptr::null_mut();
        let page_table = fastmem_arena
            .as_ref()
            .map_or(ptr::null_mut(), |a| a.page_table_ptr());
        let (ro_bitmap, ro_bitmap_words) = fastmem_arena
            .as_ref()
            .map_or((ptr::null_mut(), 0), |a| a.ro_bitmap());
        let status = if !page_table.is_null() || !ro_bitmap.is_null() {
            if let Some(create_with_tables) = vtable.create_with_fastmem_tables {
                // SAFETY: `config`, `callbacks`, `page_table`, `ro_bitmap`, and `raw_handle` are
                // valid aligned pointers for the duration of
                // `viberden_dynarmic_create_with_fastmem_tables`.
                unsafe {
                    create_with_tables(
                        config,
                        &raw const callbacks,
                        page_table,
                        ro_bitmap,
                        ro_bitmap_words,
                        &raw mut raw_handle,
                    )
                }
            } else if !page_table.is_null() {
                let create_with_pt =
                    vtable
                        .create_with_page_table
                        .ok_or(DynarmicCoreError::Validation(
                            AbiValidationError::InvalidConfig {
                                reason: "image lacks viberden_dynarmic_create_with_page_table",
                            },
                        ))?;
                // SAFETY: `config`, `callbacks`, `page_table`, and `raw_handle` are valid aligned
                // pointers for the duration of `viberden_dynarmic_create_with_page_table`.
                unsafe {
                    create_with_pt(
                        config,
                        &raw const callbacks,
                        page_table,
                        &raw mut raw_handle,
                    )
                }
            } else {
                // SAFETY: `config`, `callbacks`, and `raw_handle` are valid aligned pointers for
                // the duration of `viberden_dynarmic_create`.
                unsafe { (vtable.create)(config, &raw const callbacks, &raw mut raw_handle) }
            }
        } else {
            // SAFETY: `config`, `callbacks`, and `raw_handle` are valid aligned pointers for the
            // duration of `viberden_dynarmic_create`.
            unsafe { (vtable.create)(config, &raw const callbacks, &raw mut raw_handle) }
        };
        if status != VIBERDEN_STATUS_OK {
            return Err(DynarmicCoreError::CreateFailed { status });
        }
        if raw_handle.is_null() {
            return Err(DynarmicCoreError::NullHandle);
        }

        let wake_state = DynarmicWakeState::new(raw_handle, vtable.halt_execution, vtable.destroy);
        let interrupt_controller =
            CpuInterruptController::new(Some(Arc::clone(&wake_state) as Arc<dyn InterruptWake>));
        let cold = cold_blocks.map(|functions| {
            let interp = InterpA64::new().interrupted_by(interrupt_controller.handle());
            (interp, functions)
        });

        Ok(Self {
            vtable,
            wake_state,
            interrupt_controller,
            _monitor: monitor.inner(),
            _fastmem_arena: fastmem_arena,
            _image: image,
            configured_cntfrq_el0: config.cntfrq_el0,
            cold,
            fatal_fault: None,
            state_op_failures: AtomicU64::new(0),
            control_op_failures: AtomicU64::new(0),
            _env: PhantomData,
            _not_sync: PhantomData,
        })
    }

    /// Returns the number of failed `context`/`set_context`/`set_tpidrro_el0` operations (`[B1]`).
    #[must_use]
    pub fn state_op_failures(&self) -> u64 {
        self.state_op_failures.load(Ordering::Relaxed)
    }

    /// Returns the number of failed cache/exclusive control calls (`invalidate_cache_range`,
    /// `clear_cache`, `clear_exclusive_state`) (`R2`, `[D2]`).
    #[must_use]
    pub fn control_op_failures(&self) -> u64 {
        self.control_op_failures.load(Ordering::Relaxed)
    }

    /// Returns the number of `viberden_dynarmic_halt_execution` wake calls that returned a non-OK
    /// status (`[D2]`).
    #[must_use]
    pub fn wake_failures(&self) -> u64 {
        self.wake_state.wake_failures()
    }

    fn record_state_failure(&self) {
        self.state_op_failures.fetch_add(1, Ordering::Relaxed);
    }

    fn list_blocks(&self, list: abi::ListBlocksFn, out: &mut Vec<u64>) {
        let handle = self.wake_state.raw_handle();
        let mut count = 0;
        // SAFETY: `handle` is live or null, which the function refuses; without a buffer it only
        // writes `count`.
        unsafe { list(handle, ptr::null_mut(), 0, &raw mut count) };
        let mut blocks = vec![0; usize::try_from(count).unwrap_or(0)];
        // SAFETY: Same invariant, and `blocks` has room for `count` entries.
        unsafe { list(handle, blocks.as_mut_ptr(), count, &raw mut count) };
        out.append(&mut blocks);
    }

    fn record_control_failure(&mut self, fault_kind: InternalFaultKind) {
        self.control_op_failures.fetch_add(1, Ordering::Relaxed);
        if self.fatal_fault.is_none() {
            self.fatal_fault = Some(fault_kind);
        }
    }

    /// Interprets blocks up to one that is translated or has run often enough to be. `None`: the
    /// translated code goes on.
    fn run_cold_blocks(&mut self, env: &mut E) -> Option<HaltReason> {
        const BROKEN: InternalFaultKind = InternalFaultKind::BackendError;
        let Ok(ctx) = self.context() else {
            self.record_control_failure(BROKEN);
            return Some(HaltReason::InternalFault(BROKEN));
        };
        let Some((interp, functions)) = &mut self.cold else {
            return Some(HaltReason::InternalFault(InternalFaultKind::InvalidState));
        };
        interp.take_over(&ctx);
        let mut owner = ColdBlockOwner {
            handle: self.wake_state.raw_handle(),
            functions,
            clear_exclusive_state: self.vtable.clear_exclusive_state,
            interrupts: &self.interrupt_controller,
        };
        // The core stopped at the start of a block, so this run of it counts too.
        let end = if owner.enter(&ctx) {
            BlocksEnd::Entered
        } else {
            interp.run_blocks(env, &mut owner)
        };
        let ctx = interp.registers().clone();
        if end == BlocksEnd::NotHere {
            owner.translate(&ctx);
        }
        if self.set_context(&ctx).is_err() {
            // Its registers are those from before the blocks: it must not go on.
            self.record_control_failure(BROKEN);
            return Some(HaltReason::InternalFault(BROKEN));
        }
        match end {
            BlocksEnd::Halt(halt) => Some(halt),
            BlocksEnd::Entered | BlocksEnd::NotHere => None,
        }
    }

    fn execute_loop(&mut self, env: &mut E, is_step: bool) -> HaltReason {
        // R2: poisoned core immediately faults with zero backend execution.
        if let Some(fault) = self.fatal_fault {
            return HaltReason::InternalFault(fault);
        }

        // [D-1.0.3a]: CNTFRQ_EL0 of the environment must match core creation config.
        if env.cntfrq_el0() != self.configured_cntfrq_el0 {
            return HaltReason::InternalFault(InternalFaultKind::InvalidState);
        }

        loop {
            // C0: check pending interrupts first; in `run()` only, check ticks_remaining() == 0.
            if let Some(active) = self.interrupt_controller.active() {
                return HaltReason::Interrupt(active);
            }
            if !is_step && env.ticks_remaining() == 0 {
                return HaltReason::TicksExhausted;
            }

            let handle = self.wake_state.raw_handle();
            if handle.is_null() {
                return HaltReason::InternalFault(InternalFaultKind::InvalidState);
            }

            // C1: clear external halt bit (UserDefined1).
            // SAFETY: `handle` is non-null and exclusively owned by `&mut self`.
            let clear_status = unsafe { (self.vtable.clear_halt)(handle) };
            if clear_status != VIBERDEN_STATUS_OK {
                return HaltReason::InternalFault(InternalFaultKind::BackendError);
            }

            // C2: recheck pending interrupts after clearing UserDefined1 (SeqCst anti-lost-wakeup).
            if let Some(active) = self.interrupt_controller.active() {
                return HaltReason::Interrupt(active);
            }

            // C3: invoke JIT `run` or `step` passing `&mut E` directly (zero `dyn CpuEnv`).
            let mut halt_info = ViberdenHaltInfo::default();
            let env_ptr = ptr::from_mut(env).cast::<c_void>();
            let status = if is_step {
                // SAFETY: `handle` is exclusively owned by `&mut self`, `env_ptr` points to the
                // live `E` for the duration of this call (matching `build_callbacks::<E>()`), and
                // `halt_info` is a valid out-pointer.
                unsafe { (self.vtable.step)(handle, env_ptr, &raw mut halt_info) }
            } else {
                // SAFETY: Same invariants as `step` above.
                unsafe { (self.vtable.run)(handle, env_ptr, &raw mut halt_info) }
            };
            if status != VIBERDEN_STATUS_OK {
                return HaltReason::InternalFault(InternalFaultKind::BackendError);
            }

            // C4: decode halt info; reject step/run mismatch ([D-1.0.3b]) and retry from C0 on
            // spurious ExternalInterrupt.
            match RawHaltEvent::try_from(&halt_info) {
                Ok(RawHaltEvent::Resolved(reason)) => {
                    if (is_step && matches!(reason, HaltReason::TicksExhausted))
                        || (!is_step && matches!(reason, HaltReason::StepComplete))
                    {
                        return HaltReason::InternalFault(InternalFaultKind::InvalidState);
                    }
                    return reason;
                }
                Ok(RawHaltEvent::ExternalInterrupt) => {
                    if let Some(active) = self.interrupt_controller.active() {
                        return HaltReason::Interrupt(active);
                    }
                }
                Ok(RawHaltEvent::ColdBlock) if !is_step => {
                    if let Some(halt) = self.run_cold_blocks(env) {
                        return halt;
                    }
                }
                Ok(RawHaltEvent::ColdBlock) | Err(_) => {
                    return HaltReason::InternalFault(InternalFaultKind::InvalidState);
                }
            }
        }
    }
}

/// The core while its interpreter runs blocks.
struct ColdBlockOwner<'a> {
    /// Live, and the thread that runs the blocks owns it; it does not run meanwhile.
    handle: *mut ViberdenDynarmicHandle,
    functions: &'a ColdBlockVtable,
    clear_exclusive_state: CoreClearExclusiveStateFn,
    interrupts: &'a CpuInterruptController,
}

impl ColdBlockOwner<'_> {
    /// Has the core translate the block at `ctx.pc` whatever its count.
    fn translate(&self, ctx: &CpuContext) {
        // SAFETY: see `handle`.
        unsafe { (self.functions.enter)(self.handle, ctx.pc.get(), ctx.fpcr.raw(), 1) };
    }
}

// The status of the calls is not looked at: they only fail for a null handle, and `enter` then
// answers 1, so that the next `run` reports it.
impl BlockOwner for ColdBlockOwner<'_> {
    fn enter(&mut self, ctx: &CpuContext) -> bool {
        self.interrupts.active().is_some()
            // SAFETY: see `handle`.
            || unsafe { (self.functions.enter)(self.handle, ctx.pc.get(), ctx.fpcr.raw(), 0) } != 0
    }

    fn mark_exclusive(&mut self, addr: GuestVAddr) {
        // SAFETY: see `handle`.
        unsafe { (self.functions.mark_exclusive)(self.handle, addr.get()) };
    }

    fn keep_exclusive(&mut self, value: u128) {
        let [lo, hi] = u128_to_le_u64_pair(value);
        // SAFETY: see `handle`.
        unsafe { (self.functions.keep_exclusive)(self.handle, lo, hi) };
    }

    fn store_exclusive(&mut self, addr: GuestVAddr, store: impl FnMut(u128) -> bool) {
        let (function, data) = (self.functions.store_exclusive, addr.get());
        // SAFETY: see `handle`; the call returns before `with_store_callback` does.
        with_store_callback(store, |callback, store| unsafe {
            function(self.handle, data, callback, store);
        });
    }

    fn clear_exclusive(&mut self) {
        // SAFETY: see `handle`.
        unsafe { (self.clear_exclusive_state)(self.handle) };
    }
}

impl<E: CpuEnv> Drop for DynarmicA64<E> {
    fn drop(&mut self) {
        // Destroy the core handle (after draining all in-flight wake_core calls) strictly before
        // `self._monitor` and `self._fastmem_arena` drop afterward ([B1], R3).
        self.wake_state.close_and_destroy();
    }
}

impl<E: CpuEnv> fmt::Debug for DynarmicA64<E> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("DynarmicA64")
            .field("wake_state", &self.wake_state)
            .field("interrupt_controller", &self.interrupt_controller)
            .field("fatal_fault", &self.fatal_fault)
            .field("state_op_failures", &self.state_op_failures())
            .field("control_op_failures", &self.control_op_failures())
            .finish_non_exhaustive()
    }
}

impl<E: CpuEnv> CpuCore<E> for DynarmicA64<E> {
    fn run(&mut self, env: &mut E) -> HaltReason {
        self.execute_loop(env, false)
    }

    fn step(&mut self, env: &mut E) -> HaltReason {
        self.execute_loop(env, true)
    }

    fn context(&self) -> Result<CpuContext, CpuStateError> {
        let handle = self.wake_state.raw_handle();
        if handle.is_null() {
            self.record_state_failure();
            return Err(CpuStateError::InvalidState);
        }
        let mut raw_ctx = ViberdenCpuContext::default();
        // SAFETY: `handle` is live under `&self` on the owning guest CPU thread, and `raw_ctx` is
        // a valid writable out-pointer.
        let status = unsafe { (self.vtable.get_context)(handle, &raw mut raw_ctx) };
        if status != VIBERDEN_STATUS_OK {
            self.record_state_failure();
            return Err(CpuStateError::BackendFailure {
                code: status_to_i32(status),
            });
        }
        if let Ok(ctx) = CpuContext::try_from(&raw_ctx) {
            Ok(ctx)
        } else {
            self.record_state_failure();
            Err(CpuStateError::InvalidAbiPayload {
                reserved_bits: raw_ctx.reserved,
            })
        }
    }

    fn set_context(&mut self, ctx: &CpuContext) -> Result<(), CpuStateError> {
        let handle = self.wake_state.raw_handle();
        if handle.is_null() {
            self.record_state_failure();
            return Err(CpuStateError::InvalidState);
        }
        let raw_ctx = ViberdenCpuContext::from(ctx);
        // SAFETY: `handle` is exclusively owned by `&mut self`, and `raw_ctx` is valid for the call.
        let status = unsafe { (self.vtable.set_context)(handle, &raw const raw_ctx) };
        if status != VIBERDEN_STATUS_OK {
            self.record_state_failure();
            return Err(CpuStateError::BackendFailure {
                code: status_to_i32(status),
            });
        }
        Ok(())
    }

    fn set_tpidrro_el0(&mut self, val: u64) -> Result<(), CpuStateError> {
        let handle = self.wake_state.raw_handle();
        if handle.is_null() {
            self.record_state_failure();
            return Err(CpuStateError::InvalidState);
        }
        // SAFETY: `handle` is exclusively owned by `&mut self`.
        let status = unsafe { (self.vtable.set_tpidrro_el0)(handle, val) };
        if status != VIBERDEN_STATUS_OK {
            self.record_state_failure();
            return Err(CpuStateError::BackendFailure {
                code: status_to_i32(status),
            });
        }
        Ok(())
    }

    fn interrupt_handle(&self) -> CpuInterruptHandle {
        self.interrupt_controller.handle()
    }

    fn take_interrupt(
        &mut self,
        mask: InterruptMask,
    ) -> Result<InterruptMask, InterruptControlError> {
        self.interrupt_controller.take(mask)
    }

    fn invalidate_cache_range(
        &mut self,
        addr: GuestVAddr,
        len: ByteLen,
    ) -> Result<(), CpuControlError> {
        if len.is_zero() {
            return Ok(());
        }
        let clamped = len.get().min(u64::MAX.saturating_sub(addr.get()));
        if clamped == 0 {
            return Ok(());
        }
        let handle = self.wake_state.raw_handle();
        if handle.is_null() {
            self.record_control_failure(InternalFaultKind::InvalidState);
            return Err(CpuControlError::InvalidState);
        }
        // SAFETY: `handle` is exclusively owned by `&mut self`.
        let status = unsafe { (self.vtable.invalidate_cache_range)(handle, addr.get(), clamped) };
        if status != VIBERDEN_STATUS_OK {
            self.record_control_failure(InternalFaultKind::BackendError);
            return Err(CpuControlError::BackendFailure {
                code: status_to_i32(status),
            });
        }
        Ok(())
    }

    fn clear_cache(&mut self) -> Result<(), CpuControlError> {
        let handle = self.wake_state.raw_handle();
        if handle.is_null() {
            self.record_control_failure(InternalFaultKind::InvalidState);
            return Err(CpuControlError::InvalidState);
        }
        // SAFETY: `handle` is exclusively owned by `&mut self`.
        let status = unsafe { (self.vtable.clear_cache)(handle) };
        if status != VIBERDEN_STATUS_OK {
            self.record_control_failure(InternalFaultKind::BackendError);
            return Err(CpuControlError::BackendFailure {
                code: status_to_i32(status),
            });
        }
        Ok(())
    }

    fn code_stats(&self) -> CodeStats {
        let handle = self.wake_state.raw_handle();
        let Some((_, functions)) = &self.cold else {
            return CodeStats::default();
        };
        let mut raw = ViberdenCodeStats::default();
        // SAFETY: `handle` is live or null, which the function refuses, and `raw` is a valid
        // out-pointer.
        unsafe { (functions.code_stats)(handle, &raw mut raw) };
        CodeStats {
            cold_stops: raw.cold_stops,
            cold_runs: raw.cold_runs,
            translations: raw.translations,
            translation: Duration::from_nanos(raw.translation_ns),
            longest_translation: Duration::from_nanos(raw.longest_translation_ns),
        }
    }

    fn translate_ahead(&mut self, env: &mut E, blocks: &[u64], budget: Duration) -> usize {
        let handle = self.wake_state.raw_handle();
        let Some((_, functions)) = &self.cold else {
            return 0;
        };
        if self.fatal_fault.is_some() || handle.is_null() || blocks.is_empty() {
            return 0;
        }
        let count = u32::try_from(blocks.len()).unwrap_or(AHEAD_FAILED - 1);
        let budget = u64::try_from(budget.as_nanos()).unwrap_or(u64::MAX);
        let env = ptr::from_mut(env).cast::<c_void>();
        // SAFETY: `handle` is live and `&mut self` owns it, `env` is the `E` that the callbacks were
        // built for and outlives the call, and `blocks` has at least `count` entries.
        let done =
            unsafe { (functions.translate_ahead)(handle, env, blocks.as_ptr(), count, budget) };
        if done == AHEAD_FAILED {
            self.record_control_failure(InternalFaultKind::BackendError);
            return 0;
        }
        usize::try_from(done).unwrap_or(0)
    }

    fn translated_blocks(&self, out: &mut Vec<u64>) {
        if let Some((_, functions)) = &self.cold {
            self.list_blocks(functions.translated_blocks, out);
        }
    }

    fn watch_runs(&mut self, on: bool) {
        if let Some((_, functions)) = &self.cold {
            // SAFETY: the handle is live or null, which the function refuses, and `&mut self` owns it:
            // it does not run.
            unsafe { (functions.watch_runs)(self.wake_state.raw_handle(), u32::from(on)) };
        }
    }

    fn watched_blocks(&self, out: &mut Vec<u64>) {
        if let Some((_, functions)) = &self.cold {
            self.list_blocks(functions.run_blocks, out);
        }
    }

    fn dump_jit_block_map(&self, out: &mut Vec<JitBlockMapEntry>) {
        let Some(dump_fn) = self.vtable.dump_block_map else {
            return;
        };
        let handle = self.wake_state.raw_handle();
        if handle.is_null() {
            return;
        }
        let mut count: u32 = 0;
        // SAFETY: `handle` is live (non-null) and owned by `&self`; passing null `out_entries`
        // with `capacity = 0` queries the total compiled block count into `&raw mut count`.
        let status = unsafe { dump_fn(handle, std::ptr::null_mut(), 0, &raw mut count) };
        if status != VIBERDEN_STATUS_OK || count == 0 {
            return;
        }
        let Ok(cap_usize) = usize::try_from(count) else {
            return;
        };
        let mut raw = vec![ViberdenJitBlockEntry::default(); cap_usize];
        let mut written: u32 = 0;
        // SAFETY: `raw` is uniquely owned with `count` elements of `ViberdenJitBlockEntry`.
        let status = unsafe { dump_fn(handle, raw.as_mut_ptr(), count, &raw mut written) };
        if status != VIBERDEN_STATUS_OK {
            return;
        }
        let take = usize::try_from(written).unwrap_or(0).min(raw.len());
        out.reserve(take);
        for entry in raw.iter().take(take) {
            out.push(JitBlockMapEntry {
                core_id: 0,
                host_addr: entry.host_addr,
                guest_pc: entry.guest_pc,
                host_size: entry.host_size,
                fastmem_sites: entry.fastmem_sites,
                page_table_sites: entry.page_table_sites,
            });
        }
    }

    fn clear_exclusive_state(&mut self, env: &mut E) -> Result<(), CpuControlError> {
        // R1: always disarm the physical reservation + write-watch FIRST before touching backend.
        env.clear_exclusive();

        let handle = self.wake_state.raw_handle();
        if handle.is_null() {
            self.record_control_failure(InternalFaultKind::InvalidState);
            return Err(CpuControlError::InvalidState);
        }
        // SAFETY: `handle` is exclusively owned by `&mut self`.
        let status = unsafe { (self.vtable.clear_exclusive_state)(handle) };
        if status != VIBERDEN_STATUS_OK {
            self.record_control_failure(InternalFaultKind::BackendError);
            return Err(CpuControlError::BackendFailure {
                code: status_to_i32(status),
            });
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use std::collections::VecDeque;
    use std::ffi::c_char;
    use std::sync::Mutex;
    use std::sync::atomic::AtomicUsize;

    use viberden_types::cpu::{
        ActiveInterrupts, CpuMemoryFault, DataCacheOp, InstructionCacheOp, u128_from_le_u64_pair,
        u128_to_le_u64_pair,
    };

    use super::*;
    use crate::abi::{
        CONFIG_FLAG_ALLOW_UNSAFE_OPTIMIZATIONS, CONFIG_FLAG_ENABLE_REGALLOC_BRANCH_GUARD,
        CONFIG_FLAG_HOOK_DATA_CACHE_OPS, CONFIG_FLAG_HOOK_ISB, CONFIG_FLAGS_ALL_KNOWN,
        DEFAULT_CODE_CACHE_SIZE, VIBERDEN_HALT_EXTERNAL_INTERRUPT, VIBERDEN_HALT_STEP_COMPLETE,
        VIBERDEN_HALT_SVC, VIBERDEN_HALT_TICKS_EXHAUSTED, VIBERDEN_STATUS_INTERNAL_ERROR,
        VIBERDEN_STATUS_INVALID_ARGUMENT,
    };

    #[test]
    fn a_library_beside_the_executable_wins_over_the_build_tree() {
        let dir = std::env::temp_dir().join(format!("vr-beside-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let built = Path::new("gone").join("cpu.dll");

        assert_eq!(beside_or_built(None, &built), built);
        assert_eq!(beside_or_built(Some(&dir), &built), built);
        std::fs::write(dir.join("cpu.dll"), b"x").unwrap();
        assert_eq!(beside_or_built(Some(&dir), &built), dir.join("cpu.dll"));

        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[derive(Clone, Copy)]
    enum MockExecOp {
        Read64AndAddTicks(u64, u64),
        Ldxr64(u64),
        Stxr64 {
            addr: u64,
            val: u64,
            expected: u64,
        },
        Ldxp128(u64),
        Stxp128 {
            addr: u64,
            val: u128,
            expected: u128,
        },
        Clrex,
    }

    struct MockBackendState {
        ctx: ViberdenCpuContext,
        callbacks: ViberdenDynarmicCallbacks,
        scripted_ops: VecDeque<MockExecOp>,
        last_callback_read64: u64,
        last_callback_read128: u128,
        last_stxr_ok: Option<u8>,
        backend_exclusive_armed: bool,
        saved_config: ViberdenCpuConfig,
        inject_get_ctx_status: u32,
        inject_get_ctx_reserved: u32,
        inject_set_ctx_status: u32,
        inject_set_tpidrro_status: u32,
        inject_clear_halt_status: u32,
        inject_halt_status: u32,
        inject_inv_range_status: u32,
        inject_clear_cache_status: u32,
        inject_clear_exclusive_status: u32,
        clear_halt_calls: u32,
        run_calls: u32,
        step_calls: u32,
        halt_calls: u32,
        clear_cache_calls: u32,
        clear_exclusive_calls: u32,
        invalidated_ranges: Vec<(u64, u64)>,
        scripted_halts: VecDeque<(u32, ViberdenHaltInfo)>,
        on_clear_halt_request: Option<(CpuInterruptHandle, InterruptMask)>,
        drop_log: Arc<Mutex<Vec<&'static str>>>,
    }

    struct MockMonitorState {
        drop_log: Arc<Mutex<Vec<&'static str>>>,
        create_calls: AtomicUsize,
    }

    unsafe extern "C" fn mock_abi_info_base(out: *mut ViberdenDynarmicAbiInfo) -> u32 {
        // SAFETY: Valid test out-pointer.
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
                supported_config_flags: CONFIG_FLAGS_ALL_KNOWN,
                reserved: 0,
            };
        }
        VIBERDEN_STATUS_OK
    }

    unsafe extern "C" fn mock_abi_info_base_no_guard(out: *mut ViberdenDynarmicAbiInfo) -> u32 {
        // SAFETY: Valid test out-pointer.
        let status = unsafe { mock_abi_info_base(out) };
        // SAFETY: Valid test out-pointer.
        unsafe {
            (*out).supported_config_flags =
                CONFIG_FLAGS_ALL_KNOWN & !CONFIG_FLAG_ENABLE_REGALLOC_BRANCH_GUARD;
        }
        status
    }

    unsafe extern "C" fn mock_abi_info_fast(out: *mut ViberdenDynarmicAbiInfo) -> u32 {
        // SAFETY: Valid test out-pointer.
        let status = unsafe { mock_abi_info_base(out) };
        // SAFETY: Valid test out-pointer.
        unsafe {
            (*out).image_kind = DynarmicImageKind::Fast as u32;
        }
        status
    }

    unsafe extern "C" fn mock_opt_bit(_: *const c_char) -> i32 {
        -1
    }

    unsafe extern "C" fn mock_monitor_create(
        _: u32,
        out: *mut *mut ViberdenExclusiveMonitorHandle,
    ) -> u32 {
        let boxed = Box::new(MockMonitorState {
            drop_log: Arc::new(Mutex::new(Vec::new())),
            create_calls: AtomicUsize::new(0),
        });
        // SAFETY: Valid out-pointer; destroyed in `mock_monitor_destroy`.
        unsafe {
            *out = Box::into_raw(boxed).cast::<ViberdenExclusiveMonitorHandle>();
        }
        VIBERDEN_STATUS_OK
    }

    unsafe extern "C" fn mock_monitor_destroy(ptr: *mut ViberdenExclusiveMonitorHandle) {
        if !ptr.is_null() {
            // SAFETY: Created via `Box::into_raw` in `mock_monitor_create`.
            let state = unsafe { Box::from_raw(ptr.cast::<MockMonitorState>()) };
            state.drop_log.lock().unwrap().push("monitor");
        }
    }

    unsafe extern "C" fn mock_monitor_clear(_: *mut ViberdenExclusiveMonitorHandle) -> u32 {
        VIBERDEN_STATUS_OK
    }

    unsafe extern "C" fn mock_monitor_clear_proc(
        _: *mut ViberdenExclusiveMonitorHandle,
        _: u32,
    ) -> u32 {
        VIBERDEN_STATUS_OK
    }

    unsafe extern "C" fn mock_core_create(
        config: *const ViberdenCpuConfig,
        callbacks: *const ViberdenDynarmicCallbacks,
        out: *mut *mut ViberdenDynarmicHandle,
    ) -> u32 {
        // SAFETY: `DynarmicA64::new` passes valid `config` and `callbacks` pointers.
        let saved_config = unsafe { *config };
        // SAFETY: `DynarmicA64::new` passes a valid `ViberdenDynarmicCallbacks` pointer.
        let saved_callbacks = unsafe { *callbacks };
        // SAFETY: `saved_config.exclusive_monitor` points to a live `MockMonitorState`.
        let mon_state = unsafe { &*saved_config.exclusive_monitor.cast::<MockMonitorState>() };
        mon_state.create_calls.fetch_add(1, Ordering::SeqCst);
        let log = Arc::clone(&mon_state.drop_log);

        let boxed = Box::new(Mutex::new(MockBackendState {
            ctx: ViberdenCpuContext::default(),
            callbacks: saved_callbacks,
            scripted_ops: VecDeque::new(),
            last_callback_read64: 0,
            last_callback_read128: 0,
            last_stxr_ok: None,
            backend_exclusive_armed: false,
            saved_config,
            inject_get_ctx_status: VIBERDEN_STATUS_OK,
            inject_get_ctx_reserved: 0,
            inject_set_ctx_status: VIBERDEN_STATUS_OK,
            inject_set_tpidrro_status: VIBERDEN_STATUS_OK,
            inject_clear_halt_status: VIBERDEN_STATUS_OK,
            inject_halt_status: VIBERDEN_STATUS_OK,
            inject_inv_range_status: VIBERDEN_STATUS_OK,
            inject_clear_cache_status: VIBERDEN_STATUS_OK,
            inject_clear_exclusive_status: VIBERDEN_STATUS_OK,
            clear_halt_calls: 0,
            run_calls: 0,
            step_calls: 0,
            halt_calls: 0,
            clear_cache_calls: 0,
            clear_exclusive_calls: 0,
            invalidated_ranges: Vec::new(),
            scripted_halts: VecDeque::new(),
            on_clear_halt_request: None,
            drop_log: log,
        }));
        let raw = Box::into_raw(boxed).cast::<ViberdenDynarmicHandle>();
        // SAFETY: Valid out-pointer.
        unsafe {
            *out = raw;
        }
        VIBERDEN_STATUS_OK
    }

    unsafe extern "C" fn mock_core_create_fail(
        _: *const ViberdenCpuConfig,
        _: *const ViberdenDynarmicCallbacks,
        _: *mut *mut ViberdenDynarmicHandle,
    ) -> u32 {
        VIBERDEN_STATUS_INTERNAL_ERROR
    }

    unsafe extern "C" fn mock_core_create_null(
        _: *const ViberdenCpuConfig,
        _: *const ViberdenDynarmicCallbacks,
        out: *mut *mut ViberdenDynarmicHandle,
    ) -> u32 {
        // SAFETY: Valid out-pointer.
        unsafe {
            *out = ptr::null_mut();
        }
        VIBERDEN_STATUS_OK
    }

    unsafe extern "C" fn mock_core_destroy(ptr: *mut ViberdenDynarmicHandle) {
        if !ptr.is_null() {
            // SAFETY: Created via `Box::into_raw` in `mock_core_create`.
            let state = unsafe { Box::from_raw(ptr.cast::<Mutex<MockBackendState>>()) };
            state.lock().unwrap().drop_log.lock().unwrap().push("core");
        }
    }

    unsafe fn run_scripted_op(
        state_mtx: &Mutex<MockBackendState>,
        cb: ViberdenDynarmicCallbacks,
        call_user_data: *mut c_void,
        op: MockExecOp,
    ) {
        let mut fault = ViberdenMemoryFaultOut::default();
        match op {
            MockExecOp::Read64AndAddTicks(addr, ticks) => {
                let mut val = 0_u64;
                // SAFETY: `call_user_data` is the active `&mut E` pointer.
                let _ = unsafe {
                    (cb.memory_read_64.unwrap())(call_user_data, addr, &raw mut val, &raw mut fault)
                };
                // SAFETY: `call_user_data` is the active `&mut E` pointer.
                let _ = unsafe { (cb.add_ticks.unwrap())(call_user_data, ticks) };
                state_mtx.lock().unwrap().last_callback_read64 = val;
            }
            MockExecOp::Ldxr64(addr) => {
                let mut val = 0_u64;
                // SAFETY: `call_user_data` is the active `&mut E` pointer.
                let _ = unsafe {
                    (cb.memory_read_exclusive_64.unwrap())(
                        call_user_data,
                        addr,
                        &raw mut val,
                        &raw mut fault,
                    )
                };
                // SAFETY: `call_user_data` is the active `&mut E` pointer.
                let _ = unsafe { (cb.add_ticks.unwrap())(call_user_data, 1) };
                let mut st = state_mtx.lock().unwrap();
                st.last_callback_read64 = val;
                st.backend_exclusive_armed = true;
            }
            MockExecOp::Stxr64 {
                addr,
                val,
                expected,
            } => {
                let armed = {
                    let mut st = state_mtx.lock().unwrap();
                    let was = st.backend_exclusive_armed;
                    st.backend_exclusive_armed = false;
                    was
                };
                let mut ok = 0_u8;
                if armed {
                    // SAFETY: `call_user_data` is the active `&mut E` pointer.
                    let _ = unsafe {
                        (cb.memory_write_exclusive_64.unwrap())(
                            call_user_data,
                            addr,
                            val,
                            expected,
                            &raw mut ok,
                            &raw mut fault,
                        )
                    };
                }
                // SAFETY: `call_user_data` is the active `&mut E` pointer.
                let _ = unsafe { (cb.add_ticks.unwrap())(call_user_data, 1) };
                state_mtx.lock().unwrap().last_stxr_ok = Some(ok);
            }
            MockExecOp::Ldxp128(addr) => {
                // SAFETY: `call_user_data` is the active `&mut E` pointer.
                unsafe { run_scripted_ldxp128(state_mtx, cb, call_user_data, addr) };
            }
            MockExecOp::Stxp128 {
                addr,
                val,
                expected,
            } => {
                // SAFETY: `call_user_data` is the active `&mut E` pointer.
                unsafe { run_scripted_stxp128(state_mtx, cb, call_user_data, addr, val, expected) };
            }
            MockExecOp::Clrex => {
                state_mtx.lock().unwrap().backend_exclusive_armed = false;
                // SAFETY: `call_user_data` is the active `&mut E` pointer.
                let _ = unsafe { (cb.memory_clear_exclusive.unwrap())(call_user_data) };
                // SAFETY: `call_user_data` is the active `&mut E` pointer.
                let _ = unsafe { (cb.add_ticks.unwrap())(call_user_data, 1) };
            }
        }
    }

    unsafe fn run_scripted_ldxp128(
        state_mtx: &Mutex<MockBackendState>,
        cb: ViberdenDynarmicCallbacks,
        call_user_data: *mut c_void,
        addr: u64,
    ) {
        let mut fault = ViberdenMemoryFaultOut::default();
        let (mut lo, mut hi) = (0_u64, 0_u64);
        // SAFETY: `call_user_data` is the active `&mut E` pointer.
        let _ = unsafe {
            (cb.memory_read_exclusive_128.unwrap())(
                call_user_data,
                addr,
                &raw mut lo,
                &raw mut hi,
                &raw mut fault,
            )
        };
        // SAFETY: `call_user_data` is the active `&mut E` pointer.
        let _ = unsafe { (cb.add_ticks.unwrap())(call_user_data, 1) };
        let mut st = state_mtx.lock().unwrap();
        st.last_callback_read128 = u128_from_le_u64_pair([lo, hi]);
        st.backend_exclusive_armed = true;
    }

    unsafe fn run_scripted_stxp128(
        state_mtx: &Mutex<MockBackendState>,
        cb: ViberdenDynarmicCallbacks,
        call_user_data: *mut c_void,
        addr: u64,
        val: u128,
        expected: u128,
    ) {
        let mut fault = ViberdenMemoryFaultOut::default();
        let armed = {
            let mut st = state_mtx.lock().unwrap();
            let was = st.backend_exclusive_armed;
            st.backend_exclusive_armed = false;
            was
        };
        let mut ok = 0_u8;
        if armed {
            let [vlo, vhi] = u128_to_le_u64_pair(val);
            let [elo, ehi] = u128_to_le_u64_pair(expected);
            // SAFETY: `call_user_data` is the active `&mut E` pointer.
            let _ = unsafe {
                (cb.memory_write_exclusive_128.unwrap())(
                    call_user_data,
                    addr,
                    vlo,
                    vhi,
                    elo,
                    ehi,
                    &raw mut ok,
                    &raw mut fault,
                )
            };
        }
        // SAFETY: `call_user_data` is the active `&mut E` pointer.
        let _ = unsafe { (cb.add_ticks.unwrap())(call_user_data, 1) };
        state_mtx.lock().unwrap().last_stxr_ok = Some(ok);
    }

    unsafe extern "C" fn mock_core_run(
        handle: *mut ViberdenDynarmicHandle,
        call_user_data: *mut c_void,
        out_halt: *mut ViberdenHaltInfo,
    ) -> u32 {
        // SAFETY: `handle` points to a live `Mutex<MockBackendState>`.
        let state_mtx = unsafe { &*handle.cast::<Mutex<MockBackendState>>() };
        let (op, cb, status, info) = {
            let mut st = state_mtx.lock().unwrap();
            st.run_calls = st.run_calls.saturating_add(1);
            let (status, info) = st.scripted_halts.pop_front().unwrap_or((
                VIBERDEN_STATUS_OK,
                ViberdenHaltInfo {
                    kind: VIBERDEN_HALT_TICKS_EXHAUSTED,
                    ..ViberdenHaltInfo::default()
                },
            ));
            (st.scripted_ops.pop_front(), st.callbacks, status, info)
        };
        if let Some(op) = op {
            // SAFETY: `call_user_data` is valid for the duration of `mock_core_run`.
            unsafe { run_scripted_op(state_mtx, cb, call_user_data, op) };
        }
        // SAFETY: Valid out-pointer.
        unsafe {
            *out_halt = info;
        }
        status
    }

    unsafe extern "C" fn mock_core_step(
        handle: *mut ViberdenDynarmicHandle,
        call_user_data: *mut c_void,
        out_halt: *mut ViberdenHaltInfo,
    ) -> u32 {
        // SAFETY: `handle` points to a live `Mutex<MockBackendState>`.
        let state_mtx = unsafe { &*handle.cast::<Mutex<MockBackendState>>() };
        let (op, cb, status, info) = {
            let mut st = state_mtx.lock().unwrap();
            st.step_calls = st.step_calls.saturating_add(1);
            let (status, info) = st.scripted_halts.pop_front().unwrap_or((
                VIBERDEN_STATUS_OK,
                ViberdenHaltInfo {
                    kind: VIBERDEN_HALT_STEP_COMPLETE,
                    ..ViberdenHaltInfo::default()
                },
            ));
            (st.scripted_ops.pop_front(), st.callbacks, status, info)
        };
        if let Some(op) = op {
            // SAFETY: `call_user_data` is valid for the duration of `mock_core_step`.
            unsafe { run_scripted_op(state_mtx, cb, call_user_data, op) };
        }
        // SAFETY: Valid out-pointer.
        unsafe {
            *out_halt = info;
        }
        status
    }

    unsafe extern "C" fn mock_core_halt(handle: *mut ViberdenDynarmicHandle) -> u32 {
        // SAFETY: `handle` points to a live `Mutex<MockBackendState>`.
        let state_mtx = unsafe { &*handle.cast::<Mutex<MockBackendState>>() };
        let mut st = state_mtx.lock().unwrap();
        st.halt_calls = st.halt_calls.saturating_add(1);
        st.inject_halt_status
    }

    unsafe extern "C" fn mock_core_clear_halt(handle: *mut ViberdenDynarmicHandle) -> u32 {
        // SAFETY: `handle` points to a live `Mutex<MockBackendState>`.
        let state_mtx = unsafe { &*handle.cast::<Mutex<MockBackendState>>() };
        let (status, trigger) = {
            let mut st = state_mtx.lock().unwrap();
            st.clear_halt_calls = st.clear_halt_calls.saturating_add(1);
            (st.inject_clear_halt_status, st.on_clear_halt_request.take())
        };
        if let Some((ih, mask)) = trigger {
            ih.request(mask);
        }
        status
    }

    unsafe extern "C" fn mock_core_get_ctx(
        handle: *const ViberdenDynarmicHandle,
        out: *mut ViberdenCpuContext,
    ) -> u32 {
        // SAFETY: `handle` points to a live `Mutex<MockBackendState>`.
        let state_mtx = unsafe { &*handle.cast::<Mutex<MockBackendState>>() };
        let st = state_mtx.lock().unwrap();
        if st.inject_get_ctx_status != VIBERDEN_STATUS_OK {
            return st.inject_get_ctx_status;
        }
        let mut ctx = st.ctx;
        ctx.reserved = st.inject_get_ctx_reserved;
        // SAFETY: Valid out-pointer.
        unsafe {
            *out = ctx;
        }
        VIBERDEN_STATUS_OK
    }

    unsafe extern "C" fn mock_core_set_ctx(
        handle: *mut ViberdenDynarmicHandle,
        ctx: *const ViberdenCpuContext,
    ) -> u32 {
        // SAFETY: `handle` points to a live `Mutex<MockBackendState>`.
        let state_mtx = unsafe { &*handle.cast::<Mutex<MockBackendState>>() };
        let mut st = state_mtx.lock().unwrap();
        if st.inject_set_ctx_status != VIBERDEN_STATUS_OK {
            return st.inject_set_ctx_status;
        }
        // SAFETY: Valid input pointer.
        st.ctx = unsafe { *ctx };
        VIBERDEN_STATUS_OK
    }

    unsafe extern "C" fn mock_core_set_tpidrro(
        handle: *mut ViberdenDynarmicHandle,
        val: u64,
    ) -> u32 {
        // SAFETY: `handle` points to a live `Mutex<MockBackendState>`.
        let state_mtx = unsafe { &*handle.cast::<Mutex<MockBackendState>>() };
        let mut st = state_mtx.lock().unwrap();
        if st.inject_set_tpidrro_status != VIBERDEN_STATUS_OK {
            return st.inject_set_tpidrro_status;
        }
        st.ctx.tpidrro_el0 = val;
        VIBERDEN_STATUS_OK
    }

    unsafe extern "C" fn mock_core_inv_range(
        handle: *mut ViberdenDynarmicHandle,
        addr: u64,
        size: u64,
    ) -> u32 {
        // SAFETY: `handle` points to a live `Mutex<MockBackendState>`.
        let state_mtx = unsafe { &*handle.cast::<Mutex<MockBackendState>>() };
        let mut st = state_mtx.lock().unwrap();
        st.invalidated_ranges.push((addr, size));
        st.inject_inv_range_status
    }

    unsafe extern "C" fn mock_core_clear_cache(handle: *mut ViberdenDynarmicHandle) -> u32 {
        // SAFETY: `handle` points to a live `Mutex<MockBackendState>`.
        let state_mtx = unsafe { &*handle.cast::<Mutex<MockBackendState>>() };
        let mut st = state_mtx.lock().unwrap();
        st.clear_cache_calls = st.clear_cache_calls.saturating_add(1);
        st.inject_clear_cache_status
    }

    unsafe extern "C" fn mock_core_clear_exclusive(handle: *mut ViberdenDynarmicHandle) -> u32 {
        // SAFETY: `handle` points to a live `Mutex<MockBackendState>`.
        let state_mtx = unsafe { &*handle.cast::<Mutex<MockBackendState>>() };
        let mut st = state_mtx.lock().unwrap();
        st.backend_exclusive_armed = false;
        st.clear_exclusive_calls = st.clear_exclusive_calls.saturating_add(1);
        st.inject_clear_exclusive_status
    }

    fn mock_vtable_with_abi(abi_info: crate::abi::AbiInfoFn) -> ViberdenDynarmicVtable {
        ViberdenDynarmicVtable {
            abi_info,
            opt_bit_by_name: mock_opt_bit,
            monitor_create: mock_monitor_create,
            monitor_destroy: mock_monitor_destroy,
            monitor_clear: mock_monitor_clear,
            monitor_clear_processor: mock_monitor_clear_proc,
            create: mock_core_create,
            create_with_page_table: None,
            create_with_fastmem_tables: None,
            dump_block_map: None,
            destroy: mock_core_destroy,
            run: mock_core_run,
            step: mock_core_step,
            halt_execution: mock_core_halt,
            clear_halt: mock_core_clear_halt,
            get_context: mock_core_get_ctx,
            set_context: mock_core_set_ctx,
            set_tpidrro_el0: mock_core_set_tpidrro,
            invalidate_cache_range: mock_core_inv_range,
            clear_cache: mock_core_clear_cache,
            clear_exclusive_state: mock_core_clear_exclusive,
            cold_blocks: None,
        }
    }

    fn mock_vtable() -> ViberdenDynarmicVtable {
        mock_vtable_with_abi(mock_abi_info_base)
    }

    fn monitor_drop_log(mon: &ExclusiveMonitor) -> Arc<Mutex<Vec<&'static str>>> {
        // SAFETY: `mon.raw_ptr()` points to a live `MockMonitorState`.
        let st = unsafe { &*mon.raw_ptr().cast::<MockMonitorState>() };
        Arc::clone(&st.drop_log)
    }

    fn monitor_create_calls(mon: &ExclusiveMonitor) -> usize {
        // SAFETY: `mon.raw_ptr()` points to a live `MockMonitorState`.
        let st = unsafe { &*mon.raw_ptr().cast::<MockMonitorState>() };
        st.create_calls.load(Ordering::SeqCst)
    }

    fn default_config(mon: &ExclusiveMonitor) -> ViberdenCpuConfig {
        ViberdenCpuConfig {
            abi_version: VIBERDEN_DYNARMIC_ABI_VERSION,
            struct_size: 80,
            cntfrq_el0: 19_200_000,
            address_space_bits: 39,
            fastmem_address_space_bits: 0,
            code_cache_size: DEFAULT_CODE_CACHE_SIZE,
            processor_id: 0,
            processor_count: 4,
            exclusive_monitor: mon.raw_ptr(),
            fastmem_arena_ptr: ptr::null_mut(),
            fastmem_arena_size: 0,
            cpu_jit_off_mask: 0,
            host_feature_mask: 0,
            enable_cycle_counting: 1,
            check_halt_on_memory_access: 1,
            detect_misaligned_vaddr: 1,
            fastmem_fault_site_mode: 0,
            config_flags: CONFIG_FLAG_HOOK_ISB
                | CONFIG_FLAG_HOOK_DATA_CACHE_OPS
                | CONFIG_FLAG_ENABLE_REGALLOC_BRANCH_GUARD,
        }
    }

    fn make_image_and_monitor() -> (
        LoadedDynarmicImage,
        ExclusiveMonitor,
        ViberdenCpuConfig,
        Arc<Mutex<Vec<&'static str>>>,
    ) {
        let reg = ImageRegistry::new();
        let img = reg
            .get_or_register(DynarmicImageKind::Base, |_| Ok(mock_vtable()))
            .unwrap();
        let mon = ExclusiveMonitor::new(img.clone(), 4).unwrap();
        let log = monitor_drop_log(&mon);
        let cfg = default_config(&mon);
        (img, mon, cfg, log)
    }

    fn backend_state<E: CpuEnv>(core: &DynarmicA64<E>) -> &Mutex<MockBackendState> {
        let raw = core.wake_state.raw_handle();
        // SAFETY: `core` owns a live `Box<Mutex<MockBackendState>>` created by `mock_core_create`.
        unsafe { &*raw.cast::<Mutex<MockBackendState>>() }
    }

    struct DummyEnv {
        ticks_left: u64,
        cntfrq: u32,
        clear_exclusive_calls: u32,
    }

    impl DummyEnv {
        fn new(ticks_left: u64) -> Self {
            Self {
                ticks_left,
                cntfrq: 19_200_000,
                clear_exclusive_calls: 0,
            }
        }
    }

    impl CpuEnv for DummyEnv {
        fn read_code(&mut self, _: GuestVAddr) -> Result<u32, CpuMemoryFault> {
            Ok(0)
        }
        fn read_u8(&mut self, _: GuestVAddr) -> Result<u8, CpuMemoryFault> {
            Ok(0)
        }
        fn read_u16(&mut self, _: GuestVAddr) -> Result<u16, CpuMemoryFault> {
            Ok(0)
        }
        fn read_u32(&mut self, _: GuestVAddr) -> Result<u32, CpuMemoryFault> {
            Ok(0)
        }
        fn read_u64(&mut self, _: GuestVAddr) -> Result<u64, CpuMemoryFault> {
            Ok(0)
        }
        fn read_u128(&mut self, _: GuestVAddr) -> Result<u128, CpuMemoryFault> {
            Ok(0)
        }
        fn write_u8(&mut self, _: GuestVAddr, _: u8) -> Result<(), CpuMemoryFault> {
            Ok(())
        }
        fn write_u16(&mut self, _: GuestVAddr, _: u16) -> Result<(), CpuMemoryFault> {
            Ok(())
        }
        fn write_u32(&mut self, _: GuestVAddr, _: u32) -> Result<(), CpuMemoryFault> {
            Ok(())
        }
        fn write_u64(&mut self, _: GuestVAddr, _: u64) -> Result<(), CpuMemoryFault> {
            Ok(())
        }
        fn write_u128(&mut self, _: GuestVAddr, _: u128) -> Result<(), CpuMemoryFault> {
            Ok(())
        }
        fn read_exclusive_u8(&mut self, _: GuestVAddr) -> Result<u8, CpuMemoryFault> {
            Ok(0)
        }
        fn read_exclusive_u16(&mut self, _: GuestVAddr) -> Result<u16, CpuMemoryFault> {
            Ok(0)
        }
        fn read_exclusive_u32(&mut self, _: GuestVAddr) -> Result<u32, CpuMemoryFault> {
            Ok(0)
        }
        fn read_exclusive_u64(&mut self, _: GuestVAddr) -> Result<u64, CpuMemoryFault> {
            Ok(0)
        }
        fn read_exclusive_u128(&mut self, _: GuestVAddr) -> Result<u128, CpuMemoryFault> {
            Ok(0)
        }
        fn write_exclusive_u8(
            &mut self,
            _: GuestVAddr,
            _: u8,
            _: u8,
        ) -> Result<bool, CpuMemoryFault> {
            Ok(false)
        }
        fn write_exclusive_u16(
            &mut self,
            _: GuestVAddr,
            _: u16,
            _: u16,
        ) -> Result<bool, CpuMemoryFault> {
            Ok(false)
        }
        fn write_exclusive_u32(
            &mut self,
            _: GuestVAddr,
            _: u32,
            _: u32,
        ) -> Result<bool, CpuMemoryFault> {
            Ok(false)
        }
        fn write_exclusive_u64(
            &mut self,
            _: GuestVAddr,
            _: u64,
            _: u64,
        ) -> Result<bool, CpuMemoryFault> {
            Ok(false)
        }
        fn write_exclusive_u128(
            &mut self,
            _: GuestVAddr,
            _: u128,
            _: u128,
        ) -> Result<bool, CpuMemoryFault> {
            Ok(false)
        }
        fn clear_exclusive(&mut self) {
            self.clear_exclusive_calls = self.clear_exclusive_calls.saturating_add(1);
        }
        fn data_cache_op(&mut self, _: DataCacheOp, _: GuestVAddr) -> Result<(), CpuMemoryFault> {
            Ok(())
        }
        fn instruction_cache_op(&mut self, _: InstructionCacheOp, _: GuestVAddr) {}
        fn add_ticks(&mut self, _: u64) {}
        fn ticks_remaining(&self) -> u64 {
            self.ticks_left
        }
        fn cntpct_el0(&self) -> u64 {
            0
        }
        fn cntfrq_el0(&self) -> u32 {
            self.cntfrq
        }
    }

    const _: () = {
        const fn assert_send<T: Send>() {}
        assert_send::<DynarmicA64<DummyEnv>>();
    };

    #[test]
    fn core_creation_errors_and_drop_order_core_before_monitor() {
        let (img, mon, cfg, log) = make_image_and_monitor();

        // Monitor handle mismatch rejected.
        let mut bad_mon_cfg = cfg;
        bad_mon_cfg.exclusive_monitor = ptr::null_mut();
        assert_eq!(
            DynarmicA64::<DummyEnv>::new(img.clone(), &mon, &bad_mon_cfg, CoreExecutionMode::Exact)
                .unwrap_err(),
            DynarmicCoreError::MonitorHandleMismatch
        );

        // Config validation error propagated.
        let mut bad_cfg = cfg;
        bad_cfg.cntfrq_el0 = 0;
        assert!(matches!(
            DynarmicA64::<DummyEnv>::new(img.clone(), &mon, &bad_cfg, CoreExecutionMode::Exact),
            Err(DynarmicCoreError::Validation(_))
        ));

        // Create failure & null handle propagated (monitor created from the same image).
        let img_fail = ImageRegistry::new()
            .get_or_register(DynarmicImageKind::Base, |_| {
                let mut vt = mock_vtable();
                vt.create = mock_core_create_fail;
                Ok(vt)
            })
            .unwrap();
        let mon_fail = ExclusiveMonitor::new(img_fail.clone(), 4).unwrap();
        let cfg_fail = default_config(&mon_fail);
        assert_eq!(
            DynarmicA64::<DummyEnv>::new(img_fail, &mon_fail, &cfg_fail, CoreExecutionMode::Exact)
                .unwrap_err(),
            DynarmicCoreError::CreateFailed {
                status: VIBERDEN_STATUS_INTERNAL_ERROR
            }
        );

        let img_null = ImageRegistry::new()
            .get_or_register(DynarmicImageKind::Base, |_| {
                let mut vt = mock_vtable();
                vt.create = mock_core_create_null;
                Ok(vt)
            })
            .unwrap();
        let mon_null = ExclusiveMonitor::new(img_null.clone(), 4).unwrap();
        let cfg_null = default_config(&mon_null);
        assert_eq!(
            DynarmicA64::<DummyEnv>::new(img_null, &mon_null, &cfg_null, CoreExecutionMode::Exact)
                .unwrap_err(),
            DynarmicCoreError::NullHandle
        );

        // Drop monitor BEFORE core: core must still destroy strictly before monitor ([B1]).
        let core = DynarmicA64::<DummyEnv>::new(img, &mon, &cfg, CoreExecutionMode::Exact).unwrap();
        assert!(format!("{core:?}").contains("DynarmicA64"));
        drop(mon);
        assert!(log.lock().unwrap().is_empty());
        drop(core);
        assert_eq!(*log.lock().unwrap(), vec!["core", "monitor"]);
    }

    #[test]
    fn r7_interleaved_two_pair_creation_and_drop_zero_cross_interference() {
        let (img_a, mon_a, cfg_a, log_a) = make_image_and_monitor();
        let (img_b, mon_b, cfg_b, log_b) = make_image_and_monitor();

        let core_a =
            DynarmicA64::<DummyEnv>::new(img_a, &mon_a, &cfg_a, CoreExecutionMode::Exact).unwrap();
        let core_b =
            DynarmicA64::<DummyEnv>::new(img_b, &mon_b, &cfg_b, CoreExecutionMode::Exact).unwrap();

        // Drop both monitors first in opposite order, then drop cores in interleaved order.
        drop(mon_b);
        drop(mon_a);
        assert!(log_a.lock().unwrap().is_empty());
        assert!(log_b.lock().unwrap().is_empty());

        drop(core_b);
        assert_eq!(*log_b.lock().unwrap(), vec!["core", "monitor"]);
        assert!(log_a.lock().unwrap().is_empty());

        drop(core_a);
        assert_eq!(*log_a.lock().unwrap(), vec!["core", "monitor"]);
    }

    #[test]
    fn b1_state_accessors_propagate_errors_and_preserve_last_valid_state() {
        let (img, mon, cfg, _log) = make_image_and_monitor();
        let mut core =
            DynarmicA64::<DummyEnv>::new(img, &mon, &cfg, CoreExecutionMode::Exact).unwrap();

        let mut valid_ctx = CpuContext {
            pc: GuestVAddr::new(0x0000_0000_0040_0000),
            sp: 0x7FFF_0000,
            ..CpuContext::default()
        };
        assert!(valid_ctx.set_gpr(0, 0x1234_5678));
        core.set_context(&valid_ctx).unwrap();
        core.set_tpidrro_el0(0xBEEF_CAFE).unwrap();

        let snap = core.context().unwrap();
        assert_eq!(snap.pc, GuestVAddr::new(0x0000_0000_0040_0000));
        assert_eq!(snap.gpr(0), Some(0x1234_5678));
        assert_eq!(snap.tpidrro_el0, 0xBEEF_CAFE);
        assert_eq!(core.state_op_failures(), 0);

        // Non-zero _reserved in get_context returns InvalidAbiPayload without default fallback.
        backend_state(&core).lock().unwrap().inject_get_ctx_reserved = 0x42;
        assert_eq!(
            core.context(),
            Err(CpuStateError::InvalidAbiPayload {
                reserved_bits: 0x42
            })
        );
        assert_eq!(core.state_op_failures(), 1);
        backend_state(&core).lock().unwrap().inject_get_ctx_reserved = 0;

        // Backend failures on get_context / set_context / set_tpidrro_el0 preserve last valid state.
        backend_state(&core).lock().unwrap().inject_get_ctx_status = VIBERDEN_STATUS_INTERNAL_ERROR;
        assert_eq!(
            core.context(),
            Err(CpuStateError::BackendFailure { code: 8 })
        );
        backend_state(&core).lock().unwrap().inject_get_ctx_status = VIBERDEN_STATUS_OK;

        backend_state(&core).lock().unwrap().inject_set_ctx_status =
            VIBERDEN_STATUS_INVALID_ARGUMENT;
        assert_eq!(
            core.set_context(&CpuContext::default()),
            Err(CpuStateError::BackendFailure { code: 5 })
        );
        backend_state(&core).lock().unwrap().inject_set_ctx_status = VIBERDEN_STATUS_OK;

        backend_state(&core)
            .lock()
            .unwrap()
            .inject_set_tpidrro_status = VIBERDEN_STATUS_INTERNAL_ERROR;
        assert_eq!(
            core.set_tpidrro_el0(0),
            Err(CpuStateError::BackendFailure { code: 8 })
        );
        backend_state(&core)
            .lock()
            .unwrap()
            .inject_set_tpidrro_status = VIBERDEN_STATUS_OK;

        assert_eq!(core.state_op_failures(), 4);
        assert_eq!(core.context().unwrap(), snap);
    }

    #[test]
    fn b2_c0_to_c4_protocol_ticks_spurious_ext_and_sync_precedence() {
        let (img, mon, cfg, _log) = make_image_and_monitor();
        let mut core =
            DynarmicA64::<DummyEnv>::new(img, &mon, &cfg, CoreExecutionMode::Exact).unwrap();
        let handle = core.interrupt_handle();

        // C0: run() with ticks_remaining() == 0 returns TicksExhausted without entering JIT.
        let mut zero_env = DummyEnv::new(0);
        assert_eq!(core.run(&mut zero_env), HaltReason::TicksExhausted);
        assert_eq!(backend_state(&core).lock().unwrap().clear_halt_calls, 0);
        assert_eq!(backend_state(&core).lock().unwrap().run_calls, 0);

        // step() with ticks_remaining() == 0 STILL enters JIT and returns StepComplete.
        assert_eq!(core.step(&mut zero_env), HaltReason::StepComplete);
        assert_eq!(backend_state(&core).lock().unwrap().step_calls, 1);

        // C0: pending interrupt returns Interrupt without entering JIT; take_interrupt consumes edge only.
        handle.request(InterruptMask::IRQ);
        let mut env = DummyEnv::new(100);
        assert_eq!(
            core.run(&mut env),
            HaltReason::Interrupt(ActiveInterrupts::new(InterruptMask::IRQ).unwrap())
        );
        assert_eq!(
            core.take_interrupt(InterruptMask::IRQ),
            Ok(InterruptMask::IRQ)
        );
        assert_eq!(
            core.take_interrupt(InterruptMask::STOP),
            Err(InterruptControlError::NotEdgeTriggered {
                invalid_bits: InterruptMask::STOP
            })
        );

        // C2: interrupt arriving during C1 clear_halt returns Interrupt without entering C3.
        backend_state(&core).lock().unwrap().on_clear_halt_request =
            Some((handle.clone(), InterruptMask::BREAK_LOOP));
        let runs_before = backend_state(&core).lock().unwrap().run_calls;
        assert_eq!(
            core.run(&mut env),
            HaltReason::Interrupt(ActiveInterrupts::new(InterruptMask::BREAK_LOOP).unwrap())
        );
        assert_eq!(backend_state(&core).lock().unwrap().run_calls, runs_before);
        assert_eq!(
            core.take_interrupt(InterruptMask::BREAK_LOOP),
            Ok(InterruptMask::BREAK_LOOP)
        );

        // C4: spurious ExternalInterrupt (pending == NONE) retries from C0 and then returns Svc.
        {
            let mut st = backend_state(&core).lock().unwrap();
            st.scripted_halts.push_back((
                VIBERDEN_STATUS_OK,
                ViberdenHaltInfo {
                    kind: VIBERDEN_HALT_EXTERNAL_INTERRUPT,
                    ..ViberdenHaltInfo::default()
                },
            ));
            st.scripted_halts.push_back((
                VIBERDEN_STATUS_OK,
                ViberdenHaltInfo {
                    kind: VIBERDEN_HALT_SVC,
                    imm16: 0x0021,
                    ..ViberdenHaltInfo::default()
                },
            ));
        }
        assert_eq!(core.run(&mut env), HaltReason::Svc { imm: 0x0021 });

        // Spurious ExternalInterrupt in step() retries from C0 and returns StepComplete.
        {
            let mut st = backend_state(&core).lock().unwrap();
            st.scripted_halts.push_back((
                VIBERDEN_STATUS_OK,
                ViberdenHaltInfo {
                    kind: VIBERDEN_HALT_EXTERNAL_INTERRUPT,
                    ..ViberdenHaltInfo::default()
                },
            ));
            st.scripted_halts.push_back((
                VIBERDEN_STATUS_OK,
                ViberdenHaltInfo {
                    kind: VIBERDEN_HALT_STEP_COMPLETE,
                    ..ViberdenHaltInfo::default()
                },
            ));
        }
        assert_eq!(core.step(&mut env), HaltReason::StepComplete);
    }

    #[test]
    fn backend_errors_invalid_halt_and_d103a_d103b_mismatches_return_internal_fault() {
        let (img, mon, mut cfg, _log) = make_image_and_monitor();
        cfg.cntfrq_el0 = 31_250_000;
        let mut core =
            DynarmicA64::<DummyEnv>::new(img, &mon, &cfg, CoreExecutionMode::Exact).unwrap();

        // [D-1.0.3a]: 31.25 MHz core + 19.2 MHz env returns InvalidState with 0 backend calls.
        let mut wrong_freq_env = DummyEnv::new(100);
        assert_eq!(
            core.run(&mut wrong_freq_env),
            HaltReason::InternalFault(InternalFaultKind::InvalidState)
        );
        assert_eq!(
            core.step(&mut wrong_freq_env),
            HaltReason::InternalFault(InternalFaultKind::InvalidState)
        );
        {
            let st = backend_state(&core).lock().unwrap();
            assert_eq!(st.clear_halt_calls, 0);
            assert_eq!(st.run_calls, 0);
            assert_eq!(st.step_calls, 0);
        }

        let mut env = DummyEnv {
            ticks_left: 100,
            cntfrq: 31_250_000,
            clear_exclusive_calls: 0,
        };

        // [D-1.0.3b]: step() receiving TicksExhausted and run() receiving StepComplete fault.
        backend_state(&core)
            .lock()
            .unwrap()
            .scripted_halts
            .push_back((
                VIBERDEN_STATUS_OK,
                ViberdenHaltInfo {
                    kind: VIBERDEN_HALT_TICKS_EXHAUSTED,
                    ..ViberdenHaltInfo::default()
                },
            ));
        assert_eq!(
            core.step(&mut env),
            HaltReason::InternalFault(InternalFaultKind::InvalidState)
        );

        backend_state(&core)
            .lock()
            .unwrap()
            .scripted_halts
            .push_back((
                VIBERDEN_STATUS_OK,
                ViberdenHaltInfo {
                    kind: VIBERDEN_HALT_STEP_COMPLETE,
                    ..ViberdenHaltInfo::default()
                },
            ));
        assert_eq!(
            core.run(&mut env),
            HaltReason::InternalFault(InternalFaultKind::InvalidState)
        );

        // Backend errors and invalid halt payload return InternalFault.
        backend_state(&core)
            .lock()
            .unwrap()
            .inject_clear_halt_status = VIBERDEN_STATUS_INTERNAL_ERROR;
        assert_eq!(
            core.run(&mut env),
            HaltReason::InternalFault(InternalFaultKind::BackendError)
        );
        backend_state(&core)
            .lock()
            .unwrap()
            .inject_clear_halt_status = VIBERDEN_STATUS_OK;

        backend_state(&core)
            .lock()
            .unwrap()
            .scripted_halts
            .push_back((VIBERDEN_STATUS_INTERNAL_ERROR, ViberdenHaltInfo::default()));
        assert_eq!(
            core.run(&mut env),
            HaltReason::InternalFault(InternalFaultKind::BackendError)
        );

        backend_state(&core)
            .lock()
            .unwrap()
            .scripted_halts
            .push_back((
                VIBERDEN_STATUS_OK,
                ViberdenHaltInfo {
                    kind: 99,
                    ..ViberdenHaltInfo::default()
                },
            ));
        assert_eq!(
            core.run(&mut env),
            HaltReason::InternalFault(InternalFaultKind::InvalidState)
        );
    }

    #[test]
    fn r2_control_ops_delegate_saturate_and_record_wake_failure() {
        let (img, mon, cfg, _log) = make_image_and_monitor();
        let mut core =
            DynarmicA64::<DummyEnv>::new(img, &mon, &cfg, CoreExecutionMode::Exact).unwrap();
        let mut env = DummyEnv::new(100);

        // Normal delegation + saturation.
        assert_eq!(
            core.invalidate_cache_range(GuestVAddr::new(0x1000), ByteLen::ZERO),
            Ok(())
        );
        assert_eq!(
            core.invalidate_cache_range(GuestVAddr::new(0x2000), ByteLen::new(0x100)),
            Ok(())
        );
        assert_eq!(
            core.invalidate_cache_range(GuestVAddr::new(u64::MAX - 16), ByteLen::new(64)),
            Ok(())
        );
        assert_eq!(
            core.invalidate_cache_range(GuestVAddr::new(u64::MAX), ByteLen::new(8)),
            Ok(())
        );
        assert_eq!(core.clear_cache(), Ok(()));
        assert_eq!(core.clear_exclusive_state(&mut env), Ok(()));
        assert_eq!(env.clear_exclusive_calls, 1);
        {
            let st = backend_state(&core).lock().unwrap();
            assert_eq!(
                st.invalidated_ranges,
                vec![(0x2000, 0x100), (u64::MAX - 16, 16)]
            );
            assert_eq!(st.clear_cache_calls, 1);
            assert_eq!(st.clear_exclusive_calls, 1);
        }
        assert_eq!(core.control_op_failures(), 0);
        assert_eq!(core.wake_failures(), 0);

        backend_state(&core).lock().unwrap().inject_halt_status = VIBERDEN_STATUS_INTERNAL_ERROR;
        core.interrupt_handle().request(InterruptMask::IRQ);
        assert_eq!(core.wake_failures(), 1);
    }

    #[test]
    fn r2_control_op_failures_return_err_and_permanently_poison_core() {
        let (img, mon, cfg, _log) = make_image_and_monitor();
        let mut env = DummyEnv::new(100);

        // Test each of the 3 control operations independently on a fresh core:
        // 1. invalidate_cache_range failure
        let mut c1 =
            DynarmicA64::<DummyEnv>::new(img.clone(), &mon, &cfg, CoreExecutionMode::Exact)
                .unwrap();
        backend_state(&c1).lock().unwrap().inject_inv_range_status = VIBERDEN_STATUS_INTERNAL_ERROR;
        assert_eq!(
            c1.invalidate_cache_range(GuestVAddr::new(0x1000), ByteLen::new(0x40)),
            Err(CpuControlError::BackendFailure { code: 8 })
        );
        assert_eq!(c1.control_op_failures(), 1);
        assert_eq!(
            c1.step(&mut env),
            HaltReason::InternalFault(InternalFaultKind::BackendError)
        );
        assert_eq!(
            c1.run(&mut env),
            HaltReason::InternalFault(InternalFaultKind::BackendError)
        );
        {
            let st = backend_state(&c1).lock().unwrap();
            assert_eq!(st.clear_halt_calls, 0);
            assert_eq!(st.run_calls, 0);
            assert_eq!(st.step_calls, 0);
        }

        // 2. clear_cache failure
        let mut c2 =
            DynarmicA64::<DummyEnv>::new(img.clone(), &mon, &cfg, CoreExecutionMode::Exact)
                .unwrap();
        backend_state(&c2).lock().unwrap().inject_clear_cache_status =
            VIBERDEN_STATUS_INTERNAL_ERROR;
        assert_eq!(
            c2.clear_cache(),
            Err(CpuControlError::BackendFailure { code: 8 })
        );
        assert_eq!(c2.control_op_failures(), 1);
        assert_eq!(
            c2.step(&mut env),
            HaltReason::InternalFault(InternalFaultKind::BackendError)
        );
        assert_eq!(
            c2.run(&mut env),
            HaltReason::InternalFault(InternalFaultKind::BackendError)
        );
        {
            let st = backend_state(&c2).lock().unwrap();
            assert_eq!(st.clear_halt_calls, 0);
            assert_eq!(st.run_calls, 0);
            assert_eq!(st.step_calls, 0);
        }

        // 3. clear_exclusive_state failure (must still disarm env.clear_exclusive() FIRST!)
        let mut c3 =
            DynarmicA64::<DummyEnv>::new(img, &mon, &cfg, CoreExecutionMode::Exact).unwrap();
        backend_state(&c3)
            .lock()
            .unwrap()
            .inject_clear_exclusive_status = VIBERDEN_STATUS_INTERNAL_ERROR;
        let clears_before = env.clear_exclusive_calls;
        assert_eq!(
            c3.clear_exclusive_state(&mut env),
            Err(CpuControlError::BackendFailure { code: 8 })
        );
        assert_eq!(env.clear_exclusive_calls, clears_before + 1);
        assert_eq!(c3.control_op_failures(), 1);
        assert_eq!(
            c3.step(&mut env),
            HaltReason::InternalFault(InternalFaultKind::BackendError)
        );
        assert_eq!(
            c3.run(&mut env),
            HaltReason::InternalFault(InternalFaultKind::BackendError)
        );
        {
            let st = backend_state(&c3).lock().unwrap();
            assert_eq!(st.clear_halt_calls, 0);
            assert_eq!(st.run_calls, 0);
            assert_eq!(st.step_calls, 0);
        }
    }

    struct TestFastmemArena {
        backing: Option<Box<[u8]>>,
        ptr: *mut c_void,
        bits: u32,
        size: u64,
        drop_log: Arc<Mutex<Vec<&'static str>>>,
    }

    impl TestFastmemArena {
        fn owned_4k(drop_log: Arc<Mutex<Vec<&'static str>>>) -> Self {
            let mut backing = vec![0_u8; 4096].into_boxed_slice();
            let ptr = backing.as_mut_ptr().cast::<c_void>();
            Self {
                backing: Some(backing),
                ptr,
                bits: 12,
                size: 4096,
                drop_log,
            }
        }

        fn null_invalid(drop_log: Arc<Mutex<Vec<&'static str>>>) -> Self {
            Self {
                backing: None,
                ptr: ptr::null_mut(),
                bits: 12,
                size: 4096,
                drop_log,
            }
        }
    }

    // SAFETY: `backing` owns the pinned 4 KiB heap buffer (or `None` for the null negative test)
    // for the entire lifetime of `TestFastmemArena`.
    unsafe impl Send for TestFastmemArena {}
    // SAFETY: `ptr` and metadata are immutable after construction; `drop_log` is mutex-guarded.
    unsafe impl Sync for TestFastmemArena {}

    impl fmt::Debug for TestFastmemArena {
        fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
            f.debug_struct("TestFastmemArena")
                .field("has_backing", &self.backing.is_some())
                .field("bits", &self.bits)
                .field("size", &self.size)
                .finish_non_exhaustive()
        }
    }

    // SAFETY: For `owned_4k`, `ptr` points to the pinned 4 KiB `backing` allocation for the entire
    // lifetime of `TestFastmemArena` and `size == 4096 == (1 << 12)`.
    unsafe impl FastmemArenaOwner for TestFastmemArena {
        fn arena_ptr(&self) -> *mut c_void {
            self.ptr
        }
        fn address_space_bits(&self) -> u32 {
            self.bits
        }
        fn arena_size(&self) -> u64 {
            self.size
        }
    }

    impl Drop for TestFastmemArena {
        fn drop(&mut self) {
            self.drop_log.lock().unwrap().push("arena");
        }
    }

    #[test]
    fn r3_fastmem_requires_owner_and_drops_core_before_arena() {
        let (img, mon, mut cfg, log) = make_image_and_monitor();
        let mut raw_buf = [0_u8; 4096];
        let raw_arena_ptr = raw_buf.as_mut_ptr().cast::<c_void>();

        // Safe `DynarmicA64::new` MUST reject non-null `fastmem_arena_ptr` with 0 create calls.
        cfg.fastmem_arena_ptr = raw_arena_ptr;
        cfg.fastmem_address_space_bits = 12;
        cfg.fastmem_arena_size = 4096;
        assert_eq!(
            DynarmicA64::<DummyEnv>::new(img.clone(), &mon, &cfg, CoreExecutionMode::Exact)
                .unwrap_err(),
            DynarmicCoreError::FastmemRequiresOwner
        );
        assert_eq!(monitor_create_calls(&mon), 0);

        // Null arena_ptr from a broken FastmemArenaOwner fails closed with 0 create calls.
        let null_arena: Arc<dyn FastmemArenaOwner> = Arc::new(TestFastmemArena::null_invalid(
            Arc::new(Mutex::new(Vec::new())),
        ));
        assert!(matches!(
            DynarmicA64::<DummyEnv>::new_with_fastmem(
                img.clone(),
                &mon,
                &default_config(&mon),
                CoreExecutionMode::Exact,
                null_arena,
            ),
            Err(DynarmicCoreError::Validation(_))
        ));
        assert_eq!(monitor_create_calls(&mon), 0);

        // Valid `new_with_fastmem` with a real 4 KiB owned arena (bits=12, size=4096): keeps arena
        // alive after caller drops its Arc and drops core strictly before arena and monitor.
        let arena = Arc::new(TestFastmemArena::owned_4k(Arc::clone(&log)));
        let expected_arena_ptr = arena.arena_ptr();
        let weak_arena = Arc::downgrade(&arena);
        let base_cfg = default_config(&mon);
        let core = DynarmicA64::<DummyEnv>::new_with_fastmem(
            img,
            &mon,
            &base_cfg,
            CoreExecutionMode::Exact,
            arena,
        )
        .unwrap();
        assert_eq!(monitor_create_calls(&mon), 1);
        {
            let st = backend_state(&core).lock().unwrap();
            assert_eq!(st.saved_config.fastmem_arena_ptr, expected_arena_ptr);
            assert_eq!(st.saved_config.fastmem_address_space_bits, 12);
            assert_eq!(st.saved_config.fastmem_arena_size, 4096);
        }
        // Caller no longer holds `arena`, yet `core` keeps it alive.
        assert!(weak_arena.upgrade().is_some());
        drop(mon);
        assert!(log.lock().unwrap().is_empty());

        drop(core);
        assert!(weak_arena.upgrade().is_none());
        let events = log.lock().unwrap().clone();
        assert_eq!(events[0], "core");
        assert!(events.contains(&"arena"));
        assert!(events.contains(&"monitor"));
        let core_idx = events.iter().position(|e| *e == "core").unwrap();
        let arena_idx = events.iter().position(|e| *e == "arena").unwrap();
        let mon_idx = events.iter().position(|e| *e == "monitor").unwrap();
        assert!(core_idx < arena_idx);
        assert!(core_idx < mon_idx);
    }

    #[test]
    fn r5_exact_and_verify_reject_imprecise_faults_no_cycles_and_fastmem_exclusive() {
        let reg = ImageRegistry::new();
        let img = reg
            .get_or_register(DynarmicImageKind::Fast, |_| {
                Ok(mock_vtable_with_abi(mock_abi_info_fast))
            })
            .unwrap();
        let mon = ExclusiveMonitor::new(img.clone(), 4).unwrap();
        let base_cfg = default_config(&mon);

        // All 6 invalid combinations across Exact and Verify must fail before `create` (0 calls).
        for mode in [CoreExecutionMode::Exact, CoreExecutionMode::Verify] {
            let mut no_halt = base_cfg;
            no_halt.config_flags &= !CONFIG_FLAG_HOOK_DATA_CACHE_OPS;
            no_halt.check_halt_on_memory_access = 0;
            assert!(matches!(
                DynarmicA64::<DummyEnv>::new(img.clone(), &mon, &no_halt, mode),
                Err(DynarmicCoreError::Validation(_))
            ));

            let mut no_cycles = base_cfg;
            no_cycles.enable_cycle_counting = 0;
            assert!(matches!(
                DynarmicA64::<DummyEnv>::new(img.clone(), &mon, &no_cycles, mode),
                Err(DynarmicCoreError::Validation(_))
            ));

            let mut fm_excl_null = base_cfg;
            fm_excl_null.config_flags |= crate::abi::CONFIG_FLAG_FASTMEM_EXCLUSIVE_ACCESS;
            assert!(matches!(
                DynarmicA64::<DummyEnv>::new(img.clone(), &mon, &fm_excl_null, mode),
                Err(DynarmicCoreError::Validation(_))
            ));

            // Even with a real 4 KiB arena, FASTMEM_EXCLUSIVE_ACCESS is forbidden in Exact/Verify.
            let arena = Arc::new(TestFastmemArena::owned_4k(Arc::new(Mutex::new(Vec::new()))));
            assert!(matches!(
                DynarmicA64::<DummyEnv>::new_with_fastmem(
                    img.clone(),
                    &mon,
                    &fm_excl_null,
                    mode,
                    arena
                ),
                Err(DynarmicCoreError::Validation(_))
            ));
        }
        // FASTMEM_EXCLUSIVE_ACCESS without an arena is also rejected in Fast mode.
        let mut fm_excl_null = base_cfg;
        fm_excl_null.config_flags |= crate::abi::CONFIG_FLAG_FASTMEM_EXCLUSIVE_ACCESS;
        assert!(matches!(
            DynarmicA64::<DummyEnv>::new(img.clone(), &mon, &fm_excl_null, CoreExecutionMode::Fast),
            Err(DynarmicCoreError::Validation(_))
        ));
        assert_eq!(monitor_create_calls(&mon), 0);

        // Valid control cases: Exact default, Verify default, and Fast with relaxed flags + arena.
        let c_exact =
            DynarmicA64::<DummyEnv>::new(img.clone(), &mon, &base_cfg, CoreExecutionMode::Exact)
                .unwrap();
        let c_verify =
            DynarmicA64::<DummyEnv>::new(img.clone(), &mon, &base_cfg, CoreExecutionMode::Verify)
                .unwrap();
        let mut fast_relaxed = base_cfg;
        fast_relaxed.config_flags &= !CONFIG_FLAG_HOOK_DATA_CACHE_OPS;
        fast_relaxed.check_halt_on_memory_access = 0;
        fast_relaxed.enable_cycle_counting = 0;
        fast_relaxed.config_flags |= crate::abi::CONFIG_FLAG_FASTMEM_EXCLUSIVE_ACCESS;
        let arena = Arc::new(TestFastmemArena::owned_4k(Arc::new(Mutex::new(Vec::new()))));
        let c_fast = DynarmicA64::<DummyEnv>::new_with_fastmem(
            img,
            &mon,
            &fast_relaxed,
            CoreExecutionMode::Fast,
            arena,
        )
        .unwrap();
        assert_eq!(monitor_create_calls(&mon), 3);
        drop(c_exact);
        drop(c_verify);
        drop(c_fast);
    }

    #[test]
    fn r4_image_monitor_mismatch_rejected_before_create_and_same_image_reused() {
        let reg_base1 = ImageRegistry::new();
        let img_base1 = reg_base1
            .get_or_register(DynarmicImageKind::Base, |_| Ok(mock_vtable()))
            .unwrap();
        let reg_base2 = ImageRegistry::new();
        let img_base2 = reg_base2
            .get_or_register(DynarmicImageKind::Base, |_| Ok(mock_vtable()))
            .unwrap();
        let reg_fast = ImageRegistry::new();
        let img_fast = reg_fast
            .get_or_register(DynarmicImageKind::Fast, |_| {
                Ok(mock_vtable_with_abi(mock_abi_info_fast))
            })
            .unwrap();

        let mon_base1 = ExclusiveMonitor::new(img_base1.clone(), 4).unwrap();
        let cfg = default_config(&mon_base1);

        // Base monitor + Fast image rejected BEFORE create (create_calls == 0).
        assert_eq!(
            DynarmicA64::<DummyEnv>::new(img_fast, &mon_base1, &cfg, CoreExecutionMode::Fast)
                .unwrap_err(),
            DynarmicCoreError::ImageMonitorMismatch {
                core_image: DynarmicImageKind::Fast,
                monitor_image: DynarmicImageKind::Base,
            }
        );
        assert_eq!(monitor_create_calls(&mon_base1), 0);

        // Two distinct Base instances rejected BEFORE create (create_calls == 0).
        assert_eq!(
            DynarmicA64::<DummyEnv>::new(img_base2, &mon_base1, &cfg, CoreExecutionMode::Exact)
                .unwrap_err(),
            DynarmicCoreError::ImageMonitorMismatch {
                core_image: DynarmicImageKind::Base,
                monitor_image: DynarmicImageKind::Base,
            }
        );
        assert_eq!(monitor_create_calls(&mon_base1), 0);

        // Sequential session reuse on the same registered image succeeds.
        let img_base1_reused = reg_base1
            .get_or_register(DynarmicImageKind::Base, |_| Ok(mock_vtable()))
            .unwrap();
        assert_eq!(img_base1.image_id(), img_base1_reused.image_id());
        let core1 =
            DynarmicA64::<DummyEnv>::new(img_base1, &mon_base1, &cfg, CoreExecutionMode::Exact)
                .unwrap();
        drop(core1);
        let core2 = DynarmicA64::<DummyEnv>::new(
            img_base1_reused,
            &mon_base1,
            &cfg,
            CoreExecutionMode::Exact,
        )
        .unwrap();
        assert_eq!(monitor_create_calls(&mon_base1), 2);
        drop(core2);
    }

    #[test]
    fn r5_base_unsafe_opt_and_regalloc_guard_rejected_before_create() {
        let (img_base, mon_base, cfg_base, _log) = make_image_and_monitor();

        // Base advertising CONFIG_FLAGS_ALL_KNOWN + ALLOW_UNSAFE_OPTIMIZATIONS -> rejected BEFORE create.
        let mut unsafe_cfg = cfg_base;
        unsafe_cfg.config_flags |= CONFIG_FLAG_ALLOW_UNSAFE_OPTIMIZATIONS;
        assert!(matches!(
            DynarmicA64::<DummyEnv>::new(
                img_base.clone(),
                &mon_base,
                &unsafe_cfg,
                CoreExecutionMode::Fast
            ),
            Err(DynarmicCoreError::Validation(
                AbiValidationError::InvalidConfig { .. }
            ))
        ));
        assert_eq!(monitor_create_calls(&mon_base), 0);

        // Fast + ALLOW_UNSAFE_OPTIMIZATIONS -> accepted.
        let reg_fast = ImageRegistry::new();
        let img_fast = reg_fast
            .get_or_register(DynarmicImageKind::Fast, |_| {
                Ok(mock_vtable_with_abi(mock_abi_info_fast))
            })
            .unwrap();
        let mon_fast = ExclusiveMonitor::new(img_fast.clone(), 4).unwrap();
        let mut fast_cfg = default_config(&mon_fast);
        fast_cfg.config_flags |= CONFIG_FLAG_ALLOW_UNSAFE_OPTIMIZATIONS;
        let fast_core =
            DynarmicA64::<DummyEnv>::new(img_fast, &mon_fast, &fast_cfg, CoreExecutionMode::Fast)
                .unwrap();
        assert_eq!(monitor_create_calls(&mon_fast), 1);
        drop(fast_core);

        // Missing ENABLE_REGALLOC_BRANCH_GUARD in debug/verify -> rejected BEFORE create.
        let mut no_guard_cfg = cfg_base;
        no_guard_cfg.config_flags &= !CONFIG_FLAG_ENABLE_REGALLOC_BRANCH_GUARD;
        assert!(matches!(
            DynarmicA64::<DummyEnv>::new(
                img_base,
                &mon_base,
                &no_guard_cfg,
                CoreExecutionMode::Verify
            ),
            Err(DynarmicCoreError::Validation(
                AbiValidationError::InvalidConfig { .. }
            ))
        ));
        assert_eq!(monitor_create_calls(&mon_base), 0);

        // Image not supporting ENABLE_REGALLOC_BRANCH_GUARD -> rejected BEFORE create.
        let reg_no_guard = ImageRegistry::new();
        let img_no_guard = reg_no_guard
            .get_or_register(DynarmicImageKind::Base, |_| {
                Ok(mock_vtable_with_abi(mock_abi_info_base_no_guard))
            })
            .unwrap();
        let mon_no_guard = ExclusiveMonitor::new(img_no_guard.clone(), 4).unwrap();
        let cfg_no_guard = default_config(&mon_no_guard);
        assert!(matches!(
            DynarmicA64::<DummyEnv>::new(
                img_no_guard,
                &mon_no_guard,
                &cfg_no_guard,
                CoreExecutionMode::Verify
            ),
            Err(DynarmicCoreError::Validation(
                AbiValidationError::InvalidConfig { .. }
            ))
        ));
        assert_eq!(monitor_create_calls(&mon_no_guard), 0);
    }

    // Physical-alias exclusive reservation test environment for R1.
    struct ExclusiveAliasEnv {
        ram: [u8; 64],
        reserved_phys: Option<usize>,
        write_watch_armed: bool,
        ram_epoch: u64,
        write_log_entries: u64,
        ticks_left: u64,
        clear_exclusive_calls: u32,
    }

    impl ExclusiveAliasEnv {
        fn new() -> Self {
            Self {
                ram: [0; 64],
                reserved_phys: None,
                write_watch_armed: false,
                ram_epoch: 0,
                write_log_entries: 0,
                ticks_left: 10,
                clear_exclusive_calls: 0,
            }
        }

        // Maps VA 0x1000+off and alias VA 0x2000+off to the same physical offset `off`.
        fn translate(addr: GuestVAddr) -> usize {
            usize::try_from(addr.get() & 0x3F).unwrap()
        }

        fn external_alias_write_u64(&mut self, alias_va: GuestVAddr, val: u64) {
            let phys = Self::translate(alias_va);
            self.ram[phys..phys.saturating_add(8)].copy_from_slice(&val.to_le_bytes());
            self.ram_epoch = self.ram_epoch.saturating_add(1);
            self.write_log_entries = self.write_log_entries.saturating_add(1);
            if self.reserved_phys == Some(phys) {
                self.reserved_phys = None;
                self.write_watch_armed = false;
            }
        }
    }

    impl CpuEnv for ExclusiveAliasEnv {
        fn read_code(&mut self, _: GuestVAddr) -> Result<u32, CpuMemoryFault> {
            Ok(0xD503_201F)
        }
        fn read_u8(&mut self, a: GuestVAddr) -> Result<u8, CpuMemoryFault> {
            Ok(self.ram[Self::translate(a)])
        }
        fn read_u16(&mut self, a: GuestVAddr) -> Result<u16, CpuMemoryFault> {
            let p = Self::translate(a);
            Ok(u16::from_le_bytes([
                self.ram[p],
                self.ram[p.saturating_add(1)],
            ]))
        }
        fn read_u32(&mut self, a: GuestVAddr) -> Result<u32, CpuMemoryFault> {
            let p = Self::translate(a);
            let mut b = [0u8; 4];
            b.copy_from_slice(&self.ram[p..p.saturating_add(4)]);
            Ok(u32::from_le_bytes(b))
        }
        fn read_u64(&mut self, a: GuestVAddr) -> Result<u64, CpuMemoryFault> {
            let p = Self::translate(a);
            let mut b = [0u8; 8];
            b.copy_from_slice(&self.ram[p..p.saturating_add(8)]);
            Ok(u64::from_le_bytes(b))
        }
        fn read_u128(&mut self, a: GuestVAddr) -> Result<u128, CpuMemoryFault> {
            let p = Self::translate(a);
            let mut b = [0u8; 16];
            b.copy_from_slice(&self.ram[p..p.saturating_add(16)]);
            Ok(u128::from_le_bytes(b))
        }
        fn write_u8(&mut self, a: GuestVAddr, v: u8) -> Result<(), CpuMemoryFault> {
            let p = Self::translate(a);
            self.ram[p] = v;
            Ok(())
        }
        fn write_u16(&mut self, a: GuestVAddr, v: u16) -> Result<(), CpuMemoryFault> {
            let p = Self::translate(a);
            self.ram[p..p.saturating_add(2)].copy_from_slice(&v.to_le_bytes());
            Ok(())
        }
        fn write_u32(&mut self, a: GuestVAddr, v: u32) -> Result<(), CpuMemoryFault> {
            let p = Self::translate(a);
            self.ram[p..p.saturating_add(4)].copy_from_slice(&v.to_le_bytes());
            Ok(())
        }
        fn write_u64(&mut self, a: GuestVAddr, v: u64) -> Result<(), CpuMemoryFault> {
            let p = Self::translate(a);
            self.ram[p..p.saturating_add(8)].copy_from_slice(&v.to_le_bytes());
            Ok(())
        }
        fn write_u128(&mut self, a: GuestVAddr, v: u128) -> Result<(), CpuMemoryFault> {
            let p = Self::translate(a);
            self.ram[p..p.saturating_add(16)].copy_from_slice(&v.to_le_bytes());
            Ok(())
        }
        fn read_exclusive_u8(&mut self, a: GuestVAddr) -> Result<u8, CpuMemoryFault> {
            self.reserved_phys = Some(Self::translate(a));
            self.write_watch_armed = true;
            self.read_u8(a)
        }
        fn read_exclusive_u16(&mut self, a: GuestVAddr) -> Result<u16, CpuMemoryFault> {
            self.reserved_phys = Some(Self::translate(a));
            self.write_watch_armed = true;
            self.read_u16(a)
        }
        fn read_exclusive_u32(&mut self, a: GuestVAddr) -> Result<u32, CpuMemoryFault> {
            self.reserved_phys = Some(Self::translate(a));
            self.write_watch_armed = true;
            self.read_u32(a)
        }
        fn read_exclusive_u64(&mut self, a: GuestVAddr) -> Result<u64, CpuMemoryFault> {
            self.reserved_phys = Some(Self::translate(a));
            self.write_watch_armed = true;
            self.read_u64(a)
        }
        fn read_exclusive_u128(&mut self, a: GuestVAddr) -> Result<u128, CpuMemoryFault> {
            self.reserved_phys = Some(Self::translate(a));
            self.write_watch_armed = true;
            self.read_u128(a)
        }
        fn write_exclusive_u8(
            &mut self,
            a: GuestVAddr,
            v: u8,
            exp: u8,
        ) -> Result<bool, CpuMemoryFault> {
            let p = Self::translate(a);
            if self.reserved_phys != Some(p) || self.ram[p] != exp {
                self.reserved_phys = None;
                self.write_watch_armed = false;
                return Ok(false);
            }
            self.ram[p] = v;
            self.ram_epoch = self.ram_epoch.saturating_add(1);
            self.write_log_entries = self.write_log_entries.saturating_add(1);
            self.reserved_phys = None;
            self.write_watch_armed = false;
            Ok(true)
        }
        fn write_exclusive_u16(
            &mut self,
            a: GuestVAddr,
            v: u16,
            exp: u16,
        ) -> Result<bool, CpuMemoryFault> {
            let p = Self::translate(a);
            if self.reserved_phys != Some(p) || self.read_u16(a)? != exp {
                self.reserved_phys = None;
                self.write_watch_armed = false;
                return Ok(false);
            }
            self.write_u16(a, v)?;
            self.ram_epoch = self.ram_epoch.saturating_add(1);
            self.write_log_entries = self.write_log_entries.saturating_add(1);
            self.reserved_phys = None;
            self.write_watch_armed = false;
            Ok(true)
        }
        fn write_exclusive_u32(
            &mut self,
            a: GuestVAddr,
            v: u32,
            exp: u32,
        ) -> Result<bool, CpuMemoryFault> {
            let p = Self::translate(a);
            if self.reserved_phys != Some(p) || self.read_u32(a)? != exp {
                self.reserved_phys = None;
                self.write_watch_armed = false;
                return Ok(false);
            }
            self.write_u32(a, v)?;
            self.ram_epoch = self.ram_epoch.saturating_add(1);
            self.write_log_entries = self.write_log_entries.saturating_add(1);
            self.reserved_phys = None;
            self.write_watch_armed = false;
            Ok(true)
        }
        fn write_exclusive_u64(
            &mut self,
            a: GuestVAddr,
            v: u64,
            exp: u64,
        ) -> Result<bool, CpuMemoryFault> {
            let p = Self::translate(a);
            if self.reserved_phys != Some(p) || self.read_u64(a)? != exp {
                self.reserved_phys = None;
                self.write_watch_armed = false;
                return Ok(false);
            }
            self.write_u64(a, v)?;
            self.ram_epoch = self.ram_epoch.saturating_add(1);
            self.write_log_entries = self.write_log_entries.saturating_add(1);
            self.reserved_phys = None;
            self.write_watch_armed = false;
            Ok(true)
        }
        fn write_exclusive_u128(
            &mut self,
            a: GuestVAddr,
            v: u128,
            exp: u128,
        ) -> Result<bool, CpuMemoryFault> {
            let p = Self::translate(a);
            if self.reserved_phys != Some(p) || self.read_u128(a)? != exp {
                self.reserved_phys = None;
                self.write_watch_armed = false;
                return Ok(false);
            }
            self.write_u128(a, v)?;
            self.ram_epoch = self.ram_epoch.saturating_add(1);
            self.write_log_entries = self.write_log_entries.saturating_add(1);
            self.reserved_phys = None;
            self.write_watch_armed = false;
            Ok(true)
        }
        fn clear_exclusive(&mut self) {
            self.reserved_phys = None;
            self.write_watch_armed = false;
            self.clear_exclusive_calls = self.clear_exclusive_calls.saturating_add(1);
        }
        fn data_cache_op(&mut self, _: DataCacheOp, _: GuestVAddr) -> Result<(), CpuMemoryFault> {
            Ok(())
        }
        fn instruction_cache_op(&mut self, _: InstructionCacheOp, _: GuestVAddr) {}
        fn add_ticks(&mut self, ticks: u64) {
            self.ticks_left = self.ticks_left.saturating_sub(ticks);
        }
        fn ticks_remaining(&self) -> u64 {
            self.ticks_left
        }
        fn cntpct_el0(&self) -> u64 {
            0
        }
        fn cntfrq_el0(&self) -> u32 {
            19_200_000
        }
    }

    #[test]
    fn r1_llsc_64_and_128_preserved_across_step_and_run() {
        let (img, mon, cfg, _log) = make_image_and_monitor();
        let mut core =
            DynarmicA64::<ExclusiveAliasEnv>::new(img, &mon, &cfg, CoreExecutionMode::Exact)
                .unwrap();
        let mut env = ExclusiveAliasEnv::new();

        // 1. 64-bit LDXR -> STXR across 2 consecutive step()s.
        env.write_u64(GuestVAddr::new(0x1000), 0x1111_2222_3333_4444)
            .unwrap();
        {
            let mut st = backend_state(&core).lock().unwrap();
            st.scripted_ops.push_back(MockExecOp::Ldxr64(0x1000));
            st.scripted_ops.push_back(MockExecOp::Stxr64 {
                addr: 0x1000,
                val: 0x5555_6666_7777_8888,
                expected: 0x1111_2222_3333_4444,
            });
        }
        assert_eq!(core.step(&mut env), HaltReason::StepComplete);
        assert!(env.write_watch_armed);
        assert_eq!(core.step(&mut env), HaltReason::StepComplete);
        assert_eq!(backend_state(&core).lock().unwrap().last_stxr_ok, Some(1));
        assert_eq!(
            env.read_u64(GuestVAddr::new(0x1000)).unwrap(),
            0x5555_6666_7777_8888
        );
        assert!(!env.write_watch_armed);

        // 2. 128-bit LDXP -> STXP across 2 consecutive TicksExhausted run() slices.
        let initial_128 = (0xDEAD_BEEF_0000_0001_u128 << 64) | 0xCAFE_BABE_0000_0002_u128;
        let updated_128 = (0x1234_5678_9ABC_DEF0_u128 << 64) | 0x0FED_CBA9_8765_4321_u128;
        env.write_u128(GuestVAddr::new(0x1010), initial_128)
            .unwrap();
        {
            let mut st = backend_state(&core).lock().unwrap();
            st.scripted_ops.push_back(MockExecOp::Ldxp128(0x1010));
            st.scripted_ops.push_back(MockExecOp::Stxp128 {
                addr: 0x1010,
                val: updated_128,
                expected: initial_128,
            });
        }
        env.ticks_left = 1;
        assert_eq!(core.run(&mut env), HaltReason::TicksExhausted);
        assert!(env.write_watch_armed);
        env.ticks_left = 1;
        assert_eq!(core.run(&mut env), HaltReason::TicksExhausted);
        assert_eq!(backend_state(&core).lock().unwrap().last_stxr_ok, Some(1));
        assert_eq!(env.read_u128(GuestVAddr::new(0x1010)).unwrap(), updated_128);
        assert!(!env.write_watch_armed);
    }

    #[test]
    fn r1_llsc_cleared_by_clrex_thread_switch_and_physical_alias_aba() {
        let (img, mon, cfg, _log) = make_image_and_monitor();
        let mut core =
            DynarmicA64::<ExclusiveAliasEnv>::new(img, &mon, &cfg, CoreExecutionMode::Exact)
                .unwrap();
        let mut env = ExclusiveAliasEnv::new();

        // 1. CLREX disarms reservation so subsequent STXR fails.
        env.write_u64(GuestVAddr::new(0x1000), 0xAAAA).unwrap();
        {
            let mut st = backend_state(&core).lock().unwrap();
            st.scripted_ops.push_back(MockExecOp::Ldxr64(0x1000));
            st.scripted_ops.push_back(MockExecOp::Clrex);
            st.scripted_ops.push_back(MockExecOp::Stxr64 {
                addr: 0x1000,
                val: 0xBBBB,
                expected: 0xAAAA,
            });
        }
        assert_eq!(core.step(&mut env), HaltReason::StepComplete);
        assert_eq!(core.step(&mut env), HaltReason::StepComplete);
        assert!(!env.write_watch_armed);
        let epoch_before = env.ram_epoch;
        let log_before = env.write_log_entries;
        assert_eq!(core.step(&mut env), HaltReason::StepComplete);
        assert_eq!(backend_state(&core).lock().unwrap().last_stxr_ok, Some(0));
        assert_eq!(env.read_u64(GuestVAddr::new(0x1000)).unwrap(), 0xAAAA);
        assert_eq!(env.ram_epoch, epoch_before);
        assert_eq!(env.write_log_entries, log_before);

        // 4. Thread switch (`clear_exclusive_state(env)`) disarms both env and backend.
        {
            let mut st = backend_state(&core).lock().unwrap();
            st.scripted_ops.push_back(MockExecOp::Ldxr64(0x1000));
            st.scripted_ops.push_back(MockExecOp::Stxr64 {
                addr: 0x1000,
                val: 0xCCCC,
                expected: 0xAAAA,
            });
        }
        assert_eq!(core.step(&mut env), HaltReason::StepComplete);
        assert!(env.write_watch_armed);
        assert_eq!(core.clear_exclusive_state(&mut env), Ok(()));
        assert!(!env.write_watch_armed);
        assert_eq!(core.step(&mut env), HaltReason::StepComplete);
        assert_eq!(backend_state(&core).lock().unwrap().last_stxr_ok, Some(0));
        assert_eq!(env.read_u64(GuestVAddr::new(0x1000)).unwrap(), 0xAAAA);

        // 5. A -> B -> A via physical alias (VA 0x2000 aliases VA 0x1000) rejects STXR with
        // zero RAM/epoch/log mutation and disarms write-watch.
        {
            let mut st = backend_state(&core).lock().unwrap();
            st.scripted_ops.push_back(MockExecOp::Ldxr64(0x1000));
            st.scripted_ops.push_back(MockExecOp::Stxr64 {
                addr: 0x1000,
                val: 0xDDDD,
                expected: 0xAAAA,
            });
        }
        assert_eq!(core.step(&mut env), HaltReason::StepComplete);
        assert!(env.write_watch_armed);
        env.external_alias_write_u64(GuestVAddr::new(0x2000), 0x9999);
        env.external_alias_write_u64(GuestVAddr::new(0x2000), 0xAAAA);
        assert!(!env.write_watch_armed);
        let ram_snapshot = env.ram;
        let epoch_after_aba = env.ram_epoch;
        let log_after_aba = env.write_log_entries;

        assert_eq!(core.step(&mut env), HaltReason::StepComplete);
        assert_eq!(backend_state(&core).lock().unwrap().last_stxr_ok, Some(0));
        assert_eq!(env.ram, ram_snapshot);
        assert_eq!(env.ram_epoch, epoch_after_aba);
        assert_eq!(env.write_log_entries, log_after_aba);
        assert!(!env.write_watch_armed);
    }

    enum ClosedModeEnv {
        ModeA { ticks_added: u64 },
        ModeB { ticks_added: u64, magic: u64 },
    }

    impl CpuEnv for ClosedModeEnv {
        fn read_code(&mut self, _: GuestVAddr) -> Result<u32, CpuMemoryFault> {
            Ok(0)
        }
        fn read_u8(&mut self, _: GuestVAddr) -> Result<u8, CpuMemoryFault> {
            Ok(0)
        }
        fn read_u16(&mut self, _: GuestVAddr) -> Result<u16, CpuMemoryFault> {
            Ok(0)
        }
        fn read_u32(&mut self, _: GuestVAddr) -> Result<u32, CpuMemoryFault> {
            Ok(0)
        }
        fn read_u64(&mut self, _: GuestVAddr) -> Result<u64, CpuMemoryFault> {
            match self {
                Self::ModeA { .. } => Ok(0xAAAA_BBBB_CCCC_DDDD),
                Self::ModeB { magic, .. } => Ok(*magic),
            }
        }
        fn read_u128(&mut self, _: GuestVAddr) -> Result<u128, CpuMemoryFault> {
            Ok(0)
        }
        fn write_u8(&mut self, _: GuestVAddr, _: u8) -> Result<(), CpuMemoryFault> {
            Ok(())
        }
        fn write_u16(&mut self, _: GuestVAddr, _: u16) -> Result<(), CpuMemoryFault> {
            Ok(())
        }
        fn write_u32(&mut self, _: GuestVAddr, _: u32) -> Result<(), CpuMemoryFault> {
            Ok(())
        }
        fn write_u64(&mut self, _: GuestVAddr, _: u64) -> Result<(), CpuMemoryFault> {
            Ok(())
        }
        fn write_u128(&mut self, _: GuestVAddr, _: u128) -> Result<(), CpuMemoryFault> {
            Ok(())
        }
        fn read_exclusive_u8(&mut self, _: GuestVAddr) -> Result<u8, CpuMemoryFault> {
            Ok(0)
        }
        fn read_exclusive_u16(&mut self, _: GuestVAddr) -> Result<u16, CpuMemoryFault> {
            Ok(0)
        }
        fn read_exclusive_u32(&mut self, _: GuestVAddr) -> Result<u32, CpuMemoryFault> {
            Ok(0)
        }
        fn read_exclusive_u64(&mut self, _: GuestVAddr) -> Result<u64, CpuMemoryFault> {
            Ok(0)
        }
        fn read_exclusive_u128(&mut self, _: GuestVAddr) -> Result<u128, CpuMemoryFault> {
            Ok(0)
        }
        fn write_exclusive_u8(
            &mut self,
            _: GuestVAddr,
            _: u8,
            _: u8,
        ) -> Result<bool, CpuMemoryFault> {
            Ok(false)
        }
        fn write_exclusive_u16(
            &mut self,
            _: GuestVAddr,
            _: u16,
            _: u16,
        ) -> Result<bool, CpuMemoryFault> {
            Ok(false)
        }
        fn write_exclusive_u32(
            &mut self,
            _: GuestVAddr,
            _: u32,
            _: u32,
        ) -> Result<bool, CpuMemoryFault> {
            Ok(false)
        }
        fn write_exclusive_u64(
            &mut self,
            _: GuestVAddr,
            _: u64,
            _: u64,
        ) -> Result<bool, CpuMemoryFault> {
            Ok(false)
        }
        fn write_exclusive_u128(
            &mut self,
            _: GuestVAddr,
            _: u128,
            _: u128,
        ) -> Result<bool, CpuMemoryFault> {
            Ok(false)
        }
        fn clear_exclusive(&mut self) {}
        fn data_cache_op(&mut self, _: DataCacheOp, _: GuestVAddr) -> Result<(), CpuMemoryFault> {
            Ok(())
        }
        fn instruction_cache_op(&mut self, _: InstructionCacheOp, _: GuestVAddr) {}
        fn add_ticks(&mut self, ticks: u64) {
            match self {
                Self::ModeA { ticks_added } | Self::ModeB { ticks_added, .. } => {
                    *ticks_added = ticks_added.saturating_add(ticks);
                }
            }
        }
        fn ticks_remaining(&self) -> u64 {
            10
        }
        fn cntpct_el0(&self) -> u64 {
            0
        }
        fn cntfrq_el0(&self) -> u32 {
            19_200_000
        }
    }

    #[test]
    fn d103c_closed_enum_cpu_env_switches_modes_on_one_core_with_zero_dyn() {
        let (img, mon, cfg, _log) = make_image_and_monitor();
        let mut core =
            DynarmicA64::<ClosedModeEnv>::new(img, &mon, &cfg, CoreExecutionMode::Exact).unwrap();
        {
            let mut st = backend_state(&core).lock().unwrap();
            st.scripted_ops
                .push_back(MockExecOp::Read64AndAddTicks(0x100, 5));
            st.scripted_ops
                .push_back(MockExecOp::Read64AndAddTicks(0x200, 1));
        }

        let mut env = ClosedModeEnv::ModeA { ticks_added: 0 };
        assert_eq!(core.run(&mut env), HaltReason::TicksExhausted);
        assert!(matches!(env, ClosedModeEnv::ModeA { ticks_added: 5 }));
        assert_eq!(
            backend_state(&core).lock().unwrap().last_callback_read64,
            0xAAAA_BBBB_CCCC_DDDD
        );

        env = ClosedModeEnv::ModeB {
            ticks_added: 0,
            magic: 0x1122_3344_5566_7788,
        };
        assert_eq!(core.step(&mut env), HaltReason::StepComplete);
        assert!(matches!(
            env,
            ClosedModeEnv::ModeB {
                ticks_added: 1,
                magic: 0x1122_3344_5566_7788
            }
        ));
        assert_eq!(
            backend_state(&core).lock().unwrap().last_callback_read64,
            0x1122_3344_5566_7788
        );
    }

    #[test]
    fn core_error_display_and_source() {
        let validation =
            DynarmicCoreError::Validation(AbiValidationError::UnknownBackendArch { actual: 5 });
        assert!(validation.source().is_some());
        assert_ne!(validation.to_string(), "");

        let others = [
            DynarmicCoreError::MonitorHandleMismatch,
            DynarmicCoreError::ImageMonitorMismatch {
                core_image: DynarmicImageKind::Fast,
                monitor_image: DynarmicImageKind::Base,
            },
            DynarmicCoreError::FastmemRequiresOwner,
            DynarmicCoreError::CreateFailed { status: 4 },
            DynarmicCoreError::NullHandle,
        ];
        for err in others {
            assert!(err.source().is_none());
            assert_ne!(err.to_string(), "");
        }
    }

    #[test]
    fn smoke_shared_library_full_lifecycle_and_compiler_metadata() {
        let compiler = bridge_cxx_compiler();
        assert_ne!(compiler.trim(), "");
        assert_eq!(compiler, env!("VIBERDEN_DYNARMIC_CXX_COMPILER"));

        let registry = ImageRegistry::new();
        let img = registry
            .load_from_path(DynarmicImageKind::Base, smoke_library_path())
            .unwrap();
        let weak_backing = img
            .backing_weak()
            .expect("smoke library must retain Arc<OsLibraryHandle>");
        let mon = ExclusiveMonitor::new(img.clone(), 4).unwrap();
        let cfg = default_config(&mon);
        let mut core =
            DynarmicA64::<DummyEnv>::new(img.clone(), &mon, &cfg, CoreExecutionMode::Exact)
                .unwrap();

        // Drop registry, image, and monitor while core is still alive: core pins the OS library.
        drop(registry);
        drop(img);
        drop(mon);
        assert!(weak_backing.upgrade().is_some());

        // Exercise real C++20 FFI context, step, run, and control ops.
        let mut ctx = CpuContext {
            pc: GuestVAddr::new(0x4000),
            ..CpuContext::default()
        };
        ctx.x[0] = 0xDEAD_BEEF;
        core.set_context(&ctx).unwrap();
        core.set_tpidrro_el0(0xCAFE_BABE).unwrap();

        let mut env = DummyEnv::new(10);
        assert_eq!(core.step(&mut env), HaltReason::StepComplete);
        let after_step = core.context().unwrap();
        assert_eq!(after_step.pc, GuestVAddr::new(0x4004));
        assert_eq!(after_step.x[0], 0xDEAD_BEEF);
        assert_eq!(after_step.tpidrro_el0, 0xCAFE_BABE);

        assert_eq!(core.run(&mut env), HaltReason::TicksExhausted);
        core.invalidate_cache_range(GuestVAddr::new(0x4000), ByteLen::new(64))
            .unwrap();
        core.clear_cache().unwrap();
        core.clear_exclusive_state(&mut env).unwrap();
        assert_eq!(env.clear_exclusive_calls, 1);

        // Dropping core drops monitor and releases the last Arc<OsLibraryHandle>.
        drop(core);
        assert!(weak_backing.upgrade().is_none());
    }
}
