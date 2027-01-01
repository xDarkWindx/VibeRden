//! Safe Rust wrapper [`DynarmicA32`] over the additive A32 C ABI v1 symbols.
//!
//! Mirrors [`crate::DynarmicA64`] lifecycle, drop-order (`core -> monitor -> fastmem_arena ->
//! image`), UAF-free wake coordination, and `C0 -> C4` interrupt protocol while remaining
//! completely additive to A64.

use std::cell::Cell;
use std::ffi::c_void;
use std::fmt;
use std::marker::PhantomData;
use std::mem::size_of;
use std::ptr;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use viberden_types::addr::{ByteLen, GuestVAddr};
use viberden_types::cpu::{
    Cpsr, CpuContextA32, CpuControlError, CpuCoreA32, CpuEnv, CpuInterruptController,
    CpuInterruptHandle, CpuStateError, Fpscr, HaltReason, InternalFaultKind, InterruptControlError,
    InterruptMask, InterruptWake,
};

use crate::abi::{
    AbiValidationError, CONFIG_FLAG_ENABLE_PAUTH_RETURNS, CONFIG_FLAG_FASTMEM_EXCLUSIVE_ACCESS,
    CONFIG_FLAG_HOOK_DATA_CACHE_OPS, CoreExecutionMode, VIBERDEN_STATUS_OK, ViberdenCpuConfig,
    ViberdenCpuContextA32, ViberdenDynarmicA32Handle, ViberdenDynarmicA32Vtable, ViberdenHaltInfo,
    validate_callbacks, validate_cpu_config,
};
use crate::convert::RawHaltEvent;
use crate::library::{ExclusiveMonitor, ExclusiveMonitorInner, LoadedDynarmicImage};
use crate::trampoline::build_callbacks;
use crate::wake::DynarmicA32WakeState;
use crate::{DynarmicCoreError, FastmemArenaOwner, status_to_i32};

const FORBIDDEN_A32_CONFIG_FLAGS: [u32; 3] = [
    CONFIG_FLAG_FASTMEM_EXCLUSIVE_ACCESS,
    CONFIG_FLAG_HOOK_DATA_CACHE_OPS,
    CONFIG_FLAG_ENABLE_PAUTH_RETURNS,
];

/// Validates A32 architectural PC alignment for the given CPSR execution state:
/// - Thumb (`CPSR.T == 1`, bit 5): 2-byte aligned (`pc & 1 == 0`)
/// - ARM (`CPSR.T == 0`, bit 5): 4-byte aligned (`pc & 3 == 0`)
#[must_use]
pub(crate) const fn is_a32_pc_aligned(pc: u32, cpsr: u32) -> bool {
    if (cpsr & (1 << 5)) != 0 {
        pc.trailing_zeros() >= 1
    } else {
        pc.trailing_zeros() >= 2
    }
}

/// Dynarmic A32 CPU backend over the additive C ABI v1 A32 symbols (`dynarmic-base`).
///
/// Intentionally `Send + !Sync` so non-thread-safe handle queries (`get_context`, `set_context`)
/// can never race across threads.
pub struct DynarmicA32<E: CpuEnv> {
    vtable: ViberdenDynarmicA32Vtable,
    wake_state: Arc<DynarmicA32WakeState>,
    interrupt_controller: CpuInterruptController,
    _monitor: Arc<ExclusiveMonitorInner>,
    _fastmem_arena: Option<Arc<dyn FastmemArenaOwner>>,
    // Declared after `_monitor` and `_fastmem_arena` so drop order is strictly
    // `core -> monitor -> fastmem_arena -> image (OsLibraryHandle)`.
    _image: LoadedDynarmicImage,
    configured_cntfrq_el0: u32,
    fatal_fault: Option<InternalFaultKind>,
    state_op_failures: AtomicU64,
    control_op_failures: AtomicU64,
    _env: PhantomData<fn(&mut E)>,
    _not_sync: PhantomData<Cell<()>>,
}

impl<E: CpuEnv> DynarmicA32<E> {
    /// Creates a new [`DynarmicA32`] core without fastmem.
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

    /// Creates a new [`DynarmicA32`] core with an optional 4 GiB (32-bit) fastmem arena.
    pub fn new_with_fastmem(
        image: LoadedDynarmicImage,
        monitor: &ExclusiveMonitor,
        config: &ViberdenCpuConfig,
        mode: CoreExecutionMode,
        arena: Arc<dyn FastmemArenaOwner>,
    ) -> Result<Self, DynarmicCoreError> {
        if mode == CoreExecutionMode::Exact || mode == CoreExecutionMode::Verify {
            return Err(DynarmicCoreError::Validation(
                AbiValidationError::InvalidConfig {
                    reason: "A32 fastmem is disallowed in Exact/Verify modes until PageLedger coherence is proven",
                },
            ));
        }
        let arena_ptr = arena.arena_ptr();
        if arena_ptr.is_null() {
            return Err(DynarmicCoreError::Validation(
                AbiValidationError::InvalidConfig {
                    reason: "FastmemArenaOwner returned null arena_ptr",
                },
            ));
        }
        if arena.address_space_bits() != 32 {
            return Err(DynarmicCoreError::Validation(
                AbiValidationError::InvalidConfig {
                    reason: "A32 fastmem requires a 32-bit (4 GiB) address space",
                },
            ));
        }
        let mut effective = *config;
        effective.fastmem_arena_ptr = arena_ptr;
        effective.fastmem_address_space_bits = 32;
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
        let Ok(vtable) = image.resolve_a32_vtable() else {
            return Err(DynarmicCoreError::A32NotSupported {
                image: image.kind(),
            });
        };
        if image.image_id() != monitor.image_id() {
            return Err(DynarmicCoreError::ImageMonitorMismatch {
                core_image: image.kind(),
                monitor_image: monitor.image_kind(),
            });
        }
        if config.exclusive_monitor != monitor.raw_ptr() {
            return Err(DynarmicCoreError::MonitorHandleMismatch);
        }
        if config.address_space_bits > 32 {
            return Err(DynarmicCoreError::Validation(
                AbiValidationError::InvalidConfig {
                    reason: "A32 address_space_bits must be <= 32",
                },
            ));
        }
        if config.detect_misaligned_vaddr != 0 {
            return Err(DynarmicCoreError::Validation(
                AbiValidationError::InvalidConfig {
                    reason: "A32 does not support detect_misaligned_vaddr",
                },
            ));
        }
        if FORBIDDEN_A32_CONFIG_FLAGS
            .iter()
            .any(|&flag| (config.config_flags & flag) != 0)
        {
            return Err(DynarmicCoreError::Validation(
                AbiValidationError::InvalidConfig {
                    reason: "config_flags contains flags unsupported by A32",
                },
            ));
        }
        validate_cpu_config(config, image.abi_info(), monitor.processor_count(), mode)
            .map_err(DynarmicCoreError::Validation)?;

        let callbacks = build_callbacks::<E>();
        validate_callbacks(&callbacks).map_err(DynarmicCoreError::Validation)?;

        let mut raw_handle: *mut ViberdenDynarmicA32Handle = ptr::null_mut();
        let page_table = fastmem_arena
            .as_ref()
            .map_or(ptr::null_mut(), |arena| arena.page_table_ptr());
        let (ro_bitmap, ro_bitmap_words) = fastmem_arena
            .as_ref()
            .map_or((ptr::null_mut(), 0), |arena| arena.ro_bitmap());
        let status =
            if page_table.is_null() && ro_bitmap.is_null() {
                // SAFETY: `config`, `callbacks`, and `raw_handle` are valid aligned pointers for the
                // duration of `viberden_dynarmic_a32_create`.
                unsafe {
                    (vtable.create)(
                        config,
                        &raw const callbacks,
                        size_of::<ViberdenCpuContextA32>(),
                        &raw mut raw_handle,
                    )
                }
            } else {
                // Without the tables every place that faults once would leave fastmem for good.
                let create_with_tables = vtable.create_with_fastmem_tables.ok_or(
                    DynarmicCoreError::Validation(AbiValidationError::InvalidConfig {
                        reason: "image lacks viberden_dynarmic_a32_create_with_fastmem_tables",
                    }),
                )?;
                // SAFETY: As above. The tables belong to `fastmem_arena`, which the core keeps alive.
                unsafe {
                    create_with_tables(
                        config,
                        &raw const callbacks,
                        page_table,
                        ro_bitmap,
                        ro_bitmap_words,
                        size_of::<ViberdenCpuContextA32>(),
                        &raw mut raw_handle,
                    )
                }
            };
        if status != VIBERDEN_STATUS_OK {
            return Err(DynarmicCoreError::CreateFailed { status });
        }
        if raw_handle.is_null() {
            return Err(DynarmicCoreError::NullHandle);
        }

        let wake_state =
            DynarmicA32WakeState::new(raw_handle, vtable.halt_execution, vtable.destroy);
        let interrupt_controller =
            CpuInterruptController::new(Some(Arc::clone(&wake_state) as Arc<dyn InterruptWake>));

        Ok(Self {
            vtable,
            wake_state,
            interrupt_controller,
            _monitor: monitor.inner(),
            _fastmem_arena: fastmem_arena,
            _image: image,
            configured_cntfrq_el0: config.cntfrq_el0,
            fatal_fault: None,
            state_op_failures: AtomicU64::new(0),
            control_op_failures: AtomicU64::new(0),
            _env: PhantomData,
            _not_sync: PhantomData,
        })
    }

    /// Returns the number of failed context/tpidruro state calls.
    #[must_use]
    pub fn state_op_failures(&self) -> u64 {
        self.state_op_failures.load(Ordering::Relaxed)
    }

    /// Returns the number of failed cache/exclusive control calls.
    #[must_use]
    pub fn control_op_failures(&self) -> u64 {
        self.control_op_failures.load(Ordering::Relaxed)
    }

    /// Returns the number of failed cross-thread wake calls.
    #[must_use]
    pub fn wake_failures(&self) -> u64 {
        self.wake_state.wake_failures()
    }

    fn record_state_failure(&self) {
        self.state_op_failures.fetch_add(1, Ordering::Relaxed);
    }

    fn record_control_failure(&mut self, fault_kind: InternalFaultKind) {
        self.control_op_failures.fetch_add(1, Ordering::Relaxed);
        if self.fatal_fault.is_none() {
            self.fatal_fault = Some(fault_kind);
        }
    }

    /// Runs guest A32 instructions until ticks expire, interrupt arrives, or a trap occurs.
    pub fn run_core(&mut self, env: &mut E) -> HaltReason {
        self.execute_loop(env, false)
    }

    /// Steps exactly one architectural A32 instruction.
    pub fn step_core(&mut self, env: &mut E) -> HaltReason {
        self.execute_loop(env, true)
    }

    fn execute_loop(&mut self, env: &mut E, is_step: bool) -> HaltReason {
        if let Some(fault) = self.fatal_fault {
            return HaltReason::InternalFault(fault);
        }
        if env.cntfrq_el0() != self.configured_cntfrq_el0 {
            return HaltReason::InternalFault(InternalFaultKind::InvalidState);
        }

        loop {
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

            // SAFETY: `handle` is non-null and exclusively owned by `&mut self`.
            let clear_status = unsafe { (self.vtable.clear_halt)(handle) };
            if clear_status != VIBERDEN_STATUS_OK {
                return HaltReason::InternalFault(InternalFaultKind::BackendError);
            }

            if let Some(active) = self.interrupt_controller.active() {
                return HaltReason::Interrupt(active);
            }

            let mut halt_info = ViberdenHaltInfo::default();
            let env_ptr = ptr::from_mut(env).cast::<c_void>();
            let status = if is_step {
                // SAFETY: `handle` is exclusively owned by `&mut self`, `env_ptr` points to live
                // `E` matching `build_callbacks::<E>()`, and `halt_info` is a valid out-pointer.
                unsafe { (self.vtable.step)(handle, env_ptr, &raw mut halt_info) }
            } else {
                // SAFETY: Same invariants as `step` above.
                unsafe { (self.vtable.run)(handle, env_ptr, &raw mut halt_info) }
            };
            if status != VIBERDEN_STATUS_OK {
                return HaltReason::InternalFault(InternalFaultKind::BackendError);
            }

            match RawHaltEvent::try_from(&halt_info) {
                Ok(RawHaltEvent::Resolved(reason)) => {
                    let mismatched = if is_step {
                        matches!(reason, HaltReason::TicksExhausted)
                    } else {
                        matches!(reason, HaltReason::StepComplete)
                    };
                    if mismatched {
                        return HaltReason::InternalFault(InternalFaultKind::InvalidState);
                    }
                    return reason;
                }
                Ok(RawHaltEvent::ExternalInterrupt) => {
                    if let Some(active) = self.interrupt_controller.active() {
                        return HaltReason::Interrupt(active);
                    }
                }
                // Only the 64-bit core leaves blocks to its caller.
                Ok(RawHaltEvent::ColdBlock) | Err(_) => {
                    return HaltReason::InternalFault(InternalFaultKind::InvalidState);
                }
            }
        }
    }

    /// Reads the raw C ABI A32 context snapshot.
    pub fn context_raw(&self) -> Result<ViberdenCpuContextA32, CpuStateError> {
        let handle = self.wake_state.raw_handle();
        if handle.is_null() {
            self.record_state_failure();
            return Err(CpuStateError::InvalidState);
        }
        let mut raw_ctx = ViberdenCpuContextA32::default();
        // SAFETY: `handle` is live under `&self` on the owning CPU thread and `raw_ctx` is a
        // valid writable out-pointer.
        let status = unsafe {
            (self.vtable.get_context)(handle, size_of::<ViberdenCpuContextA32>(), &raw mut raw_ctx)
        };
        if status != VIBERDEN_STATUS_OK {
            self.record_state_failure();
            return Err(CpuStateError::BackendFailure {
                code: status_to_i32(status),
            });
        }
        if raw_ctx.reserved != 0 {
            self.record_state_failure();
            return Err(CpuStateError::InvalidAbiPayload {
                reserved_bits: u32::try_from(raw_ctx.reserved).unwrap_or(u32::MAX),
            });
        }
        Ok(raw_ctx)
    }

    /// Replaces the raw C ABI A32 context state.
    pub fn set_context_raw(&mut self, ctx: &ViberdenCpuContextA32) -> Result<(), CpuStateError> {
        let handle = self.wake_state.raw_handle();
        if handle.is_null() || !is_a32_pc_aligned(ctx.r[15], ctx.cpsr) {
            self.record_state_failure();
            return Err(CpuStateError::InvalidState);
        }
        // SAFETY: `handle` is exclusively owned by `&mut self` and `ctx` is valid for the call.
        let status =
            unsafe { (self.vtable.set_context)(handle, size_of::<ViberdenCpuContextA32>(), ctx) };
        if status != VIBERDEN_STATUS_OK {
            self.record_state_failure();
            return Err(CpuStateError::BackendFailure {
                code: status_to_i32(status),
            });
        }
        Ok(())
    }

    /// Fast path to update `TPIDRURO` (CP15 `c13, c0, 3`).
    pub fn set_tpidruro_raw(&mut self, val: u32) -> Result<(), CpuStateError> {
        let handle = self.wake_state.raw_handle();
        if handle.is_null() {
            self.record_state_failure();
            return Err(CpuStateError::InvalidState);
        }
        // SAFETY: `handle` is exclusively owned by `&mut self`.
        let status = unsafe { (self.vtable.set_tpidruro)(handle, val) };
        if status != VIBERDEN_STATUS_OK {
            self.record_state_failure();
            return Err(CpuStateError::BackendFailure {
                code: status_to_i32(status),
            });
        }
        Ok(())
    }

    /// Returns a cloneable producer handle for cross-thread interrupts.
    #[must_use]
    pub fn interrupt_handle_core(&self) -> CpuInterruptHandle {
        self.interrupt_controller.handle()
    }

    /// Atomically consumes edge-triggered interrupt doorbells.
    pub fn take_interrupt_core(
        &mut self,
        mask: InterruptMask,
    ) -> Result<InterruptMask, InterruptControlError> {
        self.interrupt_controller.take(mask)
    }

    /// Invalidates cached A32 translations covering `[addr, addr + len)`.
    pub fn invalidate_cache_range_core(
        &mut self,
        addr: GuestVAddr,
        len: ByteLen,
    ) -> Result<(), CpuControlError> {
        let handle = self.wake_state.raw_handle();
        if handle.is_null() || self.fatal_fault.is_some() {
            self.record_control_failure(InternalFaultKind::InvalidState);
            return Err(CpuControlError::InvalidState);
        }
        if len.get() == 0 {
            return Ok(());
        }
        let Ok(addr32) = u32::try_from(addr.get()) else {
            return Ok(());
        };
        if addr32 == 0 && len.get() >= 0x1_0000_0000 {
            return self.clear_cache_core();
        }
        let max_len = u64::from(u32::MAX.saturating_sub(addr32)).saturating_add(1);
        let clamped_len = u32::try_from(len.get().min(max_len)).unwrap_or(u32::MAX);
        // SAFETY: `handle` is exclusively owned by `&mut self`.
        let status = unsafe { (self.vtable.invalidate_cache_range)(handle, addr32, clamped_len) };
        if status != VIBERDEN_STATUS_OK {
            self.record_control_failure(InternalFaultKind::BackendError);
            return Err(CpuControlError::BackendFailure {
                code: status_to_i32(status),
            });
        }
        Ok(())
    }

    /// Invalidates all cached A32 translations.
    pub fn clear_cache_core(&mut self) -> Result<(), CpuControlError> {
        let handle = self.wake_state.raw_handle();
        if handle.is_null() || self.fatal_fault.is_some() {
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

    /// Disarms both the environment exclusive monitor and the local A32 exclusive state.
    pub fn clear_exclusive_state_core(&mut self, env: &mut E) -> Result<(), CpuControlError> {
        let handle = self.wake_state.raw_handle();
        if handle.is_null() || self.fatal_fault.is_some() {
            self.record_control_failure(InternalFaultKind::InvalidState);
            return Err(CpuControlError::InvalidState);
        }
        env.clear_exclusive();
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

impl<E: CpuEnv> Drop for DynarmicA32<E> {
    fn drop(&mut self) {
        self.wake_state.close_and_destroy();
    }
}

impl<E: CpuEnv> fmt::Debug for DynarmicA32<E> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("DynarmicA32")
            .field("wake_state", &self.wake_state)
            .field("interrupt_controller", &self.interrupt_controller)
            .field("fatal_fault", &self.fatal_fault)
            .field("state_op_failures", &self.state_op_failures())
            .field("control_op_failures", &self.control_op_failures())
            .finish_non_exhaustive()
    }
}

impl From<&CpuContextA32> for ViberdenCpuContextA32 {
    fn from(ctx: &CpuContextA32) -> Self {
        Self {
            r: ctx.r,
            ext_regs: ctx.ext_regs,
            cpsr: ctx.cpsr.raw(),
            fpscr: ctx.fpscr.raw(),
            tpidr_urw: ctx.tpidr_urw,
            tpidr_uro: ctx.tpidr_uro,
            reserved: 0,
        }
    }
}

impl TryFrom<&ViberdenCpuContextA32> for CpuContextA32 {
    type Error = CpuStateError;

    fn try_from(raw: &ViberdenCpuContextA32) -> Result<Self, Self::Error> {
        if raw.reserved != 0 {
            return Err(CpuStateError::InvalidAbiPayload {
                reserved_bits: u32::try_from(raw.reserved).unwrap_or(u32::MAX),
            });
        }
        Ok(Self {
            r: raw.r,
            ext_regs: raw.ext_regs,
            cpsr: Cpsr::from_raw(raw.cpsr),
            fpscr: Fpscr::from_raw(raw.fpscr),
            tpidr_urw: raw.tpidr_urw,
            tpidr_uro: raw.tpidr_uro,
        })
    }
}

impl<E: CpuEnv> CpuCoreA32<E> for DynarmicA32<E> {
    fn run(&mut self, env: &mut E) -> HaltReason {
        self.run_core(env)
    }

    fn step(&mut self, env: &mut E) -> HaltReason {
        self.step_core(env)
    }

    fn context(&self) -> Result<CpuContextA32, CpuStateError> {
        let raw = self.context_raw()?;
        CpuContextA32::try_from(&raw)
    }

    fn set_context(&mut self, ctx: &CpuContextA32) -> Result<(), CpuStateError> {
        let raw = ViberdenCpuContextA32::from(ctx);
        self.set_context_raw(&raw)
    }

    fn set_tpidruro(&mut self, val: u32) -> Result<(), CpuStateError> {
        self.set_tpidruro_raw(val)
    }

    fn interrupt_handle(&self) -> CpuInterruptHandle {
        self.interrupt_handle_core()
    }

    fn take_interrupt(
        &mut self,
        mask: InterruptMask,
    ) -> Result<InterruptMask, InterruptControlError> {
        self.take_interrupt_core(mask)
    }

    fn invalidate_cache_range(
        &mut self,
        addr: GuestVAddr,
        len: ByteLen,
    ) -> Result<(), CpuControlError> {
        self.invalidate_cache_range_core(addr, len)
    }

    fn clear_cache(&mut self) -> Result<(), CpuControlError> {
        self.clear_cache_core()
    }

    fn clear_exclusive_state(&mut self, env: &mut E) -> Result<(), CpuControlError> {
        self.clear_exclusive_state_core(env)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::abi::{
        CONFIG_FLAG_ENABLE_REGALLOC_BRANCH_GUARD, CONFIG_FLAG_HOOK_ISB, DEFAULT_CODE_CACHE_SIZE,
        DynarmicImageKind, VIBERDEN_DYNARMIC_ABI_VERSION, VIBERDEN_STATUS_INVALID_ARGUMENT,
        VIBERDEN_STATUS_SIZE_MISMATCH,
    };
    use crate::library::ImageRegistry;
    use crate::{base_library_path, smoke_library_path};
    use viberden_types::cpu::{
        CpuMemoryFault, DataCacheOp, InstructionCacheOp, MemoryAccessKind, MemoryFaultKind,
    };

    struct DummyA32Env;

    impl CpuEnv for DummyA32Env {
        fn read_code(&mut self, addr: GuestVAddr) -> Result<u32, CpuMemoryFault> {
            Err(CpuMemoryFault {
                addr,
                size: ByteLen::new(4),
                access: MemoryAccessKind::Execute,
                kind: MemoryFaultKind::Unmapped,
            })
        }
        fn read_u8(&mut self, addr: GuestVAddr) -> Result<u8, CpuMemoryFault> {
            Err(CpuMemoryFault {
                addr,
                size: ByteLen::new(1),
                access: MemoryAccessKind::Read,
                kind: MemoryFaultKind::Unmapped,
            })
        }
        fn read_u16(&mut self, addr: GuestVAddr) -> Result<u16, CpuMemoryFault> {
            Err(CpuMemoryFault {
                addr,
                size: ByteLen::new(2),
                access: MemoryAccessKind::Read,
                kind: MemoryFaultKind::Unmapped,
            })
        }
        fn read_u32(&mut self, addr: GuestVAddr) -> Result<u32, CpuMemoryFault> {
            Err(CpuMemoryFault {
                addr,
                size: ByteLen::new(4),
                access: MemoryAccessKind::Read,
                kind: MemoryFaultKind::Unmapped,
            })
        }
        fn read_u64(&mut self, addr: GuestVAddr) -> Result<u64, CpuMemoryFault> {
            Err(CpuMemoryFault {
                addr,
                size: ByteLen::new(8),
                access: MemoryAccessKind::Read,
                kind: MemoryFaultKind::Unmapped,
            })
        }
        fn read_u128(&mut self, addr: GuestVAddr) -> Result<u128, CpuMemoryFault> {
            Err(CpuMemoryFault {
                addr,
                size: ByteLen::new(16),
                access: MemoryAccessKind::Read,
                kind: MemoryFaultKind::Unmapped,
            })
        }
        fn write_u8(&mut self, addr: GuestVAddr, _v: u8) -> Result<(), CpuMemoryFault> {
            Err(CpuMemoryFault {
                addr,
                size: ByteLen::new(1),
                access: MemoryAccessKind::Write,
                kind: MemoryFaultKind::Unmapped,
            })
        }
        fn write_u16(&mut self, addr: GuestVAddr, _v: u16) -> Result<(), CpuMemoryFault> {
            Err(CpuMemoryFault {
                addr,
                size: ByteLen::new(2),
                access: MemoryAccessKind::Write,
                kind: MemoryFaultKind::Unmapped,
            })
        }
        fn write_u32(&mut self, addr: GuestVAddr, _v: u32) -> Result<(), CpuMemoryFault> {
            Err(CpuMemoryFault {
                addr,
                size: ByteLen::new(4),
                access: MemoryAccessKind::Write,
                kind: MemoryFaultKind::Unmapped,
            })
        }
        fn write_u64(&mut self, addr: GuestVAddr, _v: u64) -> Result<(), CpuMemoryFault> {
            Err(CpuMemoryFault {
                addr,
                size: ByteLen::new(8),
                access: MemoryAccessKind::Write,
                kind: MemoryFaultKind::Unmapped,
            })
        }
        fn write_u128(&mut self, addr: GuestVAddr, _v: u128) -> Result<(), CpuMemoryFault> {
            Err(CpuMemoryFault {
                addr,
                size: ByteLen::new(16),
                access: MemoryAccessKind::Write,
                kind: MemoryFaultKind::Unmapped,
            })
        }
        fn read_exclusive_u8(&mut self, addr: GuestVAddr) -> Result<u8, CpuMemoryFault> {
            self.read_u8(addr)
        }
        fn read_exclusive_u16(&mut self, addr: GuestVAddr) -> Result<u16, CpuMemoryFault> {
            self.read_u16(addr)
        }
        fn read_exclusive_u32(&mut self, addr: GuestVAddr) -> Result<u32, CpuMemoryFault> {
            self.read_u32(addr)
        }
        fn read_exclusive_u64(&mut self, addr: GuestVAddr) -> Result<u64, CpuMemoryFault> {
            self.read_u64(addr)
        }
        fn read_exclusive_u128(&mut self, addr: GuestVAddr) -> Result<u128, CpuMemoryFault> {
            self.read_u128(addr)
        }
        fn write_exclusive_u8(
            &mut self,
            addr: GuestVAddr,
            _v: u8,
            _e: u8,
        ) -> Result<bool, CpuMemoryFault> {
            self.write_u8(addr, 0).map(|()| false)
        }
        fn write_exclusive_u16(
            &mut self,
            addr: GuestVAddr,
            _v: u16,
            _e: u16,
        ) -> Result<bool, CpuMemoryFault> {
            self.write_u16(addr, 0).map(|()| false)
        }
        fn write_exclusive_u32(
            &mut self,
            addr: GuestVAddr,
            _v: u32,
            _e: u32,
        ) -> Result<bool, CpuMemoryFault> {
            self.write_u32(addr, 0).map(|()| false)
        }
        fn write_exclusive_u64(
            &mut self,
            addr: GuestVAddr,
            _v: u64,
            _e: u64,
        ) -> Result<bool, CpuMemoryFault> {
            self.write_u64(addr, 0).map(|()| false)
        }
        fn write_exclusive_u128(
            &mut self,
            addr: GuestVAddr,
            _v: u128,
            _e: u128,
        ) -> Result<bool, CpuMemoryFault> {
            self.write_u128(addr, 0).map(|()| false)
        }
        fn clear_exclusive(&mut self) {}
        fn is_read_only_memory(&self, _addr: GuestVAddr) -> bool {
            false
        }
        fn data_cache_op(
            &mut self,
            _op: DataCacheOp,
            _va: GuestVAddr,
        ) -> Result<(), CpuMemoryFault> {
            Ok(())
        }
        fn instruction_cache_op(&mut self, _op: InstructionCacheOp, _va: GuestVAddr) {}
        fn add_ticks(&mut self, _ticks: u64) {}
        fn ticks_remaining(&self) -> u64 {
            100
        }
        fn cntpct_el0(&self) -> u64 {
            0
        }
        fn cntfrq_el0(&self) -> u32 {
            19_200_000
        }
    }

    fn base_a32_config(monitor: &ExclusiveMonitor) -> ViberdenCpuConfig {
        ViberdenCpuConfig {
            abi_version: VIBERDEN_DYNARMIC_ABI_VERSION,
            struct_size: 80,
            cntfrq_el0: 19_200_000,
            address_space_bits: 32,
            fastmem_address_space_bits: 0,
            code_cache_size: DEFAULT_CODE_CACHE_SIZE,
            processor_id: 0,
            processor_count: 1,
            exclusive_monitor: monitor.raw_ptr(),
            fastmem_arena_ptr: ptr::null_mut(),
            fastmem_arena_size: 0,
            cpu_jit_off_mask: 0,
            host_feature_mask: 0,
            enable_cycle_counting: 1,
            check_halt_on_memory_access: 1,
            detect_misaligned_vaddr: 0,
            fastmem_fault_site_mode: 0,
            config_flags: CONFIG_FLAG_ENABLE_REGALLOC_BRANCH_GUARD | CONFIG_FLAG_HOOK_ISB,
        }
    }

    #[test]
    fn a32_create_validates_normative_initial_context_and_rejects_bad_size_or_cpsr() {
        let reg = ImageRegistry::new();
        let image = reg
            .load_from_path(DynarmicImageKind::Base, base_library_path())
            .expect("load base library");
        // #250 [B1]: strict v1 A64 ABI info has flags == 0 while A32 is discovered lazily.
        assert_eq!(image.abi_info().flags, 0);
        assert!(image.supports_a32());
        let monitor = ExclusiveMonitor::new(image.clone(), 1).expect("monitor");
        let cfg = base_a32_config(&monitor);

        // Size mismatch on raw a32_create must fail closed with VIBERDEN_STATUS_SIZE_MISMATCH.
        let vtable = image.resolve_a32_vtable().expect("a32 vtable");
        let cbs = build_callbacks::<DummyA32Env>();
        let mut raw = ptr::null_mut();
        // SAFETY: Valid pointers, deliberately passing wrong context_a32_size.
        let st = unsafe { (vtable.create)(&raw const cfg, &raw const cbs, 340, &raw mut raw) };
        assert_eq!(st, VIBERDEN_STATUS_SIZE_MISMATCH);
        assert!(raw.is_null());

        let mut core =
            DynarmicA32::<DummyA32Env>::new(image, &monitor, &cfg, CoreExecutionMode::Exact)
                .expect("create DynarmicA32");

        // #245 [B2]: normative initial state immediately after create.
        let initial = core.context_raw().expect("initial get_context");
        assert_eq!(initial, ViberdenCpuContextA32::default());
        assert_eq!(initial.r, [0; 16]);
        assert_eq!(initial.ext_regs, [0; 64]);
        assert_eq!(initial.cpsr, 0x0000_0010);
        assert_eq!(initial.fpscr, 0);
        assert_eq!(initial.tpidr_urw, 0);
        assert_eq!(initial.tpidr_uro, 0);
        assert_eq!(initial.reserved, 0);

        // Non-zero _reserved and non-User CPSR rejected fail-closed.
        let mut bad_res = initial;
        bad_res.reserved = 1;
        assert_eq!(
            core.set_context_raw(&bad_res),
            Err(CpuStateError::BackendFailure {
                code: status_to_i32(VIBERDEN_STATUS_INVALID_ARGUMENT),
            })
        );
        let mut bad_mode = initial;
        bad_mode.cpsr = 0x0000_0013; // Supervisor mode forbidden
        assert_eq!(
            core.set_context_raw(&bad_mode),
            Err(CpuStateError::BackendFailure {
                code: status_to_i32(VIBERDEN_STATUS_INVALID_ARGUMENT),
            })
        );
        let mut bad_jazelle = initial;
        bad_jazelle.cpsr = 0x0100_0010; // Jazelle bit forbidden
        assert_eq!(
            core.set_context_raw(&bad_jazelle),
            Err(CpuStateError::BackendFailure {
                code: status_to_i32(VIBERDEN_STATUS_INVALID_ARGUMENT),
            })
        );

        // Smoke library does not advertise A32 -> fail closed with A32NotSupported.
        let smoke_reg = ImageRegistry::new();
        let smoke_img = smoke_reg
            .load_from_path(DynarmicImageKind::Base, smoke_library_path())
            .expect("load smoke");
        assert!(!smoke_img.supports_a32());
        let smoke_mon = ExclusiveMonitor::new(smoke_img.clone(), 1).expect("smoke monitor");
        let smoke_cfg = base_a32_config(&smoke_mon);
        let err = DynarmicA32::<DummyA32Env>::new(
            smoke_img,
            &smoke_mon,
            &smoke_cfg,
            CoreExecutionMode::Exact,
        )
        .unwrap_err();
        assert_eq!(
            err,
            DynarmicCoreError::A32NotSupported {
                image: DynarmicImageKind::Base,
            }
        );
    }

    #[derive(Debug)]
    struct BadFastmemOwner {
        bits: u32,
        buf: Box<[u8; 64]>,
    }

    // SAFETY: Test-only owner whose pointer is non-null and never actually dereferenced because
    // `new_with_fastmem` rejects `bits != 32` before calling into C++.
    unsafe impl FastmemArenaOwner for BadFastmemOwner {
        fn arena_ptr(&self) -> *mut c_void {
            ptr::from_ref(self.buf.as_ref()).cast_mut().cast::<c_void>()
        }
        fn address_space_bits(&self) -> u32 {
            self.bits
        }
        fn arena_size(&self) -> u64 {
            1_u64 << self.bits
        }
    }

    struct MiniA32Env {
        code: [u32; 4],
        ticks: u64,
        clear_ex: u64,
    }

    impl CpuEnv for MiniA32Env {
        fn read_code(&mut self, addr: GuestVAddr) -> Result<u32, CpuMemoryFault> {
            let idx = usize::try_from((addr.get().wrapping_sub(0x1000)) >> 2).unwrap_or(99);
            self.code.get(idx).copied().ok_or(CpuMemoryFault {
                addr,
                size: ByteLen::new(4),
                access: MemoryAccessKind::Execute,
                kind: MemoryFaultKind::Unmapped,
            })
        }
        fn read_u8(&mut self, addr: GuestVAddr) -> Result<u8, CpuMemoryFault> {
            Err(CpuMemoryFault {
                addr,
                size: ByteLen::new(1),
                access: MemoryAccessKind::Read,
                kind: MemoryFaultKind::Unmapped,
            })
        }
        fn read_u16(&mut self, addr: GuestVAddr) -> Result<u16, CpuMemoryFault> {
            Err(CpuMemoryFault {
                addr,
                size: ByteLen::new(2),
                access: MemoryAccessKind::Read,
                kind: MemoryFaultKind::Unmapped,
            })
        }
        fn read_u32(&mut self, addr: GuestVAddr) -> Result<u32, CpuMemoryFault> {
            Err(CpuMemoryFault {
                addr,
                size: ByteLen::new(4),
                access: MemoryAccessKind::Read,
                kind: MemoryFaultKind::Unmapped,
            })
        }
        fn read_u64(&mut self, addr: GuestVAddr) -> Result<u64, CpuMemoryFault> {
            Err(CpuMemoryFault {
                addr,
                size: ByteLen::new(8),
                access: MemoryAccessKind::Read,
                kind: MemoryFaultKind::Unmapped,
            })
        }
        fn read_u128(&mut self, addr: GuestVAddr) -> Result<u128, CpuMemoryFault> {
            Err(CpuMemoryFault {
                addr,
                size: ByteLen::new(16),
                access: MemoryAccessKind::Read,
                kind: MemoryFaultKind::Unmapped,
            })
        }
        fn write_u8(&mut self, addr: GuestVAddr, _: u8) -> Result<(), CpuMemoryFault> {
            Err(CpuMemoryFault {
                addr,
                size: ByteLen::new(1),
                access: MemoryAccessKind::Write,
                kind: MemoryFaultKind::Unmapped,
            })
        }
        fn write_u16(&mut self, addr: GuestVAddr, _: u16) -> Result<(), CpuMemoryFault> {
            Err(CpuMemoryFault {
                addr,
                size: ByteLen::new(2),
                access: MemoryAccessKind::Write,
                kind: MemoryFaultKind::Unmapped,
            })
        }
        fn write_u32(&mut self, addr: GuestVAddr, _: u32) -> Result<(), CpuMemoryFault> {
            Err(CpuMemoryFault {
                addr,
                size: ByteLen::new(4),
                access: MemoryAccessKind::Write,
                kind: MemoryFaultKind::Unmapped,
            })
        }
        fn write_u64(&mut self, addr: GuestVAddr, _: u64) -> Result<(), CpuMemoryFault> {
            Err(CpuMemoryFault {
                addr,
                size: ByteLen::new(8),
                access: MemoryAccessKind::Write,
                kind: MemoryFaultKind::Unmapped,
            })
        }
        fn write_u128(&mut self, addr: GuestVAddr, _: u128) -> Result<(), CpuMemoryFault> {
            Err(CpuMemoryFault {
                addr,
                size: ByteLen::new(16),
                access: MemoryAccessKind::Write,
                kind: MemoryFaultKind::Unmapped,
            })
        }
        fn read_exclusive_u8(&mut self, addr: GuestVAddr) -> Result<u8, CpuMemoryFault> {
            self.read_u8(addr)
        }
        fn read_exclusive_u16(&mut self, addr: GuestVAddr) -> Result<u16, CpuMemoryFault> {
            self.read_u16(addr)
        }
        fn read_exclusive_u32(&mut self, addr: GuestVAddr) -> Result<u32, CpuMemoryFault> {
            self.read_u32(addr)
        }
        fn read_exclusive_u64(&mut self, addr: GuestVAddr) -> Result<u64, CpuMemoryFault> {
            self.read_u64(addr)
        }
        fn read_exclusive_u128(&mut self, addr: GuestVAddr) -> Result<u128, CpuMemoryFault> {
            self.read_u128(addr)
        }
        fn write_exclusive_u8(
            &mut self,
            addr: GuestVAddr,
            _: u8,
            _: u8,
        ) -> Result<bool, CpuMemoryFault> {
            self.write_u8(addr, 0).map(|()| false)
        }
        fn write_exclusive_u16(
            &mut self,
            addr: GuestVAddr,
            _: u16,
            _: u16,
        ) -> Result<bool, CpuMemoryFault> {
            self.write_u16(addr, 0).map(|()| false)
        }
        fn write_exclusive_u32(
            &mut self,
            addr: GuestVAddr,
            _: u32,
            _: u32,
        ) -> Result<bool, CpuMemoryFault> {
            self.write_u32(addr, 0).map(|()| false)
        }
        fn write_exclusive_u64(
            &mut self,
            addr: GuestVAddr,
            _: u64,
            _: u64,
        ) -> Result<bool, CpuMemoryFault> {
            self.write_u64(addr, 0).map(|()| false)
        }
        fn write_exclusive_u128(
            &mut self,
            addr: GuestVAddr,
            _: u128,
            _: u128,
        ) -> Result<bool, CpuMemoryFault> {
            self.write_u128(addr, 0).map(|()| false)
        }
        fn clear_exclusive(&mut self) {
            self.clear_ex = self.clear_ex.saturating_add(1);
        }
        fn is_read_only_memory(&self, _: GuestVAddr) -> bool {
            false
        }
        fn data_cache_op(&mut self, _: DataCacheOp, _: GuestVAddr) -> Result<(), CpuMemoryFault> {
            Ok(())
        }
        fn instruction_cache_op(&mut self, _: InstructionCacheOp, _: GuestVAddr) {}
        fn add_ticks(&mut self, ticks: u64) {
            self.ticks = self.ticks.saturating_sub(ticks);
        }
        fn ticks_remaining(&self) -> u64 {
            self.ticks
        }
        fn cntpct_el0(&self) -> u64 {
            0
        }
        fn cntfrq_el0(&self) -> u32 {
            19_200_000
        }
    }

    #[test]
    fn a32_fastmem_disallowed_in_exact_and_verify_modes() {
        let reg = ImageRegistry::new();
        let image = reg
            .load_from_path(DynarmicImageKind::Base, base_library_path())
            .expect("load base");
        let monitor = ExclusiveMonitor::new(image.clone(), 1).expect("monitor");
        let cfg = base_a32_config(&monitor);
        let ok_owner = Arc::new(BadFastmemOwner {
            bits: 32,
            buf: Box::new([0; 64]),
        });
        for disallowed_mode in [CoreExecutionMode::Exact, CoreExecutionMode::Verify] {
            assert_eq!(
                DynarmicA32::<MiniA32Env>::new_with_fastmem(
                    image.clone(),
                    &monitor,
                    &cfg,
                    disallowed_mode,
                    Arc::clone(&ok_owner) as Arc<dyn FastmemArenaOwner>,
                )
                .unwrap_err(),
                DynarmicCoreError::Validation(AbiValidationError::InvalidConfig {
                    reason: "A32 fastmem is disallowed in Exact/Verify modes until PageLedger coherence is proven",
                })
            );
        }
    }

    #[test]
    fn a32_wrapper_lifecycle_errors_control_ops_and_debug() {
        let reg = ImageRegistry::new();
        let image = reg
            .load_from_path(DynarmicImageKind::Base, base_library_path())
            .expect("load base");
        let monitor = ExclusiveMonitor::new(image.clone(), 1).expect("monitor");
        let mut cfg = base_a32_config(&monitor);
        cfg.address_space_bits = 28; // valid <= 32

        let bad_owner = Arc::new(BadFastmemOwner {
            bits: 36,
            buf: Box::new([0; 64]),
        });
        assert_eq!(
            DynarmicA32::<MiniA32Env>::new_with_fastmem(
                image.clone(),
                &monitor,
                &cfg,
                CoreExecutionMode::Fast,
                bad_owner,
            )
            .unwrap_err(),
            DynarmicCoreError::Validation(AbiValidationError::InvalidConfig {
                reason: "A32 fastmem requires a 32-bit (4 GiB) address space",
            })
        );
        assert!(
            format!(
                "{}",
                DynarmicCoreError::A32NotSupported {
                    image: DynarmicImageKind::Base,
                }
            )
            .contains("A32")
        );

        let mut core =
            DynarmicA32::<MiniA32Env>::new(image, &monitor, &cfg, CoreExecutionMode::Exact)
                .expect("create A32");
        assert_eq!(core.state_op_failures(), 0);
        assert_eq!(core.control_op_failures(), 0);
        assert_eq!(core.wake_failures(), 0);
        core.wake_state.record_wake_failure_for_test();
        assert_eq!(core.wake_failures(), 1);
        assert!(format!("{core:?}").contains("DynarmicA32"));

        // TryFrom<&ViberdenCpuContextA32> reserved checks.
        let bad_low = ViberdenCpuContextA32 {
            reserved: 0x1234,
            ..ViberdenCpuContextA32::default()
        };
        assert_eq!(
            CpuContextA32::try_from(&bad_low),
            Err(CpuStateError::InvalidAbiPayload {
                reserved_bits: 0x1234,
            })
        );
        let bad_hi = ViberdenCpuContextA32 {
            reserved: 1_u64 << 40,
            ..ViberdenCpuContextA32::default()
        };
        assert_eq!(
            CpuContextA32::try_from(&bad_hi),
            Err(CpuStateError::InvalidAbiPayload {
                reserved_bits: u32::MAX,
            })
        );

        // State failure counter increments on bad set_context.
        assert!(core.set_context_raw(&bad_low).is_err());
        assert_eq!(core.state_op_failures(), 1);
        assert!(core.set_context_raw(&bad_low).is_err());
        assert_eq!(core.state_op_failures(), 2);

        // set_tpidruro + take_interrupt + clear_exclusive_state.
        core.set_tpidruro(0x55AA_1122).expect("set_tpidruro");
        assert_eq!(core.context().expect("ctx").tpidr_uro, 0x55AA_1122);
        core.interrupt_handle().request(InterruptMask::IRQ);
        assert_eq!(
            core.take_interrupt(InterruptMask::IRQ).expect("take"),
            InterruptMask::IRQ
        );

        let mut env = MiniA32Env {
            code: [0xE3A0_0001, 0xE3A0_0002, 0xEF00_0001, 0xEF00_0001],
            ticks: 0,
            clear_ex: 0,
        };
        core.clear_exclusive_state(&mut env).expect("clear_ex");
        assert_eq!(env.clear_ex, 1);

        // step() executes with ticks == 0 while run() returns TicksExhausted.
        let mut ctx = CpuContextA32::default();
        ctx.set_pc(0x1000);
        core.set_context(&ctx).expect("set_ctx");
        assert_eq!(core.run(&mut env), HaltReason::TicksExhausted);
        assert_eq!(core.step(&mut env), HaltReason::StepComplete);
        assert_eq!(core.context().expect("ctx").r[0], 1);

        // SMC: modify instruction at 0x1000; invalidating unrelated 0x2000 must NOT clear 0x1000.
        env.code[0] = 0xE3A0_0009; // MOV r0, #9
        core.invalidate_cache_range(GuestVAddr::new(0x2000), ByteLen::new(4))
            .expect("unrelated invalidate");
        core.set_context(&ctx).expect("reset pc");
        assert_eq!(core.step(&mut env), HaltReason::StepComplete);
        assert_eq!(core.context().expect("ctx").r[0], 1);

        // Invalidating [0x2000, 0x2000 + 4GiB) must NOT clear 0x1000 (kills addr32 == 0 -> != 0).
        core.invalidate_cache_range(GuestVAddr::new(0x2000), ByteLen::new(0x1_0000_0000))
            .expect("high 4GiB clamp");
        core.set_context(&ctx).expect("reset pc");
        assert_eq!(core.step(&mut env), HaltReason::StepComplete);
        assert_eq!(core.context().expect("ctx").r[0], 1);

        // Invalidating [0, 4) also must NOT clear 0x1000 (kills >= -> < and && -> ||).
        core.invalidate_cache_range(GuestVAddr::new(0), ByteLen::new(4))
            .expect("low invalidate");
        core.set_context(&ctx).expect("reset pc");
        assert_eq!(core.step(&mut env), HaltReason::StepComplete);
        assert_eq!(core.context().expect("ctx").r[0], 1);

        // Invalidating [0x1000, 0x1004) DOES recompile 0x1000.
        core.invalidate_cache_range(GuestVAddr::new(0x1000), ByteLen::new(0))
            .expect("zero len");
        core.invalidate_cache_range(GuestVAddr::new(0x1000), ByteLen::new(4))
            .expect("smc invalidate");
        core.set_context(&ctx).expect("reset pc");
        assert_eq!(core.step(&mut env), HaltReason::StepComplete);
        assert_eq!(core.context().expect("ctx").r[0], 9);

        // Invalidating full 4 GiB [0, 1<<32) clears cache and recompiles 0x1000.
        env.code[0] = 0xE3A0_0007; // MOV r0, #7
        core.invalidate_cache_range(GuestVAddr::new(0), ByteLen::new(0x1_0000_0000))
            .expect("full 4GiB");
        core.set_context(&ctx).expect("reset pc");
        assert_eq!(core.step(&mut env), HaltReason::StepComplete);
        assert_eq!(core.context().expect("ctx").r[0], 7);

        // Poisoned core fails all control ops and run().
        core.record_control_failure(InternalFaultKind::BackendError);
        assert_eq!(core.control_op_failures(), 1);
        assert_eq!(
            core.invalidate_cache_range(GuestVAddr::new(0x1000), ByteLen::new(4)),
            Err(CpuControlError::InvalidState)
        );
        assert_eq!(core.clear_cache(), Err(CpuControlError::InvalidState));
        assert_eq!(
            core.clear_exclusive_state(&mut env),
            Err(CpuControlError::InvalidState)
        );
        assert_eq!(
            core.run(&mut env),
            HaltReason::InternalFault(InternalFaultKind::BackendError)
        );

        // Drop closes wake_state handle.
        let wake_ref = Arc::clone(&core.wake_state);
        assert!(!wake_ref.raw_handle().is_null());
        drop(core);
        assert!(wake_ref.raw_handle().is_null());
    }

    #[test]
    fn a32_pc_alignment_helper_and_set_context_fail_closed() {
        // Pure helper coverage: ARM (T=0, bit 5 clear) requires 4-byte alignment;
        // Thumb (T=1, bit 5 set) requires 2-byte alignment, independent of other CPSR bits.
        for arm_cpsr in [0x0000_0010_u32, 0x4000_0010_u32, 0xF000_0010_u32] {
            assert!(is_a32_pc_aligned(0x0000_0000, arm_cpsr));
            assert!(is_a32_pc_aligned(0x0001_0004, arm_cpsr));
            assert!(is_a32_pc_aligned(0xFFFF_FFFC, arm_cpsr));
            assert!(!is_a32_pc_aligned(0x0001_0001, arm_cpsr));
            assert!(!is_a32_pc_aligned(0x0001_0002, arm_cpsr));
            assert!(!is_a32_pc_aligned(0x0001_0003, arm_cpsr));
        }
        for thumb_cpsr in [0x0000_0030_u32, 0x4000_0030_u32, 0xF000_0030_u32] {
            assert!(is_a32_pc_aligned(0x0000_0000, thumb_cpsr));
            assert!(is_a32_pc_aligned(0x0001_0002, thumb_cpsr));
            assert!(is_a32_pc_aligned(0xFFFF_FFFE, thumb_cpsr));
            assert!(!is_a32_pc_aligned(0x0001_0001, thumb_cpsr));
            assert!(!is_a32_pc_aligned(0x0001_0003, thumb_cpsr));
        }

        let reg = ImageRegistry::new();
        let image = reg
            .load_from_path(DynarmicImageKind::Base, base_library_path())
            .expect("load base library");
        let monitor = ExclusiveMonitor::new(image.clone(), 1).expect("monitor");
        let cfg = base_a32_config(&monitor);
        let mut core =
            DynarmicA32::<DummyA32Env>::new(image, &monitor, &cfg, CoreExecutionMode::Exact)
                .expect("create DynarmicA32");

        // Normative create state has aligned ARM PC = 0.
        let initial = core.context().expect("initial ctx");
        assert!(is_a32_pc_aligned(initial.pc(), initial.cpsr.raw()));

        // Valid ARM PC (4-byte aligned) succeeds.
        let mut arm_ctx = CpuContextA32::default();
        arm_ctx.r[0] = 0x1111_2222;
        arm_ctx.cpsr = Cpsr::from_raw(0x0000_0010);
        arm_ctx.set_pc(0x0001_0004);
        core.set_context(&arm_ctx).expect("aligned ARM pc");
        assert_eq!(core.context().expect("read ARM ctx"), arm_ctx);

        // Misaligned ARM PCs (+1, +2, +3) fail closed without mutating prior context.
        let mut expected_failures = 0_u64;
        for bad_arm_pc in [0x0001_0001_u32, 0x0001_0002, 0x0001_0003] {
            let mut bad = arm_ctx;
            bad.r[0] = 0xDEAD_BEEF;
            bad.set_pc(bad_arm_pc);
            assert_eq!(core.set_context(&bad), Err(CpuStateError::InvalidState));
            expected_failures = expected_failures.saturating_add(1);
            assert_eq!(core.state_op_failures(), expected_failures);
            assert_eq!(core.context().expect("ARM ctx preserved"), arm_ctx);
        }

        // Valid Thumb PC (2-byte aligned, not 4-byte aligned) succeeds.
        let mut thumb_ctx = CpuContextA32::default();
        thumb_ctx.r[1] = 0x3333_4444;
        thumb_ctx.cpsr = Cpsr::from_raw(0x0000_0030);
        thumb_ctx.set_pc(0x0001_0002);
        core.set_context(&thumb_ctx).expect("aligned Thumb pc");
        assert_eq!(core.context().expect("read Thumb ctx"), thumb_ctx);

        // Misaligned Thumb PCs (+1, +3) fail closed without mutating prior context.
        for bad_thumb_pc in [0x0001_0001_u32, 0x0001_0003] {
            let mut bad = thumb_ctx;
            bad.r[1] = 0xCAFE_BABE;
            bad.set_pc(bad_thumb_pc);
            assert_eq!(core.set_context(&bad), Err(CpuStateError::InvalidState));
            expected_failures = expected_failures.saturating_add(1);
            assert_eq!(core.state_op_failures(), expected_failures);
            assert_eq!(core.context().expect("Thumb ctx preserved"), thumb_ctx);
        }

        // Direct C ABI vtable.set_context also enforces ARM/Thumb PC alignment fail-closed.
        let handle = core.wake_state.raw_handle();
        let mut raw_bad_arm = ViberdenCpuContextA32::from(&arm_ctx);
        raw_bad_arm.r[15] = 0x0001_0002;
        // SAFETY: `handle` is live and `raw_bad_arm` is a valid initialized struct.
        let st_arm = unsafe {
            (core.vtable.set_context)(
                handle,
                size_of::<ViberdenCpuContextA32>(),
                &raw const raw_bad_arm,
            )
        };
        assert_eq!(st_arm, VIBERDEN_STATUS_INVALID_ARGUMENT);

        let mut raw_bad_thumb = ViberdenCpuContextA32::from(&thumb_ctx);
        raw_bad_thumb.r[15] = 0x0001_0001;
        // SAFETY: `handle` is live and `raw_bad_thumb` is a valid initialized struct.
        let st_thumb = unsafe {
            (core.vtable.set_context)(
                handle,
                size_of::<ViberdenCpuContextA32>(),
                &raw const raw_bad_thumb,
            )
        };
        assert_eq!(st_thumb, VIBERDEN_STATUS_INVALID_ARGUMENT);
        assert_eq!(core.context().expect("C ABI preserved"), thumb_ctx);
    }
}
