//! Layer 2 `unsafe` island for the VibeRden Dynarmic A64 C ABI v1 bridge.
//!
//! Isolates all raw FFI interactions with `dynarmic-base` / `dynarmic-fast` behind typed,
//! fail-closed Rust contracts from `viberden_types::cpu`.

pub mod abi;
pub mod convert;
pub mod library;
pub mod trampoline;
pub(crate) mod wake;

use std::cell::Cell;
use std::error::Error;
use std::ffi::c_void;
use std::fmt;
use std::marker::PhantomData;
use std::ptr;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use viberden_types::addr::{ByteLen, GuestVAddr};
use viberden_types::cpu::{
    CpuContext, CpuCore, CpuEnv, CpuInterruptController, CpuInterruptHandle, CpuStateError,
    HaltReason, InternalFaultKind, InterruptControlError, InterruptMask, InterruptWake,
};

pub use abi::{
    AbiValidationError, DynarmicBackendArch, DynarmicImageKind, FastmemFaultSiteMode,
    VIBERDEN_DYNARMIC_ABI_VERSION, ViberdenCpuConfig, ViberdenCpuContext, ViberdenDynarmicAbiInfo,
    ViberdenDynarmicCallbacks, ViberdenDynarmicHandle, ViberdenDynarmicVtable,
    ViberdenExclusiveMonitorHandle, ViberdenHaltInfo, ViberdenMemoryFaultOut, validate_abi_info,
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
pub use trampoline::build_callbacks;

use abi::VIBERDEN_STATUS_OK;
use library::ExclusiveMonitorInner;
use wake::DynarmicWakeState;

/// Error returned when creating a [`DynarmicA64`] core instance.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum DynarmicCoreError {
    /// Configuration or callback validation failed before calling into C++.
    Validation(AbiValidationError),
    /// `config.exclusive_monitor` did not match the supplied [`ExclusiveMonitor`].
    MonitorHandleMismatch,
    /// `viberden_dynarmic_create` returned a non-zero C ABI status code.
    CreateFailed {
        /// Non-zero C ABI status code.
        status: u32,
    },
    /// `viberden_dynarmic_create` returned `OK` with a null core handle.
    NullHandle,
}

impl fmt::Display for DynarmicCoreError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Validation(err) => write!(f, "Dynarmic core validation failed: {err}"),
            Self::MonitorHandleMismatch => {
                f.write_str("config.exclusive_monitor does not match supplied ExclusiveMonitor")
            }
            Self::CreateFailed { status } => {
                write!(f, "viberden_dynarmic_create failed (status={status})")
            }
            Self::NullHandle => f.write_str("viberden_dynarmic_create returned null handle"),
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

/// Dynarmic A64 CPU backend implementing [`CpuCore`] over C ABI v1.
///
/// Exclusively owns its [`CpuInterruptController`] (`[B2]`), guards cross-thread wakes via
/// `DynarmicWakeState`, retains `Arc<ExclusiveMonitorInner>` so the core handle is always
/// destroyed strictly before the shared [`ExclusiveMonitor`] (`[B1]`), and is intentionally
/// `Send + !Sync` so non-thread-safe handle queries such as `viberden_dynarmic_get_context` can
/// never be called concurrently across threads (`[B2]`).
pub struct DynarmicA64 {
    vtable: ViberdenDynarmicVtable,
    wake_state: Arc<DynarmicWakeState>,
    interrupt_controller: CpuInterruptController,
    _monitor: Arc<ExclusiveMonitorInner>,
    state_op_failures: AtomicU64,
    control_op_failures: AtomicU64,
    _not_sync: PhantomData<Cell<()>>,
}

const _: () = {
    const fn assert_send<T: Send>() {}
    assert_send::<DynarmicA64>();
};

impl DynarmicA64 {
    /// Creates a new [`DynarmicA64`] core bound to `image` and `monitor`.
    ///
    /// Callbacks dispatch through a per-call stack-local `&mut dyn CpuEnv` slot so any concrete
    /// `CpuEnv` implementation may be passed to [`CpuCore::run`] and [`CpuCore::step`] without
    /// type-confusion risk (`[B1]`).
    pub fn new(
        image: LoadedDynarmicImage,
        monitor: &ExclusiveMonitor,
        config: &ViberdenCpuConfig,
        supported_config_flags: u32,
    ) -> Result<Self, DynarmicCoreError> {
        if config.exclusive_monitor != monitor.raw_ptr() {
            return Err(DynarmicCoreError::MonitorHandleMismatch);
        }
        validate_cpu_config(
            config,
            image.abi_info(),
            monitor.processor_count(),
            supported_config_flags,
        )
        .map_err(DynarmicCoreError::Validation)?;

        let callbacks = build_callbacks();
        validate_callbacks(&callbacks).map_err(DynarmicCoreError::Validation)?;

        let vtable = *image.vtable();
        let mut raw_handle: *mut ViberdenDynarmicHandle = ptr::null_mut();
        // SAFETY: `config`, `callbacks`, and `raw_handle` are valid aligned pointers for the
        // duration of `viberden_dynarmic_create`.
        let status = unsafe { (vtable.create)(config, &raw const callbacks, &raw mut raw_handle) };
        if status != VIBERDEN_STATUS_OK {
            return Err(DynarmicCoreError::CreateFailed { status });
        }
        if raw_handle.is_null() {
            return Err(DynarmicCoreError::NullHandle);
        }

        let wake_state = DynarmicWakeState::new(raw_handle, vtable.halt_execution, vtable.destroy);
        let interrupt_controller =
            CpuInterruptController::new(Some(Arc::clone(&wake_state) as Arc<dyn InterruptWake>));

        Ok(Self {
            vtable,
            wake_state,
            interrupt_controller,
            _monitor: monitor.inner(),
            state_op_failures: AtomicU64::new(0),
            control_op_failures: AtomicU64::new(0),
            _not_sync: PhantomData,
        })
    }

    /// Returns the number of failed `context`/`set_context`/`set_tpidrro_el0` operations (`[B1]`).
    #[must_use]
    pub fn state_op_failures(&self) -> u64 {
        self.state_op_failures.load(Ordering::Relaxed)
    }

    /// Returns the number of failed cache/exclusive control calls (`invalidate_cache_range`,
    /// `clear_cache`, `clear_exclusive_state`) (`[D2]`).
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

    fn record_control_failure(&self) {
        self.control_op_failures.fetch_add(1, Ordering::Relaxed);
    }

    fn execute_loop<E: CpuEnv>(&mut self, env: &mut E, is_step: bool) -> HaltReason {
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

            // C3: invoke JIT `run` or `step` with a stack-local `&mut dyn CpuEnv` slot ([B1]).
            let mut halt_info = ViberdenHaltInfo::default();
            let mut env_ref: &mut dyn CpuEnv = env;
            let env_ptr = ptr::from_mut(&mut env_ref).cast::<c_void>();
            let status = if is_step {
                // SAFETY: `handle` is exclusively owned by `&mut self`, `env_ptr` points to the
                // stack-local `&mut dyn CpuEnv` slot for the duration of this call, and `halt_info`
                // is a valid out-pointer.
                unsafe { (self.vtable.step)(handle, env_ptr, &raw mut halt_info) }
            } else {
                // SAFETY: Same invariants as `step` above.
                unsafe { (self.vtable.run)(handle, env_ptr, &raw mut halt_info) }
            };
            if status != VIBERDEN_STATUS_OK {
                return HaltReason::InternalFault(InternalFaultKind::BackendError);
            }

            // C4: decode halt info; retry from C0 on spurious ExternalInterrupt.
            match RawHaltEvent::try_from(&halt_info) {
                Ok(RawHaltEvent::Resolved(reason)) => return reason,
                Ok(RawHaltEvent::ExternalInterrupt) => {
                    if let Some(active) = self.interrupt_controller.active() {
                        return HaltReason::Interrupt(active);
                    }
                }
                Err(_) => return HaltReason::InternalFault(InternalFaultKind::InvalidState),
            }
        }
    }
}

impl Drop for DynarmicA64 {
    fn drop(&mut self) {
        // Destroy the core handle (after draining all in-flight wake_core calls) strictly before
        // `self._monitor` drops afterward.
        self.wake_state.close_and_destroy();
    }
}

impl fmt::Debug for DynarmicA64 {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("DynarmicA64")
            .field("wake_state", &self.wake_state)
            .field("interrupt_controller", &self.interrupt_controller)
            .field("state_op_failures", &self.state_op_failures())
            .finish_non_exhaustive()
    }
}

impl CpuCore for DynarmicA64 {
    fn run(&mut self, env: &mut impl CpuEnv) -> HaltReason {
        self.execute_loop(env, false)
    }

    fn step(&mut self, env: &mut impl CpuEnv) -> HaltReason {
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

    fn invalidate_cache_range(&mut self, addr: GuestVAddr, len: ByteLen) {
        if len.is_zero() {
            return;
        }
        let clamped = len.get().min(u64::MAX.saturating_sub(addr.get()));
        if clamped == 0 {
            return;
        }
        let handle = self.wake_state.raw_handle();
        if handle.is_null() {
            return;
        }
        // SAFETY: `handle` is exclusively owned by `&mut self`.
        let status = unsafe { (self.vtable.invalidate_cache_range)(handle, addr.get(), clamped) };
        if status != VIBERDEN_STATUS_OK {
            self.record_control_failure();
        }
    }

    fn clear_cache(&mut self) {
        let handle = self.wake_state.raw_handle();
        if handle.is_null() {
            return;
        }
        // SAFETY: `handle` is exclusively owned by `&mut self`.
        let status = unsafe { (self.vtable.clear_cache)(handle) };
        if status != VIBERDEN_STATUS_OK {
            self.record_control_failure();
        }
    }

    fn clear_exclusive_state(&mut self) {
        let handle = self.wake_state.raw_handle();
        if handle.is_null() {
            return;
        }
        // SAFETY: `handle` is exclusively owned by `&mut self`.
        let status = unsafe { (self.vtable.clear_exclusive_state)(handle) };
        if status != VIBERDEN_STATUS_OK {
            self.record_control_failure();
        }
    }
}

#[cfg(test)]
mod tests {
    use std::collections::VecDeque;
    use std::ffi::c_char;
    use std::sync::Mutex;

    use viberden_types::cpu::{ActiveInterrupts, CpuMemoryFault, DataCacheOp, InstructionCacheOp};

    use super::*;
    use crate::abi::{
        CONFIG_FLAG_ENABLE_REGALLOC_BRANCH_GUARD, CONFIG_FLAG_HOOK_DATA_CACHE_OPS,
        CONFIG_FLAG_HOOK_ISB, CONFIG_FLAGS_ALL_KNOWN, DEFAULT_CODE_CACHE_SIZE,
        VIBERDEN_HALT_EXTERNAL_INTERRUPT, VIBERDEN_HALT_STEP_COMPLETE, VIBERDEN_HALT_SVC,
        VIBERDEN_STATUS_INTERNAL_ERROR, VIBERDEN_STATUS_INVALID_ARGUMENT,
    };

    struct MockBackendState {
        ctx: ViberdenCpuContext,
        callbacks: ViberdenDynarmicCallbacks,
        invoke_callbacks_on_exec: bool,
        last_callback_read64: u64,
        inject_get_ctx_status: u32,
        inject_get_ctx_reserved: u32,
        inject_set_ctx_status: u32,
        inject_set_tpidrro_status: u32,
        inject_clear_halt_status: u32,
        inject_halt_status: u32,
        inject_control_status: u32,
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
    }

    static NEXT_DROP_LOG: Mutex<Option<Arc<Mutex<Vec<&'static str>>>>> = Mutex::new(None);
    static LAST_CORE_PTR: Mutex<usize> = Mutex::new(0);

    unsafe extern "C" fn mock_abi_info(out: *mut ViberdenDynarmicAbiInfo) -> u32 {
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
                reserved: [0; 8],
            };
        }
        VIBERDEN_STATUS_OK
    }

    unsafe extern "C" fn mock_opt_bit(_: *const c_char) -> i32 {
        -1
    }

    unsafe extern "C" fn mock_monitor_create(
        _: u32,
        out: *mut *mut ViberdenExclusiveMonitorHandle,
    ) -> u32 {
        let log = NEXT_DROP_LOG
            .lock()
            .unwrap()
            .clone()
            .unwrap_or_else(|| Arc::new(Mutex::new(Vec::new())));
        let boxed = Box::new(MockMonitorState { drop_log: log });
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
        _: *const ViberdenCpuConfig,
        callbacks: *const ViberdenDynarmicCallbacks,
        out: *mut *mut ViberdenDynarmicHandle,
    ) -> u32 {
        let log = NEXT_DROP_LOG
            .lock()
            .unwrap()
            .clone()
            .unwrap_or_else(|| Arc::new(Mutex::new(Vec::new())));
        // SAFETY: `DynarmicA64::new` passes a valid `ViberdenDynarmicCallbacks` pointer.
        let saved_callbacks = unsafe { *callbacks };
        let boxed = Box::new(Mutex::new(MockBackendState {
            ctx: ViberdenCpuContext::default(),
            callbacks: saved_callbacks,
            invoke_callbacks_on_exec: false,
            last_callback_read64: 0,
            inject_get_ctx_status: VIBERDEN_STATUS_OK,
            inject_get_ctx_reserved: 0,
            inject_set_ctx_status: VIBERDEN_STATUS_OK,
            inject_set_tpidrro_status: VIBERDEN_STATUS_OK,
            inject_clear_halt_status: VIBERDEN_STATUS_OK,
            inject_halt_status: VIBERDEN_STATUS_OK,
            inject_control_status: VIBERDEN_STATUS_OK,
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
        *LAST_CORE_PTR.lock().unwrap() = raw as usize;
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

    unsafe extern "C" fn mock_core_run(
        handle: *mut ViberdenDynarmicHandle,
        call_user_data: *mut c_void,
        out_halt: *mut ViberdenHaltInfo,
    ) -> u32 {
        // SAFETY: `handle` points to a live `Mutex<MockBackendState>`.
        let state_mtx = unsafe { &*handle.cast::<Mutex<MockBackendState>>() };
        let (invoke, cb, status, info) = {
            let mut st = state_mtx.lock().unwrap();
            st.run_calls = st.run_calls.saturating_add(1);
            let (status, info) = st.scripted_halts.pop_front().unwrap_or((
                VIBERDEN_STATUS_OK,
                ViberdenHaltInfo {
                    kind: crate::abi::VIBERDEN_HALT_TICKS_EXHAUSTED,
                    ..ViberdenHaltInfo::default()
                },
            ));
            (st.invoke_callbacks_on_exec, st.callbacks, status, info)
        };
        if invoke {
            let mut val = 0_u64;
            let mut fault = ViberdenMemoryFaultOut::default();
            // SAFETY: `call_user_data` is the active `&mut dyn CpuEnv` stack slot.
            let _ = unsafe {
                (cb.memory_read_64.unwrap())(call_user_data, 0x100, &raw mut val, &raw mut fault)
            };
            // SAFETY: `call_user_data` is the active `&mut dyn CpuEnv` stack slot.
            let _ = unsafe { (cb.add_ticks.unwrap())(call_user_data, 5) };
            state_mtx.lock().unwrap().last_callback_read64 = val;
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
        let (invoke, cb, status, info) = {
            let mut st = state_mtx.lock().unwrap();
            st.step_calls = st.step_calls.saturating_add(1);
            let (status, info) = st.scripted_halts.pop_front().unwrap_or((
                VIBERDEN_STATUS_OK,
                ViberdenHaltInfo {
                    kind: VIBERDEN_HALT_STEP_COMPLETE,
                    ..ViberdenHaltInfo::default()
                },
            ));
            (st.invoke_callbacks_on_exec, st.callbacks, status, info)
        };
        if invoke {
            let mut val = 0_u64;
            let mut fault = ViberdenMemoryFaultOut::default();
            // SAFETY: `call_user_data` is the active `&mut dyn CpuEnv` stack slot.
            let _ = unsafe {
                (cb.memory_read_64.unwrap())(call_user_data, 0x200, &raw mut val, &raw mut fault)
            };
            // SAFETY: `call_user_data` is the active `&mut dyn CpuEnv` stack slot.
            let _ = unsafe { (cb.add_ticks.unwrap())(call_user_data, 1) };
            state_mtx.lock().unwrap().last_callback_read64 = val;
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
        st.inject_control_status
    }

    unsafe extern "C" fn mock_core_clear_cache(handle: *mut ViberdenDynarmicHandle) -> u32 {
        // SAFETY: `handle` points to a live `Mutex<MockBackendState>`.
        let state_mtx = unsafe { &*handle.cast::<Mutex<MockBackendState>>() };
        let mut st = state_mtx.lock().unwrap();
        st.clear_cache_calls = st.clear_cache_calls.saturating_add(1);
        st.inject_control_status
    }

    unsafe extern "C" fn mock_core_clear_exclusive(handle: *mut ViberdenDynarmicHandle) -> u32 {
        // SAFETY: `handle` points to a live `Mutex<MockBackendState>`.
        let state_mtx = unsafe { &*handle.cast::<Mutex<MockBackendState>>() };
        let mut st = state_mtx.lock().unwrap();
        st.clear_exclusive_calls = st.clear_exclusive_calls.saturating_add(1);
        st.inject_control_status
    }

    fn mock_vtable() -> ViberdenDynarmicVtable {
        ViberdenDynarmicVtable {
            abi_info: mock_abi_info,
            opt_bit_by_name: mock_opt_bit,
            monitor_create: mock_monitor_create,
            monitor_destroy: mock_monitor_destroy,
            monitor_clear: mock_monitor_clear,
            monitor_clear_processor: mock_monitor_clear_proc,
            create: mock_core_create,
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
        }
    }

    struct DummyEnv {
        ticks_left: u64,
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
        fn clear_exclusive(&mut self) {}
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
            19_200_000
        }
    }

    fn make_image_and_monitor(
        drop_log: Arc<Mutex<Vec<&'static str>>>,
    ) -> (LoadedDynarmicImage, ExclusiveMonitor, ViberdenCpuConfig) {
        *NEXT_DROP_LOG.lock().unwrap() = Some(drop_log);
        let reg = ImageRegistry::new();
        let img = reg
            .get_or_register(DynarmicImageKind::Base, |_| Ok(mock_vtable()))
            .unwrap();
        let mon = ExclusiveMonitor::new(img, 4).unwrap();
        let cfg = ViberdenCpuConfig {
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
        };
        (img, mon, cfg)
    }

    fn backend_state(core: &DynarmicA64) -> &Mutex<MockBackendState> {
        let raw = core.wake_state.raw_handle();
        // SAFETY: `core` owns a live `Box<Mutex<MockBackendState>>` created by `mock_core_create`.
        unsafe { &*raw.cast::<Mutex<MockBackendState>>() }
    }

    #[test]
    fn core_creation_errors_and_drop_order_core_before_monitor() {
        let log = Arc::new(Mutex::new(Vec::new()));
        let (img, mon, cfg) = make_image_and_monitor(Arc::clone(&log));

        // Monitor handle mismatch rejected.
        let mut bad_mon_cfg = cfg;
        bad_mon_cfg.exclusive_monitor = ptr::null_mut();
        assert_eq!(
            DynarmicA64::new(img, &mon, &bad_mon_cfg, CONFIG_FLAGS_ALL_KNOWN).unwrap_err(),
            DynarmicCoreError::MonitorHandleMismatch
        );

        // Config validation error propagated.
        let mut bad_cfg = cfg;
        bad_cfg.cntfrq_el0 = 0;
        assert!(matches!(
            DynarmicA64::new(img, &mon, &bad_cfg, CONFIG_FLAGS_ALL_KNOWN),
            Err(DynarmicCoreError::Validation(_))
        ));

        // Create failure & null handle propagated.
        let img_fail = ImageRegistry::new()
            .get_or_register(DynarmicImageKind::Base, |_| {
                let mut vt = mock_vtable();
                vt.create = mock_core_create_fail;
                Ok(vt)
            })
            .unwrap();
        assert_eq!(
            DynarmicA64::new(img_fail, &mon, &cfg, CONFIG_FLAGS_ALL_KNOWN).unwrap_err(),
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
        assert_eq!(
            DynarmicA64::new(img_null, &mon, &cfg, CONFIG_FLAGS_ALL_KNOWN).unwrap_err(),
            DynarmicCoreError::NullHandle
        );

        // Drop monitor BEFORE core: core must still destroy strictly before monitor ([B1]).
        let core = DynarmicA64::new(img, &mon, &cfg, CONFIG_FLAGS_ALL_KNOWN).unwrap();
        assert!(format!("{core:?}").contains("DynarmicA64"));
        drop(mon);
        assert!(log.lock().unwrap().is_empty());
        drop(core);
        assert_eq!(*log.lock().unwrap(), vec!["core", "monitor"]);
    }

    #[test]
    fn b1_state_accessors_propagate_errors_and_preserve_last_valid_state() {
        let log = Arc::new(Mutex::new(Vec::new()));
        let (img, mon, cfg) = make_image_and_monitor(log);
        let mut core = DynarmicA64::new(img, &mon, &cfg, CONFIG_FLAGS_ALL_KNOWN).unwrap();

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
        let log = Arc::new(Mutex::new(Vec::new()));
        let (img, mon, cfg) = make_image_and_monitor(log);
        let mut core = DynarmicA64::new(img, &mon, &cfg, CONFIG_FLAGS_ALL_KNOWN).unwrap();
        let handle = core.interrupt_handle();

        // C0: run() with ticks_remaining() == 0 returns TicksExhausted without entering JIT.
        let mut zero_env = DummyEnv { ticks_left: 0 };
        assert_eq!(core.run(&mut zero_env), HaltReason::TicksExhausted);
        assert_eq!(backend_state(&core).lock().unwrap().clear_halt_calls, 0);
        assert_eq!(backend_state(&core).lock().unwrap().run_calls, 0);

        // step() with ticks_remaining() == 0 STILL enters JIT and returns StepComplete.
        assert_eq!(core.step(&mut zero_env), HaltReason::StepComplete);
        assert_eq!(backend_state(&core).lock().unwrap().step_calls, 1);

        // C0: pending interrupt returns Interrupt without entering JIT; take_interrupt consumes edge only.
        handle.request(InterruptMask::IRQ);
        let mut env = DummyEnv { ticks_left: 100 };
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
    fn backend_errors_and_invalid_halt_info_return_internal_fault() {
        let log = Arc::new(Mutex::new(Vec::new()));
        let (img, mon, cfg) = make_image_and_monitor(log);
        let mut core = DynarmicA64::new(img, &mon, &cfg, CONFIG_FLAGS_ALL_KNOWN).unwrap();
        let mut env = DummyEnv { ticks_left: 100 };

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
    fn cache_and_exclusive_control_methods_saturate_and_delegate() {
        let log = Arc::new(Mutex::new(Vec::new()));
        let (img, mon, cfg) = make_image_and_monitor(log);
        let mut core = DynarmicA64::new(img, &mon, &cfg, CONFIG_FLAGS_ALL_KNOWN).unwrap();

        // Zero-length range is a no-op.
        core.invalidate_cache_range(GuestVAddr::new(0x1000), ByteLen::ZERO);
        // Normal range delegates.
        core.invalidate_cache_range(GuestVAddr::new(0x2000), ByteLen::new(0x100));
        // Overflowing range saturates at u64::MAX without wrapping.
        core.invalidate_cache_range(GuestVAddr::new(u64::MAX - 16), ByteLen::new(64));
        // Range starting at u64::MAX clamps to 0 and is a no-op.
        core.invalidate_cache_range(GuestVAddr::new(u64::MAX), ByteLen::new(8));

        core.clear_cache();
        core.clear_exclusive_state();

        let st = backend_state(&core).lock().unwrap();
        assert_eq!(
            st.invalidated_ranges,
            vec![(0x2000, 0x100), (u64::MAX - 16, 16)]
        );
        assert_eq!(st.clear_cache_calls, 1);
        assert_eq!(st.clear_exclusive_calls, 1);
        drop(st);
        assert_eq!(core.control_op_failures(), 0);
        assert_eq!(core.wake_failures(), 0);

        // [D2] Non-OK status from control ops and wake increments failure counters.
        backend_state(&core).lock().unwrap().inject_control_status = VIBERDEN_STATUS_INTERNAL_ERROR;
        core.invalidate_cache_range(GuestVAddr::new(0x1000), ByteLen::new(0x40));
        assert_eq!(core.control_op_failures(), 1);
        core.clear_cache();
        assert_eq!(core.control_op_failures(), 2);
        core.clear_exclusive_state();
        assert_eq!(core.control_op_failures(), 3);

        backend_state(&core).lock().unwrap().inject_halt_status = VIBERDEN_STATUS_INTERNAL_ERROR;
        core.interrupt_handle().request(InterruptMask::IRQ);
        assert_eq!(core.wake_failures(), 1);
    }

    struct EnvA {
        ticks_added: u64,
    }
    impl CpuEnv for EnvA {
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
            Ok(0xAAAA_BBBB_CCCC_DDDD)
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
            self.ticks_added = self.ticks_added.saturating_add(ticks);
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

    // Non-'static borrowed environment type to verify lifetime safety through `&mut dyn CpuEnv`.
    struct EnvB<'a> {
        sink: &'a mut u64,
        magic: u64,
    }
    impl CpuEnv for EnvB<'_> {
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
            Ok(self.magic)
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
            *self.sink = self.sink.saturating_add(ticks);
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
    fn b1_same_core_runs_and_steps_with_two_distinct_cpu_env_types() {
        let log = Arc::new(Mutex::new(Vec::new()));
        let (img, mon, cfg) = make_image_and_monitor(log);
        let mut core = DynarmicA64::new(img, &mon, &cfg, CONFIG_FLAGS_ALL_KNOWN).unwrap();
        backend_state(&core)
            .lock()
            .unwrap()
            .invoke_callbacks_on_exec = true;

        let mut env_a = EnvA { ticks_added: 0 };
        assert_eq!(core.run(&mut env_a), HaltReason::TicksExhausted);
        assert_eq!(env_a.ticks_added, 5);
        assert_eq!(
            backend_state(&core).lock().unwrap().last_callback_read64,
            0xAAAA_BBBB_CCCC_DDDD
        );

        let mut borrowed_ticks = 0_u64;
        {
            let mut env_b = EnvB {
                sink: &mut borrowed_ticks,
                magic: 0x1122_3344_5566_7788,
            };
            assert_eq!(core.step(&mut env_b), HaltReason::StepComplete);
        }
        assert_eq!(borrowed_ticks, 1);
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
            DynarmicCoreError::CreateFailed { status: 4 },
            DynarmicCoreError::NullHandle,
        ];
        for err in others {
            assert!(err.source().is_none());
            assert_ne!(err.to_string(), "");
        }
    }
}
