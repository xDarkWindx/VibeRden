//! Unified AArch64 CPU core trait (`CpuCore`) and fallible state-access error (`CpuStateError`).
//!
//! Pure Layer 1 contract shared by `viberden-cpu-interp` (`InterpA64`) and
//! `viberden-cpu-dynarmic` (`DynarmicA64`), statically dispatched via generics or a closed enum
//! (`docs/architecture.md` §6.1).

use std::error::Error;
use std::fmt;

use crate::addr::{ByteLen, GuestVAddr};
use crate::cpu::context::CpuContext;
use crate::cpu::env::CpuEnv;
use crate::cpu::halt::{HaltReason, InterruptMask};
use crate::cpu::interrupt::{CpuInterruptHandle, InterruptControlError};

/// Failure returned by fallible architectural-state accessors on [`CpuCore`].
///
/// Backends must never fall back to [`CpuContext::default()`] on ABI or state failure: returning
/// `Err(CpuStateError::...)` ensures the scheduler, save-state coordinator, and differential
/// oracle abort before publishing or persisting corrupted registers.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum CpuStateError {
    /// Backend returned a non-zero reserved/padding field or invalid ABI payload.
    InvalidAbiPayload {
        /// Non-zero reserved bits observed in the ABI payload.
        reserved_bits: u32,
    },
    /// Backend or FFI layer returned an explicit non-zero error status code.
    BackendFailure {
        /// Backend-specific non-zero error code.
        code: i32,
    },
    /// Core is in an invalid lifecycle or reentrancy state (for example, destroyed or running).
    InvalidState,
}

impl fmt::Display for CpuStateError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidAbiPayload { reserved_bits } => {
                write!(
                    f,
                    "invalid CPU ABI payload (reserved_bits=0x{reserved_bits:08x})"
                )
            }
            Self::BackendFailure { code } => {
                write!(f, "CPU backend state failure (code={code})")
            }
            Self::InvalidState => f.write_str("CPU core is in an invalid state"),
        }
    }
}

impl Error for CpuStateError {}

/// Unified execution and state-control contract implemented by every AArch64 CPU backend.
///
/// Because [`Self::run`] and [`Self::step`] take `&mut impl CpuEnv`, `CpuCore` is intentionally
/// **not** dyn-compatible, preventing dynamic dispatch (`dyn CpuCore`) on the hot execution path.
/// Higher layers select between `InterpA64` and `DynarmicA64` via generics or a closed enum.
pub trait CpuCore {
    /// Runs guest instructions until the tick budget expires, an asynchronous interrupt is
    /// observed, or a synchronous trap occurs.
    ///
    /// Required semantics:
    /// - On entry, checks pending interrupts (`HaltReason::Interrupt`) and then checks
    ///   `env.ticks_remaining() == 0` (`HaltReason::TicksExhausted` without executing an
    ///   instruction).
    /// - Executes the `SeqCst` external-halt synchronization protocol (`C0 -> C1 -> C2 -> C3`) and
    ///   retries from `C0` on spurious external halts when `pending == NONE`.
    /// - Speculative `CpuEnv::read_code` faults during JIT block translation must never anticipate
    ///   `HaltReason::MemoryFault(Execute)` before architectural flow reaches that `PC`.
    /// - Under `BlockLinking` with cycle counting, observable `PAUSE`/`STOP` latency is bounded by
    ///   `<= max(remaining_ticks_in_budget, current_block_instructions)` (and 1 instruction in
    ///   `step()` or `verify-base` without `BlockLinking`). Differential comparison against
    ///   `InterpA64` happens at `step()`, block boundaries, or explicit halts — never mid-block
    ///   when `budget < block_len`.
    /// - Synchronous halts take precedence over concurrent pending interrupts while leaving the
    ///   interrupt bit pending for the next boundary.
    fn run(&mut self, env: &mut impl CpuEnv) -> HaltReason;

    /// Executes exactly one architectural instruction.
    ///
    /// Required semantics:
    /// - Runs the same `SeqCst` pending-interrupt check before retiring an instruction; if an
    ///   interrupt is already pending, returns `HaltReason::Interrupt` without retiring.
    /// - Retries on spurious external halt when no instruction retired and `pending == NONE`.
    /// - If an instruction retired concurrently with an external halt, returns
    ///   `HaltReason::StepComplete` and leaves the interrupt bit pending.
    /// - With LSE enabled, an internal retry of an atomic instruction (`CAS`/`LDADD`) when
    ///   `CpuEnv::write_exclusive_*` returns `Ok(false)` at the same `PC` is **not** a completed
    ///   step: one `step()` must retire exactly one architectural instruction with one observable
    ///   update, distinct from `B .` which retires one instruction with unchanged `PC` and returns
    ///   `HaltReason::StepComplete` immediately.
    fn step(&mut self, env: &mut impl CpuEnv) -> HaltReason;

    /// Reads a complete architectural EL0 register snapshot by value.
    ///
    /// Must return `Err(CpuStateError::...)` on ABI or state failure and never fall back to
    /// [`CpuContext::default()`].
    fn context(&self) -> Result<CpuContext, CpuStateError>;

    /// Replaces the architectural EL0 register state from `ctx`.
    ///
    /// On error, the last valid architectural state must remain intact (no partial writes).
    /// Does not consume pending interrupts or clear exclusive reservations.
    fn set_context(&mut self, ctx: &CpuContext) -> Result<(), CpuStateError>;

    /// Fast path to update `TPIDRRO_EL0` (thread-local storage pointer) coherently with
    /// [`Self::context`].
    ///
    /// On error, the previous valid `TPIDRRO_EL0` value must remain intact.
    fn set_tpidrro_el0(&mut self, val: u64) -> Result<(), CpuStateError>;

    /// Returns a cheap cloneable producer handle (`Arc::clone`) for cross-thread interrupt
    /// requests and `SessionCoordinator::resume` (`clear_pause`).
    fn interrupt_handle(&self) -> CpuInterruptHandle;

    /// Atomically consumes edge-triggered interrupt doorbells (`IRQ`, `BREAK_LOOP`) strictly
    /// *before* draining the backing persistent work source (*consume-before-drain*).
    ///
    /// Fails closed with [`InterruptControlError::NotEdgeTriggered`] without mutating `pending`
    /// if `mask` contains `PAUSE` or `STOP`.
    fn take_interrupt(
        &mut self,
        mask: InterruptMask,
    ) -> Result<InterruptMask, InterruptControlError>;

    /// Invalidates cached translations covering `[addr, addr + len)`.
    ///
    /// A zero `len` is a no-op; if `addr + len` exceeds `u64::MAX`, the range saturates at the end
    /// of the 64-bit address space to avoid wrap-around in JIT backends. Valid no-op in pure
    /// interpreters.
    fn invalidate_cache_range(&mut self, addr: GuestVAddr, len: ByteLen);

    /// Invalidates all cached translations. Valid no-op in pure interpreters.
    fn clear_cache(&mut self);

    /// Disarms the core's LL/SC exclusive reservation (`LDXR`/`STXR`).
    ///
    /// Mandatory on `KThread` context switch, exception/SVC return, and save-state restore
    /// (`docs/architecture.md` §9.2).
    fn clear_exclusive_state(&mut self);
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cpu::env::{DataCacheOp, InstructionCacheOp};
    use crate::cpu::halt::CpuMemoryFault;
    use crate::cpu::interrupt::CpuInterruptController;

    struct MockEnv {
        ticks_left: u64,
        ticks_added: u64,
        cntpct: u64,
        cntfrq: u32,
        exclusive_armed: bool,
        clear_exclusive_calls: u32,
        dc_ops: Vec<(DataCacheOp, GuestVAddr)>,
        ic_ops: Vec<(InstructionCacheOp, GuestVAddr)>,
        ram: [u8; 64],
    }

    impl MockEnv {
        fn new(ticks_left: u64) -> Self {
            Self {
                ticks_left,
                ticks_added: 0,
                cntpct: 100,
                cntfrq: 19_200_000,
                exclusive_armed: false,
                clear_exclusive_calls: 0,
                dc_ops: Vec::new(),
                ic_ops: Vec::new(),
                ram: [0; 64],
            }
        }
    }

    impl CpuEnv for MockEnv {
        fn read_code(&mut self, _addr: GuestVAddr) -> Result<u32, CpuMemoryFault> {
            Ok(0xD503_201F)
        }
        fn read_u8(&mut self, addr: GuestVAddr) -> Result<u8, CpuMemoryFault> {
            Ok(self.ram[usize::try_from(addr.get()).unwrap()])
        }
        fn read_u16(&mut self, _addr: GuestVAddr) -> Result<u16, CpuMemoryFault> {
            Ok(0x1234)
        }
        fn read_u32(&mut self, _addr: GuestVAddr) -> Result<u32, CpuMemoryFault> {
            Ok(0x1234_5678)
        }
        fn read_u64(&mut self, _addr: GuestVAddr) -> Result<u64, CpuMemoryFault> {
            Ok(0x1122_3344_5566_7788)
        }
        fn read_u128(&mut self, _addr: GuestVAddr) -> Result<u128, CpuMemoryFault> {
            Ok(0x0102_0304_0506_0708_090A_0B0C_0D0E_0F10)
        }
        fn write_u8(&mut self, addr: GuestVAddr, value: u8) -> Result<(), CpuMemoryFault> {
            self.ram[usize::try_from(addr.get()).unwrap()] = value;
            Ok(())
        }
        fn write_u16(&mut self, _addr: GuestVAddr, _value: u16) -> Result<(), CpuMemoryFault> {
            Ok(())
        }
        fn write_u32(&mut self, _addr: GuestVAddr, _value: u32) -> Result<(), CpuMemoryFault> {
            Ok(())
        }
        fn write_u64(&mut self, _addr: GuestVAddr, _value: u64) -> Result<(), CpuMemoryFault> {
            Ok(())
        }
        fn write_u128(&mut self, _addr: GuestVAddr, _value: u128) -> Result<(), CpuMemoryFault> {
            Ok(())
        }
        fn read_exclusive_u8(&mut self, addr: GuestVAddr) -> Result<u8, CpuMemoryFault> {
            self.exclusive_armed = true;
            self.read_u8(addr)
        }
        fn read_exclusive_u16(&mut self, addr: GuestVAddr) -> Result<u16, CpuMemoryFault> {
            self.exclusive_armed = true;
            self.read_u16(addr)
        }
        fn read_exclusive_u32(&mut self, addr: GuestVAddr) -> Result<u32, CpuMemoryFault> {
            self.exclusive_armed = true;
            self.read_u32(addr)
        }
        fn read_exclusive_u64(&mut self, addr: GuestVAddr) -> Result<u64, CpuMemoryFault> {
            self.exclusive_armed = true;
            self.read_u64(addr)
        }
        fn read_exclusive_u128(&mut self, addr: GuestVAddr) -> Result<u128, CpuMemoryFault> {
            self.exclusive_armed = true;
            self.read_u128(addr)
        }
        fn write_exclusive_u8(
            &mut self,
            addr: GuestVAddr,
            value: u8,
            expected: u8,
        ) -> Result<bool, CpuMemoryFault> {
            let idx = usize::try_from(addr.get()).unwrap();
            if !self.exclusive_armed || self.ram[idx] != expected {
                return Ok(false);
            }
            self.ram[idx] = value;
            self.exclusive_armed = false;
            Ok(true)
        }
        fn write_exclusive_u16(
            &mut self,
            _addr: GuestVAddr,
            _value: u16,
            _expected: u16,
        ) -> Result<bool, CpuMemoryFault> {
            Ok(false)
        }
        fn write_exclusive_u32(
            &mut self,
            _addr: GuestVAddr,
            _value: u32,
            _expected: u32,
        ) -> Result<bool, CpuMemoryFault> {
            Ok(false)
        }
        fn write_exclusive_u64(
            &mut self,
            _addr: GuestVAddr,
            _value: u64,
            _expected: u64,
        ) -> Result<bool, CpuMemoryFault> {
            Ok(false)
        }
        fn write_exclusive_u128(
            &mut self,
            _addr: GuestVAddr,
            _value: u128,
            _expected: u128,
        ) -> Result<bool, CpuMemoryFault> {
            Ok(false)
        }
        fn clear_exclusive(&mut self) {
            self.exclusive_armed = false;
            self.clear_exclusive_calls = self.clear_exclusive_calls.saturating_add(1);
        }
        fn data_cache_op(
            &mut self,
            op: DataCacheOp,
            addr: GuestVAddr,
        ) -> Result<(), CpuMemoryFault> {
            self.dc_ops.push((op, addr));
            Ok(())
        }
        fn instruction_cache_op(&mut self, op: InstructionCacheOp, addr: GuestVAddr) {
            self.ic_ops.push((op, addr));
        }
        fn add_ticks(&mut self, ticks: u64) {
            self.ticks_added = self.ticks_added.saturating_add(ticks);
            self.ticks_left = self.ticks_left.saturating_sub(ticks);
        }
        fn ticks_remaining(&self) -> u64 {
            self.ticks_left
        }
        fn cntpct_el0(&self) -> u64 {
            self.cntpct
        }
        fn cntfrq_el0(&self) -> u32 {
            self.cntfrq
        }
    }

    struct MockCore {
        ctx: CpuContext,
        interrupts: CpuInterruptController,
        inject_state_error: Option<CpuStateError>,
        invalidated_ranges: Vec<(GuestVAddr, ByteLen)>,
        clear_cache_calls: u32,
        clear_exclusive_calls: u32,
    }

    impl MockCore {
        fn new() -> Self {
            Self {
                ctx: CpuContext::default(),
                interrupts: CpuInterruptController::new(None),
                inject_state_error: None,
                invalidated_ranges: Vec::new(),
                clear_cache_calls: 0,
                clear_exclusive_calls: 0,
            }
        }
    }

    impl CpuCore for MockCore {
        fn run(&mut self, env: &mut impl CpuEnv) -> HaltReason {
            if let Some(active) = self.interrupts.active() {
                return HaltReason::Interrupt(active);
            }
            if env.ticks_remaining() == 0 {
                return HaltReason::TicksExhausted;
            }
            let budget = env.ticks_remaining();
            env.add_ticks(budget);
            HaltReason::TicksExhausted
        }

        fn step(&mut self, env: &mut impl CpuEnv) -> HaltReason {
            if let Some(active) = self.interrupts.active() {
                return HaltReason::Interrupt(active);
            }
            let _ = env.read_code(self.ctx.pc);
            env.add_ticks(1);
            HaltReason::StepComplete
        }

        fn context(&self) -> Result<CpuContext, CpuStateError> {
            if let Some(err) = self.inject_state_error {
                return Err(err);
            }
            Ok(self.ctx.clone())
        }

        fn set_context(&mut self, ctx: &CpuContext) -> Result<(), CpuStateError> {
            if let Some(err) = self.inject_state_error {
                return Err(err);
            }
            self.ctx = ctx.clone();
            Ok(())
        }

        fn set_tpidrro_el0(&mut self, val: u64) -> Result<(), CpuStateError> {
            if let Some(err) = self.inject_state_error {
                return Err(err);
            }
            self.ctx.tpidrro_el0 = val;
            Ok(())
        }

        fn interrupt_handle(&self) -> CpuInterruptHandle {
            self.interrupts.handle()
        }

        fn take_interrupt(
            &mut self,
            mask: InterruptMask,
        ) -> Result<InterruptMask, InterruptControlError> {
            self.interrupts.take(mask)
        }

        fn invalidate_cache_range(&mut self, addr: GuestVAddr, len: ByteLen) {
            self.invalidated_ranges.push((addr, len));
        }

        fn clear_cache(&mut self) {
            self.clear_cache_calls = self.clear_cache_calls.saturating_add(1);
        }

        fn clear_exclusive_state(&mut self) {
            self.clear_exclusive_calls = self.clear_exclusive_calls.saturating_add(1);
        }
    }

    #[test]
    fn cpu_state_error_display_and_error_trait() {
        let cases = [
            (
                CpuStateError::InvalidAbiPayload {
                    reserved_bits: 0xDEAD_BEEF,
                },
                "invalid CPU ABI payload (reserved_bits=0xdeadbeef)",
            ),
            (
                CpuStateError::BackendFailure { code: -7 },
                "CPU backend state failure (code=-7)",
            ),
            (
                CpuStateError::InvalidState,
                "CPU core is in an invalid state",
            ),
        ];

        for (err, expected) in cases {
            assert_eq!(err.to_string(), expected);
            let dyn_err: &dyn Error = &err;
            assert!(dyn_err.source().is_none());
        }
    }

    #[test]
    fn mock_core_exercises_full_contract_and_preserves_state_on_error() {
        let mut core = MockCore::new();
        let mut env = MockEnv::new(10);

        // Set and read back valid context + TLS.
        let mut ctx = CpuContext {
            pc: GuestVAddr::new(0x0000_0000_0000_1000),
            ..CpuContext::default()
        };
        assert!(ctx.set_gpr(0, 0xCAFE));
        core.set_context(&ctx).unwrap();
        core.set_tpidrro_el0(0xBEEF_0000).unwrap();

        let snap = core.context().unwrap();
        assert_eq!(snap.pc, GuestVAddr::new(0x0000_0000_0000_1000));
        assert_eq!(snap.gpr(0), Some(0xCAFE));
        assert_eq!(snap.tpidrro_el0, 0xBEEF_0000);

        // Inject state errors: no fallback to default, last valid state preserved.
        core.inject_state_error = Some(CpuStateError::InvalidAbiPayload { reserved_bits: 1 });
        assert_eq!(
            core.context(),
            Err(CpuStateError::InvalidAbiPayload { reserved_bits: 1 })
        );
        assert_eq!(
            core.set_context(&CpuContext::default()),
            Err(CpuStateError::InvalidAbiPayload { reserved_bits: 1 })
        );
        assert_eq!(
            core.set_tpidrro_el0(0),
            Err(CpuStateError::InvalidAbiPayload { reserved_bits: 1 })
        );
        core.inject_state_error = None;
        assert_eq!(core.context().unwrap(), snap);

        // Step & run with interrupts and ticks.
        assert_eq!(core.step(&mut env), HaltReason::StepComplete);
        assert_eq!(env.ticks_remaining(), 9);
        assert_eq!(core.run(&mut env), HaltReason::TicksExhausted);
        assert_eq!(env.ticks_remaining(), 0);
        assert_eq!(env.ticks_added, 10);

        let handle = core.interrupt_handle();
        handle.request(InterruptMask::IRQ);
        assert_eq!(
            core.run(&mut env),
            HaltReason::Interrupt(
                crate::cpu::halt::ActiveInterrupts::new(InterruptMask::IRQ).unwrap()
            )
        );
        assert_eq!(
            core.take_interrupt(InterruptMask::IRQ),
            Ok(InterruptMask::IRQ)
        );
        assert_eq!(
            core.take_interrupt(InterruptMask::STOP),
            Err(InterruptControlError::NotEdgeTriggered {
                invalid_bits: InterruptMask::STOP,
            })
        );

        // Cache invalidation & exclusive state management.
        core.invalidate_cache_range(GuestVAddr::new(0x2000), ByteLen::new(0x100));
        core.clear_cache();
        core.clear_exclusive_state();
        assert_eq!(
            core.invalidated_ranges,
            vec![(GuestVAddr::new(0x2000), ByteLen::new(0x100))]
        );
        assert_eq!(core.clear_cache_calls, 1);
        assert_eq!(core.clear_exclusive_calls, 1);

        // Exclusive load / rejected store (0 mutation) / clear_exclusive.
        let addr = GuestVAddr::new(0);
        env.write_u8(addr, 0x11).unwrap();
        assert_eq!(env.read_exclusive_u8(addr), Ok(0x11));
        assert!(env.exclusive_armed);
        // Mismatched expected rejects without mutating RAM.
        assert_eq!(env.write_exclusive_u8(addr, 0x22, 0x99), Ok(false));
        assert_eq!(env.read_u8(addr), Ok(0x11));
        // Clearing exclusive disarms reservation so subsequent store fails without mutation.
        env.clear_exclusive();
        assert!(!env.exclusive_armed);
        assert_eq!(env.write_exclusive_u8(addr, 0x22, 0x11), Ok(false));
        assert_eq!(env.read_u8(addr), Ok(0x11));
        // Re-arm and commit once.
        assert_eq!(env.read_exclusive_u8(addr), Ok(0x11));
        assert_eq!(env.write_exclusive_u8(addr, 0x22, 0x11), Ok(true));
        assert_eq!(env.read_u8(addr), Ok(0x22));
    }
}
