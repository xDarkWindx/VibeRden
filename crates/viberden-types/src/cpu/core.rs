//! Unified AArch64 CPU core trait (`CpuCore`), fallible state-access error (`CpuStateError`),
//! and fallible control error (`CpuControlError`).
//!
//! Pure Layer 1 contract shared by `viberden-cpu-interp` (`InterpA64`) and
//! `viberden-cpu-dynarmic` (`DynarmicA64`), statically dispatched via generics or a closed enum
//! (`docs/architecture.md` §6.1).

use std::error::Error;
use std::fmt;
use std::time::Duration;

use crate::addr::{ByteLen, GuestVAddr};
use crate::cpu::context::CpuContext;
use crate::cpu::context_a32::CpuContextA32;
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

/// Failure returned by fallible cache/exclusive control operations on [`CpuCore`].
///
/// Whenever a backend returns `Err(CpuControlError::...)` from [`CpuCore::invalidate_cache_range`],
/// [`CpuCore::clear_cache`], or [`CpuCore::clear_exclusive_state`], it **must** also permanently
/// poison the core so every subsequent [`CpuCore::run`] and [`CpuCore::step`] immediately returns
/// [`HaltReason::InternalFault`] with zero backend execution.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum CpuControlError {
    /// Backend or FFI layer returned an explicit non-zero error status code.
    BackendFailure {
        /// Backend-specific non-zero error code.
        code: i32,
    },
    /// Core is in an invalid lifecycle or poisoned state (for example, destroyed or previously
    /// failed a control operation).
    InvalidState,
}

impl fmt::Display for CpuControlError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::BackendFailure { code } => {
                write!(f, "CPU backend control failure (code={code})")
            }
            Self::InvalidState => f.write_str("CPU core is in an invalid control state"),
        }
    }
}

impl Error for CpuControlError {}

/// Compiled host JIT block descriptor for offline ETL/WPR hotspot attribution.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct JitBlockMapEntry {
    /// Virtual guest core index that compiled this block.
    pub core_id: u8,
    /// Host entrypoint address inside the core's JIT code cache.
    pub host_addr: u64,
    /// Guest A64 starting PC of the compiled block.
    pub guest_pc: u64,
    /// Emitted x86-64 machine code size in bytes.
    pub host_size: u32,
    /// Number of emitted fastmem access sites (`recompile=1`) inside this block.
    pub fastmem_sites: u32,
    /// Number of emitted page-table access sites (`recompile=0`) inside this block.
    pub page_table_sites: u32,
}

/// How a core got through the code of the guest that it met for the first time.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct CodeStats {
    /// Times it left translated code for a block that had run too few times to be translated.
    pub cold_stops: u64,
    /// Runs of such blocks in the interpreter.
    pub cold_runs: u64,
    /// Blocks translated, with the time of all and of the longest one: the guest stands meanwhile.
    pub translations: u64,
    pub translation: Duration,
    pub longest_translation: Duration,
}

impl CodeStats {
    /// Adds what another core did.
    pub fn add(&mut self, other: &Self) {
        self.cold_stops = self.cold_stops.saturating_add(other.cold_stops);
        self.cold_runs = self.cold_runs.saturating_add(other.cold_runs);
        self.translations = self.translations.saturating_add(other.translations);
        self.translation = self.translation.saturating_add(other.translation);
        self.longest_translation = self.longest_translation.max(other.longest_translation);
    }
}

/// Unified execution and state-control contract implemented by every AArch64 CPU backend.
///
/// Parameterizing by `E: CpuEnv` binds the concrete execution environment at compile time,
/// eliminating `dyn CpuEnv` on hot memory callbacks (`docs/architecture.md:105-106`) and
/// preventing environment type-confusion UB at compile time. The `: Sized` supertrait keeps
/// `CpuCore<E>` intentionally **not** dyn-compatible, preventing dynamic dispatch (`dyn CpuCore`)
/// on the hot execution path. Higher layers select between `InterpA64` and `DynarmicA64` (and
/// between `CpuEnv` implementations) via generics or a closed enum.
pub trait CpuCore<E: CpuEnv>: Sized {
    /// Runs guest instructions until the tick budget expires, an asynchronous interrupt is
    /// observed, or a synchronous trap occurs.
    ///
    /// Required semantics:
    /// - If the core was permanently poisoned by a prior [`CpuControlError`] from
    ///   [`Self::invalidate_cache_range`], [`Self::clear_cache`], or
    ///   [`Self::clear_exclusive_state`], immediately returns [`HaltReason::InternalFault`] with
    ///   zero backend execution.
    /// - On entry, checks pending interrupts (`HaltReason::Interrupt`) and then checks
    ///   `env.ticks_remaining() == 0` (`HaltReason::TicksExhausted` without executing an
    ///   instruction).
    /// - Executes the `SeqCst` external-halt synchronization protocol (`C0 -> C1 -> C2 -> C3`) and
    ///   retries from `C0` on spurious external halts when `pending == NONE`.
    /// - Speculative `CpuEnv::read_code` faults during JIT block translation must never anticipate
    ///   `HaltReason::MemoryFault(Execute)` before architectural flow reaches that `PC`.
    /// - Under `BlockLinking` with `enable_cycle_counting`, observable `PAUSE`/`STOP` latency is
    ///   bounded by `<= remaining_ticks_in_budget + last_linked_block_instructions` (for example,
    ///   a budget of 5 ticks with a 4-instruction block linked to a 4-instruction block executes 8
    ///   instructions; unlinked `run()` is bounded by `<= current_block_instructions`; `step()` is
    ///   exactly `1` instruction). Differential comparison against `InterpA64` happens at
    ///   `step()`, block boundaries, or explicit halts — never mid-block when `budget < block_len`.
    /// - Synchronous halts take precedence over concurrent pending interrupts while leaving the
    ///   interrupt bit pending for the next boundary.
    /// - Must preserve exclusive reservations across [`HaltReason::TicksExhausted`] and
    ///   same-thread [`HaltReason::Interrupt`].
    fn run(&mut self, env: &mut E) -> HaltReason;

    /// Executes exactly one architectural instruction.
    ///
    /// Required semantics:
    /// - If the core was permanently poisoned by a prior [`CpuControlError`], immediately returns
    ///   [`HaltReason::InternalFault`] with zero backend execution.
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
    /// - Must preserve exclusive reservations across [`HaltReason::StepComplete`] and same-thread
    ///   [`HaltReason::Interrupt`].
    fn step(&mut self, env: &mut E) -> HaltReason;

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
    ///
    /// Backend failure **must** return `Err(CpuControlError::...)` **and** permanently poison the
    /// core so all subsequent [`Self::run`] and [`Self::step`] calls return
    /// [`HaltReason::InternalFault`] with zero backend execution.
    fn invalidate_cache_range(
        &mut self,
        addr: GuestVAddr,
        len: ByteLen,
    ) -> Result<(), CpuControlError>;

    /// Invalidates all cached translations. Valid no-op in pure interpreters.
    ///
    /// Backend failure **must** return `Err(CpuControlError::...)` **and** permanently poison the
    /// core so all subsequent [`Self::run`] and [`Self::step`] calls return
    /// [`HaltReason::InternalFault`] with zero backend execution.
    fn clear_cache(&mut self) -> Result<(), CpuControlError>;

    /// Disarms the core's LL/SC exclusive reservation (`LDXR`/`STXR`, `LDXP`/`STXP`).
    ///
    /// Required semantics:
    /// - Exclusive reservations **must** be preserved across [`HaltReason::StepComplete`],
    ///   [`HaltReason::TicksExhausted`], and same-thread [`HaltReason::Interrupt`].
    /// - **Must** clear **both** `env.clear_exclusive()` (physical monitor + write-watch) **and**
    ///   local backend exclusive state on:
    ///   1. guest `CLREX`,
    ///   2. `KThread` context switch,
    ///   3. synchronous exception / `SVC` / `ERET` boundary,
    ///   4. save-state restore / core reset (`docs/architecture.md` §9.2).
    /// - Backend failure **must** return `Err(CpuControlError::...)` **and** permanently poison the
    ///   core so all subsequent [`Self::run`] and [`Self::step`] calls return
    ///   [`HaltReason::InternalFault`] with zero backend execution.
    fn clear_exclusive_state(&mut self, env: &mut E) -> Result<(), CpuControlError>;

    /// How it got through new code. All zero for a core that translates nothing or everything.
    fn code_stats(&self) -> CodeStats {
        CodeStats::default()
    }

    /// Translates blocks from the front of `blocks`, which [`Self::translated_blocks`] named in this
    /// run or another one of the same program, without running them, for about `budget`. Returns
    /// how many it is done with; zero from a core that takes none.
    fn translate_ahead(&mut self, _env: &mut E, _blocks: &[u64], _budget: Duration) -> usize {
        0
    }

    /// Appends the blocks that it has a translation of. What the numbers mean is its own matter.
    fn translated_blocks(&self, _out: &mut Vec<u64>) {}

    /// Notes from now on which blocks the guest runs, or stops and forgets them. The beginning costs
    /// some milliseconds, and each block a little at its next run.
    fn watch_runs(&mut self, _on: bool) {}

    /// Appends the blocks that ran since the watch began, in the order of their first run.
    fn watched_blocks(&self, _out: &mut Vec<u64>) {}

    /// Appends compiled host JIT block descriptors for offline profiler attribution. No-op for
    /// interpreters and backends without a block map export.
    fn dump_jit_block_map(&self, _out: &mut Vec<JitBlockMapEntry>) {}
}

/// Sibling execution and state-control contract implemented by every `AArch32` CPU backend
/// (`InterpA32`, `DynarmicA32`).
///
/// Mirrors [`CpuCore<E>`] with [`CpuContextA32`] and 32-bit `TPIDRURO` so AArch64 (`CpuCore`)
/// stays completely unchanged.
pub trait CpuCoreA32<E: CpuEnv>: Sized {
    /// Runs guest A32 instructions until ticks expire, an interrupt arrives, or a trap occurs.
    fn run(&mut self, env: &mut E) -> HaltReason;

    /// Executes exactly one architectural A32 instruction (ARM or Thumb).
    fn step(&mut self, env: &mut E) -> HaltReason;

    /// Reads a complete architectural `AArch32` EL0 register snapshot by value.
    fn context(&self) -> Result<CpuContextA32, CpuStateError>;

    /// Replaces the architectural `AArch32` EL0 register state from `ctx`.
    fn set_context(&mut self, ctx: &CpuContextA32) -> Result<(), CpuStateError>;

    /// Fast path to update `TPIDRURO` (CP15 `c13, c0, 3`) coherently with [`Self::context`].
    fn set_tpidruro(&mut self, val: u32) -> Result<(), CpuStateError>;

    /// Returns a cloneable producer handle for cross-thread interrupt requests.
    fn interrupt_handle(&self) -> CpuInterruptHandle;

    /// Atomically consumes edge-triggered interrupt doorbells (`IRQ`, `BREAK_LOOP`).
    fn take_interrupt(
        &mut self,
        mask: InterruptMask,
    ) -> Result<InterruptMask, InterruptControlError>;

    /// Invalidates cached translations covering `[addr, addr + len)`.
    fn invalidate_cache_range(
        &mut self,
        addr: GuestVAddr,
        len: ByteLen,
    ) -> Result<(), CpuControlError>;

    /// Invalidates all cached translations.
    fn clear_cache(&mut self) -> Result<(), CpuControlError>;

    /// Disarms the core's LL/SC exclusive reservation (`LDREX`/`STREX`/`CLREX`).
    fn clear_exclusive_state(&mut self, env: &mut E) -> Result<(), CpuControlError>;
}

#[cfg(test)]
mod tests {
    use std::marker::PhantomData;

    use super::*;
    use crate::cpu::context::{u128_from_le_u64_pair, u128_to_le_u64_pair};
    use crate::cpu::env::{DataCacheOp, InstructionCacheOp};
    use crate::cpu::halt::{CpuMemoryFault, InternalFaultKind};
    use crate::cpu::interrupt::CpuInterruptController;

    const OP_NOP: u32 = 0xD503_201F;
    const OP_LDXR64: u32 = 0xC85F_7C00;
    const OP_STXR64: u32 = 0xC803_7C02;
    const OP_LDXP128: u32 = 0xC87F_0400;
    const OP_STXP128: u32 = 0xC823_1402;
    const OP_CLREX: u32 = 0xD503_3F5F;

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
        program: Vec<u32>,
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
                program: Vec::new(),
            }
        }

        fn with_program(ticks_left: u64, program: Vec<u32>) -> Self {
            let mut env = Self::new(ticks_left);
            env.program = program;
            env
        }
    }

    impl CpuEnv for MockEnv {
        fn read_code(&mut self, addr: GuestVAddr) -> Result<u32, CpuMemoryFault> {
            let idx = usize::try_from(addr.get() >> 2).unwrap();
            Ok(self.program.get(idx).copied().unwrap_or(OP_NOP))
        }
        fn read_u8(&mut self, addr: GuestVAddr) -> Result<u8, CpuMemoryFault> {
            Ok(self.ram[usize::try_from(addr.get()).unwrap()])
        }
        fn read_u16(&mut self, addr: GuestVAddr) -> Result<u16, CpuMemoryFault> {
            let idx = usize::try_from(addr.get()).unwrap();
            Ok(u16::from_le_bytes([
                self.ram[idx],
                self.ram[idx.saturating_add(1)],
            ]))
        }
        fn read_u32(&mut self, addr: GuestVAddr) -> Result<u32, CpuMemoryFault> {
            let idx = usize::try_from(addr.get()).unwrap();
            Ok(u32::from_le_bytes([
                self.ram[idx],
                self.ram[idx.saturating_add(1)],
                self.ram[idx.saturating_add(2)],
                self.ram[idx.saturating_add(3)],
            ]))
        }
        fn read_u64(&mut self, addr: GuestVAddr) -> Result<u64, CpuMemoryFault> {
            let idx = usize::try_from(addr.get()).unwrap();
            let mut bytes = [0u8; 8];
            bytes.copy_from_slice(&self.ram[idx..idx.saturating_add(8)]);
            Ok(u64::from_le_bytes(bytes))
        }
        fn read_u128(&mut self, addr: GuestVAddr) -> Result<u128, CpuMemoryFault> {
            let idx = usize::try_from(addr.get()).unwrap();
            let mut bytes = [0u8; 16];
            bytes.copy_from_slice(&self.ram[idx..idx.saturating_add(16)]);
            Ok(u128::from_le_bytes(bytes))
        }
        fn write_u8(&mut self, addr: GuestVAddr, value: u8) -> Result<(), CpuMemoryFault> {
            self.ram[usize::try_from(addr.get()).unwrap()] = value;
            Ok(())
        }
        fn write_u16(&mut self, addr: GuestVAddr, value: u16) -> Result<(), CpuMemoryFault> {
            let idx = usize::try_from(addr.get()).unwrap();
            self.ram[idx..idx.saturating_add(2)].copy_from_slice(&value.to_le_bytes());
            Ok(())
        }
        fn write_u32(&mut self, addr: GuestVAddr, value: u32) -> Result<(), CpuMemoryFault> {
            let idx = usize::try_from(addr.get()).unwrap();
            self.ram[idx..idx.saturating_add(4)].copy_from_slice(&value.to_le_bytes());
            Ok(())
        }
        fn write_u64(&mut self, addr: GuestVAddr, value: u64) -> Result<(), CpuMemoryFault> {
            let idx = usize::try_from(addr.get()).unwrap();
            self.ram[idx..idx.saturating_add(8)].copy_from_slice(&value.to_le_bytes());
            Ok(())
        }
        fn write_u128(&mut self, addr: GuestVAddr, value: u128) -> Result<(), CpuMemoryFault> {
            let idx = usize::try_from(addr.get()).unwrap();
            self.ram[idx..idx.saturating_add(16)].copy_from_slice(&value.to_le_bytes());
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
            addr: GuestVAddr,
            value: u16,
            expected: u16,
        ) -> Result<bool, CpuMemoryFault> {
            if !self.exclusive_armed || self.read_u16(addr)? != expected {
                return Ok(false);
            }
            self.write_u16(addr, value)?;
            self.exclusive_armed = false;
            Ok(true)
        }
        fn write_exclusive_u32(
            &mut self,
            addr: GuestVAddr,
            value: u32,
            expected: u32,
        ) -> Result<bool, CpuMemoryFault> {
            if !self.exclusive_armed || self.read_u32(addr)? != expected {
                return Ok(false);
            }
            self.write_u32(addr, value)?;
            self.exclusive_armed = false;
            Ok(true)
        }
        fn write_exclusive_u64(
            &mut self,
            addr: GuestVAddr,
            value: u64,
            expected: u64,
        ) -> Result<bool, CpuMemoryFault> {
            if !self.exclusive_armed || self.read_u64(addr)? != expected {
                return Ok(false);
            }
            self.write_u64(addr, value)?;
            self.exclusive_armed = false;
            Ok(true)
        }
        fn write_exclusive_u128(
            &mut self,
            addr: GuestVAddr,
            value: u128,
            expected: u128,
        ) -> Result<bool, CpuMemoryFault> {
            if !self.exclusive_armed || self.read_u128(addr)? != expected {
                return Ok(false);
            }
            self.write_u128(addr, value)?;
            self.exclusive_armed = false;
            Ok(true)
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

    enum ClosedEnv {
        Primary(MockEnv),
        Secondary(MockEnv),
    }

    impl ClosedEnv {
        fn inner_mut(&mut self) -> &mut MockEnv {
            match self {
                Self::Primary(env) | Self::Secondary(env) => env,
            }
        }

        fn inner(&self) -> &MockEnv {
            match self {
                Self::Primary(env) | Self::Secondary(env) => env,
            }
        }
    }

    impl CpuEnv for ClosedEnv {
        fn read_code(&mut self, addr: GuestVAddr) -> Result<u32, CpuMemoryFault> {
            self.inner_mut().read_code(addr)
        }
        fn read_u8(&mut self, addr: GuestVAddr) -> Result<u8, CpuMemoryFault> {
            self.inner_mut().read_u8(addr)
        }
        fn read_u16(&mut self, addr: GuestVAddr) -> Result<u16, CpuMemoryFault> {
            self.inner_mut().read_u16(addr)
        }
        fn read_u32(&mut self, addr: GuestVAddr) -> Result<u32, CpuMemoryFault> {
            self.inner_mut().read_u32(addr)
        }
        fn read_u64(&mut self, addr: GuestVAddr) -> Result<u64, CpuMemoryFault> {
            self.inner_mut().read_u64(addr)
        }
        fn read_u128(&mut self, addr: GuestVAddr) -> Result<u128, CpuMemoryFault> {
            self.inner_mut().read_u128(addr)
        }
        fn write_u8(&mut self, addr: GuestVAddr, value: u8) -> Result<(), CpuMemoryFault> {
            self.inner_mut().write_u8(addr, value)
        }
        fn write_u16(&mut self, addr: GuestVAddr, value: u16) -> Result<(), CpuMemoryFault> {
            self.inner_mut().write_u16(addr, value)
        }
        fn write_u32(&mut self, addr: GuestVAddr, value: u32) -> Result<(), CpuMemoryFault> {
            self.inner_mut().write_u32(addr, value)
        }
        fn write_u64(&mut self, addr: GuestVAddr, value: u64) -> Result<(), CpuMemoryFault> {
            self.inner_mut().write_u64(addr, value)
        }
        fn write_u128(&mut self, addr: GuestVAddr, value: u128) -> Result<(), CpuMemoryFault> {
            self.inner_mut().write_u128(addr, value)
        }
        fn read_exclusive_u8(&mut self, addr: GuestVAddr) -> Result<u8, CpuMemoryFault> {
            self.inner_mut().read_exclusive_u8(addr)
        }
        fn read_exclusive_u16(&mut self, addr: GuestVAddr) -> Result<u16, CpuMemoryFault> {
            self.inner_mut().read_exclusive_u16(addr)
        }
        fn read_exclusive_u32(&mut self, addr: GuestVAddr) -> Result<u32, CpuMemoryFault> {
            self.inner_mut().read_exclusive_u32(addr)
        }
        fn read_exclusive_u64(&mut self, addr: GuestVAddr) -> Result<u64, CpuMemoryFault> {
            self.inner_mut().read_exclusive_u64(addr)
        }
        fn read_exclusive_u128(&mut self, addr: GuestVAddr) -> Result<u128, CpuMemoryFault> {
            self.inner_mut().read_exclusive_u128(addr)
        }
        fn write_exclusive_u8(
            &mut self,
            addr: GuestVAddr,
            value: u8,
            expected: u8,
        ) -> Result<bool, CpuMemoryFault> {
            self.inner_mut().write_exclusive_u8(addr, value, expected)
        }
        fn write_exclusive_u16(
            &mut self,
            addr: GuestVAddr,
            value: u16,
            expected: u16,
        ) -> Result<bool, CpuMemoryFault> {
            self.inner_mut().write_exclusive_u16(addr, value, expected)
        }
        fn write_exclusive_u32(
            &mut self,
            addr: GuestVAddr,
            value: u32,
            expected: u32,
        ) -> Result<bool, CpuMemoryFault> {
            self.inner_mut().write_exclusive_u32(addr, value, expected)
        }
        fn write_exclusive_u64(
            &mut self,
            addr: GuestVAddr,
            value: u64,
            expected: u64,
        ) -> Result<bool, CpuMemoryFault> {
            self.inner_mut().write_exclusive_u64(addr, value, expected)
        }
        fn write_exclusive_u128(
            &mut self,
            addr: GuestVAddr,
            value: u128,
            expected: u128,
        ) -> Result<bool, CpuMemoryFault> {
            self.inner_mut().write_exclusive_u128(addr, value, expected)
        }
        fn clear_exclusive(&mut self) {
            self.inner_mut().clear_exclusive();
        }
        fn data_cache_op(
            &mut self,
            op: DataCacheOp,
            addr: GuestVAddr,
        ) -> Result<(), CpuMemoryFault> {
            self.inner_mut().data_cache_op(op, addr)
        }
        fn instruction_cache_op(&mut self, op: InstructionCacheOp, addr: GuestVAddr) {
            self.inner_mut().instruction_cache_op(op, addr);
        }
        fn add_ticks(&mut self, ticks: u64) {
            self.inner_mut().add_ticks(ticks);
        }
        fn ticks_remaining(&self) -> u64 {
            self.inner().ticks_remaining()
        }
        fn cntpct_el0(&self) -> u64 {
            self.inner().cntpct_el0()
        }
        fn cntfrq_el0(&self) -> u32 {
            self.inner().cntfrq_el0()
        }
    }

    struct MockCore<E: CpuEnv> {
        ctx: CpuContext,
        interrupts: CpuInterruptController,
        inject_state_error: Option<CpuStateError>,
        inject_control_error: Option<CpuControlError>,
        poisoned: bool,
        backend_exclusive_armed: bool,
        invalidated_ranges: Vec<(GuestVAddr, ByteLen)>,
        clear_cache_calls: u32,
        clear_exclusive_calls: u32,
        _env: PhantomData<fn(&mut E)>,
    }

    impl<E: CpuEnv> MockCore<E> {
        fn new() -> Self {
            Self {
                ctx: CpuContext::default(),
                interrupts: CpuInterruptController::new(None),
                inject_state_error: None,
                inject_control_error: None,
                poisoned: false,
                backend_exclusive_armed: false,
                invalidated_ranges: Vec::new(),
                clear_cache_calls: 0,
                clear_exclusive_calls: 0,
                _env: PhantomData,
            }
        }

        fn execute_one(&mut self, env: &mut E) -> Result<(), CpuMemoryFault> {
            let opcode = env.read_code(self.ctx.pc)?;
            match opcode {
                OP_LDXR64 => {
                    let addr = GuestVAddr::new(self.ctx.gpr(1).unwrap());
                    let val = env.read_exclusive_u64(addr)?;
                    assert!(self.ctx.set_gpr(0, val));
                    self.backend_exclusive_armed = true;
                }
                OP_STXR64 => {
                    let addr = GuestVAddr::new(self.ctx.gpr(1).unwrap());
                    let expected = self.ctx.gpr(0).unwrap();
                    let value = self.ctx.gpr(2).unwrap();
                    let committed = if self.backend_exclusive_armed {
                        self.backend_exclusive_armed = false;
                        env.write_exclusive_u64(addr, value, expected)?
                    } else {
                        false
                    };
                    assert!(self.ctx.set_gpr(3, u64::from(!committed)));
                }
                OP_LDXP128 => {
                    let addr = GuestVAddr::new(self.ctx.gpr(1).unwrap());
                    let val = env.read_exclusive_u128(addr)?;
                    let [lo, hi] = u128_to_le_u64_pair(val);
                    assert!(self.ctx.set_gpr(0, lo));
                    assert!(self.ctx.set_gpr(4, hi));
                    self.backend_exclusive_armed = true;
                }
                OP_STXP128 => {
                    let addr = GuestVAddr::new(self.ctx.gpr(1).unwrap());
                    let expected =
                        u128_from_le_u64_pair([self.ctx.gpr(0).unwrap(), self.ctx.gpr(4).unwrap()]);
                    let value =
                        u128_from_le_u64_pair([self.ctx.gpr(2).unwrap(), self.ctx.gpr(5).unwrap()]);
                    let committed = if self.backend_exclusive_armed {
                        self.backend_exclusive_armed = false;
                        env.write_exclusive_u128(addr, value, expected)?
                    } else {
                        false
                    };
                    assert!(self.ctx.set_gpr(3, u64::from(!committed)));
                }
                OP_CLREX => {
                    self.backend_exclusive_armed = false;
                    env.clear_exclusive();
                }
                _ => {}
            }
            self.ctx.pc = GuestVAddr::new(self.ctx.pc.get().wrapping_add(4));
            env.add_ticks(1);
            Ok(())
        }
    }

    impl<E: CpuEnv> CpuCore<E> for MockCore<E> {
        fn run(&mut self, env: &mut E) -> HaltReason {
            if self.poisoned {
                return HaltReason::InternalFault(InternalFaultKind::BackendError);
            }
            if let Some(active) = self.interrupts.active() {
                return HaltReason::Interrupt(active);
            }
            if env.ticks_remaining() == 0 {
                return HaltReason::TicksExhausted;
            }
            while env.ticks_remaining() > 0 {
                if let Some(active) = self.interrupts.active() {
                    return HaltReason::Interrupt(active);
                }
                if let Err(fault) = self.execute_one(env) {
                    return HaltReason::MemoryFault {
                        pc: self.ctx.pc,
                        fault,
                    };
                }
            }
            HaltReason::TicksExhausted
        }

        fn step(&mut self, env: &mut E) -> HaltReason {
            if self.poisoned {
                return HaltReason::InternalFault(InternalFaultKind::BackendError);
            }
            if let Some(active) = self.interrupts.active() {
                return HaltReason::Interrupt(active);
            }
            if let Err(fault) = self.execute_one(env) {
                return HaltReason::MemoryFault {
                    pc: self.ctx.pc,
                    fault,
                };
            }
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

        fn invalidate_cache_range(
            &mut self,
            addr: GuestVAddr,
            len: ByteLen,
        ) -> Result<(), CpuControlError> {
            if let Some(err) = self.inject_control_error {
                self.poisoned = true;
                return Err(err);
            }
            self.invalidated_ranges.push((addr, len));
            Ok(())
        }

        fn clear_cache(&mut self) -> Result<(), CpuControlError> {
            if let Some(err) = self.inject_control_error {
                self.poisoned = true;
                return Err(err);
            }
            self.clear_cache_calls = self.clear_cache_calls.saturating_add(1);
            Ok(())
        }

        fn clear_exclusive_state(&mut self, env: &mut E) -> Result<(), CpuControlError> {
            self.backend_exclusive_armed = false;
            env.clear_exclusive();
            if let Some(err) = self.inject_control_error {
                self.poisoned = true;
                return Err(err);
            }
            self.clear_exclusive_calls = self.clear_exclusive_calls.saturating_add(1);
            Ok(())
        }
    }

    fn run_generic_step<E: CpuEnv, C: CpuCore<E>>(core: &mut C, env: &mut E) -> HaltReason {
        core.step(env)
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
    fn cpu_control_error_display_and_error_trait() {
        let cases = [
            (
                CpuControlError::BackendFailure { code: -13 },
                "CPU backend control failure (code=-13)",
            ),
            (
                CpuControlError::InvalidState,
                "CPU core is in an invalid control state",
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
        let mut core = MockCore::<MockEnv>::new();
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
        assert_eq!(
            run_generic_step(&mut core, &mut env),
            HaltReason::StepComplete
        );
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
        assert_eq!(
            core.invalidate_cache_range(GuestVAddr::new(0x2000), ByteLen::new(0x100)),
            Ok(())
        );
        assert_eq!(core.clear_cache(), Ok(()));
        assert_eq!(core.clear_exclusive_state(&mut env), Ok(()));
        assert_eq!(
            core.invalidated_ranges,
            vec![(GuestVAddr::new(0x2000), ByteLen::new(0x100))]
        );
        assert_eq!(core.clear_cache_calls, 1);
        assert_eq!(core.clear_exclusive_calls, 1);
        assert_eq!(env.clear_exclusive_calls, 1);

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

        // Control error poisons the core permanently (R2): subsequent run/step return
        // InternalFault with zero backend execution.
        core.inject_control_error = Some(CpuControlError::BackendFailure { code: -5 });
        assert_eq!(
            core.clear_cache(),
            Err(CpuControlError::BackendFailure { code: -5 })
        );
        env.ticks_left = 5;
        let ticks_before = env.ticks_added;
        assert_eq!(
            core.run(&mut env),
            HaltReason::InternalFault(InternalFaultKind::BackendError)
        );
        assert_eq!(
            core.step(&mut env),
            HaltReason::InternalFault(InternalFaultKind::BackendError)
        );
        assert_eq!(env.ticks_added, ticks_before);
    }

    #[test]
    fn closed_enum_cpu_env_dispatches_statically_with_cpu_core() {
        let mut core = MockCore::<ClosedEnv>::new();
        let mut env_a = ClosedEnv::Primary(MockEnv::new(3));
        let mut env_b = ClosedEnv::Secondary(MockEnv::new(2));

        assert_eq!(
            run_generic_step(&mut core, &mut env_a),
            HaltReason::StepComplete
        );
        assert_eq!(core.run(&mut env_a), HaltReason::TicksExhausted);
        assert_eq!(env_a.inner().ticks_added, 3);

        assert_eq!(core.run(&mut env_b), HaltReason::TicksExhausted);
        assert_eq!(env_b.inner().ticks_added, 2);
    }

    #[test]
    fn exclusive_64_and_128_succeed_across_steps_and_ticks_exhausted_slices() {
        // 64-bit LDXR -> STXR across 2 consecutive step() calls.
        {
            let mut core = MockCore::<MockEnv>::new();
            let mut env = MockEnv::with_program(4, vec![OP_LDXR64, OP_STXR64]);
            let addr = GuestVAddr::new(8);
            env.write_u64(addr, 0x1122_3344_5566_7788).unwrap();

            let mut ctx = CpuContext::default();
            assert!(ctx.set_gpr(1, addr.get()));
            assert!(ctx.set_gpr(2, 0x8877_6655_4433_2211));
            core.set_context(&ctx).unwrap();

            assert_eq!(core.step(&mut env), HaltReason::StepComplete);
            assert!(core.backend_exclusive_armed);
            assert!(env.exclusive_armed);
            assert_eq!(core.step(&mut env), HaltReason::StepComplete);
            assert_eq!(core.context().unwrap().gpr(3), Some(0));
            assert_eq!(env.read_u64(addr), Ok(0x8877_6655_4433_2211));
        }

        // 128-bit LDXP -> STXP across 2 consecutive step() calls.
        {
            let mut core = MockCore::<MockEnv>::new();
            let mut env = MockEnv::with_program(4, vec![OP_LDXP128, OP_STXP128]);
            let addr = GuestVAddr::new(16);
            let initial = 0x0102_0304_0506_0708_090A_0B0C_0D0E_0F10_u128;
            let updated = 0xF0E0_D0C0_B0A0_9080_7060_5040_3020_1000_u128;
            env.write_u128(addr, initial).unwrap();
            let [new_lo, new_hi] = u128_to_le_u64_pair(updated);

            let mut ctx = CpuContext::default();
            assert!(ctx.set_gpr(1, addr.get()));
            assert!(ctx.set_gpr(2, new_lo));
            assert!(ctx.set_gpr(5, new_hi));
            core.set_context(&ctx).unwrap();

            assert_eq!(core.step(&mut env), HaltReason::StepComplete);
            assert!(core.backend_exclusive_armed);
            assert!(env.exclusive_armed);
            assert_eq!(core.step(&mut env), HaltReason::StepComplete);
            assert_eq!(core.context().unwrap().gpr(3), Some(0));
            assert_eq!(env.read_u128(addr), Ok(updated));
        }

        // 64-bit LDXR -> STXR across 2 TicksExhausted run() slices.
        {
            let mut core = MockCore::<MockEnv>::new();
            let mut env = MockEnv::with_program(1, vec![OP_LDXR64, OP_STXR64]);
            let addr = GuestVAddr::new(8);
            env.write_u64(addr, 0xAAAA_BBBB_CCCC_DDDD).unwrap();

            let mut ctx = CpuContext::default();
            assert!(ctx.set_gpr(1, addr.get()));
            assert!(ctx.set_gpr(2, 0x1234_5678_9ABC_DEF0));
            core.set_context(&ctx).unwrap();

            assert_eq!(core.run(&mut env), HaltReason::TicksExhausted);
            assert!(core.backend_exclusive_armed);
            assert!(env.exclusive_armed);
            env.ticks_left = 1;
            assert_eq!(core.run(&mut env), HaltReason::TicksExhausted);
            assert_eq!(core.context().unwrap().gpr(3), Some(0));
            assert_eq!(env.read_u64(addr), Ok(0x1234_5678_9ABC_DEF0));
        }

        // 128-bit LDXP -> STXP across 2 TicksExhausted run() slices.
        {
            let mut core = MockCore::<MockEnv>::new();
            let mut env = MockEnv::with_program(1, vec![OP_LDXP128, OP_STXP128]);
            let addr = GuestVAddr::new(16);
            let initial = 0x1111_2222_3333_4444_5555_6666_7777_8888_u128;
            let updated = 0x9999_AAAA_BBBB_CCCC_DDDD_EEEE_FFFF_0000_u128;
            env.write_u128(addr, initial).unwrap();
            let [new_lo, new_hi] = u128_to_le_u64_pair(updated);

            let mut ctx = CpuContext::default();
            assert!(ctx.set_gpr(1, addr.get()));
            assert!(ctx.set_gpr(2, new_lo));
            assert!(ctx.set_gpr(5, new_hi));
            core.set_context(&ctx).unwrap();

            assert_eq!(core.run(&mut env), HaltReason::TicksExhausted);
            assert!(core.backend_exclusive_armed);
            assert!(env.exclusive_armed);
            env.ticks_left = 1;
            assert_eq!(core.run(&mut env), HaltReason::TicksExhausted);
            assert_eq!(core.context().unwrap().gpr(3), Some(0));
            assert_eq!(env.read_u128(addr), Ok(updated));
        }
    }

    #[test]
    fn clrex_and_clear_exclusive_state_disarm_both_backend_and_physical_state() {
        // Guest CLREX clears both backend and physical monitor state.
        {
            let mut core = MockCore::<MockEnv>::new();
            let mut env = MockEnv::with_program(4, vec![OP_LDXR64, OP_CLREX, OP_STXR64]);
            let addr = GuestVAddr::new(8);
            env.write_u64(addr, 0xCAFE_BABE_0000_0001).unwrap();

            let mut ctx = CpuContext::default();
            assert!(ctx.set_gpr(1, addr.get()));
            assert!(ctx.set_gpr(2, 0xDEAD_BEEF_0000_0002));
            core.set_context(&ctx).unwrap();

            assert_eq!(core.step(&mut env), HaltReason::StepComplete);
            assert!(core.backend_exclusive_armed);
            assert!(env.exclusive_armed);

            assert_eq!(core.step(&mut env), HaltReason::StepComplete);
            assert!(!core.backend_exclusive_armed);
            assert!(!env.exclusive_armed);
            assert_eq!(env.clear_exclusive_calls, 1);

            assert_eq!(core.step(&mut env), HaltReason::StepComplete);
            assert_eq!(core.context().unwrap().gpr(3), Some(1));
            assert_eq!(env.read_u64(addr), Ok(0xCAFE_BABE_0000_0001));
        }

        // Host clear_exclusive_state(env) clears both backend and physical monitor state.
        {
            let mut core = MockCore::<MockEnv>::new();
            let mut env = MockEnv::with_program(4, vec![OP_LDXR64, OP_STXR64]);
            let addr = GuestVAddr::new(8);
            env.write_u64(addr, 0xCAFE_BABE_0000_0001).unwrap();

            let mut ctx = CpuContext::default();
            assert!(ctx.set_gpr(1, addr.get()));
            assert!(ctx.set_gpr(2, 0xDEAD_BEEF_0000_0002));
            core.set_context(&ctx).unwrap();

            assert_eq!(core.step(&mut env), HaltReason::StepComplete);
            assert!(core.backend_exclusive_armed);
            assert!(env.exclusive_armed);

            assert_eq!(core.clear_exclusive_state(&mut env), Ok(()));
            assert!(!core.backend_exclusive_armed);
            assert!(!env.exclusive_armed);
            assert_eq!(env.clear_exclusive_calls, 1);

            assert_eq!(core.step(&mut env), HaltReason::StepComplete);
            assert_eq!(core.context().unwrap().gpr(3), Some(1));
            assert_eq!(env.read_u64(addr), Ok(0xCAFE_BABE_0000_0001));
        }
    }
}
