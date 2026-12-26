//! Pure AArch64 CPU contract types (Layer 1).
//!
//! Defines backend-agnostic architectural state ([`context`]), synchronous/asynchronous halt
//! classifications ([`halt`]), edge/level interrupt coordination ([`interrupt`]), the unified
//! statically-dispatched core trait ([`core`]), and the strictly non-reentrant execution
//! environment ([`env`]) shared by the interpreter, JIT bridge, kernel, and differential oracle
//! without any host-architecture, OS, or Dynarmic dependency.

pub mod context;
pub mod context_a32;
pub mod core;
pub mod env;
pub mod halt;
pub mod interrupt;

pub use context::{
    CpuContext, FpRoundingMode, Fpcr, Fpsr, GPR_COUNT, Pstate, SIMD_COUNT, u128_from_le_u64_pair,
    u128_to_le_u64_pair,
};
pub use context_a32::{A32_EXT_REG_COUNT, A32_GPR_COUNT, Cpsr, CpuContextA32, Fpscr, GuestArch};
pub use core::{
    CodeStats, CpuControlError, CpuCore, CpuCoreA32, CpuStateError, JitBlockMapEntry,
};
pub use env::{CpuEnv, DataCacheOp, InstructionCacheOp};
pub use halt::{
    ActiveInterrupts, CpuMemoryFault, HaltReason, InternalFaultKind, InterruptMask,
    MemoryAccessKind, MemoryFaultKind, is_single_copy_atomic,
};
pub use interrupt::{
    CpuInterruptController, CpuInterruptHandle, InterruptControlError, InterruptWake,
};
