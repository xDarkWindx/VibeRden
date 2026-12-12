//! Pure AArch64 CPU contract types (Layer 1).
//!
//! Defines backend-agnostic architectural state ([`context`]), synchronous/asynchronous halt
//! classifications ([`halt`]), edge/level interrupt coordination ([`interrupt`]), the unified
//! statically-dispatched core trait ([`core`]), and the strictly non-reentrant execution
//! environment ([`env`]) shared by the interpreter, JIT bridge, kernel, and differential oracle
//! without any host-architecture, OS, or Dynarmic dependency.

pub mod context;
pub mod core;
pub mod env;
pub mod halt;
pub mod interrupt;

pub use context::{
    CpuContext, FpRoundingMode, Fpcr, Fpsr, GPR_COUNT, Pstate, SIMD_COUNT, u128_from_le_u64_pair,
    u128_to_le_u64_pair,
};
pub use core::{CpuControlError, CpuCore, CpuStateError};
pub use env::{CpuEnv, DataCacheOp, InstructionCacheOp};
pub use halt::{
    ActiveInterrupts, CpuMemoryFault, HaltReason, InternalFaultKind, InterruptMask,
    MemoryAccessKind, MemoryFaultKind,
};
pub use interrupt::{
    CpuInterruptController, CpuInterruptHandle, InterruptControlError, InterruptWake,
};
