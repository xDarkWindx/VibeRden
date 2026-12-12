//! Pure AArch64 CPU contract types (Layer 1).
//!
//! Defines backend-agnostic architectural state ([`context`]) and synchronous/asynchronous halt
//! classifications ([`halt`]) shared by the interpreter, JIT bridge, kernel, and differential
//! oracle without any host-architecture, OS, or Dynarmic dependency.

pub mod context;
pub mod halt;

pub use context::{
    CpuContext, FpRoundingMode, Fpcr, Fpsr, GPR_COUNT, Pstate, SIMD_COUNT, u128_from_le_u64_pair,
    u128_to_le_u64_pair,
};
pub use halt::{
    ActiveInterrupts, CpuMemoryFault, HaltReason, InternalFaultKind, InterruptMask,
    MemoryAccessKind, MemoryFaultKind,
};
