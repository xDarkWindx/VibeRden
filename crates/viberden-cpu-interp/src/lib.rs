//! Pure Layer 1 AArch64 EL0 interpreter (`InterpA64`) for `VibeRden`.
//!
//! Serves as the reference CPU backend and differential oracle against `DynarmicA64`
//! (`docs/architecture.md` §6.1, §6.2). Keeps `#![forbid(unsafe_code)]` with zero C/OS/host-ISA
//! dependencies.

#![forbid(unsafe_code)]

mod a32;
mod core;
mod decode;
mod exec_atomic;
mod exec_branch_sys;
mod exec_dp_imm;
mod exec_dp_reg;
mod exec_fp_simd;
mod exec_ldst;
mod exec_neon;
mod exec_simd_struct;
mod softfloat;

pub use crate::a32::InterpA32;
pub use crate::core::{BlockOwner, BlocksEnd, InterpA64};
pub use crate::exec_branch_sys::{CTR_EL0_64B, DCZID_EL0_64B};
