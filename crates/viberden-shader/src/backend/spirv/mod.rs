//! Pure Rust SPIR-V 1.3 binary emitter and structural validator (`#![forbid(unsafe_code)]`).

pub mod emit;
mod emit_alu;
mod emit_io;
mod emit_mem;
mod emit_mesh;
mod ops;
mod types;
pub mod validate;

pub use emit::{emit_spirv, emit_spirv_with_config, emit_spirv_with_outputs};
pub use validate::{SPIRV_MAGIC, SPIRV_VERSION_1_3, SPIRV_VERSION_1_4, validate_spirv_structure};
