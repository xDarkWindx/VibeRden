//! Layer 2 `unsafe` island for the VibeRden Dynarmic A64 C ABI v1 bridge.
//!
//! Isolates all raw FFI interactions with `dynarmic-base` / `dynarmic-fast` behind typed,
//! fail-closed Rust contracts from `viberden_types::cpu`.

pub mod abi;
pub mod convert;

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
