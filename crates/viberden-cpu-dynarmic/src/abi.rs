//! Normative C ABI v1 structures, constants, vtable types, and fail-closed validators.
//!
//! Layout and constants in this module mirror `include/viberden_dynarmic_v1.h` 1:1 and are
//! verified at compile time with `const` assertions on size, alignment, and field offsets.

use std::error::Error;
use std::ffi::{c_char, c_void};
use std::fmt;
use std::mem::{align_of, offset_of, size_of};

const _: () = assert!(
    size_of::<*mut c_void>() == 8,
    "VibeRden Dynarmic ABI v1 requires a 64-bit host"
);

/// Normative C ABI version for `viberden-cpu-dynarmic`.
pub const VIBERDEN_DYNARMIC_ABI_VERSION: u32 = 1;

/// Minimum supported guest virtual address space width in bits.
pub const MIN_ADDRESS_SPACE_BITS: u32 = 12;
/// Maximum supported guest virtual address space width in bits.
pub const MAX_ADDRESS_SPACE_BITS: u32 = 48;

/// Minimum JIT code cache size in bytes (`8 MiB`).
pub const MIN_CODE_CACHE_SIZE: u32 = 0x0080_0000;
/// Maximum JIT code cache size on `aarch64` hosts (`128 MiB`).
pub const MAX_CODE_CACHE_SIZE_ARM64: u32 = 0x0800_0000;
/// Maximum JIT code cache size on `x86_64` hosts (`2 GiB`).
pub const MAX_CODE_CACHE_SIZE_X64: u32 = 0x8000_0000;
/// Default conservative JIT code cache size (`128 MiB`).
pub const DEFAULT_CODE_CACHE_SIZE: u32 = 0x0800_0000;

/// Maximum virtual processor count supported by a single exclusive monitor.
pub const MAX_PROCESSOR_COUNT: u32 = 256;

/// C ABI status: operation succeeded.
pub const VIBERDEN_STATUS_OK: u32 = 0;
/// C ABI status: required pointer argument was null.
pub const VIBERDEN_STATUS_NULL_POINTER: u32 = 1;
/// C ABI status: ABI version mismatch.
pub const VIBERDEN_STATUS_ABI_MISMATCH: u32 = 2;
/// C ABI status: struct size mismatch.
pub const VIBERDEN_STATUS_SIZE_MISMATCH: u32 = 3;
/// C ABI status: invalid configuration rejected fail-closed.
pub const VIBERDEN_STATUS_INVALID_CONFIG: u32 = 4;
/// C ABI status: invalid argument value.
pub const VIBERDEN_STATUS_INVALID_ARGUMENT: u32 = 5;
/// C ABI status: host allocation failure.
pub const VIBERDEN_STATUS_ALLOCATION_FAILED: u32 = 6;
/// C ABI status: re-entrant `run`/`step` rejected.
pub const VIBERDEN_STATUS_REENTRANT_EXECUTION: u32 = 7;
/// C ABI status: unrecoverable internal backend error.
pub const VIBERDEN_STATUS_INTERNAL_ERROR: u32 = 8;

/// Callback return status: succeeded.
pub const VIBERDEN_CB_OK: u32 = 0;
/// Callback return status: guest memory fault populated in `out_fault`.
pub const VIBERDEN_CB_FAULT: u32 = 1;
/// Callback return status: Rust panic caught at FFI boundary.
pub const VIBERDEN_CB_PANIC: u32 = 2;

/// Memory access kind raw value: data read.
pub const VIBERDEN_MEM_ACCESS_READ: u32 = 1;
/// Memory access kind raw value: data write.
pub const VIBERDEN_MEM_ACCESS_WRITE: u32 = 2;
/// Memory access kind raw value: instruction fetch.
pub const VIBERDEN_MEM_ACCESS_EXECUTE: u32 = 3;

/// Memory fault kind raw value: unmapped virtual address.
pub const VIBERDEN_MEM_FAULT_UNMAPPED: u32 = 1;
/// Memory fault kind raw value: permission denied.
pub const VIBERDEN_MEM_FAULT_PERMISSION_DENIED: u32 = 2;
/// Memory fault kind raw value: alignment violation.
pub const VIBERDEN_MEM_FAULT_ALIGNMENT: u32 = 3;
/// Memory fault kind raw value: host arena / coherence failure.
pub const VIBERDEN_MEM_FAULT_HOST_ARENA_FAULT: u32 = 4;

/// Internal fault kind raw value: Rust panic caught at FFI callback boundary.
pub const VIBERDEN_INTERNAL_FAULT_FFI_CALLBACK_PANIC: u32 = 1;
/// Internal fault kind raw value: backend error.
pub const VIBERDEN_INTERNAL_FAULT_BACKEND_ERROR: u32 = 2;
/// Internal fault kind raw value: violated internal state invariant.
pub const VIBERDEN_INTERNAL_FAULT_INVALID_STATE: u32 = 3;

/// Halt kind raw value: `StepComplete`.
pub const VIBERDEN_HALT_STEP_COMPLETE: u32 = 1;
/// Halt kind raw value: `TicksExhausted`.
pub const VIBERDEN_HALT_TICKS_EXHAUSTED: u32 = 2;
/// Halt kind raw value: external interrupt (`UserDefined1`).
pub const VIBERDEN_HALT_EXTERNAL_INTERRUPT: u32 = 3;
/// Halt kind raw value: `Svc`.
pub const VIBERDEN_HALT_SVC: u32 = 4;
/// Halt kind raw value: `Breakpoint`.
pub const VIBERDEN_HALT_BREAKPOINT: u32 = 5;
/// Halt kind raw value: `UndefinedInstruction`.
pub const VIBERDEN_HALT_UNDEFINED_INSTRUCTION: u32 = 6;
/// Halt kind raw value: `UnsupportedInstruction`.
pub const VIBERDEN_HALT_UNSUPPORTED_INSTRUCTION: u32 = 7;
/// Halt kind raw value: `MemoryFault`.
pub const VIBERDEN_HALT_MEMORY_FAULT: u32 = 8;
/// Halt kind raw value: `InternalFault`.
pub const VIBERDEN_HALT_INTERNAL_FAULT: u32 = 9;
/// Halt kind raw value: the caller runs the next block itself ([`CONFIG_FLAG_INTERPRET_COLD_BLOCKS`]).
pub const VIBERDEN_HALT_COLD_BLOCK: u32 = 10;

/// Data cache operation raw value: `DC CISW`.
pub const VIBERDEN_DC_CLEAN_AND_INVALIDATE_BY_SET_WAY: u32 = 1;
/// Data cache operation raw value: `DC CIVAC`.
pub const VIBERDEN_DC_CLEAN_AND_INVALIDATE_BY_VA_TO_POC: u32 = 2;
/// Data cache operation raw value: `DC CSW`.
pub const VIBERDEN_DC_CLEAN_BY_SET_WAY: u32 = 3;
/// Data cache operation raw value: `DC CVAC`.
pub const VIBERDEN_DC_CLEAN_BY_VA_TO_POC: u32 = 4;
/// Data cache operation raw value: `DC CVAU`.
pub const VIBERDEN_DC_CLEAN_BY_VA_TO_POU: u32 = 5;
/// Data cache operation raw value: `DC CVAP`.
pub const VIBERDEN_DC_CLEAN_BY_VA_TO_POP: u32 = 6;
/// Data cache operation raw value: `DC ISW`.
pub const VIBERDEN_DC_INVALIDATE_BY_SET_WAY: u32 = 7;
/// Data cache operation raw value: `DC IVAC`.
pub const VIBERDEN_DC_INVALIDATE_BY_VA_TO_POC: u32 = 8;
/// Data cache operation raw value: `DC ZVA`.
pub const VIBERDEN_DC_ZERO_BY_VA: u32 = 9;

/// Instruction cache operation raw value: `IC IVAU`.
pub const VIBERDEN_IC_INVALIDATE_BY_VA_TO_POU: u32 = 1;
/// Instruction cache operation raw value: `IC IALLU`.
pub const VIBERDEN_IC_INVALIDATE_ALL_TO_POU: u32 = 2;
/// Instruction cache operation raw value: `IC IALLUIS`.
pub const VIBERDEN_IC_INVALIDATE_ALL_TO_POU_INNER_SHAREABLE: u32 = 3;

/// `ViberdenCpuConfig::config_flags` bit 0: hook `ISB`.
pub const CONFIG_FLAG_HOOK_ISB: u32 = 0x0000_0001;
/// `ViberdenCpuConfig::config_flags` bit 1: hook `DC *` operations (requires
/// `check_halt_on_memory_access == 1`).
pub const CONFIG_FLAG_HOOK_DATA_CACHE_OPS: u32 = 0x0000_0002;
/// `ViberdenCpuConfig::config_flags` bit 2: hook hint instructions.
pub const CONFIG_FLAG_HOOK_HINT_INSTRUCTIONS: u32 = 0x0000_0004;
/// `ViberdenCpuConfig::config_flags` bit 3: enable pointer authentication returns.
pub const CONFIG_FLAG_ENABLE_PAUTH_RETURNS: u32 = 0x0000_0008;
/// `ViberdenCpuConfig::config_flags` bit 4: define unpredictable behaviour.
pub const CONFIG_FLAG_DEFINE_UNPREDICTABLE_BEHAVIOUR: u32 = 0x0000_0010;
/// `ViberdenCpuConfig::config_flags` bit 5: allow unsafe optimizations (forbidden in `base`/`exact`).
pub const CONFIG_FLAG_ALLOW_UNSAFE_OPTIMIZATIONS: u32 = 0x0000_0020;
/// `ViberdenCpuConfig::config_flags` bit 6: disable IR optimizations (`no_optimizations`).
pub const CONFIG_FLAG_DISABLE_IR_OPTIMIZATIONS: u32 = 0x0000_0040;
/// `ViberdenCpuConfig::config_flags` bit 7: enable `RegAlloc` open-branch guard.
pub const CONFIG_FLAG_ENABLE_REGALLOC_BRANCH_GUARD: u32 = 0x0000_0080;
/// `ViberdenCpuConfig::config_flags` bit 8: enable fastmem exclusive access.
pub const CONFIG_FLAG_FASTMEM_EXCLUSIVE_ACCESS: u32 = 0x0000_0100;
/// `ViberdenCpuConfig::config_flags` bit 9: leave the blocks that ran only a few times to the caller
/// (A64 core of `dynarmic-fast`, without cycle counting).
pub const CONFIG_FLAG_INTERPRET_COLD_BLOCKS: u32 = 0x0000_0200;
/// Bitmask of all known `ViberdenCpuConfig::config_flags` bits (`0..=9`).
pub const CONFIG_FLAGS_ALL_KNOWN: u32 = 0x0000_03FF;

/// Dynamic library variant enforced under `PolicyBoundary::Process`.
#[repr(u32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum DynarmicImageKind {
    /// Conservative baseline `dynarmic-base` image.
    Base = 1,
    /// Optimized `dynarmic-fast` image.
    Fast = 2,
    /// Native ARM64 host backend image (reserved).
    Arm64 = 3,
}

impl DynarmicImageKind {
    /// Decodes a raw `u32` image kind, rejecting unknown values.
    #[must_use]
    pub const fn from_raw(raw: u32) -> Option<Self> {
        match raw {
            1 => Some(Self::Base),
            2 => Some(Self::Fast),
            3 => Some(Self::Arm64),
            _ => None,
        }
    }
}

impl fmt::Display for DynarmicImageKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Base => f.write_str("dynarmic-base"),
            Self::Fast => f.write_str("dynarmic-fast"),
            Self::Arm64 => f.write_str("dynarmic-arm64"),
        }
    }
}

/// Host JIT backend architecture reported for build/session telemetry.
#[repr(u32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum DynarmicBackendArch {
    /// `x86_64` host JIT backend.
    X86_64 = 1,
    /// `aarch64` host JIT backend.
    Aarch64 = 2,
}

impl DynarmicBackendArch {
    /// Decodes a raw `u32` backend architecture, rejecting unknown values.
    #[must_use]
    pub const fn from_raw(raw: u32) -> Option<Self> {
        match raw {
            1 => Some(Self::X86_64),
            2 => Some(Self::Aarch64),
            _ => None,
        }
    }
}

impl fmt::Display for DynarmicBackendArch {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::X86_64 => f.write_str("x86_64"),
            Self::Aarch64 => f.write_str("aarch64"),
        }
    }
}

/// Execution mode policy used to enforce mandatory safety flags at core creation (`R5`, `[D8]`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum CoreExecutionMode {
    /// Deterministic exact execution mode: requires `check_halt_on_memory_access == 1` for
    /// precise `fault_pc` reporting and `enable_cycle_counting == 1`.
    Exact,
    /// Differential verification mode (`verify-base` / `verify-fast`): requires
    /// `CONFIG_FLAG_ENABLE_REGALLOC_BRANCH_GUARD` even in release builds, plus
    /// `check_halt_on_memory_access == 1` (precise `fault_pc`) and `enable_cycle_counting == 1`.
    Verify,
    /// Performance-oriented fast execution mode: permits `check_halt_on_memory_access == 0`
    /// (when `CONFIG_FLAG_HOOK_DATA_CACHE_OPS` is unset) only under a relaxed policy where
    /// `fault_pc` points to the end of the JIT block instead of the faulting instruction (`[D8]`).
    Fast,
}

/// Fastmem fault-site handling mode (`ViberdenCpuConfig::fastmem_fault_site_mode`).
#[repr(u8)]
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Hash)]
pub enum FastmemFaultSiteMode {
    /// Recompile faulting fastmem sites (conservative default).
    #[default]
    Recompile = 0,
    /// Keep faulting fastmem sites.
    Keep = 1,
    /// Decide per fault cause.
    ByCause = 2,
}

impl FastmemFaultSiteMode {
    /// Decodes a raw `u8` fault-site mode, rejecting values `> 2`.
    #[must_use]
    pub const fn from_raw(raw: u8) -> Option<Self> {
        match raw {
            0 => Some(Self::Recompile),
            1 => Some(Self::Keep),
            2 => Some(Self::ByCause),
            _ => None,
        }
    }
}

/// Opaque C handle representing a single `Dynarmic::A64::Jit` instance.
#[repr(C)]
#[derive(Debug)]
pub struct ViberdenDynarmicHandle {
    _private: [u8; 0],
}

/// Opaque C handle representing a single `Dynarmic::A32::Jit` instance.
#[repr(C)]
#[derive(Debug)]
pub struct ViberdenDynarmicA32Handle {
    _private: [u8; 0],
}

/// Opaque C handle representing a shared `Dynarmic::ExclusiveMonitor` instance.
#[repr(C)]
#[derive(Debug)]
pub struct ViberdenExclusiveMonitorHandle {
    _private: [u8; 0],
}

/// 1. `ViberdenDynarmicAbiInfo` (128 bytes, align 8).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ViberdenDynarmicAbiInfo {
    /// Must equal [`VIBERDEN_DYNARMIC_ABI_VERSION`].
    pub abi_version: u32,
    /// Must equal `128`.
    pub struct_size: u32,
    /// Image variant (`1 = Base`, `2 = Fast`, `3 = Arm64`).
    pub image_kind: u32,
    /// Host backend architecture (`1 = x86_64`, `2 = aarch64`).
    pub backend_arch: u32,
    /// Must equal `80` (`size_of::<ViberdenCpuConfig>()`).
    pub config_struct_size: u32,
    /// Must equal `240` (`size_of::<ViberdenDynarmicCallbacks>()`).
    pub callbacks_struct_size: u32,
    /// Must equal `808` (`size_of::<ViberdenCpuContext>()`).
    pub context_struct_size: u32,
    /// Must equal `48` (`size_of::<ViberdenHaltInfo>()`).
    pub halt_info_struct_size: u32,
    /// Must equal `32` (`size_of::<ViberdenMemoryFaultOut>()`).
    pub memory_fault_out_struct_size: u32,
    /// Reserved for ABI v1 (`0`).
    pub flags: u32,
    /// Valid bits for `cpu_jit_off_mask` in this library image.
    pub supported_jit_off_mask: u64,
    /// Valid bits for `host_feature_mask` in this library image.
    pub supported_host_feature_mask: u64,
    /// NUL-padded UTF-8 build identifier (git SHA + C++ compiler).
    pub build_id: [u8; 64],
    /// Bitmask of known `CONFIG_FLAG_*` bits supported by this library image (`offset 120`).
    pub supported_config_flags: u32,
    /// Explicit zero padding (`offset 124`).
    pub reserved: u32,
}

impl Default for ViberdenDynarmicAbiInfo {
    fn default() -> Self {
        Self {
            abi_version: VIBERDEN_DYNARMIC_ABI_VERSION,
            struct_size: 128,
            image_kind: 0,
            backend_arch: 0,
            config_struct_size: 0,
            callbacks_struct_size: 0,
            context_struct_size: 0,
            halt_info_struct_size: 0,
            memory_fault_out_struct_size: 0,
            flags: 0,
            supported_jit_off_mask: 0,
            supported_host_feature_mask: 0,
            build_id: [0; 64],
            supported_config_flags: 0,
            reserved: 0,
        }
    }
}

/// 2. `ViberdenCpuContext` (808 bytes, align 8).
#[repr(C)]
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct ViberdenCpuContext {
    /// General-purpose registers `X0..X30`.
    pub x: [u64; 31],
    /// Stack pointer (`SP`).
    pub sp: u64,
    /// Program counter (`PC`).
    pub pc: u64,
    /// SIMD/FP registers `V0..V31` in little-endian `[lo, hi]` order.
    pub v: [[u64; 2]; 32],
    /// `TPIDR_EL0`.
    pub tpidr_el0: u64,
    /// `TPIDRRO_EL0`.
    pub tpidrro_el0: u64,
    /// Raw 32-bit `PSTATE`.
    pub pstate: u32,
    /// Raw 32-bit `FPCR`.
    pub fpcr: u32,
    /// Raw 32-bit `FPSR`.
    pub fpsr: u32,
    /// Explicit zero padding (`!= 0` rejected fail-closed).
    pub reserved: u32,
}

/// 2b. `ViberdenDynarmicA32AbiInfo` (16 bytes, align 4) — returned by optional A32 discovery symbol.
#[repr(C)]
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct ViberdenDynarmicA32AbiInfo {
    /// Must equal [`VIBERDEN_DYNARMIC_ABI_VERSION`].
    pub abi_version: u32,
    /// Must equal `16`.
    pub struct_size: u32,
    /// Must equal `344` (`size_of::<ViberdenCpuContextA32>()`).
    pub context_a32_struct_size: u32,
    /// Explicit zero padding (`!= 0` rejected fail-closed).
    pub reserved: u32,
}

/// 2c. `ViberdenCpuContextA32` (344 bytes, align 8).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ViberdenCpuContextA32 {
    /// General-purpose registers `R0..R15` (`R13=SP`, `R14=LR`, `R15=PC`).
    pub r: [u32; 16],
    /// VFP/NEON extension registers (`S0..S31` / `D0..D31` / `Q0..Q15`).
    pub ext_regs: [u32; 64],
    /// Raw 32-bit `CPSR`.
    pub cpsr: u32,
    /// Raw 32-bit `FPSCR`.
    pub fpscr: u32,
    /// CP15 `TPIDRURW` (`c13, c0, 2`).
    pub tpidr_urw: u32,
    /// CP15 `TPIDRURO` (`c13, c0, 3`).
    pub tpidr_uro: u32,
    /// Explicit zero padding (`!= 0` rejected fail-closed).
    pub reserved: u64,
}

impl Default for ViberdenCpuContextA32 {
    fn default() -> Self {
        Self {
            r: [0; 16],
            ext_regs: [0; 64],
            cpsr: 0x0000_0010,
            fpscr: 0,
            tpidr_urw: 0,
            tpidr_uro: 0,
            reserved: 0,
        }
    }
}

/// 3. `ViberdenMemoryFaultOut` (32 bytes, align 8).
#[repr(C)]
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct ViberdenMemoryFaultOut {
    /// Faulting guest virtual address.
    pub addr: u64,
    /// Access size in bytes.
    pub size: u64,
    /// Access kind (`1..=3`).
    pub access: u32,
    /// Fault kind (`1..=4`).
    pub kind: u32,
    /// Explicit zero padding (`!= 0` rejected fail-closed).
    pub reserved: u64,
}

/// 4. `ViberdenHaltInfo` (48 bytes, align 8).
#[repr(C)]
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct ViberdenHaltInfo {
    /// Halt classification (`1..=9`).
    pub kind: u32,
    /// 32-bit instruction word for `UndefinedInstruction` / `UnsupportedInstruction`.
    pub opcode: u32,
    /// Faulting instruction PC for `Breakpoint` / `Undefined` / `Unsupported` / `MemoryFault`.
    pub fault_pc: u64,
    /// Faulting guest memory address for `MemoryFault`.
    pub fault_addr: u64,
    /// Faulting access size for `MemoryFault`.
    pub fault_size: u64,
    /// Memory access kind (`1..=3`) for `MemoryFault`.
    pub memory_access: u32,
    /// Memory fault kind (`1..=4`) for `MemoryFault`.
    pub memory_fault_kind: u32,
    /// Internal fault kind (`1..=3`) for `InternalFault`.
    pub internal_fault_kind: u32,
    /// 16-bit immediate for `Svc` / `Breakpoint`.
    pub imm16: u16,
    /// Explicit zero padding (`!= 0` rejected fail-closed).
    pub reserved: u16,
}

/// 5. `ViberdenCpuConfig` (80 bytes, align 8).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ViberdenCpuConfig {
    /// Must equal [`VIBERDEN_DYNARMIC_ABI_VERSION`].
    pub abi_version: u32,
    /// Must equal `80`.
    pub struct_size: u32,
    /// Platform counter frequency in Hz (`!= 0`).
    pub cntfrq_el0: u32,
    /// Guest virtual address space width in bits (`12..=48`).
    pub address_space_bits: u32,
    /// Fastmem address space width in bits (`0` when `fastmem_arena_ptr` is null).
    pub fastmem_address_space_bits: u32,
    /// JIT code cache size in bytes.
    pub code_cache_size: u32,
    /// Virtual processor index (`< processor_count`).
    pub processor_id: u32,
    /// Total virtual processors (`1..=256`, must match monitor).
    pub processor_count: u32,
    /// Shared exclusive monitor handle (must be non-null).
    pub exclusive_monitor: *mut ViberdenExclusiveMonitorHandle,
    /// Optional fastmem arena base pointer (`null` disables fastmem).
    pub fastmem_arena_ptr: *mut c_void,
    /// Fastmem arena size in bytes (`0` if disabled, else exact power of two).
    pub fastmem_arena_size: u64,
    /// Bitmask of disabled JIT optimizations.
    pub cpu_jit_off_mask: u64,
    /// Bitmask of masked host CPU features.
    pub host_feature_mask: u64,
    /// `0` or `1`.
    pub enable_cycle_counting: u8,
    /// `0` or `1` (`[D8]` policy contract):
    /// - `Exact` and `Verify` modes require `1` so `EmitCheckMemoryAbort` rewinds `PC` to the
    ///   exact faulting instruction (`fault_pc` precise) and blocks subsequent stores in the block.
    /// - `Fast` mode permits `0` (when `CONFIG_FLAG_HOOK_DATA_CACHE_OPS` is not set) only under a
    ///   relaxed policy where `fault_pc` points to the end of the JIT block.
    /// - Required `1` in all modes when `CONFIG_FLAG_HOOK_DATA_CACHE_OPS` is set (`[B8]`).
    pub check_halt_on_memory_access: u8,
    /// `0` or `1`.
    pub detect_misaligned_vaddr: u8,
    /// `0 = Recompile`, `1 = Keep`, `2 = ByCause`.
    pub fastmem_fault_site_mode: u8,
    /// Closed bitmask of `CONFIG_FLAG_*` bits (`0..=9`).
    pub config_flags: u32,
}

/// Callback function pointer type for 8-bit guest memory reads.
pub type MemoryRead8Fn =
    unsafe extern "C" fn(*mut c_void, u64, *mut u8, *mut ViberdenMemoryFaultOut) -> u32;
/// Callback function pointer type for 16-bit guest memory reads.
pub type MemoryRead16Fn =
    unsafe extern "C" fn(*mut c_void, u64, *mut u16, *mut ViberdenMemoryFaultOut) -> u32;
/// Callback function pointer type for 32-bit guest memory reads and code fetches.
pub type MemoryRead32Fn =
    unsafe extern "C" fn(*mut c_void, u64, *mut u32, *mut ViberdenMemoryFaultOut) -> u32;
/// Callback function pointer type for 64-bit guest memory reads.
pub type MemoryRead64Fn =
    unsafe extern "C" fn(*mut c_void, u64, *mut u64, *mut ViberdenMemoryFaultOut) -> u32;
/// Callback function pointer type for 128-bit guest memory reads.
pub type MemoryRead128Fn =
    unsafe extern "C" fn(*mut c_void, u64, *mut u64, *mut u64, *mut ViberdenMemoryFaultOut) -> u32;
/// Callback function pointer type for 8-bit guest memory writes.
pub type MemoryWrite8Fn =
    unsafe extern "C" fn(*mut c_void, u64, u8, *mut ViberdenMemoryFaultOut) -> u32;
/// Callback function pointer type for 16-bit guest memory writes.
pub type MemoryWrite16Fn =
    unsafe extern "C" fn(*mut c_void, u64, u16, *mut ViberdenMemoryFaultOut) -> u32;
/// Callback function pointer type for 32-bit guest memory writes.
pub type MemoryWrite32Fn =
    unsafe extern "C" fn(*mut c_void, u64, u32, *mut ViberdenMemoryFaultOut) -> u32;
/// Callback function pointer type for 64-bit guest memory writes.
pub type MemoryWrite64Fn =
    unsafe extern "C" fn(*mut c_void, u64, u64, *mut ViberdenMemoryFaultOut) -> u32;
/// Callback function pointer type for 128-bit guest memory writes.
pub type MemoryWrite128Fn =
    unsafe extern "C" fn(*mut c_void, u64, u64, u64, *mut ViberdenMemoryFaultOut) -> u32;
/// Callback function pointer type for 8-bit exclusive stores.
pub type MemoryWriteExclusive8Fn =
    unsafe extern "C" fn(*mut c_void, u64, u8, u8, *mut u8, *mut ViberdenMemoryFaultOut) -> u32;
/// Callback function pointer type for 16-bit exclusive stores.
pub type MemoryWriteExclusive16Fn =
    unsafe extern "C" fn(*mut c_void, u64, u16, u16, *mut u8, *mut ViberdenMemoryFaultOut) -> u32;
/// Callback function pointer type for 32-bit exclusive stores.
pub type MemoryWriteExclusive32Fn =
    unsafe extern "C" fn(*mut c_void, u64, u32, u32, *mut u8, *mut ViberdenMemoryFaultOut) -> u32;
/// Callback function pointer type for 64-bit exclusive stores.
pub type MemoryWriteExclusive64Fn =
    unsafe extern "C" fn(*mut c_void, u64, u64, u64, *mut u8, *mut ViberdenMemoryFaultOut) -> u32;
/// Callback function pointer type for 128-bit exclusive stores.
pub type MemoryWriteExclusive128Fn = unsafe extern "C" fn(
    *mut c_void,
    u64,
    u64,
    u64,
    u64,
    u64,
    *mut u8,
    *mut ViberdenMemoryFaultOut,
) -> u32;
/// Callback function pointer type for `CLREX` / `ISB` notifications.
pub type VoidCallbackFn = unsafe extern "C" fn(*mut c_void) -> u32;
/// Callback function pointer type for read-only memory queries.
pub type IsReadOnlyMemoryFn = unsafe extern "C" fn(*mut c_void, u64, *mut u8) -> u32;
/// Callback function pointer type for `DC *` operations.
pub type DataCacheOpFn =
    unsafe extern "C" fn(*mut c_void, u32, u64, *mut ViberdenMemoryFaultOut) -> u32;
/// Callback function pointer type for `IC *` operations.
pub type InstructionCacheOpFn = unsafe extern "C" fn(*mut c_void, u32, u64) -> u32;
/// Callback function pointer type for `add_ticks`.
pub type AddTicksFn = unsafe extern "C" fn(*mut c_void, u64) -> u32;
/// Callback function pointer type for `get_ticks_remaining` and `get_cntpct`.
pub type QueryU64Fn = unsafe extern "C" fn(*mut c_void, *mut u64) -> u32;

/// 6. `ViberdenDynarmicCallbacks` (240 bytes, align 8; `8 + 29 * 8` bytes).
///
/// Function pointers are wrapped in `Option` so null pointers across FFI can be rejected
/// fail-closed by [`validate_callbacks`] while preserving the exact C ABI layout.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct ViberdenDynarmicCallbacks {
    /// Must equal [`VIBERDEN_DYNARMIC_ABI_VERSION`].
    pub abi_version: u32,
    /// Must equal `240`.
    pub struct_size: u32,
    /// 8-bit data read callback.
    pub memory_read_8: Option<MemoryRead8Fn>,
    /// 16-bit data read callback.
    pub memory_read_16: Option<MemoryRead16Fn>,
    /// 32-bit data read callback.
    pub memory_read_32: Option<MemoryRead32Fn>,
    /// 64-bit data read callback.
    pub memory_read_64: Option<MemoryRead64Fn>,
    /// 128-bit data read callback.
    pub memory_read_128: Option<MemoryRead128Fn>,
    /// 32-bit instruction fetch callback.
    pub memory_read_code: Option<MemoryRead32Fn>,
    /// 8-bit exclusive load callback.
    pub memory_read_exclusive_8: Option<MemoryRead8Fn>,
    /// 16-bit exclusive load callback.
    pub memory_read_exclusive_16: Option<MemoryRead16Fn>,
    /// 32-bit exclusive load callback.
    pub memory_read_exclusive_32: Option<MemoryRead32Fn>,
    /// 64-bit exclusive load callback.
    pub memory_read_exclusive_64: Option<MemoryRead64Fn>,
    /// 128-bit exclusive load callback.
    pub memory_read_exclusive_128: Option<MemoryRead128Fn>,
    /// 8-bit data write callback.
    pub memory_write_8: Option<MemoryWrite8Fn>,
    /// 16-bit data write callback.
    pub memory_write_16: Option<MemoryWrite16Fn>,
    /// 32-bit data write callback.
    pub memory_write_32: Option<MemoryWrite32Fn>,
    /// 64-bit data write callback.
    pub memory_write_64: Option<MemoryWrite64Fn>,
    /// 128-bit data write callback.
    pub memory_write_128: Option<MemoryWrite128Fn>,
    /// 8-bit exclusive store callback.
    pub memory_write_exclusive_8: Option<MemoryWriteExclusive8Fn>,
    /// 16-bit exclusive store callback.
    pub memory_write_exclusive_16: Option<MemoryWriteExclusive16Fn>,
    /// 32-bit exclusive store callback.
    pub memory_write_exclusive_32: Option<MemoryWriteExclusive32Fn>,
    /// 64-bit exclusive store callback.
    pub memory_write_exclusive_64: Option<MemoryWriteExclusive64Fn>,
    /// 128-bit exclusive store callback.
    pub memory_write_exclusive_128: Option<MemoryWriteExclusive128Fn>,
    /// Exclusive reservation clear (`CLREX`) callback.
    pub memory_clear_exclusive: Option<VoidCallbackFn>,
    /// Cold-path read-only memory hint callback.
    pub is_read_only_memory: Option<IsReadOnlyMemoryFn>,
    /// Data cache maintenance (`DC *`) callback.
    pub data_cache_op: Option<DataCacheOpFn>,
    /// Instruction cache maintenance (`IC *`) callback.
    pub instruction_cache_op: Option<InstructionCacheOpFn>,
    /// `ISB` barrier callback.
    pub isb_raised: Option<VoidCallbackFn>,
    /// Cycle consumption callback.
    pub add_ticks: Option<AddTicksFn>,
    /// Remaining tick budget query callback.
    pub get_ticks_remaining: Option<QueryU64Fn>,
    /// `CNTPCT_EL0` counter query callback.
    pub get_cntpct: Option<QueryU64Fn>,
}

// Compile-time layout assertions mirroring `include/viberden_dynarmic_v1.h`.
const _: () = {
    assert!(size_of::<ViberdenDynarmicAbiInfo>() == 128);
    assert!(align_of::<ViberdenDynarmicAbiInfo>() == 8);
    assert!(offset_of!(ViberdenDynarmicAbiInfo, abi_version) == 0);
    assert!(offset_of!(ViberdenDynarmicAbiInfo, struct_size) == 4);
    assert!(offset_of!(ViberdenDynarmicAbiInfo, image_kind) == 8);
    assert!(offset_of!(ViberdenDynarmicAbiInfo, backend_arch) == 12);
    assert!(offset_of!(ViberdenDynarmicAbiInfo, config_struct_size) == 16);
    assert!(offset_of!(ViberdenDynarmicAbiInfo, callbacks_struct_size) == 20);
    assert!(offset_of!(ViberdenDynarmicAbiInfo, context_struct_size) == 24);
    assert!(offset_of!(ViberdenDynarmicAbiInfo, halt_info_struct_size) == 28);
    assert!(offset_of!(ViberdenDynarmicAbiInfo, memory_fault_out_struct_size) == 32);
    assert!(offset_of!(ViberdenDynarmicAbiInfo, flags) == 36);
    assert!(offset_of!(ViberdenDynarmicAbiInfo, supported_jit_off_mask) == 40);
    assert!(offset_of!(ViberdenDynarmicAbiInfo, supported_host_feature_mask) == 48);
    assert!(offset_of!(ViberdenDynarmicAbiInfo, build_id) == 56);
    assert!(offset_of!(ViberdenDynarmicAbiInfo, supported_config_flags) == 120);
    assert!(offset_of!(ViberdenDynarmicAbiInfo, reserved) == 124);

    assert!(size_of::<ViberdenCpuContext>() == 808);
    assert!(align_of::<ViberdenCpuContext>() == 8);
    assert!(offset_of!(ViberdenCpuContext, x) == 0);
    assert!(offset_of!(ViberdenCpuContext, sp) == 248);
    assert!(offset_of!(ViberdenCpuContext, pc) == 256);
    assert!(offset_of!(ViberdenCpuContext, v) == 264);
    assert!(offset_of!(ViberdenCpuContext, tpidr_el0) == 776);
    assert!(offset_of!(ViberdenCpuContext, tpidrro_el0) == 784);
    assert!(offset_of!(ViberdenCpuContext, pstate) == 792);
    assert!(offset_of!(ViberdenCpuContext, fpcr) == 796);
    assert!(offset_of!(ViberdenCpuContext, fpsr) == 800);
    assert!(offset_of!(ViberdenCpuContext, reserved) == 804);

    assert!(size_of::<ViberdenDynarmicA32AbiInfo>() == 16);
    assert!(align_of::<ViberdenDynarmicA32AbiInfo>() == 4);
    assert!(offset_of!(ViberdenDynarmicA32AbiInfo, abi_version) == 0);
    assert!(offset_of!(ViberdenDynarmicA32AbiInfo, struct_size) == 4);
    assert!(offset_of!(ViberdenDynarmicA32AbiInfo, context_a32_struct_size) == 8);
    assert!(offset_of!(ViberdenDynarmicA32AbiInfo, reserved) == 12);

    assert!(size_of::<ViberdenCpuContextA32>() == 344);
    assert!(align_of::<ViberdenCpuContextA32>() == 8);
    assert!(offset_of!(ViberdenCpuContextA32, r) == 0);
    assert!(offset_of!(ViberdenCpuContextA32, ext_regs) == 64);
    assert!(offset_of!(ViberdenCpuContextA32, cpsr) == 320);
    assert!(offset_of!(ViberdenCpuContextA32, fpscr) == 324);
    assert!(offset_of!(ViberdenCpuContextA32, tpidr_urw) == 328);
    assert!(offset_of!(ViberdenCpuContextA32, tpidr_uro) == 332);
    assert!(offset_of!(ViberdenCpuContextA32, reserved) == 336);

    assert!(size_of::<ViberdenMemoryFaultOut>() == 32);
    assert!(align_of::<ViberdenMemoryFaultOut>() == 8);
    assert!(offset_of!(ViberdenMemoryFaultOut, addr) == 0);
    assert!(offset_of!(ViberdenMemoryFaultOut, size) == 8);
    assert!(offset_of!(ViberdenMemoryFaultOut, access) == 16);
    assert!(offset_of!(ViberdenMemoryFaultOut, kind) == 20);
    assert!(offset_of!(ViberdenMemoryFaultOut, reserved) == 24);

    assert!(size_of::<ViberdenHaltInfo>() == 48);
    assert!(align_of::<ViberdenHaltInfo>() == 8);
    assert!(offset_of!(ViberdenHaltInfo, kind) == 0);
    assert!(offset_of!(ViberdenHaltInfo, opcode) == 4);
    assert!(offset_of!(ViberdenHaltInfo, fault_pc) == 8);
    assert!(offset_of!(ViberdenHaltInfo, fault_addr) == 16);
    assert!(offset_of!(ViberdenHaltInfo, fault_size) == 24);
    assert!(offset_of!(ViberdenHaltInfo, memory_access) == 32);
    assert!(offset_of!(ViberdenHaltInfo, memory_fault_kind) == 36);
    assert!(offset_of!(ViberdenHaltInfo, internal_fault_kind) == 40);
    assert!(offset_of!(ViberdenHaltInfo, imm16) == 44);
    assert!(offset_of!(ViberdenHaltInfo, reserved) == 46);

    assert!(size_of::<ViberdenCpuConfig>() == 80);
    assert!(align_of::<ViberdenCpuConfig>() == 8);
    assert!(offset_of!(ViberdenCpuConfig, abi_version) == 0);
    assert!(offset_of!(ViberdenCpuConfig, struct_size) == 4);
    assert!(offset_of!(ViberdenCpuConfig, cntfrq_el0) == 8);
    assert!(offset_of!(ViberdenCpuConfig, address_space_bits) == 12);
    assert!(offset_of!(ViberdenCpuConfig, fastmem_address_space_bits) == 16);
    assert!(offset_of!(ViberdenCpuConfig, code_cache_size) == 20);
    assert!(offset_of!(ViberdenCpuConfig, processor_id) == 24);
    assert!(offset_of!(ViberdenCpuConfig, processor_count) == 28);
    assert!(offset_of!(ViberdenCpuConfig, exclusive_monitor) == 32);
    assert!(offset_of!(ViberdenCpuConfig, fastmem_arena_ptr) == 40);
    assert!(offset_of!(ViberdenCpuConfig, fastmem_arena_size) == 48);
    assert!(offset_of!(ViberdenCpuConfig, cpu_jit_off_mask) == 56);
    assert!(offset_of!(ViberdenCpuConfig, host_feature_mask) == 64);
    assert!(offset_of!(ViberdenCpuConfig, enable_cycle_counting) == 72);
    assert!(offset_of!(ViberdenCpuConfig, check_halt_on_memory_access) == 73);
    assert!(offset_of!(ViberdenCpuConfig, detect_misaligned_vaddr) == 74);
    assert!(offset_of!(ViberdenCpuConfig, fastmem_fault_site_mode) == 75);
    assert!(offset_of!(ViberdenCpuConfig, config_flags) == 76);

    assert!(size_of::<ViberdenDynarmicCallbacks>() == 240);
    assert!(align_of::<ViberdenDynarmicCallbacks>() == 8);
    assert!(offset_of!(ViberdenDynarmicCallbacks, abi_version) == 0);
    assert!(offset_of!(ViberdenDynarmicCallbacks, struct_size) == 4);
    assert!(offset_of!(ViberdenDynarmicCallbacks, memory_read_8) == 8);
    assert!(offset_of!(ViberdenDynarmicCallbacks, memory_read_16) == 16);
    assert!(offset_of!(ViberdenDynarmicCallbacks, memory_read_32) == 24);
    assert!(offset_of!(ViberdenDynarmicCallbacks, memory_read_64) == 32);
    assert!(offset_of!(ViberdenDynarmicCallbacks, memory_read_128) == 40);
    assert!(offset_of!(ViberdenDynarmicCallbacks, memory_read_code) == 48);
    assert!(offset_of!(ViberdenDynarmicCallbacks, memory_read_exclusive_8) == 56);
    assert!(offset_of!(ViberdenDynarmicCallbacks, memory_read_exclusive_16) == 64);
    assert!(offset_of!(ViberdenDynarmicCallbacks, memory_read_exclusive_32) == 72);
    assert!(offset_of!(ViberdenDynarmicCallbacks, memory_read_exclusive_64) == 80);
    assert!(offset_of!(ViberdenDynarmicCallbacks, memory_read_exclusive_128) == 88);
    assert!(offset_of!(ViberdenDynarmicCallbacks, memory_write_8) == 96);
    assert!(offset_of!(ViberdenDynarmicCallbacks, memory_write_16) == 104);
    assert!(offset_of!(ViberdenDynarmicCallbacks, memory_write_32) == 112);
    assert!(offset_of!(ViberdenDynarmicCallbacks, memory_write_64) == 120);
    assert!(offset_of!(ViberdenDynarmicCallbacks, memory_write_128) == 128);
    assert!(offset_of!(ViberdenDynarmicCallbacks, memory_write_exclusive_8) == 136);
    assert!(offset_of!(ViberdenDynarmicCallbacks, memory_write_exclusive_16) == 144);
    assert!(offset_of!(ViberdenDynarmicCallbacks, memory_write_exclusive_32) == 152);
    assert!(offset_of!(ViberdenDynarmicCallbacks, memory_write_exclusive_64) == 160);
    assert!(offset_of!(ViberdenDynarmicCallbacks, memory_write_exclusive_128) == 168);
    assert!(offset_of!(ViberdenDynarmicCallbacks, memory_clear_exclusive) == 176);
    assert!(offset_of!(ViberdenDynarmicCallbacks, is_read_only_memory) == 184);
    assert!(offset_of!(ViberdenDynarmicCallbacks, data_cache_op) == 192);
    assert!(offset_of!(ViberdenDynarmicCallbacks, instruction_cache_op) == 200);
    assert!(offset_of!(ViberdenDynarmicCallbacks, isb_raised) == 208);
    assert!(offset_of!(ViberdenDynarmicCallbacks, add_ticks) == 216);
    assert!(offset_of!(ViberdenDynarmicCallbacks, get_ticks_remaining) == 224);
    assert!(offset_of!(ViberdenDynarmicCallbacks, get_cntpct) == 232);
};

// Exported C ABI v1 function pointer typedefs (18 symbols).
/// `viberden_dynarmic_abi_info` symbol signature.
pub type AbiInfoFn = unsafe extern "C" fn(*mut ViberdenDynarmicAbiInfo) -> u32;
/// `viberden_dynarmic_opt_bit_by_name` symbol signature.
pub type OptBitByNameFn = unsafe extern "C" fn(*const c_char) -> i32;
/// `viberden_dynarmic_monitor_create` symbol signature.
pub type MonitorCreateFn =
    unsafe extern "C" fn(u32, *mut *mut ViberdenExclusiveMonitorHandle) -> u32;
/// `viberden_dynarmic_monitor_destroy` symbol signature.
pub type MonitorDestroyFn = unsafe extern "C" fn(*mut ViberdenExclusiveMonitorHandle);
/// `viberden_dynarmic_monitor_clear` symbol signature.
pub type MonitorClearFn = unsafe extern "C" fn(*mut ViberdenExclusiveMonitorHandle) -> u32;
/// `viberden_dynarmic_monitor_clear_processor` symbol signature.
pub type MonitorClearProcessorFn =
    unsafe extern "C" fn(*mut ViberdenExclusiveMonitorHandle, u32) -> u32;
/// `viberden_dynarmic_create` symbol signature.
pub type CoreCreateFn = unsafe extern "C" fn(
    *const ViberdenCpuConfig,
    *const ViberdenDynarmicCallbacks,
    *mut *mut ViberdenDynarmicHandle,
) -> u32;
/// `viberden_dynarmic_create_with_page_table` symbol signature (optional additive export).
pub type CoreCreateWithPageTableFn = unsafe extern "C" fn(
    *const ViberdenCpuConfig,
    *const ViberdenDynarmicCallbacks,
    *mut *mut c_void,
    *mut *mut ViberdenDynarmicHandle,
) -> u32;
/// `viberden_dynarmic_create_with_fastmem_tables` symbol signature (optional additive export).
pub type CoreCreateWithFastmemTablesFn = unsafe extern "C" fn(
    *const ViberdenCpuConfig,
    *const ViberdenDynarmicCallbacks,
    *mut *mut c_void,
    *mut u64,
    usize,
    *mut *mut ViberdenDynarmicHandle,
) -> u32;
/// `viberden_dynarmic_destroy` symbol signature.
pub type CoreDestroyFn = unsafe extern "C" fn(*mut ViberdenDynarmicHandle);
/// `viberden_dynarmic_run` symbol signature.
pub type CoreRunFn =
    unsafe extern "C" fn(*mut ViberdenDynarmicHandle, *mut c_void, *mut ViberdenHaltInfo) -> u32;
/// `viberden_dynarmic_step` symbol signature.
pub type CoreStepFn =
    unsafe extern "C" fn(*mut ViberdenDynarmicHandle, *mut c_void, *mut ViberdenHaltInfo) -> u32;
/// `viberden_dynarmic_halt_execution` symbol signature.
pub type CoreHaltExecutionFn = unsafe extern "C" fn(*mut ViberdenDynarmicHandle) -> u32;
/// `viberden_dynarmic_clear_halt` symbol signature.
pub type CoreClearHaltFn = unsafe extern "C" fn(*mut ViberdenDynarmicHandle) -> u32;
/// `viberden_dynarmic_get_context` symbol signature.
pub type CoreGetContextFn =
    unsafe extern "C" fn(*const ViberdenDynarmicHandle, *mut ViberdenCpuContext) -> u32;
/// `viberden_dynarmic_set_context` symbol signature.
pub type CoreSetContextFn =
    unsafe extern "C" fn(*mut ViberdenDynarmicHandle, *const ViberdenCpuContext) -> u32;
/// `viberden_dynarmic_set_tpidrro_el0` symbol signature.
pub type CoreSetTpidrroEl0Fn = unsafe extern "C" fn(*mut ViberdenDynarmicHandle, u64) -> u32;
/// `viberden_dynarmic_invalidate_cache_range` symbol signature.
pub type CoreInvalidateCacheRangeFn =
    unsafe extern "C" fn(*mut ViberdenDynarmicHandle, u64, u64) -> u32;
/// `viberden_dynarmic_clear_cache` symbol signature.
pub type CoreClearCacheFn = unsafe extern "C" fn(*mut ViberdenDynarmicHandle) -> u32;
/// `viberden_dynarmic_clear_exclusive_state` symbol signature.
pub type CoreClearExclusiveStateFn = unsafe extern "C" fn(*mut ViberdenDynarmicHandle) -> u32;

// Optional additive A32 C ABI v1 function pointer typedefs (13 symbols).
/// `viberden_dynarmic_a32_query_abi` symbol signature.
pub type A32QueryAbiFn = unsafe extern "C" fn(*mut ViberdenDynarmicA32AbiInfo) -> u32;
/// `viberden_dynarmic_a32_create` symbol signature.
pub type CoreA32CreateFn = unsafe extern "C" fn(
    *const ViberdenCpuConfig,
    *const ViberdenDynarmicCallbacks,
    usize,
    *mut *mut ViberdenDynarmicA32Handle,
) -> u32;
/// `viberden_dynarmic_a32_create_with_fastmem_tables` symbol signature (optional additive export).
pub type CoreA32CreateWithFastmemTablesFn = unsafe extern "C" fn(
    *const ViberdenCpuConfig,
    *const ViberdenDynarmicCallbacks,
    *mut *mut c_void,
    *mut u64,
    usize,
    usize,
    *mut *mut ViberdenDynarmicA32Handle,
) -> u32;
/// `viberden_dynarmic_a32_destroy` symbol signature.
pub type CoreA32DestroyFn = unsafe extern "C" fn(*mut ViberdenDynarmicA32Handle);
/// `viberden_dynarmic_a32_run` symbol signature.
pub type CoreA32RunFn =
    unsafe extern "C" fn(*mut ViberdenDynarmicA32Handle, *mut c_void, *mut ViberdenHaltInfo) -> u32;
/// `viberden_dynarmic_a32_step` symbol signature.
pub type CoreA32StepFn =
    unsafe extern "C" fn(*mut ViberdenDynarmicA32Handle, *mut c_void, *mut ViberdenHaltInfo) -> u32;
/// `viberden_dynarmic_a32_halt_execution` symbol signature.
pub type CoreA32HaltExecutionFn = unsafe extern "C" fn(*mut ViberdenDynarmicA32Handle) -> u32;
/// `viberden_dynarmic_a32_clear_halt` symbol signature.
pub type CoreA32ClearHaltFn = unsafe extern "C" fn(*mut ViberdenDynarmicA32Handle) -> u32;
/// `viberden_dynarmic_a32_get_context` symbol signature.
pub type CoreA32GetContextFn = unsafe extern "C" fn(
    *const ViberdenDynarmicA32Handle,
    usize,
    *mut ViberdenCpuContextA32,
) -> u32;
/// `viberden_dynarmic_a32_set_context` symbol signature.
pub type CoreA32SetContextFn = unsafe extern "C" fn(
    *mut ViberdenDynarmicA32Handle,
    usize,
    *const ViberdenCpuContextA32,
) -> u32;
/// `viberden_dynarmic_a32_set_tpidruro` symbol signature.
pub type CoreA32SetTpidruroFn = unsafe extern "C" fn(*mut ViberdenDynarmicA32Handle, u32) -> u32;
/// `viberden_dynarmic_a32_invalidate_cache_range` symbol signature.
pub type CoreA32InvalidateCacheRangeFn =
    unsafe extern "C" fn(*mut ViberdenDynarmicA32Handle, u32, u32) -> u32;
/// `viberden_dynarmic_a32_clear_cache` symbol signature.
pub type CoreA32ClearCacheFn = unsafe extern "C" fn(*mut ViberdenDynarmicA32Handle) -> u32;
/// `viberden_dynarmic_a32_clear_exclusive_state` symbol signature.
pub type CoreA32ClearExclusiveStateFn = unsafe extern "C" fn(*mut ViberdenDynarmicA32Handle) -> u32;

/// Additive 12-symbol A32 vtable resolved when `ABI_FLAG_SUPPORTS_A32` is advertised.
#[derive(Debug, Clone, Copy)]
pub struct ViberdenDynarmicA32Vtable {
    /// `viberden_dynarmic_a32_create`.
    pub create: CoreA32CreateFn,
    /// Optional `viberden_dynarmic_a32_create_with_fastmem_tables`.
    pub create_with_fastmem_tables: Option<CoreA32CreateWithFastmemTablesFn>,
    /// `viberden_dynarmic_a32_destroy`.
    pub destroy: CoreA32DestroyFn,
    /// `viberden_dynarmic_a32_run`.
    pub run: CoreA32RunFn,
    /// `viberden_dynarmic_a32_step`.
    pub step: CoreA32StepFn,
    /// `viberden_dynarmic_a32_halt_execution`.
    pub halt_execution: CoreA32HaltExecutionFn,
    /// `viberden_dynarmic_a32_clear_halt`.
    pub clear_halt: CoreA32ClearHaltFn,
    /// `viberden_dynarmic_a32_get_context`.
    pub get_context: CoreA32GetContextFn,
    /// `viberden_dynarmic_a32_set_context`.
    pub set_context: CoreA32SetContextFn,
    /// `viberden_dynarmic_a32_set_tpidruro`.
    pub set_tpidruro: CoreA32SetTpidruroFn,
    /// `viberden_dynarmic_a32_invalidate_cache_range`.
    pub invalidate_cache_range: CoreA32InvalidateCacheRangeFn,
    /// `viberden_dynarmic_a32_clear_cache`.
    pub clear_cache: CoreA32ClearCacheFn,
    /// `viberden_dynarmic_a32_clear_exclusive_state`.
    pub clear_exclusive_state: CoreA32ClearExclusiveStateFn,
}

/// What a core did instead of running translated code (C ABI v1, 40 bytes).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct ViberdenCodeStats {
    /// Returns with [`VIBERDEN_HALT_COLD_BLOCK`].
    pub cold_stops: u64,
    /// Runs of blocks by the caller.
    pub cold_runs: u64,
    /// Blocks translated.
    pub translations: u64,
    /// Time of all translations.
    pub translation_ns: u64,
    /// Time of the longest one.
    pub longest_translation_ns: u64,
}

const _: () = assert!(size_of::<ViberdenCodeStats>() == 40);

/// `ViberdenJitBlockEntry` — 32-byte compiled block descriptor returned by
/// `viberden_dynarmic_dump_block_map`.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct ViberdenJitBlockEntry {
    /// Host entrypoint address inside the core's JIT code cache.
    pub host_addr: u64,
    /// Guest A64 starting PC.
    pub guest_pc: u64,
    /// Emitted x86-64 machine code size in bytes.
    pub host_size: u32,
    /// Number of emitted fastmem access sites (`recompile=1`).
    pub fastmem_sites: u32,
    /// Number of emitted page-table access sites (`recompile=0`).
    pub page_table_sites: u32,
    /// Reserved padding (always 0).
    pub reserved: u32,
}

const _: () = assert!(size_of::<ViberdenJitBlockEntry>() == 32);

/// Optional `viberden_dynarmic_dump_block_map(handle, out_entries, capacity, out_count)`.
pub type DumpBlockMapFn = unsafe extern "C" fn(
    *const ViberdenDynarmicHandle,
    *mut ViberdenJitBlockEntry,
    u32,
    *mut u32,
) -> u32;

/// `ViberdenExclusiveStoreFn(store_data, expected_lo, expected_hi)`: makes the store and returns 1 if
/// memory held that value.
pub type ExclusiveStoreFn = unsafe extern "C" fn(*mut c_void, u64, u64) -> u32;

/// The functions of an image that leaves cold blocks to the caller
/// ([`CONFIG_FLAG_INTERPRET_COLD_BLOCKS`]).
#[derive(Debug, Clone, Copy)]
pub struct ColdBlockVtable {
    /// `viberden_dynarmic_enter_cold_block(handle, pc, fpcr, translate)`.
    pub enter: unsafe extern "C" fn(*mut ViberdenDynarmicHandle, u64, u32, u32) -> u32,
    /// `viberden_dynarmic_mark_exclusive(handle, vaddr)`.
    pub mark_exclusive: unsafe extern "C" fn(*mut ViberdenDynarmicHandle, u64) -> u32,
    /// `viberden_dynarmic_keep_exclusive(handle, lo, hi)`.
    pub keep_exclusive: unsafe extern "C" fn(*mut ViberdenDynarmicHandle, u64, u64) -> u32,
    /// `viberden_dynarmic_store_exclusive(handle, vaddr, store, store_data)`.
    pub store_exclusive: unsafe extern "C" fn(
        *mut ViberdenDynarmicHandle,
        u64,
        ExclusiveStoreFn,
        *mut c_void,
    ) -> u32,
    /// `viberden_dynarmic_code_stats(handle, out_stats)`.
    pub code_stats:
        unsafe extern "C" fn(*const ViberdenDynarmicHandle, *mut ViberdenCodeStats) -> u32,
    /// `viberden_dynarmic_translate_ahead(handle, call_user_data, blocks, count, budget_ns)`.
    pub translate_ahead:
        unsafe extern "C" fn(*mut ViberdenDynarmicHandle, *mut c_void, *const u64, u32, u64) -> u32,
    /// `viberden_dynarmic_translated_blocks(handle, out_blocks, capacity, out_count)`.
    pub translated_blocks: ListBlocksFn,
    /// `viberden_dynarmic_watch_runs(handle, on)`.
    pub watch_runs: unsafe extern "C" fn(*mut ViberdenDynarmicHandle, u32) -> u32,
    /// `viberden_dynarmic_run_blocks(handle, out_blocks, capacity, out_count)`.
    pub run_blocks: ListBlocksFn,
}

/// Writes up to `capacity` blocks to `out_blocks`, unless it is null, and how many there are to
/// `out_count`.
pub type ListBlocksFn =
    unsafe extern "C" fn(*const ViberdenDynarmicHandle, *mut u64, u32, *mut u32) -> u32;

/// `VIBERDEN_AHEAD_FAILED`.
pub const AHEAD_FAILED: u32 = u32::MAX;

/// Complete 18-symbol vtable resolved from a `dynarmic-base` or `dynarmic-fast` library.
#[derive(Debug, Clone, Copy)]
pub struct ViberdenDynarmicVtable {
    /// `viberden_dynarmic_abi_info`.
    pub abi_info: AbiInfoFn,
    /// `viberden_dynarmic_opt_bit_by_name`.
    pub opt_bit_by_name: OptBitByNameFn,
    /// `viberden_dynarmic_monitor_create`.
    pub monitor_create: MonitorCreateFn,
    /// `viberden_dynarmic_monitor_destroy`.
    pub monitor_destroy: MonitorDestroyFn,
    /// `viberden_dynarmic_monitor_clear`.
    pub monitor_clear: MonitorClearFn,
    /// `viberden_dynarmic_monitor_clear_processor`.
    pub monitor_clear_processor: MonitorClearProcessorFn,
    /// `viberden_dynarmic_create`.
    pub create: CoreCreateFn,
    /// Optional `viberden_dynarmic_create_with_page_table`.
    pub create_with_page_table: Option<CoreCreateWithPageTableFn>,
    /// Optional `viberden_dynarmic_create_with_fastmem_tables`.
    pub create_with_fastmem_tables: Option<CoreCreateWithFastmemTablesFn>,
    /// Optional `viberden_dynarmic_dump_block_map` (`dynarmic-fast` diagnostic export).
    pub dump_block_map: Option<DumpBlockMapFn>,
    /// `viberden_dynarmic_destroy`.
    pub destroy: CoreDestroyFn,
    /// `viberden_dynarmic_run`.
    pub run: CoreRunFn,
    /// `viberden_dynarmic_step`.
    pub step: CoreStepFn,
    /// `viberden_dynarmic_halt_execution`.
    pub halt_execution: CoreHaltExecutionFn,
    /// `viberden_dynarmic_clear_halt`.
    pub clear_halt: CoreClearHaltFn,
    /// `viberden_dynarmic_get_context`.
    pub get_context: CoreGetContextFn,
    /// `viberden_dynarmic_set_context`.
    pub set_context: CoreSetContextFn,
    /// `viberden_dynarmic_set_tpidrro_el0`.
    pub set_tpidrro_el0: CoreSetTpidrroEl0Fn,
    /// `viberden_dynarmic_invalidate_cache_range`.
    pub invalidate_cache_range: CoreInvalidateCacheRangeFn,
    /// `viberden_dynarmic_clear_cache`.
    pub clear_cache: CoreClearCacheFn,
    /// `viberden_dynarmic_clear_exclusive_state`.
    pub clear_exclusive_state: CoreClearExclusiveStateFn,
    /// Only `dynarmic-fast` has these.
    pub cold_blocks: Option<ColdBlockVtable>,
}

/// Fail-closed validation error returned by [`validate_abi_info`], [`validate_cpu_config`], and
/// [`validate_callbacks`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum AbiValidationError {
    /// `abi_version` did not match [`VIBERDEN_DYNARMIC_ABI_VERSION`].
    AbiVersionMismatch {
        /// Expected ABI version.
        expected: u32,
        /// Observed ABI version.
        actual: u32,
    },
    /// A reported `struct_size` did not match the Rust `#[repr(C)]` layout.
    StructSizeMismatch {
        /// Struct field name.
        struct_name: &'static str,
        /// Expected size in bytes.
        expected: u32,
        /// Observed size in bytes.
        actual: u32,
    },
    /// Library `image_kind` did not match the requested variant.
    ImageKindMismatch {
        /// Requested image variant.
        expected: DynarmicImageKind,
        /// Raw `image_kind` reported by the library.
        actual: u32,
    },
    /// Unknown `backend_arch` value in `ViberdenDynarmicAbiInfo`.
    UnknownBackendArch {
        /// Raw `backend_arch` value.
        actual: u32,
    },
    /// Non-zero reserved field or flags in `ViberdenDynarmicAbiInfo`.
    NonZeroReserved {
        /// Name of the non-zero reserved field.
        field: &'static str,
    },
    /// Invalid configuration field or invariant violation (`[B3]`, `[B6]`, `[B8]`, `[D2]`).
    InvalidConfig {
        /// Static diagnostic reason.
        reason: &'static str,
    },
    /// One of the 29 mandatory callbacks in `ViberdenDynarmicCallbacks` was null.
    NullCallback {
        /// Name of the missing callback field.
        name: &'static str,
    },
}

impl fmt::Display for AbiValidationError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::AbiVersionMismatch { expected, actual } => {
                write!(f, "ABI version mismatch: expected {expected}, got {actual}")
            }
            Self::StructSizeMismatch {
                struct_name,
                expected,
                actual,
            } => {
                write!(
                    f,
                    "struct size mismatch for {struct_name}: expected {expected} B, got {actual} B"
                )
            }
            Self::ImageKindMismatch { expected, actual } => {
                write!(
                    f,
                    "image kind mismatch: expected {expected}, got raw {actual}"
                )
            }
            Self::UnknownBackendArch { actual } => {
                write!(f, "unknown backend_arch value: {actual}")
            }
            Self::NonZeroReserved { field } => {
                write!(f, "non-zero reserved field: {field}")
            }
            Self::InvalidConfig { reason } => {
                write!(f, "invalid CPU config: {reason}")
            }
            Self::NullCallback { name } => {
                write!(f, "null mandatory callback: {name}")
            }
        }
    }
}

impl Error for AbiValidationError {}

/// Validates `ViberdenDynarmicAbiInfo` against ABI v1 and the requested `expected_kind`.
pub fn validate_abi_info(
    info: &ViberdenDynarmicAbiInfo,
    expected_kind: DynarmicImageKind,
) -> Result<DynarmicBackendArch, AbiValidationError> {
    if info.abi_version != VIBERDEN_DYNARMIC_ABI_VERSION {
        return Err(AbiValidationError::AbiVersionMismatch {
            expected: VIBERDEN_DYNARMIC_ABI_VERSION,
            actual: info.abi_version,
        });
    }

    let size_checks = [
        ("ViberdenDynarmicAbiInfo", 128_u32, info.struct_size),
        ("ViberdenCpuConfig", 80_u32, info.config_struct_size),
        (
            "ViberdenDynarmicCallbacks",
            240_u32,
            info.callbacks_struct_size,
        ),
        ("ViberdenCpuContext", 808_u32, info.context_struct_size),
        ("ViberdenHaltInfo", 48_u32, info.halt_info_struct_size),
        (
            "ViberdenMemoryFaultOut",
            32_u32,
            info.memory_fault_out_struct_size,
        ),
    ];
    for (struct_name, expected, actual) in size_checks {
        if actual != expected {
            return Err(AbiValidationError::StructSizeMismatch {
                struct_name,
                expected,
                actual,
            });
        }
    }

    if info.image_kind != expected_kind as u32 {
        return Err(AbiValidationError::ImageKindMismatch {
            expected: expected_kind,
            actual: info.image_kind,
        });
    }

    let arch = DynarmicBackendArch::from_raw(info.backend_arch).ok_or(
        AbiValidationError::UnknownBackendArch {
            actual: info.backend_arch,
        },
    )?;

    if info.flags != 0 {
        return Err(AbiValidationError::NonZeroReserved { field: "flags" });
    }
    if (info.supported_config_flags & !CONFIG_FLAGS_ALL_KNOWN) != 0 {
        return Err(AbiValidationError::InvalidConfig {
            reason: "supported_config_flags contains unknown bits",
        });
    }
    if info.reserved != 0 {
        return Err(AbiValidationError::NonZeroReserved { field: "reserved" });
    }

    Ok(arch)
}

/// Validates `ViberdenDynarmicA32AbiInfo` returned by the optional `viberden_dynarmic_a32_query_abi`
/// discovery symbol (`#250 [B1]`).
pub fn validate_a32_abi_info(info: &ViberdenDynarmicA32AbiInfo) -> Result<(), AbiValidationError> {
    if info.abi_version != VIBERDEN_DYNARMIC_ABI_VERSION {
        return Err(AbiValidationError::AbiVersionMismatch {
            expected: VIBERDEN_DYNARMIC_ABI_VERSION,
            actual: info.abi_version,
        });
    }
    if info.struct_size != 16 {
        return Err(AbiValidationError::StructSizeMismatch {
            struct_name: "ViberdenDynarmicA32AbiInfo",
            expected: 16,
            actual: info.struct_size,
        });
    }
    if info.context_a32_struct_size != 344 {
        return Err(AbiValidationError::StructSizeMismatch {
            struct_name: "ViberdenCpuContextA32",
            expected: 344,
            actual: info.context_a32_struct_size,
        });
    }
    if info.reserved != 0 {
        return Err(AbiValidationError::NonZeroReserved { field: "reserved" });
    }
    Ok(())
}

const fn requires_regalloc_branch_guard(debug_build: bool, mode: CoreExecutionMode) -> bool {
    debug_build || matches!(mode, CoreExecutionMode::Verify)
}

/// Validates `ViberdenCpuConfig` fail-closed against `abi_info`, the shared monitor's processor
/// count (`[D2]`), the loaded image's `abi_info.supported_config_flags`, and `mode` (`R5`, `[B6]`,
/// `[B8]`).
pub fn validate_cpu_config(
    config: &ViberdenCpuConfig,
    abi_info: &ViberdenDynarmicAbiInfo,
    monitor_processor_count: u32,
    mode: CoreExecutionMode,
) -> Result<(), AbiValidationError> {
    if config.abi_version != VIBERDEN_DYNARMIC_ABI_VERSION {
        return Err(AbiValidationError::AbiVersionMismatch {
            expected: VIBERDEN_DYNARMIC_ABI_VERSION,
            actual: config.abi_version,
        });
    }
    if config.struct_size != 80 {
        return Err(AbiValidationError::StructSizeMismatch {
            struct_name: "ViberdenCpuConfig",
            expected: 80,
            actual: config.struct_size,
        });
    }
    if config.cntfrq_el0 == 0 {
        return Err(AbiValidationError::InvalidConfig {
            reason: "cntfrq_el0 must be non-zero",
        });
    }
    if !(MIN_ADDRESS_SPACE_BITS..=MAX_ADDRESS_SPACE_BITS).contains(&config.address_space_bits) {
        return Err(AbiValidationError::InvalidConfig {
            reason: "address_space_bits must be in 12..=48",
        });
    }

    let max_code_cache = match DynarmicBackendArch::from_raw(abi_info.backend_arch) {
        Some(DynarmicBackendArch::Aarch64) => MAX_CODE_CACHE_SIZE_ARM64,
        Some(DynarmicBackendArch::X86_64) => MAX_CODE_CACHE_SIZE_X64,
        None => {
            return Err(AbiValidationError::UnknownBackendArch {
                actual: abi_info.backend_arch,
            });
        }
    };
    if !(MIN_CODE_CACHE_SIZE..=max_code_cache).contains(&config.code_cache_size) {
        return Err(AbiValidationError::InvalidConfig {
            reason: "code_cache_size out of range",
        });
    }

    if config.processor_count == 0 || config.processor_count > MAX_PROCESSOR_COUNT {
        return Err(AbiValidationError::InvalidConfig {
            reason: "processor_count must be in 1..=256",
        });
    }
    if config.processor_count != monitor_processor_count {
        return Err(AbiValidationError::InvalidConfig {
            reason: "processor_count does not match exclusive monitor processor count",
        });
    }
    if config.processor_id >= monitor_processor_count {
        return Err(AbiValidationError::InvalidConfig {
            reason: "processor_id must be < monitor processor_count",
        });
    }
    if config.exclusive_monitor.is_null() {
        return Err(AbiValidationError::InvalidConfig {
            reason: "exclusive_monitor must be non-null",
        });
    }

    validate_fastmem_config(config)?;

    if (config.cpu_jit_off_mask & !abi_info.supported_jit_off_mask) != 0 {
        return Err(AbiValidationError::InvalidConfig {
            reason: "cpu_jit_off_mask contains unsupported bits",
        });
    }
    if (config.host_feature_mask & !abi_info.supported_host_feature_mask) != 0 {
        return Err(AbiValidationError::InvalidConfig {
            reason: "host_feature_mask contains unsupported bits",
        });
    }
    if config.enable_cycle_counting > 1
        || config.check_halt_on_memory_access > 1
        || config.detect_misaligned_vaddr > 1
    {
        return Err(AbiValidationError::InvalidConfig {
            reason: "boolean config flags must be 0 or 1",
        });
    }
    if FastmemFaultSiteMode::from_raw(config.fastmem_fault_site_mode).is_none() {
        return Err(AbiValidationError::InvalidConfig {
            reason: "fastmem_fault_site_mode must be 0, 1, or 2",
        });
    }

    validate_config_flags(config, abi_info, mode)
}

fn validate_config_flags(
    config: &ViberdenCpuConfig,
    abi_info: &ViberdenDynarmicAbiInfo,
    mode: CoreExecutionMode,
) -> Result<(), AbiValidationError> {
    if (config.config_flags & !CONFIG_FLAGS_ALL_KNOWN) != 0 {
        return Err(AbiValidationError::InvalidConfig {
            reason: "config_flags contains unknown bits",
        });
    }
    if (abi_info.image_kind == DynarmicImageKind::Base as u32
        || matches!(mode, CoreExecutionMode::Exact))
        && (config.config_flags & CONFIG_FLAG_ALLOW_UNSAFE_OPTIMIZATIONS) != 0
    {
        return Err(AbiValidationError::InvalidConfig {
            reason: "ALLOW_UNSAFE_OPTIMIZATIONS is forbidden on dynarmic-base and Exact mode",
        });
    }
    if requires_regalloc_branch_guard(cfg!(debug_assertions), mode) {
        if (config.config_flags & CONFIG_FLAG_ENABLE_REGALLOC_BRANCH_GUARD) == 0 {
            return Err(AbiValidationError::InvalidConfig {
                reason: "ENABLE_REGALLOC_BRANCH_GUARD is required in debug and verify builds",
            });
        }
        if (abi_info.supported_config_flags & CONFIG_FLAG_ENABLE_REGALLOC_BRANCH_GUARD) == 0 {
            return Err(AbiValidationError::InvalidConfig {
                reason: "image does not support mandatory ENABLE_REGALLOC_BRANCH_GUARD",
            });
        }
    }
    if (config.config_flags & !abi_info.supported_config_flags) != 0 {
        return Err(AbiValidationError::InvalidConfig {
            reason: "config_flags requests an unsupported mandatory flag",
        });
    }
    if (config.config_flags & CONFIG_FLAG_INTERPRET_COLD_BLOCKS) != 0
        && config.enable_cycle_counting != 0
    {
        return Err(AbiValidationError::InvalidConfig {
            reason: "INTERPRET_COLD_BLOCKS requires enable_cycle_counting == 0",
        });
    }
    if (config.config_flags & CONFIG_FLAG_HOOK_DATA_CACHE_OPS) != 0
        && config.check_halt_on_memory_access == 0
    {
        return Err(AbiValidationError::InvalidConfig {
            reason: "HOOK_DATA_CACHE_OPS requires check_halt_on_memory_access == 1",
        });
    }
    if matches!(mode, CoreExecutionMode::Exact | CoreExecutionMode::Verify) {
        if config.check_halt_on_memory_access == 0 {
            return Err(AbiValidationError::InvalidConfig {
                reason: "Exact and Verify modes require check_halt_on_memory_access == 1",
            });
        }
        if config.enable_cycle_counting == 0 {
            return Err(AbiValidationError::InvalidConfig {
                reason: "Exact and Verify modes require enable_cycle_counting == 1",
            });
        }
    }
    if (config.config_flags & CONFIG_FLAG_FASTMEM_EXCLUSIVE_ACCESS) != 0 {
        if config.fastmem_arena_ptr.is_null() {
            return Err(AbiValidationError::InvalidConfig {
                reason: "FASTMEM_EXCLUSIVE_ACCESS requires a valid non-null fastmem_arena_ptr",
            });
        }
        if matches!(mode, CoreExecutionMode::Exact | CoreExecutionMode::Verify) {
            return Err(AbiValidationError::InvalidConfig {
                reason: "FASTMEM_EXCLUSIVE_ACCESS is forbidden in Exact and Verify modes",
            });
        }
    }

    Ok(())
}

fn validate_fastmem_config(config: &ViberdenCpuConfig) -> Result<(), AbiValidationError> {
    if config.fastmem_arena_ptr.is_null() {
        if config.fastmem_address_space_bits != 0 || config.fastmem_arena_size != 0 {
            return Err(AbiValidationError::InvalidConfig {
                reason: "null fastmem_arena_ptr requires zero fastmem bits and size",
            });
        }
        return Ok(());
    }

    if !(MIN_ADDRESS_SPACE_BITS..=config.address_space_bits)
        .contains(&config.fastmem_address_space_bits)
    {
        return Err(AbiValidationError::InvalidConfig {
            reason: "fastmem_address_space_bits must be in 12..=address_space_bits",
        });
    }
    if !config.fastmem_arena_size.is_power_of_two() {
        return Err(AbiValidationError::InvalidConfig {
            reason: "fastmem_arena_size must be an exact power of two",
        });
    }
    let expected_size = 1_u64.checked_shl(config.fastmem_address_space_bits);
    if expected_size != Some(config.fastmem_arena_size) {
        return Err(AbiValidationError::InvalidConfig {
            reason: "fastmem_arena_size must equal 1 << fastmem_address_space_bits",
        });
    }
    Ok(())
}

/// Validates `ViberdenDynarmicCallbacks`, ensuring ABI version, struct size, and all 29
/// mandatory function pointers are non-null.
pub fn validate_callbacks(callbacks: &ViberdenDynarmicCallbacks) -> Result<(), AbiValidationError> {
    if callbacks.abi_version != VIBERDEN_DYNARMIC_ABI_VERSION {
        return Err(AbiValidationError::AbiVersionMismatch {
            expected: VIBERDEN_DYNARMIC_ABI_VERSION,
            actual: callbacks.abi_version,
        });
    }
    if callbacks.struct_size != 240 {
        return Err(AbiValidationError::StructSizeMismatch {
            struct_name: "ViberdenDynarmicCallbacks",
            expected: 240,
            actual: callbacks.struct_size,
        });
    }

    let presence = [
        ("memory_read_8", callbacks.memory_read_8.is_some()),
        ("memory_read_16", callbacks.memory_read_16.is_some()),
        ("memory_read_32", callbacks.memory_read_32.is_some()),
        ("memory_read_64", callbacks.memory_read_64.is_some()),
        ("memory_read_128", callbacks.memory_read_128.is_some()),
        ("memory_read_code", callbacks.memory_read_code.is_some()),
        (
            "memory_read_exclusive_8",
            callbacks.memory_read_exclusive_8.is_some(),
        ),
        (
            "memory_read_exclusive_16",
            callbacks.memory_read_exclusive_16.is_some(),
        ),
        (
            "memory_read_exclusive_32",
            callbacks.memory_read_exclusive_32.is_some(),
        ),
        (
            "memory_read_exclusive_64",
            callbacks.memory_read_exclusive_64.is_some(),
        ),
        (
            "memory_read_exclusive_128",
            callbacks.memory_read_exclusive_128.is_some(),
        ),
        ("memory_write_8", callbacks.memory_write_8.is_some()),
        ("memory_write_16", callbacks.memory_write_16.is_some()),
        ("memory_write_32", callbacks.memory_write_32.is_some()),
        ("memory_write_64", callbacks.memory_write_64.is_some()),
        ("memory_write_128", callbacks.memory_write_128.is_some()),
        (
            "memory_write_exclusive_8",
            callbacks.memory_write_exclusive_8.is_some(),
        ),
        (
            "memory_write_exclusive_16",
            callbacks.memory_write_exclusive_16.is_some(),
        ),
        (
            "memory_write_exclusive_32",
            callbacks.memory_write_exclusive_32.is_some(),
        ),
        (
            "memory_write_exclusive_64",
            callbacks.memory_write_exclusive_64.is_some(),
        ),
        (
            "memory_write_exclusive_128",
            callbacks.memory_write_exclusive_128.is_some(),
        ),
        (
            "memory_clear_exclusive",
            callbacks.memory_clear_exclusive.is_some(),
        ),
        (
            "is_read_only_memory",
            callbacks.is_read_only_memory.is_some(),
        ),
        ("data_cache_op", callbacks.data_cache_op.is_some()),
        (
            "instruction_cache_op",
            callbacks.instruction_cache_op.is_some(),
        ),
        ("isb_raised", callbacks.isb_raised.is_some()),
        ("add_ticks", callbacks.add_ticks.is_some()),
        (
            "get_ticks_remaining",
            callbacks.get_ticks_remaining.is_some(),
        ),
        ("get_cntpct", callbacks.get_cntpct.is_some()),
    ];

    for (name, present) in presence {
        if !present {
            return Err(AbiValidationError::NullCallback { name });
        }
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use std::ptr;

    use super::*;

    fn valid_abi_info(kind: DynarmicImageKind) -> ViberdenDynarmicAbiInfo {
        ViberdenDynarmicAbiInfo {
            abi_version: VIBERDEN_DYNARMIC_ABI_VERSION,
            struct_size: 128,
            image_kind: kind as u32,
            backend_arch: DynarmicBackendArch::X86_64 as u32,
            config_struct_size: 80,
            callbacks_struct_size: 240,
            context_struct_size: 808,
            halt_info_struct_size: 48,
            memory_fault_out_struct_size: 32,
            flags: 0,
            supported_jit_off_mask: 0x0007_FFFF,
            supported_host_feature_mask: 0x07FF,
            build_id: [0; 64],
            supported_config_flags: CONFIG_FLAGS_ALL_KNOWN,
            reserved: 0,
        }
    }

    fn valid_config(monitor: *mut ViberdenExclusiveMonitorHandle) -> ViberdenCpuConfig {
        ViberdenCpuConfig {
            abi_version: VIBERDEN_DYNARMIC_ABI_VERSION,
            struct_size: 80,
            cntfrq_el0: 19_200_000,
            address_space_bits: 39,
            fastmem_address_space_bits: 0,
            code_cache_size: DEFAULT_CODE_CACHE_SIZE,
            processor_id: 0,
            processor_count: 4,
            exclusive_monitor: monitor,
            fastmem_arena_ptr: ptr::null_mut(),
            fastmem_arena_size: 0,
            cpu_jit_off_mask: 0,
            host_feature_mask: 0,
            enable_cycle_counting: 1,
            check_halt_on_memory_access: 1,
            detect_misaligned_vaddr: 1,
            fastmem_fault_site_mode: FastmemFaultSiteMode::Recompile as u8,
            config_flags: CONFIG_FLAG_HOOK_ISB
                | CONFIG_FLAG_HOOK_DATA_CACHE_OPS
                | CONFIG_FLAG_ENABLE_REGALLOC_BRANCH_GUARD,
        }
    }

    unsafe extern "C" fn stub_r8(
        _: *mut c_void,
        _: u64,
        _: *mut u8,
        _: *mut ViberdenMemoryFaultOut,
    ) -> u32 {
        VIBERDEN_CB_OK
    }
    unsafe extern "C" fn stub_r16(
        _: *mut c_void,
        _: u64,
        _: *mut u16,
        _: *mut ViberdenMemoryFaultOut,
    ) -> u32 {
        VIBERDEN_CB_OK
    }
    unsafe extern "C" fn stub_r32(
        _: *mut c_void,
        _: u64,
        _: *mut u32,
        _: *mut ViberdenMemoryFaultOut,
    ) -> u32 {
        VIBERDEN_CB_OK
    }
    unsafe extern "C" fn stub_r64(
        _: *mut c_void,
        _: u64,
        _: *mut u64,
        _: *mut ViberdenMemoryFaultOut,
    ) -> u32 {
        VIBERDEN_CB_OK
    }
    unsafe extern "C" fn stub_r128(
        _: *mut c_void,
        _: u64,
        _: *mut u64,
        _: *mut u64,
        _: *mut ViberdenMemoryFaultOut,
    ) -> u32 {
        VIBERDEN_CB_OK
    }
    unsafe extern "C" fn stub_w8(
        _: *mut c_void,
        _: u64,
        _: u8,
        _: *mut ViberdenMemoryFaultOut,
    ) -> u32 {
        VIBERDEN_CB_OK
    }
    unsafe extern "C" fn stub_w16(
        _: *mut c_void,
        _: u64,
        _: u16,
        _: *mut ViberdenMemoryFaultOut,
    ) -> u32 {
        VIBERDEN_CB_OK
    }
    unsafe extern "C" fn stub_w32(
        _: *mut c_void,
        _: u64,
        _: u32,
        _: *mut ViberdenMemoryFaultOut,
    ) -> u32 {
        VIBERDEN_CB_OK
    }
    unsafe extern "C" fn stub_w64(
        _: *mut c_void,
        _: u64,
        _: u64,
        _: *mut ViberdenMemoryFaultOut,
    ) -> u32 {
        VIBERDEN_CB_OK
    }
    unsafe extern "C" fn stub_w128(
        _: *mut c_void,
        _: u64,
        _: u64,
        _: u64,
        _: *mut ViberdenMemoryFaultOut,
    ) -> u32 {
        VIBERDEN_CB_OK
    }
    unsafe extern "C" fn stub_wx8(
        _: *mut c_void,
        _: u64,
        _: u8,
        _: u8,
        _: *mut u8,
        _: *mut ViberdenMemoryFaultOut,
    ) -> u32 {
        VIBERDEN_CB_OK
    }
    unsafe extern "C" fn stub_wx16(
        _: *mut c_void,
        _: u64,
        _: u16,
        _: u16,
        _: *mut u8,
        _: *mut ViberdenMemoryFaultOut,
    ) -> u32 {
        VIBERDEN_CB_OK
    }
    unsafe extern "C" fn stub_wx32(
        _: *mut c_void,
        _: u64,
        _: u32,
        _: u32,
        _: *mut u8,
        _: *mut ViberdenMemoryFaultOut,
    ) -> u32 {
        VIBERDEN_CB_OK
    }
    unsafe extern "C" fn stub_wx64(
        _: *mut c_void,
        _: u64,
        _: u64,
        _: u64,
        _: *mut u8,
        _: *mut ViberdenMemoryFaultOut,
    ) -> u32 {
        VIBERDEN_CB_OK
    }
    unsafe extern "C" fn stub_wx128(
        _: *mut c_void,
        _: u64,
        _: u64,
        _: u64,
        _: u64,
        _: u64,
        _: *mut u8,
        _: *mut ViberdenMemoryFaultOut,
    ) -> u32 {
        VIBERDEN_CB_OK
    }
    unsafe extern "C" fn stub_void(_: *mut c_void) -> u32 {
        VIBERDEN_CB_OK
    }
    unsafe extern "C" fn stub_ro(_: *mut c_void, _: u64, _: *mut u8) -> u32 {
        VIBERDEN_CB_OK
    }
    unsafe extern "C" fn stub_dc(
        _: *mut c_void,
        _: u32,
        _: u64,
        _: *mut ViberdenMemoryFaultOut,
    ) -> u32 {
        VIBERDEN_CB_OK
    }
    unsafe extern "C" fn stub_ic(_: *mut c_void, _: u32, _: u64) -> u32 {
        VIBERDEN_CB_OK
    }
    unsafe extern "C" fn stub_ticks(_: *mut c_void, _: u64) -> u32 {
        VIBERDEN_CB_OK
    }
    unsafe extern "C" fn stub_u64(_: *mut c_void, _: *mut u64) -> u32 {
        VIBERDEN_CB_OK
    }

    fn valid_callbacks() -> ViberdenDynarmicCallbacks {
        ViberdenDynarmicCallbacks {
            abi_version: VIBERDEN_DYNARMIC_ABI_VERSION,
            struct_size: 240,
            memory_read_8: Some(stub_r8),
            memory_read_16: Some(stub_r16),
            memory_read_32: Some(stub_r32),
            memory_read_64: Some(stub_r64),
            memory_read_128: Some(stub_r128),
            memory_read_code: Some(stub_r32),
            memory_read_exclusive_8: Some(stub_r8),
            memory_read_exclusive_16: Some(stub_r16),
            memory_read_exclusive_32: Some(stub_r32),
            memory_read_exclusive_64: Some(stub_r64),
            memory_read_exclusive_128: Some(stub_r128),
            memory_write_8: Some(stub_w8),
            memory_write_16: Some(stub_w16),
            memory_write_32: Some(stub_w32),
            memory_write_64: Some(stub_w64),
            memory_write_128: Some(stub_w128),
            memory_write_exclusive_8: Some(stub_wx8),
            memory_write_exclusive_16: Some(stub_wx16),
            memory_write_exclusive_32: Some(stub_wx32),
            memory_write_exclusive_64: Some(stub_wx64),
            memory_write_exclusive_128: Some(stub_wx128),
            memory_clear_exclusive: Some(stub_void),
            is_read_only_memory: Some(stub_ro),
            data_cache_op: Some(stub_dc),
            instruction_cache_op: Some(stub_ic),
            isb_raised: Some(stub_void),
            add_ticks: Some(stub_ticks),
            get_ticks_remaining: Some(stub_u64),
            get_cntpct: Some(stub_u64),
        }
    }

    #[test]
    fn enum_decoders_and_display() {
        assert_eq!(
            DynarmicImageKind::from_raw(1),
            Some(DynarmicImageKind::Base)
        );
        assert_eq!(
            DynarmicImageKind::from_raw(2),
            Some(DynarmicImageKind::Fast)
        );
        assert_eq!(
            DynarmicImageKind::from_raw(3),
            Some(DynarmicImageKind::Arm64)
        );
        assert_eq!(DynarmicImageKind::from_raw(0), None);
        assert_eq!(DynarmicImageKind::from_raw(4), None);
        assert_eq!(DynarmicImageKind::Base.to_string(), "dynarmic-base");
        assert_eq!(DynarmicImageKind::Fast.to_string(), "dynarmic-fast");
        assert_eq!(DynarmicImageKind::Arm64.to_string(), "dynarmic-arm64");

        assert_eq!(
            DynarmicBackendArch::from_raw(1),
            Some(DynarmicBackendArch::X86_64)
        );
        assert_eq!(
            DynarmicBackendArch::from_raw(2),
            Some(DynarmicBackendArch::Aarch64)
        );
        assert_eq!(DynarmicBackendArch::from_raw(0), None);
        assert_eq!(DynarmicBackendArch::from_raw(3), None);
        assert_eq!(DynarmicBackendArch::X86_64.to_string(), "x86_64");
        assert_eq!(DynarmicBackendArch::Aarch64.to_string(), "aarch64");

        assert_eq!(
            FastmemFaultSiteMode::from_raw(0),
            Some(FastmemFaultSiteMode::Recompile)
        );
        assert_eq!(
            FastmemFaultSiteMode::from_raw(1),
            Some(FastmemFaultSiteMode::Keep)
        );
        assert_eq!(
            FastmemFaultSiteMode::from_raw(2),
            Some(FastmemFaultSiteMode::ByCause)
        );
        assert_eq!(FastmemFaultSiteMode::from_raw(3), None);
    }

    #[test]
    fn validate_abi_info_checks_all_fields() {
        let base = valid_abi_info(DynarmicImageKind::Base);
        assert_eq!(
            validate_abi_info(&base, DynarmicImageKind::Base),
            Ok(DynarmicBackendArch::X86_64)
        );

        let mut bad = base;
        bad.abi_version = 2;
        assert_eq!(
            validate_abi_info(&bad, DynarmicImageKind::Base),
            Err(AbiValidationError::AbiVersionMismatch {
                expected: 1,
                actual: 2
            })
        );

        let mut bad = base;
        bad.struct_size = 120;
        assert_eq!(
            validate_abi_info(&bad, DynarmicImageKind::Base),
            Err(AbiValidationError::StructSizeMismatch {
                struct_name: "ViberdenDynarmicAbiInfo",
                expected: 128,
                actual: 120,
            })
        );

        let mut bad = base;
        bad.callbacks_struct_size = 192;
        assert_eq!(
            validate_abi_info(&bad, DynarmicImageKind::Base),
            Err(AbiValidationError::StructSizeMismatch {
                struct_name: "ViberdenDynarmicCallbacks",
                expected: 240,
                actual: 192,
            })
        );

        let mut bad = base;
        bad.image_kind = DynarmicImageKind::Fast as u32;
        assert_eq!(
            validate_abi_info(&bad, DynarmicImageKind::Base),
            Err(AbiValidationError::ImageKindMismatch {
                expected: DynarmicImageKind::Base,
                actual: 2,
            })
        );

        let mut bad = base;
        bad.backend_arch = 99;
        assert_eq!(
            validate_abi_info(&bad, DynarmicImageKind::Base),
            Err(AbiValidationError::UnknownBackendArch { actual: 99 })
        );

        let mut bad = base;
        bad.flags = 1;
        assert_eq!(
            validate_abi_info(&bad, DynarmicImageKind::Base),
            Err(AbiValidationError::NonZeroReserved { field: "flags" })
        );

        // #250 [B1]: validate optional A32 discovery struct independently of v1 flags == 0.
        let valid_a32 = ViberdenDynarmicA32AbiInfo {
            abi_version: VIBERDEN_DYNARMIC_ABI_VERSION,
            struct_size: 16,
            context_a32_struct_size: 344,
            reserved: 0,
        };
        assert_eq!(validate_a32_abi_info(&valid_a32), Ok(()));

        let mut bad_a32 = valid_a32;
        bad_a32.abi_version = 2;
        assert_eq!(
            validate_a32_abi_info(&bad_a32),
            Err(AbiValidationError::AbiVersionMismatch {
                expected: VIBERDEN_DYNARMIC_ABI_VERSION,
                actual: 2,
            })
        );

        let mut bad_a32 = valid_a32;
        bad_a32.struct_size = 12;
        assert_eq!(
            validate_a32_abi_info(&bad_a32),
            Err(AbiValidationError::StructSizeMismatch {
                struct_name: "ViberdenDynarmicA32AbiInfo",
                expected: 16,
                actual: 12,
            })
        );

        let mut bad_a32 = valid_a32;
        bad_a32.context_a32_struct_size = 340;
        assert_eq!(
            validate_a32_abi_info(&bad_a32),
            Err(AbiValidationError::StructSizeMismatch {
                struct_name: "ViberdenCpuContextA32",
                expected: 344,
                actual: 340,
            })
        );

        let mut bad_a32 = valid_a32;
        bad_a32.reserved = 1;
        assert_eq!(
            validate_a32_abi_info(&bad_a32),
            Err(AbiValidationError::NonZeroReserved { field: "reserved" })
        );

        let mut bad = base;
        bad.supported_config_flags = CONFIG_FLAGS_ALL_KNOWN | (1 << 10);
        assert!(matches!(
            validate_abi_info(&bad, DynarmicImageKind::Base),
            Err(AbiValidationError::InvalidConfig { .. })
        ));

        let mut bad = base;
        bad.reserved = 1;
        assert_eq!(
            validate_abi_info(&bad, DynarmicImageKind::Base),
            Err(AbiValidationError::NonZeroReserved { field: "reserved" })
        );

        // Default ABI info initializes abi_version=1 and struct_size=128.
        let def = ViberdenDynarmicAbiInfo::default();
        assert_eq!(def.abi_version, 1);
        assert_eq!(def.struct_size, 128);
        assert_eq!(def.supported_config_flags, 0);
        assert_eq!(def.reserved, 0);
    }

    #[test]
    fn validate_cpu_config_enforces_all_invariants() {
        let abi = valid_abi_info(DynarmicImageKind::Base);
        let mut monitor_dummy = 0_u64;
        let monitor_ptr = (&raw mut monitor_dummy).cast::<ViberdenExclusiveMonitorHandle>();
        let mode = CoreExecutionMode::Exact;

        let cfg = valid_config(monitor_ptr);
        assert_eq!(validate_cpu_config(&cfg, &abi, 4, mode), Ok(()));

        // ABI version & struct size
        let mut bad = cfg;
        bad.abi_version = 0;
        assert!(matches!(
            validate_cpu_config(&bad, &abi, 4, mode),
            Err(AbiValidationError::AbiVersionMismatch { .. })
        ));
        let mut bad = cfg;
        bad.struct_size = 76;
        assert!(matches!(
            validate_cpu_config(&bad, &abi, 4, mode),
            Err(AbiValidationError::StructSizeMismatch { .. })
        ));

        // cntfrq_el0 == 0
        let mut bad = cfg;
        bad.cntfrq_el0 = 0;
        assert!(matches!(
            validate_cpu_config(&bad, &abi, 4, mode),
            Err(AbiValidationError::InvalidConfig { .. })
        ));

        // address_space_bits boundaries (12..=48)
        for bad_bits in [11, 49] {
            let mut bad = cfg;
            bad.address_space_bits = bad_bits;
            assert!(validate_cpu_config(&bad, &abi, 4, mode).is_err());
        }
        for good_bits in [12, 48] {
            let mut ok = cfg;
            ok.address_space_bits = good_bits;
            assert_eq!(validate_cpu_config(&ok, &abi, 4, mode), Ok(()));
        }

        // code_cache_size boundaries for x86_64 and aarch64
        let mut bad = cfg;
        bad.code_cache_size = MIN_CODE_CACHE_SIZE - 1;
        assert!(validate_cpu_config(&bad, &abi, 4, mode).is_err());
        let mut ok = cfg;
        ok.code_cache_size = MAX_CODE_CACHE_SIZE_X64;
        assert_eq!(validate_cpu_config(&ok, &abi, 4, mode), Ok(()));
        let mut bad_x64 = cfg;
        bad_x64.code_cache_size = MAX_CODE_CACHE_SIZE_X64 + 1;
        assert!(validate_cpu_config(&bad_x64, &abi, 4, mode).is_err());

        let mut abi_arm = abi;
        abi_arm.backend_arch = DynarmicBackendArch::Aarch64 as u32;
        let mut ok_arm = cfg;
        ok_arm.code_cache_size = MAX_CODE_CACHE_SIZE_ARM64;
        assert_eq!(validate_cpu_config(&ok_arm, &abi_arm, 4, mode), Ok(()));
        let mut bad_arm = cfg;
        bad_arm.code_cache_size = MAX_CODE_CACHE_SIZE_ARM64 + 1;
        assert!(validate_cpu_config(&bad_arm, &abi_arm, 4, mode).is_err());

        let mut abi_bad_arch = abi;
        abi_bad_arch.backend_arch = 9;
        assert!(matches!(
            validate_cpu_config(&cfg, &abi_bad_arch, 4, mode),
            Err(AbiValidationError::UnknownBackendArch { actual: 9 })
        ));

        // [D2] processor_count and processor_id vs monitor
        let mut bad = cfg;
        bad.processor_count = 0;
        assert!(validate_cpu_config(&bad, &abi, 0, mode).is_err());
        let mut bad = cfg;
        bad.processor_count = MAX_PROCESSOR_COUNT + 1;
        assert!(validate_cpu_config(&bad, &abi, MAX_PROCESSOR_COUNT + 1, mode).is_err());
        let mut ok_max = cfg;
        ok_max.processor_count = MAX_PROCESSOR_COUNT;
        ok_max.processor_id = MAX_PROCESSOR_COUNT - 1;
        assert_eq!(
            validate_cpu_config(&ok_max, &abi, MAX_PROCESSOR_COUNT, mode),
            Ok(())
        );
        // Mismatch with monitor count
        assert!(validate_cpu_config(&cfg, &abi, 6, mode).is_err());
        // processor_id >= monitor count
        let mut bad = cfg;
        bad.processor_id = 4;
        assert!(validate_cpu_config(&bad, &abi, 4, mode).is_err());

        // Null exclusive_monitor
        let mut bad = cfg;
        bad.exclusive_monitor = ptr::null_mut();
        assert!(validate_cpu_config(&bad, &abi, 4, mode).is_err());
    }

    #[test]
    fn validate_cpu_config_enforces_fastmem_and_flags() {
        let abi = valid_abi_info(DynarmicImageKind::Base);
        let mut monitor_dummy = 0_u64;
        let monitor_ptr = (&raw mut monitor_dummy).cast::<ViberdenExclusiveMonitorHandle>();
        let mut arena_dummy = 0_u64;
        let arena_ptr = (&raw mut arena_dummy).cast::<c_void>();
        let mode = CoreExecutionMode::Exact;
        let cfg = valid_config(monitor_ptr);

        // Fastmem: null ptr with non-zero bits or size
        let mut bad = cfg;
        bad.fastmem_address_space_bits = 36;
        assert!(validate_cpu_config(&bad, &abi, 4, mode).is_err());
        let mut bad = cfg;
        bad.fastmem_arena_size = 1 << 12;
        assert!(validate_cpu_config(&bad, &abi, 4, mode).is_err());

        // Fastmem: valid non-null
        let mut fm = cfg;
        fm.fastmem_arena_ptr = arena_ptr;
        fm.fastmem_address_space_bits = 36;
        fm.fastmem_arena_size = 1_u64 << 36;
        assert_eq!(validate_cpu_config(&fm, &abi, 4, mode), Ok(()));

        // Fastmem: bits < 12 or > address_space_bits
        let mut bad = fm;
        bad.fastmem_address_space_bits = 11;
        bad.fastmem_arena_size = 1_u64 << 11;
        assert!(validate_cpu_config(&bad, &abi, 4, mode).is_err());
        let mut bad = fm;
        bad.fastmem_address_space_bits = 40;
        bad.fastmem_arena_size = 1_u64 << 40;
        assert!(validate_cpu_config(&bad, &abi, 4, mode).is_err());

        // Fastmem: non-power-of-two or mismatch with bits
        let mut bad = fm;
        bad.fastmem_arena_size = (1_u64 << 36) + 4096;
        assert!(validate_cpu_config(&bad, &abi, 4, mode).is_err());
        let mut bad = fm;
        bad.fastmem_arena_size = 1_u64 << 35;
        assert!(validate_cpu_config(&bad, &abi, 4, mode).is_err());

        // Unsupported jit_off / host_feature bits
        let mut bad = cfg;
        bad.cpu_jit_off_mask = 1_u64 << 19;
        assert!(validate_cpu_config(&bad, &abi, 4, mode).is_err());
        let mut bad = cfg;
        bad.host_feature_mask = 1_u64 << 11;
        assert!(validate_cpu_config(&bad, &abi, 4, mode).is_err());

        // Boolean bytes > 1 and fault_site_mode > 2
        let mut bad = cfg;
        bad.enable_cycle_counting = 2;
        assert!(validate_cpu_config(&bad, &abi, 4, mode).is_err());
        let mut bad = cfg;
        bad.check_halt_on_memory_access = 2;
        assert!(validate_cpu_config(&bad, &abi, 4, mode).is_err());
        let mut bad = cfg;
        bad.detect_misaligned_vaddr = 2;
        assert!(validate_cpu_config(&bad, &abi, 4, mode).is_err());
        let mut bad = cfg;
        bad.fastmem_fault_site_mode = 3;
        assert!(validate_cpu_config(&bad, &abi, 4, mode).is_err());

        // Unknown config_flags bit
        let mut bad = cfg;
        bad.config_flags |= 1 << 10;
        assert!(validate_cpu_config(&bad, &abi, 4, mode).is_err());

        // [B8] (HOOK_DATA_CACHE_OPS && !check_halt_on_memory_access) rejected in all modes
        let mut bad = cfg;
        bad.check_halt_on_memory_access = 0;
        assert!(validate_cpu_config(&bad, &abi, 4, mode).is_err());
        assert!(validate_cpu_config(&bad, &abi, 4, CoreExecutionMode::Fast).is_err());
        // [R5] Clearing HOOK_DATA_CACHE_OPS still requires check_halt_on_memory_access == 1 in
        // Exact and Verify modes; only Fast mode may disable it.
        let mut no_dc = bad;
        no_dc.config_flags &= !CONFIG_FLAG_HOOK_DATA_CACHE_OPS;
        assert!(validate_cpu_config(&no_dc, &abi, 4, CoreExecutionMode::Exact).is_err());
        assert!(validate_cpu_config(&no_dc, &abi, 4, CoreExecutionMode::Verify).is_err());
        assert_eq!(
            validate_cpu_config(&no_dc, &abi, 4, CoreExecutionMode::Fast),
            Ok(())
        );

        // [R5] enable_cycle_counting == 0 rejected in Exact and Verify; allowed in Fast.
        let mut no_cycles = cfg;
        no_cycles.enable_cycle_counting = 0;
        assert!(validate_cpu_config(&no_cycles, &abi, 4, CoreExecutionMode::Exact).is_err());
        assert!(validate_cpu_config(&no_cycles, &abi, 4, CoreExecutionMode::Verify).is_err());
        assert_eq!(
            validate_cpu_config(&no_cycles, &abi, 4, CoreExecutionMode::Fast),
            Ok(())
        );

        // [R5] FASTMEM_EXCLUSIVE_ACCESS rejected without arena in all modes, and rejected even
        // with arena in Exact and Verify; allowed in Fast with valid arena.
        let mut fast_abi = valid_abi_info(DynarmicImageKind::Fast);
        fast_abi.supported_config_flags = CONFIG_FLAGS_ALL_KNOWN;
        let mut fm_excl_null = cfg;
        fm_excl_null.config_flags |= CONFIG_FLAG_FASTMEM_EXCLUSIVE_ACCESS;
        assert!(
            validate_cpu_config(&fm_excl_null, &fast_abi, 4, CoreExecutionMode::Exact).is_err()
        );
        assert!(
            validate_cpu_config(&fm_excl_null, &fast_abi, 4, CoreExecutionMode::Verify).is_err()
        );
        assert!(validate_cpu_config(&fm_excl_null, &fast_abi, 4, CoreExecutionMode::Fast).is_err());
        let mut fm_excl = fm;
        fm_excl.config_flags |= CONFIG_FLAG_FASTMEM_EXCLUSIVE_ACCESS;
        assert!(validate_cpu_config(&fm_excl, &fast_abi, 4, CoreExecutionMode::Exact).is_err());
        assert!(validate_cpu_config(&fm_excl, &fast_abi, 4, CoreExecutionMode::Verify).is_err());
        assert_eq!(
            validate_cpu_config(&fm_excl, &fast_abi, 4, CoreExecutionMode::Fast),
            Ok(())
        );
    }

    #[test]
    fn validate_cpu_config_enforces_r5_unsafe_opt_and_regalloc_guard() {
        let abi = valid_abi_info(DynarmicImageKind::Base);
        let mut monitor_dummy = 0_u64;
        let monitor_ptr = (&raw mut monitor_dummy).cast::<ViberdenExclusiveMonitorHandle>();
        let mode = CoreExecutionMode::Exact;
        let cfg = valid_config(monitor_ptr);

        // R5: ALLOW_UNSAFE_OPTIMIZATIONS forbidden on Base even when advertised in abi_info.
        let mut unsafe_cfg = cfg;
        unsafe_cfg.config_flags |= CONFIG_FLAG_ALLOW_UNSAFE_OPTIMIZATIONS;
        assert_eq!(
            validate_cpu_config(&unsafe_cfg, &abi, 4, CoreExecutionMode::Fast),
            Err(AbiValidationError::InvalidConfig {
                reason: "ALLOW_UNSAFE_OPTIMIZATIONS is forbidden on dynarmic-base and Exact mode",
            })
        );
        // Allowed on Fast image when supported.
        let abi_fast = valid_abi_info(DynarmicImageKind::Fast);
        assert_eq!(
            validate_cpu_config(&unsafe_cfg, &abi_fast, 4, CoreExecutionMode::Fast),
            Ok(())
        );

        // R5 / [B6]: ENABLE_REGALLOC_BRANCH_GUARD mandatory in debug and verify builds.
        assert!(requires_regalloc_branch_guard(
            true,
            CoreExecutionMode::Exact
        ));
        assert!(requires_regalloc_branch_guard(
            true,
            CoreExecutionMode::Fast
        ));
        assert!(requires_regalloc_branch_guard(
            false,
            CoreExecutionMode::Verify
        ));
        assert!(!requires_regalloc_branch_guard(
            false,
            CoreExecutionMode::Exact
        ));
        assert!(!requires_regalloc_branch_guard(
            false,
            CoreExecutionMode::Fast
        ));

        let mut missing_guard_cfg = cfg;
        missing_guard_cfg.config_flags &= !CONFIG_FLAG_ENABLE_REGALLOC_BRANCH_GUARD;
        assert_eq!(
            validate_cpu_config(&missing_guard_cfg, &abi, 4, CoreExecutionMode::Verify),
            Err(AbiValidationError::InvalidConfig {
                reason: "ENABLE_REGALLOC_BRANCH_GUARD is required in debug and verify builds",
            })
        );
        let mut abi_no_guard = abi;
        abi_no_guard.supported_config_flags &= !CONFIG_FLAG_ENABLE_REGALLOC_BRANCH_GUARD;
        assert_eq!(
            validate_cpu_config(&cfg, &abi_no_guard, 4, CoreExecutionMode::Verify),
            Err(AbiValidationError::InvalidConfig {
                reason: "image does not support mandatory ENABLE_REGALLOC_BRANCH_GUARD",
            })
        );
        // Unsupported non-guard flag rejected.
        let mut abi_no_isb = abi;
        abi_no_isb.supported_config_flags &= !CONFIG_FLAG_HOOK_ISB;
        assert_eq!(
            validate_cpu_config(&cfg, &abi_no_isb, 4, mode),
            Err(AbiValidationError::InvalidConfig {
                reason: "config_flags requests an unsupported mandatory flag",
            })
        );
    }

    #[test]
    fn d8_check_halt_on_memory_access_policy_contract() {
        let abi = valid_abi_info(DynarmicImageKind::Base);
        let mut monitor_dummy = 0_u64;
        let monitor_ptr = (&raw mut monitor_dummy).cast::<ViberdenExclusiveMonitorHandle>();

        let mut cfg = valid_config(monitor_ptr);
        cfg.check_halt_on_memory_access = 0;

        // With HOOK_DATA_CACHE_OPS enabled, check_halt_on_memory_access == 0 is rejected in every
        // mode (including Fast) because DC ZVA requires precise abort checks.
        for exec_mode in [
            CoreExecutionMode::Exact,
            CoreExecutionMode::Verify,
            CoreExecutionMode::Fast,
        ] {
            assert_eq!(
                validate_cpu_config(&cfg, &abi, 4, exec_mode),
                Err(AbiValidationError::InvalidConfig {
                    reason: "HOOK_DATA_CACHE_OPS requires check_halt_on_memory_access == 1",
                })
            );
        }

        // Without HOOK_DATA_CACHE_OPS, Exact and Verify still require precise fault_pc (`== 1`);
        // only Fast permits the relaxed block-end fault_pc policy (`== 0`).
        cfg.config_flags &= !CONFIG_FLAG_HOOK_DATA_CACHE_OPS;
        assert_eq!(
            validate_cpu_config(&cfg, &abi, 4, CoreExecutionMode::Exact),
            Err(AbiValidationError::InvalidConfig {
                reason: "Exact and Verify modes require check_halt_on_memory_access == 1",
            })
        );
        assert_eq!(
            validate_cpu_config(&cfg, &abi, 4, CoreExecutionMode::Verify),
            Err(AbiValidationError::InvalidConfig {
                reason: "Exact and Verify modes require check_halt_on_memory_access == 1",
            })
        );
        assert_eq!(
            validate_cpu_config(&cfg, &abi, 4, CoreExecutionMode::Fast),
            Ok(())
        );
    }

    #[test]
    fn validate_callbacks_rejects_bad_header_and_every_null_slot() {
        type CallbackMutator = (&'static str, fn(&mut ViberdenDynarmicCallbacks));
        let cb = valid_callbacks();
        assert_eq!(validate_callbacks(&cb), Ok(()));

        let mut bad_ver = cb;
        bad_ver.abi_version = 99;
        assert!(matches!(
            validate_callbacks(&bad_ver),
            Err(AbiValidationError::AbiVersionMismatch { .. })
        ));
        let mut bad_sz = cb;
        bad_sz.struct_size = 232;
        assert!(matches!(
            validate_callbacks(&bad_sz),
            Err(AbiValidationError::StructSizeMismatch { .. })
        ));

        let mutators: [CallbackMutator; 29] = [
            ("memory_read_8", |c| c.memory_read_8 = None),
            ("memory_read_16", |c| c.memory_read_16 = None),
            ("memory_read_32", |c| c.memory_read_32 = None),
            ("memory_read_64", |c| c.memory_read_64 = None),
            ("memory_read_128", |c| c.memory_read_128 = None),
            ("memory_read_code", |c| c.memory_read_code = None),
            ("memory_read_exclusive_8", |c| {
                c.memory_read_exclusive_8 = None;
            }),
            ("memory_read_exclusive_16", |c| {
                c.memory_read_exclusive_16 = None;
            }),
            ("memory_read_exclusive_32", |c| {
                c.memory_read_exclusive_32 = None;
            }),
            ("memory_read_exclusive_64", |c| {
                c.memory_read_exclusive_64 = None;
            }),
            ("memory_read_exclusive_128", |c| {
                c.memory_read_exclusive_128 = None;
            }),
            ("memory_write_8", |c| c.memory_write_8 = None),
            ("memory_write_16", |c| c.memory_write_16 = None),
            ("memory_write_32", |c| c.memory_write_32 = None),
            ("memory_write_64", |c| c.memory_write_64 = None),
            ("memory_write_128", |c| c.memory_write_128 = None),
            ("memory_write_exclusive_8", |c| {
                c.memory_write_exclusive_8 = None;
            }),
            ("memory_write_exclusive_16", |c| {
                c.memory_write_exclusive_16 = None;
            }),
            ("memory_write_exclusive_32", |c| {
                c.memory_write_exclusive_32 = None;
            }),
            ("memory_write_exclusive_64", |c| {
                c.memory_write_exclusive_64 = None;
            }),
            ("memory_write_exclusive_128", |c| {
                c.memory_write_exclusive_128 = None;
            }),
            ("memory_clear_exclusive", |c| {
                c.memory_clear_exclusive = None;
            }),
            ("is_read_only_memory", |c| c.is_read_only_memory = None),
            ("data_cache_op", |c| c.data_cache_op = None),
            ("instruction_cache_op", |c| c.instruction_cache_op = None),
            ("isb_raised", |c| c.isb_raised = None),
            ("add_ticks", |c| c.add_ticks = None),
            ("get_ticks_remaining", |c| c.get_ticks_remaining = None),
            ("get_cntpct", |c| c.get_cntpct = None),
        ];

        for (expected_name, clear_fn) in mutators {
            let mut copy = cb;
            clear_fn(&mut copy);
            assert_eq!(
                validate_callbacks(&copy),
                Err(AbiValidationError::NullCallback {
                    name: expected_name
                })
            );
        }
    }

    #[test]
    fn abi_validation_error_display_and_error_trait() {
        let cases = [
            AbiValidationError::AbiVersionMismatch {
                expected: 1,
                actual: 2,
            },
            AbiValidationError::StructSizeMismatch {
                struct_name: "ViberdenCpuConfig",
                expected: 80,
                actual: 72,
            },
            AbiValidationError::ImageKindMismatch {
                expected: DynarmicImageKind::Base,
                actual: 2,
            },
            AbiValidationError::UnknownBackendArch { actual: 9 },
            AbiValidationError::NonZeroReserved { field: "flags" },
            AbiValidationError::InvalidConfig { reason: "bad" },
            AbiValidationError::NullCallback { name: "add_ticks" },
        ];
        for err in cases {
            assert_ne!(err.to_string(), "");
            let dyn_err: &dyn Error = &err;
            assert!(dyn_err.source().is_none());
        }
    }

    #[test]
    fn code_cache_and_config_flag_constants_match_spec() {
        assert_eq!(MIN_CODE_CACHE_SIZE, 8_388_608);
        assert_eq!(MAX_CODE_CACHE_SIZE_ARM64, 134_217_728);
        assert_eq!(MAX_CODE_CACHE_SIZE_X64, 2_147_483_648);
        assert_eq!(DEFAULT_CODE_CACHE_SIZE, 134_217_728);
        let all_flags = CONFIG_FLAG_HOOK_ISB
            | CONFIG_FLAG_HOOK_DATA_CACHE_OPS
            | CONFIG_FLAG_HOOK_HINT_INSTRUCTIONS
            | CONFIG_FLAG_ENABLE_PAUTH_RETURNS
            | CONFIG_FLAG_DEFINE_UNPREDICTABLE_BEHAVIOUR
            | CONFIG_FLAG_ALLOW_UNSAFE_OPTIMIZATIONS
            | CONFIG_FLAG_DISABLE_IR_OPTIMIZATIONS
            | CONFIG_FLAG_ENABLE_REGALLOC_BRANCH_GUARD
            | CONFIG_FLAG_FASTMEM_EXCLUSIVE_ACCESS
            | CONFIG_FLAG_INTERPRET_COLD_BLOCKS;
        assert_eq!(all_flags, CONFIG_FLAGS_ALL_KNOWN);
    }

    #[test]
    fn fast_image_still_rejects_unsafe_optimizations_in_exact_mode() {
        let mut abi_info = valid_abi_info(DynarmicImageKind::Fast);
        abi_info.supported_config_flags = CONFIG_FLAGS_ALL_KNOWN;
        let mut monitor_dummy = 0_u64;
        let monitor_ptr = (&raw mut monitor_dummy).cast::<ViberdenExclusiveMonitorHandle>();
        let mut cfg = valid_config(monitor_ptr);
        cfg.config_flags =
            CONFIG_FLAG_ALLOW_UNSAFE_OPTIMIZATIONS | CONFIG_FLAG_ENABLE_REGALLOC_BRANCH_GUARD;

        assert_eq!(
            validate_cpu_config(&cfg, &abi_info, 4, CoreExecutionMode::Exact),
            Err(AbiValidationError::InvalidConfig {
                reason: "ALLOW_UNSAFE_OPTIMIZATIONS is forbidden on dynarmic-base and Exact mode",
            })
        );
        assert_eq!(
            validate_cpu_config(&cfg, &abi_info, 4, CoreExecutionMode::Fast),
            Ok(())
        );
    }
}
