//! Lossless and fail-closed conversions between `viberden_types::cpu` and C ABI v1 structs.

use std::error::Error;
use std::fmt;

use viberden_types::addr::{ByteLen, GuestVAddr};
use viberden_types::cpu::{
    CpuContext, CpuMemoryFault, DataCacheOp, Fpcr, Fpsr, HaltReason, InstructionCacheOp,
    InternalFaultKind, MemoryAccessKind, MemoryFaultKind, Pstate, SIMD_COUNT,
    u128_from_le_u64_pair, u128_to_le_u64_pair,
};

use crate::abi::{
    VIBERDEN_DC_CLEAN_AND_INVALIDATE_BY_SET_WAY, VIBERDEN_DC_CLEAN_AND_INVALIDATE_BY_VA_TO_POC,
    VIBERDEN_DC_CLEAN_BY_SET_WAY, VIBERDEN_DC_CLEAN_BY_VA_TO_POC, VIBERDEN_DC_CLEAN_BY_VA_TO_POP,
    VIBERDEN_DC_CLEAN_BY_VA_TO_POU, VIBERDEN_DC_INVALIDATE_BY_SET_WAY,
    VIBERDEN_DC_INVALIDATE_BY_VA_TO_POC, VIBERDEN_DC_ZERO_BY_VA, VIBERDEN_HALT_BREAKPOINT,
    VIBERDEN_HALT_COLD_BLOCK, VIBERDEN_HALT_EXTERNAL_INTERRUPT, VIBERDEN_HALT_INTERNAL_FAULT,
    VIBERDEN_HALT_MEMORY_FAULT, VIBERDEN_HALT_STEP_COMPLETE, VIBERDEN_HALT_SVC,
    VIBERDEN_HALT_TICKS_EXHAUSTED, VIBERDEN_HALT_UNDEFINED_INSTRUCTION,
    VIBERDEN_HALT_UNSUPPORTED_INSTRUCTION, VIBERDEN_IC_INVALIDATE_ALL_TO_POU,
    VIBERDEN_IC_INVALIDATE_ALL_TO_POU_INNER_SHAREABLE, VIBERDEN_IC_INVALIDATE_BY_VA_TO_POU,
    VIBERDEN_INTERNAL_FAULT_BACKEND_ERROR, VIBERDEN_INTERNAL_FAULT_FFI_CALLBACK_PANIC,
    VIBERDEN_INTERNAL_FAULT_INVALID_STATE, VIBERDEN_MEM_ACCESS_EXECUTE, VIBERDEN_MEM_ACCESS_READ,
    VIBERDEN_MEM_ACCESS_WRITE, VIBERDEN_MEM_FAULT_ALIGNMENT, VIBERDEN_MEM_FAULT_HOST_ARENA_FAULT,
    VIBERDEN_MEM_FAULT_PERMISSION_DENIED, VIBERDEN_MEM_FAULT_UNMAPPED, ViberdenCpuContext,
    ViberdenHaltInfo, ViberdenMemoryFaultOut,
};

/// Fail-closed conversion error returned when decoding C ABI v1 payloads.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum AbiConversionError {
    /// Reserved padding field was non-zero.
    NonZeroReserved {
        /// Reserved field name.
        field: &'static str,
        /// Observed non-zero raw value.
        value: u64,
    },
    /// Unknown `ViberdenHaltInfo::kind` discriminant.
    InvalidHaltKind {
        /// Raw `kind` value.
        raw: u32,
    },
    /// A field not belonging to the active `ViberdenHaltInfo::kind` was non-zero.
    UnexpectedNonZeroField {
        /// Active `ViberdenHaltInfo::kind`.
        kind: u32,
        /// Name of the unexpected non-zero field.
        field: &'static str,
    },
    /// Unknown `MemoryAccessKind` raw value.
    InvalidMemoryAccessKind {
        /// Raw value.
        raw: u32,
    },
    /// Unknown `MemoryFaultKind` raw value.
    InvalidMemoryFaultKind {
        /// Raw value.
        raw: u32,
    },
    /// Unknown `InternalFaultKind` raw value.
    InvalidInternalFaultKind {
        /// Raw value.
        raw: u32,
    },
    /// Unknown `DataCacheOp` raw value.
    InvalidDataCacheOp {
        /// Raw value.
        raw: u32,
    },
    /// Unknown `InstructionCacheOp` raw value.
    InvalidInstructionCacheOp {
        /// Raw value.
        raw: u32,
    },
}

impl fmt::Display for AbiConversionError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NonZeroReserved { field, value } => {
                write!(f, "non-zero reserved field {field} (0x{value:x})")
            }
            Self::InvalidHaltKind { raw } => write!(f, "invalid halt kind: {raw}"),
            Self::UnexpectedNonZeroField { kind, field } => {
                write!(
                    f,
                    "unexpected non-zero field `{field}` for halt kind {kind}"
                )
            }
            Self::InvalidMemoryAccessKind { raw } => {
                write!(f, "invalid memory access kind: {raw}")
            }
            Self::InvalidMemoryFaultKind { raw } => {
                write!(f, "invalid memory fault kind: {raw}")
            }
            Self::InvalidInternalFaultKind { raw } => {
                write!(f, "invalid internal fault kind: {raw}")
            }
            Self::InvalidDataCacheOp { raw } => write!(f, "invalid data cache op: {raw}"),
            Self::InvalidInstructionCacheOp { raw } => {
                write!(f, "invalid instruction cache op: {raw}")
            }
        }
    }
}

impl Error for AbiConversionError {}

/// Decoded result of a `ViberdenHaltInfo` struct before resolving external interrupt bits from
/// the Rust-owned `CpuInterruptController`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum RawHaltEvent {
    /// External halt (`UserDefined1`); caller must inspect `CpuInterruptController::active()`.
    ExternalInterrupt,
    /// The next block is not worth a translation yet; the caller runs it.
    ColdBlock,
    /// Fully resolved [`HaltReason`].
    Resolved(HaltReason),
}

/// Encodes [`MemoryAccessKind`] to its C ABI v1 `u32` representation.
#[must_use]
pub const fn memory_access_to_raw(kind: MemoryAccessKind) -> u32 {
    match kind {
        MemoryAccessKind::Read => VIBERDEN_MEM_ACCESS_READ,
        MemoryAccessKind::Write => VIBERDEN_MEM_ACCESS_WRITE,
        MemoryAccessKind::Execute => VIBERDEN_MEM_ACCESS_EXECUTE,
    }
}

/// Decodes a C ABI v1 `u32` into [`MemoryAccessKind`].
pub const fn memory_access_from_raw(raw: u32) -> Result<MemoryAccessKind, AbiConversionError> {
    match raw {
        VIBERDEN_MEM_ACCESS_READ => Ok(MemoryAccessKind::Read),
        VIBERDEN_MEM_ACCESS_WRITE => Ok(MemoryAccessKind::Write),
        VIBERDEN_MEM_ACCESS_EXECUTE => Ok(MemoryAccessKind::Execute),
        _ => Err(AbiConversionError::InvalidMemoryAccessKind { raw }),
    }
}

/// Encodes [`MemoryFaultKind`] to its C ABI v1 `u32` representation.
#[must_use]
pub const fn memory_fault_kind_to_raw(kind: MemoryFaultKind) -> u32 {
    match kind {
        MemoryFaultKind::Unmapped => VIBERDEN_MEM_FAULT_UNMAPPED,
        MemoryFaultKind::PermissionDenied => VIBERDEN_MEM_FAULT_PERMISSION_DENIED,
        MemoryFaultKind::Alignment => VIBERDEN_MEM_FAULT_ALIGNMENT,
        MemoryFaultKind::HostArenaFault => VIBERDEN_MEM_FAULT_HOST_ARENA_FAULT,
    }
}

/// Decodes a C ABI v1 `u32` into [`MemoryFaultKind`].
pub const fn memory_fault_kind_from_raw(raw: u32) -> Result<MemoryFaultKind, AbiConversionError> {
    match raw {
        VIBERDEN_MEM_FAULT_UNMAPPED => Ok(MemoryFaultKind::Unmapped),
        VIBERDEN_MEM_FAULT_PERMISSION_DENIED => Ok(MemoryFaultKind::PermissionDenied),
        VIBERDEN_MEM_FAULT_ALIGNMENT => Ok(MemoryFaultKind::Alignment),
        VIBERDEN_MEM_FAULT_HOST_ARENA_FAULT => Ok(MemoryFaultKind::HostArenaFault),
        _ => Err(AbiConversionError::InvalidMemoryFaultKind { raw }),
    }
}

/// Encodes [`InternalFaultKind`] to its C ABI v1 `u32` representation.
#[must_use]
pub const fn internal_fault_kind_to_raw(kind: InternalFaultKind) -> u32 {
    match kind {
        InternalFaultKind::FfiCallbackPanic => VIBERDEN_INTERNAL_FAULT_FFI_CALLBACK_PANIC,
        InternalFaultKind::BackendError => VIBERDEN_INTERNAL_FAULT_BACKEND_ERROR,
        InternalFaultKind::InvalidState => VIBERDEN_INTERNAL_FAULT_INVALID_STATE,
    }
}

/// Decodes a C ABI v1 `u32` into [`InternalFaultKind`].
pub const fn internal_fault_kind_from_raw(
    raw: u32,
) -> Result<InternalFaultKind, AbiConversionError> {
    match raw {
        VIBERDEN_INTERNAL_FAULT_FFI_CALLBACK_PANIC => Ok(InternalFaultKind::FfiCallbackPanic),
        VIBERDEN_INTERNAL_FAULT_BACKEND_ERROR => Ok(InternalFaultKind::BackendError),
        VIBERDEN_INTERNAL_FAULT_INVALID_STATE => Ok(InternalFaultKind::InvalidState),
        _ => Err(AbiConversionError::InvalidInternalFaultKind { raw }),
    }
}

/// Encodes [`DataCacheOp`] to its C ABI v1 `u32` representation.
#[must_use]
pub const fn data_cache_op_to_raw(op: DataCacheOp) -> u32 {
    match op {
        DataCacheOp::CleanAndInvalidateBySetWay => VIBERDEN_DC_CLEAN_AND_INVALIDATE_BY_SET_WAY,
        DataCacheOp::CleanAndInvalidateByVaToPoC => VIBERDEN_DC_CLEAN_AND_INVALIDATE_BY_VA_TO_POC,
        DataCacheOp::CleanBySetWay => VIBERDEN_DC_CLEAN_BY_SET_WAY,
        DataCacheOp::CleanByVaToPoC => VIBERDEN_DC_CLEAN_BY_VA_TO_POC,
        DataCacheOp::CleanByVaToPoU => VIBERDEN_DC_CLEAN_BY_VA_TO_POU,
        DataCacheOp::CleanByVaToPoP => VIBERDEN_DC_CLEAN_BY_VA_TO_POP,
        DataCacheOp::InvalidateBySetWay => VIBERDEN_DC_INVALIDATE_BY_SET_WAY,
        DataCacheOp::InvalidateByVaToPoC => VIBERDEN_DC_INVALIDATE_BY_VA_TO_POC,
        DataCacheOp::ZeroByVa => VIBERDEN_DC_ZERO_BY_VA,
    }
}

/// Decodes a C ABI v1 `u32` into [`DataCacheOp`].
pub const fn data_cache_op_from_raw(raw: u32) -> Result<DataCacheOp, AbiConversionError> {
    match raw {
        VIBERDEN_DC_CLEAN_AND_INVALIDATE_BY_SET_WAY => Ok(DataCacheOp::CleanAndInvalidateBySetWay),
        VIBERDEN_DC_CLEAN_AND_INVALIDATE_BY_VA_TO_POC => {
            Ok(DataCacheOp::CleanAndInvalidateByVaToPoC)
        }
        VIBERDEN_DC_CLEAN_BY_SET_WAY => Ok(DataCacheOp::CleanBySetWay),
        VIBERDEN_DC_CLEAN_BY_VA_TO_POC => Ok(DataCacheOp::CleanByVaToPoC),
        VIBERDEN_DC_CLEAN_BY_VA_TO_POU => Ok(DataCacheOp::CleanByVaToPoU),
        VIBERDEN_DC_CLEAN_BY_VA_TO_POP => Ok(DataCacheOp::CleanByVaToPoP),
        VIBERDEN_DC_INVALIDATE_BY_SET_WAY => Ok(DataCacheOp::InvalidateBySetWay),
        VIBERDEN_DC_INVALIDATE_BY_VA_TO_POC => Ok(DataCacheOp::InvalidateByVaToPoC),
        VIBERDEN_DC_ZERO_BY_VA => Ok(DataCacheOp::ZeroByVa),
        _ => Err(AbiConversionError::InvalidDataCacheOp { raw }),
    }
}

/// Encodes [`InstructionCacheOp`] to its C ABI v1 `u32` representation.
#[must_use]
pub const fn instruction_cache_op_to_raw(op: InstructionCacheOp) -> u32 {
    match op {
        InstructionCacheOp::InvalidateByVaToPoU => VIBERDEN_IC_INVALIDATE_BY_VA_TO_POU,
        InstructionCacheOp::InvalidateAllToPoU => VIBERDEN_IC_INVALIDATE_ALL_TO_POU,
        InstructionCacheOp::InvalidateAllToPoUInnerShareable => {
            VIBERDEN_IC_INVALIDATE_ALL_TO_POU_INNER_SHAREABLE
        }
    }
}

/// Decodes a C ABI v1 `u32` into [`InstructionCacheOp`].
pub const fn instruction_cache_op_from_raw(
    raw: u32,
) -> Result<InstructionCacheOp, AbiConversionError> {
    match raw {
        VIBERDEN_IC_INVALIDATE_BY_VA_TO_POU => Ok(InstructionCacheOp::InvalidateByVaToPoU),
        VIBERDEN_IC_INVALIDATE_ALL_TO_POU => Ok(InstructionCacheOp::InvalidateAllToPoU),
        VIBERDEN_IC_INVALIDATE_ALL_TO_POU_INNER_SHAREABLE => {
            Ok(InstructionCacheOp::InvalidateAllToPoUInnerShareable)
        }
        _ => Err(AbiConversionError::InvalidInstructionCacheOp { raw }),
    }
}

impl From<&CpuContext> for ViberdenCpuContext {
    fn from(ctx: &CpuContext) -> Self {
        let mut v = [[0_u64; 2]; SIMD_COUNT];
        for (dst, &src) in v.iter_mut().zip(ctx.v.iter()) {
            *dst = u128_to_le_u64_pair(src);
        }
        Self {
            x: ctx.x,
            sp: ctx.sp,
            pc: ctx.pc.get(),
            v,
            tpidr_el0: ctx.tpidr_el0,
            tpidrro_el0: ctx.tpidrro_el0,
            pstate: ctx.pstate.raw(),
            fpcr: ctx.fpcr.raw(),
            fpsr: ctx.fpsr.raw(),
            reserved: 0,
        }
    }
}

impl TryFrom<&ViberdenCpuContext> for CpuContext {
    type Error = AbiConversionError;

    fn try_from(raw: &ViberdenCpuContext) -> Result<Self, Self::Error> {
        if raw.reserved != 0 {
            return Err(AbiConversionError::NonZeroReserved {
                field: "reserved",
                value: u64::from(raw.reserved),
            });
        }
        let mut v = [0_u128; SIMD_COUNT];
        for (dst, &pair) in v.iter_mut().zip(raw.v.iter()) {
            *dst = u128_from_le_u64_pair(pair);
        }
        Ok(Self {
            x: raw.x,
            sp: raw.sp,
            pc: GuestVAddr::new(raw.pc),
            pstate: Pstate::new(raw.pstate),
            v,
            fpcr: Fpcr::new(raw.fpcr),
            fpsr: Fpsr::new(raw.fpsr),
            tpidr_el0: raw.tpidr_el0,
            tpidrro_el0: raw.tpidrro_el0,
        })
    }
}

impl From<&CpuMemoryFault> for ViberdenMemoryFaultOut {
    fn from(fault: &CpuMemoryFault) -> Self {
        Self {
            addr: fault.addr.get(),
            size: fault.size.get(),
            access: memory_access_to_raw(fault.access),
            kind: memory_fault_kind_to_raw(fault.kind),
            reserved: 0,
        }
    }
}

impl TryFrom<&ViberdenMemoryFaultOut> for CpuMemoryFault {
    type Error = AbiConversionError;

    fn try_from(raw: &ViberdenMemoryFaultOut) -> Result<Self, Self::Error> {
        if raw.reserved != 0 {
            return Err(AbiConversionError::NonZeroReserved {
                field: "reserved",
                value: raw.reserved,
            });
        }
        let access = memory_access_from_raw(raw.access)?;
        let kind = memory_fault_kind_from_raw(raw.kind)?;
        Ok(Self {
            addr: GuestVAddr::new(raw.addr),
            size: ByteLen::new(raw.size),
            access,
            kind,
        })
    }
}

fn check_zero_u32(kind: u32, field: &'static str, value: u32) -> Result<(), AbiConversionError> {
    if value != 0 {
        return Err(AbiConversionError::UnexpectedNonZeroField { kind, field });
    }
    Ok(())
}

fn check_zero_u64(kind: u32, field: &'static str, value: u64) -> Result<(), AbiConversionError> {
    if value != 0 {
        return Err(AbiConversionError::UnexpectedNonZeroField { kind, field });
    }
    Ok(())
}

fn check_zero_u16(kind: u32, field: &'static str, value: u16) -> Result<(), AbiConversionError> {
    if value != 0 {
        return Err(AbiConversionError::UnexpectedNonZeroField { kind, field });
    }
    Ok(())
}

fn check_no_mem_or_internal_fields(raw: &ViberdenHaltInfo) -> Result<(), AbiConversionError> {
    check_zero_u64(raw.kind, "fault_addr", raw.fault_addr)?;
    check_zero_u64(raw.kind, "fault_size", raw.fault_size)?;
    check_zero_u32(raw.kind, "memory_access", raw.memory_access)?;
    check_zero_u32(raw.kind, "memory_fault_kind", raw.memory_fault_kind)?;
    check_zero_u32(raw.kind, "internal_fault_kind", raw.internal_fault_kind)?;
    Ok(())
}

impl TryFrom<&ViberdenHaltInfo> for RawHaltEvent {
    type Error = AbiConversionError;

    fn try_from(raw: &ViberdenHaltInfo) -> Result<Self, Self::Error> {
        if raw.reserved != 0 {
            return Err(AbiConversionError::NonZeroReserved {
                field: "reserved",
                value: u64::from(raw.reserved),
            });
        }

        match raw.kind {
            VIBERDEN_HALT_STEP_COMPLETE
            | VIBERDEN_HALT_TICKS_EXHAUSTED
            | VIBERDEN_HALT_EXTERNAL_INTERRUPT
            | VIBERDEN_HALT_COLD_BLOCK => {
                check_zero_u32(raw.kind, "opcode", raw.opcode)?;
                check_zero_u64(raw.kind, "fault_pc", raw.fault_pc)?;
                check_no_mem_or_internal_fields(raw)?;
                check_zero_u16(raw.kind, "imm16", raw.imm16)?;
                match raw.kind {
                    VIBERDEN_HALT_STEP_COMPLETE => Ok(Self::Resolved(HaltReason::StepComplete)),
                    VIBERDEN_HALT_TICKS_EXHAUSTED => Ok(Self::Resolved(HaltReason::TicksExhausted)),
                    VIBERDEN_HALT_EXTERNAL_INTERRUPT => Ok(Self::ExternalInterrupt),
                    VIBERDEN_HALT_COLD_BLOCK => Ok(Self::ColdBlock),
                    other => Err(AbiConversionError::InvalidHaltKind { raw: other }),
                }
            }
            VIBERDEN_HALT_SVC => {
                check_zero_u32(raw.kind, "opcode", raw.opcode)?;
                check_zero_u64(raw.kind, "fault_pc", raw.fault_pc)?;
                check_no_mem_or_internal_fields(raw)?;
                Ok(Self::Resolved(HaltReason::Svc { imm: raw.imm16 }))
            }
            VIBERDEN_HALT_BREAKPOINT => {
                check_zero_u32(raw.kind, "opcode", raw.opcode)?;
                check_no_mem_or_internal_fields(raw)?;
                Ok(Self::Resolved(HaltReason::Breakpoint {
                    pc: GuestVAddr::new(raw.fault_pc),
                    imm: raw.imm16,
                }))
            }
            VIBERDEN_HALT_UNDEFINED_INSTRUCTION | VIBERDEN_HALT_UNSUPPORTED_INSTRUCTION => {
                check_no_mem_or_internal_fields(raw)?;
                check_zero_u16(raw.kind, "imm16", raw.imm16)?;
                let pc = GuestVAddr::new(raw.fault_pc);
                if raw.kind == VIBERDEN_HALT_UNDEFINED_INSTRUCTION {
                    Ok(Self::Resolved(HaltReason::UndefinedInstruction {
                        pc,
                        opcode: raw.opcode,
                    }))
                } else {
                    Ok(Self::Resolved(HaltReason::UnsupportedInstruction {
                        pc,
                        opcode: raw.opcode,
                    }))
                }
            }
            VIBERDEN_HALT_MEMORY_FAULT => {
                check_zero_u32(raw.kind, "opcode", raw.opcode)?;
                check_zero_u32(raw.kind, "internal_fault_kind", raw.internal_fault_kind)?;
                check_zero_u16(raw.kind, "imm16", raw.imm16)?;
                let access = memory_access_from_raw(raw.memory_access)?;
                let kind = memory_fault_kind_from_raw(raw.memory_fault_kind)?;
                Ok(Self::Resolved(HaltReason::MemoryFault {
                    pc: GuestVAddr::new(raw.fault_pc),
                    fault: CpuMemoryFault {
                        addr: GuestVAddr::new(raw.fault_addr),
                        size: ByteLen::new(raw.fault_size),
                        access,
                        kind,
                    },
                }))
            }
            VIBERDEN_HALT_INTERNAL_FAULT => {
                check_zero_u32(raw.kind, "opcode", raw.opcode)?;
                check_zero_u64(raw.kind, "fault_pc", raw.fault_pc)?;
                check_zero_u64(raw.kind, "fault_addr", raw.fault_addr)?;
                check_zero_u64(raw.kind, "fault_size", raw.fault_size)?;
                check_zero_u32(raw.kind, "memory_access", raw.memory_access)?;
                check_zero_u32(raw.kind, "memory_fault_kind", raw.memory_fault_kind)?;
                check_zero_u16(raw.kind, "imm16", raw.imm16)?;
                let kind = internal_fault_kind_from_raw(raw.internal_fault_kind)?;
                Ok(Self::Resolved(HaltReason::InternalFault(kind)))
            }
            other => Err(AbiConversionError::InvalidHaltKind { raw: other }),
        }
    }
}

/// Returns the strict halt precedence rank (higher value wins):
/// `FfiCallbackPanic > InternalFault(*) > MemoryFault > Svc/Breakpoint/Undefined/Unsupported >
/// StepComplete/TicksExhausted > Interrupt`.
#[must_use]
pub const fn halt_priority(reason: HaltReason) -> u8 {
    match reason {
        HaltReason::InternalFault(InternalFaultKind::FfiCallbackPanic) => 6,
        HaltReason::InternalFault(_) => 5,
        HaltReason::MemoryFault { .. } => 4,
        HaltReason::Svc { .. }
        | HaltReason::Breakpoint { .. }
        | HaltReason::UndefinedInstruction { .. }
        | HaltReason::UnsupportedInstruction { .. } => 3,
        HaltReason::StepComplete | HaltReason::TicksExhausted => 2,
        HaltReason::Interrupt(_) => 1,
    }
}

/// Selects the higher-priority [`HaltReason`] under the strict synchronous > asynchronous
/// precedence rule (`[B5]`). On ties, `primary` is preserved.
#[must_use]
pub const fn select_highest_priority_halt(
    primary: HaltReason,
    secondary: HaltReason,
) -> HaltReason {
    if halt_priority(secondary) > halt_priority(primary) {
        secondary
    } else {
        primary
    }
}

#[cfg(test)]
mod tests {
    use viberden_types::cpu::{ActiveInterrupts, InterruptMask};

    use super::*;

    #[test]
    fn cpu_context_lossless_roundtrip_and_reserved_rejection() {
        let mut ctx = CpuContext::default();
        for i in 0..31_u64 {
            let idx = usize::try_from(i).unwrap();
            ctx.x[idx] = 0x1000_0000_0000_0000_u64 | (i << 8) | i;
        }
        ctx.sp = 0x0000_7FFF_F000_1230;
        ctx.pc = GuestVAddr::new(0x0000_0008_0001_0004);
        for i in 0..32_u128 {
            let idx = usize::try_from(i).unwrap();
            let lo = 0x0123_4567_89AB_CDEF_u128 ^ i;
            let hi = (0xFEDC_BA98_7654_3210_u128 ^ (i << 16)) << 64;
            ctx.v[idx] = hi | lo;
        }
        ctx.tpidr_el0 = 0xDEAD_BEEF_CAFE_BABE;
        ctx.tpidrro_el0 = 0x1122_3344_5566_7788;
        // Include reserved bits to prove lossless struct round-trip ([D1]).
        ctx.pstate = Pstate::new(0xF0FF_A55A);
        ctx.fpcr = Fpcr::new(0xFFFF_FFFF);
        ctx.fpsr = Fpsr::new(0x88FF_00FF);

        let raw = ViberdenCpuContext::from(&ctx);
        assert_eq!(raw.reserved, 0);
        // Verify little-endian [lo, hi] encoding for asymmetric V0.
        assert_eq!(raw.v[0][0], 0x0123_4567_89AB_CDEF);
        assert_eq!(raw.v[0][1], 0xFEDC_BA98_7654_3210);

        let roundtripped = CpuContext::try_from(&raw).unwrap();
        assert_eq!(roundtripped, ctx);

        // Non-zero reserved must fail closed.
        let mut bad = raw;
        bad.reserved = 0x8000_0001;
        assert_eq!(
            CpuContext::try_from(&bad),
            Err(AbiConversionError::NonZeroReserved {
                field: "reserved",
                value: 0x8000_0001,
            })
        );
    }

    #[test]
    fn memory_fault_roundtrip_and_invalid_fields() {
        let fault = CpuMemoryFault {
            addr: GuestVAddr::new(0x0000_0000_0040_1000),
            size: ByteLen::new(8),
            access: MemoryAccessKind::Write,
            kind: MemoryFaultKind::PermissionDenied,
        };
        let raw = ViberdenMemoryFaultOut::from(&fault);
        assert_eq!(CpuMemoryFault::try_from(&raw), Ok(fault));

        let mut bad_res = raw;
        bad_res.reserved = 1;
        assert_eq!(
            CpuMemoryFault::try_from(&bad_res),
            Err(AbiConversionError::NonZeroReserved {
                field: "reserved",
                value: 1
            })
        );

        let mut bad_access = raw;
        bad_access.access = 0;
        assert_eq!(
            CpuMemoryFault::try_from(&bad_access),
            Err(AbiConversionError::InvalidMemoryAccessKind { raw: 0 })
        );

        let mut bad_kind = raw;
        bad_kind.kind = 5;
        assert_eq!(
            CpuMemoryFault::try_from(&bad_kind),
            Err(AbiConversionError::InvalidMemoryFaultKind { raw: 5 })
        );
    }

    #[test]
    fn enum_roundtrips_and_invalid_discriminants() {
        for access in [
            MemoryAccessKind::Read,
            MemoryAccessKind::Write,
            MemoryAccessKind::Execute,
        ] {
            assert_eq!(
                memory_access_from_raw(memory_access_to_raw(access)),
                Ok(access)
            );
        }
        assert!(memory_access_from_raw(0).is_err());
        assert!(memory_access_from_raw(4).is_err());

        for kind in [
            MemoryFaultKind::Unmapped,
            MemoryFaultKind::PermissionDenied,
            MemoryFaultKind::Alignment,
            MemoryFaultKind::HostArenaFault,
        ] {
            assert_eq!(
                memory_fault_kind_from_raw(memory_fault_kind_to_raw(kind)),
                Ok(kind)
            );
        }
        assert!(memory_fault_kind_from_raw(0).is_err());
        assert!(memory_fault_kind_from_raw(5).is_err());

        for kind in [
            InternalFaultKind::FfiCallbackPanic,
            InternalFaultKind::BackendError,
            InternalFaultKind::InvalidState,
        ] {
            assert_eq!(
                internal_fault_kind_from_raw(internal_fault_kind_to_raw(kind)),
                Ok(kind)
            );
        }
        assert!(internal_fault_kind_from_raw(0).is_err());
        assert!(internal_fault_kind_from_raw(4).is_err());

        for op in [
            DataCacheOp::CleanAndInvalidateBySetWay,
            DataCacheOp::CleanAndInvalidateByVaToPoC,
            DataCacheOp::CleanBySetWay,
            DataCacheOp::CleanByVaToPoC,
            DataCacheOp::CleanByVaToPoU,
            DataCacheOp::CleanByVaToPoP,
            DataCacheOp::InvalidateBySetWay,
            DataCacheOp::InvalidateByVaToPoC,
            DataCacheOp::ZeroByVa,
        ] {
            assert_eq!(data_cache_op_from_raw(data_cache_op_to_raw(op)), Ok(op));
        }
        assert!(data_cache_op_from_raw(0).is_err());
        assert!(data_cache_op_from_raw(10).is_err());

        for op in [
            InstructionCacheOp::InvalidateByVaToPoU,
            InstructionCacheOp::InvalidateAllToPoU,
            InstructionCacheOp::InvalidateAllToPoUInnerShareable,
        ] {
            assert_eq!(
                instruction_cache_op_from_raw(instruction_cache_op_to_raw(op)),
                Ok(op)
            );
        }
        assert!(instruction_cache_op_from_raw(0).is_err());
        assert!(instruction_cache_op_from_raw(4).is_err());
    }

    #[test]
    fn halt_info_decodes_all_nine_variants_and_rejects_extra_fields() {
        // 1: StepComplete
        let h1 = ViberdenHaltInfo {
            kind: VIBERDEN_HALT_STEP_COMPLETE,
            ..ViberdenHaltInfo::default()
        };
        assert_eq!(
            RawHaltEvent::try_from(&h1),
            Ok(RawHaltEvent::Resolved(HaltReason::StepComplete))
        );

        // 2: TicksExhausted
        let h2 = ViberdenHaltInfo {
            kind: VIBERDEN_HALT_TICKS_EXHAUSTED,
            ..ViberdenHaltInfo::default()
        };
        assert_eq!(
            RawHaltEvent::try_from(&h2),
            Ok(RawHaltEvent::Resolved(HaltReason::TicksExhausted))
        );

        // 3: ExternalInterrupt
        let h3 = ViberdenHaltInfo {
            kind: VIBERDEN_HALT_EXTERNAL_INTERRUPT,
            ..ViberdenHaltInfo::default()
        };
        assert_eq!(
            RawHaltEvent::try_from(&h3),
            Ok(RawHaltEvent::ExternalInterrupt)
        );

        // 4: Svc
        let h4 = ViberdenHaltInfo {
            kind: VIBERDEN_HALT_SVC,
            imm16: 0x0021,
            ..ViberdenHaltInfo::default()
        };
        assert_eq!(
            RawHaltEvent::try_from(&h4),
            Ok(RawHaltEvent::Resolved(HaltReason::Svc { imm: 0x0021 }))
        );

        // 5: Breakpoint
        let h5 = ViberdenHaltInfo {
            kind: VIBERDEN_HALT_BREAKPOINT,
            fault_pc: 0x1004,
            imm16: 0x0BEE,
            ..ViberdenHaltInfo::default()
        };
        assert_eq!(
            RawHaltEvent::try_from(&h5),
            Ok(RawHaltEvent::Resolved(HaltReason::Breakpoint {
                pc: GuestVAddr::new(0x1004),
                imm: 0x0BEE,
            }))
        );

        // 6: UndefinedInstruction
        let h6 = ViberdenHaltInfo {
            kind: VIBERDEN_HALT_UNDEFINED_INSTRUCTION,
            fault_pc: 0x2000,
            opcode: 0x0000_0000,
            ..ViberdenHaltInfo::default()
        };
        assert_eq!(
            RawHaltEvent::try_from(&h6),
            Ok(RawHaltEvent::Resolved(HaltReason::UndefinedInstruction {
                pc: GuestVAddr::new(0x2000),
                opcode: 0,
            }))
        );

        // 7: UnsupportedInstruction
        let h7 = ViberdenHaltInfo {
            kind: VIBERDEN_HALT_UNSUPPORTED_INSTRUCTION,
            fault_pc: 0x2004,
            opcode: 0xD503_201F,
            ..ViberdenHaltInfo::default()
        };
        assert_eq!(
            RawHaltEvent::try_from(&h7),
            Ok(RawHaltEvent::Resolved(HaltReason::UnsupportedInstruction {
                pc: GuestVAddr::new(0x2004),
                opcode: 0xD503_201F,
            }))
        );
    }

    #[test]
    fn halt_info_decodes_fault_variants_and_rejects_invalid_kind() {
        // 8: MemoryFault
        let h8 = ViberdenHaltInfo {
            kind: VIBERDEN_HALT_MEMORY_FAULT,
            fault_pc: 0x3000,
            fault_addr: 0x9000,
            fault_size: 4,
            memory_access: VIBERDEN_MEM_ACCESS_EXECUTE,
            memory_fault_kind: VIBERDEN_MEM_FAULT_UNMAPPED,
            ..ViberdenHaltInfo::default()
        };
        assert_eq!(
            RawHaltEvent::try_from(&h8),
            Ok(RawHaltEvent::Resolved(HaltReason::MemoryFault {
                pc: GuestVAddr::new(0x3000),
                fault: CpuMemoryFault {
                    addr: GuestVAddr::new(0x9000),
                    size: ByteLen::new(4),
                    access: MemoryAccessKind::Execute,
                    kind: MemoryFaultKind::Unmapped,
                },
            }))
        );

        // 9: InternalFault
        let h9 = ViberdenHaltInfo {
            kind: VIBERDEN_HALT_INTERNAL_FAULT,
            internal_fault_kind: VIBERDEN_INTERNAL_FAULT_FFI_CALLBACK_PANIC,
            ..ViberdenHaltInfo::default()
        };
        assert_eq!(
            RawHaltEvent::try_from(&h9),
            Ok(RawHaltEvent::Resolved(HaltReason::InternalFault(
                InternalFaultKind::FfiCallbackPanic
            )))
        );

        let h10 = ViberdenHaltInfo {
            kind: VIBERDEN_HALT_COLD_BLOCK,
            ..ViberdenHaltInfo::default()
        };
        assert_eq!(RawHaltEvent::try_from(&h10), Ok(RawHaltEvent::ColdBlock));

        // Invalid kinds 0 and 11
        assert_eq!(
            RawHaltEvent::try_from(&ViberdenHaltInfo::default()),
            Err(AbiConversionError::InvalidHaltKind { raw: 0 })
        );
        let h11 = ViberdenHaltInfo {
            kind: 11,
            ..ViberdenHaltInfo::default()
        };
        assert_eq!(
            RawHaltEvent::try_from(&h11),
            Err(AbiConversionError::InvalidHaltKind { raw: 11 })
        );

        // Non-zero reserved
        let mut bad_res = ViberdenHaltInfo {
            kind: VIBERDEN_HALT_STEP_COMPLETE,
            ..ViberdenHaltInfo::default()
        };
        bad_res.reserved = 1;
        assert_eq!(
            RawHaltEvent::try_from(&bad_res),
            Err(AbiConversionError::NonZeroReserved {
                field: "reserved",
                value: 1,
            })
        );
    }

    fn assert_extra_field(info: &ViberdenHaltInfo, expected_field: &'static str) {
        assert_eq!(
            RawHaltEvent::try_from(info),
            Err(AbiConversionError::UnexpectedNonZeroField {
                kind: info.kind,
                field: expected_field,
            })
        );
    }

    #[test]
    fn halt_info_rejects_extra_non_zero_fields() {
        let h1 = ViberdenHaltInfo {
            kind: VIBERDEN_HALT_STEP_COMPLETE,
            ..ViberdenHaltInfo::default()
        };
        let h4 = ViberdenHaltInfo {
            kind: VIBERDEN_HALT_SVC,
            imm16: 0x0021,
            ..ViberdenHaltInfo::default()
        };
        let h5 = ViberdenHaltInfo {
            kind: VIBERDEN_HALT_BREAKPOINT,
            fault_pc: 0x1004,
            imm16: 0x0BEE,
            ..ViberdenHaltInfo::default()
        };
        let h6 = ViberdenHaltInfo {
            kind: VIBERDEN_HALT_UNDEFINED_INSTRUCTION,
            fault_pc: 0x2000,
            opcode: 0,
            ..ViberdenHaltInfo::default()
        };
        let h8 = ViberdenHaltInfo {
            kind: VIBERDEN_HALT_MEMORY_FAULT,
            fault_pc: 0x3000,
            fault_addr: 0x9000,
            fault_size: 4,
            memory_access: VIBERDEN_MEM_ACCESS_EXECUTE,
            memory_fault_kind: VIBERDEN_MEM_FAULT_UNMAPPED,
            ..ViberdenHaltInfo::default()
        };

        let mut bad = h1;
        bad.opcode = 1;
        assert_extra_field(&bad, "opcode");
        let mut bad = h1;
        bad.fault_pc = 1;
        assert_extra_field(&bad, "fault_pc");
        let mut bad = h1;
        bad.imm16 = 1;
        assert_extra_field(&bad, "imm16");
        let mut bad = h4;
        bad.fault_addr = 1;
        assert_extra_field(&bad, "fault_addr");
        let mut bad = h5;
        bad.opcode = 1;
        assert_extra_field(&bad, "opcode");
        let mut bad = h6;
        bad.imm16 = 1;
        assert_extra_field(&bad, "imm16");
        let mut bad = h8;
        bad.opcode = 1;
        assert_extra_field(&bad, "opcode");
        let mut bad = h8;
        bad.internal_fault_kind = 1;
        assert_extra_field(&bad, "internal_fault_kind");
        let mut bad = h8;
        bad.imm16 = 1;
        assert_extra_field(&bad, "imm16");
    }

    #[test]
    fn halt_info_internal_fault_rejects_extra_non_zero_fields() {
        let h9 = ViberdenHaltInfo {
            kind: VIBERDEN_HALT_INTERNAL_FAULT,
            internal_fault_kind: VIBERDEN_INTERNAL_FAULT_FFI_CALLBACK_PANIC,
            ..ViberdenHaltInfo::default()
        };
        let mut bad = h9;
        bad.fault_pc = 1;
        assert!(matches!(
            RawHaltEvent::try_from(&bad),
            Err(AbiConversionError::UnexpectedNonZeroField {
                field: "fault_pc",
                ..
            })
        ));
        let mut bad = h9;
        bad.fault_size = 1;
        assert!(matches!(
            RawHaltEvent::try_from(&bad),
            Err(AbiConversionError::UnexpectedNonZeroField {
                field: "fault_size",
                ..
            })
        ));
        let mut bad = h9;
        bad.memory_access = 1;
        assert!(matches!(
            RawHaltEvent::try_from(&bad),
            Err(AbiConversionError::UnexpectedNonZeroField {
                field: "memory_access",
                ..
            })
        ));
        let mut bad = h9;
        bad.memory_fault_kind = 1;
        assert!(matches!(
            RawHaltEvent::try_from(&bad),
            Err(AbiConversionError::UnexpectedNonZeroField {
                field: "memory_fault_kind",
                ..
            })
        ));
        let mut bad = h9;
        bad.imm16 = 1;
        assert!(matches!(
            RawHaltEvent::try_from(&bad),
            Err(AbiConversionError::UnexpectedNonZeroField { field: "imm16", .. })
        ));
        let mut bad = h9;
        bad.opcode = 1;
        assert!(matches!(
            RawHaltEvent::try_from(&bad),
            Err(AbiConversionError::UnexpectedNonZeroField {
                field: "opcode",
                ..
            })
        ));
        let mut bad = h9;
        bad.fault_addr = 1;
        assert!(matches!(
            RawHaltEvent::try_from(&bad),
            Err(AbiConversionError::UnexpectedNonZeroField {
                field: "fault_addr",
                ..
            })
        ));
    }

    #[test]
    fn halt_priority_enforces_strict_ordering() {
        let panic = HaltReason::InternalFault(InternalFaultKind::FfiCallbackPanic);
        let backend = HaltReason::InternalFault(InternalFaultKind::BackendError);
        let mem = HaltReason::MemoryFault {
            pc: GuestVAddr::new(0x1000),
            fault: CpuMemoryFault {
                addr: GuestVAddr::new(0x2000),
                size: ByteLen::new(4),
                access: MemoryAccessKind::Read,
                kind: MemoryFaultKind::Unmapped,
            },
        };
        let svc = HaltReason::Svc { imm: 1 };
        let step = HaltReason::StepComplete;
        let irq = HaltReason::Interrupt(ActiveInterrupts::new(InterruptMask::IRQ).unwrap());

        assert!(halt_priority(panic) > halt_priority(backend));
        assert!(halt_priority(backend) > halt_priority(mem));
        assert!(halt_priority(mem) > halt_priority(svc));
        assert!(halt_priority(svc) > halt_priority(step));
        assert!(halt_priority(step) > halt_priority(irq));

        assert_eq!(select_highest_priority_halt(mem, panic), panic);
        assert_eq!(select_highest_priority_halt(panic, mem), panic);
        assert_eq!(select_highest_priority_halt(irq, step), step);
        // Tie preserves primary.
        assert_eq!(
            select_highest_priority_halt(HaltReason::StepComplete, HaltReason::TicksExhausted),
            HaltReason::StepComplete
        );
    }

    #[test]
    fn conversion_error_display_and_error_trait() {
        let cases = [
            AbiConversionError::NonZeroReserved {
                field: "_reserved",
                value: 1,
            },
            AbiConversionError::InvalidHaltKind { raw: 99 },
            AbiConversionError::UnexpectedNonZeroField {
                kind: 1,
                field: "opcode",
            },
            AbiConversionError::InvalidMemoryAccessKind { raw: 0 },
            AbiConversionError::InvalidMemoryFaultKind { raw: 0 },
            AbiConversionError::InvalidInternalFaultKind { raw: 0 },
            AbiConversionError::InvalidDataCacheOp { raw: 0 },
            AbiConversionError::InvalidInstructionCacheOp { raw: 0 },
        ];
        for err in cases {
            assert_ne!(err.to_string(), "");
            let dyn_err: &dyn Error = &err;
            assert!(dyn_err.source().is_none());
        }
    }
}
