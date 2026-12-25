//! CPU interrupt masks, structured memory/internal faults, and [`HaltReason`] contracts.
//!
//! Pure Layer 1 types shared across `viberden-cpu-interp`, `viberden-cpu-dynarmic`,
//! `viberden-memory-model`, and `viberden-hos` (`docs/architecture.md` §3.1, §6.1–§6.3, §9.2).

use std::fmt;
use std::num::NonZeroU32;

use crate::addr::{ByteLen, GuestVAddr};

/// Bitmask of pending or requested CPU interrupts.
///
/// Unknown bits are rejected at construction via [`Self::from_bits`] (fail-closed).
#[repr(transparent)]
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Hash)]
pub struct InterruptMask(u32);

impl InterruptMask {
    /// No interrupt bits set.
    pub const NONE: Self = Self(0);
    /// Kernel / timer / IPI interrupt forwarded to the scheduler (bit 0).
    pub const IRQ: Self = Self(0x0000_0001);
    /// `SessionCoordinator` pause-boundary request (`docs/architecture.md` §3.1, §9.2, bit 1).
    pub const PAUSE: Self = Self(0x0000_0002);
    /// `SessionCoordinator` stop request (`StoppingProducers`, `docs/architecture.md` §3, bit 2).
    pub const STOP: Self = Self(0x0000_0004);
    /// Scheduler or debugger local time-slice break (bit 3).
    pub const BREAK_LOOP: Self = Self(0x0000_0008);
    /// Bitwise union of all known interrupt bits (`0x0000_000F`).
    pub const ALL_KNOWN: Self = Self(0x0000_000F);

    /// Constructs a mask from raw bits, returning `None` if any unknown bit outside
    /// [`Self::ALL_KNOWN`] is set.
    #[must_use]
    pub const fn from_bits(bits: u32) -> Option<Self> {
        if (bits & !Self::ALL_KNOWN.0) != 0 {
            return None;
        }
        Some(Self(bits))
    }

    /// Returns the raw bitmask value.
    #[must_use]
    pub const fn bits(self) -> u32 {
        self.0
    }

    /// Returns `true` when no interrupt bits are set.
    #[must_use]
    pub const fn is_empty(self) -> bool {
        self.0 == 0
    }

    /// Returns `true` if all bits in `other` are set in `self`.
    #[must_use]
    pub const fn contains(self, other: Self) -> bool {
        (self.0 & other.0) == other.0
    }

    /// Returns `true` if `self` and `other` share at least one set bit.
    #[must_use]
    pub const fn intersects(self, other: Self) -> bool {
        (self.0 & other.0) != 0
    }

    /// Returns the bitwise union (`self | other`).
    #[must_use]
    pub const fn union(self, other: Self) -> Self {
        Self(self.0 | other.0)
    }

    /// Returns the bitwise difference (`self & !other`).
    #[must_use]
    pub const fn difference(self, other: Self) -> Self {
        Self(self.0 & !other.0)
    }
}

impl fmt::Display for InterruptMask {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if self.is_empty() {
            return f.write_str("NONE");
        }
        let mut first = true;
        for (flag, name) in [
            (Self::IRQ, "IRQ"),
            (Self::PAUSE, "PAUSE"),
            (Self::STOP, "STOP"),
            (Self::BREAK_LOOP, "BREAK_LOOP"),
        ] {
            if self.contains(flag) {
                if !first {
                    f.write_str("|")?;
                }
                f.write_str(name)?;
                first = false;
            }
        }
        Ok(())
    }
}

/// Guaranteed non-empty [`InterruptMask`], backed by [`NonZeroU32`] (4-byte niche in `Option`).
///
/// Makes an empty [`HaltReason::Interrupt`] unrepresentable at compile time.
#[repr(transparent)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct ActiveInterrupts(NonZeroU32);

impl ActiveInterrupts {
    /// Converts a non-empty [`InterruptMask`] into [`ActiveInterrupts`], returning `None` if empty.
    #[must_use]
    pub const fn new(mask: InterruptMask) -> Option<Self> {
        match NonZeroU32::new(mask.bits()) {
            Some(nz) => Some(Self(nz)),
            None => None,
        }
    }

    /// Validates `bits` against [`InterruptMask::ALL_KNOWN`] and requires at least one bit set.
    #[must_use]
    pub const fn from_bits(bits: u32) -> Option<Self> {
        match InterruptMask::from_bits(bits) {
            Some(mask) => Self::new(mask),
            None => None,
        }
    }

    /// Returns the underlying non-empty [`InterruptMask`].
    #[must_use]
    pub const fn mask(self) -> InterruptMask {
        InterruptMask(self.0.get())
    }

    /// Returns the raw non-zero bitmask value.
    #[must_use]
    pub const fn bits(self) -> u32 {
        self.0.get()
    }

    /// Returns `true` if all bits in `other` are set in `self`.
    #[must_use]
    pub const fn contains(self, other: InterruptMask) -> bool {
        self.mask().contains(other)
    }

    /// Returns `true` if `self` and `other` share at least one set bit.
    #[must_use]
    pub const fn intersects(self, other: InterruptMask) -> bool {
        self.mask().intersects(other)
    }
}

impl fmt::Display for ActiveInterrupts {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.mask().fmt(f)
    }
}

/// Kind of guest memory operation that caused a [`CpuMemoryFault`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum MemoryAccessKind {
    /// Data load.
    Read,
    /// Data store (including exclusive store and cache-zeroing writes).
    Write,
    /// Instruction fetch.
    Execute,
}

impl fmt::Display for MemoryAccessKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Read => f.write_str("Read"),
            Self::Write => f.write_str("Write"),
            Self::Execute => f.write_str("Execute"),
        }
    }
}

/// Architectural or host-backing cause of a [`CpuMemoryFault`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum MemoryFaultKind {
    /// Virtual address is not mapped in the guest page table (or overflows address space).
    Unmapped,
    /// Mapping exists but lacks the required `Read`/`Write`/`Execute` permission.
    PermissionDenied,
    /// Access violated required alignment.
    Alignment,
    /// Host backing or coherence failure while servicing a guest memory access.
    HostArenaFault,
}

impl fmt::Display for MemoryFaultKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Unmapped => f.write_str("Unmapped"),
            Self::PermissionDenied => f.write_str("PermissionDenied"),
            Self::Alignment => f.write_str("Alignment"),
            Self::HostArenaFault => f.write_str("HostArenaFault"),
        }
    }
}

/// Whether an atomic, exclusive or ordered access of `size` bytes at `addr` is one that the
/// processor does in one step. Any other faults.
///
/// The address need not be a multiple of the size: with `FEAT_LSE2`, as in the processor of
/// Switch 2, it is enough that all bytes are in one aligned block of 16, and Ocarina of Time counts
/// references at such addresses. The older processor of Switch 1 faults there, which no program
/// that runs on it can depend on.
#[must_use]
pub const fn is_single_copy_atomic(addr: GuestVAddr, size: u64) -> bool {
    (addr.get() & 15).saturating_add(size) <= 16
}

/// Structured guest memory fault returned without OS signal handlers (`docs/architecture.md` §6.3).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct CpuMemoryFault {
    /// Faulting guest virtual address.
    pub addr: GuestVAddr,
    /// Access size in bytes.
    pub size: ByteLen,
    /// Operation kind (`Read`, `Write`, `Execute`).
    pub access: MemoryAccessKind,
    /// Fault classification.
    pub kind: MemoryFaultKind,
}

impl CpuMemoryFault {
    /// The fault of an atomic, exclusive or ordered access that is not [`is_single_copy_atomic`].
    ///
    /// # Errors
    ///
    /// With that fault.
    pub const fn check_atomic(
        addr: GuestVAddr,
        size: u64,
        access: MemoryAccessKind,
    ) -> Result<(), Self> {
        if is_single_copy_atomic(addr, size) {
            return Ok(());
        }
        Err(Self {
            addr,
            size: ByteLen::new(size),
            access,
            kind: MemoryFaultKind::Alignment,
        })
    }
}

impl fmt::Display for CpuMemoryFault {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "{} {} at {} ({} bytes)",
            self.kind,
            self.access,
            self.addr,
            self.size.get()
        )
    }
}

/// Fatal backend or FFI-boundary error reported via [`HaltReason::InternalFault`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum InternalFaultKind {
    /// A Rust panic was caught at an `extern "C"` FFI callback boundary instead of unwinding.
    FfiCallbackPanic,
    /// Unrecoverable CPU backend / ABI error.
    BackendError,
    /// Violated internal state machine invariant.
    InvalidState,
}

impl fmt::Display for InternalFaultKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::FfiCallbackPanic => f.write_str("FfiCallbackPanic"),
            Self::BackendError => f.write_str("BackendError"),
            Self::InvalidState => f.write_str("InvalidState"),
        }
    }
}

/// Reason a CPU core exited `run()` or `step()`.
///
/// Both `InterpA64` and `DynarmicA64` report all synchronous traps and asynchronous interrupts
/// through this single enum so the kernel never re-enters from inside a JIT callback.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum HaltReason {
    /// `step()` retired one instruction normally.
    StepComplete,
    /// Deterministic cycle/tick budget expired normally in `run()` (`docs/architecture.md` §3.1, §6.2).
    TicksExhausted,
    /// Asynchronous non-empty interrupt stop.
    Interrupt(ActiveInterrupts),
    /// Supervisor call `SVC #imm16`; `context.pc == svc_pc + 4`.
    Svc {
        /// 16-bit immediate operand from the `SVC` encoding.
        imm: u16,
    },
    /// Software breakpoint `BRK #imm16`; `context.pc == pc`.
    Breakpoint {
        /// Address of the `BRK` instruction.
        pc: GuestVAddr,
        /// 16-bit immediate operand extracted from `(opcode >> 5) & 0xFFFF`.
        imm: u16,
    },
    /// Architecturally undefined instruction encoding (`docs/architecture.md` §6.2); `context.pc == pc`.
    UndefinedInstruction {
        /// Address of the undefined instruction.
        pc: GuestVAddr,
        /// Raw 32-bit little-endian instruction word.
        opcode: u32,
    },
    /// Valid AArch64 encoding not yet implemented by the backend (`docs/architecture.md` §6.2);
    /// `context.pc == pc`.
    UnsupportedInstruction {
        /// Address of the unsupported instruction.
        pc: GuestVAddr,
        /// Raw 32-bit little-endian instruction word.
        opcode: u32,
    },
    /// Structured guest memory fault (`docs/architecture.md` §6.3); `context.pc == pc` in precise mode.
    MemoryFault {
        /// Program counter of the faulting instruction (or block boundary in non-precise fast mode).
        pc: GuestVAddr,
        /// Detailed memory fault payload.
        fault: CpuMemoryFault,
    },
    /// Fatal backend or FFI error (`docs/architecture.md` §6.3, no panic across FFI).
    InternalFault(InternalFaultKind),
}

impl fmt::Display for HaltReason {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::StepComplete => f.write_str("StepComplete"),
            Self::TicksExhausted => f.write_str("TicksExhausted"),
            Self::Interrupt(active) => write!(f, "Interrupt({active})"),
            Self::Svc { imm } => write!(f, "Svc(0x{imm:04x})"),
            Self::Breakpoint { pc, imm } => write!(f, "Breakpoint(pc={pc}, imm=0x{imm:04x})"),
            Self::UndefinedInstruction { pc, opcode } => {
                write!(f, "UndefinedInstruction(pc={pc}, opcode=0x{opcode:08x})")
            }
            Self::UnsupportedInstruction { pc, opcode } => {
                write!(f, "UnsupportedInstruction(pc={pc}, opcode=0x{opcode:08x})")
            }
            Self::MemoryFault { pc, fault } => write!(f, "MemoryFault(pc={pc}, {fault})"),
            Self::InternalFault(kind) => write!(f, "InternalFault({kind})"),
        }
    }
}

#[cfg(test)]
mod tests {
    use std::mem::size_of;

    use super::*;

    #[test]
    fn interrupt_mask_operations_and_fail_closed_from_bits() {
        assert_eq!(InterruptMask::default(), InterruptMask::NONE);
        assert!(InterruptMask::NONE.is_empty());
        assert_eq!(InterruptMask::NONE.bits(), 0);
        assert_eq!(InterruptMask::ALL_KNOWN.bits(), 0x0000_000F);

        // Known bits succeed.
        assert_eq!(InterruptMask::from_bits(0), Some(InterruptMask::NONE));
        assert_eq!(InterruptMask::from_bits(0x1), Some(InterruptMask::IRQ));
        assert_eq!(InterruptMask::from_bits(0x2), Some(InterruptMask::PAUSE));
        assert_eq!(InterruptMask::from_bits(0x4), Some(InterruptMask::STOP));
        assert_eq!(
            InterruptMask::from_bits(0x8),
            Some(InterruptMask::BREAK_LOOP)
        );
        assert_eq!(
            InterruptMask::from_bits(0xF),
            Some(InterruptMask::ALL_KNOWN)
        );

        // Unknown bits fail closed.
        assert_eq!(InterruptMask::from_bits(0x10), None);
        assert_eq!(InterruptMask::from_bits(0x8000_0000), None);
        assert_eq!(InterruptMask::from_bits(u32::MAX), None);

        // Set algebra: union (including overlapping bits to distinguish `|` from `^`),
        // difference, contains, intersects.
        let irq_pause = InterruptMask::IRQ.union(InterruptMask::PAUSE);
        assert_eq!(irq_pause.union(InterruptMask::IRQ), irq_pause);
        assert!(!irq_pause.is_empty());
        assert_eq!(irq_pause.bits(), 0x3);
        assert!(irq_pause.contains(InterruptMask::IRQ));
        assert!(irq_pause.contains(InterruptMask::PAUSE));
        assert!(irq_pause.contains(irq_pause));
        assert!(!irq_pause.contains(InterruptMask::STOP));
        assert!(!irq_pause.contains(InterruptMask::ALL_KNOWN));

        assert!(irq_pause.intersects(InterruptMask::IRQ));
        assert!(irq_pause.intersects(InterruptMask::PAUSE.union(InterruptMask::STOP)));
        assert!(!irq_pause.intersects(InterruptMask::STOP));
        assert!(!irq_pause.intersects(InterruptMask::NONE));

        let only_irq = irq_pause.difference(InterruptMask::PAUSE);
        assert_eq!(only_irq, InterruptMask::IRQ);
        assert_eq!(
            InterruptMask::ALL_KNOWN.difference(irq_pause),
            InterruptMask::STOP.union(InterruptMask::BREAK_LOOP)
        );
    }

    #[test]
    fn interrupt_mask_display_formats_empty_single_and_combined() {
        assert_eq!(InterruptMask::NONE.to_string(), "NONE");
        assert_eq!(InterruptMask::IRQ.to_string(), "IRQ");
        assert_eq!(InterruptMask::PAUSE.to_string(), "PAUSE");
        assert_eq!(InterruptMask::STOP.to_string(), "STOP");
        assert_eq!(InterruptMask::BREAK_LOOP.to_string(), "BREAK_LOOP");
        assert_eq!(
            InterruptMask::IRQ.union(InterruptMask::STOP).to_string(),
            "IRQ|STOP"
        );
        assert_eq!(
            InterruptMask::ALL_KNOWN.to_string(),
            "IRQ|PAUSE|STOP|BREAK_LOOP"
        );
    }

    #[test]
    fn active_interrupts_niche_and_non_empty_invariant() {
        assert_eq!(size_of::<ActiveInterrupts>(), 4);
        assert_eq!(size_of::<Option<ActiveInterrupts>>(), 4);

        assert_eq!(ActiveInterrupts::new(InterruptMask::NONE), None);
        assert_eq!(ActiveInterrupts::from_bits(0), None);
        assert_eq!(ActiveInterrupts::from_bits(0x10), None);

        let active = ActiveInterrupts::from_bits(0x5).unwrap();
        assert_eq!(active.bits(), 0x5);
        assert_eq!(active.mask(), InterruptMask::IRQ.union(InterruptMask::STOP));
        assert!(active.contains(InterruptMask::IRQ));
        assert!(active.contains(InterruptMask::STOP));
        assert!(!active.contains(InterruptMask::PAUSE));
        assert!(active.intersects(InterruptMask::IRQ.union(InterruptMask::PAUSE)));
        assert!(!active.intersects(InterruptMask::PAUSE));
        assert_eq!(active.to_string(), "IRQ|STOP");

        assert_eq!(
            ActiveInterrupts::new(InterruptMask::BREAK_LOOP),
            ActiveInterrupts::from_bits(0x8)
        );
    }

    #[test]
    fn an_atomic_access_stays_in_sixteen_bytes() {
        for size in [1_u64, 2, 4, 8, 16] {
            for offset in 0..32 {
                let addr = GuestVAddr::new(0x2000 + offset);
                let (first, last) = (offset / 16, (offset + size - 1) / 16);
                let access = MemoryAccessKind::Write;
                let checked = CpuMemoryFault::check_atomic(addr, size, access);
                if first == last {
                    assert_eq!(checked, Ok(()), "{size} bytes at {addr:?}");
                } else {
                    let fault = CpuMemoryFault {
                        addr,
                        size: ByteLen::new(size),
                        access,
                        kind: MemoryFaultKind::Alignment,
                    };
                    assert_eq!(checked, Err(fault), "{size} bytes at {addr:?}");
                }
            }
        }
    }

    #[test]
    fn fault_types_and_all_halt_reason_variants_display_and_equality() {
        assert_eq!(MemoryAccessKind::Read.to_string(), "Read");
        assert_eq!(MemoryAccessKind::Write.to_string(), "Write");
        assert_eq!(MemoryAccessKind::Execute.to_string(), "Execute");

        assert_eq!(MemoryFaultKind::Unmapped.to_string(), "Unmapped");
        assert_eq!(
            MemoryFaultKind::PermissionDenied.to_string(),
            "PermissionDenied"
        );
        assert_eq!(MemoryFaultKind::Alignment.to_string(), "Alignment");
        assert_eq!(
            MemoryFaultKind::HostArenaFault.to_string(),
            "HostArenaFault"
        );

        assert_eq!(
            InternalFaultKind::FfiCallbackPanic.to_string(),
            "FfiCallbackPanic"
        );
        assert_eq!(InternalFaultKind::BackendError.to_string(), "BackendError");
        assert_eq!(InternalFaultKind::InvalidState.to_string(), "InvalidState");

        let fault = CpuMemoryFault {
            addr: GuestVAddr::new(0x0000_0000_1234_5678),
            size: ByteLen::new(8),
            access: MemoryAccessKind::Write,
            kind: MemoryFaultKind::PermissionDenied,
        };
        assert_eq!(
            fault.to_string(),
            "PermissionDenied Write at 0x0000000012345678 (8 bytes)"
        );

        let active_irq = ActiveInterrupts::new(InterruptMask::IRQ).unwrap();
        let pc = GuestVAddr::new(0x0000_0008_0000_1004);

        let variants = [
            (HaltReason::StepComplete, "StepComplete"),
            (HaltReason::TicksExhausted, "TicksExhausted"),
            (HaltReason::Interrupt(active_irq), "Interrupt(IRQ)"),
            (HaltReason::Svc { imm: 0x0021 }, "Svc(0x0021)"),
            (
                HaltReason::Breakpoint { pc, imm: 0x0042 },
                "Breakpoint(pc=0x0000000800001004, imm=0x0042)",
            ),
            (
                HaltReason::UndefinedInstruction {
                    pc,
                    opcode: 0xDEAD_BEEF,
                },
                "UndefinedInstruction(pc=0x0000000800001004, opcode=0xdeadbeef)",
            ),
            (
                HaltReason::UnsupportedInstruction {
                    pc,
                    opcode: 0xD503_201F,
                },
                "UnsupportedInstruction(pc=0x0000000800001004, opcode=0xd503201f)",
            ),
            (
                HaltReason::MemoryFault { pc, fault },
                "MemoryFault(pc=0x0000000800001004, PermissionDenied Write at 0x0000000012345678 (8 bytes))",
            ),
            (
                HaltReason::InternalFault(InternalFaultKind::FfiCallbackPanic),
                "InternalFault(FfiCallbackPanic)",
            ),
        ];

        for (reason, expected) in variants {
            assert_eq!(reason.to_string(), expected);
            assert_eq!(reason, reason);
        }
        assert_ne!(HaltReason::StepComplete, HaltReason::TicksExhausted);
    }
}
