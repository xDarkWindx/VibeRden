//! Which instructions of the guest must not run on the host as they are.
//!
//! Every replacement is one word in the place of another, so nothing moves and no branch changes.
//! Text sections hold data now and then; a word there that looks like one of these reads as its
//! replacement. The encodings below do not turn up in constants or tables in practice, and `Vibeden`
//! replaces the same words.

/// `BRK #0x4243`, which stops the guest before the instruction it stands for.
pub const TRAP: u32 = 0xD420_0000 | (0x4243 << 5);

const SVC: u32 = 0xD400_0001;
const SVC_MASK: u32 = 0xFFE0_001F;

/// Clears the register number of `MRS`, `MSR` and `SYS`.
const SYSTEM_MASK: u32 = 0xFFFF_FFE0;
const MRS_TPIDR_EL0: u32 = 0xD53B_D040;
const MRS_TPIDRRO_EL0: u32 = 0xD53B_D060;
const MSR_TPIDR_EL0: u32 = 0xD51B_D040;
const MRS_CNTFRQ_EL0: u32 = 0xD53B_E000;
const MRS_CNTPCT_EL0: u32 = 0xD53B_E020;
const MRS_CNTVCT_EL0: u32 = 0xD53B_E040;
const MRS_CTR_EL0: u32 = 0xD53B_0020;
const MRS_DCZID_EL0: u32 = 0xD53B_00E0;
const IC_IVAU: u32 = 0xD50B_7520;

/// What the host runs instead of `word`, `None` if that is `word` itself.
///
/// While the guest runs, the host's `TPIDR_EL0` holds what the guest finds in `TPIDRRO_EL0`, the
/// address of its thread-local region: programs read it for every lock they take, and Linux gives a
/// program no way to set the read-only register. The guest's own `TPIDR_EL0`, which hardly any
/// program uses, traps.
#[must_use]
pub const fn replacement(word: u32) -> Option<u32> {
    if word & SVC_MASK == SVC {
        return Some(TRAP);
    }
    match word & SYSTEM_MASK {
        MRS_TPIDRRO_EL0 => Some(MRS_TPIDR_EL0 | (word & !SYSTEM_MASK)),
        MRS_TPIDR_EL0 | MSR_TPIDR_EL0 | MRS_CNTFRQ_EL0 | MRS_CNTPCT_EL0 | MRS_CNTVCT_EL0
        | MRS_CTR_EL0 | MRS_DCZID_EL0 | IC_IVAU => Some(TRAP),
        _ => None,
    }
}

/// An exclusive load or store, by the register with its address.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Exclusive {
    pub is_store: bool,
    /// Bytes of the access, both registers of a pair together.
    pub bytes: u8,
    /// Number of the address register, 31 for `SP`.
    pub base: u8,
}

/// `word` as `LDXR`, `STXR` or one of their kin (`LDAXR`, `STLXP`...).
#[must_use]
pub const fn exclusive(word: u32) -> Option<Exclusive> {
    // Bits 29 to 23 are 0010000: load/store exclusive, not ordered (bit 23).
    if word & 0x3F80_0000 != 0x0800_0000 {
        return None;
    }
    let size = word >> 30;
    let is_pair = word & (1 << 21) != 0;
    if is_pair && size < 2 {
        // `CASP`.
        return None;
    }
    let bytes = match (size, is_pair) {
        (0, _) => 1,
        (1, _) => 2,
        (2, false) => 4,
        (3, true) => 16,
        _ => 8,
    };
    let [low, high, ..] = word.to_le_bytes();
    Some(Exclusive {
        is_store: word & (1 << 22) == 0,
        bytes,
        base: (low >> 5) | ((high & 0b11) << 3),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn calls_and_the_registers_that_the_host_owns_do_not_run_as_they_are() {
        // `BRK #imm16` is 0xD4200000 | imm16 << 5.
        assert_eq!(TRAP, 0xD420_0000 | (0x4243 << 5));
        assert_eq!(replacement(0xD400_0001), Some(TRAP), "svc #0");
        assert_eq!(replacement(0xD400_0421), Some(TRAP), "svc #0x21");
        assert_eq!(replacement(0xD41F_FFE1), Some(TRAP), "svc #0xffff");
        assert_eq!(
            replacement(0xD53B_D068),
            Some(0xD53B_D048),
            "mrs x8, tpidrro_el0 becomes mrs x8, tpidr_el0"
        );
        for trapped in [
            0xD53B_D041, // mrs x1, tpidr_el0
            0xD51B_D05F, // msr tpidr_el0, xzr
            0xD53B_E000, // mrs x0, cntfrq_el0
            0xD53B_E03E, // mrs x30, cntpct_el0
            0xD53B_E040, // mrs x0, cntvct_el0
            0xD53B_0022, // mrs x2, ctr_el0
            0xD53B_00E3, // mrs x3, dczid_el0
            0xD50B_7520, // ic ivau, x0
        ] {
            assert_eq!(replacement(trapped), Some(TRAP), "{trapped:#010x}");
        }
    }

    #[test]
    fn everything_else_runs_as_it_is() {
        for kept in [
            0xD503_201F, // nop
            0xD420_0000, // brk #0
            0xD400_0002, // hvc #0
            0xD400_0003, // smc #0
            0xD440_0000, // hlt #0
            0xD53B_4200, // mrs x0, nzcv
            0xD53B_4400, // mrs x0, fpcr
            0xD51B_4420, // msr fpsr, x0
            0xD50B_7B20, // dc cvau, x0
            0xD50B_7420, // dc zva, x0
            0xD503_3FDF, // isb
            0xC85F_7C00, // ldxr x0, [x0]
        ] {
            assert_eq!(replacement(kept), None, "{kept:#010x}");
        }
    }

    #[test]
    fn exclusive_accesses_are_told_apart_with_size_and_address() {
        let of = |is_store, bytes, base| {
            Some(Exclusive {
                is_store,
                bytes,
                base,
            })
        };
        assert_eq!(exclusive(0x085F_7C41), of(false, 1, 2), "ldxrb w1, [x2]");
        assert_eq!(exclusive(0x4800_7C41), of(true, 2, 2), "stxrh w0, w1, [x2]");
        assert_eq!(exclusive(0x885F_FC41), of(false, 4, 2), "ldaxr w1, [x2]");
        assert_eq!(
            exclusive(0xC803_FFE2),
            of(true, 8, 31),
            "stlxr w3, x2, [sp]"
        );
        assert_eq!(exclusive(0x887F_0C41), of(false, 8, 2), "ldxp w1, w3, [x2]");
        assert_eq!(
            exclusive(0xC820_0F01),
            of(true, 16, 24),
            "stxp w0, x1, x3, [x24]"
        );
        for other in [
            0x88DF_FC41, // ldar w1, [x2]
            0xC89F_FC41, // stlr x1, [x2]
            0xF940_0041, // ldr x1, [x2]
            0x0860_7C42, // casp w0, w1, w2, w3, [x2]
            0xC8A0_7C41, // cas x0, x1, [x2]
        ] {
            assert_eq!(exclusive(other), None, "{other:#010x}");
        }
    }
}
