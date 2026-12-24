//! Top-level AArch64 (`A64`) instruction decoder separating `Undefined` vs `Unsupported`
//! encodings and decoding the Branches, Exception Generating & System group.

use viberden_types::cpu::{DataCacheOp, InstructionCacheOp};

use crate::exec_atomic::AtomicInst;
use crate::exec_dp_imm::DpImmInst;
use crate::exec_dp_reg::DpRegInst;
use crate::exec_fp_simd::FpSimdInst;
use crate::exec_ldst::LdStInst;
use crate::exec_neon::NeonInst;

/// EL0 system registers readable via `MRS`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum SysReg {
    TpidrEl0,
    TpidrroEl0,
    CntpctEl0,
    CntvctEl0,
    CntfrqEl0,
    CtrEl0,
    DczidEl0,
    Nzcv,
    Daif,
    Fpcr,
    Fpsr,
}

/// EL0 system registers writable via `MSR`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum WritableSysReg {
    TpidrEl0,
    Nzcv,
    Fpcr,
    Fpsr,
}

/// Decoded A64 Branches, Exception Generating & System instruction.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum BranchSysInst {
    BranchImm {
        offset: i64,
        link: bool,
    },
    BranchCond {
        offset: i64,
        cond: u8,
    },
    CompareBranch {
        offset: i64,
        rt: u8,
        is_64: bool,
        is_nz: bool,
    },
    TestBranch {
        offset: i64,
        rt: u8,
        bit: u32,
        is_nz: bool,
    },
    BranchReg {
        rn: u8,
        link: bool,
    },
    Svc {
        imm: u16,
    },
    Brk {
        imm: u16,
    },
    Nop,
    /// `DMB` or `DSB`.
    Barrier,
    Clrex,
    Isb,
    DataCache {
        op: DataCacheOp,
        rt: u8,
    },
    InstCache {
        op: InstructionCacheOp,
        rt: u8,
    },
    Mrs {
        rt: u8,
        reg: SysReg,
    },
    Msr {
        rt: u8,
        reg: WritableSysReg,
    },
}

/// Top-level decoded A64 instruction dispatched by [`crate::core::InterpA64`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum DecodedInst {
    BranchSys(BranchSysInst),
    DpImm(DpImmInst),
    DpReg(DpRegInst),
    LdSt(LdStInst),
    Atomic(AtomicInst),
    FpSimd(FpSimdInst),
    Neon(NeonInst),
}

/// Classification produced by [`decode_a64`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum DecodeOutcome {
    /// Decoded into an executable instruction.
    Decoded(DecodedInst),
    /// Architecturally unallocated / EL1+ / reserved encoding on Cortex-A78C EL0.
    Undefined,
    /// Valid A64 EL0 encoding not yet implemented by the interpreter.
    Unsupported,
}

/// Sign-extends the lowest `bits` (1..=32) of `raw` to `i64`.
pub(crate) fn sign_extend(raw: u32, bits: u32) -> i64 {
    let shift = 64u32.wrapping_sub(bits);
    i64::from(raw).wrapping_shl(shift).wrapping_shr(shift)
}

pub(crate) const fn low_u8(val: u32) -> u8 {
    let [b0, _, _, _] = val.to_le_bytes();
    b0
}

pub(crate) const fn low_u16(val: u32) -> u16 {
    let [b0, b1, _, _] = val.to_le_bytes();
    u16::from_le_bytes([b0, b1])
}

/// Decodes a 32-bit A64 opcode per ARMv8-A `op0 = bits[28:25]` and `docs/architecture.md` §6.2.
pub(crate) fn decode_a64(opcode: u32) -> DecodeOutcome {
    match (opcode >> 25) & 0xF {
        // 0b0000 Reserved (UDF/SME), 0b0001/0b0011 Unallocated, 0b0010 SVE (absent on A78C).
        0x0..=0x3 => DecodeOutcome::Undefined,
        // Loads & Stores.
        0x4 | 0x6 | 0xC | 0xE => crate::exec_ldst::decode_ldst(opcode),
        // Data Processing — Register.
        0x5 | 0xD => crate::exec_dp_reg::decode_dp_reg(opcode),
        // Data Processing — Immediate.
        0x8 | 0x9 => crate::exec_dp_imm::decode_dp_imm(opcode),
        // Branches, Exception Generating & System.
        0xA | 0xB => decode_branch_sys(opcode),
        // Scalar FP & SIMD (0x7/0xF).
        _ => crate::exec_fp_simd::decode_fp_simd(opcode),
    }
}

fn decode_branch_sys(op: u32) -> DecodeOutcome {
    // B / BL
    if (op & 0x7C00_0000) == 0x1400_0000 {
        let offset = sign_extend(op & 0x03FF_FFFF, 26).wrapping_shl(2);
        let link = (op >> 31) != 0;
        return DecodeOutcome::Decoded(DecodedInst::BranchSys(BranchSysInst::BranchImm {
            offset,
            link,
        }));
    }
    // B.cond
    if (op & 0xFF00_0010) == 0x5400_0000 {
        let offset = sign_extend((op >> 5) & 0x7_FFFF, 19).wrapping_shl(2);
        let cond = low_u8(op & 0xF);
        return DecodeOutcome::Decoded(DecodedInst::BranchSys(BranchSysInst::BranchCond {
            offset,
            cond,
        }));
    }
    // CBZ / CBNZ
    if (op & 0x7E00_0000) == 0x3400_0000 {
        let offset = sign_extend((op >> 5) & 0x7_FFFF, 19).wrapping_shl(2);
        let rt = low_u8(op & 0x1F);
        let is_64 = (op >> 31) != 0;
        let is_nz = ((op >> 24) & 1) != 0;
        return DecodeOutcome::Decoded(DecodedInst::BranchSys(BranchSysInst::CompareBranch {
            offset,
            rt,
            is_64,
            is_nz,
        }));
    }
    // TBZ / TBNZ
    if (op & 0x7E00_0000) == 0x3600_0000 {
        let offset = sign_extend((op >> 5) & 0x3FFF, 14).wrapping_shl(2);
        let rt = low_u8(op & 0x1F);
        let high_bit = if (op & 0x8000_0000) != 0 { 32u32 } else { 0u32 };
        let bit = high_bit.wrapping_add((op >> 19) & 0x1F);
        let is_nz = ((op >> 24) & 1) != 0;
        return DecodeOutcome::Decoded(DecodedInst::BranchSys(BranchSysInst::TestBranch {
            offset,
            rt,
            bit,
            is_nz,
        }));
    }
    // Exception generation (SVC / BRK / HLT)
    if (op & 0xFF00_0000) == 0xD400_0000 {
        let imm = low_u16((op >> 5) & 0xFFFF);
        if (op & 0xFFE0_001F) == 0xD400_0001 {
            return DecodeOutcome::Decoded(DecodedInst::BranchSys(BranchSysInst::Svc { imm }));
        }
        if (op & 0xFFE0_001F) == 0xD420_0000 {
            return DecodeOutcome::Decoded(DecodedInst::BranchSys(BranchSysInst::Brk { imm }));
        }
        if (op & 0xFFE0_001F) == 0xD440_0000 {
            return DecodeOutcome::Unsupported;
        }
        return DecodeOutcome::Undefined;
    }
    // Unconditional branch (register): BR / BLR / RET and PAuth register branches.
    if (op & 0xFE00_0000) == 0xD600_0000 {
        return decode_branch_reg(op);
    }
    // System instructions (0xD5..).
    decode_system(op)
}

const fn decode_branch_reg(op: u32) -> DecodeOutcome {
    let opc = (op >> 21) & 0xF;
    let op2 = (op >> 16) & 0x1F;
    let op3 = (op >> 10) & 0x3F;
    let rn = low_u8((op >> 5) & 0x1F);
    let op4 = op & 0x1F;

    if op2 != 0x1F {
        return DecodeOutcome::Undefined;
    }
    if op3 == 0 && op4 == 0 {
        return match opc {
            0b0000 | 0b0010 => {
                DecodeOutcome::Decoded(DecodedInst::BranchSys(BranchSysInst::BranchReg {
                    rn,
                    link: false,
                }))
            }
            0b0001 => DecodeOutcome::Decoded(DecodedInst::BranchSys(BranchSysInst::BranchReg {
                rn,
                link: true,
            })),
            _ => DecodeOutcome::Undefined,
        };
    }
    // PAuth register branches (op3 in 0b00001x); ERET/ERETAA/ERETAB (opc=0b0100) and DRPS
    // (opc=0b0101) remain Undefined at EL0.
    if (op3 & 0x3E) == 0b00_0010 {
        let valid_pauth = match opc {
            0b0000 | 0b0001 => op4 == 0x1F,
            0b0010 => rn == 0x1F && op4 == 0x1F,
            0b1000 | 0b1001 => true,
            _ => false,
        };
        if valid_pauth {
            return DecodeOutcome::Unsupported;
        }
    }
    DecodeOutcome::Undefined
}

const fn decode_system(op: u32) -> DecodeOutcome {
    // Phase 1 (Switch 1 / Cortex-A57): entire Hint space executes as NOP.
    // Phase 2 (Switch 2 / Cortex-A78C): PACIASP/AUTIASP modify LR and must switch with PAuth ([D9]).
    if (op & 0xFFFF_F01F) == 0xD503_201F {
        return DecodeOutcome::Decoded(DecodedInst::BranchSys(BranchSysInst::Nop));
    }
    // CLREX
    if (op & 0xFFFF_F0FF) == 0xD503_305F {
        return DecodeOutcome::Decoded(DecodedInst::BranchSys(BranchSysInst::Clrex));
    }
    // DSB / DMB
    if (op & 0xFFFF_F0FF) == 0xD503_309F || (op & 0xFFFF_F0FF) == 0xD503_30BF {
        return DecodeOutcome::Decoded(DecodedInst::BranchSys(BranchSysInst::Barrier));
    }
    // ISB
    if (op & 0xFFFF_F0FF) == 0xD503_30DF {
        return DecodeOutcome::Decoded(DecodedInst::BranchSys(BranchSysInst::Isb));
    }
    // EL0 SYS cache ops: (op1=3, CRn=7), exact (CRm, op2) list.
    if (op & 0xFFF8_0000) == 0xD508_0000 {
        let op1 = (op >> 16) & 0x7;
        let crn = (op >> 12) & 0xF;
        let crm = (op >> 8) & 0xF;
        let op2 = (op >> 5) & 0x7;
        let rt = low_u8(op & 0x1F);
        if op1 == 3 && crn == 7 && op2 == 1 {
            let inst = match crm {
                4 => BranchSysInst::DataCache {
                    op: DataCacheOp::ZeroByVa,
                    rt,
                },
                5 => BranchSysInst::InstCache {
                    op: InstructionCacheOp::InvalidateByVaToPoU,
                    rt,
                },
                10 => BranchSysInst::DataCache {
                    op: DataCacheOp::CleanByVaToPoC,
                    rt,
                },
                11 => BranchSysInst::DataCache {
                    op: DataCacheOp::CleanByVaToPoU,
                    rt,
                },
                12 => BranchSysInst::DataCache {
                    op: DataCacheOp::CleanByVaToPoP,
                    rt,
                },
                14 => BranchSysInst::DataCache {
                    op: DataCacheOp::CleanAndInvalidateByVaToPoC,
                    rt,
                },
                _ => return DecodeOutcome::Undefined,
            };
            return DecodeOutcome::Decoded(DecodedInst::BranchSys(inst));
        }
        return DecodeOutcome::Undefined;
    }
    // MRS / MSR (register)
    if (op & 0xFFD0_0000) == 0xD510_0000 {
        return decode_sysreg(op);
    }
    DecodeOutcome::Undefined
}

const fn decode_sysreg(op: u32) -> DecodeOutcome {
    let is_read = ((op >> 21) & 1) != 0;
    let is_op0_3 = (op & 0x0008_0000) != 0;
    let op1 = (op >> 16) & 0x7;
    let crn = (op >> 12) & 0xF;
    let crm = (op >> 8) & 0xF;
    let op2 = (op >> 5) & 0x7;
    let rt = low_u8(op & 0x1F);

    if !is_op0_3 || op1 != 3 {
        return DecodeOutcome::Undefined;
    }
    match (crn, crm, op2, is_read) {
        (13, 0, 2, true) => DecodeOutcome::Decoded(DecodedInst::BranchSys(BranchSysInst::Mrs {
            rt,
            reg: SysReg::TpidrEl0,
        })),
        (13, 0, 2, false) => DecodeOutcome::Decoded(DecodedInst::BranchSys(BranchSysInst::Msr {
            rt,
            reg: WritableSysReg::TpidrEl0,
        })),
        (13, 0, 3, true) => DecodeOutcome::Decoded(DecodedInst::BranchSys(BranchSysInst::Mrs {
            rt,
            reg: SysReg::TpidrroEl0,
        })),
        (14, 0, 1, true) => DecodeOutcome::Decoded(DecodedInst::BranchSys(BranchSysInst::Mrs {
            rt,
            reg: SysReg::CntpctEl0,
        })),
        (14, 0, 2, true) => DecodeOutcome::Decoded(DecodedInst::BranchSys(BranchSysInst::Mrs {
            rt,
            reg: SysReg::CntvctEl0,
        })),
        (14, 0, 0, true) => DecodeOutcome::Decoded(DecodedInst::BranchSys(BranchSysInst::Mrs {
            rt,
            reg: SysReg::CntfrqEl0,
        })),
        (0, 0, 1, true) => DecodeOutcome::Decoded(DecodedInst::BranchSys(BranchSysInst::Mrs {
            rt,
            reg: SysReg::CtrEl0,
        })),
        (0, 0, 7, true) => DecodeOutcome::Decoded(DecodedInst::BranchSys(BranchSysInst::Mrs {
            rt,
            reg: SysReg::DczidEl0,
        })),
        (4, 2, 0, true) => DecodeOutcome::Decoded(DecodedInst::BranchSys(BranchSysInst::Mrs {
            rt,
            reg: SysReg::Nzcv,
        })),
        (4, 2, 0, false) => DecodeOutcome::Decoded(DecodedInst::BranchSys(BranchSysInst::Msr {
            rt,
            reg: WritableSysReg::Nzcv,
        })),
        (4, 2, 1, true) => DecodeOutcome::Decoded(DecodedInst::BranchSys(BranchSysInst::Mrs {
            rt,
            reg: SysReg::Daif,
        })),
        (4, 4, 0, true) => DecodeOutcome::Decoded(DecodedInst::BranchSys(BranchSysInst::Mrs {
            rt,
            reg: SysReg::Fpcr,
        })),
        (4, 4, 0, false) => DecodeOutcome::Decoded(DecodedInst::BranchSys(BranchSysInst::Msr {
            rt,
            reg: WritableSysReg::Fpcr,
        })),
        (4, 4, 1, true) => DecodeOutcome::Decoded(DecodedInst::BranchSys(BranchSysInst::Mrs {
            rt,
            reg: SysReg::Fpsr,
        })),
        (4, 4, 1, false) => DecodeOutcome::Decoded(DecodedInst::BranchSys(BranchSysInst::Msr {
            rt,
            reg: WritableSysReg::Fpsr,
        })),
        _ => DecodeOutcome::Undefined,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const fn encode_sys(op1: u32, crn: u32, crm: u32, op2: u32, rt: u32) -> u32 {
        0xD508_0000 | (op1 << 16) | (crn << 12) | (crm << 8) | (op2 << 5) | rt
    }

    const fn encode_sysreg(
        is_read: bool,
        op0: u32,
        op1: u32,
        crn: u32,
        crm: u32,
        op2: u32,
        rt: u32,
    ) -> u32 {
        let l_bit = if is_read { 1 << 21 } else { 0 };
        let o0_bit = (op0 & 1) << 19;
        0xD510_0000 | l_bit | o0_bit | (op1 << 16) | (crn << 12) | (crm << 8) | (op2 << 5) | rt
    }

    #[test]
    fn sign_extend_handles_branch_widths() {
        // 26-bit (B / BL)
        assert_eq!(sign_extend(0, 26), 0);
        assert_eq!(sign_extend(1, 26), 1);
        assert_eq!(sign_extend(0x01FF_FFFF, 26), 33_554_431);
        assert_eq!(sign_extend(0x0200_0000, 26), -33_554_432);
        assert_eq!(sign_extend(0x03FF_FFFF, 26), -1);

        // 19-bit (B.cond / CBZ / CBNZ)
        assert_eq!(sign_extend(0x3_FFFF, 19), 262_143);
        assert_eq!(sign_extend(0x4_0000, 19), -262_144);
        assert_eq!(sign_extend(0x7_FFFF, 19), -1);

        // 14-bit (TBZ / TBNZ)
        assert_eq!(sign_extend(0x1FFF, 14), 8_191);
        assert_eq!(sign_extend(0x2000, 14), -8_192);
        assert_eq!(sign_extend(0x3FFF, 14), -1);
    }

    #[test]
    fn top_level_op0_separates_undefined_from_unsupported() {
        // Reserved / Unallocated / SVE (op0 in 0x0..=0x3) -> Undefined
        assert_eq!(decode_a64(0x0000_0000), DecodeOutcome::Undefined); // UDF #0
        assert_eq!(decode_a64(0x0200_0000), DecodeOutcome::Undefined); // op0 = 1
        assert_eq!(decode_a64(0x0400_0000), DecodeOutcome::Undefined); // op0 = 2 (SVE)
        assert_eq!(decode_a64(0x0600_0000), DecodeOutcome::Undefined); // op0 = 3

        // Data Processing - Immediate (op0 = 0x8 | 0x9)
        assert_eq!(decode_a64(0x1180_0000), DecodeOutcome::Undefined); // op0=8, op0_dp=0b011 (32b MTE)
        assert_eq!(decode_a64(0x9180_0000), DecodeOutcome::Undefined); // op0=8, op0_dp=0b011 (64b MTE)
        assert!(matches!(
            decode_a64(0x1380_0000),
            DecodeOutcome::Decoded(DecodedInst::DpImm(_))
        )); // EXTR W0, W0, W0, #0
        assert!(matches!(
            decode_a64(0x9100_0400),
            DecodeOutcome::Decoded(DecodedInst::DpImm(_))
        )); // ADD X0, X0, #1
        assert!(matches!(
            decode_a64(0x9240_0000),
            DecodeOutcome::Decoded(DecodedInst::DpImm(_))
        )); // AND X0, X0, #1

        // Data Processing - Register -> Decoded
        assert!(matches!(
            decode_a64(0x8B02_0020),
            DecodeOutcome::Decoded(DecodedInst::DpReg(_))
        )); // ADD X0, X1, X2

        // Loads/Stores -> Decoded (integer & SIMD) / Unsupported (SIMD struct / PAuth)
        assert!(matches!(
            decode_a64(0xF940_0020),
            DecodeOutcome::Decoded(DecodedInst::LdSt(_))
        )); // LDR X0, [X1]
        assert!(matches!(
            decode_a64(0xFD40_0020),
            DecodeOutcome::Decoded(DecodedInst::LdSt(_))
        )); // LDR D0, [X1]
        assert!(matches!(
            decode_a64(0xC85F_7C20),
            DecodeOutcome::Decoded(DecodedInst::Atomic(_))
        )); // LDXR X0, [X1]
        assert!(matches!(
            decode_a64(0x1E62_2820),
            DecodeOutcome::Decoded(DecodedInst::FpSimd(_))
        )); // FADD D0, D1, D2
        assert_eq!(decode_a64(0x1EE2_2820), DecodeOutcome::Unsupported); // FADD H0, H1, H2 (FP16)
    }

    #[test]
    fn branch_exception_and_pauth_classification() {
        // B.cond invalid bit 4 or bit 24 -> Undefined
        assert_eq!(decode_a64(0x5400_0010), DecodeOutcome::Undefined);
        assert_eq!(decode_a64(0x5500_0000), DecodeOutcome::Undefined);

        // Exception generation
        assert_eq!(
            decode_a64(0xD400_0421),
            DecodeOutcome::Decoded(DecodedInst::BranchSys(BranchSysInst::Svc { imm: 0x0021 }))
        );
        assert_eq!(
            decode_a64(0xD420_0840),
            DecodeOutcome::Decoded(DecodedInst::BranchSys(BranchSysInst::Brk { imm: 0x0042 }))
        );
        assert_eq!(decode_a64(0xD440_0000), DecodeOutcome::Unsupported); // HLT #0
        assert_eq!(decode_a64(0xD400_0002), DecodeOutcome::Undefined); // HVC #0
        assert_eq!(decode_a64(0xD400_0003), DecodeOutcome::Undefined); // SMC #0
        assert_eq!(decode_a64(0xD420_0001), DecodeOutcome::Undefined); // BRK bad ll

        // Standard BR / BLR / RET
        assert_eq!(
            decode_a64(0xD61F_0040),
            DecodeOutcome::Decoded(DecodedInst::BranchSys(BranchSysInst::BranchReg {
                rn: 2,
                link: false
            }))
        );
        assert_eq!(
            decode_a64(0xD63F_03C0),
            DecodeOutcome::Decoded(DecodedInst::BranchSys(BranchSysInst::BranchReg {
                rn: 30,
                link: true
            }))
        );
        assert_eq!(
            decode_a64(0xD65F_03C0),
            DecodeOutcome::Decoded(DecodedInst::BranchSys(BranchSysInst::BranchReg {
                rn: 30,
                link: false
            }))
        );

        // Valid EL0 PAuth branches -> Unsupported
        assert_eq!(decode_a64(0xD61F_083F), DecodeOutcome::Unsupported); // BRAAZ X1
        assert_eq!(decode_a64(0xD61F_0C3F), DecodeOutcome::Unsupported); // BRABZ X1
        assert_eq!(decode_a64(0xD63F_083F), DecodeOutcome::Unsupported); // BLRAAZ X1
        assert_eq!(decode_a64(0xD63F_0C3F), DecodeOutcome::Unsupported); // BLRABZ X1
        assert_eq!(decode_a64(0xD65F_0BFF), DecodeOutcome::Unsupported); // RETAA
        assert_eq!(decode_a64(0xD65F_0FFF), DecodeOutcome::Unsupported); // RETAB
        assert_eq!(decode_a64(0xD71F_0822), DecodeOutcome::Unsupported); // BRAA X1, X2
        assert_eq!(decode_a64(0xD71F_0C22), DecodeOutcome::Unsupported); // BRAB X1, X2
        assert_eq!(decode_a64(0xD73F_0822), DecodeOutcome::Unsupported); // BLRAA X1, X2
        assert_eq!(decode_a64(0xD73F_0C22), DecodeOutcome::Unsupported); // BLRAB X1, X2

        // EL1+ ERET/ERETAA/ERETAB/DRPS and malformed PAuth/register branches -> Undefined
        assert_eq!(decode_a64(0xD69F_03E0), DecodeOutcome::Undefined); // ERET
        assert_eq!(decode_a64(0xD69F_0BFF), DecodeOutcome::Undefined); // ERETAA
        assert_eq!(decode_a64(0xD69F_0FFF), DecodeOutcome::Undefined); // ERETAB
        assert_eq!(decode_a64(0xD6BF_03E0), DecodeOutcome::Undefined); // DRPS
        assert_eq!(decode_a64(0xD61F_0820), DecodeOutcome::Undefined); // BRAAZ op4 != 0x1F
        assert_eq!(decode_a64(0xD65F_081F), DecodeOutcome::Undefined); // RETAA Rn != 0x1F
        assert_eq!(decode_a64(0xD65F_0BE0), DecodeOutcome::Undefined); // RETAA op4 != 0x1F
        assert_eq!(decode_a64(0xD61E_0000), DecodeOutcome::Undefined); // op2 != 0x1F
        assert_eq!(decode_a64(0xD61F_0400), DecodeOutcome::Undefined); // op3 = 1
        assert_eq!(decode_a64(0xD61F_0001), DecodeOutcome::Undefined); // op4 = 1
    }

    #[test]
    fn system_hints_barriers_sys_cache_ops_and_sysregs() {
        // Switch 1 A57 Hint space -> Nop
        for hint in [
            0xD503_201F, // NOP
            0xD503_203F, // YIELD
            0xD503_205F, // WFE
            0xD503_229F, // CSDB
            0xD503_233F, // PACIASP (NOP space)
            0xD503_23BF, // AUTIASP (NOP space)
            0xD503_20FF, // XPACLRI (NOP space)
        ] {
            assert_eq!(
                decode_a64(hint),
                DecodeOutcome::Decoded(DecodedInst::BranchSys(BranchSysInst::Nop))
            );
        }
        for (op, expected) in [
            (0xD503_3F5F, BranchSysInst::Clrex),
            (0xD503_3F9F, BranchSysInst::Barrier), // DSB SY
            (0xD503_3FBF, BranchSysInst::Barrier), // DMB SY
            (0xD503_3FDF, BranchSysInst::Isb),
        ] {
            assert_eq!(
                decode_a64(op),
                DecodeOutcome::Decoded(DecodedInst::BranchSys(expected))
            );
        }

        // Exact EL0 SYS cache ops -> Decoded DataCache / InstCache
        for (crm, expected) in [
            (
                4u32,
                BranchSysInst::DataCache {
                    op: DataCacheOp::ZeroByVa,
                    rt: 0,
                },
            ),
            (
                5,
                BranchSysInst::InstCache {
                    op: InstructionCacheOp::InvalidateByVaToPoU,
                    rt: 0,
                },
            ),
            (
                10,
                BranchSysInst::DataCache {
                    op: DataCacheOp::CleanByVaToPoC,
                    rt: 0,
                },
            ),
            (
                11,
                BranchSysInst::DataCache {
                    op: DataCacheOp::CleanByVaToPoU,
                    rt: 0,
                },
            ),
            (
                12,
                BranchSysInst::DataCache {
                    op: DataCacheOp::CleanByVaToPoP,
                    rt: 0,
                },
            ),
            (
                14,
                BranchSysInst::DataCache {
                    op: DataCacheOp::CleanAndInvalidateByVaToPoC,
                    rt: 0,
                },
            ),
        ] {
            assert_eq!(
                decode_a64(encode_sys(3, 7, crm, 1, 0)),
                DecodeOutcome::Decoded(DecodedInst::BranchSys(expected))
            );
        }
        // Out-of-list SYS ops -> Undefined
        assert_eq!(
            decode_a64(encode_sys(0, 7, 4, 1, 0)),
            DecodeOutcome::Undefined
        );
        assert_eq!(
            decode_a64(encode_sys(3, 8, 4, 1, 0)),
            DecodeOutcome::Undefined
        );
        assert_eq!(
            decode_a64(encode_sys(3, 7, 4, 0, 0)),
            DecodeOutcome::Undefined
        );
        assert_eq!(
            decode_a64(encode_sys(3, 7, 6, 1, 0)),
            DecodeOutcome::Undefined
        );
        assert_eq!(decode_a64(0xD528_0000), DecodeOutcome::Undefined); // SYSL
    }

    #[test]
    fn system_sysreg_classification() {
        // FPCR, FPSR, CTR_EL0, CNTVCT_EL0 -> Decoded; RO writes & EL1+ -> Undefined
        assert_eq!(
            decode_a64(encode_sysreg(true, 3, 3, 4, 4, 0, 0)),
            DecodeOutcome::Decoded(DecodedInst::BranchSys(BranchSysInst::Mrs {
                rt: 0,
                reg: SysReg::Fpcr,
            }))
        );
        assert_eq!(
            decode_a64(encode_sysreg(false, 3, 3, 4, 4, 0, 0)),
            DecodeOutcome::Decoded(DecodedInst::BranchSys(BranchSysInst::Msr {
                rt: 0,
                reg: WritableSysReg::Fpcr,
            }))
        );
        assert_eq!(
            decode_a64(encode_sysreg(true, 3, 3, 4, 4, 1, 0)),
            DecodeOutcome::Decoded(DecodedInst::BranchSys(BranchSysInst::Mrs {
                rt: 0,
                reg: SysReg::Fpsr,
            }))
        );
        assert_eq!(
            decode_a64(encode_sysreg(false, 3, 3, 4, 4, 1, 0)),
            DecodeOutcome::Decoded(DecodedInst::BranchSys(BranchSysInst::Msr {
                rt: 0,
                reg: WritableSysReg::Fpsr,
            }))
        );
        assert_eq!(
            decode_a64(encode_sysreg(true, 3, 3, 0, 0, 1, 0)),
            DecodeOutcome::Decoded(DecodedInst::BranchSys(BranchSysInst::Mrs {
                rt: 0,
                reg: SysReg::CtrEl0,
            }))
        );
        assert_eq!(
            decode_a64(encode_sysreg(true, 3, 3, 14, 0, 2, 0)),
            DecodeOutcome::Decoded(DecodedInst::BranchSys(BranchSysInst::Mrs {
                rt: 0,
                reg: SysReg::CntvctEl0,
            }))
        );
        assert_eq!(
            decode_a64(encode_sysreg(true, 3, 3, 4, 2, 1, 3)),
            DecodeOutcome::Decoded(DecodedInst::BranchSys(BranchSysInst::Mrs {
                rt: 3,
                reg: SysReg::Daif,
            }))
        );
        // RO writes -> Undefined
        for (crn, crm, op2) in [
            (13, 0, 3), // TPIDRRO_EL0
            (14, 0, 1), // CNTPCT_EL0
            (14, 0, 0), // CNTFRQ_EL0
            (0, 0, 7),  // DCZID_EL0
            (0, 0, 1),  // CTR_EL0
            (14, 0, 2), // CNTVCT_EL0
            (4, 2, 1),  // DAIF (EL0 read-only in dynarmic)
        ] {
            assert_eq!(
                decode_a64(encode_sysreg(false, 3, 3, crn, crm, op2, 0)),
                DecodeOutcome::Undefined
            );
        }
        // EL1+ (op1 != 3 or op0 != 3) and unknown -> Undefined
        assert_eq!(
            decode_a64(encode_sysreg(true, 3, 0, 1, 0, 0, 0)),
            DecodeOutcome::Undefined
        );
        assert_eq!(
            decode_a64(encode_sysreg(true, 2, 3, 13, 0, 2, 0)),
            DecodeOutcome::Undefined
        );
        assert_eq!(
            decode_a64(encode_sysreg(true, 3, 3, 15, 0, 0, 0)),
            DecodeOutcome::Undefined
        );
    }
}
