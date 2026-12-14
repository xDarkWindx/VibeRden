//! Decoding and execution of the A64 Advanced SIMD (NEON) vector instruction subset.

use std::cmp::Ordering;

use viberden_types::addr::GuestVAddr;
use viberden_types::cpu::{Fpsr, u128_from_le_u64_pair, u128_to_le_u64_pair};

use crate::core::{ExecStep, InterpA64};
use crate::decode::{DecodeOutcome, DecodedInst, low_u8};
use crate::exec_fp_simd::{expand_imm_f32, expand_imm_f64};
use crate::softfloat;

/// NEON element lane width (`B=1`, `H=2`, `S=4`, `D=8` bytes).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum ElemSize {
    B,
    H,
    S,
    D,
}

impl ElemSize {
    const fn from_bits(size: u32) -> Self {
        match size {
            0 => Self::B,
            1 => Self::H,
            2 => Self::S,
            _ => Self::D,
        }
    }

    const fn bytes(self) -> usize {
        match self {
            Self::B => 1,
            Self::H => 2,
            Self::S => 4,
            Self::D => 8,
        }
    }

    const fn bits(self) -> u32 {
        match self {
            Self::B => 8,
            Self::H => 16,
            Self::S => 32,
            Self::D => 64,
        }
    }

    const fn shift(self) -> u32 {
        match self {
            Self::B => 0,
            Self::H => 1,
            Self::S => 2,
            Self::D => 3,
        }
    }

    const fn lane_count(self, is_q: bool) -> usize {
        (if is_q { 16usize } else { 8usize }) >> self.shift()
    }
}

/// Bitwise vector operation (3-same).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum BitwiseOp {
    And,
    Bic,
    Orr,
    Orn,
    Eor,
    Bsl,
    Bit,
    Bif,
}

/// Vector integer binary operation (3-same).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum VecIntOp {
    Add,
    Sub,
    Cmeq,
    Cmgt,
    Cmge,
    Cmhi,
    Cmhs,
    Cmtst,
    Smax,
    Umax,
    Smin,
    Umin,
    Mul,
    Mla,
    Mls,
}

/// Vector pairwise integer operation (3-same).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum PairwiseOp {
    Addp,
    Smaxp,
    Umaxp,
    Sminp,
    Uminp,
}

/// Vector FP binary/ternary operation (3-same).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum VecFpOp {
    Add,
    Sub,
    Mul,
    Div,
    Mla,
    Mls,
    Cmeq,
    Cmgt,
    Cmge,
    Frecps,
    Frsqrts,
}

/// Vector modified-immediate operation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum ModImmOp {
    Movi,
    Mvni,
    Orr,
    Bic,
}

/// Vector shift-by-immediate operation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum ShiftImmOp {
    Shl,
    Ushr,
    Sshr,
    Sqshlu,
    Sqrshrn,
    Uqrshrn,
}

/// Vector 3-different widening doubling multiply operation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum ThreeDiffOp {
    Sqdmull,
    Sqdmlal,
    Sqdmlsl,
}

/// Vector permute operation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum PermuteOp {
    Uzp1,
    Uzp2,
    Zip1,
    Zip2,
    Trn1,
    Trn2,
}

/// Vector 2-register miscellaneous operation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum TwoRegOp {
    Rev64,
    Rev32,
    Rev16,
    Cls,
    Clz,
    Cnt,
    Not,
    Abs,
    Neg,
    Fabs,
    Fneg,
    Frecpe,
    Frsqrte,
}

/// Decoded A64 NEON vector instruction.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum NeonInst {
    DupGen {
        is_q: bool,
        esize: ElemSize,
        rd: u8,
        rn: u8,
    },
    DupElem {
        is_q: bool,
        esize: ElemSize,
        idx: u8,
        rd: u8,
        rn: u8,
    },
    InsGen {
        esize: ElemSize,
        idx: u8,
        rd: u8,
        rn: u8,
    },
    InsElem {
        esize: ElemSize,
        dst_idx: u8,
        src_idx: u8,
        rd: u8,
        rn: u8,
    },
    Umov {
        esize: ElemSize,
        idx: u8,
        rd: u8,
        rn: u8,
    },
    Smov {
        dest_64: bool,
        esize: ElemSize,
        idx: u8,
        rd: u8,
        rn: u8,
    },
    ModImm {
        is_q: bool,
        op: ModImmOp,
        imm64: u64,
        rd: u8,
    },
    Bitwise {
        is_q: bool,
        op: BitwiseOp,
        rd: u8,
        rn: u8,
        rm: u8,
    },
    VecInt {
        is_q: bool,
        esize: ElemSize,
        op: VecIntOp,
        rd: u8,
        rn: u8,
        rm: u8,
    },
    Pairwise {
        is_q: bool,
        esize: ElemSize,
        op: PairwiseOp,
        rd: u8,
        rn: u8,
        rm: u8,
    },
    SatAddSub {
        is_q: bool,
        esize: ElemSize,
        signed: bool,
        is_sub: bool,
        rd: u8,
        rn: u8,
        rm: u8,
    },
    VarShift {
        is_q: bool,
        esize: ElemSize,
        signed: bool,
        round: bool,
        sat: bool,
        rd: u8,
        rn: u8,
        rm: u8,
    },
    VecFp {
        is_q: bool,
        is_f64: bool,
        op: VecFpOp,
        rd: u8,
        rn: u8,
        rm: u8,
    },
    TwoReg {
        is_q: bool,
        esize: ElemSize,
        op: TwoRegOp,
        rd: u8,
        rn: u8,
    },
    Addv {
        is_q: bool,
        esize: ElemSize,
        rd: u8,
        rn: u8,
    },
    ShiftImm {
        is_q: bool,
        esize: ElemSize,
        op: ShiftImmOp,
        amount: u32,
        rd: u8,
        rn: u8,
    },
    ThreeDiff {
        is_q: bool,
        src_esize: ElemSize,
        op: ThreeDiffOp,
        rd: u8,
        rn: u8,
        rm: u8,
    },
    Ext {
        is_q: bool,
        pos: u8,
        rd: u8,
        rn: u8,
        rm: u8,
    },
    Tbl {
        is_q: bool,
        is_tbx: bool,
        regs: u8,
        rd: u8,
        rn: u8,
        rm: u8,
    },
    ScalarFpEst {
        is_f64: bool,
        is_rsqrt: bool,
        rd: u8,
        rn: u8,
    },
    ScalarFpStep {
        is_f64: bool,
        is_rsqrt: bool,
        rd: u8,
        rn: u8,
        rm: u8,
    },
    Permute {
        is_q: bool,
        esize: ElemSize,
        op: PermuteOp,
        rd: u8,
        rn: u8,
        rm: u8,
    },
}

/// Decodes A64 Advanced SIMD (NEON) scalar encodings (`(op & 0xDF00_0000) == 0x5E00_0000`).
pub(crate) const fn decode_scalar_neon(op: u32) -> DecodeOutcome {
    let u = ((op >> 29) & 1) != 0;
    let size = (op >> 22) & 0x3;
    let rd = low_u8(op & 0x1F);
    let rn = low_u8((op >> 5) & 0x1F);
    if (op & 0xDF3E_0C00) == 0x5E20_0800 {
        let opcode = (op >> 12) & 0x1F;
        if opcode == 0b11101 && size >= 2 {
            return DecodeOutcome::Decoded(DecodedInst::Neon(NeonInst::ScalarFpEst {
                is_f64: size == 3,
                is_rsqrt: u,
                rd,
                rn,
            }));
        }
        return DecodeOutcome::Unsupported;
    }
    if (op & 0xDF20_0400) == 0x5E20_0400 {
        let opcode = (op >> 11) & 0x1F;
        let rm = low_u8((op >> 16) & 0x1F);
        if !u && opcode == 0b11111 {
            return DecodeOutcome::Decoded(DecodedInst::Neon(NeonInst::ScalarFpStep {
                is_f64: (size & 1) != 0,
                is_rsqrt: (size >> 1) != 0,
                rd,
                rn,
                rm,
            }));
        }
        return DecodeOutcome::Unsupported;
    }
    DecodeOutcome::Unsupported
}

/// Decodes A64 Advanced SIMD (NEON) vector encodings (`(op & 0x1E00_0000) == 0x0E00_0000`).
pub(crate) fn decode_neon(op: u32) -> DecodeOutcome {
    if (op & 0x8000_0000) != 0 {
        return DecodeOutcome::Unsupported;
    }
    if (op & 0x9FE0_8400) == 0x0E00_0400 {
        return decode_copy(op);
    }
    if (op & 0x9FF8_0C00) == 0x0F00_0400 {
        return decode_mod_imm(op);
    }
    if (op & 0x9F80_0400) == 0x0F00_0400 {
        return decode_shift_imm(op);
    }
    if (op & 0xBFE0_8400) == 0x2E00_0000 {
        return decode_ext(op);
    }
    if (op & 0xBFE0_8C00) == 0x0E00_0000 {
        return decode_tbl(op);
    }
    if (op & 0xBF20_8C00) == 0x0E00_0800 {
        return decode_permute(op);
    }
    if (op & 0x9F3E_0C00) == 0x0E20_0800 {
        return decode_two_reg(op);
    }
    if (op & 0x9F3E_0C00) == 0x0E30_0800 {
        return decode_across_lanes(op);
    }
    if (op & 0x9F20_0400) == 0x0E20_0400 {
        return decode_three_same(op);
    }
    if (op & 0x9F20_0C00) == 0x0E20_0000 {
        return decode_three_diff(op);
    }
    DecodeOutcome::Unsupported
}

const fn decode_copy(op: u32) -> DecodeOutcome {
    let is_q = ((op >> 30) & 1) != 0;
    let op_bit = ((op >> 29) & 1) != 0;
    let imm5 = (op >> 16) & 0x1F;
    let imm4 = (op >> 11) & 0xF;
    let rn = low_u8((op >> 5) & 0x1F);
    let rd = low_u8(op & 0x1F);

    if imm5 == 0 {
        return DecodeOutcome::Undefined;
    }
    let tz = imm5.trailing_zeros();
    if tz >= 4 {
        return DecodeOutcome::Undefined;
    }
    let esize = ElemSize::from_bits(tz);
    let idx = low_u8(imm5 >> (tz.wrapping_add(1)));

    if op_bit {
        if !is_q {
            return DecodeOutcome::Undefined;
        }
        let src_idx = low_u8(imm4 >> tz);
        return DecodeOutcome::Decoded(DecodedInst::Neon(NeonInst::InsElem {
            esize,
            dst_idx: idx,
            src_idx,
            rd,
            rn,
        }));
    }

    match imm4 {
        0b0000 => {
            if tz == 3 && !is_q {
                return DecodeOutcome::Undefined;
            }
            DecodeOutcome::Decoded(DecodedInst::Neon(NeonInst::DupElem {
                is_q,
                esize,
                idx,
                rd,
                rn,
            }))
        }
        0b0001 => {
            if tz == 3 && !is_q {
                return DecodeOutcome::Undefined;
            }
            DecodeOutcome::Decoded(DecodedInst::Neon(NeonInst::DupGen {
                is_q,
                esize,
                rd,
                rn,
            }))
        }
        0b0011 => {
            if !is_q {
                return DecodeOutcome::Undefined;
            }
            DecodeOutcome::Decoded(DecodedInst::Neon(NeonInst::InsGen { esize, idx, rd, rn }))
        }
        0b0101 => {
            if (is_q && tz > 2) || (!is_q && tz > 1) {
                return DecodeOutcome::Undefined;
            }
            DecodeOutcome::Decoded(DecodedInst::Neon(NeonInst::Smov {
                dest_64: is_q,
                esize,
                idx,
                rd,
                rn,
            }))
        }
        0b0111 => {
            if (is_q && tz != 3) || (!is_q && tz > 2) {
                return DecodeOutcome::Undefined;
            }
            DecodeOutcome::Decoded(DecodedInst::Neon(NeonInst::Umov { esize, idx, rd, rn }))
        }
        _ => DecodeOutcome::Undefined,
    }
}

fn expand_mod_imm64(op_bit: bool, cmode: u32, imm8: u8) -> u64 {
    match cmode >> 1 {
        0 => u64::from_le_bytes([imm8, 0, 0, 0, imm8, 0, 0, 0]),
        1 => u64::from_le_bytes([0, imm8, 0, 0, 0, imm8, 0, 0]),
        2 => u64::from_le_bytes([0, 0, imm8, 0, 0, 0, imm8, 0]),
        3 => u64::from_le_bytes([0, 0, 0, imm8, 0, 0, 0, imm8]),
        4 => u64::from_le_bytes([imm8, 0, imm8, 0, imm8, 0, imm8, 0]),
        5 => u64::from_le_bytes([0, imm8, 0, imm8, 0, imm8, 0, imm8]),
        6 => {
            if (cmode & 1) == 0 {
                u64::from_le_bytes([0xFF, imm8, 0, 0, 0xFF, imm8, 0, 0])
            } else {
                u64::from_le_bytes([0xFF, 0xFF, imm8, 0, 0xFF, 0xFF, imm8, 0])
            }
        }
        _ => {
            if (cmode & 1) == 0 {
                if op_bit {
                    let mut out = 0u64;
                    for bit in 0..8u32 {
                        if ((imm8 >> bit) & 1) != 0 {
                            out |= 0xFFu64 << bit.wrapping_mul(8);
                        }
                    }
                    out
                } else {
                    u64::from_le_bytes([imm8; 8])
                }
            } else if op_bit {
                expand_imm_f64(imm8)
            } else {
                let f = u64::from(expand_imm_f32(imm8));
                (f << 32).wrapping_add(f)
            }
        }
    }
}

fn decode_mod_imm(op: u32) -> DecodeOutcome {
    let is_q = ((op >> 30) & 1) != 0;
    let op_bit = ((op >> 29) & 1) != 0;
    let cmode = (op >> 12) & 0xF;
    let imm8 = low_u8((((op >> 16) & 0x7) << 5).wrapping_add((op >> 5) & 0x1F));
    let rd = low_u8(op & 0x1F);

    if cmode == 0xF && op_bit && !is_q {
        return DecodeOutcome::Undefined;
    }
    let imm64 = expand_mod_imm64(op_bit, cmode, imm8);
    let kind = if cmode >= 14 {
        ModImmOp::Movi
    } else if cmode >= 12 || (cmode & 1) == 0 {
        if op_bit {
            ModImmOp::Mvni
        } else {
            ModImmOp::Movi
        }
    } else if op_bit {
        ModImmOp::Bic
    } else {
        ModImmOp::Orr
    };
    DecodeOutcome::Decoded(DecodedInst::Neon(NeonInst::ModImm {
        is_q,
        op: kind,
        imm64,
        rd,
    }))
}

const fn decode_shift_imm(op: u32) -> DecodeOutcome {
    let is_q = ((op >> 30) & 1) != 0;
    let u = ((op >> 29) & 1) != 0;
    let imm_hi = (op >> 19) & 0xF;
    let imm_lo = (op >> 16) & 0x7;
    let opcode = (op >> 11) & 0x1F;
    let rn = low_u8((op >> 5) & 0x1F);
    let rd = low_u8(op & 0x1F);

    if imm_hi == 0 {
        return if !u && opcode == 0b11111 {
            DecodeOutcome::Unsupported
        } else {
            DecodeOutcome::Undefined
        };
    }

    let (esize, shift_left, width_bits) = if (imm_hi & 0b1000) != 0 {
        if !is_q {
            return DecodeOutcome::Undefined;
        }
        (ElemSize::D, ((imm_hi & 7) << 3).wrapping_add(imm_lo), 64u32)
    } else if (imm_hi & 0b0100) != 0 {
        (ElemSize::S, ((imm_hi & 3) << 3).wrapping_add(imm_lo), 32u32)
    } else if (imm_hi & 0b0010) != 0 {
        (ElemSize::H, ((imm_hi & 1) << 3).wrapping_add(imm_lo), 16u32)
    } else {
        (ElemSize::B, imm_lo, 8u32)
    };

    let (shift_op, amount) = match (u, opcode) {
        (false, 0b01010) => (ShiftImmOp::Shl, shift_left),
        (true, 0b00000) => (ShiftImmOp::Ushr, width_bits.wrapping_sub(shift_left)),
        (false, 0b00000) => (ShiftImmOp::Sshr, width_bits.wrapping_sub(shift_left)),
        (true, 0b01100) => (ShiftImmOp::Sqshlu, shift_left),
        (false, 0b10011) => {
            if matches!(esize, ElemSize::D) {
                return DecodeOutcome::Undefined;
            }
            (ShiftImmOp::Sqrshrn, width_bits.wrapping_sub(shift_left))
        }
        (true, 0b10011) => {
            if matches!(esize, ElemSize::D) {
                return DecodeOutcome::Undefined;
            }
            (ShiftImmOp::Uqrshrn, width_bits.wrapping_sub(shift_left))
        }
        _ => return DecodeOutcome::Unsupported,
    };
    DecodeOutcome::Decoded(DecodedInst::Neon(NeonInst::ShiftImm {
        is_q,
        esize,
        op: shift_op,
        amount,
        rd,
        rn,
    }))
}

const fn decode_three_diff(op: u32) -> DecodeOutcome {
    let is_q = ((op >> 30) & 1) != 0;
    let u = ((op >> 29) & 1) != 0;
    let size = (op >> 22) & 0x3;
    let opcode = (op >> 12) & 0xF;
    let rd = low_u8(op & 0x1F);
    let rn = low_u8((op >> 5) & 0x1F);
    let rm = low_u8((op >> 16) & 0x1F);

    if !u {
        let diff_op = match opcode {
            0b1001 => ThreeDiffOp::Sqdmlal,
            0b1011 => ThreeDiffOp::Sqdmlsl,
            0b1101 => ThreeDiffOp::Sqdmull,
            _ => return DecodeOutcome::Unsupported,
        };
        let src_esize = match size {
            1 => ElemSize::H,
            2 => ElemSize::S,
            _ => return DecodeOutcome::Undefined,
        };
        return DecodeOutcome::Decoded(DecodedInst::Neon(NeonInst::ThreeDiff {
            is_q,
            src_esize,
            op: diff_op,
            rd,
            rn,
            rm,
        }));
    }
    DecodeOutcome::Unsupported
}

const fn decode_ext(op: u32) -> DecodeOutcome {
    let is_q = ((op >> 30) & 1) != 0;
    let imm4 = (op >> 11) & 0xF;
    if !is_q && (imm4 & 8) != 0 {
        return DecodeOutcome::Undefined;
    }
    DecodeOutcome::Decoded(DecodedInst::Neon(NeonInst::Ext {
        is_q,
        pos: low_u8(imm4),
        rd: low_u8(op & 0x1F),
        rn: low_u8((op >> 5) & 0x1F),
        rm: low_u8((op >> 16) & 0x1F),
    }))
}

const fn decode_tbl(op: u32) -> DecodeOutcome {
    let is_q = ((op >> 30) & 1) != 0;
    let is_tbx = ((op >> 12) & 1) != 0;
    let regs = low_u8(((op >> 13) & 0x3).wrapping_add(1));
    DecodeOutcome::Decoded(DecodedInst::Neon(NeonInst::Tbl {
        is_q,
        is_tbx,
        regs,
        rd: low_u8(op & 0x1F),
        rn: low_u8((op >> 5) & 0x1F),
        rm: low_u8((op >> 16) & 0x1F),
    }))
}

const fn decode_permute(op: u32) -> DecodeOutcome {
    let is_q = ((op >> 30) & 1) != 0;
    let size = (op >> 22) & 0x3;
    if size == 3 && !is_q {
        return DecodeOutcome::Undefined;
    }
    let perm_op = match (op >> 12) & 0x7 {
        0b001 => PermuteOp::Uzp1,
        0b010 => PermuteOp::Trn1,
        0b011 => PermuteOp::Zip1,
        0b101 => PermuteOp::Uzp2,
        0b110 => PermuteOp::Trn2,
        0b111 => PermuteOp::Zip2,
        _ => return DecodeOutcome::Undefined,
    };
    DecodeOutcome::Decoded(DecodedInst::Neon(NeonInst::Permute {
        is_q,
        esize: ElemSize::from_bits(size),
        op: perm_op,
        rd: low_u8(op & 0x1F),
        rn: low_u8((op >> 5) & 0x1F),
        rm: low_u8((op >> 16) & 0x1F),
    }))
}

const fn decode_two_reg(op: u32) -> DecodeOutcome {
    let is_q = ((op >> 30) & 1) != 0;
    let u = ((op >> 29) & 1) != 0;
    let size = (op >> 22) & 0x3;
    let opcode = (op >> 12) & 0x1F;
    let rd = low_u8(op & 0x1F);
    let rn = low_u8((op >> 5) & 0x1F);

    let (two_op, esize) = match (u, opcode, size) {
        (false, 0b00000, 0..=2) => (TwoRegOp::Rev64, ElemSize::from_bits(size)),
        (true, 0b00000, 0..=1) => (TwoRegOp::Rev32, ElemSize::from_bits(size)),
        (false, 0b00001, 0) => (TwoRegOp::Rev16, ElemSize::B),
        (false, 0b00100, 0..=2) => (TwoRegOp::Cls, ElemSize::from_bits(size)),
        (true, 0b00100, 0..=2) => (TwoRegOp::Clz, ElemSize::from_bits(size)),
        (false, 0b00101, 0) => (TwoRegOp::Cnt, ElemSize::B),
        (true, 0b00101, 0) => (TwoRegOp::Not, ElemSize::B),
        (false, 0b01011, 0..=3) => {
            if size == 3 && !is_q {
                return DecodeOutcome::Undefined;
            }
            (TwoRegOp::Abs, ElemSize::from_bits(size))
        }
        (true, 0b01011, 0..=3) => {
            if size == 3 && !is_q {
                return DecodeOutcome::Undefined;
            }
            (TwoRegOp::Neg, ElemSize::from_bits(size))
        }
        (false, 0b01111, 2) => (TwoRegOp::Fabs, ElemSize::S),
        (false, 0b01111, 3) if is_q => (TwoRegOp::Fabs, ElemSize::D),
        (true, 0b01111, 2) => (TwoRegOp::Fneg, ElemSize::S),
        (true, 0b01111, 3) if is_q => (TwoRegOp::Fneg, ElemSize::D),
        (false, 0b11101, 2) => (TwoRegOp::Frecpe, ElemSize::S),
        (false, 0b11101, 3) if is_q => (TwoRegOp::Frecpe, ElemSize::D),
        (true, 0b11101, 2) => (TwoRegOp::Frsqrte, ElemSize::S),
        (true, 0b11101, 3) if is_q => (TwoRegOp::Frsqrte, ElemSize::D),
        (_, 0b00100 | 0b11101, 3) => return DecodeOutcome::Undefined,
        _ => return DecodeOutcome::Unsupported,
    };
    DecodeOutcome::Decoded(DecodedInst::Neon(NeonInst::TwoReg {
        is_q,
        esize,
        op: two_op,
        rd,
        rn,
    }))
}

const fn decode_across_lanes(op: u32) -> DecodeOutcome {
    let is_q = ((op >> 30) & 1) != 0;
    let u = ((op >> 29) & 1) != 0;
    let size = (op >> 22) & 0x3;
    let opcode = (op >> 12) & 0x1F;
    if !u && opcode == 0b11011 {
        if size == 3 || (size == 2 && !is_q) {
            return DecodeOutcome::Undefined;
        }
        return DecodeOutcome::Decoded(DecodedInst::Neon(NeonInst::Addv {
            is_q,
            esize: ElemSize::from_bits(size),
            rd: low_u8(op & 0x1F),
            rn: low_u8((op >> 5) & 0x1F),
        }));
    }
    DecodeOutcome::Unsupported
}

const fn decode_three_same(op: u32) -> DecodeOutcome {
    let is_q = ((op >> 30) & 1) != 0;
    let u = ((op >> 29) & 1) != 0;
    let size = (op >> 22) & 0x3;
    let opcode = (op >> 11) & 0x1F;
    let rd = low_u8(op & 0x1F);
    let rn = low_u8((op >> 5) & 0x1F);
    let rm = low_u8((op >> 16) & 0x1F);

    if opcode == 0b00011 {
        let bit_op = match (u, size) {
            (false, 0) => BitwiseOp::And,
            (false, 1) => BitwiseOp::Bic,
            (false, 2) => BitwiseOp::Orr,
            (false, 3) => BitwiseOp::Orn,
            (true, 0) => BitwiseOp::Eor,
            (true, 1) => BitwiseOp::Bsl,
            (true, 2) => BitwiseOp::Bit,
            _ => BitwiseOp::Bif,
        };
        return DecodeOutcome::Decoded(DecodedInst::Neon(NeonInst::Bitwise {
            is_q,
            op: bit_op,
            rd,
            rn,
            rm,
        }));
    }

    if let Some((int_op, allow_d)) = match (u, opcode) {
        (false, 0b10000) => Some((VecIntOp::Add, true)),
        (true, 0b10000) => Some((VecIntOp::Sub, true)),
        (true, 0b10001) => Some((VecIntOp::Cmeq, true)),
        (false, 0b10001) => Some((VecIntOp::Cmtst, true)),
        (false, 0b00110) => Some((VecIntOp::Cmgt, true)),
        (true, 0b00110) => Some((VecIntOp::Cmhi, true)),
        (false, 0b00111) => Some((VecIntOp::Cmge, true)),
        (true, 0b00111) => Some((VecIntOp::Cmhs, true)),
        (false, 0b01100) => Some((VecIntOp::Smax, false)),
        (true, 0b01100) => Some((VecIntOp::Umax, false)),
        (false, 0b01101) => Some((VecIntOp::Smin, false)),
        (true, 0b01101) => Some((VecIntOp::Umin, false)),
        (false, 0b10011) => Some((VecIntOp::Mul, false)),
        (false, 0b10010) => Some((VecIntOp::Mla, false)),
        (true, 0b10010) => Some((VecIntOp::Mls, false)),
        _ => None,
    } {
        if size == 3 && (!allow_d || !is_q) {
            return DecodeOutcome::Undefined;
        }
        return DecodeOutcome::Decoded(DecodedInst::Neon(NeonInst::VecInt {
            is_q,
            esize: ElemSize::from_bits(size),
            op: int_op,
            rd,
            rn,
            rm,
        }));
    }

    if let Some((pw_op, allow_d)) = match (u, opcode) {
        (false, 0b10100) => Some((PairwiseOp::Smaxp, false)),
        (true, 0b10100) => Some((PairwiseOp::Umaxp, false)),
        (false, 0b10101) => Some((PairwiseOp::Sminp, false)),
        (true, 0b10101) => Some((PairwiseOp::Uminp, false)),
        (false, 0b10111) => Some((PairwiseOp::Addp, true)),
        _ => None,
    } {
        if size == 3 && (!allow_d || !is_q) {
            return DecodeOutcome::Undefined;
        }
        return DecodeOutcome::Decoded(DecodedInst::Neon(NeonInst::Pairwise {
            is_q,
            esize: ElemSize::from_bits(size),
            op: pw_op,
            rd,
            rn,
            rm,
        }));
    }

    if opcode == 0b00001 || opcode == 0b00101 {
        if size == 3 && !is_q {
            return DecodeOutcome::Undefined;
        }
        return DecodeOutcome::Decoded(DecodedInst::Neon(NeonInst::SatAddSub {
            is_q,
            esize: ElemSize::from_bits(size),
            signed: !u,
            is_sub: opcode == 0b00101,
            rd,
            rn,
            rm,
        }));
    }

    if matches!(opcode, 0b01000..=0b01011) {
        if size == 3 && !is_q {
            return DecodeOutcome::Undefined;
        }
        return DecodeOutcome::Decoded(DecodedInst::Neon(NeonInst::VarShift {
            is_q,
            esize: ElemSize::from_bits(size),
            signed: !u,
            round: (opcode & 0b00010) != 0,
            sat: (opcode & 0b00001) != 0,
            rd,
            rn,
            rm,
        }));
    }

    let sz_hi = (size >> 1) & 1;
    let is_f64 = (size & 1) != 0;
    let fp_op = match (u, sz_hi, opcode) {
        (false, 0, 0b11010) => VecFpOp::Add,
        (false, 1, 0b11010) => VecFpOp::Sub,
        (true, 0, 0b11011) => VecFpOp::Mul,
        (true, 0, 0b11111) => VecFpOp::Div,
        (false, 0, 0b11001) => VecFpOp::Mla,
        (false, 1, 0b11001) => VecFpOp::Mls,
        (false, 0, 0b11100) => VecFpOp::Cmeq,
        (true, 0, 0b11100) => VecFpOp::Cmge,
        (true, 1, 0b11100) => VecFpOp::Cmgt,
        (false, 0, 0b11111) => VecFpOp::Frecps,
        (false, 1, 0b11111) => VecFpOp::Frsqrts,
        _ => return DecodeOutcome::Unsupported,
    };
    if is_f64 && !is_q {
        return DecodeOutcome::Undefined;
    }
    DecodeOutcome::Decoded(DecodedInst::Neon(NeonInst::VecFp {
        is_q,
        is_f64,
        op: fp_op,
        rd,
        rn,
        rm,
    }))
}

fn read_lane_u64(val: u128, esize: ElemSize, idx: usize) -> u64 {
    let bytes = val.to_le_bytes();
    let off = idx.wrapping_mul(esize.bytes());
    let mut buf = [0u8; 8];
    for (i, dst) in buf.iter_mut().take(esize.bytes()).enumerate() {
        *dst = bytes.get(off.wrapping_add(i)).copied().unwrap_or(0);
    }
    u64::from_le_bytes(buf)
}

fn write_lane_u64(val: u128, esize: ElemSize, idx: usize, lane: u64) -> u128 {
    let mut bytes = val.to_le_bytes();
    let lane_bytes = lane.to_le_bytes();
    let off = idx.wrapping_mul(esize.bytes());
    for i in 0..esize.bytes() {
        if let (Some(dst), Some(&src)) = (bytes.get_mut(off.wrapping_add(i)), lane_bytes.get(i)) {
            *dst = src;
        }
    }
    u128::from_le_bytes(bytes)
}

fn broadcast_lane(lane: u64, esize: ElemSize, is_q: bool) -> u128 {
    let count = esize.lane_count(is_q);
    let mut out = 0u128;
    for idx in 0..count {
        out = write_lane_u64(out, esize, idx, lane);
    }
    out
}

fn execute_smov(core: &mut InterpA64, dest_64: bool, esize: ElemSize, idx: u8, rd: u8, rn: u8) {
    let raw = read_lane_u64(core.read_simd(rn), esize, usize::from(idx));
    let [b0, b1, b2, b3, ..] = raw.to_le_bytes();
    let signed = match esize {
        ElemSize::B => i64::from(i8::from_le_bytes([b0])),
        ElemSize::H => i64::from(i16::from_le_bytes([b0, b1])),
        ElemSize::S | ElemSize::D => i64::from(i32::from_le_bytes([b0, b1, b2, b3])),
    };
    let out = if dest_64 {
        signed.cast_unsigned()
    } else {
        signed.cast_unsigned() & 0xFFFF_FFFF
    };
    core.write_gpr_or_zr(rd, out);
}

/// Executes a decoded NEON vector instruction on `core`.
pub(crate) fn execute(core: &mut InterpA64, pc: GuestVAddr, inst: NeonInst) -> ExecStep {
    match inst {
        NeonInst::DupGen { .. }
        | NeonInst::DupElem { .. }
        | NeonInst::InsGen { .. }
        | NeonInst::InsElem { .. }
        | NeonInst::Umov { .. }
        | NeonInst::Smov { .. } => execute_copy(core, inst),
        NeonInst::ModImm {
            is_q,
            op,
            imm64,
            rd,
        } => execute_mod_imm(core, is_q, op, imm64, rd),
        NeonInst::Bitwise {
            is_q,
            op,
            rd,
            rn,
            rm,
        } => execute_bitwise(core, is_q, op, rd, rn, rm),
        NeonInst::VecInt {
            is_q,
            esize,
            op,
            rd,
            rn,
            rm,
        } => execute_vec_int(core, is_q, esize, op, rd, rn, rm),
        NeonInst::Pairwise {
            is_q,
            esize,
            op,
            rd,
            rn,
            rm,
        } => execute_pairwise(core, is_q, esize, op, rd, rn, rm),
        NeonInst::SatAddSub {
            is_q,
            esize,
            signed,
            is_sub,
            rd,
            rn,
            rm,
        } => execute_sat_add_sub(core, is_q, esize, signed, is_sub, rd, rn, rm),
        NeonInst::VarShift {
            is_q,
            esize,
            signed,
            round,
            sat,
            rd,
            rn,
            rm,
        } => execute_var_shift(core, is_q, esize, (signed, round, sat), (rd, rn, rm)),
        NeonInst::VecFp {
            is_q,
            is_f64,
            op,
            rd,
            rn,
            rm,
        } => execute_vec_fp(core, is_q, is_f64, op, rd, rn, rm),
        NeonInst::TwoReg {
            is_q,
            esize,
            op,
            rd,
            rn,
        } => execute_two_reg(core, is_q, esize, op, rd, rn),
        NeonInst::Addv {
            is_q,
            esize,
            rd,
            rn,
        } => execute_addv(core, is_q, esize, rd, rn),
        NeonInst::ShiftImm {
            is_q,
            esize,
            op,
            amount,
            rd,
            rn,
        } => execute_shift_imm(core, is_q, esize, op, amount, rd, rn),
        NeonInst::ThreeDiff {
            is_q,
            src_esize,
            op,
            rd,
            rn,
            rm,
        } => execute_three_diff(core, is_q, src_esize, op, rd, rn, rm),
        NeonInst::Ext {
            is_q,
            pos,
            rd,
            rn,
            rm,
        } => execute_ext(core, is_q, pos, rd, rn, rm),
        NeonInst::Tbl {
            is_q,
            is_tbx,
            regs,
            rd,
            rn,
            rm,
        } => execute_tbl(core, is_q, is_tbx, regs, rd, rn, rm),
        NeonInst::ScalarFpEst {
            is_f64,
            is_rsqrt,
            rd,
            rn,
        } => execute_scalar_fp_est(core, is_f64, is_rsqrt, rd, rn),
        NeonInst::ScalarFpStep {
            is_f64,
            is_rsqrt,
            rd,
            rn,
            rm,
        } => execute_scalar_fp_step(core, is_f64, is_rsqrt, rd, rn, rm),
        NeonInst::Permute {
            is_q,
            esize,
            op,
            rd,
            rn,
            rm,
        } => execute_permute(core, is_q, esize, op, rd, rn, rm),
    }
    ExecStep::NextPc(GuestVAddr::new(pc.get().wrapping_add(4)))
}

fn execute_copy(core: &mut InterpA64, inst: NeonInst) {
    match inst {
        NeonInst::DupGen {
            is_q,
            esize,
            rd,
            rn,
        } => core.write_simd(rd, broadcast_lane(core.read_gpr_or_zr(rn), esize, is_q)),
        NeonInst::DupElem {
            is_q,
            esize,
            idx,
            rd,
            rn,
        } => {
            let lane = read_lane_u64(core.read_simd(rn), esize, usize::from(idx));
            core.write_simd(rd, broadcast_lane(lane, esize, is_q));
        }
        NeonInst::InsGen { esize, idx, rd, rn } => {
            let out = write_lane_u64(
                core.read_simd(rd),
                esize,
                usize::from(idx),
                core.read_gpr_or_zr(rn),
            );
            core.write_simd(rd, out);
        }
        NeonInst::InsElem {
            esize,
            dst_idx,
            src_idx,
            rd,
            rn,
        } => {
            let lane = read_lane_u64(core.read_simd(rn), esize, usize::from(src_idx));
            let out = write_lane_u64(core.read_simd(rd), esize, usize::from(dst_idx), lane);
            core.write_simd(rd, out);
        }
        NeonInst::Umov { esize, idx, rd, rn } => {
            core.write_gpr_or_zr(
                rd,
                read_lane_u64(core.read_simd(rn), esize, usize::from(idx)),
            );
        }
        NeonInst::Smov {
            dest_64,
            esize,
            idx,
            rd,
            rn,
        } => execute_smov(core, dest_64, esize, idx, rd, rn),
        _ => {}
    }
}

fn mask_q(val: u128, is_q: bool) -> u128 {
    if is_q {
        val
    } else {
        val & u128::from(u64::MAX)
    }
}

fn execute_mod_imm(core: &mut InterpA64, is_q: bool, op: ModImmOp, imm64: u64, rd: u8) {
    let imm = if is_q {
        u128_from_le_u64_pair([imm64, imm64])
    } else {
        u128::from(imm64)
    };
    let cur = core.read_simd(rd);
    let out = match op {
        ModImmOp::Movi => imm,
        ModImmOp::Mvni => !imm,
        ModImmOp::Orr => cur | imm,
        ModImmOp::Bic => cur & !imm,
    };
    core.write_simd(rd, mask_q(out, is_q));
}

fn execute_bitwise(core: &mut InterpA64, is_q: bool, op: BitwiseOp, rd: u8, rn: u8, rm: u8) {
    let n = core.read_simd(rn);
    let m = core.read_simd(rm);
    let d = core.read_simd(rd);
    let out = match op {
        BitwiseOp::And => n & m,
        BitwiseOp::Bic => n & !m,
        BitwiseOp::Orr => n | m,
        BitwiseOp::Orn => n | !m,
        BitwiseOp::Eor => n ^ m,
        BitwiseOp::Bsl => m ^ ((n ^ m) & d),
        BitwiseOp::Bit => d ^ ((n ^ d) & m),
        BitwiseOp::Bif => n ^ ((d ^ n) & m),
    };
    core.write_simd(rd, mask_q(out, is_q));
}

fn sign_ext_lane(raw: u64, esize: ElemSize) -> i64 {
    let [b0, b1, b2, b3, ..] = raw.to_le_bytes();
    match esize {
        ElemSize::B => i64::from(i8::from_le_bytes([b0])),
        ElemSize::H => i64::from(i16::from_le_bytes([b0, b1])),
        ElemSize::S => i64::from(i32::from_le_bytes([b0, b1, b2, b3])),
        ElemSize::D => raw.cast_signed(),
    }
}

fn execute_vec_int(
    core: &mut InterpA64,
    is_q: bool,
    esize: ElemSize,
    op: VecIntOp,
    rd: u8,
    rn: u8,
    rm: u8,
) {
    let vn = core.read_simd(rn);
    let vm = core.read_simd(rm);
    let vd = core.read_simd(rd);
    let count = esize.lane_count(is_q);
    let mut out = 0u128;
    for idx in 0..count {
        let a = read_lane_u64(vn, esize, idx);
        let b = read_lane_u64(vm, esize, idx);
        let res = match op {
            VecIntOp::Add => a.wrapping_add(b),
            VecIntOp::Sub => a.wrapping_sub(b),
            VecIntOp::Cmeq => {
                if a == b {
                    u64::MAX
                } else {
                    0
                }
            }
            VecIntOp::Cmgt => {
                if sign_ext_lane(a, esize) > sign_ext_lane(b, esize) {
                    u64::MAX
                } else {
                    0
                }
            }
            VecIntOp::Cmge => {
                if sign_ext_lane(a, esize) >= sign_ext_lane(b, esize) {
                    u64::MAX
                } else {
                    0
                }
            }
            VecIntOp::Cmhi => {
                if a > b {
                    u64::MAX
                } else {
                    0
                }
            }
            VecIntOp::Cmhs => {
                if a >= b {
                    u64::MAX
                } else {
                    0
                }
            }
            VecIntOp::Cmtst => {
                if (a & b) != 0 {
                    u64::MAX
                } else {
                    0
                }
            }
            VecIntOp::Smax => {
                if sign_ext_lane(a, esize) >= sign_ext_lane(b, esize) {
                    a
                } else {
                    b
                }
            }
            VecIntOp::Umax => a.max(b),
            VecIntOp::Smin => {
                if sign_ext_lane(a, esize) <= sign_ext_lane(b, esize) {
                    a
                } else {
                    b
                }
            }
            VecIntOp::Umin => a.min(b),
            VecIntOp::Mul => a.wrapping_mul(b),
            VecIntOp::Mla => read_lane_u64(vd, esize, idx).wrapping_add(a.wrapping_mul(b)),
            VecIntOp::Mls => read_lane_u64(vd, esize, idx).wrapping_sub(a.wrapping_mul(b)),
        };
        out = write_lane_u64(out, esize, idx, res);
    }
    core.write_simd(rd, out);
}

fn eval_pairwise_lane(a: u64, b: u64, esize: ElemSize, op: PairwiseOp) -> u64 {
    match op {
        PairwiseOp::Addp => a.wrapping_add(b),
        PairwiseOp::Smaxp => {
            if sign_ext_lane(a, esize) >= sign_ext_lane(b, esize) {
                a
            } else {
                b
            }
        }
        PairwiseOp::Umaxp => a.max(b),
        PairwiseOp::Sminp => {
            if sign_ext_lane(a, esize) <= sign_ext_lane(b, esize) {
                a
            } else {
                b
            }
        }
        PairwiseOp::Uminp => a.min(b),
    }
}

fn execute_pairwise(
    core: &mut InterpA64,
    is_q: bool,
    esize: ElemSize,
    op: PairwiseOp,
    rd: u8,
    rn: u8,
    rm: u8,
) {
    let vn = core.read_simd(rn);
    let vm = core.read_simd(rm);
    let half = esize.lane_count(is_q) >> 1;
    let mut out = 0u128;
    for i in 0..half {
        let lo_a = read_lane_u64(vn, esize, i.wrapping_mul(2));
        let lo_b = read_lane_u64(vn, esize, i.wrapping_mul(2).wrapping_add(1));
        out = write_lane_u64(out, esize, i, eval_pairwise_lane(lo_a, lo_b, esize, op));
        let hi_a = read_lane_u64(vm, esize, i.wrapping_mul(2));
        let hi_b = read_lane_u64(vm, esize, i.wrapping_mul(2).wrapping_add(1));
        out = write_lane_u64(
            out,
            esize,
            half.wrapping_add(i),
            eval_pairwise_lane(hi_a, hi_b, esize, op),
        );
    }
    core.write_simd(rd, out);
}

const fn low_u64_u128(val: u128) -> u64 {
    u128_to_le_u64_pair(val)[0]
}

fn sat_add_sub_lane(
    lhs: u64,
    rhs: u64,
    esize: ElemSize,
    signed: bool,
    is_sub: bool,
) -> (u64, bool) {
    let width = esize.bits();
    if signed {
        let half = 1i128 << width.wrapping_sub(1);
        let min_s = half.wrapping_neg();
        let max_s = half.wrapping_sub(1);
        let lhs_i = i128::from(sign_ext_lane(lhs, esize));
        let rhs_i = i128::from(sign_ext_lane(rhs, esize));
        let wide = if is_sub {
            lhs_i.wrapping_sub(rhs_i)
        } else {
            lhs_i.wrapping_add(rhs_i)
        };
        let clamped = wide.clamp(min_s, max_s);
        (low_u64_u128(clamped.cast_unsigned()), clamped != wide)
    } else {
        let max_u = u128::MAX >> 128u32.wrapping_sub(width);
        let lhs_u = u128::from(lhs);
        let rhs_u = u128::from(rhs);
        if is_sub {
            if lhs_u < rhs_u {
                (0, true)
            } else {
                (low_u64_u128(lhs_u.wrapping_sub(rhs_u)), false)
            }
        } else {
            let wide = lhs_u.wrapping_add(rhs_u);
            if wide > max_u {
                (low_u64_u128(max_u), true)
            } else {
                (low_u64_u128(wide), false)
            }
        }
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "internal helper mirrors decoded SatAddSub fields"
)]
fn execute_sat_add_sub(
    core: &mut InterpA64,
    is_q: bool,
    esize: ElemSize,
    signed: bool,
    is_sub: bool,
    rd: u8,
    rn: u8,
    rm: u8,
) {
    let vn = core.read_simd(rn);
    let vm = core.read_simd(rm);
    let count = esize.lane_count(is_q);
    let mut out = 0u128;
    let mut any_sat = false;
    for idx in 0..count {
        let a = read_lane_u64(vn, esize, idx);
        let b = read_lane_u64(vm, esize, idx);
        let (res, sat) = sat_add_sub_lane(a, b, esize, signed, is_sub);
        any_sat |= sat;
        out = write_lane_u64(out, esize, idx, res);
    }
    if any_sat {
        let ctx = core.ctx_mut();
        ctx.fpsr = Fpsr::new(ctx.fpsr.raw() | Fpsr::QC_BIT);
    }
    core.write_simd(rd, out);
}

fn var_shift_left_lane(a: u64, s: u32, esize: ElemSize, signed: bool, sat: bool) -> (u64, bool) {
    let w = esize.bits();
    if !sat {
        let res = if s >= w { 0 } else { a.wrapping_shl(s) };
        return (res, false);
    }
    if signed {
        let x = i128::from(sign_ext_lane(a, esize));
        let half = 1i128 << w.wrapping_sub(1);
        let min_s = half.wrapping_neg();
        let max_s = half.wrapping_sub(1);
        let wide = if s >= 64 {
            match x.cmp(&0) {
                Ordering::Equal => 0,
                Ordering::Greater => max_s.wrapping_add(1),
                Ordering::Less => min_s.wrapping_sub(1),
            }
        } else {
            x << s
        };
        let clamped = wide.clamp(min_s, max_s);
        (low_u64_u128(clamped.cast_unsigned()), clamped != wide)
    } else {
        let x = u128::from(a);
        if x == 0 {
            return (0, false);
        }
        let max_u = u128::MAX >> 128u32.wrapping_sub(w);
        if s >= w {
            return (low_u64_u128(max_u), true);
        }
        let wide = x << s;
        if wide > max_u {
            (low_u64_u128(max_u), true)
        } else {
            (low_u64_u128(wide), false)
        }
    }
}

fn var_shift_right_lane(a: u64, r: u32, esize: ElemSize, signed: bool, round: bool) -> u64 {
    let w = esize.bits();
    if signed {
        let x = i128::from(sign_ext_lane(a, esize));
        if round {
            if r >= w {
                0
            } else {
                let res = x.wrapping_add(1i128 << r.wrapping_sub(1)) >> r;
                low_u64_u128(res.cast_unsigned())
            }
        } else if r >= w {
            if x < 0 { u64::MAX } else { 0 }
        } else {
            low_u64_u128((x >> r).cast_unsigned())
        }
    } else if round {
        if r > w {
            0
        } else {
            let res = u128::from(a).wrapping_add(1u128 << r.wrapping_sub(1)) >> r;
            low_u64_u128(res)
        }
    } else if r >= w {
        0
    } else {
        a.wrapping_shr(r)
    }
}

fn execute_var_shift(
    core: &mut InterpA64,
    is_q: bool,
    esize: ElemSize,
    mode: (bool, bool, bool),
    regs: (u8, u8, u8),
) {
    let (signed, round, sat) = mode;
    let (rd, rn, rm) = regs;
    let vn = core.read_simd(rn);
    let vm = core.read_simd(rm);
    let count = esize.lane_count(is_q);
    let mut out = 0u128;
    let mut any_sat = false;
    for idx in 0..count {
        let a = read_lane_u64(vn, esize, idx);
        let [sb, ..] = read_lane_u64(vm, esize, idx).to_le_bytes();
        let shift = i8::from_le_bytes([sb]);
        let (lane_out, did_sat) = if shift >= 0 {
            var_shift_left_lane(a, u32::from(shift.unsigned_abs()), esize, signed, sat)
        } else {
            (
                var_shift_right_lane(a, u32::from(shift.unsigned_abs()), esize, signed, round),
                false,
            )
        };
        any_sat |= did_sat;
        out = write_lane_u64(out, esize, idx, lane_out);
    }
    if any_sat {
        let ctx = core.ctx_mut();
        ctx.fpsr = Fpsr::new(ctx.fpsr.raw() | Fpsr::QC_BIT);
    }
    core.write_simd(rd, out);
}

fn fp_cmp_mask(ord: Option<Ordering>, op: VecFpOp) -> u64 {
    let hit = match op {
        VecFpOp::Cmeq => ord == Some(Ordering::Equal),
        VecFpOp::Cmgt => ord == Some(Ordering::Greater),
        VecFpOp::Cmge => matches!(ord, Some(Ordering::Greater | Ordering::Equal)),
        _ => false,
    };
    if hit { u64::MAX } else { 0 }
}

fn execute_vec_fp(
    core: &mut InterpA64,
    is_q: bool,
    is_f64: bool,
    op: VecFpOp,
    rd: u8,
    rn: u8,
    rm: u8,
) {
    let fpcr = core.ctx().fpcr;
    let rmode = fpcr.rounding_mode();
    let dn = fpcr.dn();
    let vn = core.read_simd(rn);
    let vm = core.read_simd(rm);
    let vd = core.read_simd(rd);
    let mut out = 0u128;
    if is_f64 {
        let pn = u128_to_le_u64_pair(vn);
        let pm = u128_to_le_u64_pair(vm);
        let pd = u128_to_le_u64_pair(vd);
        let mut res = [0u64; 2];
        for idx in 0..2 {
            let op_n = pn.get(idx).copied().unwrap_or(0);
            let op_m = pm.get(idx).copied().unwrap_or(0);
            let addend = pd.get(idx).copied().unwrap_or(0);
            let lane = match op {
                VecFpOp::Add => softfloat::fadd_f64(op_n, op_m, rmode, dn),
                VecFpOp::Sub => softfloat::fsub_f64(op_n, op_m, rmode, dn),
                VecFpOp::Mul => softfloat::fmul_f64(op_n, op_m, rmode, dn),
                VecFpOp::Div => softfloat::fdiv_f64(op_n, op_m, rmode, dn),
                VecFpOp::Mla => softfloat::fma_f64(addend, op_n, op_m, rmode, dn),
                VecFpOp::Mls => {
                    softfloat::fma_f64(addend, op_n ^ 0x8000_0000_0000_0000, op_m, rmode, dn)
                }
                VecFpOp::Cmeq | VecFpOp::Cmgt | VecFpOp::Cmge => {
                    fp_cmp_mask(f64::from_bits(op_n).partial_cmp(&f64::from_bits(op_m)), op)
                }
                VecFpOp::Frecps => softfloat::frecps_f64(op_n, op_m, rmode, dn),
                VecFpOp::Frsqrts => softfloat::frsqrts_f64(op_n, op_m, rmode, dn),
            };
            if let Some(slot) = res.get_mut(idx) {
                *slot = lane;
            }
        }
        out = u128_from_le_u64_pair(res);
    } else {
        let count = if is_q { 4 } else { 2 };
        for idx in 0..count {
            let op_n =
                u32::try_from(read_lane_u64(vn, ElemSize::S, idx) & 0xFFFF_FFFF).unwrap_or(0);
            let op_m =
                u32::try_from(read_lane_u64(vm, ElemSize::S, idx) & 0xFFFF_FFFF).unwrap_or(0);
            let addend =
                u32::try_from(read_lane_u64(vd, ElemSize::S, idx) & 0xFFFF_FFFF).unwrap_or(0);
            let lane = match op {
                VecFpOp::Add => u64::from(softfloat::fadd_f32(op_n, op_m, rmode, dn)),
                VecFpOp::Sub => u64::from(softfloat::fsub_f32(op_n, op_m, rmode, dn)),
                VecFpOp::Mul => u64::from(softfloat::fmul_f32(op_n, op_m, rmode, dn)),
                VecFpOp::Div => u64::from(softfloat::fdiv_f32(op_n, op_m, rmode, dn)),
                VecFpOp::Mla => u64::from(softfloat::fma_f32(addend, op_n, op_m, rmode, dn)),
                VecFpOp::Mls => u64::from(softfloat::fma_f32(
                    addend,
                    op_n ^ 0x8000_0000,
                    op_m,
                    rmode,
                    dn,
                )),
                VecFpOp::Cmeq | VecFpOp::Cmgt | VecFpOp::Cmge => {
                    fp_cmp_mask(f32::from_bits(op_n).partial_cmp(&f32::from_bits(op_m)), op)
                }
                VecFpOp::Frecps => u64::from(softfloat::frecps_f32(op_n, op_m, rmode, dn)),
                VecFpOp::Frsqrts => u64::from(softfloat::frsqrts_f32(op_n, op_m, rmode, dn)),
            };
            out = write_lane_u64(out, ElemSize::S, idx, lane);
        }
    }
    core.write_simd(rd, out);
}

fn execute_two_reg(
    core: &mut InterpA64,
    is_q: bool,
    esize: ElemSize,
    op: TwoRegOp,
    rd: u8,
    rn: u8,
) {
    let vn = core.read_simd(rn);
    let total = if is_q { 16 } else { 8 };
    let out = match op {
        TwoRegOp::Not => mask_q(!vn, is_q),
        TwoRegOp::Cnt => {
            let src = vn.to_le_bytes();
            let mut dst = [0u8; 16];
            for i in 0..total {
                if let (Some(d), Some(&s)) = (dst.get_mut(i), src.get(i)) {
                    *d = low_u8(s.count_ones());
                }
            }
            u128::from_le_bytes(dst)
        }
        TwoRegOp::Rev64 | TwoRegOp::Rev32 | TwoRegOp::Rev16 => {
            let group_shift = match op {
                TwoRegOp::Rev64 => 3u32,
                TwoRegOp::Rev32 => 2u32,
                _ => 1u32,
            };
            let elems_per_group = (1usize << group_shift) >> esize.shift();
            let groups = total >> group_shift;
            let mut res = 0u128;
            for g in 0..groups {
                let base = g.wrapping_mul(elems_per_group);
                for i in 0..elems_per_group {
                    let src_idx =
                        base.wrapping_add(elems_per_group.wrapping_sub(1).wrapping_sub(i));
                    let lane = read_lane_u64(vn, esize, src_idx);
                    res = write_lane_u64(res, esize, base.wrapping_add(i), lane);
                }
            }
            res
        }
        TwoRegOp::Cls
        | TwoRegOp::Clz
        | TwoRegOp::Abs
        | TwoRegOp::Neg
        | TwoRegOp::Fabs
        | TwoRegOp::Fneg
        | TwoRegOp::Frecpe
        | TwoRegOp::Frsqrte => {
            let fpcr = core.ctx().fpcr;
            let rmode = fpcr.rounding_mode();
            let dn = fpcr.dn();
            let count = esize.lane_count(is_q);
            let mut res = 0u128;
            let mut fpsr_flags = 0u32;
            for idx in 0..count {
                let lane = read_lane_u64(vn, esize, idx);
                let val = match op {
                    TwoRegOp::Frecpe => {
                        if esize == ElemSize::S {
                            let (bits, flags) = softfloat::frecpe_f32(
                                u32::try_from(lane & 0xFFFF_FFFF).unwrap_or(0),
                                rmode,
                                dn,
                            );
                            fpsr_flags |= flags;
                            u64::from(bits)
                        } else {
                            let (bits, flags) = softfloat::frecpe_f64(lane, rmode, dn);
                            fpsr_flags |= flags;
                            bits
                        }
                    }
                    TwoRegOp::Frsqrte => {
                        if esize == ElemSize::S {
                            let (bits, flags) = softfloat::frsqrte_f32(
                                u32::try_from(lane & 0xFFFF_FFFF).unwrap_or(0),
                                dn,
                            );
                            fpsr_flags |= flags;
                            u64::from(bits)
                        } else {
                            let (bits, flags) = softfloat::frsqrte_f64(lane, dn);
                            fpsr_flags |= flags;
                            bits
                        }
                    }
                    _ => eval_two_reg_lane(lane, esize, op),
                };
                res = write_lane_u64(res, esize, idx, val);
            }
            if fpsr_flags != 0 {
                let ctx = core.ctx_mut();
                ctx.fpsr = Fpsr::new(ctx.fpsr.raw() | fpsr_flags);
            }
            res
        }
    };
    core.write_simd(rd, out);
}

fn eval_two_reg_lane(lane: u64, esize: ElemSize, op: TwoRegOp) -> u64 {
    let [b0, b1, b2, b3, ..] = lane.to_le_bytes();
    match op {
        TwoRegOp::Cls => match esize {
            ElemSize::B => {
                let sign = if (b0 >> 7) != 0 { u8::MAX } else { 0 };
                u64::from((b0 ^ sign).leading_zeros().saturating_sub(1))
            }
            ElemSize::H => {
                let v = u16::from_le_bytes([b0, b1]);
                let sign = if (v >> 15) != 0 { u16::MAX } else { 0 };
                u64::from((v ^ sign).leading_zeros().saturating_sub(1))
            }
            ElemSize::S | ElemSize::D => {
                let v = u32::from_le_bytes([b0, b1, b2, b3]);
                let sign = if (v >> 31) != 0 { u32::MAX } else { 0 };
                u64::from((v ^ sign).leading_zeros().saturating_sub(1))
            }
        },
        TwoRegOp::Clz => match esize {
            ElemSize::B => u64::from(b0.leading_zeros()),
            ElemSize::H => u64::from(u16::from_le_bytes([b0, b1]).leading_zeros()),
            ElemSize::S | ElemSize::D => {
                u64::from(u32::from_le_bytes([b0, b1, b2, b3]).leading_zeros())
            }
        },
        TwoRegOp::Abs => sign_ext_lane(lane, esize).unsigned_abs(),
        TwoRegOp::Neg => 0u64.wrapping_sub(lane),
        TwoRegOp::Fabs => match esize {
            ElemSize::S => lane & 0x7FFF_FFFF,
            _ => lane & 0x7FFF_FFFF_FFFF_FFFF,
        },
        _ => match esize {
            ElemSize::S => lane ^ 0x8000_0000,
            _ => lane ^ 0x8000_0000_0000_0000,
        },
    }
}

fn execute_addv(core: &mut InterpA64, is_q: bool, esize: ElemSize, rd: u8, rn: u8) {
    let vn = core.read_simd(rn);
    let count = esize.lane_count(is_q);
    let mut sum = 0u64;
    for idx in 0..count {
        sum = sum.wrapping_add(read_lane_u64(vn, esize, idx));
    }
    let out = write_lane_u64(0, esize, 0, sum);
    core.write_simd(rd, out);
}

fn sqshlu_lane(raw: u64, esize: ElemSize, amount: u32) -> (u64, bool) {
    let signed_val = sign_ext_lane(raw, esize);
    if signed_val < 0 {
        return (0, true);
    }
    let max_u = u128::MAX >> 128u32.wrapping_sub(esize.bits());
    let wide = u128::from(signed_val.cast_unsigned()) << amount;
    let clamped = wide.min(max_u);
    (low_u64_u128(clamped), clamped != wide)
}

fn qrshrn_lane(
    raw: u64,
    src_esize: ElemSize,
    dst_esize: ElemSize,
    amount: u32,
    signed: bool,
) -> (u64, bool) {
    if signed {
        let src_i = i128::from(sign_ext_lane(raw, src_esize));
        let rounded = src_i.wrapping_add(1i128 << amount.wrapping_sub(1)) >> amount;
        let half = 1i128 << dst_esize.bits().wrapping_sub(1);
        let clamped = rounded.clamp(half.wrapping_neg(), half.wrapping_sub(1));
        (low_u64_u128(clamped.cast_unsigned()), clamped != rounded)
    } else {
        let rounded = u128::from(raw).wrapping_add(1u128 << amount.wrapping_sub(1)) >> amount;
        let max_u = u128::MAX >> 128u32.wrapping_sub(dst_esize.bits());
        let clamped = rounded.min(max_u);
        (low_u64_u128(clamped), clamped != rounded)
    }
}

fn execute_narrow_shift_imm(
    core: &mut InterpA64,
    is_q: bool,
    dst_esize: ElemSize,
    signed: bool,
    amount: u32,
    rd: u8,
    rn: u8,
) {
    let src_esize = match dst_esize {
        ElemSize::B => ElemSize::H,
        ElemSize::H => ElemSize::S,
        _ => ElemSize::D,
    };
    let vn = core.read_simd(rn);
    let count = dst_esize.lane_count(false);
    let mut out = if is_q {
        core.read_simd(rd) & u128::from(u64::MAX)
    } else {
        0u128
    };
    let dst_base = if is_q { count } else { 0 };
    let mut any_sat = false;
    for idx in 0..count {
        let raw = read_lane_u64(vn, src_esize, idx);
        let (lane_out, did_sat) = qrshrn_lane(raw, src_esize, dst_esize, amount, signed);
        any_sat |= did_sat;
        out = write_lane_u64(out, dst_esize, dst_base.wrapping_add(idx), lane_out);
    }
    if any_sat {
        let ctx = core.ctx_mut();
        ctx.fpsr = Fpsr::new(ctx.fpsr.raw() | Fpsr::QC_BIT);
    }
    core.write_simd(rd, out);
}

fn execute_shift_imm(
    core: &mut InterpA64,
    is_q: bool,
    esize: ElemSize,
    op: ShiftImmOp,
    amount: u32,
    rd: u8,
    rn: u8,
) {
    if matches!(op, ShiftImmOp::Sqrshrn | ShiftImmOp::Uqrshrn) {
        execute_narrow_shift_imm(
            core,
            is_q,
            esize,
            matches!(op, ShiftImmOp::Sqrshrn),
            amount,
            rd,
            rn,
        );
        return;
    }
    let vn = core.read_simd(rn);
    let width_bits = esize.bits();
    let count = esize.lane_count(is_q);
    let mut out = 0u128;
    let mut any_sat = false;
    for idx in 0..count {
        let raw = read_lane_u64(vn, esize, idx);
        let res = match op {
            ShiftImmOp::Shl => raw.wrapping_shl(amount),
            ShiftImmOp::Ushr => {
                if amount >= width_bits {
                    0
                } else {
                    raw.wrapping_shr(amount)
                }
            }
            ShiftImmOp::Sshr => {
                let s = sign_ext_lane(raw, esize);
                if amount >= width_bits {
                    if s < 0 { u64::MAX } else { 0 }
                } else {
                    s.wrapping_shr(amount).cast_unsigned()
                }
            }
            ShiftImmOp::Sqshlu | ShiftImmOp::Sqrshrn | ShiftImmOp::Uqrshrn => {
                let (lane_out, did_sat) = sqshlu_lane(raw, esize, amount);
                any_sat |= did_sat;
                lane_out
            }
        };
        out = write_lane_u64(out, esize, idx, res);
    }
    if any_sat {
        let ctx = core.ctx_mut();
        ctx.fpsr = Fpsr::new(ctx.fpsr.raw() | Fpsr::QC_BIT);
    }
    core.write_simd(rd, out);
}

fn execute_three_diff(
    core: &mut InterpA64,
    is_q: bool,
    src_esize: ElemSize,
    op: ThreeDiffOp,
    rd: u8,
    rn: u8,
    rm: u8,
) {
    let dst_esize = match src_esize {
        ElemSize::H => ElemSize::S,
        _ => ElemSize::D,
    };
    let count = dst_esize.lane_count(true);
    let part_off = if is_q { count } else { 0 };
    let half = 1i128 << dst_esize.bits().wrapping_sub(1);
    let min_d = half.wrapping_neg();
    let max_d = half.wrapping_sub(1);
    let vn = core.read_simd(rn);
    let vm = core.read_simd(rm);
    let vd = core.read_simd(rd);
    let mut out = 0u128;
    let mut any_sat = false;
    for idx in 0..count {
        let src_idx = part_off.wrapping_add(idx);
        let lhs = i128::from(sign_ext_lane(
            read_lane_u64(vn, src_esize, src_idx),
            src_esize,
        ));
        let rhs = i128::from(sign_ext_lane(
            read_lane_u64(vm, src_esize, src_idx),
            src_esize,
        ));
        let prod_wide = lhs.wrapping_mul(rhs).wrapping_mul(2);
        let prod = prod_wide.clamp(min_d, max_d);
        let mut sat = prod != prod_wide;
        let final_val = match op {
            ThreeDiffOp::Sqdmull => prod,
            ThreeDiffOp::Sqdmlal | ThreeDiffOp::Sqdmlsl => {
                let acc = i128::from(sign_ext_lane(read_lane_u64(vd, dst_esize, idx), dst_esize));
                let sum_wide = if matches!(op, ThreeDiffOp::Sqdmlsl) {
                    acc.wrapping_sub(prod)
                } else {
                    acc.wrapping_add(prod)
                };
                let clamped = sum_wide.clamp(min_d, max_d);
                sat |= clamped != sum_wide;
                clamped
            }
        };
        any_sat |= sat;
        out = write_lane_u64(out, dst_esize, idx, low_u64_u128(final_val.cast_unsigned()));
    }
    if any_sat {
        let ctx = core.ctx_mut();
        ctx.fpsr = Fpsr::new(ctx.fpsr.raw() | Fpsr::QC_BIT);
    }
    core.write_simd(rd, out);
}

fn execute_ext(core: &mut InterpA64, is_q: bool, pos: u8, rd: u8, rn: u8, rm: u8) {
    let len = if is_q { 16usize } else { 8usize };
    let bn = core.read_simd(rn).to_le_bytes();
    let bm = core.read_simd(rm).to_le_bytes();
    let mut dst = [0u8; 16];
    let shift = usize::from(pos);
    for i in 0..len {
        let idx = shift.wrapping_add(i);
        let byte = if idx < len {
            bn.get(idx).copied().unwrap_or(0)
        } else {
            bm.get(idx.wrapping_sub(len)).copied().unwrap_or(0)
        };
        if let Some(slot) = dst.get_mut(i) {
            *slot = byte;
        }
    }
    core.write_simd(rd, u128::from_le_bytes(dst));
}

fn execute_scalar_fp_est(core: &mut InterpA64, is_f64: bool, is_rsqrt: bool, rd: u8, rn: u8) {
    let fpcr = core.ctx().fpcr;
    let rmode = fpcr.rounding_mode();
    let dn = fpcr.dn();
    let vn = core.read_simd(rn);
    let (out, fpsr_flags) = if is_f64 {
        let bits = u128_to_le_u64_pair(vn)[0];
        let (res, flags) = if is_rsqrt {
            softfloat::frsqrte_f64(bits, dn)
        } else {
            softfloat::frecpe_f64(bits, rmode, dn)
        };
        (u128::from(res), flags)
    } else {
        let [b0, b1, b2, b3, ..] = vn.to_le_bytes();
        let bits = u32::from_le_bytes([b0, b1, b2, b3]);
        let (res, flags) = if is_rsqrt {
            softfloat::frsqrte_f32(bits, dn)
        } else {
            softfloat::frecpe_f32(bits, rmode, dn)
        };
        (u128::from(res), flags)
    };
    if fpsr_flags != 0 {
        let ctx = core.ctx_mut();
        ctx.fpsr = Fpsr::new(ctx.fpsr.raw() | fpsr_flags);
    }
    core.write_simd(rd, out);
}

fn execute_scalar_fp_step(
    core: &mut InterpA64,
    is_f64: bool,
    is_rsqrt: bool,
    rd: u8,
    rn: u8,
    rm: u8,
) {
    let fpcr = core.ctx().fpcr;
    let rmode = fpcr.rounding_mode();
    let dn = fpcr.dn();
    let vn = core.read_simd(rn);
    let vm = core.read_simd(rm);
    let out = if is_f64 {
        let a = u128_to_le_u64_pair(vn)[0];
        let b = u128_to_le_u64_pair(vm)[0];
        let res = if is_rsqrt {
            softfloat::frsqrts_f64(a, b, rmode, dn)
        } else {
            softfloat::frecps_f64(a, b, rmode, dn)
        };
        u128::from(res)
    } else {
        let [a0, a1, a2, a3, ..] = vn.to_le_bytes();
        let [b0, b1, b2, b3, ..] = vm.to_le_bytes();
        let a = u32::from_le_bytes([a0, a1, a2, a3]);
        let b = u32::from_le_bytes([b0, b1, b2, b3]);
        let res = if is_rsqrt {
            softfloat::frsqrts_f32(a, b, rmode, dn)
        } else {
            softfloat::frecps_f32(a, b, rmode, dn)
        };
        u128::from(res)
    };
    core.write_simd(rd, out);
}

fn execute_tbl(core: &mut InterpA64, is_q: bool, is_tbx: bool, regs: u8, rd: u8, rn: u8, rm: u8) {
    let out_len = if is_q { 16usize } else { 8usize };
    let table_len = usize::from(regs).wrapping_mul(16);
    let mut table = [0u8; 64];
    for r in 0..usize::from(regs) {
        let reg_idx = rn.wrapping_add(u8::try_from(r).unwrap_or(0)) & 31;
        let bytes = core.read_simd(reg_idx).to_le_bytes();
        let base = r.wrapping_mul(16);
        for (i, &b) in bytes.iter().enumerate() {
            if let Some(slot) = table.get_mut(base.wrapping_add(i)) {
                *slot = b;
            }
        }
    }
    let indices = core.read_simd(rm).to_le_bytes();
    let vd_bytes = core.read_simd(rd).to_le_bytes();
    let mut dst = [0u8; 16];
    for i in 0..out_len {
        let idx = usize::from(indices.get(i).copied().unwrap_or(0));
        if let Some(slot) = dst.get_mut(i) {
            *slot = if idx < table_len {
                table.get(idx).copied().unwrap_or(0)
            } else if is_tbx {
                vd_bytes.get(i).copied().unwrap_or(0)
            } else {
                0
            };
        }
    }
    core.write_simd(rd, u128::from_le_bytes(dst));
}

fn execute_permute(
    core: &mut InterpA64,
    is_q: bool,
    esize: ElemSize,
    op: PermuteOp,
    rd: u8,
    rn: u8,
    rm: u8,
) {
    let vn = core.read_simd(rn);
    let vm = core.read_simd(rm);
    let count = esize.lane_count(is_q);
    let half = count >> 1;
    let mut out = 0u128;
    for i in 0..count {
        let lane = match op {
            PermuteOp::Uzp1 => {
                if i < half {
                    read_lane_u64(vn, esize, i.wrapping_mul(2))
                } else {
                    read_lane_u64(vm, esize, i.wrapping_sub(half).wrapping_mul(2))
                }
            }
            PermuteOp::Uzp2 => {
                if i < half {
                    read_lane_u64(vn, esize, i.wrapping_mul(2).wrapping_add(1))
                } else {
                    read_lane_u64(
                        vm,
                        esize,
                        i.wrapping_sub(half).wrapping_mul(2).wrapping_add(1),
                    )
                }
            }
            PermuteOp::Zip1 => {
                let src = if (i & 1) == 0 { vn } else { vm };
                read_lane_u64(src, esize, i / 2)
            }
            PermuteOp::Zip2 => {
                let src = if (i & 1) == 0 { vn } else { vm };
                read_lane_u64(src, esize, half.wrapping_add(i / 2))
            }
            PermuteOp::Trn1 => {
                let src = if (i & 1) == 0 { vn } else { vm };
                read_lane_u64(src, esize, i & !1)
            }
            PermuteOp::Trn2 => {
                let src = if (i & 1) == 0 { vn } else { vm };
                read_lane_u64(src, esize, (i & !1).wrapping_add(1))
            }
        };
        out = write_lane_u64(out, esize, i, lane);
    }
    core.write_simd(rd, out);
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::decode::decode_a64;

    const PC0: GuestVAddr = GuestVAddr::new(0x0000_0008_0000_5000);

    fn run_one(core: &mut InterpA64, opcode: u32) {
        let decoded = decode_a64(opcode);
        assert!(
            matches!(decoded, DecodeOutcome::Decoded(DecodedInst::Neon(_))),
            "expected Neon decode for {opcode:#010x}, got {decoded:?}"
        );
        if let DecodeOutcome::Decoded(DecodedInst::Neon(inst)) = decoded {
            let step = execute(core, PC0, inst);
            assert_eq!(
                step,
                ExecStep::NextPc(GuestVAddr::new(PC0.get().wrapping_add(4)))
            );
        }
    }

    const fn enc_copy(q: u32, op_bit: u32, imm5: u32, imm4: u32, rn: u32, rd: u32) -> u32 {
        0x0E00_0400 | (q << 30) | (op_bit << 29) | (imm5 << 16) | (imm4 << 11) | (rn << 5) | rd
    }

    const fn enc_mod_imm(q: u32, op_bit: u32, cmode: u32, imm8: u32, rd: u32) -> u32 {
        let abc = (imm8 >> 5) & 0x7;
        let defgh = imm8 & 0x1F;
        0x0F00_0400 | (q << 30) | (op_bit << 29) | (abc << 16) | (cmode << 12) | (defgh << 5) | rd
    }

    const fn enc_three_same(
        q: u32,
        u: u32,
        size: u32,
        rm: u32,
        opcode: u32,
        rn: u32,
        rd: u32,
    ) -> u32 {
        0x0E20_0400
            | (q << 30)
            | (u << 29)
            | (size << 22)
            | (rm << 16)
            | (opcode << 11)
            | (rn << 5)
            | rd
    }

    const fn enc_two_reg(q: u32, u: u32, size: u32, opcode: u32, rn: u32, rd: u32) -> u32 {
        0x0E20_0800 | (q << 30) | (u << 29) | (size << 22) | (opcode << 12) | (rn << 5) | rd
    }

    const fn enc_shift_imm(
        q: u32,
        u: u32,
        imm_hi: u32,
        imm_lo: u32,
        opcode: u32,
        rn: u32,
        rd: u32,
    ) -> u32 {
        0x0F00_0400
            | (q << 30)
            | (u << 29)
            | (imm_hi << 19)
            | (imm_lo << 16)
            | (opcode << 11)
            | (rn << 5)
            | rd
    }

    #[test]
    fn neon_copy_dup_ins_umov_smov_and_mod_imm() {
        let mut core = InterpA64::new();

        // DUP general (4S) & DUP element (2D from D[1])
        core.ctx_mut().x[1] = 0x1234_5678;
        run_one(&mut core, enc_copy(1, 0, 0b00100, 0b0001, 1, 0)); // DUP V0.4S, W1
        assert_eq!(core.ctx().v[0], 0x1234_5678_1234_5678_1234_5678_1234_5678);

        core.ctx_mut().v[1] = u128_from_le_u64_pair([0x1111_2222, 0xAABB_CCDD_EEFF_0011]);
        run_one(&mut core, enc_copy(1, 0, 0b11000, 0b0000, 1, 2)); // DUP V2.2D, V1.D[1]
        assert_eq!(
            core.ctx().v[2],
            u128_from_le_u64_pair([0xAABB_CCDD_EEFF_0011, 0xAABB_CCDD_EEFF_0011])
        );

        // INS general (H[2]) & INS element (S[1] <- S[3])
        core.ctx_mut().v[3] = 0;
        core.ctx_mut().x[2] = 0xCAFE;
        run_one(&mut core, enc_copy(1, 0, 0b01010, 0b0011, 2, 3)); // INS V3.H[2], W2
        assert_eq!(core.ctx().v[3], 0x0000_CAFE_0000_0000);
        core.ctx_mut().v[4] = 0xDEAD_BEEF_0000_0000_0000_0000_1111_2222;
        run_one(&mut core, enc_copy(1, 1, 0b01100, 0b1100, 4, 3)); // INS V3.S[1], V4.S[3]
        assert_eq!(core.ctx().v[3], 0xDEAD_BEEF_0000_0000);

        // UMOV (B[1], D[1]) & SMOV (W from B[0]=-1, X from H[1]=-2)
        core.ctx_mut().v[5] = u128_from_le_u64_pair([0x0000_FFFE_0080_00FF, 0x1122_3344_5566_7788]);
        run_one(&mut core, enc_copy(0, 0, 0b00011, 0b0111, 5, 3)); // UMOV W3, V5.B[1] -> 0x00
        assert_eq!(core.ctx().x[3], 0x00);
        run_one(&mut core, enc_copy(1, 0, 0b11000, 0b0111, 5, 4)); // UMOV X4, V5.D[1]
        assert_eq!(core.ctx().x[4], 0x1122_3344_5566_7788);
        run_one(&mut core, enc_copy(0, 0, 0b00001, 0b0101, 5, 5)); // SMOV W5, V5.B[0] -> 0xFFFF_FFFF
        assert_eq!(core.ctx().x[5], 0xFFFF_FFFF);
        run_one(&mut core, enc_copy(1, 0, 0b01010, 0b0101, 5, 6)); // SMOV X6, V5.H[2] -> -2
        assert_eq!(core.ctx().x[6], (-2i64).cast_unsigned());

        // Modified immediate: MOVI 8B/16B/2D, MVNI 4S, ORR/BIC 4S, FMOV 4S/2D
        run_one(&mut core, enc_mod_imm(1, 0, 14, 0x5A, 6)); // MOVI V6.16B, #0x5A
        assert_eq!(core.ctx().v[6], u128::from_le_bytes([0x5A; 16]));
        run_one(&mut core, enc_mod_imm(1, 1, 14, 0b1010_0101, 7)); // MOVI V7.2D
        assert_eq!(
            core.ctx().v[7],
            u128_from_le_u64_pair([0xFF00_FF00_00FF_00FF, 0xFF00_FF00_00FF_00FF])
        );
        run_one(&mut core, enc_mod_imm(0, 1, 0, 0x0F, 8)); // MVNI V8.2S, #0x0F
        assert_eq!(core.ctx().v[8], 0xFFFF_FFF0_FFFF_FFF0);
        run_one(&mut core, enc_mod_imm(0, 0, 1, 0x05, 8)); // ORR V8.2S, #0x05
        assert_eq!(core.ctx().v[8], 0xFFFF_FFF5_FFFF_FFF5);
        run_one(&mut core, enc_mod_imm(0, 1, 1, 0x04, 8)); // BIC V8.2S, #0x04
        assert_eq!(core.ctx().v[8], 0xFFFF_FFF1_FFFF_FFF1);
        run_one(&mut core, enc_mod_imm(1, 0, 12, 0xAB, 9)); // MOVI V9.4S, #0xAB, MSL #8
        assert_eq!(core.ctx().v[9], 0x0000_ABFF_0000_ABFF_0000_ABFF_0000_ABFF);
        run_one(&mut core, enc_mod_imm(1, 1, 15, 0x70, 10)); // FMOV V10.2D, #1.0
        assert_eq!(
            core.ctx().v[10],
            u128_from_le_u64_pair([1.0f64.to_bits(), 1.0f64.to_bits()])
        );
        run_one(&mut core, enc_mod_imm(0, 0, 15, 0x70, 11)); // FMOV V11.2S, #1.0
        assert_eq!(
            core.ctx().v[11],
            u128::from((u64::from(1.0f32.to_bits()) << 32) | u64::from(1.0f32.to_bits()))
        );
    }

    #[test]
    fn neon_bitwise_int_two_reg_addv_and_shifts() {
        let mut core = InterpA64::new();
        core.ctx_mut().v[1] = 0x00FF_00FF_0F0F_0F0F_AAAA_AAAA_5555_5555;
        core.ctx_mut().v[2] = 0x0F0F_0F0F_00FF_00FF_FFFF_0000_0000_FFFF;

        // AND, BIC, ORR, ORN, EOR, BSL, BIT, BIF
        run_one(&mut core, enc_three_same(1, 0, 0, 2, 3, 1, 0)); // AND
        assert_eq!(core.ctx().v[0], core.ctx().v[1] & core.ctx().v[2]);
        run_one(&mut core, enc_three_same(1, 0, 1, 2, 3, 1, 0)); // BIC
        assert_eq!(core.ctx().v[0], core.ctx().v[1] & !core.ctx().v[2]);
        run_one(&mut core, enc_three_same(1, 0, 2, 2, 3, 1, 0)); // ORR
        assert_eq!(core.ctx().v[0], core.ctx().v[1] | core.ctx().v[2]);
        run_one(&mut core, enc_three_same(1, 0, 3, 2, 3, 1, 0)); // ORN
        assert_eq!(core.ctx().v[0], core.ctx().v[1] | !core.ctx().v[2]);
        run_one(&mut core, enc_three_same(1, 1, 0, 2, 3, 1, 0)); // EOR
        assert_eq!(core.ctx().v[0], core.ctx().v[1] ^ core.ctx().v[2]);
        core.ctx_mut().v[0] = 0xFFFF_FFFF_0000_0000_FFFF_FFFF_0000_0000;
        let orig_d = core.ctx().v[0];
        run_one(&mut core, enc_three_same(1, 1, 1, 2, 3, 1, 0)); // BSL
        assert_eq!(
            core.ctx().v[0],
            (orig_d & core.ctx().v[1]) | (!orig_d & core.ctx().v[2])
        );
        core.ctx_mut().v[0] = orig_d;
        run_one(&mut core, enc_three_same(1, 1, 2, 2, 3, 1, 0)); // BIT
        assert_eq!(
            core.ctx().v[0],
            (core.ctx().v[2] & core.ctx().v[1]) | (!core.ctx().v[2] & orig_d)
        );
        core.ctx_mut().v[0] = orig_d;
        run_one(&mut core, enc_three_same(1, 1, 3, 2, 3, 1, 0)); // BIF
        assert_eq!(
            core.ctx().v[0],
            (!core.ctx().v[2] & core.ctx().v[1]) | (core.ctx().v[2] & orig_d)
        );

        // ADD / SUB / CMEQ / CMGT / CMGE (4S)
        core.ctx_mut().v[1] = u128_from_le_u64_pair([0xFFFF_FFFE_0000_0005, 0x0000_0001_0000_0002]);
        core.ctx_mut().v[2] = u128_from_le_u64_pair([0xFFFF_FFFD_0000_0005, 0x0000_0003_0000_0001]);
        run_one(&mut core, enc_three_same(1, 0, 2, 2, 16, 1, 3)); // ADD 4S
        assert_eq!(
            core.ctx().v[3],
            u128_from_le_u64_pair([0xFFFF_FFFB_0000_000A, 0x0000_0004_0000_0003])
        );
        run_one(&mut core, enc_three_same(1, 1, 2, 2, 16, 1, 3)); // SUB 4S
        assert_eq!(
            core.ctx().v[3],
            u128_from_le_u64_pair([0x0000_0001_0000_0000, 0xFFFF_FFFE_0000_0001])
        );
        run_one(&mut core, enc_three_same(1, 1, 2, 2, 17, 1, 3)); // CMEQ 4S
        assert_eq!(
            core.ctx().v[3],
            u128_from_le_u64_pair([0x0000_0000_FFFF_FFFF, 0x0000_0000_0000_0000])
        );
        run_one(&mut core, enc_three_same(1, 0, 2, 2, 6, 1, 3)); // CMGT 4S (-2 > -3, 5>5 F, 2>1 T, 1>3 F)
        assert_eq!(
            core.ctx().v[3],
            u128_from_le_u64_pair([0xFFFF_FFFF_0000_0000, 0x0000_0000_FFFF_FFFF])
        );
        run_one(&mut core, enc_three_same(1, 0, 2, 2, 7, 1, 3)); // CMGE 4S
        assert_eq!(
            core.ctx().v[3],
            u128_from_le_u64_pair([0xFFFF_FFFF_FFFF_FFFF, 0x0000_0000_FFFF_FFFF])
        );

        // NOT, CNT, NEG, ADDV, SHL, USHR, SSHR
        core.ctx_mut().v[4] = u128::from(0x0000_0000_0001_030F_u64);
        run_one(&mut core, enc_two_reg(0, 1, 0, 5, 4, 5)); // NOT 8B
        assert_eq!(core.ctx().v[5], u128::from(!0x0000_0000_0001_030F_u64));
        run_one(&mut core, enc_two_reg(0, 0, 0, 5, 4, 5)); // CNT 8B -> [4, 2, 1, 0, ...]
        assert_eq!(core.ctx().v[5], 0x0001_0204);
        run_one(&mut core, enc_two_reg(0, 1, 0, 11, 4, 5)); // NEG 8B
        assert_eq!(core.ctx().v[5], 0x0000_0000_00FF_FDF1);
        run_one(&mut core, 0x0E31_B885); // ADDV B5, V4.8B -> 0x0F+0x03+0x01 = 0x13
        assert_eq!(core.ctx().v[5], 0x13);

        core.ctx_mut().v[6] = u128_from_le_u64_pair([0x8000_0004_0000_0001, 0]);
        run_one(&mut core, enc_shift_imm(0, 0, 0b0100, 2, 10, 6, 7)); // SHL V7.2S, V6.2S, #2
        assert_eq!(core.ctx().v[7], 0x0000_0010_0000_0004);
        run_one(&mut core, enc_shift_imm(0, 1, 0b0111, 6, 0, 6, 7)); // USHR V7.2S, V6.2S, #2
        assert_eq!(core.ctx().v[7], 0x2000_0001_0000_0000);
        run_one(&mut core, enc_shift_imm(0, 0, 0b0111, 6, 0, 6, 7)); // SSHR V7.2S, V6.2S, #2
        assert_eq!(core.ctx().v[7], 0xE000_0001_0000_0000);
        // Full-width right shift (32-bit shift by 32): USHR -> 0, SSHR -> sign fill
        run_one(&mut core, enc_shift_imm(0, 1, 0b0100, 0, 0, 6, 7)); // USHR #32
        assert_eq!(core.ctx().v[7], 0);
        run_one(&mut core, enc_shift_imm(0, 0, 0b0100, 0, 0, 6, 7)); // SSHR #32
        assert_eq!(core.ctx().v[7], 0xFFFF_FFFF_0000_0000);
    }

    #[test]
    fn neon_ext_tbl_permute_rev_and_vec_fp() {
        let mut core = InterpA64::new();

        // EXT 8B by 2
        core.ctx_mut().v[1] = 0x0706_0504_0302_0100;
        core.ctx_mut().v[2] = 0x1716_1514_1312_1110;
        run_one(&mut core, 0x2E02_1020); // EXT V0.8B, V1.8B, V2.8B, #2
        assert_eq!(core.ctx().v[0], 0x1110_0706_0504_0302);

        // TBL 2 regs (V1, V2) with in-range and out-of-range (32 -> 0) indices
        core.ctx_mut().v[1] = u128::from_le_bytes([
            10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25,
        ]);
        core.ctx_mut().v[2] = u128::from_le_bytes([
            30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 45,
        ]);
        core.ctx_mut().v[3] =
            u128::from_le_bytes([0, 16, 31, 32, 1, 17, 255, 15, 0, 0, 0, 0, 0, 0, 0, 0]);
        run_one(&mut core, 0x0E03_2020); // TBL V0.8B, {V1.16B, V2.16B}, V3.8B
        assert_eq!(
            core.ctx().v[0].to_le_bytes(),
            [10, 30, 45, 0, 11, 31, 0, 25, 0, 0, 0, 0, 0, 0, 0, 0]
        );

        // UZP1/UZP2/ZIP1/ZIP2/TRN1/TRN2 on 4H (size=1, Q=0)
        core.ctx_mut().v[1] = 0x0003_0002_0001_0000;
        core.ctx_mut().v[2] = 0x0013_0012_0011_0010;
        run_one(&mut core, 0x0E42_1820); // UZP1 V0.4H, V1.4H, V2.4H
        assert_eq!(core.ctx().v[0], 0x0012_0010_0002_0000);
        run_one(&mut core, 0x0E42_5820); // UZP2 V0.4H, V1.4H, V2.4H
        assert_eq!(core.ctx().v[0], 0x0013_0011_0003_0001);
        run_one(&mut core, 0x0E42_3820); // ZIP1 V0.4H, V1.4H, V2.4H
        assert_eq!(core.ctx().v[0], 0x0011_0001_0010_0000);
        run_one(&mut core, 0x0E42_7820); // ZIP2 V0.4H, V1.4H, V2.4H
        assert_eq!(core.ctx().v[0], 0x0013_0003_0012_0002);
        run_one(&mut core, 0x0E42_2820); // TRN1 V0.4H, V1.4H, V2.4H
        assert_eq!(core.ctx().v[0], 0x0012_0002_0010_0000);
        run_one(&mut core, 0x0E42_6820); // TRN2 V0.4H, V1.4H, V2.4H
        assert_eq!(core.ctx().v[0], 0x0013_0003_0011_0001);

        // REV64 / REV32 / REV16 on 8B
        core.ctx_mut().v[1] = 0x0706_0504_0302_0100;
        run_one(&mut core, enc_two_reg(0, 0, 0, 0, 1, 0)); // REV64 8B
        assert_eq!(core.ctx().v[0], 0x0001_0203_0405_0607);
        run_one(&mut core, enc_two_reg(0, 1, 0, 0, 1, 0)); // REV32 8B
        assert_eq!(core.ctx().v[0], 0x0405_0607_0001_0203);
        run_one(&mut core, enc_two_reg(0, 0, 0, 1, 1, 0)); // REV16 8B
        assert_eq!(core.ctx().v[0], 0x0607_0405_0203_0001);

        // Vector FP (2S and 2D): FADD, FSUB, FMUL, FDIV, FMLA, FMLS, FABS, FNEG, FCMEQ, FCMGE, FCMGT
        let f2s =
            |a: f32, b: f32| u128::from((u64::from(b.to_bits()) << 32) | u64::from(a.to_bits()));
        core.ctx_mut().v[1] = f2s(6.0, -4.0);
        core.ctx_mut().v[2] = f2s(2.0, 2.0);
        run_one(&mut core, enc_three_same(0, 0, 0, 2, 26, 1, 0)); // FADD 2S
        assert_eq!(core.ctx().v[0], f2s(8.0, -2.0));
        run_one(&mut core, enc_three_same(0, 0, 2, 2, 26, 1, 0)); // FSUB 2S
        assert_eq!(core.ctx().v[0], f2s(4.0, -6.0));
        run_one(&mut core, enc_three_same(0, 1, 0, 2, 27, 1, 0)); // FMUL 2S
        assert_eq!(core.ctx().v[0], f2s(12.0, -8.0));
        run_one(&mut core, enc_three_same(0, 1, 0, 2, 31, 1, 0)); // FDIV 2S
        assert_eq!(core.ctx().v[0], f2s(3.0, -2.0));
        core.ctx_mut().v[0] = f2s(10.0, 10.0);
        run_one(&mut core, enc_three_same(0, 0, 0, 2, 25, 1, 0)); // FMLA 2S -> 22, 2
        assert_eq!(core.ctx().v[0], f2s(22.0, 2.0));
        run_one(&mut core, enc_three_same(0, 0, 2, 2, 25, 1, 0)); // FMLS 2S -> 10, 10
        assert_eq!(core.ctx().v[0], f2s(10.0, 10.0));
        run_one(&mut core, enc_two_reg(0, 0, 2, 15, 1, 0)); // FABS 2S
        assert_eq!(core.ctx().v[0], f2s(6.0, 4.0));
        run_one(&mut core, enc_two_reg(0, 1, 2, 15, 1, 0)); // FNEG 2S
        assert_eq!(core.ctx().v[0], f2s(-6.0, 4.0));
        run_one(&mut core, enc_three_same(0, 0, 0, 2, 28, 1, 0)); // FCMEQ 2S
        assert_eq!(core.ctx().v[0], 0);
        run_one(&mut core, enc_three_same(0, 1, 0, 2, 28, 1, 0)); // FCMGE 2S (6>=2 T, -4>=2 F)
        assert_eq!(core.ctx().v[0], 0xFFFF_FFFF);
        run_one(&mut core, enc_three_same(0, 1, 2, 2, 28, 1, 0)); // FCMGT 2S
        assert_eq!(core.ctx().v[0], 0xFFFF_FFFF);

        // 2D vector FP
        core.ctx_mut().v[1] = u128_from_le_u64_pair([6.0f64.to_bits(), (-4.0f64).to_bits()]);
        core.ctx_mut().v[2] = u128_from_le_u64_pair([6.0f64.to_bits(), 2.0f64.to_bits()]);
        run_one(&mut core, enc_three_same(1, 0, 1, 2, 26, 1, 0)); // FADD 2D
        assert_eq!(
            core.ctx().v[0],
            u128_from_le_u64_pair([12.0f64.to_bits(), (-2.0f64).to_bits()])
        );
        run_one(&mut core, enc_three_same(1, 0, 1, 2, 28, 1, 0)); // FCMEQ 2D
        assert_eq!(core.ctx().v[0], u128_from_le_u64_pair([u64::MAX, 0]));
        run_one(&mut core, enc_two_reg(1, 0, 3, 15, 1, 0)); // FABS 2D
        assert_eq!(
            core.ctx().v[0],
            u128_from_le_u64_pair([6.0f64.to_bits(), 4.0f64.to_bits()])
        );
        run_one(&mut core, enc_two_reg(1, 1, 3, 15, 1, 0)); // FNEG 2D
        assert_eq!(
            core.ctx().v[0],
            u128_from_le_u64_pair([(-6.0f64).to_bits(), 4.0f64.to_bits()])
        );
    }

    #[test]
    fn neon_decode_copy_and_mod_imm_boundaries() {
        let mut core = InterpA64::new();

        // decode_copy: DupElem, DupGen, Smov, Umov valid & undefined boundaries
        assert!(matches!(
            decode_a64(enc_copy(0, 0, 0b00100, 0b0000, 1, 0)),
            DecodeOutcome::Decoded(_)
        ));
        assert!(matches!(
            decode_a64(enc_copy(1, 0, 0b01000, 0b0001, 1, 0)),
            DecodeOutcome::Decoded(_)
        ));
        assert!(matches!(
            decode_a64(enc_copy(0, 0, 0b00100, 0b0001, 1, 0)),
            DecodeOutcome::Decoded(_)
        ));
        assert_eq!(
            decode_a64(enc_copy(0, 0, 0b01000, 0b0001, 1, 0)),
            DecodeOutcome::Undefined
        );
        assert!(matches!(
            decode_a64(enc_copy(1, 0, 0b00100, 0b0101, 1, 0)),
            DecodeOutcome::Decoded(_)
        ));
        assert_eq!(
            decode_a64(enc_copy(1, 0, 0b01000, 0b0101, 1, 0)),
            DecodeOutcome::Undefined
        );
        assert!(matches!(
            decode_a64(enc_copy(0, 0, 0b00010, 0b0101, 1, 0)),
            DecodeOutcome::Decoded(_)
        ));
        assert_eq!(
            decode_a64(enc_copy(0, 0, 0b00100, 0b0101, 1, 0)),
            DecodeOutcome::Undefined
        );
        assert!(matches!(
            decode_a64(enc_copy(1, 0, 0b01000, 0b0111, 1, 0)),
            DecodeOutcome::Decoded(_)
        ));
        assert_eq!(
            decode_a64(enc_copy(1, 0, 0b00100, 0b0111, 1, 0)),
            DecodeOutcome::Undefined
        );
        assert!(matches!(
            decode_a64(enc_copy(0, 0, 0b00100, 0b0111, 1, 0)),
            DecodeOutcome::Decoded(_)
        ));
        assert!(matches!(
            decode_a64(enc_copy(0, 0, 0b00010, 0b0111, 1, 0)),
            DecodeOutcome::Decoded(_)
        ));
        assert_eq!(
            decode_a64(enc_copy(0, 0, 0b01000, 0b0111, 1, 0)),
            DecodeOutcome::Undefined
        );

        // expand_mod_imm64: all cmode shift arms (0..=6) + ORR with overlapping bits
        for (cmode, want) in [
            (0u32, 0x0000_00AB_0000_00ABu64),
            (2, 0x0000_AB00_0000_AB00),
            (4, 0x00AB_0000_00AB_0000),
            (6, 0xAB00_0000_AB00_0000),
            (8, 0x00AB_00AB_00AB_00AB),
            (10, 0xAB00_AB00_AB00_AB00),
            (12, 0x0000_ABFF_0000_ABFF),
            (13, 0x00AB_FFFF_00AB_FFFF),
        ] {
            run_one(&mut core, enc_mod_imm(0, 0, cmode, 0xAB, 0));
            assert_eq!(core.ctx().v[0], u128::from(want));
        }
        core.ctx_mut().v[0] = 0x0000_00FF_0000_00FF;
        run_one(&mut core, enc_mod_imm(0, 0, 1, 0x0F, 0)); // ORR 2S #0x0F (overlapping bits)
        assert_eq!(core.ctx().v[0], 0x0000_00FF_0000_00FF);
    }

    #[test]
    fn neon_decode_shift_ext_tbl_permute_and_misc_boundaries() {
        let mut core = InterpA64::new();
        let enc_shift = |q: u32, u: u32, immh: u32, immb: u32, opc: u32, rn: u32, rd: u32| -> u32 {
            0x0F00_0400
                | (q << 30)
                | (u << 29)
                | (immh << 19)
                | (immb << 16)
                | (opc << 11)
                | (rn << 5)
                | rd
        };

        // decode_shift_imm: D (Q=1 valid, Q=0 undef), S (Q=0), H (immh=3,immb=3), B (immh=1,immb=3)
        assert_eq!(
            decode_a64(enc_shift(0, 0, 0b1001, 3, 0b01010, 1, 0)),
            DecodeOutcome::Undefined
        );
        core.ctx_mut().v[1] = u128_from_le_u64_pair([1, 2]);
        run_one(&mut core, enc_shift(1, 0, 0b1001, 3, 0b01010, 1, 0)); // SHL 2D #11
        assert_eq!(core.ctx().v[0], u128_from_le_u64_pair([1 << 11, 2 << 11]));
        core.ctx_mut().v[1] = 0x0000_0001_0000_0001_0000_0001_0000_0001;
        run_one(&mut core, enc_shift(0, 0, 0b0100, 3, 0b01010, 1, 0)); // SHL 2S #3 (Q=0 zeros hi)
        assert_eq!(core.ctx().v[0], 0x0000_0008_0000_0008);
        core.ctx_mut().v[1] = 0x0001_0001_0001_0001;
        run_one(&mut core, enc_shift(0, 0, 0b0011, 3, 0b01010, 1, 0)); // SHL 4H #11
        assert_eq!(core.ctx().v[0], 0x0800_0800_0800_0800);
        core.ctx_mut().v[1] = 0x0101_0101_0101_0101;
        run_one(&mut core, enc_shift(0, 0, 0b0001, 3, 0b01010, 1, 0)); // SHL 8B #3
        assert_eq!(core.ctx().v[0], 0x0808_0808_0808_0808);
        // SSHR #32 on 4S with 0 lane vs negative lane (kills s < 0 -> s <= 0)
        core.ctx_mut().v[1] = u128_from_le_u64_pair([0xFFFF_FFFF_0000_0000, 0x8000_0000_0000_0001]);
        run_one(&mut core, enc_shift(1, 0, 0b0100, 0, 0b00000, 1, 0));
        assert_eq!(
            core.ctx().v[0],
            u128_from_le_u64_pair([0xFFFF_FFFF_0000_0000, 0xFFFF_FFFF_0000_0000])
        );

        // decode_ext, decode_tbl, decode_permute, decode_two_reg, decode_across_lanes, decode_three_same
        assert!(matches!(
            decode_a64(0x6E02_4820), // EXT V0.16B, V1.16B, V2.16B, #9
            DecodeOutcome::Decoded(_)
        ));
        assert_eq!(decode_a64(0x2E02_4020), DecodeOutcome::Undefined); // EXT 8B #8
        assert!(matches!(
            decode_a64(0x0E02_1020),
            DecodeOutcome::Decoded(DecodedInst::Neon(NeonInst::Tbl { is_tbx: true, .. }))
        )); // TBX
        core.ctx_mut().v[1] = 0x11;
        core.ctx_mut().v[2] = 0x22;
        core.ctx_mut().v[3] = 0x0000_0000_0000_0010; // idx 16 (OOB for 1-reg, valid for 2-reg)
        run_one(&mut core, 0x0E03_0020); // TBL V0.8B, {V1.16B}, V3.8B
        assert_eq!(core.ctx().v[0] & 0xFF, 0);
        run_one(&mut core, 0x4E03_2020); // TBL V0.16B, {V1.16B, V2.16B}, V3.16B
        assert_eq!(core.ctx().v[0] & 0xFF, 0x22);
        assert_eq!((core.ctx().v[0] >> 64) & 0xFF, 0x11);
        assert!(matches!(decode_a64(0x4EC2_3820), DecodeOutcome::Decoded(_))); // ZIP1 2D
        assert_eq!(decode_a64(0x0EC2_3820), DecodeOutcome::Undefined); // ZIP1 size=3 Q=0
        assert!(matches!(
            decode_a64(enc_two_reg(1, 1, 3, 11, 1, 0)),
            DecodeOutcome::Decoded(_)
        )); // NEG 2D
        assert_eq!(
            decode_a64(enc_two_reg(0, 1, 3, 11, 1, 0)),
            DecodeOutcome::Undefined
        );
        assert_eq!(
            decode_a64(enc_two_reg(0, 0, 3, 15, 1, 0)),
            DecodeOutcome::Unsupported
        ); // FABS size=3 Q=0
        assert_eq!(
            decode_a64(enc_two_reg(0, 1, 3, 15, 1, 0)),
            DecodeOutcome::Unsupported
        ); // FNEG size=3 Q=0
        assert!(matches!(decode_a64(0x0E31_B820), DecodeOutcome::Decoded(_))); // ADDV 8B
        assert!(matches!(decode_a64(0x0E71_B820), DecodeOutcome::Decoded(_))); // ADDV 4H
        assert_eq!(decode_a64(0x0EB1_B820), DecodeOutcome::Undefined); // ADDV 2S invalid
        assert_eq!(decode_a64(0x4EF1_B820), DecodeOutcome::Undefined); // ADDV 2D invalid
        assert_eq!(decode_a64(0x2E31_B820), DecodeOutcome::Unsupported); // across-lanes U=1
        assert_eq!(decode_a64(0x0E30_0820), DecodeOutcome::Unsupported); // across-lanes bad opc
        assert!(matches!(
            decode_a64(enc_three_same(1, 0, 3, 2, 16, 1, 0)),
            DecodeOutcome::Decoded(_)
        )); // ADD 2D
        assert!(matches!(
            decode_a64(enc_three_same(0, 0, 2, 2, 16, 1, 0)),
            DecodeOutcome::Decoded(_)
        )); // ADD 2S
        assert_eq!(
            decode_a64(enc_three_same(0, 0, 3, 2, 16, 1, 0)),
            DecodeOutcome::Undefined
        );
    }

    #[test]
    fn neon_vec_fp_2d_and_rev_boundaries() {
        let mut core = InterpA64::new();

        // 2D FSUB, FMUL, FDIV, FMLA, FMLS
        core.ctx_mut().v[1] = u128_from_le_u64_pair([6.0f64.to_bits(), (-4.0f64).to_bits()]);
        core.ctx_mut().v[2] = u128_from_le_u64_pair([2.0f64.to_bits(), 2.0f64.to_bits()]);
        run_one(&mut core, enc_three_same(1, 0, 3, 2, 26, 1, 0)); // FSUB 2D
        assert_eq!(
            core.ctx().v[0],
            u128_from_le_u64_pair([4.0f64.to_bits(), (-6.0f64).to_bits()])
        );
        run_one(&mut core, enc_three_same(1, 1, 1, 2, 27, 1, 0)); // FMUL 2D
        assert_eq!(
            core.ctx().v[0],
            u128_from_le_u64_pair([12.0f64.to_bits(), (-8.0f64).to_bits()])
        );
        run_one(&mut core, enc_three_same(1, 1, 1, 2, 31, 1, 0)); // FDIV 2D
        assert_eq!(
            core.ctx().v[0],
            u128_from_le_u64_pair([3.0f64.to_bits(), (-2.0f64).to_bits()])
        );
        core.ctx_mut().v[0] = u128_from_le_u64_pair([10.0f64.to_bits(), 10.0f64.to_bits()]);
        run_one(&mut core, enc_three_same(1, 0, 1, 2, 25, 1, 0)); // FMLA 2D -> 22, 2
        assert_eq!(
            core.ctx().v[0],
            u128_from_le_u64_pair([22.0f64.to_bits(), 2.0f64.to_bits()])
        );
        run_one(&mut core, enc_three_same(1, 0, 3, 2, 25, 1, 0)); // FMLS 2D -> 10, 10
        assert_eq!(
            core.ctx().v[0],
            u128_from_le_u64_pair([10.0f64.to_bits(), 10.0f64.to_bits()])
        );

        // REV64 4H (esize.shift() == 1) and REV64 8B with non-zero upper 64 bits
        core.ctx_mut().v[1] = 0xFFFF_FFFF_FFFF_FFFF_0706_0504_0302_0100;
        run_one(&mut core, enc_two_reg(0, 0, 1, 0, 1, 0)); // REV64 4H
        assert_eq!(core.ctx().v[0], 0x0100_0302_0504_0706);
        run_one(&mut core, enc_two_reg(0, 0, 0, 0, 1, 0)); // REV64 8B (upper 64 must be 0)
        assert_eq!(core.ctx().v[0], 0x0001_0203_0405_0607);
    }

    #[test]
    fn neon_vec_fp_respects_fpcr_rmode_and_dn() {
        use viberden_types::cpu::Fpcr;

        let mut core = InterpA64::new();
        let pack_2s = |lo: u32, hi: u32| -> u128 { u128::from(lo) | (u128::from(hi) << 32) };

        // FADD 2S with FPCR.RMode = PlusInfinity: 1.0 + 2^-24 -> 0x3F80_0001; NaN payload preserved
        core.ctx_mut().fpcr = Fpcr::new(0x0040_0000);
        core.ctx_mut().v[1] = pack_2s(0x3F80_0000, 0x7FC1_2345);
        core.ctx_mut().v[2] = pack_2s(0x3380_0000, 0x3F80_0000);
        run_one(&mut core, enc_three_same(0, 0, 0, 2, 26, 1, 0)); // FADD 2S
        assert_eq!(core.ctx().v[0], pack_2s(0x3F80_0001, 0x7FC1_2345));

        // Same FADD 2S with DN=1 canonicalizes the NaN lane
        core.ctx_mut().fpcr = Fpcr::new(0x0040_0000 | Fpcr::DN_BIT);
        run_one(&mut core, enc_three_same(0, 0, 0, 2, 26, 1, 0));
        assert_eq!(core.ctx().v[0], pack_2s(0x3F80_0001, 0x7FC0_0000));

        // FMUL 2S with PlusInfinity: (1 + 2^-23)^2 -> 0x3F80_0003
        core.ctx_mut().v[1] = pack_2s(0x3F80_0001, 0xBF80_0001);
        core.ctx_mut().v[2] = pack_2s(0x3F80_0001, 0x3F80_0001);
        run_one(&mut core, enc_three_same(0, 1, 0, 2, 27, 1, 0)); // FMUL 2S
        assert_eq!(core.ctx().v[0], pack_2s(0x3F80_0003, 0xBF80_0002));

        // FMLA 2S with MinusInfinity: exact cancellation 1.0 + (-1.0 * 1.0) -> -0.0
        core.ctx_mut().fpcr = Fpcr::new(0x0080_0000); // MinusInfinity
        core.ctx_mut().v[0] = pack_2s(1.0f32.to_bits(), 1.0f32.to_bits());
        core.ctx_mut().v[1] = pack_2s((-1.0f32).to_bits(), 0x3980_0000);
        core.ctx_mut().v[2] = pack_2s(1.0f32.to_bits(), 0x3980_0000);
        run_one(&mut core, enc_three_same(0, 0, 0, 2, 25, 1, 0)); // FMLA 2S
        assert_eq!(core.ctx().v[0], pack_2s(0x8000_0000, 0x3F80_0000));

        // FMLA 2D with PlusInfinity: 1.0 + (2^-27 * 2^-27) -> 1.0 + 1 ULP
        core.ctx_mut().fpcr = Fpcr::new(0x0040_0000);
        let tiny_d = f64::from_bits(0x3E40_0000_0000_0000).to_bits(); // 2^-27
        core.ctx_mut().v[0] = u128_from_le_u64_pair([1.0f64.to_bits(), 0x7FF9_1234_5678_9ABC]);
        core.ctx_mut().v[1] = u128_from_le_u64_pair([tiny_d, 1.0f64.to_bits()]);
        core.ctx_mut().v[2] = u128_from_le_u64_pair([tiny_d, 1.0f64.to_bits()]);
        run_one(&mut core, enc_three_same(1, 0, 1, 2, 25, 1, 0)); // FMLA 2D
        assert_eq!(
            core.ctx().v[0],
            u128_from_le_u64_pair([1.0f64.to_bits().wrapping_add(1), 0x7FF9_1234_5678_9ABC])
        );
    }

    #[test]
    fn neon_fmla_qnan_addend_with_inf_zero_product() {
        use viberden_types::cpu::Fpcr;

        let mut core = InterpA64::new();
        let pack_4s = |a: u32, b: u32, c: u32, d: u32| -> u128 {
            u128::from(a) | (u128::from(b) << 32) | (u128::from(c) << 64) | (u128::from(d) << 96)
        };

        // FMLA 4S: lane0 = inf*0+qNaN, lane1 = 0*inf+qNaN, lane2 = inf*0+sNaN, lane3 = 1*0+qNaN
        let qnan_s = 0x7FC1_2345u32;
        let snan_s = 0x7F80_0123u32;
        let inf_s = f32::INFINITY.to_bits();
        let zero_s = 0u32;
        let one_s = 1.0f32.to_bits();
        let inst_single = enc_three_same(1, 0, 0, 2, 25, 1, 0);

        core.ctx_mut().fpcr = Fpcr::new(0);
        core.ctx_mut().v[0] = pack_4s(qnan_s, qnan_s, snan_s, qnan_s);
        core.ctx_mut().v[1] = pack_4s(inf_s, zero_s, inf_s, one_s);
        core.ctx_mut().v[2] = pack_4s(zero_s, inf_s, zero_s, zero_s);
        run_one(&mut core, inst_single);
        assert_eq!(
            core.ctx().v[0],
            pack_4s(
                softfloat::DEFAULT_NAN_F32,
                softfloat::DEFAULT_NAN_F32,
                snan_s | 0x0040_0000,
                qnan_s,
            )
        );

        core.ctx_mut().fpcr = Fpcr::new(Fpcr::DN_BIT);
        core.ctx_mut().v[0] = pack_4s(qnan_s, qnan_s, snan_s, qnan_s);
        run_one(&mut core, inst_single);
        assert_eq!(
            core.ctx().v[0],
            pack_4s(
                softfloat::DEFAULT_NAN_F32,
                softfloat::DEFAULT_NAN_F32,
                softfloat::DEFAULT_NAN_F32,
                softfloat::DEFAULT_NAN_F32,
            )
        );

        // FMLA 2D: inf*0+qNaN & 0*inf+qNaN, then inf*0+sNaN & 1*0+qNaN
        let qnan_d = 0x7FF9_1234_5678_9ABCu64;
        let snan_d = 0x7FF0_0000_0000_0777u64;
        let inf_d = f64::INFINITY.to_bits();
        let zero_d = 0u64;
        let one_d = 1.0f64.to_bits();
        let inst_double = enc_three_same(1, 0, 1, 2, 25, 1, 0);

        for fpcr_bits in [0u32, Fpcr::DN_BIT] {
            core.ctx_mut().fpcr = Fpcr::new(fpcr_bits);
            core.ctx_mut().v[0] = u128_from_le_u64_pair([qnan_d, qnan_d]);
            core.ctx_mut().v[1] = u128_from_le_u64_pair([inf_d, zero_d]);
            core.ctx_mut().v[2] = u128_from_le_u64_pair([zero_d, inf_d]);
            run_one(&mut core, inst_double);
            assert_eq!(
                core.ctx().v[0],
                u128_from_le_u64_pair([softfloat::DEFAULT_NAN_F64, softfloat::DEFAULT_NAN_F64])
            );
        }

        core.ctx_mut().fpcr = Fpcr::new(0);
        core.ctx_mut().v[0] = u128_from_le_u64_pair([snan_d, qnan_d]);
        core.ctx_mut().v[1] = u128_from_le_u64_pair([inf_d, one_d]);
        core.ctx_mut().v[2] = u128_from_le_u64_pair([zero_d, zero_d]);
        run_one(&mut core, inst_double);
        assert_eq!(
            core.ctx().v[0],
            u128_from_le_u64_pair([snan_d | 0x0008_0000_0000_0000, qnan_d])
        );
    }

    #[test]
    fn neon_three_same_compare_minmax_pairwise_mul_and_umaxp_6ebea7de() {
        let mut core = InterpA64::new();
        let pack_4s = |a: u32, b: u32, c: u32, d: u32| -> u128 {
            u128::from(a) | (u128::from(b) << 32) | (u128::from(c) << 64) | (u128::from(d) << 96)
        };

        // Exact nxdiag verify-base stop opcode: 0x6ebea7de = UMAXP V30.4S, V30.4S, V30.4S.
        assert_eq!(
            decode_a64(0x6EBE_A7DE),
            DecodeOutcome::Decoded(DecodedInst::Neon(NeonInst::Pairwise {
                is_q: true,
                esize: ElemSize::S,
                op: PairwiseOp::Umaxp,
                rd: 30,
                rn: 30,
                rm: 30,
            }))
        );
        core.ctx_mut().v[30] = pack_4s(10, 0xFFFF_FFF0, 7, 42);
        run_one(&mut core, 0x6EBE_A7DE);
        assert_eq!(core.ctx().v[30], pack_4s(0xFFFF_FFF0, 42, 0xFFFF_FFF0, 42));

        // SMAXP / SMINP / UMINP / ADDP on 4S and ADDP on 2D.
        core.ctx_mut().v[1] = pack_4s(
            (-5i32).cast_unsigned(),
            3,
            (-10i32).cast_unsigned(),
            (-2i32).cast_unsigned(),
        );
        core.ctx_mut().v[2] = pack_4s(1, 0x8000_0000, 100, 50);
        run_one(&mut core, enc_three_same(1, 0, 2, 2, 0b10100, 1, 0)); // SMAXP 4S
        assert_eq!(core.ctx().v[0], pack_4s(3, (-2i32).cast_unsigned(), 1, 100));
        run_one(&mut core, enc_three_same(1, 0, 2, 2, 0b10101, 1, 0)); // SMINP 4S
        assert_eq!(
            core.ctx().v[0],
            pack_4s(
                (-5i32).cast_unsigned(),
                (-10i32).cast_unsigned(),
                0x8000_0000,
                50
            )
        );
        run_one(&mut core, enc_three_same(1, 1, 2, 2, 0b10101, 1, 0)); // UMINP 4S
        assert_eq!(core.ctx().v[0], pack_4s(3, (-10i32).cast_unsigned(), 1, 50));
        run_one(&mut core, enc_three_same(1, 0, 2, 2, 0b10111, 1, 0)); // ADDP 4S
        assert_eq!(
            core.ctx().v[0],
            pack_4s(
                (-2i32).cast_unsigned(),
                (-12i32).cast_unsigned(),
                0x8000_0001,
                150
            )
        );
        core.ctx_mut().v[1] = u128_from_le_u64_pair([10, 20]);
        core.ctx_mut().v[2] = u128_from_le_u64_pair([30, 40]);
        run_one(&mut core, enc_three_same(1, 0, 3, 2, 0b10111, 1, 0)); // ADDP 2D
        assert_eq!(core.ctx().v[0], u128_from_le_u64_pair([30, 70]));

        // CMHI / CMHS / CMTST on 4S.
        core.ctx_mut().v[1] = pack_4s(5, 5, 0xFFFF_FFFF, 0x0F00);
        core.ctx_mut().v[2] = pack_4s(4, 5, 1, 0x00F0);
        run_one(&mut core, enc_three_same(1, 1, 2, 2, 0b00110, 1, 0)); // CMHI 4S
        assert_eq!(core.ctx().v[0], pack_4s(u32::MAX, 0, u32::MAX, u32::MAX));
        run_one(&mut core, enc_three_same(1, 1, 2, 2, 0b00111, 1, 0)); // CMHS 4S
        assert_eq!(
            core.ctx().v[0],
            pack_4s(u32::MAX, u32::MAX, u32::MAX, u32::MAX)
        );
        run_one(&mut core, enc_three_same(1, 0, 2, 2, 0b10001, 1, 0)); // CMTST 4S
        assert_eq!(core.ctx().v[0], pack_4s(u32::MAX, u32::MAX, u32::MAX, 0));

        // SMAX / UMAX / SMIN / UMIN on 4S.
        core.ctx_mut().v[1] = pack_4s((-3i32).cast_unsigned(), 10, 5, 0x8000_0000);
        core.ctx_mut().v[2] = pack_4s(2, (-1i32).cast_unsigned(), 5, 1);
        run_one(&mut core, enc_three_same(1, 0, 2, 2, 0b01100, 1, 0)); // SMAX 4S
        assert_eq!(core.ctx().v[0], pack_4s(2, 10, 5, 1));
        run_one(&mut core, enc_three_same(1, 1, 2, 2, 0b01100, 1, 0)); // UMAX 4S
        assert_eq!(
            core.ctx().v[0],
            pack_4s(
                (-3i32).cast_unsigned(),
                (-1i32).cast_unsigned(),
                5,
                0x8000_0000
            )
        );
        run_one(&mut core, enc_three_same(1, 0, 2, 2, 0b01101, 1, 0)); // SMIN 4S
        assert_eq!(
            core.ctx().v[0],
            pack_4s(
                (-3i32).cast_unsigned(),
                (-1i32).cast_unsigned(),
                5,
                0x8000_0000
            )
        );
        run_one(&mut core, enc_three_same(1, 1, 2, 2, 0b01101, 1, 0)); // UMIN 4S
        assert_eq!(core.ctx().v[0], pack_4s(2, 10, 5, 1));

        // MUL / MLA / MLS on 4S.
        core.ctx_mut().v[1] = pack_4s(3, 4, 5, 6);
        core.ctx_mut().v[2] = pack_4s(10, 20, 30, 40);
        run_one(&mut core, enc_three_same(1, 0, 2, 2, 0b10011, 1, 0)); // MUL 4S
        assert_eq!(core.ctx().v[0], pack_4s(30, 80, 150, 240));
        core.ctx_mut().v[0] = pack_4s(1, 2, 3, 4);
        run_one(&mut core, enc_three_same(1, 0, 2, 2, 0b10010, 1, 0)); // MLA 4S
        assert_eq!(core.ctx().v[0], pack_4s(31, 82, 153, 244));
        run_one(&mut core, enc_three_same(1, 1, 2, 2, 0b10010, 1, 0)); // MLS 4S
        assert_eq!(core.ctx().v[0], pack_4s(1, 2, 3, 4));

        // Undefined checks: size=3 on UMAXP/SMAX/MUL and size=3, Q=0 on ADDP/CMHI.
        assert_eq!(
            decode_a64(enc_three_same(1, 1, 3, 2, 0b10100, 1, 0)),
            DecodeOutcome::Undefined
        );
        assert_eq!(
            decode_a64(enc_three_same(1, 0, 3, 2, 0b01100, 1, 0)),
            DecodeOutcome::Undefined
        );
        assert_eq!(
            decode_a64(enc_three_same(1, 0, 3, 2, 0b10011, 1, 0)),
            DecodeOutcome::Undefined
        );
        assert_eq!(
            decode_a64(enc_three_same(0, 0, 3, 2, 0b10111, 1, 0)),
            DecodeOutcome::Undefined
        );
        assert_eq!(
            decode_a64(enc_three_same(0, 1, 3, 2, 0b00110, 1, 0)),
            DecodeOutcome::Undefined
        );
    }

    #[test]
    fn neon_two_reg_cls_clz_and_abs() {
        let mut core = InterpA64::new();
        // CLZ / CLS on 8B, 4H, 4S.
        core.ctx_mut().v[1] = u128::from_le_bytes([
            0x00, 0x0F, 0x80, 0xE0, 0xFF, 0x40, 0x01, 0x7F, 0, 0, 0, 0, 0, 0, 0, 0,
        ]);
        run_one(&mut core, enc_two_reg(0, 1, 0, 0b00100, 1, 0)); // CLZ 8B
        assert_eq!(
            core.ctx().v[0],
            u128::from_le_bytes([8, 4, 0, 0, 0, 1, 7, 1, 0, 0, 0, 0, 0, 0, 0, 0])
        );
        run_one(&mut core, enc_two_reg(0, 0, 0, 0b00100, 1, 0)); // CLS 8B
        assert_eq!(
            core.ctx().v[0],
            u128::from_le_bytes([7, 3, 0, 2, 7, 0, 6, 0, 0, 0, 0, 0, 0, 0, 0, 0])
        );

        // 4H: [0x00FF, 0xE000, 0x0000, 0xFFFF]
        core.ctx_mut().v[1] =
            u128::from(0x00FFu16) | (u128::from(0xE000u16) << 16) | (u128::from(0xFFFFu16) << 48);
        run_one(&mut core, enc_two_reg(0, 1, 1, 0b00100, 1, 0)); // CLZ 4H
        assert_eq!(
            core.ctx().v[0],
            u128::from(8u16) | (u128::from(16u16) << 32)
        );
        run_one(&mut core, enc_two_reg(0, 0, 1, 0b00100, 1, 0)); // CLS 4H
        assert_eq!(
            core.ctx().v[0],
            u128::from(7u16)
                | (u128::from(2u16) << 16)
                | (u128::from(15u16) << 32)
                | (u128::from(15u16) << 48)
        );

        // 2S: [0x0010_0000, 0xF000_0000]
        core.ctx_mut().v[1] = u128::from(0x0010_0000u32) | (u128::from(0xF000_0000u32) << 32);
        run_one(&mut core, enc_two_reg(0, 1, 2, 0b00100, 1, 0)); // CLZ 2S
        assert_eq!(core.ctx().v[0], u128::from(11u32));
        run_one(&mut core, enc_two_reg(0, 0, 2, 0b00100, 1, 0)); // CLS 2S
        assert_eq!(
            core.ctx().v[0],
            u128::from(10u32) | (u128::from(3u32) << 32)
        );

        // ABS 2D: [-5, i64::MIN] -> [5, i64::MIN] and positive preserved.
        core.ctx_mut().v[1] =
            u128_from_le_u64_pair([(-5i64).cast_unsigned(), i64::MIN.cast_unsigned()]);
        run_one(&mut core, enc_two_reg(1, 0, 3, 0b01011, 1, 0)); // ABS 2D
        assert_eq!(
            core.ctx().v[0],
            u128_from_le_u64_pair([5, i64::MIN.cast_unsigned()])
        );
        core.ctx_mut().v[1] = u128_from_le_u64_pair([42, 0]);
        run_one(&mut core, enc_two_reg(1, 0, 3, 0b01011, 1, 0)); // ABS 2D positive
        assert_eq!(core.ctx().v[0], u128_from_le_u64_pair([42, 0]));

        // Undefined: size=3 for CLS/CLZ, and size=3 Q=0 for ABS.
        assert_eq!(
            decode_a64(enc_two_reg(1, 0, 3, 0b00100, 1, 0)),
            DecodeOutcome::Undefined
        );
        assert_eq!(
            decode_a64(enc_two_reg(1, 1, 3, 0b00100, 1, 0)),
            DecodeOutcome::Undefined
        );
        assert_eq!(
            decode_a64(enc_two_reg(0, 0, 3, 0b01011, 1, 0)),
            DecodeOutcome::Undefined
        );
    }

    #[test]
    fn neon_three_same_sat_add_sub_and_qc() {
        let mut core = InterpA64::new();
        // Undefined: size=3, Q=0 for SQADD/UQSUB.
        assert_eq!(
            decode_a64(enc_three_same(0, 0, 3, 2, 0b00001, 1, 0)),
            DecodeOutcome::Undefined
        );
        assert_eq!(
            decode_a64(enc_three_same(0, 1, 3, 2, 0b00101, 1, 0)),
            DecodeOutcome::Undefined
        );

        // SQADD 8B: non-saturating keeps QC=0, saturating sets QC=1.
        core.ctx_mut().v[1] =
            u128::from_le_bytes([10, 0xF6, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]);
        core.ctx_mut().v[2] =
            u128::from_le_bytes([20, 5, 2, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]);
        run_one(&mut core, enc_three_same(0, 0, 0, 2, 0b00001, 1, 0)); // SQADD 8B
        assert_eq!(
            core.ctx().v[0],
            u128::from_le_bytes([30, 0xFB, 3, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0])
        );
        assert!(!core.ctx().fpsr.qc());

        // SQADD 8B saturating both +127 and -128.
        core.ctx_mut().v[1] =
            u128::from_le_bytes([100, 0x80, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]);
        core.ctx_mut().v[2] =
            u128::from_le_bytes([50, 0xFF, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]);
        run_one(&mut core, enc_three_same(0, 0, 0, 2, 0b00001, 1, 0));
        assert_eq!(
            core.ctx().v[0],
            u128::from_le_bytes([127, 0x80, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0])
        );
        assert!(core.ctx().fpsr.qc());

        // SQSUB 2D: [-i64::MAX, i64::MAX] - [10, -10] -> [i64::MIN, i64::MAX].
        core.ctx_mut().fpsr = Fpsr::new(0);
        core.ctx_mut().v[1] =
            u128_from_le_u64_pair([(-i64::MAX).cast_unsigned(), i64::MAX.cast_unsigned()]);
        core.ctx_mut().v[2] = u128_from_le_u64_pair([10, (-10i64).cast_unsigned()]);
        run_one(&mut core, enc_three_same(1, 0, 3, 2, 0b00101, 1, 0)); // SQSUB 2D
        assert_eq!(
            core.ctx().v[0],
            u128_from_le_u64_pair([i64::MIN.cast_unsigned(), i64::MAX.cast_unsigned()])
        );
        assert!(core.ctx().fpsr.qc());

        // UQADD 2D: [u64::MAX - 1, 10] + [5, 20] -> [u64::MAX, 30] and QC=1.
        core.ctx_mut().fpsr = Fpsr::new(0);
        core.ctx_mut().v[1] = u128_from_le_u64_pair([u64::MAX - 1, 10]);
        core.ctx_mut().v[2] = u128_from_le_u64_pair([5, 20]);
        run_one(&mut core, enc_three_same(1, 1, 3, 2, 0b00001, 1, 0)); // UQADD 2D
        assert_eq!(core.ctx().v[0], u128_from_le_u64_pair([u64::MAX, 30]));
        assert!(core.ctx().fpsr.qc());

        // UQADD 4H exact max_u (0xFF00 + 0x00FF == 0xFFFF) must NOT set QC.
        core.ctx_mut().fpsr = Fpsr::new(0);
        core.ctx_mut().v[1] = u128::from(0xFF00u16);
        core.ctx_mut().v[2] = u128::from(0x00FFu16);
        run_one(&mut core, enc_three_same(0, 1, 1, 2, 0b00001, 1, 0)); // UQADD 4H
        assert_eq!(core.ctx().v[0], u128::from(0xFFFFu16));
        assert!(!core.ctx().fpsr.qc());

        // UQSUB 4H exact zero (100 - 100 == 0) must NOT set QC.
        core.ctx_mut().fpsr = Fpsr::new(0);
        core.ctx_mut().v[1] = u128::from(100u16);
        core.ctx_mut().v[2] = u128::from(100u16);
        run_one(&mut core, enc_three_same(0, 1, 1, 2, 0b00101, 1, 0)); // UQSUB 4H
        assert_eq!(core.ctx().v[0], 0);
        assert!(!core.ctx().fpsr.qc());

        // UQSUB 4S: [10, 5, 0, 100] - [3, 9, 1, 100] -> [7, 0, 0, 0] and QC=1 (sticky when already set).
        core.ctx_mut().fpsr = Fpsr::new(Fpsr::QC_BIT);
        core.ctx_mut().v[1] =
            u128::from(10u32) | (u128::from(5u32) << 32) | (u128::from(100u32) << 96);
        core.ctx_mut().v[2] = u128::from(3u32)
            | (u128::from(9u32) << 32)
            | (u128::from(1u32) << 64)
            | (u128::from(100u32) << 96);
        run_one(&mut core, enc_three_same(1, 1, 2, 2, 0b00101, 1, 0)); // UQSUB 4S
        assert_eq!(core.ctx().v[0], u128::from(7u32));
        assert!(core.ctx().fpsr.qc());
    }

    #[test]
    fn neon_three_same_var_shifts_and_sqrshl_uqrshl() {
        let mut core = InterpA64::new();
        // Undefined: size=3, Q=0 for SSHL / SQRSHL.
        assert_eq!(
            decode_a64(enc_three_same(0, 0, 3, 2, 0b01000, 1, 0)),
            DecodeOutcome::Undefined
        );
        assert_eq!(
            decode_a64(enc_three_same(0, 0, 3, 2, 0b01011, 1, 0)),
            DecodeOutcome::Undefined
        );

        // SSHL 8B: shifts [+2, +8 (overshift->0), -1 (arith right), -8 (neg->-1), -8 (pos->0), 0, -8 (zero->0)]
        core.ctx_mut().v[1] = u128::from_le_bytes([
            0x03, 0x05, 0xFC, 0x80, 0x7F, 0x12, 0x00, 0, 0, 0, 0, 0, 0, 0, 0, 0,
        ]);
        core.ctx_mut().v[2] = u128::from_le_bytes([
            2,
            8,
            (-1i8).cast_unsigned(),
            (-8i8).cast_unsigned(),
            (-8i8).cast_unsigned(),
            0,
            (-8i8).cast_unsigned(),
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
        ]);
        run_one(&mut core, enc_three_same(0, 0, 0, 2, 0b01000, 1, 0)); // SSHL 8B
        assert_eq!(
            core.ctx().v[0],
            u128::from_le_bytes([
                0x0C, 0x00, 0xFE, 0xFF, 0x00, 0x12, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0
            ])
        );

        // USHL 8B: shifts [+2, +8->0, -1 (logical right), -8->0]
        core.ctx_mut().v[1] =
            u128::from_le_bytes([0x03, 0x05, 0xFC, 0xFF, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]);
        core.ctx_mut().v[2] = u128::from_le_bytes([
            2,
            8,
            (-1i8).cast_unsigned(),
            (-8i8).cast_unsigned(),
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
        ]);
        run_one(&mut core, enc_three_same(0, 1, 0, 2, 0b01000, 1, 0)); // USHL 8B
        assert_eq!(
            core.ctx().v[0],
            u128::from_le_bytes([0x0C, 0x00, 0x7E, 0x00, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0])
        );

        // SRSHL 8B: rounding right shift [-1, -2, -8 (r>=w -> 0)]
        // 5 >> 1 rounded = (5+1)>>1 = 3; -5 >> 1 rounded = (-5+1)>>1 = -2 (0xFE); -128 >> 8 = 0
        core.ctx_mut().v[1] = u128::from_le_bytes([
            5,
            (-5i8).cast_unsigned(),
            (-128i8).cast_unsigned(),
            7,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
        ]);
        core.ctx_mut().v[2] = u128::from_le_bytes([
            (-1i8).cast_unsigned(),
            (-1i8).cast_unsigned(),
            (-8i8).cast_unsigned(),
            (-2i8).cast_unsigned(),
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
        ]);
        run_one(&mut core, enc_three_same(0, 0, 0, 2, 0b01010, 1, 0)); // SRSHL 8B
        assert_eq!(
            core.ctx().v[0],
            u128::from_le_bytes([3, 0xFE, 0, 2, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0])
        );

        // URSHL 8B: r=1 (5->3), r=8 (0x80->1, 0x7F->0), r=9 (0xFF->0)
        core.ctx_mut().v[1] =
            u128::from_le_bytes([5, 0x80, 0x7F, 0xFF, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]);
        core.ctx_mut().v[2] = u128::from_le_bytes([
            (-1i8).cast_unsigned(),
            (-8i8).cast_unsigned(),
            (-8i8).cast_unsigned(),
            (-9i8).cast_unsigned(),
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
        ]);
        run_one(&mut core, enc_three_same(0, 1, 0, 2, 0b01010, 1, 0)); // URSHL 8B
        assert_eq!(
            core.ctx().v[0],
            u128::from_le_bytes([3, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0])
        );
    }

    #[test]
    fn neon_three_same_sat_shifts_sqshl_uqshl_sqrshl_uqrshl() {
        let mut core = InterpA64::new();
        // SQSHL 8B: x=0 with s=8 does NOT saturate (QC=0); positive & negative overshift & normal sat.
        core.ctx_mut().fpsr = Fpsr::new(0);
        core.ctx_mut().v[1] = u128::from_le_bytes([0, 3, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]);
        core.ctx_mut().v[2] = u128::from_le_bytes([8, 2, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]);
        run_one(&mut core, enc_three_same(0, 0, 0, 2, 0b01001, 1, 0)); // SQSHL 8B non-sat
        assert_eq!(
            core.ctx().v[0],
            u128::from_le_bytes([0, 12, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0])
        );
        assert!(!core.ctx().fpsr.qc());

        core.ctx_mut().v[1] = u128::from_le_bytes([
            1,
            (-1i8).cast_unsigned(),
            64,
            (-65i8).cast_unsigned(),
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
        ]);
        core.ctx_mut().v[2] = u128::from_le_bytes([8, 8, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]);
        run_one(&mut core, enc_three_same(0, 0, 0, 2, 0b01001, 1, 0)); // SQSHL 8B sat
        assert_eq!(
            core.ctx().v[0],
            u128::from_le_bytes([127, 0x80, 127, 0x80, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0])
        );
        assert!(core.ctx().fpsr.qc());

        // SQSHL 2D: s >= 64 overshift on 0 (no sat), +1 (i64::MAX + QC), -1 (i64::MIN + QC), and -2 << 1 = -4 (no sat).
        core.ctx_mut().fpsr = Fpsr::new(0);
        core.ctx_mut().v[1] = u128_from_le_u64_pair([0, (-2i64).cast_unsigned()]);
        core.ctx_mut().v[2] = u128_from_le_u64_pair([64, 1]);
        run_one(&mut core, enc_three_same(1, 0, 3, 2, 0b01001, 1, 0)); // SQSHL 2D non-sat
        assert_eq!(
            core.ctx().v[0],
            u128_from_le_u64_pair([0, (-4i64).cast_unsigned()])
        );
        assert!(!core.ctx().fpsr.qc());

        core.ctx_mut().v[1] = u128_from_le_u64_pair([1, (-1i64).cast_unsigned()]);
        core.ctx_mut().v[2] = u128_from_le_u64_pair([64, 64]);
        run_one(&mut core, enc_three_same(1, 0, 3, 2, 0b01001, 1, 0)); // SQSHL 2D s>=64 sat
        assert_eq!(
            core.ctx().v[0],
            u128_from_le_u64_pair([i64::MAX.cast_unsigned(), i64::MIN.cast_unsigned()])
        );
        assert!(core.ctx().fpsr.qc());

        // UQSHL 8B: x=0 with s=8 and x=255 with s=0 (exact max_u) must NOT saturate (QC=0).
        core.ctx_mut().fpsr = Fpsr::new(0);
        core.ctx_mut().v[1] =
            u128::from_le_bytes([0, 3, 255, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]);
        core.ctx_mut().v[2] = u128::from_le_bytes([8, 2, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]);
        run_one(&mut core, enc_three_same(0, 1, 0, 2, 0b01001, 1, 0)); // UQSHL 8B non-sat
        assert_eq!(
            core.ctx().v[0],
            u128::from_le_bytes([0, 12, 255, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0])
        );
        assert!(!core.ctx().fpsr.qc());

        // UQSHL 8B saturating with QC already set must keep QC=1 (sticky OR, not XOR).
        core.ctx_mut().fpsr = Fpsr::new(Fpsr::QC_BIT);
        core.ctx_mut().v[1] =
            u128::from_le_bytes([1, 0x90, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]);
        core.ctx_mut().v[2] = u128::from_le_bytes([8, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]);
        run_one(&mut core, enc_three_same(0, 1, 0, 2, 0b01001, 1, 0)); // UQSHL 8B sat
        assert_eq!(
            core.ctx().v[0],
            u128::from_le_bytes([255, 255, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0])
        );
        assert!(core.ctx().fpsr.qc());

        // SQRSHL / UQRSHL 2D: right shift rounds without setting QC; left shift saturates with QC.
        core.ctx_mut().fpsr = Fpsr::new(0);
        core.ctx_mut().v[1] = u128_from_le_u64_pair([5, (-5i64).cast_unsigned()]);
        core.ctx_mut().v[2] =
            u128_from_le_u64_pair([(-1i64).cast_unsigned(), (-1i64).cast_unsigned()]);
        run_one(&mut core, enc_three_same(1, 0, 3, 2, 0b01011, 1, 0)); // SQRSHL 2D right
        assert_eq!(
            core.ctx().v[0],
            u128_from_le_u64_pair([3, (-2i64).cast_unsigned()])
        );
        assert!(!core.ctx().fpsr.qc());

        core.ctx_mut().v[1] = u128_from_le_u64_pair([i64::MAX.cast_unsigned(), 7]);
        core.ctx_mut().v[2] = u128_from_le_u64_pair([1, (-1i64).cast_unsigned()]);
        run_one(&mut core, enc_three_same(1, 1, 3, 2, 0b01011, 1, 0)); // UQRSHL 2D
        assert_eq!(core.ctx().v[0], u128_from_le_u64_pair([u64::MAX - 1, 4]));
        assert!(!core.ctx().fpsr.qc());

        core.ctx_mut().v[1] = u128_from_le_u64_pair([u64::MAX, 7]);
        core.ctx_mut().v[2] = u128_from_le_u64_pair([1, (-1i64).cast_unsigned()]);
        run_one(&mut core, enc_three_same(1, 1, 3, 2, 0b01011, 1, 0)); // UQRSHL 2D sat
        assert_eq!(core.ctx().v[0], u128_from_le_u64_pair([u64::MAX, 4]));
        assert!(core.ctx().fpsr.qc());
    }

    const fn enc_three_diff(
        q: u32,
        u: u32,
        size: u32,
        rm: u32,
        opcode: u32,
        rn: u32,
        rd: u32,
    ) -> u32 {
        0x0E20_0000
            | (q << 30)
            | (u << 29)
            | (size << 22)
            | (rm << 16)
            | (opcode << 12)
            | (rn << 5)
            | rd
    }

    #[test]
    fn neon_shift_imm_immh_zero_rejects_unallocated_and_keeps_fmov3_unsupported() {
        for q in [0u32, 1] {
            for u in [0u32, 1] {
                assert_eq!(
                    decode_a64(enc_shift_imm(q, u, 0b0000, 3, 0b10011, 1, 0)),
                    DecodeOutcome::Undefined
                );
            }
            assert_eq!(
                decode_a64(enc_shift_imm(q, 0, 0b0000, 0, 0b11111, 1, 0)),
                DecodeOutcome::Unsupported
            );
            assert_eq!(
                decode_a64(enc_shift_imm(q, 1, 0b0000, 0, 0b11111, 1, 0)),
                DecodeOutcome::Undefined
            );
        }
    }

    #[test]
    fn neon_shift_imm_sqshlu_sqrshrn_uqrshrn_and_qc() {
        let mut core = InterpA64::new();
        // Undefined: immh=1xxx (ElemSize::D) for SQRSHRN / UQRSHRN.
        assert_eq!(
            decode_a64(enc_shift_imm(1, 0, 0b1000, 0, 0b10011, 1, 0)),
            DecodeOutcome::Undefined
        );
        assert_eq!(
            decode_a64(enc_shift_imm(1, 1, 0b1000, 0, 0b10011, 1, 0)),
            DecodeOutcome::Undefined
        );

        // SQSHLU 8B, #2: [0, 3, 63] -> [0, 12, 252] (no sat, QC=0).
        core.ctx_mut().fpsr = Fpsr::new(0);
        core.ctx_mut().v[1] =
            u128::from_le_bytes([0, 3, 63, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]);
        run_one(&mut core, enc_shift_imm(0, 1, 0b0001, 2, 0b01100, 1, 0)); // SQSHLU 8B, #2
        assert_eq!(
            core.ctx().v[0],
            u128::from_le_bytes([0, 12, 252, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0])
        );
        assert!(!core.ctx().fpsr.qc());

        // SQSHLU 8B, #2: [-1, 64] -> [0 (sat), 255 (sat)] sets QC from 0 and stays sticky when already set.
        core.ctx_mut().v[1] = u128::from_le_bytes([
            (-1i8).cast_unsigned(),
            64,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
        ]);
        for init_fpsr in [0u32, Fpsr::QC_BIT] {
            core.ctx_mut().fpsr = Fpsr::new(init_fpsr);
            run_one(&mut core, enc_shift_imm(0, 1, 0b0001, 2, 0b01100, 1, 0));
            assert_eq!(
                core.ctx().v[0],
                u128::from_le_bytes([0, 255, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0])
            );
            assert!(core.ctx().fpsr.qc());
        }

        // SQRSHRN 8B, 8H, #1 (immh=0001, immb=7 -> shift=8-7=1):
        // [5, -5, 300, -300] -> rounded [3, -2, 150->127(sat), -150->-128(sat)].
        core.ctx_mut().fpsr = Fpsr::new(0);
        let mut h_bytes = [0u8; 16];
        for (i, val) in [5i16, -5, 300, -300, 0, 0, 0, 0].iter().enumerate() {
            h_bytes[i * 2..i * 2 + 2].copy_from_slice(&val.to_le_bytes());
        }
        core.ctx_mut().v[1] = u128::from_le_bytes(h_bytes);
        core.ctx_mut().v[0] = u128::MAX;
        run_one(&mut core, enc_shift_imm(0, 0, 0b0001, 7, 0b10011, 1, 0)); // SQRSHRN 8B, 8H, #1
        assert_eq!(
            core.ctx().v[0],
            u128::from_le_bytes([
                3,
                (-2i8).cast_unsigned(),
                127,
                (-128i8).cast_unsigned(),
                0,
                0,
                0,
                0,
                0,
                0,
                0,
                0,
                0,
                0,
                0,
                0,
            ])
        );
        assert!(core.ctx().fpsr.qc());

        // SQRSHRN2 16B, 8H, #1 preserves low 64 bits and writes upper 64 bits without setting QC when in-range.
        core.ctx_mut().fpsr = Fpsr::new(0);
        let mut h_ok = [0u8; 16];
        for (i, val) in [5i16, -5, 20, -20, 0, 0, 0, 0].iter().enumerate() {
            h_ok[i * 2..i * 2 + 2].copy_from_slice(&val.to_le_bytes());
        }
        core.ctx_mut().v[1] = u128::from_le_bytes(h_ok);
        core.ctx_mut().v[0] = u128::from(0x0102_0304_0506_0708u64);
        run_one(&mut core, enc_shift_imm(1, 0, 0b0001, 7, 0b10011, 1, 0)); // SQRSHRN2 16B, 8H, #1
        assert_eq!(
            core.ctx().v[0],
            u128::from_le_bytes([
                0x08,
                0x07,
                0x06,
                0x05,
                0x04,
                0x03,
                0x02,
                0x01,
                3,
                (-2i8).cast_unsigned(),
                10,
                (-10i8).cast_unsigned(),
                0,
                0,
                0,
                0,
            ])
        );
        assert!(!core.ctx().fpsr.qc());

        // SQRSHRN 8B, 8H, #2 (immh=0001, immb=6 -> shift=2): (6 + 2) >> 2 = 2 (verifies 1 << (amount - 1)).
        core.ctx_mut().fpsr = Fpsr::new(0);
        core.ctx_mut().v[1] = u128::from(6u16);
        run_one(&mut core, enc_shift_imm(0, 0, 0b0001, 6, 0b10011, 1, 0));
        assert_eq!(core.ctx().v[0], u128::from(2u8));
        assert!(!core.ctx().fpsr.qc());

        // UQRSHRN 4H, 4S, #2 (immh=0011, immb=6 -> shift=2): (6 + 2) >> 2 = 2, non-sat keeps QC=0.
        core.ctx_mut().fpsr = Fpsr::new(0);
        core.ctx_mut().v[1] = u128::from(6u32);
        run_one(&mut core, enc_shift_imm(0, 1, 0b0011, 6, 0b10011, 1, 0));
        assert_eq!(core.ctx().v[0], u128::from(2u16));
        assert!(!core.ctx().fpsr.qc());

        // UQRSHRN 4H, 4S, #1 (immh=0011, immb=7 -> shift=16-15=1) and UQRSHRN2 4S, 2D, #1 (immh=0111, immb=7 -> shift=1).
        core.ctx_mut().fpsr = Fpsr::new(Fpsr::QC_BIT);
        core.ctx_mut().v[1] = u128::from(5u32) | (u128::from(0x0003_0000u32) << 32);
        run_one(&mut core, enc_shift_imm(0, 1, 0b0011, 7, 0b10011, 1, 0)); // UQRSHRN 4H, 4S, #1
        assert_eq!(
            core.ctx().v[0],
            u128::from(3u16) | (u128::from(u16::MAX) << 16)
        );
        assert!(core.ctx().fpsr.qc());

        core.ctx_mut().fpsr = Fpsr::new(0);
        core.ctx_mut().v[0] = u128::from(0xDEAD_BEEF_CAFE_BABEu64);
        core.ctx_mut().v[1] = u128_from_le_u64_pair([5, 0x0000_0003_0000_0000]);
        run_one(&mut core, enc_shift_imm(1, 1, 0b0111, 7, 0b10011, 1, 0)); // UQRSHRN2 4S, 2D, #1
        assert_eq!(
            core.ctx().v[0],
            u128_from_le_u64_pair([
                0xDEAD_BEEF_CAFE_BABE,
                u64::from(3u32) | (u64::from(u32::MAX) << 32),
            ])
        );
        assert!(core.ctx().fpsr.qc());
    }

    #[test]
    fn neon_three_diff_sqdmull_sqdmlal_sqdmlsl_and_qc() {
        let mut core = InterpA64::new();
        // Undefined: size=0 or size=3 on SQDMULL/SQDMLAL/SQDMLSL; unsupported: u=1 or other opcodes.
        assert_eq!(
            decode_a64(enc_three_diff(0, 0, 0, 2, 0b1101, 1, 0)),
            DecodeOutcome::Undefined
        );
        assert_eq!(
            decode_a64(enc_three_diff(0, 0, 3, 2, 0b1001, 1, 0)),
            DecodeOutcome::Undefined
        );
        assert_eq!(
            decode_a64(enc_three_diff(0, 1, 1, 2, 0b1101, 1, 0)),
            DecodeOutcome::Unsupported
        );
        assert_eq!(
            decode_a64(enc_three_diff(0, 0, 1, 2, 0b0000, 1, 0)),
            DecodeOutcome::Unsupported
        );

        // SQDMULL 4S, 4H, 4H: [3, -4, i16::MIN, 10] * [5, 7, i16::MIN, -2] * 2 -> [30, -56, i32::MAX(sat), -40].
        core.ctx_mut().fpsr = Fpsr::new(0);
        let pack_i16 = |lanes: [i16; 8]| -> u128 {
            let mut b = [0u8; 16];
            for (i, v) in lanes.iter().enumerate() {
                b[i * 2..i * 2 + 2].copy_from_slice(&v.to_le_bytes());
            }
            u128::from_le_bytes(b)
        };
        let pack_4s = |lanes: [i32; 4]| -> u128 {
            let mut b = [0u8; 16];
            for (i, v) in lanes.iter().enumerate() {
                b[i * 4..i * 4 + 4].copy_from_slice(&v.to_le_bytes());
            }
            u128::from_le_bytes(b)
        };
        core.ctx_mut().v[1] = pack_i16([3, -4, i16::MIN, 10, 2, 3, 4, 5]);
        core.ctx_mut().v[2] = pack_i16([5, 7, i16::MIN, -2, 6, 7, 8, 9]);
        run_one(&mut core, enc_three_diff(0, 0, 1, 2, 0b1101, 1, 0)); // SQDMULL 4S, 4H, 4H
        assert_eq!(core.ctx().v[0], pack_4s([30, -56, i32::MAX, -40]));
        assert!(core.ctx().fpsr.qc());

        // SQDMULL2 4S, 8H, 8H (Q=1 reads upper 4 lanes): no sat, QC stays 0.
        core.ctx_mut().fpsr = Fpsr::new(0);
        run_one(&mut core, enc_three_diff(1, 0, 1, 2, 0b1101, 1, 0)); // SQDMULL2 4S, 8H, 8H
        assert_eq!(core.ctx().v[0], pack_4s([24, 42, 64, 90]));
        assert!(!core.ctx().fpsr.qc());

        // SQDMLAL 2D, 2S, 2S non-saturating: 10 + 2*3*4 = 34, QC stays 0.
        core.ctx_mut().fpsr = Fpsr::new(0);
        core.ctx_mut().v[0] = u128_from_le_u64_pair([10, 20]);
        core.ctx_mut().v[1] = pack_4s([3, 5, 0, 0]);
        core.ctx_mut().v[2] = pack_4s([4, 6, 0, 0]);
        run_one(&mut core, enc_three_diff(0, 0, 2, 2, 0b1001, 1, 0));
        assert_eq!(core.ctx().v[0], u128_from_le_u64_pair([34, 80]));
        assert!(!core.ctx().fpsr.qc());

        // SQDMLAL 2D, 2S, 2S: saturate 2*a*b BEFORE accumulate!
        // Lane 0: a=i32::MIN, b=i32::MIN -> 2*a*b = 2^63 saturates to i64::MAX (QC=1);
        //         acc = -10 -> (-10) + i64::MAX = i64::MAX - 10 (differs from (-10) + 2^63 = i64::MAX - 9!).
        // Lane 1: a=10, b=20 -> 2*a*b = 400; acc = i64::MAX - 100 -> saturates to i64::MAX.
        core.ctx_mut().fpsr = Fpsr::new(0);
        core.ctx_mut().v[0] =
            u128_from_le_u64_pair([(-10i64).cast_unsigned(), (i64::MAX - 100).cast_unsigned()]);
        core.ctx_mut().v[1] = pack_4s([i32::MIN, 10, 0, 0]);
        core.ctx_mut().v[2] = pack_4s([i32::MIN, 20, 0, 0]);
        run_one(&mut core, enc_three_diff(0, 0, 2, 2, 0b1001, 1, 0)); // SQDMLAL 2D, 2S, 2S
        assert_eq!(
            core.ctx().v[0],
            u128_from_le_u64_pair([(i64::MAX - 10).cast_unsigned(), i64::MAX.cast_unsigned(),])
        );
        assert!(core.ctx().fpsr.qc());

        // SQDMLSL 2D, 2S, 2S: lane 0 = 100 - 2*3*5 = 70; lane 1 = (i64::MIN + 10) - 2*10*20 -> i64::MIN (sat, sticky QC).
        core.ctx_mut().fpsr = Fpsr::new(Fpsr::QC_BIT);
        core.ctx_mut().v[0] = u128_from_le_u64_pair([100, (i64::MIN + 10).cast_unsigned()]);
        core.ctx_mut().v[1] = pack_4s([3, 10, 0, 0]);
        core.ctx_mut().v[2] = pack_4s([5, 20, 0, 0]);
        run_one(&mut core, enc_three_diff(0, 0, 2, 2, 0b1011, 1, 0)); // SQDMLSL 2D, 2S, 2S
        assert_eq!(
            core.ctx().v[0],
            u128_from_le_u64_pair([70, i64::MIN.cast_unsigned()])
        );
        assert!(core.ctx().fpsr.qc());
    }

    #[test]
    fn neon_tbx_and_fp_estimates_vector_and_scalar() {
        let mut core = InterpA64::new();
        // TBX 8B (1 table reg): in-range idx reads table, out-of-range (>=16) preserves Vd, upper 64 zeroed.
        core.ctx_mut().v[1] = u128::from_le_bytes([
            0x10, 0x11, 0x12, 0x13, 0x14, 0x15, 0x16, 0x17, 0x18, 0x19, 0x1A, 0x1B, 0x1C, 0x1D,
            0x1E, 0x1F,
        ]);
        core.ctx_mut().v[2] =
            u128::from_le_bytes([0, 15, 16, 255, 5, 20, 1, 2, 0, 0, 0, 0, 0, 0, 0, 0]);
        core.ctx_mut().v[0] = u128::from_le_bytes([
            0xAA, 0xBB, 0xCC, 0xDD, 0xEE, 0xFF, 0x99, 0x88, 0x77, 0x66, 0x55, 0x44, 0x33, 0x22,
            0x11, 0x00,
        ]);
        run_one(&mut core, 0x0E02_1020); // TBX V0.8B, {V1.16B}, V2.8B
        assert_eq!(
            core.ctx().v[0],
            u128::from_le_bytes([
                0x10, 0x1F, 0xCC, 0xDD, 0x15, 0xFF, 0x11, 0x12, 0, 0, 0, 0, 0, 0, 0, 0
            ])
        );

        // Vector FRECPE / FRSQRTE / FRECPS / FRSQRTS (2S & 2D) + Undefined for Q=0 size=3.
        assert_eq!(
            decode_a64(enc_two_reg(0, 0, 3, 0b11101, 1, 0)),
            DecodeOutcome::Undefined
        );
        assert_eq!(
            decode_a64(enc_two_reg(0, 1, 3, 0b11101, 1, 0)),
            DecodeOutcome::Undefined
        );
        assert_eq!(
            decode_a64(enc_three_same(0, 0, 1, 2, 0b11111, 1, 0)),
            DecodeOutcome::Undefined
        );
        assert_eq!(
            decode_a64(enc_three_same(0, 0, 3, 2, 0b11111, 1, 0)),
            DecodeOutcome::Undefined
        );

        core.ctx_mut().v[1] = u128::from(1.0f32.to_bits()) | (u128::from(2.0f32.to_bits()) << 32);
        run_one(&mut core, enc_two_reg(0, 0, 2, 0b11101, 1, 0)); // FRECPE V0.2S, V1.2S
        assert_eq!(
            core.ctx().v[0],
            u128::from(0x3F7F_8000u32) | (u128::from(0x3EFF_8000u32) << 32)
        );
        run_one(&mut core, enc_two_reg(0, 1, 2, 0b11101, 1, 0)); // FRSQRTE V0.2S, V1.2S
        assert_eq!(
            core.ctx().v[0],
            u128::from(0x3F7F_8000u32) | (u128::from(0x3F34_8000u32) << 32)
        );
        core.ctx_mut().v[2] = u128::from(1.5f32.to_bits()) | (u128::from(0.5f32.to_bits()) << 32);
        run_one(&mut core, enc_three_same(0, 0, 0, 2, 0b11111, 1, 0)); // FRECPS V0.2S, V1.2S, V2.2S
        assert_eq!(
            core.ctx().v[0],
            u128::from(0.5f32.to_bits()) | (u128::from(1.0f32.to_bits()) << 32)
        );
        run_one(&mut core, enc_three_same(0, 0, 2, 2, 0b11111, 1, 0)); // FRSQRTS V0.2S, V1.2S, V2.2S
        assert_eq!(
            core.ctx().v[0],
            u128::from(0.75f32.to_bits()) | (u128::from(1.0f32.to_bits()) << 32)
        );

        // Vector 2D FRECPE / FRSQRTE / FRECPS / FRSQRTS.
        core.ctx_mut().v[1] = u128_from_le_u64_pair([1.0f64.to_bits(), 2.0f64.to_bits()]);
        run_one(&mut core, enc_two_reg(1, 0, 3, 0b11101, 1, 0)); // FRECPE V0.2D, V1.2D
        assert_eq!(
            core.ctx().v[0],
            u128_from_le_u64_pair([0x3FEF_F000_0000_0000, 0x3FDF_F000_0000_0000])
        );
        run_one(&mut core, enc_two_reg(1, 1, 3, 0b11101, 1, 0)); // FRSQRTE V0.2D, V1.2D
        assert_eq!(
            core.ctx().v[0],
            u128_from_le_u64_pair([0x3FEF_F000_0000_0000, 0x3FE6_9000_0000_0000])
        );
        core.ctx_mut().v[2] = u128_from_le_u64_pair([1.5f64.to_bits(), 0.5f64.to_bits()]);
        run_one(&mut core, enc_three_same(1, 0, 1, 2, 0b11111, 1, 0)); // FRECPS V0.2D, V1.2D, V2.2D
        assert_eq!(
            core.ctx().v[0],
            u128_from_le_u64_pair([0.5f64.to_bits(), 1.0f64.to_bits()])
        );
        run_one(&mut core, enc_three_same(1, 0, 3, 2, 0b11111, 1, 0)); // FRSQRTS V0.2D, V1.2D, V2.2D
        assert_eq!(
            core.ctx().v[0],
            u128_from_le_u64_pair([0.75f64.to_bits(), 1.0f64.to_bits()])
        );

        // Scalar FRECPE/FRSQRTE/FRECPS/FRSQRTS (S & D) + unsupported scalar encodings.
        assert_eq!(decode_a64(0x5E21_D820), DecodeOutcome::Unsupported); // scalar SCVTF
        assert_eq!(decode_a64(0x5E22_0420), DecodeOutcome::Unsupported); // other scalar 3-same
        assert_eq!(decode_a64(0x5E00_0000), DecodeOutcome::Unsupported); // other scalar neon

        core.ctx_mut().v[1] = u128::from(1.5f32.to_bits());
        core.ctx_mut().v[2] = u128::from(2.0f32.to_bits());
        run_one(&mut core, 0x5EA1_D820); // FRECPE S0, S1
        assert_eq!(core.ctx().v[0], u128::from(0x3F2A_8000u32));
        run_one(&mut core, 0x7EA1_D820); // FRSQRTE S0, S1
        assert_eq!(core.ctx().v[0], u128::from(0x3F50_8000u32));
        run_one(&mut core, 0x5E22_FC20); // FRECPS S0, S1, S2 -> 2.0 - 3.0 = -1.0
        assert_eq!(core.ctx().v[0], u128::from((-1.0f32).to_bits()));
        run_one(&mut core, 0x5EA2_FC20); // FRSQRTS S0, S1, S2 -> (3.0 - 3.0)/2 = 0.0
        assert_eq!(core.ctx().v[0], 0);

        core.ctx_mut().v[1] = u128::from(1.5f64.to_bits());
        core.ctx_mut().v[2] = u128::from(2.0f64.to_bits());
        run_one(&mut core, 0x5EE1_D820); // FRECPE D0, D1
        assert_eq!(core.ctx().v[0], u128::from(0x3FE5_5000_0000_0000u64));
        run_one(&mut core, 0x7EE1_D820); // FRSQRTE D0, D1
        assert_eq!(core.ctx().v[0], u128::from(0x3FEA_1000_0000_0000u64));
        run_one(&mut core, 0x5E62_FC20); // FRECPS D0, D1, D2 -> -1.0
        assert_eq!(core.ctx().v[0], u128::from((-1.0f64).to_bits()));
        run_one(&mut core, 0x5EE2_FC20); // FRSQRTS D0, D1, D2 -> 0.0
        assert_eq!(core.ctx().v[0], 0);

        // FPSR exception flag accumulation (both from 0 and sticky when already set) on vector & scalar FRECPE/FRSQRTE.
        for init_fpsr in [0u32, Fpsr::DZC_BIT | Fpsr::IOC_BIT] {
            core.ctx_mut().fpsr = Fpsr::new(init_fpsr);
            core.ctx_mut().v[1] = 0;
            run_one(&mut core, enc_two_reg(0, 0, 2, 0b11101, 1, 0)); // FRECPE 2S on 0 -> DZC
            assert_ne!(core.ctx().fpsr.raw() & Fpsr::DZC_BIT, 0);

            core.ctx_mut().fpsr = Fpsr::new(init_fpsr);
            core.ctx_mut().v[1] = u128_from_le_u64_pair([0, 0]);
            run_one(&mut core, enc_two_reg(1, 0, 3, 0b11101, 1, 0)); // FRECPE 2D on 0 -> DZC
            assert_ne!(core.ctx().fpsr.raw() & Fpsr::DZC_BIT, 0);

            core.ctx_mut().fpsr = Fpsr::new(init_fpsr);
            core.ctx_mut().v[1] = u128::from((-1.0f32).to_bits());
            run_one(&mut core, enc_two_reg(0, 1, 2, 0b11101, 1, 0)); // FRSQRTE 2S on -1 -> IOC
            assert_ne!(core.ctx().fpsr.raw() & Fpsr::IOC_BIT, 0);

            core.ctx_mut().fpsr = Fpsr::new(init_fpsr);
            core.ctx_mut().v[1] = u128_from_le_u64_pair([(-1.0f64).to_bits(), 1.0f64.to_bits()]);
            run_one(&mut core, enc_two_reg(1, 1, 3, 0b11101, 1, 0)); // FRSQRTE 2D on -1 -> IOC
            assert_ne!(core.ctx().fpsr.raw() & Fpsr::IOC_BIT, 0);

            core.ctx_mut().fpsr = Fpsr::new(init_fpsr);
            core.ctx_mut().v[1] = 0;
            run_one(&mut core, 0x5EA1_D820); // scalar FRECPE S0, S1 on 0 -> DZC
            assert_ne!(core.ctx().fpsr.raw() & Fpsr::DZC_BIT, 0);
        }
    }
}
