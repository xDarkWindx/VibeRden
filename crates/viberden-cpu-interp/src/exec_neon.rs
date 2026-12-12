//! Decoding and execution of the A64 Advanced SIMD (NEON) vector instruction subset.

use std::cmp::Ordering;

use viberden_types::addr::GuestVAddr;
use viberden_types::cpu::{u128_from_le_u64_pair, u128_to_le_u64_pair};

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
    Cnt,
    Not,
    Neg,
    Fabs,
    Fneg,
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
    Ext {
        is_q: bool,
        pos: u8,
        rd: u8,
        rn: u8,
        rm: u8,
    },
    Tbl {
        is_q: bool,
        regs: u8,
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
    if ((op >> 12) & 1) != 0 {
        return DecodeOutcome::Unsupported; // TBX
    }
    let is_q = ((op >> 30) & 1) != 0;
    let regs = low_u8(((op >> 13) & 0x3).wrapping_add(1));
    DecodeOutcome::Decoded(DecodedInst::Neon(NeonInst::Tbl {
        is_q,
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
        (false, 0b00101, 0) => (TwoRegOp::Cnt, ElemSize::B),
        (true, 0b00101, 0) => (TwoRegOp::Not, ElemSize::B),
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

    if let Some(int_op) = match (u, opcode) {
        (false, 0b10000) => Some(VecIntOp::Add),
        (true, 0b10000) => Some(VecIntOp::Sub),
        (true, 0b10001) => Some(VecIntOp::Cmeq),
        (false, 0b00110) => Some(VecIntOp::Cmgt),
        (false, 0b00111) => Some(VecIntOp::Cmge),
        _ => None,
    } {
        if size == 3 && !is_q {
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
        NeonInst::Ext {
            is_q,
            pos,
            rd,
            rn,
            rm,
        } => execute_ext(core, is_q, pos, rd, rn, rm),
        NeonInst::Tbl {
            is_q,
            regs,
            rd,
            rn,
            rm,
        } => execute_tbl(core, is_q, regs, rd, rn, rm),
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
        };
        out = write_lane_u64(out, esize, idx, res);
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
        TwoRegOp::Neg | TwoRegOp::Fabs | TwoRegOp::Fneg => {
            let count = esize.lane_count(is_q);
            let mut res = 0u128;
            for idx in 0..count {
                let lane = read_lane_u64(vn, esize, idx);
                let val = match op {
                    TwoRegOp::Neg => 0u64.wrapping_sub(lane),
                    TwoRegOp::Fabs => match esize {
                        ElemSize::S => lane & 0x7FFF_FFFF,
                        _ => lane & 0x7FFF_FFFF_FFFF_FFFF,
                    },
                    _ => match esize {
                        ElemSize::S => lane ^ 0x8000_0000,
                        _ => lane ^ 0x8000_0000_0000_0000,
                    },
                };
                res = write_lane_u64(res, esize, idx, val);
            }
            res
        }
    };
    core.write_simd(rd, out);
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

fn execute_shift_imm(
    core: &mut InterpA64,
    is_q: bool,
    esize: ElemSize,
    op: ShiftImmOp,
    amount: u32,
    rd: u8,
    rn: u8,
) {
    let vn = core.read_simd(rn);
    let width_bits = u32::try_from(esize.bytes().wrapping_mul(8)).unwrap_or(64);
    let count = esize.lane_count(is_q);
    let mut out = 0u128;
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
        };
        out = write_lane_u64(out, esize, idx, res);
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

fn execute_tbl(core: &mut InterpA64, is_q: bool, regs: u8, rd: u8, rn: u8, rm: u8) {
    let out_len = if is_q { 16usize } else { 8usize };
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
    let mut dst = [0u8; 16];
    for i in 0..out_len {
        let idx = usize::from(indices.get(i).copied().unwrap_or(0));
        if let Some(slot) = dst.get_mut(i) {
            *slot = table.get(idx).copied().unwrap_or(0);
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
        assert_eq!(decode_a64(0x0E02_1020), DecodeOutcome::Unsupported); // TBX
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
}
