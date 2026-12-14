//! Decoding and execution of A64 Scalar Floating-Point and Advanced SIMD (NEON) instructions.

use std::cmp::Ordering;

use viberden_types::addr::GuestVAddr;
use viberden_types::cpu::{FpRoundingMode, Fpsr, u128_from_le_u64_pair, u128_to_le_u64_pair};

use crate::core::{ExecStep, InterpA64};
use crate::decode::{DecodeOutcome, DecodedInst, low_u8};
use crate::exec_branch_sys::cond_holds;
use crate::softfloat::{self, FrintMode};

/// Scalar FP precision (`S` = 32-bit, `D` = 64-bit).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum FpType {
    S,
    D,
}

/// Scalar FP 1-source operation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Fp1Op {
    Mov,
    Abs,
    Neg,
    Sqrt,
    CvtToS,
    CvtToD,
    RintN,
    RintP,
    RintM,
    RintZ,
    RintA,
    RintX,
    RintI,
}

/// Scalar FP 2-source operation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Fp2Op {
    Mul,
    Div,
    Add,
    Sub,
    Max,
    Min,
    MaxNm,
    MinNm,
}

/// Scalar FP 3-source fused multiply-add variant.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Fp3Op {
    Madd,
    Msub,
    Nmadd,
    Nmsub,
}

/// Rounding mode for `FCVT{N,P,M,Z,A}{S,U}`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum FpCvtRound {
    TieEven,
    PlusInf,
    MinusInf,
    Zero,
    TieAway,
}

/// Decoded A64 Scalar FP / SIMD instruction.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum FpSimdInst {
    Fp1 {
        op: Fp1Op,
        ftype: FpType,
        rd: u8,
        rn: u8,
    },
    Fp2 {
        op: Fp2Op,
        ftype: FpType,
        rd: u8,
        rn: u8,
        rm: u8,
    },
    Fp3 {
        op: Fp3Op,
        ftype: FpType,
        rd: u8,
        rn: u8,
        rm: u8,
        ra: u8,
    },
    FmovImm {
        ftype: FpType,
        rd: u8,
        imm8: u8,
    },
    FmovToGpr {
        is_64: bool,
        hi_lane: bool,
        rd: u8,
        rn: u8,
    },
    FmovFromGpr {
        is_64: bool,
        hi_lane: bool,
        rd: u8,
        rn: u8,
    },
    Fcmp {
        ftype: FpType,
        rn: u8,
        rm: u8,
        with_zero: bool,
    },
    Fccmp {
        ftype: FpType,
        rn: u8,
        rm: u8,
        cond: u8,
        nzcv: u8,
    },
    Fcsel {
        ftype: FpType,
        rd: u8,
        rn: u8,
        rm: u8,
        cond: u8,
    },
    IntToFp {
        int_64: bool,
        signed: bool,
        ftype: FpType,
        rd: u8,
        rn: u8,
    },
    FpToInt {
        int_64: bool,
        signed: bool,
        round: FpCvtRound,
        ftype: FpType,
        rd: u8,
        rn: u8,
    },
}

const fn decode_ftype(bits: u32) -> Result<FpType, DecodeOutcome> {
    match bits {
        0b00 => Ok(FpType::S),
        0b01 => Ok(FpType::D),
        0b11 => Err(DecodeOutcome::Unsupported),
        _ => Err(DecodeOutcome::Undefined),
    }
}

/// Decodes A64 Scalar FP & Advanced SIMD instructions (`op0` in `{0x7, 0xF}`).
pub(crate) fn decode_fp_simd(op: u32) -> DecodeOutcome {
    // Scalar FP 3-source (FMADD/FMSUB/FNMADD/FNMSUB): bits[31:24] == 0x1F.
    if (op & 0xFF00_0000) == 0x1F00_0000 {
        return decode_fp_3src(op);
    }
    // Scalar FP / Int-FP conversion: bits[30:24] == 0x1E and bit[21] == 1.
    if (op & 0x7F20_0000) == 0x1E20_0000 {
        return decode_fp_1e(op);
    }
    // Advanced SIMD (NEON) vector: bits[28:25] == 0b0111.
    if (op & 0x1E00_0000) == 0x0E00_0000 {
        return crate::exec_neon::decode_neon(op);
    }
    // Advanced SIMD (NEON) scalar: 01U1_1110_...
    if (op & 0xDF00_0000) == 0x5E00_0000 {
        return crate::exec_neon::decode_scalar_neon(op);
    }
    DecodeOutcome::Unsupported
}

const fn decode_fp_3src(op: u32) -> DecodeOutcome {
    let ftype = match decode_ftype((op >> 22) & 0x3) {
        Ok(ft) => ft,
        Err(out) => return out,
    };
    let o1 = (op >> 21) & 1;
    let o0 = (op >> 15) & 1;
    let fp_op = match (o1, o0) {
        (0, 0) => Fp3Op::Madd,
        (0, 1) => Fp3Op::Msub,
        (1, 0) => Fp3Op::Nmadd,
        _ => Fp3Op::Nmsub,
    };
    DecodeOutcome::Decoded(DecodedInst::FpSimd(FpSimdInst::Fp3 {
        op: fp_op,
        ftype,
        rd: low_u8(op & 0x1F),
        rn: low_u8((op >> 5) & 0x1F),
        rm: low_u8((op >> 16) & 0x1F),
        ra: low_u8((op >> 10) & 0x1F),
    }))
}

const fn decode_fp_1e(op: u32) -> DecodeOutcome {
    let sf = (op >> 31) != 0;
    let bits_11_10 = (op >> 10) & 0x3;

    // Int <-> FP conversions & FMOV GPR <-> FP: bits[15:10] == 0b000000 (both sf=0 and sf=1).
    if (op & 0x0000_FC00) == 0 {
        return decode_fp_int_conv(op, sf);
    }
    if sf {
        return DecodeOutcome::Undefined;
    }

    match bits_11_10 {
        0b01 => decode_fccmp(op),
        0b10 => decode_fp_2src(op),
        0b11 => decode_fcsel(op),
        _ => {
            if (op & 0x0000_7C00) == 0x0000_4000 {
                decode_fp_1src(op)
            } else if (op & 0x0000_FC07) == 0x0000_2000 {
                decode_fcmp(op)
            } else if (op & 0x0000_1FE0) == 0x0000_1000 {
                decode_fmov_imm(op)
            } else {
                DecodeOutcome::Undefined
            }
        }
    }
}

const fn decode_fp_int_conv(op: u32, is_64: bool) -> DecodeOutcome {
    let ftype_bits = (op >> 22) & 0x3;
    let rmode = (op >> 19) & 0x3;
    let opcode = (op >> 16) & 0x7;
    let rn = low_u8((op >> 5) & 0x1F);
    let rd = low_u8(op & 0x1F);

    // FMOV GPR <-> FP
    if opcode == 0b110 || opcode == 0b111 {
        let from_gpr = opcode == 0b111;
        return match (is_64, ftype_bits, rmode) {
            (false, 0b00, 0b00) | (true, 0b01, 0b00) => {
                let inst = if from_gpr {
                    FpSimdInst::FmovFromGpr {
                        is_64,
                        hi_lane: false,
                        rd,
                        rn,
                    }
                } else {
                    FpSimdInst::FmovToGpr {
                        is_64,
                        hi_lane: false,
                        rd,
                        rn,
                    }
                };
                DecodeOutcome::Decoded(DecodedInst::FpSimd(inst))
            }
            (true, 0b10, 0b01) => {
                let inst = if from_gpr {
                    FpSimdInst::FmovFromGpr {
                        is_64: true,
                        hi_lane: true,
                        rd,
                        rn,
                    }
                } else {
                    FpSimdInst::FmovToGpr {
                        is_64: true,
                        hi_lane: true,
                        rd,
                        rn,
                    }
                };
                DecodeOutcome::Decoded(DecodedInst::FpSimd(inst))
            }
            (_, 0b11, 0b00) | (false, 0b01, 0b11) if opcode == 0b110 || ftype_bits == 0b11 => {
                DecodeOutcome::Unsupported
            }
            _ => DecodeOutcome::Undefined,
        };
    }

    let ftype = match decode_ftype(ftype_bits) {
        Ok(ft) => ft,
        Err(out) => return out,
    };

    // SCVTF / UCVTF
    if rmode == 0b00 && (opcode == 0b010 || opcode == 0b011) {
        return DecodeOutcome::Decoded(DecodedInst::FpSimd(FpSimdInst::IntToFp {
            int_64: is_64,
            signed: opcode == 0b010,
            ftype,
            rd,
            rn,
        }));
    }

    // FCVT{N,P,M,Z,A}{S,U}
    let round = match (rmode, opcode) {
        (0b00, 0b000 | 0b001) => FpCvtRound::TieEven,
        (0b01, 0b000 | 0b001) => FpCvtRound::PlusInf,
        (0b10, 0b000 | 0b001) => FpCvtRound::MinusInf,
        (0b11, 0b000 | 0b001) => FpCvtRound::Zero,
        (0b00, 0b100 | 0b101) => FpCvtRound::TieAway,
        _ => return DecodeOutcome::Undefined,
    };
    let signed = (opcode & 1) == 0;
    DecodeOutcome::Decoded(DecodedInst::FpSimd(FpSimdInst::FpToInt {
        int_64: is_64,
        signed,
        round,
        ftype,
        rd,
        rn,
    }))
}

const fn decode_fp_1src(op: u32) -> DecodeOutcome {
    let ftype = match decode_ftype((op >> 22) & 0x3) {
        Ok(ft) => ft,
        Err(out) => return out,
    };
    let opcode = (op >> 15) & 0x3F;
    let fp_op = match opcode {
        0b00_0000 => Fp1Op::Mov,
        0b00_0001 => Fp1Op::Abs,
        0b00_0010 => Fp1Op::Neg,
        0b00_0011 => Fp1Op::Sqrt,
        0b00_0100 => match ftype {
            FpType::D => Fp1Op::CvtToS,
            FpType::S => return DecodeOutcome::Undefined,
        },
        0b00_0101 => match ftype {
            FpType::S => Fp1Op::CvtToD,
            FpType::D => return DecodeOutcome::Undefined,
        },
        0b00_0111 | 0b01_0000..=0b01_0111 => return DecodeOutcome::Unsupported,
        0b00_1000 => Fp1Op::RintN,
        0b00_1001 => Fp1Op::RintP,
        0b00_1010 => Fp1Op::RintM,
        0b00_1011 => Fp1Op::RintZ,
        0b00_1100 => Fp1Op::RintA,
        0b00_1110 => Fp1Op::RintX,
        0b00_1111 => Fp1Op::RintI,
        _ => return DecodeOutcome::Undefined,
    };
    DecodeOutcome::Decoded(DecodedInst::FpSimd(FpSimdInst::Fp1 {
        op: fp_op,
        ftype,
        rd: low_u8(op & 0x1F),
        rn: low_u8((op >> 5) & 0x1F),
    }))
}

const fn decode_fp_2src(op: u32) -> DecodeOutcome {
    let ftype = match decode_ftype((op >> 22) & 0x3) {
        Ok(ft) => ft,
        Err(out) => return out,
    };
    let fp_op = match (op >> 12) & 0xF {
        0b0000 => Fp2Op::Mul,
        0b0001 => Fp2Op::Div,
        0b0010 => Fp2Op::Add,
        0b0011 => Fp2Op::Sub,
        0b0100 => Fp2Op::Max,
        0b0101 => Fp2Op::Min,
        0b0110 => Fp2Op::MaxNm,
        0b0111 => Fp2Op::MinNm,
        0b1000 => return DecodeOutcome::Unsupported, // FNMUL
        _ => return DecodeOutcome::Undefined,
    };
    DecodeOutcome::Decoded(DecodedInst::FpSimd(FpSimdInst::Fp2 {
        op: fp_op,
        ftype,
        rd: low_u8(op & 0x1F),
        rn: low_u8((op >> 5) & 0x1F),
        rm: low_u8((op >> 16) & 0x1F),
    }))
}

const fn decode_fmov_imm(op: u32) -> DecodeOutcome {
    let ftype = match decode_ftype((op >> 22) & 0x3) {
        Ok(ft) => ft,
        Err(out) => return out,
    };
    DecodeOutcome::Decoded(DecodedInst::FpSimd(FpSimdInst::FmovImm {
        ftype,
        rd: low_u8(op & 0x1F),
        imm8: low_u8((op >> 13) & 0xFF),
    }))
}

const fn decode_fcmp(op: u32) -> DecodeOutcome {
    let ftype = match decode_ftype((op >> 22) & 0x3) {
        Ok(ft) => ft,
        Err(out) => return out,
    };
    DecodeOutcome::Decoded(DecodedInst::FpSimd(FpSimdInst::Fcmp {
        ftype,
        rn: low_u8((op >> 5) & 0x1F),
        rm: low_u8((op >> 16) & 0x1F),
        with_zero: ((op >> 3) & 1) != 0,
    }))
}

const fn decode_fccmp(op: u32) -> DecodeOutcome {
    let ftype = match decode_ftype((op >> 22) & 0x3) {
        Ok(ft) => ft,
        Err(out) => return out,
    };
    DecodeOutcome::Decoded(DecodedInst::FpSimd(FpSimdInst::Fccmp {
        ftype,
        rn: low_u8((op >> 5) & 0x1F),
        rm: low_u8((op >> 16) & 0x1F),
        cond: low_u8((op >> 12) & 0xF),
        nzcv: low_u8(op & 0xF),
    }))
}

const fn decode_fcsel(op: u32) -> DecodeOutcome {
    let ftype = match decode_ftype((op >> 22) & 0x3) {
        Ok(ft) => ft,
        Err(out) => return out,
    };
    DecodeOutcome::Decoded(DecodedInst::FpSimd(FpSimdInst::Fcsel {
        ftype,
        rd: low_u8(op & 0x1F),
        rn: low_u8((op >> 5) & 0x1F),
        rm: low_u8((op >> 16) & 0x1F),
        cond: low_u8((op >> 12) & 0xF),
    }))
}

const fn read_s_bits(v: u128) -> u32 {
    let [b0, b1, b2, b3, ..] = v.to_le_bytes();
    u32::from_le_bytes([b0, b1, b2, b3])
}

const fn read_d_bits(v: u128) -> u64 {
    u128_to_le_u64_pair(v)[0]
}

pub(crate) fn expand_imm_f32(imm8: u8) -> u32 {
    let sign = u32::from((imm8 >> 7) & 1) << 31;
    let b = (imm8 >> 6) & 1;
    let not_b = u32::from(b ^ 1) << 30;
    let rep_b = if b != 0 { 0x3E00_0000u32 } else { 0 };
    let rest = u32::from(imm8 & 0x3F) << 19;
    sign.wrapping_add(not_b)
        .wrapping_add(rep_b)
        .wrapping_add(rest)
}

pub(crate) fn expand_imm_f64(imm8: u8) -> u64 {
    let sign = u64::from((imm8 >> 7) & 1) << 63;
    let b = (imm8 >> 6) & 1;
    let not_b = u64::from(b ^ 1) << 62;
    let rep_b = if b != 0 { 0x3FC0_0000_0000_0000u64 } else { 0 };
    let rest = u64::from(imm8 & 0x3F) << 48;
    sign.wrapping_add(not_b)
        .wrapping_add(rep_b)
        .wrapping_add(rest)
}

fn fp_compare_f64(a: f64, b: f64) -> (bool, bool, bool, bool) {
    match a.partial_cmp(&b) {
        None => (false, false, true, true),
        Some(Ordering::Equal) => (false, true, true, false),
        Some(Ordering::Less) => (true, false, false, false),
        Some(Ordering::Greater) => (false, false, true, false),
    }
}

fn read_fp_as_f64(core: &InterpA64, ftype: FpType, reg: u8) -> f64 {
    match ftype {
        FpType::S => f64::from(f32::from_bits(read_s_bits(core.read_simd(reg)))),
        FpType::D => f64::from_bits(read_d_bits(core.read_simd(reg))),
    }
}

fn round_f64_cvt(v: f64, round: FpCvtRound) -> f64 {
    match round {
        FpCvtRound::TieEven => v.round_ties_even(),
        FpCvtRound::PlusInf => v.ceil(),
        FpCvtRound::MinusInf => v.floor(),
        FpCvtRound::Zero => v.trunc(),
        FpCvtRound::TieAway => v.round(),
    }
}

#[expect(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    reason = "Rust float-to-int casts saturate and map NaN to 0 per ARMv8-A FCVT{Z,N,M,P,A}{S,U}"
)]
fn fp_to_int_sat(val: f64, int_64: bool, signed: bool) -> u64 {
    match (int_64, signed) {
        (false, true) => u64::from((val as i32).cast_unsigned()),
        (false, false) => u64::from(val as u32),
        (true, true) => (val as i64).cast_unsigned(),
        (true, false) => val as u64,
    }
}

/// Executes a decoded Scalar FP / SIMD instruction on `core`.
pub(crate) fn execute(core: &mut InterpA64, pc: GuestVAddr, inst: FpSimdInst) -> ExecStep {
    match inst {
        FpSimdInst::Fp1 { op, ftype, rd, rn } => execute_fp1(core, op, ftype, rd, rn),
        FpSimdInst::Fp2 {
            op,
            ftype,
            rd,
            rn,
            rm,
        } => execute_fp2(core, op, ftype, rd, rn, rm),
        FpSimdInst::Fp3 {
            op,
            ftype,
            rd,
            rn,
            rm,
            ra,
        } => execute_fp3(core, op, ftype, rd, rn, rm, ra),
        FpSimdInst::FmovImm { ftype, rd, imm8 } => {
            let val = match ftype {
                FpType::S => u128::from(expand_imm_f32(imm8)),
                FpType::D => u128::from(expand_imm_f64(imm8)),
            };
            core.write_simd(rd, val);
        }
        FpSimdInst::FmovToGpr {
            is_64,
            hi_lane,
            rd,
            rn,
        } => execute_fmov_gpr(core, is_64, hi_lane, false, rd, rn),
        FpSimdInst::FmovFromGpr {
            is_64,
            hi_lane,
            rd,
            rn,
        } => execute_fmov_gpr(core, is_64, hi_lane, true, rd, rn),
        FpSimdInst::Fcmp {
            ftype,
            rn,
            rm,
            with_zero,
        } => execute_fcmp(core, ftype, rn, rm, with_zero),
        FpSimdInst::Fccmp {
            ftype,
            rn,
            rm,
            cond,
            nzcv,
        } => execute_fccmp(core, ftype, rn, rm, cond, nzcv),
        FpSimdInst::Fcsel {
            ftype,
            rd,
            rn,
            rm,
            cond,
        } => {
            let src = if cond_holds(core.ctx().pstate, cond) {
                core.read_simd(rn)
            } else {
                core.read_simd(rm)
            };
            let val = match ftype {
                FpType::S => u128::from(read_s_bits(src)),
                FpType::D => u128::from(read_d_bits(src)),
            };
            core.write_simd(rd, val);
        }
        FpSimdInst::IntToFp {
            int_64,
            signed,
            ftype,
            rd,
            rn,
        } => {
            let raw = core.read_gpr_or_zr(rn);
            let rmode = core.ctx().fpcr.rounding_mode();
            let val = match ftype {
                FpType::S => u128::from(softfloat::int_to_f32(raw, int_64, signed, rmode)),
                FpType::D => u128::from(softfloat::int_to_f64(raw, int_64, signed, rmode)),
            };
            core.write_simd(rd, val);
        }
        FpSimdInst::FpToInt {
            int_64,
            signed,
            round,
            ftype,
            rd,
            rn,
        } => {
            let rounded = round_f64_cvt(read_fp_as_f64(core, ftype, rn), round);
            core.write_gpr_or_zr(rd, fp_to_int_sat(rounded, int_64, signed));
        }
    }
    ExecStep::NextPc(GuestVAddr::new(pc.get().wrapping_add(4)))
}

fn execute_fmov_gpr(
    core: &mut InterpA64,
    is_64: bool,
    hi_lane: bool,
    from_gpr: bool,
    rd: u8,
    rn: u8,
) {
    if from_gpr {
        let raw = core.read_gpr_or_zr(rn);
        let val = if hi_lane {
            u128_from_le_u64_pair([read_d_bits(core.read_simd(rd)), raw])
        } else if is_64 {
            u128::from(raw)
        } else {
            u128::from(raw & 0xFFFF_FFFF)
        };
        core.write_simd(rd, val);
    } else {
        let v = core.read_simd(rn);
        let out = if hi_lane {
            u128_to_le_u64_pair(v)[1]
        } else if is_64 {
            read_d_bits(v)
        } else {
            u64::from(read_s_bits(v))
        };
        core.write_gpr_or_zr(rd, out);
    }
}

fn execute_fcmp(core: &mut InterpA64, ftype: FpType, rn: u8, rm: u8, with_zero: bool) {
    let lhs = read_fp_as_f64(core, ftype, rn);
    let rhs = if with_zero {
        0.0
    } else {
        read_fp_as_f64(core, ftype, rm)
    };
    let (n, z, c, v) = fp_compare_f64(lhs, rhs);
    let ctx = core.ctx_mut();
    ctx.pstate = ctx.pstate.with_nzcv(n, z, c, v);
}

fn execute_fccmp(core: &mut InterpA64, ftype: FpType, rn: u8, rm: u8, cond: u8, nzcv: u8) {
    let (n, z, c, v) = if cond_holds(core.ctx().pstate, cond) {
        fp_compare_f64(
            read_fp_as_f64(core, ftype, rn),
            read_fp_as_f64(core, ftype, rm),
        )
    } else {
        (
            (nzcv & 8) != 0,
            (nzcv & 4) != 0,
            (nzcv & 2) != 0,
            (nzcv & 1) != 0,
        )
    };
    let ctx = core.ctx_mut();
    ctx.pstate = ctx.pstate.with_nzcv(n, z, c, v);
}

fn frint_params(op: Fp1Op, rmode: FpRoundingMode) -> Option<(FrintMode, bool)> {
    match op {
        Fp1Op::RintN => Some((FrintMode::TieEven, false)),
        Fp1Op::RintP => Some((FrintMode::PlusInfinity, false)),
        Fp1Op::RintM => Some((FrintMode::MinusInfinity, false)),
        Fp1Op::RintZ => Some((FrintMode::Zero, false)),
        Fp1Op::RintA => Some((FrintMode::TieAway, false)),
        Fp1Op::RintX => Some((FrintMode::from(rmode), true)),
        Fp1Op::RintI => Some((FrintMode::from(rmode), false)),
        Fp1Op::Mov | Fp1Op::Abs | Fp1Op::Neg | Fp1Op::Sqrt | Fp1Op::CvtToS | Fp1Op::CvtToD => None,
    }
}

fn execute_fp1(core: &mut InterpA64, op: Fp1Op, ftype: FpType, rd: u8, rn: u8) {
    let fpcr = core.ctx().fpcr;
    let rmode = fpcr.rounding_mode();
    let dn = fpcr.dn();
    let src = core.read_simd(rn);
    let mut ioc = false;
    let mut inexact = false;
    let out = if let Some((mode, exact)) = frint_params(op, rmode) {
        match ftype {
            FpType::S => {
                let res = softfloat::frint_f32(read_s_bits(src), mode, dn, exact);
                ioc = res.ioc;
                inexact = res.ixc;
                u128::from(res.bits)
            }
            FpType::D => {
                let res = softfloat::frint_f64(read_d_bits(src), mode, dn, exact);
                ioc = res.ioc;
                inexact = res.ixc;
                u128::from(res.bits)
            }
        }
    } else {
        match ftype {
            FpType::S => {
                let bits = read_s_bits(src);
                match op {
                    Fp1Op::Abs => u128::from(bits & 0x7FFF_FFFF),
                    Fp1Op::Neg => u128::from(bits ^ 0x8000_0000),
                    Fp1Op::Sqrt => u128::from(softfloat::fsqrt_f32(bits, rmode, dn)),
                    Fp1Op::CvtToD => u128::from(softfloat::fcvt_f32_to_f64(bits, dn)),
                    Fp1Op::Mov
                    | Fp1Op::CvtToS
                    | Fp1Op::RintN
                    | Fp1Op::RintP
                    | Fp1Op::RintM
                    | Fp1Op::RintZ
                    | Fp1Op::RintA
                    | Fp1Op::RintX
                    | Fp1Op::RintI => u128::from(bits),
                }
            }
            FpType::D => {
                let bits = read_d_bits(src);
                match op {
                    Fp1Op::Abs => u128::from(bits & 0x7FFF_FFFF_FFFF_FFFF),
                    Fp1Op::Neg => u128::from(bits ^ 0x8000_0000_0000_0000),
                    Fp1Op::Sqrt => u128::from(softfloat::fsqrt_f64(bits, rmode, dn)),
                    Fp1Op::CvtToS => u128::from(softfloat::fcvt_f64_to_f32(bits, rmode, dn)),
                    Fp1Op::Mov
                    | Fp1Op::CvtToD
                    | Fp1Op::RintN
                    | Fp1Op::RintP
                    | Fp1Op::RintM
                    | Fp1Op::RintZ
                    | Fp1Op::RintA
                    | Fp1Op::RintX
                    | Fp1Op::RintI => u128::from(bits),
                }
            }
        }
    };
    if ioc {
        let ctx = core.ctx_mut();
        ctx.fpsr = Fpsr::new(ctx.fpsr.raw() | Fpsr::IOC_BIT);
    }
    if inexact {
        let ctx = core.ctx_mut();
        ctx.fpsr = Fpsr::new(ctx.fpsr.raw() | Fpsr::IXC_BIT);
    }
    core.write_simd(rd, out);
}

fn execute_fp2(core: &mut InterpA64, op: Fp2Op, ftype: FpType, rd: u8, rn: u8, rm: u8) {
    let fpcr = core.ctx().fpcr;
    let rmode = fpcr.rounding_mode();
    let dn = fpcr.dn();
    let out = match ftype {
        FpType::S => {
            let lhs = read_s_bits(core.read_simd(rn));
            let rhs = read_s_bits(core.read_simd(rm));
            let res = match op {
                Fp2Op::Mul => softfloat::fmul_f32(lhs, rhs, rmode, dn),
                Fp2Op::Div => softfloat::fdiv_f32(lhs, rhs, rmode, dn),
                Fp2Op::Add => softfloat::fadd_f32(lhs, rhs, rmode, dn),
                Fp2Op::Sub => softfloat::fsub_f32(lhs, rhs, rmode, dn),
                Fp2Op::Max => softfloat::fmax_f32(lhs, rhs, false, dn),
                Fp2Op::Min => softfloat::fmin_f32(lhs, rhs, false, dn),
                Fp2Op::MaxNm => softfloat::fmax_f32(lhs, rhs, true, dn),
                Fp2Op::MinNm => softfloat::fmin_f32(lhs, rhs, true, dn),
            };
            u128::from(res)
        }
        FpType::D => {
            let lhs = read_d_bits(core.read_simd(rn));
            let rhs = read_d_bits(core.read_simd(rm));
            let res = match op {
                Fp2Op::Mul => softfloat::fmul_f64(lhs, rhs, rmode, dn),
                Fp2Op::Div => softfloat::fdiv_f64(lhs, rhs, rmode, dn),
                Fp2Op::Add => softfloat::fadd_f64(lhs, rhs, rmode, dn),
                Fp2Op::Sub => softfloat::fsub_f64(lhs, rhs, rmode, dn),
                Fp2Op::Max => softfloat::fmax_f64(lhs, rhs, false, dn),
                Fp2Op::Min => softfloat::fmin_f64(lhs, rhs, false, dn),
                Fp2Op::MaxNm => softfloat::fmax_f64(lhs, rhs, true, dn),
                Fp2Op::MinNm => softfloat::fmin_f64(lhs, rhs, true, dn),
            };
            u128::from(res)
        }
    };
    core.write_simd(rd, out);
}

fn execute_fp3(core: &mut InterpA64, op: Fp3Op, ftype: FpType, rd: u8, rn: u8, rm: u8, ra: u8) {
    let fpcr = core.ctx().fpcr;
    let rmode = fpcr.rounding_mode();
    let dn = fpcr.dn();
    let out = match ftype {
        FpType::S => {
            let op_n = read_s_bits(core.read_simd(rn));
            let op_m = read_s_bits(core.read_simd(rm));
            let addend = read_s_bits(core.read_simd(ra));
            let res = match op {
                Fp3Op::Madd => softfloat::fma_f32(addend, op_n, op_m, rmode, dn),
                Fp3Op::Msub => softfloat::fma_f32(addend, op_n ^ 0x8000_0000, op_m, rmode, dn),
                Fp3Op::Nmadd => {
                    softfloat::fma_f32(addend ^ 0x8000_0000, op_n ^ 0x8000_0000, op_m, rmode, dn)
                }
                Fp3Op::Nmsub => softfloat::fma_f32(addend ^ 0x8000_0000, op_n, op_m, rmode, dn),
            };
            u128::from(res)
        }
        FpType::D => {
            let op_n = read_d_bits(core.read_simd(rn));
            let op_m = read_d_bits(core.read_simd(rm));
            let addend = read_d_bits(core.read_simd(ra));
            let res = match op {
                Fp3Op::Madd => softfloat::fma_f64(addend, op_n, op_m, rmode, dn),
                Fp3Op::Msub => {
                    softfloat::fma_f64(addend, op_n ^ 0x8000_0000_0000_0000, op_m, rmode, dn)
                }
                Fp3Op::Nmadd => softfloat::fma_f64(
                    addend ^ 0x8000_0000_0000_0000,
                    op_n ^ 0x8000_0000_0000_0000,
                    op_m,
                    rmode,
                    dn,
                ),
                Fp3Op::Nmsub => {
                    softfloat::fma_f64(addend ^ 0x8000_0000_0000_0000, op_n, op_m, rmode, dn)
                }
            };
            u128::from(res)
        }
    };
    core.write_simd(rd, out);
}

#[cfg(test)]
mod tests {
    use viberden_types::cpu::{Fpcr, Pstate};

    use super::*;
    use crate::decode::decode_a64;
    use crate::softfloat::{DEFAULT_NAN_F32, DEFAULT_NAN_F64};

    const PC0: GuestVAddr = GuestVAddr::new(0x0000_0008_0000_4000);

    fn run_one(core: &mut InterpA64, opcode: u32) {
        let decoded = decode_a64(opcode);
        assert!(
            matches!(decoded, DecodeOutcome::Decoded(DecodedInst::FpSimd(_))),
            "expected FpSimd decode for {opcode:#010x}, got {decoded:?}"
        );
        if let DecodeOutcome::Decoded(DecodedInst::FpSimd(inst)) = decoded {
            let step = execute(core, PC0, inst);
            assert_eq!(
                step,
                ExecStep::NextPc(GuestVAddr::new(PC0.get().wrapping_add(4)))
            );
        }
    }

    const fn enc_fp1(ftype: u32, opcode: u32, rn: u32, rd: u32) -> u32 {
        0x1E20_4000 | (ftype << 22) | (opcode << 15) | (rn << 5) | rd
    }

    const fn enc_fp2(ftype: u32, rm: u32, opcode: u32, rn: u32, rd: u32) -> u32 {
        0x1E20_0800 | (ftype << 22) | (rm << 16) | (opcode << 12) | (rn << 5) | rd
    }

    const fn enc_fp3(ftype: u32, o1: u32, rm: u32, o0: u32, ra: u32, rn: u32, rd: u32) -> u32 {
        0x1F00_0000
            | (ftype << 22)
            | (o1 << 21)
            | (rm << 16)
            | (o0 << 15)
            | (ra << 10)
            | (rn << 5)
            | rd
    }

    const fn enc_fmov_imm(ftype: u32, imm8: u32, rd: u32) -> u32 {
        0x1E20_1000 | (ftype << 22) | ((imm8 & 0xFF) << 13) | rd
    }

    const fn enc_conv(sf: u32, ftype: u32, rmode: u32, opcode: u32, rn: u32, rd: u32) -> u32 {
        0x1E20_0000 | (sf << 31) | (ftype << 22) | (rmode << 19) | (opcode << 16) | (rn << 5) | rd
    }

    const fn enc_fcmp(ftype: u32, rm: u32, rn: u32, opc2: u32) -> u32 {
        0x1E20_2000 | (ftype << 22) | (rm << 16) | (rn << 5) | opc2
    }

    const fn enc_fccmp(ftype: u32, rm: u32, cond: u32, rn: u32, op_e: u32, nzcv: u32) -> u32 {
        0x1E20_0400 | (ftype << 22) | (rm << 16) | (cond << 12) | (rn << 5) | (op_e << 4) | nzcv
    }

    const fn enc_fcsel(ftype: u32, rm: u32, cond: u32, rn: u32, rd: u32) -> u32 {
        0x1E20_0C00 | (ftype << 22) | (rm << 16) | (cond << 12) | (rn << 5) | rd
    }

    #[test]
    fn scalar_fmov_reg_imm_gpr_and_d1_lane() {
        let mut core = InterpA64::new();

        // FMOV imm8: +1.0 (0x70), -2.0 (0x80), +0.5 (0x60) in S and D
        run_one(&mut core, enc_fmov_imm(0, 0x70, 0));
        assert_eq!(core.ctx().v[0], u128::from(1.0f32.to_bits()));
        run_one(&mut core, enc_fmov_imm(0, 0x80, 1));
        assert_eq!(core.ctx().v[1], u128::from((-2.0f32).to_bits()));
        run_one(&mut core, enc_fmov_imm(1, 0x70, 2));
        assert_eq!(core.ctx().v[2], u128::from(1.0f64.to_bits()));
        run_one(&mut core, enc_fmov_imm(1, 0x80, 3));
        assert_eq!(core.ctx().v[3], u128::from((-2.0f64).to_bits()));

        // FMOV reg preserves raw bits (including custom NaN) and zeroes upper bits
        core.ctx_mut().v[4] = u128::MAX;
        core.ctx_mut().v[5] = 0xDEAD_BEEF_7FC1_2345;
        run_one(&mut core, enc_fp1(0, 0, 5, 4)); // FMOV S4, S5
        assert_eq!(core.ctx().v[4], 0x7FC1_2345);
        core.ctx_mut().v[4] = u128::MAX;
        run_one(&mut core, enc_fp1(1, 0, 5, 4)); // FMOV D4, D5
        assert_eq!(core.ctx().v[4], 0xDEAD_BEEF_7FC1_2345);

        // FMOV GPR <-> FP (32-bit, 64-bit, and D[1] high lane)
        core.ctx_mut().x[1] = 0xAAAA_BBBB_3F80_0000;
        core.ctx_mut().v[6] = u128::MAX;
        run_one(&mut core, enc_conv(0, 0, 0, 7, 1, 6)); // FMOV S6, W1
        assert_eq!(core.ctx().v[6], 0x3F80_0000);
        run_one(&mut core, enc_conv(0, 0, 0, 6, 6, 2)); // FMOV W2, S6
        assert_eq!(core.ctx().x[2], 0x3F80_0000);

        core.ctx_mut().x[3] = 0x4009_21FB_5444_2D18;
        core.ctx_mut().v[7] = u128::MAX;
        run_one(&mut core, enc_conv(1, 1, 0, 7, 3, 7)); // FMOV D7, X3
        assert_eq!(core.ctx().v[7], 0x4009_21FB_5444_2D18);
        run_one(&mut core, enc_conv(1, 1, 0, 6, 7, 4)); // FMOV X4, D7
        assert_eq!(core.ctx().x[4], 0x4009_21FB_5444_2D18);

        // FMOV V7.D[1], X5 preserves low 64 bits; FMOV X6, V7.D[1] extracts high 64 bits
        core.ctx_mut().x[5] = 0x1122_3344_5566_7788;
        run_one(&mut core, enc_conv(1, 2, 1, 7, 5, 7)); // FMOV V7.D[1], X5
        assert_eq!(
            core.ctx().v[7],
            u128_from_le_u64_pair([0x4009_21FB_5444_2D18, 0x1122_3344_5566_7788])
        );
        run_one(&mut core, enc_conv(1, 2, 1, 6, 7, 6)); // FMOV X6, V7.D[1]
        assert_eq!(core.ctx().x[6], 0x1122_3344_5566_7788);
    }

    #[test]
    fn scalar_fp_1src_ops_rounding_and_fcvt() {
        let mut core = InterpA64::new();

        // FABS / FNEG on S and D (bit-level sign manipulation)
        core.ctx_mut().v[0] = u128::from((-3.5f32).to_bits());
        run_one(&mut core, enc_fp1(0, 1, 0, 1)); // FABS S1, S0
        assert_eq!(core.ctx().v[1], u128::from(3.5f32.to_bits()));
        run_one(&mut core, enc_fp1(0, 2, 1, 2)); // FNEG S2, S1
        assert_eq!(core.ctx().v[2], u128::from((-3.5f32).to_bits()));

        core.ctx_mut().v[0] = u128::from((-7.25f64).to_bits());
        run_one(&mut core, enc_fp1(1, 1, 0, 1)); // FABS D1, D0
        assert_eq!(core.ctx().v[1], u128::from(7.25f64.to_bits()));
        run_one(&mut core, enc_fp1(1, 2, 1, 2)); // FNEG D2, D1
        assert_eq!(core.ctx().v[2], u128::from((-7.25f64).to_bits()));

        // FSQRT (+9.0 -> 3.0; -1.0 -> default NaN)
        core.ctx_mut().v[0] = u128::from(9.0f32.to_bits());
        run_one(&mut core, enc_fp1(0, 3, 0, 1));
        assert_eq!(core.ctx().v[1], u128::from(3.0f32.to_bits()));
        core.ctx_mut().v[0] = u128::from((-1.0f32).to_bits());
        run_one(&mut core, enc_fp1(0, 3, 0, 1));
        assert_eq!(core.ctx().v[1], u128::from(DEFAULT_NAN_F32));

        core.ctx_mut().v[0] = u128::from(16.0f64.to_bits());
        run_one(&mut core, enc_fp1(1, 3, 0, 1));
        assert_eq!(core.ctx().v[1], u128::from(4.0f64.to_bits()));
        core.ctx_mut().v[0] = u128::from((-1.0f64).to_bits());
        run_one(&mut core, enc_fp1(1, 3, 0, 1));
        assert_eq!(core.ctx().v[1], u128::from(DEFAULT_NAN_F64));

        // FCVT S <-> D
        core.ctx_mut().v[0] = u128::from(1.5f32.to_bits());
        run_one(&mut core, enc_fp1(0, 5, 0, 1)); // FCVT D1, S0
        assert_eq!(core.ctx().v[1], u128::from(1.5f64.to_bits()));
        core.ctx_mut().v[1] = u128::from((-2.25f64).to_bits());
        run_one(&mut core, enc_fp1(1, 4, 1, 2)); // FCVT S2, D1
        assert_eq!(core.ctx().v[2], u128::from((-2.25f32).to_bits()));

        // FRINT{N,P,M,Z,A} on 2.5 and -2.5 (S & D)
        core.ctx_mut().v[0] = u128::from(2.5f32.to_bits());
        for (opc, want) in [
            (8u32, 2.0f32), // FRINTN (tie even)
            (9, 3.0f32),    // FRINTP (ceil)
            (10, 2.0f32),   // FRINTM (floor)
            (11, 2.0f32),   // FRINTZ (trunc)
            (12, 3.0f32),   // FRINTA (tie away)
        ] {
            run_one(&mut core, enc_fp1(0, opc, 0, 1));
            assert_eq!(core.ctx().v[1], u128::from(want.to_bits()));
        }
        core.ctx_mut().v[0] = u128::from((-2.5f64).to_bits());
        for (opc, want) in [
            (8u32, -2.0f64), // FRINTN
            (9, -2.0f64),    // FRINTP
            (10, -3.0f64),   // FRINTM
            (11, -2.0f64),   // FRINTZ
            (12, -3.0f64),   // FRINTA
        ] {
            run_one(&mut core, enc_fp1(1, opc, 0, 1));
            assert_eq!(core.ctx().v[1], u128::from(want.to_bits()));
        }

        // FRINTI respects FPCR.RMode (all 4 modes, both S and D)
        for (fpcr_raw, want_s, want_d) in [
            (0x0000_0000u32, -2.0f32, -2.0f64), // TieEven
            (0x0040_0000, -2.0f32, -2.0f64),    // PlusInfinity
            (0x0080_0000, -3.0f32, -3.0f64),    // MinusInfinity
            (0x00C0_0000, -2.0f32, -2.0f64),    // Zero
        ] {
            core.ctx_mut().fpcr = Fpcr::new(fpcr_raw);
            core.ctx_mut().v[0] = u128::from((-2.5f32).to_bits());
            run_one(&mut core, enc_fp1(0, 15, 0, 1));
            assert_eq!(core.ctx().v[1], u128::from(want_s.to_bits()));
            core.ctx_mut().v[0] = u128::from((-2.5f64).to_bits());
            run_one(&mut core, enc_fp1(1, 15, 0, 1));
            assert_eq!(core.ctx().v[1], u128::from(want_d.to_bits()));
        }
        // Distinguish TieEven vs PlusInfinity vs Zero on +2.3
        core.ctx_mut().fpcr = Fpcr::new(0x0040_0000); // PlusInfinity
        core.ctx_mut().v[0] = u128::from(2.3f32.to_bits());
        run_one(&mut core, enc_fp1(0, 15, 0, 1));
        assert_eq!(core.ctx().v[1], u128::from(3.0f32.to_bits()));
        core.ctx_mut().v[0] = u128::from(2.3f64.to_bits());
        run_one(&mut core, enc_fp1(1, 15, 0, 1));
        assert_eq!(core.ctx().v[1], u128::from(3.0f64.to_bits()));
        core.ctx_mut().fpcr = Fpcr::new(0x00C0_0000); // Zero
        core.ctx_mut().v[0] = u128::from(2.7f32.to_bits());
        run_one(&mut core, enc_fp1(0, 15, 0, 1));
        assert_eq!(core.ctx().v[1], u128::from(2.0f32.to_bits()));
        core.ctx_mut().v[0] = u128::from(2.7f64.to_bits());
        run_one(&mut core, enc_fp1(1, 15, 0, 1));
        assert_eq!(core.ctx().v[1], u128::from(2.0f64.to_bits()));
    }

    #[test]
    fn scalar_fp_2src_3src_cmp_and_csel() {
        let mut core = InterpA64::new();

        // 2-source S & D: MUL, DIV, ADD, SUB, MAX, MIN, MAXNM, MINNM
        core.ctx_mut().v[1] = u128::from(6.0f32.to_bits());
        core.ctx_mut().v[2] = u128::from(2.0f32.to_bits());
        for (opc, want) in [
            (0u32, 12.0f32),
            (1, 3.0f32),
            (2, 8.0f32),
            (3, 4.0f32),
            (4, 6.0f32),
            (5, 2.0f32),
            (6, 6.0f32),
            (7, 2.0f32),
        ] {
            run_one(&mut core, enc_fp2(0, 2, opc, 1, 0));
            assert_eq!(core.ctx().v[0], u128::from(want.to_bits()));
        }
        core.ctx_mut().v[1] = u128::from(6.0f64.to_bits());
        core.ctx_mut().v[2] = u128::from(2.0f64.to_bits());
        for (opc, want) in [
            (0u32, 12.0f64),
            (1, 3.0f64),
            (2, 8.0f64),
            (3, 4.0f64),
            (4, 6.0f64),
            (5, 2.0f64),
            (6, 6.0f64),
            (7, 2.0f64),
        ] {
            run_one(&mut core, enc_fp2(1, 2, opc, 1, 0));
            assert_eq!(core.ctx().v[0], u128::from(want.to_bits()));
        }

        // FMAX/FMIN/FMAXNM/FMINNM with NaN and signed zeros (-0.0 vs +0.0)
        core.ctx_mut().v[1] = u128::from((-0.0f64).to_bits());
        core.ctx_mut().v[2] = u128::from(0.0f64.to_bits());
        run_one(&mut core, enc_fp2(1, 2, 4, 1, 0)); // FMAX(-0.0, +0.0) -> +0.0
        assert_eq!(core.ctx().v[0], u128::from(0.0f64.to_bits()));
        run_one(&mut core, enc_fp2(1, 2, 5, 1, 0)); // FMIN(-0.0, +0.0) -> -0.0
        assert_eq!(core.ctx().v[0], u128::from((-0.0f64).to_bits()));
        core.ctx_mut().v[2] = u128::from((-0.0f64).to_bits());
        run_one(&mut core, enc_fp2(1, 2, 4, 1, 0)); // FMAX(-0.0, -0.0) -> -0.0
        assert_eq!(core.ctx().v[0], u128::from((-0.0f64).to_bits()));
        core.ctx_mut().v[1] = u128::from(0.0f64.to_bits());
        core.ctx_mut().v[2] = u128::from(0.0f64.to_bits());
        run_one(&mut core, enc_fp2(1, 2, 5, 1, 0)); // FMIN(+0.0, +0.0) -> +0.0
        assert_eq!(core.ctx().v[0], u128::from(0.0f64.to_bits()));

        let nan_d = u128::from(DEFAULT_NAN_F64);
        core.ctx_mut().v[1] = nan_d;
        core.ctx_mut().v[2] = u128::from(5.0f64.to_bits());
        run_one(&mut core, enc_fp2(1, 2, 4, 1, 0)); // FMAX(NaN, 5) -> NaN
        assert_eq!(core.ctx().v[0], nan_d);
        run_one(&mut core, enc_fp2(1, 2, 5, 1, 0)); // FMIN(NaN, 5) -> NaN
        assert_eq!(core.ctx().v[0], nan_d);
        run_one(&mut core, enc_fp2(1, 2, 6, 1, 0)); // FMAXNM(NaN, 5) -> 5
        assert_eq!(core.ctx().v[0], u128::from(5.0f64.to_bits()));
        run_one(&mut core, enc_fp2(1, 2, 7, 1, 0)); // FMINNM(NaN, 5) -> 5
        assert_eq!(core.ctx().v[0], u128::from(5.0f64.to_bits()));
        // Reversed operand order (5, NaN) and (NaN, NaN)
        run_one(&mut core, enc_fp2(1, 1, 4, 2, 0)); // FMAX(5, NaN) -> NaN
        assert_eq!(core.ctx().v[0], nan_d);
        run_one(&mut core, enc_fp2(1, 1, 5, 2, 0)); // FMIN(5, NaN) -> NaN
        assert_eq!(core.ctx().v[0], nan_d);
        run_one(&mut core, enc_fp2(1, 1, 6, 2, 0)); // FMAXNM(5, NaN) -> 5
        assert_eq!(core.ctx().v[0], u128::from(5.0f64.to_bits()));
        run_one(&mut core, enc_fp2(1, 1, 7, 2, 0)); // FMINNM(5, NaN) -> 5
        assert_eq!(core.ctx().v[0], u128::from(5.0f64.to_bits()));
        run_one(&mut core, enc_fp2(1, 1, 6, 1, 0)); // FMAXNM(NaN, NaN) -> NaN
        assert_eq!(core.ctx().v[0], nan_d);
        run_one(&mut core, enc_fp2(1, 1, 7, 1, 0)); // FMINNM(NaN, NaN) -> NaN
        assert_eq!(core.ctx().v[0], nan_d);
    }

    #[test]
    fn scalar_fp_3src_cmp_and_csel() {
        let mut core = InterpA64::new();

        // 3-source S & D: FMADD, FMSUB, FNMADD, FNMSUB with ra=10, rn=3, rm=4
        core.ctx_mut().v[1] = u128::from(3.0f32.to_bits());
        core.ctx_mut().v[2] = u128::from(4.0f32.to_bits());
        core.ctx_mut().v[3] = u128::from(10.0f32.to_bits());
        for (o1, o0, want) in [
            (0u32, 0u32, 22.0f32), // 10 + 3*4
            (0, 1, -2.0f32),       // 10 - 3*4
            (1, 0, -22.0f32),      // -10 - 3*4
            (1, 1, 2.0f32),        // -10 + 3*4
        ] {
            run_one(&mut core, enc_fp3(0, o1, 2, o0, 3, 1, 0));
            assert_eq!(core.ctx().v[0], u128::from(want.to_bits()));
        }
        core.ctx_mut().v[1] = u128::from(3.0f64.to_bits());
        core.ctx_mut().v[2] = u128::from(4.0f64.to_bits());
        core.ctx_mut().v[3] = u128::from(10.0f64.to_bits());
        for (o1, o0, want) in [
            (0u32, 0u32, 22.0f64),
            (0, 1, -2.0f64),
            (1, 0, -22.0f64),
            (1, 1, 2.0f64),
        ] {
            run_one(&mut core, enc_fp3(1, o1, 2, o0, 3, 1, 0));
            assert_eq!(core.ctx().v[0], u128::from(want.to_bits()));
        }

        // FCMP / FCMPE (lt, eq, gt, nan, #0.0) in S and D
        core.ctx_mut().v[1] = u128::from(1.0f32.to_bits());
        core.ctx_mut().v[2] = u128::from(2.0f32.to_bits());
        run_one(&mut core, enc_fcmp(0, 2, 1, 0)); // 1 < 2 -> N=1,Z=0,C=0,V=0
        assert_eq!(core.ctx().pstate.nzcv_bits(), Pstate::N_BIT);
        run_one(&mut core, enc_fcmp(0, 1, 2, 0x10)); // FCMPE 2 > 1 -> C=1
        assert_eq!(core.ctx().pstate.nzcv_bits(), Pstate::C_BIT);
        run_one(&mut core, enc_fcmp(0, 1, 1, 0)); // 1 == 1 -> Z=1,C=1
        assert_eq!(core.ctx().pstate.nzcv_bits(), Pstate::Z_BIT | Pstate::C_BIT);
        core.ctx_mut().v[1] = u128::from((-0.0f32).to_bits());
        run_one(&mut core, enc_fcmp(0, 0, 1, 0x08)); // -0.0 == #0.0 -> Z=1,C=1
        assert_eq!(core.ctx().pstate.nzcv_bits(), Pstate::Z_BIT | Pstate::C_BIT);
        core.ctx_mut().v[1] = u128::from(DEFAULT_NAN_F64);
        run_one(&mut core, enc_fcmp(1, 0, 1, 0x18)); // NaN vs #0.0 -> C=1,V=1
        assert_eq!(core.ctx().pstate.nzcv_bits(), Pstate::C_BIT | Pstate::V_BIT);

        // FCCMP: cond true executes compare; cond false loads nzcv imm4
        core.ctx_mut().v[1] = u128::from(5.0f64.to_bits());
        core.ctx_mut().v[2] = u128::from(5.0f64.to_bits());
        core.ctx_mut().pstate = Pstate::default().with_nzcv(false, false, false, false);
        run_one(&mut core, enc_fccmp(1, 2, 0x0, 1, 0, 0b1001)); // EQ false -> N=1,V=1
        assert_eq!(core.ctx().pstate.nzcv_bits(), Pstate::N_BIT | Pstate::V_BIT);
        run_one(&mut core, enc_fccmp(1, 2, 0x1, 1, 1, 0b0000)); // NE true -> 5==5 -> Z=1,C=1
        assert_eq!(core.ctx().pstate.nzcv_bits(), Pstate::Z_BIT | Pstate::C_BIT);
        core.ctx_mut().v[1] = u128::from(1.0f32.to_bits());
        core.ctx_mut().v[2] = u128::from(2.0f32.to_bits());
        run_one(&mut core, enc_fccmp(0, 2, 0x0, 1, 0, 0b0110)); // EQ true -> 1<2 -> N=1
        assert_eq!(core.ctx().pstate.nzcv_bits(), Pstate::N_BIT);

        // FCSEL S & D
        core.ctx_mut().v[1] = 0xFFFF_FFFF_1111_2222;
        core.ctx_mut().v[2] = 0xEEEE_DDDD_3333_4444;
        core.ctx_mut().pstate = Pstate::default().with_nzcv(false, true, false, false); // Z=1
        run_one(&mut core, enc_fcsel(0, 2, 0x0, 1, 0)); // EQ -> S1
        assert_eq!(core.ctx().v[0], 0x1111_2222);
        run_one(&mut core, enc_fcsel(1, 2, 0x1, 1, 0)); // NE -> D2
        assert_eq!(core.ctx().v[0], 0xEEEE_DDDD_3333_4444);
    }

    #[test]
    fn scalar_fp_int_conversions_and_decode_boundaries() {
        let mut core = InterpA64::new();

        // SCVTF / UCVTF across 32/64 int -> S/D
        core.ctx_mut().x[1] = (-42i64).cast_unsigned();
        run_one(&mut core, enc_conv(0, 0, 0, 2, 1, 0)); // SCVTF S0, W1
        assert_eq!(core.ctx().v[0], u128::from((-42.0f32).to_bits()));
        run_one(&mut core, enc_conv(1, 0, 0, 2, 1, 0)); // SCVTF S0, X1
        assert_eq!(core.ctx().v[0], u128::from((-42.0f32).to_bits()));
        run_one(&mut core, enc_conv(0, 1, 0, 2, 1, 0)); // SCVTF D0, W1
        assert_eq!(core.ctx().v[0], u128::from((-42.0f64).to_bits()));
        run_one(&mut core, enc_conv(1, 1, 0, 2, 1, 0)); // SCVTF D0, X1
        assert_eq!(core.ctx().v[0], u128::from((-42.0f64).to_bits()));

        core.ctx_mut().x[2] = 100;
        run_one(&mut core, enc_conv(0, 0, 0, 3, 2, 0)); // UCVTF S0, W2
        assert_eq!(core.ctx().v[0], u128::from(100.0f32.to_bits()));
        run_one(&mut core, enc_conv(1, 0, 0, 3, 2, 0)); // UCVTF S0, X2
        assert_eq!(core.ctx().v[0], u128::from(100.0f32.to_bits()));
        run_one(&mut core, enc_conv(0, 1, 0, 3, 2, 0)); // UCVTF D0, W2
        assert_eq!(core.ctx().v[0], u128::from(100.0f64.to_bits()));
        run_one(&mut core, enc_conv(1, 1, 0, 3, 2, 0)); // UCVTF D0, X2
        assert_eq!(core.ctx().v[0], u128::from(100.0f64.to_bits()));

        // FCVT{N,P,M,Z,A}{S,U} on -2.5 (S & D)
        core.ctx_mut().v[0] = u128::from((-2.5f32).to_bits());
        run_one(&mut core, enc_conv(1, 0, 0, 0, 0, 3)); // FCVTNS X3, S0 -> -2
        assert_eq!(core.ctx().x[3], (-2i64).cast_unsigned());
        run_one(&mut core, enc_conv(1, 0, 1, 0, 0, 3)); // FCVTPS X3, S0 -> -2
        assert_eq!(core.ctx().x[3], (-2i64).cast_unsigned());
        run_one(&mut core, enc_conv(1, 0, 2, 0, 0, 3)); // FCVTMS X3, S0 -> -3
        assert_eq!(core.ctx().x[3], (-3i64).cast_unsigned());
        run_one(&mut core, enc_conv(1, 0, 3, 0, 0, 3)); // FCVTZS X3, S0 -> -2
        assert_eq!(core.ctx().x[3], (-2i64).cast_unsigned());
        run_one(&mut core, enc_conv(1, 0, 0, 4, 0, 3)); // FCVTAS X3, S0 -> -3
        assert_eq!(core.ctx().x[3], (-3i64).cast_unsigned());
        run_one(&mut core, enc_conv(0, 0, 3, 0, 0, 3)); // FCVTZS W3, S0 -> -2u32
        assert_eq!(core.ctx().x[3], u64::from((-2i32).cast_unsigned()));
        run_one(&mut core, enc_conv(0, 0, 3, 1, 0, 3)); // FCVTZU W3, S0 -> 0 (sat)
        assert_eq!(core.ctx().x[3], 0);

        // Saturation & NaN -> 0 on D
        core.ctx_mut().v[0] = u128::from(f64::INFINITY.to_bits());
        run_one(&mut core, enc_conv(1, 1, 3, 0, 0, 4)); // FCVTZS X4, D0 -> i64::MAX
        assert_eq!(core.ctx().x[4], i64::MAX.cast_unsigned());
        run_one(&mut core, enc_conv(1, 1, 3, 1, 0, 4)); // FCVTZU X4, D0 -> u64::MAX
        assert_eq!(core.ctx().x[4], u64::MAX);
        core.ctx_mut().v[0] = u128::from(DEFAULT_NAN_F64);
        run_one(&mut core, enc_conv(1, 1, 3, 0, 0, 4)); // FCVTZS NaN -> 0
        assert_eq!(core.ctx().x[4], 0);

        // Decode classification: Undefined vs Unsupported
        assert_eq!(decode_a64(enc_fp1(2, 0, 0, 0)), DecodeOutcome::Undefined); // ftype=10
        assert_eq!(decode_a64(enc_fp1(3, 0, 0, 0)), DecodeOutcome::Unsupported); // ftype=11 (H)
        assert_eq!(decode_a64(enc_fp1(0, 4, 0, 0)), DecodeOutcome::Undefined); // FCVT S->S
        assert_eq!(decode_a64(enc_fp1(1, 5, 0, 0)), DecodeOutcome::Undefined); // FCVT D->D
        assert_eq!(decode_a64(enc_fp1(0, 7, 0, 0)), DecodeOutcome::Unsupported); // FCVT S->H
        assert_eq!(decode_a64(enc_fp1(0, 13, 0, 0)), DecodeOutcome::Undefined);
        assert_eq!(
            decode_a64(enc_fp2(0, 0, 8, 0, 0)),
            DecodeOutcome::Unsupported
        ); // FNMUL
        assert_eq!(decode_a64(enc_fp2(0, 0, 9, 0, 0)), DecodeOutcome::Undefined);
        assert_eq!(
            decode_a64(enc_conv(0, 1, 0, 6, 0, 0)),
            DecodeOutcome::Undefined
        ); // bad FMOV
        assert_eq!(
            decode_a64(enc_conv(0, 3, 0, 6, 0, 0)),
            DecodeOutcome::Unsupported
        ); // FMOV H
        assert_eq!(
            decode_a64(enc_conv(0, 0, 1, 2, 0, 0)),
            DecodeOutcome::Undefined
        ); // bad SCVTF
        assert_eq!(decode_a64(0x9E20_0800), DecodeOutcome::Undefined); // sf=1 on 2src
        assert_eq!(
            decode_a64(0x1E20_0000 | 0x0000_0400 | (2 << 22)),
            DecodeOutcome::Undefined
        );
        assert_eq!(decode_a64(0x1E20_1020), DecodeOutcome::Undefined); // FMOV imm with Rn != 0
        assert_eq!(decode_a64(0x1E20_2001), DecodeOutcome::Undefined); // FCMP with bits[2:0] != 0
        assert_eq!(decode_a64(0x1F80_0000), DecodeOutcome::Undefined); // 3src ftype=10
    }

    #[test]
    fn scalar_fp_mutation_boundaries() {
        let mut core = InterpA64::new();

        // decode_fp_int_conv FMOV guard: H-to-GPR, GPR-to-H, FJCVTZS, and undefined rmode=11/opc=111
        assert_eq!(
            decode_a64(enc_conv(0, 3, 0, 7, 0, 0)),
            DecodeOutcome::Unsupported
        );
        assert_eq!(
            decode_a64(enc_conv(0, 1, 3, 6, 0, 0)),
            DecodeOutcome::Unsupported
        );
        assert_eq!(
            decode_a64(enc_conv(0, 1, 3, 7, 0, 0)),
            DecodeOutcome::Undefined
        );

        // FCVTPS / FCVTPU distinguish PlusInf from TieEven/Zero on +2.1
        core.ctx_mut().v[0] = u128::from(2.1f32.to_bits());
        run_one(&mut core, enc_conv(1, 0, 1, 0, 0, 3)); // FCVTPS X3, S0 -> 3
        assert_eq!(core.ctx().x[3], 3);
        run_one(&mut core, enc_conv(0, 0, 1, 1, 0, 4)); // FCVTPU W4, S0 -> 3
        assert_eq!(core.ctx().x[4], 3);

        // FCMP #0.0 with non-zero V0 verifies with_zero ignores Rm=0
        core.ctx_mut().v[0] = u128::from(99.0f32.to_bits());
        core.ctx_mut().v[1] = u128::from(1.0f32.to_bits());
        run_one(&mut core, enc_fcmp(0, 0, 1, 0b1000)); // FCMP S1, #0.0 -> Greater (C=1)
        assert_eq!(
            core.ctx().pstate,
            Pstate::new(0).with_nzcv(false, false, true, false)
        );

        // FMAX/FMIN ordering with zeros, reversed signed zeros, and a < b
        for (a, b, want_max, want_min) in [
            (5.0f64, 0.0f64, 5.0f64, 0.0f64),
            (0.0f64, 5.0f64, 5.0f64, 0.0f64),
            (-5.0f64, 0.0f64, 0.0f64, -5.0f64),
            (0.0f64, -5.0f64, 0.0f64, -5.0f64),
            (0.0f64, -0.0f64, 0.0f64, -0.0f64),
            (2.0f64, 6.0f64, 6.0f64, 2.0f64),
        ] {
            core.ctx_mut().v[1] = u128::from(a.to_bits());
            core.ctx_mut().v[2] = u128::from(b.to_bits());
            run_one(&mut core, enc_fp2(1, 2, 4, 1, 0));
            assert_eq!(core.ctx().v[0], u128::from(want_max.to_bits()));
            run_one(&mut core, enc_fp2(1, 2, 5, 1, 0));
            assert_eq!(core.ctx().v[0], u128::from(want_min.to_bits()));
        }

        // FCCMP with false cond (EQ when Z=0): isolate N(8), Z(4), C(2), V(1) bits
        for (nzcv, want) in [
            (0b0000u32, (false, false, false, false)),
            (0b1000, (true, false, false, false)),
            (0b0001, (false, false, false, true)),
            (0b0110, (false, true, true, false)),
        ] {
            core.ctx_mut().pstate = Pstate::new(0); // Z=0 -> EQ false
            run_one(&mut core, enc_fccmp(0, 2, 0x0, 1, 0, nzcv));
            assert_eq!(
                core.ctx().pstate,
                Pstate::new(0).with_nzcv(want.0, want.1, want.2, want.3)
            );
        }

        // FNEG on negative inputs clears the sign bit (kills ^ -> |)
        core.ctx_mut().v[0] = u128::from((-3.5f32).to_bits());
        run_one(&mut core, enc_fp1(0, 2, 0, 1)); // FNEG S1, S0
        assert_eq!(core.ctx().v[1], u128::from(3.5f32.to_bits()));
        core.ctx_mut().v[0] = u128::from((-7.25f64).to_bits());
        run_one(&mut core, enc_fp1(1, 2, 0, 1)); // FNEG D1, D0
        assert_eq!(core.ctx().v[1], u128::from(7.25f64.to_bits()));
    }

    #[test]
    fn scalar_fp_rmode_and_dn_repros() {
        let mut core = InterpA64::new();

        // Exact repros: FADD S0, S1, S2 with FPCR=+inf, DN=0 payload, DN=1 canonical
        core.ctx_mut().fpcr = Fpcr::new(0x0040_0000); // PlusInfinity
        core.ctx_mut().v[1] = 0x3F80_0000; // 1.0f32
        core.ctx_mut().v[2] = 0x3380_0000; // 2^-24
        run_one(&mut core, enc_fp2(0, 2, 2, 1, 0));
        assert_eq!(core.ctx().v[0], 0x3F80_0001);

        core.ctx_mut().fpcr = Fpcr::new(0); // DN=0
        core.ctx_mut().v[1] = 0x7FC1_2345;
        core.ctx_mut().v[2] = 0x3F80_0000;
        run_one(&mut core, enc_fp2(0, 2, 2, 1, 0));
        assert_eq!(core.ctx().v[0], 0x7FC1_2345);

        core.ctx_mut().fpcr = Fpcr::new(Fpcr::DN_BIT); // DN=1
        run_one(&mut core, enc_fp2(0, 2, 2, 1, 0));
        assert_eq!(core.ctx().v[0], u128::from(DEFAULT_NAN_F32));

        // All 4 RMode values across FADD, FSUB, FMUL, FDIV, FSQRT, FMADD, FCVT, SCVTF, UCVTF
        let modes = [
            0x0000_0000u32, // TieEven
            0x0040_0000,    // PlusInfinity
            0x0080_0000,    // MinusInfinity
            0x00C0_0000,    // Zero
        ];
        // FADD: 1.0 + 2^-24 (tie to even -> 0x3F80_0000; +inf -> 0x3F80_0001)
        let add_want = [0x3F80_0000u128, 0x3F80_0001, 0x3F80_0000, 0x3F80_0000];
        // FSUB: -1.0 - 2^-24 (tie to even -> 0xBF80_0000; -inf -> 0xBF80_0001)
        let sub_want = [0xBF80_0000u128, 0xBF80_0000, 0xBF80_0001, 0xBF80_0000];
        // FMUL: (1 + 2^-23) * (1 + 2^-23) = 1 + 2^-22 + 2^-46 -> +inf bumps to 0x3F80_0003
        let mul_want = [0x3F80_0002u128, 0x3F80_0003, 0x3F80_0002, 0x3F80_0002];
        // FDIV: 1.0 / 3.0 -> RN=0x3EAA_AAAB, RP=0x3EAA_AAAB, RM=0x3EAA_AAAA, RZ=0x3EAA_AAAA
        let div_want = [0x3EAA_AAABu128, 0x3EAA_AAAB, 0x3EAA_AAAA, 0x3EAA_AAAA];
        // FSQRT: sqrt(2.0) -> RN=0x3FB504F3, RP=0x3FB504F4, RM=0x3FB504F3, RZ=0x3FB504F3
        let sqrt_want = [0x3FB5_04F3u128, 0x3FB5_04F4, 0x3FB5_04F3, 0x3FB5_04F3];
        // FMADD: 1.0 + 2^-12 * 2^-12 = 1.0 + 2^-24
        let fma_want = [0x3F80_0000u128, 0x3F80_0001, 0x3F80_0000, 0x3F80_0000];
        // FCVT S<-D: (1.0 + 2^-24) in f64 -> f32
        let cvt_want = [0x3F80_0000u128, 0x3F80_0001, 0x3F80_0000, 0x3F80_0000];
        // SCVTF/UCVTF: 0x0100_0001 (2^24 + 1) -> f32 (tie to even -> 0x4B80_0000; +inf -> 0x4B80_0001)
        let icvt_want = [0x4B80_0000u128, 0x4B80_0001, 0x4B80_0000, 0x4B80_0000];

        for i in 0..4 {
            core.ctx_mut().fpcr = Fpcr::new(modes[i]);
            core.ctx_mut().v[1] = 0x3F80_0000;
            core.ctx_mut().v[2] = 0x3380_0000;
            run_one(&mut core, enc_fp2(0, 2, 2, 1, 0));
            assert_eq!(core.ctx().v[0], add_want[i]);

            core.ctx_mut().v[1] = 0xBF80_0000;
            run_one(&mut core, enc_fp2(0, 2, 3, 1, 0));
            assert_eq!(core.ctx().v[0], sub_want[i]);

            core.ctx_mut().v[1] = 0x3F80_0001;
            core.ctx_mut().v[2] = 0x3F80_0001;
            run_one(&mut core, enc_fp2(0, 2, 0, 1, 0));
            assert_eq!(core.ctx().v[0], mul_want[i]);

            core.ctx_mut().v[1] = u128::from(1.0f32.to_bits());
            core.ctx_mut().v[2] = u128::from(3.0f32.to_bits());
            run_one(&mut core, enc_fp2(0, 2, 1, 1, 0));
            assert_eq!(core.ctx().v[0], div_want[i]);

            core.ctx_mut().v[1] = u128::from(2.0f32.to_bits());
            run_one(&mut core, enc_fp1(0, 3, 1, 0));
            assert_eq!(core.ctx().v[0], sqrt_want[i]);

            core.ctx_mut().v[1] = u128::from(f32::from_bits(0x3980_0000).to_bits()); // 2^-12
            core.ctx_mut().v[2] = u128::from(f32::from_bits(0x3980_0000).to_bits());
            core.ctx_mut().v[3] = 0x3F80_0000;
            run_one(&mut core, enc_fp3(0, 0, 2, 0, 3, 1, 0));
            assert_eq!(core.ctx().v[0], fma_want[i]);

            core.ctx_mut().v[1] =
                u128::from((1.0f64 + f64::from_bits(0x3E70_0000_0000_0000)).to_bits());
            run_one(&mut core, enc_fp1(1, 4, 1, 0));
            assert_eq!(core.ctx().v[0], cvt_want[i]);

            core.ctx_mut().x[1] = 0x0100_0001;
            run_one(&mut core, enc_conv(0, 0, 0, 2, 1, 0)); // SCVTF S0, W1
            assert_eq!(core.ctx().v[0], icvt_want[i]);
            run_one(&mut core, enc_conv(1, 0, 0, 3, 1, 0)); // UCVTF S0, X1
            assert_eq!(core.ctx().v[0], icvt_want[i]);
        }
    }

    #[test]
    fn scalar_fp_maxnm_minnm_snan_vs_qnan_d47() {
        let mut core = InterpA64::new();
        let snan_s = 0x7F80_0123u128;
        let qnan_s = 0x7FC1_2345u128;
        let five_s = u128::from(5.0f32.to_bits());

        // DN=0: FMAXNM/FMINNM return numeric on single qNaN, but propagate quieted sNaN
        core.ctx_mut().fpcr = Fpcr::new(0);
        core.ctx_mut().v[1] = qnan_s;
        core.ctx_mut().v[2] = five_s;
        run_one(&mut core, enc_fp2(0, 2, 6, 1, 0)); // FMAXNM(qNaN, 5) -> 5
        assert_eq!(core.ctx().v[0], five_s);
        run_one(&mut core, enc_fp2(0, 2, 7, 1, 0)); // FMINNM(qNaN, 5) -> 5
        assert_eq!(core.ctx().v[0], five_s);

        core.ctx_mut().v[1] = snan_s;
        run_one(&mut core, enc_fp2(0, 2, 6, 1, 0)); // FMAXNM(sNaN, 5) -> quieted sNaN
        assert_eq!(core.ctx().v[0], snan_s | 0x0040_0000);
        run_one(&mut core, enc_fp2(0, 2, 7, 1, 0)); // FMINNM(sNaN, 5) -> quieted sNaN
        assert_eq!(core.ctx().v[0], snan_s | 0x0040_0000);
        run_one(&mut core, enc_fp2(0, 1, 6, 2, 0)); // FMAXNM(5, sNaN) -> quieted sNaN
        assert_eq!(core.ctx().v[0], snan_s | 0x0040_0000);

        // DN=1: FMAXNM(sNaN, 5) -> DEFAULT_NAN; FMAXNM(qNaN, 5) -> 5
        core.ctx_mut().fpcr = Fpcr::new(Fpcr::DN_BIT);
        run_one(&mut core, enc_fp2(0, 2, 6, 1, 0));
        assert_eq!(core.ctx().v[0], u128::from(DEFAULT_NAN_F32));
        core.ctx_mut().v[1] = qnan_s;
        run_one(&mut core, enc_fp2(0, 2, 6, 1, 0));
        assert_eq!(core.ctx().v[0], five_s);

        // Binary64 FMAXNM/FMINNM with sNaN vs qNaN
        let snan_d = 0x7FF0_0000_0000_0777u128;
        let qnan_d = 0x7FF8_0000_0000_0888u128;
        let five_d = u128::from(5.0f64.to_bits());
        core.ctx_mut().fpcr = Fpcr::new(0);
        core.ctx_mut().v[1] = snan_d;
        core.ctx_mut().v[2] = five_d;
        run_one(&mut core, enc_fp2(1, 2, 6, 1, 0));
        assert_eq!(core.ctx().v[0], snan_d | 0x0008_0000_0000_0000);
        run_one(&mut core, enc_fp2(1, 2, 7, 1, 0));
        assert_eq!(core.ctx().v[0], snan_d | 0x0008_0000_0000_0000);
        core.ctx_mut().v[1] = qnan_d;
        run_one(&mut core, enc_fp2(1, 2, 6, 1, 0));
        assert_eq!(core.ctx().v[0], five_d);
        run_one(&mut core, enc_fp2(1, 1, 7, 2, 0));
        assert_eq!(core.ctx().v[0], five_d);

        // FABS / FNEG / FMOV never quiet or canonicalize sNaN
        core.ctx_mut().fpcr = Fpcr::new(Fpcr::DN_BIT);
        core.ctx_mut().v[1] = snan_s;
        run_one(&mut core, enc_fp1(0, 1, 1, 0)); // FABS
        assert_eq!(core.ctx().v[0], snan_s);
        run_one(&mut core, enc_fp1(0, 2, 1, 0)); // FNEG
        assert_eq!(core.ctx().v[0], snan_s ^ 0x8000_0000);
    }

    #[test]
    fn scalar_fp3_negative_operands_flip_sign_bits() {
        let mut core = InterpA64::new();
        // Single-precision: addend = -10.0, op_n = -2.0, op_m = 3.0
        core.ctx_mut().v[1] = u128::from((-2.0f32).to_bits());
        core.ctx_mut().v[2] = u128::from(3.0f32.to_bits());
        core.ctx_mut().v[3] = u128::from((-10.0f32).to_bits());
        // FMSUB: -10 + (-(-2)) * 3 = -4.0
        run_one(&mut core, enc_fp3(0, 0, 2, 1, 3, 1, 0));
        assert_eq!(core.ctx().v[0], u128::from((-4.0f32).to_bits()));
        // FNMADD: -(-10) + (-(-2)) * 3 = +16.0
        run_one(&mut core, enc_fp3(0, 1, 2, 0, 3, 1, 0));
        assert_eq!(core.ctx().v[0], u128::from(16.0f32.to_bits()));
        // FNMSUB: -(-10) + (-2) * 3 = +4.0
        run_one(&mut core, enc_fp3(0, 1, 2, 1, 3, 1, 0));
        assert_eq!(core.ctx().v[0], u128::from(4.0f32.to_bits()));

        // Double-precision: addend = -10.0, op_n = -2.0, op_m = 3.0
        core.ctx_mut().v[1] = u128::from((-2.0f64).to_bits());
        core.ctx_mut().v[2] = u128::from(3.0f64.to_bits());
        core.ctx_mut().v[3] = u128::from((-10.0f64).to_bits());
        // FMSUB: -10 + (-(-2)) * 3 = -4.0
        run_one(&mut core, enc_fp3(1, 0, 2, 1, 3, 1, 0));
        assert_eq!(core.ctx().v[0], u128::from((-4.0f64).to_bits()));
        // FNMADD: -(-10) + (-(-2)) * 3 = +16.0
        run_one(&mut core, enc_fp3(1, 1, 2, 0, 3, 1, 0));
        assert_eq!(core.ctx().v[0], u128::from(16.0f64.to_bits()));
        // FNMSUB: -(-10) + (-2) * 3 = +4.0
        run_one(&mut core, enc_fp3(1, 1, 2, 1, 3, 1, 0));
        assert_eq!(core.ctx().v[0], u128::from(4.0f64.to_bits()));
    }

    #[test]
    fn scalar_fp3_fma_qnan_addend_with_inf_zero_product() {
        let mut core = InterpA64::new();

        // Single-precision (S)
        let qnan_s = 0x7FC1_2345u128;
        let snan_s = 0x7F80_0123u128;
        let inf_s = u128::from(f32::INFINITY.to_bits());
        let zero_s = 0u128;
        let one_s = u128::from(1.0f32.to_bits());
        let fmadd_s = enc_fp3(0, 0, 2, 0, 3, 1, 0); // FMADD S0, S1, S2, S3

        for fpcr_bits in [0u32, Fpcr::DN_BIT] {
            core.ctx_mut().fpcr = Fpcr::new(fpcr_bits);
            core.ctx_mut().v[3] = qnan_s;
            // inf * 0 + qNaN -> DEFAULT_NAN_F32
            core.ctx_mut().v[1] = inf_s;
            core.ctx_mut().v[2] = zero_s;
            run_one(&mut core, fmadd_s);
            assert_eq!(core.ctx().v[0], u128::from(DEFAULT_NAN_F32));
            // 0 * inf + qNaN -> DEFAULT_NAN_F32
            core.ctx_mut().v[1] = zero_s;
            core.ctx_mut().v[2] = inf_s;
            run_one(&mut core, fmadd_s);
            assert_eq!(core.ctx().v[0], u128::from(DEFAULT_NAN_F32));
        }
        // DN=0: sNaN + inf * 0 propagates quieted sNaN; control 1.0 * 0.0 + qNaN preserves payload
        core.ctx_mut().fpcr = Fpcr::new(0);
        core.ctx_mut().v[1] = inf_s;
        core.ctx_mut().v[2] = zero_s;
        core.ctx_mut().v[3] = snan_s;
        run_one(&mut core, fmadd_s);
        assert_eq!(core.ctx().v[0], snan_s | 0x0040_0000);
        core.ctx_mut().v[1] = one_s;
        core.ctx_mut().v[2] = zero_s;
        core.ctx_mut().v[3] = qnan_s;
        run_one(&mut core, fmadd_s);
        assert_eq!(core.ctx().v[0], qnan_s);

        // Double-precision (D)
        let qnan_d = 0x7FF9_1234_5678_9ABCu128;
        let snan_d = 0x7FF0_0000_0000_0777u128;
        let inf_d = u128::from(f64::INFINITY.to_bits());
        let zero_d = 0u128;
        let one_d = u128::from(1.0f64.to_bits());
        let fmadd_d = enc_fp3(1, 0, 2, 0, 3, 1, 0); // FMADD D0, D1, D2, D3

        for fpcr_bits in [0u32, Fpcr::DN_BIT] {
            core.ctx_mut().fpcr = Fpcr::new(fpcr_bits);
            core.ctx_mut().v[3] = qnan_d;
            // inf * 0 + qNaN -> DEFAULT_NAN_F64
            core.ctx_mut().v[1] = inf_d;
            core.ctx_mut().v[2] = zero_d;
            run_one(&mut core, fmadd_d);
            assert_eq!(core.ctx().v[0], u128::from(DEFAULT_NAN_F64));
            // 0 * inf + qNaN -> DEFAULT_NAN_F64
            core.ctx_mut().v[1] = zero_d;
            core.ctx_mut().v[2] = inf_d;
            run_one(&mut core, fmadd_d);
            assert_eq!(core.ctx().v[0], u128::from(DEFAULT_NAN_F64));
        }
        // DN=0: sNaN + inf * 0 propagates quieted sNaN; control 1.0 * 0.0 + qNaN preserves payload
        core.ctx_mut().fpcr = Fpcr::new(0);
        core.ctx_mut().v[1] = inf_d;
        core.ctx_mut().v[2] = zero_d;
        core.ctx_mut().v[3] = snan_d;
        run_one(&mut core, fmadd_d);
        assert_eq!(core.ctx().v[0], snan_d | 0x0008_0000_0000_0000);
        core.ctx_mut().v[1] = one_d;
        core.ctx_mut().v[2] = zero_d;
        core.ctx_mut().v[3] = qnan_d;
        run_one(&mut core, fmadd_d);
        assert_eq!(core.ctx().v[0], qnan_d);
    }

    #[test]
    fn scalar_frintx_rmode_and_exact_values() {
        let mut core = InterpA64::new();
        let frintx_s = 0x1E27_4020u32; // FRINTX S0, S1
        let frintx_d = 0x1E67_4020u32; // FRINTX D0, D1
        assert_eq!(frintx_s, enc_fp1(0, 14, 1, 0));
        assert_eq!(frintx_d, enc_fp1(1, 14, 1, 0));

        // Non-integers across all 4 FPCR.RMode values set FPSR.IXC for both S and D
        let mode_cases = [
            (
                0x0000_0000u32, // RN
                [
                    (1.25f32, 1.0f32),
                    (1.75, 2.0),
                    (-1.25, -1.0),
                    (-1.75, -2.0),
                    (-0.25, -0.0),
                ],
            ),
            (
                0x0040_0000, // RP
                [
                    (1.25, 2.0),
                    (1.75, 2.0),
                    (-1.25, -1.0),
                    (-1.75, -1.0),
                    (-0.25, -0.0),
                ],
            ),
            (
                0x0080_0000, // RM
                [
                    (1.25, 1.0),
                    (1.75, 1.0),
                    (-1.25, -2.0),
                    (-1.75, -2.0),
                    (-0.25, -1.0),
                ],
            ),
            (
                0x00C0_0000, // RZ
                [
                    (1.25, 1.0),
                    (1.75, 1.0),
                    (-1.25, -1.0),
                    (-1.75, -1.0),
                    (-0.25, -0.0),
                ],
            ),
        ];
        for (fpcr_raw, cases) in mode_cases {
            core.ctx_mut().fpcr = Fpcr::new(fpcr_raw);
            for (input, want) in cases {
                core.ctx_mut().fpsr = Fpsr::new(0);
                core.ctx_mut().v[1] = u128::from(input.to_bits());
                run_one(&mut core, frintx_s);
                assert_eq!(core.ctx().v[0], u128::from(want.to_bits()));
                assert_eq!(core.ctx().fpsr.raw(), Fpsr::IXC_BIT);

                core.ctx_mut().fpsr = Fpsr::new(0);
                core.ctx_mut().v[1] = u128::from(f64::from(input).to_bits());
                run_one(&mut core, frintx_d);
                assert_eq!(core.ctx().v[0], u128::from(f64::from(want).to_bits()));
                assert_eq!(core.ctx().fpsr.raw(), Fpsr::IXC_BIT);
            }
        }

        // Exact integers, signed zeros, and +/-Inf leave FPSR.IXC cleared
        core.ctx_mut().fpcr = Fpcr::new(0);
        for val in [2.0f32, -3.0, 0.0, -0.0, f32::INFINITY, f32::NEG_INFINITY] {
            core.ctx_mut().fpsr = Fpsr::new(0);
            core.ctx_mut().v[1] = u128::from(val.to_bits());
            run_one(&mut core, frintx_s);
            assert_eq!(core.ctx().v[0], u128::from(val.to_bits()));
            assert_eq!(core.ctx().fpsr.raw(), 0);

            core.ctx_mut().fpsr = Fpsr::new(0);
            core.ctx_mut().v[1] = u128::from(f64::from(val).to_bits());
            run_one(&mut core, frintx_d);
            assert_eq!(core.ctx().v[0], u128::from(f64::from(val).to_bits()));
            assert_eq!(core.ctx().fpsr.raw(), 0);
        }
    }

    #[test]
    fn scalar_frintx_nans_fpsr_cumulative_and_non_ixc_siblings() {
        let mut core = InterpA64::new();
        let frintx_s = 0x1E27_4020u32; // FRINTX S0, S1
        let frintx_d = 0x1E67_4020u32; // FRINTX D0, D1

        // qNaN leaves FPSR == 0; sNaN sets FPSR.IOC (and IXC == 0) with both DN=0 and DN=1
        let qnan_s = 0x7FC1_2345u128;
        let snan_s = 0x7F8A_F89Cu128; // #44 exact repro (f32 sNaN)
        let qnan_d = 0x7FF9_1234_5678_9ABCu128;
        let snan_d = 0x7FF3_1006_AFDF_0BB7u128; // #44 exact repro (f64 sNaN)

        for (fpcr_bits, want_qs, want_ss, want_qd, want_sd) in [
            (
                0u32,
                qnan_s,
                snan_s | 0x0040_0000,
                qnan_d,
                snan_d | 0x0008_0000_0000_0000,
            ),
            (
                Fpcr::DN_BIT,
                u128::from(DEFAULT_NAN_F32),
                u128::from(DEFAULT_NAN_F32),
                u128::from(DEFAULT_NAN_F64),
                u128::from(DEFAULT_NAN_F64),
            ),
        ] {
            core.ctx_mut().fpcr = Fpcr::new(fpcr_bits);
            for opc in [8u32, 9, 10, 11, 12, 14, 15] {
                let op_s = enc_fp1(0, opc, 1, 0);
                let op_d = enc_fp1(1, opc, 1, 0);
                for (opcode, src, want, want_fpsr) in [
                    (op_s, qnan_s, want_qs, 0u32),
                    (op_s, snan_s, want_ss, Fpsr::IOC_BIT),
                    (op_d, qnan_d, want_qd, 0u32),
                    (op_d, snan_d, want_sd, Fpsr::IOC_BIT),
                ] {
                    core.ctx_mut().fpsr = Fpsr::new(0);
                    core.ctx_mut().v[1] = src;
                    run_one(&mut core, opcode);
                    assert_eq!(core.ctx().v[0], want);
                    assert_eq!(core.ctx().fpsr.raw(), want_fpsr);
                }
            }
        }

        // Cumulative FPSR preservation: pre-existing QC_BIT, IOC_BIT, and IXC_BIT stay set
        core.ctx_mut().fpcr = Fpcr::new(0);
        core.ctx_mut().fpsr = Fpsr::new(Fpsr::QC_BIT);
        core.ctx_mut().v[1] = snan_s;
        run_one(&mut core, enc_fp1(0, 8, 1, 0)); // FRINTN S0, S1 on sNaN
        assert_eq!(core.ctx().fpsr.raw(), Fpsr::QC_BIT | Fpsr::IOC_BIT);
        // Second sNaN keeps IOC_BIT set (kills `|` -> `^` mutant on IOC_BIT)
        core.ctx_mut().v[1] = snan_d;
        run_one(&mut core, frintx_d);
        assert_eq!(core.ctx().fpsr.raw(), Fpsr::QC_BIT | Fpsr::IOC_BIT);
        core.ctx_mut().v[1] = u128::from(1.25f32.to_bits());
        run_one(&mut core, frintx_s);
        assert_eq!(
            core.ctx().fpsr.raw(),
            Fpsr::QC_BIT | Fpsr::IOC_BIT | Fpsr::IXC_BIT
        );
        // Second inexact FRINTX keeps IXC_BIT set (kills `|` -> `^` mutant on IXC_BIT)
        core.ctx_mut().v[1] = u128::from(1.25f64.to_bits());
        run_one(&mut core, frintx_d);
        assert_eq!(
            core.ctx().fpsr.raw(),
            Fpsr::QC_BIT | Fpsr::IOC_BIT | Fpsr::IXC_BIT
        );
        // Exact FRINTX does not clear pre-existing FPSR bits
        core.ctx_mut().v[1] = u128::from(2.0f32.to_bits());
        run_one(&mut core, frintx_s);
        assert_eq!(
            core.ctx().fpsr.raw(),
            Fpsr::QC_BIT | Fpsr::IOC_BIT | Fpsr::IXC_BIT
        );

        // FRINTN / FRINTA / FRINTI do NOT set FPSR.IXC on non-integers
        for opc in [8u32, 12, 15] {
            core.ctx_mut().fpsr = Fpsr::new(0);
            core.ctx_mut().v[1] = u128::from(1.25f32.to_bits());
            run_one(&mut core, enc_fp1(0, opc, 1, 0));
            assert_eq!(core.ctx().fpsr.raw(), 0);
            core.ctx_mut().v[1] = u128::from(1.25f64.to_bits());
            run_one(&mut core, enc_fp1(1, opc, 1, 0));
            assert_eq!(core.ctx().fpsr.raw(), 0);
        }
    }

    #[test]
    fn scalar_frintn_and_frintz_ignore_fpcr_rmode() {
        let mut core = InterpA64::new();
        // Set FPCR.RMode = PlusInfinity (0b01 << 22): FRINTI(2.5) would yield 3.0,
        // while FRINTN(2.5) and FRINTZ(2.5) must both yield 2.0.
        core.ctx_mut().fpcr = Fpcr::new(1u32 << 22);
        for opc in [8u32, 11] {
            core.ctx_mut().v[1] = u128::from(2.5f32.to_bits());
            run_one(&mut core, enc_fp1(0, opc, 1, 0));
            assert_eq!(core.ctx().v[0], u128::from(2.0f32.to_bits()));

            core.ctx_mut().v[1] = u128::from(2.5f64.to_bits());
            run_one(&mut core, enc_fp1(1, opc, 1, 0));
            assert_eq!(core.ctx().v[0], u128::from(2.0f64.to_bits()));
        }
    }
}
