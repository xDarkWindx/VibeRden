//! Decoding and execution of A64 Data Processing — Register instructions.

use viberden_types::addr::GuestVAddr;
use viberden_types::cpu::Pstate;

use crate::core::{ExecStep, InterpA64};
use crate::decode::{DecodeOutcome, DecodedInst, low_u8};
use crate::exec_branch_sys::cond_holds;
use crate::exec_dp_imm::{LogicOp, add_with_carry, apply_nzcv, low_u32, mask_width};

/// Shift type for shifted-register data-processing instructions.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum ShiftKind {
    Lsl,
    Lsr,
    Asr,
    Ror,
}

/// Extend option (`UXTB`..`SXTX`) for extended-register add/subtract instructions.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum ExtendKind {
    Uxtb,
    Uxth,
    Uxtw,
    Sxtb,
    Sxth,
    Sxtw,
    /// Full 64-bit operand (`UXTX` / `SXTX`, architecturally identical before shifting).
    X64,
}

/// Data-processing 2-source operation kind.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum TwoSrcOp {
    Udiv,
    Sdiv,
    Lslv,
    Lsrv,
    Asrv,
    Rorv,
    Crc32 { bytes: u8, castagnoli: bool },
}

/// Data-processing 1-source operation kind.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum OneSrcOp {
    Rbit,
    Rev16,
    Rev32,
    Rev,
    Clz,
    Cls,
}

/// Data-processing 3-source multiply/accumulate operation kind.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum ThreeSrcOp {
    Madd { is_sub: bool },
    Maddl { signed: bool, is_sub: bool },
    Mulh { signed: bool },
}

/// Decoded A64 Data Processing — Register instruction.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum DpRegInst {
    LogicalShifted {
        rd: u8,
        rn: u8,
        rm: u8,
        shift: ShiftKind,
        amount: u32,
        invert: bool,
        is_64: bool,
        op: LogicOp,
    },
    AddSubShifted {
        rd: u8,
        rn: u8,
        rm: u8,
        shift: ShiftKind,
        amount: u32,
        is_64: bool,
        is_sub: bool,
        set_flags: bool,
    },
    AddSubExtended {
        rd: u8,
        rn: u8,
        rm: u8,
        extend: ExtendKind,
        amount: u32,
        is_64: bool,
        is_sub: bool,
        set_flags: bool,
    },
    AddSubCarry {
        rd: u8,
        rn: u8,
        rm: u8,
        is_64: bool,
        is_sub: bool,
        set_flags: bool,
    },
    CondCompare {
        rn: u8,
        rm_or_imm5: u8,
        cond: u8,
        nzcv: u8,
        is_64: bool,
        is_sub: bool,
        is_imm: bool,
    },
    CondSelect {
        rd: u8,
        rn: u8,
        rm: u8,
        cond: u8,
        is_64: bool,
        invert: bool,
        inc: bool,
    },
    TwoSrc {
        rd: u8,
        rn: u8,
        rm: u8,
        is_64: bool,
        op: TwoSrcOp,
    },
    OneSrc {
        rd: u8,
        rn: u8,
        is_64: bool,
        op: OneSrcOp,
    },
    ThreeSrc {
        rd: u8,
        rn: u8,
        rm: u8,
        ra: u8,
        is_64: bool,
        op: ThreeSrcOp,
    },
}

fn decode_shift_kind(bits: u32) -> ShiftKind {
    match bits {
        0 => ShiftKind::Lsl,
        1 => ShiftKind::Lsr,
        2 => ShiftKind::Asr,
        _ => ShiftKind::Ror,
    }
}

fn decode_extend_kind(bits: u32) -> ExtendKind {
    match bits {
        0 => ExtendKind::Uxtb,
        1 => ExtendKind::Uxth,
        2 => ExtendKind::Uxtw,
        4 => ExtendKind::Sxtb,
        5 => ExtendKind::Sxth,
        6 => ExtendKind::Sxtw,
        _ => ExtendKind::X64,
    }
}

fn decode_group_0101(op: u32, is_64: bool, rd: u8, rn: u8, rm: u8) -> DecodeOutcome {
    let bit24 = ((op >> 24) & 1) != 0;
    let bit21 = ((op >> 21) & 1) != 0;
    if !bit24 {
        // Logical (shifted register)
        let amount = (op >> 10) & 0x3F;
        if !is_64 && amount >= 32 {
            return DecodeOutcome::Undefined;
        }
        let logic_op = match (op >> 29) & 0x3 {
            0 => LogicOp::And,
            1 => LogicOp::Orr,
            2 => LogicOp::Eor,
            _ => LogicOp::Ands,
        };
        return DecodeOutcome::Decoded(DecodedInst::DpReg(DpRegInst::LogicalShifted {
            rd,
            rn,
            rm,
            shift: decode_shift_kind((op >> 22) & 0x3),
            amount,
            invert: bit21,
            is_64,
            op: logic_op,
        }));
    }
    let is_sub = ((op >> 30) & 1) != 0;
    let set_flags = ((op >> 29) & 1) != 0;
    if bit21 {
        // Add/subtract (extended register)
        let opt = (op >> 22) & 0x3;
        let amount = (op >> 10) & 0x7;
        if opt != 0 || amount > 4 {
            return DecodeOutcome::Undefined;
        }
        let extend = decode_extend_kind((op >> 13) & 0x7);
        DecodeOutcome::Decoded(DecodedInst::DpReg(DpRegInst::AddSubExtended {
            rd,
            rn,
            rm,
            extend,
            amount,
            is_64,
            is_sub,
            set_flags,
        }))
    } else {
        // Add/subtract (shifted register)
        let shift_bits = (op >> 22) & 0x3;
        let amount = (op >> 10) & 0x3F;
        if shift_bits == 0b11 || (!is_64 && amount >= 32) {
            return DecodeOutcome::Undefined;
        }
        DecodeOutcome::Decoded(DecodedInst::DpReg(DpRegInst::AddSubShifted {
            rd,
            rn,
            rm,
            shift: decode_shift_kind(shift_bits),
            amount,
            is_64,
            is_sub,
            set_flags,
        }))
    }
}

fn decode_two_or_one_src(op: u32, is_64: bool, rd: u8, rn: u8, rm: u8) -> DecodeOutcome {
    let set_flags = ((op >> 29) & 1) != 0;
    if set_flags {
        return DecodeOutcome::Undefined;
    }
    let is_one_src = ((op >> 30) & 1) != 0;
    let opcode = (op >> 10) & 0x3F;
    if !is_one_src {
        let two_op = match opcode {
            2 => TwoSrcOp::Udiv,
            3 => TwoSrcOp::Sdiv,
            8 => TwoSrcOp::Lslv,
            9 => TwoSrcOp::Lsrv,
            10 => TwoSrcOp::Asrv,
            11 => TwoSrcOp::Rorv,
            12 if is_64 => return DecodeOutcome::Unsupported, // PACGA (A78C)
            16 if !is_64 => TwoSrcOp::Crc32 {
                bytes: 1,
                castagnoli: false,
            },
            17 if !is_64 => TwoSrcOp::Crc32 {
                bytes: 2,
                castagnoli: false,
            },
            18 if !is_64 => TwoSrcOp::Crc32 {
                bytes: 4,
                castagnoli: false,
            },
            19 if is_64 => TwoSrcOp::Crc32 {
                bytes: 8,
                castagnoli: false,
            },
            20 if !is_64 => TwoSrcOp::Crc32 {
                bytes: 1,
                castagnoli: true,
            },
            21 if !is_64 => TwoSrcOp::Crc32 {
                bytes: 2,
                castagnoli: true,
            },
            22 if !is_64 => TwoSrcOp::Crc32 {
                bytes: 4,
                castagnoli: true,
            },
            23 if is_64 => TwoSrcOp::Crc32 {
                bytes: 8,
                castagnoli: true,
            },
            _ => return DecodeOutcome::Undefined,
        };
        return DecodeOutcome::Decoded(DecodedInst::DpReg(DpRegInst::TwoSrc {
            rd,
            rn,
            rm,
            is_64,
            op: two_op,
        }));
    }
    if rm == 0 {
        let one_op = match opcode {
            0 => OneSrcOp::Rbit,
            1 => OneSrcOp::Rev16,
            2 if is_64 => OneSrcOp::Rev32,
            2 => OneSrcOp::Rev,
            3 if is_64 => OneSrcOp::Rev,
            4 => OneSrcOp::Clz,
            5 => OneSrcOp::Cls,
            _ => return DecodeOutcome::Undefined,
        };
        return DecodeOutcome::Decoded(DecodedInst::DpReg(DpRegInst::OneSrc {
            rd,
            rn,
            is_64,
            op: one_op,
        }));
    }
    if rm == 1 && is_64 && (opcode <= 7 || ((8..=17).contains(&opcode) && rn == 31)) {
        return DecodeOutcome::Unsupported; // PAuth 1-source (A78C)
    }
    DecodeOutcome::Undefined
}

fn decode_three_src(op: u32, is_64: bool, rd: u8, rn: u8, rm: u8) -> DecodeOutcome {
    let op54 = (op >> 29) & 0x3;
    if op54 != 0 {
        return DecodeOutcome::Undefined;
    }
    let op31 = (op >> 21) & 0x7;
    let o0 = ((op >> 15) & 1) != 0;
    let ra = low_u8((op >> 10) & 0x1F);
    let three_op = match (is_64, op31, o0) {
        (_, 0, is_sub) => ThreeSrcOp::Madd { is_sub },
        (true, 1, is_sub) => ThreeSrcOp::Maddl {
            signed: true,
            is_sub,
        },
        (true, 2, false) if ra == 31 => ThreeSrcOp::Mulh { signed: true },
        (true, 5, is_sub) => ThreeSrcOp::Maddl {
            signed: false,
            is_sub,
        },
        (true, 6, false) if ra == 31 => ThreeSrcOp::Mulh { signed: false },
        _ => return DecodeOutcome::Undefined,
    };
    DecodeOutcome::Decoded(DecodedInst::DpReg(DpRegInst::ThreeSrc {
        rd,
        rn,
        rm,
        ra,
        is_64,
        op: three_op,
    }))
}

/// Decodes A64 Data Processing — Register (`op0 = bits[28:25] in {0x5, 0xD}`).
pub(crate) fn decode_dp_reg(op: u32) -> DecodeOutcome {
    let is_64 = (op >> 31) != 0;
    let rd = low_u8(op & 0x1F);
    let rn = low_u8((op >> 5) & 0x1F);
    let rm = low_u8((op >> 16) & 0x1F);

    if ((op >> 28) & 1) == 0 {
        return decode_group_0101(op, is_64, rd, rn, rm);
    }
    let op2 = (op >> 21) & 0xF;
    if (op2 & 0b1000) != 0 {
        return decode_three_src(op, is_64, rd, rn, rm);
    }
    match op2 {
        // Add/subtract (with carry)
        0b0000 => {
            if ((op >> 10) & 0x3F) != 0 {
                return DecodeOutcome::Undefined;
            }
            DecodeOutcome::Decoded(DecodedInst::DpReg(DpRegInst::AddSubCarry {
                rd,
                rn,
                rm,
                is_64,
                is_sub: ((op >> 30) & 1) != 0,
                set_flags: ((op >> 29) & 1) != 0,
            }))
        }
        // Conditional compare (register / immediate)
        0b0010 => {
            let set_flags = ((op >> 29) & 1) != 0;
            let o2 = ((op >> 10) & 1) != 0;
            let o3 = ((op >> 4) & 1) != 0;
            if !set_flags || o2 || o3 {
                return DecodeOutcome::Undefined;
            }
            DecodeOutcome::Decoded(DecodedInst::DpReg(DpRegInst::CondCompare {
                rn,
                rm_or_imm5: rm,
                cond: low_u8((op >> 12) & 0xF),
                nzcv: low_u8(op & 0xF),
                is_64,
                is_sub: ((op >> 30) & 1) != 0,
                is_imm: ((op >> 11) & 1) != 0,
            }))
        }
        // Conditional select
        0b0100 => {
            let set_flags = ((op >> 29) & 1) != 0;
            let op2_csel = (op >> 10) & 0x3;
            if set_flags || op2_csel >= 2 {
                return DecodeOutcome::Undefined;
            }
            DecodeOutcome::Decoded(DecodedInst::DpReg(DpRegInst::CondSelect {
                rd,
                rn,
                rm,
                cond: low_u8((op >> 12) & 0xF),
                is_64,
                invert: ((op >> 30) & 1) != 0,
                inc: op2_csel == 1,
            }))
        }
        // Data-processing (2-source / 1-source)
        0b0110 => decode_two_or_one_src(op, is_64, rd, rn, rm),
        _ => DecodeOutcome::Undefined,
    }
}

fn shift_reg(val: u64, kind: ShiftKind, amount: u32, is_64: bool) -> u64 {
    if is_64 {
        match kind {
            ShiftKind::Lsl => val.wrapping_shl(amount),
            ShiftKind::Lsr => val.wrapping_shr(amount),
            ShiftKind::Asr => val.cast_signed().wrapping_shr(amount).cast_unsigned(),
            ShiftKind::Ror => val.rotate_right(amount),
        }
    } else {
        let v32 = low_u32(val);
        let shifted = match kind {
            ShiftKind::Lsl => v32.wrapping_shl(amount),
            ShiftKind::Lsr => v32.wrapping_shr(amount),
            ShiftKind::Asr => v32.cast_signed().wrapping_shr(amount).cast_unsigned(),
            ShiftKind::Ror => v32.rotate_right(amount),
        };
        u64::from(shifted)
    }
}

fn extend_reg(val: u64, kind: ExtendKind, amount: u32) -> u64 {
    let extended = match kind {
        ExtendKind::Uxtb => val & 0xFF,
        ExtendKind::Uxth => val & 0xFFFF,
        ExtendKind::Uxtw => val & 0xFFFF_FFFF,
        ExtendKind::X64 => val,
        ExtendKind::Sxtb => val
            .cast_signed()
            .wrapping_shl(56)
            .wrapping_shr(56)
            .cast_unsigned(),
        ExtendKind::Sxth => val
            .cast_signed()
            .wrapping_shl(48)
            .wrapping_shr(48)
            .cast_unsigned(),
        ExtendKind::Sxtw => val
            .cast_signed()
            .wrapping_shl(32)
            .wrapping_shr(32)
            .cast_unsigned(),
    };
    extended.wrapping_shl(amount)
}

fn crc32_step(acc: u32, val: u64, bytes: u8, castagnoli: bool) -> u32 {
    let poly = if castagnoli {
        0x82F6_3B78u32
    } else {
        0xEDB8_8320u32
    };
    let mut crc = acc;
    for &byte in val.to_le_bytes().iter().take(usize::from(bytes)) {
        crc ^= u32::from(byte);
        for _ in 0..8 {
            let lsb = crc & 1;
            crc >>= 1;
            if lsb != 0 {
                crc ^= poly;
            }
        }
    }
    crc
}

fn exec_two_src(core: &mut InterpA64, rd: u8, rn: u8, rm: u8, is_64: bool, op: TwoSrcOp) {
    let lhs = core.read_gpr_or_zr(rn);
    let rhs = core.read_gpr_or_zr(rm);
    let res = match op {
        TwoSrcOp::Udiv => {
            if is_64 {
                lhs.checked_div(rhs).unwrap_or(0)
            } else {
                u64::from(low_u32(lhs).checked_div(low_u32(rhs)).unwrap_or(0))
            }
        }
        TwoSrcOp::Sdiv => {
            if is_64 {
                let d = rhs.cast_signed();
                if d == 0 {
                    0
                } else {
                    lhs.cast_signed()
                        .checked_div(d)
                        .unwrap_or(i64::MIN)
                        .cast_unsigned()
                }
            } else {
                let d = low_u32(rhs).cast_signed();
                let q = if d == 0 {
                    0
                } else {
                    low_u32(lhs)
                        .cast_signed()
                        .checked_div(d)
                        .unwrap_or(i32::MIN)
                        .cast_unsigned()
                };
                u64::from(q)
            }
        }
        TwoSrcOp::Lslv => shift_reg(
            lhs,
            ShiftKind::Lsl,
            low_u32(rhs) & if is_64 { 63 } else { 31 },
            is_64,
        ),
        TwoSrcOp::Lsrv => shift_reg(
            lhs,
            ShiftKind::Lsr,
            low_u32(rhs) & if is_64 { 63 } else { 31 },
            is_64,
        ),
        TwoSrcOp::Asrv => shift_reg(
            lhs,
            ShiftKind::Asr,
            low_u32(rhs) & if is_64 { 63 } else { 31 },
            is_64,
        ),
        TwoSrcOp::Rorv => shift_reg(
            lhs,
            ShiftKind::Ror,
            low_u32(rhs) & if is_64 { 63 } else { 31 },
            is_64,
        ),
        TwoSrcOp::Crc32 { bytes, castagnoli } => {
            u64::from(crc32_step(low_u32(lhs), rhs, bytes, castagnoli))
        }
    };
    core.write_gpr_or_zr(rd, res);
}

fn exec_one_src(core: &mut InterpA64, rd: u8, rn: u8, is_64: bool, op: OneSrcOp) {
    let val = core.read_gpr_or_zr(rn);
    let res = match op {
        OneSrcOp::Rbit => {
            if is_64 {
                val.reverse_bits()
            } else {
                u64::from(low_u32(val).reverse_bits())
            }
        }
        OneSrcOp::Rev16 => {
            let [b0, b1, b2, b3, b4, b5, b6, b7] = val.to_le_bytes();
            if is_64 {
                u64::from_le_bytes([b1, b0, b3, b2, b5, b4, b7, b6])
            } else {
                u64::from(u32::from_le_bytes([b1, b0, b3, b2]))
            }
        }
        OneSrcOp::Rev32 => {
            let [b0, b1, b2, b3, b4, b5, b6, b7] = val.to_le_bytes();
            u64::from_le_bytes([b3, b2, b1, b0, b7, b6, b5, b4])
        }
        OneSrcOp::Rev => {
            if is_64 {
                val.swap_bytes()
            } else {
                u64::from(low_u32(val).swap_bytes())
            }
        }
        OneSrcOp::Clz => {
            if is_64 {
                u64::from(val.leading_zeros())
            } else {
                u64::from(low_u32(val).leading_zeros())
            }
        }
        OneSrcOp::Cls => {
            if is_64 {
                let sign = if (val >> 63) != 0 { u64::MAX } else { 0 };
                u64::from((val ^ sign).leading_zeros().saturating_sub(1))
            } else {
                let v32 = low_u32(val);
                let sign = if (v32 >> 31) != 0 { u32::MAX } else { 0 };
                u64::from((v32 ^ sign).leading_zeros().saturating_sub(1))
            }
        }
    };
    core.write_gpr_or_zr(rd, res);
}

fn high_u64(val: u128) -> u64 {
    let [_, _, _, _, _, _, _, _, b8, b9, b10, b11, b12, b13, b14, b15] = val.to_le_bytes();
    u64::from_le_bytes([b8, b9, b10, b11, b12, b13, b14, b15])
}

fn exec_three_src(
    core: &mut InterpA64,
    rd: u8,
    rn: u8,
    rm: u8,
    ra: u8,
    is_64: bool,
    op: ThreeSrcOp,
) {
    let n_val = core.read_gpr_or_zr(rn);
    let m_val = core.read_gpr_or_zr(rm);
    let a_val = core.read_gpr_or_zr(ra);
    let res = match op {
        ThreeSrcOp::Madd { is_sub } => {
            let prod = n_val.wrapping_mul(m_val);
            let acc = if is_sub {
                a_val.wrapping_sub(prod)
            } else {
                a_val.wrapping_add(prod)
            };
            mask_width(acc, is_64)
        }
        ThreeSrcOp::Maddl { signed, is_sub } => {
            let prod = if signed {
                i64::from(low_u32(n_val).cast_signed())
                    .wrapping_mul(i64::from(low_u32(m_val).cast_signed()))
                    .cast_unsigned()
            } else {
                u64::from(low_u32(n_val)).wrapping_mul(u64::from(low_u32(m_val)))
            };
            if is_sub {
                a_val.wrapping_sub(prod)
            } else {
                a_val.wrapping_add(prod)
            }
        }
        ThreeSrcOp::Mulh { signed } => {
            if signed {
                let prod =
                    i128::from(n_val.cast_signed()).wrapping_mul(i128::from(m_val.cast_signed()));
                high_u64(prod.cast_unsigned())
            } else {
                high_u64(u128::from(n_val).wrapping_mul(u128::from(m_val)))
            }
        }
    };
    core.write_gpr_or_zr(rd, res);
}

fn exec_logical_shifted(
    core: &mut InterpA64,
    rd: u8,
    rn: u8,
    rm: u8,
    shift_amt: (ShiftKind, u32),
    flags_op: (bool, bool, LogicOp),
) {
    let (shift, amount) = shift_amt;
    let (invert, is_64, op) = flags_op;
    let op1 = mask_width(core.read_gpr_or_zr(rn), is_64);
    let shifted = shift_reg(core.read_gpr_or_zr(rm), shift, amount, is_64);
    let op2 = if invert {
        mask_width(!shifted, is_64)
    } else {
        shifted
    };
    let res = match op {
        LogicOp::And | LogicOp::Ands => op1 & op2,
        LogicOp::Orr => op1 | op2,
        LogicOp::Eor => op1 ^ op2,
    };
    if matches!(op, LogicOp::Ands) {
        let sign_shift = if is_64 { 63u32 } else { 31u32 };
        apply_nzcv(
            core,
            Pstate::default().with_nzcv(((res >> sign_shift) & 1) != 0, res == 0, false, false),
        );
    }
    core.write_gpr_or_zr(rd, res);
}

fn exec_cond_compare(
    core: &mut InterpA64,
    rn: u8,
    rm_or_imm5: u8,
    cond_nzcv: (u8, u8),
    mode: (bool, bool, bool),
) {
    let (cond, nzcv) = cond_nzcv;
    let (is_64, is_sub, is_imm) = mode;
    let flags = if cond_holds(core.ctx().pstate, cond) {
        let op1 = core.read_gpr_or_zr(rn);
        let raw_op2 = if is_imm {
            u64::from(rm_or_imm5)
        } else {
            core.read_gpr_or_zr(rm_or_imm5)
        };
        let op2 = if is_sub { !raw_op2 } else { raw_op2 };
        add_with_carry(op1, op2, is_sub, is_64).1
    } else {
        Pstate::default().with_nzcv(
            (nzcv & 8) != 0,
            (nzcv & 4) != 0,
            (nzcv & 2) != 0,
            (nzcv & 1) != 0,
        )
    };
    apply_nzcv(core, flags);
}

fn exec_cond_select(core: &mut InterpA64, gprs: (u8, u8, u8), cond: u8, mode: (bool, bool, bool)) {
    let (rd, rn, rm) = gprs;
    let (is_64, invert, inc) = mode;
    let res = if cond_holds(core.ctx().pstate, cond) {
        core.read_gpr_or_zr(rn)
    } else {
        let mut val = core.read_gpr_or_zr(rm);
        if invert {
            val = !val;
        }
        if inc {
            val = val.wrapping_add(1);
        }
        val
    };
    core.write_gpr_or_zr(rd, mask_width(res, is_64));
}

fn exec_add_sub_carry(core: &mut InterpA64, gprs: (u8, u8, u8), mode: (bool, bool, bool)) {
    let (rd, rn, rm) = gprs;
    let (is_64, is_sub, set_flags) = mode;
    let op1 = core.read_gpr_or_zr(rn);
    let raw_op2 = core.read_gpr_or_zr(rm);
    let op2 = if is_sub { !raw_op2 } else { raw_op2 };
    let (out, flags) = add_with_carry(op1, op2, core.ctx().pstate.c(), is_64);
    if set_flags {
        apply_nzcv(core, flags);
    }
    core.write_gpr_or_zr(rd, out);
}

/// Executes a decoded Data Processing — Register instruction on `core`.
pub(crate) fn execute(core: &mut InterpA64, pc: GuestVAddr, inst: DpRegInst) -> ExecStep {
    let next_seq = GuestVAddr::new(pc.get().wrapping_add(4));
    match inst {
        DpRegInst::LogicalShifted {
            rd,
            rn,
            rm,
            shift,
            amount,
            invert,
            is_64,
            op,
        } => exec_logical_shifted(core, rd, rn, rm, (shift, amount), (invert, is_64, op)),
        DpRegInst::AddSubShifted {
            rd,
            rn,
            rm,
            shift,
            amount,
            is_64,
            is_sub,
            set_flags,
        } => {
            let op1 = core.read_gpr_or_zr(rn);
            let shifted = shift_reg(core.read_gpr_or_zr(rm), shift, amount, is_64);
            let op2 = if is_sub { !shifted } else { shifted };
            let (res, flags) = add_with_carry(op1, op2, is_sub, is_64);
            if set_flags {
                apply_nzcv(core, flags);
            }
            core.write_gpr_or_zr(rd, res);
        }
        DpRegInst::AddSubExtended {
            rd,
            rn,
            rm,
            extend,
            amount,
            is_64,
            is_sub,
            set_flags,
        } => {
            let op1 = core.read_gpr_or_sp(rn);
            let extended = extend_reg(core.read_gpr_or_zr(rm), extend, amount);
            let op2 = if is_sub { !extended } else { extended };
            let (res, flags) = add_with_carry(op1, op2, is_sub, is_64);
            if set_flags {
                apply_nzcv(core, flags);
                core.write_gpr_or_zr(rd, res);
            } else {
                core.write_gpr_or_sp(rd, res);
            }
        }
        DpRegInst::AddSubCarry {
            rd,
            rn,
            rm,
            is_64,
            is_sub,
            set_flags,
        } => exec_add_sub_carry(core, (rd, rn, rm), (is_64, is_sub, set_flags)),
        DpRegInst::CondCompare {
            rn,
            rm_or_imm5,
            cond,
            nzcv,
            is_64,
            is_sub,
            is_imm,
        } => exec_cond_compare(core, rn, rm_or_imm5, (cond, nzcv), (is_64, is_sub, is_imm)),
        DpRegInst::CondSelect {
            rd,
            rn,
            rm,
            cond,
            is_64,
            invert,
            inc,
        } => exec_cond_select(core, (rd, rn, rm), cond, (is_64, invert, inc)),
        DpRegInst::TwoSrc {
            rd,
            rn,
            rm,
            is_64,
            op,
        } => exec_two_src(core, rd, rn, rm, is_64, op),
        DpRegInst::OneSrc { rd, rn, is_64, op } => exec_one_src(core, rd, rn, is_64, op),
        DpRegInst::ThreeSrc {
            rd,
            rn,
            rm,
            ra,
            is_64,
            op,
        } => exec_three_src(core, rd, rn, rm, ra, is_64, op),
    }
    ExecStep::NextPc(next_seq)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::decode::decode_a64;

    const PC: GuestVAddr = GuestVAddr::new(0x0000_0008_0000_2000);

    fn run_dp_reg(core: &mut InterpA64, opcode: u32) {
        let decoded = decode_a64(opcode);
        assert!(
            matches!(decoded, DecodeOutcome::Decoded(DecodedInst::DpReg(_))),
            "expected DpReg for opcode {opcode:#010x}, got {decoded:?}"
        );
        if let DecodeOutcome::Decoded(DecodedInst::DpReg(inst)) = decoded {
            let step = execute(core, PC, inst);
            assert_eq!(
                step,
                ExecStep::NextPc(GuestVAddr::new(PC.get().wrapping_add(4)))
            );
        }
    }

    fn enc_logical_reg(
        is_64: bool,
        opc_n: u32,
        shift: u32,
        rm: u8,
        imm6: u32,
        rn: u8,
        rd: u8,
    ) -> u32 {
        let opc = (opc_n >> 1) & 0x3;
        let invert = opc_n & 1;
        (u32::from(is_64) << 31)
            | (opc << 29)
            | (0b0_1010 << 24)
            | ((shift & 0x3) << 22)
            | (invert << 21)
            | ((u32::from(rm) & 0x1F) << 16)
            | ((imm6 & 0x3F) << 10)
            | ((u32::from(rn) & 0x1F) << 5)
            | (u32::from(rd) & 0x1F)
    }

    fn enc_add_sub_shifted(
        is_64: bool,
        op_s: u32,
        shift: u32,
        rm: u8,
        imm6: u32,
        rn: u8,
        rd: u8,
    ) -> u32 {
        (u32::from(is_64) << 31)
            | ((op_s & 0x3) << 29)
            | (0b0_1011 << 24)
            | ((shift & 0x3) << 22)
            | ((u32::from(rm) & 0x1F) << 16)
            | ((imm6 & 0x3F) << 10)
            | ((u32::from(rn) & 0x1F) << 5)
            | (u32::from(rd) & 0x1F)
    }

    fn enc_add_sub_ext(
        is_64: bool,
        op_s: u32,
        rm: u8,
        option: u32,
        imm3: u32,
        rn: u8,
        rd: u8,
    ) -> u32 {
        (u32::from(is_64) << 31)
            | ((op_s & 0x3) << 29)
            | (0b0_1011 << 24)
            | (1 << 21)
            | ((u32::from(rm) & 0x1F) << 16)
            | ((option & 0x7) << 13)
            | ((imm3 & 0x7) << 10)
            | ((u32::from(rn) & 0x1F) << 5)
            | (u32::from(rd) & 0x1F)
    }

    fn enc_adc_sbc(is_64: bool, op_s: u32, rm: u8, rn: u8, rd: u8) -> u32 {
        (u32::from(is_64) << 31)
            | ((op_s & 0x3) << 29)
            | (0x1A00_0000)
            | ((u32::from(rm) & 0x1F) << 16)
            | ((u32::from(rn) & 0x1F) << 5)
            | (u32::from(rd) & 0x1F)
    }

    fn enc_ccmp(
        is_64: bool,
        is_sub: bool,
        is_imm: bool,
        rm_or_imm5: u8,
        cond: u8,
        rn: u8,
        nzcv: u8,
    ) -> u32 {
        (u32::from(is_64) << 31)
            | (u32::from(is_sub) << 30)
            | (1 << 29)
            | 0x1A40_0000
            | ((u32::from(rm_or_imm5) & 0x1F) << 16)
            | ((u32::from(cond) & 0xF) << 12)
            | (u32::from(is_imm) << 11)
            | ((u32::from(rn) & 0x1F) << 5)
            | (u32::from(nzcv) & 0xF)
    }

    fn enc_csel(is_64: bool, invert: bool, op2: u32, rm: u8, cond: u8, rn: u8, rd: u8) -> u32 {
        (u32::from(is_64) << 31)
            | (u32::from(invert) << 30)
            | 0x1A80_0000
            | ((u32::from(rm) & 0x1F) << 16)
            | ((u32::from(cond) & 0xF) << 12)
            | ((op2 & 0x3) << 10)
            | ((u32::from(rn) & 0x1F) << 5)
            | (u32::from(rd) & 0x1F)
    }

    fn enc_two_src(is_64: bool, opcode: u32, rm: u8, rn: u8, rd: u8) -> u32 {
        (u32::from(is_64) << 31)
            | 0x1AC0_0000
            | ((u32::from(rm) & 0x1F) << 16)
            | ((opcode & 0x3F) << 10)
            | ((u32::from(rn) & 0x1F) << 5)
            | (u32::from(rd) & 0x1F)
    }

    fn enc_one_src(is_64: bool, opcode2: u32, opcode: u32, rn: u8, rd: u8) -> u32 {
        (u32::from(is_64) << 31)
            | 0x5AC0_0000
            | ((opcode2 & 0x1F) << 16)
            | ((opcode & 0x3F) << 10)
            | ((u32::from(rn) & 0x1F) << 5)
            | (u32::from(rd) & 0x1F)
    }

    fn enc_three_src(is_64: bool, op31: u32, o0: bool, rm: u8, ra: u8, rn: u8, rd: u8) -> u32 {
        (u32::from(is_64) << 31)
            | 0x1B00_0000
            | ((op31 & 0x7) << 21)
            | ((u32::from(rm) & 0x1F) << 16)
            | (u32::from(o0) << 15)
            | ((u32::from(ra) & 0x1F) << 10)
            | ((u32::from(rn) & 0x1F) << 5)
            | (u32::from(rd) & 0x1F)
    }

    #[test]
    fn add_sub_shifted_and_extended_register() {
        // Unallocated checks
        assert_eq!(
            decode_a64(enc_add_sub_shifted(true, 0, 0b11, 1, 0, 2, 0)),
            DecodeOutcome::Undefined // shift == 0b11
        );
        assert_eq!(
            decode_a64(enc_add_sub_shifted(false, 0, 0, 1, 32, 2, 0)),
            DecodeOutcome::Undefined // sf=0, imm6 >= 32
        );
        assert_eq!(
            decode_a64(enc_add_sub_ext(true, 0, 1, 0, 5, 2, 0)),
            DecodeOutcome::Undefined // imm3 > 4
        );
        assert_eq!(
            decode_a64(enc_add_sub_ext(true, 0, 1, 0, 0, 2, 0) | (1 << 22)),
            DecodeOutcome::Undefined // opt != 0
        );

        let mut core = InterpA64::new();
        core.ctx_mut().x[1] = 0x10;
        core.ctx_mut().x[2] = (-8i64).cast_unsigned();

        // ADD X0, X1, X2, LSL #2 -> 0x10 + (-32) = -16
        run_dp_reg(&mut core, enc_add_sub_shifted(true, 0b00, 0, 2, 2, 1, 0));
        assert_eq!(core.ctx().x[0], (-16i64).cast_unsigned());

        // SUB X0, X1, X2, ASR #1 -> 0x10 - (-4) = 0x14
        run_dp_reg(&mut core, enc_add_sub_shifted(true, 0b10, 2, 2, 1, 1, 0));
        assert_eq!(core.ctx().x[0], 0x14);

        // ADDS W0, W1, W6, LSR #1 with odd W6 so LSR #1 != ROR #1
        core.ctx_mut().x[6] = 0xFFFF_FFF9;
        run_dp_reg(&mut core, enc_add_sub_shifted(false, 0b01, 1, 6, 1, 1, 0));
        assert_eq!(core.ctx().x[0], 0x8000_000C);
        assert!(core.ctx().pstate.n());
        assert!(core.ctx().pstate.v());

        // 32-bit ASR shifted
        core.ctx_mut().x[3] = 0xFFFF_FFFC;
        run_dp_reg(&mut core, enc_add_sub_shifted(false, 0b00, 2, 3, 2, 31, 0));
        assert_eq!(core.ctx().x[0], 0xFFFF_FFFF);

        // Extended register: SP semantics + all 8 extend modes (UXTB..SXTX) + boundary imm3=4
        core.ctx_mut().sp = 0x1000;
        core.ctx_mut().x[4] = 0x1234_5678_8000_8080;
        for (option, imm3, want) in [
            (0u32, 4u32, 0x1000 + (0x80u64 << 4)), // UXTB (max valid imm3=4)
            (1, 1, 0x1000 + (0x8080u64 << 1)),     // UXTH
            (2, 2, 0x1000 + (0x8000_8080u64 << 2)), // UXTW
            (3, 0, 0x1000u64.wrapping_add(0x1234_5678_8000_8080)), // UXTX
            (4, 1, 0x1000u64.wrapping_add((-128i64 << 1).cast_unsigned())), // SXTB
            (
                5,
                1,
                0x1000u64.wrapping_add((-32640i64 << 1).cast_unsigned()),
            ), // SXTH
            (
                6,
                2,
                0x1000u64.wrapping_add(((-2_147_450_752i64) << 2).cast_unsigned()),
            ), // SXTW (differs from X64 since upper 32 bits are 0x1234_5678)
            (7, 0, 0x1000u64.wrapping_add(0x1234_5678_8000_8080)), // SXTX
        ] {
            run_dp_reg(
                &mut core,
                enc_add_sub_ext(true, 0b00, 4, option, imm3, 31, 5),
            );
            assert_eq!(core.ctx().x[5], want, "option={option}");
        }

        // ADD SP, SP, W4, UXTB #0 writes SP; SUBS XZR, SP, W4, UXTB #0 preserves SP & sets flags
        run_dp_reg(&mut core, enc_add_sub_ext(true, 0b00, 4, 0, 0, 31, 31));
        assert_eq!(core.ctx().sp, 0x1080);
        run_dp_reg(&mut core, enc_add_sub_ext(true, 0b11, 4, 0, 0, 31, 31));
        assert_eq!(core.ctx().sp, 0x1080);
        assert!(!core.ctx().pstate.z());
        assert!(core.ctx().pstate.c());
    }

    #[test]
    fn adc_sbc_and_logical_shifted_register() {
        // Unallocated checks
        assert_eq!(
            decode_a64(enc_adc_sbc(true, 0, 1, 2, 0) | (1 << 10)),
            DecodeOutcome::Undefined
        );
        assert_eq!(
            decode_a64(enc_logical_reg(false, 0b000, 0, 1, 32, 2, 0)),
            DecodeOutcome::Undefined
        );

        let mut core = InterpA64::new();
        core.ctx_mut().x[1] = 10;
        core.ctx_mut().x[2] = 3;

        // ADC with C=1 -> 10 + 3 + 1 = 14, and S=0 MUST preserve PSTATE (C stays 1)
        core.ctx_mut().pstate = Pstate::default().with_nzcv(true, true, true, true);
        run_dp_reg(&mut core, enc_adc_sbc(true, 0b00, 2, 1, 0));
        assert_eq!(core.ctx().x[0], 14);
        assert_eq!(
            core.ctx().pstate,
            Pstate::default().with_nzcv(true, true, true, true)
        );

        // SBCS with C=0 (borrow) -> 10 - 3 - 1 = 6, sets C=1 (no borrow out)
        core.ctx_mut().pstate = Pstate::default();
        run_dp_reg(&mut core, enc_adc_sbc(true, 0b11, 2, 1, 0));
        assert_eq!(core.ctx().x[0], 6);
        assert!(core.ctx().pstate.c());
        assert!(!core.ctx().pstate.z());

        // Logical shifted register: AND, BIC, ORR, ORN, EOR, EON, ANDS, BICS + LSL/LSR/ASR/ROR
        core.ctx_mut().x[3] = 0xF0F0_0000_0000_00F0;
        core.ctx_mut().x[4] = 0x0000_0000_0000_00FF;
        // AND X0, X3, X4, LSL #0 -> 0xF0 and MUST preserve PSTATE (distinct from ANDS)
        let saved_pstate = Pstate::default().with_nzcv(true, true, true, true);
        core.ctx_mut().pstate = saved_pstate;
        run_dp_reg(&mut core, enc_logical_reg(true, 0b000, 0, 4, 0, 3, 0));
        assert_eq!(core.ctx().x[0], 0xF0);
        assert_eq!(core.ctx().pstate, saved_pstate);
        // BIC X0, X3, X4, LSL #4 -> X3 & !(0xFF0)
        run_dp_reg(&mut core, enc_logical_reg(true, 0b001, 0, 4, 4, 3, 0));
        assert_eq!(core.ctx().x[0], 0xF0F0_0000_0000_0000);
        // ORR X0, X3, X4 (overlapping bits) -> 0xF0F0_0000_0000_00FF
        run_dp_reg(&mut core, enc_logical_reg(true, 0b010, 0, 4, 0, 3, 0));
        assert_eq!(core.ctx().x[0], 0xF0F0_0000_0000_00FF);
        // ORN W0, W4, W4, ROR #4 (32-bit ROR + invert)
        run_dp_reg(&mut core, enc_logical_reg(false, 0b011, 3, 4, 4, 4, 0));
        assert_eq!(core.ctx().x[0], 0x0FFF_FFF0u64 | 0xFF);
        // EOR X0, X3, X4 (overlapping bits)
        run_dp_reg(&mut core, enc_logical_reg(true, 0b100, 0, 4, 0, 3, 0));
        assert_eq!(core.ctx().x[0], 0xF0F0_0000_0000_000F);
        // EON X0, X4, X4, ROR #0 -> all 1s
        run_dp_reg(&mut core, enc_logical_reg(true, 0b101, 3, 4, 0, 4, 0));
        assert_eq!(core.ctx().x[0], u64::MAX);
        // BICS X0, X3, X4, ROR #8 -> clears C/V, sets N=0
        core.ctx_mut().pstate = Pstate::default().with_nzcv(false, true, true, true);
        run_dp_reg(&mut core, enc_logical_reg(true, 0b111, 3, 4, 8, 3, 0));
        assert_eq!(core.ctx().x[0], 0x00F0_0000_0000_00F0);
        assert!(!core.ctx().pstate.n());
        assert!(!core.ctx().pstate.z());
        assert!(!core.ctx().pstate.c());
        assert!(!core.ctx().pstate.v());
        // 32-bit ANDS setting N=1
        core.ctx_mut().x[5] = 0x8000_0000;
        run_dp_reg(&mut core, enc_logical_reg(false, 0b110, 0, 5, 0, 5, 0));
        assert_eq!(core.ctx().x[0], 0x8000_0000);
        assert!(core.ctx().pstate.n());
        assert!(!core.ctx().pstate.z());
    }

    #[test]
    fn ccmn_ccmp_and_csel_family() {
        // Unallocated checks
        assert_eq!(
            decode_a64(enc_ccmp(true, true, false, 0, 0, 0, 0) & !(1 << 29)),
            DecodeOutcome::Undefined // S == 0
        );
        assert_eq!(
            decode_a64(enc_ccmp(true, true, false, 0, 0, 0, 0) | (1 << 10)),
            DecodeOutcome::Undefined // o2 == 1
        );
        assert_eq!(
            decode_a64(enc_ccmp(true, true, false, 0, 0, 0, 0) | (1 << 4)),
            DecodeOutcome::Undefined // o3 == 1
        );
        assert_eq!(
            decode_a64(enc_csel(true, false, 2, 0, 0, 0, 0)),
            DecodeOutcome::Undefined // op2 >= 2
        );
        assert_eq!(
            decode_a64(enc_csel(true, false, 0, 0, 0, 0, 0) | (1 << 29)),
            DecodeOutcome::Undefined // S == 1
        );

        let mut core = InterpA64::new();
        core.ctx_mut().x[1] = 5;
        core.ctx_mut().x[2] = 5;

        // CCMP X1, X2, #0b1010, EQ when Z=1 (cond holds): 5 - 5 = 0 -> Z=1, C=1
        core.ctx_mut().pstate = Pstate::default().with_nzcv(false, true, false, false);
        run_dp_reg(&mut core, enc_ccmp(true, true, false, 2, 0x0, 1, 0b1010));
        assert!(!core.ctx().pstate.n());
        assert!(core.ctx().pstate.z());
        assert!(core.ctx().pstate.c());
        assert!(!core.ctx().pstate.v());

        // CCMP false-branch: test nzcv = 0 and each single-bit mask (N/Z/C/V)
        for (imm_nzcv, n, z, c, v) in [
            (0b0000u8, false, false, false, false),
            (0b1000, true, false, false, false),
            (0b0100, false, true, false, false),
            (0b0010, false, false, true, false),
            (0b0001, false, false, false, true),
        ] {
            core.ctx_mut().pstate = Pstate::default().with_nzcv(false, true, false, false);
            run_dp_reg(&mut core, enc_ccmp(true, true, true, 5, 0x1, 1, imm_nzcv));
            assert_eq!(core.ctx().pstate.n(), n);
            assert_eq!(core.ctx().pstate.z(), z);
            assert_eq!(core.ctx().pstate.c(), c);
            assert_eq!(core.ctx().pstate.v(), v);
        }

        // CCMP X1, #5 (imm5 == 5 while X5 == 99) when cond holds proves immediate vs register
        core.ctx_mut().x[5] = 99;
        core.ctx_mut().pstate = Pstate::default().with_nzcv(true, false, false, false);
        run_dp_reg(&mut core, enc_ccmp(true, true, true, 5, 0x4, 1, 0b0000));
        assert!(core.ctx().pstate.z());
        assert!(core.ctx().pstate.c());

        // CCMN W1, #3, #0b0110, EQ when Z=1 (cond holds): 5 + 3 = 8 -> all flags 0
        run_dp_reg(&mut core, enc_ccmp(false, false, true, 3, 0x0, 1, 0b0110));
        assert!(!core.ctx().pstate.n());
        assert!(!core.ctx().pstate.z());
        assert!(!core.ctx().pstate.c());
        assert!(!core.ctx().pstate.v());

        // CSEL / CSINC / CSINV / CSNEG (cond true vs false, 32-bit and 64-bit)
        core.ctx_mut().x[3] = 0x1111_2222_3333_4444;
        core.ctx_mut().x[4] = 0x0000_0000_0000_0009;
        // Z=0 -> EQ false, NE true
        run_dp_reg(&mut core, enc_csel(true, false, 0, 4, 0x1, 3, 0)); // CSEL NE -> X3
        assert_eq!(core.ctx().x[0], 0x1111_2222_3333_4444);
        run_dp_reg(&mut core, enc_csel(true, false, 0, 4, 0x0, 3, 0)); // CSEL EQ -> X4
        assert_eq!(core.ctx().x[0], 9);
        run_dp_reg(&mut core, enc_csel(true, false, 1, 4, 0x0, 3, 0)); // CSINC EQ -> X4 + 1
        assert_eq!(core.ctx().x[0], 10);
        run_dp_reg(&mut core, enc_csel(true, true, 0, 4, 0x0, 3, 0)); // CSINV EQ -> !X4
        assert_eq!(core.ctx().x[0], !9u64);
        run_dp_reg(&mut core, enc_csel(true, true, 1, 4, 0x0, 3, 0)); // CSNEG EQ -> -9
        assert_eq!(core.ctx().x[0], (-9i64).cast_unsigned());
        run_dp_reg(&mut core, enc_csel(false, true, 1, 4, 0x0, 3, 0)); // 32-bit CSNEG -> 0xFFFF_FFF7
        assert_eq!(core.ctx().x[0], (-9i32).cast_unsigned().into());
    }

    #[test]
    fn udiv_sdiv_and_variable_shifts() {
        // Unallocated & deferred checks for 2-source
        assert_eq!(
            decode_a64(enc_two_src(true, 2, 1, 2, 0) | (1 << 29)),
            DecodeOutcome::Undefined // S=1
        );
        assert_eq!(
            decode_a64(enc_two_src(true, 1, 1, 2, 0)),
            DecodeOutcome::Undefined // unknown 2-src opcode
        );
        // CRC32*: valid sf=0 B/H/W & sf=1 X -> Decoded; unallocated sf=1 B/H/W & sf=0 X -> Undefined
        for opc in [16u32, 17, 18, 20, 21, 22] {
            assert!(matches!(
                decode_a64(enc_two_src(false, opc, 1, 2, 0)),
                DecodeOutcome::Decoded(DecodedInst::DpReg(DpRegInst::TwoSrc {
                    op: TwoSrcOp::Crc32 { .. },
                    ..
                }))
            ));
            assert_eq!(
                decode_a64(enc_two_src(true, opc, 1, 2, 0)),
                DecodeOutcome::Undefined
            );
        }
        for opc in [19u32, 23] {
            assert!(matches!(
                decode_a64(enc_two_src(true, opc, 1, 2, 0)),
                DecodeOutcome::Decoded(DecodedInst::DpReg(DpRegInst::TwoSrc {
                    op: TwoSrcOp::Crc32 { .. },
                    ..
                }))
            ));
            assert_eq!(
                decode_a64(enc_two_src(false, opc, 1, 2, 0)),
                DecodeOutcome::Undefined
            );
        }
        assert_eq!(
            decode_a64(enc_two_src(true, 12, 1, 2, 0)),
            DecodeOutcome::Unsupported // PACGA 64b
        );
        assert_eq!(
            decode_a64(enc_two_src(false, 12, 1, 2, 0)),
            DecodeOutcome::Undefined // PACGA 32b invalid
        );
        assert_eq!(
            decode_a64(0xDA20_0000),
            DecodeOutcome::Undefined // op0=0xD, op2=0b0001
        );

        let mut core = InterpA64::new();
        // UDIV / SDIV: normal, div-by-0 -> 0, INT_MIN / -1 -> INT_MIN (32b and 64b)
        core.ctx_mut().x[1] = 100;
        core.ctx_mut().x[2] = 7;
        run_dp_reg(&mut core, enc_two_src(true, 2, 2, 1, 0)); // UDIV 64
        assert_eq!(core.ctx().x[0], 14);
        run_dp_reg(&mut core, enc_two_src(false, 2, 2, 1, 0)); // UDIV 32
        assert_eq!(core.ctx().x[0], 14);
        core.ctx_mut().x[2] = 0;
        run_dp_reg(&mut core, enc_two_src(true, 2, 2, 1, 0)); // UDIV / 0
        assert_eq!(core.ctx().x[0], 0);
        run_dp_reg(&mut core, enc_two_src(true, 3, 2, 1, 0)); // SDIV / 0
        assert_eq!(core.ctx().x[0], 0);
        run_dp_reg(&mut core, enc_two_src(false, 3, 2, 1, 0)); // SDIV32 / 0
        assert_eq!(core.ctx().x[0], 0);

        core.ctx_mut().x[1] = i64::MIN.cast_unsigned();
        core.ctx_mut().x[2] = u64::MAX; // -1
        run_dp_reg(&mut core, enc_two_src(true, 3, 2, 1, 0)); // SDIV64 INT_MIN / -1
        assert_eq!(core.ctx().x[0], i64::MIN.cast_unsigned());
        core.ctx_mut().x[1] = u64::from(i32::MIN.cast_unsigned());
        run_dp_reg(&mut core, enc_two_src(false, 3, 2, 1, 0)); // SDIV32 INT_MIN / -1
        assert_eq!(core.ctx().x[0], u64::from(i32::MIN.cast_unsigned()));

        // Variable shifts (LSLV/LSRV/ASRV/RORV) masking shift count
        core.ctx_mut().x[1] = 0x8000_0000_8000_0001;
        core.ctx_mut().x[2] = 68; // 68 & 63 = 4; 68 & 31 = 4
        run_dp_reg(&mut core, enc_two_src(true, 8, 2, 1, 0));
        assert_eq!(core.ctx().x[0], core.ctx().x[1] << 4);
        run_dp_reg(&mut core, enc_two_src(true, 9, 2, 1, 0));
        assert_eq!(core.ctx().x[0], core.ctx().x[1] >> 4);
        run_dp_reg(&mut core, enc_two_src(true, 10, 2, 1, 0));
        assert_eq!(
            core.ctx().x[0],
            (core.ctx().x[1].cast_signed() >> 4).cast_unsigned()
        );
        run_dp_reg(&mut core, enc_two_src(true, 11, 2, 1, 0));
        assert_eq!(core.ctx().x[0], core.ctx().x[1].rotate_right(4));
        run_dp_reg(&mut core, enc_two_src(false, 8, 2, 1, 0));
        assert_eq!(core.ctx().x[0], u64::from(0x8000_0001u32 << 4));
        run_dp_reg(&mut core, enc_two_src(false, 9, 2, 1, 0));
        assert_eq!(core.ctx().x[0], u64::from(0x8000_0001u32 >> 4));
        run_dp_reg(&mut core, enc_two_src(false, 10, 2, 1, 0));
        assert_eq!(
            core.ctx().x[0],
            u64::from((0x8000_0001u32.cast_signed() >> 4).cast_unsigned())
        );
        run_dp_reg(&mut core, enc_two_src(false, 11, 2, 1, 0));
        assert_eq!(core.ctx().x[0], u64::from(0x8000_0001u32.rotate_right(4)));
    }

    #[test]
    fn crc32_and_crc32c_match_standard_check_vectors() {
        // Standard "123456789" check values: IEEE 802.3 = 0xCBF4_3926, Castagnoli = 0xE306_9283.
        let mut core = InterpA64::new();
        let bytes = b"123456789";

        // Byte-by-byte via CRC32B (opc=16) and CRC32CB (opc=20).
        for (opc, want) in [(16u32, 0xCBF4_3926u64), (20u32, 0xE306_9283u64)] {
            core.ctx_mut().x[0] = 0xFFFF_FFFF_FFFF_FFFF; // upper 32 bits must be ignored/zeroed
            for &b in bytes {
                core.ctx_mut().x[1] = 0xFFFF_FF00 | u64::from(b);
                run_dp_reg(&mut core, enc_two_src(false, opc, 1, 0, 0));
            }
            assert_eq!(core.ctx().x[0] ^ 0xFFFF_FFFF, want);
        }

        // Combined X (8 bytes) + B (1 byte) via CRC32X/CRC32B and CRC32CX/CRC32CB.
        let first8 = u64::from_le_bytes(*b"12345678");
        for (opc_x, opc_b, want) in [
            (19u32, 16u32, 0xCBF4_3926u64),
            (23u32, 20u32, 0xE306_9283u64),
        ] {
            core.ctx_mut().x[0] = 0xFFFF_FFFF;
            core.ctx_mut().x[1] = first8;
            run_dp_reg(&mut core, enc_two_src(true, opc_x, 1, 0, 0));
            core.ctx_mut().x[1] = u64::from(b'9');
            run_dp_reg(&mut core, enc_two_src(false, opc_b, 1, 0, 0));
            assert_eq!(core.ctx().x[0] ^ 0xFFFF_FFFF, want);
        }

        // Combined W (4 bytes) + H (2 bytes) + H (2 bytes) + B (1 byte).
        for (opc_w, opc_h, opc_b, want) in [
            (18u32, 17u32, 16u32, 0xCBF4_3926u64),
            (22u32, 21u32, 20u32, 0xE306_9283u64),
        ] {
            core.ctx_mut().x[0] = 0xFFFF_FFFF;
            core.ctx_mut().x[1] = u64::from(u32::from_le_bytes(*b"1234"));
            run_dp_reg(&mut core, enc_two_src(false, opc_w, 1, 0, 0));
            core.ctx_mut().x[1] = u64::from(u16::from_le_bytes(*b"56"));
            run_dp_reg(&mut core, enc_two_src(false, opc_h, 1, 0, 0));
            core.ctx_mut().x[1] = u64::from(u16::from_le_bytes(*b"78"));
            run_dp_reg(&mut core, enc_two_src(false, opc_h, 1, 0, 0));
            core.ctx_mut().x[1] = u64::from(b'9');
            run_dp_reg(&mut core, enc_two_src(false, opc_b, 1, 0, 0));
            assert_eq!(core.ctx().x[0] ^ 0xFFFF_FFFF, want);
        }
    }

    #[test]
    fn multiply_three_src_ops() {
        assert_eq!(
            decode_a64(enc_three_src(false, 1, false, 1, 2, 3, 0)),
            DecodeOutcome::Undefined // SMADDL with sf=0
        );
        assert_eq!(
            decode_a64(enc_three_src(true, 2, true, 1, 31, 3, 0)),
            DecodeOutcome::Undefined // SMULH with o0=1
        );
        assert_eq!(
            decode_a64(enc_three_src(true, 2, false, 1, 0, 3, 0)),
            DecodeOutcome::Undefined // SMULH with Ra != 31
        );
        assert_eq!(
            decode_a64(enc_three_src(true, 6, false, 1, 0, 3, 0)),
            DecodeOutcome::Undefined // UMULH with Ra != 31
        );
        assert_eq!(
            decode_a64(enc_three_src(true, 0, false, 1, 2, 3, 0) | (1 << 29)),
            DecodeOutcome::Undefined // op54 != 0
        );

        let mut core = InterpA64::new();
        core.ctx_mut().x[3] = 100; // Ra
        core.ctx_mut().x[4] = (-3i64).cast_unsigned(); // Rn
        core.ctx_mut().x[5] = 7; // Rm
        run_dp_reg(&mut core, enc_three_src(true, 0, false, 5, 3, 4, 0)); // MADD64: 100 + (-21) = 79
        assert_eq!(core.ctx().x[0], 79);
        run_dp_reg(&mut core, enc_three_src(true, 0, true, 5, 3, 4, 0)); // MSUB64: 100 - (-21) = 121
        assert_eq!(core.ctx().x[0], 121);
        run_dp_reg(&mut core, enc_three_src(false, 0, false, 5, 3, 4, 0)); // MADD32
        assert_eq!(core.ctx().x[0], 79);
        run_dp_reg(&mut core, enc_three_src(true, 1, false, 5, 3, 4, 0)); // SMADDL: 100 + (-3 * 7) = 79
        assert_eq!(core.ctx().x[0], 79);
        run_dp_reg(&mut core, enc_three_src(true, 1, true, 5, 3, 4, 0)); // SMSUBL: 100 - (-21) = 121
        assert_eq!(core.ctx().x[0], 121);
        core.ctx_mut().x[4] = 0xFFFF_FFFF; // u32::MAX
        core.ctx_mut().x[5] = 2;
        run_dp_reg(&mut core, enc_three_src(true, 5, false, 5, 3, 4, 0)); // UMADDL: 100 + 2*u32::MAX
        assert_eq!(core.ctx().x[0], 100 + 2 * u64::from(u32::MAX));
        run_dp_reg(&mut core, enc_three_src(true, 5, true, 5, 3, 4, 0)); // UMSUBL
        assert_eq!(
            core.ctx().x[0],
            100u64.wrapping_sub(2 * u64::from(u32::MAX))
        );
        core.ctx_mut().x[4] = u64::MAX; // -1 signed, u64::MAX unsigned
        core.ctx_mut().x[5] = 2;
        run_dp_reg(&mut core, enc_three_src(true, 2, false, 5, 31, 4, 0)); // SMULH(-1, 2) = -1
        assert_eq!(core.ctx().x[0], u64::MAX);
        run_dp_reg(&mut core, enc_three_src(true, 6, false, 5, 31, 4, 0)); // UMULH(u64::MAX, 2) = 1
        assert_eq!(core.ctx().x[0], 1);
    }

    #[test]
    fn one_src_and_pauth_ops() {
        assert_eq!(
            decode_a64(enc_one_src(false, 0, 3, 1, 0)),
            DecodeOutcome::Undefined // REV64 in 32-bit is Undefined
        );
        // PAuth 1-source (rm == 1, sf == 1): opcodes 0..=7 any Rn; 8..=17 require Rn == 31; >= 18 Undefined
        for opc in [0u32, 7] {
            assert_eq!(
                decode_a64(enc_one_src(true, 1, opc, 1, 0)),
                DecodeOutcome::Unsupported
            );
        }
        for opc in [8u32, 16, 17] {
            assert_eq!(
                decode_a64(enc_one_src(true, 1, opc, 31, 0)),
                DecodeOutcome::Unsupported // PACIZA, XPACI, XPACD
            );
            assert_eq!(
                decode_a64(enc_one_src(true, 1, opc, 1, 0)),
                DecodeOutcome::Undefined // Rn != 31
            );
        }
        assert_eq!(
            decode_a64(enc_one_src(true, 1, 18, 31, 0)),
            DecodeOutcome::Undefined // opcode >= 18
        );
        assert_eq!(
            decode_a64(enc_one_src(false, 1, 0, 1, 0)),
            DecodeOutcome::Undefined // sf == 0
        );
        assert_eq!(
            decode_a64(enc_one_src(true, 2, 0, 1, 0)),
            DecodeOutcome::Undefined
        );

        let mut core = InterpA64::new();

        // 1-source: RBIT, REV16, REV32, REV, CLZ, CLS (32b & 64b)
        core.ctx_mut().x[6] = 0x0123_4567_89AB_CDEF;
        run_dp_reg(&mut core, enc_one_src(true, 0, 0, 6, 0)); // RBIT 64
        assert_eq!(core.ctx().x[0], 0x0123_4567_89AB_CDEFu64.reverse_bits());
        run_dp_reg(&mut core, enc_one_src(false, 0, 0, 6, 0)); // RBIT 32
        assert_eq!(core.ctx().x[0], u64::from(0x89AB_CDEFu32.reverse_bits()));
        run_dp_reg(&mut core, enc_one_src(true, 0, 1, 6, 0)); // REV16 64
        assert_eq!(core.ctx().x[0], 0x2301_6745_AB89_EFCD);
        run_dp_reg(&mut core, enc_one_src(false, 0, 1, 6, 0)); // REV16 32
        assert_eq!(core.ctx().x[0], 0xAB89_EFCD);
        run_dp_reg(&mut core, enc_one_src(true, 0, 2, 6, 0)); // REV32 64
        assert_eq!(core.ctx().x[0], 0x6745_2301_EFCD_AB89);
        run_dp_reg(&mut core, enc_one_src(false, 0, 2, 6, 0)); // REV 32
        assert_eq!(core.ctx().x[0], 0xEFCD_AB89);
        run_dp_reg(&mut core, enc_one_src(true, 0, 3, 6, 0)); // REV 64
        assert_eq!(core.ctx().x[0], 0xEFCD_AB89_6745_2301);
        run_dp_reg(&mut core, enc_one_src(true, 0, 4, 6, 0)); // CLZ 64 (0x0123... -> 7 leading zeros)
        assert_eq!(core.ctx().x[0], 7);
        run_dp_reg(&mut core, enc_one_src(false, 0, 4, 6, 0)); // CLZ 32 (0x89AB... -> 0 leading zeros)
        assert_eq!(core.ctx().x[0], 0);
        // CLS 64 & 32 (both positive and negative sign bits, plus 0 / -1)
        core.ctx_mut().x[7] = 0xE000_0000_0000_0000;
        run_dp_reg(&mut core, enc_one_src(true, 0, 5, 7, 0)); // CLS 64 negative -> 2
        assert_eq!(core.ctx().x[0], 2);
        core.ctx_mut().x[7] = 0x0FFF_FFFF_FFFF_FFFF;
        run_dp_reg(&mut core, enc_one_src(true, 0, 5, 7, 0)); // CLS 64 positive -> 3
        assert_eq!(core.ctx().x[0], 3);
        core.ctx_mut().x[7] = 0xE000_0000;
        run_dp_reg(&mut core, enc_one_src(false, 0, 5, 7, 0)); // CLS 32 negative -> 2
        assert_eq!(core.ctx().x[0], 2);
        core.ctx_mut().x[7] = 0;
        run_dp_reg(&mut core, enc_one_src(false, 0, 5, 7, 0)); // CLS 32 zero -> 31
        assert_eq!(core.ctx().x[0], 31);
    }
}
