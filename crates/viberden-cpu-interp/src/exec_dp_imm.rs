//! Decoding and execution of A64 Data Processing — Immediate instructions.

use viberden_types::addr::GuestVAddr;
use viberden_types::cpu::Pstate;

use crate::core::{ExecStep, InterpA64};
use crate::decode::{DecodeOutcome, DecodedInst, low_u8, low_u16, sign_extend};

/// Logical operation kind shared by immediate and shifted-register logical instructions.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum LogicOp {
    And,
    Orr,
    Eor,
    Ands,
}

/// Move-wide immediate operation kind (`MOVN`/`MOVZ`/`MOVK`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum MoveWideOp {
    Movn,
    Movz,
    Movk,
}

/// Bitfield operation kind (`SBFM`/`BFM`/`UBFM`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum BitfieldOp {
    Sbfm,
    Bfm,
    Ubfm,
}

/// Decoded fields for `SBFM`/`BFM`/`UBFM`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct BitfieldArgs {
    pub(crate) rd: u8,
    pub(crate) rn: u8,
    pub(crate) rot: u8,
    pub(crate) size_bits: u8,
    pub(crate) wmask: u64,
    pub(crate) tmask: u64,
    pub(crate) is_64: bool,
    pub(crate) op: BitfieldOp,
}

/// Decoded A64 Data Processing — Immediate instruction.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum DpImmInst {
    PcRel {
        rd: u8,
        imm: i64,
        is_page: bool,
    },
    AddSub {
        rd: u8,
        rn: u8,
        imm: u64,
        is_64: bool,
        is_sub: bool,
        set_flags: bool,
    },
    Logical {
        rd: u8,
        rn: u8,
        imm: u64,
        is_64: bool,
        op: LogicOp,
    },
    MoveWide {
        rd: u8,
        imm16: u16,
        shift: u32,
        is_64: bool,
        op: MoveWideOp,
    },
    Bitfield(BitfieldArgs),
    Extract {
        rd: u8,
        rn: u8,
        rm: u8,
        lsb: u32,
        is_64: bool,
    },
}

/// Extracts the lowest 32 bits of a `u64` without truncating `as` casts.
pub(crate) const fn low_u32(val: u64) -> u32 {
    let [b0, b1, b2, b3, _, _, _, _] = val.to_le_bytes();
    u32::from_le_bytes([b0, b1, b2, b3])
}

/// Masks `val` to 32 bits when `!is_64`, preserving all 64 bits when `is_64`.
pub(crate) const fn mask_width(val: u64, is_64: bool) -> u64 {
    if is_64 { val } else { val & 0xFFFF_FFFF }
}

/// Updates the `NZCV` flags in `core.ctx_mut().pstate`, preserving all other `PSTATE` bits.
pub(crate) const fn apply_nzcv(core: &mut InterpA64, flags: Pstate) {
    let ctx = core.ctx_mut();
    ctx.pstate = ctx
        .pstate
        .with_nzcv(flags.n(), flags.z(), flags.c(), flags.v());
}

/// Exact ARMv8-A `AddWithCarry(x, y, carry_in)` for 32-bit and 64-bit widths.
pub(crate) fn add_with_carry(x: u64, y: u64, carry_in: bool, is_64: bool) -> (u64, Pstate) {
    if is_64 {
        let unsigned_sum = u128::from(x)
            .wrapping_add(u128::from(y))
            .wrapping_add(u128::from(carry_in));
        let [b0, b1, b2, b3, b4, b5, b6, b7, ..] = unsigned_sum.to_le_bytes();
        let result = u64::from_le_bytes([b0, b1, b2, b3, b4, b5, b6, b7]);
        let signed_sum = i128::from(x.cast_signed())
            .wrapping_add(i128::from(y.cast_signed()))
            .wrapping_add(i128::from(carry_in));
        let flags = Pstate::default().with_nzcv(
            (result >> 63) != 0,
            result == 0,
            (unsigned_sum >> 64) != 0,
            signed_sum != i128::from(result.cast_signed()),
        );
        (result, flags)
    } else {
        let x32 = low_u32(x);
        let y32 = low_u32(y);
        let unsigned_sum = u64::from(x32)
            .wrapping_add(u64::from(y32))
            .wrapping_add(u64::from(carry_in));
        let res32 = low_u32(unsigned_sum);
        let signed_sum = i64::from(x32.cast_signed())
            .wrapping_add(i64::from(y32.cast_signed()))
            .wrapping_add(i64::from(carry_in));
        let flags = Pstate::default().with_nzcv(
            (res32 >> 31) != 0,
            res32 == 0,
            (unsigned_sum >> 32) != 0,
            signed_sum != i64::from(res32.cast_signed()),
        );
        (u64::from(res32), flags)
    }
}

const fn ones_mask(bits: u32) -> u64 {
    if bits == 64 {
        u64::MAX
    } else {
        1u64.wrapping_shl(bits).wrapping_sub(1)
    }
}

const fn ror_esize(val: u64, shift: u32, esize: u32) -> u64 {
    let mask = ones_mask(esize);
    (val.wrapping_shr(shift) | val.wrapping_shl(esize.wrapping_sub(shift))) & mask
}

const fn replicate_esize(val: u64, esize: u32) -> u64 {
    match esize {
        2 => val.wrapping_mul(0x5555_5555_5555_5555),
        4 => val.wrapping_mul(0x1111_1111_1111_1111),
        8 => val.wrapping_mul(0x0101_0101_0101_0101),
        16 => val.wrapping_mul(0x0001_0001_0001_0001),
        32 => val.wrapping_mul(0x0000_0001_0000_0001),
        _ => val,
    }
}

/// Exact ARMv8-A `DecodeBitMasks(immN, imms, immr, immediate)` returning `(wmask, tmask)`.
///
/// Returns `None` for architecturally unallocated encodings (`len < 1`, or all-ones `s == levels`
/// when `immediate == true`).
pub(crate) fn decode_bit_masks(
    imm_n: bool,
    size_bits: u8,
    rot: u8,
    immediate: bool,
) -> Option<(u64, u64)> {
    let combined = (u32::from(imm_n) << 6).wrapping_add(u32::from((!size_bits) & 0x3F));
    if combined == 0 {
        return None;
    }
    let len = 31u32.wrapping_sub(combined.leading_zeros());
    if len < 1 {
        return None;
    }
    let levels = 1u32.wrapping_shl(len).wrapping_sub(1);
    let s = u32::from(size_bits) & levels;
    if immediate && s == levels {
        return None;
    }
    let r = u32::from(rot) & levels;
    let diff = s.wrapping_sub(r) & levels;
    let esize = 1u32.wrapping_shl(len);
    let welem = ones_mask(s.wrapping_add(1));
    let telem = ones_mask(diff.wrapping_add(1));
    let wmask = replicate_esize(ror_esize(welem, r, esize), esize);
    let tmask = replicate_esize(telem, esize);
    Some((wmask, tmask))
}

fn decode_logical_imm(op: u32, is_64: bool, rd: u8, rn: u8) -> DecodeOutcome {
    let imm_n = ((op >> 22) & 1) != 0;
    if !is_64 && imm_n {
        return DecodeOutcome::Undefined;
    }
    let rot = low_u8((op >> 16) & 0x3F);
    let size_bits = low_u8((op >> 10) & 0x3F);
    let Some((wmask, _)) = decode_bit_masks(imm_n, size_bits, rot, true) else {
        return DecodeOutcome::Undefined;
    };
    let logic_op = match (op >> 29) & 0x3 {
        0 => LogicOp::And,
        1 => LogicOp::Orr,
        2 => LogicOp::Eor,
        _ => LogicOp::Ands,
    };
    DecodeOutcome::Decoded(DecodedInst::DpImm(DpImmInst::Logical {
        rd,
        rn,
        imm: mask_width(wmask, is_64),
        is_64,
        op: logic_op,
    }))
}

fn decode_bitfield(op: u32, is_64: bool, rd: u8, rn: u8) -> DecodeOutcome {
    let imm_n = ((op >> 22) & 1) != 0;
    let rot = low_u8((op >> 16) & 0x3F);
    let size_bits = low_u8((op >> 10) & 0x3F);
    if imm_n != is_64 || (!is_64 && (rot >= 32 || size_bits >= 32)) {
        return DecodeOutcome::Undefined;
    }
    let bf_op = match (op >> 29) & 0x3 {
        0 => BitfieldOp::Sbfm,
        1 => BitfieldOp::Bfm,
        2 => BitfieldOp::Ubfm,
        _ => return DecodeOutcome::Undefined,
    };
    let Some((wmask, tmask)) = decode_bit_masks(imm_n, size_bits, rot, false) else {
        return DecodeOutcome::Undefined;
    };
    DecodeOutcome::Decoded(DecodedInst::DpImm(DpImmInst::Bitfield(BitfieldArgs {
        rd,
        rn,
        rot,
        size_bits,
        wmask: mask_width(wmask, is_64),
        tmask: mask_width(tmask, is_64),
        is_64,
        op: bf_op,
    })))
}

/// Decodes A64 Data Processing — Immediate (`op0 = bits[28:25] in {0x8, 0x9}`).
pub(crate) fn decode_dp_imm(op: u32) -> DecodeOutcome {
    let op0_dp = (op >> 23) & 0x7;
    let is_64 = (op >> 31) != 0;
    let rd = low_u8(op & 0x1F);
    let rn = low_u8((op >> 5) & 0x1F);

    match op0_dp {
        // ADR / ADRP
        0b000 | 0b001 => {
            let immlo = (op >> 29) & 0x3;
            let immhi = (op >> 5) & 0x7_FFFF;
            let imm = sign_extend((immhi << 2).wrapping_add(immlo), 21);
            DecodeOutcome::Decoded(DecodedInst::DpImm(DpImmInst::PcRel {
                rd,
                imm,
                is_page: is_64,
            }))
        }
        // ADD / ADDS / SUB / SUBS (immediate)
        0b010 => {
            let is_sub = ((op >> 30) & 1) != 0;
            let set_flags = ((op >> 29) & 1) != 0;
            let shift_12 = ((op >> 22) & 1) != 0;
            let imm12 = u64::from((op >> 10) & 0xFFF);
            let imm = if shift_12 { imm12 << 12 } else { imm12 };
            DecodeOutcome::Decoded(DecodedInst::DpImm(DpImmInst::AddSub {
                rd,
                rn,
                imm,
                is_64,
                is_sub,
                set_flags,
            }))
        }
        // Unallocated (MTE ADDG/SUBG absent on Cortex-A78C).
        0b011 => DecodeOutcome::Undefined,
        0b100 => decode_logical_imm(op, is_64, rd, rn),
        // MOVN / MOVZ / MOVK
        0b101 => {
            let hw = (op >> 21) & 0x3;
            if !is_64 && hw >= 2 {
                return DecodeOutcome::Undefined;
            }
            let move_op = match (op >> 29) & 0x3 {
                0 => MoveWideOp::Movn,
                2 => MoveWideOp::Movz,
                3 => MoveWideOp::Movk,
                _ => return DecodeOutcome::Undefined,
            };
            let imm16 = low_u16((op >> 5) & 0xFFFF);
            DecodeOutcome::Decoded(DecodedInst::DpImm(DpImmInst::MoveWide {
                rd,
                imm16,
                shift: hw.wrapping_mul(16),
                is_64,
                op: move_op,
            }))
        }
        0b110 => decode_bitfield(op, is_64, rd, rn),
        // EXTR
        _ => {
            let op21 = (op >> 29) & 0x3;
            let imm_n = ((op >> 22) & 1) != 0;
            let o0 = ((op >> 21) & 1) != 0;
            let lsb = (op >> 10) & 0x3F;
            if op21 != 0 || o0 || imm_n != is_64 || (!is_64 && lsb >= 32) {
                return DecodeOutcome::Undefined;
            }
            let rm = low_u8((op >> 16) & 0x1F);
            DecodeOutcome::Decoded(DecodedInst::DpImm(DpImmInst::Extract {
                rd,
                rn,
                rm,
                lsb,
                is_64,
            }))
        }
    }
}

fn exec_logical_imm(core: &mut InterpA64, rd: u8, rn: u8, imm: u64, is_64: bool, op: LogicOp) {
    let op1 = mask_width(core.read_gpr_or_zr(rn), is_64);
    let res = match op {
        LogicOp::And | LogicOp::Ands => op1 & imm,
        LogicOp::Orr => op1 | imm,
        LogicOp::Eor => op1 ^ imm,
    };
    if matches!(op, LogicOp::Ands) {
        let sign_shift = if is_64 { 63u32 } else { 31u32 };
        let flags =
            Pstate::default().with_nzcv(((res >> sign_shift) & 1) != 0, res == 0, false, false);
        apply_nzcv(core, flags);
        core.write_gpr_or_zr(rd, res);
    } else {
        core.write_gpr_or_sp(rd, res);
    }
}

fn exec_bitfield(core: &mut InterpA64, bf: BitfieldArgs) {
    let src = mask_width(core.read_gpr_or_zr(bf.rn), bf.is_64);
    let dst = if matches!(bf.op, BitfieldOp::Bfm) {
        mask_width(core.read_gpr_or_zr(bf.rd), bf.is_64)
    } else {
        0
    };
    let rotated = if bf.is_64 {
        src.rotate_right(u32::from(bf.rot))
    } else {
        u64::from(low_u32(src).rotate_right(u32::from(bf.rot)))
    };
    let bot = (dst & !bf.wmask).wrapping_add(rotated & bf.wmask);
    let top = if matches!(bf.op, BitfieldOp::Sbfm) {
        if ((src.wrapping_shr(u32::from(bf.size_bits))) & 1) != 0 {
            u64::MAX
        } else {
            0
        }
    } else {
        dst
    };
    let res = mask_width((top & !bf.tmask).wrapping_add(bot & bf.tmask), bf.is_64);
    core.write_gpr_or_zr(bf.rd, res);
}

/// Executes a decoded Data Processing — Immediate instruction on `core`.
pub(crate) fn execute(core: &mut InterpA64, pc: GuestVAddr, inst: DpImmInst) -> ExecStep {
    let next_seq = GuestVAddr::new(pc.get().wrapping_add(4));
    match inst {
        DpImmInst::PcRel { rd, imm, is_page } => {
            let result = if is_page {
                (pc.get() & !0xFFF).wrapping_add_signed(imm.wrapping_shl(12))
            } else {
                pc.get().wrapping_add_signed(imm)
            };
            core.write_gpr_or_zr(rd, result);
        }
        DpImmInst::AddSub {
            rd,
            rn,
            imm,
            is_64,
            is_sub,
            set_flags,
        } => {
            let op1 = core.read_gpr_or_sp(rn);
            let op2 = if is_sub { !imm } else { imm };
            let (res, flags) = add_with_carry(op1, op2, is_sub, is_64);
            if set_flags {
                apply_nzcv(core, flags);
                core.write_gpr_or_zr(rd, res);
            } else {
                core.write_gpr_or_sp(rd, res);
            }
        }
        DpImmInst::Logical {
            rd,
            rn,
            imm,
            is_64,
            op,
        } => exec_logical_imm(core, rd, rn, imm, is_64, op),
        DpImmInst::MoveWide {
            rd,
            imm16,
            shift,
            is_64,
            op,
        } => {
            let shifted = u64::from(imm16).wrapping_shl(shift);
            let res = match op {
                MoveWideOp::Movn => mask_width(!shifted, is_64),
                MoveWideOp::Movz => shifted,
                MoveWideOp::Movk => {
                    let old = mask_width(core.read_gpr_or_zr(rd), is_64);
                    let clear_mask = !(0xFFFFu64.wrapping_shl(shift));
                    (old & clear_mask).wrapping_add(shifted)
                }
            };
            core.write_gpr_or_zr(rd, res);
        }
        DpImmInst::Bitfield(bf) => exec_bitfield(core, bf),
        DpImmInst::Extract {
            rd,
            rn,
            rm,
            lsb,
            is_64,
        } => {
            let hi = mask_width(core.read_gpr_or_zr(rn), is_64);
            let lo = mask_width(core.read_gpr_or_zr(rm), is_64);
            let width = if is_64 { 64u32 } else { 32u32 };
            let res = if lsb == 0 {
                lo
            } else {
                mask_width(
                    lo.wrapping_shr(lsb)
                        .wrapping_add(hi.wrapping_shl(width.wrapping_sub(lsb))),
                    is_64,
                )
            };
            core.write_gpr_or_zr(rd, res);
        }
    }
    ExecStep::NextPc(next_seq)
}

#[cfg(test)]
mod tests {
    use viberden_types::cpu::{CpuContext, Pstate};

    use super::*;
    use crate::decode::decode_a64;

    const PC: GuestVAddr = GuestVAddr::new(0x0000_0008_0000_1ABC);

    fn run_dp_imm(core: &mut InterpA64, pc: GuestVAddr, opcode: u32) {
        let decoded = decode_a64(opcode);
        assert!(
            matches!(decoded, DecodeOutcome::Decoded(DecodedInst::DpImm(_))),
            "expected DpImm for opcode {opcode:#010x}, got {decoded:?}"
        );
        if let DecodeOutcome::Decoded(DecodedInst::DpImm(inst)) = decoded {
            let step = execute(core, pc, inst);
            assert_eq!(
                step,
                ExecStep::NextPc(GuestVAddr::new(pc.get().wrapping_add(4)))
            );
        }
    }

    fn enc_pcrel(is_page: bool, imm21: i32, rd: u8) -> u32 {
        let u = imm21.cast_unsigned() & 0x1F_FFFF;
        let op = u32::from(is_page) << 31;
        let immlo = (u & 0x3) << 29;
        let immhi = ((u >> 2) & 0x7_FFFF) << 5;
        op | immlo | (0b1_0000 << 24) | immhi | (u32::from(rd) & 0x1F)
    }

    fn enc_add_sub_imm(is_64: bool, op_s: u32, sh: u32, imm12: u32, rn: u8, rd: u8) -> u32 {
        (u32::from(is_64) << 31)
            | ((op_s & 0x3) << 29)
            | (0b10_0010 << 23)
            | ((sh & 1) << 22)
            | ((imm12 & 0xFFF) << 10)
            | ((u32::from(rn) & 0x1F) << 5)
            | (u32::from(rd) & 0x1F)
    }

    fn enc_logical_imm(
        is_64: bool,
        opc: u32,
        n: bool,
        rot: u32,
        size_bits: u32,
        rn: u8,
        rd: u8,
    ) -> u32 {
        (u32::from(is_64) << 31)
            | ((opc & 0x3) << 29)
            | (0b10_0100 << 23)
            | (u32::from(n) << 22)
            | ((rot & 0x3F) << 16)
            | ((size_bits & 0x3F) << 10)
            | ((u32::from(rn) & 0x1F) << 5)
            | (u32::from(rd) & 0x1F)
    }

    fn enc_move_wide(is_64: bool, opc: u32, hw: u32, imm16: u16, rd: u8) -> u32 {
        (u32::from(is_64) << 31)
            | ((opc & 0x3) << 29)
            | (0b10_0101 << 23)
            | ((hw & 0x3) << 21)
            | (u32::from(imm16) << 5)
            | (u32::from(rd) & 0x1F)
    }

    fn enc_bitfield(
        is_64: bool,
        opc: u32,
        n: bool,
        rot: u32,
        size_bits: u32,
        rn: u8,
        rd: u8,
    ) -> u32 {
        (u32::from(is_64) << 31)
            | ((opc & 0x3) << 29)
            | (0b10_0110 << 23)
            | (u32::from(n) << 22)
            | ((rot & 0x3F) << 16)
            | ((size_bits & 0x3F) << 10)
            | ((u32::from(rn) & 0x1F) << 5)
            | (u32::from(rd) & 0x1F)
    }

    fn enc_extr(is_64: bool, flags_op21_n_o0: u32, rm: u8, lsb: u32, rn: u8, rd: u8) -> u32 {
        let op21 = (flags_op21_n_o0 >> 2) & 0x3;
        let n_bit = (flags_op21_n_o0 >> 1) & 1;
        let o0_bit = flags_op21_n_o0 & 1;
        (u32::from(is_64) << 31)
            | (op21 << 29)
            | (0b10_0111 << 23)
            | (n_bit << 22)
            | (o0_bit << 21)
            | ((u32::from(rm) & 0x1F) << 16)
            | ((lsb & 0x3F) << 10)
            | ((u32::from(rn) & 0x1F) << 5)
            | (u32::from(rd) & 0x1F)
    }

    #[test]
    fn adr_and_adrp_page_masking_and_sign_extension() {
        let mut core = InterpA64::new();
        // ADR X0, #+0x15
        run_dp_imm(&mut core, PC, enc_pcrel(false, 0x15, 0));
        assert_eq!(core.ctx().x[0], 0x0000_0008_0000_1AD1);

        // ADR X1, #-4
        run_dp_imm(&mut core, PC, enc_pcrel(false, -4, 1));
        assert_eq!(core.ctx().x[1], 0x0000_0008_0000_1AB8);

        // ADRP X2, #+3 pages (clears low 12 bits of PC first: 0x1ABC -> 0x1000)
        run_dp_imm(&mut core, PC, enc_pcrel(true, 3, 2));
        assert_eq!(core.ctx().x[2], 0x0000_0008_0000_4000);

        // ADRP X3, #-1 page
        run_dp_imm(&mut core, PC, enc_pcrel(true, -1, 3));
        assert_eq!(core.ctx().x[3], 0x0000_0008_0000_0000);

        // ADRP XZR discards write and never touches SP
        core.ctx_mut().sp = 0xDEAD_BEEF;
        run_dp_imm(&mut core, PC, enc_pcrel(true, 1, 31));
        assert_eq!(core.ctx().sp, 0xDEAD_BEEF);
    }

    #[test]
    fn add_sub_imm_sp_zr_shift_and_nzcv_flags() {
        let mut core = InterpA64::new();
        core.ctx_mut().sp = 0x1000;
        core.ctx_mut().pstate = Pstate::new(0x0000_03C0);

        // ADD SP, SP, #16 (non-flag-setting writes SP, leaves PSTATE untouched)
        run_dp_imm(&mut core, PC, enc_add_sub_imm(true, 0b00, 0, 16, 31, 31));
        assert_eq!(core.ctx().sp, 0x1010);
        assert_eq!(core.ctx().pstate.raw(), 0x0000_03C0);

        // SUB SP, SP, #(1 << 12)
        run_dp_imm(&mut core, PC, enc_add_sub_imm(true, 0b10, 1, 1, 31, 31));
        assert_eq!(core.ctx().sp, 0x0010);

        // SUBS XZR, SP, #0x10 -> Z=1, C=1, N=0, V=0; SP preserved; non-NZCV bits preserved
        run_dp_imm(&mut core, PC, enc_add_sub_imm(true, 0b11, 0, 0x10, 31, 31));
        assert_eq!(core.ctx().sp, 0x0010);
        assert!(!core.ctx().pstate.n());
        assert!(core.ctx().pstate.z());
        assert!(core.ctx().pstate.c());
        assert!(!core.ctx().pstate.v());
        assert_eq!(core.ctx().pstate.raw() & !Pstate::NZCV_MASK, 0x0000_03C0);

        // 64-bit signed overflow: ADDS X0, X1, #1 where X1 = i64::MAX
        core.ctx_mut().x[1] = i64::MAX.cast_unsigned();
        run_dp_imm(&mut core, PC, enc_add_sub_imm(true, 0b01, 0, 1, 1, 0));
        assert_eq!(core.ctx().x[0], i64::MIN.cast_unsigned());
        assert!(core.ctx().pstate.n());
        assert!(!core.ctx().pstate.z());
        assert!(!core.ctx().pstate.c());
        assert!(core.ctx().pstate.v());

        // 64-bit unsigned carry: ADDS X0, X1, #1 where X1 = u64::MAX
        core.ctx_mut().x[1] = u64::MAX;
        run_dp_imm(&mut core, PC, enc_add_sub_imm(true, 0b01, 0, 1, 1, 0));
        assert_eq!(core.ctx().x[0], 0);
        assert!(!core.ctx().pstate.n());
        assert!(core.ctx().pstate.z());
        assert!(core.ctx().pstate.c());
        assert!(!core.ctx().pstate.v());

        // 32-bit signed overflow & upper-32 zero-extension: SUBS W0, W1, #1 with W1 = i32::MIN
        core.ctx_mut().x[1] = 0xDEAD_BEEF_8000_0000;
        run_dp_imm(&mut core, PC, enc_add_sub_imm(false, 0b11, 0, 1, 1, 0));
        assert_eq!(core.ctx().x[0], 0x7FFF_FFFF);
        assert!(!core.ctx().pstate.n());
        assert!(!core.ctx().pstate.z());
        assert!(core.ctx().pstate.c());
        assert!(core.ctx().pstate.v());

        // 32-bit borrow: SUBS W0, W1, #2 with W1 = 1 -> -1 (N=1, Z=0, C=0, V=0)
        core.ctx_mut().x[1] = 1;
        run_dp_imm(&mut core, PC, enc_add_sub_imm(false, 0b11, 0, 2, 1, 0));
        assert_eq!(core.ctx().x[0], 0xFFFF_FFFF);
        assert!(core.ctx().pstate.n());
        assert!(!core.ctx().pstate.z());
        assert!(!core.ctx().pstate.c());
        assert!(!core.ctx().pstate.v());

        // 32-bit unsigned carry: ADDS W0, W1, #1 with W1 = u32::MAX -> 0 (Z=1, C=1)
        core.ctx_mut().x[1] = u64::from(u32::MAX);
        run_dp_imm(&mut core, PC, enc_add_sub_imm(false, 0b01, 0, 1, 1, 0));
        assert_eq!(core.ctx().x[0], 0);
        assert!(!core.ctx().pstate.n());
        assert!(core.ctx().pstate.z());
        assert!(core.ctx().pstate.c());
        assert!(!core.ctx().pstate.v());
    }

    #[test]
    fn logical_imm_decode_bitmasks_valid_unallocated_and_flags() {
        // Unallocated DecodeBitMasks encodings -> Undefined
        assert_eq!(decode_bit_masks(false, 0b11_1111, 0, true), None); // combined == 0
        assert_eq!(decode_bit_masks(false, 0b11_1110, 0, true), None); // len == 0 < 1
        assert_eq!(decode_bit_masks(true, 0b11_1111, 0, true), None); // all-ones 64b
        assert_eq!(decode_bit_masks(false, 0b01_1111, 0, true), None); // all-ones 32b
        assert_eq!(
            decode_a64(enc_logical_imm(false, 0, true, 0, 0, 0, 0)),
            DecodeOutcome::Undefined // sf=0, N=1
        );
        assert_eq!(
            decode_a64(enc_logical_imm(false, 0, false, 0, 0b11_1111, 0, 0)),
            DecodeOutcome::Undefined
        );
        assert_eq!(
            decode_a64(enc_logical_imm(true, 0, true, 0, 0b11_1111, 0, 0)),
            DecodeOutcome::Undefined
        );

        // Cover all DecodeBitMasks element sizes (esize = 2, 4, 8, 16, 32, 64)
        assert_eq!(
            decode_bit_masks(false, 0b11_1100, 1, true).map(|(w, _)| w),
            Some(0xAAAA_AAAA_AAAA_AAAA) // esize = 2
        );
        assert_eq!(
            decode_bit_masks(false, 0b11_1000, 0, true).map(|(w, _)| w),
            Some(0x1111_1111_1111_1111) // esize = 4
        );
        assert_eq!(
            decode_bit_masks(false, 0b11_0000, 0, true).map(|(w, _)| w),
            Some(0x0101_0101_0101_0101) // esize = 8
        );
        assert_eq!(
            decode_bit_masks(false, 0b10_0000, 0, true).map(|(w, _)| w),
            Some(0x0001_0001_0001_0001) // esize = 16
        );
        assert_eq!(
            decode_bit_masks(false, 0b00_0000, 0, true).map(|(w, _)| w),
            Some(0x0000_0001_0000_0001) // esize = 32
        );
        assert_eq!(
            decode_bit_masks(true, 0b00_0000, 0, true).map(|(w, _)| w),
            Some(0x0000_0000_0000_0001) // esize = 64
        );

        let mut core = InterpA64::new();
        core.ctx_mut().x[1] = 0xFFFF_0000_1234_5678;
        core.ctx_mut().pstate = Pstate::default().with_nzcv(true, true, true, true);

        // AND SP, X1, #0x0000_0000_0000_00FF (N=1, imms=7, immr=0) -> writes SP
        run_dp_imm(&mut core, PC, enc_logical_imm(true, 0, true, 0, 7, 1, 31));
        assert_eq!(core.ctx().sp, 0x78);

        // ORR X2, XZR, #0x5555_5555_5555_5555 (N=0, imms=0b111100, immr=0) -> Rn=31 is XZR (0)
        run_dp_imm(
            &mut core,
            PC,
            enc_logical_imm(true, 1, false, 0, 0b11_1100, 31, 2),
        );
        assert_eq!(core.ctx().x[2], 0x5555_5555_5555_5555);

        // ORR with overlapping bits distinguishes | from ^
        run_dp_imm(
            &mut core,
            PC,
            enc_logical_imm(true, 1, false, 0, 0b11_1100, 2, 6),
        );
        assert_eq!(core.ctx().x[6], 0x5555_5555_5555_5555);

        // EOR with overlapping bits distinguishes ^ from |
        run_dp_imm(
            &mut core,
            PC,
            enc_logical_imm(true, 2, false, 0, 0b11_1100, 2, 6),
        );
        assert_eq!(core.ctx().x[6], 0);

        // EOR X3, X2, #0xAAAA_AAAA_AAAA_AAAA (N=0, imms=0b111100, immr=1) -> u64::MAX
        run_dp_imm(
            &mut core,
            PC,
            enc_logical_imm(true, 2, false, 1, 0b11_1100, 2, 3),
        );
        assert_eq!(core.ctx().x[3], u64::MAX);

        // ANDS XZR, X3, #0x8000_0000_0000_0000 (N=1, imms=0, immr=1) -> N=1, Z=0, C=0, V=0; SP preserved
        run_dp_imm(&mut core, PC, enc_logical_imm(true, 3, true, 1, 0, 3, 31));
        assert_eq!(core.ctx().sp, 0x78);
        assert!(core.ctx().pstate.n());
        assert!(!core.ctx().pstate.z());
        assert!(!core.ctx().pstate.c());
        assert!(!core.ctx().pstate.v());

        // 32-bit ANDS W4, W1, #0x8000_0000 (N=0, imms=0, immr=1) -> W1 bit 31 is 0 -> Z=1, N=0
        run_dp_imm(&mut core, PC, enc_logical_imm(false, 3, false, 1, 0, 1, 4));
        assert_eq!(core.ctx().x[4], 0);
        assert!(!core.ctx().pstate.n());
        assert!(core.ctx().pstate.z());
        assert!(!core.ctx().pstate.c());
        assert!(!core.ctx().pstate.v());

        // 32-bit ANDS setting N=1 via bit 31
        core.ctx_mut().x[5] = 0x8000_0001;
        run_dp_imm(&mut core, PC, enc_logical_imm(false, 3, false, 1, 0, 5, 4));
        assert_eq!(core.ctx().x[4], 0x8000_0000);
        assert!(core.ctx().pstate.n());
        assert!(!core.ctx().pstate.z());
    }

    #[test]
    fn move_wide_movn_movz_movk_and_unallocated() {
        assert_eq!(
            decode_a64(enc_move_wide(false, 2, 2, 0x1234, 0)),
            DecodeOutcome::Undefined // sf=0, hw=2
        );
        assert_eq!(
            decode_a64(enc_move_wide(true, 1, 0, 0x1234, 0)),
            DecodeOutcome::Undefined // opc=0b01
        );

        let mut core = InterpA64::new();
        // MOVZ X0, #0x1234, LSL #16
        run_dp_imm(&mut core, PC, enc_move_wide(true, 2, 1, 0x1234, 0));
        assert_eq!(core.ctx().x[0], 0x0000_0000_1234_0000);

        // MOVK X0, #0xABCD, LSL #48 (preserves lower halfwords)
        run_dp_imm(&mut core, PC, enc_move_wide(true, 3, 3, 0xABCD, 0));
        assert_eq!(core.ctx().x[0], 0xABCD_0000_1234_0000);

        // MOVK X0, #0x5678, LSL #16 (replaces halfword 1 without clobbering halfword 3)
        run_dp_imm(&mut core, PC, enc_move_wide(true, 3, 1, 0x5678, 0));
        assert_eq!(core.ctx().x[0], 0xABCD_0000_5678_0000);

        // MOVN X1, #0x00FF, LSL #32
        run_dp_imm(&mut core, PC, enc_move_wide(true, 0, 2, 0x00FF, 1));
        assert_eq!(core.ctx().x[1], !0x0000_00FF_0000_0000u64);

        // 32-bit MOVN W1, #0 -> 0xFFFF_FFFF (zero-extended to 64b)
        run_dp_imm(&mut core, PC, enc_move_wide(false, 0, 0, 0, 1));
        assert_eq!(core.ctx().x[1], 0xFFFF_FFFF);

        // 32-bit MOVK W0, #0x0042, LSL #0 clears upper 32 bits while preserving bits [31:16]
        run_dp_imm(&mut core, PC, enc_move_wide(false, 3, 0, 0x0042, 0));
        assert_eq!(core.ctx().x[0], 0x5678_0042);
    }

    #[test]
    fn bitfield_sbfm_bfm_ubfm_and_extr_32_and_64() {
        // Bitfield unallocated checks
        assert_eq!(
            decode_a64(enc_bitfield(true, 0, false, 0, 0, 0, 0)),
            DecodeOutcome::Undefined // N != sf
        );
        assert_eq!(
            decode_a64(enc_bitfield(false, 0, true, 0, 0, 0, 0)),
            DecodeOutcome::Undefined // N != sf
        );
        assert_eq!(
            decode_a64(enc_bitfield(false, 0, false, 32, 0, 0, 0)),
            DecodeOutcome::Undefined // sf=0, immr >= 32
        );
        assert_eq!(
            decode_a64(enc_bitfield(false, 0, false, 0, 32, 0, 0)),
            DecodeOutcome::Undefined // sf=0, imms >= 32
        );
        assert_eq!(
            decode_a64(enc_bitfield(true, 3, true, 0, 0, 0, 0)),
            DecodeOutcome::Undefined // opc == 3
        );

        // EXTR unallocated checks (flags_op21_n_o0 = (op21 << 2) | (N << 1) | o0)
        assert_eq!(
            decode_a64(enc_extr(true, 0b0110, 0, 0, 0, 0)),
            DecodeOutcome::Undefined // op21 != 0
        );
        assert_eq!(
            decode_a64(enc_extr(true, 0b0011, 0, 0, 0, 0)),
            DecodeOutcome::Undefined // o0 != 0
        );
        assert_eq!(
            decode_a64(enc_extr(true, 0b0000, 0, 0, 0, 0)),
            DecodeOutcome::Undefined // N != sf
        );
        assert_eq!(
            decode_a64(enc_extr(false, 0b0000, 0, 32, 0, 0)),
            DecodeOutcome::Undefined // sf=0, imms >= 32
        );

        let mut core = InterpA64::with_context(CpuContext::default());
        core.ctx_mut().x[1] = 0x1234_5678_9ABC_DEF0;

        // UBFM X0, X1, #63, #62 == LSL X0, X1, #1
        run_dp_imm(&mut core, PC, enc_bitfield(true, 2, true, 63, 62, 1, 0));
        assert_eq!(core.ctx().x[0], 0x1234_5678_9ABC_DEF0u64 << 1);

        // SBFM X0, X1, #0, #7 == SXTB X0, W1 (0xF0 -> -16)
        run_dp_imm(&mut core, PC, enc_bitfield(true, 0, true, 0, 7, 1, 0));
        assert_eq!(core.ctx().x[0], (-16i64).cast_unsigned());

        // SBFM positive sign bit case: SBFX X0, X2, #4, #4 (0x7 -> +7)
        core.ctx_mut().x[2] = 0x0000_0000_0000_0070;
        run_dp_imm(&mut core, PC, enc_bitfield(true, 0, true, 4, 7, 2, 0));
        assert_eq!(core.ctx().x[0], 7);

        // 32-bit SBFM W0, W1, #4, #31 == ASR W0, W1, #4
        run_dp_imm(&mut core, PC, enc_bitfield(false, 0, false, 4, 31, 1, 0));
        assert_eq!(core.ctx().x[0], 0xF9AB_CDEF);

        // BFM X3, X4, #56, #3 == BFI X3, X4, #8, #4 (inserts low 4 bits of X4 into X3[11:8])
        core.ctx_mut().x[3] = 0xFFFF_FFFF_FFFF_FFFF;
        core.ctx_mut().x[4] = 0x5;
        run_dp_imm(&mut core, PC, enc_bitfield(true, 1, true, 56, 3, 4, 3));
        assert_eq!(core.ctx().x[3], 0xFFFF_FFFF_FFFF_F5FF);

        // 32-bit BFM W3, W4, #28, #3 == BFI W3, W4, #4, #4 (clears upper 32 bits of X3)
        run_dp_imm(&mut core, PC, enc_bitfield(false, 1, false, 28, 3, 4, 3));
        assert_eq!(core.ctx().x[3], 0xFFFF_F55F);

        // EXTR 64-bit: lsb = 16 and lsb = 0
        core.ctx_mut().x[5] = 0xAAAA_BBBB_CCCC_DDDD;
        core.ctx_mut().x[6] = 0x1111_2222_3333_4444;
        run_dp_imm(&mut core, PC, enc_extr(true, 0b0010, 6, 16, 5, 7));
        assert_eq!(core.ctx().x[7], 0xDDDD_1111_2222_3333);
        run_dp_imm(&mut core, PC, enc_extr(true, 0b0010, 6, 0, 5, 7));
        assert_eq!(core.ctx().x[7], 0x1111_2222_3333_4444);

        // EXTR 32-bit: lsb = 8 and lsb = 0 (ignores upper 32 bits of Rn/Rm)
        run_dp_imm(&mut core, PC, enc_extr(false, 0b0000, 6, 8, 5, 8));
        assert_eq!(core.ctx().x[8], 0xDD33_3344);
        run_dp_imm(&mut core, PC, enc_extr(false, 0b0000, 6, 0, 5, 8));
        assert_eq!(core.ctx().x[8], 0x3333_4444);
    }
}
