//! Maxwell `SM_53` conversion lowering (`I2F`, `F2I`, `F2F`, `I2I`).
//!
//! Bitfields verified against `Vibeden/src/shader_recompiler/frontend/maxwell/translate/impl/`.

use crate::contract::ShaderError;
use crate::frontend::maxwell::decode::MaxwellOpcode;
use crate::frontend::maxwell::lower::{FpMods, LowerCtx, REG_RZ, SrcForm, reg_field};
use crate::ir::{CmpOp, Inst, IrType, ValueId};

impl LowerCtx<'_> {
    fn convert_i32_to_f32_directed(
        &mut self,
        src: ValueId,
        is_signed: bool,
        fp_rounding: u64,
    ) -> ValueId {
        let zero = self.const_u32(0);
        let c1 = self.const_u32(1);
        let c23 = self.const_u32(23);
        let c127 = self.const_u32(127);
        let mant_mask = self.const_u32(0x007F_FFFF);
        let (is_neg, mag) = if is_signed {
            let neg = self.emit(
                Some(IrType::U1),
                Inst::CmpU32 {
                    op: CmpOp::Lt,
                    signed: true,
                    lhs: src,
                    rhs: zero,
                },
            );
            let neg_src = self.emit(Some(IrType::U32), Inst::ISub(zero, src));
            let abs_val = self.emit(
                Some(IrType::U32),
                Inst::Select {
                    cond: neg,
                    if_true: neg_src,
                    if_false: src,
                    ty: IrType::U32,
                },
            );
            (Some(neg), abs_val)
        } else {
            (None, src)
        };
        let nonzero = self.emit(
            Some(IrType::U1),
            Inst::CmpU32 {
                op: CmpOp::Ne,
                signed: false,
                lhs: mag,
                rhs: zero,
            },
        );
        let raw_msb = self.emit(Some(IrType::U32), Inst::FindUMsb(mag));
        let msb = self.emit(
            Some(IrType::U32),
            Inst::Select {
                cond: nonzero,
                if_true: raw_msb,
                if_false: zero,
                ty: IrType::U32,
            },
        );
        let clamped_msb = self.emit(Some(IrType::U32), Inst::UMax(msb, c23));
        let shift = self.emit(Some(IrType::U32), Inst::ISub(clamped_msb, c23));
        let retained = self.emit(Some(IrType::U32), Inst::ShrU(mag, shift));
        let exp = self.emit(Some(IrType::U32), Inst::IAdd(msb, c127));
        let exp_shifted = self.emit(Some(IrType::U32), Inst::Shl(exp, c23));
        let mant = self.emit(Some(IrType::U32), Inst::BitAnd(retained, mant_mask));
        let mut bits = self.emit(Some(IrType::U32), Inst::BitOr(exp_shifted, mant));

        // Directed rounding increment: RM rounds away when negative; RP rounds away when positive; RZ never increments.
        let round_away = match (fp_rounding, is_neg) {
            (1, Some(neg)) => Some(neg),
            (2, Some(neg)) => Some(self.emit(Some(IrType::U1), Inst::LogicalNot(neg))),
            (2, None) => Some(self.const_bool(true)),
            _ => None,
        };
        if let Some(away) = round_away {
            let reconstructed = self.emit(Some(IrType::U32), Inst::Shl(retained, shift));
            let inexact = self.emit(
                Some(IrType::U1),
                Inst::CmpU32 {
                    op: CmpOp::Ne,
                    signed: false,
                    lhs: mag,
                    rhs: reconstructed,
                },
            );
            let do_inc = self.emit(Some(IrType::U1), Inst::LogicalAnd(inexact, away));
            let inc = self.emit(
                Some(IrType::U32),
                Inst::Select {
                    cond: do_inc,
                    if_true: c1,
                    if_false: zero,
                    ty: IrType::U32,
                },
            );
            bits = self.emit(Some(IrType::U32), Inst::IAdd(bits, inc));
        }
        if let Some(neg) = is_neg {
            let sign_bit = self.const_u32(0x8000_0000);
            let neg_bits = self.emit(Some(IrType::U32), Inst::BitOr(bits, sign_bit));
            bits = self.emit(
                Some(IrType::U32),
                Inst::Select {
                    cond: neg,
                    if_true: neg_bits,
                    if_false: bits,
                    ty: IrType::U32,
                },
            );
        }
        let rounded_f = self.emit(Some(IrType::F32), Inst::BitcastU32ToF32(bits));
        let exact_f = if is_signed {
            self.emit(Some(IrType::F32), Inst::ConvertSToF(src))
        } else {
            self.emit(Some(IrType::F32), Inst::ConvertUToF(src))
        };
        let needs_round = self.emit(
            Some(IrType::U1),
            Inst::CmpU32 {
                op: CmpOp::Gt,
                signed: false,
                lhs: msb,
                rhs: c23,
            },
        );
        self.emit(
            Some(IrType::F32),
            Inst::Select {
                cond: needs_round,
                if_true: rounded_f,
                if_false: exact_f,
                ty: IrType::F32,
            },
        )
    }

    /// Reads a 64-bit integer source operand `(lo, hi)` matching Maxwell `I2F` encoding
    /// (`Vibeden/src/shader_recompiler/frontend/maxwell/translate/impl/integer_floating_point_conversion.cpp`).
    fn read_packed_u64_src(
        &mut self,
        form: SrcForm,
        raw: u64,
        offset: u32,
    ) -> Result<(ValueId, ValueId), ShaderError> {
        match form {
            SrcForm::Reg => {
                let r = reg_field(raw, 20);
                if usize::from(r) == REG_RZ {
                    Ok((self.const_u32(0), self.const_u32(0)))
                } else {
                    let lo = self.read_u32(r);
                    let hi = self.read_u32(r.saturating_add(1));
                    Ok((lo, hi))
                }
            }
            SrcForm::Cbuf => {
                let word_off = u32::try_from((raw >> 20) & 0x3FFF).unwrap_or(0);
                if (word_off & 1) != 0 {
                    return Err(ShaderError::UnsupportedFeature {
                        offset,
                        detail: "unaligned 64-bit constant buffer read",
                    });
                }
                let binding = u32::try_from((raw >> 34) & 0x1F).unwrap_or(0);
                if binding >= 18 {
                    return Err(ShaderError::UnsupportedFeature {
                        offset,
                        detail: "constant buffer binding >= 18",
                    });
                }
                let byte_offset = word_off.saturating_mul(4);
                let lo = self.emit(
                    Some(IrType::U32),
                    Inst::LoadCbuf {
                        binding,
                        byte_offset,
                    },
                );
                let hi = self.emit(
                    Some(IrType::U32),
                    Inst::LoadCbuf {
                        binding,
                        byte_offset: byte_offset.saturating_add(4),
                    },
                );
                Ok((lo, hi))
            }
            SrcForm::Imm20 => {
                // Maxwell `GetPackedImm20`: places the 20-bit sign-extended immediate in bits [63:32].
                let lo = self.const_u32(0);
                let hi = self.read_imm20_u32(raw);
                Ok((lo, hi))
            }
            SrcForm::Imm32 => Err(ShaderError::UnsupportedFeature {
                offset,
                detail: "unexpected Imm32 operand in 64-bit I2F",
            }),
        }
    }

    /// Converts a 64-bit `(lo, hi)` integer to `f32` in pure 32-bit IR with exact RN/RM/RP/RZ rounding.
    #[expect(
        clippy::too_many_lines,
        reason = "pure 32-bit IEEE-754 binary64-int to binary32 conversion handles hi/lo and all 4 rounding modes"
    )]
    fn convert_i64_to_f32(
        &mut self,
        lo: ValueId,
        hi: ValueId,
        signed: bool,
        rounding: u64,
    ) -> ValueId {
        let zero = self.const_u32(0);
        let one = self.const_u32(1);
        let (is_neg, mag_lo, mag_hi) = if signed {
            let neg = self.emit(
                Some(IrType::U1),
                Inst::CmpU32 {
                    op: CmpOp::Lt,
                    signed: true,
                    lhs: hi,
                    rhs: zero,
                },
            );
            let neg_lo = self.emit(Some(IrType::U32), Inst::ISub(zero, lo));
            let lo_nz = self.emit(
                Some(IrType::U1),
                Inst::CmpU32 {
                    op: CmpOp::Ne,
                    signed: false,
                    lhs: lo,
                    rhs: zero,
                },
            );
            let borrow = self.emit(
                Some(IrType::U32),
                Inst::Select {
                    cond: lo_nz,
                    if_true: one,
                    if_false: zero,
                    ty: IrType::U32,
                },
            );
            let raw_neg_hi = self.emit(Some(IrType::U32), Inst::ISub(zero, hi));
            let neg_hi = self.emit(Some(IrType::U32), Inst::ISub(raw_neg_hi, borrow));
            let m_lo = self.emit(
                Some(IrType::U32),
                Inst::Select {
                    cond: neg,
                    if_true: neg_lo,
                    if_false: lo,
                    ty: IrType::U32,
                },
            );
            let m_hi = self.emit(
                Some(IrType::U32),
                Inst::Select {
                    cond: neg,
                    if_true: neg_hi,
                    if_false: hi,
                    ty: IrType::U32,
                },
            );
            (Some(neg), m_lo, m_hi)
        } else {
            (None, lo, hi)
        };

        let c9 = self.const_u32(9);
        let c23 = self.const_u32(23);
        let c31 = self.const_u32(31);
        let c32 = self.const_u32(32);
        let c127 = self.const_u32(127);
        let mant_mask = self.const_u32(0x007F_FFFF);
        let low31_mask = self.const_u32(0x7FFF_FFFF);

        // Case A: mag_hi != 0 (exponent in 32..=63).
        let hi_nz = self.emit(
            Some(IrType::U1),
            Inst::CmpU32 {
                op: CmpOp::Ne,
                signed: false,
                lhs: mag_hi,
                rhs: zero,
            },
        );
        let raw_msb_hi = self.emit(Some(IrType::U32), Inst::FindUMsb(mag_hi));
        let msb_hi = self.emit(
            Some(IrType::U32),
            Inst::Select {
                cond: hi_nz,
                if_true: raw_msb_hi,
                if_false: zero,
                ty: IrType::U32,
            },
        );
        let exp_hi_path = self.emit(Some(IrType::U32), Inst::IAdd(msb_hi, c32));
        let hi_ge23 = self.emit(
            Some(IrType::U1),
            Inst::CmpU32 {
                op: CmpOp::Ge,
                signed: false,
                lhs: msb_hi,
                rhs: c23,
            },
        );
        // Sub-case A1: msb_hi >= 23 (all 24 mantissa bits live in mag_hi).
        let clamped_hi_msb = self.emit(Some(IrType::U32), Inst::UMax(msb_hi, c23));
        let rshift_hi = self.emit(Some(IrType::U32), Inst::ISub(clamped_hi_msb, c23));
        let mant_a1 = self.emit(Some(IrType::U32), Inst::ShrU(mag_hi, rshift_hi));
        let recon_a1 = self.emit(Some(IrType::U32), Inst::Shl(mant_a1, rshift_hi));
        let dropped_hi_a1 = self.emit(
            Some(IrType::U1),
            Inst::CmpU32 {
                op: CmpOp::Ne,
                signed: false,
                lhs: mag_hi,
                rhs: recon_a1,
            },
        );
        let lo_nz_any = self.emit(
            Some(IrType::U1),
            Inst::CmpU32 {
                op: CmpOp::Ne,
                signed: false,
                lhs: mag_lo,
                rhs: zero,
            },
        );
        let inexact_a1 = self.emit(Some(IrType::U1), Inst::LogicalOr(dropped_hi_a1, lo_nz_any));

        // Guard & sticky for A1 (RN mode):
        // if rshift_hi == 0 -> guard = mag_lo[31], sticky = (mag_lo & 0x7FFF_FFFF) != 0
        // if rshift_hi > 0  -> guard = mag_hi[rshift_hi - 1], sticky = rem(mag_hi) != 0 || lo_nz_any
        let rshift_hi_nz = self.emit(
            Some(IrType::U1),
            Inst::CmpU32 {
                op: CmpOp::Ne,
                signed: false,
                lhs: rshift_hi,
                rhs: zero,
            },
        );
        let rshift_hi_m1 = self.emit(Some(IrType::U32), Inst::UMax(rshift_hi, one));
        let gbit_hi_pos = self.emit(Some(IrType::U32), Inst::ISub(rshift_hi_m1, one));
        let gword_hi = self.emit(Some(IrType::U32), Inst::ShrU(mag_hi, gbit_hi_pos));
        let gbit_hi_and = self.emit(Some(IrType::U32), Inst::BitAnd(gword_hi, one));
        let guard_a1_gt0 = self.emit(
            Some(IrType::U1),
            Inst::CmpU32 {
                op: CmpOp::Ne,
                signed: false,
                lhs: gbit_hi_and,
                rhs: zero,
            },
        );
        let gmask_hi = self.emit(Some(IrType::U32), Inst::Shl(one, gbit_hi_pos));
        let smask_hi = self.emit(Some(IrType::U32), Inst::ISub(gmask_hi, one));
        let sbits_hi = self.emit(Some(IrType::U32), Inst::BitAnd(mag_hi, smask_hi));
        let sbits_hi_nz = self.emit(
            Some(IrType::U1),
            Inst::CmpU32 {
                op: CmpOp::Ne,
                signed: false,
                lhs: sbits_hi,
                rhs: zero,
            },
        );
        let sticky_a1_gt0 = self.emit(Some(IrType::U1), Inst::LogicalOr(sbits_hi_nz, lo_nz_any));
        let lo_top = self.emit(Some(IrType::U32), Inst::ShrU(mag_lo, c31));
        let guard_a1_eq0 = self.emit(
            Some(IrType::U1),
            Inst::CmpU32 {
                op: CmpOp::Ne,
                signed: false,
                lhs: lo_top,
                rhs: zero,
            },
        );
        let lo_low31 = self.emit(Some(IrType::U32), Inst::BitAnd(mag_lo, low31_mask));
        let sticky_a1_eq0 = self.emit(
            Some(IrType::U1),
            Inst::CmpU32 {
                op: CmpOp::Ne,
                signed: false,
                lhs: lo_low31,
                rhs: zero,
            },
        );
        let guard_a1 = self.emit(
            Some(IrType::U1),
            Inst::Select {
                cond: rshift_hi_nz,
                if_true: guard_a1_gt0,
                if_false: guard_a1_eq0,
                ty: IrType::U1,
            },
        );
        let sticky_a1 = self.emit(
            Some(IrType::U1),
            Inst::Select {
                cond: rshift_hi_nz,
                if_true: sticky_a1_gt0,
                if_false: sticky_a1_eq0,
                ty: IrType::U1,
            },
        );

        // Sub-case A2: msb_hi < 23 (mantissa spans mag_hi and top bits of mag_lo).
        // rshift_lo = msb_hi + 9 is always in 9..=31.
        let clamped_lo_msb = self.emit(Some(IrType::U32), Inst::UMin(msb_hi, c23));
        let lshift_hi = self.emit(Some(IrType::U32), Inst::ISub(c23, clamped_lo_msb));
        let rshift_lo = self.emit(Some(IrType::U32), Inst::IAdd(clamped_lo_msb, c9));
        let top_a2 = self.emit(Some(IrType::U32), Inst::Shl(mag_hi, lshift_hi));
        let bot_a2 = self.emit(Some(IrType::U32), Inst::ShrU(mag_lo, rshift_lo));
        let mant_a2 = self.emit(Some(IrType::U32), Inst::BitOr(top_a2, bot_a2));
        let recon_lo_a2 = self.emit(Some(IrType::U32), Inst::Shl(bot_a2, rshift_lo));
        let inexact_a2 = self.emit(
            Some(IrType::U1),
            Inst::CmpU32 {
                op: CmpOp::Ne,
                signed: false,
                lhs: mag_lo,
                rhs: recon_lo_a2,
            },
        );
        let gpos_a2 = self.emit(Some(IrType::U32), Inst::ISub(rshift_lo, one));
        let gword_a2 = self.emit(Some(IrType::U32), Inst::ShrU(mag_lo, gpos_a2));
        let gbit_a2 = self.emit(Some(IrType::U32), Inst::BitAnd(gword_a2, one));
        let guard_a2 = self.emit(
            Some(IrType::U1),
            Inst::CmpU32 {
                op: CmpOp::Ne,
                signed: false,
                lhs: gbit_a2,
                rhs: zero,
            },
        );
        let gmask_a2 = self.emit(Some(IrType::U32), Inst::Shl(one, gpos_a2));
        let smask_a2 = self.emit(Some(IrType::U32), Inst::ISub(gmask_a2, one));
        let sbits_a2 = self.emit(Some(IrType::U32), Inst::BitAnd(mag_lo, smask_a2));
        let sticky_a2 = self.emit(
            Some(IrType::U1),
            Inst::CmpU32 {
                op: CmpOp::Ne,
                signed: false,
                lhs: sbits_a2,
                rhs: zero,
            },
        );

        let mant_hi_path = self.emit(
            Some(IrType::U32),
            Inst::Select {
                cond: hi_ge23,
                if_true: mant_a1,
                if_false: mant_a2,
                ty: IrType::U32,
            },
        );
        let inexact_hi_path = self.emit(
            Some(IrType::U1),
            Inst::Select {
                cond: hi_ge23,
                if_true: inexact_a1,
                if_false: inexact_a2,
                ty: IrType::U1,
            },
        );
        let guard_hi_path = self.emit(
            Some(IrType::U1),
            Inst::Select {
                cond: hi_ge23,
                if_true: guard_a1,
                if_false: guard_a2,
                ty: IrType::U1,
            },
        );
        let sticky_hi_path = self.emit(
            Some(IrType::U1),
            Inst::Select {
                cond: hi_ge23,
                if_true: sticky_a1,
                if_false: sticky_a2,
                ty: IrType::U1,
            },
        );

        // Case B: mag_hi == 0 (32-bit mag_lo).
        let raw_msb_lo = self.emit(Some(IrType::U32), Inst::FindUMsb(mag_lo));
        let msb_lo = self.emit(
            Some(IrType::U32),
            Inst::Select {
                cond: lo_nz_any,
                if_true: raw_msb_lo,
                if_false: zero,
                ty: IrType::U32,
            },
        );
        let clamped_b = self.emit(Some(IrType::U32), Inst::UMax(msb_lo, c23));
        let shift_b = self.emit(Some(IrType::U32), Inst::ISub(clamped_b, c23));
        let mant_b = self.emit(Some(IrType::U32), Inst::ShrU(mag_lo, shift_b));
        let recon_b = self.emit(Some(IrType::U32), Inst::Shl(mant_b, shift_b));
        let inexact_b = self.emit(
            Some(IrType::U1),
            Inst::CmpU32 {
                op: CmpOp::Ne,
                signed: false,
                lhs: mag_lo,
                rhs: recon_b,
            },
        );
        let shift_b_nz = self.emit(
            Some(IrType::U1),
            Inst::CmpU32 {
                op: CmpOp::Ne,
                signed: false,
                lhs: shift_b,
                rhs: zero,
            },
        );
        let shift_b_clamped = self.emit(Some(IrType::U32), Inst::UMax(shift_b, one));
        let gpos_b = self.emit(Some(IrType::U32), Inst::ISub(shift_b_clamped, one));
        let gword_b = self.emit(Some(IrType::U32), Inst::ShrU(mag_lo, gpos_b));
        let gbit_b = self.emit(Some(IrType::U32), Inst::BitAnd(gword_b, one));
        let guard_b_raw = self.emit(
            Some(IrType::U1),
            Inst::CmpU32 {
                op: CmpOp::Ne,
                signed: false,
                lhs: gbit_b,
                rhs: zero,
            },
        );
        let guard_b = self.emit(Some(IrType::U1), Inst::LogicalAnd(shift_b_nz, guard_b_raw));
        let gmask_b = self.emit(Some(IrType::U32), Inst::Shl(one, gpos_b));
        let smask_b = self.emit(Some(IrType::U32), Inst::ISub(gmask_b, one));
        let sbits_b = self.emit(Some(IrType::U32), Inst::BitAnd(mag_lo, smask_b));
        let sticky_b_raw = self.emit(
            Some(IrType::U1),
            Inst::CmpU32 {
                op: CmpOp::Ne,
                signed: false,
                lhs: sbits_b,
                rhs: zero,
            },
        );
        let sticky_b = self.emit(Some(IrType::U1), Inst::LogicalAnd(shift_b_nz, sticky_b_raw));

        let lo_lt23 = self.emit(
            Some(IrType::U1),
            Inst::CmpU32 {
                op: CmpOp::Lt,
                signed: false,
                lhs: msb_lo,
                rhs: c23,
            },
        );
        let min_b = self.emit(Some(IrType::U32), Inst::UMin(msb_lo, c23));
        let lshift_b = self.emit(Some(IrType::U32), Inst::ISub(c23, min_b));
        let mant_b_small = self.emit(Some(IrType::U32), Inst::Shl(mag_lo, lshift_b));
        let mant_lo_path = self.emit(
            Some(IrType::U32),
            Inst::Select {
                cond: lo_lt23,
                if_true: mant_b_small,
                if_false: mant_b,
                ty: IrType::U32,
            },
        );

        let exp_unbiased = self.emit(
            Some(IrType::U32),
            Inst::Select {
                cond: hi_nz,
                if_true: exp_hi_path,
                if_false: msb_lo,
                ty: IrType::U32,
            },
        );
        let mant24 = self.emit(
            Some(IrType::U32),
            Inst::Select {
                cond: hi_nz,
                if_true: mant_hi_path,
                if_false: mant_lo_path,
                ty: IrType::U32,
            },
        );
        let inexact = self.emit(
            Some(IrType::U1),
            Inst::Select {
                cond: hi_nz,
                if_true: inexact_hi_path,
                if_false: inexact_b,
                ty: IrType::U1,
            },
        );
        let guard_bit = self.emit(
            Some(IrType::U1),
            Inst::Select {
                cond: hi_nz,
                if_true: guard_hi_path,
                if_false: guard_b,
                ty: IrType::U1,
            },
        );
        let sticky_bit = self.emit(
            Some(IrType::U1),
            Inst::Select {
                cond: hi_nz,
                if_true: sticky_hi_path,
                if_false: sticky_b,
                ty: IrType::U1,
            },
        );

        let biased_exp = self.emit(Some(IrType::U32), Inst::IAdd(exp_unbiased, c127));
        let exp_shifted = self.emit(Some(IrType::U32), Inst::Shl(biased_exp, c23));
        let mant_frac = self.emit(Some(IrType::U32), Inst::BitAnd(mant24, mant_mask));
        let mut bits = self.emit(Some(IrType::U32), Inst::BitOr(exp_shifted, mant_frac));

        let do_inc = match (rounding & 3, is_neg) {
            (0, _) => {
                // RN (round to nearest, ties to even): increment when guard && (sticky || odd).
                let lsb = self.emit(Some(IrType::U32), Inst::BitAnd(mant24, one));
                let is_odd = self.emit(
                    Some(IrType::U1),
                    Inst::CmpU32 {
                        op: CmpOp::Ne,
                        signed: false,
                        lhs: lsb,
                        rhs: zero,
                    },
                );
                let tie_or_sticky =
                    self.emit(Some(IrType::U1), Inst::LogicalOr(sticky_bit, is_odd));
                Some(self.emit(Some(IrType::U1), Inst::LogicalAnd(guard_bit, tie_or_sticky)))
            }
            (1, Some(neg)) => Some(self.emit(Some(IrType::U1), Inst::LogicalAnd(inexact, neg))),
            (2, Some(neg)) => {
                let pos = self.emit(Some(IrType::U1), Inst::LogicalNot(neg));
                Some(self.emit(Some(IrType::U1), Inst::LogicalAnd(inexact, pos)))
            }
            (2, None) => Some(inexact),
            _ => None,
        };
        if let Some(inc_cond) = do_inc {
            let inc = self.emit(
                Some(IrType::U32),
                Inst::Select {
                    cond: inc_cond,
                    if_true: one,
                    if_false: zero,
                    ty: IrType::U32,
                },
            );
            bits = self.emit(Some(IrType::U32), Inst::IAdd(bits, inc));
        }

        let any_nz = self.emit(Some(IrType::U1), Inst::LogicalOr(hi_nz, lo_nz_any));
        let mut out_bits = self.emit(
            Some(IrType::U32),
            Inst::Select {
                cond: any_nz,
                if_true: bits,
                if_false: zero,
                ty: IrType::U32,
            },
        );
        if let Some(neg) = is_neg {
            let sign_bit = self.const_u32(0x8000_0000);
            let neg_bits = self.emit(Some(IrType::U32), Inst::BitOr(out_bits, sign_bit));
            out_bits = self.emit(
                Some(IrType::U32),
                Inst::Select {
                    cond: neg,
                    if_true: neg_bits,
                    if_false: out_bits,
                    ty: IrType::U32,
                },
            );
        }
        self.emit(Some(IrType::F32), Inst::BitcastU32ToF32(out_bits))
    }

    #[expect(
        clippy::too_many_lines,
        reason = "one arm per I2F source and destination width"
    )]
    pub(super) fn lower_i2f(
        &mut self,
        form: SrcForm,
        raw: u64,
        guard: Option<ValueId>,
        offset: u32,
    ) -> Result<(), ShaderError> {
        let float_fmt = (raw >> 8) & 3;
        let int_fmt = (raw >> 10) & 3;
        let fp_rounding = (raw >> 39) & 3;
        let selector = (raw >> 41) & 3;
        let set_cc = ((raw >> 47) & 1) != 0;
        if !matches!(float_fmt, 1..=3) {
            return Err(ShaderError::UnsupportedFeature {
                offset,
                detail: "I2F unsupported float dest format",
            });
        }
        if (int_fmt == 1 && (selector == 1 || selector == 3))
            || ((int_fmt == 2 || int_fmt == 3) && selector != 0)
        {
            return Err(ShaderError::UnsupportedFeature {
                offset,
                detail: "I2F selector incompatible with source integer width",
            });
        }
        let dest = reg_field(raw, 0);
        let is_signed = ((raw >> 13) & 1) != 0;
        let abs = ((raw >> 49) & 1) != 0;
        let neg = ((raw >> 45) & 1) != 0;
        // Maxwell applies integer negation before rounding, so RM(-x) == -RP(x) and RP(-x) == -RM(x).
        let effective_rounding = if neg {
            match fp_rounding {
                1 => 2,
                2 => 1,
                other => other,
            }
        } else {
            fp_rounding
        };
        let mut val = if int_fmt == 3 {
            let (mut lo, mut hi) = self.read_packed_u64_src(form, raw, offset)?;
            if abs && is_signed {
                let zero = self.const_u32(0);
                let one = self.const_u32(1);
                let is_neg64 = self.emit(
                    Some(IrType::U1),
                    Inst::CmpU32 {
                        op: CmpOp::Lt,
                        signed: true,
                        lhs: hi,
                        rhs: zero,
                    },
                );
                let neg_lo = self.emit(Some(IrType::U32), Inst::ISub(zero, lo));
                let lo_nz = self.emit(
                    Some(IrType::U1),
                    Inst::CmpU32 {
                        op: CmpOp::Ne,
                        signed: false,
                        lhs: lo,
                        rhs: zero,
                    },
                );
                let borrow = self.emit(
                    Some(IrType::U32),
                    Inst::Select {
                        cond: lo_nz,
                        if_true: one,
                        if_false: zero,
                        ty: IrType::U32,
                    },
                );
                let raw_neg_hi = self.emit(Some(IrType::U32), Inst::ISub(zero, hi));
                let neg_hi = self.emit(Some(IrType::U32), Inst::ISub(raw_neg_hi, borrow));
                lo = self.emit(
                    Some(IrType::U32),
                    Inst::Select {
                        cond: is_neg64,
                        if_true: neg_lo,
                        if_false: lo,
                        ty: IrType::U32,
                    },
                );
                hi = self.emit(
                    Some(IrType::U32),
                    Inst::Select {
                        cond: is_neg64,
                        if_true: neg_hi,
                        if_false: hi,
                        ty: IrType::U32,
                    },
                );
            }
            let converted = self.convert_i64_to_f32(lo, hi, is_signed, effective_rounding);
            if neg {
                let negated = self.emit(Some(IrType::F32), Inst::FNeg(converted));
                if !abs && is_signed {
                    let zero = self.const_u32(0);
                    let hi_min = self.const_u32(0x8000_0000);
                    let lo_z = self.emit(
                        Some(IrType::U1),
                        Inst::CmpU32 {
                            op: CmpOp::Eq,
                            signed: false,
                            lhs: lo,
                            rhs: zero,
                        },
                    );
                    let hi_m = self.emit(
                        Some(IrType::U1),
                        Inst::CmpU32 {
                            op: CmpOp::Eq,
                            signed: false,
                            lhs: hi,
                            rhs: hi_min,
                        },
                    );
                    let is_least = self.emit(Some(IrType::U1), Inst::LogicalAnd(lo_z, hi_m));
                    self.emit(
                        Some(IrType::F32),
                        Inst::Select {
                            cond: is_least,
                            if_true: converted,
                            if_false: negated,
                            ty: IrType::F32,
                        },
                    )
                } else {
                    negated
                }
            } else {
                converted
            }
        } else {
            let mut src = self.read_src_u32(form, raw, offset)?;
            if int_fmt != 2 {
                let bit_off =
                    self.const_u32(u32::try_from(selector).unwrap_or(0).saturating_mul(8));
                let bit_cnt = self.const_u32(if int_fmt == 0 { 8 } else { 16 });
                src = self.emit(
                    Some(IrType::U32),
                    Inst::BitFieldExtract {
                        base: src,
                        offset: bit_off,
                        count: bit_cnt,
                        signed: is_signed,
                    },
                );
                if abs && is_signed {
                    let least = self.const_u32(if int_fmt == 0 {
                        0xFFFF_FF80
                    } else {
                        0xFFFF_8000
                    });
                    let is_least = self.emit(
                        Some(IrType::U1),
                        Inst::CmpU32 {
                            op: CmpOp::Eq,
                            signed: false,
                            lhs: src,
                            rhs: least,
                        },
                    );
                    let abs_v = self.emit(Some(IrType::U32), Inst::SAbs(src));
                    src = self.emit(
                        Some(IrType::U32),
                        Inst::Select {
                            cond: is_least,
                            if_true: src,
                            if_false: abs_v,
                            ty: IrType::U32,
                        },
                    );
                }
            } else if abs && is_signed {
                src = self.emit(Some(IrType::U32), Inst::SAbs(src));
            }
            let mut v = if int_fmt == 2 && fp_rounding != 0 {
                self.convert_i32_to_f32_directed(src, is_signed, effective_rounding)
            } else if is_signed {
                self.emit(Some(IrType::F32), Inst::ConvertSToF(src))
            } else {
                self.emit(Some(IrType::F32), Inst::ConvertUToF(src))
            };
            if neg {
                let negated = self.emit(Some(IrType::F32), Inst::FNeg(v));
                v = if !abs && is_signed {
                    let least_bits = match int_fmt {
                        0 => 0xFFFF_FF80,
                        1 => 0xFFFF_8000,
                        _ => 0x8000_0000,
                    };
                    let least = self.const_u32(least_bits);
                    let is_least = self.emit(
                        Some(IrType::U1),
                        Inst::CmpU32 {
                            op: CmpOp::Eq,
                            signed: false,
                            lhs: src,
                            rhs: least,
                        },
                    );
                    self.emit(
                        Some(IrType::F32),
                        Inst::Select {
                            cond: is_least,
                            if_true: v,
                            if_false: negated,
                            ty: IrType::F32,
                        },
                    )
                } else {
                    negated
                };
            }
            v
        };
        if float_fmt == 1 {
            let zero_f = self.const_f32(0.0);
            let packed = self.emit(Some(IrType::U32), Inst::PackHalf2x16(val, zero_f));
            self.write_u32(dest, packed, guard);
            val = self.emit(
                Some(IrType::F32),
                Inst::UnpackHalf2x16 {
                    packed,
                    high: false,
                },
            );
        } else if float_fmt == 3 {
            self.write_double_reg(dest, val, guard, offset)?;
        } else {
            self.write_f32(dest, val, guard);
        }
        if set_cc {
            self.write_fp_flags(val, guard);
        }
        Ok(())
    }

    pub(super) fn is_nan_f32(&mut self, val: ValueId) -> ValueId {
        let raw_bits = self.emit(Some(IrType::U32), Inst::BitcastF32ToU32(val));
        let abs_mask = self.const_u32(0x7FFF_FFFF);
        let abs_bits = self.emit(Some(IrType::U32), Inst::BitAnd(raw_bits, abs_mask));
        let exp_mask = self.const_u32(0x7F80_0000);
        self.emit(
            Some(IrType::U1),
            Inst::CmpU32 {
                op: CmpOp::Gt,
                signed: false,
                lhs: abs_bits,
                rhs: exp_mask,
            },
        )
    }

    pub(super) fn lower_f2i(
        &mut self,
        form: SrcForm,
        raw: u64,
        guard: Option<ValueId>,
        offset: u32,
    ) -> Result<(), ShaderError> {
        let dst_fmt = (raw >> 8) & 3;
        let src_fmt = (raw >> 10) & 3;
        let set_cc = ((raw >> 47) & 1) != 0;
        if dst_fmt == 3 || !matches!(src_fmt, 1..=3) {
            return Err(ShaderError::UnsupportedFeature {
                offset,
                detail: "F2I unsupported source/dest width not supported",
            });
        }
        let dest = reg_field(raw, 0);
        let is_signed = ((raw >> 12) & 1) != 0;
        let ftz = ((raw >> 44) & 1) != 0;
        // Maxwell SM_53 conversion ops (F2I/I2F/F2F/I2I) encode neg at bit 45 and abs at bit 49
        // (verified against uam/nv50_ir_emit_gm107 and live amberlith 0x5cb0218000001a00).
        let neg = ((raw >> 45) & 1) != 0;
        let abs = ((raw >> 49) & 1) != 0;
        let f32_src = if src_fmt == 1 {
            let raw_u32 = match form {
                SrcForm::Reg => self.read_u32(reg_field(raw, 20)),
                SrcForm::Cbuf => self.read_cbuf_u32(raw, offset)?,
                SrcForm::Imm20 => {
                    if ((raw >> 56) & 1) != 0 {
                        return Err(ShaderError::UnsupportedFeature {
                            offset,
                            detail: "F2I F16 immediate sign bit not supported",
                        });
                    }
                    self.const_u32(u32::try_from((raw >> 20) & 0xFFFF).unwrap_or(0))
                }
                SrcForm::Imm32 => self.read_imm32_u32(raw),
            };
            let high = form != SrcForm::Imm20 && ((raw >> 41) & 1) != 0;
            self.emit(
                Some(IrType::F32),
                Inst::UnpackHalf2x16 {
                    packed: raw_u32,
                    high,
                },
            )
        } else if src_fmt == 3 {
            match form {
                SrcForm::Reg => self.read_double_reg(reg_field(raw, 20), offset)?,
                SrcForm::Cbuf => self.read_double_cbuf(raw, offset)?,
                SrcForm::Imm20 => self.read_double_imm20(raw),
                SrcForm::Imm32 => {
                    return Err(ShaderError::UnsupportedFeature {
                        offset,
                        detail: "unexpected Imm32 operand in F2I.F64",
                    });
                }
            }
        } else {
            self.read_src_f32(form, raw, offset)?
        };
        // Detect NaN via integer bit inspection BEFORE FP modifiers, rounding, clamping, or
        // upper-bound compares so drivers compiling SPIR-V under nnan fast-math (e.g. AMD LLPC
        // without SignedZeroInfNanPreserve) cannot fold the check away or poison downstream ops.
        let zero_f = self.const_f32(0.0f32);
        let is_nan = self.is_nan_f32(f32_src);
        let non_nan = self.emit(
            Some(IrType::F32),
            Inst::Select {
                cond: is_nan,
                if_true: zero_f,
                if_false: f32_src,
                ty: IrType::F32,
            },
        );
        let op_a = self.apply_fp_mods(non_nan, FpMods { abs, neg });
        let op_a = if ftz {
            self.flush_subnormal_f32(op_a)
        } else {
            op_a
        };
        let safe = match (raw >> 39) & 3 {
            0 => self.emit(Some(IrType::F32), Inst::FRoundEven(op_a)),
            1 => self.emit(Some(IrType::F32), Inst::FFloor(op_a)),
            2 => self.emit(Some(IrType::F32), Inst::FCeil(op_a)),
            _ => self.emit(Some(IrType::F32), Inst::FTrunc(op_a)),
        };
        // Clamp out-of-range floats BEFORE OpConvertFToS/U (SPIR-V UB otherwise),
        // then saturate values >= 2^31 (signed) or >= 2^32 (unsigned) to MAX_INT/MAX_UINT.
        let res = if dst_fmt != 2 {
            let (min_f, max_f) = match (dst_fmt, is_signed) {
                (0, true) => (-128.0f32, 127.0f32),
                (0, false) => (0.0f32, 255.0f32),
                (1, true) => (-32768.0f32, 32767.0f32),
                _ => (0.0f32, 65535.0f32),
            };
            let min_val = self.const_f32(min_f);
            let max_val = self.const_f32(max_f);
            let clamped_lo = self.emit(Some(IrType::F32), Inst::FMax(safe, min_val));
            let clamped = self.emit(Some(IrType::F32), Inst::FMin(clamped_lo, max_val));
            if is_signed {
                self.emit(Some(IrType::U32), Inst::ConvertFToS(clamped))
            } else {
                self.emit(Some(IrType::U32), Inst::ConvertFToU(clamped))
            }
        } else if is_signed {
            // -2^31 and 0x1.fffffep30f (2^31 - 128, largest f32 strictly < 2^31).
            let min_val = self.const_f32(f32::from_bits(0xCF00_0000));
            let max_safe = self.const_f32(f32::from_bits(0x4EFF_FFFF));
            let clamped_lo = self.emit(Some(IrType::F32), Inst::FMax(safe, min_val));
            let clamped = self.emit(Some(IrType::F32), Inst::FMin(clamped_lo, max_safe));
            let conv = self.emit(Some(IrType::U32), Inst::ConvertFToS(clamped));
            let hi_bound = self.const_f32(f32::from_bits(0x4F00_0000)); // 2^31
            let ge_hi = self.emit(
                Some(IrType::U1),
                Inst::CmpF32 {
                    op: CmpOp::Ge,
                    ordered: true,
                    lhs: safe,
                    rhs: hi_bound,
                },
            );
            let sat_max = self.const_u32(0x7FFF_FFFF);
            self.emit(
                Some(IrType::U32),
                Inst::Select {
                    cond: ge_hi,
                    if_true: sat_max,
                    if_false: conv,
                    ty: IrType::U32,
                },
            )
        } else {
            // 0.0 and 0x1.fffffep31f (2^32 - 256, largest f32 strictly < 2^32).
            let max_safe = self.const_f32(f32::from_bits(0x4F7F_FFFF));
            let clamped_lo = self.emit(Some(IrType::F32), Inst::FMax(safe, zero_f));
            let clamped = self.emit(Some(IrType::F32), Inst::FMin(clamped_lo, max_safe));
            let conv = self.emit(Some(IrType::U32), Inst::ConvertFToU(clamped));
            let hi_bound = self.const_f32(f32::from_bits(0x4F80_0000)); // 2^32
            let ge_hi = self.emit(
                Some(IrType::U1),
                Inst::CmpF32 {
                    op: CmpOp::Ge,
                    ordered: true,
                    lhs: safe,
                    rhs: hi_bound,
                },
            );
            let sat_max = self.const_u32(0xFFFF_FFFF);
            self.emit(
                Some(IrType::U32),
                Inst::Select {
                    cond: ge_hi,
                    if_true: sat_max,
                    if_false: conv,
                    ty: IrType::U32,
                },
            )
        };
        self.write_u32(dest, res, guard);
        if set_cc {
            self.write_logic_flags(res, guard);
        }
        Ok(())
    }

    pub(super) fn lower_f2f(
        &mut self,
        opcode: MaxwellOpcode,
        raw: u64,
        guard: Option<ValueId>,
        offset: u32,
    ) -> Result<(), ShaderError> {
        let dst_size = (raw >> 8) & 3;
        let src_size = (raw >> 10) & 3;
        let set_cc = ((raw >> 47) & 1) != 0;
        if !matches!(dst_size, 1..=3) || !matches!(src_size, 1..=3) {
            return Err(ShaderError::UnsupportedFeature {
                offset,
                detail: "F2F invalid float width not supported",
            });
        }
        let src = if src_size == 1 {
            let (packed, high) = match opcode {
                MaxwellOpcode::F2fReg => {
                    (self.read_u32(reg_field(raw, 20)), ((raw >> 41) & 1) != 0)
                }
                MaxwellOpcode::F2fCbuf => {
                    (self.read_cbuf_u32(raw, offset)?, ((raw >> 41) & 1) != 0)
                }
                _ => {
                    if ((raw >> 56) & 1) != 0 {
                        return Err(ShaderError::UnsupportedFeature {
                            offset,
                            detail: "F2F F16 immediate sign bit not supported",
                        });
                    }
                    let imm16 = u32::try_from((raw >> 20) & 0xFFFF).unwrap_or(0);
                    (self.const_u32(imm16), false)
                }
            };
            self.emit(Some(IrType::F32), Inst::UnpackHalf2x16 { packed, high })
        } else if src_size == 3 {
            match opcode {
                MaxwellOpcode::F2fReg => self.read_double_reg(reg_field(raw, 20), offset)?,
                MaxwellOpcode::F2fCbuf => self.read_double_cbuf(raw, offset)?,
                _ => self.read_double_imm20(raw),
            }
        } else {
            match opcode {
                MaxwellOpcode::F2fReg => self.read_f32(reg_field(raw, 20)),
                MaxwellOpcode::F2fCbuf => self.read_cbuf_f32(raw, offset)?,
                _ => self.read_imm20_f32(raw),
            }
        };
        let dest = reg_field(raw, 0);
        let ftz = ((raw >> 44) & 1) != 0;
        let sat = ((raw >> 50) & 1) != 0;
        let mut input = self.apply_fp_mods(src, FpMods::from_bits(raw, 49, 45));
        let passthrough_f32_ftz =
            ftz && src_size == 2 && dst_size == 2 && matches!(((raw >> 39) & 0x0F) & 0x0B, 0 | 3);
        if ftz {
            input = if passthrough_f32_ftz {
                // Pass-through F2F.F32.F32.FTZ emits no FP arithmetic instruction, so
                // DenormFlushToZero execution mode alone would not flush a subnormal bit pattern.
                self.flush_subnormal_f32_sw(input)
            } else {
                self.flush_subnormal_f32(input)
            };
        }
        let mut res = if src_size == dst_size {
            let rounding_op = ((raw >> 39) & 0x0F) & 0x0B;
            match rounding_op {
                0 | 3 => input,
                8 => self.emit(Some(IrType::F32), Inst::FRoundEven(input)),
                9 => self.emit(Some(IrType::F32), Inst::FFloor(input)),
                10 => self.emit(Some(IrType::F32), Inst::FCeil(input)),
                11 => self.emit(Some(IrType::F32), Inst::FTrunc(input)),
                _ => {
                    return Err(ShaderError::UnsupportedFeature {
                        offset,
                        detail: "unsupported F2F rounding mode",
                    });
                }
            }
        } else {
            if ((raw >> 42) & 1) != 0 {
                return Err(ShaderError::UnsupportedFeature {
                    offset,
                    detail: "F2F cross-width integer rounding (bit 42) not supported",
                });
            }
            if dst_size == 1 && ((raw >> 39) & 3) != 0 {
                return Err(ShaderError::UnsupportedFeature {
                    offset,
                    detail: "F2F F32->F16 directed rounding not supported",
                });
            }
            input
        };
        if sat {
            res = self.apply_fp_sat(res);
        }
        if dst_size == 1 {
            let zero = self.const_f32(0.0f32);
            let packed = self.emit(Some(IrType::U32), Inst::PackHalf2x16(res, zero));
            self.write_u32(dest, packed, guard);
            res = self.emit(
                Some(IrType::F32),
                Inst::UnpackHalf2x16 {
                    packed,
                    high: false,
                },
            );
        } else if dst_size == 3 {
            self.write_double_reg(dest, res, guard, offset)?;
        } else {
            self.write_f32(dest, res, guard);
        }
        if set_cc {
            self.write_fp_flags(res, guard);
        }
        Ok(())
    }

    pub(super) fn lower_i2i(
        &mut self,
        raw: u64,
        mut val: ValueId,
        guard: Option<ValueId>,
        offset: u32,
    ) -> Result<(), ShaderError> {
        let dst_fmt = (raw >> 8) & 3;
        let src_fmt = (raw >> 10) & 3;
        let selector = (raw >> 41) & 7;
        if dst_fmt == 3 || src_fmt == 3 || selector > 3 {
            return Err(ShaderError::UnsupportedFeature {
                offset,
                detail: "I2I 64-bit width or out-of-range selector not supported",
            });
        }
        if (src_fmt == 1 && (selector == 1 || selector == 3)) || (src_fmt == 2 && selector != 0) {
            return Err(ShaderError::UnsupportedFeature {
                offset,
                detail: "I2I selector incompatible with source integer width",
            });
        }
        let dest = reg_field(raw, 0);
        let dst_signed = ((raw >> 12) & 1) != 0;
        let src_signed = ((raw >> 13) & 1) != 0;
        let sat = ((raw >> 50) & 1) != 0;
        if src_fmt != 2 {
            let bit_off = self.const_u32(u32::try_from(selector).unwrap_or(0).saturating_mul(8));
            let bit_cnt = self.const_u32(if src_fmt == 0 { 8 } else { 16 });
            val = self.emit(
                Some(IrType::U32),
                Inst::BitFieldExtract {
                    base: val,
                    offset: bit_off,
                    count: bit_cnt,
                    signed: src_signed,
                },
            );
        }
        if ((raw >> 49) & 1) != 0 {
            val = self.emit(Some(IrType::U32), Inst::SAbs(val));
        }
        if ((raw >> 45) & 1) != 0 {
            let zero = self.const_u32(0);
            val = self.emit(Some(IrType::U32), Inst::ISub(zero, val));
        }
        if sat {
            let zero = self.const_u32(0);
            let (min_bits, max_bits) = match dst_fmt {
                0 => (
                    if dst_signed && src_signed {
                        0xFFFF_FF80u32
                    } else {
                        0
                    },
                    if dst_signed { 0x7Fu32 } else { 0xFFu32 },
                ),
                1 => (
                    if dst_signed && src_signed {
                        0xFFFF_8000u32
                    } else {
                        0
                    },
                    if dst_signed { 0x7FFFu32 } else { 0xFFFFu32 },
                ),
                _ => (
                    if dst_signed && src_signed {
                        0x8000_0000u32
                    } else {
                        0
                    },
                    if dst_signed { 0x7FFF_FFFFu32 } else { u32::MAX },
                ),
            };
            let min_v = self.const_u32(min_bits);
            let max_v = self.const_u32(max_bits);
            if !dst_signed && src_signed {
                val = self.emit(Some(IrType::U32), Inst::SMax(zero, val));
            }
            val = if dst_signed && src_signed {
                let lo = self.emit(Some(IrType::U32), Inst::SMax(val, min_v));
                self.emit(Some(IrType::U32), Inst::SMin(lo, max_v))
            } else {
                let lo = self.emit(Some(IrType::U32), Inst::UMax(val, min_v));
                self.emit(Some(IrType::U32), Inst::UMin(lo, max_v))
            };
        } else if dst_fmt != 2 {
            let zero = self.const_u32(0);
            let cnt = self.const_u32(if dst_fmt == 0 { 8 } else { 16 });
            val = self.emit(
                Some(IrType::U32),
                Inst::BitFieldExtract {
                    base: val,
                    offset: zero,
                    count: cnt,
                    signed: false,
                },
            );
        }
        self.write_u32(dest, val, guard);
        if ((raw >> 47) & 1) != 0 {
            self.write_logic_flags(val, guard);
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use crate::contract::{ShaderError, TranslateConfig};
    use crate::frontend::maxwell::{lower_maxwell, pack_bundles};
    use crate::header::{MaxwellHeader, PixelImap};
    use crate::ir::Inst;

    const PT: u64 = 7 << 16;
    const EXIT: u64 = (0xE300u64 << 48) | PT | 0x0F;

    fn lower_fs(insns: &[u64]) -> Result<Vec<Inst>, ShaderError> {
        let hdr = MaxwellHeader::parse(&MaxwellHeader::synthetic_fragment(
            &[(0, [PixelImap::Perspective; 4])],
            0x0000_000F,
            false,
        ))
        .unwrap();
        let out = lower_maxwell(&hdr, &pack_bundles(insns), &TranslateConfig::default())?;
        Ok(out
            .program
            .blocks
            .into_iter()
            .flat_map(|b| b.insts.into_iter().map(|n| n.inst))
            .collect())
    }

    #[test]
    fn stage2_conversions_flags_and_variants() {
        let w32 = (2u64 << 10) | (2u64 << 8);
        let i2f_u = lower_fs(&[(0x5CB8u64 << 48) | PT | w32, EXIT]).unwrap();
        assert!(i2f_u.iter().any(|i| matches!(i, Inst::ConvertUToF(_))));
        assert!(
            !i2f_u
                .iter()
                .any(|i| matches!(i, Inst::ConvertSToF(_) | Inst::SAbs(_) | Inst::FNeg(_)))
        );
        let i2f_sa = lower_fs(&[
            (0x5CB8u64 << 48) | (1u64 << 49) | PT | (1u64 << 13) | w32,
            EXIT,
        ])
        .unwrap();
        assert!(i2f_sa.iter().any(|i| matches!(i, Inst::SAbs(_))));
        assert!(i2f_sa.iter().any(|i| matches!(i, Inst::ConvertSToF(_))));
        assert!(!i2f_sa.iter().any(|i| matches!(i, Inst::FNeg(_))));
        let unsigned_abs = lower_fs(&[(0x5CB8u64 << 48) | (1u64 << 49) | PT | w32, EXIT]).unwrap();
        assert!(!unsigned_abs.iter().any(|i| matches!(i, Inst::SAbs(_))));
        let signed_plain = lower_fs(&[(0x5CB8u64 << 48) | PT | (1u64 << 13) | w32, EXIT]).unwrap();
        assert!(!signed_plain.iter().any(|i| matches!(i, Inst::SAbs(_))));
        assert!(
            signed_plain
                .iter()
                .any(|i| matches!(i, Inst::ConvertSToF(_)))
        );
        let i2f_n = lower_fs(&[(0x5CB8u64 << 48) | (1u64 << 45) | PT | w32, EXIT]).unwrap();
        assert!(i2f_n.iter().any(|i| matches!(i, Inst::FNeg(_))));
        let i2f_cb = lower_fs(&[(0x4CB8u64 << 48) | PT | w32, EXIT]).unwrap();
        assert!(i2f_cb.iter().any(|i| matches!(i, Inst::LoadCbuf { .. })));
        let i2f_im = lower_fs(&[(0x38B8u64 << 48) | (7u64 << 20) | PT | w32, EXIT]).unwrap();
        assert!(i2f_im.contains(&Inst::ConstU32(7)));

        let f2i_u0 = lower_fs(&[(0x5CB0u64 << 48) | PT | w32, EXIT]).unwrap();
        assert!(f2i_u0.iter().any(|i| matches!(i, Inst::ConvertFToU(_))));
        assert!(f2i_u0.iter().any(|i| matches!(i, Inst::FRoundEven(_))));
        assert!(
            !f2i_u0
                .iter()
                .any(|i| matches!(i, Inst::FAbs(_) | Inst::FNeg(_) | Inst::ConvertFToS(_)))
        );
        // Bit 49 = abs, bit 45 = neg (matching Maxwell SM_53 I2F/F2F/I2I/F2I encoding).
        let f2i_abs = lower_fs(&[
            (0x5CB0u64 << 48) | (1u64 << 49) | (1u64 << 39) | PT | w32,
            EXIT,
        ])
        .unwrap();
        assert!(f2i_abs.iter().any(|i| matches!(i, Inst::FAbs(_))));
        assert!(f2i_abs.iter().any(|i| matches!(i, Inst::FFloor(_))));
        assert!(!f2i_abs.iter().any(|i| matches!(i, Inst::FNeg(_))));
        let f2i_neg = lower_fs(&[
            (0x5CB0u64 << 48) | (1u64 << 45) | (2u64 << 39) | PT | (1u64 << 12) | w32,
            EXIT,
        ])
        .unwrap();
        assert!(f2i_neg.iter().any(|i| matches!(i, Inst::FNeg(_))));
        assert!(!f2i_neg.iter().any(|i| matches!(i, Inst::FAbs(_))));
        assert!(f2i_neg.iter().any(|i| matches!(i, Inst::FCeil(_))));
        assert!(f2i_neg.iter().any(|i| matches!(i, Inst::ConvertFToS(_))));
        // Exact uam-compiled F2I.S32.F32.TRUNC -R0 word (0x5cb0218000071a00 with @PT).
        let f2i_trunc_neg = lower_fs(&[0x5cb0_2180_0007_1a00u64, EXIT]).unwrap();
        assert!(f2i_trunc_neg.iter().any(|i| matches!(i, Inst::FNeg(_))));
        assert!(!f2i_trunc_neg.iter().any(|i| matches!(i, Inst::FAbs(_))));
        assert!(f2i_trunc_neg.iter().any(|i| matches!(i, Inst::FTrunc(_))));
        let f2i_cb = lower_fs(&[(0x4CB0u64 << 48) | (3u64 << 39) | PT | w32, EXIT]).unwrap();
        assert!(f2i_cb.iter().any(|i| matches!(i, Inst::LoadCbuf { .. })));
        assert!(f2i_cb.iter().any(|i| matches!(i, Inst::FTrunc(_))));

        let f2f_p = lower_fs(&[(0x5CA8u64 << 48) | PT | w32, EXIT]).unwrap();
        assert!(!f2f_p.iter().any(|i| {
            matches!(
                i,
                Inst::FAbs(_) | Inst::FNeg(_) | Inst::Select { .. } | Inst::FRoundEven(_)
            )
        }));
        let f2f_a = lower_fs(&[
            (0x5CA8u64 << 48) | (1u64 << 49) | (8u64 << 39) | PT | w32,
            EXIT,
        ])
        .unwrap();
        assert!(f2f_a.iter().any(|i| matches!(i, Inst::FAbs(_))));
        assert!(f2f_a.iter().any(|i| matches!(i, Inst::FRoundEven(_))));
        let f2f_n = lower_fs(&[
            (0x5CA8u64 << 48) | (1u64 << 45) | (9u64 << 39) | PT | w32,
            EXIT,
        ])
        .unwrap();
        assert!(f2f_n.iter().any(|i| matches!(i, Inst::FNeg(_))));
        assert!(f2f_n.iter().any(|i| matches!(i, Inst::FFloor(_))));
        let f2f_s = lower_fs(&[
            (0x5CA8u64 << 48) | (1u64 << 50) | (10u64 << 39) | PT | w32,
            EXIT,
        ])
        .unwrap();
        assert!(f2f_s.iter().any(|i| matches!(i, Inst::FMax(_, _))));
        assert!(f2f_s.iter().any(|i| matches!(i, Inst::FMin(_, _))));
        assert!(f2f_s.iter().any(|i| matches!(i, Inst::FCeil(_))));
        let f2f_constbuf = lower_fs(&[(0x4CA8u64 << 48) | (11u64 << 39) | PT | w32, EXIT]).unwrap();
        assert!(
            f2f_constbuf
                .iter()
                .any(|i| matches!(i, Inst::LoadCbuf { .. }))
        );
        assert!(f2f_constbuf.iter().any(|i| matches!(i, Inst::FTrunc(_))));
        let f2f_im = lower_fs(&[
            (0x38A8u64 << 48) | (3u64 << 39) | (0x3F800u64 << 20) | PT | w32,
            EXIT,
        ])
        .unwrap();
        assert!(f2f_im.contains(&Inst::ConstF32(1.0f32.to_bits())));

        let i2i_0 = lower_fs(&[(0x5CE0u64 << 48) | PT | w32, EXIT]).unwrap();
        assert!(
            !i2i_0
                .iter()
                .any(|i| matches!(i, Inst::SAbs(_) | Inst::ISub(_, _)))
        );
        let i2i_a = lower_fs(&[(0x5CE0u64 << 48) | (1u64 << 49) | PT | w32, EXIT]).unwrap();
        assert!(i2i_a.iter().any(|i| matches!(i, Inst::SAbs(_))));
        assert!(!i2i_a.iter().any(|i| matches!(i, Inst::ISub(_, _))));
        let int_neg = lower_fs(&[(0x5CE0u64 << 48) | (1u64 << 45) | PT | w32, EXIT]).unwrap();
        assert!(int_neg.iter().any(|i| matches!(i, Inst::ISub(_, _))));
        assert!(!int_neg.iter().any(|i| matches!(i, Inst::SAbs(_))));
        let int_cb = lower_fs(&[(0x4CE0u64 << 48) | PT | w32, EXIT]).unwrap();
        assert!(int_cb.iter().any(|i| matches!(i, Inst::LoadCbuf { .. })));
        let int_im = lower_fs(&[(0x38E0u64 << 48) | (13u64 << 20) | PT | w32, EXIT]).unwrap();
        assert!(int_im.contains(&Inst::ConstU32(13)));
    }

    fn assert_f2i_nan_safe_ir(
        insn: u64,
        is_signed: bool,
        min_bits: u32,
        max_safe_bits: u32,
        hi_bits: u32,
        sat_max_bits: u32,
    ) {
        use crate::ir::{CmpOp, IrType};
        let hdr = MaxwellHeader::parse(&MaxwellHeader::synthetic_fragment(&[], 0x0000_000F, false))
            .unwrap();
        let prog = lower_maxwell(
            &hdr,
            &pack_bundles(&[insn, EXIT]),
            &TranslateConfig::default(),
        )
        .unwrap()
        .program;
        let nodes: Vec<_> = prog.blocks.iter().flat_map(|b| b.insts.iter()).collect();
        // Never use FP unordered-not-equal NaN detection (unsafe under nnan fast-math).
        assert!(!nodes.iter().any(|n| matches!(
            n.inst,
            Inst::CmpF32 {
                op: CmpOp::Ne,
                ordered: false,
                ..
            }
        )));
        // Bit-level NaN check: (BitcastF32ToU32(src) & 0x7FFF_FFFF) > 0x7F80_0000.
        let (nan_cmp_id, abs_id, exp_id) = nodes
            .iter()
            .find_map(|n| match n.inst {
                Inst::CmpU32 {
                    op: CmpOp::Gt,
                    signed: false,
                    lhs,
                    rhs,
                } => Some((n.id, lhs, rhs)),
                _ => None,
            })
            .expect("expected unsigned CmpU32::Gt for bit-level NaN check");
        assert_eq!(
            prog.get_inst(exp_id).unwrap().inst,
            Inst::ConstU32(0x7F80_0000)
        );
        let Inst::BitAnd(raw_id, mask_id) = prog.get_inst(abs_id).unwrap().inst else {
            panic!("expected BitAnd feeding NaN compare");
        };
        assert_eq!(
            prog.get_inst(mask_id).unwrap().inst,
            Inst::ConstU32(0x7FFF_FFFF)
        );
        let Inst::BitcastF32ToU32(src_id) = prog.get_inst(raw_id).unwrap().inst else {
            panic!("expected BitcastF32ToU32 feeding NaN mask");
        };
        // NaN guard replaces NaN with 0.0 BEFORE FP modifiers/rounding.
        let (nan_sel_id, nan_zero, nan_pass) = nodes
            .iter()
            .find_map(|n| match n.inst {
                Inst::Select {
                    cond,
                    if_true,
                    if_false,
                    ty: IrType::F32,
                } if cond == nan_cmp_id => Some((n.id, if_true, if_false)),
                _ => None,
            })
            .expect("expected F32 Select conditioned on bit-level NaN check");
        assert_eq!(prog.get_inst(nan_zero).unwrap().inst, Inst::ConstF32(0));
        assert_eq!(nan_pass, src_id);
        let safe_id = nodes
            .iter()
            .find_map(|n| match n.inst {
                Inst::FRoundEven(arg) if arg == nan_sel_id => Some(n.id),
                _ => None,
            })
            .expect("expected FRoundEven consuming NaN-sanitized input");
        let (fmax_id, lo_id) = nodes
            .iter()
            .find_map(|n| match n.inst {
                Inst::FMax(a, b) if a == safe_id => Some((n.id, b)),
                _ => None,
            })
            .expect("expected FMax(safe, min_val)");
        assert_eq!(prog.get_inst(lo_id).unwrap().inst, Inst::ConstF32(min_bits));
        let (fmin_id, max_safe_id) = nodes
            .iter()
            .find_map(|n| match n.inst {
                Inst::FMin(a, b) if a == fmax_id => Some((n.id, b)),
                _ => None,
            })
            .expect("expected FMin(clamped_lo, max_safe)");
        assert_eq!(
            prog.get_inst(max_safe_id).unwrap().inst,
            Inst::ConstF32(max_safe_bits)
        );
        let conv_id = nodes
            .iter()
            .find_map(|n| match n.inst {
                Inst::ConvertFToS(arg) if is_signed && arg == fmin_id => Some(n.id),
                Inst::ConvertFToU(arg) if !is_signed && arg == fmin_id => Some(n.id),
                _ => None,
            })
            .expect("expected ConvertFToS/U consuming clamped safe value");
        // ge_hi MUST compare `safe` (never an unguarded pre-NaN-check value) against hi_bound.
        let (ge_hi_id, hi_id) = nodes
            .iter()
            .find_map(|n| match n.inst {
                Inst::CmpF32 {
                    op: CmpOp::Ge,
                    ordered: true,
                    lhs,
                    rhs,
                } if lhs == safe_id => Some((n.id, rhs)),
                _ => None,
            })
            .expect("expected CmpF32::Ge comparing `safe` against hi_bound");
        assert_eq!(prog.get_inst(hi_id).unwrap().inst, Inst::ConstF32(hi_bits));
        let sat_id = nodes
            .iter()
            .find_map(|n| match n.inst {
                Inst::Select {
                    cond,
                    if_true,
                    if_false,
                    ty: IrType::U32,
                } if cond == ge_hi_id && if_false == conv_id => Some(if_true),
                _ => None,
            })
            .expect("expected saturation Select choosing sat_max vs conv");
        assert_eq!(
            prog.get_inst(sat_id).unwrap().inst,
            Inst::ConstU32(sat_max_bits)
        );
    }

    #[test]
    fn stage2_f2i_nan_inf_out_of_range_saturation_ir() {
        use crate::ir::{CmpOp, IrType};
        // Signed F2I.S32.F32: bit-level NaN->0.0, clamp [-2^31, 0x4EFF_FFFF], ConvertFToS, safe >= 2^31 -> 0x7FFF_FFFF.
        let signed_f2i = (0x5CB0u64 << 48) | (1u64 << 12) | (2u64 << 10) | (2u64 << 8) | PT;
        assert_f2i_nan_safe_ir(
            signed_f2i,
            true,
            0xCF00_0000,
            0x4EFF_FFFF,
            0x4F00_0000,
            0x7FFF_FFFF,
        );

        // Unsigned F2I.U32.F32: bit-level NaN->0.0, clamp [0.0, 0x4F7F_FFFF], ConvertFToU, safe >= 2^32 -> 0xFFFF_FFFF.
        let unsigned_f2i = (0x5CB0u64 << 48) | (2u64 << 10) | (2u64 << 8) | PT;
        assert_f2i_nan_safe_ir(
            unsigned_f2i,
            false,
            0x0000_0000,
            0x4F7F_FFFF,
            0x4F80_0000,
            0xFFFF_FFFF,
        );

        // F2I with NEG modifier sanitizes NaN BEFORE FNeg/FTrunc so no FP op observes NaN.
        let hdr = MaxwellHeader::parse(&MaxwellHeader::synthetic_fragment(&[], 0x0000_000F, false))
            .unwrap();
        let prog = lower_maxwell(
            &hdr,
            &pack_bundles(&[0x5cb0_2180_0007_1a00u64, EXIT]),
            &TranslateConfig::default(),
        )
        .unwrap()
        .program;
        let nodes: Vec<_> = prog.blocks.iter().flat_map(|b| b.insts.iter()).collect();
        let nan_cmp = nodes
            .iter()
            .find(|n| {
                matches!(
                    n.inst,
                    Inst::CmpU32 {
                        op: CmpOp::Gt,
                        signed: false,
                        ..
                    }
                )
            })
            .unwrap();
        let nan_sel = nodes
            .iter()
            .find(|n| {
                matches!(
                    n.inst,
                    Inst::Select {
                        cond,
                        ty: IrType::F32,
                        ..
                    } if cond == nan_cmp.id
                )
            })
            .unwrap();
        let fneg = nodes
            .iter()
            .find(|n| matches!(n.inst, Inst::FNeg(arg) if arg == nan_sel.id))
            .expect("expected FNeg consuming NaN-sanitized float");
        let safe = nodes
            .iter()
            .find(|n| matches!(n.inst, Inst::FTrunc(arg) if arg == fneg.id))
            .expect("expected FTrunc consuming FNeg(non_nan)");
        assert!(nodes.iter().any(|n| matches!(
            n.inst,
            Inst::CmpF32 {
                op: CmpOp::Ge,
                ordered: true,
                lhs,
                ..
            } if lhs == safe.id
        )));
    }

    #[test]
    fn stage2_f2i_ftz_flushes_subnormals_before_rounding() {
        use crate::ir::{CmpOp, IrType};
        let base_f2i = (0x5CB0u64 << 48) | (2u64 << 10) | (2u64 << 8) | PT;
        let no_ftz = lower_fs(&[base_f2i, EXIT]).unwrap();
        assert!(
            !no_ftz
                .iter()
                .any(|i| matches!(i, Inst::ConstU32(0x0080_0000)))
        );
        // Without FTZ only the NaN bit-mask emits BitAnd; no subnormal CmpU32::Lt is emitted.
        assert_eq!(
            no_ftz
                .iter()
                .filter(|i| matches!(i, Inst::BitAnd(_, _)))
                .count(),
            1
        );
        assert!(!no_ftz.iter().any(|i| matches!(
            i,
            Inst::CmpU32 {
                op: CmpOp::Lt,
                signed: false,
                ..
            }
        )));

        let ftz_f2i = base_f2i | (1u64 << 44);
        let with_ftz = lower_fs(&[ftz_f2i, EXIT]).unwrap();
        let bitcast_pos = with_ftz
            .iter()
            .position(|i| matches!(i, Inst::BitcastF32ToU32(_)))
            .expect("expected BitcastF32ToU32 for F2I.FTZ");
        let bitand_pos = with_ftz
            .iter()
            .position(|i| matches!(i, Inst::BitAnd(_, _)))
            .expect("expected BitAnd(0x7FFF_FFFF) for F2I.FTZ");
        let cmp_pos = with_ftz
            .iter()
            .position(|i| {
                matches!(
                    i,
                    Inst::CmpU32 {
                        op: CmpOp::Lt,
                        signed: false,
                        ..
                    }
                )
            })
            .expect("expected unsigned CmpU32::Lt for F2I.FTZ");
        let round_pos = with_ftz
            .iter()
            .position(|i| matches!(i, Inst::FRoundEven(_)))
            .expect("expected FRoundEven");
        assert_eq!(
            with_ftz
                .iter()
                .filter(|i| matches!(i, Inst::BitAnd(_, _)))
                .count(),
            2
        );
        assert!(
            with_ftz
                .iter()
                .any(|i| matches!(i, Inst::ConstU32(0x7FFF_FFFF)))
        );
        assert!(
            with_ftz
                .iter()
                .any(|i| matches!(i, Inst::ConstU32(0x0080_0000)))
        );
        assert!(bitcast_pos < bitand_pos);
        assert!(bitand_pos < cmp_pos);
        assert!(cmp_pos < round_pos);
        // Select flushing subnormal to 0.0 must precede rounding.
        assert!(with_ftz[cmp_pos..round_pos].iter().any(|i| matches!(
            i,
            Inst::Select {
                ty: IrType::F32,
                ..
            }
        )));
    }

    #[test]
    fn stage2_i2f_widths_selectors_and_directed_rounding() {
        // I2F S8 selector=3 + abs -> BitFieldExtract(offset=24, count=8, signed=true) + SmallAbs(0xFFFF_FF80) + ConvertSToF.
        let i2f_s8 = (0x5CB8u64 << 48)
            | (1u64 << 49) // abs
            | (3u64 << 41) // selector 3
            | (1u64 << 39) // RM (exact for 8-bit -> no FindUMsb)
            | PT
            | (1u64 << 13) // signed
            | (2u64 << 8); // F32 dest, U8 src
        let s8 = lower_fs(&[i2f_s8, EXIT]).unwrap();
        assert!(s8.contains(&Inst::ConstU32(24)));
        assert!(s8.contains(&Inst::ConstU32(8)));
        assert!(s8.contains(&Inst::ConstU32(0xFFFF_FF80)));
        assert!(
            s8.iter()
                .any(|i| matches!(i, Inst::BitFieldExtract { signed: true, .. }))
        );
        assert!(s8.iter().any(|i| matches!(i, Inst::ConvertSToF(_))));
        assert!(!s8.iter().any(|i| matches!(i, Inst::FindUMsb(_))));

        // I2F S8 selector=3 without abs -> no SAbs emitted (signed=true, abs=false).
        let s8_no_abs = lower_fs(&[i2f_s8 & !(1u64 << 49), EXIT]).unwrap();
        assert!(!s8_no_abs.iter().any(|i| matches!(i, Inst::SAbs(_))));

        // I2F S16 selector=2 + abs -> BitFieldExtract(offset=16, count=16, signed=true) + SmallAbs(0xFFFF_8000).
        let i2f_s16 = (0x5CB8u64 << 48)
            | (1u64 << 49)
            | (2u64 << 41)
            | PT
            | (1u64 << 13)
            | (1u64 << 10)
            | (2u64 << 8);
        let s16 = lower_fs(&[i2f_s16, EXIT]).unwrap();
        assert!(s16.contains(&Inst::ConstU32(16)));
        assert!(s16.contains(&Inst::ConstU32(0xFFFF_8000)));
        assert!(s16.iter().any(|i| matches!(i, Inst::SAbs(_))));

        // I2F U16 selector=0 (unsigned, no SAbs) -> ConvertUToF.
        let unsigned_16 = (0x5CB8u64 << 48) | PT | (1u64 << 10) | (2u64 << 8);
        let u16_ir = lower_fs(&[unsigned_16, EXIT]).unwrap();
        assert!(
            u16_ir
                .iter()
                .any(|i| matches!(i, Inst::BitFieldExtract { signed: false, .. }))
        );
        assert!(u16_ir.iter().any(|i| matches!(i, Inst::ConvertUToF(_))));
        assert!(!u16_ir.iter().any(|i| matches!(i, Inst::SAbs(_))));

        // I2F U32 directed rounding: RM(1) & RZ(3) emit FindUMsb with 1 IAdd (exp+127), RP(2) emits 2 IAdds (exp+127 & bits+inc).
        let base_u32 = (0x5CB8u64 << 48) | PT | (2u64 << 10) | (2u64 << 8);
        let u_neg_inf = lower_fs(&[base_u32 | (1u64 << 39), EXIT]).unwrap();
        assert!(u_neg_inf.iter().any(|i| matches!(i, Inst::FindUMsb(_))));
        assert_eq!(
            u_neg_inf
                .iter()
                .filter(|i| matches!(i, Inst::IAdd(_, _)))
                .count(),
            1
        );
        assert!(!u_neg_inf.contains(&Inst::ConstU32(0x8000_0000)));

        let u_pos_inf = lower_fs(&[base_u32 | (2u64 << 39), EXIT]).unwrap();
        assert_eq!(
            u_pos_inf
                .iter()
                .filter(|i| matches!(i, Inst::IAdd(_, _)))
                .count(),
            2
        );
        assert!(
            u_pos_inf
                .iter()
                .any(|i| matches!(i, Inst::LogicalAnd(_, _)))
        );

        let u_trunc = lower_fs(&[base_u32 | (3u64 << 39), EXIT]).unwrap();
        assert_eq!(
            u_trunc
                .iter()
                .filter(|i| matches!(i, Inst::IAdd(_, _)))
                .count(),
            1
        );

        // I2F S32 directed rounding: RM(1) & RP(2) emit sign bit 0x8000_0000 + 2 IAdds; RP emits LogicalNot(!is_neg).
        let signed_32 = base_u32 | (1u64 << 13);
        let s_neg_inf = lower_fs(&[signed_32 | (1u64 << 39), EXIT]).unwrap();
        assert!(s_neg_inf.contains(&Inst::ConstU32(0x8000_0000)));
        assert_eq!(
            s_neg_inf
                .iter()
                .filter(|i| matches!(i, Inst::IAdd(_, _)))
                .count(),
            2
        );
        assert!(!s_neg_inf.iter().any(|i| matches!(i, Inst::LogicalNot(_))));

        let s_pos_inf = lower_fs(&[signed_32 | (2u64 << 39), EXIT]).unwrap();
        assert!(s_pos_inf.iter().any(|i| matches!(i, Inst::LogicalNot(_))));
        assert_eq!(
            s_pos_inf
                .iter()
                .filter(|i| matches!(i, Inst::IAdd(_, _)))
                .count(),
            2
        );
    }

    #[test]
    fn stage2_i2i_widths_sat_and_f2f_ftz() {
        use crate::ir::IrType;
        // I2I U8->U16 (non-SAT, selector=2): extracts 8 bits at offset 16, truncates to 16 bits.
        let i2i_u8_u16 = (0x5CE0u64 << 48) | (2u64 << 41) | PT | (1u64 << 8);
        let r1 = lower_fs(&[i2i_u8_u16, EXIT]).unwrap();
        assert!(r1.contains(&Inst::ConstU32(8)));
        assert!(r1.contains(&Inst::ConstU32(16)));
        assert_eq!(
            r1.iter()
                .filter(|i| matches!(i, Inst::BitFieldExtract { signed: false, .. }))
                .count(),
            2
        );

        // I2I U8->U16 (non-SAT, selector=3): boundary selector 3 extracts bits 24..32.
        let i2i_u8_sel3 = (0x5CE0u64 << 48) | (3u64 << 41) | PT | (1u64 << 8);
        let r_sel3 = lower_fs(&[i2i_u8_sel3, EXIT]).unwrap();
        assert!(r_sel3.contains(&Inst::ConstU32(24)));

        // I2I S16->U8 with SAT (src_signed=1, dst_signed=0): SMax(0, val) + UMax/UMin(0..0xFF).
        let i2i_s16_u8_sat = (0x5CE0u64 << 48)
            | (1u64 << 50) // sat
            | (2u64 << 41) // selector 2
            | PT
            | (1u64 << 13) // src_signed
            | (1u64 << 10); // src=16, dst=8
        let r2 = lower_fs(&[i2i_s16_u8_sat, EXIT]).unwrap();
        assert!(r2.contains(&Inst::ConstU32(0xFF)));
        assert!(r2.iter().any(|i| matches!(i, Inst::SMax(_, _))));
        assert!(r2.iter().any(|i| matches!(i, Inst::UMin(_, _))));

        // I2I S32->S8 SAT (0xFFFF_FF80..0x7F), S32->S16 SAT (0xFFFF_8000..0x7FFF), S32->S32 SAT (0x8000_0000..0x7FFF_FFFF).
        let s32_sat =
            (0x5CE0u64 << 48) | (1u64 << 50) | PT | (1u64 << 13) | (1u64 << 12) | (2u64 << 10);
        let sat_s8 = lower_fs(&[s32_sat, EXIT]).unwrap();
        assert!(sat_s8.contains(&Inst::ConstU32(0xFFFF_FF80)));
        assert!(sat_s8.contains(&Inst::ConstU32(0x7F)));
        assert!(sat_s8.iter().any(|i| matches!(i, Inst::SMin(_, _))));

        let sat_s16 = lower_fs(&[s32_sat | (1u64 << 8), EXIT]).unwrap();
        assert!(sat_s16.contains(&Inst::ConstU32(0xFFFF_8000)));
        assert!(sat_s16.contains(&Inst::ConstU32(0x7FFF)));

        let sat_s32 = lower_fs(&[s32_sat | (2u64 << 8), EXIT]).unwrap();
        assert!(sat_s32.contains(&Inst::ConstU32(0x8000_0000)));
        assert!(sat_s32.contains(&Inst::ConstU32(0x7FFF_FFFF)));

        // I2I U32->U16 SAT (0..0xFFFF) and U32->U32 SAT (0..u32::MAX) and U32->S8 SAT (0..0x7F, UClamp).
        let u32_sat = (0x5CE0u64 << 48) | (1u64 << 50) | PT | (2u64 << 10);
        let clamp_u16 = lower_fs(&[u32_sat | (1u64 << 8), EXIT]).unwrap();
        assert!(clamp_u16.contains(&Inst::ConstU32(0xFFFF)));
        assert!(
            !clamp_u16
                .iter()
                .any(|i| matches!(i, Inst::SMax(_, _) | Inst::SMin(_, _)))
        );

        let clamp_u32 = lower_fs(&[u32_sat | (2u64 << 8), EXIT]).unwrap();
        assert!(clamp_u32.contains(&Inst::ConstU32(u32::MAX)));

        let sat_u2s8 = lower_fs(&[u32_sat | (1u64 << 12), EXIT]).unwrap();
        assert!(sat_u2s8.contains(&Inst::ConstU32(0x7F)));
        assert!(!sat_u2s8.contains(&Inst::ConstU32(0xFFFF_FF80)));

        let sat_u2s16 = lower_fs(&[u32_sat | (1u64 << 12) | (1u64 << 8), EXIT]).unwrap();
        assert!(sat_u2s16.contains(&Inst::ConstU32(0x7FFF)));
        assert!(!sat_u2s16.contains(&Inst::ConstU32(0xFFFF_8000)));

        let sat_u2s32 = lower_fs(&[u32_sat | (1u64 << 12) | (2u64 << 8), EXIT]).unwrap();
        assert!(sat_u2s32.contains(&Inst::ConstU32(0x7FFF_FFFF)));
        assert!(!sat_u2s32.contains(&Inst::ConstU32(0x8000_0000)));

        // I2I non-SAT 32->8 truncates with count=8.
        let trunc_8 = lower_fs(&[(0x5CE0u64 << 48) | PT | (2u64 << 10), EXIT]).unwrap();
        assert!(trunc_8.contains(&Inst::ConstU32(8)));
        assert!(
            trunc_8
                .iter()
                .any(|i| matches!(i, Inst::BitFieldExtract { signed: false, .. }))
        );

        // F2F with FTZ (bit 44 = 1) flushes subnormal before rounding, while FTZ = 0 does not.
        let f2f_base = (0x5CA8u64 << 48) | (8u64 << 39) | PT | (2u64 << 10) | (2u64 << 8);
        let f2f_no_ftz = lower_fs(&[f2f_base, EXIT]).unwrap();
        assert!(!f2f_no_ftz.iter().any(|i| matches!(
            i,
            Inst::Select {
                ty: IrType::F32,
                ..
            }
        )));
        let f2f_ftz = lower_fs(&[f2f_base | (1u64 << 44), EXIT]).unwrap();
        assert!(f2f_ftz.contains(&Inst::ConstU32(0x0080_0000)));
        assert!(f2f_ftz.iter().any(|i| matches!(
            i,
            Inst::Select {
                ty: IrType::F32,
                ..
            }
        )));
    }

    #[test]
    fn stage2_i2f_neg_preserves_signed_int_min() {
        use crate::ir::IrType;
        // S8 neg=1, abs=0 -> checks 0xFFFF_FF80 and selects val vs FNeg(val).
        let i2f_s8_neg = (0x5CB8u64 << 48) | (1u64 << 45) | PT | (1u64 << 13) | (2u64 << 8);
        let r_s8 = lower_fs(&[i2f_s8_neg, EXIT]).unwrap();
        assert!(r_s8.contains(&Inst::ConstU32(0xFFFF_FF80)));
        assert!(r_s8.iter().any(|i| matches!(i, Inst::FNeg(_))));
        assert!(r_s8.iter().any(|i| matches!(
            i,
            Inst::Select {
                ty: IrType::F32,
                ..
            }
        )));

        // S16 neg=1, abs=0 -> checks 0xFFFF_8000 and selects val vs FNeg(val).
        let i2f_s16_neg =
            (0x5CB8u64 << 48) | (1u64 << 45) | PT | (1u64 << 13) | (1u64 << 10) | (2u64 << 8);
        let r_s16 = lower_fs(&[i2f_s16_neg, EXIT]).unwrap();
        assert!(r_s16.contains(&Inst::ConstU32(0xFFFF_8000)));
        assert!(r_s16.iter().any(|i| matches!(
            i,
            Inst::Select {
                ty: IrType::F32,
                ..
            }
        )));

        // S32 neg=1, abs=0 -> checks 0x8000_0000 and selects val vs FNeg(val).
        let i2f_s32_neg =
            (0x5CB8u64 << 48) | (1u64 << 45) | PT | (1u64 << 13) | (2u64 << 10) | (2u64 << 8);
        let r_s32 = lower_fs(&[i2f_s32_neg, EXIT]).unwrap();
        assert!(r_s32.contains(&Inst::ConstU32(0x8000_0000)));
        assert!(r_s32.iter().any(|i| matches!(
            i,
            Inst::Select {
                ty: IrType::F32,
                ..
            }
        )));

        // S32 neg=1, abs=1 -> NO INT_MIN Select (just SAbs + ConvertSToF + FNeg).
        let r_s32_abs_neg = lower_fs(&[i2f_s32_neg | (1u64 << 49), EXIT]).unwrap();
        assert!(r_s32_abs_neg.iter().any(|i| matches!(i, Inst::FNeg(_))));
        assert!(!r_s32_abs_neg.iter().any(|i| matches!(
            i,
            Inst::Select {
                ty: IrType::F32,
                ..
            }
        )));

        // U32 neg=1, abs=0 (unsigned) -> NO INT_MIN Select (just ConvertUToF + FNeg).
        let unsigned_32_neg = (0x5CB8u64 << 48) | (1u64 << 45) | PT | (2u64 << 10) | (2u64 << 8);
        let r_u32_neg = lower_fs(&[unsigned_32_neg, EXIT]).unwrap();
        assert!(r_u32_neg.iter().any(|i| matches!(i, Inst::FNeg(_))));
        assert!(!r_u32_neg.iter().any(|i| matches!(
            i,
            Inst::Select {
                ty: IrType::F32,
                ..
            }
        )));

        // Directed rounding with NEG flips RM(1) <-> RP(2) while keeping RZ(3) unchanged:
        // S32 RM + NEG -> converts as RP (emits LogicalNot(!is_neg)); S32 RP + NEG -> converts as RM (no LogicalNot).
        let s32_floor_neg = lower_fs(&[i2f_s32_neg | (1u64 << 39), EXIT]).unwrap();
        assert!(
            s32_floor_neg
                .iter()
                .any(|i| matches!(i, Inst::LogicalNot(_)))
        );
        let s32_ceil_neg = lower_fs(&[i2f_s32_neg | (2u64 << 39), EXIT]).unwrap();
        assert!(
            !s32_ceil_neg
                .iter()
                .any(|i| matches!(i, Inst::LogicalNot(_)))
        );
        // U32 RZ + NEG keeps RZ (1 IAdd for exp+127, no increment).
        let u32_rz_neg = lower_fs(&[unsigned_32_neg | (3u64 << 39), EXIT]).unwrap();
        assert_eq!(
            u32_rz_neg
                .iter()
                .filter(|i| matches!(i, Inst::IAdd(_, _)))
                .count(),
            1
        );
    }

    #[test]
    fn stage2_f2f_f16_pack_unpack_and_fail_closed() {
        // F2F.F32.F16 reg (selector = 0 -> high = false, selector = 1 -> high = true).
        let f16_to_f32_lo = (0x5CA8u64 << 48) | PT | (1u64 << 10) | (2u64 << 8);
        let lo = lower_fs(&[f16_to_f32_lo, EXIT]).unwrap();
        assert!(
            lo.iter()
                .any(|i| matches!(i, Inst::UnpackHalf2x16 { high: false, .. }))
        );
        let hi = lower_fs(&[f16_to_f32_lo | (1u64 << 41), EXIT]).unwrap();
        assert!(
            hi.iter()
                .any(|i| matches!(i, Inst::UnpackHalf2x16 { high: true, .. }))
        );

        // F2F.F32.F16 cbuf (selector = 0 -> high = false, selector = 1 -> high = true) and imm (0x3C00 = 1.0h, high = false).
        let f16_cbuf_lo = (0x4CA8u64 << 48) | PT | (1u64 << 10) | (2u64 << 8);
        let cb_lo = lower_fs(&[f16_cbuf_lo, EXIT]).unwrap();
        assert!(cb_lo.iter().any(|i| matches!(i, Inst::LoadCbuf { .. })));
        assert!(
            cb_lo
                .iter()
                .any(|i| matches!(i, Inst::UnpackHalf2x16 { high: false, .. }))
        );
        let cb = lower_fs(&[f16_cbuf_lo | (1u64 << 41), EXIT]).unwrap();
        assert!(
            cb.iter()
                .any(|i| matches!(i, Inst::UnpackHalf2x16 { high: true, .. }))
        );
        // F2F.F32.F32 reg reads register (not imm20) when reg holds a non-zero value.
        let mov_r1 =
            (0x0100u64 << 48) | (u64::from(1.0f32.to_bits()) << 20) | PT | (0xFu64 << 12) | 1;
        let f32_reg = (0x5CA8u64 << 48) | (1u64 << 20) | PT | (2u64 << 10) | (2u64 << 8);
        let f32_r = lower_fs(&[mov_r1, f32_reg, EXIT]).unwrap();
        assert!(!f32_r.contains(&Inst::ConstF32(1u32 << 12)));
        let f16_imm = (0x38A8u64 << 48) | (0x3C00u64 << 20) | PT | (1u64 << 10) | (2u64 << 8);
        let im = lower_fs(&[f16_imm, EXIT]).unwrap();
        assert!(im.contains(&Inst::ConstU32(0x3C00)));
        assert!(
            im.iter()
                .any(|i| matches!(i, Inst::UnpackHalf2x16 { high: false, .. }))
        );
        // F2F.F32.F16 imm with sign bit 56 fails closed.
        assert!(matches!(
            lower_fs(&[f16_imm | (1u64 << 56), EXIT]),
            Err(ShaderError::UnsupportedFeature { .. })
        ));

        // F2F.F16.F32 reg -> PackHalf2x16; directed rounding (!= 0) and bit 42 fail closed.
        let f32_to_f16 = (0x5CA8u64 << 48) | PT | (2u64 << 10) | (1u64 << 8);
        let pk = lower_fs(&[f32_to_f16, EXIT]).unwrap();
        assert!(pk.iter().any(|i| matches!(i, Inst::PackHalf2x16(_, _))));
        assert!(matches!(
            lower_fs(&[f32_to_f16 | (1u64 << 39), EXIT]),
            Err(ShaderError::UnsupportedFeature { .. })
        ));
        assert!(matches!(
            lower_fs(&[f32_to_f16 | (1u64 << 42), EXIT]),
            Err(ShaderError::UnsupportedFeature {
                detail: "F2F cross-width integer rounding (bit 42) not supported",
                ..
            })
        ));
        // F2F.F32.F16 reg with bit 42 (integer rounding) fails closed (D-W17-1).
        assert!(matches!(
            lower_fs(&[f16_to_f32_lo | (1u64 << 42), EXIT]),
            Err(ShaderError::UnsupportedFeature {
                detail: "F2F cross-width integer rounding (bit 42) not supported",
                ..
            })
        ));

        // F2F.F16.F16 reg with ROUND -> UnpackHalf2x16 + FRoundEven + PackHalf2x16.
        let f16_to_f16_rnd = (0x5CA8u64 << 48) | (8u64 << 39) | PT | (1u64 << 10) | (1u64 << 8);
        let hh = lower_fs(&[f16_to_f16_rnd, EXIT]).unwrap();
        assert!(hh.iter().any(|i| matches!(i, Inst::UnpackHalf2x16 { .. })));
        assert!(hh.iter().any(|i| matches!(i, Inst::FRoundEven(_))));
        assert!(hh.iter().any(|i| matches!(i, Inst::PackHalf2x16(_, _))));

        // F2I with F16 source selects low vs high lane via bit 41.
        let f2i_f16_lo = (0x5CB0u64 << 48) | PT | (1u64 << 10) | (2u64 << 8);
        let f2i_f16_hi = f2i_f16_lo | (1u64 << 41);
        let ir_lo = lower_fs(&[f2i_f16_lo, EXIT]).unwrap();
        let ir_hi = lower_fs(&[f2i_f16_hi, EXIT]).unwrap();
        assert!(
            ir_lo
                .iter()
                .any(|i| matches!(i, Inst::UnpackHalf2x16 { high: false, .. }))
        );
        assert!(
            ir_hi
                .iter()
                .any(|i| matches!(i, Inst::UnpackHalf2x16 { high: true, .. }))
        );
    }

    #[test]
    fn i2f_f2f_f2i_64bit_and_cc_lowering() {
        const PT: u64 = 7u64 << 16;
        const EXIT: u64 = 0xE300_0000_0007_000Fu64;
        // I2F.F32.U64 reg (int_fmt=3, float_fmt=2), I2F.F32.S64 reg with abs+neg, I2F.F64.S32 reg,
        // and I2F.F32.U32.CC all lower cleanly.
        let i2f_u64 =
            lower_fs(&[(0x5CB8u64 << 48) | PT | (3u64 << 10) | (2u64 << 8), EXIT]).unwrap();
        assert!(i2f_u64.iter().any(|i| matches!(i, Inst::FindUMsb(_))));
        let signed_to_f32 = lower_fs(&[
            (0x5CB8u64 << 48) | (1u64 << 45) | PT | (1u64 << 13) | (3u64 << 10) | (2u64 << 8),
            EXIT,
        ])
        .unwrap();
        assert!(signed_to_f32.iter().any(|i| matches!(i, Inst::FNeg(_))));
        let unsigned_to_f64 = lower_fs(&[
            (0x5CB8u64 << 48) | PT | (1u64 << 13) | (2u64 << 10) | (3u64 << 8),
            EXIT,
        ])
        .unwrap();
        assert!(
            unsigned_to_f64
                .iter()
                .any(|i| matches!(i, Inst::ConvertSToF(_)))
        );
        let i2f_cc = lower_fs(&[
            (0x5CB8u64 << 48) | (1u64 << 47) | PT | (2u64 << 10) | (2u64 << 8),
            EXIT,
        ])
        .unwrap();
        assert!(i2f_cc.iter().any(|i| matches!(i, Inst::CmpF32 { .. })));

        // F2F.F32.F64 / F2F.F64.F32 / F2I.S32.F64 / F2I.S32.F32 imm all lower cleanly.
        assert!(lower_fs(&[(0x5CA8u64 << 48) | PT | (3u64 << 10) | (2u64 << 8), EXIT]).is_ok());
        assert!(lower_fs(&[(0x5CA8u64 << 48) | PT | (2u64 << 10) | (3u64 << 8), EXIT]).is_ok());
        assert!(lower_fs(&[(0x5CB0u64 << 48) | PT | (3u64 << 10) | (2u64 << 8), EXIT]).is_ok());
        assert!(lower_fs(&[(0x38B0u64 << 48) | PT | (2u64 << 10) | (2u64 << 8), EXIT]).is_ok());
    }
}
