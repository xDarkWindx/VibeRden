//! Ampere `SM_86`/`SM_87` numeric conversion lowering (`I2F`/`I2FP`, `F2I`, `F2F`, `F2FP`, `I2I`, `FRND`).
//!
//! Bitfields verified against `Vibeden/src/shader_recompiler/frontend/ampere/ops_convert.cpp`.

use crate::contract::ShaderError;
use crate::frontend::ampere::decode::{
    AmpereInsn, Operand, OperandKind, REG_RZ, UREG_URZ, extract_source,
};
use crate::frontend::ampere::lower::AmpereLowerCtx;
use crate::ir::{CmpOp, Inst, IrType, ValueId};

impl AmpereLowerCtx<'_> {
    fn round_f32(&mut self, val: ValueId, rounding: u32) -> ValueId {
        match rounding & 3 {
            0 => self.emit(Some(IrType::F32), Inst::FRoundEven(val)),
            1 => self.emit(Some(IrType::F32), Inst::FFloor(val)),
            2 => self.emit(Some(IrType::F32), Inst::FCeil(val)),
            _ => self.emit(Some(IrType::F32), Inst::FTrunc(val)),
        }
    }

    /// Integer-bit NaN test (`|bits| > 0x7F80_0000`), immune to driver fast-math folding.
    fn is_nan_f32(&mut self, val: ValueId) -> ValueId {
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

    /// Software IEEE-754 binary64 `(lo, hi)` -> `f32` conversion using pure 32-bit IR ops
    /// (requires no Vulkan `shaderFloat64` capability).
    fn eval_operand_f64_as_f32(
        &mut self,
        src: Operand,
        insn_offset: u32,
    ) -> Result<ValueId, ShaderError> {
        let (lo, hi) = match src.kind {
            OperandKind::Reg(r) => {
                if r == REG_RZ {
                    (self.const_u32(0), self.const_u32(0))
                } else {
                    (self.read_u32(r), self.read_u32(r.saturating_add(1)))
                }
            }
            OperandKind::Ureg(u) => {
                if u == UREG_URZ {
                    (self.const_u32(0), self.const_u32(0))
                } else {
                    (self.read_ur(u), self.read_ur(u.saturating_add(1)))
                }
            }
            OperandKind::Cbuf { bank, byte_offset } => {
                let low_word = self.read_cbuf_u32(bank, byte_offset, insn_offset)?;
                let high_word =
                    self.read_cbuf_u32(bank, byte_offset.saturating_add(4), insn_offset)?;
                (low_word, high_word)
            }
            OperandKind::Imm(imm) => (self.const_u32(0), self.const_u32(imm)),
        };

        let sign_mask = self.const_u32(0x8000_0000);
        let sign = self.emit(Some(IrType::U32), Inst::BitAnd(hi, sign_mask));
        let c20 = self.const_u32(20);
        let exp_shifted = self.emit(Some(IrType::U32), Inst::ShrU(hi, c20));
        let exp_mask64 = self.const_u32(0x7FF);
        let exp64 = self.emit(Some(IrType::U32), Inst::BitAnd(exp_shifted, exp_mask64));
        let mant_mask = self.const_u32(0x000F_FFFF);
        let mant_hi = self.emit(Some(IrType::U32), Inst::BitAnd(hi, mant_mask));
        let c3 = self.const_u32(3);
        let c29 = self.const_u32(29);
        let mant_top = self.emit(Some(IrType::U32), Inst::Shl(mant_hi, c3));
        let mant_bot = self.emit(Some(IrType::U32), Inst::ShrU(lo, c29));
        let mant23 = self.emit(Some(IrType::U32), Inst::BitOr(mant_top, mant_bot));

        let c896 = self.const_u32(896);
        let c1151 = self.const_u32(1151);
        let c23 = self.const_u32(23);
        let exp32_unshifted = self.emit(Some(IrType::U32), Inst::ISub(exp64, c896));
        let exp32 = self.emit(Some(IrType::U32), Inst::Shl(exp32_unshifted, c23));
        let sign_exp = self.emit(Some(IrType::U32), Inst::BitOr(sign, exp32));
        let normal_bits = self.emit(Some(IrType::U32), Inst::BitOr(sign_exp, mant23));

        let inf_exp = self.const_u32(0x7F80_0000);
        let inf_bits = self.emit(Some(IrType::U32), Inst::BitOr(sign, inf_exp));
        let qnan_bit = self.const_u32(0x0040_0000);
        let nan_bits = self.emit(Some(IrType::U32), Inst::BitOr(inf_bits, qnan_bit));

        let zero = self.const_u32(0);
        let mant_any = self.emit(Some(IrType::U32), Inst::BitOr(mant_hi, lo));
        let has_mant = self.emit(
            Some(IrType::U1),
            Inst::CmpU32 {
                op: CmpOp::Ne,
                signed: false,
                lhs: mant_any,
                rhs: zero,
            },
        );
        let special_bits = self.emit(
            Some(IrType::U32),
            Inst::Select {
                cond: has_mant,
                if_true: nan_bits,
                if_false: inf_bits,
                ty: IrType::U32,
            },
        );

        let is_under = self.emit(
            Some(IrType::U1),
            Inst::CmpU32 {
                op: CmpOp::Le,
                signed: false,
                lhs: exp64,
                rhs: c896,
            },
        );
        let is_over = self.emit(
            Some(IrType::U1),
            Inst::CmpU32 {
                op: CmpOp::Ge,
                signed: false,
                lhs: exp64,
                rhs: c1151,
            },
        );
        let is_special = self.emit(
            Some(IrType::U1),
            Inst::CmpU32 {
                op: CmpOp::Eq,
                signed: false,
                lhs: exp64,
                rhs: exp_mask64,
            },
        );

        let r1 = self.emit(
            Some(IrType::U32),
            Inst::Select {
                cond: is_over,
                if_true: inf_bits,
                if_false: normal_bits,
                ty: IrType::U32,
            },
        );
        let r2 = self.emit(
            Some(IrType::U32),
            Inst::Select {
                cond: is_under,
                if_true: sign,
                if_false: r1,
                ty: IrType::U32,
            },
        );
        let bits = self.emit(
            Some(IrType::U32),
            Inst::Select {
                cond: is_special,
                if_true: special_bits,
                if_false: r2,
                ty: IrType::U32,
            },
        );

        let mut f = self.emit(Some(IrType::F32), Inst::BitcastU32ToF32(bits));
        if src.abs {
            f = self.emit(Some(IrType::F32), Inst::FAbs(f));
        }
        if src.negate {
            f = self.emit(Some(IrType::F32), Inst::FNeg(f));
        }
        Ok(f)
    }

    /// Converts an integral-rounded non-NaN `f32` into an exact 64-bit `(lo, hi)` integer pair
    /// using pure 32-bit IR (no SPIR-V `Int64` capability needed).
    #[expect(
        clippy::too_many_lines,
        reason = "emits unsigned and signed 64-bit integer saturation and two's-complement negation in pure 32-bit IR"
    )]
    fn convert_rounded_f32_to_i64(
        &mut self,
        rounded: ValueId,
        is_nan: ValueId,
        dst_signed: bool,
    ) -> (ValueId, ValueId) {
        let zero_u = self.const_u32(0);
        let zero_f = self.const_f32(0.0f32.to_bits());
        let scale_down = self.const_f32(0x2F80_0000); // 2^-32
        let scale_up = self.const_f32(0x4F80_0000); // 2^32

        if !dst_signed {
            // Clamp to [0.0, 2^64 - 2^40] (`0x5F7F_FFFF`), saturating >= 2^64 (`0x5F80_0000`) to u64::MAX.
            let max_safe = self.const_f32(0x5F7F_FFFF);
            let hi_bound = self.const_f32(0x5F80_0000);
            let clamped_lo = self.emit(Some(IrType::F32), Inst::FMax(rounded, zero_f));
            let clamped = self.emit(Some(IrType::F32), Inst::FMin(clamped_lo, max_safe));

            let scaled = self.emit(Some(IrType::F32), Inst::FMul(clamped, scale_down));
            let hi_f = self.emit(Some(IrType::F32), Inst::FFloor(scaled));
            let hi_u = self.emit(Some(IrType::U32), Inst::ConvertFToU(hi_f));
            let hi_back = self.emit(Some(IrType::F32), Inst::FMul(hi_f, scale_up));
            let neg_hi_back = self.emit(Some(IrType::F32), Inst::FNeg(hi_back));
            let rem_f = self.emit(Some(IrType::F32), Inst::FAdd(clamped, neg_hi_back));
            let rem_pos = self.emit(Some(IrType::F32), Inst::FMax(rem_f, zero_f));
            let lo_u = self.emit(Some(IrType::U32), Inst::ConvertFToU(rem_pos));

            let ge_max = self.emit(
                Some(IrType::U1),
                Inst::CmpF32 {
                    op: CmpOp::Ge,
                    ordered: true,
                    lhs: rounded,
                    rhs: hi_bound,
                },
            );
            let all_ones = self.const_u32(u32::MAX);
            let sat_lo = self.emit(
                Some(IrType::U32),
                Inst::Select {
                    cond: ge_max,
                    if_true: all_ones,
                    if_false: lo_u,
                    ty: IrType::U32,
                },
            );
            let sat_hi = self.emit(
                Some(IrType::U32),
                Inst::Select {
                    cond: ge_max,
                    if_true: all_ones,
                    if_false: hi_u,
                    ty: IrType::U32,
                },
            );
            let final_lo = self.emit(
                Some(IrType::U32),
                Inst::Select {
                    cond: is_nan,
                    if_true: zero_u,
                    if_false: sat_lo,
                    ty: IrType::U32,
                },
            );
            let final_hi = self.emit(
                Some(IrType::U32),
                Inst::Select {
                    cond: is_nan,
                    if_true: zero_u,
                    if_false: sat_hi,
                    ty: IrType::U32,
                },
            );
            return (final_lo, final_hi);
        }

        // Signed 64-bit: split sign + magnitude in [0, 2^63).
        let is_neg = self.emit(
            Some(IrType::U1),
            Inst::CmpF32 {
                op: CmpOp::Lt,
                ordered: true,
                lhs: rounded,
                rhs: zero_f,
            },
        );
        let mag_f = self.emit(Some(IrType::F32), Inst::FAbs(rounded));
        let max_safe = self.const_f32(0x5EFF_FFFF); // largest f32 < 2^63
        let bound_63 = self.const_f32(0x5F00_0000); // 2^63
        let clamped = self.emit(Some(IrType::F32), Inst::FMin(mag_f, max_safe));

        let scaled = self.emit(Some(IrType::F32), Inst::FMul(clamped, scale_down));
        let hi_f = self.emit(Some(IrType::F32), Inst::FFloor(scaled));
        let mag_hi = self.emit(Some(IrType::U32), Inst::ConvertFToU(hi_f));
        let hi_back = self.emit(Some(IrType::F32), Inst::FMul(hi_f, scale_up));
        let neg_hi_back = self.emit(Some(IrType::F32), Inst::FNeg(hi_back));
        let rem_f = self.emit(Some(IrType::F32), Inst::FAdd(clamped, neg_hi_back));
        let rem_pos = self.emit(Some(IrType::F32), Inst::FMax(rem_f, zero_f));
        let mag_lo = self.emit(Some(IrType::U32), Inst::ConvertFToU(rem_pos));

        // Two's complement 64-bit negate: (-mag_lo, -mag_hi - (mag_lo != 0 ? 1 : 0))
        let neg_lo = self.emit(Some(IrType::U32), Inst::ISub(zero_u, mag_lo));
        let lo_nz = self.emit(
            Some(IrType::U1),
            Inst::CmpU32 {
                op: CmpOp::Ne,
                signed: false,
                lhs: mag_lo,
                rhs: zero_u,
            },
        );
        let one_u = self.const_u32(1);
        let borrow = self.emit(
            Some(IrType::U32),
            Inst::Select {
                cond: lo_nz,
                if_true: one_u,
                if_false: zero_u,
                ty: IrType::U32,
            },
        );
        let raw_neg_hi = self.emit(Some(IrType::U32), Inst::ISub(zero_u, mag_hi));
        let neg_hi = self.emit(Some(IrType::U32), Inst::ISub(raw_neg_hi, borrow));

        let signed_lo = self.emit(
            Some(IrType::U32),
            Inst::Select {
                cond: is_neg,
                if_true: neg_lo,
                if_false: mag_lo,
                ty: IrType::U32,
            },
        );
        let signed_hi = self.emit(
            Some(IrType::U32),
            Inst::Select {
                cond: is_neg,
                if_true: neg_hi,
                if_false: mag_hi,
                ty: IrType::U32,
            },
        );

        let ge_bound = self.emit(
            Some(IrType::U1),
            Inst::CmpF32 {
                op: CmpOp::Ge,
                ordered: true,
                lhs: mag_f,
                rhs: bound_63,
            },
        );
        let pos_sat_lo = self.const_u32(u32::MAX);
        let pos_sat_hi = self.const_u32(0x7FFF_FFFF);
        let neg_sat_hi = self.const_u32(0x8000_0000);
        let sat_bound_lo = self.emit(
            Some(IrType::U32),
            Inst::Select {
                cond: is_neg,
                if_true: zero_u,
                if_false: pos_sat_lo,
                ty: IrType::U32,
            },
        );
        let sat_bound_hi = self.emit(
            Some(IrType::U32),
            Inst::Select {
                cond: is_neg,
                if_true: neg_sat_hi,
                if_false: pos_sat_hi,
                ty: IrType::U32,
            },
        );
        let sat_lo = self.emit(
            Some(IrType::U32),
            Inst::Select {
                cond: ge_bound,
                if_true: sat_bound_lo,
                if_false: signed_lo,
                ty: IrType::U32,
            },
        );
        let sat_hi = self.emit(
            Some(IrType::U32),
            Inst::Select {
                cond: ge_bound,
                if_true: sat_bound_hi,
                if_false: signed_hi,
                ty: IrType::U32,
            },
        );
        let final_lo = self.emit(
            Some(IrType::U32),
            Inst::Select {
                cond: is_nan,
                if_true: zero_u,
                if_false: sat_lo,
                ty: IrType::U32,
            },
        );
        let final_hi = self.emit(
            Some(IrType::U32),
            Inst::Select {
                cond: is_nan,
                if_true: zero_u,
                if_false: sat_hi,
                ty: IrType::U32,
            },
        );
        (final_lo, final_hi)
    }

    pub(super) fn lower_f2i(
        &mut self,
        insn: &AmpereInsn,
        uniform: bool,
        guard: Option<ValueId>,
    ) -> Result<(), ShaderError> {
        let zero_reg = if uniform { UREG_URZ } else { REG_RZ };
        let dst = u8::try_from(insn.bits(16, if uniform { 6 } else { 8 })).unwrap_or(zero_reg);
        let src = extract_source(insn, 1, uniform, true)?;
        let dst_signed = insn.bits(72, 1) != 0;
        let dst_size = insn.bits(75, 2);
        let rounding = insn.bits(78, 2);
        let src_size = insn.bits(84, 2);
        if !matches!(src_size, 1..=3) {
            return Err(ShaderError::UnsupportedFeature {
                offset: insn.offset,
                detail: "Ampere F2I unsupported source width",
            });
        }
        if dst_size == 3 && dst != zero_reg && (!dst.is_multiple_of(2) || dst.saturating_add(1) >= zero_reg) {
            return Err(ShaderError::UnsupportedFeature {
                offset: insn.offset,
                detail: "Ampere F2I 64-bit destination must be an aligned register pair",
            });
        }

        let orig_f = match src_size {
            1 => {
                let raw = self.eval_operand_u32(src, insn.offset)?;
                let high = insn.bits(60, 1) != 0;
                let mut f = self.emit(
                    Some(IrType::F32),
                    Inst::UnpackHalf2x16 { packed: raw, high },
                );
                if src.abs {
                    f = self.emit(Some(IrType::F32), Inst::FAbs(f));
                }
                if src.negate {
                    f = self.emit(Some(IrType::F32), Inst::FNeg(f));
                }
                f
            }
            2 => self.eval_operand_f32(src, true, insn.offset)?,
            _ => self.eval_operand_f64_as_f32(src, insn.offset)?,
        };

        let is_nan = self.is_nan_f32(orig_f);
        let zero_f = self.const_f32(0.0f32.to_bits());
        let non_nan = self.emit(
            Some(IrType::F32),
            Inst::Select {
                cond: is_nan,
                if_true: zero_f,
                if_false: orig_f,
                ty: IrType::F32,
            },
        );
        let val_f = self.round_f32(non_nan, rounding);

        if dst_size == 3 {
            let (lo, hi) = self.convert_rounded_f32_to_i64(val_f, is_nan, dst_signed);
            if dst != zero_reg {
                self.write_dst(dst, lo, uniform, guard);
                self.write_dst(dst.saturating_add(1), hi, uniform, guard);
            }
            return Ok(());
        }

        // 8-, 16-, or 32-bit integer destination with full upper-bound saturation and NaN -> 0.
        let res = if dst_size < 2 {
            let (min_f, max_f) = match (dst_size, dst_signed) {
                (0, true) => (-128.0f32, 127.0f32),
                (0, false) => (0.0f32, 255.0f32),
                (_, true) => (-32_768.0f32, 32_767.0f32),
                (_, false) => (0.0f32, 65_535.0f32),
            };
            let min_v = self.const_f32(min_f.to_bits());
            let max_v = self.const_f32(max_f.to_bits());
            let clamped_lo = self.emit(Some(IrType::F32), Inst::FMax(val_f, min_v));
            let clamped = self.emit(Some(IrType::F32), Inst::FMin(clamped_lo, max_v));
            if dst_signed {
                self.emit(Some(IrType::U32), Inst::ConvertFToS(clamped))
            } else {
                self.emit(Some(IrType::U32), Inst::ConvertFToU(clamped))
            }
        } else if dst_signed {
            let min_v = self.const_f32(0xCF00_0000); // -2^31
            let max_safe = self.const_f32(0x4EFF_FFFF); // largest f32 < 2^31
            let clamped_lo = self.emit(Some(IrType::F32), Inst::FMax(val_f, min_v));
            let clamped = self.emit(Some(IrType::F32), Inst::FMin(clamped_lo, max_safe));
            let conv = self.emit(Some(IrType::U32), Inst::ConvertFToS(clamped));
            let hi_bound = self.const_f32(0x4F00_0000); // 2^31
            let ge_hi = self.emit(
                Some(IrType::U1),
                Inst::CmpF32 {
                    op: CmpOp::Ge,
                    ordered: true,
                    lhs: val_f,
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
            let max_safe = self.const_f32(0x4F7F_FFFF); // largest f32 < 2^32
            let clamped_lo = self.emit(Some(IrType::F32), Inst::FMax(val_f, zero_f));
            let clamped = self.emit(Some(IrType::F32), Inst::FMin(clamped_lo, max_safe));
            let conv = self.emit(Some(IrType::U32), Inst::ConvertFToU(clamped));
            let hi_bound = self.const_f32(0x4F80_0000); // 2^32
            let ge_hi = self.emit(
                Some(IrType::U1),
                Inst::CmpF32 {
                    op: CmpOp::Ge,
                    ordered: true,
                    lhs: val_f,
                    rhs: hi_bound,
                },
            );
            let sat_max = self.const_u32(u32::MAX);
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
        let zero_u = self.const_u32(0);
        let final_res = self.emit(
            Some(IrType::U32),
            Inst::Select {
                cond: is_nan,
                if_true: zero_u,
                if_false: res,
                ty: IrType::U32,
            },
        );
        self.write_dst(dst, final_res, uniform, guard);
        Ok(())
    }

    pub(super) fn lower_i2f(
        &mut self,
        insn: &AmpereInsn,
        uniform: bool,
        guard: Option<ValueId>,
    ) -> Result<(), ShaderError> {
        let dst = u8::try_from(insn.bits(16, if uniform { 6 } else { 8 })).unwrap_or(255);
        let src = extract_source(insn, 1, uniform, false)?;
        let signed = insn.bits(74, 1) != 0;
        let dst_size = insn.bits(75, 2);
        let src_size = insn.bits(84, 2);
        if !matches!(dst_size, 1 | 2) || src_size > 2 {
            return Err(ShaderError::UnsupportedFeature {
                offset: insn.offset,
                detail: "Ampere I2F unsupported source/destination width",
            });
        }
        let select = insn.bits(60, 2);
        let mut val = self.eval_operand_u32(src, insn.offset)?;
        if src_size < 2 {
            let width = 8u32 << src_size;
            let off_v = self.const_u32(select.saturating_mul(width));
            let cnt_v = self.const_u32(width);
            val = self.emit(
                Some(IrType::U32),
                Inst::BitFieldExtract {
                    base: val,
                    offset: off_v,
                    count: cnt_v,
                    signed,
                },
            );
        }
        let flt = if signed {
            self.emit(Some(IrType::F32), Inst::ConvertSToF(val))
        } else {
            self.emit(Some(IrType::F32), Inst::ConvertUToF(val))
        };
        let out_u32 = if dst_size == 1 {
            let zero = self.const_f32(0.0f32.to_bits());
            self.emit(Some(IrType::U32), Inst::PackHalf2x16(flt, zero))
        } else {
            self.emit(Some(IrType::U32), Inst::BitcastF32ToU32(flt))
        };
        self.write_dst(dst, out_u32, uniform, guard);
        Ok(())
    }

    pub(super) fn lower_frnd(
        &mut self,
        insn: &AmpereInsn,
        uniform: bool,
        guard: Option<ValueId>,
    ) -> Result<(), ShaderError> {
        let dst = u8::try_from(insn.bits(16, if uniform { 6 } else { 8 })).unwrap_or(255);
        let src = extract_source(insn, 1, uniform, true)?;
        let rounding = insn.bits(78, 2);
        let saturate = insn.bits(77, 1) != 0;
        let inp = self.eval_operand_f32(src, true, insn.offset)?;
        let mut res = self.round_f32(inp, rounding);
        if saturate {
            res = self.saturate_f32(res);
        }
        let bits = self.emit(Some(IrType::U32), Inst::BitcastF32ToU32(res));
        self.write_dst(dst, bits, uniform, guard);
        Ok(())
    }

    pub(super) fn lower_f2f(
        &mut self,
        insn: &AmpereInsn,
        uniform: bool,
        guard: Option<ValueId>,
    ) -> Result<(), ShaderError> {
        let dst = u8::try_from(insn.bits(16, if uniform { 6 } else { 8 })).unwrap_or(255);
        let src = extract_source(insn, 1, uniform, true)?;
        let dst_size = insn.bits(75, 2);
        let saturate = insn.bits(77, 1) != 0;
        let src_size = insn.bits(84, 2);
        let mut flt = match src_size {
            1 => {
                let raw = self.eval_operand_u32(src, insn.offset)?;
                let high = insn.bits(60, 1) != 0;
                let mut f = self.emit(
                    Some(IrType::F32),
                    Inst::UnpackHalf2x16 { packed: raw, high },
                );
                if src.abs {
                    f = self.emit(Some(IrType::F32), Inst::FAbs(f));
                }
                if src.negate {
                    f = self.emit(Some(IrType::F32), Inst::FNeg(f));
                }
                f
            }
            2 => self.eval_operand_f32(src, true, insn.offset)?,
            _ => {
                return Err(ShaderError::UnsupportedFeature {
                    offset: insn.offset,
                    detail: "Ampere F2F unsupported source precision",
                });
            }
        };
        if saturate {
            flt = self.saturate_f32(flt);
        }
        let bits = match dst_size {
            1 => {
                let zero = self.const_f32(0.0f32.to_bits());
                self.emit(Some(IrType::U32), Inst::PackHalf2x16(flt, zero))
            }
            2 => self.emit(Some(IrType::U32), Inst::BitcastF32ToU32(flt)),
            _ => {
                return Err(ShaderError::UnsupportedFeature {
                    offset: insn.offset,
                    detail: "Ampere F2F unsupported destination precision",
                });
            }
        };
        self.write_dst(dst, bits, uniform, guard);
        Ok(())
    }

    pub(super) fn lower_f2fp(
        &mut self,
        insn: &AmpereInsn,
        uniform: bool,
        guard: Option<ValueId>,
    ) -> Result<(), ShaderError> {
        let dst = u8::try_from(insn.bits(16, if uniform { 6 } else { 8 })).unwrap_or(255);
        let a = extract_source(insn, 0, uniform, false)?;
        let b = extract_source(insn, 1, uniform, false)?;
        let merge = insn.bits(78, 1) != 0;
        let lo_f = self.eval_operand_f32(b, false, insn.offset)?;
        if merge {
            let c = extract_source(insn, 2, uniform, false)?;
            let hi_raw = self.eval_operand_u32(c, insn.offset)?;
            let zero = self.const_f32(0.0f32.to_bits());
            let lo_packed = self.emit(Some(IrType::U32), Inst::PackHalf2x16(lo_f, zero));
            let c16 = self.const_u32(16);
            let hi_sh = self.emit(Some(IrType::U32), Inst::Shl(hi_raw, c16));
            let res = self.emit(Some(IrType::U32), Inst::BitOr(hi_sh, lo_packed));
            self.write_dst(dst, res, uniform, guard);
        } else {
            let hi_f = self.eval_operand_f32(a, false, insn.offset)?;
            let packed = self.emit(Some(IrType::U32), Inst::PackHalf2x16(lo_f, hi_f));
            self.write_dst(dst, packed, uniform, guard);
        }
        Ok(())
    }

    pub(super) fn lower_i2i(
        &mut self,
        insn: &AmpereInsn,
        guard: Option<ValueId>,
    ) -> Result<(), ShaderError> {
        let dst = u8::try_from(insn.bits(16, 8)).unwrap_or(255);
        let src = extract_source(insn, 1, false, false)?;
        let dst_signed = insn.bits(72, 1) != 0;
        let src_signed = insn.bits(74, 1) != 0;
        let dst_size = insn.bits(75, 2);
        let saturate = insn.bits(77, 1) != 0;
        let src_size = insn.bits(84, 2);
        let select = insn.bits(60, 2);

        let mut val = self.eval_operand_u32(src, insn.offset)?;
        if src_size < 2 {
            let width = 8u32 << src_size;
            let off_v = self.const_u32(select.saturating_mul(width));
            let cnt_v = self.const_u32(width);
            val = self.emit(
                Some(IrType::U32),
                Inst::BitFieldExtract {
                    base: val,
                    offset: off_v,
                    count: cnt_v,
                    signed: src_signed,
                },
            );
        }

        let res = if dst_size < 2 {
            let dst_bits = 8u32 << dst_size;
            if saturate {
                let (min_u, max_u) = match (dst_size, dst_signed) {
                    (0, true) => ((-128i32).cast_unsigned(), 127u32),
                    (0, false) => (0u32, 255u32),
                    (_, true) => ((-32_768i32).cast_unsigned(), 32_767u32),
                    (_, false) => (0u32, 65_535u32),
                };
                let mn = self.const_u32(min_u);
                let mx = self.const_u32(max_u);
                let lo = if src_signed {
                    self.emit(Some(IrType::U32), Inst::SMax(val, mn))
                } else {
                    self.emit(Some(IrType::U32), Inst::UMax(val, mn))
                };
                if src_signed {
                    self.emit(Some(IrType::U32), Inst::SMin(lo, mx))
                } else {
                    self.emit(Some(IrType::U32), Inst::UMin(lo, mx))
                }
            } else {
                let zero = self.const_u32(0);
                let cnt = self.const_u32(dst_bits);
                self.emit(
                    Some(IrType::U32),
                    Inst::BitFieldExtract {
                        base: val,
                        offset: zero,
                        count: cnt,
                        signed: dst_signed,
                    },
                )
            }
        } else {
            val
        };
        self.write_u32(dst, res, guard);
        Ok(())
    }
}
