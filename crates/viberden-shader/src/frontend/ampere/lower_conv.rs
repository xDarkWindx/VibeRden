//! Ampere `SM_86`/`SM_87` numeric conversion lowering (`I2F`/`I2FP`, `F2I`, `F2F`, `F2FP`, `I2I`, `FRND`).
//!
//! Bitfields verified against `Vibeden/src/shader_recompiler/frontend/ampere/ops_convert.cpp`.

use crate::contract::ShaderError;
use crate::frontend::ampere::decode::{AmpereInsn, extract_source};
use crate::frontend::ampere::lower::AmpereLowerCtx;
use crate::ir::{Inst, IrType, ValueId};

impl AmpereLowerCtx<'_> {
    fn round_f32(&mut self, val: ValueId, rounding: u32) -> ValueId {
        match rounding & 3 {
            0 => self.emit(Some(IrType::F32), Inst::FRoundEven(val)),
            1 => self.emit(Some(IrType::F32), Inst::FFloor(val)),
            2 => self.emit(Some(IrType::F32), Inst::FCeil(val)),
            _ => self.emit(Some(IrType::F32), Inst::FTrunc(val)),
        }
    }

    pub(super) fn lower_f2i(
        &mut self,
        insn: &AmpereInsn,
        uniform: bool,
        guard: Option<ValueId>,
    ) -> Result<(), ShaderError> {
        let dst = u8::try_from(insn.bits(16, if uniform { 6 } else { 8 })).unwrap_or(255);
        let src = extract_source(insn, 1, uniform, true)?;
        let dst_signed = insn.bits(72, 1) != 0;
        let dst_size = insn.bits(75, 2);
        let rounding = insn.bits(78, 2);
        let src_size = insn.bits(84, 2);
        if dst_size > 2 || !matches!(src_size, 1 | 2) {
            return Err(ShaderError::UnsupportedFeature {
                offset: insn.offset,
                detail: "Ampere F2I unsupported source/destination width",
            });
        }
        let mut val_f = if src_size == 1 {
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
        } else {
            self.eval_operand_f32(src, true, insn.offset)?
        };

        let orig_f = val_f;
        val_f = self.round_f32(val_f, rounding);

        // Clamp to destination integer range (8, 16, or 32 bits).
        let (min_f, max_f) = match (dst_size, dst_signed) {
            (0, true) => (-128.0f32, 127.0f32),
            (0, false) => (0.0f32, 255.0f32),
            (1, true) => (-32_768.0f32, 32_767.0f32),
            (1, false) => (0.0f32, 65_535.0f32),
            (_, true) => (-2_147_483_648.0f32, 2_147_483_520.0f32),
            (_, false) => (0.0f32, 4_294_967_040.0f32),
        };
        let min_v = self.const_f32(min_f.to_bits());
        let max_v = self.const_f32(max_f.to_bits());
        let clamped_lo = self.emit(Some(IrType::F32), Inst::FMax(val_f, min_v));
        let clamped = self.emit(Some(IrType::F32), Inst::FMin(clamped_lo, max_v));

        let mut res = if dst_signed {
            self.emit(Some(IrType::U32), Inst::ConvertFToS(clamped))
        } else {
            self.emit(Some(IrType::U32), Inst::ConvertFToU(clamped))
        };
        if dst_signed {
            let is_nan = self.emit_fp_compare(orig_f, orig_f, 8);
            let zero = self.const_u32(0);
            res = self.emit(
                Some(IrType::U32),
                Inst::Select {
                    cond: is_nan,
                    if_true: zero,
                    if_false: res,
                    ty: IrType::U32,
                },
            );
        }
        self.write_dst(dst, res, uniform, guard);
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
