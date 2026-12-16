//! Maxwell `SM_53` extended FP32 lowering (`FSET`, `FCMP`, `FADD32I`, `FMUL32I`, `FFMA32I`, `RRO`).
//!
//! Bitfields verified against `Vibeden/src/shader_recompiler/frontend/maxwell/translate/impl/`.

use crate::contract::ShaderError;
use crate::frontend::maxwell::decode::MaxwellOpcode;
use crate::frontend::maxwell::lower::{FpMods, LowerCtx, PRED_PT, REG_RZ, SrcForm, reg_field};
use crate::ir::{CmpOp, Inst, IrType, ValueId};

impl LowerCtx<'_> {
    pub(super) fn lower_fp_ext_op(
        &mut self,
        opcode: MaxwellOpcode,
        raw: u64,
        guard: Option<ValueId>,
        off: u32,
    ) -> Result<(), ShaderError> {
        match opcode {
            MaxwellOpcode::FsetReg => {
                let src_b = self.read_f32(reg_field(raw, 20));
                self.lower_fset(raw, src_b, guard, off)?;
            }
            MaxwellOpcode::FsetCbuf => {
                let src_b = self.read_cbuf_f32(raw, off)?;
                self.lower_fset(raw, src_b, guard, off)?;
            }
            MaxwellOpcode::FsetImm => {
                let src_b = self.read_imm20_f32(raw);
                self.lower_fset(raw, src_b, guard, off)?;
            }
            MaxwellOpcode::FcmpReg => {
                let src_a = self.read_u32(reg_field(raw, 20));
                let operand = self.read_f32(reg_field(raw, 39));
                self.lower_fcmp(raw, src_a, operand, guard, off)?;
            }
            MaxwellOpcode::FcmpRc => {
                let src_a = self.read_u32(reg_field(raw, 39));
                let operand = self.read_cbuf_f32(raw, off)?;
                self.lower_fcmp(raw, src_a, operand, guard, off)?;
            }
            MaxwellOpcode::FcmpCr => {
                let src_a = self.read_cbuf_u32(raw, off)?;
                let operand = self.read_f32(reg_field(raw, 39));
                self.lower_fcmp(raw, src_a, operand, guard, off)?;
            }
            MaxwellOpcode::FcmpImm => {
                let imm_f = self.read_imm20_f32(raw);
                let src_a = self.emit(Some(IrType::U32), Inst::BitcastF32ToU32(imm_f));
                let operand = self.read_f32(reg_field(raw, 39));
                self.lower_fcmp(raw, src_a, operand, guard, off)?;
            }
            MaxwellOpcode::Fadd32i => self.lower_fadd32i(raw, guard, off)?,
            MaxwellOpcode::Fmul32i => self.lower_fmul32i(raw, guard, off)?,
            MaxwellOpcode::Ffma32i => self.lower_ffma32i(raw, guard, off)?,
            MaxwellOpcode::RroReg => {
                let src = self.read_f32(reg_field(raw, 20));
                self.lower_rro(raw, src, guard);
            }
            MaxwellOpcode::RroCbuf => {
                let src = self.read_cbuf_f32(raw, off)?;
                self.lower_rro(raw, src, guard);
            }
            _ => {}
        }
        Ok(())
    }

    fn lower_fset(
        &mut self,
        raw: u64,
        src_b: ValueId,
        guard: Option<ValueId>,
        offset: u32,
    ) -> Result<(), ShaderError> {
        if ((raw >> 47) & 1) != 0 {
            return Err(ShaderError::UnsupportedFeature {
                offset,
                detail: "FSET CC not supported",
            });
        }
        let dest = reg_field(raw, 0);
        let src_a = self.read_f32(reg_field(raw, 8));
        let mut op_a = self.apply_fp_mods(src_a, FpMods::from_bits(raw, 54, 43));
        let mut op_b = self.apply_fp_mods(src_b, FpMods::from_bits(raw, 44, 53));
        if ((raw >> 55) & 1) != 0 {
            op_a = self.flush_subnormal_f32(op_a);
            op_b = self.flush_subnormal_f32(op_b);
        }
        let cmp = self.eval_fp_cmp(op_a, op_b, (raw >> 48) & 0x0F, offset)?;
        let pred = self.read_pred_field(raw, 39, 42);
        let bop = (raw >> 45) & 3;
        let cond = self.combine_pred(cmp, pred, bop, offset)?;
        let pass_bits = if ((raw >> 52) & 1) != 0 {
            0x3F80_0000u32
        } else {
            u32::MAX
        };
        let pass_val = self.const_u32(pass_bits);
        let zero = self.const_u32(0);
        let res = self.emit(
            Some(IrType::U32),
            Inst::Select {
                cond,
                if_true: pass_val,
                if_false: zero,
                ty: IrType::U32,
            },
        );
        self.write_u32(dest, res, guard);
        Ok(())
    }

    fn lower_fcmp(
        &mut self,
        raw: u64,
        src_a: ValueId,
        mut operand: ValueId,
        guard: Option<ValueId>,
        offset: u32,
    ) -> Result<(), ShaderError> {
        let dest = reg_field(raw, 0);
        let src_true = self.read_u32(reg_field(raw, 8));
        if ((raw >> 47) & 1) != 0 {
            operand = self.flush_subnormal_f32(operand);
        }
        let zero = self.const_f32(0.0f32);
        let cmp = self.eval_fp_cmp(operand, zero, (raw >> 48) & 0x0F, offset)?;
        let res = self.emit(
            Some(IrType::U32),
            Inst::Select {
                cond: cmp,
                if_true: src_true,
                if_false: src_a,
                ty: IrType::U32,
            },
        );
        self.write_u32(dest, res, guard);
        Ok(())
    }

    fn lower_fadd32i(
        &mut self,
        raw: u64,
        guard: Option<ValueId>,
        offset: u32,
    ) -> Result<(), ShaderError> {
        if ((raw >> 52) & 1) != 0 {
            return Err(ShaderError::UnsupportedFeature {
                offset,
                detail: "FADD32I CC not supported",
            });
        }
        let dest = reg_field(raw, 0);
        let src_a = self.read_f32(reg_field(raw, 8));
        let src_b = self.read_src_f32(SrcForm::Imm32, raw, offset)?;
        let op_a = self.apply_fp_mods(src_a, FpMods::from_bits(raw, 54, 56));
        let op_b = self.apply_fp_mods(src_b, FpMods::from_bits(raw, 57, 53));
        let ftz = ((raw >> 55) & 1) != 0;
        self.lower_fadd_core(dest, (op_a, op_b), ftz, false, guard);
        Ok(())
    }

    fn lower_fmul32i(
        &mut self,
        raw: u64,
        guard: Option<ValueId>,
        offset: u32,
    ) -> Result<(), ShaderError> {
        if ((raw >> 52) & 1) != 0 {
            return Err(ShaderError::UnsupportedFeature {
                offset,
                detail: "FMUL32I CC not supported",
            });
        }
        let dest = reg_field(raw, 0);
        let op_a = self.read_f32(reg_field(raw, 8));
        let op_b = self.read_src_f32(SrcForm::Imm32, raw, offset)?;
        let fmz = (raw >> 53) & 3;
        let sat = ((raw >> 55) & 1) != 0;
        self.lower_fmul_core(dest, (op_a, op_b), (fmz, 0, sat), guard, offset)
    }

    fn lower_ffma32i(
        &mut self,
        raw: u64,
        guard: Option<ValueId>,
        offset: u32,
    ) -> Result<(), ShaderError> {
        if ((raw >> 52) & 1) != 0 {
            return Err(ShaderError::UnsupportedFeature {
                offset,
                detail: "FFMA32I CC not supported",
            });
        }
        let dest = reg_field(raw, 0);
        let src_a = self.read_f32(reg_field(raw, 8));
        let src_b = self.read_src_f32(SrcForm::Imm32, raw, offset)?;
        let src_c = self.read_f32(dest);
        let op_a = self.apply_fp_mods(src_a, FpMods::neg_only(raw, 56));
        let op_c = self.apply_fp_mods(src_c, FpMods::neg_only(raw, 57));
        let fmz = (raw >> 53) & 3;
        let sat = ((raw >> 55) & 1) != 0;
        self.lower_ffma_core(dest, (op_a, src_b, op_c), fmz, sat, guard, offset)
    }

    fn lower_rro(&mut self, raw: u64, src: ValueId, guard: Option<ValueId>) {
        let dest = reg_field(raw, 0);
        let res = self.apply_fp_mods(src, FpMods::from_bits(raw, 49, 45));
        self.write_f32(dest, res, guard);
    }

    fn packed_f64_to_f32(&mut self, lo: ValueId, hi: ValueId) -> ValueId {
        let c0 = self.const_u32(0);
        let c1 = self.const_u32(1);
        let c3 = self.const_u32(3);
        let c11 = self.const_u32(11);
        let c20 = self.const_u32(20);
        let c23 = self.const_u32(23);
        let c29 = self.const_u32(29);
        let c31 = self.const_u32(31);
        let c896 = self.const_u32(896);
        let c1151 = self.const_u32(1151);
        let exp_mask_f64 = self.const_u32(0x7FF);
        let exp_mask_f32 = self.const_u32(0xFF);
        let sign = self.emit(
            Some(IrType::U32),
            Inst::BitFieldExtract {
                base: hi,
                offset: c31,
                count: c1,
                signed: false,
            },
        );
        let exp = self.emit(
            Some(IrType::U32),
            Inst::BitFieldExtract {
                base: hi,
                offset: c20,
                count: c11,
                signed: false,
            },
        );
        let mant_hi = self.emit(
            Some(IrType::U32),
            Inst::BitFieldExtract {
                base: hi,
                offset: c0,
                count: c20,
                signed: false,
            },
        );
        let mant_lo = self.emit(
            Some(IrType::U32),
            Inst::BitFieldExtract {
                base: lo,
                offset: c29,
                count: c3,
                signed: false,
            },
        );
        let mant_hi_shifted = self.emit(Some(IrType::U32), Inst::Shl(mant_hi, c3));
        let raw_mant = self.emit(Some(IrType::U32), Inst::BitOr(mant_hi_shifted, mant_lo));
        let is_underflow = self.emit(
            Some(IrType::U1),
            Inst::CmpU32 {
                op: CmpOp::Le,
                signed: false,
                lhs: exp,
                rhs: c896,
            },
        );
        let exp_sub = self.emit(Some(IrType::U32), Inst::ISub(exp, c896));
        let exp_no_under = self.emit(
            Some(IrType::U32),
            Inst::Select {
                cond: is_underflow,
                if_true: c0,
                if_false: exp_sub,
                ty: IrType::U32,
            },
        );
        let is_overflow = self.emit(
            Some(IrType::U1),
            Inst::CmpU32 {
                op: CmpOp::Ge,
                signed: false,
                lhs: exp,
                rhs: c1151,
            },
        );
        let is_inf_nan = self.emit(
            Some(IrType::U1),
            Inst::CmpU32 {
                op: CmpOp::Eq,
                signed: false,
                lhs: exp,
                rhs: exp_mask_f64,
            },
        );
        let exp_f32 = self.emit(
            Some(IrType::U32),
            Inst::Select {
                cond: is_overflow,
                if_true: exp_mask_f32,
                if_false: exp_no_under,
                ty: IrType::U32,
            },
        );
        // Zero mantissa on underflow or finite overflow (preserve mantissa only for 0x7FF NaN).
        let not_inf_nan = self.emit(Some(IrType::U1), Inst::LogicalNot(is_inf_nan));
        let fin_overflow = self.emit(Some(IrType::U1), Inst::LogicalAnd(is_overflow, not_inf_nan));
        let zero_mant = self.emit(
            Some(IrType::U1),
            Inst::LogicalOr(is_underflow, fin_overflow),
        );
        let mant = self.emit(
            Some(IrType::U32),
            Inst::Select {
                cond: zero_mant,
                if_true: c0,
                if_false: raw_mant,
                ty: IrType::U32,
            },
        );
        let sign_s = self.emit(Some(IrType::U32), Inst::Shl(sign, c31));
        let exp_s = self.emit(Some(IrType::U32), Inst::Shl(exp_f32, c23));
        let body = self.emit(Some(IrType::U32), Inst::BitOr(exp_s, mant));
        let packed = self.emit(Some(IrType::U32), Inst::BitOr(sign_s, body));
        self.emit(Some(IrType::F32), Inst::BitcastU32ToF32(packed))
    }

    fn f32_to_packed_f64(&mut self, val: ValueId) -> (ValueId, ValueId) {
        let bits = self.emit(Some(IrType::U32), Inst::BitcastF32ToU32(val));
        let c0 = self.const_u32(0);
        let c1 = self.const_u32(1);
        let c3 = self.const_u32(3);
        let c8 = self.const_u32(8);
        let c20 = self.const_u32(20);
        let c23 = self.const_u32(23);
        let c29 = self.const_u32(29);
        let c31 = self.const_u32(31);
        let c896 = self.const_u32(896);
        let exp_mask_f32 = self.const_u32(0xFF);
        let exp_mask_f64 = self.const_u32(0x7FF);
        let sign = self.emit(
            Some(IrType::U32),
            Inst::BitFieldExtract {
                base: bits,
                offset: c31,
                count: c1,
                signed: false,
            },
        );
        let exp = self.emit(
            Some(IrType::U32),
            Inst::BitFieldExtract {
                base: bits,
                offset: c23,
                count: c8,
                signed: false,
            },
        );
        let mant = self.emit(
            Some(IrType::U32),
            Inst::BitFieldExtract {
                base: bits,
                offset: c0,
                count: c23,
                signed: false,
            },
        );
        let mant_hi = self.emit(
            Some(IrType::U32),
            Inst::BitFieldExtract {
                base: mant,
                offset: c3,
                count: c20,
                signed: false,
            },
        );
        let mant_lo = self.emit(
            Some(IrType::U32),
            Inst::BitFieldExtract {
                base: mant,
                offset: c0,
                count: c3,
                signed: false,
            },
        );
        let is_zero_exp = self.emit(
            Some(IrType::U1),
            Inst::CmpU32 {
                op: CmpOp::Eq,
                signed: false,
                lhs: exp,
                rhs: c0,
            },
        );
        let exp_add = self.emit(Some(IrType::U32), Inst::IAdd(exp, c896));
        let exp_subnorm = self.emit(
            Some(IrType::U32),
            Inst::Select {
                cond: is_zero_exp,
                if_true: c0,
                if_false: exp_add,
                ty: IrType::U32,
            },
        );
        let is_inf_nan = self.emit(
            Some(IrType::U1),
            Inst::CmpU32 {
                op: CmpOp::Eq,
                signed: false,
                lhs: exp,
                rhs: exp_mask_f32,
            },
        );
        let exp_f64 = self.emit(
            Some(IrType::U32),
            Inst::Select {
                cond: is_inf_nan,
                if_true: exp_mask_f64,
                if_false: exp_subnorm,
                ty: IrType::U32,
            },
        );
        let lo = self.emit(Some(IrType::U32), Inst::Shl(mant_lo, c29));
        let sign_s = self.emit(Some(IrType::U32), Inst::Shl(sign, c31));
        let exp_s = self.emit(Some(IrType::U32), Inst::Shl(exp_f64, c20));
        let body = self.emit(Some(IrType::U32), Inst::BitOr(exp_s, mant_hi));
        let hi = self.emit(Some(IrType::U32), Inst::BitOr(sign_s, body));
        (lo, hi)
    }

    fn read_double_reg(&mut self, reg: u8, off: u32) -> Result<ValueId, ShaderError> {
        if usize::from(reg) == REG_RZ {
            return Ok(self.const_f32(0.0));
        }
        if !reg.is_multiple_of(2) || reg >= 254 {
            return Err(ShaderError::UnsupportedFeature {
                offset: off,
                detail: "unaligned FP64 register pair",
            });
        }
        let lo = self.read_u32(reg);
        let hi = self.read_u32(reg.saturating_add(1));
        Ok(self.packed_f64_to_f32(lo, hi))
    }

    fn write_double_reg(
        &mut self,
        dest: u8,
        val: ValueId,
        guard: Option<ValueId>,
        off: u32,
    ) -> Result<(), ShaderError> {
        if usize::from(dest) == REG_RZ {
            return Ok(());
        }
        if !dest.is_multiple_of(2) || dest >= 254 {
            return Err(ShaderError::UnsupportedFeature {
                offset: off,
                detail: "unaligned FP64 destination register pair",
            });
        }
        let (lo, hi) = self.f32_to_packed_f64(val);
        self.write_u32(dest, lo, guard);
        self.write_u32(dest.saturating_add(1), hi, guard);
        Ok(())
    }

    fn read_double_cbuf(&mut self, raw: u64, off: u32) -> Result<ValueId, ShaderError> {
        let binding = u32::try_from((raw >> 34) & 0x1F).unwrap_or(0);
        if binding >= 18 {
            return Err(ShaderError::UnsupportedFeature {
                offset: off,
                detail: "FP64 cbuf binding out of range",
            });
        }
        let word_off = u32::try_from((raw >> 20) & 0x3FFF).unwrap_or(0);
        let byte_off = word_off.saturating_mul(4);
        let (lo, hi) = if (word_off & 1) != 0 {
            // Parity with Vibeden GetDoubleCbuf: odd word offset loads hi from byte_off and lo = 0.
            let lo = self.const_u32(0);
            let hi = self.emit(
                Some(IrType::U32),
                Inst::LoadCbuf {
                    binding,
                    byte_offset: byte_off,
                },
            );
            (lo, hi)
        } else {
            let lo = self.emit(
                Some(IrType::U32),
                Inst::LoadCbuf {
                    binding,
                    byte_offset: byte_off,
                },
            );
            let hi = self.emit(
                Some(IrType::U32),
                Inst::LoadCbuf {
                    binding,
                    byte_offset: byte_off.saturating_add(4),
                },
            );
            (lo, hi)
        };
        Ok(self.packed_f64_to_f32(lo, hi))
    }

    #[expect(
        clippy::cast_possible_truncation,
        reason = "IEEE 754 f64->f32 narrowing"
    )]
    fn read_double_imm20(&mut self, raw: u64) -> ValueId {
        let sign = ((raw >> 56) & 1) << 63;
        let val = ((raw >> 20) & 0x7_FFFF) << 44;
        let f = f64::from_bits(sign | val) as f32;
        self.const_f32(f)
    }

    pub(super) fn lower_fp64_op(
        &mut self,
        opcode: MaxwellOpcode,
        raw: u64,
        guard: Option<ValueId>,
        off: u32,
    ) -> Result<(), ShaderError> {
        match opcode {
            MaxwellOpcode::DsetReg
            | MaxwellOpcode::DsetCbuf
            | MaxwellOpcode::DsetImm
            | MaxwellOpcode::DsetpReg
            | MaxwellOpcode::DsetpCbuf
            | MaxwellOpcode::DsetpImm => self.lower_fp64_cmp(opcode, raw, guard, off),
            _ => self.lower_fp64_arith(opcode, raw, guard, off),
        }
    }

    fn lower_fp64_arith(
        &mut self,
        opcode: MaxwellOpcode,
        raw: u64,
        guard: Option<ValueId>,
        off: u32,
    ) -> Result<(), ShaderError> {
        match opcode {
            MaxwellOpcode::DaddReg | MaxwellOpcode::DaddCbuf | MaxwellOpcode::DaddImm => {
                if ((raw >> 47) & 1) != 0 {
                    return Err(ShaderError::UnsupportedFeature {
                        offset: off,
                        detail: "DADD CC not supported",
                    });
                }
                let src_a = self.read_double_reg(reg_field(raw, 8), off)?;
                let src_b = match opcode {
                    MaxwellOpcode::DaddReg => self.read_double_reg(reg_field(raw, 20), off)?,
                    MaxwellOpcode::DaddCbuf => self.read_double_cbuf(raw, off)?,
                    _ => self.read_double_imm20(raw),
                };
                let op_a = self.apply_fp_mods(src_a, FpMods::from_bits(raw, 46, 48));
                let op_b = self.apply_fp_mods(src_b, FpMods::from_bits(raw, 49, 45));
                let res = self.emit(Some(IrType::F32), Inst::FAdd(op_a, op_b));
                self.write_double_reg(reg_field(raw, 0), res, guard, off)?;
            }
            MaxwellOpcode::DmulReg | MaxwellOpcode::DmulCbuf | MaxwellOpcode::DmulImm => {
                if ((raw >> 47) & 1) != 0 {
                    return Err(ShaderError::UnsupportedFeature {
                        offset: off,
                        detail: "DMUL CC not supported",
                    });
                }
                let src_a = self.read_double_reg(reg_field(raw, 8), off)?;
                let src_b = match opcode {
                    MaxwellOpcode::DmulReg => self.read_double_reg(reg_field(raw, 20), off)?,
                    MaxwellOpcode::DmulCbuf => self.read_double_cbuf(raw, off)?,
                    _ => self.read_double_imm20(raw),
                };
                let op_a = self.apply_fp_mods(src_a, FpMods::neg_only(raw, 48));
                let res = self.emit(Some(IrType::F32), Inst::FMul(op_a, src_b));
                self.write_double_reg(reg_field(raw, 0), res, guard, off)?;
            }
            MaxwellOpcode::DfmaReg
            | MaxwellOpcode::DfmaRc
            | MaxwellOpcode::DfmaCr
            | MaxwellOpcode::DfmaImm => {
                if ((raw >> 47) & 1) != 0 {
                    return Err(ShaderError::UnsupportedFeature {
                        offset: off,
                        detail: "DFMA CC not supported",
                    });
                }
                let src_a = self.read_double_reg(reg_field(raw, 8), off)?;
                let (src_b, src_c) = match opcode {
                    MaxwellOpcode::DfmaReg => (
                        self.read_double_reg(reg_field(raw, 20), off)?,
                        self.read_double_reg(reg_field(raw, 39), off)?,
                    ),
                    MaxwellOpcode::DfmaCr => (
                        self.read_double_cbuf(raw, off)?,
                        self.read_double_reg(reg_field(raw, 39), off)?,
                    ),
                    MaxwellOpcode::DfmaRc => (
                        self.read_double_reg(reg_field(raw, 39), off)?,
                        self.read_double_cbuf(raw, off)?,
                    ),
                    _ => (
                        self.read_double_imm20(raw),
                        self.read_double_reg(reg_field(raw, 39), off)?,
                    ),
                };
                let op_b = self.apply_fp_mods(src_b, FpMods::neg_only(raw, 48));
                let op_c = self.apply_fp_mods(src_c, FpMods::neg_only(raw, 49));
                let res = self.emit(Some(IrType::F32), Inst::FFma(src_a, op_b, op_c));
                self.write_double_reg(reg_field(raw, 0), res, guard, off)?;
            }
            MaxwellOpcode::DmnmxReg | MaxwellOpcode::DmnmxCbuf | MaxwellOpcode::DmnmxImm => {
                if ((raw >> 47) & 1) != 0 {
                    return Err(ShaderError::UnsupportedFeature {
                        offset: off,
                        detail: "DMNMX CC not supported",
                    });
                }
                let src_a = self.read_double_reg(reg_field(raw, 8), off)?;
                let src_b = match opcode {
                    MaxwellOpcode::DmnmxReg => self.read_double_reg(reg_field(raw, 20), off)?,
                    MaxwellOpcode::DmnmxCbuf => self.read_double_cbuf(raw, off)?,
                    _ => self.read_double_imm20(raw),
                };
                let op_a = self.apply_fp_mods(src_a, FpMods::from_bits(raw, 46, 48));
                let op_b = self.apply_fp_mods(src_b, FpMods::from_bits(raw, 49, 45));
                let pred_idx = u8::try_from((raw >> 39) & 7).unwrap_or(PRED_PT);
                let neg_pred = ((raw >> 42) & 1) != 0;
                let cond = self.read_pred(pred_idx, neg_pred);
                let min_v = self.emit(Some(IrType::F32), Inst::FMin(op_a, op_b));
                let max_v = self.emit(Some(IrType::F32), Inst::FMax(op_a, op_b));
                let res = self.emit(
                    Some(IrType::F32),
                    Inst::Select {
                        cond,
                        if_true: min_v,
                        if_false: max_v,
                        ty: IrType::F32,
                    },
                );
                self.write_double_reg(reg_field(raw, 0), res, guard, off)?;
            }
            _ => {}
        }
        Ok(())
    }

    fn lower_fp64_cmp(
        &mut self,
        opcode: MaxwellOpcode,
        raw: u64,
        guard: Option<ValueId>,
        off: u32,
    ) -> Result<(), ShaderError> {
        match opcode {
            MaxwellOpcode::DsetReg | MaxwellOpcode::DsetCbuf | MaxwellOpcode::DsetImm => {
                if ((raw >> 47) & 1) != 0 {
                    return Err(ShaderError::UnsupportedFeature {
                        offset: off,
                        detail: "DSET CC not supported",
                    });
                }
                let src_a = self.read_double_reg(reg_field(raw, 8), off)?;
                let src_b = match opcode {
                    MaxwellOpcode::DsetReg => self.read_double_reg(reg_field(raw, 20), off)?,
                    MaxwellOpcode::DsetCbuf => self.read_double_cbuf(raw, off)?,
                    _ => self.read_double_imm20(raw),
                };
                let op_a = self.apply_fp_mods(src_a, FpMods::from_bits(raw, 54, 43));
                let op_b = self.apply_fp_mods(src_b, FpMods::from_bits(raw, 44, 53));
                let cmp_val = self.eval_fp_cmp(op_a, op_b, (raw >> 48) & 0x0F, off)?;
                let pred_idx = u8::try_from((raw >> 39) & 7).unwrap_or(PRED_PT);
                let neg_pred = ((raw >> 42) & 1) != 0;
                let pred_b = self.read_pred(pred_idx, neg_pred);
                let cond = self.combine_pred(cmp_val, pred_b, (raw >> 45) & 3, off)?;
                let pass_bits = if ((raw >> 52) & 1) != 0 {
                    0x3F80_0000u32
                } else {
                    0xFFFF_FFFFu32
                };
                let pass = self.const_u32(pass_bits);
                let zero = self.const_u32(0);
                let res = self.emit(
                    Some(IrType::U32),
                    Inst::Select {
                        cond,
                        if_true: pass,
                        if_false: zero,
                        ty: IrType::U32,
                    },
                );
                self.write_u32(reg_field(raw, 0), res, guard);
            }
            MaxwellOpcode::DsetpReg | MaxwellOpcode::DsetpCbuf | MaxwellOpcode::DsetpImm => {
                let src_a = self.read_double_reg(reg_field(raw, 8), off)?;
                let src_b = match opcode {
                    MaxwellOpcode::DsetpReg => self.read_double_reg(reg_field(raw, 20), off)?,
                    MaxwellOpcode::DsetpCbuf => self.read_double_cbuf(raw, off)?,
                    _ => self.read_double_imm20(raw),
                };
                let op_a = self.apply_fp_mods(src_a, FpMods::from_bits(raw, 7, 43));
                let op_b = self.apply_fp_mods(src_b, FpMods::from_bits(raw, 44, 6));
                let cmp_val = self.eval_fp_cmp(op_a, op_b, (raw >> 48) & 0x0F, off)?;
                let not_cmp = self.emit(Some(IrType::U1), Inst::LogicalNot(cmp_val));
                let bop = (raw >> 45) & 3;
                let pred_idx = u8::try_from((raw >> 39) & 7).unwrap_or(PRED_PT);
                let neg_pred = ((raw >> 42) & 1) != 0;
                let pred_b = self.read_pred(pred_idx, neg_pred);
                let res_a = self.combine_pred(cmp_val, pred_b, bop, off)?;
                let res_b = self.combine_pred(not_cmp, pred_b, bop, off)?;
                let dest_b = u8::try_from(raw & 7).unwrap_or(PRED_PT);
                let dest_a = u8::try_from((raw >> 3) & 7).unwrap_or(PRED_PT);
                self.write_pred(dest_a, res_a, guard);
                self.write_pred(dest_b, res_b, guard);
            }
            _ => {}
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use crate::contract::{ShaderError, TranslateConfig};
    use crate::frontend::maxwell::{lower_maxwell, pack_bundles};
    use crate::header::MaxwellHeader;
    use crate::ir::{CmpOp, Inst, IrType, ValueId};

    const PT: u64 = 7 << 16;
    const EXIT: u64 = (0xE300u64 << 48) | PT | 0x0F;

    fn lower_fs(insns: &[u64]) -> Result<Vec<(ValueId, Inst)>, ShaderError> {
        let hdr = MaxwellHeader::parse(&MaxwellHeader::synthetic_fragment(&[], 0x0000_000F, false))
            .unwrap();
        let out = lower_maxwell(&hdr, &pack_bundles(insns), &TranslateConfig::default())?;
        Ok(out
            .program
            .blocks
            .into_iter()
            .flat_map(|b| b.insts.into_iter().map(|n| (n.id, n.inst)))
            .collect())
    }

    #[test]
    fn fset_variants_flags_and_fail_closed() {
        // FSET_reg: abs_a(54), neg_a(43), abs_b(44), neg_b(53), ftz(55), bf(52)=1, Lt(1), OR(1), PT.
        let fset_reg = (0x5800u64 << 48)
            | (1u64 << 55) // ftz
            | (1u64 << 54) // abs_a
            | (1u64 << 53) // neg_b
            | (1u64 << 52) // bf=1
            | (1u64 << 48) // Lt
            | (1u64 << 45) // OR
            | (1u64 << 44) // abs_b
            | (1u64 << 43) // neg_a
            | (7u64 << 39)
            | (2u64 << 20)
            | PT
            | (1u64 << 8);
        let fr = lower_fs(&[fset_reg, EXIT]).unwrap();
        assert_eq!(
            fr.iter()
                .filter(|(_, i)| matches!(i, Inst::FAbs(_)))
                .count(),
            2
        );
        assert_eq!(
            fr.iter()
                .filter(|(_, i)| matches!(i, Inst::FNeg(_)))
                .count(),
            2
        );
        // FTZ flushes both op_a and op_b -> 2 Select(F32) flushes.
        assert_eq!(
            fr.iter()
                .filter(|(_, i)| matches!(
                    i,
                    Inst::Select {
                        ty: IrType::F32,
                        ..
                    }
                ))
                .count(),
            2
        );
        assert!(fr.iter().any(|(_, i)| matches!(
            i,
            Inst::CmpF32 {
                op: CmpOp::Lt,
                ordered: true,
                ..
            }
        )));
        assert!(fr.iter().any(|(_, i)| matches!(i, Inst::LogicalOr(_, _))));
        assert!(fr.iter().any(|(_, i)| *i == Inst::ConstU32(0x3F80_0000)));

        // FSET_cbuf (bf=0, no ftz, Eq=2) & FSET_imm (Ge=6).
        let fset_cbuf =
            (0x4800u64 << 48) | (2u64 << 48) | (7u64 << 39) | (1u64 << 20) | PT | (1u64 << 8);
        let fc = lower_fs(&[fset_cbuf, EXIT]).unwrap();
        assert!(fc.iter().any(|(_, i)| matches!(
            i,
            Inst::LoadCbuf {
                binding: 0,
                byte_offset: 4
            }
        )));
        assert!(!fc.iter().any(|(_, i)| matches!(
            i,
            Inst::FAbs(_)
                | Inst::FNeg(_)
                | Inst::Select {
                    ty: IrType::F32,
                    ..
                }
        )));
        assert!(fc.iter().any(|(_, i)| *i == Inst::ConstU32(u32::MAX)));

        let fset_imm =
            (0x3000u64 << 48) | (6u64 << 48) | (7u64 << 39) | (0x3F800u64 << 20) | PT | (1u64 << 8);
        let fi = lower_fs(&[fset_imm, EXIT]).unwrap();
        assert!(
            fi.iter()
                .any(|(_, i)| matches!(i, Inst::ConstF32(0x3F80_0000)))
        );
        assert!(
            fi.iter()
                .any(|(_, i)| matches!(i, Inst::CmpF32 { op: CmpOp::Ge, .. }))
        );

        // FSET fail-closed: cc(47), bop=3, invalid cmp=16.
        for bad in [fset_cbuf | (1u64 << 47), fset_cbuf | (3u64 << 45)] {
            assert!(matches!(
                lower_fs(&[bad, EXIT]),
                Err(ShaderError::UnsupportedFeature { .. })
            ));
        }
        // FSET NaN/NUM (cmp=7) now succeeds!
        let fset_num = (0x4800u64 << 48) | (7u64 << 48) | (7u64 << 39) | PT;
        assert!(lower_fs(&[fset_num, EXIT]).is_ok());
    }

    #[test]
    fn fcmp_all_four_forms_and_ftz() {
        // FCMP: Reg (ftz=1, Gt=4), Rc (cbuf), Cr (cbuf), Imm (imm20_f32_bits).
        let fcmp_reg = (0x5BA0u64 << 48)
            | (4u64 << 48)
            | (1u64 << 47)
            | (3u64 << 39)
            | (2u64 << 20)
            | PT
            | (1u64 << 8);
        let cr = lower_fs(&[fcmp_reg, EXIT]).unwrap();
        assert_eq!(
            cr.iter()
                .filter(|(_, i)| matches!(
                    i,
                    Inst::Select {
                        ty: IrType::F32,
                        ..
                    }
                ))
                .count(),
            1
        );
        assert!(
            cr.iter()
                .any(|(_, i)| matches!(i, Inst::CmpF32 { op: CmpOp::Gt, .. }))
        );
        assert!(cr.iter().any(|(_, i)| matches!(
            i,
            Inst::Select {
                ty: IrType::U32,
                ..
            }
        )));

        let fcmp_rc =
            (0x53A0u64 << 48) | (2u64 << 48) | (3u64 << 39) | (2u64 << 20) | PT | (1u64 << 8);
        let crc = lower_fs(&[fcmp_rc, EXIT]).unwrap();
        assert!(crc.iter().any(|(_, i)| matches!(
            i,
            Inst::LoadCbuf {
                binding: 0,
                byte_offset: 8
            }
        )));
        assert!(!crc.iter().any(|(_, i)| matches!(
            i,
            Inst::Select {
                ty: IrType::F32,
                ..
            }
        )));

        let fcmp_cr =
            (0x4BA0u64 << 48) | (5u64 << 48) | (3u64 << 39) | (3u64 << 20) | PT | (1u64 << 8);
        let ccr = lower_fs(&[fcmp_cr, EXIT]).unwrap();
        assert!(ccr.iter().any(|(_, i)| matches!(
            i,
            Inst::LoadCbuf {
                binding: 0,
                byte_offset: 12
            }
        )));

        let fcmp_imm =
            (0x36A0u64 << 48) | (1u64 << 48) | (3u64 << 39) | (0x3F800u64 << 20) | PT | (1u64 << 8);
        let cim = lower_fs(&[fcmp_imm, EXIT]).unwrap();
        assert!(
            cim.iter()
                .any(|(_, i)| matches!(i, Inst::ConstF32(0x3F80_0000)))
        );
        assert!(
            cim.iter()
                .any(|(_, i)| matches!(i, Inst::BitcastF32ToU32(_)))
        );
    }

    #[test]
    fn fadd32i_fmul32i_ffma32i_variants_and_fail_closed() {
        let one_bits = u64::from(1.0f32.to_bits());
        // FADD32I with abs_a(54), neg_a(56), abs_b(57), neg_b(53), ftz(55) + CC fail-closed.
        let fadd32i = (0x0800u64 << 48)
            | (1u64 << 57)
            | (1u64 << 56)
            | (1u64 << 55)
            | (1u64 << 54)
            | (1u64 << 53)
            | (one_bits << 20)
            | PT
            | (1u64 << 8);
        let fa = lower_fs(&[fadd32i, EXIT]).unwrap();
        assert!(
            fa.iter()
                .any(|(_, i)| *i == Inst::ConstF32(1.0f32.to_bits()))
        );
        assert_eq!(
            fa.iter()
                .filter(|(_, i)| matches!(i, Inst::FAbs(_)))
                .count(),
            2
        );
        assert_eq!(
            fa.iter()
                .filter(|(_, i)| matches!(i, Inst::FNeg(_)))
                .count(),
            2
        );
        assert_eq!(
            fa.iter()
                .filter(|(_, i)| matches!(
                    i,
                    Inst::Select {
                        ty: IrType::F32,
                        ..
                    }
                ))
                .count(),
            3
        );
        let fadd32i_plain = (0x0800u64 << 48) | (one_bits << 20) | PT | (1u64 << 8);
        let fap = lower_fs(&[fadd32i_plain, EXIT]).unwrap();
        assert!(!fap.iter().any(|(_, i)| matches!(
            i,
            Inst::FAbs(_)
                | Inst::FNeg(_)
                | Inst::Select {
                    ty: IrType::F32,
                    ..
                }
        )));
        assert!(matches!(
            lower_fs(&[fadd32i | (1u64 << 52), EXIT]),
            Err(ShaderError::UnsupportedFeature { .. })
        ));

        // FMUL32I: FMZ=2 (!sat -> emits zero-override LogicalOr + Select), sat=1 (no FMZ zero-override), CC/FMZ=3 fail-closed.
        let fmul32i_fmz = (0x1E00u64 << 48) | (2u64 << 53) | (one_bits << 20) | PT | (1u64 << 8);
        let fm = lower_fs(&[fmul32i_fmz, EXIT]).unwrap();
        assert!(fm.iter().any(|(_, i)| matches!(i, Inst::LogicalOr(_, _))));
        assert!(fm.iter().any(|(_, i)| matches!(i, Inst::FMul(_, _))));
        // With sat=1: FMZ=2 skips the zero-override LogicalOr, still applies sat clamp.
        let fmul32i_sat = fmul32i_fmz | (1u64 << 55);
        let fms = lower_fs(&[fmul32i_sat, EXIT]).unwrap();
        assert!(!fms.iter().any(|(_, i)| matches!(i, Inst::LogicalOr(_, _))));
        assert!(matches!(
            lower_fs(&[fmul32i_fmz | (1u64 << 52), EXIT]),
            Err(ShaderError::UnsupportedFeature { .. })
        ));
        assert!(matches!(
            lower_fs(&[(0x1E00u64 << 48) | (3u64 << 53) | PT, EXIT]),
            Err(ShaderError::UnsupportedFeature { .. })
        ));

        // FFMA32I: neg_a(56), neg_c(57), FMZ=2 (!sat -> LogicalOr), sat=1 (no LogicalOr), CC/FMZ=3 fail-closed.
        let ffma32i = (0x0C00u64 << 48)
            | (1u64 << 57)
            | (1u64 << 56)
            | (2u64 << 53)
            | (one_bits << 20)
            | PT
            | (1u64 << 8);
        let ff = lower_fs(&[ffma32i, EXIT]).unwrap();
        assert_eq!(
            ff.iter()
                .filter(|(_, i)| matches!(i, Inst::FNeg(_)))
                .count(),
            2
        );
        assert!(ff.iter().any(|(_, i)| matches!(i, Inst::FFma(_, _, _))));
        assert!(ff.iter().any(|(_, i)| matches!(i, Inst::LogicalOr(_, _))));
        let ffma32i_plain = (0x0C00u64 << 48) | (one_bits << 20) | PT | (1u64 << 8);
        let ffp = lower_fs(&[ffma32i_plain, EXIT]).unwrap();
        assert!(!ffp.iter().any(|(_, i)| matches!(i, Inst::FNeg(_))));
        let ffs = lower_fs(&[ffma32i | (1u64 << 55), EXIT]).unwrap();
        assert!(!ffs.iter().any(|(_, i)| matches!(i, Inst::LogicalOr(_, _))));
        assert!(matches!(
            lower_fs(&[ffma32i | (1u64 << 52), EXIT]),
            Err(ShaderError::UnsupportedFeature { .. })
        ));
        assert!(matches!(
            lower_fs(&[(0x0C00u64 << 48) | (3u64 << 53) | PT, EXIT]),
            Err(ShaderError::UnsupportedFeature { .. })
        ));
    }

    #[test]
    fn rro_and_fp_ftz_fmz_scale_modes() {
        // RRO reg (abs=49, neg=45) and cbuf.
        let rro_reg = (0x5C90u64 << 48) | (1u64 << 49) | (1u64 << 45) | (2u64 << 20) | PT;
        let rr = lower_fs(&[rro_reg, EXIT]).unwrap();
        assert!(rr.iter().any(|(_, i)| matches!(i, Inst::FAbs(_))));
        assert!(rr.iter().any(|(_, i)| matches!(i, Inst::FNeg(_))));
        let rro_cbuf = (0x4C90u64 << 48) | (2u64 << 20) | PT;
        let rc = lower_fs(&[rro_cbuf, EXIT]).unwrap();
        assert!(rc.iter().any(|(_, i)| matches!(
            i,
            Inst::LoadCbuf {
                binding: 0,
                byte_offset: 8
            }
        )));
        assert!(
            !rc.iter()
                .any(|(_, i)| matches!(i, Inst::FAbs(_) | Inst::FNeg(_)))
        );

        // FMUL all 6 scale factors (1..=6) with FTZ (fmz=1), plus FADD.FTZ and FFMA.FMZ=1.
        let expected_scales: [(u64, f32); 6] = [
            (1, 0.5),
            (2, 0.25),
            (3, 0.125),
            (4, 8.0),
            (5, 4.0),
            (6, 2.0),
        ];
        for (code, factor) in expected_scales {
            let fmul_sc =
                (0x5C68u64 << 48) | (1u64 << 44) | (code << 41) | (2u64 << 20) | PT | (1u64 << 8);
            let sc = lower_fs(&[fmul_sc, EXIT]).unwrap();
            assert!(
                sc.iter()
                    .any(|(_, i)| *i == Inst::ConstF32(factor.to_bits())),
                "FMUL scale {code} must emit factor {factor}"
            );
            assert_eq!(
                sc.iter()
                    .filter(|(_, i)| matches!(i, Inst::FMul(_, _)))
                    .count(),
                2
            );
        }
        // FADD.FTZ (bit 44) flushes both inputs + output (3 F32 selects).
        let fadd_ftz = (0x5C58u64 << 48) | (1u64 << 44) | (2u64 << 20) | PT | (1u64 << 8);
        let af = lower_fs(&[fadd_ftz, EXIT]).unwrap();
        assert_eq!(
            af.iter()
                .filter(|(_, i)| matches!(
                    i,
                    Inst::Select {
                        ty: IrType::F32,
                        ..
                    }
                ))
                .count(),
            3
        );
        // FFMA with fmz=1 (FTZ only: 4 F32 selects, no LogicalOr).
        let ffma_ftz =
            (0x5980u64 << 48) | (1u64 << 53) | (3u64 << 39) | (2u64 << 20) | PT | (1u64 << 8);
        let mf = lower_fs(&[ffma_ftz, EXIT]).unwrap();
        assert!(!mf.iter().any(|(_, i)| matches!(i, Inst::LogicalOr(_, _))));
        assert_eq!(
            mf.iter()
                .filter(|(_, i)| matches!(
                    i,
                    Inst::Select {
                        ty: IrType::F32,
                        ..
                    }
                ))
                .count(),
            4
        );

        // FMUL.FTZ.D2: first FMul scales op_a by 0.5 (followed by FTZ flush), second FMul multiplies
        // that scaled op_a by flushed op_b (not `(op_a * op_b) * 0.5`).
        let mov32i = |dst: u64, bits: u32| {
            (0x0100u64 << 48) | (u64::from(bits) << 20) | PT | (0xFu64 << 12) | dst
        };
        let fmul_d2 =
            (0x5C68u64 << 48) | (1u64 << 44) | (1u64 << 41) | (2u64 << 20) | PT | (1u64 << 8);
        let d2 = lower_fs(&[
            mov32i(1, 3.0f32.to_bits()),
            mov32i(2, 5.0f32.to_bits()),
            fmul_d2,
            EXIT,
        ])
        .unwrap();
        let half_id = d2
            .iter()
            .find_map(|(id, i)| (*i == Inst::ConstF32(0.5f32.to_bits())).then_some(*id))
            .expect("FMUL.FTZ.D2 must emit 0.5f32 constant");
        let fmuls: Vec<(ValueId, ValueId, ValueId)> = d2
            .iter()
            .filter_map(|(id, i)| match *i {
                Inst::FMul(lhs, rhs) => Some((*id, lhs, rhs)),
                _ => None,
            })
            .collect();
        assert_eq!(fmuls.len(), 2);
        let (scale_mul_id, _, scale_rhs) = fmuls[0];
        let (_, prod_lhs, prod_rhs) = fmuls[1];
        assert_eq!(
            scale_rhs, half_id,
            "first FMul must multiply op_a by scale factor 0.5"
        );
        assert_ne!(
            prod_rhs, half_id,
            "second FMul must multiply scaled op_a by op_b, not by scale factor"
        );
        // The first FMul's output is flushed via FTZ Select before feeding the second FMul's LHS.
        let flushed_scaled_a = d2
            .iter()
            .find_map(|(id, i)| match *i {
                Inst::Select {
                    if_false,
                    ty: IrType::F32,
                    ..
                } if if_false == scale_mul_id => Some(*id),
                _ => None,
            })
            .expect("scaled op_a must be flushed via FTZ Select before second FMul");
        assert_eq!(
            prod_lhs, flushed_scaled_a,
            "second FMul LHS must be the FTZ-flushed scaled op_a"
        );
    }

    #[test]
    fn fp64_emulated_to_fp32_all_variants() {
        let dadd_reg = (0x5C70u64 << 48) | (2u64 << 20) | PT;
        let dadd_cbuf = (0x4C70u64 << 48) | PT;
        let dadd_imm = (0x3870u64 << 48) | PT;
        let dmul_reg = (0x5C80u64 << 48) | (2u64 << 20) | PT;
        let dfma_reg = (0x5B70u64 << 48) | (4u64 << 39) | (2u64 << 20) | PT;
        let dmnmx_reg = (0x5C50u64 << 48) | (7u64 << 39) | (2u64 << 20) | PT;
        let dset_to_reg = (0x5900u64 << 48) | (1u64 << 48) | (7u64 << 39) | (2u64 << 20) | PT | 4;
        let dset_to_pred =
            (0x5B80u64 << 48) | (2u64 << 48) | (7u64 << 39) | (2u64 << 20) | PT | 0x0F;
        let insns = [
            dadd_reg,
            dadd_cbuf,
            dadd_imm,
            dmul_reg,
            dfma_reg,
            dmnmx_reg,
            dset_to_reg,
            dset_to_pred,
            EXIT,
        ];
        let ir = lower_fs(&insns).unwrap();
        assert!(ir.iter().any(|(_, i)| matches!(i, Inst::FAdd(_, _))));
        assert!(ir.iter().any(|(_, i)| matches!(i, Inst::FMul(_, _))));
        assert!(ir.iter().any(|(_, i)| matches!(i, Inst::FFma(_, _, _))));
        assert!(ir.iter().any(|(_, i)| matches!(i, Inst::FMin(_, _))));
        assert!(ir.iter().any(|(_, i)| matches!(i, Inst::CmpF32 { .. })));

        // Unaligned FP64 register fails closed.
        assert!(matches!(
            lower_fs(&[(0x5C70u64 << 48) | (1u64 << 20) | PT, EXIT]),
            Err(ShaderError::UnsupportedFeature { .. })
        ));
    }

    #[test]
    fn read_double_cbuf_even_and_odd_word_offsets() {
        // Even word_off = 2 (byte_off = 8) -> LoadCbuf(8) and LoadCbuf(12).
        let dadd_even = (0x4C70u64 << 48) | (2u64 << 20) | PT;
        let ir_even = lower_fs(&[dadd_even, EXIT]).unwrap();
        let even_offsets: Vec<u32> = ir_even
            .iter()
            .filter_map(|(_, inst)| match *inst {
                Inst::LoadCbuf { byte_offset, .. } => Some(byte_offset),
                _ => None,
            })
            .collect();
        assert_eq!(even_offsets, vec![8, 12]);

        // Odd word_off = 3 (byte_off = 12) -> lo = const_u32(0), hi = LoadCbuf(12) only.
        let dadd_odd = (0x4C70u64 << 48) | (3u64 << 20) | PT;
        let ir_odd = lower_fs(&[dadd_odd, EXIT]).unwrap();
        let odd_offsets: Vec<u32> = ir_odd
            .iter()
            .filter_map(|(_, inst)| match *inst {
                Inst::LoadCbuf { byte_offset, .. } => Some(byte_offset),
                _ => None,
            })
            .collect();
        assert_eq!(odd_offsets, vec![12]);
    }
}
