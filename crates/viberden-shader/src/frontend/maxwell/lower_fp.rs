//! Maxwell `SM_53` core FP32 lowering (`FADD`, `FMUL`, `FFMA`, `FSETP`, and FP dispatch).
//
//! Bitfields verified against `Vibeden/src/shader_recompiler/frontend/maxwell/translate/impl/`.

use crate::contract::ShaderError;
use crate::frontend::maxwell::decode::MaxwellOpcode;
use crate::frontend::maxwell::lower::{LowerCtx, PRED_PT, reg_field};
use crate::ir::{CmpOp, Inst, IrType, ValueId};

impl LowerCtx<'_> {
    pub(super) fn lower_fadd_core(
        &mut self,
        dest: u8,
        (mut op_a, mut op_b): (ValueId, ValueId),
        ftz: bool,
        sat: bool,
        guard: Option<ValueId>,
    ) {
        if ftz {
            op_a = self.flush_subnormal_f32(op_a);
            op_b = self.flush_subnormal_f32(op_b);
        }
        let mut res = self.emit(Some(IrType::F32), Inst::FAdd(op_a, op_b));
        if ftz {
            res = self.flush_subnormal_f32(res);
        }
        if sat {
            res = self.apply_fp_sat(res);
        }
        self.write_f32(dest, res, guard);
    }

    fn lower_fadd(
        &mut self,
        raw: u64,
        src_b: ValueId,
        guard: Option<ValueId>,
        offset: u32,
    ) -> Result<(), ShaderError> {
        if ((raw >> 39) & 3) != 0 || ((raw >> 47) & 1) != 0 {
            return Err(ShaderError::UnsupportedFeature {
                offset,
                detail: "FADD non-default rounding or CC not supported",
            });
        }
        let dest = reg_field(raw, 0);
        let src_a = self.read_f32(reg_field(raw, 8));
        let op_a = self.apply_fp_mods(src_a, ((raw >> 46) & 1) != 0, ((raw >> 48) & 1) != 0);
        let op_b = self.apply_fp_mods(src_b, ((raw >> 49) & 1) != 0, ((raw >> 45) & 1) != 0);
        let ftz = ((raw >> 44) & 1) != 0;
        let sat = ((raw >> 50) & 1) != 0;
        self.lower_fadd_core(dest, (op_a, op_b), ftz, sat, guard);
        Ok(())
    }

    pub(super) fn lower_fmul_core(
        &mut self,
        dest: u8,
        (mut op_a, mut op_b): (ValueId, ValueId),
        (fmz, scale, sat): (u64, u64, bool),
        guard: Option<ValueId>,
        offset: u32,
    ) -> Result<(), ShaderError> {
        if fmz == 3 {
            return Err(ShaderError::UnsupportedFeature {
                offset,
                detail: "FMUL invalid FMZ mode",
            });
        }
        let scale_factor = match scale {
            0 => None,
            1 => Some(0.5f32),
            2 => Some(0.25f32),
            3 => Some(0.125f32),
            4 => Some(8.0f32),
            5 => Some(4.0f32),
            6 => Some(2.0f32),
            _ => {
                return Err(ShaderError::UnsupportedFeature {
                    offset,
                    detail: "FMUL invalid scale",
                });
            }
        };
        if scale != 0 && fmz != 1 {
            return Err(ShaderError::UnsupportedFeature {
                offset,
                detail: "FMUL scale requires FTZ mode",
            });
        }
        if fmz != 0 {
            op_a = self.flush_subnormal_f32(op_a);
            op_b = self.flush_subnormal_f32(op_b);
        }
        if let Some(factor) = scale_factor {
            // Maxwell applies FMUL scale to operand A before multiplying by B (scale != 0 requires FTZ).
            let factor_val = self.const_f32(factor);
            op_a = self.emit(Some(IrType::F32), Inst::FMul(op_a, factor_val));
            op_a = self.flush_subnormal_f32(op_a);
        }
        let mut res = self.emit(Some(IrType::F32), Inst::FMul(op_a, op_b));
        if fmz == 2 && !sat {
            let zero = self.const_f32(0.0f32);
            let a_zero = self.emit(
                Some(IrType::U1),
                Inst::CmpF32 {
                    op: CmpOp::Eq,
                    ordered: true,
                    lhs: op_a,
                    rhs: zero,
                },
            );
            let b_zero = self.emit(
                Some(IrType::U1),
                Inst::CmpF32 {
                    op: CmpOp::Eq,
                    ordered: true,
                    lhs: op_b,
                    rhs: zero,
                },
            );
            let any_zero = self.emit(Some(IrType::U1), Inst::LogicalOr(a_zero, b_zero));
            res = self.emit(
                Some(IrType::F32),
                Inst::Select {
                    cond: any_zero,
                    if_true: zero,
                    if_false: res,
                    ty: IrType::F32,
                },
            );
        }
        if fmz != 0 {
            res = self.flush_subnormal_f32(res);
        }
        if sat {
            res = self.apply_fp_sat(res);
        }
        self.write_f32(dest, res, guard);
        Ok(())
    }

    fn lower_fmul(
        &mut self,
        raw: u64,
        src_b: ValueId,
        guard: Option<ValueId>,
        offset: u32,
    ) -> Result<(), ShaderError> {
        if ((raw >> 39) & 3) != 0 || ((raw >> 47) & 1) != 0 {
            return Err(ShaderError::UnsupportedFeature {
                offset,
                detail: "FMUL non-default rounding or CC not supported",
            });
        }
        let dest = reg_field(raw, 0);
        let op_a = self.read_f32(reg_field(raw, 8));
        let op_b = self.apply_fp_mods(src_b, false, ((raw >> 48) & 1) != 0);
        let scale = (raw >> 41) & 7;
        let fmz = (raw >> 44) & 3;
        let sat = ((raw >> 50) & 1) != 0;
        self.lower_fmul_core(dest, (op_a, op_b), (fmz, scale, sat), guard, offset)
    }

    pub(super) fn lower_ffma_core(
        &mut self,
        dest: u8,
        (mut op_a, mut op_b, mut op_c): (ValueId, ValueId, ValueId),
        fmz: u64,
        sat: bool,
        guard: Option<ValueId>,
        offset: u32,
    ) -> Result<(), ShaderError> {
        if fmz == 3 {
            return Err(ShaderError::UnsupportedFeature {
                offset,
                detail: "FFMA invalid FMZ mode",
            });
        }
        if fmz != 0 {
            op_a = self.flush_subnormal_f32(op_a);
            op_b = self.flush_subnormal_f32(op_b);
            op_c = self.flush_subnormal_f32(op_c);
        }
        let mut res = self.emit(Some(IrType::F32), Inst::FFma(op_a, op_b, op_c));
        if fmz == 2 && !sat {
            let zero = self.const_f32(0.0f32);
            let a_zero = self.emit(
                Some(IrType::U1),
                Inst::CmpF32 {
                    op: CmpOp::Eq,
                    ordered: true,
                    lhs: op_a,
                    rhs: zero,
                },
            );
            let b_zero = self.emit(
                Some(IrType::U1),
                Inst::CmpF32 {
                    op: CmpOp::Eq,
                    ordered: true,
                    lhs: op_b,
                    rhs: zero,
                },
            );
            let any_zero = self.emit(Some(IrType::U1), Inst::LogicalOr(a_zero, b_zero));
            res = self.emit(
                Some(IrType::F32),
                Inst::Select {
                    cond: any_zero,
                    if_true: op_c,
                    if_false: res,
                    ty: IrType::F32,
                },
            );
        }
        if fmz != 0 {
            res = self.flush_subnormal_f32(res);
        }
        if sat {
            res = self.apply_fp_sat(res);
        }
        self.write_f32(dest, res, guard);
        Ok(())
    }

    fn lower_ffma(
        &mut self,
        raw: u64,
        src_b: ValueId,
        src_c: ValueId,
        guard: Option<ValueId>,
        offset: u32,
    ) -> Result<(), ShaderError> {
        if ((raw >> 47) & 1) != 0 || ((raw >> 51) & 3) != 0 {
            return Err(ShaderError::UnsupportedFeature {
                offset,
                detail: "FFMA non-default rounding or CC not supported",
            });
        }
        let dest = reg_field(raw, 0);
        let op_a = self.read_f32(reg_field(raw, 8));
        let op_b = self.apply_fp_mods(src_b, false, ((raw >> 48) & 1) != 0);
        let op_c = self.apply_fp_mods(src_c, false, ((raw >> 49) & 1) != 0);
        let fmz = (raw >> 53) & 3;
        let sat = ((raw >> 50) & 1) != 0;
        self.lower_ffma_core(dest, (op_a, op_b, op_c), fmz, sat, guard, offset)
    }

    pub(super) fn eval_fp_cmp(
        &mut self,
        op_a: ValueId,
        op_b: ValueId,
        cmp_raw: u64,
        offset: u32,
    ) -> Result<ValueId, ShaderError> {
        let ordered = (cmp_raw & 8) == 0;
        let cmp_val = match cmp_raw {
            0 => self.const_bool(false),
            1 | 9 => self.emit(
                Some(IrType::U1),
                Inst::CmpF32 {
                    op: CmpOp::Lt,
                    ordered,
                    lhs: op_a,
                    rhs: op_b,
                },
            ),
            2 | 10 => self.emit(
                Some(IrType::U1),
                Inst::CmpF32 {
                    op: CmpOp::Eq,
                    ordered,
                    lhs: op_a,
                    rhs: op_b,
                },
            ),
            3 | 11 => self.emit(
                Some(IrType::U1),
                Inst::CmpF32 {
                    op: CmpOp::Le,
                    ordered,
                    lhs: op_a,
                    rhs: op_b,
                },
            ),
            4 | 12 => self.emit(
                Some(IrType::U1),
                Inst::CmpF32 {
                    op: CmpOp::Gt,
                    ordered,
                    lhs: op_a,
                    rhs: op_b,
                },
            ),
            5 | 13 => self.emit(
                Some(IrType::U1),
                Inst::CmpF32 {
                    op: CmpOp::Ne,
                    ordered,
                    lhs: op_a,
                    rhs: op_b,
                },
            ),
            6 | 14 => self.emit(
                Some(IrType::U1),
                Inst::CmpF32 {
                    op: CmpOp::Ge,
                    ordered,
                    lhs: op_a,
                    rhs: op_b,
                },
            ),
            15 => self.const_bool(true),
            _ => {
                return Err(ShaderError::UnsupportedFeature {
                    offset,
                    detail: "FP NaN/NUM compare op not supported",
                });
            }
        };
        Ok(cmp_val)
    }

    fn lower_fsetp(
        &mut self,
        raw: u64,
        src_b: ValueId,
        guard: Option<ValueId>,
        offset: u32,
    ) -> Result<(), ShaderError> {
        let dest_b = u8::try_from(raw & 7).unwrap_or(PRED_PT);
        let dest_a = u8::try_from((raw >> 3) & 7).unwrap_or(PRED_PT);
        let src_a = self.read_f32(reg_field(raw, 8));
        let op_a = self.apply_fp_mods(src_a, ((raw >> 7) & 1) != 0, ((raw >> 43) & 1) != 0);
        let op_b = self.apply_fp_mods(src_b, ((raw >> 44) & 1) != 0, ((raw >> 6) & 1) != 0);
        let cmp_val = self.eval_fp_cmp(op_a, op_b, (raw >> 48) & 0x0F, offset)?;

        let bop_pred_idx = u8::try_from((raw >> 39) & 7).unwrap_or(PRED_PT);
        let bop_pred_neg = ((raw >> 42) & 1) != 0;
        let bop = (raw >> 45) & 3;
        let bop_pred = self.read_pred(bop_pred_idx, bop_pred_neg);
        let res_a = self.combine_pred(cmp_val, bop_pred, bop, offset)?;
        let not_cmp = self.emit(Some(IrType::U1), Inst::LogicalNot(cmp_val));
        let res_b = self.combine_pred(not_cmp, bop_pred, bop, offset)?;
        self.write_pred(dest_a, res_a, guard);
        self.write_pred(dest_b, res_b, guard);
        Ok(())
    }

    pub(super) fn lower_fp_op(
        &mut self,
        opcode: MaxwellOpcode,
        raw: u64,
        guard: Option<ValueId>,
        off: u32,
    ) -> Result<(), ShaderError> {
        match opcode {
            MaxwellOpcode::FaddReg => {
                let b = self.read_f32(reg_field(raw, 20));
                self.lower_fadd(raw, b, guard, off)?;
            }
            MaxwellOpcode::FaddCbuf => {
                let b = self.read_cbuf_f32(raw, off)?;
                self.lower_fadd(raw, b, guard, off)?;
            }
            MaxwellOpcode::FaddImm => {
                let b = self.read_imm20_f32(raw);
                self.lower_fadd(raw, b, guard, off)?;
            }
            MaxwellOpcode::FmulReg => {
                let b = self.read_f32(reg_field(raw, 20));
                self.lower_fmul(raw, b, guard, off)?;
            }
            MaxwellOpcode::FmulCbuf => {
                let b = self.read_cbuf_f32(raw, off)?;
                self.lower_fmul(raw, b, guard, off)?;
            }
            MaxwellOpcode::FmulImm => {
                let b = self.read_imm20_f32(raw);
                self.lower_fmul(raw, b, guard, off)?;
            }
            MaxwellOpcode::FfmaReg => {
                let b = self.read_f32(reg_field(raw, 20));
                let c = self.read_f32(reg_field(raw, 39));
                self.lower_ffma(raw, b, c, guard, off)?;
            }
            MaxwellOpcode::FfmaCr => {
                let b = self.read_cbuf_f32(raw, off)?;
                let c = self.read_f32(reg_field(raw, 39));
                self.lower_ffma(raw, b, c, guard, off)?;
            }
            MaxwellOpcode::FfmaRc => {
                let b = self.read_f32(reg_field(raw, 39));
                let c = self.read_cbuf_f32(raw, off)?;
                self.lower_ffma(raw, b, c, guard, off)?;
            }
            MaxwellOpcode::FfmaImm => {
                let b = self.read_imm20_f32(raw);
                let c = self.read_f32(reg_field(raw, 39));
                self.lower_ffma(raw, b, c, guard, off)?;
            }
            MaxwellOpcode::FsetpReg => {
                let b = self.read_f32(reg_field(raw, 20));
                self.lower_fsetp(raw, b, guard, off)?;
            }
            MaxwellOpcode::FsetpCbuf => {
                let b = self.read_cbuf_f32(raw, off)?;
                self.lower_fsetp(raw, b, guard, off)?;
            }
            MaxwellOpcode::FsetpImm => {
                let b = self.read_imm20_f32(raw);
                self.lower_fsetp(raw, b, guard, off)?;
            }
            MaxwellOpcode::Mufu => self.lower_mufu(raw, guard, off)?,
            MaxwellOpcode::FmnmxReg => {
                let b = self.read_f32(reg_field(raw, 20));
                self.lower_fmnmx(raw, b, guard, off)?;
            }
            MaxwellOpcode::FmnmxCbuf => {
                let b = self.read_cbuf_f32(raw, off)?;
                self.lower_fmnmx(raw, b, guard, off)?;
            }
            MaxwellOpcode::FmnmxImm => {
                let b = self.read_imm20_f32(raw);
                self.lower_fmnmx(raw, b, guard, off)?;
            }
            MaxwellOpcode::I2fReg => {
                let src = self.read_u32(reg_field(raw, 20));
                self.lower_i2f(raw, src, guard, off)?;
            }
            MaxwellOpcode::I2fCbuf => {
                let src = self.read_cbuf_u32(raw, off)?;
                self.lower_i2f(raw, src, guard, off)?;
            }
            MaxwellOpcode::I2fImm => {
                let src = self.read_imm20_u32(raw);
                self.lower_i2f(raw, src, guard, off)?;
            }
            MaxwellOpcode::F2iReg => {
                let src = self.read_f32(reg_field(raw, 20));
                self.lower_f2i(raw, src, guard, off)?;
            }
            MaxwellOpcode::F2iCbuf => {
                let src = self.read_cbuf_f32(raw, off)?;
                self.lower_f2i(raw, src, guard, off)?;
            }
            MaxwellOpcode::F2iImm => {
                return Err(ShaderError::UnsupportedFeature {
                    offset: off,
                    detail: "F2I immediate form not supported",
                });
            }
            MaxwellOpcode::F2fReg | MaxwellOpcode::F2fCbuf | MaxwellOpcode::F2fImm => {
                self.lower_f2f(opcode, raw, guard, off)?;
            }
            other => self.lower_fp_ext_op(other, raw, guard, off)?,
        }
        Ok(())
    }
}
