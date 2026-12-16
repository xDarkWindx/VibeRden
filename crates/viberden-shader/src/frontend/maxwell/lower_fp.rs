//! Maxwell `SM_53` core FP32 lowering (`FADD`, `FMUL`, `FFMA`, `FSETP`, and FP dispatch).
//!
//! Bitfields verified against `Vibeden/src/shader_recompiler/frontend/maxwell/translate/impl/`.

use crate::contract::ShaderError;
use crate::frontend::maxwell::decode::MaxwellOpcode;
use crate::frontend::maxwell::lower::{FpMods, LowerCtx, PRED_PT, SrcForm, reg_field};
use crate::ir::{CmpOp, Inst, IrType, SysVal, ValueId};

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
        let op_a = self.apply_fp_mods(src_a, FpMods::from_bits(raw, 46, 48));
        let op_b = self.apply_fp_mods(src_b, FpMods::from_bits(raw, 49, 45));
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
        let op_b = self.apply_fp_mods(src_b, FpMods::neg_only(raw, 48));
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
        let op_b = self.apply_fp_mods(src_b, FpMods::neg_only(raw, 48));
        let op_c = self.apply_fp_mods(src_c, FpMods::neg_only(raw, 49));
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
            7 => {
                let num_a = self.emit(
                    Some(IrType::U1),
                    Inst::CmpF32 {
                        op: CmpOp::Eq,
                        ordered: true,
                        lhs: op_a,
                        rhs: op_a,
                    },
                );
                let num_b = self.emit(
                    Some(IrType::U1),
                    Inst::CmpF32 {
                        op: CmpOp::Eq,
                        ordered: true,
                        lhs: op_b,
                        rhs: op_b,
                    },
                );
                self.emit(Some(IrType::U1), Inst::LogicalAnd(num_a, num_b))
            }
            8 => {
                let nan_a = self.emit(
                    Some(IrType::U1),
                    Inst::CmpF32 {
                        op: CmpOp::Ne,
                        ordered: false,
                        lhs: op_a,
                        rhs: op_a,
                    },
                );
                let nan_b = self.emit(
                    Some(IrType::U1),
                    Inst::CmpF32 {
                        op: CmpOp::Ne,
                        ordered: false,
                        lhs: op_b,
                        rhs: op_b,
                    },
                );
                self.emit(Some(IrType::U1), Inst::LogicalOr(nan_a, nan_b))
            }
            15 => self.const_bool(true),
            _ => {
                return Err(ShaderError::UnsupportedFeature {
                    offset,
                    detail: "FP compare op out of range",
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
        let op_a = self.apply_fp_mods(src_a, FpMods::from_bits(raw, 7, 43));
        let op_b = self.apply_fp_mods(src_b, FpMods::from_bits(raw, 44, 6));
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
            MaxwellOpcode::FaddReg | MaxwellOpcode::FaddCbuf | MaxwellOpcode::FaddImm => {
                let form = match opcode {
                    MaxwellOpcode::FaddReg => SrcForm::Reg,
                    MaxwellOpcode::FaddCbuf => SrcForm::Cbuf,
                    _ => SrcForm::Imm20,
                };
                let b = self.read_src_f32(form, raw, off)?;
                self.lower_fadd(raw, b, guard, off)?;
            }
            MaxwellOpcode::Fswzadd => self.lower_fswzadd(raw, guard, off)?,
            MaxwellOpcode::FmulReg | MaxwellOpcode::FmulCbuf | MaxwellOpcode::FmulImm => {
                let form = match opcode {
                    MaxwellOpcode::FmulReg => SrcForm::Reg,
                    MaxwellOpcode::FmulCbuf => SrcForm::Cbuf,
                    _ => SrcForm::Imm20,
                };
                let b = self.read_src_f32(form, raw, off)?;
                self.lower_fmul(raw, b, guard, off)?;
            }
            MaxwellOpcode::FfmaReg | MaxwellOpcode::FfmaCr | MaxwellOpcode::FfmaImm => {
                let form = match opcode {
                    MaxwellOpcode::FfmaReg => SrcForm::Reg,
                    MaxwellOpcode::FfmaCr => SrcForm::Cbuf,
                    _ => SrcForm::Imm20,
                };
                let b = self.read_src_f32(form, raw, off)?;
                let c = self.read_f32(reg_field(raw, 39));
                self.lower_ffma(raw, b, c, guard, off)?;
            }
            MaxwellOpcode::FfmaRc => {
                let b = self.read_f32(reg_field(raw, 39));
                let c = self.read_src_f32(SrcForm::Cbuf, raw, off)?;
                self.lower_ffma(raw, b, c, guard, off)?;
            }
            MaxwellOpcode::FsetpReg | MaxwellOpcode::FsetpCbuf | MaxwellOpcode::FsetpImm => {
                let form = match opcode {
                    MaxwellOpcode::FsetpReg => SrcForm::Reg,
                    MaxwellOpcode::FsetpCbuf => SrcForm::Cbuf,
                    _ => SrcForm::Imm20,
                };
                let b = self.read_src_f32(form, raw, off)?;
                self.lower_fsetp(raw, b, guard, off)?;
            }
            MaxwellOpcode::Mufu => self.lower_mufu(raw, guard, off)?,
            MaxwellOpcode::FmnmxReg | MaxwellOpcode::FmnmxCbuf | MaxwellOpcode::FmnmxImm => {
                let form = match opcode {
                    MaxwellOpcode::FmnmxReg => SrcForm::Reg,
                    MaxwellOpcode::FmnmxCbuf => SrcForm::Cbuf,
                    _ => SrcForm::Imm20,
                };
                let b = self.read_src_f32(form, raw, off)?;
                self.lower_fmnmx(raw, b, guard, off)?;
            }
            MaxwellOpcode::I2fReg | MaxwellOpcode::I2fCbuf | MaxwellOpcode::I2fImm => {
                let form = match opcode {
                    MaxwellOpcode::I2fReg => SrcForm::Reg,
                    MaxwellOpcode::I2fCbuf => SrcForm::Cbuf,
                    _ => SrcForm::Imm20,
                };
                let src = self.read_src_u32(form, raw, off)?;
                self.lower_i2f(raw, src, guard, off)?;
            }
            MaxwellOpcode::F2iReg | MaxwellOpcode::F2iCbuf => {
                let form = if opcode == MaxwellOpcode::F2iReg {
                    SrcForm::Reg
                } else {
                    SrcForm::Cbuf
                };
                let src = self.read_src_f32(form, raw, off)?;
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

    fn lower_fswzadd(
        &mut self,
        raw: u64,
        guard: Option<ValueId>,
        offset: u32,
    ) -> Result<(), ShaderError> {
        if ((raw >> 47) & 1) != 0 {
            return Err(ShaderError::UnsupportedFeature {
                offset,
                detail: "FSWZADD CC not supported",
            });
        }
        if ((raw >> 39) & 3) != 0 {
            return Err(ShaderError::UnsupportedFeature {
                offset,
                detail: "FSWZADD non-default rounding not supported",
            });
        }
        let dest = reg_field(raw, 0);
        let mut src_a = self.read_f32(reg_field(raw, 8));
        let mut src_b = self.read_f32(reg_field(raw, 20));
        let ftz = ((raw >> 44) & 1) != 0;
        if ftz {
            src_a = self.flush_subnormal_f32(src_a);
            src_b = self.flush_subnormal_f32(src_b);
        }
        let swizzle_imm = u32::try_from((raw >> 28) & 0xFF).unwrap_or(0);
        let lane = self.emit(
            Some(IrType::U32),
            Inst::LoadSysVal(SysVal::SubgroupLocalInvocationId),
        );
        let c0 = self.const_u32(0);
        let c1 = self.const_u32(1);
        let c2 = self.const_u32(2);
        let c3 = self.const_u32(3);
        let lane_mod4 = self.emit(Some(IrType::U32), Inst::BitAnd(lane, c3));
        let shift = self.emit(Some(IrType::U32), Inst::Shl(lane_mod4, c1));
        let swz_val = self.const_u32(swizzle_imm);
        let shifted = self.emit(Some(IrType::U32), Inst::ShrU(swz_val, shift));
        let op = self.emit(Some(IrType::U32), Inst::BitAnd(shifted, c3));

        // lut_a = [-1.0, +1.0, -1.0, 0.0], lut_b = [-1.0, -1.0, +1.0, -1.0]
        let f_neg1 = self.const_f32(-1.0);
        let f_pos1 = self.const_f32(1.0);
        let f_zero = self.const_f32(0.0);
        let bit0_u = self.emit(Some(IrType::U32), Inst::BitAnd(op, c1));
        let bit0 = self.emit(
            Some(IrType::U1),
            Inst::CmpU32 {
                op: CmpOp::Ne,
                signed: false,
                lhs: bit0_u,
                rhs: c0,
            },
        );
        let bit1_u = self.emit(Some(IrType::U32), Inst::BitAnd(op, c2));
        let bit1 = self.emit(
            Some(IrType::U1),
            Inst::CmpU32 {
                op: CmpOp::Ne,
                signed: false,
                lhs: bit1_u,
                rhs: c0,
            },
        );
        let lo_a = self.emit(
            Some(IrType::F32),
            Inst::Select {
                cond: bit0,
                if_true: f_pos1,
                if_false: f_neg1,
                ty: IrType::F32,
            },
        );
        let hi_a = self.emit(
            Some(IrType::F32),
            Inst::Select {
                cond: bit0,
                if_true: f_zero,
                if_false: f_neg1,
                ty: IrType::F32,
            },
        );
        let mod_a = self.emit(
            Some(IrType::F32),
            Inst::Select {
                cond: bit1,
                if_true: hi_a,
                if_false: lo_a,
                ty: IrType::F32,
            },
        );
        let is_op2 = self.emit(
            Some(IrType::U1),
            Inst::CmpU32 {
                op: CmpOp::Eq,
                signed: false,
                lhs: op,
                rhs: c2,
            },
        );
        let mod_b = self.emit(
            Some(IrType::F32),
            Inst::Select {
                cond: is_op2,
                if_true: f_pos1,
                if_false: f_neg1,
                ty: IrType::F32,
            },
        );
        let term_a = self.emit(Some(IrType::F32), Inst::FMul(src_a, mod_a));
        let term_b = self.emit(Some(IrType::F32), Inst::FMul(src_b, mod_b));
        let mut res = self.emit(Some(IrType::F32), Inst::FAdd(term_a, term_b));
        if ftz {
            res = self.flush_subnormal_f32(res);
        }
        self.write_f32(dest, res, guard);
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use crate::contract::{ShaderError, TranslateConfig};
    use crate::frontend::maxwell::{lower_maxwell, pack_bundles};
    use crate::header::MaxwellHeader;
    use crate::ir::{Inst, SysVal};

    const PT: u64 = 7 << 16;
    const EXIT: u64 = (0xE300u64 << 48) | PT | 0x0F;

    fn lower_fs(insns: &[u64]) -> Result<Vec<Inst>, ShaderError> {
        let hdr =
            MaxwellHeader::parse(&MaxwellHeader::synthetic_fragment(&[], 0xF, false)).unwrap();
        let out = lower_maxwell(&hdr, &pack_bundles(insns), &TranslateConfig::default())?;
        Ok(out
            .program
            .blocks
            .into_iter()
            .flat_map(|b| b.insts.into_iter().map(|n| n.inst))
            .collect())
    }

    #[test]
    fn fswzadd_emits_subgroup_lane_lut_ftz_and_fail_closed() {
        // FSWZADD R0, R1, R2, [0xE4] (lanes 0..3 -> ops 0, 1, 2, 3)
        let fswz_base = (0x50F8u64 << 48) | (0xE4u64 << 28) | (2u64 << 20) | PT | (1u64 << 8);
        let insts = lower_fs(&[fswz_base, EXIT]).unwrap();
        assert!(insts.contains(&Inst::LoadSysVal(SysVal::SubgroupLocalInvocationId)));
        assert!(insts.contains(&Inst::ConstU32(0xE4)));
        assert!(insts.contains(&Inst::ConstF32((-1.0_f32).to_bits())));
        assert!(insts.contains(&Inst::ConstF32(1.0_f32.to_bits())));
        assert!(insts.contains(&Inst::ConstF32(0.0_f32.to_bits())));
        assert_eq!(
            insts
                .iter()
                .filter(|i| matches!(i, Inst::FMul(_, _)))
                .count(),
            2
        );
        assert_eq!(
            insts
                .iter()
                .filter(|i| matches!(i, Inst::FAdd(_, _)))
                .count(),
            1
        );
        assert!(!insts.contains(&Inst::ConstU32(0x0080_0000)));

        // FTZ (bit 44) flushes inputs and output (3 subnormal threshold compares).
        let ftz_insts = lower_fs(&[fswz_base | (1u64 << 44), EXIT]).unwrap();
        assert_eq!(
            ftz_insts
                .iter()
                .filter(|i| matches!(i, Inst::ConstU32(0x0080_0000)))
                .count(),
            3
        );

        // CC (bit 47) and non-default rounding ([40:39] != 0) fail closed.
        assert!(matches!(
            lower_fs(&[fswz_base | (1u64 << 47), EXIT]),
            Err(ShaderError::UnsupportedFeature { .. })
        ));
        assert!(matches!(
            lower_fs(&[fswz_base | (1u64 << 39), EXIT]),
            Err(ShaderError::UnsupportedFeature { .. })
        ));
    }
}
