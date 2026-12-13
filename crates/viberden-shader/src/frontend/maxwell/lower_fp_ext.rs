//! Maxwell `SM_53` extended FP32 lowering (`FSET`, `FCMP`, `FADD32I`, `FMUL32I`, `FFMA32I`, `RRO`).
//!
//! Bitfields verified against `Vibeden/src/shader_recompiler/frontend/maxwell/translate/impl/`.

use crate::contract::ShaderError;
use crate::frontend::maxwell::decode::MaxwellOpcode;
use crate::frontend::maxwell::lower::{LowerCtx, reg_field};
use crate::ir::{Inst, IrType, ValueId};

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
        let mut op_a = self.apply_fp_mods(src_a, ((raw >> 54) & 1) != 0, ((raw >> 43) & 1) != 0);
        let mut op_b = self.apply_fp_mods(src_b, ((raw >> 44) & 1) != 0, ((raw >> 53) & 1) != 0);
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
        let src_b = self.read_imm32_f32(raw);
        let op_a = self.apply_fp_mods(src_a, ((raw >> 54) & 1) != 0, ((raw >> 56) & 1) != 0);
        let op_b = self.apply_fp_mods(src_b, ((raw >> 57) & 1) != 0, ((raw >> 53) & 1) != 0);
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
        let op_b = self.read_imm32_f32(raw);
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
        let src_b = self.read_imm32_f32(raw);
        let src_c = self.read_f32(dest);
        let op_a = self.apply_fp_mods(src_a, false, ((raw >> 56) & 1) != 0);
        let op_c = self.apply_fp_mods(src_c, false, ((raw >> 57) & 1) != 0);
        let fmz = (raw >> 53) & 3;
        let sat = ((raw >> 55) & 1) != 0;
        self.lower_ffma_core(dest, (op_a, src_b, op_c), fmz, sat, guard, offset)
    }

    fn lower_rro(&mut self, raw: u64, src: ValueId, guard: Option<ValueId>) {
        let dest = reg_field(raw, 0);
        let res = self.apply_fp_mods(src, ((raw >> 49) & 1) != 0, ((raw >> 45) & 1) != 0);
        self.write_f32(dest, res, guard);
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

        // FSET fail-closed: cc(47), bop=3, NaN/NUM cmp=7.
        for bad in [
            fset_cbuf | (1u64 << 47),
            fset_cbuf | (3u64 << 45),
            (0x4800u64 << 48) | (7u64 << 48) | (7u64 << 39) | PT,
        ] {
            assert!(matches!(
                lower_fs(&[bad, EXIT]),
                Err(ShaderError::UnsupportedFeature { .. })
            ));
        }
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
}
