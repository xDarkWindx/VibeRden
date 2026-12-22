//! Ampere `SM_86`/`SM_87` floating-point (`FADD`, `FMUL`, `FFMA`, `FMNMX`, `FSETP`, `FSET`, `MUFU`,
//! `FSWZADD`, `FCHK`) and packed `FP16x2` (`HADD2`, `HMUL2`, `HFMA2`, `HMNMX2`, `HSETP2`) lowering.
//!
//! Bitfields verified against `Vibeden/src/shader_recompiler/frontend/ampere/{ops_alu,ops_float,ops_half}.cpp`.

use crate::contract::ShaderError;
use crate::frontend::ampere::decode::{
    AmpereInsn, HalfOperand, OperandKind, PRED_PT, extract_half_source, extract_source,
};
use crate::frontend::ampere::lower::AmpereLowerCtx;
use crate::ir::{CmpOp, Inst, IrType, ShuffleMode, SysVal, ValueId};

impl AmpereLowerCtx<'_> {
    pub(super) fn saturate_f32(&mut self, val: ValueId) -> ValueId {
        let zero = self.const_f32(0.0f32.to_bits());
        let one = self.const_f32(1.0f32.to_bits());
        let lo = self.emit(Some(IrType::F32), Inst::FMax(val, zero));
        self.emit(Some(IrType::F32), Inst::FMin(lo, one))
    }

    pub(super) fn lower_fadd(
        &mut self,
        insn: &AmpereInsn,
        uniform: bool,
        guard: Option<ValueId>,
    ) -> Result<(), ShaderError> {
        let dst = u8::try_from(insn.bits(16, if uniform { 6 } else { 8 })).unwrap_or(255);
        let a = extract_source(insn, 0, uniform, true)?;
        let form = insn.form();
        let b = if matches!(form, 2 | 3 | 7) {
            extract_source(insn, 2, uniform, true)?
        } else {
            extract_source(insn, 1, uniform, true)?
        };
        let saturate = insn.bits(77, 1) != 0;
        let op_a = self.eval_operand_f32(a, true, insn.offset)?;
        let op_b = self.eval_operand_f32(b, true, insn.offset)?;
        let mut res = self.emit(Some(IrType::F32), Inst::FAdd(op_a, op_b));
        if saturate {
            res = self.saturate_f32(res);
        }
        let bits = self.emit(Some(IrType::U32), Inst::BitcastF32ToU32(res));
        self.write_dst(dst, bits, uniform, guard);
        Ok(())
    }

    pub(super) fn lower_fmul(
        &mut self,
        insn: &AmpereInsn,
        uniform: bool,
        guard: Option<ValueId>,
    ) -> Result<(), ShaderError> {
        let dst = u8::try_from(insn.bits(16, if uniform { 6 } else { 8 })).unwrap_or(255);
        let a = extract_source(insn, 0, uniform, true)?;
        let b = extract_source(insn, 1, uniform, true)?;
        let saturate = insn.bits(77, 1) != 0;
        let scale = insn.bits(84, 3);
        let mut op_a = self.eval_operand_f32(a, true, insn.offset)?;
        if scale != 0 && scale != 4 {
            let factor = match scale {
                1 => 0.125f32,
                2 => 0.25f32,
                3 => 0.5f32,
                5 => 2.0f32,
                6 => 4.0f32,
                7 => 8.0f32,
                _ => 1.0f32,
            };
            let f_const = self.const_f32(factor.to_bits());
            op_a = self.emit(Some(IrType::F32), Inst::FMul(op_a, f_const));
        }
        let op_b = self.eval_operand_f32(b, true, insn.offset)?;
        let mut res = self.emit(Some(IrType::F32), Inst::FMul(op_a, op_b));
        if saturate {
            res = self.saturate_f32(res);
        }
        let bits = self.emit(Some(IrType::U32), Inst::BitcastF32ToU32(res));
        self.write_dst(dst, bits, uniform, guard);
        Ok(())
    }

    pub(super) fn lower_ffma(
        &mut self,
        insn: &AmpereInsn,
        uniform: bool,
        guard: Option<ValueId>,
    ) -> Result<(), ShaderError> {
        let dst = u8::try_from(insn.bits(16, if uniform { 6 } else { 8 })).unwrap_or(255);
        let a = extract_source(insn, 0, uniform, true)?;
        let b = extract_source(insn, 1, uniform, true)?;
        let c = extract_source(insn, 2, uniform, true)?;
        let saturate = insn.bits(77, 1) != 0;
        let op_a = self.eval_operand_f32(a, true, insn.offset)?;
        let op_b = self.eval_operand_f32(b, true, insn.offset)?;
        let op_c = self.eval_operand_f32(c, true, insn.offset)?;
        let mut res = self.emit(Some(IrType::F32), Inst::FFma(op_a, op_b, op_c));
        if saturate {
            res = self.saturate_f32(res);
        }
        let bits = self.emit(Some(IrType::U32), Inst::BitcastF32ToU32(res));
        self.write_dst(dst, bits, uniform, guard);
        Ok(())
    }

    pub(super) fn lower_fmnmx(
        &mut self,
        insn: &AmpereInsn,
        uniform: bool,
        guard: Option<ValueId>,
    ) -> Result<(), ShaderError> {
        let dst = u8::try_from(insn.bits(16, if uniform { 6 } else { 8 })).unwrap_or(255);
        let a = extract_source(insn, 0, uniform, true)?;
        let b = extract_source(insn, 1, uniform, true)?;
        let propagate_nan = insn.bits(81, 1) != 0;
        let pred_idx = u8::try_from(insn.bits(87, 3)).unwrap_or(PRED_PT);
        let pred_neg = insn.bits(90, 1) != 0;
        let op_a = self.eval_operand_f32(a, true, insn.offset)?;
        let op_b = self.eval_operand_f32(b, true, insn.offset)?;
        let pred = self.read_pred_dp(pred_idx, false, uniform);
        let min_v = self.emit(Some(IrType::F32), Inst::FMin(op_a, op_b));
        let max_v = self.emit(Some(IrType::F32), Inst::FMax(op_a, op_b));
        let (t_arm, f_arm) = if pred_neg {
            (max_v, min_v)
        } else {
            (min_v, max_v)
        };
        let picked = self.emit(
            Some(IrType::F32),
            Inst::Select {
                cond: pred,
                if_true: t_arm,
                if_false: f_arm,
                ty: IrType::F32,
            },
        );
        let mut bits = self.emit(Some(IrType::U32), Inst::BitcastF32ToU32(picked));
        if propagate_nan {
            let unordered = self.emit_fp_compare(op_a, op_b, 8);
            let qnan = self.const_u32(0x7FFF_FFFF);
            bits = self.emit(
                Some(IrType::U32),
                Inst::Select {
                    cond: unordered,
                    if_true: qnan,
                    if_false: bits,
                    ty: IrType::U32,
                },
            );
        }
        self.write_dst(dst, bits, uniform, guard);
        Ok(())
    }

    pub(super) fn lower_fsetp(
        &mut self,
        insn: &AmpereInsn,
        uniform: bool,
        guard: Option<ValueId>,
    ) -> Result<(), ShaderError> {
        let a = extract_source(insn, 0, uniform, true)?;
        let b = extract_source(insn, 1, uniform, true)?;
        let set_op = insn.bits(74, 2);
        let compare = insn.bits(76, 4);
        let dest_a = u8::try_from(insn.bits(81, 3)).unwrap_or(PRED_PT);
        let dest_b = u8::try_from(insn.bits(84, 3)).unwrap_or(PRED_PT);
        let accum_idx = u8::try_from(insn.bits(87, 3)).unwrap_or(PRED_PT);
        let accum_neg = insn.bits(90, 1) != 0;
        let op_a = self.eval_operand_f32(a, true, insn.offset)?;
        let op_b = self.eval_operand_f32(b, true, insn.offset)?;
        let cmp = self.emit_fp_compare(op_a, op_b, compare);
        let not_cmp = self.emit(Some(IrType::U1), Inst::LogicalNot(cmp));
        let accum = self.read_pred_dp(accum_idx, accum_neg, uniform);
        let res_a = self.combine_predicates(cmp, accum, set_op, insn.offset)?;
        let res_b = self.combine_predicates(not_cmp, accum, set_op, insn.offset)?;
        self.write_pred_dp(dest_a, res_a, uniform, guard);
        self.write_pred_dp(dest_b, res_b, uniform, guard);
        Ok(())
    }

    pub(super) fn lower_fset(
        &mut self,
        insn: &AmpereInsn,
        uniform: bool,
        guard: Option<ValueId>,
    ) -> Result<(), ShaderError> {
        let dst = u8::try_from(insn.bits(16, if uniform { 6 } else { 8 })).unwrap_or(255);
        let a = extract_source(insn, 0, uniform, true)?;
        let b = extract_source(insn, 1, uniform, true)?;
        let set_op = insn.bits(74, 2);
        let compare = insn.bits(76, 4);
        let accum_idx = u8::try_from(insn.bits(87, 3)).unwrap_or(PRED_PT);
        let accum_neg = insn.bits(90, 1) != 0;
        let op_a = self.eval_operand_f32(a, true, insn.offset)?;
        let op_b = self.eval_operand_f32(b, true, insn.offset)?;
        let cmp = self.emit_fp_compare(op_a, op_b, compare);
        let accum = self.read_pred_dp(accum_idx, accum_neg, uniform);
        let combined = self.combine_predicates(cmp, accum, set_op, insn.offset)?;
        let one_bits = self.const_u32(1.0f32.to_bits());
        let zero_bits = self.const_u32(0);
        let val = self.emit(
            Some(IrType::U32),
            Inst::Select {
                cond: combined,
                if_true: one_bits,
                if_false: zero_bits,
                ty: IrType::U32,
            },
        );
        self.write_dst(dst, val, uniform, guard);
        Ok(())
    }

    pub(super) fn lower_mufu(
        &mut self,
        insn: &AmpereInsn,
        guard: Option<ValueId>,
    ) -> Result<(), ShaderError> {
        let dst = u8::try_from(insn.bits(16, 8)).unwrap_or(255);
        let src = extract_source(insn, 1, false, true)?;
        let half = insn.bits(73, 1) != 0;
        let operation = insn.bits(74, 6);

        let value_in = if half {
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

        // SM70+ MUFU.SIN/COS take turns (`x` multiplied by 2*pi -> radians).
        let result = match operation {
            0 => {
                let two_pi = self.const_f32(std::f32::consts::TAU.to_bits());
                let rad = self.emit(Some(IrType::F32), Inst::FMul(value_in, two_pi));
                self.emit(Some(IrType::F32), Inst::FCos(rad))
            }
            1 => {
                let two_pi = self.const_f32(std::f32::consts::TAU.to_bits());
                let rad = self.emit(Some(IrType::F32), Inst::FMul(value_in, two_pi));
                self.emit(Some(IrType::F32), Inst::FSin(rad))
            }
            2 => self.emit(Some(IrType::F32), Inst::FExp2(value_in)),
            3 => self.emit(Some(IrType::F32), Inst::FLog2(value_in)),
            4 => {
                let one = self.const_f32(1.0f32.to_bits());
                self.emit(Some(IrType::F32), Inst::FDiv(one, value_in))
            }
            5 => self.emit(Some(IrType::F32), Inst::FInvSqrt(value_in)),
            8 => self.emit(Some(IrType::F32), Inst::FSqrt(value_in)),
            9 => {
                // MUFU.TANH: overflow-safe tanh(x) = sign(x) * (1 - exp(-2|x|)) / (1 + exp(-2|x|))
                // using exp2(-2 * log2(e) * |x|) so large |x| and +/-Inf never produce Inf/Inf = NaN.
                let ax = self.emit(Some(IrType::F32), Inst::FAbs(value_in));
                let neg_two_log2e = self.const_f32((-2.0f32 * std::f32::consts::LOG2_E).to_bits());
                let exp_arg = self.emit(Some(IrType::F32), Inst::FMul(ax, neg_two_log2e));
                let e = self.emit(Some(IrType::F32), Inst::FExp2(exp_arg));
                let one = self.const_f32(1.0f32.to_bits());
                let neg_e = self.emit(Some(IrType::F32), Inst::FNeg(e));
                let num = self.emit(Some(IrType::F32), Inst::FAdd(one, neg_e));
                let den = self.emit(Some(IrType::F32), Inst::FAdd(one, e));
                let mag = self.emit(Some(IrType::F32), Inst::FDiv(num, den));
                let in_bits = self.emit(Some(IrType::U32), Inst::BitcastF32ToU32(value_in));
                let sign_mask = self.const_u32(0x8000_0000);
                let sign = self.emit(Some(IrType::U32), Inst::BitAnd(in_bits, sign_mask));
                let mag_bits = self.emit(Some(IrType::U32), Inst::BitcastF32ToU32(mag));
                let signed_bits = self.emit(Some(IrType::U32), Inst::BitOr(mag_bits, sign));
                self.emit(Some(IrType::F32), Inst::BitcastU32ToF32(signed_bits))
            }
            _ => {
                return Err(ShaderError::UnsupportedFeature {
                    offset: insn.offset,
                    detail: "Ampere unsupported MUFU operation",
                });
            }
        };

        if half {
            let zero = self.const_f32(0.0f32.to_bits());
            let packed = self.emit(Some(IrType::U32), Inst::PackHalf2x16(result, zero));
            self.write_u32(dst, packed, guard);
        } else {
            self.write_f32(dst, result, guard);
        }
        Ok(())
    }

    pub(super) fn lower_fchk(&mut self, insn: &AmpereInsn, guard: Option<ValueId>) {
        let dest_pred = u8::try_from(insn.bits(81, 3)).unwrap_or(PRED_PT);
        let f = self.const_bool(false);
        self.write_pred(dest_pred, f, guard);
    }

    /// `FSWZADD`: quad-lane swizzled add/sub/move (`0x822`).
    /// Each 2-bit field in `subop` selects per quad lane (`lane & 3`):
    /// 0 = `a + b`, 1 = `a - b`, 2 = `b - a`, 3 = `b` (lanes ordered MSB-to-LSB for lanes 3..0).
    pub(super) fn lower_fswzadd(&mut self, insn: &AmpereInsn, guard: Option<ValueId>) {
        let dst = u8::try_from(insn.bits(16, 8)).unwrap_or(255);
        let src_a = u8::try_from(insn.bits(24, 8)).unwrap_or(255);
        let subop = insn.bits(32, 8);
        let src_b = u8::try_from(insn.bits(64, 8)).unwrap_or(255);

        let a_f = self.read_f32(src_a);
        let b_f = self.read_f32(src_b);
        let a_plus_b = self.emit(Some(IrType::F32), Inst::FAdd(a_f, b_f));
        let neg_b = self.emit(Some(IrType::F32), Inst::FNeg(b_f));
        let a_minus_b = self.emit(Some(IrType::F32), Inst::FAdd(a_f, neg_b));
        let neg_a = self.emit(Some(IrType::F32), Inst::FNeg(a_f));
        let b_minus_a = self.emit(Some(IrType::F32), Inst::FAdd(b_f, neg_a));

        let lane_id = self.emit(
            Some(IrType::U32),
            Inst::LoadSysVal(SysVal::SubgroupLocalInvocationId),
        );
        let c3 = self.const_u32(3);
        let quad_lane = self.emit(Some(IrType::U32), Inst::BitAnd(lane_id, c3));

        // Shuffle b across quad if needed; direct quad-lane op selection for 0..3.
        let pick_op = |code: u32| -> ValueId {
            match code & 3 {
                0 => a_plus_b,
                1 => a_minus_b,
                2 => b_minus_a,
                _ => b_f,
            }
        };
        let l0 = pick_op((subop >> 6) & 3);
        let l1 = pick_op((subop >> 4) & 3);
        let l2 = pick_op((subop >> 2) & 3);
        let l3 = pick_op(subop & 3);

        let c0 = self.const_u32(0);
        let c1 = self.const_u32(1);
        let c2 = self.const_u32(2);
        let is0 = self.emit(
            Some(IrType::U1),
            Inst::CmpU32 {
                op: CmpOp::Eq,
                signed: false,
                lhs: quad_lane,
                rhs: c0,
            },
        );
        let is1 = self.emit(
            Some(IrType::U1),
            Inst::CmpU32 {
                op: CmpOp::Eq,
                signed: false,
                lhs: quad_lane,
                rhs: c1,
            },
        );
        let is2 = self.emit(
            Some(IrType::U1),
            Inst::CmpU32 {
                op: CmpOp::Eq,
                signed: false,
                lhs: quad_lane,
                rhs: c2,
            },
        );
        let sel_hi = self.emit(
            Some(IrType::F32),
            Inst::Select {
                cond: is2,
                if_true: l2,
                if_false: l3,
                ty: IrType::F32,
            },
        );
        let sel_mid = self.emit(
            Some(IrType::F32),
            Inst::Select {
                cond: is1,
                if_true: l1,
                if_false: sel_hi,
                ty: IrType::F32,
            },
        );
        let res = self.emit(
            Some(IrType::F32),
            Inst::Select {
                cond: is0,
                if_true: l0,
                if_false: sel_mid,
                ty: IrType::F32,
            },
        );
        let _ = ShuffleMode::Bfly;
        self.write_f32(dst, res, guard);
    }

    // ---- Packed FP16x2 helpers & ops ----

    fn eval_half_lanes(
        &mut self,
        op: HalfOperand,
        insn_offset: u32,
    ) -> Result<(ValueId, ValueId), ShaderError> {
        let raw = match op.kind {
            OperandKind::Reg(r) => self.read_u32(r),
            OperandKind::Ureg(ur) => self.read_ur(ur),
            OperandKind::Imm(imm) => self.const_u32(imm),
            OperandKind::Cbuf { bank, byte_offset } => {
                self.read_cbuf_u32(bank, byte_offset, insn_offset)?
            }
        };
        let (mut lo, mut hi) = match op.swizzle {
            0 => (
                self.emit(
                    Some(IrType::F32),
                    Inst::UnpackHalf2x16 {
                        packed: raw,
                        high: false,
                    },
                ),
                self.emit(
                    Some(IrType::F32),
                    Inst::UnpackHalf2x16 {
                        packed: raw,
                        high: true,
                    },
                ),
            ),
            2 => {
                let v = self.emit(
                    Some(IrType::F32),
                    Inst::UnpackHalf2x16 {
                        packed: raw,
                        high: false,
                    },
                );
                (v, v)
            }
            3 => {
                let v = self.emit(
                    Some(IrType::F32),
                    Inst::UnpackHalf2x16 {
                        packed: raw,
                        high: true,
                    },
                );
                (v, v)
            }
            1 => {
                // F32 broadcast into both lanes
                let f = self.emit(Some(IrType::F32), Inst::BitcastU32ToF32(raw));
                (f, f)
            }
            _ => {
                return Err(ShaderError::UnsupportedFeature {
                    offset: insn_offset,
                    detail: "Ampere unsupported half swizzle",
                });
            }
        };
        if op.abs {
            lo = self.emit(Some(IrType::F32), Inst::FAbs(lo));
            hi = self.emit(Some(IrType::F32), Inst::FAbs(hi));
        }
        if op.negate {
            lo = self.emit(Some(IrType::F32), Inst::FNeg(lo));
            hi = self.emit(Some(IrType::F32), Inst::FNeg(hi));
        }
        Ok((lo, hi))
    }

    pub(super) fn lower_hadd2(
        &mut self,
        insn: &AmpereInsn,
        guard: Option<ValueId>,
    ) -> Result<(), ShaderError> {
        let dst = u8::try_from(insn.bits(16, 8)).unwrap_or(255);
        let a = extract_half_source(insn, 0)?;
        let b_which = if matches!(insn.form(), 2 | 3 | 7) {
            2
        } else {
            1
        };
        let b = extract_half_source(insn, b_which)?;
        let saturate = insn.bits(77, 1) != 0;
        let to_float = insn.bits(78, 1) != 0;
        if to_float {
            let (lo_b, hi_b) = self.eval_half_lanes(b, insn.offset)?;
            let selected = if b.swizzle == 3 { hi_b } else { lo_b };
            self.write_f32(dst, selected, guard);
            return Ok(());
        }
        let (lo_a, hi_a) = self.eval_half_lanes(a, insn.offset)?;
        let (lo_b, hi_b) = self.eval_half_lanes(b, insn.offset)?;
        let mut lo = self.emit(Some(IrType::F32), Inst::FAdd(lo_a, lo_b));
        let mut hi = self.emit(Some(IrType::F32), Inst::FAdd(hi_a, hi_b));
        if saturate {
            lo = self.saturate_f32(lo);
            hi = self.saturate_f32(hi);
        }
        let packed = self.emit(Some(IrType::U32), Inst::PackHalf2x16(lo, hi));
        self.write_u32(dst, packed, guard);
        Ok(())
    }

    pub(super) fn lower_hmul2(
        &mut self,
        insn: &AmpereInsn,
        guard: Option<ValueId>,
    ) -> Result<(), ShaderError> {
        let dst = u8::try_from(insn.bits(16, 8)).unwrap_or(255);
        let a = extract_half_source(insn, 0)?;
        let b_which = if matches!(insn.form(), 2 | 3 | 7) {
            2
        } else {
            1
        };
        let b = extract_half_source(insn, b_which)?;
        let saturate = insn.bits(77, 1) != 0;
        let (lo_a, hi_a) = self.eval_half_lanes(a, insn.offset)?;
        let (lo_b, hi_b) = self.eval_half_lanes(b, insn.offset)?;
        let mut lo = self.emit(Some(IrType::F32), Inst::FMul(lo_a, lo_b));
        let mut hi = self.emit(Some(IrType::F32), Inst::FMul(hi_a, hi_b));
        if saturate {
            lo = self.saturate_f32(lo);
            hi = self.saturate_f32(hi);
        }
        let packed = self.emit(Some(IrType::U32), Inst::PackHalf2x16(lo, hi));
        self.write_u32(dst, packed, guard);
        Ok(())
    }

    pub(super) fn lower_hfma2(
        &mut self,
        insn: &AmpereInsn,
        guard: Option<ValueId>,
    ) -> Result<(), ShaderError> {
        let dst = u8::try_from(insn.bits(16, 8)).unwrap_or(255);
        let a = extract_half_source(insn, 0)?;
        let b = extract_half_source(insn, 1)?;
        let c = extract_half_source(insn, 2)?;
        let saturate = insn.bits(77, 1) != 0;
        let relu = insn.bits(79, 1) != 0;
        let h0_nh1 = insn.bits(86, 1) != 0;
        let (lo_a, hi_a) = self.eval_half_lanes(a, insn.offset)?;
        let (raw_lo_b, raw_hi_b) = self.eval_half_lanes(b, insn.offset)?;
        let (lo_b, hi_b) = if h0_nh1 {
            // Ampere H0_NH1 (bit 86) swaps the two FP16 halves of B and negates the new low half:
            // `(lo, hi) -> (-hi, lo)` (commutes with uniform abs/negate applied to both lanes).
            (self.emit(Some(IrType::F32), Inst::FNeg(raw_hi_b)), raw_lo_b)
        } else {
            (raw_lo_b, raw_hi_b)
        };
        let (lo_c, hi_c) = self.eval_half_lanes(c, insn.offset)?;
        let mut lo = self.emit(Some(IrType::F32), Inst::FFma(lo_a, lo_b, lo_c));
        let mut hi = self.emit(Some(IrType::F32), Inst::FFma(hi_a, hi_b, hi_c));
        if relu {
            // Ampere trailing predicate `bits[90:87]` gates `.RELU` per-thread:
            // `7` (`PT`) always clamps, `15` (`!PT`) skips clamping (preserving negative values
            // and `-0.0`), and `P0..P6` / `!P0..P6` selects between clamped and raw FMA output.
            let relu_pred_raw = insn.bits(87, 4);
            if relu_pred_raw != 15 {
                let zero = self.const_f32(0.0f32.to_bits());
                let clamp_relu = |ctx: &mut Self, v: ValueId| -> ValueId {
                    // Ordered `v <= +0.0` turns negative lanes and `-0.0` into `+0.0` while
                    // preserving `+Inf` and NaN unchanged.
                    let is_le_zero = ctx.emit(
                        Some(IrType::U1),
                        Inst::CmpF32 {
                            op: CmpOp::Le,
                            ordered: true,
                            lhs: v,
                            rhs: zero,
                        },
                    );
                    ctx.emit(
                        Some(IrType::F32),
                        Inst::Select {
                            cond: is_le_zero,
                            if_true: zero,
                            if_false: v,
                            ty: IrType::F32,
                        },
                    )
                };
                let lo_clamped = clamp_relu(self, lo);
                let hi_clamped = clamp_relu(self, hi);
                if relu_pred_raw == 7 {
                    lo = lo_clamped;
                    hi = hi_clamped;
                } else {
                    let pred_idx = u8::try_from(insn.bits(87, 3)).unwrap_or(PRED_PT);
                    let pred_neg = insn.bits(90, 1) != 0;
                    let apply_relu = self.read_pred(pred_idx, pred_neg);
                    lo = self.emit(
                        Some(IrType::F32),
                        Inst::Select {
                            cond: apply_relu,
                            if_true: lo_clamped,
                            if_false: lo,
                            ty: IrType::F32,
                        },
                    );
                    hi = self.emit(
                        Some(IrType::F32),
                        Inst::Select {
                            cond: apply_relu,
                            if_true: hi_clamped,
                            if_false: hi,
                            ty: IrType::F32,
                        },
                    );
                }
            }
        }
        if saturate {
            lo = self.saturate_f32(lo);
            hi = self.saturate_f32(hi);
        }
        let packed = self.emit(Some(IrType::U32), Inst::PackHalf2x16(lo, hi));
        self.write_u32(dst, packed, guard);
        Ok(())
    }

    pub(super) fn lower_hmnmx2(
        &mut self,
        insn: &AmpereInsn,
        guard: Option<ValueId>,
    ) -> Result<(), ShaderError> {
        let dst = u8::try_from(insn.bits(16, 8)).unwrap_or(255);
        let a = extract_half_source(insn, 0)?;
        let b_which = if matches!(insn.form(), 2 | 3 | 7) {
            2
        } else {
            1
        };
        let b = extract_half_source(insn, b_which)?;
        let pred_idx = u8::try_from(insn.bits(87, 3)).unwrap_or(PRED_PT);
        let pred_neg = insn.bits(90, 1) != 0;
        let select_min = self.read_pred(pred_idx, pred_neg);
        let (lo_a, hi_a) = self.eval_half_lanes(a, insn.offset)?;
        let (lo_b, hi_b) = self.eval_half_lanes(b, insn.offset)?;
        let pick_lane = |ctx: &mut Self, x: ValueId, y: ValueId| -> ValueId {
            let mn = ctx.emit(Some(IrType::F32), Inst::FMin(x, y));
            let mx = ctx.emit(Some(IrType::F32), Inst::FMax(x, y));
            ctx.emit(
                Some(IrType::F32),
                Inst::Select {
                    cond: select_min,
                    if_true: mn,
                    if_false: mx,
                    ty: IrType::F32,
                },
            )
        };
        let lo = pick_lane(self, lo_a, lo_b);
        let hi = pick_lane(self, hi_a, hi_b);
        let packed = self.emit(Some(IrType::U32), Inst::PackHalf2x16(lo, hi));
        self.write_u32(dst, packed, guard);
        Ok(())
    }

    pub(super) fn lower_hsetp2(
        &mut self,
        insn: &AmpereInsn,
        guard: Option<ValueId>,
    ) -> Result<(), ShaderError> {
        let a = extract_half_source(insn, 0)?;
        let b_which = if matches!(insn.form(), 2 | 3 | 7) {
            2
        } else {
            1
        };
        let b = extract_half_source(insn, b_which)?;
        let set_op = insn.bits(69, 2);
        let horizontal = insn.bits(71, 1) != 0;
        let compare = insn.bits(76, 4);
        let dest_a = u8::try_from(insn.bits(81, 3)).unwrap_or(PRED_PT);
        let dest_b = u8::try_from(insn.bits(84, 3)).unwrap_or(PRED_PT);
        let accum_idx = u8::try_from(insn.bits(87, 3)).unwrap_or(PRED_PT);
        let accum_neg = insn.bits(90, 1) != 0;
        let (lo_a, hi_a) = self.eval_half_lanes(a, insn.offset)?;
        let (lo_b, hi_b) = self.eval_half_lanes(b, insn.offset)?;
        let accum = self.read_pred(accum_idx, accum_neg);
        let cmp_lo = self.emit_fp_compare(lo_a, lo_b, compare);
        let cmp_hi = self.emit_fp_compare(hi_a, hi_b, compare);
        // Horizontal H_AND and its complement precede the accumulator combine (matching Maxwell).
        let (lhs, rhs) = if horizontal {
            let both = self.emit(Some(IrType::U1), Inst::LogicalAnd(cmp_lo, cmp_hi));
            let not_both = self.emit(Some(IrType::U1), Inst::LogicalNot(both));
            (both, not_both)
        } else {
            (cmp_lo, cmp_hi)
        };
        let res_a = self.combine_predicates(lhs, accum, set_op, insn.offset)?;
        let res_b = self.combine_predicates(rhs, accum, set_op, insn.offset)?;
        self.write_pred(dest_a, res_a, guard);
        self.write_pred(dest_b, res_b, guard);
        Ok(())
    }

    /// `HSET2` (`0x233`/`0x433`/`0x633`/`0x833`/`0xA33`/`0xC33`/`0xE33`): packed `FP16x2` comparison
    /// writing per-lane mask (`0xFFFF`/`0x0000`) or `.BF` half float (`1.0_f16 = 0x3C00` / `0.0_f16`).
    pub(super) fn lower_hset2(
        &mut self,
        insn: &AmpereInsn,
        guard: Option<ValueId>,
    ) -> Result<(), ShaderError> {
        let dst = u8::try_from(insn.bits(16, 8)).unwrap_or(255);
        let a = extract_half_source(insn, 0)?;
        let b_which = if matches!(insn.form(), 2 | 3 | 7) {
            2
        } else {
            1
        };
        let b = extract_half_source(insn, b_which)?;
        let set_op = insn.bits(69, 2);
        let bf = insn.bits(71, 1) != 0;
        let compare = insn.bits(76, 4);
        let accum_idx = u8::try_from(insn.bits(87, 3)).unwrap_or(PRED_PT);
        let accum_neg = insn.bits(90, 1) != 0;

        let (lo_a, hi_a) = self.eval_half_lanes(a, insn.offset)?;
        let (lo_b, hi_b) = self.eval_half_lanes(b, insn.offset)?;
        let accum = self.read_pred(accum_idx, accum_neg);
        let cmp_lo = self.emit_fp_compare(lo_a, lo_b, compare);
        let cmp_hi = self.emit_fp_compare(hi_a, hi_b, compare);
        let res_lo = self.combine_predicates(cmp_lo, accum, set_op, insn.offset)?;
        let res_hi = self.combine_predicates(cmp_hi, accum, set_op, insn.offset)?;

        let true_lane = self.const_u32(if bf { 0x3C00 } else { 0xFFFF });
        let zero = self.const_u32(0);
        let lo_u16 = self.emit(
            Some(IrType::U32),
            Inst::Select {
                cond: res_lo,
                if_true: true_lane,
                if_false: zero,
                ty: IrType::U32,
            },
        );
        let hi_u16 = self.emit(
            Some(IrType::U32),
            Inst::Select {
                cond: res_hi,
                if_true: true_lane,
                if_false: zero,
                ty: IrType::U32,
            },
        );
        let c16 = self.const_u32(16);
        let hi_shifted = self.emit(Some(IrType::U32), Inst::Shl(hi_u16, c16));
        let packed = self.emit(Some(IrType::U32), Inst::BitOr(lo_u16, hi_shifted));
        self.write_u32(dst, packed, guard);
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use crate::contract::TranslateConfig;
    use crate::frontend::ampere::decode::pack_instructions;
    use crate::frontend::ampere::lower::lower_ampere;
    use crate::header::MaxwellHeader;
    use crate::ir::{CmpOp, Inst, IrProgram, IrType};

    const EXIT: [u32; 4] = [0x0000_794D, 0, 0x0000_0000, 0];

    fn lower_compute(insns: &[[u32; 4]]) -> IrProgram {
        let mut all = insns.to_vec();
        all.push(EXIT);
        let bytes = pack_instructions(&all);
        let hdr = MaxwellHeader::parse(&MaxwellHeader::synthetic_fragment(&[], 0xF, false))
            .expect("synthetic fragment header");
        lower_ampere(&hdr, &bytes, &TranslateConfig::default())
            .expect("Ampere lowering should succeed")
            .program
    }

    fn all_insts(prog: &IrProgram) -> Vec<(crate::ir::ValueId, Inst)> {
        prog.blocks
            .iter()
            .flat_map(|b| b.insts.iter().map(|n| (n.id, n.inst.clone())))
            .collect()
    }

    #[test]
    fn hfma2_h0_nh1_swaps_b_lanes_and_negates_new_low_half() {
        // HFMA2.H0_NH1 R4, R1, R2, R3 (op12=0x231, PT guard = 7<<12, bit 86 = word2 bit 22).
        let w0 = 0x231 | (7 << 12) | (4 << 16) | (1 << 24);
        let w1 = 2u32; // src B = R2
        let w2 = 3u32 | (1u32 << (86 - 64)); // src C = R3, H0_NH1 = 1
        let prog = lower_compute(&[[w0, w1, w2, 0]]);
        let insts = all_insts(&prog);

        // Locate the two FFma instructions: lo uses FNeg(hi_b) and hi uses raw lo_b.
        let ffmas: Vec<(crate::ir::ValueId, crate::ir::ValueId, crate::ir::ValueId)> = insts
            .iter()
            .filter_map(|(_, inst)| match *inst {
                Inst::FFma(a, b, c) => Some((a, b, c)),
                _ => None,
            })
            .collect();
        assert_eq!(ffmas.len(), 2);

        let find_inst = |id: crate::ir::ValueId| -> &Inst {
            &insts
                .iter()
                .find(|(vid, _)| *vid == id)
                .expect("value id exists")
                .1
        };
        // Low-lane B input must be FNeg(UnpackHalf2x16 { high: true }).
        let Inst::FNeg(neg_src) = *find_inst(ffmas[0].1) else {
            panic!("expected FNeg on low-lane B input for H0_NH1");
        };
        assert!(matches!(
            *find_inst(neg_src),
            Inst::UnpackHalf2x16 { high: true, .. }
        ));
        // High-lane B input must be the original low half (UnpackHalf2x16 { high: false }).
        assert!(matches!(
            *find_inst(ffmas[1].1),
            Inst::UnpackHalf2x16 { high: false, .. }
        ));
    }

    #[test]
    fn hfma2_relu_honors_trailing_predicate_pt_not_pt_and_p0() {
        // Base HFMA2.RELU R4, R1, R2, R3 (bit 79 = word2 bit 15).
        let base_w0 = 0x231 | (7 << 12) | (4 << 16) | (1 << 24);
        let base_w1 = 2u32;
        let base_w2 = 3u32 | (1u32 << (79 - 64));

        // 1) bits[90:87] = 15 (!PT): ReLU must NOT clamp.
        let prog_skip = lower_compute(&[[base_w0, base_w1, base_w2 | (15u32 << (87 - 64)), 0]]);
        let skip_cmps = all_insts(&prog_skip)
            .iter()
            .filter(|(_, i)| matches!(i, Inst::CmpF32 { op: CmpOp::Le, .. }))
            .count();
        assert_eq!(skip_cmps, 0, "!PT must disable HFMA2.RELU clamping");

        // 2) bits[90:87] = 7 (PT): ReLU clamps both lanes with 2 Selects (no conditional outer Select).
        let prog_pt = lower_compute(&[[base_w0, base_w1, base_w2 | (7u32 << (87 - 64)), 0]]);
        let pt_selects = all_insts(&prog_pt)
            .iter()
            .filter(|(_, i)| {
                matches!(
                    i,
                    Inst::Select {
                        ty: IrType::F32,
                        ..
                    }
                )
            })
            .count();
        assert_eq!(pt_selects, 2, "PT must emit only the 2 lane ReLU selects");

        // 3) bits[90:87] = 0 (P0): ReLU emits 2 clamp selects + 2 predicate-gated selects = 4.
        let prog_never_pred = lower_compute(&[[base_w0, base_w1, base_w2, 0]]);
        let selects_with_p0 = all_insts(&prog_never_pred)
            .iter()
            .filter(|(_, i)| {
                matches!(
                    i,
                    Inst::Select {
                        ty: IrType::F32,
                        ..
                    }
                )
            })
            .count();
        assert_eq!(
            selects_with_p0, 4,
            "P0 must emit 2 ReLU clamp selects plus 2 predicate-gated selects"
        );
    }

    #[test]
    fn hsetp2_imm_reads_immediate_operand_and_horizontal_combines_after_not() {
        // HSETP2.GT.AND P0, P1, R1, imm32(0x3C00_3C00), P2 (op12=0x434 form=2, horizontal bit 71 = 1).
        let w0 = 0x434 | (7 << 12) | (1 << 24);
        let imm_bits = 0x3C00_3C00u32;
        // set_op = 0 (AND) at bits 69..70, horizontal = 1 at bit 71, compare = 4 (GT) at bits 76..79,
        // dest_a = P0 (81..83), dest_b = P1 (84..86), accum = P2 (87..89).
        let w2 =
            (1u32 << (71 - 64)) | (4u32 << (76 - 64)) | (1u32 << (84 - 64)) | (2u32 << (87 - 64));
        let prog = lower_compute(&[[w0, imm_bits, w2, 0]]);
        let insts = all_insts(&prog);

        assert!(
            insts
                .iter()
                .any(|(_, i)| matches!(i, Inst::ConstU32(v) if *v == imm_bits)),
            "0x434 HSETP2 must unpack its 32-bit immediate operand"
        );
        // With horizontal=1, LogicalNot must happen BEFORE the final LogicalAnd with accum P2.
        let not_pos = insts
            .iter()
            .position(|(_, i)| matches!(i, Inst::LogicalNot(_)))
            .expect("horizontal HSETP2 must emit LogicalNot");
        let and_after_not = insts[not_pos + 1..]
            .iter()
            .any(|(_, i)| matches!(i, Inst::LogicalAnd(_, _)));
        assert!(
            and_after_not,
            "horizontal HSETP2 must apply accumulator combine after LogicalNot"
        );
    }
}
