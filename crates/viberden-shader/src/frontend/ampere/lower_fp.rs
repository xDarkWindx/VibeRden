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
        let b = extract_half_source(insn, if insn.form() == 1 { 1 } else { 2 })?;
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
        let b = extract_half_source(insn, 1)?;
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
        let negate_hi_b = insn.bits(86, 1) != 0;
        let (lo_a, hi_a) = self.eval_half_lanes(a, insn.offset)?;
        let (lo_b, mut hi_b) = self.eval_half_lanes(b, insn.offset)?;
        if negate_hi_b {
            hi_b = self.emit(Some(IrType::F32), Inst::FNeg(hi_b));
        }
        let (lo_c, hi_c) = self.eval_half_lanes(c, insn.offset)?;
        let mut lo = self.emit(Some(IrType::F32), Inst::FFma(lo_a, lo_b, lo_c));
        let mut hi = self.emit(Some(IrType::F32), Inst::FFma(hi_a, hi_b, hi_c));
        if relu {
            let zero = self.const_f32(0.0f32.to_bits());
            let clamp_relu = |ctx: &mut Self, v: ValueId| -> ValueId {
                let is_neg = ctx.emit(
                    Some(IrType::U1),
                    Inst::CmpF32 {
                        op: CmpOp::Lt,
                        ordered: true,
                        lhs: v,
                        rhs: zero,
                    },
                );
                ctx.emit(
                    Some(IrType::F32),
                    Inst::Select {
                        cond: is_neg,
                        if_true: zero,
                        if_false: v,
                        ty: IrType::F32,
                    },
                )
            };
            lo = clamp_relu(self, lo);
            hi = clamp_relu(self, hi);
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
        let b = extract_half_source(insn, 1)?;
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
        let b = extract_half_source(insn, 1)?;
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
        let res_lo = self.combine_predicates(cmp_lo, accum, set_op, insn.offset)?;
        let res_hi = self.combine_predicates(cmp_hi, accum, set_op, insn.offset)?;
        if horizontal {
            let both = self.emit(Some(IrType::U1), Inst::LogicalAnd(res_lo, res_hi));
            let not_both = self.emit(Some(IrType::U1), Inst::LogicalNot(both));
            self.write_pred(dest_a, both, guard);
            self.write_pred(dest_b, not_both, guard);
        } else {
            self.write_pred(dest_a, res_lo, guard);
            self.write_pred(dest_b, res_hi, guard);
        }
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
        let b_which = if matches!(insn.form(), 2 | 3 | 7) { 2 } else { 1 };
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
