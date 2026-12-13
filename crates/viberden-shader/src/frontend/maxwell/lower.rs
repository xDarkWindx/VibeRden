//! Maxwell `SM_53` SASS -> Ampere-superset SSA IR lowering.
//!
//! Bitfields verified against `Vibeden/src/shader_recompiler/frontend/maxwell/translate/impl/`.

use std::collections::BTreeMap;

use crate::contract::{ShaderError, ShaderStage, ShaderUnknownOpcodePolicy, TranslateConfig};
use crate::frontend::maxwell::bundle::{DecodedWord, decode_bundles};
use crate::frontend::maxwell::decode::{MaxwellOpcode, MaxwellPredicate, decode_instruction};
use crate::header::MaxwellHeader;
use crate::ir::{AttrId, BlockId, CmpOp, Inst, IrProgram, IrType, ValueId};

/// Result of lowering Maxwell SASS bytecode into an [`IrProgram`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MaxwellLowerOutput {
    pub program: IrProgram,
    pub instructions_decoded: u32,
    pub unknown_opcodes_mitigated: u32,
}

const REG_RZ: usize = 255;
const PRED_PT: u8 = 7;

struct LowerCtx<'a> {
    header: &'a MaxwellHeader,
    program: IrProgram,
    cur_block: BlockId,
    regs: [Option<ValueId>; 256],
    preds: [Option<ValueId>; 8],
    unknown_mitigated: u32,
}

impl<'a> LowerCtx<'a> {
    fn new(header: &'a MaxwellHeader) -> Self {
        let mut program = IrProgram::new(header.stage);
        let entry = program.new_block();
        Self {
            header,
            program,
            cur_block: entry,
            regs: [None; 256],
            preds: [None; 8],
            unknown_mitigated: 0,
        }
    }

    fn emit(&mut self, ty: Option<IrType>, inst: Inst) -> ValueId {
        self.program.emit(self.cur_block, ty, inst)
    }

    fn const_u32(&mut self, val: u32) -> ValueId {
        self.emit(Some(IrType::U32), Inst::ConstU32(val))
    }

    fn const_f32(&mut self, val: f32) -> ValueId {
        self.emit(Some(IrType::F32), Inst::ConstF32(val.to_bits()))
    }

    fn const_bool(&mut self, val: bool) -> ValueId {
        self.emit(Some(IrType::U1), Inst::ConstBool(val))
    }

    fn read_u32(&mut self, reg: u8) -> ValueId {
        let idx = usize::from(reg);
        if idx == REG_RZ {
            return self.const_u32(0);
        }
        match self.regs.get(idx).copied().flatten() {
            Some(v) => v,
            None => self.const_u32(0),
        }
    }

    fn read_f32(&mut self, reg: u8) -> ValueId {
        let idx = usize::from(reg);
        if idx == REG_RZ {
            return self.const_f32(0.0);
        }
        let u = self.read_u32(reg);
        self.emit(Some(IrType::F32), Inst::BitcastU32ToF32(u))
    }

    fn read_pred(&mut self, index: u8, negated: bool) -> ValueId {
        if index >= PRED_PT {
            return self.const_bool(!negated);
        }
        let raw = match self.preds.get(usize::from(index)).copied().flatten() {
            Some(v) => v,
            None => self.const_bool(false),
        };
        if negated {
            self.emit(Some(IrType::U1), Inst::LogicalNot(raw))
        } else {
            raw
        }
    }

    fn guard_value(&mut self, pred: MaxwellPredicate) -> Option<ValueId> {
        if pred.is_always_true() {
            None
        } else {
            Some(self.read_pred(pred.index, pred.negated))
        }
    }

    fn write_u32(&mut self, reg: u8, val: ValueId, guard: Option<ValueId>) {
        let idx = usize::from(reg);
        if idx == REG_RZ {
            return;
        }
        let final_val = if let Some(cond) = guard {
            let old = self.read_u32(reg);
            self.emit(
                Some(IrType::U32),
                Inst::Select {
                    cond,
                    if_true: val,
                    if_false: old,
                    ty: IrType::U32,
                },
            )
        } else {
            val
        };
        if let Some(slot) = self.regs.get_mut(idx) {
            *slot = Some(final_val);
        }
    }

    fn write_f32(&mut self, reg: u8, val: ValueId, guard: Option<ValueId>) {
        let bits = self.emit(Some(IrType::U32), Inst::BitcastF32ToU32(val));
        self.write_u32(reg, bits, guard);
    }

    fn write_pred(&mut self, index: u8, val: ValueId, guard: Option<ValueId>) {
        if index >= PRED_PT {
            return;
        }
        let final_val = if let Some(cond) = guard {
            let old = self.read_pred(index, false);
            self.emit(
                Some(IrType::U1),
                Inst::Select {
                    cond,
                    if_true: val,
                    if_false: old,
                    ty: IrType::U1,
                },
            )
        } else {
            val
        };
        if let Some(slot) = self.preds.get_mut(usize::from(index)) {
            *slot = Some(final_val);
        }
    }

    fn apply_fp_mods(&mut self, mut val: ValueId, abs: bool, neg: bool) -> ValueId {
        if abs {
            val = self.emit(Some(IrType::F32), Inst::FAbs(val));
        }
        if neg {
            val = self.emit(Some(IrType::F32), Inst::FNeg(val));
        }
        val
    }

    fn apply_fp_sat(&mut self, val: ValueId) -> ValueId {
        let zero = self.const_f32(0.0);
        let one = self.const_f32(1.0);
        let lt_zero = self.emit(
            Some(IrType::U1),
            Inst::CmpF32 {
                op: CmpOp::Lt,
                lhs: val,
                rhs: zero,
            },
        );
        let clamped_lo = self.emit(
            Some(IrType::F32),
            Inst::Select {
                cond: lt_zero,
                if_true: zero,
                if_false: val,
                ty: IrType::F32,
            },
        );
        let gt_one = self.emit(
            Some(IrType::U1),
            Inst::CmpF32 {
                op: CmpOp::Gt,
                lhs: clamped_lo,
                rhs: one,
            },
        );
        self.emit(
            Some(IrType::F32),
            Inst::Select {
                cond: gt_one,
                if_true: one,
                if_false: clamped_lo,
                ty: IrType::F32,
            },
        )
    }

    fn read_cbuf_u32(&mut self, raw: u64, offset: u32) -> Result<ValueId, ShaderError> {
        let word_off = u32::try_from((raw >> 20) & 0x3FFF).unwrap_or(0);
        let binding = u32::try_from((raw >> 34) & 0x1F).unwrap_or(0);
        if binding >= 18 {
            return Err(ShaderError::UnsupportedFeature {
                offset,
                detail: "constant buffer binding >= 18",
            });
        }
        let byte_offset = word_off.saturating_mul(4);
        Ok(self.emit(
            Some(IrType::U32),
            Inst::LoadCbuf {
                binding,
                byte_offset,
            },
        ))
    }

    fn read_cbuf_f32(&mut self, raw: u64, offset: u32) -> Result<ValueId, ShaderError> {
        let u = self.read_cbuf_u32(raw, offset)?;
        Ok(self.emit(Some(IrType::F32), Inst::BitcastU32ToF32(u)))
    }

    fn read_imm20_u32(&mut self, raw: u64) -> ValueId {
        let low19 = u32::try_from((raw >> 20) & 0x7_FFFF).unwrap_or(0);
        let neg = ((raw >> 56) & 1) != 0;
        let val = if neg {
            low19.wrapping_add(0xFFF8_0000)
        } else {
            low19
        };
        self.const_u32(val)
    }

    fn read_imm20_f32(&mut self, raw: u64) -> ValueId {
        let low19 = u32::try_from((raw >> 20) & 0x7_FFFF).unwrap_or(0);
        let sign = if ((raw >> 56) & 1) != 0 {
            1u32 << 31
        } else {
            0
        };
        let bits = sign.wrapping_add(low19 << 12);
        self.emit(Some(IrType::F32), Inst::ConstF32(bits))
    }

    fn combine_pred(
        &mut self,
        a: ValueId,
        b: ValueId,
        bop: u64,
        offset: u32,
    ) -> Result<ValueId, ShaderError> {
        match bop {
            0 => Ok(self.emit(Some(IrType::U1), Inst::LogicalAnd(a, b))),
            1 => Ok(self.emit(Some(IrType::U1), Inst::LogicalOr(a, b))),
            2 => Ok(self.emit(Some(IrType::U1), Inst::LogicalXor(a, b))),
            _ => Err(ShaderError::UnsupportedFeature {
                offset,
                detail: "invalid predicate boolean op",
            }),
        }
    }

    fn bit_mux(&mut self, sel: ValueId, hi: ValueId, lo: ValueId) -> ValueId {
        if hi == lo {
            return hi;
        }
        let not_sel = self.emit(Some(IrType::U32), Inst::BitNot(sel));
        let lhs = self.emit(Some(IrType::U32), Inst::BitAnd(sel, hi));
        let rhs = self.emit(Some(IrType::U32), Inst::BitAnd(not_sel, lo));
        self.emit(Some(IrType::U32), Inst::BitOr(lhs, rhs))
    }

    fn eval_lop3(&mut self, a: ValueId, b: ValueId, c: ValueId, lut: u8) -> ValueId {
        let zero = self.const_u32(0);
        let ones = self.const_u32(u32::MAX);
        let mut leaves = [zero; 8];
        for (bit, slot) in leaves.iter_mut().enumerate() {
            if ((lut >> bit) & 1) != 0 {
                *slot = ones;
            }
        }
        // Shannon expansion: bit index = (a << 2) | (b << 1) | c (matches A=0xF0, B=0xCC, C=0xAA).
        let c0 = self.bit_mux(c, leaves[1], leaves[0]);
        let c1 = self.bit_mux(c, leaves[3], leaves[2]);
        let c2 = self.bit_mux(c, leaves[5], leaves[4]);
        let c3 = self.bit_mux(c, leaves[7], leaves[6]);
        let b0 = self.bit_mux(b, c1, c0);
        let b1 = self.bit_mux(b, c3, c2);
        self.bit_mux(a, b1, b0)
    }

    fn lower_exit(&mut self, guard: Option<ValueId>) {
        if self.header.stage == ShaderStage::Fragment {
            let mut reg_idx = 0u8;
            for rt in 0u8..8u8 {
                let mask = self.header.ps_render_target_mask(rt);
                if mask == 0 {
                    continue;
                }
                for comp in 0u8..4u8 {
                    if ((mask >> comp) & 1) != 0 {
                        let val = self.read_f32(reg_idx);
                        self.emit(
                            None,
                            Inst::StoreAttr {
                                attr: AttrId::ColorTarget(rt, comp),
                                value: val,
                            },
                        );
                    }
                    reg_idx = reg_idx.saturating_add(1);
                }
            }
        }
        if let Some(cond) = guard {
            let exit_blk = self.program.new_block();
            let cont_blk = self.program.new_block();
            self.emit(
                None,
                Inst::CondBranch {
                    cond,
                    true_block: exit_blk,
                    false_block: cont_blk,
                    merge_block: cont_blk,
                },
            );
            self.program.emit(exit_blk, None, Inst::Return);
            self.cur_block = cont_blk;
        } else {
            self.emit(None, Inst::Return);
        }
    }

    fn lower_kil(&mut self, guard: Option<ValueId>, offset: u32) -> Result<(), ShaderError> {
        if self.header.stage != ShaderStage::Fragment {
            return Err(ShaderError::UnsupportedFeature {
                offset,
                detail: "KIL outside fragment stage",
            });
        }
        if let Some(cond) = guard {
            let kill_blk = self.program.new_block();
            let cont_blk = self.program.new_block();
            self.emit(
                None,
                Inst::CondBranch {
                    cond,
                    true_block: kill_blk,
                    false_block: cont_blk,
                    merge_block: cont_blk,
                },
            );
            self.program.emit(kill_blk, None, Inst::Discard);
            self.cur_block = cont_blk;
        } else {
            self.emit(None, Inst::Discard);
        }
        Ok(())
    }

    fn lower_fadd(
        &mut self,
        raw: u64,
        src_b: ValueId,
        guard: Option<ValueId>,
        offset: u32,
    ) -> Result<(), ShaderError> {
        if ((raw >> 47) & 1) != 0 {
            return Err(ShaderError::UnsupportedFeature {
                offset,
                detail: "FADD CC not supported",
            });
        }
        let dest = reg_field(raw, 0);
        let src_a = self.read_f32(reg_field(raw, 8));
        let op_a = self.apply_fp_mods(src_a, ((raw >> 46) & 1) != 0, ((raw >> 48) & 1) != 0);
        let op_b = self.apply_fp_mods(src_b, ((raw >> 49) & 1) != 0, ((raw >> 45) & 1) != 0);
        let mut res = self.emit(Some(IrType::F32), Inst::FAdd(op_a, op_b));
        if ((raw >> 50) & 1) != 0 {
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
        if ((raw >> 47) & 1) != 0 {
            return Err(ShaderError::UnsupportedFeature {
                offset,
                detail: "FMUL CC not supported",
            });
        }
        let dest = reg_field(raw, 0);
        let op_a = self.read_f32(reg_field(raw, 8));
        let op_b = self.apply_fp_mods(src_b, false, ((raw >> 48) & 1) != 0);
        let mut res = self.emit(Some(IrType::F32), Inst::FMul(op_a, op_b));
        if ((raw >> 50) & 1) != 0 {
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
        if ((raw >> 47) & 1) != 0 {
            return Err(ShaderError::UnsupportedFeature {
                offset,
                detail: "FFMA CC not supported",
            });
        }
        let dest = reg_field(raw, 0);
        let op_a = self.read_f32(reg_field(raw, 8));
        let op_b = self.apply_fp_mods(src_b, false, ((raw >> 48) & 1) != 0);
        let op_c = self.apply_fp_mods(src_c, false, ((raw >> 49) & 1) != 0);
        let mut res = self.emit(Some(IrType::F32), Inst::FFma(op_a, op_b, op_c));
        if ((raw >> 50) & 1) != 0 {
            res = self.apply_fp_sat(res);
        }
        self.write_f32(dest, res, guard);
        Ok(())
    }

    fn lower_iadd(
        &mut self,
        raw: u64,
        mut op_b: ValueId,
        guard: Option<ValueId>,
        offset: u32,
    ) -> Result<(), ShaderError> {
        if ((raw >> 43) & 1) != 0 || ((raw >> 47) & 1) != 0 || ((raw >> 50) & 1) != 0 {
            return Err(ShaderError::UnsupportedFeature {
                offset,
                detail: "IADD X/CC/SAT not supported",
            });
        }
        let dest = reg_field(raw, 0);
        let mut op_a = self.read_u32(reg_field(raw, 8));
        let neg_b = ((raw >> 48) & 1) != 0;
        let neg_a = ((raw >> 49) & 1) != 0;
        let po = neg_a && neg_b;
        let zero = self.const_u32(0);
        if !po && neg_b {
            op_b = self.emit(Some(IrType::U32), Inst::ISub(zero, op_b));
        }
        if !po && neg_a {
            op_a = self.emit(Some(IrType::U32), Inst::ISub(zero, op_a));
        }
        let mut res = self.emit(Some(IrType::U32), Inst::IAdd(op_a, op_b));
        if po {
            let one = self.const_u32(1);
            res = self.emit(Some(IrType::U32), Inst::IAdd(res, one));
        }
        self.write_u32(dest, res, guard);
        Ok(())
    }

    fn lower_iadd3(
        &mut self,
        raw: u64,
        mut op_b: ValueId,
        guard: Option<ValueId>,
        offset: u32,
    ) -> Result<(), ShaderError> {
        if ((raw >> 47) & 1) != 0 || ((raw >> 48) & 1) != 0 {
            return Err(ShaderError::UnsupportedFeature {
                offset,
                detail: "IADD3 CC/X not supported",
            });
        }
        let dest = reg_field(raw, 0);
        let mut op_a = self.read_u32(reg_field(raw, 8));
        let mut op_c = self.read_u32(reg_field(raw, 39));
        let zero = self.const_u32(0);
        if ((raw >> 51) & 1) != 0 {
            op_a = self.emit(Some(IrType::U32), Inst::ISub(zero, op_a));
        }
        if ((raw >> 50) & 1) != 0 {
            op_b = self.emit(Some(IrType::U32), Inst::ISub(zero, op_b));
        }
        if ((raw >> 49) & 1) != 0 {
            op_c = self.emit(Some(IrType::U32), Inst::ISub(zero, op_c));
        }
        let ab = self.emit(Some(IrType::U32), Inst::IAdd(op_a, op_b));
        let abc = self.emit(Some(IrType::U32), Inst::IAdd(ab, op_c));
        self.write_u32(dest, abc, guard);
        Ok(())
    }

    fn lower_lop(
        &mut self,
        raw: u64,
        mut op_b: ValueId,
        guard: Option<ValueId>,
        offset: u32,
    ) -> Result<(), ShaderError> {
        if ((raw >> 43) & 1) != 0 || ((raw >> 47) & 1) != 0 {
            return Err(ShaderError::UnsupportedFeature {
                offset,
                detail: "LOP X/CC not supported",
            });
        }
        let dest = reg_field(raw, 0);
        let mut op_a = self.read_u32(reg_field(raw, 8));
        if ((raw >> 39) & 1) != 0 {
            op_a = self.emit(Some(IrType::U32), Inst::BitNot(op_a));
        }
        if ((raw >> 40) & 1) != 0 {
            op_b = self.emit(Some(IrType::U32), Inst::BitNot(op_b));
        }
        let res = match (raw >> 41) & 3 {
            0 => self.emit(Some(IrType::U32), Inst::BitAnd(op_a, op_b)),
            1 => self.emit(Some(IrType::U32), Inst::BitOr(op_a, op_b)),
            2 => self.emit(Some(IrType::U32), Inst::BitXor(op_a, op_b)),
            _ => op_b,
        };
        self.write_u32(dest, res, guard);
        Ok(())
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

        let cmp_raw = (raw >> 48) & 0x0F;
        let cmp_val = match cmp_raw {
            0 => self.const_bool(false),
            1 | 9 => self.emit(
                Some(IrType::U1),
                Inst::CmpF32 {
                    op: CmpOp::Lt,
                    lhs: op_a,
                    rhs: op_b,
                },
            ),
            2 | 10 => self.emit(
                Some(IrType::U1),
                Inst::CmpF32 {
                    op: CmpOp::Eq,
                    lhs: op_a,
                    rhs: op_b,
                },
            ),
            3 | 11 => self.emit(
                Some(IrType::U1),
                Inst::CmpF32 {
                    op: CmpOp::Le,
                    lhs: op_a,
                    rhs: op_b,
                },
            ),
            4 | 12 => self.emit(
                Some(IrType::U1),
                Inst::CmpF32 {
                    op: CmpOp::Gt,
                    lhs: op_a,
                    rhs: op_b,
                },
            ),
            5 | 13 => self.emit(
                Some(IrType::U1),
                Inst::CmpF32 {
                    op: CmpOp::Ne,
                    lhs: op_a,
                    rhs: op_b,
                },
            ),
            6 | 14 => self.emit(
                Some(IrType::U1),
                Inst::CmpF32 {
                    op: CmpOp::Ge,
                    lhs: op_a,
                    rhs: op_b,
                },
            ),
            15 => self.const_bool(true),
            _ => {
                return Err(ShaderError::UnsupportedFeature {
                    offset,
                    detail: "FSETP NaN/NUM compare op",
                });
            }
        };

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

    fn lower_isetp(
        &mut self,
        raw: u64,
        op_b: ValueId,
        guard: Option<ValueId>,
        offset: u32,
    ) -> Result<(), ShaderError> {
        if ((raw >> 43) & 1) != 0 {
            return Err(ShaderError::UnsupportedFeature {
                offset,
                detail: "ISETP extended carry not supported",
            });
        }
        let dest_b = u8::try_from(raw & 7).unwrap_or(PRED_PT);
        let dest_a = u8::try_from((raw >> 3) & 7).unwrap_or(PRED_PT);
        let op_a = self.read_u32(reg_field(raw, 8));
        let signed = ((raw >> 48) & 1) != 0;
        let cmp_val = match (raw >> 49) & 7 {
            0 => self.const_bool(false),
            1 => self.emit(
                Some(IrType::U1),
                Inst::CmpU32 {
                    op: CmpOp::Lt,
                    signed,
                    lhs: op_a,
                    rhs: op_b,
                },
            ),
            2 => self.emit(
                Some(IrType::U1),
                Inst::CmpU32 {
                    op: CmpOp::Eq,
                    signed,
                    lhs: op_a,
                    rhs: op_b,
                },
            ),
            3 => self.emit(
                Some(IrType::U1),
                Inst::CmpU32 {
                    op: CmpOp::Le,
                    signed,
                    lhs: op_a,
                    rhs: op_b,
                },
            ),
            4 => self.emit(
                Some(IrType::U1),
                Inst::CmpU32 {
                    op: CmpOp::Gt,
                    signed,
                    lhs: op_a,
                    rhs: op_b,
                },
            ),
            5 => self.emit(
                Some(IrType::U1),
                Inst::CmpU32 {
                    op: CmpOp::Ne,
                    signed,
                    lhs: op_a,
                    rhs: op_b,
                },
            ),
            6 => self.emit(
                Some(IrType::U1),
                Inst::CmpU32 {
                    op: CmpOp::Ge,
                    signed,
                    lhs: op_a,
                    rhs: op_b,
                },
            ),
            _ => self.const_bool(true),
        };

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
}

fn reg_field(raw: u64, shift: u32) -> u8 {
    u8::try_from((raw >> shift) & 0xFF).unwrap_or(255)
}

fn attr_from_byte_offset(byte_offset: u32, insn_offset: u32) -> Result<AttrId, ShaderError> {
    if !byte_offset.is_multiple_of(4) {
        return Err(ShaderError::UnsupportedFeature {
            offset: insn_offset,
            detail: "unaligned attribute byte offset",
        });
    }
    if (0x70..=0x7C).contains(&byte_offset) {
        let comp = u8::try_from(byte_offset.saturating_sub(0x70) / 4).unwrap_or(0);
        return Ok(AttrId::Position(comp));
    }
    if (0x80..=0x27C).contains(&byte_offset) {
        let rel = byte_offset.saturating_sub(0x80) / 4;
        let loc = u8::try_from(rel / 4).unwrap_or(0);
        let comp = u8::try_from(rel % 4).unwrap_or(0);
        return Ok(AttrId::Generic(loc, comp));
    }
    Err(ShaderError::UnsupportedFeature {
        offset: insn_offset,
        detail: "unsupported attribute offset",
    })
}

fn bra_target_offset(word: DecodedWord) -> Result<u32, ShaderError> {
    let raw_off = u32::try_from((word.raw >> 20) & 0x00FF_FFFF).unwrap_or(0);
    // 24-bit signed offset relative to next instruction slot (word.offset + 8).
    let signed_off = if (raw_off & 0x0080_0000) != 0 {
        i64::from(raw_off).saturating_sub(0x0100_0000)
    } else {
        i64::from(raw_off)
    };
    let next_pc = i64::from(word.offset).saturating_add(8);
    let target = next_pc.saturating_add(signed_off);
    if target <= i64::from(word.offset) {
        return Err(ShaderError::UnsupportedFeature {
            offset: word.offset,
            detail: "backward BRA loop not supported in Stage 1",
        });
    }
    u32::try_from(target).map_err(|_| ShaderError::UnsupportedFeature {
        offset: word.offset,
        detail: "BRA target out of range",
    })
}

impl LowerCtx<'_> {
    fn lower_mov_or_ldc(
        &mut self,
        opcode: MaxwellOpcode,
        raw: u64,
        guard: Option<ValueId>,
        off: u32,
    ) -> Result<(), ShaderError> {
        match opcode {
            MaxwellOpcode::MovReg | MaxwellOpcode::MovCbuf | MaxwellOpcode::MovImm => {
                let mask = (raw >> 39) & 0x0F;
                if mask != 0x0F && mask != 0x01 {
                    return Err(ShaderError::UnsupportedFeature {
                        offset: off,
                        detail: "unsupported MOV lane mask",
                    });
                }
                let src = match opcode {
                    MaxwellOpcode::MovReg => self.read_u32(reg_field(raw, 20)),
                    MaxwellOpcode::MovCbuf => self.read_cbuf_u32(raw, off)?,
                    _ => self.read_imm20_u32(raw),
                };
                self.write_u32(reg_field(raw, 0), src, guard);
            }
            MaxwellOpcode::Mov32i => {
                let mask = (raw >> 12) & 0x0F;
                if mask != 0x0F && mask != 0x01 {
                    return Err(ShaderError::UnsupportedFeature {
                        offset: off,
                        detail: "unsupported MOV32I lane mask",
                    });
                }
                let imm = u32::try_from((raw >> 20) & 0xFFFF_FFFF).unwrap_or(0);
                let src = self.const_u32(imm);
                self.write_u32(reg_field(raw, 0), src, guard);
            }
            MaxwellOpcode::Ldc => {
                let src_reg = reg_field(raw, 8);
                let mode = (raw >> 44) & 3;
                let size = (raw >> 48) & 7;
                if usize::from(src_reg) != REG_RZ || mode != 0 {
                    return Err(ShaderError::UnsupportedFeature {
                        offset: off,
                        detail: "LDC dynamic register offset or non-default mode",
                    });
                }
                let binding = u32::try_from((raw >> 36) & 0x1F).unwrap_or(0);
                let byte_offset = u32::try_from((raw >> 20) & 0xFFFF).unwrap_or(0);
                if binding >= 18 || !byte_offset.is_multiple_of(4) {
                    return Err(ShaderError::UnsupportedFeature {
                        offset: off,
                        detail: "LDC out-of-range binding or unaligned offset",
                    });
                }
                let dest = reg_field(raw, 0);
                match size {
                    4 => {
                        let v = self.emit(
                            Some(IrType::U32),
                            Inst::LoadCbuf {
                                binding,
                                byte_offset,
                            },
                        );
                        self.write_u32(dest, v, guard);
                    }
                    5 => {
                        let v0 = self.emit(
                            Some(IrType::U32),
                            Inst::LoadCbuf {
                                binding,
                                byte_offset,
                            },
                        );
                        let v1 = self.emit(
                            Some(IrType::U32),
                            Inst::LoadCbuf {
                                binding,
                                byte_offset: byte_offset.saturating_add(4),
                            },
                        );
                        self.write_u32(dest, v0, guard);
                        self.write_u32(dest.saturating_add(1), v1, guard);
                    }
                    _ => {
                        return Err(ShaderError::UnsupportedFeature {
                            offset: off,
                            detail: "LDC sub-32-bit size",
                        });
                    }
                }
            }
            _ => {}
        }
        Ok(())
    }

    fn lower_attr_op(
        &mut self,
        opcode: MaxwellOpcode,
        raw: u64,
        guard: Option<ValueId>,
        off: u32,
    ) -> Result<(), ShaderError> {
        match opcode {
            MaxwellOpcode::Ald => {
                let index_reg = reg_field(raw, 8);
                let patch = ((raw >> 31) & 1) != 0;
                if usize::from(index_reg) != REG_RZ || patch {
                    return Err(ShaderError::UnsupportedFeature {
                        offset: off,
                        detail: "ALD indexed or patch load",
                    });
                }
                let base_off = u32::try_from((raw >> 20) & 0x3FF).unwrap_or(0);
                let elems = u32::try_from(((raw >> 47) & 3).saturating_add(1)).unwrap_or(1);
                let dest = reg_field(raw, 0);
                for e in 0..elems {
                    let attr =
                        attr_from_byte_offset(base_off.saturating_add(e.saturating_mul(4)), off)?;
                    let val = self.emit(Some(IrType::F32), Inst::LoadAttr { attr });
                    let reg = dest.saturating_add(u8::try_from(e).unwrap_or(0));
                    self.write_f32(reg, val, guard);
                }
            }
            MaxwellOpcode::Ast => {
                let index_reg = reg_field(raw, 8);
                let patch = ((raw >> 31) & 1) != 0;
                if usize::from(index_reg) != REG_RZ || patch {
                    return Err(ShaderError::UnsupportedFeature {
                        offset: off,
                        detail: "AST indexed or patch store",
                    });
                }
                let base_off = u32::try_from((raw >> 20) & 0x3FF).unwrap_or(0);
                let elems = u32::try_from(((raw >> 47) & 3).saturating_add(1)).unwrap_or(1);
                let src = reg_field(raw, 0);
                for e in 0..elems {
                    let attr =
                        attr_from_byte_offset(base_off.saturating_add(e.saturating_mul(4)), off)?;
                    let reg = src.saturating_add(u8::try_from(e).unwrap_or(0));
                    let val = self.read_f32(reg);
                    self.emit(None, Inst::StoreAttr { attr, value: val });
                }
            }
            MaxwellOpcode::Ipa => {
                let idx_flag = ((raw >> 38) & 1) != 0;
                let index_reg = reg_field(raw, 8);
                if idx_flag && usize::from(index_reg) != REG_RZ {
                    return Err(ShaderError::UnsupportedFeature {
                        offset: off,
                        detail: "IPA indexed varying",
                    });
                }
                let attr_word = u32::try_from((raw >> 30) & 0xFF).unwrap_or(0);
                let attr = attr_from_byte_offset(attr_word.saturating_mul(4), off)?;
                let mut val = self.emit(Some(IrType::F32), Inst::LoadAttr { attr });
                if ((raw >> 54) & 3) == 1 {
                    let mult = self.read_f32(reg_field(raw, 20));
                    val = self.emit(Some(IrType::F32), Inst::FMul(val, mult));
                }
                if ((raw >> 51) & 1) != 0 {
                    val = self.apply_fp_sat(val);
                }
                self.write_f32(reg_field(raw, 0), val, guard);
            }
            _ => {}
        }
        Ok(())
    }

    fn lower_fp_op(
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
            _ => {}
        }
        Ok(())
    }

    fn lower_int_op(
        &mut self,
        opcode: MaxwellOpcode,
        raw: u64,
        guard: Option<ValueId>,
        off: u32,
    ) -> Result<(), ShaderError> {
        match opcode {
            MaxwellOpcode::IaddReg => {
                let b = self.read_u32(reg_field(raw, 20));
                self.lower_iadd(raw, b, guard, off)?;
            }
            MaxwellOpcode::IaddCbuf => {
                let b = self.read_cbuf_u32(raw, off)?;
                self.lower_iadd(raw, b, guard, off)?;
            }
            MaxwellOpcode::IaddImm => {
                let b = self.read_imm20_u32(raw);
                self.lower_iadd(raw, b, guard, off)?;
            }
            MaxwellOpcode::Iadd3Reg => {
                let b = self.read_u32(reg_field(raw, 20));
                self.lower_iadd3(raw, b, guard, off)?;
            }
            MaxwellOpcode::Iadd3Cbuf => {
                let b = self.read_cbuf_u32(raw, off)?;
                self.lower_iadd3(raw, b, guard, off)?;
            }
            MaxwellOpcode::Iadd3Imm => {
                let b = self.read_imm20_u32(raw);
                self.lower_iadd3(raw, b, guard, off)?;
            }
            MaxwellOpcode::LopReg => {
                let b = self.read_u32(reg_field(raw, 20));
                self.lower_lop(raw, b, guard, off)?;
            }
            MaxwellOpcode::LopCbuf => {
                let b = self.read_cbuf_u32(raw, off)?;
                self.lower_lop(raw, b, guard, off)?;
            }
            MaxwellOpcode::LopImm => {
                let b = self.read_imm20_u32(raw);
                self.lower_lop(raw, b, guard, off)?;
            }
            MaxwellOpcode::Lop3Reg | MaxwellOpcode::Lop3Cbuf | MaxwellOpcode::Lop3Imm => {
                self.lower_lop3(opcode, raw, guard, off)?;
            }
            MaxwellOpcode::SelReg | MaxwellOpcode::SelCbuf | MaxwellOpcode::SelImm => {
                let op_a = self.read_u32(reg_field(raw, 8));
                let op_b = match opcode {
                    MaxwellOpcode::SelReg => self.read_u32(reg_field(raw, 20)),
                    MaxwellOpcode::SelCbuf => self.read_cbuf_u32(raw, off)?,
                    _ => self.read_imm20_u32(raw),
                };
                let pred_idx = u8::try_from((raw >> 39) & 7).unwrap_or(PRED_PT);
                let neg_pred = ((raw >> 42) & 1) != 0;
                let cond = self.read_pred(pred_idx, neg_pred);
                let res = self.emit(
                    Some(IrType::U32),
                    Inst::Select {
                        cond,
                        if_true: op_a,
                        if_false: op_b,
                        ty: IrType::U32,
                    },
                );
                self.write_u32(reg_field(raw, 0), res, guard);
            }
            MaxwellOpcode::IsetpReg => {
                let b = self.read_u32(reg_field(raw, 20));
                self.lower_isetp(raw, b, guard, off)?;
            }
            MaxwellOpcode::IsetpCbuf => {
                let b = self.read_cbuf_u32(raw, off)?;
                self.lower_isetp(raw, b, guard, off)?;
            }
            MaxwellOpcode::IsetpImm => {
                let b = self.read_imm20_u32(raw);
                self.lower_isetp(raw, b, guard, off)?;
            }
            _ => {}
        }
        Ok(())
    }

    fn lower_bra(
        &mut self,
        word: DecodedWord,
        guard: Option<ValueId>,
        branch_targets: &BTreeMap<u32, BlockId>,
    ) -> Result<(), ShaderError> {
        let target_off = bra_target_offset(word)?;
        let target_blk =
            branch_targets
                .get(&target_off)
                .copied()
                .ok_or(ShaderError::UnsupportedFeature {
                    offset: word.offset,
                    detail: "missing BRA target block",
                })?;
        if let Some(cond) = guard {
            let fallthrough = self.program.new_block();
            self.emit(
                None,
                Inst::CondBranch {
                    cond,
                    true_block: target_blk,
                    false_block: fallthrough,
                    merge_block: target_blk,
                },
            );
            self.cur_block = fallthrough;
        } else {
            self.emit(None, Inst::Branch(target_blk));
        }
        Ok(())
    }

    fn dispatch_insn(
        &mut self,
        word: DecodedWord,
        opcode: MaxwellOpcode,
        guard: Option<ValueId>,
        branch_targets: &BTreeMap<u32, BlockId>,
    ) -> Result<(), ShaderError> {
        let (raw, off) = (word.raw, word.offset);
        match opcode {
            MaxwellOpcode::Nop => Ok(()),
            MaxwellOpcode::Exit => {
                self.lower_exit(guard);
                Ok(())
            }
            MaxwellOpcode::Kil => self.lower_kil(guard, off),
            MaxwellOpcode::Bra => self.lower_bra(word, guard, branch_targets),
            MaxwellOpcode::MovReg
            | MaxwellOpcode::MovCbuf
            | MaxwellOpcode::MovImm
            | MaxwellOpcode::Mov32i
            | MaxwellOpcode::Ldc => self.lower_mov_or_ldc(opcode, raw, guard, off),
            MaxwellOpcode::Ald | MaxwellOpcode::Ast | MaxwellOpcode::Ipa => {
                self.lower_attr_op(opcode, raw, guard, off)
            }
            MaxwellOpcode::FaddReg
            | MaxwellOpcode::FaddCbuf
            | MaxwellOpcode::FaddImm
            | MaxwellOpcode::FmulReg
            | MaxwellOpcode::FmulCbuf
            | MaxwellOpcode::FmulImm
            | MaxwellOpcode::FfmaReg
            | MaxwellOpcode::FfmaCr
            | MaxwellOpcode::FfmaRc
            | MaxwellOpcode::FfmaImm
            | MaxwellOpcode::FsetpReg
            | MaxwellOpcode::FsetpCbuf
            | MaxwellOpcode::FsetpImm => self.lower_fp_op(opcode, raw, guard, off),
            other => self.lower_int_op(other, raw, guard, off),
        }
    }

    fn lower_lop3(
        &mut self,
        opcode: MaxwellOpcode,
        raw: u64,
        guard: Option<ValueId>,
        off: u32,
    ) -> Result<(), ShaderError> {
        if ((raw >> 47) & 1) != 0 {
            return Err(ShaderError::UnsupportedFeature {
                offset: off,
                detail: "LOP3 CC not supported",
            });
        }
        let a = self.read_u32(reg_field(raw, 8));
        let c = self.read_u32(reg_field(raw, 39));
        let (b, lut) = match opcode {
            MaxwellOpcode::Lop3Reg => {
                if ((raw >> 38) & 1) != 0 {
                    return Err(ShaderError::UnsupportedFeature {
                        offset: off,
                        detail: "LOP3 X not supported",
                    });
                }
                let lut = u8::try_from((raw >> 28) & 0xFF).unwrap_or(0);
                (self.read_u32(reg_field(raw, 20)), lut)
            }
            MaxwellOpcode::Lop3Cbuf => {
                let lut = u8::try_from((raw >> 48) & 0xFF).unwrap_or(0);
                (self.read_cbuf_u32(raw, off)?, lut)
            }
            _ => {
                let lut = u8::try_from((raw >> 48) & 0xFF).unwrap_or(0);
                (self.read_imm20_u32(raw), lut)
            }
        };
        let res = self.eval_lop3(a, b, c, lut);
        self.write_u32(reg_field(raw, 0), res, guard);
        Ok(())
    }
}

/// Lowers Maxwell `SM_53` bytecode + parsed SPH [`MaxwellHeader`] into an [`IrProgram`].
pub fn lower_maxwell(
    header: &MaxwellHeader,
    code: &[u8],
    config: &TranslateConfig,
) -> Result<MaxwellLowerOutput, ShaderError> {
    if !matches!(header.stage, ShaderStage::Vertex | ShaderStage::Fragment) {
        return Err(ShaderError::UnsupportedStage(header.stage));
    }

    let words = decode_bundles(code)?;
    let mut ctx = LowerCtx::new(header);

    // Pre-scan forward BRA targets so target offsets receive reserved BlockIds pushed in order.
    let mut branch_targets: BTreeMap<u32, BlockId> = BTreeMap::new();
    for &word in &words {
        if let Ok(decoded) = decode_instruction(word.offset, word.raw)
            && decoded.opcode == MaxwellOpcode::Bra
            && !decoded.pred.is_always_false()
        {
            let target_off = bra_target_offset(word)?;
            branch_targets
                .entry(target_off)
                .or_insert_with(|| ctx.program.reserve_block_id());
        }
    }

    let mut placed_targets: BTreeMap<u32, bool> =
        branch_targets.keys().map(|&off| (off, false)).collect();

    let mut decoded_count = 0u32;
    for word in words {
        if let Some(&target_blk) = branch_targets.get(&word.offset) {
            if !ctx.program.is_block_terminated(ctx.cur_block) {
                ctx.emit(None, Inst::Branch(target_blk));
            }
            ctx.program.push_block(target_blk);
            placed_targets.insert(word.offset, true);
            ctx.cur_block = target_blk;
        }
        if ctx.program.is_block_terminated(ctx.cur_block) {
            continue;
        }

        let insn = match decode_instruction(word.offset, word.raw) {
            Ok(i) => i,
            Err(ShaderError::UnknownOpcode { offset, word: raw }) => {
                match config.unknown_opcode_policy {
                    ShaderUnknownOpcodePolicy::Exact => {
                        return Err(ShaderError::UnknownOpcode { offset, word: raw });
                    }
                    ShaderUnknownOpcodePolicy::ZeroNop => {
                        ctx.unknown_mitigated = ctx.unknown_mitigated.saturating_add(1);
                        continue;
                    }
                }
            }
            Err(other) => return Err(other),
        };

        decoded_count = decoded_count.saturating_add(1);
        if insn.pred.is_always_false() {
            continue;
        }
        let guard = ctx.guard_value(insn.pred);
        ctx.dispatch_insn(word, insn.opcode, guard, &branch_targets)?;
    }

    for (&target_off, &placed) in &placed_targets {
        if !placed {
            return Err(ShaderError::UnsupportedFeature {
                offset: target_off,
                detail: "BRA target offset did not match any instruction",
            });
        }
    }

    // Ensure every block ends with a valid terminator.
    let block_ids: Vec<BlockId> = ctx.program.blocks.iter().map(|b| b.id).collect();
    for bid in block_ids {
        if !ctx.program.is_block_terminated(bid) {
            ctx.program.emit(bid, None, Inst::Return);
        }
    }

    Ok(MaxwellLowerOutput {
        program: ctx.program,
        instructions_decoded: decoded_count,
        unknown_opcodes_mitigated: ctx.unknown_mitigated,
    })
}
