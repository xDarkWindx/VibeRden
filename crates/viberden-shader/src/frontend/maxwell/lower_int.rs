//! Maxwell `SM_53` core integer/logic lowering (`IADD`, `IADD3`, `LOP`, `LOP3`, `ISETP`, and int dispatch).
//
//! Bitfields verified against `Vibeden/src/shader_recompiler/frontend/maxwell/translate/impl/`.

use crate::contract::ShaderError;
use crate::frontend::maxwell::decode::MaxwellOpcode;
use crate::frontend::maxwell::lower::{LowerCtx, PRED_PT, reg_field};
use crate::ir::{CmpOp, Inst, IrType, ValueId};

impl LowerCtx<'_> {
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

    pub(super) fn lower_iadd_core(
        &mut self,
        dest: u8,
        (mut op_a, mut op_b): (ValueId, ValueId),
        neg_a: bool,
        neg_b: bool,
        po: bool,
        guard: Option<ValueId>,
    ) {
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
    }

    fn lower_iadd(
        &mut self,
        raw: u64,
        op_b: ValueId,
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
        let op_a = self.read_u32(reg_field(raw, 8));
        let neg_b = ((raw >> 48) & 1) != 0;
        let neg_a = ((raw >> 49) & 1) != 0;
        let po = neg_a && neg_b;
        self.lower_iadd_core(dest, (op_a, op_b), neg_a, neg_b, po, guard);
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

    pub(super) fn lower_lop_core(
        &mut self,
        dest: u8,
        (mut op_a, mut op_b): (ValueId, ValueId),
        inv_a: bool,
        inv_b: bool,
        bit_op: u64,
        guard: Option<ValueId>,
    ) {
        if inv_a {
            op_a = self.emit(Some(IrType::U32), Inst::BitNot(op_a));
        }
        if inv_b {
            op_b = self.emit(Some(IrType::U32), Inst::BitNot(op_b));
        }
        let res = match bit_op {
            0 => self.emit(Some(IrType::U32), Inst::BitAnd(op_a, op_b)),
            1 => self.emit(Some(IrType::U32), Inst::BitOr(op_a, op_b)),
            2 => self.emit(Some(IrType::U32), Inst::BitXor(op_a, op_b)),
            _ => op_b,
        };
        self.write_u32(dest, res, guard);
    }

    fn lower_lop(
        &mut self,
        raw: u64,
        op_b: ValueId,
        guard: Option<ValueId>,
        offset: u32,
    ) -> Result<(), ShaderError> {
        if ((raw >> 43) & 1) != 0 || ((raw >> 47) & 1) != 0 || ((raw >> 48) & 7) != 7 {
            return Err(ShaderError::UnsupportedFeature {
                offset,
                detail: "LOP X/CC/dest_pred not supported",
            });
        }
        let dest = reg_field(raw, 0);
        let op_a = self.read_u32(reg_field(raw, 8));
        let inv_a = ((raw >> 39) & 1) != 0;
        let inv_b = ((raw >> 40) & 1) != 0;
        let bit_op = (raw >> 41) & 3;
        self.lower_lop_core(dest, (op_a, op_b), inv_a, inv_b, bit_op, guard);
        Ok(())
    }

    pub(super) fn eval_int_cmp(
        &mut self,
        op_a: ValueId,
        op_b: ValueId,
        compare_op: u64,
        signed: bool,
    ) -> ValueId {
        match compare_op {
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
        }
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
        let cmp_val = self.eval_int_cmp(op_a, op_b, (raw >> 49) & 7, signed);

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

    pub(super) fn lower_int_op(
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
                if ((raw >> 31) & 0xFF) != 0 {
                    return Err(ShaderError::UnsupportedFeature {
                        offset: off,
                        detail: "IADD3_reg shift or half-operand modifiers not supported",
                    });
                }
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
            other => self.lower_stage2_int_op(other, raw, guard, off)?,
        }
        Ok(())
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
                if ((raw >> 38) & 1) != 0 || ((raw >> 48) & 7) != 7 {
                    return Err(ShaderError::UnsupportedFeature {
                        offset: off,
                        detail: "LOP3 X or dest_pred not supported",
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
