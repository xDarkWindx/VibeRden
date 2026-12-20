//! Maxwell `SM_53` core integer/logic lowering (`IADD`, `IADD3`, `LOP`, `LOP3`, `ISETP`, and int dispatch).
//!
//! Bitfields verified against `Vibeden/src/shader_recompiler/frontend/maxwell/translate/impl/`.

use crate::contract::ShaderError;
use crate::frontend::maxwell::decode::MaxwellOpcode;
use crate::frontend::maxwell::lower::{FLAG_O, FLAG_Z, LowerCtx, PRED_PT, SrcForm, reg_field};
use crate::ir::{CmpOp, Inst, IrType, ValueId};

#[derive(Debug, Clone, Copy)]
pub(super) struct IaddMods {
    pub(super) neg_a: bool,
    pub(super) neg_b: bool,
    pub(super) po: bool,
}

#[derive(Debug, Clone, Copy)]
pub(super) struct IaddCarry {
    pub(super) sat: bool,
    pub(super) x: bool,
    pub(super) cc: bool,
}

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

    /// Sets zero, sign, carry and overflow from `res = op_a + op_b`.
    pub(super) fn write_add_flags(
        &mut self,
        (op_a, op_b): (ValueId, ValueId),
        res: ValueId,
        guard: Option<ValueId>,
    ) {
        let carry_out = self.emit(
            Some(IrType::U1),
            Inst::CmpU32 {
                op: CmpOp::Lt,
                signed: false,
                lhs: res,
                rhs: op_a,
            },
        );
        self.write_cc_carry(carry_out, guard);
        self.write_zero_sign_flags(res, guard);
        // Signed overflow: both operands differ in sign from the result.
        let diff_a = self.emit(Some(IrType::U32), Inst::BitXor(op_a, res));
        let diff_b = self.emit(Some(IrType::U32), Inst::BitXor(op_b, res));
        let both = self.emit(Some(IrType::U32), Inst::BitAnd(diff_a, diff_b));
        let zero = self.const_u32(0);
        let overflow = self.emit(
            Some(IrType::U1),
            Inst::CmpU32 {
                op: CmpOp::Lt,
                signed: true,
                lhs: both,
                rhs: zero,
            },
        );
        self.write_pred(FLAG_O, overflow, guard);
    }

    pub(super) fn lower_iadd_core(
        &mut self,
        dest: u8,
        (mut op_a, mut op_b): (ValueId, ValueId),
        mods: IaddMods,
        carry: IaddCarry,
        guard: Option<ValueId>,
        offset: u32,
    ) -> Result<(), ShaderError> {
        if carry.sat || (carry.x && mods.po) || (carry.cc && mods.po) || (carry.cc && carry.x) {
            return Err(ShaderError::UnsupportedFeature {
                offset,
                detail: "IADD SAT or unsupported X/CC/PO combination",
            });
        }
        let zero = self.const_u32(0);
        if !mods.po && mods.neg_b {
            op_b = self.emit(Some(IrType::U32), Inst::ISub(zero, op_b));
        }
        if !mods.po && mods.neg_a {
            op_a = self.emit(Some(IrType::U32), Inst::ISub(zero, op_a));
        }
        let mut res = self.emit(Some(IrType::U32), Inst::IAdd(op_a, op_b));
        if carry.cc {
            self.write_add_flags((op_a, op_b), res, guard);
        }
        if carry.x {
            let carry_u1 = self.read_cc_carry();
            let one = self.const_u32(1);
            let carry_u32 = self.emit(
                Some(IrType::U32),
                Inst::Select {
                    cond: carry_u1,
                    if_true: one,
                    if_false: zero,
                    ty: IrType::U32,
                },
            );
            res = self.emit(Some(IrType::U32), Inst::IAdd(res, carry_u32));
        }
        if mods.po {
            let one = self.const_u32(1);
            res = self.emit(Some(IrType::U32), Inst::IAdd(res, one));
        }
        self.write_u32(dest, res, guard);
        Ok(())
    }

    fn lower_iadd(
        &mut self,
        raw: u64,
        op_b: ValueId,
        guard: Option<ValueId>,
        offset: u32,
    ) -> Result<(), ShaderError> {
        let dest = reg_field(raw, 0);
        let op_a = self.read_u32(reg_field(raw, 8));
        let x = ((raw >> 43) & 1) != 0;
        let cc = ((raw >> 47) & 1) != 0;
        let neg_b = ((raw >> 48) & 1) != 0;
        let neg_a = ((raw >> 49) & 1) != 0;
        let sat = ((raw >> 50) & 1) != 0;
        let po = neg_a && neg_b;
        self.lower_iadd_core(
            dest,
            (op_a, op_b),
            IaddMods { neg_a, neg_b, po },
            IaddCarry { sat, x, cc },
            guard,
            offset,
        )
    }

    fn extract_int_half(
        &mut self,
        value: ValueId,
        half: u64,
        offset: u32,
    ) -> Result<ValueId, ShaderError> {
        match half {
            0 => Ok(value),
            1 => {
                let c0 = self.const_u32(0);
                let c16 = self.const_u32(16);
                Ok(self.emit(
                    Some(IrType::U32),
                    Inst::BitFieldExtract {
                        base: value,
                        offset: c0,
                        count: c16,
                        signed: false,
                    },
                ))
            }
            2 => {
                let c16 = self.const_u32(16);
                Ok(self.emit(
                    Some(IrType::U32),
                    Inst::BitFieldExtract {
                        base: value,
                        offset: c16,
                        count: c16,
                        signed: false,
                    },
                ))
            }
            _ => Err(ShaderError::UnsupportedFeature {
                offset,
                detail: "IADD3_reg invalid half-operand selector",
            }),
        }
    }

    fn lower_iadd3(
        &mut self,
        raw: u64,
        mut op_b: ValueId,
        shift: u64,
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
        if shift != 0 {
            let half_a = (raw >> 35) & 3;
            let half_b = (raw >> 33) & 3;
            let half_c = (raw >> 31) & 3;
            op_a = self.extract_int_half(op_a, half_a, offset)?;
            op_b = self.extract_int_half(op_b, half_b, offset)?;
            op_c = self.extract_int_half(op_c, half_c, offset)?;
        }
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
        let lhs_2 = match shift {
            0 => ab,
            1 => {
                // 33-bit RS IADD3 edge case: carry into bit 32 becomes bit 16 after >> 16.
                let carry = self.emit(
                    Some(IrType::U1),
                    Inst::CmpU32 {
                        op: CmpOp::Lt,
                        signed: false,
                        lhs: ab,
                        rhs: op_a,
                    },
                );
                let c16 = self.const_u32(16);
                let shifted = self.emit(Some(IrType::U32), Inst::ShrU(ab, c16));
                let c_hi = self.const_u32(0x1_0000);
                let shifted_with_carry = self.emit(Some(IrType::U32), Inst::IAdd(shifted, c_hi));
                self.emit(
                    Some(IrType::U32),
                    Inst::Select {
                        cond: carry,
                        if_true: shifted_with_carry,
                        if_false: shifted,
                        ty: IrType::U32,
                    },
                )
            }
            2 => {
                let c16 = self.const_u32(16);
                self.emit(Some(IrType::U32), Inst::Shl(ab, c16))
            }
            _ => {
                return Err(ShaderError::UnsupportedFeature {
                    offset,
                    detail: "IADD3_reg invalid shift mode",
                });
            }
        };
        let abc = self.emit(Some(IrType::U32), Inst::IAdd(lhs_2, op_c));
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
    ) -> ValueId {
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
        res
    }

    fn lower_lop(
        &mut self,
        raw: u64,
        op_b: ValueId,
        guard: Option<ValueId>,
        offset: u32,
    ) -> Result<(), ShaderError> {
        if ((raw >> 43) & 1) != 0 {
            return Err(ShaderError::UnsupportedFeature {
                offset,
                detail: "LOP X not supported",
            });
        }
        let dest = reg_field(raw, 0);
        let op_a = self.read_u32(reg_field(raw, 8));
        let inv_a = ((raw >> 39) & 1) != 0;
        let inv_b = ((raw >> 40) & 1) != 0;
        let bit_op = (raw >> 41) & 3;
        let result = self.lower_lop_core(dest, (op_a, op_b), inv_a, inv_b, bit_op, guard);
        let dest_pred = u8::try_from((raw >> 48) & 7).unwrap_or(7);
        if dest_pred != 7 {
            let zero = self.const_u32(0);
            let value = match (raw >> 44) & 3 {
                0 => self.const_bool(false),
                1 => self.const_bool(true),
                op => self.emit(
                    Some(IrType::U1),
                    Inst::CmpU32 {
                        op: if op == 2 { CmpOp::Eq } else { CmpOp::Ne },
                        signed: false,
                        lhs: result,
                        rhs: zero,
                    },
                ),
            };
            self.write_pred(dest_pred, value, guard);
        }
        if ((raw >> 47) & 1) != 0 {
            self.write_logic_flags(result, guard);
        }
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

    /// Evaluates an extended-precision integer comparison (`ISET.X` / `ISETP.X`) incorporating
    /// incoming `CC.C` (carry/no-borrow) and `CC.Z` (low-word equality) from a prior `.CC` op.
    pub(super) fn eval_ext_int_cmp(
        &mut self,
        op_a: ValueId,
        op_b: ValueId,
        compare_op: u64,
        signed: bool,
    ) -> ValueId {
        match compare_op {
            0 => self.const_bool(false),
            7 => self.const_bool(true),
            _ => {
                let carry = self.read_cc_carry();
                let z_flag = self.read_pred(FLAG_Z, false);
                let eq_hi = self.emit(
                    Some(IrType::U1),
                    Inst::CmpU32 {
                        op: CmpOp::Eq,
                        signed: false,
                        lhs: op_a,
                        rhs: op_b,
                    },
                );
                match compare_op {
                    1 => {
                        // LT: (a < b) || (a == b && !C)
                        let lt = self.emit(
                            Some(IrType::U1),
                            Inst::CmpU32 {
                                op: CmpOp::Lt,
                                signed,
                                lhs: op_a,
                                rhs: op_b,
                            },
                        );
                        let not_c = self.emit(Some(IrType::U1), Inst::LogicalNot(carry));
                        let eq_and = self.emit(Some(IrType::U1), Inst::LogicalAnd(eq_hi, not_c));
                        self.emit(Some(IrType::U1), Inst::LogicalOr(lt, eq_and))
                    }
                    2 => {
                        // EQ: (a == b) && Z
                        self.emit(Some(IrType::U1), Inst::LogicalAnd(eq_hi, z_flag))
                    }
                    3 => {
                        // LE: (a < b) || (a == b && (!C || Z))
                        let lt = self.emit(
                            Some(IrType::U1),
                            Inst::CmpU32 {
                                op: CmpOp::Lt,
                                signed,
                                lhs: op_a,
                                rhs: op_b,
                            },
                        );
                        let not_c = self.emit(Some(IrType::U1), Inst::LogicalNot(carry));
                        let lo_le = self.emit(Some(IrType::U1), Inst::LogicalOr(not_c, z_flag));
                        let eq_and = self.emit(Some(IrType::U1), Inst::LogicalAnd(eq_hi, lo_le));
                        self.emit(Some(IrType::U1), Inst::LogicalOr(lt, eq_and))
                    }
                    4 => {
                        // GT: (a > b) || (a == b && C && !Z)
                        let gt = self.emit(
                            Some(IrType::U1),
                            Inst::CmpU32 {
                                op: CmpOp::Gt,
                                signed,
                                lhs: op_a,
                                rhs: op_b,
                            },
                        );
                        let not_z = self.emit(Some(IrType::U1), Inst::LogicalNot(z_flag));
                        let lo_gt = self.emit(Some(IrType::U1), Inst::LogicalAnd(carry, not_z));
                        let eq_and = self.emit(Some(IrType::U1), Inst::LogicalAnd(eq_hi, lo_gt));
                        self.emit(Some(IrType::U1), Inst::LogicalOr(gt, eq_and))
                    }
                    5 => {
                        // NE: (a != b) || !Z
                        let ne = self.emit(
                            Some(IrType::U1),
                            Inst::CmpU32 {
                                op: CmpOp::Ne,
                                signed: false,
                                lhs: op_a,
                                rhs: op_b,
                            },
                        );
                        let not_z = self.emit(Some(IrType::U1), Inst::LogicalNot(z_flag));
                        self.emit(Some(IrType::U1), Inst::LogicalOr(ne, not_z))
                    }
                    6 => {
                        // GE: (a > b) || (a == b && C)
                        let gt = self.emit(
                            Some(IrType::U1),
                            Inst::CmpU32 {
                                op: CmpOp::Gt,
                                signed,
                                lhs: op_a,
                                rhs: op_b,
                            },
                        );
                        let eq_and = self.emit(Some(IrType::U1), Inst::LogicalAnd(eq_hi, carry));
                        self.emit(Some(IrType::U1), Inst::LogicalOr(gt, eq_and))
                    }
                    _ => self.const_bool(true),
                }
            }
        }
    }

    fn lower_isetp(
        &mut self,
        raw: u64,
        op_b: ValueId,
        guard: Option<ValueId>,
        offset: u32,
    ) -> Result<(), ShaderError> {
        let x = ((raw >> 43) & 1) != 0;
        let dest_b = u8::try_from(raw & 7).unwrap_or(PRED_PT);
        let dest_a = u8::try_from((raw >> 3) & 7).unwrap_or(PRED_PT);
        let op_a = self.read_u32(reg_field(raw, 8));
        let signed = ((raw >> 48) & 1) != 0;
        let compare_op = (raw >> 49) & 7;
        let cmp_val = if x {
            self.eval_ext_int_cmp(op_a, op_b, compare_op, signed)
        } else {
            self.eval_int_cmp(op_a, op_b, compare_op, signed)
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

    pub(super) fn lower_int_op(
        &mut self,
        opcode: MaxwellOpcode,
        raw: u64,
        guard: Option<ValueId>,
        off: u32,
    ) -> Result<(), ShaderError> {
        match opcode {
            MaxwellOpcode::IaddReg | MaxwellOpcode::IaddCbuf | MaxwellOpcode::IaddImm => {
                let form = match opcode {
                    MaxwellOpcode::IaddReg => SrcForm::Reg,
                    MaxwellOpcode::IaddCbuf => SrcForm::Cbuf,
                    _ => SrcForm::Imm20,
                };
                let b = self.read_src_u32(form, raw, off)?;
                self.lower_iadd(raw, b, guard, off)?;
            }
            MaxwellOpcode::Iadd3Reg | MaxwellOpcode::Iadd3Cbuf | MaxwellOpcode::Iadd3Imm => {
                let form = match opcode {
                    MaxwellOpcode::Iadd3Reg => SrcForm::Reg,
                    MaxwellOpcode::Iadd3Cbuf => SrcForm::Cbuf,
                    _ => SrcForm::Imm20,
                };
                let b = self.read_src_u32(form, raw, off)?;
                let shift = if opcode == MaxwellOpcode::Iadd3Reg {
                    let half_a = (raw >> 35) & 3;
                    let half_b = (raw >> 33) & 3;
                    let half_c = (raw >> 31) & 3;
                    let s = (raw >> 37) & 3;
                    if s == 3 || half_a == 3 || half_b == 3 || half_c == 3 {
                        return Err(ShaderError::UnsupportedFeature {
                            offset: off,
                            detail: "IADD3_reg invalid shift or half-operand modifier",
                        });
                    }
                    if s == 0 && (half_a != 0 || half_b != 0 || half_c != 0) {
                        // Half selectors apply even when shift == 0.
                        let dest = reg_field(raw, 0);
                        let mut op_a = self.read_u32(reg_field(raw, 8));
                        let mut op_b = b;
                        let mut op_c = self.read_u32(reg_field(raw, 39));
                        op_a = self.extract_int_half(op_a, half_a, off)?;
                        op_b = self.extract_int_half(op_b, half_b, off)?;
                        op_c = self.extract_int_half(op_c, half_c, off)?;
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
                        if ((raw >> 47) & 1) != 0 || ((raw >> 48) & 1) != 0 {
                            return Err(ShaderError::UnsupportedFeature {
                                offset: off,
                                detail: "IADD3 CC/X not supported",
                            });
                        }
                        let ab = self.emit(Some(IrType::U32), Inst::IAdd(op_a, op_b));
                        let abc = self.emit(Some(IrType::U32), Inst::IAdd(ab, op_c));
                        self.write_u32(dest, abc, guard);
                        return Ok(());
                    }
                    s
                } else {
                    0
                };
                self.lower_iadd3(raw, b, shift, guard, off)?;
            }
            MaxwellOpcode::LopReg | MaxwellOpcode::LopCbuf | MaxwellOpcode::LopImm => {
                let form = match opcode {
                    MaxwellOpcode::LopReg => SrcForm::Reg,
                    MaxwellOpcode::LopCbuf => SrcForm::Cbuf,
                    _ => SrcForm::Imm20,
                };
                let b = self.read_src_u32(form, raw, off)?;
                self.lower_lop(raw, b, guard, off)?;
            }
            MaxwellOpcode::Lop3Reg | MaxwellOpcode::Lop3Cbuf | MaxwellOpcode::Lop3Imm => {
                self.lower_lop3(opcode, raw, guard, off)?;
            }
            MaxwellOpcode::SelReg | MaxwellOpcode::SelCbuf | MaxwellOpcode::SelImm => {
                let op_a = self.read_u32(reg_field(raw, 8));
                let form = match opcode {
                    MaxwellOpcode::SelReg => SrcForm::Reg,
                    MaxwellOpcode::SelCbuf => SrcForm::Cbuf,
                    _ => SrcForm::Imm20,
                };
                let op_b = self.read_src_u32(form, raw, off)?;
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
            MaxwellOpcode::IsetpReg | MaxwellOpcode::IsetpCbuf | MaxwellOpcode::IsetpImm => {
                let form = match opcode {
                    MaxwellOpcode::IsetpReg => SrcForm::Reg,
                    MaxwellOpcode::IsetpCbuf => SrcForm::Cbuf,
                    _ => SrcForm::Imm20,
                };
                let b = self.read_src_u32(form, raw, off)?;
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
        let (b, lut, dest_pred) = match opcode {
            MaxwellOpcode::Lop3Reg => {
                if ((raw >> 38) & 1) != 0 {
                    return Err(ShaderError::UnsupportedFeature {
                        offset: off,
                        detail: "LOP3 X not supported",
                    });
                }
                let lut = u8::try_from((raw >> 28) & 0xFF).unwrap_or(0);
                let dp = u8::try_from((raw >> 48) & 7).unwrap_or(PRED_PT);
                (self.read_u32(reg_field(raw, 20)), lut, Some(dp))
            }
            MaxwellOpcode::Lop3Cbuf => {
                let lut = u8::try_from((raw >> 48) & 0xFF).unwrap_or(0);
                (self.read_cbuf_u32(raw, off)?, lut, None)
            }
            _ => {
                let lut = u8::try_from((raw >> 48) & 0xFF).unwrap_or(0);
                (self.read_imm20_u32(raw), lut, None)
            }
        };
        let res = self.eval_lop3(a, b, c, lut);
        self.write_u32(reg_field(raw, 0), res, guard);
        if let Some(dp) = dest_pred
            && dp != PRED_PT
        {
            let zero = self.const_u32(0);
            let pred_val = match (raw >> 36) & 3 {
                0 => self.const_bool(false),
                1 => self.const_bool(true),
                2 => self.emit(
                    Some(IrType::U1),
                    Inst::CmpU32 {
                        op: CmpOp::Eq,
                        signed: false,
                        lhs: res,
                        rhs: zero,
                    },
                ),
                _ => self.emit(
                    Some(IrType::U1),
                    Inst::CmpU32 {
                        op: CmpOp::Ne,
                        signed: false,
                        lhs: res,
                        rhs: zero,
                    },
                ),
            };
            self.write_pred(dp, pred_val, guard);
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use crate::contract::{ShaderError, TranslateConfig};
    use crate::frontend::maxwell::{lower_maxwell, pack_bundles};
    use crate::header::MaxwellHeader;
    use crate::ir::{CmpOp, Inst};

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
    fn lop3_reg_dest_pred_all_four_ops_and_fail_closed() {
        let mov32i = |dst: u64, val: u32| {
            (0x0100u64 << 48) | (u64::from(val) << 20) | PT | (0xFu64 << 12) | dst
        };
        // LOP3.LUT P0, R3, R0, R1, R2, 0xEA, pred_op
        let lop3_p = |dp: u64, pop: u64| {
            (0x5BE0u64 << 48)
                | (dp << 48)
                | (2u64 << 39)
                | (pop << 36)
                | (0xEAu64 << 28)
                | (1u64 << 20)
                | PT
                | 3
        };
        let sel_from_p0 = (0x5CA0u64 << 48) | PT | (1u64 << 20); // SEL R0, R0, R1, P0

        let f_insts = lower_fs(&[mov32i(0, 5), lop3_p(0, 0), sel_from_p0, EXIT]).unwrap();
        assert!(f_insts.contains(&Inst::ConstBool(false)));
        assert!(!f_insts.iter().any(|i| matches!(i, Inst::CmpU32 { .. })));

        let t_insts = lower_fs(&[mov32i(0, 5), lop3_p(0, 1), sel_from_p0, EXIT]).unwrap();
        assert!(t_insts.contains(&Inst::ConstBool(true)));
        assert!(!t_insts.iter().any(|i| matches!(i, Inst::CmpU32 { .. })));

        let z_insts = lower_fs(&[mov32i(0, 5), lop3_p(0, 2), sel_from_p0, EXIT]).unwrap();
        assert!(z_insts.iter().any(|i| matches!(
            i,
            Inst::CmpU32 {
                op: CmpOp::Eq,
                signed: false,
                ..
            }
        )));

        let nz_insts = lower_fs(&[mov32i(0, 5), lop3_p(0, 3), sel_from_p0, EXIT]).unwrap();
        assert!(nz_insts.iter().any(|i| matches!(
            i,
            Inst::CmpU32 {
                op: CmpOp::Ne,
                signed: false,
                ..
            }
        )));

        // dest_pred == PT (7) emits no predicate compare.
        let pt_insts = lower_fs(&[mov32i(0, 5), lop3_p(7, 2), EXIT]).unwrap();
        assert!(!pt_insts.iter().any(|i| matches!(i, Inst::CmpU32 { .. })));

        // X (bit 38) and CC (bit 47) stay fail-closed.
        assert!(lower_fs(&[lop3_p(0, 2) | (1u64 << 38), EXIT]).is_err());
        assert!(lower_fs(&[lop3_p(0, 2) | (1u64 << 47), EXIT]).is_err());
    }

    #[test]
    fn iadd_cc_and_x_track_carry_across_straight_line_branch_and_cfg() {
        let mov32i = |dst: u64, val: u32| {
            (0x0100u64 << 48) | (u64::from(val) << 20) | PT | (0xFu64 << 12) | dst
        };
        // IADD.CC R2, R0, R1 (bit 47 = CC)
        let iadd_cc = (0x5C10u64 << 48) | (1u64 << 47) | PT | (1u64 << 20) | 2;
        // IADD.X R3, R4, R5 (bit 43 = X)
        let iadd_x = (0x5C10u64 << 48) | (1u64 << 43) | PT | (5u64 << 20) | (4u64 << 8) | 3;

        // Straight-line CC -> X + predicated CC.
        let iadd_cc_p0 = (0x5C10u64 << 48) | (1u64 << 47) | (1u64 << 20) | 2; // @P0 IADD.CC
        let sl = lower_fs(&[
            mov32i(0, u32::MAX),
            mov32i(1, 1),
            iadd_cc,
            iadd_cc_p0,
            iadd_x,
            EXIT,
        ])
        .unwrap();
        assert!(sl.iter().any(|i| matches!(
            i,
            Inst::CmpU32 {
                op: CmpOp::Lt,
                signed: false,
                ..
            }
        )));
        assert!(
            sl.iter()
                .filter(|i| matches!(i, Inst::Select { .. }))
                .count()
                >= 2
        );

        // Forward branch joining divergent CC.C must emit a U1 Phi.
        let bra_p0_skip1 = (0xE240u64 << 48) | (16u64 << 20) | 0x0F;
        let br = lower_fs(&[
            mov32i(0, u32::MAX),
            mov32i(1, 1),
            bra_p0_skip1,
            iadd_cc,
            iadd_x,
            EXIT,
        ])
        .unwrap();
        assert!(br.iter().any(|i| matches!(
            i,
            Inst::Phi {
                ty: crate::ir::IrType::U1,
                ..
            }
        )));

        // General CFG loop (backward BRA) must persist CC.C via StoreLocal/LoadLocal.
        let bra_back = (0xE240u64 << 48) | (0xFF_FFF0u64 << 20) | 0x0F; // @P0 BRA -16
        let cfg_insts = lower_fs(&[
            mov32i(0, u32::MAX),
            mov32i(1, 1),
            iadd_cc,
            iadd_x,
            bra_back,
            EXIT,
        ])
        .unwrap();
        assert!(
            cfg_insts
                .iter()
                .any(|i| matches!(i, Inst::StoreLocal { .. }))
        );
        assert!(cfg_insts.iter().any(|i| matches!(i, Inst::LoadLocal(_))));

        // Fail-closed combinations: SAT, CC+X, CC+PO, X+PO.
        for bad_mask in [
            1u64 << 50,
            (1u64 << 47) | (1u64 << 43),
            (1u64 << 47) | (3u64 << 48),
            (1u64 << 43) | (3u64 << 48),
        ] {
            assert!(matches!(
                lower_fs(&[(0x5C10u64 << 48) | bad_mask | PT, EXIT]),
                Err(ShaderError::UnsupportedFeature { .. })
            ));
        }
    }
}
