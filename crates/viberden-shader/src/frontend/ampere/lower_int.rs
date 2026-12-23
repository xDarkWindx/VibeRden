//! Ampere `SM_86`/`SM_87` integer & uniform-integer ALU lowering (`IADD3`/`UIADD3`, `IMAD`/`UIMAD`,
//! `IMAD.HI`, `IMAD.WIDE`, `IMNMX`/`UIMNMX`, `IABS`, `LOP3`/`ULOP3`, `ISETP`/`UISETP`, `LEA`/`ULEA`,
//! `SHF`/`USHF`, `PRMT`/`UPRMT`, `SGXT`/`USGXT`, `BMSK`/`UBMSK`, `POPC`/`UPOPC`, `FLO`/`UFLO`,
//! `BREV`/`UBREV`, `PLOP3`/`UPLOP3`, `IDP`).
//!
//! Bitfields verified against `Vibeden/src/shader_recompiler/frontend/ampere/{ops_alu,ops_int}.cpp`, and
//! the `SHF` types against `lowering/shift.h` there: its `ops_int.cpp` stops 64-bit shifts at 32.

use crate::contract::ShaderError;
use crate::frontend::ampere::decode::{
    AmpereInsn, Operand, OperandKind, PRED_PT, REG_RZ, UREG_URZ, extract_source,
};
use crate::frontend::ampere::lower::{AmpereLowerCtx, CbufOrigin};
use crate::ir::{CmpOp, Inst, IrType, ValueId, split_table_entry};

impl AmpereLowerCtx<'_> {
    fn ineg(&mut self, v: ValueId) -> ValueId {
        let zero = self.const_u32(0);
        self.emit(Some(IrType::U32), Inst::ISub(zero, v))
    }

    fn u32_add_with_carry(&mut self, a: ValueId, b: ValueId) -> (ValueId, ValueId) {
        let sum = self.emit(Some(IrType::U32), Inst::IAdd(a, b));
        let lt = self.emit(
            Some(IrType::U1),
            Inst::CmpU32 {
                op: CmpOp::Lt,
                signed: false,
                lhs: sum,
                rhs: a,
            },
        );
        let one = self.const_u32(1);
        let zero = self.const_u32(0);
        let carry = self.emit(
            Some(IrType::U32),
            Inst::Select {
                cond: lt,
                if_true: one,
                if_false: zero,
                ty: IrType::U32,
            },
        );
        (sum, carry)
    }

    /// Origin of the sum of `terms` written to `dst`: the only one of them that is a pointer.
    ///
    /// Several terms may come from constant buffers, because offsets and strides do too. The
    /// pointer is then the one some other access already goes through, or else the one that is not
    /// a constant of the compiler. When that leaves none or more than one, the sum has no origin: a
    /// guess would enter `known_ssbos` and decide later sums.
    fn sum_origin(&self, dst: u8, uniform: bool, terms: &[Operand]) -> Option<CbufOrigin> {
        let mut origins: Vec<CbufOrigin> = Vec::with_capacity(terms.len());
        for term in terms {
            let origin = if term.negate {
                None
            } else {
                self.operand_origin(*term)
            };
            match origin {
                Some(origin) => {
                    if !origins.iter().any(|o| o.base() == origin.base()) {
                        origins.push(origin);
                    }
                }
                None => {
                    if self.awaits_origin(dst, uniform, term.kind) {
                        return None;
                    }
                }
            }
        }
        let known = |o: &CbufOrigin| self.known_ssbos.contains(&o.base());
        if origins.len() > 1 {
            // Data loaded from a buffer looks like an entry of a table. It is one only when some
            // access uses it as an address.
            origins.retain(|o| !o.is_table_entry() || known(o));
        }
        if origins.len() > 1 && origins.iter().any(known) {
            origins.retain(known);
        }
        if origins.len() > 1 {
            origins.retain(|o| !o.is_compiler_constant());
        }
        let &[origin] = origins.as_slice() else {
            return None;
        };
        let (bank, byte_offset) = origin.base();
        Some(CbufOrigin::Based { bank, byte_offset })
    }

    /// Whether `term` is the value `dst` had when the block began, whose origin the first passes do
    /// not know (`R_ptr += stride` in a loop). The other terms must not pass for the pointer then,
    /// or the stride would enter `known_ssbos`.
    fn awaits_origin(&self, dst: u8, uniform: bool, term: OperandKind) -> bool {
        if !self.suppress_live_in_cbuf || !self.use_locals {
            return false;
        }
        match term {
            OperandKind::Reg(r) if !uniform => {
                r != REG_RZ && r == dst && !self.block_written_regs.contains(&dst)
            }
            OperandKind::Ureg(u) if uniform => {
                u != UREG_URZ && u == dst && !self.block_written_uregs.contains(&dst)
            }
            _ => false,
        }
    }

    /// The other factor of a product with the constant 1.
    ///
    /// Compilers write a 64-bit sum as `IMAD.WIDE.U32 R, 1, x, y`, so the pointer can be the factor
    /// as well as the addend.
    fn factor_of_one(&self, a: Operand, b: Operand) -> Option<Operand> {
        if self.is_one(a) {
            Some(b)
        } else {
            self.is_one(b).then_some(a)
        }
    }

    pub(super) fn lower_iadd3(
        &mut self,
        insn: &AmpereInsn,
        uniform: bool,
        guard: Option<ValueId>,
    ) -> Result<(), ShaderError> {
        let dst = u8::try_from(insn.bits(16, if uniform { 6 } else { 8 })).unwrap_or(255);
        let a = extract_source(insn, 0, uniform, true)?;
        let b = extract_source(insn, 1, uniform, true)?;
        let c = extract_source(insn, 2, uniform, true)?;
        let extended = c.abs;
        let carry1_idx = u8::try_from(insn.bits(77, 3)).unwrap_or(PRED_PT);
        let carry1_neg = insn.bits(80, 1) != 0;
        let ovf0 = u8::try_from(insn.bits(81, 3)).unwrap_or(PRED_PT);
        let ovf1 = u8::try_from(insn.bits(84, 3)).unwrap_or(PRED_PT);
        let carry0_idx = u8::try_from(insn.bits(87, 3)).unwrap_or(PRED_PT);
        let carry0_neg = insn.bits(90, 1) != 0;

        let origin = self.sum_origin(dst, uniform, &[a, b, c]);

        let mut op_a = self.eval_operand_u32(a, insn.offset)?;
        let mut op_b = self.eval_operand_u32(b, insn.offset)?;
        let mut op_c = self.eval_operand_u32(c, insn.offset)?;

        if !extended && ovf0 == PRED_PT && ovf1 == PRED_PT {
            if a.negate {
                op_a = self.ineg(op_a);
            }
            if b.negate {
                op_b = self.ineg(op_b);
            }
            if c.negate {
                op_c = self.ineg(op_c);
            }
            let ab = self.emit(Some(IrType::U32), Inst::IAdd(op_a, op_b));
            let res = self.emit(Some(IrType::U32), Inst::IAdd(ab, op_c));
            self.write_dst_with_origin(dst, res, uniform, guard, origin);
            return Ok(());
        }

        // Full 32-bit + carry-out implementation (no Int64 capability required).
        let prep_term = |ctx: &mut Self, val: ValueId, neg: bool| -> (ValueId, ValueId) {
            if !neg {
                let z = ctx.const_u32(0);
                return (val, z);
            }
            if extended {
                let inv = ctx.emit(Some(IrType::U32), Inst::BitNot(val));
                let z = ctx.const_u32(0);
                (inv, z)
            } else {
                // Two's complement (~x + 1) produces a carry of 1 when x == 0.
                let zero = ctx.const_u32(0);
                let one = ctx.const_u32(1);
                let neg_v = ctx.emit(Some(IrType::U32), Inst::ISub(zero, val));
                let is_zero = ctx.emit(
                    Some(IrType::U1),
                    Inst::CmpU32 {
                        op: CmpOp::Eq,
                        signed: false,
                        lhs: val,
                        rhs: zero,
                    },
                );
                let extra = ctx.emit(
                    Some(IrType::U32),
                    Inst::Select {
                        cond: is_zero,
                        if_true: one,
                        if_false: zero,
                        ty: IrType::U32,
                    },
                );
                (neg_v, extra)
            }
        };

        let (ta, ca) = prep_term(self, op_a, a.negate);
        let (tb, cb) = prep_term(self, op_b, b.negate);
        let (tc, cc) = prep_term(self, op_c, c.negate);

        let (s0, k0) = self.u32_add_with_carry(ta, tb);
        let (mut sum, k1) = self.u32_add_with_carry(s0, tc);
        let mut total_carry = self.emit(Some(IrType::U32), Inst::IAdd(ca, cb));
        total_carry = self.emit(Some(IrType::U32), Inst::IAdd(total_carry, cc));
        total_carry = self.emit(Some(IrType::U32), Inst::IAdd(total_carry, k0));
        total_carry = self.emit(Some(IrType::U32), Inst::IAdd(total_carry, k1));

        if extended {
            let one = self.const_u32(1);
            let zero = self.const_u32(0);
            let p0 = self.read_pred_dp(carry0_idx, carry0_neg, uniform);
            let c0_val = self.emit(
                Some(IrType::U32),
                Inst::Select {
                    cond: p0,
                    if_true: one,
                    if_false: zero,
                    ty: IrType::U32,
                },
            );
            let (s2, k2) = self.u32_add_with_carry(sum, c0_val);
            sum = s2;
            total_carry = self.emit(Some(IrType::U32), Inst::IAdd(total_carry, k2));

            let p1 = self.read_pred_dp(carry1_idx, carry1_neg, uniform);
            let c1_val = self.emit(
                Some(IrType::U32),
                Inst::Select {
                    cond: p1,
                    if_true: one,
                    if_false: zero,
                    ty: IrType::U32,
                },
            );
            let (s3, k3) = self.u32_add_with_carry(sum, c1_val);
            sum = s3;
            total_carry = self.emit(Some(IrType::U32), Inst::IAdd(total_carry, k3));
        }

        self.write_dst_with_origin(dst, sum, uniform, guard, origin);
        if ovf0 != PRED_PT {
            let zero = self.const_u32(0);
            let has_carry = self.emit(
                Some(IrType::U1),
                Inst::CmpU32 {
                    op: CmpOp::Ne,
                    signed: false,
                    lhs: total_carry,
                    rhs: zero,
                },
            );
            self.write_pred_dp(ovf0, has_carry, uniform, guard);
        }
        if ovf1 != PRED_PT {
            let two = self.const_u32(2);
            let has_carry2 = self.emit(
                Some(IrType::U1),
                Inst::CmpU32 {
                    op: CmpOp::Ge,
                    signed: false,
                    lhs: total_carry,
                    rhs: two,
                },
            );
            self.write_pred_dp(ovf1, has_carry2, uniform, guard);
        }
        Ok(())
    }

    pub(super) fn lower_imad(
        &mut self,
        insn: &AmpereInsn,
        uniform: bool,
        guard: Option<ValueId>,
    ) -> Result<(), ShaderError> {
        let dst = u8::try_from(insn.bits(16, if uniform { 6 } else { 8 })).unwrap_or(255);
        let a = extract_source(insn, 0, uniform, false)?;
        let b = extract_source(insn, 1, uniform, true)?;
        let c = extract_source(insn, 2, uniform, true)?;
        let neg_a = insn.bits(72, 1) != 0;
        let extended = insn.bits(74, 1) != 0;
        let carry_out = u8::try_from(insn.bits(81, 3)).unwrap_or(PRED_PT);
        let carry_idx = u8::try_from(insn.bits(87, 3)).unwrap_or(PRED_PT);
        let carry_neg = insn.bits(90, 1) != 0;

        let mut op_a = self.eval_operand_u32(a, insn.offset)?;
        let mut op_b = self.eval_operand_u32(b, insn.offset)?;
        let mut op_c = self.eval_operand_u32(c, insn.offset)?;
        let factor = self.factor_of_one(a, b).filter(|_| !neg_a && !b.negate);
        if neg_a {
            op_a = self.ineg(op_a);
        }
        if b.negate {
            op_b = self.ineg(op_b);
        }
        if c.negate {
            op_c = if extended {
                self.emit(Some(IrType::U32), Inst::BitNot(op_c))
            } else {
                self.ineg(op_c)
            };
        }
        let prod = self.emit(Some(IrType::U32), Inst::IMul(op_a, op_b));
        let (mut sum, mut carry) = self.u32_add_with_carry(prod, op_c);
        if extended {
            let p = self.read_pred_dp(carry_idx, carry_neg, uniform);
            let one = self.const_u32(1);
            let zero = self.const_u32(0);
            let cin = self.emit(
                Some(IrType::U32),
                Inst::Select {
                    cond: p,
                    if_true: one,
                    if_false: zero,
                    ty: IrType::U32,
                },
            );
            let (s2, k2) = self.u32_add_with_carry(sum, cin);
            sum = s2;
            carry = self.emit(Some(IrType::U32), Inst::BitOr(carry, k2));
        }

        let origin = if c.is_zero_reg() {
            // A copy: `IMAD dst, src, 1, RZ`.
            factor.and_then(|factor| self.operand_origin(factor))
        } else {
            let terms = [Some(c), factor];
            let terms: Vec<_> = terms.into_iter().flatten().collect();
            self.sum_origin(dst, uniform, &terms)
        };

        self.write_dst_with_origin(dst, sum, uniform, guard, origin);
        if carry_out != PRED_PT {
            let zero = self.const_u32(0);
            let has_c = self.emit(
                Some(IrType::U1),
                Inst::CmpU32 {
                    op: CmpOp::Ne,
                    signed: false,
                    lhs: carry,
                    rhs: zero,
                },
            );
            self.write_pred_dp(carry_out, has_c, uniform, guard);
        }
        Ok(())
    }

    pub(super) fn lower_imad_hi(
        &mut self,
        insn: &AmpereInsn,
        guard: Option<ValueId>,
    ) -> Result<(), ShaderError> {
        self.lower_imad_wide_or_hi(insn, false, false, guard)
    }

    pub(super) fn lower_imad_wide(
        &mut self,
        insn: &AmpereInsn,
        uniform: bool,
        guard: Option<ValueId>,
    ) -> Result<(), ShaderError> {
        self.lower_imad_wide_or_hi(insn, uniform, true, guard)
    }

    /// Lowers Ampere `IMAD.WIDE` (`0x025`/`0x0A5`, writes 64-bit `dst:dst+1`) and `IMAD.HI`
    /// (`0x027`, writes high 32-bit `dst`). Both add a 64-bit addend `c_lo:c_hi` to the 64-bit
    /// product `a * b` and optionally emit the 65-bit carry-out predicate at bits `81..84`.
    fn lower_imad_wide_or_hi(
        &mut self,
        insn: &AmpereInsn,
        uniform: bool,
        wide: bool,
        guard: Option<ValueId>,
    ) -> Result<(), ShaderError> {
        let dst = u8::try_from(insn.bits(16, if uniform { 6 } else { 8 })).unwrap_or(255);
        let zero_reg = if uniform { UREG_URZ } else { REG_RZ };
        let limit = if uniform { 62u8 } else { 254u8 };
        if wide && dst != zero_reg && (!dst.is_multiple_of(2) || dst >= limit) {
            return Err(ShaderError::UnsupportedFeature {
                offset: insn.offset,
                detail: "Ampere IMAD.WIDE unaligned destination register pair",
            });
        }
        let a = extract_source(insn, 0, uniform, false)?;
        let b = extract_source(insn, 1, uniform, true)?;
        let c = extract_source(insn, 2, uniform, true)?;
        let signed = insn.bits(73, 1) != 0;
        let carry_out = u8::try_from(insn.bits(81, 3)).unwrap_or(PRED_PT);
        let op_a = self.eval_operand_u32(a, insn.offset)?;
        let op_b = self.eval_operand_u32(b, insn.offset)?;
        let c_lo = self.eval_operand_u32(c, insn.offset)?;
        let c_hi = match c.kind {
            OperandKind::Reg(r) if r == REG_RZ => self.const_u32(0),
            OperandKind::Ureg(ur) if ur == UREG_URZ => self.const_u32(0),
            OperandKind::Reg(r) if r.is_multiple_of(2) && r < 254 => {
                self.read_u32(r.saturating_add(1))
            }
            OperandKind::Ureg(ur) if ur.is_multiple_of(2) && ur < 62 => {
                self.read_ur(ur.saturating_add(1))
            }
            OperandKind::Cbuf { bank, byte_offset } => {
                self.read_cbuf_u32(bank, byte_offset.saturating_add(4), insn.offset)?
            }
            OperandKind::Imm(v) => self.const_u32(if signed && v.cast_signed() < 0 {
                u32::MAX
            } else {
                0
            }),
            _ => {
                return Err(ShaderError::UnsupportedFeature {
                    offset: insn.offset,
                    detail: if wide {
                        "Ampere IMAD.WIDE unsupported 64-bit addend"
                    } else {
                        "Ampere IMAD.HI unsupported 64-bit addend"
                    },
                });
            }
        };
        let prod_lo = self.emit(Some(IrType::U32), Inst::IMul(op_a, op_b));
        let prod_hi = if signed {
            self.emit(Some(IrType::U32), Inst::SMulHi(op_a, op_b))
        } else {
            self.emit(Some(IrType::U32), Inst::UMulHi(op_a, op_b))
        };
        let (sum_lo, carry_lo) = self.u32_add_with_carry(prod_lo, c_lo);
        let (hi_base, carry_hi1) = self.u32_add_with_carry(prod_hi, c_hi);
        let (sum_hi, carry_hi2) = self.u32_add_with_carry(hi_base, carry_lo);

        if wide {
            if dst != zero_reg {
                let terms = [Some(c), self.factor_of_one(a, b).filter(|_| !b.negate)];
                let terms: Vec<_> = terms.into_iter().flatten().collect();
                let lo_orig = self.sum_origin(dst, uniform, &terms);
                let hi_orig = match c.kind {
                    OperandKind::Cbuf { bank, byte_offset } if byte_offset.is_multiple_of(4) => {
                        Some(CbufOrigin::Exact {
                            bank,
                            byte_offset: byte_offset.saturating_add(4),
                        })
                    }
                    OperandKind::Reg(r) if r < 254 => self.reg_origin(r.saturating_add(1)),
                    OperandKind::Ureg(ur) if ur < 62 => self.ureg_origin(ur.saturating_add(1)),
                    _ => None,
                };
                self.write_dst_with_origin(dst, sum_lo, uniform, guard, lo_orig);
                self.write_dst_with_origin(dst.saturating_add(1), sum_hi, uniform, guard, hi_orig);
            }
        } else {
            self.write_dst(dst, sum_hi, uniform, guard);
        }

        if carry_out != PRED_PT {
            let carry_total = self.emit(Some(IrType::U32), Inst::BitOr(carry_hi1, carry_hi2));
            let zero = self.const_u32(0);
            let has_c = self.emit(
                Some(IrType::U1),
                Inst::CmpU32 {
                    op: CmpOp::Ne,
                    signed: false,
                    lhs: carry_total,
                    rhs: zero,
                },
            );
            self.write_pred_dp(carry_out, has_c, uniform, guard);
        }
        Ok(())
    }

    pub(super) fn lower_lop3(
        &mut self,
        insn: &AmpereInsn,
        uniform: bool,
        guard: Option<ValueId>,
    ) -> Result<(), ShaderError> {
        let dst = u8::try_from(insn.bits(16, if uniform { 6 } else { 8 })).unwrap_or(255);
        let a = extract_source(insn, 0, uniform, false)?;
        let b = extract_source(insn, 1, uniform, false)?;
        let c = extract_source(insn, 2, uniform, false)?;
        let lut = insn.bits(72, 8);
        let pred_dst = u8::try_from(insn.bits(81, 3)).unwrap_or(PRED_PT);
        let op_a = self.eval_operand_u32(a, insn.offset)?;
        let op_b = self.eval_operand_u32(b, insn.offset)?;
        let op_c = self.eval_operand_u32(c, insn.offset)?;

        let result = self.eval_lut32(op_a, op_b, op_c, lut);

        // Preserve cbuf provenance through LOP3 copy/OR patterns (used for bindless handles).
        let origin = match lut {
            0xF0 => self.operand_origin(a),
            0xCC => self.operand_origin(b),
            0xAA => self.operand_origin(c),
            0xFC => merge_or_origins(self.operand_origin(a), self.operand_origin(b)),
            0xFA => merge_or_origins(self.operand_origin(a), self.operand_origin(c)),
            0xEE => merge_or_origins(self.operand_origin(b), self.operand_origin(c)),
            _ => None,
        };

        self.write_dst_with_origin(dst, result, uniform, guard, origin);
        if pred_dst != PRED_PT {
            let zero = self.const_u32(0);
            let nz = self.emit(
                Some(IrType::U1),
                Inst::CmpU32 {
                    op: CmpOp::Ne,
                    signed: false,
                    lhs: result,
                    rhs: zero,
                },
            );
            self.write_pred_dp(pred_dst, nz, uniform, guard);
        }
        Ok(())
    }

    fn eval_lut32(&mut self, a: ValueId, b: ValueId, c: ValueId, lut: u32) -> ValueId {
        match lut & 0xFF {
            0x00 => self.const_u32(0),
            0xFF => self.const_u32(u32::MAX),
            0xF0 => a,
            0xCC => b,
            0xAA => c,
            0x0F => self.emit(Some(IrType::U32), Inst::BitNot(a)),
            0x33 => self.emit(Some(IrType::U32), Inst::BitNot(b)),
            0x55 => self.emit(Some(IrType::U32), Inst::BitNot(c)),
            0xC0 => self.emit(Some(IrType::U32), Inst::BitAnd(a, b)),
            0xA0 => self.emit(Some(IrType::U32), Inst::BitAnd(a, c)),
            0x88 => self.emit(Some(IrType::U32), Inst::BitAnd(b, c)),
            0xFC => self.emit(Some(IrType::U32), Inst::BitOr(a, b)),
            0xFA => self.emit(Some(IrType::U32), Inst::BitOr(a, c)),
            0xEE => self.emit(Some(IrType::U32), Inst::BitOr(b, c)),
            0x3C => self.emit(Some(IrType::U32), Inst::BitXor(a, b)),
            0x5A => self.emit(Some(IrType::U32), Inst::BitXor(a, c)),
            0x66 => self.emit(Some(IrType::U32), Inst::BitXor(b, c)),
            0xFE => {
                let ab = self.emit(Some(IrType::U32), Inst::BitOr(a, b));
                self.emit(Some(IrType::U32), Inst::BitOr(ab, c))
            }
            0x80 => {
                let ab = self.emit(Some(IrType::U32), Inst::BitAnd(a, b));
                self.emit(Some(IrType::U32), Inst::BitAnd(ab, c))
            }
            0x96 => {
                let ab = self.emit(Some(IrType::U32), Inst::BitXor(a, b));
                self.emit(Some(IrType::U32), Inst::BitXor(ab, c))
            }
            0xE2 => {
                // (a & b) | (~b & c) — bitwise select
                let t1 = self.emit(Some(IrType::U32), Inst::BitAnd(a, b));
                let nb = self.emit(Some(IrType::U32), Inst::BitNot(b));
                let t2 = self.emit(Some(IrType::U32), Inst::BitAnd(nb, c));
                self.emit(Some(IrType::U32), Inst::BitOr(t1, t2))
            }
            0xCA => {
                // (a & c) | (~a & b) — bitwise select
                let t1 = self.emit(Some(IrType::U32), Inst::BitAnd(a, c));
                let na = self.emit(Some(IrType::U32), Inst::BitNot(a));
                let t2 = self.emit(Some(IrType::U32), Inst::BitAnd(na, b));
                self.emit(Some(IrType::U32), Inst::BitOr(t1, t2))
            }
            mask => {
                let na = self.emit(Some(IrType::U32), Inst::BitNot(a));
                let nb = self.emit(Some(IrType::U32), Inst::BitNot(b));
                let nc = self.emit(Some(IrType::U32), Inst::BitNot(c));
                let mut acc: Option<ValueId> = None;
                for row in 0..8u32 {
                    if ((mask >> row) & 1) == 0 {
                        continue;
                    }
                    let ta = if (row & 4) != 0 { a } else { na };
                    let tb = if (row & 2) != 0 { b } else { nb };
                    let tc = if (row & 1) != 0 { c } else { nc };
                    let ab = self.emit(Some(IrType::U32), Inst::BitAnd(ta, tb));
                    let term = self.emit(Some(IrType::U32), Inst::BitAnd(ab, tc));
                    acc = Some(match acc {
                        Some(prev) => self.emit(Some(IrType::U32), Inst::BitOr(prev, term)),
                        None => term,
                    });
                }
                acc.unwrap_or_else(|| self.const_u32(0))
            }
        }
    }

    pub(super) fn lower_isetp(
        &mut self,
        insn: &AmpereInsn,
        uniform: bool,
        guard: Option<ValueId>,
    ) -> Result<(), ShaderError> {
        let a = extract_source(insn, 0, uniform, false)?;
        let b = extract_source(insn, 1, uniform, false)?;
        let low_idx = u8::try_from(insn.bits(68, 3)).unwrap_or(PRED_PT);
        let low_neg = insn.bits(71, 1) != 0;
        let extended = insn.bits(72, 1) != 0;
        let signed = insn.bits(73, 1) != 0;
        let set_op = insn.bits(74, 2);
        let compare = insn.bits(76, 3);
        let dest_a = u8::try_from(insn.bits(81, 3)).unwrap_or(PRED_PT);
        let dest_b = u8::try_from(insn.bits(84, 3)).unwrap_or(PRED_PT);
        let accum_idx = u8::try_from(insn.bits(87, 3)).unwrap_or(PRED_PT);
        let accum_neg = insn.bits(90, 1) != 0;
        let op_a = self.eval_operand_u32(a, insn.offset)?;
        let op_b = self.eval_operand_u32(b, insn.offset)?;
        let cmp = if extended {
            // Extended 64-bit integer comparison (`.EX`, bit 72) chains the low-word comparison
            // predicate at bits 68..71 into the high-word compare: EQ/NE combine directly, while
            // ordered compares (LT/LE -> `<`, GT/GE -> `>`) tie-break on `low_pred` when high
            // words are equal.
            let low_pred = self.read_pred_dp(low_idx, low_neg, uniform);
            match compare & 0x7 {
                0 => self.const_bool(false),
                2 => {
                    let hi_eq = self.emit_int_compare(op_a, op_b, 2, signed);
                    self.emit(Some(IrType::U1), Inst::LogicalAnd(hi_eq, low_pred))
                }
                5 => {
                    let hi_ne = self.emit_int_compare(op_a, op_b, 5, signed);
                    self.emit(Some(IrType::U1), Inst::LogicalOr(hi_ne, low_pred))
                }
                1 | 3 => {
                    let hi_lt = self.emit_int_compare(op_a, op_b, 1, signed);
                    let hi_eq = self.emit_int_compare(op_a, op_b, 2, signed);
                    let tie = self.emit(Some(IrType::U1), Inst::LogicalAnd(hi_eq, low_pred));
                    self.emit(Some(IrType::U1), Inst::LogicalOr(hi_lt, tie))
                }
                4 | 6 => {
                    let hi_gt = self.emit_int_compare(op_a, op_b, 4, signed);
                    let hi_eq = self.emit_int_compare(op_a, op_b, 2, signed);
                    let tie = self.emit(Some(IrType::U1), Inst::LogicalAnd(hi_eq, low_pred));
                    self.emit(Some(IrType::U1), Inst::LogicalOr(hi_gt, tie))
                }
                _ => self.const_bool(true),
            }
        } else {
            self.emit_int_compare(op_a, op_b, compare, signed)
        };
        let not_cmp = self.emit(Some(IrType::U1), Inst::LogicalNot(cmp));
        let accum = self.read_pred_dp(accum_idx, accum_neg, uniform);
        let res_a = self.combine_predicates(cmp, accum, set_op, insn.offset)?;
        let res_b = self.combine_predicates(not_cmp, accum, set_op, insn.offset)?;
        self.write_pred_dp(dest_a, res_a, uniform, guard);
        self.write_pred_dp(dest_b, res_b, uniform, guard);
        Ok(())
    }

    pub(super) fn lower_lea(
        &mut self,
        insn: &AmpereInsn,
        uniform: bool,
        guard: Option<ValueId>,
    ) -> Result<(), ShaderError> {
        let dst = u8::try_from(insn.bits(16, if uniform { 6 } else { 8 })).unwrap_or(255);
        let a = extract_source(insn, 0, uniform, false)?;
        let b = extract_source(insn, 1, uniform, true)?;
        if insn.bits(72, 1) != 0 {
            return Err(ShaderError::UnsupportedFeature {
                offset: insn.offset,
                detail: "Ampere LEA modifier of the shifted value",
            });
        }
        let hi_reg = u8::try_from(insn.bits(64, if uniform { 6 } else { 8 })).unwrap_or(255);
        let sign_ext = insn.bits(73, 1) != 0;
        let carry_in = insn.bits(74, 1) != 0;
        let shift = insn.bits(75, 5);
        let dst_high = insn.bits(80, 1) != 0;
        let carry_out = u8::try_from(insn.bits(81, 3)).unwrap_or(PRED_PT);
        let carry_idx = u8::try_from(insn.bits(87, 3)).unwrap_or(PRED_PT);
        let carry_neg = insn.bits(90, 1) != 0;

        let low = self.eval_operand_u32(a, insn.offset)?;
        let mut addend = self.eval_operand_u32(b, insn.offset)?;
        if b.negate {
            addend = if carry_in && !dst_high {
                self.emit(Some(IrType::U32), Inst::BitNot(addend))
            } else {
                self.ineg(addend)
            };
        }

        if !dst_high {
            let shifted = if shift == 0 {
                low
            } else {
                let s = self.const_u32(shift);
                self.emit(Some(IrType::U32), Inst::Shl(low, s))
            };
            let (mut sum, mut carry) = self.u32_add_with_carry(shifted, addend);
            if carry_in {
                let p = self.read_pred_dp(carry_idx, carry_neg, uniform);
                let one = self.const_u32(1);
                let zero = self.const_u32(0);
                let cin = self.emit(
                    Some(IrType::U32),
                    Inst::Select {
                        cond: p,
                        if_true: one,
                        if_false: zero,
                        ty: IrType::U32,
                    },
                );
                let (s2, k2) = self.u32_add_with_carry(sum, cin);
                sum = s2;
                carry = self.emit(Some(IrType::U32), Inst::BitOr(carry, k2));
            }
            let orig = if b.negate {
                None
            } else {
                self.operand_origin(b).map(|o| {
                    let (bank, byte_offset) = o.base();
                    CbufOrigin::Based { bank, byte_offset }
                })
            };
            self.write_dst_with_origin(dst, sum, uniform, guard, orig);
            if carry_out != PRED_PT {
                let zero = self.const_u32(0);
                let has_c = self.emit(
                    Some(IrType::U1),
                    Inst::CmpU32 {
                        op: CmpOp::Ne,
                        signed: false,
                        lhs: carry,
                        rhs: zero,
                    },
                );
                self.write_pred_dp(carry_out, has_c, uniform, guard);
            }
            return Ok(());
        }

        // LEA.HI: high32((high:low) << shift) + addend (+ carry_in)
        let high = if sign_ext {
            let c31 = self.const_u32(31);
            self.emit(Some(IrType::U32), Inst::ShrS(low, c31))
        } else if uniform {
            self.read_ur(hi_reg)
        } else {
            self.read_u32(hi_reg)
        };
        let shifted_hi = if shift == 0 {
            high
        } else {
            let s = self.const_u32(shift);
            let inv_s = self.const_u32(32u32.saturating_sub(shift));
            let hi_part = self.emit(Some(IrType::U32), Inst::Shl(high, s));
            let lo_part = self.emit(Some(IrType::U32), Inst::ShrU(low, inv_s));
            self.emit(Some(IrType::U32), Inst::BitOr(hi_part, lo_part))
        };
        let mut res = self.emit(Some(IrType::U32), Inst::IAdd(shifted_hi, addend));
        if carry_in {
            let p = self.read_pred_dp(carry_idx, carry_neg, uniform);
            let one = self.const_u32(1);
            let zero = self.const_u32(0);
            let cin = self.emit(
                Some(IrType::U32),
                Inst::Select {
                    cond: p,
                    if_true: one,
                    if_false: zero,
                    ty: IrType::U32,
                },
            );
            res = self.emit(Some(IrType::U32), Inst::IAdd(res, cin));
        }
        let hi_orig = if b.negate {
            None
        } else {
            self.operand_origin(b)
        };
        self.write_dst_with_origin(dst, res, uniform, guard, hi_orig);
        Ok(())
    }

    #[expect(
        clippy::too_many_lines,
        reason = "one funnel shift covers both widths, directions and halves"
    )]
    pub(super) fn lower_shf(
        &mut self,
        insn: &AmpereInsn,
        uniform: bool,
        guard: Option<ValueId>,
    ) -> Result<(), ShaderError> {
        let dst = u8::try_from(insn.bits(16, if uniform { 6 } else { 8 })).unwrap_or(255);
        let low_op = extract_source(insn, 0, uniform, false)?;
        let shift_op = extract_source(insn, 1, uniform, false)?;
        let high_op = extract_source(insn, 2, uniform, false)?;
        // Type at 73..74: S64, U64, S32, U32. Both words always take part; the type sets how far the
        // pair can move (64 or 32 bits) and what fills it from the top.
        let ty_bits = insn.bits(73, 2);
        let is_64 = ty_bits < 2;
        let is_signed = ty_bits & 1 == 0;
        let wrap = insn.bits(75, 1) != 0;
        let right = insn.bits(76, 1) != 0;
        let dst_high = insn.bits(80, 1) != 0;

        // Fast paths for common immediate shifts
        if let OperandKind::Imm(imm) = shift_op.kind
            && !wrap
        {
            if !right && !dst_high && high_op.is_zero_reg() {
                let res = if imm >= 32 {
                    self.const_u32(0)
                } else {
                    let lo = self.eval_operand_u32(low_op, insn.offset)?;
                    let s = self.const_u32(imm);
                    self.emit(Some(IrType::U32), Inst::Shl(lo, s))
                };
                self.write_dst(dst, res, uniform, guard);
                return Ok(());
            }
            if right && dst_high && low_op.is_zero_reg() {
                let hi = self.eval_operand_u32(high_op, insn.offset)?;
                let res = if is_signed {
                    let s = self.const_u32(imm.min(31));
                    self.emit(Some(IrType::U32), Inst::ShrS(hi, s))
                } else if imm >= 32 {
                    self.const_u32(0)
                } else {
                    let s = self.const_u32(imm);
                    self.emit(Some(IrType::U32), Inst::ShrU(hi, s))
                };
                self.write_dst(dst, res, uniform, guard);
                return Ok(());
            }
        }

        // General 64-bit funnel shift computed in pure U32 (no Int64 capability required).
        let lo = self.eval_operand_u32(low_op, insn.offset)?;
        let hi = self.eval_operand_u32(high_op, insn.offset)?;
        let raw_amt = self.eval_operand_u32(shift_op, insn.offset)?;
        let c0 = self.const_u32(0);
        let c31 = self.const_u32(31);
        let c32 = self.const_u32(32);
        let (width, wrap_mask) = if is_64 { (64, 63) } else { (32, 31) };
        let amt = if wrap {
            let mask = self.const_u32(wrap_mask);
            self.emit(Some(IrType::U32), Inst::BitAnd(raw_amt, mask))
        } else {
            let max = self.const_u32(width);
            self.emit(Some(IrType::U32), Inst::UMin(raw_amt, max))
        };
        let is_zero = self.emit(
            Some(IrType::U1),
            Inst::CmpU32 {
                op: CmpOp::Eq,
                signed: false,
                lhs: amt,
                rhs: c0,
            },
        );
        let past_word = self.emit(
            Some(IrType::U1),
            Inst::CmpU32 {
                op: CmpOp::Ge,
                signed: false,
                lhs: amt,
                rhs: c32,
            },
        );
        let safe_amt = self.emit(Some(IrType::U32), Inst::BitAnd(amt, c31));
        let inv_amt = self.emit(Some(IrType::U32), Inst::ISub(c32, safe_amt));
        let safe_inv = self.emit(Some(IrType::U32), Inst::BitAnd(inv_amt, c31));

        let res = if !right {
            if dst_high {
                // High 32 bits of (hi:lo) << amt: (hi << amt) | (lo >> (32 - amt))
                let hi_s = self.emit(Some(IrType::U32), Inst::Shl(hi, safe_amt));
                let lo_s = self.emit(Some(IrType::U32), Inst::ShrU(lo, safe_inv));
                let mid = self.emit(Some(IrType::U32), Inst::BitOr(hi_s, lo_s));
                let r1 = self.emit(
                    Some(IrType::U32),
                    Inst::Select {
                        cond: is_zero,
                        if_true: hi,
                        if_false: mid,
                        ty: IrType::U32,
                    },
                );
                let crossed = if is_64 {
                    self.shf_crossed_word(lo, safe_amt, amt, true, false)
                } else {
                    lo
                };
                self.emit(
                    Some(IrType::U32),
                    Inst::Select {
                        cond: past_word,
                        if_true: crossed,
                        if_false: r1,
                        ty: IrType::U32,
                    },
                )
            } else {
                // Low 32 bits of (hi:lo) << amt
                let shifted = self.emit(Some(IrType::U32), Inst::Shl(lo, safe_amt));
                self.emit(
                    Some(IrType::U32),
                    Inst::Select {
                        cond: past_word,
                        if_true: c0,
                        if_false: shifted,
                        ty: IrType::U32,
                    },
                )
            }
        } else if dst_high {
            // High 32 bits of (hi:lo) >> amt
            let shifted = if is_signed {
                self.emit(Some(IrType::U32), Inst::ShrS(hi, safe_amt))
            } else {
                self.emit(Some(IrType::U32), Inst::ShrU(hi, safe_amt))
            };
            let emptied = if is_signed {
                self.emit(Some(IrType::U32), Inst::ShrS(hi, c31))
            } else {
                c0
            };
            self.emit(
                Some(IrType::U32),
                Inst::Select {
                    cond: past_word,
                    if_true: emptied,
                    if_false: shifted,
                    ty: IrType::U32,
                },
            )
        } else {
            // Low 32 bits of (hi:lo) >> amt: (lo >> amt) | (hi << (32 - amt))
            let lo_s = self.emit(Some(IrType::U32), Inst::ShrU(lo, safe_amt));
            let hi_s = self.emit(Some(IrType::U32), Inst::Shl(hi, safe_inv));
            let mid = self.emit(Some(IrType::U32), Inst::BitOr(lo_s, hi_s));
            let r1 = self.emit(
                Some(IrType::U32),
                Inst::Select {
                    cond: is_zero,
                    if_true: lo,
                    if_false: mid,
                    ty: IrType::U32,
                },
            );
            let crossed = if is_64 {
                self.shf_crossed_word(hi, safe_amt, amt, false, is_signed)
            } else {
                hi
            };
            self.emit(
                Some(IrType::U32),
                Inst::Select {
                    cond: past_word,
                    if_true: crossed,
                    if_false: r1,
                    ty: IrType::U32,
                },
            )
        };
        self.write_dst(dst, res, uniform, guard);
        Ok(())
    }

    /// Result word of a 64-bit `SHF` that moved by 32 bits or more: only `word`, which came across from
    /// the other half, is left in it. `over` is the amount past 32 (`amt & 31`), and an amount of 64
    /// leaves nothing but the fill.
    fn shf_crossed_word(
        &mut self,
        word: ValueId,
        over: ValueId,
        amt: ValueId,
        left: bool,
        is_signed: bool,
    ) -> ValueId {
        let moved = if left {
            Inst::Shl(word, over)
        } else if is_signed {
            Inst::ShrS(word, over)
        } else {
            Inst::ShrU(word, over)
        };
        let moved = self.emit(Some(IrType::U32), moved);
        let fill = if is_signed {
            let c31 = self.const_u32(31);
            self.emit(Some(IrType::U32), Inst::ShrS(word, c31))
        } else {
            self.const_u32(0)
        };
        let c64 = self.const_u32(64);
        let all_out = self.emit(
            Some(IrType::U1),
            Inst::CmpU32 {
                op: CmpOp::Ge,
                signed: false,
                lhs: amt,
                rhs: c64,
            },
        );
        self.emit(
            Some(IrType::U32),
            Inst::Select {
                cond: all_out,
                if_true: fill,
                if_false: moved,
                ty: IrType::U32,
            },
        )
    }

    pub(super) fn lower_imnmx(
        &mut self,
        insn: &AmpereInsn,
        uniform: bool,
        guard: Option<ValueId>,
    ) -> Result<(), ShaderError> {
        let dst = u8::try_from(insn.bits(16, if uniform { 6 } else { 8 })).unwrap_or(255);
        let a = extract_source(insn, 0, uniform, false)?;
        let b = extract_source(insn, 1, uniform, false)?;
        let signed = insn.bits(73, 1) != 0;
        let pred_idx = u8::try_from(insn.bits(87, 3)).unwrap_or(PRED_PT);
        let pred_neg = insn.bits(90, 1) != 0;
        let op_a = self.eval_operand_u32(a, insn.offset)?;
        let op_b = self.eval_operand_u32(b, insn.offset)?;
        let mn = if signed {
            self.emit(Some(IrType::U32), Inst::SMin(op_a, op_b))
        } else {
            self.emit(Some(IrType::U32), Inst::UMin(op_a, op_b))
        };
        let mx = if signed {
            self.emit(Some(IrType::U32), Inst::SMax(op_a, op_b))
        } else {
            self.emit(Some(IrType::U32), Inst::UMax(op_a, op_b))
        };
        let cond = self.read_pred_dp(pred_idx, pred_neg, uniform);
        let res = self.emit(
            Some(IrType::U32),
            Inst::Select {
                cond,
                if_true: mn,
                if_false: mx,
                ty: IrType::U32,
            },
        );
        self.write_dst(dst, res, uniform, guard);
        Ok(())
    }

    pub(super) fn lower_iabs(
        &mut self,
        insn: &AmpereInsn,
        uniform: bool,
        guard: Option<ValueId>,
    ) -> Result<(), ShaderError> {
        let dst = u8::try_from(insn.bits(16, if uniform { 6 } else { 8 })).unwrap_or(255);
        let src = extract_source(insn, 1, uniform, false)?;
        let val = self.eval_operand_u32(src, insn.offset)?;
        let res = self.emit(Some(IrType::U32), Inst::SAbs(val));
        self.write_dst(dst, res, uniform, guard);
        Ok(())
    }

    #[expect(
        clippy::too_many_lines,
        reason = "PRMT handles both static immediate and dynamic register byte permute selectors"
    )]
    pub(super) fn lower_prmt(
        &mut self,
        insn: &AmpereInsn,
        uniform: bool,
        guard: Option<ValueId>,
    ) -> Result<(), ShaderError> {
        let dst = u8::try_from(insn.bits(16, if uniform { 6 } else { 8 })).unwrap_or(255);
        let a = extract_source(insn, 0, uniform, false)?;
        let sel = extract_source(insn, 1, uniform, false)?;
        let b_reg = u8::try_from(insn.bits(64, if uniform { 6 } else { 8 })).unwrap_or(255);
        let low = self.eval_operand_u32(a, insn.offset)?;
        let high = if uniform {
            self.read_ur(b_reg)
        } else {
            self.read_u32(b_reg)
        };
        let mode = insn.bits(72, 3);
        if mode != 0 {
            return Err(ShaderError::UnsupportedFeature {
                offset: insn.offset,
                detail: "Ampere PRMT non-default permute mode",
            });
        }

        let mut result = self.const_u32(0);
        if let OperandKind::Imm(imm) = sel.kind {
            for byte in 0..4u32 {
                let nibble = (imm >> byte.saturating_mul(4)) & 0xF;
                let src = if (nibble & 4) != 0 { high } else { low };
                let bit_off = (nibble & 3).saturating_mul(8);
                let val = if (nibble & 8) != 0 {
                    let off_v = self.const_u32(bit_off.saturating_add(7));
                    let cnt1 = self.const_u32(1);
                    let sign = self.emit(
                        Some(IrType::U32),
                        Inst::BitFieldExtract {
                            base: src,
                            offset: off_v,
                            count: cnt1,
                            signed: false,
                        },
                    );
                    let ff = self.const_u32(0xFF);
                    self.emit(Some(IrType::U32), Inst::IMul(sign, ff))
                } else {
                    let off_v = self.const_u32(bit_off);
                    let cnt8 = self.const_u32(8);
                    self.emit(
                        Some(IrType::U32),
                        Inst::BitFieldExtract {
                            base: src,
                            offset: off_v,
                            count: cnt8,
                            signed: false,
                        },
                    )
                };
                let dst_off = self.const_u32(byte.saturating_mul(8));
                let cnt8 = self.const_u32(8);
                result = self.emit(
                    Some(IrType::U32),
                    Inst::BitFieldInsert {
                        base: result,
                        insert: val,
                        offset: dst_off,
                        count: cnt8,
                    },
                );
            }
        } else {
            let sel_val = self.eval_operand_u32(sel, insn.offset)?;
            let c3 = self.const_u32(3);
            let c4 = self.const_u32(4);
            let c7 = self.const_u32(7);
            let c8 = self.const_u32(8);
            let c0 = self.const_u32(0);
            let cff = self.const_u32(0xFF);
            let cnt1 = self.const_u32(1);
            for byte in 0..4u32 {
                let nib_off = self.const_u32(byte.saturating_mul(4));
                let nib = self.emit(
                    Some(IrType::U32),
                    Inst::BitFieldExtract {
                        base: sel_val,
                        offset: nib_off,
                        count: c4,
                        signed: false,
                    },
                );
                let hi_bit = self.emit(Some(IrType::U32), Inst::BitAnd(nib, c4));
                let use_hi = self.emit(
                    Some(IrType::U1),
                    Inst::CmpU32 {
                        op: CmpOp::Ne,
                        signed: false,
                        lhs: hi_bit,
                        rhs: c0,
                    },
                );
                let src = self.emit(
                    Some(IrType::U32),
                    Inst::Select {
                        cond: use_hi,
                        if_true: high,
                        if_false: low,
                        ty: IrType::U32,
                    },
                );
                let byte_idx = self.emit(Some(IrType::U32), Inst::BitAnd(nib, c3));
                let bit_off = self.emit(Some(IrType::U32), Inst::Shl(byte_idx, c3));
                let raw_b = self.emit(
                    Some(IrType::U32),
                    Inst::BitFieldExtract {
                        base: src,
                        offset: bit_off,
                        count: c8,
                        signed: false,
                    },
                );
                let sign_off = self.emit(Some(IrType::U32), Inst::IAdd(bit_off, c7));
                let sign_b = self.emit(
                    Some(IrType::U32),
                    Inst::BitFieldExtract {
                        base: src,
                        offset: sign_off,
                        count: cnt1,
                        signed: false,
                    },
                );
                let sign_rep = self.emit(Some(IrType::U32), Inst::IMul(sign_b, cff));
                let s_flag = self.emit(Some(IrType::U32), Inst::BitAnd(nib, c8));
                let is_sign = self.emit(
                    Some(IrType::U1),
                    Inst::CmpU32 {
                        op: CmpOp::Ne,
                        signed: false,
                        lhs: s_flag,
                        rhs: c0,
                    },
                );
                let chosen = self.emit(
                    Some(IrType::U32),
                    Inst::Select {
                        cond: is_sign,
                        if_true: sign_rep,
                        if_false: raw_b,
                        ty: IrType::U32,
                    },
                );
                let dst_off = self.const_u32(byte.saturating_mul(8));
                result = self.emit(
                    Some(IrType::U32),
                    Inst::BitFieldInsert {
                        base: result,
                        insert: chosen,
                        offset: dst_off,
                        count: c8,
                    },
                );
            }
        }
        self.write_dst(dst, result, uniform, guard);
        Ok(())
    }

    pub(super) fn lower_sgxt(
        &mut self,
        insn: &AmpereInsn,
        uniform: bool,
        guard: Option<ValueId>,
    ) -> Result<(), ShaderError> {
        let dst = u8::try_from(insn.bits(16, if uniform { 6 } else { 8 })).unwrap_or(255);
        let a = extract_source(insn, 0, uniform, false)?;
        let bits_op = extract_source(insn, 1, uniform, false)?;
        let signed = insn.bits(73, 1) != 0;
        let val = self.eval_operand_u32(a, insn.offset)?;
        let count = self.eval_operand_u32(bits_op, insn.offset)?;
        let c0 = self.const_u32(0);
        let c31 = self.const_u32(31);
        let c32 = self.const_u32(32);
        let diff = self.emit(Some(IrType::U32), Inst::ISub(c32, count));
        let shift = self.emit(Some(IrType::U32), Inst::BitAnd(diff, c31));
        let shl = self.emit(Some(IrType::U32), Inst::Shl(val, shift));
        let ext = if signed {
            self.emit(Some(IrType::U32), Inst::ShrS(shl, shift))
        } else {
            self.emit(Some(IrType::U32), Inst::ShrU(shl, shift))
        };
        let is_zero = self.emit(
            Some(IrType::U1),
            Inst::CmpU32 {
                op: CmpOp::Eq,
                signed: false,
                lhs: count,
                rhs: c0,
            },
        );
        let narrow = self.emit(
            Some(IrType::U32),
            Inst::Select {
                cond: is_zero,
                if_true: c0,
                if_false: ext,
                ty: IrType::U32,
            },
        );
        let is_wide = self.emit(
            Some(IrType::U1),
            Inst::CmpU32 {
                op: CmpOp::Ge,
                signed: false,
                lhs: count,
                rhs: c32,
            },
        );
        let res = self.emit(
            Some(IrType::U32),
            Inst::Select {
                cond: is_wide,
                if_true: val,
                if_false: narrow,
                ty: IrType::U32,
            },
        );
        self.write_dst(dst, res, uniform, guard);
        Ok(())
    }

    /// `BMSK` / `UBMSK`: bitmask `((1 << width) - 1) << pos` (clamping at 32 unless `.W` bit 75).
    pub(super) fn lower_bmsk(
        &mut self,
        insn: &AmpereInsn,
        uniform: bool,
        guard: Option<ValueId>,
    ) -> Result<(), ShaderError> {
        let dst = u8::try_from(insn.bits(16, if uniform { 6 } else { 8 })).unwrap_or(255);
        let pos_op = extract_source(insn, 0, uniform, false)?;
        let width_op = extract_source(insn, 1, uniform, false)?;
        let wrap = insn.bits(75, 1) != 0;
        let pos = self.eval_operand_u32(pos_op, insn.offset)?;
        let width = self.eval_operand_u32(width_op, insn.offset)?;
        let all_ones = self.const_u32(u32::MAX);
        let c0 = self.const_u32(0);
        let c31 = self.const_u32(31);
        let c32 = self.const_u32(32);

        let safe_shl = |ctx: &mut Self, v: ValueId, s: ValueId| -> ValueId {
            if wrap {
                let sw = ctx.emit(Some(IrType::U32), Inst::BitAnd(s, c31));
                ctx.emit(Some(IrType::U32), Inst::Shl(v, sw))
            } else {
                let sw = ctx.emit(Some(IrType::U32), Inst::BitAnd(s, c31));
                let sh = ctx.emit(Some(IrType::U32), Inst::Shl(v, sw));
                let ge32 = ctx.emit(
                    Some(IrType::U1),
                    Inst::CmpU32 {
                        op: CmpOp::Ge,
                        signed: false,
                        lhs: s,
                        rhs: c32,
                    },
                );
                ctx.emit(
                    Some(IrType::U32),
                    Inst::Select {
                        cond: ge32,
                        if_true: c0,
                        if_false: sh,
                        ty: IrType::U32,
                    },
                )
            }
        };

        let upper_mask = safe_shl(self, all_ones, width);
        let low_mask = self.emit(Some(IrType::U32), Inst::BitNot(upper_mask));
        let shifted = safe_shl(self, low_mask, pos);
        self.write_dst(dst, shifted, uniform, guard);
        Ok(())
    }

    pub(super) fn lower_flo(
        &mut self,
        insn: &AmpereInsn,
        uniform: bool,
        guard: Option<ValueId>,
    ) -> Result<(), ShaderError> {
        let dst = u8::try_from(insn.bits(16, if uniform { 6 } else { 8 })).unwrap_or(255);
        let src = extract_source(insn, 1, uniform, false)?;
        let not_src = insn.bits(63, 1) != 0;
        let signed = insn.bits(73, 1) != 0;
        let shift_amt = insn.bits(74, 1) != 0;
        let mut val = self.eval_operand_u32(src, insn.offset)?;
        if not_src {
            val = self.emit(Some(IrType::U32), Inst::BitNot(val));
        }
        let msb = if signed {
            self.emit(Some(IrType::U32), Inst::FindSMsb(val))
        } else {
            self.emit(Some(IrType::U32), Inst::FindUMsb(val))
        };
        let res = if shift_amt {
            let c31 = self.const_u32(31);
            self.emit(Some(IrType::U32), Inst::ISub(c31, msb))
        } else {
            msb
        };
        self.write_dst(dst, res, uniform, guard);
        Ok(())
    }

    pub(super) fn lower_popc(
        &mut self,
        insn: &AmpereInsn,
        uniform: bool,
        guard: Option<ValueId>,
    ) -> Result<(), ShaderError> {
        let dst = u8::try_from(insn.bits(16, if uniform { 6 } else { 8 })).unwrap_or(255);
        let src = extract_source(insn, 1, uniform, false)?;
        let not_src = insn.bits(63, 1) != 0;
        let mut val = self.eval_operand_u32(src, insn.offset)?;
        if not_src {
            val = self.emit(Some(IrType::U32), Inst::BitNot(val));
        }
        let res = self.emit(Some(IrType::U32), Inst::BitCount(val));
        self.write_dst(dst, res, uniform, guard);
        Ok(())
    }

    pub(super) fn lower_brev(
        &mut self,
        insn: &AmpereInsn,
        uniform: bool,
        guard: Option<ValueId>,
    ) -> Result<(), ShaderError> {
        let dst = u8::try_from(insn.bits(16, if uniform { 6 } else { 8 })).unwrap_or(255);
        let val = if insn.op12() == 0x301 {
            let r = u8::try_from(insn.bits(32, 8)).unwrap_or(REG_RZ);
            self.read_u32(r)
        } else {
            let src = extract_source(insn, 1, uniform, false)?;
            self.eval_operand_u32(src, insn.offset)?
        };
        let res = self.emit(Some(IrType::U32), Inst::BitReverse(val));
        self.write_dst(dst, res, uniform, guard);
        Ok(())
    }

    pub(super) fn lower_plop3(&mut self, insn: &AmpereInsn, uniform: bool, guard: Option<ValueId>) {
        let lut1 = insn.bits(16, 8);
        let lut0 = insn.bits(64, 3) | (insn.bits(72, 5) << 3);
        let uniform_c = !uniform && insn.bits(67, 1) != 0;
        let c_idx = u8::try_from(insn.bits(68, 3)).unwrap_or(PRED_PT);
        let c_neg = insn.bits(71, 1) != 0;
        let b_idx = u8::try_from(insn.bits(77, 3)).unwrap_or(PRED_PT);
        let b_neg = insn.bits(80, 1) != 0;
        let dest0 = u8::try_from(insn.bits(81, 3)).unwrap_or(PRED_PT);
        let dest1 = u8::try_from(insn.bits(84, 3)).unwrap_or(PRED_PT);
        let a_idx = u8::try_from(insn.bits(87, 3)).unwrap_or(PRED_PT);
        let a_neg = insn.bits(90, 1) != 0;

        let pa = self.read_pred_dp(a_idx, a_neg, uniform);
        let pb = self.read_pred_dp(b_idx, b_neg, uniform);
        let pc = if uniform_c {
            self.read_upred(c_idx, c_neg)
        } else {
            self.read_pred_dp(c_idx, c_neg, uniform)
        };
        let inputs = [pa, pb, pc];

        let eval_plut = |ctx: &mut Self, lut: u32| -> ValueId {
            let mut acc = ctx.const_bool(false);
            for row in 0..8u32 {
                if ((lut >> row) & 1) == 0 {
                    continue;
                }
                let mut term = ctx.const_bool(true);
                for (k, &inp) in inputs.iter().enumerate() {
                    let shift = 2usize.saturating_sub(k);
                    let wanted = ((row >> shift) & 1) != 0;
                    let lit = if wanted {
                        inp
                    } else {
                        ctx.emit(Some(IrType::U1), Inst::LogicalNot(inp))
                    };
                    term = ctx.emit(Some(IrType::U1), Inst::LogicalAnd(term, lit));
                }
                acc = ctx.emit(Some(IrType::U1), Inst::LogicalOr(acc, term));
            }
            acc
        };

        if dest0 != PRED_PT {
            let v0 = eval_plut(self, lut0);
            self.write_pred_dp(dest0, v0, uniform, guard);
        }
        if dest1 != PRED_PT {
            let v1 = eval_plut(self, lut1);
            self.write_pred_dp(dest1, v1, uniform, guard);
        }
    }

    pub(super) fn lower_idp(&mut self, insn: &AmpereInsn, guard: Option<ValueId>) {
        let dst = u8::try_from(insn.bits(16, 8)).unwrap_or(255);
        let a_reg = u8::try_from(insn.bits(24, 8)).unwrap_or(REG_RZ);
        let b_val = if insn.op12() == 0x826 {
            self.const_u32(insn.words[1])
        } else {
            let r = u8::try_from(insn.bits(32, 8)).unwrap_or(REG_RZ);
            self.read_u32(r)
        };
        let c_reg = u8::try_from(insn.bits(64, 8)).unwrap_or(REG_RZ);
        let wa = self.read_u32(a_reg);
        let wc = self.read_u32(c_reg);
        let m16 = self.const_u32(0xFFFF);
        let m8 = self.const_u32(0xFF);
        let c8 = self.const_u32(8);
        let c16 = self.const_u32(16);
        let lo_a = self.emit(Some(IrType::U32), Inst::BitAnd(wa, m16));
        let hi_a = self.emit(Some(IrType::U32), Inst::ShrU(wa, c16));
        let b0 = self.emit(Some(IrType::U32), Inst::BitAnd(b_val, m8));
        let b1_sh = self.emit(Some(IrType::U32), Inst::ShrU(b_val, c8));
        let b1 = self.emit(Some(IrType::U32), Inst::BitAnd(b1_sh, m8));
        let p0 = self.emit(Some(IrType::U32), Inst::IMul(lo_a, b0));
        let p1 = self.emit(Some(IrType::U32), Inst::IMul(hi_a, b1));
        let s = self.emit(Some(IrType::U32), Inst::IAdd(p0, p1));
        let res = self.emit(Some(IrType::U32), Inst::IAdd(s, wc));
        self.write_u32(dst, res, guard);
    }
}

fn merge_or_origins(x: Option<CbufOrigin>, y: Option<CbufOrigin>) -> Option<CbufOrigin> {
    match (x, y) {
        (
            Some(CbufOrigin::Exact {
                bank: b1,
                byte_offset: o1,
            }),
            Some(CbufOrigin::Exact {
                bank: b2,
                byte_offset: o2,
            }),
        ) if b1 == b2 && split_table_entry(o1).1.is_none() && split_table_entry(o2).1.is_none() => {
            if o1 == o2 {
                Some(CbufOrigin::Exact {
                    bank: b1,
                    byte_offset: o1,
                })
            } else {
                Some(CbufOrigin::Pair {
                    bank: b1,
                    first: o1.min(o2),
                    second: o1.max(o2),
                })
            }
        }
        (Some(o), None) | (None, Some(o)) => Some(o),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;

    use crate::contract::TranslateConfig;
    use crate::frontend::ampere::decode::pack_instructions;
    use crate::frontend::ampere::lower::lower_ampere;
    use crate::header::MaxwellHeader;
    use crate::ir::{BlockId, CmpOp, Inst, ValueId};

    const S64: u32 = 0;
    const U64: u32 = 1;
    const S32: u32 = 2;
    const U32: u32 = 3;

    fn low_word(pair: u64) -> u32 {
        u32::try_from(pair & 0xFFFF_FFFF).unwrap()
    }

    /// Runs `SHF R0, R1, R2, R3` in a fragment program and returns the word it leaves in colour 0.
    fn run_shf(ty: u32, wrap: bool, right: bool, dst_high: bool, pair: u64, amount: u32) -> u32 {
        let mov = |dst: u32, imm: u32| [0x802 | (7 << 12) | (dst << 16), imm, 0xF00, 0];
        let shf_w2 = 3
            | (ty << 9)
            | (u32::from(wrap) << 11)
            | (u32::from(right) << 12)
            | (u32::from(dst_high) << 16);
        let bytes = pack_instructions(&[
            mov(1, low_word(pair)),
            mov(2, amount),
            mov(3, low_word(pair >> 32)),
            [0x219 | (7 << 12) | (1 << 24), 2, shf_w2, 0],
            [0x0000_794D, 0, 0, 0],
        ]);
        let hdr = MaxwellHeader::parse(&MaxwellHeader::synthetic_fragment(&[], 0x1, false))
            .expect("synthetic fragment header");
        let program = lower_ampere(&hdr, &bytes, &TranslateConfig::default())
            .expect("SHF lowers")
            .program;

        let mut values: BTreeMap<ValueId, u32> = BTreeMap::new();
        let mut locals = BTreeMap::new();
        let mut nodes = program.blocks[0].insts.iter();
        let enter = |id: BlockId| {
            let block = program.blocks.iter().find(|b| b.id == id);
            block.expect("branch target exists").insts.iter()
        };
        while let Some(node) = nodes.next() {
            let v = |id: ValueId| values[&id];
            let word = match node.inst {
                Inst::ConstU32(c) | Inst::ConstF32(c) => c,
                Inst::ConstBool(b) => u32::from(b),
                Inst::BitcastU32ToF32(a) | Inst::BitcastF32ToU32(a) => v(a),
                Inst::BitAnd(a, b) => v(a) & v(b),
                Inst::BitOr(a, b) => v(a) | v(b),
                Inst::UMin(a, b) => v(a).min(v(b)),
                Inst::ISub(a, b) => v(a).wrapping_sub(v(b)),
                Inst::Shl(a, b) => v(a) << v(b),
                Inst::ShrU(a, b) => v(a) >> v(b),
                Inst::ShrS(a, b) => (v(a).cast_signed() >> v(b)).cast_unsigned(),
                Inst::CmpU32 {
                    op,
                    signed: false,
                    lhs,
                    rhs,
                } => u32::from(match op {
                    CmpOp::Eq => v(lhs) == v(rhs),
                    CmpOp::Ge => v(lhs) >= v(rhs),
                    other => panic!("unexpected compare {other:?}"),
                }),
                Inst::Select {
                    cond,
                    if_true,
                    if_false,
                    ..
                } => v(if v(cond) != 0 { if_true } else { if_false }),
                Inst::LoadLocal(local) => locals.get(&local).copied().unwrap_or(0),
                Inst::StoreLocal { local, value } => {
                    locals.insert(local, v(value));
                    continue;
                }
                Inst::Branch(target) => {
                    nodes = enter(target);
                    continue;
                }
                Inst::CondBranch {
                    cond,
                    true_block,
                    false_block,
                    ..
                } => {
                    nodes = enter(if v(cond) != 0 {
                        true_block
                    } else {
                        false_block
                    });
                    continue;
                }
                Inst::StoreAttr { value, .. } => return v(value),
                ref other => panic!("unexpected instruction {other:?}"),
            };
            values.insert(node.id, word);
        }
        panic!("the program stored no colour")
    }

    #[test]
    fn shf_moves_the_pair_as_far_as_its_type_allows() {
        const PAIR: u64 = 0x9234_5678_ABCD_EF01;
        let signed = PAIR.cast_signed();
        for amount in [0, 1, 7, 31, 32, 33, 45, 63, 64, 65, 200] {
            // A 64-bit shift past 32 goes on inside the word that crossed over; one of 64 empties the pair.
            let right = PAIR.checked_shr(amount).unwrap_or(0);
            let left = PAIR.checked_shl(amount).unwrap_or(0);
            let arith = (signed >> amount.min(63)).cast_unsigned();
            // A 32-bit shift stops at 32.
            let stop = amount.min(32);
            for (high, at) in [(false, 0), (true, 32)] {
                let word = |x: u64| low_word(x >> at);
                let ctx = format!("amount {amount} high {high}");
                assert_eq!(
                    run_shf(U64, false, true, high, PAIR, amount),
                    word(right),
                    "{ctx}"
                );
                assert_eq!(
                    run_shf(S64, false, true, high, PAIR, amount),
                    word(arith),
                    "{ctx}"
                );
                assert_eq!(
                    run_shf(U64, false, false, high, PAIR, amount),
                    word(left),
                    "{ctx}"
                );
                assert_eq!(
                    run_shf(U32, false, true, high, PAIR, amount),
                    word(PAIR >> stop),
                    "{ctx}"
                );
                assert_eq!(
                    run_shf(U32, false, false, high, PAIR, amount),
                    word(PAIR << stop),
                    "{ctx}"
                );
                assert_eq!(
                    run_shf(S32, false, true, high, PAIR, amount),
                    word((signed >> stop).cast_unsigned()),
                    "{ctx}"
                );
                // `.W` takes the amount modulo the width of the type.
                assert_eq!(
                    run_shf(U64, true, true, high, PAIR, amount),
                    word(PAIR >> (amount % 64)),
                    "{ctx}"
                );
                assert_eq!(
                    run_shf(U32, true, true, high, PAIR, amount),
                    word(PAIR >> (amount % 32)),
                    "{ctx}"
                );
            }
        }
    }
}
