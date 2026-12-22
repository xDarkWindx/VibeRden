//! Ampere `SM_86`/`SM_87` integer & uniform-integer ALU lowering (`IADD3`/`UIADD3`, `IMAD`/`UIMAD`,
//! `IMAD.HI`, `IMAD.WIDE`, `IMNMX`/`UIMNMX`, `IABS`, `LOP3`/`ULOP3`, `ISETP`/`UISETP`, `LEA`/`ULEA`,
//! `SHF`/`USHF`, `PRMT`/`UPRMT`, `SGXT`/`USGXT`, `BMSK`/`UBMSK`, `POPC`/`UPOPC`, `FLO`/`UFLO`,
//! `BREV`/`UBREV`, `PLOP3`/`UPLOP3`, `IDP`).
//!
//! Bitfields verified against `Vibeden/src/shader_recompiler/frontend/ampere/{ops_alu,ops_int}.cpp`.

use crate::contract::ShaderError;
use crate::frontend::ampere::decode::{
    AmpereInsn, OperandKind, PRED_PT, REG_RZ, UREG_URZ, extract_source,
};
use crate::frontend::ampere::lower::{AmpereLowerCtx, CbufOrigin};
use crate::ir::{CmpOp, Inst, IrType, ValueId};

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

    #[expect(
        clippy::too_many_lines,
        reason = "IADD3 folds the pointer arithmetic idioms of its three operand forms in one place"
    )]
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

        let zero_reg = if uniform { UREG_URZ } else { REG_RZ };
        let orig_a = if a.negate {
            None
        } else {
            self.operand_origin(a)
        };
        let orig_b = if b.negate {
            None
        } else {
            self.operand_origin(b)
        };
        let orig_c = if c.negate {
            None
        } else {
            self.operand_origin(c)
        };
        // In-place update of a block live-in register whose incoming origin is still unknown
        // (e.g. `R_ptr += stride_cbuf` inside a loop on the initial probe pass) must not treat
        // the stride operand as the pointer base, which would poison `known_ssbos` with strides.
        let is_live_in_self = |kind: OperandKind, orig: Option<CbufOrigin>| -> bool {
            if !self.use_locals || dst == zero_reg || orig.is_some() {
                return false;
            }
            match kind {
                OperandKind::Reg(r) if !uniform => {
                    r == dst && !self.block_written_regs.contains(&dst)
                }
                OperandKind::Ureg(u) if uniform => {
                    u == dst && !self.block_written_uregs.contains(&dst)
                }
                _ => false,
            }
        };
        let live_in_accum = self.suppress_live_in_cbuf
            && (is_live_in_self(a.kind, orig_a)
                || is_live_in_self(b.kind, orig_b)
                || is_live_in_self(c.kind, orig_c));
        let propagated_origin = if live_in_accum {
            None
        } else {
            let mut unique: [Option<CbufOrigin>; 3] = [None, None, None];
            let mut count = 0usize;
            for cand in [orig_a, orig_b, orig_c].into_iter().flatten() {
                if !unique
                    .iter()
                    .take(count)
                    .any(|o| o.is_some_and(|x| x.base() == cand.base()))
                    && let Some(slot) = unique.get_mut(count)
                {
                    *slot = Some(cand);
                    count = count.saturating_add(1);
                }
            }
            match count {
                1 => unique.first().copied().flatten().map(|o| {
                    let (bank, byte_offset) = o.base();
                    CbufOrigin::Based { bank, byte_offset }
                }),
                2 | 3 => {
                    let mut ssbo_match: Option<(u32, u32)> = None;
                    let mut ssbo_hits = 0usize;
                    for cand in unique.into_iter().take(count).flatten() {
                        let base = cand.base();
                        if self.known_ssbos.contains(&base) {
                            ssbo_match = Some(base);
                            ssbo_hits = ssbo_hits.saturating_add(1);
                        }
                    }
                    if ssbo_hits == 1 {
                        ssbo_match
                            .map(|(bank, byte_offset)| CbufOrigin::Based { bank, byte_offset })
                    } else {
                        None
                    }
                }
                _ => None,
            }
        };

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
            self.write_dst_with_origin(dst, res, uniform, guard, propagated_origin);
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

        self.write_dst_with_origin(dst, sum, uniform, guard, propagated_origin);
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

        // Preserve cbuf origin when `IMAD dst, a, b, c` adds an offset to a cbuf base in `c`
        // (or copies a cbuf base via `IMAD dst, src, 1, RZ`).
        let origin = if !c.negate
            && let Some(o) = self.operand_origin(c)
        {
            let (bank, byte_offset) = o.base();
            Some(CbufOrigin::Based { bank, byte_offset })
        } else if c.is_zero_reg() && !neg_a && !b.negate && matches!(b.kind, OperandKind::Imm(1)) {
            self.operand_origin(a)
        } else {
            None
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
                let lo_orig = self.operand_origin(c).map(|o| {
                    let (bank, byte_offset) = o.base();
                    CbufOrigin::Based { bank, byte_offset }
                });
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
        let ty_bits = insn.bits(73, 2);
        let wrap = insn.bits(75, 1) != 0;
        let right = insn.bits(76, 1) != 0;
        let dst_high = insn.bits(80, 1) != 0;
        let is_signed = ty_bits == 2;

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
        let amt = if wrap {
            self.emit(Some(IrType::U32), Inst::BitAnd(raw_amt, c31))
        } else {
            self.emit(Some(IrType::U32), Inst::UMin(raw_amt, c32))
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
        let is_32 = self.emit(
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
                self.emit(
                    Some(IrType::U32),
                    Inst::Select {
                        cond: is_32,
                        if_true: lo,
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
                        cond: is_32,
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
            let at_32 = if is_signed {
                self.emit(Some(IrType::U32), Inst::ShrS(hi, c31))
            } else {
                c0
            };
            self.emit(
                Some(IrType::U32),
                Inst::Select {
                    cond: is_32,
                    if_true: at_32,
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
            self.emit(
                Some(IrType::U32),
                Inst::Select {
                    cond: is_32,
                    if_true: hi,
                    if_false: r1,
                    ty: IrType::U32,
                },
            )
        };
        self.write_dst(dst, res, uniform, guard);
        Ok(())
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
        ) if b1 == b2 => {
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
