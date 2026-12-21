//! Maxwell `SM_53` Stage 2 ALU/predicate lowering (`MUFU`, `FMNMX`, `IMNMX`, `ISET`, `ICMP`, `ISCADD`, `IADD32I`, `LOP32I`, `PSET`, `PSETP`, `LEA`).
//!
//! Bitfields verified against `Vibeden/src/shader_recompiler/frontend/maxwell/translate/impl/`.

use crate::contract::ShaderError;
use crate::frontend::maxwell::decode::MaxwellOpcode;
use crate::frontend::maxwell::lower::{FLAG_O, FLAG_S, FLAG_Z, FpMods, LowerCtx, PRED_PT, reg_field};
use crate::frontend::maxwell::lower_int::{IaddCarry, IaddMods};
use crate::ir::{CmpOp, Inst, IrType, ValueId};

impl LowerCtx<'_> {
    pub(super) fn lower_mufu(
        &mut self,
        raw: u64,
        guard: Option<ValueId>,
        offset: u32,
    ) -> Result<(), ShaderError> {
        let dest = reg_field(raw, 0);
        let src = self.read_f32(reg_field(raw, 8));
        let sat = ((raw >> 50) & 1) != 0;
        let op_a = self.apply_fp_mods(src, FpMods::from_bits(raw, 46, 48));
        let mut res = match (raw >> 20) & 0x0F {
            0 => self.emit(Some(IrType::F32), Inst::FCos(op_a)),
            1 => self.emit(Some(IrType::F32), Inst::FSin(op_a)),
            2 => self.emit(Some(IrType::F32), Inst::FExp2(op_a)),
            3 => self.emit(Some(IrType::F32), Inst::FLog2(op_a)),
            4 => {
                let one = self.const_f32(1.0);
                self.emit(Some(IrType::F32), Inst::FDiv(one, op_a))
            }
            5 => self.emit(Some(IrType::F32), Inst::FInvSqrt(op_a)),
            8 => self.emit(Some(IrType::F32), Inst::FSqrt(op_a)),
            _ => {
                return Err(ShaderError::UnsupportedFeature {
                    offset,
                    detail: "unsupported MUFU operation",
                });
            }
        };
        if sat {
            res = self.apply_fp_sat(res);
        }
        self.write_f32(dest, res, guard);
        Ok(())
    }

    pub(super) fn lower_fmnmx(
        &mut self,
        raw: u64,
        src_b: ValueId,
        guard: Option<ValueId>,
        offset: u32,
    ) -> Result<(), ShaderError> {
        if ((raw >> 47) & 1) != 0 {
            return Err(ShaderError::UnsupportedFeature {
                offset,
                detail: "FMNMX CC not supported",
            });
        }
        let dest = reg_field(raw, 0);
        let src_a = self.read_f32(reg_field(raw, 8));
        let mut op_a = self.apply_fp_mods(src_a, FpMods::from_bits(raw, 46, 48));
        let mut op_b = self.apply_fp_mods(src_b, FpMods::from_bits(raw, 49, 45));
        if ((raw >> 44) & 1) != 0 {
            op_a = self.flush_subnormal_f32(op_a);
            op_b = self.flush_subnormal_f32(op_b);
        }
        let pred_idx = u8::try_from((raw >> 39) & 7).unwrap_or(PRED_PT);
        let neg_pred = ((raw >> 42) & 1) != 0;
        let cond = self.read_pred(pred_idx, neg_pred);
        let min_val = self.emit(Some(IrType::F32), Inst::FMin(op_a, op_b));
        let max_val = self.emit(Some(IrType::F32), Inst::FMax(op_a, op_b));
        let res = self.emit(
            Some(IrType::F32),
            Inst::Select {
                cond,
                if_true: min_val,
                if_false: max_val,
                ty: IrType::F32,
            },
        );
        self.write_f32(dest, res, guard);
        Ok(())
    }

    pub(super) fn lower_imnmx(
        &mut self,
        raw: u64,
        op_b: ValueId,
        guard: Option<ValueId>,
        offset: u32,
    ) -> Result<(), ShaderError> {
        if ((raw >> 47) & 1) != 0 || ((raw >> 43) & 3) != 0 {
            return Err(ShaderError::UnsupportedFeature {
                offset,
                detail: "IMNMX CC or mode not supported",
            });
        }
        let dest = reg_field(raw, 0);
        let op_a = self.read_u32(reg_field(raw, 8));
        let pred_idx = u8::try_from((raw >> 39) & 7).unwrap_or(PRED_PT);
        let neg_pred = ((raw >> 42) & 1) != 0;
        let cond = self.read_pred(pred_idx, neg_pred);
        let is_signed = ((raw >> 48) & 1) != 0;
        let (min_val, max_val) = if is_signed {
            (
                self.emit(Some(IrType::U32), Inst::SMin(op_a, op_b)),
                self.emit(Some(IrType::U32), Inst::SMax(op_a, op_b)),
            )
        } else {
            (
                self.emit(Some(IrType::U32), Inst::UMin(op_a, op_b)),
                self.emit(Some(IrType::U32), Inst::UMax(op_a, op_b)),
            )
        };
        let res = self.emit(
            Some(IrType::U32),
            Inst::Select {
                cond,
                if_true: min_val,
                if_false: max_val,
                ty: IrType::U32,
            },
        );
        self.write_u32(dest, res, guard);
        Ok(())
    }

    pub(super) fn lower_stage2_int_op(
        &mut self,
        opcode: MaxwellOpcode,
        raw: u64,
        guard: Option<ValueId>,
        off: u32,
    ) -> Result<(), ShaderError> {
        match opcode {
            MaxwellOpcode::ImnmxReg => {
                let b = self.read_u32(reg_field(raw, 20));
                self.lower_imnmx(raw, b, guard, off)?;
            }
            MaxwellOpcode::ImnmxCbuf => {
                let b = self.read_cbuf_u32(raw, off)?;
                self.lower_imnmx(raw, b, guard, off)?;
            }
            MaxwellOpcode::ImnmxImm => {
                let b = self.read_imm20_u32(raw);
                self.lower_imnmx(raw, b, guard, off)?;
            }
            MaxwellOpcode::ShlReg => {
                let s = self.read_u32(reg_field(raw, 20));
                self.lower_shl(raw, s, guard, off)?;
            }
            MaxwellOpcode::ShlCbuf => {
                let s = self.read_cbuf_u32(raw, off)?;
                self.lower_shl(raw, s, guard, off)?;
            }
            MaxwellOpcode::ShlImm => {
                let s = self.read_imm20_u32(raw);
                self.lower_shl(raw, s, guard, off)?;
            }
            MaxwellOpcode::ShrReg => {
                let s = self.read_u32(reg_field(raw, 20));
                self.lower_shr(raw, s, guard, off)?;
            }
            MaxwellOpcode::ShrCbuf => {
                let s = self.read_cbuf_u32(raw, off)?;
                self.lower_shr(raw, s, guard, off)?;
            }
            MaxwellOpcode::ShrImm => {
                let s = self.read_imm20_u32(raw);
                self.lower_shr(raw, s, guard, off)?;
            }
            MaxwellOpcode::ShfLReg => {
                let s = self.read_u32(reg_field(raw, 20));
                self.lower_shf(raw, s, false, guard, off)?;
            }
            MaxwellOpcode::ShfLImm => {
                let s = self.read_shf_imm6(raw, off)?;
                self.lower_shf(raw, s, false, guard, off)?;
            }
            MaxwellOpcode::ShfRReg => {
                let s = self.read_u32(reg_field(raw, 20));
                self.lower_shf(raw, s, true, guard, off)?;
            }
            MaxwellOpcode::ShfRImm => {
                let s = self.read_shf_imm6(raw, off)?;
                self.lower_shf(raw, s, true, guard, off)?;
            }
            MaxwellOpcode::BfeReg => {
                let d = self.read_u32(reg_field(raw, 20));
                self.lower_bfe(raw, d, guard, off)?;
            }
            MaxwellOpcode::BfeCbuf => {
                let d = self.read_cbuf_u32(raw, off)?;
                self.lower_bfe(raw, d, guard, off)?;
            }
            MaxwellOpcode::BfeImm => {
                let d = self.read_imm20_u32(raw);
                self.lower_bfe(raw, d, guard, off)?;
            }
            MaxwellOpcode::BfiReg => {
                let d = self.read_u32(reg_field(raw, 20));
                let b = self.read_u32(reg_field(raw, 39));
                self.lower_bfi(raw, d, b, guard, off)?;
            }
            MaxwellOpcode::BfiCr => {
                let d = self.read_cbuf_u32(raw, off)?;
                let b = self.read_u32(reg_field(raw, 39));
                self.lower_bfi(raw, d, b, guard, off)?;
            }
            MaxwellOpcode::BfiRc => {
                let d = self.read_u32(reg_field(raw, 39));
                let b = self.read_cbuf_u32(raw, off)?;
                self.lower_bfi(raw, d, b, guard, off)?;
            }
            MaxwellOpcode::BfiImm => {
                let d = self.read_imm20_u32(raw);
                let b = self.read_u32(reg_field(raw, 39));
                self.lower_bfi(raw, d, b, guard, off)?;
            }
            MaxwellOpcode::I2iReg => {
                let src = self.read_u32(reg_field(raw, 20));
                self.lower_i2i(raw, src, guard, off)?;
            }
            MaxwellOpcode::I2iCbuf => {
                let src = self.read_cbuf_u32(raw, off)?;
                self.lower_i2i(raw, src, guard, off)?;
            }
            MaxwellOpcode::I2iImm => {
                let src = self.read_imm20_u32(raw);
                self.lower_i2i(raw, src, guard, off)?;
            }
            MaxwellOpcode::XmadReg
            | MaxwellOpcode::XmadCr
            | MaxwellOpcode::XmadRc
            | MaxwellOpcode::XmadImm => self.lower_xmad(opcode, raw, guard, off)?,
            other => self.lower_stage2_int_alu_ext(other, raw, guard, off)?,
        }
        Ok(())
    }

    fn lower_stage2_int_alu_ext(
        &mut self,
        opcode: MaxwellOpcode,
        raw: u64,
        guard: Option<ValueId>,
        off: u32,
    ) -> Result<(), ShaderError> {
        match opcode {
            MaxwellOpcode::IsetReg => {
                let b = self.read_u32(reg_field(raw, 20));
                self.lower_iset(raw, b, guard, off)?;
            }
            MaxwellOpcode::IsetCbuf => {
                let b = self.read_cbuf_u32(raw, off)?;
                self.lower_iset(raw, b, guard, off)?;
            }
            MaxwellOpcode::IsetImm => {
                let b = self.read_imm20_u32(raw);
                self.lower_iset(raw, b, guard, off)?;
            }
            MaxwellOpcode::IcmpReg => {
                let src_a = self.read_u32(reg_field(raw, 20));
                let operand = self.read_u32(reg_field(raw, 39));
                self.lower_icmp(raw, src_a, operand, guard);
            }
            MaxwellOpcode::IcmpRc => {
                let src_a = self.read_u32(reg_field(raw, 39));
                let operand = self.read_cbuf_u32(raw, off)?;
                self.lower_icmp(raw, src_a, operand, guard);
            }
            MaxwellOpcode::IcmpCr => {
                let src_a = self.read_cbuf_u32(raw, off)?;
                let operand = self.read_u32(reg_field(raw, 39));
                self.lower_icmp(raw, src_a, operand, guard);
            }
            MaxwellOpcode::IcmpImm => {
                let src_a = self.read_imm20_u32(raw);
                let operand = self.read_u32(reg_field(raw, 39));
                self.lower_icmp(raw, src_a, operand, guard);
            }
            MaxwellOpcode::IscaddReg => {
                let b = self.read_u32(reg_field(raw, 20));
                self.lower_iscadd(raw, b, guard, off)?;
            }
            MaxwellOpcode::IscaddCbuf => {
                let b = self.read_cbuf_u32(raw, off)?;
                self.lower_iscadd(raw, b, guard, off)?;
            }
            MaxwellOpcode::IscaddImm => {
                let b = self.read_imm20_u32(raw);
                self.lower_iscadd(raw, b, guard, off)?;
            }
            MaxwellOpcode::Iscadd32i => self.lower_iscadd32i(raw, guard),
            MaxwellOpcode::Iadd32i => self.lower_iadd32i(raw, guard, off)?,
            MaxwellOpcode::Lop32i => self.lower_lop32i(raw, guard, off)?,
            MaxwellOpcode::Psetp => self.lower_psetp(raw, guard, off)?,
            MaxwellOpcode::Pset => self.lower_pset(raw, guard, off)?,
            MaxwellOpcode::LeaLoReg => {
                let base = self.read_u32(reg_field(raw, 20));
                self.lower_lea_lo(raw, base, guard, off)?;
            }
            MaxwellOpcode::LeaLoCbuf => {
                let base = self.read_cbuf_u32(raw, off)?;
                self.lower_lea_lo(raw, base, guard, off)?;
            }
            MaxwellOpcode::LeaLoImm => {
                let base = self.read_imm20_u32(raw);
                self.lower_lea_lo(raw, base, guard, off)?;
            }
            MaxwellOpcode::LeaHiReg => {
                let base = self.read_u32(reg_field(raw, 20));
                let scale = u32::try_from((raw >> 28) & 0x1F).unwrap_or(0);
                let neg = ((raw >> 37) & 1) != 0;
                let x = ((raw >> 38) & 1) != 0;
                self.lower_lea_hi(raw, base, (scale, neg, x), guard, off)?;
            }
            MaxwellOpcode::LeaHiCbuf => {
                let base = self.read_cbuf_u32(raw, off)?;
                let scale = u32::try_from((raw >> 51) & 0x1F).unwrap_or(0);
                let neg = ((raw >> 56) & 1) != 0;
                let x = ((raw >> 57) & 1) != 0;
                self.lower_lea_hi(raw, base, (scale, neg, x), guard, off)?;
            }
            other => self.lower_int_ext_op(other, raw, guard, off)?,
        }
        Ok(())
    }

    pub(super) fn read_pred_field(&mut self, raw: u64, idx_shift: u32, neg_shift: u32) -> ValueId {
        let idx = u8::try_from((raw >> idx_shift) & 7).unwrap_or(PRED_PT);
        let neg = ((raw >> neg_shift) & 1) != 0;
        self.read_pred(idx, neg)
    }

    fn lower_iset(
        &mut self,
        raw: u64,
        src_b: ValueId,
        guard: Option<ValueId>,
        offset: u32,
    ) -> Result<(), ShaderError> {
        let x = ((raw >> 43) & 1) != 0;
        let cc = ((raw >> 47) & 1) != 0;
        if x && cc {
            return Err(ShaderError::UnsupportedFeature {
                offset,
                detail: "ISET X+CC not supported",
            });
        }
        let dest = reg_field(raw, 0);
        let src_a = self.read_u32(reg_field(raw, 8));
        let is_signed = ((raw >> 48) & 1) != 0;
        let compare_op = (raw >> 49) & 7;
        let cmp = if x {
            self.eval_ext_int_cmp(src_a, src_b, compare_op, is_signed)
        } else {
            self.eval_int_cmp(src_a, src_b, compare_op, is_signed)
        };
        let bop = (raw >> 45) & 3;
        let pred = self.read_pred_field(raw, 39, 42);
        let cond = self.combine_pred(cmp, pred, bop, offset)?;
        let bf = ((raw >> 44) & 1) != 0;
        let pass_bits = if bf { 0x3F80_0000u32 } else { u32::MAX };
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
        if cc {
            let is_zero = self.emit(
                Some(IrType::U1),
                Inst::CmpU32 {
                    op: CmpOp::Eq,
                    signed: false,
                    lhs: res,
                    rhs: zero,
                },
            );
            self.write_pred(FLAG_Z, is_zero, guard);
            let sign = if bf {
                self.const_bool(false)
            } else {
                self.emit(Some(IrType::U1), Inst::LogicalNot(is_zero))
            };
            self.write_pred(FLAG_S, sign, guard);
            let clear = self.const_bool(false);
            self.write_cc_carry(clear, guard);
            self.write_pred(FLAG_O, clear, guard);
        }
        Ok(())
    }

    fn lower_icmp(&mut self, raw: u64, src_a: ValueId, operand: ValueId, guard: Option<ValueId>) {
        let dest = reg_field(raw, 0);
        let src_true = self.read_u32(reg_field(raw, 8));
        let is_signed = ((raw >> 48) & 1) != 0;
        let zero = self.const_u32(0);
        let cmp = self.eval_int_cmp(operand, zero, (raw >> 49) & 7, is_signed);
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
    }

    fn lower_iscadd_core(
        &mut self,
        dest: u8,
        (mut op_a, mut op_b): (ValueId, ValueId),
        scale: u32,
        (neg_a, neg_b): (bool, bool),
        guard: Option<ValueId>,
    ) -> ((ValueId, ValueId), ValueId) {
        let po = neg_a && neg_b;
        if po {
            let one = self.const_u32(1);
            op_b = self.emit(Some(IrType::U32), Inst::IAdd(op_b, one));
        } else {
            if neg_a {
                let zero = self.const_u32(0);
                op_a = self.emit(Some(IrType::U32), Inst::ISub(zero, op_a));
            }
            if neg_b {
                let zero = self.const_u32(0);
                op_b = self.emit(Some(IrType::U32), Inst::ISub(zero, op_b));
            }
        }
        let shift = self.const_u32(scale);
        let scaled_a = self.emit(Some(IrType::U32), Inst::Shl(op_a, shift));
        let res = self.emit(Some(IrType::U32), Inst::IAdd(scaled_a, op_b));
        self.write_u32(dest, res, guard);
        ((scaled_a, op_b), res)
    }

    fn lower_iscadd(
        &mut self,
        raw: u64,
        op_b: ValueId,
        guard: Option<ValueId>,
        offset: u32,
    ) -> Result<(), ShaderError> {
        let cc = ((raw >> 47) & 1) != 0;
        let dest = reg_field(raw, 0);
        let op_a = self.read_u32(reg_field(raw, 8));
        let neg_b = ((raw >> 48) & 1) != 0;
        let neg_a = ((raw >> 49) & 1) != 0;
        if cc && neg_a && neg_b {
            return Err(ShaderError::UnsupportedFeature {
                offset,
                detail: "ISCADD CC together with PO not supported",
            });
        }
        let scale = u32::try_from((raw >> 39) & 0x1F).unwrap_or(0);
        let (operands, res) =
            self.lower_iscadd_core(dest, (op_a, op_b), scale, (neg_a, neg_b), guard);
        if cc {
            self.write_add_flags(operands, res, guard);
        }
        Ok(())
    }

    fn lower_iscadd32i(&mut self, raw: u64, guard: Option<ValueId>) {
        let cc = ((raw >> 52) & 1) != 0;
        let dest = reg_field(raw, 0);
        let op_a = self.read_u32(reg_field(raw, 8));
        let op_b = self.read_imm32_u32(raw);
        let scale = u32::try_from((raw >> 53) & 0x1F).unwrap_or(0);
        let (operands, res) =
            self.lower_iscadd_core(dest, (op_a, op_b), scale, (false, false), guard);
        if cc {
            self.write_add_flags(operands, res, guard);
        }
    }

    fn lower_iadd32i(
        &mut self,
        raw: u64,
        guard: Option<ValueId>,
        offset: u32,
    ) -> Result<(), ShaderError> {
        let dest = reg_field(raw, 0);
        let op_a = self.read_u32(reg_field(raw, 8));
        let op_b = self.read_imm32_u32(raw);
        let cc = ((raw >> 52) & 1) != 0;
        let x = ((raw >> 53) & 1) != 0;
        let sat = ((raw >> 54) & 1) != 0;
        let po = ((raw >> 55) & 3) == 3;
        let neg_a = !po && ((raw >> 56) & 1) != 0;
        self.lower_iadd_core(
            dest,
            (op_a, op_b),
            IaddMods {
                neg_a,
                neg_b: false,
                po,
            },
            IaddCarry { sat, x, cc },
            guard,
            offset,
        )
    }

    fn lower_lop32i(
        &mut self,
        raw: u64,
        guard: Option<ValueId>,
        offset: u32,
    ) -> Result<(), ShaderError> {
        if ((raw >> 57) & 1) != 0 {
            return Err(ShaderError::UnsupportedFeature {
                offset,
                detail: "LOP32I X not supported",
            });
        }
        let dest = reg_field(raw, 0);
        let op_a = self.read_u32(reg_field(raw, 8));
        let op_b = self.read_imm32_u32(raw);
        let bit_op = (raw >> 53) & 3;
        let inv_a = ((raw >> 55) & 1) != 0;
        let inv_b = ((raw >> 56) & 1) != 0;
        let result = self.lower_lop_core(dest, (op_a, op_b), inv_a, inv_b, bit_op, guard);
        if ((raw >> 52) & 1) != 0 {
            self.write_logic_flags(result, guard);
        }
        Ok(())
    }

    fn lower_psetp(
        &mut self,
        raw: u64,
        guard: Option<ValueId>,
        offset: u32,
    ) -> Result<(), ShaderError> {
        let dest_b = u8::try_from(raw & 7).unwrap_or(PRED_PT);
        let dest_a = u8::try_from((raw >> 3) & 7).unwrap_or(PRED_PT);
        let pred_a = self.read_pred_field(raw, 12, 15);
        let pred_b = self.read_pred_field(raw, 29, 32);
        let pred_c = self.read_pred_field(raw, 39, 42);
        let bop_1 = (raw >> 24) & 3;
        let bop_2 = (raw >> 45) & 3;
        let lhs_a = self.combine_pred(pred_a, pred_b, bop_1, offset)?;
        let not_a = self.emit(Some(IrType::U1), Inst::LogicalNot(pred_a));
        let lhs_b = self.combine_pred(not_a, pred_b, bop_1, offset)?;
        let res_a = self.combine_pred(lhs_a, pred_c, bop_2, offset)?;
        let res_b = self.combine_pred(lhs_b, pred_c, bop_2, offset)?;
        self.write_pred(dest_a, res_a, guard);
        self.write_pred(dest_b, res_b, guard);
        Ok(())
    }

    fn lower_pset(
        &mut self,
        raw: u64,
        guard: Option<ValueId>,
        offset: u32,
    ) -> Result<(), ShaderError> {
        if ((raw >> 47) & 1) != 0 {
            return Err(ShaderError::UnsupportedFeature {
                offset,
                detail: "PSET CC not supported",
            });
        }
        let dest = reg_field(raw, 0);
        let pred_a = self.read_pred_field(raw, 12, 15);
        let pred_b = self.read_pred_field(raw, 29, 32);
        let pred_c = self.read_pred_field(raw, 39, 42);
        let bop_1 = (raw >> 24) & 3;
        let bop_2 = (raw >> 45) & 3;
        let lhs = self.combine_pred(pred_a, pred_b, bop_1, offset)?;
        let cond = self.combine_pred(lhs, pred_c, bop_2, offset)?;
        let pass_bits = if ((raw >> 44) & 1) != 0 {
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

    fn lower_lea_lo(
        &mut self,
        raw: u64,
        base: ValueId,
        guard: Option<ValueId>,
        offset: u32,
    ) -> Result<(), ShaderError> {
        if ((raw >> 46) & 1) != 0 || ((raw >> 47) & 1) != 0 || ((raw >> 48) & 7) != 7 {
            return Err(ShaderError::UnsupportedFeature {
                offset,
                detail: "LEA_lo X/CC/dest_pred not supported",
            });
        }
        let dest = reg_field(raw, 0);
        let offset_lo = self.read_u32(reg_field(raw, 8));
        let off_val = if ((raw >> 45) & 1) != 0 {
            let zero = self.const_u32(0);
            self.emit(Some(IrType::U32), Inst::ISub(zero, offset_lo))
        } else {
            offset_lo
        };
        let scale = u32::try_from((raw >> 39) & 0x1F).unwrap_or(0);
        let shift = self.const_u32(scale);
        let scaled = self.emit(Some(IrType::U32), Inst::Shl(off_val, shift));
        let res = self.emit(Some(IrType::U32), Inst::IAdd(base, scaled));
        self.write_u32(dest, res, guard);
        Ok(())
    }

    fn lower_lea_hi(
        &mut self,
        raw: u64,
        base: ValueId,
        (scale, neg, x): (u32, bool, bool),
        guard: Option<ValueId>,
        offset: u32,
    ) -> Result<(), ShaderError> {
        if x || ((raw >> 47) & 1) != 0 || ((raw >> 48) & 7) != 7 {
            return Err(ShaderError::UnsupportedFeature {
                offset,
                detail: "LEA.HI X/CC/dest_pred not supported",
            });
        }
        let dest = reg_field(raw, 0);
        let mut lo = self.read_u32(reg_field(raw, 8));
        let mut hi = self.read_u32(reg_field(raw, 39));
        if neg {
            let zero = self.const_u32(0);
            let one = self.const_u32(1);
            let lo_nz = self.emit(
                Some(IrType::U1),
                Inst::CmpU32 {
                    op: crate::ir::CmpOp::Ne,
                    signed: false,
                    lhs: lo,
                    rhs: zero,
                },
            );
            let borrow = self.emit(
                Some(IrType::U32),
                Inst::Select {
                    cond: lo_nz,
                    if_true: one,
                    if_false: zero,
                    ty: IrType::U32,
                },
            );
            lo = self.emit(Some(IrType::U32), Inst::ISub(zero, lo));
            let neg_hi = self.emit(Some(IrType::U32), Inst::ISub(zero, hi));
            hi = self.emit(Some(IrType::U32), Inst::ISub(neg_hi, borrow));
        }
        // Guard scale == 0 so we never shift a 32-bit word by 32 (UB in SPIR-V).
        let scaled = if scale == 0 {
            hi
        } else {
            let hi_scale = 32_u32.saturating_sub(scale);
            let c_hi_scale = self.const_u32(hi_scale);
            let c_scale = self.const_u32(scale);
            let lo_part = self.emit(Some(IrType::U32), Inst::ShrU(lo, c_hi_scale));
            let hi_part = self.emit(Some(IrType::U32), Inst::Shl(hi, c_scale));
            self.emit(Some(IrType::U32), Inst::BitOr(lo_part, hi_part))
        };
        let res = self.emit(Some(IrType::U32), Inst::IAdd(base, scaled));
        self.write_u32(dest, res, guard);
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use crate::contract::{ShaderError, TranslateConfig};
    use crate::frontend::maxwell::{lower_maxwell, pack_bundles};
    use crate::header::{MaxwellHeader, PixelImap};
    use crate::ir::Inst;

    const PT: u64 = 7 << 16;
    const EXIT: u64 = (0xE300u64 << 48) | PT | 0x0F;

    fn lower_fs(insns: &[u64]) -> Result<Vec<Inst>, ShaderError> {
        let hdr = MaxwellHeader::parse(&MaxwellHeader::synthetic_fragment(
            &[
                (0, [PixelImap::Perspective; 4]),
                (1, [PixelImap::ScreenLinear; 4]),
            ],
            0x0000_000F,
            false,
        ))
        .unwrap();
        let out = lower_maxwell(&hdr, &pack_bundles(insns), &TranslateConfig::default())?;
        Ok(out
            .program
            .blocks
            .into_iter()
            .flat_map(|b| b.insts.into_iter().map(|n| n.inst))
            .collect())
    }

    fn lower_vs(insns: &[u64]) -> Result<Vec<Inst>, ShaderError> {
        let hdr = MaxwellHeader::parse(&MaxwellHeader::synthetic_vertex(&[], 0xF, &[])).unwrap();
        let out = lower_maxwell(&hdr, &pack_bundles(insns), &TranslateConfig::default())?;
        Ok(out
            .program
            .blocks
            .into_iter()
            .flat_map(|b| b.insts.into_iter().map(|n| n.inst))
            .collect())
    }

    #[test]
    fn stage2_mufu_and_fmnmx_imnmx_flags_and_variants() {
        let base = lower_fs(&[(0x5080u64 << 48) | (8u64 << 20) | PT, EXIT]).unwrap();
        assert!(base.iter().any(|i| matches!(i, Inst::FSqrt(_))));
        assert!(
            !base
                .iter()
                .any(|i| matches!(i, Inst::FAbs(_) | Inst::FNeg(_) | Inst::Select { .. }))
        );
        let m_abs =
            lower_fs(&[(0x5080u64 << 48) | (1u64 << 46) | (1u64 << 20) | PT, EXIT]).unwrap();
        assert!(m_abs.iter().any(|i| matches!(i, Inst::FAbs(_))));
        assert!(
            !m_abs
                .iter()
                .any(|i| matches!(i, Inst::FNeg(_) | Inst::FMin(_, _) | Inst::FMax(_, _)))
        );
        let m_neg =
            lower_fs(&[(0x5080u64 << 48) | (1u64 << 48) | (2u64 << 20) | PT, EXIT]).unwrap();
        assert!(m_neg.iter().any(|i| matches!(i, Inst::FNeg(_))));
        let m_sat =
            lower_fs(&[(0x5080u64 << 48) | (1u64 << 50) | (3u64 << 20) | PT, EXIT]).unwrap();
        assert!(m_sat.iter().any(|i| matches!(i, Inst::FMax(_, _))));
        assert!(m_sat.iter().any(|i| matches!(i, Inst::FMin(_, _))));
        for (op_id, check) in [
            (
                0u64,
                (|i: &Inst| matches!(i, Inst::FCos(_))) as fn(&Inst) -> bool,
            ),
            (1, |i| matches!(i, Inst::FSin(_))),
            (2, |i| matches!(i, Inst::FExp2(_))),
            (3, |i| matches!(i, Inst::FLog2(_))),
            (4, |i| matches!(i, Inst::FDiv(_, _))),
            (5, |i| matches!(i, Inst::FInvSqrt(_))),
            (8, |i| matches!(i, Inst::FSqrt(_))),
        ] {
            let insts = lower_fs(&[(0x5080u64 << 48) | (op_id << 20) | PT, EXIT]).unwrap();
            assert!(insts.iter().any(check), "MUFU op {op_id}");
        }

        let fm0 = lower_fs(&[(0x5C60u64 << 48) | (7u64 << 39) | PT, EXIT]).unwrap();
        assert!(fm0.iter().any(|i| matches!(i, Inst::FMin(_, _))));
        assert!(fm0.iter().any(|i| matches!(i, Inst::FMax(_, _))));
        assert!(
            !fm0.iter()
                .any(|i| matches!(i, Inst::FAbs(_) | Inst::FNeg(_)))
        );
        assert!(!fm0.contains(&Inst::ConstU32(0x0080_0000)));
        // FMNMX.FTZ (bit 44) flushes subnormals on both operands before FMin/FMax.
        let fm_ftz =
            lower_fs(&[(0x5C60u64 << 48) | (1u64 << 44) | (7u64 << 39) | PT, EXIT]).unwrap();
        assert_eq!(
            fm_ftz
                .iter()
                .filter(|i| matches!(i, Inst::ConstU32(0x0080_0000)))
                .count(),
            2
        );
        assert!(fm_ftz.iter().any(|i| matches!(i, Inst::FMin(_, _))));
        assert!(fm_ftz.iter().any(|i| matches!(i, Inst::FMax(_, _))));
        assert!(fm0.contains(&Inst::ConstBool(true)));
        for bit in [46u32, 49] {
            let f =
                lower_fs(&[(0x5C60u64 << 48) | (1u64 << bit) | (7u64 << 39) | PT, EXIT]).unwrap();
            assert!(f.iter().any(|i| matches!(i, Inst::FAbs(_))));
            assert!(!f.iter().any(|i| matches!(i, Inst::FNeg(_))));
        }
        for bit in [45u32, 48] {
            let f =
                lower_fs(&[(0x5C60u64 << 48) | (1u64 << bit) | (7u64 << 39) | PT, EXIT]).unwrap();
            assert!(f.iter().any(|i| matches!(i, Inst::FNeg(_))));
            assert!(!f.iter().any(|i| matches!(i, Inst::FAbs(_))));
        }
        let fm_np = lower_fs(&[(0x5C60u64 << 48) | (1u64 << 42) | PT, EXIT]).unwrap();
        assert!(fm_np.iter().any(|i| matches!(i, Inst::LogicalNot(_))));
        let fm_p0 = lower_fs(&[(0x5C60u64 << 48) | PT, EXIT]).unwrap();
        assert!(!fm_p0.iter().any(|i| matches!(i, Inst::LogicalNot(_))));
        assert!(!fm_p0.contains(&Inst::ConstBool(true)));
        let fm_cb = lower_fs(&[(0x4C60u64 << 48) | (7u64 << 39) | PT, EXIT]).unwrap();
        assert!(fm_cb.iter().any(|i| matches!(i, Inst::LoadCbuf { .. })));
        assert!(fm_cb.iter().any(|i| matches!(i, Inst::FMin(_, _))));
        let fm_im = lower_fs(&[
            (0x3860u64 << 48) | (7u64 << 39) | (0x3F800u64 << 20) | PT,
            EXIT,
        ])
        .unwrap();
        assert!(fm_im.contains(&Inst::ConstF32(1.0f32.to_bits())));
        assert!(fm_im.iter().any(|i| matches!(i, Inst::FMin(_, _))));

        let im_u = lower_fs(&[(0x5C20u64 << 48) | PT, EXIT]).unwrap();
        assert!(im_u.iter().any(|i| matches!(i, Inst::UMin(_, _))));
        assert!(
            !im_u
                .iter()
                .any(|i| matches!(i, Inst::SMin(_, _) | Inst::LogicalNot(_)))
        );
        let im_s = lower_fs(&[(0x5C20u64 << 48) | (1u64 << 48) | (1u64 << 42) | PT, EXIT]).unwrap();
        assert!(im_s.iter().any(|i| matches!(i, Inst::SMin(_, _))));
        assert!(im_s.iter().any(|i| matches!(i, Inst::LogicalNot(_))));
        assert!(!im_s.iter().any(|i| matches!(i, Inst::UMin(_, _))));
        let im_pt = lower_fs(&[(0x5C20u64 << 48) | (7u64 << 39) | PT, EXIT]).unwrap();
        assert!(im_pt.contains(&Inst::ConstBool(true)));
        let im_cb = lower_fs(&[(0x4C20u64 << 48) | (7u64 << 39) | PT, EXIT]).unwrap();
        assert!(im_cb.iter().any(|i| matches!(i, Inst::LoadCbuf { .. })));
        assert!(im_cb.iter().any(|i| matches!(i, Inst::UMin(_, _))));
        let im_im =
            lower_fs(&[(0x3820u64 << 48) | (7u64 << 39) | (9u64 << 20) | PT, EXIT]).unwrap();
        assert!(im_im.contains(&Inst::ConstU32(9)));
        assert!(im_im.iter().any(|i| matches!(i, Inst::UMin(_, _))));
    }

    #[test]
    fn stage2_fail_closed_guards_reject_unmodeled_flags() {
        let bad_cases: &[u64] = &[
            (0x5080u64 << 48) | (6u64 << 20) | PT,
            (0x5C60u64 << 48) | (1u64 << 47) | PT,
            (0x5C20u64 << 48) | (1u64 << 47) | PT,
            (0x5C20u64 << 48) | (1u64 << 43) | PT,
            (0x5C48u64 << 48) | (1u64 << 43) | PT,
            (0x5C48u64 << 48) | (1u64 << 47) | PT,
            (0x5C28u64 << 48) | (1u64 << 47) | PT,
            (0x5BF8u64 << 48) | (1u64 << 47) | PT,
            (0x5BF8u64 << 48) | (1u64 << 48) | PT,
            (0x5BF8u64 << 48) | (1u64 << 37) | PT,
            (0x36F8u64 << 48) | (1u64 << 26) | PT,
            (0x36F8u64 << 48) | (1u64 << 56) | PT,
            (0x38F8u64 << 48) | (1u64 << 26) | PT,
            (0x5C00u64 << 48) | (1u64 << 47) | PT,
            (0x5BF0u64 << 48) | (1u64 << 47) | PT,
            (0x5CB8u64 << 48) | (1u64 << 47) | PT | (2u64 << 10) | (2u64 << 8),
            (0x5CB8u64 << 48) | PT | (3u64 << 10) | (2u64 << 8),
            (0x5CB8u64 << 48) | PT | (2u64 << 10) | (3u64 << 8),
            (0x5CB8u64 << 48) | (1u64 << 41) | PT | (2u64 << 10) | (2u64 << 8),
            (0x5CB8u64 << 48) | (1u64 << 41) | PT | (1u64 << 10) | (2u64 << 8),
            (0x5CB8u64 << 48) | (3u64 << 41) | PT | (1u64 << 10) | (2u64 << 8),
            (0x5CB0u64 << 48) | (1u64 << 47) | PT | (2u64 << 10) | (2u64 << 8),
            (0x5CB0u64 << 48) | PT | (3u64 << 10) | (2u64 << 8),
            (0x5CB0u64 << 48) | PT | (2u64 << 10) | (3u64 << 8),
            (0x38B0u64 << 48) | PT | (2u64 << 10) | (2u64 << 8),
            (0x5CA8u64 << 48) | PT | (3u64 << 10) | (2u64 << 8),
            (0x5CA8u64 << 48) | PT | (2u64 << 10) | (3u64 << 8),
            (0x5CA8u64 << 48) | PT | (2u64 << 8),
            (0x5CA8u64 << 48) | PT | (2u64 << 10),
            (0x5CE0u64 << 48) | PT | (3u64 << 10) | (2u64 << 8),
            (0x5CE0u64 << 48) | PT | (2u64 << 10) | (3u64 << 8),
            (0x5CE0u64 << 48) | (1u64 << 41) | PT | (2u64 << 10) | (2u64 << 8),
            (0x5CE0u64 << 48) | (1u64 << 41) | PT | (1u64 << 10) | (2u64 << 8),
            (0x5CE0u64 << 48) | (3u64 << 41) | PT | (1u64 << 10) | (2u64 << 8),
            (0x5CE0u64 << 48) | (4u64 << 41) | PT | (2u64 << 8),
            (0x5B00u64 << 48) | (1u64 << 38) | PT,
            (0x5B00u64 << 48) | (3u64 << 50) | PT,
            (0x5100u64 << 48) | (1u64 << 54) | PT,
            (0x4E00u64 << 48) | (1u64 << 54) | PT,
            (0x3600u64 << 48) | (1u64 << 38) | PT,
            (0xF0C8u64 << 48) | (99u64 << 20) | PT,
            (0xF0C8u64 << 48) | (33u64 << 20) | PT,
            (0xF0C8u64 << 48) | (37u64 << 20) | PT,
            (0xEFD8u64 << 48) | (0x2FCu64 << 20) | PT | (255u64 << 8),
            (0xEFD8u64 << 48) | (0x2F8u64 << 20) | PT | (255u64 << 8),
            (0xE000u64 << 48) | (1u64 << 52) | (32u64 << 30) | PT | (255u64 << 8),
            (0xE000u64 << 48) | (3u64 << 54) | (32u64 << 30) | PT | (255u64 << 8),
            (0xD000u64 << 48) | (1u64 << 59) | (14u64 << 53) | PT,
            (0xD000u64 << 48) | (1u64 << 59) | (1u64 << 53) | (6u64 << 50) | PT,
            (0xD000u64 << 48) | (1u64 << 59) | (1u64 << 53) | (4u64 << 50) | PT | 1,
            (0xD000u64 << 48) | (1u64 << 59) | (1u64 << 53) | (4u64 << 50) | (3u64 << 28) | PT,
            (0xC000u64 << 48) | (7u64 << 51) | (5u64 << 28) | PT,
            (0xC000u64 << 48) | (2u64 << 28) | PT,
            (0xC000u64 << 48) | (4u64 << 55) | (7u64 << 51) | (2u64 << 28) | PT,
            (0xC000u64 << 48) | (1u64 << 58) | (7u64 << 51) | (2u64 << 28) | PT,
            (0xDC00u64 << 48) | (7u64 << 51) | (5u64 << 28) | PT,
            (0xDC00u64 << 48) | (1u64 << 50) | (7u64 << 51) | (4u64 << 28) | PT,
            (0xDC00u64 << 48) | (2u64 << 28) | PT,
            (0xDC00u64 << 48) | (1u64 << 54) | (7u64 << 51) | (2u64 << 28) | PT,
        ];
        for &insn in bad_cases {
            assert!(
                matches!(
                    lower_fs(&[insn, EXIT]),
                    Err(ShaderError::UnsupportedFeature { .. })
                ),
                "expected UnsupportedFeature for 0x{insn:016x}"
            );
        }

        // [B1]/[B4] Stage guards in Vertex stage: IPA and S2R TID fail closed.
        let bad_vs: &[u64] = &[
            (0xE000u64 << 48) | (32u64 << 30) | PT | (255u64 << 8),
            (0xF0C8u64 << 48) | (33u64 << 20) | PT,
        ];
        for &insn in bad_vs {
            assert!(
                matches!(
                    lower_vs(&[insn, EXIT]),
                    Err(ShaderError::UnsupportedFeature { .. })
                ),
                "expected UnsupportedFeature in vertex stage for 0x{insn:016x}"
            );
        }
    }

    #[test]
    fn stage2_iset_variants_and_flags() {
        use crate::ir::{CmpOp, IrType};

        // Exact amberlith intmath ISET_cbuf word: ISET.EQ.U32.AND R1, RZ, c[0x2][0x0], PT.
        let iset_cbuf = 0x4b54_0388_0007_ff01u64;
        let ic = lower_fs(&[iset_cbuf, EXIT]).unwrap();
        assert!(ic.iter().any(|i| matches!(
            i,
            Inst::LoadCbuf {
                binding: 2,
                byte_offset: 0
            }
        )));
        assert!(ic.iter().any(|i| matches!(
            i,
            Inst::CmpU32 {
                op: CmpOp::Eq,
                signed: false,
                ..
            }
        )));
        assert!(ic.iter().any(|i| matches!(i, Inst::LogicalAnd(_, _))));
        assert!(ic.iter().any(|i| matches!(i, Inst::ConstU32(u32::MAX))));
        assert!(ic.iter().any(|i| matches!(
            i,
            Inst::Select {
                ty: IrType::U32,
                ..
            }
        )));

        // ISET_reg: signed LT, bf=1 (0x3F80_0000), bop=OR(1), negated P0.
        let set_p0 = (0x5B60u64 << 48)
            | (2u64 << 49)
            | (7u64 << 39)
            | (2u64 << 20)
            | PT
            | (1u64 << 8)
            | 0x07;
        let iset_reg = (0x5B50u64 << 48)
            | (1u64 << 49) // LT
            | (1u64 << 48) // signed
            | (1u64 << 45) // OR
            | (1u64 << 44) // bf=1
            | (1u64 << 42) // neg pred
            | PT
            | (2u64 << 20)
            | (1u64 << 8);
        let ir = lower_fs(&[set_p0, iset_reg, EXIT]).unwrap();
        assert!(ir.iter().any(|i| matches!(
            i,
            Inst::CmpU32 {
                op: CmpOp::Lt,
                signed: true,
                ..
            }
        )));
        assert!(ir.iter().any(|i| matches!(i, Inst::LogicalOr(_, _))));
        assert!(ir.iter().any(|i| matches!(i, Inst::ConstU32(0x3F80_0000))));

        // ISET_imm: unsigned GE, bop=XOR(2), imm=5.
        let iset_imm = (0x3650u64 << 48)
            | (6u64 << 49) // GE
            | (2u64 << 45) // XOR
            | (7u64 << 39) // PT
            | (5u64 << 20)
            | PT
            | (1u64 << 8);
        let ii = lower_fs(&[iset_imm, EXIT]).unwrap();
        assert!(ii.iter().any(|i| matches!(i, Inst::ConstU32(5))));
        assert!(ii.iter().any(|i| matches!(
            i,
            Inst::CmpU32 {
                op: CmpOp::Ge,
                signed: false,
                ..
            }
        )));
        assert!(ii.iter().any(|i| matches!(i, Inst::LogicalXor(_, _))));

        // ISET.X (bit 43) and ISET.CC (bit 47) now lower; X+CC and bop=3 stay fail-closed.
        let ix = lower_fs(&[iset_cbuf | (1u64 << 43), EXIT]).unwrap();
        assert!(ix.iter().any(|i| matches!(i, Inst::LogicalAnd(_, _))));
        let icc = lower_fs(&[iset_cbuf | (1u64 << 47), EXIT]).unwrap();
        assert!(icc.iter().any(|i| matches!(
            i,
            Inst::CmpU32 {
                op: CmpOp::Eq,
                signed: false,
                ..
            }
        )));
        for bad in [
            iset_cbuf | (1u64 << 43) | (1u64 << 47),
            iset_cbuf | (3u64 << 45),
        ] {
            assert!(matches!(
                lower_fs(&[bad, EXIT]),
                Err(ShaderError::UnsupportedFeature { .. })
            ));
        }
    }

    #[test]
    fn stage2_icmp_variants() {
        use crate::ir::{CmpOp, IrType};
        let mov32i = |dst: u64, imm: u32| {
            (0x0100u64 << 48) | (u64::from(imm) << 20) | PT | (0xFu64 << 12) | dst
        };

        // ICMP: Reg (signed Gt), Rc (unsigned Ne, cbuf), Cr (unsigned Eq, cbuf), Imm (unsigned Le, imm=99).
        let icmp_reg = (0x5B40u64 << 48)
            | (4u64 << 49)
            | (1u64 << 48)
            | (3u64 << 39)
            | (2u64 << 20)
            | PT
            | (1u64 << 8);
        let irg = lower_fs(&[mov32i(1, 11), mov32i(2, 22), mov32i(3, 33), icmp_reg, EXIT]).unwrap();
        assert!(irg.iter().any(|i| matches!(
            i,
            Inst::CmpU32 {
                op: CmpOp::Gt,
                signed: true,
                ..
            }
        )));
        assert!(irg.iter().any(|i| matches!(
            i,
            Inst::Select {
                ty: IrType::U32,
                ..
            }
        )));

        let icmp_rc =
            (0x5340u64 << 48) | (5u64 << 49) | (3u64 << 39) | (1u64 << 20) | PT | (1u64 << 8);
        let irc = lower_fs(&[mov32i(1, 11), mov32i(3, 33), icmp_rc, EXIT]).unwrap();
        assert!(irc.iter().any(|i| matches!(
            i,
            Inst::LoadCbuf {
                binding: 0,
                byte_offset: 4
            }
        )));
        assert!(irc.iter().any(|i| matches!(
            i,
            Inst::CmpU32 {
                op: CmpOp::Ne,
                signed: false,
                ..
            }
        )));

        let icmp_cr =
            (0x4B40u64 << 48) | (2u64 << 49) | (3u64 << 39) | (2u64 << 20) | PT | (1u64 << 8);
        let icr = lower_fs(&[mov32i(1, 11), mov32i(3, 33), icmp_cr, EXIT]).unwrap();
        assert!(icr.iter().any(|i| matches!(
            i,
            Inst::LoadCbuf {
                binding: 0,
                byte_offset: 8
            }
        )));
        assert!(icr.iter().any(|i| matches!(
            i,
            Inst::CmpU32 {
                op: CmpOp::Eq,
                signed: false,
                ..
            }
        )));

        let icmp_imm =
            (0x3640u64 << 48) | (3u64 << 49) | (3u64 << 39) | (99u64 << 20) | PT | (1u64 << 8);
        let iim = lower_fs(&[mov32i(1, 11), mov32i(3, 33), icmp_imm, EXIT]).unwrap();
        assert!(iim.iter().any(|i| matches!(i, Inst::ConstU32(99))));
        assert!(iim.iter().any(|i| matches!(
            i,
            Inst::CmpU32 {
                op: CmpOp::Le,
                signed: false,
                ..
            }
        )));
    }

    #[test]
    fn stage2_iscadd_iadd32i_lop32i_variants_and_flags() {
        // ISCADD reg (neg_a, scale=3), cbuf (neg_b, scale=2), imm (po=neg_a&neg_b, scale=4), 32i (scale=5).
        let isc_reg =
            (0x5C18u64 << 48) | (1u64 << 49) | (3u64 << 39) | (2u64 << 20) | PT | (1u64 << 8);
        let r1 = lower_fs(&[isc_reg, EXIT]).unwrap();
        assert!(r1.iter().any(|i| matches!(i, Inst::ISub(_, _))));
        assert!(r1.iter().any(|i| matches!(i, Inst::ConstU32(3))));
        assert!(r1.iter().any(|i| matches!(i, Inst::Shl(_, _))));
        assert!(r1.iter().any(|i| matches!(i, Inst::IAdd(_, _))));

        let isc_cbuf =
            (0x4C18u64 << 48) | (1u64 << 48) | (2u64 << 39) | (1u64 << 20) | PT | (1u64 << 8);
        let r2 = lower_fs(&[isc_cbuf, EXIT]).unwrap();
        assert!(r2.iter().any(|i| matches!(
            i,
            Inst::LoadCbuf {
                binding: 0,
                byte_offset: 4
            }
        )));
        assert!(r2.iter().any(|i| matches!(i, Inst::ISub(_, _))));
        assert!(r2.iter().any(|i| matches!(i, Inst::ConstU32(2))));

        let isc_imm_po = (0x3818u64 << 48)
            | (1u64 << 49)
            | (1u64 << 48)
            | (4u64 << 39)
            | (7u64 << 20)
            | PT
            | (1u64 << 8);
        let r3 = lower_fs(&[isc_imm_po, EXIT]).unwrap();
        assert!(!r3.iter().any(|i| matches!(i, Inst::ISub(_, _))));
        assert!(r3.iter().any(|i| matches!(i, Inst::ConstU32(1))));
        assert!(r3.iter().any(|i| matches!(i, Inst::ConstU32(4))));
        assert_eq!(
            r3.iter().filter(|i| matches!(i, Inst::IAdd(_, _))).count(),
            2
        );

        let isc_32i = (0x1400u64 << 48) | (5u64 << 53) | (0x1234_5678u64 << 20) | PT | (1u64 << 8);
        let r4 = lower_fs(&[isc_32i, EXIT]).unwrap();
        assert!(!r4.iter().any(|i| matches!(i, Inst::ISub(_, _))));
        assert!(r4.iter().any(|i| matches!(i, Inst::ConstU32(0x1234_5678))));
        assert!(r4.iter().any(|i| matches!(i, Inst::ConstU32(5))));
        assert!(r4.iter().any(|i| matches!(i, Inst::Shl(_, _))));

        assert!(lower_fs(&[isc_reg | (1u64 << 47), EXIT]).is_ok());
        assert!(lower_fs(&[isc_32i | (1u64 << 52), EXIT]).is_ok());

        // IADD32I: normal, neg_a (bit 56), po (bits [56:55]=3), and fail-closed cc/x/sat.
        let iadd_base = (0x1C00u64 << 48) | (0xDEAD_BEEFu64 << 20) | PT | (1u64 << 8);
        let a0 = lower_fs(&[iadd_base, EXIT]).unwrap();
        assert!(a0.iter().any(|i| matches!(i, Inst::ConstU32(0xDEAD_BEEF))));
        assert!(!a0.iter().any(|i| matches!(i, Inst::ISub(_, _))));
        assert_eq!(
            a0.iter().filter(|i| matches!(i, Inst::IAdd(_, _))).count(),
            1
        );

        let a_neg = lower_fs(&[iadd_base | (1u64 << 56), EXIT]).unwrap();
        assert!(a_neg.iter().any(|i| matches!(i, Inst::ISub(_, _))));
        assert_eq!(
            a_neg
                .iter()
                .filter(|i| matches!(i, Inst::IAdd(_, _)))
                .count(),
            1
        );

        let a_po = lower_fs(&[iadd_base | (3u64 << 55), EXIT]).unwrap();
        assert!(!a_po.iter().any(|i| matches!(i, Inst::ISub(_, _))));
        assert!(a_po.iter().any(|i| matches!(i, Inst::ConstU32(1))));
        assert_eq!(
            a_po.iter()
                .filter(|i| matches!(i, Inst::IAdd(_, _)))
                .count(),
            2
        );

        // IADD32I.CC sets carry and IADD32I.X consumes it; SAT and CC+X/CC+PO/X+PO fail closed.
        let cc_x = lower_fs(&[iadd_base | (1u64 << 52), iadd_base | (1u64 << 53), EXIT]).unwrap();
        assert!(cc_x.iter().any(|i| matches!(
            i,
            Inst::CmpU32 {
                op: crate::ir::CmpOp::Lt,
                signed: false,
                ..
            }
        )));
        assert!(cc_x.iter().any(|i| matches!(i, Inst::Select { .. })));

        for bad_mask in [
            1u64 << 54,                  // SAT
            (1u64 << 52) | (1u64 << 53), // CC + X
            (1u64 << 52) | (3u64 << 55), // CC + PO
            (1u64 << 53) | (3u64 << 55), // X + PO
        ] {
            assert!(matches!(
                lower_fs(&[iadd_base | bad_mask, EXIT]),
                Err(ShaderError::UnsupportedFeature { .. })
            ));
        }

        // LOP32I: all 4 bit_ops + inv_a/inv_b + fail-closed cc/x.
        let lop_base = (0x0400u64 << 48) | (0x00FF_00FFu64 << 20) | PT | (1u64 << 8);
        let l_and = lower_fs(&[lop_base | (1u64 << 55), EXIT]).unwrap();
        assert!(l_and.iter().any(|i| matches!(i, Inst::BitNot(_))));
        assert!(l_and.iter().any(|i| matches!(i, Inst::BitAnd(_, _))));
        let lop_or = lower_fs(&[lop_base | (1u64 << 53) | (1u64 << 56), EXIT]).unwrap();
        assert!(lop_or.iter().any(|i| matches!(i, Inst::BitNot(_))));
        assert!(lop_or.iter().any(|i| matches!(i, Inst::BitOr(_, _))));
        let lop_exor = lower_fs(&[lop_base | (2u64 << 53), EXIT]).unwrap();
        assert!(!lop_exor.iter().any(|i| matches!(i, Inst::BitNot(_))));
        assert!(lop_exor.iter().any(|i| matches!(i, Inst::BitXor(_, _))));
        let l_pass = lower_fs(&[lop_base | (3u64 << 53), EXIT]).unwrap();
        assert!(
            l_pass
                .iter()
                .any(|i| matches!(i, Inst::ConstU32(0x00FF_00FF)))
        );
        assert!(!l_pass.iter().any(|i| matches!(
            i,
            Inst::BitAnd(_, _) | Inst::BitOr(_, _) | Inst::BitXor(_, _)
        )));

        assert!(lower_fs(&[lop_base | (1u64 << 52), EXIT]).is_ok());
        assert!(matches!(
            lower_fs(&[lop_base | (1u64 << 57), EXIT]),
            Err(ShaderError::UnsupportedFeature { .. })
        ));
    }

    fn lower_fs_nodes(insns: &[u64]) -> Vec<(crate::ir::ValueId, Inst)> {
        let hdr = MaxwellHeader::parse(&MaxwellHeader::synthetic_fragment(&[], 0x0000_000F, false))
            .unwrap();
        let out = lower_maxwell(&hdr, &pack_bundles(insns), &TranslateConfig::default()).unwrap();
        out.program
            .blocks
            .into_iter()
            .flat_map(|b| b.insts.into_iter().map(|n| (n.id, n.inst)))
            .collect()
    }

    #[test]
    fn stage2_psetp_ssa_and_flags() {
        use crate::ir::{IrType, ValueId};
        let isetp = |dst_a: u64, src_b: u64| {
            (0x5B60u64 << 48)
                | (2u64 << 49)
                | (7u64 << 39)
                | (src_b << 20)
                | PT
                | (1u64 << 8)
                | (dst_a << 3)
                | 7
        };

        // Seed P0, P1, P2 via ISETP (3 LogicalAnd results), then PSETP P3, P4, !P0, P1, !P2, OR(1), XOR(2).
        let psetp = (0x5090u64 << 48)
            | (2u64 << 45) // bop_2 = XOR
            | (1u64 << 42) // neg_c
            | (2u64 << 39) // pred_c = P2
            | (1u64 << 29) // pred_b = P1
            | (1u64 << 24) // bop_1 = OR
            | PT
            | (1u64 << 15) // neg_a
            | (3u64 << 3)  // dest_a = P3
            | 4; // dest_b = P4
        let sel_p3 = (0x5CA0u64 << 48) | (3u64 << 39) | (2u64 << 20) | PT | (1u64 << 8);
        let sel_p4 = (0x5CA0u64 << 48) | (4u64 << 39) | (2u64 << 20) | PT | (1u64 << 8) | 1;
        let nodes = lower_fs_nodes(&[
            isetp(0, 2),
            isetp(1, 3),
            isetp(2, 4),
            psetp,
            sel_p3,
            sel_p4,
            EXIT,
        ]);
        // ISETP emits (res_a = LogicalAnd, not_cmp, res_b = LogicalAnd) per insn -> P0, P1, P2 are LogicalAnd #0, #2, #4.
        let ands: Vec<ValueId> = nodes
            .iter()
            .filter_map(|(r, i)| matches!(i, Inst::LogicalAnd(_, _)).then_some(*r))
            .collect();
        let (p0_id, p1_id, p2_id) = (ands[0], ands[2], ands[4]);
        let not_p0 = nodes
            .iter()
            .find_map(|(r, i)| (*i == Inst::LogicalNot(p0_id)).then_some(*r))
            .expect("PSETP must negate pred_a (P0)");
        let not_p2 = nodes
            .iter()
            .find_map(|(r, i)| (*i == Inst::LogicalNot(p2_id)).then_some(*r))
            .expect("PSETP must negate pred_c (P2)");
        assert!(
            !nodes.iter().any(|(_, i)| *i == Inst::LogicalNot(p1_id)),
            "PSETP pred_b (P1) must not be negated when bit 32 == 0"
        );
        let lhs_a = nodes
            .iter()
            .find_map(|(r, i)| (*i == Inst::LogicalOr(not_p0, p1_id)).then_some(*r))
            .expect("PSETP lhs_a = OR(!P0, P1)");
        let not_not_p0 = nodes
            .iter()
            .find_map(|(r, i)| (*i == Inst::LogicalNot(not_p0)).then_some(*r))
            .expect("PSETP must compute !pred_a for dest_b");
        let lhs_b = nodes
            .iter()
            .find_map(|(r, i)| (*i == Inst::LogicalOr(not_not_p0, p1_id)).then_some(*r))
            .expect("PSETP lhs_b = OR(!(!P0), P1)");
        let res_a = nodes
            .iter()
            .find_map(|(r, i)| (*i == Inst::LogicalXor(lhs_a, not_p2)).then_some(*r))
            .expect("PSETP res_a = XOR(lhs_a, !P2)");
        let res_b = nodes
            .iter()
            .find_map(|(r, i)| (*i == Inst::LogicalXor(lhs_b, not_p2)).then_some(*r))
            .expect("PSETP res_b = XOR(lhs_b, !P2)");
        let sels: Vec<ValueId> = nodes
            .iter()
            .filter_map(|(_, i)| match i {
                Inst::Select {
                    cond,
                    ty: IrType::U32,
                    ..
                } => Some(*cond),
                _ => None,
            })
            .collect();
        assert_eq!(sels, vec![res_a, res_b]);

        // PSETP fail-closed on bop_1=3 or bop_2=3.
        assert!(matches!(
            lower_fs(&[psetp | (3u64 << 24), EXIT]),
            Err(ShaderError::UnsupportedFeature { .. })
        ));
        assert!(matches!(
            lower_fs(&[psetp | (3u64 << 45), EXIT]),
            Err(ShaderError::UnsupportedFeature { .. })
        ));
    }

    #[test]
    fn stage2_pset_ssa_and_flags() {
        use crate::ir::{IrType, ValueId};
        let isetp = |dst_a: u64, src_b: u64| {
            (0x5B60u64 << 48)
                | (2u64 << 49)
                | (7u64 << 39)
                | (src_b << 20)
                | PT
                | (1u64 << 8)
                | (dst_a << 3)
                | 7
        };

        // PSET: bf=0 (u32::MAX, AND/OR, pred_a=P0, pred_b=!P1, pred_c=P2).
        let pset_u32 = (0x5088u64 << 48)
            | (1u64 << 45) // bop_2 = OR
            | (2u64 << 39) // P2
            | (1u64 << 32) // neg_b
            | (1u64 << 29) // P1
            | PT;
        let pu = lower_fs_nodes(&[isetp(0, 2), isetp(1, 3), isetp(2, 4), pset_u32, EXIT]);
        let pu_ands: Vec<ValueId> = pu
            .iter()
            .filter_map(|(r, i)| matches!(i, Inst::LogicalAnd(_, _)).then_some(*r))
            .collect();
        let (q0, q1, q2) = (pu_ands[0], pu_ands[2], pu_ands[4]);
        let neg_q1 = pu
            .iter()
            .find_map(|(r, i)| (*i == Inst::LogicalNot(q1)).then_some(*r))
            .expect("PSET must negate pred_b (P1)");
        let pset_lhs = pu
            .iter()
            .find_map(|(r, i)| (*i == Inst::LogicalAnd(q0, neg_q1)).then_some(*r))
            .expect("PSET lhs = AND(P0, !P1)");
        let pset_cond = pu
            .iter()
            .find_map(|(r, i)| (*i == Inst::LogicalOr(pset_lhs, q2)).then_some(*r))
            .expect("PSET cond = OR(lhs, P2)");
        assert!(pu.iter().any(|(_, i)| matches!(
            i,
            Inst::Select {
                cond,
                ty: IrType::U32,
                ..
            } if *cond == pset_cond
        )));
        assert!(
            pu.iter()
                .any(|(_, i)| matches!(i, Inst::ConstU32(u32::MAX)))
        );

        // PSET: bf=1 (0x3F80_0000, XOR/AND, neg_a/neg_c).
        let pset_bf = (0x5088u64 << 48)
            | (1u64 << 44) // bf=1
            | (1u64 << 42) // neg_c
            | (2u64 << 39) // P2
            | (1u64 << 29) // P1
            | (2u64 << 24) // bop_1 = XOR
            | PT
            | (1u64 << 15); // neg_a
        let pf = lower_fs(&[isetp(0, 2), isetp(1, 3), isetp(2, 4), pset_bf, EXIT]).unwrap();
        assert!(pf.iter().any(|i| matches!(i, Inst::LogicalXor(_, _))));
        assert!(pf.iter().any(|i| matches!(i, Inst::ConstU32(0x3F80_0000))));

        for bad in [
            pset_u32 | (1u64 << 47),
            pset_u32 | (3u64 << 24),
            pset_u32 | (3u64 << 45),
        ] {
            assert!(matches!(
                lower_fs(&[bad, EXIT]),
                Err(ShaderError::UnsupportedFeature { .. })
            ));
        }
    }

    #[test]
    fn stage2_lea_lo_variants_and_flags() {
        // LEA_lo: Reg (scale=2), Cbuf (scale=4, neg=1), Imm (scale=3, imm=16), and fail-closed x/cc/pred.
        let lea_reg =
            (0x5BD0u64 << 48) | (7u64 << 48) | (2u64 << 39) | (2u64 << 20) | PT | (1u64 << 8);
        let lr = lower_fs(&[lea_reg, EXIT]).unwrap();
        assert!(!lr.iter().any(|i| matches!(i, Inst::ISub(_, _))));
        assert!(lr.iter().any(|i| matches!(i, Inst::ConstU32(2))));
        assert!(lr.iter().any(|i| matches!(i, Inst::Shl(_, _))));
        assert!(lr.iter().any(|i| matches!(i, Inst::IAdd(_, _))));

        let lea_cbuf = (0x4BD0u64 << 48)
            | (7u64 << 48)
            | (1u64 << 45)
            | (4u64 << 39)
            | (3u64 << 20)
            | PT
            | (1u64 << 8);
        let lc = lower_fs(&[lea_cbuf, EXIT]).unwrap();
        assert!(lc.iter().any(|i| matches!(
            i,
            Inst::LoadCbuf {
                binding: 0,
                byte_offset: 12
            }
        )));
        assert!(lc.iter().any(|i| matches!(i, Inst::ISub(_, _))));
        assert!(lc.iter().any(|i| matches!(i, Inst::ConstU32(4))));

        let lea_imm =
            (0x36D0u64 << 48) | (7u64 << 48) | (3u64 << 39) | (16u64 << 20) | PT | (1u64 << 8);
        let li = lower_fs(&[lea_imm, EXIT]).unwrap();
        assert!(li.iter().any(|i| matches!(i, Inst::ConstU32(16))));
        assert!(li.iter().any(|i| matches!(i, Inst::ConstU32(3))));

        for bad in [
            lea_reg | (1u64 << 46),  // x
            lea_reg | (1u64 << 47),  // cc
            lea_reg & !(7u64 << 48), // pred != 7
        ] {
            assert!(matches!(
                lower_fs(&[bad, EXIT]),
                Err(ShaderError::UnsupportedFeature { .. })
            ));
        }
    }

    #[test]
    fn stage2_lea_hi_variants_scale_zero_guard_and_fail_closed() {
        // LEA.HI reg: 0x5BD8, pred=7 ([50:48]), offset_hi=R3 ([46:39]), scale=[32:28], neg=37, x=38, base=R2 ([27:20]), offset_lo=R1 ([15:8])
        let lea_hi_reg = |scale: u64, neg: bool| {
            (0x5BD8u64 << 48)
                | (7u64 << 48)
                | (3u64 << 39)
                | (u64::from(neg) << 37)
                | (scale << 28)
                | (2u64 << 20)
                | PT
                | (1u64 << 8)
        };
        // scale == 0 must NOT emit ShrU/Shl/BitOr (no UB shift by 32).
        let s0 = lower_fs(&[lea_hi_reg(0, false), EXIT]).unwrap();
        assert!(
            !s0.iter()
                .any(|i| matches!(i, Inst::ShrU(_, _) | Inst::Shl(_, _)))
        );
        assert!(!s0.iter().any(|i| matches!(i, Inst::ISub(_, _))));
        assert!(s0.iter().any(|i| matches!(i, Inst::IAdd(_, _))));

        // scale == 3 with neg == true emits 64-bit borrow negate + ShrU(29) | Shl(3).
        let s3_neg = lower_fs(&[lea_hi_reg(3, true), EXIT]).unwrap();
        assert!(s3_neg.contains(&Inst::ConstU32(29)));
        assert!(s3_neg.contains(&Inst::ConstU32(3)));
        assert!(s3_neg.iter().any(|i| matches!(i, Inst::ShrU(_, _))));
        assert!(s3_neg.iter().any(|i| matches!(i, Inst::Shl(_, _))));
        assert!(s3_neg.iter().any(|i| matches!(i, Inst::BitOr(_, _))));
        assert!(s3_neg.iter().any(|i| matches!(i, Inst::ISub(_, _))));
        assert!(s3_neg.iter().any(|i| matches!(i, Inst::Select { .. })));

        // LEA.HI cbuf: 0x1800, pred=7 ([50:48]), scale=[55:51], neg=56, x=57, cbuf[0][0x10] (imm=4)
        let lea_hi_cbuf = (0x1800u64 << 48)
            | (1u64 << 56)
            | (4u64 << 51)
            | (7u64 << 48)
            | (3u64 << 39)
            | (4u64 << 20)
            | PT
            | (1u64 << 8);
        let lc = lower_fs(&[lea_hi_cbuf, EXIT]).unwrap();
        assert!(lc.iter().any(|i| matches!(
            i,
            Inst::LoadCbuf {
                binding: 0,
                byte_offset: 16
            }
        )));
        assert!(lc.contains(&Inst::ConstU32(28)));
        assert!(lc.contains(&Inst::ConstU32(4)));
        assert!(lc.iter().any(|i| matches!(i, Inst::ISub(_, _))));
        let lc_pos = lower_fs(&[lea_hi_cbuf & !(1u64 << 56), EXIT]).unwrap();
        assert!(!lc_pos.iter().any(|i| matches!(i, Inst::ISub(_, _))));

        for bad in [
            lea_hi_reg(1, false) | (1u64 << 38),  // reg X
            lea_hi_reg(1, false) | (1u64 << 47),  // reg CC
            lea_hi_reg(1, false) & !(7u64 << 48), // reg pred != 7
            lea_hi_cbuf | (1u64 << 57),           // cbuf X
        ] {
            assert!(matches!(
                lower_fs(&[bad, EXIT]),
                Err(ShaderError::UnsupportedFeature { .. })
            ));
        }
    }
}
