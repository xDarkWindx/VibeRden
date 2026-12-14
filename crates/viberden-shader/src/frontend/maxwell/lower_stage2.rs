//! Maxwell `SM_53` Stage 2 SASS lowering: math/bitfield/conversions, `S2R`, and 2D textures.
//!
//! Bitfields verified against `Vibeden/src/shader_recompiler/frontend/maxwell/translate/impl/`.

use crate::contract::{ShaderError, ShaderStage};
use crate::frontend::maxwell::decode::MaxwellOpcode;
use crate::frontend::maxwell::lower::{LowerCtx, PRED_PT, reg_field};
use crate::ir::{CmpOp, Inst, IrType, SysVal, ValueId};

const TEXS_RG_LUT: [u8; 8] = [0x1, 0x2, 0x4, 0x8, 0x3, 0x9, 0xA, 0xC];
const TEXS_RGBA_LUT: [u8; 5] = [0x7, 0xB, 0xD, 0xE, 0xF];

impl LowerCtx<'_> {
    pub(super) fn lower_mufu(
        &mut self,
        raw: u64,
        guard: Option<ValueId>,
        offset: u32,
    ) -> Result<(), ShaderError> {
        let dest = reg_field(raw, 0);
        let src = self.read_f32(reg_field(raw, 8));
        let abs = ((raw >> 46) & 1) != 0;
        let neg = ((raw >> 48) & 1) != 0;
        let sat = ((raw >> 50) & 1) != 0;
        let op_a = self.apply_fp_mods(src, abs, neg);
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
        let mut op_a = self.apply_fp_mods(src_a, ((raw >> 46) & 1) != 0, ((raw >> 48) & 1) != 0);
        let mut op_b = self.apply_fp_mods(src_b, ((raw >> 49) & 1) != 0, ((raw >> 45) & 1) != 0);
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

    pub(super) fn lower_shl(
        &mut self,
        raw: u64,
        raw_shift: ValueId,
        guard: Option<ValueId>,
        offset: u32,
    ) -> Result<(), ShaderError> {
        if ((raw >> 43) & 1) != 0 || ((raw >> 47) & 1) != 0 {
            return Err(ShaderError::UnsupportedFeature {
                offset,
                detail: "SHL X/CC not supported",
            });
        }
        let dest = reg_field(raw, 0);
        let base = self.read_u32(reg_field(raw, 8));
        let mask31 = self.const_u32(31);
        let safe_shift = self.emit(Some(IrType::U32), Inst::BitAnd(raw_shift, mask31));
        let shifted = self.emit(Some(IrType::U32), Inst::Shl(base, safe_shift));
        let res = if ((raw >> 39) & 1) != 0 {
            shifted
        } else {
            let c32 = self.const_u32(32);
            let zero = self.const_u32(0);
            let is_safe = self.emit(
                Some(IrType::U1),
                Inst::CmpU32 {
                    op: CmpOp::Lt,
                    signed: false,
                    lhs: raw_shift,
                    rhs: c32,
                },
            );
            self.emit(
                Some(IrType::U32),
                Inst::Select {
                    cond: is_safe,
                    if_true: shifted,
                    if_false: zero,
                    ty: IrType::U32,
                },
            )
        };
        self.write_u32(dest, res, guard);
        Ok(())
    }

    pub(super) fn lower_shr(
        &mut self,
        raw: u64,
        raw_shift: ValueId,
        guard: Option<ValueId>,
        offset: u32,
    ) -> Result<(), ShaderError> {
        if ((raw >> 40) & 1) != 0 || ((raw >> 43) & 1) != 0 || ((raw >> 47) & 1) != 0 {
            return Err(ShaderError::UnsupportedFeature {
                offset,
                detail: "SHR BREV/XMODE/CC not supported",
            });
        }
        let dest = reg_field(raw, 0);
        let base = self.read_u32(reg_field(raw, 8));
        let is_wrapped = ((raw >> 39) & 1) != 0;
        let is_signed = ((raw >> 48) & 1) != 0;
        let mask31 = self.const_u32(31);
        let safe_shift = self.emit(Some(IrType::U32), Inst::BitAnd(raw_shift, mask31));
        let shifted = if is_signed {
            self.emit(Some(IrType::U32), Inst::ShrS(base, safe_shift))
        } else {
            self.emit(Some(IrType::U32), Inst::ShrU(base, safe_shift))
        };
        let res = if is_wrapped {
            shifted
        } else {
            let c32 = self.const_u32(32);
            let is_safe = self.emit(
                Some(IrType::U1),
                Inst::CmpU32 {
                    op: CmpOp::Lt,
                    signed: false,
                    lhs: raw_shift,
                    rhs: c32,
                },
            );
            let clamped = if is_signed {
                self.emit(Some(IrType::U32), Inst::ShrS(base, mask31))
            } else {
                self.const_u32(0)
            };
            self.emit(
                Some(IrType::U32),
                Inst::Select {
                    cond: is_safe,
                    if_true: shifted,
                    if_false: clamped,
                    ty: IrType::U32,
                },
            )
        };
        self.write_u32(dest, res, guard);
        Ok(())
    }

    fn read_shf_imm6(&mut self, raw: u64, offset: u32) -> Result<ValueId, ShaderError> {
        // SHF immediate shift lives in bits [25:20]; bits [38:37] encode max_shift.
        if ((raw >> 26) & 0x7FF) != 0 || ((raw >> 56) & 1) != 0 {
            return Err(ShaderError::UnsupportedFeature {
                offset,
                detail: "SHF_imm non-zero upper immediate bits",
            });
        }
        let imm6 = u32::try_from((raw >> 20) & 0x3F).unwrap_or(0);
        Ok(self.const_u32(imm6))
    }

    pub(super) fn lower_shf(
        &mut self,
        raw: u64,
        raw_shift: ValueId,
        right_shift: bool,
        guard: Option<ValueId>,
        offset: u32,
    ) -> Result<(), ShaderError> {
        let max_shift_mode = (raw >> 37) & 3;
        if ((raw >> 47) & 1) != 0 || ((raw >> 48) & 3) != 0 || max_shift_mode == 1 {
            return Err(ShaderError::UnsupportedFeature {
                offset,
                detail: "SHF CC, X mode, or undefined max_shift not supported",
            });
        }
        let dest = reg_field(raw, 0);
        let low = self.read_u32(reg_field(raw, 8));
        let high = self.read_u32(reg_field(raw, 39));
        let is_signed = max_shift_mode == 3;
        let max_s = if max_shift_mode == 0 { 32u32 } else { 63u32 };
        let wrap = ((raw >> 50) & 1) != 0;
        let s = if wrap {
            let wrap_mask = self.const_u32(if max_shift_mode == 0 { 31 } else { 63 });
            self.emit(Some(IrType::U32), Inst::BitAnd(raw_shift, wrap_mask))
        } else {
            let c_max = self.const_u32(max_s);
            self.emit(Some(IrType::U32), Inst::UMin(raw_shift, c_max))
        };

        let zero = self.const_u32(0);
        let c31 = self.const_u32(31);
        let c32 = self.const_u32(32);
        let s_lo = self.emit(Some(IrType::U32), Inst::BitAnd(s, c31));
        let inv_raw = self.emit(Some(IrType::U32), Inst::ISub(c32, s_lo));
        let inv_s = self.emit(Some(IrType::U32), Inst::BitAnd(inv_raw, c31));
        let s_lo_zero = self.emit(
            Some(IrType::U1),
            Inst::CmpU32 {
                op: CmpOp::Eq,
                signed: false,
                lhs: s_lo,
                rhs: zero,
            },
        );
        let lt32 = self.emit(
            Some(IrType::U1),
            Inst::CmpU32 {
                op: CmpOp::Lt,
                signed: false,
                lhs: s,
                rhs: c32,
            },
        );

        let res = if right_shift {
            let low_part = self.emit(Some(IrType::U32), Inst::ShrU(low, s_lo));
            let hi_shl = self.emit(Some(IrType::U32), Inst::Shl(high, inv_s));
            let hi_part = self.emit(
                Some(IrType::U32),
                Inst::Select {
                    cond: s_lo_zero,
                    if_true: zero,
                    if_false: hi_shl,
                    ty: IrType::U32,
                },
            );
            let combined = self.emit(Some(IrType::U32), Inst::BitOr(low_part, hi_part));
            let hi_only = if is_signed {
                self.emit(Some(IrType::U32), Inst::ShrS(high, s_lo))
            } else {
                self.emit(Some(IrType::U32), Inst::ShrU(high, s_lo))
            };
            self.emit(
                Some(IrType::U32),
                Inst::Select {
                    cond: lt32,
                    if_true: combined,
                    if_false: hi_only,
                    ty: IrType::U32,
                },
            )
        } else {
            let hi_part = self.emit(Some(IrType::U32), Inst::Shl(high, s_lo));
            let lo_shr = self.emit(Some(IrType::U32), Inst::ShrU(low, inv_s));
            let lo_part = self.emit(
                Some(IrType::U32),
                Inst::Select {
                    cond: s_lo_zero,
                    if_true: zero,
                    if_false: lo_shr,
                    ty: IrType::U32,
                },
            );
            let combined = self.emit(Some(IrType::U32), Inst::BitOr(hi_part, lo_part));
            let lo_only = self.emit(Some(IrType::U32), Inst::Shl(low, s_lo));
            self.emit(
                Some(IrType::U32),
                Inst::Select {
                    cond: lt32,
                    if_true: combined,
                    if_false: lo_only,
                    ty: IrType::U32,
                },
            )
        };
        self.write_u32(dest, res, guard);
        Ok(())
    }

    pub(super) fn lower_bfe(
        &mut self,
        raw: u64,
        pack: ValueId,
        guard: Option<ValueId>,
        offset: u32,
    ) -> Result<(), ShaderError> {
        if ((raw >> 47) & 1) != 0 {
            return Err(ShaderError::UnsupportedFeature {
                offset,
                detail: "BFE CC not supported",
            });
        }
        let dest = reg_field(raw, 0);
        let mut base = self.read_u32(reg_field(raw, 8));
        if ((raw >> 40) & 1) != 0 {
            // Maxwell BFE.BREV reverses the 32-bit source word before extracting the bitfield.
            base = self.emit(Some(IrType::U32), Inst::BitReverse(base));
        }
        let is_signed = ((raw >> 48) & 1) != 0;
        let c0 = self.const_u32(0);
        let c8 = self.const_u32(8);
        let c31 = self.const_u32(31);
        let c32 = self.const_u32(32);
        let c255 = self.const_u32(0xFF);
        let bit_off = self.emit(Some(IrType::U32), Inst::BitAnd(pack, c255));
        let shifted = self.emit(Some(IrType::U32), Inst::ShrU(pack, c8));
        let count = self.emit(Some(IrType::U32), Inst::BitAnd(shifted, c255));
        let zero_count = self.emit(
            Some(IrType::U1),
            Inst::CmpU32 {
                op: CmpOp::Eq,
                signed: false,
                lhs: count,
                rhs: c0,
            },
        );
        let offset_ge_32 = self.emit(
            Some(IrType::U1),
            Inst::CmpU32 {
                op: CmpOp::Ge,
                signed: false,
                lhs: bit_off,
                rhs: c32,
            },
        );
        // Clamp operands so safe_offset <= 31 and safe_offset + safe_count <= 32 (SPIR-V UB-free).
        let safe_offset = self.emit(Some(IrType::U32), Inst::UMin(bit_off, c31));
        let rem = self.emit(Some(IrType::U32), Inst::ISub(c32, safe_offset));
        let safe_count = self.emit(Some(IrType::U32), Inst::UMin(count, rem));
        let extracted = self.emit(
            Some(IrType::U32),
            Inst::BitFieldExtract {
                base,
                offset: safe_offset,
                count: safe_count,
                signed: is_signed,
            },
        );
        let after_oob = if is_signed {
            let is_neg = self.emit(
                Some(IrType::U1),
                Inst::CmpU32 {
                    op: CmpOp::Lt,
                    signed: true,
                    lhs: base,
                    rhs: c0,
                },
            );
            let all_ones = self.const_u32(0xFFFF_FFFF);
            let replicated = self.emit(
                Some(IrType::U32),
                Inst::Select {
                    cond: is_neg,
                    if_true: all_ones,
                    if_false: c0,
                    ty: IrType::U32,
                },
            );
            self.emit(
                Some(IrType::U32),
                Inst::Select {
                    cond: offset_ge_32,
                    if_true: replicated,
                    if_false: extracted,
                    ty: IrType::U32,
                },
            )
        } else {
            self.emit(
                Some(IrType::U32),
                Inst::Select {
                    cond: offset_ge_32,
                    if_true: c0,
                    if_false: extracted,
                    ty: IrType::U32,
                },
            )
        };
        let res = self.emit(
            Some(IrType::U32),
            Inst::Select {
                cond: zero_count,
                if_true: c0,
                if_false: after_oob,
                ty: IrType::U32,
            },
        );
        self.write_u32(dest, res, guard);
        Ok(())
    }

    pub(super) fn lower_bfi(
        &mut self,
        raw: u64,
        pack: ValueId,
        base: ValueId,
        guard: Option<ValueId>,
        offset: u32,
    ) -> Result<(), ShaderError> {
        if ((raw >> 47) & 1) != 0 {
            return Err(ShaderError::UnsupportedFeature {
                offset,
                detail: "BFI CC not supported",
            });
        }
        let dest = reg_field(raw, 0);
        let insert = self.read_u32(reg_field(raw, 8));
        let c8 = self.const_u32(8);
        let c31 = self.const_u32(31);
        let c32 = self.const_u32(32);
        let c255 = self.const_u32(0xFF);
        let bit_off = self.emit(Some(IrType::U32), Inst::BitAnd(pack, c255));
        let shifted = self.emit(Some(IrType::U32), Inst::ShrU(pack, c8));
        let count = self.emit(Some(IrType::U32), Inst::BitAnd(shifted, c255));
        let offset_ge_32 = self.emit(
            Some(IrType::U1),
            Inst::CmpU32 {
                op: CmpOp::Ge,
                signed: false,
                lhs: bit_off,
                rhs: c32,
            },
        );
        // Clamp offset to <= 31 first so rem = 32 - safe_offset is always in 1..=32 (never wraps).
        let safe_offset = self.emit(Some(IrType::U32), Inst::UMin(bit_off, c31));
        let rem = self.emit(Some(IrType::U32), Inst::ISub(c32, safe_offset));
        let safe_count = self.emit(Some(IrType::U32), Inst::UMin(count, rem));
        let inserted = self.emit(
            Some(IrType::U32),
            Inst::BitFieldInsert {
                base,
                insert,
                offset: safe_offset,
                count: safe_count,
            },
        );
        let res = self.emit(
            Some(IrType::U32),
            Inst::Select {
                cond: offset_ge_32,
                if_true: base,
                if_false: inserted,
                ty: IrType::U32,
            },
        );
        self.write_u32(dest, res, guard);
        Ok(())
    }

    fn convert_i32_to_f32_directed(
        &mut self,
        src: ValueId,
        is_signed: bool,
        fp_rounding: u64,
    ) -> ValueId {
        let zero = self.const_u32(0);
        let c1 = self.const_u32(1);
        let c23 = self.const_u32(23);
        let c127 = self.const_u32(127);
        let mant_mask = self.const_u32(0x007F_FFFF);
        let (is_neg, mag) = if is_signed {
            let neg = self.emit(
                Some(IrType::U1),
                Inst::CmpU32 {
                    op: CmpOp::Lt,
                    signed: true,
                    lhs: src,
                    rhs: zero,
                },
            );
            let neg_src = self.emit(Some(IrType::U32), Inst::ISub(zero, src));
            let abs_val = self.emit(
                Some(IrType::U32),
                Inst::Select {
                    cond: neg,
                    if_true: neg_src,
                    if_false: src,
                    ty: IrType::U32,
                },
            );
            (Some(neg), abs_val)
        } else {
            (None, src)
        };
        let nonzero = self.emit(
            Some(IrType::U1),
            Inst::CmpU32 {
                op: CmpOp::Ne,
                signed: false,
                lhs: mag,
                rhs: zero,
            },
        );
        let raw_msb = self.emit(Some(IrType::U32), Inst::FindUMsb(mag));
        let msb = self.emit(
            Some(IrType::U32),
            Inst::Select {
                cond: nonzero,
                if_true: raw_msb,
                if_false: zero,
                ty: IrType::U32,
            },
        );
        let clamped_msb = self.emit(Some(IrType::U32), Inst::UMax(msb, c23));
        let shift = self.emit(Some(IrType::U32), Inst::ISub(clamped_msb, c23));
        let retained = self.emit(Some(IrType::U32), Inst::ShrU(mag, shift));
        let exp = self.emit(Some(IrType::U32), Inst::IAdd(msb, c127));
        let exp_shifted = self.emit(Some(IrType::U32), Inst::Shl(exp, c23));
        let mant = self.emit(Some(IrType::U32), Inst::BitAnd(retained, mant_mask));
        let mut bits = self.emit(Some(IrType::U32), Inst::BitOr(exp_shifted, mant));

        // Directed rounding increment: RM rounds away when negative; RP rounds away when positive; RZ never increments.
        let round_away = match (fp_rounding, is_neg) {
            (1, Some(neg)) => Some(neg),
            (2, Some(neg)) => Some(self.emit(Some(IrType::U1), Inst::LogicalNot(neg))),
            (2, None) => Some(self.const_bool(true)),
            _ => None,
        };
        if let Some(away) = round_away {
            let reconstructed = self.emit(Some(IrType::U32), Inst::Shl(retained, shift));
            let inexact = self.emit(
                Some(IrType::U1),
                Inst::CmpU32 {
                    op: CmpOp::Ne,
                    signed: false,
                    lhs: mag,
                    rhs: reconstructed,
                },
            );
            let do_inc = self.emit(Some(IrType::U1), Inst::LogicalAnd(inexact, away));
            let inc = self.emit(
                Some(IrType::U32),
                Inst::Select {
                    cond: do_inc,
                    if_true: c1,
                    if_false: zero,
                    ty: IrType::U32,
                },
            );
            bits = self.emit(Some(IrType::U32), Inst::IAdd(bits, inc));
        }
        if let Some(neg) = is_neg {
            let sign_bit = self.const_u32(0x8000_0000);
            let neg_bits = self.emit(Some(IrType::U32), Inst::BitOr(bits, sign_bit));
            bits = self.emit(
                Some(IrType::U32),
                Inst::Select {
                    cond: neg,
                    if_true: neg_bits,
                    if_false: bits,
                    ty: IrType::U32,
                },
            );
        }
        let rounded_f = self.emit(Some(IrType::F32), Inst::BitcastU32ToF32(bits));
        let exact_f = if is_signed {
            self.emit(Some(IrType::F32), Inst::ConvertSToF(src))
        } else {
            self.emit(Some(IrType::F32), Inst::ConvertUToF(src))
        };
        let needs_round = self.emit(
            Some(IrType::U1),
            Inst::CmpU32 {
                op: CmpOp::Gt,
                signed: false,
                lhs: msb,
                rhs: c23,
            },
        );
        self.emit(
            Some(IrType::F32),
            Inst::Select {
                cond: needs_round,
                if_true: rounded_f,
                if_false: exact_f,
                ty: IrType::F32,
            },
        )
    }

    pub(super) fn lower_i2f(
        &mut self,
        raw: u64,
        mut src: ValueId,
        guard: Option<ValueId>,
        offset: u32,
    ) -> Result<(), ShaderError> {
        let float_fmt = (raw >> 8) & 3;
        let int_fmt = (raw >> 10) & 3;
        let fp_rounding = (raw >> 39) & 3;
        let selector = (raw >> 41) & 3;
        if ((raw >> 47) & 1) != 0 || float_fmt != 2 || int_fmt == 3 {
            return Err(ShaderError::UnsupportedFeature {
                offset,
                detail: "I2F CC, non-F32 dest, or 64-bit int source not supported",
            });
        }
        if (int_fmt == 1 && (selector == 1 || selector == 3)) || (int_fmt == 2 && selector != 0) {
            return Err(ShaderError::UnsupportedFeature {
                offset,
                detail: "I2F selector incompatible with source integer width",
            });
        }
        let dest = reg_field(raw, 0);
        let is_signed = ((raw >> 13) & 1) != 0;
        let abs = ((raw >> 49) & 1) != 0;
        let neg = ((raw >> 45) & 1) != 0;
        if int_fmt != 2 {
            let bit_off = self.const_u32(u32::try_from(selector).unwrap_or(0).saturating_mul(8));
            let bit_cnt = self.const_u32(if int_fmt == 0 { 8 } else { 16 });
            src = self.emit(
                Some(IrType::U32),
                Inst::BitFieldExtract {
                    base: src,
                    offset: bit_off,
                    count: bit_cnt,
                    signed: is_signed,
                },
            );
            if abs && is_signed {
                let least = self.const_u32(if int_fmt == 0 {
                    0xFFFF_FF80
                } else {
                    0xFFFF_8000
                });
                let is_least = self.emit(
                    Some(IrType::U1),
                    Inst::CmpU32 {
                        op: CmpOp::Eq,
                        signed: false,
                        lhs: src,
                        rhs: least,
                    },
                );
                let abs_v = self.emit(Some(IrType::U32), Inst::SAbs(src));
                src = self.emit(
                    Some(IrType::U32),
                    Inst::Select {
                        cond: is_least,
                        if_true: src,
                        if_false: abs_v,
                        ty: IrType::U32,
                    },
                );
            }
        } else if abs && is_signed {
            src = self.emit(Some(IrType::U32), Inst::SAbs(src));
        }
        let mut val = if int_fmt == 2 && fp_rounding != 0 {
            // Maxwell applies integer negation before rounding, so RM(-x) == -RP(x) and RP(-x) == -RM(x).
            let effective_rounding = if neg {
                match fp_rounding {
                    1 => 2,
                    2 => 1,
                    other => other,
                }
            } else {
                fp_rounding
            };
            self.convert_i32_to_f32_directed(src, is_signed, effective_rounding)
        } else if is_signed {
            self.emit(Some(IrType::F32), Inst::ConvertSToF(src))
        } else {
            self.emit(Some(IrType::F32), Inst::ConvertUToF(src))
        };
        if neg {
            let negated = self.emit(Some(IrType::F32), Inst::FNeg(val));
            val = if !abs && is_signed {
                let least_bits = match int_fmt {
                    0 => 0xFFFF_FF80,
                    1 => 0xFFFF_8000,
                    _ => 0x8000_0000,
                };
                let least = self.const_u32(least_bits);
                let is_least = self.emit(
                    Some(IrType::U1),
                    Inst::CmpU32 {
                        op: CmpOp::Eq,
                        signed: false,
                        lhs: src,
                        rhs: least,
                    },
                );
                self.emit(
                    Some(IrType::F32),
                    Inst::Select {
                        cond: is_least,
                        if_true: val,
                        if_false: negated,
                        ty: IrType::F32,
                    },
                )
            } else {
                negated
            };
        }
        self.write_f32(dest, val, guard);
        Ok(())
    }

    fn is_nan_f32(&mut self, val: ValueId) -> ValueId {
        let raw_bits = self.emit(Some(IrType::U32), Inst::BitcastF32ToU32(val));
        let abs_mask = self.const_u32(0x7FFF_FFFF);
        let abs_bits = self.emit(Some(IrType::U32), Inst::BitAnd(raw_bits, abs_mask));
        let exp_mask = self.const_u32(0x7F80_0000);
        self.emit(
            Some(IrType::U1),
            Inst::CmpU32 {
                op: CmpOp::Gt,
                signed: false,
                lhs: abs_bits,
                rhs: exp_mask,
            },
        )
    }

    pub(super) fn lower_f2i(
        &mut self,
        raw: u64,
        src: ValueId,
        guard: Option<ValueId>,
        offset: u32,
    ) -> Result<(), ShaderError> {
        let dst_fmt = (raw >> 8) & 3;
        let src_fmt = (raw >> 10) & 3;
        if ((raw >> 47) & 1) != 0 || dst_fmt != 2 || src_fmt != 2 {
            return Err(ShaderError::UnsupportedFeature {
                offset,
                detail: "F2I CC or non-32-bit width not supported",
            });
        }
        let dest = reg_field(raw, 0);
        let is_signed = ((raw >> 12) & 1) != 0;
        let ftz = ((raw >> 44) & 1) != 0;
        // Maxwell SM_53 conversion ops (F2I/I2F/F2F/I2I) encode neg at bit 45 and abs at bit 49
        // (verified against uam/nv50_ir_emit_gm107 and live amberlith 0x5cb0218000001a00).
        let neg = ((raw >> 45) & 1) != 0;
        let abs = ((raw >> 49) & 1) != 0;
        // Detect NaN via integer bit inspection BEFORE FP modifiers, rounding, clamping, or
        // upper-bound compares so drivers compiling SPIR-V under nnan fast-math (e.g. AMD LLPC
        // without SignedZeroInfNanPreserve) cannot fold the check away or poison downstream ops.
        let zero_f = self.const_f32(0.0f32);
        let is_nan = self.is_nan_f32(src);
        let non_nan = self.emit(
            Some(IrType::F32),
            Inst::Select {
                cond: is_nan,
                if_true: zero_f,
                if_false: src,
                ty: IrType::F32,
            },
        );
        let op_a = self.apply_fp_mods(non_nan, abs, neg);
        let op_a = if ftz {
            self.flush_subnormal_f32(op_a)
        } else {
            op_a
        };
        let safe = match (raw >> 39) & 3 {
            0 => self.emit(Some(IrType::F32), Inst::FRoundEven(op_a)),
            1 => self.emit(Some(IrType::F32), Inst::FFloor(op_a)),
            2 => self.emit(Some(IrType::F32), Inst::FCeil(op_a)),
            _ => self.emit(Some(IrType::F32), Inst::FTrunc(op_a)),
        };
        // Clamp out-of-range floats BEFORE OpConvertFToS/U (SPIR-V UB otherwise),
        // then saturate values >= 2^31 (signed) or >= 2^32 (unsigned) to MAX_INT/MAX_UINT.
        let res = if is_signed {
            // -2^31 and 0x1.fffffep30f (2^31 - 128, largest f32 strictly < 2^31).
            let min_val = self.const_f32(f32::from_bits(0xCF00_0000));
            let max_safe = self.const_f32(f32::from_bits(0x4EFF_FFFF));
            let clamped_lo = self.emit(Some(IrType::F32), Inst::FMax(safe, min_val));
            let clamped = self.emit(Some(IrType::F32), Inst::FMin(clamped_lo, max_safe));
            let conv = self.emit(Some(IrType::U32), Inst::ConvertFToS(clamped));
            let hi_bound = self.const_f32(f32::from_bits(0x4F00_0000)); // 2^31
            let ge_hi = self.emit(
                Some(IrType::U1),
                Inst::CmpF32 {
                    op: CmpOp::Ge,
                    ordered: true,
                    lhs: safe,
                    rhs: hi_bound,
                },
            );
            let sat_max = self.const_u32(0x7FFF_FFFF);
            self.emit(
                Some(IrType::U32),
                Inst::Select {
                    cond: ge_hi,
                    if_true: sat_max,
                    if_false: conv,
                    ty: IrType::U32,
                },
            )
        } else {
            // 0.0 and 0x1.fffffep31f (2^32 - 256, largest f32 strictly < 2^32).
            let max_safe = self.const_f32(f32::from_bits(0x4F7F_FFFF));
            let clamped_lo = self.emit(Some(IrType::F32), Inst::FMax(safe, zero_f));
            let clamped = self.emit(Some(IrType::F32), Inst::FMin(clamped_lo, max_safe));
            let conv = self.emit(Some(IrType::U32), Inst::ConvertFToU(clamped));
            let hi_bound = self.const_f32(f32::from_bits(0x4F80_0000)); // 2^32
            let ge_hi = self.emit(
                Some(IrType::U1),
                Inst::CmpF32 {
                    op: CmpOp::Ge,
                    ordered: true,
                    lhs: safe,
                    rhs: hi_bound,
                },
            );
            let sat_max = self.const_u32(0xFFFF_FFFF);
            self.emit(
                Some(IrType::U32),
                Inst::Select {
                    cond: ge_hi,
                    if_true: sat_max,
                    if_false: conv,
                    ty: IrType::U32,
                },
            )
        };
        self.write_u32(dest, res, guard);
        Ok(())
    }

    pub(super) fn lower_f2f(
        &mut self,
        opcode: MaxwellOpcode,
        raw: u64,
        guard: Option<ValueId>,
        offset: u32,
    ) -> Result<(), ShaderError> {
        let dst_size = (raw >> 8) & 3;
        let src_size = (raw >> 10) & 3;
        if ((raw >> 47) & 1) != 0 || !matches!(dst_size, 1 | 2) || !matches!(src_size, 1 | 2) {
            return Err(ShaderError::UnsupportedFeature {
                offset,
                detail: "F2F CC or F64/invalid width not supported",
            });
        }
        let src = if src_size == 1 {
            let (packed, high) = match opcode {
                MaxwellOpcode::F2fReg => {
                    (self.read_u32(reg_field(raw, 20)), ((raw >> 41) & 1) != 0)
                }
                MaxwellOpcode::F2fCbuf => {
                    (self.read_cbuf_u32(raw, offset)?, ((raw >> 41) & 1) != 0)
                }
                _ => {
                    if ((raw >> 56) & 1) != 0 {
                        return Err(ShaderError::UnsupportedFeature {
                            offset,
                            detail: "F2F F16 immediate sign bit not supported",
                        });
                    }
                    let imm16 = u32::try_from((raw >> 20) & 0xFFFF).unwrap_or(0);
                    (self.const_u32(imm16), false)
                }
            };
            self.emit(Some(IrType::F32), Inst::UnpackHalf2x16 { packed, high })
        } else {
            match opcode {
                MaxwellOpcode::F2fReg => self.read_f32(reg_field(raw, 20)),
                MaxwellOpcode::F2fCbuf => self.read_cbuf_f32(raw, offset)?,
                _ => self.read_imm20_f32(raw),
            }
        };
        let dest = reg_field(raw, 0);
        let ftz = ((raw >> 44) & 1) != 0;
        let abs = ((raw >> 49) & 1) != 0;
        let neg = ((raw >> 45) & 1) != 0;
        let sat = ((raw >> 50) & 1) != 0;
        let mut input = self.apply_fp_mods(src, abs, neg);
        if ftz {
            input = self.flush_subnormal_f32(input);
        }
        let mut res = if src_size == dst_size {
            let rounding_op = ((raw >> 39) & 0x0F) & 0x0B;
            match rounding_op {
                0 | 3 => input,
                8 => self.emit(Some(IrType::F32), Inst::FRoundEven(input)),
                9 => self.emit(Some(IrType::F32), Inst::FFloor(input)),
                10 => self.emit(Some(IrType::F32), Inst::FCeil(input)),
                11 => self.emit(Some(IrType::F32), Inst::FTrunc(input)),
                _ => {
                    return Err(ShaderError::UnsupportedFeature {
                        offset,
                        detail: "unsupported F2F rounding mode",
                    });
                }
            }
        } else {
            if ((raw >> 42) & 1) != 0 {
                return Err(ShaderError::UnsupportedFeature {
                    offset,
                    detail: "F2F cross-width integer rounding (bit 42) not supported",
                });
            }
            if dst_size == 1 && ((raw >> 39) & 3) != 0 {
                return Err(ShaderError::UnsupportedFeature {
                    offset,
                    detail: "F2F F32->F16 directed rounding not supported",
                });
            }
            input
        };
        if sat {
            res = self.apply_fp_sat(res);
        }
        if dst_size == 1 {
            let zero = self.const_f32(0.0f32);
            let packed = self.emit(Some(IrType::U32), Inst::PackHalf2x16(res, zero));
            self.write_u32(dest, packed, guard);
        } else {
            self.write_f32(dest, res, guard);
        }
        Ok(())
    }

    pub(super) fn lower_i2i(
        &mut self,
        raw: u64,
        mut val: ValueId,
        guard: Option<ValueId>,
        offset: u32,
    ) -> Result<(), ShaderError> {
        let dst_fmt = (raw >> 8) & 3;
        let src_fmt = (raw >> 10) & 3;
        let selector = (raw >> 41) & 7;
        if ((raw >> 47) & 1) != 0 || dst_fmt == 3 || src_fmt == 3 || selector > 3 {
            return Err(ShaderError::UnsupportedFeature {
                offset,
                detail: "I2I CC, 64-bit width, or out-of-range selector not supported",
            });
        }
        if (src_fmt == 1 && (selector == 1 || selector == 3)) || (src_fmt == 2 && selector != 0) {
            return Err(ShaderError::UnsupportedFeature {
                offset,
                detail: "I2I selector incompatible with source integer width",
            });
        }
        let dest = reg_field(raw, 0);
        let dst_signed = ((raw >> 12) & 1) != 0;
        let src_signed = ((raw >> 13) & 1) != 0;
        let sat = ((raw >> 50) & 1) != 0;
        if src_fmt != 2 {
            let bit_off = self.const_u32(u32::try_from(selector).unwrap_or(0).saturating_mul(8));
            let bit_cnt = self.const_u32(if src_fmt == 0 { 8 } else { 16 });
            val = self.emit(
                Some(IrType::U32),
                Inst::BitFieldExtract {
                    base: val,
                    offset: bit_off,
                    count: bit_cnt,
                    signed: src_signed,
                },
            );
        }
        if ((raw >> 49) & 1) != 0 {
            val = self.emit(Some(IrType::U32), Inst::SAbs(val));
        }
        if ((raw >> 45) & 1) != 0 {
            let zero = self.const_u32(0);
            val = self.emit(Some(IrType::U32), Inst::ISub(zero, val));
        }
        if sat {
            let zero = self.const_u32(0);
            let (min_bits, max_bits) = match dst_fmt {
                0 => (
                    if dst_signed && src_signed {
                        0xFFFF_FF80u32
                    } else {
                        0
                    },
                    if dst_signed { 0x7Fu32 } else { 0xFFu32 },
                ),
                1 => (
                    if dst_signed && src_signed {
                        0xFFFF_8000u32
                    } else {
                        0
                    },
                    if dst_signed { 0x7FFFu32 } else { 0xFFFFu32 },
                ),
                _ => (
                    if dst_signed && src_signed {
                        0x8000_0000u32
                    } else {
                        0
                    },
                    if dst_signed { 0x7FFF_FFFFu32 } else { u32::MAX },
                ),
            };
            let min_v = self.const_u32(min_bits);
            let max_v = self.const_u32(max_bits);
            if !dst_signed && src_signed {
                val = self.emit(Some(IrType::U32), Inst::SMax(zero, val));
            }
            val = if dst_signed && src_signed {
                let lo = self.emit(Some(IrType::U32), Inst::SMax(val, min_v));
                self.emit(Some(IrType::U32), Inst::SMin(lo, max_v))
            } else {
                let lo = self.emit(Some(IrType::U32), Inst::UMax(val, min_v));
                self.emit(Some(IrType::U32), Inst::UMin(lo, max_v))
            };
        } else if dst_fmt != 2 {
            let zero = self.const_u32(0);
            let cnt = self.const_u32(if dst_fmt == 0 { 8 } else { 16 });
            val = self.emit(
                Some(IrType::U32),
                Inst::BitFieldExtract {
                    base: val,
                    offset: zero,
                    count: cnt,
                    signed: false,
                },
            );
        }
        self.write_u32(dest, val, guard);
        Ok(())
    }

    fn extract_half(&mut self, src: ValueId, hi: bool, signed: bool) -> ValueId {
        let off = self.const_u32(if hi { 16 } else { 0 });
        let cnt = self.const_u32(16);
        self.emit(
            Some(IrType::U32),
            Inst::BitFieldExtract {
                base: src,
                offset: off,
                count: cnt,
                signed,
            },
        )
    }

    pub(super) fn lower_xmad(
        &mut self,
        opcode: MaxwellOpcode,
        raw: u64,
        guard: Option<ValueId>,
        offset: u32,
    ) -> Result<(), ShaderError> {
        let (src_b, src_c, select_mode, half_b, psl, mrg, x) = match opcode {
            MaxwellOpcode::XmadReg => (
                self.read_u32(reg_field(raw, 20)),
                self.read_u32(reg_field(raw, 39)),
                (raw >> 50) & 7,
                ((raw >> 35) & 1) != 0,
                ((raw >> 36) & 1) != 0,
                ((raw >> 37) & 1) != 0,
                ((raw >> 38) & 1) != 0,
            ),
            MaxwellOpcode::XmadRc => (
                self.read_u32(reg_field(raw, 39)),
                self.read_cbuf_u32(raw, offset)?,
                (raw >> 50) & 3,
                ((raw >> 52) & 1) != 0,
                false,
                false,
                ((raw >> 54) & 1) != 0,
            ),
            MaxwellOpcode::XmadCr => (
                self.read_cbuf_u32(raw, offset)?,
                self.read_u32(reg_field(raw, 39)),
                (raw >> 50) & 3,
                ((raw >> 52) & 1) != 0,
                ((raw >> 55) & 1) != 0,
                ((raw >> 56) & 1) != 0,
                ((raw >> 54) & 1) != 0,
            ),
            _ => {
                let imm16 = u32::try_from((raw >> 20) & 0xFFFF).unwrap_or(0);
                (
                    self.const_u32(imm16),
                    self.read_u32(reg_field(raw, 39)),
                    (raw >> 50) & 7,
                    false,
                    ((raw >> 36) & 1) != 0,
                    ((raw >> 37) & 1) != 0,
                    ((raw >> 38) & 1) != 0,
                )
            }
        };
        if x || ((raw >> 47) & 1) != 0 {
            return Err(ShaderError::UnsupportedFeature {
                offset,
                detail: "XMAD X or CC not supported",
            });
        }
        let a_signed = ((raw >> 48) & 1) != 0;
        let b_signed = ((raw >> 49) & 1) != 0;
        let half_a = ((raw >> 53) & 1) != 0;
        let src_a = self.read_u32(reg_field(raw, 8));
        let op_a = self.extract_half(src_a, half_a, a_signed);
        let op_b = self.extract_half(src_b, half_b, b_signed);
        let mut product = self.emit(Some(IrType::U32), Inst::IMul(op_a, op_b));
        if psl {
            let c16 = self.const_u32(16);
            product = self.emit(Some(IrType::U32), Inst::Shl(product, c16));
        }
        let op_c = match select_mode {
            0 => src_c,
            1 => self.extract_half(src_c, false, false),
            2 => self.extract_half(src_c, true, false),
            4 => {
                let c16 = self.const_u32(16);
                let shifted_b = self.emit(Some(IrType::U32), Inst::Shl(src_b, c16));
                self.emit(Some(IrType::U32), Inst::IAdd(shifted_b, src_c))
            }
            _ => {
                return Err(ShaderError::UnsupportedFeature {
                    offset,
                    detail: "unsupported XMAD select mode",
                });
            }
        };
        let mut res = self.emit(Some(IrType::U32), Inst::IAdd(product, op_c));
        if mrg {
            let lsb_b = self.extract_half(src_b, false, false);
            let c16 = self.const_u32(16);
            res = self.emit(
                Some(IrType::U32),
                Inst::BitFieldInsert {
                    base: res,
                    insert: lsb_b,
                    offset: c16,
                    count: c16,
                },
            );
        }
        self.write_u32(reg_field(raw, 0), res, guard);
        Ok(())
    }

    pub(super) fn lower_s2r(
        &mut self,
        raw: u64,
        guard: Option<ValueId>,
        offset: u32,
    ) -> Result<(), ShaderError> {
        let dest = reg_field(raw, 0);
        let sv = match (raw >> 20) & 0xFF {
            0 => SysVal::SubgroupLocalInvocationId,
            sr @ (33..=35 | 37..=39) => {
                if self.header.stage != ShaderStage::Compute {
                    return Err(ShaderError::UnsupportedFeature {
                        offset,
                        detail: "S2R TID/CTAID only valid in compute stage",
                    });
                }
                match sr {
                    33 => SysVal::LocalInvocationId(0),
                    34 => SysVal::LocalInvocationId(1),
                    35 => SysVal::LocalInvocationId(2),
                    37 => SysVal::WorkgroupId(0),
                    38 => SysVal::WorkgroupId(1),
                    _ => SysVal::WorkgroupId(2),
                }
            }
            _ => {
                return Err(ShaderError::UnsupportedFeature {
                    offset,
                    detail: "unsupported S2R special register",
                });
            }
        };
        let val = self.emit(Some(IrType::U32), Inst::LoadSysVal(sv));
        self.write_u32(dest, val, guard);
        Ok(())
    }

    fn store_swizzled_vec4(
        &mut self,
        sample: ValueId,
        dest_a: u8,
        dest_b: u8,
        mask: u8,
        guard: Option<ValueId>,
        offset: u32,
    ) -> Result<(), ShaderError> {
        let mut store_idx = 0u8;
        for comp in 0u8..4u8 {
            if ((mask >> comp) & 1) == 0 {
                continue;
            }
            let target_reg = match store_idx {
                0 => dest_a,
                1 => {
                    if !dest_a.is_multiple_of(2) {
                        return Err(ShaderError::UnsupportedFeature {
                            offset,
                            detail: "unaligned TEXS/TLDS dest_reg_a",
                        });
                    }
                    dest_a.saturating_add(1)
                }
                2 => dest_b,
                _ => {
                    if !dest_b.is_multiple_of(2) {
                        return Err(ShaderError::UnsupportedFeature {
                            offset,
                            detail: "unaligned TEXS/TLDS dest_reg_b",
                        });
                    }
                    dest_b.saturating_add(1)
                }
            };
            let extracted = self.emit(
                Some(IrType::F32),
                Inst::Vec4ExtractF32 {
                    vec: sample,
                    component: comp,
                },
            );
            self.write_f32(target_reg, extracted, guard);
            store_idx = store_idx.saturating_add(1);
        }
        Ok(())
    }

    pub(super) fn lower_texs(
        &mut self,
        raw: u64,
        guard: Option<ValueId>,
        offset: u32,
    ) -> Result<(), ShaderError> {
        if self.header.stage != ShaderStage::Fragment {
            return Err(ShaderError::UnsupportedFeature {
                offset,
                detail: "implicit-LOD TEXS only valid in fragment stage",
            });
        }
        let precision_f32 = ((raw >> 59) & 1) != 0;
        let encoding = (raw >> 53) & 0x0F;
        if !precision_f32 || encoding != 1 {
            return Err(ShaderError::UnsupportedFeature {
                offset,
                detail: "TEXS only supports 2D F32 implicit-LOD sampling",
            });
        }
        let dest_a = reg_field(raw, 0);
        let dest_b = reg_field(raw, 28);
        let swizzle = usize::try_from((raw >> 50) & 7).unwrap_or(0);
        let mask = if dest_b == 255 {
            TEXS_RG_LUT.get(swizzle).copied()
        } else {
            TEXS_RGBA_LUT.get(swizzle).copied()
        }
        .ok_or(ShaderError::UnsupportedFeature {
            offset,
            detail: "invalid TEXS swizzle encoding",
        })?;
        let cbuf_byte_offset = u32::try_from((raw >> 36) & 0x1FFF)
            .unwrap_or(0)
            .saturating_mul(4);
        let coord_u = self.read_f32(reg_field(raw, 8));
        let coord_v = self.read_f32(reg_field(raw, 20));
        let sample = self.emit(
            Some(IrType::Vec4F32),
            Inst::SampleTex2d {
                cbuf_binding: None,
                cbuf_byte_offset,
                coord_u,
                coord_v,
            },
        );
        self.store_swizzled_vec4(sample, dest_a, dest_b, mask, guard, offset)
    }

    pub(super) fn lower_tlds(
        &mut self,
        raw: u64,
        guard: Option<ValueId>,
        offset: u32,
    ) -> Result<(), ShaderError> {
        let precision_f32 = ((raw >> 59) & 1) != 0;
        if !precision_f32 {
            return Err(ShaderError::UnsupportedFeature {
                offset,
                detail: "TLDS F16 precision not supported",
            });
        }
        let encoding = (raw >> 53) & 0x0F;
        let src_a = reg_field(raw, 8);
        let src_b = reg_field(raw, 20);
        let (coord_x, coord_y, lod) = match encoding {
            2 => (
                self.read_u32(src_a),
                self.read_u32(src_b),
                self.const_u32(0),
            ),
            5 => {
                if !src_a.is_multiple_of(2) {
                    return Err(ShaderError::UnsupportedFeature {
                        offset,
                        detail: "unaligned TLDS src_reg_a",
                    });
                }
                (
                    self.read_u32(src_a),
                    self.read_u32(src_a.saturating_add(1)),
                    self.read_u32(src_b),
                )
            }
            _ => {
                return Err(ShaderError::UnsupportedFeature {
                    offset,
                    detail: "TLDS only supports 2D non-offset non-MS encodings 2 and 5",
                });
            }
        };
        let dest_a = reg_field(raw, 0);
        let dest_b = reg_field(raw, 28);
        let swizzle = usize::try_from((raw >> 50) & 7).unwrap_or(0);
        let mask = if dest_b == 255 {
            TEXS_RG_LUT.get(swizzle).copied()
        } else {
            TEXS_RGBA_LUT.get(swizzle).copied()
        }
        .ok_or(ShaderError::UnsupportedFeature {
            offset,
            detail: "invalid TLDS swizzle encoding",
        })?;
        let cbuf_byte_offset = u32::try_from((raw >> 36) & 0x1FFF)
            .unwrap_or(0)
            .saturating_mul(4);
        let sample = self.emit(
            Some(IrType::Vec4F32),
            Inst::FetchTex2d {
                cbuf_binding: None,
                cbuf_byte_offset,
                coord_x,
                coord_y,
                lod,
            },
        );
        self.store_swizzled_vec4(sample, dest_a, dest_b, mask, guard, offset)
    }

    pub(super) fn lower_txd(
        &mut self,
        raw: u64,
        is_bindless: bool,
        guard: Option<ValueId>,
        offset: u32,
    ) -> Result<(), ShaderError> {
        let tex_type = (raw >> 28) & 7;
        let aoffi = ((raw >> 35) & 1) != 0;
        let lc = ((raw >> 50) & 1) != 0;
        let sparse_pred = (raw >> 51) & 7;
        if tex_type != 2 || aoffi || lc || sparse_pred != 7 {
            return Err(ShaderError::UnsupportedFeature {
                offset,
                detail: "TXD only supports 2D without offset/clamp/sparse",
            });
        }
        let mut base_reg = reg_field(raw, 8);
        let (cbuf_binding, cbuf_byte_offset) = if is_bindless {
            let handle = self.read_u32(base_reg);
            base_reg = base_reg.saturating_add(1);
            let (binding, byte_off) = self.resolve_bindless_cbuf(handle, offset)?;
            (Some(binding), byte_off)
        } else {
            (
                None,
                u32::try_from((raw >> 36) & 0x1FFF)
                    .unwrap_or(0)
                    .saturating_mul(4),
            )
        };
        let deriv_reg = reg_field(raw, 20);
        let coord_u = self.read_f32(base_reg);
        let coord_v = self.read_f32(base_reg.saturating_add(1));
        // Maxwell SM_53 TXD packs 2D derivatives interleaved per coordinate axis:
        // r+0 = ds/dx, r+1 = ds/dy, r+2 = dt/dx, r+3 = dt/dy -> dPdx=(r+0, r+2), dPdy=(r+1, r+3).
        let grad = Inst::SampleTex2dGrad {
            cbuf_binding,
            cbuf_byte_offset,
            coord_u,
            coord_v,
            ddx_x: self.read_f32(deriv_reg),
            ddx_y: self.read_f32(deriv_reg.saturating_add(2)),
            ddy_x: self.read_f32(deriv_reg.saturating_add(1)),
            ddy_y: self.read_f32(deriv_reg.saturating_add(3)),
        };
        let sample = self.emit(Some(IrType::Vec4F32), grad);
        let mask = (raw >> 31) & 0x0F;
        let mut dest = reg_field(raw, 0);
        for comp in 0u8..4u8 {
            if ((mask >> comp) & 1) == 0 {
                continue;
            }
            let extracted = self.emit(
                Some(IrType::F32),
                Inst::Vec4ExtractF32 {
                    vec: sample,
                    component: comp,
                },
            );
            self.write_f32(dest, extracted, guard);
            dest = dest.saturating_add(1);
        }
        Ok(())
    }

    pub(super) fn lower_txq(
        &mut self,
        raw: u64,
        is_bindless: bool,
        guard: Option<ValueId>,
        offset: u32,
    ) -> Result<(), ShaderError> {
        let mode = (raw >> 22) & 7;
        if mode != 1 {
            return Err(ShaderError::UnsupportedFeature {
                offset,
                detail: "TXQ only supports Dimension mode",
            });
        }
        let mut src_reg = reg_field(raw, 8);
        let (cbuf_binding, cbuf_byte_offset) = if is_bindless {
            let handle = self.read_u32(src_reg);
            src_reg = src_reg.saturating_add(1);
            let (binding, byte_off) = self.resolve_bindless_cbuf(handle, offset)?;
            (Some(binding), byte_off)
        } else {
            (
                None,
                u32::try_from((raw >> 36) & 0x1FFF)
                    .unwrap_or(0)
                    .saturating_mul(4),
            )
        };
        let lod = self.read_u32(src_reg);
        let mask = (raw >> 31) & 0x0F;
        let mut dest = reg_field(raw, 0);
        for comp in 0u8..4u8 {
            if ((mask >> comp) & 1) == 0 {
                continue;
            }
            let val = match comp {
                0 | 1 => self.emit(
                    Some(IrType::U32),
                    Inst::QueryTex2dSize {
                        cbuf_binding,
                        cbuf_byte_offset,
                        lod,
                        component: comp,
                    },
                ),
                2 => self.const_u32(0),
                _ => self.emit(
                    Some(IrType::U32),
                    Inst::QueryTex2dLevels {
                        cbuf_binding,
                        cbuf_byte_offset,
                    },
                ),
            };
            self.write_u32(dest, val, guard);
            dest = dest.saturating_add(1);
        }
        Ok(())
    }

    pub(super) fn lower_tex(
        &mut self,
        raw: u64,
        is_bindless: bool,
        guard: Option<ValueId>,
        offset: u32,
    ) -> Result<(), ShaderError> {
        if self.header.stage != ShaderStage::Fragment {
            return Err(ShaderError::UnsupportedFeature {
                offset,
                detail: "implicit-LOD TEX only valid in fragment stage",
            });
        }
        let tex_type = (raw >> 28) & 7;
        let ndv = ((raw >> 35) & 1) != 0;
        let dc = ((raw >> 50) & 1) != 0;
        let sparse_pred = (raw >> 51) & 7;
        let (aoffi, blod, lc) = if is_bindless {
            (
                ((raw >> 36) & 1) != 0,
                (raw >> 37) & 7,
                ((raw >> 40) & 1) != 0,
            )
        } else {
            (
                ((raw >> 54) & 1) != 0,
                (raw >> 55) & 7,
                ((raw >> 58) & 1) != 0,
            )
        };
        if tex_type != 2 || ndv || dc || sparse_pred != 7 || aoffi || blod != 0 || lc {
            return Err(ShaderError::UnsupportedFeature {
                offset,
                detail: "TEX only supports 2D non-shadow implicit-LOD without ndv/offset/clamp/sparse",
            });
        }
        let (cbuf_binding, cbuf_byte_offset) = if is_bindless {
            let handle = self.read_u32(reg_field(raw, 20));
            let (binding, byte_off) = self.resolve_bindless_cbuf(handle, offset)?;
            (Some(binding), byte_off)
        } else {
            (
                None,
                u32::try_from((raw >> 36) & 0x1FFF)
                    .unwrap_or(0)
                    .saturating_mul(4),
            )
        };
        let coord_reg = reg_field(raw, 8);
        let coord_u = self.read_f32(coord_reg);
        let coord_v = self.read_f32(coord_reg.saturating_add(1));
        let sample = self.emit(
            Some(IrType::Vec4F32),
            Inst::SampleTex2d {
                cbuf_binding,
                cbuf_byte_offset,
                coord_u,
                coord_v,
            },
        );
        let mask = (raw >> 31) & 0x0F;
        let mut dest = reg_field(raw, 0);
        for comp in 0u8..4u8 {
            if ((mask >> comp) & 1) == 0 {
                continue;
            }
            let extracted = self.emit(
                Some(IrType::F32),
                Inst::Vec4ExtractF32 {
                    vec: sample,
                    component: comp,
                },
            );
            self.write_f32(dest, extracted, guard);
            dest = dest.saturating_add(1);
        }
        Ok(())
    }

    pub(super) fn lower_tld(
        &mut self,
        raw: u64,
        is_bindless: bool,
        guard: Option<ValueId>,
        offset: u32,
    ) -> Result<(), ShaderError> {
        let tex_type = (raw >> 28) & 7;
        let aoffi = ((raw >> 35) & 1) != 0;
        let multisample = ((raw >> 50) & 1) != 0;
        let sparse_pred = (raw >> 51) & 7;
        let clamp = ((raw >> 54) & 1) != 0;
        let has_lod = ((raw >> 55) & 1) != 0;
        if tex_type != 2 || aoffi || multisample || sparse_pred != 7 || clamp {
            return Err(ShaderError::UnsupportedFeature {
                offset,
                detail: "TLD only supports 2D non-MS fetch without offset/clamp/sparse",
            });
        }
        let mut meta_reg = reg_field(raw, 20);
        let (cbuf_binding, cbuf_byte_offset) = if is_bindless {
            let handle = self.read_u32(meta_reg);
            meta_reg = meta_reg.saturating_add(1);
            let (binding, byte_off) = self.resolve_bindless_cbuf(handle, offset)?;
            (Some(binding), byte_off)
        } else {
            (
                None,
                u32::try_from((raw >> 36) & 0x1FFF)
                    .unwrap_or(0)
                    .saturating_mul(4),
            )
        };
        let coord_reg = reg_field(raw, 8);
        let coord_x = self.read_u32(coord_reg);
        let coord_y = self.read_u32(coord_reg.saturating_add(1));
        let lod = if has_lod {
            self.read_u32(meta_reg)
        } else {
            self.const_u32(0)
        };
        let sample = self.emit(
            Some(IrType::Vec4F32),
            Inst::FetchTex2d {
                cbuf_binding,
                cbuf_byte_offset,
                coord_x,
                coord_y,
                lod,
            },
        );
        let mask = (raw >> 31) & 0x0F;
        let mut dest = reg_field(raw, 0);
        for comp in 0u8..4u8 {
            if ((mask >> comp) & 1) == 0 {
                continue;
            }
            let extracted = self.emit(
                Some(IrType::F32),
                Inst::Vec4ExtractF32 {
                    vec: sample,
                    component: comp,
                },
            );
            self.write_f32(dest, extracted, guard);
            dest = dest.saturating_add(1);
        }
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
            MaxwellOpcode::Iscadd32i => self.lower_iscadd32i(raw, guard, off)?,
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
        if ((raw >> 43) & 1) != 0 || ((raw >> 47) & 1) != 0 {
            return Err(ShaderError::UnsupportedFeature {
                offset,
                detail: "ISET X/CC not supported",
            });
        }
        let dest = reg_field(raw, 0);
        let src_a = self.read_u32(reg_field(raw, 8));
        let is_signed = ((raw >> 48) & 1) != 0;
        let cmp = self.eval_int_cmp(src_a, src_b, (raw >> 49) & 7, is_signed);
        let bop = (raw >> 45) & 3;
        let pred = self.read_pred_field(raw, 39, 42);
        let cond = self.combine_pred(cmp, pred, bop, offset)?;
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
        neg_a: bool,
        neg_b: bool,
        guard: Option<ValueId>,
    ) {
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
    }

    fn lower_iscadd(
        &mut self,
        raw: u64,
        op_b: ValueId,
        guard: Option<ValueId>,
        offset: u32,
    ) -> Result<(), ShaderError> {
        if ((raw >> 47) & 1) != 0 {
            return Err(ShaderError::UnsupportedFeature {
                offset,
                detail: "ISCADD CC not supported",
            });
        }
        let dest = reg_field(raw, 0);
        let op_a = self.read_u32(reg_field(raw, 8));
        let neg_b = ((raw >> 48) & 1) != 0;
        let neg_a = ((raw >> 49) & 1) != 0;
        let scale = u32::try_from((raw >> 39) & 0x1F).unwrap_or(0);
        self.lower_iscadd_core(dest, (op_a, op_b), scale, neg_a, neg_b, guard);
        Ok(())
    }

    fn lower_iscadd32i(
        &mut self,
        raw: u64,
        guard: Option<ValueId>,
        offset: u32,
    ) -> Result<(), ShaderError> {
        if ((raw >> 52) & 1) != 0 {
            return Err(ShaderError::UnsupportedFeature {
                offset,
                detail: "ISCADD32I CC not supported",
            });
        }
        let dest = reg_field(raw, 0);
        let op_a = self.read_u32(reg_field(raw, 8));
        let op_b = self.read_imm32_u32(raw);
        let scale = u32::try_from((raw >> 53) & 0x1F).unwrap_or(0);
        self.lower_iscadd_core(dest, (op_a, op_b), scale, false, false, guard);
        Ok(())
    }

    fn lower_iadd32i(
        &mut self,
        raw: u64,
        guard: Option<ValueId>,
        offset: u32,
    ) -> Result<(), ShaderError> {
        if ((raw >> 52) & 1) != 0 || ((raw >> 53) & 1) != 0 || ((raw >> 54) & 1) != 0 {
            return Err(ShaderError::UnsupportedFeature {
                offset,
                detail: "IADD32I CC/X/SAT not supported",
            });
        }
        let dest = reg_field(raw, 0);
        let op_a = self.read_u32(reg_field(raw, 8));
        let op_b = self.read_imm32_u32(raw);
        let po = ((raw >> 55) & 3) == 3;
        let neg_a = !po && ((raw >> 56) & 1) != 0;
        self.lower_iadd_core(dest, (op_a, op_b), neg_a, false, po, guard);
        Ok(())
    }

    fn lower_lop32i(
        &mut self,
        raw: u64,
        guard: Option<ValueId>,
        offset: u32,
    ) -> Result<(), ShaderError> {
        if ((raw >> 52) & 1) != 0 || ((raw >> 57) & 1) != 0 {
            return Err(ShaderError::UnsupportedFeature {
                offset,
                detail: "LOP32I CC/X not supported",
            });
        }
        let dest = reg_field(raw, 0);
        let op_a = self.read_u32(reg_field(raw, 8));
        let op_b = self.read_imm32_u32(raw);
        let bit_op = (raw >> 53) & 3;
        let inv_a = ((raw >> 55) & 1) != 0;
        let inv_b = ((raw >> 56) & 1) != 0;
        self.lower_lop_core(dest, (op_a, op_b), inv_a, inv_b, bit_op, guard);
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
}

#[cfg(test)]
mod tests {
    use crate::contract::{ShaderError, TranslateConfig};
    use crate::frontend::maxwell::{lower_maxwell, pack_bundles};
    use crate::header::{MaxwellHeader, PixelImap};
    use crate::ir::{AttrId, Inst, SysVal};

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

    fn lower_cs(insns: &[u64]) -> Result<Vec<Inst>, ShaderError> {
        let mut hdr = MaxwellHeader::parse(&MaxwellHeader::synthetic_vertex(&[], 0, &[])).unwrap();
        hdr.stage = crate::contract::ShaderStage::Compute;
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
                .any(|i| matches!(i, Inst::FNeg(_) | Inst::Select { .. }))
        );
        let m_neg =
            lower_fs(&[(0x5080u64 << 48) | (1u64 << 48) | (2u64 << 20) | PT, EXIT]).unwrap();
        assert!(m_neg.iter().any(|i| matches!(i, Inst::FNeg(_))));
        let m_sat =
            lower_fs(&[(0x5080u64 << 48) | (1u64 << 50) | (3u64 << 20) | PT, EXIT]).unwrap();
        assert!(m_sat.iter().any(|i| matches!(i, Inst::Select { .. })));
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
    fn stage2_shifts_and_bitfields_flags_and_variants() {
        let shl_w = lower_fs(&[(0x5C48u64 << 48) | (1u64 << 39) | PT, EXIT]).unwrap();
        assert!(shl_w.iter().any(|i| matches!(i, Inst::Shl(_, _))));
        assert!(!shl_w.iter().any(|i| matches!(i, Inst::Select { .. })));
        let shl_c = lower_fs(&[(0x5C48u64 << 48) | PT, EXIT]).unwrap();
        assert!(shl_c.iter().any(|i| matches!(i, Inst::Select { .. })));
        let shl_cb = lower_fs(&[(0x4C48u64 << 48) | PT, EXIT]).unwrap();
        assert!(shl_cb.iter().any(|i| matches!(i, Inst::LoadCbuf { .. })));
        assert!(shl_cb.iter().any(|i| matches!(i, Inst::Shl(_, _))));
        let shl_im = lower_fs(&[(0x3848u64 << 48) | (3u64 << 20) | PT, EXIT]).unwrap();
        assert!(shl_im.contains(&Inst::ConstU32(3)));
        assert!(shl_im.iter().any(|i| matches!(i, Inst::Shl(_, _))));

        let shr_uw = lower_fs(&[(0x5C28u64 << 48) | (1u64 << 39) | PT, EXIT]).unwrap();
        assert!(shr_uw.iter().any(|i| matches!(i, Inst::ShrU(_, _))));
        assert!(
            !shr_uw
                .iter()
                .any(|i| matches!(i, Inst::ShrS(_, _) | Inst::Select { .. }))
        );
        let shr_sc = lower_fs(&[(0x5C28u64 << 48) | (1u64 << 48) | PT, EXIT]).unwrap();
        assert_eq!(
            shr_sc
                .iter()
                .filter(|i| matches!(i, Inst::ShrS(_, _)))
                .count(),
            2
        );
        assert!(shr_sc.iter().any(|i| matches!(i, Inst::Select { .. })));
        let right_cb = lower_fs(&[(0x4C28u64 << 48) | PT, EXIT]).unwrap();
        assert!(right_cb.iter().any(|i| matches!(i, Inst::LoadCbuf { .. })));
        assert!(right_cb.iter().any(|i| matches!(i, Inst::ShrU(_, _))));
        let right_im = lower_fs(&[(0x3828u64 << 48) | (2u64 << 20) | PT, EXIT]).unwrap();
        assert!(right_im.contains(&Inst::ConstU32(2)));
        assert!(right_im.iter().any(|i| matches!(i, Inst::ShrU(_, _))));

        let shf_lu32_w = lower_fs(&[(0x5BF8u64 << 48) | (1u64 << 50) | PT, EXIT]).unwrap();
        assert!(shf_lu32_w.contains(&Inst::ConstU32(31)));
        assert!(!shf_lu32_w.contains(&Inst::ConstU32(63)));
        assert!(!shf_lu32_w.iter().any(|i| matches!(i, Inst::UMin(_, _))));
        let shf_lu64_c =
            lower_fs(&[(0x36F8u64 << 48) | (2u64 << 37) | (5u64 << 20) | PT, EXIT]).unwrap();
        assert!(shf_lu64_c.contains(&Inst::ConstU32(63)));
        assert!(shf_lu64_c.contains(&Inst::ConstU32(5)));
        assert!(shf_lu64_c.iter().any(|i| matches!(i, Inst::UMin(_, _))));
        let shf_rs64 = lower_fs(&[(0x5CF8u64 << 48) | (3u64 << 37) | PT, EXIT]).unwrap();
        assert!(shf_rs64.iter().any(|i| matches!(i, Inst::ShrS(_, _))));
        let funnel_r_wrap = lower_fs(&[
            (0x38F8u64 << 48) | (1u64 << 50) | (2u64 << 37) | (4u64 << 20) | PT,
            EXIT,
        ])
        .unwrap();
        assert!(funnel_r_wrap.contains(&Inst::ConstU32(63)));
        assert!(funnel_r_wrap.contains(&Inst::ConstU32(4)));
        assert!(
            !funnel_r_wrap
                .iter()
                .any(|i| matches!(i, Inst::ShrS(_, _) | Inst::UMin(_, _)))
        );

        let bfe_u = lower_fs(&[(0x5C00u64 << 48) | PT, EXIT]).unwrap();
        assert!(
            !bfe_u
                .iter()
                .any(|i| matches!(i, Inst::BitFieldExtract { signed: true, .. }))
        );
        let bfe_s = lower_fs(&[(0x5C00u64 << 48) | (1u64 << 48) | PT, EXIT]).unwrap();
        assert!(
            bfe_s
                .iter()
                .any(|i| matches!(i, Inst::BitFieldExtract { signed: true, .. }))
        );
        let bfe_cb = lower_fs(&[(0x4C00u64 << 48) | PT, EXIT]).unwrap();
        assert!(bfe_cb.iter().any(|i| matches!(i, Inst::LoadCbuf { .. })));
        let bfe_im = lower_fs(&[(0x3800u64 << 48) | (0x0804u64 << 20) | PT, EXIT]).unwrap();
        assert!(bfe_im.contains(&Inst::ConstU32(0x0804)));

        for (op, expect_cbuf, expect_imm) in [
            (0x5BF0u64 << 48, false, false),
            (0x4BF0u64 << 48, true, false),
            (0x53F0u64 << 48, true, false),
            ((0x36F0u64 << 48) | (0x0804u64 << 20), false, true),
        ] {
            let insts = lower_fs(&[op | PT, EXIT]).unwrap();
            assert!(
                insts
                    .iter()
                    .any(|i| matches!(i, Inst::BitFieldInsert { .. }))
            );
            assert_eq!(
                insts.iter().any(|i| matches!(i, Inst::LoadCbuf { .. })),
                expect_cbuf
            );
            if expect_imm {
                assert!(insts.contains(&Inst::ConstU32(0x0804)));
            }
        }
    }

    #[test]
    fn stage2_conversions_flags_and_variants() {
        let w32 = (2u64 << 10) | (2u64 << 8);
        let i2f_u = lower_fs(&[(0x5CB8u64 << 48) | PT | w32, EXIT]).unwrap();
        assert!(i2f_u.iter().any(|i| matches!(i, Inst::ConvertUToF(_))));
        assert!(
            !i2f_u
                .iter()
                .any(|i| matches!(i, Inst::ConvertSToF(_) | Inst::SAbs(_) | Inst::FNeg(_)))
        );
        let i2f_sa = lower_fs(&[
            (0x5CB8u64 << 48) | (1u64 << 49) | PT | (1u64 << 13) | w32,
            EXIT,
        ])
        .unwrap();
        assert!(i2f_sa.iter().any(|i| matches!(i, Inst::SAbs(_))));
        assert!(i2f_sa.iter().any(|i| matches!(i, Inst::ConvertSToF(_))));
        assert!(!i2f_sa.iter().any(|i| matches!(i, Inst::FNeg(_))));
        let unsigned_abs = lower_fs(&[(0x5CB8u64 << 48) | (1u64 << 49) | PT | w32, EXIT]).unwrap();
        assert!(!unsigned_abs.iter().any(|i| matches!(i, Inst::SAbs(_))));
        let signed_plain = lower_fs(&[(0x5CB8u64 << 48) | PT | (1u64 << 13) | w32, EXIT]).unwrap();
        assert!(!signed_plain.iter().any(|i| matches!(i, Inst::SAbs(_))));
        assert!(
            signed_plain
                .iter()
                .any(|i| matches!(i, Inst::ConvertSToF(_)))
        );
        let i2f_n = lower_fs(&[(0x5CB8u64 << 48) | (1u64 << 45) | PT | w32, EXIT]).unwrap();
        assert!(i2f_n.iter().any(|i| matches!(i, Inst::FNeg(_))));
        let i2f_cb = lower_fs(&[(0x4CB8u64 << 48) | PT | w32, EXIT]).unwrap();
        assert!(i2f_cb.iter().any(|i| matches!(i, Inst::LoadCbuf { .. })));
        let i2f_im = lower_fs(&[(0x38B8u64 << 48) | (7u64 << 20) | PT | w32, EXIT]).unwrap();
        assert!(i2f_im.contains(&Inst::ConstU32(7)));

        let f2i_u0 = lower_fs(&[(0x5CB0u64 << 48) | PT | w32, EXIT]).unwrap();
        assert!(f2i_u0.iter().any(|i| matches!(i, Inst::ConvertFToU(_))));
        assert!(f2i_u0.iter().any(|i| matches!(i, Inst::FRoundEven(_))));
        assert!(
            !f2i_u0
                .iter()
                .any(|i| matches!(i, Inst::FAbs(_) | Inst::FNeg(_) | Inst::ConvertFToS(_)))
        );
        // Bit 49 = abs, bit 45 = neg (matching Maxwell SM_53 I2F/F2F/I2I/F2I encoding).
        let f2i_abs = lower_fs(&[
            (0x5CB0u64 << 48) | (1u64 << 49) | (1u64 << 39) | PT | w32,
            EXIT,
        ])
        .unwrap();
        assert!(f2i_abs.iter().any(|i| matches!(i, Inst::FAbs(_))));
        assert!(f2i_abs.iter().any(|i| matches!(i, Inst::FFloor(_))));
        assert!(!f2i_abs.iter().any(|i| matches!(i, Inst::FNeg(_))));
        let f2i_neg = lower_fs(&[
            (0x5CB0u64 << 48) | (1u64 << 45) | (2u64 << 39) | PT | (1u64 << 12) | w32,
            EXIT,
        ])
        .unwrap();
        assert!(f2i_neg.iter().any(|i| matches!(i, Inst::FNeg(_))));
        assert!(!f2i_neg.iter().any(|i| matches!(i, Inst::FAbs(_))));
        assert!(f2i_neg.iter().any(|i| matches!(i, Inst::FCeil(_))));
        assert!(f2i_neg.iter().any(|i| matches!(i, Inst::ConvertFToS(_))));
        // Exact uam-compiled F2I.S32.F32.TRUNC -R0 word (0x5cb0218000071a00 with @PT).
        let f2i_trunc_neg = lower_fs(&[0x5cb0_2180_0007_1a00u64, EXIT]).unwrap();
        assert!(f2i_trunc_neg.iter().any(|i| matches!(i, Inst::FNeg(_))));
        assert!(!f2i_trunc_neg.iter().any(|i| matches!(i, Inst::FAbs(_))));
        assert!(f2i_trunc_neg.iter().any(|i| matches!(i, Inst::FTrunc(_))));
        let f2i_cb = lower_fs(&[(0x4CB0u64 << 48) | (3u64 << 39) | PT | w32, EXIT]).unwrap();
        assert!(f2i_cb.iter().any(|i| matches!(i, Inst::LoadCbuf { .. })));
        assert!(f2i_cb.iter().any(|i| matches!(i, Inst::FTrunc(_))));

        let f2f_p = lower_fs(&[(0x5CA8u64 << 48) | PT | w32, EXIT]).unwrap();
        assert!(!f2f_p.iter().any(|i| {
            matches!(
                i,
                Inst::FAbs(_) | Inst::FNeg(_) | Inst::Select { .. } | Inst::FRoundEven(_)
            )
        }));
        let f2f_a = lower_fs(&[
            (0x5CA8u64 << 48) | (1u64 << 49) | (8u64 << 39) | PT | w32,
            EXIT,
        ])
        .unwrap();
        assert!(f2f_a.iter().any(|i| matches!(i, Inst::FAbs(_))));
        assert!(f2f_a.iter().any(|i| matches!(i, Inst::FRoundEven(_))));
        let f2f_n = lower_fs(&[
            (0x5CA8u64 << 48) | (1u64 << 45) | (9u64 << 39) | PT | w32,
            EXIT,
        ])
        .unwrap();
        assert!(f2f_n.iter().any(|i| matches!(i, Inst::FNeg(_))));
        assert!(f2f_n.iter().any(|i| matches!(i, Inst::FFloor(_))));
        let f2f_s = lower_fs(&[
            (0x5CA8u64 << 48) | (1u64 << 50) | (10u64 << 39) | PT | w32,
            EXIT,
        ])
        .unwrap();
        assert!(f2f_s.iter().any(|i| matches!(i, Inst::Select { .. })));
        assert!(f2f_s.iter().any(|i| matches!(i, Inst::FCeil(_))));
        let f2f_constbuf = lower_fs(&[(0x4CA8u64 << 48) | (11u64 << 39) | PT | w32, EXIT]).unwrap();
        assert!(
            f2f_constbuf
                .iter()
                .any(|i| matches!(i, Inst::LoadCbuf { .. }))
        );
        assert!(f2f_constbuf.iter().any(|i| matches!(i, Inst::FTrunc(_))));
        let f2f_im = lower_fs(&[
            (0x38A8u64 << 48) | (3u64 << 39) | (0x3F800u64 << 20) | PT | w32,
            EXIT,
        ])
        .unwrap();
        assert!(f2f_im.contains(&Inst::ConstF32(1.0f32.to_bits())));

        let i2i_0 = lower_fs(&[(0x5CE0u64 << 48) | PT | w32, EXIT]).unwrap();
        assert!(
            !i2i_0
                .iter()
                .any(|i| matches!(i, Inst::SAbs(_) | Inst::ISub(_, _)))
        );
        let i2i_a = lower_fs(&[(0x5CE0u64 << 48) | (1u64 << 49) | PT | w32, EXIT]).unwrap();
        assert!(i2i_a.iter().any(|i| matches!(i, Inst::SAbs(_))));
        assert!(!i2i_a.iter().any(|i| matches!(i, Inst::ISub(_, _))));
        let int_neg = lower_fs(&[(0x5CE0u64 << 48) | (1u64 << 45) | PT | w32, EXIT]).unwrap();
        assert!(int_neg.iter().any(|i| matches!(i, Inst::ISub(_, _))));
        assert!(!int_neg.iter().any(|i| matches!(i, Inst::SAbs(_))));
        let int_cb = lower_fs(&[(0x4CE0u64 << 48) | PT | w32, EXIT]).unwrap();
        assert!(int_cb.iter().any(|i| matches!(i, Inst::LoadCbuf { .. })));
        let int_im = lower_fs(&[(0x38E0u64 << 48) | (13u64 << 20) | PT | w32, EXIT]).unwrap();
        assert!(int_im.contains(&Inst::ConstU32(13)));
    }

    #[test]
    fn stage2_xmad_exact_flags_and_variants() {
        let xm0 = lower_fs(&[(0x5B00u64 << 48) | PT, EXIT]).unwrap();
        assert!(!xm0.iter().any(|i| {
            matches!(
                i,
                Inst::Shl(_, _)
                    | Inst::BitFieldInsert { .. }
                    | Inst::BitFieldExtract { signed: true, .. }
            )
        }));
        assert_eq!(xm0.iter().filter(|i| *i == &Inst::ConstU32(16)).count(), 2);
        assert_eq!(
            xm0.iter()
                .filter(|i| matches!(i, Inst::BitFieldExtract { .. }))
                .count(),
            2
        );

        let xm_half_a = lower_fs(&[(0x5B00u64 << 48) | (1u64 << 53) | PT, EXIT]).unwrap();
        assert_eq!(
            xm_half_a
                .iter()
                .filter(|i| *i == &Inst::ConstU32(16))
                .count(),
            3
        );
        let xm_hi_b = lower_fs(&[(0x5B00u64 << 48) | (1u64 << 35) | PT, EXIT]).unwrap();
        assert_eq!(
            xm_hi_b.iter().filter(|i| *i == &Inst::ConstU32(16)).count(),
            3
        );
        let xm_sgn_a = lower_fs(&[(0x5B00u64 << 48) | (1u64 << 48) | PT, EXIT]).unwrap();
        assert_eq!(
            xm_sgn_a
                .iter()
                .filter(|i| matches!(i, Inst::BitFieldExtract { signed: true, .. }))
                .count(),
            1
        );
        let xm_signed_b = lower_fs(&[(0x5B00u64 << 48) | (1u64 << 49) | PT, EXIT]).unwrap();
        assert_eq!(
            xm_signed_b
                .iter()
                .filter(|i| matches!(i, Inst::BitFieldExtract { signed: true, .. }))
                .count(),
            1
        );
        let xm_psl = lower_fs(&[(0x5B00u64 << 48) | (1u64 << 36) | PT, EXIT]).unwrap();
        assert!(xm_psl.iter().any(|i| matches!(i, Inst::Shl(_, _))));
        let xm_mrg = lower_fs(&[(0x5B00u64 << 48) | (1u64 << 37) | PT, EXIT]).unwrap();
        assert!(
            xm_mrg
                .iter()
                .any(|i| matches!(i, Inst::BitFieldInsert { .. }))
        );

        let xm_clo = lower_fs(&[(0x5B00u64 << 48) | (1u64 << 50) | PT, EXIT]).unwrap();
        assert_eq!(
            xm_clo
                .iter()
                .filter(|i| matches!(i, Inst::BitFieldExtract { .. }))
                .count(),
            3
        );
        assert_eq!(
            xm_clo.iter().filter(|i| *i == &Inst::ConstU32(16)).count(),
            3
        );
        let xm_chi = lower_fs(&[(0x5B00u64 << 48) | (2u64 << 50) | PT, EXIT]).unwrap();
        assert_eq!(
            xm_chi.iter().filter(|i| *i == &Inst::ConstU32(16)).count(),
            4
        );
        let xm_cbcc = lower_fs(&[(0x5B00u64 << 48) | (4u64 << 50) | PT, EXIT]).unwrap();
        assert_eq!(
            xm_cbcc
                .iter()
                .filter(|i| matches!(i, Inst::IAdd(_, _)))
                .count(),
            2
        );
    }

    #[test]
    fn stage2_xmad_rc_cr_imm_variants() {
        let xm_rc0 = lower_fs(&[(0x5100u64 << 48) | PT, EXIT]).unwrap();
        assert!(xm_rc0.iter().any(|i| matches!(i, Inst::LoadCbuf { .. })));
        assert_eq!(
            xm_rc0.iter().filter(|i| *i == &Inst::ConstU32(16)).count(),
            2
        );
        let xm_rc =
            lower_fs(&[(0x5100u64 << 48) | (1u64 << 52) | (1u64 << 50) | PT, EXIT]).unwrap();
        assert_eq!(
            xm_rc.iter().filter(|i| *i == &Inst::ConstU32(16)).count(),
            4
        );
        let xm_cr0 = lower_fs(&[(0x4E00u64 << 48) | PT, EXIT]).unwrap();
        assert!(xm_cr0.iter().any(|i| matches!(i, Inst::LoadCbuf { .. })));
        assert!(
            !xm_cr0
                .iter()
                .any(|i| matches!(i, Inst::Shl(_, _) | Inst::BitFieldInsert { .. }))
        );
        assert_eq!(
            xm_cr0.iter().filter(|i| *i == &Inst::ConstU32(16)).count(),
            2
        );
        let xm_cr_hb = lower_fs(&[(0x4E00u64 << 48) | (1u64 << 52) | PT, EXIT]).unwrap();
        assert_eq!(
            xm_cr_hb
                .iter()
                .filter(|i| *i == &Inst::ConstU32(16))
                .count(),
            3
        );
        let xm_cr_psl = lower_fs(&[(0x4E00u64 << 48) | (1u64 << 55) | PT, EXIT]).unwrap();
        assert!(xm_cr_psl.iter().any(|i| matches!(i, Inst::Shl(_, _))));
        assert!(
            !xm_cr_psl
                .iter()
                .any(|i| matches!(i, Inst::BitFieldInsert { .. }))
        );
        let xm_cr_mrg = lower_fs(&[(0x4E00u64 << 48) | (1u64 << 56) | PT, EXIT]).unwrap();
        assert!(
            xm_cr_mrg
                .iter()
                .any(|i| matches!(i, Inst::BitFieldInsert { .. }))
        );
        assert!(!xm_cr_mrg.iter().any(|i| matches!(i, Inst::Shl(_, _))));
        let xm_cr_chi = lower_fs(&[(0x4E00u64 << 48) | (2u64 << 50) | PT, EXIT]).unwrap();
        assert_eq!(
            xm_cr_chi
                .iter()
                .filter(|i| *i == &Inst::ConstU32(16))
                .count(),
            4
        );
        let xm_im0 = lower_fs(&[(0x3600u64 << 48) | (0x1234u64 << 20) | PT, EXIT]).unwrap();
        assert!(xm_im0.contains(&Inst::ConstU32(0x1234)));
        assert!(
            !xm_im0
                .iter()
                .any(|i| matches!(i, Inst::Shl(_, _) | Inst::BitFieldInsert { .. }))
        );
        assert_eq!(
            xm_im0.iter().filter(|i| *i == &Inst::ConstU32(16)).count(),
            2
        );
        let xm_im_psl = lower_fs(&[(0x3600u64 << 48) | (1u64 << 36) | PT, EXIT]).unwrap();
        assert!(xm_im_psl.iter().any(|i| matches!(i, Inst::Shl(_, _))));
        assert!(
            !xm_im_psl
                .iter()
                .any(|i| matches!(i, Inst::BitFieldInsert { .. }))
        );
        let xm_im_mrg = lower_fs(&[(0x3600u64 << 48) | (1u64 << 37) | PT, EXIT]).unwrap();
        assert!(
            xm_im_mrg
                .iter()
                .any(|i| matches!(i, Inst::BitFieldInsert { .. }))
        );
        assert!(!xm_im_mrg.iter().any(|i| matches!(i, Inst::Shl(_, _))));
        let xm_im_clo = lower_fs(&[(0x3600u64 << 48) | (1u64 << 50) | PT, EXIT]).unwrap();
        assert_eq!(
            xm_im_clo
                .iter()
                .filter(|i| *i == &Inst::ConstU32(16))
                .count(),
            3
        );
    }

    #[test]
    fn stage2_sysvals_ipa_and_textures_lower_accurately() {
        let s2r_fs = lower_fs(&[(0xF0C8u64 << 48) | PT, EXIT]).unwrap();
        assert!(s2r_fs.contains(&Inst::LoadSysVal(SysVal::SubgroupLocalInvocationId)));

        let compute_s2r = lower_cs(&[
            (0xF0C8u64 << 48) | PT,
            (0xF0C8u64 << 48) | (33u64 << 20) | PT,
            (0xF0C8u64 << 48) | (34u64 << 20) | PT,
            (0xF0C8u64 << 48) | (35u64 << 20) | PT,
            (0xF0C8u64 << 48) | (37u64 << 20) | PT,
            (0xF0C8u64 << 48) | (38u64 << 20) | PT,
            (0xF0C8u64 << 48) | (39u64 << 20) | PT,
            EXIT,
        ])
        .unwrap();
        for sv in [
            SysVal::SubgroupLocalInvocationId,
            SysVal::LocalInvocationId(0),
            SysVal::LocalInvocationId(1),
            SysVal::LocalInvocationId(2),
            SysVal::WorkgroupId(0),
            SysVal::WorkgroupId(1),
            SysVal::WorkgroupId(2),
        ] {
            assert!(compute_s2r.contains(&Inst::LoadSysVal(sv)));
        }
        let ald = lower_vs(&[
            (0xEFD8u64 << 48) | (0x2FCu64 << 20) | PT | (255u64 << 8),
            (0xEFD8u64 << 48) | (0x2F8u64 << 20) | PT | (255u64 << 8) | 1,
            EXIT,
        ])
        .unwrap();
        assert!(ald.contains(&Inst::LoadSysVal(SysVal::VertexIndex)));
        assert!(ald.contains(&Inst::LoadSysVal(SysVal::InstanceIndex)));

        let ipa_p =
            lower_fs(&[(0xE000u64 << 48) | (32u64 << 30) | PT | (255u64 << 8), EXIT]).unwrap();
        assert!(ipa_p.contains(&Inst::LoadAttr {
            attr: AttrId::Position(3)
        }));
        let ipa_l =
            lower_fs(&[(0xE000u64 << 48) | (36u64 << 30) | PT | (255u64 << 8), EXIT]).unwrap();
        assert!(!ipa_l.contains(&Inst::LoadAttr {
            attr: AttrId::Position(3)
        }));
        assert!(!ipa_l.iter().any(|i| matches!(i, Inst::FMul(_, _))));
        let ipa_m = lower_fs(&[
            (0xE000u64 << 48) | (1u64 << 54) | (36u64 << 30) | PT | (255u64 << 8),
            EXIT,
        ])
        .unwrap();
        assert!(ipa_m.iter().any(|i| matches!(i, Inst::FMul(_, _))));
    }

    #[test]
    fn stage2_textures_2d_masks_offsets_and_lod() {
        let texs_rg = lower_fs(&[
            (0xD000u64 << 48)
                | (1u64 << 59)
                | (1u64 << 53)
                | (1u64 << 50)
                | (8u64 << 36)
                | (255u64 << 28)
                | PT,
            EXIT,
        ])
        .unwrap();
        assert!(texs_rg.iter().any(|i| matches!(
            i,
            Inst::SampleTex2d {
                cbuf_byte_offset: 32,
                ..
            }
        )));
        assert!(
            texs_rg
                .iter()
                .any(|i| matches!(i, Inst::Vec4ExtractF32 { component: 1, .. }))
        );
        assert!(
            !texs_rg
                .iter()
                .any(|i| matches!(i, Inst::Vec4ExtractF32 { component: 0, .. }))
        );
        let texs_rgba = lower_fs(&[
            (0xD000u64 << 48)
                | (1u64 << 59)
                | (1u64 << 53)
                | (4u64 << 50)
                | (8u64 << 36)
                | (2u64 << 28)
                | PT,
            EXIT,
        ])
        .unwrap();
        assert_eq!(
            texs_rgba
                .iter()
                .filter(|i| *i == &Inst::ConstU32(0))
                .count(),
            3
        );

        let tex_mask = lower_fs(&[
            (0xC000u64 << 48) | (7u64 << 51) | (12u64 << 36) | (0x5u64 << 31) | (2u64 << 28) | PT,
            EXIT,
        ])
        .unwrap();
        assert!(tex_mask.iter().any(|i| matches!(
            i,
            Inst::SampleTex2d {
                cbuf_byte_offset: 48,
                ..
            }
        )));
        assert!(
            tex_mask
                .iter()
                .any(|i| matches!(i, Inst::Vec4ExtractF32 { component: 0, .. }))
        );
        assert!(
            !tex_mask
                .iter()
                .any(|i| matches!(i, Inst::Vec4ExtractF32 { component: 1, .. }))
        );
        assert!(
            tex_mask
                .iter()
                .any(|i| matches!(i, Inst::Vec4ExtractF32 { component: 2, .. }))
        );
        assert!(
            !tex_mask
                .iter()
                .any(|i| matches!(i, Inst::Vec4ExtractF32 { component: 3, .. }))
        );

        let tld_lod0 = lower_fs(&[
            (0x0100u64 << 48) | (3u64 << 20) | PT | (0xFu64 << 12) | 5,
            (0xDC00u64 << 48)
                | (7u64 << 51)
                | (16u64 << 36)
                | (0xAu64 << 31)
                | (2u64 << 28)
                | (5u64 << 20)
                | PT,
            EXIT,
        ])
        .unwrap();
        assert!(tld_lod0.iter().any(|i| matches!(
            i,
            Inst::FetchTex2d {
                cbuf_byte_offset: 64,
                ..
            }
        )));
        assert!(
            !tld_lod0
                .iter()
                .any(|i| matches!(i, Inst::Vec4ExtractF32 { component: 0, .. }))
        );
        assert!(
            tld_lod0
                .iter()
                .any(|i| matches!(i, Inst::Vec4ExtractF32 { component: 1, .. }))
        );
        assert!(
            tld_lod0
                .iter()
                .any(|i| matches!(i, Inst::Vec4ExtractF32 { component: 3, .. }))
        );
        let lod0_zeros = tld_lod0.iter().filter(|i| *i == &Inst::ConstU32(0)).count();
        let tld_lod1 = lower_fs(&[
            (0x0100u64 << 48) | (3u64 << 20) | PT | (0xFu64 << 12) | 5,
            (0xDC00u64 << 48)
                | (1u64 << 55)
                | (7u64 << 51)
                | (16u64 << 36)
                | (0xAu64 << 31)
                | (2u64 << 28)
                | (5u64 << 20)
                | PT,
            EXIT,
        ])
        .unwrap();
        let lod1_zeros = tld_lod1.iter().filter(|i| *i == &Inst::ConstU32(0)).count();
        assert!(lod1_zeros < lod0_zeros);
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
            (0x5C28u64 << 48) | (1u64 << 40) | PT,
            (0x5C28u64 << 48) | (1u64 << 43) | PT,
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
            (0x5CB8u64 << 48) | PT | (2u64 << 10) | (1u64 << 8),
            (0x5CB8u64 << 48) | (1u64 << 41) | PT | (2u64 << 10) | (2u64 << 8),
            (0x5CB8u64 << 48) | (1u64 << 41) | PT | (1u64 << 10) | (2u64 << 8),
            (0x5CB8u64 << 48) | (3u64 << 41) | PT | (1u64 << 10) | (2u64 << 8),
            (0x5CB0u64 << 48) | (1u64 << 47) | PT | (2u64 << 10) | (2u64 << 8),
            (0x5CB0u64 << 48) | PT | (1u64 << 10) | (2u64 << 8),
            (0x5CB0u64 << 48) | PT | (2u64 << 10) | (1u64 << 8),
            (0x38B0u64 << 48) | PT | (2u64 << 10) | (2u64 << 8),
            (0x5CA8u64 << 48) | (1u64 << 47) | PT | (2u64 << 10) | (2u64 << 8),
            (0x5CA8u64 << 48) | PT | (3u64 << 10) | (2u64 << 8),
            (0x5CA8u64 << 48) | PT | (2u64 << 10) | (3u64 << 8),
            (0x5CA8u64 << 48) | PT | (2u64 << 8),
            (0x5CA8u64 << 48) | PT | (2u64 << 10),
            (0x5CA8u64 << 48) | (1u64 << 39) | PT | (2u64 << 10) | (2u64 << 8),
            (0x5CE0u64 << 48) | (1u64 << 47) | PT | (2u64 << 10) | (2u64 << 8),
            (0x5CE0u64 << 48) | PT | (3u64 << 10) | (2u64 << 8),
            (0x5CE0u64 << 48) | PT | (2u64 << 10) | (3u64 << 8),
            (0x5CE0u64 << 48) | (1u64 << 41) | PT | (2u64 << 10) | (2u64 << 8),
            (0x5CE0u64 << 48) | (1u64 << 41) | PT | (1u64 << 10) | (2u64 << 8),
            (0x5CE0u64 << 48) | (3u64 << 41) | PT | (1u64 << 10) | (2u64 << 8),
            (0x5CE0u64 << 48) | (4u64 << 41) | PT | (2u64 << 8),
            (0x5B00u64 << 48) | (1u64 << 47) | PT,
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
            (0xD000u64 << 48) | (1u64 << 53) | PT,
            (0xD000u64 << 48) | (1u64 << 59) | (2u64 << 53) | PT,
            (0xD000u64 << 48) | (1u64 << 59) | (1u64 << 53) | (6u64 << 50) | PT,
            (0xD000u64 << 48) | (1u64 << 59) | (1u64 << 53) | (4u64 << 50) | PT | 1,
            (0xD000u64 << 48) | (1u64 << 59) | (1u64 << 53) | (4u64 << 50) | (3u64 << 28) | PT,
            (0xC000u64 << 48) | (7u64 << 51) | (4u64 << 28) | PT,
            (0xC000u64 << 48) | (7u64 << 51) | (1u64 << 35) | (2u64 << 28) | PT,
            (0xC000u64 << 48) | (7u64 << 51) | (1u64 << 50) | (2u64 << 28) | PT,
            (0xC000u64 << 48) | (2u64 << 28) | PT,
            (0xC000u64 << 48) | (1u64 << 54) | (7u64 << 51) | (2u64 << 28) | PT,
            (0xC000u64 << 48) | (1u64 << 55) | (7u64 << 51) | (2u64 << 28) | PT,
            (0xC000u64 << 48) | (1u64 << 58) | (7u64 << 51) | (2u64 << 28) | PT,
            (0xDC00u64 << 48) | (7u64 << 51) | (4u64 << 28) | PT,
            (0xDC00u64 << 48) | (1u64 << 35) | (7u64 << 51) | (2u64 << 28) | PT,
            (0xDC00u64 << 48) | (1u64 << 50) | (7u64 << 51) | (2u64 << 28) | PT,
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

        // [B1]/[B4] Stage guards in Vertex stage: IPA, TEXS, TEX (implicit LOD), S2R TID fail closed.
        let bad_vs: &[u64] = &[
            (0xE000u64 << 48) | (32u64 << 30) | PT | (255u64 << 8),
            (0xD000u64 << 48) | (1u64 << 59) | (1u64 << 53) | (4u64 << 50) | (2u64 << 28) | PT,
            (0xC000u64 << 48) | (7u64 << 51) | (0xFu64 << 31) | (2u64 << 28) | PT,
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

    fn assert_f2i_nan_safe_ir(
        insn: u64,
        is_signed: bool,
        min_bits: u32,
        max_safe_bits: u32,
        hi_bits: u32,
        sat_max_bits: u32,
    ) {
        use crate::ir::{CmpOp, IrType};
        let hdr = MaxwellHeader::parse(&MaxwellHeader::synthetic_fragment(&[], 0x0000_000F, false))
            .unwrap();
        let prog = lower_maxwell(
            &hdr,
            &pack_bundles(&[insn, EXIT]),
            &TranslateConfig::default(),
        )
        .unwrap()
        .program;
        let nodes: Vec<_> = prog.blocks.iter().flat_map(|b| b.insts.iter()).collect();
        // Never use FP unordered-not-equal NaN detection (unsafe under nnan fast-math).
        assert!(!nodes.iter().any(|n| matches!(
            n.inst,
            Inst::CmpF32 {
                op: CmpOp::Ne,
                ordered: false,
                ..
            }
        )));
        // Bit-level NaN check: (BitcastF32ToU32(src) & 0x7FFF_FFFF) > 0x7F80_0000.
        let (nan_cmp_id, abs_id, exp_id) = nodes
            .iter()
            .find_map(|n| match n.inst {
                Inst::CmpU32 {
                    op: CmpOp::Gt,
                    signed: false,
                    lhs,
                    rhs,
                } => Some((n.id, lhs, rhs)),
                _ => None,
            })
            .expect("expected unsigned CmpU32::Gt for bit-level NaN check");
        assert_eq!(
            prog.get_inst(exp_id).unwrap().inst,
            Inst::ConstU32(0x7F80_0000)
        );
        let Inst::BitAnd(raw_id, mask_id) = prog.get_inst(abs_id).unwrap().inst else {
            panic!("expected BitAnd feeding NaN compare");
        };
        assert_eq!(
            prog.get_inst(mask_id).unwrap().inst,
            Inst::ConstU32(0x7FFF_FFFF)
        );
        let Inst::BitcastF32ToU32(src_id) = prog.get_inst(raw_id).unwrap().inst else {
            panic!("expected BitcastF32ToU32 feeding NaN mask");
        };
        // NaN guard replaces NaN with 0.0 BEFORE FP modifiers/rounding.
        let (nan_sel_id, nan_zero, nan_pass) = nodes
            .iter()
            .find_map(|n| match n.inst {
                Inst::Select {
                    cond,
                    if_true,
                    if_false,
                    ty: IrType::F32,
                } if cond == nan_cmp_id => Some((n.id, if_true, if_false)),
                _ => None,
            })
            .expect("expected F32 Select conditioned on bit-level NaN check");
        assert_eq!(prog.get_inst(nan_zero).unwrap().inst, Inst::ConstF32(0));
        assert_eq!(nan_pass, src_id);
        let safe_id = nodes
            .iter()
            .find_map(|n| match n.inst {
                Inst::FRoundEven(arg) if arg == nan_sel_id => Some(n.id),
                _ => None,
            })
            .expect("expected FRoundEven consuming NaN-sanitized input");
        let (fmax_id, lo_id) = nodes
            .iter()
            .find_map(|n| match n.inst {
                Inst::FMax(a, b) if a == safe_id => Some((n.id, b)),
                _ => None,
            })
            .expect("expected FMax(safe, min_val)");
        assert_eq!(prog.get_inst(lo_id).unwrap().inst, Inst::ConstF32(min_bits));
        let (fmin_id, max_safe_id) = nodes
            .iter()
            .find_map(|n| match n.inst {
                Inst::FMin(a, b) if a == fmax_id => Some((n.id, b)),
                _ => None,
            })
            .expect("expected FMin(clamped_lo, max_safe)");
        assert_eq!(
            prog.get_inst(max_safe_id).unwrap().inst,
            Inst::ConstF32(max_safe_bits)
        );
        let conv_id = nodes
            .iter()
            .find_map(|n| match n.inst {
                Inst::ConvertFToS(arg) if is_signed && arg == fmin_id => Some(n.id),
                Inst::ConvertFToU(arg) if !is_signed && arg == fmin_id => Some(n.id),
                _ => None,
            })
            .expect("expected ConvertFToS/U consuming clamped safe value");
        // ge_hi MUST compare `safe` (never an unguarded pre-NaN-check value) against hi_bound.
        let (ge_hi_id, hi_id) = nodes
            .iter()
            .find_map(|n| match n.inst {
                Inst::CmpF32 {
                    op: CmpOp::Ge,
                    ordered: true,
                    lhs,
                    rhs,
                } if lhs == safe_id => Some((n.id, rhs)),
                _ => None,
            })
            .expect("expected CmpF32::Ge comparing `safe` against hi_bound");
        assert_eq!(prog.get_inst(hi_id).unwrap().inst, Inst::ConstF32(hi_bits));
        let sat_id = nodes
            .iter()
            .find_map(|n| match n.inst {
                Inst::Select {
                    cond,
                    if_true,
                    if_false,
                    ty: IrType::U32,
                } if cond == ge_hi_id && if_false == conv_id => Some(if_true),
                _ => None,
            })
            .expect("expected saturation Select choosing sat_max vs conv");
        assert_eq!(
            prog.get_inst(sat_id).unwrap().inst,
            Inst::ConstU32(sat_max_bits)
        );
    }

    #[test]
    fn stage2_f2i_nan_inf_out_of_range_saturation_ir() {
        use crate::ir::{CmpOp, IrType};
        // Signed F2I.S32.F32: bit-level NaN->0.0, clamp [-2^31, 0x4EFF_FFFF], ConvertFToS, safe >= 2^31 -> 0x7FFF_FFFF.
        let signed_f2i = (0x5CB0u64 << 48) | (1u64 << 12) | (2u64 << 10) | (2u64 << 8) | PT;
        assert_f2i_nan_safe_ir(
            signed_f2i,
            true,
            0xCF00_0000,
            0x4EFF_FFFF,
            0x4F00_0000,
            0x7FFF_FFFF,
        );

        // Unsigned F2I.U32.F32: bit-level NaN->0.0, clamp [0.0, 0x4F7F_FFFF], ConvertFToU, safe >= 2^32 -> 0xFFFF_FFFF.
        let unsigned_f2i = (0x5CB0u64 << 48) | (2u64 << 10) | (2u64 << 8) | PT;
        assert_f2i_nan_safe_ir(
            unsigned_f2i,
            false,
            0x0000_0000,
            0x4F7F_FFFF,
            0x4F80_0000,
            0xFFFF_FFFF,
        );

        // F2I with NEG modifier sanitizes NaN BEFORE FNeg/FTrunc so no FP op observes NaN.
        let hdr = MaxwellHeader::parse(&MaxwellHeader::synthetic_fragment(&[], 0x0000_000F, false))
            .unwrap();
        let prog = lower_maxwell(
            &hdr,
            &pack_bundles(&[0x5cb0_2180_0007_1a00u64, EXIT]),
            &TranslateConfig::default(),
        )
        .unwrap()
        .program;
        let nodes: Vec<_> = prog.blocks.iter().flat_map(|b| b.insts.iter()).collect();
        let nan_cmp = nodes
            .iter()
            .find(|n| {
                matches!(
                    n.inst,
                    Inst::CmpU32 {
                        op: CmpOp::Gt,
                        signed: false,
                        ..
                    }
                )
            })
            .unwrap();
        let nan_sel = nodes
            .iter()
            .find(|n| {
                matches!(
                    n.inst,
                    Inst::Select {
                        cond,
                        ty: IrType::F32,
                        ..
                    } if cond == nan_cmp.id
                )
            })
            .unwrap();
        let fneg = nodes
            .iter()
            .find(|n| matches!(n.inst, Inst::FNeg(arg) if arg == nan_sel.id))
            .expect("expected FNeg consuming NaN-sanitized float");
        let safe = nodes
            .iter()
            .find(|n| matches!(n.inst, Inst::FTrunc(arg) if arg == fneg.id))
            .expect("expected FTrunc consuming FNeg(non_nan)");
        assert!(nodes.iter().any(|n| matches!(
            n.inst,
            Inst::CmpF32 {
                op: CmpOp::Ge,
                ordered: true,
                lhs,
                ..
            } if lhs == safe.id
        )));
    }

    #[test]
    fn stage2_f2i_ftz_flushes_subnormals_before_rounding() {
        use crate::ir::{CmpOp, IrType};
        let base_f2i = (0x5CB0u64 << 48) | (2u64 << 10) | (2u64 << 8) | PT;
        let no_ftz = lower_fs(&[base_f2i, EXIT]).unwrap();
        assert!(
            !no_ftz
                .iter()
                .any(|i| matches!(i, Inst::ConstU32(0x0080_0000)))
        );
        // Without FTZ only the NaN bit-mask emits BitAnd; no subnormal CmpU32::Lt is emitted.
        assert_eq!(
            no_ftz
                .iter()
                .filter(|i| matches!(i, Inst::BitAnd(_, _)))
                .count(),
            1
        );
        assert!(!no_ftz.iter().any(|i| matches!(
            i,
            Inst::CmpU32 {
                op: CmpOp::Lt,
                signed: false,
                ..
            }
        )));

        let ftz_f2i = base_f2i | (1u64 << 44);
        let with_ftz = lower_fs(&[ftz_f2i, EXIT]).unwrap();
        let bitcast_pos = with_ftz
            .iter()
            .position(|i| matches!(i, Inst::BitcastF32ToU32(_)))
            .expect("expected BitcastF32ToU32 for F2I.FTZ");
        let bitand_pos = with_ftz
            .iter()
            .position(|i| matches!(i, Inst::BitAnd(_, _)))
            .expect("expected BitAnd(0x7FFF_FFFF) for F2I.FTZ");
        let cmp_pos = with_ftz
            .iter()
            .position(|i| {
                matches!(
                    i,
                    Inst::CmpU32 {
                        op: CmpOp::Lt,
                        signed: false,
                        ..
                    }
                )
            })
            .expect("expected unsigned CmpU32::Lt for F2I.FTZ");
        let round_pos = with_ftz
            .iter()
            .position(|i| matches!(i, Inst::FRoundEven(_)))
            .expect("expected FRoundEven");
        assert_eq!(
            with_ftz
                .iter()
                .filter(|i| matches!(i, Inst::BitAnd(_, _)))
                .count(),
            2
        );
        assert!(
            with_ftz
                .iter()
                .any(|i| matches!(i, Inst::ConstU32(0x7FFF_FFFF)))
        );
        assert!(
            with_ftz
                .iter()
                .any(|i| matches!(i, Inst::ConstU32(0x0080_0000)))
        );
        assert!(bitcast_pos < bitand_pos);
        assert!(bitand_pos < cmp_pos);
        assert!(cmp_pos < round_pos);
        // Select flushing subnormal to 0.0 must precede rounding.
        assert!(with_ftz[cmp_pos..round_pos].iter().any(|i| matches!(
            i,
            Inst::Select {
                ty: IrType::F32,
                ..
            }
        )));
    }

    #[test]
    fn stage2_bfe_bfi_ub_free_clamping_ir() {
        use crate::ir::CmpOp;
        // Signed BFE: extracts offset/count via BitAnd(0xFF)/ShrU(8), clamps offset<=31 and
        // count<=32-safe_offset, replicates sign bit when offset>=32, returns 0 when count==0.
        let signed_bfe = (0x5C00u64 << 48) | (1u64 << 48) | PT | (1u64 << 8) | (2u64 << 20);
        let si = lower_fs(&[signed_bfe, EXIT]).unwrap();
        assert!(si.iter().any(|i| matches!(i, Inst::ConstU32(0xFF))));
        assert!(si.iter().any(|i| matches!(i, Inst::ConstU32(31))));
        assert!(si.iter().any(|i| matches!(i, Inst::ConstU32(32))));
        assert!(si.iter().any(|i| matches!(i, Inst::BitAnd(_, _))));
        assert!(si.iter().any(|i| matches!(i, Inst::ShrU(_, _))));
        assert!(si.iter().any(|i| matches!(i, Inst::ISub(_, _))));
        assert!(si.iter().any(|i| matches!(i, Inst::UMin(_, _))));
        assert!(si.iter().any(|i| matches!(
            i,
            Inst::CmpU32 {
                op: CmpOp::Ge,
                signed: false,
                ..
            }
        )));
        assert!(si.iter().any(|i| matches!(
            i,
            Inst::CmpU32 {
                op: CmpOp::Lt,
                signed: true,
                ..
            }
        )));
        assert!(si.iter().any(|i| matches!(i, Inst::ConstU32(0xFFFF_FFFF))));
        assert!(
            si.iter()
                .any(|i| matches!(i, Inst::BitFieldExtract { signed: true, .. }))
        );

        // Unsigned BFE: no signed Lt check, offset>=32 selects 0.
        let unsigned_bfe = (0x5C00u64 << 48) | PT | (1u64 << 8) | (2u64 << 20);
        let ui = lower_fs(&[unsigned_bfe, EXIT]).unwrap();
        assert!(!ui.iter().any(|i| matches!(
            i,
            Inst::CmpU32 {
                op: CmpOp::Lt,
                signed: true,
                ..
            }
        )));
        assert!(
            ui.iter()
                .any(|i| matches!(i, Inst::BitFieldExtract { signed: false, .. }))
        );
        assert!(!ui.iter().any(|i| matches!(i, Inst::BitReverse(_))));

        // BFE.BREV (bit 40 = 1): emits BitReverse(base) before BitFieldExtract (unsigned & signed).
        let brev_u = (0x5C00u64 << 48) | (1u64 << 40) | PT | (1u64 << 8) | (2u64 << 20);
        let bu = lower_fs(&[brev_u, EXIT]).unwrap();
        assert!(bu.iter().any(|i| matches!(i, Inst::BitReverse(_))));
        assert!(
            bu.iter()
                .any(|i| matches!(i, Inst::BitFieldExtract { signed: false, .. }))
        );
        let brev_s = brev_u | (1u64 << 48);
        let bs = lower_fs(&[brev_s, EXIT]).unwrap();
        assert!(bs.iter().any(|i| matches!(i, Inst::BitReverse(_))));
        assert!(
            bs.iter()
                .any(|i| matches!(i, Inst::BitFieldExtract { signed: true, .. }))
        );

        // BFI: clamps offset<=31 before 32-safe_offset so offset=33 never wraps; offset>=32 selects base.
        let bfi = (0x5BF0u64 << 48) | PT | (1u64 << 8) | (2u64 << 20) | (3u64 << 39);
        let bi = lower_fs(&[bfi, EXIT]).unwrap();
        assert!(bi.iter().any(|i| matches!(i, Inst::ConstU32(0xFF))));
        assert!(bi.iter().any(|i| matches!(i, Inst::ConstU32(31))));
        assert!(bi.iter().any(|i| matches!(i, Inst::ConstU32(32))));
        assert!(bi.iter().any(|i| matches!(i, Inst::ISub(_, _))));
        assert!(bi.iter().any(|i| matches!(i, Inst::UMin(_, _))));
        assert!(bi.iter().any(|i| matches!(i, Inst::BitFieldInsert { .. })));
        assert!(bi.iter().any(|i| matches!(i, Inst::Select { .. })));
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

        // ISET fail-closed: x (bit 43), cc (bit 47), bop=3.
        for bad in [
            iset_cbuf | (1u64 << 43),
            iset_cbuf | (1u64 << 47),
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

        assert!(matches!(
            lower_fs(&[isc_reg | (1u64 << 47), EXIT]),
            Err(ShaderError::UnsupportedFeature { .. })
        ));
        assert!(matches!(
            lower_fs(&[isc_32i | (1u64 << 52), EXIT]),
            Err(ShaderError::UnsupportedFeature { .. })
        ));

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

        for bit in [52u32, 53, 54] {
            assert!(matches!(
                lower_fs(&[iadd_base | (1u64 << bit), EXIT]),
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

        for bit in [52u32, 57] {
            assert!(matches!(
                lower_fs(&[lop_base | (1u64 << bit), EXIT]),
                Err(ShaderError::UnsupportedFeature { .. })
            ));
        }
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
    fn stage2_tlds_variants_and_fail_closed() {
        // TLDS encoding 2 (coord=(src_a, src_b), lod=0, RG_LUT with dest_b=255, swizzle=4 -> R|G).
        let tlds_enc2_rg = (0xD200u64 << 48)
            | (1u64 << 59) // F32
            | (2u64 << 53) // encoding 2
            | (4u64 << 50) // RG_LUT[4] = R|G
            | (6u64 << 36) // cbuf_offset = 24
            | (255u64 << 28) // dest_b = RZ -> RG_LUT
            | (2u64 << 20)
            | PT
            | (1u64 << 8);
        let t2 = lower_fs(&[tlds_enc2_rg, EXIT]).unwrap();
        assert!(t2.iter().any(|i| matches!(
            i,
            Inst::FetchTex2d {
                cbuf_byte_offset: 24,
                ..
            }
        )));
        assert_eq!(
            t2.iter()
                .filter(|i| matches!(i, Inst::Vec4ExtractF32 { .. }))
                .count(),
            2
        );

        // Real amberlith TLDS encoding 2 words (RGBA_LUT, cbuf_offset 0x1A4*4=1680 and 4*4=16)
        // plus TLDS encoding 5 (aligned even src_a=2, lod=src_b).
        let amb1 = lower_fs(&[0xda50_1a40_2017_0000u64, EXIT]).unwrap();
        assert!(amb1.iter().any(|i| matches!(
            i,
            Inst::FetchTex2d {
                cbuf_byte_offset: 1680,
                ..
            }
        )));
        assert_eq!(
            amb1.iter()
                .filter(|i| matches!(i, Inst::Vec4ExtractF32 { .. }))
                .count(),
            4
        );
        let amb2 = lower_fs(&[0xda50_0040_0087_0802u64, EXIT]).unwrap();
        assert!(amb2.iter().any(|i| matches!(
            i,
            Inst::FetchTex2d {
                cbuf_byte_offset: 16,
                ..
            }
        )));
        let tlds_enc5 = (0xD200u64 << 48)
            | (1u64 << 59)
            | (5u64 << 53)
            | (4u64 << 50)
            | (3u64 << 36)
            | (2u64 << 28)
            | (5u64 << 20)
            | PT
            | (2u64 << 8);
        let t5 = lower_fs(&[tlds_enc5, EXIT]).unwrap();
        assert!(t5.iter().any(|i| matches!(
            i,
            Inst::FetchTex2d {
                cbuf_byte_offset: 12,
                ..
            }
        )));

        // TLDS fail-closed: F16 (bit 59=0), unaligned src_a in enc 5, bad encoding (4=aoffi), bad RGBA swizzle (6).
        for bad in [
            tlds_enc2_rg & !(1u64 << 59),                         // F16
            (tlds_enc5 & !(0xFFu64 << 8)) | (1u64 << 8),          // enc 5 odd src_a=1
            (0xD200u64 << 48) | (1u64 << 59) | (4u64 << 53) | PT, // enc 4 (aoffi)
            (0xD200u64 << 48) | (1u64 << 59) | (2u64 << 53) | (6u64 << 50) | PT, // bad RGBA swizzle
        ] {
            assert!(matches!(
                lower_fs(&[bad, EXIT]),
                Err(ShaderError::UnsupportedFeature { .. })
            ));
        }
    }

    #[test]
    fn stage2_txd_txq_variants_and_fail_closed() {
        // TXD 2D with mask=0xB (R, G, A -> 3 extracts), cbuf_offset=5 -> byte_offset=20.
        // Load 4 distinct f32 constants into R4..R7 (ds/dx=1.0, ds/dy=2.0, dt/dx=3.0, dt/dy=4.0)
        // and verify Maxwell SM_53 interleaved Jacobian mapping: dPdx=(R4,R6), dPdy=(R5,R7).
        let mov32i = |dst: u64, bits: u32| {
            (0x0100u64 << 48) | (u64::from(bits) << 20) | PT | (0xFu64 << 12) | dst
        };
        let txd_2d = (0xDE00u64 << 48)
            | (7u64 << 51) // sparse_pred = PT
            | (5u64 << 36) // cbuf_offset = 20
            | (0xBu64 << 31)
            | (2u64 << 28) // 2D
            | (4u64 << 20)
            | PT
            | (2u64 << 8);
        let nodes = lower_fs_nodes(&[
            mov32i(4, 1.0f32.to_bits()),
            mov32i(5, 2.0f32.to_bits()),
            mov32i(6, 3.0f32.to_bits()),
            mov32i(7, 4.0f32.to_bits()),
            txd_2d,
            EXIT,
        ]);
        let resolve_f32_bits = |id: crate::ir::ValueId| -> u32 {
            let mut cur = id;
            loop {
                let (_, inst) = nodes.iter().find(|(nid, _)| *nid == cur).unwrap();
                match inst {
                    Inst::ConstF32(bits) | Inst::ConstU32(bits) => return *bits,
                    Inst::BitcastU32ToF32(src) | Inst::BitcastF32ToU32(src) => cur = *src,
                    other => panic!("unexpected gradient source inst: {other:?}"),
                }
            }
        };
        let grad_ids = nodes
            .iter()
            .find_map(|(_, i)| match *i {
                Inst::SampleTex2dGrad {
                    cbuf_byte_offset: 20,
                    ddx_x,
                    ddx_y,
                    ddy_x,
                    ddy_y,
                    ..
                } => Some([ddx_x, ddx_y, ddy_x, ddy_y]),
                _ => None,
            })
            .expect("expected SampleTex2dGrad at cbuf_byte_offset 20");
        assert_eq!(
            grad_ids.map(resolve_f32_bits),
            [
                1.0f32.to_bits(),
                3.0f32.to_bits(),
                2.0f32.to_bits(),
                4.0f32.to_bits(),
            ]
        );
        assert_eq!(
            nodes
                .iter()
                .filter(|(_, i)| matches!(i, Inst::Vec4ExtractF32 { .. }))
                .count(),
            3
        );
        for bad in [
            txd_2d | (1u64 << 50),                   // lc
            txd_2d | (1u64 << 35),                   // aoffi
            (txd_2d & !(7u64 << 28)) | (4u64 << 28), // 3D
            txd_2d & !(7u64 << 51),                  // sparse_pred != 7
        ] {
            assert!(matches!(
                lower_fs(&[bad, EXIT]),
                Err(ShaderError::UnsupportedFeature { .. })
            ));
        }

        // TXQ Dimension mode (mode=1, mask=0xF: width, height, depth=0, levels), cbuf_offset=7 -> byte_offset=28.
        let txq_dim =
            (0xDF48u64 << 48) | (7u64 << 36) | (0xFu64 << 31) | (1u64 << 22) | PT | (1u64 << 8);
        let tq = lower_fs(&[txq_dim, EXIT]).unwrap();
        assert!(tq.iter().any(|i| matches!(
            i,
            Inst::QueryTex2dSize {
                cbuf_byte_offset: 28,
                component: 0,
                ..
            }
        )));
        assert!(tq.iter().any(|i| matches!(
            i,
            Inst::QueryTex2dSize {
                cbuf_byte_offset: 28,
                component: 1,
                ..
            }
        )));
        assert_eq!(
            tq.iter()
                .filter(|i| matches!(
                    i,
                    Inst::QueryTex2dLevels {
                        cbuf_binding: None,
                        cbuf_byte_offset: 28,
                    }
                ))
                .count(),
            1
        );
        // TXQ partial mask (0x1 = width only) must NOT emit height or levels queries.
        let txq_w = (txq_dim & !(0xFu64 << 31)) | (1u64 << 31);
        let tqw = lower_fs(&[txq_w, EXIT]).unwrap();
        assert!(tqw.iter().any(|i| matches!(
            i,
            Inst::QueryTex2dSize {
                cbuf_byte_offset: 28,
                component: 0,
                ..
            }
        )));
        assert!(!tqw.iter().any(|i| matches!(
            i,
            Inst::QueryTex2dSize { component: 1, .. } | Inst::QueryTex2dLevels { .. }
        )));
        // TXQ non-Dimension mode (mode=2 TextureType) fails closed.
        assert!(matches!(
            lower_fs(&[(txq_dim & !(7u64 << 22)) | (2u64 << 22), EXIT]),
            Err(ShaderError::UnsupportedFeature { .. })
        ));
    }

    #[test]
    fn stage2_i2f_widths_selectors_and_directed_rounding() {
        // I2F S8 selector=3 + abs -> BitFieldExtract(offset=24, count=8, signed=true) + SmallAbs(0xFFFF_FF80) + ConvertSToF.
        let i2f_s8 = (0x5CB8u64 << 48)
            | (1u64 << 49) // abs
            | (3u64 << 41) // selector 3
            | (1u64 << 39) // RM (exact for 8-bit -> no FindUMsb)
            | PT
            | (1u64 << 13) // signed
            | (2u64 << 8); // F32 dest, U8 src
        let s8 = lower_fs(&[i2f_s8, EXIT]).unwrap();
        assert!(s8.contains(&Inst::ConstU32(24)));
        assert!(s8.contains(&Inst::ConstU32(8)));
        assert!(s8.contains(&Inst::ConstU32(0xFFFF_FF80)));
        assert!(
            s8.iter()
                .any(|i| matches!(i, Inst::BitFieldExtract { signed: true, .. }))
        );
        assert!(s8.iter().any(|i| matches!(i, Inst::ConvertSToF(_))));
        assert!(!s8.iter().any(|i| matches!(i, Inst::FindUMsb(_))));

        // I2F S8 selector=3 without abs -> no SAbs emitted (signed=true, abs=false).
        let s8_no_abs = lower_fs(&[i2f_s8 & !(1u64 << 49), EXIT]).unwrap();
        assert!(!s8_no_abs.iter().any(|i| matches!(i, Inst::SAbs(_))));

        // I2F S16 selector=2 + abs -> BitFieldExtract(offset=16, count=16, signed=true) + SmallAbs(0xFFFF_8000).
        let i2f_s16 = (0x5CB8u64 << 48)
            | (1u64 << 49)
            | (2u64 << 41)
            | PT
            | (1u64 << 13)
            | (1u64 << 10)
            | (2u64 << 8);
        let s16 = lower_fs(&[i2f_s16, EXIT]).unwrap();
        assert!(s16.contains(&Inst::ConstU32(16)));
        assert!(s16.contains(&Inst::ConstU32(0xFFFF_8000)));
        assert!(s16.iter().any(|i| matches!(i, Inst::SAbs(_))));

        // I2F U16 selector=0 (unsigned, no SAbs) -> ConvertUToF.
        let unsigned_16 = (0x5CB8u64 << 48) | PT | (1u64 << 10) | (2u64 << 8);
        let u16_ir = lower_fs(&[unsigned_16, EXIT]).unwrap();
        assert!(
            u16_ir
                .iter()
                .any(|i| matches!(i, Inst::BitFieldExtract { signed: false, .. }))
        );
        assert!(u16_ir.iter().any(|i| matches!(i, Inst::ConvertUToF(_))));
        assert!(!u16_ir.iter().any(|i| matches!(i, Inst::SAbs(_))));

        // I2F U32 directed rounding: RM(1) & RZ(3) emit FindUMsb with 1 IAdd (exp+127), RP(2) emits 2 IAdds (exp+127 & bits+inc).
        let base_u32 = (0x5CB8u64 << 48) | PT | (2u64 << 10) | (2u64 << 8);
        let u_neg_inf = lower_fs(&[base_u32 | (1u64 << 39), EXIT]).unwrap();
        assert!(u_neg_inf.iter().any(|i| matches!(i, Inst::FindUMsb(_))));
        assert_eq!(
            u_neg_inf
                .iter()
                .filter(|i| matches!(i, Inst::IAdd(_, _)))
                .count(),
            1
        );
        assert!(!u_neg_inf.contains(&Inst::ConstU32(0x8000_0000)));

        let u_pos_inf = lower_fs(&[base_u32 | (2u64 << 39), EXIT]).unwrap();
        assert_eq!(
            u_pos_inf
                .iter()
                .filter(|i| matches!(i, Inst::IAdd(_, _)))
                .count(),
            2
        );
        assert!(
            u_pos_inf
                .iter()
                .any(|i| matches!(i, Inst::LogicalAnd(_, _)))
        );

        let u_trunc = lower_fs(&[base_u32 | (3u64 << 39), EXIT]).unwrap();
        assert_eq!(
            u_trunc
                .iter()
                .filter(|i| matches!(i, Inst::IAdd(_, _)))
                .count(),
            1
        );

        // I2F S32 directed rounding: RM(1) & RP(2) emit sign bit 0x8000_0000 + 2 IAdds; RP emits LogicalNot(!is_neg).
        let signed_32 = base_u32 | (1u64 << 13);
        let s_neg_inf = lower_fs(&[signed_32 | (1u64 << 39), EXIT]).unwrap();
        assert!(s_neg_inf.contains(&Inst::ConstU32(0x8000_0000)));
        assert_eq!(
            s_neg_inf
                .iter()
                .filter(|i| matches!(i, Inst::IAdd(_, _)))
                .count(),
            2
        );
        assert!(!s_neg_inf.iter().any(|i| matches!(i, Inst::LogicalNot(_))));

        let s_pos_inf = lower_fs(&[signed_32 | (2u64 << 39), EXIT]).unwrap();
        assert!(s_pos_inf.iter().any(|i| matches!(i, Inst::LogicalNot(_))));
        assert_eq!(
            s_pos_inf
                .iter()
                .filter(|i| matches!(i, Inst::IAdd(_, _)))
                .count(),
            2
        );
    }

    #[test]
    fn stage2_i2i_widths_sat_and_f2f_ftz() {
        use crate::ir::IrType;
        // I2I U8->U16 (non-SAT, selector=2): extracts 8 bits at offset 16, truncates to 16 bits.
        let i2i_u8_u16 = (0x5CE0u64 << 48) | (2u64 << 41) | PT | (1u64 << 8);
        let r1 = lower_fs(&[i2i_u8_u16, EXIT]).unwrap();
        assert!(r1.contains(&Inst::ConstU32(8)));
        assert!(r1.contains(&Inst::ConstU32(16)));
        assert_eq!(
            r1.iter()
                .filter(|i| matches!(i, Inst::BitFieldExtract { signed: false, .. }))
                .count(),
            2
        );

        // I2I U8->U16 (non-SAT, selector=3): boundary selector 3 extracts bits 24..32.
        let i2i_u8_sel3 = (0x5CE0u64 << 48) | (3u64 << 41) | PT | (1u64 << 8);
        let r_sel3 = lower_fs(&[i2i_u8_sel3, EXIT]).unwrap();
        assert!(r_sel3.contains(&Inst::ConstU32(24)));

        // I2I S16->U8 with SAT (src_signed=1, dst_signed=0): SMax(0, val) + UMax/UMin(0..0xFF).
        let i2i_s16_u8_sat = (0x5CE0u64 << 48)
            | (1u64 << 50) // sat
            | (2u64 << 41) // selector 2
            | PT
            | (1u64 << 13) // src_signed
            | (1u64 << 10); // src=16, dst=8
        let r2 = lower_fs(&[i2i_s16_u8_sat, EXIT]).unwrap();
        assert!(r2.contains(&Inst::ConstU32(0xFF)));
        assert!(r2.iter().any(|i| matches!(i, Inst::SMax(_, _))));
        assert!(r2.iter().any(|i| matches!(i, Inst::UMin(_, _))));

        // I2I S32->S8 SAT (0xFFFF_FF80..0x7F), S32->S16 SAT (0xFFFF_8000..0x7FFF), S32->S32 SAT (0x8000_0000..0x7FFF_FFFF).
        let s32_sat =
            (0x5CE0u64 << 48) | (1u64 << 50) | PT | (1u64 << 13) | (1u64 << 12) | (2u64 << 10);
        let sat_s8 = lower_fs(&[s32_sat, EXIT]).unwrap();
        assert!(sat_s8.contains(&Inst::ConstU32(0xFFFF_FF80)));
        assert!(sat_s8.contains(&Inst::ConstU32(0x7F)));
        assert!(sat_s8.iter().any(|i| matches!(i, Inst::SMin(_, _))));

        let sat_s16 = lower_fs(&[s32_sat | (1u64 << 8), EXIT]).unwrap();
        assert!(sat_s16.contains(&Inst::ConstU32(0xFFFF_8000)));
        assert!(sat_s16.contains(&Inst::ConstU32(0x7FFF)));

        let sat_s32 = lower_fs(&[s32_sat | (2u64 << 8), EXIT]).unwrap();
        assert!(sat_s32.contains(&Inst::ConstU32(0x8000_0000)));
        assert!(sat_s32.contains(&Inst::ConstU32(0x7FFF_FFFF)));

        // I2I U32->U16 SAT (0..0xFFFF) and U32->U32 SAT (0..u32::MAX) and U32->S8 SAT (0..0x7F, UClamp).
        let u32_sat = (0x5CE0u64 << 48) | (1u64 << 50) | PT | (2u64 << 10);
        let clamp_u16 = lower_fs(&[u32_sat | (1u64 << 8), EXIT]).unwrap();
        assert!(clamp_u16.contains(&Inst::ConstU32(0xFFFF)));
        assert!(
            !clamp_u16
                .iter()
                .any(|i| matches!(i, Inst::SMax(_, _) | Inst::SMin(_, _)))
        );

        let clamp_u32 = lower_fs(&[u32_sat | (2u64 << 8), EXIT]).unwrap();
        assert!(clamp_u32.contains(&Inst::ConstU32(u32::MAX)));

        let sat_u2s8 = lower_fs(&[u32_sat | (1u64 << 12), EXIT]).unwrap();
        assert!(sat_u2s8.contains(&Inst::ConstU32(0x7F)));
        assert!(!sat_u2s8.contains(&Inst::ConstU32(0xFFFF_FF80)));

        let sat_u2s16 = lower_fs(&[u32_sat | (1u64 << 12) | (1u64 << 8), EXIT]).unwrap();
        assert!(sat_u2s16.contains(&Inst::ConstU32(0x7FFF)));
        assert!(!sat_u2s16.contains(&Inst::ConstU32(0xFFFF_8000)));

        let sat_u2s32 = lower_fs(&[u32_sat | (1u64 << 12) | (2u64 << 8), EXIT]).unwrap();
        assert!(sat_u2s32.contains(&Inst::ConstU32(0x7FFF_FFFF)));
        assert!(!sat_u2s32.contains(&Inst::ConstU32(0x8000_0000)));

        // I2I non-SAT 32->8 truncates with count=8.
        let trunc_8 = lower_fs(&[(0x5CE0u64 << 48) | PT | (2u64 << 10), EXIT]).unwrap();
        assert!(trunc_8.contains(&Inst::ConstU32(8)));
        assert!(
            trunc_8
                .iter()
                .any(|i| matches!(i, Inst::BitFieldExtract { signed: false, .. }))
        );

        // F2F with FTZ (bit 44 = 1) flushes subnormal before rounding, while FTZ = 0 does not.
        let f2f_base = (0x5CA8u64 << 48) | (8u64 << 39) | PT | (2u64 << 10) | (2u64 << 8);
        let f2f_no_ftz = lower_fs(&[f2f_base, EXIT]).unwrap();
        assert!(!f2f_no_ftz.iter().any(|i| matches!(
            i,
            Inst::Select {
                ty: IrType::F32,
                ..
            }
        )));
        let f2f_ftz = lower_fs(&[f2f_base | (1u64 << 44), EXIT]).unwrap();
        assert!(f2f_ftz.contains(&Inst::ConstU32(0x0080_0000)));
        assert!(f2f_ftz.iter().any(|i| matches!(
            i,
            Inst::Select {
                ty: IrType::F32,
                ..
            }
        )));
    }

    #[test]
    fn stage2_bindless_textures_2d_and_fail_closed() {
        // LDC.32 Rd, c[0x0][byte_off] (base = RZ = 255, size = 4 = 32-bit).
        let ldc_u32 = |rd: u64, byte_off: u64| -> u64 {
            (0xEF90u64 << 48) | (4u64 << 48) | ((byte_off & 0xFFFF) << 20) | PT | (255u64 << 8) | rd
        };
        // MOV32I Rd, imm32 (lane mask 0xF in bits [15:12]).
        let mov32i = |rd: u64, imm: u32| -> u64 {
            (0x0100u64 << 48) | (u64::from(imm) << 20) | PT | (0xFu64 << 12) | rd
        };

        // 1. TEX_b: handle in R4 (loaded via LDC c[0][0x20] = 32), coords in R2..R3, dest R0..R3.
        let tex_b = (0xDE80u64 << 48)
            | (7u64 << 51) // sparse_pred = PT
            | (0xFu64 << 31) // RGBA mask
            | (2u64 << 28) // 2D
            | (4u64 << 20) // meta_reg = R4 (handle)
            | PT
            | (2u64 << 8); // coord_reg = R2
        let tb = lower_fs(&[ldc_u32(4, 0x20), tex_b, EXIT]).unwrap();
        assert!(tb.iter().any(|i| matches!(
            i,
            Inst::SampleTex2d {
                cbuf_byte_offset: 0x20,
                ..
            }
        )));
        // TEX_b fail-closed: aoffi (bit 36), blod (bits 39:37), lc (bit 40), untraceable handle.
        assert!(matches!(
            lower_fs(&[ldc_u32(4, 0x20), tex_b | (1u64 << 36), EXIT]),
            Err(ShaderError::UnsupportedFeature { .. })
        ));
        assert!(matches!(
            lower_fs(&[ldc_u32(4, 0x20), tex_b | (1u64 << 37), EXIT]),
            Err(ShaderError::UnsupportedFeature { .. })
        ));
        assert!(matches!(
            lower_fs(&[ldc_u32(4, 0x20), tex_b | (1u64 << 40), EXIT]),
            Err(ShaderError::UnsupportedFeature { .. })
        ));
        assert!(matches!(
            lower_fs(&[mov32i(4, 0x1234), tex_b, EXIT]),
            Err(ShaderError::UnsupportedFeature { .. })
        ));

        let lower_fs_prog = |insns: &[u64]| {
            let hdr =
                MaxwellHeader::parse(&MaxwellHeader::synthetic_fragment(&[], 0x0000_000F, false))
                    .unwrap();
            lower_maxwell(&hdr, &pack_bundles(insns), &TranslateConfig::default())
                .unwrap()
                .program
        };

        // 2. TLD_b with has_lod=1: handle in R4 (cbuf 0x28), lod in R5 (const 3), coords in R2..R3.
        let fetch_b = (0xDD00u64 << 48)
            | (1u64 << 55) // has_lod
            | (7u64 << 51) // sparse_pred = PT
            | (0xFu64 << 31)
            | (2u64 << 28) // 2D
            | (4u64 << 20) // meta_reg = R4 (handle), R5 (lod)
            | PT
            | (2u64 << 8); // coord_reg = R2
        let lb_prog = lower_fs_prog(&[ldc_u32(4, 0x28), mov32i(5, 3), fetch_b, EXIT]);
        let fetch = lb_prog.blocks[0]
            .insts
            .iter()
            .find_map(|n| match n.inst {
                Inst::FetchTex2d {
                    cbuf_byte_offset,
                    lod,
                    ..
                } => Some((cbuf_byte_offset, lod)),
                _ => None,
            })
            .unwrap();
        assert_eq!(fetch.0, 0x28);
        assert_eq!(lb_prog.get_inst(fetch.1).unwrap().inst, Inst::ConstU32(3));
        // TLD_b untraceable handle fails closed.
        assert!(matches!(
            lower_fs(&[mov32i(4, 0x99), fetch_b, EXIT]),
            Err(ShaderError::UnsupportedFeature { .. })
        ));

        // 3. TXD_b: handle in R2 (cbuf 0x30), coords in R3..R4, derivs in R8..R11.
        let grad_b = (0xDE40u64 << 48)
            | (7u64 << 51) // sparse_pred = PT
            | (0xFu64 << 31)
            | (2u64 << 28) // 2D
            | (8u64 << 20) // deriv_reg = R8
            | PT
            | (2u64 << 8); // base_reg = R2 (handle), R3..R4 (coords)
        let db_prog = lower_fs_prog(&[
            ldc_u32(2, 0x30),
            mov32i(3, 0.25f32.to_bits()),
            mov32i(4, 0.75f32.to_bits()),
            grad_b,
            EXIT,
        ]);
        let grad = db_prog.blocks[0]
            .insts
            .iter()
            .find_map(|n| match n.inst {
                Inst::SampleTex2dGrad {
                    cbuf_byte_offset,
                    coord_u,
                    coord_v,
                    ..
                } => Some((cbuf_byte_offset, coord_u, coord_v)),
                _ => None,
            })
            .unwrap();
        assert_eq!(grad.0, 0x30);
        // coord_u comes from R3 (0.25), coord_v comes from R4 (0.75), NOT R2 (handle).
        let bitcast_src = |id| match db_prog.get_inst(id).unwrap().inst {
            Inst::BitcastU32ToF32(src) => db_prog.get_inst(src).unwrap().inst.clone(),
            ref other => other.clone(),
        };
        assert_eq!(bitcast_src(grad.1), Inst::ConstU32(0.25f32.to_bits()));
        assert_eq!(bitcast_src(grad.2), Inst::ConstU32(0.75f32.to_bits()));
        // TXD_b untraceable handle fails closed.
        assert!(matches!(
            lower_fs(&[mov32i(2, 0x55), grad_b, EXIT]),
            Err(ShaderError::UnsupportedFeature { .. })
        ));

        // 4. TXQ_b: handle in R2 (cbuf 0x38), lod in R3 (const 2), Dimension mode, mask 0b1011.
        let query_b = (0xDF50u64 << 48)
            | (0b1011u64 << 31)
            | (1u64 << 22) // Dimension
            | PT
            | (2u64 << 8); // src_reg = R2 (handle), R3 (lod)
        let qb_prog = lower_fs_prog(&[ldc_u32(2, 0x38), mov32i(3, 2), query_b, EXIT]);
        let q_size = qb_prog.blocks[0]
            .insts
            .iter()
            .find_map(|n| match n.inst {
                Inst::QueryTex2dSize {
                    cbuf_binding: Some(0),
                    cbuf_byte_offset,
                    lod,
                    component: 0,
                } => Some((cbuf_byte_offset, lod)),
                _ => None,
            })
            .unwrap();
        assert_eq!(q_size.0, 0x38);
        assert_eq!(qb_prog.get_inst(q_size.1).unwrap().inst, Inst::ConstU32(2));
        assert!(qb_prog.blocks[0].insts.iter().any(|n| matches!(
            n.inst,
            Inst::QueryTex2dLevels {
                cbuf_binding: Some(0),
                cbuf_byte_offset: 0x38,
            }
        )));
        // TXQ_b untraceable handle fails closed.
        assert!(matches!(
            lower_fs(&[mov32i(2, 0x77), query_b, EXIT]),
            Err(ShaderError::UnsupportedFeature { .. })
        ));
    }

    #[test]
    fn stage2_i2f_neg_preserves_signed_int_min() {
        use crate::ir::IrType;
        // S8 neg=1, abs=0 -> checks 0xFFFF_FF80 and selects val vs FNeg(val).
        let i2f_s8_neg = (0x5CB8u64 << 48) | (1u64 << 45) | PT | (1u64 << 13) | (2u64 << 8);
        let r_s8 = lower_fs(&[i2f_s8_neg, EXIT]).unwrap();
        assert!(r_s8.contains(&Inst::ConstU32(0xFFFF_FF80)));
        assert!(r_s8.iter().any(|i| matches!(i, Inst::FNeg(_))));
        assert!(r_s8.iter().any(|i| matches!(
            i,
            Inst::Select {
                ty: IrType::F32,
                ..
            }
        )));

        // S16 neg=1, abs=0 -> checks 0xFFFF_8000 and selects val vs FNeg(val).
        let i2f_s16_neg =
            (0x5CB8u64 << 48) | (1u64 << 45) | PT | (1u64 << 13) | (1u64 << 10) | (2u64 << 8);
        let r_s16 = lower_fs(&[i2f_s16_neg, EXIT]).unwrap();
        assert!(r_s16.contains(&Inst::ConstU32(0xFFFF_8000)));
        assert!(r_s16.iter().any(|i| matches!(
            i,
            Inst::Select {
                ty: IrType::F32,
                ..
            }
        )));

        // S32 neg=1, abs=0 -> checks 0x8000_0000 and selects val vs FNeg(val).
        let i2f_s32_neg =
            (0x5CB8u64 << 48) | (1u64 << 45) | PT | (1u64 << 13) | (2u64 << 10) | (2u64 << 8);
        let r_s32 = lower_fs(&[i2f_s32_neg, EXIT]).unwrap();
        assert!(r_s32.contains(&Inst::ConstU32(0x8000_0000)));
        assert!(r_s32.iter().any(|i| matches!(
            i,
            Inst::Select {
                ty: IrType::F32,
                ..
            }
        )));

        // S32 neg=1, abs=1 -> NO INT_MIN Select (just SAbs + ConvertSToF + FNeg).
        let r_s32_abs_neg = lower_fs(&[i2f_s32_neg | (1u64 << 49), EXIT]).unwrap();
        assert!(r_s32_abs_neg.iter().any(|i| matches!(i, Inst::FNeg(_))));
        assert!(!r_s32_abs_neg.iter().any(|i| matches!(
            i,
            Inst::Select {
                ty: IrType::F32,
                ..
            }
        )));

        // U32 neg=1, abs=0 (unsigned) -> NO INT_MIN Select (just ConvertUToF + FNeg).
        let unsigned_32_neg = (0x5CB8u64 << 48) | (1u64 << 45) | PT | (2u64 << 10) | (2u64 << 8);
        let r_u32_neg = lower_fs(&[unsigned_32_neg, EXIT]).unwrap();
        assert!(r_u32_neg.iter().any(|i| matches!(i, Inst::FNeg(_))));
        assert!(!r_u32_neg.iter().any(|i| matches!(
            i,
            Inst::Select {
                ty: IrType::F32,
                ..
            }
        )));

        // Directed rounding with NEG flips RM(1) <-> RP(2) while keeping RZ(3) unchanged:
        // S32 RM + NEG -> converts as RP (emits LogicalNot(!is_neg)); S32 RP + NEG -> converts as RM (no LogicalNot).
        let s32_floor_neg = lower_fs(&[i2f_s32_neg | (1u64 << 39), EXIT]).unwrap();
        assert!(
            s32_floor_neg
                .iter()
                .any(|i| matches!(i, Inst::LogicalNot(_)))
        );
        let s32_ceil_neg = lower_fs(&[i2f_s32_neg | (2u64 << 39), EXIT]).unwrap();
        assert!(
            !s32_ceil_neg
                .iter()
                .any(|i| matches!(i, Inst::LogicalNot(_)))
        );
        // U32 RZ + NEG keeps RZ (1 IAdd for exp+127, no increment).
        let u32_rz_neg = lower_fs(&[unsigned_32_neg | (3u64 << 39), EXIT]).unwrap();
        assert_eq!(
            u32_rz_neg
                .iter()
                .filter(|i| matches!(i, Inst::IAdd(_, _)))
                .count(),
            1
        );
    }

    #[test]
    fn stage2_bindless_strict_origin_and_cbuf_bank_disambiguation() {
        use crate::ir::pass::{IrPassBudget, collect_resources};
        // LDC.32 Rd, c[bank][byte_off] (base = RZ = 255, size = 4 = 32-bit, bank = bits [40:36]).
        let ldc_bank = |rd: u64, bank: u64, byte_off: u64| -> u64 {
            (0xEF90u64 << 48)
                | (4u64 << 48)
                | ((bank & 0x1F) << 36)
                | ((byte_off & 0xFFFF) << 20)
                | PT
                | (255u64 << 8)
                | rd
        };
        // SEL Rd, Ra, Rb, P0 (opcode 0x5CA0, pred P0 in [41:39]).
        let sel_reg = |rd: u64, ra: u64, rb: u64| -> u64 {
            (0x5CA0u64 << 48) | (rb << 20) | PT | (ra << 8) | rd
        };
        let tex_b_r4 = (0xDE80u64 << 48)
            | (7u64 << 51)
            | (0xFu64 << 31)
            | (2u64 << 28)
            | (4u64 << 20)
            | PT
            | (2u64 << 8);

        // Divergent Select offsets (c[0][0x10] vs c[0][0x20]) -> fail closed.
        assert!(matches!(
            lower_fs(&[
                ldc_bank(5, 0, 0x10),
                ldc_bank(6, 0, 0x20),
                sel_reg(4, 5, 6),
                tex_b_r4,
                EXIT,
            ]),
            Err(ShaderError::UnsupportedFeature { .. })
        ));
        // Divergent Select banks (c[0][0x10] vs c[2][0x10]) -> fail closed.
        assert!(matches!(
            lower_fs(&[
                ldc_bank(5, 0, 0x10),
                ldc_bank(6, 2, 0x10),
                sel_reg(4, 5, 6),
                tex_b_r4,
                EXIT,
            ]),
            Err(ShaderError::UnsupportedFeature { .. })
        ));
        // Identical Select (c[2][0x10] vs c[2][0x10]) -> succeeds with cbuf_binding: Some(2)!
        let ok_ir = lower_fs(&[
            ldc_bank(5, 2, 0x10),
            ldc_bank(6, 2, 0x10),
            sel_reg(4, 5, 6),
            tex_b_r4,
            EXIT,
        ])
        .unwrap();
        assert!(ok_ir.iter().any(|i| matches!(
            i,
            Inst::SampleTex2d {
                cbuf_binding: Some(2),
                cbuf_byte_offset: 0x10,
                ..
            }
        )));

        // Bound TEX at 0x10 (cbuf_offset word = 4) alongside bindless TEX_b from c[2][0x10] ->
        // collect_resources emits TWO distinct Texture2dBindings: None and Some(2)!
        let bound_tex = (0xC000u64 << 48)
            | (7u64 << 51)
            | (4u64 << 36)
            | (0xFu64 << 31)
            | (2u64 << 28)
            | PT
            | (2u64 << 8);
        let hdr =
            MaxwellHeader::parse(&MaxwellHeader::synthetic_fragment(&[], 0x000F, false)).unwrap();
        let mut prog = lower_maxwell(
            &hdr,
            &pack_bundles(&[ldc_bank(4, 2, 0x10), bound_tex, tex_b_r4, EXIT]),
            &TranslateConfig::default(),
        )
        .unwrap()
        .program;
        collect_resources(&mut prog, &mut IrPassBudget::new(256)).unwrap();
        assert_eq!(prog.resources.textures_2d.len(), 2);
        assert_eq!(prog.resources.textures_2d[0].cbuf_binding, None);
        assert_eq!(prog.resources.textures_2d[0].cbuf_byte_offset, 0x10);
        assert_eq!(prog.resources.textures_2d[1].cbuf_binding, Some(2));
        assert_eq!(prog.resources.textures_2d[1].cbuf_byte_offset, 0x10);
        assert_ne!(
            prog.resources.textures_2d[0].binding,
            prog.resources.textures_2d[1].binding
        );
    }

    #[test]
    fn stage2_f2f_f16_pack_unpack_and_fail_closed() {
        // F2F.F32.F16 reg (selector = 0 -> high = false, selector = 1 -> high = true).
        let f16_to_f32_lo = (0x5CA8u64 << 48) | PT | (1u64 << 10) | (2u64 << 8);
        let lo = lower_fs(&[f16_to_f32_lo, EXIT]).unwrap();
        assert!(
            lo.iter()
                .any(|i| matches!(i, Inst::UnpackHalf2x16 { high: false, .. }))
        );
        let hi = lower_fs(&[f16_to_f32_lo | (1u64 << 41), EXIT]).unwrap();
        assert!(
            hi.iter()
                .any(|i| matches!(i, Inst::UnpackHalf2x16 { high: true, .. }))
        );

        // F2F.F32.F16 cbuf (selector = 0 -> high = false, selector = 1 -> high = true) and imm (0x3C00 = 1.0h, high = false).
        let f16_cbuf_lo = (0x4CA8u64 << 48) | PT | (1u64 << 10) | (2u64 << 8);
        let cb_lo = lower_fs(&[f16_cbuf_lo, EXIT]).unwrap();
        assert!(cb_lo.iter().any(|i| matches!(i, Inst::LoadCbuf { .. })));
        assert!(
            cb_lo
                .iter()
                .any(|i| matches!(i, Inst::UnpackHalf2x16 { high: false, .. }))
        );
        let cb = lower_fs(&[f16_cbuf_lo | (1u64 << 41), EXIT]).unwrap();
        assert!(
            cb.iter()
                .any(|i| matches!(i, Inst::UnpackHalf2x16 { high: true, .. }))
        );
        // F2F.F32.F32 reg reads register (not imm20) when reg holds a non-zero value.
        let mov_r1 =
            (0x0100u64 << 48) | (u64::from(1.0f32.to_bits()) << 20) | PT | (0xFu64 << 12) | 1;
        let f32_reg = (0x5CA8u64 << 48) | (1u64 << 20) | PT | (2u64 << 10) | (2u64 << 8);
        let f32_r = lower_fs(&[mov_r1, f32_reg, EXIT]).unwrap();
        assert!(!f32_r.contains(&Inst::ConstF32(1u32 << 12)));
        let f16_imm = (0x38A8u64 << 48) | (0x3C00u64 << 20) | PT | (1u64 << 10) | (2u64 << 8);
        let im = lower_fs(&[f16_imm, EXIT]).unwrap();
        assert!(im.contains(&Inst::ConstU32(0x3C00)));
        assert!(
            im.iter()
                .any(|i| matches!(i, Inst::UnpackHalf2x16 { high: false, .. }))
        );
        // F2F.F32.F16 imm with sign bit 56 fails closed.
        assert!(matches!(
            lower_fs(&[f16_imm | (1u64 << 56), EXIT]),
            Err(ShaderError::UnsupportedFeature { .. })
        ));

        // F2F.F16.F32 reg -> PackHalf2x16; directed rounding (!= 0) and bit 42 fail closed.
        let f32_to_f16 = (0x5CA8u64 << 48) | PT | (2u64 << 10) | (1u64 << 8);
        let pk = lower_fs(&[f32_to_f16, EXIT]).unwrap();
        assert!(pk.iter().any(|i| matches!(i, Inst::PackHalf2x16(_, _))));
        assert!(matches!(
            lower_fs(&[f32_to_f16 | (1u64 << 39), EXIT]),
            Err(ShaderError::UnsupportedFeature { .. })
        ));
        assert!(matches!(
            lower_fs(&[f32_to_f16 | (1u64 << 42), EXIT]),
            Err(ShaderError::UnsupportedFeature {
                detail: "F2F cross-width integer rounding (bit 42) not supported",
                ..
            })
        ));
        // F2F.F32.F16 reg with bit 42 (integer rounding) fails closed (D-W17-1).
        assert!(matches!(
            lower_fs(&[f16_to_f32_lo | (1u64 << 42), EXIT]),
            Err(ShaderError::UnsupportedFeature {
                detail: "F2F cross-width integer rounding (bit 42) not supported",
                ..
            })
        ));

        // F2F.F16.F16 reg with ROUND -> UnpackHalf2x16 + FRoundEven + PackHalf2x16.
        let f16_to_f16_rnd = (0x5CA8u64 << 48) | (8u64 << 39) | PT | (1u64 << 10) | (1u64 << 8);
        let hh = lower_fs(&[f16_to_f16_rnd, EXIT]).unwrap();
        assert!(hh.iter().any(|i| matches!(i, Inst::UnpackHalf2x16 { .. })));
        assert!(hh.iter().any(|i| matches!(i, Inst::FRoundEven(_))));
        assert!(hh.iter().any(|i| matches!(i, Inst::PackHalf2x16(_, _))));
    }
}
