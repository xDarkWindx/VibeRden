//! Maxwell `SM_53` Stage 2 SASS lowering: math/bitfield/conversions, `S2R`, and 2D textures.
//!
//! Bitfields verified against `Vibeden/src/shader_recompiler/frontend/maxwell/translate/impl/`.

use crate::contract::ShaderError;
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
        let op_a = self.apply_fp_mods(src_a, ((raw >> 46) & 1) != 0, ((raw >> 48) & 1) != 0);
        let op_b = self.apply_fp_mods(src_b, ((raw >> 49) & 1) != 0, ((raw >> 45) & 1) != 0);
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
        if ((raw >> 40) & 1) != 0 || ((raw >> 47) & 1) != 0 {
            return Err(ShaderError::UnsupportedFeature {
                offset,
                detail: "BFE BREV/CC not supported",
            });
        }
        let dest = reg_field(raw, 0);
        let base = self.read_u32(reg_field(raw, 8));
        let is_signed = ((raw >> 48) & 1) != 0;
        let c0 = self.const_u32(0);
        let c8 = self.const_u32(8);
        let bit_off = self.emit(
            Some(IrType::U32),
            Inst::BitFieldExtract {
                base: pack,
                offset: c0,
                count: c8,
                signed: false,
            },
        );
        let count = self.emit(
            Some(IrType::U32),
            Inst::BitFieldExtract {
                base: pack,
                offset: c8,
                count: c8,
                signed: false,
            },
        );
        let extracted = self.emit(
            Some(IrType::U32),
            Inst::BitFieldExtract {
                base,
                offset: bit_off,
                count,
                signed: is_signed,
            },
        );
        let zero_count = self.emit(
            Some(IrType::U1),
            Inst::CmpU32 {
                op: CmpOp::Eq,
                signed: false,
                lhs: count,
                rhs: c0,
            },
        );
        let res = self.emit(
            Some(IrType::U32),
            Inst::Select {
                cond: zero_count,
                if_true: c0,
                if_false: extracted,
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
        let c0 = self.const_u32(0);
        let c8 = self.const_u32(8);
        let c32 = self.const_u32(32);
        let bit_off = self.emit(
            Some(IrType::U32),
            Inst::BitFieldExtract {
                base: pack,
                offset: c0,
                count: c8,
                signed: false,
            },
        );
        let raw_count = self.emit(
            Some(IrType::U32),
            Inst::BitFieldExtract {
                base: pack,
                offset: c8,
                count: c8,
                signed: false,
            },
        );
        let exceed_off = self.emit(
            Some(IrType::U1),
            Inst::CmpU32 {
                op: CmpOp::Ge,
                signed: false,
                lhs: bit_off,
                rhs: c32,
            },
        );
        let remaining = self.emit(Some(IrType::U32), Inst::ISub(c32, bit_off));
        let safe_count = self.emit(Some(IrType::U32), Inst::UMin(raw_count, remaining));
        let inserted = self.emit(
            Some(IrType::U32),
            Inst::BitFieldInsert {
                base,
                insert,
                offset: bit_off,
                count: safe_count,
            },
        );
        let res = self.emit(
            Some(IrType::U32),
            Inst::Select {
                cond: exceed_off,
                if_true: base,
                if_false: inserted,
                ty: IrType::U32,
            },
        );
        self.write_u32(dest, res, guard);
        Ok(())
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
        let selector = (raw >> 41) & 3;
        if ((raw >> 47) & 1) != 0 || float_fmt != 2 || int_fmt != 2 || selector != 0 {
            return Err(ShaderError::UnsupportedFeature {
                offset,
                detail: "I2F CC, non-32-bit width, or non-zero selector not supported",
            });
        }
        let dest = reg_field(raw, 0);
        let is_signed = ((raw >> 13) & 1) != 0;
        let abs = ((raw >> 49) & 1) != 0;
        let neg = ((raw >> 45) & 1) != 0;
        if abs && is_signed {
            src = self.emit(Some(IrType::U32), Inst::SAbs(src));
        }
        let mut val = if is_signed {
            self.emit(Some(IrType::F32), Inst::ConvertSToF(src))
        } else {
            self.emit(Some(IrType::F32), Inst::ConvertUToF(src))
        };
        if neg {
            val = self.emit(Some(IrType::F32), Inst::FNeg(val));
        }
        self.write_f32(dest, val, guard);
        Ok(())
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
        let abs = ((raw >> 45) & 1) != 0;
        let neg = ((raw >> 49) & 1) != 0;
        let op_a = self.apply_fp_mods(src, abs, neg);
        let rounded = match (raw >> 39) & 3 {
            0 => self.emit(Some(IrType::F32), Inst::FRoundEven(op_a)),
            1 => self.emit(Some(IrType::F32), Inst::FFloor(op_a)),
            2 => self.emit(Some(IrType::F32), Inst::FCeil(op_a)),
            _ => self.emit(Some(IrType::F32), Inst::FTrunc(op_a)),
        };
        let res = if is_signed {
            self.emit(Some(IrType::U32), Inst::ConvertFToS(rounded))
        } else {
            self.emit(Some(IrType::U32), Inst::ConvertFToU(rounded))
        };
        self.write_u32(dest, res, guard);
        Ok(())
    }

    pub(super) fn lower_f2f(
        &mut self,
        raw: u64,
        src: ValueId,
        guard: Option<ValueId>,
        offset: u32,
    ) -> Result<(), ShaderError> {
        let dst_size = (raw >> 8) & 3;
        let src_size = (raw >> 10) & 3;
        if ((raw >> 47) & 1) != 0 || dst_size != 2 || src_size != 2 {
            return Err(ShaderError::UnsupportedFeature {
                offset,
                detail: "F2F CC or non-32-bit width not supported",
            });
        }
        let dest = reg_field(raw, 0);
        let abs = ((raw >> 49) & 1) != 0;
        let neg = ((raw >> 45) & 1) != 0;
        let sat = ((raw >> 50) & 1) != 0;
        let input = self.apply_fp_mods(src, abs, neg);
        let rounding_op = ((raw >> 39) & 0x0F) & 0x0B;
        let mut res = match rounding_op {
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
        };
        if sat {
            res = self.apply_fp_sat(res);
        }
        self.write_f32(dest, res, guard);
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
        if ((raw >> 47) & 1) != 0
            || ((raw >> 50) & 1) != 0
            || dst_fmt != 2
            || src_fmt != 2
            || selector != 0
        {
            return Err(ShaderError::UnsupportedFeature {
                offset,
                detail: "I2I CC, SAT, non-32-bit width, or non-zero selector not supported",
            });
        }
        let dest = reg_field(raw, 0);
        if ((raw >> 49) & 1) != 0 {
            val = self.emit(Some(IrType::U32), Inst::SAbs(val));
        }
        if ((raw >> 45) & 1) != 0 {
            let zero = self.const_u32(0);
            val = self.emit(Some(IrType::U32), Inst::ISub(zero, val));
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
            33 => SysVal::LocalInvocationId(0),
            34 => SysVal::LocalInvocationId(1),
            35 => SysVal::LocalInvocationId(2),
            37 => SysVal::WorkgroupId(0),
            38 => SysVal::WorkgroupId(1),
            39 => SysVal::WorkgroupId(2),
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

    pub(super) fn lower_texs(
        &mut self,
        raw: u64,
        guard: Option<ValueId>,
        offset: u32,
    ) -> Result<(), ShaderError> {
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
                cbuf_byte_offset,
                coord_u,
                coord_v,
            },
        );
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
                            detail: "unaligned TEXS dest_reg_a",
                        });
                    }
                    dest_a.saturating_add(1)
                }
                2 => dest_b,
                _ => {
                    if !dest_b.is_multiple_of(2) {
                        return Err(ShaderError::UnsupportedFeature {
                            offset,
                            detail: "unaligned TEXS dest_reg_b",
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

    pub(super) fn lower_tex(
        &mut self,
        raw: u64,
        guard: Option<ValueId>,
        offset: u32,
    ) -> Result<(), ShaderError> {
        let tex_type = (raw >> 28) & 7;
        let dc = ((raw >> 50) & 1) != 0;
        let sparse_pred = (raw >> 51) & 7;
        let aoffi = ((raw >> 54) & 1) != 0;
        let blod = (raw >> 55) & 7;
        let lc = ((raw >> 58) & 1) != 0;
        if tex_type != 2 || dc || sparse_pred != 7 || aoffi || blod != 0 || lc {
            return Err(ShaderError::UnsupportedFeature {
                offset,
                detail: "TEX only supports 2D non-shadow implicit-LOD without offset/clamp/sparse",
            });
        }
        let cbuf_byte_offset = u32::try_from((raw >> 36) & 0x1FFF)
            .unwrap_or(0)
            .saturating_mul(4);
        let coord_reg = reg_field(raw, 8);
        let coord_u = self.read_f32(coord_reg);
        let coord_v = self.read_f32(coord_reg.saturating_add(1));
        let sample = self.emit(
            Some(IrType::Vec4F32),
            Inst::SampleTex2d {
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
        let cbuf_byte_offset = u32::try_from((raw >> 36) & 0x1FFF)
            .unwrap_or(0)
            .saturating_mul(4);
        let coord_reg = reg_field(raw, 8);
        let coord_x = self.read_u32(coord_reg);
        let coord_y = self.read_u32(coord_reg.saturating_add(1));
        let lod = if has_lod {
            self.read_u32(reg_field(raw, 20))
        } else {
            self.const_u32(0)
        };
        let sample = self.emit(
            Some(IrType::Vec4F32),
            Inst::FetchTex2d {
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
                let s = self.read_imm20_u32(raw);
                self.lower_shf(raw, s, false, guard, off)?;
            }
            MaxwellOpcode::ShfRReg => {
                let s = self.read_u32(reg_field(raw, 20));
                self.lower_shf(raw, s, true, guard, off)?;
            }
            MaxwellOpcode::ShfRImm => {
                let s = self.read_imm20_u32(raw);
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
            _ => {}
        }
        Ok(())
    }
}
