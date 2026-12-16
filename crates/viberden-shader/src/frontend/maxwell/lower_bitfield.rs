//! Maxwell `SM_53` shift, bitfield, and `XMAD` lowering (`SHL`, `SHR`, `SHF`, `BFE`, `BFI`, `XMAD`).
//!
//! Bitfields verified against `Vibeden/src/shader_recompiler/frontend/maxwell/translate/impl/`.

use crate::contract::ShaderError;
use crate::frontend::maxwell::decode::MaxwellOpcode;
use crate::frontend::maxwell::lower::{LowerCtx, PRED_PT, reg_field};
use crate::ir::{CmpOp, Inst, IrType, ValueId};

impl LowerCtx<'_> {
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
        if ((raw >> 47) & 1) != 0 || ((raw >> 43) & 1) != 0 {
            return Err(ShaderError::UnsupportedFeature {
                offset,
                detail: "SHR CC/XMODE not supported",
            });
        }
        let dest = reg_field(raw, 0);
        let mut base = self.read_u32(reg_field(raw, 8));
        if ((raw >> 40) & 1) != 0 {
            base = self.emit(Some(IrType::U32), Inst::BitReverse(base));
        }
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

    pub(super) fn read_shf_imm6(&mut self, raw: u64, offset: u32) -> Result<ValueId, ShaderError> {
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

    fn extract_video_operand(
        &mut self,
        value: ValueId,
        width: u64,
        selector: u32,
        signed: bool,
    ) -> ValueId {
        match width {
            0 | 1 => {
                let off = self.const_u32(selector.saturating_mul(8));
                let cnt = self.const_u32(8);
                self.emit(
                    Some(IrType::U32),
                    Inst::BitFieldExtract {
                        base: value,
                        offset: off,
                        count: cnt,
                        signed,
                    },
                )
            }
            2 => {
                let off = self.const_u32(selector.saturating_mul(16));
                let cnt = self.const_u32(16);
                self.emit(
                    Some(IrType::U32),
                    Inst::BitFieldExtract {
                        base: value,
                        offset: off,
                        count: cnt,
                        signed,
                    },
                )
            }
            _ => value,
        }
    }

    pub(super) fn lower_vmad(
        &mut self,
        raw: u64,
        guard: Option<ValueId>,
        offset: u32,
    ) -> Result<(), ShaderError> {
        if ((raw >> 47) & 1) != 0
            || ((raw >> 55) & 1) != 0
            || ((raw >> 51) & 3) != 0
            || ((raw >> 53) & 1) != 0
            || ((raw >> 54) & 1) != 0
        {
            return Err(ShaderError::UnsupportedFeature {
                offset,
                detail: "VMAD CC/SAT/SCALE/NEG not supported",
            });
        }
        let is_b_reg = ((raw >> 50) & 1) != 0;
        let src_a = self.read_u32(reg_field(raw, 8));
        let src_b = if is_b_reg {
            self.read_u32(reg_field(raw, 20))
        } else {
            self.const_u32(u32::try_from((raw >> 20) & 0xFFFF).unwrap_or(0))
        };
        let src_c = self.read_u32(reg_field(raw, 39));
        let a_width = (raw >> 37) & 3;
        let b_width = if is_b_reg { (raw >> 29) & 3 } else { 2 };
        let a_sel = u32::try_from((raw >> 36) & 3).unwrap_or(0);
        let b_sel = if is_b_reg {
            u32::try_from((raw >> 28) & 3).unwrap_or(0)
        } else {
            0
        };
        let a_signed = ((raw >> 48) & 1) != 0;
        let b_signed = ((raw >> 49) & 1) != 0;
        let op_a = self.extract_video_operand(src_a, a_width, a_sel, a_signed);
        let op_b = self.extract_video_operand(src_b, b_width, b_sel, b_signed);
        let prod = self.emit(Some(IrType::U32), Inst::IMul(op_a, op_b));
        let res = self.emit(Some(IrType::U32), Inst::IAdd(prod, src_c));
        self.write_u32(reg_field(raw, 0), res, guard);
        Ok(())
    }

    pub(super) fn lower_vmnmx(
        &mut self,
        raw: u64,
        guard: Option<ValueId>,
        offset: u32,
    ) -> Result<(), ShaderError> {
        if ((raw >> 47) & 1) != 0 || ((raw >> 55) & 1) != 0 {
            return Err(ShaderError::UnsupportedFeature {
                offset,
                detail: "VMNMX CC/SAT not supported",
            });
        }
        let op = (raw >> 51) & 7;
        if op != 5 && op != 6 {
            return Err(ShaderError::UnsupportedFeature {
                offset,
                detail: "VMNMX only supports MIN/MAX op",
            });
        }
        let is_b_reg = ((raw >> 50) & 1) != 0;
        let src_a = self.read_u32(reg_field(raw, 8));
        let src_b = if is_b_reg {
            self.read_u32(reg_field(raw, 20))
        } else {
            self.const_u32(u32::try_from((raw >> 20) & 0xFFFF).unwrap_or(0))
        };
        let src_c = self.read_u32(reg_field(raw, 39));
        let a_width = (raw >> 37) & 3;
        let b_width = if is_b_reg { (raw >> 29) & 3 } else { 2 };
        let a_sel = u32::try_from((raw >> 36) & 3).unwrap_or(0);
        let b_sel = if is_b_reg {
            u32::try_from((raw >> 28) & 3).unwrap_or(0)
        } else {
            0
        };
        let a_signed = ((raw >> 48) & 1) != 0;
        let b_signed = ((raw >> 49) & 1) != 0;
        let op_a = self.extract_video_operand(src_a, a_width, a_sel, a_signed);
        let op_b = self.extract_video_operand(src_b, b_width, b_sel, b_signed);
        let mx = ((raw >> 56) & 1) != 0;
        let lhs = match (mx, b_signed) {
            (true, true) => self.emit(Some(IrType::U32), Inst::SMax(op_a, op_b)),
            (true, false) => self.emit(Some(IrType::U32), Inst::UMax(op_a, op_b)),
            (false, true) => self.emit(Some(IrType::U32), Inst::SMin(op_a, op_b)),
            (false, false) => self.emit(Some(IrType::U32), Inst::UMin(op_a, op_b)),
        };
        let dest_signed = ((raw >> 54) & 1) != 0;
        let res = match (op, dest_signed) {
            (5, true) => self.emit(Some(IrType::U32), Inst::SMin(lhs, src_c)),
            (5, false) => self.emit(Some(IrType::U32), Inst::UMin(lhs, src_c)),
            (6, true) => self.emit(Some(IrType::U32), Inst::SMax(lhs, src_c)),
            _ => self.emit(Some(IrType::U32), Inst::UMax(lhs, src_c)),
        };
        self.write_u32(reg_field(raw, 0), res, guard);
        Ok(())
    }

    pub(super) fn lower_vsetp(
        &mut self,
        raw: u64,
        guard: Option<ValueId>,
        offset: u32,
    ) -> Result<(), ShaderError> {
        let is_b_reg = ((raw >> 50) & 1) != 0;
        let src_a = self.read_u32(reg_field(raw, 8));
        let src_b = if is_b_reg {
            self.read_u32(reg_field(raw, 20))
        } else {
            self.const_u32(u32::try_from((raw >> 20) & 0xFFFF).unwrap_or(0))
        };
        let a_width = (raw >> 37) & 3;
        let b_width = if is_b_reg { (raw >> 29) & 3 } else { 2 };
        let a_sel = u32::try_from((raw >> 36) & 3).unwrap_or(0);
        let b_sel = if is_b_reg {
            u32::try_from((raw >> 28) & 3).unwrap_or(0)
        } else {
            0
        };
        let a_signed = ((raw >> 48) & 1) != 0;
        let b_signed = ((raw >> 49) & 1) != 0;
        let op_a = self.extract_video_operand(src_a, a_width, a_sel, a_signed);
        let op_b = self.extract_video_operand(src_b, b_width, b_sel, b_signed);
        let cmp_raw = (raw >> 43) & 0x13;
        let cmp_val = match cmp_raw {
            0 => self.const_bool(false),
            1 => self.emit(
                Some(IrType::U1),
                Inst::CmpU32 {
                    op: CmpOp::Lt,
                    signed: b_signed,
                    lhs: op_a,
                    rhs: op_b,
                },
            ),
            2 => self.emit(
                Some(IrType::U1),
                Inst::CmpU32 {
                    op: CmpOp::Eq,
                    signed: b_signed,
                    lhs: op_a,
                    rhs: op_b,
                },
            ),
            3 => self.emit(
                Some(IrType::U1),
                Inst::CmpU32 {
                    op: CmpOp::Le,
                    signed: b_signed,
                    lhs: op_a,
                    rhs: op_b,
                },
            ),
            16 => self.emit(
                Some(IrType::U1),
                Inst::CmpU32 {
                    op: CmpOp::Gt,
                    signed: b_signed,
                    lhs: op_a,
                    rhs: op_b,
                },
            ),
            17 => self.emit(
                Some(IrType::U1),
                Inst::CmpU32 {
                    op: CmpOp::Ne,
                    signed: b_signed,
                    lhs: op_a,
                    rhs: op_b,
                },
            ),
            18 => self.emit(
                Some(IrType::U1),
                Inst::CmpU32 {
                    op: CmpOp::Ge,
                    signed: b_signed,
                    lhs: op_a,
                    rhs: op_b,
                },
            ),
            19 => self.const_bool(true),
            _ => {
                return Err(ShaderError::UnsupportedFeature {
                    offset,
                    detail: "unsupported VSETP compare op",
                });
            }
        };
        let not_cmp = self.emit(Some(IrType::U1), Inst::LogicalNot(cmp_val));
        let bop = (raw >> 45) & 3;
        let pred_idx = u8::try_from((raw >> 39) & 7).unwrap_or(PRED_PT);
        let neg_pred = ((raw >> 42) & 1) != 0;
        let pred_b = self.read_pred(pred_idx, neg_pred);
        let res_a = self.combine_pred(cmp_val, pred_b, bop, offset)?;
        let res_b = self.combine_pred(not_cmp, pred_b, bop, offset)?;
        let dest_b = u8::try_from(raw & 7).unwrap_or(PRED_PT);
        let dest_a = u8::try_from((raw >> 3) & 7).unwrap_or(PRED_PT);
        self.write_pred(dest_a, res_a, guard);
        self.write_pred(dest_b, res_b, guard);
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use crate::contract::{ShaderError, TranslateConfig};
    use crate::frontend::maxwell::{lower_maxwell, pack_bundles};
    use crate::header::{MaxwellHeader, PixelImap};
    use crate::ir::{CmpOp, Inst};

    const PT: u64 = 7 << 16;
    const EXIT: u64 = (0xE300u64 << 48) | PT | 0x0F;

    fn lower_fs(insns: &[u64]) -> Result<Vec<Inst>, ShaderError> {
        let hdr = MaxwellHeader::parse(&MaxwellHeader::synthetic_fragment(
            &[(0, [PixelImap::Perspective; 4])],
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
    fn shr_brev_xmode_and_vmad_vmnmx_vsetp() {
        let shr_brev = (0x5C28u64 << 48) | (1u64 << 40) | (2u64 << 20) | PT | (1u64 << 8);
        let vmad_imm =
            (0x5F00u64 << 48) | (3u64 << 39) | (2u64 << 37) | (5u64 << 20) | PT | (1u64 << 8);
        let vmnmx_min = (0x3A00u64 << 48)
            | (5u64 << 51)
            | (3u64 << 39)
            | (2u64 << 37)
            | (4u64 << 20)
            | PT
            | (1u64 << 8);
        let vsetp_eq = (0x50F0u64 << 48)
            | (2u64 << 43)
            | (7u64 << 39)
            | (2u64 << 37)
            | (4u64 << 20)
            | PT
            | (1u64 << 8)
            | 0x0F;
        let ir = lower_fs(&[shr_brev, vmad_imm, vmnmx_min, vsetp_eq, EXIT]).unwrap();
        assert!(ir.iter().any(|i| matches!(i, Inst::BitReverse(_))));
        assert!(ir.iter().any(|i| matches!(i, Inst::IMul(_, _))));
        assert!(ir.iter().any(|i| matches!(i, Inst::UMin(_, _))));
        assert!(
            ir.iter()
                .any(|i| matches!(i, Inst::CmpU32 { op: CmpOp::Eq, .. }))
        );
        assert!(matches!(
            lower_fs(&[shr_brev | (1u64 << 43), EXIT]),
            Err(ShaderError::UnsupportedFeature { .. })
        ));
    }

    #[test]
    fn vsetp_bop_and_or_xor_do_not_collide_with_cmp() {
        // cmp_raw = 2 (Eq at bits [47,44:43]); bop = 0 (.AND), 1 (.OR), 2 (.XOR) at bits [46:45].
        let base = (0x50F0u64 << 48)
            | (2u64 << 43)
            | (7u64 << 39)
            | (2u64 << 37)
            | (4u64 << 20)
            | PT
            | (1u64 << 8)
            | 0x0F;
        let ir_and = lower_fs(&[base, EXIT]).unwrap();
        let ir_or = lower_fs(&[base | (1u64 << 45), EXIT]).unwrap();
        let ir_xor = lower_fs(&[base | (2u64 << 45), EXIT]).unwrap();
        assert!(
            ir_and
                .iter()
                .any(|i| matches!(i, Inst::LogicalAnd(_, _)))
        );
        assert!(
            ir_or
                .iter()
                .any(|i| matches!(i, Inst::LogicalOr(_, _)))
        );
        assert!(
            ir_xor
                .iter()
                .any(|i| matches!(i, Inst::LogicalXor(_, _)))
        );
        for ir in [&ir_and, &ir_or, &ir_xor] {
            assert!(
                ir.iter()
                    .any(|i| matches!(i, Inst::CmpU32 { op: CmpOp::Eq, .. }))
            );
        }
    }
}
