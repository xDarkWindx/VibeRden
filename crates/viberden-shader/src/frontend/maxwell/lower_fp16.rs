//! Maxwell `SM_53` FP16 vector lowering (`HADD2`, `HMUL2`, `HFMA2`, `HSET2`, `HSETP2`).
//!
//! Bitfields verified against `Vibeden/src/shader_recompiler/frontend/maxwell/translate/impl/half_floating_point_*.cpp`.
//! Emulated via F32 arithmetic + exact bitwise RN `PackHalf2x16` so AMD, NVIDIA, and lavapipe
//! produce identical results without requiring extra Vulkan FP16 arithmetic extensions.

use crate::contract::ShaderError;
use crate::frontend::maxwell::decode::MaxwellOpcode;
use crate::frontend::maxwell::lower::{FpMods, LowerCtx, PRED_PT, reg_field};
use crate::ir::{CmpOp, Inst, IrType, ValueId};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum HalfMerge {
    H1H0,
    F32,
    MrgH0,
    MrgH1,
}

impl HalfMerge {
    const fn from_bits(bits: u64) -> Self {
        match bits & 3 {
            0 => Self::H1H0,
            1 => Self::F32,
            2 => Self::MrgH0,
            _ => Self::MrgH1,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum HalfSwizzle {
    H1H0,
    F32,
    H0H0,
    H1H1,
}

impl HalfSwizzle {
    const fn from_bits(bits: u64) -> Self {
        match bits & 3 {
            0 => Self::H1H0,
            1 => Self::F32,
            2 => Self::H0H0,
            _ => Self::H1H1,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum HalfPrecision {
    None,
    Ftz,
    Fmz,
}

impl HalfPrecision {
    const fn from_bits(bits: u64, offset: u32) -> Result<Self, ShaderError> {
        match bits & 3 {
            0 => Ok(Self::None),
            1 => Ok(Self::Ftz),
            2 => Ok(Self::Fmz),
            _ => Err(ShaderError::UnsupportedFeature {
                offset,
                detail: "invalid FP16 HalfPrecision encoding",
            }),
        }
    }

    const fn flushes_subnormals(self) -> bool {
        matches!(self, Self::Ftz | Self::Fmz)
    }
}

/// Decodes Maxwell `SM_53` 20-bit packed `FP16x2` immediate:
/// `low = [28:20] << 6 | ([29] << 15)`, `high = [38:30] << 22 | ([56] << 31)`.
fn decode_fp16_imm20(raw: u64) -> u32 {
    let low = u32::try_from((raw >> 20) & 0x1FF).unwrap_or(0);
    let neg_low = u32::try_from((raw >> 29) & 1).unwrap_or(0);
    let high = u32::try_from((raw >> 30) & 0x1FF).unwrap_or(0);
    let neg_high = u32::try_from((raw >> 56) & 1).unwrap_or(0);
    (low << 6) | (neg_low << 15) | (high << 22) | (neg_high << 31)
}

#[derive(Debug, Clone, Copy)]
struct HalfBinCfg {
    merge: HalfMerge,
    swz_a: HalfSwizzle,
    swz_b: HalfSwizzle,
    mods_a: FpMods,
    mods_b: FpMods,
    sat: bool,
    prec: HalfPrecision,
}

#[derive(Debug, Clone, Copy)]
struct HalfFmaCfg {
    merge: HalfMerge,
    swz_a: HalfSwizzle,
    swz_b: HalfSwizzle,
    swz_c: HalfSwizzle,
    neg_b: bool,
    neg_c: bool,
    sat: bool,
    prec: HalfPrecision,
}

#[derive(Debug, Clone, Copy)]
struct HalfCmpCfg {
    swz_a: HalfSwizzle,
    swz_b: HalfSwizzle,
    mods_a: FpMods,
    mods_b: FpMods,
    cmp_op: u64,
    ftz: bool,
    flag: bool, // HSET2: bf; HSETP2: h_and
}

impl LowerCtx<'_> {
    fn extract_half2(&mut self, val: ValueId, swizzle: HalfSwizzle) -> (ValueId, ValueId) {
        match swizzle {
            HalfSwizzle::H1H0 => {
                let lo = self.emit(
                    Some(IrType::F32),
                    Inst::UnpackHalf2x16 {
                        packed: val,
                        high: false,
                    },
                );
                let hi = self.emit(
                    Some(IrType::F32),
                    Inst::UnpackHalf2x16 {
                        packed: val,
                        high: true,
                    },
                );
                (lo, hi)
            }
            HalfSwizzle::F32 => {
                let f = self.emit(Some(IrType::F32), Inst::BitcastU32ToF32(val));
                (f, f)
            }
            HalfSwizzle::H0H0 => {
                let lo = self.emit(
                    Some(IrType::F32),
                    Inst::UnpackHalf2x16 {
                        packed: val,
                        high: false,
                    },
                );
                (lo, lo)
            }
            HalfSwizzle::H1H1 => {
                let hi = self.emit(
                    Some(IrType::F32),
                    Inst::UnpackHalf2x16 {
                        packed: val,
                        high: true,
                    },
                );
                (hi, hi)
            }
        }
    }

    fn apply_half_mods(
        &mut self,
        (mut lo, mut hi): (ValueId, ValueId),
        mods: FpMods,
        ftz: bool,
    ) -> (ValueId, ValueId) {
        lo = self.apply_fp_mods(lo, mods);
        hi = self.apply_fp_mods(hi, mods);
        if ftz {
            lo = self.flush_subnormal_f32(lo);
            hi = self.flush_subnormal_f32(hi);
        }
        (lo, hi)
    }

    fn apply_half_fmz_zero(
        &mut self,
        (a, b): (ValueId, ValueId),
        zero_fallback: ValueId,
        val: ValueId,
    ) -> ValueId {
        let zero = self.const_f32(0.0);
        let a_zero = self.emit(
            Some(IrType::U1),
            Inst::CmpF32 {
                op: CmpOp::Eq,
                ordered: true,
                lhs: a,
                rhs: zero,
            },
        );
        let b_zero = self.emit(
            Some(IrType::U1),
            Inst::CmpF32 {
                op: CmpOp::Eq,
                ordered: true,
                lhs: b,
                rhs: zero,
            },
        );
        let any_zero = self.emit(Some(IrType::U1), Inst::LogicalOr(a_zero, b_zero));
        self.emit(
            Some(IrType::F32),
            Inst::Select {
                cond: any_zero,
                if_true: zero_fallback,
                if_false: val,
                ty: IrType::F32,
            },
        )
    }

    fn merge_half2(&mut self, dest: u8, lhs: ValueId, rhs: ValueId, merge: HalfMerge) -> ValueId {
        match merge {
            HalfMerge::H1H0 => self.emit(Some(IrType::U32), Inst::PackHalf2x16(lhs, rhs)),
            HalfMerge::F32 => self.emit(Some(IrType::U32), Inst::BitcastF32ToU32(lhs)),
            HalfMerge::MrgH0 => {
                let old = self.read_u32(dest);
                let zero = self.const_f32(0.0);
                let packed = self.emit(Some(IrType::U32), Inst::PackHalf2x16(lhs, zero));
                let mask_hi = self.const_u32(0xFFFF_0000);
                let mask_lo = self.const_u32(0x0000_FFFF);
                let keep_hi = self.emit(Some(IrType::U32), Inst::BitAnd(old, mask_hi));
                let new_lo = self.emit(Some(IrType::U32), Inst::BitAnd(packed, mask_lo));
                self.emit(Some(IrType::U32), Inst::BitOr(keep_hi, new_lo))
            }
            HalfMerge::MrgH1 => {
                let old = self.read_u32(dest);
                let zero = self.const_f32(0.0);
                let packed = self.emit(Some(IrType::U32), Inst::PackHalf2x16(zero, rhs));
                let mask_lo = self.const_u32(0x0000_FFFF);
                let mask_hi = self.const_u32(0xFFFF_0000);
                let keep_lo = self.emit(Some(IrType::U32), Inst::BitAnd(old, mask_lo));
                let new_hi = self.emit(Some(IrType::U32), Inst::BitAnd(packed, mask_hi));
                self.emit(Some(IrType::U32), Inst::BitOr(keep_lo, new_hi))
            }
        }
    }

    fn lower_hadd2_core(
        &mut self,
        raw: u64,
        src_b: ValueId,
        cfg: HalfBinCfg,
        guard: Option<ValueId>,
    ) {
        let dest = reg_field(raw, 0);
        let src_a = self.read_u32(reg_field(raw, 8));
        let ftz = cfg.prec.flushes_subnormals();
        let a = self.extract_half2(src_a, cfg.swz_a);
        let b = self.extract_half2(src_b, cfg.swz_b);
        let (la, ra) = self.apply_half_mods(a, cfg.mods_a, ftz);
        let (lb, rb) = self.apply_half_mods(b, cfg.mods_b, ftz);
        let mut lhs = self.emit(Some(IrType::F32), Inst::FAdd(la, lb));
        let mut rhs = self.emit(Some(IrType::F32), Inst::FAdd(ra, rb));
        if ftz {
            lhs = self.flush_subnormal_f32(lhs);
            rhs = self.flush_subnormal_f32(rhs);
        }
        if cfg.sat {
            lhs = self.apply_fp_sat(lhs);
            rhs = self.apply_fp_sat(rhs);
        }
        let merged = self.merge_half2(dest, lhs, rhs, cfg.merge);
        self.write_u32(dest, merged, guard);
    }

    fn lower_hmul2_core(
        &mut self,
        raw: u64,
        src_b: ValueId,
        cfg: HalfBinCfg,
        guard: Option<ValueId>,
    ) {
        let dest = reg_field(raw, 0);
        let src_a = self.read_u32(reg_field(raw, 8));
        let ftz = cfg.prec.flushes_subnormals();
        let a = self.extract_half2(src_a, cfg.swz_a);
        let b = self.extract_half2(src_b, cfg.swz_b);
        let (la, ra) = self.apply_half_mods(a, cfg.mods_a, ftz);
        let (lb, rb) = self.apply_half_mods(b, cfg.mods_b, ftz);
        let mut lhs = self.emit(Some(IrType::F32), Inst::FMul(la, lb));
        let mut rhs = self.emit(Some(IrType::F32), Inst::FMul(ra, rb));
        if cfg.prec == HalfPrecision::Fmz && !cfg.sat {
            let zero = self.const_f32(0.0);
            lhs = self.apply_half_fmz_zero((la, lb), zero, lhs);
            rhs = self.apply_half_fmz_zero((ra, rb), zero, rhs);
        }
        if ftz {
            lhs = self.flush_subnormal_f32(lhs);
            rhs = self.flush_subnormal_f32(rhs);
        }
        if cfg.sat {
            lhs = self.apply_fp_sat(lhs);
            rhs = self.apply_fp_sat(rhs);
        }
        let merged = self.merge_half2(dest, lhs, rhs, cfg.merge);
        self.write_u32(dest, merged, guard);
    }

    fn lower_hfma2_core(
        &mut self,
        raw: u64,
        (src_b, src_c): (ValueId, ValueId),
        cfg: HalfFmaCfg,
        guard: Option<ValueId>,
    ) {
        let dest = reg_field(raw, 0);
        let src_a = self.read_u32(reg_field(raw, 8));
        let ftz = cfg.prec.flushes_subnormals();
        let a = self.extract_half2(src_a, cfg.swz_a);
        let b = self.extract_half2(src_b, cfg.swz_b);
        let c = self.extract_half2(src_c, cfg.swz_c);
        let no_mod = FpMods {
            abs: false,
            neg: false,
        };
        let (la, ra) = self.apply_half_mods(a, no_mod, ftz);
        let (lb, rb) = self.apply_half_mods(
            b,
            FpMods {
                abs: false,
                neg: cfg.neg_b,
            },
            ftz,
        );
        let (lc, rc) = self.apply_half_mods(
            c,
            FpMods {
                abs: false,
                neg: cfg.neg_c,
            },
            ftz,
        );
        let mut lhs = self.emit(Some(IrType::F32), Inst::FFma(la, lb, lc));
        let mut rhs = self.emit(Some(IrType::F32), Inst::FFma(ra, rb, rc));
        if cfg.prec == HalfPrecision::Fmz && !cfg.sat {
            lhs = self.apply_half_fmz_zero((la, lb), lc, lhs);
            rhs = self.apply_half_fmz_zero((ra, rb), rc, rhs);
        }
        if ftz {
            lhs = self.flush_subnormal_f32(lhs);
            rhs = self.flush_subnormal_f32(rhs);
        }
        if cfg.sat {
            lhs = self.apply_fp_sat(lhs);
            rhs = self.apply_fp_sat(rhs);
        }
        let merged = self.merge_half2(dest, lhs, rhs, cfg.merge);
        self.write_u32(dest, merged, guard);
    }

    fn lower_hset2_core(
        &mut self,
        raw: u64,
        src_b: ValueId,
        cfg: HalfCmpCfg,
        guard: Option<ValueId>,
        offset: u32,
    ) -> Result<(), ShaderError> {
        let dest = reg_field(raw, 0);
        let src_a = self.read_u32(reg_field(raw, 8));
        let a = self.extract_half2(src_a, cfg.swz_a);
        let b = self.extract_half2(src_b, cfg.swz_b);
        let (la, ra) = self.apply_half_mods(a, cfg.mods_a, cfg.ftz);
        let (lb, rb) = self.apply_half_mods(b, cfg.mods_b, cfg.ftz);
        let cmp_lo = self.eval_fp_cmp(la, lb, cfg.cmp_op, offset)?;
        let cmp_hi = self.eval_fp_cmp(ra, rb, cfg.cmp_op, offset)?;
        let pred = self.read_pred_field(raw, 39, 42);
        let bop = (raw >> 45) & 3;
        let res_lo_b = self.combine_pred(cmp_lo, pred, bop, offset)?;
        let res_hi_b = self.combine_pred(cmp_hi, pred, bop, offset)?;
        let true_bits: u32 = if cfg.flag { 0x3C00 } else { 0xFFFF };
        let true_lo = self.const_u32(true_bits);
        let true_hi = self.const_u32(true_bits << 16);
        let zero = self.const_u32(0);
        let lo_u32 = self.emit(
            Some(IrType::U32),
            Inst::Select {
                cond: res_lo_b,
                if_true: true_lo,
                if_false: zero,
                ty: IrType::U32,
            },
        );
        let hi_u32 = self.emit(
            Some(IrType::U32),
            Inst::Select {
                cond: res_hi_b,
                if_true: true_hi,
                if_false: zero,
                ty: IrType::U32,
            },
        );
        let packed = self.emit(Some(IrType::U32), Inst::BitOr(lo_u32, hi_u32));
        self.write_u32(dest, packed, guard);
        Ok(())
    }

    fn lower_hsetp2_core(
        &mut self,
        raw: u64,
        src_b: ValueId,
        cfg: HalfCmpCfg,
        guard: Option<ValueId>,
        offset: u32,
    ) -> Result<(), ShaderError> {
        let dest_b = u8::try_from(raw & 7).unwrap_or(PRED_PT);
        let dest_a = u8::try_from((raw >> 3) & 7).unwrap_or(PRED_PT);
        let src_a = self.read_u32(reg_field(raw, 8));
        let a = self.extract_half2(src_a, cfg.swz_a);
        let b = self.extract_half2(src_b, cfg.swz_b);
        let (la, ra) = self.apply_half_mods(a, cfg.mods_a, cfg.ftz);
        let (lb, rb) = self.apply_half_mods(b, cfg.mods_b, cfg.ftz);
        let cmp_lo = self.eval_fp_cmp(la, lb, cfg.cmp_op, offset)?;
        let cmp_hi = self.eval_fp_cmp(ra, rb, cfg.cmp_op, offset)?;
        // Horizontal H_AND and its complement precede the accumulator combine.
        let (lhs, rhs) = if cfg.flag {
            let both = self.emit(Some(IrType::U1), Inst::LogicalAnd(cmp_lo, cmp_hi));
            let not_both = self.emit(Some(IrType::U1), Inst::LogicalNot(both));
            (both, not_both)
        } else {
            (cmp_lo, cmp_hi)
        };
        let pred = self.read_pred_field(raw, 39, 42);
        let bop = (raw >> 45) & 3;
        let res_a = self.combine_pred(lhs, pred, bop, offset)?;
        let res_b = self.combine_pred(rhs, pred, bop, offset)?;
        self.write_pred(dest_a, res_a, guard);
        self.write_pred(dest_b, res_b, guard);
        Ok(())
    }

    fn lower_hadd2_dispatch(
        &mut self,
        opcode: MaxwellOpcode,
        raw: u64,
        guard: Option<ValueId>,
        off: u32,
    ) -> Result<(), ShaderError> {
        if opcode == MaxwellOpcode::Hadd232i {
            let imm = self.read_imm32_u32(raw);
            let cfg = HalfBinCfg {
                merge: HalfMerge::H1H0,
                swz_a: HalfSwizzle::from_bits(raw >> 53),
                swz_b: HalfSwizzle::H1H0,
                mods_a: FpMods::neg_only(raw, 56),
                mods_b: FpMods {
                    abs: false,
                    neg: false,
                },
                sat: ((raw >> 52) & 1) != 0,
                prec: if ((raw >> 55) & 1) != 0 {
                    HalfPrecision::Ftz
                } else {
                    HalfPrecision::None
                },
            };
            self.lower_hadd2_core(raw, imm, cfg, guard);
            return Ok(());
        }
        let (src_b, sat, mods_b, swz_b) = match opcode {
            MaxwellOpcode::Hadd2Reg => (
                self.read_u32(reg_field(raw, 20)),
                ((raw >> 32) & 1) != 0,
                FpMods::from_bits(raw, 30, 31),
                HalfSwizzle::from_bits(raw >> 28),
            ),
            MaxwellOpcode::Hadd2Cbuf => (
                self.read_cbuf_u32(raw, off)?,
                ((raw >> 52) & 1) != 0,
                FpMods::from_bits(raw, 54, 56),
                HalfSwizzle::F32,
            ),
            _ => (
                self.const_u32(decode_fp16_imm20(raw)),
                ((raw >> 52) & 1) != 0,
                FpMods {
                    abs: false,
                    neg: false,
                },
                HalfSwizzle::H1H0,
            ),
        };
        let cfg = HalfBinCfg {
            merge: HalfMerge::from_bits(raw >> 49),
            swz_a: HalfSwizzle::from_bits(raw >> 47),
            swz_b,
            mods_a: FpMods::from_bits(raw, 44, 43),
            mods_b,
            sat,
            prec: if ((raw >> 39) & 1) != 0 {
                HalfPrecision::Ftz
            } else {
                HalfPrecision::None
            },
        };
        self.lower_hadd2_core(raw, src_b, cfg, guard);
        Ok(())
    }

    fn lower_hmul2_dispatch(
        &mut self,
        opcode: MaxwellOpcode,
        raw: u64,
        guard: Option<ValueId>,
        off: u32,
    ) -> Result<(), ShaderError> {
        if opcode == MaxwellOpcode::Hmul232i {
            let imm = self.read_imm32_u32(raw);
            let cfg = HalfBinCfg {
                merge: HalfMerge::H1H0,
                swz_a: HalfSwizzle::from_bits(raw >> 53),
                swz_b: HalfSwizzle::H1H0,
                mods_a: FpMods {
                    abs: false,
                    neg: false,
                },
                mods_b: FpMods {
                    abs: false,
                    neg: false,
                },
                sat: ((raw >> 52) & 1) != 0,
                prec: HalfPrecision::from_bits(raw >> 55, off)?,
            };
            self.lower_hmul2_core(raw, imm, cfg, guard);
            return Ok(());
        }
        let (src_b, sat, mods_a, mods_b, swz_b) = match opcode {
            MaxwellOpcode::Hmul2Reg => (
                self.read_u32(reg_field(raw, 20)),
                ((raw >> 32) & 1) != 0,
                FpMods {
                    abs: ((raw >> 44) & 1) != 0,
                    neg: false,
                },
                FpMods::from_bits(raw, 30, 31),
                HalfSwizzle::from_bits(raw >> 28),
            ),
            MaxwellOpcode::Hmul2Cbuf => (
                self.read_cbuf_u32(raw, off)?,
                ((raw >> 52) & 1) != 0,
                FpMods::from_bits(raw, 44, 43),
                FpMods {
                    abs: ((raw >> 54) & 1) != 0,
                    neg: false,
                },
                HalfSwizzle::F32,
            ),
            _ => (
                self.const_u32(decode_fp16_imm20(raw)),
                ((raw >> 52) & 1) != 0,
                FpMods::from_bits(raw, 44, 43),
                FpMods {
                    abs: false,
                    neg: false,
                },
                HalfSwizzle::H1H0,
            ),
        };
        let cfg = HalfBinCfg {
            merge: HalfMerge::from_bits(raw >> 49),
            swz_a: HalfSwizzle::from_bits(raw >> 47),
            swz_b,
            mods_a,
            mods_b,
            sat,
            prec: HalfPrecision::from_bits(raw >> 39, off)?,
        };
        self.lower_hmul2_core(raw, src_b, cfg, guard);
        Ok(())
    }

    fn lower_hfma2_dispatch(
        &mut self,
        opcode: MaxwellOpcode,
        raw: u64,
        guard: Option<ValueId>,
        off: u32,
    ) -> Result<(), ShaderError> {
        if opcode == MaxwellOpcode::Hfma232i {
            let src_b = self.read_imm32_u32(raw);
            let src_c = self.read_u32(reg_field(raw, 0));
            let cfg = HalfFmaCfg {
                merge: HalfMerge::H1H0,
                swz_a: HalfSwizzle::from_bits(raw >> 53),
                swz_b: HalfSwizzle::H1H0,
                swz_c: HalfSwizzle::H1H0,
                neg_b: false,
                neg_c: ((raw >> 52) & 1) != 0,
                sat: false,
                prec: HalfPrecision::from_bits(raw >> 55, off)?,
            };
            self.lower_hfma2_core(raw, (src_b, src_c), cfg, guard);
            return Ok(());
        }
        let merge = HalfMerge::from_bits(raw >> 49);
        let swz_a = HalfSwizzle::from_bits(raw >> 47);
        let (src_b, src_c, cfg) = match opcode {
            MaxwellOpcode::Hfma2Reg => (
                self.read_u32(reg_field(raw, 20)),
                self.read_u32(reg_field(raw, 39)),
                HalfFmaCfg {
                    merge,
                    swz_a,
                    swz_b: HalfSwizzle::from_bits(raw >> 28),
                    swz_c: HalfSwizzle::from_bits(raw >> 35),
                    neg_b: ((raw >> 31) & 1) != 0,
                    neg_c: ((raw >> 30) & 1) != 0,
                    sat: ((raw >> 32) & 1) != 0,
                    prec: HalfPrecision::from_bits(raw >> 37, off)?,
                },
            ),
            MaxwellOpcode::Hfma2Rc => (
                self.read_u32(reg_field(raw, 39)),
                self.read_cbuf_u32(raw, off)?,
                HalfFmaCfg {
                    merge,
                    swz_a,
                    swz_b: HalfSwizzle::from_bits(raw >> 53),
                    swz_c: HalfSwizzle::F32,
                    neg_b: ((raw >> 56) & 1) != 0,
                    neg_c: ((raw >> 51) & 1) != 0,
                    sat: ((raw >> 52) & 1) != 0,
                    prec: HalfPrecision::from_bits(raw >> 57, off)?,
                },
            ),
            MaxwellOpcode::Hfma2Cr => (
                self.read_cbuf_u32(raw, off)?,
                self.read_u32(reg_field(raw, 39)),
                HalfFmaCfg {
                    merge,
                    swz_a,
                    swz_b: HalfSwizzle::F32,
                    swz_c: HalfSwizzle::from_bits(raw >> 53),
                    neg_b: ((raw >> 56) & 1) != 0,
                    neg_c: ((raw >> 51) & 1) != 0,
                    sat: ((raw >> 52) & 1) != 0,
                    prec: HalfPrecision::from_bits(raw >> 57, off)?,
                },
            ),
            _ => (
                self.const_u32(decode_fp16_imm20(raw)),
                self.read_u32(reg_field(raw, 39)),
                HalfFmaCfg {
                    merge,
                    swz_a,
                    swz_b: HalfSwizzle::H1H0,
                    swz_c: HalfSwizzle::from_bits(raw >> 53),
                    neg_b: false,
                    neg_c: ((raw >> 51) & 1) != 0,
                    sat: ((raw >> 52) & 1) != 0,
                    prec: HalfPrecision::from_bits(raw >> 57, off)?,
                },
            ),
        };
        self.lower_hfma2_core(raw, (src_b, src_c), cfg, guard);
        Ok(())
    }

    pub(super) fn lower_fp16_op(
        &mut self,
        opcode: MaxwellOpcode,
        raw: u64,
        guard: Option<ValueId>,
        off: u32,
    ) -> Result<(), ShaderError> {
        match opcode {
            MaxwellOpcode::Hadd2Reg
            | MaxwellOpcode::Hadd2Cbuf
            | MaxwellOpcode::Hadd2Imm
            | MaxwellOpcode::Hadd232i => self.lower_hadd2_dispatch(opcode, raw, guard, off),
            MaxwellOpcode::Hmul2Reg
            | MaxwellOpcode::Hmul2Cbuf
            | MaxwellOpcode::Hmul2Imm
            | MaxwellOpcode::Hmul232i => self.lower_hmul2_dispatch(opcode, raw, guard, off),
            MaxwellOpcode::Hfma2Reg
            | MaxwellOpcode::Hfma2Rc
            | MaxwellOpcode::Hfma2Cr
            | MaxwellOpcode::Hfma2Imm
            | MaxwellOpcode::Hfma232i => self.lower_hfma2_dispatch(opcode, raw, guard, off),
            MaxwellOpcode::Hset2Reg | MaxwellOpcode::Hset2Cbuf | MaxwellOpcode::Hset2Imm => {
                let (src_b, bf, ftz, mods_b, cmp_op, swz_b) = match opcode {
                    MaxwellOpcode::Hset2Reg => (
                        self.read_u32(reg_field(raw, 20)),
                        ((raw >> 49) & 1) != 0,
                        ((raw >> 50) & 1) != 0,
                        FpMods::from_bits(raw, 30, 31),
                        (raw >> 35) & 0xF,
                        HalfSwizzle::from_bits(raw >> 28),
                    ),
                    MaxwellOpcode::Hset2Cbuf => (
                        self.read_cbuf_u32(raw, off)?,
                        ((raw >> 53) & 1) != 0,
                        ((raw >> 54) & 1) != 0,
                        FpMods::neg_only(raw, 56),
                        (raw >> 49) & 0xF,
                        HalfSwizzle::F32,
                    ),
                    _ => (
                        self.const_u32(decode_fp16_imm20(raw)),
                        ((raw >> 53) & 1) != 0,
                        ((raw >> 54) & 1) != 0,
                        FpMods {
                            abs: false,
                            neg: false,
                        },
                        (raw >> 49) & 0xF,
                        HalfSwizzle::H1H0,
                    ),
                };
                let cfg = HalfCmpCfg {
                    swz_a: HalfSwizzle::from_bits(raw >> 47),
                    swz_b,
                    mods_a: FpMods::from_bits(raw, 44, 43),
                    mods_b,
                    cmp_op,
                    ftz,
                    flag: bf,
                };
                self.lower_hset2_core(raw, src_b, cfg, guard, off)
            }
            MaxwellOpcode::Hsetp2Reg | MaxwellOpcode::Hsetp2Cbuf | MaxwellOpcode::Hsetp2Imm => {
                let (src_b, mods_b, swz_b, cmp_op, h_and) = match opcode {
                    MaxwellOpcode::Hsetp2Reg => (
                        self.read_u32(reg_field(raw, 20)),
                        FpMods::from_bits(raw, 30, 31),
                        HalfSwizzle::from_bits(raw >> 28),
                        (raw >> 35) & 0xF,
                        ((raw >> 49) & 1) != 0,
                    ),
                    MaxwellOpcode::Hsetp2Cbuf => (
                        self.read_cbuf_u32(raw, off)?,
                        FpMods::from_bits(raw, 54, 56),
                        HalfSwizzle::F32,
                        (raw >> 49) & 0xF,
                        ((raw >> 53) & 1) != 0,
                    ),
                    _ => (
                        self.const_u32(decode_fp16_imm20(raw)),
                        FpMods {
                            abs: false,
                            neg: false,
                        },
                        HalfSwizzle::H1H0,
                        (raw >> 49) & 0xF,
                        ((raw >> 53) & 1) != 0,
                    ),
                };
                let cfg = HalfCmpCfg {
                    swz_a: HalfSwizzle::from_bits(raw >> 47),
                    swz_b,
                    mods_a: FpMods::from_bits(raw, 44, 43),
                    mods_b,
                    cmp_op,
                    ftz: ((raw >> 6) & 1) != 0,
                    flag: h_and,
                };
                self.lower_hsetp2_core(raw, src_b, cfg, guard, off)
            }
            _ => Err(ShaderError::UnsupportedFeature {
                offset: off,
                detail: "unexpected opcode in FP16 lowering",
            }),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::decode_fp16_imm20;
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
    fn fp16_imm20_decodes_low_high_and_signs() {
        // low=0x0F0 (1.0h=0x3C00 -> 0x0F0 << 6), neg_low=1, high=0x100 (2.0h=0x4000 -> 0x100 << 6), neg_high=1
        let raw = (0x0F0u64 << 20) | (1u64 << 29) | (0x100u64 << 30) | (1u64 << 56);
        assert_eq!(decode_fp16_imm20(raw), 0xC000_BC00);
    }

    #[test]
    fn hadd2_all_forms_swizzles_merges_and_ftz_sat() {
        // HADD2 reg: swz_a=H0_H0 (2<<47), merge=MRG_H0 (2<<49), swz_b=H1_H1 (3<<28), abs_a=44, neg_a=43, abs_b=30, neg_b=31, sat=32, ftz=39
        let reg = (0x5D10u64 << 48)
            | (2u64 << 49)
            | (2u64 << 47)
            | (1u64 << 44)
            | (1u64 << 43)
            | (1u64 << 39)
            | (1u64 << 32)
            | (1u64 << 31)
            | (1u64 << 30)
            | (3u64 << 28)
            | (2u64 << 20)
            | PT
            | (1u64 << 8);
        let ir = lower_fs(&[reg, EXIT]).unwrap();
        assert_eq!(
            ir.iter().filter(|i| matches!(i, Inst::FAdd(_, _))).count(),
            2
        );
        assert!(ir.iter().any(|i| matches!(i, Inst::FAbs(_))));
        assert!(ir.iter().any(|i| matches!(i, Inst::FNeg(_))));
        assert!(ir.contains(&Inst::ConstU32(0xFFFF_0000)));
        assert!(ir.contains(&Inst::ConstU32(0x0000_FFFF)));

        // HADD2 cbuf forces Swizzle::F32 on src_b, Merge::F32 emits BitcastF32ToU32 (no PackHalf2x16).
        let cbuf = (0x7A80u64 << 48) | (1u64 << 49) | (4u64 << 20) | PT | (1u64 << 8);
        let ic = lower_fs(&[cbuf, EXIT]).unwrap();
        assert!(ic.iter().any(|i| matches!(
            i,
            Inst::LoadCbuf {
                binding: 0,
                byte_offset: 16
            }
        )));
        assert!(!ic.iter().any(|i| matches!(i, Inst::PackHalf2x16(_, _))));

        // HADD2 imm + MRG_H1 + HADD2_32I.
        let imm = (0x7A00u64 << 48) | (3u64 << 49) | (0x0F0u64 << 20) | PT | (1u64 << 8);
        let ii = lower_fs(&[imm, EXIT]).unwrap();
        assert!(ii.contains(&Inst::ConstU32(0x3C00)));
        assert!(ii.contains(&Inst::ConstU32(0xFFFF_0000)));

        let i32 = (0x2C00u64 << 48)
            | (1u64 << 56)
            | (1u64 << 55)
            | (1u64 << 53)
            | (1u64 << 52)
            | (0x3C00_3C00u64 << 20)
            | PT
            | (1u64 << 8);
        let i3 = lower_fs(&[i32, EXIT]).unwrap();
        assert!(i3.contains(&Inst::ConstU32(0x3C00_3C00)));
        assert!(i3.iter().any(|i| matches!(i, Inst::FNeg(_))));
    }

    #[test]
    fn hmul2_and_hfma2_all_forms_fmz_and_invalid_precision_fail_closed() {
        // HMUL2 reg with FMZ (prec=2 at [40:39]), abs_a=44, abs_b=30, neg_b=31.
        let hmul_reg = (0x5D08u64 << 48)
            | (1u64 << 44)
            | (2u64 << 39)
            | (1u64 << 31)
            | (1u64 << 30)
            | (2u64 << 20)
            | PT
            | (1u64 << 8);
        let im = lower_fs(&[hmul_reg, EXIT]).unwrap();
        assert_eq!(
            im.iter().filter(|i| matches!(i, Inst::FMul(_, _))).count(),
            2
        );
        assert!(im.iter().any(|i| matches!(i, Inst::LogicalOr(_, _)))); // FMZ zero check

        // HMUL2 cbuf (neg_a=43, abs_a=44, abs_b=54), imm, 32I.
        let hmul_cbuf = (0x7880u64 << 48)
            | (1u64 << 54)
            | (1u64 << 44)
            | (1u64 << 43)
            | (4u64 << 20)
            | PT
            | (1u64 << 8);
        let hmul_imm = (0x7800u64 << 48) | (0x0F0u64 << 20) | PT | (1u64 << 8);
        let hmul_32i = (0x2A00u64 << 48) | (1u64 << 55) | (0x3C00_3C00u64 << 20) | PT | (1u64 << 8);
        for w in [hmul_cbuf, hmul_imm, hmul_32i] {
            assert!(lower_fs(&[w, EXIT]).is_ok());
        }

        // HFMA2 reg (FMZ at [38:37]=2), rc, cr, imm, 32I (src_c = dest_reg).
        let hfma_reg = (0x5D00u64 << 48)
            | (3u64 << 39)
            | (2u64 << 37)
            | (1u64 << 31)
            | (1u64 << 30)
            | (2u64 << 20)
            | PT
            | (1u64 << 8);
        let hfma_rc = (0x6080u64 << 48)
            | (1u64 << 57)
            | (1u64 << 56)
            | (1u64 << 51)
            | (3u64 << 39)
            | (4u64 << 20)
            | PT
            | (1u64 << 8);
        let hfma_cr = (0x7080u64 << 48)
            | (1u64 << 57)
            | (1u64 << 52)
            | (3u64 << 39)
            | (4u64 << 20)
            | PT
            | (1u64 << 8);
        let hfma_imm = (0x7000u64 << 48) | (3u64 << 39) | (0x0F0u64 << 20) | PT | (1u64 << 8);
        let hfma_32i = (0x2800u64 << 48)
            | (2u64 << 55)
            | (1u64 << 52)
            | (0x3C00_3C00u64 << 20)
            | PT
            | (1u64 << 8)
            | 5;
        for w in [hfma_reg, hfma_rc, hfma_cr, hfma_imm, hfma_32i] {
            let insts = lower_fs(&[w, EXIT]).unwrap();
            assert_eq!(
                insts
                    .iter()
                    .filter(|i| matches!(i, Inst::FFma(_, _, _)))
                    .count(),
                2
            );
        }

        // Invalid HalfPrecision == 3 must fail closed.
        assert!(matches!(
            lower_fs(&[(0x5D08u64 << 48) | (3u64 << 39) | PT, EXIT]),
            Err(ShaderError::UnsupportedFeature { .. })
        ));
        assert!(matches!(
            lower_fs(&[(0x5D00u64 << 48) | (3u64 << 37) | PT, EXIT]),
            Err(ShaderError::UnsupportedFeature { .. })
        ));
        assert!(matches!(
            lower_fs(&[(0x2800u64 << 48) | (3u64 << 55) | PT, EXIT]),
            Err(ShaderError::UnsupportedFeature { .. })
        ));
    }

    #[test]
    fn hset2_and_hsetp2_all_forms_bf_h_and_ftz() {
        // HSET2 reg: bf=1 (bit 49) -> 0x3C00, ftz=1 (bit 50), cmp_op=4 (GT at [38:35]), pred=PT ([41:39]=7).
        let hset_reg_bf = (0x5D18u64 << 48)
            | (1u64 << 50)
            | (1u64 << 49)
            | (7u64 << 39)
            | (4u64 << 35)
            | (2u64 << 20)
            | PT
            | (1u64 << 8);
        let ir_bf = lower_fs(&[hset_reg_bf, EXIT]).unwrap();
        assert!(ir_bf.contains(&Inst::ConstU32(0x3C00)));
        assert!(ir_bf.contains(&Inst::ConstU32(0x3C00 << 16)));

        // HSET2 cbuf (bf=0 -> 0xFFFF) and imm (bf=1).
        let hset_cbuf =
            (0x7C80u64 << 48) | (2u64 << 49) | (7u64 << 39) | (4u64 << 20) | PT | (1u64 << 8);
        let ir_cbuf = lower_fs(&[hset_cbuf, EXIT]).unwrap();
        assert!(ir_cbuf.contains(&Inst::ConstU32(0xFFFF)));
        assert!(ir_cbuf.contains(&Inst::ConstU32(0xFFFF_0000)));

        let hset_imm = (0x7C00u64 << 48)
            | (1u64 << 53)
            | (1u64 << 49)
            | (7u64 << 39)
            | (0x0F0u64 << 20)
            | PT
            | (1u64 << 8);
        assert!(lower_fs(&[hset_imm, EXIT]).is_ok());

        // HSETP2 reg: h_and=1 (bit 49), ftz=1 (bit 6), cmp_op=1 (LT at [38:35]), dest_a=P0, dest_b=P1, acc=PT.
        let hsetp_reg_and = (0x5D20u64 << 48)
            | (1u64 << 49)
            | (7u64 << 39)
            | (1u64 << 35)
            | (2u64 << 20)
            | PT
            | (1u64 << 8)
            | (1u64 << 6)
            | 1;
        let ip_and = lower_fs(&[hsetp_reg_and, EXIT]).unwrap();
        assert!(
            ip_and
                .iter()
                .any(|i| matches!(i, Inst::CmpF32 { op: CmpOp::Lt, .. }))
        );
        assert!(ip_and.iter().any(|i| matches!(i, Inst::LogicalNot(_))));
        assert!(ip_and.iter().any(|i| matches!(i, Inst::LogicalAnd(_, _))));

        // HSETP2 cbuf (h_and=0 at bit 53) and imm (h_and=1 at bit 53).
        let pred_cbuf =
            (0x7E80u64 << 48) | (4u64 << 49) | (7u64 << 39) | (4u64 << 20) | PT | (1u64 << 8) | 1;
        let pred_imm = (0x7E00u64 << 48)
            | (1u64 << 53)
            | (2u64 << 49)
            | (7u64 << 39)
            | (0x0F0u64 << 20)
            | PT
            | (1u64 << 8)
            | 1;
        assert!(lower_fs(&[pred_cbuf, EXIT]).is_ok());
        assert!(lower_fs(&[pred_imm, EXIT]).is_ok());
    }
}
