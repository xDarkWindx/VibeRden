//! Maxwell `SM_53` FP16 vector lowering (`HADD2`, `HMUL2`, `HFMA2`, `HSET2`, `HSETP2`).
//!
//! Bitfields verified against `Vibeden/src/shader_recompiler/frontend/maxwell/translate/impl/half_floating_point_*.cpp`.
//! Emulated via F32 arithmetic + exact bitwise RN `PackHalf2x16` so AMD, NVIDIA, and lavapipe
//! produce identical results without requiring extra Vulkan FP16 arithmetic extensions.

use crate::contract::ShaderError;
use crate::frontend::maxwell::decode::MaxwellOpcode;
use crate::frontend::maxwell::lower::{FpMods, LowerCtx, PRED_PT, reg_field};
use crate::ir::{CmpOp, Inst, IrType, ValueId};

#[inline]
const fn bit_set(raw: u64, shift: u32) -> bool {
    ((raw >> shift) & 1) != 0
}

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
    let low = u16::try_from((raw >> 20) & 0x1FF).unwrap_or(0);
    let neg_low = if bit_set(raw, 29) { 0x8000u16 } else { 0 };
    let high = u16::try_from((raw >> 30) & 0x1FF).unwrap_or(0);
    let neg_high = if bit_set(raw, 56) { 0x8000u16 } else { 0 };
    let lo_bytes = (low << 6).wrapping_add(neg_low).to_le_bytes();
    let hi_bytes = (high << 6).wrapping_add(neg_high).to_le_bytes();
    u32::from_le_bytes([lo_bytes[0], lo_bytes[1], hi_bytes[0], hi_bytes[1]])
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

    fn flush_half_subnormal_to_zero(&mut self, val: ValueId) -> ValueId {
        let raw_bits = self.emit(Some(IrType::U32), Inst::BitcastF32ToU32(val));
        let abs_mask = self.const_u32(0x7FFF_FFFF);
        let sign_mask = self.const_u32(0x8000_0000);
        let abs_bits = self.emit(Some(IrType::U32), Inst::BitAnd(raw_bits, abs_mask));
        let min_half_norm = self.const_u32(0x3880_0000); // 2^-14 in F32
        let is_sub = self.emit(
            Some(IrType::U1),
            Inst::CmpU32 {
                op: CmpOp::Lt,
                signed: false,
                lhs: abs_bits,
                rhs: min_half_norm,
            },
        );
        let signed_zero_bits = self.emit(Some(IrType::U32), Inst::BitAnd(raw_bits, sign_mask));
        let signed_zero = self.emit(Some(IrType::F32), Inst::BitcastU32ToF32(signed_zero_bits));
        self.emit(
            Some(IrType::F32),
            Inst::Select {
                cond: is_sub,
                if_true: signed_zero,
                if_false: val,
                ty: IrType::F32,
            },
        )
    }

    fn flush_half_or_f32(&mut self, val: ValueId, promoted: bool) -> ValueId {
        if promoted {
            self.flush_subnormal_f32(val)
        } else {
            self.flush_half_subnormal_to_zero(val)
        }
    }

    fn apply_half_mods(
        &mut self,
        (mut lo, mut hi): (ValueId, ValueId),
        mods: FpMods,
        ftz: bool,
        promoted: bool,
    ) -> (ValueId, ValueId) {
        lo = self.apply_fp_mods(lo, mods);
        hi = self.apply_fp_mods(hi, mods);
        if ftz {
            lo = self.flush_half_or_f32(lo, promoted);
            hi = self.flush_half_or_f32(hi, promoted);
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
            HalfMerge::F32 => {
                // Maxwell Merge::F32 widens the FP16-rounded low lane to F32 (#270 [B1]).
                let zero = self.const_f32(0.0);
                let packed = self.emit(Some(IrType::U32), Inst::PackHalf2x16(lhs, zero));
                let rounded = self.emit(
                    Some(IrType::F32),
                    Inst::UnpackHalf2x16 {
                        packed,
                        high: false,
                    },
                );
                self.emit(Some(IrType::U32), Inst::BitcastF32ToU32(rounded))
            }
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
        let promoted = cfg.swz_a == HalfSwizzle::F32 || cfg.swz_b == HalfSwizzle::F32;
        let a = self.extract_half2(src_a, cfg.swz_a);
        let b = self.extract_half2(src_b, cfg.swz_b);
        let (la, ra) = self.apply_half_mods(a, cfg.mods_a, ftz, promoted);
        let (lb, rb) = self.apply_half_mods(b, cfg.mods_b, ftz, promoted);
        let mut lhs = self.emit(Some(IrType::F32), Inst::FAdd(la, lb));
        let mut rhs = self.emit(Some(IrType::F32), Inst::FAdd(ra, rb));
        if ftz {
            lhs = self.flush_half_or_f32(lhs, promoted);
            rhs = self.flush_half_or_f32(rhs, promoted);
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
        let promoted = cfg.swz_a == HalfSwizzle::F32 || cfg.swz_b == HalfSwizzle::F32;
        let a = self.extract_half2(src_a, cfg.swz_a);
        let b = self.extract_half2(src_b, cfg.swz_b);
        let (la, ra) = self.apply_half_mods(a, cfg.mods_a, ftz, promoted);
        let (lb, rb) = self.apply_half_mods(b, cfg.mods_b, ftz, promoted);
        let mut lhs = self.emit(Some(IrType::F32), Inst::FMul(la, lb));
        let mut rhs = self.emit(Some(IrType::F32), Inst::FMul(ra, rb));
        if cfg.prec == HalfPrecision::Fmz && !cfg.sat {
            let zero = self.const_f32(0.0);
            lhs = self.apply_half_fmz_zero((la, lb), zero, lhs);
            rhs = self.apply_half_fmz_zero((ra, rb), zero, rhs);
        }
        if ftz {
            lhs = self.flush_half_or_f32(lhs, promoted);
            rhs = self.flush_half_or_f32(rhs, promoted);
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
        let promoted = cfg.swz_a == HalfSwizzle::F32
            || cfg.swz_b == HalfSwizzle::F32
            || cfg.swz_c == HalfSwizzle::F32;
        let a = self.extract_half2(src_a, cfg.swz_a);
        let b = self.extract_half2(src_b, cfg.swz_b);
        let c = self.extract_half2(src_c, cfg.swz_c);
        let no_mod = FpMods {
            abs: false,
            neg: false,
        };
        let (la, ra) = self.apply_half_mods(a, no_mod, ftz, promoted);
        let (lb, rb) = self.apply_half_mods(
            b,
            FpMods {
                abs: false,
                neg: cfg.neg_b,
            },
            ftz,
            promoted,
        );
        let (lc, rc) = self.apply_half_mods(
            c,
            FpMods {
                abs: false,
                neg: cfg.neg_c,
            },
            ftz,
            promoted,
        );
        let mut lhs = self.emit(Some(IrType::F32), Inst::FFma(la, lb, lc));
        let mut rhs = self.emit(Some(IrType::F32), Inst::FFma(ra, rb, rc));
        if cfg.prec == HalfPrecision::Fmz && !cfg.sat {
            lhs = self.apply_half_fmz_zero((la, lb), lc, lhs);
            rhs = self.apply_half_fmz_zero((ra, rb), rc, rhs);
        }
        if ftz {
            lhs = self.flush_half_or_f32(lhs, promoted);
            rhs = self.flush_half_or_f32(rhs, promoted);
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
        let promoted = cfg.swz_a == HalfSwizzle::F32 || cfg.swz_b == HalfSwizzle::F32;
        let a = self.extract_half2(src_a, cfg.swz_a);
        let b = self.extract_half2(src_b, cfg.swz_b);
        let (la, ra) = self.apply_half_mods(a, cfg.mods_a, cfg.ftz, promoted);
        let (lb, rb) = self.apply_half_mods(b, cfg.mods_b, cfg.ftz, promoted);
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
        let promoted = cfg.swz_a == HalfSwizzle::F32 || cfg.swz_b == HalfSwizzle::F32;
        let a = self.extract_half2(src_a, cfg.swz_a);
        let b = self.extract_half2(src_b, cfg.swz_b);
        let (la, ra) = self.apply_half_mods(a, cfg.mods_a, cfg.ftz, promoted);
        let (lb, rb) = self.apply_half_mods(b, cfg.mods_b, cfg.ftz, promoted);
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
                sat: bit_set(raw, 52),
                prec: if bit_set(raw, 55) {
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
                bit_set(raw, 32),
                FpMods::from_bits(raw, 30, 31),
                HalfSwizzle::from_bits(raw >> 28),
            ),
            MaxwellOpcode::Hadd2Cbuf => (
                self.read_cbuf_u32(raw, off)?,
                bit_set(raw, 52),
                FpMods::from_bits(raw, 54, 56),
                HalfSwizzle::F32,
            ),
            _ => (
                self.const_u32(decode_fp16_imm20(raw)),
                bit_set(raw, 52),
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
            prec: if bit_set(raw, 39) {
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
                sat: bit_set(raw, 52),
                prec: HalfPrecision::from_bits(raw >> 55, off)?,
            };
            self.lower_hmul2_core(raw, imm, cfg, guard);
            return Ok(());
        }
        let (src_b, sat, mods_a, mods_b, swz_b) = match opcode {
            MaxwellOpcode::Hmul2Reg => (
                self.read_u32(reg_field(raw, 20)),
                bit_set(raw, 32),
                FpMods {
                    abs: bit_set(raw, 44),
                    neg: false,
                },
                FpMods::from_bits(raw, 30, 31),
                HalfSwizzle::from_bits(raw >> 28),
            ),
            MaxwellOpcode::Hmul2Cbuf => (
                self.read_cbuf_u32(raw, off)?,
                bit_set(raw, 52),
                FpMods::from_bits(raw, 44, 43),
                FpMods {
                    abs: bit_set(raw, 54),
                    neg: false,
                },
                HalfSwizzle::F32,
            ),
            _ => (
                self.const_u32(decode_fp16_imm20(raw)),
                bit_set(raw, 52),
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
                neg_c: bit_set(raw, 52),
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
                    neg_b: bit_set(raw, 31),
                    neg_c: bit_set(raw, 30),
                    sat: bit_set(raw, 32),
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
                    neg_b: bit_set(raw, 56),
                    neg_c: bit_set(raw, 51),
                    sat: bit_set(raw, 52),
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
                    neg_b: bit_set(raw, 56),
                    neg_c: bit_set(raw, 51),
                    sat: bit_set(raw, 52),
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
                    neg_c: bit_set(raw, 51),
                    sat: bit_set(raw, 52),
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
                        bit_set(raw, 49),
                        bit_set(raw, 50),
                        FpMods::from_bits(raw, 30, 31),
                        (raw >> 35) & 0xF,
                        HalfSwizzle::from_bits(raw >> 28),
                    ),
                    MaxwellOpcode::Hset2Cbuf => (
                        self.read_cbuf_u32(raw, off)?,
                        bit_set(raw, 53),
                        bit_set(raw, 54),
                        FpMods::neg_only(raw, 56),
                        (raw >> 49) & 0xF,
                        HalfSwizzle::F32,
                    ),
                    _ => (
                        self.const_u32(decode_fp16_imm20(raw)),
                        bit_set(raw, 53),
                        bit_set(raw, 54),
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
                        bit_set(raw, 49),
                    ),
                    MaxwellOpcode::Hsetp2Cbuf => (
                        self.read_cbuf_u32(raw, off)?,
                        FpMods::from_bits(raw, 54, 56),
                        HalfSwizzle::F32,
                        (raw >> 49) & 0xF,
                        bit_set(raw, 53),
                    ),
                    _ => (
                        self.const_u32(decode_fp16_imm20(raw)),
                        FpMods {
                            abs: false,
                            neg: false,
                        },
                        HalfSwizzle::H1H0,
                        (raw >> 49) & 0xF,
                        bit_set(raw, 53),
                    ),
                };
                let cfg = HalfCmpCfg {
                    swz_a: HalfSwizzle::from_bits(raw >> 47),
                    swz_b,
                    mods_a: FpMods::from_bits(raw, 44, 43),
                    mods_b,
                    cmp_op,
                    ftz: bit_set(raw, 6),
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
    use super::{HalfMerge, HalfPrecision, HalfSwizzle, bit_set, decode_fp16_imm20};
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

    fn count_f32_subnorm(insts: &[Inst]) -> usize {
        insts
            .iter()
            .filter(|i| matches!(i, Inst::ConstU32(0x0080_0000)))
            .count()
    }

    fn count_half_subnorm(insts: &[Inst]) -> usize {
        insts
            .iter()
            .filter(|i| matches!(i, Inst::ConstU32(0x3880_0000)))
            .count()
    }

    fn count_sat(insts: &[Inst]) -> usize {
        let one_bits = 1.0_f32.to_bits();
        insts
            .iter()
            .filter(|i| matches!(i, Inst::ConstF32(b) if *b == one_bits))
            .count()
    }

    #[test]
    fn fp16_helpers_decode_imm20_merge_swizzle_precision() {
        assert!(!bit_set(0xFFFF_FFFF_FFFF_FFFE, 0));
        assert!(bit_set(1u64 << 37, 37));
        // low=0x0F0 (1.0h=0x3C00), neg_low=1, high=0x100 (2.0h=0x4000), neg_high=1
        let raw = (0x0F0u64 << 20) | (1u64 << 29) | (0x100u64 << 30) | (1u64 << 56);
        assert_eq!(decode_fp16_imm20(raw), 0xC000_BC00);
        assert_eq!(decode_fp16_imm20(0), 0);
        // Verify all 4 merge & swizzle discriminants with upper bits set (catches & -> | / ^).
        assert_eq!(HalfMerge::from_bits(0x4), HalfMerge::H1H0);
        assert_eq!(HalfMerge::from_bits(0x5), HalfMerge::F32);
        assert_eq!(HalfMerge::from_bits(0x6), HalfMerge::MrgH0);
        assert_eq!(HalfMerge::from_bits(0x7), HalfMerge::MrgH1);
        assert_eq!(HalfSwizzle::from_bits(0x4), HalfSwizzle::H1H0);
        assert_eq!(HalfSwizzle::from_bits(0x5), HalfSwizzle::F32);
        assert_eq!(HalfSwizzle::from_bits(0x6), HalfSwizzle::H0H0);
        assert_eq!(HalfSwizzle::from_bits(0x7), HalfSwizzle::H1H1);
        assert!(!HalfPrecision::None.flushes_subnormals());
        assert!(HalfPrecision::Ftz.flushes_subnormals());
        assert!(HalfPrecision::Fmz.flushes_subnormals());
        assert_eq!(HalfPrecision::from_bits(0, 0).unwrap(), HalfPrecision::None);
        assert_eq!(HalfPrecision::from_bits(1, 0).unwrap(), HalfPrecision::Ftz);
        assert_eq!(HalfPrecision::from_bits(2, 0).unwrap(), HalfPrecision::Fmz);
        assert!(HalfPrecision::from_bits(3, 0).is_err());
    }

    #[test]
    fn hadd2_all_forms_swizzles_merges_and_ftz_sat() {
        // Base HADD2 reg (H1_H0, no ftz, no sat, no mods).
        let base_reg = (0x5D10u64 << 48) | (2u64 << 20) | PT | (1u64 << 8);
        let ir0 = lower_fs(&[base_reg, EXIT]).unwrap();
        assert_eq!(count_half_subnorm(&ir0), 0);
        assert_eq!(count_f32_subnorm(&ir0), 0);
        assert_eq!(count_sat(&ir0), 0);
        assert!(ir0.iter().any(|i| matches!(i, Inst::PackHalf2x16(_, _))));
        assert!(!ir0.contains(&Inst::ConstU32(0xFFFF_0000)));
        assert_eq!(
            ir0.iter()
                .filter(|i| matches!(i, Inst::UnpackHalf2x16 { high: false, .. }))
                .count(),
            2
        );
        assert_eq!(
            ir0.iter()
                .filter(|i| matches!(i, Inst::UnpackHalf2x16 { high: true, .. }))
                .count(),
            2
        );

        // HADD2 reg: swz_a=H0_H0 (2<<47), merge=MRG_H0 (2<<49), swz_b=H1_H1 (3<<28), ftz=39, sat=32.
        let reg =
            base_reg | (2u64 << 49) | (2u64 << 47) | (1u64 << 39) | (1u64 << 32) | (3u64 << 28);
        let ir = lower_fs(&[reg, EXIT]).unwrap();
        assert_eq!(count_half_subnorm(&ir), 6);
        assert_eq!(count_f32_subnorm(&ir), 0);
        assert_eq!(count_sat(&ir), 2);
        assert!(ir.contains(&Inst::ConstU32(0xFFFF_0000)));
        assert_eq!(
            ir.iter()
                .filter(|i| matches!(i, Inst::UnpackHalf2x16 { high: false, .. }))
                .count(),
            1
        );
        assert_eq!(
            ir.iter()
                .filter(|i| matches!(i, Inst::UnpackHalf2x16 { high: true, .. }))
                .count(),
            1
        );

        // HADD2 cbuf (swz_b forced F32, Merge::F32 -> PackHalf2x16 + UnpackHalf2x16(lo) + BitcastF32ToU32, sat=52).
        let cbuf =
            (0x7A80u64 << 48) | (1u64 << 52) | (1u64 << 49) | (4u64 << 20) | PT | (1u64 << 8);
        let ic = lower_fs(&[cbuf, EXIT]).unwrap();
        assert!(ic.iter().any(|i| matches!(
            i,
            Inst::LoadCbuf {
                binding: 0,
                byte_offset: 16
            }
        )));
        assert!(ic.iter().any(|i| matches!(i, Inst::PackHalf2x16(_, _))));
        assert!(ic.iter().any(|i| matches!(i, Inst::BitcastF32ToU32(_))));
        assert_eq!(count_sat(&ic), 2);
        let ic_nosat = lower_fs(&[cbuf & !(1u64 << 52), EXIT]).unwrap();
        assert_eq!(count_sat(&ic_nosat), 0);

        // HADD2 imm + MRG_H1 + sat=52.
        let imm =
            (0x7A00u64 << 48) | (1u64 << 52) | (3u64 << 49) | (0x0F0u64 << 20) | PT | (1u64 << 8);
        let ii = lower_fs(&[imm, EXIT]).unwrap();
        assert!(ii.contains(&Inst::ConstU32(0x3C00)));
        assert!(ii.contains(&Inst::ConstU32(0xFFFF_0000)));
        assert_eq!(count_sat(&ii), 2);

        // HADD2_32I: swz_a=F32 (1<<53), ftz=55, sat=52, neg_a=56 vs plain.
        let i32_plain = (0x2C00u64 << 48) | (0x3C00_3C00u64 << 20) | PT | (1u64 << 8);
        let i3p = lower_fs(&[i32_plain, EXIT]).unwrap();
        assert_eq!(count_half_subnorm(&i3p), 0);
        assert_eq!(count_f32_subnorm(&i3p), 0);
        assert_eq!(count_sat(&i3p), 0);
        assert_eq!(
            i3p.iter()
                .filter(|i| matches!(i, Inst::UnpackHalf2x16 { .. }))
                .count(),
            4
        );
        let i32_full = i32_plain | (1u64 << 56) | (1u64 << 55) | (1u64 << 53) | (1u64 << 52);
        let i3f = lower_fs(&[i32_full, EXIT]).unwrap();
        // swz_a=F32 promotes to F32 domain -> F32 FTZ (0x0080_0000), not half FTZ.
        assert_eq!(count_f32_subnorm(&i3f), 6);
        assert_eq!(count_half_subnorm(&i3f), 0);
        assert_eq!(count_sat(&i3f), 2);
        assert_eq!(
            i3f.iter()
                .filter(|i| matches!(i, Inst::UnpackHalf2x16 { .. }))
                .count(),
            2
        );
    }

    #[test]
    fn hmul2_all_forms_fmz_sat_and_modifiers() {
        // HMUL2 reg: FMZ without sat emits LogicalOr, with sat omits LogicalOr.
        let hmul_reg = (0x5D08u64 << 48) | (2u64 << 39) | (2u64 << 20) | PT | (1u64 << 8);
        let im_fmz = lower_fs(&[hmul_reg, EXIT]).unwrap();
        assert!(im_fmz.iter().any(|i| matches!(i, Inst::LogicalOr(_, _))));
        assert_eq!(count_half_subnorm(&im_fmz), 6);
        assert_eq!(count_f32_subnorm(&im_fmz), 0);
        assert_eq!(count_sat(&im_fmz), 0);
        let im_sat = lower_fs(&[hmul_reg | (1u64 << 32), EXIT]).unwrap();
        assert!(!im_sat.iter().any(|i| matches!(i, Inst::LogicalOr(_, _))));
        assert_eq!(count_sat(&im_sat), 2);
        let im_none = lower_fs(&[hmul_reg & !(3u64 << 39), EXIT]).unwrap();
        assert!(!im_none.iter().any(|i| matches!(i, Inst::LogicalOr(_, _))));
        assert_eq!(count_half_subnorm(&im_none), 0);
        assert_eq!(count_f32_subnorm(&im_none), 0);
        // HMUL2 reg abs_a (44) vs none; swz_b=F32 (1<<28), swz_a=F32 (1<<47), merge=F32 (1<<49).
        let im_abs = lower_fs(&[hmul_reg | (1u64 << 44) | (1u64 << 28), EXIT]).unwrap();
        assert_eq!(
            im_abs.iter().filter(|i| matches!(i, Inst::FAbs(_))).count(),
            2
        );
        assert_eq!(
            im_abs
                .iter()
                .filter(|i| matches!(i, Inst::UnpackHalf2x16 { .. }))
                .count(),
            2
        );
        assert_eq!(count_f32_subnorm(&im_abs), 6);
        assert_eq!(
            im_fmz.iter().filter(|i| matches!(i, Inst::FAbs(_))).count(),
            0
        );
        let im_f32 = lower_fs(&[hmul_reg | (1u64 << 49) | (1u64 << 47), EXIT]).unwrap();
        assert!(im_f32.iter().any(|i| matches!(i, Inst::PackHalf2x16(_, _))));
        assert_eq!(
            im_f32
                .iter()
                .filter(|i| matches!(i, Inst::UnpackHalf2x16 { .. }))
                .count(),
            3 // 2 from src_b H1_H0 + 1 from Merge::F32 FP16 round-trip
        );

        // HMUL2 cbuf: abs_b=54, sat=52.
        let hmul_cbuf = (0x7880u64 << 48) | (4u64 << 20) | PT | (1u64 << 8);
        let ic0 = lower_fs(&[hmul_cbuf, EXIT]).unwrap();
        assert_eq!(ic0.iter().filter(|i| matches!(i, Inst::FAbs(_))).count(), 0);
        assert_eq!(count_sat(&ic0), 0);
        let ic1 = lower_fs(&[hmul_cbuf | (1u64 << 54) | (1u64 << 52), EXIT]).unwrap();
        assert_eq!(ic1.iter().filter(|i| matches!(i, Inst::FAbs(_))).count(), 2);
        assert_eq!(count_sat(&ic1), 2);

        // HMUL2 imm: sat=52 vs plain.
        let hmul_imm = (0x7800u64 << 48) | (0x0F0u64 << 20) | PT | (1u64 << 8);
        assert_eq!(count_sat(&lower_fs(&[hmul_imm, EXIT]).unwrap()), 0);
        assert_eq!(
            count_sat(&lower_fs(&[hmul_imm | (1u64 << 52), EXIT]).unwrap()),
            2
        );

        // HMUL2_32I: swz_a=F32 (1<<53), sat=52, prec=FMZ (2<<55).
        let hmul_32i = (0x2A00u64 << 48) | (0x3C00_3C00u64 << 20) | PT | (1u64 << 8);
        let i3_0 = lower_fs(&[hmul_32i, EXIT]).unwrap();
        assert_eq!(count_sat(&i3_0), 0);
        assert!(!i3_0.iter().any(|i| matches!(i, Inst::LogicalOr(_, _))));
        let i3_1 = lower_fs(&[hmul_32i | (2u64 << 55) | (1u64 << 53), EXIT]).unwrap();
        assert!(i3_1.iter().any(|i| matches!(i, Inst::LogicalOr(_, _))));
        assert_eq!(
            i3_1.iter()
                .filter(|i| matches!(i, Inst::UnpackHalf2x16 { .. }))
                .count(),
            2
        );
        let sat_32i = lower_fs(&[hmul_32i | (1u64 << 52), EXIT]).unwrap();
        assert_eq!(count_sat(&sat_32i), 2);

        // Invalid HalfPrecision == 3 must fail closed.
        assert!(matches!(
            lower_fs(&[(0x5D08u64 << 48) | (3u64 << 39) | PT, EXIT]),
            Err(ShaderError::UnsupportedFeature { .. })
        ));
    }

    #[test]
    fn hfma2_all_forms_fmz_sat_neg_swizzles_and_fail_closed() {
        // HFMA2 reg: FMZ without sat -> LogicalOr; with sat -> no LogicalOr; neg_b=31, neg_c=30, swz_b=F32(28), swz_c=F32(35).
        let reg = (0x5D00u64 << 48) | (3u64 << 39) | (2u64 << 20) | PT | (1u64 << 8);
        let r0 = lower_fs(&[reg, EXIT]).unwrap();
        assert!(!r0.iter().any(|i| matches!(i, Inst::LogicalOr(_, _))));
        assert_eq!(r0.iter().filter(|i| matches!(i, Inst::FNeg(_))).count(), 0);
        assert_eq!(count_sat(&r0), 0);
        assert_eq!(
            r0.iter()
                .filter(|i| matches!(i, Inst::UnpackHalf2x16 { .. }))
                .count(),
            6
        );
        let r_fmz = lower_fs(&[
            reg | (2u64 << 37) | (1u64 << 31) | (1u64 << 30) | (1u64 << 28) | (1u64 << 35),
            EXIT,
        ])
        .unwrap();
        assert!(r_fmz.iter().any(|i| matches!(i, Inst::LogicalOr(_, _))));
        assert_eq!(
            r_fmz.iter().filter(|i| matches!(i, Inst::FNeg(_))).count(),
            4
        );
        assert_eq!(
            r_fmz
                .iter()
                .filter(|i| matches!(i, Inst::UnpackHalf2x16 { .. }))
                .count(),
            2
        );
        let r_sat = lower_fs(&[reg | (2u64 << 37) | (1u64 << 32), EXIT]).unwrap();
        assert!(!r_sat.iter().any(|i| matches!(i, Inst::LogicalOr(_, _))));
        assert_eq!(count_sat(&r_sat), 2);
        assert_eq!(count_half_subnorm(&r_sat), 8);
        assert_eq!(count_f32_subnorm(&r_sat), 0);
        for prom_bit in [47u32, 28, 35] {
            let rp = lower_fs(&[reg | (1u64 << 37) | (1u64 << prom_bit), EXIT]).unwrap();
            assert_eq!(count_f32_subnorm(&rp), 8);
            assert_eq!(count_half_subnorm(&rp), 0);
        }
        let r_f32 = lower_fs(&[reg | (1u64 << 49) | (1u64 << 47), EXIT]).unwrap();
        assert!(r_f32.iter().any(|i| matches!(i, Inst::PackHalf2x16(_, _))));
        assert_eq!(
            r_f32
                .iter()
                .filter(|i| matches!(i, Inst::UnpackHalf2x16 { .. }))
                .count(),
            5 // 4 from src_b/src_c H1_H0 + 1 from Merge::F32 FP16 round-trip
        );

        // HFMA2 rc (swz_b=53, neg_b=56, neg_c=51, sat=52, prec=57) and cr (swz_c=53, neg_b=56, neg_c=51, sat=52, prec=57).
        let rc = (0x6080u64 << 48) | (3u64 << 39) | (4u64 << 20) | PT | (1u64 << 8);
        let rc0 = lower_fs(&[rc, EXIT]).unwrap();
        assert_eq!(rc0.iter().filter(|i| matches!(i, Inst::FNeg(_))).count(), 0);
        assert_eq!(count_sat(&rc0), 0);
        let rc1 = lower_fs(&[
            rc | (2u64 << 57) | (1u64 << 56) | (1u64 << 53) | (1u64 << 51),
            EXIT,
        ])
        .unwrap();
        assert!(rc1.iter().any(|i| matches!(i, Inst::LogicalOr(_, _))));
        assert_eq!(rc1.iter().filter(|i| matches!(i, Inst::FNeg(_))).count(), 4);
        assert_eq!(
            rc1.iter()
                .filter(|i| matches!(i, Inst::UnpackHalf2x16 { .. }))
                .count(),
            2
        );
        assert_eq!(count_sat(&lower_fs(&[rc | (1u64 << 52), EXIT]).unwrap()), 2);

        let cr = (0x7080u64 << 48) | (3u64 << 39) | (4u64 << 20) | PT | (1u64 << 8);
        let cr0 = lower_fs(&[cr, EXIT]).unwrap();
        assert_eq!(cr0.iter().filter(|i| matches!(i, Inst::FNeg(_))).count(), 0);
        let cr1 = lower_fs(&[
            cr | (2u64 << 57) | (1u64 << 56) | (1u64 << 53) | (1u64 << 51),
            EXIT,
        ])
        .unwrap();
        assert!(cr1.iter().any(|i| matches!(i, Inst::LogicalOr(_, _))));
        assert_eq!(cr1.iter().filter(|i| matches!(i, Inst::FNeg(_))).count(), 4);
        assert_eq!(
            cr1.iter()
                .filter(|i| matches!(i, Inst::UnpackHalf2x16 { .. }))
                .count(),
            2
        );
        assert_eq!(count_sat(&lower_fs(&[cr | (1u64 << 52), EXIT]).unwrap()), 2);

        // HFMA2 imm (swz_c=53, neg_c=51, sat=52, prec=57) and HFMA2_32I (swz_a=53, neg_c=52, prec=55).
        let imm = (0x7000u64 << 48) | (3u64 << 39) | (0x0F0u64 << 20) | PT | (1u64 << 8);
        let im0 = lower_fs(&[imm, EXIT]).unwrap();
        assert_eq!(im0.iter().filter(|i| matches!(i, Inst::FNeg(_))).count(), 0);
        let im1 = lower_fs(&[imm | (2u64 << 57) | (1u64 << 53) | (1u64 << 51), EXIT]).unwrap();
        assert!(im1.iter().any(|i| matches!(i, Inst::LogicalOr(_, _))));
        assert_eq!(im1.iter().filter(|i| matches!(i, Inst::FNeg(_))).count(), 2);
        assert_eq!(
            im1.iter()
                .filter(|i| matches!(i, Inst::UnpackHalf2x16 { .. }))
                .count(),
            4
        );
        assert_eq!(
            count_sat(&lower_fs(&[imm | (1u64 << 52), EXIT]).unwrap()),
            2
        );

        let i32 = (0x2800u64 << 48) | (0x3C00_3C00u64 << 20) | PT | (1u64 << 8) | 5;
        let i3_0 = lower_fs(&[i32, EXIT]).unwrap();
        assert_eq!(
            i3_0.iter().filter(|i| matches!(i, Inst::FNeg(_))).count(),
            0
        );
        let i3_1 = lower_fs(&[i32 | (2u64 << 55) | (1u64 << 53) | (1u64 << 52), EXIT]).unwrap();
        assert!(i3_1.iter().any(|i| matches!(i, Inst::LogicalOr(_, _))));
        assert_eq!(
            i3_1.iter().filter(|i| matches!(i, Inst::FNeg(_))).count(),
            2
        );
        assert_eq!(
            i3_1.iter()
                .filter(|i| matches!(i, Inst::UnpackHalf2x16 { .. }))
                .count(),
            4
        );

        for bad in [
            (0x5D00u64 << 48) | (3u64 << 37) | PT,
            (0x2800u64 << 48) | (3u64 << 55) | PT,
        ] {
            assert!(matches!(
                lower_fs(&[bad, EXIT]),
                Err(ShaderError::UnsupportedFeature { .. })
            ));
        }
    }

    #[test]
    fn hset2_and_hsetp2_all_forms_bf_h_and_ftz_bop() {
        // HSET2 reg: bf=49, ftz=50, cmp_op=4 (GT at [38:35]), bop=1 (OR at [46:45]), swz_b=F32(28).
        let hset_reg =
            (0x5D18u64 << 48) | (7u64 << 39) | (4u64 << 35) | (2u64 << 20) | PT | (1u64 << 8);
        let hr0 = lower_fs(&[hset_reg, EXIT]).unwrap();
        assert!(hr0.contains(&Inst::ConstU32(0xFFFF)));
        assert_eq!(count_half_subnorm(&hr0), 0);
        assert_eq!(count_f32_subnorm(&hr0), 0);
        assert!(hr0.iter().any(|i| matches!(i, Inst::LogicalAnd(_, _))));
        assert!(
            hr0.iter()
                .any(|i| matches!(i, Inst::CmpF32 { op: CmpOp::Gt, .. }))
        );
        let hr_swz_a = lower_fs(&[hset_reg | (1u64 << 47), EXIT]).unwrap();
        assert_eq!(
            hr_swz_a
                .iter()
                .filter(|i| matches!(i, Inst::UnpackHalf2x16 { .. }))
                .count(),
            2
        );
        let hr1 = lower_fs(&[
            hset_reg | (1u64 << 50) | (1u64 << 49) | (1u64 << 45) | (1u64 << 28),
            EXIT,
        ])
        .unwrap();
        assert!(hr1.contains(&Inst::ConstU32(0x3C00)));
        assert!(hr1.contains(&Inst::ConstU32(0x3C00 << 16)));
        // hr1 sets swz_b=F32 (1<<28) -> promoted to F32 FTZ.
        assert_eq!(count_f32_subnorm(&hr1), 4);
        assert_eq!(count_half_subnorm(&hr1), 0);
        assert!(hr1.iter().any(|i| matches!(i, Inst::LogicalOr(_, _))));
        assert_eq!(
            hr1.iter()
                .filter(|i| matches!(i, Inst::UnpackHalf2x16 { .. }))
                .count(),
            2
        );

        // HSET2 cbuf (bf=53, ftz=54, cmp_op=[52:49]=2 EQ) and imm (bf=53, ftz=54, cmp_op=[52:49]=1 LT).
        let hset_cbuf =
            (0x7C80u64 << 48) | (2u64 << 49) | (7u64 << 39) | (4u64 << 20) | PT | (1u64 << 8);
        let hc0 = lower_fs(&[hset_cbuf, EXIT]).unwrap();
        assert!(hc0.contains(&Inst::ConstU32(0xFFFF)));
        assert!(hc0.iter().any(|i| matches!(
            i,
            Inst::LoadCbuf {
                binding: 0,
                byte_offset: 16
            }
        )));
        assert_eq!(count_f32_subnorm(&hc0), 0);
        assert_eq!(count_half_subnorm(&hc0), 0);
        let hc1 = lower_fs(&[hset_cbuf | (1u64 << 54) | (1u64 << 53), EXIT]).unwrap();
        assert!(hc1.contains(&Inst::ConstU32(0x3C00)));
        assert_eq!(count_f32_subnorm(&hc1), 4);
        assert_eq!(count_half_subnorm(&hc1), 0);
        assert!(
            hc1.iter()
                .any(|i| matches!(i, Inst::CmpF32 { op: CmpOp::Eq, .. }))
        );

        let hset_imm =
            (0x7C00u64 << 48) | (1u64 << 49) | (7u64 << 39) | (0x0F0u64 << 20) | PT | (1u64 << 8);
        let hi0 = lower_fs(&[hset_imm, EXIT]).unwrap();
        assert!(hi0.contains(&Inst::ConstU32(0xFFFF)));
        assert_eq!(count_half_subnorm(&hi0), 0);
        let hi1 = lower_fs(&[hset_imm | (1u64 << 54) | (1u64 << 53), EXIT]).unwrap();
        assert!(hi1.contains(&Inst::ConstU32(0x3C00)));
        assert_eq!(count_half_subnorm(&hi1), 4);
        assert_eq!(count_f32_subnorm(&hi1), 0);
        assert!(
            hi1.iter()
                .any(|i| matches!(i, Inst::CmpF32 { op: CmpOp::Lt, .. }))
        );
    }

    #[test]
    fn hsetp2_all_forms_h_and_ftz_bop() {
        // HSETP2 reg: h_and=49, ftz=6, dest_a=P1 (1<<3), dest_b=P2 (2), bop=1 (OR at 45), swz_b=F32(28).
        let sel_p1 = (0x5CA0u64 << 48) | (1u64 << 39) | PT | (1u64 << 20);
        let sel_p2 = (0x5CA0u64 << 48) | (2u64 << 39) | PT | (1u64 << 20) | 1;
        let hp_reg = (0x5D20u64 << 48)
            | (7u64 << 39)
            | (1u64 << 35)
            | (2u64 << 20)
            | PT
            | (1u64 << 8)
            | (1u64 << 3)
            | 2;
        let hp0 = lower_fs(&[hp_reg, sel_p1, sel_p2, EXIT]).unwrap();
        assert!(!hp0.iter().any(|i| matches!(i, Inst::LogicalNot(_))));
        assert_eq!(
            hp0.iter()
                .filter(|i| matches!(i, Inst::ConstBool(false)))
                .count(),
            1
        );
        assert!(
            hp0.iter()
                .any(|i| matches!(i, Inst::CmpF32 { op: CmpOp::Lt, .. }))
        );
        assert_eq!(count_half_subnorm(&hp0), 0);
        assert_eq!(count_f32_subnorm(&hp0), 0);
        let pred_swz_a = lower_fs(&[hp_reg | (1u64 << 47) | (1u64 << 6), EXIT]).unwrap();
        assert_eq!(
            pred_swz_a
                .iter()
                .filter(|i| matches!(i, Inst::UnpackHalf2x16 { .. }))
                .count(),
            2
        );
        assert_eq!(count_f32_subnorm(&pred_swz_a), 4);
        assert_eq!(count_half_subnorm(&pred_swz_a), 0);
        let pred_half_ftz = lower_fs(&[hp_reg | (1u64 << 6), EXIT]).unwrap();
        assert_eq!(count_half_subnorm(&pred_half_ftz), 4);
        assert_eq!(count_f32_subnorm(&pred_half_ftz), 0);
        let hp1 = lower_fs(&[
            hp_reg | (1u64 << 49) | (1u64 << 45) | (1u64 << 28) | (1u64 << 6),
            sel_p1,
            sel_p2,
            EXIT,
        ])
        .unwrap();
        assert!(hp1.iter().any(|i| matches!(i, Inst::LogicalNot(_))));
        assert!(hp1.iter().any(|i| matches!(i, Inst::LogicalOr(_, _))));
        // hp1 sets swz_b=F32 (1<<28) -> promoted to F32 FTZ.
        assert_eq!(count_f32_subnorm(&hp1), 4);
        assert_eq!(count_half_subnorm(&hp1), 0);
        assert_eq!(
            hp1.iter()
                .filter(|i| matches!(i, Inst::UnpackHalf2x16 { .. }))
                .count(),
            2
        );

        // HSETP2 cbuf (h_and=53, cmp_op=4 GT) and imm (h_and=53, cmp_op=2 EQ).
        let pred_cbuf = (0x7E80u64 << 48)
            | (4u64 << 49)
            | (7u64 << 39)
            | (4u64 << 20)
            | PT
            | (1u64 << 8)
            | (1u64 << 3)
            | 2;
        let pc0 = lower_fs(&[pred_cbuf, sel_p1, sel_p2, EXIT]).unwrap();
        assert!(!pc0.iter().any(|i| matches!(i, Inst::LogicalNot(_))));
        assert!(pc0.iter().any(|i| matches!(
            i,
            Inst::LoadCbuf {
                binding: 0,
                byte_offset: 16
            }
        )));
        assert!(
            pc0.iter()
                .any(|i| matches!(i, Inst::CmpF32 { op: CmpOp::Gt, .. }))
        );
        let pc1 = lower_fs(&[pred_cbuf | (1u64 << 53), sel_p1, sel_p2, EXIT]).unwrap();
        assert!(pc1.iter().any(|i| matches!(i, Inst::LogicalNot(_))));

        let pred_imm = (0x7E00u64 << 48)
            | (2u64 << 49)
            | (7u64 << 39)
            | (0x0F0u64 << 20)
            | PT
            | (1u64 << 8)
            | (1u64 << 3)
            | 2;
        let pi0 = lower_fs(&[pred_imm, sel_p1, sel_p2, EXIT]).unwrap();
        assert!(!pi0.iter().any(|i| matches!(i, Inst::LogicalNot(_))));
        assert!(
            pi0.iter()
                .any(|i| matches!(i, Inst::CmpF32 { op: CmpOp::Eq, .. }))
        );
        let pi1 = lower_fs(&[pred_imm | (1u64 << 53), sel_p1, sel_p2, EXIT]).unwrap();
        assert!(pi1.iter().any(|i| matches!(i, Inst::LogicalNot(_))));
    }
}
