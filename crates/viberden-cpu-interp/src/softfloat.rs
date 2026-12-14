//! Pure-Rust IEEE 754 binary32 (`u32`) and binary64 (`u64`) software floating-point arithmetic.
//!
//! Implements exact `FPCR.RMode` rounding (all four IEEE 754 modes) and `FPCR.DN` NaN propagation
//! matching ARMv8-A AArch64 semantics (`FPMulAdd`, `FPProcessNaN`, `FPProcessNaNs`, `FPMaxNum`).
//! Keeps `#![forbid(unsafe_code)]` with zero host FPU rounding-mode dependencies.

use std::cmp::Ordering;

use viberden_types::cpu::{FpRoundingMode, Fpsr, u128_to_le_u64_pair};

/// Canonical AArch64 default quiet NaN for binary32.
pub(crate) const DEFAULT_NAN_F32: u32 = 0x7FC0_0000;
/// Canonical AArch64 default quiet NaN for binary64.
pub(crate) const DEFAULT_NAN_F64: u64 = 0x7FF8_0000_0000_0000;

const SIGN_F32: u32 = 0x8000_0000;
const INF_F32: u32 = 0x7F80_0000;
const MAX_FINITE_F32: u32 = 0x7F7F_FFFF;
const QNAN_BIT_F32: u32 = 0x0040_0000;
const FRAC_MASK_F32: u32 = 0x007F_FFFF;
const PAYLOAD_MASK_F32: u32 = 0x003F_FFFF;

const SIGN_F64: u64 = 0x8000_0000_0000_0000;
const INF_F64: u64 = 0x7FF0_0000_0000_0000;
const MAX_FINITE_F64: u64 = 0x7FEF_FFFF_FFFF_FFFF;
const QNAN_BIT_F64: u64 = 0x0008_0000_0000_0000;
const FRAC_MASK_F64: u64 = 0x000F_FFFF_FFFF_FFFF;
const PAYLOAD_MASK_F64: u64 = 0x0007_FFFF_FFFF_FFFF;

/// Rounding mode for `FRINT{N,P,M,Z,A,X,I}`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum FrintMode {
    TieEven,
    PlusInfinity,
    MinusInfinity,
    Zero,
    TieAway,
}

impl From<FpRoundingMode> for FrintMode {
    fn from(mode: FpRoundingMode) -> Self {
        match mode {
            FpRoundingMode::TieEven => Self::TieEven,
            FpRoundingMode::PlusInfinity => Self::PlusInfinity,
            FpRoundingMode::MinusInfinity => Self::MinusInfinity,
            FpRoundingMode::Zero => Self::Zero,
        }
    }
}

/// Normalized finite non-zero significand (`implicit 1` at bit 23 for `f32`, bit 52 for `f64`).
#[derive(Clone, Copy)]
struct Finite {
    sign: bool,
    exp: i32,
    sig: u64,
}

/// Decoded non-NaN IEEE 754 floating-point value.
#[derive(Clone, Copy)]
enum Unpacked {
    Zero(bool),
    Inf(bool),
    Finite(Finite),
}

/// Unsigned 192-bit integer in big-endian limb order for exact `f64` fused multiply-add.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
#[cfg_attr(test, derive(Debug))]
struct U192 {
    hi: u64,
    mid: u64,
    lo: u64,
}

impl U192 {
    /// Shifts a 106-bit `prod` (MSB at bit 105) left by 85 bits so MSB lands at bit 190.
    const fn from_prod_shl85(prod: u128) -> Self {
        let [lo64, hi64] = u128_to_le_u64_pair(prod);
        Self {
            hi: (hi64 << 21).wrapping_add(lo64 >> 43),
            mid: lo64 << 21,
            lo: 0,
        }
    }

    /// Shifts a 53-bit `sig` (MSB at bit 52) left by 138 bits so MSB lands at bit 190.
    const fn from_sig_shl138(sig: u64) -> Self {
        Self {
            hi: sig << 10,
            mid: 0,
            lo: 0,
        }
    }

    const fn add(self, rhs: Self) -> Self {
        let (lo, c0) = self.lo.overflowing_add(rhs.lo);
        let (mid0, c1a) = self.mid.overflowing_add(rhs.mid);
        let (mid, c1b) = mid0.overflowing_add(c0 as u64);
        let hi = self
            .hi
            .wrapping_add(rhs.hi)
            .wrapping_add((c1a || c1b) as u64);
        Self { hi, mid, lo }
    }

    const fn sub(self, rhs: Self) -> Self {
        let (lo, b0) = self.lo.overflowing_sub(rhs.lo);
        let (mid0, b1a) = self.mid.overflowing_sub(rhs.mid);
        let (mid, b1b) = mid0.overflowing_sub(b0 as u64);
        let hi = self
            .hi
            .wrapping_sub(rhs.hi)
            .wrapping_sub((b1a || b1b) as u64);
        Self { hi, mid, lo }
    }

    const fn shift_right_jam(self, shift: u32) -> Self {
        if shift == 0 {
            return self;
        }
        if shift >= 192 {
            let sticky = (self.hi != 0 || self.mid != 0 || self.lo != 0) as u64;
            return Self {
                hi: 0,
                mid: 0,
                lo: sticky,
            };
        }
        if shift < 64 {
            let inv = 64u32.wrapping_sub(shift);
            let jam = ((self.lo << inv) != 0) as u64;
            Self {
                hi: self.hi >> shift,
                mid: (self.mid >> shift).wrapping_add(self.hi << inv),
                lo: (self.lo >> shift).wrapping_add(self.mid << inv) | jam,
            }
        } else if shift == 64 {
            let jam = (self.lo != 0) as u64;
            Self {
                hi: 0,
                mid: self.hi,
                lo: self.mid | jam,
            }
        } else if shift < 128 {
            let k = shift.wrapping_sub(64);
            let inv = 64u32.wrapping_sub(k);
            let jam = (self.lo != 0 || (self.mid << inv) != 0) as u64;
            Self {
                hi: 0,
                mid: self.hi >> k,
                lo: (self.mid >> k).wrapping_add(self.hi << inv) | jam,
            }
        } else if shift == 128 {
            let jam = (self.lo != 0 || self.mid != 0) as u64;
            Self {
                hi: 0,
                mid: 0,
                lo: self.hi | jam,
            }
        } else {
            let k = shift.wrapping_sub(128);
            let inv = 64u32.wrapping_sub(k);
            let jam = (self.lo != 0 || self.mid != 0 || (self.hi << inv) != 0) as u64;
            Self {
                hi: 0,
                mid: 0,
                lo: (self.hi >> k) | jam,
            }
        }
    }

    const fn leading_zeros(self) -> u32 {
        if self.hi != 0 {
            self.hi.leading_zeros()
        } else if self.mid != 0 {
            64u32.wrapping_add(self.mid.leading_zeros())
        } else {
            128u32.wrapping_add(self.lo.leading_zeros())
        }
    }

    /// Normalizes MSB to bit 55 of a `u64`, jamming all lower shifted-out bits into bit 0.
    const fn extract_top56_jam(self, lz: u32) -> u64 {
        if let Some(shift) = lz.checked_sub(136) {
            self.lo << shift
        } else {
            self.shift_right_jam(136u32.wrapping_sub(lz)).lo
        }
    }
}

const fn is_nan_f32(bits: u32) -> bool {
    (bits & 0x7FFF_FFFF) > INF_F32
}

const fn is_snan_f32(bits: u32) -> bool {
    (bits & 0x7FC0_0000) == INF_F32 && (bits & PAYLOAD_MASK_F32) != 0
}

const fn is_qnan_f32(bits: u32) -> bool {
    (bits & DEFAULT_NAN_F32) == DEFAULT_NAN_F32
}

const fn is_inf_f32(bits: u32) -> bool {
    (bits & 0x7FFF_FFFF) == INF_F32
}

const fn is_zero_f32(bits: u32) -> bool {
    bits.trailing_zeros() >= 31
}

const fn quiet_nan_f32(bits: u32, dn: bool) -> u32 {
    if dn {
        DEFAULT_NAN_F32
    } else {
        bits | QNAN_BIT_F32
    }
}

const fn is_nan_f64(bits: u64) -> bool {
    (bits & 0x7FFF_FFFF_FFFF_FFFF) > INF_F64
}

const fn is_snan_f64(bits: u64) -> bool {
    (bits & 0x7FF8_0000_0000_0000) == INF_F64 && (bits & PAYLOAD_MASK_F64) != 0
}

const fn is_qnan_f64(bits: u64) -> bool {
    (bits & DEFAULT_NAN_F64) == DEFAULT_NAN_F64
}

const fn is_inf_f64(bits: u64) -> bool {
    (bits & 0x7FFF_FFFF_FFFF_FFFF) == INF_F64
}

const fn is_zero_f64(bits: u64) -> bool {
    bits.trailing_zeros() >= 63
}

const fn quiet_nan_f64(bits: u64, dn: bool) -> u64 {
    if dn {
        DEFAULT_NAN_F64
    } else {
        bits | QNAN_BIT_F64
    }
}

/// ARMv8-A `FPProcessNaN` for a single binary32 operand.
pub(crate) const fn process_nan_1_f32(op: u32, dn: bool) -> Option<u32> {
    if is_nan_f32(op) {
        Some(quiet_nan_f32(op, dn))
    } else {
        None
    }
}

/// ARMv8-A `FPProcessNaN` for a single binary64 operand.
pub(crate) const fn process_nan_1_f64(op: u64, dn: bool) -> Option<u64> {
    if is_nan_f64(op) {
        Some(quiet_nan_f64(op, dn))
    } else {
        None
    }
}

/// ARMv8-A `FPProcessNaNs` for two binary32 operands (`sNaN` priority in operand order, then `qNaN`).
pub(crate) const fn process_nans_2_f32(op1: u32, op2: u32, dn: bool) -> Option<u32> {
    if is_snan_f32(op1) {
        Some(quiet_nan_f32(op1, dn))
    } else if is_snan_f32(op2) {
        Some(quiet_nan_f32(op2, dn))
    } else if is_nan_f32(op1) {
        Some(quiet_nan_f32(op1, dn))
    } else if is_nan_f32(op2) {
        Some(quiet_nan_f32(op2, dn))
    } else {
        None
    }
}

/// ARMv8-A `FPProcessNaNs` for two binary64 operands (`sNaN` priority in operand order, then `qNaN`).
pub(crate) const fn process_nans_2_f64(op1: u64, op2: u64, dn: bool) -> Option<u64> {
    if is_snan_f64(op1) {
        Some(quiet_nan_f64(op1, dn))
    } else if is_snan_f64(op2) {
        Some(quiet_nan_f64(op2, dn))
    } else if is_nan_f64(op1) {
        Some(quiet_nan_f64(op1, dn))
    } else if is_nan_f64(op2) {
        Some(quiet_nan_f64(op2, dn))
    } else {
        None
    }
}

/// ARMv8-A `FPProcessNaNs3` for three binary32 operands (`addend, op_n, op_m`).
pub(crate) const fn process_nans_3_f32(op1: u32, op2: u32, op3: u32, dn: bool) -> Option<u32> {
    if is_snan_f32(op1) {
        Some(quiet_nan_f32(op1, dn))
    } else if is_snan_f32(op2) {
        Some(quiet_nan_f32(op2, dn))
    } else if is_snan_f32(op3) {
        Some(quiet_nan_f32(op3, dn))
    } else if is_nan_f32(op1) {
        Some(quiet_nan_f32(op1, dn))
    } else if is_nan_f32(op2) {
        Some(quiet_nan_f32(op2, dn))
    } else if is_nan_f32(op3) {
        Some(quiet_nan_f32(op3, dn))
    } else {
        None
    }
}

/// ARMv8-A `FPProcessNaNs3` for three binary64 operands (`addend, op_n, op_m`).
pub(crate) const fn process_nans_3_f64(op1: u64, op2: u64, op3: u64, dn: bool) -> Option<u64> {
    if is_snan_f64(op1) {
        Some(quiet_nan_f64(op1, dn))
    } else if is_snan_f64(op2) {
        Some(quiet_nan_f64(op2, dn))
    } else if is_snan_f64(op3) {
        Some(quiet_nan_f64(op3, dn))
    } else if is_nan_f64(op1) {
        Some(quiet_nan_f64(op1, dn))
    } else if is_nan_f64(op2) {
        Some(quiet_nan_f64(op2, dn))
    } else if is_nan_f64(op3) {
        Some(quiet_nan_f64(op3, dn))
    } else {
        None
    }
}

const fn shift_right_jam_u64(val: u64, shift: u32) -> u64 {
    if shift == 0 {
        val
    } else if shift >= 64 {
        (val != 0) as u64
    } else {
        let jam = ((val << 64u32.wrapping_sub(shift)) != 0) as u64;
        (val >> shift) | jam
    }
}

const fn shift_right_jam_u128(val: u128, shift: u32) -> u128 {
    if shift == 0 {
        val
    } else if shift >= 128 {
        (val != 0) as u128
    } else {
        let jam = ((val << 128u32.wrapping_sub(shift)) != 0) as u128;
        (val >> shift) | jam
    }
}

const fn should_round_up(sign: bool, lsb_odd: bool, rem: u64, rmode: FpRoundingMode) -> bool {
    match rmode {
        FpRoundingMode::TieEven => rem > 4 || (rem == 4 && lsb_odd),
        FpRoundingMode::PlusInfinity => !sign && rem != 0,
        FpRoundingMode::MinusInfinity => sign && rem != 0,
        FpRoundingMode::Zero => false,
    }
}

const fn overflow_to_inf(sign: bool, rmode: FpRoundingMode) -> bool {
    match rmode {
        FpRoundingMode::TieEven => true,
        FpRoundingMode::PlusInfinity => !sign,
        FpRoundingMode::MinusInfinity => sign,
        FpRoundingMode::Zero => false,
    }
}

const fn zero_f32(sign: bool) -> u32 {
    if sign { SIGN_F32 } else { 0 }
}

const fn zero_f64(sign: bool) -> u64 {
    if sign { SIGN_F64 } else { 0 }
}

const fn inf_f32(sign: bool) -> u32 {
    if sign {
        SIGN_F32.wrapping_add(INF_F32)
    } else {
        INF_F32
    }
}

const fn inf_f64(sign: bool) -> u64 {
    if sign {
        SIGN_F64.wrapping_add(INF_F64)
    } else {
        INF_F64
    }
}

/// Rounds and packs a normalized binary32 significand (`MSB` at bit 26, 3 GRS bits in `[2:0]`).
fn round_pack_f32(sign: bool, unbiased_exp: i32, mut sig: u64, rmode: FpRoundingMode) -> u32 {
    let sign_bit = zero_f32(sign);
    let mut biased_exp = unbiased_exp.wrapping_add(127);
    if biased_exp <= 0 {
        let shift = u32::try_from(1i32.wrapping_sub(biased_exp)).unwrap_or(64);
        sig = shift_right_jam_u64(sig, shift);
        biased_exp = 0;
    }

    let rem = sig & 7;
    let mut mant = sig >> 3;
    if should_round_up(sign, (mant & 1) != 0, rem, rmode) {
        mant = mant.wrapping_add(1);
    }

    if biased_exp == 0 {
        if mant == (1u64 << 23) {
            biased_exp = 1;
            mant = 0;
        } else if mant == 0 {
            return sign_bit;
        }
    } else if mant == (1u64 << 24) {
        mant = 0;
        biased_exp = biased_exp.wrapping_add(1);
    }

    if biased_exp >= 255 {
        return if overflow_to_inf(sign, rmode) {
            sign_bit.wrapping_add(INF_F32)
        } else {
            sign_bit.wrapping_add(MAX_FINITE_F32)
        };
    }

    let exp_bits = u32::try_from(biased_exp).unwrap_or(0) << 23;
    let frac_bits = u32::try_from(mant & u64::from(FRAC_MASK_F32)).unwrap_or(0);
    sign_bit.wrapping_add(exp_bits).wrapping_add(frac_bits)
}

/// Rounds and packs a normalized binary64 significand (`MSB` at bit 55, 3 GRS bits in `[2:0]`).
fn round_pack_f64(sign: bool, unbiased_exp: i32, mut sig: u64, rmode: FpRoundingMode) -> u64 {
    let sign_bit = zero_f64(sign);
    let mut biased_exp = unbiased_exp.wrapping_add(1023);
    if biased_exp <= 0 {
        let shift = u32::try_from(1i32.wrapping_sub(biased_exp)).unwrap_or(64);
        sig = shift_right_jam_u64(sig, shift);
        biased_exp = 0;
    }

    let rem = sig & 7;
    let mut mant = sig >> 3;
    if should_round_up(sign, (mant & 1) != 0, rem, rmode) {
        mant = mant.wrapping_add(1);
    }

    if biased_exp == 0 {
        if mant == (1u64 << 52) {
            biased_exp = 1;
            mant = 0;
        } else if mant == 0 {
            return sign_bit;
        }
    } else if mant == (1u64 << 53) {
        mant = 0;
        biased_exp = biased_exp.wrapping_add(1);
    }

    if biased_exp >= 2047 {
        return if overflow_to_inf(sign, rmode) {
            sign_bit.wrapping_add(INF_F64)
        } else {
            sign_bit.wrapping_add(MAX_FINITE_F64)
        };
    }

    let exp_bits = u64::try_from(biased_exp).unwrap_or(0) << 52;
    let frac_bits = mant & FRAC_MASK_F64;
    sign_bit.wrapping_add(exp_bits).wrapping_add(frac_bits)
}

/// Normalizes a non-zero `sig` whose nominal bit 26 corresponds to `exp`, then rounds to `f32`.
fn normalize_round_f32(sign: bool, exp: i32, sig: u64, rmode: FpRoundingMode) -> u32 {
    let lz = sig.leading_zeros();
    let (norm_exp, norm_sig) = if let Some(delta) = lz.checked_sub(37) {
        (
            exp.wrapping_sub(i32::try_from(delta).unwrap_or(0)),
            sig << delta,
        )
    } else {
        let delta = 37u32.wrapping_sub(lz);
        (
            exp.wrapping_add(i32::try_from(delta).unwrap_or(0)),
            shift_right_jam_u64(sig, delta),
        )
    };
    round_pack_f32(sign, norm_exp, norm_sig, rmode)
}

/// Normalizes a non-zero `sig` whose nominal bit 55 corresponds to `exp`, then rounds to `f64`.
fn normalize_round_f64(sign: bool, exp: i32, sig: u64, rmode: FpRoundingMode) -> u64 {
    let lz = sig.leading_zeros();
    let (norm_exp, norm_sig) = if let Some(delta) = lz.checked_sub(8) {
        (
            exp.wrapping_sub(i32::try_from(delta).unwrap_or(0)),
            sig << delta,
        )
    } else {
        let delta = 8u32.wrapping_sub(lz);
        (
            exp.wrapping_add(i32::try_from(delta).unwrap_or(0)),
            shift_right_jam_u64(sig, delta),
        )
    };
    round_pack_f64(sign, norm_exp, norm_sig, rmode)
}

fn unpack_f32(bits: u32) -> Unpacked {
    let sign = (bits & SIGN_F32) != 0;
    let exp_raw = (bits >> 23) & 0xFF;
    let frac = bits & FRAC_MASK_F32;
    if exp_raw == 0xFF {
        Unpacked::Inf(sign)
    } else if exp_raw == 0 {
        if frac == 0 {
            Unpacked::Zero(sign)
        } else {
            let shift = frac.leading_zeros().wrapping_sub(8);
            Unpacked::Finite(Finite {
                sign,
                exp: (-126i32).wrapping_sub(i32::try_from(shift).unwrap_or(0)),
                sig: u64::from(frac << shift),
            })
        }
    } else {
        Unpacked::Finite(Finite {
            sign,
            exp: i32::try_from(exp_raw).unwrap_or(0).wrapping_sub(127),
            sig: u64::from(frac.wrapping_add(0x0080_0000)),
        })
    }
}

fn unpack_f64(bits: u64) -> Unpacked {
    let sign = (bits & SIGN_F64) != 0;
    let exp_raw = (bits >> 52) & 0x7FF;
    let frac = bits & FRAC_MASK_F64;
    if exp_raw == 0x7FF {
        Unpacked::Inf(sign)
    } else if exp_raw == 0 {
        if frac == 0 {
            Unpacked::Zero(sign)
        } else {
            let shift = frac.leading_zeros().wrapping_sub(11);
            Unpacked::Finite(Finite {
                sign,
                exp: (-1022i32).wrapping_sub(i32::try_from(shift).unwrap_or(0)),
                sig: frac << shift,
            })
        }
    } else {
        Unpacked::Finite(Finite {
            sign,
            exp: i32::try_from(exp_raw).unwrap_or(0).wrapping_sub(1023),
            sig: frac.wrapping_add(0x0010_0000_0000_0000),
        })
    }
}

fn add_non_nan_f32(lhs_bits: u32, rhs_bits: u32, rmode: FpRoundingMode) -> u32 {
    match (unpack_f32(lhs_bits), unpack_f32(rhs_bits)) {
        (Unpacked::Inf(sa), Unpacked::Inf(sb)) => {
            if sa == sb {
                inf_f32(sa)
            } else {
                DEFAULT_NAN_F32
            }
        }
        (Unpacked::Inf(s), _) | (_, Unpacked::Inf(s)) => inf_f32(s),
        (Unpacked::Zero(sa), Unpacked::Zero(sb)) => {
            let sign = if sa == sb {
                sa
            } else {
                rmode == FpRoundingMode::MinusInfinity
            };
            zero_f32(sign)
        }
        (Unpacked::Zero(_), _) => rhs_bits,
        (_, Unpacked::Zero(_)) => lhs_bits,
        (Unpacked::Finite(lhs), Unpacked::Finite(rhs)) => {
            let (hi_sign, hi_exp, hi_sig, lo_sign, lo_sig, exp_diff) =
                if lhs.exp > rhs.exp || (lhs.exp == rhs.exp && lhs.sig >= rhs.sig) {
                    (
                        lhs.sign,
                        lhs.exp,
                        lhs.sig,
                        rhs.sign,
                        rhs.sig,
                        lhs.exp.wrapping_sub(rhs.exp),
                    )
                } else {
                    (
                        rhs.sign,
                        rhs.exp,
                        rhs.sig,
                        lhs.sign,
                        lhs.sig,
                        rhs.exp.wrapping_sub(lhs.exp),
                    )
                };
            let hi_grs = hi_sig << 3;
            let lo_grs = shift_right_jam_u64(lo_sig << 3, u32::try_from(exp_diff).unwrap_or(64));
            if hi_sign == lo_sign {
                normalize_round_f32(hi_sign, hi_exp, hi_grs.wrapping_add(lo_grs), rmode)
            } else if exp_diff == 0 && hi_sig == lo_sig {
                zero_f32(rmode == FpRoundingMode::MinusInfinity)
            } else {
                normalize_round_f32(hi_sign, hi_exp, hi_grs.wrapping_sub(lo_grs), rmode)
            }
        }
    }
}

fn add_non_nan_f64(lhs_bits: u64, rhs_bits: u64, rmode: FpRoundingMode) -> u64 {
    match (unpack_f64(lhs_bits), unpack_f64(rhs_bits)) {
        (Unpacked::Inf(sa), Unpacked::Inf(sb)) => {
            if sa == sb {
                inf_f64(sa)
            } else {
                DEFAULT_NAN_F64
            }
        }
        (Unpacked::Inf(s), _) | (_, Unpacked::Inf(s)) => inf_f64(s),
        (Unpacked::Zero(sa), Unpacked::Zero(sb)) => {
            let sign = if sa == sb {
                sa
            } else {
                rmode == FpRoundingMode::MinusInfinity
            };
            zero_f64(sign)
        }
        (Unpacked::Zero(_), _) => rhs_bits,
        (_, Unpacked::Zero(_)) => lhs_bits,
        (Unpacked::Finite(lhs), Unpacked::Finite(rhs)) => {
            let (hi_sign, hi_exp, hi_sig, lo_sign, lo_sig, exp_diff) =
                if lhs.exp > rhs.exp || (lhs.exp == rhs.exp && lhs.sig >= rhs.sig) {
                    (
                        lhs.sign,
                        lhs.exp,
                        lhs.sig,
                        rhs.sign,
                        rhs.sig,
                        lhs.exp.wrapping_sub(rhs.exp),
                    )
                } else {
                    (
                        rhs.sign,
                        rhs.exp,
                        rhs.sig,
                        lhs.sign,
                        lhs.sig,
                        rhs.exp.wrapping_sub(lhs.exp),
                    )
                };
            let hi_grs = hi_sig << 3;
            let lo_grs = shift_right_jam_u64(lo_sig << 3, u32::try_from(exp_diff).unwrap_or(64));
            if hi_sign == lo_sign {
                normalize_round_f64(hi_sign, hi_exp, hi_grs.wrapping_add(lo_grs), rmode)
            } else if exp_diff == 0 && hi_sig == lo_sig {
                zero_f64(rmode == FpRoundingMode::MinusInfinity)
            } else {
                normalize_round_f64(hi_sign, hi_exp, hi_grs.wrapping_sub(lo_grs), rmode)
            }
        }
    }
}

/// Exact IEEE 754 binary32 addition respecting `rmode` and `dn`.
pub(crate) fn fadd_f32(lhs: u32, rhs: u32, rmode: FpRoundingMode, dn: bool) -> u32 {
    if let Some(nan) = process_nans_2_f32(lhs, rhs, dn) {
        return nan;
    }
    add_non_nan_f32(lhs, rhs, rmode)
}

/// Exact IEEE 754 binary64 addition respecting `rmode` and `dn`.
pub(crate) fn fadd_f64(lhs: u64, rhs: u64, rmode: FpRoundingMode, dn: bool) -> u64 {
    if let Some(nan) = process_nans_2_f64(lhs, rhs, dn) {
        return nan;
    }
    add_non_nan_f64(lhs, rhs, rmode)
}

/// Exact IEEE 754 binary32 subtraction respecting `rmode` and `dn`.
pub(crate) fn fsub_f32(lhs: u32, rhs: u32, rmode: FpRoundingMode, dn: bool) -> u32 {
    if let Some(nan) = process_nans_2_f32(lhs, rhs, dn) {
        return nan;
    }
    add_non_nan_f32(lhs, rhs ^ SIGN_F32, rmode)
}

/// Exact IEEE 754 binary64 subtraction respecting `rmode` and `dn`.
pub(crate) fn fsub_f64(lhs: u64, rhs: u64, rmode: FpRoundingMode, dn: bool) -> u64 {
    if let Some(nan) = process_nans_2_f64(lhs, rhs, dn) {
        return nan;
    }
    add_non_nan_f64(lhs, rhs ^ SIGN_F64, rmode)
}

/// Exact IEEE 754 binary32 multiplication respecting `rmode` and `dn`.
pub(crate) fn fmul_f32(lhs: u32, rhs: u32, rmode: FpRoundingMode, dn: bool) -> u32 {
    if let Some(nan) = process_nans_2_f32(lhs, rhs, dn) {
        return nan;
    }
    match (unpack_f32(lhs), unpack_f32(rhs)) {
        (Unpacked::Inf(_), Unpacked::Zero(_)) | (Unpacked::Zero(_), Unpacked::Inf(_)) => {
            DEFAULT_NAN_F32
        }
        (Unpacked::Inf(sa) | Unpacked::Finite(Finite { sign: sa, .. }), Unpacked::Inf(sb))
        | (Unpacked::Inf(sa), Unpacked::Finite(Finite { sign: sb, .. })) => inf_f32(sa ^ sb),
        (Unpacked::Zero(sa) | Unpacked::Finite(Finite { sign: sa, .. }), Unpacked::Zero(sb))
        | (Unpacked::Zero(sa), Unpacked::Finite(Finite { sign: sb, .. })) => zero_f32(sa ^ sb),
        (Unpacked::Finite(a), Unpacked::Finite(b)) => {
            let res_sign = a.sign ^ b.sign;
            let prod = a.sig.wrapping_mul(b.sig);
            let (exp, sig) = if prod >= (1u64 << 47) {
                (
                    a.exp.wrapping_add(b.exp).wrapping_add(1),
                    shift_right_jam_u64(prod, 21),
                )
            } else {
                (a.exp.wrapping_add(b.exp), shift_right_jam_u64(prod, 20))
            };
            round_pack_f32(res_sign, exp, sig, rmode)
        }
    }
}

/// Exact IEEE 754 binary64 multiplication respecting `rmode` and `dn`.
pub(crate) fn fmul_f64(lhs: u64, rhs: u64, rmode: FpRoundingMode, dn: bool) -> u64 {
    if let Some(nan) = process_nans_2_f64(lhs, rhs, dn) {
        return nan;
    }
    match (unpack_f64(lhs), unpack_f64(rhs)) {
        (Unpacked::Inf(_), Unpacked::Zero(_)) | (Unpacked::Zero(_), Unpacked::Inf(_)) => {
            DEFAULT_NAN_F64
        }
        (Unpacked::Inf(sa) | Unpacked::Finite(Finite { sign: sa, .. }), Unpacked::Inf(sb))
        | (Unpacked::Inf(sa), Unpacked::Finite(Finite { sign: sb, .. })) => inf_f64(sa ^ sb),
        (Unpacked::Zero(sa) | Unpacked::Finite(Finite { sign: sa, .. }), Unpacked::Zero(sb))
        | (Unpacked::Zero(sa), Unpacked::Finite(Finite { sign: sb, .. })) => zero_f64(sa ^ sb),
        (Unpacked::Finite(a), Unpacked::Finite(b)) => {
            let res_sign = a.sign ^ b.sign;
            let prod = u128::from(a.sig).wrapping_mul(u128::from(b.sig));
            let (exp, sig128) = if prod >= (1u128 << 105) {
                (
                    a.exp.wrapping_add(b.exp).wrapping_add(1),
                    shift_right_jam_u128(prod, 50),
                )
            } else {
                (a.exp.wrapping_add(b.exp), shift_right_jam_u128(prod, 49))
            };
            let sig = u64::try_from(sig128).unwrap_or(0);
            round_pack_f64(res_sign, exp, sig, rmode)
        }
    }
}

/// Exact IEEE 754 binary32 division respecting `rmode` and `dn`.
pub(crate) fn fdiv_f32(lhs: u32, rhs: u32, rmode: FpRoundingMode, dn: bool) -> u32 {
    if let Some(nan) = process_nans_2_f32(lhs, rhs, dn) {
        return nan;
    }
    match (unpack_f32(lhs), unpack_f32(rhs)) {
        (Unpacked::Inf(_), Unpacked::Inf(_)) | (Unpacked::Zero(_), Unpacked::Zero(_)) => {
            DEFAULT_NAN_F32
        }
        (Unpacked::Inf(sa) | Unpacked::Finite(Finite { sign: sa, .. }), Unpacked::Zero(sb))
        | (Unpacked::Inf(sa), Unpacked::Finite(Finite { sign: sb, .. })) => inf_f32(sa ^ sb),
        (Unpacked::Zero(sa) | Unpacked::Finite(Finite { sign: sa, .. }), Unpacked::Inf(sb))
        | (Unpacked::Zero(sa), Unpacked::Finite(Finite { sign: sb, .. })) => zero_f32(sa ^ sb),
        (Unpacked::Finite(mut a), Unpacked::Finite(b)) => {
            let mut exp = a.exp.wrapping_sub(b.exp);
            if matches!(a.sig.cmp(&b.sig), Ordering::Less) {
                a.sig <<= 1;
                exp = exp.wrapping_sub(1);
            }
            let num = a.sig << 26;
            let quot = num.checked_div(b.sig).unwrap_or(0);
            let rem = num.checked_rem(b.sig).unwrap_or(0);
            round_pack_f32(a.sign ^ b.sign, exp, quot | u64::from(rem != 0), rmode)
        }
    }
}

/// Exact IEEE 754 binary64 division respecting `rmode` and `dn`.
pub(crate) fn fdiv_f64(lhs: u64, rhs: u64, rmode: FpRoundingMode, dn: bool) -> u64 {
    if let Some(nan) = process_nans_2_f64(lhs, rhs, dn) {
        return nan;
    }
    match (unpack_f64(lhs), unpack_f64(rhs)) {
        (Unpacked::Inf(_), Unpacked::Inf(_)) | (Unpacked::Zero(_), Unpacked::Zero(_)) => {
            DEFAULT_NAN_F64
        }
        (Unpacked::Inf(sa) | Unpacked::Finite(Finite { sign: sa, .. }), Unpacked::Zero(sb))
        | (Unpacked::Inf(sa), Unpacked::Finite(Finite { sign: sb, .. })) => inf_f64(sa ^ sb),
        (Unpacked::Zero(sa) | Unpacked::Finite(Finite { sign: sa, .. }), Unpacked::Inf(sb))
        | (Unpacked::Zero(sa), Unpacked::Finite(Finite { sign: sb, .. })) => zero_f64(sa ^ sb),
        (Unpacked::Finite(mut a), Unpacked::Finite(b)) => {
            let mut exp = a.exp.wrapping_sub(b.exp);
            if matches!(a.sig.cmp(&b.sig), Ordering::Less) {
                a.sig <<= 1;
                exp = exp.wrapping_sub(1);
            }
            let num = u128::from(a.sig) << 55;
            let den = u128::from(b.sig);
            let quot = num.checked_div(den).unwrap_or(0);
            let rem = num.checked_rem(den).unwrap_or(0);
            let sig = u64::try_from(quot).unwrap_or(0) | u64::from(rem != 0);
            round_pack_f64(a.sign ^ b.sign, exp, sig, rmode)
        }
    }
}

/// Exact IEEE 754 binary32 square root respecting `rmode` and `dn`.
pub(crate) fn fsqrt_f32(op: u32, rmode: FpRoundingMode, dn: bool) -> u32 {
    if let Some(nan) = process_nan_1_f32(op, dn) {
        return nan;
    }
    match unpack_f32(op) {
        Unpacked::Zero(_) | Unpacked::Inf(false) => op,
        Unpacked::Inf(true) | Unpacked::Finite(Finite { sign: true, .. }) => DEFAULT_NAN_F32,
        Unpacked::Finite(Finite {
            sign: false,
            mut exp,
            mut sig,
        }) => {
            if (exp & 1) != 0 {
                sig <<= 1;
                exp = exp.wrapping_sub(1);
            }
            let rad = sig << 29;
            let quot = rad.isqrt();
            let rem = rad.wrapping_sub(quot.wrapping_mul(quot));
            round_pack_f32(false, exp >> 1, quot | u64::from(rem != 0), rmode)
        }
    }
}

/// Exact IEEE 754 binary64 square root respecting `rmode` and `dn`.
pub(crate) fn fsqrt_f64(op: u64, rmode: FpRoundingMode, dn: bool) -> u64 {
    if let Some(nan) = process_nan_1_f64(op, dn) {
        return nan;
    }
    match unpack_f64(op) {
        Unpacked::Zero(_) | Unpacked::Inf(false) => op,
        Unpacked::Inf(true) | Unpacked::Finite(Finite { sign: true, .. }) => DEFAULT_NAN_F64,
        Unpacked::Finite(Finite {
            sign: false,
            mut exp,
            mut sig,
        }) => {
            if (exp & 1) != 0 {
                sig <<= 1;
                exp = exp.wrapping_sub(1);
            }
            let rad = u128::from(sig) << 58;
            let quot = rad.isqrt();
            let rem = rad.wrapping_sub(quot.wrapping_mul(quot));
            let res_sig = u64::try_from(quot).unwrap_or(0) | u64::from(rem != 0);
            round_pack_f64(false, exp >> 1, res_sig, rmode)
        }
    }
}

fn fma_finite_f32(a: Finite, n: Finite, m: Finite, exp_delta: i32, rmode: FpRoundingMode) -> u32 {
    let prod_sign = n.sign ^ m.sign;
    let raw_prod = u128::from(n.sig).wrapping_mul(u128::from(m.sig));
    let (prod_exp, prod_norm) = if raw_prod >= (1u128 << 47) {
        (n.exp.wrapping_add(m.exp).wrapping_add(1), raw_prod << 79)
    } else {
        (n.exp.wrapping_add(m.exp), raw_prod << 80)
    };
    let add_norm = u128::from(a.sig) << 103;
    let (hi_sign, hi_exp, hi_sig, lo_sign, lo_sig, exp_diff) =
        if prod_exp > a.exp || (prod_exp == a.exp && prod_norm >= add_norm) {
            (
                prod_sign,
                prod_exp,
                prod_norm,
                a.sign,
                add_norm,
                prod_exp.wrapping_sub(a.exp),
            )
        } else {
            (
                a.sign,
                a.exp,
                add_norm,
                prod_sign,
                prod_norm,
                a.exp.wrapping_sub(prod_exp),
            )
        };
    let lo_shifted = shift_right_jam_u128(lo_sig, u32::try_from(exp_diff).unwrap_or(128));
    let res = if hi_sign == lo_sign {
        hi_sig.wrapping_add(lo_shifted)
    } else if hi_sig == lo_shifted {
        return zero_f32(rmode == FpRoundingMode::MinusInfinity);
    } else {
        hi_sig.wrapping_sub(lo_shifted)
    };
    let lz = res.leading_zeros();
    let res_exp = hi_exp
        .wrapping_add(1)
        .wrapping_sub(i32::try_from(lz).unwrap_or(0))
        .wrapping_add(exp_delta);
    let sig128 = shift_right_jam_u128(res, 101u32.wrapping_sub(lz));
    round_pack_f32(hi_sign, res_exp, u64::try_from(sig128).unwrap_or(0), rmode)
}

/// Exact IEEE 754 binary32 fused multiply-add (`addend + op_n * op_m`) with single rounding.
pub(crate) fn fma_f32(addend: u32, op_n: u32, op_m: u32, rmode: FpRoundingMode, dn: bool) -> u32 {
    // ARMv8-A FPMulAdd: qNaN addend with an invalid Inf*Zero product returns DefaultNaN,
    // even when FPCR.DN == 0 (sNaN addends still propagate as quieted sNaN via FPProcessNaNs3).
    if is_qnan_f32(addend)
        && ((is_inf_f32(op_n) && is_zero_f32(op_m)) || (is_zero_f32(op_n) && is_inf_f32(op_m)))
    {
        return DEFAULT_NAN_F32;
    }
    if let Some(nan) = process_nans_3_f32(addend, op_n, op_m, dn) {
        return nan;
    }
    match (unpack_f32(addend), unpack_f32(op_n), unpack_f32(op_m)) {
        (_, Unpacked::Inf(_), Unpacked::Zero(_)) | (_, Unpacked::Zero(_), Unpacked::Inf(_)) => {
            DEFAULT_NAN_F32
        }
        (
            Unpacked::Inf(sa),
            Unpacked::Inf(sn) | Unpacked::Finite(Finite { sign: sn, .. }),
            Unpacked::Inf(sm),
        )
        | (Unpacked::Inf(sa), Unpacked::Inf(sn), Unpacked::Finite(Finite { sign: sm, .. })) => {
            if sa == (sn ^ sm) {
                inf_f32(sa)
            } else {
                DEFAULT_NAN_F32
            }
        }
        (_, Unpacked::Inf(sn) | Unpacked::Finite(Finite { sign: sn, .. }), Unpacked::Inf(sm))
        | (_, Unpacked::Inf(sn), Unpacked::Finite(Finite { sign: sm, .. })) => inf_f32(sn ^ sm),
        (Unpacked::Inf(sa), _, _) => inf_f32(sa),
        (
            Unpacked::Zero(sa),
            Unpacked::Zero(sn) | Unpacked::Finite(Finite { sign: sn, .. }),
            Unpacked::Zero(sm),
        )
        | (Unpacked::Zero(sa), Unpacked::Zero(sn), Unpacked::Finite(Finite { sign: sm, .. })) => {
            let ps = sn ^ sm;
            let sign = if sa == ps {
                sa
            } else {
                rmode == FpRoundingMode::MinusInfinity
            };
            zero_f32(sign)
        }
        (_, Unpacked::Zero(_), _) | (_, _, Unpacked::Zero(_)) => addend,
        (Unpacked::Zero(_), _, _) => fmul_f32(op_n, op_m, rmode, dn),
        (Unpacked::Finite(a), Unpacked::Finite(n), Unpacked::Finite(m)) => {
            fma_finite_f32(a, n, m, 0, rmode)
        }
    }
}

fn fma_finite_f64(a: Finite, n: Finite, m: Finite, exp_delta: i32, rmode: FpRoundingMode) -> u64 {
    let prod_sign = n.sign ^ m.sign;
    let raw_prod = u128::from(n.sig).wrapping_mul(u128::from(m.sig));
    let (prod_exp, prod_u192) = if raw_prod >= (1u128 << 105) {
        (
            n.exp.wrapping_add(m.exp).wrapping_add(1),
            U192::from_prod_shl85(raw_prod),
        )
    } else {
        (
            n.exp.wrapping_add(m.exp),
            U192::from_prod_shl85(raw_prod << 1),
        )
    };
    let add_u192 = U192::from_sig_shl138(a.sig);
    let (hi_sign, hi_exp, hi_sig, lo_sign, lo_sig, exp_diff) =
        if prod_exp > a.exp || (prod_exp == a.exp && prod_u192 >= add_u192) {
            (
                prod_sign,
                prod_exp,
                prod_u192,
                a.sign,
                add_u192,
                prod_exp.wrapping_sub(a.exp),
            )
        } else {
            (
                a.sign,
                a.exp,
                add_u192,
                prod_sign,
                prod_u192,
                a.exp.wrapping_sub(prod_exp),
            )
        };
    let lo_shifted = lo_sig.shift_right_jam(u32::try_from(exp_diff).unwrap_or(192));
    let res = if hi_sign == lo_sign {
        hi_sig.add(lo_shifted)
    } else if hi_sig == lo_shifted {
        return zero_f64(rmode == FpRoundingMode::MinusInfinity);
    } else {
        hi_sig.sub(lo_shifted)
    };
    let lz = res.leading_zeros();
    let res_exp = hi_exp
        .wrapping_add(1)
        .wrapping_sub(i32::try_from(lz).unwrap_or(0))
        .wrapping_add(exp_delta);
    round_pack_f64(hi_sign, res_exp, res.extract_top56_jam(lz), rmode)
}

/// Exact IEEE 754 binary64 fused multiply-add (`addend + op_n * op_m`) with single rounding.
pub(crate) fn fma_f64(addend: u64, op_n: u64, op_m: u64, rmode: FpRoundingMode, dn: bool) -> u64 {
    // ARMv8-A FPMulAdd: qNaN addend with an invalid Inf*Zero product returns DefaultNaN,
    // even when FPCR.DN == 0 (sNaN addends still propagate as quieted sNaN via FPProcessNaNs3).
    if is_qnan_f64(addend)
        && ((is_inf_f64(op_n) && is_zero_f64(op_m)) || (is_zero_f64(op_n) && is_inf_f64(op_m)))
    {
        return DEFAULT_NAN_F64;
    }
    if let Some(nan) = process_nans_3_f64(addend, op_n, op_m, dn) {
        return nan;
    }
    match (unpack_f64(addend), unpack_f64(op_n), unpack_f64(op_m)) {
        (_, Unpacked::Inf(_), Unpacked::Zero(_)) | (_, Unpacked::Zero(_), Unpacked::Inf(_)) => {
            DEFAULT_NAN_F64
        }
        (
            Unpacked::Inf(sa),
            Unpacked::Inf(sn) | Unpacked::Finite(Finite { sign: sn, .. }),
            Unpacked::Inf(sm),
        )
        | (Unpacked::Inf(sa), Unpacked::Inf(sn), Unpacked::Finite(Finite { sign: sm, .. })) => {
            if sa == (sn ^ sm) {
                inf_f64(sa)
            } else {
                DEFAULT_NAN_F64
            }
        }
        (_, Unpacked::Inf(sn) | Unpacked::Finite(Finite { sign: sn, .. }), Unpacked::Inf(sm))
        | (_, Unpacked::Inf(sn), Unpacked::Finite(Finite { sign: sm, .. })) => inf_f64(sn ^ sm),
        (Unpacked::Inf(sa), _, _) => inf_f64(sa),
        (
            Unpacked::Zero(sa),
            Unpacked::Zero(sn) | Unpacked::Finite(Finite { sign: sn, .. }),
            Unpacked::Zero(sm),
        )
        | (Unpacked::Zero(sa), Unpacked::Zero(sn), Unpacked::Finite(Finite { sign: sm, .. })) => {
            let ps = sn ^ sm;
            let sign = if sa == ps {
                sa
            } else {
                rmode == FpRoundingMode::MinusInfinity
            };
            zero_f64(sign)
        }
        (_, Unpacked::Zero(_), _) | (_, _, Unpacked::Zero(_)) => addend,
        (Unpacked::Zero(_), _, _) => fmul_f64(op_n, op_m, rmode, dn),
        (Unpacked::Finite(a), Unpacked::Finite(n), Unpacked::Finite(m)) => {
            fma_finite_f64(a, n, m, 0, rmode)
        }
    }
}

/// Exact IEEE 754 binary32-to-binary64 conversion respecting `dn`.
pub(crate) fn fcvt_f32_to_f64(bits: u32, dn: bool) -> u64 {
    if is_nan_f32(bits) {
        return if dn {
            DEFAULT_NAN_F64
        } else {
            (u64::from(bits >> 31) << 63)
                .wrapping_add(DEFAULT_NAN_F64)
                .wrapping_add(u64::from(bits & PAYLOAD_MASK_F32) << 29)
        };
    }
    f64::from(f32::from_bits(bits)).to_bits()
}

/// Exact IEEE 754 binary64-to-binary32 conversion respecting `rmode` and `dn`.
pub(crate) fn fcvt_f64_to_f32(bits: u64, rmode: FpRoundingMode, dn: bool) -> u32 {
    if is_nan_f64(bits) {
        return if dn {
            DEFAULT_NAN_F32
        } else {
            let sign = if (bits & SIGN_F64) != 0 { SIGN_F32 } else { 0 };
            let payload = u32::try_from((bits >> 29) & u64::from(PAYLOAD_MASK_F32)).unwrap_or(0);
            sign.wrapping_add(DEFAULT_NAN_F32).wrapping_add(payload)
        };
    }
    match unpack_f64(bits) {
        Unpacked::Zero(sign) => zero_f32(sign),
        Unpacked::Inf(sign) => inf_f32(sign),
        Unpacked::Finite(f) => round_pack_f32(f.sign, f.exp, shift_right_jam_u64(f.sig, 26), rmode),
    }
}

/// Converts a signed/unsigned 64-bit magnitude to binary32 respecting `rmode`.
fn mag_to_f32(sign: bool, mag: u64, rmode: FpRoundingMode) -> u32 {
    if mag == 0 {
        return 0;
    }
    let lz = mag.leading_zeros();
    let exp = 63i32.wrapping_sub(i32::try_from(lz).unwrap_or(0));
    let sig = if let Some(shift) = lz.checked_sub(37) {
        mag << shift
    } else {
        shift_right_jam_u64(mag, 37u32.wrapping_sub(lz))
    };
    round_pack_f32(sign, exp, sig, rmode)
}

/// Converts a signed/unsigned 64-bit magnitude to binary64 respecting `rmode`.
fn mag_to_f64(sign: bool, mag: u64, rmode: FpRoundingMode) -> u64 {
    if mag == 0 {
        return 0;
    }
    let lz = mag.leading_zeros();
    let exp = 63i32.wrapping_sub(i32::try_from(lz).unwrap_or(0));
    let sig = if let Some(shift) = lz.checked_sub(8) {
        mag << shift
    } else {
        shift_right_jam_u64(mag, 8u32.wrapping_sub(lz))
    };
    round_pack_f64(sign, exp, sig, rmode)
}

/// Converts a 32/64-bit signed or unsigned integer to binary32 respecting `rmode`.
pub(crate) fn int_to_f32(raw: u64, int_64: bool, signed: bool, rmode: FpRoundingMode) -> u32 {
    match (int_64, signed) {
        (false, true) => {
            let [b0, b1, b2, b3, ..] = raw.to_le_bytes();
            let v = i32::from_le_bytes([b0, b1, b2, b3]);
            mag_to_f32(v.is_negative(), u64::from(v.unsigned_abs()), rmode)
        }
        (false, false) => {
            let [b0, b1, b2, b3, ..] = raw.to_le_bytes();
            mag_to_f32(
                false,
                u64::from(u32::from_le_bytes([b0, b1, b2, b3])),
                rmode,
            )
        }
        (true, true) => {
            let v = raw.cast_signed();
            mag_to_f32(v.is_negative(), v.unsigned_abs(), rmode)
        }
        (true, false) => mag_to_f32(false, raw, rmode),
    }
}

/// Converts a 32/64-bit signed or unsigned integer to binary64 respecting `rmode`.
pub(crate) fn int_to_f64(raw: u64, int_64: bool, signed: bool, rmode: FpRoundingMode) -> u64 {
    match (int_64, signed) {
        (false, true) => {
            let [b0, b1, b2, b3, ..] = raw.to_le_bytes();
            let v = i32::from_le_bytes([b0, b1, b2, b3]);
            mag_to_f64(v.is_negative(), u64::from(v.unsigned_abs()), rmode)
        }
        (false, false) => {
            let [b0, b1, b2, b3, ..] = raw.to_le_bytes();
            mag_to_f64(
                false,
                u64::from(u32::from_le_bytes([b0, b1, b2, b3])),
                rmode,
            )
        }
        (true, true) => {
            let v = raw.cast_signed();
            mag_to_f64(v.is_negative(), v.unsigned_abs(), rmode)
        }
        (true, false) => mag_to_f64(false, raw, rmode),
    }
}

/// ARMv8-A `FMAX` (`num = false`) and `FMAXNM` (`num = true`) for binary32.
pub(crate) fn fmax_f32(lhs: u32, rhs: u32, num: bool, dn: bool) -> u32 {
    if num {
        if is_snan_f32(lhs) || is_snan_f32(rhs) || (is_nan_f32(lhs) && is_nan_f32(rhs)) {
            return process_nans_2_f32(lhs, rhs, dn).unwrap_or(DEFAULT_NAN_F32);
        }
        if is_nan_f32(lhs) {
            return rhs;
        }
        if is_nan_f32(rhs) {
            return lhs;
        }
    } else if let Some(nan) = process_nans_2_f32(lhs, rhs, dn) {
        return nan;
    }
    if f32::from_bits(lhs).total_cmp(&f32::from_bits(rhs)) == Ordering::Greater {
        lhs
    } else {
        rhs
    }
}

/// ARMv8-A `FMIN` (`num = false`) and `FMINNM` (`num = true`) for binary32.
pub(crate) fn fmin_f32(lhs: u32, rhs: u32, num: bool, dn: bool) -> u32 {
    if num {
        if is_snan_f32(lhs) || is_snan_f32(rhs) || (is_nan_f32(lhs) && is_nan_f32(rhs)) {
            return process_nans_2_f32(lhs, rhs, dn).unwrap_or(DEFAULT_NAN_F32);
        }
        if is_nan_f32(lhs) {
            return rhs;
        }
        if is_nan_f32(rhs) {
            return lhs;
        }
    } else if let Some(nan) = process_nans_2_f32(lhs, rhs, dn) {
        return nan;
    }
    if f32::from_bits(lhs).total_cmp(&f32::from_bits(rhs)) == Ordering::Less {
        lhs
    } else {
        rhs
    }
}

/// ARMv8-A `FMAX` (`num = false`) and `FMAXNM` (`num = true`) for binary64.
pub(crate) fn fmax_f64(lhs: u64, rhs: u64, num: bool, dn: bool) -> u64 {
    if num {
        if is_snan_f64(lhs) || is_snan_f64(rhs) || (is_nan_f64(lhs) && is_nan_f64(rhs)) {
            return process_nans_2_f64(lhs, rhs, dn).unwrap_or(DEFAULT_NAN_F64);
        }
        if is_nan_f64(lhs) {
            return rhs;
        }
        if is_nan_f64(rhs) {
            return lhs;
        }
    } else if let Some(nan) = process_nans_2_f64(lhs, rhs, dn) {
        return nan;
    }
    if f64::from_bits(lhs).total_cmp(&f64::from_bits(rhs)) == Ordering::Greater {
        lhs
    } else {
        rhs
    }
}

/// ARMv8-A `FMIN` (`num = false`) and `FMINNM` (`num = true`) for binary64.
pub(crate) fn fmin_f64(lhs: u64, rhs: u64, num: bool, dn: bool) -> u64 {
    if num {
        if is_snan_f64(lhs) || is_snan_f64(rhs) || (is_nan_f64(lhs) && is_nan_f64(rhs)) {
            return process_nans_2_f64(lhs, rhs, dn).unwrap_or(DEFAULT_NAN_F64);
        }
        if is_nan_f64(lhs) {
            return rhs;
        }
        if is_nan_f64(rhs) {
            return lhs;
        }
    } else if let Some(nan) = process_nans_2_f64(lhs, rhs, dn) {
        return nan;
    }
    if f64::from_bits(lhs).total_cmp(&f64::from_bits(rhs)) == Ordering::Less {
        lhs
    } else {
        rhs
    }
}

/// Result of ARMv8-A `FRINT{N,P,M,Z,A,X,I}` including cumulative `FPSR` exception flags.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct FrintResult<T> {
    pub(crate) bits: T,
    pub(crate) ixc: bool,
    pub(crate) ioc: bool,
}

/// ARMv8-A `FRINT{N,P,M,Z,A,X,I}` for binary32 respecting `mode`, `dn`, and `exact` (`FRINTX`).
pub(crate) fn frint_f32(bits: u32, mode: FrintMode, dn: bool, exact: bool) -> FrintResult<u32> {
    if is_nan_f32(bits) {
        return FrintResult {
            bits: quiet_nan_f32(bits, dn),
            ixc: false,
            ioc: is_snan_f32(bits),
        };
    }
    let val = f32::from_bits(bits);
    let rounded = match mode {
        FrintMode::TieEven => val.round_ties_even(),
        FrintMode::PlusInfinity => val.ceil(),
        FrintMode::MinusInfinity => val.floor(),
        FrintMode::Zero => val.trunc(),
        FrintMode::TieAway => val.round(),
    }
    .to_bits();
    FrintResult {
        bits: rounded,
        ixc: exact && rounded != bits,
        ioc: false,
    }
}

/// ARMv8-A `FRINT{N,P,M,Z,A,X,I}` for binary64 respecting `mode`, `dn`, and `exact` (`FRINTX`).
pub(crate) fn frint_f64(bits: u64, mode: FrintMode, dn: bool, exact: bool) -> FrintResult<u64> {
    if is_nan_f64(bits) {
        return FrintResult {
            bits: quiet_nan_f64(bits, dn),
            ixc: false,
            ioc: is_snan_f64(bits),
        };
    }
    let val = f64::from_bits(bits);
    let rounded = match mode {
        FrintMode::TieEven => val.round_ties_even(),
        FrintMode::PlusInfinity => val.ceil(),
        FrintMode::MinusInfinity => val.floor(),
        FrintMode::Zero => val.trunc(),
        FrintMode::TieAway => val.round(),
    }
    .to_bits();
    FrintResult {
        bits: rounded,
        ixc: exact && rounded != bits,
        ioc: false,
    }
}

/// ARMv8-A `RecipEstimate` (8-bit fraction table formula for `a` in `256..=511`).
fn recip_estimate_u8(scaled: u64) -> u64 {
    let denom = scaled.wrapping_mul(2).wrapping_add(1);
    let q = (1u64 << 19).checked_div(denom).unwrap_or(0);
    let [low, ..] = (q.wrapping_add(1) >> 1).to_le_bytes();
    u64::from(low)
}

/// ARMv8-A `RecipSqrtEstimate` (8-bit fraction table formula for `a` in `128..=511`).
fn recip_sqrt_estimate_u8(scaled: u64) -> u64 {
    let denom = if (scaled & 0x100) == 0 {
        scaled.wrapping_mul(2).wrapping_add(1)
    } else {
        (scaled | 1).wrapping_mul(2)
    };
    let limit = ((1u64 << 28).wrapping_sub(1))
        .checked_div(denom)
        .unwrap_or(0);
    let root = limit.isqrt().saturating_sub(1).max(512);
    let [low, ..] = (root.wrapping_add(1) >> 1).to_le_bytes();
    u64::from(low)
}

/// ARMv8-A `FPRecipEstimate` (`FRECPE`) for binary32, returning `(bits, fpsr_flags)`.
pub(crate) fn frecpe_f32(bits: u32, rmode: FpRoundingMode, dn: bool) -> (u32, u32) {
    if let Some(nan) = process_nan_1_f32(bits, dn) {
        let flags = if is_snan_f32(bits) { Fpsr::IOC_BIT } else { 0 };
        return (nan, flags);
    }
    match unpack_f32(bits) {
        Unpacked::Inf(sign) => (zero_f32(sign), 0),
        Unpacked::Zero(sign) => (inf_f32(sign), Fpsr::DZC_BIT),
        Unpacked::Finite(f) => {
            let sign_bit = zero_f32(f.sign);
            if f.exp < -128 {
                let res = if overflow_to_inf(f.sign, rmode) {
                    inf_f32(f.sign)
                } else {
                    sign_bit.wrapping_add(MAX_FINITE_F32)
                };
                return (res, Fpsr::OFC_BIT.wrapping_add(Fpsr::IXC_BIT));
            }
            let est = recip_estimate_u8(f.sig >> 15) << 15;
            let res_exp = f.exp.wrapping_add(1).wrapping_neg();
            let (exp_bits, frac) = if res_exp == -127 {
                (0u32, est.wrapping_add(0x0080_0000) >> 1)
            } else if res_exp == -128 {
                (0u32, est.wrapping_add(0x0080_0000) >> 2)
            } else {
                (u32::try_from(res_exp.wrapping_add(127)).unwrap_or(0), est)
            };
            let frac32 = u32::try_from(frac).unwrap_or(0);
            (
                sign_bit.wrapping_add(exp_bits << 23).wrapping_add(frac32),
                0,
            )
        }
    }
}

/// ARMv8-A `FPRecipEstimate` (`FRECPE`) for binary64, returning `(bits, fpsr_flags)`.
pub(crate) fn frecpe_f64(bits: u64, rmode: FpRoundingMode, dn: bool) -> (u64, u32) {
    if let Some(nan) = process_nan_1_f64(bits, dn) {
        let flags = if is_snan_f64(bits) { Fpsr::IOC_BIT } else { 0 };
        return (nan, flags);
    }
    match unpack_f64(bits) {
        Unpacked::Inf(sign) => (zero_f64(sign), 0),
        Unpacked::Zero(sign) => (inf_f64(sign), Fpsr::DZC_BIT),
        Unpacked::Finite(f) => {
            let sign_bit = zero_f64(f.sign);
            if f.exp < -1024 {
                let res = if overflow_to_inf(f.sign, rmode) {
                    inf_f64(f.sign)
                } else {
                    sign_bit.wrapping_add(MAX_FINITE_F64)
                };
                return (res, Fpsr::OFC_BIT.wrapping_add(Fpsr::IXC_BIT));
            }
            let est = recip_estimate_u8(f.sig >> 44) << 44;
            let res_exp = f.exp.wrapping_add(1).wrapping_neg();
            let (exp_bits, frac) = if res_exp == -1023 {
                (0u64, est.wrapping_add(0x0010_0000_0000_0000) >> 1)
            } else if res_exp == -1024 {
                (0u64, est.wrapping_add(0x0010_0000_0000_0000) >> 2)
            } else {
                (u64::try_from(res_exp.wrapping_add(1023)).unwrap_or(0), est)
            };
            (sign_bit.wrapping_add(exp_bits << 52).wrapping_add(frac), 0)
        }
    }
}

/// ARMv8-A `FPRSqrtEstimate` (`FRSQRTE`) for binary32, returning `(bits, fpsr_flags)`.
pub(crate) fn frsqrte_f32(bits: u32, dn: bool) -> (u32, u32) {
    if let Some(nan) = process_nan_1_f32(bits, dn) {
        let flags = if is_snan_f32(bits) { Fpsr::IOC_BIT } else { 0 };
        return (nan, flags);
    }
    match unpack_f32(bits) {
        Unpacked::Zero(sign) => (inf_f32(sign), Fpsr::DZC_BIT),
        Unpacked::Inf(sign) => {
            if sign {
                (DEFAULT_NAN_F32, Fpsr::IOC_BIT)
            } else {
                (0, 0)
            }
        }
        Unpacked::Finite(f) => {
            if f.sign {
                return (DEFAULT_NAN_F32, Fpsr::IOC_BIT);
            }
            let res_exp = f.exp.wrapping_add(1).wrapping_neg() >> 1;
            let scaled = if (f.exp & 1) == 0 {
                f.sig >> 16
            } else {
                f.sig >> 15
            };
            let est = u32::try_from(recip_sqrt_estimate_u8(scaled)).unwrap_or(0) << 15;
            let exp_bits = u32::try_from(res_exp.wrapping_add(127)).unwrap_or(0);
            ((exp_bits << 23).wrapping_add(est), 0)
        }
    }
}

/// ARMv8-A `FPRSqrtEstimate` (`FRSQRTE`) for binary64, returning `(bits, fpsr_flags)`.
pub(crate) fn frsqrte_f64(bits: u64, dn: bool) -> (u64, u32) {
    if let Some(nan) = process_nan_1_f64(bits, dn) {
        let flags = if is_snan_f64(bits) { Fpsr::IOC_BIT } else { 0 };
        return (nan, flags);
    }
    match unpack_f64(bits) {
        Unpacked::Zero(sign) => (inf_f64(sign), Fpsr::DZC_BIT),
        Unpacked::Inf(sign) => {
            if sign {
                (DEFAULT_NAN_F64, Fpsr::IOC_BIT)
            } else {
                (0, 0)
            }
        }
        Unpacked::Finite(f) => {
            if f.sign {
                return (DEFAULT_NAN_F64, Fpsr::IOC_BIT);
            }
            let res_exp = f.exp.wrapping_add(1).wrapping_neg() >> 1;
            let scaled = if (f.exp & 1) == 0 {
                f.sig >> 45
            } else {
                f.sig >> 44
            };
            let est = recip_sqrt_estimate_u8(scaled) << 44;
            let exp_bits = u64::try_from(res_exp.wrapping_add(1023)).unwrap_or(0);
            ((exp_bits << 52).wrapping_add(est), 0)
        }
    }
}

/// ARMv8-A `FPRecipStepFused` (`FRECPS`: `2.0 - op1 * op2`) for binary32.
pub(crate) fn frecps_f32(op1: u32, op2: u32, rmode: FpRoundingMode, dn: bool) -> u32 {
    let neg1 = op1 ^ SIGN_F32;
    if let Some(nan) = process_nans_2_f32(neg1, op2, dn) {
        return nan;
    }
    if (is_inf_f32(neg1) && is_zero_f32(op2)) || (is_zero_f32(neg1) && is_inf_f32(op2)) {
        return 2.0f32.to_bits();
    }
    fma_f32(2.0f32.to_bits(), neg1, op2, rmode, dn)
}

/// ARMv8-A `FPRecipStepFused` (`FRECPS`: `2.0 - op1 * op2`) for binary64.
pub(crate) fn frecps_f64(op1: u64, op2: u64, rmode: FpRoundingMode, dn: bool) -> u64 {
    let neg1 = op1 ^ SIGN_F64;
    if let Some(nan) = process_nans_2_f64(neg1, op2, dn) {
        return nan;
    }
    if (is_inf_f64(neg1) && is_zero_f64(op2)) || (is_zero_f64(neg1) && is_inf_f64(op2)) {
        return 2.0f64.to_bits();
    }
    fma_f64(2.0f64.to_bits(), neg1, op2, rmode, dn)
}

/// ARMv8-A `FPRSqrtStepFused` (`FRSQRTS`: `(3.0 - op1 * op2) / 2.0`) for binary32.
pub(crate) fn frsqrts_f32(op1: u32, op2: u32, rmode: FpRoundingMode, dn: bool) -> u32 {
    let neg1 = op1 ^ SIGN_F32;
    if let Some(nan) = process_nans_2_f32(neg1, op2, dn) {
        return nan;
    }
    match (unpack_f32(neg1), unpack_f32(op2)) {
        (Unpacked::Inf(_), Unpacked::Zero(_)) | (Unpacked::Zero(_), Unpacked::Inf(_)) => {
            1.5f32.to_bits()
        }
        (Unpacked::Inf(s1), Unpacked::Inf(s2)) => inf_f32(s1 ^ s2),
        (Unpacked::Inf(s1), Unpacked::Finite(f2)) => inf_f32(s1 ^ f2.sign),
        (Unpacked::Finite(f1), Unpacked::Inf(s2)) => inf_f32(f1.sign ^ s2),
        (Unpacked::Zero(_), _) | (_, Unpacked::Zero(_)) => 1.5f32.to_bits(),
        (Unpacked::Finite(f1), Unpacked::Finite(f2)) => {
            let three = Finite {
                sign: false,
                exp: 1,
                sig: 0x00C0_0000,
            };
            fma_finite_f32(three, f1, f2, -1, rmode)
        }
    }
}

/// ARMv8-A `FPRSqrtStepFused` (`FRSQRTS`: `(3.0 - op1 * op2) / 2.0`) for binary64.
pub(crate) fn frsqrts_f64(op1: u64, op2: u64, rmode: FpRoundingMode, dn: bool) -> u64 {
    let neg1 = op1 ^ SIGN_F64;
    if let Some(nan) = process_nans_2_f64(neg1, op2, dn) {
        return nan;
    }
    match (unpack_f64(neg1), unpack_f64(op2)) {
        (Unpacked::Inf(_), Unpacked::Zero(_)) | (Unpacked::Zero(_), Unpacked::Inf(_)) => {
            1.5f64.to_bits()
        }
        (Unpacked::Inf(s1), Unpacked::Inf(s2)) => inf_f64(s1 ^ s2),
        (Unpacked::Inf(s1), Unpacked::Finite(f2)) => inf_f64(s1 ^ f2.sign),
        (Unpacked::Finite(f1), Unpacked::Inf(s2)) => inf_f64(f1.sign ^ s2),
        (Unpacked::Zero(_), _) | (_, Unpacked::Zero(_)) => 1.5f64.to_bits(),
        (Unpacked::Finite(f1), Unpacked::Finite(f2)) => {
            let three = Finite {
                sign: false,
                exp: 1,
                sig: 0x0018_0000_0000_0000,
            };
            fma_finite_f64(three, f1, f2, -1, rmode)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const RN: FpRoundingMode = FpRoundingMode::TieEven;
    const RP: FpRoundingMode = FpRoundingMode::PlusInfinity;
    const RM: FpRoundingMode = FpRoundingMode::MinusInfinity;
    const RZ: FpRoundingMode = FpRoundingMode::Zero;

    #[test]
    fn nan_propagation_priority_and_dn_mode() {
        let snan1_s = 0x7F80_0123u32;
        let snan2_s = 0xFF80_0456u32;
        let qnan1_s = 0x7FC1_2345u32;
        let qnan2_s = 0xFFC5_4321u32;
        let one_s = 1.0f32.to_bits();

        // sNaN takes priority over qNaN regardless of operand order; DN=1 forces DEFAULT_NAN
        assert_eq!(
            fadd_f32(qnan1_s, snan2_s, RN, false),
            snan2_s | QNAN_BIT_F32
        );
        assert_eq!(
            fadd_f32(snan1_s, snan2_s, RN, false),
            snan1_s | QNAN_BIT_F32
        );
        assert_eq!(fadd_f32(qnan1_s, qnan2_s, RN, false), qnan1_s);
        assert_eq!(fadd_f32(one_s, qnan2_s, RN, false), qnan2_s);
        assert_eq!(fadd_f32(qnan1_s, one_s, RN, true), DEFAULT_NAN_F32);
        assert_eq!(fsub_f32(one_s, qnan1_s, RN, false), qnan1_s); // FSUB does not flip NaN sign
        assert_eq!(
            fma_f32(qnan1_s, qnan2_s, snan2_s, RN, false),
            snan2_s | QNAN_BIT_F32
        );
        assert_eq!(fma_f32(qnan1_s, one_s, qnan2_s, RN, false), qnan1_s);
        assert_eq!(fma_f32(one_s, qnan1_s, qnan2_s, RN, false), qnan1_s);
        assert_eq!(fma_f32(one_s, one_s, qnan2_s, RN, false), qnan2_s);

        let snan1_d = 0x7FF0_0000_0000_0123u64;
        let snan2_d = 0xFFF0_0000_0000_0456u64;
        let qnan1_d = 0x7FF9_1234_5678_9ABCu64;
        let qnan2_d = 0xFFFA_0000_0000_0001u64;
        let one_d = 1.0f64.to_bits();

        assert_eq!(
            fadd_f64(qnan1_d, snan2_d, RN, false),
            snan2_d | QNAN_BIT_F64
        );
        assert_eq!(
            fadd_f64(snan1_d, snan2_d, RN, false),
            snan1_d | QNAN_BIT_F64
        );
        assert_eq!(fadd_f64(qnan1_d, qnan2_d, RN, false), qnan1_d);
        assert_eq!(fsub_f64(one_d, qnan1_d, RN, false), qnan1_d);
        assert_eq!(fadd_f64(qnan1_d, one_d, RN, true), DEFAULT_NAN_F64);
        assert_eq!(
            fma_f64(qnan1_d, qnan2_d, snan2_d, RN, false),
            snan2_d | QNAN_BIT_F64
        );
        assert_eq!(fma_f64(one_d, qnan1_d, qnan2_d, RN, false), qnan1_d);
        assert_eq!(fma_f64(one_d, one_d, qnan2_d, RN, false), qnan2_d);

        // FCVT preserves sign + upper 22 payload bits when DN=0, DEFAULT_NAN when DN=1
        assert_eq!(fcvt_f32_to_f64(0xFFC1_2345, false), 0xFFF8_2468_A000_0000);
        assert_eq!(fcvt_f32_to_f64(0xFFC1_2345, true), DEFAULT_NAN_F64);
        assert_eq!(
            fcvt_f64_to_f32(0xFFF8_2468_A000_0000, RN, false),
            0xFFC1_2345
        );
        assert_eq!(
            fcvt_f64_to_f32(0xFFF8_2468_A000_0000, RN, true),
            DEFAULT_NAN_F32
        );
    }

    #[test]
    fn rounding_modes_overflow_subnormals_and_zero_cancellation() {
        let max_s = MAX_FINITE_F32;
        let nmax_s = SIGN_F32 | MAX_FINITE_F32;
        let max_d = MAX_FINITE_F64;
        let nmax_d = SIGN_F64 | MAX_FINITE_F64;

        // Positive and negative overflow per RMode (f32 & f64)
        assert_eq!(fadd_f32(max_s, max_s, RN, false), INF_F32);
        assert_eq!(fadd_f32(max_s, max_s, RP, false), INF_F32);
        assert_eq!(fadd_f32(max_s, max_s, RM, false), max_s);
        assert_eq!(fadd_f32(max_s, max_s, RZ, false), max_s);
        assert_eq!(fadd_f32(nmax_s, nmax_s, RP, false), nmax_s);
        assert_eq!(fadd_f32(nmax_s, nmax_s, RM, false), SIGN_F32 | INF_F32);

        assert_eq!(fadd_f64(max_d, max_d, RN, false), INF_F64);
        assert_eq!(fadd_f64(max_d, max_d, RP, false), INF_F64);
        assert_eq!(fadd_f64(max_d, max_d, RM, false), max_d);
        assert_eq!(fadd_f64(max_d, max_d, RZ, false), max_d);
        assert_eq!(fadd_f64(nmax_d, nmax_d, RP, false), nmax_d);
        assert_eq!(fadd_f64(nmax_d, nmax_d, RM, false), SIGN_F64 | INF_F64);

        // Exact zero cancellation: -0.0 iff RMode == MinusInfinity
        let one_s = 1.0f32.to_bits();
        let none_s = (-1.0f32).to_bits();
        assert_eq!(fadd_f32(one_s, none_s, RN, false), 0);
        assert_eq!(fadd_f32(one_s, none_s, RP, false), 0);
        assert_eq!(fadd_f32(one_s, none_s, RZ, false), 0);
        assert_eq!(fadd_f32(one_s, none_s, RM, false), SIGN_F32);
        assert_eq!(fadd_f32(0, SIGN_F32, RM, false), SIGN_F32);
        assert_eq!(fadd_f32(0, SIGN_F32, RN, false), 0);
        assert_eq!(
            fadd_f64(1.0f64.to_bits(), (-1.0f64).to_bits(), RM, false),
            SIGN_F64
        );
        assert_eq!(
            fadd_f64(1.0f64.to_bits(), (-1.0f64).to_bits(), RN, false),
            0
        );

        // Subnormal arithmetic, underflow to min_subnormal, and carry to min_normal
        assert_eq!(fadd_f32(0x0000_0001, 0x0000_0001, RN, false), 0x0000_0002);
        assert_eq!(fadd_f32(0x007F_FFFF, 0x0000_0001, RN, false), 0x0080_0000);
        assert_eq!(fmul_f32(0x0000_0001, 0x0000_0001, RN, false), 0);
        assert_eq!(fmul_f32(0x0000_0001, 0x0000_0001, RP, false), 0x0000_0001);
        assert_eq!(fmul_f32(SIGN_F32 | 1, 0x0000_0001, RM, false), SIGN_F32 | 1);
        assert_eq!(fmul_f32(SIGN_F32 | 1, 0x0000_0001, RP, false), SIGN_F32);
        assert_eq!(fadd_f64(1, 1, RN, false), 2);
        assert_eq!(
            fadd_f64(0x000F_FFFF_FFFF_FFFF, 1, RN, false),
            0x0010_0000_0000_0000
        );
        assert_eq!(fmul_f64(1, 1, RP, false), 1);
        assert_eq!(fmul_f64(SIGN_F64 | 1, 1, RM, false), SIGN_F64 | 1);
    }

    #[test]
    fn fma_single_rounding_and_u192_shifts() {
        // Single-rounding FMA: (1 + 2^-23) * (1 + 2^-23) - 1 == 2^-22 + 2^-46
        // Double rounding would drop 2^-46; single rounding keeps 2^-46 exact!
        let a_s = 0x3F80_0001u32; // 1 + 2^-23
        let neg1_s = (-1.0f32).to_bits();
        let want_s = f32::from_bits(a_s)
            .mul_add(f32::from_bits(a_s), -1.0f32)
            .to_bits();
        assert_eq!(fma_f32(neg1_s, a_s, a_s, RN, false), want_s);
        // Exact cancellation in FMA yields -0.0 in RM and +0.0 otherwise
        assert_eq!(
            fma_f32(
                (-6.0f32).to_bits(),
                2.0f32.to_bits(),
                3.0f32.to_bits(),
                RM,
                false
            ),
            SIGN_F32
        );
        assert_eq!(
            fma_f32(
                (-6.0f32).to_bits(),
                2.0f32.to_bits(),
                3.0f32.to_bits(),
                RN,
                false
            ),
            0
        );

        // f64 single-rounding FMA: (1 + 2^-52)^2 - 1 == 2^-51 + 2^-104
        let a_d = 0x3FF0_0000_0000_0001u64;
        let neg1_d = (-1.0f64).to_bits();
        let want_d = f64::from_bits(a_d)
            .mul_add(f64::from_bits(a_d), -1.0f64)
            .to_bits();
        assert_eq!(fma_f64(neg1_d, a_d, a_d, RN, false), want_d);
        assert_eq!(
            fma_f64(
                (-6.0f64).to_bits(),
                2.0f64.to_bits(),
                3.0f64.to_bits(),
                RM,
                false
            ),
            SIGN_F64
        );
        assert_eq!(
            fma_f64(
                (-6.0f64).to_bits(),
                2.0f64.to_bits(),
                3.0f64.to_bits(),
                RN,
                false
            ),
            0
        );

        // Exercise U192 shift_right_jam across all limb boundaries (0, <64, 64, 64..128, 128, >128, >=192)
        let one_d = 1.0f64.to_bits();
        for exp in [-200i32, -150, -128, -90, -64, -30, 0, 30, 64, 128, 200] {
            let addend =
                f64::from_bits(u64::try_from(exp.wrapping_add(1023)).unwrap_or(0) << 52).to_bits();
            let got = fma_f64(addend, one_d, one_d, RN, false);
            let want = 1.0f64.mul_add(1.0f64, f64::from_bits(addend)).to_bits();
            assert_eq!(got, want, "fma_f64 exp={exp}");
            // RP with positive tiny term bumps LSB by 1
            if exp < -52 {
                assert_eq!(
                    fma_f64(addend, one_d, one_d, RP, false),
                    one_d.wrapping_add(1)
                );
            }
        }
    }

    #[test]
    fn tie_even_matches_host_ieee754_across_corpus() {
        let vals_s: [u32; 12] = [
            0x0000_0000,
            0x8000_0000,
            0x0000_0001,
            0x007F_FFFF,
            0x0080_0000,
            0x3F80_0000,
            0x3F80_0001,
            0xBF80_0000,
            0x4049_0FDB,
            0x7F7F_FFFF,
            0x7F80_0000,
            0xFF80_0000,
        ];
        for &a in &vals_s {
            let fa = f32::from_bits(a);
            let sq = fsqrt_f32(a, RN, false);
            if fa.sqrt().is_nan() {
                assert_eq!(sq, DEFAULT_NAN_F32);
            } else {
                assert_eq!(sq, fa.sqrt().to_bits(), "sqrt_s {a:#x}");
            }
            for &b in &vals_s {
                let fb = f32::from_bits(b);
                for (got, want, name) in [
                    (fadd_f32(a, b, RN, false), fa + fb, "add_s"),
                    (fsub_f32(a, b, RN, false), fa - fb, "sub_s"),
                    (fmul_f32(a, b, RN, false), fa * fb, "mul_s"),
                    (fdiv_f32(a, b, RN, false), fa / fb, "div_s"),
                ] {
                    if want.is_nan() {
                        assert_eq!(got, DEFAULT_NAN_F32, "{name} {a:#x} {b:#x}");
                    } else {
                        assert_eq!(got, want.to_bits(), "{name} {a:#x} {b:#x}");
                    }
                }
            }
        }

        let vals_d: [u64; 10] = [
            0,
            SIGN_F64,
            1,
            0x000F_FFFF_FFFF_FFFF,
            0x0010_0000_0000_0000,
            0x3FF0_0000_0000_0000,
            0x3FF0_0000_0000_0001,
            0xBFF0_0000_0000_0000,
            MAX_FINITE_F64,
            INF_F64,
        ];
        for &a in &vals_d {
            let fa = f64::from_bits(a);
            let sq = fsqrt_f64(a, RN, false);
            if fa.sqrt().is_nan() {
                assert_eq!(sq, DEFAULT_NAN_F64);
            } else {
                assert_eq!(sq, fa.sqrt().to_bits(), "sqrt_d {a:#x}");
            }
            for &b in &vals_d {
                let fb = f64::from_bits(b);
                for (got, want, name) in [
                    (fadd_f64(a, b, RN, false), fa + fb, "add_d"),
                    (fsub_f64(a, b, RN, false), fa - fb, "sub_d"),
                    (fmul_f64(a, b, RN, false), fa * fb, "mul_d"),
                    (fdiv_f64(a, b, RN, false), fa / fb, "div_d"),
                ] {
                    if want.is_nan() {
                        assert_eq!(got, DEFAULT_NAN_F64, "{name} {a:#x} {b:#x}");
                    } else {
                        assert_eq!(got, want.to_bits(), "{name} {a:#x} {b:#x}");
                    }
                }
            }
        }
    }

    #[test]
    fn u192_arithmetic_shifts_and_extract() {
        let u = |hi, mid, lo| U192 { hi, mid, lo };
        // U192::add carry from mid directly (c1a) and propagated from lo (c1b)
        assert_eq!(u(1, u64::MAX, 0).add(u(0, 1, 0)), u(2, 0, 0));
        assert_eq!(u(1, u64::MAX, u64::MAX).add(u(0, 0, 1)), u(2, 0, 0));
        // U192::sub borrow from mid directly (b1a) and propagated from lo (b1b)
        assert_eq!(u(2, 0, 0).sub(u(0, 1, 0)), u(1, u64::MAX, 0));
        assert_eq!(u(2, 0, 0).sub(u(0, 0, 1)), u(1, u64::MAX, u64::MAX));

        // shift_right_jam: shift == 0 and shift >= 192 (hi/mid/lo individually & all zero)
        assert_eq!(u(1, 2, 3).shift_right_jam(0), u(1, 2, 3));
        assert_eq!(u(1, 0, 0).shift_right_jam(192), u(0, 0, 1));
        assert_eq!(u(0, 1, 0).shift_right_jam(192), u(0, 0, 1));
        assert_eq!(u(0, 0, 1).shift_right_jam(192), u(0, 0, 1));
        assert_eq!(u(0, 0, 0).shift_right_jam(192), u(0, 0, 0));

        // shift in 1..64: jam bit with odd shifted lo, and high-only lo (jam == 0)
        assert_eq!(
            u(0x3, 0x5, 0x7).shift_right_jam(1),
            u(0x1, (1u64 << 63) | 0x2, (1u64 << 63) | 0x3)
        );
        assert_eq!(u(0, 0, 1u64 << 63).shift_right_jam(1), u(0, 0, 1u64 << 62));

        // shift == 64: lo == 0 vs lo != 0 with odd mid
        assert_eq!(u(5, 3, 0).shift_right_jam(64), u(0, 5, 3));
        assert_eq!(u(5, 3, 1).shift_right_jam(64), u(0, 5, 3));
        assert_eq!(u(5, 2, 1).shift_right_jam(64), u(0, 5, 3));

        // shift in 65..127: lo-only jam, mid-only non-jam, and full limb blend with odd lo + jam
        assert_eq!(u(0, 0, 1).shift_right_jam(65), u(0, 0, 1));
        assert_eq!(u(0, 1u64 << 63, 0).shift_right_jam(65), u(0, 0, 1u64 << 62));
        assert_eq!(
            u(0x3, 0x7, 0x1).shift_right_jam(65),
            u(0, 0x1, (1u64 << 63) | 0x3)
        );

        // shift == 128: lo/mid sticky and odd hi + jam
        assert_eq!(u(2, 0, 0).shift_right_jam(128), u(0, 0, 2));
        assert_eq!(u(2, 1, 0).shift_right_jam(128), u(0, 0, 3));
        assert_eq!(u(2, 0, 1).shift_right_jam(128), u(0, 0, 3));
        assert_eq!(u(3, 0, 1).shift_right_jam(128), u(0, 0, 3));

        // shift in 129..191: hi jam, hi non-jam, odd shifted hi + jam
        assert_eq!(u(1, 0, 0).shift_right_jam(129), u(0, 0, 1));
        assert_eq!(
            u(1u64 << 63, 0, 0).shift_right_jam(129),
            u(0, 0, 1u64 << 62)
        );
        assert_eq!(u(0x7, 0, 0).shift_right_jam(129), u(0, 0, 0x3));

        // leading_zeros & extract_top56_jam across all limb positions
        assert_eq!(u(0, 1, 0).leading_zeros(), 127);
        assert_eq!(u(0, 0, 1).leading_zeros(), 191);
        assert_eq!(u(0, 0, 1).extract_top56_jam(191), 1u64 << 55);
        assert_eq!(u(0, 0, 1u64 << 55).extract_top56_jam(136), 1u64 << 55);

        // shift_right_jam_u64 / u128 sticky-OR with odd shifted LSB and >=128 shift
        assert_eq!(shift_right_jam_u64(0b11, 1), 1);
        assert_eq!(shift_right_jam_u128(0b11, 1), 1);
        assert_eq!(shift_right_jam_u128(1, 128), 1);
        assert_eq!(shift_right_jam_u128(0, 128), 0);
    }

    #[test]
    fn fma_special_values_and_finite_branches() {
        let p0_s = 0u32;
        let n0_s = SIGN_F32;
        let pinf_s = INF_F32;
        let ninf_s = SIGN_F32 | INF_F32;
        let p2_s = 2.0f32.to_bits();
        let n2_s = (-2.0f32).to_bits();

        // Finite f32: negative * negative -> positive; raw_prod >= 2^47 branch (1.5 * 1.5)
        assert_eq!(
            fma_f32(1.0f32.to_bits(), n2_s, (-3.0f32).to_bits(), RN, false),
            7.0f32.to_bits()
        );
        assert_eq!(
            fma_f32(
                1.0f32.to_bits(),
                1.5f32.to_bits(),
                1.5f32.to_bits(),
                RN,
                false
            ),
            3.25f32.to_bits()
        );
        // Inf and zero special combinations for f32
        assert_eq!(fma_f32(p0_s, pinf_s, p0_s, RN, false), DEFAULT_NAN_F32);
        assert_eq!(fma_f32(pinf_s, pinf_s, p2_s, RN, false), pinf_s);
        assert_eq!(fma_f32(pinf_s, ninf_s, n2_s, RN, false), pinf_s);
        assert_eq!(fma_f32(pinf_s, ninf_s, p2_s, RN, false), DEFAULT_NAN_F32);
        assert_eq!(fma_f32(ninf_s, pinf_s, n2_s, RN, false), ninf_s);
        assert_eq!(fma_f32(ninf_s, ninf_s, n2_s, RN, false), DEFAULT_NAN_F32);
        assert_eq!(fma_f32(p2_s, ninf_s, n2_s, RN, false), pinf_s);
        assert_eq!(fma_f32(p2_s, pinf_s, n2_s, RN, false), ninf_s);
        assert_eq!(fma_f32(p2_s, n2_s, pinf_s, RN, false), ninf_s);
        assert_eq!(fma_f32(n0_s, n0_s, n2_s, RN, false), p0_s);
        assert_eq!(fma_f32(n0_s, n0_s, n2_s, RM, false), n0_s);
        assert_eq!(fma_f32(p0_s, n0_s, p2_s, RN, false), p0_s);
        assert_eq!(fma_f32(p0_s, n0_s, p2_s, RM, false), n0_s);
        assert_eq!(fma_f32(n0_s, p0_s, n2_s, RN, false), n0_s);
        assert_eq!(fma_f32(p0_s, p0_s, p2_s, RM, false), p0_s);

        let p0_d = 0u64;
        let n0_d = SIGN_F64;
        let pinf_d = INF_F64;
        let ninf_d = SIGN_F64 | INF_F64;
        let p2_d = 2.0f64.to_bits();
        let n2_d = (-2.0f64).to_bits();

        // Finite f64: negative * negative -> positive
        assert_eq!(
            fma_f64(1.0f64.to_bits(), n2_d, (-3.0f64).to_bits(), RN, false),
            7.0f64.to_bits()
        );
        // Inf and zero special combinations for f64
        assert_eq!(fma_f64(p0_d, pinf_d, p0_d, RN, false), DEFAULT_NAN_F64);
        assert_eq!(fma_f64(pinf_d, pinf_d, p2_d, RN, false), pinf_d);
        assert_eq!(fma_f64(pinf_d, ninf_d, n2_d, RN, false), pinf_d);
        assert_eq!(fma_f64(pinf_d, ninf_d, p2_d, RN, false), DEFAULT_NAN_F64);
        assert_eq!(fma_f64(ninf_d, pinf_d, n2_d, RN, false), ninf_d);
        assert_eq!(fma_f64(ninf_d, ninf_d, n2_d, RN, false), DEFAULT_NAN_F64);
        assert_eq!(fma_f64(p2_d, ninf_d, n2_d, RN, false), pinf_d);
        assert_eq!(fma_f64(p2_d, pinf_d, n2_d, RN, false), ninf_d);
        assert_eq!(fma_f64(p2_d, n2_d, pinf_d, RN, false), ninf_d);
        assert_eq!(fma_f64(n0_d, n0_d, n2_d, RN, false), p0_d);
        assert_eq!(fma_f64(n0_d, n0_d, n2_d, RM, false), n0_d);
        assert_eq!(fma_f64(p0_d, n0_d, p2_d, RN, false), p0_d);
        assert_eq!(fma_f64(p0_d, n0_d, p2_d, RM, false), n0_d);
        assert_eq!(fma_f64(n0_d, p0_d, n2_d, RN, false), n0_d);
        assert_eq!(fma_f64(p0_d, p0_d, p2_d, RM, false), p0_d);
    }

    #[test]
    fn div_sqrt_mul_sticky_and_signs() {
        // fmul_f64: (-inf) * (-finite) == +inf and (-inf) * (-inf) == +inf
        let ninf_d = SIGN_F64 | INF_F64;
        assert_eq!(fmul_f64(ninf_d, (-1.0f64).to_bits(), RN, false), INF_F64);
        assert_eq!(fmul_f64(ninf_d, ninf_d, RN, false), INF_F64);

        // fdiv_f64 sticky bit: 17/9 has quot&7==1 & rem!=0; 13/9 has quot&7==0 & rem!=0
        assert_eq!(
            fdiv_f64(17.0f64.to_bits(), 9.0f64.to_bits(), RP, false),
            fdiv_f64(17.0f64.to_bits(), 9.0f64.to_bits(), RZ, false).wrapping_add(1)
        );
        assert_eq!(
            fdiv_f64(13.0f64.to_bits(), 9.0f64.to_bits(), RP, false),
            fdiv_f64(13.0f64.to_bits(), 9.0f64.to_bits(), RZ, false).wrapping_add(1)
        );

        // fsqrt_f32 sticky bit (0x3F80_4000 has quot&7==0 & rem!=0) and NaN propagation
        assert_eq!(
            fsqrt_f32(0x3F80_4000, RP, false),
            fsqrt_f32(0x3F80_4000, RZ, false).wrapping_add(1)
        );
        assert_eq!(fsqrt_f32(0x7F80_0123, RN, false), 0x7FC0_0123);
        assert_eq!(fsqrt_f32(0x7F80_0123, RN, true), DEFAULT_NAN_F32);

        // fsqrt_f64 odd exponent (2.0), sticky OR with quot&7==1 (0x3FF0_0000_0600_0001),
        // sticky !=0 with quot&7==0 (0x3FF0_0000_1000_0000), and NaN propagation
        assert_eq!(
            fsqrt_f64(2.0f64.to_bits(), RN, false),
            2.0f64.sqrt().to_bits()
        );
        let x_odd = 0x3FF0_0000_0600_0001u64;
        assert_eq!(
            fsqrt_f64(x_odd, RP, false),
            fsqrt_f64(x_odd, RZ, false).wrapping_add(1)
        );
        let x_zero = 0x3FF0_0000_1000_0000u64;
        assert_eq!(
            fsqrt_f64(x_zero, RP, false),
            fsqrt_f64(x_zero, RZ, false).wrapping_add(1)
        );
        assert_eq!(
            fsqrt_f64(0x7FF0_0000_0000_0123, RN, false),
            0x7FF8_0000_0000_0123
        );
        assert_eq!(fsqrt_f64(0x7FF0_0000_0000_0123, RN, true), DEFAULT_NAN_F64);
    }

    #[test]
    fn fcvt_int_and_minmax_second_snan() {
        // Positive NaN f64 -> f32 preserves sign bit == 0
        assert_eq!(
            fcvt_f64_to_f32(0x7FF8_2468_A000_0000, RN, false),
            0x7FC1_2345
        );

        // int_to_f32 / int_to_f64 boundary values (0, small, lz < 37 / lz < 8, negative)
        assert_eq!(int_to_f32(0, false, true, RN), 0);
        assert_eq!(int_to_f32(0, true, true, RN), 0);
        assert_eq!(int_to_f32(1u64 << 30, true, false, RN), 0x4E80_0000);
        assert_eq!(int_to_f32((1u64 << 30) | 1, true, false, RP), 0x4E80_0001);
        assert_eq!(
            int_to_f32(u64::from((-5i32).cast_unsigned()), false, true, RN),
            (-5.0f32).to_bits()
        );
        assert_eq!(
            int_to_f32((-5i64).cast_unsigned(), true, true, RN),
            (-5.0f32).to_bits()
        );

        assert_eq!(int_to_f64(0, false, true, RN), 0);
        assert_eq!(int_to_f64(0, true, true, RN), 0);
        assert_eq!(
            int_to_f64(1u64 << 60, true, false, RN),
            0x43B0_0000_0000_0000
        );
        assert_eq!(
            int_to_f64((1u64 << 60) | 1, true, false, RP),
            0x43B0_0000_0000_0001
        );
        assert_eq!(
            int_to_f64(u64::from((-5i32).cast_unsigned()), false, true, RN),
            (-5.0f64).to_bits()
        );
        assert_eq!(
            int_to_f64((-5i64).cast_unsigned(), true, true, RN),
            (-5.0f64).to_bits()
        );

        // FMINNM / FMAXNM with sNaN on 2nd operand (f32 and f64)
        let five_s = 5.0f32.to_bits();
        let snan_s = 0x7F80_0123u32;
        assert_eq!(fmin_f32(five_s, snan_s, true, false), snan_s | QNAN_BIT_F32);
        let five_d = 5.0f64.to_bits();
        let snan_d = 0x7FF0_0000_0000_0777u64;
        assert_eq!(fmax_f64(five_d, snan_d, true, false), snan_d | QNAN_BIT_F64);
        assert_eq!(fmin_f64(five_d, snan_d, true, false), snan_d | QNAN_BIT_F64);
    }

    #[test]
    fn fma_qnan_addend_with_inf_zero_product() {
        let qnan_s = 0x7FC1_2345u32;
        let neg_qnan_s = 0xFFC1_2345u32;
        let snan_s = 0x7F80_0123u32;
        let pinf_s = INF_F32;
        let ninf_s = SIGN_F32 | INF_F32;
        let p0_s = 0u32;
        let n0_s = SIGN_F32;
        let one_s = 1.0f32.to_bits();

        // f32: qNaN addend + inf*0 or 0*inf -> DEFAULT_NAN_F32 for both DN=0 and DN=1
        for dn in [false, true] {
            assert_eq!(fma_f32(qnan_s, pinf_s, p0_s, RN, dn), DEFAULT_NAN_F32);
            assert_eq!(fma_f32(qnan_s, p0_s, pinf_s, RN, dn), DEFAULT_NAN_F32);
            assert_eq!(fma_f32(neg_qnan_s, ninf_s, n0_s, RN, dn), DEFAULT_NAN_F32);
            assert_eq!(fma_f32(neg_qnan_s, n0_s, ninf_s, RN, dn), DEFAULT_NAN_F32);
        }
        // f32: sNaN addend + inf*0 propagates quieted sNaN when DN=0, DEFAULT_NAN when DN=1
        assert_eq!(
            fma_f32(snan_s, pinf_s, p0_s, RN, false),
            snan_s | QNAN_BIT_F32
        );
        assert_eq!(
            fma_f32(snan_s, p0_s, pinf_s, RN, false),
            snan_s | QNAN_BIT_F32
        );
        assert_eq!(fma_f32(snan_s, pinf_s, p0_s, RN, true), DEFAULT_NAN_F32);
        // f32: control cases preserve qNaN payload when DN=0
        assert_eq!(fma_f32(qnan_s, one_s, p0_s, RN, false), qnan_s);
        assert_eq!(fma_f32(qnan_s, p0_s, one_s, RN, false), qnan_s);
        assert_eq!(fma_f32(qnan_s, pinf_s, one_s, RN, false), qnan_s);
        assert_eq!(fma_f32(qnan_s, one_s, pinf_s, RN, false), qnan_s);
        assert_eq!(fma_f32(qnan_s, one_s, p0_s, RN, true), DEFAULT_NAN_F32);

        let qnan_d = 0x7FF9_1234_5678_9ABCu64;
        let neg_qnan_d = 0xFFF9_1234_5678_9ABCu64;
        let snan_d = 0x7FF0_0000_0000_0777u64;
        let pinf_d = INF_F64;
        let ninf_d = SIGN_F64 | INF_F64;
        let p0_d = 0u64;
        let n0_d = SIGN_F64;
        let one_d = 1.0f64.to_bits();

        // f64: qNaN addend + inf*0 or 0*inf -> DEFAULT_NAN_F64 for both DN=0 and DN=1
        for dn in [false, true] {
            assert_eq!(fma_f64(qnan_d, pinf_d, p0_d, RN, dn), DEFAULT_NAN_F64);
            assert_eq!(fma_f64(qnan_d, p0_d, pinf_d, RN, dn), DEFAULT_NAN_F64);
            assert_eq!(fma_f64(neg_qnan_d, ninf_d, n0_d, RN, dn), DEFAULT_NAN_F64);
            assert_eq!(fma_f64(neg_qnan_d, n0_d, ninf_d, RN, dn), DEFAULT_NAN_F64);
        }
        // f64: sNaN addend + inf*0 propagates quieted sNaN when DN=0, DEFAULT_NAN when DN=1
        assert_eq!(
            fma_f64(snan_d, pinf_d, p0_d, RN, false),
            snan_d | QNAN_BIT_F64
        );
        assert_eq!(
            fma_f64(snan_d, p0_d, pinf_d, RN, false),
            snan_d | QNAN_BIT_F64
        );
        assert_eq!(fma_f64(snan_d, pinf_d, p0_d, RN, true), DEFAULT_NAN_F64);
        // f64: control cases preserve qNaN payload when DN=0
        assert_eq!(fma_f64(qnan_d, one_d, p0_d, RN, false), qnan_d);
        assert_eq!(fma_f64(qnan_d, p0_d, one_d, RN, false), qnan_d);
        assert_eq!(fma_f64(qnan_d, pinf_d, one_d, RN, false), qnan_d);
        assert_eq!(fma_f64(qnan_d, one_d, pinf_d, RN, false), qnan_d);
        assert_eq!(fma_f64(qnan_d, one_d, p0_d, RN, true), DEFAULT_NAN_F64);
    }

    #[test]
    fn frint_exact_f32_rounding_inexact_and_nan() {
        // Non-integers across all 4 IEEE rounding modes -> inexact = true
        for (mode, cases) in [
            (
                FrintMode::TieEven,
                [
                    (1.25f32, 1.0f32),
                    (1.75, 2.0),
                    (-1.25, -1.0),
                    (-1.75, -2.0),
                    (-0.25, -0.0),
                ],
            ),
            (
                FrintMode::PlusInfinity,
                [
                    (1.25, 2.0),
                    (1.75, 2.0),
                    (-1.25, -1.0),
                    (-1.75, -1.0),
                    (-0.25, -0.0),
                ],
            ),
            (
                FrintMode::MinusInfinity,
                [
                    (1.25, 1.0),
                    (1.75, 1.0),
                    (-1.25, -2.0),
                    (-1.75, -2.0),
                    (-0.25, -1.0),
                ],
            ),
            (
                FrintMode::Zero,
                [
                    (1.25, 1.0),
                    (1.75, 1.0),
                    (-1.25, -1.0),
                    (-1.75, -1.0),
                    (-0.25, -0.0),
                ],
            ),
        ] {
            for (input, want) in cases {
                assert_eq!(
                    frint_f32(input.to_bits(), mode, false, true),
                    FrintResult {
                        bits: want.to_bits(),
                        ixc: true,
                        ioc: false,
                    }
                );
                assert_eq!(
                    frint_f32(input.to_bits(), mode, false, false),
                    FrintResult {
                        bits: want.to_bits(),
                        ixc: false,
                        ioc: false,
                    }
                );
            }
        }

        // Exact integers, signed zeros, and +/-Inf -> inexact = false, ioc = false
        for mode in [
            FrintMode::TieEven,
            FrintMode::PlusInfinity,
            FrintMode::MinusInfinity,
            FrintMode::Zero,
            FrintMode::TieAway,
        ] {
            for val in [2.0f32, -3.0, 0.0, -0.0, f32::INFINITY, f32::NEG_INFINITY] {
                assert_eq!(
                    frint_f32(val.to_bits(), mode, false, true),
                    FrintResult {
                        bits: val.to_bits(),
                        ixc: false,
                        ioc: false,
                    }
                );
            }
        }
    }

    #[test]
    fn frint_exact_f64_rounding_inexact_and_nan() {
        // Non-integers across all 4 IEEE rounding modes -> inexact = true
        for (mode, cases) in [
            (
                FrintMode::TieEven,
                [
                    (1.25f64, 1.0f64),
                    (1.75, 2.0),
                    (-1.25, -1.0),
                    (-1.75, -2.0),
                    (-0.25, -0.0),
                ],
            ),
            (
                FrintMode::PlusInfinity,
                [
                    (1.25, 2.0),
                    (1.75, 2.0),
                    (-1.25, -1.0),
                    (-1.75, -1.0),
                    (-0.25, -0.0),
                ],
            ),
            (
                FrintMode::MinusInfinity,
                [
                    (1.25, 1.0),
                    (1.75, 1.0),
                    (-1.25, -2.0),
                    (-1.75, -2.0),
                    (-0.25, -1.0),
                ],
            ),
            (
                FrintMode::Zero,
                [
                    (1.25, 1.0),
                    (1.75, 1.0),
                    (-1.25, -1.0),
                    (-1.75, -1.0),
                    (-0.25, -0.0),
                ],
            ),
        ] {
            for (input, want) in cases {
                assert_eq!(
                    frint_f64(input.to_bits(), mode, false, true),
                    FrintResult {
                        bits: want.to_bits(),
                        ixc: true,
                        ioc: false,
                    }
                );
                assert_eq!(
                    frint_f64(input.to_bits(), mode, false, false),
                    FrintResult {
                        bits: want.to_bits(),
                        ixc: false,
                        ioc: false,
                    }
                );
            }
        }

        // Exact integers, signed zeros, and +/-Inf -> inexact = false, ioc = false
        for mode in [
            FrintMode::TieEven,
            FrintMode::PlusInfinity,
            FrintMode::MinusInfinity,
            FrintMode::Zero,
            FrintMode::TieAway,
        ] {
            for val in [2.0f64, -3.0, 0.0, -0.0, f64::INFINITY, f64::NEG_INFINITY] {
                assert_eq!(
                    frint_f64(val.to_bits(), mode, false, true),
                    FrintResult {
                        bits: val.to_bits(),
                        ixc: false,
                        ioc: false,
                    }
                );
            }
        }
    }

    #[test]
    fn frint_nan_ioc_and_dn_behavior() {
        // qNaN never raises IOC or IXC; sNaN (#44 exact repros) raises IOC on both DN=0 and DN=1
        let qnan_s = 0x7FC1_2345u32;
        let snan_s = 0x7F8A_F89Cu32;
        let qnan_d = 0x7FF9_1234_5678_9ABCu64;
        let snan_d = 0x7FF3_1006_AFDF_0BB7u64;

        for exact in [false, true] {
            assert_eq!(
                frint_f32(qnan_s, FrintMode::TieEven, false, exact),
                FrintResult {
                    bits: qnan_s,
                    ixc: false,
                    ioc: false,
                }
            );
            assert_eq!(
                frint_f32(qnan_s, FrintMode::TieEven, true, exact),
                FrintResult {
                    bits: DEFAULT_NAN_F32,
                    ixc: false,
                    ioc: false,
                }
            );
            assert_eq!(
                frint_f32(snan_s, FrintMode::TieEven, false, exact),
                FrintResult {
                    bits: snan_s | QNAN_BIT_F32,
                    ixc: false,
                    ioc: true,
                }
            );
            assert_eq!(
                frint_f32(snan_s, FrintMode::TieEven, true, exact),
                FrintResult {
                    bits: DEFAULT_NAN_F32,
                    ixc: false,
                    ioc: true,
                }
            );

            assert_eq!(
                frint_f64(qnan_d, FrintMode::TieEven, false, exact),
                FrintResult {
                    bits: qnan_d,
                    ixc: false,
                    ioc: false,
                }
            );
            assert_eq!(
                frint_f64(qnan_d, FrintMode::TieEven, true, exact),
                FrintResult {
                    bits: DEFAULT_NAN_F64,
                    ixc: false,
                    ioc: false,
                }
            );
            assert_eq!(
                frint_f64(snan_d, FrintMode::TieEven, false, exact),
                FrintResult {
                    bits: snan_d | QNAN_BIT_F64,
                    ixc: false,
                    ioc: true,
                }
            );
            assert_eq!(
                frint_f64(snan_d, FrintMode::TieEven, true, exact),
                FrintResult {
                    bits: DEFAULT_NAN_F64,
                    ixc: false,
                    ioc: true,
                }
            );
        }
    }

    #[test]
    fn frecpe_and_frsqrte_cover_normal_subnormal_overflow_and_specials() {
        // FRECPE f32: 1.0 -> 0x3F7F_8000, 2.0 -> 0x3EFF_8000, ±Inf -> ±0.0, ±0.0 -> ±Inf (DZC).
        assert_eq!(frecpe_f32(1.0f32.to_bits(), RN, false), (0x3F7F_8000, 0));
        assert_eq!(frecpe_f32(2.0f32.to_bits(), RN, false), (0x3EFF_8000, 0));
        assert_eq!(frecpe_f32(f32::INFINITY.to_bits(), RN, false), (0, 0));
        assert_eq!(
            frecpe_f32(f32::NEG_INFINITY.to_bits(), RN, false),
            (SIGN_F32, 0)
        );
        assert_eq!(frecpe_f32(0, RN, false), (INF_F32, Fpsr::DZC_BIT));
        assert_eq!(
            frecpe_f32(SIGN_F32, RN, false),
            (SIGN_F32 | INF_F32, Fpsr::DZC_BIT)
        );
        assert_eq!(frecpe_f32(0x7FC1_2345, RN, true), (DEFAULT_NAN_F32, 0));
        assert_eq!(
            frecpe_f32(0x7F80_0123, RN, true),
            (DEFAULT_NAN_F32, Fpsr::IOC_BIT)
        );
        // Subnormal outputs: exp=126 (res_exp=-127) and exp=127 (res_exp=-128).
        assert_eq!(frecpe_f32(0x7E80_0000, RN, false), (0x007F_C000, 0));
        assert_eq!(frecpe_f32(0x7F00_0000, RN, false), (0x003F_E000, 0));
        // Subnormal input with exp=-128 does NOT overflow (res_exp=127 -> normal); exp=-129 overflows (OFC|IXC).
        assert_eq!(frecpe_f32(0x0020_0000, RN, false), (0x7F7F_8000, 0));
        assert_eq!(
            frecpe_f32(0x0010_0000, RN, false),
            (INF_F32, Fpsr::OFC_BIT | Fpsr::IXC_BIT)
        );
        assert_eq!(
            frecpe_f32(0x0010_0000, RZ, false),
            (MAX_FINITE_F32, Fpsr::OFC_BIT | Fpsr::IXC_BIT)
        );
        assert_eq!(
            frecpe_f32(SIGN_F32 | 0x0010_0000, RZ, false),
            (SIGN_F32 | MAX_FINITE_F32, Fpsr::OFC_BIT | Fpsr::IXC_BIT)
        );

        // FRECPE f64: normal, subnormal outputs (exp=1022, 1023), exp=-1024 vs -1025, specials.
        assert_eq!(
            frecpe_f64(1.0f64.to_bits(), RN, false),
            (0x3FEF_F000_0000_0000, 0)
        );
        assert_eq!(frecpe_f64(f64::INFINITY.to_bits(), RN, false), (0, 0));
        assert_eq!(frecpe_f64(0, RN, false), (INF_F64, Fpsr::DZC_BIT));
        assert_eq!(
            frecpe_f64(0x7FF9_1234_5678_9ABC, RN, true),
            (DEFAULT_NAN_F64, 0)
        );
        assert_eq!(
            frecpe_f64(0x7FF0_0000_0000_0123, RN, true),
            (DEFAULT_NAN_F64, Fpsr::IOC_BIT)
        );
        assert_eq!(
            frecpe_f64(0x7FD0_0000_0000_0000, RN, false),
            (0x000F_F800_0000_0000, 0)
        );
        assert_eq!(
            frecpe_f64(0x7FE0_0000_0000_0000, RN, false),
            (0x0007_FC00_0000_0000, 0)
        );
        assert_eq!(
            frecpe_f64(0x0004_0000_0000_0000, RN, false),
            (0x7FEF_F000_0000_0000, 0)
        );
        assert_eq!(
            frecpe_f64(0x0002_0000_0000_0000, RN, false),
            (INF_F64, Fpsr::OFC_BIT | Fpsr::IXC_BIT)
        );
        assert_eq!(
            frecpe_f64(0x0002_0000_0000_0000, RZ, false),
            (MAX_FINITE_F64, Fpsr::OFC_BIT | Fpsr::IXC_BIT)
        );

        // FRSQRTE f32/f64: even exp (1.0, 1.5), odd exp (2.0, odd scaled 257), ±0.0 (DZC), ±Inf, negative finite (IOC), NaN.
        assert_eq!(frsqrte_f32(1.0f32.to_bits(), false), (0x3F7F_8000, 0));
        assert_eq!(frsqrte_f32(2.0f32.to_bits(), false), (0x3F34_8000, 0));
        assert_eq!(frsqrte_f32(0x4000_8000, false), (0x3F34_8000, 0));
        assert_eq!(
            frsqrte_f64(1.5f64.to_bits(), false),
            (0x3FEA_1000_0000_0000, 0)
        );
        assert_eq!(frsqrte_f32(0, false), (INF_F32, Fpsr::DZC_BIT));
        assert_eq!(
            frsqrte_f32(SIGN_F32, false),
            (SIGN_F32 | INF_F32, Fpsr::DZC_BIT)
        );
        assert_eq!(frsqrte_f32(f32::INFINITY.to_bits(), false), (0, 0));
        assert_eq!(
            frsqrte_f32(f32::NEG_INFINITY.to_bits(), false),
            (DEFAULT_NAN_F32, Fpsr::IOC_BIT)
        );
        assert_eq!(
            frsqrte_f32((-1.0f32).to_bits(), false),
            (DEFAULT_NAN_F32, Fpsr::IOC_BIT)
        );
        assert_eq!(frsqrte_f32(0x7FC1_2345, true), (DEFAULT_NAN_F32, 0));
        assert_eq!(
            frsqrte_f32(0x7F80_0123, true),
            (DEFAULT_NAN_F32, Fpsr::IOC_BIT)
        );

        assert_eq!(
            frsqrte_f64(1.0f64.to_bits(), false),
            (0x3FEF_F000_0000_0000, 0)
        );
        assert_eq!(
            frsqrte_f64(2.0f64.to_bits(), false),
            (0x3FE6_9000_0000_0000, 0)
        );
        assert_eq!(frsqrte_f64(0, false), (INF_F64, Fpsr::DZC_BIT));
        assert_eq!(frsqrte_f64(f64::INFINITY.to_bits(), false), (0, 0));
        assert_eq!(
            frsqrte_f64(f64::NEG_INFINITY.to_bits(), false),
            (DEFAULT_NAN_F64, Fpsr::IOC_BIT)
        );
        assert_eq!(
            frsqrte_f64((-2.0f64).to_bits(), false),
            (DEFAULT_NAN_F64, Fpsr::IOC_BIT)
        );
        assert_eq!(
            frsqrte_f64(0x7FF9_1234_5678_9ABC, true),
            (DEFAULT_NAN_F64, 0)
        );
        assert_eq!(
            frsqrte_f64(0x7FF0_0000_0000_0123, true),
            (DEFAULT_NAN_F64, Fpsr::IOC_BIT)
        );
    }

    #[test]
    fn frecps_and_frsqrts_cover_fused_step_and_specials() {
        // FRECPS: 2.0 - a * b; negative op1, Inf * finite -> -Inf, Inf * 0 -> +2.0, NaN propagation.
        assert_eq!(
            frecps_f32(1.5f32.to_bits(), 2.0f32.to_bits(), RN, false),
            (-1.0f32).to_bits()
        );
        assert_eq!(
            frecps_f32((-1.5f32).to_bits(), 2.0f32.to_bits(), RN, false),
            5.0f32.to_bits()
        );
        assert_eq!(
            frecps_f32(f32::INFINITY.to_bits(), 2.0f32.to_bits(), RN, false),
            f32::NEG_INFINITY.to_bits()
        );
        assert_eq!(
            frecps_f32(2.0f32.to_bits(), f32::INFINITY.to_bits(), RN, false),
            f32::NEG_INFINITY.to_bits()
        );
        assert_eq!(
            frecps_f32(f32::INFINITY.to_bits(), 0, RN, false),
            2.0f32.to_bits()
        );
        assert_eq!(
            frecps_f32(0, f32::INFINITY.to_bits(), RN, false),
            2.0f32.to_bits()
        );
        assert_eq!(
            frecps_f32(0x7FC1_2345, 1.0f32.to_bits(), RN, true),
            DEFAULT_NAN_F32
        );

        assert_eq!(
            frecps_f64(1.5f64.to_bits(), 2.0f64.to_bits(), RN, false),
            (-1.0f64).to_bits()
        );
        assert_eq!(
            frecps_f64((-1.5f64).to_bits(), 2.0f64.to_bits(), RN, false),
            5.0f64.to_bits()
        );
        assert_eq!(
            frecps_f64(f64::INFINITY.to_bits(), 2.0f64.to_bits(), RN, false),
            f64::NEG_INFINITY.to_bits()
        );
        assert_eq!(
            frecps_f64(2.0f64.to_bits(), f64::INFINITY.to_bits(), RN, false),
            f64::NEG_INFINITY.to_bits()
        );
        assert_eq!(
            frecps_f64(f64::INFINITY.to_bits(), 0, RN, false),
            2.0f64.to_bits()
        );
        assert_eq!(
            frecps_f64(0, f64::INFINITY.to_bits(), RN, false),
            2.0f64.to_bits()
        );
        assert_eq!(
            frecps_f64(0x7FF9_1234_5678_9ABC, 1.0f64.to_bits(), RN, true),
            DEFAULT_NAN_F64
        );
    }

    #[test]
    fn frsqrts_covers_fused_step_and_specials() {
        // FRSQRTS: (3.0 - a * b) / 2.0; negative op1, Inf * ±Inf/finite, Zero * finite -> +1.5.
        assert_eq!(
            frsqrts_f32(1.0f32.to_bits(), 1.0f32.to_bits(), RN, false),
            1.0f32.to_bits()
        );
        assert_eq!(
            frsqrts_f32((-1.0f32).to_bits(), 1.0f32.to_bits(), RN, false),
            2.0f32.to_bits()
        );
        assert_eq!(
            frsqrts_f32(f32::INFINITY.to_bits(), 0, RN, false),
            1.5f32.to_bits()
        );
        assert_eq!(
            frsqrts_f32(0, f32::INFINITY.to_bits(), RN, false),
            1.5f32.to_bits()
        );
        assert_eq!(
            frsqrts_f32(f32::INFINITY.to_bits(), f32::INFINITY.to_bits(), RN, false),
            f32::NEG_INFINITY.to_bits()
        );
        assert_eq!(
            frsqrts_f32(
                f32::INFINITY.to_bits(),
                f32::NEG_INFINITY.to_bits(),
                RN,
                false
            ),
            f32::INFINITY.to_bits()
        );
        assert_eq!(
            frsqrts_f32(f32::INFINITY.to_bits(), (-2.0f32).to_bits(), RN, false),
            f32::INFINITY.to_bits()
        );
        assert_eq!(
            frsqrts_f32(2.0f32.to_bits(), f32::INFINITY.to_bits(), RN, false),
            f32::NEG_INFINITY.to_bits()
        );
        assert_eq!(
            frsqrts_f32(2.0f32.to_bits(), f32::NEG_INFINITY.to_bits(), RN, false),
            f32::INFINITY.to_bits()
        );
        assert_eq!(
            frsqrts_f32(0, 5.0f32.to_bits(), RN, false),
            1.5f32.to_bits()
        );
        assert_eq!(
            frsqrts_f32(5.0f32.to_bits(), 0, RN, false),
            1.5f32.to_bits()
        );
        assert_eq!(
            frsqrts_f32(0x7FC1_2345, 1.0f32.to_bits(), RN, true),
            DEFAULT_NAN_F32
        );

        assert_eq!(
            frsqrts_f64(1.0f64.to_bits(), 1.0f64.to_bits(), RN, false),
            1.0f64.to_bits()
        );
        assert_eq!(
            frsqrts_f64((-1.0f64).to_bits(), 1.0f64.to_bits(), RN, false),
            2.0f64.to_bits()
        );
        assert_eq!(
            frsqrts_f64(f64::INFINITY.to_bits(), 0, RN, false),
            1.5f64.to_bits()
        );
        assert_eq!(
            frsqrts_f64(0, f64::INFINITY.to_bits(), RN, false),
            1.5f64.to_bits()
        );
        assert_eq!(
            frsqrts_f64(f64::INFINITY.to_bits(), f64::INFINITY.to_bits(), RN, false),
            f64::NEG_INFINITY.to_bits()
        );
        assert_eq!(
            frsqrts_f64(
                f64::INFINITY.to_bits(),
                f64::NEG_INFINITY.to_bits(),
                RN,
                false
            ),
            f64::INFINITY.to_bits()
        );
        assert_eq!(
            frsqrts_f64(f64::INFINITY.to_bits(), (-2.0f64).to_bits(), RN, false),
            f64::INFINITY.to_bits()
        );
        assert_eq!(
            frsqrts_f64(2.0f64.to_bits(), f64::INFINITY.to_bits(), RN, false),
            f64::NEG_INFINITY.to_bits()
        );
        assert_eq!(
            frsqrts_f64(2.0f64.to_bits(), f64::NEG_INFINITY.to_bits(), RN, false),
            f64::INFINITY.to_bits()
        );
        assert_eq!(
            frsqrts_f64(0, 5.0f64.to_bits(), RN, false),
            1.5f64.to_bits()
        );
        assert_eq!(
            frsqrts_f64(5.0f64.to_bits(), 0, RN, false),
            1.5f64.to_bits()
        );
        assert_eq!(
            frsqrts_f64(0x7FF9_1234_5678_9ABC, 1.0f64.to_bits(), RN, true),
            DEFAULT_NAN_F64
        );
    }
}
