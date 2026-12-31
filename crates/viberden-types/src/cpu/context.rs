//! Architectural AArch64 CPU context and floating-point control/status register types.
//!
//! All types in this module are pure Layer 1 data representations with zero host-architecture,
//! HOS, or Dynarmic-specific fields (`docs/architecture.md` §6.1, §6.2, §15).

use crate::addr::GuestVAddr;

/// Number of AArch64 general-purpose 64-bit registers (`X0..X30`).
pub const GPR_COUNT: usize = 31;

/// Number of AArch64 128-bit SIMD/FP vector registers (`V0..V31`).
pub const SIMD_COUNT: usize = 32;

/// AArch64 processor state (`PSTATE`) register snapshot.
///
/// Stores the full raw 32-bit value losslessly while exposing typed `NZCV` condition flag
/// accessors.
#[repr(transparent)]
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Hash, viberden_state::SaveState)]
pub struct Pstate(u32);

impl Pstate {
    /// Negative condition flag (`N`, bit 31).
    pub const N_BIT: u32 = 0x8000_0000;
    /// Zero condition flag (`Z`, bit 30).
    pub const Z_BIT: u32 = 0x4000_0000;
    /// Carry condition flag (`C`, bit 29).
    pub const C_BIT: u32 = 0x2000_0000;
    /// Overflow condition flag (`V`, bit 28).
    pub const V_BIT: u32 = 0x1000_0000;
    /// Combined mask of the `NZCV` condition flags (bits 31..28).
    pub const NZCV_MASK: u32 = 0xF000_0000;

    /// Wraps a raw 32-bit `PSTATE` value without masking reserved bits.
    #[must_use]
    pub const fn new(raw: u32) -> Self {
        Self(raw)
    }

    /// Returns the raw 32-bit `PSTATE` value.
    #[must_use]
    pub const fn raw(self) -> u32 {
        self.0
    }

    /// Returns `true` if the Negative (`N`) condition flag is set.
    #[must_use]
    pub const fn n(self) -> bool {
        (self.0 & Self::N_BIT) != 0
    }

    /// Returns `true` if the Zero (`Z`) condition flag is set.
    #[must_use]
    pub const fn z(self) -> bool {
        (self.0 & Self::Z_BIT) != 0
    }

    /// Returns `true` if the Carry (`C`) condition flag is set.
    #[must_use]
    pub const fn c(self) -> bool {
        (self.0 & Self::C_BIT) != 0
    }

    /// Returns `true` if the Overflow (`V`) condition flag is set.
    #[must_use]
    pub const fn v(self) -> bool {
        (self.0 & Self::V_BIT) != 0
    }

    /// Returns only the `NZCV` bits (bits 31..28), with all lower bits cleared.
    #[must_use]
    pub const fn nzcv_bits(self) -> u32 {
        self.0 & Self::NZCV_MASK
    }

    /// Returns a copy with `NZCV` updated while preserving all bits outside [`Self::NZCV_MASK`].
    #[must_use]
    #[expect(
        clippy::fn_params_excessive_bools,
        reason = "AArch64 NZCV condition flags are four distinct architectural booleans"
    )]
    pub const fn with_nzcv(self, n: bool, z: bool, c: bool, v: bool) -> Self {
        let mut bits = self.0 & !Self::NZCV_MASK;
        if n {
            bits |= Self::N_BIT;
        }
        if z {
            bits |= Self::Z_BIT;
        }
        if c {
            bits |= Self::C_BIT;
        }
        if v {
            bits |= Self::V_BIT;
        }
        Self(bits)
    }
}

/// IEEE-754 / AArch64 floating-point rounding mode encoded in `FPCR.RMode` (bits 23..22).
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Hash)]
pub enum FpRoundingMode {
    /// Round to nearest, ties to even (`0b00`, architectural default).
    #[default]
    TieEven,
    /// Round towards plus infinity (`0b01`).
    PlusInfinity,
    /// Round towards minus infinity (`0b10`).
    MinusInfinity,
    /// Round towards zero (`0b11`).
    Zero,
}

/// AArch64 Floating-Point Control Register (`FPCR`).
///
/// Preserves all raw 32 bits losslessly in [`Self::raw`]. See [`CpuContext::fpcr`] for the
/// distinction between lossless ABI struct round-trip and backend executable bit masking.
#[repr(transparent)]
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Hash, viberden_state::SaveState)]
pub struct Fpcr(u32);

impl Fpcr {
    /// Alternative half-precision control bit (`AHP`, bit 26).
    pub const AHP_BIT: u32 = 0x0400_0000;
    /// Default NaN mode control bit (`DN`, bit 25).
    pub const DN_BIT: u32 = 0x0200_0000;
    /// Flush-to-zero mode control bit (`FZ`, bit 24; `docs/architecture.md` §6.2).
    pub const FZ_BIT: u32 = 0x0100_0000;
    /// Rounding mode field mask (`RMode`, bits 23..22).
    pub const RMODE_MASK: u32 = 0x00C0_0000;
    /// Flush-to-zero mode for half-precision (`FZ16`, bit 19, ARMv8.2-FP16).
    pub const FZ16_BIT: u32 = 0x0008_0000;

    /// Wraps a raw 32-bit `FPCR` value without masking any bits.
    #[must_use]
    pub const fn new(raw: u32) -> Self {
        Self(raw)
    }

    /// Returns the raw 32-bit `FPCR` value.
    #[must_use]
    pub const fn raw(self) -> u32 {
        self.0
    }

    /// Returns `true` if `AHP` (bit 26) is set.
    #[must_use]
    pub const fn ahp(self) -> bool {
        (self.0 & Self::AHP_BIT) != 0
    }

    /// Returns `true` if `DN` (bit 25) is set.
    #[must_use]
    pub const fn dn(self) -> bool {
        (self.0 & Self::DN_BIT) != 0
    }

    /// Returns `true` if `FZ` (bit 24) is set.
    #[must_use]
    pub const fn fz(self) -> bool {
        (self.0 & Self::FZ_BIT) != 0
    }

    /// Returns `true` if `FZ16` (bit 19) is set.
    #[must_use]
    pub const fn fz16(self) -> bool {
        (self.0 & Self::FZ16_BIT) != 0
    }

    /// Decodes the `RMode` field (bits 23..22) into [`FpRoundingMode`].
    #[must_use]
    pub const fn rounding_mode(self) -> FpRoundingMode {
        // Match shifted bit patterns directly to avoid arithmetic/shift side-effect lints.
        match self.0 & Self::RMODE_MASK {
            0x0000_0000 => FpRoundingMode::TieEven,
            0x0040_0000 => FpRoundingMode::PlusInfinity,
            0x0080_0000 => FpRoundingMode::MinusInfinity,
            _ => FpRoundingMode::Zero,
        }
    }
}

/// AArch64 Floating-Point Status Register (`FPSR`).
///
/// Preserves all raw 32 bits losslessly in [`Self::raw`] for `viberden-cpu-oracle`
/// (`docs/architecture.md` §6.2). See [`CpuContext::fpsr`] for backend executable bit masking.
#[repr(transparent)]
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Hash, viberden_state::SaveState)]
pub struct Fpsr(u32);

impl Fpsr {
    /// Cumulative saturation flag (`QC`, bit 27).
    pub const QC_BIT: u32 = 0x0800_0000;
    /// Input Denormal cumulative floating-point exception bit (`IDC`, bit 7).
    pub const IDC_BIT: u32 = 0x0000_0080;
    /// Inexact cumulative floating-point exception bit (`IXC`, bit 4).
    pub const IXC_BIT: u32 = 0x0000_0010;
    /// Underflow cumulative floating-point exception bit (`UFC`, bit 3).
    pub const UFC_BIT: u32 = 0x0000_0008;
    /// Overflow cumulative floating-point exception bit (`OFC`, bit 2).
    pub const OFC_BIT: u32 = 0x0000_0004;
    /// Divide by Zero cumulative floating-point exception bit (`DZC`, bit 1).
    pub const DZC_BIT: u32 = 0x0000_0002;
    /// Invalid Operation cumulative floating-point exception bit (`IOC`, bit 0).
    pub const IOC_BIT: u32 = 0x0000_0001;
    /// Mask of the 6 IEEE-754 cumulative exception flags (`IDC | IXC | UFC | OFC | DZC | IOC`).
    pub const EXCEPTION_MASK: u32 = 0x0000_009F;
    /// Mask of all cumulative status flags (`QC | EXCEPTION_MASK`).
    pub const CUMULATIVE_MASK: u32 = 0x0800_009F;

    /// Wraps a raw 32-bit `FPSR` value without masking any bits.
    #[must_use]
    pub const fn new(raw: u32) -> Self {
        Self(raw)
    }

    /// Returns the raw 32-bit `FPSR` value.
    #[must_use]
    pub const fn raw(self) -> u32 {
        self.0
    }

    /// Returns `true` if `QC` (bit 27) is set.
    #[must_use]
    pub const fn qc(self) -> bool {
        (self.0 & Self::QC_BIT) != 0
    }

    /// Returns `true` if `IDC` (bit 7) is set.
    #[must_use]
    pub const fn idc(self) -> bool {
        (self.0 & Self::IDC_BIT) != 0
    }

    /// Returns `true` if `IXC` (bit 4) is set.
    #[must_use]
    pub const fn ixc(self) -> bool {
        (self.0 & Self::IXC_BIT) != 0
    }

    /// Returns `true` if `UFC` (bit 3) is set.
    #[must_use]
    pub const fn ufc(self) -> bool {
        (self.0 & Self::UFC_BIT) != 0
    }

    /// Returns `true` if `OFC` (bit 2) is set.
    #[must_use]
    pub const fn ofc(self) -> bool {
        (self.0 & Self::OFC_BIT) != 0
    }

    /// Returns `true` if `DZC` (bit 1) is set.
    #[must_use]
    pub const fn dzc(self) -> bool {
        (self.0 & Self::DZC_BIT) != 0
    }

    /// Returns `true` if `IOC` (bit 0) is set.
    #[must_use]
    pub const fn ioc(self) -> bool {
        (self.0 & Self::IOC_BIT) != 0
    }

    /// Returns `true` if any of the 6 IEEE-754 exception flags in [`Self::EXCEPTION_MASK`] is set.
    #[must_use]
    pub const fn has_any_exception(self) -> bool {
        (self.0 & Self::EXCEPTION_MASK) != 0
    }

    /// Returns `true` if `QC` or any IEEE-754 exception flag in [`Self::CUMULATIVE_MASK`] is set.
    #[must_use]
    pub const fn has_any_cumulative_flag(self) -> bool {
        (self.0 & Self::CUMULATIVE_MASK) != 0
    }

    /// Merges cumulative flags from `other` into `self` via bitwise OR over
    /// [`Self::CUMULATIVE_MASK`], preserving all non-cumulative bits of `self`.
    #[must_use]
    pub const fn union_cumulative(self, other: Self) -> Self {
        Self(self.0 | (other.0 & Self::CUMULATIVE_MASK))
    }
}

/// Splits a 128-bit SIMD register value into a little-endian `[lo, hi]` pair of `u64` lanes
/// (lane 0 = bits `0..63`, lane 1 = bits `64..127`).
#[must_use]
pub const fn u128_to_le_u64_pair(value: u128) -> [u64; 2] {
    let [
        b0,
        b1,
        b2,
        b3,
        b4,
        b5,
        b6,
        b7,
        b8,
        b9,
        b10,
        b11,
        b12,
        b13,
        b14,
        b15,
    ] = value.to_le_bytes();
    [
        u64::from_le_bytes([b0, b1, b2, b3, b4, b5, b6, b7]),
        u64::from_le_bytes([b8, b9, b10, b11, b12, b13, b14, b15]),
    ]
}

/// Reassembles a 128-bit SIMD register value from a little-endian `[lo, hi]` pair of `u64` lanes
/// (lane 0 = bits `0..63`, lane 1 = bits `64..127`).
#[must_use]
pub const fn u128_from_le_u64_pair(pair: [u64; 2]) -> u128 {
    let [lo, hi] = pair;
    let [b0, b1, b2, b3, b4, b5, b6, b7] = lo.to_le_bytes();
    let [b8, b9, b10, b11, b12, b13, b14, b15] = hi.to_le_bytes();
    u128::from_le_bytes([
        b0, b1, b2, b3, b4, b5, b6, b7, b8, b9, b10, b11, b12, b13, b14, b15,
    ])
}

/// Architectural AArch64 EL0 execution context snapshot.
///
/// Shared by `viberden-cpu-interp`, `viberden-cpu-dynarmic`, `viberden-hos`, and
/// `viberden-cpu-oracle`. Contains strictly architectural AArch64 state with no host-specific
/// fields.
#[derive(Debug, Default, Clone, PartialEq, Eq, Hash, viberden_state::SaveState)]
pub struct CpuContext {
    /// General-purpose registers `X0..X30`.
    pub x: [u64; GPR_COUNT],
    /// Stack pointer (`SP_EL0`).
    pub sp: u64,
    /// Program counter (`PC`).
    pub pc: GuestVAddr,
    /// Processor state (`PSTATE`).
    pub pstate: Pstate,
    /// SIMD/FP vector registers `V0..V31` in little-endian layout (lane 0 = bits `0..63`,
    /// lane 1 = bits `64..127`).
    pub v: [u128; SIMD_COUNT],
    /// Floating-point control register (`FPCR`).
    ///
    /// **ABI struct vs. executable state (`[D1]`):** `CpuContext` preserves all 32 raw bits
    /// losslessly across ABI struct conversions and oracle snapshots. Executable JIT state in the
    /// x64 Dynarmic backend masks architectural bits on write (`A64JitState::SetFpcr` masks
    /// `0x07C8_9F00` in `backend/x64/a64_jitstate.cpp`), so a `set_context` -> `context`
    /// round-trip through a live x64 JIT core only preserves the backend's executable bit mask,
    /// whereas pure struct conversion is lossless.
    pub fpcr: Fpcr,
    /// Floating-point status register (`FPSR`).
    ///
    /// **ABI struct vs. executable state (`[D1]`):** `CpuContext` preserves all 32 raw bits
    /// losslessly across ABI struct conversions and oracle snapshots. Executable JIT state in the
    /// x64 Dynarmic backend masks cumulative status bits on write (`A64JitState::SetFpsr` masks
    /// `QC | 0x9F`, i.e. `0x0800_009F`, in `backend/x64/a64_jitstate.cpp`), so a `set_context` ->
    /// `context` round-trip through a live x64 JIT core only preserves the backend's executable
    /// bit mask, whereas pure struct conversion is lossless.
    pub fpsr: Fpsr,
    /// User read/write thread ID register (`TPIDR_EL0`).
    pub tpidr_el0: u64,
    /// User read-only thread ID register (`TPIDRRO_EL0`).
    pub tpidrro_el0: u64,
}

impl CpuContext {
    /// Reads general-purpose register `X[index]`, returning `None` if `index >= 31`.
    #[must_use]
    pub fn gpr(&self, index: u8) -> Option<u64> {
        self.x.get(usize::from(index)).copied()
    }

    /// Writes general-purpose register `X[index]`, returning `false` if `index >= 31`.
    pub fn set_gpr(&mut self, index: u8, value: u64) -> bool {
        match self.x.get_mut(usize::from(index)) {
            Some(slot) => {
                *slot = value;
                true
            }
            None => false,
        }
    }

    /// Reads 128-bit SIMD/FP register `V[index]`, returning `None` if `index >= 32`.
    #[must_use]
    pub fn simd(&self, index: u8) -> Option<u128> {
        self.v.get(usize::from(index)).copied()
    }

    /// Writes 128-bit SIMD/FP register `V[index]`, returning `false` if `index >= 32`.
    pub fn set_simd(&mut self, index: u8, value: u128) -> bool {
        match self.v.get_mut(usize::from(index)) {
            Some(slot) => {
                *slot = value;
                true
            }
            None => false,
        }
    }

    /// Reads `V[index]` as a little-endian `[lo, hi]` pair of `u64` lanes, returning `None` if
    /// `index >= 32`.
    #[must_use]
    pub fn simd_u64_pair(&self, index: u8) -> Option<[u64; 2]> {
        self.simd(index).map(u128_to_le_u64_pair)
    }

    /// Writes `V[index]` from a little-endian `[lo, hi]` pair of `u64` lanes, returning `false` if
    /// `index >= 32`.
    pub fn set_simd_u64_pair(&mut self, index: u8, pair: [u64; 2]) -> bool {
        self.set_simd(index, u128_from_le_u64_pair(pair))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pstate_flags_and_with_nzcv_preserve_non_nzcv_bits() {
        let empty = Pstate::default();
        assert_eq!(empty.raw(), 0);
        assert!(!empty.n());
        assert!(!empty.z());
        assert!(!empty.c());
        assert!(!empty.v());
        assert_eq!(empty.nzcv_bits(), 0);

        // Verify each individual NZCV bit in isolation.
        let only_n = Pstate::new(Pstate::N_BIT);
        assert!(only_n.n() && !only_n.z() && !only_n.c() && !only_n.v());
        assert_eq!(only_n.nzcv_bits(), 0x8000_0000);

        let only_z = Pstate::new(Pstate::Z_BIT);
        assert!(!only_z.n() && only_z.z() && !only_z.c() && !only_z.v());
        assert_eq!(only_z.nzcv_bits(), 0x4000_0000);

        let only_c = Pstate::new(Pstate::C_BIT);
        assert!(!only_c.n() && !only_c.z() && only_c.c() && !only_c.v());
        assert_eq!(only_c.nzcv_bits(), 0x2000_0000);

        let only_v = Pstate::new(Pstate::V_BIT);
        assert!(!only_v.n() && !only_v.z() && !only_v.c() && only_v.v());
        assert_eq!(only_v.nzcv_bits(), 0x1000_0000);

        // Non-NZCV bits are preserved when updating NZCV, and excluded from nzcv_bits().
        let base = Pstate::new(0x0ABC_DEF1 | Pstate::N_BIT | Pstate::V_BIT);
        assert_eq!(base.nzcv_bits(), Pstate::N_BIT | Pstate::V_BIT);

        let updated = base.with_nzcv(false, true, true, false);
        assert_eq!(updated.raw(), 0x0ABC_DEF1 | Pstate::Z_BIT | Pstate::C_BIT);
        assert!(!updated.n());
        assert!(updated.z());
        assert!(updated.c());
        assert!(!updated.v());

        let all_set = Pstate::new(0x0000_03C0).with_nzcv(true, true, true, true);
        assert_eq!(all_set.raw(), 0xF000_03C0);
        assert_eq!(all_set.nzcv_bits(), Pstate::NZCV_MASK);

        let all_cleared = all_set.with_nzcv(false, false, false, false);
        assert_eq!(all_cleared.raw(), 0x0000_03C0);
        assert_eq!(all_cleared.nzcv_bits(), 0);
    }

    #[test]
    fn fpcr_bits_and_rounding_modes() {
        let default_fpcr = Fpcr::default();
        assert_eq!(default_fpcr.raw(), 0);
        assert!(!default_fpcr.ahp());
        assert!(!default_fpcr.dn());
        assert!(!default_fpcr.fz());
        assert!(!default_fpcr.fz16());
        assert_eq!(default_fpcr.rounding_mode(), FpRoundingMode::TieEven);
        assert_eq!(FpRoundingMode::default(), FpRoundingMode::TieEven);

        // Verify each individual bit in isolation.
        assert!(Fpcr::new(Fpcr::AHP_BIT).ahp());
        assert!(!Fpcr::new(!Fpcr::AHP_BIT).ahp());
        assert!(Fpcr::new(Fpcr::DN_BIT).dn());
        assert!(!Fpcr::new(!Fpcr::DN_BIT).dn());
        assert!(Fpcr::new(Fpcr::FZ_BIT).fz());
        assert!(!Fpcr::new(!Fpcr::FZ_BIT).fz());
        assert!(Fpcr::new(Fpcr::FZ16_BIT).fz16());
        assert!(!Fpcr::new(!Fpcr::FZ16_BIT).fz16());

        // Verify all 4 rounding modes with unrelated raw bits set (lossless preservation).
        let noise = 0xF837_FFFF_u32;
        assert_eq!(noise & Fpcr::RMODE_MASK, 0);

        let rm00 = Fpcr::new(noise);
        assert_eq!(rm00.raw(), noise);
        assert_eq!(rm00.rounding_mode(), FpRoundingMode::TieEven);

        let rm01 = Fpcr::new(noise | 0x0040_0000);
        assert_eq!(rm01.raw(), noise | 0x0040_0000);
        assert_eq!(rm01.rounding_mode(), FpRoundingMode::PlusInfinity);

        let rm10 = Fpcr::new(noise | 0x0080_0000);
        assert_eq!(rm10.raw(), noise | 0x0080_0000);
        assert_eq!(rm10.rounding_mode(), FpRoundingMode::MinusInfinity);

        let rm11 = Fpcr::new(noise | 0x00C0_0000);
        assert_eq!(rm11.raw(), noise | 0x00C0_0000);
        assert_eq!(rm11.rounding_mode(), FpRoundingMode::Zero);
    }

    #[test]
    fn fpsr_flags_masks_and_union_cumulative() {
        let default_fpsr = Fpsr::default();
        assert_eq!(default_fpsr.raw(), 0);
        assert!(!default_fpsr.qc());
        assert!(!default_fpsr.idc());
        assert!(!default_fpsr.ixc());
        assert!(!default_fpsr.ufc());
        assert!(!default_fpsr.ofc());
        assert!(!default_fpsr.dzc());
        assert!(!default_fpsr.ioc());
        assert!(!default_fpsr.has_any_exception());
        assert!(!default_fpsr.has_any_cumulative_flag());

        // Every single flag bit tested in isolation and against its complement.
        assert!(Fpsr::new(Fpsr::QC_BIT).qc());
        assert!(!Fpsr::new(!Fpsr::QC_BIT).qc());
        assert!(!Fpsr::new(Fpsr::QC_BIT).has_any_exception());
        assert!(Fpsr::new(Fpsr::QC_BIT).has_any_cumulative_flag());

        for bit in [
            Fpsr::IDC_BIT,
            Fpsr::IXC_BIT,
            Fpsr::UFC_BIT,
            Fpsr::OFC_BIT,
            Fpsr::DZC_BIT,
            Fpsr::IOC_BIT,
        ] {
            let f = Fpsr::new(bit);
            assert!(f.has_any_exception());
            assert!(f.has_any_cumulative_flag());
        }
        assert!(Fpsr::new(Fpsr::IDC_BIT).idc() && !Fpsr::new(!Fpsr::IDC_BIT).idc());
        assert!(Fpsr::new(Fpsr::IXC_BIT).ixc() && !Fpsr::new(!Fpsr::IXC_BIT).ixc());
        assert!(Fpsr::new(Fpsr::UFC_BIT).ufc() && !Fpsr::new(!Fpsr::UFC_BIT).ufc());
        assert!(Fpsr::new(Fpsr::OFC_BIT).ofc() && !Fpsr::new(!Fpsr::OFC_BIT).ofc());
        assert!(Fpsr::new(Fpsr::DZC_BIT).dzc() && !Fpsr::new(!Fpsr::DZC_BIT).dzc());
        assert!(Fpsr::new(Fpsr::IOC_BIT).ioc() && !Fpsr::new(!Fpsr::IOC_BIT).ioc());

        // Reserved bits do not count as exception or cumulative flags, and raw() keeps them.
        let reserved = Fpsr::new(!Fpsr::CUMULATIVE_MASK);
        assert_eq!(reserved.raw(), !Fpsr::CUMULATIVE_MASK);
        assert!(!reserved.has_any_exception());
        assert!(!reserved.has_any_cumulative_flag());

        // union_cumulative ORs only CUMULATIVE_MASK from other, preserving self's reserved bits
        // and idempotently keeping bits already set in both operands (kills `|` -> `^`).
        let lhs = Fpsr::new(0x1000_0000 | Fpsr::IOC_BIT);
        let rhs = Fpsr::new(0x2000_0000 | Fpsr::QC_BIT | Fpsr::OFC_BIT | Fpsr::IOC_BIT);
        let merged = lhs.union_cumulative(rhs);
        assert_eq!(
            merged.raw(),
            0x1000_0000 | Fpsr::IOC_BIT | Fpsr::QC_BIT | Fpsr::OFC_BIT
        );
    }

    #[test]
    fn u128_le_u64_pair_round_trip() {
        let value: u128 = 0x0123_4567_89AB_CDEF_FEDC_BA98_7654_3210;
        let pair = u128_to_le_u64_pair(value);
        assert_eq!(pair, [0xFEDC_BA98_7654_3210, 0x0123_4567_89AB_CDEF]);
        assert_eq!(u128_from_le_u64_pair(pair), value);

        // Edge values: zero and u128::MAX.
        assert_eq!(u128_to_le_u64_pair(0), [0, 0]);
        assert_eq!(u128_from_le_u64_pair([0, 0]), 0);
        assert_eq!(u128_to_le_u64_pair(u128::MAX), [u64::MAX, u64::MAX]);
        assert_eq!(u128_from_le_u64_pair([u64::MAX, u64::MAX]), u128::MAX);
    }

    #[test]
    fn cpu_context_default_and_checked_accessors() {
        assert_eq!(GPR_COUNT, 31);
        assert_eq!(SIMD_COUNT, 32);

        let mut ctx = CpuContext::default();
        assert_eq!(ctx.sp, 0);
        assert_eq!(ctx.pc, GuestVAddr::ZERO);
        assert_eq!(ctx.pstate, Pstate::default());
        assert_eq!(ctx.fpcr, Fpcr::default());
        assert_eq!(ctx.fpsr, Fpsr::default());
        assert_eq!(ctx.tpidr_el0, 0);
        assert_eq!(ctx.tpidrro_el0, 0);

        // Valid GPR bounds: 0 and 30; invalid: 31 and 255.
        assert!(ctx.set_gpr(0, 0xAAAA_BBBB_CCCC_DDDD));
        assert!(ctx.set_gpr(30, 0x1111_2222_3333_4444));
        assert!(!ctx.set_gpr(31, 0xDEAD));
        assert!(!ctx.set_gpr(u8::MAX, 0xDEAD));

        assert_eq!(ctx.gpr(0), Some(0xAAAA_BBBB_CCCC_DDDD));
        assert_eq!(ctx.gpr(1), Some(0));
        assert_eq!(ctx.gpr(30), Some(0x1111_2222_3333_4444));
        assert_eq!(ctx.gpr(31), None);
        assert_eq!(ctx.gpr(u8::MAX), None);

        // Valid SIMD bounds: 0 and 31; invalid: 32 and 255.
        let v0_val: u128 = 0x1122_3344_5566_7788_99AA_BBCC_DDEE_FF00;
        assert!(ctx.set_simd(0, v0_val));
        assert_eq!(ctx.simd(0), Some(v0_val));
        assert_eq!(
            ctx.simd_u64_pair(0),
            Some([0x99AA_BBCC_DDEE_FF00, 0x1122_3344_5566_7788])
        );

        assert!(ctx.set_simd_u64_pair(31, [0xDEAD_BEEF_CAFE_BABE, 0x0102_0304_0506_0708]));
        assert_eq!(
            ctx.simd(31),
            Some(0x0102_0304_0506_0708_DEAD_BEEF_CAFE_BABE)
        );
        assert_eq!(
            ctx.simd_u64_pair(31),
            Some([0xDEAD_BEEF_CAFE_BABE, 0x0102_0304_0506_0708])
        );

        assert!(!ctx.set_simd(32, 1));
        assert!(!ctx.set_simd_u64_pair(32, [1, 2]));
        assert_eq!(ctx.simd(32), None);
        assert_eq!(ctx.simd_u64_pair(32), None);
        assert_eq!(ctx.simd(u8::MAX), None);

        // Equality and Clone check.
        let clone = ctx.clone();
        assert_eq!(ctx, clone);
        ctx.pc = GuestVAddr::new(0x0000_0008_0000_0000);
        assert_ne!(ctx, clone);
    }
}
